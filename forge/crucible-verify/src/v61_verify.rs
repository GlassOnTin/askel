//! Askel V61 Verification (`crucible-v61-verify`):
//! Closed Vector Out (`WASIp2 svg_render`) <-> Vector In (`0-VRAM Unlimited-SVG`) Loop:
//! 1. Verifies pure-Rust `encode_rgb_png` <-> `decode_png_to_rgb` bit-exact roundtrip, Netpbm
//!    `P6` + PNG `decode_raster_image_bytes`, upgraded `svg-render.wasm` (`<use href="#id"/>` +
//!    gradient rendering), raster `read_file` `visual_p6` attachment + `O_NOFOLLOW` traversal
//!    denial, and `askel trace` / `askel doctor` `svg-trace:` CLI surfaces (`0` `rwxp`, `0` `libcuda`).
//! 2. Gate 2 (when `Unlimited-SVG` weights + GPU are present): runs `askel trace` (`0 MiB` VRAM)
//!    on a rendered `PNG` schematic (`Vector Out -> PNG -> Vector In -> WASIp2 svg_render`), then
//!    exercises live `1x` RTX 5090 `Qwen4-35B-A3B` + `mmproj` `read_file("panel.png")` (`Vector In`
//!    + visual self-attention) -> modified SVG synthesis -> `0.000e0` CoW rollback (`0` leaked slabs).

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
use crucible_engine::unlimited_svg::{decode_raster_image_bytes, discover_unlimited_svg_dir};
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_runtime::sigil::{decode_png_to_rgb, encode_rgb_png};
use crucible_serve::cli_ux::{
    build_compact_repo_context_with_store, discover_cuda_module, discover_model,
};
use crucible_serve::protocol::ParsedToolCall;
use crucible_serve::resident_tools::{
    build_interactive_system_prompt, execute_resident_tool_call,
};
use crucible_serve::sandbox_exec::interactive_immutable_rel_paths;
use crucible_serve::wasm_orchestrator::WasmTurnOrchestrator;
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::wasm_ui_server::parse_ppm_p6;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::{json, Value};

fn locate_askel_bin() -> Result<PathBuf, String> {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("askel");
            if sibling.is_file() {
                return Ok(sibling);
            }
        }
    }
    for cand in ["target/release/askel", "target/debug/askel"] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return fs::canonicalize(&p).map_err(|e| e.to_string());
        }
    }
    Err("could not locate compiled `askel` CLI binary alongside crucible-v61-verify".into())
}

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    // 1. Bit-exact PNG encode -> decode roundtrip + P6 raster decode
    let mut orig_rgb = Vec::with_capacity(24 * 16 * 3);
    for y in 0..16u8 {
        for x in 0..24u8 {
            orig_rgb.push(x.wrapping_mul(9));
            orig_rgb.push(y.wrapping_mul(15));
            orig_rgb.push(180u8.wrapping_sub(x.wrapping_mul(4)));
        }
    }
    let png = encode_rgb_png(24, 16, &orig_rgb)?;
    let (dw, dh, dec_rgb) = decode_png_to_rgb(&png)?;
    if (dw, dh) != (24, 16) || dec_rgb != orig_rgb {
        return Err("Gate 1 FAIL: PNG encode -> decode_png_to_rgb was not bit-exact".into());
    }
    let (rw, rh, r_rgb) = decode_raster_image_bytes(&png)?;
    if (rw, rh) != (24, 16) || r_rgb != orig_rgb {
        return Err("Gate 1 FAIL: decode_raster_image_bytes(PNG) mismatch".into());
    }

    // 2. Upgraded `svg_render.wasm`: `<defs>`, `<linearGradient>`, and `<use href="#node"/>`
    let store = WasmToolStore::open(tmp.join("g1-tools"))?;
    let (_e, insp, _wb, _) = store.read_verified_tool_bundle("svg_render")?;
    if !insp.network_imports.is_empty() || !insp.filesystem_imports.is_empty() {
        return Err("Gate 1 FAIL: svg_render has forbidden WASI imports".into());
    }
    let svg_use = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 100">
      <defs>
        <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#0f172a"/>
          <stop offset="100%" stop-color="#1e293b"/>
        </linearGradient>
        <g id="led"><circle cx="0" cy="0" r="10" fill="#22c55e"/></g>
      </defs>
      <rect width="160" height="100" fill="url(#bg)"/>
      <use href="#led" x="40" y="50"/>
      <use href="#led" x="120" y="50"/>
    </svg>"##;
    let sr = store.invoke_tool("svg_render", svg_use.as_bytes())?;
    if !sr.ok {
        return Err(format!("Gate 1 FAIL: svg_render(<use>) failed: {}", sr.stderr));
    }
    let ppm = parse_ppm_p6(&sr.stdout_bytes)
        .ok_or("Gate 1 FAIL: svg_render(<use>) did not emit valid P6")?;
    if (ppm.width, ppm.height) != (160, 100) {
        return Err(format!("Gate 1 FAIL: expected 160x100 P6, got {}x{}", ppm.width, ppm.height));
    }
    // Check green LED center at (40, 50) and (120, 50)
    for cx in [40usize, 120usize] {
        let off = (50 * 160 + cx) * 3;
        if ppm.rgb[off + 1] < 160 || ppm.rgb[off + 1] <= ppm.rgb[off] {
            return Err(format!(
                "Gate 1 FAIL: <use href=\"#led\"> did not render green LED at ({cx}, 50): rgb={:?}",
                &ppm.rgb[off..off + 3]
            ));
        }
    }

    // 3. Raster `read_file` on `.png` (`ASKEL_UNLIMITED_SVG=none`) attaches `visual_p6` & blocks `../`
    let ws = tmp.join("g1-ws");
    fs::create_dir_all(&ws).map_err(|e| e.to_string())?;
    let panel_png = encode_rgb_png(ppm.width, ppm.height, &ppm.rgb)?;
    fs::write(ws.join("panel.png"), &panel_png).map_err(|e| e.to_string())?;
    env::set_var("ASKEL_UNLIMITED_SVG", "none");
    let imm = interactive_immutable_rel_paths();
    let ok_read = execute_resident_tool_call(
        &ParsedToolCall {
            id: "v61-r1".into(),
            name: "read_file".into(),
            input: json!({ "path": "panel.png" }),
        },
        &ws,
        &imm,
        WorkspaceTaint::Clean,
        Some(&store),
    );
    env::remove_var("ASKEL_UNLIMITED_SVG");
    let (vw, vh, _) = ok_read
        .visual_p6
        .ok_or("Gate 1 FAIL: read_file(panel.png) missing visual_p6")?;
    if (vw, vh) != (160, 100) {
        return Err(format!("Gate 1 FAIL: expected 160x100 visual_p6, got {vw}x{vh}"));
    }
    let bad_read = execute_resident_tool_call(
        &ParsedToolCall {
            id: "v61-r2".into(),
            name: "read_file".into(),
            input: json!({ "path": "../escape.png" }),
        },
        &ws,
        &imm,
        WorkspaceTaint::Clean,
        Some(&store),
    );
    if !bad_read.output.contains("ERROR:") || bad_read.visual_p6.is_some() {
        return Err("Gate 1 FAIL: read_file(../escape.png) did not fail closed".into());
    }

    // 4. CLI `askel --help` + `askel doctor` check (`svg-trace:` + `askel trace`)
    let askel = locate_askel_bin()?;
    let help_out = Command::new(&askel)
        .env("CUDA_VISIBLE_DEVICES", "")
        .arg("--help")
        .output()
        .map_err(|e| e.to_string())?;
    let help_s = String::from_utf8_lossy(&help_out.stdout);
    if !help_out.status.success() || !help_s.contains("askel trace") {
        return Err(format!("Gate 1 FAIL: `askel --help` missing `askel trace`:\n{help_s}"));
    }
    let doc_out = Command::new(&askel)
        .env("CUDA_VISIBLE_DEVICES", "")
        .arg("doctor")
        .output()
        .map_err(|e| e.to_string())?;
    let doc_s = String::from_utf8_lossy(&doc_out.stdout);
    if !doc_out.status.success() || !doc_s.contains("svg-trace:") {
        return Err(format!("Gate 1 FAIL: `askel doctor` missing `svg-trace:`:\n{doc_s}"));
    }

    // 5. Process maps hygiene
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 {
        return Err(format!(
            "Gate 1 FAIL: /proc/self/maps dirty: rwxp={} libcuda={}",
            maps.rwxp_mappings, maps.libcuda_mappings
        ));
    }

    println!(
        "[Gate 1 PASS] png_roundtrip=BIT_EXACT | svg_use_grad=160x100_P6 | raster_read_file=OK (traversal=BLOCKED) | cli_trace_doctor=OK | rwxp=0 libcuda=0"
    );

    Ok(json!({
        "gate1_pass": true,
        "png_bytes": png.len(),
        "svg_render_p6": [ppm.width, ppm.height],
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_live_vector_loop(tmp: &Path) -> Result<Value, String> {
    let Some(svg_dir) = discover_unlimited_svg_dir() else {
        println!("[Gate 2 SKIP] Unlimited-SVG weights not installed on host");
        return Ok(json!({ "skipped": true, "reason": "Unlimited-SVG weights not installed" }));
    };

    let askel = locate_askel_bin()?;
    let store = WasmToolStore::open(tmp.join("g2-tools"))?;

    // 1. Vector Out -> PNG -> 0-VRAM `askel trace` (`Vector In`) -> `svg_render` re-rasterization
    let ref_svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 160">
      <rect width="256" height="160" fill="#ffffff"/>
      <rect x="24" y="24" width="90" height="112" rx="8" fill="#2563eb"/>
      <circle cx="188" cy="80" r="44" fill="#ef4444"/>
    </svg>"##;
    let ref_p6 = store.invoke_tool("svg_render", ref_svg.as_bytes())?;
    let ref_ppm = parse_ppm_p6(&ref_p6.stdout_bytes).ok_or("ref svg_render failed")?;
    let ref_png = encode_rgb_png(ref_ppm.width, ref_ppm.height, &ref_ppm.rgb)?;

    let ws = tmp.join("g2-vector-ws");
    fs::create_dir_all(&ws).map_err(|e| e.to_string())?;
    let png_path = ws.join("panel.png");
    let traced_path = ws.join("traced.svg");
    fs::write(&png_path, &ref_png).map_err(|e| e.to_string())?;

    let t_tr = Instant::now();
    let tr_out = Command::new(&askel)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "trace",
            png_path.to_str().unwrap(),
            "--size",
            "1024",
            "--max-tokens",
            "1024",
            "--out",
            traced_path.to_str().unwrap(),
        ])
        .output()
        .map_err(|e| format!("spawn askel trace: {e}"))?;
    let trace_s = t_tr.elapsed().as_secs_f64();
    if !tr_out.status.success() {
        return Err(format!(
            "Gate 2 FAIL: `askel trace` failed: {}",
            String::from_utf8_lossy(&tr_out.stderr)
        ));
    }
    let traced_svg = fs::read_to_string(&traced_path).map_err(|e| e.to_string())?;
    if !traced_svg.contains("<svg") || !traced_svg.contains("</svg>") {
        return Err(format!("Gate 2 FAIL: traced.svg invalid: {traced_svg}"));
    }
    let rerender = store.invoke_tool("svg_render", traced_svg.as_bytes())?;
    let rerender_ppm = parse_ppm_p6(&rerender.stdout_bytes)
        .ok_or("Gate 2 FAIL: svg_render failed to re-render Unlimited-SVG output")?;
    let _ = fs::remove_file(&traced_path);

    // 2. Live `1x` RTX 5090 `Qwen4-35B-A3B` + `mmproj` + `0`-VRAM `Unlimited-SVG` `read_file("panel.png")`
    let disc = discover_model(true, None)?;
    let cubin_path =
        discover_cuda_module().ok_or("Gate 2 FAIL: no CUDA fatbin/cubin discovered")?;
    let cubin = fs::read(&cubin_path).map_err(|e| format!("read cuda module: {e}"))?;

    let gguf = Arc::new(GgufFile::open(&disc.path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let ctx0 = CudaContext::init_device_allow_all(0, "")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mut single = HybridQwen4V17Engine::load(&ctx0, &mod0, Arc::clone(&gguf), 16, 0)?;
    if single.vision.is_none() {
        return Err("Gate 2 FAIL: Qwen4 mmproj vision projector not attached".into());
    }
    let _ = single.prewarm_hot_cache()?;

    let mut engine = ServerEngine::Single(single);
    let mut pools = ServerPools::Single(GpuSlabPool::new());

    let orch = WasmTurnOrchestrator::load_default()?;
    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    let setting_ctx = build_compact_repo_context_with_store(&ws, Some(&store));
    let mut mgr = WorkspaceManager::new(tmp.join("g2-state"))?;
    let _ = mgr.open_workspace_with_system_prompt(
        "vector-loop",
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

    let prompt = "Call `read_file(path=\"panel.png\")` to trace the raster image into editable SVG and inspect its pixels, then call `svg_render` (via `invoke_wasm_tool`) on a modified `<svg viewBox=\"0 0 256 160\">...</svg>` that adds a green status indicator circle, and describe both shapes from `panel.png` in one short sentence.";
    let mut traces = Vec::new();
    let tm = mgr.ask_streaming_with_tools(
        prompt,
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        Some(&store),
        4096,
        10,
        |_| {},
        |tr| traces.push(tr.to_string()),
    )?;
    if tm.visual_frames_fed < 2 {
        return Err(format!(
            "Gate 2 FAIL: expected >= 2 visual frames fed (panel.png + modified svg_render), got {}; traces={traces:?}",
            tm.visual_frames_fed
        ));
    }

    let _ = mgr.rollback_workspace(None, &engine, &mut pools)?;
    let post_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
    let rollback_diff = max_abs_diff_f32(&pre_logits, &post_logits);
    if rollback_diff != 0.0 {
        return Err(format!("Gate 2 FAIL: CoW rollback diff {rollback_diff:.3e} != 0.0"));
    }
    mgr.close_all(&engine, &mut pools);
    let post_slabs = pools.live_slabs_all();
    if post_slabs.iter().any(|&s| s != 0) {
        return Err(format!("Gate 2 FAIL: leaked GPU slabs {post_slabs:?}"));
    }

    println!(
        "[Gate 2 PASS] svg_dir={} | askel_trace={trace_s:.2}s ({}B -> {}x{} P6, 0 MiB VRAM) | live_qwen4_tok_s={:.1} (visual_frames={}, cow_rollback={rollback_diff:.3e}, slabs={post_slabs:?})",
        svg_dir.display(),
        traced_svg.len(),
        rerender_ppm.width,
        rerender_ppm.height,
        tm.decode_tok_s,
        tm.visual_frames_fed,
    );

    Ok(json!({
        "gate2_pass": true,
        "askel_trace_s": trace_s,
        "traced_svg_bytes": traced_svg.len(),
        "rerender_p6": [rerender_ppm.width, rerender_ppm.height],
        "model": disc.display_name,
        "decode_tok_s": tm.decode_tok_s,
        "visual_frames_fed": tm.visual_frames_fed,
        "cow_rollback_diff": rollback_diff,
        "post_close_slabs": post_slabs,
    }))
}

fn main() -> Result<(), String> {
    env::set_var("ASKEL_TERM_GFX", "off");
    let cuda_env = env::var("CUDA_VISIBLE_DEVICES").ok();
    let cpu_ci = matches!(cuda_env.as_deref(), Some(""));
    let mode_label = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Full Vector Out <-> Vector In (0-VRAM Unlimited-SVG + Live Qwen4 + mmproj)"
    };
    println!("=== Askel V61 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("askel-v61-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_vector_loop(&tmp)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v61-after-cpu.json"
    } else {
        "/tmp/v61-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V61",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V61 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
