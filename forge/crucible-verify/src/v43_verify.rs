//! Crucible V43 Verification: Loopback `W^X` `WASIp2` Interactive `/ui` Substrate, 4-Mode
//! Auto-Detection (`ui` + `svg` + `P6` Pixel/Multipart-PNG Video Stream + Sandboxed `html`),
//! State-Preserving Hot-Reload, and Live `Qwen4-35B-A3B` Autonomous UI + Video Stream Synthesis
//! (`crucible-v43-verify`).

use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::engine::HybridQwen4V17Engine;
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_engine::state_tree::GpuSlabPool;
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_serve::cli_ux::{
    build_compact_repo_context, discover_artifact, discover_model, parse_interactive_line,
    SlashCommand, UiSubcommand,
};
use crucible_serve::resident_tools::build_interactive_system_prompt;
use crucible_serve::sandbox_exec::interactive_immutable_rel_paths;
use crucible_serve::wasm_orchestrator::WasmTurnOrchestrator;
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::wasm_ui_server::WasmUiServer;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::{json, Value};

fn raw_http(addr: SocketAddr, req: &str) -> Result<(u16, String, Vec<u8>), String> {
    let mut s = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    s.set_read_timeout(Some(Duration::from_secs(10)))
        .map_err(|e| e.to_string())?;
    s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    s.flush().map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    let _ = s.read_to_end(&mut buf);
    let sep = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response (missing CRLFCRLF)".to_string())?;
    let hdr = String::from_utf8_lossy(&buf[..sep]).to_string();
    let status = hdr
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((status, hdr, buf[sep + 4..].to_vec()))
}

fn http_get(addr: SocketAddr, path: &str) -> Result<(u16, String, Vec<u8>), String> {
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    raw_http(addr, &req)
}

fn http_post_json(
    addr: SocketAddr,
    path: &str,
    body: &Value,
) -> Result<(u16, String, Vec<u8>), String> {
    let b = body.to_string();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
        b.len()
    );
    raw_http(addr, &req)
}

fn count_png_signatures(bytes: &[u8]) -> usize {
    let sig = [0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    bytes.windows(8).filter(|w| *w == sig).count()
}

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    // 1. CLI `/ui` parser + zero-new-tool-names check
    if parse_interactive_line("/ui") != Some(SlashCommand::Ui(UiSubcommand::Index))
        || parse_interactive_line("/ui stop") != Some(SlashCommand::Ui(UiSubcommand::Stop))
        || parse_interactive_line("/ui wave_lab src/lib.rs")
            != Some(SlashCommand::Ui(UiSubcommand::Open {
                tool: "wave_lab".into(),
                path: Some("src/lib.rs".into()),
            }))
    {
        return Err("Gate 1 FAIL: /ui slash command parser mismatch".into());
    }

    let orch = WasmTurnOrchestrator::load_default()?;
    let store = Arc::new(WasmToolStore::open(tmp.join("gate1-tools"))?);
    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    if !sys_prompt.contains("WASIp2 UI & pixel-stream convention") {
        return Err("Gate 1 FAIL: orchestrator prompt missing WASIp2 UI convention".into());
    }
    for forbidden in ["create_ui", "serve_ui", "stream_video", "open_window"] {
        if sys_prompt.contains(forbidden) {
            return Err(format!(
                "Gate 1 FAIL: zero-new-tool-name rule violated by '{forbidden}'"
            ));
        }
    }

    // 2. Non-loopback bind denied fail-closed
    if WasmUiServer::start(Arc::clone(&store), None, "0.0.0.0:18798").is_ok() {
        return Err("Gate 1 FAIL: WasmUiServer permitted non-loopback 0.0.0.0 bind".into());
    }

    let ws_dir = tmp.join("gate1-ws");
    fs::create_dir_all(ws_dir.join("src")).map_err(|e| e.to_string())?;
    fs::write(
        ws_dir.join("src/sample.rs"),
        "pub fn alpha() {}\npub fn beta() {}\n",
    )
    .map_err(|e| e.to_string())?;

    // 3. Forge declarative v1 UI (`rc_tuner`), P6 pixel stream (`plasma_p6`), and HTML view (`shader_card`)
    let rc_v1 = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let mut r_ohm: u64 = 1000;
    if let Some(idx) = s.find("\"value\":") {
        let d: String = s[idx + 8..].chars().skip_while(|c| c.is_whitespace()).take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(v) = d.parse::<u64>() { r_ohm = v; }
    } else if let Some(idx) = s.find("\"r_ohm\":") {
        let d: String = s[idx + 8..].chars().skip_while(|c| c.is_whitespace()).take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(v) = d.parse::<u64>() { r_ohm = v; }
    }
    let fc_hz = 159_155u64 / r_ohm.max(1);
    println!("{{\"state\":{{\"r_ohm\":{r_ohm}}},\"title\":\"RC Low-Pass v1\",\"ui\":[{{\"kind\":\"slider\",\"id\":\"r_ohm\",\"label\":\"R (ohm)\",\"min\":100,\"max\":10000,\"step\":100,\"value\":{r_ohm}}},{{\"kind\":\"metric\",\"label\":\"Cutoff (Hz)\",\"value\":\"{fc_hz}\"}}],\"svg\":\"<svg viewBox='0 0 100 40'><circle cx='50' cy='20' r='10' data-event='reset'/></svg>\"}}");
}
"#;
    store.forge_tool("rc_tuner", "RC cutoff UI v1", rc_v1, "{}", "\"Cutoff (Hz)\"")?;

    let p6_src = r#"
use std::io::{self, Read, Write};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let mut t: u32 = 0;
    if let Some(idx) = s.find("\"t\":") {
        let d: String = s[idx + 4..].chars().skip_while(|c| c.is_whitespace()).take_while(|c| c.is_ascii_digit()).collect();
        t = d.parse().unwrap_or(0);
    }
    let nt = t + 1;
    let mut out = Vec::with_capacity(64 + 64 * 48 * 3);
    out.extend_from_slice(format!("P6\n# state: {{\"t\":{nt}}}\n# fps: 30\n64 48\n255\n").as_bytes());
    for y in 0..48u32 {
        for x in 0..64u32 {
            out.push(((x * 4 + nt * 7) & 0xff) as u8);
            out.push(((y * 5 + nt * 3) & 0xff) as u8);
            out.push((0x90u32.wrapping_add(nt)) as u8);
        }
    }
    let _ = io::stdout().write_all(&out);
}
"#;
    store.forge_tool("plasma_p6", "64x48 P6 plasma", p6_src, "{}", "P6\n")?;

    let html_src = r#"
fn main() {
    println!("<!doctype html><html><body><canvas id='gl'></canvas></body></html>");
}
"#;
    store.forge_tool("shader_card", "Custom HTML canvas", html_src, "{}", "<!doctype html>")?;

    let mut srv = WasmUiServer::start(Arc::clone(&store), Some(ws_dir), "127.0.0.1:0")?;
    let addr = srv.local_addr();

    // Host/Origin checks
    let (st_host, _, _) = raw_http(
        addr,
        "GET / HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n",
    )?;
    let (st_orig, _, _) = raw_http(
        addr,
        "POST /api/step/rc_tuner HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nContent-Length: 2\r\n\r\n{}",
    )?;
    if st_host != 403 || st_orig != 403 {
        return Err(format!("Gate 1 FAIL: expected 403/403, got {st_host}/{st_orig}"));
    }

    // Shell HTML + strict CSP
    let (st_shell, hdr_shell, body_shell) = http_get(addr, "/ui/rc_tuner")?;
    let shell_txt = String::from_utf8_lossy(&body_shell);
    if st_shell != 200
        || !hdr_shell.to_ascii_lowercase().contains("content-security-policy:")
        || !hdr_shell.contains("connect-src 'self'")
        || !shell_txt.contains("renderPpmCanvas")
    {
        return Err("Gate 1 FAIL: /ui/rc_tuner missing CSP or shell script".into());
    }

    // Mode 1: Declarative UI init + slider change + hot-reload v1 -> v2 preserving `state`!
    let (st1, _, b1) = http_post_json(
        addr,
        "/api/step/rc_tuner",
        &json!({ "state": {}, "event": { "type": "init" } }),
    )?;
    let j1: Value = serde_json::from_slice(&b1).map_err(|e| e.to_string())?;
    if st1 != 200 || j1["mode"] != "ui" || j1["state"]["r_ohm"] != 1000 {
        return Err(format!("Gate 1 FAIL: rc_tuner init mismatch: {j1}"));
    }
    let (st2, _, b2) = http_post_json(
        addr,
        "/api/step/rc_tuner",
        &json!({ "state": j1["state"], "event": { "type": "change", "id": "r_ohm", "value": 2000 } }),
    )?;
    let j2: Value = serde_json::from_slice(&b2).map_err(|e| e.to_string())?;
    if st2 != 200 || j2["state"]["r_ohm"] != 2000 {
        return Err(format!("Gate 1 FAIL: rc_tuner slider update mismatch: {j2}"));
    }

    // Hot-upgrade `rc_tuner` to v2 (adding a second metric while passing v1's regression ratchet)
    // and verify state-preserving hot_reload!
    let rc_v2 = rc_v1.replace(
        "RC Low-Pass v1",
        "RC Low-Pass (Hot-Swapped)",
    );
    store.forge_tool(
        "rc_tuner",
        "RC cutoff UI v2",
        &rc_v2,
        "{\"state\":{\"r_ohm\":2000},\"event\":{\"type\":\"hot_reload\"}}",
        "\"r_ohm\":2000",
    )?;
    let (_, _, meta_b) = http_get(addr, "/api/meta/rc_tuner")?;
    let meta_j: Value = serde_json::from_slice(&meta_b).map_err(|e| e.to_string())?;
    let (_, _, b_hr) = http_post_json(
        addr,
        "/api/step/rc_tuner",
        &json!({ "state": j2["state"], "event": { "type": "hot_reload" } }),
    )?;
    let j_hr: Value = serde_json::from_slice(&b_hr).map_err(|e| e.to_string())?;
    if meta_j["version"] != 2
        || j_hr["version"] != 2
        || j_hr["state"]["r_ohm"] != 2000
        || j_hr["title"] != "RC Low-Pass (Hot-Swapped)"
    {
        return Err(format!("Gate 1 FAIL: state-preserving hot-reload failed: {j_hr}"));
    }

    // Workspace `?path=src/sample.rs` lens on built-in `code_outline`
    let (st_co, _, b_co) = http_post_json(
        addr,
        "/api/step/code_outline?path=src/sample.rs",
        &json!({ "state": {}, "event": { "type": "init" } }),
    )?;
    let j_co: Value = serde_json::from_slice(&b_co).map_err(|e| e.to_string())?;
    if st_co != 200
        || j_co["mode"] != "raw"
        || !j_co["raw"].as_str().unwrap_or("").contains("pub fn beta")
    {
        return Err(format!("Gate 1 FAIL: workspace ?path lens failed: {j_co}"));
    }

    // Mode 3: Binary `P6` step + 4-frame `multipart/x-mixed-replace` PNG video stream
    let (st_p6, hdr_p6, rgb_p6) = http_post_json(
        addr,
        "/api/step/plasma_p6",
        &json!({ "state": {}, "event": { "type": "init" } }),
    )?;
    if st_p6 != 200 || !hdr_p6.contains("X-Ui-Mode: ppm") || rgb_p6.len() != 64 * 48 * 3 {
        return Err(format!(
            "Gate 1 FAIL: plasma_p6 binary step failed: status={st_p6} bytes={}",
            rgb_p6.len()
        ));
    }
    let (st_vid, hdr_vid, vid_bytes) = http_get(addr, "/stream/plasma_p6?frames=4&fps=60")?;
    let png_frames = count_png_signatures(&vid_bytes);
    if st_vid != 200
        || !hdr_vid.contains("multipart/x-mixed-replace; boundary=crucibleframe")
        || png_frames != 4
    {
        return Err(format!(
            "Gate 1 FAIL: multipart PNG stream expected 4 frames, got status={st_vid} frames={png_frames}"
        ));
    }

    // Mode 4: Custom HTML mode
    let (st_h, _, b_h) = http_post_json(
        addr,
        "/api/step/shader_card",
        &json!({ "state": {}, "event": { "type": "init" } }),
    )?;
    let j_h: Value = serde_json::from_slice(&b_h).map_err(|e| e.to_string())?;
    if st_h != 200 || j_h["mode"] != "html" {
        return Err(format!("Gate 1 FAIL: custom html mode mismatch: {j_h}"));
    }

    srv.shutdown();
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate 1 FAIL: /proc/self/maps dirty: {maps:?}"));
    }

    println!(
        "[Gate 1 PASS] modes=4/4(ui+svg+ppm+html) | hot_reload=v1->v2(state_preserved) | stream=4_png_frames({} B) | host_csrf=403/403 | rwxp=0 libcuda=0",
        vid_bytes.len()
    );
    Ok(json!({
        "gate1_pass": true,
        "modes_verified": ["ui+svg", "raw_path_lens", "ppm_canvas_and_mjpeg_png", "sandboxed_html"],
        "stream_png_frames": png_frames,
        "stream_bytes": vid_bytes.len(),
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_live_qwen4_ui(tmp: &Path) -> Result<Value, String> {
    let disc = discover_model(true, None)?;
    let cubin_path = discover_artifact("CRUCIBLE_CUBIN", "target/qwen4_sm120.cubin")
        .ok_or("target/qwen4_sm120.cubin not found")?;
    let cubin = fs::read(&cubin_path).map_err(|e| format!("read cubin: {e}"))?;
    let gguf = Arc::new(GgufFile::open(&disc.path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;

    let t_load = Instant::now();
    let ctx0 = CudaContext::init_device_allow_all(0, "")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mut single = HybridQwen4V17Engine::load(&ctx0, &mod0, Arc::clone(&gguf), 16, 0)?;
    let _ = single.prewarm_hot_cache()?;
    let load_s = t_load.elapsed().as_secs_f64();

    let mut engine = ServerEngine::Single(single);
    let mut pools = ServerPools::Single(GpuSlabPool::new());

    let ws_repo = tmp.join("gate2-repo");
    fs::create_dir_all(ws_repo.join("src")).map_err(|e| e.to_string())?;
    fs::write(
        ws_repo.join("Cargo.toml"),
        "[package]\nname = \"v43-orbital\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws_repo.join("src/lib.rs"),
        "pub const MU_EARTH_KM3_S2: f64 = 398_600.4418;\npub const R_EARTH_KM: f64 = 6_371.0;\n",
    )
    .map_err(|e| e.to_string())?;

    let orch = WasmTurnOrchestrator::load_default()?;
    let store = Arc::new(WasmToolStore::open(tmp.join("gate2-tools"))?);
    let mut ui_srv = WasmUiServer::start(Arc::clone(&store), Some(ws_repo.clone()), "127.0.0.1:0")?;
    let addr = ui_srv.local_addr();

    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    let repo_ctx = build_compact_repo_context(&ws_repo);
    let mut mgr = WorkspaceManager::new(tmp.join("gate2-state"))?;
    mgr.open_workspace_with_system_prompt(
        "v43-ui",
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

    let prompt = "Forge two interactive WASIp2 graphical tools using `forge_wasm_tool`:\n\
1. `orbit_calc` (description: \"Interactive circular orbit calculator UI\"): read stdin JSON (`state` and `event`); track integer `alt_km` (default `400`; if `event` has `\"type\":\"change\"` and `\"id\":\"alt_km\"` update `alt_km` from numeric `value`; if `event` has `\"type\":\"click\"` and `\"id\":\"boost\"` add `100` to `alt_km`). Compute `r = 6371.0 + alt_km as f64`, `v_kms = (398600.4418_f64 / r).sqrt()`, and `period_min = (2.0 * std::f64::consts::PI * r / v_kms) / 60.0`. Print valid JSON `{\"state\":{\"alt_km\":...},\"title\":\"Orbital Mechanics Deck\",\"ui\":[{\"kind\":\"slider\",\"id\":\"alt_km\",\"label\":\"Altitude (km)\",\"min\":200,\"max\":36000,\"step\":50,\"value\":...},{\"kind\":\"button\",\"id\":\"boost\",\"label\":\"+100 km Boost\"},{\"kind\":\"metric\",\"label\":\"Velocity (km/s)\",\"value\":\"...\"},{\"kind\":\"metric\",\"label\":\"Period (min)\",\"value\":\"...\"}],\"svg\":\"<svg viewBox='0 0 200 120'>...</svg>\"}` (escape quotes cleanly). Use `test_input` `{\"state\":{},\"event\":{\"type\":\"init\"}}` and `expected_output_substr` `\"Orbital Mechanics Deck\"`.\n\
2. `wave_stream` (description: \"Live 64x48 P6 RGB wave video stream\"): read stdin JSON, parse integer `frame` (default `0`), set `next = frame + 1`, and write raw Netpbm P6 bytes to stdout (`io::stdout().write_all`): header `format!(\"P6\\n# state: {{\\\"frame\\\":{next}}}\\n# fps: 30\\n64 48\\n255\\n\")` followed by `64 * 48 * 3` RGB bytes where pixel `(x, y)` depends on `x`, `y`, and `next` so each frame animates. Use `test_input` `{}` and `expected_output_substr` `P6`.\n\
After forging both tools, summarize briefly.";

    let mut traces = Vec::new();
    let tm = mgr.ask_streaming_with_tools(
        prompt,
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        Some(&store),
        2048,
        8,
        |_| {},
        |tr| traces.push(tr.to_string()),
    )?;

    if !store.has_tool("orbit_calc") || !store.has_tool("wave_stream") {
        return Err(format!(
            "Gate 2 FAIL: Qwen4 did not register both orbit_calc and wave_stream; traces={traces:?} answer={:?}",
            tm.answer
        ));
    }

    // Exercise Qwen4-forged `orbit_calc` over real loopback HTTP (`init` -> `click boost` -> `slider 35786`)
    let (st_init, _, b_init) = http_post_json(
        addr,
        "/api/step/orbit_calc",
        &json!({ "state": {}, "event": { "type": "init" } }),
    )?;
    let j_init: Value = serde_json::from_slice(&b_init)
        .map_err(|e| format!("orbit_calc init JSON parse error: {e} ({})", String::from_utf8_lossy(&b_init)))?;
    let (st_click, _, b_click) = http_post_json(
        addr,
        "/api/step/orbit_calc",
        &json!({ "state": j_init["state"], "event": { "type": "click", "id": "boost" } }),
    )?;
    let j_click: Value = serde_json::from_slice(&b_click)
        .map_err(|e| format!("orbit_calc click JSON parse error: {e}"))?;
    let (st_geo, _, b_geo) = http_post_json(
        addr,
        "/api/step/orbit_calc",
        &json!({ "state": j_click["state"], "event": { "type": "change", "id": "alt_km", "value": 35786 } }),
    )?;
    let j_geo: Value = serde_json::from_slice(&b_geo)
        .map_err(|e| format!("orbit_calc change JSON parse error: {e}"))?;

    if st_init != 200
        || st_click != 200
        || st_geo != 200
        || j_init["mode"] != "ui"
        || j_init["state"]["alt_km"] != 400
        || j_click["state"]["alt_km"] != 500
        || j_geo["state"]["alt_km"] != 35786
    {
        return Err(format!(
            "Gate 2 FAIL: orbit_calc state transitions unexpected:\n  init={j_init}\n  click={j_click}\n  geo={j_geo}"
        ));
    }

    // Exercise Qwen4-forged `wave_stream` over BOTH `/api/step` (`P6` RGB) AND `/stream/wave_stream` (multipart PNG video)!
    let (st_w0, hdr_w0, rgb_w0) = http_post_json(
        addr,
        "/api/step/wave_stream",
        &json!({ "state": { "frame": 0 }, "event": { "type": "init" } }),
    )?;
    let (st_w1, _, rgb_w1) = http_post_json(
        addr,
        "/api/step/wave_stream",
        &json!({ "state": { "frame": 5 }, "event": { "type": "tick", "frame": 5 } }),
    )?;
    if st_w0 != 200
        || st_w1 != 200
        || !hdr_w0.contains("X-Ui-Mode: ppm")
        || rgb_w0.len() != 64 * 48 * 3
        || rgb_w0 == rgb_w1
    {
        return Err(format!(
            "Gate 2 FAIL: wave_stream P6 step failed or static: st={st_w0}/{st_w1} len={} animated={}",
            rgb_w0.len(),
            rgb_w0 != rgb_w1
        ));
    }

    let (st_mjpeg, hdr_mjpeg, vid_mjpeg) = http_get(addr, "/stream/wave_stream?frames=4&fps=60")?;
    let vid_pngs = count_png_signatures(&vid_mjpeg);
    if st_mjpeg != 200
        || !hdr_mjpeg.contains("multipart/x-mixed-replace; boundary=crucibleframe")
        || vid_pngs != 4
    {
        return Err(format!(
            "Gate 2 FAIL: /stream/wave_stream expected 4 PNG frames, got st={st_mjpeg} frames={vid_pngs}"
        ));
    }

    // CoW rollback check (`0.000e0` across 248,320 logits) + clean shutdown
    let _ = mgr.rollback_workspace(None, &engine, &mut pools)?;
    let post_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
    let rollback_diff = max_abs_diff_f32(&pre_logits, &post_logits);
    if rollback_diff != 0.0 {
        return Err(format!(
            "Gate 2 FAIL: CoW rollback diff {rollback_diff:.3e} != 0.0"
        ));
    }

    ui_srv.shutdown();
    mgr.close_all(&engine, &mut pools);
    let post_slabs = pools.live_slabs_all();
    if post_slabs.iter().any(|&s| s != 0) {
        return Err(format!("Gate 2 FAIL: leaked GPU slabs {post_slabs:?}"));
    }

    println!(
        "[Gate 2 PASS] model={} load={load_s:.2}s steps={} tok_s={:.1} traces={traces:?} | orbit_calc(400->500->35786km, exec={:.1}us) | wave_stream=4_png_frames({} B, animated=true) | cow_rollback={rollback_diff:.3e} | slabs={post_slabs:?}",
        disc.display_name,
        tm.tool_steps,
        tm.decode_tok_s,
        j_geo["exec_us"].as_f64().unwrap_or(0.0),
        vid_mjpeg.len(),
    );

    Ok(json!({
        "gate2_pass": true,
        "model": disc.display_name,
        "load_s": load_s,
        "tool_steps": tm.tool_steps,
        "decode_tok_s": tm.decode_tok_s,
        "traces": traces,
        "orbit_calc_geo_ui": j_geo["ui"],
        "orbit_calc_exec_us": j_geo["exec_us"],
        "orbit_calc_fuel": j_geo["fuel_used"],
        "wave_stream_png_frames": vid_pngs,
        "wave_stream_bytes": vid_mjpeg.len(),
        "cow_rollback_diff": rollback_diff,
        "post_close_slabs": post_slabs,
    }))
}

fn main() -> Result<(), String> {
    let cuda_env = env::var("CUDA_VISIBLE_DEVICES").ok();
    let cpu_ci = matches!(cuda_env.as_deref(), Some(""));
    let mode_label = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Live Single-5090 Qwen4 UI Forge"
    };
    println!("=== Crucible V43 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("crucible-v43-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_qwen4_ui(&tmp)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v43-after-cpu.json"
    } else {
        "/tmp/v43-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V43",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V43 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
