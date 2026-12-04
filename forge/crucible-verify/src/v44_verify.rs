//! Crucible V44 Verification: Native Terminal Graphics (`Kitty` APC for Haven & Mutiny, `iTerm2`
//! `OSC 1337`, Pure-Rust `DEC Sixel` with Independent Round-Trip Pixel Verification, `24-bit`
//! Halfblock, `$TMUX` DCS Passthrough, Zero-KV-Bloat Inline Chat Frames, Interactive SGR Touch
//! `/gfx` Loop, and Live `Qwen4-35B-A3B` Touch-Canvas Synthesis) (`crucible-v44-verify`).

use std::collections::{BTreeMap, VecDeque};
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
use crucible_serve::cli_ux::{
    build_compact_repo_context, discover_artifact, discover_model, parse_interactive_line,
    SlashCommand,
};
use crucible_serve::protocol::ParsedToolCall;
use crucible_serve::resident_tools::{
    build_interactive_system_prompt, execute_resident_tool_call,
};
use crucible_serve::sandbox_exec::interactive_immutable_rel_paths;
use crucible_serve::term_gfx::{
    encode_halfblock_frame, encode_iterm2_frame, encode_kitty_frame, encode_sixel_frame,
    parse_term_input_event, run_gfx_loop_with_poller, TermGfxEnv, TermGfxProtocol, TermInputEvent,
};
use crucible_serve::wasm_orchestrator::WasmTurnOrchestrator;
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::{json, Value};

/// Independent DEC Sixel decoder used strictly in Gate 1 to verify pixel-exact round-trip
/// accuracy of `encode_sixel_frame`.
fn decode_sixel_to_rgb(sixel_bytes: &[u8]) -> Result<(usize, usize, Vec<[u8; 3]>), String> {
    let s = std::str::from_utf8(sixel_bytes).map_err(|e| e.to_string())?;
    let body = s
        .strip_prefix("\x1bP0;1;0q")
        .and_then(|r| r.strip_suffix("\x1b\\"))
        .ok_or_else(|| "invalid Sixel DCS envelope".to_string())?;

    let b = body.as_bytes();
    let mut i = 0usize;
    if b.get(i) != Some(&b'"') {
        return Err("missing Sixel raster attributes '\"'".into());
    }
    i += 1;
    let mut attr_nums = Vec::new();
    while attr_nums.len() < 4 && i < b.len() {
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        attr_nums.push(
            std::str::from_utf8(&b[start..i])
                .map_err(|e| e.to_string())?
                .parse::<usize>()
                .map_err(|e| e.to_string())?,
        );
        if attr_nums.len() < 4 && b.get(i) == Some(&b';') {
            i += 1;
        }
    }
    let (w, h) = (attr_nums[2], attr_nums[3]);
    let mut palette: BTreeMap<usize, [u8; 3]> = BTreeMap::new();
    let mut pixels = vec![[0u8; 3]; w * h];
    let mut cur_color = 0usize;
    let mut x = 0usize;
    let mut band_y = 0usize;

    while i < b.len() {
        match b[i] {
            b'#' => {
                i += 1;
                let s0 = i;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
                let c_idx: usize = std::str::from_utf8(&b[s0..i])
                    .map_err(|e| e.to_string())?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?;
                if b.get(i) == Some(&b';') {
                    // Palette definition `#idx;2;r;g;b`
                    i += 1;
                    let mut vals = Vec::new();
                    for k in 0..4 {
                        let st = i;
                        while i < b.len() && b[i].is_ascii_digit() {
                            i += 1;
                        }
                        vals.push(
                            std::str::from_utf8(&b[st..i])
                                .map_err(|e| e.to_string())?
                                .parse::<u32>()
                                .map_err(|e| e.to_string())?,
                        );
                        if k < 3 && b.get(i) == Some(&b';') {
                            i += 1;
                        }
                    }
                    let to_u8 = |pct: u32| ((pct * 255 + 50) / 100) as u8;
                    palette.insert(c_idx, [to_u8(vals[1]), to_u8(vals[2]), to_u8(vals[3])]);
                } else {
                    cur_color = c_idx;
                }
            }
            b'$' => {
                x = 0;
                i += 1;
            }
            b'-' => {
                x = 0;
                band_y += 6;
                i += 1;
            }
            b'!' => {
                i += 1;
                let st = i;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
                let run: usize = std::str::from_utf8(&b[st..i])
                    .map_err(|e| e.to_string())?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?;
                let ch = *b.get(i).ok_or("dangling Sixel '!'")?;
                i += 1;
                let mask = ch.saturating_sub(63);
                let rgb = palette.get(&cur_color).copied().unwrap_or([0, 0, 0]);
                for _ in 0..run {
                    if x < w {
                        for dy in 0..6usize {
                            if (mask & (1 << dy)) != 0 && band_y + dy < h {
                                pixels[(band_y + dy) * w + x] = rgb;
                            }
                        }
                    }
                    x += 1;
                }
            }
            ch if (63..=126).contains(&ch) => {
                let mask = ch - 63;
                let rgb = palette.get(&cur_color).copied().unwrap_or([0, 0, 0]);
                if x < w {
                    for dy in 0..6usize {
                        if (mask & (1 << dy)) != 0 && band_y + dy < h {
                            pixels[(band_y + dy) * w + x] = rgb;
                        }
                    }
                }
                x += 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    Ok((w, h, pixels))
}

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    // 1. CLI `/gfx` and `/ui --tty` parser verification
    if parse_interactive_line("/gfx ripple_pad kitty src/lib.rs")
        != Some(SlashCommand::Gfx {
            tool: "ripple_pad".into(),
            protocol: Some("kitty".into()),
            path: Some("src/lib.rs".into()),
        })
        || parse_interactive_line("/ui --tty ripple_pad")
            != Some(SlashCommand::Gfx {
                tool: "ripple_pad".into(),
                protocol: None,
                path: None,
            })
    {
        return Err("Gate 1 FAIL: /gfx and /ui --tty parser mismatch".into());
    }

    // 2. Multi-chunk Kitty (Haven `a=T` + Mutiny `a=t` + `$TMUX` DCS), iTerm2, Sixel round-trip, Halfblock
    let (w, h) = (96u32, 54u32);
    let mut noisy_rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            // Pseudo-random high-entropy pattern so PNG > 3 KiB -> base64 > 4,096 B (multi-chunk Kitty!)
            let seed = (x * 73856093) ^ (y * 19349663) ^ (x.wrapping_mul(y) * 83492791);
            noisy_rgb.push((seed & 0xff) as u8);
            noisy_rgb.push(((seed >> 8) & 0xff) as u8);
            noisy_rgb.push(((seed >> 16) & 0xff) as u8);
        }
    }

    let kitty_haven = encode_kitty_frame(w, h, &noisy_rgb, Some(77), None, false, false)?;
    let kh_str = String::from_utf8(kitty_haven.clone()).map_err(|e| e.to_string())?;
    let chunk_count = kh_str.matches("\x1b_G").count() - 1; // subtract initial `a=d` delete command
    if chunk_count < 2
        || !kh_str.contains("a=T,f=100,q=2,i=77,C=1,m=1;")
        || !kh_str.contains("\x1b_Gm=0;")
    {
        return Err(format!(
            "Gate 1 FAIL: expected multi-chunk Haven Kitty upload, got chunks={chunk_count}"
        ));
    }

    let kitty_mutiny_tmux = encode_kitty_frame(w, h, &noisy_rgb, None, None, true, true)?;
    let km_str = String::from_utf8(kitty_mutiny_tmux).map_err(|e| e.to_string())?;
    if !km_str.starts_with("\x1bPtmux;\x1b\x1b_Ga=t,f=100,q=2,m=1;")
        || !km_str.ends_with("\x1b\x1b\\\x1b\\")
    {
        return Err("Gate 1 FAIL: Mutiny + tmux DCS passthrough Kitty envelope mismatch".into());
    }

    let iterm = encode_iterm2_frame(w, h, &noisy_rgb, true)?;
    let it_str = String::from_utf8(iterm).map_err(|e| e.to_string())?;
    if !it_str.starts_with("\x1bPtmux;\x1b\x1b]1337;File=inline=1;") || !it_str.ends_with("\x07\x1b\\") {
        return Err("Gate 1 FAIL: tmux-wrapped iTerm2 OSC 1337 envelope mismatch".into());
    }

    // Sixel pixel-exact round-trip check on exact 6x6x6 cube colors
    let (sw, sh) = (24u32, 14u32);
    let mut cube_rgb = Vec::with_capacity((sw * sh * 3) as usize);
    for y in 0..sh {
        for x in 0..sw {
            let r = ((x % 6) * 51) as u8;
            let g = ((y % 6) * 51) as u8;
            let b = (((x + y) % 6) * 51) as u8;
            cube_rgb.extend_from_slice(&[r, g, b]);
        }
    }
    let sixel = encode_sixel_frame(sw, sh, &cube_rgb, false)?;
    let (dw, dh, decoded_px) = decode_sixel_to_rgb(&sixel)?;
    if dw != sw as usize || dh != sh as usize {
        return Err(format!("Gate 1 FAIL: Sixel decoded dims {dw}x{dh} != {sw}x{sh}"));
    }
    for idx in 0..(dw * dh) {
        let exp = [cube_rgb[idx * 3], cube_rgb[idx * 3 + 1], cube_rgb[idx * 3 + 2]];
        if decoded_px[idx] != exp {
            return Err(format!(
                "Gate 1 FAIL: Sixel pixel[{idx}] {:?} != expected {exp:?}",
                decoded_px[idx]
            ));
        }
    }

    let hb = encode_halfblock_frame(sw, sh, &cube_rgb, 80, false)?;
    if !String::from_utf8_lossy(&hb).contains('\u{2580}') {
        return Err("Gate 1 FAIL: Halfblock missing U+2580 glyph".into());
    }

    // 3. Zero-KV-bloat inline chat summary when invoking a `P6` WASIp2 tool
    let ws = tmp.join("gate1-ws");
    fs::create_dir_all(&ws).map_err(|e| e.to_string())?;
    let store = WasmToolStore::open(tmp.join("gate1-tools"))?;
    let plot_src = r#"
use std::io::{self, Read, Write};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let mut tap_x: u32 = 60;
    if let Some(idx) = s.find("\"x\":") {
        let d: String = s[idx + 4..].chars().skip_while(|c| c.is_whitespace()).take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(v) = d.parse::<u32>() { tap_x = v; }
    }
    let mut out = Vec::with_capacity(64 + 120 * 60 * 3);
    out.extend_from_slice(format!("P6\n# state: {{\"tap_x\":{tap_x}}}\n120 60\n255\n").as_bytes());
    for y in 0..60u32 {
        for x in 0..120u32 {
            let dist = x.abs_diff(tap_x) + y.abs_diff(30);
            out.push((255u32.saturating_sub(dist * 3)) as u8);
            out.push(0x88);
            out.push((dist * 4) as u8);
        }
    }
    let _ = io::stdout().write_all(&out);
}
"#;
    store.forge_tool("bode_p6", "120x60 P6 plot", plot_src, "{}", "P6\n")?;

    let call = ParsedToolCall {
        id: "v44-1".into(),
        name: "bode_p6".into(),
        input: json!({}),
    };
    let outcome = execute_resident_tool_call(
        &call,
        &ws,
        &interactive_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        Some(&store),
    );
    let raw_p6_bytes = 120 * 60 * 3;
    if !outcome.output.starts_with("OK: 120x60 RGB P6 frame")
        || outcome.output.len() >= 256
        || outcome.output.contains('\u{fffd}')
    {
        return Err(format!(
            "Gate 1 FAIL: P6 chat tool output bloated or corrupted ({} B): {:?}",
            outcome.output.len(),
            outcome.output
        ));
    }
    let kv_compression_x = (raw_p6_bytes as f64) / (outcome.output.len() as f64);

    // 4. Interactive `/gfx` SGR touch/mouse loop (`\x1b[<0;20;12M` -> `tap_x == 29` + clean exit)
    let (parsed_sgr, _) = parse_term_input_event(b"\x1b[<0;20;12M").ok_or("SGR parse failed")?;
    let mut q = VecDeque::from(vec![parsed_sgr, TermInputEvent::Quit]);
    let mut tty_buf = Vec::new();
    let stats = run_gfx_loop_with_poller(
        &store,
        "bode_p6",
        None,
        None,
        TermGfxEnv {
            protocol: TermGfxProtocol::Sixel,
            is_mutiny: false,
            in_tmux: false,
            tmux_passthrough_enabled: false,
            cols: 80,
            rows: 24,
        },
        &mut tty_buf,
        None,
        |_| q.pop_front(),
    )?;
    if stats.frames_rendered != 2
        || stats.events_dispatched != 1
        || stats.last_state["tap_x"] == 60
    {
        return Err(format!("Gate 1 FAIL: SGR touch loop mismatch: {stats:?}"));
    }

    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate 1 FAIL: /proc/self/maps dirty: {maps:?}"));
    }

    println!(
        "[Gate 1 PASS] kitty_chunks={chunk_count}(Haven+Mutiny+tmux) | iterm2=ok | sixel_exact={}px | kv_summary={}B({kv_compression_x:.1}x) | sgr_touch=ok(tap_x={}) | rwxp=0 libcuda=0",
        dw * dh,
        outcome.output.len(),
        stats.last_state["tap_x"]
    );
    Ok(json!({
        "gate1_pass": true,
        "kitty_chunks": chunk_count,
        "sixel_verified_pixels": dw * dh,
        "chat_summary_bytes": outcome.output.len(),
        "kv_byte_reduction_x": kv_compression_x,
        "sgr_tap_x": stats.last_state["tap_x"],
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_live_qwen4_gfx(tmp: &Path) -> Result<Value, String> {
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
        "[package]\nname = \"v44-gfx\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(ws_repo.join("src/lib.rs"), "pub fn wave(d: f64) -> f64 { d.sin() }\n")
        .map_err(|e| e.to_string())?;

    let orch = WasmTurnOrchestrator::load_default()?;
    let store = WasmToolStore::open(tmp.join("gate2-tools"))?;
    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    let repo_ctx = build_compact_repo_context(&ws_repo);

    let mut mgr = WorkspaceManager::new(tmp.join("gate2-state"))?;
    mgr.open_workspace_with_system_prompt(
        "v44-gfx",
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

    let prompt = "Use `forge_wasm_tool` to create an interactive terminal-graphics WASIp2 tool named `ripple_pad` (description: \"Interactive 160x90 P6 interference ripple pad for Haven/Mutiny /gfx\"). Read stdin JSON (`state` and `event`); maintain integers `cx` (default `80`), `cy` (default `45`), and `taps` (default `0`) from `state`. When `event` contains `\"pointerdown\"` with integer `\"x\"` and `\"y\"`, set `cx = x`, `cy = y`, and `taps += 1`. Write a binary Netpbm P6 frame to stdout (`io::stdout().write_all`): header `format!(\"P6\\n# state: {{\\\"cx\\\":{cx},\\\"cy\\\":{cy},\\\"taps\\\":{taps}}}\\n# fps: 20\\n160 90\\n255\\n\")` followed by `160 * 90 * 3` RGB bytes rendering concentric rings around `(cx, cy)`. Test with `test_input` `{}` and `expected_output_substr` `P6`. Then invoke `ripple_pad` once directly and confirm.";

    let mut traces = Vec::new();
    let tm = mgr.ask_streaming_with_tools(
        prompt,
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        Some(&store),
        2048,
        6,
        |_| {},
        |tr| traces.push(tr.to_string()),
    )?;

    if !store.has_tool("ripple_pad")
        || !tm
            .tool_calls_executed
            .iter()
            .any(|c| c == "ripple_pad" || c == "invoke_wasm_tool")
    {
        return Err(format!(
            "Gate 2 FAIL: Qwen4 did not forge and invoke ripple_pad; calls={:?} traces={traces:?}",
            tm.tool_calls_executed
        ));
    }

    // Drive Qwen4-forged `ripple_pad` across ALL 4 terminal graphics protocols with SGR touch input!
    let mut proto_bytes = BTreeMap::new();
    let mut final_state = json!({});
    for (label, env_cfg) in [
        (
            "kitty_haven",
            TermGfxEnv {
                protocol: TermGfxProtocol::Kitty,
                is_mutiny: false,
                in_tmux: false,
                tmux_passthrough_enabled: false,
                cols: 100,
                rows: 30,
            },
        ),
        (
            "kitty_mutiny_tmux",
            TermGfxEnv {
                protocol: TermGfxProtocol::Kitty,
                is_mutiny: true,
                in_tmux: true,
                tmux_passthrough_enabled: true,
                cols: 100,
                rows: 30,
            },
        ),
        (
            "iterm2_haven",
            TermGfxEnv {
                protocol: TermGfxProtocol::Iterm2,
                is_mutiny: false,
                in_tmux: false,
                tmux_passthrough_enabled: false,
                cols: 100,
                rows: 30,
            },
        ),
        (
            "sixel",
            TermGfxEnv {
                protocol: TermGfxProtocol::Sixel,
                is_mutiny: false,
                in_tmux: false,
                tmux_passthrough_enabled: false,
                cols: 100,
                rows: 30,
            },
        ),
    ] {
        let (tap_ev, _) = parse_term_input_event(b"\x1b[<0;25;10M").ok_or("SGR tap parse")?;
        let mut evs = VecDeque::from(vec![tap_ev, TermInputEvent::Quit]);
        let mut stream_out = Vec::new();
        let st = run_gfx_loop_with_poller(
            &store,
            "ripple_pad",
            None,
            None,
            env_cfg,
            &mut stream_out,
            None,
            |_| evs.pop_front(),
        )?;
        if st.frames_rendered != 2
            || st.last_state["taps"].as_u64().unwrap_or(0) < 1
            || st.last_state["cx"] == 80
        {
            return Err(format!(
                "Gate 2 FAIL ({label}): unexpected session stats: frames={} state={}",
                st.frames_rendered, st.last_state
            ));
        }
        proto_bytes.insert(label.to_string(), stream_out.len());
        final_state = st.last_state;
    }

    // Verify ledger.jsonl contains zero binary U+FFFD bloat from invoking `ripple_pad`!
    let ledger_raw =
        fs::read_to_string(tmp.join("gate2-state/v44-gfx/ledger.jsonl")).map_err(|e| e.to_string())?;
    if ledger_raw.contains('\u{fffd}') {
        return Err("Gate 2 FAIL: binary U+FFFD leaked into ledger.jsonl".into());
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

    mgr.close_all(&engine, &mut pools);
    let post_slabs = pools.live_slabs_all();
    if post_slabs.iter().any(|&s| s != 0) {
        return Err(format!("Gate 2 FAIL: leaked GPU slabs {post_slabs:?}"));
    }

    println!(
        "[Gate 2 PASS] model={} load={load_s:.2}s steps={} tok_s={:.1} traces={traces:?} | ripple_pad_tap_state={final_state} | protocols={proto_bytes:?} | ledger_clean=true | cow_rollback={rollback_diff:.3e} | slabs={post_slabs:?}",
        disc.display_name,
        tm.tool_steps,
        tm.decode_tok_s,
    );

    Ok(json!({
        "gate2_pass": true,
        "model": disc.display_name,
        "load_s": load_s,
        "tool_steps": tm.tool_steps,
        "decode_tok_s": tm.decode_tok_s,
        "traces": traces,
        "ripple_pad_tap_state": final_state,
        "protocol_stream_bytes": proto_bytes,
        "cow_rollback_diff": rollback_diff,
        "post_close_slabs": post_slabs,
    }))
}

fn main() -> Result<(), String> {
    // Suppress raw APC stdout emission on CI/harness PTYs while keeping encoders tested directly
    env::set_var("CRUCIBLE_TERM_GFX", "off");
    let cuda_env = env::var("CUDA_VISIBLE_DEVICES").ok();
    let cpu_ci = matches!(cuda_env.as_deref(), Some(""));
    let mode_label = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Live Single-5090 Qwen4 Terminal Gfx"
    };
    println!("=== Crucible V44 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("crucible-v44-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_qwen4_gfx(&tmp)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v44-after-cpu.json"
    } else {
        "/tmp/v44-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V44",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V44 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
