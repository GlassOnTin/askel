//! Crucible V46 Verification: Capability-Brokered USB Audio CD Hardware Lens (`hw:cdrom`),
//! Dual-Layer `UntrustedExternal` Taint Isolation (`agent-orchestrator.wasm` + Native Floor),
//! Red Book CD-DA Extraction & Stereo VU/Waveform Analyzer, and Live `Qwen4-35B-A3B` Autonomous
//! Hardware Connectivity Test + Interactive Kitty `cd_deck` Synthesis (`crucible-v46-verify`).

use std::collections::VecDeque;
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
use crucible_serve::cdrom_hw::{
    analyze_pcm_chunk, format_mm_ss, is_cdrom_lens_path, probe_cdrom_hardware, CdAudioSession,
    CdDriveProbe, CdTrackInfo,
};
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
    map_cell_to_frame_pixel, run_gfx_loop_with_poller, TermGfxEnv, TermGfxProtocol, TermInputEvent,
};
use crucible_serve::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::{json, Value};

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    // 1. CLI `/gfx` parser & `is_cdrom_lens_path` checks
    if !is_cdrom_lens_path("hw:cdrom")
        || !is_cdrom_lens_path("HW:CD")
        || is_cdrom_lens_path("src/lib.rs")
    {
        return Err("Gate 1 FAIL: is_cdrom_lens_path classification mismatch".into());
    }
    if parse_interactive_line("/gfx cd_deck kitty hw:cdrom")
        != Some(SlashCommand::Gfx {
            tool: "cd_deck".into(),
            protocol: Some("kitty".into()),
            path: Some("hw:cdrom".into()),
        })
    {
        return Err("Gate 1 FAIL: /gfx cd_deck kitty hw:cdrom parser mismatch".into());
    }

    // 2. Dual-layer taint isolation: `agent-orchestrator.wasm` AND `execute_resident_tool_call`
    //    must both reject `hw:cdrom` under `UntrustedExternal` (`TaintEscalationDenied`) and block edits!
    let orch = WasmTurnOrchestrator::load_default()?;
    let shared_tools = vec!["cd_deck".to_string()];

    for raw_call in [
        "<tool_call><function=read_file><parameter=path>hw:cdrom</parameter></function></tool_call>",
        "<tool_call><function=invoke_wasm_tool><parameter=name>cd_deck</parameter><parameter=path>hw:cdrom</parameter></function></tool_call>",
        "<tool_call><function=cd_deck><parameter=path>hw:cdrom</parameter></function></tool_call>",
    ] {
        let (dec, _) = orch.decide_interactive_with_tools(
            raw_call,
            "UntrustedExternal",
            &[],
            1,
            8,
            false,
            &shared_tools,
        )?;
        match dec {
            OrchestratorDecision::DenyPolicy { reason, .. } if reason == "TaintEscalationDenied" => {}
            other => {
                return Err(format!(
                    "Gate 1 FAIL: orchestrator failed to block UntrustedExternal hw:cdrom ({raw_call}): {other:?}"
                ));
            }
        }
    }

    // Also verify `edit_file(path="hw:cdrom")` is blocked as `ImmutablePathDenied` even in Clean mode
    let (edit_dec, _) = orch.decide_interactive_with_tools(
        "<tool_call><function=edit_file><parameter=path>hw:cdrom</parameter><parameter=old_text>a</parameter><parameter=new_text>b</parameter></function></tool_call>",
        "Clean",
        &[],
        1,
        8,
        false,
        &shared_tools,
    )?;
    match edit_dec {
        OrchestratorDecision::DenyPolicy { reason, .. } if reason == "ImmutablePathDenied" => {}
        other => {
            return Err(format!(
                "Gate 1 FAIL: orchestrator failed to block edit_file on hw:cdrom: {other:?}"
            ));
        }
    }

    let ws = tmp.join("gate1-ws");
    fs::create_dir_all(&ws).map_err(|e| e.to_string())?;
    let store = WasmToolStore::open(tmp.join("gate1-tools"))?;

    let read_call = ParsedToolCall {
        id: "v46-r1".into(),
        name: "read_file".into(),
        input: json!({ "path": "hw:cdrom" }),
    };
    let untrusted_out = execute_resident_tool_call(
        &read_call,
        &ws,
        &interactive_immutable_rel_paths(),
        WorkspaceTaint::UntrustedExternal,
        Some(&store),
    );
    if !untrusted_out.output.contains("TaintEscalationDenied") {
        return Err(format!(
            "Gate 1 FAIL: native floor allowed UntrustedExternal read_file(hw:cdrom): {}",
            untrusted_out.output
        ));
    }

    // 3. Clean `read_file("hw:cdrom")` hardware probe verification
    let clean_out = execute_resident_tool_call(
        &read_call,
        &ws,
        &interactive_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        Some(&store),
    );
    let json_body = clean_out
        .output
        .strip_prefix("[hw:cdrom]\n")
        .ok_or_else(|| format!("Gate 1 FAIL: missing [hw:cdrom] prefix: {}", clean_out.output))?;
    let hw_doc: Value =
        serde_json::from_str(json_body).map_err(|e| format!("invalid hw:cdrom JSON: {e}"))?;
    if hw_doc.get("kind").and_then(Value::as_str) != Some("cdrom") {
        return Err(format!("Gate 1 FAIL: unexpected hw:cdrom payload: {hw_doc}"));
    }

    let live_probe = probe_cdrom_hardware();
    if live_probe.connected && live_probe.disc_present {
        if live_probe.tracks.is_empty() || !live_probe.dae_ok {
            return Err(format!(
                "Gate 1 FAIL: physical CD present on {} ({}) but TOC/DAE failed: {:?}",
                live_probe.device, live_probe.vendor_model, live_probe.error
            ));
        }
    }

    // 4. Deterministic PCM VU/waveform analyzer + `CdAudioSession` state machine verification
    let mut pcm = Vec::with_capacity(512 * 4);
    for i in 0..512i32 {
        let l = ((i * 61) % 16384) as i16;
        let r = ((i * 37) % 8192) as i16;
        pcm.extend_from_slice(&l.to_le_bytes());
        pcm.extend_from_slice(&r.to_le_bytes());
    }
    let (pl, pr, [vl, vr], wave) = analyze_pcm_chunk(&pcm);
    if pl == 0 || pr == 0 || vl <= vr || wave.iter().all(|&b| b == 0) {
        return Err(format!(
            "Gate 1 FAIL: PCM VU analyzer unexpected result pl={pl} pr={pr} vu=({vl},{vr})"
        ));
    }

    let sim_probe = CdDriveProbe {
        connected: true,
        device: "/dev/sr0".into(),
        vendor_model: "Synthetic Optical CD".into(),
        usb_path: "usb3/sim".into(),
        audio_sink: "PipeWire Test".into(),
        disc_present: true,
        disc_id: "3802f205".into(),
        total_frames: 56675,
        total_duration: format_mm_ss(56675),
        dae_ok: true,
        probe_peak_l: pl,
        probe_peak_r: pr,
        tracks: vec![
            CdTrackInfo {
                num: 1,
                start_lba: 0,
                frames: 19679,
                secs: 262,
                duration: "04:22".into(),
                is_audio: true,
            },
            CdTrackInfo {
                num: 2,
                start_lba: 19679,
                frames: 13059,
                secs: 174,
                duration: "02:54".into(),
                is_audio: true,
            },
        ],
        error: None,
    };
    let sim_sess = CdAudioSession::open_with_probe(sim_probe, false);
    sim_sess.apply_tool_state(&json!({ "cmd": "toggle", "cmd_seq": 1 }));
    if !sim_sess.is_playing() {
        return Err("Gate 1 FAIL: CdAudioSession toggle did not start playback".into());
    }
    sim_sess.apply_tool_state(&json!({ "cmd": "next", "cmd_seq": 2 }));
    if sim_sess.snapshot_json()["track"] != 2 {
        return Err("Gate 1 FAIL: CdAudioSession next did not advance to track 2".into());
    }
    sim_sess.apply_tool_state(&json!({ "cmd": "stop", "cmd_seq": 3 }));
    if sim_sess.is_playing() {
        return Err("Gate 1 FAIL: CdAudioSession stop did not halt playback".into());
    }

    // 5. `/proc/self/maps` audit: 0 RWX, 0 libcuda, 0 libpython
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate 1 FAIL: /proc/self/maps dirty: {maps:?}"));
    }

    println!(
        "[Gate 1 PASS] taint_dual_layer=TaintEscalationDenied | hw_probe=(connected={}, disc={}, tracks={}, dae_ok={}) | pcm_vu=({vl},{vr}) | rwxp=0 libcuda=0",
        live_probe.connected,
        live_probe.disc_present,
        live_probe.tracks.len(),
        live_probe.dae_ok,
    );

    Ok(json!({
        "gate1_pass": true,
        "taint_blocked_orchestrator_and_floor": true,
        "live_cd_connected": live_probe.connected,
        "live_cd_vendor_model": live_probe.vendor_model,
        "live_cd_disc_present": live_probe.disc_present,
        "live_cd_tracks": live_probe.tracks.len(),
        "live_cd_dae_ok": live_probe.dae_ok,
        "pcm_vu_test": [vl, vr],
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_live_qwen4_cd_player(tmp: &Path, install_shared: bool) -> Result<Value, String> {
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
        "[package]\nname = \"v46-cdrom-demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws_repo.join("src/lib.rs"),
        "pub fn frames_to_secs(frames: u32) -> u32 { frames / 75 }\n",
    )
    .map_err(|e| e.to_string())?;

    let orch = WasmTurnOrchestrator::load_default()?;
    let store = WasmToolStore::open(tmp.join("gate2-tools"))?;
    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    let repo_ctx = build_compact_repo_context(&ws_repo);

    let mut mgr = WorkspaceManager::new(tmp.join("gate2-state"))?;
    mgr.open_workspace_with_system_prompt(
        "v46-cdrom",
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

    let mut traces = Vec::new();

    // Turn 1: Live USB Audio CD hardware connectivity probe via `read_file(path="hw:cdrom")`
    let prompt_probe = "Call `read_file` with `path=\"hw:cdrom\"` to run a live hardware connectivity check on the connected USB Audio CD drive, audio sink, Red Book TOC tracks, and digital audio extraction status, then report what you found.";
    let tm1 = mgr.ask_streaming_with_tools(
        prompt_probe,
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        Some(&store),
        1024,
        4,
        |_| {},
        |tr| traces.push(tr.to_string()),
    )?;
    if !tm1.tool_calls_executed.iter().any(|c| c == "read_file") {
        return Err(format!(
            "Gate 2 FAIL: Turn 1 did not call read_file(hw:cdrom); calls={:?} answer={:?}",
            tm1.tool_calls_executed, tm1.answer
        ));
    }

    // Turn 2 (on the same live CoW KV+SSM branch, with `[hw:cdrom]` already in context):
    // Forge interactive 240x160 Kitty `cd_deck` WASIp2 player and invoke it on `hw:cdrom`.
    let prompt_forge = "\
Using the `hw:cdrom` JSON fields now in context, use `forge_wasm_tool` to create `cd_deck` (description: \"Interactive 240x160 P6 Kitty USB Audio CD player for hw:cdrom\", zero external crates, plain `fn` helpers taking `&mut [u8]`):
- Extract brace-balanced slices for `\"hw\":`, `\"state\":`, and `\"event\":` separately; parse string fields by searching for `format!(\"\\\"{}\\\":\\\"\", key)` and slicing after that prefix.
- Read `playing`, `track` (default 1), `track_count` (default 5), `lba`, `elapsed_s`, `track_s` (default 262), `progress_pct`, `vu_l`, `vu_r`, and `wave` (`[16]`) from `\"hw\"` (falling back to `\"state\"` for `playing`/`track`, and `cmd_seq` from `\"state\"`); keep `vu_l`/`vu_r`/`wave` at 0 when `!playing`.
- On `event` `\"pointerdown\"` at `(x,y)` (or `key`): `x` in `84..=156, y` in `122..=156` toggles `playing = !playing`, `cmd = \"toggle\"`, `cmd_seq += 1`; `x` in `12..=78, y` in `122..=156` sets prev track, `playing = true`, `cmd = \"prev\"`, `cmd_seq += 1`; `x` in `162..=228, y` in `122..=156` sets next track `(track % track_count) + 1`, `playing = true`, `cmd = \"next\"`, `cmd_seq += 1`; `y` in `26..=46, x` in `104..=229` (`25px` per badge `1..=5`) selects that track with `playing = true`, `cmd = \"play\"`, `cmd_seq += 1`; `y` in `102..=118, x` in `16..=224` seeks `seek_pct = ((x - 16) * 100 / 208).min(99)`, `cmd = \"seek\"`, `cmd_seq += 1`.
- Write valid Netpbm `P6` (`P6\\n# state: {\"playing\":...,\"track\":...,\"cmd\":\"...\",\"cmd_seq\":...}\\n# fps: <8 if playing else 0>\\n240 160\\n255\\n` + `240*160*3` RGB bytes) showing: top bar (`01/05` track + `MM:SS` using accurate 3x5 digits), left cyan/violet CD disc (`center=(52,64), r=32`, rotating with `lba`, small red pickup dot), right 5 track badges + `VU L`/`VU R` LED bars + 16 `wave` bars, progress bar (`y: 104..116`), and `[ |<< ]` / `[ >PLAY | ||PAUSE ]` / `[ >>| ]` buttons (`y: 124..154`).
- Pass `test_input` `{}` and `expected_output_substr` `P6`, then call `invoke_wasm_tool` on `cd_deck` with `path=\"hw:cdrom\"` and confirm.";

    let mut pre_last_turn_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
    let mut tm2 = mgr.ask_streaming_with_tools(
        prompt_forge,
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        Some(&store),
        8192,
        8,
        |_| {},
        |tr| traces.push(tr.to_string()),
    )?;
    if store.has_tool("cd_deck")
        && !tm2
            .tool_calls_executed
            .iter()
            .any(|c| c == "cd_deck" || c == "invoke_wasm_tool")
    {
        pre_last_turn_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
        let tm3 = mgr.ask_streaming_with_tools(
            "Call `invoke_wasm_tool` with `name=\"cd_deck\"` and `path=\"hw:cdrom\"` now and confirm.",
            &mut engine,
            &mut pools,
            &tok,
            &orch,
            Some(&store),
            2048,
            4,
            |_| {},
            |tr| traces.push(tr.to_string()),
        )?;
        tm2.tool_steps += tm3.tool_steps;
        tm2.tool_calls_executed.extend(tm3.tool_calls_executed);
        tm2.answer = format!("{}\n{}", tm2.answer.trim(), tm3.answer.trim());
    }

    let mut all_calls = tm1.tool_calls_executed.clone();
    all_calls.extend(tm2.tool_calls_executed.clone());
    let combined_steps = tm1.tool_steps + tm2.tool_steps;
    let combined_answer = format!("[Turn 1 Probe]\n{}\n\n[Turn 2 Forge]\n{}", tm1.answer.trim(), tm2.answer.trim());
    let avg_tok_s = tm2.decode_tok_s;

    let forged_cd = store.has_tool("cd_deck");
    let invoked_cd = all_calls
        .iter()
        .any(|c| c == "cd_deck" || c == "invoke_wasm_tool");
    if !forged_cd || !invoked_cd {
        return Err(format!(
            "Gate 2 FAIL: expected Qwen4 to forge cd_deck and invoke it; calls={all_calls:?} traces={traces:?} answer={combined_answer:?}"
        ));
    }

    // Verify 0 network / 0 FS imports on Qwen4-forged `cd_deck`
    let inspect = store.inspect_tool("cd_deck")?;
    if !inspect.static_inspection.network_imports.is_empty()
        || !inspect.static_inspection.filesystem_imports.is_empty()
    {
        return Err(format!(
            "Gate 2 FAIL: forbidden WASI import in cd_deck: net={:?} fs={:?}",
            inspect.static_inspection.network_imports,
            inspect.static_inspection.filesystem_imports
        ));
    }

    // Drive Qwen4-forged `cd_deck` through the `63x28` Haven Kitty `/gfx` loop!
    // `placement_cells_for_frame(63, 28, 240, 160)` -> `(62, 21)`:
    // PLAY `(120, 138)` -> `col = 32`, `row = 20`; NEXT `(194, 138)` -> `col = 51`, `row = 20`.
    let play_col = 32u16;
    let play_row = 20u16;
    let (mapped_px, mapped_py) = map_cell_to_frame_pixel(play_col, play_row, 63, 28, 240, 160);
    if !(84..=156).contains(&mapped_px) || !(122..=156).contains(&mapped_py) {
        return Err(format!(
            "Gate 2 FAIL: cell ({play_col},{play_row}) mapped to ({mapped_px},{mapped_py}) outside PLAY hitbox"
        ));
    }
    let next_col = 51u16;
    let next_row = 20u16;

    let mut evs = VecDeque::from(vec![
        TermInputEvent::Pointer {
            kind: "pointerdown",
            col: play_col,
            row: play_row,
            button: 0,
        },
        TermInputEvent::Pointer {
            kind: "pointerdown",
            col: next_col,
            row: next_row,
            button: 0,
        },
        TermInputEvent::Quit,
    ]);
    let mut kitty_stream = Vec::new();
    let gfx_stats = run_gfx_loop_with_poller(
        &store,
        "cd_deck",
        None,
        None,
        TermGfxEnv {
            protocol: TermGfxProtocol::Kitty,
            is_mutiny: false,
            in_tmux: true,
            tmux_passthrough_enabled: true,
            cols: 63,
            rows: 28,
        },
        &mut kitty_stream,
        None,
        |_| evs.pop_front(),
    )?;

    if gfx_stats.frames_rendered != 3
        || gfx_stats.last_state.get("playing").and_then(Value::as_bool) != Some(true)
        || gfx_stats.last_state.get("track").and_then(Value::as_u64) != Some(2)
    {
        return Err(format!(
            "Gate 2 FAIL: cd_deck touch transport state mismatch: frames={} state={}",
            gfx_stats.frames_rendered, gfx_stats.last_state
        ));
    }

    // Install the touch-verified Qwen4-forged `cd_deck` into `~/.local/share/crucible/tools` when requested
    let mut installed_sha: Option<String> = None;
    if install_shared {
        if let Some(ref rust_src) = inspect.rust_source {
            let shared_store = WasmToolStore::open_default()?;
            if shared_store.has_tool("cd_deck") {
                if let Ok(prev_out) = shared_store.invoke_tool("cd_deck", b"{}") {
                    if crucible_serve::wasm_ui_server::parse_ppm_p6(&prev_out.stdout_bytes).is_none() {
                        let _ = shared_store.rollback_tool("cd_deck");
                    }
                }
            }
            let forged_shared = shared_store.forge_tool(
                "cd_deck",
                &inspect.entry.description,
                rust_src,
                "{\"state\":{},\"event\":{\"type\":\"pointerdown\",\"x\":120,\"y\":138}}",
                "\"playing\":true",
            )?;
            installed_sha = Some(forged_shared.entry.sha256);
        }
    }

    // Verify ledger.jsonl contains zero binary U+FFFD bloat
    let ledger_raw =
        fs::read_to_string(tmp.join("gate2-state/v46-cdrom/ledger.jsonl")).map_err(|e| e.to_string())?;
    if ledger_raw.contains('\u{fffd}') {
        return Err("Gate 2 FAIL: binary U+FFFD leaked into ledger.jsonl".into());
    }

    // CoW rollback check (`0.000e0` across 248,320 logits) + clean GPU slab release
    let _ = mgr.rollback_workspace(None, &engine, &mut pools)?;
    let post_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
    let rollback_diff = max_abs_diff_f32(&pre_last_turn_logits, &post_logits);
    if rollback_diff != 0.0 {
        return Err(format!(
            "Gate 2 FAIL: CoW rollback diff {rollback_diff:.3e} != 0.0"
        ));
    }
    let _ = pre_logits;

    mgr.close_all(&engine, &mut pools);
    let post_slabs = pools.live_slabs_all();
    if post_slabs.iter().any(|&s| s != 0) {
        return Err(format!("Gate 2 FAIL: leaked GPU slabs {post_slabs:?}"));
    }

    println!(
        "[Gate 2 PASS] model={} load={load_s:.2}s steps={} tok_s={:.1} traces={traces:?} | cd_deck=({}B, fuel={}, state={}) | kitty_tmux_bytes={} | cow_rollback={rollback_diff:.3e} | slabs={post_slabs:?}",
        disc.display_name,
        combined_steps,
        avg_tok_s,
        inspect.entry.byte_len,
        inspect.entry.max_selftest_fuel,
        gfx_stats.last_state,
        kitty_stream.len(),
    );
    println!("[Qwen4 Summary] {}", combined_answer.trim());

    Ok(json!({
        "gate2_pass": true,
        "model": disc.display_name,
        "load_s": load_s,
        "tool_steps": combined_steps,
        "decode_tok_s": avg_tok_s,
        "traces": traces,
        "qwen4_summary": combined_answer.trim(),
        "cd_deck_wasm_bytes": inspect.entry.byte_len,
        "cd_deck_selftest_fuel": inspect.entry.max_selftest_fuel,
        "cd_deck_wasi_imports": inspect.static_inspection.imports,
        "cd_deck_touch_state": gfx_stats.last_state,
        "installed_shared_sha256": installed_sha,
        "kitty_tmux_stream_bytes": kitty_stream.len(),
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
        "Live Single-5090 Qwen4 USB Audio CD Connectivity + Kitty Player"
    };
    println!("=== Crucible V46 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("crucible-v46-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_qwen4_cd_player(&tmp, install_shared)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v46-after-cpu.json"
    } else {
        "/tmp/v46-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V46",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V46 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
