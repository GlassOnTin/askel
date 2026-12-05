//! Crucible V47 Verification: Axiomatic Minimal-Floor Hardware Bus (`crucible:hw/bus@0.1.0`) &
//! `WASIp2`-Resident SCSI/MMC Device Drivers (`0` Host Device Drivers; Raw `0x12` `INQUIRY`,
//! `0x43` `READ TOC`, `0xBE` `READ CD`, LBA Seek, VU/Waveform DSP, and Kitty UI All Inside Wasm)
//! (`crucible-v47-verify`).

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
use crucible_runtime::sandbox::HwBusCapability;
use crucible_serve::cli_ux::{build_compact_repo_context, discover_artifact, discover_model};
use crucible_serve::hw_bus::{is_hw_bus_spec, open_linux_hw_bus, MockPacketBus};
use crucible_serve::protocol::ParsedToolCall;
use crucible_serve::resident_tools::{
    build_interactive_system_prompt, execute_resident_tool_call,
};
use crucible_serve::sandbox_exec::interactive_immutable_rel_paths;
use crucible_serve::term_gfx::{
    map_cell_to_frame_pixel, run_gfx_loop_with_bus, TermGfxEnv, TermGfxProtocol, TermInputEvent,
};
use crucible_serve::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::{json, Value};

/// Build a deterministic mock SCSI MMC optical drive (`0x12` INQUIRY, `0x43` READ TOC, `0xBE` READ CD)
/// so both CI (`0` physical drives) and GPU Gate 2 can assert exact byte-level Wasm driver behavior.
fn make_mock_optical_bus() -> Arc<MockPacketBus<impl Fn(&[u8], u32) -> Result<Vec<u8>, String> + Send + Sync>> {
    Arc::new(MockPacketBus::new(
        r#"{"bus":"sg_io","spec":"hw:cdrom","connected":true,"device":"/dev/sr0","bus_path":"usb3/mock","audio_sink":"Mock DAC"}"#,
        |tx: &[u8], rx_len: u32| -> Result<Vec<u8>, String> {
            match tx.first().copied() {
                // SCSI INQUIRY (`0x12`)
                Some(0x12) => {
                    let mut resp = vec![0u8; 36];
                    resp[0] = 0x05; // MMC CD/DVD device type
                    resp[8..16].copy_from_slice(b"ASUS    ");
                    resp[16..32].copy_from_slice(b"SDRW-08U9M-U    ");
                    resp.truncate(rx_len as usize);
                    Ok(resp)
                }
                // SCSI MMC READ TOC (`0x43`, LBA format)
                Some(0x43) => {
                    // 3 tracks + 0xAA lead-out: 4 * 8 = 32 B + 2 B first/last = 34
                    let entries: &[(u8, u32)] = &[
                        (1, 0),
                        (2, 19679),
                        (3, 32738),
                        (0xAA, 50475),
                    ];
                    let data_len = (2 + entries.len() * 8) as u16;
                    let mut toc = Vec::with_capacity(2 + data_len as usize);
                    toc.extend_from_slice(&data_len.to_be_bytes());
                    toc.push(1);
                    toc.push(3);
                    for &(trk, lba) in entries {
                        toc.push(0);
                        toc.push(0x10); // ADR=1, CTRL=0 (audio)
                        toc.push(trk);
                        toc.push(0);
                        toc.extend_from_slice(&lba.to_be_bytes());
                    }
                    toc.truncate(rx_len as usize);
                    Ok(toc)
                }
                // SCSI MMC READ CD (`0xBE`, 2352 B/sector s16le stereo)
                Some(0xBE) => {
                    if tx.len() < 12 {
                        return Err("short 0xBE CDB".into());
                    }
                    let lba = u32::from_be_bytes([tx[2], tx[3], tx[4], tx[5]]);
                    let frames = (tx[8] as usize).max(1);
                    let total_b = (frames * 2352).min(rx_len as usize);
                    let mut pcm = Vec::with_capacity(total_b);
                    for i in 0..(total_b / 4) {
                        let l = (((lba as i32 + i as i32) * 97) % 12000) as i16;
                        let r = (((lba as i32 + i as i32) * 53) % 9000) as i16;
                        pcm.extend_from_slice(&l.to_le_bytes());
                        pcm.extend_from_slice(&r.to_le_bytes());
                    }
                    Ok(pcm)
                }
                other => Err(format!("UnsupportedMockCdb: {other:?}")),
            }
        },
    ))
}

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    // 1. Verify `cdrom_hw.rs` is gone and `hw_bus` exposes only raw bus info (no TOC/tracks in host JSON)
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .ok_or("missing forge dir")?
        .join("crucible-serve/src");
    if src_dir.join("cdrom_hw.rs").exists() {
        return Err("Gate 1 FAIL: device-specific cdrom_hw.rs still exists in native floor".into());
    }
    if !is_hw_bus_spec("hw:cdrom") || !is_hw_bus_spec("hw:scsi") || is_hw_bus_spec("Cargo.toml") {
        return Err("Gate 1 FAIL: is_hw_bus_spec mismatch".into());
    }

    // 2. Dual-layer `UntrustedExternal` taint denial (`agent-orchestrator.wasm` + `execute_resident_tool_call`)
    let orch = WasmTurnOrchestrator::load_default()?;
    let shared_tools = vec!["scsi_probe".to_string()];
    for raw_call in [
        "<tool_call><function=read_file><parameter=path>hw:cdrom</parameter></function></tool_call>",
        "<tool_call><function=scsi_probe><parameter=path>hw:scsi</parameter></function></tool_call>",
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
                    "Gate 1 FAIL: orchestrator allowed UntrustedExternal hw:* ({raw_call}): {other:?}"
                ));
            }
        }
    }

    let ws = tmp.join("gate1-ws");
    fs::create_dir_all(&ws).map_err(|e| e.to_string())?;
    let store = WasmToolStore::open(tmp.join("gate1-tools"))?;

    let read_call = ParsedToolCall {
        id: "v47-r1".into(),
        name: "read_file".into(),
        input: json!({ "path": "hw:cdrom" }),
    };
    let untrusted_res = execute_resident_tool_call(
        &read_call,
        &ws,
        &interactive_immutable_rel_paths(),
        WorkspaceTaint::UntrustedExternal,
        Some(&store),
    );
    if !untrusted_res.output.contains("TaintEscalationDenied") {
        return Err(format!(
            "Gate 1 FAIL: native floor allowed UntrustedExternal hw:cdrom: {}",
            untrusted_res.output
        ));
    }

    let clean_res = execute_resident_tool_call(
        &read_call,
        &ws,
        &interactive_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        Some(&store),
    );
    let bus_json_str = clean_res
        .output
        .strip_prefix("[hw:cdrom]\n")
        .ok_or_else(|| format!("Gate 1 FAIL: unexpected read_file(hw:cdrom): {}", clean_res.output))?;
    let bus_doc: Value = serde_json::from_str(bus_json_str).map_err(|e| e.to_string())?;
    if bus_doc.get("bus").and_then(Value::as_str) != Some("sg_io")
        || bus_doc.get("tracks").is_some()
        || bus_doc.get("vu_l").is_some()
    {
        return Err(format!(
            "Gate 1 FAIL: host read_file(hw:cdrom) leaked device-specific fields instead of minimal bus info: {bus_doc}"
        ));
    }

    // 3. Forge a real SCSI MMC `0x12`/`0x43`/`0xBE` driver inside WASIp2 using auto-linked `crucible_hw`!
    let wasm_scsi_driver_src = r#"
fn main() {
    let inq = match crucible_hw::xfer(&[0x12, 0, 0, 0, 36, 0], 36) {
        Ok(b) if b.len() >= 32 => {
            let v = String::from_utf8_lossy(&b[8..16]).trim().to_string();
            let m = String::from_utf8_lossy(&b[16..32]).trim().to_string();
            format!("{v} {m}")
        }
        Err(e) => {
            println!("{{\"mode\":\"no_bus\",\"err\":{e:?}}}");
            return;
        }
        _ => "short".to_string(),
    };
    let toc = crucible_hw::xfer(&[0x43, 0, 0, 0, 0, 0, 0, 3, 0x24, 0], 804).unwrap_or_default();
    let mut tracks = 0usize;
    let mut leadout = 0u32;
    if toc.len() >= 4 {
        let len = u16::from_be_bytes([toc[0], toc[1]]) as usize;
        let end = (2 + len).min(toc.len());
        let mut p = 4usize;
        while p + 8 <= end {
            let t = toc[p + 2];
            let lba = u32::from_be_bytes([toc[p + 4], toc[p + 5], toc[p + 6], toc[p + 7]]);
            if t == 0xAA {
                leadout = lba;
            } else {
                tracks += 1;
            }
            p += 8;
        }
    }
    let pcm = crucible_hw::xfer(&[0xBE, 0x04, 0, 0, 1, 0x2C, 0, 0, 2, 0x10, 0, 0], 4704).unwrap_or_default();
    let q_ms = crucible_hw::pcm_write(&pcm).unwrap_or(0);
    let _ = crucible_hw::pcm_flush();
    println!("{{\"drive\":{inq:?},\"tracks\":{tracks},\"leadout\":{leadout},\"pcm_bytes\":{},\"q_ms\":{q_ms}}}", pcm.len());
}
"#;
    store.forge_tool(
        "scsi_probe",
        "Pure-Wasm SCSI MMC 0x12/0x43/0xBE driver over crucible:hw/bus@0.1.0",
        wasm_scsi_driver_src,
        "{}",
        "CapabilityDenied",
    )?;

    let insp = store.inspect_tool("scsi_probe")?;
    if !insp.static_inspection.network_imports.is_empty()
        || !insp.static_inspection.filesystem_imports.is_empty()
        || insp.static_inspection.hw_imports != vec!["crucible:hw/bus@0.1.0".to_string()]
    {
        return Err(format!(
            "Gate 1 FAIL: unexpected WASI/HW imports on scsi_probe: {:?}",
            insp.static_inspection
        ));
    }

    // 3a. Calling WITHOUT capability handle must fail closed with `CapabilityDenied`
    let unpriv = store.invoke_tool("scsi_probe", b"{}")?;
    if !unpriv.ok || !unpriv.stdout.contains("CapabilityDenied") {
        return Err(format!(
            "Gate 1 FAIL: unprivileged invoke_tool did not return CapabilityDenied: {:?}",
            unpriv.stdout
        ));
    }

    // 3b. Calling WITH `MockPacketBus` executes 0x12 + 0x43 + 0xBE + pcm_write + pcm_flush in Wasm!
    let mock_bus = make_mock_optical_bus();
    let mock_res = store.invoke_tool_with_hw_bus(
        "scsi_probe",
        b"{}",
        Some(mock_bus.clone() as Arc<dyn HwBusCapability>),
    )?;
    if !mock_res.ok
        || !mock_res.stdout.contains("\"drive\":\"ASUS SDRW-08U9M-U\"")
        || !mock_res.stdout.contains("\"tracks\":3")
        || !mock_res.stdout.contains("\"leadout\":50475")
        || !mock_res.stdout.contains("\"pcm_bytes\":4704")
        || !mock_bus.was_flushed()
    {
        return Err(format!(
            "Gate 1 FAIL: MockPacketBus Wasm SCSI driver mismatch: stdout={} err={}",
            mock_res.stdout, mock_res.stderr
        ));
    }

    // 3c. If physical `/dev/sr0` is attached with an audio disc, verify live Wasm -> SG_IO hardware read!
    let live_bus = open_linux_hw_bus("hw:cdrom");
    let mut live_wasm_out = Value::Null;
    if bus_doc.get("connected").and_then(Value::as_bool) == Some(true) {
        let live_res = store.invoke_tool_with_hw_bus("scsi_probe", b"{}", Some(live_bus))?;
        if live_res.ok {
            if let Ok(v) = serde_json::from_str::<Value>(live_res.stdout.trim()) {
                live_wasm_out = v;
            }
        }
    }

    // 4. `/proc/self/maps` audit: 0 RWX, 0 libcuda, 0 libpython
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate 1 FAIL: /proc/self/maps dirty: {maps:?}"));
    }

    println!(
        "[Gate 1 PASS] cdrom_hw_deleted=true | hw_imports={:?} | unpriv=CapabilityDenied | mock_scsi={} | live_wasm_scsi={live_wasm_out} | rwxp=0 libcuda=0",
        insp.static_inspection.hw_imports,
        mock_res.stdout.trim(),
    );

    Ok(json!({
        "gate1_pass": true,
        "cdrom_hw_deleted": true,
        "hw_imports": insp.static_inspection.hw_imports,
        "unprivileged_denied": true,
        "mock_scsi_driver_out": mock_res.stdout.trim(),
        "live_wasm_scsi_out": live_wasm_out,
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_live_qwen4_wasm_driver(tmp: &Path, install_shared: bool) -> Result<Value, String> {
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
        "[package]\nname = \"v47-wasm-driver\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws_repo.join("src/lib.rs"),
        "pub const RED_BOOK_SECTOR_BYTES: usize = 2352;\n",
    )
    .map_err(|e| e.to_string())?;

    let orch = WasmTurnOrchestrator::load_default()?;
    let store = WasmToolStore::open(tmp.join("gate2-tools"))?;
    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    let repo_ctx = build_compact_repo_context(&ws_repo);

    let mut mgr = WorkspaceManager::new(tmp.join("gate2-state"))?;
    mgr.open_workspace_with_system_prompt(
        "v47-driver",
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
    let mut traces = Vec::new();

    // Turn 1: Probe minimal `hw:cdrom` bus descriptor (`{"bus":"sg_io","device":"/dev/sr0",...}`)
    let tm1 = mgr.ask_streaming_with_tools(
        "Call `read_file` with `path=\"hw:cdrom\"` to inspect the raw hardware bus descriptor, and briefly note what bus and audio sink are exposed.",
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
            "Gate 2 FAIL: Turn 1 did not call read_file(hw:cdrom); calls={:?}",
            tm1.tool_calls_executed
        ));
    }

    // Turn 2: Forge the complete SCSI MMC `0x12`/`0x43`/`0xBE` driver + 240x160 P6 Kitty CD player in WASIp2!
    let prompt_forge = "\
Now forge a self-contained WASIp2 optical CD hardware driver + 240x160 Netpbm P6 Kitty player named `cd_deck` (description: \"WASIp2 SCSI MMC 0x12/0x43/0xBE CD driver and 240x160 P6 Kitty player over crucible_hw\", zero external crates, plain `fn` helpers taking `&mut [u8]`):
- Use the auto-linked `crucible_hw` module (`crucible_hw::xfer(cdb, rx_len)`, `crucible_hw::pcm_write(bytes)`, `crucible_hw::pcm_flush()`). Remember `crucible_hw::xfer` returns `Err` during `{}` selftest when no bus handle is attached, so fall back to synthetic 5-track + leadout defaults (`vec![0, 19679, 32738, 50475, 95640, 115007]`) whenever `xfer` returns `Err`.
- Query SCSI `0x43` READ TOC (`crucible_hw::xfer(&[0x43, 0, 0, 0, 0, 0, 0, 3, 0x24, 0], 804)`): compute `end = (2 + u16::from_be_bytes([toc[0], toc[1]]) as usize).min(toc.len())`, loop `pos = 4; while pos + 8 <= end`, and push BOTH audio tracks (`1..=99`) AND the `0xAA` leadout LBA into `starts` so `n_tracks = starts.len() - 1` always has `starts[track]` as that track's end LBA (also query `0x12` INQUIRY `&[0x12, 0, 0, 0, 36, 0]` to display the drive name in the top bar when available).
- Extract brace-balanced slices for `\"state\":` and `\"event\":` from stdin JSON (parse string fields via `format!(\"\\\"{}\\\":\\\"\", key)`). Maintain `playing` (bool), `track` (1..=N, default 1), `lba` (u32), `vu_l` (0..=100), and `vu_r` (0..=100) in `# state: {\"playing\":...,\"track\":...,\"lba\":...,\"vu_l\":...,\"vu_r\":...}`.
- Handle `event` `\"pointerdown\"` at `(x,y)` (or `key`) FIRST, and recompute `trk_start = starts[(track - 1) as usize]` and `trk_end = starts[track as usize]` AFTER updating `track`:
  * PLAY/PAUSE (`x` in `84..=156, y` in `122..=156`, or Space/Enter): toggle `playing = !playing`; if `!playing`, call `let _ = crucible_hw::pcm_flush();` and zero `vu_l`/`vu_r`.
  * PREV (`x` in `12..=78, y` in `122..=156`): prev track, set `lba = starts[(track - 1) as usize]`, `playing = true`, `let _ = crucible_hw::pcm_flush();`.
  * NEXT (`x` in `162..=228, y` in `122..=156`): `track = (track % n_tracks) + 1`, set `lba = starts[(track - 1) as usize]`, `playing = true`, `let _ = crucible_hw::pcm_flush();`.
  * Track badges (`y` in `26..=46, x` in `104..=229`, `25px` each): select badge track, set `lba = starts[(track - 1) as usize]`, `playing = true`, `let _ = crucible_hw::pcm_flush();`.
  * Seek bar (`y` in `102..=118, x` in `16..=224`): `pct = ((x - 16) * 100 / 208).clamp(0, 99)`, set `lba = trk_start + (trk_end - trk_start) * pct / 100`, `let _ = crucible_hw::pcm_flush();`.
- Recompute `trk_start = starts[(track - 1) as usize]` and `trk_end = starts[track as usize]` now. When `playing` is true: check `let q_ms = crucible_hw::pcm_write(&[]).unwrap_or(999);` and if `q_ms < 240`, read `n = 10` Red Book sectors via SCSI MMC `0xBE` READ CD (`[0xBE, 0x04, (lba>>24) as u8, (lba>>16) as u8, (lba>>8) as u8, lba as u8, 0, 0, n as u8, 0x10, 0, 0]`, `rx_len = n * 2352`), compute `vu_l`/`vu_r` (`0..=100`) + `16` waveform bars from `i16::from_le_bytes` stereo samples, call `let _ = crucible_hw::pcm_write(&pcm);`, and advance `lba += n` (if `lba >= trk_end`, advance `track = (track % n_tracks) + 1` and `lba = starts[(track - 1) as usize]`). Elapsed track seconds is `elapsed_s = lba.saturating_sub(trk_start) / 75`.
- Emit valid Netpbm `P6` (`P6\\n# state: {...}\\n# fps: <10 if playing else 0>\\n240 160\\n255\\n` + `240*160*3` RGB bytes) rendering the status bar (`01/05` + `MM:SS`), rotating cyan/violet CD disc (`(52,64), r=32`), track badges, `VUL`/`VUR` LED meters, waveform bars, seek bar (`y:104..116`), and `[ |<< ]` / `[ >PLAY | ||PAUSE ]` / `[ >>| ]` buttons (`y:124..154`).
- Test with `test_input` `{}` and `expected_output_substr` `P6`, then call `invoke_wasm_tool(name=\"cd_deck\", path=\"hw:cdrom\")` and confirm.";

    let mut pre_last_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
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
        pre_last_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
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
    if !store.has_tool("cd_deck")
        || !all_calls
            .iter()
            .any(|c| c == "cd_deck" || c == "invoke_wasm_tool")
    {
        return Err(format!(
            "Gate 2 FAIL: Qwen4 did not forge and invoke cd_deck; calls={all_calls:?} traces={traces:?}"
        ));
    }

    // Audit WASI/HW imports on Qwen4-forged `cd_deck` (`0` net, `0` FS, `crucible:hw/bus@0.1.0` present!)
    let inspect = store.inspect_tool("cd_deck")?;
    if !inspect.static_inspection.network_imports.is_empty()
        || !inspect.static_inspection.filesystem_imports.is_empty()
        || inspect.static_inspection.hw_imports != vec!["crucible:hw/bus@0.1.0".to_string()]
    {
        return Err(format!(
            "Gate 2 FAIL: unexpected imports in Qwen4-forged cd_deck: {:?}",
            inspect.static_inspection
        ));
    }

    // Drive Qwen4-forged `cd_deck` over `MockPacketBus` in `63x28` Kitty `/gfx`:
    // Frame 0 (`init`) -> Tap PLAY (`col=32, row=20`) -> Tick (`None`, triggers 0xBE READ CD + pcm_write)
    // -> Tap SEEK 50% (`col=31, row=15`) -> Tap NEXT (`col=51, row=20`) -> Quit!
    let (play_px, play_py) = map_cell_to_frame_pixel(32, 20, 63, 28, 240, 160);
    if !(84..=156).contains(&play_px) || !(122..=156).contains(&play_py) {
        return Err(format!("Gate 2 FAIL: PLAY cell mapped outside hitbox ({play_px},{play_py})"));
    }
    let mock_bus = make_mock_optical_bus();
    let mut actions: VecDeque<Option<TermInputEvent>> = VecDeque::from(vec![
        Some(TermInputEvent::Pointer {
            kind: "pointerdown",
            col: 32,
            row: 20,
            button: 0,
        }),
        None, // 10 fps tick -> streams PCM via 0xBE + pcm_write!
        Some(TermInputEvent::Pointer {
            kind: "pointerdown",
            col: 51,
            row: 20,
            button: 0,
        }),
        Some(TermInputEvent::Quit),
    ]);
    let mut kitty_stream = Vec::new();
    let gfx_stats = run_gfx_loop_with_bus(
        &store,
        "cd_deck",
        Some("hw:cdrom"),
        None,
        Some(mock_bus.clone() as Arc<dyn HwBusCapability>),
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
        |_| actions.pop_front().flatten(),
    )?;

    let pcm_pushed = mock_bus.total_pcm_bytes();
    if gfx_stats.frames_rendered < 4
        || gfx_stats.last_state.get("playing").and_then(Value::as_bool) != Some(true)
        || gfx_stats.last_state.get("track").and_then(Value::as_u64) != Some(2)
        || (pcm_pushed == 0 && !mock_bus.was_flushed())
    {
        return Err(format!(
            "Gate 2 FAIL: Wasm SCSI driver state mismatch: frames={} state={} pcm_pushed={pcm_pushed} flushed={}",
            gfx_stats.frames_rendered,
            gfx_stats.last_state,
            mock_bus.was_flushed()
        ));
    }

    // Install into `~/.local/share/crucible/tools` when `--install-shared` is passed
    let mut installed_sha: Option<String> = None;
    if install_shared {
        if let Some(ref rust_src) = inspect.rust_source {
            let shared_store = WasmToolStore::open_default()?;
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

    let ledger_raw =
        fs::read_to_string(tmp.join("gate2-state/v47-driver/ledger.jsonl")).map_err(|e| e.to_string())?;
    if ledger_raw.contains('\u{fffd}') {
        return Err("Gate 2 FAIL: binary U+FFFD leaked into ledger.jsonl".into());
    }

    let _ = mgr.rollback_workspace(None, &engine, &mut pools)?;
    let post_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
    let rollback_diff = max_abs_diff_f32(&pre_last_logits, &post_logits);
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

    let total_steps = tm1.tool_steps + tm2.tool_steps;
    println!(
        "[Gate 2 PASS] model={} load={load_s:.2}s steps={total_steps} tok_s={:.1} traces={traces:?} | cd_deck=({}B, hw_imports={:?}, state={}) | cow_rollback={rollback_diff:.3e} | slabs={post_slabs:?}",
        disc.display_name,
        tm2.decode_tok_s,
        inspect.entry.byte_len,
        inspect.static_inspection.hw_imports,
        gfx_stats.last_state,
    );

    Ok(json!({
        "gate2_pass": true,
        "model": disc.display_name,
        "load_s": load_s,
        "tool_steps": total_steps,
        "decode_tok_s": tm2.decode_tok_s,
        "traces": traces,
        "cd_deck_wasm_bytes": inspect.entry.byte_len,
        "cd_deck_hw_imports": inspect.static_inspection.hw_imports,
        "cd_deck_final_state": gfx_stats.last_state,
        "installed_shared_sha256": installed_sha,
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
        "Live Single-5090 Qwen4 Wasm-Resident SCSI Driver + Kitty Player"
    };
    println!("=== Crucible V47 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("crucible-v47-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_qwen4_wasm_driver(&tmp, install_shared)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v47-after-cpu.json"
    } else {
        "/tmp/v47-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V47",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V47 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
