//! Crucible V49 Verification: Multi-Transport Raw Hardware Bus (`crucible:hw/bus@0.1.0` over
//! Linux `SG_IO`, `usbfs` Control/Bulk, `termios` `8N1` `!HUPCL` Serial, `gpiochip` v2, and
//! `hidraw`) + Live `WASIp2` Peripheral Synthesis (`crucible-v49-verify`).

use std::env;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::engine::HybridQwen4V17Engine;
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_engine::state_tree::GpuSlabPool;
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_runtime::sandbox::HwBusCapability;
use crucible_serve::cli_ux::{build_compact_repo_context, discover_artifact, discover_model};
use crucible_serve::hw_bus::{
    is_hw_bus_spec, open_kernel_pty_pair, open_linux_hw_bus, MockPacketBus,
};
use crucible_serve::protocol::ParsedToolCall;
use crucible_serve::resident_tools::{
    build_interactive_system_prompt, execute_resident_tool_call,
};
use crucible_serve::sandbox_exec::interactive_immutable_rel_paths;
use crucible_serve::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::wasm_ui_server::parse_ppm_p6;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::{json, Value};

const MULTI_BUS_WASM_PROBE_RS: &str = r#"
use std::io::Read;

fn cstr_trim(b: &[u8]) -> String {
    let end = b.iter().position(|&x| x == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).trim().to_string()
}

fn decode_utf16le(b: &[u8]) -> String {
    let mut u = Vec::with_capacity(b.len() / 2);
    let mut i = 0usize;
    while i + 1 < b.len() {
        u.push(u16::from_le_bytes([b[i], b[i + 1]]));
        i += 2;
    }
    String::from_utf16_lossy(&u)
}

fn main() {
    let mut _stdin = String::new();
    let _ = std::io::stdin().read_to_string(&mut _stdin);

    let info = match crucible_hw::info() {
        Ok(s) => s,
        Err(e) => {
            println!("{{\"mode\":\"no_bus\",\"err\":{e:?}}}");
            return;
        }
    };

    if info.contains("\"bus\":\"usb\"") {
        let desc = match crucible_hw::usb_descriptors(256) {
            Ok(d) => d,
            Err(e) => {
                println!("{{\"bus\":\"usb\",\"err\":{e:?}}}");
                return;
            }
        };
        if desc.len() < 18 || desc[1] != 0x01 {
            println!("{{\"bus\":\"usb\",\"err\":\"short_desc\"}}");
            return;
        }
        let vid = u16::from_le_bytes([desc[8], desc[9]]);
        let pid = u16::from_le_bytes([desc[10], desc[11]]);
        let i_prod = desc[15];
        let mut prod = String::new();
        if i_prod > 0 {
            if let Ok(sb) = crucible_hw::usb_control_in(0x80, 0x06, (0x03u16 << 8) | (i_prod as u16), 0x0409, 128) {
                if sb.len() >= 2 && sb[1] == 0x03 {
                    let slen = (sb[0] as usize).min(sb.len());
                    if slen > 2 {
                        prod = decode_utf16le(&sb[2..slen]);
                    }
                }
            }
        }
        println!("{{\"bus\":\"usb\",\"vid\":\"{vid:04x}\",\"pid\":\"{pid:04x}\",\"product\":{prod:?},\"desc_len\":{}}}", desc.len());
    } else if info.contains("\"bus\":\"serial\"") {
        match crucible_hw::xfer(b"$PING,49*\n", 128) {
            Ok(rx) => {
                let text = String::from_utf8_lossy(&rx).trim().to_string();
                println!("{{\"bus\":\"serial\",\"reply\":{text:?},\"bytes\":{}}}", rx.len());
            }
            Err(e) => println!("{{\"bus\":\"serial\",\"err\":{e:?}}}"),
        }
    } else if info.contains("\"bus\":\"gpio\"") {
        match crucible_hw::gpio_chip_info() {
            Ok(ci) if ci.len() >= 68 => {
                let name = cstr_trim(&ci[0..32]);
                let label = cstr_trim(&ci[32..64]);
                let lines = u32::from_le_bytes([ci[64], ci[65], ci[66], ci[67]]);
                let line0_flags = match crucible_hw::gpio_line_info(0) {
                    Ok(li) if li.len() >= 80 => u64::from_le_bytes([
                        li[72], li[73], li[74], li[75], li[76], li[77], li[78], li[79],
                    ]),
                    _ => 0,
                };
                println!("{{\"bus\":\"gpio\",\"name\":{name:?},\"label\":{label:?},\"lines\":{lines},\"line0_flags\":{line0_flags}}}");
            }
            Ok(ci) => println!("{{\"bus\":\"gpio\",\"err\":\"short_chipinfo_{}\"}}", ci.len()),
            Err(e) => println!("{{\"bus\":\"gpio\",\"err\":{e:?}}}"),
        }
    } else if info.contains("\"bus\":\"hidraw\"") {
        match crucible_hw::hid_report_descriptor(512) {
            Ok(rd) => {
                let usage_page = if rd.len() >= 3 && rd[0] == 0x06 {
                    u16::from_le_bytes([rd[1], rd[2]])
                } else if rd.len() >= 2 && rd[0] == 0x05 {
                    rd[1] as u16
                } else {
                    0
                };
                println!("{{\"bus\":\"hidraw\",\"rdesc_len\":{},\"usage_page\":{usage_page}}}", rd.len());
            }
            Err(e) => println!("{{\"bus\":\"hidraw\",\"err\":{e:?}}}"),
        }
    } else {
        println!("{{\"bus\":\"other\",\"info\":{info}}}");
    }
}
"#;

fn make_mock_usb_bus() -> Arc<MockPacketBus<impl Fn(&[u8], u32) -> Result<Vec<u8>, String> + Send + Sync>> {
    Arc::new(MockPacketBus::new(
        r#"{"bus":"usb","spec":"hw:usb:0483:f123","connected":true,"device":"/dev/bus/usb/009/002","vid":"0483","pid":"f123","usb_bcd":"0200"}"#,
        |tx: &[u8], rx_len: u32| -> Result<Vec<u8>, String> {
            match tx.first().copied() {
                Some(0x00) => {
                    let mut d = vec![0u8; 36];
                    d[0] = 18;
                    d[1] = 0x01; // DEVICE descriptor
                    d[2..4].copy_from_slice(&0x0200u16.to_le_bytes());
                    d[8..10].copy_from_slice(&0x0483u16.to_le_bytes());
                    d[10..12].copy_from_slice(&0xF123u16.to_le_bytes());
                    d[14] = 1;
                    d[15] = 2; // iProduct = 2
                    d[17] = 1;
                    d[18] = 9;
                    d[19] = 0x02; // CONFIG descriptor
                    d.truncate(rx_len as usize);
                    Ok(d)
                }
                Some(0x01) if tx.len() >= 7 && tx[1] == 0x80 && tx[2] == 0x06 => {
                    let utf16: Vec<u8> = "RadiaCode-102"
                        .encode_utf16()
                        .flat_map(|u| u.to_le_bytes())
                        .collect();
                    let mut out = Vec::with_capacity(2 + utf16.len());
                    out.push((2 + utf16.len()) as u8);
                    out.push(0x03);
                    out.extend_from_slice(&utf16);
                    out.truncate(rx_len as usize);
                    Ok(out)
                }
                other => Err(format!("UnsupportedMockUsbOp: {other:?}")),
            }
        },
    ))
}

fn make_mock_gpio_bus() -> Arc<MockPacketBus<impl Fn(&[u8], u32) -> Result<Vec<u8>, String> + Send + Sync>> {
    Arc::new(MockPacketBus::new(
        r#"{"bus":"gpio","spec":"hw:gpio:0","connected":true,"device":"/dev/gpiochip0"}"#,
        |tx: &[u8], _rx_len: u32| -> Result<Vec<u8>, String> {
            match tx.first().copied() {
                Some(0x01) => {
                    let mut ci = [0u8; 68];
                    ci[0..9].copy_from_slice(b"gpiochip0");
                    ci[32..43].copy_from_slice(b"AMDI0030:00");
                    ci[64..68].copy_from_slice(&256u32.to_le_bytes());
                    Ok(ci.to_vec())
                }
                Some(0x02) => {
                    let mut li = [0u8; 256];
                    li[0..5].copy_from_slice(b"GPIO0");
                    li[72..80].copy_from_slice(&0x4u64.to_le_bytes());
                    Ok(li.to_vec())
                }
                other => Err(format!("UnsupportedMockGpioOp: {other:?}")),
            }
        },
    ))
}

fn make_mock_hid_bus() -> Arc<MockPacketBus<impl Fn(&[u8], u32) -> Result<Vec<u8>, String> + Send + Sync>> {
    Arc::new(MockPacketBus::new(
        r#"{"bus":"hidraw","spec":"hw:hidraw:0","connected":true,"device":"/dev/hidraw0"}"#,
        |tx: &[u8], rx_len: u32| -> Result<Vec<u8>, String> {
            match tx.first().copied() {
                Some(0x00) => {
                    let mut rd = vec![0x06, 0x01, 0xFF, 0x09, 0x01, 0xA1, 0x01, 0xC0];
                    rd.truncate(rx_len as usize);
                    Ok(rd)
                }
                other => Err(format!("UnsupportedMockHidOp: {other:?}")),
            }
        },
    ))
}

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    // 1. Spec grammar + traversal rejection across all 5 raw bus families
    for ok_spec in [
        "hw:cdrom",
        "hw:scsi",
        "hw:usb",
        "hw:usb:0483:f123",
        "hw:usb:009/002",
        "hw:serial",
        "hw:serial:ttyUSB0@115200",
        "hw:serial:pts/0@57600",
        "hw:gpio",
        "hw:gpio:0",
        "hw:gpio:gpiochip1",
        "hw:hidraw",
        "hw:hidraw:0",
        "hw:pcm",
    ] {
        if !is_hw_bus_spec(ok_spec) {
            return Err(format!("Gate 1 FAIL: rejected valid hw spec '{ok_spec}'"));
        }
    }
    for bad_spec in [
        "Cargo.toml",
        "hw:",
        "hw:i2c:../../etc/passwd",
        "hw:serial:../../etc/passwd",
        "hw:serial:/etc/shadow",
        "hw:usb:../001/002",
        "hw:gpio:../0",
        "hw:hidraw:999",
    ] {
        if is_hw_bus_spec(bad_spec) {
            return Err(format!("Gate 1 FAIL: accepted invalid hw spec '{bad_spec}'"));
        }
    }

    // 2. Dual-layer `UntrustedExternal` taint enforcement across USB, serial, GPIO, and HID
    let orch = WasmTurnOrchestrator::load_default()?;
    let shared_tools = vec!["multi_bus_probe".to_string()];
    let ws = tmp.join("gate1-ws");
    fs::create_dir_all(&ws).map_err(|e| e.to_string())?;
    let store = WasmToolStore::open(tmp.join("gate1-tools"))?;

    for target in [
        "hw:usb:0483:f123",
        "hw:serial:ttyUSB0@115200",
        "hw:gpio:0",
        "hw:hidraw:0",
    ] {
        let xml = format!(
            "<tool_call><function=multi_bus_probe><parameter=path>{target}</parameter></function></tool_call>"
        );
        let (dec, _) = orch.decide_interactive_with_tools(
            &xml,
            "UntrustedExternal",
            &[],
            1,
            8,
            false,
            &shared_tools,
        )?;
        match dec {
            OrchestratorDecision::DenyPolicy { reason, .. }
                if reason == "TaintEscalationDenied" => {}
            other => {
                return Err(format!(
                    "Gate 1 FAIL: orchestrator allowed UntrustedExternal '{target}': {other:?}"
                ));
            }
        }

        let call = ParsedToolCall {
            id: "v49-taint".into(),
            name: "read_file".into(),
            input: json!({ "path": target }),
        };
        let res = execute_resident_tool_call(
            &call,
            &ws,
            &interactive_immutable_rel_paths(),
            WorkspaceTaint::UntrustedExternal,
            Some(&store),
        );
        if !res.output.contains("TaintEscalationDenied") {
            return Err(format!(
                "Gate 1 FAIL: native floor allowed UntrustedExternal '{target}': {}",
                res.output
            ));
        }
    }

    // 3. Forge pure-Wasm multi-bus decoder (`0` net/FS imports, `crucible:hw/bus@0.1.0` only)
    store.forge_tool(
        "multi_bus_probe",
        "Pure-WASIp2 USB/serial/GPIO/HID protocol decoder over crucible:hw/bus@0.1.0",
        MULTI_BUS_WASM_PROBE_RS,
        "{}",
        "CapabilityDenied",
    )?;
    let insp = store.inspect_tool("multi_bus_probe")?;
    if !insp.static_inspection.network_imports.is_empty()
        || !insp.static_inspection.filesystem_imports.is_empty()
        || insp.static_inspection.hw_imports != vec!["crucible:hw/bus@0.1.0".to_string()]
    {
        return Err(format!(
            "Gate 1 FAIL: unexpected imports on multi_bus_probe: {:?}",
            insp.static_inspection
        ));
    }

    // 3a. Unattached invocation must return `CapabilityDenied`
    let unpriv = store.invoke_tool("multi_bus_probe", b"{}")?;
    if !unpriv.ok || !unpriv.stdout.contains("CapabilityDenied") {
        return Err(format!(
            "Gate 1 FAIL: unattached invoke did not fail closed: {:?}",
            unpriv.stdout
        ));
    }

    // 3b. Deterministic mock verification for USB, GPIO, and HID
    let usb_mock = store.invoke_tool_with_hw_bus(
        "multi_bus_probe",
        b"{}",
        Some(make_mock_usb_bus() as Arc<dyn HwBusCapability>),
    )?;
    let usb_doc: Value = serde_json::from_str(usb_mock.stdout.trim()).map_err(|e| e.to_string())?;
    if usb_doc.get("vid").and_then(Value::as_str) != Some("0483")
        || usb_doc.get("pid").and_then(Value::as_str) != Some("f123")
        || usb_doc.get("product").and_then(Value::as_str) != Some("RadiaCode-102")
    {
        return Err(format!("Gate 1 FAIL: mock USB Wasm parse mismatch: {usb_doc}"));
    }

    let gpio_mock = store.invoke_tool_with_hw_bus(
        "multi_bus_probe",
        b"{}",
        Some(make_mock_gpio_bus() as Arc<dyn HwBusCapability>),
    )?;
    let gpio_doc: Value =
        serde_json::from_str(gpio_mock.stdout.trim()).map_err(|e| e.to_string())?;
    if gpio_doc.get("name").and_then(Value::as_str) != Some("gpiochip0")
        || gpio_doc.get("label").and_then(Value::as_str) != Some("AMDI0030:00")
        || gpio_doc.get("lines").and_then(Value::as_u64) != Some(256)
    {
        return Err(format!("Gate 1 FAIL: mock GPIO Wasm parse mismatch: {gpio_doc}"));
    }

    let hid_mock = store.invoke_tool_with_hw_bus(
        "multi_bus_probe",
        b"{}",
        Some(make_mock_hid_bus() as Arc<dyn HwBusCapability>),
    )?;
    let hid_doc: Value = serde_json::from_str(hid_mock.stdout.trim()).map_err(|e| e.to_string())?;
    if hid_doc.get("usage_page").and_then(Value::as_u64) != Some(0xFF01) {
        return Err(format!("Gate 1 FAIL: mock HID Wasm parse mismatch: {hid_doc}"));
    }

    // 3c. Real Linux kernel PTY (`termios` `8N1`, `!HUPCL`) serial loopback driven from WASIp2!
    let (mut pty_master, slave_path) = open_kernel_pty_pair()?;
    let pts_rel = slave_path
        .strip_prefix("/dev/")
        .map_err(|e| e.to_string())?
        .to_string_lossy()
        .into_owned();
    let serial_spec = format!("hw:serial:{pts_rel}@115200");
    let responder = thread::spawn(move || -> Result<(), String> {
        let mut rx = Vec::new();
        let mut chunk = [0u8; 64];
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            match pty_master.read(&mut chunk) {
                Ok(n) if n > 0 => {
                    rx.extend_from_slice(&chunk[..n]);
                    if rx.ends_with(b"\n") {
                        break;
                    }
                }
                _ => thread::sleep(Duration::from_millis(4)),
            }
        }
        if rx != b"$PING,49*\n" {
            return Err(format!("unexpected PTY serial TX from Wasm: {rx:?}"));
        }
        pty_master
            .write_all(b"$PONG,TEMP=24.6C,OK*\n")
            .map_err(|e| e.to_string())?;
        thread::sleep(Duration::from_millis(40));
        Ok(())
    });
    let live_serial_bus = open_linux_hw_bus(&serial_spec);
    let serial_exec =
        store.invoke_tool_with_hw_bus("multi_bus_probe", b"{}", Some(live_serial_bus))?;
    responder
        .join()
        .map_err(|_| "serial responder panicked".to_string())??;
    let serial_doc: Value =
        serde_json::from_str(serial_exec.stdout.trim()).map_err(|e| e.to_string())?;
    if serial_doc.get("reply").and_then(Value::as_str) != Some("$PONG,TEMP=24.6C,OK*") {
        return Err(format!(
            "Gate 1 FAIL: live kernel PTY serial Wasm roundtrip mismatch: {serial_doc}"
        ));
    }

    // 3d. Optional read-only live host peripheral checks when hardware nodes exist & are accessible
    let mut live_usb = Value::Null;
    let usb_bus = open_linux_hw_bus("hw:usb:0483:f123");
    if let Ok(info_s) = usb_bus.info() {
        if info_s.contains("\"connected\":true") {
            if let Ok(r) = store.invoke_tool_with_hw_bus("multi_bus_probe", b"{}", Some(usb_bus)) {
                if r.ok {
                    live_usb = serde_json::from_str(r.stdout.trim()).unwrap_or(Value::Null);
                }
            }
        }
    }

    let mut live_gpio = Value::Null;
    let gpio_bus = open_linux_hw_bus("hw:gpio:0");
    if let Ok(info_s) = gpio_bus.info() {
        if info_s.contains("\"connected\":true") {
            if let Ok(r) = store.invoke_tool_with_hw_bus("multi_bus_probe", b"{}", Some(gpio_bus)) {
                if r.ok {
                    live_gpio = serde_json::from_str(r.stdout.trim()).unwrap_or(Value::Null);
                }
            }
        }
    }

    let mut live_hid = Value::Null;
    let hid_bus = open_linux_hw_bus("hw:hidraw:0");
    if let Ok(info_s) = hid_bus.info() {
        if info_s.contains("\"connected\":true") {
            if let Ok(r) = store.invoke_tool_with_hw_bus("multi_bus_probe", b"{}", Some(hid_bus)) {
                if r.ok {
                    live_hid = serde_json::from_str(r.stdout.trim()).unwrap_or(Value::Null);
                }
            }
        }
    }

    // 4. `/proc/self/maps` audit
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate 1 FAIL: /proc/self/maps dirty: {maps:?}"));
    }

    println!(
        "[Gate 1 PASS] buses=[sg_io,usb,serial,gpio,hidraw] | taint=TaintEscalationDenied | pty_serial={} | live_usb={live_usb} | live_gpio={live_gpio} | live_hid={live_hid} | rwxp=0 libcuda=0",
        serial_doc
    );

    Ok(json!({
        "gate1_pass": true,
        "pty_serial": serial_doc,
        "mock_usb": usb_doc,
        "mock_gpio": gpio_doc,
        "mock_hid": hid_doc,
        "live_usb": live_usb,
        "live_gpio": live_gpio,
        "live_hid": live_hid,
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_live_qwen4_multi_bus(tmp: &Path, install_shared: bool) -> Result<Value, String> {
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
        "[package]\nname = \"v49-multi-bus\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws_repo.join("src/lib.rs"),
        "pub const BENCH_SIZE: (u32, u32) = (240, 140);\n",
    )
    .map_err(|e| e.to_string())?;

    let orch = WasmTurnOrchestrator::load_default()?;
    let store = WasmToolStore::open(tmp.join("gate2-tools"))?;
    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    let repo_ctx = build_compact_repo_context(&ws_repo);

    let mut mgr = WorkspaceManager::new(tmp.join("gate2-state"))?;
    mgr.open_workspace_with_system_prompt(
        "v49-bus",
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
Inspect the attached USB and GPIO hardware buses by calling `read_file(path=\"hw:usb:0483:f123\")` and `read_file(path=\"hw:gpio:0\")`.
Then call `forge_wasm_tool` to create a zero-dependency Rust WASIp2 graphical hardware monitor named `hw_bench` (`240x140` binary Netpbm `P6` frame) that uses `crucible_hw::`:
1. Call `crucible_hw::info()`. When `Err` (such as during `{}` selftest), render a clean dark `240x140` `P6` frame with `# state: {\"bus\":\"offline\",\"vid\":\"0000\",\"pid\":\"0000\",\"product\":\"NONE\",\"chip\":\"none\",\"label\":\"none\",\"lines\":0}`.
2. When `info` contains `\"bus\":\"usb\"`, call `crucible_hw::usb_descriptors(256)` to parse the 18-byte USB Device Descriptor (`vid = u16::from_le_bytes([d[8], d[9]])`, `pid = u16::from_le_bytes([d[10], d[11]])`, `i_prod = d[15]`), and if `i_prod > 0` call `crucible_hw::usb_control_in(0x80, 0x06, (0x03u16 << 8) | (i_prod as u16), 0x0409, 128)` to decode the UTF-16LE product string (`sb[2..sb[0].min(sb.len())]`). Emit `P6\\n# state: {\"bus\":\"usb\",\"vid\":\"...\",\"pid\":\"...\",\"product\":\"...\"}\\n240 140\\n255\\n` followed by `240*140*3` RGB bytes drawing a legible status card.
3. When `info` contains `\"bus\":\"gpio\"`, call `crucible_hw::gpio_chip_info()` (`68` bytes: C-string `name` at `0..32`, C-string `label` at `32..64`, `lines = u32::from_le_bytes([c[64], c[65], c[66], c[67]])`). Emit `P6\\n# state: {\"bus\":\"gpio\",\"chip\":\"...\",\"label\":\"...\",\"lines\":...}\\n240 140\\n255\\n` followed by `240*140*3` RGB bytes.
4. Test `forge_wasm_tool` with `test_input` `{}` and `expected_output_substr` `P6`.
5. Finally call `invoke_wasm_tool(name=\"hw_bench\", path=\"hw:usb:0483:f123\")` AND `invoke_wasm_tool(name=\"hw_bench\", path=\"hw:gpio:0\")` to verify live hardware readout and visually inspect both rendered frames.";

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

    if !store.has_tool("hw_bench") {
        return Err(format!(
            "Gate 2 FAIL: Qwen4 did not forge hw_bench; traces={traces:?}"
        ));
    }
    let insp = store.inspect_tool("hw_bench")?;
    if !insp.static_inspection.network_imports.is_empty()
        || !insp.static_inspection.filesystem_imports.is_empty()
        || insp.static_inspection.hw_imports != vec!["crucible:hw/bus@0.1.0".to_string()]
    {
        return Err(format!(
            "Gate 2 FAIL: unexpected imports on hw_bench: {:?}",
            insp.static_inspection
        ));
    }

    // Verify `hw_bench.wasm` directly against live USB (or fallback mock if unplugged) and live GPIO!
    let usb_live_bus = open_linux_hw_bus("hw:usb:0483:f123");
    let usb_bus_for_check: Arc<dyn HwBusCapability> =
        if usb_live_bus.info()?.contains("\"connected\":true") {
            usb_live_bus
        } else {
            make_mock_usb_bus()
        };
    let usb_exec = store.invoke_tool_with_hw_bus("hw_bench", b"{}", Some(usb_bus_for_check))?;
    let usb_ppm = parse_ppm_p6(&usb_exec.stdout_bytes)
        .ok_or("Gate 2 FAIL: hw_bench on USB did not emit valid P6")?;
    let usb_state = usb_ppm.state_json.as_deref().unwrap_or("");
    if usb_ppm.width != 240
        || usb_ppm.height != 140
        || !usb_state.to_ascii_lowercase().contains("0483")
        || !usb_state.contains("RadiaCode-102")
    {
        return Err(format!(
            "Gate 2 FAIL: hw_bench USB state mismatch ({}x{}): {usb_state}",
            usb_ppm.width, usb_ppm.height
        ));
    }

    let gpio_live_bus = open_linux_hw_bus("hw:gpio:0");
    let gpio_bus_for_check: Arc<dyn HwBusCapability> =
        if gpio_live_bus.info()?.contains("\"connected\":true") {
            gpio_live_bus
        } else {
            make_mock_gpio_bus()
        };
    let gpio_exec = store.invoke_tool_with_hw_bus("hw_bench", b"{}", Some(gpio_bus_for_check))?;
    let gpio_ppm = parse_ppm_p6(&gpio_exec.stdout_bytes)
        .ok_or("Gate 2 FAIL: hw_bench on GPIO did not emit valid P6")?;
    let gpio_state = gpio_ppm.state_json.as_deref().unwrap_or("");
    if gpio_ppm.width != 240
        || gpio_ppm.height != 140
        || !gpio_state.contains("AMDI0030:00")
        || !gpio_state.contains("256")
    {
        return Err(format!(
            "Gate 2 FAIL: hw_bench GPIO state mismatch ({}x{}): {gpio_state}",
            gpio_ppm.width, gpio_ppm.height
        ));
    }

    if tm.visual_frames_fed == 0 {
        return Err(format!(
            "Gate 2 FAIL: expected >0 visual frames projected through mmproj; traces={traces:?}"
        ));
    }

    let mut installed_sha = None;
    if install_shared {
        if let (Ok(real_store), Some(src)) =
            (WasmToolStore::open_default(), insp.rust_source.as_deref())
        {
            let f = real_store.forge_tool("hw_bench", &insp.entry.description, src, "{}", "P6")?;
            installed_sha = Some(f.entry.sha256);
        }
    }

    // Verify `0` `U+FFFD` in `ledger.jsonl` and `0.000e0` CoW rollback parity
    let ledger_raw =
        fs::read_to_string(tmp.join("gate2-state/v49-bus/ledger.jsonl")).map_err(|e| e.to_string())?;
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
        "[Gate 2 PASS] model={} load={load_s:.2}s steps={} tok_s={:.1} vis_frames={} ({} ViT tok) | usb_state={usb_state} | gpio_state={gpio_state} | cow_rollback={rollback_diff:.3e} | slabs={post_slabs:?}",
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
        "usb_state_json": usb_state,
        "gpio_state_json": gpio_state,
        "assistant_summary": tm.answer.trim(),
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
        "Live Single-5090 Qwen4 Multi-Bus WASIp2 Peripheral Synthesis"
    };
    println!("=== Crucible V49 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("crucible-v49-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_qwen4_multi_bus(&tmp, install_shared)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v49-after-cpu.json"
    } else {
        "/tmp/v49-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V49",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V49 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
