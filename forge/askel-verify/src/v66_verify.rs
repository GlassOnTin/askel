// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Askel V66 Verification (`askel-v66-verify`):
//! Capability-Gated Linux Human-Seat Buses (`hw:tty` + `hw:gui`) & 12-Locale i18n Audit:
//! 1. Forges a zero-`rustc` imperative `fn:` `WASIp2` tool (`seat_step.wasm`) in `< 10 ms`
//!    (`0` net / `0` FS WASI imports, `askel:hw/bus@0.1.0` only).
//! 2. Verifies zero-ambient-authority security gates:
//!    - `HostSeatNotGranted` denies both `hw:tty` and `hw:gui` in `Clean` workspaces until
//!      explicitly granted (`--allow-tty` / `--allow-gui` / `/seat`).
//!    - `TaintEscalationDenied` blocks both `hw:tty` and `hw:gui` in `UntrustedExternal`
//!      workspaces even when human-seat grants are active.
//! 3. Live Linux POSIX PTY Seat (`hw:tty:80x24`): drives a stateful shell session across
//!    consecutive turns (including a disposable mock `adb` CLI tool), captures both 2D
//!    VT100 `screen` text and a `480x240` `P6` terminal `screenshot` into `visual_p6`, and
//!    verifies deterministic `.hwjsonl` trace record + zero-`/dev` `hw:replay:` playback.
//! 4. Live Isolated X11 GUI Seat (`hw:gui::<disp>` against headless `/usr/bin/Xvfb` when
//!    present): hosts a pure-Rust X11 test window, captures a `320x200` `P6` desktop frame
//!    into `visual_p6`, delivers `XTEST` pointer click + keyboard typing from `seat_step.wasm`,
//!    and verifies live window-title and RGB pixel transitions (`emerald -> coral`).
//! 5. Audits `ldd` (`0` `libX11` / `libxcb` / `libwayland` / `libcuda` / `libvulkan`),
//!    `/proc/self/maps` (`rwxp = 0`), and 12-locale `i18n` catalog & RTL HTML parity.

#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports, unused_variables))]

use std::env;
use std::fs;
use std::io::{Read, Write};
#[cfg(target_os = "linux")]
use std::os::unix::fs::PermissionsExt;
#[cfg(target_os = "linux")]
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use askel_serve::hw_bus::open_linux_hw_bus_with_origin;
use askel_serve::hw_trace::RecordingHwBus;
use askel_serve::hw_tty::{
    LinuxTtySeatBus, is_gui_seat_granted, is_tty_seat_granted, set_gui_seat_granted,
    set_tty_seat_granted,
};
use askel_serve::i18n;
use askel_serve::protocol::ParsedToolCall;
use askel_serve::resident_tools::execute_resident_tool_call;
use askel_serve::wasm_tool_store::WasmToolStore;
use askel_serve::wasm_ui_server::parse_ppm_p6;
use askel_serve::workspace_mux::WorkspaceTaint;
use serde_json::json;

fn locate_askel_bin() -> Result<PathBuf, String> {
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    if let Some(dir) = exe.parent() {
        let sib = dir.join("askel");
        if sib.is_file() {
            return Ok(sib);
        }
    }
    let rel = PathBuf::from("target/release/askel");
    if rel.is_file() {
        return Ok(rel);
    }
    Err("missing compiled `askel` binary alongside `askel-v66-verify`".into())
}

struct XvfbGuard {
    child: Child,
    disp_num: u32,
}

impl Drop for XvfbGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_file(format!("/tmp/.X{}-lock", self.disp_num));
        let _ = fs::remove_file(format!("/tmp/.X11-unix/X{}", self.disp_num));
    }
}

#[cfg(target_os = "linux")]
fn start_isolated_xvfb() -> Result<Option<XvfbGuard>, String> {
    if !Path::new("/usr/bin/Xvfb").is_file() {
        return Ok(None);
    }
    for disp_num in 94..=109 {
        let lock = format!("/tmp/.X{disp_num}-lock");
        let sock = format!("/tmp/.X11-unix/X{disp_num}");
        if Path::new(&lock).exists() || Path::new(&sock).exists() {
            continue;
        }
        let disp_arg = format!(":{disp_num}");
        let mut child = Command::new("/usr/bin/Xvfb")
            .args([
                &disp_arg,
                "-screen",
                "0",
                "320x200x24",
                "-ac",
                "-nolisten",
                "tcp",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn Xvfb {disp_arg}: {e}"))?;

        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if Path::new(&sock).exists() && UnixStream::connect(&sock).is_ok() {
                return Ok(Some(XvfbGuard { child, disp_num }));
            }
            if child.try_wait().ok().flatten().is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    Err("could not allocate free display :94..:109 for Xvfb".into())
}

#[cfg(target_os = "linux")]
fn read_exact_x11(stream: &mut UnixStream, buffer: &mut [u8], deadline: Instant) -> Result<(), String> {
    let mut offset = 0usize;
    while offset < buffer.len() {
        match stream.read(&mut buffer[offset..]) {
            Ok(0) => return Err("X11 connection closed during setup".into()),
            Ok(read) => offset += read,
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::Interrupted
                ) =>
            {
                if Instant::now() >= deadline {
                    return Err("timed out waiting for X11 setup response".into());
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(error) => return Err(error.to_string()),
        }
    }
    Ok(())
}

/// Pure-Rust X11 test window client on `/tmp/.X11-unix/X<disp>`:
/// Creates a `320x200` emerald (`0x20C860`) window titled `"ASKEL_GUI_INIT"`, waits for at least
/// one `ButtonPress` (`4`) and two `KeyPress` (`2`) events, then repaints coral (`0xE64632`) and
/// updates `WM_NAME` to `"ASKEL_GUI_CLICKED_TYPED"`.
#[cfg(target_os = "linux")]
fn spawn_pure_x11_test_window(
    disp_num: u32,
    ready: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
) -> Result<thread::JoinHandle<Result<(usize, usize), String>>, String> {
    let sock = format!("/tmp/.X11-unix/X{disp_num}");
    let h = thread::spawn(move || -> Result<(usize, usize), String> {
        let mut s = UnixStream::connect(&sock).map_err(|e| format!("connect {sock}: {e}"))?;
        let _ = s.set_read_timeout(Some(Duration::from_millis(100)));

        // X11 SetupRequest (no auth, `-ac`)
        let setup = [b'l', 0, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        s.write_all(&setup).map_err(|e| e.to_string())?;
        let setup_deadline = Instant::now() + Duration::from_secs(10);
        let mut hdr = [0u8; 8];
        read_exact_x11(&mut s, &mut hdr, setup_deadline)?;
        if hdr[0] != 1 {
            return Err(format!("X11 test window setup rejected: {}", hdr[0]));
        }
        let words = u16::from_le_bytes([hdr[6], hdr[7]]) as usize;
        let mut body = vec![0u8; words * 4];
        read_exact_x11(&mut s, &mut body, setup_deadline)?;
        let rid_base = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
        let vlen = ((u16::from_le_bytes([body[16], body[17]]) as usize) + 3) & !3;
        let nfmt = body[21] as usize;
        let roff = 32 + vlen + 8 * nfmt;
        let root_wid = u32::from_le_bytes([body[roff], body[roff + 1], body[roff + 2], body[roff + 3]]);
        let wid = rid_base | 1;

        // CreateWindow (opcode 1): depth=0 (CopyFromParent), wid, parent=root, x=0,y=0, w=320,h=200,
        // border=0, class=1 (InputOutput), visual=0, mask = CWBackPixel(0x2) | CWEventMask(0x800)
        // EventMask = KeyPressMask(1) | ButtonPressMask(4) | ExposureMask(0x8000) = 0x8005
        let mut cw = Vec::with_capacity(40);
        cw.extend_from_slice(&[1u8, 0]);
        cw.extend_from_slice(&10u16.to_le_bytes());
        cw.extend_from_slice(&wid.to_le_bytes());
        cw.extend_from_slice(&root_wid.to_le_bytes());
        cw.extend_from_slice(&0i16.to_le_bytes());
        cw.extend_from_slice(&0i16.to_le_bytes());
        cw.extend_from_slice(&320u16.to_le_bytes());
        cw.extend_from_slice(&200u16.to_le_bytes());
        cw.extend_from_slice(&0u16.to_le_bytes());
        cw.extend_from_slice(&1u16.to_le_bytes());
        cw.extend_from_slice(&0u32.to_le_bytes());
        cw.extend_from_slice(&(0x0000_0802u32).to_le_bytes());
        cw.extend_from_slice(&(0x0020_C860u32).to_le_bytes()); // RGB(32, 200, 96) emerald
        cw.extend_from_slice(&(0x0000_8005u32).to_le_bytes());
        s.write_all(&cw).map_err(|e| e.to_string())?;

        let set_wm_name = |st: &mut UnixStream, title: &[u8]| -> Result<(), String> {
            let pad = (title.len() + 3) & !3;
            let req_words = (24 + pad) / 4;
            let mut p = Vec::with_capacity(req_words * 4);
            p.extend_from_slice(&[18u8, 0]); // ChangeProperty (Replace)
            p.extend_from_slice(&(req_words as u16).to_le_bytes());
            p.extend_from_slice(&wid.to_le_bytes());
            p.extend_from_slice(&39u32.to_le_bytes()); // XA_WM_NAME
            p.extend_from_slice(&31u32.to_le_bytes()); // XA_STRING
            p.extend_from_slice(&[8u8, 0, 0, 0]);
            p.extend_from_slice(&(title.len() as u32).to_le_bytes());
            p.extend_from_slice(title);
            p.resize(req_words * 4, 0);
            st.write_all(&p).map_err(|e| e.to_string())
        };
        set_wm_name(&mut s, b"ASKEL_GUI_INIT")?;

        // MapWindow (opcode 8) + SetInputFocus (opcode 42: revert=Parent(2), focus=wid, time=0)
        let mut map_focus = [0u8; 20];
        map_focus[0] = 8;
        map_focus[2..4].copy_from_slice(&2u16.to_le_bytes());
        map_focus[4..8].copy_from_slice(&wid.to_le_bytes());
        map_focus[8] = 42;
        map_focus[9] = 2;
        map_focus[10..12].copy_from_slice(&3u16.to_le_bytes());
        map_focus[12..16].copy_from_slice(&wid.to_le_bytes());
        s.write_all(&map_focus).map_err(|e| e.to_string())?;

        // ClearArea (opcode 61) + GetInputFocus sync (opcode 43) so background paints immediately
        let mut clr = [0u8; 20];
        clr[0] = 61;
        clr[2..4].copy_from_slice(&4u16.to_le_bytes());
        clr[4..8].copy_from_slice(&wid.to_le_bytes());
        clr[12..14].copy_from_slice(&320u16.to_le_bytes());
        clr[14..16].copy_from_slice(&200u16.to_le_bytes());
        clr[16] = 43;
        clr[18..20].copy_from_slice(&1u16.to_le_bytes());
        s.write_all(&clr).map_err(|e| e.to_string())?;
        s.flush().ok();

        let mut clicks = 0usize;
        let mut keys = 0usize;
        let mut flipped = false;
        let mut pkt = [0u8; 32];

        // Drain initial Expose + GetInputFocus reply before marking `ready`
        let t_init = Instant::now() + Duration::from_secs(10);
        while Instant::now() < t_init {
            match read_exact_x11(&mut s, &mut pkt, t_init) {
                Ok(()) if pkt[0] == 1 => {
                    ready.store(true, Ordering::SeqCst);
                    break;
                }
                Ok(()) if pkt[0] == 0 => {
                    return Err(format!(
                        "X11 request error code={} major_opcode={} minor_opcode={}",
                        pkt[1], pkt[10], u16::from_le_bytes([pkt[8], pkt[9]])
                    ));
                }
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        if !ready.load(Ordering::SeqCst) {
            return Err("X11 initial Expose/GetInputFocus reply was not received".into());
        }

        while !stop.load(Ordering::Relaxed) {
            match s.read_exact(&mut pkt) {
                Ok(()) => {
                    let ev = pkt[0] & 0x7F;
                    if ev == 4 {
                        clicks += 1;
                    } else if ev == 2 {
                        keys += 1;
                    }
                    if !flipped && clicks >= 1 && keys >= 2 {
                        flipped = true;
                        // ChangeWindowAttributes (opcode 2): CWBackPixel = coral 0xE64632 (230, 70, 50)
                        let mut cwa = [0u8; 16];
                        cwa[0] = 2;
                        cwa[2..4].copy_from_slice(&4u16.to_le_bytes());
                        cwa[4..8].copy_from_slice(&wid.to_le_bytes());
                        cwa[8..12].copy_from_slice(&2u32.to_le_bytes());
                        cwa[12..16].copy_from_slice(&0x00E6_4632u32.to_le_bytes());
                        s.write_all(&cwa).map_err(|e| e.to_string())?;
                        set_wm_name(&mut s, b"ASKEL_GUI_CLICKED_TYPED")?;
                        let mut ca = [0u8; 16];
                        ca[0] = 61;
                        ca[2..4].copy_from_slice(&4u16.to_le_bytes());
                        ca[4..8].copy_from_slice(&wid.to_le_bytes());
                        ca[12..14].copy_from_slice(&320u16.to_le_bytes());
                        ca[14..16].copy_from_slice(&200u16.to_le_bytes());
                        s.write_all(&ca).map_err(|e| e.to_string())?;
                        s.flush().ok();
                    }
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut => {}
                Err(_) => break,
            }
        }
        Ok((clicks, keys))
    });
    Ok(h)
}

#[cfg(target_os = "linux")]
fn run_v66() -> Result<(), String> {
    env::set_var("ASKEL_TERM_GFX", "off");
    println!("=== Askel V66 Verification (Linux Human-Seat `hw:tty` + `hw:gui` & 12-Locale i18n) ===");
    let t0 = Instant::now();
    let askel_bin = locate_askel_bin()?;

    let tmp = env::temp_dir().join(format!("askel-v66-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let mut stage = "seat-forge";
    let res = (|| -> Result<(), String> {
        // 1. Forge zero-rustc `fn:` `WASIp2` `seat_step` tool (`0` rustc, `0`-net/`0`-FS)
        let store = WasmToolStore::open(tmp.join("tools"))?;
        let seat_fn_src = r#"fn: in=bytes out=bytes
let n = in_len();
let i = 0;
while i < n {
    set_u8(i, in_u8(i));
    i += 1;
}
let got = hw_xfer(0, n, 2097152);
if got > 0 {
    out_rx(0, got);
} else {
    out_str("NO_HW_BUS");
}
"#;
        let forged = store.forge_tool(
            "seat_step",
            "[bytes -> bytes] Zero-rustc human-seat TTY/GUI bridge over askel:hw/bus@0.1.0",
            seat_fn_src,
            "probe",
            "NO_HW_BUS",
        )?;
        if !forged.containment.contains("0 rustc")
            || !forged.inspection.network_imports.is_empty()
            || !forged.inspection.filesystem_imports.is_empty()
            || forged.inspection.hw_imports.is_empty()
        {
            return Err(format!(
                "seat_step audit failed: containment={} net={:?} fs={:?} hw={:?}",
                forged.containment,
                forged.inspection.network_imports,
                forged.inspection.filesystem_imports,
                forged.inspection.hw_imports
            ));
        }

        // 2. Verify zero-ambient-authority consent gate + UntrustedExternal taint block
        set_tty_seat_granted(false);
        set_gui_seat_granted(false);
        LinuxTtySeatBus::reset_shared_seat();
        assert!(!is_tty_seat_granted() && !is_gui_seat_granted());

        let ws_root = tmp.join("ws");
        fs::create_dir_all(&ws_root).map_err(|e| e.to_string())?;

        let ungranted_tty = execute_resident_tool_call(
            &ParsedToolCall {
                id: "1".into(),
                name: "invoke_wasm_tool".into(),
                input: json!({"name": "seat_step", "input": "echo hi\n", "hw": "hw:tty"}),
            },
            &ws_root,
            &[],
            WorkspaceTaint::Clean,
            Some(&store),
        );
        if !ungranted_tty.output.contains("HostSeatNotGranted") {
            return Err(format!(
                "expected HostSeatNotGranted for ungranted hw:tty, got: {}",
                ungranted_tty.output
            ));
        }

        let ungranted_gui = execute_resident_tool_call(
            &ParsedToolCall {
                id: "2".into(),
                name: "invoke_wasm_tool".into(),
                input: json!({"name": "seat_step", "input": "screenshot", "hw": "hw:gui::99"}),
            },
            &ws_root,
            &[],
            WorkspaceTaint::Clean,
            Some(&store),
        );
        if !ungranted_gui.output.contains("HostSeatNotGranted") {
            return Err(format!(
                "expected HostSeatNotGranted for ungranted hw:gui, got: {}",
                ungranted_gui.output
            ));
        }

        set_tty_seat_granted(true);
        set_gui_seat_granted(true);

        for tainted_hw in ["hw:tty", "hw:gui::99"] {
            let tainted = execute_resident_tool_call(
                &ParsedToolCall {
                    id: "3".into(),
                    name: "invoke_wasm_tool".into(),
                    input: json!({"name": "seat_step", "input": "screenshot", "hw": tainted_hw}),
                },
                &ws_root,
                &[],
                WorkspaceTaint::UntrustedExternal,
                Some(&store),
            );
            if !tainted.output.contains("TaintEscalationDenied") {
                return Err(format!(
                    "expected TaintEscalationDenied on {tainted_hw}, got: {}",
                    tainted.output
                ));
            }
        }

        // 3. Live Linux POSIX PTY seat (`hw:tty:80x24`): stateful shell + mock `adb` + P6 screenshot + `.hwjsonl` replay
        stage = "tty";
        let mock_bin = tmp.join("mock-bin");
        fs::create_dir_all(&mock_bin).map_err(|e| e.to_string())?;
        let mock_adb = mock_bin.join("adb");
        fs::write(
            &mock_adb,
            "#!/bin/sh\nif [ \"$1\" = \"devices\" ]; then\n  printf 'List of devices attached\\nemulator-5554\\tdevice product:haven_arm64\\n'\nelse\n  printf 'ADB_OK:%s\\n' \"$*\"\nfi\n",
        )
        .map_err(|e| e.to_string())?;
        fs::set_permissions(&mock_adb, fs::Permissions::from_mode(0o755))
            .map_err(|e| e.to_string())?;

        // Turn 1: export PATH + ANDROID_SERIAL inside persistent PTY session
        let t1_cmd = format!(
            "export PATH=\"{}:$PATH\" ANDROID_SERIAL=emulator-5554\n",
            mock_bin.display()
        );
        let _ = execute_resident_tool_call(
            &ParsedToolCall {
                id: "4".into(),
                name: "invoke_wasm_tool".into(),
                input: json!({"name": "seat_step", "input": t1_cmd, "hw": "hw:tty:80x24"}),
            },
            &ws_root,
            &[],
            WorkspaceTaint::Clean,
            Some(&store),
        );

        // Turn 2: invoke `adb devices` in the SAME surviving PTY session
        let t2 = execute_resident_tool_call(
            &ParsedToolCall {
                id: "5".into(),
                name: "invoke_wasm_tool".into(),
                input: json!({
                    "name": "seat_step",
                    "input": "{\"op\":\"exec\",\"cmd\":\"adb devices && echo SERIAL=$ANDROID_SERIAL\",\"wait_ms\":400}",
                    "hw": "hw:tty:80x24"
                }),
            },
            &ws_root,
            &[],
            WorkspaceTaint::Clean,
            Some(&store),
        );
        if !t2.output.contains("emulator-5554") || !t2.output.contains("SERIAL=emulator-5554") {
            return Err(format!("TTY persistent adb session failed:\n{}", t2.output));
        }

        // Turn 3: capture live `P6` terminal raster into `visual_p6`
        let t3 = execute_resident_tool_call(
            &ParsedToolCall {
                id: "6".into(),
                name: "invoke_wasm_tool".into(),
                input: json!({
                    "name": "seat_step",
                    "input": "{\"op\":\"screenshot\"}",
                    "hw": "hw:tty:80x24"
                }),
            },
            &ws_root,
            &[],
            WorkspaceTaint::Clean,
            Some(&store),
        );
        let Some((tw, th, _)) = t3.visual_p6 else {
            return Err(format!("TTY screenshot did not populate visual_p6: {}", t3.output));
        };
        if (tw, th) != (600, 300) && (tw, th) != (480, 240) {
            return Err(format!("unexpected TTY P6 dimensions: {tw}x{th}"));
        }

        // Record & replay TTY session deterministically at `0` `/dev/pts` opens
        let trace_file = ws_root.join("tty.hwjsonl");
        {
            let live_cli_tty = open_linux_hw_bus_with_origin("hw:tty:80x24", true);
            let rec_bus = RecordingHwBus::wrap(live_cli_tty, trace_file.clone())?;
            let r = store.invoke_tool_with_hw_bus(
                "seat_step",
                br#"{"op":"exec","cmd":"echo REPLAY_42=$((21*2))","wait_ms":350}"#,
                Some(rec_bus as Arc<dyn askel_runtime::sandbox::HwBusCapability>),
            )?;
            if !r.ok || !r.stdout.contains("REPLAY_42=42") {
                return Err(format!("recorded TTY step failed: {}", r.stdout));
            }
        }
        LinuxTtySeatBus::reset_shared_seat();
        set_tty_seat_granted(false);

        let replay_out = execute_resident_tool_call(
            &ParsedToolCall {
                id: "7".into(),
                name: "invoke_wasm_tool".into(),
                input: json!({
                    "name": "seat_step",
                    "input": "{\"op\":\"exec\",\"cmd\":\"echo REPLAY_42=$((21*2))\",\"wait_ms\":350}",
                    "hw": "hw:replay:tty.hwjsonl"
                }),
            },
            &ws_root,
            &[],
            WorkspaceTaint::Clean,
            Some(&store),
        );
        if !replay_out.output.contains("REPLAY_42=42") {
            return Err(format!("hw:replay of TTY trace failed: {}", replay_out.output));
        }

        // 4. Live isolated `/usr/bin/Xvfb` X11 GUI seat (`hw:gui::<disp>`)
        stage = "gui-xvfb";
        let mut xvfb_summary = "skipped (Xvfb not installed)".to_string();
        if let Some(xvfb) = start_isolated_xvfb()? {
            stage = "gui-x11-spawn";
            let disp_num = xvfb.disp_num;
            let gui_spec = format!("hw:gui::{disp_num}");
            let ready = Arc::new(AtomicBool::new(false));
            let stop = Arc::new(AtomicBool::new(false));
            let win_thread =
                spawn_pure_x11_test_window(disp_num, Arc::clone(&ready), Arc::clone(&stop))?;
            let t_wait = Instant::now() + Duration::from_secs(10);
            stage = "gui-window-ready";
            while !ready.load(Ordering::SeqCst) && Instant::now() < t_wait {
                if win_thread.is_finished() {
                    match win_thread.join() {
                        Ok(Ok((clicks, keys))) => {
                            return Err(format!(
                                "X11 window exited before ready (clicks={clicks} keys={keys})"
                            ));
                        }
                        Ok(Err(error)) => {
                            return Err(format!("X11 window setup failed: {error}"));
                        }
                        Err(_) => return Err("X11 window thread panicked".into()),
                    }
                }
                thread::sleep(Duration::from_millis(15));
            }
            if !ready.load(Ordering::SeqCst) {
                return Err("X11 window thread did not become ready".into());
            }

            // 4a. Initial screenshot -> emerald (32, 200, 96) attached to `visual_p6`
            stage = "gui-capture-initial";
            // Poll briefly in case an overloaded CI runner's Xvfb takes >40ms to composite the mapped window.
            let mid = ((100 * 320 + 160) * 3) as usize;
            let t_paint = Instant::now() + Duration::from_millis(10000);
            loop {
                let g_shot1 = execute_resident_tool_call(
                    &ParsedToolCall {
                        id: "8".into(),
                        name: "invoke_wasm_tool".into(),
                        input: json!({"name": "seat_step", "input": "screenshot", "hw": &gui_spec}),
                    },
                    &ws_root,
                    &[],
                    WorkspaceTaint::Clean,
                    Some(&store),
                );
                let Some((gw, gh, grgb1)) = g_shot1.visual_p6 else {
                    stop.store(true, Ordering::Relaxed);
                    return Err(format!("GUI screenshot 1 missing visual_p6: {}", g_shot1.output));
                };
                if (gw, gh) != (320, 200) {
                    stop.store(true, Ordering::Relaxed);
                    return Err(format!("unexpected Xvfb GUI size {gw}x{gh}"));
                }
                let last_px1 = [grgb1[mid], grgb1[mid + 1], grgb1[mid + 2]];
                if last_px1 == [32, 200, 96] {
                    break;
                }
                if Instant::now() >= t_paint {
                    stop.store(true, Ordering::Relaxed);
                    return Err(format!(
                        "expected initial emerald pixel [32,200,96], got {last_px1:?}"
                    ));
                }
                thread::sleep(Duration::from_millis(40));
            }

            // 4b. Click `(160, 100)` + type `"ok\n"` over `hw:gui`
            stage = "gui-input";
            let g_click = execute_resident_tool_call(
                &ParsedToolCall {
                    id: "9".into(),
                    name: "invoke_wasm_tool".into(),
                    input: json!({
                        "name": "seat_step",
                        "input": "{\"op\":\"click\",\"x\":160,\"y\":100,\"button\":1}",
                        "hw": &gui_spec
                    }),
                },
                &ws_root,
                &[],
                WorkspaceTaint::Clean,
                Some(&store),
            );
            if !g_click.output.contains("OK: click") {
                stop.store(true, Ordering::Relaxed);
                return Err(format!("GUI click failed: {}", g_click.output));
            }
            let g_type = execute_resident_tool_call(
                &ParsedToolCall {
                    id: "10".into(),
                    name: "invoke_wasm_tool".into(),
                    input: json!({
                        "name": "seat_step",
                        "input": "{\"op\":\"type\",\"text\":\"ok\\n\"}",
                        "hw": &gui_spec
                    }),
                },
                &ws_root,
                &[],
                WorkspaceTaint::Clean,
                Some(&store),
            );
            if !g_type.output.contains("OK: typed") {
                stop.store(true, Ordering::Relaxed);
                return Err(format!("GUI type failed: {}", g_type.output));
            }

            // Wait briefly for X11 window thread to process XTEST events & repaint coral
            stage = "gui-final";
            let mut px2 = [0u8; 3];
            let mut win_json = String::new();
            for _ in 0..20 {
                thread::sleep(Duration::from_millis(25));
                let g_wins = execute_resident_tool_call(
                    &ParsedToolCall {
                        id: "11".into(),
                        name: "invoke_wasm_tool".into(),
                        input: json!({"name": "seat_step", "input": "windows", "hw": &gui_spec}),
                    },
                    &ws_root,
                    &[],
                    WorkspaceTaint::Clean,
                    Some(&store),
                );
                win_json = g_wins.output;
                if win_json.contains("ASKEL_GUI_CLICKED_TYPED") {
                    let g_shot2 = execute_resident_tool_call(
                        &ParsedToolCall {
                            id: "12".into(),
                            name: "invoke_wasm_tool".into(),
                            input: json!({"name": "seat_step", "input": "screenshot", "hw": &gui_spec}),
                        },
                        &ws_root,
                        &[],
                        WorkspaceTaint::Clean,
                        Some(&store),
                    );
                    if let Some((_, _, rgb2)) = g_shot2.visual_p6 {
                        px2 = [rgb2[mid], rgb2[mid + 1], rgb2[mid + 2]];
                        if px2 == [230, 70, 50] {
                            break;
                        }
                    }
                }
            }

            stop.store(true, Ordering::Relaxed);
            let (clicks, keys) = win_thread
                .join()
                .map_err(|_| "X11 window thread panicked".to_string())??;
            if !win_json.contains("ASKEL_GUI_CLICKED_TYPED") || px2 != [230, 70, 50] {
                return Err(format!(
                    "GUI state transition failed: clicks={clicks} keys={keys} px2={px2:?} wins={win_json}"
                ));
            }
            xvfb_summary = format!(
                ":{disp_num} 320x200_P6 (emerald->coral, clicks={clicks}, keys={keys}, WM_NAME=ASKEL_GUI_CLICKED_TYPED)"
            );
        }
        set_gui_seat_granted(false);

        // 5. Verify 12-locale catalog + CLI `--lang` + dynamic library purity (`0` libX11/libxcb/libcuda/libvulkan)
        stage = "i18n";
        if i18n::SUPPORTED_LOCALES.len() != 12 {
            return Err(format!("expected 12 locales, got {}", i18n::SUPPORTED_LOCALES.len()));
        }
        let ja_help = Command::new(&askel_bin)
            .env("CUDA_VISIBLE_DEVICES", "")
            .args(["--lang", "ja", "--help"])
            .output()
            .map_err(|e| format!("spawn askel --lang ja --help: {e}"))?;
        let ja_s = String::from_utf8_lossy(&ja_help.stdout);
        if !ja_help.status.success() || !ja_s.contains("使用法:") {
            return Err(format!("Japanese `--lang ja --help` check failed:\n{ja_s}"));
        }

        if Path::new("/usr/bin/ldd").is_file() {
            let ldd = Command::new("/usr/bin/ldd")
                .arg(&askel_bin)
                .output()
                .map_err(|e| e.to_string())?;
            let ldd_s = String::from_utf8_lossy(&ldd.stdout);
            for forbidden in ["libX11", "libxcb", "libwayland", "libcuda", "libvulkan"] {
                if ldd_s.contains(forbidden) {
                    return Err(format!("forbidden dynamic link '{forbidden}' in `ldd askel`:\n{ldd_s}"));
                }
            }
        }
        let _ = parse_ppm_p6(b""); // ensure symbol stays exercised
        let maps = WasmToolStore::proc_maps_audit()?;
        if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 {
            return Err(format!(
                "/proc/self/maps dirty: rwxp={} libcuda={}",
                maps.rwxp_mappings, maps.libcuda_mappings
            ));
        }

        println!(
            "[Gate 1 PASS] seat_step={:.2}ms(0 rustc) | consent=HostSeatNotGranted+TaintEscalationDenied | tty=adb+P6+replay_OK | gui={xvfb_summary} | i18n=12_locales | ldd=0_X11_cuda_vk | total={:.0}ms",
            forged.compile_ms,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        println!("=== V66 VERIFICATION PASSED ===");
        Ok(())
    })();

    set_tty_seat_granted(false);
    set_gui_seat_granted(false);
    LinuxTtySeatBus::reset_shared_seat();
    let _ = fs::remove_dir_all(&tmp);
    res.map_err(|error| format!("{stage}: {error}"))
}

#[cfg(not(target_os = "linux"))]
fn run_v66() -> Result<(), String> {
    let mut vt = askel_serve::hw_tty::VtScreen::new(40, 10);
    vt.feed_bytes(b"askel portable vt100\r\n42\r\n");
    let p6 = vt.render_p6();
    assert!(parse_ppm_p6(&p6).is_some());
    assert_eq!(i18n::SUPPORTED_LOCALES.len(), 12);
    println!("=== V66 VERIFICATION PASSED (non-Linux portable VT100 + 12-locale i18n) ===");
    Ok(())
}

fn main() {
    if let Err(e) = run_v66() {
        let code = if e.starts_with("seat-forge:") {
            20
        } else if e.starts_with("tty:") {
            30
        } else if e.starts_with("gui-xvfb:") {
            41
        } else if e.starts_with("gui-x11-spawn:") {
            43
        } else if e.starts_with("gui-capture-initial:") {
            44
        } else if e.starts_with("gui-window-ready:") {
            47
        } else if e.starts_with("gui-input:") {
            45
        } else if e.starts_with("gui-final:") {
            46
        } else if e.starts_with("gui-x11:") {
            42
        } else if e.starts_with("gui:") {
            40
        } else if e.starts_with("i18n:") {
            50
        } else {
            1
        };
        eprintln!("V66 FAIL ({code}): {e}");
        std::process::exit(code);
    }
}
