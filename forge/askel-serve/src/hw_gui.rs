// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Capability-Gated Linux Computer-Use Interface (`hw:gui[:<display>]`, `V66`).
//!
//! Lets a pure `0`-net / `0`-FS `WASIp2` component interact with a Linux graphical
//! desktop like a human user (eyes = `P6` screen capture + AT-SPI / X11 control
//! discovery; hands = pointer move/click/drag/scroll + keyboard key/type):
//! - Zero linked C libraries: speaks the X11 core + `XTEST` binary wire protocol
//!   directly over `/tmp/.X11-unix/X<N>` in pure safe Rust (`ldd` remains 100%
//!   free of `libX11.so` and `libxcb.so`), with optional AT-SPI control discovery
//!   and Wayland `spectacle` screenshot fallback when running on KDE Wayland.
//! - Zero ambient authority: disabled by default in model sessions unless the user
//!   explicitly grants `--allow-gui` / `--allow-seat` (or `/seat gui` in REPL, or
//!   `--hw hw:gui` on `askel tool run`), and always blocked in `UntrustedExternal`
//!   workspaces via `TaintEscalationDenied`.

#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports, unused_variables))]

use std::env;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use askel_runtime::sandbox::HwBusCapability;
use serde_json::{json, Value};

use crate::hw_tty::{is_gui_seat_granted, unwrap_resident_envelope};

const MAX_P6_OUT_WIDTH: usize = 960;
const MAX_P6_OUT_HEIGHT: usize = 680;

pub struct LinuxGuiSeatBus {
    spec: String,
    display_override: Option<String>,
    explicit_grant: bool,
}

impl LinuxGuiSeatBus {
    pub fn new(spec: &str, display_override: Option<String>, explicit_grant: bool) -> Self {
        Self {
            spec: spec.trim().to_string(),
            display_override,
            explicit_grant,
        }
    }

    fn check_authorized(&self) -> Result<(), String> {
        if self.explicit_grant || is_gui_seat_granted() {
            Ok(())
        } else {
            Err(
                "HostSeatNotGranted: Linux GUI seat (`hw:gui`) requires explicit user consent (`--allow-gui`, `--allow-seat`, `/seat gui`, or `askel tool run ... --hw hw:gui`)"
                    .into(),
            )
        }
    }

    fn resolve_display_str(&self) -> String {
        if let Some(ref d) = self.display_override {
            if !d.trim().is_empty() {
                return d.trim().to_string();
            }
        }
        if let Ok(d) = crate::askel_env("GUI_DISPLAY").or_else(|_| env::var("DISPLAY")) {
            if !d.trim().is_empty() {
                return d.trim().to_string();
            }
        }
        ":0".to_string()
    }
}

fn parse_display_number(disp: &str) -> Result<u32, String> {
    let after_colon = disp
        .rsplit_once(':')
        .map(|(_, r)| r)
        .unwrap_or(disp)
        .trim();
    let num_part = after_colon.split('.').next().unwrap_or(after_colon);
    if num_part.is_empty() || !num_part.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("InvalidX11Display: '{disp}'"));
    }
    num_part
        .parse::<u32>()
        .map_err(|e| format!("InvalidX11Display('{disp}'): {e}"))
}

/// Parse `$XAUTHORITY` / `$HOME/.Xauthority` (`Xau` big-endian format) for `MIT-MAGIC-COOKIE-1`.
fn read_xauthority_cookie(disp_num: u32) -> Option<(Vec<u8>, Vec<u8>)> {
    let path = env::var("XAUTHORITY")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::var("HOME")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(|h| PathBuf::from(h).join(".Xauthority"))
        })?;
    let bytes = fs::read(&path).ok()?;
    let disp_s = disp_num.to_string();
    let mut i = 0usize;
    let mut fallback: Option<(Vec<u8>, Vec<u8>)> = None;

    let read_u16_be = |b: &[u8], pos: &mut usize| -> Option<usize> {
        if *pos + 2 > b.len() {
            return None;
        }
        let v = u16::from_be_bytes([b[*pos], b[*pos + 1]]) as usize;
        *pos += 2;
        Some(v)
    };
    let read_chunk = |b: &[u8], pos: &mut usize| -> Option<Vec<u8>> {
        let n = read_u16_be(b, pos)?;
        if *pos + n > b.len() {
            return None;
        }
        let out = b[*pos..*pos + n].to_vec();
        *pos += n;
        Some(out)
    };

    while i < bytes.len() {
        let family = read_u16_be(&bytes, &mut i)?;
        let _addr = read_chunk(&bytes, &mut i)?;
        let num = read_chunk(&bytes, &mut i)?;
        let name = read_chunk(&bytes, &mut i)?;
        let data = read_chunk(&bytes, &mut i)?;
        if name == b"MIT-MAGIC-COOKIE-1" && (num.is_empty() || num == disp_s.as_bytes()) {
            if family == 256 || family == 65535 {
                return Some((name, data));
            }
            if fallback.is_none() {
                fallback = Some((name, data));
            }
        }
    }
    fallback
}

fn pad4(n: usize) -> usize {
    (n + 3) & !3
}

// ---------------------------------------------------------------------------
// Pure-Rust X11 Core + XTEST Unix Socket Client (`0` libX11 / libxcb link)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
struct X11WireConn {
    stream: std::os::unix::net::UnixStream,
    root_window: u32,
    width: u16,
    height: u16,
    root_depth: u8,
    min_keycode: u8,
    max_keycode: u8,
    xtest_opcode: Option<u8>,
}

#[cfg(target_os = "linux")]
impl X11WireConn {
    fn connect(disp_str: &str) -> Result<Self, String> {
        use std::os::unix::net::UnixStream;

        let disp_num = parse_display_number(disp_str)?;
        let sock_path = format!("/tmp/.X11-unix/X{disp_num}");
        let mut stream = UnixStream::connect(&sock_path)
            .map_err(|e| format!("X11ConnectFailed({sock_path}): {e}"))?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(4)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(4)));

        let (auth_name, auth_data) = read_xauthority_cookie(disp_num).unwrap_or_default();
        let mut req = Vec::with_capacity(12 + pad4(auth_name.len()) + pad4(auth_data.len()));
        req.push(b'l'); // Little-endian
        req.push(0);
        req.extend_from_slice(&11u16.to_le_bytes());
        req.extend_from_slice(&0u16.to_le_bytes());
        req.extend_from_slice(&(auth_name.len() as u16).to_le_bytes());
        req.extend_from_slice(&(auth_data.len() as u16).to_le_bytes());
        req.extend_from_slice(&0u16.to_le_bytes());
        req.extend_from_slice(&auth_name);
        req.resize(12 + pad4(auth_name.len()), 0);
        let base_d = req.len();
        req.extend_from_slice(&auth_data);
        req.resize(base_d + pad4(auth_data.len()), 0);

        stream
            .write_all(&req)
            .map_err(|e| format!("X11SetupWriteFailed: {e}"))?;
        stream.flush().ok();

        let mut hdr = [0u8; 8];
        stream
            .read_exact(&mut hdr)
            .map_err(|e| format!("X11SetupReadFailed: {e}"))?;
        let status = hdr[0];
        let add_words = u16::from_le_bytes([hdr[6], hdr[7]]) as usize;
        let mut body = vec![0u8; add_words * 4];
        stream
            .read_exact(&mut body)
            .map_err(|e| format!("X11SetupBodyFailed: {e}"))?;

        if status != 1 {
            let reason_len = (hdr[1] as usize).min(body.len());
            let reason = String::from_utf8_lossy(&body[..reason_len]);
            return Err(format!("X11AuthRejected(status={status}): {}", reason.trim()));
        }
        if body.len() < 40 {
            return Err("X11SetupShortReply".into());
        }
        let vendor_len = u16::from_le_bytes([body[16], body[17]]) as usize;
        let num_formats = body[21] as usize;
        let min_keycode = body[26];
        let max_keycode = body[27];
        let roots_off = 32 + pad4(vendor_len) + 8 * num_formats;
        if roots_off + 40 > body.len() {
            return Err("X11SetupMalformedScreen".into());
        }
        let root_window = u32::from_le_bytes([
            body[roots_off],
            body[roots_off + 1],
            body[roots_off + 2],
            body[roots_off + 3],
        ]);
        let width = u16::from_le_bytes([body[roots_off + 20], body[roots_off + 21]]);
        let height = u16::from_le_bytes([body[roots_off + 22], body[roots_off + 23]]);
        let root_depth = body[roots_off + 38];

        let mut conn = Self {
            stream,
            root_window,
            width,
            height,
            root_depth,
            min_keycode,
            max_keycode,
            xtest_opcode: None,
        };
        conn.xtest_opcode = conn.query_extension(b"XTEST").ok().flatten();
        Ok(conn)
    }

    fn read_reply_packet(&mut self) -> Result<([u8; 32], Vec<u8>), String> {
        loop {
            let mut hdr = [0u8; 32];
            self.stream
                .read_exact(&mut hdr)
                .map_err(|e| format!("X11ReadReplyFailed: {e}"))?;
            match hdr[0] {
                0 => {
                    let err_code = hdr[1];
                    let major = hdr[10];
                    return Err(format!("X11ErrorPacket(code={err_code}, major_op={major})"));
                }
                1 => {
                    let words = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
                    if words > 16 * 1024 * 1024 {
                        return Err(format!("X11ReplyTooLarge: {words} words"));
                    }
                    let mut extra = vec![0u8; words * 4];
                    if !extra.is_empty() {
                        self.stream
                            .read_exact(&mut extra)
                            .map_err(|e| format!("X11ReadExtraFailed: {e}"))?;
                    }
                    return Ok((hdr, extra));
                }
                _ => {
                    // Asynchronous X11 Event (32 bytes); skip until our synchronous Reply arrives.
                    continue;
                }
            }
        }
    }

    fn query_extension(&mut self, ext_name: &[u8]) -> Result<Option<u8>, String> {
        let padded = pad4(ext_name.len());
        let req_words = (8 + padded) / 4;
        let mut req = Vec::with_capacity(req_words * 4);
        req.push(98); // QueryExtension
        req.push(0);
        req.extend_from_slice(&(req_words as u16).to_le_bytes());
        req.extend_from_slice(&(ext_name.len() as u16).to_le_bytes());
        req.extend_from_slice(&0u16.to_le_bytes());
        req.extend_from_slice(ext_name);
        req.resize(req_words * 4, 0);
        self.stream
            .write_all(&req)
            .map_err(|e| format!("X11QueryExtWrite: {e}"))?;
        let (hdr, _) = self.read_reply_packet()?;
        if hdr[8] != 0 {
            Ok(Some(hdr[9]))
        } else {
            Ok(None)
        }
    }

    /// Sync roundtrip (`GetInputFocus`, opcode `43`) to ensure queued `XTEST` events flushed.
    fn sync(&mut self) -> Result<(), String> {
        let req = [43u8, 0, 1, 0];
        self.stream
            .write_all(&req)
            .map_err(|e| format!("X11SyncWrite: {e}"))?;
        self.stream.flush().ok();
        let _ = self.read_reply_packet()?;
        Ok(())
    }

    /// Capture `(x, y, w, h)` from root window via chunked `GetImage` (`ZPixmap`) into raw RGB8.
    fn capture_rgb_rect(
        &mut self,
        rx: u16,
        ry: u16,
        rw: u16,
        rh: u16,
    ) -> Result<Vec<u8>, String> {
        let w = rw as usize;
        let h = rh as usize;
        if w == 0 || h == 0 {
            return Err("InvalidCaptureRect: 0x0".into());
        }
        let mut full_rgb = vec![0u8; w * h * 3];
        let band_rows = (131_072 / (w * 4).max(1)).clamp(1, h);

        let mut cur_y = 0usize;
        while cur_y < h {
            let take_h = (h - cur_y).min(band_rows);
            let mut req = [0u8; 20];
            req[0] = 73; // GetImage
            req[1] = 2; // ZPixmap
            req[2..4].copy_from_slice(&5u16.to_le_bytes());
            req[4..8].copy_from_slice(&self.root_window.to_le_bytes());
            req[8..10].copy_from_slice(&(rx as i16).to_le_bytes());
            req[10..12].copy_from_slice(&((ry as usize + cur_y) as i16).to_le_bytes());
            req[12..14].copy_from_slice(&(rw).to_le_bytes());
            req[14..16].copy_from_slice(&(take_h as u16).to_le_bytes());
            req[16..20].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());

            self.stream
                .write_all(&req)
                .map_err(|e| format!("X11GetImageWrite: {e}"))?;
            let (hdr, data) = self.read_reply_packet()?;
            let depth = hdr[1];
            let bpp = if data.len() >= w * take_h * 4 {
                4usize
            } else if data.len() >= w * take_h * 3 {
                3usize
            } else if depth == 16 && data.len() >= w * take_h * 2 {
                2usize
            } else {
                return Err(format!(
                    "UnsupportedX11PixmapDepth: depth={depth} bytes={} for {w}x{take_h}",
                    data.len()
                ));
            };

            let row_stride = data.len() / take_h;
            for r in 0..take_h {
                let src_row = &data[r * row_stride..];
                let dst_row = &mut full_rgb[(cur_y + r) * w * 3..(cur_y + r + 1) * w * 3];
                match bpp {
                    4 => {
                        for c in 0..w {
                            let b = src_row[c * 4];
                            let g = src_row[c * 4 + 1];
                            let red = src_row[c * 4 + 2];
                            dst_row[c * 3] = red;
                            dst_row[c * 3 + 1] = g;
                            dst_row[c * 3 + 2] = b;
                        }
                    }
                    3 => {
                        for c in 0..w {
                            dst_row[c * 3] = src_row[c * 3 + 2];
                            dst_row[c * 3 + 1] = src_row[c * 3 + 1];
                            dst_row[c * 3 + 2] = src_row[c * 3];
                        }
                    }
                    _ => {
                        for c in 0..w {
                            let px = u16::from_le_bytes([src_row[c * 2], src_row[c * 2 + 1]]);
                            dst_row[c * 3] = (((px >> 11) & 0x1F) * 255 / 31) as u8;
                            dst_row[c * 3 + 1] = (((px >> 5) & 0x3F) * 255 / 63) as u8;
                            dst_row[c * 3 + 2] = ((px & 0x1F) * 255 / 31) as u8;
                        }
                    }
                }
            }
            cur_y += take_h;
        }
        Ok(full_rgb)
    }

    fn xtest_fake_input(&mut self, ev_type: u8, detail: u8, root_x: i16, root_y: i16) -> Result<(), String> {
        let op = self
            .xtest_opcode
            .ok_or_else(|| "XTestUnavailable: X11 server lacks XTEST extension".to_string())?;
        let mut req = [0u8; 36];
        req[0] = op;
        req[1] = 2; // X_XTestFakeInput
        req[2..4].copy_from_slice(&9u16.to_le_bytes());
        req[4] = ev_type;
        req[5] = detail;
        // req[8..12] = CurrentTime (0)
        req[12..16].copy_from_slice(&self.root_window.to_le_bytes());
        req[24..26].copy_from_slice(&root_x.to_le_bytes());
        req[26..28].copy_from_slice(&root_y.to_le_bytes());
        self.stream
            .write_all(&req)
            .map_err(|e| format!("XTestWriteFailed: {e}"))?;
        Ok(())
    }

    /// Fetch `(keysyms_per_keycode, table)` via `GetKeyboardMapping` (`opcode = 101`).
    fn keyboard_mapping(&mut self) -> Result<(usize, Vec<u32>), String> {
        let count = self.max_keycode.saturating_sub(self.min_keycode).saturating_add(1);
        let req = [101u8, 0, 2, 0, self.min_keycode, count, 0, 0];
        self.stream
            .write_all(&req)
            .map_err(|e| format!("X11GetKbdMapWrite: {e}"))?;
        let (hdr, extra) = self.read_reply_packet()?;
        let per = (hdr[1] as usize).max(1);
        let mut syms = Vec::with_capacity(extra.len() / 4);
        for chunk in extra.chunks_exact(4) {
            syms.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok((per, syms))
    }

    fn lookup_keysym(&self, per: usize, syms: &[u32], target: u32) -> Option<(u8, bool)> {
        let total_codes = syms.len() / per;
        for idx in 0..total_codes {
            let row = &syms[idx * per..(idx + 1) * per];
            if row.first().copied() == Some(target) {
                return Some((self.min_keycode.saturating_add(idx as u8), false));
            }
            if row.get(1).copied() == Some(target) {
                return Some((self.min_keycode.saturating_add(idx as u8), true));
            }
        }
        None
    }

    /// Query top-level X11 windows (`QueryTree` + `GetGeometry` + `WM_NAME`) in pure Rust.
    fn list_windows(&mut self) -> Result<Vec<Value>, String> {
        let mut req = [0u8; 8];
        req[0] = 15; // QueryTree
        req[2..4].copy_from_slice(&2u16.to_le_bytes());
        req[4..8].copy_from_slice(&self.root_window.to_le_bytes());
        self.stream
            .write_all(&req)
            .map_err(|e| format!("X11QueryTreeWrite: {e}"))?;
        let (_, extra) = self.read_reply_packet()?;
        let mut out = Vec::new();
        for ch in extra.chunks_exact(4) {
            let wid = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            let Ok((x, y, w, h)) = self.window_geometry(wid) else {
                continue;
            };
            if w < 4 || h < 4 {
                continue;
            }
            let title = self.window_wm_name(wid).unwrap_or_default();
            out.push(json!({
                "id": format!("0x{wid:08x}"),
                "title": title,
                "x": x,
                "y": y,
                "width": w,
                "height": h,
            }));
        }
        Ok(out)
    }

    fn window_geometry(&mut self, wid: u32) -> Result<(i16, i16, u16, u16), String> {
        let mut req = [0u8; 8];
        req[0] = 14; // GetGeometry
        req[2..4].copy_from_slice(&2u16.to_le_bytes());
        req[4..8].copy_from_slice(&wid.to_le_bytes());
        self.stream
            .write_all(&req)
            .map_err(|e| format!("X11GetGeomWrite: {e}"))?;
        let (hdr, _) = self.read_reply_packet()?;
        let x = i16::from_le_bytes([hdr[12], hdr[13]]);
        let y = i16::from_le_bytes([hdr[14], hdr[15]]);
        let w = u16::from_le_bytes([hdr[16], hdr[17]]);
        let h = u16::from_le_bytes([hdr[18], hdr[19]]);
        Ok((x, y, w, h))
    }

    fn window_wm_name(&mut self, wid: u32) -> Result<String, String> {
        // GetProperty: delete=0, window=wid, property=39 (XA_WM_NAME), type=0 (AnyPropertyType), off=0, len=64
        let mut req = [0u8; 24];
        req[0] = 20;
        req[2..4].copy_from_slice(&6u16.to_le_bytes());
        req[4..8].copy_from_slice(&wid.to_le_bytes());
        req[8..12].copy_from_slice(&39u32.to_le_bytes());
        req[12..16].copy_from_slice(&0u32.to_le_bytes());
        req[16..20].copy_from_slice(&0u32.to_le_bytes());
        req[20..24].copy_from_slice(&64u32.to_le_bytes());
        self.stream
            .write_all(&req)
            .map_err(|e| format!("X11GetPropWrite: {e}"))?;
        let (hdr, extra) = self.read_reply_packet()?;
        let fmt = hdr[1];
        let val_len = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
        if fmt == 8 && val_len > 0 && val_len <= extra.len() {
            Ok(String::from_utf8_lossy(&extra[..val_len]).trim().to_string())
        } else {
            Ok(String::new())
        }
    }
}

fn named_keysym(name: &str) -> Option<u32> {
    let low = name.trim().to_ascii_lowercase();
    if low.len() == 1 {
        let b = low.as_bytes()[0];
        if (0x20..=0x7E).contains(&b) {
            return Some(b as u32);
        }
    }
    match low.as_str() {
        "return" | "enter" => Some(0xFF0D),
        "tab" => Some(0xFF09),
        "escape" | "esc" => Some(0xFF1B),
        "backspace" | "bs" => Some(0xFF08),
        "delete" | "del" => Some(0xFFFF),
        "space" => Some(0x0020),
        "home" => Some(0xFF50),
        "left" => Some(0xFF51),
        "up" => Some(0xFF52),
        "right" => Some(0xFF53),
        "down" => Some(0xFF54),
        "pageup" | "prior" => Some(0xFF55),
        "pagedown" | "next" => Some(0xFF56),
        "end" => Some(0xFF57),
        "f1" => Some(0xFFBE),
        "f2" => Some(0xFFBF),
        "f3" => Some(0xFFC0),
        "f4" => Some(0xFFC1),
        "f5" => Some(0xFFC2),
        "f11" => Some(0xFFC8),
        "f12" => Some(0xFFC9),
        "shift" | "shift_l" => Some(0xFFE1),
        "ctrl" | "control" | "control_l" => Some(0xFFE3),
        "alt" | "alt_l" => Some(0xFFE9),
        "super" | "meta" | "super_l" => Some(0xFFEB),
        _ => None,
    }
}

/// Downsample `(src_w, src_h)` RGB8 to fit within `(max_w, max_h)` and optionally overlay a
/// 100px/50px native-coordinate grid so `mmproj` visual attention can read click coordinates.
pub fn encode_downsampled_gui_p6(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    origin_x: usize,
    origin_y: usize,
    max_w: usize,
    draw_grid: bool,
) -> Vec<u8> {
    let cap_w = max_w.clamp(64, 1280);
    let mut out_w = src_w.min(cap_w);
    let mut out_h = ((src_h * out_w) / src_w.max(1)).max(1);
    if out_h > MAX_P6_OUT_HEIGHT {
        out_h = MAX_P6_OUT_HEIGHT;
        out_w = ((src_w * out_h) / src_h.max(1)).clamp(1, 1280);
    }

    let mut rgb = vec![0u8; out_w * out_h * 3];
    for dy in 0..out_h {
        let sy = (dy * src_h) / out_h;
        for dx in 0..out_w {
            let sx = (dx * src_w) / out_w;
            let s_off = (sy * src_w + sx) * 3;
            let d_off = (dy * out_w + dx) * 3;
            rgb[d_off..d_off + 3].copy_from_slice(&src_rgb[s_off..s_off + 3]);
        }
    }

    if draw_grid {
        // Draw 100px major (red) & 50px minor (amber) lines in native screen space.
        let mut nx = ((origin_x + 49) / 50) * 50;
        while nx < origin_x + src_w {
            let dx = ((nx - origin_x) * out_w) / src_w.max(1);
            if dx < out_w {
                let col = if nx % 100 == 0 { [220, 60, 60] } else { [180, 130, 80] };
                for dy in 0..out_h {
                    let off = (dy * out_w + dx) * 3;
                    rgb[off] = ((rgb[off] as u16 + col[0] as u16) / 2) as u8;
                    rgb[off + 1] = ((rgb[off + 1] as u16 + col[1] as u16) / 2) as u8;
                    rgb[off + 2] = ((rgb[off + 2] as u16 + col[2] as u16) / 2) as u8;
                }
            }
            nx += 50;
        }
        let mut ny = ((origin_y + 49) / 50) * 50;
        while ny < origin_y + src_h {
            let dy = ((ny - origin_y) * out_h) / src_h.max(1);
            if dy < out_h {
                let col = if ny % 100 == 0 { [220, 60, 60] } else { [180, 130, 80] };
                for dx in 0..out_w {
                    let off = (dy * out_w + dx) * 3;
                    rgb[off] = ((rgb[off] as u16 + col[0] as u16) / 2) as u8;
                    rgb[off + 1] = ((rgb[off + 1] as u16 + col[1] as u16) / 2) as u8;
                    rgb[off + 2] = ((rgb[off + 2] as u16 + col[2] as u16) / 2) as u8;
                }
            }
            ny += 50;
        }
    }

    let hdr = format!(
        "P6\n# state: {{\"native_width\":{src_w},\"native_height\":{src_h},\"origin\":[{origin_x},{origin_y}],\"out\":[{out_w},{out_h}]}}\n{out_w} {out_h}\n255\n"
    );
    let mut p6 = Vec::with_capacity(hdr.len() + rgb.len());
    p6.extend_from_slice(hdr.as_bytes());
    p6.extend_from_slice(&rgb);
    p6
}

/// Optional AT-SPI accessibility query (when `python3` + `gi.repository.Atspi` is installed on desktop).
#[cfg(target_os = "linux")]
fn query_atspi_controls(app_filter: &str, disp: &str) -> Option<String> {
    const PY_SCRIPT: &str = r#"
import sys
import gi
gi.require_version('Atspi', '2.0')
from gi.repository import Atspi
flt = (sys.argv[1] if len(sys.argv) > 1 else "").lower()
desk = Atspi.get_desktop(0)
lines = []
def walk(node, app_name, depth):
    if not node or depth > 14 or len(lines) >= 160:
        return
    try:
        role = node.get_role_name()
        name = (node.get_name() or "").strip()
        comp = node.get_component_iface()
        acts = []
        ai = node.get_action_iface()
        if ai:
            for k in range(min(ai.get_n_actions(), 4)):
                acts.append(ai.get_action_name(k))
        if comp and (acts or role in ("alert", "dialog", "frame", "push button", "button", "text", "entry", "combo box", "check box", "menu item")):
            ext = comp.get_extents(Atspi.CoordType.SCREEN)
            if ext.width > 0 and ext.height > 0:
                lines.append(f'[{role}] app="{app_name}" "{name}" @ ({ext.x},{ext.y}) {ext.width}x{ext.height} actions={acts}')
        for i in range(min(node.get_child_count(), 64)):
            walk(node.get_child_at_index(i), app_name, depth + 1)
    except Exception:
        pass
for i in range(desk.get_child_count()):
    app = desk.get_child_at_index(i)
    if not app:
        continue
    aname = (app.get_name() or "").strip()
    if flt and flt not in aname.lower():
        continue
    walk(app, aname, 0)
print("\n".join(lines))
"#;
    let out = Command::new("python3")
        .env("DISPLAY", disp)
        .args(["-c", PY_SCRIPT, app_filter])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!s.is_empty()).then_some(s)
}

/// Optional Wayland screenshot fallback when XWayland root `GetImage` is blank on pure Wayland.
#[cfg(target_os = "linux")]
fn fallback_wayland_spectacle_rgb() -> Option<(usize, usize, Vec<u8>)> {
    if !Path::new("/usr/bin/spectacle").is_file() {
        return None;
    }
    let tmp = env::temp_dir().join(format!("askel-gui-shot-{}.png", std::process::id()));
    let ok = Command::new("/usr/bin/spectacle")
        .args(["-b", "-n", "-f", "-o"])
        .arg(&tmp)
        .output()
        .ok()
        .is_some_and(|o| o.status.success());
    if !ok || !tmp.is_file() {
        let _ = fs::remove_file(&tmp);
        return None;
    }
    let bytes = fs::read(&tmp).ok()?;
    let _ = fs::remove_file(&tmp);
    let (w, h, rgb) = askel_engine::unlimited_svg::decode_raster_image_bytes(&bytes).ok()?;
    Some((w as usize, h as usize, rgb))
}

impl HwBusCapability for LinuxGuiSeatBus {
    fn info(&self) -> Result<String, String> {
        self.check_authorized()?;
        let disp = self.resolve_display_str();
        #[cfg(target_os = "linux")]
        {
            match X11WireConn::connect(&disp) {
                Ok(c) => Ok(json!({
                    "bus": "gui",
                    "spec": self.spec,
                    "display": disp,
                    "connected": true,
                    "width": c.width,
                    "height": c.height,
                    "depth": c.root_depth,
                    "xtest": c.xtest_opcode.is_some(),
                    "ops": ["screenshot", "tree", "windows", "move", "click", "drag", "scroll", "key", "type"],
                })
                .to_string()),
                Err(e) => Ok(json!({
                    "bus": "gui",
                    "spec": self.spec,
                    "display": disp,
                    "connected": false,
                    "error": e,
                })
                .to_string()),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Ok(json!({
                "bus": "gui",
                "spec": self.spec,
                "display": disp,
                "connected": false,
            })
            .to_string())
        }
    }

    fn xfer(&self, raw_tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        self.check_authorized()?;
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (raw_tx, rx_len);
            Err("UnsupportedPlatform: hw:gui requires Linux".into())
        }

        #[cfg(target_os = "linux")]
        {
            let max_rx = if rx_len == 0 {
                2 * 1024 * 1024
            } else {
                (rx_len as usize).min(4 * 1024 * 1024)
            };
            let tx = unwrap_resident_envelope(raw_tx);
            let disp = self.resolve_display_str();

            // Normalize shorthand strings (`screenshot`, `tree`, `windows`) into JSON commands.
            let trimmed = std::str::from_utf8(tx).unwrap_or("").trim();
            let cmd: Value = if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("screenshot") {
                json!({ "op": "screenshot" })
            } else if trimmed.eq_ignore_ascii_case("grid") {
                json!({ "op": "screenshot", "grid": true })
            } else if trimmed.eq_ignore_ascii_case("tree") {
                json!({ "op": "tree" })
            } else if trimmed.eq_ignore_ascii_case("windows") {
                json!({ "op": "windows" })
            } else {
                serde_json::from_slice(tx).map_err(|e| {
                    format!(
                        "InvalidGuiCommand: expected JSON {{\"op\":...}} or 'screenshot'/'tree'/'windows': {e}"
                    )
                })?
            };

            let op = cmd
                .get("op")
                .and_then(Value::as_str)
                .unwrap_or("screenshot");

            match op {
                "screenshot" | "p6" => {
                    let mut conn = X11WireConn::connect(&disp)?;
                    let max_w = cmd
                        .get("max_width")
                        .and_then(Value::as_u64)
                        .unwrap_or(MAX_P6_OUT_WIDTH as u64) as usize;
                    let grid = cmd.get("grid").and_then(Value::as_bool).unwrap_or(false);
                    let (cx, cy, cw, ch) = if let Some(arr) = cmd.get("crop").and_then(Value::as_array) {
                        if arr.len() == 4 {
                            let x = (arr[0].as_u64().unwrap_or(0) as u16).min(conn.width.saturating_sub(1));
                            let y = (arr[1].as_u64().unwrap_or(0) as u16).min(conn.height.saturating_sub(1));
                            let w = (arr[2].as_u64().unwrap_or(conn.width as u64) as u16)
                                .min(conn.width.saturating_sub(x))
                                .max(1);
                            let h = (arr[3].as_u64().unwrap_or(conn.height as u64) as u16)
                                .min(conn.height.saturating_sub(y))
                                .max(1);
                            (x, y, w, h)
                        } else {
                            (0, 0, conn.width, conn.height)
                        }
                    } else {
                        (0, 0, conn.width, conn.height)
                    };
                    let mut rgb = conn.capture_rgb_rect(cx, cy, cw, ch)?;
                    let mut src_w = cw as usize;
                    let mut src_h = ch as usize;
                    if cx == 0
                        && cy == 0
                        && env::var("XDG_SESSION_TYPE")
                            .ok()
                            .is_some_and(|s| s.eq_ignore_ascii_case("wayland"))
                        && rgb.iter().all(|&b| b == 0)
                        && self.display_override.is_none()
                    {
                        if let Some((ww, wh, wrgb)) = fallback_wayland_spectacle_rgb() {
                            src_w = ww;
                            src_h = wh;
                            rgb = wrgb;
                        }
                    }
                    let p6 = encode_downsampled_gui_p6(
                        &rgb,
                        src_w,
                        src_h,
                        cx as usize,
                        cy as usize,
                        max_w,
                        grid,
                    );
                    if p6.len() > max_rx {
                        return Err(format!(
                            "RxLimitExceeded: GUI P6 frame {} B > rx_len {} B",
                            p6.len(),
                            max_rx
                        ));
                    }
                    Ok(p6)
                }
                "windows" => {
                    let mut conn = X11WireConn::connect(&disp)?;
                    let wins = conn.list_windows()?;
                    let mut s = json!({
                        "display": disp,
                        "screen": [conn.width, conn.height],
                        "windows": wins,
                    })
                    .to_string()
                    .into_bytes();
                    s.truncate(max_rx);
                    Ok(s)
                }
                "tree" => {
                    let app = cmd.get("app").and_then(Value::as_str).unwrap_or("");
                    let mut conn = X11WireConn::connect(&disp)?;
                    let wins = conn.list_windows().unwrap_or_default();
                    let atspi = query_atspi_controls(app, &disp);
                    let mut s = json!({
                        "display": disp,
                        "screen": [conn.width, conn.height],
                        "atspi": atspi,
                        "windows": wins,
                    })
                    .to_string()
                    .into_bytes();
                    s.truncate(max_rx);
                    Ok(s)
                }
                "move" => {
                    let x = cmd.get("x").and_then(Value::as_i64).unwrap_or(0) as i16;
                    let y = cmd.get("y").and_then(Value::as_i64).unwrap_or(0) as i16;
                    let mut conn = X11WireConn::connect(&disp)?;
                    conn.xtest_fake_input(6, 0, x, y)?;
                    conn.sync()?;
                    Ok(format!("OK: moved ({x},{y})").into_bytes())
                }
                "click" => {
                    let mut conn = X11WireConn::connect(&disp)?;
                    if let (Some(xv), Some(yv)) = (
                        cmd.get("x").and_then(Value::as_i64),
                        cmd.get("y").and_then(Value::as_i64),
                    ) {
                        conn.xtest_fake_input(6, 0, xv as i16, yv as i16)?;
                    }
                    let btn = cmd.get("button").and_then(Value::as_u64).unwrap_or(1).clamp(1, 5) as u8;
                    let repeat = cmd.get("repeat").and_then(Value::as_u64).unwrap_or(1).clamp(1, 3);
                    for r in 0..repeat {
                        if r > 0 {
                            std::thread::sleep(Duration::from_millis(60));
                        }
                        conn.xtest_fake_input(4, btn, 0, 0)?;
                        conn.xtest_fake_input(5, btn, 0, 0)?;
                    }
                    conn.sync()?;
                    Ok(format!("OK: click button={btn} repeat={repeat}").into_bytes())
                }
                "drag" => {
                    let x1 = cmd.get("x1").and_then(Value::as_i64).unwrap_or(0) as i16;
                    let y1 = cmd.get("y1").and_then(Value::as_i64).unwrap_or(0) as i16;
                    let x2 = cmd.get("x2").and_then(Value::as_i64).unwrap_or(0) as i16;
                    let y2 = cmd.get("y2").and_then(Value::as_i64).unwrap_or(0) as i16;
                    let btn = cmd.get("button").and_then(Value::as_u64).unwrap_or(1).clamp(1, 3) as u8;
                    let mut conn = X11WireConn::connect(&disp)?;
                    conn.xtest_fake_input(6, 0, x1, y1)?;
                    conn.xtest_fake_input(4, btn, 0, 0)?;
                    conn.xtest_fake_input(6, 0, x2, y2)?;
                    conn.xtest_fake_input(5, btn, 0, 0)?;
                    conn.sync()?;
                    Ok(format!("OK: drag ({x1},{y1})->({x2},{y2})").into_bytes())
                }
                "scroll" => {
                    let dy = cmd.get("dy").and_then(Value::as_i64).unwrap_or(-3);
                    let btn = if dy < 0 { 5u8 } else { 4u8 };
                    let steps = dy.unsigned_abs().clamp(1, 20);
                    let mut conn = X11WireConn::connect(&disp)?;
                    for _ in 0..steps {
                        conn.xtest_fake_input(4, btn, 0, 0)?;
                        conn.xtest_fake_input(5, btn, 0, 0)?;
                    }
                    conn.sync()?;
                    Ok(format!("OK: scroll dy={dy}").into_bytes())
                }
                "key" => {
                    let chord = cmd.get("key").and_then(Value::as_str).unwrap_or("").trim();
                    if chord.is_empty() {
                        return Err("InvalidGuiKey: missing 'key'".into());
                    }
                    let mut conn = X11WireConn::connect(&disp)?;
                    let (per, syms) = conn.keyboard_mapping()?;
                    let parts: Vec<&str> = chord.split('+').map(str::trim).filter(|s| !s.is_empty()).collect();
                    let mut codes: Vec<(u8, bool)> = Vec::with_capacity(parts.len());
                    for p in &parts {
                        let ks = named_keysym(p)
                            .ok_or_else(|| format!("UnknownGuiKeysym: '{p}'"))?;
                        let kc = conn
                            .lookup_keysym(per, &syms, ks)
                            .ok_or_else(|| format!("UnmappedGuiKeysym: '{p}' (0x{ks:04x})"))?;
                        codes.push(kc);
                    }
                    let shift_kc = conn.lookup_keysym(per, &syms, 0xFFE1).map(|(c, _)| c);
                    let need_shift = codes.iter().any(|(_, sh)| *sh);
                    if need_shift {
                        if let Some(sk) = shift_kc {
                            conn.xtest_fake_input(2, sk, 0, 0)?;
                        }
                    }
                    for &(kc, _) in &codes {
                        conn.xtest_fake_input(2, kc, 0, 0)?;
                    }
                    for &(kc, _) in codes.iter().rev() {
                        conn.xtest_fake_input(3, kc, 0, 0)?;
                    }
                    if need_shift {
                        if let Some(sk) = shift_kc {
                            conn.xtest_fake_input(3, sk, 0, 0)?;
                        }
                    }
                    conn.sync()?;
                    Ok(format!("OK: key {chord}").into_bytes())
                }
                "type" => {
                    let text = cmd.get("text").and_then(Value::as_str).unwrap_or("");
                    let mut conn = X11WireConn::connect(&disp)?;
                    let (per, syms) = conn.keyboard_mapping()?;
                    let shift_kc = conn.lookup_keysym(per, &syms, 0xFFE1).map(|(c, _)| c);
                    let mut typed = 0usize;
                    for ch in text.chars() {
                        let ks = match ch {
                            '\n' | '\r' => 0xFF0D,
                            '\t' => 0xFF09,
                            c if ('\x20'..='\x7e').contains(&c) => c as u32,
                            _ => continue,
                        };
                        if let Some((kc, sh)) = conn.lookup_keysym(per, &syms, ks) {
                            if sh {
                                if let Some(sk) = shift_kc {
                                    conn.xtest_fake_input(2, sk, 0, 0)?;
                                }
                            }
                            conn.xtest_fake_input(2, kc, 0, 0)?;
                            conn.xtest_fake_input(3, kc, 0, 0)?;
                            if sh {
                                if let Some(sk) = shift_kc {
                                    conn.xtest_fake_input(3, sk, 0, 0)?;
                                }
                            }
                            typed += 1;
                        }
                    }
                    conn.sync()?;
                    Ok(format!("OK: typed {typed} char(s)").into_bytes())
                }
                other => Err(format!(
                    "UnsupportedGuiOp: '{other}' (expected screenshot, tree, windows, move, click, drag, scroll, key, type)"
                )),
            }
        }
    }

    fn pcm_write(&self, _samples: &[u8]) -> Result<u32, String> {
        Err("UnsupportedOnGuiBus: pcm_write requires hw:pcm".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wasm_ui_server::parse_ppm_p6;

    #[test]
    fn downsampled_gui_p6_handles_4k_with_grid_and_fits_parse_ppm_p6() {
        let w = 1920usize;
        let h = 1080usize;
        let mut src = vec![0u8; w * h * 3];
        for i in 0..(w * h) {
            src[i * 3] = 30;
            src[i * 3 + 1] = 90;
            src[i * 3 + 2] = 160;
        }
        let p6 = encode_downsampled_gui_p6(&src, w, h, 0, 0, 960, true);
        let frame = parse_ppm_p6(&p6).expect("valid downsampled P6");
        assert_eq!(frame.width, 960);
        assert_eq!(frame.height, 540);
        assert!(frame.state_json.as_deref().unwrap_or("").contains("\"native_width\":1920"));
    }

    #[test]
    fn gui_seat_denies_when_ungranted() {
        let bus = LinuxGuiSeatBus::new("hw:gui", Some(":99".into()), false);
        let err = bus.xfer(b"screenshot", 65536).unwrap_err();
        assert!(err.contains("HostSeatNotGranted"), "got: {err}");
    }
}
