#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports, unused_variables))]
//! Native Terminal Graphics Renderer & Interactive Touch/Mouse `/gfx` Loop (`V44`).
//!
//! Renders `0`-network / `0`-filesystem `WASIp2` `P6` framebuffers and declarative `ui` surfaces
//! directly inside terminal emulators over plain SSH/PTY `stdout`:
//! - **Kitty Graphics (`ESC _ G ... ESC \`)**: native PNG (`f=100`, `4,096`-byte chunks, `q=2`) for
//!   Haven (`termlib`), Mutiny (`TERM_PROGRAM=mutiny` -> `a=t`, standard -> `a=T`), Ghostty, Kitty,
//!   WezTerm, and Konsole, with `a=d,d=I,i=<id>,q=2` in-place frame replacement.
//! - **iTerm2 Inline Images (`ESC ] 1337 ; File=inline=1... BEL`)**: native for Haven, iTerm2,
//!   WezTerm, and Konsole.
//! - **DEC VT340 Sixel (`ESC P 0;1;0 q ... ESC \`)**: pure-Rust `6x6x6` (`216`-color) RLE encoder
//!   for `foot`, `xterm`, `mlterm`, and Konsole.
//! - **24-bit TrueColor Half-Block (`▀` `U+2580`)**: universal ANSI fallback (`2` vertical pixels
//!   per character cell) for any terminal or unconfigured `tmux` session.
//! - **`$TMUX` DCS Passthrough (`\x1bPtmux;\x1b\x1b...\x1b\\`)**: per-chunk wrapping so Kitty,
//!   iTerm2, and Sixel sequences pass through `tmux` (`allow-passthrough on`) to Haven/Mutiny.
//! - **Interactive `/gfx` TUI**: alternate screen + xterm SGR mouse/touch (`\x1b[?1000h\x1b[?1006h`),
//!   routing Haven touch taps, drags, and keypresses into `{ "state": ..., "event": ... }`.

use std::env;
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use askel_runtime::sandbox::HwBusCapability;
use askel_runtime::sigil::encode_rgb_png;
use serde_json::{json, Value};

use crate::hw_bus::{is_hw_bus_spec, open_linux_hw_bus};
use crate::sandbox_exec::read_workspace_file_nofollow;
use crate::wasm_tool_store::{validate_tool_name, WasmToolStore};
use crate::wasm_ui_server::parse_ppm_p6;

const KITTY_LIVE_IMAGE_ID: u32 = 77;
const KITTY_CHUNK_B64_LEN: usize = 4096;

/// Supported inline terminal graphics wire protocols.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TermGfxProtocol {
    Kitty,
    Iterm2,
    Sixel,
    Halfblock,
}

impl TermGfxProtocol {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "kitty" | "apc" => Some(Self::Kitty),
            "iterm" | "iterm2" | "osc1337" | "1337" => Some(Self::Iterm2),
            "sixel" | "dcs" => Some(Self::Sixel),
            "blocks" | "halfblock" | "ansi" | "utf8" => Some(Self::Halfblock),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Kitty => "kitty",
            Self::Iterm2 => "iterm2",
            Self::Sixel => "sixel",
            Self::Halfblock => "blocks",
        }
    }
}

/// Terminal environment capabilities relevant to inline graphics emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermGfxEnv {
    pub protocol: TermGfxProtocol,
    pub is_mutiny: bool,
    pub in_tmux: bool,
    pub tmux_passthrough_enabled: bool,
    pub cols: u16,
    pub rows: u16,
}

impl Default for TermGfxEnv {
    fn default() -> Self {
        Self {
            protocol: TermGfxProtocol::Kitty,
            is_mutiny: false,
            in_tmux: false,
            tmux_passthrough_enabled: false,
            cols: 80,
            rows: 24,
        }
    }
}

/// Detect active terminal graphics environment from env vars, `TIOCGWINSZ`, and `tmux` options.
pub fn detect_term_gfx_env(explicit: Option<TermGfxProtocol>) -> TermGfxEnv {
    let is_mutiny = env::var("TERM_PROGRAM")
        .map(|v| v.trim().eq_ignore_ascii_case("mutiny"))
        .unwrap_or(false);
    let in_tmux = env::var_os("TMUX").is_some();
    let tmux_passthrough_enabled = if in_tmux {
        crate::askel_env("TMUX_PASSTHROUGH")
            .map(|v| matches!(v.trim(), "1" | "true" | "on"))
            .unwrap_or_else(|_| probe_tmux_allow_passthrough())
    } else {
        false
    };

    let (cols, rows) = query_terminal_winsize();

    let protocol = if let Some(p) = explicit {
        p
    } else if let Ok(v) = crate::askel_env("TERM_GFX") {
        TermGfxProtocol::parse(&v).unwrap_or(TermGfxProtocol::Kitty)
    } else if in_tmux && !tmux_passthrough_enabled {
        // Without `tmux set -g allow-passthrough on`, tmux swallows APC/OSC/DCS graphics;
        // TrueColor half-blocks render cleanly inside every tmux pane out of the box.
        TermGfxProtocol::Halfblock
    } else {
        let term = env::var("TERM").unwrap_or_default().to_ascii_lowercase();
        let prog = env::var("TERM_PROGRAM")
            .unwrap_or_default()
            .to_ascii_lowercase();
        if prog.contains("iterm") {
            TermGfxProtocol::Iterm2
        } else if term.contains("foot") || term.contains("mlterm") {
            TermGfxProtocol::Sixel
        } else {
            // Haven, Mutiny, Ghostty, Kitty, WezTerm, and Konsole all decode Kitty APC natively.
            TermGfxProtocol::Kitty
        }
    };

    TermGfxEnv {
        protocol,
        is_mutiny,
        in_tmux,
        tmux_passthrough_enabled,
        cols,
        rows,
    }
}

/// Returns `true` when automatic inline graphics in chat turns have not been disabled via
/// `ASKEL_TERM_GFX=off|0|none` (`CRUCIBLE_TERM_GFX` fallback).
pub fn inline_chat_gfx_enabled() -> bool {
    match crate::askel_env("TERM_GFX") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "off" | "0" | "false" | "none"
        ),
        Err(_) => true,
    }
}

fn probe_tmux_allow_passthrough() -> bool {
    Command::new("tmux")
        .args(["show-options", "-gv", "allow-passthrough"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            let s = String::from_utf8_lossy(&o.stdout);
            matches!(s.trim(), "on" | "all")
        })
        .unwrap_or(false)
}

/// Pure-Rust standard RFC 4648 Base64 encoder (`0` external crates).
pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push('=');
    }
    out
}

/// Wrap an escape sequence in `tmux` DCS passthrough (`\x1bPtmux;...\x1b\\`), doubling internal
/// `ESC` (`0x1b`) bytes as required by `tmux`.
pub fn wrap_tmux_dcs(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len() + 16);
    out.extend_from_slice(b"\x1bPtmux;");
    for &b in seq {
        if b == 0x1b {
            out.push(0x1b);
        }
        out.push(b);
    }
    out.extend_from_slice(b"\x1b\\");
    out
}

fn maybe_wrap_tmux(seq: &[u8], wrap: bool) -> Vec<u8> {
    if wrap {
        wrap_tmux_dcs(seq)
    } else {
        seq.to_vec()
    }
}

/// Encode an RGB8 frame using the Kitty Graphics Protocol (`f=100` PNG, `4,096`-byte chunks, `q=2`).
///
/// - When `is_mutiny` is true (`TERM_PROGRAM=mutiny`), emits `a=t` (`Action::TransmitAndPlace` in
///   Mutiny); otherwise emits standard `a=T` (Haven, Kitty, Ghostty, WezTerm, Konsole).
/// - When `in_place_id` is `Some(id)`, prepends `a=d,d=I,i=<id>,q=2` and sets `C=1` so animation
///   frames overwrite in place without scrolling or leaking prior image slots.
pub fn encode_kitty_frame(
    width: u32,
    height: u32,
    rgb: &[u8],
    in_place_id: Option<u32>,
    cols_rows: Option<(u16, u16)>,
    is_mutiny: bool,
    tmux_wrap: bool,
) -> Result<Vec<u8>, String> {
    let png = encode_rgb_png(width, height, rgb)?;
    let b64 = encode_base64(&png);
    let action = if is_mutiny { 't' } else { 'T' };

    let mut out = Vec::with_capacity(b64.len() + 128);
    if let Some(id) = in_place_id {
        let del = format!("\x1b_Ga=d,d=I,i={id},q=2\x1b\\");
        out.extend_from_slice(&maybe_wrap_tmux(del.as_bytes(), tmux_wrap));
    }

    let chunks: Vec<&str> = if b64.is_empty() {
        vec![""]
    } else {
        b64.as_bytes()
            .chunks(KITTY_CHUNK_B64_LEN)
            .map(|c| std::str::from_utf8(c).unwrap_or(""))
            .collect()
    };

    for (idx, chunk) in chunks.iter().enumerate() {
        let more = if idx + 1 < chunks.len() { 1 } else { 0 };
        let raw_seq = if idx == 0 {
            let mut hdr = format!("\x1b_Ga={action},f=100,q=2");
            if let Some(id) = in_place_id {
                hdr.push_str(&format!(",i={id},C=1"));
            }
            if let Some((c, r)) = cols_rows {
                if c > 0 && r > 0 {
                    hdr.push_str(&format!(",c={c},r={r}"));
                }
            }
            hdr.push_str(&format!(",m={more};{chunk}\x1b\\"));
            hdr
        } else {
            format!("\x1b_Gm={more};{chunk}\x1b\\")
        };
        out.extend_from_slice(&maybe_wrap_tmux(raw_seq.as_bytes(), tmux_wrap));
    }
    Ok(out)
}

/// Encode an RGB8 frame using the iTerm2 `OSC 1337` Inline Image Protocol (supported natively by
/// Haven, iTerm2, WezTerm, and Konsole).
pub fn encode_iterm2_frame(
    width: u32,
    height: u32,
    rgb: &[u8],
    tmux_wrap: bool,
) -> Result<Vec<u8>, String> {
    let png = encode_rgb_png(width, height, rgb)?;
    let b64 = encode_base64(&png);
    let seq = format!(
        "\x1b]1337;File=inline=1;size={};width={width}px;height={height}px;preserveAspectRatio=1:{b64}\x07",
        png.len()
    );
    Ok(maybe_wrap_tmux(seq.as_bytes(), tmux_wrap))
}

fn push_sixel_rle(out: &mut Vec<u8>, ch: u8, run: usize) {
    if run >= 4 {
        out.extend_from_slice(format!("!{run}").as_bytes());
        out.push(ch);
    } else {
        for _ in 0..run {
            out.push(ch);
        }
    }
}

/// Pure-Rust DEC VT340 Sixel encoder (`6x6x6` `216`-color cube with per-band active-color filtering
/// and RLE compression, `0` external crates).
pub fn encode_sixel_frame(
    width: u32,
    height: u32,
    rgb: &[u8],
    tmux_wrap: bool,
) -> Result<Vec<u8>, String> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || w > 1280 || h > 1280 || rgb.len() != w * h * 3 {
        return Err(format!(
            "invalid Sixel RGB dimensions {width}x{height} (len={})",
            rgb.len()
        ));
    }

    // Quantize every pixel to its nearest `6x6x6` cube index (`0..216`).
    let mut indexed = vec![0u8; w * h];
    let mut used = [false; 216];
    for p in 0..(w * h) {
        let r6 = ((rgb[p * 3] as u16 * 5 + 127) / 255) as u8;
        let g6 = ((rgb[p * 3 + 1] as u16 * 5 + 127) / 255) as u8;
        let b6 = ((rgb[p * 3 + 2] as u16 * 5 + 127) / 255) as u8;
        let idx = r6 * 36 + g6 * 6 + b6;
        indexed[p] = idx;
        used[idx as usize] = true;
    }

    let mut seq = Vec::with_capacity(w * h / 2 + 512);
    seq.extend_from_slice(format!("\x1bP0;1;0q\"1;1;{w};{h}").as_bytes());

    for (idx, &is_used) in used.iter().enumerate() {
        if !is_used {
            continue;
        }
        let r_pct = (idx / 36) * 20;
        let g_pct = ((idx / 6) % 6) * 20;
        let b_pct = (idx % 6) * 20;
        seq.extend_from_slice(format!("#{idx};2;{r_pct};{g_pct};{b_pct}").as_bytes());
    }

    let mut band_colors = Vec::with_capacity(64);
    let mut y = 0usize;
    while y < h {
        if y > 0 {
            seq.push(b'-'); // Graphics newline (advance 6 pixel rows)
        }
        let band_h = (h - y).min(6);
        let mut band_present = [false; 216];
        for dy in 0..band_h {
            let row = &indexed[(y + dy) * w..(y + dy + 1) * w];
            for &c in row {
                band_present[c as usize] = true;
            }
        }
        band_colors.clear();
        for (c, &p) in band_present.iter().enumerate() {
            if p {
                band_colors.push(c as u8);
            }
        }

        for (ci, &color) in band_colors.iter().enumerate() {
            if ci > 0 {
                seq.push(b'$'); // Graphics carriage return (rewind to column 0 of current band)
            }
            seq.extend_from_slice(format!("#{color}").as_bytes());
            let mut prev_ch: Option<u8> = None;
            let mut run = 0usize;
            for x in 0..w {
                let mut mask = 0u8;
                for dy in 0..band_h {
                    if indexed[(y + dy) * w + x] == color {
                        mask |= 1u8 << dy;
                    }
                }
                let ch = mask + 63;
                match prev_ch {
                    Some(pc) if pc == ch => run += 1,
                    Some(pc) => {
                        push_sixel_rle(&mut seq, pc, run);
                        prev_ch = Some(ch);
                        run = 1;
                    }
                    None => {
                        prev_ch = Some(ch);
                        run = 1;
                    }
                }
            }
            if let Some(pc) = prev_ch {
                push_sixel_rle(&mut seq, pc, run);
            }
        }
        y += 6;
    }

    seq.extend_from_slice(b"\x1b\\");
    Ok(maybe_wrap_tmux(&seq, tmux_wrap))
}

/// Render an RGB8 frame as 24-bit TrueColor Unicode Upper-Half-Block (`▀`) ANSI lines (`2` vertical
/// pixels per cell), downsampling automatically when `width > max_cols`.
pub fn encode_halfblock_frame(
    width: u32,
    height: u32,
    rgb: &[u8],
    max_cols: u16,
    crlf: bool,
) -> Result<Vec<u8>, String> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgb.len() != w * h * 3 {
        return Err(format!("invalid Halfblock RGB dimensions {width}x{height}"));
    }
    let cap_cols = (max_cols as usize).clamp(8, 200);
    let out_w = w.min(cap_cols);
    let out_h_px = ((h * out_w).div_ceil(w.max(1))).max(2);
    let cell_rows = out_h_px.div_ceil(2);
    let nl: &[u8] = if crlf { b"\x1b[0m\r\n" } else { b"\x1b[0m\n" };

    let sample = |ox: usize, oy: usize| -> [u8; 3] {
        let sx = (ox * w / out_w).min(w - 1);
        let sy = (oy * h / out_h_px).min(h - 1);
        let idx = (sy * w + sx) * 3;
        [rgb[idx], rgb[idx + 1], rgb[idx + 2]]
    };

    let mut out = Vec::with_capacity(cell_rows * out_w * 24);
    for cr in 0..cell_rows {
        let py_top = cr * 2;
        let py_bot = (py_top + 1).min(out_h_px - 1);
        for cx in 0..out_w {
            let [tr, tg, tb] = sample(cx, py_top);
            let [br, bg, bb] = sample(cx, py_bot);
            out.extend_from_slice(
                format!("\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg};{bb}m\u{2580}").as_bytes(),
            );
        }
        out.extend_from_slice(nl);
    }
    Ok(out)
}

/// Compute aspect-preserving `(cols, rows)` cell dimensions for an in-place terminal image placed
/// starting at row `2`, col `1` (assuming standard ~1:2 cell width:height aspect ratio so landscape
/// canvases are not stretched vertically on tall portrait mobile terminals and stay above mobile IMEs).
pub fn placement_cells_for_frame(
    term_cols: u16,
    term_rows: u16,
    frame_w: u32,
    frame_h: u32,
) -> (u16, u16) {
    let max_c = term_cols.saturating_sub(1).max(1);
    let max_r = term_rows.saturating_sub(2).max(1);
    if frame_w == 0 || frame_h == 0 {
        return (max_c, max_r);
    }
    let aspect_r = ((max_c as u64) * (frame_h as u64))
        .div_ceil((frame_w as u64) * 2)
        .max(1) as u16;
    if aspect_r <= max_r {
        (max_c, aspect_r)
    } else {
        let fit_c = (((max_r as u64) * 2 * (frame_w as u64)) / (frame_h as u64))
            .clamp(1, max_c as u64) as u16;
        (fit_c, max_r)
    }
}

/// Encode an RGB8 frame using the chosen [`TermGfxEnv`] protocol.
pub fn encode_terminal_frame(
    width: u32,
    height: u32,
    rgb: &[u8],
    env_cfg: TermGfxEnv,
    in_place: bool,
) -> Result<Vec<u8>, String> {
    let tmux_wrap = env_cfg.in_tmux && env_cfg.tmux_passthrough_enabled;
    match env_cfg.protocol {
        TermGfxProtocol::Kitty => {
            let (id, cols_rows) = if in_place {
                let (c, r) = placement_cells_for_frame(env_cfg.cols, env_cfg.rows, width, height);
                (Some(KITTY_LIVE_IMAGE_ID), Some((c, r)))
            } else {
                (None, None)
            };
            encode_kitty_frame(width, height, rgb, id, cols_rows, env_cfg.is_mutiny, tmux_wrap)
        }
        TermGfxProtocol::Iterm2 => encode_iterm2_frame(width, height, rgb, tmux_wrap),
        TermGfxProtocol::Sixel => encode_sixel_frame(width, height, rgb, tmux_wrap),
        TermGfxProtocol::Halfblock => {
            encode_halfblock_frame(width, height, rgb, env_cfg.cols, in_place)
        }
    }
}

/// Emit a one-shot inline graphic directly to `stdout` when `stdout` is an interactive TTY and
/// `CRUCIBLE_TERM_GFX != off` (used by `invoke_shared_wasm_tool` so `P6` plots appear inline in
/// Haven/Mutiny scrollback without bloating the model's KV+SSM cache).
pub fn maybe_emit_inline_chat_ppm(width: u32, height: u32, rgb: &[u8]) -> bool {
    if !inline_chat_gfx_enabled() || !io::stdout().is_terminal() {
        return false;
    }
    let env_cfg = detect_term_gfx_env(None);
    let Ok(encoded) = encode_terminal_frame(width, height, rgb, env_cfg, false) else {
        return false;
    };
    let mut stdout = io::stdout().lock();
    let _ = stdout.write_all(b"\n");
    let ok = stdout.write_all(&encoded).is_ok();
    let _ = stdout.write_all(b"\n");
    let _ = stdout.flush();
    ok
}

// ---------------------------------------------------------------------------
// Input Parsing (xterm SGR Touch/Mouse `\x1b[<btn;col;rowM/m` + Keys)
// ---------------------------------------------------------------------------

/// Parsed user interaction event from a terminal `/gfx` session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TermInputEvent {
    Quit,
    Ignore,
    Pointer {
        kind: &'static str, // "pointerdown" | "pointermove" | "pointerup"
        col: u16,
        row: u16,
        button: u8,
    },
    Key(String),
}

/// Parse one terminal input event from `buf`, returning `(event, bytes_consumed)` when complete.
pub fn parse_term_input_event(buf: &[u8]) -> Option<(TermInputEvent, usize)> {
    if buf.is_empty() {
        return None;
    }
    match buf[0] {
        0x03 | 0x04 | b'q' | b'Q' => return Some((TermInputEvent::Quit, 1)),
        b'\r' | b'\n' => return Some((TermInputEvent::Key("Enter".into()), 1)),
        0x7f | 0x08 => return Some((TermInputEvent::Key("Backspace".into()), 1)),
        b'\t' => return Some((TermInputEvent::Key("Tab".into()), 1)),
        b' ' => return Some((TermInputEvent::Key(" ".into()), 1)),
        0x1b => {
            if buf.len() == 1 {
                return Some((TermInputEvent::Quit, 1));
            }
            if buf[1] == b'[' {
                if buf.len() < 3 {
                    return None;
                }
                // xterm SGR mouse/touch: `\x1b[<btn;col;rowM` or `m`
                if buf[2] == b'<' {
                    let mut end = 3usize;
                    while end < buf.len() && buf[end] != b'M' && buf[end] != b'm' {
                        if !buf[end].is_ascii_digit() && buf[end] != b';' {
                            return Some((TermInputEvent::Key("Escape".into()), 1));
                        }
                        end += 1;
                    }
                    if end >= buf.len() {
                        return None;
                    }
                    let is_release = buf[end] == b'm';
                    let body = std::str::from_utf8(&buf[3..end]).ok()?;
                    let mut parts = body.split(';');
                    let raw_btn = parts.next()?.parse::<u16>().ok()?;
                    let col = parts.next()?.parse::<u16>().ok()?.max(1);
                    let row = parts.next()?.parse::<u16>().ok()?.max(1);
                    let is_motion = (raw_btn & 32) != 0;
                    let kind = if is_release {
                        "pointerup"
                    } else if is_motion {
                        "pointermove"
                    } else {
                        "pointerdown"
                    };
                    return Some((
                        TermInputEvent::Pointer {
                            kind,
                            col,
                            row,
                            button: (raw_btn & 3) as u8,
                        },
                        end + 1,
                    ));
                }
                let seq = match buf[2] {
                    b'A' => Some(("ArrowUp", 3)),
                    b'B' => Some(("ArrowDown", 3)),
                    b'C' => Some(("ArrowRight", 3)),
                    b'D' => Some(("ArrowLeft", 3)),
                    _ => None,
                };
                if let Some((k, len)) = seq {
                    return Some((TermInputEvent::Key(k.into()), len));
                }
                // Consume benign CSI sequences (e.g. `\x1b[I` / `\x1b[O` tmux focus events or DA1)
                let mut end = 2usize;
                while end < buf.len() && !(0x40..=0x7E).contains(&buf[end]) {
                    end += 1;
                    if end > 64 {
                        return Some((TermInputEvent::Ignore, end));
                    }
                }
                if end >= buf.len() {
                    return None;
                }
                return Some((TermInputEvent::Ignore, end + 1));
            }
            // Consume APC / DCS / OSC terminal replies (`\x1b_...\x1b\\`, `\x1bP...\x1b\\`, `\x1b]...\x07`)
            if matches!(buf[1], b'_' | b'P' | b']') {
                let mut end = 2usize;
                while end < buf.len() {
                    if buf[1] == b']' && buf[end] == 0x07 {
                        return Some((TermInputEvent::Ignore, end + 1));
                    }
                    if buf[end] == 0x1b && end + 1 < buf.len() && buf[end + 1] == b'\\' {
                        return Some((TermInputEvent::Ignore, end + 2));
                    }
                    end += 1;
                    if end > 512 {
                        return Some((TermInputEvent::Ignore, end));
                    }
                }
                return None;
            }
            return Some((TermInputEvent::Ignore, 2));
        }
        b if (0x20..0x7f).contains(&b) => {
            return Some((TermInputEvent::Key((b as char).to_string()), 1));
        }
        _ => {
            // Skip non-ASCII UTF-8 lead/continuation byte cleanly
            return Some((TermInputEvent::Key("?".into()), 1));
        }
    }
}

/// Map 1-indexed terminal `(col, row)` onto `(pixel_x, pixel_y)` within a `frame_w × frame_h`
/// image displayed starting at row `2`, col `1`.
pub fn map_cell_to_frame_pixel(
    col: u16,
    row: u16,
    term_cols: u16,
    term_rows: u16,
    frame_w: u32,
    frame_h: u32,
) -> (u32, u32) {
    let (placed_c, placed_r) = placement_cells_for_frame(term_cols, term_rows, frame_w, frame_h);
    let usable_cols = (placed_c as u32).max(1);
    let usable_rows = (placed_r as u32).max(1);
    let rel_c = (col.saturating_sub(1) as u32).min(usable_cols - 1);
    let rel_r = (row.saturating_sub(2) as u32).min(usable_rows - 1);
    let px = (rel_c * frame_w / usable_cols).min(frame_w.saturating_sub(1));
    let py = (rel_r * frame_h / usable_rows).min(frame_h.saturating_sub(1));
    (px, py)
}

fn render_declarative_tui_frame(
    tool: &str,
    proto_label: &str,
    doc: &Value,
    selected_idx: usize,
    exec_us: f64,
    fuel_used: u64,
) -> Vec<u8> {
    let mut out = String::with_capacity(1024);
    out.push_str("\x1b[H\x1b[2J");
    let title = doc
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or(tool);
    out.push_str(&format!(
        "\x1b[1;36maskel · /gfx {tool}\x1b[0m ({proto_label} · {exec_us:.1} us · fuel {fuel_used} · Up/Down select · Left/Right/Enter act · q quit)\r\n"
    ));
    out.push_str(&format!("\x1b[1m{title}\x1b[0m\r\n\r\n"));
    if let Some(items) = doc.get("ui").and_then(Value::as_array) {
        let mut focus_i = 0usize;
        for w in items {
            let kind = w.get("kind").and_then(Value::as_str).unwrap_or("text");
            let label = w
                .get("label")
                .or_else(|| w.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let val = w
                .get("value")
                .map(|v| match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .unwrap_or_default();
            let interactive = matches!(kind, "slider" | "button" | "toggle");
            let marker = if interactive {
                let m = if focus_i == selected_idx { ">" } else { " " };
                focus_i += 1;
                m
            } else {
                " "
            };
            match kind {
                "metric" | "kv" => {
                    out.push_str(&format!("   {label:<24} \x1b[1;32m{val}\x1b[0m\r\n"));
                }
                "slider" => {
                    out.push_str(&format!(
                        " {marker} [slider] {label:<18} \x1b[1;36m{val}\x1b[0m  (Left/Right adjust)\r\n"
                    ));
                }
                "button" => {
                    out.push_str(&format!(" {marker} [\x1b[1m{label}\x1b[0m]  (Enter/click)\r\n"));
                }
                "toggle" => {
                    out.push_str(&format!(" {marker} [toggle] {label:<18} {val}\r\n"));
                }
                _ => {
                    let txt = w.get("text").and_then(Value::as_str).unwrap_or(&val);
                    out.push_str(&format!("   {txt}\r\n"));
                }
            }
        }
    }
    out.into_bytes()
}

fn apply_declarative_key(doc: &Value, selected_idx: &mut usize, key: &str) -> Option<Value> {
    let items = doc.get("ui").and_then(Value::as_array)?;
    let controls: Vec<&Value> = items
        .iter()
        .filter(|w| {
            matches!(
                w.get("kind").and_then(Value::as_str),
                Some("slider" | "button" | "toggle")
            )
        })
        .collect();
    if controls.is_empty() {
        return None;
    }
    *selected_idx %= controls.len();
    match key {
        "ArrowUp" | "k" => {
            *selected_idx = if *selected_idx == 0 {
                controls.len() - 1
            } else {
                *selected_idx - 1
            };
            None
        }
        "ArrowDown" | "j" | "Tab" => {
            *selected_idx = (*selected_idx + 1) % controls.len();
            None
        }
        "Enter" | " " => {
            let ctrl = controls[*selected_idx];
            let kind = ctrl.get("kind").and_then(Value::as_str).unwrap_or("");
            let id = ctrl.get("id").and_then(Value::as_str).unwrap_or("");
            if kind == "button" {
                Some(json!({ "type": "click", "id": id }))
            } else if kind == "toggle" {
                let cur = ctrl.get("value").and_then(Value::as_bool).unwrap_or(false);
                Some(json!({ "type": "change", "id": id, "value": !cur }))
            } else {
                None
            }
        }
        "ArrowLeft" | "h" | "-" | "ArrowRight" | "l" | "+" => {
            let ctrl = controls[*selected_idx];
            if ctrl.get("kind").and_then(Value::as_str) != Some("slider") {
                return None;
            }
            let id = ctrl.get("id").and_then(Value::as_str).unwrap_or("");
            let cur = ctrl.get("value").and_then(Value::as_f64).unwrap_or(0.0);
            let step = ctrl.get("step").and_then(Value::as_f64).unwrap_or(1.0);
            let min = ctrl.get("min").and_then(Value::as_f64).unwrap_or(0.0);
            let max = ctrl.get("max").and_then(Value::as_f64).unwrap_or(100.0);
            let dir = if matches!(key, "ArrowLeft" | "h" | "-") {
                -1.0
            } else {
                1.0
            };
            let next = (cur + dir * step).clamp(min, max);
            let val_json = if step.fract() == 0.0 && cur.fract() == 0.0 {
                json!(next.round() as i64)
            } else {
                json!(next)
            };
            Some(json!({ "type": "change", "id": id, "value": val_json }))
        }
        _ => None,
    }
}

/// Summary metrics from a bounded or interactive `/gfx` session.
#[derive(Debug, Clone)]
pub struct TermGfxSessionStats {
    pub frames_rendered: u64,
    pub events_dispatched: u64,
    pub last_state: Value,
    pub protocol: TermGfxProtocol,
}

/// Deterministic event-driven `/gfx` session runner over generic `out` writer + `poll_event`
/// closure (shared by real POSIX TTY `/gfx` and deterministic unit/CI verification).
pub fn run_gfx_loop_with_poller<W, F>(
    store: &WasmToolStore,
    tool: &str,
    opt_rel_path: Option<&str>,
    active_ws: Option<&Path>,
    env_cfg: TermGfxEnv,
    out: &mut W,
    max_frames: Option<u64>,
    poll_event: F,
) -> Result<TermGfxSessionStats, String>
where
    W: Write,
    F: FnMut(Duration) -> Option<TermInputEvent>,
{
    run_gfx_loop_with_bus(
        store,
        tool,
        opt_rel_path,
        active_ws,
        None,
        env_cfg,
        out,
        max_frames,
        poll_event,
    )
}

/// Event-driven `/gfx` runner accepting an optional pre-opened [`HwBusCapability`] (for deterministic
/// CI/unit testing or explicit capability injection; opens [`open_linux_hw_bus`] when `opt_rel_path`
/// names a `hw:*` target and `explicit_bus` is `None`).
#[allow(clippy::too_many_arguments)]
pub fn run_gfx_loop_with_bus<W, F>(
    store: &WasmToolStore,
    tool: &str,
    opt_rel_path: Option<&str>,
    active_ws: Option<&Path>,
    explicit_bus: Option<Arc<dyn HwBusCapability>>,
    env_cfg: TermGfxEnv,
    out: &mut W,
    max_frames: Option<u64>,
    mut poll_event: F,
) -> Result<TermGfxSessionStats, String>
where
    W: Write,
    F: FnMut(Duration) -> Option<TermInputEvent>,
{
    validate_tool_name(tool)?;
    if !store.has_tool(tool) {
        return Err(format!("ToolNotFound: shared WASIp2 tool '{tool}' is not registered"));
    }

    let mut hw_bus = explicit_bus;
    let mut hw_path_tag: Option<String> = None;
    let file_content_opt = match opt_rel_path.map(str::trim).filter(|s| !s.is_empty()) {
        Some(rel) if is_hw_bus_spec(rel) => {
            if hw_bus.is_none() {
                hw_bus = Some(open_linux_hw_bus(rel));
            }
            hw_path_tag = Some(rel.to_string());
            None
        }
        Some(rel) => {
            let ws = active_ws.ok_or_else(|| {
                format!("workspace path '{rel}' requested without an active workspace")
            })?;
            Some((rel.to_string(), read_workspace_file_nofollow(ws, rel)?))
        }
        None => None,
    };

    out.write_all(b"\x1b[?1049h\x1b[?25l\x1b[?1000h\x1b[?1002h\x1b[?1006h\x1b[2J\x1b[H")
        .map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;

    let mut cur_state = json!({});
    let mut last_ui_doc: Option<Value> = None;
    let mut selected_idx = 0usize;
    let mut last_frame_dims = (320u32, 240u32);
    let mut target_fps: u32 = 0;
    let mut frames_rendered = 0u64;
    let mut events_dispatched = 0u64;
    let mut pending_ev: Option<Value> = Some(json!({ "type": "init" }));

    let loop_res: Result<(), String> = (|| {
        loop {
            if let Some(ev_json) = pending_ev.take() {
                let mut payload = json!({
                    "state": cur_state,
                    "event": ev_json,
                });
                if let Some(ref rel) = hw_path_tag {
                    if let Some(obj) = payload.as_object_mut() {
                        obj.insert("path".into(), Value::String(rel.clone()));
                    }
                } else if let Some((ref rel, ref content)) = file_content_opt {
                    if let Some(obj) = payload.as_object_mut() {
                        obj.insert("path".into(), Value::String(rel.clone()));
                        obj.insert("content".into(), Value::String(content.clone()));
                    }
                }
                let exec = store.invoke_tool_with_hw_bus(
                    tool,
                    payload.to_string().as_bytes(),
                    hw_bus.clone(),
                )?;
                if !exec.ok {
                    return Err(format!(
                        "WASIp2 tool '{tool}' trapped: {:?} {}",
                        exec.trap,
                        exec.stderr.trim()
                    ));
                }

                if let Some(ppm) = parse_ppm_p6(&exec.stdout_bytes) {
                    last_frame_dims = (ppm.width, ppm.height);
                    target_fps = ppm.fps.unwrap_or(0);
                    if let Some(ref st_s) = ppm.state_json {
                        if let Ok(parsed) = serde_json::from_str::<Value>(st_s) {
                            cur_state = parsed;
                        }
                    }
                    last_ui_doc = None;
                    let plain_hdr = format!(
                        "/gfx {tool} · {} {}x{} · {:.0}us · tap or q",
                        env_cfg.protocol.label(),
                        ppm.width,
                        ppm.height,
                        exec.exec_us,
                    );
                    let max_cols = (env_cfg.cols as usize).saturating_sub(1).max(16);
                    let clipped: String = plain_hdr.chars().take(max_cols).collect();
                    let hdr = format!("\x1b[1;1H\x1b[1;36m{clipped}\x1b[0m\x1b[K\x1b[2;1H");
                    let tmux_wrap = env_cfg.in_tmux && env_cfg.tmux_passthrough_enabled;
                    let outer_row2 = maybe_wrap_tmux(b"\x1b[2;1H", tmux_wrap);
                    let gfx = encode_terminal_frame(
                        ppm.width,
                        ppm.height,
                        ppm.rgb,
                        env_cfg,
                        true,
                    )?;
                    out.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
                    out.write_all(&outer_row2).map_err(|e| e.to_string())?;
                    out.write_all(&gfx).map_err(|e| e.to_string())?;
                    out.flush().map_err(|e| e.to_string())?;
                } else if let Ok(doc) = serde_json::from_str::<Value>(exec.stdout.trim()) {
                    if let Some(st) = doc.get("state") {
                        cur_state = st.clone();
                    }
                    target_fps = doc
                        .get("fps")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                        .min(60) as u32;
                    let ansi = render_declarative_tui_frame(
                        tool,
                        env_cfg.protocol.label(),
                        &doc,
                        selected_idx,
                        exec.exec_us,
                        exec.fuel_used,
                    );
                    last_ui_doc = Some(doc);
                    out.write_all(&ansi).map_err(|e| e.to_string())?;
                    out.flush().map_err(|e| e.to_string())?;
                } else {
                    target_fps = 0;
                    let raw_screen = format!(
                        "\x1b[H\x1b[2J\x1b[1;36maskel · /gfx {tool}\x1b[0m ({:.1} us · q to exit)\r\n\r\n{}",
                        exec.exec_us,
                        exec.stdout.replace('\n', "\r\n")
                    );
                    out.write_all(raw_screen.as_bytes()).map_err(|e| e.to_string())?;
                    out.flush().map_err(|e| e.to_string())?;
                }

                frames_rendered += 1;
                if let Some(cap) = max_frames {
                    if frames_rendered >= cap {
                        break;
                    }
                }
            }

            let wait = if target_fps > 0 {
                Duration::from_micros(1_000_000 / (target_fps as u64))
            } else {
                Duration::from_millis(250)
            };

            match poll_event(wait) {
                Some(TermInputEvent::Quit) => break,
                Some(TermInputEvent::Ignore) => continue,
                Some(TermInputEvent::Pointer {
                    kind,
                    col,
                    row,
                    button,
                }) => {
                    // Ignore passive hover spam when static (`fps == 0`) unless button pressed
                    if kind == "pointermove" && target_fps == 0 {
                        continue;
                    }
                    events_dispatched += 1;
                    let (px, py) = map_cell_to_frame_pixel(
                        col,
                        row,
                        env_cfg.cols,
                        env_cfg.rows,
                        last_frame_dims.0,
                        last_frame_dims.1,
                    );
                    pending_ev = Some(json!({
                        "type": kind,
                        "x": px,
                        "y": py,
                        "col": col,
                        "row": row,
                        "button": button,
                    }));
                }
                Some(TermInputEvent::Key(k)) => {
                    events_dispatched += 1;
                    if let Some(ref doc) = last_ui_doc {
                        if let Some(ui_ev) = apply_declarative_key(doc, &mut selected_idx, &k) {
                            pending_ev = Some(ui_ev);
                        } else {
                            let ansi = render_declarative_tui_frame(
                                tool,
                                env_cfg.protocol.label(),
                                doc,
                                selected_idx,
                                0.0,
                                0,
                            );
                            out.write_all(&ansi).map_err(|e| e.to_string())?;
                            out.flush().map_err(|e| e.to_string())?;
                        }
                    } else {
                        pending_ev = Some(json!({ "type": "key", "key": k }));
                    }
                }
                None => {
                    if target_fps > 0 {
                        let dt = 1.0f64 / (target_fps as f64);
                        pending_ev = Some(json!({
                            "type": "tick",
                            "frame": frames_rendered,
                            "dt": dt,
                        }));
                    }
                }
            }
        }
        Ok(())
    })();

    // Always clean up Kitty live slot + SGR mouse + cursor + alternate screen
    if env_cfg.protocol == TermGfxProtocol::Kitty {
        let tmux_wrap = env_cfg.in_tmux && env_cfg.tmux_passthrough_enabled;
        let del = format!("\x1b_Ga=d,d=I,i={KITTY_LIVE_IMAGE_ID},q=2\x1b\\");
        let _ = out.write_all(&maybe_wrap_tmux(del.as_bytes(), tmux_wrap));
    }
    let _ = out.write_all(b"\x1b[0m\x1b[?1006l\x1b[?1002l\x1b[?1000l\x1b[?25h\x1b[?1049l");
    let _ = out.flush();

    loop_res?;
    Ok(TermGfxSessionStats {
        frames_rendered,
        events_dispatched,
        last_state: cur_state,
        protocol: env_cfg.protocol,
    })
}

// ---------------------------------------------------------------------------
// POSIX Raw TTY Adapter (`termios` + `poll` + `TIOCGWINSZ`)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
use crate::line_editor::LinuxTermios;

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LinuxWinsize {
    ws_row: u16,
    ws_col: u16,
    ws_xpixel: u16,
    ws_ypixel: u16,
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct LinuxPollFd {
    pub(crate) fd: i32,
    pub(crate) events: i16,
    pub(crate) revents: i16,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn tcgetattr(fd: i32, termios_p: *mut LinuxTermios) -> i32;
    fn tcsetattr(fd: i32, optional_actions: i32, termios_p: *const LinuxTermios) -> i32;
    fn ioctl(fd: i32, request: usize, ...) -> i32;
    fn poll(fds: *mut LinuxPollFd, nfds: u64, timeout: i32) -> i32;
    fn read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
}

fn read_tty_fd0_unbuffered(dst: &mut [u8]) -> io::Result<usize> {
    #[cfg(target_os = "linux")]
    {
        let n = unsafe { read(0, dst.as_mut_ptr().cast(), dst.len()) };
        if n < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(n as usize)
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        use std::io::Read as _;
        io::stdin().read(dst)
    }
}

fn query_terminal_winsize() -> (u16, u16) {
    #[cfg(target_os = "linux")]
    {
        const TIOCGWINSZ: usize = 0x5413;
        for fd in [1i32, 0i32] {
            let mut ws = LinuxWinsize::default();
            if unsafe { ioctl(fd, TIOCGWINSZ, &mut ws as *mut LinuxWinsize) } == 0
                && ws.ws_col > 0
                && ws.ws_row > 0
            {
                return (ws.ws_col, ws.ws_row);
            }
        }
    }
    (80, 24)
}

#[cfg(target_os = "linux")]
struct TtyRawGuard {
    fd: i32,
    orig: LinuxTermios,
    active: bool,
}

#[cfg(target_os = "linux")]
impl TtyRawGuard {
    fn enter(fd: i32) -> Option<Self> {
        let mut orig = LinuxTermios {
            c_iflag: 0,
            c_oflag: 0,
            c_cflag: 0,
            c_lflag: 0,
            c_line: 0,
            c_cc: [0; 32],
            c_ispeed: 0,
            c_ospeed: 0,
        };
        if unsafe { tcgetattr(fd, &mut orig) } != 0 {
            return None;
        }
        let mut raw = orig;
        // Disable ICRNL/IXON, ECHO/ICANON/ISIG/IEXTEN; CS8; VMIN=0, VTIME=0
        raw.c_iflag &= !(0x0100 | 0x0400);
        raw.c_lflag &= !(0x0008 | 0x0002 | 0x0001 | 0x8000);
        raw.c_cflag |= 0x0030;
        raw.c_cc[6] = 1; // VMIN
        raw.c_cc[5] = 0; // VTIME
        if unsafe { tcsetattr(fd, 0, &raw) } != 0 {
            return None;
        }
        Some(Self {
            fd,
            orig,
            active: true,
        })
    }
}

#[cfg(target_os = "linux")]
impl Drop for TtyRawGuard {
    fn drop(&mut self) {
        if self.active {
            unsafe {
                let _ = tcsetattr(self.fd, 0, &self.orig);
            }
        }
    }
}

/// Run an interactive `/gfx <tool>` session directly on the live terminal (`stdin`/`stdout`).
pub fn run_interactive_tty_gfx(
    store: &WasmToolStore,
    tool: &str,
    explicit_proto: Option<TermGfxProtocol>,
    opt_rel_path: Option<&str>,
    active_ws: Option<&Path>,
) -> Result<TermGfxSessionStats, String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err("/gfx interactive mode requires a TTY (use `/ui <tool>` for loopback HTTP)".into());
    }
    let mut env_cfg = detect_term_gfx_env(explicit_proto);
    if env_cfg.in_tmux
        && !env_cfg.tmux_passthrough_enabled
        && explicit_proto.is_some()
        && env_cfg.protocol != TermGfxProtocol::Halfblock
    {
        // When user explicitly asks for kitty/iterm2/sixel inside tmux, enable DCS passthrough
        // wrapping and print a 1-line reminder if tmux allow-passthrough is off.
        env_cfg.tmux_passthrough_enabled = true;
        eprintln!("note: inside tmux; ensure `tmux set -g allow-passthrough on` so Haven/Mutiny receives inline graphics");
    }

    #[cfg(target_os = "linux")]
    let _raw_guard = TtyRawGuard::enter(0);

    let mut stdout = io::stdout();
    let mut pending_bytes: Vec<u8> = Vec::with_capacity(128);

    run_gfx_loop_with_poller(
        store,
        tool,
        opt_rel_path,
        active_ws,
        env_cfg,
        &mut stdout,
        None,
        |timeout: Duration| {
            let deadline = Instant::now() + timeout;
            loop {
                // If bare ESC arrived, wait briefly (30 ms) in case trailing CSI/APC bytes are in flight
                if pending_bytes.as_slice() == [0x1b] {
                    #[cfg(target_os = "linux")]
                    {
                        let mut pfd = LinuxPollFd {
                            fd: 0,
                            events: 1,
                            revents: 0,
                        };
                        let rc = unsafe { poll(&mut pfd, 1, 30) };
                        if rc > 0 && (pfd.revents & 1) != 0 {
                            let mut tmp = [0u8; 128];
                            if let Ok(n) = read_tty_fd0_unbuffered(&mut tmp) {
                                if n > 0 {
                                    pending_bytes.extend_from_slice(&tmp[..n]);
                                }
                            }
                        }
                    }
                }
                if let Some((ev, consumed)) = parse_term_input_event(&pending_bytes) {
                    pending_bytes.drain(..consumed);
                    if ev == TermInputEvent::Ignore {
                        continue;
                    }
                    return Some(ev);
                }
                let now = Instant::now();
                if now >= deadline {
                    return None;
                }
                let rem_ms = deadline.saturating_duration_since(now).as_millis().min(250) as i32;
                #[cfg(target_os = "linux")]
                {
                    let mut pfd = LinuxPollFd {
                        fd: 0,
                        events: 1, // POLLIN
                        revents: 0,
                    };
                    let rc = unsafe { poll(&mut pfd, 1, rem_ms) };
                    if rc <= 0 || (pfd.revents & 1) == 0 {
                        if Instant::now() >= deadline {
                            return None;
                        }
                        continue;
                    }
                }
                let mut tmp = [0u8; 128];
                match read_tty_fd0_unbuffered(&mut tmp) {
                    Ok(0) => return Some(TermInputEvent::Quit),
                    Ok(n) => pending_bytes.extend_from_slice(&tmp[..n]),
                    Err(_) => return None,
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(1);

    #[test]
    fn kitty_iterm2_sixel_halfblock_and_tmux_dcs_encoders() {
        // 4x6 RGB image (red top half, blue bottom half)
        let mut rgb = Vec::with_capacity(4 * 6 * 3);
        for y in 0..6 {
            for _x in 0..4 {
                if y < 3 {
                    rgb.extend_from_slice(&[255, 0, 0]);
                } else {
                    rgb.extend_from_slice(&[0, 0, 255]);
                }
            }
        }

        // 1. Standard Kitty (`a=T`) vs Mutiny Kitty (`a=t`) + in-place delete (`a=d,d=I,i=77`)
        let kitty_std = encode_kitty_frame(4, 6, &rgb, Some(77), Some((20, 10)), false, false).unwrap();
        let ks = String::from_utf8(kitty_std).unwrap();
        assert!(ks.starts_with("\x1b_Ga=d,d=I,i=77,q=2\x1b\\\x1b_Ga=T,f=100,q=2,i=77,C=1,c=20,r=10,m=0;"));
        assert!(ks.ends_with("\x1b\\"));

        let kitty_mutiny = encode_kitty_frame(4, 6, &rgb, None, None, true, true).unwrap();
        let km = String::from_utf8(kitty_mutiny).unwrap();
        assert!(km.starts_with("\x1bPtmux;\x1b\x1b_Ga=t,f=100,q=2,m=0;"));
        assert!(km.ends_with("\x1b\x1b\\\x1b\\"));

        // 2. iTerm2 OSC 1337
        let iterm = encode_iterm2_frame(4, 6, &rgb, false).unwrap();
        let it_s = String::from_utf8(iterm).unwrap();
        assert!(it_s.starts_with("\x1b]1337;File=inline=1;size="));
        assert!(it_s.contains(";width=4px;height=6px;preserveAspectRatio=1:"));
        assert!(it_s.ends_with("\x07"));

        // 3. DEC Sixel (`ESC P 0;1;0 q "1;1;4;6 ... ESC \`)
        let sixel = encode_sixel_frame(4, 6, &rgb, false).unwrap();
        let sx_s = String::from_utf8(sixel).unwrap();
        assert!(sx_s.starts_with("\x1bP0;1;0q\"1;1;4;6"));
        assert!(sx_s.contains("#180;2;100;0;0")); // red (5*36 = 180)
        assert!(sx_s.contains("#5;2;0;0;100")); // blue (5)
        assert!(sx_s.contains("!4F")); // top 3 rows mask = 0b000111 = 7 + 63 = 70 ('F'), RLE width 4
        assert!(sx_s.contains("!4w")); // bottom 3 rows mask = 0b111000 = 56 + 63 = 119 ('w'), RLE width 4
        assert!(sx_s.ends_with("\x1b\\"));

        // 4. 24-bit TrueColor Halfblock
        let hb = encode_halfblock_frame(4, 6, &rgb, 80, false).unwrap();
        let hb_s = String::from_utf8(hb).unwrap();
        assert!(hb_s.contains("\x1b[38;2;255;0;0;48;2;255;0;0m\u{2580}"));
        assert!(hb_s.contains("\x1b[38;2;0;0;255;48;2;0;0;255m\u{2580}"));
    }

    #[test]
    fn sgr_touch_mouse_and_headless_gfx_session_driver() {
        // SGR press `\x1b[<0;24;8M` and release `\x1b[<0;24;8m`
        let (ev_down, n1) = parse_term_input_event(b"\x1b[<0;24;8Mq").unwrap();
        assert_eq!(n1, 10);
        // Kitty APC `OK` replies and tmux `\x1b[I` focus events are consumed as `Ignore`, not `Quit`
        assert_eq!(
            parse_term_input_event(b"\x1b_Gi=77;OK\x1b\\"),
            Some((TermInputEvent::Ignore, 12))
        );
        assert_eq!(
            parse_term_input_event(b"\x1b[I"),
            Some((TermInputEvent::Ignore, 3))
        );
        assert_eq!(
            ev_down,
            TermInputEvent::Pointer {
                kind: "pointerdown",
                col: 24,
                row: 8,
                button: 0,
            }
        );

        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("crucible-v44-gfx-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = WasmToolStore::open(dir.join("tools")).unwrap();

        let touch_src = r#"
use std::io::{self, Read, Write};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let mut taps: u32 = 0;
    if let Some(idx) = s.find("\"taps\":") {
        let d: String = s[idx + 7..].chars().skip_while(|c| c.is_whitespace()).take_while(|c| c.is_ascii_digit()).collect();
        taps = d.parse().unwrap_or(0);
    }
    if s.contains("\"pointerdown\"") {
        taps += 1;
    }
    let mut out = Vec::with_capacity(64 + 32 * 16 * 3);
    out.extend_from_slice(format!("P6\n# state: {{\"taps\":{taps}}}\n32 16\n255\n").as_bytes());
    out.resize(out.len() + 32 * 16 * 3, (taps * 40) as u8);
    let _ = io::stdout().write_all(&out);
}
"#;
        store
            .forge_tool("touch_pad", "Touch counter P6 surface", touch_src, "{}", "P6\n")
            .unwrap();

        let mut events = VecDeque::from(vec![
            TermInputEvent::Pointer {
                kind: "pointerdown",
                col: 15,
                row: 6,
                button: 0,
            },
            TermInputEvent::Pointer {
                kind: "pointerdown",
                col: 30,
                row: 12,
                button: 0,
            },
            TermInputEvent::Quit,
        ]);
        let mut captured = Vec::new();
        let stats = run_gfx_loop_with_poller(
            &store,
            "touch_pad",
            None,
            None,
            TermGfxEnv {
                protocol: TermGfxProtocol::Kitty,
                is_mutiny: false,
                in_tmux: false,
                tmux_passthrough_enabled: false,
                cols: 80,
                rows: 24,
            },
            &mut captured,
            None,
            |_| events.pop_front(),
        )
        .unwrap();

        assert_eq!(stats.frames_rendered, 3); // init + 2 taps
        assert_eq!(stats.events_dispatched, 2);
        assert_eq!(stats.last_state["taps"], 2);
        let raw_s = String::from_utf8_lossy(&captured);
        assert!(raw_s.contains("\x1b[?1049h"));
        assert!(raw_s.contains("\x1b_Ga=T,f=100,q=2,i=77,C=1"));
        assert!(raw_s.ends_with("\x1b[0m\x1b[?1006l\x1b[?1002l\x1b[?1000l\x1b[?25h\x1b[?1049l"));

        let _ = fs::remove_dir_all(&dir);
    }
}
