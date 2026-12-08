// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Capability-Gated Linux Interactive TTY Seat (`hw:tty[:<cols>x<rows>]`, `V66`).
//!
//! Lets a pure `0`-net / `0`-FS `WASIp2` component interact with a real Linux POSIX
//! pseudo-terminal (`PTY`) like a human user sitting at a terminal:
//! - Zero ambient authority: disabled by default in model sessions unless the user
//!   explicitly grants `--allow-tty` / `--allow-seat` (or `/seat tty` in REPL, or
//!   `--hw hw:tty` on `askel tool run`), and always blocked in `UntrustedExternal`
//!   workspaces via `TaintEscalationDenied`.
//! - Maintains a stateful `cols x rows` VT100/ANSI screen cell buffer (`VtScreen`)
//!   across turns and can emit either raw terminal output, clean 2D screen text
//!   (`{"op":"screen"}`), or an RGB `P6` raster screenshot (`{"op":"screenshot"}`)
//!   for `0 MiB`-extra-VRAM `mmproj` visual self-attention.

#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports, unused_variables))]

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use askel_runtime::sandbox::HwBusCapability;
use serde_json::{json, Value};

static TTY_SEAT_GRANTED: AtomicBool = AtomicBool::new(false);
static GUI_SEAT_GRANTED: AtomicBool = AtomicBool::new(false);

pub fn set_tty_seat_granted(allow: bool) {
    TTY_SEAT_GRANTED.store(allow, Ordering::SeqCst);
}

pub fn is_tty_seat_granted() -> bool {
    TTY_SEAT_GRANTED.load(Ordering::SeqCst)
}

pub fn set_gui_seat_granted(allow: bool) {
    GUI_SEAT_GRANTED.store(allow, Ordering::SeqCst);
}

pub fn is_gui_seat_granted() -> bool {
    GUI_SEAT_GRANTED.load(Ordering::SeqCst)
}

fn env_truthy(suffix: &str) -> bool {
    crate::askel_env(suffix)
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

pub fn init_seat_grants_from_env() {
    if env_truthy("ALLOW_SEAT") {
        set_tty_seat_granted(true);
        set_gui_seat_granted(true);
    }
    if env_truthy("ALLOW_TTY") {
        set_tty_seat_granted(true);
    }
    if env_truthy("ALLOW_GUI") {
        set_gui_seat_granted(true);
    }
}

pub fn format_seat_status() -> String {
    format!(
        "human-seat grants: tty={} · gui={} (use `/seat tty|gui|all|off` or `--allow-tty` / `--allow-gui`)",
        if is_tty_seat_granted() { "GRANTED" } else { "off" },
        if is_gui_seat_granted() { "GRANTED" } else { "off" },
    )
}

/// Defense-in-depth preflight check for model-initiated hardware bus invocations (`resident_tools`).
pub fn check_model_hw_seat_grant(spec: &str) -> Result<(), String> {
    match crate::hw_spec::parse_hw_bus_spec(spec) {
        Some(crate::hw_spec::ParsedBusSpec::Tty { .. }) if !is_tty_seat_granted() => Err(format!(
            "HostSeatNotGranted: Linux TTY seat ('{spec}') requires explicit user consent (`--allow-tty`, `--allow-seat`, or `/seat tty`)"
        )),
        Some(crate::hw_spec::ParsedBusSpec::Gui { .. }) if !is_gui_seat_granted() => Err(format!(
            "HostSeatNotGranted: Linux GUI seat ('{spec}') requires explicit user consent (`--allow-gui`, `--allow-seat`, or `/seat gui`)"
        )),
        _ => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// Portable VT100/ANSI 2D Screen Grid + Crisp 6x10 Monospace P6 Rasterizer
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtCell {
    pub ch: char,
    pub fg: [u8; 3],
    pub bg: [u8; 3],
}

impl Default for VtCell {
    fn default() -> Self {
        Self {
            ch: ' ',
            fg: [216, 222, 233],
            bg: [11, 14, 17],
        }
    }
}

pub struct VtScreen {
    cols: usize,
    rows: usize,
    cells: Vec<VtCell>,
    cur_x: usize,
    cur_y: usize,
    cur_fg: [u8; 3],
    cur_bg: [u8; 3],
    esc_state: EscState,
    csi_buf: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EscState {
    Ground,
    Esc,
    Csi,
    Osc,
    OscEsc,
}

const ANSI_PALETTE: [[u8; 3]; 8] = [
    [18, 23, 29],    // black
    [191, 97, 106],  // red
    [163, 190, 140], // green
    [235, 203, 139], // yellow
    [129, 161, 193], // blue
    [180, 142, 173], // magenta
    [136, 192, 208], // cyan
    [229, 233, 240], // white
];

impl VtScreen {
    pub fn new(cols: usize, rows: usize) -> Self {
        let cols = cols.clamp(20, 240);
        let rows = rows.clamp(6, 120);
        let def = VtCell::default();
        Self {
            cols,
            rows,
            cells: vec![def; cols * rows],
            cur_x: 0,
            cur_y: 0,
            cur_fg: def.fg,
            cur_bg: def.bg,
            esc_state: EscState::Ground,
            csi_buf: Vec::with_capacity(32),
        }
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.cols, self.rows)
    }

    pub fn resize(&mut self, cols: usize, rows: usize) {
        let cols = cols.clamp(20, 240);
        let rows = rows.clamp(6, 120);
        let mut next = vec![VtCell::default(); cols * rows];
        for r in 0..rows.min(self.rows) {
            for c in 0..cols.min(self.cols) {
                next[r * cols + c] = self.cells[r * self.cols + c];
            }
        }
        self.cols = cols;
        self.rows = rows;
        self.cells = next;
        self.cur_x = self.cur_x.min(cols - 1);
        self.cur_y = self.cur_y.min(rows - 1);
    }

    fn scroll_up(&mut self) {
        let cols = self.cols;
        let rows = self.rows;
        self.cells.copy_within(cols..cols * rows, 0);
        let def = VtCell::default();
        for cell in &mut self.cells[(rows - 1) * cols..rows * cols] {
            *cell = def;
        }
    }

    fn line_feed(&mut self) {
        if self.cur_y + 1 < self.rows {
            self.cur_y += 1;
        } else {
            self.scroll_up();
        }
    }

    fn put_char(&mut self, ch: char) {
        if self.cur_x >= self.cols {
            self.cur_x = 0;
            self.line_feed();
        }
        let idx = self.cur_y * self.cols + self.cur_x;
        self.cells[idx] = VtCell {
            ch,
            fg: self.cur_fg,
            bg: self.cur_bg,
        };
        self.cur_x += 1;
    }

    pub fn feed_bytes(&mut self, data: &[u8]) {
        let s = String::from_utf8_lossy(data);
        for ch in s.chars() {
            match self.esc_state {
                EscState::Ground => match ch {
                    '\x1b' => self.esc_state = EscState::Esc,
                    '\r' => self.cur_x = 0,
                    '\n' => {
                        self.cur_x = 0;
                        self.line_feed();
                    }
                    '\x08' => {
                        self.cur_x = self.cur_x.saturating_sub(1);
                    }
                    '\t' => {
                        let next_tab = ((self.cur_x / 8) + 1) * 8;
                        while self.cur_x < next_tab.min(self.cols) {
                            self.put_char(' ');
                        }
                    }
                    c if c.is_control() => {}
                    c => self.put_char(c),
                },
                EscState::Esc => match ch {
                    '[' => {
                        self.csi_buf.clear();
                        self.esc_state = EscState::Csi;
                    }
                    ']' => self.esc_state = EscState::Osc,
                    'c' => {
                        *self = Self::new(self.cols, self.rows);
                    }
                    _ => self.esc_state = EscState::Ground,
                },
                EscState::Osc => match ch {
                    '\x07' => self.esc_state = EscState::Ground,
                    '\x1b' => self.esc_state = EscState::OscEsc,
                    _ => {}
                },
                EscState::OscEsc => {
                    self.esc_state = EscState::Ground;
                }
                EscState::Csi => {
                    if ('\x40'..='\x7e').contains(&ch) {
                        self.apply_csi(ch);
                        self.esc_state = EscState::Ground;
                    } else if self.csi_buf.len() < 64 {
                        self.csi_buf.push(ch as u8);
                    } else {
                        self.esc_state = EscState::Ground;
                    }
                }
            }
        }
    }

    fn parse_csi_params(&self) -> Vec<usize> {
        let raw = std::str::from_utf8(&self.csi_buf).unwrap_or("");
        let clean = raw.trim_start_matches('?').trim_start_matches('>');
        if clean.is_empty() {
            return Vec::new();
        }
        clean
            .split(';')
            .map(|p| p.parse::<usize>().unwrap_or(0))
            .collect()
    }

    fn apply_csi(&mut self, final_ch: char) {
        let params = self.parse_csi_params();
        let p0 = params.first().copied().unwrap_or(0);
        match final_ch {
            'A' => self.cur_y = self.cur_y.saturating_sub(p0.max(1)),
            'B' => self.cur_y = (self.cur_y + p0.max(1)).min(self.rows - 1),
            'C' => self.cur_x = (self.cur_x + p0.max(1)).min(self.cols - 1),
            'D' => self.cur_x = self.cur_x.saturating_sub(p0.max(1)),
            'G' => self.cur_x = p0.saturating_sub(1).min(self.cols - 1),
            'H' | 'f' => {
                let r = params.first().copied().unwrap_or(1).max(1) - 1;
                let c = params.get(1).copied().unwrap_or(1).max(1) - 1;
                self.cur_y = r.min(self.rows - 1);
                self.cur_x = c.min(self.cols - 1);
            }
            'J' => {
                let def = VtCell::default();
                let pos = (self.cur_y * self.cols + self.cur_x).min(self.cells.len());
                match p0 {
                    2 | 3 => self.cells.fill(def),
                    1 => self.cells[..pos].fill(def),
                    _ => self.cells[pos..].fill(def),
                }
            }
            'K' => {
                let def = VtCell::default();
                let row_start = self.cur_y * self.cols;
                let row_end = row_start + self.cols;
                let cur = (row_start + self.cur_x).min(row_end);
                match p0 {
                    2 => self.cells[row_start..row_end].fill(def),
                    1 => self.cells[row_start..cur].fill(def),
                    _ => self.cells[cur..row_end].fill(def),
                }
            }
            'm' => {
                if params.is_empty() {
                    let def = VtCell::default();
                    self.cur_fg = def.fg;
                    self.cur_bg = def.bg;
                    return;
                }
                for &code in &params {
                    match code {
                        0 => {
                            let def = VtCell::default();
                            self.cur_fg = def.fg;
                            self.cur_bg = def.bg;
                        }
                        7 => std::mem::swap(&mut self.cur_fg, &mut self.cur_bg),
                        30..=37 => self.cur_fg = ANSI_PALETTE[code - 30],
                        39 => self.cur_fg = VtCell::default().fg,
                        40..=47 => self.cur_bg = ANSI_PALETTE[code - 40],
                        49 => self.cur_bg = VtCell::default().bg,
                        90..=97 => self.cur_fg = ANSI_PALETTE[code - 90],
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    /// Return the visible 2D terminal screen as trimmed-right UTF-8 lines.
    pub fn render_text(&self) -> String {
        let mut lines: Vec<String> = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let mut s = String::with_capacity(self.cols);
            for c in 0..self.cols {
                s.push(self.cells[r * self.cols + c].ch);
            }
            lines.push(s.trim_end().to_string());
        }
        while lines.last().is_some_and(|l| l.is_empty()) {
            lines.pop();
        }
        lines.join("\n")
    }

    /// Render the live VT100 character/color grid into a Netpbm `P6` RGB8 image (`6x10` cell pitch)
    /// so `mmproj` visual self-attention can inspect TUI applications at `0 MiB` extra VRAM.
    pub fn render_p6(&self) -> Vec<u8> {
        const CW: usize = 6;
        const CH: usize = 10;
        let w = self.cols * CW;
        let h = self.rows * CH;
        let header = format!(
            "P6\n# state: {{\"cols\":{},\"rows\":{},\"cursor\":[{},{}]}}\n{w} {h}\n255\n",
            self.cols, self.rows, self.cur_x, self.cur_y
        );
        let mut out = Vec::with_capacity(header.len() + w * h * 3);
        out.extend_from_slice(header.as_bytes());
        let base = out.len();
        out.resize(base + w * h * 3, 0);
        let rgb = &mut out[base..];

        for r in 0..self.rows {
            for c in 0..self.cols {
                let mut cell = self.cells[r * self.cols + c];
                if r == self.cur_y && c == self.cur_x {
                    std::mem::swap(&mut cell.fg, &mut cell.bg);
                }
                let glyph = mini_glyph_5x7(cell.ch);
                for py in 0..CH {
                    let dst_y = r * CH + py;
                    let row_bits = if (1..=7).contains(&py) {
                        glyph[py - 1]
                    } else {
                        0
                    };
                    for px in 0..CW {
                        let bit_on = px < 5 && ((row_bits >> (4 - px)) & 1) != 0;
                        let col = if bit_on { cell.fg } else { cell.bg };
                        let off = (dst_y * w + (c * CW + px)) * 3;
                        rgb[off..off + 3].copy_from_slice(&col);
                    }
                }
            }
        }
        out
    }
}

/// Compact 5x7 ASCII glyph bitmap table (printable ASCII `0x20..=0x7E`, plus fallback box for Unicode).
fn mini_glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        ' ' => [0, 0, 0, 0, 0, 0, 0],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '"' => [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '\'' => [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '*' => [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x04, 0x00, 0x00, 0x00, 0x04, 0x00],
        ';' => [0x00, 0x04, 0x00, 0x00, 0x04, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '?' => [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        'A' | 'a' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' | 'b' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' | 'c' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' | 'd' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' | 'e' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' | 'f' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' | 'g' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' | 'h' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' | 'i' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' | 'j' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' | 'k' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' | 'l' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' | 'm' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' | 'n' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' | 'o' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' | 'p' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' | 'q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' | 'r' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' | 's' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' | 't' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' | 'u' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' | 'v' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' | 'w' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' | 'x' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' | 'y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' | 'z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        '\\' => [0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '`' => [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        '{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        '~' => [0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00],
        _ => [0x1F, 0x11, 0x15, 0x15, 0x15, 0x11, 0x1F],
    }
}

// ---------------------------------------------------------------------------
// Linux POSIX PTY Interactive Session Bus (`hw:tty`)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
#[repr(C)]
struct LinuxWinsize {
    ws_row: u16,
    ws_col: u16,
    ws_xpixel: u16,
    ws_ypixel: u16,
}

#[cfg(target_os = "linux")]
use crate::term_gfx::LinuxPollFd;

#[cfg(target_os = "linux")]
const TIOCSCTTY: usize = 0x540E;
#[cfg(target_os = "linux")]
const TIOCSWINSZ: usize = 0x5414;
#[cfg(target_os = "linux")]
const POLLIN: i16 = 0x0001;
#[cfg(target_os = "linux")]
const SIGHUP_NUM: i32 = 1;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn setsid() -> i32;
    fn ioctl(fd: i32, request: usize, ...) -> i32;
    fn poll(fds: *mut LinuxPollFd, nfds: u64, timeout: i32) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
}

#[cfg(target_os = "linux")]
struct LivePtySession {
    master: File,
    child: Child,
    screen: VtScreen,
}

#[cfg(target_os = "linux")]
impl Drop for LivePtySession {
    fn drop(&mut self) {
        let pid = self.child.id() as i32;
        if pid > 0 {
            unsafe {
                let _ = kill(-pid, SIGHUP_NUM);
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct LinuxTtySeatBus {
    spec: String,
    cols: u16,
    rows: u16,
    explicit_grant: bool,
    #[cfg(target_os = "linux")]
    session: Mutex<Option<LivePtySession>>,
}

static SHARED_TTY_SEAT: OnceLock<Mutex<Option<Arc<LinuxTtySeatBus>>>> = OnceLock::new();

impl LinuxTtySeatBus {
    pub fn open_shared_or_new(spec: &str, cols: u16, rows: u16, explicit_grant: bool) -> Arc<Self> {
        if !explicit_grant {
            let cell = SHARED_TTY_SEAT.get_or_init(|| Mutex::new(None));
            if let Ok(mut guard) = cell.lock() {
                if let Some(ref existing) = *guard {
                    return Arc::clone(existing);
                }
                let created = Arc::new(Self::new_isolated(spec, cols, rows, false));
                *guard = Some(Arc::clone(&created));
                return created;
            }
        }
        Arc::new(Self::new_isolated(spec, cols, rows, explicit_grant))
    }

    pub fn reset_shared_seat() {
        if let Some(cell) = SHARED_TTY_SEAT.get() {
            if let Ok(mut guard) = cell.lock() {
                *guard = None;
            }
        }
    }

    pub fn new_isolated(spec: &str, cols: u16, rows: u16, explicit_grant: bool) -> Self {
        Self {
            spec: spec.trim().to_string(),
            cols: cols.clamp(20, 240),
            rows: rows.clamp(6, 120),
            explicit_grant,
            #[cfg(target_os = "linux")]
            session: Mutex::new(None),
        }
    }

    fn check_authorized(&self) -> Result<(), String> {
        if self.explicit_grant || is_tty_seat_granted() {
            Ok(())
        } else {
            Err(
                "HostSeatNotGranted: Linux TTY seat (`hw:tty`) requires explicit user consent (`--allow-tty`, `--allow-seat`, `/seat tty`, or `askel tool run ... --hw hw:tty`)"
                    .into(),
            )
        }
    }

    #[cfg(target_os = "linux")]
    fn ensure_spawned<'a>(
        &'a self,
        guard: &'a mut Option<LivePtySession>,
    ) -> Result<&'a mut LivePtySession, String> {
        use std::os::unix::io::AsRawFd;
        use std::os::unix::process::CommandExt;

        let needs_respawn = match guard {
            None => true,
            Some(sess) => sess.child.try_wait().ok().flatten().is_some(),
        };
        if needs_respawn {
            let (master, slave_path) = crate::hw_spec::open_kernel_pty_pair()?;
            let mfd = master.as_raw_fd();
            let ws = LinuxWinsize {
                ws_row: self.rows,
                ws_col: self.cols,
                ws_xpixel: self.cols * 6,
                ws_ypixel: self.rows * 10,
            };
            unsafe {
                let _ = ioctl(mfd, TIOCSWINSZ, &ws as *const LinuxWinsize);
            }

            let s_in = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&slave_path)
                .map_err(|e| format!("open PTY slave {}: {e}", slave_path.display()))?;
            let s_out = s_in
                .try_clone()
                .map_err(|e| format!("clone PTY slave stdout: {e}"))?;
            let s_err = s_in
                .try_clone()
                .map_err(|e| format!("clone PTY slave stderr: {e}"))?;

            let shell = crate::askel_env("TTY_SHELL")
                .or_else(|_| std::env::var("SHELL"))
                .ok()
                .filter(|s| !s.trim().is_empty() && std::path::Path::new(s.trim()).is_file())
                .unwrap_or_else(|| "/bin/sh".to_string());

            let mut cmd = Command::new(&shell);
            cmd.env("TERM", "xterm-256color")
                .env("COLUMNS", self.cols.to_string())
                .env("LINES", self.rows.to_string())
                .stdin(Stdio::from(s_in))
                .stdout(Stdio::from(s_out))
                .stderr(Stdio::from(s_err));

            unsafe {
                cmd.pre_exec(|| {
                    if setsid() < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    let _ = ioctl(0, TIOCSCTTY, 0i32);
                    Ok(())
                });
            }

            let child = cmd
                .spawn()
                .map_err(|e| format!("TtySpawnFailed({shell}): {e}"))?;

            let mut sess = LivePtySession {
                master,
                child,
                screen: VtScreen::new(self.cols as usize, self.rows as usize),
            };
            // Drain initial shell prompt banner quietly.
            let _ = drain_pty_until_quiet(&mut sess, 60, 20, 16_384);
            *guard = Some(sess);
        }
        Ok(guard.as_mut().unwrap())
    }
}

#[cfg(target_os = "linux")]
fn drain_pty_until_quiet(
    sess: &mut LivePtySession,
    initial_wait_ms: u64,
    quiet_settle_ms: u64,
    max_bytes: usize,
) -> Vec<u8> {
    use std::os::unix::io::AsRawFd;

    let fd = sess.master.as_raw_fd();
    let deadline = Instant::now() + Duration::from_millis(initial_wait_ms.clamp(10, 5_000));
    let mut collected = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut got_any = false;

    loop {
        let now = Instant::now();
        if now >= deadline || collected.len() >= max_bytes {
            break;
        }
        let rem_ms = (deadline - now).as_millis() as i32;
        let wait_ms = if got_any {
            (quiet_settle_ms as i32).min(rem_ms).max(1)
        } else {
            rem_ms.min(250).max(1)
        };
        let mut pfd = LinuxPollFd {
            fd,
            events: POLLIN,
            revents: 0,
        };
        let rc = unsafe { poll(&mut pfd as *mut LinuxPollFd, 1, wait_ms) };
        if rc <= 0 {
            if got_any {
                break;
            }
            continue;
        }
        loop {
            match sess.master.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    got_any = true;
                    sess.screen.feed_bytes(&chunk[..n]);
                    let take = n.min(max_bytes.saturating_sub(collected.len()));
                    collected.extend_from_slice(&chunk[..take]);
                    if collected.len() >= max_bytes {
                        break;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
    }
    collected
}

fn translate_named_key(name: &str) -> Option<&'static [u8]> {
    match name.trim().to_ascii_lowercase().as_str() {
        "enter" | "return" => Some(b"\r"),
        "tab" => Some(b"\t"),
        "esc" | "escape" => Some(b"\x1b"),
        "backspace" | "bs" => Some(b"\x7f"),
        "up" => Some(b"\x1b[A"),
        "down" => Some(b"\x1b[B"),
        "right" => Some(b"\x1b[C"),
        "left" => Some(b"\x1b[D"),
        "home" => Some(b"\x1b[H"),
        "end" => Some(b"\x1b[F"),
        "ctrl+c" | "c-c" => Some(b"\x03"),
        "ctrl+d" | "c-d" => Some(b"\x04"),
        "ctrl+z" | "c-z" => Some(b"\x1a"),
        "ctrl+l" | "c-l" => Some(b"\x0c"),
        _ => None,
    }
}

/// Unwrap `resident_tools.rs`'s `{"input": "...", "path": "hw:tty"}` envelope if present.
pub(crate) fn unwrap_resident_envelope(tx: &[u8]) -> &[u8] {
    if tx.first() == Some(&b'{') {
        if let Ok(v) = serde_json::from_slice::<Value>(tx) {
            if v.get("op").is_none() && v.get("event").is_some() {
                if let Some(inp) = v.get("input").and_then(Value::as_str) {
                    let start = tx
                        .windows(inp.len())
                        .position(|w| w == inp.as_bytes());
                    if let Some(off) = start {
                        return &tx[off..off + inp.len()];
                    }
                }
            }
        }
    }
    tx
}

impl HwBusCapability for LinuxTtySeatBus {
    fn info(&self) -> Result<String, String> {
        self.check_authorized()?;
        Ok(json!({
            "bus": "tty",
            "spec": self.spec,
            "connected": cfg!(target_os = "linux"),
            "cols": self.cols,
            "rows": self.rows,
            "ops": ["raw_bytes", "send", "key", "screen", "screenshot", "resize", "reset"],
        })
        .to_string())
    }

    fn xfer(&self, raw_tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        self.check_authorized()?;
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (raw_tx, rx_len);
            Err("UnsupportedPlatform: hw:tty requires Linux".into())
        }

        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;

            let max_rx = if rx_len == 0 {
                256 * 1024
            } else {
                (rx_len as usize).min(2 * 1024 * 1024)
            };
            let tx = unwrap_resident_envelope(raw_tx);

            let mut guard = self
                .session
                .lock()
                .map_err(|_| "tty session lock poisoned".to_string())?;

            // Structured JSON command mode: `{"op": ...}`
            if tx.first() == Some(&b'{') {
                if let Ok(cmd) = serde_json::from_slice::<Value>(tx) {
                    if let Some(op) = cmd.get("op").and_then(Value::as_str) {
                        match op {
                            "reset" => {
                                *guard = None;
                                let _ = self.ensure_spawned(&mut guard)?;
                                return Ok(b"OK: tty reset".to_vec());
                            }
                            "screen" => {
                                let sess = self.ensure_spawned(&mut guard)?;
                                let _ = drain_pty_until_quiet(sess, 25, 10, 32_768);
                                let mut txt = sess.screen.render_text().into_bytes();
                                txt.truncate(max_rx);
                                return Ok(txt);
                            }
                            "screenshot" | "p6" => {
                                let sess = self.ensure_spawned(&mut guard)?;
                                let _ = drain_pty_until_quiet(sess, 25, 10, 32_768);
                                let p6 = sess.screen.render_p6();
                                if p6.len() > max_rx {
                                    return Err(format!(
                                        "RxLimitExceeded: tty P6 frame {} B > rx_len {} B",
                                        p6.len(),
                                        max_rx
                                    ));
                                }
                                return Ok(p6);
                            }
                            "resize" => {
                                let c = cmd.get("cols").and_then(Value::as_u64).unwrap_or(self.cols as u64)
                                    .clamp(20, 240) as u16;
                                let r = cmd.get("rows").and_then(Value::as_u64).unwrap_or(self.rows as u64)
                                    .clamp(6, 120) as u16;
                                let sess = self.ensure_spawned(&mut guard)?;
                                sess.screen.resize(c as usize, r as usize);
                                let ws = LinuxWinsize {
                                    ws_row: r,
                                    ws_col: c,
                                    ws_xpixel: c * 6,
                                    ws_ypixel: r * 10,
                                };
                                unsafe {
                                    let _ = ioctl(sess.master.as_raw_fd(), TIOCSWINSZ, &ws as *const LinuxWinsize);
                                }
                                return Ok(format!("OK: resized {c}x{r}").into_bytes());
                            }
                            "key" => {
                                let key_s = cmd.get("key").and_then(Value::as_str).unwrap_or("");
                                let seq = translate_named_key(key_s)
                                    .ok_or_else(|| format!("UnknownTtyKey: '{key_s}'"))?;
                                let wait_ms = cmd.get("wait_ms").and_then(Value::as_u64).unwrap_or(250);
                                let sess = self.ensure_spawned(&mut guard)?;
                                sess.master
                                    .write_all(seq)
                                    .map_err(|e| format!("TtyWriteFailed: {e}"))?;
                                let _ = sess.master.flush();
                                return Ok(drain_pty_until_quiet(sess, wait_ms, 25, max_rx));
                            }
                            "send" | "type" | "exec" => {
                                let mut text = cmd
                                    .get("text")
                                    .or_else(|| cmd.get("cmd"))
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                if op == "exec" && !text.ends_with('\n') {
                                    text.push('\n');
                                }
                                let wait_ms = cmd.get("wait_ms").and_then(Value::as_u64).unwrap_or(600);
                                let sess = self.ensure_spawned(&mut guard)?;
                                if !text.is_empty() {
                                    sess.master
                                        .write_all(text.as_bytes())
                                        .map_err(|e| format!("TtyWriteFailed: {e}"))?;
                                    let _ = sess.master.flush();
                                }
                                let out = drain_pty_until_quiet(sess, wait_ms, 30, max_rx);
                                if cmd.get("format").and_then(Value::as_str) == Some("p6") {
                                    return Ok(sess.screen.render_p6());
                                }
                                if cmd.get("format").and_then(Value::as_str) == Some("screen") {
                                    let mut s = sess.screen.render_text().into_bytes();
                                    s.truncate(max_rx);
                                    return Ok(s);
                                }
                                return Ok(out);
                            }
                            other => {
                                return Err(format!(
                                    "UnsupportedTtyOp: '{other}' (expected send, exec, key, screen, screenshot, resize, reset)"
                                ));
                            }
                        }
                    }
                }
            }

            // Shorthand keywords: `SCREENSHOT` / `SCREEN`
            if tx == b"SCREENSHOT" {
                let sess = self.ensure_spawned(&mut guard)?;
                let _ = drain_pty_until_quiet(sess, 25, 10, 32_768);
                return Ok(sess.screen.render_p6());
            }
            if tx == b"SCREEN" {
                let sess = self.ensure_spawned(&mut guard)?;
                let _ = drain_pty_until_quiet(sess, 25, 10, 32_768);
                let mut txt = sess.screen.render_text().into_bytes();
                txt.truncate(max_rx);
                return Ok(txt);
            }

            // Raw human terminal keystroke/command stream
            let sess = self.ensure_spawned(&mut guard)?;
            if !tx.is_empty() {
                sess.master
                    .write_all(tx)
                    .map_err(|e| format!("TtyWriteFailed: {e}"))?;
                let _ = sess.master.flush();
            }
            Ok(drain_pty_until_quiet(sess, 200, 25, max_rx))
        }
    }

    fn pcm_write(&self, _samples: &[u8]) -> Result<u32, String> {
        Err("UnsupportedOnTtyBus: pcm_write requires hw:pcm".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wasm_ui_server::parse_ppm_p6;

    #[test]
    fn vt_screen_parses_ansi_cursor_colors_and_renders_valid_p6() {
        let mut vt = VtScreen::new(40, 10);
        vt.feed_bytes(b"\x1b[2J\x1b[1;1H\x1b[32maskel@tty\x1b[0m:~$ echo 42\r\n42\r\n");
        let txt = vt.render_text();
        assert!(txt.contains("askel@tty:~$ echo 42"), "got: {txt}");
        assert!(txt.lines().nth(1) == Some("42"), "got: {txt}");

        let p6 = vt.render_p6();
        let frame = parse_ppm_p6(&p6).expect("valid P6 terminal frame");
        assert_eq!(frame.width, 40 * 6);
        assert_eq!(frame.height, 10 * 10);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_tty_seat_enforces_consent_persists_state_and_renders_p6() {
        let denied = LinuxTtySeatBus::new_isolated("hw:tty", 80, 24, false);
        let err = denied.xfer(b"echo hi\n", 4096).unwrap_err();
        assert!(err.contains("HostSeatNotGranted"), "got: {err}");

        let tty = LinuxTtySeatBus::new_isolated("hw:tty:80x24", 80, 24, true);
        let _ = tty.xfer(b"ASKEL_TTY_VAR=crucible_42\n", 4096).unwrap();
        let out = tty
            .xfer(b"echo \"OUT:${ASKEL_TTY_VAR}:$((6*7))\"\n", 8192)
            .unwrap();
        let out_s = String::from_utf8_lossy(&out);
        assert!(out_s.contains("OUT:crucible_42:42"), "got: {out_s}");

        let scr = tty.xfer(br#"{"op":"screen"}"#, 16384).unwrap();
        assert!(String::from_utf8_lossy(&scr).contains("OUT:crucible_42:42"));

        let shot = tty.xfer(br#"{"op":"screenshot"}"#, 512 * 1024).unwrap();
        let ppm = parse_ppm_p6(&shot).expect("valid P6 PTY screenshot");
        assert_eq!((ppm.width, ppm.height), (480, 240));
    }
}
