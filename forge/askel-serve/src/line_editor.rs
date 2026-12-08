//! Zero-dependency pure-Rust interactive terminal line editor with persistent history,
//! arrow-key navigation, mid-line UTF-8 editing, `Ctrl-R` reverse history search, and
//! `Tab` completion for slash commands and workspace names.
//!
//! Uses Linux POSIX `termios` (`tcgetattr`/`tcsetattr` via `libc` already linked by `std`)
//! with an RAII [`RawModeGuard`] that restores terminal state on every exit or panic.
//! Automatically falls back to plain `BufRead::read_line` when stdin is not a TTY.

#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports, unused_variables))]
use std::fs;
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};

/// Maximum number of history lines persisted on disk.
pub const MAX_HISTORY_ENTRIES: usize = 1000;

/// Built-in slash commands offered by `Tab` completion.
pub const SLASH_COMMANDS: &[&str] = &[
    "/help",
    "/lang",
    "/seat",
    "/status",
    "/list",
    "/models",
    "/model",
    "/tools",
    "/ui",
    "/gfx",
    "/clear",
    "/compact",
    "/reset",
    "/open",
    "/switch",
    "/fork",
    "/test",
    "/diff",
    "/rollback",
    "/promote",
    "/drop",
    "/fix",
    "/quit",
];

/// Result of reading one interactive line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadOutcome {
    Line(String),
    Interrupted,
    Eof,
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct LinuxTermios {
    pub(crate) c_iflag: u32,
    pub(crate) c_oflag: u32,
    pub(crate) c_cflag: u32,
    pub(crate) c_lflag: u32,
    pub(crate) c_line: u8,
    pub(crate) c_cc: [u8; 32],
    pub(crate) c_ispeed: u32,
    pub(crate) c_ospeed: u32,
}

#[cfg(target_os = "linux")]
const _: () = assert!(std::mem::size_of::<LinuxTermios>() == 60);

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
const _: () = assert!(std::mem::size_of::<LinuxWinsize>() == 8);

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn tcgetattr(fd: i32, termios_p: *mut LinuxTermios) -> i32;
    fn tcsetattr(fd: i32, optional_actions: i32, termios_p: *const LinuxTermios) -> i32;
    fn ioctl(fd: i32, request: usize, ...) -> i32;
}

/// Query live terminal column width (`TIOCGWINSZ` on stdout -> stdin -> `$COLUMNS` -> `80`).
pub fn terminal_cols() -> usize {
    #[cfg(target_os = "linux")]
    {
        const TIOCGWINSZ: usize = 0x5413;
        for fd in [1i32, 0i32] {
            let mut ws = LinuxWinsize::default();
            if unsafe { ioctl(fd, TIOCGWINSZ, &mut ws as *mut LinuxWinsize) } == 0 && ws.ws_col > 0
            {
                return ws.ws_col as usize;
            }
        }
    }
    if let Ok(raw) = std::env::var("COLUMNS") {
        if let Ok(cols) = raw.trim().parse::<usize>() {
            if cols > 0 {
                return cols;
            }
        }
    }
    80
}

/// Pure-Rust terminal cell display width for a Unicode scalar value (`0` control, `2` CJK/emoji, `1` default).
pub fn char_display_width(ch: char) -> usize {
    let cp = ch as u32;
    if cp < 0x20 || cp == 0x7F || (0x80..=0x9F).contains(&cp) {
        return 0;
    }
    if matches!(
        cp,
        0x1100..=0x115F
            | 0x2E80..=0x303E
            | 0x3040..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE6F
            | 0xFF01..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x1F300..=0x1FAFF
            | 0x20000..=0x3FFFD
    ) {
        return 2;
    }
    1
}

/// Display width of `s` in terminal cells.
pub fn str_display_width(s: &str) -> usize {
    s.chars().map(char_display_width).sum()
}

/// Tracked multi-row terminal layout across interactive redraws.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TermLayout {
    pub prev_cursor_row: usize,
    pub prev_total_rows: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WrappedPositions {
    end_row: usize,
    end_col: usize,
    target_row: usize,
    target_col: usize,
    ended_at_right_margin: bool,
}

fn layout_wrapped_text(rendered: &str, cursor_char_idx: usize, cols: usize) -> WrappedPositions {
    let cols = cols.max(1);
    let mut row = 0usize;
    let mut col = 0usize;
    let mut target_row = 0usize;
    let mut target_col = 0usize;
    let mut recorded_target = false;

    for (idx, ch) in rendered.chars().enumerate() {
        if idx == cursor_char_idx {
            if col == cols {
                target_row = row + 1;
                target_col = 0;
            } else {
                target_row = row;
                target_col = col;
            }
            recorded_target = true;
        }
        let w = char_display_width(ch);
        if w == 0 {
            continue;
        }
        if col == cols {
            row += 1;
            col = 0;
        }
        if w == 2 && cols >= 2 && col == cols - 1 {
            row += 1;
            col = 0;
        }
        col += w.min(cols);
    }

    let ended_at_right_margin = col == cols;
    let (end_row, end_col) = if ended_at_right_margin {
        (row + 1, 0)
    } else {
        (row, col)
    };
    if !recorded_target {
        target_row = end_row;
        target_col = end_col;
    }

    WrappedPositions {
        end_row,
        end_col,
        target_row,
        target_col,
        ended_at_right_margin,
    }
}

#[cfg(target_os = "linux")]
struct RawModeGuard {
    fd: i32,
    orig: LinuxTermios,
}

#[cfg(target_os = "linux")]
impl RawModeGuard {
    fn enter(fd: i32) -> Result<Self, String> {
        const TCSANOW: i32 = 0;
        const ICANON: u32 = 0x0002;
        const ECHO: u32 = 0x0008;
        const ISIG: u32 = 0x0001;
        const IEXTEN: u32 = 0x8000;
        const IXON: u32 = 0x0400;
        const ICRNL: u32 = 0x0100;
        const VTIME: usize = 5;
        const VMIN: usize = 6;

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
            return Err("tcgetattr failed".into());
        }
        let mut raw = orig;
        raw.c_lflag &= !(ICANON | ECHO | ISIG | IEXTEN);
        raw.c_iflag &= !(IXON | ICRNL);
        raw.c_cc[VMIN] = 1;
        raw.c_cc[VTIME] = 0;
        if unsafe { tcsetattr(fd, TCSANOW, &raw) } != 0 {
            return Err("tcsetattr failed".into());
        }
        Ok(Self { fd, orig })
    }
}

#[cfg(target_os = "linux")]
impl Drop for RawModeGuard {
    fn drop(&mut self) {
        const TCSANOW: i32 = 0;
        let _ = unsafe { tcsetattr(self.fd, TCSANOW, &self.orig) };
    }
}

/// Decoded logical keystroke from raw terminal bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyEvent {
    Char(char),
    Enter,
    Backspace,
    Delete,
    Tab,
    Up,
    Down,
    Left,
    Right,
    WordLeft,
    WordRight,
    Home,
    End,
    CtrlA,
    CtrlC,
    CtrlD,
    CtrlE,
    CtrlG,
    CtrlK,
    CtrlL,
    CtrlN,
    CtrlP,
    CtrlR,
    CtrlU,
    CtrlW,
    Escape,
    Unknown,
}

/// Action returned by the pure line-editing state machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditAction {
    Redraw,
    ClearScreenAndRedraw,
    Submit(String),
    Interrupt,
    Eof,
}

/// Pure, testable line-editing state (UTF-8 char-indexed cursor, history navigation,
/// reverse incremental search, and completion).
#[derive(Debug, Clone)]
pub struct EditState {
    buf: Vec<char>,
    cursor: usize,
    history: Vec<String>,
    /// `None` while editing a fresh draft; `Some(idx)` while browsing `history[idx]`.
    hist_pos: Option<usize>,
    draft_stash: String,
    /// Active `Ctrl-R` incremental reverse search state.
    search_mode: bool,
    search_query: String,
    /// Upper bound index (exclusive) in `history` for cycling older matches.
    search_limit: usize,
    search_match_idx: Option<usize>,
    pre_search_buf: Vec<char>,
    pre_search_cursor: usize,
    model_completions: Vec<String>,
}

impl EditState {
    pub fn new(history: Vec<String>) -> Self {
        let len = history.len();
        Self {
            buf: Vec::new(),
            cursor: 0,
            history,
            hist_pos: None,
            draft_stash: String::new(),
            search_mode: false,
            search_query: String::new(),
            search_limit: len,
            search_match_idx: None,
            pre_search_buf: Vec::new(),
            pre_search_cursor: 0,
            model_completions: Vec::new(),
        }
    }

    pub fn set_model_completions(&mut self, models: Vec<String>) {
        self.model_completions = models;
    }

    pub fn text(&self) -> String {
        self.buf.iter().collect()
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn is_searching(&self) -> bool {
        self.search_mode
    }

    pub fn render_line(&self, prompt: &str) -> (String, usize) {
        if self.search_mode {
            let matched = self
                .search_match_idx
                .and_then(|i| self.history.get(i))
                .map(|s| s.as_str())
                .unwrap_or("");
            let prefix = format!("(reverse-i-search)`{}': ", self.search_query);
            let full = format!("{prefix}{matched}");
            let cur_cols = prefix.chars().count() + matched.chars().count();
            (full, cur_cols)
        } else {
            let text = self.text();
            let cur_cols = prompt.chars().count() + self.cursor;
            (format!("{prompt}{text}"), cur_cols)
        }
    }

    fn set_buffer_from_str(&mut self, s: &str) {
        self.buf = s.chars().collect();
        self.cursor = self.buf.len();
    }

    fn find_reverse_match(&self, query: &str, limit: usize) -> Option<usize> {
        let end = limit.min(self.history.len());
        if end == 0 {
            return None;
        }
        if query.is_empty() {
            return Some(end - 1);
        }
        let q_lower = query.to_lowercase();
        (0..end)
            .rev()
            .find(|&i| self.history[i].to_lowercase().contains(&q_lower))
    }

    fn apply_search_key(&mut self, key: KeyEvent) -> EditAction {
        match key {
            KeyEvent::CtrlR => {
                if let Some(cur) = self.search_match_idx {
                    if let Some(prev) = self.find_reverse_match(&self.search_query, cur) {
                        self.search_match_idx = Some(prev);
                        self.search_limit = prev;
                    }
                }
                EditAction::Redraw
            }
            KeyEvent::Enter => {
                let chosen = self
                    .search_match_idx
                    .and_then(|i| self.history.get(i))
                    .cloned()
                    .unwrap_or_else(|| self.pre_search_buf.iter().collect());
                self.search_mode = false;
                self.set_buffer_from_str(&chosen);
                EditAction::Submit(chosen)
            }
            KeyEvent::Escape | KeyEvent::Right | KeyEvent::Left | KeyEvent::Tab => {
                if let Some(chosen) = self
                    .search_match_idx
                    .and_then(|i| self.history.get(i))
                    .cloned()
                {
                    self.set_buffer_from_str(&chosen);
                } else {
                    self.buf = self.pre_search_buf.clone();
                    self.cursor = self.pre_search_cursor;
                }
                self.search_mode = false;
                EditAction::Redraw
            }
            KeyEvent::CtrlG | KeyEvent::CtrlC => {
                self.buf = self.pre_search_buf.clone();
                self.cursor = self.pre_search_cursor;
                self.search_mode = false;
                EditAction::Redraw
            }
            KeyEvent::Backspace => {
                self.search_query.pop();
                self.search_limit = self.history.len();
                self.search_match_idx = self.find_reverse_match(&self.search_query, self.search_limit);
                EditAction::Redraw
            }
            KeyEvent::Char(ch) => {
                self.search_query.push(ch);
                self.search_limit = self.history.len();
                self.search_match_idx = self.find_reverse_match(&self.search_query, self.search_limit);
                EditAction::Redraw
            }
            _ => EditAction::Redraw,
        }
    }

    pub fn apply_key(&mut self, key: KeyEvent, completions: &[String]) -> EditAction {
        if self.search_mode {
            return self.apply_search_key(key);
        }

        match key {
            KeyEvent::Enter => EditAction::Submit(self.text()),
            KeyEvent::CtrlC => {
                self.buf.clear();
                self.cursor = 0;
                self.hist_pos = None;
                EditAction::Interrupt
            }
            KeyEvent::CtrlD => {
                if self.buf.is_empty() {
                    EditAction::Eof
                } else if self.cursor < self.buf.len() {
                    self.buf.remove(self.cursor);
                    EditAction::Redraw
                } else {
                    EditAction::Redraw
                }
            }
            KeyEvent::CtrlL => EditAction::ClearScreenAndRedraw,
            KeyEvent::CtrlR => {
                self.search_mode = true;
                self.pre_search_buf = self.buf.clone();
                self.pre_search_cursor = self.cursor;
                self.search_query.clear();
                self.search_limit = self.history.len();
                self.search_match_idx = self.find_reverse_match("", self.search_limit);
                EditAction::Redraw
            }
            KeyEvent::Char(ch) => {
                self.buf.insert(self.cursor, ch);
                self.cursor += 1;
                EditAction::Redraw
            }
            KeyEvent::Backspace => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                    self.buf.remove(self.cursor);
                }
                EditAction::Redraw
            }
            KeyEvent::Delete => {
                if self.cursor < self.buf.len() {
                    self.buf.remove(self.cursor);
                }
                EditAction::Redraw
            }
            KeyEvent::Left => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                }
                EditAction::Redraw
            }
            KeyEvent::Right => {
                if self.cursor < self.buf.len() {
                    self.cursor += 1;
                }
                EditAction::Redraw
            }
            KeyEvent::WordLeft => {
                while self.cursor > 0 && self.buf[self.cursor - 1].is_whitespace() {
                    self.cursor -= 1;
                }
                while self.cursor > 0 && !self.buf[self.cursor - 1].is_whitespace() {
                    self.cursor -= 1;
                }
                EditAction::Redraw
            }
            KeyEvent::WordRight => {
                while self.cursor < self.buf.len() && self.buf[self.cursor].is_whitespace() {
                    self.cursor += 1;
                }
                while self.cursor < self.buf.len() && !self.buf[self.cursor].is_whitespace() {
                    self.cursor += 1;
                }
                EditAction::Redraw
            }
            KeyEvent::Home | KeyEvent::CtrlA => {
                self.cursor = 0;
                EditAction::Redraw
            }
            KeyEvent::End | KeyEvent::CtrlE => {
                self.cursor = self.buf.len();
                EditAction::Redraw
            }
            KeyEvent::CtrlU => {
                if self.cursor > 0 {
                    self.buf.drain(0..self.cursor);
                    self.cursor = 0;
                }
                EditAction::Redraw
            }
            KeyEvent::CtrlK => {
                self.buf.truncate(self.cursor);
                EditAction::Redraw
            }
            KeyEvent::CtrlW => {
                let end = self.cursor;
                while self.cursor > 0 && self.buf[self.cursor - 1].is_whitespace() {
                    self.cursor -= 1;
                }
                while self.cursor > 0 && !self.buf[self.cursor - 1].is_whitespace() {
                    self.cursor -= 1;
                }
                if self.cursor < end {
                    self.buf.drain(self.cursor..end);
                }
                EditAction::Redraw
            }
            KeyEvent::Up | KeyEvent::CtrlP => {
                if self.history.is_empty() {
                    return EditAction::Redraw;
                }
                match self.hist_pos {
                    None => {
                        self.draft_stash = self.text();
                        let idx = self.history.len() - 1;
                        self.hist_pos = Some(idx);
                        let item = self.history[idx].clone();
                        self.set_buffer_from_str(&item);
                    }
                    Some(idx) if idx > 0 => {
                        let next = idx - 1;
                        self.hist_pos = Some(next);
                        let item = self.history[next].clone();
                        self.set_buffer_from_str(&item);
                    }
                    Some(_) => {}
                }
                EditAction::Redraw
            }
            KeyEvent::Down | KeyEvent::CtrlN => {
                match self.hist_pos {
                    None => {}
                    Some(idx) if idx + 1 < self.history.len() => {
                        let next = idx + 1;
                        self.hist_pos = Some(next);
                        let item = self.history[next].clone();
                        self.set_buffer_from_str(&item);
                    }
                    Some(_) => {
                        self.hist_pos = None;
                        let stash = self.draft_stash.clone();
                        self.set_buffer_from_str(&stash);
                    }
                }
                EditAction::Redraw
            }
            KeyEvent::Tab => {
                self.apply_tab_completion(completions);
                EditAction::Redraw
            }
            KeyEvent::Escape | KeyEvent::CtrlG | KeyEvent::Unknown => EditAction::Redraw,
        }
    }

    fn apply_tab_completion(&mut self, workspace_names: &[String]) {
        // Complete only when cursor is at the end of the line.
        if self.cursor != self.buf.len() {
            return;
        }
        let line = self.text();
        if line.starts_with('/') && !line.contains(' ') {
            let matches: Vec<&str> = SLASH_COMMANDS
                .iter()
                .copied()
                .filter(|c| c.starts_with(&line))
                .collect();
            if matches.len() == 1 {
                self.set_buffer_from_str(&format!("{} ", matches[0]));
            } else if matches.len() > 1 {
                let common = longest_common_prefix(&matches);
                if common.len() > line.len() {
                    self.set_buffer_from_str(&common);
                }
            }
            return;
        }
        // Complete workspace names after workspace-taking slash commands.
        let ws_cmds = ["/switch ", "/drop ", "/fork ", "/promote ", "/rollback ", "/diff "];
        for prefix in ws_cmds {
            if let Some(arg) = line.strip_prefix(prefix) {
                if !arg.contains(' ') {
                    let matches: Vec<&str> = workspace_names
                        .iter()
                        .map(|s| s.as_str())
                        .filter(|w| w.starts_with(arg))
                        .collect();
                    if matches.len() == 1 {
                        self.set_buffer_from_str(&format!("{prefix}{}", matches[0]));
                    } else if matches.len() > 1 {
                        let common = longest_common_prefix(&matches);
                        if common.len() > arg.len() {
                            self.set_buffer_from_str(&format!("{prefix}{common}"));
                        }
                    }
                }
                return;
            }
        }
        if let Some(arg) = line.strip_prefix("/model ") {
            if !arg.contains(' ') {
                let q = arg.to_ascii_lowercase();
                let matches: Vec<&str> = self
                    .model_completions
                    .iter()
                    .map(String::as_str)
                    .filter(|m| m.to_ascii_lowercase().starts_with(&q))
                    .collect();
                if matches.len() == 1 {
                    self.set_buffer_from_str(&format!("/model {}", matches[0]));
                } else if matches.len() > 1 {
                    let common = longest_common_prefix(&matches);
                    if common.chars().count() > arg.chars().count() {
                        self.set_buffer_from_str(&format!("/model {common}"));
                    }
                }
            }
        }
    }
}

fn longest_common_prefix(items: &[&str]) -> String {
    let Some(first) = items.first() else {
        return String::new();
    };
    let mut prefix: Vec<char> = first.chars().collect();
    for item in &items[1..] {
        let mut keep = 0usize;
        for (a, b) in prefix.iter().zip(item.chars()) {
            if *a == b {
                keep += 1;
            } else {
                break;
            }
        }
        prefix.truncate(keep);
    }
    prefix.into_iter().collect()
}

/// Read one logical key event from a raw byte reader (handling UTF-8 multibyte chars and
/// CSI/SS3 ANSI escape sequences).
pub fn read_key_event<R: Read>(reader: &mut R) -> io::Result<Option<KeyEvent>> {
    let mut b = [0u8; 1];
    match reader.read(&mut b)? {
        0 => return Ok(None),
        _ => {}
    }
    let ch = b[0];
    let ev = match ch {
        b'\r' | b'\n' => KeyEvent::Enter,
        0x7f | 0x08 => KeyEvent::Backspace,
        b'\t' => KeyEvent::Tab,
        0x01 => KeyEvent::CtrlA,
        0x03 => KeyEvent::CtrlC,
        0x04 => KeyEvent::CtrlD,
        0x05 => KeyEvent::CtrlE,
        0x07 => KeyEvent::CtrlG,
        0x0b => KeyEvent::CtrlK,
        0x0c => KeyEvent::CtrlL,
        0x0e => KeyEvent::CtrlN,
        0x10 => KeyEvent::CtrlP,
        0x12 => KeyEvent::CtrlR,
        0x15 => KeyEvent::CtrlU,
        0x17 => KeyEvent::CtrlW,
        0x1b => parse_escape_seq(reader)?,
        c if c >= 0x20 => {
            if c < 0x80 {
                KeyEvent::Char(c as char)
            } else {
                let need = if (c & 0xE0) == 0xC0 {
                    2
                } else if (c & 0xF0) == 0xE0 {
                    3
                } else if (c & 0xF8) == 0xF0 {
                    4
                } else {
                    return Ok(Some(KeyEvent::Unknown));
                };
                let mut utf = [0u8; 4];
                utf[0] = c;
                reader.read_exact(&mut utf[1..need])?;
                match std::str::from_utf8(&utf[..need])
                    .ok()
                    .and_then(|s| s.chars().next())
                {
                    Some(decoded) => KeyEvent::Char(decoded),
                    None => KeyEvent::Unknown,
                }
            }
        }
        _ => KeyEvent::Unknown,
    };
    Ok(Some(ev))
}

fn parse_escape_seq<R: Read>(reader: &mut R) -> io::Result<KeyEvent> {
    let mut seq = [0u8; 1];
    if reader.read(&mut seq)? == 0 {
        return Ok(KeyEvent::Escape);
    }
    match seq[0] {
        b'[' => {
            let mut params = Vec::new();
            let mut next = [0u8; 1];
            loop {
                if reader.read(&mut next)? == 0 {
                    return Ok(KeyEvent::Escape);
                }
                let byte = next[0];
                if (0x40..=0x7E).contains(&byte) {
                    return Ok(decode_csi(&params, byte));
                }
                params.push(byte);
                if params.len() > 16 {
                    return Ok(KeyEvent::Unknown);
                }
            }
        }
        b'O' => {
            let mut next = [0u8; 1];
            if reader.read(&mut next)? == 0 {
                return Ok(KeyEvent::Escape);
            }
            Ok(match next[0] {
                b'A' => KeyEvent::Up,
                b'B' => KeyEvent::Down,
                b'C' => KeyEvent::Right,
                b'D' => KeyEvent::Left,
                b'H' => KeyEvent::Home,
                b'F' => KeyEvent::End,
                _ => KeyEvent::Unknown,
            })
        }
        b'b' => Ok(KeyEvent::WordLeft),
        b'f' => Ok(KeyEvent::WordRight),
        _ => Ok(KeyEvent::Escape),
    }
}

fn decode_csi(params: &[u8], final_byte: u8) -> KeyEvent {
    match (params, final_byte) {
        (b"", b'A') => KeyEvent::Up,
        (b"", b'B') => KeyEvent::Down,
        (b"", b'C') => KeyEvent::Right,
        (b"", b'D') => KeyEvent::Left,
        (b"", b'H') => KeyEvent::Home,
        (b"", b'F') => KeyEvent::End,
        (b"1", b'~') | (b"7", b'~') => KeyEvent::Home,
        (b"4", b'~') | (b"8", b'~') => KeyEvent::End,
        (b"3", b'~') => KeyEvent::Delete,
        (b"1;5", b'D') | (b"1;3", b'D') => KeyEvent::WordLeft,
        (b"1;5", b'C') | (b"1;3", b'C') => KeyEvent::WordRight,
        _ => KeyEvent::Unknown,
    }
}

/// Interactive line editor with optional persistent history file.
pub struct LineEditor {
    history: Vec<String>,
    history_path: Option<PathBuf>,
    model_completions: Vec<String>,
}

impl LineEditor {
    pub fn new(history_path: Option<PathBuf>) -> Self {
        let mut history = Vec::new();
        if let Some(ref p) = history_path {
            if let Ok(raw) = fs::read_to_string(p) {
                for line in raw.lines() {
                    let t = line.trim();
                    if !t.is_empty() {
                        history.push(t.to_string());
                    }
                }
                if history.len() > MAX_HISTORY_ENTRIES {
                    let drain_n = history.len() - MAX_HISTORY_ENTRIES;
                    history.drain(0..drain_n);
                }
            }
        }
        Self {
            history,
            history_path,
            model_completions: Vec::new(),
        }
    }

    pub fn set_model_completions(&mut self, models: Vec<String>) {
        self.model_completions = models;
    }

    pub fn push_history(&mut self, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.history.last().map(|s| s.as_str()) == Some(trimmed) {
            return;
        }
        self.history.push(trimmed.to_string());
        if self.history.len() > MAX_HISTORY_ENTRIES {
            let drain_n = self.history.len() - MAX_HISTORY_ENTRIES;
            self.history.drain(0..drain_n);
        }
        self.save_history();
    }

    pub fn history(&self) -> &[String] {
        &self.history
    }

    fn save_history(&self) {
        let Some(ref p) = self.history_path else {
            return;
        };
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let mut content = String::new();
        for entry in &self.history {
            content.push_str(entry);
            content.push('\n');
        }
        let _ = fs::write(p, content);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o600));
        }
    }

    /// Read one line. Uses raw-mode interactive editing on a TTY, or plain `BufRead::read_line`
    /// when stdin is piped/redirected.
    pub fn read_line(
        &mut self,
        prompt: &str,
        workspace_completions: &[String],
    ) -> Result<ReadOutcome, String> {
        let stdin = io::stdin();
        if !stdin.is_terminal() {
            let mut line = String::new();
            let mut reader = stdin.lock();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("read stdin: {e}"))?;
            if n == 0 {
                return Ok(ReadOutcome::Eof);
            }
            return Ok(ReadOutcome::Line(line));
        }

        #[cfg(target_os = "linux")]
        {
            self.read_line_raw_linux(prompt, workspace_completions)
        }

        #[cfg(not(target_os = "linux"))]
        {
            print!("{prompt}");
            let _ = io::stdout().flush();
            let mut line = String::new();
            let mut reader = stdin.lock();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("read stdin: {e}"))?;
            if n == 0 {
                println!();
                return Ok(ReadOutcome::Eof);
            }
            Ok(ReadOutcome::Line(line))
        }
    }

    #[cfg(target_os = "linux")]
    fn read_line_raw_linux(
        &mut self,
        prompt: &str,
        workspace_completions: &[String],
    ) -> Result<ReadOutcome, String> {
        let _guard = RawModeGuard::enter(0)?;
        let mut state = EditState::new(self.history.clone());
        state.set_model_completions(self.model_completions.clone());
        let mut layout = TermLayout::default();
        let mut stdout = io::stdout();
        let stdin = io::stdin();
        let mut reader = stdin.lock();

        redraw_tty_line(&mut stdout, prompt, &state, &mut layout)?;

        loop {
            let Some(key) = read_key_event(&mut reader).map_err(|e| format!("read tty: {e}"))?
            else {
                finish_tty_line(&mut stdout, &layout, "\r\n")?;
                return Ok(ReadOutcome::Eof);
            };
            match state.apply_key(key, workspace_completions) {
                EditAction::Redraw => {
                    redraw_tty_line(&mut stdout, prompt, &state, &mut layout)?;
                }
                EditAction::ClearScreenAndRedraw => {
                    write!(stdout, "\x1b[2J\x1b[H").map_err(|e| e.to_string())?;
                    layout = TermLayout::default();
                    redraw_tty_line(&mut stdout, prompt, &state, &mut layout)?;
                }
                EditAction::Submit(line) => {
                    finish_tty_line(&mut stdout, &layout, "\r\n")?;
                    return Ok(ReadOutcome::Line(line));
                }
                EditAction::Interrupt => {
                    finish_tty_line(&mut stdout, &layout, "^C\r\n")?;
                    return Ok(ReadOutcome::Interrupted);
                }
                EditAction::Eof => {
                    finish_tty_line(&mut stdout, &layout, "\r\n")?;
                    return Ok(ReadOutcome::Eof);
                }
            }
        }
    }
}

/// Move cursor down past any wrapped rows below `prev_cursor_row` before terminating a line.
pub fn finish_tty_line<W: Write>(
    out: &mut W,
    layout: &TermLayout,
    suffix: &str,
) -> Result<(), String> {
    let end_row = layout.prev_total_rows.saturating_sub(1);
    if end_row > layout.prev_cursor_row {
        let down = end_row - layout.prev_cursor_row;
        write!(out, "\x1b[{down}B").map_err(|e| e.to_string())?;
    }
    write!(out, "{suffix}").map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())
}

/// Stateful multi-row redraw with explicit terminal column width `cols` and VT100 `xenl`
/// delayed-wrap resolution (`\r\n` when the rendered text fills column `cols - 1`).
pub fn redraw_tty_line_with_cols<W: Write>(
    out: &mut W,
    prompt: &str,
    state: &EditState,
    cols: usize,
    layout: &mut TermLayout,
) -> Result<(), String> {
    let (rendered, cursor_char_idx) = state.render_line(prompt);
    let pos = layout_wrapped_text(&rendered, cursor_char_idx, cols);

    // 1. Return to prompt origin (row 0, col 0) and clear all previously wrapped rows.
    write!(out, "\r").map_err(|e| e.to_string())?;
    if layout.prev_cursor_row > 0 {
        write!(out, "\x1b[{}A", layout.prev_cursor_row).map_err(|e| e.to_string())?;
    }
    write!(out, "\x1b[J").map_err(|e| e.to_string())?;

    // 2. Render full prompt + buffer, resolving VT100/tmux/Ghostty `xenl` delayed-wrap when the
    //    last printed cell filled column `cols - 1`.
    write!(out, "{rendered}").map_err(|e| e.to_string())?;
    if pos.ended_at_right_margin {
        write!(out, "\r\n").map_err(|e| e.to_string())?;
    }

    // 3. Reposition from unambiguous `(end_row, end_col)` to `(target_row, target_col)`.
    if pos.end_row > pos.target_row {
        write!(out, "\x1b[{}A", pos.end_row - pos.target_row).map_err(|e| e.to_string())?;
    } else if pos.end_row < pos.target_row {
        write!(out, "\x1b[{}B", pos.target_row - pos.end_row).map_err(|e| e.to_string())?;
    }
    if pos.end_row != pos.target_row || pos.end_col != pos.target_col {
        write!(out, "\r").map_err(|e| e.to_string())?;
        if pos.target_col > 0 {
            write!(out, "\x1b[{}C", pos.target_col).map_err(|e| e.to_string())?;
        }
    }

    layout.prev_cursor_row = pos.target_row;
    layout.prev_total_rows = pos.end_row + 1;
    out.flush().map_err(|e| e.to_string())
}

#[cfg(target_os = "linux")]
fn redraw_tty_line<W: Write>(
    out: &mut W,
    prompt: &str,
    state: &EditState,
    layout: &mut TermLayout,
) -> Result<(), String> {
    let cols = terminal_cols();
    redraw_tty_line_with_cols(out, prompt, state, cols, layout)
}

/// Resolve default persistent history file path (`${XDG_STATE_HOME:-$HOME/.local/state}/askel/history`).
pub fn default_history_path(state_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = state_dir {
        return Some(dir.join("history"));
    }
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        if !xdg.trim().is_empty() {
            return Some(PathBuf::from(xdg).join("askel").join("history"));
        }
    }
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .map(|h| {
            PathBuf::from(h)
                .join(".local")
                .join("state")
                .join("askel")
                .join("history")
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn edit_state_history_navigation_preserves_draft_and_edits_utf8() {
        let hist = vec!["/list".to_string(), "/fork exp".to_string()];
        let mut st = EditState::new(hist);

        // Type a draft with UTF-8 character and mid-line cursor insert
        for ch in "hi µs".chars() {
            st.apply_key(KeyEvent::Char(ch), &[]);
        }
        st.apply_key(KeyEvent::Left, &[]);
        st.apply_key(KeyEvent::Left, &[]);
        st.apply_key(KeyEvent::Char('5'), &[]);
        assert_eq!(st.text(), "hi 5µs");

        // Up recalls newest history, second Up recalls older, Down restores draft!
        st.apply_key(KeyEvent::Up, &[]);
        assert_eq!(st.text(), "/fork exp");
        st.apply_key(KeyEvent::Up, &[]);
        assert_eq!(st.text(), "/list");
        st.apply_key(KeyEvent::Down, &[]);
        assert_eq!(st.text(), "/fork exp");
        st.apply_key(KeyEvent::Down, &[]);
        assert_eq!(st.text(), "hi 5µs");

        // Ctrl-W deletes last word, Ctrl-A + Ctrl-K clears rest
        st.apply_key(KeyEvent::End, &[]);
        st.apply_key(KeyEvent::CtrlW, &[]);
        assert_eq!(st.text(), "hi ");
        st.apply_key(KeyEvent::Home, &[]);
        st.apply_key(KeyEvent::CtrlK, &[]);
        assert_eq!(st.text(), "");
        assert_eq!(st.apply_key(KeyEvent::CtrlD, &[]), EditAction::Eof);
    }

    #[test]
    fn edit_state_ctrl_r_reverse_search_and_tab_completion() {
        let hist = vec![
            "Summarize src/lib.rs".to_string(),
            "/fork exp".to_string(),
            "/switch demo".to_string(),
            "/fork beta".to_string(),
        ];
        let mut st = EditState::new(hist);
        let ws = vec!["demo".to_string(), "demo@exp".to_string(), "inbox".to_string()];

        // Ctrl-R incremental search for "fork" -> matches newest first, second Ctrl-R cycles older!
        st.apply_key(KeyEvent::CtrlR, &ws);
        assert!(st.is_searching());
        for ch in "fork".chars() {
            st.apply_key(KeyEvent::Char(ch), &ws);
        }
        let (line1, _) = st.render_line("demo> ");
        assert!(line1.contains("/fork beta"), "got: {line1}");
        st.apply_key(KeyEvent::CtrlR, &ws);
        let (line2, _) = st.render_line("demo> ");
        assert!(line2.contains("/fork exp"), "got: {line2}");
        assert_eq!(
            st.apply_key(KeyEvent::Enter, &ws),
            EditAction::Submit("/fork exp".to_string())
        );

        // Tab completion on slash command & workspace argument
        let mut st2 = EditState::new(Vec::new());
        for ch in "/sw".chars() {
            st2.apply_key(KeyEvent::Char(ch), &ws);
        }
        st2.apply_key(KeyEvent::Tab, &ws);
        assert_eq!(st2.text(), "/switch ");
        for ch in "in".chars() {
            st2.apply_key(KeyEvent::Char(ch), &ws);
        }
        st2.apply_key(KeyEvent::Tab, &ws);
        assert_eq!(st2.text(), "/switch inbox");
    }

    #[test]
    fn escape_sequence_parser_decodes_arrows_delete_ctrl_arrows_and_utf8() {
        let stream: Vec<u8> = [
            b"\x1b[A".as_slice(),     // Up
            b"\x1b[B",                // Down
            b"\x1b[C",                // Right
            b"\x1b[D",                // Left
            b"\x1b[3~",               // Delete
            b"\x1b[1;5D",             // Ctrl-Left
            b"\x1b[1;5C",             // Ctrl-Right
            b"\x1bOH",                // Home (SS3)
            b"\x1bOF",                // End (SS3)
            "µ".as_bytes(),           // 2-byte UTF-8
            b"\x12",                  // Ctrl-R
            b"\r",                    // Enter
        ]
        .concat();
        let mut cur = Cursor::new(stream);
        let mut got = Vec::new();
        while let Some(ev) = read_key_event(&mut cur).unwrap() {
            got.push(ev);
        }
        assert_eq!(
            got,
            vec![
                KeyEvent::Up,
                KeyEvent::Down,
                KeyEvent::Right,
                KeyEvent::Left,
                KeyEvent::Delete,
                KeyEvent::WordLeft,
                KeyEvent::WordRight,
                KeyEvent::Home,
                KeyEvent::End,
                KeyEvent::Char('µ'),
                KeyEvent::CtrlR,
                KeyEvent::Enter,
            ]
        );
    }

    #[test]
    fn persistent_history_deduplicates_and_roundtrips() {
        let dir = std::env::temp_dir().join(format!("crucible-hist-ut-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("history");

        let mut ed = LineEditor::new(Some(path.clone()));
        ed.push_history("/list");
        ed.push_history("/list"); // consecutive dup ignored
        ed.push_history("What does add do?");
        ed.push_history("   "); // empty ignored
        assert_eq!(ed.history(), &["/list", "What does add do?"]);

        let ed2 = LineEditor::new(Some(path));
        assert_eq!(ed2.history(), &["/list", "What does add do?"]);

        let _ = fs::remove_dir_all(&dir);
    }

    /// Minimal VT100 / tmux / Ghostty `xenl` (delayed-wrap) virtual screen for deterministic
    /// multi-row redraw verification across arbitrary pane sizes (including bottom-row scrolling).
    struct VtScreen {
        cols: usize,
        rows: usize,
        cells: Vec<Vec<char>>,
        row: usize,
        col: usize,
        pending_wrap: bool,
    }

    impl VtScreen {
        fn new(cols: usize, rows: usize, start_row: usize) -> Self {
            Self {
                cols,
                rows,
                cells: vec![vec![' '; cols]; rows],
                row: start_row.min(rows - 1),
                col: 0,
                pending_wrap: false,
            }
        }

        fn newline(&mut self) {
            self.pending_wrap = false;
            if self.row + 1 < self.rows {
                self.row += 1;
            } else {
                self.cells.remove(0);
                self.cells.push(vec![' '; self.cols]);
            }
        }

        fn feed(&mut self, bytes: &[u8]) {
            let s = std::str::from_utf8(bytes).expect("utf8 output");
            let chars: Vec<char> = s.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                match chars[i] {
                    '\r' => {
                        self.col = 0;
                        self.pending_wrap = false;
                        i += 1;
                    }
                    '\n' => {
                        self.newline();
                        i += 1;
                    }
                    '\x1b' if i + 1 < chars.len() && chars[i + 1] == '[' => {
                        i += 2;
                        let mut num_s = String::new();
                        while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == ';') {
                            num_s.push(chars[i]);
                            i += 1;
                        }
                        let cmd = chars.get(i).copied().unwrap_or(' ');
                        i += 1;
                        let n = num_s.parse::<usize>().unwrap_or(1).max(1);
                        self.pending_wrap = false;
                        match cmd {
                            'A' => self.row = self.row.saturating_sub(n),
                            'B' => self.row = (self.row + n).min(self.rows - 1),
                            'C' => self.col = (self.col + n).min(self.cols - 1),
                            'D' => self.col = self.col.saturating_sub(n),
                            'J' => {
                                for c in self.col..self.cols {
                                    self.cells[self.row][c] = ' ';
                                }
                                for r in (self.row + 1)..self.rows {
                                    for c in 0..self.cols {
                                        self.cells[r][c] = ' ';
                                    }
                                }
                            }
                            'K' => {
                                for c in self.col..self.cols {
                                    self.cells[self.row][c] = ' ';
                                }
                            }
                            _ => {}
                        }
                    }
                    ch => {
                        let w = char_display_width(ch);
                        if w > 0 {
                            if self.pending_wrap {
                                self.col = 0;
                                self.newline();
                            }
                            if w == 2 && self.cols >= 2 && self.col == self.cols - 1 {
                                self.cells[self.row][self.col] = ' ';
                                self.col = 0;
                                self.newline();
                            }
                            self.cells[self.row][self.col] = ch;
                            if w == 2 && self.col + 1 < self.cols {
                                self.cells[self.row][self.col + 1] = '\0';
                            }
                            if self.col + w >= self.cols {
                                self.col = self.cols - 1;
                                self.pending_wrap = true;
                            } else {
                                self.col += w;
                            }
                        }
                        i += 1;
                    }
                }
            }
        }

        fn dump_trimmed(&self) -> String {
            self.cells
                .iter()
                .map(|r| {
                    r.iter()
                        .filter(|&&c| c != '\0')
                        .collect::<String>()
                        .trim_end()
                        .to_string()
                })
                .collect::<Vec<_>>()
                .join("\n")
        }

        fn joined_nonempty(&self) -> String {
            self.cells
                .iter()
                .map(|r| r.iter().filter(|&&c| c != '\0').collect::<String>())
                .filter(|l| !l.trim().is_empty())
                .collect::<Vec<_>>()
                .join("")
                .trim_end()
                .to_string()
        }
    }

    #[test]
    fn multi_row_redraw_56_cols_handles_exact_wrap_midline_edits_history_and_bottom_scroll() {
        let prompt = "fieldsmith> "; // 12 cols
        let long_input = "plan how you will contribute to the progression of fieldsmith and verify multi-line wrapping across 130 columns cleanly!";

        for start_row in [3usize, 24usize] {
            let mut scr = VtScreen::new(56, 25, start_row);
            let mut st = EditState::new(vec![
                "short".to_string(),
                long_input.to_string(),
            ]);
            let mut layout = TermLayout::default();
            let mut buf = Vec::new();
            redraw_tty_line_with_cols(&mut buf, prompt, &st, 56, &mut layout).unwrap();
            scr.feed(&buf);

            // 1. Type char-by-char across 1 -> 55 -> 56 (exact wrap!) -> 57 -> 132 cols
            for ch in long_input.chars() {
                st.apply_key(KeyEvent::Char(ch), &[]);
                buf.clear();
                redraw_tty_line_with_cols(&mut buf, prompt, &st, 56, &mut layout).unwrap();
                scr.feed(&buf);
                let text = scr.dump_trimmed();
                assert_eq!(
                    text.matches(prompt).count(),
                    1,
                    "prompt duplicated on start_row={start_row} after typing len={}:\n{text}",
                    st.text().len()
                );
            }
            assert_eq!(scr.joined_nonempty(), format!("{prompt}{long_input}"));
            assert!(layout.prev_total_rows >= 3);

            // 2. Move cursor Left across wrap boundaries (`col 56 -> 55` and row 2 -> 1 -> 0),
            //    insert mid-line, then backspace to shrink from 3 rows -> 2 rows -> 1 row!
            for _ in 0..80 {
                st.apply_key(KeyEvent::Left, &[]);
                buf.clear();
                redraw_tty_line_with_cols(&mut buf, prompt, &st, 56, &mut layout).unwrap();
                scr.feed(&buf);
            }
            st.apply_key(KeyEvent::Char('X'), &[]);
            buf.clear();
            redraw_tty_line_with_cols(&mut buf, prompt, &st, 56, &mut layout).unwrap();
            scr.feed(&buf);
            assert_eq!(scr.dump_trimmed().matches(prompt).count(), 1);
            assert!(scr.joined_nonempty().contains('X'));

            // Delete back down to 1 row via Ctrl-K then Ctrl-W
            st.apply_key(KeyEvent::CtrlK, &[]);
            buf.clear();
            redraw_tty_line_with_cols(&mut buf, prompt, &st, 56, &mut layout).unwrap();
            scr.feed(&buf);
            assert_eq!(layout.prev_total_rows, 1);
            assert_eq!(scr.dump_trimmed().matches(prompt).count(), 1);

            // 3. Up/Down history switch between 3-row 130-col entry and 1-row 5-char entry
            st.apply_key(KeyEvent::Up, &[]);
            buf.clear();
            redraw_tty_line_with_cols(&mut buf, prompt, &st, 56, &mut layout).unwrap();
            scr.feed(&buf);
            assert_eq!(layout.prev_total_rows, 3);
            assert_eq!(scr.joined_nonempty(), format!("{prompt}{long_input}"));

            st.apply_key(KeyEvent::Up, &[]);
            buf.clear();
            redraw_tty_line_with_cols(&mut buf, prompt, &st, 56, &mut layout).unwrap();
            scr.feed(&buf);
            assert_eq!(layout.prev_total_rows, 1);
            assert_eq!(scr.joined_nonempty(), format!("{prompt}short"));
            assert_eq!(scr.dump_trimmed().matches(prompt).count(), 1);

            // 4. Submit while cursor is on row 0 of a 3-row buffer must NOT clobber rows 1..2!
            st.apply_key(KeyEvent::Down, &[]);
            st.apply_key(KeyEvent::Home, &[]);
            buf.clear();
            redraw_tty_line_with_cols(&mut buf, prompt, &st, 56, &mut layout).unwrap();
            scr.feed(&buf);
            assert_eq!(layout.prev_cursor_row, 0);
            assert_eq!(layout.prev_total_rows, 3);
            buf.clear();
            finish_tty_line(&mut buf, &layout, "\r\n").unwrap();
            scr.feed(&buf);
            scr.feed(b"AFTER_SUBMIT");
            let final_dump = scr.dump_trimmed();
            assert_eq!(final_dump.matches(prompt).count(), 1);
            assert!(final_dump.contains("AFTER_SUBMIT"));
            assert!(final_dump.contains("cleanly!"));
        }
    }

    #[test]
    fn display_width_handles_cjk_emoji_and_wide_char_wrap_at_right_margin() {
        assert_eq!(char_display_width('a'), 1);
        assert_eq!(char_display_width('µ'), 1);
        assert_eq!(char_display_width('\x07'), 0);
        assert_eq!(char_display_width('中'), 2);
        assert_eq!(char_display_width('🔥'), 2);
        assert_eq!(str_display_width("a中🔥"), 5);

        // 5-col terminal: "abcd" fills cols 0..3 (col=4 = cols-1), so width-2 '中' wraps to row 1!
        let pos = layout_wrapped_text("abcd中", 5, 5);
        assert_eq!(pos.end_row, 1);
        assert_eq!(pos.end_col, 2);
        assert!(!pos.ended_at_right_margin);

        // Exact 56-col boundary sets ended_at_right_margin = true and advances to (1, 0)
        let exact56 = "a".repeat(56);
        let p56 = layout_wrapped_text(&exact56, 56, 56);
        assert!(p56.ended_at_right_margin);
        assert_eq!(p56.end_row, 1);
        assert_eq!(p56.end_col, 0);
        assert_eq!(p56.target_row, 1);
        assert_eq!(p56.target_col, 0);
    }
}
