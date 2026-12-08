//! Resident Multi-Step Interactive Tool Stream Filter & Executor (`V37`).
//!
//! Keeps `workspace_mux.rs` and `cpu_mux.rs` modular by centralizing:
//! - [`ToolCallStreamFilter`]: streams prose tokens live while holding back only partial
//!   `<tool_call` prefixes and suppressing `<tool_call>...</tool_call>` XML completely.
//! - [`execute_resident_tool_call`]: executes the minimal native workspace capability floor
//!   (`read_file`, `list_files`, `grep_files`, `edit_file`, `run_cargo_test`) plus the shared
//!   `W^X` `WASIp2` tool store primitives (`list_wasm_tools`, `invoke_wasm_tool`, `forge_wasm_tool`)
//!   with defense-in-depth taint and `O_NOFOLLOW` enforcement.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use askel_engine::unlimited_svg::{
    decode_raster_image_bytes, discover_unlimited_svg_dir, UnlimitedSvgEngine,
};
use serde_json::{json, Value};

use crate::agent_loop::run_workspace_cargo_test_cancellable;
use crate::hw_bus::{is_hw_bus_spec, open_linux_hw_bus};
use crate::protocol::ParsedToolCall;
use crate::sandbox_exec::{
    is_immutable_rel_path, read_workspace_file_nofollow, resolve_workspace_path_no_symlinks,
    write_workspace_file_nofollow, TURN_CANCELLED_ERR,
};
use crate::term_gfx::maybe_emit_inline_chat_ppm;
use crate::wasm_cartridge::export_cartridge_bytes;
use crate::wasm_laws::{hoogle_search_tools, ArrowSig};
use crate::wasm_orchestrator::WasmTurnOrchestrator;
use crate::wasm_tool_store::{WasmToolStore, WasmToolTestCase};
use crate::wasm_ui_server::parse_ppm_p6;
use crate::workspace_mux::WorkspaceTaint;

const MAX_RASTER_READ_BYTES: u64 = 16 * 1024 * 1024;

fn is_raster_image_path(path: &str) -> bool {
    let lower = path.trim().to_ascii_lowercase();
    lower.ends_with(".png") || lower.ends_with(".ppm") || lower.ends_with(".p6")
}

fn shared_unlimited_svg_engine() -> &'static Mutex<Option<UnlimitedSvgEngine>> {
    static CELL: OnceLock<Mutex<Option<UnlimitedSvgEngine>>> = OnceLock::new();
    CELL.get_or_init(|| {
        if crate::askel_env("UNLIMITED_SVG")
            .ok()
            .map(|v| v.trim().eq_ignore_ascii_case("none"))
            .unwrap_or(false)
        {
            return Mutex::new(None);
        }
        let eng = discover_unlimited_svg_dir().and_then(|d| UnlimitedSvgEngine::load(&d, 0).ok());
        Mutex::new(eng)
    })
}

fn read_workspace_raster_image(workspace_root: &Path, rel: &str) -> SingleToolOutcome {
    let abs = match resolve_workspace_path_no_symlinks(workspace_root, rel) {
        Ok(p) => p,
        Err(e) => return SingleToolOutcome::msg("read_file", format!("ERROR: {e}")),
    };
    let meta = match fs::metadata(&abs) {
        Ok(m) => m,
        Err(e) => return SingleToolOutcome::msg("read_file", format!("ERROR: stat {rel}: {e}")),
    };
    if meta.len() > MAX_RASTER_READ_BYTES {
        return SingleToolOutcome::msg(
            "read_file",
            format!(
                "ERROR: raster image '{rel}' exceeds {} MiB limit",
                MAX_RASTER_READ_BYTES / (1024 * 1024)
            ),
        );
    }
    let bytes = match fs::read(&abs) {
        Ok(b) => b,
        Err(e) => return SingleToolOutcome::msg("read_file", format!("ERROR: read {rel}: {e}")),
    };
    let (w, h, rgb) = match decode_raster_image_bytes(&bytes) {
        Ok(v) => v,
        Err(e) => return SingleToolOutcome::msg("read_file", format!("ERROR: decode {rel}: {e}")),
    };
    let trace_disabled = crate::askel_env("UNLIMITED_SVG")
        .ok()
        .map(|v| v.trim().eq_ignore_ascii_case("none"))
        .unwrap_or(false);
    let mut msg = format!(
        "[{rel}] ({w}x{h} raster attached to visual self-attention; Unlimited-SVG weights not active)"
    );
    if !trace_disabled {
        if let Ok(guard) = shared_unlimited_svg_engine().lock() {
            if let Some(ref eng) = *guard {
                let sz = crate::askel_env("SVG_TRACE_SIZE")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(1024);
                let max_tok = crate::askel_env("SVG_TRACE_MAX_TOKENS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(1536);
                match eng.trace_rgb(w, h, &rgb, sz, max_tok) {
                    Ok(tr) => {
                        msg = format!(
                            "[{rel}] ({w}x{h} raster -> editable SVG via 0-VRAM Unlimited-SVG: {} tok, {:.1} tok/s; original pixels also attached to visual self-attention)\n{}",
                            tr.generated_tokens, tr.decode_tok_s, tr.svg
                        );
                    }
                    Err(e) => {
                        msg = format!(
                            "[{rel}] ({w}x{h} raster attached to visual self-attention; Unlimited-SVG trace error: {e})"
                        );
                    }
                }
            }
        }
    }
    SingleToolOutcome {
        tool_name: "read_file".into(),
        output: msg,
        visual_p6: Some((w, h, rgb)),
        ..SingleToolOutcome::default()
    }
}

const IGNORED_WORKSPACE_DIRS: &[&str] = &[
    "target",
    ".git",
    "node_modules",
    "dist",
    "build",
    "out",
    "vendor",
    "__pycache__",
    "coverage",
    ".next",
    ".nuxt",
];

/// Recursively list relative file paths under `workspace_root`, skipping hidden entries,
/// `target/`, `node_modules/`, and generated build/vendor directories.
pub fn list_workspace_files(workspace_root: &Path) -> Result<Vec<String>, String> {
    let root_canon = fs::canonicalize(workspace_root)
        .map_err(|e| format!("canonicalize workspace {}: {e}", workspace_root.display()))?;
    let mut out = Vec::new();
    let mut stack = vec![root_canon.clone()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir)
            .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
            .flatten()
        {
            let path = entry.path();
            let name_s = entry.file_name().to_string_lossy().into_owned();
            if name_s.starts_with('.') || IGNORED_WORKSPACE_DIRS.contains(&name_s.as_str()) {
                continue;
            }
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                if let Ok(rel) = path.strip_prefix(&root_canon) {
                    out.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }
    out.sort();
    Ok(out)
}

fn should_skip_grep_file(rel: &str, pat: &str) -> bool {
    let file_name = rel.rsplit('/').next().unwrap_or(rel);
    if file_name.ends_with(".map") && !pat.contains(".map") {
        return true;
    }
    if file_name.ends_with(".min.js") && !pat.contains(".min.js") {
        return true;
    }
    if file_name.ends_with(".min.css") && !pat.contains(".min.css") {
        return true;
    }
    if file_name.ends_with(".bundle.js") && !pat.contains(".bundle.js") {
        return true;
    }
    if file_name.ends_with(".bundle.css") && !pat.contains(".bundle.css") {
        return true;
    }
    let in_assets_dir = rel.starts_with("assets/") || rel.contains("/assets/");
    if in_assets_dir
        && (file_name.ends_with(".js") || file_name.ends_with(".css"))
        && !pat.to_ascii_lowercase().contains("assets")
    {
        return true;
    }
    let is_lock = file_name.ends_with(".lock")
        || matches!(
            file_name,
            "Cargo.lock" | "package-lock.json" | "pnpm-lock.yaml" | "yarn.lock"
        );
    if is_lock && !pat.contains(".lock") && !pat.to_ascii_lowercase().contains("lock") {
        return true;
    }
    false
}

/// Search workspace text files for substring `pattern`, skipping generated bundles (`*.map`,
/// `*.min.js`, `*.min.css`, lockfiles unless `pattern` mentions them) and returning up to `40` hits.
pub fn grep_workspace_files(workspace_root: &Path, pattern: &str) -> Result<String, String> {
    let pat = pattern.trim();
    if pat.is_empty() {
        return Err("empty grep pattern".into());
    }
    let mut hits = Vec::new();
    for rel in list_workspace_files(workspace_root)? {
        if should_skip_grep_file(&rel, pat) {
            continue;
        }
        let fp = resolve_workspace_path(workspace_root, &rel)?;
        if fs::metadata(&fp)
            .map(|m| m.len() > 256 * 1024)
            .unwrap_or(true)
        {
            continue;
        }
        let Ok(content) = fs::read_to_string(&fp) else {
            continue;
        };
        for (idx, line) in content.lines().enumerate() {
            if line.contains(pat) {
                let snippet: String = line.trim().chars().take(160).collect();
                hits.push(format!("{rel}:{}: {snippet}", idx + 1));
                if hits.len() >= 40 {
                    hits.push("... (truncated at 40 matches)".into());
                    return Ok(hits.join("\n"));
                }
            }
        }
    }
    Ok(if hits.is_empty() {
        format!("No matches for '{pat}'.")
    } else {
        hits.join("\n")
    })
}

/// Resolve `rel` strictly inside `workspace_root`, rejecting absolute paths, `..`, and symlinks.
pub fn resolve_workspace_path(workspace_root: &Path, rel: &str) -> Result<PathBuf, String> {
    resolve_workspace_path_no_symlinks(workspace_root, rel)
}

/// Read a 1-indexed line range `[start_line..=end_line]` (`O_NOFOLLOW`), bounded on exact line
/// boundaries by both `MAX_LINES = 200` and `MAX_BYTES = 12_288` so headers always report exact
/// line coverage and never get mid-range chopped by downstream tool-response formatting.
pub fn read_workspace_file_ranged(
    workspace_root: &Path,
    rel: &str,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> Result<String, String> {
    const MAX_LINES: usize = 200;
    const MAX_BYTES: usize = 12_288;
    let s = read_workspace_file_nofollow(workspace_root, rel)?;
    let lines: Vec<&str> = s.lines().collect();
    let total = lines.len();
    if total == 0 {
        return Ok(format!("[{rel}: lines 0..0 of 0 (empty file)]"));
    }
    let start = start_line.unwrap_or(1).max(1);
    if start > total {
        return Ok(format!(
            "[{rel}: requested start_line={start} exceeds total {total} lines]"
        ));
    }
    let req_end = end_line
        .unwrap_or(start + MAX_LINES - 1)
        .max(start)
        .min(start + MAX_LINES - 1)
        .min(total);

    let mut body = String::new();
    let mut actual_end = start - 1;
    let mut byte_truncated = false;
    for (offset, line) in lines[(start - 1)..req_end].iter().enumerate() {
        let extra = if offset == 0 { line.len() } else { 1 + line.len() };
        if offset > 0 && body.len() + extra > MAX_BYTES {
            byte_truncated = true;
            break;
        }
        if offset > 0 {
            body.push('\n');
        }
        body.push_str(line);
        actual_end = start + offset;
    }

    if byte_truncated {
        Ok(format!(
            "[{rel}: lines {start}..{actual_end} of {total}]\n{body}\n[truncated at 12 KiB; pass start_line={} end_line={} to read more]",
            actual_end + 1,
            (actual_end + MAX_LINES).min(total)
        ))
    } else if actual_end < total {
        Ok(format!(
            "[{rel}: lines {start}..{actual_end} of {total}]\n{body}\n[truncated; pass start_line={} end_line={} to read more]",
            actual_end + 1,
            (actual_end + MAX_LINES).min(total)
        ))
    } else {
        Ok(format!("[{rel}: lines {start}..{actual_end} of {total}]\n{body}"))
    }
}

/// Inject a synthesis notice into a formatted `<tool_response>` ChatML turn when the final tool
/// step budget has been reached, instructing the model to reply in plain text without `<tool_call>`.
pub fn inject_step_limit_note(chatml_turn: &str) -> String {
    const NOTE: &str = "\n[Note: tool step limit reached. Synthesize a concise plain-text answer now from the gathered context; do not emit <tool_call>.]\n";
    if let Some(pos) = chatml_turn.rfind("<|im_end|>") {
        let mut out = String::with_capacity(chatml_turn.len() + NOTE.len());
        out.push_str(&chatml_turn[..pos]);
        out.push_str(NOTE);
        out.push_str(&chatml_turn[pos..]);
        out
    } else {
        format!("{chatml_turn}{NOTE}")
    }
}

const OPEN_TAG: &str = "<tool_call>";
const CLOSE_TAG: &str = "</tool_call>";

/// Streaming filter that passes normal prose (including Rust generics like `Vec<u8>`) through
/// immediately while holding back only partial `<tool_call` prefixes and suppressing every
/// `<tool_call>...</tool_call>` block so zero raw XML leaks to user output.
#[derive(Debug, Default)]
pub struct ToolCallStreamFilter {
    in_tool_call: bool,
    suppress_post_close_ws: bool,
    buf: String,
}

impl ToolCallStreamFilter {
    pub fn new() -> Self {
        Self::default()
    }

    fn trailing_open_prefix_len(s: &str) -> usize {
        let max_k = (OPEN_TAG.len() - 1).min(s.len());
        let bytes = s.as_bytes();
        let tag_bytes = OPEN_TAG.as_bytes();
        for k in (1..=max_k).rev() {
            if &bytes[bytes.len() - k..] == &tag_bytes[..k] {
                return k;
            }
        }
        0
    }

    pub fn push<F: FnMut(&str)>(&mut self, piece: &str, emit: &mut F) {
        if piece.is_empty() {
            return;
        }
        self.buf.push_str(piece);
        loop {
            if !self.in_tool_call {
                if self.suppress_post_close_ws {
                    let trimmed_len = self.buf.len() - self.buf.trim_start_matches(['\n', '\r', ' ', '\t']).len();
                    if trimmed_len > 0 {
                        self.buf.drain(..trimmed_len);
                    }
                    if self.buf.is_empty() {
                        break;
                    }
                    self.suppress_post_close_ws = false;
                }
                if let Some(idx) = self.buf.find(OPEN_TAG) {
                    if idx > 0 {
                        emit(&self.buf[..idx]);
                    }
                    self.buf.drain(..idx + OPEN_TAG.len());
                    self.in_tool_call = true;
                    continue;
                }
                let hold = Self::trailing_open_prefix_len(&self.buf);
                let flush_len = self.buf.len() - hold;
                if flush_len > 0 {
                    emit(&self.buf[..flush_len]);
                    self.buf.drain(..flush_len);
                }
                break;
            } else if let Some(idx) = self.buf.find(CLOSE_TAG) {
                self.buf.drain(..idx + CLOSE_TAG.len());
                self.in_tool_call = false;
                self.suppress_post_close_ws = true;
                continue;
            } else {
                // Keep only enough tail bytes to catch a split `</tool_call>` closing tag.
                let keep = CLOSE_TAG.len() - 1;
                if self.buf.len() > keep {
                    let mut cut = self.buf.len() - keep;
                    while cut < self.buf.len() && !self.buf.is_char_boundary(cut) {
                        cut += 1;
                    }
                    if cut > 0 && cut <= self.buf.len() {
                        self.buf.drain(..cut);
                    }
                }
                break;
            }
        }
    }

    pub fn finish<F: FnMut(&str)>(&mut self, emit: &mut F) {
        if !self.in_tool_call && !self.buf.is_empty() {
            // Do not flush a dangling partial `<tool_call` prefix right at stream end.
            if !OPEN_TAG.starts_with(self.buf.as_str()) || self.buf == "<" {
                emit(&self.buf);
            }
        }
        self.buf.clear();
        self.in_tool_call = false;
        self.suppress_post_close_ws = false;
    }
}

/// Metrics returned by a resident multi-step interactive `ask_streaming_with_tools` turn.
#[derive(Debug, Clone)]
pub struct ToolAskMetrics {
    pub workspace: String,
    pub answer: String,
    pub out_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub tool_steps: usize,
    pub tool_calls_executed: Vec<String>,
    pub edited_files: Vec<String>,
    pub wasm_tool_exec_us: Vec<(String, f64)>,
    pub orchestrator_latencies_us: Vec<f64>,
    pub visual_frames_fed: usize,
    pub visual_tokens_fed: usize,
    pub forged_tools: Vec<String>,
    pub folded_forge_episodes: usize,
    pub evicted_forge_tokens: usize,
    pub cow_branch_ops: Vec<String>,
    pub policy_denied: Option<String>,
    pub cancelled: bool,
}

/// Outcome of executing a single validated native or `WASIp2` tool call.
#[derive(Debug, Clone, Default)]
pub struct SingleToolOutcome {
    pub tool_name: String,
    pub output: String,
    pub edited_file: Option<String>,
    pub pre_edit_bytes: Option<(String, Vec<u8>)>,
    pub wasm_exec_us: Option<(String, f64)>,
    pub forged_tool: Option<String>,
    pub visual_p6: Option<(u32, u32, Vec<u8>)>,
    pub cancelled: bool,
}

impl SingleToolOutcome {
    fn msg(tool_name: impl Into<String>, output: impl Into<String>) -> Self {
        Self {
            tool_name: tool_name.into(),
            output: output.into(),
            ..Self::default()
        }
    }
}

/// Validate `run_cargo_test` `package` (`^[A-Za-z0-9_-]{1,64}$`, no leading `-`).
pub fn validate_cargo_package(pkg: &str) -> Result<&str, String> {
    let t = pkg.trim();
    let bytes = t.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 || bytes[0] == b'-' {
        return Err(format!(
            "FlagInjectionDenied: invalid cargo package '{t}' (must match ^[A-Za-z0-9][A-Za-z0-9_-]{{0,63}}$)"
        ));
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
    {
        return Err(format!(
            "FlagInjectionDenied: invalid cargo package '{t}' (allowed: [A-Za-z0-9_-])"
        ));
    }
    Ok(t)
}

/// Validate `run_cargo_test` `filter` (`^[A-Za-z0-9_::-]{1,128}$`, no leading `-`).
pub fn validate_cargo_filter(filter: &str) -> Result<&str, String> {
    let t = filter.trim();
    let bytes = t.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 || bytes[0] == b'-' {
        return Err(format!(
            "FlagInjectionDenied: invalid cargo test filter '{t}' (must match ^[A-Za-z0-9_:][A-Za-z0-9_:-]{{0,127}}$)"
        ));
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b':' || *b == b'-')
    {
        return Err(format!(
            "FlagInjectionDenied: invalid cargo test filter '{t}' (allowed: [A-Za-z0-9_:-])"
        ));
    }
    Ok(t)
}

/// Build validated `cargo test --offline` scoping args (`-p <pkg>` and/or `<filter>`) plus
/// recommended wall-clock timeout (`90 s` scoped, `120 s` workspace-wide).
pub fn build_scoped_cargo_test_args(
    package: Option<&str>,
    filter: Option<&str>,
) -> Result<(Vec<String>, u64), String> {
    let mut args = Vec::new();
    let mut scoped = false;
    if let Some(pkg) = package.map(str::trim).filter(|s| !s.is_empty()) {
        let valid = validate_cargo_package(pkg)?;
        args.push("-p".to_string());
        args.push(valid.to_string());
        scoped = true;
    }
    if let Some(flt) = filter.map(str::trim).filter(|s| !s.is_empty()) {
        let valid = validate_cargo_filter(flt)?;
        args.push(valid.to_string());
        scoped = true;
    }
    let timeout_secs = if scoped { 90 } else { 120 };
    Ok((args, timeout_secs))
}

// ---------------------------------------------------------------------------
// Non-Destructive POSIX `SIGINT` (`Ctrl-C`) Turn Cancellation Guard (`V38`)
// ---------------------------------------------------------------------------

static SIGINT_TURN_CANCELLED: AtomicBool = AtomicBool::new(false);

#[cfg(target_os = "linux")]
const LINUX_SIGINT: i32 = 2;

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct LinuxSigAction {
    sa_handler: usize,
    sa_mask: [u64; 16],
    sa_flags: i32,
    _pad: i32,
    sa_restorer: usize,
}

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
const _: () = assert!(std::mem::size_of::<LinuxSigAction>() == 152);

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn sigaction(
        signum: i32,
        act: *const LinuxSigAction,
        oldact: *mut LinuxSigAction,
    ) -> i32;
}

#[cfg(target_os = "linux")]
extern "C" fn handle_sigint_turn_cancel(_sig: i32) {
    // Strictly async-signal-safe atomic flag store.
    SIGINT_TURN_CANCELLED.store(true, Ordering::SeqCst);
}

/// RAII guard installing a non-restarting (`sa_flags = 0`) POSIX `SIGINT` handler for the duration
/// of one interactive generation/tool turn, restoring the previous handler on `Drop`.
pub struct SigintTurnGuard {
    #[cfg(target_os = "linux")]
    prev_action: LinuxSigAction,
    #[cfg(target_os = "linux")]
    installed: bool,
}

impl SigintTurnGuard {
    pub fn install() -> Self {
        SIGINT_TURN_CANCELLED.store(false, Ordering::SeqCst);
        #[cfg(target_os = "linux")]
        {
            let new_act = LinuxSigAction {
                sa_handler: handle_sigint_turn_cancel as *const () as usize,
                sa_mask: [0u64; 16],
                sa_flags: 0,
                _pad: 0,
                sa_restorer: 0,
            };
            let mut prev = LinuxSigAction {
                sa_handler: 0,
                sa_mask: [0u64; 16],
                sa_flags: 0,
                _pad: 0,
                sa_restorer: 0,
            };
            // SAFETY: `new_act` and `prev` match glibc `struct sigaction` layout (152 B on x86_64)
            // and `handle_sigint_turn_cancel` only performs an async-signal-safe atomic store.
            let rc = unsafe { sigaction(LINUX_SIGINT, &new_act, &mut prev) };
            Self {
                prev_action: prev,
                installed: rc == 0,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self {}
        }
    }

    pub fn flag(&self) -> &'static AtomicBool {
        &SIGINT_TURN_CANCELLED
    }

    pub fn was_cancelled(&self) -> bool {
        SIGINT_TURN_CANCELLED.load(Ordering::SeqCst)
    }
}

impl Drop for SigintTurnGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.installed {
            // SAFETY: restores the exact `sigaction` structure saved by `install()`.
            unsafe {
                let _ = sigaction(LINUX_SIGINT, &self.prev_action, std::ptr::null_mut());
            }
        }
        SIGINT_TURN_CANCELLED.store(false, Ordering::SeqCst);
    }
}

/// Build the interactive resident system prompt from `agent-orchestrator.wasm` (`init_interactive`),
/// including any registered shared `WASIp2` tools from `tool_store`.
pub fn build_interactive_system_prompt(
    orchestrator: Option<&WasmTurnOrchestrator>,
    tool_store: Option<&WasmToolStore>,
) -> String {
    let tools = tool_store
        .map(WasmToolStore::list_name_descriptions)
        .unwrap_or_default();
    let refs: Vec<(&str, &str)> = tools
        .iter()
        .map(|(n, d)| (n.as_str(), d.as_str()))
        .collect();
    let mut base = if let Some(orch) = orchestrator {
        orch.init_interactive(&refs).ok().map(|(p, _)| p)
    } else {
        None
    }
    .or_else(|| {
        WasmTurnOrchestrator::load_default()
            .ok()
            .and_then(|orch| orch.init_interactive(&refs).ok().map(|(p, _)| p))
    })
    .unwrap_or_else(|| crate::cli_ux::INTERACTIVE_CHAT_SYSTEM_PROMPT.to_string());

    let mut extra = String::new();
    let tty_on = crate::hw_tty::is_tty_seat_granted();
    let gui_on = crate::hw_tty::is_gui_seat_granted();
    if tty_on || gui_on {
        extra.push_str("\n[Human-Seat Capabilities Granted]\n");
        if tty_on {
            extra.push_str("- `hw:tty`: interactive Linux PTY terminal seat (`invoke_wasm_tool` with `path: \"hw:tty\"`). A `WASIp2` tool using `hw_xfer` can send shell commands/keystrokes (e.g. `adb devices\\n`) or `{\"op\":\"screen\"}` / `{\"op\":\"screenshot\"}` (returns a `P6` frame for visual attention).\n");
        }
        if gui_on {
            extra.push_str("- `hw:gui`: Linux desktop GUI seat (`invoke_wasm_tool` with `path: \"hw:gui\"`). A `WASIp2` tool using `hw_xfer` can send `{\"op\":\"screenshot\"}` (`P6` screen capture), `{\"op\":\"tree\"}` (AT-SPI controls + windows), `{\"op\":\"click\",\"x\":X,\"y\":Y}`, `{\"op\":\"key\",\"key\":\"Return\"}`, or `{\"op\":\"type\",\"text\":\"...\"}`.\n");
        }
    }
    if Path::new("/dev/hailo0").exists() {
        extra.push_str(
            "\n[Hailo PCIe NPU & CSI Camera Capability]\n\
- Hardware bus path `hw:hailo:resnet_v1_50_h10.hef` connects to the live 40-TOPS Hailo-10H NPU and autofocus PiSP CSI camera facing the external display/scene.\n\
- To create the `hailo_recognize` WASIp2 camera recognizer (when not yet listed in Registered shared WASIp2 tools), call `forge_wasm_tool` as a single standalone step with:\n\
  * `name`: `hailo_recognize`\n\
  * `description`: `[utf8 -> json] Hailo-10H CSI camera recognizer`\n\
  * `test_input`: `ping`\n\
  * `expected_output_substr`: `0`\n\
  * `rust_source`:\n\
fn: in=utf8 out=utf8\n\
set_u8(0, 7);\n\
let n = hw_xfer(0, 1, 4096);\n\
if n > 0 { out_rx(0, n); } else { out_int(0); }\n\
- Once `hailo_recognize` is registered, call `invoke_wasm_tool` with `name` = `hailo_recognize` and `path` = `hw:hailo:resnet_v1_50_h10.hef` to capture a live CSI camera frame, classify what is shown in front of the Pi on `/dev/hailo0`, update the Pi Touch Display HUD, and read the returned `{label, confidence_pct, npu_ms, temp_c, top3}` JSON (do not call `run_cargo_test`; answer directly from the JSON result).\n",
        );
    }
    if !extra.is_empty() {
        if let Some(stripped) = base.strip_suffix("<|im_end|>\n") {
            let mut s = stripped.to_string();
            s.push_str(&extra);
            s.push_str("<|im_end|>\n");
            base = s;
        } else if let Some(stripped) = base.strip_suffix("<|im_end|>") {
            let mut s = stripped.to_string();
            s.push_str(&extra);
            s.push_str("<|im_end|>");
            base = s;
        } else {
            base.push_str(&extra);
        }
    }
    base
}

/// Format a concise 1-line trace describing a batch of executed tool calls.
pub fn format_tool_trace(calls: &[ParsedToolCall]) -> String {
    let mut parts = Vec::with_capacity(calls.len());
    for c in calls {
        let arg = match c.name.as_str() {
            "read_file" => {
                let p = c.input.get("path").and_then(Value::as_str).unwrap_or("");
                let s = parse_opt_usize(c.input.get("start_line"));
                let e = parse_opt_usize(c.input.get("end_line"));
                match (s, e) {
                    (Some(sv), Some(ev)) => format!("{p}:{sv}..{ev}"),
                    (Some(sv), None) => format!("{p}:{sv}.."),
                    (None, Some(ev)) => format!("{p}:1..{ev}"),
                    (None, None) => p.to_string(),
                }
            }
            "edit_file" => c
                .input
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            "grep_files" => c
                .input
                .get("pattern")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            "list_wasm_tools" => {
                let tn = c
                    .input
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let s = parse_opt_usize(c.input.get("start_line"));
                let e = parse_opt_usize(c.input.get("end_line"));
                match (tn, s, e) {
                    (Some(n), Some(sv), Some(ev)) => format!("{n}:{sv}..{ev}"),
                    (Some(n), Some(sv), None) => format!("{n}:{sv}.."),
                    (Some(n), None, Some(ev)) => format!("{n}:1..{ev}"),
                    (Some(n), None, None) => n.to_string(),
                    (None, _, _) => String::new(),
                }
            }
            "invoke_wasm_tool" => {
                let tn = c.input.get("name").and_then(Value::as_str).unwrap_or("");
                if let Some(p) = c.input.get("path").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                    format!("{tn}, path={p}")
                } else if let Some(h) = c.input.get("hw").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                    format!("{tn}, hw={h}")
                } else {
                    tn.to_string()
                }
            }
            "forge_wasm_tool" => c
                .input
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            "export_cartridge" => {
                let tn = c.input.get("name").and_then(Value::as_str).unwrap_or("");
                let op = c
                    .input
                    .get("output_path")
                    .or_else(|| c.input.get("path"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                format!("{tn} -> {op}")
            }
            "cow_branch" => {
                let op = c
                    .input
                    .get("op")
                    .or_else(|| c.input.get("action"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let name = c
                    .input
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                match name {
                    Some(n) => format!("op={op}, name={n}"),
                    None => format!("op={op}"),
                }
            }
            "run_cargo_test" => {
                let pkg = c
                    .input
                    .get("package")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let flt = c
                    .input
                    .get("filter")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                match (pkg, flt) {
                    (Some(p), Some(f)) => format!("package={p}, filter={f}"),
                    (Some(p), None) => format!("package={p}"),
                    (None, Some(f)) => format!("filter={f}"),
                    (None, None) => String::new(),
                }
            }
            _ => {
                let p = c
                    .input
                    .get("path")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let flt = c
                    .input
                    .get("filter")
                    .or_else(|| c.input.get("input"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                match (p, flt) {
                    (Some(pv), Some(fv)) => format!("{pv}, filter={fv}"),
                    (Some(pv), None) => pv.to_string(),
                    (None, Some(fv)) => format!("input={fv}"),
                    (None, None) => String::new(),
                }
            }
        };
        if arg.is_empty() {
            parts.push(format!("{}()", c.name));
        } else {
            parts.push(format!("{}({arg})", c.name));
        }
    }
    parts.join(", ")
}

fn parse_opt_usize(v: Option<&Value>) -> Option<usize> {
    let val = v?;
    val.as_u64()
        .map(|n| n as usize)
        .or_else(|| val.as_str().and_then(|s| s.trim().parse::<usize>().ok()))
}

fn is_readonly_or_pure_wasm(name: &str) -> bool {
    matches!(
        name,
        "read_file"
            | "list_files"
            | "grep_files"
            | "list_wasm_tools"
            | "invoke_wasm_tool"
            | "run_wasm_check"
    )
}

/// Execute one orchestrator-approved tool call against `workspace_root` and the shared
/// `WasmToolStore`, with defense-in-depth taint, immutability, and `O_NOFOLLOW` checks.
pub fn execute_resident_tool_call(
    call: &ParsedToolCall,
    workspace_root: &Path,
    immutable_rel_paths: &[String],
    taint: WorkspaceTaint,
    tool_store: Option<&WasmToolStore>,
) -> SingleToolOutcome {
    execute_resident_tool_call_cancellable(
        call,
        workspace_root,
        immutable_rel_paths,
        taint,
        tool_store,
        None,
    )
}

fn invoke_shared_wasm_tool(
    store: &WasmToolStore,
    call_label: &str,
    tool_name: &str,
    call: &ParsedToolCall,
    workspace_root: &Path,
    taint: WorkspaceTaint,
) -> SingleToolOutcome {
    let raw_input = call
        .input
        .get("input")
        .or_else(|| call.input.get("filter"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let opt_path = call
        .input
        .get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let opt_hw = call
        .input
        .get("hw")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut hw_bus = None;
    if let Some(hw_spec) = opt_hw {
        if !is_hw_bus_spec(hw_spec) {
            return SingleToolOutcome::msg(
                call_label.to_string(),
                format!("ERROR: invalid hw bus spec '{hw_spec}'"),
            );
        }
        if taint != WorkspaceTaint::Clean {
            return SingleToolOutcome::msg(
                call_label.to_string(),
                format!(
                    "ERROR: TaintEscalationDenied: UntrustedExternal workspace cannot access hardware bus '{hw_spec}'"
                ),
            );
        }
        if let Err(e) = crate::hw_tty::check_model_hw_seat_grant(hw_spec) {
            return SingleToolOutcome::msg(call_label.to_string(), format!("ERROR: {e}"));
        }
        if hw_spec.len() > 10 && hw_spec[..10].eq_ignore_ascii_case("hw:replay:") {
            match resolve_workspace_path_no_symlinks(workspace_root, &hw_spec[10..]) {
                Ok(abs_trace) => {
                    hw_bus = Some(crate::hw_trace::ReplayHwBus::open_or_error_bus(&abs_trace));
                }
                Err(e) => {
                    return SingleToolOutcome::msg(call_label.to_string(), format!("ERROR: {e}"));
                }
            }
        } else {
            hw_bus = Some(open_linux_hw_bus(hw_spec));
        }
    }

    let stdin_bytes = if let Some(rel) = opt_path {
        if is_hw_bus_spec(rel) {
            if taint != WorkspaceTaint::Clean {
                return SingleToolOutcome::msg(
                    call_label.to_string(),
                    format!(
                        "ERROR: TaintEscalationDenied: UntrustedExternal workspace cannot access hardware bus '{rel}'"
                    ),
                );
            }
            if let Err(e) = crate::hw_tty::check_model_hw_seat_grant(rel) {
                return SingleToolOutcome::msg(call_label.to_string(), format!("ERROR: {e}"));
            }
            if rel.len() > 10 && rel[..10].eq_ignore_ascii_case("hw:replay:") {
                let trace_rel = &rel[10..];
                match resolve_workspace_path_no_symlinks(workspace_root, trace_rel) {
                    Ok(abs_trace) => {
                        hw_bus = Some(crate::hw_trace::ReplayHwBus::open_or_error_bus(&abs_trace));
                    }
                    Err(e) => {
                        return SingleToolOutcome::msg(
                            call_label.to_string(),
                            format!("ERROR: {e}"),
                        );
                    }
                }
            } else {
                hw_bus = Some(open_linux_hw_bus(rel));
            }
            json!({
                "state": {},
                "event": { "type": "init" },
                "input": raw_input,
                "path": rel,
            })
            .to_string()
            .into_bytes()
        } else {
            match read_workspace_file_nofollow(workspace_root, rel) {
                Ok(content) => json!({
                    "input": raw_input,
                    "path": rel,
                    "content": content,
                })
                .to_string()
                .into_bytes(),
                Err(e) => {
                    return SingleToolOutcome::msg(
                        call_label.to_string(),
                        format!("ERROR: failed reading path '{rel}': {e}"),
                    );
                }
            }
        }
    } else {
        raw_input.as_bytes().to_vec()
    };

    let exec_res = if hw_bus.is_some() {
        store.invoke_tool_with_options(
            tool_name,
            &[],
            &stdin_bytes,
            askel_runtime::sandbox::WasmResourceLimits {
                max_fuel: 100_000_000,
                max_memory_mib: 64,
                max_wall_ms: 5_000,
            },
            hw_bus,
        )
    } else {
        store.invoke_tool_with_hw_bus(tool_name, &stdin_bytes, None)
    };
    match exec_res {
        Ok(res) if res.ok => {
            let mut visual_p6 = None;
            let formatted_out = if let Some(ppm) = parse_ppm_p6(&res.stdout_bytes) {
                visual_p6 = Some((ppm.width, ppm.height, ppm.rgb.to_vec()));
                let emitted = maybe_emit_inline_chat_ppm(ppm.width, ppm.height, ppm.rgb);
                let note = if emitted {
                    "rendered inline to terminal"
                } else {
                    "valid P6 frame; view via /gfx or /ui"
                };
                format!(
                    "OK: {}x{} RGB P6 frame ({note}, state={})\n[wasm:{tool_name} sha256={} exec={:.1}us fuel={}]",
                    ppm.width,
                    ppm.height,
                    ppm.state_json.as_deref().unwrap_or("{}"),
                    &res.sha256[..res.sha256.len().min(12)],
                    res.exec_us,
                    res.fuel_used
                )
            } else {
                format!(
                    "{}\n[wasm:{tool_name} sha256={} exec={:.1}us fuel={}]",
                    res.stdout.trim_end(),
                    &res.sha256[..res.sha256.len().min(12)],
                    res.exec_us,
                    res.fuel_used
                )
            };
            SingleToolOutcome {
                tool_name: call_label.to_string(),
                output: formatted_out,
                wasm_exec_us: Some((tool_name.to_string(), res.exec_us)),
                visual_p6,
                ..SingleToolOutcome::default()
            }
        }
        Ok(res) => SingleToolOutcome {
            tool_name: call_label.to_string(),
            output: format!(
                "ERROR: WASIp2 tool '{tool_name}' trapped/failed: trap={:?} stderr={}",
                res.trap,
                res.stderr.trim()
            ),
            wasm_exec_us: Some((tool_name.to_string(), res.exec_us)),
            ..SingleToolOutcome::default()
        },
        Err(e) => SingleToolOutcome::msg(call_label.to_string(), format!("ERROR: {e}")),
    }
}

/// Execute one orchestrator-approved tool call with optional cooperative `cancel_flag`.
pub fn execute_resident_tool_call_cancellable(
    call: &ParsedToolCall,
    workspace_root: &Path,
    immutable_rel_paths: &[String],
    taint: WorkspaceTaint,
    tool_store: Option<&WasmToolStore>,
    cancel_flag: Option<&AtomicBool>,
) -> SingleToolOutcome {
    if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
        return SingleToolOutcome {
            tool_name: call.name.clone(),
            output: "ERROR: TurnCancelled".into(),
            cancelled: true,
            ..SingleToolOutcome::default()
        };
    }
    let is_shared_wasm_tool = tool_store.is_some_and(|s| s.has_tool(&call.name));
    if taint == WorkspaceTaint::UntrustedExternal
        && !is_readonly_or_pure_wasm(&call.name)
        && !is_shared_wasm_tool
    {
        return SingleToolOutcome::msg(
            call.name.clone(),
            format!(
                "ERROR: TaintEscalationDenied: UntrustedExternal workspace cannot execute '{}'",
                call.name
            ),
        );
    }

    match call.name.as_str() {
        "read_file" => {
            let path = call
                .input
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if is_hw_bus_spec(path) {
                if taint != WorkspaceTaint::Clean {
                    return SingleToolOutcome::msg(
                        call.name.clone(),
                        format!(
                            "ERROR: TaintEscalationDenied: UntrustedExternal workspace cannot access hardware bus '{path}'"
                        ),
                    );
                }
                if let Err(e) = crate::hw_tty::check_model_hw_seat_grant(path) {
                    return SingleToolOutcome::msg(call.name.clone(), format!("ERROR: {e}"));
                }
                let bus_h = if path.len() > 10 && path[..10].eq_ignore_ascii_case("hw:replay:") {
                    match resolve_workspace_path_no_symlinks(workspace_root, &path[10..]) {
                        Ok(abs_trace) => crate::hw_trace::ReplayHwBus::open_or_error_bus(&abs_trace),
                        Err(e) => return SingleToolOutcome::msg(call.name.clone(), format!("ERROR: {e}")),
                    }
                } else {
                    open_linux_hw_bus(path)
                };
                let info_str = bus_h
                    .info()
                    .unwrap_or_else(|e| format!("{{\"error\":{e:?}}}"));
                return SingleToolOutcome::msg(call.name.clone(), format!("[{path}]\n{info_str}"));
            }
            if is_raster_image_path(path) {
                return read_workspace_raster_image(workspace_root, path);
            }
            let start = parse_opt_usize(call.input.get("start_line"));
            let end = parse_opt_usize(call.input.get("end_line"));
            let output = match read_workspace_file_ranged(workspace_root, path, start, end) {
                Ok(s) => s,
                Err(e) => format!("ERROR: {e}"),
            };
            SingleToolOutcome::msg(call.name.clone(), output)
        }
        "list_files" => {
            let output = match list_workspace_files(workspace_root) {
                Ok(files) if files.is_empty() => "(workspace has 0 visible files)".to_string(),
                Ok(files) => {
                    if files.len() > 200 {
                        let mut s = files[..200].join("\n");
                        s.push_str(&format!("\n... ({} total files)", files.len()));
                        s
                    } else {
                        files.join("\n")
                    }
                }
                Err(e) => format!("ERROR: {e}"),
            };
            SingleToolOutcome::msg(call.name.clone(), output)
        }
        "grep_files" => {
            let pat = call
                .input
                .get("pattern")
                .and_then(Value::as_str)
                .unwrap_or("");
            let output = match grep_workspace_files(workspace_root, pat) {
                Ok(s) => s,
                Err(e) => format!("ERROR: {e}"),
            };
            SingleToolOutcome::msg(call.name.clone(), output)
        }
        "edit_file" => {
            let path = call
                .input
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let old_text = call
                .input
                .get("old_text")
                .and_then(Value::as_str)
                .unwrap_or("");
            let new_text = call
                .input
                .get("new_text")
                .and_then(Value::as_str)
                .unwrap_or("");
            if is_hw_bus_spec(path) || is_immutable_rel_path(path, immutable_rel_paths) {
                return SingleToolOutcome::msg(
                    call.name.clone(),
                    format!("ERROR: ImmutablePathDenied: '{path}' cannot be modified"),
                );
            }
            let (output, edited, pre_edit) = match read_workspace_file_nofollow(workspace_root, path) {
                Err(e) => (format!("ERROR: {e}"), None, None),
                Ok(content) => {
                    if old_text.is_empty() {
                        ("ERROR: edit_file requires non-empty old_text".to_string(), None, None)
                    } else {
                        let count = content.matches(old_text).count();
                        if count == 0 {
                            (
                                format!(
                                    "ERROR: old_text not found in '{path}'; re-read the exact lines with read_file"
                                ),
                                None,
                                None,
                            )
                        } else if count > 1 {
                            (
                                format!(
                                    "ERROR: old_text matched {count} times in '{path}'; provide more surrounding context"
                                ),
                                None,
                                None,
                            )
                        } else {
                            let orig_bytes = content.as_bytes().to_vec();
                            let updated = content.replacen(old_text, new_text, 1);
                            match write_workspace_file_nofollow(
                                workspace_root,
                                path,
                                updated.as_bytes(),
                                immutable_rel_paths,
                            ) {
                                Ok(()) => (
                                    format!(
                                        "OK: updated '{path}' ({} -> {} bytes)",
                                        content.len(),
                                        updated.len()
                                    ),
                                    Some(path.to_string()),
                                    Some((path.to_string(), orig_bytes)),
                                ),
                                Err(e) => (format!("ERROR: {e}"), None, None),
                            }
                        }
                    }
                }
            };
            SingleToolOutcome {
                tool_name: call.name.clone(),
                output,
                edited_file: edited,
                pre_edit_bytes: pre_edit,
                ..SingleToolOutcome::default()
            }
        }
        "run_cargo_test" => {
            let pkg = call.input.get("package").and_then(Value::as_str);
            let flt = call.input.get("filter").and_then(Value::as_str);
            match build_scoped_cargo_test_args(pkg, flt) {
                Err(e) => SingleToolOutcome::msg(call.name.clone(), format!("ERROR: {e}")),
                Ok((scoped_args, timeout_secs)) => {
                    let arg_refs: Vec<&str> = scoped_args.iter().map(String::as_str).collect();
                    match run_workspace_cargo_test_cancellable(
                        workspace_root,
                        immutable_rel_paths,
                        &arg_refs,
                        timeout_secs,
                        cancel_flag,
                    ) {
                        Ok(res) => SingleToolOutcome::msg(call.name.clone(), res.summary),
                        Err(e) if e == TURN_CANCELLED_ERR => SingleToolOutcome {
                            tool_name: call.name.clone(),
                            output: "ERROR: TurnCancelled".into(),
                            cancelled: true,
                            ..SingleToolOutcome::default()
                        },
                        Err(e) => SingleToolOutcome::msg(call.name.clone(), format!("ERROR: {e}")),
                    }
                }
            }
        }
        "list_wasm_tools" => {
            let inspect_name = call
                .input
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let sig_query = call
                .input
                .get("sig")
                .or_else(|| call.input.get("type_query"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let start = parse_opt_usize(call.input.get("start_line"));
            let end = parse_opt_usize(call.input.get("end_line"));
            let output = match tool_store {
                None => "Shared WASIp2 tool store is not initialized.".to_string(),
                Some(store) => {
                    if let Some(target_name) = inspect_name {
                        match store.format_tool_inspection(target_name, start, end) {
                            Ok(report) => report,
                            Err(e) => format!("ERROR: {e}"),
                        }
                    } else if let Some(sq) = sig_query {
                        match hoogle_search_tools(store, sq) {
                            Ok(hits) if hits.is_empty() => {
                                format!("0 WASIp2 tools matching signature '{sq}'.")
                            }
                            Ok(hits) => hits
                                .into_iter()
                                .map(|(t, sig)| {
                                    let short = &t.sha256[..t.sha256.len().min(12)];
                                    format!("- {} :: {} (v{}, {short}): {}", t.name, sig, t.version, t.description)
                                })
                                .collect::<Vec<_>>()
                                .join("\n"),
                            Err(e) => format!("ERROR: {e}"),
                        }
                    } else {
                        match store.list_tools() {
                            Ok(tools) if tools.is_empty() => {
                                "No shared WASIp2 tools registered yet. Use forge_wasm_tool to create one."
                                    .to_string()
                            }
                            Ok(tools) => tools
                                .into_iter()
                                .map(|t| {
                                    let short = &t.sha256[..t.sha256.len().min(12)];
                                    let sig = ArrowSig::infer_for_entry(&t, None);
                                    let src_tag = if t.source_sha256.is_some() {
                                        "src=yes"
                                    } else {
                                        "src=no"
                                    };
                                    format!(
                                        "- {} :: {} (v{}, {short}, {} B, {} test(s), fuel={}, {src_tag}): {}",
                                        t.name,
                                        sig,
                                        t.version,
                                        t.byte_len,
                                        t.test_cases.len(),
                                        t.max_selftest_fuel,
                                        t.description
                                    )
                                })
                                .collect::<Vec<_>>()
                                .join("\n"),
                            Err(e) => format!("ERROR: {e}"),
                        }
                    }
                }
            };
            SingleToolOutcome::msg(call.name.clone(), output)
        }
        "invoke_wasm_tool" => {
            let Some(store) = tool_store else {
                return SingleToolOutcome::msg(
                    call.name.clone(),
                    "ERROR: shared WASIp2 tool store is not initialized",
                );
            };
            let tool_name = call
                .input
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            invoke_shared_wasm_tool(store, &call.name, tool_name, call, workspace_root, taint)
        }
        "forge_wasm_tool" => {
            let Some(store) = tool_store else {
                return SingleToolOutcome::msg(
                    call.name.clone(),
                    "ERROR: shared WASIp2 tool store is not initialized",
                );
            };
            let name = call
                .input
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let description = call
                .input
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let rust_source = call
                .input
                .get("rust_source")
                .and_then(Value::as_str)
                .unwrap_or("");
            let test_input = call
                .input
                .get("test_input")
                .and_then(Value::as_str)
                .unwrap_or("");
            let expected = call
                .input
                .get("expected_output_substr")
                .and_then(Value::as_str)
                .unwrap_or("");
            let extra_cases: Vec<WasmToolTestCase> = match call.input.get("test_cases") {
                Some(Value::Array(arr)) => arr
                    .iter()
                    .filter_map(|v| {
                        let inp = v.get("input")?.as_str()?;
                        let exp = v
                            .get("expected_output_substr")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        Some(WasmToolTestCase {
                            input: inp.to_string(),
                            expected_output_substr: exp.to_string(),
                        })
                    })
                    .collect(),
                Some(Value::String(s)) if !s.trim().is_empty() => {
                    serde_json::from_str::<Vec<Value>>(s)
                        .ok()
                        .unwrap_or_default()
                        .into_iter()
                        .filter_map(|v| {
                            let inp = v.get("input")?.as_str()?;
                            let exp = v
                                .get("expected_output_substr")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            Some(WasmToolTestCase {
                                input: inp.to_string(),
                                expected_output_substr: exp.to_string(),
                            })
                        })
                        .collect()
                }
                _ => Vec::new(),
            };

            let quickcheck = call
                .input
                .get("quickcheck")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());

            match store.forge_tool_with_cases_and_law(
                name,
                description,
                rust_source,
                test_input,
                expected,
                &extra_cases,
                quickcheck,
            ) {
                Ok(f) => {
                    if let Some((_, _, ref rgb)) = f.selftest_ppm {
                        if let Some(warn) =
                            crate::wasm_guest_shims::detect_near_black_shader_warning(
                                rust_source,
                                rgb,
                            )
                        {
                            if f.upgraded_from.is_some() {
                                let _ = store.rollback_tool(name);
                            } else {
                                let _ = store.remove_tool(name, false);
                            }
                            return SingleToolOutcome::msg(
                                call.name.clone(),
                                format!("ERROR: {warn}"),
                            );
                        }
                    }
                    let prev_note = match f.upgraded_from.as_deref() {
                        Some(p) => format!(", upgraded_from={}", &p[..p.len().min(12)]),
                        None => String::new(),
                    };
                    let st_trimmed = f.selftest_stdout.trim();
                    let st_preview: String = if st_trimmed.chars().count() > 240 {
                        let head: String = st_trimmed.chars().take(240).collect();
                        format!("{head}...")
                    } else {
                        st_trimmed.to_string()
                    };
                    SingleToolOutcome {
                        tool_name: call.name.clone(),
                        output: format!(
                            "OK: forged and signed shared WASIp2 tool '{}' (v{}, sha256={}, {} B, 0 net/FS imports, tests={} [prior={}], max_fuel={}, compile={:.1}ms, selftest={:.1}us{prev_note}, selftest_stdout={:?}). It is now available directly as <function={}> or via invoke_wasm_tool across all workspaces.",
                            f.entry.name,
                            f.entry.version,
                            &f.entry.sha256[..f.entry.sha256.len().min(12)],
                            f.entry.byte_len,
                            f.total_test_cases,
                            f.prior_test_cases,
                            f.max_selftest_fuel,
                            f.compile_ms,
                            f.selftest_us,
                            st_preview,
                            f.entry.name
                        ),
                        wasm_exec_us: Some((f.entry.name.clone(), f.selftest_us)),
                        forged_tool: Some(f.entry.name),
                        visual_p6: f.selftest_ppm,
                        ..SingleToolOutcome::default()
                    }
                }
                Err(e) => SingleToolOutcome::msg(call.name.clone(), format!("ERROR: {e}")),
            }
        }
        "export_cartridge" => {
            if taint != WorkspaceTaint::Clean {
                return SingleToolOutcome::msg(
                    call.name.clone(),
                    "ERROR: TaintEscalationDenied: UntrustedExternal workspace cannot export .ask cartridges"
                        .to_string(),
                );
            }
            let Some(store) = tool_store else {
                return SingleToolOutcome::msg(
                    call.name.clone(),
                    "ERROR: shared WASIp2 tool store is not initialized",
                );
            };
            let raw_names = call
                .input
                .get("name")
                .or_else(|| call.input.get("tools"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let root_tools: Vec<String> = raw_names
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            let out_rel_raw = call
                .input
                .get("output_path")
                .or_else(|| call.input.get("path"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let default_rel = root_tools
                .first()
                .map(|t| format!("{t}.ask"))
                .unwrap_or_default();
            let out_rel = if out_rel_raw.is_empty() {
                default_rel.as_str()
            } else {
                out_rel_raw
            };
            let out_lc = out_rel.to_ascii_lowercase();
            if !out_lc.ends_with(".ask") && !out_lc.ends_with(".crb") {
                return SingleToolOutcome::msg(
                    call.name.clone(),
                    format!("ERROR: InvalidCartridgePath: output_path '{out_rel}' must end with .ask"),
                );
            }
            if is_hw_bus_spec(out_rel) || is_immutable_rel_path(out_rel, immutable_rel_paths) {
                return SingleToolOutcome::msg(
                    call.name.clone(),
                    format!("ERROR: ImmutablePathDenied: '{out_rel}' cannot be modified"),
                );
            }
            let pre_edit = resolve_workspace_path_no_symlinks(workspace_root, out_rel)
                .ok()
                .and_then(|p| fs::read(p).ok())
                .map(|b| (out_rel.to_string(), b));
            match export_cartridge_bytes(store, &root_tools, &[]) {
                Err(e) => SingleToolOutcome::msg(call.name.clone(), format!("ERROR: {e}")),
                Ok((crb_bytes, receipt)) => {
                    match write_workspace_file_nofollow(
                        workspace_root,
                        out_rel,
                        &crb_bytes,
                        immutable_rel_paths,
                    ) {
                        Err(e) => SingleToolOutcome::msg(call.name.clone(), format!("ERROR: {e}")),
                        Ok(()) => {
                            let pk12 = &receipt.author_pubkey_hex
                                [..12.min(receipt.author_pubkey_hex.len())];
                            let pay12 =
                                &receipt.payload_sha256[..12.min(receipt.payload_sha256.len())];
                            SingleToolOutcome {
                                tool_name: call.name.clone(),
                                output: format!(
                                    "OK: exported signed ASKELCB1 cartridge '{out_rel}' ({} B, entry={}, tools={:?}, cas_blobs={}, author={pk12}, sha256={pay12}, 0 ambient hw grants)",
                                    receipt.total_bytes,
                                    receipt.entry_tool,
                                    receipt.tools_packed,
                                    receipt.cas_blobs_packed.len(),
                                ),
                                edited_file: Some(out_rel.to_string()),
                                pre_edit_bytes: pre_edit,
                                ..SingleToolOutcome::default()
                            }
                        }
                    }
                }
            }
        }
        "run_wasm_check" => {
            let csv = call.input.get("csv").and_then(Value::as_str).unwrap_or("");
            if let Some(store) = tool_store {
                match store.invoke_tool("statement-parse", csv.as_bytes()) {
                    Ok(res) if res.ok => {
                        return SingleToolOutcome {
                            tool_name: call.name.clone(),
                            output: res.stdout,
                            wasm_exec_us: Some(("statement-parse".into(), res.exec_us)),
                            ..SingleToolOutcome::default()
                        };
                    }
                    Ok(res) => {
                        return SingleToolOutcome::msg(
                            call.name.clone(),
                            format!("ERROR: statement-parse failed: {}", res.stderr.trim()),
                        );
                    }
                    Err(e) => {
                        return SingleToolOutcome::msg(call.name.clone(), format!("ERROR: {e}"));
                    }
                }
            }
            SingleToolOutcome::msg(
                call.name.clone(),
                "ERROR: statement-parse WASIp2 tool not available",
            )
        }
        other => {
            if let Some(store) = tool_store {
                if store.has_tool(other) {
                    return invoke_shared_wasm_tool(store, other, other, call, workspace_root, taint);
                }
            }
            SingleToolOutcome::msg(
                other.to_string(),
                format!("ERROR: unknown tool '{other}'"),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_filter_chunks(chunks: &[&str]) -> String {
        let mut f = ToolCallStreamFilter::new();
        let mut out = String::new();
        for c in chunks {
            f.push(c, &mut |s| out.push_str(s));
        }
        f.finish(&mut |s| out.push_str(s));
        out
    }

    #[test]
    fn stream_filter_passes_rust_generics_and_suppresses_tool_calls() {
        // Rust generics with `<` flush cleanly across arbitrary token boundaries
        let generics = run_filter_chunks(&["Use ", "Vec<", "u8>", " and Option<", "String>."]);
        assert_eq!(generics, "Use Vec<u8> and Option<String>.");

        // Partial `<to` non-matching tag flushes immediately once diverged
        let non_match = run_filter_chunks(&["Check ", "<to", "ken>", " ok"]);
        assert_eq!(non_match, "Check <token> ok");

        // Split `<tool_call>...</tool_call>` leaks 0 bytes
        let hidden = run_filter_chunks(&[
            "<to",
            "ol_call>\n<function=read_file>\n<parameter=path>\nVISION.md\n</parameter>\n</function>\n</tool_",
            "call>\n",
        ]);
        assert_eq!(hidden, "");

        // Prose before and after tool calls is preserved, 0 XML leaks
        let mixed = run_filter_chunks(&[
            "Checking files.",
            "<tool_",
            "call><function=list_files></function></tool_call>\n",
            "<tool_call><function=read_file><parameter=path>a.rs</parameter></function></tool_call>\n",
            "Done!",
        ]);
        assert_eq!(mixed, "Checking files.Done!");
        assert!(!mixed.contains("<tool_call>"));
        assert!(!mixed.contains("<function="));

        // Unclosed `<tool_call>` at token cutoff leaks 0 bytes
        let unclosed = run_filter_chunks(&["Start ", "<tool_call><function=read_file>partial"]);
        assert_eq!(unclosed, "Start ");
    }

    #[test]
    fn stream_filter_flushes_vec_generics_before_end_of_stream() {
        let mut f = ToolCallStreamFilter::new();
        let mut emitted = Vec::new();
        f.push("Vec<", &mut |s| emitted.push(s.to_string()));
        assert_eq!(emitted.join(""), "Vec");
        f.push("u8>", &mut |s| emitted.push(s.to_string()));
        assert_eq!(emitted.join(""), "Vec<u8>");
        f.finish(&mut |s| emitted.push(s.to_string()));
        assert_eq!(emitted.join(""), "Vec<u8>");
    }

    #[test]
    fn read_file_byte_bounded_line_exact_covers_380_lines_in_two_reads() {
        let root = std::env::temp_dir().join(format!(
            "askel-v371-read-ranged-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        // 380 lines x ~64 bytes = ~24 KiB (> 12 KiB per read, <= 24 KiB total)
        let mut doc = String::new();
        for i in 1..=380 {
            doc.push_str(&format!(
                "LINE_{i:03}: fieldsmith deterministic architecture note padding text\n"
            ));
        }
        fs::write(root.join("VISION.md"), &doc).unwrap();

        let p1 = read_workspace_file_ranged(&root, "VISION.md", Some(1), Some(200)).unwrap();
        assert!(p1.contains("[truncated at 12 KiB; pass start_line="));
        let header1 = p1.lines().next().unwrap();
        assert!(header1.starts_with("[VISION.md: lines 1.."));
        assert!(header1.ends_with(" of 380]"));
        let end1: usize = header1
            .split("..")
            .nth(1)
            .unwrap()
            .split(' ')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!(end1 > 150 && end1 < 200, "unexpected end1={end1}");
        assert!(p1.contains(&format!("LINE_{end1:03}:")));
        assert!(!p1.contains(&format!("LINE_{:03}:", end1 + 1)));

        // Second read from exact continuation `end1 + 1` covers up to line 380 with 0 gaps!
        let p2 = read_workspace_file_ranged(&root, "VISION.md", Some(end1 + 1), Some(380)).unwrap();
        assert!(p2.contains(&format!("LINE_{:03}:", end1 + 1)));
        let header2 = p2.lines().next().unwrap();
        let end2: usize = header2
            .split("..")
            .nth(1)
            .unwrap()
            .split(' ')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        // If 380 lines exceeded 24 KiB by a few lines, a 3rd read finishes; here ~24.3 KiB -> check exact continuity
        if end2 < 380 {
            let p3 =
                read_workspace_file_ranged(&root, "VISION.md", Some(end2 + 1), Some(380)).unwrap();
            assert!(p3.starts_with(&format!("[VISION.md: lines {}..380 of 380]", end2 + 1)));
            assert!(p3.contains("LINE_380:"));
            assert!(!p3.contains("[truncated"));
        } else {
            assert_eq!(end2, 380);
            assert!(p2.contains("LINE_380:"));
            assert!(!p2.contains("[truncated"));
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn format_tool_trace_shows_ranged_read_file_lines() {
        let calls = vec![
            ParsedToolCall {
                id: "1".into(),
                name: "read_file".into(),
                input: json!({"path": "VISION.md", "start_line": 200, "end_line": 380}),
            },
            ParsedToolCall {
                id: "2".into(),
                name: "read_file".into(),
                input: json!({"path": "VISION.md", "start_line": 200}),
            },
            ParsedToolCall {
                id: "3".into(),
                name: "read_file".into(),
                input: json!({"path": "ROADMAP.md"}),
            },
        ];
        assert_eq!(
            format_tool_trace(&calls),
            "read_file(VISION.md:200..380), read_file(VISION.md:200..), read_file(ROADMAP.md)"
        );
    }

    #[test]
    fn grep_and_list_skip_node_modules_source_maps_and_lockfiles() {
        let root = std::env::temp_dir().join(format!(
            "askel-v371-grep-filter-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("web/node_modules/@babel/core")).unwrap();
        fs::create_dir_all(root.join("dist")).unwrap();

        fs::write(root.join("src/lib.rs"), "// TODO: real priority item\n").unwrap();
        fs::write(
            root.join("web/node_modules/@babel/core/index.js.map"),
            "{\"mappings\":\"TODO: noisy babel sourcemap\"}\n",
        )
        .unwrap();
        fs::write(root.join("dist/bundle.min.js"), "// TODO: dist bundle\n").unwrap();
        fs::write(root.join("src/app.js.map"), "// TODO: inline map\n").unwrap();
        fs::write(root.join("Cargo.lock"), "# TODO: lockfile noise\n").unwrap();

        let files = list_workspace_files(&root).unwrap();
        assert!(files.iter().any(|f| f == "src/lib.rs"));
        assert!(!files.iter().any(|f| f.contains("node_modules")));
        assert!(!files.iter().any(|f| f.starts_with("dist/")));

        let hits = grep_workspace_files(&root, "TODO").unwrap();
        assert!(hits.contains("src/lib.rs:1: // TODO: real priority item"));
        assert!(!hits.contains("node_modules"));
        assert!(!hits.contains(".js.map"));
        assert!(!hits.contains("Cargo.lock"));

        let note = inject_step_limit_note(
            "<|im_start|>user\n<tool_response>\n[read_file]\nok\n</tool_response>\n<|im_end|>\n<|im_start|>assistant\n",
        );
        assert!(note.contains("tool step limit reached"));
        assert!(note.contains("<|im_end|>"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn scoped_cargo_test_validation_and_trace_reject_flag_injection() {
        assert_eq!(validate_cargo_package("crate-a").unwrap(), "crate-a");
        assert_eq!(validate_cargo_package("askel_serve").unwrap(), "askel_serve");
        assert!(validate_cargo_package("-v").is_err());
        assert!(validate_cargo_package("--all").is_err());
        assert!(validate_cargo_package("crate;rm").is_err());
        assert!(validate_cargo_package("").is_err());

        assert_eq!(
            validate_cargo_filter("mesh::tests::test_orient").unwrap(),
            "mesh::tests::test_orient"
        );
        assert!(validate_cargo_filter("--help").is_err());
        assert!(validate_cargo_filter("-q").is_err());
        assert!(validate_cargo_filter("foo bar").is_err());

        let (args_both, t_both) =
            build_scoped_cargo_test_args(Some("crate-a"), Some("test_fast_target")).unwrap();
        assert_eq!(args_both, vec!["-p", "crate-a", "test_fast_target"]);
        assert_eq!(t_both, 90);

        let (args_none, t_none) = build_scoped_cargo_test_args(None, None).unwrap();
        assert!(args_none.is_empty());
        assert_eq!(t_none, 120);

        let calls = vec![
            ParsedToolCall {
                id: "1".into(),
                name: "run_cargo_test".into(),
                input: json!({"package": "crate-a", "filter": "test_fast_target"}),
            },
            ParsedToolCall {
                id: "2".into(),
                name: "run_cargo_test".into(),
                input: json!({"package": "crate-a"}),
            },
            ParsedToolCall {
                id: "3".into(),
                name: "run_cargo_test".into(),
                input: json!({}),
            },
        ];
        assert_eq!(
            format_tool_trace(&calls),
            "run_cargo_test(package=crate-a, filter=test_fast_target), run_cargo_test(package=crate-a), run_cargo_test()"
        );

        let guard = SigintTurnGuard::install();
        assert!(!guard.was_cancelled());
        drop(guard);
    }

    #[test]
    fn direct_wasm_tool_dispatch_trace_taint_and_asset_grep_skip() {
        let root = std::env::temp_dir().join(format!(
            "askel-v40-direct-wasm-{}",
            std::process::id()
        ));
        let store_dir = std::env::temp_dir().join(format!(
            "askel-v40-direct-wasm-store-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&store_dir);
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("android/app/src/main/assets")).unwrap();

        fs::write(
            root.join("src/adaptive.rs"),
            "pub fn orient_mesh() -> usize {\n    42\n}\n\npub fn other_helper() {}\n",
        )
        .unwrap();
        fs::write(
            root.join("android/app/src/main/assets/index-ABC123.js"),
            "// orient_mesh hashed vite asset noise\n",
        )
        .unwrap();
        fs::write(
            root.join("src/web.bundle.js"),
            "// orient_mesh bundle noise\n",
        )
        .unwrap();

        let hits = grep_workspace_files(&root, "orient_mesh").unwrap();
        assert!(hits.contains("src/adaptive.rs:1:"));
        assert!(!hits.contains("index-ABC123.js"), "hashed asset should be skipped: {hits}");
        assert!(!hits.contains("web.bundle.js"), "bundle should be skipped: {hits}");

        let store = WasmToolStore::open(store_dir.clone()).unwrap();
        assert!(store.has_tool("code_outline"));

        let direct_call = ParsedToolCall {
            id: "d1".into(),
            name: "code_outline".into(),
            input: json!({"path": "src/adaptive.rs", "filter": "orient"}),
        };
        assert_eq!(
            format_tool_trace(std::slice::from_ref(&direct_call)),
            "code_outline(src/adaptive.rs, filter=orient)"
        );

        let imm = crate::sandbox_exec::interactive_immutable_rel_paths();
        let out = execute_resident_tool_call(
            &direct_call,
            &root,
            &imm,
            WorkspaceTaint::UntrustedExternal,
            Some(&store),
        );
        assert!(
            out.output.contains("orient_mesh"),
            "direct code_outline under UntrustedExternal should succeed: {}",
            out.output
        );
        assert!(
            !out.output.contains("other_helper"),
            "filter alias should filter outline output: {}",
            out.output
        );
        assert!(out.wasm_exec_us.is_some());

        // Traversal is rejected on direct WASIp2 tool calls too.
        let bad_call = ParsedToolCall {
            id: "d2".into(),
            name: "code_outline".into(),
            input: json!({"path": "../etc/passwd"}),
        };
        let bad_out = execute_resident_tool_call(
            &bad_call,
            &root,
            &imm,
            WorkspaceTaint::Clean,
            Some(&store),
        );
        assert!(bad_out.output.contains("ERROR:"), "{}", bad_out.output);

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&store_dir);
    }

    #[test]
    fn read_file_raster_attaches_visual_p6_and_blocks_traversal() {
        use std::env;
        let root = std::env::temp_dir().join(format!(
            "askel-v56-raster-read-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let mut p6 = b"P6\n2 2\n255\n".to_vec();
        p6.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);
        fs::write(root.join("panel.ppm"), &p6).unwrap();

        // Keep unit test fast & deterministic without loading 6.2 GiB weights
        let prev = env::var_os("ASKEL_UNLIMITED_SVG");
        env::set_var("ASKEL_UNLIMITED_SVG", "none");

        let imm = crate::sandbox_exec::interactive_immutable_rel_paths();
        let ok_out = execute_resident_tool_call(
            &ParsedToolCall {
                id: "r1".into(),
                name: "read_file".into(),
                input: json!({"path": "panel.ppm"}),
            },
            &root,
            &imm,
            WorkspaceTaint::UntrustedExternal,
            None,
        );
        assert!(ok_out.output.contains("[panel.ppm] (2x2"), "{}", ok_out.output);
        let (w, h, rgb) = ok_out.visual_p6.expect("visual_p6 attached");
        assert_eq!((w, h), (2, 2));
        assert_eq!(rgb.len(), 12);

        let bad_out = execute_resident_tool_call(
            &ParsedToolCall {
                id: "r2".into(),
                name: "read_file".into(),
                input: json!({"path": "../outside.png"}),
            },
            &root,
            &imm,
            WorkspaceTaint::Clean,
            None,
        );
        assert!(bad_out.output.contains("ERROR:"), "{}", bad_out.output);
        assert!(bad_out.visual_p6.is_none());

        if let Some(v) = prev {
            env::set_var("ASKEL_UNLIMITED_SVG", v);
        } else {
            env::remove_var("ASKEL_UNLIMITED_SVG");
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn forge_wasm_tool_rejects_near_black_unit_scale_shader() {
        let root = std::env::temp_dir().join(format!(
            "askel-near-black-shader-ws-{}",
            std::process::id()
        ));
        let store_dir = std::env::temp_dir().join(format!(
            "askel-near-black-shader-store-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&store_dir);
        fs::create_dir_all(&root).unwrap();
        let store = WasmToolStore::open(store_dir.clone()).unwrap();
        let imm = crate::sandbox_exec::interactive_immutable_rel_paths();

        let bad = execute_resident_tool_call(
            &ParsedToolCall {
                id: "s1".into(),
                name: "forge_wasm_tool".into(),
                input: json!({
                    "name": "sunset_sh",
                    "description": "sunset shader",
                    "rust_source": "shader: 16x16 r=0.9*u; g=0.4*v; b=0.2",
                    "test_input": "",
                    "expected_output_substr": "P6"
                }),
            },
            &root,
            &imm,
            WorkspaceTaint::Clean,
            Some(&store),
        );
        assert!(bad.forged_tool.is_none(), "expected rejection: {}", bad.output);
        assert!(bad.output.contains("0..255 byte scale"), "{}", bad.output);

        let good = execute_resident_tool_call(
            &ParsedToolCall {
                id: "s2".into(),
                name: "forge_wasm_tool".into(),
                input: json!({
                    "name": "sunset_sh",
                    "description": "sunset shader",
                    "rust_source": "shader: 16x16 r=230.0*u; g=100.0*v; b=50.0",
                    "test_input": "",
                    "expected_output_substr": "P6"
                }),
            },
            &root,
            &imm,
            WorkspaceTaint::Clean,
            Some(&store),
        );
        assert_eq!(good.forged_tool.as_deref(), Some("sunset_sh"), "{}", good.output);
        assert!(good.output.contains("(v1,"), "{}", good.output);

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&store_dir);
    }
}
