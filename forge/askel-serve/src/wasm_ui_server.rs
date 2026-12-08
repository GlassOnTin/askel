//! Minimal Loopback `W^X` `WASIp2` Interactive UI & Pixel-Stream Host (`V43`).
//!
//! Turns any `0`-network / `0`-filesystem `WASIp2` component in [`WasmToolStore`] into a live
//! graphical interface or `multipart/x-mixed-replace` video stream over `127.0.0.1` without
//! adding a single WASI capability import or model-facing tool name:
//! - Strict loopback policy: binds only `127.0.0.1`, validates `Host:` and `Origin:`, caps request
//!   bodies at `512 KiB`, and locks HTML responses with `default-src 'none'; connect-src 'self'`.
//! - Four auto-detected `stdout` representations from `POST /api/step/<tool>`:
//!   1. Declarative JSON `{ "state": {...}, "ui": [...], "svg"?: "...", "fps"?: N }`
//!   2. Raw `<svg ...>` vector graphic
//!   3. Raw Netpbm `P6` RGB8 framebuffer (`P6\n# state: {...}\n<W> <H>\n255\n<RGB>`) blitted onto
//!      an interactive `<canvas>` and served as live `multipart/x-mixed-replace` PNG video at
//!      `GET /stream/<tool>`
//!   4. Raw `<!doctype html>` / `<html>` rendered inside `<iframe sandbox="allow-scripts">` with
//!      a `window.crucible.step(...)` `postMessage` bridge for custom Canvas2D / WebGPU / WebAudio
//!      experiences.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use askel_runtime::sigil::encode_rgb_png;
use serde_json::{json, Value};

use crate::hw_bus::{is_hw_bus_spec, open_linux_hw_bus};
use crate::sandbox_exec::read_workspace_file_nofollow;
use crate::wasm_cartridge::discover_composed_callees;
use crate::wasm_laws::ArrowSig;
use crate::wasm_tool_store::{validate_tool_name, WasmToolStore};

pub const DEFAULT_UI_BIND: &str = "127.0.0.1:18791";
const MAX_HTTP_BODY_BYTES: usize = 512 * 1024;
const MAX_PPM_DIM: u32 = 1280;
const MAX_PPM_RGB_BYTES: usize = 2 * 1024 * 1024;
const MAX_CONCURRENT_UI_CONNS: usize = 16;

pub const UI_CSP_HEADER: &str = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-src blob: data:; form-action 'none'; base-uri 'none'";

/// Parsed Netpbm `P6` binary RGB8 frame with optional `# state:` and `# fps:` comment metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PpmFrame<'a> {
    pub width: u32,
    pub height: u32,
    pub rgb: &'a [u8],
    pub state_json: Option<String>,
    pub fps: Option<u32>,
}

/// Parse a binary Netpbm `P6` image (`P6\n[# state: {...}\n]<W> <H>\n255\n<RGB bytes>`).
pub fn parse_ppm_p6(bytes: &[u8]) -> Option<PpmFrame<'_>> {
    if bytes.len() < 11 || &bytes[0..2] != b"P6" || !bytes[2].is_ascii_whitespace() {
        return None;
    }
    let mut i = 2usize;
    let mut nums: [u32; 3] = [0; 3];
    let mut count = 0usize;
    let mut state_json: Option<String> = None;
    let mut fps: Option<u32> = None;

    while count < 3 {
        while i < bytes.len() {
            if bytes[i].is_ascii_whitespace() {
                i += 1;
            } else if bytes[i] == b'#' {
                let line_start = i + 1;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                if let Ok(comment) = std::str::from_utf8(&bytes[line_start..i]) {
                    let trimmed = comment.trim();
                    if let Some(rest) = trimmed.strip_prefix("state:") {
                        let st = rest.trim();
                        if !st.is_empty() {
                            state_json = Some(st.to_string());
                        }
                    } else if let Some(rest) = trimmed.strip_prefix("fps:") {
                        if let Ok(v) = rest.trim().parse::<u32>() {
                            if v > 0 {
                                fps = Some(v.clamp(1, 60));
                            }
                        }
                    }
                }
                if i < bytes.len() && bytes[i] == b'\n' {
                    i += 1;
                }
            } else {
                break;
            }
        }
        if i >= bytes.len() || !bytes[i].is_ascii_digit() {
            return None;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let tok = std::str::from_utf8(&bytes[start..i]).ok()?;
        nums[count] = tok.parse::<u32>().ok()?;
        count += 1;
    }

    let (width, height, maxval) = (nums[0], nums[1], nums[2]);
    if width == 0
        || height == 0
        || width > MAX_PPM_DIM
        || height > MAX_PPM_DIM
        || maxval != 255
        || i >= bytes.len()
        || !bytes[i].is_ascii_whitespace()
    {
        return None;
    }
    // Standard P6 has exactly one whitespace byte separating `255` from raw RGB pixels.
    i += 1;
    let needed = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(3)?;
    if needed > MAX_PPM_RGB_BYTES || bytes.len() < i + needed {
        return None;
    }
    Some(PpmFrame {
        width,
        height,
        rgb: &bytes[i..i + needed],
        state_json,
        fps,
    })
}

fn is_loopback_host_header(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    if h.is_empty() {
        return false;
    }
    let host_only = h.split(':').next().unwrap_or("");
    matches!(host_only, "127.0.0.1" | "localhost")
}

fn is_allowed_origin(origin: Option<&str>) -> bool {
    let Some(raw) = origin.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let lc = raw.to_ascii_lowercase();
    if lc == "null" {
        // Sandboxed `<iframe sandbox="allow-scripts">` posts via parent shell (same-origin);
        // direct cross-site `Origin: https://...` is rejected.
        return false;
    }
    for prefix in ["http://127.0.0.1", "http://localhost"] {
        if let Some(rest) = lc.strip_prefix(prefix) {
            if rest.is_empty() || rest.starts_with(':') || rest.starts_with('/') {
                return true;
            }
        }
    }
    false
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(hi), Some(lo)) = (
                (b[i + 1] as char).to_digit(16),
                (b[i + 2] as char).to_digit(16),
            ) {
                out.push(((hi << 4) | lo) as u8);
                i += 3;
                continue;
            }
            out.push(b[i]);
            i += 1;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_query_map(query: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for pair in query.split('&').filter(|p| !p.is_empty()) {
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (percent_decode(k), percent_decode(v)),
            None => (percent_decode(pair), String::new()),
        };
        if !k.is_empty() {
            map.insert(k, v);
        }
    }
    map
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}

/// Running loopback HTTP handle for interactive `WASIp2` UIs and pixel streams.
pub struct WasmUiServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    workspace_root: Arc<Mutex<Option<PathBuf>>>,
    root_tool: Arc<Mutex<Option<String>>>,
    accept_thread: Option<JoinHandle<()>>,
}

impl Drop for WasmUiServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl WasmUiServer {
    /// Start the loopback UI server on `preferred_bind` (e.g. `"127.0.0.1:18791"`), falling back
    /// automatically to `"127.0.0.1:0"` when `preferred_bind` is already in use.
    pub fn start(
        store: Arc<WasmToolStore>,
        initial_workspace: Option<PathBuf>,
        preferred_bind: &str,
    ) -> Result<Self, String> {
        Self::start_with_root(store, initial_workspace, preferred_bind, None)
    }

    /// Start the loopback UI server with an optional self-hosted `WASIp2` `root_tool` mounted
    /// directly at `GET /` (`0` host Rust HTML wrapper chrome).
    pub fn start_with_root(
        store: Arc<WasmToolStore>,
        initial_workspace: Option<PathBuf>,
        preferred_bind: &str,
        initial_root_tool: Option<String>,
    ) -> Result<Self, String> {
        if let Some(ref rt) = initial_root_tool {
            validate_tool_name(rt)?;
            if !store.has_tool(rt) {
                return Err(format!("ToolNotFound: root WASIp2 UI tool '{rt}' is not registered"));
            }
        }
        let parsed: SocketAddr = preferred_bind
            .parse()
            .map_err(|e| format!("invalid UI bind address '{preferred_bind}': {e}"))?;
        if parsed.ip() != IpAddr::V4(Ipv4Addr::LOCALHOST) {
            return Err(format!(
                "BindPolicyDenied: WasmUiServer only binds 127.0.0.1, got {}",
                parsed.ip()
            ));
        }

        let listener = match TcpListener::bind(parsed) {
            Ok(l) => l,
            Err(_) if parsed.port() != 0 => {
                TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
                    .map_err(|e| format!("bind 127.0.0.1:0 fallback failed: {e}"))?
            }
            Err(e) => return Err(format!("bind {parsed} failed: {e}")),
        };
        let addr = listener
            .local_addr()
            .map_err(|e| format!("local_addr failed: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("set_nonblocking failed: {e}"))?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let ws_root = Arc::new(Mutex::new(initial_workspace));
        let ws_bg = Arc::clone(&ws_root);
        let root_tool = Arc::new(Mutex::new(initial_root_tool));
        let root_bg = Arc::clone(&root_tool);
        let active_conns = Arc::new(AtomicUsize::new(0));

        let accept_thread = thread::Builder::new()
            .name("askel-wasm-ui".into())
            .spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            if active_conns.load(Ordering::Relaxed) >= MAX_CONCURRENT_UI_CONNS {
                                let _ = write_http_response(
                                    stream,
                                    503,
                                    "text/plain; charset=utf-8",
                                    &[],
                                    b"busy: too many concurrent UI streams",
                                );
                                continue;
                            }
                            active_conns.fetch_add(1, Ordering::Relaxed);
                            let st_clone = Arc::clone(&store);
                            let ws_clone = Arc::clone(&ws_bg);
                            let rt_clone = Arc::clone(&root_bg);
                            let stop_conn = Arc::clone(&stop_bg);
                            let cnt_clone = Arc::clone(&active_conns);
                            let _ = thread::spawn(move || {
                                handle_connection(
                                    stream,
                                    &st_clone,
                                    &ws_clone,
                                    &rt_clone,
                                    &stop_conn,
                                );
                                cnt_clone.fetch_sub(1, Ordering::Relaxed);
                            });
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(8));
                        }
                        Err(_) => {
                            thread::sleep(Duration::from_millis(20));
                        }
                    }
                }
            })
            .map_err(|e| format!("spawn askel-wasm-ui thread: {e}"))?;

        Ok(Self {
            addr,
            stop,
            workspace_root: ws_root,
            root_tool,
            accept_thread: Some(accept_thread),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn set_workspace_root(&self, root: Option<PathBuf>) {
        if let Ok(mut g) = self.workspace_root.lock() {
            *g = root;
        }
    }

    pub fn set_root_tool(&self, root: Option<String>) {
        if let Ok(mut g) = self.root_tool.lock() {
            *g = root;
        }
    }

    pub fn root_tool(&self) -> Option<String> {
        self.root_tool.lock().ok().and_then(|g| g.clone())
    }

    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(25));
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
    }
}

fn write_http_response(
    mut stream: TcpStream,
    status: u16,
    content_type: &str,
    extra_headers: &[(&str, String)],
    body: &[u8],
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Response",
    };
    let mut hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: SAMEORIGIN\r\nConnection: close\r\n",
        body.len()
    );
    if content_type.starts_with("text/html") {
        hdr.push_str(&format!("Content-Security-Policy: {UI_CSP_HEADER}\r\n"));
    }
    for (k, v) in extra_headers {
        let clean_v: String = v.chars().filter(|c| *c != '\r' && *c != '\n').collect();
        hdr.push_str(&format!("{k}: {clean_v}\r\n"));
    }
    hdr.push_str("\r\n");
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn handle_connection(
    stream: TcpStream,
    store: &WasmToolStore,
    ws_root: &Mutex<Option<PathBuf>>,
    root_tool_mtx: &Mutex<Option<String>>,
    stop: &AtomicBool,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let Ok(reader_stream) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(reader_stream);

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        let _ = write_http_response(stream, 400, "text/plain; charset=utf-8", &[], b"bad request");
        return;
    }
    let method = parts[0];
    let raw_target = parts[1];

    let mut host_hdr = String::new();
    let mut origin_hdr: Option<String> = None;
    let mut sec_fetch_site: Option<String> = None;
    let mut content_len: usize = 0;

    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vv = v.trim();
            match kl.as_str() {
                "host" => host_hdr = vv.to_string(),
                "origin" => origin_hdr = Some(vv.to_string()),
                "sec-fetch-site" => sec_fetch_site = Some(vv.to_ascii_lowercase()),
                "content-length" => content_len = vv.parse::<usize>().unwrap_or(0),
                _ => {}
            }
        }
    }

    if !is_loopback_host_header(&host_hdr) {
        let _ = write_http_response(
            stream,
            403,
            "text/plain; charset=utf-8",
            &[],
            b"Forbidden Host header",
        );
        return;
    }
    if sec_fetch_site.as_deref() == Some("cross-site") {
        let _ = write_http_response(
            stream,
            403,
            "text/plain; charset=utf-8",
            &[],
            b"Forbidden cross-site Sec-Fetch-Site",
        );
        return;
    }
    if method == "POST" && !is_allowed_origin(origin_hdr.as_deref()) {
        let _ = write_http_response(
            stream,
            403,
            "text/plain; charset=utf-8",
            &[],
            b"Forbidden Origin header",
        );
        return;
    }
    if content_len > MAX_HTTP_BODY_BYTES {
        let _ = write_http_response(
            stream,
            413,
            "text/plain; charset=utf-8",
            &[],
            b"Payload Too Large",
        );
        return;
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        let _ = write_http_response(
            stream,
            400,
            "text/plain; charset=utf-8",
            &[],
            b"incomplete request body",
        );
        return;
    }

    let (clean_path, query_str) = match raw_target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (raw_target, ""),
    };
    let query = parse_query_map(query_str);
    let active_ws = ws_root.lock().ok().and_then(|g| g.clone());
    let active_root = root_tool_mtx.lock().ok().and_then(|g| g.clone());

    match (method, clean_path) {
        ("GET", "/") => {
            if let Some(ref root_name) = active_root {
                handle_raw_root_get(stream, store, root_name, &query, active_ws.as_deref());
            } else {
                let html = render_index_html(store);
                let _ = write_http_response(
                    stream,
                    200,
                    "text/html; charset=utf-8",
                    &[],
                    html.as_bytes(),
                );
            }
        }
        ("GET", "/api/tools") | ("GET", "/api/topology") => {
            let snap = build_topology_snapshot_json(store, active_root.as_deref());
            let _ = write_http_response(
                stream,
                200,
                "application/json",
                &[],
                snap.to_string().as_bytes(),
            );
        }
        ("GET", "/api/session") => {
            let snap = build_topology_snapshot_json(store, active_root.as_deref());
            let sess = json!({
                "version": env!("CARGO_PKG_VERSION"),
                "root_tool": active_root,
                "zero_host_html_chrome": active_root.is_some(),
                "workspace": active_ws.as_ref().map(|p| p.display().to_string()),
                "tool_count": snap["tool_count"],
                "starter_count": snap["starter_count"],
                "custom_count": snap["custom_count"],
                "edge_count": snap["edge_count"],
            });
            let _ = write_http_response(
                stream,
                200,
                "application/json",
                &[],
                sess.to_string().as_bytes(),
            );
        }
        ("GET", p) if p.starts_with("/raw/") => {
            let tool = p.trim_start_matches("/raw/").trim();
            let input_bytes = query
                .get("input")
                .map(|s| s.as_bytes().to_vec())
                .unwrap_or_default();
            handle_raw_tool_invoke(stream, store, tool, &query, active_ws.as_deref(), &input_bytes);
        }
        ("GET", p) if p.starts_with("/api/run/") => {
            let tool = p.trim_start_matches("/api/run/").trim();
            let input_bytes = query
                .get("input")
                .map(|s| s.as_bytes().to_vec())
                .unwrap_or_default();
            handle_raw_tool_invoke(stream, store, tool, &query, active_ws.as_deref(), &input_bytes);
        }
        ("POST", p) if p.starts_with("/api/run/") => {
            let tool = p.trim_start_matches("/api/run/").trim();
            handle_raw_tool_invoke(stream, store, tool, &query, active_ws.as_deref(), &body);
        }
        ("GET", p) if p.starts_with("/ui/") => {
            let tool = p.trim_start_matches("/ui/").trim();
            if let Err(e) = validate_tool_name(tool) {
                let _ = write_http_response(
                    stream,
                    400,
                    "text/plain; charset=utf-8",
                    &[],
                    e.as_bytes(),
                );
                return;
            }
            if !store.has_tool(tool) {
                let _ = write_http_response(
                    stream,
                    404,
                    "text/plain; charset=utf-8",
                    &[],
                    format!("WASIp2 tool '{tool}' not found").as_bytes(),
                );
                return;
            }
            let rel_path = query.get("path").map(String::as_str).unwrap_or("");
            let html = render_shell_html(tool, rel_path);
            let _ = write_http_response(
                stream,
                200,
                "text/html; charset=utf-8",
                &[],
                html.as_bytes(),
            );
        }
        ("GET", p) if p.starts_with("/api/meta/") => {
            let tool = p.trim_start_matches("/api/meta/").trim();
            match store.inspect_tool(tool) {
                Ok(info) => {
                    let e = info.entry;
                    let doc = json!({
                        "name": e.name,
                        "version": e.version,
                        "sha256": e.sha256,
                        "byte_len": e.byte_len,
                        "tests": e.test_cases.len(),
                        "max_fuel": e.max_selftest_fuel,
                        "description": e.description,
                    });
                    let _ = write_http_response(
                        stream,
                        200,
                        "application/json",
                        &[],
                        doc.to_string().as_bytes(),
                    );
                }
                Err(e) => {
                    let doc = json!({ "error": e });
                    let _ = write_http_response(
                        stream,
                        404,
                        "application/json",
                        &[],
                        doc.to_string().as_bytes(),
                    );
                }
            }
        }
        ("POST", p) if p.starts_with("/api/step/") => {
            let tool = p.trim_start_matches("/api/step/").trim();
            handle_step_post(stream, store, tool, &query, active_ws.as_deref(), &body);
        }
        ("GET", p) if p.starts_with("/stream/") => {
            let tool = p.trim_start_matches("/stream/").trim();
            handle_mjpeg_png_stream(stream, store, tool, &query, active_ws.as_deref(), stop);
        }
        _ => {
            let _ = write_http_response(
                stream,
                404,
                "text/plain; charset=utf-8",
                &[],
                b"Not Found",
            );
        }
    }
}

fn prepare_stdin_payload(
    raw_body: &[u8],
    query: &BTreeMap<String, String>,
    active_ws: Option<&Path>,
) -> Result<Vec<u8>, String> {
    let opt_rel = query
        .get("path")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());

    let mut base: Value = if raw_body.is_empty() {
        json!({ "state": {}, "event": { "type": "init" } })
    } else {
        match serde_json::from_slice::<Value>(raw_body) {
            Ok(v) => v,
            Err(_) => return Ok(raw_body.to_vec()),
        }
    };

    if let Some(rel) = opt_rel {
        if let Some(obj) = base.as_object_mut() {
            if !obj.contains_key("content") {
                if is_hw_bus_spec(rel) {
                    obj.insert("path".to_string(), Value::String(rel.to_string()));
                } else {
                    let ws = active_ws.ok_or_else(|| {
                        format!("workspace path '{rel}' requested without an active workspace")
                    })?;
                    let content = read_workspace_file_nofollow(ws, rel)?;
                    obj.insert("path".to_string(), Value::String(rel.to_string()));
                    obj.insert("content".to_string(), Value::String(content));
                }
            }
        }
    }
    Ok(base.to_string().into_bytes())
}

fn handle_step_post(
    stream: TcpStream,
    store: &WasmToolStore,
    tool: &str,
    query: &BTreeMap<String, String>,
    active_ws: Option<&Path>,
    raw_body: &[u8],
) {
    if let Err(e) = validate_tool_name(tool) {
        let _ = write_http_response(
            stream,
            400,
            "application/json",
            &[],
            json!({ "error": e }).to_string().as_bytes(),
        );
        return;
    }
    let stdin_bytes = match prepare_stdin_payload(raw_body, query, active_ws) {
        Ok(b) => b,
        Err(e) => {
            let _ = write_http_response(
                stream,
                400,
                "application/json",
                &[],
                json!({ "error": e }).to_string().as_bytes(),
            );
            return;
        }
    };

    let version = store
        .inspect_tool(tool)
        .map(|i| i.entry.version)
        .unwrap_or(1);

    let hw_bus = query
        .get("path")
        .map(String::as_str)
        .filter(|s| is_hw_bus_spec(s))
        .map(open_linux_hw_bus);
    let out = match store.invoke_tool_with_options(
        tool,
        &[],
        &stdin_bytes,
        askel_runtime::sandbox::WasmResourceLimits::compute(),
        hw_bus,
    ) {
        Ok(o) => o,
        Err(e) => {
            let _ = write_http_response(
                stream,
                404,
                "application/json",
                &[],
                json!({ "error": e }).to_string().as_bytes(),
            );
            return;
        }
    };

    if !out.ok {
        let _ = write_http_response(
            stream,
            500,
            "application/json",
            &[],
            json!({
                "error": format!("WASIp2 trap={:?} stderr={}", out.trap, out.stderr.trim()),
                "sha256": out.sha256,
                "version": version,
                "exec_us": out.exec_us,
                "fuel_used": out.fuel_used,
            })
            .to_string()
            .as_bytes(),
        );
        return;
    }

    // 1. Raw Netpbm `P6` binary RGB8 framebuffer
    if let Some(ppm) = parse_ppm_p6(&out.stdout_bytes) {
        let headers = vec![
            ("X-Ui-Mode", "ppm".to_string()),
            ("X-Frame-Width", ppm.width.to_string()),
            ("X-Frame-Height", ppm.height.to_string()),
            ("X-Ui-Fps", ppm.fps.unwrap_or(30).to_string()),
            ("X-Ui-State", ppm.state_json.unwrap_or_else(|| "{}".into())),
            ("X-Wasm-Sha256", out.sha256),
            ("X-Wasm-Version", version.to_string()),
            ("X-Wasm-Exec-Us", format!("{:.1}", out.exec_us)),
            ("X-Wasm-Fuel", out.fuel_used.to_string()),
        ];
        let _ = write_http_response(
            stream,
            200,
            "application/octet-stream",
            &headers,
            ppm.rgb,
        );
        return;
    }

    let trimmed = out.stdout.trim();
    let lower_head: String = trimmed.chars().take(32).collect::<String>().to_ascii_lowercase();

    // 2. Standalone HTML / Canvas2D / WebGPU bundle
    if lower_head.starts_with("<!doctype html") || lower_head.starts_with("<html") {
        let resp = json!({
            "mode": "html",
            "html": out.stdout,
            "state": {},
            "sha256": out.sha256,
            "version": version,
            "exec_us": out.exec_us,
            "fuel_used": out.fuel_used,
        });
        let _ = write_http_response(
            stream,
            200,
            "application/json",
            &[],
            resp.to_string().as_bytes(),
        );
        return;
    }

    // 3. Raw `<svg>` vector view
    if lower_head.starts_with("<svg") {
        let resp = json!({
            "mode": "svg",
            "svg": out.stdout,
            "state": {},
            "sha256": out.sha256,
            "version": version,
            "exec_us": out.exec_us,
            "fuel_used": out.fuel_used,
        });
        let _ = write_http_response(
            stream,
            200,
            "application/json",
            &[],
            resp.to_string().as_bytes(),
        );
        return;
    }

    // 4. Structured JSON `{ state, ui, svg, html, fps, title }` OR generic CLI fallback
    let resp = match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(mut obj)) => {
            let has_ui = obj.contains_key("ui");
            let has_svg = obj.contains_key("svg");
            let has_html = obj.contains_key("html");
            if has_html {
                obj.insert("mode".into(), Value::String("html".into()));
            } else if has_ui || has_svg {
                obj.insert("mode".into(), Value::String("ui".into()));
            } else {
                obj.insert("mode".into(), Value::String("raw".into()));
                obj.insert("raw".into(), Value::String(out.stdout.clone()));
            }
            obj.insert("sha256".into(), Value::String(out.sha256));
            obj.insert("version".into(), Value::Number(version.into()));
            obj.insert(
                "exec_us".into(),
                serde_json::Number::from_f64(out.exec_us)
                    .map(Value::Number)
                    .unwrap_or(Value::Null),
            );
            obj.insert("fuel_used".into(), Value::Number(out.fuel_used.into()));
            Value::Object(obj)
        }
        _ => json!({
            "mode": "raw",
            "raw": out.stdout,
            "state": {},
            "sha256": out.sha256,
            "version": version,
            "exec_us": out.exec_us,
            "fuel_used": out.fuel_used,
        }),
    };

    let _ = write_http_response(
        stream,
        200,
        "application/json",
        &[],
        resp.to_string().as_bytes(),
    );
}

fn handle_mjpeg_png_stream(
    mut stream: TcpStream,
    store: &WasmToolStore,
    tool: &str,
    query: &BTreeMap<String, String>,
    active_ws: Option<&Path>,
    stop: &AtomicBool,
) {
    if let Err(e) = validate_tool_name(tool) {
        let _ = write_http_response(stream, 400, "text/plain; charset=utf-8", &[], e.as_bytes());
        return;
    }
    if !store.has_tool(tool) {
        let _ = write_http_response(
            stream,
            404,
            "text/plain; charset=utf-8",
            &[],
            format!("WASIp2 tool '{tool}' not found").as_bytes(),
        );
        return;
    }

    let fps = query
        .get("fps")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(20)
        .clamp(1, 60);
    let max_frames = query
        .get("frames")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let frame_interval = Duration::from_micros(1_000_000 / (fps as u64));
    let dt = 1.0f64 / (fps as f64);

    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=askelframe\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n";
    if stream.write_all(hdr.as_bytes()).is_err() {
        return;
    }

    let mut cur_state = json!({});
    let mut frame_idx: u64 = 0;

    let hw_bus = query
        .get("path")
        .map(String::as_str)
        .filter(|s| is_hw_bus_spec(s))
        .map(open_linux_hw_bus);

    while !stop.load(Ordering::Relaxed) {
        let t0 = Instant::now();
        let ev_type = if frame_idx == 0 { "init" } else { "tick" };
        let req_json = json!({
            "state": cur_state,
            "event": {
                "type": ev_type,
                "frame": frame_idx,
                "dt": dt,
            }
        });
        let Ok(stdin_bytes) = prepare_stdin_payload(req_json.to_string().as_bytes(), query, active_ws) else {
            break;
        };
        let Ok(out) = store.invoke_tool_with_options(
            tool,
            &[],
            &stdin_bytes,
            askel_runtime::sandbox::WasmResourceLimits::compute(),
            hw_bus.clone(),
        ) else {
            break;
        };
        if !out.ok {
            break;
        }
        let Some(ppm) = parse_ppm_p6(&out.stdout_bytes) else {
            break;
        };
        if let Some(ref st_s) = ppm.state_json {
            if let Ok(parsed_st) = serde_json::from_str::<Value>(st_s) {
                cur_state = parsed_st;
            }
        }
        let Ok(png_bytes) = encode_rgb_png(ppm.width, ppm.height, ppm.rgb) else {
            break;
        };

        let part_hdr = format!(
            "--askelframe\r\nContent-Type: image/png\r\nContent-Length: {}\r\nX-Frame-Index: {frame_idx}\r\nX-Wasm-Fuel: {}\r\n\r\n",
            png_bytes.len(),
            out.fuel_used
        );
        if stream.write_all(part_hdr.as_bytes()).is_err()
            || stream.write_all(&png_bytes).is_err()
            || stream.write_all(b"\r\n").is_err()
            || stream.flush().is_err()
        {
            break;
        }

        frame_idx += 1;
        if max_frames > 0 && frame_idx >= max_frames {
            let _ = stream.write_all(b"--askelframe--\r\n");
            let _ = stream.flush();
            break;
        }

        let elapsed = t0.elapsed();
        if elapsed < frame_interval && max_frames == 0 {
            thread::sleep(frame_interval - elapsed);
        }
    }
}

fn is_starter_tool_name(name: &str) -> bool {
    matches!(name, "code_outline" | "svg_render" | "statement-parse")
        || crate::wasm_prelude_forge::prelude_seed_specs()
            .iter()
            .any(|(n, ..)| *n == name)
}

fn extract_pipe_stages(src: &str, known: &BTreeSet<String>) -> Vec<String> {
    for line in src.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('#') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("pipe:") {
            let mut stages = Vec::new();
            for raw_stage in rest.split("|>") {
                let stage = raw_stage
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_matches(|c: char| matches!(c, ';' | ',' | ')'));
                let base = stage.split('@').next().unwrap_or(stage);
                if known.contains(base) {
                    stages.push(base.to_string());
                }
            }
            return stages;
        }
        break;
    }
    Vec::new()
}

/// Build a structured JSON snapshot of the `WasmToolStore` functional topology DAG (`tools` + `edges`)
/// for self-hosted `WASIp2` web interfaces (`GET /api/tools`, `GET /api/topology`, and `GET /` `stdin`).
pub fn build_topology_snapshot_json(store: &WasmToolStore, root_tool: Option<&str>) -> Value {
    let entries = store.list_tools().unwrap_or_default();
    let known: BTreeSet<String> = entries.iter().map(|e| e.name.clone()).collect();
    let mut out_types: BTreeMap<String, String> = BTreeMap::new();
    let mut tool_docs = Vec::with_capacity(entries.len());
    let mut raw_edges: Vec<(String, String, String)> = Vec::new();
    let mut starter_count = 0usize;
    let mut custom_count = 0usize;

    // First pass: infer arrow signatures so edge port labels resolve accurately.
    let mut sigs: BTreeMap<String, ArrowSig> = BTreeMap::new();
    for e in &entries {
        let sig = ArrowSig::infer_for_entry(e, None);
        out_types.insert(e.name.clone(), sig.output.clone());
        sigs.insert(e.name.clone(), sig);
    }

    for e in &entries {
        let starter = is_starter_tool_name(&e.name);
        if starter {
            starter_count += 1;
        } else {
            custom_count += 1;
        }
        let sig = sigs
            .get(&e.name)
            .cloned()
            .unwrap_or_else(|| ArrowSig::infer_for_entry(e, None));

        let mut caps: Vec<&'static str> = Vec::new();
        let mut callees: Vec<String> = Vec::new();
        let mut pipe_stages: Vec<String> = Vec::new();

        let rust_source = e
            .source_sha256
            .as_ref()
            .and_then(|_| std::fs::read_to_string(store.root_dir().join("sources").join(format!("{}.rs", e.sha256))).ok());
        if let Ok((_verified_entry, wasm_bytes)) = store.read_verified_entry_and_blob(&e.name) {
            let has_subslice = |needle: &[u8]| wasm_bytes.windows(needle.len()).any(|w| w == needle);
            let has_compose = has_subslice(b"askel:tools/");
            if has_compose {
                caps.push("compose");
            }
            if has_subslice(b"askel:blobs/") {
                caps.push("blobs/cas");
            }
            if has_subslice(b"askel:hw/") {
                caps.push("hw/bus");
            }
            if let Some(ref src) = rust_source {
                pipe_stages = extract_pipe_stages(src, &known);
            }
            let mut dep_set: BTreeSet<String> = discover_composed_callees(
                &e.name,
                has_compose || !pipe_stages.is_empty(),
                &wasm_bytes,
                rust_source.as_deref(),
                &known,
            )
            .into_iter()
            .collect();
            for st in &pipe_stages {
                if st != &e.name {
                    dep_set.insert(st.clone());
                }
            }
            callees = dep_set.into_iter().collect();
        }
        if caps.is_empty() {
            caps.push("pure");
        }

        for c in &callees {
            raw_edges.push((c.clone(), e.name.clone(), "compose".to_string()));
        }
        for pair in pipe_stages.windows(2) {
            if pair[0] != pair[1] {
                raw_edges.push((pair[0].clone(), pair[1].clone(), "pipe_flow".to_string()));
            }
        }

        tool_docs.push(json!({
            "name": e.name,
            "version": e.version,
            "sha256": e.sha256,
            "byte_len": e.byte_len,
            "max_fuel": e.max_selftest_fuel,
            "tests": e.test_cases.len(),
            "quickcheck_laws": e.quickcheck_laws,
            "in_type": sig.input,
            "out_type": sig.output,
            "sig": format!("{} -> {}", sig.input, sig.output),
            "starter": starter,
            "is_root_ui": root_tool == Some(e.name.as_str()),
            "capabilities": caps,
            "callees": callees,
            "pipeline_stages": pipe_stages,
            "description": e.description,
        }));
    }

    // Deduplicate edges cleanly
    let mut seen_edges = BTreeSet::new();
    let mut edge_docs = Vec::new();
    for (from_tool, to_tool, kind) in raw_edges {
        if seen_edges.insert((from_tool.clone(), to_tool.clone(), kind.clone())) {
            let port = out_types
                .get(&from_tool)
                .cloned()
                .unwrap_or_else(|| "bytes".to_string());
            edge_docs.push(json!({
                "from": from_tool,
                "to": to_tool,
                "callee": from_tool,
                "caller": to_tool,
                "kind": kind,
                "port": port,
            }));
        }
    }

    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "root_tool": root_tool,
        "tool_count": tool_docs.len(),
        "starter_count": starter_count,
        "custom_count": custom_count,
        "edge_count": edge_docs.len(),
        "tools": tool_docs,
        "edges": edge_docs,
    })
}

fn handle_raw_root_get(
    stream: TcpStream,
    store: &WasmToolStore,
    root_tool: &str,
    query: &BTreeMap<String, String>,
    active_ws: Option<&Path>,
) {
    let stdin_payload = if let Some(inp) = query.get("input") {
        inp.as_bytes().to_vec()
    } else {
        json!({
            "request": {
                "method": "GET",
                "path": "/",
                "query": query,
            },
            "topology": build_topology_snapshot_json(store, Some(root_tool)),
        })
        .to_string()
        .into_bytes()
    };
    handle_raw_tool_invoke(stream, store, root_tool, query, active_ws, &stdin_payload);
}

fn handle_raw_tool_invoke(
    stream: TcpStream,
    store: &WasmToolStore,
    tool: &str,
    query: &BTreeMap<String, String>,
    _active_ws: Option<&Path>,
    stdin_bytes: &[u8],
) {
    if let Err(e) = validate_tool_name(tool) {
        let _ = write_http_response(
            stream,
            400,
            "application/json",
            &[],
            json!({ "error": e }).to_string().as_bytes(),
        );
        return;
    }
    let version = match store.inspect_tool(tool) {
        Ok(i) => i.entry.version,
        Err(e) => {
            let _ = write_http_response(
                stream,
                404,
                "application/json",
                &[],
                json!({ "error": e }).to_string().as_bytes(),
            );
            return;
        }
    };
    let hw_bus = query
        .get("hw")
        .or_else(|| query.get("path"))
        .map(String::as_str)
        .filter(|s| is_hw_bus_spec(s))
        .map(open_linux_hw_bus);

    let out = match store.invoke_tool_with_options(
        tool,
        &[],
        stdin_bytes,
        askel_runtime::sandbox::WasmResourceLimits::compute(),
        hw_bus,
    ) {
        Ok(o) => o,
        Err(e) => {
            let _ = write_http_response(
                stream,
                500,
                "application/json",
                &[],
                json!({ "error": e }).to_string().as_bytes(),
            );
            return;
        }
    };
    if !out.ok {
        let _ = write_http_response(
            stream,
            500,
            "application/json",
            &[],
            json!({
                "error": format!("WASIp2 trap={:?} stderr={}", out.trap, out.stderr.trim()),
                "sha256": out.sha256,
                "version": version,
                "exec_us": out.exec_us,
                "fuel_used": out.fuel_used,
            })
            .to_string()
            .as_bytes(),
        );
        return;
    }

    let mut headers = vec![
        ("X-Wasm-Tool", tool.to_string()),
        ("X-Wasm-Version", version.to_string()),
        ("X-Wasm-Sha256", out.sha256.clone()),
        ("X-Wasm-Exec-Us", format!("{:.1}", out.exec_us)),
        ("X-Wasm-Fuel", out.fuel_used.to_string()),
    ];

    // 1. Netpbm P6 -> PNG (or raw P6 when `?raw=1`)
    if let Some(ppm) = parse_ppm_p6(&out.stdout_bytes) {
        headers.push(("X-Frame-Width", ppm.width.to_string()));
        headers.push(("X-Frame-Height", ppm.height.to_string()));
        if query.get("raw").map(String::as_str) == Some("1") {
            let _ = write_http_response(
                stream,
                200,
                "image/x-portable-pixmap",
                &headers,
                &out.stdout_bytes,
            );
        } else if let Ok(png) = encode_rgb_png(ppm.width, ppm.height, ppm.rgb) {
            let _ = write_http_response(stream, 200, "image/png", &headers, &png);
        } else {
            let _ = write_http_response(
                stream,
                500,
                "application/json",
                &headers,
                b"{\"error\":\"failed to encode P6 to PNG\"}",
            );
        }
        return;
    }

    let trimmed = out.stdout.trim_start();
    let lower_head: String = trimmed.chars().take(32).collect::<String>().to_ascii_lowercase();
    let content_type = if lower_head.starts_with("<!doctype html") || lower_head.starts_with("<html") {
        "text/html; charset=utf-8"
    } else if lower_head.starts_with("<svg") {
        "image/svg+xml; charset=utf-8"
    } else if (trimmed.starts_with('{') || trimmed.starts_with('['))
        && serde_json::from_str::<Value>(out.stdout.trim()).is_ok()
    {
        "application/json"
    } else {
        "text/plain; charset=utf-8"
    };

    let _ = write_http_response(stream, 200, content_type, &headers, &out.stdout_bytes);
}

fn render_index_html(store: &WasmToolStore) -> String {
    let tools = store.list_tools().unwrap_or_default();
    let lang = crate::i18n::active_locale();
    let dir = crate::i18n::html_dir();
    let open_lbl = html_escape(crate::i18n::tr("ui_link_open"));
    let stream_lbl = html_escape(crate::i18n::tr("ui_link_stream"));
    let heading = html_escape(crate::i18n::tr("ui_index_heading"));
    let subtitle = html_escape(crate::i18n::tr("ui_index_subtitle"));
    let col_tool = html_escape(crate::i18n::tr("ui_col_tool"));
    let col_ver = html_escape(crate::i18n::tr("ui_col_ver"));
    let col_sha = html_escape(crate::i18n::tr("ui_col_sha256"));
    let col_size = html_escape(crate::i18n::tr("ui_col_size"));
    let col_tests = html_escape(crate::i18n::tr("ui_col_tests"));
    let col_desc = html_escape(crate::i18n::tr("ui_col_description"));
    let col_surf = html_escape(crate::i18n::tr("ui_col_surface"));
    let mut rows = String::new();
    for t in tools {
        let name_e = html_escape(&t.name);
        let desc_e = html_escape(&t.description);
        let short = html_escape(&t.sha256[..t.sha256.len().min(12)]);
        rows.push_str(&format!(
            "<tr><td><a href=\"/ui/{name_e}\"><b>{name_e}</b></a></td><td>v{}</td><td><code>{short}</code></td><td>{} B</td><td>{}</td><td>{desc_e}</td><td><a href=\"/ui/{name_e}\">{open_lbl}</a> · <a href=\"/stream/{name_e}\">{stream_lbl}</a></td></tr>",
            t.version,
            t.byte_len,
            t.test_cases.len()
        ));
    }
    format!(
        "<!doctype html><html lang=\"{lang}\" dir=\"{dir}\"><head><meta charset=\"utf-8\"><title>{heading}</title>\
<style>body{{margin:24px;background:#0b0e11;color:#d8dee9;font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}}\
a{{color:#88c0d0;text-decoration:none}}a:hover{{text-decoration:underline}}\
table{{border-collapse:collapse;width:100%;margin-top:14px}}th,td{{border-bottom:1px solid #1e242c;padding:7px 10px;text-align:start}}\
th{{color:#81a1c1;font-weight:600}}code{{color:#a3be8c}}</style></head><body>\
<div><b>{heading}</b> <span style=\"color:#6c7686\">{subtitle}</span></div>\
<table><thead><tr><th>{col_tool}</th><th>{col_ver}</th><th>{col_sha}</th><th>{col_size}</th><th>{col_tests}</th><th>{col_desc}</th><th>{col_surf}</th></tr></thead>\
<tbody>{rows}</tbody></table></body></html>"
    )
}

fn render_shell_html(tool: &str, rel_path: &str) -> String {
    let tool_json = serde_json::to_string(tool).unwrap_or_else(|_| "\"\"".into());
    let path_json = serde_json::to_string(rel_path).unwrap_or_else(|_| "\"\"".into());
    let title_e = html_escape(tool);
    let lang = crate::i18n::active_locale();
    let dir = crate::i18n::html_dir();
    let back_lbl = html_escape(crate::i18n::tr("ui_back_tools"));
    let init_lbl = html_escape(crate::i18n::tr("ui_initializing"));
    let live_stream_json = serde_json::to_string(crate::i18n::tr("ui_live_stream_label"))
        .unwrap_or_else(|_| "\"live multipart PNG stream:\"".into());
    let action_json = serde_json::to_string(crate::i18n::tr("ui_action_default"))
        .unwrap_or_else(|_| "\"Action\"".into());
    let raw_ph_json = serde_json::to_string(crate::i18n::tr("ui_raw_placeholder"))
        .unwrap_or_else(|_| "\"Optional raw stdin or filter…\"".into());
    let run_btn_json = serde_json::to_string(crate::i18n::tr("ui_run_button"))
        .unwrap_or_else(|_| "\"Run WASIp2 tool\"".into());

    format!(
        r##"<!doctype html>
<html lang="{lang}" dir="{dir}">
<head>
<meta charset="utf-8">
<title>askel · {title_e}</title>
<style>
  :root {{
    --bg: #0b0e11; --panel: #12171d; --border: #222a35;
    --fg: #d8dee9; --muted: #7b8898; --accent: #88c0d0; --ok: #a3be8c; --err: #bf616a;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--fg); font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
  header {{ display: flex; align-items: center; justify-content: space-between; padding: 9px 16px; border-bottom: 1px solid var(--border); background: var(--panel); }}
  header a {{ color: var(--muted); text-decoration: none; margin-right: 10px; }}
  header a:hover {{ color: var(--accent); }}
  .meta {{ color: var(--muted); font-size: 12px; }}
  .badge {{ color: var(--ok); margin-left: 8px; }}
  main {{ max-width: 1080px; margin: 18px auto; padding: 0 16px 32px; }}
  .title {{ font-size: 16px; font-weight: 600; margin-bottom: 12px; color: #eceff4; }}
  .grid {{ display: flex; flex-direction: column; gap: 10px; }}
  .row {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 4px; padding: 10px 12px; min-width: 140px; }}
  .metric-lbl {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .metric-val {{ font-size: 18px; font-weight: 600; color: var(--accent); margin-top: 2px; }}
  button {{ background: #19222c; color: var(--fg); border: 1px solid #2e3b4a; border-radius: 4px; padding: 6px 12px; font: inherit; cursor: pointer; }}
  button:hover {{ border-color: var(--accent); color: #fff; }}
  input[type="text"], input[type="number"], select, textarea {{ background: #0e1318; color: var(--fg); border: 1px solid var(--border); border-radius: 4px; padding: 6px 8px; font: inherit; }}
  input[type="range"] {{ accent-color: var(--accent); width: 220px; vertical-align: middle; }}
  table {{ border-collapse: collapse; width: 100%; background: var(--panel); border: 1px solid var(--border); }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 6px 10px; text-align: left; }}
  th {{ color: var(--accent); }}
  pre {{ background: var(--panel); border: 1px solid var(--border); border-radius: 4px; padding: 10px; overflow-x: auto; margin: 0; }}
  .svg-box {{ background: var(--panel); border: 1px solid var(--border); border-radius: 4px; padding: 10px; overflow: auto; }}
  canvas#ppm {{ background: #000; border: 1px solid var(--border); border-radius: 4px; image-rendering: pixelated; max-width: 100%; cursor: crosshair; }}
  iframe#custom {{ width: 100%; height: 78vh; border: 1px solid var(--border); border-radius: 4px; background: #0b0e11; }}
  .err {{ color: var(--err); border-color: var(--err); }}
</style>
</head>
<body>
<header>
  <div><a href="/">{back_lbl}</a><b id="h-name"></b><span class="badge" id="h-ver"></span></div>
  <div class="meta" id="h-telemetry">{init_lbl}</div>
</header>
<main>
  <div id="err-box" class="card err" style="display:none;margin-bottom:12px"></div>
  <div id="surface"></div>
</main>
<script>
const TOOL = {tool_json};
const REL_PATH = {path_json};
const QS = REL_PATH ? ('?path=' + encodeURIComponent(REL_PATH)) : '';

let curState = {{}};
let curSha = '';
let tickTimer = null;
let frameIdx = 0;
let inFlight = false;
let pointer = {{ x: 0, y: 0, down: false }};
let keysDown = {{}};
let rawInputVal = '';
let activeHtmlSha = '';

document.getElementById('h-name').textContent = TOOL + (REL_PATH ? (' · ' + REL_PATH) : '');

function setLoopFps(fps) {{
  if (tickTimer) {{ clearInterval(tickTimer); tickTimer = null; }}
  const n = Number(fps || 0);
  if (n > 0) {{
    const ms = Math.max(16, Math.round(1000 / Math.min(60, n)));
    tickTimer = setInterval(() => {{
      if (!inFlight) step({{ type: 'tick', frame: ++frameIdx, dt: ms / 1000, pointer, keys: Object.keys(keysDown) }});
    }}, ms);
  }}
}}

async function step(eventObj) {{
  inFlight = true;
  try {{
    const res = await fetch('/api/step/' + encodeURIComponent(TOOL) + QS, {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ state: curState, event: eventObj }})
    }});
    const errBox = document.getElementById('err-box');
    const modeHdr = res.headers.get('X-Ui-Mode');
    if (modeHdr === 'ppm') {{
      errBox.style.display = 'none';
      const w = Number(res.headers.get('X-Frame-Width') || 320);
      const h = Number(res.headers.get('X-Frame-Height') || 240);
      const fps = Number(res.headers.get('X-Ui-Fps') || 30);
      const stRaw = res.headers.get('X-Ui-State') || '{{}}';
      try {{ curState = JSON.parse(stRaw); }} catch (_) {{}}
      curSha = res.headers.get('X-Wasm-Sha256') || curSha;
      const ver = res.headers.get('X-Wasm-Version') || '1';
      const us = res.headers.get('X-Wasm-Exec-Us') || '0';
      const fuel = res.headers.get('X-Wasm-Fuel') || '0';
      updateHeader(ver, curSha, us, fuel, 'ppm ' + w + 'x' + h);
      const buf = new Uint8Array(await res.arrayBuffer());
      renderPpmCanvas(w, h, buf);
      setLoopFps(fps);
      return;
    }}
    const data = await res.json();
    if (!res.ok || data.error) {{
      errBox.textContent = data.error || ('HTTP ' + res.status);
      errBox.style.display = 'block';
      setLoopFps(0);
      return;
    }}
    errBox.style.display = 'none';
    if (data.state !== undefined) curState = data.state;
    curSha = data.sha256 || curSha;
    updateHeader(data.version || 1, curSha, (data.exec_us || 0).toFixed(1), data.fuel_used || 0, data.mode || 'ui');
    renderJsonSurface(data);
    setLoopFps(data.fps || 0);
  }} catch (e) {{
    const errBox = document.getElementById('err-box');
    errBox.textContent = String(e);
    errBox.style.display = 'block';
  }} finally {{
    inFlight = false;
  }}
}}

function updateHeader(ver, sha, us, fuel, mode) {{
  document.getElementById('h-ver').textContent = 'v' + ver + ' · ' + String(sha).slice(0, 12);
  document.getElementById('h-telemetry').textContent = mode + ' · ' + us + ' µs · fuel ' + fuel;
}}

function renderPpmCanvas(w, h, rgb) {{
  const surf = document.getElementById('surface');
  let c = document.getElementById('ppm');
  if (!c) {{
    surf.innerHTML = '<div class="grid"><canvas id="ppm"></canvas><div class="meta">' + {live_stream_json} + ' <a style="color:#88c0d0" href="/stream/' + encodeURIComponent(TOOL) + QS + '" target="_blank">/stream/' + TOOL + '</a></div></div>';
    c = document.getElementById('ppm');
    const pos = (ev) => {{
      const r = c.getBoundingClientRect();
      return {{ x: Math.floor((ev.clientX - r.left) * c.width / Math.max(1, r.width)), y: Math.floor((ev.clientY - r.top) * c.height / Math.max(1, r.height)) }};
    }};
    c.addEventListener('pointermove', (ev) => {{ const p = pos(ev); pointer.x = p.x; pointer.y = p.y; }});
    c.addEventListener('pointerdown', (ev) => {{ const p = pos(ev); pointer = {{ x: p.x, y: p.y, down: true }}; step({{ type: 'pointerdown', x: p.x, y: p.y }}); }});
    c.addEventListener('pointerup', (ev) => {{ pointer.down = false; }});
    window.onkeydown = (ev) => {{ keysDown[ev.key] = true; }};
    window.onkeyup = (ev) => {{ delete keysDown[ev.key]; }};
  }}
  if (c.width !== w || c.height !== h) {{ c.width = w; c.height = h; c.style.width = Math.min(960, w * 2) + 'px'; }}
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(w, h);
  const dst = img.data;
  for (let i = 0, j = 0; i + 2 < rgb.length; i += 3, j += 4) {{
    dst[j] = rgb[i]; dst[j + 1] = rgb[i + 1]; dst[j + 2] = rgb[i + 2]; dst[j + 3] = 255;
  }}
  ctx.putImageData(img, 0, 0);
}}

function buildWidget(w) {{
  if (!w || typeof w !== 'object') return document.createTextNode('');
  const kind = w.kind || w.type || 'text';
  if (kind === 'row') {{
    const d = document.createElement('div'); d.className = 'row';
    (w.items || w.children || []).forEach(ch => d.appendChild(buildWidget(ch)));
    return d;
  }}
  if (kind === 'metric' || kind === 'kv') {{
    const d = document.createElement('div'); d.className = 'card';
    const l = document.createElement('div'); l.className = 'metric-lbl'; l.textContent = w.label || w.key || '';
    const v = document.createElement('div'); v.className = 'metric-val'; v.textContent = String(w.value ?? '');
    d.append(l, v); return d;
  }}
  if (kind === 'button') {{
    const b = document.createElement('button');
    b.textContent = w.label || w.id || {action_json};
    b.onclick = () => step({{ type: 'click', id: w.id || w.label, value: w.value ?? null }});
    return b;
  }}
  if (kind === 'slider') {{
    const d = document.createElement('div'); d.className = 'card row';
    const lbl = document.createElement('span'); lbl.textContent = (w.label || w.id || '') + ': ';
    const valSpan = document.createElement('b'); valSpan.textContent = String(w.value ?? 0);
    const inp = document.createElement('input'); inp.type = 'range';
    inp.min = w.min ?? 0; inp.max = w.max ?? 100; inp.step = w.step ?? 1; inp.value = w.value ?? 0;
    inp.oninput = () => {{ valSpan.textContent = inp.value; }};
    inp.onchange = () => step({{ type: 'change', id: w.id, value: Number(inp.value) }});
    d.append(lbl, inp, valSpan); return d;
  }}
  if (kind === 'input') {{
    const d = document.createElement('div'); d.className = 'card row';
    const lbl = document.createElement('span'); lbl.textContent = (w.label || w.id || '') + ': ';
    const inp = document.createElement('input'); inp.type = 'text'; inp.value = w.value ?? '';
    inp.onchange = () => step({{ type: 'change', id: w.id, value: inp.value }});
    d.append(lbl, inp); return d;
  }}
  if (kind === 'toggle') {{
    const d = document.createElement('label'); d.className = 'card row';
    const inp = document.createElement('input'); inp.type = 'checkbox'; inp.checked = Boolean(w.value);
    inp.onchange = () => step({{ type: 'change', id: w.id, value: inp.checked }});
    const sp = document.createElement('span'); sp.textContent = w.label || w.id || '';
    d.append(inp, sp); return d;
  }}
  if (kind === 'select') {{
    const d = document.createElement('div'); d.className = 'card row';
    const lbl = document.createElement('span'); lbl.textContent = (w.label || w.id || '') + ': ';
    const sel = document.createElement('select');
    (w.options || []).forEach(opt => {{
      const o = document.createElement('option'); o.value = String(opt); o.textContent = String(opt);
      if (String(opt) === String(w.value)) o.selected = true;
      sel.appendChild(o);
    }});
    sel.onchange = () => step({{ type: 'change', id: w.id, value: sel.value }});
    d.append(lbl, sel); return d;
  }}
  if (kind === 'table') {{
    const t = document.createElement('table');
    if (Array.isArray(w.headers)) {{
      const tr = document.createElement('tr');
      w.headers.forEach(h => {{ const th = document.createElement('th'); th.textContent = String(h); tr.appendChild(th); }});
      const thead = document.createElement('thead'); thead.appendChild(tr); t.appendChild(thead);
    }}
    const tb = document.createElement('tbody');
    (w.rows || []).forEach(r => {{
      const tr = document.createElement('tr');
      (Array.isArray(r) ? r : [r]).forEach(cell => {{ const td = document.createElement('td'); td.textContent = String(cell); tr.appendChild(td); }});
      tb.appendChild(tr);
    }});
    t.appendChild(tb); return t;
  }}
  if (kind === 'plot' || kind === 'sparkline') {{
    const pts = (w.values || w.points || []).map(Number).filter(Number.isFinite);
    const d = document.createElement('div'); d.className = 'svg-box';
    if (w.label) {{ const cap = document.createElement('div'); cap.className = 'metric-lbl'; cap.textContent = w.label; d.appendChild(cap); }}
    if (pts.length > 1) {{
      const W = 680, H = 150, min = Math.min(...pts), max = Math.max(...pts), span = (max - min) || 1;
      const poly = pts.map((v, idx) => {{
        const x = (idx / (pts.length - 1)) * (W - 16) + 8;
        const y = H - 12 - ((v - min) / span) * (H - 24);
        return x.toFixed(1) + ',' + y.toFixed(1);
      }}).join(' ');
      d.insertAdjacentHTML('beforeend', `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}"><polyline fill="none" stroke="#88c0d0" stroke-width="2" points="${{poly}}"/></svg><div class="meta">min=${{min.toFixed(3)}} · max=${{max.toFixed(3)}} · n=${{pts.length}}</div>`);
    }}
    return d;
  }}
  if (kind === 'code' || kind === 'pre') {{
    const p = document.createElement('pre'); p.textContent = w.text || w.value || ''; return p;
  }}
  const p = document.createElement('div'); p.textContent = w.text || w.value || ''; return p;
}}

function wireSvgEvents(box) {{
  box.querySelectorAll('[data-event]').forEach(el => {{
    el.style.cursor = 'pointer';
    el.onclick = (ev) => {{
      ev.stopPropagation();
      step({{ type: 'click', id: el.getAttribute('data-event'), value: el.getAttribute('data-value') }});
    }};
  }});
}}

function renderJsonSurface(data) {{
  const surf = document.getElementById('surface');
  if (data.mode === 'html' && typeof data.html === 'string') {{
    const key = (data.sha256 || '') + ':' + data.html.length;
    if (activeHtmlSha !== key) {{
      activeHtmlSha = key;
      const bridge = `<script>window.askel={{step:(event,tool)=>new Promise((res,rej)=>{{const id=Math.random().toString(36).slice(2);const h=(e)=>{{if(e.data&&e.data.__askelReply===id){{window.removeEventListener('message',h);e.data.error?rej(new Error(e.data.error)):res(e.data.payload);}}}};window.addEventListener('message',h);parent.postMessage({{__askelStep:id,tool,event}},'*');}})}};<\/script>`;
      surf.innerHTML = '<iframe id="custom" sandbox="allow-scripts"></iframe>';
      document.getElementById('custom').srcdoc = bridge + data.html;
    }}
    return;
  }}
  activeHtmlSha = '';
  surf.innerHTML = '';
  if (data.title) {{
    const t = document.createElement('div'); t.className = 'title'; t.textContent = data.title; surf.appendChild(t);
  }}
  const grid = document.createElement('div'); grid.className = 'grid';
  if (Array.isArray(data.ui)) {{
    data.ui.forEach(w => grid.appendChild(buildWidget(w)));
  }}
  if (typeof data.svg === 'string' && data.svg.trim().startsWith('<svg')) {{
    const box = document.createElement('div'); box.className = 'svg-box';
    box.innerHTML = data.svg;
    wireSvgEvents(box);
    grid.appendChild(box);
  }}
  if (data.mode === 'raw') {{
    const row = document.createElement('div'); row.className = 'row';
    const ta = document.createElement('textarea'); ta.rows = 3; ta.style.width = '520px'; ta.placeholder = {raw_ph_json}; ta.value = rawInputVal;
    ta.oninput = () => {{ rawInputVal = ta.value; }};
    const btn = document.createElement('button'); btn.textContent = {run_btn_json};
    btn.onclick = async () => {{
      const res = await fetch('/api/step/' + encodeURIComponent(TOOL) + QS, {{ method: 'POST', body: rawInputVal }});
      const out = await res.json();
      renderJsonSurface(out);
    }};
    row.append(ta, btn); grid.appendChild(row);
    const pre = document.createElement('pre'); pre.textContent = data.raw || ''; grid.appendChild(pre);
  }}
  surf.appendChild(grid);
}}

window.addEventListener('message', async (ev) => {{
  const d = ev.data;
  if (!d || !d.__askelStep) return;
  const targetTool = d.tool || TOOL;
  try {{
    const r = await fetch('/api/step/' + encodeURIComponent(targetTool) + QS, {{
      method: 'POST', headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ state: curState, event: d.event }})
    }});
    const payload = await r.json();
    if (payload && payload.state !== undefined && targetTool === TOOL) curState = payload.state;
    ev.source.postMessage({{ __askelReply: d.__askelStep, payload }}, '*');
  }} catch (err) {{
    ev.source.postMessage({{ __askelReply: d.__askelStep, error: String(err) }}, '*');
  }}
}});

setInterval(async () => {{
  try {{
    const r = await fetch('/api/meta/' + encodeURIComponent(TOOL));
    if (!r.ok) return;
    const m = await r.json();
    if (curSha && m.sha256 && m.sha256 !== curSha && !inFlight) {{
      curSha = m.sha256;
      activeHtmlSha = '';
      step({{ type: 'hot_reload' }});
    }}
  }} catch (_) {{}}
}}, 1000);

step({{ type: 'init' }});
</script>
</body>
</html>"##
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::AtomicU64;

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!(
            "crucible-v43-ui-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn http_raw_request(addr: SocketAddr, req: &str) -> Vec<u8> {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut out = Vec::new();
        let _ = s.read_to_end(&mut out);
        out
    }

    #[test]
    fn ppm_p6_parser_extracts_state_fps_and_rgb() {
        let mut buf = b"P6\n# state: {\"x\":7}\n# fps: 24\n2 2\n255\n".to_vec();
        buf.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);
        let f = parse_ppm_p6(&buf).expect("valid P6");
        assert_eq!(f.width, 2);
        assert_eq!(f.height, 2);
        assert_eq!(f.state_json.as_deref(), Some("{\"x\":7}"));
        assert_eq!(f.fps, Some(24));
        assert_eq!(f.rgb.len(), 12);
        assert_eq!(&f.rgb[0..3], &[255, 0, 0]);
    }

    #[test]
    fn loopback_policy_declarative_step_and_multipart_png_stream() {
        let dir = temp_dir("srv");
        let store = Arc::new(WasmToolStore::open(dir.join("tools")).unwrap());

        // Non-loopback bind must be rejected fail-closed!
        let bad_bind = WasmUiServer::start(Arc::clone(&store), None, "0.0.0.0:18799");
        assert!(bad_bind.is_err());

        // Forge a tiny P6 pixel animation tool whose color advances with `frame` / `state`
        let ppm_src = r#"
use std::io::{self, Read, Write};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let mut n: u32 = 0;
    if let Some(idx) = s.find("\"n\":") {
        let digits: String = s[idx + 4..].chars().skip_while(|c| c.is_whitespace()).take_while(|c| c.is_ascii_digit()).collect();
        n = digits.parse().unwrap_or(0);
    }
    let next_n = n + 1;
    let mut out = Vec::with_capacity(64 + 16 * 16 * 3);
    let hdr = format!("P6\n# state: {{\"n\":{next_n}}}\n# fps: 30\n16 16\n255\n");
    out.extend_from_slice(hdr.as_bytes());
    for y in 0..16u8 {
        for x in 0..16u8 {
            out.push(x.wrapping_mul(16).wrapping_add(next_n as u8));
            out.push(y.wrapping_mul(16));
            out.push(0x80u8.wrapping_add(next_n as u8)); // > 0x7f exercises raw binary stdout!
        }
    }
    let _ = io::stdout().write_all(&out);
}
"#;
        store
            .forge_tool("pixel_pulse", "16x16 P6 test stream", ppm_src, "{}", "P6\n")
            .expect("forge pixel_pulse");

        let mut srv = WasmUiServer::start(Arc::clone(&store), None, "127.0.0.1:0").unwrap();
        let addr = srv.local_addr();

        // 1. Host header spoofing -> 403
        let spoof = http_raw_request(
            addr,
            "GET / HTTP/1.1\r\nHost: attacker.evil\r\nConnection: close\r\n\r\n",
        );
        assert!(String::from_utf8_lossy(&spoof).starts_with("HTTP/1.1 403"));

        // 2. Cross-origin POST -> 403
        let csrf = http_raw_request(
            addr,
            "POST /api/step/pixel_pulse HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nContent-Length: 2\r\n\r\n{}",
        );
        assert!(String::from_utf8_lossy(&csrf).starts_with("HTTP/1.1 403"));

        // 3. Valid binary P6 step preserves >= 0x80 bytes without UTF-8 replacement!
        let step_resp = http_raw_request(
            addr,
            "POST /api/step/pixel_pulse HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}",
        );
        let sep = step_resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap();
        let hdr_s = String::from_utf8_lossy(&step_resp[..sep]);
        assert!(hdr_s.contains("HTTP/1.1 200 OK"));
        assert!(hdr_s.contains("X-Ui-Mode: ppm"));
        assert!(hdr_s.contains("X-Ui-State: {\"n\":1}"));
        let rgb_body = &step_resp[sep + 4..];
        assert_eq!(rgb_body.len(), 16 * 16 * 3);
        assert_eq!(rgb_body[2], 0x81); // Exact high-bit byte preserved!

        // 4. Live `GET /stream/pixel_pulse?frames=3&fps=60` emits 3 valid PNG frames in multipart video stream!
        let stream_resp = http_raw_request(
            addr,
            "GET /stream/pixel_pulse?frames=3&fps=60 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        );
        let png_sig = [0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let png_count = stream_resp.windows(8).filter(|w| *w == png_sig).count();
        assert_eq!(png_count, 3, "expected 3 PNG frames in multipart stream");
        let stream_txt = String::from_utf8_lossy(&stream_resp);
        assert!(stream_txt.contains("multipart/x-mixed-replace; boundary=askelframe"));
        assert!(stream_txt.contains("X-Frame-Index: 2"));

        srv.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn raw_root_wasip2_ui_serves_zero_rust_chrome_and_exposes_topology_dag() {
        let dir = temp_dir("raw-root-dag");
        let store = Arc::new(WasmToolStore::open(dir.join("tools")).unwrap());

        let (lp_wasm, _) =
            crate::wasm_prelude_forge::compile_zero_rustc_wasip2("stream: in=csv out=csv => 0.5*x + 0.5*y_prev")
                .unwrap();
        store
            .import_wasm_bytes_with_source(
                "lp_half",
                "[csv -> csv] Simple lowpass",
                &lp_wasm,
                Some("stream: in=csv out=csv => 0.5*x + 0.5*y_prev"),
                &[],
            )
            .unwrap();

        let (pipe_wasm, _) = crate::wasm_prelude_forge::compile_zero_rustc_wasip2(
            "pipe: tone_pcm |> pcm_samples |> lp_half |> plot_svg |> svg_render",
        )
        .unwrap();
        store
            .import_wasm_bytes_with_source(
                "scope_p6",
                "[utf8 -> p6] Composed tone oscilloscope",
                &pipe_wasm,
                Some("pipe: tone_pcm |> pcm_samples |> lp_half |> plot_svg |> svg_render"),
                &[],
            )
            .unwrap();

        let ui_src = r#"
fn main() {
    print!("<!doctype html><html><body><h1>PURE_WASM_ROOT_UI</h1><img src=\"/api/run/scope_p6?input=440,8,0.8\"></body></html>");
}
"#;
        store
            .forge_tool(
                "self_ui",
                "[json -> html] Self-forged WASIp2 UI",
                ui_src,
                "{}",
                "PURE_WASM_ROOT_UI",
            )
            .unwrap();

        let mut srv =
            WasmUiServer::start_with_root(Arc::clone(&store), None, "127.0.0.1:0", Some("self_ui".into()))
                .unwrap();
        let addr = srv.local_addr();

        // 1. GET / serves the exact bytes of `self_ui.wasm` with ZERO Rust wrapper HTML!
        let root_resp = http_raw_request(addr, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        let sep = root_resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let root_hdr = String::from_utf8_lossy(&root_resp[..sep]);
        let root_body = String::from_utf8_lossy(&root_resp[sep + 4..]);
        assert!(root_hdr.contains("HTTP/1.1 200 OK"));
        assert!(root_hdr.contains("Content-Type: text/html; charset=utf-8"));
        assert!(root_hdr.contains("X-Wasm-Tool: self_ui"));
        assert_eq!(
            root_body,
            "<!doctype html><html><body><h1>PURE_WASM_ROOT_UI</h1><img src=\"/api/run/scope_p6?input=440,8,0.8\"></body></html>"
        );

        // 2. GET /api/tools exposes the full topology graph including `lp_half` and `scope_p6` edges!
        let topo_resp = http_raw_request(addr, "GET /api/tools HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        let tsep = topo_resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let topo_json: Value = serde_json::from_slice(&topo_resp[tsep + 4..]).unwrap();
        assert_eq!(topo_json["root_tool"], "self_ui");
        assert!(topo_json["custom_count"].as_u64().unwrap() >= 3);
        assert!(topo_json["edge_count"].as_u64().unwrap() >= 5);

        // 3. GET /api/run/scope_p6?input=440,8,0.8 executes the 5-stage WASIp2 pipeline and returns PNG!
        let run_resp = http_raw_request(
            addr,
            "GET /api/run/scope_p6?input=440,8,0.8 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        );
        let rsep = run_resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let run_hdr = String::from_utf8_lossy(&run_resp[..rsep]);
        let run_body = &run_resp[rsep + 4..];
        assert!(run_hdr.contains("Content-Type: image/png"));
        assert_eq!(&run_body[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

        srv.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }
}
