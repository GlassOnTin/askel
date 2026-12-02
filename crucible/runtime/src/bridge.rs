//! Uniform Environment Bridge Registry (`list_bridges`) and pure-Rust Streamable HTTP MCP client
//! (`VISION.md` §5: zero Python, zero mocked bridges).

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use crucible_trajectories::json::{parse_json, Json};

use crate::consent::ConsentTier;

/// Compiled, non-overridable banking/payment/auth origin deny-list (`VISION.md` §5, V18 Deliverable 3).
/// Authenticated banking sessions and hardware 2FA stay strictly on Plane A (normal Linux browser).
/// Neither model output, Tier 3 standing policies, nor Tier 4 approval tokens can override this list.
pub const HARD_BLOCKED_BANKING_ORIGINS: &[&str] = &[
    "chase.com",
    "bankofamerica.com",
    "wellsfargo.com",
    "barclays.co.uk",
    "hsbc.com",
    "commbank.com.au",
    "anz.com",
    "westpac.com.au",
    "nab.com.au",
    "paypal.com",
    "wise.com",
    "stripe.com",
];

/// Pure-Rust RFC 3492 Punycode decoder for `xn--` IDNA labels so punycode-encoded banking origins
/// cannot bypass the deny-list.
fn decode_punycode_label(input: &str) -> Result<String, String> {
    const BASE: u32 = 36;
    const TMIN: u32 = 1;
    const TMAX: u32 = 26;
    const SKEW: u32 = 38;
    const DAMP: u32 = 700;
    const INITIAL_BIAS: u32 = 72;
    const INITIAL_N: u32 = 128;

    let mut output: Vec<char> = Vec::new();
    let (basic, rest) = match input.rfind('-') {
        Some(pos) => (&input[..pos], &input[pos + 1..]),
        None => ("", input),
    };
    for c in basic.chars() {
        if !c.is_ascii() {
            return Err("non-ASCII basic character in punycode".into());
        }
        output.push(c.to_ascii_lowercase());
    }

    let mut n: u32 = INITIAL_N;
    let mut i: u32 = 0;
    let mut bias: u32 = INITIAL_BIAS;
    let bytes = rest.as_bytes();
    let mut idx = 0usize;

    while idx < bytes.len() {
        let old_i = i;
        let mut w: u32 = 1;
        let mut k: u32 = BASE;
        loop {
            if idx >= bytes.len() {
                return Err("truncated punycode label".into());
            }
            let b = bytes[idx];
            idx += 1;
            let digit: u32 = match b {
                b'a'..=b'z' => (b - b'a') as u32,
                b'A'..=b'Z' => (b - b'A') as u32,
                b'0'..=b'9' => (b - b'0') as u32 + 26,
                _ => return Err("invalid punycode digit".into()),
            };
            i = i
                .checked_add(digit.checked_mul(w).ok_or("punycode overflow")?)
                .ok_or("punycode overflow")?;
            let t = if k <= bias {
                TMIN
            } else if k >= bias + TMAX {
                TMAX
            } else {
                k - bias
            };
            if digit < t {
                break;
            }
            w = w.checked_mul(BASE - t).ok_or("punycode overflow")?;
            k += BASE;
        }
        let out_len = (output.len() as u32) + 1;
        let mut delta = if old_i == 0 {
            (i - old_i) / DAMP
        } else {
            (i - old_i) >> 1
        };
        delta += delta / out_len;
        let mut k_a = 0u32;
        while delta > ((BASE - TMIN) * TMAX) / 2 {
            delta /= BASE - TMIN;
            k_a += BASE;
        }
        bias = k_a + ((BASE - TMIN + 1) * delta) / (delta + SKEW);
        n = n.checked_add(i / out_len).ok_or("punycode overflow")?;
        i %= out_len;
        let ch = char::from_u32(n).ok_or("invalid unicode scalar in punycode")?;
        output.insert(i as usize, ch);
        i += 1;
    }

    Ok(output.into_iter().collect())
}

fn fold_confusable_char(c: char) -> char {
    // Normalize Unicode fullwidth ASCII (U+FF01..U+FF5E) and IDNA label dots
    match c {
        '\u{3002}' | '\u{FF0E}' | '\u{FF61}' => '.',
        '\u{FF01}'..='\u{FF5E}' => {
            char::from_u32((c as u32) - 0xFEE0).unwrap_or(c).to_ascii_lowercase()
        }
        // Common Cyrillic homoglyphs used in IDN spoofing
        '\u{0430}' => 'a',
        '\u{0441}' => 'c',
        '\u{0435}' => 'e',
        '\u{0456}' => 'i',
        '\u{043E}' => 'o',
        '\u{0440}' => 'p',
        '\u{0455}' => 's',
        '\u{0445}' => 'x',
        other => other.to_ascii_lowercase(),
    }
}

/// Normalize a URL's origin host (case, port, userinfo, trailing FQDN dot, IDNA dots, and
/// RFC 3492 `xn--` punycode labels).
pub fn normalize_url_host(url: &str) -> Result<String, String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err("empty URL".into());
    }
    let after_scheme = match trimmed.find("://") {
        Some(pos) => &trimmed[pos + 3..],
        None => trimmed,
    };
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    let host_port = match authority.rsplit_once('@') {
        Some((_, hp)) => hp,
        None => authority,
    };
    let raw_host = if host_port.starts_with('[') {
        host_port
            .split(']')
            .next()
            .unwrap_or("")
            .trim_start_matches('[')
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    if raw_host.is_empty() {
        return Err(format!("missing host in URL '{url}'"));
    }

    let folded: String = raw_host.chars().map(fold_confusable_char).collect();
    let trimmed_dots = folded.trim_end_matches('.');
    let mut normalized_labels = Vec::new();
    for label in trimmed_dots.split('.') {
        if label.is_empty() {
            continue;
        }
        if let Some(encoded) = label.strip_prefix("xn--") {
            let decoded = decode_punycode_label(encoded)
                .map(|s| s.chars().map(fold_confusable_char).collect::<String>())
                .unwrap_or_else(|_| label.to_string());
            normalized_labels.push(decoded);
        } else {
            normalized_labels.push(label.to_string());
        }
    }
    if normalized_labels.is_empty() {
        return Err(format!("invalid host in URL '{url}'"));
    }
    Ok(normalized_labels.join("."))
}

/// Hard non-overridable banking-origin guard. Returns `Ok(normalized_host)` if allowed, or
/// `Err("OriginHardBlocked: ...")` if the host matches any blocked banking/payment domain or
/// subdomain (`*.domain`).
pub fn check_origin_allowed(url: &str) -> Result<String, String> {
    let host = normalize_url_host(url)?;
    for &blocked in HARD_BLOCKED_BANKING_ORIGINS {
        if host == blocked || host.ends_with(&format!(".{blocked}")) {
            return Err(format!(
                "OriginHardBlocked: target '{url}' (normalized host '{host}') matches hard-blocked banking/payment origin '{blocked}' (cannot be overridden by model, Tier 3 policy, or Tier 4 token)"
            ));
        }
    }
    Ok(host)
}

#[derive(Debug, Clone)]
pub struct BridgeDescriptor {
    pub id: String,
    pub kind: String,
    pub endpoint: String,
    pub transport: String,
    pub description: String,
    pub consent_tier: ConsentTier,
    pub reachable: bool,
    pub http_status: Option<u16>,
    pub jsonrpc_error_code: Option<i64>,
    pub last_error: Option<String>,
    pub discovered_tools: Option<usize>,
    pub server_name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct BridgeCallResult {
    pub bridge_id: String,
    pub tool_name: String,
    pub session_id: Option<String>,
    pub http_status: u16,
    pub is_error: bool,
    pub elapsed_ms: f64,
    pub text: String,
    pub raw_json: Json,
}

#[derive(Debug)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub body: String,
}

/// Pure-Rust HTTP/1.1 POST/GET client over `TcpStream` supporting `Content-Length`,
/// `Transfer-Encoding: chunked`, and Streamable HTTP `text/event-stream` (`data: ...`) responses.
pub fn http_request(
    method: &str,
    url: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&str>,
    timeout_secs: u64,
) -> Result<HttpResponse, String> {
    let _ = check_origin_allowed(url)?;
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// loopback/LAN endpoints supported, got '{url}'"))?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let mut stream = TcpStream::connect(host_port)
        .map_err(|e| format!("TCP connect to {host_port} failed: {e}"))?;
    let dur = Some(Duration::from_secs(timeout_secs));
    let _ = stream.set_read_timeout(dur);
    let _ = stream.set_write_timeout(dur);

    let payload = body.unwrap_or("");
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\nContent-Length: {}\r\n",
        payload.len()
    );
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");

    stream
        .write_all(req.as_bytes())
        .and_then(|_| stream.write_all(payload.as_bytes()))
        .and_then(|_| stream.flush())
        .map_err(|e| format!("HTTP write to {host_port} failed: {e}"))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| format!("HTTP read status failed: {e}"))?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("malformed HTTP status line: '{}'", status_line.trim()))?;

    let mut headers = BTreeMap::new();
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("HTTP header read failed: {e}"))?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    let body_bytes = if is_chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(cl) = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
    {
        let mut buf = vec![0u8; cl];
        reader
            .read_exact(&mut buf)
            .map_err(|e| format!("HTTP body read ({cl} B) failed: {e}"))?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .read_to_end(&mut buf)
            .map_err(|e| format!("HTTP body read_to_end failed: {e}"))?;
        buf
    };

    let body_str = String::from_utf8_lossy(&body_bytes).to_string();
    Ok(HttpResponse {
        status,
        headers,
        body: body_str,
    })
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader
            .read_line(&mut size_line)
            .map_err(|e| format!("chunk size read failed: {e}"))?;
        if n == 0 {
            break;
        }
        let hex_part = size_line.trim().split(';').next().unwrap_or("0");
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|e| format!("invalid chunk size '{hex_part}': {e}"))?;
        if chunk_len == 0 {
            // Consume trailing CRLF
            let mut tail = String::new();
            let _ = reader.read_line(&mut tail);
            break;
        }
        let mut chunk = vec![0u8; chunk_len];
        reader
            .read_exact(&mut chunk)
            .map_err(|e| format!("chunk payload read ({chunk_len} B) failed: {e}"))?;
        out.extend_from_slice(&chunk);
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf);
    }
    Ok(out)
}

/// Extract JSON-RPC payload from either `application/json` or `text/event-stream` (`data: {...}`).
fn extract_mcp_json_body(resp: &HttpResponse) -> Result<Json, String> {
    let ct = resp
        .headers
        .get("content-type")
        .map(String::as_str)
        .unwrap_or("");
    let trimmed = resp.body.trim();
    if ct.contains("text/event-stream") || trimmed.starts_with("event:") || trimmed.starts_with("data:") {
        let mut last_data = None;
        for line in trimmed.lines() {
            if let Some(d) = line.strip_prefix("data:") {
                let d = d.trim();
                if !d.is_empty() {
                    last_data = Some(d);
                }
            }
        }
        let payload = last_data.ok_or_else(|| "empty SSE response from MCP server".to_string())?;
        parse_json(payload)
    } else {
        parse_json(trimmed)
    }
}

/// Minimal Streamable HTTP MCP client used both by `BridgeRegistry` (calling `fieldsmith-mcp`)
/// and by integration/V8 tests calling `crucible-runtime`'s own Streamable HTTP MCP server.
pub struct StreamableHttpMcpClient {
    pub endpoint: String,
    pub session_id: Option<String>,
    next_id: u64,
}

impl StreamableHttpMcpClient {
    pub fn new(endpoint: &str) -> Self {
        Self {
            endpoint: endpoint.to_string(),
            session_id: None,
            next_id: 1,
        }
    }

    pub fn initialize(&mut self, client_name: &str) -> Result<(String, Option<String>, u16), String> {
        let (server_name, sid, notif_status, _http_status) =
            self.initialize_with_status(client_name, 10)?;
        Ok((server_name, sid, notif_status))
    }

    pub fn initialize_with_status(
        &mut self,
        client_name: &str,
        timeout_secs: u64,
    ) -> Result<(String, Option<String>, u16, u16), String> {
        let id = self.next_id;
        self.next_id += 1;
        let payload = format!(
            r#"{{"jsonrpc":"2.0","id":{id},"method":"initialize","params":{{"protocolVersion":"2025-03-26","capabilities":{{}},"clientInfo":{{"name":"{client_name}","version":"0.1.0"}}}}}}"#
        );
        let resp = http_request(
            "POST",
            &self.endpoint,
            &[
                ("Content-Type", "application/json"),
                ("Accept", "application/json, text/event-stream"),
            ],
            Some(&payload),
            timeout_secs,
        )?;
        if resp.status < 200 || resp.status >= 300 {
            return Err(format!(
                "MCP initialize HTTP {} from {}: {}",
                resp.status, self.endpoint, resp.body
            ));
        }
        if let Some(sid) = resp.headers.get("mcp-session-id") {
            self.session_id = Some(sid.clone());
        }
        let parsed = extract_mcp_json_body(&resp)?;
        if let Some(err_obj) = parsed.as_obj().and_then(|o| o.get("error")).and_then(Json::as_obj) {
            let code = err_obj
                .get("code")
                .and_then(|v| match v {
                    Json::Number(n) => Some(*n as i64),
                    _ => None,
                })
                .unwrap_or(-32000);
            let msg = err_obj
                .get("message")
                .and_then(Json::as_str)
                .unwrap_or("JSON-RPC error");
            return Err(format!("HTTP {} JSON-RPC {}: {}", resp.status, code, msg));
        }
        let server_name = parsed
            .as_obj()
            .and_then(|o| o.get("result"))
            .and_then(Json::as_obj)
            .and_then(|r| r.get("serverInfo"))
            .and_then(Json::as_obj)
            .and_then(|si| si.get("name"))
            .and_then(Json::as_str)
            .unwrap_or("unknown")
            .to_string();

        // Send notifications/initialized (Streamable HTTP servers reply 202 Accepted)
        let notif_status = self.send_notification("notifications/initialized")?;
        Ok((server_name, self.session_id.clone(), notif_status, resp.status))
    }

    pub fn send_notification(&self, method: &str) -> Result<u16, String> {
        let payload = format!(r#"{{"jsonrpc":"2.0","method":"{method}","params":{{}}}}"#);
        let mut hdrs = vec![
            ("Content-Type", "application/json"),
            ("Accept", "application/json, text/event-stream"),
        ];
        if let Some(ref sid) = self.session_id {
            hdrs.push(("Mcp-Session-Id", sid.as_str()));
        }
        let resp = http_request("POST", &self.endpoint, &hdrs, Some(&payload), 10)?;
        Ok(resp.status)
    }

    pub fn list_tools(&mut self) -> Result<Vec<String>, String> {
        let id = self.next_id;
        self.next_id += 1;
        let payload = format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/list","params":{{}}}}"#);
        let mut hdrs = vec![
            ("Content-Type", "application/json"),
            ("Accept", "application/json, text/event-stream"),
        ];
        if let Some(ref sid) = self.session_id {
            hdrs.push(("Mcp-Session-Id", sid.as_str()));
        }
        let resp = http_request("POST", &self.endpoint, &hdrs, Some(&payload), 10)?;
        if resp.status < 200 || resp.status >= 300 {
            return Err(format!("tools/list HTTP {}: {}", resp.status, resp.body));
        }
        let parsed = extract_mcp_json_body(&resp)?;
        let tools = parsed
            .as_obj()
            .and_then(|o| o.get("result"))
            .and_then(Json::as_obj)
            .and_then(|r| r.get("tools"))
            .and_then(Json::as_arr)
            .ok_or_else(|| "tools/list response missing result.tools".to_string())?;
        let mut names = Vec::with_capacity(tools.len());
        for t in tools {
            if let Some(n) = t.as_obj().and_then(|o| o.get("name")).and_then(Json::as_str) {
                names.push(n.to_string());
            }
        }
        Ok(names)
    }

    pub fn call_tool(
        &mut self,
        tool_name: &str,
        arguments: &Json,
    ) -> Result<(u16, bool, String, Json), String> {
        let id = self.next_id;
        self.next_id += 1;
        let mut params = BTreeMap::new();
        params.insert("name".into(), Json::Str(tool_name.to_string()));
        params.insert("arguments".into(), arguments.clone());

        let mut req_obj = BTreeMap::new();
        req_obj.insert("jsonrpc".into(), Json::Str("2.0".into()));
        req_obj.insert("id".into(), Json::Number(id as f64));
        req_obj.insert("method".into(), Json::Str("tools/call".into()));
        req_obj.insert("params".into(), Json::Object(params));
        let payload = Json::Object(req_obj).to_compact_string();

        let mut hdrs = vec![
            ("Content-Type", "application/json"),
            ("Accept", "application/json, text/event-stream"),
        ];
        if let Some(ref sid) = self.session_id {
            hdrs.push(("Mcp-Session-Id", sid.as_str()));
        }
        let resp = http_request("POST", &self.endpoint, &hdrs, Some(&payload), 20)?;
        if resp.status < 200 || resp.status >= 300 {
            return Err(format!("tools/call({tool_name}) HTTP {}: {}", resp.status, resp.body));
        }
        let parsed = extract_mcp_json_body(&resp)?;
        if let Some(err_obj) = parsed.as_obj().and_then(|o| o.get("error")) {
            return Ok((resp.status, true, err_obj.to_compact_string(), parsed));
        }
        let res = parsed
            .as_obj()
            .and_then(|o| o.get("result"))
            .and_then(Json::as_obj)
            .ok_or_else(|| format!("tools/call({tool_name}) missing result: {}", resp.body))?;
        let is_error = res.get("isError").and_then(Json::as_bool).unwrap_or(false);
        let text = res
            .get("content")
            .and_then(Json::as_arr)
            .and_then(|arr| arr.first())
            .and_then(Json::as_obj)
            .and_then(|item| item.get("text"))
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_string();
        Ok((resp.status, is_error, text, parsed))
    }
}

/// Uniform registry of attached external Environment Bridges (`list_bridges`).
pub struct BridgeRegistry {
    bridges: BTreeMap<String, BridgeDescriptor>,
}

impl BridgeRegistry {
    pub fn new() -> Self {
        Self {
            bridges: BTreeMap::new(),
        }
    }

    pub fn register(&mut self, desc: BridgeDescriptor) {
        self.bridges.insert(desc.id.clone(), desc);
    }

    pub fn list(&self) -> Vec<BridgeDescriptor> {
        self.bridges.values().cloned().collect()
    }

    pub fn get(&self, id: &str) -> Option<&BridgeDescriptor> {
        self.bridges.get(id)
    }

    /// Perform a live Streamable HTTP MCP `initialize` + `tools/list` probe on a registered bridge.
    pub fn probe_bridge(&mut self, bridge_id: &str) -> Result<(String, usize), String> {
        let desc = self.probe_bridge_live(bridge_id)?;
        if let (Some(name), Some(cnt)) = (desc.server_name, desc.discovered_tools) {
            Ok((name, cnt))
        } else {
            Err(desc
                .last_error
                .unwrap_or_else(|| format!("bridge '{bridge_id}' unreachable")))
        }
    }

    /// Non-failing live probe of a single bridge: records exact `reachable`, `http_status`,
    /// `jsonrpc_error_code`, `discovered_tools`, `server_name`, and `last_error` without aborting.
    pub fn probe_bridge_live(&mut self, bridge_id: &str) -> Result<BridgeDescriptor, String> {
        let endpoint = self
            .bridges
            .get(bridge_id)
            .ok_or_else(|| format!("bridge '{bridge_id}' is not registered"))?
            .endpoint
            .clone();

        let payload = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"crucible-runtime","version":"0.1.0"}}}"#;
        let probe_res = http_request(
            "POST",
            &endpoint,
            &[
                ("Content-Type", "application/json"),
                ("Accept", "application/json, text/event-stream"),
            ],
            Some(payload),
            3,
        );

        let desc = self.bridges.get_mut(bridge_id).unwrap();
        match probe_res {
            Err(e) => {
                desc.reachable = false;
                desc.http_status = None;
                desc.jsonrpc_error_code = None;
                desc.discovered_tools = None;
                desc.server_name = None;
                desc.last_error = Some(e);
            }
            Ok(resp) => {
                desc.reachable = true;
                desc.http_status = Some(resp.status);
                if resp.status < 200 || resp.status >= 300 {
                    desc.jsonrpc_error_code = None;
                    desc.discovered_tools = None;
                    desc.server_name = None;
                    desc.last_error = Some(format!(
                        "HTTP {}: {}",
                        resp.status,
                        resp.body.trim().chars().take(200).collect::<String>()
                    ));
                } else {
                    match extract_mcp_json_body(&resp) {
                        Err(e) => {
                            desc.jsonrpc_error_code = None;
                            desc.discovered_tools = None;
                            desc.server_name = None;
                            desc.last_error = Some(format!("malformed MCP JSON: {e}"));
                        }
                        Ok(parsed) => {
                            if let Some(err_obj) = parsed
                                .as_obj()
                                .and_then(|o| o.get("error"))
                                .and_then(Json::as_obj)
                            {
                                let code = err_obj.get("code").and_then(|v| match v {
                                    Json::Number(n) => Some(*n as i64),
                                    _ => None,
                                });
                                let msg = err_obj
                                    .get("message")
                                    .and_then(Json::as_str)
                                    .unwrap_or("JSON-RPC error")
                                    .to_string();
                                desc.jsonrpc_error_code = code;
                                desc.discovered_tools = None;
                                desc.server_name = None;
                                desc.last_error = Some(msg);
                            } else {
                                let server_name = parsed
                                    .as_obj()
                                    .and_then(|o| o.get("result"))
                                    .and_then(Json::as_obj)
                                    .and_then(|r| r.get("serverInfo"))
                                    .and_then(Json::as_obj)
                                    .and_then(|si| si.get("name"))
                                    .and_then(Json::as_str)
                                    .unwrap_or("unknown")
                                    .to_string();
                                let mut client = StreamableHttpMcpClient::new(&endpoint);
                                client.session_id = resp.headers.get("mcp-session-id").cloned();
                                client.next_id = 2;
                                let _ = client.send_notification("notifications/initialized");
                                match client.list_tools() {
                                    Ok(tools) => {
                                        desc.jsonrpc_error_code = None;
                                        desc.last_error = None;
                                        desc.server_name = Some(server_name);
                                        desc.discovered_tools = Some(tools.len());
                                    }
                                    Err(e) => {
                                        desc.jsonrpc_error_code = None;
                                        desc.server_name = Some(server_name);
                                        desc.discovered_tools = None;
                                        desc.last_error = Some(e);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(desc.clone())
    }

    /// Live-probe EVERY registered bridge without failing when one bridge is offline or auth-gated.
    pub fn probe_all_live(&mut self) -> Vec<BridgeDescriptor> {
        let ids: Vec<String> = self.bridges.keys().cloned().collect();
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Ok(d) = self.probe_bridge_live(&id) {
                out.push(d);
            }
        }
        out
    }

    /// Execute a real Streamable HTTP MCP `tools/call` across a registered external bridge.
    pub fn call_bridge_tool(
        &mut self,
        bridge_id: &str,
        tool_name: &str,
        arguments: &Json,
    ) -> Result<BridgeCallResult, String> {
        let endpoint = self
            .bridges
            .get(bridge_id)
            .ok_or_else(|| format!("bridge '{bridge_id}' is not registered"))?
            .endpoint
            .clone();
        let t0 = Instant::now();
        let mut client = StreamableHttpMcpClient::new(&endpoint);
        let (server_name, sid, _) = client.initialize("crucible-runtime")?;
        if let Some(desc) = self.bridges.get_mut(bridge_id) {
            desc.server_name = Some(server_name);
        }
        let (http_status, is_error, text, raw_json) = client.call_tool(tool_name, arguments)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(BridgeCallResult {
            bridge_id: bridge_id.to_string(),
            tool_name: tool_name.to_string(),
            session_id: sid,
            http_status,
            is_error,
            elapsed_ms,
            text,
            raw_json,
        })
    }

    /// Gate any outbound URL/browser bridge call against the compiled banking-origin deny-list.
    /// Deliberately ignores Tier 3 standing policies and Tier 4 approval tokens for blocked origins
    /// so no privilege level inside Crucible can ever override the banking boundary.
    pub fn authorize_url_bridge_call(
        &self,
        url: &str,
        _tier3_policy_id: Option<&str>,
        _tier4_approval_token: Option<&str>,
    ) -> Result<String, String> {
        check_origin_allowed(url)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn banking_origin_denylist_blocks_case_port_subdomains_and_punycode() {
        let blocked = [
            "https://online.commbank.com.au/login",
            "https://CHASE.COM:443/transfer",
            "https://api.wise.com/v1/transfers",
            "https://sub.netbank.commbank.com.au./account",
            "https://user@PAYPAL.COM:8443/checkout",
            // Punycode `xn--chse-63d.com` -> `ch\u{0430}se.com` (Cyrillic 'а' homoglyph) -> folds to `chase.com`
            "https://xn--chse-63d.com/login",
        ];
        let reg = BridgeRegistry::new();
        for url in blocked {
            let err = reg
                .authorize_url_bridge_call(url, Some("pol-wildcard"), Some("t4-valid-override"))
                .unwrap_err();
            assert!(
                err.contains("OriginHardBlocked"),
                "expected OriginHardBlocked for {url}, got: {err}"
            );
        }
        assert_eq!(
            reg.authorize_url_bridge_call("http://127.0.0.1:18789/mcp", None, None)
                .unwrap(),
            "127.0.0.1"
        );
        assert_eq!(
            reg.authorize_url_bridge_call("https://docs.rs/wasmtime", None, None)
                .unwrap(),
            "docs.rs"
        );
    }
}

impl Default for BridgeRegistry {
    fn default() -> Self {
        Self::new()
    }
}
