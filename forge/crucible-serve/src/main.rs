//! Resident `125B` `Qwen3.8-Flash-Next` `sm_120` SASS HTTP Server (`crucible-serve`, V18 Deliverable 2).
//!
//! Serves drop-in:
//! - `GET  /health`
//! - `GET  /slots` (`llama-server`-compatible `[{"id":0,"n_ctx":<max_ctx>,"state":0}]`)
//! - `GET  /v1/models`
//! - `POST /v1/messages` (Anthropic Messages API: streaming SSE + non-streaming JSON + `tool_use`/`tool_result` + `<think>`)
//! - `POST /v1/messages/count_tokens`
//! - `POST /v1/chat/completions` (OpenAI Chat Completions API: live streaming SSE + non-streaming JSON + `tool_calls`)
//!
//! Backed by the verified V17 static `cuGraphExec` Dual-5090 (`01:00.0` + `19:00.0`, `44 GiB` hot cache)
//! or Single-5090 (`20 GiB`) engine with an `O(1)` CoW `36×SSM + 12×KV` LRU prefix session cache.
//! Defaults `CUDA_VISIBLE_DEVICES=0,1` before `dlopen("libcuda.so.1")` so `0000:49:00.0` stays `0 MiB`.

mod protocol;

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::dual_engine::{DualQwen4V17Engine, DualSlabPools};
use crucible_engine::engine::{GpuSlabPool, HybridQwen4V17Engine, MAX_SEQ_LEN};
use crucible_engine::prefix_cache::{
    CowPrefixCache, ServerEngine, ServerPools, MAX_CACHED_PREFIXES,
};
use crucible_engine::tri_engine::{TriQwen4Engine, TriSlabPools};
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::mcp_server::{
    check_bearer_auth, validate_bind_policy, validate_host_header, validate_origin_header,
    HttpSecurityPolicy, SHARE_CSP_HEADER,
};
use crucible_runtime::studio_ui::StudioEngine;
use serde_json::{json, Value};

use crate::protocol::{
    build_anthropic_json_response, build_anthropic_sse_events, build_openai_json_response,
    format_anthropic_request, format_openai_request, parse_assistant_output, EOS_ENDOFTEXT,
    EOS_IM_END,
};

const DEFAULT_CUBIN_PATH: &str = "target/qwen4_sm120.cubin";
const MODEL_ID: &str = "qwen3.8-flash-next";
const SINGLE_GPU_SLOTS: usize = 5120;

static SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
}

extern "C" fn handle_shutdown_signal(_sig: i32) {
    SHUTDOWN.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    unsafe {
        let _ = signal(SIGINT, handle_shutdown_signal);
        let _ = signal(SIGTERM, handle_shutdown_signal);
    }
}

fn now_epoch_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Clone)]
struct TurnTelemetry {
    seq: u64,
    endpoint: String,
    prompt_tokens: usize,
    prefix_hit_tokens: usize,
    delta_prefill_tokens: usize,
    output_tokens: usize,
    cow_fork_us: f64,
    ttft_ms: f64,
    decode_tps: f64,
    stop_reason: String,
    tool_calls: Vec<String>,
}

struct ServerConfig {
    bind: String,
    allow_non_loopback: bool,
    auth_token: Option<String>,
    gpus: String,
    max_ctx: usize,
    model_path: String,
    cubin_path: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:18790".into(),
            allow_non_loopback: false,
            auth_token: crucible_serve::askel_env("AUTH_TOKEN")
                .ok()
                .filter(|s| !s.trim().is_empty()),
            gpus: "0,1".into(),
            max_ctx: MAX_SEQ_LEN,
            model_path: crucible_serve::askel_env("MODEL").unwrap_or_default(),
            cubin_path: crucible_serve::askel_env("CUBIN")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_CUBIN_PATH.into()),
        }
    }
}

impl ServerConfig {
    fn http_policy(&self) -> HttpSecurityPolicy {
        HttpSecurityPolicy {
            allow_non_loopback: self.allow_non_loopback,
            auth_token: self.auth_token.clone(),
            ..HttpSecurityPolicy::default()
        }
    }
}

fn parse_args_from(args: &[String]) -> Result<ServerConfig, String> {
    let mut cfg = ServerConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" => {
                i += 1;
                cfg.bind = args.get(i).ok_or("--bind requires an address")?.clone();
            }
            "--allow-non-loopback" => {
                cfg.allow_non_loopback = true;
            }
            "--auth-token" => {
                i += 1;
                cfg.auth_token = Some(args.get(i).ok_or("--auth-token requires a token")?.clone());
            }
            "--gpus" => {
                i += 1;
                cfg.gpus = args.get(i).ok_or("--gpus requires a comma list (e.g. 0,1 or 0)")?.clone();
            }
            "--max-ctx" => {
                i += 1;
                let n: usize = args
                    .get(i)
                    .ok_or("--max-ctx requires an integer")?
                    .parse()
                    .map_err(|e| format!("invalid --max-ctx: {e}"))?;
                cfg.max_ctx = n.clamp(256, MAX_SEQ_LEN);
            }
            "--model" => {
                i += 1;
                cfg.model_path = args.get(i).ok_or("--model requires a path")?.clone();
            }
            "--cubin" => {
                i += 1;
                cfg.cubin_path = args.get(i).ok_or("--cubin requires a path")?.clone();
            }
            "-h" | "--help" => {
                println!(
                    "crucible-serve — Resident 125B Qwen3.8-Flash-Next sm_120 SASS server\n\n\
                     USAGE:\n  crucible-serve [--bind 127.0.0.1:18790] [--allow-non-loopback] [--auth-token <TOKEN>] [--gpus 0,1] [--max-ctx 262144] [--model <GGUF>] [--cubin target/qwen4_sm120.cubin]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }
    Ok(cfg)
}

fn parse_args() -> Result<ServerConfig, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    parse_args_from(&args)
}

#[derive(Debug)]
struct HttpReq {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

#[derive(Debug)]
enum HttpReadErr {
    EmptyOrIo,
    Rejected(u16, &'static str, String),
}

fn read_chunked_body<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Vec<u8>, HttpReadErr> {
    let mut out = Vec::new();
    loop {
        let mut sz_line = String::new();
        let n = reader
            .read_line(&mut sz_line)
            .map_err(|_| HttpReadErr::EmptyOrIo)?;
        if n == 0 {
            break;
        }
        let hex = sz_line.trim().split(';').next().unwrap_or("0");
        let len = usize::from_str_radix(hex, 16).map_err(|_| HttpReadErr::EmptyOrIo)?;
        if len == 0 {
            let mut tail = String::new();
            let _ = reader.read_line(&mut tail);
            break;
        }
        if out.len().saturating_add(len) > max_bytes {
            return Err(HttpReadErr::Rejected(
                413,
                "Payload Too Large",
                format!("chunked body exceeds {max_bytes} B limit"),
            ));
        }
        let mut chunk = vec![0u8; len];
        reader
            .read_exact(&mut chunk)
            .map_err(|_| HttpReadErr::EmptyOrIo)?;
        out.extend_from_slice(&chunk);
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf);
    }
    Ok(out)
}

fn read_http_request(
    stream: &mut TcpStream,
    bound_addr: SocketAddr,
    policy: &HttpSecurityPolicy,
) -> Result<HttpReq, HttpReadErr> {
    let io_timeout = Duration::from_secs(policy.io_timeout_secs.max(1));
    let _ = stream.set_read_timeout(Some(io_timeout));
    let _ = stream.set_write_timeout(Some(io_timeout));
    let mut clone = stream.try_clone().map_err(|_| HttpReadErr::EmptyOrIo)?;
    let mut reader = BufReader::new(stream);
    let max_hdr = policy.max_header_bytes.max(512);
    let mut header_bytes = 0usize;
    let mut req_line = String::new();
    let n = {
        let mut lim = (&mut reader).take((max_hdr + 1) as u64);
        lim.read_line(&mut req_line)
            .map_err(|_| HttpReadErr::EmptyOrIo)?
    };
    if n == 0 {
        return Err(HttpReadErr::EmptyOrIo);
    }
    header_bytes += n;
    if header_bytes > max_hdr {
        return Err(HttpReadErr::Rejected(
            431,
            "Request Header Fields Too Large",
            format!("HTTP headers exceed {max_hdr} B limit"),
        ));
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_target = parts.next().unwrap_or("/");
    let path = raw_target.split('?').next().unwrap_or("/").to_string();

    let mut headers = BTreeMap::new();
    loop {
        let mut line = String::new();
        let rem = max_hdr.saturating_sub(header_bytes);
        let m = {
            let mut lim = (&mut reader).take((rem + 1) as u64);
            lim.read_line(&mut line)
                .map_err(|_| HttpReadErr::EmptyOrIo)?
        };
        header_bytes += m;
        if header_bytes > max_hdr {
            return Err(HttpReadErr::Rejected(
                431,
                "Request Header Fields Too Large",
                format!("HTTP headers exceed {max_hdr} B limit"),
            ));
        }
        if m == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    // 1. DNS-rebinding & CSRF protection BEFORE reading body
    if let Err(msg) = validate_host_header(
        headers.get("host").map(String::as_str),
        bound_addr,
        policy.allow_non_loopback,
    ) {
        return Err(HttpReadErr::Rejected(403, "Forbidden", msg));
    }
    if let Err(msg) = validate_origin_header(
        &method,
        headers.get("origin").map(String::as_str),
        bound_addr,
        policy.allow_non_loopback,
    ) {
        return Err(HttpReadErr::Rejected(403, "Forbidden", msg));
    }
    // 2. Bearer auth token check when configured
    let is_api = path.starts_with("/v1/") || path.starts_with("/api/") || path == "/slots";
    if is_api {
        if let Err(msg) = check_bearer_auth(
            headers.get("authorization").map(String::as_str),
            policy.auth_token.as_deref(),
        ) {
            return Err(HttpReadErr::Rejected(401, "Unauthorized", msg));
        }
    }

    if headers
        .get("expect")
        .map(|v| v.to_ascii_lowercase().contains("100-continue"))
        .unwrap_or(false)
    {
        let _ = clone.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = clone.flush();
    }

    // 3. Hard body size cap BEFORE allocation (`413 Payload Too Large`)
    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    let body = if is_chunked {
        read_chunked_body(&mut reader, policy.max_body_bytes)?
    } else if let Some(cl) = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
    {
        if cl > policy.max_body_bytes {
            return Err(HttpReadErr::Rejected(
                413,
                "Payload Too Large",
                format!("body {cl} B exceeds {} B limit", policy.max_body_bytes),
            ));
        }
        let mut buf = vec![0u8; cl];
        reader
            .read_exact(&mut buf)
            .map_err(|_| HttpReadErr::EmptyOrIo)?;
        buf
    } else {
        Vec::new()
    };

    Ok(HttpReq {
        method,
        path,
        headers,
        body,
    })
}

fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    extra_headers: &[(&str, String)],
    body: &[u8],
) -> Result<(), String> {
    let mut hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        hdr.push_str(&format!("{k}: {v}\r\n"));
    }
    hdr.push_str("\r\n");
    stream
        .write_all(hdr.as_bytes())
        .and_then(|_| stream.write_all(body))
        .and_then(|_| stream.flush())
        .map_err(|e| e.to_string())
}

fn write_sse_headers(
    stream: &mut TcpStream,
    extra_headers: &[(&str, String)],
) -> Result<(), String> {
    let mut hdr = String::from(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n",
    );
    for (k, v) in extra_headers {
        hdr.push_str(&format!("{k}: {v}\r\n"));
    }
    hdr.push_str("\r\n");
    stream
        .write_all(hdr.as_bytes())
        .and_then(|_| stream.flush())
        .map_err(|e| e.to_string())
}

struct GenOutcome {
    raw_text: String,
    prompt_tokens: usize,
    prefix_hit_tokens: usize,
    delta_prefill_tokens: usize,
    output_tokens: usize,
    cow_fork_us: f64,
    ttft_ms: f64,
    decode_tps: f64,
    hit_max_tokens: bool,
}

#[allow(clippy::too_many_arguments)]
fn run_generation<'c0, 'c1, F>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    prefix_cache: &mut CowPrefixCache,
    tok: &QwenBpeTokenizer,
    max_ctx: usize,
    system_prefix_text: &str,
    history_prefix_text: &str,
    full_prompt_text: &str,
    max_tokens: usize,
    stop_sequences: &[String],
    mut on_token: F,
) -> Result<GenOutcome, String>
where
    F: FnMut(&str, usize, usize, usize, f64) -> Result<(), String>,
{
    let t_req = Instant::now();
    let mut prompt_ids = tok.encode(full_prompt_text, true);
    let sys_ids = tok.encode(system_prefix_text, true);
    let hist_ids = tok.encode(history_prefix_text, true);
    let max_prompt = max_ctx.saturating_sub(64).max(64);
    let trimmed = prompt_ids.len() > max_prompt;
    if trimmed {
        // Keep system/tool prefix (first half) + most recent user/tool messages (tail)
        let head_keep = max_prompt / 2;
        let tail_keep = max_prompt - head_keep;
        let mut combined = Vec::with_capacity(max_prompt);
        combined.extend_from_slice(&prompt_ids[..head_keep]);
        combined.extend_from_slice(&prompt_ids[prompt_ids.len() - tail_keep..]);
        prompt_ids = combined;
    }
    let prompt_tokens = prompt_ids.len();
    let max_gen = max_tokens
        .min(max_ctx.saturating_sub(prompt_tokens).max(1))
        .max(1);

    // 1. O(1) CoW 36×SSM + 12×KV Prefix Session Cache Lookup!
    let (mut branch, prefix_hit_tokens, cow_fork_us, cached_first_tok) =
        if let Some(hit) = prefix_cache.lookup_and_fork(&prompt_ids, pools) {
            (hit.branch, hit.hit_tokens, hit.fork_us, hit.last_next_token)
        } else {
            (engine.new_branch(pools)?, 0usize, 0.0f64, None)
        };
    let delta_prefill_tokens = prompt_tokens.saturating_sub(prefix_hit_tokens);
    eprintln!(
        "[crucible-serve] prefill start: prompt={} cow_hit={} delta={} fork={:.1}us",
        prompt_tokens, prefix_hit_tokens, delta_prefill_tokens, cow_fork_us
    );

    // 2. Batched prompt-chunk prefill (`B <= 64`) for ONLY the uncached delta tokens!
    let mut next_tok: u32 = if delta_prefill_tokens == 0 {
        cached_first_tok.ok_or("exact prefix hit missing cached_first_tok")?
    } else {
        let mut boundaries: Vec<usize> = Vec::with_capacity(3);
        if !trimmed
            && sys_ids.len() > prefix_hit_tokens
            && sys_ids.len() < prompt_tokens
            && prompt_ids[..sys_ids.len()] == sys_ids[..]
        {
            boundaries.push(sys_ids.len());
        }
        if !trimmed
            && hist_ids.len() > prefix_hit_tokens
            && hist_ids.len() < prompt_tokens
            && prompt_ids[..hist_ids.len()] == hist_ids[..]
            && !boundaries.contains(&hist_ids.len())
        {
            boundaries.push(hist_ids.len());
        }
        boundaries.sort_unstable();
        boundaries.push(prompt_tokens);

        let mut cursor = prefix_hit_tokens;
        let mut first_out = 0u32;
        for &end in &boundaries {
            if SHUTDOWN.load(Ordering::Relaxed) {
                branch.release(pools);
                return Err("server shutting down".into());
            }
            if end <= cursor {
                continue;
            }
            let is_final = end == prompt_tokens;
            let (st, _) = engine.prefill_tokens_batched(
                &prompt_ids[cursor..end],
                is_final,
                false,
                pools,
                &mut branch,
            )?;
            if is_final {
                first_out = st.next_token;
                prefix_cache.insert_fork(prompt_ids.clone(), &branch, Some(first_out), pools);
            } else {
                prefix_cache.insert_fork(prompt_ids[..end].to_vec(), &branch, None, pools);
            }
            cursor = end;
        }
        first_out
    };

    let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;

    // 3. Autoregressive Decode Loop with Zero-Penalty `K=2` `MTP` Speculative Decoding!
    let mut gen_ids: Vec<u32> = Vec::with_capacity(max_gen.min(512));
    let mut raw_text = String::new();
    let mut hit_max_tokens = false;
    let mut stopped_on_eos = false;
    let mut last_res_slot: usize = 0;
    let t_dec = Instant::now();

    let mut emit_token = |tid: u32,
                          gen_ids: &mut Vec<u32>,
                          raw_text: &mut String|
     -> Result<bool, String> {
        gen_ids.push(tid);
        let piece = tok.decode_token(tid);
        raw_text.push_str(&piece);
        on_token(&piece, prompt_tokens, prefix_hit_tokens, delta_prefill_tokens, cow_fork_us)?;
        for seq in stop_sequences {
            if !seq.is_empty() && raw_text.ends_with(seq.as_str()) {
                raw_text.truncate(raw_text.len() - seq.len());
                return Ok(true);
            }
        }
        Ok(false)
    };

    while gen_ids.len() < max_gen {
        if SHUTDOWN.load(Ordering::Relaxed) {
            break;
        }
        if next_tok == EOS_IM_END || next_tok == EOS_ENDOFTEXT {
            stopped_on_eos = true;
            let mut full_turn_ids = prompt_ids.clone();
            full_turn_ids.extend_from_slice(&gen_ids);
            if branch.tokens_committed() + 2 <= max_ctx {
                let _ = engine.forward_token(EOS_IM_END, false, pools, &mut branch);
                full_turn_ids.push(EOS_IM_END);
                let nl_ids = tok.encode("\n", false);
                if nl_ids.len() == 1 && branch.tokens_committed() + 1 <= max_ctx {
                    let _ = engine.forward_token(nl_ids[0], false, pools, &mut branch);
                    full_turn_ids.push(nl_ids[0]);
                }
                prefix_cache.insert_fork(full_turn_ids, &branch, None, pools);
            }
            break;
        }

        if emit_token(next_tok, &mut gen_ids, &mut raw_text)? {
            break;
        }
        if gen_ids.len() >= max_gen || branch.tokens_committed() + 1 >= max_ctx {
            hit_max_tokens = true;
            break;
        }

        // Try zero-penalty `K=2` `MTP` when at least 2 tokens of headroom remain and we aren't
        // coming off a zero-delta cached exact hit (which didn't populate `sc.res_hc`).
        let can_mtp = (delta_prefill_tokens > 0 || gen_ids.len() > 1)
            && gen_ids.len() + 1 < max_gen
            && branch.tokens_committed() + 2 < max_ctx;
        if can_mtp {
            let trunk_pos = branch.tokens_committed().saturating_sub(1);
            let draft = engine.run_mtp_draft(next_tok, last_res_slot, trunk_pos, pools, &mut branch)?;
            let (k2, mut branch_mid) = engine.forward_k2_with_mid(next_tok, draft.draft_token, pools, &mut branch)?;
            if k2.target_1 == draft.draft_token {
                // ACCEPT: both `next_tok` and `draft_token` committed in one K=2 forward!
                branch_mid.release(pools);
                if k2.target_1 == EOS_IM_END || k2.target_1 == EOS_ENDOFTEXT {
                    next_tok = k2.target_1;
                    last_res_slot = 1;
                    continue;
                }
                if emit_token(k2.target_1, &mut gen_ids, &mut raw_text)? {
                    break;
                }
                next_tok = k2.bonus_2;
                last_res_slot = 1;
            } else {
                // REJECT: zero-penalty O(1) CoW commit of `branch_mid` (0 K=1 re-execution!)
                branch.release(pools);
                branch = branch_mid;
                next_tok = k2.target_1;
                last_res_slot = 0;
            }
        } else {
            let st = engine.forward_token(next_tok, true, pools, &mut branch)?;
            next_tok = st.next_token;
            last_res_slot = 0;
        }
    }

    if !stopped_on_eos && !gen_ids.is_empty() && branch.tokens_committed() < max_ctx {
        let mut full_turn_ids = prompt_ids.clone();
        full_turn_ids.extend_from_slice(&gen_ids);
        prefix_cache.insert_fork(full_turn_ids, &branch, None, pools);
    }

    let dec_s = t_dec.elapsed().as_secs_f64();
    let output_tokens = gen_ids.len();
    let decode_tps = if output_tokens > 1 && dec_s > 1e-6 {
        ((output_tokens - 1) as f64) / dec_s
    } else if output_tokens == 1 && dec_s > 1e-6 {
        1.0 / dec_s
    } else {
        0.0
    };

    branch.release(pools);
    // Warm hot USB4 experts cleanly between turns without stalling active decode!
    let _ = engine.flush_usb4_promotions(64);

    Ok(GenOutcome {
        raw_text,
        prompt_tokens,
        prefix_hit_tokens,
        delta_prefill_tokens,
        output_tokens,
        cow_fork_us,
        ttft_ms,
        decode_tps,
        hit_max_tokens,
    })
}

fn main() -> Result<(), String> {
    let cfg = parse_args()?;
    let http_policy = cfg.http_policy();
    // Enforce loopback-only bind policy BEFORE initializing CUDA or loading 106 GiB weights!
    validate_bind_policy(&cfg.bind, &http_policy)?;
    // Enforce GPU isolation BEFORE any `dlopen("libcuda.so.1")` / `cuInit(0)` so `0000:49:00.0`
    // remains untouched at `0 MiB` unless `--gpus` explicitly includes device 2.
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_none() {
        std::env::set_var("CUDA_VISIBLE_DEVICES", &cfg.gpus);
    }
    install_signal_handlers();

    let gpu_ids: Vec<usize> = cfg
        .gpus
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid GPU index '{s}': {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if gpu_ids.is_empty() || gpu_ids.len() > 3 {
        return Err(format!(
            "crucible-serve supports 1, 2, or 3 GPUs (e.g. --gpus 0, --gpus 0,1, or --gpus 0,1,2), got {:?}",
            gpu_ids
        ));
    }

    if cfg.model_path.trim().is_empty() {
        return Err(
            "missing GGUF model path: pass --model <PATH> or set CRUCIBLE_MODEL=<PATH>".into(),
        );
    }
    eprintln!(
        "[crucible-serve] loading {} + {} on gpus={} (max_ctx={})...",
        cfg.model_path, cfg.cubin_path, cfg.gpus, cfg.max_ctx
    );
    let cubin = fs::read(&cfg.cubin_path)
        .map_err(|e| format!("failed to read {}: {e}", cfg.cubin_path))?;
    let gguf = Arc::new(GgufFile::open(Path::new(&cfg.model_path))?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;

    // Initialize CUDA contexts & engine inside a scoped block so RAII destroys every context cleanly
    let (ctx0, ctx1_opt, ctx2_opt) = match gpu_ids.len() {
        3 => (
            CudaContext::init_device_allow_all(0, "")?,
            Some(CudaContext::init_device_allow_all(1, "")?),
            Some(CudaContext::init_device_allow_all(2, "")?),
        ),
        2 => (
            CudaContext::init_device(0, "01:00.0")?,
            Some(CudaContext::init_device(1, "19:00.0")?),
            None,
        ),
        _ => (CudaContext::init_device(0, "01:00.0")?, None, None),
    };
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mod1_opt = match ctx1_opt.as_ref() {
        Some(c1) => Some(c1.load_cubin(&cubin)?),
        None => None,
    };
    let mod2_opt = match ctx2_opt.as_ref() {
        Some(c2) => Some(c2.load_cubin(&cubin)?),
        None => None,
    };

    let cpu_threads = crucible_engine::moe_pool::default_moe_threads();
    let (mut engine, mut pools) = match (
        ctx1_opt.as_ref(),
        mod1_opt.as_ref(),
        ctx2_opt.as_ref(),
        mod2_opt.as_ref(),
    ) {
        (Some(c1), Some(m1), Some(c2), Some(m2)) => {
            let tri = TriQwen4Engine::load(
                &ctx0,
                &mod0,
                c1,
                m1,
                c2,
                m2,
                Arc::clone(&gguf),
                cpu_threads,
                0,
            )?;
            (ServerEngine::Tri(tri), ServerPools::Tri(TriSlabPools::new()))
        }
        (Some(c1), Some(m1), None, None) => {
            let mut dual = DualQwen4V17Engine::load(
                &ctx0,
                &mod0,
                c1,
                m1,
                Arc::clone(&gguf),
                cpu_threads,
                0,
            )?;
            let _ = dual.prewarm_hot_cache()?;
            (
                ServerEngine::Dual(dual),
                ServerPools::Dual(DualSlabPools::new()),
            )
        }
        _ => {
            let mut single = HybridQwen4V17Engine::load(
                &ctx0,
                &mod0,
                Arc::clone(&gguf),
                cpu_threads,
                SINGLE_GPU_SLOTS,
            )?;
            let _ = single.prewarm_hot_cache()?;
            (
                ServerEngine::Single(single),
                ServerPools::Single(GpuSlabPool::new()),
            )
        }
    };

    let mut prefix_cache = CowPrefixCache::new(MAX_CACHED_PREFIXES);
    let mut studio = StudioEngine::new(
        format!("crucible-serve 125B Qwen3.8-Flash-Next sm_120 (gpus={})", cfg.gpus),
        None,
    )?;
    let mut requests_served: u64 = 0;
    let mut history: Vec<TurnTelemetry> = Vec::new();

    let listener = TcpListener::bind(&cfg.bind)
        .map_err(|e| format!("failed to bind {}: {e}", cfg.bind))?;
    let bound_addr = listener
        .local_addr()
        .map_err(|e| format!("local_addr failed: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking failed: {e}"))?;

    let vram = engine.vram_mib()?;
    eprintln!(
        "[crucible-serve] READY on http://{} | gpus={:?} | vram={:?} | hot_slots={} | max_ctx={}",
        cfg.bind,
        engine.gpu_names(),
        vram,
        engine.hot_cache_slots(),
        cfg.max_ctx
    );

    while !SHUTDOWN.load(Ordering::Relaxed) {
        let mut stream = match listener.accept() {
            Ok((s, _addr)) => s,
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(15));
                continue;
            }
            Err(e) => {
                eprintln!("[crucible-serve] accept error: {e}");
                continue;
            }
        };
        let _ = stream.set_nonblocking(false);

        let req = match read_http_request(&mut stream, bound_addr, &http_policy) {
            Ok(r) => r,
            Err(HttpReadErr::Rejected(st, reason, msg)) => {
                let err = json!({"error": {"message": msg}});
                let _ = write_http_response(
                    &mut stream,
                    st,
                    reason,
                    "application/json",
                    &[],
                    err.to_string().as_bytes(),
                );
                continue;
            }
            Err(HttpReadErr::EmptyOrIo) => continue,
        };

        let host_hdr = req
            .headers
            .get("host")
            .map(String::as_str)
            .unwrap_or(&cfg.bind);
        if let Some((st, ct, bytes)) = studio.handle_http(&req.method, &req.path, host_hdr, &req.body) {
            let reason = match st {
                200 => "OK",
                400 => "Bad Request",
                404 => "Not Found",
                _ => "Internal Server Error",
            };
            let mut extra = vec![("X-Content-Type-Options", "nosniff".to_string())];
            if req.path.starts_with("/share/") && st == 200 {
                extra.push(("Content-Security-Policy", SHARE_CSP_HEADER.to_string()));
            }
            let _ = write_http_response(&mut stream, st, reason, ct, &extra, &bytes);
            continue;
        }

        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") | ("GET", "/healthz") => {
                let vram_info = engine.vram_mib().unwrap_or_default();
                let vram_json: Vec<Value> = vram_info
                    .iter()
                    .map(|(b, u, t)| json!({"pci_bus_id": b, "used_mib": (*u * 10.0).round() / 10.0, "total_mib": (*t * 10.0).round() / 10.0}))
                    .collect();
                let turns_json: Vec<Value> = history
                    .iter()
                    .map(|t| {
                        json!({
                            "seq": t.seq,
                            "endpoint": t.endpoint,
                            "prompt_tokens": t.prompt_tokens,
                            "prefix_cache_hit_tokens": t.prefix_hit_tokens,
                            "delta_prefill_tokens": t.delta_prefill_tokens,
                            "output_tokens": t.output_tokens,
                            "cow_fork_us": (t.cow_fork_us * 100.0).round() / 100.0,
                            "ttft_ms": (t.ttft_ms * 100.0).round() / 100.0,
                            "decode_tps": (t.decode_tps * 100.0).round() / 100.0,
                            "stop_reason": t.stop_reason,
                            "tool_calls": t.tool_calls,
                        })
                    })
                    .collect();
                let body = json!({
                    "status": "ok",
                    "model": MODEL_ID,
                    "max_ctx": cfg.max_ctx,
                    "gpus": engine.gpu_names(),
                    "vram_mib": vram_json,
                    "hot_cache_slots": engine.hot_cache_slots(),
                    "hot_cache_occupied": engine.hot_cache_occupied(),
                    "cow_cached_prefixes": prefix_cache.len(),
                    "prefix_cache_hits": prefix_cache.total_hits(),
                    "prefix_cache_misses": prefix_cache.total_misses(),
                    "requests_served": requests_served,
                    "turns": turns_json,
                });
                let _ = write_http_response(
                    &mut stream,
                    200,
                    "OK",
                    "application/json",
                    &[],
                    body.to_string().as_bytes(),
                );
            }
            ("GET", "/slots") => {
                let body = json!([{
                    "id": 0,
                    "n_ctx": cfg.max_ctx,
                    "state": 0,
                    "model": MODEL_ID,
                    "cow_cached_prefixes": prefix_cache.len(),
                    "prefix_cache_hits": prefix_cache.total_hits(),
                    "prefix_cache_misses": prefix_cache.total_misses(),
                    "requests_served": requests_served,
                }]);
                let _ = write_http_response(
                    &mut stream,
                    200,
                    "OK",
                    "application/json",
                    &[],
                    body.to_string().as_bytes(),
                );
            }
            ("GET", "/v1/models") => {
                let body = json!({
                    "object": "list",
                    "data": [{
                        "id": MODEL_ID,
                        "object": "model",
                        "created": now_epoch_s(),
                        "owned_by": "crucible-local",
                        "context_window": cfg.max_ctx
                    }]
                });
                let _ = write_http_response(
                    &mut stream,
                    200,
                    "OK",
                    "application/json",
                    &[],
                    body.to_string().as_bytes(),
                );
            }
            ("POST", "/v1/messages/count_tokens") => {
                let parsed: Value = serde_json::from_slice(&req.body).unwrap_or_else(|_| json!({}));
                let n = format_anthropic_request(&parsed, 256)
                    .map(|fp| tok.encode(&fp.full_prompt_text, true).len())
                    .unwrap_or(0);
                let body = json!({ "input_tokens": n });
                let _ = write_http_response(
                    &mut stream,
                    200,
                    "OK",
                    "application/json",
                    &[],
                    body.to_string().as_bytes(),
                );
            }
            ("POST", "/v1/messages") => {
                let body_val: Value = match serde_json::from_slice(&req.body) {
                    Ok(v) => v,
                    Err(e) => {
                        let err = json!({"type":"error","error":{"type":"invalid_request_error","message":format!("invalid JSON: {e}")}});
                        let _ = write_http_response(&mut stream, 400, "Bad Request", "application/json", &[], err.to_string().as_bytes());
                        continue;
                    }
                };
                let fp = match format_anthropic_request(&body_val, 512) {
                    Ok(f) => f,
                    Err(e) => {
                        let err = json!({"type":"error","error":{"type":"invalid_request_error","message":e}});
                        let _ = write_http_response(&mut stream, 400, "Bad Request", "application/json", &[], err.to_string().as_bytes());
                        continue;
                    }
                };

                requests_served += 1;
                let msg_id = format!("msg_crucible_{:06}", requests_served);
                let outcome = match run_generation(
                    &mut engine,
                    &mut pools,
                    &mut prefix_cache,
                    &tok,
                    cfg.max_ctx,
                    &fp.system_prefix_text,
                    &fp.history_prefix_text,
                    &fp.full_prompt_text,
                    fp.max_tokens,
                    &fp.stop_sequences,
                    |_piece, _pt, _hit, _delta, _fork_us| Ok(()),
                ) {
                    Ok(o) => o,
                    Err(e) => {
                        let err = json!({"type":"error","error":{"type":"api_error","message":e}});
                        let _ = write_http_response(&mut stream, 500, "Internal Server Error", "application/json", &[], err.to_string().as_bytes());
                        continue;
                    }
                };

                let parsed = parse_assistant_output(&outcome.raw_text, fp.enable_thinking);
                let stop_reason = if !parsed.tool_calls.is_empty() {
                    "tool_use"
                } else if outcome.hit_max_tokens {
                    "max_tokens"
                } else {
                    "end_turn"
                };
                let tool_names: Vec<String> = parsed.tool_calls.iter().map(|t| t.name.clone()).collect();
                eprintln!(
                    "[crucible-serve] #{} /v1/messages stream={} prompt={} (cow_hit={} delta={} fork={:.1}us) out={} ttft={:.1}ms dec={:.2}tok/s stop={} tools={:?}",
                    requests_served,
                    fp.stream,
                    outcome.prompt_tokens,
                    outcome.prefix_hit_tokens,
                    outcome.delta_prefill_tokens,
                    outcome.cow_fork_us,
                    outcome.output_tokens,
                    outcome.ttft_ms,
                    outcome.decode_tps,
                    stop_reason,
                    tool_names
                );
                history.push(TurnTelemetry {
                    seq: requests_served,
                    endpoint: "/v1/messages".into(),
                    prompt_tokens: outcome.prompt_tokens,
                    prefix_hit_tokens: outcome.prefix_hit_tokens,
                    delta_prefill_tokens: outcome.delta_prefill_tokens,
                    output_tokens: outcome.output_tokens,
                    cow_fork_us: outcome.cow_fork_us,
                    ttft_ms: outcome.ttft_ms,
                    decode_tps: outcome.decode_tps,
                    stop_reason: stop_reason.into(),
                    tool_calls: tool_names,
                });

                let hdrs = vec![
                    ("X-Crucible-Prefix-Hit-Tokens", outcome.prefix_hit_tokens.to_string()),
                    ("X-Crucible-Delta-Prefill-Tokens", outcome.delta_prefill_tokens.to_string()),
                    ("X-Crucible-CoW-Fork-Us", format!("{:.2}", outcome.cow_fork_us)),
                    ("X-Crucible-Decode-Tps", format!("{:.2}", outcome.decode_tps)),
                ];

                if fp.stream {
                    let sse = build_anthropic_sse_events(
                        &msg_id,
                        &fp.model,
                        &parsed,
                        outcome.prompt_tokens,
                        outcome.output_tokens,
                        outcome.hit_max_tokens,
                    );
                    if write_sse_headers(&mut stream, &hdrs).is_ok() {
                        let _ = stream.write_all(sse.as_bytes());
                        let _ = stream.flush();
                    }
                } else {
                    let resp_json = build_anthropic_json_response(
                        &msg_id,
                        &fp.model,
                        &parsed,
                        outcome.prompt_tokens,
                        outcome.output_tokens,
                        outcome.hit_max_tokens,
                    );
                    let _ = write_http_response(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        &hdrs,
                        resp_json.to_string().as_bytes(),
                    );
                }
            }
            ("POST", "/v1/chat/completions") => {
                let body_val: Value = match serde_json::from_slice(&req.body) {
                    Ok(v) => v,
                    Err(e) => {
                        let err = json!({"error":{"message":format!("invalid JSON: {e}"),"type":"invalid_request_error"}});
                        let _ = write_http_response(&mut stream, 400, "Bad Request", "application/json", &[], err.to_string().as_bytes());
                        continue;
                    }
                };
                let fp = match format_openai_request(&body_val, 512) {
                    Ok(f) => f,
                    Err(e) => {
                        let err = json!({"error":{"message":e,"type":"invalid_request_error"}});
                        let _ = write_http_response(&mut stream, 400, "Bad Request", "application/json", &[], err.to_string().as_bytes());
                        continue;
                    }
                };

                requests_served += 1;
                let chat_id = format!("chatcmpl-crucible-{:06}", requests_served);
                let created = now_epoch_s();

                if fp.stream {
                    let mut headers_sent = false;
                    let model_cl = fp.model.clone();
                    let id_cl = chat_id.clone();
                    let outcome = match run_generation(
                        &mut engine,
                        &mut pools,
                        &mut prefix_cache,
                        &tok,
                        cfg.max_ctx,
                        &fp.system_prefix_text,
                        &fp.history_prefix_text,
                        &fp.full_prompt_text,
                        fp.max_tokens,
                        &fp.stop_sequences,
                        |piece, _pt, hit, delta, fork_us| {
                            if !headers_sent {
                                let hdrs = vec![
                                    ("X-Crucible-Prefix-Hit-Tokens", hit.to_string()),
                                    ("X-Crucible-Delta-Prefill-Tokens", delta.to_string()),
                                    ("X-Crucible-CoW-Fork-Us", format!("{fork_us:.2}")),
                                ];
                                write_sse_headers(&mut stream, &hdrs)?;
                                let role_chunk = json!({
                                    "id": id_cl,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_cl,
                                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": Value::Null}]
                                });
                                let line = format!("data: {role_chunk}\n\n");
                                stream.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
                                headers_sent = true;
                            }
                            let chunk = json!({
                                "id": id_cl,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_cl,
                                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": Value::Null}]
                            });
                            let line = format!("data: {chunk}\n\n");
                            stream
                                .write_all(line.as_bytes())
                                .and_then(|_| stream.flush())
                                .map_err(|e| e.to_string())
                        },
                    ) {
                        Ok(o) => o,
                        Err(e) => {
                            if !headers_sent {
                                let err = json!({"error":{"message":e,"type":"server_error"}});
                                let _ = write_http_response(&mut stream, 500, "Internal Server Error", "application/json", &[], err.to_string().as_bytes());
                            }
                            continue;
                        }
                    };
                    if !headers_sent {
                        let _ = write_sse_headers(&mut stream, &[]);
                    }
                    let fin = if outcome.hit_max_tokens { "length" } else { "stop" };
                    let done_chunk = json!({
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": fp.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": fin}],
                        "usage": {
                            "prompt_tokens": outcome.prompt_tokens,
                            "completion_tokens": outcome.output_tokens,
                            "total_tokens": outcome.prompt_tokens + outcome.output_tokens,
                        }
                    });
                    let tail = format!("data: {done_chunk}\n\ndata: [DONE]\n\n");
                    let _ = stream.write_all(tail.as_bytes());
                    let _ = stream.flush();
                    eprintln!(
                        "[crucible-serve] #{} /v1/chat/completions stream=true prompt={} (cow_hit={} delta={} fork={:.1}us) out={} ttft={:.1}ms dec={:.2}tok/s",
                        requests_served,
                        outcome.prompt_tokens,
                        outcome.prefix_hit_tokens,
                        outcome.delta_prefill_tokens,
                        outcome.cow_fork_us,
                        outcome.output_tokens,
                        outcome.ttft_ms,
                        outcome.decode_tps
                    );
                    history.push(TurnTelemetry {
                        seq: requests_served,
                        endpoint: "/v1/chat/completions".into(),
                        prompt_tokens: outcome.prompt_tokens,
                        prefix_hit_tokens: outcome.prefix_hit_tokens,
                        delta_prefill_tokens: outcome.delta_prefill_tokens,
                        output_tokens: outcome.output_tokens,
                        cow_fork_us: outcome.cow_fork_us,
                        ttft_ms: outcome.ttft_ms,
                        decode_tps: outcome.decode_tps,
                        stop_reason: fin.into(),
                        tool_calls: Vec::new(),
                    });
                } else {
                    let outcome = match run_generation(
                        &mut engine,
                        &mut pools,
                        &mut prefix_cache,
                        &tok,
                        cfg.max_ctx,
                        &fp.system_prefix_text,
                        &fp.history_prefix_text,
                        &fp.full_prompt_text,
                        fp.max_tokens,
                        &fp.stop_sequences,
                        |_piece, _pt, _hit, _delta, _fork_us| Ok(()),
                    ) {
                        Ok(o) => o,
                        Err(e) => {
                            let err = json!({"error":{"message":e,"type":"server_error"}});
                            let _ = write_http_response(&mut stream, 500, "Internal Server Error", "application/json", &[], err.to_string().as_bytes());
                            continue;
                        }
                    };
                    let parsed = parse_assistant_output(&outcome.raw_text, fp.enable_thinking);
                    let resp_json = build_openai_json_response(
                        &chat_id,
                        created,
                        &fp.model,
                        &parsed,
                        outcome.prompt_tokens,
                        outcome.output_tokens,
                        outcome.hit_max_tokens,
                    );
                    let hdrs = vec![
                        ("X-Crucible-Prefix-Hit-Tokens", outcome.prefix_hit_tokens.to_string()),
                        ("X-Crucible-Delta-Prefill-Tokens", outcome.delta_prefill_tokens.to_string()),
                        ("X-Crucible-CoW-Fork-Us", format!("{:.2}", outcome.cow_fork_us)),
                        ("X-Crucible-Decode-Tps", format!("{:.2}", outcome.decode_tps)),
                    ];
                    let _ = write_http_response(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        &hdrs,
                        resp_json.to_string().as_bytes(),
                    );
                    history.push(TurnTelemetry {
                        seq: requests_served,
                        endpoint: "/v1/chat/completions".into(),
                        prompt_tokens: outcome.prompt_tokens,
                        prefix_hit_tokens: outcome.prefix_hit_tokens,
                        delta_prefill_tokens: outcome.delta_prefill_tokens,
                        output_tokens: outcome.output_tokens,
                        cow_fork_us: outcome.cow_fork_us,
                        ttft_ms: outcome.ttft_ms,
                        decode_tps: outcome.decode_tps,
                        stop_reason: if parsed.tool_calls.is_empty() { "stop".into() } else { "tool_calls".into() },
                        tool_calls: parsed.tool_calls.iter().map(|t| t.name.clone()).collect(),
                    });
                }
            }
            _ => {
                let err = json!({"error":{"message":format!("not found: {} {}", req.method, req.path)}});
                let _ = write_http_response(
                    &mut stream,
                    404,
                    "Not Found",
                    "application/json",
                    &[],
                    err.to_string().as_bytes(),
                );
            }
        }
    }

    // Graceful shutdown: release ALL cached CoW prefix branches and verify 0 leaked GPU slabs!
    prefix_cache.clear(&mut pools);
    let (l0, l1) = pools.live_slabs();
    eprintln!(
        "[crucible-serve] shutting down cleanly (requests_served={requests_served}, leaked_slabs=({l0},{l1}))"
    );
    drop(engine);
    drop(pools);
    drop(mod1_opt);
    drop(ctx1_opt);
    drop(mod0);
    drop(ctx0);
    if l0 != 0 || l1 != 0 {
        return Err(format!("slab leak on shutdown: ({l0}, {l1})"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_bind_matches_cclaude_port_18790_loopback() {
        let cfg = parse_args_from(&[]).expect("default args");
        assert_eq!(cfg.bind, "127.0.0.1:18790");
        assert!(!cfg.allow_non_loopback);
        assert_eq!(cfg.max_ctx, 262_144);
        assert!(validate_bind_policy(&cfg.bind, &cfg.http_policy()).is_ok());
    }

    #[test]
    fn bind_policy_rejects_non_loopback_without_flag_and_token() {
        let cfg_raw = parse_args_from(&["--bind".into(), "0.0.0.0:18790".into()]).unwrap();
        let err1 = validate_bind_policy(&cfg_raw.bind, &cfg_raw.http_policy()).unwrap_err();
        assert!(err1.contains("BindPolicyDenied"), "got: {err1}");

        let cfg_flag_only = parse_args_from(&[
            "--bind".into(),
            "0.0.0.0:18790".into(),
            "--allow-non-loopback".into(),
        ])
        .unwrap();
        let mut pol_no_tok = cfg_flag_only.http_policy();
        pol_no_tok.auth_token = None;
        let err2 = validate_bind_policy(&cfg_flag_only.bind, &pol_no_tok).unwrap_err();
        assert!(err2.contains("BindPolicyDenied"), "got: {err2}");

        let cfg_ok = parse_args_from(&[
            "--bind".into(),
            "0.0.0.0:18790".into(),
            "--allow-non-loopback".into(),
            "--auth-token".into(),
            "secret-tok-123".into(),
        ])
        .unwrap();
        assert!(validate_bind_policy(&cfg_ok.bind, &cfg_ok.http_policy()).is_ok());
    }

    #[test]
    fn host_and_origin_validation_rejects_dns_rebinding_and_csrf() {
        let bound: SocketAddr = "127.0.0.1:18790".parse().unwrap();
        assert!(validate_host_header(Some("127.0.0.1:18790"), bound, false).is_ok());
        assert!(validate_host_header(Some("localhost:18790"), bound, false).is_ok());
        assert!(validate_host_header(Some("attacker.evil"), bound, false).is_err());
        assert!(validate_host_header(None, bound, false).is_err());

        assert!(validate_origin_header("POST", Some("http://127.0.0.1:18790"), bound, false).is_ok());
        assert!(validate_origin_header("POST", Some("https://evil.example"), bound, false).is_err());
        assert!(validate_origin_header("GET", Some("https://evil.example"), bound, false).is_ok());
    }

    #[test]
    fn bearer_auth_rejects_missing_or_wrong_token() {
        assert!(check_bearer_auth(None, None).is_ok());
        assert!(check_bearer_auth(None, Some("tok-1")).is_err());
        assert!(check_bearer_auth(Some("Bearer wrong"), Some("tok-1")).is_err());
        assert!(check_bearer_auth(Some("Bearer tok-1"), Some("tok-1")).is_ok());
    }

    #[test]
    fn chunked_body_reader_rejects_payload_exceeding_max_bytes() {
        let mut raw = std::io::Cursor::new(b"10\r\n0123456789abcdef\r\n0\r\n\r\n".as_slice());
        let ok = read_chunked_body(&mut raw, 32);
        assert!(ok.is_ok());
        assert_eq!(ok.ok().unwrap().len(), 16);

        let mut raw_big = std::io::Cursor::new(b"10\r\n0123456789abcdef\r\n0\r\n\r\n".as_slice());
        let err = read_chunked_body(&mut raw_big, 8);
        match err {
            Err(HttpReadErr::Rejected(413, _, _)) => {}
            _ => panic!("expected 413 Payload Too Large"),
        }
    }

    #[test]
    fn oversized_http_headers_rejected_with_431() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            let big = "X".repeat(17 * 1024);
            let req = format!("GET /healthz HTTP/1.1\r\nHost: {addr}\r\nX-Big: {big}\r\n\r\n");
            let _ = s.write_all(req.as_bytes());
        });
        let (mut srv_stream, _) = listener.accept().unwrap();
        let res = read_http_request(&mut srv_stream, addr, &HttpSecurityPolicy::default());
        handle.join().unwrap();
        match res {
            Err(HttpReadErr::Rejected(431, _, _)) => {}
            other => panic!("expected 431 Request Header Fields Too Large, got {other:?}"),
        }
    }
}
