//! Crucible Horizon 4 Daily-Driver Gate Verifier (`crucible-v18-verify`, Deliverable 2).
//!
//! Spawns real resident `crucible-serve --bind 127.0.0.1:18791 --gpus 0,1 --max-ctx 4096`
//! (`125B` `Qwen3.8-Flash-Next` on Dual-5090 `01:00.0` + `19:00.0`, leaving `0000:49:00.0` = `0 MiB`),
//! then proves empirically against REAL `$HOME/.local/bin/claude` (`2.1.291`):
//! - **Test 2A (Simple Turn):** Real `claude` CLI pointed at `http://127.0.0.1:18791` -> exit `0` + `"Paris"`.
//! - **Test 2B (Multi-Turn `Read` Tool-Use Loop + `O(1)` CoW `36×SSM + 12×KV` Prefix Hit):**
//!   Writes `/tmp/crucible-v18-canary.txt` (`CRUCIBLE-CANARY-7492-AL6061`), invokes real `claude`
//!   (`--allowedTools Read`), verifies `crucible-serve` emits a real Anthropic `tool_use` (`Read`),
//!   `claude` returns `tool_result` on Turn 2, Turn 2 hits `crucible-serve`'s `O(1)` CoW prefix
//!   cache (`prefix_cache_hit_tokens > 0`, `cow_fork_us < 1000`), and `claude` exits `0` outputting
//!   `CRUCIBLE-CANARY-7492-AL6061`!
//! - **Test 2C (OpenAI `/v1/chat/completions` Streaming SSE + `/slots` + `/v1/models`):**
//!   Verifies `/slots`, `/v1/models`, and incremental OpenAI SSE chunks + `[DONE]`.
//! - **Graceful `SIGTERM` Shutdown + `0 MiB` VRAM Check:** Sends `SIGTERM` to `crucible-serve`,
//!   waits for exit `0`, and verifies `nvidia-smi` = `0 MiB` across ALL 3 RTX 5090s!

use std::fs;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use askel_runtime::bridge::http_request;
use serde_json::{json, Value};

const SERVE_BIN: &str = "target/release/askel-serve";
fn claude_bin() -> &'static str { askel_verify::home_static(".local/bin/claude") }
const BIND_ADDR: &str = "127.0.0.1:18791";
const BASE_URL: &str = "http://127.0.0.1:18791";
const CANARY_PATH: &str = "/tmp/crucible-v18-canary.txt";
const CANARY_TOKEN: &str = "CRUCIBLE-CANARY-7492-AL6061";

extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

struct ServerGuard {
    child: Option<Child>,
}

impl ServerGuard {
    fn shutdown_and_wait(&mut self) -> Result<i32, String> {
        const SIGTERM: i32 = 15;
        let Some(mut c) = self.child.take() else {
            return Ok(0);
        };
        let pid = c.id() as i32;
        unsafe {
            let _ = kill(pid, SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            match c.try_wait() {
                Ok(Some(st)) => return Ok(st.code().unwrap_or(-1)),
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = c.kill();
                        let _ = c.wait();
                        return Err("crucible-serve did not exit cleanly within 20 s of SIGTERM".into());
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(e) => return Err(format!("try_wait failed: {e}")),
            }
        }
    }
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let pid = c.id() as i32;
            unsafe {
                let _ = kill(pid, 15);
            }
            for _ in 0..40 {
                if let Ok(Some(_)) = c.try_wait() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn query_nvidia_smi_vram() -> Result<Vec<(String, String, u64)>, String> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=pci.bus_id,name,memory.used", "--format=csv,noheader,nounits"])
        .output()
        .map_err(|e| format!("nvidia-smi failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "nvidia-smi exit {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let mut rows = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() >= 3 {
            let mib = cols[2].parse::<u64>().unwrap_or(999_999);
            rows.push((cols[0].to_string(), cols[1].to_string(), mib));
        }
    }
    Ok(rows)
}

fn wait_for_health(timeout_secs: u64) -> Result<Value, String> {
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    loop {
        if let Ok(resp) = http_request("GET", &format!("{BASE_URL}/health"), &[], None, 3) {
            if resp.status == 200 {
                if let Ok(v) = serde_json::from_str::<Value>(&resp.body) {
                    if v.get("status").and_then(Value::as_str) == Some("ok") {
                        return Ok(v);
                    }
                }
            }
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out waiting {timeout_secs} s for crucible-serve /health on {BASE_URL}"
            ));
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

fn fetch_health() -> Result<Value, String> {
    let resp = http_request("GET", &format!("{BASE_URL}/health"), &[], None, 5)?;
    if resp.status != 200 {
        return Err(format!("/health returned HTTP {}", resp.status));
    }
    serde_json::from_str(&resp.body).map_err(|e| format!("invalid /health JSON: {e}"))
}

fn main() -> Result<(), String> {
    println!("======================================================================");
    println!("Crucible Horizon 4 Daily-Driver Gate Verifier (V18 Deliverable 2)");
    println!("======================================================================");

    if !Path::new(SERVE_BIN).is_file() {
        return Err(format!("missing {SERVE_BIN}; build crucible-serve --release first"));
    }
    if !Path::new(claude_bin()).is_file() {
        return Err(format!("missing real claude binary at {}", claude_bin()));
    }

    // Write empty MCP config so `claude` does not load 9 external MCP servers
    let mcp_cfg = "/tmp/crucible-v18-empty-mcp.json";
    fs::write(mcp_cfg, r#"{"mcpServers":{}}"#)
        .map_err(|e| format!("write {mcp_cfg}: {e}"))?;
    fs::write(CANARY_PATH, format!("{CANARY_TOKEN}\n"))
        .map_err(|e| format!("write {CANARY_PATH}: {e}"))?;

    // 1. Spawn resident `crucible-serve` WITHOUT setting CUDA_VISIBLE_DEVICES in parent env
    //    (proves `crucible-serve` itself isolates `0,1` and leaves `0000:49:00.0` untouched at `0 MiB`!)
    let t_boot = Instant::now();
    let child = Command::new(SERVE_BIN)
        .env_remove("CUDA_VISIBLE_DEVICES")
        .args(["--bind", BIND_ADDR, "--gpus", "0,1", "--max-ctx", "4096"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("failed to spawn {SERVE_BIN}: {e}"))?;
    let mut guard = ServerGuard { child: Some(child) };

    let health0 = wait_for_health(120)?;
    let boot_s = t_boot.elapsed().as_secs_f64();
    println!(
        "[Boot] crucible-serve READY in {:.2} s on {} | health={}",
        boot_s, BASE_URL, health0
    );

    // Verify 0000:49:00.0 is strictly 0 MiB even while crucible-serve is live!
    let live_gpus = query_nvidia_smi_vram()?;
    for (bdf, name, mib) in &live_gpus {
        println!("  [Live VRAM] {bdf} ({name}) = {mib} MiB");
        if bdf.ends_with(":49:00.0") && *mib != 0 {
            return Err(format!("0000:49:00.0 was touched while crucible-serve ran ({mib} MiB != 0)"));
        }
    }

    // -------------------------------------------------------------------------
    // Test 2C-pre: `/slots` & `/v1/models`
    // -------------------------------------------------------------------------
    let slots_resp = http_request("GET", &format!("{BASE_URL}/slots"), &[], None, 5)?;
    let slots_json: Value = serde_json::from_str(&slots_resp.body)
        .map_err(|e| format!("invalid /slots JSON: {e}"))?;
    let served_n_ctx = slots_json[0]["n_ctx"].as_u64().unwrap_or(0);
    if slots_resp.status != 200 || served_n_ctx != 4096 {
        return Err(format!("/slots check failed: status={} body={}", slots_resp.status, slots_resp.body));
    }
    let models_resp = http_request("GET", &format!("{BASE_URL}/v1/models"), &[], None, 5)?;
    let models_json: Value = serde_json::from_str(&models_resp.body)
        .map_err(|e| format!("invalid /v1/models JSON: {e}"))?;
    if models_resp.status != 200 || models_json["data"][0]["id"].as_str() != Some("qwen3.8-flash-next") {
        return Err(format!("/v1/models check failed: {}", models_resp.body));
    }
    println!(
        "[Check /slots & /v1/models] PASS: n_ctx={served_n_ctx}, model={}",
        models_json["data"][0]["id"]
    );

    // -------------------------------------------------------------------------
    // Test 2A: Real `$HOME/.local/bin/claude` Simple Turn
    // -------------------------------------------------------------------------
    println!("\n[Test 2A] Real $HOME/.local/bin/claude Simple Turn...");
    let t_2a = Instant::now();
    let out_2a = Command::new(claude_bin())
        .env("ANTHROPIC_BASE_URL", BASE_URL)
        .env("ANTHROPIC_API_KEY", "crucible-local")
        .env("ANTHROPIC_AUTH_TOKEN", "crucible-local")
        .env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
        .env("CLAUDE_CODE_DISABLE_ARTIFACT", "1")
        .stdin(Stdio::null())
        .args([
            "--model",
            "qwen3.8-flash-next",
            "--no-session-persistence",
            "--strict-mcp-config",
            "--mcp-config",
            mcp_cfg,
            "--disallowed-tools",
            "WebSearch,WebFetch",
            "-p",
            "What is the capital of France? Reply with one word only.",
        ])
        .output()
        .map_err(|e| format!("failed to run real claude (2A): {e}"))?;
    let wall_2a = t_2a.elapsed().as_secs_f64();
    let stdout_2a = String::from_utf8_lossy(&out_2a.stdout).trim().to_string();
    let stderr_2a = String::from_utf8_lossy(&out_2a.stderr).trim().to_string();
    println!(
        "  Test 2A rc={:?} wall={:.2} s | stdout={:?}",
        out_2a.status.code(),
        wall_2a,
        stdout_2a
    );
    if !out_2a.status.success() || !stdout_2a.contains("Paris") {
        return Err(format!(
            "Test 2A FAILED: rc={:?} stdout={stdout_2a:?} stderr={stderr_2a:?}",
            out_2a.status.code()
        ));
    }
    let h_after_2a = fetch_health()?;
    let turns_after_2a = h_after_2a["turns"].as_array().map(|a| a.len()).unwrap_or(0);

    // -------------------------------------------------------------------------
    // Test 2B: Real `$HOME/.local/bin/claude` Multi-Turn `Read` Tool-Use Loop + CoW Prefix Hit!
    // -------------------------------------------------------------------------
    println!("\n[Test 2B] Real $HOME/.local/bin/claude Multi-Turn Read Tool-Use Loop + O(1) CoW Prefix Hit...");
    let t_2b = Instant::now();
    let out_2b = Command::new(claude_bin())
        .env("ANTHROPIC_BASE_URL", BASE_URL)
        .env("ANTHROPIC_API_KEY", "crucible-local")
        .env("ANTHROPIC_AUTH_TOKEN", "crucible-local")
        .env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
        .env("CLAUDE_CODE_DISABLE_ARTIFACT", "1")
        .stdin(Stdio::null())
        .args([
            "--model",
            "qwen3.8-flash-next",
            "--no-session-persistence",
            "--strict-mcp-config",
            "--mcp-config",
            mcp_cfg,
            "--allowedTools",
            "Read",
            "--disallowed-tools",
            "WebSearch,WebFetch",
            "-p",
            "Use the Read tool to read /tmp/crucible-v18-canary.txt and reply with the exact token inside.",
        ])
        .output()
        .map_err(|e| format!("failed to run real claude (2B): {e}"))?;
    let wall_2b = t_2b.elapsed().as_secs_f64();
    let stdout_2b = String::from_utf8_lossy(&out_2b.stdout).trim().to_string();
    let stderr_2b = String::from_utf8_lossy(&out_2b.stderr).trim().to_string();
    println!(
        "  Test 2B rc={:?} wall={:.2} s | stdout={:?}",
        out_2b.status.code(),
        wall_2b,
        stdout_2b
    );
    if !out_2b.status.success() || !stdout_2b.contains(CANARY_TOKEN) {
        return Err(format!(
            "Test 2B FAILED: rc={:?} stdout={stdout_2b:?} stderr={stderr_2b:?}",
            out_2b.status.code()
        ));
    }

    let h_after_2b = fetch_health()?;
    let all_turns = h_after_2b["turns"]
        .as_array()
        .ok_or("missing turns telemetry in /health")?;
    let b_turns = &all_turns[turns_after_2a..];
    for t in b_turns {
        println!("  [2B Telemetry] {t}");
    }
    let saw_read_tool = b_turns.iter().any(|t| {
        t["tool_calls"]
            .as_array()
            .map(|a| a.iter().any(|v| v.as_str() == Some("Read")))
            .unwrap_or(false)
    });
    let cow_hit_turn = b_turns.iter().find(|t| {
        t["prefix_cache_hit_tokens"].as_u64().unwrap_or(0) > 0
            && t["cow_fork_us"].as_f64().unwrap_or(1e9) < 1000.0
    });
    if !saw_read_tool {
        return Err(format!("Test 2B did not emit a real Anthropic tool_use Read block: {b_turns:?}"));
    }
    if cow_hit_turn.is_none() {
        return Err(format!(
            "Test 2B Turn 2+ did not hit O(1) CoW prefix cache (< 1000 us): {b_turns:?}"
        ));
    }
    println!(
        "  Test 2B VERIFIED: real Read tool_use -> tool_result -> CoW hit {} tokens in {:.2} us -> exact canary '{}'!",
        cow_hit_turn.unwrap()["prefix_cache_hit_tokens"],
        cow_hit_turn.unwrap()["cow_fork_us"].as_f64().unwrap_or(0.0),
        CANARY_TOKEN
    );

    // -------------------------------------------------------------------------
    // Test 2C: OpenAI `/v1/chat/completions` Streaming SSE
    // -------------------------------------------------------------------------
    println!("\n[Test 2C] OpenAI /v1/chat/completions Streaming SSE...");
    let oai_body = json!({
        "model": "qwen3.8-flash-next",
        "stream": true,
        "max_tokens": 32,
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What is the yield strength of Al6061-T6 in MPa? Reply briefly."}
        ]
    })
    .to_string();
    let t_2c = Instant::now();
    let oai_resp = http_request(
        "POST",
        &format!("{BASE_URL}/v1/chat/completions"),
        &[("Content-Type", "application/json")],
        Some(&oai_body),
        60,
    )?;
    let wall_2c = t_2c.elapsed().as_secs_f64();
    if oai_resp.status != 200 || !oai_resp.body.contains("data: [DONE]") {
        return Err(format!(
            "Test 2C OpenAI SSE FAILED: status={} body={}",
            oai_resp.status, oai_resp.body
        ));
    }
    let mut sse_chunks = 0usize;
    let mut assembled = String::new();
    for line in oai_resp.body.lines() {
        if let Some(d) = line.strip_prefix("data: ") {
            if d == "[DONE]" {
                break;
            }
            if let Ok(v) = serde_json::from_str::<Value>(d) {
                sse_chunks += 1;
                if let Some(piece) = v["choices"][0]["delta"]["content"].as_str() {
                    assembled.push_str(piece);
                }
            }
        }
    }
    if sse_chunks < 3 || assembled.trim().is_empty() {
        return Err(format!(
            "Test 2C OpenAI SSE produced too few chunks ({sse_chunks}): {assembled:?}"
        ));
    }
    println!(
        "  Test 2C PASS: status=200 sse_chunks={} wall={:.2} s | text={:?}",
        sse_chunks,
        wall_2c,
        assembled.trim()
    );

    let h_final = fetch_health()?;
    println!("\n[Final /health Snapshot]\n{}", serde_json::to_string_pretty(&h_final).unwrap());

    // -------------------------------------------------------------------------
    // Graceful SIGTERM Shutdown & Post-Exit `0 MiB` VRAM Verification
    // -------------------------------------------------------------------------
    let _ = fs::remove_file(mcp_cfg);
    let _ = fs::remove_file(CANARY_PATH);
    let rc = guard.shutdown_and_wait()?;
    println!("\n[Shutdown] crucible-serve SIGTERM exit_code={rc}");
    if rc != 0 {
        return Err(format!("crucible-serve exited non-zero on SIGTERM: {rc}"));
    }

    let post_gpus = query_nvidia_smi_vram()?;
    for (bdf, name, mib) in &post_gpus {
        println!("  [Post-Exit VRAM] {bdf} ({name}) = {mib} MiB");
        if *mib != 0 {
            return Err(format!(
                "GPU {bdf} did not return to 0 MiB VRAM after SIGTERM ({mib} MiB)"
            ));
        }
    }

    println!("\nALL V18 DELIVERABLE 2 LIVE DAILY-DRIVER CHECKS PASSED 100%!");
    Ok(())
}
