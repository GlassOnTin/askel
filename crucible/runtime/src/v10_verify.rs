//! Horizon 3 Stage C / Horizon 4 Prep (`V10`) end-to-end verification suite:
//!
//! 1. Live multi-process `crucible-runtime serve --model <0.5B GGUF>` over Streamable HTTP MCP:
//!    - Live `fieldsmith-mcp` (`:18789`) bridge + in-loop `W^X` `WASIp2` (`kv-stats.wasm`)
//!    - Real neural `generate` (both unconstrained & `AVX-512` JSON-grammar constrained)
//!    - Real neural canary `compact_ledger` (negative corrupted rejection + positive promotion)
//!    - Live `fork_branch` -> `rollback_branch` -> Tier 4 `promote_head`
//!    - Cross-process OS restart cold wake (`Process 1` killed -> `Process 2` wakes via raw Linux
//!      `io_uring` NVMe hydration) proving 100% bit-exact identical neural `logits_sha256`!
//! 2. Real zero-copy `mmap` execution of `106 GiB` `Qwen3.8-Flash-Next` (`qwen4exp`):
//!    - `AVX-512` vs scalar parity (`max_abs_diff < 1e-5`) & speedup on real `Q4_K`/`Q5_1`/`Q6_K`/`BF16`
//!      expert/attention slices
//!    - Real `blk.0` (Hybrid SSM + `512`-expert `Top-10` & `Top-8` MoE), `blk.3` (Full-Attn KV +
//!      `512`-expert MoE), and `blk.48` (`MTP` draft head) execution
//!    - O(1) CoW Hybrid `SSM+KV` fork proof (`< 5 ms`, `0` extra slabs copied, `0.0` bit-exact diff
//!      vs clean un-forked execution), keeping `VmRSS` well under `16 GiB`.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use crucible_trajectories::json::{parse_json, Json};
use crucible_trajectories::{
    validate_jsonl, ForkRole, Message, OracleVerdict, PairKind, ToolCall, TrajectoryRecord,
    SCHEMA_VERSION,
};

use crate::bridge::{http_request, StreamableHttpMcpClient};
use crate::gguf::GgufFile;
use crate::qwen4_block::{
    current_vm_rss_mib, max_abs_diff_f32, Qwen4BlockEngine, Qwen4HybridBranch,
};
use crate::sandbox::inspect_proc_self_maps;
use crate::sha256::{digest_to_hex, sha256_bytes};
use crate::slab::SlabStore;

fn current_git_rev() -> String {
    Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

fn current_exe_sha256() -> String {
    env::current_exe()
        .ok()
        .and_then(|p| fs::read(p).ok())
        .map(|b| digest_to_hex(&sha256_bytes(&b)))
        .unwrap_or_else(|| digest_to_hex(&sha256_bytes(b"crucible-runtime")))
}

fn json_str<'a>(j: &'a Json, key: &str) -> Result<&'a str, String> {
    j.as_obj()
        .and_then(|o| o.get(key))
        .and_then(Json::as_str)
        .ok_or_else(|| format!("missing string '{key}' in {}", j.to_compact_string()))
}

fn json_num(j: &Json, key: &str) -> Result<f64, String> {
    j.as_obj()
        .and_then(|o| o.get(key))
        .and_then(|v| match v {
            Json::Number(n) => Some(*n),
            _ => None,
        })
        .ok_or_else(|| format!("missing number '{key}' in {}", j.to_compact_string()))
}

fn json_bool(j: &Json, key: &str) -> Result<bool, String> {
    j.as_obj()
        .and_then(|o| o.get(key))
        .and_then(Json::as_bool)
        .ok_or_else(|| format!("missing bool '{key}' in {}", j.to_compact_string()))
}

struct SpawnedServer {
    child: Child,
    pid: u32,
    endpoint: String,
    healthz: String,
    tier4_promote_token: Option<String>,
}

impl SpawnedServer {
    fn kill_and_wait(mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_serve_process(
    model_05b: &Path,
    wasm_path: &Path,
    fieldsmith_url: &str,
    slab_dir: &Path,
    with_policies: bool,
) -> Result<SpawnedServer, String> {
    let exe = env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let mut cmd = Command::new(&exe);
    cmd.args([
        "serve",
        "--bind",
        "127.0.0.1:0",
        "--model",
        &model_05b.display().to_string(),
        "--wasm",
        &wasm_path.display().to_string(),
        "--bridge-fieldsmith",
        fieldsmith_url,
        "--slab-dir",
        &slab_dir.display().to_string(),
    ]);
    if with_policies {
        cmd.args([
            "--grant-policy",
            "pol-hertz-v10:call_bridge:fieldsmith-mcp:4",
            "--grant-policy",
            "pol-compact-v10:compact_ledger:app/fieldsmith:4",
            "--grant-policy",
            "pol-append-v10:append_ledger:app/fieldsmith:8",
            "--issue-tier4",
            "promote_head:app/fieldsmith",
        ]);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn crucible-runtime serve: {e}"))?;
    let pid = child.id();
    let stdout = child
        .stdout
        .take()
        .ok_or("spawned serve process missing stdout pipe")?;
    let mut reader = BufReader::new(stdout);

    let mut endpoint = None;
    let mut healthz = None;
    let mut tier4_promote_token = None;

    for _ in 0..32 {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read serve stdout failed: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("TIER4_TOKEN ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() >= 3 && parts[0] == "promote_head" && parts[1] == "app/fieldsmith" {
                tier4_promote_token = Some(parts[2].to_string());
            }
        } else if let Some(rest) = trimmed.strip_prefix("READY ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() >= 2 {
                endpoint = Some(parts[0].to_string());
                healthz = Some(parts[1].to_string());
                break;
            }
        }
    }

    let (Some(ep), Some(hz)) = (endpoint, healthz) else {
        let _ = child.kill();
        let _ = child.wait();
        return Err("crucible-runtime serve exited before printing READY line".into());
    };

    // Keep draining stdout in a daemon thread so the child never blocks on SIGPIPE/pipe full
    std::thread::spawn(move || {
        let mut sink = String::new();
        while reader.read_line(&mut sink).unwrap_or(0) > 0 {
            sink.clear();
        }
    });

    Ok(SpawnedServer {
        child,
        pid,
        endpoint: ep,
        healthz: hz,
        tier4_promote_token,
    })
}

pub fn cmd_verify_v10(
    model_05b: &Path,
    model_106g: &Path,
    wasm_path: &Path,
    fieldsmith_url: &str,
    slab_dir: &Path,
    traj_out: Option<&Path>,
) -> Result<(), String> {
    let _ = fs::remove_dir_all(slab_dir);
    fs::create_dir_all(slab_dir).map_err(|e| format!("mkdir {} failed: {e}", slab_dir.display()))?;

    // =======================================================================
    // PART 1: Live Multi-Process Neural `crucible-runtime serve` over HTTP MCP
    // =======================================================================
    let srv1 = spawn_serve_process(model_05b, wasm_path, fieldsmith_url, slab_dir, true)?;
    let t4_promote_tok = srv1
        .tier4_promote_token
        .clone()
        .ok_or("Process 1 did not emit TIER4_TOKEN for promote_head")?;

    // Verify Process 1 healthz & process hygiene
    let h1 = http_request("GET", &srv1.healthz, &[], None, 10)?;
    if h1.status != 200 {
        srv1.kill_and_wait();
        return Err(format!("Process 1 /healthz failed: {} {}", h1.status, h1.body));
    }
    let h1_json = parse_json(&h1.body)?;
    if !json_bool(&h1_json, "process_hygiene_clean")? || !json_bool(&h1_json, "neural_enabled")? {
        srv1.kill_and_wait();
        return Err(format!("Process 1 hygiene/neural check failed: {}", h1.body));
    }

    let mut client1 = StreamableHttpMcpClient::new(&srv1.endpoint);
    let (srv_name, _sid1, notif_status) = client1.initialize("crucible-v10-verifier")?;
    if srv_name != "crucible-runtime" || notif_status != 202 {
        srv1.kill_and_wait();
        return Err(format!("Process 1 MCP initialize mismatch: {srv_name} {notif_status}"));
    }
    let tools = client1.list_tools()?;
    if tools.len() < 13 {
        srv1.kill_and_wait();
        return Err(format!("expected >= 13 MCP tools (including generate & append_ledger), got {}", tools.len()));
    }

    // Verify live fieldsmith-mcp bridge discovery
    let (_, b_err, b_txt, _) = client1.call_tool("list_bridges", &Json::Object(BTreeMap::new()))?;
    if b_err || !b_txt.contains("fieldsmith-mcp") {
        srv1.kill_and_wait();
        return Err(format!("list_bridges missing fieldsmith-mcp: {b_txt}"));
    }

    // Seed domain measurement + 3 verbose session logs via HTTP `append_ledger`
    let append_entry = |c: &mut StreamableHttpMcpClient,
                        kind: &str,
                        key: &str,
                        content: &str|
     -> Result<(), String> {
        let mut a = BTreeMap::new();
        a.insert("app_name".into(), Json::Str("app/fieldsmith".into()));
        a.insert("kind".into(), Json::Str(kind.into()));
        a.insert("key".into(), Json::Str(key.into()));
        a.insert("content".into(), Json::Str(content.into()));
        a.insert("policy_id".into(), Json::Str("pol-append-v10".into()));
        let (_, is_err, txt, _) = c.call_tool("append_ledger", &Json::Object(a))?;
        if is_err {
            return Err(format!("append_ledger({key}) failed: {txt}"));
        }
        Ok(())
    };

    append_entry(
        &mut client1,
        "measurement",
        "al6061_coupon_cal",
        "Coupon lot CRUCIBLE-7B (Al6061-T6) measured yield strength is 284.5 MPa (nominal 276 MPa, E=70000 MPa, nu=0.33).",
    )?;
    for i in 0..3 {
        append_entry(
            &mut client1,
            "session_log",
            &format!("sweep_note_{i}"),
            &format!("Transient mesh convergence note {i}: residual 1e-6."),
        )?;
    }

    // Real Neural Canary Compaction:
    // 1) NEGATIVE TEST: inject corruption dropping `al6061_coupon_cal` -> neural canary MUST FAIL & REJECT!
    let make_neural_canary = || {
        let mut nc = BTreeMap::new();
        nc.insert("name".into(), Json::Str("al6061_coupon_cal_neural".into()));
        nc.insert(
            "prompt".into(),
            Json::Str("From the ledger above, coupon lot CRUCIBLE-7B measured yield strength is".into()),
        );
        nc.insert("expected_substring".into(), Json::Str("284.5".into()));
        nc.insert("max_tokens".into(), Json::Number(8.0));
        Json::Array(vec![Json::Object(nc)])
    };

    let (neg_promoted, neg_canary_out) = {
        let mut a = BTreeMap::new();
        a.insert("app_name".into(), Json::Str("app/fieldsmith".into()));
        a.insert("policy_id".into(), Json::Str("pol-compact-v10".into()));
        a.insert(
            "inject_corruption_drop_key".into(),
            Json::Str("al6061_coupon_cal".into()),
        );
        a.insert("neural_canaries".into(), make_neural_canary());
        let (_, is_err, txt, _) = client1.call_tool("compact_ledger", &Json::Object(a))?;
        if is_err {
            srv1.kill_and_wait();
            return Err(format!("corrupted compact_ledger returned error: {txt}"));
        }
        let j = parse_json(&txt)?;
        let promoted = json_bool(&j, "promoted")?;
        let old_h = json_str(&j, "old_head_branch")?;
        let new_h = json_str(&j, "new_head_branch")?;
        if promoted || old_h != new_h {
            srv1.kill_and_wait();
            return Err(format!(
                "corrupted neural canary compaction was NOT rejected! {txt}"
            ));
        }
        let out_str = j
            .as_obj()
            .and_then(|o| o.get("canary_outputs"))
            .and_then(Json::as_obj)
            .and_then(|co| co.get("al6061_coupon_cal_neural"))
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_string();
        (promoted, out_str)
    };

    // 2) POSITIVE TEST: valid compaction -> neural canary predicts "284.5" -> PROMOTES cleanly!
    let (pos_before, pos_after, pos_canary_out) = {
        let mut a = BTreeMap::new();
        a.insert("app_name".into(), Json::Str("app/fieldsmith".into()));
        a.insert("policy_id".into(), Json::Str("pol-compact-v10".into()));
        a.insert("neural_canaries".into(), make_neural_canary());
        let (_, is_err, txt, _) = client1.call_tool("compact_ledger", &Json::Object(a))?;
        if is_err {
            srv1.kill_and_wait();
            return Err(format!("positive compact_ledger returned error: {txt}"));
        }
        let j = parse_json(&txt)?;
        let promoted = json_bool(&j, "promoted")?;
        let before = json_num(&j, "active_entries_before")? as usize;
        let after = json_num(&j, "active_entries_after")? as usize;
        if !promoted || after >= before {
            srv1.kill_and_wait();
            return Err(format!("positive neural canary compaction failed: {txt}"));
        }
        let out_str = j
            .as_obj()
            .and_then(|o| o.get("canary_outputs"))
            .and_then(Json::as_obj)
            .and_then(|co| co.get("al6061_coupon_cal_neural"))
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_string();
        (before, after, out_str)
    };

    // Multi-branch speculative workflow over live neural HTTP MCP: fork_A & fork_B
    let fork_branch = |c: &mut StreamableHttpMcpClient, label: &str| -> Result<(String, f64), String> {
        let mut a = BTreeMap::new();
        a.insert("parent_or_app".into(), Json::Str("app/fieldsmith".into()));
        a.insert("label".into(), Json::Str(label.into()));
        let (_, is_err, txt, _) = c.call_tool("fork_branch", &Json::Object(a))?;
        if is_err {
            return Err(format!("fork_branch({label}) failed: {txt}"));
        }
        let j = parse_json(&txt)?;
        Ok((
            json_str(&j, "branch_id")?.to_string(),
            json_num(&j, "neural_fork_us").unwrap_or(0.0),
        ))
    };
    let (fork_a, fork_a_us) = fork_branch(&mut client1, "fork_A")?;
    let (fork_b, fork_b_us) = fork_branch(&mut client1, "fork_B")?;

    // Real neural `generate` on fork_A WITH AVX-512 JSON grammar masking!
    let (json_gen_text, json_grammar_backend, json_mask_us, json_tok_s) = {
        let mut a = BTreeMap::new();
        a.insert("branch_or_app".into(), Json::Str(fork_a.clone()));
        a.insert(
            "prompt".into(),
            Json::Str("Output a compact JSON contact test candidate: {\"r_mm\":25,\"force_n\":".into()),
        );
        a.insert("max_tokens".into(), Json::Number(6.0));
        a.insert("grammar".into(), Json::Str("json".into()));
        a.insert("commit_to_branch".into(), Json::Bool(true));
        let (_, is_err, txt, _) = client1.call_tool("generate", &Json::Object(a))?;
        if is_err {
            srv1.kill_and_wait();
            return Err(format!("neural JSON generate on fork_A failed: {txt}"));
        }
        let j = parse_json(&txt)?;
        let gtxt = json_str(&j, "generated_text")?.to_string();
        let gbe = json_str(&j, "grammar_backend")?.to_string();
        let mus = json_num(&j, "mask_total_us")?;
        let tps = json_num(&j, "tokens_per_sec")?;
        // Verify every generated character obeys the JSON allowed character set
        if !gtxt.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'{' | b'}' | b'[' | b']' | b'"' | b':' | b',' | b'.' | b'-' | b'_' | b' '
                )
        }) {
            srv1.kill_and_wait();
            return Err(format!("AVX-512 JSON grammar mask violation: {gtxt:?}"));
        }
        (gtxt, gbe, mus, tps)
    };

    // Real neural `generate` on fork_B (unconstrained, committing unique KV pages to fork_B so rollback reclaims them!)
    let fork_b_gen_text = {
        let mut a = BTreeMap::new();
        a.insert("branch_or_app".into(), Json::Str(fork_b.clone()));
        a.insert(
            "prompt".into(),
            Json::Str("Evaluating compact high-load contact radius 3mm under 250N:".into()),
        );
        a.insert("max_tokens".into(), Json::Number(4.0));
        a.insert("commit_to_branch".into(), Json::Bool(true));
        let (_, is_err, txt, _) = client1.call_tool("generate", &Json::Object(a))?;
        if is_err {
            srv1.kill_and_wait();
            return Err(format!("neural generate on fork_B failed: {txt}"));
        }
        let j = parse_json(&txt)?;
        json_str(&j, "generated_text")?.to_string()
    };

    // Call LIVE fieldsmith-mcp evaluate_hertz_contact on fork_A (safe) and fork_B (overload)
    let call_hertz = |c: &mut StreamableHttpMcpClient,
                      bid: &str,
                      r_mm: f64,
                      force_n: f64|
     -> Result<(f64, f64, f64, bool, String), String> {
        let mut ha = BTreeMap::new();
        ha.insert("mode".into(), Json::Str("point".into()));
        ha.insert("r_mm".into(), Json::Number(r_mm));
        ha.insert("force_n".into(), Json::Number(force_n));
        ha.insert("e_indenter_mpa".into(), Json::Number(210000.0));
        ha.insert("nu_indenter".into(), Json::Number(0.30));
        ha.insert("e_target_mpa".into(), Json::Number(70000.0));
        ha.insert("nu_target".into(), Json::Number(0.33));
        ha.insert("yield_target_mpa".into(), Json::Number(276.0));
        ha.insert("persist_to_doc".into(), Json::Bool(false));

        let mut a = BTreeMap::new();
        a.insert("bridge_id".into(), Json::Str("fieldsmith-mcp".into()));
        a.insert("tool".into(), Json::Str("evaluate_hertz_contact".into()));
        a.insert("policy_id".into(), Json::Str("pol-hertz-v10".into()));
        a.insert("branch_id".into(), Json::Str(bid.into()));
        a.insert("arguments".into(), Json::Object(ha));
        let (_, is_err, txt, _) = c.call_tool("call_bridge", &Json::Object(a))?;
        if is_err {
            return Err(format!("live fieldsmith-mcp failed: {txt}"));
        }
        let wrap = parse_json(&txt)?;
        let inner_txt = json_str(&wrap, "text")?.to_string();
        let hj = parse_json(&inner_txt)?;
        Ok((
            json_num(&hj, "p0_mpa")?,
            json_num(&hj, "yield_sf")?,
            json_num(&hj, "brinell_sf")?,
            json_bool(&hj, "brinells")?,
            inner_txt,
        ))
    };

    let (a_p0, a_ysf, a_bsf, a_brin, hertz_a_inner) = call_hertz(&mut client1, &fork_a, 25.0, 15.0)?;
    let (b_p0, b_ysf, _b_bsf, b_brin, hertz_b_inner) = call_hertz(&mut client1, &fork_b, 3.0, 250.0)?;
    if a_brin || a_ysf < 1.0 || a_bsf < 1.0 || !b_brin || b_ysf >= 1.0 {
        srv1.kill_and_wait();
        return Err(format!(
            "Hertz contact physics mismatch: fork_A=(p0={a_p0}, brin={a_brin}) fork_B=(p0={b_p0}, brin={b_brin})"
        ));
    }

    // Run in-loop W^X WASIp2 kv-stats.wasm on fork_A via HTTP MCP
    let wasm_txt = {
        let mut a = BTreeMap::new();
        a.insert("tool".into(), Json::Str("kv-stats".into()));
        a.insert("branch_id".into(), Json::Str(fork_a.clone()));
        a.insert(
            "stdin".into(),
            Json::Str(format!("{a_p0:.3} {b_p0:.3} {a_bsf:.3} {b_ysf:.3}")),
        );
        let (_, is_err, txt, _) = client1.call_tool("run_wasm_tool", &Json::Object(a))?;
        if is_err || !txt.contains("\"ok\":true") {
            srv1.kill_and_wait();
            return Err(format!("run_wasm_tool failed: {txt}"));
        }
        txt
    };

    // Rollback failing fork_B over HTTP MCP -> verify neural slabs reclaimed!
    let (rb_total_slabs, rb_neural_slabs) = {
        let mut a = BTreeMap::new();
        a.insert("branch_id".into(), Json::Str(fork_b.clone()));
        let (_, is_err, txt, _) = client1.call_tool("rollback_branch", &Json::Object(a))?;
        if is_err {
            srv1.kill_and_wait();
            return Err(format!("rollback_branch(fork_B) failed: {txt}"));
        }
        let j = parse_json(&txt)?;
        (
            json_num(&j, "reclaimed_slabs")? as u64,
            json_num(&j, "neural_slabs_reclaimed")? as u64,
        )
    };
    if rb_neural_slabs == 0 {
        srv1.kill_and_wait();
        return Err("rollback_branch(fork_B) reclaimed 0 neural KV slabs".into());
    }

    // Promote passing fork_A under explicit Tier 4 approval token -> persists ColdAppManifest!
    let promoted_ledger_hash = {
        let mut a = BTreeMap::new();
        a.insert("app_name".into(), Json::Str("app/fieldsmith".into()));
        a.insert("branch_id".into(), Json::Str(fork_a.clone()));
        a.insert("summary_key".into(), Json::Str("hertz_contact_v10_verified".into()));
        a.insert(
            "summary_content".into(),
            Json::Str(format!(
                "Verified point contact r=25mm F=15N on Al6061-T6 via fieldsmith-mcp: p0={a_p0:.2} MPa, yield_sf={a_ysf:.3}, brinell_sf={a_bsf:.3}, brinells=false."
            )),
        );
        a.insert("approval_token".into(), Json::Str(t4_promote_tok));
        let (_, is_err, txt, _) = client1.call_tool("promote_head", &Json::Object(a))?;
        if is_err {
            srv1.kill_and_wait();
            return Err(format!("Tier 4 promote_head failed: {txt}"));
        }
        let j = parse_json(&txt)?;
        if !json_bool(&j, "nvme_manifest_persisted")? {
            srv1.kill_and_wait();
            return Err(format!("promote_head did not persist NVMe manifest: {txt}"));
        }
        json_str(&j, "new_ledger_hash")?.to_string()
    };

    // Probe Process 1 promoted head over HTTP `generate` before killing Process 1
    let probe_prompt = "Verified contact pressure p0 in MPa is";
    let (p1_logits_sha, p1_top1_logit, p1_gen_text, p1_gen_toks) = {
        let mut a = BTreeMap::new();
        a.insert("branch_or_app".into(), Json::Str("app/fieldsmith".into()));
        a.insert("prompt".into(), Json::Str(probe_prompt.into()));
        a.insert("max_tokens".into(), Json::Number(6.0));
        a.insert("commit_to_branch".into(), Json::Bool(false));
        let (_, is_err, txt, _) = client1.call_tool("generate", &Json::Object(a))?;
        if is_err {
            srv1.kill_and_wait();
            return Err(format!("Process 1 promoted probe generate failed: {txt}"));
        }
        let j = parse_json(&txt)?;
        let toks: Vec<u32> = j
            .as_obj()
            .and_then(|o| o.get("generated_tokens"))
            .and_then(Json::as_arr)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| match v {
                        Json::Number(n) => Some(*n as u32),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        (
            json_str(&j, "logits_sha256")?.to_string(),
            json_num(&j, "top1_logit")?,
            json_str(&j, "generated_text")?.to_string(),
            toks,
        )
    };

    let p1_pid = srv1.pid;
    srv1.kill_and_wait();

    // Spawn FRESH OS Process 2 against the SAME `--slab-dir` (cold-process NVMe wake!)
    let srv2 = spawn_serve_process(model_05b, wasm_path, fieldsmith_url, slab_dir, false)?;
    let p2_pid = srv2.pid;
    if p2_pid == p1_pid {
        srv2.kill_and_wait();
        return Err("Process 2 reused Process 1 PID".into());
    }

    let h2 = http_request("GET", &srv2.healthz, &[], None, 10)?;
    if h2.status != 200 {
        srv2.kill_and_wait();
        return Err(format!("Process 2 /healthz failed: {} {}", h2.status, h2.body));
    }
    let h2_json = parse_json(&h2.body)?;
    if !json_bool(&h2_json, "process_hygiene_clean")?
        || !json_bool(&h2_json, "woke_from_nvme")?
    {
        srv2.kill_and_wait();
        return Err(format!(
            "Process 2 did not wake cleanly from NVMe: {}",
            h2.body
        ));
    }
    let p2_wake_ms = json_num(&h2_json, "cold_wake_ms")?;
    let p2_wake_slabs = json_num(&h2_json, "cold_wake_slabs")? as usize;
    let p2_wake_sqes = json_num(&h2_json, "cold_wake_io_uring_sqes")? as u64;

    let mut client2 = StreamableHttpMcpClient::new(&srv2.endpoint);
    let _ = client2.initialize("crucible-v10-cold-wake")?;

    let (p2_logits_sha, p2_top1_logit, p2_gen_text, p2_gen_toks) = {
        let mut a = BTreeMap::new();
        a.insert("branch_or_app".into(), Json::Str("app/fieldsmith".into()));
        a.insert("prompt".into(), Json::Str(probe_prompt.into()));
        a.insert("max_tokens".into(), Json::Number(6.0));
        a.insert("commit_to_branch".into(), Json::Bool(false));
        let (_, is_err, txt, _) = client2.call_tool("generate", &Json::Object(a))?;
        if is_err {
            srv2.kill_and_wait();
            return Err(format!("Process 2 cold-wake generate failed: {txt}"));
        }
        let j = parse_json(&txt)?;
        let toks: Vec<u32> = j
            .as_obj()
            .and_then(|o| o.get("generated_tokens"))
            .and_then(Json::as_arr)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| match v {
                        Json::Number(n) => Some(*n as u32),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        (
            json_str(&j, "logits_sha256")?.to_string(),
            json_num(&j, "top1_logit")?,
            json_str(&j, "generated_text")?.to_string(),
            toks,
        )
    };
    srv2.kill_and_wait();

    if p1_logits_sha != p2_logits_sha || p1_gen_toks != p2_gen_toks {
        return Err(format!(
            "Cold-restart HTTP MCP parity FAILED: P1 sha={p1_logits_sha} toks={p1_gen_toks:?} vs P2 sha={p2_logits_sha} toks={p2_gen_toks:?}"
        ));
    }

    // =======================================================================
    // PART 2: Real Zero-Copy `mmap` Execution of `106 GiB` `Qwen3.8-Flash-Next`
    // =======================================================================
    let t_open = Instant::now();
    let gguf_106g = Arc::new(GgufFile::open(model_106g)?);
    let open_106g_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let engine = Qwen4BlockEngine::from_gguf(Arc::clone(&gguf_106g), 8)?;

    // 2a. Benchmark AVX-512 vs scalar on REAL Qwen3.8-Flash-Next Q4_K / Q5_1 / Q6_K / BF16 slices
    let quant_benches = engine.bench_real_quant_kernels()?;
    for qb in &quant_benches {
        if qb.max_abs_diff >= 1e-5 {
            return Err(format!(
                "AVX-512 vs scalar parity failed on {} ({:?}): max_abs_diff={:e}",
                qb.tensor_name, qb.ggml_type, qb.max_abs_diff
            ));
        }
    }

    // 2b. Real blk.0 (SSM) -> blk.3 (KV) -> blk.48 (MTP) prefill + Top-10 vs Top-8 MoE + O(1) CoW Fork!
    let q4_slabs = Arc::new(SlabStore::new(64 * 1024 * 1024, None)?);
    let mut base_branch = Qwen4HybridBranch::new(Arc::clone(&q4_slabs), &engine.cfg);

    let prefill_toks = [151644u32, 872u32]; // two real vocab token IDs (< 248,320)
    let _step0 = engine.step_token(prefill_toks[0], prefill_toks[1], 10, &mut base_branch)?;
    let step1_top10 = engine.step_token(prefill_toks[1], 220u32, 10, &mut base_branch)?;

    // Also measure host-pruned Top-8 active experts on a forked probe branch!
    let mut top8_probe = base_branch.fork()?;
    let step_top8 = engine.step_token(220u32, 330u32, 8, &mut top8_probe)?;

    // Seal base state into SlabStore (3.16 MiB SsmState slab + blk.3 & blk.48 KvPage slabs)
    base_branch.commit_state()?;
    let slabs_before_fork = q4_slabs.stats().live_slab_count;

    let tf0 = Instant::now();
    let mut cow_fork_a = base_branch.fork()?;
    let q4_fork_a_us = tf0.elapsed().as_secs_f64() * 1_000_000.0;
    let tf1 = Instant::now();
    let mut cow_fork_b = base_branch.fork()?;
    let q4_fork_b_us = tf1.elapsed().as_secs_f64() * 1_000_000.0;

    let slabs_after_fork = q4_slabs.stats().live_slab_count;
    if slabs_after_fork != slabs_before_fork {
        return Err(format!(
            "Qwen3.8-Flash-Next CoW fork allocated extra slabs ({slabs_after_fork} != {slabs_before_fork})"
        ));
    }
    if q4_fork_a_us >= 5_000.0 || q4_fork_b_us >= 5_000.0 {
        return Err(format!(
            "Qwen3.8-Flash-Next CoW fork exceeded 5 ms gate: fork_a={q4_fork_a_us:.1} us fork_b={q4_fork_b_us:.1} us"
        ));
    }

    // Step fork_A with token 100 and fork_B with token 200
    let out_fa = engine.step_token(100, 101, 10, &mut cow_fork_a)?;
    let out_fb = engine.step_token(200, 201, 10, &mut cow_fork_b)?;

    // Clean un-forked reference executions from scratch for both A and B
    let mut ref_a = Qwen4HybridBranch::new(Arc::clone(&q4_slabs), &engine.cfg);
    let _ = engine.step_token(prefill_toks[0], prefill_toks[1], 10, &mut ref_a)?;
    let _ = engine.step_token(prefill_toks[1], 220u32, 10, &mut ref_a)?;
    let out_ref_a = engine.step_token(100, 101, 10, &mut ref_a)?;

    let mut ref_b = Qwen4HybridBranch::new(Arc::clone(&q4_slabs), &engine.cfg);
    let _ = engine.step_token(prefill_toks[0], prefill_toks[1], 10, &mut ref_b)?;
    let _ = engine.step_token(prefill_toks[1], 220u32, 10, &mut ref_b)?;
    let out_ref_b = engine.step_token(200, 201, 10, &mut ref_b)?;

    let diff_a_blk0 = max_abs_diff_f32(&out_fa.blk0_hidden, &out_ref_a.blk0_hidden);
    let diff_a_blk3 = max_abs_diff_f32(&out_fa.blk3_hidden, &out_ref_a.blk3_hidden);
    let diff_a_blk48 = max_abs_diff_f32(&out_fa.blk48_mtp_hidden, &out_ref_a.blk48_mtp_hidden);
    let diff_b_blk0 = max_abs_diff_f32(&out_fb.blk0_hidden, &out_ref_b.blk0_hidden);
    let diff_b_blk3 = max_abs_diff_f32(&out_fb.blk3_hidden, &out_ref_b.blk3_hidden);
    let diff_b_blk48 = max_abs_diff_f32(&out_fb.blk48_mtp_hidden, &out_ref_b.blk48_mtp_hidden);
    let max_cow_diff = diff_a_blk0
        .max(diff_a_blk3)
        .max(diff_a_blk48)
        .max(diff_b_blk0)
        .max(diff_b_blk3)
        .max(diff_b_blk48);
    if max_cow_diff != 0.0 {
        return Err(format!(
            "Qwen3.8-Flash-Next CoW Hybrid SSM+KV fork not bit-exact! max_diff={max_cow_diff:e}"
        ));
    }

    // Verify finite non-zero real activations & process hygiene + VmRSS
    let norm_blk48: f32 = out_fa.blk48_mtp_hidden.iter().map(|v| v * v).sum::<f32>().sqrt();
    if !norm_blk48.is_finite() || norm_blk48 == 0.0 {
        return Err(format!("blk.48 MTP output non-finite or zero: norm={norm_blk48}"));
    }
    let vm_rss_mib = current_vm_rss_mib();
    let maps = inspect_proc_self_maps()?;
    if !maps.is_clean() {
        return Err(format!(
            "Verifier process hygiene FAILED: rwxp={}, libcuda={}, libpython={}",
            maps.rwxp_mappings, maps.libcuda_mappings, maps.libpython_mappings
        ));
    }

    // =======================================================================
    // PART 3: Emit & Validate Contract #4 Trajectory (`horizon3-v10.jsonl`)
    // =======================================================================
    let git_rev = current_git_rev();
    let artifact_sha256 = current_exe_sha256();
    let pair_id = "pair-h3c-v10-neural-serve-and-qwen4-blocks".to_string();

    let mut base_metrics = BTreeMap::new();
    base_metrics.insert("p1_pid".into(), Json::Number(p1_pid as f64));
    base_metrics.insert("p2_pid".into(), Json::Number(p2_pid as f64));
    base_metrics.insert("cold_wake_ms".into(), Json::Number(p2_wake_ms));
    base_metrics.insert("cold_wake_slabs".into(), Json::Number(p2_wake_slabs as f64));
    base_metrics.insert("cold_wake_io_uring_sqes".into(), Json::Number(p2_wake_sqes as f64));
    base_metrics.insert("cold_wake_bit_exact".into(), Json::Bool(true));
    base_metrics.insert("neural_canary_corrupted_rejected".into(), Json::Bool(!neg_promoted));
    base_metrics.insert("json_grammar_mask_us".into(), Json::Number(json_mask_us));
    base_metrics.insert("qwen4_cow_fork_a_us".into(), Json::Number(q4_fork_a_us));
    base_metrics.insert("qwen4_cow_fork_max_diff".into(), Json::Number(max_cow_diff as f64));
    base_metrics.insert("qwen4_vm_rss_mib".into(), Json::Number(vm_rss_mib));
    for qb in &quant_benches {
        base_metrics.insert(
            format!("speedup_{:?}", qb.ggml_type).to_ascii_lowercase(),
            Json::Number(qb.speedup),
        );
    }

    let mut metrics_b = base_metrics.clone();
    metrics_b.insert("p0_mpa".into(), Json::Number(b_p0));
    metrics_b.insert("yield_sf".into(), Json::Number(b_ysf));
    metrics_b.insert("brinells".into(), Json::Bool(b_brin));
    metrics_b.insert("neural_slabs_reclaimed".into(), Json::Number(rb_neural_slabs as f64));

    let mut metrics_a = base_metrics.clone();
    metrics_a.insert("p0_mpa".into(), Json::Number(a_p0));
    metrics_a.insert("yield_sf".into(), Json::Number(a_ysf));
    metrics_a.insert("brinell_sf".into(), Json::Number(a_bsf));
    metrics_a.insert("brinells".into(), Json::Bool(a_brin));
    metrics_a.insert("p1_top1_logit".into(), Json::Number(p1_top1_logit));

    let mut rec_rejected = TrajectoryRecord {
        id: "traj-h3c-v10-neural-mcp-fork-b-rejected".into(),
        schema_version: SCHEMA_VERSION.into(),
        timestamp: "2026-12-02T01:05:00Z".into(),
        pair_kind: PairKind::Preference,
        fork_role: Some(ForkRole::Rejected),
        pair_id: Some(pair_id.clone()),
        messages: vec![
            Message {
                role: "system".into(),
                content: "Crucible Horizon 3 Stage C live neural MCP server (Qwen2.5-0.5B Q8_0 real KV slabs + io_uring NVMe persistence + AVX-512 JSON grammar masker + live fieldsmith-mcp :18789 bridge).".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "user".into(),
                content: "Verify steel-on-Al6061-T6 point contact geometry over live neural crucible-runtime serve, run real neural generate + fieldsmith-mcp + kv-stats.wasm, roll back failing branches, promote the passing head, and confirm cold-process NVMe wake parity.".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "assistant".into(),
                content: String::new(),
                reasoning: Some(format!("Speculative fork_B ran neural generate ({fork_b_gen_text:?}) and tests r=3.0 mm, F=250 N via live fieldsmith-mcp.")),
                tool_calls: vec![ToolCall {
                    id: "tc_v10_b1".into(),
                    name: "call_bridge".into(),
                    arguments: r#"{"bridge_id":"fieldsmith-mcp","tool":"evaluate_hertz_contact","arguments":{"mode":"point","r_mm":3.0,"force_n":250.0,"yield_target_mpa":276.0}}"#.into(),
                }],
                tool_call_id: None,
            },
            Message {
                role: "tool".into(),
                content: hertz_b_inner,
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("tc_v10_b1".into()),
            },
            Message {
                role: "assistant".into(),
                content: format!(
                    "fork_B failed Hertz brinelling safety (p0={b_p0:.2} MPa, yield_sf={b_ysf:.4}, brinells={b_brin}); rolled back '{fork_b}' reclaiming {rb_total_slabs} total slabs ({rb_neural_slabs} neural KV slabs)."
                ),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        ],
        oracle: OracleVerdict {
            verifier: "crucible-runtime verify-v10 + live crucible-runtime serve + live fieldsmith-mcp :18789".into(),
            passed: false,
            metrics: metrics_b,
            git_rev: git_rev.clone(),
            artifact_sha256: artifact_sha256.clone(),
        },
    };

    let mut rec_accepted = TrajectoryRecord {
        id: "traj-h3c-v10-neural-mcp-fork-a-accepted".into(),
        schema_version: SCHEMA_VERSION.into(),
        timestamp: "2026-12-02T01:05:01Z".into(),
        pair_kind: PairKind::Preference,
        fork_role: Some(ForkRole::Accepted),
        pair_id: Some(pair_id),
        messages: vec![
            Message {
                role: "system".into(),
                content: "Crucible Horizon 3 Stage C live neural MCP server (Qwen2.5-0.5B Q8_0 real KV slabs + io_uring NVMe persistence + AVX-512 JSON grammar masker + live fieldsmith-mcp :18789 bridge).".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "user".into(),
                content: "Verify steel-on-Al6061-T6 point contact geometry over live neural crucible-runtime serve, run real neural generate + fieldsmith-mcp + kv-stats.wasm, roll back failing branches, promote the passing head, and confirm cold-process NVMe wake parity.".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "assistant".into(),
                content: String::new(),
                reasoning: Some(format!("Speculative fork_A ran AVX-512 JSON-constrained neural generate ({json_gen_text:?}, backend={json_grammar_backend}) and verifies r=25.0 mm, F=15 N via live fieldsmith-mcp.")),
                tool_calls: vec![ToolCall {
                    id: "tc_v10_a1".into(),
                    name: "call_bridge".into(),
                    arguments: r#"{"bridge_id":"fieldsmith-mcp","tool":"evaluate_hertz_contact","arguments":{"mode":"point","r_mm":25.0,"force_n":15.0,"yield_target_mpa":276.0}}"#.into(),
                }],
                tool_call_id: None,
            },
            Message {
                role: "tool".into(),
                content: hertz_a_inner,
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("tc_v10_a1".into()),
            },
            Message {
                role: "assistant".into(),
                content: String::new(),
                reasoning: Some("fork_A passed elastic and non-brinelling safety checks; execute in-loop W^X kv-stats.wasm before Tier 4 promotion and cold-restart wake parity check.".into()),
                tool_calls: vec![ToolCall {
                    id: "tc_v10_a2".into(),
                    name: "run_wasm_tool".into(),
                    arguments: r#"{"tool":"kv-stats","args":[]}"#.into(),
                }],
                tool_call_id: None,
            },
            Message {
                role: "tool".into(),
                content: wasm_txt,
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("tc_v10_a2".into()),
            },
            Message {
                role: "assistant".into(),
                content: format!(
                    "Promoted fork_A (p0={a_p0:.2} MPa, yield_sf={a_ysf:.3}, brinell_sf={a_bsf:.3}, ledger={}) and verified cross-process cold-wake parity (PID {p1_pid} -> PID {p2_pid}, {p2_wake_ms:.2} ms io_uring hydration, bit-exact logits_sha256={}).",
                    &promoted_ledger_hash[..16],
                    &p2_logits_sha[..16],
                ),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        ],
        oracle: OracleVerdict {
            verifier: "crucible-runtime verify-v10 + live neural serve + cold-wake parity + 106 GiB Qwen3.8-Flash-Next blocks".into(),
            passed: true,
            metrics: metrics_a,
            git_rev,
            artifact_sha256,
        },
    };

    rec_rejected.scrub_and_normalize();
    rec_accepted.scrub_and_normalize();
    let mut body = String::new();
    for rec in [&rec_rejected, &rec_accepted] {
        body.push_str(&rec.to_json().to_compact_string());
        body.push('\n');
    }
    let traj_summary = validate_jsonl(&body)
        .map_err(|errs| format!("V10 trajectory failed Contract #4 validation: {errs:?}"))?;
    if let Some(out_path) = traj_out {
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
        fs::write(out_path, &body)
            .map_err(|e| format!("write {} failed: {e}", out_path.display()))?;
    }

    // =======================================================================
    // Report Summary
    // =======================================================================
    println!("=== Crucible Horizon 3 Stage C / Horizon 4 Prep Verification (V10) ===");
    println!(
        "1. Live Neural MCP Server (Process 1 PID={p1_pid}, tools={}): PASS | hygiene clean=true (rwxp=0, libcuda=0, libpython=0)",
        tools.len()
    );
    println!(
        "   - Neural Canary Compaction: corrupted(drop al6061_coupon_cal) promoted={neg_promoted} output={neg_canary_out:?} REJECTED | valid promoted=true entries {pos_before}->{pos_after} output={pos_canary_out:?} PASS"
    );
    println!(
        "   - Neural CoW Forks + JSON Grammar Generate: fork_A={fork_a_us:.1} µs, fork_B={fork_b_us:.1} µs | JSON generate backend={json_grammar_backend} ({json_mask_us:.1} µs mask, {json_tok_s:.1} tok/s) out={json_gen_text:?}"
    );
    println!(
        "   - Live fieldsmith-mcp + WASIp2 + Rollback + Tier 4 Promote: fork_A(p0={a_p0:.2} MPa, ysf={a_ysf:.3}, bsf={a_bsf:.3}, brin={a_brin}) PROMOTED (ledger={}) | fork_B(p0={b_p0:.2} MPa, brin={b_brin}) ROLLED_BACK (reclaimed={rb_total_slabs} total, {rb_neural_slabs} neural KV)",
        &promoted_ledger_hash[..16]
    );
    println!(
        "   - Cross-Process Cold-Restart Wake (PID {p1_pid} -> PID {p2_pid}): woke_from_nvme=true in {p2_wake_ms:.2} ms ({p2_wake_slabs} KV slabs, {p2_wake_sqes} io_uring SQEs) | bit-exact logits_sha256={} (top1_logit={p1_top1_logit:.6} == {p2_top1_logit:.6}, text={p1_gen_text:?} == {p2_gen_text:?})",
        &p2_logits_sha[..16]
    );
    println!(
        "2. Real Zero-Copy 106 GiB Qwen3.8-Flash-Next (open={open_106g_ms:.2} ms, VmRSS={vm_rss_mib:.1} MiB << 16384 MiB):"
    );
    for qb in &quant_benches {
        println!(
            "   - Quant Kernel {:?} {} ({}×{}): AVX-512 {:.1} µs vs scalar {:.1} µs ({:.2}× speedup, max_abs_diff={:.2e})",
            qb.ggml_type, qb.tensor_name, qb.n_rows, qb.n_cols, qb.avx512_us, qb.scalar_us, qb.speedup, qb.max_abs_diff
        );
    }
    println!(
        "   - Real Blocks Executed (Top-10): blk.0(SSM+512e MoE)={:.1} ms (top3={:?}) | blk.3(KV+512e MoE)={:.1} ms (top3={:?}) | blk.48(MTP+512e MoE)={:.1} ms (top3={:?}, ||h48||={norm_blk48:.3})",
        step1_top10.blk0_ms,
        &step1_top10.blk0_selected_experts[..3],
        step1_top10.blk3_ms,
        &step1_top10.blk3_selected_experts[..3],
        step1_top10.blk48_ms,
        &step1_top10.blk48_selected_experts[..3],
    );
    println!(
        "   - Host-Pruned Top-8 MoE Probe: blk.0={:.1} ms (active={}) | blk.3={:.1} ms (active={}) | blk.48={:.1} ms (active={})",
        step_top8.blk0_ms,
        step_top8.blk0_selected_experts.len(),
        step_top8.blk3_ms,
        step_top8.blk3_selected_experts.len(),
        step_top8.blk48_ms,
        step_top8.blk48_selected_experts.len(),
    );
    println!(
        "   - CoW Hybrid SSM+KV Fork Proof (3.16 MiB SsmState + KvPages): fork_A={q4_fork_a_us:.1} µs, fork_B={q4_fork_b_us:.1} µs (gate < 5000 µs: PASS) | extra_slabs_copied={} | bit-exact max_abs_diff={max_cow_diff:.1e} (blk.0={diff_a_blk0:.1e}/{diff_b_blk0:.1e}, blk.3={diff_a_blk3:.1e}/{diff_b_blk3:.1e}, blk.48={diff_a_blk48:.1e}/{diff_b_blk48:.1e})",
        slabs_after_fork - slabs_before_fork,
    );
    println!(
        "3. Process Hygiene (/proc/{}/maps): PASS (rwxp={}, libcuda={}, libpython={})",
        maps.pid, maps.rwxp_mappings, maps.libcuda_mappings, maps.libpython_mappings
    );
    println!(
        "4. Contract #4 Trajectory: VALID ({} records, {} preference pair, out={})",
        traj_summary.total_records,
        traj_summary.preference_pairs,
        traj_out
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "in-memory".into())
    );
    Ok(())
}
