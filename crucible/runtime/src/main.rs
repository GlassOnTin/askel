use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::sync::Arc;
use std::time::Instant;

use crucible_runtime::bridge::{
    http_request, BridgeDescriptor, BridgeRegistry, StreamableHttpMcpClient,
};
use crucible_runtime::consent::{ConsentEnforcer, ConsentTier};
use crucible_runtime::mcp_server::{
    spawn_mcp_server, spawn_mcp_server_with_policy, CrucibleRuntime, HttpSecurityPolicy,
};
use crucible_runtime::sandbox::{inspect_proc_self_maps, Wasip2Sandbox};
use crucible_runtime::sha256::{digest_to_hex, sha256_bytes};
use crucible_runtime::simd_tok::{
    mask_and_score_logits, mask_and_score_logits_scalar, route_request, BpeTokenizer, InputSpan,
    RouteTier,
};
use crucible_runtime::slab::{SlabKind, SlabStore};
use crucible_runtime::state_tree::{
    DomainCanary, HybridModelProfile, HybridStateTree, LedgerEntryKind,
};
use crucible_runtime::remote_limb::{RemoteApiLimb, UpstreamConfig, UpstreamFormat};
use crucible_runtime::v10_verify::cmd_verify_v10;
use crucible_runtime::v11_verify::cmd_verify_v11;
use crucible_runtime::v18_verify::cmd_verify_v18;
use crucible_runtime::v19_verify::cmd_verify_v19;
use crucible_runtime::v20_verify::cmd_verify_v20;
use crucible_runtime::v9_verify::{
    cmd_cold_compile, cmd_cold_wake, cmd_verify_v9, DEFAULT_LLAMA_BIN_DIR, DEFAULT_MODEL_05B,
    DEFAULT_MODEL_106G, DEFAULT_MODEL_15B,
};
use crucible_trajectories::json::{parse_json, Json};
use crucible_trajectories::{
    validate_jsonl, ForkRole, Message, OracleVerdict, PairKind, ToolCall, TrajectoryRecord,
    SCHEMA_VERSION,
};

fn usage() {
    eprintln!(
        "crucible-runtime — Horizon 3 resident tensor substrate (CoW Hybrid KV+SSM State Trees, AVX-512 PDA grammar masker, in-loop W^X WASIp2, native Streamable HTTP MCP)

USAGE:
  crucible-runtime serve [--bind 127.0.0.1:18790] [--allow-non-loopback] [--auth-token <TOKEN>] [--model <GGUF>] [--upstream-url http://...] [--upstream-format openai|anthropic] [--upstream-model <NAME>] [--upstream-api-key-env <ENV>] [--wasm artifacts/kv-stats.wasm] [--bridge-fieldsmith http://127.0.0.1:18789/mcp] [--bridge-haven http://127.0.0.1:8788/mcp] [--bridge-extra id=url] [--slab-dir .cache/runtime-slabs] [--grant-policy id:action:target:max_calls] [--issue-tier4 action:target]
  crucible-runtime verify-v8 [--wasm artifacts/kv-stats.wasm] [--bridge-fieldsmith http://127.0.0.1:18789/mcp] [--slab-dir .cache/v8-slabs] [--trajectory-out forge/trajectories/horizon3-v8.jsonl]
  crucible-runtime verify-v9 [--model-05b <GGUF>] [--model-15b <GGUF>] [--model-106g <GGUF>] [--llama-bin-dir <DIR>] [--slab-dir .cache/v9-cold-slabs] [--trajectory-out forge/trajectories/horizon3-v9.jsonl]
  crucible-runtime verify-v10 [--model-05b <GGUF>] [--model-106g <GGUF>] [--wasm artifacts/kv-stats.wasm] [--bridge-fieldsmith http://127.0.0.1:18789/mcp] [--slab-dir .cache/v10-serve-slabs] [--trajectory-out forge/trajectories/horizon3-v10.jsonl]
  crucible-runtime verify-v11 [--model-05b <GGUF>] [--model-15b <GGUF>] [--model-106g <GGUF>] [--llama-bin-dir <DIR>] [--wasm artifacts/kv-stats.wasm] [--bridge-fieldsmith http://127.0.0.1:18789/mcp] [--bridge-haven http://127.0.0.1:8788/mcp] [--slab-dir .cache/v11-serve-slabs] [--trajectory-out forge/trajectories/horizon3-v11.jsonl]
  crucible-runtime verify-v18 [--wasm artifacts/statement-parse.wasm]
  crucible-runtime verify-v19 [--wasm artifacts/statement-parse.wasm]
  crucible-runtime verify-v20 [--wasm artifacts/statement-parse.wasm]
  crucible-runtime cold-compile --model <GGUF> --slab-dir <DIR> [--app app/bench]
  crucible-runtime cold-wake --model <GGUF> --slab-dir <DIR> [--app app/bench]"
    );
}

fn summarize(samples: &mut [f64]) -> (f64, f64, f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let min = samples[0];
    let max = samples[n - 1];
    let med = if n % 2 == 1 {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    };
    let p95 = samples[((n - 1) * 95) / 100];
    (min, med, p95, max)
}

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

fn build_runtime_with_probe_mode(
    wasm_path: &Path,
    fieldsmith_endpoint: &str,
    slab_dir: Option<PathBuf>,
    require_fieldsmith: bool,
) -> Result<(Arc<CrucibleRuntime>, (usize, usize, f64), (String, usize)), String> {
    let slabs = Arc::new(SlabStore::new(32 * 1024 * 1024, slab_dir)?);
    let mut tree = HybridStateTree::new(Arc::clone(&slabs));
    let model_v1 = digest_to_hex(&sha256_bytes(b"Qwen3.8-Flash-Next-checkpoint-v1"));
    tree.create_app(
        "app/fieldsmith",
        HybridModelProfile::qwen3_8_flash_next(),
        &model_v1,
        "Base Root: SI units (mm, N, MPa); verify contact stress via live fieldsmith-mcp bridge before promotion.",
    )?;

    let sandbox = Arc::new(Wasip2Sandbox::new()?);
    let wasm_meta = if wasm_path.is_file() {
        sandbox.load_component_file("kv-stats", wasm_path)?
    } else {
        (0, 0, 0.0)
    };

    let mut bridges = BridgeRegistry::new();
    bridges.register(BridgeDescriptor {
        id: "fieldsmith-mcp".into(),
        kind: "engineering_physics_verifier".into(),
        endpoint: fieldsmith_endpoint.to_string(),
        transport: "streamable-http-mcp".into(),
        description: "Live multiphysics CAD/FEA/Hertzian contact/RF verifier".into(),
        consent_tier: ConsentTier::Tier3StandingPolicy,
        reachable: false,
        http_status: None,
        jsonrpc_error_code: None,
        last_error: None,
        discovered_tools: None,
        server_name: None,
    });
    let probe_info = if require_fieldsmith {
        bridges.probe_bridge("fieldsmith-mcp")?
    } else {
        bridges
            .probe_bridge("fieldsmith-mcp")
            .unwrap_or_else(|_| ("offline".into(), 0))
    };

    let consent = ConsentEnforcer::new();
    let runtime = Arc::new(CrucibleRuntime::new(tree, consent, bridges, sandbox));
    Ok((runtime, wasm_meta, probe_info))
}

fn build_runtime(
    wasm_path: &Path,
    fieldsmith_endpoint: &str,
    slab_dir: Option<PathBuf>,
) -> Result<(Arc<CrucibleRuntime>, (usize, usize, f64), (String, usize)), String> {
    build_runtime_with_probe_mode(wasm_path, fieldsmith_endpoint, slab_dir, true)
}

#[allow(clippy::too_many_arguments)]
fn cmd_serve(
    bind_addr: &str,
    http_policy: HttpSecurityPolicy,
    model_opt: Option<&Path>,
    upstream_cfg: Option<UpstreamConfig>,
    wasm_path: &Path,
    fieldsmith_endpoint: &str,
    haven_endpoint_opt: Option<&str>,
    extra_bridges: &[String],
    slab_dir: Option<PathBuf>,
    grant_policies: &[String],
    issue_tier4: &[String],
) -> Result<(), String> {
    use std::io::Write;
    // Enforce loopback-only bind policy BEFORE initializing runtime!
    crucible_runtime::mcp_server::validate_bind_policy(bind_addr, &http_policy)?;
    let (runtime, (w_len, cw_len, aot_ms), (srv_name, tool_cnt)) =
        build_runtime_with_probe_mode(wasm_path, fieldsmith_endpoint, slab_dir.clone(), false)?;
    if let Some(ref ucfg) = upstream_cfg {
        // Validate upstream URL against banking origin deny-list before serving!
        let _ = RemoteApiLimb::new(ucfg.clone())?;
        runtime.set_studio_backend_label(format!(
            "RemoteApiLimb ({} {}, privacy egress guard active)",
            ucfg.format.as_str(),
            ucfg.model
        ));
    }

    // Register optional Haven dual-bridge and any extra bridges (non-fatal probe!)
    {
        let mut g = runtime.inner.lock().unwrap();
        if let Some(haven_url) = haven_endpoint_opt {
            g.bridges.register(BridgeDescriptor {
                id: "haven-mcp".into(),
                kind: "personal_device_bridge".into(),
                endpoint: haven_url.to_string(),
                transport: "streamable-http-mcp".into(),
                description: "Haven personal device / clipboard / consent bridge".into(),
                consent_tier: ConsentTier::Tier3StandingPolicy,
                reachable: false,
                http_status: None,
                jsonrpc_error_code: None,
                last_error: None,
                discovered_tools: None,
                server_name: None,
            });
            let _ = g.bridges.probe_bridge_live("haven-mcp");
        }
        for spec in extra_bridges {
            if let Some((bid, url)) = spec.split_once('=') {
                g.bridges.register(BridgeDescriptor {
                    id: bid.to_string(),
                    kind: "external_mcp_bridge".into(),
                    endpoint: url.to_string(),
                    transport: "streamable-http-mcp".into(),
                    description: format!("Registered external MCP bridge '{bid}'"),
                    consent_tier: ConsentTier::Tier3StandingPolicy,
                    reachable: false,
                    http_status: None,
                    jsonrpc_error_code: None,
                    last_error: None,
                    discovered_tools: None,
                    server_name: None,
                });
                let _ = g.bridges.probe_bridge_live(bid);
            }
        }
    }

    // Optional real neural GGUF backend (compiles ledger or cold-wakes from io_uring NVMe manifest)
    let neural_report = if let Some(mp) = model_opt {
        Some(runtime.attach_neural_model(mp, slab_dir, 8)?)
    } else {
        None
    };

    // Apply operator-granted Tier 3 policies and Tier 4 approval tokens from local CLI
    {
        let mut g = runtime.inner.lock().unwrap();
        for spec in grant_policies {
            let parts: Vec<&str> = spec.split(':').collect();
            if parts.len() != 4 {
                return Err(format!(
                    "invalid --grant-policy '{spec}', expected id:action:target:max_calls"
                ));
            }
            let max_calls: u32 = parts[3]
                .parse()
                .map_err(|_| format!("invalid max_calls in --grant-policy '{spec}'"))?;
            g.consent
                .grant_standing_policy(parts[0], parts[1], parts[2], max_calls, 600);
        }
        for spec in issue_tier4 {
            let Some((action, target)) = spec.split_once(':') else {
                return Err(format!(
                    "invalid --issue-tier4 '{spec}', expected action:target"
                ));
            };
            let tok = g.consent.issue_tier4_approval(action, target);
            println!("TIER4_TOKEN {action} {target} {tok}");
        }
    }

    let handle = spawn_mcp_server_with_policy(runtime, bind_addr, http_policy)?;
    let maps = inspect_proc_self_maps()?;
    println!(
        "READY {} {} {}",
        handle.endpoint_url(),
        handle.healthz_url(),
        std::process::id(),
    );
    let neural_desc = match neural_report {
        Some(r) => format!(
            "neural='{}' (woke_nvme={}, wake_ms={:.2}, slabs={}, head_toks={})",
            r.model_name, r.woke_from_nvme, r.cold_wake_ms, r.cold_wake_slabs, r.head_tokens_committed
        ),
        None => "neural=off".to_string(),
    };
    println!(
        "crucible-runtime listening on {} (healthz={}) | {} | wasm={} B -> {} B AOT ({:.2} ms) | bridge fieldsmith-mcp='{}' ({} tools) | maps clean={} (rwxp={}, libcuda={}, libpython={})",
        handle.endpoint_url(),
        handle.healthz_url(),
        neural_desc,
        w_len,
        cw_len,
        aot_ms,
        srv_name,
        tool_cnt,
        maps.is_clean(),
        maps.rwxp_mappings,
        maps.libcuda_mappings,
        maps.libpython_mappings,
    );
    let _ = std::io::stdout().flush();
    loop {
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}

fn cmd_verify_v8(
    wasm_path: &Path,
    fieldsmith_endpoint: &str,
    slab_dir: PathBuf,
    traj_out: Option<PathBuf>,
) -> Result<(), String> {
    let _ = fs::remove_dir_all(&slab_dir);
    let (runtime, (wasm_len, cwasm_len, aot_ms), (fs_srv_name, fs_tool_cnt)) =
        build_runtime(wasm_path, fieldsmith_endpoint, Some(slab_dir.clone()))?;

    // -----------------------------------------------------------------------
    // 1. Live Process Hygiene Audit (/proc/<pid>/maps)
    // -----------------------------------------------------------------------
    let maps = inspect_proc_self_maps()?;
    if !maps.is_clean() {
        return Err(format!(
            "Process hygiene FAILED on PID {}: rwxp={}, libcuda={}, libpython={} ({:?})",
            maps.pid,
            maps.rwxp_mappings,
            maps.libcuda_mappings,
            maps.libpython_mappings,
            maps.forbidden_lines
        ));
    }

    // -----------------------------------------------------------------------
    // 2. Hybrid KV+SSM State Tree: 120x O(1) CoW Fork/Rollback + Checkpoint Swap + Canary Compaction
    // -----------------------------------------------------------------------
    let (fork_min_us, fork_med_us, fork_p95_us, fork_max_us, rb_med_us, swap_res, bad_comp, good_comp, slab_stats_after_nvme, limb_snap_pages) = {
        let mut g = runtime.inner.lock().unwrap();
        let base_slabs = g.tree.slabs.stats().live_slab_count;
        let mut fork_samples = Vec::with_capacity(120);
        let mut forked_ids = Vec::with_capacity(120);
        for i in 0..120 {
            let t0 = Instant::now();
            let fid = g.tree.fork("app/fieldsmith", &format!("cow{i}"))?;
            fork_samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
            forked_ids.push(fid);
        }
        let slabs_during_forks = g.tree.slabs.stats().live_slab_count;
        if slabs_during_forks != base_slabs {
            return Err(format!(
                "CoW fork allocated extra slabs ({slabs_during_forks} != {base_slabs})"
            ));
        }

        let mut rb_samples = Vec::with_capacity(120);
        for fid in forked_ids {
            let t0 = Instant::now();
            let _ = g.tree.rollback(&fid)?;
            rb_samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        }
        let (f_min, f_med, f_p95, f_max) = summarize(&mut fork_samples);
        let (_, rb_med, _, _) = summarize(&mut rb_samples);
        if f_p95 >= 5_000.0 {
            return Err(format!("CoW fork p95 {f_p95:.2} us exceeded 5 ms gate"));
        }

        // Append domain measurement + 4 verbose session logs for compaction & checkpoint-swap tests
        g.tree.append_ledger_entry(
            "app/fieldsmith",
            LedgerEntryKind::Measurement,
            "al6061_t6_material",
            "E=70000 MPa, nu=0.33, yield_target_mpa=276.0",
            true,
        )?;
        for i in 0..4 {
            g.tree.append_ledger_entry(
                "app/fieldsmith",
                LedgerEntryKind::SessionLog,
                &format!("sweep_note_{i}"),
                &format!("scratch convergence iteration {i}"),
                true,
            )?;
        }
        let canaries = vec![
            DomainCanary {
                name: "al6061_yield_276".into(),
                required_key: "al6061_t6_material".into(),
                required_substring: "276.0".into(),
            },
            DomainCanary {
                name: "base_root_si_units".into(),
                required_key: "base_root".into(),
                required_substring: "SI units".into(),
            },
        ];

        // Negative test: drop canary fact -> MUST reject and keep old head intact
        let bad_comp = g.tree.compact_ledger(
            "app/fieldsmith",
            &canaries,
            Some("al6061_t6_material"),
        )?;
        if bad_comp.promoted || bad_comp.old_head_branch != bad_comp.new_head_branch {
            return Err("corrupted canary compaction was NOT rejected!".into());
        }

        // Positive test: valid compaction -> distills 4 session logs into 1 summary, preserves raw ledger
        let good_comp = g.tree.compact_ledger("app/fieldsmith", &canaries, None)?;
        if !good_comp.promoted || good_comp.active_entries_after >= good_comp.active_entries_before {
            return Err(format!("valid compaction failed: {good_comp:?}"));
        }

        // Checkpoint-swap rebuild: model_sha256 v1 -> v2
        let model_v2 = digest_to_hex(&sha256_bytes(b"Qwen3.8-Flash-Next-checkpoint-v2"));
        let swap_res = g.tree.swap_model_checkpoint("app/fieldsmith", &model_v2)?;
        if swap_res.entries_replayed != good_comp.active_entries_after {
            return Err("checkpoint swap lost ledger entries".into());
        }

        // Verify V7 HybridStateSnapshot compatibility + NVMe async persistence flush
        let head_id = g.tree.apps["app/fieldsmith"].head_branch_id.clone();
        let snap = g.tree.branches[&head_id].to_limb_snapshot(&g.tree.slabs);
        g.tree.slabs.flush_nvme();
        let st = g.tree.slabs.stats();
        if st.nvme_persisted_slabs == 0 {
            return Err("NVMe async persistence wrote 0 slabs".into());
        }
        (f_min, f_med, f_p95, f_max, rb_med, swap_res, bad_comp, good_comp, st, snap.kv_pages.num_pages)
    };

    // -----------------------------------------------------------------------
    // 3. Pure Rust + AVX-512 Tokenizer, Grammar Masker, Typed Spans & Router
    // -----------------------------------------------------------------------
    let tok = BpeTokenizer::default_crucible();
    let sample_prompt = br#"{"tool":"evaluate_hertz_contact","mode":"point","force_n":18.0,"r_mm":6.0}"#;
    let tok_ids = tok.encode(sample_prompt);
    if tok.decode(&tok_ids)? != sample_prompt {
        return Err("BPE tokenizer decode mismatch".into());
    }
    let vision_slab_id = {
        let g = runtime.inner.lock().unwrap();
        g.tree
            .slabs
            .put(SlabKind::VisionPatch, &vec![0x3Cu8; 3 * 224 * 224])?
    };
    let bin_slab_id = {
        let g = runtime.inner.lock().unwrap();
        g.tree
            .slabs
            .put(SlabKind::BinaryBlob, b"crucible-hertz-sweep-binary-payload")?
    };
    let typed_spans = vec![
        InputSpan::TextTokens {
            tokens: tok_ids.clone(),
        },
        InputSpan::VisionPatchSlab {
            slab_id: vision_slab_id,
            width: 224,
            height: 224,
            channels: 3,
            patch_size: 16,
        },
        InputSpan::BinarySlabHandle {
            slab_id: bin_slab_id,
            media_type: "application/x-crucible-sweep".into(),
            bytes: 35,
        },
    ];
    let r_reflex = route_request(&typed_spans[..1], false, false, 10);
    let r_synth = route_request(&typed_spans, false, true, 50);
    let r_verify = route_request(&typed_spans, true, true, 50);
    let r_esc = route_request(&typed_spans, false, false, 95);
    if r_reflex.tier != RouteTier::Reflex
        || r_synth.tier != RouteTier::Synth
        || r_verify.tier != RouteTier::Verify
        || r_esc.tier != RouteTier::Escalate
    {
        return Err("capability router tier mismatch".into());
    }

    // AVX-512 vs scalar bit-exact parity & throughput benchmark over 32,768 vocab logits (100x)
    const VOCAB_N: usize = 32_768;
    let mut logits = vec![0.0f32; VOCAB_N];
    let mut bias = vec![0.0f32; VOCAB_N];
    let mut allow_mask = vec![0u64; VOCAB_N / 64];
    let mut prng = 0xD00D_A715_1200_0001u64;
    for i in 0..VOCAB_N {
        prng ^= prng << 13;
        prng ^= prng >> 7;
        prng ^= prng << 17;
        logits[i] = ((prng % 4096) as f32 - 2048.0) * 0.005;
        bias[i] = (((prng >> 12) % 256) as f32 - 128.0) * 0.002;
        if (prng & 3) == 0 {
            allow_mask[i / 64] |= 1u64 << (i % 64);
        }
    }
    let mut out_scalar = vec![0.0f32; VOCAB_N];
    let mut out_simd = vec![0.0f32; VOCAB_N];

    let t_sc = Instant::now();
    let mut sc_res = (f32::NEG_INFINITY, Vec::new());
    for _ in 0..100 {
        sc_res = mask_and_score_logits_scalar(&logits, &bias, &allow_mask, &mut out_scalar, 8);
    }
    let scalar_us = t_sc.elapsed().as_secs_f64() * 1_000_000.0 / 100.0;

    let t_av = Instant::now();
    let mut simd_backend = "scalar";
    let mut av_res = (f32::NEG_INFINITY, Vec::new());
    for _ in 0..100 {
        let (be, mx, top) = mask_and_score_logits(&logits, &bias, &allow_mask, &mut out_simd, 8);
        simd_backend = be;
        av_res = (mx, top);
    }
    let simd_us = t_av.elapsed().as_secs_f64() * 1_000_000.0 / 100.0;

    if sc_res.0.to_bits() != av_res.0.to_bits() || sc_res.1 != av_res.1 {
        return Err("AVX-512 vs scalar top-K/max mismatch!".into());
    }
    for i in 0..VOCAB_N {
        if out_scalar[i].to_bits() != out_simd[i].to_bits() {
            return Err(format!("AVX-512 vs scalar bit mismatch at vocab idx {i}"));
        }
    }

    // -----------------------------------------------------------------------
    // 4. In-Loop W^X WASIp2 Benchmark (100x warm < 100 us) + Containment Negative Tests
    // -----------------------------------------------------------------------
    let fs_probe = runtime.sandbox.run_tool("kv-stats", &["--probe-fs"], &[])?;
    let net_probe = runtime.sandbox.run_tool("kv-stats", &["--probe-net"], &[])?;
    let oob_probe = runtime.sandbox.run_tool("kv-stats", &["--probe-trap"], &[])?;
    if !(fs_probe.ok && fs_probe.stdout.contains("\"denied\":true")) {
        return Err(format!("WASIp2 FS containment failed: {fs_probe:?}"));
    }
    if !(net_probe.ok && net_probe.stdout.contains("\"denied\":true")) {
        return Err(format!("WASIp2 net containment failed: {net_probe:?}"));
    }
    if oob_probe.ok || oob_probe.trap.as_deref() != Some("MemoryOutOfBounds") {
        return Err(format!("WASIp2 OOB trap containment failed: {oob_probe:?}"));
    }
    let mut wasm_inst_us = Vec::with_capacity(100);
    for _ in 0..100 {
        let w = runtime.sandbox.run_tool("kv-stats", &["--noop"], &[])?;
        if !w.ok {
            return Err("WASIp2 warm noop failed".into());
        }
        wasm_inst_us.push(w.instantiate_us);
    }
    let (w_min, w_med, w_p95, w_max) = summarize(&mut wasm_inst_us);
    if w_med >= 100.0 {
        return Err(format!("WASIp2 warm instantiate median {w_med:.1} us >= 100 us"));
    }

    // -----------------------------------------------------------------------
    // 5. Native Streamable HTTP MCP Server + Tier 1-4 Negative Tests + Live fieldsmith-mcp Workflow
    // -----------------------------------------------------------------------
    let server = spawn_mcp_server(Arc::clone(&runtime), "127.0.0.1:0")?;
    let health = http_request("GET", &server.healthz_url(), &[], None, 5)?;
    if health.status != 200 || !health.body.contains("\"process_hygiene_clean\":true") {
        return Err(format!("healthz failed: {} {}", health.status, health.body));
    }

    let mut client = StreamableHttpMcpClient::new(&server.endpoint_url());
    let (srv_name, mcp_sid, notif_status) = client.initialize("crucible-v8-verifier")?;
    if srv_name != "crucible-runtime" || mcp_sid.is_none() || notif_status != 202 {
        return Err(format!(
            "MCP handshake mismatch: srv={srv_name} sid={mcp_sid:?} notif={notif_status}"
        ));
    }
    let mcp_tools = client.list_tools()?;
    if mcp_tools.len() < 11 {
        return Err(format!("expected 11 MCP tools, got {}", mcp_tools.len()));
    }

    // Tier 1 observe: list_bridges must show live fieldsmith-mcp
    let (_, b_err, bridges_txt, _) = client.call_tool("list_bridges", &Json::Object(BTreeMap::new()))?;
    if b_err || !bridges_txt.contains("fieldsmith-mcp") {
        return Err(format!("list_bridges missing fieldsmith-mcp: {bridges_txt}"));
    }

    // Grant Tier 3 policy (max_calls = 2) for live fieldsmith-mcp + a kill-switch test policy + wildcard policy
    let (t4_promote_token, t4_grant_tok) = {
        let mut g = runtime.inner.lock().unwrap();
        g.consent
            .grant_standing_policy("pol-hertz-v8", "call_bridge", "fieldsmith-mcp", 2, 300);
        g.consent
            .grant_standing_policy("pol-kill-v8", "call_bridge", "fieldsmith-mcp", 5, 300);
        g.consent
            .grant_standing_policy("pol-wildcard-t3", "*", "*", 100, 300);
        let t_prom = g.consent.issue_tier4_approval("promote_head", "app/fieldsmith");
        let t_gr = g.consent.issue_tier4_approval("manage_standing_policy", "pol-via-mcp");
        (t_prom, t_gr)
    };

    // Tier 4 positive grant via MCP manage_standing_policy
    {
        let mut a = BTreeMap::new();
        a.insert("op".into(), Json::Str("grant".into()));
        a.insert("policy_id".into(), Json::Str("pol-via-mcp".into()));
        a.insert("scope_action".into(), Json::Str("compact_ledger".into()));
        a.insert("scope_target".into(), Json::Str("app/fieldsmith".into()));
        a.insert("max_calls".into(), Json::Number(2.0));
        a.insert("approval_token".into(), Json::Str(t4_grant_tok));
        let (_, is_err, txt, _) = client.call_tool("manage_standing_policy", &Json::Object(a))?;
        if is_err {
            return Err(format!("Tier 4 grant via MCP failed: {txt}"));
        }
    }

    // Multi-branch speculative workflow over native Streamable HTTP MCP:
    // Step A: Fork app/fieldsmith into fork_A (safe candidate) and fork_B (overload candidate)
    let fork_a = {
        let mut a = BTreeMap::new();
        a.insert("parent_or_app".into(), Json::Str("app/fieldsmith".into()));
        a.insert("label".into(), Json::Str("fork_A".into()));
        let (_, is_err, txt, _) = client.call_tool("fork_branch", &Json::Object(a))?;
        if is_err {
            return Err(format!("fork_A failed: {txt}"));
        }
        parse_json(&txt)?
            .as_obj()
            .and_then(|o| o.get("branch_id"))
            .and_then(Json::as_str)
            .ok_or("fork_A missing branch_id")?
            .to_string()
    };
    let fork_b = {
        let mut a = BTreeMap::new();
        a.insert("parent_or_app".into(), Json::Str("app/fieldsmith".into()));
        a.insert("label".into(), Json::Str("fork_B".into()));
        let (_, is_err, txt, _) = client.call_tool("fork_branch", &Json::Object(a))?;
        if is_err {
            return Err(format!("fork_B failed: {txt}"));
        }
        parse_json(&txt)?
            .as_obj()
            .and_then(|o| o.get("branch_id"))
            .and_then(Json::as_str)
            .ok_or("fork_B missing branch_id")?
            .to_string()
    };

    // Step B: Call LIVE fieldsmith-mcp evaluate_hertz_contact on fork_A (safe: F=25N, r=25mm -> brinell_sf > 1)
    let call_hertz = |client: &mut StreamableHttpMcpClient,
                      branch_id: &str,
                      policy_id: &str,
                      r_mm: f64,
                      force_n: f64|
     -> Result<(bool, String), String> {
        let mut h_args = BTreeMap::new();
        h_args.insert("mode".into(), Json::Str("point".into()));
        h_args.insert("r_mm".into(), Json::Number(r_mm));
        h_args.insert("force_n".into(), Json::Number(force_n));
        h_args.insert("e_indenter_mpa".into(), Json::Number(210000.0));
        h_args.insert("nu_indenter".into(), Json::Number(0.30));
        h_args.insert("e_target_mpa".into(), Json::Number(70000.0));
        h_args.insert("nu_target".into(), Json::Number(0.33));
        h_args.insert("yield_target_mpa".into(), Json::Number(276.0));
        h_args.insert("persist_to_doc".into(), Json::Bool(false));

        let mut a = BTreeMap::new();
        a.insert("bridge_id".into(), Json::Str("fieldsmith-mcp".into()));
        a.insert("tool".into(), Json::Str("evaluate_hertz_contact".into()));
        a.insert("policy_id".into(), Json::Str(policy_id.into()));
        a.insert("branch_id".into(), Json::Str(branch_id.into()));
        a.insert("arguments".into(), Json::Object(h_args));
        let (_, is_err, txt, _) = client.call_tool("call_bridge", &Json::Object(a))?;
        Ok((is_err, txt))
    };

    let (err_a, hertz_a_wrap) = call_hertz(&mut client, &fork_a, "pol-hertz-v8", 25.0, 15.0)?;
    if err_a {
        return Err(format!("live fieldsmith-mcp call on fork_A failed: {hertz_a_wrap}"));
    }
    let hertz_a_inner = parse_json(&hertz_a_wrap)?
        .as_obj()
        .and_then(|o| o.get("text"))
        .and_then(Json::as_str)
        .ok_or("fork_A bridge text missing")?
        .to_string();
    let hertz_a_json = parse_json(&hertz_a_inner)?;
    let a_p0 = json_num(&hertz_a_json, "p0_mpa")?;
    let a_yield_sf = json_num(&hertz_a_json, "yield_sf")?;
    let a_brinell_sf = json_num(&hertz_a_json, "brinell_sf")?;
    let a_brinells = hertz_a_json
        .as_obj()
        .and_then(|o| o.get("brinells"))
        .and_then(Json::as_bool)
        .unwrap_or(true);
    if a_brinells || a_yield_sf < 1.0 || a_brinell_sf < 1.0 {
        return Err(format!(
            "expected fork_A (F=15N, r=25mm) to pass elastic & non-brinelling safety, got p0={a_p0} yield_sf={a_yield_sf} brinell_sf={a_brinell_sf} brinells={a_brinells}"
        ));
    }

    let (err_b, hertz_b_wrap) = call_hertz(&mut client, &fork_b, "pol-hertz-v8", 3.0, 250.0)?;
    if err_b {
        return Err(format!("live fieldsmith-mcp call on fork_B failed: {hertz_b_wrap}"));
    }
    let hertz_b_inner = parse_json(&hertz_b_wrap)?
        .as_obj()
        .and_then(|o| o.get("text"))
        .and_then(Json::as_str)
        .ok_or("fork_B bridge text missing")?
        .to_string();
    let hertz_b_json = parse_json(&hertz_b_inner)?;
    let b_p0 = json_num(&hertz_b_json, "p0_mpa")?;
    let b_yield_sf = json_num(&hertz_b_json, "yield_sf")?;
    let b_brinells = hertz_b_json
        .as_obj()
        .and_then(|o| o.get("brinells"))
        .and_then(Json::as_bool)
        .unwrap_or(false);
    if !b_brinells || b_yield_sf >= 1.0 {
        return Err(format!(
            "expected fork_B (F=250N, r=3mm) to exceed yield/brinelling, got p0={b_p0} yield_sf={b_yield_sf} brinells={b_brinells}"
        ));
    }

    // Negative Consent Test #1: 3rd call on pol-hertz-v8 (max_calls = 2) MUST be rejected!
    let (err_rate, txt_rate) = call_hertz(&mut client, &fork_a, "pol-hertz-v8", 6.0, 18.0)?;
    if !err_rate || !txt_rate.contains("rate limit exhausted") {
        return Err(format!("Tier 3 rate-limit negative test failed: is_err={err_rate} txt={txt_rate}"));
    }

    // Negative Consent Test #2: kill-switch on pol-kill-v8 MUST reject subsequent call!
    {
        let mut ka = BTreeMap::new();
        ka.insert("op".into(), Json::Str("kill".into()));
        ka.insert("policy_id".into(), Json::Str("pol-kill-v8".into()));
        let (_, k_err, k_txt, _) = client.call_tool("manage_standing_policy", &Json::Object(ka))?;
        if k_err {
            return Err(format!("kill_standing_policy failed: {k_txt}"));
        }
    }
    let (err_kill, txt_kill) = call_hertz(&mut client, &fork_a, "pol-kill-v8", 6.0, 18.0)?;
    if !err_kill || !txt_kill.contains("kill-switch") {
        return Err(format!("Tier 3 kill-switch negative test failed: is_err={err_kill} txt={txt_kill}"));
    }

    // Step C: Run in-loop W^X WASIp2 `artifacts/kv-stats.wasm` on fork_A via HTTP MCP
    let wasm_stats_txt = {
        let mut wa = BTreeMap::new();
        wa.insert("tool".into(), Json::Str("kv-stats".into()));
        wa.insert("branch_id".into(), Json::Str(fork_a.clone()));
        wa.insert(
            "stdin".into(),
            Json::Str(format!("{a_p0:.3} {b_p0:.3} {a_brinell_sf:.3} {b_yield_sf:.3}")),
        );
        let (_, is_err, txt, _) = client.call_tool("run_wasm_tool", &Json::Object(wa))?;
        if is_err || !txt.contains("\"ok\":true") {
            return Err(format!("run_wasm_tool on fork_A failed: {txt}"));
        }
        txt
    };

    // Step D: Roll back failing fork_B via HTTP MCP and verify slab reclamation
    let fork_b_reclaimed = {
        let mut ra = BTreeMap::new();
        ra.insert("branch_id".into(), Json::Str(fork_b.clone()));
        let (_, is_err, txt, _) = client.call_tool("rollback_branch", &Json::Object(ra))?;
        if is_err {
            return Err(format!("rollback fork_B failed: {txt}"));
        }
        parse_json(&txt)?
            .as_obj()
            .and_then(|o| o.get("reclaimed_slabs"))
            .and_then(|v| match v {
                Json::Number(n) => Some(*n as u64),
                _ => None,
            })
            .unwrap_or(0)
    };
    if fork_b_reclaimed == 0 {
        return Err("rollback of fork_B reclaimed 0 slabs".into());
    }

    // Negative Consent Test #3: Tier 4 promote_head MUST reject missing token AND reject Tier 3 wildcard policy!
    {
        let mut pa = BTreeMap::new();
        pa.insert("app_name".into(), Json::Str("app/fieldsmith".into()));
        pa.insert("branch_id".into(), Json::Str(fork_a.clone()));
        pa.insert("approval_token".into(), Json::Str("pol-wildcard-t3".into()));
        let (_, is_err, txt, _) = client.call_tool("promote_head", &Json::Object(pa))?;
        if !is_err || !txt.contains("Tier 4 denied") {
            return Err(format!("Tier 4 standing-policy bypass negative test failed: is_err={is_err} txt={txt}"));
        }
    }

    // Step E: Promote passing fork_A with explicit Tier 4 approval token!
    let promoted_ledger_hash = {
        let mut pa = BTreeMap::new();
        pa.insert("app_name".into(), Json::Str("app/fieldsmith".into()));
        pa.insert("branch_id".into(), Json::Str(fork_a.clone()));
        pa.insert("summary_key".into(), Json::Str("hertz_contact_al6061_verified".into()));
        pa.insert(
            "summary_content".into(),
            Json::Str(format!(
                "Verified point contact r=25mm F=15N on Al6061-T6 via fieldsmith-mcp: p0={a_p0:.2} MPa, yield_sf={a_yield_sf:.3}, brinell_sf={a_brinell_sf:.3}, brinells=false (rejected fork_B F=250N p0={b_p0:.2} MPa brinells=true)"
            )),
        );
        pa.insert("approval_token".into(), Json::Str(t4_promote_token));
        let (_, is_err, txt, _) = client.call_tool("promote_head", &Json::Object(pa))?;
        if is_err {
            return Err(format!("Tier 4 promote_head on fork_A failed: {txt}"));
        }
        parse_json(&txt)?
            .as_obj()
            .and_then(|o| o.get("new_ledger_hash"))
            .and_then(Json::as_str)
            .ok_or("promote_head missing new_ledger_hash")?
            .to_string()
    };

    let requests_served = server.requests_served.load(std::sync::atomic::Ordering::Relaxed);
    server.shutdown();

    // -----------------------------------------------------------------------
    // 6. Auto-Emit & Validate Contract #4 Paired Preference JSONL Trajectory
    // -----------------------------------------------------------------------
    let git_rev = current_git_rev();
    let artifact_sha256 = current_exe_sha256();
    let pair_id = "pair-h3a-v8-fieldsmith-hertz-contact".to_string();

    let mut base_metrics = BTreeMap::new();
    base_metrics.insert("cow_fork_median_us".into(), Json::Number(fork_med_us));
    base_metrics.insert("cow_fork_p95_us".into(), Json::Number(fork_p95_us));
    base_metrics.insert("wasip2_warm_inst_median_us".into(), Json::Number(w_med));
    base_metrics.insert("avx512_mask_us".into(), Json::Number(simd_us));
    base_metrics.insert("scalar_mask_us".into(), Json::Number(scalar_us));
    base_metrics.insert("rwxp_mappings".into(), Json::Number(maps.rwxp_mappings as f64));
    base_metrics.insert("libcuda_mappings".into(), Json::Number(maps.libcuda_mappings as f64));
    base_metrics.insert("libpython_mappings".into(), Json::Number(maps.libpython_mappings as f64));
    base_metrics.insert("fork_b_reclaimed_slabs".into(), Json::Number(fork_b_reclaimed as f64));
    base_metrics.insert("fieldsmith_tools_discovered".into(), Json::Number(fs_tool_cnt as f64));

    let mut metrics_b = base_metrics.clone();
    metrics_b.insert("p0_mpa".into(), Json::Number(b_p0));
    metrics_b.insert("yield_sf".into(), Json::Number(b_yield_sf));
    metrics_b.insert("brinells".into(), Json::Bool(b_brinells));

    let mut metrics_a = base_metrics.clone();
    metrics_a.insert("p0_mpa".into(), Json::Number(a_p0));
    metrics_a.insert("yield_sf".into(), Json::Number(a_yield_sf));
    metrics_a.insert("brinell_sf".into(), Json::Number(a_brinell_sf));
    metrics_a.insert("brinells".into(), Json::Bool(a_brinells));

    let mut rec_rejected = TrajectoryRecord {
        id: "traj-h3a-v8-fieldsmith-fork-b-rejected".into(),
        schema_version: SCHEMA_VERSION.into(),
        timestamp: "2026-12-02T00:15:00Z".into(),
        pair_kind: PairKind::Preference,
        fork_role: Some(ForkRole::Rejected),
        pair_id: Some(pair_id.clone()),
        messages: vec![
            Message {
                role: "system".into(),
                content: "Crucible Horizon 3 Stage A resident runtime (app/fieldsmith, 12 KV + 36 SSM CoW tree, live fieldsmith-mcp :18789 bridge, in-loop W^X WASIp2).".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "user".into(),
                content: "Fork app/fieldsmith to evaluate steel-on-Al6061-T6 point contact geometry without brinelling, verify via live fieldsmith-mcp and in-loop kv-stats.wasm, roll back failing branches, and promote the passing candidate.".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "assistant".into(),
                content: String::new(),
                reasoning: Some("Speculative fork_B tests a compact 3.0 mm radius under 250 N load on Al 6061-T6 (E=70 GPa, yield=276 MPa) through the live fieldsmith-mcp bridge under Tier 3 policy pol-hertz-v8.".into()),
                tool_calls: vec![ToolCall {
                    id: "tc_fork_b_1".into(),
                    name: "call_bridge".into(),
                    arguments: r#"{"bridge_id":"fieldsmith-mcp","tool":"evaluate_hertz_contact","arguments":{"mode":"point","r_mm":3.0,"force_n":250.0,"yield_target_mpa":276.0}}"#.into(),
                }],
                tool_call_id: None,
            },
            Message {
                role: "tool".into(),
                content: hertz_b_inner.clone(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("tc_fork_b_1".into()),
            },
            Message {
                role: "assistant".into(),
                content: format!(
                    "fork_B failed the brinelling oracle (p0={b_p0:.2} MPa, yield_sf={b_yield_sf:.4}, brinells={b_brinells}); rolled back branch '{fork_b}' and reclaimed {fork_b_reclaimed} unique KV+SSM slabs."
                ),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        ],
        oracle: OracleVerdict {
            verifier: "crucible-runtime verify-v8 + live fieldsmith-mcp :18789 evaluate_hertz_contact".into(),
            passed: false,
            metrics: metrics_b,
            git_rev: git_rev.clone(),
            artifact_sha256: artifact_sha256.clone(),
        },
    };

    let mut rec_accepted = TrajectoryRecord {
        id: "traj-h3a-v8-fieldsmith-fork-a-accepted".into(),
        schema_version: SCHEMA_VERSION.into(),
        timestamp: "2026-12-02T00:15:01Z".into(),
        pair_kind: PairKind::Preference,
        fork_role: Some(ForkRole::Accepted),
        pair_id: Some(pair_id),
        messages: vec![
            Message {
                role: "system".into(),
                content: "Crucible Horizon 3 Stage A resident runtime (app/fieldsmith, 12 KV + 36 SSM CoW tree, live fieldsmith-mcp :18789 bridge, in-loop W^X WASIp2).".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "user".into(),
                content: "Fork app/fieldsmith to evaluate steel-on-Al6061-T6 point contact geometry without brinelling, verify via live fieldsmith-mcp and in-loop kv-stats.wasm, roll back failing branches, and promote the passing candidate.".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "assistant".into(),
                content: String::new(),
                reasoning: Some("Speculative fork_A increases contact radius to 25.0 mm under 15 N load on Al 6061-T6, calling live fieldsmith-mcp evaluate_hertz_contact under Tier 3 policy pol-hertz-v8.".into()),
                tool_calls: vec![ToolCall {
                    id: "tc_fork_a_1".into(),
                    name: "call_bridge".into(),
                    arguments: r#"{"bridge_id":"fieldsmith-mcp","tool":"evaluate_hertz_contact","arguments":{"mode":"point","r_mm":25.0,"force_n":15.0,"yield_target_mpa":276.0}}"#.into(),
                }],
                tool_call_id: None,
            },
            Message {
                role: "tool".into(),
                content: hertz_a_inner.clone(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("tc_fork_a_1".into()),
            },
            Message {
                role: "assistant".into(),
                content: String::new(),
                reasoning: Some("fork_A passed non-brinelling checks; summarize observed Hertz stress and safety factors inside the in-loop W^X WASIp2 kv-stats.wasm sandbox before Tier 4 promotion.".into()),
                tool_calls: vec![ToolCall {
                    id: "tc_fork_a_2".into(),
                    name: "run_wasm_tool".into(),
                    arguments: r#"{"tool":"kv-stats","args":[]}"#.into(),
                }],
                tool_call_id: None,
            },
            Message {
                role: "tool".into(),
                content: wasm_stats_txt.clone(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("tc_fork_a_2".into()),
            },
            Message {
                role: "assistant".into(),
                content: format!(
                    "fork_A passed both the live fieldsmith-mcp Hertzian contact verifier (p0={a_p0:.2} MPa, brinell_sf={a_brinell_sf:.3}, brinells={a_brinells}) and in-loop W^X kv-stats.wasm; promoted '{fork_a}' to app/fieldsmith Canonical Replay Ledger (ledger_hash={promoted_ledger_hash}) under an explicit Tier 4 approval token."
                ),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        ],
        oracle: OracleVerdict {
            verifier: "crucible-runtime verify-v8 + live fieldsmith-mcp :18789 evaluate_hertz_contact + in-loop W^X kv-stats.wasm".into(),
            passed: true,
            metrics: metrics_a,
            git_rev,
            artifact_sha256,
        },
    };

    rec_rejected.scrub_and_normalize();
    rec_accepted.scrub_and_normalize();
    let records = vec![rec_rejected, rec_accepted];
    let mut body = String::new();
    for rec in &records {
        body.push_str(&rec.to_json().to_compact_string());
        body.push('\n');
    }
    let summary = validate_jsonl(&body)
        .map_err(|errs| format!("emitted trajectory failed Contract #4 validation: {errs:?}"))?;
    if let Some(ref out_path) = traj_out {
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
        fs::write(out_path, &body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    }

    println!("=== Crucible Horizon 3 Stage A Verification (V8) ===");
    println!(
        "Process hygiene (/proc/{}/maps): PASS (rwxp={}, rxp={}, libcuda={}, libpython={})",
        maps.pid, maps.rwxp_mappings, maps.rxp_mappings, maps.libcuda_mappings, maps.libpython_mappings
    );
    println!(
        "CoW Hybrid Tree (12 KV + 36 SSM, 120× forks): min={fork_min_us:.1} µs, median={fork_med_us:.1} µs, p95={fork_p95_us:.1} µs, max={fork_max_us:.1} µs (gate < 5000 µs: PASS) | rollback med={rb_med_us:.1} µs"
    );
    println!(
        "Tiered Slab Store: arenas={} ({} MiB, MADV_HUGEPAGE={}), live_slabs={}, dedup_hits={}, reclaimed={}, nvme_persisted={}, limb_snapshot_kv_pages={}",
        slab_stats_after_nvme.arena_count,
        slab_stats_after_nvme.arena_total_bytes / (1024 * 1024),
        slab_stats_after_nvme.madv_hugepage_arenas,
        slab_stats_after_nvme.live_slab_count,
        slab_stats_after_nvme.dedup_hits,
        slab_stats_after_nvme.reclaimed_slabs,
        slab_stats_after_nvme.nvme_persisted_slabs,
        limb_snap_pages,
    );
    println!(
        "Canary Compaction: negative(corrupted) promoted={} failed={:?} preserved_head={} | positive promoted={} active {}->{} canaries={}/{}",
        bad_comp.promoted,
        bad_comp.failed_canaries,
        bad_comp.old_head_branch == bad_comp.new_head_branch,
        good_comp.promoted,
        good_comp.active_entries_before,
        good_comp.active_entries_after,
        good_comp.canaries_passed,
        good_comp.canaries_total,
    );
    println!(
        "Checkpoint-Swap Rebuild: entries_replayed={} new_kv_pages={} new_ssm_layers={} old_reclaimed={}",
        swap_res.entries_replayed,
        swap_res.new_kv_pages_total,
        swap_res.new_ssm_layers_total,
        swap_res.old_slabs_reclaimed,
    );
    println!(
        "Tokenizer & SIMD Grammar Masker (32,768 vocab, 100×): BPE {}B->{}tok | backend={} {:.1} µs vs scalar {:.1} µs ({:.2}× speedup, bit-exact=true) | typed_spans=3 router=4/4",
        sample_prompt.len(),
        tok_ids.len(),
        simd_backend,
        simd_us,
        scalar_us,
        scalar_us / simd_us.max(0.01),
    );
    println!(
        "In-Loop W^X WASIp2 ({} B -> {} B AOT in {:.2} ms): warm inst (100×) min={w_min:.1} µs, med={w_med:.1} µs, p95={w_p95:.1} µs, max={w_max:.1} µs (gate < 100 µs: PASS) | FS=denied Net=denied OOB=MemoryOutOfBounds",
        wasm_len, cwasm_len, aot_ms
    );
    println!(
        "Native Streamable HTTP MCP: requests={} tools={} notif_status={} | live bridge fieldsmith-mcp='{}' ({} tools)",
        requests_served,
        mcp_tools.len(),
        notif_status,
        fs_srv_name,
        fs_tool_cnt,
    );
    println!(
        "Consent Negative Tests: tier3_rate_limit=REJECTED tier3_kill_switch=REJECTED tier4_wildcard_bypass=REJECTED"
    );
    println!(
        "Live Multi-Branch Workflow: fork_A(r=25mm F=15N p0={a_p0:.2} MPa yield_sf={a_yield_sf:.3} brinell_sf={a_brinell_sf:.3} brinells={a_brinells}) PROMOTED (ledger={}) | fork_B(r=3mm F=250N p0={b_p0:.2} MPa yield_sf={b_yield_sf:.4} brinells={b_brinells}) ROLLED_BACK (reclaimed={} slabs)",
        &promoted_ledger_hash[..16],
        fork_b_reclaimed,
    );
    println!(
        "Contract #4 Trajectory: VALID ({} records: {} preference pair, out={})",
        summary.total_records,
        summary.preference_pairs,
        traj_out
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "in-memory".into()),
    );
    Ok(())
}

fn json_num(j: &Json, key: &str) -> Result<f64, String> {
    j.as_obj()
        .and_then(|o| o.get(key))
        .and_then(|v| match v {
            Json::Number(n) => Some(*n),
            _ => None,
        })
        .ok_or_else(|| format!("missing numeric field '{key}' in {}", j.to_compact_string()))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        process::exit(2);
    }
    let sub = args[1].as_str();
    let rest = &args[2..];

    let mut bind_addr = "127.0.0.1:18790".to_string();
    let mut allow_non_loopback = false;
    let mut auth_token_opt: Option<String> = env::var("CRUCIBLE_AUTH_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let mut wasm_path = PathBuf::from("artifacts/kv-stats.wasm");
    let mut fieldsmith_url = "http://127.0.0.1:18789/mcp".to_string();
    let mut haven_url_opt: Option<String> = None;
    let mut extra_bridges: Vec<String> = Vec::new();
    let mut slab_dir = PathBuf::from(match sub {
        "verify-v9" => ".cache/v9-cold-slabs",
        "verify-v10" => ".cache/v10-serve-slabs",
        "verify-v11" => ".cache/v11-serve-slabs",
        _ => ".cache/v8-slabs",
    });
    let mut traj_out: Option<PathBuf> = None;
    let mut model_path = PathBuf::from(DEFAULT_MODEL_05B);
    let mut serve_model_opt: Option<PathBuf> = None;
    let mut upstream_url_opt: Option<String> = None;
    let mut upstream_format_str = "openai".to_string();
    let mut upstream_model = "gpt-4o-mini".to_string();
    let mut upstream_api_key_env: Option<String> = None;
    let mut grant_policies: Vec<String> = Vec::new();
    let mut issue_tier4: Vec<String> = Vec::new();
    let mut model_05b = PathBuf::from(DEFAULT_MODEL_05B);
    let mut model_15b = PathBuf::from(DEFAULT_MODEL_15B);
    let mut model_106g = PathBuf::from(DEFAULT_MODEL_106G);
    let mut llama_bin_dir = PathBuf::from(DEFAULT_LLAMA_BIN_DIR);
    let mut app_name = "app/bench".to_string();

    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--bind" => {
                i += 1;
                bind_addr = rest.get(i).cloned().unwrap_or_else(|| bind_addr.clone());
            }
            "--allow-non-loopback" => {
                allow_non_loopback = true;
            }
            "--auth-token" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    auth_token_opt = Some(v.clone());
                }
            }
            "--wasm" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    wasm_path = PathBuf::from(v);
                }
            }
            "--bridge-fieldsmith" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    fieldsmith_url = v.clone();
                }
            }
            "--bridge-haven" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    haven_url_opt = Some(v.clone());
                }
            }
            "--bridge-extra" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    extra_bridges.push(v.clone());
                }
            }
            "--slab-dir" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    slab_dir = PathBuf::from(v);
                }
            }
            "--trajectory-out" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    traj_out = Some(PathBuf::from(v));
                }
            }
            "--model" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    model_path = PathBuf::from(v);
                    serve_model_opt = Some(PathBuf::from(v));
                }
            }
            "--upstream-url" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    upstream_url_opt = Some(v.clone());
                }
            }
            "--upstream-format" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    upstream_format_str = v.clone();
                }
            }
            "--upstream-model" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    upstream_model = v.clone();
                }
            }
            "--upstream-api-key-env" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    upstream_api_key_env = Some(v.clone());
                }
            }
            "--grant-policy" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    grant_policies.push(v.clone());
                }
            }
            "--issue-tier4" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    issue_tier4.push(v.clone());
                }
            }
            "--model-05b" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    model_05b = PathBuf::from(v);
                }
            }
            "--model-15b" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    model_15b = PathBuf::from(v);
                }
            }
            "--model-106g" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    model_106g = PathBuf::from(v);
                }
            }
            "--llama-bin-dir" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    llama_bin_dir = PathBuf::from(v);
                }
            }
            "--app" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    app_name = v.clone();
                }
            }
            "-h" | "--help" => {
                usage();
                return;
            }
            other => {
                eprintln!("unknown argument: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    let res = match sub {
        "serve" => {
            let upstream_cfg = match upstream_url_opt {
                Some(url) => match UpstreamFormat::parse(&upstream_format_str) {
                    Ok(fmt) => Some(UpstreamConfig::new(
                        url,
                        fmt,
                        upstream_model,
                        upstream_api_key_env,
                    )),
                    Err(e) => {
                        eprintln!("FAIL: {e}");
                        process::exit(2);
                    }
                },
                None => None,
            };
            let http_policy = HttpSecurityPolicy {
                allow_non_loopback,
                auth_token: auth_token_opt,
                ..HttpSecurityPolicy::default()
            };
            cmd_serve(
                &bind_addr,
                http_policy,
                serve_model_opt.as_deref(),
                upstream_cfg,
                &wasm_path,
                &fieldsmith_url,
                haven_url_opt.as_deref(),
                &extra_bridges,
                Some(slab_dir),
                &grant_policies,
                &issue_tier4,
            )
        }
        "verify-v8" => cmd_verify_v8(&wasm_path, &fieldsmith_url, slab_dir, traj_out),
        "verify-v9" => cmd_verify_v9(
            &model_05b,
            &model_15b,
            &model_106g,
            &llama_bin_dir,
            &slab_dir,
            traj_out.as_deref(),
        ),
        "verify-v10" => cmd_verify_v10(
            &model_05b,
            &model_106g,
            &wasm_path,
            &fieldsmith_url,
            &slab_dir,
            traj_out.as_deref(),
        ),
        "verify-v11" => {
            let haven_url = haven_url_opt
                .as_deref()
                .unwrap_or("http://127.0.0.1:8788/mcp");
            let v11_traj = traj_out
                .unwrap_or_else(|| PathBuf::from("forge/trajectories/horizon3-v11.jsonl"));
            cmd_verify_v11(
                &model_05b,
                &model_15b,
                &model_106g,
                &llama_bin_dir,
                &wasm_path,
                &fieldsmith_url,
                haven_url,
                &slab_dir,
                &v11_traj,
            )
        }
        "verify-v18" => {
            let stmt_wasm = if wasm_path == PathBuf::from("artifacts/kv-stats.wasm") {
                PathBuf::from("artifacts/statement-parse.wasm")
            } else {
                wasm_path
            };
            cmd_verify_v18(&stmt_wasm)
        }
        "verify-v19" => {
            let stmt_wasm = if wasm_path == PathBuf::from("artifacts/kv-stats.wasm") {
                PathBuf::from("artifacts/statement-parse.wasm")
            } else {
                wasm_path
            };
            cmd_verify_v19(&stmt_wasm)
        }
        "verify-v20" => {
            let stmt_wasm = if wasm_path == PathBuf::from("artifacts/kv-stats.wasm") {
                PathBuf::from("artifacts/statement-parse.wasm")
            } else {
                wasm_path
            };
            cmd_verify_v20(&stmt_wasm)
        }
        "cold-compile" => cmd_cold_compile(&model_path, &slab_dir, &app_name),
        "cold-wake" => cmd_cold_wake(&model_path, &slab_dir, &app_name),
        "-h" | "--help" | "help" => {
            usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{other}'")),
    };

    if let Err(e) = res {
        eprintln!("FAIL: {e}");
        process::exit(1);
    }
}
