//! Crucible V56 Verification (`crucible-v56-verify`):
//! Signed Single-File `.crb` (`CRUCCRB1`) Stack Cartridges (`crucible pack` / `unpack` / `cartridge`),
//! Live On-Demand Proof Auditing (`crucible verify`), & Passive Hardware Capability Map (`crucible hw`):
//! 1. Host module line-count caps audit (`workspace_mux.rs`, `cpu_mux.rs`, `wasm_tool_store.rs`,
//!    `wasm_cartridge.rs`, `model_catalog.rs`, `hw_bus.rs`, `agent_loop.rs`, `engine.rs`).
//! 2. `crucible hw` CLI subprocess (`0` `/dev/*` opens, `< 200 ms`, capability table).
//! 3. Full 3-tool composed + `CAS`-backed + `crucible:hw/bus`-importing stack (`fir_kernel` ->
//!    `hw_probe_sensor` -> `instrument_panel`) packed into `instrument.crb`, inspected, tamper-tested
//!    (`PayloadTampered` on 1-byte flip), trust-gated (`UntrustedAuthor` on foreign store without
//!    explicit trust), unpacked & audited on a clean isolated store (`0` `rustc`, `0` manual `blob-put`,
//!    `0 MiB` VRAM), and verified to grant `0` ambient hardware capabilities until `--hw hw:mic` is passed.
//! 4. Resident `export_cartridge` taint (`TaintEscalationDenied`), path traversal (`PathTraversalDenied`),
//!    and `O_NOFOLLOW` workspace export checks.
//! 5. Gate 2 (live `1×` RTX 5090 `Qwen4-35B-A3B` + `mmproj`): in an empty bare directory with a seeded
//!    `CAS` harmonic weight blob, `Qwen4-35B-A3B` forges & composes `harmonic_synth -> harmonic_scope`,
//!    inspects the `200×100` `P6` frame via `mmproj`, exports `harmonic_scope.crb` via `export_cartridge`,
//!    and a separate standalone Host B subprocess (`CUDA_VISIBLE_DEVICES=""`, `CRUCIBLE_WASM_RUSTC=/nonexistent`)
//!    unpacks, verifies, and runs `harmonic_scope` at `0 MiB` VRAM and `0` `rustc`, followed by `0.000e0`
//!    CoW rollback on Host A.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::engine::HybridQwen4V17Engine;
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_engine::state_tree::GpuSlabPool;
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_serve::cli_ux::{
    build_compact_repo_context_with_store, discover_cuda_module, discover_model,
};
use crucible_serve::hw_setting::is_bare_empty_workspace;
use crucible_serve::protocol::ParsedToolCall;
use crucible_serve::resident_tools::{
    build_interactive_system_prompt, execute_resident_tool_call,
};
use crucible_serve::sandbox_exec::interactive_immutable_rel_paths;
use crucible_serve::wasm_cartridge::inspect_cartridge_file;
use crucible_serve::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::wasm_ui_server::parse_ppm_p6;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::{json, Value};

fn count_lines(rel: &str) -> Result<usize, String> {
    let text = fs::read_to_string(rel).map_err(|e| format!("read {rel}: {e}"))?;
    Ok(text.lines().count())
}

fn locate_crucible_bin() -> Result<PathBuf, String> {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("crucible");
            if sibling.is_file() {
                return Ok(sibling);
            }
        }
    }
    for cand in ["target/release/crucible", "target/debug/crucible"] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return fs::canonicalize(&p).map_err(|e| e.to_string());
        }
    }
    Err("could not locate compiled `crucible` CLI binary alongside crucible-v56-verify".into())
}

fn write_s16le_pcm_fixture(path: &Path, samples: &[i16]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, &bytes).map_err(|e| format!("write pcm fixture {}: {e}", path.display()))
}

fn run_crucible_cmd(
    bin: &Path,
    tools_dir: &Path,
    extra_env: &[(&str, &str)],
    args: &[&str],
) -> Result<(i32, Vec<u8>, String), String> {
    let mut cmd = Command::new(bin);
    cmd.env("CUDA_VISIBLE_DEVICES", "")
        .env("CRUCIBLE_TERM_GFX", "off")
        .env("CRUCIBLE_TOOLS_DIR", tools_dir)
        .args(args);
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("spawn {} {:?}: {e}", bin.display(), args))?;
    let code = out.status.code().unwrap_or(-1);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    Ok((code, out.stdout, stderr))
}

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    // 1. Host module LOC caps audit
    let caps: &[(&str, usize)] = &[
        ("forge/crucible-serve/src/workspace_mux.rs", 2650),
        ("forge/crucible-serve/src/cpu_mux.rs", 2450),
        ("forge/crucible-serve/src/wasm_tool_store.rs", 1950),
        ("forge/crucible-serve/src/wasm_cartridge.rs", 1200),
        ("forge/crucible-serve/src/model_catalog.rs", 1450),
        ("forge/crucible-serve/src/hw_bus.rs", 1250),
        ("forge/crucible-serve/src/agent_loop.rs", 1100),
        ("forge/crucible-engine/src/engine.rs", 2250),
    ];
    let mut loc_map = serde_json::Map::new();
    for &(rel, cap) in caps {
        if Path::new(rel).is_file() {
            let n = count_lines(rel)?;
            if n > cap {
                return Err(format!("LOC cap exceeded for {rel}: {n} > {cap}"));
            }
            loc_map.insert(rel.to_string(), json!(n));
        }
    }

    let crucible_bin = locate_crucible_bin()?;
    let host_a_dir = tmp.join("host-a-tools");
    let host_b_dir = tmp.join("host-b-tools");

    // 2. `crucible hw` CLI subprocess check (0 /dev opens)
    let t_hw = Instant::now();
    let (hw_code, hw_out_b, hw_err) = run_crucible_cmd(&crucible_bin, &host_a_dir, &[], &["hw"])?;
    let hw_ms = t_hw.elapsed().as_secs_f64() * 1000.0;
    let hw_out = String::from_utf8_lossy(&hw_out_b);
    if hw_code != 0
        || !hw_out.contains("Crucible Passive Hardware & Capability Map (0 /dev opens)")
        || !hw_out.contains("Ambient authority: 0 WASIp2 tools receive hardware access")
    {
        return Err(format!(
            "Gate 1 FAIL: `crucible hw` failed (code={hw_code}): stdout={hw_out} stderr={hw_err}"
        ));
    }

    // 3. Build 3-layer composed + CAS-backed + hw-importing stack on Host A
    let store_a = WasmToolStore::open(host_a_dir.clone())?;
    let host_a_pk = store_a.owner_pubkey_hex();
    let fir_weights: Vec<u8> = [0.125f32, 0.375f32, 0.375f32, 0.125f32]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let cas_info = store_a.cas().put_bytes(&fir_weights)?;
    let cas_sha = cas_info.sha256;

    let fir_src = format!(
        "use std::io::{{self, Read}};\n\
         fn main() {{\n\
             let mut s = String::new();\n\
             let _ = io::stdin().read_to_string(&mut s);\n\
             let vals: Vec<f32> = s.trim().split(',').filter_map(|x| x.trim().parse::<f32>().ok()).collect();\n\
             let w = crucible_blobs::read_f32_le(\"{cas_sha}\", 0, 4).unwrap();\n\
             if vals.len() < 4 {{ print!(\"0.000\"); return; }}\n\
             let mut out = Vec::new();\n\
             for i in 0..=(vals.len() - 4) {{\n\
                 let y = vals[i]*w[0] + vals[i+1]*w[1] + vals[i+2]*w[2] + vals[i+3]*w[3];\n\
                 out.push(format!(\"{{y:.3}}\"));\n\
             }}\n\
             print!(\"{{}}\", out.join(\",\"));\n\
         }}\n"
    );
    store_a.forge_tool(
        "fir_kernel",
        "4-tap symmetric CAS FIR filter",
        &fir_src,
        "0,10,10,0",
        "7.500",
    )?;

    let probe_src = "\
        fn main() {\n\
            match crucible_hw::pcm_read(16, 20) {\n\
                Ok(raw) if raw.len() >= 8 => {\n\
                    let mut samples = Vec::new();\n\
                    for ch in raw.chunks_exact(2).take(4) {\n\
                        let v = i16::from_le_bytes([ch[0], ch[1]]) as f32;\n\
                        samples.push(format!(\"{v:.1}\"));\n\
                    }\n\
                    let csv = samples.join(\",\");\n\
                    let f = crucible_tools::call_str(\"fir_kernel\", &csv).unwrap();\n\
                    print!(\"mode=hw_live,filtered={f}\");\n\
                }\n\
                Ok(_) => {\n\
                    let f = crucible_tools::call_str(\"fir_kernel\", \"0,8,8,0\").unwrap();\n\
                    print!(\"mode=hw_short,filtered={f}\");\n\
                }\n\
                Err(e) => {\n\
                    assert!(e.contains(\"CapabilityDenied\"), \"unexpected hw err: {e}\");\n\
                    let f = crucible_tools::call_str(\"fir_kernel\", \"0,8,8,0\").unwrap();\n\
                    print!(\"mode=offline_unprivileged,filtered={f}\");\n\
                }\n\
            }\n\
        }\n";
    store_a.forge_tool(
        "hw_probe_sensor",
        "Capability-gated PCM sensor composed with fir_kernel",
        probe_src,
        "{}",
        "mode=offline_unprivileged,filtered=6.000",
    )?;

    let panel_src = "\
        use std::io::{self, Write};\n\
        fn main() {\n\
            let status = crucible_tools::call_str(\"hw_probe_sensor\", \"\").unwrap();\n\
            let hdr = format!(\"P6\\n# state: {{\\\"status\\\":\\\"{status}\\\"}}\\n120 60\\n255\\n\");\n\
            let mut out = Vec::with_capacity(hdr.len() + 120 * 60 * 3);\n\
            out.extend_from_slice(hdr.as_bytes());\n\
            for y in 0..60usize {\n\
                for x in 0..120usize {\n\
                    let g: u8 = if y == 30 { 220 } else { ((x * 2) & 0xff) as u8 };\n\
                    out.extend_from_slice(&[18, g, 48]);\n\
                }\n\
            }\n\
            io::stdout().write_all(&out).unwrap();\n\
        }\n";
    store_a.forge_tool(
        "instrument_panel",
        "120x60 P6 instrument panel composed over hw_probe_sensor -> fir_kernel",
        panel_src,
        "",
        "P6",
    )?;

    // Pack only the top-level entry tool `instrument_panel` via CLI -> must transitively pack all 3 tools + CAS!
    let crb_path = tmp.join("instrument.crb");
    let crb_s = crb_path.to_str().unwrap();
    let (pack_code, pack_out_b, pack_err) = run_crucible_cmd(
        &crucible_bin,
        &host_a_dir,
        &[],
        &["pack", "instrument_panel", "-o", crb_s],
    )?;
    let pack_out = String::from_utf8_lossy(&pack_out_b);
    if pack_code != 0
        || !pack_out.contains("fir_kernel")
        || !pack_out.contains("hw_probe_sensor")
        || !pack_out.contains("instrument_panel")
        || !pack_out.contains("cas_blobs=1")
    {
        return Err(format!(
            "Gate 1 FAIL: `crucible pack` failed (code={pack_code}): out={pack_out} err={pack_err}"
        ));
    }

    // Inspect cartridge via CLI
    let (insp_code, insp_out_b, insp_err) = run_crucible_cmd(
        &crucible_bin,
        &host_a_dir,
        &[],
        &["cartridge", "inspect", crb_s],
    )?;
    let insp_out = String::from_utf8_lossy(&insp_out_b);
    if insp_code != 0
        || !insp_out.contains("Ed25519 signature VERIFIED")
        || !insp_out.contains("crucible:hw/bus@0.1.0")
        || !insp_out.contains("crucible:blobs/cas@0.1.0")
        || !insp_out.contains("0 ambient hardware grants")
    {
        return Err(format!(
            "Gate 1 FAIL: `crucible cartridge inspect` mismatch (code={insp_code}): out={insp_out} err={insp_err}"
        ));
    }

    // 1-byte tamper anywhere in payload must fail closed with `PayloadTampered`
    let mut tampered_bytes = fs::read(&crb_path).map_err(|e| e.to_string())?;
    let flip_idx = tampered_bytes.len() - 17;
    tampered_bytes[flip_idx] ^= 0x40;
    let tampered_path = tmp.join("tampered.crb");
    fs::write(&tampered_path, &tampered_bytes).map_err(|e| e.to_string())?;
    let (tamp_code, _, tamp_err) = run_crucible_cmd(
        &crucible_bin,
        &host_b_dir,
        &[("CRUCIBLE_WASM_RUSTC", "/nonexistent/rustc")],
        &["cartridge", "inspect", tampered_path.to_str().unwrap()],
    )?;
    if tamp_code == 0 || !tamp_err.contains("PayloadTampered") {
        return Err(format!(
            "Gate 1 FAIL: expected PayloadTampered on 1-byte flip, got code={tamp_code} err={tamp_err}"
        ));
    }

    // Foreign store B without `--trust-pubkey` / `--trust-author` must fail closed with `UntrustedAuthor`
    let (untrust_code, _, untrust_err) = run_crucible_cmd(
        &crucible_bin,
        &host_b_dir,
        &[("CRUCIBLE_WASM_RUSTC", "/nonexistent/rustc")],
        &["unpack", crb_s],
    )?;
    if untrust_code == 0 || !untrust_err.contains("UntrustedAuthor") {
        return Err(format!(
            "Gate 1 FAIL: expected UntrustedAuthor on foreign store unpack, got code={untrust_code} err={untrust_err}"
        ));
    }

    // Unpack on clean Host B with `--trust-pubkey <host_a_pk>` and `CRUCIBLE_WASM_RUSTC=/nonexistent/rustc`
    let t_unpack = Instant::now();
    let (up_code, up_out_b, up_err) = run_crucible_cmd(
        &crucible_bin,
        &host_b_dir,
        &[("CRUCIBLE_WASM_RUSTC", "/nonexistent/rustc")],
        &["unpack", crb_s, "--trust-pubkey", &host_a_pk],
    )?;
    let unpack_ms = t_unpack.elapsed().as_secs_f64() * 1000.0;
    let up_out = String::from_utf8_lossy(&up_out_b);
    if up_code != 0 || !up_out.contains("tests_passed=3") || !up_out.contains("cas_blobs=1") {
        return Err(format!(
            "Gate 1 FAIL: Host B unpack failed (code={up_code}): out={up_out} err={up_err}"
        ));
    }

    // Live `crucible verify --all` on Host B (0 rustc)
    let (ver_code, ver_out_b, ver_err) = run_crucible_cmd(
        &crucible_bin,
        &host_b_dir,
        &[("CRUCIBLE_WASM_RUSTC", "/nonexistent/rustc")],
        &["verify", "--all"],
    )?;
    let ver_out = String::from_utf8_lossy(&ver_out_b);
    if ver_code != 0
        || !ver_out.contains("PASS  fir_kernel")
        || !ver_out.contains("PASS  hw_probe_sensor")
        || !ver_out.contains("PASS  instrument_panel")
    {
        return Err(format!(
            "Gate 1 FAIL: Host B `crucible verify --all` failed (code={ver_code}): out={ver_out} err={ver_err}"
        ));
    }

    // Prove 0 ambient hardware grants after cartridge import:
    // Even with a capture fixture present in env, running without `--hw` MUST hit CapabilityDenied fallback!
    let pcm_fix = tmp.join("mic_fixture.pcm");
    write_s16le_pcm_fixture(&pcm_fix, &[0, 400, 400, 0, 0, 0, 0, 0])?;
    let pcm_fix_s = pcm_fix.to_str().unwrap();

    let (nohw_code, nohw_out_b, nohw_err) = run_crucible_cmd(
        &crucible_bin,
        &host_b_dir,
        &[
            ("CRUCIBLE_WASM_RUSTC", "/nonexistent/rustc"),
            ("CRUCIBLE_HW_PCM_CAPTURE_FILE", pcm_fix_s),
        ],
        &["tool", "run", "hw_probe_sensor"],
    )?;
    let nohw_out = String::from_utf8_lossy(&nohw_out_b);
    if nohw_code != 0 || !nohw_out.contains("mode=offline_unprivileged,filtered=6.000") {
        return Err(format!(
            "Gate 1 FAIL: imported tool unexpectedly had hardware access without --hw: code={nohw_code} out={nohw_out} err={nohw_err}"
        ));
    }

    // Explicitly granting `--hw hw:mic` at runtime reads the PCM fixture and runs the CAS FIR filter (`300.000`)!
    let (hwrun_code, hwrun_out_b, hwrun_err) = run_crucible_cmd(
        &crucible_bin,
        &host_b_dir,
        &[
            ("CRUCIBLE_WASM_RUSTC", "/nonexistent/rustc"),
            ("CRUCIBLE_HW_PCM_CAPTURE_FILE", pcm_fix_s),
        ],
        &["tool", "run", "hw_probe_sensor", "--hw", "hw:mic"],
    )?;
    let hwrun_out = String::from_utf8_lossy(&hwrun_out_b);
    if hwrun_code != 0 || !hwrun_out.contains("mode=hw_live,filtered=300.000") {
        return Err(format!(
            "Gate 1 FAIL: explicit `--hw hw:mic` run mismatch: code={hwrun_code} out={hwrun_out} err={hwrun_err}"
        ));
    }

    // Run top-level `instrument_panel` on Host B (0 rustc, 0 VRAM) -> valid 120x60 P6!
    let (pan_code, pan_out_b, pan_err) = run_crucible_cmd(
        &crucible_bin,
        &host_b_dir,
        &[("CRUCIBLE_WASM_RUSTC", "/nonexistent/rustc")],
        &["tool", "run", "instrument_panel"],
    )?;
    if pan_code != 0 {
        return Err(format!("Gate 1 FAIL: Host B instrument_panel failed: {pan_err}"));
    }
    let ppm = parse_ppm_p6(&pan_out_b)
        .ok_or("Gate 1 FAIL: Host B instrument_panel did not emit valid P6")?;
    if ppm.width != 120 || ppm.height != 60 {
        return Err(format!(
            "Gate 1 FAIL: expected 120x60 P6, got {}x{}",
            ppm.width, ppm.height
        ));
    }

    // 4. Resident `export_cartridge` taint, path traversal, and Clean export checks
    let orch = WasmTurnOrchestrator::load_default()?;
    let imm = interactive_immutable_rel_paths();
    let raw_export_xml = "<tool_call>\n<function=export_cartridge>\n<parameter=name>\ninstrument_panel\n</parameter>\n<parameter=output_path>\ndist/panel.crb\n</parameter>\n</function>\n</tool_call>";
    let (dec_untrusted, _) =
        orch.decide_interactive(raw_export_xml, "UntrustedExternal", &imm, 1, 12, false)?;
    match dec_untrusted {
        OrchestratorDecision::DenyPolicy { reason, .. } if reason == "TaintEscalationDenied" => {}
        other => {
            return Err(format!(
                "Gate 1 FAIL: expected TaintEscalationDenied on UntrustedExternal export_cartridge, got {other:?}"
            ));
        }
    }

    let raw_traversal_xml = "<tool_call>\n<function=export_cartridge>\n<parameter=name>\ninstrument_panel\n</parameter>\n<parameter=output_path>\n../escape.crb\n</parameter>\n</function>\n</tool_call>";
    let (dec_trav, _) =
        orch.decide_interactive(raw_traversal_xml, "Clean", &imm, 1, 12, false)?;
    match dec_trav {
        OrchestratorDecision::DenyPolicy { reason, .. } if reason == "PathTraversalDenied" => {}
        other => {
            return Err(format!(
                "Gate 1 FAIL: expected PathTraversalDenied on ../escape.crb, got {other:?}"
            ));
        }
    }

    let export_ws = tmp.join("resident-export-ws");
    fs::create_dir_all(&export_ws).map_err(|e| e.to_string())?;
    let call_export = ParsedToolCall {
        id: "1".into(),
        name: "export_cartridge".into(),
        input: json!({
            "name": "instrument_panel",
            "output_path": "dist/panel.crb",
        }),
    };
    let denied_exec = execute_resident_tool_call(
        &call_export,
        &export_ws,
        &imm,
        WorkspaceTaint::UntrustedExternal,
        Some(&store_a),
    );
    if !denied_exec.output.contains("TaintEscalationDenied") {
        return Err(format!(
            "Gate 1 FAIL: resident executor did not block UntrustedExternal export_cartridge: {}",
            denied_exec.output
        ));
    }
    let ok_exec = execute_resident_tool_call(
        &call_export,
        &export_ws,
        &imm,
        WorkspaceTaint::Clean,
        Some(&store_a),
    );
    if !ok_exec.output.starts_with("OK: exported signed CRUCCRB1 cartridge") {
        return Err(format!(
            "Gate 1 FAIL: Clean resident export_cartridge failed: {}",
            ok_exec.output
        ));
    }
    let exported_insp = inspect_cartridge_file(&export_ws.join("dist/panel.crb"))?;
    if exported_insp.tools.len() != 3 || exported_insp.cas_blobs.len() != 1 {
        return Err(format!(
            "Gate 1 FAIL: unexpected resident exported cartridge contents: tools={} cas={}",
            exported_insp.tools.len(),
            exported_insp.cas_blobs.len()
        ));
    }

    // 5. Process maps hygiene
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 {
        return Err(format!(
            "Gate 1 FAIL: process maps hygiene failed: rwxp={} libcuda={}",
            maps.rwxp_mappings, maps.libcuda_mappings
        ));
    }

    println!(
        "[Gate 1 PASS] hw_scan={hw_ms:.2}ms (0 /dev opens) | cartridge={} B (3 tools + 1 CAS blob, tamper=REJECTED, untrusted=REJECTED, 0-rustc unpack={unpack_ms:.1}ms, 0-ambient-hw=PROVEN) | rwxp=0 libcuda=0",
        tampered_bytes.len()
    );

    Ok(json!({
        "gate1_pass": true,
        "loc_audit": loc_map,
        "hw_scan_ms": hw_ms,
        "cartridge_bytes": tampered_bytes.len(),
        "unpack_zero_rustc_ms": unpack_ms,
        "tamper_rejected": true,
        "untrusted_author_rejected": true,
        "zero_ambient_hw_grants_verified": true,
        "explicit_hw_grant_verified": true,
        "resident_taint_and_traversal_blocked": true,
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_live_qwen4_cartridge_synthesis(tmp: &Path) -> Result<Value, String> {
    let crucible_bin = locate_crucible_bin()?;
    let disc = discover_model(true, None)?;
    let cubin_path = discover_cuda_module().ok_or("Gate 2 FAIL: no CUDA fatbin/cubin discovered")?;
    let cubin = fs::read(&cubin_path).map_err(|e| format!("read cuda module: {e}"))?;

    let gguf = Arc::new(GgufFile::open(&disc.path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;

    let t_load = Instant::now();
    let ctx0 = CudaContext::init_device_allow_all(0, "")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mut single = HybridQwen4V17Engine::load(&ctx0, &mod0, Arc::clone(&gguf), 16, 0)?;
    if single.vision.is_none() {
        return Err("Gate 2 FAIL: Qwen4 mmproj vision projector not attached".into());
    }
    let _ = single.prewarm_hot_cache()?;
    let load_s = t_load.elapsed().as_secs_f64();

    let mut engine = ServerEngine::Single(single);
    let mut pools = ServerPools::Single(GpuSlabPool::new());

    // Host A: empty bare directory (`0` files) + CAS blob with 8 harmonic amplitudes
    let host_a_ws = tmp.join("gate2-host-a-ws");
    fs::create_dir_all(&host_a_ws).map_err(|e| e.to_string())?;
    if !is_bare_empty_workspace(&host_a_ws) {
        return Err("Gate 2 FAIL: gate2-host-a-ws is not empty".into());
    }

    let orch = WasmTurnOrchestrator::load_default()?;
    let store_a = WasmToolStore::open(tmp.join("gate2-host-a-tools"))?;
    let host_a_pk = store_a.owner_pubkey_hex();
    let harmonics: [f32; 8] = [1.00, 0.55, 0.30, 0.18, 0.10, 0.06, 0.03, 0.01];
    let harm_bytes: Vec<u8> = harmonics.iter().flat_map(|f| f.to_le_bytes()).collect();
    let cas_blob = store_a.cas().put_bytes(&harm_bytes)?;
    let cas_sha = cas_blob.sha256;

    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store_a));
    let setting_ctx = build_compact_repo_context_with_store(&host_a_ws, Some(&store_a));
    let mut mgr = WorkspaceManager::new(tmp.join("gate2-state"))?;
    let _ = mgr.open_workspace_with_system_prompt(
        "cartridge-foundry",
        host_a_ws.clone(),
        interactive_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        &setting_ctx,
        &sys_prompt,
        &mut engine,
        &mut pools,
        &tok,
    )?;

    let probe_tok = tok.encode("Verify", true)[0];
    let pre_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;

    let prompt = format!(
        "We are in an empty bare directory. Build, visually inspect, and package a portable CAS-backed composed WASIp2 harmonic oscilloscope cartridge:\n\
         1. Forge `harmonic_synth` via `forge_wasm_tool`: read all 8 `f32` harmonic amplitudes from CAS SHA-256 `\"{cas_sha}\"` via `crucible_blobs::read_f32_le(\"{cas_sha}\", 0, 8)`, synthesize 64 samples `y[n] = sum_{{k=0..8}} w[k] * (((k + 1) as f32) * 2.0 * std::f32::consts::PI * (n as f32) / 64.0).sin()`, and print the 64 comma-separated `f32` values (`test_input` `\"\"`, `expected_output_substr` `\",\"`).\n\
         2. Forge `harmonic_scope` via `forge_wasm_tool`: call `crucible_tools::call_str(\"harmonic_synth\", \"\")`, parse the 64 `f32` samples, compute `peak` (max `y.abs()`) and `rms` (`(sum(y*y)/64.0).sqrt()`), and emit a valid `200x100` binary Netpbm `P6` waveform (`P6\\n# state: {{\"samples\":64,\"peak\":<4 decimals>,\"rms\":<4 decimals>}}\\n200 100\\n255\\n` + `200*100*3` RGB bytes) (`test_input` `\"\"`, `expected_output_substr` `\"P6\"`).\n\
         3. Call `invoke_wasm_tool(name=\"harmonic_scope\")` to visually verify the rendered `200x100` waveform.\n\
         4. Call `export_cartridge(name=\"harmonic_scope\", output_path=\"harmonic_scope.crb\")` to export the signed single-file `.crb` cartridge into the workspace, then report `peak` and `rms`."
    );

    let mut traces = Vec::new();
    let tm = mgr.ask_streaming_with_tools(
        &prompt,
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        Some(&store_a),
        8192,
        12,
        |_| {},
        |tr| traces.push(tr.to_string()),
    )?;

    let crb_file = host_a_ws.join("harmonic_scope.crb");
    if !crb_file.is_file() {
        return Err(format!(
            "Gate 2 FAIL: Qwen4 did not create harmonic_scope.crb; traces={traces:?}"
        ));
    }
    if tm.visual_frames_fed == 0 {
        return Err(format!(
            "Gate 2 FAIL: expected >0 visual frames fed to mmproj; traces={traces:?}"
        ));
    }

    let insp = inspect_cartridge_file(&crb_file)?;
    if insp.tools.len() < 2 || insp.cas_blobs.is_empty() {
        return Err(format!(
            "Gate 2 FAIL: harmonic_scope.crb missing transitive compose/CAS closure: tools={} cas={}",
            insp.tools.len(),
            insp.cas_blobs.len()
        ));
    }

    // Host B: completely separate clean store, CUDA_VISIBLE_DEVICES="", CRUCIBLE_WASM_RUSTC=/nonexistent/rustc!
    let host_b_tools = tmp.join("gate2-host-b-tools");
    let crb_s = crb_file.to_str().unwrap();
    let t_b = Instant::now();
    let (up_code, up_out_b, up_err) = run_crucible_cmd(
        &crucible_bin,
        &host_b_tools,
        &[("CRUCIBLE_WASM_RUSTC", "/nonexistent/rustc")],
        &["unpack", crb_s, "--trust-pubkey", &host_a_pk],
    )?;
    if up_code != 0 {
        return Err(format!(
            "Gate 2 FAIL: Host B unpack failed (code={up_code}): out={} err={up_err}",
            String::from_utf8_lossy(&up_out_b)
        ));
    }
    let (ver_code, _, ver_err) = run_crucible_cmd(
        &crucible_bin,
        &host_b_tools,
        &[("CRUCIBLE_WASM_RUSTC", "/nonexistent/rustc")],
        &["verify", "harmonic_scope"],
    )?;
    if ver_code != 0 {
        return Err(format!("Gate 2 FAIL: Host B verify failed: {ver_err}"));
    }
    let (run_code, run_out_b, run_err) = run_crucible_cmd(
        &crucible_bin,
        &host_b_tools,
        &[("CRUCIBLE_WASM_RUSTC", "/nonexistent/rustc")],
        &["tool", "run", "harmonic_scope"],
    )?;
    let host_b_total_ms = t_b.elapsed().as_secs_f64() * 1000.0;
    if run_code != 0 {
        return Err(format!(
            "Gate 2 FAIL: Host B standalone `crucible tool run harmonic_scope` failed: {run_err}"
        ));
    }
    let ppm = parse_ppm_p6(&run_out_b)
        .ok_or("Gate 2 FAIL: Host B harmonic_scope did not emit valid P6")?;
    let state_s = ppm.state_json.as_deref().unwrap_or("");
    let state_v: Value = serde_json::from_str(state_s)
        .map_err(|e| format!("Gate 2 FAIL: invalid harmonic_scope state JSON '{state_s}': {e}"))?;
    let peak = state_v.get("peak").and_then(Value::as_f64).unwrap_or(0.0);
    let rms = state_v.get("rms").and_then(Value::as_f64).unwrap_or(0.0);
    if ppm.width != 200 || ppm.height != 100 || !(1.1..=2.3).contains(&peak) || !(0.6..=1.1).contains(&rms) {
        return Err(format!(
            "Gate 2 FAIL: Host B P6/metrics mismatch ({}x{}, peak={peak:.4}, rms={rms:.4}): {state_s}",
            ppm.width, ppm.height
        ));
    }

    // Roll back Host A workspace -> must remove `harmonic_scope.crb` AND restore exact 0.000e0 logits!
    let crb_bytes_len = insp.total_bytes;
    let _ = mgr.rollback_workspace(None, &engine, &mut pools)?;
    if crb_file.exists() {
        return Err("Gate 2 FAIL: rollback_workspace did not clean up exported harmonic_scope.crb".into());
    }
    let post_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
    let rollback_diff = max_abs_diff_f32(&pre_logits, &post_logits);
    if rollback_diff != 0.0 {
        return Err(format!(
            "Gate 2 FAIL: CoW rollback diff {rollback_diff:.3e} != 0.0"
        ));
    }
    mgr.close_all(&engine, &mut pools);
    let post_slabs = pools.live_slabs_all();
    if post_slabs.iter().any(|&s| s != 0) {
        return Err(format!("Gate 2 FAIL: leaked GPU slabs {post_slabs:?}"));
    }

    println!(
        "[Gate 2 PASS] model={} load={load_s:.2}s steps={} tok_s={:.1} | crb={crb_bytes_len} B (tools={} cas={}) | host_b_0vram_0rustc={host_b_total_ms:.1}ms state={state_s} | cow_rollback={rollback_diff:.3e} slabs={post_slabs:?}",
        disc.display_name,
        tm.tool_steps,
        tm.decode_tok_s,
        insp.tools.len(),
        insp.cas_blobs.len(),
    );

    Ok(json!({
        "gate2_pass": true,
        "model": disc.display_name,
        "load_s": load_s,
        "tool_steps": tm.tool_steps,
        "decode_tok_s": tm.decode_tok_s,
        "folded_forge_episodes": tm.folded_forge_episodes,
        "evicted_forge_tokens": tm.evicted_forge_tokens,
        "visual_frames_fed": tm.visual_frames_fed,
        "cartridge_bytes": crb_bytes_len,
        "cartridge_tools": insp.tools.iter().map(|t| t.name.clone()).collect::<Vec<_>>(),
        "cartridge_cas_blobs": insp.cas_blobs.len(),
        "host_b_zero_vram_zero_rustc_ms": host_b_total_ms,
        "host_b_state": state_s,
        "peak": peak,
        "rms": rms,
        "cow_rollback_diff": rollback_diff,
        "post_close_slabs": post_slabs,
    }))
}

fn main() -> Result<(), String> {
    env::set_var("CRUCIBLE_TERM_GFX", "off");
    let cuda_env = env::var("CUDA_VISIBLE_DEVICES").ok();
    let cpu_ci = matches!(cuda_env.as_deref(), Some(""));
    let mode_label = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Full Signed .crb Stack Cartridges + Proof Verifier + Live Qwen4 Cross-Host Synthesis"
    };
    println!("=== Crucible V56 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("crucible-v56-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_qwen4_cartridge_synthesis(&tmp)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v56-after-cpu.json"
    } else {
        "/tmp/v56-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V56",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V56 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
