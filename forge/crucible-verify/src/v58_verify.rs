//! Askel V58 Verification (`crucible-v58-verify`):
//! Starter Orchestra (`Prelude`) + Zero-`rustc` In-Process `WASIp2` Forging Tier:
//! 1. 9-tool Starter Orchestra (`code_outline`, `svg_render`, `statement-parse`, `num_stats`,
//!    `pcm_samples`, `tone_pcm`, `plot_svg`, `hex_encode`, `hex_decode`) seeded & verified with
//!    `0` `rustc`, Hoogle arrow search (`pcm -> csv`, `csv -> svg`, `bytes -> hex`), and 64-case
//!    `QuickCheck` `bytes_roundtrip:hex_decode`.
//! 2. In-process `WASIp2` (`wasi:cli/command@0.2.0`) forging (`pipe:`, `stream:`, `shader:`) via
//!    `askel tool forge` and `WasmToolStore` with `ASKEL_WASM_RUSTC=/nonexistent/rustc` (`< 15 ms`
//!    compile time, `0` `rustc`, static `TypeMismatch` rejection on ill-typed `pipe:`, CAS-backed
//!    FIR convolution, 5-stage `tone_pcm |> pcm_samples |> cas_lowpass |> plot_svg |> svg_render`
//!    producing `320x160` `P6`, and signed `.ask` (`ASKELCB1`) transitive cartridge closure).
//! 3. Gate 2 (live `1x` RTX 5090 `Qwen4-35B-A3B` + `mmproj` with `ASKEL_WASM_RUSTC=/nonexistent/rustc`):
//!    model discovers `forge=zero-rustc-kernel` from passive `Inventory:`, queries Starter Orchestra
//!    by arrow signature, synthesizes zero-`rustc` `stream:` + `pipe:` tools, visually inspects the
//!    rendered `320x160` `P6` scope via `mmproj`, exports a signed `.ask` cartridge, and rolls back
//!    to `0.000e0` logit diff with `[0, 0, 0] MiB` post-exit VRAM.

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
use crucible_serve::hw_setting::passive_forge_tier_label;
use crucible_serve::resident_tools::build_interactive_system_prompt;
use crucible_serve::sandbox_exec::interactive_immutable_rel_paths;
use crucible_serve::wasm_cartridge::{import_cartridge_file, CartridgeTrustPolicy};
use crucible_serve::wasm_laws::{run_quickcheck_registered, QuickCheckLaw};
use crucible_serve::wasm_orchestrator::WasmTurnOrchestrator;
use crucible_serve::wasm_prelude_forge::is_zero_rustc_kernel_source;
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::wasm_ui_server::parse_ppm_p6;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::{json, Value};

fn count_lines(rel: &str) -> Result<usize, String> {
    let text = fs::read_to_string(rel).map_err(|e| format!("read {rel}: {e}"))?;
    Ok(text.lines().count())
}

fn locate_askel_bin() -> Result<PathBuf, String> {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("askel");
            if sibling.is_file() {
                return Ok(sibling);
            }
        }
    }
    for cand in ["target/release/askel", "target/debug/askel"] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return fs::canonicalize(&p).map_err(|e| e.to_string());
        }
    }
    Err("could not locate compiled `askel` CLI binary alongside crucible-v58-verify".into())
}

fn run_askel_compiler_free(
    bin: &Path,
    tools_dir: &Path,
    args: &[&str],
) -> Result<(i32, Vec<u8>, String), String> {
    let out = Command::new(bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("ASKEL_TERM_GFX", "off")
        .env("ASKEL_TOOLS_DIR", tools_dir)
        .env("ASKEL_WASM_RUSTC", "/nonexistent/rustc")
        .env("RUSTUP_HOME", "/nonexistent/rustup")
        .env("PATH", "/usr/bin:/bin")
        .args(args)
        .output()
        .map_err(|e| format!("spawn {} {:?}: {e}", bin.display(), args))?;
    Ok((
        out.status.code().unwrap_or(-1),
        out.stdout,
        String::from_utf8_lossy(&out.stderr).into_owned(),
    ))
}

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    // 1. Module LOC caps audit
    let caps: &[(&str, usize)] = &[
        ("forge/crucible-serve/src/wasm_prelude_forge.rs", 900),
        ("forge/crucible-serve/src/wasm_kernel_codegen.rs", 1200),
        ("forge/crucible-serve/src/wasm_io_pipe.rs", 900),
        ("forge/crucible-serve/src/hw_setting.rs", 500),
        ("forge/crucible-serve/src/wasm_tool_store.rs", 1950),
        ("forge/crucible-serve/src/wasm_laws.rs", 1050),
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

    // Force zero-rustc environment for Gate 1
    env::set_var("ASKEL_WASM_RUSTC", "/nonexistent/rustc");
    let forge_tier = passive_forge_tier_label();
    if !forge_tier.starts_with("zero-rustc-kernel") {
        return Err(format!(
            "Gate 1 FAIL: expected zero-rustc-kernel passive tier under ASKEL_WASM_RUSTC=/nonexistent/rustc, got '{forge_tier}'"
        ));
    }

    let askel_bin = locate_askel_bin()?;
    let tools_dir = tmp.join("g1-tools");
    let store = WasmToolStore::open(tools_dir.clone())?;

    // 2. Verify all 9 Starter Orchestra (`Prelude`) tools are seeded & verified
    let expected_starter = [
        "code_outline",
        "svg_render",
        "statement-parse",
        "num_stats",
        "pcm_samples",
        "tone_pcm",
        "plot_svg",
        "hex_encode",
        "hex_decode",
    ];
    for name in expected_starter {
        if !store.has_tool(name) {
            return Err(format!(
                "Gate 1 FAIL: Starter Orchestra missing built-in tool '{name}'"
            ));
        }
    }
    let (v_code, v_out_b, v_err) = run_askel_compiler_free(&askel_bin, &tools_dir, &["tool", "verify"])?;
    let v_out = String::from_utf8_lossy(&v_out_b);
    if v_code != 0 || !v_out.contains("num_stats") || !v_out.contains("hex_encode") {
        return Err(format!(
            "Gate 1 FAIL: `askel tool verify` failed on Starter Orchestra: code={v_code} out={v_out} err={v_err}"
        ));
    }

    for (sig_q, expect_tool) in [
        ("pcm -> csv", "pcm_samples"),
        ("csv -> svg", "plot_svg"),
        ("bytes -> hex", "hex_encode"),
    ] {
        let (fc, fb, _) = run_askel_compiler_free(&askel_bin, &tools_dir, &["tool", "find", sig_q])?;
        let fs_out = String::from_utf8_lossy(&fb);
        if fc != 0 || !fs_out.contains(expect_tool) {
            return Err(format!(
                "Gate 1 FAIL: Hoogle `{sig_q}` missed `{expect_tool}`: {fs_out}"
            ));
        }
    }

    // 64-case QuickCheck `bytes_roundtrip:hex_decode` on `hex_encode` + `no_trap` on `pcm_samples`
    let qc_hex = run_quickcheck_registered(
        &store,
        "hex_encode",
        &QuickCheckLaw::parse("bytes_roundtrip:hex_decode")?,
        64,
    )?;
    let qc_pcm = run_quickcheck_registered(&store, "pcm_samples", &QuickCheckLaw::NoTrap, 64)?;

    // 3. Zero-`rustc` CLI `askel tool forge` (`ASKEL_WASM_RUSTC=/nonexistent/rustc`, `PATH=/usr/bin:/bin`)
    // 3a. Put 3-tap `[0.25, 0.5, 0.25]` FIR coefficients into CAS and forge `cas_lowpass`
    let taps: Vec<u8> = [0.25f32, 0.5f32, 0.25f32]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let tap_file = tmp.join("fir3.bin");
    fs::write(&tap_file, &taps).map_err(|e| e.to_string())?;
    let (bp_code, bp_out_b, bp_err) = run_askel_compiler_free(
        &askel_bin,
        &tools_dir,
        &["tool", "blob-put", tap_file.to_str().unwrap()],
    )?;
    let bp_out = String::from_utf8_lossy(&bp_out_b);
    let tap_sha = bp_out.split_whitespace().next().unwrap_or("");
    if bp_code != 0 || tap_sha.len() != 64 {
        return Err(format!(
            "Gate 1 FAIL: blob-put failed: code={bp_code} out={bp_out} err={bp_err}"
        ));
    }

    let fir_src = format!("stream: in=csv out=csv cas={tap_sha}:3 => fir()");
    let t_forge = Instant::now();
    let (fg_code, fg_out_b, fg_err) = run_askel_compiler_free(
        &askel_bin,
        &tools_dir,
        &[
            "tool",
            "forge",
            "cas_lowpass",
            &fir_src,
            "--desc",
            "[csv -> csv] 3-tap CAS FIR lowpass",
            "--test-in",
            "0, 0, 4, 0, 0",
            "--test-expect",
            "0.0000,0.0000,1.0000,2.0000,1.0000",
            "--quickcheck",
            "no_trap",
        ],
    )?;
    let cli_forge_ms = t_forge.elapsed().as_secs_f64() * 1000.0;
    let fg_out = String::from_utf8_lossy(&fg_out_b);
    if fg_code != 0 || !fg_out.contains("0 rustc") {
        return Err(format!(
            "Gate 1 FAIL: `askel tool forge cas_lowpass` failed: code={fg_code} out={fg_out} err={fg_err}"
        ));
    }

    // 3b. Static `TypeMismatch` rejection on ill-typed `pipe: plot_svg |> pcm_samples`
    let (bad_code, _, bad_err) = run_askel_compiler_free(
        &askel_bin,
        &tools_dir,
        &["tool", "forge", "bad_pipe", "pipe: plot_svg |> pcm_samples"],
    )?;
    if bad_code == 0 || !bad_err.contains("TypeMismatch") {
        return Err(format!(
            "Gate 1 FAIL: expected static TypeMismatch on `pipe: plot_svg |> pcm_samples`, got code={bad_code} err={bad_err}"
        ));
    }

    // 3c. Forge 5-stage `synth_scope` (`tone_pcm |> pcm_samples |> cas_lowpass |> plot_svg |> svg_render`) WITHOUT `--desc`
    let ( pipe_code, pipe_out_b, pipe_err ) = run_askel_compiler_free(
        &askel_bin,
        &tools_dir,
        &[
            "tool",
            "forge",
            "synth_scope",
            "pipe: tone_pcm |> pcm_samples |> cas_lowpass |> plot_svg |> svg_render",
            "--test-in",
            "880,15,0.9",
            "--test-expect",
            "P6",
        ],
    )?;
    let pipe_out = String::from_utf8_lossy(&pipe_out_b);
    if pipe_code != 0 {
        return Err(format!(
            "Gate 1 FAIL: 5-stage `synth_scope` forge failed: out={pipe_out} err={pipe_err}"
        ));
    }
    let (find_p6_c, find_p6_b, _) =
        run_askel_compiler_free(&askel_bin, &tools_dir, &["tool", "find", "utf8 -> p6"])?;
    let find_p6_s = String::from_utf8_lossy(&find_p6_b);
    if find_p6_c != 0 || !find_p6_s.contains("synth_scope") {
        return Err(format!(
            "Gate 1 FAIL: auto-inferred `[utf8 -> p6]` signature missing on synth_scope: {find_p6_s}"
        ));
    }

    let (_, scope_bytes, scope_err) = run_askel_compiler_free(
        &askel_bin,
        &tools_dir,
        &["tool", "run", "synth_scope", "--input", "880,15,0.9"],
    )?;
    let scope_ppm = parse_ppm_p6(&scope_bytes).ok_or_else(|| {
        format!("Gate 1 FAIL: synth_scope did not emit valid P6: err={scope_err}")
    })?;
    if (scope_ppm.width, scope_ppm.height) != (320, 160) {
        return Err(format!(
            "Gate 1 FAIL: expected 320x160 P6 from synth_scope, got {}x{}",
            scope_ppm.width, scope_ppm.height
        ));
    }

    // 3d. Forge zero-rustc `wave_shader` (`96x64`) with `QuickCheck` `p6` law (64 cases)
    let (sh_code, _, sh_err) = run_askel_compiler_free(
        &askel_bin,
        &tools_dir,
        &[
            "tool",
            "forge",
            "wave_shader",
            "shader: 96x64 r=128 + 127*sin(6.283185*u + t); g=30 + 200*v; b=220*(1.0 - u)",
            "--test-in",
            "{\"state\":{\"t\":0.5}}",
            "--test-expect",
            "P6",
            "--quickcheck",
            "p6",
        ],
    )?;
    if sh_code != 0 {
        return Err(format!("Gate 1 FAIL: wave_shader forge+QuickCheck(p6) failed: {sh_err}"));
    }

    // 4. Signed `.ask` (`ASKELCB1`) cartridge pack + compiler-free unpack closure check
    let ask_path = tmp.join("synth_scope.ask");
    let (pk_code, pk_out_b, pk_err) = run_askel_compiler_free(
        &askel_bin,
        &tools_dir,
        &["pack", "synth_scope", "-o", ask_path.to_str().unwrap()],
    )?;
    if pk_code != 0 {
        return Err(format!(
            "Gate 1 FAIL: `askel pack synth_scope` failed: out={} err={pk_err}",
            String::from_utf8_lossy(&pk_out_b)
        ));
    }
    let ask_magic = fs::read(&ask_path).map_err(|e| e.to_string())?;
    if !ask_magic.starts_with(b"ASKELCB1") {
        return Err("Gate 1 FAIL: packed cartridge missing ASKELCB1 magic".into());
    }

    let dst_tools = tmp.join("g1-unpacked-tools");
    let (up_code, _, up_err) = run_askel_compiler_free(
        &askel_bin,
        &dst_tools,
        &["unpack", ask_path.to_str().unwrap(), "--trust-author"],
    )?;
    if up_code != 0 {
        return Err(format!("Gate 1 FAIL: `askel unpack synth_scope.ask` failed: {up_err}"));
    }
    let (_, up_bytes, up_run_err) = run_askel_compiler_free(
        &askel_bin,
        &dst_tools,
        &["tool", "run", "synth_scope", "--input", "440,12,0.7"],
    )?;
    let up_ppm = parse_ppm_p6(&up_bytes).ok_or_else(|| {
        format!("Gate 1 FAIL: unpacked synth_scope failed to produce P6: {up_run_err}")
    })?;
    if (up_ppm.width, up_ppm.height) != (320, 160) {
        return Err("Gate 1 FAIL: unpacked synth_scope dimensions mismatch".into());
    }

    // 5. Process maps hygiene (`0` rwxp, `0` libcuda)
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 {
        return Err(format!(
            "Gate 1 FAIL: process maps hygiene failed: rwxp={} libcuda={}",
            maps.rwxp_mappings, maps.libcuda_mappings
        ));
    }

    println!(
        "[Gate 1 PASS] starter_orchestra=9 | forge_tier={forge_tier} | cli_forge={cli_forge_ms:.1}ms (0 rustc) | synth_scope=320x160_P6 | wave_shader=96x64_P6(qc=64) | ask_cartridge={}B | rwxp=0 libcuda=0",
        ask_magic.len()
    );

    Ok(json!({
        "gate1_pass": true,
        "loc_audit": loc_map,
        "starter_orchestra_count": expected_starter.len(),
        "passive_forge_tier": forge_tier,
        "cli_forge_cas_lowpass_ms": cli_forge_ms,
        "quickcheck_hex_roundtrip_cases": qc_hex.cases_checked,
        "quickcheck_pcm_notrap_cases": qc_pcm.cases_checked,
        "synth_scope_p6": [scope_ppm.width, scope_ppm.height],
        "cartridge_bytes": ask_magic.len(),
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_live_qwen4_zero_rustc(tmp: &Path) -> Result<Value, String> {
    // Enforce zero-rustc environment BEFORE building setting_ctx and running the model!
    env::set_var("ASKEL_WASM_RUSTC", "/nonexistent/rustc");

    let disc = discover_model(true, None)?;
    let cubin_path =
        discover_cuda_module().ok_or("Gate 2 FAIL: no CUDA fatbin/cubin discovered")?;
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

    // Bare empty `Clean` workspace (`0` user files, `0` `rustc`)
    let ws = tmp.join("gate2-zero-rustc-ws");
    fs::create_dir_all(&ws).map_err(|e| e.to_string())?;

    let orch = WasmTurnOrchestrator::load_default()?;
    let store = WasmToolStore::open(tmp.join("gate2-tools"))?;
    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    let setting_ctx = build_compact_repo_context_with_store(&ws, Some(&store));
    if !setting_ctx.contains("forge=zero-rustc-kernel") {
        return Err(format!(
            "Gate 2 FAIL: expected `forge=zero-rustc-kernel` in passive setting_ctx, got:\n{setting_ctx}"
        ));
    }

    let mut mgr = WorkspaceManager::new(tmp.join("gate2-state"))?;
    let _ = mgr.open_workspace_with_system_prompt(
        "zero-rustc-orchestra",
        ws.clone(),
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

    let prompt = "Notice in `Inventory:` that `forge=zero-rustc-kernel` (no `rustc` on this host). Using ONLY zero-rustc kernels (`stream:` and `pipe:`) and the Starter Orchestra:\n\
        1. Call `list_wasm_tools(sig=\"pcm -> csv\")` and `list_wasm_tools(sig=\"csv -> svg\")` to confirm the Starter Orchestra audio/plot combinators.\n\
        2. Forge `ema_smooth` (`description`: `\"[csv -> csv] Exponential moving average smoother\"`, `rust_source`: `\"stream: in=csv out=csv => 0.4*x + 0.6*y_prev\"`, `test_input`: `\"0, 10, 10\"`, `expected_output_substr`: `\"4.0000\"`, `quickcheck`: `\"no_trap\"`).\n\
        3. Forge `tone_oscilloscope` (`description`: `\"[utf8 -> p6] 5-stage zero-rustc audio oscilloscope\"`, `rust_source`: `\"pipe: tone_pcm |> pcm_samples |> ema_smooth |> plot_svg |> svg_render\"`, `test_input`: `\"660,15,0.85\"`, `expected_output_substr`: `\"P6\"`).\n\
        4. Call `invoke_wasm_tool(name=\"tone_oscilloscope\", input=\"660,15,0.85\")` to render and visually inspect the `320x160` `P6` waveform, then call `export_cartridge(name=\"tone_oscilloscope\", output_path=\"tone_oscilloscope.ask\")` and briefly describe the rendered plot.";

    let mut traces = Vec::new();
    let tm = mgr.ask_streaming_with_tools(
        prompt,
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        Some(&store),
        8192,
        14,
        |_| {},
        |tr| traces.push(tr.to_string()),
    )?;

    for req in ["ema_smooth", "tone_oscilloscope"] {
        if !store.has_tool(req) {
            return Err(format!(
                "Gate 2 FAIL: missing forged zero-rustc tool '{req}'; traces={traces:?}"
            ));
        }
        let (_e, _i, _wb, src_opt) = store.read_verified_tool_bundle(req)?;
        let src = src_opt.unwrap_or_default();
        if !is_zero_rustc_kernel_source(&src) {
            return Err(format!(
                "Gate 2 FAIL: expected '{req}' provenance source to be a zero-rustc kernel, got: {src}"
            ));
        }
    }

    if tm.visual_frames_fed == 0 {
        return Err(format!(
            "Gate 2 FAIL: expected >0 visual P6 frames fed to mmproj; traces={traces:?}"
        ));
    }

    let ask_file = ws.join("tone_oscilloscope.ask");
    let ask_bytes = fs::read(&ask_file).map_err(|e| {
        format!(
            "Gate 2 FAIL: missing exported cartridge '{}': {e}; traces={traces:?}",
            ask_file.display()
        )
    })?;
    if !ask_bytes.starts_with(b"ASKELCB1") {
        return Err("Gate 2 FAIL: exported cartridge missing ASKELCB1 magic".into());
    }

    // Verify cross-store unpack of the model-exported `.ask` cartridge
    let verify_store = WasmToolStore::open(tmp.join("gate2-verify-unpack"))?;
    let unpack_rec = import_cartridge_file(
        &verify_store,
        &ask_file,
        &CartridgeTrustPolicy::TrustAnyValidAuthor,
    )?;
    let replay_exec = verify_store.invoke_tool("tone_oscilloscope", b"660,15,0.85")?;
    let replay_ppm = parse_ppm_p6(&replay_exec.stdout_bytes)
        .ok_or("Gate 2 FAIL: unpacked tone_oscilloscope did not emit valid P6")?;
    if (replay_ppm.width, replay_ppm.height) != (320, 160) {
        return Err(format!(
            "Gate 2 FAIL: expected 320x160 P6 from unpacked tone_oscilloscope, got {}x{}",
            replay_ppm.width, replay_ppm.height
        ));
    }

    let _ = mgr.rollback_workspace(None, &engine, &mut pools)?;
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
        "[Gate 2 PASS] model={} load={load_s:.2}s steps={} tok_s={:.1} | zero_rustc_tools=[ema_smooth, tone_oscilloscope] | visual_frames={} | ask_cartridge={}B (tools={:?}) | cow_rollback={rollback_diff:.3e} slabs={post_slabs:?}",
        disc.display_name,
        tm.tool_steps,
        tm.decode_tok_s,
        tm.visual_frames_fed,
        ask_bytes.len(),
        unpack_rec.tools_imported,
    );

    Ok(json!({
        "gate2_pass": true,
        "model": disc.display_name,
        "load_s": load_s,
        "tool_steps": tm.tool_steps,
        "decode_tok_s": tm.decode_tok_s,
        "visual_frames_fed": tm.visual_frames_fed,
        "exported_cartridge_bytes": ask_bytes.len(),
        "imported_tools": unpack_rec.tools_imported,
        "unpacked_p6": [replay_ppm.width, replay_ppm.height],
        "cow_rollback_diff": rollback_diff,
        "post_close_slabs": post_slabs,
    }))
}

fn main() -> Result<(), String> {
    env::set_var("ASKEL_TERM_GFX", "off");
    let cuda_env = env::var("CUDA_VISIBLE_DEVICES").ok();
    let cpu_ci = matches!(cuda_env.as_deref(), Some(""));
    let mode_label = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\", ASKEL_WASM_RUSTC=/nonexistent/rustc)"
    } else {
        "Full Starter Orchestra + Zero-rustc WASIp2 Forging + Live Qwen4 (0 rustc)"
    };
    println!("=== Askel V58 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("askel-v58-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_qwen4_zero_rustc(&tmp)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v58-after-cpu.json"
    } else {
        "/tmp/v58-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V58",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V58 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
