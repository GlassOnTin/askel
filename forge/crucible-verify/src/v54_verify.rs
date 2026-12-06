//! Crucible V54 Verification (`crucible-v54-verify`):
//! Minimalist `.wasm` Voice, Ears, and Compute Primitives + Host Module Tidiness:
//! 1. Modular host source caps (`hw_bus.rs`, `model_catalog.rs`, `wasm_tool_store.rs`, `engine.rs`, `agent_loop.rs`).
//! 2. Content-addressed read-only weight streaming (`crucible:blobs/cas@0.1.0`) with `0` `wasi:filesystem`.
//! 3. Wasm `SIMD128` (`core::arch::wasm32::v128`) + `WasmResourceLimits::compute()` (`> 16 MiB` linear memory)
//!    while preserving the `16 MiB` default cap.
//! 4. Symmetric `pcm_read` (`hw:mic`) + `pcm_write` (`hw:pcm`) + generic model-agnostic `ReplIoPipes`
//!    (`ears_dsp.wasm` + `voice_synth.wasm`, `TaintEscalationDenied` on `UntrustedExternal`).
//! 5. External `.wasm` CLI workflow (`crucible tool blob-put | import | inspect | run`) and static
//!    `PolicyDenied` rejection of `wasi:filesystem` imports.
//! 6. Gate 2 (live `1×` RTX 5090 `Qwen4-35B-A3B`): live forging of a `.wasm` audio + `P6` scope tool
//!    combining `crucible_blobs::` and `crucible_hw::pcm_read`/`pcm_write` with `mmproj` feedback.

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
use crucible_runtime::sandbox::{HwBusCapability, WasmResourceLimits, Wasip2Sandbox};
use crucible_serve::cli_ux::{build_compact_repo_context, discover_cuda_module, discover_model};
use crucible_serve::hw_bus::MockPacketBus;
use crucible_serve::resident_tools::build_interactive_system_prompt;
use crucible_serve::sandbox_exec::interactive_immutable_rel_paths;
use crucible_serve::wasm_io_pipe::{PipeSubcommand, ReplIoPipes};
use crucible_serve::wasm_orchestrator::WasmTurnOrchestrator;
use crucible_serve::wasm_tool_store::{WasmToolStore, WasmToolTestCase};
use crucible_serve::wasm_ui_server::parse_ppm_p6;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::{json, Value};

/// Encode an ASCII string into a valid 16 kHz mono `s16le` `.wav` file using amplitude-keyed
/// 64-sample (`4 ms`) slots (`bit = 1` -> `1 kHz` tone amplitude `12000`, `bit = 0` -> `500`).
fn build_modulated_speech_fixture_wav(message: &[u8]) -> Vec<u8> {
    let samples_per_bit = 64usize;
    let total_bits = message.len() * 8;
    let total_samples = total_bits * samples_per_bit;
    let data_bytes = (total_samples * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36u32 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&16_000u32.to_le_bytes());
    wav.extend_from_slice(&32_000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());

    for &byte in message {
        for bit_idx in 0..8 {
            let bit = (byte >> bit_idx) & 1;
            let amp = if bit == 1 { 12_000.0f32 } else { 400.0f32 };
            for n in 0..samples_per_bit {
                // 1,000 Hz carrier at 16,000 Hz sample rate -> exact period = 16 samples
                let phase = 2.0 * std::f32::consts::PI * (n as f32) / 16.0;
                let s = (amp * phase.sin()).round() as i16;
                wav.extend_from_slice(&s.to_le_bytes());
            }
        }
    }
    wav
}

fn find_crucible_bin() -> Option<PathBuf> {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let cand = dir.join("crucible");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let rel = PathBuf::from("target/release/crucible");
    rel.is_file().then_some(rel)
}

fn count_lines(path: &str) -> Result<usize, String> {
    let txt = fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    Ok(txt.lines().count())
}

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    // 1. Audit modular file line counts when running inside repo checkout
    let mut loc_audit = json!({});
    if Path::new("forge/crucible-serve/src/hw_bus.rs").is_file() {
        let checks = [
            ("forge/crucible-serve/src/hw_bus.rs", 1_200usize),
            ("forge/crucible-serve/src/model_catalog.rs", 1_450usize),
            ("forge/crucible-serve/src/wasm_tool_store.rs", 1_950usize),
            ("forge/crucible-engine/src/engine.rs", 2_500usize),
            ("forge/crucible-serve/src/agent_loop.rs", 1_050usize),
        ];
        let mut map = serde_json::Map::new();
        for (p, cap) in checks {
            let n = count_lines(p)?;
            if n >= cap {
                return Err(format!("Gate 1 FAIL: {p} has {n} lines (>= cap {cap})"));
            }
            map.insert(p.to_string(), json!(n));
        }
        loc_audit = Value::Object(map);
    }

    let store = WasmToolStore::open(tmp.join("gate1-tools"))?;

    // 2. Populate `2.0 MiB` (`524,288` f32 weights) immutable CAS blob:
    //    First 64 floats hold exact matched-filter carrier `sin(2*pi*n/16)` (`n=0..64`),
    //    followed by deterministic voice synthesis basis weights.
    let n_floats = 524_288usize;
    let mut weight_bytes = Vec::with_capacity(n_floats * 4);
    for i in 0..n_floats {
        let v = if i < 64 {
            (2.0 * std::f32::consts::PI * (i as f32) / 16.0).sin()
        } else {
            ((2.0 * std::f32::consts::PI * ((i % 32) as f32)) / 32.0).sin() * 0.5
        };
        weight_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let cas_info = store.cas().put_bytes(&weight_bytes)?;
    let weights_sha = cas_info.sha256.clone();
    if cas_info.byte_len != (n_floats * 4) as u64 {
        return Err(format!("Gate 1 FAIL: unexpected CAS byte_len {}", cas_info.byte_len));
    }

    // 3. Forge `ears_dsp.wasm`: uses `core::arch::wasm32` SIMD128 (`v128` `f32x4_mul`/`f32x4_add`),
    //    streams matched-filter weights from `crucible_blobs::read_f32_le`, reads captured `16 kHz`
    //    PCM from `crucible_hw::pcm_read`, allocates a `24 MiB` scratch arena when `"alloc24m"` is
    //    requested, and demodulates the acoustic message into plain text!
    let ears_src = format!(
        r#"
use core::arch::wasm32::*;
use std::io::Read;

const WEIGHTS_SHA: &str = "{weights_sha}";

fn simd_dot64(samples: &[f32], filt: &[f32]) -> f32 {{
    unsafe {{
        let mut acc = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= 64 {{
            let sv = v128_load(samples.as_ptr().add(i) as *const v128);
            let fv = v128_load(filt.as_ptr().add(i) as *const v128);
            acc = f32x4_add(acc, f32x4_mul(sv, fv));
            i += 4;
        }}
        f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc)
    }}
}}

fn main() {{
    let mut seed = String::new();
    let _ = std::io::stdin().read_to_string(&mut seed);
    let total_len = crucible_blobs::len(WEIGHTS_SHA).expect("cas len");
    assert_eq!(total_len, 2_097_152);
    let filt = crucible_blobs::read_f32_le(WEIGHTS_SHA, 0, 64).expect("cas read filter");

    if seed.trim() == "selftest" {{
        let mut synth = [0.0f32; 64];
        for i in 0..64 {{
            synth[i] = filt[i] * 1000.0;
        }}
        let e = simd_dot64(&synth, &filt).round() as i64;
        println!("ears_selftest_ok:energy={{e}}");
        return;
    }}

    if seed.trim() == "alloc24m" {{
        // Allocate 24 MiB working buffer (> 16 MiB default cap; requires WasmResourceLimits::compute)
        let mut arena = vec![1u8; 24 * 1024 * 1024];
        arena[24 * 1024 * 1024 - 1] = 42;
        println!("alloc24m_ok:{{}}", arena[24 * 1024 * 1024 - 1]);
        return;
    }}

    let raw_pcm = crucible_hw::pcm_read(65_536, 250).expect("pcm_read");
    let _ = crucible_hw::pcm_capture_stop();
    let samples: Vec<f32> = raw_pcm
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32)
        .collect();
    let n_bits = samples.len() / 64;
    let n_bytes = n_bits / 8;
    let mut decoded = Vec::with_capacity(n_bytes);
    for b_idx in 0..n_bytes {{
        let mut byte_val = 0u8;
        for bit_idx in 0..8 {{
            let off = (b_idx * 8 + bit_idx) * 64;
            let corr = simd_dot64(&samples[off..off + 64], &filt);
            if corr > 100_000.0 {{
                byte_val |= 1 << bit_idx;
            }}
        }}
        decoded.push(byte_val);
    }}
    println!("{{}}", String::from_utf8_lossy(&decoded));
}}
"#
    );

    let ears_forged = store.forge_tool(
        "ears_dsp",
        "SIMD128 matched-filter acoustic prompt decoder over crucible:hw/bus + crucible:blobs/cas",
        &ears_src,
        "selftest",
        "ears_selftest_ok:energy=32000",
    )?;
    if ears_forged.inspection.blob_imports != vec!["crucible:blobs/cas@0.1.0".to_string()]
        || ears_forged.inspection.hw_imports != vec!["crucible:hw/bus@0.1.0".to_string()]
        || !ears_forged.inspection.filesystem_imports.is_empty()
        || !ears_forged.inspection.network_imports.is_empty()
    {
        return Err(format!(
            "Gate 1 FAIL: ears_dsp import audit mismatch: {:?}",
            ears_forged.inspection
        ));
    }

    // Verify `24 MiB` working buffer traps under `16 MiB` default cap, and succeeds under `compute()`!
    let default_24m = store.invoke_tool("ears_dsp", b"alloc24m")?;
    if default_24m.ok {
        return Err("Gate 1 FAIL: 24 MiB allocation unexpectedly succeeded under 16 MiB default cap".into());
    }
    let compute_24m = store.invoke_tool_with_options(
        "ears_dsp",
        &[],
        b"alloc24m",
        WasmResourceLimits::compute(),
        None,
    )?;
    if !compute_24m.ok || compute_24m.stdout != "alloc24m_ok:42" {
        return Err(format!(
            "Gate 1 FAIL: 24 MiB allocation failed under WasmResourceLimits::compute(): ok={} trap={:?} err={}",
            compute_24m.ok, compute_24m.trap, compute_24m.stderr
        ));
    }

    // Verify unattached BlobReader returns CapabilityDenied fail-closed
    let bare_sb = Wasip2Sandbox::new()?;
    let wasm_blob_bytes = fs::read(
        store
            .root_dir()
            .join("blobs")
            .join(format!("{}.wasm", ears_forged.entry.sha256)),
    )
    .map_err(|e| e.to_string())?;
    bare_sb.load_component_bytes("ears_unattached", &wasm_blob_bytes)?;
    let unattached_cas = bare_sb.run_tool("ears_unattached", &[], b"selftest")?;
    if unattached_cas.ok || !unattached_cas.stderr.contains("CapabilityDenied") {
        return Err(format!(
            "Gate 1 FAIL: unattached BlobReader did not fail closed with CapabilityDenied: {unattached_cas:?}"
        ));
    }

    // 4. Forge `voice_synth.wasm`: reads assistant reply text on stdin, streams codebook basis from
    //    `crucible_blobs::read_f32_le`, synthesizes `s16le` stereo PCM via `wasm32` `v128` SIMD,
    //    and writes it to `crucible_hw::pcm_write`!
    let voice_src = format!(
        r#"
use core::arch::wasm32::*;
use std::io::Read;

const WEIGHTS_SHA: &str = "{weights_sha}";

fn main() {{
    let mut text = String::new();
    let _ = std::io::stdin().read_to_string(&mut text);
    let basis = crucible_blobs::read_f32_le(WEIGHTS_SHA, 64, 32).expect("cas basis");
    let mut pcm = Vec::with_capacity(text.len().max(1) * 256);
    for (ci, ch) in text.bytes().enumerate() {{
        let gain = 4000.0 + ((ch % 32) as f32) * 150.0;
        unsafe {{
            let gv = f32x4_splat(gain);
            let mut k = 0usize;
            while k + 4 <= 32 {{
                let bv = v128_load(basis.as_ptr().add(k) as *const v128);
                let sv = f32x4_mul(bv, gv);
                let s0 = f32x4_extract_lane::<0>(sv) as i16;
                let s1 = f32x4_extract_lane::<1>(sv) as i16;
                let s2 = f32x4_extract_lane::<2>(sv) as i16;
                let s3 = f32x4_extract_lane::<3>(sv) as i16;
                for s in [s0, s1, s2, s3] {{
                    let b = s.to_le_bytes();
                    pcm.extend_from_slice(&[b[0], b[1], b[0], b[1]]);
                }}
                k += 4;
            }}
        }}
        let _ = ci;
    }}
    match crucible_hw::pcm_write(&pcm) {{
        Ok(q_ms) => println!("voice_ok:bytes={{}}:q_ms={{q_ms}}", pcm.len()),
        Err(_) => println!("voice_offline_ok:bytes={{}}", pcm.len()),
    }}
}}
"#
    );

    let voice_forged = store.forge_tool(
        "voice_synth",
        "SIMD128 waveform synthesizer over crucible:blobs/cas + crucible:hw/bus",
        &voice_src,
        "Hello",
        "voice_offline_ok:bytes=640",
    )?;

    // 5. End-to-end `ReplIoPipes` (`/pipe in ears_dsp hw:mic`, `/pipe out voice_synth hw:pcm`)
    //    with deterministic WAV fixture + TaintEscalationDenied check!
    let wav_path = tmp.join("mic_fixture.wav");
    let expected_msg = "MEASURE VPP CH1";
    fs::write(
        &wav_path,
        build_modulated_speech_fixture_wav(expected_msg.as_bytes()),
    )
    .map_err(|e| e.to_string())?;
    env::set_var("CRUCIBLE_HW_PCM_CAPTURE_FILE", &wav_path);

    let mut pipes = ReplIoPipes::from_cli_specs(
        Some("ears_dsp@hw:mic"),
        Some("voice_synth@hw:pcm"),
    )?;
    let taint_in_err = pipes
        .capture_prompt(Some(&store), "", WorkspaceTaint::UntrustedExternal)
        .expect_err("UntrustedExternal must deny hw:mic input pipe");
    let taint_out_err = pipes
        .emit_reply(Some(&store), "Channel 1 is 3.30 Vpp", WorkspaceTaint::UntrustedExternal)
        .expect_err("UntrustedExternal must deny hw:pcm output pipe");
    if !taint_in_err.contains("TaintEscalationDenied")
        || !taint_out_err.contains("TaintEscalationDenied")
    {
        return Err(format!(
            "Gate 1 FAIL: expected TaintEscalationDenied on UntrustedExternal pipes: in={taint_in_err} out={taint_out_err}"
        ));
    }

    let (_, captured_prompt) = pipes.capture_prompt(Some(&store), "", WorkspaceTaint::Clean)?;
    if captured_prompt != expected_msg {
        return Err(format!(
            "Gate 1 FAIL: ears_dsp decoded {captured_prompt:?} != expected {expected_msg:?}"
        ));
    }
    env::remove_var("CRUCIBLE_HW_PCM_CAPTURE_FILE");

    // Verify `voice_synth` writes exact PCM sample bytes to `MockPacketBus`
    let mock_pcm = Arc::new(MockPacketBus::new(r#"{"bus":"pcm"}"#, |_, _| Ok(Vec::new())));
    let v_exec = store.invoke_tool_with_options(
        "voice_synth",
        &[],
        b"3.30 Vpp",
        WasmResourceLimits::compute(),
        Some(Arc::clone(&mock_pcm) as Arc<dyn HwBusCapability>),
    )?;
    if !v_exec.ok || mock_pcm.total_pcm_bytes() != 8 * 128 {
        return Err(format!(
            "Gate 1 FAIL: voice_synth PCM output mismatch: out={} pcm_bytes={}",
            v_exec.stdout,
            mock_pcm.total_pcm_bytes()
        ));
    }
    let _ = pipes.apply_subcommand(Some(&store), &PipeSubcommand::ClearAll)?;

    // 6. Standalone `crucible tool blob-put | import | inspect | run` CLI verification
    let mut cli_import_ok = false;
    if let Some(crucible_bin) = find_crucible_bin() {
        let cli_tools_dir = tmp.join("cli-tools");
        let blob_file = tmp.join("cli_weights.bin");
        fs::write(&blob_file, &weight_bytes).map_err(|e| e.to_string())?;

        let bp = Command::new(&crucible_bin)
            .env("CRUCIBLE_TOOLS_DIR", &cli_tools_dir)
            .env("CUDA_VISIBLE_DEVICES", "")
            .args(["tool", "blob-put", &blob_file.to_string_lossy()])
            .output()
            .map_err(|e| format!("spawn crucible tool blob-put: {e}"))?;
        let bp_out = String::from_utf8_lossy(&bp.stdout);
        if !bp.status.success() || !bp_out.contains(&weights_sha) {
            return Err(format!("Gate 1 FAIL: crucible tool blob-put failed: {bp_out}"));
        }

        let voice_wasm_path = store
            .root_dir()
            .join("blobs")
            .join(format!("{}.wasm", voice_forged.entry.sha256));
        let imp = Command::new(&crucible_bin)
            .env("CRUCIBLE_TOOLS_DIR", &cli_tools_dir)
            .env("CUDA_VISIBLE_DEVICES", "")
            .args([
                "tool",
                "import",
                "ext_voice",
                &voice_wasm_path.to_string_lossy(),
                "--desc",
                "Externally built SIMD128 voice synth",
                "--test-in",
                "Hi",
                "--test-expect",
                "voice_offline_ok",
            ])
            .output()
            .map_err(|e| format!("spawn crucible tool import: {e}"))?;
        if !imp.status.success() {
            return Err(format!(
                "Gate 1 FAIL: crucible tool import failed: {}",
                String::from_utf8_lossy(&imp.stderr)
            ));
        }

        let run_out = Command::new(&crucible_bin)
            .env("CRUCIBLE_TOOLS_DIR", &cli_tools_dir)
            .env("CUDA_VISIBLE_DEVICES", "")
            .args([
                "tool",
                "run",
                "ext_voice",
                "--compute",
                "--input",
                " Bench Ready ",
            ])
            .output()
            .map_err(|e| format!("spawn crucible tool run: {e}"))?;
        let run_s = String::from_utf8_lossy(&run_out.stdout);
        if !run_out.status.success() || !run_s.contains("voice_offline_ok:") {
            return Err(format!("Gate 1 FAIL: crucible tool run failed: {run_s}"));
        }
        cli_import_ok = true;
    }

    // Also verify `import_wasm_bytes` rejects non-component or FS-importing binaries fail-closed!
    let bad_core_wasm = [0x00u8, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    let bad_err = store
        .import_wasm_bytes("bad_core", "core module", &bad_core_wasm, &[])
        .expect_err("core wasm module must be rejected by import_wasm_bytes");
    if !bad_err.contains("PolicyDenied") && !bad_err.contains("ManifestMismatch") {
        return Err(format!("Gate 1 FAIL: unexpected error on bad import: {bad_err}"));
    }
    let _ = WasmToolTestCase {
        input: String::new(),
        expected_output_substr: String::new(),
    };

    let maps = WasmToolStore::proc_maps_audit()?;
    if !maps.is_clean() {
        return Err(format!("Gate 1 FAIL: /proc/self/maps dirty: {maps:?}"));
    }

    println!(
        "[Gate 1 PASS] cas_2mib_sha={}.. | simd128_ears={captured_prompt:?} | compute_24mib=OK (default_16mib_cap=enforced) | voice_pcm={}B | taint=TaintEscalationDenied | cli_import={cli_import_ok} | rwxp=0 libcuda=0",
        &weights_sha[..12],
        mock_pcm.total_pcm_bytes()
    );

    Ok(json!({
        "gate1_pass": true,
        "loc_audit": loc_audit,
        "cas_blob_sha256": weights_sha,
        "cas_blob_bytes": cas_info.byte_len,
        "ears_decoded_prompt": captured_prompt,
        "compute_24mib_stdout": compute_24m.stdout,
        "default_16mib_trapped": !default_24m.ok,
        "voice_pcm_bytes": mock_pcm.total_pcm_bytes(),
        "cli_import_verified": cli_import_ok,
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_live_qwen4_audio_wasm(tmp: &Path) -> Result<Value, String> {
    let disc = discover_model(true, None)?;
    let cubin_path = discover_cuda_module().ok_or("missing CUDA fatbin/cubin for Gate 2")?;
    let cubin = fs::read(&cubin_path).map_err(|e| format!("read cuda module: {e}"))?;

    let gguf = Arc::new(GgufFile::open(&disc.path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;

    let t_load = Instant::now();
    let ctx0 = CudaContext::init_device_allow_all(0, "")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mut single = HybridQwen4V17Engine::load(&ctx0, &mod0, Arc::clone(&gguf), 16, 0)?;
    if single.vision.is_none() {
        return Err("Gate 2 FAIL: HybridQwen4V17Engine did not auto-attach mmproj-BF16.gguf".into());
    }
    let _ = single.prewarm_hot_cache()?;
    let load_s = t_load.elapsed().as_secs_f64();

    let mut engine = ServerEngine::Single(single);
    let mut pools = ServerPools::Single(GpuSlabPool::new());

    let ws_repo = tmp.join("gate2-repo");
    fs::create_dir_all(ws_repo.join("src")).map_err(|e| e.to_string())?;
    fs::write(
        ws_repo.join("Cargo.toml"),
        "[package]\nname = \"v54-voice-ears\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws_repo.join("src/lib.rs"),
        "pub const AUDIO_RATE_HZ: u32 = 16_000;\n",
    )
    .map_err(|e| e.to_string())?;

    let orch = WasmTurnOrchestrator::load_default()?;
    let store = WasmToolStore::open(tmp.join("gate2-tools"))?;

    // Seed a deterministic 16-float FIR filter table in CAS so Qwen4 can stream it by SHA-256!
    let mut fir_bytes = Vec::with_capacity(64);
    for i in 0..16 {
        let coeff = if i < 4 { 0.25f32 } else { 0.0f32 };
        fir_bytes.extend_from_slice(&coeff.to_le_bytes());
    }
    let fir_blob = store.cas().put_bytes(&fir_bytes)?;
    let fir_sha = fir_blob.sha256.clone();

    // Seed a deterministic 16 kHz mono WAV fixture (`400` samples of `8000` amplitude)
    let wav_path = tmp.join("gate2_mic.wav");
    let mut pcm16 = Vec::with_capacity(800);
    for i in 0..400usize {
        let s: i16 = if (i / 8) % 2 == 0 { 8_000 } else { -8_000 };
        pcm16.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(&wav_path, &pcm16).map_err(|e| e.to_string())?;
    env::set_var("CRUCIBLE_HW_PCM_CAPTURE_FILE", &wav_path);

    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    let repo_ctx = build_compact_repo_context(&ws_repo);

    let mut mgr = WorkspaceManager::new(tmp.join("gate2-state"))?;
    mgr.open_workspace_with_system_prompt(
        "v54-voice-ears",
        ws_repo,
        interactive_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        &repo_ctx,
        &sys_prompt,
        &mut engine,
        &mut pools,
        &tok,
    )?;

    let probe_tok = tok.encode("Verify", true)[0];
    let pre_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;

    let prompt = format!(
        "Forge a WASIp2 audio monitor tool named `audio_scope` using `forge_wasm_tool` that:\n\
         1. Loads 16 `f32` FIR weights from CAS blob `\"{fir_sha}\"` via `crucible_blobs::read_f32_le(\"{fir_sha}\", 0, 16)`.\n\
         2. Calls `crucible_hw::pcm_read(800, 100)` to capture `s16le` samples (falling back to 256 synthetic square-wave `i16` samples of `+/-6000` when `pcm_read` returns `Err` during offline selftest), computes peak absolute amplitude `peak_abs`, and calls `let _ = crucible_hw::pcm_write(&raw_bytes);`.\n\
         3. Emits a valid `200x100` binary Netpbm `P6` oscilloscope image (`P6\\n# state: {{\"fir_len\":16,\"peak\":<peak_abs>}}\\n200 100\\n255\\n` + `200*100*3` RGB bytes) plotting the waveform in bright green on a dark background.\n\
         4. Test with `test_input` `\"\"` and `expected_output_substr` `\"P6\"`, then call `invoke_wasm_tool(name=\"audio_scope\", path=\"hw:mic\")` to inspect the live captured waveform."
    );

    let mut traces = Vec::new();
    let tm = mgr.ask_streaming_with_tools(
        &prompt,
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        Some(&store),
        8192,
        10,
        |_| {},
        |tr| traces.push(tr.to_string()),
    )?;
    env::remove_var("CRUCIBLE_HW_PCM_CAPTURE_FILE");

    if !store.has_tool("audio_scope") {
        return Err(format!(
            "Gate 2 FAIL: Qwen4 did not forge `audio_scope`; traces={traces:?}"
        ));
    }
    let insp = store.inspect_tool("audio_scope")?;
    if insp.static_inspection.blob_imports != vec!["crucible:blobs/cas@0.1.0".to_string()]
        || insp.static_inspection.hw_imports != vec!["crucible:hw/bus@0.1.0".to_string()]
    {
        return Err(format!(
            "Gate 2 FAIL: audio_scope imports mismatch: blob={:?} hw={:?}",
            insp.static_inspection.blob_imports, insp.static_inspection.hw_imports
        ));
    }
    if tm.visual_frames_fed == 0 {
        return Err(format!(
            "Gate 2 FAIL: expected >0 visual frames fed to mmproj; traces={traces:?}"
        ));
    }

    let extract_peak = |s: &str| -> Option<f64> {
        let v: Value = serde_json::from_str(s).ok()?;
        if v.get("fir_len")?.as_u64()? != 16 {
            return None;
        }
        v.get("peak")?.as_f64()
    };

    env::set_var("CRUCIBLE_HW_PCM_CAPTURE_FILE", &wav_path);
    let bus = crucible_serve::hw_bus::open_linux_hw_bus("hw:mic");
    let exec = store.invoke_tool_with_hw_bus("audio_scope", b"", Some(bus))?;
    env::remove_var("CRUCIBLE_HW_PCM_CAPTURE_FILE");
    let ppm = parse_ppm_p6(&exec.stdout_bytes)
        .ok_or("Gate 2 FAIL: audio_scope did not output valid P6")?;
    let state_s = ppm.state_json.as_deref().unwrap_or("");
    let peak_8k = extract_peak(state_s).unwrap_or(0.0);

    // Differential proof: double the fixture amplitude (`16,000`) and verify `peak` scales ~2x.
    let wav_16k_path = tmp.join("gate2_mic_16k.wav");
    let mut pcm16_hi = Vec::with_capacity(800);
    for i in 0..400usize {
        let s: i16 = if (i / 8) % 2 == 0 { 16_000 } else { -16_000 };
        pcm16_hi.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(&wav_16k_path, &pcm16_hi).map_err(|e| e.to_string())?;
    env::set_var("CRUCIBLE_HW_PCM_CAPTURE_FILE", &wav_16k_path);
    let bus_hi = crucible_serve::hw_bus::open_linux_hw_bus("hw:mic");
    let exec_hi = store.invoke_tool_with_hw_bus("audio_scope", b"", Some(bus_hi))?;
    env::remove_var("CRUCIBLE_HW_PCM_CAPTURE_FILE");
    let ppm_hi = parse_ppm_p6(&exec_hi.stdout_bytes)
        .ok_or("Gate 2 FAIL: audio_scope 16k run did not output valid P6")?;
    let state_hi_s = ppm_hi.state_json.as_deref().unwrap_or("");
    let peak_16k = extract_peak(state_hi_s).unwrap_or(0.0);
    let ratio = if peak_8k > 0.0 { peak_16k / peak_8k } else { 0.0 };

    if ppm.width != 200 || ppm.height != 100 || !(1.85..=2.15).contains(&ratio) {
        return Err(format!(
            "Gate 2 FAIL: audio_scope P6/state mismatch ({}x{}, ratio={ratio:.3}): 8k={state_s} | 16k={state_hi_s}",
            ppm.width, ppm.height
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
        "[Gate 2 PASS] model={} load={load_s:.2}s steps={} tok_s={:.1} vis_frames={} | audio_scope 8k={state_s} 16k={state_hi_s} (ratio={ratio:.3}) | cow_rollback={rollback_diff:.3e} | slabs={post_slabs:?}",
        disc.display_name, tm.tool_steps, tm.decode_tok_s, tm.visual_frames_fed
    );

    Ok(json!({
        "gate2_pass": true,
        "model": disc.display_name,
        "load_s": load_s,
        "tool_steps": tm.tool_steps,
        "decode_tok_s": tm.decode_tok_s,
        "visual_frames_fed": tm.visual_frames_fed,
        "audio_scope_state_8k": state_s,
        "audio_scope_state_16k": state_hi_s,
        "peak_ratio_16k_vs_8k": ratio,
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
        "Full Minimalist WASIp2 Voice/Ears/CAS/SIMD128 + Live Qwen4 Verification"
    };
    println!("=== Crucible V54 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("crucible-v54-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_qwen4_audio_wasm(&tmp)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v54-after-cpu.json"
    } else {
        "/tmp/v54-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V54",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V54 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
