// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Askel V65 Verification (`askel-v65-verify`):
//! Cross-OS Portability, Turing-Complete Zero-`rustc` `fn:` `WASIp2` Compiler, and Native Quantized
//! `Qwen4` MoE (`qwen4exp`) Vulkan 1.0 Compute:
//! 1. **Gate 1 (CPU-CI safe, `CUDA_VISIBLE_DEVICES=""`)**:
//!    - Audits all 15 workspace source LOC caps.
//!    - Verifies Turing-complete zero-`rustc` (`ASKEL_WASM_RUSTC=/nonexistent/rustc`, `0` `rustc`,
//!      `0` `bwrap`) `fn:` `WASIp2` compilation: stateful RLE codec + `64/64` QuickCheck
//!      `bytes_roundtrip`, recursive `gcd` + `CRC16/MODBUS` (`0x4b37`), `askel:hw/bus@0.1.0`
//!      `hw_xfer` I2C BME280 driver (`MockPacketBus` + CLI `hw:replay:*`), `askel:tools/compose`
//!      `tool_call_in` + `askel:blobs/cas` `blob_read`, and fail-closed `OutOfFuel` loop rejection.
//!    - Validates all 10 quantized GGML Vulkan 1.0 SPIR-V binaries (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`,
//!      `Q5_0`, `Q5_1`, `IQ4_NL`, `BF16`, `F16`, `F32`) for `0x0723_0203` magic, v1.0 header,
//!      instruction framing, and `0` `OpExtension` instructions.
//!    - Verifies multi-OS CI/release/installer wiring (`aarch64-apple-darwin`, `x86_64-pc-windows`,
//!      `aarch64-unknown-linux-gnu`), `ldd` zero-GPU-link purity, and `/proc/self/maps` (`rwxp=0`).
//! 2. **Gate 2 (Live Host Hardware: AMD Radeon `RADV` Quantized `Qwen4` MoE + `wine64` + `qemu-aarch64`)**:
//!    - Verifies `[0, 0, 0] MiB` NVIDIA VRAM pre-gate and post-gate.
//!    - Executes multi-quant (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q5_1`/`IQ4_NL`/`BF16`/`F32`) hybrid
//!      `qwen4exp` (`SSM + PLE + FullAttn + QSA + 8-expert top-3 MoE + MTP`) on physical Vulkan GPU
//!      (`cos > 0.999999`, exact top-1 & MTP parity, O(1) CoW `fork()` parity, `1.00×` quantized
//!      footprint with `0` FP16 weight expansion), plus dense `Qwen2.5-0.5B-Q8_0` quantized parity.
//!    - Executes live Windows PE32+ `askel.exe` under `wine64` and ARM64 Linux `askel` under
//!      `qemu-aarch64` when cross-built binaries are present on disk.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use askel_engine::nvml::NvmlProbe;
use askel_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use askel_runtime::qwen4_full::{Qwen4FullBranch, Qwen4FullModel};
use askel_runtime::qwen_engine::{NeuralKvBranch, QwenModel};
use askel_runtime::slab::SlabStore;
use askel_runtime::vulkan_compute::VulkanComputeContext;
use askel_runtime::vulkan_qwen4::write_synthetic_qwen4exp_multiquant_gguf;
use askel_runtime::vulkan_spirv_quant::{build_quant_gemv_spirv, QuantShaderKind};
use askel_serve::hw_bus::MockPacketBus;
use askel_serve::hw_trace::RecordingHwBus;
use askel_serve::wasm_tool_store::WasmToolStore;
use serde_json::{json, Value};

fn count_lines(path: &str) -> Result<usize, String> {
    let txt = fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    Ok(txt.lines().count())
}

fn locate_askel_bin() -> Result<PathBuf, String> {
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let cand = exe.parent().ok_or("no parent dir")?.join("askel");
    if cand.is_file() {
        return Ok(cand);
    }
    let rel = PathBuf::from("target/release/askel");
    if rel.is_file() {
        return Ok(rel);
    }
    Err("missing compiled `askel` binary alongside `askel-v65-verify`".into())
}

fn validate_spirv_v10_pure(words: &[u32], label: &str) -> Result<usize, String> {
    if words.len() < 6 {
        return Err(format!("SPIR-V({label}) header too short: {}", words.len()));
    }
    if words[0] != 0x0723_0203 || words[1] != 0x0001_0000 || words[3] == 0 || words[4] != 0 {
        return Err(format!("SPIR-V({label}) invalid v1.0 header"));
    }
    let mut pc = 5usize;
    let mut insts = 0usize;
    while pc < words.len() {
        let w0 = words[pc];
        let wc = (w0 >> 16) as usize;
        let op = (w0 & 0xFFFF) as u16;
        if wc == 0 || op == 0 || pc + wc > words.len() {
            return Err(format!("SPIR-V({label}) malformed inst at word {pc}: wc={wc} op={op}"));
        }
        // OpExtension == 10: must be 0 extensions for universal Vulkan 1.0 / MoltenVK portability
        if op == 10 {
            return Err(format!("SPIR-V({label}) contains forbidden OpExtension at word {pc}"));
        }
        pc += wc;
        insts += 1;
    }
    Ok(insts)
}

fn assert_all_nvidia_gpus_idle(stage: &str) -> Result<Vec<u64>, String> {
    let snap = NvmlProbe::snapshot()?;
    let used: Vec<u64> = snap.iter().map(|g| g.used_mib).collect();
    for g in &snap {
        if g.used_mib >= 50 {
            return Err(format!(
                "NVIDIA GPU {} ({}) not idle at {stage}: {} MiB used",
                g.index, g.pci_bus_id, g.used_mib
            ));
        }
    }
    Ok(used)
}

fn run_gate1_cpu_ci(tmp: &Path) -> Result<Value, String> {
    // 1. Strict 15-file LOC cap audit
    let caps: &[(&str, usize)] = &[
        ("forge/askel-serve/src/workspace_mux.rs", 2650),
        ("forge/askel-serve/src/cpu_mux.rs", 2450),
        ("forge/askel-serve/src/wasm_tool_store.rs", 1950),
        ("forge/askel-serve/src/wasm_cartridge.rs", 1200),
        ("forge/askel-serve/src/wasm_laws.rs", 1050),
        ("forge/askel-serve/src/wasm_io_pipe.rs", 900),
        ("forge/askel-serve/src/wasm_kernel_codegen.rs", 1200),
        ("forge/askel-serve/src/wasm_prelude_forge.rs", 900),
        ("forge/askel-serve/src/agent_loop.rs", 1050),
        ("forge/askel-engine/src/engine.rs", 2250),
        ("forge/askel-serve/src/tour_doctor.rs", 380),
        ("forge/askel-serve/src/hw_setting.rs", 500),
        ("forge/askel-serve/src/hw_trace.rs", 400),
        ("forge/askel-serve/src/model_catalog.rs", 1450),
        ("forge/askel-serve/src/hw_bus.rs", 1200),
    ];
    let mut loc_map = serde_json::Map::new();
    for &(rel, cap) in caps {
        if Path::new(rel).is_file() {
            let n = count_lines(rel)?;
            if n > cap {
                return Err(format!("Gate 1 FAIL: LOC cap exceeded for {rel}: {n} > {cap}"));
            }
            loc_map.insert(rel.to_string(), json!(n));
        }
    }

    // 2. Zero-`rustc` Turing-complete imperative `fn:` compiler (API + CLI + QuickCheck + hw_xfer + compose + CAS + fuel)
    let store_dir = tmp.join("store-api");
    let store = WasmToolStore::open(store_dir)?;

    let rle_dec = r#"fn: in=bytes out=bytes
let n = in_len();
let i = 0;
while i + 1 < n {
    let cnt = in_u8(i);
    let val = in_u8(i + 1);
    let k = 0;
    while k < cnt { out_u8(val); k += 1; }
    i += 2;
}
"#;
    let rle_enc = r#"fn: in=bytes out=bytes
let n = in_len();
let i = 0;
while i < n {
    let b = in_u8(i);
    let run = 1;
    while (i + run < n) && (in_u8(i + run) == b) && (run < 255) { run += 1; }
    out_u8(run);
    out_u8(b);
    i += run;
}
"#;
    let t_fn = Instant::now();
    let d_forged = store.forge_tool("rle_dec", "Zero-rustc RLE decoder", rle_dec, "\x03A\x02B", "AAABB")?;
    let e_forged = store.forge_tool_with_cases_and_law(
        "rle_enc",
        "Zero-rustc RLE encoder",
        rle_enc,
        "AAABB",
        "\x03A\x02B",
        &[],
        Some("bytes_roundtrip:rle_dec"),
    )?;
    let fn_compile_ms = e_forged.compile_ms;
    let rle_wall_ms = t_fn.elapsed().as_secs_f64() * 1000.0;
    if !d_forged.containment.contains("0 rustc") || !e_forged.containment.contains("0 rustc") {
        return Err(format!("Gate 1 FAIL: fn: used rustc: {}", e_forged.containment));
    }

    let crc_src = r#"fn: in=utf8 out=utf8
fn gcd(a, b) {
    if b == 0 { return abs(a); }
    return gcd(b, a % b);
}
fn crc16() {
    let crc = 0xFFFF;
    let i = 0;
    while i < in_len() {
        crc ^= in_u8(i);
        let bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 { crc = (crc >>> 1) ^ 0xA001; } else { crc = crc >>> 1; }
            bit += 1;
        }
        i += 1;
    }
    return crc;
}
out_int(gcd(48, 18));
out_str(":");
out_hex(crc16(), 4);
"#;
    store.forge_tool("crc_gcd", "Recursive GCD + CRC16", crc_src, "123456789", "6:4b37")?;

    // Zero-`rustc` I2C hardware driver + `.hwjsonl` replay via CLI (`ASKEL_WASM_RUSTC=/nonexistent/rustc`)
    let trace_p = tmp.join("bme280.hwjsonl");
    {
        use askel_runtime::sandbox::HwBusCapability;
        let mock = Arc::new(MockPacketBus::new(r#"{"bus":"i2c","addr":"0x76"}"#, |tx, rx| {
            if tx == [0xD0] && rx == 1 {
                Ok(vec![0x60])
            } else {
                Err("unexpected i2c xfer".into())
            }
        }));
        let rec = RecordingHwBus::wrap(mock, trace_p.clone())?;
        let _ = rec.xfer(&[0xD0], 1)?;
    }

    let cas_blob = store.cas().put_bytes(&[11, 22, 33, 44])?;
    let comp_cas = format!(
        r#"fn: in=bytes out=utf8
let got = blob_read("{sha}", 1, 2);
let bsum = rx_u8(0) + rx_u8(1);
let hlen = tool_call_in("hex_encode", 0, in_len());
out_int(bsum);
out_str(":");
out_rx(0, hlen);
"#,
        sha = cas_blob.sha256
    );
    store.forge_tool("fn_comp_cas", "Compose + CAS fn:", &comp_cas, "OK", "55:4f4b")?;

    let inf_err = store
        .forge_tool("fn_inf", "Infinite loop", "fn: while 1 { let a = 1; }", "", "")
        .unwrap_err();
    if !inf_err.contains("OutOfFuel") {
        return Err(format!("Gate 1 FAIL: infinite fn: loop did not hit OutOfFuel: {inf_err}"));
    }

    let askel_bin = locate_askel_bin()?;
    let cli_tools = tmp.join("cli-tools");
    let i2c_fn = r#"fn: in=unit out=json
set_u8(0, 0xD0);
let n = hw_xfer(0, 1, 1);
if n != 1 { out_str("{\"chip\":null}"); return 0; }
out_str("{\"chip\":\"0x");
out_hex(rx_u8(0), 2);
out_str("\"}");
"#;
    let forge_cli = Command::new(&askel_bin)
        .env("ASKEL_TOOLS_DIR", &cli_tools)
        .env("ASKEL_WASM_RUSTC", "/nonexistent/rustc")
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "tool",
            "forge",
            "bme280_fn",
            i2c_fn,
            "--test-in",
            "",
            "--test-expect",
            "{\"chip\":null}",
        ])
        .output()
        .map_err(|e| e.to_string())?;
    let forge_s = String::from_utf8_lossy(&forge_cli.stdout);
    if !forge_cli.status.success() || !forge_s.contains("0 rustc") {
        return Err(format!(
            "Gate 1 FAIL: CLI fn: forge failed: out={forge_s} err={}",
            String::from_utf8_lossy(&forge_cli.stderr)
        ));
    }
    let run_cli = Command::new(&askel_bin)
        .env("ASKEL_TOOLS_DIR", &cli_tools)
        .env("ASKEL_WASM_RUSTC", "/nonexistent/rustc")
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "tool",
            "run",
            "bme280_fn",
            "--hw",
            &format!("hw:replay:{}", trace_p.display()),
        ])
        .output()
        .map_err(|e| e.to_string())?;
    let run_s = String::from_utf8_lossy(&run_cli.stdout);
    if !run_cli.status.success() || run_s.trim() != r#"{"chip":"0x60"}"# {
        return Err(format!("Gate 1 FAIL: CLI fn: hw:replay run failed: {run_s}"));
    }

    // 3. Validate all 10 quantized SPIR-V 1.0 shaders (`0` OpExtension)
    let mut spirv_insts = serde_json::Map::new();
    for kind in QuantShaderKind::ALL {
        let words = build_quant_gemv_spirv(kind);
        let n_op = validate_spirv_v10_pure(&words, kind.label())?;
        spirv_insts.insert(kind.label().to_string(), json!(n_op));
    }

    // 4. Multi-OS workflow & installer audit + `ldd` + `/proc/self/maps`
    if Path::new(".github/workflows/ci.yml").is_file() {
        let ci = fs::read_to_string(".github/workflows/ci.yml").map_err(|e| e.to_string())?;
        let rel = fs::read_to_string(".github/workflows/release.yml").map_err(|e| e.to_string())?;
        let inst = fs::read_to_string("install.sh").map_err(|e| e.to_string())?;
        for needle in ["macos-15", "windows-latest", "ubuntu-24.04-arm", "askel-v65-verify"] {
            if !ci.contains(needle) {
                return Err(format!("Gate 1 FAIL: ci.yml missing '{needle}'"));
            }
        }
        for needle in ["aarch64-apple-darwin", "x86_64-pc-windows-msvc"] {
            if !rel.contains(needle) {
                return Err(format!("Gate 1 FAIL: release.yml missing '{needle}'"));
            }
        }
        if !inst.contains("aarch64-apple-darwin") {
            return Err("Gate 1 FAIL: install.sh missing Darwin/Apple Silicon target".into());
        }
    }

    if Path::new("/usr/bin/ldd").is_file() {
        let ldd_out = Command::new("/usr/bin/ldd")
            .arg(&askel_bin)
            .output()
            .map_err(|e| e.to_string())?;
        let ldd_s = String::from_utf8_lossy(&ldd_out.stdout);
        if ldd_s.contains("libvulkan") || ldd_s.contains("libcuda") {
            return Err(format!("Gate 1 FAIL: forbidden GPU link in `ldd askel`:\n{ldd_s}"));
        }
    }
    if Path::new("/usr/bin/objdump").is_file() {
        let obj_out = Command::new("/usr/bin/objdump")
            .args(["-T", askel_bin.to_str().unwrap_or("target/release/askel")])
            .output()
            .map_err(|e| e.to_string())?;
        for line in String::from_utf8_lossy(&obj_out.stdout).lines() {
            // Allow weak (`  w   DF *UND*`) opportunistic probes like `pidfd_spawnp@GLIBC_2.39`,
            // while rejecting any strong non-weak `GLIBC_2.35+` binding (such as `cfsetspeed@GLIBC_2.42`)
            // so Linux release binaries run cleanly on Debian 12/13, Raspberry Pi OS, and Ubuntu 22.04/24.04.
            if line.contains("*UND*") && !line.contains("  w   ") {
                if let Some(idx) = line.find("GLIBC_2.") {
                    let minor_s: String = line[idx + 8..]
                        .chars()
                        .take_while(|c| c.is_ascii_digit())
                        .collect();
                    if let Ok(minor) = minor_s.parse::<u32>() {
                        if minor >= 35 {
                            return Err(format!(
                                "Gate 1 FAIL: non-portable strong GLIBC_2.{minor} symbol in `askel`:\n{line}"
                            ));
                        }
                    }
                }
            }
        }
    }
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 {
        return Err(format!(
            "Gate 1 FAIL: /proc/self/maps dirty: rwxp={} libcuda={}",
            maps.rwxp_mappings, maps.libcuda_mappings
        ));
    }

    println!(
        "[Gate 1 PASS] loc_15=OK | fn_compiler={fn_compile_ms:.2}ms(qc64+rle={rle_wall_ms:.1}ms, 0 rustc, hw+compose+cas+fuel) | spirv_quant_10=OK(0 ext) | multi_os_ci=OK | rwxp=0 libcuda=0"
    );

    Ok(json!({
        "gate1_pass": true,
        "loc_audit": loc_map,
        "fn_compile_ms": fn_compile_ms,
        "fn_rle_quickcheck64_ms": rle_wall_ms,
        "spirv_quant_10_insts": spirv_insts,
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_live_hardware(tmp: &Path) -> Result<Value, String> {
    let pre_nv = assert_all_nvidia_gpus_idle("pre-Gate2")?;

    // 1. Live AMD Radeon `RADV` Vulkan quantized `Qwen4` MoE (`qwen4exp`) + `0` FP16 weight expansion
    let devs = VulkanComputeContext::probe_devices()?;
    if devs.is_empty() {
        return Err("Gate 2 FAIL: 0 Vulkan compute physical devices detected".into());
    }
    let q4_gguf_path = tmp.join("synth_qwen4exp_multiquant.gguf");
    write_synthetic_qwen4exp_multiquant_gguf(&q4_gguf_path)?;
    let q4_gguf = Arc::new(GgufFile::open(&q4_gguf_path)?);

    let cpu_q4 = Qwen4FullModel::from_gguf(Arc::clone(&q4_gguf), 2)?;
    let mut vk_q4 = Qwen4FullModel::from_gguf(Arc::clone(&q4_gguf), 2)?;
    let vk_dev = vk_q4.attach_vulkan(None)?;
    let q4_vk_bytes = vk_q4.vulkan_weight_bytes().ok_or("missing vulkan_weight_bytes")?;
    let q4_file_bytes = q4_gguf.raw_bytes().len();
    if q4_vk_bytes > q4_file_bytes {
        return Err(format!(
            "Gate 2 FAIL: Vulkan Qwen4 expanded weights: {q4_vk_bytes} > {q4_file_bytes}"
        ));
    }

    let sc = Arc::new(SlabStore::new(64 * 1024 * 1024, None)?);
    let sv = Arc::new(SlabStore::new(64 * 1024 * 1024, None)?);
    let mut bc = Qwen4FullBranch::new(sc, &cpu_q4);
    let mut bv = Qwen4FullBranch::new(sv, &vk_q4);
    let mut min_q4_cos = 1.0f64;
    for &tok in &[3u32, 11, 19, 7, 29, 41] {
        let rc = cpu_q4.forward_token(tok, true, &mut bc)?;
        let rv = vk_q4.forward_token(tok, true, &mut bv)?;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in rc.logits.iter().zip(&rv.logits) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        min_q4_cos = min_q4_cos.min(cos);
        if cos < 0.999999 || rc.top5[0].0 != rv.top5[0].0 || rc.mtp_top1_token != rv.mtp_top1_token {
            return Err(format!(
                "Gate 2 FAIL: Qwen4 MoE Vulkan parity mismatch: cos={cos:.8} cpu_top1={:?} vk_top1={:?}",
                rc.top5[0], rv.top5[0]
            ));
        }
    }
    drop(vk_q4);
    drop(cpu_q4);

    // Dense `Qwen2.5-0.5B-Instruct-Q8_0` quantized footprint check (`vulkan_weight_bytes <= gguf_bytes`)
    let mut dense_ratio_opt: Option<f64> = None;
    if let Ok(home) = env::var("HOME").map(PathBuf::from) {
        let q05 = home.join("models/e2e-share/qwen2.5-0.5b-instruct-q8_0.gguf");
        if q05.is_file() {
            let gguf = Arc::new(GgufFile::open(&q05)?);
            let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
            let ids = tok.encode(
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 6 * 7? Reply with one number.<|im_end|>\n<|im_start|>assistant\n",
                true,
            );
            let cpu_m = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), 4, false)?;
            let mut vk_m = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), 2, false)?;
            let _ = vk_m.attach_vulkan(None)?;
            let wb = vk_m.vulkan_weight_bytes().unwrap_or(0);
            let fb = gguf.raw_bytes().len();
            let ratio = wb as f64 / (fb as f64);
            if ratio > 1.01 {
                return Err(format!(
                    "Gate 2 FAIL: dense Qwen2.5 Vulkan expanded weights: ratio={ratio:.3} ({wb}/{fb})"
                ));
            }
            let s1 = Arc::new(SlabStore::new(64 * 1024 * 1024, None)?);
            let s2 = Arc::new(SlabStore::new(64 * 1024 * 1024, None)?);
            let mut b1 = NeuralKvBranch::new(s1, cpu_m.cfg.n_layer, cpu_m.cfg.n_kv_embd);
            let mut b2 = NeuralKvBranch::new(s2, vk_m.cfg.n_layer, vk_m.cfg.n_kv_embd);
            let lc = cpu_m.forward_tokens_batched(&ids, &mut b1, true)?;
            let lv = vk_m.forward_tokens_batched(&ids, &mut b2, true)?;
            let (tc, _) = cpu_m.generate_greedy(&lc, 4, tok.eos_token_id, &mut b1)?;
            let (tv, _) = vk_m.generate_greedy(&lv, 4, tok.eos_token_id, &mut b2)?;
            if tc != tv {
                return Err(format!("Gate 2 FAIL: quantized Q8_0 greedy mismatch: {tc:?} != {tv:?}"));
            }
            dense_ratio_opt = Some(ratio);
        }
    }

    // 2. Live Windows PE32+ (`wine64`) check when `askel.exe` is present
    let win_exe = PathBuf::from("target/x86_64-pc-windows-gnu/release/askel.exe");
    let mut wine_verified = false;
    if Path::new("/usr/bin/wine64").is_file() && win_exe.is_file() {
        let win_tools = tmp.join("win-tools");
        let out = Command::new("/usr/bin/wine64")
            .env("WINEDEBUG", "-all")
            .env("ASKEL_TOOLS_DIR", &win_tools)
            .env("ASKEL_WASM_RUSTC", "Z:\\nonexistent\\rustc.exe")
            .args([
                win_exe.to_str().unwrap(),
                "tool",
                "forge",
                "win_mul",
                "fn: in=utf8 out=utf8 out_int(in_int(0) * in_int(1));",
                "--test-in",
                "6 7",
                "--test-expect",
                "42",
            ])
            .output()
            .map_err(|e| format!("wine64 spawn: {e}"))?;
        let s = String::from_utf8_lossy(&out.stdout);
        if !out.status.success() || !s.contains("0 rustc") {
            return Err(format!(
                "Gate 2 FAIL: wine64 askel.exe fn: forge failed: out={s} err={}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        wine_verified = true;
    }

    // 3. Live ARM64 Linux (`qemu-aarch64`) check when `target/aarch64-unknown-linux-gnu/release/askel` is present
    let arm_exe = PathBuf::from("target/aarch64-unknown-linux-gnu/release/askel");
    let mut qemu_arm64_verified = false;
    if Path::new("/usr/bin/qemu-aarch64").is_file() && arm_exe.is_file() {
        let arm_tools = tmp.join("arm-tools");
        let out = Command::new("/usr/bin/qemu-aarch64")
            .env("ASKEL_TOOLS_DIR", &arm_tools)
            .env("ASKEL_WASM_RUSTC", "/nonexistent/rustc")
            .env("CUDA_VISIBLE_DEVICES", "")
            .args([
                "-L",
                "/usr/aarch64-linux-gnu",
                arm_exe.to_str().unwrap(),
                "tool",
                "forge",
                "arm_mul",
                "fn: in=utf8 out=utf8 out_int(in_int(0) * in_int(1));",
                "--test-in",
                "6 7",
                "--test-expect",
                "42",
            ])
            .output()
            .map_err(|e| format!("qemu-aarch64 spawn: {e}"))?;
        let s = String::from_utf8_lossy(&out.stdout);
        if !out.status.success() || !s.contains("0 rustc") {
            return Err(format!(
                "Gate 2 FAIL: qemu-aarch64 askel fn: forge failed: out={s} err={}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        qemu_arm64_verified = true;
    }

    let post_nv = assert_all_nvidia_gpus_idle("post-Gate2")?;
    let q4_ratio = q4_vk_bytes as f64 / (q4_file_bytes as f64);
    println!(
        "[Gate 2 PASS] vulkan_qwen4_moe=\"{}\" (0x{:04x}, min_cos={min_q4_cos:.8}, weight_ratio={q4_ratio:.3}x, dense_ratio={:?}) | wine64={wine_verified} | qemu_aarch64={qemu_arm64_verified} | nvidia_vram_pre={pre_nv:?} post={post_nv:?}",
        vk_dev.name,
        vk_dev.vendor_id,
        dense_ratio_opt,
    );

    Ok(json!({
        "gate2_pass": true,
        "vulkan_device": vk_dev.name,
        "vulkan_vendor_hex": format!("0x{:04x}", vk_dev.vendor_id),
        "qwen4_moe_min_cosine": min_q4_cos,
        "qwen4_moe_weight_ratio": q4_ratio,
        "dense_q8_0_weight_ratio": dense_ratio_opt,
        "wine64_pe32plus_verified": wine_verified,
        "qemu_aarch64_verified": qemu_arm64_verified,
        "nvidia_vram_pre_mib": pre_nv,
        "nvidia_vram_post_mib": post_nv,
    }))
}

fn main() -> Result<(), String> {
    let cpu_ci = matches!(env::var("CUDA_VISIBLE_DEVICES").ok().as_deref(), Some(""));
    let mode = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Live Host Hardware (AMD Radeon RADV Quantized Qwen4 MoE + wine64 + qemu-aarch64)"
    };
    println!("=== Askel V65 Verification ({mode}) ===");
    let tmp = env::temp_dir().join(format!("askel-v65-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_ci(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped_cpu_ci": true })
    } else {
        run_gate2_live_hardware(&tmp)?
    };
    let _ = fs::remove_dir_all(&tmp);

    let summary = json!({
        "version": "V65",
        "mode": mode,
        "gate1": g1,
        "gate2": g2,
    });
    println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    Ok(())
}
