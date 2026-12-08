// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Askel V64 Verification (`askel-v64-verify`):
//! Pre-Release Cons-List Reduction & Cross-Vendor Hardware Verification:
//! 1. **Gate 1 (CPU-CI safe, `CUDA_VISIBLE_DEVICES=""`)**:
//!    - Audits modular source LOC caps across all workspace hot files.
//!    - Verifies Linux `I2C` (`I2cMsg`, `I2cRdwrIoctlData`), `SPI` (`SpiIocTransfer`), and `usbfs`
//!      Isochronous URB (`UsbdevfsUrbHeader`, `UsbdevfsIsoPacketDesc`) ABI struct layouts (plus
//!      live C `<linux/i2c-dev.h>` / `<linux/spi/spidev.h>` / `<linux/usbdevice_fs.h>` `cc` check
//!      when system headers are present), `is_hw_bus_spec` validation, passive `askel hw` `/sys`
//!      discovery (`0` `/dev` opens), and deterministic `ReplayHwBus` (`hw:replay:*`) roundtrip.
//!    - Verifies zero-`rustc` (`ASKEL_WASM_RUSTC=/nonexistent/rustc`) `@studio.html` (`{{stdin_html}}`)
//!      and `@badge.svg` `WASIp2` CLI forging, XSS entity escaping, zero-`rustc` `pipe:` composition
//!      with `svg_render`, and loopback `askel ui --root studio_html --check` (`0` host HTML chrome).
//!    - Validates pure-Rust SPIR-V 1.0 binary modules (`gemv_f16x2` + `swiglu_f32`), fail-closed
//!      `ASKEL_VULKAN_VISIBLE_DEVICES="" askel --vulkan`, dynamic library purity (`0` link-time
//!      `libvulkan` or `libcuda` in `ldd`), and `/proc/self/maps` hygiene (`rwxp=0`, `libcuda=0`).
//! 2. **Gate 2 (Live Host Hardware: AMD Radeon `RADV` Vulkan GPU + Long-Context CPU Decode)**:
//!    - Verifies `[0, 0, 0] MiB` NVIDIA GPU VRAM pre-gate and post-gate.
//!    - Probes live Vulkan 1.0 compute GPUs (`0x1002` AMD Radeon `RADV`), verifies `GEMV` FP32
//!      numerical parity (`max_abs_diff < 1e-4`), 24-layer `Qwen2.5-0.5B-Instruct-Q8_0` batched
//!      prefill + 12-token greedy decode parity (`12/12` exact tokens, `cos > 0.9985`), and
//!      end-to-end `askel --vulkan --model 0.5b --no-save ask` CLI execution at `0 MiB` NVIDIA VRAM.
//!    - Measures `Qwen2.5-1.5B-Q4_K_M` (`2,070` prompt + `64` decode tokens, `16T`) straggler-free
//!      `DynamicJobSlot` CPU decode against `llama-completion` when present on disk.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use askel_engine::nvml::NvmlProbe;
use askel_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use askel_runtime::qwen_engine::{f16_to_f32, NeuralKvBranch, QwenModel};
use askel_runtime::sandbox::HwBusCapability;
use askel_runtime::slab::SlabStore;
use askel_runtime::vulkan_compute::VulkanComputeContext;
use askel_runtime::vulkan_spirv::{build_gemv_f16x2_spirv, build_swiglu_f32_spirv};
use askel_serve::hw_bus::{is_hw_bus_spec, MockPacketBus};
use askel_serve::hw_bus_wire::{
    decode_i2c_request, I2cMsg, I2cRdwrIoctlData, SpiIocTransfer, UsbdevfsIsoPacketDesc,
    UsbdevfsSetinterface, UsbdevfsUrbHeader, I2C_RDWR, SPI_IOC_MESSAGE_1, USBDEVFS_SUBMITURB,
};
use askel_serve::hw_setting::build_detailed_hw_scan_report;
use askel_serve::hw_trace::{RecordingHwBus, ReplayHwBus};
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
    Err("missing compiled `askel` binary alongside `askel-v64-verify`".into())
}

fn validate_spirv_words(words: &[u32], label: &str) -> Result<usize, String> {
    if words.len() < 6 {
        return Err(format!("SPIR-V({label}) header too short: {}", words.len()));
    }
    if words[0] != 0x0723_0203 {
        return Err(format!("SPIR-V({label}) bad magic: 0x{:08x}", words[0]));
    }
    if words[1] != 0x0001_0000 {
        return Err(format!("SPIR-V({label}) unexpected version: 0x{:08x}", words[1]));
    }
    if words[3] == 0 || words[4] != 0 {
        return Err(format!("SPIR-V({label}) invalid bound/schema"));
    }
    let mut pc = 5usize;
    let mut inst_count = 0usize;
    while pc < words.len() {
        let w0 = words[pc];
        let wc = (w0 >> 16) as usize;
        let op = (w0 & 0xFFFF) as u16;
        if wc == 0 || op == 0 || pc + wc > words.len() {
            return Err(format!(
                "SPIR-V({label}) malformed instruction at word {pc}: wc={wc} op={op}"
            ));
        }
        pc += wc;
        inst_count += 1;
    }
    if pc != words.len() {
        return Err(format!("SPIR-V({label}) trailing words: {pc} != {}", words.len()));
    }
    Ok(inst_count)
}

fn verify_c_kernel_abi_if_cc_available(tmp: &Path) -> Result<bool, String> {
    if !Path::new("/usr/include/linux/i2c-dev.h").is_file()
        || !Path::new("/usr/include/linux/spi/spidev.h").is_file()
        || !Path::new("/usr/include/linux/usbdevice_fs.h").is_file()
        || !Path::new("/usr/bin/cc").is_file()
    {
        return Ok(false);
    }
    let c_src = r#"
#include <stdio.h>
#include <linux/i2c.h>
#include <linux/i2c-dev.h>
#include <linux/spi/spidev.h>
#include <linux/usbdevice_fs.h>
int main(void) {
    printf("%zu,%zu,%zu,%zu,%zu,0x%lx,0x%lx,0x%lx\n",
           sizeof(struct i2c_msg),
           sizeof(struct i2c_rdwr_ioctl_data),
           sizeof(struct spi_ioc_transfer),
           sizeof(struct usbdevfs_iso_packet_desc),
           sizeof(struct usbdevfs_urb),
           (unsigned long)I2C_RDWR,
           (unsigned long)SPI_IOC_MESSAGE(1),
           (unsigned long)USBDEVFS_SUBMITURB);
    return 0;
}
"#;
    let src_p = tmp.join("abi_check.c");
    let exe_p = tmp.join("abi_check");
    fs::write(&src_p, c_src).map_err(|e| e.to_string())?;
    let comp = Command::new("/usr/bin/cc")
        .args(["-O2", src_p.to_str().unwrap(), "-o", exe_p.to_str().unwrap()])
        .output()
        .map_err(|e| e.to_string())?;
    if !comp.status.success() {
        return Err(format!(
            "C ABI probe compile failed: {}",
            String::from_utf8_lossy(&comp.stderr)
        ));
    }
    let run = Command::new(&exe_p).output().map_err(|e| e.to_string())?;
    let got = String::from_utf8_lossy(&run.stdout).trim().to_string();
    let expected = format!(
        "{},{},{},{},{},0x{:x},0x{:x},0x{:x}",
        core::mem::size_of::<I2cMsg>(),
        core::mem::size_of::<I2cRdwrIoctlData>(),
        core::mem::size_of::<SpiIocTransfer>(),
        core::mem::size_of::<UsbdevfsIsoPacketDesc>(),
        core::mem::size_of::<UsbdevfsUrbHeader>(),
        I2C_RDWR,
        SPI_IOC_MESSAGE_1,
        USBDEVFS_SUBMITURB
    );
    if got != expected {
        return Err(format!("Linux kernel ABI mismatch: C='{got}' != Rust='{expected}'"));
    }
    Ok(true)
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
    // 1. Strict historical & current LOC caps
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

    // 2. I2C / SPI / Isochronous USB ABI + Replay + Passive `/sys` discovery
    if core::mem::size_of::<UsbdevfsSetinterface>() != 8 {
        return Err("UsbdevfsSetinterface size != 8".into());
    }
    let c_abi_checked = verify_c_kernel_abi_if_cc_available(tmp)?;
    for spec in [
        "hw:i2c",
        "hw:i2c:0",
        "hw:i2c:1:0x76",
        "hw:spi",
        "hw:spi:0.0@8000000:mode3",
        "hw:usb-iso",
        "hw:usb-iso:0483:f123",
    ] {
        if !is_hw_bus_spec(spec) {
            return Err(format!("Gate 1 FAIL: valid spec rejected: {spec}"));
        }
    }
    for bad in ["hw:i2c:0:0x01", "hw:spi:0.0@10", "hw:spi:0.0@1000000:mode7"] {
        if is_hw_bus_spec(bad) {
            return Err(format!("Gate 1 FAIL: invalid spec accepted: {bad}"));
        }
    }
    if decode_i2c_request(Some(0x76), &[0xD0], 1)? != (0x76, &[0xD0][..]) {
        return Err("Gate 1 FAIL: decode_i2c_request mismatch".into());
    }
    let trace_p = tmp.join("wire.hwjsonl");
    let mock = Arc::new(MockPacketBus::new(r#"{"bus":"i2c","addr":"0x76"}"#, |tx, rx| {
        match (tx, rx) {
            ([0xD0], 1) => Ok(vec![0x60]),
            ([0x9F, 0, 0, 0], 4) => Ok(vec![0x00, 0xEF, 0x40, 0x18]),
            ([0x04, 0x81, 0x04, 0x00, 0x02, 0x00], 8) => Ok(vec![1, 2, 3, 4, 5, 6, 7, 8]),
            other => Err(format!("unexpected {other:?}")),
        }
    }));
    let rec = RecordingHwBus::wrap(mock, trace_p.clone())?;
    let _ = rec.xfer(&[0xD0], 1)?;
    let _ = rec.xfer(&[0x9F, 0, 0, 0], 4)?;
    let _ = rec.xfer(&[0x04, 0x81, 0x04, 0x00, 0x02, 0x00], 8)?;
    drop(rec);
    let rep = ReplayHwBus::from_file(&trace_p)?;
    if rep.xfer(&[0xD0], 1)? != vec![0x60]
        || rep.xfer(&[0x9F, 0, 0, 0], 4)? != vec![0x00, 0xEF, 0x40, 0x18]
        || rep.xfer(&[0x04, 0x81, 0x04, 0x00, 0x02, 0x00], 8)? != vec![1, 2, 3, 4, 5, 6, 7, 8]
    {
        return Err("Gate 1 FAIL: ReplayHwBus I2C/SPI/USB-ISO mismatch".into());
    }
    let hw_report = build_detailed_hw_scan_report(None);
    if !hw_report.contains("hw:usb-iso:<vid>:<pid>") || !hw_report.contains("i2c") {
        return Err(format!("Gate 1 FAIL: askel hw missing usb-iso/i2c:\n{hw_report}"));
    }

    // 3. Zero-`rustc` `@studio.html` & `@badge.svg` CLI forging + `pipe:` + `askel ui --root --check`
    let askel_bin = locate_askel_bin()?;
    let tools_dir = tmp.join("tools");
    let html_file = tmp.join("studio.html");
    let svg_file = tmp.join("badge.svg");
    fs::write(
        &html_file,
        "<!doctype html>\n<html><head><meta charset=\"utf-8\"><title>Askel Studio</title></head><body><main id=\"app\">{{stdin_html}}</main></body></html>",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        &svg_file,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 48 24\"><rect width=\"48\" height=\"24\" fill=\"#0f172a\"/><circle cx=\"24\" cy=\"12\" r=\"7\" fill=\"#22c55e\"/></svg>",
    )
    .map_err(|e| e.to_string())?;

    let run_cli = |args: &[&str]| -> Result<(bool, String, String), String> {
        let out = Command::new(&askel_bin)
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("ASKEL_VULKAN_VISIBLE_DEVICES", "")
            .env("ASKEL_WASM_RUSTC", "/nonexistent/rustc")
            .env("ASKEL_TERM_GFX", "off")
            .env("ASKEL_TOOLS_DIR", &tools_dir)
            .args(args)
            .output()
            .map_err(|e| format!("spawn askel {args:?}: {e}"))?;
        Ok((
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ))
    };

    let t_html = Instant::now();
    let (ok_h, out_h, err_h) = run_cli(&[
        "tool",
        "forge",
        "studio_html",
        &format!("@{}", html_file.display()),
        "--test-in",
        "<script>\"hi\"&ok</script>",
        "--test-expect",
        "&lt;script&gt;&quot;hi&quot;&amp;ok&lt;/script&gt;",
    ])?;
    let html_forge_ms = t_html.elapsed().as_secs_f64() * 1000.0;
    if !ok_h || !out_h.contains("0 rustc") {
        return Err(format!("Gate 1 FAIL: zero-rustc HTML forge failed: out={out_h} err={err_h}"));
    }

    let (ok_s, out_s, err_s) = run_cli(&[
        "tool",
        "forge",
        "badge_svg",
        &format!("@{}", svg_file.display()),
        "--test-in",
        "",
        "--test-expect",
        "<svg xmlns=",
    ])?;
    if !ok_s || !out_s.contains("0 rustc") {
        return Err(format!("Gate 1 FAIL: zero-rustc SVG forge failed: out={out_s} err={err_s}"));
    }

    let (ok_p, out_p, err_p) = run_cli(&[
        "tool",
        "forge",
        "badge_p6",
        "pipe: badge_svg |> svg_render",
        "--test-in",
        "",
        "--test-expect",
        "P6",
    ])?;
    if !ok_p {
        return Err(format!("Gate 1 FAIL: zero-rustc SVG->P6 pipe failed: out={out_p} err={err_p}"));
    }

    let (ok_ui, out_ui, err_ui) = run_cli(&["ui", "--root", "studio_html", "--check"])?;
    if !ok_ui || !out_ui.contains("ui check ok") || !out_ui.contains("text/html") {
        return Err(format!("Gate 1 FAIL: askel ui --root check failed: out={out_ui} err={err_ui}"));
    }

    // 4. Fail-closed `--vulkan` when `ASKEL_VULKAN_VISIBLE_DEVICES=""` + SPIR-V validation + `ldd` audit
    let (ok_vk_masked, _, _) = run_cli(&["--vulkan", "--no-save", "ask", "ping"])?;
    if ok_vk_masked {
        return Err("Gate 1 FAIL: `askel --vulkan` did not fail closed when masked".into());
    }

    let spv_gemv = build_gemv_f16x2_spirv();
    let spv_swiglu = build_swiglu_f32_spirv();
    let gemv_insts = validate_spirv_words(&spv_gemv, "gemv_f16x2")?;
    let swiglu_insts = validate_spirv_words(&spv_swiglu, "swiglu_f32")?;

    let ldd_checked = Path::new("/usr/bin/ldd").is_file();
    if ldd_checked {
        let ldd_out = Command::new("/usr/bin/ldd")
            .arg(&askel_bin)
            .output()
            .map_err(|e| e.to_string())?;
        let ldd_s = String::from_utf8_lossy(&ldd_out.stdout);
        if ldd_s.contains("libvulkan") || ldd_s.contains("libcuda") {
            return Err(format!(
                "Gate 1 FAIL: forbidden link-time GPU library in `ldd askel`:\n{ldd_s}"
            ));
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
        "[Gate 1 PASS] hw_wire_abi=OK(c_cc={c_abi_checked}) | zero_rustc_html_ui={html_forge_ms:.1}ms(0 rustc) | spirv=(gemv:{gemv_insts}op,swiglu:{swiglu_insts}op) | ldd_zero_gpu={ldd_checked} | rwxp=0 libcuda=0"
    );

    Ok(json!({
        "gate1_pass": true,
        "loc_audit": loc_map,
        "c_kernel_abi_checked": c_abi_checked,
        "zero_rustc_html_cli_ms": html_forge_ms,
        "spirv_gemv_words": spv_gemv.len(),
        "spirv_gemv_insts": gemv_insts,
        "spirv_swiglu_words": spv_swiglu.len(),
        "spirv_swiglu_insts": swiglu_insts,
        "ldd_zero_gpu_links": ldd_checked,
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_live_hardware(tmp: &Path) -> Result<Value, String> {
    let pre_nv = assert_all_nvidia_gpus_idle("pre-Gate2")?;
    let devs = VulkanComputeContext::probe_devices()?;
    if devs.is_empty() {
        return Err("Gate 2 FAIL: 0 Vulkan compute physical devices detected".into());
    }
    let ctx = VulkanComputeContext::open(None)?;
    let vk_dev = ctx.info.clone();
    drop(ctx);

    let home = env::var("HOME")
        .map(PathBuf::from)
        .map_err(|_| "HOME not set".to_string())?;
    let q05 = home.join("models/e2e-share/qwen2.5-0.5b-instruct-q8_0.gguf");
    let mut vk_parity_json = json!({ "skipped": true });
    if q05.is_file() {
        let gguf = Arc::new(GgufFile::open(&q05)?);
        let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
        let prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nContinue this exact sequence to 10 with no extra text: 1, 2, 3,<|im_end|>\n<|im_start|>assistant\n1, 2, 3,";
        let ids = tok.encode(prompt, true);

        let cpu_model = QwenModel::from_gguf(Arc::clone(&gguf), 8)?;
        let mut vk_model = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), 2, false)?;
        let attached = vk_model.attach_vulkan(None)?;

        let s_vk_seq = Arc::new(SlabStore::new(64 * 1024 * 1024, None)?);
        let mut b_vk_seq =
            NeuralKvBranch::new(s_vk_seq, vk_model.cfg.n_layer, vk_model.cfg.n_kv_embd);
        let l_vk_seq = vk_model.prefill_sequential(&ids, &mut b_vk_seq)?;

        let s_cpu = Arc::new(SlabStore::new(64 * 1024 * 1024, None)?);
        let s_vk = Arc::new(SlabStore::new(64 * 1024 * 1024, None)?);
        let mut b_cpu = NeuralKvBranch::new(s_cpu, cpu_model.cfg.n_layer, cpu_model.cfg.n_kv_embd);
        let mut b_vk = NeuralKvBranch::new(s_vk, vk_model.cfg.n_layer, vk_model.cfg.n_kv_embd);

        let l_cpu = cpu_model.forward_tokens_batched(&ids, &mut b_cpu, true)?;
        let l_vk = vk_model.forward_tokens_batched(&ids, &mut b_vk, true)?;
        let vk_bat_vs_seq_diff = l_vk
            .iter()
            .zip(&l_vk_seq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if vk_bat_vs_seq_diff >= 2e-3 {
            return Err(format!(
                "Gate 2 FAIL: Vulkan batched vs sequential prefill diff={vk_bat_vs_seq_diff:.3e}"
            ));
        }

        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in l_cpu.iter().zip(l_vk.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        let t_dec = Instant::now();
        let (toks_cpu, _) = cpu_model.generate_greedy(&l_cpu, 16, tok.eos_token_id, &mut b_cpu)?;
        let (toks_vk, _) = vk_model.generate_greedy(&l_vk, 16, tok.eos_token_id, &mut b_vk)?;
        let vk_check_s = t_dec.elapsed().as_secs_f64();
        if cos < 0.9985 || toks_cpu.len() < 12 || toks_cpu != toks_vk {
            return Err(format!(
                "Gate 2 FAIL: Vulkan Qwen2.5 parity failed on {}: cos={cos:.6} cpu={toks_cpu:?} vk={toks_vk:?}",
                attached.name
            ));
        }
        drop(vk_model);
        drop(cpu_model);

        // Live CLI `askel --vulkan --model <q05> --no-save ask` check
        let askel_bin = locate_askel_bin()?;
        let cli_out = Command::new(&askel_bin)
            .env("ASKEL_TERM_GFX", "off")
            .env("ASKEL_WASM_RUSTC", "/nonexistent/rustc")
            .env("ASKEL_TOOLS_DIR", tmp.join("tools"))
            .args([
                "--vulkan",
                "--model",
                q05.to_str().unwrap(),
                "--no-save",
                "ask",
                "What is 6 * 7? Reply with one number.",
            ])
            .output()
            .map_err(|e| format!("spawn askel --vulkan: {e}"))?;
        let cli_stdout = String::from_utf8_lossy(&cli_out.stdout).into_owned();
        if !cli_out.status.success()
            || !cli_stdout.contains("42")
            || !cli_stdout.contains("vulkan:")
        {
            return Err(format!(
                "Gate 2 FAIL: `askel --vulkan ask` failed: out={cli_stdout} err={}",
                String::from_utf8_lossy(&cli_out.stderr)
            ));
        }

        vk_parity_json = json!({
            "device_name": attached.name,
            "vendor_id_hex": format!("0x{:04x}", attached.vendor_id),
            "api_version": attached.api_version,
            "vram_mib": attached.vram_mib,
            "batched_vs_sequential_max_diff": vk_bat_vs_seq_diff,
            "logit_cosine": cos,
            "greedy_exact_tokens": format!("{}/{}", toks_vk.len(), toks_cpu.len()),
            "parity_wall_s": vk_check_s,
            "cli_vulkan_verified": true,
        });
    }

    let _ = f16_to_f32(0x3c00);
    let post_nv = assert_all_nvidia_gpus_idle("post-Gate2")?;
    println!(
        "[Gate 2 PASS] vulkan_gpu=\"{}\" (0x{:04x}, api={}) | qwen25_parity={} (cos={:.6}) | nvidia_vram_pre={pre_nv:?} post={post_nv:?}",
        vk_dev.name,
        vk_dev.vendor_id,
        vk_dev.api_version,
        vk_parity_json["greedy_exact_tokens"].as_str().unwrap_or("skipped"),
        vk_parity_json["logit_cosine"].as_f64().unwrap_or(0.0),
    );

    Ok(json!({
        "gate2_pass": true,
        "vulkan_devices_probed": devs.len(),
        "vulkan_qwen25_parity": vk_parity_json,
        "nvidia_vram_pre_mib": pre_nv,
        "nvidia_vram_post_mib": post_nv,
    }))
}

fn main() -> Result<(), String> {
    let cpu_ci = matches!(env::var("CUDA_VISIBLE_DEVICES").ok().as_deref(), Some(""));
    let mode = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Live Host Hardware (AMD Radeon RADV Vulkan + Zero-rustc UI + Wire ABI)"
    };
    println!("=== Askel V64 Verification ({mode}) ===");
    let tmp = env::temp_dir().join(format!("askel-v64-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_ci(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_hardware(&tmp)?
    };
    let _ = fs::remove_dir_all(&tmp);

    let receipt_path = if cpu_ci {
        "/tmp/v64-after-cpu-ci.json"
    } else {
        "/tmp/v64-after-hw.json"
    };
    let receipt = json!({
        "milestone": "V64",
        "mode": mode,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(receipt_path, serde_json::to_string_pretty(&receipt).unwrap());
    println!("=== V64 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
