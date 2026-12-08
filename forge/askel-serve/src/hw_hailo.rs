// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Capability-Gated Hailo Edge NPU Bus (`hw:hailo[:<model.hef>]`) & `askel hailo` CLI (`Hailo-10H` / `Hailo-8`).
//!
//! Design properties:
//! - Zero compile-time GPU/NPU shared library links: loads `libhailort.so.5` (pure-C telemetry/identify)
//!   and `libaskel_hailo_bridge.so` (`InferModel` tensor DMA + `hailort::genai::LLM` on-HAT 8 GB LPDDR4X)
//!   strictly at runtime via `dlopen()`, so `ldd askel` stays free of `libhailort.so` and `libstdc++.so`.
//! - Zero ambient authority: `WASIp2` tools cannot access `/dev/hailo*` unless explicitly granted
//!   `--hw hw:hailo[:<model.hef>]` (and never inside `UntrustedExternal` workspaces).
//! - Releases `/dev/hailo0` promptly after each `WASIp2` `hw_xfer` transaction so an always-on Touch
//!   Display UI (`pi5_deck`) and interactive SSH `askel hailo ask` / `bench` share the NPU cleanly.
//!
//! `hw_xfer` binary wire protocol (`askel:hw/bus@0.1.0`):
//! - **Op `0x01` (`TELEMETRY`)**: `tx = [0x01]` -> `32`-byte little-endian response:
//!   `[0]=status(0)`, `[1]=arch_id`, `[2]=fw_major`, `[3]=fw_minor`,
//!   `[4..8]=fw_rev:u32`, `[8..12]=ts0_c_x100:i32`, `[12..16]=ts1_c_x100:i32`,
//!   `[16..20]=in_bytes:u32`, `[20..24]=out_bytes:u32`, `[24]=hef_present:u8`, `[25..32]=0`.
//! - **Op `0x02` (`INFER`)**: `tx = [0x02, ...input_tensor_bytes]` -> `16 + N`-byte response:
//!   `[0..4]=hw_us:u32`, `[4..8]=ts0_c_x100:i32`, `[8..12]=top1_idx:u32`, `[12..16]=top1_score:u32`,
//!   `[16..]=raw_output_tensor_bytes` (truncated to `max_rx`).
//! - **Op `0x03` (`GENAI_ASK`)**: `tx = [0x03, max_tok_lo, max_tok_hi, temp_x100, ...utf8_prompt]` ->
//!   UTF-8 generated completion string from `hailort::genai::LLM`.

#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports, unused_variables))]

use std::env;
use std::ffi::{c_char, c_void, CStr, CString};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use askel_runtime::sandbox::HwBusCapability;
use serde_json::json;

const DEFAULT_VISION_HEF: &str = "resnet_v1_50_h10.hef";
const DEFAULT_LLM_HEF: &str = "qwen2.5-1.5b-instruct-h10h.hef";
const SHARED_HUD_SHM_PATH: &str = "/tmp/askel-hailo-hud.bin";
const RAW_IMAGENET_LABELS: &str = include_str!("imagenet_labels.txt");

/// Lookup human-readable English ImageNet-1000 category label (`0..999`).
pub fn imagenet_label(class_id: usize) -> &'static str {
    static LABELS: OnceLock<Vec<&'static str>> = OnceLock::new();
    let table = LABELS.get_or_init(|| RAW_IMAGENET_LABELS.lines().map(str::trim).collect());
    table.get(class_id).copied().unwrap_or("unknown")
}

/// Format an uppercase ASCII display label (max 31 chars, zero-padded to 32 bytes) for HUD headers.
pub fn encode_hud_label32(label: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    let mut n = 0usize;
    for ch in label.chars() {
        if n >= 31 {
            break;
        }
        let b = if ch.is_ascii_alphanumeric() {
            ch.to_ascii_uppercase() as u8
        } else if matches!(ch, ' ' | '-' | '_' | '/' | '.') {
            b' '
        } else {
            continue;
        };
        if b == b' ' && (n == 0 || out[n - 1] == b' ') {
            continue;
        }
        out[n] = b;
        n += 1;
    }
    while n > 0 && out[n - 1] == b' ' {
        out[n - 1] = 0;
        n -= 1;
    }
    out
}

/// Validate a safe `.hef` model stem or filename in `hw:hailo:<model>` (no slashes or `..`).
pub fn is_valid_hailo_model_token(raw: &str) -> bool {
    !raw.is_empty()
        && raw.len() <= 96
        && !raw.contains("..")
        && !raw.starts_with('.')
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// Default user cache directory for `.hef` bundles (`$ASKEL_HAILO_DIR` or `~/.cache/askel/hailo`).
pub fn default_hailo_models_dir() -> PathBuf {
    if let Ok(d) = crate::askel_env("HAILO_DIR") {
        let t = d.trim();
        if !t.is_empty() {
            return PathBuf::from(t);
        }
    }
    if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("askel").join("hailo");
        }
    }
    if let Ok(home) = env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".cache").join("askel").join("hailo");
        }
    }
    PathBuf::from("/tmp/askel-hailo")
}

/// Resolve a model token or filename into an existing `.hef` path inside the Hailo models dir
/// (or `/usr/share/hailo-models`).
pub fn resolve_hailo_hef_path(token_opt: Option<&str>, prefer_llm: bool) -> Option<PathBuf> {
    let base = default_hailo_models_dir();
    let sys_dir = PathBuf::from("/usr/share/hailo-models");
    if let Some(tok) = token_opt.map(str::trim).filter(|s| !s.is_empty() && *s != "0") {
        if !is_valid_hailo_model_token(tok) {
            return None;
        }
        let with_ext = if tok.ends_with(".hef") {
            tok.to_string()
        } else {
            format!("{tok}.hef")
        };
        for dir in [&base, &sys_dir] {
            let cand = dir.join(&with_ext);
            if cand.is_file() {
                return Some(cand);
            }
        }
        return None;
    }
    let defaults: &[&str] = if prefer_llm {
        &[
            DEFAULT_LLM_HEF,
            "qwen2.5-1.5b-coder-h10h.hef",
            "deepseek_r1_distill_qwen-1.5b-h10h.hef",
        ]
    } else {
        &[
            DEFAULT_VISION_HEF,
            "yolov11m_h10.hef",
            "yolov8m_h10.hef",
            "resnet_v1_50_h8l.hef",
        ]
    };
    for name in defaults {
        for dir in [&base, &sys_dir] {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(rd) = fs::read_dir(&base) {
        let mut hefs: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("hef"))
            .collect();
        hefs.sort();
        if let Some(first) = hefs.into_iter().next() {
            return Some(first);
        }
    }
    None
}

/// Strip trailing chat-template EOS markers (`<|im_end|>`, `<|endoftext|>`, `<|eot_id|>`) emitted
/// by `hailort::genai::LLMGeneratorCompletion`.
pub fn strip_genai_stop_suffix(s: &str) -> &str {
    let mut cur = s;
    loop {
        let next = cur
            .strip_suffix("<|im_end|>")
            .or_else(|| cur.strip_suffix("<|endoftext|>"))
            .or_else(|| cur.strip_suffix("<|eot_id|>"))
            .or_else(|| cur.strip_suffix("<|end_of_text|>"));
        match next {
            Some(trimmed) => cur = trimmed,
            None => return cur,
        }
    }
}

/// Encode a 32-byte Op `0x01` binary telemetry response frame.
#[allow(clippy::too_many_arguments)]
pub fn encode_telemetry_packet(
    arch_id: u8,
    fw_major: u8,
    fw_minor: u8,
    fw_rev: u32,
    ts0_c_x100: i32,
    ts1_c_x100: i32,
    in_bytes: u32,
    out_bytes: u32,
    hef_present: bool,
) -> [u8; 32] {
    let mut pkt = [0u8; 32];
    pkt[0] = 0; // status OK
    pkt[1] = arch_id;
    pkt[2] = fw_major;
    pkt[3] = fw_minor;
    pkt[4..8].copy_from_slice(&fw_rev.to_le_bytes());
    pkt[8..12].copy_from_slice(&ts0_c_x100.to_le_bytes());
    pkt[12..16].copy_from_slice(&ts1_c_x100.to_le_bytes());
    pkt[16..20].copy_from_slice(&in_bytes.to_le_bytes());
    pkt[20..24].copy_from_slice(&out_bytes.to_le_bytes());
    pkt[24] = u8::from(hef_present);
    pkt
}

/// Compute `(top1_index, top1_score)` over a quantized `UINT8` output tensor and build the
/// Op `0x02` (`16 + N`-byte) binary response frame.
pub fn encode_infer_packet(
    hw_us: u64,
    ts0_c_x100: i32,
    out_tensor: &[u8],
    max_rx: usize,
) -> Vec<u8> {
    let mut top1_idx = 0u32;
    let mut top1_score = 0u32;
    for (idx, &val) in out_tensor.iter().enumerate() {
        if (val as u32) > top1_score || idx == 0 {
            top1_score = val as u32;
            top1_idx = idx as u32;
        }
    }
    let cap = max_rx.max(16);
    let keep_tensor = out_tensor.len().min(cap.saturating_sub(16));
    let mut pkt = Vec::with_capacity(16 + keep_tensor);
    pkt.extend_from_slice(&(hw_us.min(u32::MAX as u64) as u32).to_le_bytes());
    pkt.extend_from_slice(&ts0_c_x100.to_le_bytes());
    pkt.extend_from_slice(&top1_idx.to_le_bytes());
    pkt.extend_from_slice(&top1_score.to_le_bytes());
    pkt.extend_from_slice(&out_tensor[..keep_tensor]);
    pkt.truncate(max_rx);
    pkt
}

pub fn arch_label(arch_id: u32) -> &'static str {
    match arch_id {
        0 => "HAILO8_A0",
        1 => "HAILO8",
        2 => "HAILO8L",
        3 => "HAILO15H",
        4 => "HAILO15L",
        5 => "HAILO15M",
        6 => "HAILO10H",
        _ => "HAILO_NPU",
    }
}

/// Decode an uncompressed 24-bpp Windows `BM` BMP image into top-down `RGB8` (`width, height, rgb`).
pub fn parse_bmp24_to_rgb(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if bytes.len() < 54 || &bytes[0..2] != b"BM" {
        return Err(format!("invalid BMP header (len={})", bytes.len()));
    }
    let data_off = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let w_raw = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let h_raw = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    if w_raw <= 0 || h_raw == 0 || (bpp != 24 && bpp != 32) {
        return Err(format!("unsupported BMP geometry w={w_raw} h={h_raw} bpp={bpp}"));
    }
    let w = w_raw as usize;
    let h = h_raw.unsigned_abs() as usize;
    let top_down = h_raw < 0;
    let px_bytes = (bpp as usize) / 8;
    let row_stride = (w * px_bytes + 3) & !3;
    if data_off + h * row_stride > bytes.len() {
        return Err(format!(
            "truncated BMP payload: need {}, got {}",
            data_off + h * row_stride,
            bytes.len()
        ));
    }
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let sy = if top_down { y } else { h - 1 - y };
        let src_row = &bytes[data_off + sy * row_stride..data_off + sy * row_stride + w * px_bytes];
        let dst_row = &mut rgb[y * w * 3..(y + 1) * w * 3];
        for x in 0..w {
            let sp = x * px_bytes;
            let dp = x * 3;
            dst_row[dp] = src_row[sp + 2];
            dst_row[dp + 1] = src_row[sp + 1];
            dst_row[dp + 2] = src_row[sp];
        }
    }
    Ok((w as u32, h as u32, rgb))
}

/// Capture a full-sensor autofocused `RGB8` (`>= 1600x1200`) frame from the Pi CSI camera.
pub fn capture_rpicam_full_rgb(min_w: u32, min_h: u32) -> Result<(u32, u32, Vec<u8>), String> {
    let sensor_w = min_w.clamp(32, 2304).max(1600);
    let sensor_h = min_h.clamp(32, 1728).max(1200);
    let out = Command::new("rpicam-still")
        .args([
            "--nopreview",
            "--autofocus-on-capture",
            "-t",
            "200",
            "--encoding",
            "bmp",
            "--width",
            &sensor_w.to_string(),
            "--height",
            &sensor_h.to_string(),
            "-o",
            "-",
        ])
        .output()
        .map_err(|e| format!("RpicamUnavailable: failed to execute `rpicam-still`: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let first_err = stderr
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("no CSI camera detected");
        return Err(format!(
            "NoCsiCamera: rpicam-still failed ({first_err}); note: Pi 5 probes CSI cameras at boot via camera_auto_detect=1"
        ));
    }
    parse_bmp24_to_rgb(&out.stdout)
}

/// Aspect-preserving center-crop + area box-averaging RGB8 downsampler (`src_w x src_h` -> `dst_w x dst_h`).
/// Eliminates LCD subpixel moire when photographing a monitor and avoids aspect distortion.
pub fn crop_box_average_rgb(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let sw = (src_w as usize).max(1);
    let sh = (src_h as usize).max(1);
    let dw = (dst_w as usize).max(1);
    let dh = (dst_h as usize).max(1);
    let mut out = vec![0u8; dw * dh * 3];
    if src.len() < sw * sh * 3 {
        return out;
    }
    // Aspect-preserving centered crop window `(cx0, cy0, cw, ch)` in source coordinates
    let (cw, ch) = if (sw as u64) * (dh as u64) > (sh as u64) * (dw as u64) {
        let w_crop = (((sh as u64) * (dw as u64)) / (dh as u64)).clamp(1, sw as u64) as usize;
        (w_crop, sh)
    } else {
        let h_crop = (((sw as u64) * (dh as u64)) / (dw as u64)).clamp(1, sh as u64) as usize;
        (sw, h_crop)
    };
    let cx0 = (sw - cw) / 2;
    let cy0 = (sh - ch) / 2;

    for dy in 0..dh {
        let sy0 = cy0 + (dy * ch) / dh;
        let sy1 = (cy0 + ((dy + 1) * ch) / dh).max(sy0 + 1).min(cy0 + ch);
        for dx in 0..dw {
            let sx0 = cx0 + (dx * cw) / dw;
            let sx1 = (cx0 + ((dx + 1) * cw) / dw).max(sx0 + 1).min(cx0 + cw);
            let mut r_acc = 0u32;
            let mut g_acc = 0u32;
            let mut b_acc = 0u32;
            let mut cnt = 0u32;
            for sy in sy0..sy1 {
                let row_base = sy * sw * 3;
                for sx in sx0..sx1 {
                    let si = row_base + sx * 3;
                    r_acc += src[si] as u32;
                    g_acc += src[si + 1] as u32;
                    b_acc += src[si + 2] as u32;
                    cnt += 1;
                }
            }
            let di = (dy * dw + dx) * 3;
            let div = cnt.max(1);
            out[di] = ((r_acc + div / 2) / div) as u8;
            out[di + 1] = ((g_acc + div / 2) / div) as u8;
            out[di + 2] = ((b_acc + div / 2) / div) as u8;
        }
    }
    out
}

/// Capture a single autofocused `RGB8` (`width x height x 3`) frame from a Raspberry Pi 5 / Pi 4
/// CSI camera with aspect-preserving anti-moire box averaging.
pub fn capture_rpicam_ppm_rgb(width: u32, height: u32) -> Result<Vec<u8>, String> {
    let w = width.clamp(32, 1920);
    let h = height.clamp(32, 1920);
    let (bw, bh, rgb) = capture_rpicam_full_rgb(w, h)?;
    if bw == w && bh == h {
        return Ok(rgb);
    }
    Ok(crop_box_average_rgb(&rgb, bw, bh, w, h))
}

/// Pure-Rust nearest-neighbor RGB8 resizer (`src_w x src_h` -> `dst_w x dst_h`).
pub fn resize_rgb_nearest(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let sw = (src_w as usize).max(1);
    let sh = (src_h as usize).max(1);
    let dw = (dst_w as usize).max(1);
    let dh = (dst_h as usize).max(1);
    let mut out = vec![0u8; dw * dh * 3];
    if src.len() < sw * sh * 3 {
        return out;
    }
    for dy in 0..dh {
        let sy = (dy * sh / dh).min(sh - 1);
        for dx in 0..dw {
            let sx = (dx * sw / dw).min(sw - 1);
            let si = (sy * sw + sx) * 3;
            let di = (dy * dw + dx) * 3;
            out[di..di + 3].copy_from_slice(&src[si..si + 3]);
        }
    }
    out
}

/// Append passive (`0` `/dev/*` opens, `0` subprocesses) `hw:hailo` capability lines to `askel hw`.
pub fn append_hailo_scan_lines(out: &mut String) {
    let dev_exists = Path::new("/dev/hailo0").exists();
    if !dev_exists {
        return;
    }
    let hef_count = fs::read_dir(default_hailo_models_dir())
        .ok()
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("hef"))
                .count()
        })
        .unwrap_or(0);
    out.push_str(&format!(
        "  {:<26} Hailo PCIe NPU (/dev/hailo0, {hef_count} cached .hef model(s); `askel hailo status`)\n",
        "hw:hailo[:<model.hef>]"
    ));
}

// ---------------------------------------------------------------------------
// Dynamic Linux `dlopen` Bindings (`libhailort.so.5` + `libaskel_hailo_bridge.so`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct HailoLiveTelemetry {
    pub bdf: String,
    pub arch_id: u32,
    pub arch_name: String,
    pub fw_major: u32,
    pub fw_minor: u32,
    pub fw_rev: u32,
    pub board_name: String,
    pub ts0_c: f32,
    pub ts1_c: f32,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(target_os = "linux")]
const RTLD_NOW: i32 = 2;

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct HailoDeviceId {
    id: [u8; 32],
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct HailoFirmwareVersion {
    major: u32,
    minor: u32,
    revision: u32,
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct HailoDeviceIdentity {
    protocol_version: u32,
    fw_version: HailoFirmwareVersion,
    logger_version: u32,
    board_name_length: u8,
    board_name: [u8; 32],
    is_release: u8,
    extended_context_switch_buffer: u8,
    extended_fw_check: u8,
    device_architecture: u32,
    serial_number_length: u8,
    serial_number: [u8; 16],
    part_number_length: u8,
    part_number: [u8; 16],
    product_name_length: u8,
    product_name: [u8; 42],
    _future_pad: [u8; 64],
}

#[cfg(target_os = "linux")]
impl Default for HailoDeviceIdentity {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct HailoChipTemperatureInfo {
    ts0_temperature: f32,
    ts1_temperature: f32,
    sample_count: u16,
    _pad: [u8; 32],
}

#[cfg(target_os = "linux")]
pub fn query_live_hailo_telemetry() -> Result<HailoLiveTelemetry, String> {
    type FnScan = unsafe extern "C" fn(*const c_void, *mut HailoDeviceId, *mut usize) -> i32;
    type FnCreate = unsafe extern "C" fn(*const HailoDeviceId, *mut *mut c_void) -> i32;
    type FnRelease = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnIdentify = unsafe extern "C" fn(*mut c_void, *mut HailoDeviceIdentity) -> i32;
    type FnTemp = unsafe extern "C" fn(*mut c_void, *mut HailoChipTemperatureInfo) -> i32;

    let candidates = [
        "libhailort.so.5\0",
        "libhailort.so.5.1.1\0",
        "libhailort.so\0",
        "/usr/lib/libhailort.so.5.1.1\0",
    ];
    let mut handle: *mut c_void = std::ptr::null_mut();
    for c in candidates {
        let h = unsafe { dlopen(c.as_ptr().cast(), RTLD_NOW) };
        if !h.is_null() {
            handle = h;
            break;
        }
    }
    if handle.is_null() {
        return Err("HailoRTUnavailable: libhailort.so not found (install `h10-hailort`)".into());
    }

    unsafe {
        let load = |sym: &[u8]| -> Result<*mut c_void, String> {
            let p = dlsym(handle, sym.as_ptr().cast());
            if p.is_null() {
                Err(format!(
                    "missing symbol {}",
                    String::from_utf8_lossy(&sym[..sym.len().saturating_sub(1)])
                ))
            } else {
                Ok(p)
            }
        };
        let fn_scan: FnScan = std::mem::transmute(load(b"hailo_scan_devices\0")?);
        let fn_create: FnCreate = std::mem::transmute(load(b"hailo_create_device_by_id\0")?);
        let fn_release: FnRelease = std::mem::transmute(load(b"hailo_release_device\0")?);
        let fn_identify: FnIdentify = std::mem::transmute(load(b"hailo_identify\0")?);
        let fn_temp: FnTemp = std::mem::transmute(load(b"hailo_get_chip_temperature\0")?);

        let mut ids = [HailoDeviceId { id: [0u8; 32] }; 4];
        let mut count = ids.len();
        let st = fn_scan(std::ptr::null(), ids.as_mut_ptr(), &mut count);
        if st != 0 || count == 0 {
            return Err(format!("NoHailoDevice: hailo_scan_devices returned status={st}, count={count}"));
        }
        let bdf_len = ids[0].id.iter().position(|&b| b == 0).unwrap_or(32);
        let bdf = String::from_utf8_lossy(&ids[0].id[..bdf_len]).trim().to_string();

        let mut dev: *mut c_void = std::ptr::null_mut();
        let st_c = fn_create(&ids[0], &mut dev);
        if st_c != 0 || dev.is_null() {
            return Err(format!("HailoDeviceBusy: hailo_create_device_by_id({bdf}) status={st_c}"));
        }

        let mut ident = HailoDeviceIdentity::default();
        let st_i = fn_identify(dev, &mut ident);
        let mut temp = HailoChipTemperatureInfo::default();
        let st_t = fn_temp(dev, &mut temp);
        let _ = fn_release(dev);

        if st_i != 0 {
            return Err(format!("hailo_identify failed: status={st_i}"));
        }
        let bn_len = (ident.board_name_length as usize)
            .min(ident.board_name.iter().position(|&b| b == 0).unwrap_or(32));
        let board_name = String::from_utf8_lossy(&ident.board_name[..bn_len])
            .trim()
            .to_string();
        let (ts0, ts1) = if st_t == 0 {
            (temp.ts0_temperature, temp.ts1_temperature)
        } else {
            (0.0, 0.0)
        };

        Ok(HailoLiveTelemetry {
            bdf,
            arch_id: ident.device_architecture,
            arch_name: arch_label(ident.device_architecture).to_string(),
            fw_major: ident.fw_version.major,
            fw_minor: ident.fw_version.minor,
            fw_rev: ident.fw_version.revision,
            board_name,
            ts0_c: ts0,
            ts1_c: ts1,
        })
    }
}

#[cfg(not(target_os = "linux"))]
pub fn query_live_hailo_telemetry() -> Result<HailoLiveTelemetry, String> {
    Err("Hailo PCIe NPU runtime is only supported on Linux".into())
}

#[cfg(target_os = "linux")]
struct HailoBridgeFns {
    infer_open: unsafe extern "C" fn(
        *const c_char,
        *mut usize,
        *mut usize,
        *mut *mut c_void,
        *mut c_char,
        usize,
    ) -> i32,
    infer_run: unsafe extern "C" fn(
        *mut c_void,
        *const u8,
        usize,
        *mut u8,
        usize,
        *mut u64,
        *mut c_char,
        usize,
    ) -> i32,
    infer_close: unsafe extern "C" fn(*mut c_void),
    llm_open: unsafe extern "C" fn(
        *const c_char,
        *mut usize,
        *mut *mut c_void,
        *mut c_char,
        usize,
    ) -> i32,
    llm_ask: unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        *const c_char,
        u32,
        f32,
        i32,
        Option<unsafe extern "C" fn(*const c_char, usize, *mut c_void)>,
        *mut c_void,
        *mut u64,
        *mut u64,
        *mut u32,
        *mut usize,
        *mut c_char,
        usize,
    ) -> i32,
    llm_close: unsafe extern "C" fn(*mut c_void),
}

#[cfg(target_os = "linux")]
fn locate_bridge_so_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(p) = crate::askel_env("HAILO_BRIDGE") {
        if !p.trim().is_empty() {
            out.push(PathBuf::from(p.trim()));
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            out.push(bin_dir.join("libaskel_hailo_bridge.so"));
            if let Some(prefix) = bin_dir.parent() {
                out.push(prefix.join("share/askel/libaskel_hailo_bridge.so"));
                out.push(prefix.join("lib/libaskel_hailo_bridge.so"));
            }
        }
    }
    if let Ok(home) = env::var("HOME") {
        if !home.trim().is_empty() {
            out.push(
                PathBuf::from(home)
                    .join(".local/share/askel/libaskel_hailo_bridge.so"),
            );
        }
    }
    out.push(PathBuf::from("/usr/local/lib/libaskel_hailo_bridge.so"));
    out
}

#[cfg(target_os = "linux")]
fn load_hailo_bridge() -> Result<HailoBridgeFns, String> {
    type FnVer = unsafe extern "C" fn() -> i32;
    let mut handle: *mut c_void = std::ptr::null_mut();
    for cand in locate_bridge_so_candidates() {
        if !cand.is_file() {
            continue;
        }
        if let Ok(cs) = CString::new(cand.to_string_lossy().as_bytes()) {
            let h = unsafe { dlopen(cs.as_ptr(), RTLD_NOW) };
            if !h.is_null() {
                handle = h;
                break;
            }
        }
    }
    if handle.is_null() {
        return Err(
            "HailoBridgeMissing: libaskel_hailo_bridge.so not found in ~/.local/share/askel/ (build from scripts/askel_hailo_bridge.cpp with `g++ -std=c++17 -O3 -shared -fPIC scripts/askel_hailo_bridge.cpp -lhailort -o ~/.local/share/askel/libaskel_hailo_bridge.so`)"
                .into(),
        );
    }
    unsafe {
        let sym = |name: &[u8]| -> Result<*mut c_void, String> {
            let p = dlsym(handle, name.as_ptr().cast());
            if p.is_null() {
                Err(format!(
                    "bridge symbol missing: {}",
                    String::from_utf8_lossy(&name[..name.len().saturating_sub(1)])
                ))
            } else {
                Ok(p)
            }
        };
        let ver_fn: FnVer = std::mem::transmute(sym(b"askel_hailo_bridge_abi_version\0")?);
        let ver = ver_fn();
        if ver != 1 {
            return Err(format!("unexpected libaskel_hailo_bridge ABI version {ver} (expected 1)"));
        }
        Ok(HailoBridgeFns {
            infer_open: std::mem::transmute(sym(b"askel_hailo_infer_open\0")?),
            infer_run: std::mem::transmute(sym(b"askel_hailo_infer_run\0")?),
            infer_close: std::mem::transmute(sym(b"askel_hailo_infer_close\0")?),
            llm_open: std::mem::transmute(sym(b"askel_hailo_llm_open\0")?),
            llm_ask: std::mem::transmute(sym(b"askel_hailo_llm_ask\0")?),
            llm_close: std::mem::transmute(sym(b"askel_hailo_llm_close\0")?),
        })
    }
}

#[cfg(target_os = "linux")]
fn c_err_string(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .trim()
        .to_string()
}

#[cfg(target_os = "linux")]
pub fn run_hailo_hef_single_infer(
    hef_path: &Path,
    input_bytes: &[u8],
) -> Result<(Vec<u8>, u64, usize, usize), String> {
    let bridge = load_hailo_bridge()?;
    let c_hef = CString::new(hef_path.to_string_lossy().as_bytes())
        .map_err(|_| "invalid HEF path")?;
    let mut in_sz = 0usize;
    let mut out_sz = 0usize;
    let mut handle: *mut c_void = std::ptr::null_mut();
    let mut err_buf = [0 as c_char; 256];
    let rc = unsafe {
        (bridge.infer_open)(
            c_hef.as_ptr(),
            &mut in_sz,
            &mut out_sz,
            &mut handle,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if rc != 0 || handle.is_null() {
        return Err(format!("HailoInferOpen({}): {}", hef_path.display(), c_err_string(&err_buf)));
    }
    let mut out_vec = vec![0u8; out_sz.max(1)];
    let mut hw_us = 0u64;
    let rc_run = unsafe {
        (bridge.infer_run)(
            handle,
            input_bytes.as_ptr(),
            input_bytes.len(),
            out_vec.as_mut_ptr(),
            out_sz,
            &mut hw_us,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    unsafe {
        (bridge.infer_close)(handle);
    }
    if rc_run != 0 {
        return Err(format!("HailoInferRun({}): {}", hef_path.display(), c_err_string(&err_buf)));
    }
    out_vec.truncate(out_sz);
    Ok((out_vec, hw_us, in_sz, out_sz))
}

fn build_shared_hud_packet(
    hw_us: u64,
    ts0_c_x100: i32,
    sorted_scores: &[(usize, u8)],
    disp_w: u32,
    disp_h: u32,
    disp_rgb: &[u8],
) -> Vec<u8> {
    let (top1_idx, top1_sc) = sorted_scores.first().copied().unwrap_or((0, 0));
    let (top2_idx, top2_sc) = sorted_scores.get(1).copied().unwrap_or((0, 0));
    let lbl1 = encode_hud_label32(imagenet_label(top1_idx));
    let seq = (std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u32)
        .unwrap_or(1))
    .max(1);

    let mut pkt = Vec::with_capacity(64 + disp_rgb.len());
    pkt.extend_from_slice(&(hw_us.min(u32::MAX as u64) as u32).to_le_bytes()); // 0..4
    pkt.extend_from_slice(&ts0_c_x100.to_le_bytes()); // 4..8
    pkt.extend_from_slice(&(top1_idx as u32).to_le_bytes()); // 8..12
    pkt.extend_from_slice(&(top1_sc as u32).to_le_bytes()); // 12..16
    pkt.extend_from_slice(&(top2_idx as u32).to_le_bytes()); // 16..20
    pkt.extend_from_slice(&(top2_sc as u32).to_le_bytes()); // 20..24
    pkt.extend_from_slice(&lbl1); // 24..56
    pkt.extend_from_slice(&seq.to_le_bytes()); // 56..60
    pkt.extend_from_slice(&(disp_w as u16).to_le_bytes()); // 60..62
    pkt.extend_from_slice(&(disp_h as u16).to_le_bytes()); // 62..64
    pkt.extend_from_slice(disp_rgb); // 64..
    pkt
}

fn write_shared_hud_shm(pkt: &[u8]) {
    let tmp = format!("{SHARED_HUD_SHM_PATH}.tmp.{}", std::process::id());
    if fs::write(&tmp, pkt).is_ok() {
        let _ = fs::rename(&tmp, SHARED_HUD_SHM_PATH);
    }
}

#[cfg(target_os = "linux")]
fn capture_and_classify_hud(
    hef_path: &Path,
    disp_w: u32,
    disp_h: u32,
) -> Result<(Vec<u8>, serde_json::Value), String> {
    let t_cam = Instant::now();
    let (full_w, full_h, full_rgb) = capture_rpicam_full_rgb(1600, 1200)?;
    let cam_ms = t_cam.elapsed().as_secs_f64() * 1000.0;
    let npu_224 = crop_box_average_rgb(&full_rgb, full_w, full_h, 224, 224);
    let disp_rgb = crop_box_average_rgb(&full_rgb, full_w, full_h, disp_w, disp_h);
    let (out_tensor, hw_us, _in_sz, out_sz) = run_hailo_hef_single_infer(hef_path, &npu_224)?;
    let ts0_c = query_live_hailo_telemetry().map(|t| t.ts0_c).unwrap_or(0.0);
    let mut indexed: Vec<(usize, u8)> = out_tensor[..out_sz].iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.cmp(&a.1));

    let hud_pkt = build_shared_hud_packet(
        hw_us,
        (ts0_c * 100.0).round() as i32,
        &indexed,
        disp_w,
        disp_h,
        &disp_rgb,
    );
    write_shared_hud_shm(&hud_pkt);

    let (top1_idx, top1_sc) = indexed.first().copied().unwrap_or((0, 0));
    let top1_lbl = if out_sz == 1000 {
        imagenet_label(top1_idx)
    } else {
        "class"
    };
    let top3_json: Vec<serde_json::Value> = indexed
        .iter()
        .take(3)
        .enumerate()
        .map(|(r, (cid, sc))| {
            let lbl = if out_sz == 1000 { imagenet_label(*cid) } else { "class" };
            let pct = ((*sc as f64) * 1000.0 / 255.0).round() / 10.0;
            json!({
                "rank": r + 1,
                "class_id": *cid,
                "label": lbl,
                "score": *sc,
                "confidence_pct": pct,
            })
        })
        .collect();
    let doc = json!({
        "ok": true,
        "camera": format!("imx708_noir ({full_w}x{full_h})"),
        "npu": "HAILO10H @ 0001:01:00.0",
        "model": hef_path.file_name().unwrap_or_default().to_string_lossy(),
        "label": top1_lbl,
        "class_id": top1_idx,
        "confidence_pct": ((top1_sc as f64) * 1000.0 / 255.0).round() / 10.0,
        "capture_ms": (cam_ms * 10.0).round() / 10.0,
        "npu_ms": ((hw_us as f64) / 100.0).round() / 10.0,
        "temp_c": ((ts0_c as f64) * 10.0).round() / 10.0,
        "top3": top3_json,
    });
    Ok((hud_pkt, doc))
}

// ---------------------------------------------------------------------------
// Capability-Gated `WASIp2` Hardware Bus (`hw:hailo[:<model.hef>]`)
// ---------------------------------------------------------------------------

pub struct LinuxHailoBus {
    spec: String,
    model_token: Option<String>,
    last_cam_packet: Mutex<Option<Vec<u8>>>,
}

impl LinuxHailoBus {
    pub fn new(spec: &str, model_token: Option<String>) -> Self {
        Self {
            spec: spec.trim().to_string(),
            model_token,
            last_cam_packet: Mutex::new(None),
        }
    }
}

pub fn open_linux_hailo_bus(spec: &str, model_token: Option<String>) -> Arc<dyn HwBusCapability> {
    Arc::new(LinuxHailoBus::new(spec, model_token))
}

impl HwBusCapability for LinuxHailoBus {
    fn info(&self) -> Result<String, String> {
        let hef_opt = resolve_hailo_hef_path(self.model_token.as_deref(), false);
        match query_live_hailo_telemetry() {
            Ok(t) => Ok(json!({
                "bus": "hailo",
                "spec": self.spec,
                "bdf": t.bdf,
                "arch": t.arch_name,
                "fw_version": format!("{}.{}.{}", t.fw_major, t.fw_minor, t.fw_rev),
                "ts0_c": t.ts0_c,
                "ts1_c": t.ts1_c,
                "hef": hef_opt.as_ref().map(|p| p.display().to_string()),
            })
            .to_string()),
            Err(e) => Ok(json!({
                "bus": "hailo",
                "spec": self.spec,
                "status": e,
                "hef": hef_opt.as_ref().map(|p| p.display().to_string()),
            })
            .to_string()),
        }
    }

    fn xfer(&self, tx: &[u8], max_rx_u32: u32) -> Result<Vec<u8>, String> {
        let max_rx = max_rx_u32 as usize;
        if tx.is_empty() {
            return Err("HailoEmptyRequest: expected opcode 0x01 (telemetry), 0x02 (infer), or 0x03 (genai)".into());
        }
        match tx[0] {
            0x01 => {
                let t = query_live_hailo_telemetry()?;
                let hef_opt = resolve_hailo_hef_path(self.model_token.as_deref(), false);
                let pkt = encode_telemetry_packet(
                    t.arch_id as u8,
                    t.fw_major as u8,
                    t.fw_minor as u8,
                    t.fw_rev,
                    (t.ts0_c * 100.0).round() as i32,
                    (t.ts1_c * 100.0).round() as i32,
                    0,
                    0,
                    hef_opt.is_some(),
                );
                let take = pkt.len().min(max_rx);
                Ok(pkt[..take].to_vec())
            }
            0x02 => {
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = max_rx;
                    Err("Hailo NPU inference is only supported on Linux".into())
                }
                #[cfg(target_os = "linux")]
                {
                    let hef_path = resolve_hailo_hef_path(self.model_token.as_deref(), false)
                        .ok_or_else(|| {
                            format!(
                                "HailoHefNotFound: no .hef model found for '{}' in {}",
                                self.model_token.as_deref().unwrap_or(DEFAULT_VISION_HEF),
                                default_hailo_models_dir().display()
                            )
                        })?;
                    let (out_tensor, hw_us, _in_sz, _out_sz) =
                        run_hailo_hef_single_infer(&hef_path, &tx[1..])?;
                    let ts0_x100 = query_live_hailo_telemetry()
                        .map(|t| (t.ts0_c * 100.0).round() as i32)
                        .unwrap_or(0);
                    Ok(encode_infer_packet(hw_us, ts0_x100, &out_tensor, max_rx))
                }
            }
            0x03 => {
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = max_rx;
                    Err("Hailo GenAI LLM is only supported on Linux".into())
                }
                #[cfg(target_os = "linux")]
                {
                    if tx.len() < 5 {
                        return Err("HailoGenAiArgs: expected [0x03, max_tok_lo, max_tok_hi, temp_x100, ...prompt]".into());
                    }
                    let max_toks = u16::from_le_bytes([tx[1], tx[2]]).max(1) as u32;
                    let temp = (tx[3] as f32) / 100.0;
                    let prompt = std::str::from_utf8(&tx[4..])
                        .map_err(|_| "HailoGenAiUtf8: prompt must be valid UTF-8")?;
                    let hef_path = resolve_hailo_hef_path(self.model_token.as_deref(), true)
                        .ok_or_else(|| {
                            format!(
                                "HailoLlmHefNotFound: no GenAI .hef found in {}",
                                default_hailo_models_dir().display()
                            )
                        })?;
                    let (reply, _, _, _, _) =
                        run_hailo_llm_one_shot(&hef_path, "", prompt, max_toks, temp, false)?;
                    let mut bytes = reply.into_bytes();
                    bytes.truncate(max_rx);
                    Ok(bytes)
                }
            }
            0x04 => {
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = max_rx;
                    Err("CSI camera + Hailo NPU capture is only supported on Linux".into())
                }
                #[cfg(target_os = "linux")]
                {
                    let thumb_w = tx.get(1).copied().unwrap_or(160).clamp(16, 224) as u32;
                    let thumb_h = tx.get(2).copied().unwrap_or(116).clamp(16, 224) as u32;
                    let hef_path = resolve_hailo_hef_path(self.model_token.as_deref(), false)
                        .ok_or_else(|| {
                            format!(
                                "HailoHefNotFound: no vision .hef found in {}",
                                default_hailo_models_dir().display()
                            )
                        })?;
                    let cam_224 = capture_rpicam_ppm_rgb(224, 224)?;
                    let (out_tensor, hw_us, _in_sz, _out_sz) =
                        run_hailo_hef_single_infer(&hef_path, &cam_224)?;
                    let ts0_x100 = query_live_hailo_telemetry()
                        .map(|t| (t.ts0_c * 100.0).round() as i32)
                        .unwrap_or(0);
                    let mut top1_idx = 0u32;
                    let mut top1_score = 0u32;
                    for (idx, &val) in out_tensor.iter().enumerate() {
                        if (val as u32) > top1_score || idx == 0 {
                            top1_score = val as u32;
                            top1_idx = idx as u32;
                        }
                    }
                    let thumb = resize_rgb_nearest(&cam_224, 224, 224, thumb_w, thumb_h);
                    let mut pkt = Vec::with_capacity(16 + thumb.len());
                    pkt.extend_from_slice(&(hw_us.min(u32::MAX as u64) as u32).to_le_bytes());
                    pkt.extend_from_slice(&ts0_x100.to_le_bytes());
                    pkt.extend_from_slice(&top1_idx.to_le_bytes());
                    pkt.extend_from_slice(&top1_score.to_le_bytes());
                    pkt.extend_from_slice(&thumb);
                    if let Ok(mut g) = self.last_cam_packet.lock() {
                        *g = Some(pkt.clone());
                    }
                    pkt.truncate(max_rx);
                    Ok(pkt)
                }
            }
            0x05 => {
                if let Ok(g) = self.last_cam_packet.lock() {
                    if let Some(ref cached) = *g {
                        let take = cached.len().min(max_rx);
                        return Ok(cached[..take].to_vec());
                    }
                }
                if let Ok(bytes) = fs::read(SHARED_HUD_SHM_PATH) {
                    let take = bytes.len().min(max_rx);
                    return Ok(bytes[..take].to_vec());
                }
                Err("NoCachedCameraFrame".into())
            }
            0x06 | 0x07 => {
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = max_rx;
                    Err("CSI camera + Hailo NPU capture is only supported on Linux".into())
                }
                #[cfg(target_os = "linux")]
                {
                    let is_json = tx[0] == 0x07;
                    let disp_w = if tx.len() >= 5 {
                        u16::from_le_bytes([tx[1], tx[2]]).clamp(64, 720) as u32
                    } else {
                        656
                    };
                    let disp_h = if tx.len() >= 5 {
                        u16::from_le_bytes([tx[3], tx[4]]).clamp(64, 640) as u32
                    } else {
                        492
                    };
                    let hef_path = resolve_hailo_hef_path(self.model_token.as_deref(), false)
                        .ok_or_else(|| {
                            format!(
                                "HailoHefNotFound: no vision .hef found in {}",
                                default_hailo_models_dir().display()
                            )
                        })?;
                    let (hud_pkt, json_doc) =
                        capture_and_classify_hud(&hef_path, disp_w, disp_h)?;
                    if let Ok(mut g) = self.last_cam_packet.lock() {
                        *g = Some(hud_pkt.clone());
                    }
                    if is_json {
                        let mut jb = json_doc.to_string().into_bytes();
                        jb.truncate(max_rx);
                        Ok(jb)
                    } else {
                        let take = hud_pkt.len().min(max_rx);
                        Ok(hud_pkt[..take].to_vec())
                    }
                }
            }
            0x08 => {
                let bytes = fs::read(SHARED_HUD_SHM_PATH)
                    .map_err(|_| "NoSharedHudFrame".to_string())?;
                let take = bytes.len().min(max_rx);
                Ok(bytes[..take].to_vec())
            }
            other => Err(format!("HailoUnknownOpcode: 0x{other:02x}")),
        }
    }

    fn pcm_write(&self, _pcm_s16le: &[u8]) -> Result<u32, String> {
        Err("Hailo NPU bus does not accept PCM audio frames".into())
    }
}

// ---------------------------------------------------------------------------
// `askel hailo` CLI (`status` | `bench` | `ask` | `chat`)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
struct StreamState {
    acc: String,
    stream_stdout: bool,
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn llm_token_trampoline(ptr: *const c_char, len: usize, userdata: *mut c_void) {
    if ptr.is_null() || userdata.is_null() || len == 0 {
        return;
    }
    let st = unsafe { &mut *(userdata as *mut StreamState) };
    let slice = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
    let piece = String::from_utf8_lossy(slice);
    let clean = strip_genai_stop_suffix(&piece);
    if !clean.is_empty() {
        st.acc.push_str(clean);
        if st.stream_stdout {
            let mut out = io::stdout().lock();
            let _ = out.write_all(clean.as_bytes());
            let _ = out.flush();
        }
    }
}

#[cfg(target_os = "linux")]
fn run_hailo_llm_one_shot(
    hef_path: &Path,
    sys_prompt: &str,
    user_prompt: &str,
    max_tokens: u32,
    temperature: f32,
    stream_stdout: bool,
) -> Result<(String, f64, f64, f64, u32), String> {
    let bridge = load_hailo_bridge()?;
    let c_hef = CString::new(hef_path.to_string_lossy().as_bytes())
        .map_err(|_| "invalid HEF path")?;
    let c_sys = CString::new(sys_prompt).map_err(|_| "NUL in system prompt")?;
    let c_usr = CString::new(user_prompt).map_err(|_| "NUL in user prompt")?;
    let mut max_ctx = 0usize;
    let mut handle: *mut c_void = std::ptr::null_mut();
    let mut err_buf = [0 as c_char; 256];

    let t_load = Instant::now();
    let rc_open = unsafe {
        (bridge.llm_open)(
            c_hef.as_ptr(),
            &mut max_ctx,
            &mut handle,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    let load_s = t_load.elapsed().as_secs_f64();
    if rc_open != 0 || handle.is_null() {
        return Err(format!("HailoLlmOpen({}): {}", hef_path.display(), c_err_string(&err_buf)));
    }

    let mut state = StreamState {
        acc: String::new(),
        stream_stdout,
    };
    let mut ttft_us = 0u64;
    let mut total_us = 0u64;
    let mut tok_chunks = 0u32;
    let mut ctx_used = 0usize;

    let rc_ask = unsafe {
        (bridge.llm_ask)(
            handle,
            c_sys.as_ptr(),
            c_usr.as_ptr(),
            max_tokens,
            temperature,
            0,
            Some(llm_token_trampoline),
            (&mut state as *mut StreamState).cast(),
            &mut ttft_us,
            &mut total_us,
            &mut tok_chunks,
            &mut ctx_used,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    unsafe {
        (bridge.llm_close)(handle);
    }
    if stream_stdout {
        println!();
    }
    if rc_ask != 0 {
        return Err(format!("HailoLlmAsk: {}", c_err_string(&err_buf)));
    }
    let clean = strip_genai_stop_suffix(&state.acc).trim().to_string();
    Ok((
        clean,
        load_s,
        (ttft_us as f64) / 1_000.0,
        (total_us as f64) / 1_000.0,
        tok_chunks,
    ))
}

pub fn print_hailo_cli_help() {
    println!(
        "usage:
  askel hailo [status]                                  inspect Hailo PCIe NPU silicon, die temp, & .hef cache
  askel hailo bench [model.hef] [--runs <N>]            benchmark NPU InferModel DMA throughput & latency
  askel hailo cam [model.hef] [--out <snap.png|ppm>]    snap Pi CSI camera frame -> Hailo NPU inference + inline preview
  askel hailo ask <prompt...> [--hef <m>] [--max-tokens <N>] [--temp <T>] [--system <S>]
                                                        run Qwen2.5 GenAI .hef on Hailo-10H 8 GB HAT LPDDR4X
  askel hailo chat [--hef <m>] [--max-tokens <N>] [--temp <T>]
                                                        multi-turn resident REPL on Hailo-10H 8 GB HAT LPDDR4X"
    );
}

pub fn run_hailo_cli_command(args: &[String], has_help: bool) -> Result<(), String> {
    if has_help {
        print_hailo_cli_help();
        return Ok(());
    }
    let sub = args.first().map(String::as_str).unwrap_or("status");
    match sub {
        "status" => {
            let dir = default_hailo_models_dir();
            println!("=== Askel Hailo NPU Runtime Status ===");
            match query_live_hailo_telemetry() {
                Ok(t) => {
                    println!(
                        "  device:       {} ({}) @ PCIe {}",
                        t.arch_name,
                        if t.board_name.is_empty() { "AI HAT+" } else { &t.board_name },
                        t.bdf
                    );
                    println!("  firmware:     {}.{}.{}", t.fw_major, t.fw_minor, t.fw_rev);
                    println!("  temperature:  TS0={:.2} C · TS1={:.2} C", t.ts0_c, t.ts1_c);
                }
                Err(e) => {
                    println!("  device:       unavailable ({e})");
                }
            }
            #[cfg(target_os = "linux")]
            {
                let bridge_ok = load_hailo_bridge().is_ok();
                println!(
                    "  c++ bridge:   {}",
                    if bridge_ok {
                        "ready (InferModel DMA + Hailo-10H GenAI LLM)"
                    } else {
                        "not built (pure-C telemetry active)"
                    }
                );
            }
            println!("  hef cache:    {}", dir.display());
            if let Ok(rd) = fs::read_dir(&dir) {
                let mut files: Vec<(String, u64)> = rd
                    .flatten()
                    .filter_map(|e| {
                        let p = e.path();
                        if p.extension().and_then(|x| x.to_str()) == Some("hef") {
                            let sz = e.metadata().ok()?.len();
                            Some((e.file_name().to_string_lossy().into_owned(), sz))
                        } else {
                            None
                        }
                    })
                    .collect();
                files.sort_by(|a, b| a.0.cmp(&b.0));
                if files.is_empty() {
                    println!("    (0 .hef files cached)");
                } else {
                    for (name, bytes) in files {
                        let mib = (bytes as f64) / (1024.0 * 1024.0);
                        if mib >= 1024.0 {
                            println!("    - {:<38} {:>6.2} GiB", name, mib / 1024.0);
                        } else {
                            println!("    - {:<38} {:>6.1} MiB", name, mib);
                        }
                    }
                }
            }
            Ok(())
        }
        "bench" => {
            #[cfg(not(target_os = "linux"))]
            {
                Err("`askel hailo bench` is only supported on Linux".into())
            }
            #[cfg(target_os = "linux")]
            {
                let mut model_tok: Option<&str> = None;
                let mut runs: usize = 50;
                let mut i = 1usize;
                while i < args.len() {
                    match args[i].as_str() {
                        "--runs" | "-n" if i + 1 < args.len() => {
                            runs = args[i + 1]
                                .parse::<usize>()
                                .map_err(|e| format!("invalid --runs: {e}"))?
                                .clamp(1, 5_000);
                            i += 2;
                        }
                        other if !other.starts_with('-') && model_tok.is_none() => {
                            model_tok = Some(other);
                            i += 1;
                        }
                        other => return Err(format!("unexpected bench flag '{other}'")),
                    }
                }
                let hef_path = resolve_hailo_hef_path(model_tok, false).ok_or_else(|| {
                    format!("no vision .hef model found in {}", default_hailo_models_dir().display())
                })?;
                let bridge = load_hailo_bridge()?;
                let c_hef = CString::new(hef_path.to_string_lossy().as_bytes())
                    .map_err(|_| "invalid HEF path")?;
                let mut in_sz = 0usize;
                let mut out_sz = 0usize;
                let mut handle: *mut c_void = std::ptr::null_mut();
                let mut err_buf = [0 as c_char; 256];
                let t_cfg = Instant::now();
                let rc = unsafe {
                    (bridge.infer_open)(
                        c_hef.as_ptr(),
                        &mut in_sz,
                        &mut out_sz,
                        &mut handle,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                };
                if rc != 0 || handle.is_null() {
                    return Err(format!("HailoInferOpen: {}", c_err_string(&err_buf)));
                }
                let cfg_ms = t_cfg.elapsed().as_secs_f64() * 1000.0;
                let mut synth_in = vec![0u8; in_sz.max(1)];
                for (k, b) in synth_in.iter_mut().enumerate() {
                    *b = ((k * 37 + 19) & 0xff) as u8;
                }
                let mut out_buf = vec![0u8; out_sz.max(1)];
                let mut samples_us = Vec::with_capacity(runs);
                for _ in 0..runs {
                    let mut hw_us = 0u64;
                    let r = unsafe {
                        (bridge.infer_run)(
                            handle,
                            synth_in.as_ptr(),
                            in_sz,
                            out_buf.as_mut_ptr(),
                            out_sz,
                            &mut hw_us,
                            err_buf.as_mut_ptr(),
                            err_buf.len(),
                        )
                    };
                    if r != 0 {
                        unsafe { (bridge.infer_close)(handle) };
                        return Err(format!("HailoInferRun: {}", c_err_string(&err_buf)));
                    }
                    samples_us.push(hw_us);
                }
                unsafe { (bridge.infer_close)(handle) };
                samples_us.sort_unstable();
                let sum_us: u64 = samples_us.iter().sum();
                let mean_ms = (sum_us as f64) / (runs as f64) / 1000.0;
                let min_ms = (samples_us[0] as f64) / 1000.0;
                let p95_ms = (samples_us[((runs * 95) / 100).min(runs - 1)] as f64) / 1000.0;
                let fps = if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 };
                let temp_s = query_live_hailo_telemetry()
                    .map(|t| format!("{:.2} C", t.ts0_c))
                    .unwrap_or_else(|_| "n/a".into());
                println!(
                    "hailo bench · {} · in={} B -> out={} B · cfg={cfg_ms:.1} ms · {runs} runs · min={min_ms:.2} ms · mean={mean_ms:.2} ms · p95={p95_ms:.2} ms · {fps:.1} FPS · temp={temp_s}",
                    hef_path.file_name().unwrap_or_default().to_string_lossy(),
                    in_sz,
                    out_sz
                );
                Ok(())
            }
        }
        "ask" => {
            #[cfg(not(target_os = "linux"))]
            {
                Err("`askel hailo ask` is only supported on Linux".into())
            }
            #[cfg(target_os = "linux")]
            {
                let mut hef_tok: Option<String> = None;
                let mut sys_prompt = String::from("You are Askel running on a Raspberry Pi 5 Hailo-10H NPU. Be concise and direct.");
                let mut max_tokens = 192u32;
                let mut temp = 0.2f32;
                let mut words: Vec<String> = Vec::new();
                let mut i = 1usize;
                while i < args.len() {
                    match args[i].as_str() {
                        "--hef" | "-m" if i + 1 < args.len() => {
                            hef_tok = Some(args[i + 1].clone());
                            i += 2;
                        }
                        "--system" if i + 1 < args.len() => {
                            sys_prompt = args[i + 1].clone();
                            i += 2;
                        }
                        "--max-tokens" if i + 1 < args.len() => {
                            max_tokens = args[i + 1]
                                .parse::<u32>()
                                .map_err(|e| format!("invalid --max-tokens: {e}"))?
                                .clamp(1, 2048);
                            i += 2;
                        }
                        "--temp" if i + 1 < args.len() => {
                            temp = args[i + 1]
                                .parse::<f32>()
                                .map_err(|e| format!("invalid --temp: {e}"))?
                                .clamp(0.0, 2.0);
                            i += 2;
                        }
                        w => {
                            words.push(w.to_string());
                            i += 1;
                        }
                    }
                }
                let prompt = words.join(" ");
                if prompt.trim().is_empty() {
                    return Err("usage: askel hailo ask <prompt...> [--hef <model>] [--max-tokens <N>]".into());
                }
                let hef_path = resolve_hailo_hef_path(hef_tok.as_deref(), true).ok_or_else(|| {
                    format!("no GenAI .hef model found in {}", default_hailo_models_dir().display())
                })?;
                eprintln!(
                    "askel · hailo-10h npu · {} · 0 MiB host weight RAM",
                    hef_path.file_name().unwrap_or_default().to_string_lossy()
                );
                let (_reply, load_s, ttft_ms, total_ms, chunks) = run_hailo_llm_one_shot(
                    &hef_path,
                    &sys_prompt,
                    &prompt,
                    max_tokens,
                    temp,
                    true,
                )?;
                let gen_s = ((total_ms - ttft_ms) / 1000.0).max(1e-6);
                let tps = (chunks.saturating_sub(1).max(1) as f64) / gen_s;
                let temp_s = query_live_hailo_telemetry()
                    .map(|t| format!(" · {:.1} C", t.ts0_c))
                    .unwrap_or_default();
                eprintln!(
                    "({chunks} tok · {tps:.1} tok/s · ttft {ttft_ms:.0} ms · load {load_s:.2} s{temp_s})"
                );
                Ok(())
            }
        }
        "chat" => {
            #[cfg(not(target_os = "linux"))]
            {
                Err("`askel hailo chat` is only supported on Linux".into())
            }
            #[cfg(target_os = "linux")]
            {
                let mut hef_tok: Option<String> = None;
                let mut max_tokens = 256u32;
                let mut temp = 0.2f32;
                let mut i = 1usize;
                while i < args.len() {
                    match args[i].as_str() {
                        "--hef" | "-m" if i + 1 < args.len() => {
                            hef_tok = Some(args[i + 1].clone());
                            i += 2;
                        }
                        "--max-tokens" if i + 1 < args.len() => {
                            max_tokens = args[i + 1]
                                .parse::<u32>()
                                .map_err(|e| format!("invalid --max-tokens: {e}"))?
                                .clamp(1, 2048);
                            i += 2;
                        }
                        "--temp" if i + 1 < args.len() => {
                            temp = args[i + 1]
                                .parse::<f32>()
                                .map_err(|e| format!("invalid --temp: {e}"))?
                                .clamp(0.0, 2.0);
                            i += 2;
                        }
                        other => return Err(format!("unexpected chat flag '{other}'")),
                    }
                }
                let hef_path = resolve_hailo_hef_path(hef_tok.as_deref(), true).ok_or_else(|| {
                    format!("no GenAI .hef model found in {}", default_hailo_models_dir().display())
                })?;
                let bridge = load_hailo_bridge()?;
                let c_hef = CString::new(hef_path.to_string_lossy().as_bytes())
                    .map_err(|_| "invalid HEF path")?;
                let mut max_ctx = 0usize;
                let mut handle: *mut c_void = std::ptr::null_mut();
                let mut err_buf = [0 as c_char; 256];
                let t0 = Instant::now();
                let rc = unsafe {
                    (bridge.llm_open)(
                        c_hef.as_ptr(),
                        &mut max_ctx,
                        &mut handle,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                };
                if rc != 0 || handle.is_null() {
                    return Err(format!("HailoLlmOpen: {}", c_err_string(&err_buf)));
                }
                println!(
                    "askel · hailo-10h resident chat · {} · loaded onto 8 GB HAT RAM in {:.2} s (ctx {max_ctx} · /clear · /quit)",
                    hef_path.file_name().unwrap_or_default().to_string_lossy(),
                    t0.elapsed().as_secs_f64()
                );

                let stdin = io::stdin();
                let mut first_turn = true;
                loop {
                    print!("hailo> ");
                    let _ = io::stdout().flush();
                    let mut line = String::new();
                    let n = stdin.lock().read_line(&mut line).map_err(|e| e.to_string())?;
                    if n == 0 {
                        println!();
                        break;
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if matches!(trimmed, "/quit" | "/exit" | "/q") {
                        break;
                    }
                    let mut clear = 0i32;
                    if matches!(trimmed, "/clear" | "/reset") {
                        first_turn = true;
                        println!("(context will clear on next prompt)");
                        continue;
                    }
                    let sys_s = if first_turn {
                        "You are Askel running on a Raspberry Pi 5 Hailo-10H NPU. Be concise and helpful."
                    } else {
                        ""
                    };
                    if first_turn {
                        clear = 1;
                    }
                    let c_sys = CString::new(sys_s).unwrap();
                    let Ok(c_usr) = CString::new(trimmed) else {
                        continue;
                    };
                    let mut st = StreamState {
                        acc: String::new(),
                        stream_stdout: true,
                    };
                    let mut ttft_us = 0u64;
                    let mut tot_us = 0u64;
                    let mut chunks = 0u32;
                    let mut ctx_used = 0usize;
                    let rc_a = unsafe {
                        (bridge.llm_ask)(
                            handle,
                            c_sys.as_ptr(),
                            c_usr.as_ptr(),
                            max_tokens,
                            temp,
                            clear,
                            Some(llm_token_trampoline),
                            (&mut st as *mut StreamState).cast(),
                            &mut ttft_us,
                            &mut tot_us,
                            &mut chunks,
                            &mut ctx_used,
                            err_buf.as_mut_ptr(),
                            err_buf.len(),
                        )
                    };
                    println!();
                    if rc_a != 0 {
                        eprintln!("hailo error: {}", c_err_string(&err_buf));
                        first_turn = true;
                        continue;
                    }
                    first_turn = false;
                    let ttft_ms = (ttft_us as f64) / 1000.0;
                    let gen_s = (((tot_us.saturating_sub(ttft_us)) as f64) / 1_000_000.0).max(1e-6);
                    let tps = (chunks.saturating_sub(1).max(1) as f64) / gen_s;
                    println!(
                        "({chunks} tok · {tps:.1} tok/s · ttft {ttft_ms:.0} ms · ctx {ctx_used}/{max_ctx})"
                    );
                }
                unsafe { (bridge.llm_close)(handle) };
                Ok(())
            }
        }
        "cam" | "camera" => {
            #[cfg(not(target_os = "linux"))]
            {
                Err("`askel hailo cam` is only supported on Linux".into())
            }
            #[cfg(target_os = "linux")]
            {
                let mut model_tok: Option<&str> = None;
                let mut out_file: Option<PathBuf> = None;
                let mut i = 1usize;
                while i < args.len() {
                    match args[i].as_str() {
                        "--out" | "-o" if i + 1 < args.len() => {
                            out_file = Some(PathBuf::from(&args[i + 1]));
                            i += 2;
                        }
                        other if !other.starts_with('-') && model_tok.is_none() => {
                            model_tok = Some(other);
                            i += 1;
                        }
                        other => return Err(format!("unexpected cam flag '{other}'")),
                    }
                }
                let hef_path = resolve_hailo_hef_path(model_tok, false).ok_or_else(|| {
                    format!("no vision .hef model found in {}", default_hailo_models_dir().display())
                })?;
                let bridge = load_hailo_bridge()?;
                let c_hef = CString::new(hef_path.to_string_lossy().as_bytes())
                    .map_err(|_| "invalid HEF path")?;
                let mut in_sz = 0usize;
                let mut out_sz = 0usize;
                let mut handle: *mut c_void = std::ptr::null_mut();
                let mut err_buf = [0 as c_char; 256];
                let rc = unsafe {
                    (bridge.infer_open)(
                        c_hef.as_ptr(),
                        &mut in_sz,
                        &mut out_sz,
                        &mut handle,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                };
                if rc != 0 || handle.is_null() {
                    return Err(format!("HailoInferOpen: {}", c_err_string(&err_buf)));
                }
                let side = ((in_sz / 3) as f64).sqrt().round() as u32;
                let (cap_w, cap_h) = if (side as usize) * (side as usize) * 3 == in_sz && side >= 32 {
                    (side, side)
                } else {
                    (224, 224)
                };
                let t_cam = Instant::now();
                let (full_w, full_h, full_rgb) = match capture_rpicam_full_rgb(cap_w, cap_h) {
                    Ok(v) => v,
                    Err(e) => {
                        unsafe { (bridge.infer_close)(handle) };
                        return Err(e);
                    }
                };
                let cam_ms = t_cam.elapsed().as_secs_f64() * 1000.0;
                let cam_rgb = crop_box_average_rgb(&full_rgb, full_w, full_h, cap_w, cap_h);
                let preview_rgb = crop_box_average_rgb(&full_rgb, full_w, full_h, 656, 492);
                let mut out_buf = vec![0u8; out_sz.max(1)];
                let mut hw_us = 0u64;
                let rc_r = unsafe {
                    (bridge.infer_run)(
                        handle,
                        cam_rgb.as_ptr(),
                        cam_rgb.len(),
                        out_buf.as_mut_ptr(),
                        out_sz,
                        &mut hw_us,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                };
                unsafe { (bridge.infer_close)(handle) };
                if rc_r != 0 {
                    return Err(format!("HailoInferRun: {}", c_err_string(&err_buf)));
                }
                if let Some(ref dst) = out_file {
                    if dst.extension().and_then(|x| x.to_str()) == Some("png") {
                        let png = askel_runtime::sigil::encode_rgb_png(656, 492, &preview_rgb)?;
                        fs::write(dst, png).map_err(|e| format!("write {}: {e}", dst.display()))?;
                    } else {
                        let mut ppm = String::from("P6\n656 492\n255\n").into_bytes();
                        ppm.extend_from_slice(&preview_rgb);
                        fs::write(dst, ppm).map_err(|e| format!("write {}: {e}", dst.display()))?;
                    }
                }
                let _ = crate::term_gfx::maybe_emit_inline_chat_ppm(656, 492, &preview_rgb);
                let mut indexed: Vec<(usize, u8)> =
                    out_buf[..out_sz].iter().copied().enumerate().collect();
                indexed.sort_by(|a, b| b.1.cmp(&a.1));
                let top3: Vec<String> = indexed
                    .iter()
                    .take(3)
                    .map(|(idx, sc)| {
                        let lbl = if out_sz == 1000 { imagenet_label(*idx) } else { "class" };
                        let pct = (*sc as f64) * 100.0 / 255.0;
                        format!("{lbl} ({pct:.1}%, #{idx})")
                    })
                    .collect();
                let ts0_c = query_live_hailo_telemetry().map(|t| t.ts0_c).unwrap_or(0.0);
                let hud_pkt = build_shared_hud_packet(
                    hw_us,
                    (ts0_c * 100.0).round() as i32,
                    &indexed,
                    656,
                    492,
                    &preview_rgb,
                );
                write_shared_hud_shm(&hud_pkt);
                let temp_s = if ts0_c > 0.0 {
                    format!(" · temp {ts0_c:.1} C")
                } else {
                    String::new()
                };
                println!(
                    "hailo cam · {} ({full_w}x{full_h} -> {cap_w}x{cap_h}) · capture {cam_ms:.1} ms · npu {:.2} ms · top3=[{}]{temp_s}",
                    hef_path.file_name().unwrap_or_default().to_string_lossy(),
                    (hw_us as f64) / 1000.0,
                    top3.join(", ")
                );
                Ok(())
            }
        }
        other => Err(format!(
            "unknown `askel hailo` subcommand '{other}' (expected: status, bench, cam, ask, chat)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw_bus::MockPacketBus;
    use crate::wasm_tool_store::WasmToolStore;

    #[test]
    fn hailo_spec_validation_wire_packets_and_wasip2_xfer() {
        assert!(is_valid_hailo_model_token("resnet_v1_50_h10.hef"));
        assert!(is_valid_hailo_model_token("qwen2.5-1.5b-instruct-h10h"));
        assert!(!is_valid_hailo_model_token("../etc/passwd"));
        assert!(!is_valid_hailo_model_token("/usr/share/foo.hef"));
        assert!(!is_valid_hailo_model_token(".hidden"));

        assert_eq!(
            strip_genai_stop_suffix("Hello from Hailo-10H!<|im_end|>"),
            "Hello from Hailo-10H!"
        );

        let t_pkt = encode_telemetry_packet(6, 5, 1, 1, 4562, 4610, 150528, 1000, true);
        assert_eq!(t_pkt[1], 6); // HAILO10H
        assert_eq!(i32::from_le_bytes(t_pkt[8..12].try_into().unwrap()), 4562);
        assert_eq!(t_pkt[24], 1);

        let mut scores = vec![2u8; 1000];
        scores[281] = 244; // tabby cat
        let inf_pkt = encode_infer_packet(4259, 4580, &scores, 64);
        assert_eq!(inf_pkt.len(), 64);
        assert_eq!(u32::from_le_bytes(inf_pkt[0..4].try_into().unwrap()), 4259);
        assert_eq!(i32::from_le_bytes(inf_pkt[4..8].try_into().unwrap()), 4580);
        assert_eq!(u32::from_le_bytes(inf_pkt[8..12].try_into().unwrap()), 281);
        assert_eq!(u32::from_le_bytes(inf_pkt[12..16].try_into().unwrap()), 244);

        // Verify zero-rustc `fn:` WASIp2 tool driving Op 0x02 over `askel:hw/bus@0.1.0`
        let dir = env::temp_dir().join(format!("askel-hailo-fn-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = WasmToolStore::open(dir.join("tools")).unwrap();
        let fn_src = r#"fn: in=utf8 out=utf8
set_u8(0, 2);
set_u8(1, 128);
let n = hw_xfer(0, 2, 32);
if n < 16 { out_str("ERR"); return 0; }
let us = rx_u8(0) | (rx_u8(1) << 8) | (rx_u8(2) << 16) | (rx_u8(3) << 24);
let cls = rx_u8(8) | (rx_u8(9) << 8);
out_str("us=");
out_int(us);
out_str(",cls=");
out_int(cls);
"#;
        store
            .forge_tool("hailo_probe_fn", "Zero-rustc Hailo NPU probe", fn_src, "", "")
            .unwrap();
        let mock = Arc::new(MockPacketBus::new(r#"{"bus":"hailo"}"#, move |tx, max_rx| {
            assert_eq!(tx[0], 2);
            Ok(encode_infer_packet(4259, 4580, &scores, max_rx as usize))
        }));
        let exec = store.invoke_tool_with_hw_bus("hailo_probe_fn", b"", Some(mock)).unwrap();
        assert!(exec.ok);
        assert_eq!(exec.stdout.trim(), "us=4259,cls=281");
        let _ = fs::remove_dir_all(&dir);
    }
}
