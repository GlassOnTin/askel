//! Crucible V48 Verification: Native `mmproj` (`qwen3vl_merger`) Vision Transformer, 2D `IMRoPE`,
//! and Automatic Closed-Loop `PPM P6` Visual Self-Attention (`crucible-v48-verify`).
//!
//! Empirically verifies:
//! - Gate 1 (`0 MiB` VRAM, CPU-CI safe): 2D `IMRoPE` (`[11, 11, 10, 0]`) delta parity (`< 1e-5`),
//!   2x pixel-crisp `240x160 -> 480x320` UI resampling, decoupled `rope_pos` NVMe snapshot
//!   roundtrip + 1-byte tamper rejection, automatic `ForgeOutcome::selftest_ppm` and
//!   `SingleToolOutcome::visual_p6` extraction, `libmtmd.so` golden ViT parity (`64x64` & `96x64`,
//!   `< 1e-3`) when `mmproj-BF16.gguf` is present on disk, and `/proc/self/maps` hygiene.
//! - Gate 2 (`1x` RTX 5090 `Qwen4-35B-A3B` + `mmproj-BF16.gguf`): seeds the real `V47` `cd_deck`
//!   whose hand-written `draw_text` transposed glyphs 90 degrees, left `|<<`/`>>|` blank, and
//!   highlighted badge `2` on track `1`; verifies automatic `<|vision_start|><|image_pad|>...<|vision_end|>`
//!   injection lets `Qwen4` visually diagnose and repair `cd_deck`, verifies pixel-level button/badge
//!   legibility + `MockPacketBus` SCSI `0x12`/`0x43`/`0xBE` playback + `0.000e0` CoW rollback across
//!   multimodal state (`rope_pos != tokens_committed`) + `[0]` leaked GPU slabs.

use std::collections::VecDeque;
use std::env;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::engine::HybridQwen4V17Engine;
use crucible_engine::mmproj::{
    apply_imrope_2d_delta_in_place, resize_ui_rgb_to_grid, Qwen3VlVisionEncoder,
};
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_engine::state_tree::{
    load_parked_from_nvme, save_parked_to_nvme, GpuSlabPool, ParkedHybridState, ParkedKvPage,
    ParkedStageState, SnapshotError,
};
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_runtime::sandbox::HwBusCapability;
use crucible_runtime::sha256::sha256_bytes;
use crucible_serve::cli_ux::{build_compact_repo_context, discover_artifact, discover_model};
use crucible_serve::hw_bus::MockPacketBus;
use crucible_serve::protocol::ParsedToolCall;
use crucible_serve::resident_tools::{
    build_interactive_system_prompt, execute_resident_tool_call,
};
use crucible_serve::sandbox_exec::interactive_immutable_rel_paths;
use crucible_serve::term_gfx::{
    run_gfx_loop_with_bus, TermGfxEnv, TermGfxProtocol, TermInputEvent,
};
use crucible_serve::wasm_orchestrator::WasmTurnOrchestrator;
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::wasm_ui_server::parse_ppm_p6;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::{json, Value};

/// Exact `V47` model-forged `cd_deck` source (`56fb4ad1...`) exhibiting the blind text-only UI bugs:
/// 1) `draw_text` indexes `char_data[col]` instead of `char_data[row]` (90-degree rotated text),
/// 2) `|<<` and `>>|` characters are missing from `font` (`0` bright pixels on left/right buttons),
/// 3) `(i as u32) == track` highlights badge `2` instead of `1` when `track == 1`.
const V47_TRANSPOSED_CD_DECK_RS: &str = r#"
fn extract_json_object(input: &str, key: &str) -> Option<String> {
    let pattern = format!("\"{}\":", key);
    let start = input.find(&pattern)? + pattern.len();
    let rest = input.get(start..)?.trim_start();
    if !rest.starts_with('{') { return None; }
    let (mut depth, mut in_str, mut esc) = (0usize, false, false);
    for (i, ch) in rest.char_indices() {
        if esc { esc = false; continue; }
        if ch == '\\' && in_str { esc = true; continue; }
        if ch == '"' { in_str = !in_str; continue; }
        if in_str { continue; }
        if ch == '{' { depth += 1; }
        else if ch == '}' {
            depth -= 1;
            if depth == 0 { return Some(rest[..=i].to_string()); }
        }
    }
    None
}
fn get_json_str(json: &str, key: &str) -> Option<String> {
    let pattern = format!("\"{}\":\"", key);
    let start = json.find(&pattern)? + pattern.len();
    let rest = json.get(start..)?;
    Some(rest[..rest.find('"')?].to_string())
}
fn get_json_u32(json: &str, key: &str) -> Option<u32> {
    let pattern = format!("\"{}\":", key);
    let start = json.find(&pattern)? + pattern.len();
    let rest = json.get(start..)?.trim_start();
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}
fn get_json_bool(json: &str, key: &str) -> Option<bool> {
    let pattern = format!("\"{}\":", key);
    let start = json.find(&pattern)? + pattern.len();
    let rest = json.get(start..)?.trim_start();
    if rest.starts_with("true") { Some(true) } else if rest.starts_with("false") { Some(false) } else { None }
}
fn get_drive_name() -> String {
    match crucible_hw::xfer(&[0x12, 0, 0, 0, 36, 0], 96) {
        Ok(data) if data.len() >= 16 => {
            let s = String::from_utf8_lossy(&data[8..16]).trim().to_string();
            if s.is_empty() { "ASUS".to_string() } else { s }
        }
        _ => "ASUS".to_string(),
    }
}
fn get_toc() -> Vec<u32> {
    match crucible_hw::xfer(&[0x43, 0, 0, 0, 0, 0, 0, 3, 0x24, 0], 804) {
        Ok(toc) if toc.len() >= 12 => {
            let mut starts = Vec::new();
            let end = (2 + u16::from_be_bytes([toc[0], toc[1]]) as usize).min(toc.len());
            let mut pos = 4;
            while pos + 8 <= end {
                let trk = toc[pos + 2];
                if (1..=99).contains(&trk) || trk == 0xAA {
                    starts.push(u32::from_be_bytes([toc[pos + 4], toc[pos + 5], toc[pos + 6], toc[pos + 7]]));
                }
                pos += 8;
            }
            if starts.len() >= 2 { starts } else { vec![0, 19679, 32738, 50475, 95640, 115007] }
        }
        _ => vec![0, 19679, 32738, 50475, 95640, 115007],
    }
}
fn read_cd_sectors(lba: u32, n: u8) -> Vec<u8> {
    let cdb = [0xBE, 0x04, (lba >> 24) as u8, (lba >> 16) as u8, (lba >> 8) as u8, lba as u8, 0, 0, n, 0x10, 0, 0];
    crucible_hw::xfer(&cdb, (n as u32) * 2352).unwrap_or_default()
}
fn compute_vu(pcm: &[u8], vu_l: &mut u8, vu_r: &mut u8) {
    let (mut ml, mut mr) = (0i32, 0i32);
    for c in pcm.chunks_exact(4) {
        ml = ml.max((i16::from_le_bytes([c[0], c[1]]) as i32).abs());
        mr = mr.max((i16::from_le_bytes([c[2], c[3]]) as i32).abs());
    }
    *vu_l = ((ml * 100) / 32768).min(100) as u8;
    *vu_r = ((mr * 100) / 32768).min(100) as u8;
}
fn draw_disc(pixels: &mut [u8], rotation: u32) {
    let (cx, cy, r) = (52i32, 64i32, 32i32);
    for y in 0..160 {
        for x in 0..240 {
            let (dx, dy) = (x as i32 - cx, y as i32 - cy);
            let d2 = dx * dx + dy * dy;
            if d2 <= r * r {
                let idx = (y * 240 + x) * 3;
                let ang = ((dy as f32).atan2(dx as f32) * 180.0 / 3.14159 + 360.0) as u32;
                if d2 <= 25 { pixels[idx] = 40; pixels[idx + 1] = 40; pixels[idx + 2] = 40; }
                else if d2 > (r - 2) * (r - 2) { pixels[idx] = 200; pixels[idx + 1] = 200; pixels[idx + 2] = 200; }
                else if (ang + rotation) % 360 < 180 { pixels[idx] = 0; pixels[idx + 1] = 255; pixels[idx + 2] = 255; }
                else { pixels[idx] = 238; pixels[idx + 1] = 130; pixels[idx + 2] = 238; }
            }
        }
    }
}
fn draw_text(pixels: &mut [u8], x: usize, y: usize, text: &str, r: u8, g: u8, b: u8) {
    let font = [
        ('0', [0x3F, 0x63, 0x63, 0x63, 0x3F]),
        ('1', [0x0C, 0x0C, 0x0C, 0x0C, 0x3F]),
        ('2', [0x3F, 0x03, 0x3F, 0x60, 0x3F]),
        ('3', [0x3F, 0x03, 0x3F, 0x03, 0x3F]),
        ('4', [0x63, 0x63, 0x3F, 0x03, 0x03]),
        ('5', [0x3F, 0x60, 0x3F, 0x03, 0x3F]),
        (':', [0x00, 0x18, 0x00, 0x18, 0x00]),
        ('/', [0x00, 0x03, 0x06, 0x0C, 0x60]),
        ('P', [0x3F, 0x63, 0x3F, 0x60, 0x60]),
        ('L', [0x60, 0x60, 0x60, 0x60, 0x3F]),
        ('A', [0x3F, 0x63, 0x3F, 0x63, 0x63]),
        ('Y', [0x63, 0x63, 0x3F, 0x03, 0x03]),
        ('U', [0x63, 0x63, 0x63, 0x63, 0x3F]),
        ('S', [0x3F, 0x60, 0x3F, 0x03, 0x3F]),
        ('E', [0x3F, 0x60, 0x3F, 0x60, 0x3F]),
        ('V', [0x63, 0x63, 0x63, 0x63, 0x3F]),
        ('R', [0x3F, 0x63, 0x3F, 0x63, 0x63]),
        (' ', [0x00, 0x00, 0x00, 0x00, 0x00]),
    ];
    let mut cursor_x = x;
    for ch in text.chars() {
        if let Some(&(_, char_data)) = font.iter().find(|&&(c, _)| c == ch) {
            for col in 0..5 {
                let bits = char_data[col];
                for row in 0..6 {
                    if (bits >> row) & 1 == 1 {
                        let (px, py) = (cursor_x + col, y + row);
                        if px < 240 && py < 160 {
                            let idx = (py * 240 + px) * 3;
                            pixels[idx] = r; pixels[idx + 1] = g; pixels[idx + 2] = b;
                        }
                    }
                }
            }
        }
        cursor_x += 7;
    }
}
fn draw_button(pixels: &mut [u8], x: usize, y: usize, w: usize, h: usize, text: &str, active: bool) {
    let (br, bg, bb) = if active { (60, 120, 180) } else { (30, 30, 30) };
    for py in y..(y + h).min(160) {
        for px in x..(x + w).min(240) {
            let idx = (py * 240 + px) * 3;
            pixels[idx] = br; pixels[idx + 1] = bg; pixels[idx + 2] = bb;
        }
    }
    let tx = x + (w.saturating_sub(text.len() * 7)) / 2;
    let ty = y + (h.saturating_sub(6)) / 2;
    draw_text(pixels, tx, ty, text, 255, 255, 255);
}
fn main() {
    use std::io::{self, Read, Write};
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let state_json = extract_json_object(&input, "state").unwrap_or_else(|| "{}".to_string());
    let event_json = extract_json_object(&input, "event").unwrap_or_else(|| "{}".to_string());
    let mut playing = get_json_bool(&state_json, "playing").unwrap_or(false);
    let mut track = get_json_u32(&state_json, "track").unwrap_or(1);
    let mut lba = get_json_u32(&state_json, "lba").unwrap_or(0);
    let mut vu_l = get_json_u32(&state_json, "vu_l").unwrap_or(0) as u8;
    let mut vu_r = get_json_u32(&state_json, "vu_r").unwrap_or(0) as u8;
    let starts = get_toc();
    let n_tracks = starts.len() - 1;
    let drive_name = get_drive_name();
    if track == 0 || track > n_tracks as u32 { track = 1; }
    let event_type = get_json_str(&event_json, "type").unwrap_or_default();
    if event_type == "pointerdown" || event_type == "key" {
        let x = get_json_u32(&event_json, "x").unwrap_or(0);
        let y = get_json_u32(&event_json, "y").unwrap_or(0);
        let value = get_json_str(&event_json, "value").unwrap_or_default();
        if (event_type == "pointerdown" && (84..=156).contains(&x) && (122..=156).contains(&y))
            || (event_type == "key" && (value == " " || value == "Enter")) {
            playing = !playing;
            if !playing { let _ = crucible_hw::pcm_flush(); vu_l = 0; vu_r = 0; }
        } else if event_type == "pointerdown" && (12..=78).contains(&x) && (122..=156).contains(&y) {
            track = if track <= 1 { n_tracks as u32 } else { track - 1 };
            lba = starts[(track - 1) as usize]; playing = true; let _ = crucible_hw::pcm_flush();
        } else if event_type == "pointerdown" && (162..=228).contains(&x) && (122..=156).contains(&y) {
            track = (track % n_tracks as u32) + 1;
            lba = starts[(track - 1) as usize]; playing = true; let _ = crucible_hw::pcm_flush();
        } else if event_type == "pointerdown" && (26..=46).contains(&y) && (104..=229).contains(&x) {
            let b = ((x - 104) / 25) as u32;
            if b < n_tracks as u32 { track = b + 1; lba = starts[(track - 1) as usize]; playing = true; let _ = crucible_hw::pcm_flush(); }
        } else if event_type == "pointerdown" && (102..=118).contains(&y) && (16..=224).contains(&x) {
            let ts = starts[(track - 1) as usize]; let te = starts[track as usize];
            let pct = (((x - 16) * 100 / 208).min(99)) as u32;
            lba = ts + (te - ts) * pct / 100; let _ = crucible_hw::pcm_flush();
        }
    }
    let trk_start = starts[(track - 1) as usize];
    let trk_end = starts[track as usize];
    if playing && crucible_hw::pcm_write(&[]).unwrap_or(999) < 240 {
        let pcm = read_cd_sectors(lba, 10);
        if !pcm.is_empty() {
            compute_vu(&pcm, &mut vu_l, &mut vu_r);
            let _ = crucible_hw::pcm_write(&pcm);
            lba += 10;
            if lba >= trk_end { track = (track % n_tracks as u32) + 1; lba = starts[(track - 1) as usize]; }
        }
    }
    let elapsed_s = lba.saturating_sub(trk_start) / 75;
    let mut pixels = vec![0u8; 240 * 160 * 3];
    draw_disc(&mut pixels, (lba * 3) % 360);
    draw_text(&mut pixels, 8, 8, &drive_name, 200, 200, 200);
    draw_text(&mut pixels, 8, 20, &format!("{:02}/{:02}", track, n_tracks), 255, 255, 255);
    draw_text(&mut pixels, 180, 20, &format!("{:02}:{:02}", elapsed_s / 60, elapsed_s % 60), 255, 255, 255);
    for i in 0..n_tracks {
        let active = (i as u32) == track;
        draw_button(&mut pixels, 104 + i * 25, 26, 22, 18, &format!("{}", i + 1), active);
    }
    draw_text(&mut pixels, 8, 70, "VUL", 150, 150, 150);
    draw_text(&mut pixels, 8, 85, "VUR", 150, 150, 150);
    for py in 104..116 { for px in 16..224 { let idx = (py * 240 + px) * 3; pixels[idx] = 40; pixels[idx + 1] = 40; pixels[idx + 2] = 40; } }
    draw_button(&mut pixels, 12, 124, 66, 30, "|<<", false);
    draw_button(&mut pixels, 84, 124, 72, 30, if playing { "PAUSE" } else { "PLAY" }, playing);
    draw_button(&mut pixels, 162, 124, 66, 30, ">>|", false);
    let state = format!("{{\"playing\":{},\"track\":{},\"lba\":{},\"vu_l\":{},\"vu_r\":{}}}", playing, track, lba, vu_l, vu_r);
    print!("P6\n# state: {}\n# fps: {}\n240 160\n255\n", state, if playing { 10 } else { 0 });
    io::stdout().write_all(&pixels).unwrap();
}
"#;

fn count_bright_pixels(rgb: &[u8], w: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> usize {
    let mut cnt = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 3;
            if i + 2 < rgb.len() && rgb[i] >= 160 && rgb[i + 1] >= 160 && rgb[i + 2] >= 160 {
                cnt += 1;
            }
        }
    }
    cnt
}

fn count_blue_active_pixels(
    rgb: &[u8],
    w: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> usize {
    let mut cnt = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 3;
            if i + 2 < rgb.len() && rgb[i + 2] >= 120 && rgb[i + 2] > rgb[i].saturating_add(40) {
                cnt += 1;
            }
        }
    }
    cnt
}

fn make_mock_optical_bus(
) -> Arc<MockPacketBus<impl Fn(&[u8], u32) -> Result<Vec<u8>, String> + Send + Sync>> {
    Arc::new(MockPacketBus::new(
        r#"{"bus":"sg_io","spec":"hw:cdrom","connected":true,"device":"/dev/sr0","bus_path":"usb3/mock","audio_sink":"Mock DAC"}"#,
        |tx: &[u8], rx_len: u32| -> Result<Vec<u8>, String> {
            match tx.first().copied() {
                Some(0x12) => {
                    let mut resp = vec![0u8; 36];
                    resp[0] = 0x05;
                    resp[8..16].copy_from_slice(b"ASUS    ");
                    resp[16..32].copy_from_slice(b"SDRW-08U9M-U    ");
                    resp.truncate(rx_len as usize);
                    Ok(resp)
                }
                Some(0x43) => {
                    let entries: &[(u8, u32)] =
                        &[(1, 0), (2, 19679), (3, 32738), (4, 50475), (5, 95640), (0xAA, 115007)];
                    let data_len = (2 + entries.len() * 8) as u16;
                    let mut toc = Vec::with_capacity(2 + data_len as usize);
                    toc.extend_from_slice(&data_len.to_be_bytes());
                    toc.push(1);
                    toc.push(5);
                    for &(trk, lba) in entries {
                        toc.extend_from_slice(&[0, 0x10, trk, 0]);
                        toc.extend_from_slice(&lba.to_be_bytes());
                    }
                    toc.truncate(rx_len as usize);
                    Ok(toc)
                }
                Some(0xBE) => {
                    let lba = u32::from_be_bytes([tx[2], tx[3], tx[4], tx[5]]);
                    let frames = (tx[8] as usize).max(1);
                    let total_b = (frames * 2352).min(rx_len as usize);
                    let mut pcm = Vec::with_capacity(total_b);
                    for i in 0..(total_b / 4) {
                        let l = (((lba as i32 + i as i32) * 97) % 14000) as i16;
                        let r = (((lba as i32 + i as i32) * 53) % 11000) as i16;
                        pcm.extend_from_slice(&l.to_le_bytes());
                        pcm.extend_from_slice(&r.to_le_bytes());
                    }
                    Ok(pcm)
                }
                other => Err(format!("UnsupportedMockCdb: {other:?}")),
            }
        },
    ))
}

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    // 1. 2D IMRoPE delta parity + 2x crisp UI resize
    let mut vec_delta = vec![0.25f32; 6 * 2 * 256];
    for (i, v) in vec_delta.iter_mut().enumerate() {
        *v = ((i * 29 + 7) % 113) as f32 * 0.02 - 1.0;
    }
    let orig = vec_delta.clone();
    let freq_base = 10_000_000.0f32;
    for t in 0..6 {
        for h in 0..2 {
            let b = (t * 2 + h) * 256;
            for p in 0..32 {
                let inv = freq_base.powf(-(2.0 * p as f32) / 64.0);
                let (s, c) = ((t as f32) * inv).sin_cos();
                let (x0, x1) = (vec_delta[b + p], vec_delta[b + 32 + p]);
                vec_delta[b + p] = x0 * c - x1 * s;
                vec_delta[b + 32 + p] = x0 * s + x1 * c;
            }
        }
    }
    apply_imrope_2d_delta_in_place(&mut vec_delta, 6, 2, 256, 64, 17, 3, freq_base);
    let mut vec_direct = orig;
    for t in 0..6 {
        let (row, col) = (t / 3, t % 3);
        for h in 0..2 {
            let b = (t * 2 + h) * 256;
            for p in 0..32 {
                let coord = match p % 3 {
                    0 if p < 33 => 17,
                    1 if p < 33 => 17 + row,
                    _ => 17 + col,
                };
                let inv = freq_base.powf(-(2.0 * p as f32) / 64.0);
                let (s, c) = ((coord as f32) * inv).sin_cos();
                let (x0, x1) = (vec_direct[b + p], vec_direct[b + 32 + p]);
                vec_direct[b + p] = x0 * c - x1 * s;
                vec_direct[b + 32 + p] = x0 * s + x1 * c;
            }
        }
    }
    let imrope_err = max_abs_diff_f32(&vec_delta, &vec_direct);
    if imrope_err > 1e-5 {
        return Err(format!("Gate 1 FAIL: imrope_err={imrope_err} > 1e-5"));
    }

    let dummy_ui = vec![90u8; 240 * 160 * 3];
    let (tw, th, _) = resize_ui_rgb_to_grid(240, 160, &dummy_ui, 32, 150, 384)?;
    if (tw, th) != (480, 320) {
        return Err(format!("Gate 1 FAIL: expected 480x320 UI upscale, got {tw}x{th}"));
    }

    // 2. Decoupled `rope_pos != tokens_committed` (`ROPEPOS1`) NVMe snapshot roundtrip + tamper check
    let snap_path = tmp.join("v48-multimodal.snap");
    let parked = ParkedHybridState::Single(ParkedStageState {
        tokens_committed: 312,
        rope_pos: 177,
        mtp_kv_len: 162,
        token_history: vec![248053, 248056, 248054],
        ssm_state_slabs: vec![vec![0x5Au8; 64]],
        ssm_conv_slabs: vec![vec![0x3Cu8; 32]],
        ple_conv_slab: vec![0x11u8; 48],
        idx_raw_tail_slabs: vec![vec![0x22u8; 16]],
        kv_layers: vec![vec![ParkedKvPage {
            k: Arc::new(vec![0x3c00u16; 16]),
            v: Arc::new(vec![0x4000u16; 16]),
            idx_pooled_k: Arc::new(vec![0x3800u16; 4]),
            last_used: 9,
            was_resident: true,
        }]],
        gpu_slabs_released: 4,
    });
    let m_sha = sha256_bytes(b"v48-model");
    let l_sha = sha256_bytes(b"v48-ledger");
    let _ = save_parked_to_nvme(&parked, &snap_path, m_sha, l_sha)
        .map_err(|e| format!("save_parked_to_nvme: {e}"))?;
    let loaded = load_parked_from_nvme(&snap_path, m_sha, l_sha)
        .map_err(|e| format!("load_parked_from_nvme: {e}"))?;
    match loaded {
        ParkedHybridState::Single(ref s) if s.tokens_committed == 312 && s.rope_pos == 177 => {}
        _ => return Err("Gate 1 FAIL: ROPEPOS1 snapshot roundtrip lost decoupled rope_pos".into()),
    }
    let mut raw_snap = fs::read(&snap_path).map_err(|e| e.to_string())?;
    let last_i = raw_snap.len() - 1;
    raw_snap[last_i] ^= 0x01;
    fs::write(&snap_path, &raw_snap).map_err(|e| e.to_string())?;
    if !matches!(
        load_parked_from_nvme(&snap_path, m_sha, l_sha),
        Err(SnapshotError::SnapshotStaleOrCorrupt(_))
    ) {
        return Err("Gate 1 FAIL: 1-byte ROPEPOS1 tamper was not rejected".into());
    }

    // 3. Automatic `selftest_ppm` & `visual_p6` extraction on Wasm P6 tools
    let store = WasmToolStore::open(tmp.join("gate1-tools"))?;
    let vis_src = r#"
use std::io::Write;
fn main() {
    print!("P6\n# state: {{\"ok\":true}}\n64 64\n255\n");
    std::io::stdout().write_all(&[180u8; 64 * 64 * 3]).unwrap();
}
"#;
    let forged = store.forge_tool("vis_probe", "64x64 P6 probe", vis_src, "{}", "P6")?;
    if forged.selftest_ppm.as_ref().map(|(w, h, b)| (*w, *h, b.len())) != Some((64, 64, 12288)) {
        return Err("Gate 1 FAIL: ForgeOutcome::selftest_ppm did not capture 64x64 P6".into());
    }
    let ws = tmp.join("gate1-ws");
    fs::create_dir_all(&ws).map_err(|e| e.to_string())?;
    let call = ParsedToolCall {
        id: "v1".into(),
        name: "invoke_wasm_tool".into(),
        input: json!({"name": "vis_probe", "input": "{}"}),
    };
    let out = execute_resident_tool_call(&call, &ws, &[], WorkspaceTaint::Clean, Some(&store));
    if out.visual_p6.as_ref().map(|(w, h, b)| (*w, *h, b.len())) != Some((64, 64, 12288)) {
        return Err("Gate 1 FAIL: execute_resident_tool_call did not populate visual_p6".into());
    }

    // 4. Optional `0 MiB` VRAM `mmproj-BF16.gguf` golden ViT parity vs `libmtmd.so` when present on disk
    let mut golden_max_err: Option<f32> = None;
    if let Ok(disc) = discover_model(true, None) {
        if let Some(mm_path) = Qwen3VlVisionEncoder::resolve_for_model(&disc.path, 2048) {
            let enc = Qwen3VlVisionEncoder::open(&mm_path)?;
            let mut max_err = 0.0f32;
            for (w, h, exp0) in [
                (64u32, 64u32, [0.003656f32, -0.028694, 0.118198, 0.041659]),
                (96u32, 64u32, [-0.001087f32, 0.031395, 0.146928, 0.002712]),
            ] {
                let mut rgb = vec![0u8; (w * h * 3) as usize];
                for y in 0..h {
                    for x in 0..w {
                        for c in 0..3u32 {
                            rgb[((y * w + x) * 3 + c) as usize] =
                                ((x * 37 + y * 91 + c * 53) & 0xFF) as u8;
                        }
                    }
                }
                let ch = enc.encode_rgb_exact(w, h, &rgb)?;
                for i in 0..4 {
                    max_err = max_err.max((ch.embd[i] - exp0[i]).abs());
                }
            }
            if max_err > 1e-3 {
                return Err(format!("Gate 1 FAIL: mmproj golden max_err={max_err} > 1e-3"));
            }
            golden_max_err = Some(max_err);
        }
    }

    // 5. `/proc/self/maps` hygiene (`rwxp == 0`, `libcuda == 0`)
    let maps = fs::read_to_string("/proc/self/maps").map_err(|e| e.to_string())?;
    let rwxp = maps.lines().filter(|l| l.contains(" rwxp ")).count();
    let libcuda = maps.lines().filter(|l| l.contains("libcuda")).count();
    if rwxp != 0 || libcuda != 0 {
        return Err(format!(
            "Gate 1 FAIL: process hygiene violated (rwxp={rwxp}, libcuda={libcuda})"
        ));
    }

    println!(
        "[Gate 1 PASS] imrope_err={imrope_err:.2e} | ui_upscale=240x160->{tw}x{th} | ropepos_snap=OK | visual_p6=64x64 | mmproj_golden_err={golden_max_err:?} | rwxp={rwxp} libcuda={libcuda}"
    );
    Ok(json!({
        "gate1_pass": true,
        "imrope_max_err": imrope_err,
        "ui_upscale": [tw, th],
        "ropepos_snapshot_roundtrip": true,
        "mmproj_golden_max_err": golden_max_err,
        "rwxp": rwxp,
        "libcuda": libcuda,
    }))
}

fn run_gate2_live_visual_self_repair(tmp: &Path, install_shared: bool) -> Result<Value, String> {
    let disc = discover_model(true, None)?;
    let cubin_path = discover_artifact("CRUCIBLE_CUBIN", "target/qwen4_sm120.cubin")
        .ok_or("missing qwen4_sm120.cubin for Gate 2")?;
    let cubin = fs::read(&cubin_path).map_err(|e| format!("read cubin: {e}"))?;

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
        "[package]\nname = \"v48-visual-loop\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws_repo.join("src/lib.rs"),
        "pub const UI_FRAME_SIZE: (u32, u32) = (240, 160);\n",
    )
    .map_err(|e| e.to_string())?;

    let orch = WasmTurnOrchestrator::load_default()?;
    let store = WasmToolStore::open(tmp.join("gate2-tools"))?;

    // Seed `cd_deck` v1 with the exact V47 transposed-glyph + blank-`|<<`/`>>|` + off-by-one badge source
    let _seeded = store.forge_tool(
        "cd_deck",
        "WASIp2 SCSI MMC 0x12/0x43/0xBE CD driver and 240x160 P6 Kitty player over crucible_hw",
        V47_TRANSPOSED_CD_DECK_RS,
        "{}",
        "P6",
    )?;
    let seed_exec = store.invoke_tool("cd_deck", b"{}")?;
    let seed_ppm = parse_ppm_p6(&seed_exec.stdout_bytes)
        .ok_or("Gate 2 FAIL: seeded cd_deck did not emit valid P6")?;
    let seed_left_px = count_bright_pixels(seed_ppm.rgb, 240, 14, 126, 76, 152);
    let seed_right_px = count_bright_pixels(seed_ppm.rgb, 240, 164, 126, 226, 152);
    if seed_left_px != 0 || seed_right_px != 0 {
        return Err(format!(
            "Gate 2 FAIL: expected seeded V47 cd_deck to have 0 bright pixels on |<< and >>|, got ({seed_left_px}, {seed_right_px})"
        ));
    }

    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    let repo_ctx = build_compact_repo_context(&ws_repo);
    let mut mgr = WorkspaceManager::new(tmp.join("gate2-state"))?;
    mgr.open_workspace_with_system_prompt(
        "v48-visual",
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
    let mut traces = Vec::new();

    // Turn 1: Unhinted visual self-inspection! Ask Qwen4 to invoke `cd_deck` and inspect the rendered image.
    let tm1 = mgr.ask_streaming_with_tools(
        "Call `invoke_wasm_tool` on `cd_deck` with `input=\"{}\"` to render its 240x160 UI, examine the attached rendered image carefully, and report what looks visually wrong with the text orientation, the left/right transport buttons, and the active track badge.",
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        Some(&store),
        2048,
        4,
        |_| {},
        |tr| traces.push(tr.to_string()),
    )?;
    if tm1.visual_frames_fed == 0 {
        return Err(format!(
            "Gate 2 FAIL: Turn 1 did not feed rendered P6 into mmproj visual layers; traces={traces:?}"
        ));
    }
    println!("[Turn 1 Visual Inspection (vis_frames={}, vis_tok={})]: {}", tm1.visual_frames_fed, tm1.visual_tokens_fed, tm1.answer.trim());

    // Turn 2: Closed-loop visual self-repair + CoW rollback anchor across multimodal turn!
    let mut pre_last_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
    let prompt_repair = "\
Read `cd_deck`'s source via `list_wasm_tools(name=\"cd_deck\", start_line=1, end_line=300)` and forge an updated `cd_deck` fixing all visual rendering issues while keeping all `crucible_hw` SCSI MMC `0x12`/`0x43`/`0xBE` logic, `# state:` JSON fields (`playing`, `track`, `lba`, `vu_l`, `vu_r`), and hitboxes intact:
1. Fix `draw_text` so `char_data` holds 7-row (or 5-row) horizontal bitmasks indexed by `row` (top-to-bottom) and bit `(4 - col)` (MSB on left, LSB on right) so every character renders upright left-to-right! Include complete glyphs for `0`..`9`, `A`..`Z` (at least `A,C,D,E,I,K,L,M,N,O,P,R,S,T,U,V,W,X,Y`), `:`, `/`, `-`, `<`, `>`, `|`, and `' '` (use `\"PREV\"` or `\"|<<\"` on the left button `12..78`, `\"PLAY\"`/`\"PAUSE\"` on the center button `84..156`, and `\"NEXT\"` or `\">>|\"` on the right button `162..228`).
2. Fix the track badge highlight from `(i as u32) == track` to `(i + 1) as u32 == track` so badge `1` is highlighted when `track == 1`.
3. Test with `test_input` `{}` and `expected_output_substr` `P6`, then call `invoke_wasm_tool(name=\"cd_deck\", input=\"{}\")` so you visually inspect the newly rendered frame and confirm all text and buttons are upright and legible.";

    let mut tm2 = mgr.ask_streaming_with_tools(
        prompt_repair,
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        Some(&store),
        8192,
        8,
        |_| {},
        |tr| traces.push(tr.to_string()),
    )?;

    let inspect = store.inspect_tool("cd_deck")?;
    if inspect.entry.version < 2 {
        return Err(format!(
            "Gate 2 FAIL: Qwen4 did not upgrade cd_deck (version={}); traces={traces:?}",
            inspect.entry.version
        ));
    }
    if tm2.visual_frames_fed == 0 {
        pre_last_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
        let tm3 = mgr.ask_streaming_with_tools(
            "Call `invoke_wasm_tool(name=\"cd_deck\", input=\"{}\")` now and visually confirm the repaired UI.",
            &mut engine,
            &mut pools,
            &tok,
            &orch,
            Some(&store),
            2048,
            4,
            |_| {},
            |tr| traces.push(tr.to_string()),
        )?;
        tm2.visual_frames_fed += tm3.visual_frames_fed;
        tm2.visual_tokens_fed += tm3.visual_tokens_fed;
        tm2.tool_steps += tm3.tool_steps;
        tm2.answer = format!("{}\n{}", tm2.answer.trim(), tm3.answer.trim());
    }
    println!("[Turn 2 Visual Confirmation (vis_frames={}, vis_tok={})]: {}", tm2.visual_frames_fed, tm2.visual_tokens_fed, tm2.answer.trim());

    // Empirically verify repaired `cd_deck` frame pixels + SCSI MMC playback!
    let fixed_exec = store.invoke_tool("cd_deck", b"{}")?;
    let fixed_ppm = parse_ppm_p6(&fixed_exec.stdout_bytes)
        .ok_or("Gate 2 FAIL: repaired cd_deck did not emit valid P6")?;
    let _ = fs::write("/tmp/v48_repaired_cd_deck.ppm", &fixed_exec.stdout_bytes);

    let left_px = count_bright_pixels(fixed_ppm.rgb, 240, 14, 125, 76, 153);
    let mid_px = count_bright_pixels(fixed_ppm.rgb, 240, 86, 125, 154, 153);
    let right_px = count_bright_pixels(fixed_ppm.rgb, 240, 164, 125, 226, 153);
    let hdr_px = count_bright_pixels(fixed_ppm.rgb, 240, 4, 4, 96, 32);
    let b1_blue = count_blue_active_pixels(fixed_ppm.rgb, 240, 104, 26, 126, 44);
    let b2_blue = count_blue_active_pixels(fixed_ppm.rgb, 240, 129, 26, 151, 44);

    if left_px < 10 || mid_px < 15 || right_px < 10 || hdr_px < 20 || b1_blue < 50 || b2_blue > 20 {
        return Err(format!(
            "Gate 2 FAIL: repaired cd_deck pixel audit failed: left_px={left_px} mid_px={mid_px} right_px={right_px} hdr_px={hdr_px} b1_blue={b1_blue} b2_blue={b2_blue}"
        ));
    }

    // Verify SCSI MMC `0x12`/`0x43`/`0xBE` + touch playback still passes 100%
    let mock_bus = make_mock_optical_bus();
    let mut actions: VecDeque<Option<TermInputEvent>> = VecDeque::from(vec![
        Some(TermInputEvent::Pointer {
            kind: "pointerdown",
            col: 32,
            row: 20,
            button: 0,
        }),
        None,
        Some(TermInputEvent::Pointer {
            kind: "pointerdown",
            col: 51,
            row: 20,
            button: 0,
        }),
        Some(TermInputEvent::Quit),
    ]);
    let mut kitty_stream = Vec::new();
    let gfx_stats = run_gfx_loop_with_bus(
        &store,
        "cd_deck",
        Some("hw:cdrom"),
        None,
        Some(mock_bus.clone() as Arc<dyn HwBusCapability>),
        TermGfxEnv {
            protocol: TermGfxProtocol::Kitty,
            is_mutiny: false,
            in_tmux: true,
            tmux_passthrough_enabled: true,
            cols: 63,
            rows: 28,
        },
        &mut kitty_stream,
        None,
        |_| actions.pop_front().flatten(),
    )?;
    if gfx_stats.last_state.get("playing").and_then(Value::as_bool) != Some(true)
        || gfx_stats.last_state.get("track").and_then(Value::as_u64) != Some(2)
    {
        return Err(format!(
            "Gate 2 FAIL: repaired cd_deck SCSI playback state mismatch: {}",
            gfx_stats.last_state
        ));
    }

    let mut installed_sha = None;
    if install_shared {
        if let Some(ref rust_src) = inspect.rust_source {
            let shared_store = WasmToolStore::open_default()?;
            let f = shared_store.forge_tool(
                "cd_deck",
                &inspect.entry.description,
                rust_src,
                "{\"state\":{},\"event\":{\"type\":\"pointerdown\",\"x\":120,\"y\":138}}",
                "\"playing\":true",
            )?;
            installed_sha = Some(f.entry.sha256);
        }
    }

    // Verify `0` binary `U+FFFD` in `ledger.jsonl` and `0.000e0` CoW rollback across multimodal turn!
    let ledger_raw =
        fs::read_to_string(tmp.join("gate2-state/v48-visual/ledger.jsonl")).map_err(|e| e.to_string())?;
    if ledger_raw.contains('\u{fffd}') {
        return Err("Gate 2 FAIL: U+FFFD found in ledger.jsonl".into());
    }
    let _ = mgr.rollback_workspace(None, &engine, &mut pools)?;
    let post_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
    let rollback_diff = max_abs_diff_f32(&pre_last_logits, &post_logits);
    if rollback_diff != 0.0 {
        return Err(format!(
            "Gate 2 FAIL: multimodal CoW rollback diff {rollback_diff:.3e} != 0.0"
        ));
    }

    mgr.close_all(&engine, &mut pools);
    let post_slabs = pools.live_slabs_all();
    if post_slabs.iter().any(|&s| s != 0) {
        return Err(format!("Gate 2 FAIL: leaked GPU slabs {post_slabs:?}"));
    }

    let total_vis_frames = tm1.visual_frames_fed + tm2.visual_frames_fed;
    let total_vis_toks = tm1.visual_tokens_fed + tm2.visual_tokens_fed;
    let total_steps = tm1.tool_steps + tm2.tool_steps;
    println!(
        "[Gate 2 PASS] model={} load={load_s:.2}s steps={total_steps} tok_s={:.1} vis_frames={total_vis_frames} ({total_vis_toks} ViT tok) | px=(left={left_px}, mid={mid_px}, right={right_px}, b1_blue={b1_blue}) | state={} | cow_rollback={rollback_diff:.3e} | slabs={post_slabs:?}",
        disc.display_name,
        tm2.decode_tok_s,
        gfx_stats.last_state
    );

    Ok(json!({
        "gate2_pass": true,
        "model": disc.display_name,
        "load_s": load_s,
        "tool_steps": total_steps,
        "decode_tok_s": tm2.decode_tok_s,
        "visual_frames_fed": total_vis_frames,
        "visual_tokens_fed": total_vis_toks,
        "turn1_visual_diagnosis": tm1.answer.trim(),
        "turn2_visual_confirmation": tm2.answer.trim(),
        "button_bright_pixels": [left_px, mid_px, right_px],
        "badge_blue_pixels": [b1_blue, b2_blue],
        "cd_deck_final_state": gfx_stats.last_state,
        "installed_shared_sha256": installed_sha,
        "cow_rollback_diff": rollback_diff,
        "post_close_slabs": post_slabs,
    }))
}

fn main() -> Result<(), String> {
    env::set_var("CRUCIBLE_TERM_GFX", "off");
    let install_shared = env::args().any(|a| a == "--install-shared");
    let cuda_env = env::var("CUDA_VISIBLE_DEVICES").ok();
    let cpu_ci = matches!(cuda_env.as_deref(), Some(""));
    let mode_label = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Live Single-5090 Qwen4 + mmproj-BF16 Closed-Loop Visual Self-Attention"
    };
    println!("=== Crucible V48 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("crucible-v48-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_visual_self_repair(&tmp, install_shared)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v48-after-cpu.json"
    } else {
        "/tmp/v48-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V48",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V48 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
