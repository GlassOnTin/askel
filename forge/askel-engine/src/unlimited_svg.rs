//! Native Zero-VRAM `Unlimited-SVG` (`Raster -> SVG`) Engine (`V61`).
//!
//! Runs `baidu/Unlimited-SVG` (`DeepEncoder` SAM ViT-B + CLIP-L + linear projector + 12-layer
//! `DeepseekV2` MHA MoE decoder, `~3.34B` total / `~0.5B` active params) directly from zero-copy
//! `mmap`ped `BF16` `model-00001-of-000001.safetensors` over wide-SIMD host threads (`0 MiB` GPU
//! VRAM, `0` Python, `0` external binaries, `0` external crates).
//!
//! Closes Askel's Vector Out (`W^X WASIp2 svg_render`) <-> Vector In (`Unlimited-SVG`) loop so
//! resident models can ingest arbitrary raster images as editable `<svg>...</svg>` primitives.

use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::time::Instant;

use askel_runtime::sigil::decode_png_to_rgb;

const BOS_TOKEN_ID: u32 = 0;
const EOS_TOKEN_ID: u32 = 1;
/// Exact `baidu/Unlimited-SVG` BPE IDs for `" SVG:"` (`["ĠSVG", ":"]`).
const PROMPT_SUFFIX_IDS: [u32; 2] = [125430, 28];

const SAM_DIM: usize = 768;
const SAM_HEADS: usize = 12;
const SAM_HEAD_DIM: usize = 64;
const SAM_MLP_DIM: usize = 3072;
const SAM_LAYERS: usize = 12;
const SAM_WINDOW: usize = 14;
const SAM_GLOBAL_LAYERS: [usize; 4] = [2, 5, 8, 11];

const CLIP_DIM: usize = 1024;
const CLIP_HEADS: usize = 16;
const CLIP_HEAD_DIM: usize = 64;
const CLIP_MLP_DIM: usize = 4096;
const CLIP_LAYERS: usize = 24;

const LLM_DIM: usize = 1280;
const LLM_HEADS: usize = 10;
const LLM_HEAD_DIM: usize = 128;
const LLM_LAYERS: usize = 12;
const LLM_DENSE_FF: usize = 6848;
const LLM_MOE_FF: usize = 896;
const LLM_SHARED_FF: usize = 1792;
const LLM_N_EXPERTS: usize = 64;
const LLM_TOP_K: usize = 6;
const LLM_VOCAB: usize = 129280;
const LLM_RMS_EPS: f32 = 1e-6;
const LLM_ROPE_THETA: f32 = 10000.0;

#[cfg(unix)]
extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
}

#[cfg(unix)]
const PROT_READ: i32 = 1;
#[cfg(unix)]
const MAP_PRIVATE: i32 = 2;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileMappingW(
        file: *mut std::ffi::c_void,
        attrs: *const std::ffi::c_void,
        protect: u32,
        max_hi: u32,
        max_lo: u32,
        name: *const u16,
    ) -> *mut std::ffi::c_void;
    fn MapViewOfFile(
        mapping: *mut std::ffi::c_void,
        access: u32,
        off_hi: u32,
        off_lo: u32,
        bytes: usize,
    ) -> *mut u8;
    fn UnmapViewOfFile(addr: *const std::ffi::c_void) -> i32;
    fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
}

/// Read-only `mmap` backing `model-00001-of-000001.safetensors`.
struct MmapBytes {
    ptr: *const u8,
    len: usize,
}

// SAFETY: `MmapBytes` is an immutable `MAP_PRIVATE | PROT_READ` mapping whose backing pages live
// until `Drop`. Concurrent reads across scoped worker threads are data-race free.
unsafe impl Send for MmapBytes {}
unsafe impl Sync for MmapBytes {}

impl MmapBytes {
    fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len() as usize;
        if len < 16 {
            return Err(format!("{} too small ({len} B)", path.display()));
        }
        #[cfg(unix)]
        {
            let base = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if base == (-1isize as *mut std::ffi::c_void) || base.is_null() {
                return Err(format!("mmap({}, {len} B) failed", path.display()));
            }
            Ok(Self {
                ptr: base as *const u8,
                len,
            })
        }
        #[cfg(windows)]
        {
            let ptr = unsafe {
                let hmap = CreateFileMappingW(
                    file.as_raw_handle() as *mut std::ffi::c_void,
                    std::ptr::null(),
                    0x02,
                    0,
                    0,
                    std::ptr::null(),
                );
                if hmap.is_null() {
                    return Err(format!("CreateFileMappingW({}, {len} B) failed", path.display()));
                }
                let view = MapViewOfFile(hmap, 0x0004, 0, 0, len);
                let _ = CloseHandle(hmap);
                if view.is_null() {
                    return Err(format!("MapViewOfFile({}, {len} B) failed", path.display()));
                }
                view as *const u8
            };
            Ok(Self { ptr, len })
        }
        #[cfg(not(any(unix, windows)))]
        {
            Err("SafeTensors mmap requires unix or windows".into())
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapBytes {
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            let _ = munmap(self.ptr as *mut std::ffi::c_void, self.len);
        }
        #[cfg(windows)]
        unsafe {
            let _ = UnmapViewOfFile(self.ptr as *const std::ffi::c_void);
        }
    }
}

#[derive(Clone, Debug)]
struct TensorView {
    off: usize,
    len: usize,
    shape: Vec<usize>,
}

/// Zero-dependency SafeTensors `BF16` mmap container.
struct SafeTensorsFile {
    mmap: MmapBytes,
    data_base: usize,
    tensors: HashMap<String, TensorView>,
}

impl SafeTensorsFile {
    fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapBytes::open(path)?;
        let raw = mmap.as_slice();
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        if 8 + header_len > raw.len() {
            return Err(format!(
                "safetensors header length {header_len} exceeds file size {}",
                raw.len()
            ));
        }
        let hdr_str = std::str::from_utf8(&raw[8..8 + header_len])
            .map_err(|e| format!("safetensors header utf8: {e}"))?;
        let data_base = 8 + header_len;
        let tensors = parse_safetensors_header(hdr_str, data_base, raw.len())?;
        Ok(Self {
            mmap,
            data_base,
            tensors,
        })
    }

    #[inline]
    fn raw(&self) -> &[u8] {
        self.mmap.as_slice()
    }

    fn tensor(&self, name: &str) -> Result<&TensorView, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing safetensors weight '{name}'"))
    }

    fn bf16_matrix(&self, name: &str, out_dim: usize, in_dim: usize) -> Result<Bf16Mat, String> {
        let tv = self.tensor(name)?;
        let expected_bytes = out_dim * in_dim * 2;
        if tv.len != expected_bytes {
            return Err(format!(
                "tensor '{name}' byte len {} != expected {expected_bytes} ({out_dim}x{in_dim} BF16, shape={:?})",
                tv.len, tv.shape
            ));
        }
        Ok(Bf16Mat {
            off: tv.off,
            out_dim,
            in_dim,
        })
    }

    fn load_f32(&self, name: &str, expected_elems: usize) -> Result<Vec<f32>, String> {
        let tv = self.tensor(name)?;
        if tv.len != expected_elems * 2 {
            return Err(format!(
                "tensor '{name}' byte len {} != expected {} (shape={:?})",
                tv.len,
                expected_elems * 2,
                tv.shape
            ));
        }
        let bytes = &self.raw()[tv.off..tv.off + tv.len];
        let mut out = Vec::with_capacity(expected_elems);
        for c in bytes.chunks_exact(2) {
            let u = u16::from_le_bytes([c[0], c[1]]);
            out.push(f32::from_bits((u as u32) << 16));
        }
        Ok(out)
    }

    #[allow(dead_code)]
    fn data_base(&self) -> usize {
        self.data_base
    }
}

fn parse_safetensors_header(
    hdr: &str,
    data_base: usize,
    file_len: usize,
) -> Result<HashMap<String, TensorView>, String> {
    let mut map = HashMap::with_capacity(2800);
    let b = hdr.as_bytes();
    let mut i = 0usize;
    skip_ws(b, &mut i);
    if i >= b.len() || b[i] != b'{' {
        return Err("safetensors header must start with '{'".into());
    }
    i += 1;
    loop {
        skip_ws(b, &mut i);
        if i >= b.len() || b[i] == b'}' {
            break;
        }
        let key = parse_json_str(hdr, &mut i)?;
        skip_ws(b, &mut i);
        expect_byte(b, &mut i, b':')?;
        skip_ws(b, &mut i);
        if key == "__metadata__" {
            skip_json_value(b, &mut i)?;
        } else {
            expect_byte(b, &mut i, b'{')?;
            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut off_start = 0usize;
            let mut off_end = 0usize;
            loop {
                skip_ws(b, &mut i);
                if i >= b.len() || b[i] == b'}' {
                    i += 1;
                    break;
                }
                let fk = parse_json_str(hdr, &mut i)?;
                skip_ws(b, &mut i);
                expect_byte(b, &mut i, b':')?;
                skip_ws(b, &mut i);
                match fk.as_str() {
                    "dtype" => dtype = parse_json_str(hdr, &mut i)?,
                    "shape" => shape = parse_json_usize_arr(hdr, &mut i)?,
                    "data_offsets" => {
                        let offs = parse_json_usize_arr(hdr, &mut i)?;
                        if offs.len() != 2 {
                            return Err(format!("invalid data_offsets for '{key}'"));
                        }
                        off_start = offs[0];
                        off_end = offs[1];
                    }
                    _ => skip_json_value(b, &mut i)?,
                }
                skip_ws(b, &mut i);
                if i < b.len() && b[i] == b',' {
                    i += 1;
                }
            }
            if dtype != "BF16" {
                return Err(format!("tensor '{key}' unsupported dtype '{dtype}' (expected BF16)"));
            }
            let abs_start = data_base + off_start;
            let abs_end = data_base + off_end;
            if abs_end < abs_start || abs_end > file_len {
                return Err(format!("tensor '{key}' out-of-bounds offset {abs_start}..{abs_end}"));
            }
            map.insert(
                key,
                TensorView {
                    off: abs_start,
                    len: abs_end - abs_start,
                    shape,
                },
            );
        }
        skip_ws(b, &mut i);
        if i < b.len() && b[i] == b',' {
            i += 1;
        }
    }
    Ok(map)
}

#[inline]
fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') {
        *i += 1;
    }
}

#[inline]
fn expect_byte(b: &[u8], i: &mut usize, want: u8) -> Result<(), String> {
    if *i < b.len() && b[*i] == want {
        *i += 1;
        Ok(())
    } else {
        Err(format!("JSON parse expected '{}' at byte {}", want as char, *i))
    }
}

fn parse_json_str(s: &str, i: &mut usize) -> Result<String, String> {
    let b = s.as_bytes();
    expect_byte(b, i, b'"')?;
    let mut out = String::new();
    while *i < b.len() {
        match b[*i] {
            b'"' => {
                *i += 1;
                return Ok(out);
            }
            b'\\' => {
                *i += 1;
                if *i >= b.len() {
                    return Err("unterminated escape".into());
                }
                match b[*i] {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' if *i + 4 < b.len() => {
                        let code = u32::from_str_radix(&s[*i + 1..*i + 5], 16)
                            .map_err(|_| "bad \\u escape".to_string())?;
                        if (0xD800..=0xDBFF).contains(&code)
                            && *i + 10 < b.len()
                            && &b[*i + 5..*i + 7] == b"\\u"
                        {
                            let lo = u32::from_str_radix(&s[*i + 7..*i + 11], 16)
                                .map_err(|_| "bad surrogate".to_string())?;
                            let full = 0x10000 + (((code - 0xD800) << 10) | (lo - 0xDC00));
                            if let Some(ch) = char::from_u32(full) {
                                out.push(ch);
                            }
                            *i += 10;
                        } else {
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                            *i += 4;
                        }
                    }
                    other => out.push(other as char),
                }
                *i += 1;
            }
            _ => {
                let ch = s[*i..].chars().next().ok_or("bad utf8")?;
                out.push(ch);
                *i += ch.len_utf8();
            }
        }
    }
    Err("unterminated JSON string".into())
}

fn parse_json_usize(s: &str, i: &mut usize) -> Result<usize, String> {
    let b = s.as_bytes();
    skip_ws(b, i);
    let start = *i;
    while *i < b.len() && b[*i].is_ascii_digit() {
        *i += 1;
    }
    if *i == start {
        return Err(format!("expected integer at byte {start}"));
    }
    s[start..*i]
        .parse::<usize>()
        .map_err(|e| format!("bad integer: {e}"))
}

fn parse_json_usize_arr(s: &str, i: &mut usize) -> Result<Vec<usize>, String> {
    let b = s.as_bytes();
    expect_byte(b, i, b'[')?;
    let mut out = Vec::new();
    loop {
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b']' {
            *i += 1;
            return Ok(out);
        }
        out.push(parse_json_usize(s, i)?);
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b',' {
            *i += 1;
        }
    }
}

fn skip_json_value(b: &[u8], i: &mut usize) -> Result<(), String> {
    skip_ws(b, i);
    if *i >= b.len() {
        return Err("unexpected EOF".into());
    }
    match b[*i] {
        b'"' => {
            *i += 1;
            while *i < b.len() {
                if b[*i] == b'\\' {
                    *i += 2;
                    continue;
                }
                if b[*i] == b'"' {
                    *i += 1;
                    return Ok(());
                }
                *i += 1;
            }
            Err("unterminated string".into())
        }
        b'{' | b'[' => {
            let mut depth = 0i32;
            let mut in_str = false;
            while *i < b.len() {
                if in_str {
                    if b[*i] == b'\\' {
                        *i += 2;
                        continue;
                    }
                    if b[*i] == b'"' {
                        in_str = false;
                    }
                } else {
                    match b[*i] {
                        b'"' => in_str = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth -= 1;
                            if depth == 0 {
                                *i += 1;
                                return Ok(());
                            }
                        }
                        _ => {}
                    }
                }
                *i += 1;
            }
            Err("unterminated container".into())
        }
        _ => {
            while *i < b.len() && !matches!(b[*i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                *i += 1;
            }
            Ok(())
        }
    }
}

// ============================================================================
// DeepSeek ByteLevel BPE Decoder (`tokenizer.json`)
// ============================================================================

struct ByteLevelDecoder {
    id_to_bytes: Vec<Vec<u8>>,
}

impl ByteLevelDecoder {
    fn from_tokenizer_json(json_str: &str) -> Result<Self, String> {
        let mut char_to_byte = [None::<u8>; 512];
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for c in b'!'..=b'~' {
            bs.push(c);
        }
        for c in 0xA1u8..=0xACu8 {
            bs.push(c);
        }
        for c in 0xAEu8..=0xFFu8 {
            bs.push(c);
        }
        let mut cs: Vec<u32> = bs.iter().map(|&x| x as u32).collect();
        let mut n = 0u32;
        for b_val in 0u8..=255u8 {
            if !bs.contains(&b_val) {
                bs.push(b_val);
                cs.push(256 + n);
                n += 1;
            }
        }
        for (&bv, &cv) in bs.iter().zip(cs.iter()) {
            if (cv as usize) < char_to_byte.len() {
                char_to_byte[cv as usize] = Some(bv);
            }
        }

        let decode_piece = |tok: &str| -> Vec<u8> {
            let mut out = Vec::with_capacity(tok.len());
            for ch in tok.chars() {
                let cp = ch as usize;
                if cp < char_to_byte.len() {
                    if let Some(bv) = char_to_byte[cp] {
                        out.push(bv);
                        continue;
                    }
                }
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
            out
        };

        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); LLM_VOCAB];
        // Locate `"vocab": {` inside `"model"`
        let b = json_str.as_bytes();
        let vocab_pos = json_str
            .find("\"vocab\"")
            .ok_or("tokenizer.json missing \"vocab\"")?;
        let mut i = vocab_pos + "\"vocab\"".len();
        skip_ws(b, &mut i);
        expect_byte(b, &mut i, b':')?;
        skip_ws(b, &mut i);
        expect_byte(b, &mut i, b'{')?;
        loop {
            skip_ws(b, &mut i);
            if i >= b.len() || b[i] == b'}' {
                break;
            }
            let piece = parse_json_str(json_str, &mut i)?;
            skip_ws(b, &mut i);
            expect_byte(b, &mut i, b':')?;
            let id = parse_json_usize(json_str, &mut i)?;
            if id < id_to_bytes.len() {
                id_to_bytes[id] = decode_piece(&piece);
            }
            skip_ws(b, &mut i);
            if i < b.len() && b[i] == b',' {
                i += 1;
            }
        }
        Ok(Self { id_to_bytes })
    }

    fn decode_tokens(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if let Some(v) = self.id_to_bytes.get(id as usize) {
                bytes.extend_from_slice(v);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

// ============================================================================
// BF16 SIMD GEMM & Math Primitives (reusing `mmproj.rs` AVX-512 kernels)
// ============================================================================

#[derive(Clone, Copy)]
struct Bf16Mat {
    off: usize,
    out_dim: usize,
    in_dim: usize,
}

#[inline]
fn dot_bf16_row(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { crate::mmproj::dot_bf16_f32_avx512(row_bytes, x) };
        }
    }
    let mut acc = 0.0f32;
    for (c, &xv) in row_bytes.chunks_exact(2).zip(x.iter()) {
        let u = u16::from_le_bytes([c[0], c[1]]);
        acc += f32::from_bits((u as u32) << 16) * xv;
    }
    acc
}

#[derive(Clone, Copy)]
enum ActKind {
    None,
    GeluExact,
    QuickGelu,
}

#[inline]
fn apply_act(v: f32, act: ActKind) -> f32 {
    match act {
        ActKind::None => v,
        ActKind::GeluExact => {
            // Exact GELU via Abramowitz-Stegun erf (max error < 1.5e-7)
            let z = v * std::f32::consts::FRAC_1_SQRT_2;
            0.5 * v * (1.0 + erf_approx(z))
        }
        ActKind::QuickGelu => v / (1.0 + (-1.702 * v).exp()),
    }
}

#[inline]
fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn bf16_linear_batch(
    raw: &[u8],
    mat: Bf16Mat,
    bias: Option<&[f32]>,
    x: &[f32],
    n_tok: usize,
    y: &mut [f32],
    act: ActKind,
    n_threads: usize,
) {
    let in_dim = mat.in_dim;
    let out_dim = mat.out_dim;
    let row_b = in_dim * 2;
    let w_slice = &raw[mat.off..mat.off + row_b * out_dim];

    if n_threads <= 1 || n_tok * out_dim < 4096 {
        for t in 0..n_tok {
            let xt = &x[t * in_dim..(t + 1) * in_dim];
            let yt = &mut y[t * out_dim..(t + 1) * out_dim];
            for r in 0..out_dim {
                let wr = &w_slice[r * row_b..(r + 1) * row_b];
                let b = bias.map_or(0.0, |bs| bs[r]);
                yt[r] = apply_act(b + dot_bf16_row(wr, xt), act);
            }
        }
        return;
    }

    let rows_per_worker = out_dim.div_ceil(n_threads).div_ceil(16) * 16;
    let y_ptr_addr = y.as_mut_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let has_avx512 = std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx512 = false;

    std::thread::scope(|s| {
        let mut r0 = 0usize;
        while r0 < out_dim {
            let r1 = (r0 + rows_per_worker).min(out_dim);
            s.spawn(move || {
                let y_base = y_ptr_addr as *mut f32;
                const T_BLK: usize = 32;
                let mut t_blk = 0usize;
                while t_blk < n_tok {
                    let t_end = (t_blk + T_BLK).min(n_tok);
                    for r in r0..r1 {
                        let wr = &w_slice[r * row_b..(r + 1) * row_b];
                        let b = bias.map_or(0.0, |bs| bs[r]);
                        #[allow(unused_mut)]
                        let mut t0 = t_blk;
                        #[cfg(target_arch = "x86_64")]
                        while has_avx512 && t0 + 4 <= t_end {
                            let x0 = &x[t0 * in_dim..(t0 + 1) * in_dim];
                            let x1 = &x[(t0 + 1) * in_dim..(t0 + 2) * in_dim];
                            let x2 = &x[(t0 + 2) * in_dim..(t0 + 3) * in_dim];
                            let x3 = &x[(t0 + 3) * in_dim..(t0 + 4) * in_dim];
                            let ds = unsafe {
                                crate::mmproj::dot4_bf16_f32_avx512(wr, x0, x1, x2, x3)
                            };
                            for k in 0..4 {
                                let v = apply_act(b + ds[k], act);
                                unsafe { *y_base.add((t0 + k) * out_dim + r) = v };
                            }
                            t0 += 4;
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        let _ = has_avx512;
                        for t in t0..t_end {
                            let xt = &x[t * in_dim..(t + 1) * in_dim];
                            let v = apply_act(b + dot_bf16_row(wr, xt), act);
                            unsafe { *y_base.add(t * out_dim + r) = v };
                        }
                    }
                    t_blk = t_end;
                }
            });
            r0 = r1;
        }
    });
}

fn bf16_linear_vec(
    raw: &[u8],
    mat: Bf16Mat,
    bias: Option<&[f32]>,
    x: &[f32],
    y: &mut [f32],
    n_threads: usize,
) {
    let in_dim = mat.in_dim;
    let out_dim = mat.out_dim;
    let row_b = in_dim * 2;
    let w_slice = &raw[mat.off..mat.off + row_b * out_dim];
    if n_threads <= 1 || out_dim < 512 {
        for r in 0..out_dim {
            let wr = &w_slice[r * row_b..(r + 1) * row_b];
            y[r] = bias.map_or(0.0, |bs| bs[r]) + dot_bf16_row(wr, x);
        }
        return;
    }
    let chunk = out_dim.div_ceil(n_threads).div_ceil(16) * 16;
    std::thread::scope(|s| {
        for (ci, yc) in y.chunks_mut(chunk).enumerate() {
            let r0 = ci * chunk;
            s.spawn(move || {
                for (i, slot) in yc.iter_mut().enumerate() {
                    let r = r0 + i;
                    let wr = &w_slice[r * row_b..(r + 1) * row_b];
                    *slot = bias.map_or(0.0, |bs| bs[r]) + dot_bf16_row(wr, x);
                }
            });
        }
    });
}

#[inline]
fn layernorm_row(src: &[f32], w: &[f32], b: &[f32], eps: f32, dst: &mut [f32]) {
    let n = src.len();
    let mut sum = 0.0f32;
    for &v in src {
        sum += v;
    }
    let mean = sum / (n as f32);
    let mut var = 0.0f32;
    for &v in src {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0 / (var / (n as f32) + eps).sqrt();
    for i in 0..n {
        dst[i] = (src[i] - mean) * inv * w[i] + b[i];
    }
}

#[inline]
fn rmsnorm_row(src: &[f32], w: &[f32], eps: f32, dst: &mut [f32]) {
    let n = src.len();
    let mut ss = 0.0f32;
    for &v in src {
        ss += v * v;
    }
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        dst[i] = src[i] * inv * w[i];
    }
}

/// Apply standard Llama `rotate_half` RoPE in-place on `head` (`[head_dim]`).
#[inline]
fn apply_rope_head(head: &mut [f32], pos: usize, theta: f32) {
    let half = head.len() / 2;
    let p = pos as f32;
    let dim_f = head.len() as f32;
    for i in 0..half {
        let freq = theta.powf(-2.0 * (i as f32) / dim_f);
        let (s, c) = (p * freq).sin_cos();
        let x1 = head[i];
        let x2 = head[i + half];
        head[i] = x1 * c - x2 * s;
        head[i + half] = x2 * c + x1 * s;
    }
}

// ============================================================================
// Bicubic Image Padding & 2D Interpolation (exact `ImageOps.pad` + PyTorch)
// ============================================================================

#[inline]
fn cubic_weight(x: f32) -> f32 {
    let a = -0.75f32; // PyTorch/Pillow bicubic kernel
    let ax = x.abs();
    if ax <= 1.0 {
        ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        (((a * ax - 5.0 * a) * ax + 8.0 * a) * ax) - 4.0 * a
    } else {
        0.0
    }
}

/// Aspect-preserving bicubic resize centered on a `(127, 127, 127)` gray square canvas
/// (`target_size x target_size`), normalized to `CHW` `[-1, 1]` (`(v / 255 - 0.5) / 0.5`).
pub fn pad_and_resize_rgb(
    src_w: u32,
    src_h: u32,
    rgb: &[u8],
    target_size: usize,
) -> Result<Vec<f32>, String> {
    if src_w == 0 || src_h == 0 {
        return Err("cannot trace 0x0 image".into());
    }
    let need = (src_w as usize) * (src_h as usize) * 3;
    if rgb.len() < need {
        return Err(format!("RGB buffer {} < {need}", rgb.len()));
    }
    let sw = src_w as f32;
    let sh = src_h as f32;
    let ts = target_size as f32;
    let scale = (ts / sw).min(ts / sh);
    let new_w = ((sw * scale).round() as usize).clamp(1, target_size);
    let new_h = ((sh * scale).round() as usize).clamp(1, target_size);
    let ox = (target_size - new_w) / 2;
    let oy = (target_size - new_h) / 2;

    let mut padded = vec![127u8; target_size * target_size * 3];
    let sw_i = src_w as i32;
    let sh_i = src_h as i32;

    for dy in 0..new_h {
        let sy = ((dy as f32 + 0.5) * sh / (new_h as f32)) - 0.5;
        let iy = sy.floor() as i32;
        let fy = sy - iy as f32;
        let mut wy = [0.0f32; 4];
        let mut wy_sum = 0.0f32;
        for j in 0..4 {
            let w = cubic_weight(fy - (j as i32 - 1) as f32);
            wy[j] = w;
            wy_sum += w;
        }
        for w in &mut wy {
            *w /= wy_sum;
        }
        for dx in 0..new_w {
            let sx = ((dx as f32 + 0.5) * sw / (new_w as f32)) - 0.5;
            let ix = sx.floor() as i32;
            let fx = sx - ix as f32;
            let mut wx = [0.0f32; 4];
            let mut wx_sum = 0.0f32;
            for k in 0..4 {
                let w = cubic_weight(fx - (k as i32 - 1) as f32);
                wx[k] = w;
                wx_sum += w;
            }
            for w in &mut wx {
                *w /= wx_sum;
            }
            let mut acc = [0.0f32; 3];
            for j in 0..4 {
                let yy = (iy + j as i32 - 1).clamp(0, sh_i - 1) as usize;
                let wj = wy[j];
                for k in 0..4 {
                    let xx = (ix + k as i32 - 1).clamp(0, sw_i - 1) as usize;
                    let w = wj * wx[k];
                    let si = (yy * src_w as usize + xx) * 3;
                    acc[0] += rgb[si] as f32 * w;
                    acc[1] += rgb[si + 1] as f32 * w;
                    acc[2] += rgb[si + 2] as f32 * w;
                }
            }
            let di = ((oy + dy) * target_size + (ox + dx)) * 3;
            padded[di] = acc[0].clamp(0.0, 255.0).round() as u8;
            padded[di + 1] = acc[1].clamp(0.0, 255.0).round() as u8;
            padded[di + 2] = acc[2].clamp(0.0, 255.0).round() as u8;
        }
    }

    // Convert HWC u8 -> CHW f32 in `[-1, 1]`
    let plane = target_size * target_size;
    let mut chw = vec![0.0f32; 3 * plane];
    for p in 0..plane {
        chw[p] = (padded[p * 3] as f32 / 255.0 - 0.5) * 2.0;
        chw[plane + p] = (padded[p * 3 + 1] as f32 / 255.0 - 0.5) * 2.0;
        chw[2 * plane + p] = (padded[p * 3 + 2] as f32 / 255.0 - 0.5) * 2.0;
    }
    Ok(chw)
}

/// Bicubic interpolation of a `[src_side, src_side, dim]` 2D grid to `[tgt_side, tgt_side, dim]`.
fn interp_2d_bicubic(src: &[f32], src_side: usize, tgt_side: usize, dim: usize) -> Vec<f32> {
    if src_side == tgt_side {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; tgt_side * tgt_side * dim];
    let sf = src_side as f32;
    let tf = tgt_side as f32;
    let s_i = src_side as i32;
    for ty in 0..tgt_side {
        let sy = ((ty as f32 + 0.5) * sf / tf) - 0.5;
        let iy = sy.floor() as i32;
        let fy = sy - iy as f32;
        let mut wy = [0.0f32; 4];
        let mut wys = 0.0f32;
        for j in 0..4 {
            wy[j] = cubic_weight(fy - (j as i32 - 1) as f32);
            wys += wy[j];
        }
        for w in &mut wy {
            *w /= wys;
        }
        for tx in 0..tgt_side {
            let sx = ((tx as f32 + 0.5) * sf / tf) - 0.5;
            let ix = sx.floor() as i32;
            let fx = sx - ix as f32;
            let mut wx = [0.0f32; 4];
            let mut wxs = 0.0f32;
            for k in 0..4 {
                wx[k] = cubic_weight(fx - (k as i32 - 1) as f32);
                wxs += wx[k];
            }
            for w in &mut wx {
                *w /= wxs;
            }
            let dst = &mut out[(ty * tgt_side + tx) * dim..(ty * tgt_side + tx + 1) * dim];
            for j in 0..4 {
                let yy = (iy + j as i32 - 1).clamp(0, s_i - 1) as usize;
                for k in 0..4 {
                    let xx = (ix + k as i32 - 1).clamp(0, s_i - 1) as usize;
                    let w = wy[j] * wx[k];
                    let sp = &src[(yy * src_side + xx) * dim..(yy * src_side + xx + 1) * dim];
                    for d in 0..dim {
                        dst[d] += sp[d] * w;
                    }
                }
            }
        }
    }
    out
}

/// Linear 1D interpolation of `rel_pos` (`[src_len, head_dim]` -> `[2 * size - 1, head_dim]`).
fn get_rel_pos_1d(rel_pos: &[f32], src_len: usize, size: usize, head_dim: usize) -> Vec<f32> {
    let tgt_len = 2 * size - 1;
    if src_len == tgt_len {
        return rel_pos.to_vec();
    }
    let mut out = vec![0.0f32; tgt_len * head_dim];
    let scale = src_len as f32 / tgt_len as f32;
    for t in 0..tgt_len {
        let pos = ((t as f32 + 0.5) * scale - 0.5).clamp(0.0, (src_len - 1) as f32);
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(src_len - 1);
        let f = pos - lo as f32;
        let dst = &mut out[t * head_dim..(t + 1) * head_dim];
        let a = &rel_pos[lo * head_dim..(lo + 1) * head_dim];
        let b = &rel_pos[hi * head_dim..(hi + 1) * head_dim];
        for d in 0..head_dim {
            dst[d] = a[d] * (1.0 - f) + b[d] * f;
        }
    }
    out
}

fn window_partition(x: &[f32], h: usize, w: usize, c: usize, win: usize) -> (Vec<f32>, usize, usize) {
    let hp = h.div_ceil(win) * win;
    let wp = w.div_ceil(win) * win;
    let nh = hp / win;
    let nw = wp / win;
    let mut out = vec![0.0f32; nh * nw * win * win * c];
    for wy in 0..nh {
        for wx in 0..nw {
            let win_idx = wy * nw + wx;
            for iy in 0..win {
                let sy = wy * win + iy;
                if sy >= h {
                    continue;
                }
                for ix in 0..win {
                    let sx = wx * win + ix;
                    if sx >= w {
                        continue;
                    }
                    let src_off = (sy * w + sx) * c;
                    let dst_off = ((win_idx * win + iy) * win + ix) * c;
                    out[dst_off..dst_off + c].copy_from_slice(&x[src_off..src_off + c]);
                }
            }
        }
    }
    (out, hp, wp)
}

fn window_unpartition(
    wins: &[f32],
    h: usize,
    w: usize,
    hp: usize,
    wp: usize,
    c: usize,
    win: usize,
) -> Vec<f32> {
    let nh = hp / win;
    let nw = wp / win;
    let mut out = vec![0.0f32; h * w * c];
    for wy in 0..nh {
        for wx in 0..nw {
            let win_idx = wy * nw + wx;
            for iy in 0..win {
                let sy = wy * win + iy;
                if sy >= h {
                    continue;
                }
                for ix in 0..win {
                    let sx = wx * win + ix;
                    if sx >= w {
                        continue;
                    }
                    let src_off = ((win_idx * win + iy) * win + ix) * c;
                    let dst_off = (sy * w + sx) * c;
                    out[dst_off..dst_off + c].copy_from_slice(&wins[src_off..src_off + c]);
                }
            }
        }
    }
    out
}

// ============================================================================
// Model Weights & Forward Pass
// ============================================================================

struct SamBlock {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    qkv_w: Bf16Mat,
    qkv_b: Vec<f32>,
    proj_w: Bf16Mat,
    proj_b: Vec<f32>,
    rel_pos_h: Vec<f32>,
    rel_pos_w: Vec<f32>,
    rel_len: usize,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    mlp1_w: Bf16Mat,
    mlp1_b: Vec<f32>,
    mlp2_w: Bf16Mat,
    mlp2_b: Vec<f32>,
    is_global: bool,
}

struct ClipBlock {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv_w: Bf16Mat,
    qkv_b: Vec<f32>,
    out_w: Bf16Mat,
    out_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1_w: Bf16Mat,
    fc1_b: Vec<f32>,
    fc2_w: Bf16Mat,
    fc2_b: Vec<f32>,
}

struct ExpertMlp {
    gate: Bf16Mat,
    up: Bf16Mat,
    down: Bf16Mat,
}

enum DecoderFfn {
    Dense(ExpertMlp),
    Moe {
        gate_w: Vec<f32>, // [64, 1280]
        shared: ExpertMlp,
        experts: Vec<ExpertMlp>,
    },
}

struct DecoderLayer {
    in_norm: Vec<f32>,
    q_proj: Bf16Mat,
    k_proj: Bf16Mat,
    v_proj: Bf16Mat,
    o_proj: Bf16Mat,
    post_norm: Vec<f32>,
    ffn: DecoderFfn,
}

/// Output of a native `Unlimited-SVG` trace run.
#[derive(Debug, Clone)]
pub struct UnlimitedSvgTrace {
    pub svg: String,
    pub raw_text: String,
    pub image_size: usize,
    pub vision_tokens: usize,
    pub generated_tokens: usize,
    pub vision_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
}

/// Native zero-VRAM `baidu/Unlimited-SVG` inference engine.
pub struct UnlimitedSvgEngine {
    sf: SafeTensorsFile,
    tok: ByteLevelDecoder,
    pub model_dir: PathBuf,
    n_threads: usize,
    // SAM ViT-B
    sam_patch_w: Bf16Mat,
    sam_patch_b: Vec<f32>,
    sam_pos_embed: Vec<f32>, // [64 * 64 * 768]
    sam_blocks: Vec<SamBlock>,
    sam_neck0_w: Bf16Mat, // [256, 768]
    sam_neck1_w: Vec<f32>,
    sam_neck1_b: Vec<f32>,
    sam_neck2_w: Bf16Mat, // [256, 256*9]
    sam_neck3_w: Vec<f32>,
    sam_neck3_b: Vec<f32>,
    sam_net2_w: Bf16Mat, // [512, 256*9]
    sam_net3_w: Bf16Mat, // [1024, 512*9]
    // CLIP-L
    clip_cls: Vec<f32>,
    clip_pos: Vec<f32>, // [257 * 1024]
    clip_pre_ln_w: Vec<f32>,
    clip_pre_ln_b: Vec<f32>,
    clip_blocks: Vec<ClipBlock>,
    // Projector & framing
    proj_w: Bf16Mat,
    proj_b: Vec<f32>,
    image_newline: Vec<f32>,
    view_seperator: Vec<f32>,
    // 12-layer DeepSeek-V2 MHA MoE Decoder
    embed_tokens: Bf16Mat,
    layers: Vec<DecoderLayer>,
    final_norm: Vec<f32>,
    lm_head: Bf16Mat,
}

/// Discover `Unlimited-SVG` model directory (`ASKEL_UNLIMITED_SVG` > `$HOME/models/Unlimited-SVG`
/// > `$XDG_CACHE_HOME/askel/models/Unlimited-SVG` > `$XDG_DATA_HOME/askel/models/Unlimited-SVG`).
pub fn discover_unlimited_svg_dir() -> Option<PathBuf> {
    let has_files = |d: &Path| {
        d.join("model-00001-of-000001.safetensors").is_file() && d.join("tokenizer.json").is_file()
    };
    if let Ok(v) = env::var("ASKEL_UNLIMITED_SVG") {
        let t = v.trim();
        if t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("off") {
            return None;
        }
        let p = PathBuf::from(t);
        if !t.is_empty() && has_files(&p) {
            return Some(p);
        }
    }
    if let Ok(home) = env::var("HOME") {
        let h = PathBuf::from(home);
        for cand in [
            h.join("models/Unlimited-SVG"),
            h.join(".cache/askel/models/Unlimited-SVG"),
            h.join(".local/share/askel/models/Unlimited-SVG"),
        ] {
            if has_files(&cand) {
                return Some(cand);
            }
        }
    }
    if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        let p = PathBuf::from(&xdg).join("askel/models/Unlimited-SVG");
        if has_files(&p) {
            return Some(p);
        }
    }
    if let Ok(xdg) = env::var("XDG_DATA_HOME") {
        let p = PathBuf::from(&xdg).join("askel/models/Unlimited-SVG");
        if has_files(&p) {
            return Some(p);
        }
    }
    None
}

impl UnlimitedSvgEngine {
    /// Load `Unlimited-SVG` from `model_dir` via zero-copy `mmap` (`0 MiB` GPU VRAM).
    pub fn load(model_dir: &Path, threads: usize) -> Result<Self, String> {
        let sf_path = model_dir.join("model-00001-of-000001.safetensors");
        let tok_path = model_dir.join("tokenizer.json");
        let sf = SafeTensorsFile::open(&sf_path)?;
        let tok_json = fs::read_to_string(&tok_path)
            .map_err(|e| format!("read {}: {e}", tok_path.display()))?;
        let tok = ByteLevelDecoder::from_tokenizer_json(&tok_json)?;

        let sam_patch_w = sf.bf16_matrix("model.sam_model.patch_embed.proj.weight", SAM_DIM, 3 * 16 * 16)?;
        let sam_patch_b = sf.load_f32("model.sam_model.patch_embed.proj.bias", SAM_DIM)?;
        let sam_pos_embed = sf.load_f32("model.sam_model.pos_embed", 64 * 64 * SAM_DIM)?;
        let mut sam_blocks = Vec::with_capacity(SAM_LAYERS);
        for i in 0..SAM_LAYERS {
            let is_global = SAM_GLOBAL_LAYERS.contains(&i);
            let rel_len = if is_global { 127 } else { 27 };
            let p = format!("model.sam_model.blocks.{i}");
            sam_blocks.push(SamBlock {
                norm1_w: sf.load_f32(&format!("{p}.norm1.weight"), SAM_DIM)?,
                norm1_b: sf.load_f32(&format!("{p}.norm1.bias"), SAM_DIM)?,
                qkv_w: sf.bf16_matrix(&format!("{p}.attn.qkv.weight"), SAM_DIM * 3, SAM_DIM)?,
                qkv_b: sf.load_f32(&format!("{p}.attn.qkv.bias"), SAM_DIM * 3)?,
                proj_w: sf.bf16_matrix(&format!("{p}.attn.proj.weight"), SAM_DIM, SAM_DIM)?,
                proj_b: sf.load_f32(&format!("{p}.attn.proj.bias"), SAM_DIM)?,
                rel_pos_h: sf.load_f32(&format!("{p}.attn.rel_pos_h"), rel_len * SAM_HEAD_DIM)?,
                rel_pos_w: sf.load_f32(&format!("{p}.attn.rel_pos_w"), rel_len * SAM_HEAD_DIM)?,
                rel_len,
                norm2_w: sf.load_f32(&format!("{p}.norm2.weight"), SAM_DIM)?,
                norm2_b: sf.load_f32(&format!("{p}.norm2.bias"), SAM_DIM)?,
                mlp1_w: sf.bf16_matrix(&format!("{p}.mlp.lin1.weight"), SAM_MLP_DIM, SAM_DIM)?,
                mlp1_b: sf.load_f32(&format!("{p}.mlp.lin1.bias"), SAM_MLP_DIM)?,
                mlp2_w: sf.bf16_matrix(&format!("{p}.mlp.lin2.weight"), SAM_DIM, SAM_MLP_DIM)?,
                mlp2_b: sf.load_f32(&format!("{p}.mlp.lin2.bias"), SAM_DIM)?,
                is_global,
            });
        }
        let sam_neck0_w = sf.bf16_matrix("model.sam_model.neck.0.weight", 256, SAM_DIM)?;
        let sam_neck1_w = sf.load_f32("model.sam_model.neck.1.weight", 256)?;
        let sam_neck1_b = sf.load_f32("model.sam_model.neck.1.bias", 256)?;
        let sam_neck2_w = sf.bf16_matrix("model.sam_model.neck.2.weight", 256, 256 * 9)?;
        let sam_neck3_w = sf.load_f32("model.sam_model.neck.3.weight", 256)?;
        let sam_neck3_b = sf.load_f32("model.sam_model.neck.3.bias", 256)?;
        let sam_net2_w = sf.bf16_matrix("model.sam_model.net_2.weight", 512, 256 * 9)?;
        let sam_net3_w = sf.bf16_matrix("model.sam_model.net_3.weight", 1024, 512 * 9)?;

        let clip_cls = sf.load_f32("model.vision_model.embeddings.class_embedding", CLIP_DIM)?;
        let clip_pos = sf.load_f32("model.vision_model.embeddings.position_embedding.weight", 257 * CLIP_DIM)?;
        let clip_pre_ln_w = sf.load_f32("model.vision_model.pre_layrnorm.weight", CLIP_DIM)?;
        let clip_pre_ln_b = sf.load_f32("model.vision_model.pre_layrnorm.bias", CLIP_DIM)?;
        let mut clip_blocks = Vec::with_capacity(CLIP_LAYERS);
        for i in 0..CLIP_LAYERS {
            let p = format!("model.vision_model.transformer.layers.{i}");
            clip_blocks.push(ClipBlock {
                ln1_w: sf.load_f32(&format!("{p}.layer_norm1.weight"), CLIP_DIM)?,
                ln1_b: sf.load_f32(&format!("{p}.layer_norm1.bias"), CLIP_DIM)?,
                qkv_w: sf.bf16_matrix(&format!("{p}.self_attn.qkv_proj.weight"), CLIP_DIM * 3, CLIP_DIM)?,
                qkv_b: sf.load_f32(&format!("{p}.self_attn.qkv_proj.bias"), CLIP_DIM * 3)?,
                out_w: sf.bf16_matrix(&format!("{p}.self_attn.out_proj.weight"), CLIP_DIM, CLIP_DIM)?,
                out_b: sf.load_f32(&format!("{p}.self_attn.out_proj.bias"), CLIP_DIM)?,
                ln2_w: sf.load_f32(&format!("{p}.layer_norm2.weight"), CLIP_DIM)?,
                ln2_b: sf.load_f32(&format!("{p}.layer_norm2.bias"), CLIP_DIM)?,
                fc1_w: sf.bf16_matrix(&format!("{p}.mlp.fc1.weight"), CLIP_MLP_DIM, CLIP_DIM)?,
                fc1_b: sf.load_f32(&format!("{p}.mlp.fc1.bias"), CLIP_MLP_DIM)?,
                fc2_w: sf.bf16_matrix(&format!("{p}.mlp.fc2.weight"), CLIP_DIM, CLIP_MLP_DIM)?,
                fc2_b: sf.load_f32(&format!("{p}.mlp.fc2.bias"), CLIP_DIM)?,
            });
        }

        let proj_w = sf.bf16_matrix("model.projector.layers.weight", LLM_DIM, 2048)?;
        let proj_b = sf.load_f32("model.projector.layers.bias", LLM_DIM)?;
        let image_newline = sf.load_f32("model.image_newline", LLM_DIM)?;
        let view_seperator = sf.load_f32("model.view_seperator", LLM_DIM)?;
        let embed_tokens = sf.bf16_matrix("model.embed_tokens.weight", LLM_VOCAB, LLM_DIM)?;

        let mut layers = Vec::with_capacity(LLM_LAYERS);
        for l in 0..LLM_LAYERS {
            let p = format!("model.layers.{l}");
            let ffn = if l == 0 {
                DecoderFfn::Dense(ExpertMlp {
                    gate: sf.bf16_matrix(&format!("{p}.mlp.gate_proj.weight"), LLM_DENSE_FF, LLM_DIM)?,
                    up: sf.bf16_matrix(&format!("{p}.mlp.up_proj.weight"), LLM_DENSE_FF, LLM_DIM)?,
                    down: sf.bf16_matrix(&format!("{p}.mlp.down_proj.weight"), LLM_DIM, LLM_DENSE_FF)?,
                })
            } else {
                let gate_w = sf.load_f32(&format!("{p}.mlp.gate.weight"), LLM_N_EXPERTS * LLM_DIM)?;
                let shared = ExpertMlp {
                    gate: sf.bf16_matrix(&format!("{p}.mlp.shared_experts.gate_proj.weight"), LLM_SHARED_FF, LLM_DIM)?,
                    up: sf.bf16_matrix(&format!("{p}.mlp.shared_experts.up_proj.weight"), LLM_SHARED_FF, LLM_DIM)?,
                    down: sf.bf16_matrix(&format!("{p}.mlp.shared_experts.down_proj.weight"), LLM_DIM, LLM_SHARED_FF)?,
                };
                let mut experts = Vec::with_capacity(LLM_N_EXPERTS);
                for e in 0..LLM_N_EXPERTS {
                    let ep = format!("{p}.mlp.experts.{e}");
                    experts.push(ExpertMlp {
                        gate: sf.bf16_matrix(&format!("{ep}.gate_proj.weight"), LLM_MOE_FF, LLM_DIM)?,
                        up: sf.bf16_matrix(&format!("{ep}.up_proj.weight"), LLM_MOE_FF, LLM_DIM)?,
                        down: sf.bf16_matrix(&format!("{ep}.down_proj.weight"), LLM_DIM, LLM_MOE_FF)?,
                    });
                }
                DecoderFfn::Moe {
                    gate_w,
                    shared,
                    experts,
                }
            };
            layers.push(DecoderLayer {
                in_norm: sf.load_f32(&format!("{p}.input_layernorm.weight"), LLM_DIM)?,
                q_proj: sf.bf16_matrix(&format!("{p}.self_attn.q_proj.weight"), LLM_DIM, LLM_DIM)?,
                k_proj: sf.bf16_matrix(&format!("{p}.self_attn.k_proj.weight"), LLM_DIM, LLM_DIM)?,
                v_proj: sf.bf16_matrix(&format!("{p}.self_attn.v_proj.weight"), LLM_DIM, LLM_DIM)?,
                o_proj: sf.bf16_matrix(&format!("{p}.self_attn.o_proj.weight"), LLM_DIM, LLM_DIM)?,
                post_norm: sf.load_f32(&format!("{p}.post_attention_layernorm.weight"), LLM_DIM)?,
                ffn,
            });
        }
        let final_norm = sf.load_f32("model.norm.weight", LLM_DIM)?;
        let lm_head = sf.bf16_matrix("lm_head.weight", LLM_VOCAB, LLM_DIM)?;

        let n_threads = if threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(32)
        } else {
            threads
        };

        Ok(Self {
            sf,
            tok,
            model_dir: model_dir.to_path_buf(),
            n_threads,
            sam_patch_w,
            sam_patch_b,
            sam_pos_embed,
            sam_blocks,
            sam_neck0_w,
            sam_neck1_w,
            sam_neck1_b,
            sam_neck2_w,
            sam_neck3_w,
            sam_neck3_b,
            sam_net2_w,
            sam_net3_w,
            clip_cls,
            clip_pos,
            clip_pre_ln_w,
            clip_pre_ln_b,
            clip_blocks,
            proj_w,
            proj_b,
            image_newline,
            view_seperator,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        })
    }

    fn conv3x3_hwc(
        &self,
        src: &[f32],
        h: usize,
        w: usize,
        c_in: usize,
        w_mat: Bf16Mat,
        stride: usize,
    ) -> (Vec<f32>, usize, usize) {
        let oh = h.div_ceil(stride);
        let ow = w.div_ceil(stride);
        let k_dim = c_in * 9;
        let mut im2col = vec![0.0f32; oh * ow * k_dim];
        // PyTorch Conv2d weight layout is `[C_out, C_in, 3, 3]` -> inner order is `(ci, ky, kx)`!
        for oy in 0..oh {
            for ox in 0..ow {
                let dst = &mut im2col[(oy * ow + ox) * k_dim..(oy * ow + ox + 1) * k_dim];
                let iy0 = (oy * stride) as i32 - 1;
                let ix0 = (ox * stride) as i32 - 1;
                for ky in 0..3 {
                    let sy = iy0 + ky as i32;
                    if sy < 0 || sy >= h as i32 {
                        continue;
                    }
                    for kx in 0..3 {
                        let sx = ix0 + kx as i32;
                        if sx < 0 || sx >= w as i32 {
                            continue;
                        }
                        let sp = &src[(sy as usize * w + sx as usize) * c_in
                            ..(sy as usize * w + sx as usize + 1) * c_in];
                        let k_off = ky * 3 + kx;
                        for ci in 0..c_in {
                            dst[ci * 9 + k_off] = sp[ci];
                        }
                    }
                }
            }
        }
        let mut out = vec![0.0f32; oh * ow * w_mat.out_dim];
        bf16_linear_batch(
            self.sf.raw(),
            w_mat,
            None,
            &im2col,
            oh * ow,
            &mut out,
            ActKind::None,
            self.n_threads,
        );
        (out, oh, ow)
    }

    fn run_sam_attention(
        &self,
        blk: &SamBlock,
        x: &[f32], // `[B, H, W, 768]`
        b_cnt: usize,
        h: usize,
        w: usize,
    ) -> Vec<f32> {
        let hw = h * w;
        let total_tok = b_cnt * hw;
        let mut qkv = vec![0.0f32; total_tok * SAM_DIM * 3];
        bf16_linear_batch(
            self.sf.raw(),
            blk.qkv_w,
            Some(&blk.qkv_b),
            x,
            total_tok,
            &mut qkv,
            ActKind::None,
            self.n_threads,
        );

        let rh = get_rel_pos_1d(&blk.rel_pos_h, blk.rel_len, h, SAM_HEAD_DIM);
        let rw = get_rel_pos_1d(&blk.rel_pos_w, blk.rel_len, w, SAM_HEAD_DIM);
        let scale = 1.0f32 / (SAM_HEAD_DIM as f32).sqrt();

        let mut attn_out = vec![0.0f32; total_tok * SAM_DIM];
        let out_addr = attn_out.as_mut_ptr() as usize;
        let total_jobs = b_cnt * SAM_HEADS;
        let jobs_per_worker = total_jobs.div_ceil(self.n_threads.max(1));

        std::thread::scope(|s| {
            for w_idx in 0..self.n_threads.max(1) {
                let j0 = w_idx * jobs_per_worker;
                let j1 = (j0 + jobs_per_worker).min(total_jobs);
                if j0 >= j1 {
                    continue;
                }
                let qkv_ref = &qkv;
                let rh_ref = &rh;
                let rw_ref = &rw;
                s.spawn(move || {
                    let out_base = out_addr as *mut f32;
                    let mut scores = vec![0.0f32; hw];
                    let mut rel_h_row = vec![0.0f32; h];
                    let mut rel_w_col = vec![0.0f32; w];
                    let mut acc = [0.0f32; SAM_HEAD_DIM];
                    for job in j0..j1 {
                        let b = job / SAM_HEADS;
                        let head = job % SAM_HEADS;
                        let b_off = b * hw;
                        let h_off = head * SAM_HEAD_DIM;
                        for qr in 0..h {
                            for qc in 0..w {
                                let q_idx = qr * w + qc;
                                let q_base = (b_off + q_idx) * (3 * SAM_DIM) + h_off;
                                let qv = &qkv_ref[q_base..q_base + SAM_HEAD_DIM];
                                for kr in 0..h {
                                    let r_idx = (qr as isize - kr as isize + (h as isize - 1)) as usize;
                                    let rv = &rh_ref[r_idx * SAM_HEAD_DIM..(r_idx + 1) * SAM_HEAD_DIM];
                                    let mut d = 0.0f32;
                                    for c in 0..SAM_HEAD_DIM {
                                        d += qv[c] * rv[c];
                                    }
                                    rel_h_row[kr] = d;
                                }
                                for kc in 0..w {
                                    let r_idx = (qc as isize - kc as isize + (w as isize - 1)) as usize;
                                    let rv = &rw_ref[r_idx * SAM_HEAD_DIM..(r_idx + 1) * SAM_HEAD_DIM];
                                    let mut d = 0.0f32;
                                    for c in 0..SAM_HEAD_DIM {
                                        d += qv[c] * rv[c];
                                    }
                                    rel_w_col[kc] = d;
                                }
                                let mut max_s = f32::NEG_INFINITY;
                                for kr in 0..h {
                                    let rh_v = rel_h_row[kr];
                                    let k_row_base = kr * w;
                                    for kc in 0..w {
                                        let k_idx = k_row_base + kc;
                                        let k_base = (b_off + k_idx) * (3 * SAM_DIM) + SAM_DIM + h_off;
                                        let kv = &qkv_ref[k_base..k_base + SAM_HEAD_DIM];
                                        let mut dot = 0.0f32;
                                        for c in 0..SAM_HEAD_DIM {
                                            dot += qv[c] * kv[c];
                                        }
                                        let sc = dot * scale + rh_v + rel_w_col[kc];
                                        scores[k_idx] = sc;
                                        if sc > max_s {
                                            max_s = sc;
                                        }
                                    }
                                }
                                let mut sum_e = 0.0f32;
                                for sc in &mut scores {
                                    let e = (*sc - max_s).exp();
                                    *sc = e;
                                    sum_e += e;
                                }
                                let inv_e = 1.0 / sum_e;
                                acc.fill(0.0);
                                for k_idx in 0..hw {
                                    let p = scores[k_idx] * inv_e;
                                    let v_base = (b_off + k_idx) * (3 * SAM_DIM) + 2 * SAM_DIM + h_off;
                                    let vv = &qkv_ref[v_base..v_base + SAM_HEAD_DIM];
                                    for c in 0..SAM_HEAD_DIM {
                                        acc[c] += p * vv[c];
                                    }
                                }
                                let dst_off = (b_off + q_idx) * SAM_DIM + h_off;
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        acc.as_ptr(),
                                        out_base.add(dst_off),
                                        SAM_HEAD_DIM,
                                    );
                                }
                            }
                        }
                    }
                });
            }
        });

        let mut proj = vec![0.0f32; total_tok * SAM_DIM];
        bf16_linear_batch(
            self.sf.raw(),
            blk.proj_w,
            Some(&blk.proj_b),
            &attn_out,
            total_tok,
            &mut proj,
            ActKind::None,
            self.n_threads,
        );
        proj
    }

    fn encode_vision(&self, chw: &[f32], img_size: usize) -> Vec<f32> {
        let g = img_size / 16; // 64 for 1024, 128 for 2048
        let plane = img_size * img_size;
        // 1. SAM PatchEmbed (`Conv2d(3->768, k=16, s=16)`) -> `[g*g, 768]`
        let mut patches = vec![0.0f32; g * g * 3 * 16 * 16];
        for py in 0..g {
            for px in 0..g {
                let dst = &mut patches[(py * g + px) * (3 * 256)..(py * g + px + 1) * (3 * 256)];
                for c in 0..3 {
                    let c_base = c * plane;
                    for ky in 0..16 {
                        let row = c_base + (py * 16 + ky) * img_size + px * 16;
                        let d_off = c * 256 + ky * 16;
                        dst[d_off..d_off + 16].copy_from_slice(&chw[row..row + 16]);
                    }
                }
            }
        }
        let mut x = vec![0.0f32; g * g * SAM_DIM];
        bf16_linear_batch(
            self.sf.raw(),
            self.sam_patch_w,
            Some(&self.sam_patch_b),
            &patches,
            g * g,
            &mut x,
            ActKind::None,
            self.n_threads,
        );
        let pos = interp_2d_bicubic(&self.sam_pos_embed, 64, g, SAM_DIM);
        for i in 0..x.len() {
            x[i] += pos[i];
        }

        // 2. SAM 12 Transformer blocks
        let mut normed = vec![0.0f32; g * g * SAM_DIM];
        let mut mlp_mid = vec![0.0f32; g * g * SAM_MLP_DIM];
        let mut mlp_out = vec![0.0f32; g * g * SAM_DIM];
        for blk in &self.sam_blocks {
            for t in 0..(g * g) {
                layernorm_row(
                    &x[t * SAM_DIM..(t + 1) * SAM_DIM],
                    &blk.norm1_w,
                    &blk.norm1_b,
                    1e-6,
                    &mut normed[t * SAM_DIM..(t + 1) * SAM_DIM],
                );
            }
            let attn = if blk.is_global {
                self.run_sam_attention(blk, &normed, 1, g, g)
            } else {
                let (wins, hp, wp) = window_partition(&normed, g, g, SAM_DIM, SAM_WINDOW);
                let n_win = (hp / SAM_WINDOW) * (wp / SAM_WINDOW);
                let w_out = self.run_sam_attention(blk, &wins, n_win, SAM_WINDOW, SAM_WINDOW);
                window_unpartition(&w_out, g, g, hp, wp, SAM_DIM, SAM_WINDOW)
            };
            for i in 0..x.len() {
                x[i] += attn[i];
            }
            for t in 0..(g * g) {
                layernorm_row(
                    &x[t * SAM_DIM..(t + 1) * SAM_DIM],
                    &blk.norm2_w,
                    &blk.norm2_b,
                    1e-6,
                    &mut normed[t * SAM_DIM..(t + 1) * SAM_DIM],
                );
            }
            bf16_linear_batch(
                self.sf.raw(),
                blk.mlp1_w,
                Some(&blk.mlp1_b),
                &normed,
                g * g,
                &mut mlp_mid,
                ActKind::GeluExact,
                self.n_threads,
            );
            bf16_linear_batch(
                self.sf.raw(),
                blk.mlp2_w,
                Some(&blk.mlp2_b),
                &mlp_mid,
                g * g,
                &mut mlp_out,
                ActKind::None,
                self.n_threads,
            );
            for i in 0..x.len() {
                x[i] += mlp_out[i];
            }
        }

        // 3. SAM neck + net_2 + net_3 -> `[s, s, 1024]` (`s = g / 4`)
        let mut n0 = vec![0.0f32; g * g * 256];
        bf16_linear_batch(
            self.sf.raw(),
            self.sam_neck0_w,
            None,
            &x,
            g * g,
            &mut n0,
            ActKind::None,
            self.n_threads,
        );
        let mut n1 = vec![0.0f32; g * g * 256];
        for t in 0..(g * g) {
            layernorm_row(
                &n0[t * 256..(t + 1) * 256],
                &self.sam_neck1_w,
                &self.sam_neck1_b,
                1e-6,
                &mut n1[t * 256..(t + 1) * 256],
            );
        }
        let (n2, _, _) = self.conv3x3_hwc(&n1, g, g, 256, self.sam_neck2_w, 1);
        let mut n3 = vec![0.0f32; g * g * 256];
        for t in 0..(g * g) {
            layernorm_row(
                &n2[t * 256..(t + 1) * 256],
                &self.sam_neck3_w,
                &self.sam_neck3_b,
                1e-6,
                &mut n3[t * 256..(t + 1) * 256],
            );
        }
        let (x2, h2, w2) = self.conv3x3_hwc(&n3, g, g, 256, self.sam_net2_w, 2);
        let (sam_out, s_h, s_w) = self.conv3x3_hwc(&x2, h2, w2, 512, self.sam_net3_w, 2);
        let n_spatial = s_h * s_w;

        // 4. CLIP-L (`cls` + `sam_out` + bicubic `clip_pos` -> `pre_layrnorm` -> 24 blocks)
        let seq = n_spatial + 1;
        let mut clip_x = Vec::with_capacity(seq * CLIP_DIM);
        clip_x.extend_from_slice(&self.clip_cls);
        clip_x.extend_from_slice(&sam_out);
        let clip_pos_spatial = interp_2d_bicubic(&self.clip_pos[CLIP_DIM..], 16, s_h, CLIP_DIM);
        for d in 0..CLIP_DIM {
            clip_x[d] += self.clip_pos[d];
        }
        for i in 0..clip_pos_spatial.len() {
            clip_x[CLIP_DIM + i] += clip_pos_spatial[i];
        }
        let mut clip_norm = vec![0.0f32; seq * CLIP_DIM];
        for t in 0..seq {
            layernorm_row(
                &clip_x[t * CLIP_DIM..(t + 1) * CLIP_DIM],
                &self.clip_pre_ln_w,
                &self.clip_pre_ln_b,
                1e-5,
                &mut clip_norm[t * CLIP_DIM..(t + 1) * CLIP_DIM],
            );
        }
        clip_x = clip_norm;

        let mut ln_buf = vec![0.0f32; seq * CLIP_DIM];
        let mut qkv = vec![0.0f32; seq * 3 * CLIP_DIM];
        let mut attn_out = vec![0.0f32; seq * CLIP_DIM];
        let mut proj_out = vec![0.0f32; seq * CLIP_DIM];
        let mut fc1_out = vec![0.0f32; seq * CLIP_MLP_DIM];
        let scale_c = 1.0f32 / (CLIP_HEAD_DIM as f32).sqrt();

        for blk in &self.clip_blocks {
            for t in 0..seq {
                layernorm_row(
                    &clip_x[t * CLIP_DIM..(t + 1) * CLIP_DIM],
                    &blk.ln1_w,
                    &blk.ln1_b,
                    1e-5,
                    &mut ln_buf[t * CLIP_DIM..(t + 1) * CLIP_DIM],
                );
            }
            bf16_linear_batch(
                self.sf.raw(),
                blk.qkv_w,
                Some(&blk.qkv_b),
                &ln_buf,
                seq,
                &mut qkv,
                ActKind::None,
                self.n_threads,
            );
            let out_addr = attn_out.as_mut_ptr() as usize;
            let qkv_ref = &qkv;
            let h_per_w = CLIP_HEADS.div_ceil(self.n_threads.max(1));
            std::thread::scope(|s| {
                for wi in 0..self.n_threads.max(1) {
                    let h0 = wi * h_per_w;
                    let h1 = (h0 + h_per_w).min(CLIP_HEADS);
                    if h0 >= h1 {
                        continue;
                    }
                    s.spawn(move || {
                        let out_base = out_addr as *mut f32;
                        let mut sc = vec![0.0f32; seq];
                        let mut acc = [0.0f32; CLIP_HEAD_DIM];
                        for head in h0..h1 {
                            let ho = head * CLIP_HEAD_DIM;
                            for qt in 0..seq {
                                let qv = &qkv_ref[qt * 3 * CLIP_DIM + ho..qt * 3 * CLIP_DIM + ho + CLIP_HEAD_DIM];
                                let mut mx = f32::NEG_INFINITY;
                                for kt in 0..seq {
                                    let kv = &qkv_ref[kt * 3 * CLIP_DIM + CLIP_DIM + ho
                                        ..kt * 3 * CLIP_DIM + CLIP_DIM + ho + CLIP_HEAD_DIM];
                                    let mut dot = 0.0f32;
                                    for d in 0..CLIP_HEAD_DIM {
                                        dot += qv[d] * kv[d];
                                    }
                                    let v = dot * scale_c;
                                    sc[kt] = v;
                                    if v > mx {
                                        mx = v;
                                    }
                                }
                                let mut se = 0.0f32;
                                for v in &mut sc {
                                    let e = (*v - mx).exp();
                                    *v = e;
                                    se += e;
                                }
                                let inv = 1.0 / se;
                                acc.fill(0.0);
                                for kt in 0..seq {
                                    let p = sc[kt] * inv;
                                    let vv = &qkv_ref[kt * 3 * CLIP_DIM + 2 * CLIP_DIM + ho
                                        ..kt * 3 * CLIP_DIM + 2 * CLIP_DIM + ho + CLIP_HEAD_DIM];
                                    for d in 0..CLIP_HEAD_DIM {
                                        acc[d] += p * vv[d];
                                    }
                                }
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        acc.as_ptr(),
                                        out_base.add(qt * CLIP_DIM + ho),
                                        CLIP_HEAD_DIM,
                                    );
                                }
                            }
                        }
                    });
                }
            });
            bf16_linear_batch(
                self.sf.raw(),
                blk.out_w,
                Some(&blk.out_b),
                &attn_out,
                seq,
                &mut proj_out,
                ActKind::None,
                self.n_threads,
            );
            for i in 0..clip_x.len() {
                clip_x[i] += proj_out[i];
            }
            for t in 0..seq {
                layernorm_row(
                    &clip_x[t * CLIP_DIM..(t + 1) * CLIP_DIM],
                    &blk.ln2_w,
                    &blk.ln2_b,
                    1e-5,
                    &mut ln_buf[t * CLIP_DIM..(t + 1) * CLIP_DIM],
                );
            }
            bf16_linear_batch(
                self.sf.raw(),
                blk.fc1_w,
                Some(&blk.fc1_b),
                &ln_buf,
                seq,
                &mut fc1_out,
                ActKind::QuickGelu,
                self.n_threads,
            );
            bf16_linear_batch(
                self.sf.raw(),
                blk.fc2_w,
                Some(&blk.fc2_b),
                &fc1_out,
                seq,
                &mut proj_out,
                ActKind::None,
                self.n_threads,
            );
            for i in 0..clip_x.len() {
                clip_x[i] += proj_out[i];
            }
        }

        // 5. Concat `cat(clip[1:], sam_out)` -> `[n_spatial, 2048]` -> `projector` -> `[n_spatial, 1280]`
        let mut cat = vec![0.0f32; n_spatial * 2048];
        for p in 0..n_spatial {
            cat[p * 2048..p * 2048 + 1024]
                .copy_from_slice(&clip_x[(p + 1) * CLIP_DIM..(p + 2) * CLIP_DIM]);
            cat[p * 2048 + 1024..(p + 1) * 2048]
                .copy_from_slice(&sam_out[p * 1024..(p + 1) * 1024]);
        }
        let mut proj = vec![0.0f32; n_spatial * LLM_DIM];
        bf16_linear_batch(
            self.sf.raw(),
            self.proj_w,
            Some(&self.proj_b),
            &cat,
            n_spatial,
            &mut proj,
            ActKind::None,
            self.n_threads,
        );

        // 6. Append `image_newline` per row + `view_seperator` at end -> `s_h * (s_w + 1) + 1` tokens
        let mut framed = Vec::with_capacity((s_h * (s_w + 1) + 1) * LLM_DIM);
        for r in 0..s_h {
            framed.extend_from_slice(&proj[r * s_w * LLM_DIM..(r + 1) * s_w * LLM_DIM]);
            framed.extend_from_slice(&self.image_newline);
        }
        framed.extend_from_slice(&self.view_seperator);
        framed
    }

    fn embed_token_into(&self, tok_id: u32, dst: &mut [f32]) {
        let row_b = LLM_DIM * 2;
        let off = self.embed_tokens.off + (tok_id as usize) * row_b;
        let bytes = &self.sf.raw()[off..off + row_b];
        for (i, c) in bytes.chunks_exact(2).enumerate() {
            let u = u16::from_le_bytes([c[0], c[1]]);
            dst[i] = f32::from_bits((u as u32) << 16);
        }
    }

    fn run_swiglu_batch(&self, mlp: &ExpertMlp, x: &[f32], n_tok: usize, out: &mut [f32]) {
        let ff = mlp.gate.out_dim;
        let mut g = vec![0.0f32; n_tok * ff];
        let mut u = vec![0.0f32; n_tok * ff];
        bf16_linear_batch(self.sf.raw(), mlp.gate, None, x, n_tok, &mut g, ActKind::None, self.n_threads);
        bf16_linear_batch(self.sf.raw(), mlp.up, None, x, n_tok, &mut u, ActKind::None, self.n_threads);
        for i in 0..g.len() {
            g[i] = silu(g[i]) * u[i];
        }
        bf16_linear_batch(self.sf.raw(), mlp.down, None, &g, n_tok, out, ActKind::None, self.n_threads);
    }

    fn run_swiglu_vec(&self, mlp: &ExpertMlp, x: &[f32], out: &mut [f32], threads: usize) {
        let ff = mlp.gate.out_dim;
        let mut g = vec![0.0f32; ff];
        let mut u = vec![0.0f32; ff];
        bf16_linear_vec(self.sf.raw(), mlp.gate, None, x, &mut g, threads);
        bf16_linear_vec(self.sf.raw(), mlp.up, None, x, &mut u, threads);
        for i in 0..ff {
            g[i] = silu(g[i]) * u[i];
        }
        bf16_linear_vec(self.sf.raw(), mlp.down, None, &g, out, threads);
    }

    fn route_topk(gate_w: &[f32], x: &[f32]) -> [(usize, f32); LLM_TOP_K] {
        let mut logits = [0.0f32; LLM_N_EXPERTS];
        let mut mx = f32::NEG_INFINITY;
        for e in 0..LLM_N_EXPERTS {
            let row = &gate_w[e * LLM_DIM..(e + 1) * LLM_DIM];
            let mut s = 0.0f32;
            for d in 0..LLM_DIM {
                s += row[d] * x[d];
            }
            logits[e] = s;
            if s > mx {
                mx = s;
            }
        }
        let mut se = 0.0f32;
        for v in &mut logits {
            *v = (*v - mx).exp();
            se += *v;
        }
        let inv = 1.0 / se;
        let mut scored: [(usize, f32); LLM_N_EXPERTS] =
            std::array::from_fn(|e| (e, logits[e] * inv));
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        std::array::from_fn(|k| scored[k])
    }

    /// Trace an RGB image (`src_w x src_h`) into structured `<svg>...</svg>` (`0 MiB` GPU VRAM).
    ///
    /// - `image_size`: `1024` (`273` vision tokens, faster) or `2048` (`1,057` vision tokens, max detail).
    /// - `max_tokens`: generation cap (stops immediately on `EOS` or closing `</svg>`).
    pub fn trace_rgb(
        &self,
        src_w: u32,
        src_h: u32,
        rgb: &[u8],
        image_size: usize,
        max_tokens: usize,
    ) -> Result<UnlimitedSvgTrace, String> {
        let img_sz = if image_size >= 1536 { 2048 } else { 1024 };
        let t_vis = Instant::now();
        let chw = pad_and_resize_rgb(src_w, src_h, rgb, img_sz)?;
        let vis_embd = self.encode_vision(&chw, img_sz);
        let n_vis = vis_embd.len() / LLM_DIM;
        let vision_ms = t_vis.elapsed().as_secs_f64() * 1000.0;

        // Build full prompt embedding sequence: `[BOS] + vis_embd + ["ĠSVG", ":"]`
        let n_prompt = 1 + n_vis + PROMPT_SUFFIX_IDS.len();
        let mut h = vec![0.0f32; n_prompt * LLM_DIM];
        self.embed_token_into(BOS_TOKEN_ID, &mut h[0..LLM_DIM]);
        h[LLM_DIM..(1 + n_vis) * LLM_DIM].copy_from_slice(&vis_embd);
        for (i, &tid) in PROMPT_SUFFIX_IDS.iter().enumerate() {
            let off = (1 + n_vis + i) * LLM_DIM;
            self.embed_token_into(tid, &mut h[off..off + LLM_DIM]);
        }

        // KV caches: `[layer][pos * LLM_DIM]`
        let max_seq = n_prompt + max_tokens.max(1);
        let mut k_cache: Vec<Vec<f32>> = (0..LLM_LAYERS)
            .map(|_| Vec::with_capacity(max_seq * LLM_DIM))
            .collect();
        let mut v_cache: Vec<Vec<f32>> = (0..LLM_LAYERS)
            .map(|_| Vec::with_capacity(max_seq * LLM_DIM))
            .collect();

        // 1. Batched Prompt Prefill (`0..n_prompt`)
        let t_pf = Instant::now();
        let mut normed = vec![0.0f32; n_prompt * LLM_DIM];
        let mut q = vec![0.0f32; n_prompt * LLM_DIM];
        let mut k = vec![0.0f32; n_prompt * LLM_DIM];
        let mut v = vec![0.0f32; n_prompt * LLM_DIM];
        let mut attn_out = vec![0.0f32; n_prompt * LLM_DIM];
        let mut o_out = vec![0.0f32; n_prompt * LLM_DIM];
        let mut ffn_out = vec![0.0f32; n_prompt * LLM_DIM];
        let scale = 1.0f32 / (LLM_HEAD_DIM as f32).sqrt();

        for (l_idx, layer) in self.layers.iter().enumerate() {
            for t in 0..n_prompt {
                rmsnorm_row(
                    &h[t * LLM_DIM..(t + 1) * LLM_DIM],
                    &layer.in_norm,
                    LLM_RMS_EPS,
                    &mut normed[t * LLM_DIM..(t + 1) * LLM_DIM],
                );
            }
            bf16_linear_batch(self.sf.raw(), layer.q_proj, None, &normed, n_prompt, &mut q, ActKind::None, self.n_threads);
            bf16_linear_batch(self.sf.raw(), layer.k_proj, None, &normed, n_prompt, &mut k, ActKind::None, self.n_threads);
            bf16_linear_batch(self.sf.raw(), layer.v_proj, None, &normed, n_prompt, &mut v, ActKind::None, self.n_threads);

            for t in 0..n_prompt {
                for hd in 0..LLM_HEADS {
                    let off = t * LLM_DIM + hd * LLM_HEAD_DIM;
                    apply_rope_head(&mut q[off..off + LLM_HEAD_DIM], t, LLM_ROPE_THETA);
                    apply_rope_head(&mut k[off..off + LLM_HEAD_DIM], t, LLM_ROPE_THETA);
                }
            }
            k_cache[l_idx].extend_from_slice(&k);
            v_cache[l_idx].extend_from_slice(&v);

            // Causal MHA across heads in parallel
            let out_addr = attn_out.as_mut_ptr() as usize;
            let q_ref = &q;
            let k_ref = &k;
            let v_ref = &v;
            std::thread::scope(|s| {
                for hd in 0..LLM_HEADS {
                    s.spawn(move || {
                        let out_base = out_addr as *mut f32;
                        let ho = hd * LLM_HEAD_DIM;
                        let mut sc = vec![0.0f32; n_prompt];
                        let mut acc = [0.0f32; LLM_HEAD_DIM];
                        for qt in 0..n_prompt {
                            let qv = &q_ref[qt * LLM_DIM + ho..qt * LLM_DIM + ho + LLM_HEAD_DIM];
                            let mut mx = f32::NEG_INFINITY;
                            for kt in 0..=qt {
                                let kv = &k_ref[kt * LLM_DIM + ho..kt * LLM_DIM + ho + LLM_HEAD_DIM];
                                let mut dot = 0.0f32;
                                for d in 0..LLM_HEAD_DIM {
                                    dot += qv[d] * kv[d];
                                }
                                let val = dot * scale;
                                sc[kt] = val;
                                if val > mx {
                                    mx = val;
                                }
                            }
                            let mut se = 0.0f32;
                            for kt in 0..=qt {
                                let e = (sc[kt] - mx).exp();
                                sc[kt] = e;
                                se += e;
                            }
                            let inv = 1.0 / se;
                            acc.fill(0.0);
                            for kt in 0..=qt {
                                let p = sc[kt] * inv;
                                let vv = &v_ref[kt * LLM_DIM + ho..kt * LLM_DIM + ho + LLM_HEAD_DIM];
                                for d in 0..LLM_HEAD_DIM {
                                    acc[d] += p * vv[d];
                                }
                            }
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    acc.as_ptr(),
                                    out_base.add(qt * LLM_DIM + ho),
                                    LLM_HEAD_DIM,
                                );
                            }
                        }
                    });
                }
            });
            bf16_linear_batch(self.sf.raw(), layer.o_proj, None, &attn_out, n_prompt, &mut o_out, ActKind::None, self.n_threads);
            for i in 0..h.len() {
                h[i] += o_out[i];
            }

            for t in 0..n_prompt {
                rmsnorm_row(
                    &h[t * LLM_DIM..(t + 1) * LLM_DIM],
                    &layer.post_norm,
                    LLM_RMS_EPS,
                    &mut normed[t * LLM_DIM..(t + 1) * LLM_DIM],
                );
            }
            match &layer.ffn {
                DecoderFfn::Dense(mlp) => {
                    self.run_swiglu_batch(mlp, &normed, n_prompt, &mut ffn_out);
                }
                DecoderFfn::Moe {
                    gate_w,
                    shared,
                    experts,
                } => {
                    self.run_swiglu_batch(shared, &normed, n_prompt, &mut ffn_out);
                    // Group tokens by expert so each active expert weight loads once across the batch!
                    let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); LLM_N_EXPERTS];
                    for t in 0..n_prompt {
                        let tk = Self::route_topk(gate_w, &normed[t * LLM_DIM..(t + 1) * LLM_DIM]);
                        for &(eid, wt) in &tk {
                            groups[eid].push((t, wt));
                        }
                    }
                    for (eid, list) in groups.iter().enumerate() {
                        if list.is_empty() {
                            continue;
                        }
                        let m = list.len();
                        let mut x_grp = Vec::with_capacity(m * LLM_DIM);
                        for &(t, _) in list {
                            x_grp.extend_from_slice(&normed[t * LLM_DIM..(t + 1) * LLM_DIM]);
                        }
                        let mut y_grp = vec![0.0f32; m * LLM_DIM];
                        self.run_swiglu_batch(&experts[eid], &x_grp, m, &mut y_grp);
                        for (gi, &(t, wt)) in list.iter().enumerate() {
                            let dst = &mut ffn_out[t * LLM_DIM..(t + 1) * LLM_DIM];
                            let src = &y_grp[gi * LLM_DIM..(gi + 1) * LLM_DIM];
                            for d in 0..LLM_DIM {
                                dst[d] += wt * src[d];
                            }
                        }
                    }
                }
            }
            for i in 0..h.len() {
                h[i] += ffn_out[i];
            }
        }

        // First output token from last prompt position
        let mut h_cur = vec![0.0f32; LLM_DIM];
        let mut h_norm = vec![0.0f32; LLM_DIM];
        let mut logits = vec![0.0f32; LLM_VOCAB];
        rmsnorm_row(
            &h[(n_prompt - 1) * LLM_DIM..n_prompt * LLM_DIM],
            &self.final_norm,
            LLM_RMS_EPS,
            &mut h_norm,
        );
        bf16_linear_vec(self.sf.raw(), self.lm_head, None, &h_norm, &mut logits, self.n_threads);
        let mut next_tok = argmax_f32(&logits);
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        // 2. Autoregressive Decode (stops on `EOS` or `</svg>`)
        let t_dec = Instant::now();
        let mut gen_ids: Vec<u32> = Vec::with_capacity(max_tokens.min(4096));
        let mut raw_text = String::new();
        let mut q1 = vec![0.0f32; LLM_DIM];
        let mut k1 = vec![0.0f32; LLM_DIM];
        let mut v1 = vec![0.0f32; LLM_DIM];
        let mut a1 = vec![0.0f32; LLM_DIM];
        let mut o1 = vec![0.0f32; LLM_DIM];
        let mut f1 = vec![0.0f32; LLM_DIM];

        for step in 0..max_tokens {
            if next_tok == EOS_TOKEN_ID {
                break;
            }
            gen_ids.push(next_tok);
            let piece = self.tok.decode_tokens(&[next_tok]);
            raw_text.push_str(&piece);
            if raw_text.contains("</svg>") {
                break;
            }
            if step + 1 >= max_tokens {
                break;
            }

            let pos = n_prompt + step;
            self.embed_token_into(next_tok, &mut h_cur);
            for (l_idx, layer) in self.layers.iter().enumerate() {
                rmsnorm_row(&h_cur, &layer.in_norm, LLM_RMS_EPS, &mut h_norm);
                bf16_linear_vec(self.sf.raw(), layer.q_proj, None, &h_norm, &mut q1, self.n_threads);
                bf16_linear_vec(self.sf.raw(), layer.k_proj, None, &h_norm, &mut k1, self.n_threads);
                bf16_linear_vec(self.sf.raw(), layer.v_proj, None, &h_norm, &mut v1, self.n_threads);
                for hd in 0..LLM_HEADS {
                    let off = hd * LLM_HEAD_DIM;
                    apply_rope_head(&mut q1[off..off + LLM_HEAD_DIM], pos, LLM_ROPE_THETA);
                    apply_rope_head(&mut k1[off..off + LLM_HEAD_DIM], pos, LLM_ROPE_THETA);
                }
                k_cache[l_idx].extend_from_slice(&k1);
                v_cache[l_idx].extend_from_slice(&v1);

                let seq_len = pos + 1;
                let kc_ref = &k_cache[l_idx];
                let vc_ref = &v_cache[l_idx];
                let q1_ref = &q1;
                let a1_addr = a1.as_mut_ptr() as usize;
                std::thread::scope(|s| {
                    for hd in 0..LLM_HEADS {
                        s.spawn(move || {
                            let ho = hd * LLM_HEAD_DIM;
                            let qv = &q1_ref[ho..ho + LLM_HEAD_DIM];
                            let mut sc = vec![0.0f32; seq_len];
                            let mut mx = f32::NEG_INFINITY;
                            for kt in 0..seq_len {
                                let kv = &kc_ref[kt * LLM_DIM + ho..kt * LLM_DIM + ho + LLM_HEAD_DIM];
                                let mut dot = 0.0f32;
                                for d in 0..LLM_HEAD_DIM {
                                    dot += qv[d] * kv[d];
                                }
                                let val = dot * scale;
                                sc[kt] = val;
                                if val > mx {
                                    mx = val;
                                }
                            }
                            let mut se = 0.0f32;
                            for v in &mut sc {
                                *v = (*v - mx).exp();
                                se += *v;
                            }
                            let inv = 1.0 / se;
                            let mut acc = [0.0f32; LLM_HEAD_DIM];
                            for kt in 0..seq_len {
                                let p = sc[kt] * inv;
                                let vv = &vc_ref[kt * LLM_DIM + ho..kt * LLM_DIM + ho + LLM_HEAD_DIM];
                                for d in 0..LLM_HEAD_DIM {
                                    acc[d] += p * vv[d];
                                }
                            }
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    acc.as_ptr(),
                                    (a1_addr as *mut f32).add(ho),
                                    LLM_HEAD_DIM,
                                );
                            }
                        });
                    }
                });
                bf16_linear_vec(self.sf.raw(), layer.o_proj, None, &a1, &mut o1, self.n_threads);
                for d in 0..LLM_DIM {
                    h_cur[d] += o1[d];
                }

                rmsnorm_row(&h_cur, &layer.post_norm, LLM_RMS_EPS, &mut h_norm);
                match &layer.ffn {
                    DecoderFfn::Dense(mlp) => {
                        self.run_swiglu_vec(mlp, &h_norm, &mut f1, self.n_threads);
                    }
                    DecoderFfn::Moe {
                        gate_w,
                        shared,
                        experts,
                    } => {
                        let tk = Self::route_topk(gate_w, &h_norm);
                        // Evaluate shared + 6 routed experts concurrently across 7 threads!
                        let h_ref = &h_norm;
                        let mut outs = vec![vec![0.0f32; LLM_DIM]; 1 + LLM_TOP_K];
                        std::thread::scope(|s| {
                            for (slot_i, out_v) in outs.iter_mut().enumerate() {
                                let mlp_ref = if slot_i == 0 {
                                    shared
                                } else {
                                    &experts[tk[slot_i - 1].0]
                                };
                                s.spawn(move || {
                                    self.run_swiglu_vec(mlp_ref, h_ref, out_v, 1);
                                });
                            }
                        });
                        f1.copy_from_slice(&outs[0]);
                        for k_i in 0..LLM_TOP_K {
                            let wt = tk[k_i].1;
                            let ev = &outs[1 + k_i];
                            for d in 0..LLM_DIM {
                                f1[d] += wt * ev[d];
                            }
                        }
                    }
                }
                for d in 0..LLM_DIM {
                    h_cur[d] += f1[d];
                }
            }

            rmsnorm_row(&h_cur, &self.final_norm, LLM_RMS_EPS, &mut h_norm);
            bf16_linear_vec(self.sf.raw(), self.lm_head, None, &h_norm, &mut logits, self.n_threads);
            next_tok = argmax_f32(&logits);
        }

        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_s = if decode_ms > 0.0 {
            (gen_ids.len() as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let svg = extract_svg_block(&raw_text).unwrap_or_else(|| raw_text.trim().to_string());
        Ok(UnlimitedSvgTrace {
            svg,
            raw_text,
            image_size: img_sz,
            vision_tokens: n_vis,
            generated_tokens: gen_ids.len(),
            vision_ms,
            prefill_ms,
            decode_ms,
            decode_tok_s,
        })
    }

    /// Trace an image file (`.png`, `.ppm`, `.p6`) directly from bytes (`0 MiB` GPU VRAM).
    pub fn trace_image_bytes(
        &self,
        bytes: &[u8],
        image_size: usize,
        max_tokens: usize,
    ) -> Result<(u32, u32, Vec<u8>, UnlimitedSvgTrace), String> {
        let (w, h, rgb) = decode_raster_image_bytes(bytes)?;
        let tr = self.trace_rgb(w, h, &rgb, image_size, max_tokens)?;
        Ok((w, h, rgb, tr))
    }
}

/// Decode either a `PPM P6` or `PNG` raster image into `(width, height, rgb8)` with transparent
/// pixels composited over white.
pub fn decode_raster_image_bytes(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return decode_png_to_rgb(bytes);
    }
    if bytes.starts_with(b"P6") {
        let mut i = 2usize;
        let mut nums = Vec::with_capacity(3);
        while nums.len() < 3 && i < bytes.len() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'#' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == start {
                return Err("malformed PPM P6 header".into());
            }
            let v: u32 = std::str::from_utf8(&bytes[start..i])
                .map_err(|_| "bad utf8 in P6 header")?
                .parse()
                .map_err(|_| "bad integer in P6 header")?;
            nums.push(v);
        }
        if nums.len() != 3 || nums[2] != 255 {
            return Err("invalid PPM P6 dimensions or maxval != 255".into());
        }
        if i >= bytes.len() || !bytes[i].is_ascii_whitespace() {
            return Err("missing whitespace after P6 maxval".into());
        }
        i += 1;
        let (w, h) = (nums[0], nums[1]);
        let need = (w as usize) * (h as usize) * 3;
        if bytes.len() < i + need {
            return Err(format!("truncated P6 payload: {} < {need}", bytes.len() - i));
        }
        return Ok((w, h, bytes[i..i + need].to_vec()));
    }
    Err("unsupported raster format (expected PNG or Netpbm PPM P6)".into())
}

pub fn extract_svg_block(raw: &str) -> Option<String> {
    let start = raw.find("<svg")?;
    let end = raw[start..].find("</svg>")?;
    Some(raw[start..start + end + "</svg>".len()].to_string())
}

#[inline]
fn argmax_f32(v: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safetensors_header_and_bytelevel_decoder_work() {
        let hdr = r#"{"__metadata__":{"format":"pt"},"a.weight":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]}}"#;
        let map = parse_safetensors_header(hdr, 128, 256).expect("parse header");
        let tv = map.get("a.weight").expect("a.weight");
        assert_eq!(tv.off, 128);
        assert_eq!(tv.len, 16);
        assert_eq!(tv.shape, vec![2, 4]);

        let tok_json = r#"{"model":{"vocab":{"<svg":10,"ĠviewBox":11,"=\"0":12,"</svg>":13}}}"#;
        let dec = ByteLevelDecoder::from_tokenizer_json(tok_json).expect("tok");
        assert_eq!(dec.decode_tokens(&[10, 11, 12, 13]), "<svg viewBox=\"0</svg>");
    }

    #[test]
    fn pad_and_resize_centers_with_gray_padding_and_window_roundtrips() {
        // 4x2 red image -> 8x8 square should be padded top/bottom with gray (127 -> ~ -0.0039)
        let mut rgb = Vec::new();
        for _ in 0..(4 * 2) {
            rgb.extend_from_slice(&[255, 0, 0]);
        }
        let chw = pad_and_resize_rgb(4, 2, &rgb, 8).expect("pad");
        assert_eq!(chw.len(), 3 * 8 * 8);
        // Top-left corner (0,0) is gray padding (~0.0)
        assert!(chw[0].abs() < 0.02);
        // Center pixel (4,4) is red (+1, -1, -1)
        let mid = 4 * 8 + 4;
        assert!(chw[mid] > 0.9);
        assert!(chw[64 + mid] < -0.9);

        // Window partition / unpartition exact identity
        let x: Vec<f32> = (0..(16 * 16 * 4)).map(|i| i as f32).collect();
        let (wins, hp, wp) = window_partition(&x, 16, 16, 4, 14);
        let back = window_unpartition(&wins, 16, 16, hp, wp, 4, 14);
        assert_eq!(x, back);
    }

    #[test]
    fn decode_raster_handles_p6_and_extract_svg_works() {
        let mut p6 = b"P6\n# state: {}\n2 1\n255\n".to_vec();
        p6.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        let (w, h, rgb) = decode_raster_image_bytes(&p6).expect("p6");
        assert_eq!((w, h), (2, 1));
        assert_eq!(rgb, vec![10, 20, 30, 40, 50, 60]);
        assert_eq!(
            extract_svg_block("prefix <svg viewBox=\"0 0 10 10\"><rect/></svg> trailing").as_deref(),
            Some("<svg viewBox=\"0 0 10 10\"><rect/></svg>")
        );
    }
}
