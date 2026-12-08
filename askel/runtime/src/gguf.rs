//! Zero-copy `mmap`-based GGUF v3 parser and real Qwen2 byte-level BPE tokenizer.
//!
//! Supports zero-copy tensor/metadata inspection of multi-100 GiB checkpoints (such as the
//! 106 GiB `Qwen3.8-Flash-Next` hybrid SSM+Attention+MoE+MTP checkpoint) in `< 200 ms` without
//! faulting weight pages into RAM, plus direct `Q8_0`/`F32` slice views for neural inference.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};

use crate::sha256::{digest_to_hex, Sha256};

#[cfg(unix)]
const PROT_READ: i32 = 0x1;
#[cfg(unix)]
const MAP_PRIVATE: i32 = 0x02;
const MAP_FAILED: *mut u8 = usize::MAX as *mut u8;
#[cfg(unix)]
const MADV_DONTNEED: i32 = 4;

#[cfg(unix)]
unsafe extern "C" {
    fn mmap(
        addr: *mut u8,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut u8;
    fn munmap(addr: *mut u8, length: usize) -> i32;
    fn madvise(addr: *mut u8, length: usize, advice: i32) -> i32;
}

#[cfg(windows)]
const PAGE_READONLY: u32 = 0x02;
#[cfg(windows)]
const FILE_MAP_READ: u32 = 0x0004;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileMappingW(
        file: *mut core::ffi::c_void,
        attrs: *const core::ffi::c_void,
        protect: u32,
        max_hi: u32,
        max_lo: u32,
        name: *const u16,
    ) -> *mut core::ffi::c_void;
    fn MapViewOfFile(
        mapping: *mut core::ffi::c_void,
        access: u32,
        off_hi: u32,
        off_lo: u32,
        bytes: usize,
    ) -> *mut u8;
    fn UnmapViewOfFile(addr: *const core::ffi::c_void) -> i32;
    fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
}

/// GGML tensor data types defined by GGUF v3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Iq1M = 29,
    Bf16 = 30,
    Unknown = 0xFFFF,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            _ => Self::Unknown,
        }
    }

    /// `(block_elements, block_bytes)` for supported quantization & dense types.
    pub fn block_layout(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::Bf16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q8_1 => Some((32, 36)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::Q8K => Some((256, 292)),
            Self::Iq4Nl => Some((32, 18)),
            Self::I8 => Some((1, 1)),
            Self::I16 => Some((1, 2)),
            Self::I32 => Some((1, 4)),
            Self::I64 | Self::F64 => Some((1, 8)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArraySummary {
        elem_type: u32,
        len: u64,
        /// Byte range of raw array payload inside the `mmap` (zero-copy!).
        data_offset: usize,
        data_end: usize,
    },
    U32Array(Vec<u32>),
    I32Array(Vec<i32>),
    U64Array(Vec<u64>),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufValue::U8(v) => Some(v as u64),
            GgufValue::U16(v) => Some(v as u64),
            GgufValue::U32(v) => Some(v as u64),
            GgufValue::U64(v) => Some(v),
            GgufValue::I32(v) if v >= 0 => Some(v as u64),
            GgufValue::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            GgufValue::F32(v) => Some(v),
            GgufValue::F64(v) => Some(v as f32),
            GgufValue::U32(v) => Some(v as f32),
            GgufValue::U64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            GgufValue::Bool(b) => Some(b),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub raw_type: u32,
    /// Relative byte offset from `data_offset`.
    pub offset: u64,
}

impl GgufTensorInfo {
    pub fn num_elements(&self) -> u64 {
        self.dims.iter().copied().product::<u64>().max(1)
    }

    pub fn byte_size(&self) -> Option<usize> {
        let (blk_elems, blk_bytes) = self.ggml_type.block_layout()?;
        let n = self.num_elements() as usize;
        Some((n / blk_elems) * blk_bytes)
    }
}

/// Summary of a zero-copy parsed GGUF v3 file (works identically for 645 MiB and 106 GiB files).
#[derive(Debug, Clone)]
pub struct GgufHeaderSummary {
    pub version: u32,
    pub file_bytes: u64,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub architecture: String,
    pub name: String,
    pub block_count: u64,
    pub embedding_length: u64,
    pub head_count: u64,
    pub head_count_kv: u64,
    pub expert_count: u64,
    pub expert_used_count: u64,
    pub ssm_block_count: usize,
    pub kv_block_count: usize,
    pub nextn_predict_layers: u64,
    pub vocab_size: u64,
    pub header_sha256: String,
}

/// Zero-copy read-only `mmap` view over a GGUF v3 file.
pub struct GgufFile {
    base: *mut u8,
    len: usize,
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub alignment: usize,
    pub data_offset: usize,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub tensor_order: Vec<String>,
    /// Content fingerprint over the entire GGUF header + tensor manifest (fast even on 106 GiB files).
    pub header_sha256: String,
    /// Original file path if opened via [`GgufFile::open`] (enables auto-discovery of split shards).
    pub path: Option<PathBuf>,
}

// SAFETY: `GgufFile` holds an immutable `PROT_READ | MAP_PRIVATE` mapping for its entire lifetime.
unsafe impl Send for GgufFile {}
unsafe impl Sync for GgufFile {}

impl Drop for GgufFile {
    fn drop(&mut self) {
        if !self.base.is_null() && self.base != MAP_FAILED && self.len > 0 {
            #[cfg(unix)]
            unsafe {
                let _ = munmap(self.base, self.len);
            }
            #[cfg(windows)]
            unsafe {
                let _ = UnmapViewOfFile(self.base as *const core::ffi::c_void);
            }
        }
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "GGUF cursor overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "unexpected EOF in GGUF at offset {} (need {n} bytes, len {})",
                self.pos,
                self.data.len()
            ));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> Result<i8, String> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn str_owned(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        let bytes = self.take(n)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
    fn skip_str(&mut self) -> Result<(), String> {
        let n = self.u64()? as usize;
        let _ = self.take(n)?;
        Ok(())
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue, String> {
        match vtype {
            0 => Ok(GgufValue::U8(self.u8()?)),
            1 => Ok(GgufValue::I8(self.i8()?)),
            2 => Ok(GgufValue::U16(self.u16()?)),
            3 => Ok(GgufValue::I16(self.i16()?)),
            4 => Ok(GgufValue::U32(self.u32()?)),
            5 => Ok(GgufValue::I32(self.i32()?)),
            6 => Ok(GgufValue::F32(self.f32()?)),
            7 => Ok(GgufValue::Bool(self.u8()? != 0)),
            8 => Ok(GgufValue::Str(self.str_owned()?)),
            10 => Ok(GgufValue::U64(self.u64()?)),
            11 => Ok(GgufValue::I64(self.i64()?)),
            12 => Ok(GgufValue::F64(self.f64()?)),
            9 => {
                let elem_type = self.u32()?;
                let len = self.u64()?;
                let data_offset = self.pos;
                if len <= 128 && matches!(elem_type, 4 | 5 | 10) {
                    match elem_type {
                        4 => {
                            let mut v = Vec::with_capacity(len as usize);
                            for _ in 0..len {
                                v.push(self.u32()?);
                            }
                            return Ok(GgufValue::U32Array(v));
                        }
                        5 => {
                            let mut v = Vec::with_capacity(len as usize);
                            for _ in 0..len {
                                v.push(self.i32()?);
                            }
                            return Ok(GgufValue::I32Array(v));
                        }
                        10 => {
                            let mut v = Vec::with_capacity(len as usize);
                            for _ in 0..len {
                                v.push(self.u64()?);
                            }
                            return Ok(GgufValue::U64Array(v));
                        }
                        _ => unreachable!(),
                    }
                }
                // Zero-copy skip for large arrays (e.g. 151,936 tokens / merges)
                let fixed_size = match elem_type {
                    0 | 1 | 7 => Some(1usize),
                    2 | 3 => Some(2usize),
                    4 | 5 | 6 => Some(4usize),
                    10 | 11 | 12 => Some(8usize),
                    _ => None,
                };
                if let Some(es) = fixed_size {
                    let bytes = (len as usize)
                        .checked_mul(es)
                        .ok_or_else(|| "GGUF array size overflow".to_string())?;
                    let _ = self.take(bytes)?;
                } else if elem_type == 8 {
                    for _ in 0..len {
                        self.skip_str()?;
                    }
                } else {
                    for _ in 0..len {
                        let _ = self.read_value(elem_type)?;
                    }
                }
                let data_end = self.pos;
                Ok(GgufValue::ArraySummary {
                    elem_type,
                    len,
                    data_offset,
                    data_end,
                })
            }
            other => Err(format!("unsupported GGUF value type {other}")),
        }
    }
}

impl GgufFile {
    /// Open and parse a GGUF v3 file via read-only `mmap` (zero weight copy; safe on 106 GiB files).
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("failed to open GGUF {}: {e}", path.display()))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("stat GGUF {} failed: {e}", path.display()))?;
        let len = meta.len() as usize;
        if len < 24 {
            return Err(format!("GGUF file {} too small ({len} B)", path.display()));
        }

        #[cfg(unix)]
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
        #[cfg(unix)]
        if base == MAP_FAILED || base.is_null() {
            return Err(format!("mmap({}, {len} B) failed", path.display()));
        }
        #[cfg(windows)]
        let base = unsafe {
            let hmap = CreateFileMappingW(
                file.as_raw_handle() as *mut core::ffi::c_void,
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if hmap.is_null() {
                return Err(format!("CreateFileMappingW({}, {len} B) failed", path.display()));
            }
            let view = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, len);
            let _ = CloseHandle(hmap);
            if view.is_null() {
                return Err(format!("MapViewOfFile({}, {len} B) failed", path.display()));
            }
            view
        };
        let data = unsafe { std::slice::from_raw_parts(base, len) };
        let mut parsed = Self::parse_slice(data, base, len);
        match &mut parsed {
            Ok(g) => g.path = Some(path.to_path_buf()),
            Err(_) => {
                #[cfg(unix)]
                unsafe {
                    let _ = munmap(base, len);
                }
                #[cfg(windows)]
                unsafe {
                    let _ = UnmapViewOfFile(base as *const core::ffi::c_void);
                }
            }
        }
        parsed
    }

    fn parse_slice(data: &[u8], base: *mut u8, len: usize) -> Result<Self, String> {
        let mut cur = Cursor::new(data);
        let magic = cur.take(4)?;
        if magic != b"GGUF" {
            return Err(format!("invalid GGUF magic: {magic:?}"));
        }
        let version = cur.u32()?;
        if version != 3 {
            return Err(format!("unsupported GGUF version {version} (expected 3)"));
        }
        let tensor_count = cur.u64()?;
        let kv_count = cur.u64()?;

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = cur.str_owned()?;
            let vtype = cur.u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let tensor_dir_start = cur.pos;
        let mut tensors = HashMap::with_capacity(tensor_count as usize);
        let mut tensor_order = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = cur.str_owned()?;
            let n_dims = cur.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.u64()?);
            }
            let raw_type = cur.u32()?;
            let offset = cur.u64()?;
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    ggml_type: GgmlType::from_u32(raw_type),
                    raw_type,
                    offset,
                },
            );
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .unwrap_or(32) as usize;
        let header_end = cur.pos;
        let data_offset = (header_end + alignment - 1) & !(alignment - 1);

        // Deterministic checkpoint identity hash over GGUF preamble, tensor manifest directory,
        // architecture/name metadata, and file length (< 5 ms even on 106 GiB checkpoints).
        let mut h = Sha256::new();
        h.update(&data[..24]);
        h.update(&(len as u64).to_le_bytes());
        h.update(&(data_offset as u64).to_le_bytes());
        if let Some(arch) = metadata.get("general.architecture").and_then(GgufValue::as_str) {
            h.update(arch.as_bytes());
        }
        if let Some(nm) = metadata.get("general.name").and_then(GgufValue::as_str) {
            h.update(nm.as_bytes());
        }
        h.update(&data[tensor_dir_start..header_end]);
        let header_sha256 = digest_to_hex(&h.finalize());

        Ok(Self {
            base,
            len,
            version,
            tensor_count,
            kv_count,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_order,
            header_sha256,
            path: None,
        })
    }

    pub fn raw_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.base, self.len) }
    }

    /// Advise the Linux kernel (`MADV_DONTNEED`) to release private read-only page-table mappings
    /// for `[off..off+len]` inside this `mmap` so streaming through a `106 GiB` checkpoint stays
    /// far below a `16 GiB` cgroup `MemoryMax` cap.
    pub fn evict_range(&self, off: usize, len: usize) {
        #[cfg(unix)]
        {
            const PAGE: usize = 4096;
            let end = off.saturating_add(len).min(self.len);
            let aligned_start = (off + PAGE - 1) & !(PAGE - 1);
            let aligned_end = end & !(PAGE - 1);
            if aligned_end > aligned_start {
                unsafe {
                    let _ = madvise(
                        self.base.add(aligned_start),
                        aligned_end - aligned_start,
                        MADV_DONTNEED,
                    );
                }
            }
        }
        #[cfg(not(unix))]
        let _ = (off, len);
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&GgufTensorInfo, &[u8]), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}' in GGUF"))?;
        let byte_size = info
            .byte_size()
            .ok_or_else(|| format!("unknown layout for tensor '{name}' ({:?})", info.ggml_type))?;
        let start = self
            .data_offset
            .checked_add(info.offset as usize)
            .ok_or_else(|| format!("tensor '{name}' offset overflow"))?;
        let end = start
            .checked_add(byte_size)
            .ok_or_else(|| format!("tensor '{name}' end overflow"))?;
        let all = self.raw_bytes();
        if end > all.len() {
            return Err(format!(
                "tensor '{name}' slice {start}..{end} out of bounds (len {})",
                all.len()
            ));
        }
        Ok((info, &all[start..end]))
    }

    /// Extract a string array (such as `tokenizer.ggml.tokens` or `tokenizer.ggml.merges`) on demand.
    pub fn read_string_array(&self, key: &str) -> Result<Vec<String>, String> {
        let Some(GgufValue::ArraySummary {
            elem_type: 8,
            len,
            data_offset,
            data_end,
        }) = self.metadata.get(key)
        else {
            return Err(format!("metadata key '{key}' is not a string array"));
        };
        let slice = &self.raw_bytes()[*data_offset..*data_end];
        let mut cur = Cursor::new(slice);
        let mut out = Vec::with_capacity(*len as usize);
        for _ in 0..*len {
            out.push(cur.str_owned()?);
        }
        Ok(out)
    }

    /// Extract an `i32` array (such as `tokenizer.ggml.token_type`) on demand.
    pub fn read_i32_array(&self, key: &str) -> Result<Vec<i32>, String> {
        match self.metadata.get(key) {
            Some(GgufValue::I32Array(v)) => Ok(v.clone()),
            Some(GgufValue::ArraySummary {
                elem_type: 5,
                len,
                data_offset,
                data_end,
            }) => {
                let slice = &self.raw_bytes()[*data_offset..*data_end];
                let mut cur = Cursor::new(slice);
                let mut out = Vec::with_capacity(*len as usize);
                for _ in 0..*len {
                    out.push(cur.i32()?);
                }
                Ok(out)
            }
            _ => Err(format!("metadata key '{key}' is not an i32 array")),
        }
    }

    pub fn summary(&self) -> GgufHeaderSummary {
        let arch = self
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("unknown")
            .to_string();
        let get_u64 = |suffix: &str| -> u64 {
            self.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(GgufValue::as_u64)
                .unwrap_or(0)
        };
        let name = self
            .metadata
            .get("general.name")
            .and_then(GgufValue::as_str)
            .unwrap_or("unnamed")
            .to_string();
        let block_count = get_u64("block_count");
        let embedding_length = get_u64("embedding_length");
        let head_count = get_u64("attention.head_count");
        let head_count_kv = get_u64("attention.head_count_kv");
        let expert_count = get_u64("expert_count");
        let expert_used_count = get_u64("expert_used_count");
        let nextn_predict_layers = get_u64("nextn_predict_layers");
        let vocab_size = match self.metadata.get("tokenizer.ggml.tokens") {
            Some(GgufValue::ArraySummary { len, .. }) => *len,
            _ => 0,
        };

        // Count SSM vs full-attention KV blocks from tensor names / compress_ratios
        let mut ssm_blocks = std::collections::BTreeSet::new();
        let mut attn_blocks = std::collections::BTreeSet::new();
        for tname in &self.tensor_order {
            if let Some(rest) = tname.strip_prefix("blk.") {
                if let Some((b_str, tail)) = rest.split_once('.') {
                    if let Ok(b) = b_str.parse::<usize>() {
                        if tail.contains("ssm") {
                            ssm_blocks.insert(b);
                        } else if tail.starts_with("attn_q") || tail.starts_with("attn_k") {
                            attn_blocks.insert(b);
                        }
                    }
                }
            }
        }
        let ssm_block_count = ssm_blocks.len();
        // For hybrid architectures (like qwen4exp), full-attention KV layers are non-SSM blocks
        // excluding MTP layers (and matching attention.compress_ratios > 0 when present).
        let kv_block_count = if let Some(GgufValue::U32Array(ratios)) =
            self.metadata.get(&format!("{arch}.attention.compress_ratios"))
        {
            ratios.iter().filter(|&&r| r > 0).count()
        } else if ssm_block_count > 0 {
            (block_count as usize)
                .saturating_sub(ssm_block_count)
                .saturating_sub(nextn_predict_layers as usize)
        } else {
            attn_blocks.len()
        };

        GgufHeaderSummary {
            version: self.version,
            file_bytes: self.len as u64,
            tensor_count: self.tensor_count,
            kv_count: self.kv_count,
            architecture: arch,
            name,
            block_count,
            embedding_length,
            head_count,
            head_count_kv,
            expert_count,
            expert_used_count,
            ssm_block_count,
            kv_block_count,
            nextn_predict_layers,
            vocab_size,
            header_sha256: self.header_sha256.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Real 151,936-Token Qwen2 Byte-Level BPE Tokenizer (100% llama.cpp parity)
// ---------------------------------------------------------------------------
fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    let mut is_direct = [false; 256];
    for b in 33usize..=126 {
        is_direct[b] = true;
    }
    for b in 161usize..=172 {
        is_direct[b] = true;
    }
    for b in 174usize..=255 {
        is_direct[b] = true;
    }
    let mut extra = 0u32;
    for b in 0usize..256 {
        let ch = if is_direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        b2u[b] = ch;
        u2b.insert(ch, b as u8);
    }
    (b2u, u2b)
}

/// Real Qwen2 BPE tokenizer loaded directly from GGUF v3 metadata (`151,936` tokens + `151,387` merges).
pub struct QwenBpeTokenizer {
    pub tokens: Vec<String>,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
    pub add_bos: bool,
    pub ignore_merges: bool,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl QwenBpeTokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let tokens = gguf.read_string_array("tokenizer.ggml.tokens")?;
        let token_types = gguf
            .read_i32_array("tokenizer.ggml.token_type")
            .unwrap_or_else(|_| vec![1; tokens.len()]);
        let raw_merges = gguf.read_string_array("tokenizer.ggml.merges")?;

        let eos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u64)
            .unwrap_or(151645) as u32;
        let bos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(GgufValue::as_u64)
            .unwrap_or(151643) as u32;
        let add_bos = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);
        let pre_name = gguf
            .metadata
            .get("tokenizer.ggml.pre")
            .and_then(GgufValue::as_str);
        let explicit_ignore = gguf
            .metadata
            .get("tokenizer.ggml.ignore_merges")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);
        // Official Qwen4 (`llama.cpp#33626`) uses tiktoken-style `ignore_merges = true`.
        let ignore_merges = explicit_ignore || matches!(pre_name, Some("qwen4"));

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();
        for (i, tok) in tokens.iter().enumerate() {
            let id = i as u32;
            token_to_id.insert(tok.clone(), id);
            // GGUF token_type: 3 = CONTROL, 4 = USER_DEFINED (special tokens)
            let tt = token_types.get(i).copied().unwrap_or(1);
            if (tt == 3 || tt == 4) && !tok.is_empty() {
                special_tokens.push((tok.clone(), id));
            }
        }
        // Longest-first matching for special tokens
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::with_capacity(raw_merges.len());
        for (rank, line) in raw_merges.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        Ok(Self {
            tokens,
            eos_token_id,
            bos_token_id,
            add_bos,
            ignore_merges,
            token_to_id,
            merges,
            special_tokens,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Construct a minimal tokenizer directly from vocab/merges for unit testing.
    pub fn from_parts(
        tokens: Vec<String>,
        merges_list: Vec<(&str, &str)>,
        ignore_merges: bool,
    ) -> Self {
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }
        let mut merges = HashMap::with_capacity(merges_list.len());
        for (rank, (a, b)) in merges_list.into_iter().enumerate() {
            merges.insert((a.to_string(), b.to_string()), rank);
        }
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        Self {
            tokens,
            eos_token_id: 0,
            bos_token_id: 0,
            add_bos: false,
            ignore_merges,
            token_to_id,
            merges,
            special_tokens: Vec::new(),
            byte_to_char,
            char_to_byte,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn merge_count(&self) -> usize {
        self.merges.len()
    }

    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if self.add_bos {
            out.push(self.bos_token_id);
        }
        if text.is_empty() {
            return out;
        }
        if !parse_special || self.special_tokens.is_empty() {
            self.encode_ordinary(text, &mut out);
            return out;
        }

        // Partition around special tokens (`<|im_start|>`, `<|im_end|>`, etc.)
        let mut pos = 0usize;
        while pos < text.len() {
            let mut next_hit: Option<(usize, usize, u32)> = None;
            let slice = &text[pos..];
            for (st, id) in &self.special_tokens {
                if let Some(rel) = slice.find(st.as_str()) {
                    let abs = pos + rel;
                    if next_hit.map(|(p, l, _)| abs < p || (abs == p && st.len() > l)).unwrap_or(true) {
                        next_hit = Some((abs, st.len(), *id));
                    }
                }
            }
            match next_hit {
                Some((hit_pos, hit_len, id)) => {
                    if hit_pos > pos {
                        self.encode_ordinary(&text[pos..hit_pos], &mut out);
                    }
                    out.push(id);
                    pos = hit_pos + hit_len;
                }
                None => {
                    self.encode_ordinary(&text[pos..], &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        for chunk in qwen2_pretokenize(text) {
            self.bpe_chunk(chunk, out);
        }
    }

    fn bpe_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        // Official Qwen4 (`tokenizer.ggml.pre == "qwen4"`): tiktoken `ignore_merges = true`
        // emits an exact whole-piece vocab hit directly before running BPE merge ranks.
        if self.ignore_merges {
            let whole: String = chunk
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize])
                .collect();
            if let Some(&id) = self.token_to_id.get(&whole) {
                out.push(id);
                return;
            }
        }
        // Convert UTF-8 bytes into GPT-2 unicode symbols
        let mut symbols: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();

        loop {
            if symbols.len() < 2 {
                break;
            }
            let mut best: Option<(usize, usize)> = None; // (pair_index, rank)
            for i in 0..(symbols.len() - 1) {
                if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                    if best.map(|(_, br)| rank < br).unwrap_or(true) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((idx, _)) = best else {
                break;
            };
            let right = symbols.remove(idx + 1);
            symbols[idx].push_str(&right);
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                // Fallback byte-by-byte if an unseen symbol occurs
                for ch in sym.chars() {
                    let single = ch.to_string();
                    if let Some(&id) = self.token_to_id.get(&single) {
                        out.push(id);
                    }
                }
            }
        }
    }

    pub fn decode_token(&self, id: u32) -> String {
        let Some(tok) = self.tokens.get(id as usize) else {
            return String::new();
        };
        // Special/control tokens return literal text
        if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
            return tok.clone();
        }
        let mut bytes = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(tok) = self.tokens.get(id as usize) else {
                continue;
            };
            if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
                bytes.extend_from_slice(tok.as_bytes());
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Exact Qwen2 regex pre-tokenizer in pure Rust (zero regex crate dependency):
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn qwen2_pretokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut chunks = Vec::new();
    let mut i = 0usize;

    let is_letter = |c: char| c.is_alphabetic();
    let is_number = |c: char| c.is_numeric();
    let is_newline = |c: char| c == '\r' || c == '\n';
    let is_space = |c: char| c.is_whitespace();

    while i < n {
        let start_byte = chars[i].0;
        let c0 = chars[i].1;

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c0 == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1.to_ascii_lowercase();
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                let end = byte_end(&chars, i + 2, text.len());
                chunks.push(&text[start_byte..end]);
                i += 2;
                continue;
            }
            if i + 2 < n {
                let c2 = chars[i + 2].1.to_ascii_lowercase();
                if (c1 == 'r' && c2 == 'e')
                    || (c1 == 'v' && c2 == 'e')
                    || (c1 == 'l' && c2 == 'l')
                {
                    let end = byte_end(&chars, i + 3, text.len());
                    chunks.push(&text[start_byte..end]);
                    i += 3;
                    continue;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if is_letter(c0) {
            let mut j = i + 1;
            while j < n && is_letter(chars[j].1) {
                j += 1;
            }
            let end = byte_end(&chars, j, text.len());
            chunks.push(&text[start_byte..end]);
            i = j;
            continue;
        }
        if !is_newline(c0) && !is_number(c0) && i + 1 < n && is_letter(chars[i + 1].1) {
            let mut j = i + 2;
            while j < n && is_letter(chars[j].1) {
                j += 1;
            }
            let end = byte_end(&chars, j, text.len());
            chunks.push(&text[start_byte..end]);
            i = j;
            continue;
        }

        // 3. \p{N} (single digit)
        if is_number(c0) {
            let end = byte_end(&chars, i + 1, text.len());
            chunks.push(&text[start_byte..end]);
            i += 1;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        let is_punct = |c: char| !is_space(c) && !is_letter(c) && !is_number(c);
        if is_punct(c0) || (c0 == ' ' && i + 1 < n && is_punct(chars[i + 1].1)) {
            let mut j = if c0 == ' ' { i + 2 } else { i + 1 };
            while j < n && is_punct(chars[j].1) {
                j += 1;
            }
            while j < n && is_newline(chars[j].1) {
                j += 1;
            }
            let end = byte_end(&chars, j, text.len());
            chunks.push(&text[start_byte..end]);
            i = j;
            continue;
        }

        // 5. \s*[\r\n]+
        if is_space(c0) {
            let mut j = i;
            let mut last_nl: Option<usize> = None;
            while j < n && is_space(chars[j].1) {
                if is_newline(chars[j].1) {
                    last_nl = Some(j + 1);
                }
                j += 1;
            }
            if let Some(nl_end) = last_nl {
                let end = byte_end(&chars, nl_end, text.len());
                chunks.push(&text[start_byte..end]);
                i = nl_end;
                continue;
            }
            // 6. \s+(?!\S) vs 7. \s+
            // If followed by non-whitespace and there are >= 2 spaces, leave the final space for the next token
            if j < n && j > i + 1 {
                let end = byte_end(&chars, j - 1, text.len());
                chunks.push(&text[start_byte..end]);
                i = j - 1;
            } else {
                let end = byte_end(&chars, j, text.len());
                chunks.push(&text[start_byte..end]);
                i = j;
            }
            continue;
        }

        // Fallback single char
        let end = byte_end(&chars, i + 1, text.len());
        chunks.push(&text[start_byte..end]);
        i += 1;
    }
    chunks
}

#[inline]
fn byte_end(chars: &[(usize, char)], idx: usize, total_len: usize) -> usize {
    if idx < chars.len() {
        chars[idx].0
    } else {
        total_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn qwen4_ignore_merges_emits_whole_vocab_piece_directly() {
        let vocab = vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "ab".to_string(),
            "abc".to_string(),
        ];
        // Deliberately omit ("ab", "c") merge so classic BPE yields ["ab", "c"] = [3, 2],
        // whereas Qwen4 `ignore_merges = true` emits whole vocab piece ["abc"] = [4].
        let tok_classic = QwenBpeTokenizer::from_parts(vocab.clone(), vec![("a", "b")], false);
        let tok_qwen4 = QwenBpeTokenizer::from_parts(vocab, vec![("a", "b")], true);
        assert_eq!(tok_classic.encode("abc", false), vec![3, 2]);
        assert_eq!(tok_qwen4.encode("abc", false), vec![4]);
        assert_eq!(tok_qwen4.decode(&[4]), "abc");
    }

    #[test]
    fn zero_copy_gguf_v3_parses_0_5b_and_106g_qwen38_under_200ms() {
        let home = std::env::var("HOME").unwrap_or_default();
        let p05 = std::path::PathBuf::from(&home).join("models/e2e-share/qwen2.5-0.5b-instruct-q8_0.gguf");
        if !p05.is_file() {
            return;
        }
        let f05 = GgufFile::open(&p05).expect("open 0.5B GGUF");
        let s05 = f05.summary();
        assert_eq!(s05.version, 3);
        assert_eq!(s05.architecture, "qwen2");
        assert_eq!(s05.block_count, 24);
        assert_eq!(s05.embedding_length, 896);
        assert_eq!(s05.head_count, 14);
        assert_eq!(s05.head_count_kv, 2);
        assert_eq!(s05.vocab_size, 151_936);

        let tok = QwenBpeTokenizer::from_gguf(&f05).expect("load Qwen BPE");
        assert_eq!(tok.vocab_size(), 151_936);
        let prompt = r#"Pin ⌀ 6.0 mm @ 12.5 µs: {"tool":"hertz","fn":"fn main() { 42 }"}"#;
        let ids = tok.encode(prompt, false);
        assert_eq!(tok.decode(&ids), prompt);
        // Exact token-ID match verified against llama-tokenize
        assert_eq!(
            ids,
            vec![
                19861, 2858, 39834, 220, 21, 13, 15, 9465, 569, 220, 16, 17, 13, 20, 62912, 82, 25,
                5212, 14172, 3252, 71, 57937, 2198, 8822, 3252, 8822, 1887, 368, 314, 220, 19, 17,
                335, 9207
            ]
        );

        let p106 = std::path::PathBuf::from(&home)
            .join("models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf");
        if p106.is_file() {
            let t0 = Instant::now();
            let f106 = GgufFile::open(&p106).expect("open 106 GiB GGUF");
            let parse_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let s106 = f106.summary();
            assert_eq!(s106.version, 3);
            assert_eq!(s106.block_count, 49);
            assert_eq!(s106.expert_count, 512);
            assert_eq!(s106.kv_block_count, 12);
            assert_eq!(s106.ssm_block_count, 36);
            assert_eq!(s106.nextn_predict_layers, 1);
            assert!(
                parse_ms < 200.0,
                "106 GiB GGUF zero-copy header parse took {parse_ms:.1} ms (>= 200 ms)"
            );
        }
    }
}
