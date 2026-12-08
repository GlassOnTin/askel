// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Pure-Rust Vulkan 1.0 SPIR-V (`0x0723_0203`, v1.0, `0` extensions) quantized GGML GEMV shaders (`V65`).
//!
//! Evaluates `y = W * x` directly from compressed GGUF byte blocks in VRAM (`1.00×` GGUF footprint,
//! eliminating `3.5×` FP16 weight expansion on `Q4_K` and supporting `Qwen4` MoE `qwen4exp` + dense
//! `Qwen2.5`/`Qwen3` across AMD `RADV`, Intel `ANV`, Apple `MoltenVK`, and Windows `vulkan-1.dll`):
//! - `Q8_0`  (`32` elems / `34` B)
//! - `Q4_K`  (`256` elems / `144` B)
//! - `Q5_K`  (`256` elems / `176` B)
//! - `Q6_K`  (`256` elems / `210` B)
//! - `Q5_0`  (`32` elems / `22` B)
//! - `Q5_1`  (`32` elems / `24` B)
//! - `IQ4_NL` (`32` elems / `18` B, branchless register LUT)
//! - `BF16`  (`1` elem / `2` B)
//! - `F16`   (`1` elem / `2` B)
//! - `F32`   (`1` elem / `4` B)

use crate::gguf::GgmlType;
use crate::vulkan_spirv::{GEMV_WG_STRIDE_Y, GEMV_WORKGROUP_SIZE};

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_0: u32 = 0x0001_0000;

// SPIR-V 1.0 Core Opcodes (verified against `/usr/include/spirv/1.0/spirv.h`)
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_BITCAST: u16 = 124;
const OP_IADD: u16 = 128;
const OP_FADD: u16 = 129;
const OP_ISUB: u16 = 130;
const OP_FSUB: u16 = 131;
const OP_IMUL: u16 = 132;
const OP_FMUL: u16 = 133;
const OP_UDIV: u16 = 134;
const OP_SELECT: u16 = 169;
const OP_IEQUAL: u16 = 170;
const OP_INOTEQUAL: u16 = 171;
const OP_ULESS_THAN: u16 = 176;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

const CAP_SHADER: u32 = 1;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const EXEC_MODEL_GLCOMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;

const DEC_BLOCK: u32 = 2;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;

const SCOPE_WORKGROUP: u32 = 2;
const SEM_ACQ_REL_WG: u32 = 8 | 256;
const GLSL450_UNPACK_HALF2X16: u32 = 62;

/// 28-byte PushConstant block for quantized GGML GEMV shaders (layout-compatible with `GemvPushConstants`).
///
/// Write modes:
/// - `0`: `y[row] = sum`
/// - `1`: `y[row] += sum`
/// - `2`: `y[row] = sum + bias[bias_offset + row]`
/// - `3`: `y[row] += sum * f32::from_bits(bias_offset)` (weighted MoE expert accumulation)
/// - `4`: `y[row] = sum * f32::from_bits(bias_offset)` (weighted MoE expert store)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QuantGemvPushConstants {
    pub n_cols: u32,
    pub w_base_bytes: u32,
    pub x_offset: u32,
    pub y_offset: u32,
    pub bias_offset: u32,
    pub mode: u32,
    pub n_rows: u32,
}

/// Enumerated GGML quantized/dense compute shader variants (`0..10`).
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantShaderKind {
    Q8_0 = 0,
    Q4K = 1,
    Q5K = 2,
    Q6K = 3,
    Q5_0 = 4,
    Q5_1 = 5,
    Iq4Nl = 6,
    Bf16 = 7,
    F16 = 8,
    F32 = 9,
}

impl QuantShaderKind {
    pub const COUNT: usize = 10;
    pub const ALL: [Self; Self::COUNT] = [
        Self::Q8_0,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Q5_0,
        Self::Q5_1,
        Self::Iq4Nl,
        Self::Bf16,
        Self::F16,
        Self::F32,
    ];

    pub fn from_ggml_type(ty: GgmlType) -> Result<Self, String> {
        match ty {
            GgmlType::Q8_0 => Ok(Self::Q8_0),
            GgmlType::Q4K => Ok(Self::Q4K),
            GgmlType::Q5K => Ok(Self::Q5K),
            GgmlType::Q6K => Ok(Self::Q6K),
            GgmlType::Q5_0 => Ok(Self::Q5_0),
            GgmlType::Q5_1 => Ok(Self::Q5_1),
            GgmlType::Iq4Nl => Ok(Self::Iq4Nl),
            GgmlType::Bf16 => Ok(Self::Bf16),
            GgmlType::F16 => Ok(Self::F16),
            GgmlType::F32 => Ok(Self::F32),
            other => Err(format!("VulkanQuantUnsupported: {other:?}")),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Q8_0 => "gemv_q8_0",
            Self::Q4K => "gemv_q4_k",
            Self::Q5K => "gemv_q5_k",
            Self::Q6K => "gemv_q6_k",
            Self::Q5_0 => "gemv_q5_0",
            Self::Q5_1 => "gemv_q5_1",
            Self::Iq4Nl => "gemv_iq4_nl",
            Self::Bf16 => "gemv_bf16",
            Self::F16 => "gemv_f16",
            Self::F32 => "gemv_f32",
        }
    }

    pub fn block_layout(self) -> (u32, u32) {
        match self {
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Iq4Nl => (32, 18),
            Self::Bf16 => (1, 2),
            Self::F16 => (1, 2),
            Self::F32 => (1, 4),
        }
    }
}

struct QSpv {
    next_id: u32,
    cap: Vec<u32>,
    ext: Vec<u32>,
    mem: Vec<u32>,
    entry: Vec<u32>,
    exec: Vec<u32>,
    annot: Vec<u32>,
    types: Vec<u32>,
    funcs: Vec<u32>,
    u_consts: std::collections::BTreeMap<u32, u32>,
    f_consts: std::collections::BTreeMap<u32, u32>,
    ty_bool: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_f32: u32,
    ty_v2f32: u32,
    ty_ptr_uni_u32: u32,
    ty_ptr_uni_f32: u32,
    glsl_ext: u32,
    var_w: u32,
    var_x: u32,
}

impl QSpv {
    fn id(&mut self) -> u32 {
        let v = self.next_id;
        self.next_id += 1;
        v
    }

    fn op(dst: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
        let w0 = (((operands.len() + 1) as u32) << 16) | (opcode as u32);
        dst.push(w0);
        dst.extend_from_slice(operands);
    }

    fn pack_str(s: &str) -> Vec<u32> {
        let bytes = s.as_bytes();
        let wlen = (bytes.len() + 1).div_ceil(4);
        let mut words = vec![0u32; wlen];
        for (i, &b) in bytes.iter().enumerate() {
            words[i / 4] |= (b as u32) << ((i % 4) * 8);
        }
        words
    }

    fn uc(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u_consts.get(&val) {
            return id;
        }
        let id = self.id();
        Self::op(&mut self.types, OP_CONSTANT, &[self.ty_u32, id, val]);
        self.u_consts.insert(val, id);
        id
    }

    fn fc(&mut self, val: f32) -> u32 {
        let bits = val.to_bits();
        if let Some(&id) = self.f_consts.get(&bits) {
            return id;
        }
        let id = self.id();
        Self::op(&mut self.types, OP_CONSTANT, &[self.ty_f32, id, bits]);
        self.f_consts.insert(bits, id);
        id
    }

    fn bin_u(&mut self, opcode: u16, a: u32, b: u32) -> u32 {
        let r = self.id();
        Self::op(&mut self.funcs, opcode, &[self.ty_u32, r, a, b]);
        r
    }

    fn bin_f(&mut self, opcode: u16, a: u32, b: u32) -> u32 {
        let r = self.id();
        Self::op(&mut self.funcs, opcode, &[self.ty_f32, r, a, b]);
        r
    }

    fn cmp_u(&mut self, opcode: u16, a: u32, b: u32) -> u32 {
        let r = self.id();
        Self::op(&mut self.funcs, opcode, &[self.ty_bool, r, a, b]);
        r
    }

    fn sel(&mut self, ty: u32, cond: u32, t: u32, f: u32) -> u32 {
        let r = self.id();
        Self::op(&mut self.funcs, OP_SELECT, &[ty, r, cond, t, f]);
        r
    }

    fn u_to_f(&mut self, u: u32) -> u32 {
        let r = self.id();
        Self::op(&mut self.funcs, OP_CONVERT_U_TO_F, &[self.ty_f32, r, u]);
        r
    }

    /// Sign-extend low 8 bits of `byte_u32` (`0..=255`) to `f32` (`-128.0..=127.0`).
    fn i8_u32_to_f(&mut self, byte_u32: u32) -> u32 {
        let c80 = self.uc(0x80);
        let x = self.bin_u(OP_BITWISE_XOR, byte_u32, c80);
        let s_u = self.bin_u(OP_ISUB, x, c80);
        let s_i = self.id();
        Self::op(&mut self.funcs, OP_BITCAST, &[self.ty_i32, s_i, s_u]);
        let r = self.id();
        Self::op(&mut self.funcs, OP_CONVERT_S_TO_F, &[self.ty_f32, r, s_i]);
        r
    }

    fn load_w_word(&mut self, word_idx: u32) -> u32 {
        let c0 = self.uc(0);
        let p = self.id();
        Self::op(
            &mut self.funcs,
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_uni_u32, p, self.var_w, c0, word_idx],
        );
        let v = self.id();
        Self::op(&mut self.funcs, OP_LOAD, &[self.ty_u32, v, p]);
        v
    }

    /// Load a single byte (`0..=255`) at arbitrary byte offset `byte_addr` in `var_w`.
    fn load_u8(&mut self, byte_addr: u32) -> u32 {
        let c2 = self.uc(2);
        let c3 = self.uc(3);
        let c_ff = self.uc(0xFF);
        let widx = self.bin_u(OP_SHIFT_RIGHT_LOGICAL, byte_addr, c2);
        let word = self.load_w_word(widx);
        let rem = self.bin_u(OP_BITWISE_AND, byte_addr, c3);
        let sh = self.bin_u(OP_SHIFT_LEFT_LOGICAL, rem, c3);
        let shifted = self.bin_u(OP_SHIFT_RIGHT_LOGICAL, word, sh);
        self.bin_u(OP_BITWISE_AND, shifted, c_ff)
    }

    /// Load a little-endian `u16` (`0..=65535`) at an EVEN `byte_addr` (`byte_addr % 2 == 0`).
    fn load_u16_even(&mut self, byte_addr: u32) -> u32 {
        let c2 = self.uc(2);
        let c3 = self.uc(3);
        let c_ffff = self.uc(0xFFFF);
        let widx = self.bin_u(OP_SHIFT_RIGHT_LOGICAL, byte_addr, c2);
        let word = self.load_w_word(widx);
        let rem = self.bin_u(OP_BITWISE_AND, byte_addr, c2);
        let sh = self.bin_u(OP_SHIFT_LEFT_LOGICAL, rem, c3); // 0 or 16
        let shifted = self.bin_u(OP_SHIFT_RIGHT_LOGICAL, word, sh);
        self.bin_u(OP_BITWISE_AND, shifted, c_ffff)
    }

    /// Load a little-endian `u32` at an EVEN `byte_addr` (handles both `0 mod 4` and `2 mod 4`).
    fn load_u32_even(&mut self, byte_addr: u32) -> u32 {
        let c2 = self.uc(2);
        let c16 = self.uc(16);
        let lo = self.load_u16_even(byte_addr);
        let addr_hi = self.bin_u(OP_IADD, byte_addr, c2);
        let hi = self.load_u16_even(addr_hi);
        let hi_sh = self.bin_u(OP_SHIFT_LEFT_LOGICAL, hi, c16);
        self.bin_u(OP_BITWISE_OR, lo, hi_sh)
    }

    /// Load an IEEE-754 `f16` at an EVEN `byte_addr` and unpack to `f32` via `UnpackHalf2x16`.
    fn load_f16_even(&mut self, byte_addr: u32) -> u32 {
        let c0 = self.uc(0);
        let c2 = self.uc(2);
        let widx = self.bin_u(OP_SHIFT_RIGHT_LOGICAL, byte_addr, c2);
        let word = self.load_w_word(widx);
        let v2 = self.id();
        Self::op(
            &mut self.funcs,
            OP_EXT_INST,
            &[self.ty_v2f32, v2, self.glsl_ext, GLSL450_UNPACK_HALF2X16, word],
        );
        let lo = self.id();
        Self::op(&mut self.funcs, OP_COMPOSITE_EXTRACT, &[self.ty_f32, lo, v2, 0]);
        let hi = self.id();
        Self::op(&mut self.funcs, OP_COMPOSITE_EXTRACT, &[self.ty_f32, hi, v2, 1]);
        let rem2 = self.bin_u(OP_BITWISE_AND, byte_addr, c2);
        let is_hi = self.cmp_u(OP_INOTEQUAL, rem2, c0);
        self.sel(self.ty_f32, is_hi, hi, lo)
    }

    /// Load `x[idx]` (`f32`) from `var_x` (`binding = 1`).
    fn load_x(&mut self, idx: u32) -> u32 {
        let c0 = self.uc(0);
        let p = self.id();
        Self::op(
            &mut self.funcs,
            OP_ACCESS_CHAIN,
            &[self.ty_ptr_uni_f32, p, self.var_x, c0, idx],
        );
        let v = self.id();
        Self::op(&mut self.funcs, OP_LOAD, &[self.ty_f32, v, p]);
        v
    }

    /// Exact branchless `get_scale_min_k4(j, scales_at_off)` returning `(sc_f32, min_f32)` for `j in 0..7`.
    fn scale_min_k4_f32(&mut self, scales_off: u32, j: u32) -> (u32, u32) {
        let c3 = self.uc(3);
        let c4 = self.uc(4);
        let c6 = self.uc(6);
        let c15 = self.uc(15);
        let c63 = self.uc(63);

        let a_j = self.bin_u(OP_IADD, scales_off, j);
        let jp4 = self.bin_u(OP_IADD, j, c4);
        let a_jp4 = self.bin_u(OP_IADD, scales_off, jp4);
        let jm4 = self.bin_u(OP_BITWISE_AND, j, c3);
        let a_jm4 = self.bin_u(OP_IADD, scales_off, jm4);

        let s_j = self.load_u8(a_j);
        let s_jp4 = self.load_u8(a_jp4);
        let s_jm4 = self.load_u8(a_jm4);

        let d_lt4 = self.bin_u(OP_BITWISE_AND, s_j, c63);
        let m_lt4 = self.bin_u(OP_BITWISE_AND, s_jp4, c63);

        let jp4_lo = self.bin_u(OP_BITWISE_AND, s_jp4, c15);
        let jm4_hi = self.bin_u(OP_SHIFT_RIGHT_LOGICAL, s_jm4, c6);
        let jm4_sh = self.bin_u(OP_SHIFT_LEFT_LOGICAL, jm4_hi, c4);
        let d_ge4 = self.bin_u(OP_BITWISE_OR, jp4_lo, jm4_sh);

        let jp4_hi = self.bin_u(OP_SHIFT_RIGHT_LOGICAL, s_jp4, c4);
        let sj_hi = self.bin_u(OP_SHIFT_RIGHT_LOGICAL, s_j, c6);
        let sj_sh = self.bin_u(OP_SHIFT_LEFT_LOGICAL, sj_hi, c4);
        let m_ge4 = self.bin_u(OP_BITWISE_OR, jp4_hi, sj_sh);

        let is_lt4 = self.cmp_u(OP_ULESS_THAN, j, c4);
        let sc_u = self.sel(self.ty_u32, is_lt4, d_lt4, d_ge4);
        let mn_u = self.sel(self.ty_u32, is_lt4, m_lt4, m_ge4);
        let sc_f = self.u_to_f(sc_u);
        let mn_f = self.u_to_f(mn_u);
        (sc_f, mn_f)
    }

    /// Branchless register LUT for `KVALUES_IQ4NL[nib]` (`nib in 0..15`), returning `f32`.
    fn iq4nl_lut_f32(&mut self, nib: u32) -> u32 {
        // Pack 4 signed i8 entries per u32 constant:
        // [-127, -104, -83, -65], [-49, -35, -22, -10], [1, 13, 25, 38], [53, 69, 89, 113]
        const fn pack4(a: i8, b: i8, c: i8, d: i8) -> u32 {
            (a as u8 as u32)
                | ((b as u8 as u32) << 8)
                | ((c as u8 as u32) << 16)
                | ((d as u8 as u32) << 24)
        }
        let w0 = self.uc(pack4(-127, -104, -83, -65));
        let w1 = self.uc(pack4(-49, -35, -22, -10));
        let w2 = self.uc(pack4(1, 13, 25, 38));
        let w3 = self.uc(pack4(53, 69, 89, 113));

        let c0 = self.uc(0);
        let c1 = self.uc(1);
        let c2 = self.uc(2);
        let c3 = self.uc(3);
        let c_ff = self.uc(0xFF);

        let grp = self.bin_u(OP_SHIFT_RIGHT_LOGICAL, nib, c2);
        let is0 = self.cmp_u(OP_IEQUAL, grp, c0);
        let is1 = self.cmp_u(OP_IEQUAL, grp, c1);
        let is2 = self.cmp_u(OP_IEQUAL, grp, c2);
        let w23 = self.sel(self.ty_u32, is2, w2, w3);
        let w123 = self.sel(self.ty_u32, is1, w1, w23);
        let word = self.sel(self.ty_u32, is0, w0, w123);

        let rem = self.bin_u(OP_BITWISE_AND, nib, c3);
        let sh = self.bin_u(OP_SHIFT_LEFT_LOGICAL, rem, c3);
        let shifted = self.bin_u(OP_SHIFT_RIGHT_LOGICAL, word, sh);
        let byte_u = self.bin_u(OP_BITWISE_AND, shifted, c_ff);
        self.i8_u32_to_f(byte_u)
    }

    fn finish(self) -> Vec<u32> {
        let len = 5
            + self.cap.len()
            + self.ext.len()
            + self.mem.len()
            + self.entry.len()
            + self.exec.len()
            + self.annot.len()
            + self.types.len()
            + self.funcs.len();
        let mut out = Vec::with_capacity(len);
        out.push(SPIRV_MAGIC);
        out.push(SPIRV_VERSION_1_0);
        out.push(0);
        out.push(self.next_id);
        out.push(0);
        out.extend_from_slice(&self.cap);
        out.extend_from_slice(&self.ext);
        out.extend_from_slice(&self.mem);
        out.extend_from_slice(&self.entry);
        out.extend_from_slice(&self.exec);
        out.extend_from_slice(&self.annot);
        out.extend_from_slice(&self.types);
        out.extend_from_slice(&self.funcs);
        out
    }
}

/// Emit the pure Vulkan 1.0 SPIR-V binary for `kind`.
pub fn build_quant_gemv_spirv(kind: QuantShaderKind) -> Vec<u32> {
    let mut b = QSpv {
        next_id: 1,
        cap: Vec::new(),
        ext: Vec::new(),
        mem: Vec::new(),
        entry: Vec::new(),
        exec: Vec::new(),
        annot: Vec::new(),
        types: Vec::new(),
        funcs: Vec::new(),
        u_consts: std::collections::BTreeMap::new(),
        f_consts: std::collections::BTreeMap::new(),
        ty_bool: 0,
        ty_u32: 0,
        ty_i32: 0,
        ty_f32: 0,
        ty_v2f32: 0,
        ty_ptr_uni_u32: 0,
        ty_ptr_uni_f32: 0,
        glsl_ext: 0,
        var_w: 0,
        var_x: 0,
    };

    QSpv::op(&mut b.cap, OP_CAPABILITY, &[CAP_SHADER]);
    b.glsl_ext = b.id();
    let mut ext_ops = vec![b.glsl_ext];
    ext_ops.extend(QSpv::pack_str("GLSL.std.450"));
    QSpv::op(&mut b.ext, OP_EXT_INST_IMPORT, &ext_ops);
    QSpv::op(&mut b.mem, OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let ty_void = b.id();
    QSpv::op(&mut b.types, OP_TYPE_VOID, &[ty_void]);
    let ty_fn_void = b.id();
    QSpv::op(&mut b.types, OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    b.ty_bool = b.id();
    QSpv::op(&mut b.types, OP_TYPE_BOOL, &[b.ty_bool]);
    b.ty_u32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_INT, &[b.ty_u32, 32, 0]);
    b.ty_i32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_INT, &[b.ty_i32, 32, 1]);
    b.ty_f32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_FLOAT, &[b.ty_f32, 32]);
    let ty_v3u32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_VECTOR, &[ty_v3u32, b.ty_u32, 3]);
    b.ty_v2f32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_VECTOR, &[b.ty_v2f32, b.ty_f32, 2]);

    let c_u0 = b.uc(0);
    let c_u1 = b.uc(1);
    let c_u2 = b.uc(2);
    let c_u3 = b.uc(3);
    let c_u4 = b.uc(4);
    let c_u5 = b.uc(5);
    let c_u6 = b.uc(6);
    let c_u8 = b.uc(8);
    let c_u16 = b.uc(16);
    let c_u32 = b.uc(32);
    let c_u64 = b.uc(GEMV_WORKGROUP_SIZE);
    let c_wg_y_stride = b.uc(GEMV_WG_STRIDE_Y);
    let c_scope_wg = b.uc(SCOPE_WORKGROUP);
    let c_sem_wg = b.uc(SEM_ACQ_REL_WG);
    let c_f0 = b.fc(0.0);

    // BuiltIn Input variables
    let ty_ptr_in_v3u = b.id();
    QSpv::op(&mut b.types, OP_TYPE_POINTER, &[ty_ptr_in_v3u, SC_INPUT, ty_v3u32]);
    let ty_ptr_in_u32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_POINTER, &[ty_ptr_in_u32, SC_INPUT, b.ty_u32]);
    let var_wg_id = b.id();
    QSpv::op(&mut b.types, OP_VARIABLE, &[ty_ptr_in_v3u, var_wg_id, SC_INPUT]);
    let var_lid = b.id();
    QSpv::op(&mut b.types, OP_VARIABLE, &[ty_ptr_in_v3u, var_lid, SC_INPUT]);
    QSpv::op(&mut b.annot, OP_DECORATE, &[var_wg_id, DEC_BUILTIN, BUILTIN_WORKGROUP_ID]);
    QSpv::op(&mut b.annot, OP_DECORATE, &[var_lid, DEC_BUILTIN, BUILTIN_LOCAL_INVOCATION_ID]);

    // Workgroup shared float[64]
    let ty_arr_wg = b.id();
    QSpv::op(&mut b.types, OP_TYPE_ARRAY, &[ty_arr_wg, b.ty_f32, c_u64]);
    let ty_ptr_wg_arr = b.id();
    QSpv::op(&mut b.types, OP_TYPE_POINTER, &[ty_ptr_wg_arr, SC_WORKGROUP, ty_arr_wg]);
    let ty_ptr_wg_f32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_POINTER, &[ty_ptr_wg_f32, SC_WORKGROUP, b.ty_f32]);
    let var_shared = b.id();
    QSpv::op(&mut b.types, OP_VARIABLE, &[ty_ptr_wg_arr, var_shared, SC_WORKGROUP]);

    // Storage buffers (bindings 0..3)
    let ty_rta_u32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, b.ty_u32]);
    QSpv::op(&mut b.annot, OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);
    let ty_rta_f32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_RUNTIME_ARRAY, &[ty_rta_f32, b.ty_f32]);
    QSpv::op(&mut b.annot, OP_DECORATE, &[ty_rta_f32, DEC_ARRAY_STRIDE, 4]);

    let mut make_ssbo = |elem_rta: u32, binding: u32, readonly: bool| -> u32 {
        let st = b.id();
        QSpv::op(&mut b.types, OP_TYPE_STRUCT, &[st, elem_rta]);
        QSpv::op(&mut b.annot, OP_MEMBER_DECORATE, &[st, 0, DEC_OFFSET, 0]);
        QSpv::op(&mut b.annot, OP_DECORATE, &[st, DEC_BUFFER_BLOCK]);
        let ptr_st = b.id();
        QSpv::op(&mut b.types, OP_TYPE_POINTER, &[ptr_st, SC_UNIFORM, st]);
        let var = b.id();
        QSpv::op(&mut b.types, OP_VARIABLE, &[ptr_st, var, SC_UNIFORM]);
        QSpv::op(&mut b.annot, OP_DECORATE, &[var, DEC_DESCRIPTOR_SET, 0]);
        QSpv::op(&mut b.annot, OP_DECORATE, &[var, DEC_BINDING, binding]);
        if readonly {
            QSpv::op(&mut b.annot, OP_DECORATE, &[var, DEC_NON_WRITABLE]);
        }
        var
    };
    let var_w = make_ssbo(ty_rta_u32, 0, true);
    let var_x = make_ssbo(ty_rta_f32, 1, true);
    let var_y = make_ssbo(ty_rta_f32, 2, false);
    let var_bias = make_ssbo(ty_rta_f32, 3, true);
    b.var_w = var_w;
    b.var_x = var_x;

    b.ty_ptr_uni_u32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_POINTER, &[b.ty_ptr_uni_u32, SC_UNIFORM, b.ty_u32]);
    b.ty_ptr_uni_f32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_POINTER, &[b.ty_ptr_uni_f32, SC_UNIFORM, b.ty_f32]);

    // PushConstants (7 x u32 = 28 B)
    let ty_pc = b.id();
    let u32_t = b.ty_u32;
    QSpv::op(&mut b.types, OP_TYPE_STRUCT, &[ty_pc, u32_t, u32_t, u32_t, u32_t, u32_t, u32_t, u32_t]);
    for m in 0..7u32 {
        QSpv::op(&mut b.annot, OP_MEMBER_DECORATE, &[ty_pc, m, DEC_OFFSET, m * 4]);
    }
    QSpv::op(&mut b.annot, OP_DECORATE, &[ty_pc, DEC_BLOCK]);
    let ty_ptr_pc_st = b.id();
    QSpv::op(&mut b.types, OP_TYPE_POINTER, &[ty_ptr_pc_st, SC_PUSH_CONSTANT, ty_pc]);
    let ty_ptr_pc_u32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_POINTER, &[ty_ptr_pc_u32, SC_PUSH_CONSTANT, b.ty_u32]);
    let var_pc = b.id();
    QSpv::op(&mut b.types, OP_VARIABLE, &[ty_ptr_pc_st, var_pc, SC_PUSH_CONSTANT]);

    let ty_ptr_fn_u32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_POINTER, &[ty_ptr_fn_u32, SC_FUNCTION, b.ty_u32]);
    let ty_ptr_fn_f32 = b.id();
    QSpv::op(&mut b.types, OP_TYPE_POINTER, &[ty_ptr_fn_f32, SC_FUNCTION, b.ty_f32]);

    // Pre-create all integer/float constants that might be referenced inside the loop BEFORE
    // starting `fn_main`? No: in our QSpv builder, `b.types` is a separate Vec emitted BEFORE
    // `b.funcs` in `finish()`, so calling `b.uc(...)` or `b.fc(...)` at ANY point appends the
    // `OpConstant` into the global `types` section!

    let fn_main = b.id();
    let mut ep_ops = vec![EXEC_MODEL_GLCOMPUTE, fn_main];
    ep_ops.extend(QSpv::pack_str("main"));
    ep_ops.push(var_wg_id);
    ep_ops.push(var_lid);
    QSpv::op(&mut b.entry, OP_ENTRY_POINT, &ep_ops);
    QSpv::op(
        &mut b.exec,
        OP_EXECUTION_MODE,
        &[fn_main, EXEC_MODE_LOCAL_SIZE, GEMV_WORKGROUP_SIZE, 1, 1],
    );

    QSpv::op(&mut b.funcs, OP_FUNCTION, &[ty_void, fn_main, 0, ty_fn_void]);
    let lbl_entry = b.id();
    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_entry]);

    let fn_i = b.id();
    QSpv::op(&mut b.funcs, OP_VARIABLE, &[ty_ptr_fn_u32, fn_i, SC_FUNCTION]);
    let fn_acc = b.id();
    QSpv::op(&mut b.funcs, OP_VARIABLE, &[ty_ptr_fn_f32, fn_acc, SC_FUNCTION]);
    let fn_out = b.id();
    QSpv::op(&mut b.funcs, OP_VARIABLE, &[ty_ptr_fn_f32, fn_out, SC_FUNCTION]);

    // Load WorkgroupId.{x,y,z} & LocalInvocationId.x
    let mut load_in_comp = |var: u32, comp: u32| -> u32 {
        let p = b.id();
        QSpv::op(&mut b.funcs, OP_ACCESS_CHAIN, &[ty_ptr_in_u32, p, var, comp]);
        let v = b.id();
        QSpv::op(&mut b.funcs, OP_LOAD, &[b.ty_u32, v, p]);
        v
    };
    let wgx = load_in_comp(var_wg_id, c_u0);
    let wgy = load_in_comp(var_wg_id, c_u1);
    let tok_idx = load_in_comp(var_wg_id, c_u2);
    let lane = load_in_comp(var_lid, c_u0);

    let wgy_off = b.bin_u(OP_IMUL, wgy, c_wg_y_stride);
    let row = b.bin_u(OP_IADD, wgx, wgy_off);

    // Load PushConstants
    let mut load_pc = |mc: u32| -> u32 {
        let p = b.id();
        QSpv::op(&mut b.funcs, OP_ACCESS_CHAIN, &[ty_ptr_pc_u32, p, var_pc, mc]);
        let v = b.id();
        QSpv::op(&mut b.funcs, OP_LOAD, &[b.ty_u32, v, p]);
        v
    };
    let n_cols = load_pc(c_u0);
    let w_base_bytes = load_pc(c_u1);
    let x_off_0 = load_pc(c_u2);
    let y_off_0 = load_pc(c_u3);
    let bias_off = load_pc(c_u4);
    let mode = load_pc(c_u5);
    let n_rows = load_pc(c_u6);

    let x_shift = b.bin_u(OP_IMUL, tok_idx, n_cols);
    let x_base = b.bin_u(OP_IADD, x_off_0, x_shift);
    let y_shift = b.bin_u(OP_IMUL, tok_idx, n_rows);
    let y_off = b.bin_u(OP_IADD, y_off_0, y_shift);

    // Uniform guard: if (row < n_rows)
    let row_ok = b.cmp_u(OP_ULESS_THAN, row, n_rows);
    let lbl_active = b.id();
    let lbl_exit = b.id();
    QSpv::op(&mut b.funcs, OP_SELECTION_MERGE, &[lbl_exit, 0]);
    QSpv::op(&mut b.funcs, OP_BRANCH_CONDITIONAL, &[row_ok, lbl_active, lbl_exit]);

    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_active]);

    let (blk_elems_val, blk_bytes_val) = kind.block_layout();
    let c_blk_elems = b.uc(blk_elems_val);
    let c_blk_bytes = b.uc(blk_bytes_val);
    let n_blocks = if blk_elems_val == 1 {
        n_cols
    } else {
        b.bin_u(OP_UDIV, n_cols, c_blk_elems)
    };
    let row_bytes = b.bin_u(OP_IMUL, n_blocks, c_blk_bytes);
    let row_byte_delta = b.bin_u(OP_IMUL, row, row_bytes);
    let row_w_bytes = b.bin_u(OP_IADD, w_base_bytes, row_byte_delta);

    // Determine loop start, limit, and step per format family
    let (init_i, limit_i, step_i) = match kind {
        // Super-blocks (256 elems): all 64 lanes process every block `b = 0, 1, .. < n_blocks` (4 elems/lane)
        QuantShaderKind::Q4K | QuantShaderKind::Q5K | QuantShaderKind::Q6K => {
            (c_u0, n_blocks, c_u1)
        }
        // 32-elem blocks: 8 lanes per block (`sub_blk = lane >> 3`, `step = 8`)
        QuantShaderKind::Q8_0
        | QuantShaderKind::Q5_0
        | QuantShaderKind::Q5_1
        | QuantShaderKind::Iq4Nl => {
            let c3 = b.uc(3);
            let sub_blk = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, lane, c3);
            (sub_blk, n_blocks, c_u8)
        }
        // Dense scalar elements: 1 elem/lane (`i = lane, lane + 64, .. < n_cols`)
        QuantShaderKind::Bf16 | QuantShaderKind::F16 | QuantShaderKind::F32 => {
            (lane, n_cols, c_u64)
        }
    };

    QSpv::op(&mut b.funcs, OP_STORE, &[fn_i, init_i]);
    QSpv::op(&mut b.funcs, OP_STORE, &[fn_acc, c_f0]);

    let lbl_hdr = b.id();
    let lbl_body = b.id();
    let lbl_cont = b.id();
    let lbl_end = b.id();
    QSpv::op(&mut b.funcs, OP_BRANCH, &[lbl_hdr]);

    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_hdr]);
    let cur_i = b.id();
    QSpv::op(&mut b.funcs, OP_LOAD, &[b.ty_u32, cur_i, fn_i]);
    let cond = b.cmp_u(OP_ULESS_THAN, cur_i, limit_i);
    QSpv::op(&mut b.funcs, OP_LOOP_MERGE, &[lbl_end, lbl_cont, 0]);
    QSpv::op(&mut b.funcs, OP_BRANCH_CONDITIONAL, &[cond, lbl_body, lbl_end]);

    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_body]);
    let term_f32 = emit_quant_body(&mut b, kind, row_w_bytes, x_base, lane, cur_i);
    let prev_acc = b.id();
    QSpv::op(&mut b.funcs, OP_LOAD, &[b.ty_f32, prev_acc, fn_acc]);
    let next_acc = b.bin_f(OP_FADD, prev_acc, term_f32);
    QSpv::op(&mut b.funcs, OP_STORE, &[fn_acc, next_acc]);
    QSpv::op(&mut b.funcs, OP_BRANCH, &[lbl_cont]);

    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_cont]);
    let next_i = b.bin_u(OP_IADD, cur_i, step_i);
    QSpv::op(&mut b.funcs, OP_STORE, &[fn_i, next_i]);
    QSpv::op(&mut b.funcs, OP_BRANCH, &[lbl_hdr]);

    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_end]);
    let final_acc = b.id();
    QSpv::op(&mut b.funcs, OP_LOAD, &[b.ty_f32, final_acc, fn_acc]);
    let p_sh_lane = b.id();
    QSpv::op(&mut b.funcs, OP_ACCESS_CHAIN, &[ty_ptr_wg_f32, p_sh_lane, var_shared, lane]);
    QSpv::op(&mut b.funcs, OP_STORE, &[p_sh_lane, final_acc]);

    // 6-step tree reduction across 64 lanes
    for stride_c in [c_u32, c_u16, c_u8, c_u4, c_u2, c_u1] {
        QSpv::op(&mut b.funcs, OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
        let in_half = b.cmp_u(OP_ULESS_THAN, lane, stride_c);
        let lbl_then = b.id();
        let lbl_merge = b.id();
        QSpv::op(&mut b.funcs, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        QSpv::op(&mut b.funcs, OP_BRANCH_CONDITIONAL, &[in_half, lbl_then, lbl_merge]);

        QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_then]);
        let mate = b.bin_u(OP_IADD, lane, stride_c);
        let p_mate = b.id();
        QSpv::op(&mut b.funcs, OP_ACCESS_CHAIN, &[ty_ptr_wg_f32, p_mate, var_shared, mate]);
        let v_self = b.id();
        QSpv::op(&mut b.funcs, OP_LOAD, &[b.ty_f32, v_self, p_sh_lane]);
        let v_mate = b.id();
        QSpv::op(&mut b.funcs, OP_LOAD, &[b.ty_f32, v_mate, p_mate]);
        let v_sum = b.bin_f(OP_FADD, v_self, v_mate);
        QSpv::op(&mut b.funcs, OP_STORE, &[p_sh_lane, v_sum]);
        QSpv::op(&mut b.funcs, OP_BRANCH, &[lbl_merge]);

        QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_merge]);
    }

    // Lane 0 writeback supporting modes 0, 1, 2, 3, 4
    let is_lane0 = b.cmp_u(OP_IEQUAL, lane, c_u0);
    let lbl_write = b.id();
    let lbl_after_write = b.id();
    QSpv::op(&mut b.funcs, OP_SELECTION_MERGE, &[lbl_after_write, 0]);
    QSpv::op(&mut b.funcs, OP_BRANCH_CONDITIONAL, &[is_lane0, lbl_write, lbl_after_write]);

    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_write]);
    let p_sh0 = b.id();
    QSpv::op(&mut b.funcs, OP_ACCESS_CHAIN, &[ty_ptr_wg_f32, p_sh0, var_shared, c_u0]);
    let total_sum = b.id();
    QSpv::op(&mut b.funcs, OP_LOAD, &[b.ty_f32, total_sum, p_sh0]);
    QSpv::op(&mut b.funcs, OP_STORE, &[fn_out, total_sum]);

    let y_idx = b.bin_u(OP_IADD, y_off, row);
    let p_y = b.id();
    QSpv::op(&mut b.funcs, OP_ACCESS_CHAIN, &[b.ty_ptr_uni_f32, p_y, var_y, c_u0, y_idx]);

    // Mode 1: y += sum
    let is_m1 = b.cmp_u(OP_IEQUAL, mode, c_u1);
    let lbl_m1 = b.id();
    let lbl_m1_end = b.id();
    QSpv::op(&mut b.funcs, OP_SELECTION_MERGE, &[lbl_m1_end, 0]);
    QSpv::op(&mut b.funcs, OP_BRANCH_CONDITIONAL, &[is_m1, lbl_m1, lbl_m1_end]);
    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_m1]);
    let prev_y1 = b.id();
    QSpv::op(&mut b.funcs, OP_LOAD, &[b.ty_f32, prev_y1, p_y]);
    let sum_m1 = b.bin_f(OP_FADD, prev_y1, total_sum);
    QSpv::op(&mut b.funcs, OP_STORE, &[fn_out, sum_m1]);
    QSpv::op(&mut b.funcs, OP_BRANCH, &[lbl_m1_end]);
    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_m1_end]);

    // Mode 2: y = sum + bias[bias_off + row]
    let is_m2 = b.cmp_u(OP_IEQUAL, mode, c_u2);
    let lbl_m2 = b.id();
    let lbl_m2_end = b.id();
    QSpv::op(&mut b.funcs, OP_SELECTION_MERGE, &[lbl_m2_end, 0]);
    QSpv::op(&mut b.funcs, OP_BRANCH_CONDITIONAL, &[is_m2, lbl_m2, lbl_m2_end]);
    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_m2]);
    let b_idx = b.bin_u(OP_IADD, bias_off, row);
    let p_b = b.id();
    QSpv::op(&mut b.funcs, OP_ACCESS_CHAIN, &[b.ty_ptr_uni_f32, p_b, var_bias, c_u0, b_idx]);
    let bv = b.id();
    QSpv::op(&mut b.funcs, OP_LOAD, &[b.ty_f32, bv, p_b]);
    let sum_m2 = b.bin_f(OP_FADD, total_sum, bv);
    QSpv::op(&mut b.funcs, OP_STORE, &[fn_out, sum_m2]);
    QSpv::op(&mut b.funcs, OP_BRANCH, &[lbl_m2_end]);
    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_m2_end]);

    // Mode 3: y += sum * bitcast<f32>(bias_off)
    let is_m3 = b.cmp_u(OP_IEQUAL, mode, c_u3);
    let lbl_m3 = b.id();
    let lbl_m3_end = b.id();
    QSpv::op(&mut b.funcs, OP_SELECTION_MERGE, &[lbl_m3_end, 0]);
    QSpv::op(&mut b.funcs, OP_BRANCH_CONDITIONAL, &[is_m3, lbl_m3, lbl_m3_end]);
    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_m3]);
    let sc3 = b.id();
    QSpv::op(&mut b.funcs, OP_BITCAST, &[b.ty_f32, sc3, bias_off]);
    let scaled3 = b.bin_f(OP_FMUL, total_sum, sc3);
    let prev_y3 = b.id();
    QSpv::op(&mut b.funcs, OP_LOAD, &[b.ty_f32, prev_y3, p_y]);
    let sum_m3 = b.bin_f(OP_FADD, prev_y3, scaled3);
    QSpv::op(&mut b.funcs, OP_STORE, &[fn_out, sum_m3]);
    QSpv::op(&mut b.funcs, OP_BRANCH, &[lbl_m3_end]);
    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_m3_end]);

    // Mode 4: y = sum * bitcast<f32>(bias_off)
    let is_m4 = b.cmp_u(OP_IEQUAL, mode, c_u4);
    let lbl_m4 = b.id();
    let lbl_m4_end = b.id();
    QSpv::op(&mut b.funcs, OP_SELECTION_MERGE, &[lbl_m4_end, 0]);
    QSpv::op(&mut b.funcs, OP_BRANCH_CONDITIONAL, &[is_m4, lbl_m4, lbl_m4_end]);
    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_m4]);
    let sc4 = b.id();
    QSpv::op(&mut b.funcs, OP_BITCAST, &[b.ty_f32, sc4, bias_off]);
    let scaled4 = b.bin_f(OP_FMUL, total_sum, sc4);
    QSpv::op(&mut b.funcs, OP_STORE, &[fn_out, scaled4]);
    QSpv::op(&mut b.funcs, OP_BRANCH, &[lbl_m4_end]);
    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_m4_end]);

    let out_v = b.id();
    QSpv::op(&mut b.funcs, OP_LOAD, &[b.ty_f32, out_v, fn_out]);
    QSpv::op(&mut b.funcs, OP_STORE, &[p_y, out_v]);
    QSpv::op(&mut b.funcs, OP_BRANCH, &[lbl_after_write]);

    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_after_write]);
    QSpv::op(&mut b.funcs, OP_BRANCH, &[lbl_exit]);

    QSpv::op(&mut b.funcs, OP_LABEL, &[lbl_exit]);
    QSpv::op(&mut b.funcs, OP_RETURN, &[]);
    QSpv::op(&mut b.funcs, OP_FUNCTION_END, &[]);
    b.finish()
}

fn emit_quant_body(
    b: &mut QSpv,
    kind: QuantShaderKind,
    row_w_bytes: u32,
    x_base: u32,
    lane: u32,
    cur_i: u32,
) -> u32 {
    match kind {
        QuantShaderKind::F32 => {
            let c4 = b.uc(4);
            let c2 = b.uc(2);
            let boff = b.bin_u(OP_IMUL, cur_i, c4);
            let addr = b.bin_u(OP_IADD, row_w_bytes, boff);
            let widx = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, addr, c2);
            let w_u = b.load_w_word(widx);
            let w_f = b.id();
            QSpv::op(&mut b.funcs, OP_BITCAST, &[b.ty_f32, w_f, w_u]);
            let x_idx = b.bin_u(OP_IADD, x_base, cur_i);
            let x_f = b.load_x(x_idx);
            b.bin_f(OP_FMUL, w_f, x_f)
        }
        QuantShaderKind::Bf16 => {
            let c2 = b.uc(2);
            let c16 = b.uc(16);
            let boff = b.bin_u(OP_IMUL, cur_i, c2);
            let addr = b.bin_u(OP_IADD, row_w_bytes, boff);
            let u16_v = b.load_u16_even(addr);
            let u32_bits = b.bin_u(OP_SHIFT_LEFT_LOGICAL, u16_v, c16);
            let w_f = b.id();
            QSpv::op(&mut b.funcs, OP_BITCAST, &[b.ty_f32, w_f, u32_bits]);
            let x_idx = b.bin_u(OP_IADD, x_base, cur_i);
            let x_f = b.load_x(x_idx);
            b.bin_f(OP_FMUL, w_f, x_f)
        }
        QuantShaderKind::F16 => {
            let c2 = b.uc(2);
            let boff = b.bin_u(OP_IMUL, cur_i, c2);
            let addr = b.bin_u(OP_IADD, row_w_bytes, boff);
            let w_f = b.load_f16_even(addr);
            let x_idx = b.bin_u(OP_IADD, x_base, cur_i);
            let x_f = b.load_x(x_idx);
            b.bin_f(OP_FMUL, w_f, x_f)
        }
        QuantShaderKind::Q8_0 => {
            // Block `cur_i` (`34` B): `[d: f16 (2B), qs: [i8; 32]]`, `sub_lane = lane & 7` handles 4 elems
            let c1 = b.uc(1);
            let c2 = b.uc(2);
            let c3 = b.uc(3);
            let c4 = b.uc(4);
            let c7 = b.uc(7);
            let c8 = b.uc(8);
            let c32 = b.uc(32);
            let c34 = b.uc(34);
            let c_ff = b.uc(0xFF);

            let blk_off = b.bin_u(OP_IMUL, cur_i, c34);
            let blk = b.bin_u(OP_IADD, row_w_bytes, blk_off);
            let d = b.load_f16_even(blk);

            let sub = b.bin_u(OP_BITWISE_AND, lane, c7);
            let j0 = b.bin_u(OP_IMUL, sub, c4);
            let qs_base = b.bin_u(OP_IADD, blk, c2);
            let qs_addr0 = b.bin_u(OP_IADD, qs_base, j0);
            let p01 = b.load_u16_even(qs_addr0);
            let qs_addr2 = b.bin_u(OP_IADD, qs_addr0, c2);
            let p23 = b.load_u16_even(qs_addr2);

            let b0 = b.bin_u(OP_BITWISE_AND, p01, c_ff);
            let b1 = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, p01, c8);
            let b2 = b.bin_u(OP_BITWISE_AND, p23, c_ff);
            let b3 = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, p23, c8);

            let w0 = b.i8_u32_to_f(b0);
            let w1 = b.i8_u32_to_f(b1);
            let w2 = b.i8_u32_to_f(b2);
            let w3 = b.i8_u32_to_f(b3);

            let xb_off = b.bin_u(OP_IMUL, cur_i, c32);
            let xb0 = b.bin_u(OP_IADD, x_base, xb_off);
            let x_i0 = b.bin_u(OP_IADD, xb0, j0);
            let x_i1 = b.bin_u(OP_IADD, x_i0, c1);
            let x_i2 = b.bin_u(OP_IADD, x_i0, c2);
            let x_i3 = b.bin_u(OP_IADD, x_i0, c3);

            let xv0 = b.load_x(x_i0);
            let xv1 = b.load_x(x_i1);
            let xv2 = b.load_x(x_i2);
            let xv3 = b.load_x(x_i3);
            let p0 = b.bin_f(OP_FMUL, w0, xv0);
            let p1 = b.bin_f(OP_FMUL, w1, xv1);
            let p2 = b.bin_f(OP_FMUL, w2, xv2);
            let p3 = b.bin_f(OP_FMUL, w3, xv3);
            let s01 = b.bin_f(OP_FADD, p0, p1);
            let s23 = b.bin_f(OP_FADD, p2, p3);
            let s = b.bin_f(OP_FADD, s01, s23);
            b.bin_f(OP_FMUL, d, s)
        }
        QuantShaderKind::Q5_0 | QuantShaderKind::Q5_1 => {
            let is_q5_1 = kind == QuantShaderKind::Q5_1;
            let c1 = b.uc(1);
            let c2 = b.uc(2);
            let c4 = b.uc(4);
            let c6 = b.uc(6);
            let c7 = b.uc(7);
            let c8 = b.uc(8);
            let c12 = b.uc(12);
            let c15 = b.uc(0x0F);
            let c16 = b.uc(0x10);
            let c32 = b.uc(32);
            let c_ff = b.uc(0xFF);
            let c_f16 = b.fc(16.0);
            let blk_sz = b.uc(if is_q5_1 { 24 } else { 22 });

            let blk_off = b.bin_u(OP_IMUL, cur_i, blk_sz);
            let blk = b.bin_u(OP_IADD, row_w_bytes, blk_off);
            let d = b.load_f16_even(blk);
            let m_opt = if is_q5_1 {
                let m_addr = b.bin_u(OP_IADD, blk, c2);
                Some(b.load_f16_even(m_addr))
            } else {
                None
            };
            let qh_addr = b.bin_u(OP_IADD, blk, if is_q5_1 { c4 } else { c2 });
            let qh = b.load_u32_even(qh_addr);
            let qs_base = b.bin_u(OP_IADD, blk, if is_q5_1 { c8 } else { c6 });

            let sub = b.bin_u(OP_BITWISE_AND, lane, c7);
            let j0 = b.bin_u(OP_IMUL, sub, c2);
            let j1 = b.bin_u(OP_IADD, j0, c1);
            let qs_addr = b.bin_u(OP_IADD, qs_base, j0);
            let qs_pair = b.load_u16_even(qs_addr);
            let qb0 = b.bin_u(OP_BITWISE_AND, qs_pair, c_ff);
            let qb1 = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, qs_pair, c8);

            let xb_off = b.bin_u(OP_IMUL, cur_i, c32);
            let xb = b.bin_u(OP_IADD, x_base, xb_off);

            let mut eval_pair = |j: u32, qb: u32| -> (u32, u32) {
                let qh_s0 = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, qh, j);
                let qh_l0 = b.bin_u(OP_SHIFT_LEFT_LOGICAL, qh_s0, c4);
                let xh0 = b.bin_u(OP_BITWISE_AND, qh_l0, c16);

                let jp12 = b.bin_u(OP_IADD, j, c12);
                let qh_s1 = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, qh, jp12);
                let xh1 = b.bin_u(OP_BITWISE_AND, qh_s1, c16);

                let lo4 = b.bin_u(OP_BITWISE_AND, qb, c15);
                let hi4 = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, qb, c4);
                let q0_u = b.bin_u(OP_BITWISE_OR, lo4, xh0);
                let q1_u = b.bin_u(OP_BITWISE_OR, hi4, xh1);

                let mut q0_f = b.u_to_f(q0_u);
                let mut q1_f = b.u_to_f(q1_u);
                if !is_q5_1 {
                    q0_f = b.bin_f(OP_FSUB, q0_f, c_f16);
                    q1_f = b.bin_f(OP_FSUB, q1_f, c_f16);
                }

                let x0_idx = b.bin_u(OP_IADD, xb, j);
                let x1_idx = b.bin_u(OP_IADD, x0_idx, c16);
                let x0 = b.load_x(x0_idx);
                let x1 = b.load_x(x1_idx);

                let p0 = b.bin_f(OP_FMUL, q0_f, x0);
                let p1 = b.bin_f(OP_FMUL, q1_f, x1);
                let qx_p = b.bin_f(OP_FADD, p0, p1);
                let sx_p = b.bin_f(OP_FADD, x0, x1);
                (qx_p, sx_p)
            };

            let (qx0, sx0) = eval_pair(j0, qb0);
            let (qx1, sx1) = eval_pair(j1, qb1);
            let qx = b.bin_f(OP_FADD, qx0, qx1);
            let d_qx = b.bin_f(OP_FMUL, d, qx);
            if let Some(m) = m_opt {
                let sx = b.bin_f(OP_FADD, sx0, sx1);
                let m_sx = b.bin_f(OP_FMUL, m, sx);
                b.bin_f(OP_FADD, d_qx, m_sx)
            } else {
                d_qx
            }
        }
        QuantShaderKind::Iq4Nl => {
            // `[d: f16 (2B), qs: [u8; 16]]`, `sub = lane & 7` handles `j0 = sub*2, j1 = j0+1` (+16)
            let c1 = b.uc(1);
            let c2 = b.uc(2);
            let c4 = b.uc(4);
            let c7 = b.uc(7);
            let c8 = b.uc(8);
            let c15 = b.uc(0x0F);
            let c16 = b.uc(16);
            let c18 = b.uc(18);
            let c32 = b.uc(32);
            let c_ff = b.uc(0xFF);

            let blk_off = b.bin_u(OP_IMUL, cur_i, c18);
            let blk = b.bin_u(OP_IADD, row_w_bytes, blk_off);
            let d = b.load_f16_even(blk);
            let qs_base = b.bin_u(OP_IADD, blk, c2);

            let sub = b.bin_u(OP_BITWISE_AND, lane, c7);
            let j0 = b.bin_u(OP_IMUL, sub, c2);
            let j1 = b.bin_u(OP_IADD, j0, c1);
            let qs_addr = b.bin_u(OP_IADD, qs_base, j0);
            let qs_pair = b.load_u16_even(qs_addr);
            let qb0 = b.bin_u(OP_BITWISE_AND, qs_pair, c_ff);
            let qb1 = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, qs_pair, c8);

            let xb_off = b.bin_u(OP_IMUL, cur_i, c32);
            let xb = b.bin_u(OP_IADD, x_base, xb_off);

            let mut eval_iq = |j: u32, qb: u32| -> u32 {
                let lo = b.bin_u(OP_BITWISE_AND, qb, c15);
                let hi = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, qb, c4);
                let w_lo = b.iq4nl_lut_f32(lo);
                let w_hi = b.iq4nl_lut_f32(hi);
                let x0_idx = b.bin_u(OP_IADD, xb, j);
                let x1_idx = b.bin_u(OP_IADD, x0_idx, c16);
                let x0 = b.load_x(x0_idx);
                let x1 = b.load_x(x1_idx);
                let p0 = b.bin_f(OP_FMUL, w_lo, x0);
                let p1 = b.bin_f(OP_FMUL, w_hi, x1);
                b.bin_f(OP_FADD, p0, p1)
            };
            let s0 = eval_iq(j0, qb0);
            let s1 = eval_iq(j1, qb1);
            let s = b.bin_f(OP_FADD, s0, s1);
            b.bin_f(OP_FMUL, d, s)
        }
        QuantShaderKind::Q4K | QuantShaderKind::Q5K => {
            let is_q5k = kind == QuantShaderKind::Q5K;
            let c0 = b.uc(0);
            let c1 = b.uc(1);
            let c2 = b.uc(2);
            let c4 = b.uc(4);
            let c8 = b.uc(8);
            let c15 = b.uc(0x0F);
            let c16 = b.uc(16);
            let c32 = b.uc(32);
            let c48 = b.uc(48);
            let c64 = b.uc(64);
            let c256 = b.uc(256);
            let c_ff = b.uc(0xFF);
            let c_f0 = b.fc(0.0);
            let c_f16 = b.fc(16.0);
            let blk_sz = b.uc(if is_q5k { 176 } else { 144 });

            let blk_off = b.bin_u(OP_IMUL, cur_i, blk_sz);
            let blk = b.bin_u(OP_IADD, row_w_bytes, blk_off);
            let d = b.load_f16_even(blk);
            let dmin_addr = b.bin_u(OP_IADD, blk, c2);
            let dmin = b.load_f16_even(dmin_addr);
            let scales_off = b.bin_u(OP_IADD, blk, c4);

            // `lane in 0..63` -> `chunk = lane >> 4` (0..3), `sub = lane & 15` (0..15), `l0 = sub * 2`
            let chunk = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, lane, c4);
            let sub = b.bin_u(OP_BITWISE_AND, lane, c15);
            let l0 = b.bin_u(OP_IMUL, sub, c2);

            let is0 = b.bin_u(OP_IMUL, chunk, c2);
            let is1 = b.bin_u(OP_IADD, is0, c1);
            let (sc1, m1_f) = b.scale_min_k4_f32(scales_off, is0);
            let (sc2, m2_f) = b.scale_min_k4_f32(scales_off, is1);
            let d1 = b.bin_f(OP_FMUL, d, sc1);
            let m1 = b.bin_f(OP_FMUL, dmin, m1_f);
            let d2 = b.bin_f(OP_FMUL, d, sc2);
            let m2 = b.bin_f(OP_FMUL, dmin, m2_f);

            let qs_hdr = if is_q5k { c48 } else { c16 };
            let qs_base = b.bin_u(OP_IADD, blk, qs_hdr);
            let chunk_q = b.bin_u(OP_IMUL, chunk, c32);
            let q_off = b.bin_u(OP_IADD, chunk_q, l0);
            let q_addr = b.bin_u(OP_IADD, qs_base, q_off);
            let q_pair = b.load_u16_even(q_addr);
            let qb0 = b.bin_u(OP_BITWISE_AND, q_pair, c_ff);
            let qb1 = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, q_pair, c8);

            let n0_lo = b.bin_u(OP_BITWISE_AND, qb0, c15);
            let n1_lo = b.bin_u(OP_BITWISE_AND, qb1, c15);
            let n0_hi = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, qb0, c4);
            let n1_hi = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, qb1, c4);
            let mut ql0_lo = b.u_to_f(n0_lo);
            let mut ql1_lo = b.u_to_f(n1_lo);
            let mut ql0_hi = b.u_to_f(n0_hi);
            let mut ql1_hi = b.u_to_f(n1_hi);

            if is_q5k {
                let qh_base = b.bin_u(OP_IADD, blk, c16);
                let qh_addr = b.bin_u(OP_IADD, qh_base, l0);
                let qh_pair = b.load_u16_even(qh_addr);
                let qhb0 = b.bin_u(OP_BITWISE_AND, qh_pair, c_ff);
                let qhb1 = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, qh_pair, c8);

                let u1 = b.bin_u(OP_SHIFT_LEFT_LOGICAL, c1, is0);
                let u2 = b.bin_u(OP_SHIFT_LEFT_LOGICAL, c2, is0);

                let m0_lo = b.bin_u(OP_BITWISE_AND, qhb0, u1);
                let m1_lo = b.bin_u(OP_BITWISE_AND, qhb1, u1);
                let m0_hi = b.bin_u(OP_BITWISE_AND, qhb0, u2);
                let m1_hi = b.bin_u(OP_BITWISE_AND, qhb1, u2);
                let h0_lo = b.cmp_u(OP_INOTEQUAL, m0_lo, c0);
                let h1_lo = b.cmp_u(OP_INOTEQUAL, m1_lo, c0);
                let h0_hi = b.cmp_u(OP_INOTEQUAL, m0_hi, c0);
                let h1_hi = b.cmp_u(OP_INOTEQUAL, m1_hi, c0);

                let add0_lo = b.sel(b.ty_f32, h0_lo, c_f16, c_f0);
                let add1_lo = b.sel(b.ty_f32, h1_lo, c_f16, c_f0);
                let add0_hi = b.sel(b.ty_f32, h0_hi, c_f16, c_f0);
                let add1_hi = b.sel(b.ty_f32, h1_hi, c_f16, c_f0);

                ql0_lo = b.bin_f(OP_FADD, ql0_lo, add0_lo);
                ql1_lo = b.bin_f(OP_FADD, ql1_lo, add1_lo);
                ql0_hi = b.bin_f(OP_FADD, ql0_hi, add0_hi);
                ql1_hi = b.bin_f(OP_FADD, ql1_hi, add1_hi);
            }

            let xb_blk = b.bin_u(OP_IMUL, cur_i, c256);
            let xb_chk = b.bin_u(OP_IMUL, chunk, c64);
            let xb_rel = b.bin_u(OP_IADD, xb_blk, xb_chk);
            let xb0 = b.bin_u(OP_IADD, x_base, xb_rel);
            let xl0_idx = b.bin_u(OP_IADD, xb0, l0);
            let xl1_idx = b.bin_u(OP_IADD, xl0_idx, c1);
            let xh0_idx = b.bin_u(OP_IADD, xl0_idx, c32);
            let xh1_idx = b.bin_u(OP_IADD, xh0_idx, c1);

            let xl0 = b.load_x(xl0_idx);
            let xl1 = b.load_x(xl1_idx);
            let xh0 = b.load_x(xh0_idx);
            let xh1 = b.load_x(xh1_idx);

            let plo0 = b.bin_f(OP_FMUL, ql0_lo, xl0);
            let plo1 = b.bin_f(OP_FMUL, ql1_lo, xl1);
            let sq_lo = b.bin_f(OP_FADD, plo0, plo1);
            let sx_lo = b.bin_f(OP_FADD, xl0, xl1);
            let d1_sq = b.bin_f(OP_FMUL, d1, sq_lo);
            let m1_sx = b.bin_f(OP_FMUL, m1, sx_lo);
            let t_lo = b.bin_f(OP_FSUB, d1_sq, m1_sx);

            let phi0 = b.bin_f(OP_FMUL, ql0_hi, xh0);
            let phi1 = b.bin_f(OP_FMUL, ql1_hi, xh1);
            let sq_hi = b.bin_f(OP_FADD, phi0, phi1);
            let sx_hi = b.bin_f(OP_FADD, xh0, xh1);
            let d2_sq = b.bin_f(OP_FMUL, d2, sq_hi);
            let m2_sx = b.bin_f(OP_FMUL, m2, sx_hi);
            let t_hi = b.bin_f(OP_FSUB, d2_sq, m2_sx);

            b.bin_f(OP_FADD, t_lo, t_hi)
        }
        QuantShaderKind::Q6K => {
            // `[ql: 128B, qh: 64B, scales: 16B (i8), d: f16 (2B @ +208)]`
            // `lane in 0..63` -> `half = lane >> 5` (0..1), `l = lane & 31` (0..31), `is = l >> 4` (0..1)
            let c2 = b.uc(2);
            let c3 = b.uc(3);
            let c4 = b.uc(4);
            let c5 = b.uc(5);
            let c6 = b.uc(6);
            let c8 = b.uc(8);
            let c15 = b.uc(0x0F);
            let c31 = b.uc(31);
            let c32 = b.uc(32);
            let c64 = b.uc(64);
            let c96 = b.uc(96);
            let c128 = b.uc(128);
            let c192 = b.uc(192);
            let c208 = b.uc(208);
            let c210 = b.uc(210);
            let c256 = b.uc(256);
            let c_f32 = b.fc(32.0);

            let blk_off = b.bin_u(OP_IMUL, cur_i, c210);
            let blk = b.bin_u(OP_IADD, row_w_bytes, blk_off);
            let d_addr = b.bin_u(OP_IADD, blk, c208);
            let d = b.load_f16_even(d_addr);

            let half = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, lane, c5);
            let l = b.bin_u(OP_BITWISE_AND, lane, c31);
            let is = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, l, c4);

            let half64 = b.bin_u(OP_IMUL, half, c64);
            let ql_half = b.bin_u(OP_IADD, blk, half64);
            let ql_a0 = b.bin_u(OP_IADD, ql_half, l);
            let ql_a1 = b.bin_u(OP_IADD, ql_a0, c32);
            let ql0 = b.load_u8(ql_a0);
            let ql1 = b.load_u8(ql_a1);

            let blk128 = b.bin_u(OP_IADD, blk, c128);
            let half32 = b.bin_u(OP_IMUL, half, c32);
            let qh_half = b.bin_u(OP_IADD, blk128, half32);
            let qh_a = b.bin_u(OP_IADD, qh_half, l);
            let qhb = b.load_u8(qh_a);

            let unpack6 = |b: &mut QSpv, lo4: u32, qh_shift: Option<u32>| -> u32 {
                let qh_part = match qh_shift {
                    None => qhb,
                    Some(sh) => b.bin_u(OP_SHIFT_RIGHT_LOGICAL, qhb, sh),
                };
                let qh_m = b.bin_u(OP_BITWISE_AND, qh_part, c3);
                let hi2 = b.bin_u(OP_SHIFT_LEFT_LOGICAL, qh_m, c4);
                let u6 = b.bin_u(OP_BITWISE_OR, lo4, hi2);
                let u6_f = b.u_to_f(u6);
                b.bin_f(OP_FSUB, u6_f, c_f32)
            };

            let ql0_lo = b.bin_u(OP_BITWISE_AND, ql0, c15);
            let ql1_lo = b.bin_u(OP_BITWISE_AND, ql1, c15);
            let ql0_hi = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, ql0, c4);
            let ql1_hi = b.bin_u(OP_SHIFT_RIGHT_LOGICAL, ql1, c4);
            let q1 = unpack6(b, ql0_lo, None);
            let q2 = unpack6(b, ql1_lo, Some(c2));
            let q3 = unpack6(b, ql0_hi, Some(c4));
            let q4 = unpack6(b, ql1_hi, Some(c6));

            let blk192 = b.bin_u(OP_IADD, blk, c192);
            let half8 = b.bin_u(OP_IMUL, half, c8);
            let half8_is = b.bin_u(OP_IADD, half8, is);
            let sc_base = b.bin_u(OP_IADD, blk192, half8_is);
            let sc_a2 = b.bin_u(OP_IADD, sc_base, c2);
            let sc_a4 = b.bin_u(OP_IADD, sc_base, c4);
            let sc_a6 = b.bin_u(OP_IADD, sc_base, c6);
            let sb0 = b.load_u8(sc_base);
            let sb2 = b.load_u8(sc_a2);
            let sb4 = b.load_u8(sc_a4);
            let sb6 = b.load_u8(sc_a6);
            let sc0 = b.i8_u32_to_f(sb0);
            let sc2 = b.i8_u32_to_f(sb2);
            let sc4 = b.i8_u32_to_f(sb4);
            let sc6 = b.i8_u32_to_f(sb6);

            let blk256 = b.bin_u(OP_IMUL, cur_i, c256);
            let half128 = b.bin_u(OP_IMUL, half, c128);
            let h128_l = b.bin_u(OP_IADD, half128, l);
            let x_rel = b.bin_u(OP_IADD, blk256, h128_l);
            let xb0 = b.bin_u(OP_IADD, x_base, x_rel);
            let xb1 = b.bin_u(OP_IADD, xb0, c32);
            let xb2 = b.bin_u(OP_IADD, xb0, c64);
            let xb3 = b.bin_u(OP_IADD, xb0, c96);
            let x0 = b.load_x(xb0);
            let x1 = b.load_x(xb1);
            let x2 = b.load_x(xb2);
            let x3 = b.load_x(xb3);

            let qx0 = b.bin_f(OP_FMUL, q1, x0);
            let qx1 = b.bin_f(OP_FMUL, q2, x1);
            let qx2 = b.bin_f(OP_FMUL, q3, x2);
            let qx3 = b.bin_f(OP_FMUL, q4, x3);
            let t0 = b.bin_f(OP_FMUL, sc0, qx0);
            let t1 = b.bin_f(OP_FMUL, sc2, qx1);
            let t2 = b.bin_f(OP_FMUL, sc4, qx2);
            let t3 = b.bin_f(OP_FMUL, sc6, qx3);
            let s01 = b.bin_f(OP_FADD, t0, t1);
            let s23 = b.bin_f(OP_FADD, t2, t3);
            let hsum = b.bin_f(OP_FADD, s01, s23);
            b.bin_f(OP_FMUL, d, hsum)
        }
    }
}
