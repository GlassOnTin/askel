// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Pure-Rust Vulkan 1.0 SPIR-V (`0x0723_0203`, v1.0) compute shader binary emitter (`V64`).
//!
//! Emits zero-dependency, extension-free Vulkan 1.0 SPIR-V modules directly as `Vec<u32>`:
//! 1. [`build_gemv_f16x2_spirv`]: Workgroup-coalesced (`LocalSize = 64`) packed-FP16 (`u32` via
//!    core `GLSL.std.450` `UnpackHalf2x16`) × `vec2<f32>` GEMV supporting plain store (`mode = 0`),
//!    in-place residual accumulation (`mode = 1`), and fused bias addition (`mode = 2`), plus 2D
//!    workgroup indexing (`row = wg.x + wg.y * 32768`) for vocabularies > `65,535` rows.
//! 2. [`build_swiglu_f32_spirv`]: Fused elementwise `SwiGLU` (`out[i] = (g / (1 + exp(-g))) * u`)
//!    over activation slots inside the device storage buffer (`0` host roundtrips inside FFN).

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_0: u32 = 0x0001_0000;

// SPIR-V 1.0 Core Opcodes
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
const OP_FNEGATE: u16 = 127;
const OP_IADD: u16 = 128;
const OP_FADD: u16 = 129;
const OP_IMUL: u16 = 132;
const OP_FMUL: u16 = 133;
const OP_FDIV: u16 = 136;
const OP_DOT: u16 = 148;
const OP_IEQUAL: u16 = 170;
const OP_ULESS_THAN: u16 = 176;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

// Capabilities, Models, Modes, Storage Classes, Decorations, BuiltIns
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
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;

const SCOPE_WORKGROUP: u32 = 2;
const SEM_ACQ_REL_WG: u32 = 8 | 256;

// GLSL.std.450 Extended Opcodes
const GLSL450_EXP: u32 = 27;
const GLSL450_UNPACK_HALF2X16: u32 = 62;

pub const GEMV_WORKGROUP_SIZE: u32 = 64;
pub const GEMV_WG_STRIDE_Y: u32 = 32_768;

/// 28-byte PushConstant block for [`build_gemv_f16x2_spirv`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GemvPushConstants {
    pub n_pairs: u32,
    pub w_base_pairs: u32,
    pub x_base_pairs: u32,
    pub y_offset: u32,
    pub bias_offset: u32,
    pub mode: u32,
    pub n_rows: u32,
}

/// 16-byte PushConstant block for [`build_swiglu_f32_spirv`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SwigluPushConstants {
    pub n: u32,
    pub gate_offset: u32,
    pub up_offset: u32,
    pub out_offset: u32,
}

struct SpvBuilder {
    next_id: u32,
    cap: Vec<u32>,
    ext: Vec<u32>,
    mem: Vec<u32>,
    entry: Vec<u32>,
    exec: Vec<u32>,
    annot: Vec<u32>,
    types_globals: Vec<u32>,
    funcs: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            cap: Vec::new(),
            ext: Vec::new(),
            mem: Vec::new(),
            entry: Vec::new(),
            exec: Vec::new(),
            annot: Vec::new(),
            types_globals: Vec::new(),
            funcs: Vec::new(),
        }
    }

    fn id(&mut self) -> u32 {
        let v = self.next_id;
        self.next_id += 1;
        v
    }

    fn emit_op(dst: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
        let word0 = (((operands.len() + 1) as u32) << 16) | (opcode as u32);
        dst.push(word0);
        dst.extend_from_slice(operands);
    }

    fn pack_str(s: &str) -> Vec<u32> {
        let bytes = s.as_bytes();
        let word_len = (bytes.len() + 1).div_ceil(4);
        let mut words = vec![0u32; word_len];
        for (i, &b) in bytes.iter().enumerate() {
            words[i / 4] |= (b as u32) << ((i % 4) * 8);
        }
        words
    }

    fn finish(self) -> Vec<u32> {
        let body_len = self.cap.len()
            + self.ext.len()
            + self.mem.len()
            + self.entry.len()
            + self.exec.len()
            + self.annot.len()
            + self.types_globals.len()
            + self.funcs.len();
        let mut out = Vec::with_capacity(5 + body_len);
        out.push(SPIRV_MAGIC);
        out.push(SPIRV_VERSION_1_0);
        out.push(0); // generator
        out.push(self.next_id);
        out.push(0); // schema
        out.extend_from_slice(&self.cap);
        out.extend_from_slice(&self.ext);
        out.extend_from_slice(&self.mem);
        out.extend_from_slice(&self.entry);
        out.extend_from_slice(&self.exec);
        out.extend_from_slice(&self.annot);
        out.extend_from_slice(&self.types_globals);
        out.extend_from_slice(&self.funcs);
        out
    }
}

/// Emit the Vulkan 1.0 SPIR-V binary for workgroup-coalesced packed-FP16 × FP32 GEMV.
pub fn build_gemv_f16x2_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();

    SpvBuilder::emit_op(&mut b.cap, OP_CAPABILITY, &[CAP_SHADER]);
    let glsl_ext = b.id();
    let mut ext_ops = vec![glsl_ext];
    ext_ops.extend(SpvBuilder::pack_str("GLSL.std.450"));
    SpvBuilder::emit_op(&mut b.ext, OP_EXT_INST_IMPORT, &ext_ops);
    SpvBuilder::emit_op(&mut b.mem, OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    // Types
    let ty_void = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_VOID, &[ty_void]);
    let ty_fn_void = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    let ty_bool = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_BOOL, &[ty_bool]);
    let ty_u32 = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_INT, &[ty_u32, 32, 0]);
    let ty_f32 = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_FLOAT, &[ty_f32, 32]);
    let ty_v3u32 = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_VECTOR, &[ty_v3u32, ty_u32, 3]);
    let ty_v2f32 = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_VECTOR, &[ty_v2f32, ty_f32, 2]);

    // Constants
    let mut u_const = |val: u32| -> u32 {
        let id = b.id();
        SpvBuilder::emit_op(&mut b.types_globals, OP_CONSTANT, &[ty_u32, id, val]);
        id
    };
    let c_u0 = u_const(0);
    let c_u1 = u_const(1);
    let c_u2 = u_const(2);
    let c_u3 = u_const(3);
    let c_u4 = u_const(4);
    let c_u5 = u_const(5);
    let c_u6 = u_const(6);
    let c_u8 = u_const(8);
    let c_u16 = u_const(16);
    let c_u32 = u_const(32);
    let c_u64 = u_const(GEMV_WORKGROUP_SIZE);
    let c_wg_y_stride = u_const(GEMV_WG_STRIDE_Y);
    let c_scope_wg = if SCOPE_WORKGROUP == 2 {
        c_u2
    } else {
        u_const(SCOPE_WORKGROUP)
    };
    let c_sem_wg = u_const(SEM_ACQ_REL_WG);

    let c_f0 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_CONSTANT,
        &[ty_f32, c_f0, 0.0f32.to_bits()],
    );

    // BuiltIn Input variables
    let ty_ptr_in_v3u = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_in_v3u, SC_INPUT, ty_v3u32],
    );
    let ty_ptr_in_u32 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_in_u32, SC_INPUT, ty_u32],
    );
    let var_wg_id = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_VARIABLE,
        &[ty_ptr_in_v3u, var_wg_id, SC_INPUT],
    );
    let var_lid = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_VARIABLE,
        &[ty_ptr_in_v3u, var_lid, SC_INPUT],
    );
    SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[var_wg_id, DEC_BUILTIN, BUILTIN_WORKGROUP_ID]);
    SpvBuilder::emit_op(
        &mut b.annot,
        OP_DECORATE,
        &[var_lid, DEC_BUILTIN, BUILTIN_LOCAL_INVOCATION_ID],
    );

    // Workgroup shared float[64] (NO ArrayStride decoration on Workgroup memory!)
    let ty_arr_wg = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_ARRAY,
        &[ty_arr_wg, ty_f32, c_u64],
    );
    let ty_ptr_wg_arr = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_wg_arr, SC_WORKGROUP, ty_arr_wg],
    );
    let ty_ptr_wg_f32 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_wg_f32, SC_WORKGROUP, ty_f32],
    );
    let var_shared = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_VARIABLE,
        &[ty_ptr_wg_arr, var_shared, SC_WORKGROUP],
    );

    // Storage buffers (SPIR-V 1.0 Uniform + BufferBlock)
    let ty_rta_u32 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_RUNTIME_ARRAY,
        &[ty_rta_u32, ty_u32],
    );
    SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);

    let ty_rta_v2f = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_RUNTIME_ARRAY,
        &[ty_rta_v2f, ty_v2f32],
    );
    SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[ty_rta_v2f, DEC_ARRAY_STRIDE, 8]);

    let ty_rta_f32 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_RUNTIME_ARRAY,
        &[ty_rta_f32, ty_f32],
    );
    SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[ty_rta_f32, DEC_ARRAY_STRIDE, 4]);

    let mut make_ssbo = |elem_rta: u32, binding: u32, readonly: bool| -> u32 {
        let st = b.id();
        SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_STRUCT, &[st, elem_rta]);
        SpvBuilder::emit_op(&mut b.annot, OP_MEMBER_DECORATE, &[st, 0, DEC_OFFSET, 0]);
        SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[st, DEC_BUFFER_BLOCK]);
        let ptr_st = b.id();
        SpvBuilder::emit_op(
            &mut b.types_globals,
            OP_TYPE_POINTER,
            &[ptr_st, SC_UNIFORM, st],
        );
        let var = b.id();
        SpvBuilder::emit_op(
            &mut b.types_globals,
            OP_VARIABLE,
            &[ptr_st, var, SC_UNIFORM],
        );
        SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[var, DEC_DESCRIPTOR_SET, 0]);
        SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[var, DEC_BINDING, binding]);
        if readonly {
            SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[var, DEC_NON_WRITABLE]);
        }
        var
    };

    let var_w = make_ssbo(ty_rta_u32, 0, true);
    let var_x = make_ssbo(ty_rta_v2f, 1, true);
    let var_y = make_ssbo(ty_rta_f32, 2, false);
    let var_bias = make_ssbo(ty_rta_f32, 3, true);

    let ty_ptr_uni_u32 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_uni_u32, SC_UNIFORM, ty_u32],
    );
    let ty_ptr_uni_v2f = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_uni_v2f, SC_UNIFORM, ty_v2f32],
    );
    let ty_ptr_uni_f32 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_uni_f32, SC_UNIFORM, ty_f32],
    );

    // PushConstants struct (7 x u32 = 28 bytes)
    let ty_pc = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_STRUCT,
        &[ty_pc, ty_u32, ty_u32, ty_u32, ty_u32, ty_u32, ty_u32, ty_u32],
    );
    for m in 0..7u32 {
        SpvBuilder::emit_op(
            &mut b.annot,
            OP_MEMBER_DECORATE,
            &[ty_pc, m, DEC_OFFSET, m * 4],
        );
    }
    SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[ty_pc, DEC_BLOCK]);
    let ty_ptr_pc_st = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_st, SC_PUSH_CONSTANT, ty_pc],
    );
    let ty_ptr_pc_u32 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_u32, SC_PUSH_CONSTANT, ty_u32],
    );
    let var_pc = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_VARIABLE,
        &[ty_ptr_pc_st, var_pc, SC_PUSH_CONSTANT],
    );

    // Function-local pointer types
    let ty_ptr_fn_u32 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_fn_u32, SC_FUNCTION, ty_u32],
    );
    let ty_ptr_fn_f32 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_fn_f32, SC_FUNCTION, ty_f32],
    );

    // Entry point & LocalSize
    let fn_main = b.id();
    let mut ep_ops = vec![EXEC_MODEL_GLCOMPUTE, fn_main];
    ep_ops.extend(SpvBuilder::pack_str("main"));
    ep_ops.push(var_wg_id);
    ep_ops.push(var_lid);
    SpvBuilder::emit_op(&mut b.entry, OP_ENTRY_POINT, &ep_ops);
    SpvBuilder::emit_op(
        &mut b.exec,
        OP_EXECUTION_MODE,
        &[fn_main, EXEC_MODE_LOCAL_SIZE, GEMV_WORKGROUP_SIZE, 1, 1],
    );

    // Emit %main body
    SpvBuilder::emit_op(&mut b.funcs, OP_FUNCTION, &[ty_void, fn_main, 0, ty_fn_void]);
    let lbl_entry = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_entry]);

    // Function-local variables (MUST appear first in entry block)
    let fn_i = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_VARIABLE, &[ty_ptr_fn_u32, fn_i, SC_FUNCTION]);
    let fn_acc = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_VARIABLE, &[ty_ptr_fn_f32, fn_acc, SC_FUNCTION]);
    let fn_sum = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_VARIABLE, &[ty_ptr_fn_f32, fn_sum, SC_FUNCTION]);

    // Load WorkgroupId.x, WorkgroupId.y, LocalInvocationId.x
    let p_wgx = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_ACCESS_CHAIN, &[ty_ptr_in_u32, p_wgx, var_wg_id, c_u0]);
    let wgx = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_u32, wgx, p_wgx]);
    let p_wgy = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_ACCESS_CHAIN, &[ty_ptr_in_u32, p_wgy, var_wg_id, c_u1]);
    let wgy = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_u32, wgy, p_wgy]);
    let p_wgz = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_ACCESS_CHAIN, &[ty_ptr_in_u32, p_wgz, var_wg_id, c_u2]);
    let tok_idx = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_u32, tok_idx, p_wgz]);
    let wgy_off = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IMUL, &[ty_u32, wgy_off, wgy, c_wg_y_stride]);
    let row = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IADD, &[ty_u32, row, wgx, wgy_off]);

    let p_lid = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_ACCESS_CHAIN, &[ty_ptr_in_u32, p_lid, var_lid, c_u0]);
    let lane = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_u32, lane, p_lid]);

    // Load PushConstants
    let mut load_pc = |member_const: u32| -> u32 {
        let p = b.id();
        SpvBuilder::emit_op(
            &mut b.funcs,
            OP_ACCESS_CHAIN,
            &[ty_ptr_pc_u32, p, var_pc, member_const],
        );
        let v = b.id();
        SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_u32, v, p]);
        v
    };
    let n_pairs = load_pc(c_u0);
    let w_base = load_pc(c_u1);
    let x_base_0 = load_pc(c_u2);
    let y_off_0 = load_pc(c_u3);
    let bias_off = load_pc(c_u4);
    let mode = load_pc(c_u5);
    let n_rows = load_pc(c_u6);

    let x_tok_shift = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IMUL, &[ty_u32, x_tok_shift, tok_idx, n_pairs]);
    let x_base = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IADD, &[ty_u32, x_base, x_base_0, x_tok_shift]);
    let y_tok_shift = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IMUL, &[ty_u32, y_tok_shift, tok_idx, n_rows]);
    let y_off = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IADD, &[ty_u32, y_off, y_off_0, y_tok_shift]);

    // Uniform guard: if (row < n_rows)
    let row_in_bounds = b.id();
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_ULESS_THAN,
        &[ty_bool, row_in_bounds, row, n_rows],
    );
    let lbl_active = b.id();
    let lbl_exit = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_SELECTION_MERGE, &[lbl_exit, 0]);
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_BRANCH_CONDITIONAL,
        &[row_in_bounds, lbl_active, lbl_exit],
    );

    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_active]);
    let row_mul = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IMUL, &[ty_u32, row_mul, row, n_pairs]);
    let row_w_base = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IADD, &[ty_u32, row_w_base, w_base, row_mul]);

    SpvBuilder::emit_op(&mut b.funcs, OP_STORE, &[fn_i, lane]);
    SpvBuilder::emit_op(&mut b.funcs, OP_STORE, &[fn_acc, c_f0]);

    let lbl_loop_hdr = b.id();
    let lbl_loop_body = b.id();
    let lbl_loop_cont = b.id();
    let lbl_loop_end = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_BRANCH, &[lbl_loop_hdr]);

    // Loop header
    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_loop_hdr]);
    let cur_i = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_u32, cur_i, fn_i]);
    let loop_cond = b.id();
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_ULESS_THAN,
        &[ty_bool, loop_cond, cur_i, n_pairs],
    );
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_LOOP_MERGE,
        &[lbl_loop_end, lbl_loop_cont, 0],
    );
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_BRANCH_CONDITIONAL,
        &[loop_cond, lbl_loop_body, lbl_loop_end],
    );

    // Loop body: unpack 2xf16 weights + load vec2<f32> x + dot
    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_loop_body]);
    let w_idx = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IADD, &[ty_u32, w_idx, row_w_base, cur_i]);
    let p_w = b.id();
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_ACCESS_CHAIN,
        &[ty_ptr_uni_u32, p_w, var_w, c_u0, w_idx],
    );
    let w_u32 = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_u32, w_u32, p_w]);
    let w_v2 = b.id();
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_EXT_INST,
        &[ty_v2f32, w_v2, glsl_ext, GLSL450_UNPACK_HALF2X16, w_u32],
    );

    let x_idx = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IADD, &[ty_u32, x_idx, x_base, cur_i]);
    let p_x = b.id();
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_ACCESS_CHAIN,
        &[ty_ptr_uni_v2f, p_x, var_x, c_u0, x_idx],
    );
    let x_v2 = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_v2f32, x_v2, p_x]);

    let prod = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_DOT, &[ty_f32, prod, w_v2, x_v2]);
    let prev_acc = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_f32, prev_acc, fn_acc]);
    let next_acc = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_FADD, &[ty_f32, next_acc, prev_acc, prod]);
    SpvBuilder::emit_op(&mut b.funcs, OP_STORE, &[fn_acc, next_acc]);
    SpvBuilder::emit_op(&mut b.funcs, OP_BRANCH, &[lbl_loop_cont]);

    // Loop continue
    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_loop_cont]);
    let next_i = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IADD, &[ty_u32, next_i, cur_i, c_u64]);
    SpvBuilder::emit_op(&mut b.funcs, OP_STORE, &[fn_i, next_i]);
    SpvBuilder::emit_op(&mut b.funcs, OP_BRANCH, &[lbl_loop_hdr]);

    // Loop end -> store partial sum in Workgroup shared memory
    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_loop_end]);
    let final_acc = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_f32, final_acc, fn_acc]);
    let p_sh_lane = b.id();
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_ACCESS_CHAIN,
        &[ty_ptr_wg_f32, p_sh_lane, var_shared, lane],
    );
    SpvBuilder::emit_op(&mut b.funcs, OP_STORE, &[p_sh_lane, final_acc]);

    // 6-step tree reduction across 64 lanes: strides 32, 16, 8, 4, 2, 1
    for stride_c in [c_u32, c_u16, c_u8, c_u4, c_u2, c_u1] {
        SpvBuilder::emit_op(
            &mut b.funcs,
            OP_CONTROL_BARRIER,
            &[c_scope_wg, c_scope_wg, c_sem_wg],
        );
        let in_half = b.id();
        SpvBuilder::emit_op(&mut b.funcs, OP_ULESS_THAN, &[ty_bool, in_half, lane, stride_c]);
        let lbl_red_then = b.id();
        let lbl_red_merge = b.id();
        SpvBuilder::emit_op(&mut b.funcs, OP_SELECTION_MERGE, &[lbl_red_merge, 0]);
        SpvBuilder::emit_op(
            &mut b.funcs,
            OP_BRANCH_CONDITIONAL,
            &[in_half, lbl_red_then, lbl_red_merge],
        );

        SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_red_then]);
        let mate = b.id();
        SpvBuilder::emit_op(&mut b.funcs, OP_IADD, &[ty_u32, mate, lane, stride_c]);
        let p_mate = b.id();
        SpvBuilder::emit_op(
            &mut b.funcs,
            OP_ACCESS_CHAIN,
            &[ty_ptr_wg_f32, p_mate, var_shared, mate],
        );
        let v_self = b.id();
        SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_f32, v_self, p_sh_lane]);
        let v_mate = b.id();
        SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_f32, v_mate, p_mate]);
        let v_sum = b.id();
        SpvBuilder::emit_op(&mut b.funcs, OP_FADD, &[ty_f32, v_sum, v_self, v_mate]);
        SpvBuilder::emit_op(&mut b.funcs, OP_STORE, &[p_sh_lane, v_sum]);
        SpvBuilder::emit_op(&mut b.funcs, OP_BRANCH, &[lbl_red_merge]);

        SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_red_merge]);
    }

    // Lane 0 writes y[y_off + row] (with optional residual add or bias)
    let is_lane0 = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IEQUAL, &[ty_bool, is_lane0, lane, c_u0]);
    let lbl_write = b.id();
    let lbl_after_write = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_SELECTION_MERGE, &[lbl_after_write, 0]);
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_BRANCH_CONDITIONAL,
        &[is_lane0, lbl_write, lbl_after_write],
    );

    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_write]);
    let p_sh0 = b.id();
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_ACCESS_CHAIN,
        &[ty_ptr_wg_f32, p_sh0, var_shared, c_u0],
    );
    let total_sum = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_f32, total_sum, p_sh0]);
    SpvBuilder::emit_op(&mut b.funcs, OP_STORE, &[fn_sum, total_sum]);

    let y_idx = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IADD, &[ty_u32, y_idx, y_off, row]);
    let p_y = b.id();
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_ACCESS_CHAIN,
        &[ty_ptr_uni_f32, p_y, var_y, c_u0, y_idx],
    );

    // mode == 1: residual add y[y_idx]
    let is_res = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IEQUAL, &[ty_bool, is_res, mode, c_u1]);
    let lbl_res = b.id();
    let lbl_after_res = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_SELECTION_MERGE, &[lbl_after_res, 0]);
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_BRANCH_CONDITIONAL,
        &[is_res, lbl_res, lbl_after_res],
    );
    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_res]);
    let cur_y = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_f32, cur_y, p_y]);
    let s1 = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_f32, s1, fn_sum]);
    let s1_add = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_FADD, &[ty_f32, s1_add, s1, cur_y]);
    SpvBuilder::emit_op(&mut b.funcs, OP_STORE, &[fn_sum, s1_add]);
    SpvBuilder::emit_op(&mut b.funcs, OP_BRANCH, &[lbl_after_res]);
    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_after_res]);

    // mode == 2: bias add bias[bias_off + row]
    let is_bias = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IEQUAL, &[ty_bool, is_bias, mode, c_u2]);
    let lbl_bias = b.id();
    let lbl_after_bias = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_SELECTION_MERGE, &[lbl_after_bias, 0]);
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_BRANCH_CONDITIONAL,
        &[is_bias, lbl_bias, lbl_after_bias],
    );
    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_bias]);
    let b_idx = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IADD, &[ty_u32, b_idx, bias_off, row]);
    let p_b = b.id();
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_ACCESS_CHAIN,
        &[ty_ptr_uni_f32, p_b, var_bias, c_u0, b_idx],
    );
    let b_val = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_f32, b_val, p_b]);
    let s2 = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_f32, s2, fn_sum]);
    let s2_add = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_FADD, &[ty_f32, s2_add, s2, b_val]);
    SpvBuilder::emit_op(&mut b.funcs, OP_STORE, &[fn_sum, s2_add]);
    SpvBuilder::emit_op(&mut b.funcs, OP_BRANCH, &[lbl_after_bias]);
    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_after_bias]);

    let out_val = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_f32, out_val, fn_sum]);
    SpvBuilder::emit_op(&mut b.funcs, OP_STORE, &[p_y, out_val]);
    SpvBuilder::emit_op(&mut b.funcs, OP_BRANCH, &[lbl_after_write]);

    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_after_write]);
    SpvBuilder::emit_op(&mut b.funcs, OP_BRANCH, &[lbl_exit]);

    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_exit]);
    SpvBuilder::emit_op(&mut b.funcs, OP_RETURN, &[]);
    SpvBuilder::emit_op(&mut b.funcs, OP_FUNCTION_END, &[]);

    b.finish()
}

/// Emit the Vulkan 1.0 SPIR-V binary for fused `SwiGLU` over Binding 2 (`float act[]`):
/// `act[out_off + gid] = (g / (1.0 + exp(-g))) * act[up_off + gid]` where `g = act[gate_off + gid]`.
pub fn build_swiglu_f32_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();

    SpvBuilder::emit_op(&mut b.cap, OP_CAPABILITY, &[CAP_SHADER]);
    let glsl_ext = b.id();
    let mut ext_ops = vec![glsl_ext];
    ext_ops.extend(SpvBuilder::pack_str("GLSL.std.450"));
    SpvBuilder::emit_op(&mut b.ext, OP_EXT_INST_IMPORT, &ext_ops);
    SpvBuilder::emit_op(&mut b.mem, OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let ty_void = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_VOID, &[ty_void]);
    let ty_fn_void = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    let ty_bool = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_BOOL, &[ty_bool]);
    let ty_u32 = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_INT, &[ty_u32, 32, 0]);
    let ty_f32 = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_FLOAT, &[ty_f32, 32]);
    let ty_v3u32 = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_VECTOR, &[ty_v3u32, ty_u32, 3]);

    let mut u_const = |val: u32| -> u32 {
        let id = b.id();
        SpvBuilder::emit_op(&mut b.types_globals, OP_CONSTANT, &[ty_u32, id, val]);
        id
    };
    let c_u0 = u_const(0);
    let c_u1 = u_const(1);
    let c_u2 = u_const(2);
    let c_u3 = u_const(3);
    let c_f1 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_CONSTANT,
        &[ty_f32, c_f1, 1.0f32.to_bits()],
    );

    let ty_ptr_in_v3u = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_in_v3u, SC_INPUT, ty_v3u32],
    );
    let ty_ptr_in_u32 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_in_u32, SC_INPUT, ty_u32],
    );
    let var_gid = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_VARIABLE,
        &[ty_ptr_in_v3u, var_gid, SC_INPUT],
    );
    SpvBuilder::emit_op(
        &mut b.annot,
        OP_DECORATE,
        &[var_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID],
    );

    // Binding 2 (`float act[]`) matching the shared descriptor set layout
    let ty_rta_f32 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_RUNTIME_ARRAY,
        &[ty_rta_f32, ty_f32],
    );
    SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[ty_rta_f32, DEC_ARRAY_STRIDE, 4]);
    let ty_st_act = b.id();
    SpvBuilder::emit_op(&mut b.types_globals, OP_TYPE_STRUCT, &[ty_st_act, ty_rta_f32]);
    SpvBuilder::emit_op(&mut b.annot, OP_MEMBER_DECORATE, &[ty_st_act, 0, DEC_OFFSET, 0]);
    SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[ty_st_act, DEC_BUFFER_BLOCK]);
    let ty_ptr_st_act = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_st_act, SC_UNIFORM, ty_st_act],
    );
    let var_act = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_VARIABLE,
        &[ty_ptr_st_act, var_act, SC_UNIFORM],
    );
    SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[var_act, DEC_DESCRIPTOR_SET, 0]);
    SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[var_act, DEC_BINDING, 2]);

    let ty_ptr_uni_f32 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_uni_f32, SC_UNIFORM, ty_f32],
    );

    // PushConstants (4 x u32 = 16 bytes; compatible with 28-byte pipeline layout)
    let ty_pc = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_STRUCT,
        &[ty_pc, ty_u32, ty_u32, ty_u32, ty_u32],
    );
    for m in 0..4u32 {
        SpvBuilder::emit_op(
            &mut b.annot,
            OP_MEMBER_DECORATE,
            &[ty_pc, m, DEC_OFFSET, m * 4],
        );
    }
    SpvBuilder::emit_op(&mut b.annot, OP_DECORATE, &[ty_pc, DEC_BLOCK]);
    let ty_ptr_pc_st = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_st, SC_PUSH_CONSTANT, ty_pc],
    );
    let ty_ptr_pc_u32 = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_TYPE_POINTER,
        &[ty_ptr_pc_u32, SC_PUSH_CONSTANT, ty_u32],
    );
    let var_pc = b.id();
    SpvBuilder::emit_op(
        &mut b.types_globals,
        OP_VARIABLE,
        &[ty_ptr_pc_st, var_pc, SC_PUSH_CONSTANT],
    );

    let fn_main = b.id();
    let mut ep_ops = vec![EXEC_MODEL_GLCOMPUTE, fn_main];
    ep_ops.extend(SpvBuilder::pack_str("main"));
    ep_ops.push(var_gid);
    SpvBuilder::emit_op(&mut b.entry, OP_ENTRY_POINT, &ep_ops);
    SpvBuilder::emit_op(
        &mut b.exec,
        OP_EXECUTION_MODE,
        &[fn_main, EXEC_MODE_LOCAL_SIZE, GEMV_WORKGROUP_SIZE, 1, 1],
    );

    SpvBuilder::emit_op(&mut b.funcs, OP_FUNCTION, &[ty_void, fn_main, 0, ty_fn_void]);
    let lbl_entry = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_entry]);

    let p_gidx = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_ACCESS_CHAIN, &[ty_ptr_in_u32, p_gidx, var_gid, c_u0]);
    let gid = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_u32, gid, p_gidx]);

    let mut load_pc = |mc: u32| -> u32 {
        let p = b.id();
        SpvBuilder::emit_op(&mut b.funcs, OP_ACCESS_CHAIN, &[ty_ptr_pc_u32, p, var_pc, mc]);
        let v = b.id();
        SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_u32, v, p]);
        v
    };
    let n = load_pc(c_u0);
    let gate_off = load_pc(c_u1);
    let up_off = load_pc(c_u2);
    let out_off = load_pc(c_u3);

    let in_bounds = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_ULESS_THAN, &[ty_bool, in_bounds, gid, n]);
    let lbl_body = b.id();
    let lbl_exit = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_SELECTION_MERGE, &[lbl_exit, 0]);
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_BRANCH_CONDITIONAL,
        &[in_bounds, lbl_body, lbl_exit],
    );

    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_body]);
    let g_idx = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IADD, &[ty_u32, g_idx, gate_off, gid]);
    let p_g = b.id();
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_ACCESS_CHAIN,
        &[ty_ptr_uni_f32, p_g, var_act, c_u0, g_idx],
    );
    let g = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_f32, g, p_g]);

    let u_idx = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IADD, &[ty_u32, u_idx, up_off, gid]);
    let p_u = b.id();
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_ACCESS_CHAIN,
        &[ty_ptr_uni_f32, p_u, var_act, c_u0, u_idx],
    );
    let u = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_LOAD, &[ty_f32, u, p_u]);

    let neg_g = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_FNEGATE, &[ty_f32, neg_g, g]);
    let exp_ng = b.id();
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_EXT_INST,
        &[ty_f32, exp_ng, glsl_ext, GLSL450_EXP, neg_g],
    );
    let denom = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_FADD, &[ty_f32, denom, c_f1, exp_ng]);
    let silu = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_FDIV, &[ty_f32, silu, g, denom]);
    let prod = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_FMUL, &[ty_f32, prod, silu, u]);

    let o_idx = b.id();
    SpvBuilder::emit_op(&mut b.funcs, OP_IADD, &[ty_u32, o_idx, out_off, gid]);
    let p_o = b.id();
    SpvBuilder::emit_op(
        &mut b.funcs,
        OP_ACCESS_CHAIN,
        &[ty_ptr_uni_f32, p_o, var_act, c_u0, o_idx],
    );
    SpvBuilder::emit_op(&mut b.funcs, OP_STORE, &[p_o, prod]);
    SpvBuilder::emit_op(&mut b.funcs, OP_BRANCH, &[lbl_exit]);

    SpvBuilder::emit_op(&mut b.funcs, OP_LABEL, &[lbl_exit]);
    SpvBuilder::emit_op(&mut b.funcs, OP_RETURN, &[]);
    SpvBuilder::emit_op(&mut b.funcs, OP_FUNCTION_END, &[]);

    b.finish()
}
