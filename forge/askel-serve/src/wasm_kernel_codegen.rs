//! Direct `wasm-encoder` + `wit-component` `WASIp2` binary emitter for [`crate::wasm_prelude_forge`] (`V58`).

use std::time::Instant;

use wasm_encoder::{
    BlockType, CodeSection, ConstExpr, DataSection, ExportKind, ExportSection, Function,
    FunctionSection, GlobalSection, GlobalType, ImportSection, Instruction as Ins, MemArg,
    MemorySection, MemoryType, Module, TypeSection, ValType,
};
use wit_component::{embed_component_metadata, ComponentEncoder, StringEncoding};
use wit_parser::Resolve;

use crate::wasm_prelude_forge::{parse_kernel_ir, BinOp, Expr, KernelIr, StreamIn, StreamOut, WorldMode};

macro_rules! emit {
    ($f:expr, $($ins:expr),+ $(,)?) => {{
        use wasm_encoder::Instruction::*;
        $( $f.instruction(&$ins); )+
    }};
}

const INLINE_WIT_BASE: &str = r#"
package askel:kernel@0.1.0;

world pure-cmd {
  import wasi:cli/stdin@0.2.0;
  import wasi:cli/stdout@0.2.0;
  import wasi:cli/stderr@0.2.0;
  import wasi:io/error@0.2.0;
  import wasi:io/streams@0.2.0;
  export wasi:cli/run@0.2.0;
}
world compose-cmd {
  import wasi:cli/stdin@0.2.0;
  import wasi:cli/stdout@0.2.0;
  import wasi:cli/stderr@0.2.0;
  import wasi:io/error@0.2.0;
  import wasi:io/streams@0.2.0;
  import askel:tools/compose@0.1.0;
  export wasi:cli/run@0.2.0;
}
world cas-cmd {
  import wasi:cli/stdin@0.2.0;
  import wasi:cli/stdout@0.2.0;
  import wasi:cli/stderr@0.2.0;
  import wasi:io/error@0.2.0;
  import wasi:io/streams@0.2.0;
  import askel:blobs/cas@0.1.0;
  export wasi:cli/run@0.2.0;
}

package wasi:io@0.2.0 {
  interface error {
    resource error {
      to-debug-string: func() -> string;
    }
  }
  interface poll {
    resource pollable {
      ready: func() -> bool;
      block: func();
    }
    poll: func(in: list<borrow<pollable>>) -> list<u32>;
  }
  interface streams {
    use error.{error};
    use poll.{pollable};
    variant stream-error {
      last-operation-failed(error),
      closed,
    }
    resource input-stream {
      read: func(len: u64) -> result<list<u8>, stream-error>;
      blocking-read: func(len: u64) -> result<list<u8>, stream-error>;
    }
    resource output-stream {
      check-write: func() -> result<u64, stream-error>;
      write: func(contents: list<u8>) -> result<_, stream-error>;
      blocking-write-and-flush: func(contents: list<u8>) -> result<_, stream-error>;
      blocking-flush: func() -> result<_, stream-error>;
    }
  }
}

package wasi:cli@0.2.0 {
  interface stdin {
    use wasi:io/streams@0.2.0.{input-stream};
    get-stdin: func() -> input-stream;
  }
  interface stdout {
    use wasi:io/streams@0.2.0.{output-stream};
    get-stdout: func() -> output-stream;
  }
  interface stderr {
    use wasi:io/streams@0.2.0.{output-stream};
    get-stderr: func() -> output-stream;
  }
  interface run {
    run: func() -> result;
  }
}

package askel:tools@0.1.0 {
  interface compose {
    call: func(target: string, input: list<u8>) -> result<list<u8>, string>;
  }
}

package askel:blobs@0.1.0 {
  interface cas {
    get: func(sha256: string, req: list<u8>) -> result<list<u8>, string>;
  }
}
"#;

// ---------------------------------------------------------------------------
// Core Wasm + Component Emitter (`wasm-encoder` + `wit-component`)
// ---------------------------------------------------------------------------
//
// Memory map (initial 2 pages = 128 KiB, dynamically grown via `alloc`):
//   0x0000..0x0040: scratch Canonical ABI `RetArea` slots (`RET0 = 16`, `RET1 = 32`)
//   0x0040..0x0800: static string literals (SVG headers, JSON keys, pipe target names, CAS sha)
//   0x0800..       : bump heap (`GLOBAL_HEAP = 0`)

const RET0: u64 = 16;
const RET1: u64 = 32;
const DIGITS_BUF: i32 = 48;
const STATIC_DATA_BASE: u32 = 80;
const INITIAL_HEAP_BASE: i32 = 4096;

struct StaticPool {
    buf: Vec<u8>,
}

impl StaticPool {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn intern(&mut self, bytes: &[u8]) -> (i32, i32) {
        let off = STATIC_DATA_BASE as usize + self.buf.len();
        self.buf.extend_from_slice(bytes);
        while !self.buf.len().is_multiple_of(4) {
            self.buf.push(0);
        }
        (off as i32, bytes.len() as i32)
    }
}

fn ma(align_log2: u32, offset: u64) -> MemArg {
    MemArg {
        offset,
        align: align_log2,
        target: wasm_encoder::MemArgTarget::Memory(0),
        ordering: None,
    }
}

/// Emit `sin(x: f64) -> f64` using range reduction `k = round(x / 2pi)`, `r = x - k * 2pi`,
/// folding `r` into `[-pi/2, pi/2]` and evaluating a 9th-order odd polynomial (`< 2e-9` max error).
fn build_sin_f64_fn() -> Function {
    let mut f = Function::new([(2, ValType::F64)]); // param 0: x; local 1: r, local 2: r2
    // Guard NaN/Inf -> 0.0
    emit!(f, LocalGet(0), LocalGet(0), F64Ne, LocalGet(0), F64Abs, F64Const(1.0e15.into()), F64Gt);
    emit!(f, I32Or, If(BlockType::Empty), F64Const(0.0.into()), Return, End);

    // r = x - nearest(x / TAU) * TAU  in [-pi, pi]
    emit!(f, LocalGet(0), LocalGet(0), F64Const((1.0 / std::f64::consts::TAU).into()), F64Mul);
    emit!(f, F64Nearest, F64Const(std::f64::consts::TAU.into()), F64Mul, F64Sub, LocalSet(1));

    // Fold into [-pi/2, pi/2]
    emit!(f, LocalGet(1), F64Const(std::f64::consts::FRAC_PI_2.into()), F64Gt, If(BlockType::Empty));
    emit!(f, F64Const(std::f64::consts::PI.into()), LocalGet(1), F64Sub, LocalSet(1), Else, LocalGet(1));
    emit!(f, F64Const((-std::f64::consts::FRAC_PI_2).into()), F64Lt, If(BlockType::Empty));
    emit!(f, F64Const((-std::f64::consts::PI).into()), LocalGet(1), F64Sub, LocalSet(1), End, End);

    // r2 = r * r; r * (1 + r2 * (-1/6 + r2 * (1/120 + r2 * (-1/5040 + r2 * (1/362880 - r2 / 39916800)))))
    emit!(f, LocalGet(1), LocalGet(1), F64Mul, LocalSet(2));

    emit!(f, LocalGet(1), F64Const(1.0.into()), LocalGet(2), F64Const((-1.0 / 6.0).into()));
    emit!(f, LocalGet(2), F64Const((1.0 / 120.0).into()), LocalGet(2), F64Const((-1.0 / 5040.0).into()));
    emit!(f, LocalGet(2), F64Const((1.0 / 362_880.0).into()), LocalGet(2));
    emit!(f, F64Const((-1.0 / 39_916_800.0).into()), F64Mul, F64Add, F64Mul, F64Add, F64Mul, F64Add);
    emit!(f, F64Mul, F64Add, F64Mul, F64Add, F64Mul, End);
    f
}

struct EnvIds {
    fn_alloc: u32,
    fn_read_stdin: u32,
    fn_write_out: u32,
    fn_write_err: u32,
    fn_sin: u32,
    fn_append_f64: u32,
    fn_append_u64: u32,
    fn_parse_floats: u32,
    fn_compose_call: Option<u32>,
    fn_cas_get: Option<u32>,
}

struct ExprVarSlots<'a> {
    vars: &'a [(&'a str, u32)],
    cas_base_local: Option<(u32, u32)>, // (ptr_local, count)
    fir_ctx: Option<(u32, u32, u32, u32)>, // (x_base_local, idx_local, cas_ptr_local, cas_count)
}

fn emit_expr(
    f: &mut Function,
    e: &Expr,
    ids: &EnvIds,
    slots: &ExprVarSlots<'_>,
    scratch_f64: u32,
) -> Result<(), String> {
    match e {
        Expr::Num(v) => emit!(f, F64Const((*v).into())),
        Expr::Var(name) => {
            let Some(&(_, loc)) = slots.vars.iter().find(|&&(k, _)| k == name.as_str()) else {
                let allowed: Vec<&str> = slots.vars.iter().map(|&(k, _)| k).collect();
                return Err(format!("KernelUnknownVar: unknown variable '{name}' (available: {allowed:?})"));
            };
            emit!(f, LocalGet(loc));
        }
        Expr::Neg(inner) => { emit_expr(f, inner, ids, slots, scratch_f64)?; emit!(f, F64Neg); }
        Expr::Bin(op, a, b) => {
            emit_expr(f, a, ids, slots, scratch_f64)?;
            emit_expr(f, b, ids, slots, scratch_f64)?;
            match op {
                BinOp::Add => emit!(f, F64Add),
                BinOp::Sub => emit!(f, F64Sub),
                BinOp::Mul => emit!(f, F64Mul),
                BinOp::Div => {
                    let (sa, sb) = (scratch_f64, scratch_f64 + 1);
                    emit!(f, LocalSet(sb), LocalSet(sa), LocalGet(sb), F64Abs, F64Const(1.0e-30.into()), F64Lt);
                    emit!(f, If(BlockType::Result(ValType::F64)), F64Const(0.0.into()), Else, LocalGet(sa), LocalGet(sb), F64Div, End);
                }
                BinOp::Rem => {
                    let (sa, sb) = (scratch_f64, scratch_f64 + 1);
                    emit!(f, LocalSet(sb), LocalSet(sa), LocalGet(sb), F64Abs, F64Const(1.0e-30.into()), F64Lt);
                    emit!(f, If(BlockType::Result(ValType::F64)), F64Const(0.0.into()), Else, LocalGet(sa), LocalGet(sa), LocalGet(sb));
                    emit!(f, F64Div, F64Floor, LocalGet(sb), F64Mul, F64Sub, End);
                }
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
                    match op {
                        BinOp::Lt => f.instruction(&Ins::F64Lt),
                        BinOp::Le => f.instruction(&Ins::F64Le),
                        BinOp::Gt => f.instruction(&Ins::F64Gt),
                        BinOp::Ge => f.instruction(&Ins::F64Ge),
                        BinOp::Eq => f.instruction(&Ins::F64Eq),
                        BinOp::Ne => f.instruction(&Ins::F64Ne),
                        _ => unreachable!(),
                    };
                    emit!(f, F64ConvertI32U);
                }
            }
        }
        Expr::Call(fname, args) => match (fname.as_str(), args.as_slice()) {
            ("sin", [a]) => { emit_expr(f, a, ids, slots, scratch_f64)?; emit!(f, Call(ids.fn_sin)); }
            ("cos", [a]) => {
                emit_expr(f, a, ids, slots, scratch_f64)?;
                emit!(f, F64Const(std::f64::consts::FRAC_PI_2.into()), F64Add, Call(ids.fn_sin));
            }
            ("abs", [a]) => { emit_expr(f, a, ids, slots, scratch_f64)?; emit!(f, F64Abs); }
            ("sqrt", [a]) => { emit_expr(f, a, ids, slots, scratch_f64)?; emit!(f, F64Const(0.0.into()), F64Max, F64Sqrt); }
            ("floor", [a]) => { emit_expr(f, a, ids, slots, scratch_f64)?; emit!(f, F64Floor); }
            ("ceil", [a]) => { emit_expr(f, a, ids, slots, scratch_f64)?; emit!(f, F64Ceil); }
            ("round", [a]) => { emit_expr(f, a, ids, slots, scratch_f64)?; emit!(f, F64Nearest); }
            ("min", [a, b]) => { emit_expr(f, a, ids, slots, scratch_f64)?; emit_expr(f, b, ids, slots, scratch_f64)?; emit!(f, F64Min); }
            ("max", [a, b]) => { emit_expr(f, a, ids, slots, scratch_f64)?; emit_expr(f, b, ids, slots, scratch_f64)?; emit!(f, F64Max); }
            ("clamp", [v, lo, hi]) => {
                emit_expr(f, v, ids, slots, scratch_f64)?;
                emit_expr(f, lo, ids, slots, scratch_f64)?;
                emit!(f, F64Max);
                emit_expr(f, hi, ids, slots, scratch_f64)?;
                emit!(f, F64Min);
            }
            ("if", [cond, t_br, f_br]) => {
                emit_expr(f, cond, ids, slots, scratch_f64)?;
                emit!(f, F64Const(0.0.into()), F64Ne, If(BlockType::Result(ValType::F64)));
                emit_expr(f, t_br, ids, slots, scratch_f64)?;
                emit!(f, Else);
                emit_expr(f, f_br, ids, slots, scratch_f64)?;
                emit!(f, End);
            }
            ("cas", [idx_e]) => {
                let Some((cas_ptr_loc, cnt)) = slots.cas_base_local else {
                    return Err("KernelCapabilityMissing: `cas(idx)` requires `cas=<sha256>:<count>` on `stream:`".into());
                };
                emit!(f, LocalGet(cas_ptr_loc));
                emit_expr(f, idx_e, ids, slots, scratch_f64)?;
                emit!(f, F64Const(0.0.into()), F64Max, F64Const(((cnt - 1) as f64).into()), F64Min);
                emit!(f, I32TruncSatF64U, I32Const(4), I32Mul, I32Add, F32Load(ma(2, 0)), F64PromoteF32);
            }
            ("fir", []) => {
                let Some((x_base_loc, idx_loc, cas_ptr_loc, cnt)) = slots.fir_ctx else {
                    return Err(
                        "KernelCapabilityMissing: `fir()` requires `cas=<sha256>:<count>` on `stream:`"
                            .into(),
                    );
                };
                // Unroll for small taps (<= 16) or inline tap loop using scratch_f64:
                emit!(f, F64Const(0.0.into()), LocalSet(scratch_f64));
                for k in 0..cnt.min(64) {
                    emit!(f, LocalGet(idx_loc), I32Const(k as i32), I32GeS, If(BlockType::Empty));
                    emit!(f, LocalGet(scratch_f64), LocalGet(x_base_loc), LocalGet(idx_loc));
                    emit!(f, I32Const(k as i32), I32Sub, I32Const(8), I32Mul, I32Add, F64Load(ma(3, 0)));
                    emit!(f, LocalGet(cas_ptr_loc), F32Load(ma(2, (k * 4) as u64)), F64PromoteF32);
                    emit!(f, F64Mul, F64Add, LocalSet(scratch_f64), End);
                }
                emit!(f, LocalGet(scratch_f64));
            }
            _ => {
                if fname == "fir" {
                    return Err(format!(
                        "KernelSyntaxError: `fir()` takes 0 arguments (got {}) and convolves input `x` with `cas=<64hex_sha256>:<tap_count>` little-endian f32 taps",
                        args.len()
                    ));
                }
                return Err(format!(
                    "KernelUnknownFunc: unsupported function `{fname}` with {} arg(s) (supported: sin(x), cos(x), sqrt(x), abs(x), floor(x), ceil(x), round(x), min(a,b), max(a,b), clamp(x,lo,hi), if(c,t,f), cas(idx), fir())",
                    args.len()
                ));
            }
        },
    }
    Ok(())
}

/// Helper: build `cabi_realloc(old_ptr, old_sz, align, new_sz) -> i32` using global 0 (`HEAP_PTR`).
fn build_cabi_realloc_fn() -> Function {
    // params: 0=old_ptr, 1=old_sz, 2=align, 3=new_sz; locals: 4=aligned_ptr, 5=end_ptr, 6=need_pages, 7=i
    let mut f = Function::new([(4, ValType::I32)]);
    // align = max(align, 4); aligned_ptr = (HEAP + align - 1) & !(align - 1)
    emit!(f, LocalGet(2), I32Const(4), I32LtU, If(BlockType::Empty), I32Const(4), LocalSet(2), End);

    emit!(f, GlobalGet(0), LocalGet(2), I32Add, I32Const(1), I32Sub, I32Const(0), LocalGet(2), I32Sub);
    emit!(f, I32And, LocalSet(4));

    emit!(f, LocalGet(4), LocalGet(3), I32Add, LocalSet(5));

    // Grow memory if end_ptr > memory.size * 65536
    emit!(f, LocalGet(5), MemorySize(0), I32Const(16), I32Shl, I32GtU, If(BlockType::Empty));
    emit!(f, LocalGet(5), MemorySize(0), I32Const(16), I32Shl, I32Sub, I32Const(65535), I32Add);
    emit!(f, I32Const(16), I32ShrU, MemoryGrow(0), I32Const(-1), I32Eq, If(BlockType::Empty));
    emit!(f, Unreachable, End, End);

    emit!(f, LocalGet(5), GlobalSet(0));

    // Copy min(old_sz, new_sz) bytes if old_ptr != 0 && old_sz > 0
    emit!(f, LocalGet(0), I32Const(0), I32Ne, LocalGet(1), I32Const(0), I32GtU, I32And);
    emit!(f, If(BlockType::Empty), LocalGet(4), LocalGet(0), LocalGet(1), LocalGet(3), LocalGet(1));
    emit!(f, LocalGet(3), I32LtU, Select, MemoryCopy { src_mem: 0, dst_mem: 0 }, End);

    emit!(f, LocalGet(4), End);
    f
}

/// `read_all_stdin() -> i64` (`(ptr as u64) | ((len as u64) << 32)`).
fn build_read_all_stdin_fn(
    imp_get_stdin: u32,
    imp_blocking_read: u32,
    imp_drop_in: u32,
    imp_drop_err: u32,
    fn_realloc: u32,
) -> Function {
    // locals: 0=h_in, 1=buf_ptr, 2=buf_len, 3=buf_cap, 4=chunk_ptr, 5=chunk_len, 6=new_cap
    let mut f = Function::new([(7, ValType::I32)]);
    emit!(f, Call(imp_get_stdin), LocalSet(0), I32Const(4096), LocalSet(3), I32Const(0), I32Const(0));
    emit!(f, I32Const(8), LocalGet(3), Call(fn_realloc), LocalSet(1));

    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty), LocalGet(0), I64Const(16384));
    emit!(f, I32Const(RET0 as i32), Call(imp_blocking_read));

    // Check `u8` discriminant at RET0 (`result<list<u8>, stream-error>`)
    emit!(f, I32Const(RET0 as i32), I32Load8U(ma(0, 0)), I32Const(0), I32Ne, If(BlockType::Empty));
    // If stream-error `u8` tag == 0 (last-operation-failed), drop error resource at RET0+8
    emit!(f, I32Const(RET0 as i32), I32Load8U(ma(0, 4)), I32Const(0), I32Eq, If(BlockType::Empty));
    emit!(f, I32Const(RET0 as i32), I32Load(ma(2, 8)), Call(imp_drop_err), End, Br(2), End);

    emit!(f, I32Const(RET0 as i32), I32Load(ma(2, 4)), LocalSet(4), I32Const(RET0 as i32));
    emit!(f, I32Load(ma(2, 8)), LocalTee(5), I32Eqz, BrIf(1));

    // Ensure buf_len + chunk_len <= buf_cap
    emit!(f, LocalGet(2), LocalGet(5), I32Add, LocalGet(3), I32GtU, If(BlockType::Empty), LocalGet(3));
    emit!(f, I32Const(2), I32Mul, LocalGet(2), LocalGet(5), I32Add, I32Const(4096), I32Add, LocalTee(6));
    emit!(f, LocalGet(3), I32Const(2), I32Mul, LocalGet(6), I32GtU, Select, LocalSet(6));

    emit!(f, LocalGet(1), LocalGet(2), I32Const(8), LocalGet(6), Call(fn_realloc), LocalSet(1));
    emit!(f, LocalGet(6), LocalSet(3), End);

    // Copy chunk into buf_ptr + buf_len
    emit!(f, LocalGet(1), LocalGet(2), I32Add, LocalGet(4), LocalGet(5));
    emit!(f, MemoryCopy { src_mem: 0, dst_mem: 0 }, LocalGet(2), LocalGet(5), I32Add, LocalSet(2), Br(0));
    emit!(f, End, End);

    emit!(f, LocalGet(0), Call(imp_drop_in));

    emit!(f, LocalGet(1), I64ExtendI32U, LocalGet(2), I64ExtendI32U, I64Const(32), I64Shl, I64Or, End);
    f
}

/// `write_stream_all(ptr: i32, len: i32)` for stdout or stderr (`<= 4096`-byte chunks).
fn build_write_stream_fn(
    imp_get_stream: u32,
    imp_write_flush: u32,
    imp_drop_out: u32,
    imp_drop_err: u32,
) -> Function {
    // params: 0=ptr, 1=len; locals: 2=h_out, 3=off, 4=chunk
    let mut f = Function::new([(3, ValType::I32)]);
    emit!(f, Call(imp_get_stream), LocalSet(2));

    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty), LocalGet(3), LocalGet(1), I32GeU);
    emit!(f, BrIf(1));

    emit!(f, LocalGet(1), LocalGet(3), I32Sub, LocalTee(4), I32Const(4096), I32GtU);
    emit!(f, If(BlockType::Empty), I32Const(4096), LocalSet(4), End);

    emit!(f, LocalGet(2), LocalGet(0), LocalGet(3), I32Add, LocalGet(4), I32Const(RET1 as i32));
    emit!(f, Call(imp_write_flush));

    emit!(f, I32Const(RET1 as i32), I32Load8U(ma(0, 0)), I32Const(0), I32Ne, If(BlockType::Empty));
    emit!(f, I32Const(RET1 as i32), I32Load8U(ma(0, 4)), I32Const(0), I32Eq, If(BlockType::Empty));
    emit!(f, I32Const(RET1 as i32), I32Load(ma(2, 8)), Call(imp_drop_err), End, Br(2), End);

    emit!(f, LocalGet(3), LocalGet(4), I32Add, LocalSet(3), Br(0), End, End);

    emit!(f, LocalGet(2), Call(imp_drop_out), End);
    f
}

/// `append_u64_ascii(dst_ptr: i32, val: i64) -> i32` (returns updated `dst_ptr`).
fn build_append_u64_fn() -> Function {
    // params: 0=dst(i32), 1=val(i64); locals: 2=tmp_len(i32), 3=digit(i32)
    let mut f = Function::new([(2, ValType::I32)]);
    emit!(f, LocalGet(1), I64Eqz, If(BlockType::Empty), LocalGet(0), I32Const(b'0' as i32));
    emit!(f, I32Store8(ma(0, 0)), LocalGet(0), I32Const(1), I32Add, Return, End);

    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty), LocalGet(1), I64Eqz, BrIf(1));
    emit!(f, I32Const(DIGITS_BUF), LocalGet(2), I32Add, LocalGet(1), I64Const(10), I64RemU, I32WrapI64);
    emit!(f, I32Const(b'0' as i32), I32Add, I32Store8(ma(0, 0)), LocalGet(1), I64Const(10), I64DivU);
    emit!(f, LocalSet(1), LocalGet(2), I32Const(1), I32Add, LocalSet(2), Br(0), End, End);

    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty), LocalGet(2), I32Eqz, BrIf(1));
    emit!(f, LocalGet(2), I32Const(1), I32Sub, LocalSet(2), LocalGet(0), I32Const(DIGITS_BUF));
    emit!(f, LocalGet(2), I32Add, I32Load8U(ma(0, 0)), I32Store8(ma(0, 0)), LocalGet(0), I32Const(1));
    emit!(f, I32Add, LocalSet(0), Br(0), End, End);
    emit!(f, LocalGet(0), End);
    f
}

/// `append_f64_4dec(dst_ptr: i32, val: f64) -> i32` (total fixed-4-decimal formatter).
fn build_append_f64_fn(fn_append_u64: u32) -> Function {
    // params: 0=dst(i32), 1=val(f64); locals: 2=scaled(i64), 3=frac(i32)
    let mut f = Function::new([(1, ValType::I64), (1, ValType::I32)]);
    // NaN -> 0.0
    emit!(f, LocalGet(1), LocalGet(1), F64Ne, If(BlockType::Empty), F64Const(0.0.into()), LocalSet(1));
    emit!(f, End);

    // Clamp to [-1e12, 1e12]
    emit!(f, LocalGet(1), F64Const((-1.0e12).into()), F64Max, F64Const(1.0e12.into()), F64Min);
    emit!(f, LocalSet(1));

    // Negative check (`val < -0.00005` so `-0.0` formats cleanly as `0.0000`)
    emit!(f, LocalGet(1), F64Const((-0.00005).into()), F64Lt, If(BlockType::Empty), LocalGet(0));
    emit!(f, I32Const(b'-' as i32), I32Store8(ma(0, 0)), LocalGet(0), I32Const(1), I32Add, LocalSet(0));
    emit!(f, End);

    emit!(f, LocalGet(1), F64Abs, F64Const(10000.0.into()), F64Mul, F64Nearest, I64TruncSatF64U);
    emit!(f, LocalSet(2));

    emit!(f, LocalGet(0), LocalGet(2), I64Const(10000), I64DivU, Call(fn_append_u64), LocalSet(0));

    emit!(f, LocalGet(0), I32Const(b'.' as i32), I32Store8(ma(0, 0)));

    emit!(f, LocalGet(2), I64Const(10000), I64RemU, I32WrapI64, LocalSet(3));

    for (off, div) in [(1u64, 1000), (2, 100), (3, 10), (4, 1)] {
        emit!(f, LocalGet(0), LocalGet(3));
        if div > 1 {
            emit!(f, I32Const(div), I32DivU);
        }
        emit!(f, I32Const(10), I32RemU, I32Const(b'0' as i32), I32Add, I32Store8(ma(0, off)));
    }

    emit!(f, LocalGet(0), I32Const(5), I32Add, End);
    f
}

/// `parse_floats(in_ptr: i32, in_len: i32) -> i64` (`(arr_ptr as u64) | ((count as u64) << 32)`).
fn build_parse_floats_fn(fn_realloc: u32) -> Function {
    // params: 0=in_ptr, 1=in_len
    // locals: 2=pos, 3=arr_ptr, 4=cnt, 5=cap, 6=ch, 7=neg, 8=has_dig (i32)
    //         9=val(f64), 10=scale(f64)
    let mut f = Function::new([(7, ValType::I32), (2, ValType::F64)]);
    emit!(f, I32Const(256), LocalSet(5), I32Const(0), I32Const(0), I32Const(8), I32Const(256 * 8));
    emit!(f, Call(fn_realloc), LocalSet(3));

    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty), LocalGet(2), LocalGet(1), I32GeU);
    emit!(f, BrIf(1));

    emit!(f, LocalGet(0), LocalGet(2), I32Add, I32Load8U(ma(0, 0)), LocalSet(6));

    // Check if start of number: '0'..'9' or ('-'/'+' followed by digit/'.') or ('.' followed by digit)
    emit!(f, I32Const(0), LocalSet(7), I32Const(0), LocalSet(8));

    emit!(f, LocalGet(6), I32Const(b'-' as i32), I32Eq, If(BlockType::Empty), I32Const(1), LocalSet(7));
    emit!(f, LocalGet(2), I32Const(1), I32Add, LocalSet(2), Else, LocalGet(6), I32Const(b'+' as i32));
    emit!(f, I32Eq, If(BlockType::Empty), LocalGet(2), I32Const(1), I32Add, LocalSet(2), End, End);

    emit!(f, F64Const(0.0.into()), LocalSet(9));

    // Integer digits loop
    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty), LocalGet(2), LocalGet(1), I32GeU);
    emit!(f, BrIf(1), LocalGet(0), LocalGet(2), I32Add, I32Load8U(ma(0, 0)), I32Const(b'0' as i32));
    emit!(f, I32Sub, LocalTee(6), I32Const(10), I32GeU, BrIf(1));

    emit!(f, I32Const(1), LocalSet(8), LocalGet(9), F64Const(10.0.into()), F64Mul, LocalGet(6));
    emit!(f, F64ConvertI32U, F64Add, LocalSet(9), LocalGet(2), I32Const(1), I32Add, LocalSet(2), Br(0));
    emit!(f, End, End);

    // Optional fractional part after '.'
    emit!(f, LocalGet(2), LocalGet(1), I32LtU, If(BlockType::Empty), LocalGet(0), LocalGet(2), I32Add);
    emit!(f, I32Load8U(ma(0, 0)), I32Const(b'.' as i32), I32Eq, If(BlockType::Empty), LocalGet(2));
    emit!(f, I32Const(1), I32Add, LocalSet(2), F64Const(0.1.into()), LocalSet(10));

    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty), LocalGet(2), LocalGet(1), I32GeU);
    emit!(f, BrIf(1), LocalGet(0), LocalGet(2), I32Add, I32Load8U(ma(0, 0)), I32Const(b'0' as i32));
    emit!(f, I32Sub, LocalTee(6), I32Const(10), I32GeU, BrIf(1));

    emit!(f, I32Const(1), LocalSet(8), LocalGet(9), LocalGet(6), F64ConvertI32U, LocalGet(10), F64Mul);
    emit!(f, F64Add, LocalSet(9), LocalGet(10), F64Const(0.1.into()), F64Mul, LocalSet(10), LocalGet(2));
    emit!(f, I32Const(1), I32Add, LocalSet(2), Br(0), End, End, End, End);

    emit!(f, LocalGet(8), If(BlockType::Empty));
    // Grow arr if cnt >= cap
    emit!(f, LocalGet(4), LocalGet(5), I32GeU, If(BlockType::Empty), LocalGet(3), LocalGet(5));
    emit!(f, I32Const(8), I32Mul, I32Const(8), LocalGet(5), I32Const(2), I32Mul, LocalTee(5));
    emit!(f, I32Const(8), I32Mul, Call(fn_realloc), LocalSet(3), End);

    emit!(f, LocalGet(3), LocalGet(4), I32Const(8), I32Mul, I32Add, LocalGet(7));
    emit!(f, If(BlockType::Result(ValType::F64)), LocalGet(9), F64Neg, Else, LocalGet(9), End);
    emit!(f, F64Store(ma(3, 0)), LocalGet(4), I32Const(1), I32Add, LocalSet(4), Else);
    // Advance pos by 1 if we didn't already consume '+'/'-'
    emit!(f, LocalGet(7), I32Eqz, If(BlockType::Empty), LocalGet(2), I32Const(1), I32Add, LocalSet(2));
    emit!(f, End, End);

    emit!(f, Br(0), End, End);

    emit!(f, LocalGet(3), I64ExtendI32U, LocalGet(4), I64ExtendI32U, I64Const(32), I64Shl, I64Or, End);
    f
}

fn emit_copy_static(f: &mut Function, dst_local: u32, (s_ptr, s_len): (i32, i32)) {
    emit!(f, LocalGet(dst_local), I32Const(s_ptr), I32Const(s_len));
    emit!(f, MemoryCopy { src_mem: 0, dst_mem: 0 }, LocalGet(dst_local), I32Const(s_len), I32Add);
    emit!(f, LocalSet(dst_local));
}

/// Compile a zero-`rustc` functional kernel (`pipe:`, `stream:`, `shader:`) directly into a
/// spec-compliant `WASIp2` component byte vector (`wasi:cli/command@0.2.0`).
pub fn compile_zero_rustc_wasip2(source: &str) -> Result<(Vec<u8>, f64), String> {
    if crate::wasm_static_codegen::is_zero_rustc_markup_source(source) {
        return crate::wasm_static_codegen::compile_zero_rustc_markup_wasip2(source);
    }
    if crate::wasm_imperative_codegen::is_zero_rustc_imperative_source(source) {
        return crate::wasm_imperative_codegen::compile_zero_rustc_imperative_wasip2(source);
    }
    let t0 = Instant::now();
    let ir = parse_kernel_ir(source)?;
    let mode = match &ir {
        KernelIr::Pipe { .. } => WorldMode::Compose,
        KernelIr::Stream {
            cas_spec: Some(_), ..
        } => WorldMode::Cas,
        _ => WorldMode::Pure,
    };

    let mut types = TypeSection::new();
    types.ty().function([], [ValType::I32]); // 0: get-std* / run
    types.ty().function([ValType::I32], []); // 1: resource-drop
    types.ty().function([ValType::I32, ValType::I64, ValType::I32], []); // 2: blocking-read
    types.ty().function([ValType::I32; 4], []); // 3: blocking-write-and-flush
    types.ty().function([ValType::I32; 4], [ValType::I32]); // 4: cabi_realloc
    types.ty().function([], [ValType::I64]); // 5: read_all_stdin
    types.ty().function([ValType::I32; 2], []); // 6: write_out / write_err
    types.ty().function([ValType::F64], [ValType::F64]); // 7: sin
    types.ty().function([ValType::I32, ValType::I64], [ValType::I32]); // 8: append_u64
    types.ty().function([ValType::I32, ValType::F64], [ValType::I32]); // 9: append_f64
    types.ty().function([ValType::I32; 2], [ValType::I64]); // 10: parse_floats
    types.ty().function([ValType::I32; 5], []); // 11: compose::call / cas::get

    let fn_ty = wasm_encoder::EntityType::Function;
    let mut imports = ImportSection::new();
    for name in ["stdin", "stdout", "stderr"] {
        imports.import(&format!("wasi:cli/{name}@0.2.0"), &format!("get-{name}"), fn_ty(0));
    }
    imports.import("wasi:io/streams@0.2.0", "[method]input-stream.blocking-read", fn_ty(2));
    imports.import("wasi:io/streams@0.2.0", "[method]output-stream.blocking-write-and-flush", fn_ty(3));
    imports.import("wasi:io/streams@0.2.0", "[resource-drop]input-stream", fn_ty(1));
    imports.import("wasi:io/streams@0.2.0", "[resource-drop]output-stream", fn_ty(1));
    imports.import("wasi:io/error@0.2.0", "[resource-drop]error", fn_ty(1));
    let mut next_fn: u32 = 8;
    let fn_compose_call = (mode == WorldMode::Compose).then(|| {
        let id = next_fn;
        next_fn += 1;
        imports.import("askel:tools/compose@0.1.0", "call", fn_ty(11));
        id
    });
    let fn_cas_get = (mode == WorldMode::Cas).then(|| {
        let id = next_fn;
        next_fn += 1;
        imports.import("askel:blobs/cas@0.1.0", "get", fn_ty(11));
        id
    });

    let [fn_alloc, fn_read_stdin, fn_write_out, fn_write_err, fn_sin, fn_append_u64, fn_append_f64, fn_parse_floats, fn_run] =
        std::array::from_fn(|k| next_fn + k as u32);
    let ids = EnvIds {
        fn_alloc, fn_read_stdin, fn_write_out, fn_write_err, fn_sin,
        fn_append_f64, fn_append_u64, fn_parse_floats, fn_compose_call, fn_cas_get,
    };

    let mut funcs = FunctionSection::new();
    for ty_idx in [4, 5, 6, 6, 7, 8, 9, 10, 0] {
        funcs.function(ty_idx);
    }

    let mut pool = StaticPool::new();
    let run_body = build_run_body(&ir, &ids, &mut pool)?;
    let heap_start = ((STATIC_DATA_BASE as usize + pool.buf.len() + 63) & !63)
        .max(INITIAL_HEAP_BASE as usize) as i32;

    let mut memories = MemorySection::new();
    memories.memory(MemoryType { minimum: 2, maximum: Some(256), memory64: false, shared: false, page_size_log2: None });
    let mut globals = GlobalSection::new();
    globals.global(GlobalType { val_type: ValType::I32, mutable: true, shared: false }, &ConstExpr::i32_const(heap_start));
    let mut exports = ExportSection::new();
    exports.export("memory", ExportKind::Memory, 0);
    exports.export("cabi_realloc", ExportKind::Func, fn_alloc);
    exports.export("wasi:cli/run@0.2.0#run", ExportKind::Func, fn_run);

    let mut code = CodeSection::new();
    code.function(&build_cabi_realloc_fn());
    code.function(&build_read_all_stdin_fn(0, 3, 5, 7, fn_alloc));
    code.function(&build_write_stream_fn(1, 4, 6, 7));
    code.function(&build_write_stream_fn(2, 4, 6, 7));
    code.function(&build_sin_f64_fn());
    code.function(&build_append_u64_fn());
    code.function(&build_append_f64_fn(fn_append_u64));
    code.function(&build_parse_floats_fn(fn_alloc));
    code.function(&run_body);

    let mut data = DataSection::new();
    if !pool.buf.is_empty() {
        data.active(
            0,
            &ConstExpr::i32_const(STATIC_DATA_BASE as i32),
            pool.buf.into_iter(),
        );
    }

    let mut module = Module::new();
    module.section(&types);
    module.section(&imports);
    module.section(&funcs);
    module.section(&memories);
    module.section(&globals);
    module.section(&exports);
    module.section(&code);
    module.section(&data);
    let mut core_bytes = module.finish();

    let world_name = match mode {
        WorldMode::Pure => "pure-cmd",
        WorldMode::Compose => "compose-cmd",
        WorldMode::Cas => "cas-cmd",
    };
    let mut resolve = Resolve::default();
    let pkg_id = resolve
        .push_source("askel_kernel.wit", INLINE_WIT_BASE)
        .map_err(|e| format!("WIT resolve error: {e:#}"))?;
    let world_id = resolve
        .select_world(&[pkg_id], Some(world_name))
        .map_err(|e| format!("WIT select_world({world_name}): {e:#}"))?;
    embed_component_metadata(&mut core_bytes, &resolve, world_id, StringEncoding::UTF8, false)
        .map_err(|e| format!("embed_component_metadata: {e:#}"))?;
    let comp_bytes = ComponentEncoder::default()
        .module(&core_bytes)
        .map_err(|e| format!("ComponentEncoder::module: {e:#}"))?
        .validate(true)
        .encode()
        .map_err(|e| format!("ComponentEncoder::encode: {e:#}"))?;

    Ok((comp_bytes, t0.elapsed().as_secs_f64() * 1000.0))
}

fn emit_alloc(f: &mut Function, fn_alloc: u32, size_expr_fn: impl FnOnce(&mut Function)) {
    emit!(f, I32Const(0), I32Const(0), I32Const(8));
    size_expr_fn(f);
    emit!(f, Call(fn_alloc));
}

fn build_run_body(ir: &KernelIr, ids: &EnvIds, pool: &mut StaticPool) -> Result<Function, String> {
    match ir {
        KernelIr::Pipe { stages } => {
            let call_id = ids.fn_compose_call.unwrap();
            // locals: 0=pack(i64), 1=cur_ptr(i32), 2=cur_len(i32)
            let mut f = Function::new([(1, ValType::I64), (2, ValType::I32)]);
            emit!(f, Call(ids.fn_read_stdin), LocalTee(0), I32WrapI64, LocalSet(1), LocalGet(0));
            emit!(f, I64Const(32), I64ShrU, I32WrapI64, LocalSet(2));

            for stage in stages {
                let (s_ptr, s_len) = pool.intern(stage.as_bytes());
                emit!(f, I32Const(s_ptr), I32Const(s_len), LocalGet(1), LocalGet(2));
                emit!(f, I32Const(RET0 as i32), Call(call_id));

                emit!(f, I32Const(RET0 as i32), I32Load8U(ma(0, 0)), I32Const(0), I32Ne);
                emit!(f, If(BlockType::Empty), I32Const(RET0 as i32), I32Load(ma(2, 4)));
                emit!(f, I32Const(RET0 as i32), I32Load(ma(2, 8)), Call(ids.fn_write_err), I32Const(1));
                emit!(f, Return, End);

                emit!(f, I32Const(RET0 as i32), I32Load(ma(2, 4)), LocalSet(1), I32Const(RET0 as i32));
                emit!(f, I32Load(ma(2, 8)), LocalSet(2));
            }

            emit!(f, LocalGet(1), LocalGet(2), Call(ids.fn_write_out), I32Const(0), End);
            Ok(f)
        }

        KernelIr::HexEncode => {
            let (hex_lut, _) = pool.intern(b"0123456789abcdef");
            // locals: 0=pack(i64), 1=in_ptr, 2=in_len, 3=out_ptr, 4=i, 5=byte
            let mut f = Function::new([(1, ValType::I64), (5, ValType::I32)]);
            emit!(f, Call(ids.fn_read_stdin), LocalTee(0), I32WrapI64, LocalSet(1), LocalGet(0));
            emit!(f, I64Const(32), I64ShrU, I32WrapI64, LocalSet(2));

            emit_alloc(&mut f, ids.fn_alloc, |f| {
                emit!(f, LocalGet(2), I32Const(2), I32Mul, I32Const(4), I32Add);
            });
            emit!(f, LocalSet(3));

            emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty), LocalGet(4), LocalGet(2), I32GeU);
            emit!(f, BrIf(1));

            emit!(f, LocalGet(1), LocalGet(4), I32Add, I32Load8U(ma(0, 0)), LocalSet(5));

            // high nibble
            emit!(f, LocalGet(3), LocalGet(4), I32Const(2), I32Mul, I32Add, I32Const(hex_lut));
            emit!(f, LocalGet(5), I32Const(4), I32ShrU, I32Add, I32Load8U(ma(0, 0)), I32Store8(ma(0, 0)));

            // low nibble
            emit!(f, LocalGet(3), LocalGet(4), I32Const(2), I32Mul, I32Add, I32Const(hex_lut));
            emit!(f, LocalGet(5), I32Const(15), I32And, I32Add, I32Load8U(ma(0, 0)), I32Store8(ma(0, 1)));

            emit!(f, LocalGet(4), I32Const(1), I32Add, LocalSet(4), Br(0), End, End);

            emit!(f, LocalGet(3), LocalGet(2), I32Const(2), I32Mul, Call(ids.fn_write_out));
            emit!(f, I32Const(0), End);
            Ok(f)
        }

        KernelIr::HexDecode => {
            let err_s = pool.intern(b"InvalidHexInput");
            // locals: 0=pack(i64), 1=in_ptr, 2=in_len, 3=out_ptr, 4=out_len, 5=i, 6=ch, 7=nib, 8=hi, 9=have_hi
            let mut f = Function::new([(1, ValType::I64), (9, ValType::I32)]);
            emit!(f, Call(ids.fn_read_stdin), LocalTee(0), I32WrapI64, LocalSet(1), LocalGet(0));
            emit!(f, I64Const(32), I64ShrU, I32WrapI64, LocalSet(2));

            emit_alloc(&mut f, ids.fn_alloc, |f| {
                emit!(f, LocalGet(2), I32Const(4), I32Add);
            });
            emit!(f, LocalSet(3));

            emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty), LocalGet(5), LocalGet(2), I32GeU);
            emit!(f, BrIf(1));

            emit!(f, LocalGet(1), LocalGet(5), I32Add, I32Load8U(ma(0, 0)), LocalSet(6), LocalGet(5));
            emit!(f, I32Const(1), I32Add, LocalSet(5));

            // Skip whitespace (<= 32)
            emit!(f, LocalGet(6), I32Const(32), I32LeU, BrIf(0));

            // Decode nibble: '0'..'9' -> 0..9, 'a'..'f' -> 10..15, 'A'..'F' -> 10..15, else -1
            emit!(f, I32Const(-1), LocalSet(7));

            emit!(f, LocalGet(6), I32Const(b'0' as i32), I32Sub, I32Const(10), I32LtU);
            emit!(f, If(BlockType::Empty), LocalGet(6), I32Const(b'0' as i32), I32Sub, LocalSet(7), Else);
            emit!(f, LocalGet(6), I32Const(0x20), I32Or, I32Const(b'a' as i32), I32Sub, I32Const(6));
            emit!(f, I32LtU, If(BlockType::Empty), LocalGet(6), I32Const(0x20), I32Or);
            emit!(f, I32Const((b'a' - 10) as i32), I32Sub, LocalSet(7), End, End);

            emit!(f, LocalGet(7), I32Const(0), I32LtS, If(BlockType::Empty), I32Const(err_s.0));
            emit!(f, I32Const(err_s.1), Call(ids.fn_write_err), I32Const(1), Return, End);

            emit!(f, LocalGet(9), If(BlockType::Empty), LocalGet(3), LocalGet(4), I32Add, LocalGet(8));
            emit!(f, I32Const(4), I32Shl, LocalGet(7), I32Or, I32Store8(ma(0, 0)), LocalGet(4));
            emit!(f, I32Const(1), I32Add, LocalSet(4), I32Const(0), LocalSet(9), Else, LocalGet(7));
            emit!(f, LocalSet(8), I32Const(1), LocalSet(9), End);

            emit!(f, Br(0), End, End);

            emit!(f, LocalGet(9), If(BlockType::Empty), I32Const(err_s.0), I32Const(err_s.1));
            emit!(f, Call(ids.fn_write_err), I32Const(1), Return, End);

            emit!(f, LocalGet(3), LocalGet(4), Call(ids.fn_write_out), I32Const(0), End);
            Ok(f)
        }

        KernelIr::Shader { width, height, r, g, b } => {
            let p6_pre = pool.intern(b"P6\n# state: {\"t\":");
            let p6_mid = pool.intern(format!("}}\n{width} {height}\n255\n").as_bytes());
            // i32: 0=in_ptr, 1=in_len, 2=out_ptr, 3=dst, 4=ix, 5=iy, 6=arr_ptr, 7=arr_cnt; i64: 8=pack; f64: 9..17=x,y,w,h,u,v,t,sc0,sc1
            let mut f = Function::new([(8, ValType::I32), (1, ValType::I64), (9, ValType::F64)]);
            emit!(f, Call(ids.fn_read_stdin), LocalTee(8), I32WrapI64, LocalSet(0), LocalGet(8), I64Const(32), I64ShrU, I32WrapI64, LocalSet(1));
            emit!(f, LocalGet(0), LocalGet(1), Call(ids.fn_parse_floats), LocalTee(8), I32WrapI64, LocalSet(6), LocalGet(8), I64Const(32), I64ShrU, I32WrapI64, LocalTee(7));
            emit!(f, I32Const(0), I32GtU, If(BlockType::Empty), LocalGet(6), LocalGet(7), I32Const(1), I32Sub, I32Const(8), I32Mul, I32Add, F64Load(ma(3, 0)), LocalSet(15), End);

            let rgb_bytes = (width * height * 3) as i32;
            emit_alloc(&mut f, ids.fn_alloc, |f| emit!(f, I32Const(rgb_bytes + 128)));
            emit!(f, LocalTee(2), LocalSet(3));
            emit_copy_static(&mut f, 3, p6_pre);
            emit!(f, LocalGet(3), LocalGet(15), Call(ids.fn_append_f64), LocalSet(3));
            emit_copy_static(&mut f, 3, p6_mid);
            emit!(f, F64Const((*width as f64).into()), LocalSet(11), F64Const((*height as f64).into()), LocalSet(12));

            let var_map = [("x", 9u32), ("y", 10), ("w", 11), ("h", 12), ("u", 13), ("v", 14), ("t", 15)];
            let slots = ExprVarSlots { vars: &var_map, cas_base_local: None, fir_ctx: None };
            let (w_denom, h_denom) = ((*width as f64 - 1.0).max(1.0), (*height as f64 - 1.0).max(1.0));

            emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty), LocalGet(5), I32Const(*height as i32), I32GeU, BrIf(1));
            emit!(f, LocalGet(5), F64ConvertI32U, LocalTee(10), F64Const((1.0 / h_denom).into()), F64Mul, LocalSet(14));
            emit!(f, I32Const(0), LocalSet(4), Block(BlockType::Empty), Loop(BlockType::Empty), LocalGet(4), I32Const(*width as i32), I32GeU, BrIf(1));
            emit!(f, LocalGet(4), F64ConvertI32U, LocalTee(9), F64Const((1.0 / w_denom).into()), F64Mul, LocalSet(13));
            for (ch_off, ch_expr) in [(0u64, r), (1, g), (2, b)] {
                emit!(f, LocalGet(3));
                emit_expr(&mut f, ch_expr, ids, &slots, 16)?;
                emit!(f, F64Nearest, F64Const(0.0.into()), F64Max, F64Const(255.0.into()), F64Min, I32TruncSatF64U, I32Store8(ma(0, ch_off)));
            }
            emit!(f, LocalGet(3), I32Const(3), I32Add, LocalSet(3), LocalGet(4), I32Const(1), I32Add, LocalSet(4), Br(0), End, End);
            emit!(f, LocalGet(5), I32Const(1), I32Add, LocalSet(5), Br(0), End, End);
            emit!(f, LocalGet(2), LocalGet(3), LocalGet(2), I32Sub, Call(ids.fn_write_out), I32Const(0), End);
            Ok(f)
        }
        KernelIr::Stream { inp, out, cas_spec, expr } => build_stream_run_body(*inp, *out, cas_spec.as_ref(), expr, ids, pool),
    }
}

fn build_stream_run_body(
    inp: StreamIn,
    out: StreamOut,
    cas_spec: Option<&(String, u32)>,
    expr: &Expr,
    ids: &EnvIds,
    pool: &mut StaticPool,
) -> Result<Function, String> {
    // locals:
    // i32: 0=in_ptr, 1=in_len, 2=x_ptr, 3=n_cnt, 4=y_ptr, 5=idx, 6=out_ptr, 7=dst, 8=cas_ptr
    // i64: 9=pack
    // f64: 10=x, 11=i_f, 12=n_f, 13=prev, 14=prev2, 15=y_prev, 16=y_prev2, 17=freq, 18=amp,
    //      19=v_min, 20=v_max, 21=v_sum, 22=v_sq, 23=v_peak, 24=cur_y, 25=sc0, 26=sc1
    let mut f = Function::new([
        (9, ValType::I32),
        (1, ValType::I64),
        (17, ValType::F64),
    ]);

    emit!(f, Call(ids.fn_read_stdin), LocalTee(9), I32WrapI64, LocalSet(0), LocalGet(9), I64Const(32));
    emit!(f, I64ShrU, I32WrapI64, LocalSet(1));

    // Optional CAS read (`cas=<sha256>:<count>`)
    let mut cas_base_local = None;
    let mut fir_ctx = None;
    if let Some((sha, cnt)) = cas_spec {
        let cas_fn = ids.fn_cas_get.unwrap();
        let (sha_p, sha_l) = pool.intern(sha.as_bytes());
        let mut req = [0u8; 12];
        req[8..12].copy_from_slice(&(cnt * 4).to_le_bytes());
        let (req_p, req_l) = pool.intern(&req);
        let short_err = pool.intern(b"CasShortRead");

        emit!(f, I32Const(sha_p), I32Const(sha_l), I32Const(req_p), I32Const(req_l));
        emit!(f, I32Const(RET0 as i32), Call(cas_fn));

        emit!(f, I32Const(RET0 as i32), I32Load8U(ma(0, 0)), I32Const(0), I32Ne, If(BlockType::Empty));
        emit!(f, I32Const(RET0 as i32), I32Load(ma(2, 4)), I32Const(RET0 as i32), I32Load(ma(2, 8)));
        emit!(f, Call(ids.fn_write_err), I32Const(1), Return, End);

        emit!(f, I32Const(RET0 as i32), I32Load(ma(2, 8)), I32Const((cnt * 4) as i32), I32LtU);
        emit!(f, If(BlockType::Empty), I32Const(short_err.0), I32Const(short_err.1));
        emit!(f, Call(ids.fn_write_err), I32Const(1), Return, End);

        emit!(f, I32Const(RET0 as i32), I32Load(ma(2, 4)), LocalSet(8));
        cas_base_local = Some((8u32, *cnt));
        fir_ctx = Some((2u32, 5u32, 8u32, *cnt));
    }

    // Decode input samples into `x_ptr` (`f64` array of length `n_cnt`)
    match inp {
        StreamIn::Csv => {
            emit!(f, LocalGet(0), LocalGet(1), Call(ids.fn_parse_floats), LocalTee(9), I32WrapI64);
            emit!(f, LocalSet(2), LocalGet(9), I64Const(32), I64ShrU, I32WrapI64, LocalSet(3));
        }
        StreamIn::Pcm => {
            emit!(f, LocalGet(1), I32Const(1), I32ShrU, LocalSet(3));
            emit_alloc(&mut f, ids.fn_alloc, |f| {
                emit!(f, LocalGet(3), I32Const(8), I32Mul, I32Const(8), I32Add);
            });
            emit!(f, LocalSet(2));

            emit!(f, I32Const(0), LocalSet(5), Block(BlockType::Empty), Loop(BlockType::Empty));
            emit!(f, LocalGet(5), LocalGet(3), I32GeU, BrIf(1));

            emit!(f, LocalGet(2), LocalGet(5), I32Const(8), I32Mul, I32Add);

            emit!(f, LocalGet(0), LocalGet(5), I32Const(2), I32Mul, I32Add, I32Load16S(ma(0, 0)));
            emit!(f, F64ConvertI32S, F64Const((1.0 / 32768.0).into()), F64Mul, F64Store(ma(3, 0)));

            emit!(f, LocalGet(5), I32Const(1), I32Add, LocalSet(5), Br(0), End, End);
        }
        StreamIn::Tone => {
            // Defaults: freq = 440.0 Hz, duration = 50.0 ms, amp = 0.5
            emit!(f, F64Const(440.0.into()), LocalSet(17), F64Const(50.0.into()));
            f.instruction(&Ins::LocalSet(25)); // duration_ms in sc0
            emit!(f, F64Const(0.5.into()), LocalSet(18));

            emit!(f, LocalGet(0), LocalGet(1), Call(ids.fn_parse_floats), LocalTee(9), I32WrapI64);
            f.instruction(&Ins::LocalSet(6)); // parsed_ptr
            emit!(f, LocalGet(9), I64Const(32), I64ShrU, I32WrapI64);
            f.instruction(&Ins::LocalSet(7)); // parsed_cnt

            emit!(f, LocalGet(7), I32Const(1), I32GeU, If(BlockType::Empty), LocalGet(6));
            emit!(f, F64Load(ma(3, 0)), F64Const(1.0.into()), F64Max, F64Const(22050.0.into()), F64Min);
            emit!(f, LocalSet(17), End);

            emit!(f, LocalGet(7), I32Const(2), I32GeU, If(BlockType::Empty), LocalGet(6));
            emit!(f, F64Load(ma(3, 8)), F64Const(1.0.into()), F64Max, F64Const(2000.0.into()), F64Min);
            emit!(f, LocalSet(25), End);

            emit!(f, LocalGet(7), I32Const(3), I32GeU, If(BlockType::Empty), LocalGet(6));
            emit!(f, F64Load(ma(3, 16)), F64Const(0.0.into()), F64Max, F64Const(1.0.into()), F64Min);
            emit!(f, LocalSet(18), End);

            emit!(f, LocalGet(25), F64Const(44.1.into()), F64Mul, F64Nearest, I32TruncSatF64U);
            emit!(f, LocalSet(3));

            emit_alloc(&mut f, ids.fn_alloc, |f| {
                emit!(f, LocalGet(3), I32Const(8), I32Mul, I32Const(8), I32Add);
            });
            emit!(f, LocalSet(2));
        }
    }

    // Allocate `y_ptr` (`n_cnt * 8`)
    emit_alloc(&mut f, ids.fn_alloc, |f| {
        emit!(f, LocalGet(3), I32Const(8), I32Mul, I32Const(8), I32Add);
    });
    emit!(f, LocalSet(4));

    emit!(f, LocalGet(3), F64ConvertI32U, LocalSet(12));

    let var_map = [
        ("x", 10u32),
        ("i", 11),
        ("n", 12),
        ("prev", 13),
        ("prev2", 14),
        ("y_prev", 15),
        ("y_prev2", 16),
        ("freq", 17),
        ("amp", 18),
    ];
    let slots = ExprVarSlots {
        vars: &var_map,
        cas_base_local,
        fir_ctx,
    };

    // Evaluate `y[idx]` and accumulate min/max/sum/sum_sq/peak
    emit!(f, I32Const(0), LocalSet(5), Block(BlockType::Empty), Loop(BlockType::Empty), LocalGet(5));
    emit!(f, LocalGet(3), I32GeU, BrIf(1));

    emit!(f, LocalGet(2), LocalGet(5), I32Const(8), I32Mul, I32Add, F64Load(ma(3, 0)), LocalSet(10));

    emit!(f, LocalGet(5), F64ConvertI32U, LocalSet(11));

    emit_expr(&mut f, expr, ids, &slots, 25)?;
    emit!(f, LocalSet(24));

    // NaN guard on cur_y
    emit!(f, LocalGet(24), LocalGet(24), F64Ne, If(BlockType::Empty), F64Const(0.0.into()));
    emit!(f, LocalSet(24), End);

    emit!(f, LocalGet(4), LocalGet(5), I32Const(8), I32Mul, I32Add, LocalGet(24), F64Store(ma(3, 0)));

    // Stats update
    emit!(f, LocalGet(5), I32Eqz, If(BlockType::Empty), LocalGet(24), LocalSet(19), LocalGet(24));
    emit!(f, LocalSet(20), Else, LocalGet(19), LocalGet(24), F64Min, LocalSet(19), LocalGet(20));
    emit!(f, LocalGet(24), F64Max, LocalSet(20), End);

    emit!(f, LocalGet(21), LocalGet(24), F64Add, LocalSet(21));

    emit!(f, LocalGet(22), LocalGet(24), LocalGet(24), F64Mul, F64Add, LocalSet(22));

    emit!(f, LocalGet(23), LocalGet(24), F64Abs, F64Max, LocalSet(23));

    // Shift delay taps (`prev2 = prev; prev = x; y_prev2 = y_prev; y_prev = cur_y`)
    emit!(f, LocalGet(13), LocalSet(14), LocalGet(10), LocalSet(13), LocalGet(15), LocalSet(16));
    emit!(f, LocalGet(24), LocalSet(15));

    emit!(f, LocalGet(5), I32Const(1), I32Add, LocalSet(5), Br(0), End, End);

    // Format output
    match out {
        StreamOut::Csv => {
            emit_alloc(&mut f, ids.fn_alloc, |f| {
                emit!(f, LocalGet(3), I32Const(24), I32Mul, I32Const(16), I32Add);
            });
            emit!(f, LocalTee(6), LocalSet(7));

            emit!(f, I32Const(0), LocalSet(5), Block(BlockType::Empty), Loop(BlockType::Empty));
            emit!(f, LocalGet(5), LocalGet(3), I32GeU, BrIf(1));

            emit!(f, LocalGet(5), I32Const(0), I32GtU, If(BlockType::Empty), LocalGet(7));
            emit!(f, I32Const(b',' as i32), I32Store8(ma(0, 0)), LocalGet(7), I32Const(1), I32Add);
            emit!(f, LocalSet(7), End);

            emit!(f, LocalGet(7), LocalGet(4), LocalGet(5), I32Const(8), I32Mul, I32Add);
            emit!(f, F64Load(ma(3, 0)), Call(ids.fn_append_f64), LocalSet(7));

            emit!(f, LocalGet(5), I32Const(1), I32Add, LocalSet(5), Br(0), End, End);

            emit!(f, LocalGet(6), LocalGet(7), LocalGet(6), I32Sub, Call(ids.fn_write_out));
        }

        StreamOut::Json => {
            let k_cnt = pool.intern(b"{\"count\":");
            let k_min = pool.intern(b",\"min\":");
            let k_max = pool.intern(b",\"max\":");
            let k_mean = pool.intern(b",\"mean\":");
            let k_rms = pool.intern(b",\"rms\":");
            let k_peak = pool.intern(b",\"peak\":");
            let k_end = pool.intern(b"}");

            emit_alloc(&mut f, ids.fn_alloc, |f| {
                emit!(f, I32Const(256));
            });
            emit!(f, LocalTee(6), LocalSet(7));

            emit_copy_static(&mut f, 7, k_cnt);
            emit!(f, LocalGet(7), LocalGet(3), I64ExtendI32U, Call(ids.fn_append_u64), LocalSet(7));

            // Compute mean & rms safely when n_cnt > 0
            emit!(f, LocalGet(3), I32Const(0), I32GtU, If(BlockType::Empty), LocalGet(21));
            emit!(f, LocalGet(12), F64Div);
            f.instruction(&Ins::LocalSet(25)); // mean
            emit!(f, LocalGet(22), LocalGet(12), F64Div, F64Sqrt);
            f.instruction(&Ins::LocalSet(26)); // rms
            emit!(f, End);

            for (lbl, val_loc) in [
                (k_min, 19u32),
                (k_max, 20),
                (k_mean, 25),
                (k_rms, 26),
                (k_peak, 23),
            ] {
                emit_copy_static(&mut f, 7, lbl);
                emit!(f, LocalGet(7), LocalGet(val_loc), Call(ids.fn_append_f64), LocalSet(7));
            }
            emit_copy_static(&mut f, 7, k_end);

            emit!(f, LocalGet(6), LocalGet(7), LocalGet(6), I32Sub, Call(ids.fn_write_out));
        }

        StreamOut::Pcm => {
            emit_alloc(&mut f, ids.fn_alloc, |f| {
                emit!(f, LocalGet(3), I32Const(2), I32Mul, I32Const(4), I32Add);
            });
            emit!(f, LocalSet(6));

            emit!(f, I32Const(0), LocalSet(5), Block(BlockType::Empty), Loop(BlockType::Empty));
            emit!(f, LocalGet(5), LocalGet(3), I32GeU, BrIf(1));

            emit!(f, LocalGet(6), LocalGet(5), I32Const(2), I32Mul, I32Add);

            emit!(f, LocalGet(4), LocalGet(5), I32Const(8), I32Mul, I32Add, F64Load(ma(3, 0)));
            emit!(f, F64Const((-1.0).into()), F64Max, F64Const(1.0.into()), F64Min);
            emit!(f, F64Const(32767.0.into()), F64Mul, F64Nearest, I32TruncSatF64S, I32Store16(ma(0, 0)));

            emit!(f, LocalGet(5), I32Const(1), I32Add, LocalSet(5), Br(0), End, End);

            emit!(f, LocalGet(6), LocalGet(3), I32Const(2), I32Mul, Call(ids.fn_write_out));
        }

        StreamOut::Svg => {
            let svg_head = pool.intern(
                b"<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 320 160\"><rect width=\"320\" height=\"160\" fill=\"#0f172a\"/><line x1=\"16\" y1=\"80\" x2=\"304\" y2=\"80\" stroke=\"#334155\" stroke-width=\"1\"/><polyline fill=\"none\" stroke=\"#38bdf8\" stroke-width=\"2\" points=\"",
            );
            let svg_tail = pool.intern(b"\"/></svg>");

            emit_alloc(&mut f, ids.fn_alloc, |f| {
                emit!(f, LocalGet(3), I32Const(32), I32Mul, I32Const(512), I32Add);
            });
            emit!(f, LocalTee(6), LocalSet(7));
            emit_copy_static(&mut f, 7, svg_head);

            // Span = max(v_max - v_min, 1e-6); x_denom = max(n - 1, 1)
            emit!(f, LocalGet(20), LocalGet(19), F64Sub, F64Const(1.0e-6.into()), F64Max);
            f.instruction(&Ins::LocalSet(25)); // span

            emit!(f, LocalGet(12), F64Const(1.0.into()), F64Sub, F64Const(1.0.into()), F64Max);
            f.instruction(&Ins::LocalSet(26)); // x_denom

            emit!(f, I32Const(0), LocalSet(5), Block(BlockType::Empty), Loop(BlockType::Empty));
            emit!(f, LocalGet(5), LocalGet(3), I32GeU, BrIf(1));

            emit!(f, LocalGet(5), I32Const(0), I32GtU, If(BlockType::Empty), LocalGet(7));
            emit!(f, I32Const(b' ' as i32), I32Store8(ma(0, 0)), LocalGet(7), I32Const(1), I32Add);
            emit!(f, LocalSet(7), End);

            // px = 16.0 + 288.0 * (idx / x_denom)
            emit!(f, LocalGet(7), F64Const(16.0.into()), F64Const(288.0.into()), LocalGet(5));
            emit!(f, F64ConvertI32U, LocalGet(26), F64Div, F64Mul, F64Add, Call(ids.fn_append_f64));
            emit!(f, LocalSet(7));

            emit!(f, LocalGet(7), I32Const(b',' as i32), I32Store8(ma(0, 0)), LocalGet(7), I32Const(1));
            emit!(f, I32Add, LocalSet(7));

            // py = 144.0 - 128.0 * ((y[idx] - v_min) / span)
            emit!(f, LocalGet(7), F64Const(144.0.into()), F64Const(128.0.into()), LocalGet(4));
            emit!(f, LocalGet(5), I32Const(8), I32Mul, I32Add, F64Load(ma(3, 0)), LocalGet(19), F64Sub);
            emit!(f, LocalGet(25), F64Div, F64Mul, F64Sub, Call(ids.fn_append_f64), LocalSet(7));

            emit!(f, LocalGet(5), I32Const(1), I32Add, LocalSet(5), Br(0), End, End);

            emit_copy_static(&mut f, 7, svg_tail);
            emit!(f, LocalGet(6), LocalGet(7), LocalGet(6), I32Sub, Call(ids.fn_write_out));
        }
    }

    emit!(f, I32Const(0), End);
    Ok(f)
}

