// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Zero-`rustc` in-process `WASIp2` (`wasi:cli/command@0.2.0`) component encoder for `html:` /
//! `@*.html` (`<!doctype html`, `<html`) and `svg:` / `@*.svg` (`<svg`) tools (`V64`).
//!
//! Compiles self-hosted `askel ui --root <tool>` web frontends and parametric SVG/HTML templates
//! (`{{stdin}}` raw or `{{stdin_html}}` entity-escaped) in `< 2 ms` with `0` `rustc` subprocesses.

use std::time::Instant;

use wasm_encoder::{
    BlockType, CodeSection, ConstExpr, DataSection, ExportKind, ExportSection, Function,
    FunctionSection, GlobalSection, GlobalType, ImportSection, MemArg,
    MemorySection, MemoryType, Module, TypeSection, ValType,
};
use wit_component::{embed_component_metadata, ComponentEncoder, StringEncoding};
use wit_parser::Resolve;

macro_rules! emit {
    ($f:expr, $($ins:expr),+ $(,)?) => {{
        use wasm_encoder::Instruction::*;
        $( $f.instruction(&$ins); )+
    }};
}

const INLINE_WIT_PURE: &str = r#"
package askel:markup@0.1.0;

world pure-cmd {
  import wasi:cli/stdin@0.2.0;
  import wasi:cli/stdout@0.2.0;
  import wasi:io/error@0.2.0;
  import wasi:io/streams@0.2.0;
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
  interface run {
    run: func() -> result;
  }
}
"#;

const RET0: u64 = 16;
const RET1: u64 = 32;
const STATIC_BASE: u32 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkupKind {
    Html,
    Svg,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TemplateSeg {
    Static(Vec<u8>),
    StdinRaw,
    StdinHtmlEscaped,
}

fn ma(align_log2: u32, offset: u64) -> MemArg {
    MemArg {
        offset,
        align: align_log2,
        target: wasm_encoder::MemArgTarget::Memory(0),
        ordering: None,
    }
}

fn extract_markup_body(source: &str) -> Option<(MarkupKind, &str)> {
    let mut byte_off = 0usize;
    for raw_line in source.split_inclusive('\n') {
        let t = raw_line.trim();
        if t.is_empty() || t.starts_with("//") {
            byte_off += raw_line.len();
            continue;
        }
        let rest_from_line = source[byte_off..].trim_start();
        if let Some(after) = rest_from_line.strip_prefix("html:") {
            let body = after
                .strip_prefix('\n')
                .or_else(|| after.strip_prefix("\r\n"))
                .unwrap_or_else(|| after.strip_prefix(' ').unwrap_or(after));
            return Some((MarkupKind::Html, body));
        }
        if let Some(after) = rest_from_line.strip_prefix("svg:") {
            let body = after
                .strip_prefix('\n')
                .or_else(|| after.strip_prefix("\r\n"))
                .unwrap_or_else(|| after.strip_prefix(' ').unwrap_or(after));
            return Some((MarkupKind::Svg, body));
        }
        if (rest_from_line.len() >= 14
            && rest_from_line[..14].eq_ignore_ascii_case("<!doctype html"))
            || (rest_from_line.len() >= 5 && rest_from_line[..5].eq_ignore_ascii_case("<html"))
        {
            return Some((MarkupKind::Html, rest_from_line));
        }
        if rest_from_line.len() >= 4 && rest_from_line[..4].eq_ignore_ascii_case("<svg") {
            return Some((MarkupKind::Svg, rest_from_line));
        }
        return None;
    }
    None
}

/// True when `source` is a zero-`rustc` `html:` / `<!doctype html` / `<html` or `svg:` / `<svg` component.
pub fn is_zero_rustc_markup_source(source: &str) -> bool {
    extract_markup_body(source).is_some()
}

fn split_template_segments(body: &str) -> Vec<TemplateSeg> {
    let mut out = Vec::new();
    let mut rest = body;
    while !rest.is_empty() {
        let next_raw = rest.find("{{stdin}}");
        let next_esc = rest.find("{{stdin_html}}");
        match (next_raw, next_esc) {
            (Some(r), Some(e)) if r <= e => {
                if r > 0 {
                    out.push(TemplateSeg::Static(rest[..r].as_bytes().to_vec()));
                }
                out.push(TemplateSeg::StdinRaw);
                rest = &rest[r + "{{stdin}}".len()..];
            }
            (_, Some(e)) => {
                if e > 0 {
                    out.push(TemplateSeg::Static(rest[..e].as_bytes().to_vec()));
                }
                out.push(TemplateSeg::StdinHtmlEscaped);
                rest = &rest[e + "{{stdin_html}}".len()..];
            }
            (Some(r), None) => {
                if r > 0 {
                    out.push(TemplateSeg::Static(rest[..r].as_bytes().to_vec()));
                }
                out.push(TemplateSeg::StdinRaw);
                rest = &rest[r + "{{stdin}}".len()..];
            }
            (None, None) => {
                out.push(TemplateSeg::Static(rest.as_bytes().to_vec()));
                break;
            }
        }
    }
    out
}

/// Validate markup syntax and return `(kind, uses_stdin)` for arrow signature synthesis.
pub fn describe_zero_rustc_markup(source: &str) -> Option<Result<(MarkupKind, bool), String>> {
    let (kind, body) = extract_markup_body(source)?;
    let trimmed = body.trim();
    if trimmed.is_empty() || !trimmed.contains('<') {
        return Some(Err(
            "KernelSyntaxError: zero-rustc `html:` / `svg:` body must contain non-empty markup"
                .into(),
        ));
    }
    if kind == MarkupKind::Svg && !trimmed.to_ascii_lowercase().contains("<svg") {
        return Some(Err(
            "KernelSyntaxError: zero-rustc `svg:` body must contain `<svg`"
                .into(),
        ));
    }
    let segs = split_template_segments(body);
    let uses_stdin = segs
        .iter()
        .any(|s| matches!(s, TemplateSeg::StdinRaw | TemplateSeg::StdinHtmlEscaped));
    Some(Ok((kind, uses_stdin)))
}

fn build_cabi_realloc_fn() -> Function {
    // params: 0=old_ptr, 1=old_sz, 2=align, 3=new_sz; locals: 4=aligned, 5=end, 6=need_pages
    let mut f = Function::new([(3, ValType::I32)]);
    emit!(
        f,
        GlobalGet(0),
        LocalGet(2),
        I32Const(1),
        I32Sub,
        I32Add,
        I32Const(0),
        LocalGet(2),
        I32Sub,
        I32And,
        LocalTee(4),
        LocalGet(3),
        I32Add,
        LocalTee(5),
        GlobalSet(0)
    );
    emit!(
        f,
        LocalGet(5),
        MemorySize(0),
        I32Const(16),
        I32Shl,
        I32GtU,
        If(BlockType::Empty),
        LocalGet(5),
        MemorySize(0),
        I32Const(16),
        I32Shl,
        I32Sub,
        I32Const(65535),
        I32Add,
        I32Const(16),
        I32ShrU,
        LocalTee(6),
        MemoryGrow(0),
        I32Const(-1),
        I32Eq,
        If(BlockType::Empty),
        Unreachable,
        End,
        End
    );
    emit!(
        f,
        LocalGet(0),
        I32Const(0),
        I32Ne,
        LocalGet(1),
        I32Const(0),
        I32GtU,
        I32And,
        If(BlockType::Empty),
        LocalGet(4),
        LocalGet(0),
        LocalGet(1),
        LocalGet(3),
        LocalGet(1),
        LocalGet(3),
        I32LtU,
        Select,
        MemoryCopy {
            src_mem: 0,
            dst_mem: 0
        },
        End,
        LocalGet(4),
        End
    );
    f
}

fn build_read_all_stdin_fn(
    imp_get_stdin: u32,
    imp_read: u32,
    imp_drop_in: u32,
    imp_drop_err: u32,
    fn_realloc: u32,
) -> Function {
    // locals: 0=h_in, 1=buf_ptr, 2=buf_len, 3=buf_cap, 4=c_ptr, 5=c_len, 6=new_cap
    let mut f = Function::new([(7, ValType::I32)]);
    emit!(
        f,
        Call(imp_get_stdin),
        LocalSet(0),
        I32Const(4096),
        LocalSet(3),
        I32Const(0),
        I32Const(0),
        I32Const(8),
        I32Const(4096),
        Call(fn_realloc),
        LocalSet(1)
    );
    emit!(
        f,
        Block(BlockType::Empty),
        Loop(BlockType::Empty),
        LocalGet(0),
        I64Const(4096),
        I32Const(RET0 as i32),
        Call(imp_read),
        I32Const(RET0 as i32),
        I32Load8U(ma(0, 0)),
        I32Const(0),
        I32Ne,
        If(BlockType::Empty),
        I32Const(RET0 as i32),
        I32Load8U(ma(0, 4)),
        I32Const(0),
        I32Eq,
        If(BlockType::Empty),
        I32Const(RET0 as i32),
        I32Load(ma(2, 8)),
        Call(imp_drop_err),
        End,
        Br(2),
        End
    );
    emit!(
        f,
        I32Const(RET0 as i32),
        I32Load(ma(2, 4)),
        LocalSet(4),
        I32Const(RET0 as i32),
        I32Load(ma(2, 8)),
        LocalTee(5),
        I32Eqz,
        BrIf(1)
    );
    emit!(
        f,
        LocalGet(2),
        LocalGet(5),
        I32Add,
        LocalGet(3),
        I32GtU,
        If(BlockType::Empty),
        LocalGet(3),
        I32Const(2),
        I32Mul,
        LocalGet(2),
        LocalGet(5),
        I32Add,
        I32Const(4096),
        I32Add,
        LocalTee(6),
        LocalGet(3),
        I32Const(2),
        I32Mul,
        LocalGet(6),
        I32GtU,
        Select,
        LocalSet(6),
        LocalGet(1),
        LocalGet(2),
        I32Const(8),
        LocalGet(6),
        Call(fn_realloc),
        LocalSet(1),
        LocalGet(6),
        LocalSet(3),
        End
    );
    emit!(
        f,
        LocalGet(1),
        LocalGet(2),
        I32Add,
        LocalGet(4),
        LocalGet(5),
        MemoryCopy {
            src_mem: 0,
            dst_mem: 0
        },
        LocalGet(2),
        LocalGet(5),
        I32Add,
        LocalSet(2),
        Br(0),
        End,
        End
    );
    emit!(
        f,
        LocalGet(0),
        Call(imp_drop_in),
        LocalGet(1),
        I64ExtendI32U,
        LocalGet(2),
        I64ExtendI32U,
        I64Const(32),
        I64Shl,
        I64Or,
        End
    );
    f
}

fn build_write_stdout_fn(
    imp_get_stdout: u32,
    imp_write_flush: u32,
    imp_drop_out: u32,
    imp_drop_err: u32,
) -> Function {
    // params: 0=ptr, 1=len; locals: 2=h_out, 3=off, 4=chunk
    let mut f = Function::new([(3, ValType::I32)]);
    emit!(
        f,
        LocalGet(1),
        I32Eqz,
        If(BlockType::Empty),
        Return,
        End,
        Call(imp_get_stdout),
        LocalSet(2)
    );
    emit!(
        f,
        Block(BlockType::Empty),
        Loop(BlockType::Empty),
        LocalGet(3),
        LocalGet(1),
        I32GeU,
        BrIf(1),
        LocalGet(1),
        LocalGet(3),
        I32Sub,
        LocalTee(4),
        I32Const(4096),
        I32GtU,
        If(BlockType::Empty),
        I32Const(4096),
        LocalSet(4),
        End
    );
    emit!(
        f,
        LocalGet(2),
        LocalGet(0),
        LocalGet(3),
        I32Add,
        LocalGet(4),
        I32Const(RET1 as i32),
        Call(imp_write_flush)
    );
    emit!(
        f,
        I32Const(RET1 as i32),
        I32Load8U(ma(0, 0)),
        I32Const(0),
        I32Ne,
        If(BlockType::Empty),
        I32Const(RET1 as i32),
        I32Load8U(ma(0, 4)),
        I32Const(0),
        I32Eq,
        If(BlockType::Empty),
        I32Const(RET1 as i32),
        I32Load(ma(2, 8)),
        Call(imp_drop_err),
        End,
        Br(2),
        End
    );
    emit!(
        f,
        LocalGet(3),
        LocalGet(4),
        I32Add,
        LocalSet(3),
        Br(0),
        End,
        End,
        LocalGet(2),
        Call(imp_drop_out),
        End
    );
    f
}

fn build_write_html_escaped_fn(
    fn_write_out: u32,
    ent_amp: (i32, i32),
    ent_lt: (i32, i32),
    ent_gt: (i32, i32),
    ent_quot: (i32, i32),
) -> Function {
    // params: 0=ptr, 1=len; locals: 2=i, 3=span_start, 4=ch, 5=ent_ptr, 6=ent_len
    let mut f = Function::new([(5, ValType::I32)]);
    emit!(
        f,
        Block(BlockType::Empty),
        Loop(BlockType::Empty),
        LocalGet(2),
        LocalGet(1),
        I32GeU,
        BrIf(1),
        LocalGet(0),
        LocalGet(2),
        I32Add,
        I32Load8U(ma(0, 0)),
        LocalSet(4),
        I32Const(0),
        LocalSet(6)
    );
    for (byte_val, (ep, el)) in [
        (b'&', ent_amp),
        (b'<', ent_lt),
        (b'>', ent_gt),
        (b'"', ent_quot),
    ] {
        emit!(
            f,
            LocalGet(4),
            I32Const(byte_val as i32),
            I32Eq,
            If(BlockType::Empty),
            I32Const(ep),
            LocalSet(5),
            I32Const(el),
            LocalSet(6),
            End
        );
    }
    emit!(
        f,
        LocalGet(6),
        I32Const(0),
        I32GtU,
        If(BlockType::Empty),
        LocalGet(2),
        LocalGet(3),
        I32GtU,
        If(BlockType::Empty),
        LocalGet(0),
        LocalGet(3),
        I32Add,
        LocalGet(2),
        LocalGet(3),
        I32Sub,
        Call(fn_write_out),
        End,
        LocalGet(5),
        LocalGet(6),
        Call(fn_write_out),
        LocalGet(2),
        I32Const(1),
        I32Add,
        LocalSet(3),
        End,
        LocalGet(2),
        I32Const(1),
        I32Add,
        LocalSet(2),
        Br(0),
        End,
        End
    );
    emit!(
        f,
        LocalGet(1),
        LocalGet(3),
        I32GtU,
        If(BlockType::Empty),
        LocalGet(0),
        LocalGet(3),
        I32Add,
        LocalGet(1),
        LocalGet(3),
        I32Sub,
        Call(fn_write_out),
        End,
        End
    );
    f
}

/// Compile a zero-`rustc` `html:` / `<!doctype html` / `<html` or `svg:` / `<svg` source directly
/// into a `WASIp2` (`wasi:cli/command@0.2.0`) component (`0` `rustc`, `< 2 ms`).
pub fn compile_zero_rustc_markup_wasip2(source: &str) -> Result<(Vec<u8>, f64), String> {
    let t0 = Instant::now();
    let Some(res) = describe_zero_rustc_markup(source) else {
        return Err("KernelSyntaxError: not a zero-rustc `html:` or `svg:` source".into());
    };
    let (_kind, uses_stdin) = res?;
    let (_, body) = extract_markup_body(source).unwrap();
    let segs = split_template_segments(body);

    let mut static_buf: Vec<u8> = Vec::with_capacity(body.len() + 32);
    let mut intern = |bytes: &[u8]| -> (i32, i32) {
        let off = STATIC_BASE as usize + static_buf.len();
        static_buf.extend_from_slice(bytes);
        (off as i32, bytes.len() as i32)
    };
    let ent_amp = intern(b"&amp;");
    let ent_lt = intern(b"&lt;");
    let ent_gt = intern(b"&gt;");
    let ent_quot = intern(b"&quot;");

    enum CompiledSeg {
        Static(i32, i32),
        StdinRaw,
        StdinEsc,
    }
    let mut compiled_segs = Vec::with_capacity(segs.len());
    for seg in &segs {
        match seg {
            TemplateSeg::Static(b) => {
                let (p, l) = intern(b);
                compiled_segs.push(CompiledSeg::Static(p, l));
            }
            TemplateSeg::StdinRaw => compiled_segs.push(CompiledSeg::StdinRaw),
            TemplateSeg::StdinHtmlEscaped => compiled_segs.push(CompiledSeg::StdinEsc),
        }
    }

    let mut types = TypeSection::new();
    types.ty().function([], [ValType::I32]); // 0: get-stdin / get-stdout / run
    types.ty().function([ValType::I32], []); // 1: resource-drop
    types.ty().function([ValType::I32, ValType::I64, ValType::I32], []); // 2: blocking-read
    types.ty().function([ValType::I32; 4], []); // 3: blocking-write-and-flush
    types.ty().function([ValType::I32; 4], [ValType::I32]); // 4: cabi_realloc
    types.ty().function([], [ValType::I64]); // 5: read_all_stdin
    types.ty().function([ValType::I32; 2], []); // 6: write_stdout / write_escaped

    let fn_ty = wasm_encoder::EntityType::Function;
    let mut imports = ImportSection::new();
    imports.import("wasi:cli/stdin@0.2.0", "get-stdin", fn_ty(0)); // 0
    imports.import("wasi:cli/stdout@0.2.0", "get-stdout", fn_ty(0)); // 1
    imports.import("wasi:io/streams@0.2.0", "[method]input-stream.blocking-read", fn_ty(2)); // 2
    imports.import(
        "wasi:io/streams@0.2.0",
        "[method]output-stream.blocking-write-and-flush",
        fn_ty(3),
    ); // 3
    imports.import("wasi:io/streams@0.2.0", "[resource-drop]input-stream", fn_ty(1)); // 4
    imports.import("wasi:io/streams@0.2.0", "[resource-drop]output-stream", fn_ty(1)); // 5
    imports.import("wasi:io/error@0.2.0", "[resource-drop]error", fn_ty(1)); // 6

    let fn_alloc: u32 = 7;
    let fn_read_stdin: u32 = 8;
    let fn_write_out: u32 = 9;
    let fn_write_esc: u32 = 10;
    let fn_run: u32 = 11;

    let mut funcs = FunctionSection::new();
    for ty_idx in [4, 5, 6, 6, 0] {
        funcs.function(ty_idx);
    }

    // locals in run(): 0=in_pair(i64), 1=in_ptr(i32), 2=in_len(i32)
    let mut run_fn = Function::new([(1, ValType::I64), (2, ValType::I32)]);
    if uses_stdin {
        emit!(
            run_fn,
            Call(fn_read_stdin),
            LocalTee(0),
            I32WrapI64,
            LocalSet(1),
            LocalGet(0),
            I64Const(32),
            I64ShrU,
            I32WrapI64,
            LocalSet(2)
        );
    }
    for cs in &compiled_segs {
        match *cs {
            CompiledSeg::Static(ptr, len) => {
                emit!(run_fn, I32Const(ptr), I32Const(len), Call(fn_write_out));
            }
            CompiledSeg::StdinRaw => {
                emit!(run_fn, LocalGet(1), LocalGet(2), Call(fn_write_out));
            }
            CompiledSeg::StdinEsc => {
                emit!(run_fn, LocalGet(1), LocalGet(2), Call(fn_write_esc));
            }
        }
    }
    emit!(run_fn, I32Const(0), End);

    let heap_start = ((STATIC_BASE as usize + static_buf.len() + 63) & !63).max(2048);
    let min_pages = ((heap_start as u64 + 8192).div_ceil(65_536)).max(2);

    let mut memories = MemorySection::new();
    memories.memory(MemoryType {
        minimum: min_pages,
        maximum: Some(256),
        memory64: false,
        shared: false,
        page_size_log2: None,
    });
    let mut globals = GlobalSection::new();
    globals.global(
        GlobalType {
            val_type: ValType::I32,
            mutable: true,
            shared: false,
        },
        &ConstExpr::i32_const(heap_start as i32),
    );
    let mut exports = ExportSection::new();
    exports.export("memory", ExportKind::Memory, 0);
    exports.export("cabi_realloc", ExportKind::Func, fn_alloc);
    exports.export("wasi:cli/run@0.2.0#run", ExportKind::Func, fn_run);

    let mut code = CodeSection::new();
    code.function(&build_cabi_realloc_fn());
    code.function(&build_read_all_stdin_fn(0, 2, 4, 6, fn_alloc));
    code.function(&build_write_stdout_fn(1, 3, 5, 6));
    code.function(&build_write_html_escaped_fn(
        fn_write_out,
        ent_amp,
        ent_lt,
        ent_gt,
        ent_quot,
    ));
    code.function(&run_fn);

    let mut data = DataSection::new();
    data.active(
        0,
        &ConstExpr::i32_const(STATIC_BASE as i32),
        static_buf.into_iter(),
    );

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

    let mut resolve = Resolve::default();
    let pkg_id = resolve
        .push_source("askel_static.wit", INLINE_WIT_PURE)
        .map_err(|e| format!("WIT resolve error: {e:#}"))?;
    let world_id = resolve
        .select_world(&[pkg_id], Some("pure-cmd"))
        .map_err(|e| format!("WIT select_world(pure-cmd): {e:#}"))?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wasm_tool_store::WasmToolStore;
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn zero_rustc_html_and_svg_components_forge_escape_and_compose() {
        let dir = PathBuf::from(format!("/tmp/askel-v64-markup-ut-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = WasmToolStore::open(dir.clone()).unwrap();

        let html_src = "<!doctype html>\n<html><head><title>Askel</title></head><body><h1>{{stdin_html}}</h1></body></html>";
        assert!(is_zero_rustc_markup_source(html_src));
        let (wasm, ms) = compile_zero_rustc_markup_wasip2(html_src).unwrap();
        assert!(ms < 100.0, "compile_ms={ms}");
        store
            .import_wasm_bytes_with_source(
                "studio_ui",
                "[utf8 -> html] Zero-rustc self-hosted HTML view",
                &wasm,
                Some(html_src),
                &[],
            )
            .unwrap();
        let out = store
            .invoke_tool("studio_ui", br#"<script>"xss"&test</script>"#)
            .unwrap();
        assert!(out.ok, "trap={:?} stderr={}", out.trap, out.stderr);
        assert_eq!(
            out.stdout,
            "<!doctype html>\n<html><head><title>Askel</title></head><body><h1>&lt;script&gt;&quot;xss&quot;&amp;test&lt;/script&gt;</h1></body></html>"
        );

        let svg_src = "svg: <svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 40 20\"><rect width=\"40\" height=\"20\" fill=\"#0f172a\"/><circle cx=\"20\" cy=\"10\" r=\"6\" fill=\"#38bdf8\"/></svg>";
        let (svg_wasm, _) = compile_zero_rustc_markup_wasip2(svg_src).unwrap();
        store
            .import_wasm_bytes_with_source(
                "dot_badge",
                "[unit -> svg] Zero-rustc SVG badge",
                &svg_wasm,
                Some(svg_src),
                &[],
            )
            .unwrap();
        let svg_out = store.invoke_tool("dot_badge", b"").unwrap();
        assert!(svg_out.ok && svg_out.stdout.starts_with("<svg xmlns="));

        let _ = fs::remove_dir_all(&dir);
    }
}
