// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Turing-complete zero-`rustc` in-process `WASIp2` (`wasi:cli/command@0.2.0`) imperative compiler (`V65`).
//!
//! Compiles `fn:` programs (variables, `if`/`else`, `while`, `break`/`continue`, user functions &
//! recursion, 64-bit bitwise/integer arithmetic, random-access `256 KiB` scratch memory, `stdin` /
//! `stdout` binary & text helpers, `askel:hw/bus@0.1.0` `hw_xfer`/`hw_info`, `askel:tools/compose@0.1.0`
//! `tool_call_in`/`tool_call_mem`, and `askel:blobs/cas@0.1.0` `blob_len`/`blob_read`) directly in
//! memory via `wasm-encoder` + `wit-component` (`< 3 ms`, `0` `rustc`, `0` `bubblewrap`).

use std::collections::HashMap;
use std::time::Instant;

use wasm_encoder::{
    BlockType, CodeSection, ConstExpr, DataSection, ExportKind, ExportSection, Function,
    FunctionSection, GlobalSection, GlobalType, ImportSection, MemArg, MemorySection, MemoryType,
    Module, TypeSection, ValType,
};
use wit_component::{embed_component_metadata, ComponentEncoder, StringEncoding};
use wit_parser::Resolve;

macro_rules! emit {
    ($f:expr, $($ins:expr),+ $(,)?) => {{
        use wasm_encoder::Instruction::*;
        $( $f.instruction(&$ins); )+
    }};
}

const RET0: u32 = 16;
const CAS_REQ: u32 = 48;
const STATIC_BASE: u32 = 64;
const STATIC_LIMIT: u32 = 0x4000;
const MEM_BUF_BASE: u32 = 0x4000;
const MEM_BUF_BYTES: u32 = 0x400000; // 4 MiB random-access scratch buffer (native 720x1280 RGB24)
const MEM_BUF_MASK: i64 = (MEM_BUF_BYTES as i64) - 1;
const MEM_I64_SLOTS_MASK: i64 = ((MEM_BUF_BYTES / 8) as i64) - 1;
const HEAP_START: i32 = (MEM_BUF_BASE + MEM_BUF_BYTES) as i32; // 0x404000

// Globals
const G_HEAP: u32 = 0;
const G_IN_PTR: u32 = 1;
const G_IN_LEN: u32 = 2;
const G_RX_PTR: u32 = 3;
const G_RX_LEN: u32 = 4;
const G_OUT_PTR: u32 = 5;
const G_OUT_LEN: u32 = 6;
const G_OUT_CAP: u32 = 7;

const WIT_PACKAGES_TAIL: &str = r#"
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

package askel:hw@0.1.0 {
  interface bus {
    info: func() -> result<string, string>;
    xfer: func(tx: list<u8>, rx-len: u32) -> result<list<u8>, string>;
    pcm-write: func(samples: list<u8>) -> result<u32, string>;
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

fn ma(align_log2: u32, offset: u64) -> MemArg {
    MemArg {
        offset,
        align: align_log2,
        target: wasm_encoder::MemArgTarget::Memory(0),
        ordering: None,
    }
}

/// Returns `true` when `source` begins with `fn:` on its first non-comment line.
pub fn is_zero_rustc_imperative_source(source: &str) -> bool {
    for line in source.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('#') {
            continue;
        }
        return t.starts_with("fn:");
    }
    false
}

fn extract_fn_body(source: &str) -> Option<&str> {
    let mut off = 0usize;
    for raw in source.split_inclusive('\n') {
        let t = raw.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('#') {
            off += raw.len();
            continue;
        }
        let rest = source[off..].trim_start();
        return rest.strip_prefix("fn:");
    }
    None
}

#[derive(Debug, Clone)]
pub struct ImperativeSummary {
    pub in_port: String,
    pub out_port: String,
    pub compose_callees: Vec<String>,
    pub cas_digests: Vec<String>,
    pub uses_hw: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Int(i64),
    Str(Vec<u8>),
    Ident(String),
    LParen,
    RParen,
    LBrace,
    RBrace,
    Comma,
    Semi,
    Assign,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Bang,
    Shl,
    Shr,
    UShr,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    AmpAmp,
    PipePipe,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    AmpEq,
    PipeEq,
    CaretEq,
    ShlEq,
    ShrEq,
}

fn parse_port_header(raw: &str) -> (String, String, &str) {
    let mut s = raw.trim_start();
    let mut in_port = "bytes".to_string();
    let mut out_port = "bytes".to_string();
    loop {
        s = s.trim_start();
        if let Some(rest) = s.strip_prefix("in=") {
            let end = rest
                .find(|c: char| c.is_ascii_whitespace() || c == '{' || c == ';')
                .unwrap_or(rest.len());
            let val = &rest[..end];
            if !val.is_empty() {
                in_port = val.to_string();
            }
            s = &rest[end..];
        } else if let Some(rest) = s.strip_prefix("out=") {
            let end = rest
                .find(|c: char| c.is_ascii_whitespace() || c == '{' || c == ';')
                .unwrap_or(rest.len());
            let val = &rest[..end];
            if !val.is_empty() {
                out_port = val.to_string();
            }
            s = &rest[end..];
        } else {
            break;
        }
    }
    (in_port, out_port, s)
}

fn unescape_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let b = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            i += 2;
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            if i + 1 >= b.len() {
                return Err("FnSyntaxError: unterminated /* comment".into());
            }
            i += 2;
            continue;
        }
        if c == b'"' {
            i += 1;
            let mut buf = Vec::new();
            let mut closed = false;
            while i < b.len() {
                let ch = b[i];
                i += 1;
                if ch == b'"' {
                    closed = true;
                    break;
                }
                if ch == b'\\' {
                    if i >= b.len() {
                        return Err("FnSyntaxError: trailing backslash in string".into());
                    }
                    let esc = b[i];
                    i += 1;
                    match esc {
                        b'n' => buf.push(b'\n'),
                        b'r' => buf.push(b'\r'),
                        b't' => buf.push(b'\t'),
                        b'0' => buf.push(0),
                        b'\\' => buf.push(b'\\'),
                        b'"' => buf.push(b'"'),
                        b'\'' => buf.push(b'\''),
                        b'x' => {
                            if i + 1 >= b.len() {
                                return Err("FnSyntaxError: short \\x escape".into());
                            }
                            let hi = unescape_hex_nibble(b[i])
                                .ok_or_else(|| "FnSyntaxError: bad \\x hex".to_string())?;
                            let lo = unescape_hex_nibble(b[i + 1])
                                .ok_or_else(|| "FnSyntaxError: bad \\x hex".to_string())?;
                            i += 2;
                            buf.push((hi << 4) | lo);
                        }
                        other => buf.push(other),
                    }
                } else {
                    buf.push(ch);
                }
            }
            if !closed {
                return Err("FnSyntaxError: unterminated string literal".into());
            }
            out.push(Tok::Str(buf));
            continue;
        }
        if c == b'\'' {
            i += 1;
            if i >= b.len() {
                return Err("FnSyntaxError: unterminated char literal".into());
            }
            let val = if b[i] == b'\\' {
                i += 1;
                if i >= b.len() {
                    return Err("FnSyntaxError: unterminated char escape".into());
                }
                let e = b[i];
                i += 1;
                match e {
                    b'n' => b'\n' as i64,
                    b'r' => b'\r' as i64,
                    b't' => b'\t' as i64,
                    b'0' => 0i64,
                    b'\\' => b'\\' as i64,
                    b'\'' => b'\'' as i64,
                    b'"' => b'"' as i64,
                    other => other as i64,
                }
            } else {
                let v = b[i] as i64;
                i += 1;
                v
            };
            if i >= b.len() || b[i] != b'\'' {
                return Err("FnSyntaxError: expected closing `'`".into());
            }
            i += 1;
            out.push(Tok::Int(val));
            continue;
        }
        if c.is_ascii_digit() {
            if c == b'0' && i + 1 < b.len() && (b[i + 1] == b'x' || b[i + 1] == b'X') {
                i += 2;
                let start = i;
                let mut acc = 0u64;
                while i < b.len() && (b[i].is_ascii_hexdigit() || b[i] == b'_') {
                    if b[i] != b'_' {
                        let nib = unescape_hex_nibble(b[i]).unwrap() as u64;
                        acc = acc.wrapping_shl(4) | nib;
                    }
                    i += 1;
                }
                if i == start {
                    return Err("FnSyntaxError: empty 0x hex literal".into());
                }
                out.push(Tok::Int(acc as i64));
                continue;
            }
            let mut acc = 0u64;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_') {
                if b[i] != b'_' {
                    acc = acc
                        .wrapping_mul(10)
                        .wrapping_add((b[i] - b'0') as u64);
                }
                i += 1;
            }
            out.push(Tok::Int(acc as i64));
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let ident = &src[start..i];
            match ident {
                "true" => out.push(Tok::Int(1)),
                "false" => out.push(Tok::Int(0)),
                _ => out.push(Tok::Ident(ident.to_string())),
            }
            continue;
        }
        // 3-char operators
        if i + 2 < b.len() {
            match &b[i..i + 3] {
                b">>>" => {
                    out.push(Tok::UShr);
                    i += 3;
                    continue;
                }
                b"<<=" => {
                    out.push(Tok::ShlEq);
                    i += 3;
                    continue;
                }
                b">>=" => {
                    out.push(Tok::ShrEq);
                    i += 3;
                    continue;
                }
                _ => {}
            }
        }
        // 2-char operators
        if i + 1 < b.len() {
            let two = match &b[i..i + 2] {
                b"==" => Some(Tok::EqEq),
                b"!=" => Some(Tok::BangEq),
                b"<=" => Some(Tok::Le),
                b">=" => Some(Tok::Ge),
                b"<<" => Some(Tok::Shl),
                b">>" => Some(Tok::Shr),
                b"&&" => Some(Tok::AmpAmp),
                b"||" => Some(Tok::PipePipe),
                b"+=" => Some(Tok::PlusEq),
                b"-=" => Some(Tok::MinusEq),
                b"*=" => Some(Tok::StarEq),
                b"/=" => Some(Tok::SlashEq),
                b"%=" => Some(Tok::PercentEq),
                b"&=" => Some(Tok::AmpEq),
                b"|=" => Some(Tok::PipeEq),
                b"^=" => Some(Tok::CaretEq),
                _ => None,
            };
            if let Some(tk) = two {
                out.push(tk);
                i += 2;
                continue;
            }
        }
        let one = match c {
            b'(' => Tok::LParen,
            b')' => Tok::RParen,
            b'{' => Tok::LBrace,
            b'}' => Tok::RBrace,
            b',' => Tok::Comma,
            b';' => Tok::Semi,
            b'=' => Tok::Assign,
            b'+' => Tok::Plus,
            b'-' => Tok::Minus,
            b'*' => Tok::Star,
            b'/' => Tok::Slash,
            b'%' => Tok::Percent,
            b'&' => Tok::Amp,
            b'|' => Tok::Pipe,
            b'^' => Tok::Caret,
            b'~' => Tok::Tilde,
            b'!' => Tok::Bang,
            b'<' => Tok::Lt,
            b'>' => Tok::Gt,
            _ => {
                return Err(format!(
                    "FnSyntaxError: unexpected character {:?}",
                    c as char
                ));
            }
        };
        out.push(one);
        i += 1;
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinOp {
    LogOr,
    LogAnd,
    BitOr,
    BitXor,
    BitAnd,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Shl,
    ShrS,
    ShrU,
    Add,
    Sub,
    Mul,
    DivS,
    RemS,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnaryOp {
    Neg,
    LogNot,
    BitNot,
}

#[derive(Debug, Clone)]
enum CallArg {
    Expr(Expr),
    Str(Vec<u8>),
}

#[derive(Debug, Clone)]
enum Expr {
    Int(i64),
    Var(String),
    Unary(UnaryOp, Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Call(String, Vec<CallArg>),
}

#[derive(Debug, Clone)]
enum Stmt {
    Let(String, Expr),
    Assign(String, Expr),
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    Break,
    Continue,
    Return(Option<Expr>),
    Expr(Expr),
}

#[derive(Debug, Clone)]
struct UserFn {
    name: String,
    params: Vec<String>,
    body: Vec<Stmt>,
}

#[derive(Debug, Clone)]
struct Program {
    in_port: String,
    out_port: String,
    funcs: Vec<UserFn>,
    main_body: Vec<Stmt>,
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn expect(&mut self, want: &Tok) -> Result<(), String> {
        match self.next() {
            Some(ref g) if g == want => Ok(()),
            other => Err(format!("FnSyntaxError: expected {want:?}, got {other:?}")),
        }
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        match self.next() {
            Some(Tok::Ident(s)) => Ok(s),
            other => Err(format!("FnSyntaxError: expected identifier, got {other:?}")),
        }
    }

    fn parse_program(&mut self, in_port: String, out_port: String) -> Result<Program, String> {
        let mut funcs = Vec::new();
        let mut main_body = Vec::new();
        while self.peek().is_some() {
            if self.peek() == Some(&Tok::Ident("fn".into())) {
                self.next();
                let fname = self.expect_ident()?;
                self.expect(&Tok::LParen)?;
                let mut params = Vec::new();
                if self.peek() != Some(&Tok::RParen) {
                    loop {
                        params.push(self.expect_ident()?);
                        if self.peek() == Some(&Tok::Comma) {
                            self.next();
                            if self.peek() == Some(&Tok::RParen) {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&Tok::RParen)?;
                let body = self.parse_block()?;
                if fname == "main" {
                    if !params.is_empty() {
                        return Err("FnSyntaxError: `fn main()` takes 0 arguments".into());
                    }
                    main_body.extend(body);
                } else {
                    funcs.push(UserFn {
                        name: fname,
                        params,
                        body,
                    });
                }
            } else if self.peek() == Some(&Tok::LBrace) && main_body.is_empty() && funcs.is_empty() {
                main_body.extend(self.parse_block()?);
            } else {
                main_body.push(self.parse_stmt()?);
            }
        }
        Ok(Program {
            in_port,
            out_port,
            funcs,
            main_body,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(&Tok::LBrace)?;
        let mut stmts = Vec::new();
        while self.peek() != Some(&Tok::RBrace) {
            if self.peek().is_none() {
                return Err("FnSyntaxError: unclosed '{' block".into());
            }
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&Tok::RBrace)?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        match self.peek() {
            Some(Tok::Ident(kw)) if kw == "let" => {
                self.next();
                if self.peek() == Some(&Tok::Ident("mut".into())) {
                    self.next();
                }
                let name = self.expect_ident()?;
                self.expect(&Tok::Assign)?;
                let val = self.parse_expr()?;
                self.expect(&Tok::Semi)?;
                Ok(Stmt::Let(name, val))
            }
            Some(Tok::Ident(kw)) if kw == "if" => {
                self.next();
                let cond = self.parse_expr()?;
                let then_body = self.parse_block()?;
                let else_body = if self.peek() == Some(&Tok::Ident("else".into())) {
                    self.next();
                    if self.peek() == Some(&Tok::Ident("if".into())) {
                        vec![self.parse_stmt()?]
                    } else {
                        self.parse_block()?
                    }
                } else {
                    Vec::new()
                };
                Ok(Stmt::If {
                    cond,
                    then_body,
                    else_body,
                })
            }
            Some(Tok::Ident(kw)) if kw == "while" => {
                self.next();
                let cond = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::While { cond, body })
            }
            Some(Tok::Ident(kw)) if kw == "break" => {
                self.next();
                self.expect(&Tok::Semi)?;
                Ok(Stmt::Break)
            }
            Some(Tok::Ident(kw)) if kw == "continue" => {
                self.next();
                self.expect(&Tok::Semi)?;
                Ok(Stmt::Continue)
            }
            Some(Tok::Ident(kw)) if kw == "return" => {
                self.next();
                if self.peek() == Some(&Tok::Semi) {
                    self.next();
                    Ok(Stmt::Return(None))
                } else {
                    let e = self.parse_expr()?;
                    self.expect(&Tok::Semi)?;
                    Ok(Stmt::Return(Some(e)))
                }
            }
            Some(Tok::Ident(_)) => {
                // Check assignment `x = ...` or compound `x += ...`
                let next2 = self.toks.get(self.pos + 1);
                let compound = match next2 {
                    Some(Tok::Assign) => Some(None),
                    Some(Tok::PlusEq) => Some(Some(BinOp::Add)),
                    Some(Tok::MinusEq) => Some(Some(BinOp::Sub)),
                    Some(Tok::StarEq) => Some(Some(BinOp::Mul)),
                    Some(Tok::SlashEq) => Some(Some(BinOp::DivS)),
                    Some(Tok::PercentEq) => Some(Some(BinOp::RemS)),
                    Some(Tok::AmpEq) => Some(Some(BinOp::BitAnd)),
                    Some(Tok::PipeEq) => Some(Some(BinOp::BitOr)),
                    Some(Tok::CaretEq) => Some(Some(BinOp::BitXor)),
                    Some(Tok::ShlEq) => Some(Some(BinOp::Shl)),
                    Some(Tok::ShrEq) => Some(Some(BinOp::ShrS)),
                    _ => None,
                };
                if let Some(op_opt) = compound {
                    let name = self.expect_ident()?;
                    self.next();
                    let rhs = self.parse_expr()?;
                    self.expect(&Tok::Semi)?;
                    let val = match op_opt {
                        None => rhs,
                        Some(op) => Expr::Bin(op, Box::new(Expr::Var(name.clone())), Box::new(rhs)),
                    };
                    return Ok(Stmt::Assign(name, val));
                }
                let e = self.parse_expr()?;
                self.expect(&Tok::Semi)?;
                Ok(Stmt::Expr(e))
            }
            _ => {
                let e = self.parse_expr()?;
                self.expect(&Tok::Semi)?;
                Ok(Stmt::Expr(e))
            }
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.parse_log_or()
    }

    fn parse_log_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_log_and()?;
        while self.peek() == Some(&Tok::PipePipe) {
            self.next();
            let rhs = self.parse_log_and()?;
            lhs = Expr::Bin(BinOp::LogOr, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_log_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bit_or()?;
        while self.peek() == Some(&Tok::AmpAmp) {
            self.next();
            let rhs = self.parse_bit_or()?;
            lhs = Expr::Bin(BinOp::LogAnd, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bit_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bit_xor()?;
        while self.peek() == Some(&Tok::Pipe) {
            self.next();
            let rhs = self.parse_bit_xor()?;
            lhs = Expr::Bin(BinOp::BitOr, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bit_xor(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bit_and()?;
        while self.peek() == Some(&Tok::Caret) {
            self.next();
            let rhs = self.parse_bit_and()?;
            lhs = Expr::Bin(BinOp::BitXor, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bit_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_eq()?;
        while self.peek() == Some(&Tok::Amp) {
            self.next();
            let rhs = self.parse_eq()?;
            lhs = Expr::Bin(BinOp::BitAnd, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_rel()?;
        while let Some(op) = match self.peek() {
            Some(Tok::EqEq) => Some(BinOp::Eq),
            Some(Tok::BangEq) => Some(BinOp::Ne),
            _ => None,
        } {
            self.next();
            let rhs = self.parse_rel()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_rel(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_shift()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Lt) => Some(BinOp::Lt),
            Some(Tok::Le) => Some(BinOp::Le),
            Some(Tok::Gt) => Some(BinOp::Gt),
            Some(Tok::Ge) => Some(BinOp::Ge),
            _ => None,
        } {
            self.next();
            let rhs = self.parse_shift()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Shl) => Some(BinOp::Shl),
            Some(Tok::Shr) => Some(BinOp::ShrS),
            Some(Tok::UShr) => Some(BinOp::ShrU),
            _ => None,
        } {
            self.next();
            let rhs = self.parse_add()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Plus) => Some(BinOp::Add),
            Some(Tok::Minus) => Some(BinOp::Sub),
            _ => None,
        } {
            self.next();
            let rhs = self.parse_mul()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Star) => Some(BinOp::Mul),
            Some(Tok::Slash) => Some(BinOp::DivS),
            Some(Tok::Percent) => Some(BinOp::RemS),
            _ => None,
        } {
            self.next();
            let rhs = self.parse_unary()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(Tok::Minus) => {
                self.next();
                Ok(Expr::Unary(UnaryOp::Neg, Box::new(self.parse_unary()?)))
            }
            Some(Tok::Bang) => {
                self.next();
                Ok(Expr::Unary(UnaryOp::LogNot, Box::new(self.parse_unary()?)))
            }
            Some(Tok::Tilde) => {
                self.next();
                Ok(Expr::Unary(UnaryOp::BitNot, Box::new(self.parse_unary()?)))
            }
            Some(Tok::Plus) => {
                self.next();
                self.parse_unary()
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Some(Tok::Int(v)) => Ok(Expr::Int(v)),
            Some(Tok::LParen) => {
                let inner = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(inner)
            }
            Some(Tok::Ident(id)) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.next();
                    let mut args = Vec::new();
                    if self.peek() != Some(&Tok::RParen) {
                        loop {
                            if let Some(Tok::Str(_)) = self.peek() {
                                let Some(Tok::Str(bytes)) = self.next() else {
                                    unreachable!()
                                };
                                args.push(CallArg::Str(bytes));
                            } else {
                                args.push(CallArg::Expr(self.parse_expr()?));
                            }
                            if self.peek() == Some(&Tok::Comma) {
                                self.next();
                                if self.peek() == Some(&Tok::RParen) {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    Ok(Expr::Call(id, args))
                } else {
                    Ok(Expr::Var(id))
                }
            }
            other => Err(format!(
                "FnSyntaxError: unexpected token in expression: {other:?}"
            )),
        }
    }
}

fn parse_fn_program(source: &str) -> Result<Program, String> {
    let body = extract_fn_body(source)
        .ok_or_else(|| "FnSyntaxError: expected `fn:` header".to_string())?;
    let (in_port, out_port, code_str) = parse_port_header(body);
    let toks = tokenize(code_str)?;
    let mut parser = Parser { toks, pos: 0 };
    parser.parse_program(in_port, out_port)
}

#[derive(Default)]
struct CapScan {
    uses_hw: bool,
    compose_callees: Vec<String>,
    cas_digests: Vec<String>,
}

fn scan_expr_caps(e: &Expr, caps: &mut CapScan) -> Result<(), String> {
    match e {
        Expr::Int(_) | Expr::Var(_) => {}
        Expr::Unary(_, x) => scan_expr_caps(x, caps)?,
        Expr::Bin(_, a, b) => {
            scan_expr_caps(a, caps)?;
            scan_expr_caps(b, caps)?;
        }
        Expr::Call(name, args) => {
            match name.as_str() {
                "hw_xfer" | "hw_info" => caps.uses_hw = true,
                "tool_call_in" | "tool_call_mem" => {
                    let Some(CallArg::Str(raw)) = args.first() else {
                        return Err(format!(
                            "FnTypeError: `{name}` first argument must be a string literal tool name"
                        ));
                    };
                    let tname = std::str::from_utf8(raw)
                        .map_err(|_| "FnTypeError: non-UTF8 tool name".to_string())?
                        .to_string();
                    let base = tname.split('@').next().unwrap_or(&tname);
                    crate::wasm_tool_store::validate_tool_name(base)?;
                    if !caps.compose_callees.contains(&base.to_string()) {
                        caps.compose_callees.push(base.to_string());
                    }
                }
                "blob_len" | "blob_read" => {
                    let Some(CallArg::Str(raw)) = args.first() else {
                        return Err(format!(
                            "FnTypeError: `{name}` first argument must be a 64-hex sha256 string literal"
                        ));
                    };
                    let s = std::str::from_utf8(raw)
                        .map_err(|_| "FnTypeError: non-UTF8 CAS digest".to_string())?;
                    let norm = crate::wasm_cas::normalize_sha256_hex(s)?;
                    if !caps.cas_digests.contains(&norm) {
                        caps.cas_digests.push(norm);
                    }
                }
                _ => {}
            }
            for a in args {
                if let CallArg::Expr(ex) = a {
                    scan_expr_caps(ex, caps)?;
                }
            }
        }
    }
    Ok(())
}

fn scan_stmts_caps(stmts: &[Stmt], caps: &mut CapScan) -> Result<(), String> {
    for st in stmts {
        match st {
            Stmt::Let(_, e) | Stmt::Assign(_, e) | Stmt::Expr(e) => scan_expr_caps(e, caps)?,
            Stmt::Return(Some(e)) => scan_expr_caps(e, caps)?,
            Stmt::Return(None) | Stmt::Break | Stmt::Continue => {}
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                scan_expr_caps(cond, caps)?;
                scan_stmts_caps(then_body, caps)?;
                scan_stmts_caps(else_body, caps)?;
            }
            Stmt::While { cond, body } => {
                scan_expr_caps(cond, caps)?;
                scan_stmts_caps(body, caps)?;
            }
        }
    }
    Ok(())
}

pub fn inspect_zero_rustc_imperative(source: &str) -> Option<Result<ImperativeSummary, String>> {
    if !is_zero_rustc_imperative_source(source) {
        return None;
    }
    Some((|| {
        let prog = parse_fn_program(source)?;
        let mut caps = CapScan::default();
        for uf in &prog.funcs {
            scan_stmts_caps(&uf.body, &mut caps)?;
        }
        scan_stmts_caps(&prog.main_body, &mut caps)?;
        Ok(ImperativeSummary {
            in_port: prog.in_port,
            out_port: prog.out_port,
            compose_callees: caps.compose_callees,
            cas_digests: caps.cas_digests,
            uses_hw: caps.uses_hw,
        })
    })())
}

struct StaticPool {
    buf: Vec<u8>,
}

impl StaticPool {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn intern(&mut self, bytes: &[u8]) -> Result<(i32, i32), String> {
        let off = STATIC_BASE as usize + self.buf.len();
        if off + bytes.len() > STATIC_LIMIT as usize {
            return Err("FnStaticOverflow: string literal pool exceeded 16 KiB".into());
        }
        self.buf.extend_from_slice(bytes);
        Ok((off as i32, bytes.len() as i32))
    }
}

struct RuntimeIds {
    imp_hw_info: Option<u32>,
    imp_hw_xfer: Option<u32>,
    imp_compose_call: Option<u32>,
    imp_cas_get: Option<u32>,
    fn_flush_out: u32,
    fn_out_bytes: u32,
    fn_out_u8: u32,
    fn_out_int: u32,
    fn_out_hex: u32,
    fn_in_int: u32,
    user_fns: HashMap<String, (u32, usize)>,
}

fn build_cabi_realloc_fn() -> Function {
    let mut f = Function::new([(2, ValType::I32)]);
    emit!(
        f,
        LocalGet(2),
        I32Const(4),
        I32LtU,
        If(BlockType::Empty),
        I32Const(4),
        LocalSet(2),
        End
    );
    emit!(
        f,
        GlobalGet(G_HEAP),
        LocalGet(2),
        I32Add,
        I32Const(1),
        I32Sub,
        I32Const(0),
        LocalGet(2),
        I32Sub,
        I32And,
        LocalSet(4)
    );
    emit!(f, LocalGet(4), LocalGet(3), I32Add, LocalSet(5));
    emit!(
        f,
        LocalGet(5),
        MemorySize(0),
        I32Const(16),
        I32Shl,
        I32GtU,
        If(BlockType::Empty)
    );
    emit!(
        f,
        LocalGet(5),
        MemorySize(0),
        I32Const(16),
        I32Shl,
        I32Sub,
        I32Const(65535),
        I32Add,
        I32Const(16),
        I32ShrU,
        MemoryGrow(0),
        I32Const(-1),
        I32Eq,
        If(BlockType::Empty),
        Unreachable,
        End,
        End
    );
    emit!(f, LocalGet(5), GlobalSet(G_HEAP));
    emit!(
        f,
        LocalGet(0),
        I32Const(0),
        I32Ne,
        LocalGet(1),
        I32Const(0),
        I32GtU,
        I32And
    );
    emit!(
        f,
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
        End
    );
    emit!(f, LocalGet(4), End);
    f
}

/// Read all stdin into `(G_IN_PTR, G_IN_LEN)` and initialize `(G_OUT_PTR, G_OUT_LEN=0, G_OUT_CAP=4096)`.
fn build_init_io_fn(
    imp_get_stdin: u32,
    imp_blocking_read: u32,
    imp_drop_in: u32,
    imp_drop_err: u32,
    fn_realloc: u32,
) -> Function {
    // locals: 0=h_in, 1=buf_ptr, 2=buf_len, 3=buf_cap, 4=c_ptr, 5=c_len, 6=new_cap
    let mut f = Function::new([(7, ValType::I32)]);
    emit!(f, Call(imp_get_stdin), LocalSet(0));
    emit!(
        f,
        I32Const(0),
        I32Const(0),
        I32Const(8),
        I32Const(4096),
        Call(fn_realloc),
        LocalSet(1)
    );
    emit!(f, I32Const(0), LocalSet(2), I32Const(4096), LocalSet(3));

    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty));
    emit!(
        f,
        LocalGet(0),
        I64Const(16384),
        I32Const(RET0 as i32),
        Call(imp_blocking_read)
    );
    emit!(
        f,
        I32Const(RET0 as i32),
        I32Load8U(ma(0, 0)),
        I32Const(0),
        I32Ne,
        If(BlockType::Empty)
    );
    emit!(
        f,
        I32Const(RET0 as i32),
        I32Load8U(ma(0, 4)),
        I32Const(0),
        I32Eq,
        If(BlockType::Empty)
    );
    emit!(
        f,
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
        I32Load(ma(2, 8)),
        LocalTee(5),
        I32Eqz,
        BrIf(1)
    );
    emit!(
        f,
        I32Const(RET0 as i32),
        I32Load(ma(2, 4)),
        LocalSet(4)
    );
    emit!(
        f,
        LocalGet(2),
        LocalGet(5),
        I32Add,
        LocalGet(3),
        I32GtU,
        If(BlockType::Empty)
    );
    emit!(
        f,
        LocalGet(3),
        I32Const(1),
        I32Shl,
        LocalGet(2),
        LocalGet(5),
        I32Add,
        I32Const(4096),
        I32Add
    );
    emit!(
        f,
        LocalGet(3),
        I32Const(1),
        I32Shl,
        LocalGet(2),
        LocalGet(5),
        I32Add,
        I32GtU,
        Select,
        LocalSet(6)
    );
    emit!(
        f,
        LocalGet(1),
        LocalGet(2),
        I32Const(8),
        LocalGet(6),
        Call(fn_realloc),
        LocalSet(1)
    );
    emit!(f, LocalGet(6), LocalSet(3), End);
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
        }
    );
    emit!(f, LocalGet(2), LocalGet(5), I32Add, LocalSet(2), Br(0), End, End);
    emit!(f, LocalGet(0), Call(imp_drop_in));
    emit!(
        f,
        LocalGet(1),
        GlobalSet(G_IN_PTR),
        LocalGet(2),
        GlobalSet(G_IN_LEN)
    );

    // Init OUT buffer (4096 B)
    emit!(
        f,
        I32Const(0),
        I32Const(0),
        I32Const(8),
        I32Const(4096),
        Call(fn_realloc),
        GlobalSet(G_OUT_PTR)
    );
    emit!(
        f,
        I32Const(0),
        GlobalSet(G_OUT_LEN),
        I32Const(4096),
        GlobalSet(G_OUT_CAP),
        End
    );
    f
}

/// `flush_out()` -> writes `G_OUT_PTR[0..G_OUT_LEN]` in `<= 4096 B` chunks to stdout.
fn build_flush_out_fn(
    imp_get_stdout: u32,
    imp_blocking_write: u32,
    imp_drop_out: u32,
    imp_drop_err: u32,
) -> Function {
    // locals: 0=h_out, 1=off, 2=chunk, 3=total
    let mut f = Function::new([(4, ValType::I32)]);
    emit!(
        f,
        GlobalGet(G_OUT_LEN),
        LocalTee(3),
        I32Eqz,
        If(BlockType::Empty),
        Return,
        End
    );
    emit!(f, Call(imp_get_stdout), LocalSet(0), I32Const(0), LocalSet(1));
    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty));
    emit!(f, LocalGet(1), LocalGet(3), I32GeU, BrIf(1));
    emit!(
        f,
        LocalGet(3),
        LocalGet(1),
        I32Sub,
        I32Const(4096),
        LocalGet(3),
        LocalGet(1),
        I32Sub
    );
    emit!(f, I32Const(4096), I32LtU, Select, LocalSet(2));
    emit!(
        f,
        LocalGet(0),
        GlobalGet(G_OUT_PTR),
        LocalGet(1),
        I32Add,
        LocalGet(2),
        I32Const(RET0 as i32),
        Call(imp_blocking_write)
    );
    emit!(
        f,
        I32Const(RET0 as i32),
        I32Load8U(ma(0, 0)),
        I32Const(0),
        I32Ne,
        If(BlockType::Empty)
    );
    emit!(
        f,
        I32Const(RET0 as i32),
        I32Load8U(ma(0, 4)),
        I32Const(0),
        I32Eq,
        If(BlockType::Empty)
    );
    emit!(
        f,
        I32Const(RET0 as i32),
        I32Load(ma(2, 8)),
        Call(imp_drop_err),
        End,
        Br(2),
        End
    );
    emit!(f, LocalGet(1), LocalGet(2), I32Add, LocalSet(1), Br(0), End, End);
    emit!(f, LocalGet(0), Call(imp_drop_out), End);
    f
}

/// `out_reserve(extra: i32)`: ensures `G_OUT_LEN + extra <= G_OUT_CAP`.
fn build_out_reserve_fn(fn_realloc: u32) -> Function {
    // param 0=extra; locals 1=need, 2=new_cap
    let mut f = Function::new([(2, ValType::I32)]);
    emit!(
        f,
        GlobalGet(G_OUT_LEN),
        LocalGet(0),
        I32Add,
        LocalTee(1),
        GlobalGet(G_OUT_CAP),
        I32GtU,
        If(BlockType::Empty)
    );
    emit!(
        f,
        GlobalGet(G_OUT_CAP),
        I32Const(1),
        I32Shl,
        LocalGet(1),
        I32Const(4096),
        I32Add,
        GlobalGet(G_OUT_CAP),
        I32Const(1),
        I32Shl,
        LocalGet(1),
        I32GtU,
        Select,
        LocalSet(2)
    );
    emit!(
        f,
        GlobalGet(G_OUT_PTR),
        GlobalGet(G_OUT_LEN),
        I32Const(8),
        LocalGet(2),
        Call(fn_realloc),
        GlobalSet(G_OUT_PTR)
    );
    emit!(f, LocalGet(2), GlobalSet(G_OUT_CAP), End, End);
    f
}

/// `out_bytes(src_ptr: i32, len: i32)`
fn build_out_bytes_fn(fn_reserve: u32) -> Function {
    let mut f = Function::new([]);
    emit!(
        f,
        LocalGet(1),
        I32Const(0),
        I32LeS,
        If(BlockType::Empty),
        Return,
        End
    );
    emit!(f, LocalGet(1), Call(fn_reserve));
    emit!(
        f,
        GlobalGet(G_OUT_PTR),
        GlobalGet(G_OUT_LEN),
        I32Add,
        LocalGet(0),
        LocalGet(1),
        MemoryCopy {
            src_mem: 0,
            dst_mem: 0
        }
    );
    emit!(
        f,
        GlobalGet(G_OUT_LEN),
        LocalGet(1),
        I32Add,
        GlobalSet(G_OUT_LEN),
        End
    );
    f
}

/// `out_u8(byte: i32)`
fn build_out_u8_fn(fn_reserve: u32) -> Function {
    let mut f = Function::new([]);
    emit!(f, I32Const(1), Call(fn_reserve));
    emit!(
        f,
        GlobalGet(G_OUT_PTR),
        GlobalGet(G_OUT_LEN),
        I32Add,
        LocalGet(0),
        I32Store8(ma(0, 0))
    );
    emit!(
        f,
        GlobalGet(G_OUT_LEN),
        I32Const(1),
        I32Add,
        GlobalSet(G_OUT_LEN),
        End
    );
    f
}

/// `out_int(val: i64)` -> appends signed decimal ASCII representation.
fn build_out_int_fn(fn_out_u8: u32) -> Function {
    // param 0=val(i64); locals: 1=u(i64), 2=cnt(i32), 3=tmp_base(i32)
    // Use scratch bytes at `MEM_BUF_BASE`? No, user owns MEM_BUF! Use `RET0` (`16..48`, 32 bytes free).
    let mut f = Function::new([(1, ValType::I64), (2, ValType::I32)]);
    emit!(
        f,
        LocalGet(0),
        I64Eqz,
        If(BlockType::Empty),
        I32Const(b'0' as i32),
        Call(fn_out_u8),
        Return,
        End
    );
    emit!(
        f,
        LocalGet(0),
        I64Const(0),
        I64LtS,
        If(BlockType::Empty),
        I32Const(b'-' as i32),
        Call(fn_out_u8),
        I64Const(0),
        LocalGet(0),
        I64Sub,
        LocalSet(1),
        Else,
        LocalGet(0),
        LocalSet(1),
        End
    );
    emit!(f, I32Const(0), LocalSet(2));
    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty));
    emit!(f, LocalGet(1), I64Eqz, BrIf(1));
    emit!(
        f,
        I32Const(RET0 as i32),
        LocalGet(2),
        I32Add,
        LocalGet(1),
        I64Const(10),
        I64RemU,
        I32WrapI64,
        I32Const(b'0' as i32),
        I32Add,
        I32Store8(ma(0, 0))
    );
    emit!(
        f,
        LocalGet(1),
        I64Const(10),
        I64DivU,
        LocalSet(1),
        LocalGet(2),
        I32Const(1),
        I32Add,
        LocalSet(2),
        Br(0),
        End,
        End
    );
    // Emit digits in reverse
    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty));
    emit!(f, LocalGet(2), I32Eqz, BrIf(1));
    emit!(f, LocalGet(2), I32Const(1), I32Sub, LocalTee(2));
    emit!(
        f,
        I32Const(RET0 as i32),
        I32Add,
        I32Load8U(ma(0, 0)),
        Call(fn_out_u8),
        Br(0),
        End,
        End
    );
    emit!(f, End);
    f
}

/// `out_hex(val: i64, digits: i32)` -> appends `digits.clamp(1, 16)` lowercase hex chars.
fn build_out_hex_fn(fn_out_u8: u32) -> Function {
    // param 0=val(i64), 1=digits(i32); locals: 2=i(i32), 3=nib(i32)
    let mut f = Function::new([(2, ValType::I32)]);
    emit!(
        f,
        LocalGet(1),
        I32Const(1),
        I32LtS,
        If(BlockType::Empty),
        I32Const(1),
        LocalSet(1),
        End
    );
    emit!(
        f,
        LocalGet(1),
        I32Const(16),
        I32GtS,
        If(BlockType::Empty),
        I32Const(16),
        LocalSet(1),
        End
    );
    emit!(f, LocalGet(1), LocalSet(2));
    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty));
    emit!(f, LocalGet(2), I32Eqz, BrIf(1));
    emit!(f, LocalGet(2), I32Const(1), I32Sub, LocalSet(2));
    emit!(
        f,
        LocalGet(0),
        LocalGet(2),
        I32Const(2),
        I32Shl,
        I64ExtendI32U,
        I64ShrU,
        I32WrapI64,
        I32Const(0xF),
        I32And,
        LocalTee(3)
    );
    emit!(
        f,
        I32Const(10),
        I32LtU,
        If(BlockType::Result(ValType::I32)),
        LocalGet(3),
        I32Const(b'0' as i32),
        I32Add,
        Else,
        LocalGet(3),
        I32Const((b'a' - 10) as i32),
        I32Add,
        End
    );
    emit!(f, Call(fn_out_u8), Br(0), End, End, End);
    f
}

/// `in_int(nth: i32) -> i64`: parses the `nth` (`0`-based) signed integer from `stdin`.
fn build_in_int_fn() -> Function {
    // param 0=nth(i32); locals: 1=pos(i32), 2=len(i32), 3=idx(i32), 4=neg(i32), 5=ch(i32), 6=acc(i64)
    let mut f = Function::new([(5, ValType::I32), (1, ValType::I64)]);
    emit!(
        f,
        I32Const(0),
        LocalSet(1),
        GlobalGet(G_IN_LEN),
        LocalSet(2),
        I32Const(0),
        LocalSet(3)
    );
    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty));
    // Skip non-digits (keeping `-` only when followed by an ASCII digit)
    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty));
    emit!(f, LocalGet(1), LocalGet(2), I32GeU, BrIf(3));
    emit!(
        f,
        GlobalGet(G_IN_PTR),
        LocalGet(1),
        I32Add,
        I32Load8U(ma(0, 0)),
        LocalSet(5)
    );
    emit!(
        f,
        LocalGet(5),
        I32Const(b'0' as i32),
        I32GeU,
        LocalGet(5),
        I32Const(b'9' as i32),
        I32LeU,
        I32And,
        BrIf(1)
    );
    emit!(
        f,
        LocalGet(5),
        I32Const(b'-' as i32),
        I32Eq,
        LocalGet(1),
        I32Const(1),
        I32Add,
        LocalGet(2),
        I32LtU,
        I32And,
        If(BlockType::Empty)
    );
    emit!(
        f,
        GlobalGet(G_IN_PTR),
        LocalGet(1),
        I32Const(1),
        I32Add,
        I32Add,
        I32Load8U(ma(0, 0)),
        LocalSet(5)
    );
    emit!(
        f,
        LocalGet(5),
        I32Const(b'0' as i32),
        I32GeU,
        LocalGet(5),
        I32Const(b'9' as i32),
        I32LeU,
        I32And,
        BrIf(2),
        End
    );
    emit!(f, LocalGet(1), I32Const(1), I32Add, LocalSet(1), Br(0), End, End);

    // Parse sign + digits
    emit!(f, I32Const(0), LocalSet(4), I64Const(0), LocalSet(6));
    emit!(
        f,
        GlobalGet(G_IN_PTR),
        LocalGet(1),
        I32Add,
        I32Load8U(ma(0, 0)),
        I32Const(b'-' as i32),
        I32Eq,
        If(BlockType::Empty)
    );
    emit!(
        f,
        I32Const(1),
        LocalSet(4),
        LocalGet(1),
        I32Const(1),
        I32Add,
        LocalSet(1),
        End
    );

    emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty));
    emit!(f, LocalGet(1), LocalGet(2), I32GeU, BrIf(1));
    emit!(
        f,
        GlobalGet(G_IN_PTR),
        LocalGet(1),
        I32Add,
        I32Load8U(ma(0, 0)),
        LocalSet(5)
    );
    emit!(
        f,
        LocalGet(5),
        I32Const(b'0' as i32),
        I32LtU,
        LocalGet(5),
        I32Const(b'9' as i32),
        I32GtU,
        I32Or,
        BrIf(1)
    );
    emit!(
        f,
        LocalGet(6),
        I64Const(10),
        I64Mul,
        LocalGet(5),
        I32Const(b'0' as i32),
        I32Sub,
        I64ExtendI32U,
        I64Add,
        LocalSet(6)
    );
    emit!(f, LocalGet(1), I32Const(1), I32Add, LocalSet(1), Br(0), End, End);

    emit!(
        f,
        LocalGet(3),
        LocalGet(0),
        I32Eq,
        If(BlockType::Empty),
        LocalGet(4),
        If(BlockType::Result(ValType::I64)),
        I64Const(0),
        LocalGet(6),
        I64Sub,
        Else,
        LocalGet(6),
        End,
        Return,
        End
    );
    emit!(f, LocalGet(3), I32Const(1), I32Add, LocalSet(3), Br(0), End, End);
    emit!(f, I64Const(0), End);
    f
}

struct FnCodegenCtx<'a> {
    rt: &'a RuntimeIds,
    pool: &'a mut StaticPool,
    locals: HashMap<String, u32>,
    tmp_i32_a: u32,
    tmp_i32_b: u32,
    tmp_i32_c: u32,
    tmp_i64_a: u32,
    tmp_i64_b: u32,
    is_main: bool,
    depth: u32,
    loops: Vec<(u32, u32)>, // (continue_depth, break_depth)
}

fn collect_local_names(stmts: &[Stmt], map: &mut HashMap<String, u32>, next_idx: &mut u32) {
    for st in stmts {
        match st {
            Stmt::Let(name, _) | Stmt::Assign(name, _) => {
                if !map.contains_key(name) {
                    map.insert(name.clone(), *next_idx);
                    *next_idx += 1;
                }
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_local_names(then_body, map, next_idx);
                collect_local_names(else_body, map, next_idx);
            }
            Stmt::While { body, .. } => collect_local_names(body, map, next_idx),
            _ => {}
        }
    }
}

fn emit_expr(f: &mut Function, ctx: &mut FnCodegenCtx<'_>, e: &Expr) -> Result<(), String> {
    match e {
        Expr::Int(v) => emit!(f, I64Const(*v)),
        Expr::Var(name) => {
            let &idx = ctx
                .locals
                .get(name)
                .ok_or_else(|| format!("FnUndefinedVar: unknown variable `{name}`"))?;
            emit!(f, LocalGet(idx));
        }
        Expr::Unary(op, inner) => {
            match op {
                UnaryOp::Neg => {
                    emit!(f, I64Const(0));
                    emit_expr(f, ctx, inner)?;
                    emit!(f, I64Sub);
                }
                UnaryOp::LogNot => {
                    emit_expr(f, ctx, inner)?;
                    emit!(f, I64Eqz, I64ExtendI32U);
                }
                UnaryOp::BitNot => {
                    emit_expr(f, ctx, inner)?;
                    emit!(f, I64Const(-1), I64Xor);
                }
            }
        }
        Expr::Bin(BinOp::LogAnd, a, b) => {
            emit_expr(f, ctx, a)?;
            emit!(
                f,
                I64Const(0),
                I64Ne,
                If(BlockType::Result(ValType::I64))
            );
            ctx.depth += 1;
            emit_expr(f, ctx, b)?;
            emit!(
                f,
                I64Const(0),
                I64Ne,
                I64ExtendI32U,
                Else,
                I64Const(0),
                End
            );
            ctx.depth -= 1;
        }
        Expr::Bin(BinOp::LogOr, a, b) => {
            emit_expr(f, ctx, a)?;
            emit!(
                f,
                I64Const(0),
                I64Ne,
                If(BlockType::Result(ValType::I64))
            );
            ctx.depth += 1;
            emit!(f, I64Const(1), Else);
            emit_expr(f, ctx, b)?;
            emit!(f, I64Const(0), I64Ne, I64ExtendI32U, End);
            ctx.depth -= 1;
        }
        Expr::Bin(op, a, b) => {
            emit_expr(f, ctx, a)?;
            emit_expr(f, ctx, b)?;
            match op {
                BinOp::BitOr => emit!(f, I64Or),
                BinOp::BitXor => emit!(f, I64Xor),
                BinOp::BitAnd => emit!(f, I64And),
                BinOp::Eq => emit!(f, I64Eq, I64ExtendI32U),
                BinOp::Ne => emit!(f, I64Ne, I64ExtendI32U),
                BinOp::Lt => emit!(f, I64LtS, I64ExtendI32U),
                BinOp::Le => emit!(f, I64LeS, I64ExtendI32U),
                BinOp::Gt => emit!(f, I64GtS, I64ExtendI32U),
                BinOp::Ge => emit!(f, I64GeS, I64ExtendI32U),
                BinOp::Shl => emit!(f, I64Shl),
                BinOp::ShrS => emit!(f, I64ShrS),
                BinOp::ShrU => emit!(f, I64ShrU),
                BinOp::Add => emit!(f, I64Add),
                BinOp::Sub => emit!(f, I64Sub),
                BinOp::Mul => emit!(f, I64Mul),
                BinOp::DivS => emit!(f, I64DivS),
                BinOp::RemS => emit!(f, I64RemS),
                BinOp::LogAnd | BinOp::LogOr => unreachable!(),
            }
        }
        Expr::Call(name, args) => emit_call(f, ctx, name, args)?,
    }
    Ok(())
}

fn req_expr_args<'a>(fname: &str, args: &'a [CallArg], want: usize) -> Result<Vec<&'a Expr>, String> {
    if args.len() != want {
        return Err(format!(
            "FnArityError: `{fname}` expects {want} argument(s), got {}",
            args.len()
        ));
    }
    let mut out = Vec::with_capacity(want);
    for a in args {
        match a {
            CallArg::Expr(e) => out.push(e),
            CallArg::Str(_) => {
                return Err(format!(
                    "FnTypeError: `{fname}` expected integer expression, got string literal"
                ));
            }
        }
    }
    Ok(out)
}

fn emit_out_clamped(
    f: &mut Function,
    ctx: &mut FnCodegenCtx<'_>,
    ptr_op: impl Fn(&mut Function),
    lim_op: impl Fn(&mut Function),
    off_e: &Expr,
    len_e: &Expr,
) -> Result<(), String> {
    let ta = ctx.tmp_i32_a; // off
    let tb = ctx.tmp_i32_b; // len / avail
    emit_expr(f, ctx, off_e)?;
    emit!(f, I32WrapI64);
    emit_expr(f, ctx, len_e)?;
    emit!(f, I32WrapI64, LocalSet(tb), LocalSet(ta));

    emit!(
        f,
        LocalGet(ta),
        I32Const(0),
        I32GeS,
        LocalGet(tb),
        I32Const(0),
        I32GtS,
        I32And,
        LocalGet(ta)
    );
    lim_op(f);
    emit!(f, I32LtS, I32And, If(BlockType::Empty));
    ctx.depth += 1;
    // clamp tb = min(tb, lim - ta)
    ptr_op(f);
    emit!(f, LocalGet(ta), I32Add);
    lim_op(f);
    emit!(
        f,
        LocalGet(ta),
        I32Sub,
        LocalGet(tb),
        LocalGet(tb)
    );
    lim_op(f);
    emit!(
        f,
        LocalGet(ta),
        I32Sub,
        I32GtS,
        Select,
        Call(ctx.rt.fn_out_bytes),
        End
    );
    ctx.depth -= 1;
    emit!(f, I64Const(0));
    Ok(())
}

fn emit_call(
    f: &mut Function,
    ctx: &mut FnCodegenCtx<'_>,
    name: &str,
    args: &[CallArg],
) -> Result<(), String> {
    let ta = ctx.tmp_i32_a;
    let tb = ctx.tmp_i32_b;
    let tc = ctx.tmp_i32_c;
    let t64 = ctx.tmp_i64_a;
    let t64b = ctx.tmp_i64_b;
    match name {
        "in_len" => {
            let _ = req_expr_args(name, args, 0)?;
            emit!(f, GlobalGet(G_IN_LEN), I64ExtendI32U);
        }
        "rx_len" => {
            let _ = req_expr_args(name, args, 0)?;
            emit!(f, GlobalGet(G_RX_LEN), I64ExtendI32U);
        }
        "in_u8" => {
            let a = req_expr_args(name, args, 1)?;
            emit_expr(f, ctx, a[0])?;
            emit!(
                f,
                LocalTee(t64),
                I64Const(0),
                I64GeS,
                LocalGet(t64),
                GlobalGet(G_IN_LEN),
                I64ExtendI32U,
                I64LtS,
                I32And,
                If(BlockType::Result(ValType::I64))
            );
            ctx.depth += 1;
            emit!(
                f,
                GlobalGet(G_IN_PTR),
                LocalGet(t64),
                I32WrapI64,
                I32Add,
                I64Load8U(ma(0, 0)),
                Else,
                I64Const(-1),
                End
            );
            ctx.depth -= 1;
        }
        "in_u16le" | "in_i16le" | "in_u16be" => {
            let a = req_expr_args(name, args, 1)?;
            emit_expr(f, ctx, a[0])?;
            emit!(
                f,
                LocalTee(t64),
                I64Const(0),
                I64GeS,
                LocalGet(t64),
                I64Const(2),
                I64Add,
                GlobalGet(G_IN_LEN),
                I64ExtendI32U,
                I64LeS,
                I32And,
                If(BlockType::Result(ValType::I64))
            );
            ctx.depth += 1;
            emit!(
                f,
                GlobalGet(G_IN_PTR),
                LocalGet(t64),
                I32WrapI64,
                I32Add,
                LocalSet(ta)
            );
            match name {
                "in_u16le" => emit!(f, LocalGet(ta), I64Load16U(ma(0, 0))),
                "in_i16le" => emit!(f, LocalGet(ta), I64Load16S(ma(0, 0))),
                "in_u16be" => {
                    emit!(
                        f,
                        LocalGet(ta),
                        I64Load8U(ma(0, 0)),
                        I64Const(8),
                        I64Shl,
                        LocalGet(ta),
                        I64Load8U(ma(0, 1)),
                        I64Or
                    );
                }
                _ => unreachable!(),
            }
            emit!(f, Else, I64Const(0), End);
            ctx.depth -= 1;
        }
        "in_u32le" | "in_u32be" => {
            let a = req_expr_args(name, args, 1)?;
            emit_expr(f, ctx, a[0])?;
            emit!(
                f,
                LocalTee(t64),
                I64Const(0),
                I64GeS,
                LocalGet(t64),
                I64Const(4),
                I64Add,
                GlobalGet(G_IN_LEN),
                I64ExtendI32U,
                I64LeS,
                I32And,
                If(BlockType::Result(ValType::I64))
            );
            ctx.depth += 1;
            emit!(
                f,
                GlobalGet(G_IN_PTR),
                LocalGet(t64),
                I32WrapI64,
                I32Add,
                LocalSet(ta)
            );
            if name == "in_u32le" {
                emit!(f, LocalGet(ta), I64Load32U(ma(0, 0)));
            } else {
                emit!(
                    f,
                    LocalGet(ta),
                    I64Load8U(ma(0, 0)),
                    I64Const(24),
                    I64Shl,
                    LocalGet(ta),
                    I64Load8U(ma(0, 1)),
                    I64Const(16),
                    I64Shl,
                    I64Or,
                    LocalGet(ta),
                    I64Load8U(ma(0, 2)),
                    I64Const(8),
                    I64Shl,
                    I64Or,
                    LocalGet(ta),
                    I64Load8U(ma(0, 3)),
                    I64Or
                );
            }
            emit!(f, Else, I64Const(0), End);
            ctx.depth -= 1;
        }
        "in_int" => {
            let a = req_expr_args(name, args, 1)?;
            emit_expr(f, ctx, a[0])?;
            emit!(f, I32WrapI64, Call(ctx.rt.fn_in_int));
        }
        "rx_u8" => {
            let a = req_expr_args(name, args, 1)?;
            emit_expr(f, ctx, a[0])?;
            emit!(
                f,
                LocalTee(t64),
                I64Const(0),
                I64GeS,
                LocalGet(t64),
                GlobalGet(G_RX_LEN),
                I64ExtendI32U,
                I64LtS,
                I32And,
                If(BlockType::Result(ValType::I64))
            );
            ctx.depth += 1;
            emit!(
                f,
                GlobalGet(G_RX_PTR),
                LocalGet(t64),
                I32WrapI64,
                I32Add,
                I64Load8U(ma(0, 0)),
                Else,
                I64Const(-1),
                End
            );
            ctx.depth -= 1;
        }
        "mem_u8" => {
            let a = req_expr_args(name, args, 1)?;
            emit_expr(f, ctx, a[0])?;
            emit!(
                f,
                I64Const(MEM_BUF_MASK),
                I64And,
                I32WrapI64,
                I32Const(MEM_BUF_BASE as i32),
                I32Add,
                I64Load8U(ma(0, 0))
            );
        }
        "set_u8" => {
            let a = req_expr_args(name, args, 2)?;
            emit_expr(f, ctx, a[0])?;
            emit!(
                f,
                I64Const(MEM_BUF_MASK),
                I64And,
                I32WrapI64,
                I32Const(MEM_BUF_BASE as i32),
                I32Add
            );
            emit_expr(f, ctx, a[1])?;
            emit!(f, I64Store8(ma(0, 0)), I64Const(0));
        }
        "mem_i64" => {
            let a = req_expr_args(name, args, 1)?;
            emit_expr(f, ctx, a[0])?;
            emit!(
                f,
                I64Const(MEM_I64_SLOTS_MASK),
                I64And,
                I32WrapI64,
                I32Const(3),
                I32Shl,
                I32Const(MEM_BUF_BASE as i32),
                I32Add,
                I64Load(ma(3, 0))
            );
        }
        "set_i64" => {
            let a = req_expr_args(name, args, 2)?;
            emit_expr(f, ctx, a[0])?;
            emit!(
                f,
                I64Const(MEM_I64_SLOTS_MASK),
                I64And,
                I32WrapI64,
                I32Const(3),
                I32Shl,
                I32Const(MEM_BUF_BASE as i32),
                I32Add
            );
            emit_expr(f, ctx, a[1])?;
            emit!(f, I64Store(ma(3, 0)), I64Const(0));
        }
        "out_u8" => {
            let a = req_expr_args(name, args, 1)?;
            emit_expr(f, ctx, a[0])?;
            emit!(f, I32WrapI64, Call(ctx.rt.fn_out_u8), I64Const(0));
        }
        "out_u16le" => {
            let a = req_expr_args(name, args, 1)?;
            emit_expr(f, ctx, a[0])?;
            emit!(
                f,
                LocalTee(t64),
                I32WrapI64,
                Call(ctx.rt.fn_out_u8),
                LocalGet(t64),
                I64Const(8),
                I64ShrU,
                I32WrapI64,
                Call(ctx.rt.fn_out_u8),
                I64Const(0)
            );
        }
        "out_u32le" => {
            let a = req_expr_args(name, args, 1)?;
            emit_expr(f, ctx, a[0])?;
            emit!(f, LocalSet(t64));
            for sh in [0i64, 8, 16, 24] {
                emit!(
                    f,
                    LocalGet(t64),
                    I64Const(sh),
                    I64ShrU,
                    I32WrapI64,
                    Call(ctx.rt.fn_out_u8)
                );
            }
            emit!(f, I64Const(0));
        }
        "out_int" => {
            let a = req_expr_args(name, args, 1)?;
            emit_expr(f, ctx, a[0])?;
            emit!(f, Call(ctx.rt.fn_out_int), I64Const(0));
        }
        "out_hex" => {
            let a = req_expr_args(name, args, 2)?;
            emit_expr(f, ctx, a[0])?;
            emit_expr(f, ctx, a[1])?;
            emit!(f, I32WrapI64, Call(ctx.rt.fn_out_hex), I64Const(0));
        }
        "out_str" => {
            if args.len() != 1 {
                return Err("FnArityError: `out_str` expects 1 string literal".into());
            }
            let CallArg::Str(ref bytes) = args[0] else {
                return Err("FnTypeError: `out_str` argument must be a string literal".into());
            };
            let (s_ptr, s_len) = ctx.pool.intern(bytes)?;
            emit!(
                f,
                I32Const(s_ptr),
                I32Const(s_len),
                Call(ctx.rt.fn_out_bytes),
                I64Const(0)
            );
        }
        "out_in" => {
            let a = req_expr_args(name, args, 2)?;
            emit_out_clamped(
                f,
                ctx,
                |f| emit!(f, GlobalGet(G_IN_PTR)),
                |f| emit!(f, GlobalGet(G_IN_LEN)),
                a[0],
                a[1],
            )?;
        }
        "out_rx" => {
            let a = req_expr_args(name, args, 2)?;
            emit_out_clamped(
                f,
                ctx,
                |f| emit!(f, GlobalGet(G_RX_PTR)),
                |f| emit!(f, GlobalGet(G_RX_LEN)),
                a[0],
                a[1],
            )?;
        }
        "out_mem" => {
            let a = req_expr_args(name, args, 2)?;
            emit_out_clamped(
                f,
                ctx,
                |f| emit!(f, I32Const(MEM_BUF_BASE as i32)),
                |f| emit!(f, I32Const(MEM_BUF_BYTES as i32)),
                a[0],
                a[1],
            )?;
        }
        "copy_mem" | "copy_rx" => {
            let a = req_expr_args(name, args, 3)?;
            emit_expr(f, ctx, a[0])?;
            emit!(f, I32WrapI64, LocalSet(ta)); // dst_off in MEM_BUF
            emit_expr(f, ctx, a[1])?;
            emit!(f, I32WrapI64, LocalSet(tb)); // src_off in MEM_BUF or G_RX_PTR
            emit_expr(f, ctx, a[2])?;
            emit!(f, I32WrapI64, LocalSet(tc)); // byte_len
            // Bounds check: dst >= 0 && src >= 0 && len > 0 && dst + len <= MEM_BUF_BYTES && src + len <= src_cap
            emit!(
                f,
                LocalGet(ta),
                I32Const(0),
                I32GeS,
                LocalGet(tb),
                I32Const(0),
                I32GeS,
                I32And,
                LocalGet(tc),
                I32Const(0),
                I32GtS,
                I32And,
                LocalGet(tc),
                I32Const(MEM_BUF_BYTES as i32),
                LocalGet(ta),
                I32Sub,
                I32LeS,
                I32And
            );
            if name == "copy_rx" {
                emit!(
                    f,
                    LocalGet(tb),
                    GlobalGet(G_RX_LEN),
                    I32LeS,
                    I32And,
                    LocalGet(tc),
                    GlobalGet(G_RX_LEN),
                    LocalGet(tb),
                    I32Sub,
                    I32LeS,
                    I32And
                );
            } else {
                emit!(
                    f,
                    LocalGet(tb),
                    I32Const(MEM_BUF_BYTES as i32),
                    I32LeS,
                    I32And,
                    LocalGet(tc),
                    I32Const(MEM_BUF_BYTES as i32),
                    LocalGet(tb),
                    I32Sub,
                    I32LeS,
                    I32And
                );
            }
            emit!(f, If(BlockType::Result(ValType::I64)));
            ctx.depth += 1;
            emit!(
                f,
                I32Const(MEM_BUF_BASE as i32),
                LocalGet(ta),
                I32Add
            );
            if name == "copy_rx" {
                emit!(f, GlobalGet(G_RX_PTR), LocalGet(tb), I32Add);
            } else {
                emit!(f, I32Const(MEM_BUF_BASE as i32), LocalGet(tb), I32Add);
            }
            emit!(
                f,
                LocalGet(tc),
                MemoryCopy {
                    src_mem: 0,
                    dst_mem: 0
                },
                LocalGet(tc),
                I64ExtendI32U,
                Else,
                I64Const(0),
                End
            );
            ctx.depth -= 1;
        }
        "min" | "max" => {
            let a = req_expr_args(name, args, 2)?;
            emit_expr(f, ctx, a[0])?;
            emit_expr(f, ctx, a[1])?;
            emit!(
                f,
                LocalSet(t64b),
                LocalSet(t64),
                LocalGet(t64),
                LocalGet(t64b),
                LocalGet(t64),
                LocalGet(t64b)
            );
            if name == "min" {
                emit!(f, I64LtS, Select);
            } else {
                emit!(f, I64GtS, Select);
            }
        }
        "abs" => {
            let a = req_expr_args(name, args, 1)?;
            emit_expr(f, ctx, a[0])?;
            emit!(
                f,
                LocalTee(t64),
                I64Const(0),
                I64LtS,
                If(BlockType::Result(ValType::I64)),
                I64Const(0),
                LocalGet(t64),
                I64Sub,
                Else,
                LocalGet(t64),
                End
            );
        }
        "trap" => {
            let _ = req_expr_args(name, args, 0)?;
            emit!(f, Unreachable);
        }
        "hw_info" => {
            let _ = req_expr_args(name, args, 0)?;
            let imp = ctx.rt.imp_hw_info.unwrap();
            emit!(f, I32Const(RET0 as i32), Call(imp));
            emit!(
                f,
                I32Const(RET0 as i32),
                I32Load8U(ma(0, 0)),
                I32Eqz,
                If(BlockType::Result(ValType::I64))
            );
            ctx.depth += 1;
            emit!(
                f,
                I32Const(RET0 as i32),
                I32Load(ma(2, 4)),
                GlobalSet(G_RX_PTR),
                I32Const(RET0 as i32),
                I32Load(ma(2, 8)),
                LocalTee(ta),
                GlobalSet(G_RX_LEN),
                LocalGet(ta),
                I64ExtendI32U,
                Else,
                I32Const(0),
                GlobalSet(G_RX_LEN),
                I64Const(-1),
                End
            );
            ctx.depth -= 1;
        }
        "hw_xfer" => {
            let a = req_expr_args(name, args, 3)?;
            let imp = ctx.rt.imp_hw_xfer.unwrap();
            emit_expr(f, ctx, a[0])?;
            emit!(f, I64Const(MEM_BUF_MASK), I64And, I32WrapI64);
            emit_expr(f, ctx, a[1])?;
            emit!(f, I32WrapI64);
            emit_expr(f, ctx, a[2])?;
            emit!(
                f,
                I32WrapI64,
                LocalSet(tc),
                LocalSet(tb),
                LocalSet(ta)
            );
            // Clamp tx_len to [0, MEM_BUF_BYTES - ta]
            emit!(
                f,
                LocalGet(tb),
                I32Const(0),
                I32LtS,
                If(BlockType::Empty),
                I32Const(0),
                LocalSet(tb),
                End
            );
            emit!(
                f,
                LocalGet(ta),
                LocalGet(tb),
                I32Add,
                I32Const(MEM_BUF_BYTES as i32),
                I32GtS,
                If(BlockType::Empty),
                I32Const(MEM_BUF_BYTES as i32),
                LocalGet(ta),
                I32Sub,
                LocalSet(tb),
                End
            );
            emit!(
                f,
                I32Const(MEM_BUF_BASE as i32),
                LocalGet(ta),
                I32Add,
                LocalGet(tb),
                LocalGet(tc),
                I32Const(RET0 as i32),
                Call(imp)
            );
            emit!(
                f,
                I32Const(RET0 as i32),
                I32Load8U(ma(0, 0)),
                I32Eqz,
                If(BlockType::Result(ValType::I64))
            );
            ctx.depth += 1;
            emit!(
                f,
                I32Const(RET0 as i32),
                I32Load(ma(2, 4)),
                GlobalSet(G_RX_PTR),
                I32Const(RET0 as i32),
                I32Load(ma(2, 8)),
                LocalTee(ta),
                GlobalSet(G_RX_LEN),
                LocalGet(ta),
                I64ExtendI32U,
                Else,
                I32Const(0),
                GlobalSet(G_RX_LEN),
                I64Const(-1),
                End
            );
            ctx.depth -= 1;
        }
        "tool_call_in" | "tool_call_mem" => {
            if args.len() != 3 {
                return Err(format!("FnArityError: `{name}` expects (\"tool\", off, len)"));
            }
            let CallArg::Str(ref tbytes) = args[0] else {
                return Err(format!("FnTypeError: `{name}` first argument must be string literal"));
            };
            let (CallArg::Expr(ref off_e), CallArg::Expr(ref len_e)) = (&args[1], &args[2]) else {
                return Err(format!("FnTypeError: `{name}` off/len must be integer expressions"));
            };
            let (t_ptr, t_len) = ctx.pool.intern(tbytes)?;
            let imp = ctx.rt.imp_compose_call.unwrap();
            emit_expr(f, ctx, off_e)?;
            emit!(f, I32WrapI64);
            emit_expr(f, ctx, len_e)?;
            emit!(f, I32WrapI64, LocalSet(tb), LocalSet(ta));
            if name == "tool_call_in" {
                emit!(
                    f,
                    LocalGet(ta),
                    I32Const(0),
                    I32LtS,
                    If(BlockType::Empty),
                    I32Const(0),
                    LocalSet(ta),
                    End
                );
                emit!(
                    f,
                    LocalGet(ta),
                    GlobalGet(G_IN_LEN),
                    I32GtS,
                    If(BlockType::Empty),
                    GlobalGet(G_IN_LEN),
                    LocalSet(ta),
                    End
                );
                emit!(
                    f,
                    LocalGet(tb),
                    I32Const(0),
                    I32LtS,
                    If(BlockType::Empty),
                    I32Const(0),
                    LocalSet(tb),
                    End
                );
                emit!(
                    f,
                    LocalGet(ta),
                    LocalGet(tb),
                    I32Add,
                    GlobalGet(G_IN_LEN),
                    I32GtS,
                    If(BlockType::Empty),
                    GlobalGet(G_IN_LEN),
                    LocalGet(ta),
                    I32Sub,
                    LocalSet(tb),
                    End
                );
                emit!(
                    f,
                    I32Const(t_ptr),
                    I32Const(t_len),
                    GlobalGet(G_IN_PTR),
                    LocalGet(ta),
                    I32Add,
                    LocalGet(tb)
                );
            } else {
                emit!(
                    f,
                    LocalGet(ta),
                    I32Const((MEM_BUF_BYTES - 1) as i32),
                    I32And,
                    LocalSet(ta)
                );
                emit!(
                    f,
                    LocalGet(tb),
                    I32Const(0),
                    I32LtS,
                    If(BlockType::Empty),
                    I32Const(0),
                    LocalSet(tb),
                    End
                );
                emit!(
                    f,
                    LocalGet(ta),
                    LocalGet(tb),
                    I32Add,
                    I32Const(MEM_BUF_BYTES as i32),
                    I32GtS,
                    If(BlockType::Empty),
                    I32Const(MEM_BUF_BYTES as i32),
                    LocalGet(ta),
                    I32Sub,
                    LocalSet(tb),
                    End
                );
                emit!(
                    f,
                    I32Const(t_ptr),
                    I32Const(t_len),
                    I32Const(MEM_BUF_BASE as i32),
                    LocalGet(ta),
                    I32Add,
                    LocalGet(tb)
                );
            }
            emit!(f, I32Const(RET0 as i32), Call(imp));
            emit!(
                f,
                I32Const(RET0 as i32),
                I32Load8U(ma(0, 0)),
                I32Eqz,
                If(BlockType::Result(ValType::I64))
            );
            ctx.depth += 1;
            emit!(
                f,
                I32Const(RET0 as i32),
                I32Load(ma(2, 4)),
                GlobalSet(G_RX_PTR),
                I32Const(RET0 as i32),
                I32Load(ma(2, 8)),
                LocalTee(ta),
                GlobalSet(G_RX_LEN),
                LocalGet(ta),
                I64ExtendI32U,
                Else,
                I32Const(0),
                GlobalSet(G_RX_LEN),
                I64Const(-1),
                End
            );
            ctx.depth -= 1;
        }
        "blob_len" => {
            if args.len() != 1 {
                return Err("FnArityError: `blob_len` expects (\"64hex\")".into());
            }
            let CallArg::Str(ref sbytes) = args[0] else {
                return Err("FnTypeError: `blob_len` argument must be 64-hex string literal".into());
            };
            let norm = crate::wasm_cas::normalize_sha256_hex(
                std::str::from_utf8(sbytes).map_err(|_| "bad utf8")?,
            )?;
            let (s_ptr, s_len) = ctx.pool.intern(norm.as_bytes())?;
            let imp = ctx.rt.imp_cas_get.unwrap();
            emit!(
                f,
                I32Const(s_ptr),
                I32Const(s_len),
                I32Const(0),
                I32Const(0),
                I32Const(RET0 as i32),
                Call(imp)
            );
            emit!(
                f,
                I32Const(RET0 as i32),
                I32Load8U(ma(0, 0)),
                I32Eqz,
                I32Const(RET0 as i32),
                I32Load(ma(2, 8)),
                I32Const(8),
                I32GeU,
                I32And,
                If(BlockType::Result(ValType::I64))
            );
            ctx.depth += 1;
            emit!(
                f,
                I32Const(RET0 as i32),
                I32Load(ma(2, 4)),
                I64Load(ma(0, 0)),
                Else,
                I64Const(-1),
                End
            );
            ctx.depth -= 1;
        }
        "blob_read" => {
            if args.len() != 3 {
                return Err("FnArityError: `blob_read` expects (\"64hex\", offset, max_len)".into());
            }
            let CallArg::Str(ref sbytes) = args[0] else {
                return Err("FnTypeError: `blob_read` first arg must be 64-hex literal".into());
            };
            let (CallArg::Expr(ref off_e), CallArg::Expr(ref max_e)) = (&args[1], &args[2]) else {
                return Err("FnTypeError: `blob_read` offset/max_len must be integers".into());
            };
            let norm = crate::wasm_cas::normalize_sha256_hex(
                std::str::from_utf8(sbytes).map_err(|_| "bad utf8")?,
            )?;
            let (s_ptr, s_len) = ctx.pool.intern(norm.as_bytes())?;
            let imp = ctx.rt.imp_cas_get.unwrap();
            emit_expr(f, ctx, off_e)?;
            emit_expr(f, ctx, max_e)?;
            emit!(
                f,
                LocalSet(t64b),
                LocalSet(t64),
                I32Const(CAS_REQ as i32),
                LocalGet(t64),
                I64Store(ma(2, 0)),
                I32Const((CAS_REQ + 8) as i32),
                LocalGet(t64b),
                I32WrapI64,
                I32Store(ma(2, 0))
            );
            emit!(
                f,
                I32Const(s_ptr),
                I32Const(s_len),
                I32Const(CAS_REQ as i32),
                I32Const(12),
                I32Const(RET0 as i32),
                Call(imp)
            );
            emit!(
                f,
                I32Const(RET0 as i32),
                I32Load8U(ma(0, 0)),
                I32Eqz,
                If(BlockType::Result(ValType::I64))
            );
            ctx.depth += 1;
            emit!(
                f,
                I32Const(RET0 as i32),
                I32Load(ma(2, 4)),
                GlobalSet(G_RX_PTR),
                I32Const(RET0 as i32),
                I32Load(ma(2, 8)),
                LocalTee(ta),
                GlobalSet(G_RX_LEN),
                LocalGet(ta),
                I64ExtendI32U,
                Else,
                I32Const(0),
                GlobalSet(G_RX_LEN),
                I64Const(-1),
                End
            );
            ctx.depth -= 1;
        }
        other => {
            let Some(&(fn_idx, arity)) = ctx.rt.user_fns.get(other) else {
                return Err(format!("FnUnknownFunc: unknown function `{other}`"));
            };
            let exprs = req_expr_args(other, args, arity)?;
            for ex in exprs {
                emit_expr(f, ctx, ex)?;
            }
            emit!(f, Call(fn_idx));
        }
    }
    Ok(())
}

fn emit_stmts(f: &mut Function, ctx: &mut FnCodegenCtx<'_>, stmts: &[Stmt]) -> Result<(), String> {
    for st in stmts {
        match st {
            Stmt::Let(name, e) | Stmt::Assign(name, e) => {
                let &idx = ctx.locals.get(name).unwrap();
                emit_expr(f, ctx, e)?;
                emit!(f, LocalSet(idx));
            }
            Stmt::Expr(e) => {
                emit_expr(f, ctx, e)?;
                emit!(f, Drop);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                emit_expr(f, ctx, cond)?;
                emit!(f, I64Const(0), I64Ne, If(BlockType::Empty));
                ctx.depth += 1;
                emit_stmts(f, ctx, then_body)?;
                if !else_body.is_empty() {
                    emit!(f, Else);
                    emit_stmts(f, ctx, else_body)?;
                }
                emit!(f, End);
                ctx.depth -= 1;
            }
            Stmt::While { cond, body } => {
                emit!(f, Block(BlockType::Empty), Loop(BlockType::Empty));
                let break_d = ctx.depth + 1;
                let cont_d = ctx.depth + 2;
                ctx.depth += 2;
                ctx.loops.push((cont_d, break_d));

                emit_expr(f, ctx, cond)?;
                let br_out = ctx.depth - break_d;
                emit!(f, I64Eqz, BrIf(br_out));
                emit_stmts(f, ctx, body)?;
                let br_back = ctx.depth - cont_d;
                emit!(f, Br(br_back), End, End);

                ctx.loops.pop();
                ctx.depth -= 2;
            }
            Stmt::Break => {
                let &(_, break_d) = ctx
                    .loops
                    .last()
                    .ok_or_else(|| "FnControlError: `break` outside `while`".to_string())?;
                emit!(f, Br(ctx.depth - break_d));
            }
            Stmt::Continue => {
                let &(cont_d, _) = ctx
                    .loops
                    .last()
                    .ok_or_else(|| "FnControlError: `continue` outside `while`".to_string())?;
                emit!(f, Br(ctx.depth - cont_d));
            }
            Stmt::Return(opt_e) => {
                if ctx.is_main {
                    if let Some(e) = opt_e {
                        emit_expr(f, ctx, e)?;
                        emit!(f, I64Const(0), I64Ne, LocalSet(ctx.tmp_i32_a));
                        emit!(f, Call(ctx.rt.fn_flush_out), LocalGet(ctx.tmp_i32_a), Return);
                    } else {
                        emit!(f, Call(ctx.rt.fn_flush_out), I32Const(0), Return);
                    }
                } else {
                    if let Some(e) = opt_e {
                        emit_expr(f, ctx, e)?;
                    } else {
                        emit!(f, I64Const(0));
                    }
                    emit!(f, Return);
                }
            }
        }
    }
    Ok(())
}

/// Compile a `fn:` imperative program directly in memory into a `WASIp2` `.wasm` component (`0` `rustc`).
pub fn compile_zero_rustc_imperative_wasip2(source: &str) -> Result<(Vec<u8>, f64), String> {
    let t0 = Instant::now();
    let prog = parse_fn_program(source)?;
    let mut caps = CapScan::default();
    for uf in &prog.funcs {
        scan_stmts_caps(&uf.body, &mut caps)?;
    }
    scan_stmts_caps(&prog.main_body, &mut caps)?;

    let has_hw = caps.uses_hw;
    let has_compose = !caps.compose_callees.is_empty();
    let has_cas = !caps.cas_digests.is_empty();

    // Fix `min` / `max` safely before codegen by adding a second `i64` temp local!
    let mut types = TypeSection::new();
    types.ty().function([], [ValType::I32]); // 0: get-std* / run
    types.ty().function([ValType::I32], []); // 1: resource-drop / out_reserve / out_u8 / hw_info
    types.ty().function([ValType::I32, ValType::I64, ValType::I32], []); // 2: blocking-read
    types.ty().function([ValType::I32; 4], []); // 3: blocking-write / hw_xfer
    types.ty().function([ValType::I32; 4], [ValType::I32]); // 4: cabi_realloc
    types.ty().function([], []); // 5: init_io / flush_out
    types.ty().function([ValType::I32; 2], []); // 6: out_bytes
    types.ty().function([ValType::I64], []); // 7: out_int
    types.ty().function([ValType::I64, ValType::I32], []); // 8: out_hex
    types.ty().function([ValType::I32], [ValType::I64]); // 9: in_int
    types.ty().function([ValType::I32; 5], []); // 10: compose::call / cas::get
    types.ty().function([ValType::I32; 3], []); // 11: hw::pcm-write

    let fn_ty = wasm_encoder::EntityType::Function;
    let mut imports = ImportSection::new();
    imports.import("wasi:cli/stdin@0.2.0", "get-stdin", fn_ty(0));
    imports.import("wasi:cli/stdout@0.2.0", "get-stdout", fn_ty(0));
    imports.import("wasi:io/streams@0.2.0", "[method]input-stream.blocking-read", fn_ty(2));
    imports.import(
        "wasi:io/streams@0.2.0",
        "[method]output-stream.blocking-write-and-flush",
        fn_ty(3),
    );
    imports.import("wasi:io/streams@0.2.0", "[resource-drop]input-stream", fn_ty(1));
    imports.import("wasi:io/streams@0.2.0", "[resource-drop]output-stream", fn_ty(1));
    imports.import("wasi:io/error@0.2.0", "[resource-drop]error", fn_ty(1));
    let mut next_fn: u32 = 7;

    let (imp_hw_info, imp_hw_xfer) = if has_hw {
        let i_info = next_fn;
        let i_xfer = next_fn + 1;
        next_fn += 3;
        imports.import("askel:hw/bus@0.1.0", "info", fn_ty(1));
        imports.import("askel:hw/bus@0.1.0", "xfer", fn_ty(3));
        imports.import("askel:hw/bus@0.1.0", "pcm-write", fn_ty(11));
        (Some(i_info), Some(i_xfer))
    } else {
        (None, None)
    };
    let imp_compose_call = has_compose.then(|| {
        let id = next_fn;
        next_fn += 1;
        imports.import("askel:tools/compose@0.1.0", "call", fn_ty(10));
        id
    });
    let imp_cas_get = has_cas.then(|| {
        let id = next_fn;
        next_fn += 1;
        imports.import("askel:blobs/cas@0.1.0", "get", fn_ty(10));
        id
    });

    let [fn_realloc, fn_init_io, fn_flush_out, fn_out_reserve, fn_out_bytes, fn_out_u8, fn_out_int, fn_out_hex, fn_in_int] =
        std::array::from_fn(|k| next_fn + k as u32);
    next_fn += 9;

    let mut user_fns = HashMap::new();
    let mut user_type_ids = Vec::with_capacity(prog.funcs.len());
    for (k, uf) in prog.funcs.iter().enumerate() {
        if user_fns.contains_key(&uf.name) {
            return Err(format!("FnDuplicateError: duplicate function `{}`", uf.name));
        }
        let ty_id = 12 + k as u32;
        types
            .ty()
            .function(vec![ValType::I64; uf.params.len()], [ValType::I64]);
        user_type_ids.push(ty_id);
        user_fns.insert(uf.name.clone(), (next_fn, uf.params.len()));
        next_fn += 1;
    }
    let fn_run = next_fn;

    let rt = RuntimeIds {
        imp_hw_info,
        imp_hw_xfer,
        imp_compose_call,
        imp_cas_get,
        fn_flush_out,
        fn_out_bytes,
        fn_out_u8,
        fn_out_int,
        fn_out_hex,
        fn_in_int,
        user_fns,
    };

    let mut pool = StaticPool::new();

    // Build user functions
    let mut compiled_user_fns = Vec::with_capacity(prog.funcs.len());
    for uf in &prog.funcs {
        let mut locals = HashMap::new();
        let mut idx = 0u32;
        for p in &uf.params {
            locals.insert(p.clone(), idx);
            idx += 1;
        }
        let param_cnt = idx;
        collect_local_names(&uf.body, &mut locals, &mut idx);
        let user_i64_locals = idx - param_cnt;
        let tmp_i64_a = idx;
        let tmp_i64_b = idx + 1;
        let tmp_i32_a = idx + 2;
        let tmp_i32_b = idx + 3;
        let tmp_i32_c = idx + 4;

        let mut wf = Function::new([
            (user_i64_locals + 2, ValType::I64),
            (3, ValType::I32),
        ]);
        let mut ctx = FnCodegenCtx {
            rt: &rt,
            pool: &mut pool,
            locals,
            tmp_i32_a,
            tmp_i32_b,
            tmp_i32_c,
            tmp_i64_a,
            tmp_i64_b,
            is_main: false,
            depth: 0,
            loops: Vec::new(),
        };
        emit_stmts(&mut wf, &mut ctx, &uf.body)?;
        emit!(wf, I64Const(0), End);
        compiled_user_fns.push(wf);
    }

    // Build `wasi:cli/run@0.2.0#run`
    let mut main_locals = HashMap::new();
    let mut m_idx = 0u32;
    collect_local_names(&prog.main_body, &mut main_locals, &mut m_idx);
    let tmp_i64_a = m_idx;
    let tmp_i64_b = m_idx + 1;
    let tmp_i32_a = m_idx + 2;
    let tmp_i32_b = m_idx + 3;
    let tmp_i32_c = m_idx + 4;
    let mut run_fn = Function::new([(m_idx + 2, ValType::I64), (3, ValType::I32)]);
    emit!(run_fn, Call(fn_init_io));
    {
        let mut ctx = FnCodegenCtx {
            rt: &rt,
            pool: &mut pool,
            locals: main_locals,
            tmp_i32_a,
            tmp_i32_b,
            tmp_i32_c,
            tmp_i64_a,
            tmp_i64_b,
            is_main: true,
            depth: 0,
            loops: Vec::new(),
        };
        emit_stmts(&mut run_fn, &mut ctx, &prog.main_body)?;
    }
    emit!(run_fn, Call(fn_flush_out), I32Const(0), End);

    let mut funcs = FunctionSection::new();
    for tid in [4u32, 5, 5, 1, 6, 1, 7, 8, 9] {
        funcs.function(tid);
    }
    for tid in user_type_ids {
        funcs.function(tid);
    }
    funcs.function(0); // run

    let mut mems = MemorySection::new();
    mems.memory(MemoryType {
        minimum: 72, // 4.5 MiB initial (4 MiB MEM_BUF + static/heap headroom)
        maximum: None,
        memory64: false,
        shared: false,
        page_size_log2: None,
    });

    let mut globals = GlobalSection::new();
    for init_v in [HEAP_START, 0, 0, 0, 0, 0, 0, 0] {
        globals.global(
            GlobalType {
                val_type: ValType::I32,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i32_const(init_v),
        );
    }

    let mut exports = ExportSection::new();
    exports.export("memory", ExportKind::Memory, 0);
    exports.export("cabi_realloc", ExportKind::Func, fn_realloc);
    exports.export("wasi:cli/run@0.2.0#run", ExportKind::Func, fn_run);

    let mut code = CodeSection::new();
    code.function(&build_cabi_realloc_fn());
    code.function(&build_init_io_fn(0, 2, 4, 6, fn_realloc));
    code.function(&build_flush_out_fn(1, 3, 5, 6));
    code.function(&build_out_reserve_fn(fn_realloc));
    code.function(&build_out_bytes_fn(fn_out_reserve));
    code.function(&build_out_u8_fn(fn_out_reserve));
    code.function(&build_out_int_fn(fn_out_u8));
    code.function(&build_out_hex_fn(fn_out_u8));
    code.function(&build_in_int_fn());
    for uf in &compiled_user_fns {
        code.function(uf);
    }
    code.function(&run_fn);

    let mut data = DataSection::new();
    if !pool.buf.is_empty() {
        data.active(0, &ConstExpr::i32_const(STATIC_BASE as i32), pool.buf);
    }

    let mut module = Module::new();
    module
        .section(&types)
        .section(&imports)
        .section(&funcs)
        .section(&mems)
        .section(&globals)
        .section(&exports)
        .section(&code)
        .section(&data);
    let mut core_bytes = module.finish();

    let mut wit_src = String::from(
        "package askel:imp@0.1.0;\n\nworld imp-cmd {\n  import wasi:cli/stdin@0.2.0;\n  import wasi:cli/stdout@0.2.0;\n  import wasi:io/error@0.2.0;\n  import wasi:io/streams@0.2.0;\n",
    );
    if has_hw {
        wit_src.push_str("  import askel:hw/bus@0.1.0;\n");
    }
    if has_compose {
        wit_src.push_str("  import askel:tools/compose@0.1.0;\n");
    }
    if has_cas {
        wit_src.push_str("  import askel:blobs/cas@0.1.0;\n");
    }
    wit_src.push_str("  export wasi:cli/run@0.2.0;\n}\n");
    wit_src.push_str(WIT_PACKAGES_TAIL);

    let mut resolve = Resolve::default();
    let pkg_id = resolve
        .push_str("askel-imp.wit", &wit_src)
        .map_err(|e| format!("WIT parse: {e:#}"))?;
    let world_id = resolve
        .select_world(&[pkg_id], Some("imp-cmd"))
        .map_err(|e| format!("WIT select_world: {e:#}"))?;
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
    use std::sync::Arc;

    use crate::hw_bus::MockPacketBus;
    use crate::wasm_laws::{run_quickcheck_registered, QuickCheckLaw};
    use crate::wasm_tool_store::WasmToolStore;

    #[test]
    fn turing_complete_zero_rustc_rle_crc16_hw_compose_cas_and_fuel() {
        let dir = std::env::temp_dir().join(format!(
            "askel-v65-imp-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = WasmToolStore::open(dir.clone()).expect("open tool store");

        // 1. Stateful RLE encoder + decoder (`0` rustc) + 64-case QuickCheck `bytes_roundtrip`
        let rle_enc = r#"fn: in=bytes out=bytes
let n = in_len();
let i = 0;
while i < n {
    let b = in_u8(i);
    let run = 1;
    while (i + run < n) && (in_u8(i + run) == b) && (run < 255) {
        run += 1;
    }
    out_u8(run);
    out_u8(b);
    i += run;
}
"#;
        let rle_dec = r#"fn: in=bytes out=bytes
let n = in_len();
let i = 0;
while i + 1 < n {
    let cnt = in_u8(i);
    let val = in_u8(i + 1);
    let k = 0;
    while k < cnt {
        out_u8(val);
        k += 1;
    }
    i += 2;
}
"#;
        let dec_out = store
            .forge_tool("rle_dec", "Zero-rustc RLE decoder", rle_dec, "\x03A\x02B", "AAABB")
            .expect("forge rle_dec");
        assert!(
            dec_out.containment.contains("0 rustc"),
            "containment={}",
            dec_out.containment
        );
        let enc_out = store
            .forge_tool_with_cases_and_law(
                "rle_enc",
                "Zero-rustc RLE encoder",
                rle_enc,
                "AAABB",
                "\x03A\x02B",
                &[],
                Some("bytes_roundtrip:rle_dec"),
            )
            .expect("forge rle_enc with QuickCheck bytes_roundtrip");
        assert!(enc_out.compile_ms < 50.0, "compile_ms={}", enc_out.compile_ms);
        assert!(enc_out.inspection.hw_imports.is_empty());
        assert!(enc_out.inspection.network_imports.is_empty());
        assert!(enc_out.inspection.filesystem_imports.is_empty());

        let qc = run_quickcheck_registered(
            &store,
            "rle_enc",
            &QuickCheckLaw::parse("bytes_roundtrip:rle_dec").unwrap(),
            64,
        )
        .unwrap();
        assert_eq!(qc.cases_checked, 64);

        // 2. Recursive `gcd` + bitwise `crc16_modbus` (`fn` helper + recursion + `in_int` + `out_hex`)
        let math_src = r#"fn: in=utf8 out=utf8
fn gcd(a, b) {
    if b == 0 {
        return abs(a);
    }
    return gcd(b, a % b);
}
fn crc16_modbus() {
    let crc = 0xFFFF;
    let i = 0;
    let n = in_len();
    while i < n {
        crc ^= in_u8(i);
        let bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >>> 1) ^ 0xA001;
            } else {
                crc = crc >>> 1;
            }
            bit += 1;
        }
        i += 1;
    }
    return crc;
}
let g = gcd(in_int(0), in_int(1));
out_str("gcd=");
out_int(g);
out_str(" min=");
out_int(min(in_int(0), in_int(1)));
out_str(" crc=");
out_hex(crc16_modbus(), 4);
"#;
        // Standard Modbus test vector: "123456789" -> CRC16/MODBUS = 0x4b37
        let _ = store
            .forge_tool("crc_gcd", "Recursive GCD + CRC16", math_src, "123456789", "crc=4b37")
            .expect("forge crc_gcd");
        let r_math = store.invoke_tool("crc_gcd", b"48, 18").unwrap();
        assert!(r_math.ok && r_math.stdout.starts_with("gcd=6 min=18 crc="), "{}", r_math.stdout);

        // 3. Zero-`rustc` I2C BME280 hardware driver (`askel:hw/bus@0.1.0` `hw_xfer`)
        let i2c_drv = r#"fn: in=unit out=json
set_u8(0, 0xD0);
let n = hw_xfer(0, 1, 1);
if n != 1 {
    out_str("{\"ok\":false}");
    return 0;
}
let chip = rx_u8(0);
out_str("{\"chip\":\"0x");
out_hex(chip, 2);
out_str("\"}");
"#;
        let forged_hw = store
            .forge_tool("bme280_id", "Zero-rustc I2C chip-ID probe", i2c_drv, "", "{\"ok\":false}")
            .expect("forge bme280_id");
        assert!(
            !forged_hw.inspection.hw_imports.is_empty(),
            "expected askel:hw/bus import"
        );
        let mock_bus = Arc::new(MockPacketBus::new(r#"{"bus":"i2c","addr":"0x76"}"#, |tx, rx| {
            assert_eq!((tx, rx), (&[0xD0][..], 1));
            Ok(vec![0x60])
        }));
        let hw_run = store
            .invoke_tool_with_hw_bus("bme280_id", b"", Some(mock_bus))
            .expect("invoke bme280_id with mock i2c bus");
        assert_eq!(hw_run.stdout, "{\"chip\":\"0x60\"}");

        // 4. Zero-`rustc` `tool_call_in` composition + `blob_read` CAS lookup
        let cas_blob = store.cas().put_bytes(&[10, 20, 30, 40]).unwrap();
        let comp_cas_src = format!(
            r#"fn: in=bytes out=utf8
let blen = blob_len("{sha}");
let got = blob_read("{sha}", 1, 2);
let b1 = rx_u8(0);
let b2 = rx_u8(1);
let hlen = tool_call_in("hex_encode", 0, in_len());
out_int(blen);
out_str(":");
out_int(b1 + b2);
out_str(":");
out_rx(0, hlen);
"#,
            sha = cas_blob.sha256
        );
        let forged_cc = store
            .forge_tool("cas_comp_fn", "Compose + CAS fn:", &comp_cas_src, "Hi", "4:50:4869")
            .expect("forge cas_comp_fn");
        assert!(!forged_cc.inspection.compose_imports.is_empty());
        assert!(!forged_cc.inspection.blob_imports.is_empty());

        // 5. Infinite `while 1 {}` loop must fail closed with `OutOfFuel`
        let inf_err = store
            .forge_tool("inf_fn", "Infinite loop test", "fn: while 1 { let x = 1; }", "", "")
            .unwrap_err();
        assert!(
            inf_err.contains("OutOfFuel"),
            "expected OutOfFuel on infinite fn: loop, got: {inf_err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
