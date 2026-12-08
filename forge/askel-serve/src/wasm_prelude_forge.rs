//! Zero-`rustc` In-Process `WASIp2` Functional Kernel & Pipeline Parser (`V58`)
//! plus the built-in Starter Orchestra (`Prelude`) of verified `WASIp2` combinators.
//!
//! Compiles concise, total functional specifications (`pipe:`, `stream:`, `shader:`) directly in
//! memory into standard `W^X` `WASIp2` (`wasi:cli/command@0.2.0`) components via
//! [`crate::wasm_kernel_codegen::compile_zero_rustc_wasip2`] (`0` `rustc`, `0` subprocesses,
//! `~1 ms` compile latency, `~2-5 KiB` `.wasm` binaries).

use std::sync::OnceLock;

use crate::wasm_cas::normalize_sha256_hex;
use crate::wasm_tool_store::validate_tool_name;

pub use crate::wasm_kernel_codegen::compile_zero_rustc_wasip2;

/// Returns `true` when `source` uses the zero-`rustc` functional kernel / pipeline notation
/// (`pipe:`, `stream:`, or `shader:` on its first non-empty, non-`//` comment line).
pub fn is_zero_rustc_kernel_source(source: &str) -> bool {
    if crate::wasm_static_codegen::is_zero_rustc_markup_source(source)
        || crate::wasm_imperative_codegen::is_zero_rustc_imperative_source(source)
    {
        return true;
    }
    for line in source.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('#') {
            continue;
        }
        return t.starts_with("pipe:") || t.starts_with("stream:") || t.starts_with("shader:");
    }
    false
}

fn strip_comments_and_join(source: &str) -> String {
    let mut parts = Vec::new();
    for line in source.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('#') {
            continue;
        }
        parts.push(t);
    }
    parts.join(" ")
}

#[derive(Clone, Debug)]
pub(crate) enum Expr {
    Num(f64),
    Var(String),
    Neg(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    LParen,
    RParen,
    Comma,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    BangEq,
}

fn tokenize_expr(s: &str) -> Result<Vec<Tok>, String> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            let start = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                i += 1;
                if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                    i += 1;
                }
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let raw = &s[start..i];
            let v = raw
                .parse::<f64>()
                .map_err(|e| format!("KernelSyntaxError: invalid float '{raw}': {e}"))?;
            out.push(Tok::Num(v));
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(s[start..i].to_string()));
            continue;
        }
        match c {
            b'+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                out.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            b'%' => {
                out.push(Tok::Percent);
                i += 1;
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b'<' if i + 1 < b.len() && b[i + 1] == b'=' => {
                out.push(Tok::Le);
                i += 2;
            }
            b'<' => {
                out.push(Tok::Lt);
                i += 1;
            }
            b'>' if i + 1 < b.len() && b[i + 1] == b'=' => {
                out.push(Tok::Ge);
                i += 2;
            }
            b'>' => {
                out.push(Tok::Gt);
                i += 1;
            }
            b'=' if i + 1 < b.len() && b[i + 1] == b'=' => {
                out.push(Tok::EqEq);
                i += 2;
            }
            b'!' if i + 1 < b.len() && b[i + 1] == b'=' => {
                out.push(Tok::BangEq);
                i += 2;
            }
            other => {
                return Err(format!(
                    "KernelSyntaxError: unexpected character '{}' in expression '{s}'",
                    other as char
                ));
            }
        }
    }
    Ok(out)
}

struct ExprParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl ExprParser {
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

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Lt) => Some(BinOp::Lt),
            Some(Tok::Le) => Some(BinOp::Le),
            Some(Tok::Gt) => Some(BinOp::Gt),
            Some(Tok::Ge) => Some(BinOp::Ge),
            Some(Tok::EqEq) => Some(BinOp::Eq),
            Some(Tok::BangEq) => Some(BinOp::Ne),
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
            Some(Tok::Slash) => Some(BinOp::Div),
            Some(Tok::Percent) => Some(BinOp::Rem),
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
                Ok(Expr::Neg(Box::new(self.parse_unary()?)))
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
            Some(Tok::Num(v)) => Ok(Expr::Num(v)),
            Some(Tok::LParen) => {
                let inner = self.parse_cmp()?;
                if self.next() != Some(Tok::RParen) {
                    return Err("KernelSyntaxError: expected ')'".into());
                }
                Ok(inner)
            }
            Some(Tok::Ident(id)) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.next();
                    let mut args = Vec::new();
                    if self.peek() != Some(&Tok::RParen) {
                        loop {
                            args.push(self.parse_cmp()?);
                            match self.peek() {
                                Some(Tok::Comma) => {
                                    self.next();
                                }
                                Some(Tok::RParen) => break,
                                other => {
                                    return Err(format!(
                                        "KernelSyntaxError: expected ',' or ')' in call to '{id}', got {other:?}"
                                    ));
                                }
                            }
                        }
                    }
                    self.next();
                    Ok(Expr::Call(id, args))
                } else {
                    match id.as_str() {
                        "pi" | "PI" => Ok(Expr::Num(std::f64::consts::PI)),
                        "tau" | "TAU" => Ok(Expr::Num(std::f64::consts::TAU)),
                        "e" | "E" => Ok(Expr::Num(std::f64::consts::E)),
                        _ => Ok(Expr::Var(id)),
                    }
                }
            }
            other => Err(format!(
                "KernelSyntaxError: expected number, variable, or '(', got {other:?}"
            )),
        }
    }
}

fn parse_expr_str(s: &str) -> Result<Expr, String> {
    let toks = tokenize_expr(s.trim())?;
    if toks.is_empty() {
        return Err("KernelSyntaxError: empty expression".into());
    }
    let mut p = ExprParser { toks, pos: 0 };
    let e = p.parse_cmp()?;
    if p.pos != p.toks.len() {
        return Err(format!(
            "KernelSyntaxError: unexpected trailing token {:?} in '{s}'",
            p.toks[p.pos]
        ));
    }
    Ok(e)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorldMode {
    Pure,
    Compose,
    Cas,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamIn {
    Csv,
    Pcm,
    Tone,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamOut {
    Csv,
    Json,
    Svg,
    Pcm,
}

#[derive(Clone)]
pub(crate) enum KernelIr {
    Pipe {
        stages: Vec<String>,
    },
    HexEncode,
    HexDecode,
    Stream {
        inp: StreamIn,
        out: StreamOut,
        cas_spec: Option<(String, u32)>,
        expr: Expr,
    },
    Shader {
        width: u32,
        height: u32,
        r: Expr,
        g: Expr,
        b: Expr,
    },
}

fn validate_compose_target_spec(raw: &str) -> Result<String, String> {
    let t = raw.trim();
    if let Some((name_part, sha_part)) = t.split_once('@') {
        if !name_part.is_empty() {
            validate_tool_name(name_part)?;
        }
        let _ = normalize_sha256_hex(sha_part)?;
        Ok(t.to_string())
    } else {
        validate_tool_name(t)?;
        Ok(t.to_string())
    }
}

pub(crate) fn parse_kernel_ir(source: &str) -> Result<KernelIr, String> {
    let joined = strip_comments_and_join(source);
    if let Some(rest) = joined.strip_prefix("pipe:") {
        let mut stages = Vec::new();
        for part in rest.split("|>") {
            let clean = part.trim();
            if !clean.is_empty() {
                stages.push(validate_compose_target_spec(clean)?);
            }
        }
        if stages.is_empty() {
            return Err("KernelSyntaxError: `pipe:` requires at least 1 tool stage (e.g. `pipe: pcm_samples |> plot_svg |> svg_render`)".into());
        }
        return Ok(KernelIr::Pipe { stages });
    }

    if let Some(rest) = joined.strip_prefix("shader:") {
        let rest = rest.trim();
        let (dim_tok, body) = rest.split_once(char::is_whitespace).ok_or_else(|| {
            "KernelSyntaxError: usage `shader: <W>x<H> r=<expr>; g=<expr>; b=<expr>` (r/g/b output 0..255 bytes; u,v are 0.0..1.0)".to_string()
        })?;
        let (ws, hs) = dim_tok.split_once('x').ok_or_else(|| {
            format!("KernelSyntaxError: expected `<W>x<H>` dimension in shader, got '{dim_tok}'")
        })?;
        let width: u32 = ws
            .parse::<u32>()
            .map_err(|_| format!("KernelSyntaxError: invalid shader width '{ws}'"))?;
        let height: u32 = hs
            .parse::<u32>()
            .map_err(|_| format!("KernelSyntaxError: invalid shader height '{hs}'"))?;
        if !(1..=1024).contains(&width) || !(1..=1024).contains(&height) {
            return Err(format!(
                "KernelSyntaxError: shader dimensions {width}x{height} must be in 1..=1024"
            ));
        }
        let mut r_e = None;
        let mut g_e = None;
        let mut b_e = None;
        for clause in body.split(';') {
            let c = clause.trim();
            if c.is_empty() {
                continue;
            }
            let (k, v) = c.split_once('=').ok_or_else(|| {
                format!("KernelSyntaxError: expected `r=<expr>; g=<expr>; b=<expr>`, got '{c}'")
            })?;
            match k.trim() {
                "r" | "R" => r_e = Some(parse_expr_str(v)?),
                "g" | "G" => g_e = Some(parse_expr_str(v)?),
                "b" | "B" => b_e = Some(parse_expr_str(v)?),
                other => {
                    return Err(format!(
                        "KernelSyntaxError: unknown shader channel '{other}' (expected r, g, b)"
                    ));
                }
            }
        }
        return Ok(KernelIr::Shader {
            width,
            height,
            r: r_e.ok_or("KernelSyntaxError: shader missing `r=<expr>`")?,
            g: g_e.ok_or("KernelSyntaxError: shader missing `g=<expr>`")?,
            b: b_e.ok_or("KernelSyntaxError: shader missing `b=<expr>`")?,
        });
    }

    if let Some(rest) = joined.strip_prefix("stream:") {
        let rest = rest.trim();
        if rest == "bytes=hex_encode" || rest == "hex_encode" {
            return Ok(KernelIr::HexEncode);
        }
        if rest == "bytes=hex_decode" || rest == "hex_decode" {
            return Ok(KernelIr::HexDecode);
        }
        let (opts_str, expr_str) = match rest.split_once("=>") {
            Some((o, e)) => (o.trim(), e.trim()),
            None => ("", rest),
        };
        let mut inp = StreamIn::Csv;
        let mut out = StreamOut::Csv;
        let mut cas_spec: Option<(String, u32)> = None;
        for tok in opts_str.split_whitespace() {
            if let Some(v) = tok.strip_prefix("in=") {
                inp = match v {
                    "csv" | "f64" | "nums" => StreamIn::Csv,
                    "pcm" | "s16le" => StreamIn::Pcm,
                    "tone" | "utf8" => StreamIn::Tone,
                    other => {
                        return Err(format!(
                            "KernelSyntaxError: unsupported stream `in={other}` (expected csv, pcm, tone)"
                        ));
                    }
                };
            } else if let Some(v) = tok.strip_prefix("out=") {
                out = match v {
                    "csv" => StreamOut::Csv,
                    "json" | "stats" => StreamOut::Json,
                    "svg" | "plot" => StreamOut::Svg,
                    "pcm" | "s16le" => StreamOut::Pcm,
                    other => {
                        return Err(format!(
                            "KernelSyntaxError: unsupported stream `out={other}` (expected csv, json, svg, pcm)"
                        ));
                    }
                };
            } else if let Some(v) = tok.strip_prefix("cas=") {
                let (sha_raw, cnt_raw) = v.split_once(':').ok_or_else(|| {
                    "KernelSyntaxError: `cas=` must have format `cas=<64hex_sha256>:<f32_count>`"
                        .to_string()
                })?;
                let sha = normalize_sha256_hex(sha_raw)?;
                let cnt = cnt_raw
                    .parse::<u32>()
                    .map_err(|_| format!("KernelSyntaxError: invalid CAS count '{cnt_raw}'"))?;
                if !(1..=16_384).contains(&cnt) {
                    return Err("KernelSyntaxError: CAS f32 count must be in 1..=16384".into());
                }
                cas_spec = Some((sha, cnt));
            } else if !tok.is_empty() {
                return Err(format!(
                    "KernelSyntaxError: unknown `stream:` option '{tok}' (use `in=... out=... cas=... => <expr>`)"
                ));
            }
        }
        let expr = parse_expr_str(expr_str)?;
        return Ok(KernelIr::Stream {
            inp,
            out,
            cas_spec,
            expr,
        });
    }

    Err("KernelSyntaxError: zero-rustc kernel must begin with `pipe:`, `stream:`, or `shader:`".into())
}


/// Starter Orchestra (`Prelude`) tool specifications compiled deterministically in memory (`0` `rustc`).
pub(crate) fn prelude_seed_specs() -> &'static [(
    &'static str,
    &'static str,
    &'static str,
    Vec<u8>,
    &'static [(&'static str, &'static str)],
)] {
    static PRELUDE: OnceLock<
        Vec<(
            &'static str,
            &'static str,
            &'static str,
            Vec<u8>,
            &'static [(&'static str, &'static str)],
        )>,
    > = OnceLock::new();
    PRELUDE.get_or_init(|| {
        let defs: [(
            &'static str,
            &'static str,
            &'static str,
            &'static [(&'static str, &'static str)],
        ); 6] = [
            (
                "num_stats",
                "[csv -> json] Compute count, min, max, mean, rms, and peak over numeric series",
                "stream: in=csv out=json => x",
                &[("1, 2, 3, 4", "\"count\":4,\"min\":1.0000,\"max\":4.0000,\"mean\":2.5000")],
            ),
            (
                "pcm_samples",
                "[pcm -> csv] Decode raw s16le PCM audio bytes into normalized [-1, 1] float samples",
                "stream: in=pcm out=csv => x",
                &[("", "")],
            ),
            (
                "tone_pcm",
                "[utf8 -> pcm] Synthesize 44.1 kHz mono s16le sine PCM from <freq_hz>[,<duration_ms>[,<amp>]]",
                "stream: in=tone out=pcm => amp * sin(6.283185307179586 * freq * i / 44100.0)",
                &[("440,10,0.5", "")],
            ),
            (
                "plot_svg",
                "[csv -> svg] Render numeric series as an auto-scaled 320x160 SVG oscilloscope plot",
                "stream: in=csv out=svg => x",
                &[("0, 0.5, 1.0, 0.5, 0, -0.5, -1.0", "<svg xmlns=")],
            ),
            (
                "hex_encode",
                "[bytes -> hex] Encode raw bytes as lowercase hexadecimal ASCII",
                "stream: bytes=hex_encode",
                &[("ASK", "41534b")],
            ),
            (
                "hex_decode",
                "[hex -> bytes] Decode hexadecimal ASCII into raw bytes",
                "stream: bytes=hex_decode",
                &[("41534b", "ASK")],
            ),
        ];
        let mut out = Vec::with_capacity(defs.len());
        for (name, desc, src, cases) in defs {
            let (wasm, _ms) = compile_zero_rustc_wasip2(src)
                .unwrap_or_else(|e| panic!("prelude '{name}' compile failed: {e}"));
            out.push((name, desc, src, wasm, cases));
        }
        out
    })
}

/// Validate stage arrow types for `pipe:` kernels against `store` and synthesize or prefix an
/// explicit `[in -> out]` port signature when `description` omits one.
pub fn validate_and_describe_zero_rustc_kernel(
    store: &crate::wasm_tool_store::WasmToolStore,
    source: &str,
    description: &str,
) -> Result<String, String> {
    use crate::wasm_laws::{check_pipe_compatibility, ArrowSig};
    if let Some(res) = crate::wasm_static_codegen::describe_zero_rustc_markup(source) {
        let (kind, uses_stdin) = res?;
        let in_ty = if uses_stdin { "utf8" } else { "unit" };
        let (out_ty, fallback) = match kind {
            crate::wasm_static_codegen::MarkupKind::Html => ("html", "Zero-rustc WASIp2 HTML UI"),
            crate::wasm_static_codegen::MarkupKind::Svg => ("svg", "Zero-rustc WASIp2 SVG view"),
        };
        let trimmed = description.trim();
        return Ok(if trimmed.is_empty() {
            format!("[{in_ty} -> {out_ty}] {fallback}")
        } else if trimmed.starts_with('[') && trimmed.contains("->") {
            trimmed.to_string()
        } else {
            format!("[{in_ty} -> {out_ty}] {trimmed}")
        });
    }
    if let Some(res) = crate::wasm_imperative_codegen::inspect_zero_rustc_imperative(source) {
        let sum = res?;
        for callee in &sum.compose_callees {
            if !store.has_tool(callee) {
                return Err(format!(
                    "FnComposeUnknownTool: `fn:` calls unregistered tool '{callee}'"
                ));
            }
        }
        for sha in &sum.cas_digests {
            if !store.cas().has_blob(sha) {
                return Err(format!(
                    "FnCasMissingBlob: `fn:` references missing CAS blob '{sha}'"
                ));
            }
        }
        let trimmed = description.trim();
        let fallback = if sum.uses_hw {
            "Zero-rustc WASIp2 hardware driver"
        } else {
            "Zero-rustc WASIp2 imperative tool"
        };
        return Ok(if trimmed.is_empty() {
            format!("[{} -> {}] {fallback}", sum.in_port, sum.out_port)
        } else if trimmed.starts_with('[') && trimmed.contains("->") {
            trimmed.to_string()
        } else {
            format!("[{} -> {}] {trimmed}", sum.in_port, sum.out_port)
        });
    }
    let ir = parse_kernel_ir(source)?;
    let (in_ty, out_ty, fallback) = match &ir {
        KernelIr::Shader { width, height, .. } => (
            "unit".to_string(),
            "p6".to_string(),
            format!("Zero-rustc {width}x{height} P6 shader"),
        ),
        KernelIr::HexEncode => (
            "bytes".to_string(),
            "hex".to_string(),
            "Zero-rustc hex encoder".to_string(),
        ),
        KernelIr::HexDecode => (
            "hex".to_string(),
            "bytes".to_string(),
            "Zero-rustc hex decoder".to_string(),
        ),
        KernelIr::Stream { inp, out, cas_spec, .. } => {
            if let Some((ref sha, cnt)) = cas_spec {
                let need_bytes = (*cnt as usize) * 4;
                if let Ok(raw) = store.cas().read_all_bytes(sha) {
                    let looks_ascii_text = !raw.is_empty()
                        && raw.iter().all(|b| b.is_ascii_graphic() || b.is_ascii_whitespace())
                        && raw.iter().any(|b| matches!(*b, b'=' | b',' | b'\n'));
                    if looks_ascii_text {
                        return Err(format!(
                            "CasFormatMismatch: `stream: cas={sha}:{cnt}` expects raw 4-byte little-endian IEEE-754 f32 binary data ({need_bytes} B), but CAS blob looks like UTF-8/CSV text ({} B); pack raw f32 bytes for `stream:` or read text blobs from a Rust WASIp2 tool via `askel_blobs::read` (run `askel tool sdk`)",
                            raw.len()
                        ));
                    }
                    if raw.len() < need_bytes {
                        return Err(format!(
                            "CasLengthTooShort: CAS blob {sha} is {} B, need at least {need_bytes} B for {cnt} little-endian f32 values",
                            raw.len()
                        ));
                    }
                }
            }
            let i_s = match inp {
                StreamIn::Csv => "csv",
                StreamIn::Pcm => "pcm",
                StreamIn::Tone => "utf8",
            };
            let o_s = match out {
                StreamOut::Csv => "csv",
                StreamOut::Json => "json",
                StreamOut::Svg => "svg",
                StreamOut::Pcm => "pcm",
            };
            (
                i_s.to_string(),
                o_s.to_string(),
                "Zero-rustc WASIp2 stream kernel".to_string(),
            )
        }
        KernelIr::Pipe { stages } => {
            let mut sigs: Vec<(String, ArrowSig)> = Vec::with_capacity(stages.len());
            for stage in stages {
                let base = stage.split('@').next().unwrap_or("").trim();
                if !base.is_empty() {
                    let (entry, _, wb, _) = store.read_verified_tool_bundle(base).map_err(|e| {
                        format!("PipeStageMissing: stage '{stage}' in `pipe:` is not registered ({e})")
                    })?;
                    sigs.push((stage.clone(), ArrowSig::infer_for_entry(&entry, Some(&wb))));
                }
            }
            if sigs.len() == stages.len() {
                for w in 0..(sigs.len() - 1) {
                    check_pipe_compatibility(
                        &sigs[w].0,
                        &sigs[w].1,
                        &sigs[w + 1].0,
                        &sigs[w + 1].1,
                    )?;
                }
            }
            let i_s = sigs
                .first()
                .map(|(_, s)| s.input.clone())
                .unwrap_or_else(|| "bytes".into());
            let o_s = sigs
                .last()
                .map(|(_, s)| s.output.clone())
                .unwrap_or_else(|| "bytes".into());
            (
                i_s,
                o_s,
                format!("Zero-rustc WASIp2 pipe ({})", stages.join(" |> ")),
            )
        }
    };
    let trimmed = description.trim();
    if trimmed.is_empty() {
        Ok(format!("[{in_ty} -> {out_ty}] {fallback}"))
    } else if trimmed.starts_with('[') && trimmed.contains("->") {
        Ok(trimmed.to_string())
    } else {
        Ok(format!("[{in_ty} -> {out_ty}] {trimmed}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wasm_tool_store::WasmToolStore;
    use crate::wasm_ui_server::parse_ppm_p6;
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn zero_rustc_kernels_and_starter_orchestra_execute_and_compose() {
        let dir = PathBuf::from(format!("/tmp/askel-v58-prelude-ut-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = WasmToolStore::open(dir.clone()).unwrap();

        // 0. Individual Starter Orchestra tools
        let ns_res = store.invoke_tool("num_stats", b"1, 2, 3, 4").unwrap();
        assert!(ns_res.ok, "num_stats trap={:?} stderr={}", ns_res.trap, ns_res.stderr);
        let tp_res = store.invoke_tool("tone_pcm", b"880,20,0.8").unwrap();
        assert!(tp_res.ok, "tone_pcm trap={:?} stderr={}", tp_res.trap, tp_res.stderr);
        let ps_res = store.invoke_tool("pcm_samples", &tp_res.stdout_bytes).unwrap();
        assert!(ps_res.ok, "pcm_samples trap={:?} stderr={}", ps_res.trap, ps_res.stderr);
        let ns2_res = store.invoke_tool("num_stats", &ps_res.stdout_bytes).unwrap();
        assert!(ns2_res.ok, "num_stats(882) trap={:?} stderr={}", ns2_res.trap, ns2_res.stderr);
        let pl_res = store.invoke_tool("plot_svg", b"0, 1, 0, -1").unwrap();
        assert!(pl_res.ok && pl_res.stdout.starts_with("<svg"), "plot_svg trap={:?}", pl_res.trap);

        // 1. Shader kernel (`0` rustc) -> valid 80x40 P6 in < 5 ms!
        let (shader_wasm, shader_ms) = compile_zero_rustc_wasip2(
            "shader: 80x40 r=128 + 127*sin(6.283185*u + t); g=40 + 200*v; b=180*(1.0 - u)",
        )
        .unwrap();
        assert!(shader_wasm.len() < 8192, "size={}", shader_wasm.len());
        assert!(shader_ms < 100.0, "compile_ms={shader_ms}");
        store
            .import_wasm_bytes_with_source(
                "grad_shader",
                "[json -> p6] Zero-rustc procedural shader",
                &shader_wasm,
                Some("shader: 80x40 r=128 + 127*sin(6.283185*u + t); g=40 + 200*v; b=180*(1.0 - u)"),
                &[],
            )
            .unwrap();
        let sh_res = store.invoke_tool("grad_shader", br#"{"state":{"t":0.75}}"#).unwrap();
        assert!(sh_res.ok, "stderr={}", sh_res.stderr);
        let ppm = parse_ppm_p6(&sh_res.stdout_bytes).expect("valid P6");
        assert_eq!((ppm.width, ppm.height), (80, 40));

        // 2. CAS-backed FIR `stream:` kernel (`0` rustc)
        let taps: Vec<u8> = [0.25f32, 0.5f32, 0.25f32]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let cas_info = store.cas().put_bytes(&taps).unwrap();
        let fir_spec = format!("stream: in=csv out=csv cas={}:3 => fir()", cas_info.sha256);
        let (fir_wasm, _) = compile_zero_rustc_wasip2(&fir_spec).unwrap();
        store
            .import_wasm_bytes_with_source(
                "cas_fir3",
                "[csv -> csv] Zero-rustc CAS 3-tap FIR",
                &fir_wasm,
                Some(&fir_spec),
                &[],
            )
            .unwrap();
        let fir_out = store.invoke_tool("cas_fir3", b"0, 0, 4, 0, 0").unwrap();
        assert!(fir_out.ok, "{}", fir_out.stderr);
        assert_eq!(fir_out.stdout, "0.0000,0.0000,1.0000,2.0000,1.0000");

        // 3. `pipe:` composition (`tone_pcm |> pcm_samples |> cas_fir3 |> num_stats`)
        let (pipe_wasm, _) = compile_zero_rustc_wasip2(
            "pipe: tone_pcm |> pcm_samples |> cas_fir3 |> num_stats",
        )
        .unwrap();
        store
            .import_wasm_bytes_with_source(
                "tone_chain",
                "[utf8 -> json] Fused 4-stage audio analysis pipe",
                &pipe_wasm,
                Some("pipe: tone_pcm |> pcm_samples |> cas_fir3 |> num_stats"),
                &[],
            )
            .unwrap();
        let chain_res = store.invoke_tool("tone_chain", b"880,20,0.8").unwrap();
        assert!(chain_res.ok, "{}", chain_res.stderr);
        assert!(
            chain_res.stdout.contains("\"count\":882") && chain_res.stdout.contains("\"peak\":"),
            "stdout={}",
            chain_res.stdout
        );

        // 4. Starter Orchestra `hex_encode` + `hex_decode` QuickCheck `bytes_roundtrip`
        let qc = crate::wasm_laws::run_quickcheck_registered(
            &store,
            "hex_encode",
            &crate::wasm_laws::QuickCheckLaw::parse("bytes_roundtrip:hex_decode").unwrap(),
            64,
        )
        .unwrap();
        assert_eq!(qc.cases_checked, 64);

        let _ = fs::remove_dir_all(&dir);
    }
}
