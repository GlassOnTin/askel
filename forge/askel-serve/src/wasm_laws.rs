//! Minimalist Haskell Boundary Laws for `WASIp2` Tools (`V57`):
//! 1. [`PureComposeMemo`]: Referentially transparent `(epoch, wasm_sha256, input_sha256) -> bytes`
//!    memoization (`Shake`-style early cutoff) with nominal fuel charging to preserve termination.
//! 2. [`QuickCheckLaw`] & [`run_quickcheck_law`]: Zero-dependency property checking (`no_trap`,
//!    `utf8`, `json`, `p6`, `idempotent`, `roundtrip:<inv>`, `bytes_roundtrip:<inv>`) with
//!    automatic binary-chop counterexample shrinking in `< 5 ms`.
//! 3. [`ArrowSig`] & [`hoogle_search_tools`]: Compact `in -> out` port signatures, static `/pipe`
//!    compatibility checking, and Hoogle-by-signature lookup.

use std::collections::VecDeque;
use std::fmt;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use askel_runtime::sandbox::{WasmResourceLimits, Wasip2Sandbox};
use askel_runtime::sha256::sha256_bytes;
use serde_json::Value;

use crate::cli_ux::discover_artifact;
use crate::wasm_tool_store::{WasmToolEntry, WasmToolStore, WasmToolTestCase};
use crate::wasm_ui_server::parse_ppm_p6;

/// Nominal fuel deducted on a memoized `crucible:tools/compose` cache hit so recursive/looping
/// callers remain strictly bounded by `OutOfFuel`.
pub const MEMO_HIT_FUEL_COST: u64 = 1_000;
const MAX_MEMO_ENTRIES: usize = 64;
const MAX_MEMO_VALUE_BYTES: usize = 256 * 1024;
const MAX_MEMO_TOTAL_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, PartialEq, Eq)]
struct MemoKey {
    epoch: u64,
    wasm_sha256: String,
    input_sha256: [u8; 32],
}

struct MemoEntry {
    key: MemoKey,
    output: Vec<u8>,
}

struct MemoState {
    entries: VecDeque<MemoEntry>,
    total_bytes: usize,
}

/// Bounded LRU memo table for pure (`0` `crucible:hw/bus`) `WASIp2` composition calls.
pub struct PureComposeMemo {
    state: Mutex<MemoState>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl Default for PureComposeMemo {
    fn default() -> Self {
        Self::new()
    }
}

impl PureComposeMemo {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(MemoState {
                entries: VecDeque::with_capacity(MAX_MEMO_ENTRIES),
                total_bytes: 0,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    pub fn lookup(&self, epoch: u64, wasm_sha256: &str, input: &[u8]) -> Option<Vec<u8>> {
        let input_sha256 = sha256_bytes(input);
        let mut guard = self.state.lock().ok()?;
        if let Some(pos) = guard.entries.iter().position(|e| {
            e.key.epoch == epoch
                && e.key.input_sha256 == input_sha256
                && e.key.wasm_sha256 == wasm_sha256
        }) {
            let entry = guard.entries.remove(pos)?;
            let out = entry.output.clone();
            guard.entries.push_back(entry);
            self.hits.fetch_add(1, Ordering::Relaxed);
            Some(out)
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    pub fn insert(&self, epoch: u64, wasm_sha256: &str, input: &[u8], output: &[u8]) {
        if output.len() > MAX_MEMO_VALUE_BYTES {
            return;
        }
        let input_sha256 = sha256_bytes(input);
        let Ok(mut guard) = self.state.lock() else {
            return;
        };
        guard.entries.retain(|e| e.key.epoch == epoch);
        guard.total_bytes = guard.entries.iter().map(|e| e.output.len()).sum();
        if guard.entries.iter().any(|e| {
            e.key.input_sha256 == input_sha256 && e.key.wasm_sha256 == wasm_sha256
        }) {
            return;
        }
        while guard.entries.len() >= MAX_MEMO_ENTRIES
            || (guard.total_bytes + output.len() > MAX_MEMO_TOTAL_BYTES
                && !guard.entries.is_empty())
        {
            if let Some(evicted) = guard.entries.pop_front() {
                guard.total_bytes = guard.total_bytes.saturating_sub(evicted.output.len());
            }
        }
        guard.total_bytes += output.len();
        guard.entries.push_back(MemoEntry {
            key: MemoKey {
                epoch,
                wasm_sha256: wasm_sha256.to_string(),
                input_sha256,
            },
            output: output.to_vec(),
        });
    }

    /// Returns `(hits, misses, live_entries, live_bytes)`.
    pub fn stats(&self) -> (u64, u64, usize, usize) {
        let (len, bytes) = self
            .state
            .lock()
            .map(|g| (g.entries.len(), g.total_bytes))
            .unwrap_or((0, 0));
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            len,
            bytes,
        )
    }
}

// ---------------------------------------------------------------------------
// QuickCheck Property & Counterexample Shrinking (`Test.QuickCheck`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuickCheckLaw {
    /// `forall x: Vec<u8>. tool(x).ok` (totality on arbitrary bytes, including invalid UTF-8).
    NoTrap,
    /// `forall x: Vec<u8>. tool(x).ok && valid_utf8(stdout)`.
    Utf8,
    /// `forall x: str. tool(x).ok && valid_json(stdout)`.
    Json,
    /// `forall x: str. tool(x).ok && valid_ppm_p6(stdout)`.
    P6,
    /// `forall x: str. tool(tool(x)) == tool(x)`.
    Idempotent,
    /// `forall x: utf8_str. inverse(tool(x)) == x`.
    Roundtrip(String),
    /// `forall x: Vec<u8>. inverse(tool(x)) == x`.
    BytesRoundtrip(String),
}

impl QuickCheckLaw {
    pub fn parse(spec: &str) -> Result<Self, String> {
        let s = spec.trim();
        let low = s.to_ascii_lowercase();
        match low.as_str() {
            "no_trap" | "notrap" | "total" => Ok(Self::NoTrap),
            "utf8" | "utf-8" => Ok(Self::Utf8),
            "json" => Ok(Self::Json),
            "p6" | "ppm" => Ok(Self::P6),
            "idempotent" | "idem" => Ok(Self::Idempotent),
            _ => {
                if let Some(inv) = s
                    .strip_prefix("roundtrip:")
                    .or_else(|| s.strip_prefix("ascii_roundtrip:"))
                    .or_else(|| s.strip_prefix("utf8_roundtrip:"))
                {
                    let clean = inv.trim();
                    crate::wasm_tool_store::validate_tool_name(clean)?;
                    return Ok(Self::Roundtrip(clean.to_string()));
                }
                if let Some(inv) = s.strip_prefix("bytes_roundtrip:") {
                    let clean = inv.trim();
                    crate::wasm_tool_store::validate_tool_name(clean)?;
                    return Ok(Self::BytesRoundtrip(clean.to_string()));
                }
                Err(format!(
                    "InvalidQuickCheckLaw: unknown law '{s}' (expected: no_trap, utf8, json, p6, idempotent, roundtrip:<inverse_tool>, bytes_roundtrip:<inverse_tool>)"
                ))
            }
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::NoTrap => "no_trap".into(),
            Self::Utf8 => "utf8".into(),
            Self::Json => "json".into(),
            Self::P6 => "p6".into(),
            Self::Idempotent => "idempotent".into(),
            Self::Roundtrip(inv) => format!("roundtrip:{inv}"),
            Self::BytesRoundtrip(inv) => format!("bytes_roundtrip:{inv}"),
        }
    }

    fn uses_arbitrary_bytes(&self) -> bool {
        matches!(self, Self::NoTrap | Self::Utf8 | Self::BytesRoundtrip(_))
    }
}

#[derive(Debug, Clone)]
pub struct QuickCheckReceipt {
    pub law: String,
    pub cases_checked: usize,
    pub max_fuel: u64,
    pub total_exec_us: f64,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

fn generate_corpus(arbitrary_bytes: bool, count: usize) -> Vec<Vec<u8>> {
    let n = count.clamp(8, 256);
    let mut out: Vec<Vec<u8>> = Vec::with_capacity(n);
    // Structured boundary seeds first
    let fixed_text: &[&[u8]] = &[
        b"",
        b"a",
        b"0",
        b"3",
        b"aaaaabbbcc",
        b"a3b12c",
        b" \t\n",
        b"-0.0,1.5,NaN",
        b"{}",
        b"{\"x\":[1,2",
        b"hello\nworld\n",
        "λ-µs-Ø6.0".as_bytes(),
    ];
    for &seed in fixed_text.iter().take(n) {
        out.push(seed.to_vec());
    }
    if arbitrary_bytes && out.len() < n {
        for raw in [
            &b"\x00\xff\x80\xfe"[..],
            &b"\xc3\x28"[..],
            &b"P6\n2 2\n255\n\x00"[..],
        ] {
            if out.len() < n {
                out.push(raw.to_vec());
            }
        }
    }
    let alphabet = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-:,.{}\n";
    let mut rng = SplitMix64(0xC0DEC0DE_5757_2026);
    while out.len() < n {
        let len = 1 + rng.gen_range(64);
        let mut buf = Vec::with_capacity(len);
        if arbitrary_bytes && (out.len() % 2 == 1) {
            for _ in 0..len {
                buf.push((rng.next_u64() & 0xFF) as u8);
            }
        } else {
            // Mix random runs and single chars to stress RLE/parsers/tokenizers
            while buf.len() < len {
                let ch = alphabet[rng.gen_range(alphabet.len())];
                let run = if rng.gen_range(4) == 0 {
                    (1 + rng.gen_range(6)).min(len - buf.len())
                } else {
                    1
                };
                for _ in 0..run {
                    buf.push(ch);
                }
            }
        }
        out.push(buf);
    }
    out
}

fn bytes_hex_preview(bytes: &[u8]) -> String {
    let mut hex = String::from("0x");
    for b in bytes.iter().take(32) {
        hex.push_str(&format!("{b:02x}"));
    }
    if bytes.len() > 32 {
        hex.push_str("...");
    }
    hex
}

fn format_counterexample(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(_) if bytes.is_empty() => "\"\"".to_string(),
        Ok(s) => format!("{s:?} ({})", bytes_hex_preview(bytes)),
        Err(_) => bytes_hex_preview(bytes),
    }
}

/// Shrink a failing input `bad` via binary-chop + chunk deletion + byte simplification (`<= 64` probes).
fn shrink_counterexample<F>(bad: &[u8], mut check_fails: F) -> (Vec<u8>, String)
where
    F: FnMut(&[u8]) -> Option<String>,
{
    let mut cur = bad.to_vec();
    let mut cur_reason = check_fails(&cur).unwrap_or_else(|| "property violated".into());
    let mut probes = 0usize;
    const MAX_PROBES: usize = 64;

    if !cur.is_empty() {
        probes += 1;
        if let Some(r) = check_fails(b"") {
            return (Vec::new(), r);
        }
    }

    // Phase 1: binary-chop & chunk deletions
    let mut chunk = cur.len() / 2;
    while chunk >= 1 && probes < MAX_PROBES {
        let mut i = 0usize;
        let mut shrunk = false;
        while i + chunk <= cur.len() && probes < MAX_PROBES {
            let mut cand = Vec::with_capacity(cur.len() - chunk);
            cand.extend_from_slice(&cur[..i]);
            cand.extend_from_slice(&cur[i + chunk..]);
            probes += 1;
            if let Some(r) = check_fails(&cand) {
                cur = cand;
                cur_reason = r;
                shrunk = true;
                break;
            }
            i += chunk;
        }
        if shrunk {
            chunk = (cur.len() / 2).max(1);
            if cur.len() <= 1 {
                break;
            }
        } else {
            if chunk == 1 {
                break;
            }
            chunk /= 2;
        }
    }

    // Phase 2: simplify remaining bytes toward `'a'` or `'0'`
    for idx in 0..cur.len() {
        if probes >= MAX_PROBES {
            break;
        }
        for target in [b'0', b'a'] {
            if cur[idx] > target && probes < MAX_PROBES {
                let saved = cur[idx];
                cur[idx] = target;
                probes += 1;
                if let Some(r) = check_fails(&cur) {
                    cur_reason = r;
                    break;
                } else {
                    cur[idx] = saved;
                }
            }
        }
    }

    (cur, cur_reason)
}

/// Run a `QuickCheckLaw` against an already-loaded component `sandbox_key` inside `sandbox`.
pub fn run_quickcheck_on_loaded(
    sandbox: &Wasip2Sandbox,
    sandbox_key: &str,
    store: &WasmToolStore,
    law: &QuickCheckLaw,
    num_cases: usize,
) -> Result<QuickCheckReceipt, String> {
    let corpus = generate_corpus(law.uses_arbitrary_bytes(), num_cases);
    let limits = WasmResourceLimits {
        max_fuel: 25_000_000,
        max_memory_mib: 64,
        max_wall_ms: 500,
    };
    let mut max_fuel = 0u64;
    let mut total_exec_us = 0.0f64;

    let summarize_trap = |trap: Option<String>, stderr: &str| -> String {
        let raw = trap.unwrap_or_else(|| "unknown".into());
        let concise = raw
            .lines()
            .filter(|l| !l.trim_start().starts_with(|c: char| c.is_ascii_digit()))
            .collect::<Vec<_>>()
            .join(" ");
        let err_t = stderr.trim();
        if err_t.is_empty() {
            format!("trapped ({concise})")
        } else {
            let clip: String = err_t.chars().take(200).collect();
            format!("trapped ({concise}; guest_stderr={clip:?})")
        }
    };

    let eval_once = |inp: &[u8]| -> Result<(bool, Vec<u8>, Option<String>, String, u64, f64), String> {
        let r = sandbox.run_tool_with_all_caps(
            sandbox_key,
            &[],
            inp,
            limits,
            None,
            Some(store.composer_handle()),
            Some(store.blob_reader_handle()),
            0,
        )?;
        Ok((
            r.ok,
            r.stdout_bytes,
            r.trap,
            r.stderr,
            r.fuel_used,
            r.instantiate_us + r.run_us,
        ))
    };

    let check_eval = |ok: bool, out: Vec<u8>, trap: Option<String>, stderr: String, inp: &[u8]| -> Result<Option<String>, String> {
        if !ok {
            return Ok(Some(summarize_trap(trap, &stderr)));
        }
        match law {
            QuickCheckLaw::NoTrap => Ok(None),
            QuickCheckLaw::Utf8 => match std::str::from_utf8(&out) {
                Ok(_) => Ok(None),
                Err(e) => Ok(Some(format!("stdout not valid UTF-8: {e}"))),
            },
            QuickCheckLaw::Json => match serde_json::from_slice::<Value>(&out) {
                Ok(_) => Ok(None),
                Err(e) => Ok(Some(format!("stdout not valid JSON: {e}"))),
            },
            QuickCheckLaw::P6 => {
                if parse_ppm_p6(&out).is_some() {
                    Ok(None)
                } else {
                    Ok(Some("stdout is not a valid Netpbm P6 frame".into()))
                }
            }
            QuickCheckLaw::Idempotent => {
                let (ok2, out2, trap2, err2, _, _) = eval_once(&out)?;
                if !ok2 {
                    Ok(Some(format!("second pass {}", summarize_trap(trap2, &err2))))
                } else if out != out2 {
                    Ok(Some(format!(
                        "f(f(x)) != f(x): {} != {}",
                        format_counterexample(&out2),
                        format_counterexample(&out)
                    )))
                } else {
                    Ok(None)
                }
            }
            QuickCheckLaw::Roundtrip(inv) | QuickCheckLaw::BytesRoundtrip(inv) => {
                let dec = store.invoke_tool(inv, &out)?;
                if !dec.ok {
                    Ok(Some(format!(
                        "inverse '{inv}' {} on encoded {}",
                        summarize_trap(dec.trap, &dec.stderr),
                        format_counterexample(&out)
                    )))
                } else if dec.stdout_bytes != inp {
                    Ok(Some(format!(
                        "{inv}(encode(x)) != x: decoded {} != expected {} (encoded={})",
                        format_counterexample(&dec.stdout_bytes),
                        format_counterexample(inp),
                        format_counterexample(&out)
                    )))
                } else {
                    Ok(None)
                }
            }
        }
    };

    for (seed_idx, sample) in corpus.iter().enumerate() {
        let (ok, out, trap, stderr, fuel, us) = eval_once(sample)?;
        max_fuel = max_fuel.max(fuel);
        total_exec_us += us;
        if let Some(_initial_err) = check_eval(ok, out, trap, stderr, sample)? {
            let orig_len = sample.len();
            let preserve_utf8 = !law.uses_arbitrary_bytes();
            let (shrunk, shrunk_reason) = shrink_counterexample(sample, |cand| {
                if preserve_utf8 && std::str::from_utf8(cand).is_err() {
                    return None;
                }
                let (cok, cout, ctrap, cerr, _, _) = eval_once(cand).ok()?;
                check_eval(cok, cout, ctrap, cerr, cand).ok().flatten()
            });
            return Err(format!(
                "QuickCheckFailed: law={} failed at seed #{seed_idx} (shrunk {orig_len} B -> {} B, counterexample={}): {shrunk_reason}",
                law.label(),
                shrunk.len(),
                format_counterexample(&shrunk)
            ));
        }
    }

    Ok(QuickCheckReceipt {
        law: law.label(),
        cases_checked: corpus.len(),
        max_fuel,
        total_exec_us,
    })
}

/// Run a `QuickCheckLaw` against a registered tool in `store` (`crucible verify <tool> --quickcheck <law>`).
pub fn run_quickcheck_registered(
    store: &WasmToolStore,
    tool_name: &str,
    law: &QuickCheckLaw,
    num_cases: usize,
) -> Result<QuickCheckReceipt, String> {
    let (_entry, _insp, wasm_bytes, _src) = store.read_verified_tool_bundle(tool_name)?;
    let sb = Wasip2Sandbox::new()?;
    let key = format!("__qc_{tool_name}");
    let _ = sb.load_component_bytes(&key, &wasm_bytes)?;
    run_quickcheck_on_loaded(&sb, &key, store, law, num_cases)
}

// ---------------------------------------------------------------------------
// Compact Arrow Signatures (`in -> out`) & Hoogle Search
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrowSig {
    pub input: String,
    pub output: String,
}

impl fmt::Display for ArrowSig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} -> {}", self.input, self.output)
    }
}

fn normalize_type_atom(raw: &str) -> String {
    let t = raw
        .trim()
        .trim_matches(|c: char| matches!(c, '[' | ']' | '(' | ')' | '`'))
        .to_ascii_lowercase();
    match t.as_str() {
        "" | "*" | "_" | "any" => "bytes".into(),
        "unit" | "none" | "void" | "empty" | "()" => "unit".into(),
        "str" | "string" | "text" | "utf-8" => "utf8".into(),
        "ppm" | "p6_frame" | "image" => "p6".into(),
        "s16le" | "audio" | "pcm_s16le" => "pcm".into(),
        other => other.to_string(),
    }
}

impl ArrowSig {
    pub fn parse(raw: &str) -> Option<Self> {
        let (lhs, rhs) = raw.split_once("->")?;
        let input = normalize_type_atom(lhs);
        let output = normalize_type_atom(rhs);
        Some(Self { input, output })
    }

    /// Extract explicit `[in -> out]` from `description` or infer a clean default signature.
    pub fn infer_for_entry(entry: &WasmToolEntry, wasm_bytes: Option<&[u8]>) -> Self {
        let desc = &entry.description;
        if let Some(lb) = desc.find('[') {
            if let Some(rel_rb) = desc[lb + 1..].find(']') {
                let inside = &desc[lb + 1..lb + 1 + rel_rb];
                let stripped = inside.strip_prefix("sig:").unwrap_or(inside);
                if let Some(sig) = Self::parse(stripped) {
                    return sig;
                }
            }
        }
        let d_low = desc.to_ascii_lowercase();
        let has_pcm_read = wasm_bytes
            .map(|b| b.windows(8).any(|w| w == b"pcm_read"))
            .unwrap_or(false);
        let input = if has_pcm_read || d_low.contains("s16le") || d_low.contains("hw:mic") {
            "pcm"
        } else if d_low.contains("<svg") || entry.name == "svg_render" {
            "svg"
        } else if d_low.contains("csv") {
            "csv"
        } else if entry
            .test_cases
            .first()
            .is_some_and(|tc| tc.input.trim_start().starts_with('{'))
        {
            "json"
        } else {
            "utf8"
        };

        let output = if entry
            .test_cases
            .iter()
            .any(|tc| tc.expected_output_substr.starts_with("P6"))
            || d_low.contains("netpbm p6")
            || d_low.contains("p6 ")
        {
            "p6"
        } else if d_low.contains("svg") && entry.name != "svg_render" && d_low.contains("emit svg")
        {
            "svg"
        } else if entry
            .test_cases
            .iter()
            .any(|tc| tc.expected_output_substr.contains("\":") || tc.expected_output_substr.starts_with('{'))
            || d_low.contains("json")
        {
            "json"
        } else {
            "utf8"
        };

        Self {
            input: input.into(),
            output: output.into(),
        }
    }
}

fn types_unify(out_ty: &str, in_ty: &str) -> bool {
    if out_ty == in_ty || out_ty == "bytes" || in_ty == "bytes" {
        return true;
    }
    if in_ty == "unit" && matches!(out_ty, "unit" | "json" | "utf8") {
        return true;
    }
    let text_family = ["utf8", "json", "svg", "html", "csv", "hex"];
    if (out_ty == "utf8" && text_family.contains(&in_ty))
        || (in_ty == "utf8" && text_family.contains(&out_ty))
    {
        return true;
    }
    false
}

/// Statically verify that `left`'s output type can feed `right`'s input type.
pub fn check_pipe_compatibility(
    left_name: &str,
    left_sig: &ArrowSig,
    right_name: &str,
    right_sig: &ArrowSig,
) -> Result<(), String> {
    if types_unify(&left_sig.output, &right_sig.input) {
        Ok(())
    } else {
        Err(format!(
            "TypeMismatch: cannot pipe '{left_name} :: {left_sig}' into '{right_name} :: {right_sig}' (output '{}' is incompatible with input '{}')",
            left_sig.output, right_sig.input
        ))
    }
}

fn keyword_matches_text(haystack_low: &str, kw_low: &str) -> bool {
    if kw_low.len() <= 3 {
        haystack_low
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| tok == kw_low)
    } else {
        haystack_low.contains(kw_low)
    }
}

/// Hoogle-style search over registered `WASIp2` tools by arrow signature (`"-> p6"`, `"pcm -> p6"`,
/// `"json ->"`) or keyword.
pub fn hoogle_search_tools(
    store: &WasmToolStore,
    query: &str,
) -> Result<Vec<(WasmToolEntry, ArrowSig)>, String> {
    let q = query.trim();
    let tools = store.list_tools()?;
    let mut matches = Vec::new();
    let arrow_q = q.split_once("->").map(|(l, r)| {
        (
            l.trim().to_ascii_lowercase(),
            r.trim().to_ascii_lowercase(),
        )
    });
    let kw_low = q.to_ascii_lowercase();

    for entry in tools {
        let bundle_opt = store.read_verified_tool_bundle(&entry.name).ok();
        let has_blob_cap = bundle_opt
            .as_ref()
            .is_some_and(|(_, insp, _, _)| !insp.blob_imports.is_empty());
        let wasm_opt = bundle_opt.map(|(_, _, b, _)| b);
        let sig = ArrowSig::infer_for_entry(&entry, wasm_opt.as_deref());
        let ok = if let Some((ref ql, ref qr)) = arrow_q {
            let in_ok = ql.is_empty()
                || ql == "*"
                || ql == "_"
                || normalize_type_atom(ql) == sig.input;
            let out_ok = qr.is_empty()
                || qr == "*"
                || qr == "_"
                || normalize_type_atom(qr) == sig.output;
            in_ok && out_ok
        } else {
            let cap_hit = matches!(kw_low.as_str(), "cas" | "blob" | "blobs") && has_blob_cap;
            q.is_empty()
                || cap_hit
                || keyword_matches_text(&entry.name.to_ascii_lowercase(), &kw_low)
                || keyword_matches_text(&entry.description.to_ascii_lowercase(), &kw_low)
                || keyword_matches_text(&sig.to_string(), &kw_low)
        };
        if ok {
            matches.push((entry, sig));
        }
    }
    Ok(matches)
}

// ---------------------------------------------------------------------------
// Built-in Seed Cache (extracted from `wasm_tool_store.rs` to keep store lean)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct SeededBuiltinCache {
    pub name: &'static str,
    pub description: &'static str,
    pub wasm_bytes: Vec<u8>,
    pub rust_source: Option<String>,
    pub test_cases: Vec<WasmToolTestCase>,
    pub max_selftest_fuel: u64,
}

pub(crate) fn builtin_seed_specs() -> &'static [SeededBuiltinCache] {
    static CACHE: OnceLock<Vec<SeededBuiltinCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let specs: [(&'static str, &'static str, &'static str, &'static str, &[(&str, &str)]); 3] = [
            (
                "code_outline",
                "artifacts/code-outline.wasm",
                "askel/wasm-tools/code-outline/src/main.rs",
                "Extract exact 1-indexed start..end symbol ranges (Rust/TS/JS/C/CUDA/Python/Markdown); optional input substring filter",
                &[
                    (
                        "pub fn alpha(x: i32) -> i32 {\n    x + 1\n}\n",
                        "pub fn alpha",
                    ),
                    (
                        "{\"input\":\"beta\",\"path\":\"src/lib.rs\",\"content\":\"fn alpha() {}\\npub fn beta() {\\n    1;\\n}\\n\"}",
                        "pub fn beta",
                    ),
                ],
            ),
            (
                "svg_render",
                "artifacts/svg-render.wasm",
                "askel/wasm-tools/svg-render/src/main.rs",
                "Render SVG (or JSON {svg,width?,height?,bg?,state?,fps?}) to binary Netpbm P6 for inline terminal display, /gfx, mmproj self-attention, or askel_tools::call(\"svg_render\", svg.as_bytes())",
                &[(
                    "<svg viewBox=\"0 0 32 16\"><rect width=\"32\" height=\"16\" fill=\"#0f172a\"/><circle cx=\"16\" cy=\"8\" r=\"5\" fill=\"#22c55e\"/></svg>",
                    "P6\n32 16\n255\n",
                )],
            ),
            (
                "statement-parse",
                "artifacts/statement-parse.wasm",
                "askel/wasm-statement/src/main.rs",
                "Parse CSV or OFX financial statements on stdin into JSON totals",
                &[(
                    "date,description,amount\n2026-01-01,Deposit,100.50\n2026-01-02,Fee,-20.25\n",
                    "\"net_cents\":8025",
                )],
            ),
        ];

        let sb = Wasip2Sandbox::new().ok();
        let mut out = Vec::new();
        for (name, wasm_rel, src_rel, desc, raw_cases) in specs {
            let Some(wasm_path) = discover_artifact("", wasm_rel) else {
                continue;
            };
            let Ok(wasm_bytes) = fs::read(&wasm_path) else {
                continue;
            };
            let rust_source = discover_artifact("", src_rel).and_then(|p| fs::read_to_string(p).ok());
            let test_cases: Vec<WasmToolTestCase> = raw_cases
                .iter()
                .map(|(inp, exp)| WasmToolTestCase {
                    input: (*inp).to_string(),
                    expected_output_substr: (*exp).to_string(),
                })
                .collect();
            let mut max_fuel = 0u64;
            if let Some(ref sandbox) = sb {
                if sandbox.load_component_bytes(name, &wasm_bytes).is_ok() {
                    for tc in &test_cases {
                        if let Ok(r) = sandbox.run_tool_with_limits(
                            name,
                            &[],
                            tc.input.as_bytes(),
                            WasmResourceLimits::default(),
                        ) {
                            if r.ok {
                                max_fuel = max_fuel.max(r.fuel_used);
                            }
                        }
                    }
                }
            }
            out.push(SeededBuiltinCache {
                name,
                description: desc,
                wasm_bytes,
                rust_source,
                test_cases,
                max_selftest_fuel: max_fuel,
            });
        }
        for (name, desc, src, wasm_bytes, raw_cases) in
            crate::wasm_prelude_forge::prelude_seed_specs()
        {
            let test_cases: Vec<WasmToolTestCase> = raw_cases
                .iter()
                .filter(|(inp, exp)| !inp.is_empty() || !exp.is_empty())
                .map(|(inp, exp)| WasmToolTestCase {
                    input: (*inp).to_string(),
                    expected_output_substr: (*exp).to_string(),
                })
                .collect();
            let mut max_fuel = 0u64;
            if let Some(ref sandbox) = sb {
                if sandbox.load_component_bytes(name, wasm_bytes).is_ok() {
                    for tc in &test_cases {
                        if let Ok(r) = sandbox.run_tool_with_limits(
                            name,
                            &[],
                            tc.input.as_bytes(),
                            WasmResourceLimits::default(),
                        ) {
                            if r.ok {
                                max_fuel = max_fuel.max(r.fuel_used);
                            }
                        }
                    }
                }
            }
            out.push(SeededBuiltinCache {
                name,
                description: desc,
                wasm_bytes: wasm_bytes.clone(),
                rust_source: Some((*src).to_string()),
                test_cases,
                max_selftest_fuel: max_fuel,
            });
        }
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn pure_memo_hits_and_epoch_invalidation_and_arrow_typecheck() {
        let memo = PureComposeMemo::new();
        assert_eq!(memo.lookup(1, "aa", b"hello"), None);
        memo.insert(1, "aa", b"hello", b"WORLD");
        assert_eq!(memo.lookup(1, "aa", b"hello").as_deref(), Some(&b"WORLD"[..]));
        // Bumping store epoch invalidates stale entries immediately
        assert_eq!(memo.lookup(2, "aa", b"hello"), None);
        let (hits, misses, _, _) = memo.stats();
        assert_eq!((hits, misses), (1, 2));

        let svg_to_p6 = ArrowSig::parse("svg -> p6").unwrap();
        let csv_to_json = ArrowSig::parse("csv -> json").unwrap();
        let p6_to_json = ArrowSig::parse("p6 -> json").unwrap();
        assert!(check_pipe_compatibility("svg_render", &svg_to_p6, "p6_stats", &p6_to_json).is_ok());
        let err =
            check_pipe_compatibility("svg_render", &svg_to_p6, "statement-parse", &csv_to_json)
                .unwrap_err();
        assert!(err.contains("TypeMismatch"), "{err}");
    }

    #[test]
    fn quickcheck_shrinks_buggy_rle_counterexample_and_accepts_escaped_rle() {
        let dir = PathBuf::from(format!(
            "/tmp/crucible-v57-qc-unit-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let store = WasmToolStore::open(dir.clone()).unwrap();

        // Decoder: "<count>:<byte>;" framing, OR naive digit-confused framing!
        // First forge a naive decoder that treats ANY ASCII digit as a repeat count:
        let dec_src = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let mut out = String::new();
    let mut num = 0usize;
    let mut has_num = false;
    for ch in s.chars() {
        if let Some(d) = ch.to_digit(10) {
            num = num * 10 + (d as usize);
            has_num = true;
        } else {
            let n = if has_num { num } else { 1 };
            for _ in 0..n.min(256) { out.push(ch); }
            num = 0;
            has_num = false;
        }
    }
    print!("{out}");
}
"#;
        store
            .forge_tool("naive_rle_dec", "[rle -> utf8] Naive RLE decoder", dec_src, "3a2b", "aaabb")
            .unwrap();

        // Buggy encoder passes `"aaaaabbb"` -> `"5a3b"`, which PASSES naive unit test,
        // YET fails QuickCheck `roundtrip:naive_rle_dec` whenever input contains a digit like `"3"` or `"a3b"`!
        let bad_enc_src = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let mut n = 1usize;
        while i + n < chars.len() && chars[i + n] == c { n += 1; }
        if n > 1 { out.push_str(&format!("{n}{c}")); } else { out.push(c); }
        i += n;
    }
    print!("{out}");
}
"#;
        let err = store
            .forge_tool_with_cases_and_law(
                "rle_enc",
                "[utf8 -> rle] Buggy RLE encoder",
                bad_enc_src,
                "aaaaabbb",
                "5a3b",
                &[],
                Some("roundtrip:naive_rle_dec"),
            )
            .unwrap_err();
        assert!(err.contains("QuickCheckFailed"), "{err}");

        // Length-prefixed unambiguous RLE codec (`<len>#<char>`) satisfies `forall x. dec(enc(x)) == x`!
        let good_dec = r#"
use std::io::{self, Read, Write};
fn main() {
    let mut b = Vec::new();
    let _ = io::stdin().read_to_end(&mut b);
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() { i += 1; }
        let n: usize = std::str::from_utf8(&b[start..i]).unwrap_or("0").parse().unwrap_or(0);
        if i < b.len() && b[i] == b':' && i + 1 < b.len() {
            let byte = b[i + 1];
            for _ in 0..n.min(1024) { out.push(byte); }
            i += 2;
        } else {
            break;
        }
    }
    io::stdout().write_all(&out).unwrap();
}
"#;
        store
            .forge_tool("safe_rle_dec", "[rle -> utf8] Total framed RLE decoder", good_dec, "3:a2:b", "aaabb")
            .unwrap();

        let good_enc = r#"
use std::io::{self, Read, Write};
fn main() {
    let mut b = Vec::new();
    let _ = io::stdin().read_to_end(&mut b);
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        let mut n = 1usize;
        while i + n < b.len() && b[i + n] == c && n < 255 { n += 1; }
        out.extend_from_slice(format!("{n}:").as_bytes());
        out.push(c);
        i += n;
    }
    io::stdout().write_all(&out).unwrap();
}
"#;
        store
            .forge_tool_with_cases_and_law(
                "safe_rle_enc",
                "[utf8 -> rle] Framed RLE encoder",
                good_enc,
                "aaaaabbb",
                "5:a3:b",
                &[],
                Some("bytes_roundtrip:safe_rle_dec"),
            )
            .unwrap();

        let _ = fs::remove_dir_all(&dir);
    }
}
