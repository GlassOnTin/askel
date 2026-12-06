//! Pure Rust + targeted AVX-512 byte-level BPE tokenizer, grammar-constrained logit masker,
//! typed multimodal/slab input spans, and capability-based router (`VISION.md` §4, §6).

use std::collections::HashMap;

use crate::slab::SlabId;

/// Typed input span referencing either text tokens or content-addressed shared slabs
/// (`VISION.md` §6 Seam 5 — never assumes UTF-8-only prompt strings).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputSpan {
    TextTokens {
        tokens: Vec<u32>,
    },
    VisionPatchSlab {
        slab_id: SlabId,
        width: u32,
        height: u32,
        channels: u16,
        patch_size: u16,
    },
    BinarySlabHandle {
        slab_id: SlabId,
        media_type: String,
        bytes: usize,
    },
}

impl InputSpan {
    pub fn kind_str(&self) -> &'static str {
        match self {
            InputSpan::TextTokens { .. } => "text_tokens",
            InputSpan::VisionPatchSlab { .. } => "vision_patch_slab",
            InputSpan::BinarySlabHandle { .. } => "binary_slab_handle",
        }
    }

    pub fn token_equivalent_len(&self) -> usize {
        match self {
            InputSpan::TextTokens { tokens } => tokens.len(),
            InputSpan::VisionPatchSlab {
                width,
                height,
                patch_size,
                ..
            } => {
                let ps = (*patch_size).max(1) as usize;
                ((*width as usize).div_ceil(ps)) * ((*height as usize).div_ceil(ps))
            }
            InputSpan::BinarySlabHandle { bytes, .. } => (*bytes).div_ceil(64).max(1),
        }
    }
}

/// Capability-based routing tier behind the unified wire contract (`VISION.md` §4 & §6 Seam 6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteTier {
    Reflex,
    Synth,
    Verify,
    Escalate,
}

impl RouteTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            RouteTier::Reflex => "reflex",
            RouteTier::Synth => "synth",
            RouteTier::Verify => "verify",
            RouteTier::Escalate => "escalate",
        }
    }
}

#[derive(Debug, Clone)]
pub struct RouteDecision {
    pub tier: RouteTier,
    pub reason: &'static str,
    pub token_budget: usize,
    pub uses_multimodal_slab: bool,
    pub requires_verifier: bool,
}

/// Deterministic capability router deciding `reflex | synth | verify | escalate` from typed spans.
pub fn route_request(
    spans: &[InputSpan],
    needs_deterministic_verifier: bool,
    grammar_constrained: bool,
    complexity_hint: u32,
) -> RouteDecision {
    let token_budget: usize = spans.iter().map(InputSpan::token_equivalent_len).sum();
    let uses_multimodal_slab = spans
        .iter()
        .any(|s| !matches!(s, InputSpan::TextTokens { .. }));

    if complexity_hint >= 90 || token_budget > 65_536 {
        return RouteDecision {
            tier: RouteTier::Escalate,
            reason: "exceeds local complexity/context budget",
            token_budget,
            uses_multimodal_slab,
            requires_verifier: needs_deterministic_verifier,
        };
    }
    if needs_deterministic_verifier {
        return RouteDecision {
            tier: RouteTier::Verify,
            reason: "deterministic verifier (WASIp2 / Bridge / @assert) required",
            token_budget,
            uses_multimodal_slab,
            requires_verifier: true,
        };
    }
    if uses_multimodal_slab || grammar_constrained || complexity_hint >= 40 || token_budget > 512 {
        return RouteDecision {
            tier: RouteTier::Synth,
            reason: "structured synthesis or multimodal slab reasoning",
            token_budget,
            uses_multimodal_slab,
            requires_verifier: false,
        };
    }
    RouteDecision {
        tier: RouteTier::Reflex,
        reason: "short single-pass text reflex",
        token_budget,
        uses_multimodal_slab,
        requires_verifier: false,
    }
}

/// Pure-Rust byte-level BPE tokenizer with reversible `encode` / `decode` and grammar bitmask
/// helpers for constrained decoding.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    /// `id -> raw byte sequence` (`0..256` are single bytes, `256..` are merged tokens).
    vocab: Vec<Vec<u8>>,
    /// Ordered BPE merge pairs `(left, right) -> merged_id`.
    merges: Vec<((u32, u32), u32)>,
    merge_rank: HashMap<(u32, u32), (usize, u32)>,
}

impl BpeTokenizer {
    /// Construct a deterministic byte-level BPE tokenizer preloaded with common JSON, MCP,
    /// and engineering vocabulary merges.
    pub fn default_crucible() -> Self {
        let mut vocab: Vec<Vec<u8>> = (0u16..256).map(|b| vec![b as u8]).collect();
        let mut merges = Vec::new();
        let mut merge_rank = HashMap::new();

        // Curated high-frequency byte pairs (applied in strict rank order)
        let seed_merges: &[(&[u8], &[u8])] = &[
            (b"\"", b":"),
            (b",", b"\""),
            (b"{\"", b"}"),
            (b"t", b"r"),
            (b"u", b"e"),
            (b"tr", b"ue"),
            (b"f", b"a"),
            (b"l", b"s"),
            (b"fa", b"ls"),
            (b"fals", b"e"),
            (b"n", b"u"),
            (b"l", b"l"),
            (b"nu", b"ll"),
            (b"j", b"s"),
            (b"o", b"n"),
            (b"js", b"on"),
            (b"m", b"p"),
            (b"mp", b"a"),
            (b"k", b"v"),
            (b"s", b"s"),
            (b"ss", b"m"),
            (b"f", b"o"),
            (b"r", b"k"),
            (b"fo", b"rk"),
            (b"h", b"e"),
            (b"r", b"t"),
            (b"he", b"rt"),
            (b"hert", b"z"),
            (b"0", b"."),
            (b" ", b" "),
        ];

        let mut token_by_bytes: HashMap<Vec<u8>, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, b)| (b.clone(), i as u32))
            .collect();

        for (lhs, rhs) in seed_merges {
            if let (Some(&l_id), Some(&r_id)) =
                (token_by_bytes.get(*lhs), token_by_bytes.get(*rhs))
            {
                let mut combined = lhs.to_vec();
                combined.extend_from_slice(rhs);
                if token_by_bytes.contains_key(&combined) {
                    continue;
                }
                let new_id = vocab.len() as u32;
                let rank = merges.len();
                vocab.push(combined.clone());
                token_by_bytes.insert(combined, new_id);
                merges.push(((l_id, r_id), new_id));
                merge_rank.insert((l_id, r_id), (rank, new_id));
            }
        }

        Self {
            vocab,
            merges,
            merge_rank,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn encode(&self, input: &[u8]) -> Vec<u32> {
        let mut ids: Vec<u32> = input.iter().map(|&b| b as u32).collect();
        loop {
            if ids.len() < 2 {
                break;
            }
            let mut best: Option<(usize, usize, u32)> = None; // (pos, rank, new_id)
            for i in 0..(ids.len() - 1) {
                if let Some(&(rank, new_id)) = self.merge_rank.get(&(ids[i], ids[i + 1])) {
                    if best.map(|(_, br, _)| rank < br).unwrap_or(true) {
                        best = Some((i, rank, new_id));
                    }
                }
            }
            let Some((pos, _, new_id)) = best else {
                break;
            };
            ids[pos] = new_id;
            ids.remove(pos + 1);
        }
        ids
    }

    pub fn decode(&self, tokens: &[u32]) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(tokens.len() * 2);
        for &tid in tokens {
            let bytes = self
                .vocab
                .get(tid as usize)
                .ok_or_else(|| format!("invalid token id {tid}"))?;
            out.extend_from_slice(bytes);
        }
        Ok(out)
    }

    /// Build a bit-packed grammar mask (`1` bit per vocab id; `1` = allowed, `0` = masked to `-inf`)
    /// permitting only tokens whose UTF-8/byte expansion matches `allowed_predicate`.
    pub fn build_grammar_mask<F: Fn(&[u8]) -> bool>(&self, vocab_len: usize, allow: F) -> Vec<u64> {
        let words = vocab_len.div_ceil(64);
        let mut mask = vec![0u64; words];
        for tid in 0..vocab_len {
            let ok = if let Some(b) = self.vocab.get(tid) {
                allow(b)
            } else {
                false
            };
            if ok {
                mask[tid / 64] |= 1u64 << (tid % 64);
            }
        }
        mask
    }

    /// JSON structural + numeric/key token grammar mask (used by constrained decoding benchmarks).
    pub fn json_grammar_mask(&self, vocab_len: usize) -> Vec<u64> {
        self.build_grammar_mask(vocab_len, |bytes| {
            !bytes.is_empty()
                && bytes.iter().all(|&b| {
                    b.is_ascii_alphanumeric()
                        || matches!(
                            b,
                            b'{' | b'}' | b'[' | b']' | b'"' | b':' | b',' | b'.' | b'-' | b'_' | b' '
                        )
                })
        })
    }

    pub fn merge_count(&self) -> usize {
        self.merges.len()
    }
}

/// Scalar reference implementation of grammar logit masking + additive bias + top-K selection.
///
/// For every token `i in 0..logits.len()`:
/// - If bit `i` in `allow_mask` is `1`, `out[i] = logits[i] + bias[i]`.
/// - Otherwise `out[i] = f32::NEG_INFINITY`.
/// Returns `(max_logit, top_k_pairs)` sorted descending by score (tie-broken by smaller `token_id`).
pub fn mask_and_score_logits_scalar(
    logits: &[f32],
    bias: &[f32],
    allow_mask: &[u64],
    out_masked: &mut [f32],
    top_k: usize,
) -> (f32, Vec<(u32, f32)>) {
    let n = logits.len().min(bias.len()).min(out_masked.len());
    let mut max_val = f32::NEG_INFINITY;
    for i in 0..n {
        let word = allow_mask.get(i / 64).copied().unwrap_or(0);
        let allowed = ((word >> (i % 64)) & 1) != 0;
        let v = if allowed {
            logits[i] + bias[i]
        } else {
            f32::NEG_INFINITY
        };
        out_masked[i] = v;
        if v > max_val {
            max_val = v;
        }
    }
    let top = select_top_k(&out_masked[..n], top_k);
    (max_val, top)
}

/// Targeted AVX-512 (`avx512f`) logit grammar masking + bias kernel processing 16 FP32 logits
/// per vector cycle using hardware 16-bit predicate masks (`__mmask16` + `_mm512_mask_blend_ps`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
pub unsafe fn mask_and_score_logits_avx512(
    logits: &[f32],
    bias: &[f32],
    allow_mask: &[u64],
    out_masked: &mut [f32],
    top_k: usize,
) -> (f32, Vec<(u32, f32)>) {
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let n = logits.len().min(bias.len()).min(out_masked.len());
    let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut vmax = neg_inf;
    let mut i = 0usize;

    while i + 16 <= n {
        let word = allow_mask.get(i / 64).copied().unwrap_or(0);
        let shift = i % 64;
        let k16: __mmask16 = ((word >> shift) & 0xFFFF) as __mmask16;

        let vl = unsafe { _mm512_loadu_ps(logits.as_ptr().add(i)) };
        let vb = unsafe { _mm512_loadu_ps(bias.as_ptr().add(i)) };
        let vsum = _mm512_add_ps(vl, vb);
        // Bit = 1 selects vsum, bit = 0 selects -inf
        let vmasked = _mm512_mask_blend_ps(k16, neg_inf, vsum);
        unsafe { _mm512_storeu_ps(out_masked.as_mut_ptr().add(i), vmasked) };
        vmax = _mm512_max_ps(vmax, vmasked);
        i += 16;
    }

    let mut lane_max = [f32::NEG_INFINITY; 16];
    unsafe { _mm512_storeu_ps(lane_max.as_mut_ptr(), vmax) };
    let mut max_val = f32::NEG_INFINITY;
    for &v in &lane_max {
        if v > max_val {
            max_val = v;
        }
    }

    // Scalar tail for non-multiple-of-16 lengths
    while i < n {
        let word = allow_mask.get(i / 64).copied().unwrap_or(0);
        let allowed = ((word >> (i % 64)) & 1) != 0;
        let v = if allowed {
            logits[i] + bias[i]
        } else {
            f32::NEG_INFINITY
        };
        out_masked[i] = v;
        if v > max_val {
            max_val = v;
        }
        i += 1;
    }

    let top = select_top_k(&out_masked[..n], top_k);
    (max_val, top)
}

/// Dispatch grammar masking & top-K scoring using runtime `AVX-512F` detection with scalar fallback.
/// Returns `(backend_name, max_logit, top_k)`.
pub fn mask_and_score_logits(
    logits: &[f32],
    bias: &[f32],
    allow_mask: &[u64],
    out_masked: &mut [f32],
    top_k: usize,
) -> (&'static str, f32, Vec<(u32, f32)>) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            let (mx, top) =
                unsafe { mask_and_score_logits_avx512(logits, bias, allow_mask, out_masked, top_k) };
            return ("avx512f", mx, top);
        }
    }
    let (mx, top) = mask_and_score_logits_scalar(logits, bias, allow_mask, out_masked, top_k);
    ("scalar", mx, top)
}

fn select_top_k(masked: &[f32], top_k: usize) -> Vec<(u32, f32)> {
    if top_k == 0 {
        return Vec::new();
    }
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(top_k + 1);
    for (idx, &v) in masked.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if top.len() < top_k || v > top.last().unwrap().1 {
            let id = idx as u32;
            let pos = top
                .iter()
                .position(|&(eid, ev)| v > ev || (v == ev && id < eid))
                .unwrap_or(top.len());
            top.insert(pos, (id, v));
            if top.len() > top_k {
                top.pop();
            }
        }
    }
    top
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::sha256_bytes;

    #[test]
    fn bpe_roundtrip_typed_spans_and_capability_router() {
        let tok = BpeTokenizer::default_crucible();
        let text = br#"{"tool":"evaluate_hertz_contact","force_n":250.0,"brinells":true}"#;
        let ids = tok.encode(text);
        assert!(ids.len() < text.len(), "BPE merges should compress JSON/engineering text");
        let decoded = tok.decode(&ids).expect("decode");
        assert_eq!(decoded, text);

        let vision_slab = SlabId(sha256_bytes(b"fake-vision-patch"));
        let spans = vec![
            InputSpan::TextTokens { tokens: ids.clone() },
            InputSpan::VisionPatchSlab {
                slab_id: vision_slab,
                width: 224,
                height: 224,
                channels: 3,
                patch_size: 16,
            },
        ];
        assert_eq!(route_request(&[InputSpan::TextTokens { tokens: ids }], false, false, 10).tier, RouteTier::Reflex);
        assert_eq!(route_request(&spans, false, true, 30).tier, RouteTier::Synth);
        assert_eq!(route_request(&spans, true, true, 30).tier, RouteTier::Verify);
        assert_eq!(route_request(&spans, false, false, 95).tier, RouteTier::Escalate);
    }

    #[test]
    fn avx512_and_scalar_logit_masking_are_bit_exact() {
        const VOCAB: usize = 32_768 + 7; // includes non-multiple-of-16 tail
        let mut logits = vec![0.0f32; VOCAB];
        let mut bias = vec![0.0f32; VOCAB];
        let mut mask = vec![0u64; VOCAB.div_ceil(64)];
        let mut s = 0x5EED_512F_CAFE_BABEu64;
        for i in 0..VOCAB {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            logits[i] = ((s % 2001) as f32 - 1000.0) * 0.01;
            bias[i] = (((s >> 16) % 201) as f32 - 100.0) * 0.005;
            if (s & 3) == 0 {
                mask[i / 64] |= 1u64 << (i % 64);
            }
        }

        let mut out_scalar = vec![0.0f32; VOCAB];
        let (max_s, top_s) = mask_and_score_logits_scalar(&logits, &bias, &mask, &mut out_scalar, 8);

        let mut out_simd = vec![0.0f32; VOCAB];
        let (_backend, max_v, top_v) =
            mask_and_score_logits(&logits, &bias, &mask, &mut out_simd, 8);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f") {
            assert_eq!(_backend, "avx512f");
        }
        assert_eq!(max_s.to_bits(), max_v.to_bits());
        assert_eq!(top_s, top_v);
        for i in 0..VOCAB {
            assert_eq!(out_scalar[i].to_bits(), out_simd[i].to_bits(), "bit mismatch at idx {i}");
        }
    }
}
