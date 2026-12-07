//! SECONDARY EXPERIMENTAL DEMO MODULE (`VISION.md` / V23 Scope Boundary):
//! Living Sigil PNG Codec, FIPS 204 `ML-DSA-65`-Signed Capability Capsules, GF(2^8) RS(48,32)
//! Visual Hash Ring, Decompression Bomb Guard & Standard QR SVG.
//!
//! Retained in `askel-runtime` as a secondary experimental demo covered by `verify-v20`;
//! not part of the primary `askel-engine` / `askel-agent` CoW hybrid-state coding path.
//!
//! Pure Rust, zero external C libraries:
//! - `AuthorKeypair` & `TrustedKeyStore`: NIST FIPS 204 post-quantum `ML-DSA-65` (`ml-dsa`,
//!   `#![forbid(unsafe_code)]`) with explicit author public-key allowlisting. Zero hardcoded HMAC secrets.
//! - `CapabilityCapsule`: self-contained shareable micro-app bundle (`capability_manifest`,
//!   plain-language `canonical_ledger`, standalone CSP-locked `html_app`, optional `wasm_bytes`,
//!   `content_sha256`, `author_public_key`, and `ML-DSA-65` `signature_hex`).
//! - `encode_sigil_png` / `decode_sigil_png`:
//!   - Renders a deterministic `512 × 512` abstract geometric PNG colored by capability tier.
//!   - **Layer A (`aSKl` PNG ancillary chunk):** embeds the zlib-compressed `CapabilityCapsule`
//!     bounded by `MAX_CAPSULE_DECOMPRESSED_BYTES` (`4 MiB`, rejecting decompression bombs with
//!     `DecompressionLimitExceeded`).
//!   - **Layer B (Visual GF(2^8) RS(48, 32) ECC Ring):** bakes the `32`-byte `content_sha256` +
//!     `16`-byte Reed-Solomon parity (`384` bits across 4 concentric 96-tile rings, correcting up
//!     to 8 corrupted bytes) directly into the artwork pixels. Note: lossy JPEG recompression strips
//!     the `aSKl` capsule payload and preserves only this 32-byte digest pointer.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;

use ml_dsa::{
    B32, EncodedSignature, EncodedVerifyingKey, Keypair, MlDsa65, Signature, SigningKey,
    VerifyingKey,
};
use serde_json::{json, Value};

use crate::sha256::{digest_to_hex, sha256_bytes, Sha256};

pub const SIGIL_DIM: usize = 512;
pub const SIGIL_CHUNK_TYPE: [u8; 4] = *b"aSKl";
pub const CAPSULE_SIG_SCHEME: &str = "ml-dsa-65-v1";
pub const ML_DSA_65_PUBKEY_BYTES: usize = 1952;
pub const ML_DSA_65_SIG_BYTES: usize = 3309;
pub const ASKEL_MLDSA_CONTEXT: &[u8] = b"askel-sig-v1";
pub const MAX_CAPSULE_DECOMPRESSED_BYTES: usize = 4 * 1024 * 1024; // 4 MiB hard cap
const CRCB_ZLIB_MAGIC: [u8; 4] = *b"ZLIB";

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
    let s = s.trim();
    if s.len() % 2 != 0 {
        return Err("invalid hex length".into());
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let b = s.as_bytes();
    for i in (0..b.len()).step_by(2) {
        let hi = hex_nibble(b[i])?;
        let lo = hex_nibble(b[i + 1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(c: u8) -> Result<u8, String> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(format!("invalid hex char '{}'", c as char)),
    }
}

/// Compute the 64-char lowercase hex SHA-256 fingerprint of a raw ML-DSA-65 public key.
pub fn pubkey_fingerprint_hex(pk_bytes: &[u8]) -> String {
    digest_to_hex(&sha256_bytes(pk_bytes))
}

/// NIST FIPS 204 `ML-DSA-65` post-quantum author signing keypair (backed by `#![forbid(unsafe_code)]` `ml-dsa`).
#[derive(Clone)]
pub struct AuthorKeypair {
    signing_key: SigningKey<MlDsa65>,
}

impl AuthorKeypair {
    /// Generate a fresh ephemeral ML-DSA-65 keypair from a 32-byte OS CSPRNG (`/dev/urandom`) seed.
    pub fn generate_ephemeral() -> Result<Self, String> {
        let mut seed = [0u8; 32];
        let mut f = File::open("/dev/urandom")
            .map_err(|e| format!("failed to open /dev/urandom for ML-DSA-65 keygen: {e}"))?;
        f.read_exact(&mut seed)
            .map_err(|e| format!("failed to read 32 random bytes from /dev/urandom: {e}"))?;
        Ok(Self::from_seed(seed))
    }

    pub fn from_seed(seed: [u8; 32]) -> Self {
        let xi = B32::from(seed);
        Self {
            signing_key: SigningKey::<MlDsa65>::from_seed(&xi),
        }
    }

    pub fn public_key_bytes(&self) -> Vec<u8> {
        self.signing_key.verifying_key().encode().as_slice().to_vec()
    }

    pub fn public_key_hex(&self) -> String {
        encode_hex(&self.public_key_bytes())
    }

    pub fn public_key_fingerprint_hex(&self) -> String {
        pubkey_fingerprint_hex(&self.public_key_bytes())
    }

    pub fn sign_bytes(&self, msg: &[u8]) -> String {
        let sig: Signature<MlDsa65> = self
            .signing_key
            .expanded_key()
            .sign_deterministic(msg, ASKEL_MLDSA_CONTEXT)
            .expect("ASKEL_MLDSA_CONTEXT <= 255 bytes");
        encode_hex(sig.encode().as_slice())
    }
}

/// Strictly verify a NIST FIPS 204 `ML-DSA-65` signature (`signature_hex`, 3,309 bytes) over `msg`
/// with context `ASKEL_MLDSA_CONTEXT` against `public_key_hex` (1,952 bytes).
pub fn verify_mldsa65_signature(
    public_key_hex: &str,
    msg: &[u8],
    signature_hex: &str,
) -> Result<(), String> {
    let pk_bytes = decode_hex(public_key_hex.trim())
        .map_err(|e| format!("InvalidSignature: bad public_key hex: {e}"))?;
    let pk_enc = EncodedVerifyingKey::<MlDsa65>::try_from(pk_bytes.as_slice()).map_err(|_| {
        format!("InvalidSignature: ML-DSA-65 public_key must be {ML_DSA_65_PUBKEY_BYTES} bytes")
    })?;
    let vk = VerifyingKey::<MlDsa65>::decode(&pk_enc);
    let sig_bytes = decode_hex(signature_hex.trim())
        .map_err(|e| format!("InvalidSignature: bad signature hex: {e}"))?;
    let sig_enc = EncodedSignature::<MlDsa65>::try_from(sig_bytes.as_slice()).map_err(|_| {
        format!("InvalidSignature: ML-DSA-65 signature must be {ML_DSA_65_SIG_BYTES} bytes")
    })?;
    let sig = Signature::<MlDsa65>::decode(&sig_enc)
        .ok_or_else(|| "InvalidSignature: malformed ML-DSA-65 signature encoding".to_string())?;
    if !vk.verify_with_context(msg, ASKEL_MLDSA_CONTEXT, &sig) {
        return Err("InvalidSignature: ML-DSA-65 signature verification failed".into());
    }
    Ok(())
}

/// Explicit allowlist of trusted `ML-DSA-65` author public keys. Empty by default (deny-all).
#[derive(Debug, Clone, Default)]
pub struct TrustedKeyStore {
    keys: BTreeMap<String, String>,         // lowercase 3904-char hex pubkey -> human label
    fingerprints: BTreeMap<String, String>, // lowercase 64-char SHA-256(pk) -> human label
}

impl TrustedKeyStore {
    pub fn new() -> Self {
        Self {
            keys: BTreeMap::new(),
            fingerprints: BTreeMap::new(),
        }
    }

    pub fn add_trusted_key(
        &mut self,
        public_key_hex: impl Into<String>,
        label: impl Into<String>,
    ) -> Result<(), String> {
        let pk_hex = public_key_hex.into().trim().to_ascii_lowercase();
        let pk_bytes = decode_hex(&pk_hex)?;
        let pk_enc = EncodedVerifyingKey::<MlDsa65>::try_from(pk_bytes.as_slice()).map_err(|_| {
            format!(
                "ML-DSA-65 public key must be exactly {ML_DSA_65_PUBKEY_BYTES} bytes ({} hex chars)",
                ML_DSA_65_PUBKEY_BYTES * 2
            )
        })?;
        let _ = VerifyingKey::<MlDsa65>::decode(&pk_enc);
        let fp = pubkey_fingerprint_hex(&pk_bytes);
        let lbl = label.into();
        self.fingerprints.insert(fp, lbl.clone());
        self.keys.insert(pk_hex, lbl);
        Ok(())
    }

    pub fn is_trusted(&self, public_key_or_fp_hex: &str) -> bool {
        let k = public_key_or_fp_hex.trim().to_ascii_lowercase();
        self.keys.contains_key(&k) || self.fingerprints.contains_key(&k)
    }

    pub fn label_for(&self, public_key_or_fp_hex: &str) -> Option<&str> {
        let k = public_key_or_fp_hex.trim().to_ascii_lowercase();
        self.keys
            .get(&k)
            .or_else(|| self.fingerprints.get(&k))
            .map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeEnvelope {
    pub max_fuel: u64,
    pub max_memory_mib: u32,
    pub max_wall_ms: u32,
    pub llm_calls: u32,
}

impl Default for ComputeEnvelope {
    fn default() -> Self {
        Self {
            max_fuel: 10_000_000,
            max_memory_mib: 16,
            max_wall_ms: 500,
            llm_calls: 0,
        }
    }
}

impl ComputeEnvelope {
    pub fn is_valid_bounded(&self) -> bool {
        self.max_fuel > 0
            && self.max_fuel <= 500_000_000
            && self.max_memory_mib > 0
            && self.max_memory_mib <= 64
            && self.max_wall_ms > 0
            && self.max_wall_ms <= 30_000
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilityManifest {
    pub network: String, // "none" | "loopback" | "scoped"
    pub fs: String,      // "none" | "read_only_local" | "scoped"
    pub tier: u8,        // 1..=4
    pub wasm_sha256: Option<String>,
    pub compute_envelope: ComputeEnvelope,
}

impl CapabilityManifest {
    pub fn zero_network_wasm(wasm_sha256: Option<String>) -> Self {
        Self {
            network: "none".into(),
            fs: "none".into(),
            tier: 2,
            wasm_sha256,
            compute_envelope: ComputeEnvelope::default(),
        }
    }

    pub fn local_readonly_statement(wasm_sha256: Option<String>) -> Self {
        Self {
            network: "none".into(),
            fs: "read_only_local".into(),
            tier: 2,
            wasm_sha256,
            compute_envelope: ComputeEnvelope::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilityCapsule {
    pub version: u32,
    pub title: String,
    pub summary: String,
    pub capability_manifest: CapabilityManifest,
    pub canonical_ledger: String,
    pub html_app: String,
    pub wasm_bytes: Option<Vec<u8>>,
    pub content_sha256: String,
    pub signature_scheme: String,
    pub author_public_key: String,
    pub signature_hex: String,
}

fn compute_capsule_content_sha256(
    version: u32,
    title: &str,
    summary: &str,
    manifest: &CapabilityManifest,
    canonical_ledger: &str,
    html_app: &str,
    wasm_bytes: Option<&[u8]>,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(&version.to_le_bytes());
    h.update(&[0]);
    h.update(title.as_bytes());
    h.update(&[0]);
    h.update(summary.as_bytes());
    h.update(&[0]);
    h.update(manifest.network.as_bytes());
    h.update(&[0]);
    h.update(manifest.fs.as_bytes());
    h.update(&[0, manifest.tier]);
    if let Some(ref ws) = manifest.wasm_sha256 {
        h.update(ws.as_bytes());
    }
    h.update(&[0]);
    h.update(&manifest.compute_envelope.max_fuel.to_le_bytes());
    h.update(&manifest.compute_envelope.max_memory_mib.to_le_bytes());
    h.update(&manifest.compute_envelope.max_wall_ms.to_le_bytes());
    h.update(&manifest.compute_envelope.llm_calls.to_le_bytes());
    h.update(&[0]);
    h.update(canonical_ledger.as_bytes());
    h.update(&[0]);
    h.update(html_app.as_bytes());
    h.update(&[0]);
    if let Some(wb) = wasm_bytes {
        h.update(&(wb.len() as u64).to_le_bytes());
        h.update(wb);
    }
    h.finalize()
}

fn build_capsule_signing_message(content_sha256: &str, manifest: &CapabilityManifest) -> Vec<u8> {
    let env = &manifest.compute_envelope;
    format!(
        "askel-capsule-mldsa65-v1\0{content_sha256}\0{}\0{}\0{}\0{}\0{}:{}:{}:{}",
        manifest.network,
        manifest.fs,
        manifest.tier,
        manifest.wasm_sha256.as_deref().unwrap_or(""),
        env.max_fuel,
        env.max_memory_mib,
        env.max_wall_ms,
        env.llm_calls,
    )
    .into_bytes()
}

impl CapabilityCapsule {
    pub fn build_signed(
        title: impl Into<String>,
        summary: impl Into<String>,
        capability_manifest: CapabilityManifest,
        canonical_ledger: impl Into<String>,
        html_app: impl Into<String>,
        wasm_bytes: Option<Vec<u8>>,
        author_key: &AuthorKeypair,
    ) -> Self {
        let version = 2u32;
        let title = title.into();
        let summary = summary.into();
        let canonical_ledger = canonical_ledger.into();
        let html_app = html_app.into();
        let digest = compute_capsule_content_sha256(
            version,
            &title,
            &summary,
            &capability_manifest,
            &canonical_ledger,
            &html_app,
            wasm_bytes.as_deref(),
        );
        let content_sha256 = digest_to_hex(&digest);
        let sign_msg = build_capsule_signing_message(&content_sha256, &capability_manifest);
        let author_public_key = author_key.public_key_hex();
        let signature_hex = author_key.sign_bytes(&sign_msg);
        Self {
            version,
            title,
            summary,
            capability_manifest,
            canonical_ledger,
            html_app,
            wasm_bytes,
            content_sha256,
            signature_scheme: CAPSULE_SIG_SCHEME.into(),
            author_public_key,
            signature_hex,
        }
    }

    pub fn verify_hash(&self) -> Result<[u8; 32], String> {
        let recomputed = compute_capsule_content_sha256(
            self.version,
            &self.title,
            &self.summary,
            &self.capability_manifest,
            &self.canonical_ledger,
            &self.html_app,
            self.wasm_bytes.as_deref(),
        );
        let hex = digest_to_hex(&recomputed);
        if hex != self.content_sha256 {
            return Err(format!(
                "InvalidSignature: capsule content_sha256 mismatch (expected {}, got {hex})",
                self.content_sha256
            ));
        }
        Ok(recomputed)
    }

    pub fn verify_signature(&self) -> Result<[u8; 32], String> {
        let recomputed = self.verify_hash()?;
        if self.signature_scheme != CAPSULE_SIG_SCHEME {
            return Err(format!(
                "InvalidSignature: unsupported signature_scheme '{}' (expected '{}')",
                self.signature_scheme, CAPSULE_SIG_SCHEME
            ));
        }
        let sign_msg = build_capsule_signing_message(&self.content_sha256, &self.capability_manifest);
        verify_mldsa65_signature(&self.author_public_key, &sign_msg, &self.signature_hex)?;
        Ok(recomputed)
    }

    pub fn to_json_bytes(&self) -> Vec<u8> {
        let wasm_b64 = self.wasm_bytes.as_deref().map(b64_encode);
        let v = json!({
            "version": self.version,
            "title": self.title,
            "summary": self.summary,
            "capability_manifest": {
                "network": self.capability_manifest.network,
                "fs": self.capability_manifest.fs,
                "tier": self.capability_manifest.tier,
                "wasm_sha256": self.capability_manifest.wasm_sha256,
                "compute_envelope": {
                    "max_fuel": self.capability_manifest.compute_envelope.max_fuel,
                    "max_memory_mib": self.capability_manifest.compute_envelope.max_memory_mib,
                    "max_wall_ms": self.capability_manifest.compute_envelope.max_wall_ms,
                    "llm_calls": self.capability_manifest.compute_envelope.llm_calls,
                },
            },
            "canonical_ledger": self.canonical_ledger,
            "html_app": self.html_app,
            "wasm_b64": wasm_b64,
            "content_sha256": self.content_sha256,
            "signature_scheme": self.signature_scheme,
            "author_public_key": self.author_public_key,
            "signature_hex": self.signature_hex,
        });
        v.to_string().into_bytes()
    }

    /// Parse JSON without rejecting invalid signatures yet (used by static inspector to populate
    /// structured check booleans). Call `verify_signature()` to enforce validity.
    pub fn parse_json_unchecked(bytes: &[u8]) -> Result<Self, String> {
        let v: Value = serde_json::from_slice(bytes)
            .map_err(|e| format!("SigilIntegrityError: malformed capsule JSON: {e}"))?;
        let obj = v
            .as_object()
            .ok_or_else(|| "SigilIntegrityError: capsule root not JSON object".to_string())?;
        let version = obj.get("version").and_then(Value::as_u64).unwrap_or(0) as u32;
        let title = obj
            .get("title")
            .and_then(Value::as_str)
            .ok_or("SigilIntegrityError: missing title")?
            .to_string();
        let summary = obj
            .get("summary")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let m_obj = obj
            .get("capability_manifest")
            .and_then(Value::as_object)
            .ok_or("SigilIntegrityError: missing capability_manifest")?;
        let env_obj = m_obj.get("compute_envelope").and_then(Value::as_object);
        let compute_envelope = ComputeEnvelope {
            max_fuel: env_obj.and_then(|e| e.get("max_fuel")).and_then(Value::as_u64).unwrap_or(0),
            max_memory_mib: env_obj
                .and_then(|e| e.get("max_memory_mib"))
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .unwrap_or(0),
            max_wall_ms: env_obj
                .and_then(|e| e.get("max_wall_ms"))
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .unwrap_or(0),
            llm_calls: env_obj
                .and_then(|e| e.get("llm_calls"))
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .unwrap_or(0),
        };
        let capability_manifest = CapabilityManifest {
            network: m_obj
                .get("network")
                .and_then(Value::as_str)
                .unwrap_or("none")
                .to_string(),
            fs: m_obj
                .get("fs")
                .and_then(Value::as_str)
                .unwrap_or("none")
                .to_string(),
            tier: m_obj.get("tier").and_then(Value::as_u64).unwrap_or(2) as u8,
            wasm_sha256: m_obj
                .get("wasm_sha256")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            compute_envelope,
        };
        let canonical_ledger = obj
            .get("canonical_ledger")
            .and_then(Value::as_str)
            .ok_or("SigilIntegrityError: missing canonical_ledger")?
            .to_string();
        let html_app = obj
            .get("html_app")
            .and_then(Value::as_str)
            .ok_or("SigilIntegrityError: missing html_app")?
            .to_string();
        let wasm_bytes = match obj.get("wasm_b64").and_then(Value::as_str) {
            Some(s) => Some(b64_decode(s)?),
            None => None,
        };
        let content_sha256 = obj
            .get("content_sha256")
            .and_then(Value::as_str)
            .ok_or("SigilIntegrityError: missing content_sha256")?
            .to_string();
        let signature_scheme = obj
            .get("signature_scheme")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let author_public_key = obj
            .get("author_public_key")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let signature_hex = obj
            .get("signature_hex")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        Ok(Self {
            version,
            title,
            summary,
            capability_manifest,
            canonical_ledger,
            html_app,
            wasm_bytes,
            content_sha256,
            signature_scheme,
            author_public_key,
            signature_hex,
        })
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let cap = Self::parse_json_unchecked(bytes)?;
        cap.verify_signature()?;
        Ok(cap)
    }
}

// ============================================================================
// Pure-Rust Base64 (for optional wasm_bytes inside capsule JSON)
// ============================================================================

const B64_TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_TBL[((n >> 18) & 63) as usize] as char);
        out.push(B64_TBL[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64_TBL[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_TBL[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn b64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut val = [0u8; 4];
    let mut out = Vec::with_capacity((s.len() / 4) * 3);
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if bytes.len() % 4 != 0 {
        return Err("SigilIntegrityError: invalid base64 length".into());
    }
    for chunk in bytes.chunks_exact(4) {
        let mut pad = 0usize;
        for (i, &b) in chunk.iter().enumerate() {
            val[i] = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                b'=' => {
                    pad += 1;
                    0
                }
                _ => return Err("SigilIntegrityError: invalid base64 char".into()),
            };
        }
        let n = ((val[0] as u32) << 18)
            | ((val[1] as u32) << 12)
            | ((val[2] as u32) << 6)
            | (val[3] as u32);
        out.push(((n >> 16) & 0xFF) as u8);
        if pad < 2 {
            out.push(((n >> 8) & 0xFF) as u8);
        }
        if pad < 1 {
            out.push((n & 0xFF) as u8);
        }
    }
    Ok(out)
}

// ============================================================================
// Pure-Rust GF(2^8) Reed-Solomon RS(48, 32) Codec (poly 0x11D, corrects <= 8 bytes!)
// ============================================================================

struct Gf256 {
    exp: [u8; 512],
    log: [u8; 256],
}

impl Gf256 {
    const fn new() -> Self {
        let mut exp = [0u8; 512];
        let mut log = [0u8; 256];
        let mut x: u16 = 1;
        let mut i = 0usize;
        while i < 255 {
            exp[i] = x as u8;
            log[x as usize] = i as u8;
            x <<= 1;
            if x & 0x100 != 0 {
                x ^= 0x11D;
            }
            i += 1;
        }
        let mut j = 255usize;
        while j < 512 {
            exp[j] = exp[j - 255];
            j += 1;
        }
        Self { exp, log }
    }

    #[inline]
    fn mul(&self, a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 {
            0
        } else {
            self.exp[self.log[a as usize] as usize + self.log[b as usize] as usize]
        }
    }

    #[inline]
    fn div(&self, a: u8, b: u8) -> u8 {
        if a == 0 {
            0
        } else {
            let diff = self.log[a as usize] as usize + 255 - self.log[b as usize] as usize;
            self.exp[diff % 255]
        }
    }

    #[inline]
    fn pow(&self, a: u8, p: i32) -> u8 {
        if a == 0 {
            return 0;
        }
        let la = self.log[a as usize] as i32;
        let idx = ((la * p) % 255 + 255) % 255;
        self.exp[idx as usize]
    }

    fn poly_mul(&self, p: &[u8], q: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; p.len() + q.len() - 1];
        for (i, &a) in p.iter().enumerate() {
            for (j, &b) in q.iter().enumerate() {
                out[i + j] ^= self.mul(a, b);
            }
        }
        out
    }

    fn poly_eval(&self, poly: &[u8], x: u8) -> u8 {
        let mut acc = 0u8;
        for &c in poly {
            acc = self.mul(acc, x) ^ c;
        }
        acc
    }

    fn generator_poly(&self, nsym: usize) -> Vec<u8> {
        let mut g = vec![1u8];
        for i in 0..nsym {
            g = self.poly_mul(&g, &[1u8, self.exp[i]]);
        }
        g
    }

    /// Systematic Reed-Solomon encode: returns `data || parity` of length `data.len() + nsym`.
    fn rs_encode(&self, data: &[u8], nsym: usize) -> Vec<u8> {
        let g = self.generator_poly(nsym);
        let mut buf = vec![0u8; data.len() + nsym];
        buf[..data.len()].copy_from_slice(data);
        for i in 0..data.len() {
            let coef = buf[i];
            if coef != 0 {
                for j in 1..g.len() {
                    buf[i + j] ^= self.mul(g[j], coef);
                }
            }
        }
        buf[..data.len()].copy_from_slice(data);
        buf
    }

    /// Full Berlekamp-Massey + Chien search + Forney Reed-Solomon decoder (corrects up to `nsym / 2` byte errors!).
    fn rs_decode(&self, codeword: &[u8], nsym: usize) -> Result<(Vec<u8>, usize), String> {
        let n = codeword.len();
        if n <= nsym {
            return Err("RS codeword too short".into());
        }
        let mut msg = codeword.to_vec();

        // 1. Compute syndromes S_j = msg(alpha^j) for j = 0..nsym
        let mut synd = vec![0u8; nsym];
        let mut any_err = false;
        for j in 0..nsym {
            let s = self.poly_eval(&msg, self.exp[j]);
            synd[j] = s;
            if s != 0 {
                any_err = true;
            }
        }
        if !any_err {
            return Ok((msg[..n - nsym].to_vec(), 0));
        }

        // 2. Berlekamp-Massey for error locator polynomial Lambda(x) (ascending powers: lam[0] = 1)
        let mut lam = vec![1u8];
        let mut old_lam = vec![1u8];
        for i in 0..nsym {
            let mut delta = synd[i];
            for j in 1..lam.len() {
                delta ^= self.mul(lam[j], synd[i - j]);
            }
            old_lam.insert(0, 0);
            if delta != 0 {
                if old_lam.len() > lam.len() {
                    let mut new_lam = vec![0u8; old_lam.len()];
                    for (k, &v) in old_lam.iter().enumerate() {
                        new_lam[k] = self.mul(v, delta);
                    }
                    let inv_d = self.div(1, delta);
                    old_lam = lam.iter().map(|&v| self.mul(v, inv_d)).collect();
                    lam = new_lam;
                }
                for (k, &v) in old_lam.iter().enumerate() {
                    if k < lam.len() {
                        lam[k] ^= self.mul(delta, v);
                    }
                }
            }
        }

        while lam.len() > 1 && *lam.last().unwrap() == 0 {
            lam.pop();
        }
        let n_err = lam.len() - 1;
        if n_err == 0 || n_err * 2 > nsym {
            return Err(format!("RS uncorrectable errors (degree={n_err}, max={})", nsym / 2));
        }

        // 3. Chien search: find error positions p in 0..n where Lambda(alpha^{-(n-1-p)}) == 0
        //    Note: codeword[p] is coefficient of x^{n-1-p}, so X_k = alpha^{n-1-p} and X_k^{-1} = alpha^{-(n-1-p)}.
        let mut err_pos = Vec::with_capacity(n_err);
        let mut err_x = Vec::with_capacity(n_err);
        for p in 0..n {
            let power = (n - 1 - p) as i32;
            let x_inv = self.pow(2, -power);
            let mut eval = 0u8;
            let mut x_pow = 1u8;
            for &c in &lam {
                eval ^= self.mul(c, x_pow);
                x_pow = self.mul(x_pow, x_inv);
            }
            if eval == 0 {
                err_pos.push(p);
                err_x.push(self.pow(2, power));
            }
        }
        if err_pos.len() != n_err {
            return Err(format!(
                "RS Chien search mismatch (found {} roots, expected {n_err})",
                err_pos.len()
            ));
        }

        // 4. Error evaluator polynomial Omega(x) = (S(x) * Lambda(x)) mod x^nsym (ascending powers)
        let mut omega = vec![0u8; nsym];
        for i in 0..nsym {
            let mut acc = 0u8;
            for j in 0..lam.len() {
                if i >= j {
                    acc ^= self.mul(lam[j], synd[i - j]);
                }
            }
            omega[i] = acc;
        }

        // 5. Formal derivative Lambda'(x) in GF(2^8): odd terms shift down by 1
        let mut lam_prime = vec![0u8; lam.len().saturating_sub(1)];
        for j in (1..lam.len()).step_by(2) {
            lam_prime[j - 1] = lam[j];
        }

        // 6. Forney formula: e_k = X_k * Omega(X_k^{-1}) / Lambda'(X_k^{-1}) (for first root alpha^0 = 1)
        for (&p, &xk) in err_pos.iter().zip(err_x.iter()) {
            let xk_inv = self.div(1, xk);
            let mut num = 0u8;
            let mut xp = 1u8;
            for &c in &omega {
                num ^= self.mul(c, xp);
                xp = self.mul(xp, xk_inv);
            }
            let mut den = 0u8;
            let mut xp2 = 1u8;
            for &c in &lam_prime {
                den ^= self.mul(c, xp2);
                xp2 = self.mul(xp2, xk_inv);
            }
            if den == 0 {
                return Err("RS Forney zero denominator".into());
            }
            let mag = self.mul(xk, self.div(num, den));
            msg[p] ^= mag;
        }

        // 7. Re-verify zero syndromes after correction!
        for j in 0..nsym {
            if self.poly_eval(&msg, self.exp[j]) != 0 {
                return Err("RS post-correction syndrome non-zero".into());
            }
        }
        Ok((msg[..n - nsym].to_vec(), n_err))
    }
}

static GF: Gf256 = Gf256::new();

pub fn rs48_32_encode(hash32: &[u8; 32]) -> [u8; 48] {
    let cw = GF.rs_encode(hash32, 16);
    let mut out = [0u8; 48];
    out.copy_from_slice(&cw);
    out
}

pub fn rs48_32_decode(codeword: &[u8; 48]) -> Result<([u8; 32], usize), String> {
    let (data, corrected) = GF.rs_decode(codeword, 16)?;
    let mut out = [0u8; 32];
    out.copy_from_slice(&data);
    Ok((out, corrected))
}

// ============================================================================
// Living Sigil Geometric Renderer & Visual Ring Decoder (`512 × 512` RGB)
// ============================================================================

/// 4 concentric astrolabe rings × 96 radial arc tiles = 384 bits = 48 RS(48,32) bytes!
/// Each tile spans `3.75°` (~11–15 px wide) × `14 px` radial height -> survives JPEG Q75 cleanly!
const RING_RADII: [(f32, f32); 4] = [
    (160.0, 174.0),
    (180.0, 194.0),
    (200.0, 214.0),
    (220.0, 234.0),
];
const TILES_PER_RING: usize = 96;

#[derive(Clone, Copy)]
struct SigilPalette {
    bg_center: [f32; 3],
    bg_edge: [f32; 3],
    primary: [f32; 3],
    secondary: [f32; 3],
    tile_on: [f32; 3],
    tile_off: [f32; 3],
    halo: [f32; 3],
}

fn palette_for_manifest(m: &CapabilityManifest) -> SigilPalette {
    if m.tier >= 3 || m.network != "none" {
        // Elevated / networked tier: crimson warning halo
        SigilPalette {
            bg_center: [26.0, 14.0, 20.0],
            bg_edge: [12.0, 8.0, 12.0],
            primary: [244.0, 88.0, 108.0],
            secondary: [255.0, 172.0, 128.0],
            tile_on: [255.0, 215.0, 220.0],
            tile_off: [26.0, 14.0, 18.0],
            halo: [235.0, 64.0, 88.0],
        }
    } else if m.fs == "read_only_local" {
        // Local read-only file parser (e.g. bank CSV): warm amber/gold
        SigilPalette {
            bg_center: [24.0, 20.0, 14.0],
            bg_edge: [11.0, 10.0, 9.0],
            primary: [245.0, 178.0, 66.0],
            secondary: [255.0, 220.0, 130.0],
            tile_on: [255.0, 232.0, 172.0],
            tile_off: [22.0, 18.0, 12.0],
            halo: [238.0, 162.0, 44.0],
        }
    } else {
        // Pure zero-network, zero-FS math/UI capsule: cool teal/cyan
        SigilPalette {
            bg_center: [12.0, 26.0, 34.0],
            bg_edge: [7.0, 13.0, 20.0],
            primary: [48.0, 214.0, 208.0],
            secondary: [130.0, 236.0, 255.0],
            tile_on: [204.0, 252.0, 250.0],
            tile_off: [12.0, 22.0, 28.0],
            halo: [34.0, 200.0, 196.0],
        }
    }
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn dist_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let dx = bx - ax;
    let dy = by - ay;
    let len2 = dx * dx + dy * dy;
    if len2 < 1e-6 {
        return ((px - ax).powi(2) + (py - ay).powi(2)).sqrt();
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0);
    let qx = ax + t * dx;
    let qy = ay + t * dy;
    ((px - qx).powi(2) + (py - qy).powi(2)).sqrt()
}

/// Render the deterministic `512 × 512` RGB Living Sigil pixel buffer with the `RS(48,32)`
/// visual hash ring baked into the outer geometric astrolabe tiles.
pub fn render_sigil_rgb(hash32: &[u8; 32], manifest: &CapabilityManifest) -> Vec<u8> {
    let pal = palette_for_manifest(manifest);
    let cw = rs48_32_encode(hash32);
    let cx = (SIGIL_DIM as f32) * 0.5;
    let cy = (SIGIL_DIM as f32) * 0.5;

    // Deterministic sacred-geometry centerpiece parameters derived from `hash32`
    let n_outer_pts = 6 + ((hash32[0] % 5) as usize); // 6..10 vertices
    let star_step = 2 + ((hash32[1] % 2) as usize);
    let rot_offset = ((hash32[2] as f32) / 255.0) * std::f32::consts::TAU / (n_outer_pts as f32);
    let n_inner_pts = 5 + ((hash32[3] % 4) as usize);
    let inner_rot = ((hash32[4] as f32) / 255.0) * std::f32::consts::TAU;

    // Precompute centerpiece line segments for crisp vector anti-aliasing
    let mut segs: Vec<(f32, f32, f32, f32, f32, bool)> = Vec::new();
    let r_big = 122.0f32;
    let r_mid = 76.0f32;
    let r_core = 34.0f32;
    for i in 0..n_outer_pts {
        let a0 = rot_offset + (i as f32) * std::f32::consts::TAU / (n_outer_pts as f32);
        let a1 = rot_offset
            + (((i + star_step) % n_outer_pts) as f32) * std::f32::consts::TAU
                / (n_outer_pts as f32);
        let a_next = rot_offset
            + (((i + 1) % n_outer_pts) as f32) * std::f32::consts::TAU / (n_outer_pts as f32);
        segs.push((
            cx + r_big * a0.cos(),
            cy + r_big * a0.sin(),
            cx + r_big * a1.cos(),
            cy + r_big * a1.sin(),
            2.4,
            false,
        ));
        segs.push((
            cx + r_big * a0.cos(),
            cy + r_big * a0.sin(),
            cx + r_big * a_next.cos(),
            cy + r_big * a_next.sin(),
            1.6,
            true,
        ));
        // Spoke from mid to outer vertex
        if (hash32[5 + (i % 8)] & 1) == 1 {
            segs.push((
                cx + r_mid * a0.cos(),
                cy + r_mid * a0.sin(),
                cx + r_big * a0.cos(),
                cy + r_big * a0.sin(),
                1.5,
                true,
            ));
        }
    }
    for i in 0..n_inner_pts {
        let a0 = inner_rot + (i as f32) * std::f32::consts::TAU / (n_inner_pts as f32);
        let a1 = inner_rot
            + (((i + 2) % n_inner_pts) as f32) * std::f32::consts::TAU / (n_inner_pts as f32);
        segs.push((
            cx + r_mid * a0.cos(),
            cy + r_mid * a0.sin(),
            cx + r_mid * a1.cos(),
            cy + r_mid * a1.sin(),
            2.0,
            true,
        ));
    }

    let mut rgb = vec![0u8; SIGIL_DIM * SIGIL_DIM * 3];
    for y in 0..SIGIL_DIM {
        for x in 0..SIGIL_DIM {
            let fx = x as f32 + 0.5;
            let fy = y as f32 + 0.5;
            let dx = fx - cx;
            let dy = fy - cy;
            let r = (dx * dx + dy * dy).sqrt();
            let mut ang = dy.atan2(dx);
            if ang < 0.0 {
                ang += std::f32::consts::TAU;
            }

            // Smooth radial dark obsidian background
            let mut col = lerp3(pal.bg_center, pal.bg_edge, (r / 256.0).min(1.0));

            // Subtle decorative concentric hairline orbits
            for &orb_r in &[r_core, r_mid, r_big, 146.0f32] {
                let d = (r - orb_r).abs();
                if d < 2.2 {
                    let alpha = (1.0 - d / 2.2).powi(2) * 0.65;
                    col = lerp3(col, pal.primary, alpha);
                }
            }

            // Centerpiece sacred geometry motif (`r < 146`)
            if r < 146.0 {
                // Soft inner glow
                let glow = (1.0 - (r / 146.0)).powi(3) * 0.25;
                col = lerp3(col, pal.primary, glow);

                // Deterministic inner petal harmonic waves
                let harmonic = ((ang * (n_outer_pts as f32) + rot_offset).cos() * 0.5 + 0.5)
                    * (1.0 - ((r - 96.0).abs() / 22.0).min(1.0));
                if harmonic > 0.01 {
                    col = lerp3(col, pal.primary, harmonic * 0.22);
                }

                // Crisp vector polygon star lines
                for &(ax, ay, bx, by, thick, is_sec) in &segs {
                    let d = dist_to_segment(fx, fy, ax, ay, bx, by);
                    if d < thick + 1.2 {
                        let a = ((thick + 1.2 - d) / 1.8).clamp(0.0, 1.0);
                        let lc = if is_sec { pal.secondary } else { pal.primary };
                        col = lerp3(col, lc, a * 0.92);
                    }
                }

                // Luminous core jewel
                if r < 14.0 {
                    let t = (1.0 - r / 14.0).clamp(0.0, 1.0);
                    col = lerp3(col, pal.secondary, t * 0.95);
                }
            }

            // Layer B: 4 concentric RS(48, 32) ECC astrolabe tile rings (`r = 160..234`)
            let tile_step = std::f32::consts::TAU / (TILES_PER_RING as f32);
            for (ring_i, &(r0, r1)) in RING_RADII.iter().enumerate() {
                if r >= r0 - 2.0 && r <= r1 + 2.0 {
                    // Clean dark track trough for contrast isolation
                    col = pal.tile_off;
                    if r >= r0 && r <= r1 {
                        let tile_pos = ang / tile_step;
                        let tile_idx = (tile_pos.floor() as usize) % TILES_PER_RING;
                        let frac = tile_pos - tile_pos.floor();
                        let bit_idx = ring_i * TILES_PER_RING + tile_idx;
                        let byte_v = cw[bit_idx >> 3];
                        let bit_on = ((byte_v >> (7 - (bit_idx & 7))) & 1) == 1;
                        // Small 6% angular margin between tiles for crisp geometric aesthetic
                        // while leaving > 88% solid center area for rock-solid JPEG Q75 decoding
                        if bit_on && frac > 0.06 && frac < 0.94 {
                            col = pal.tile_on;
                        }
                    }
                }
            }

            // Outer capability-tier halo ring (`r = 242..249`)
            if r >= 241.0 && r <= 250.0 {
                let d = (r - 245.5).abs();
                let a = (1.0 - (d / 4.5).min(1.0)).powf(0.7);
                col = lerp3(col, pal.halo, a * 0.95);
            }

            let base = (y * SIGIL_DIM + x) * 3;
            rgb[base] = col[0].round().clamp(0.0, 255.0) as u8;
            rgb[base + 1] = col[1].round().clamp(0.0, 255.0) as u8;
            rgb[base + 2] = col[2].round().clamp(0.0, 255.0) as u8;
        }
    }
    rgb
}

/// Recover the exact `32`-byte `content_sha256` directly from the visual geometric ECC ring of
/// ANY decoded `512 × 512` RGB image (including lossy JPEG Q75 recompressed copies where ALL
/// PNG chunks have been stripped!). Returns `(hash32, rs_corrected_bytes)`.
pub fn decode_sigil_visual_hash_rgb(rgb: &[u8], width: usize, height: usize) -> Result<([u8; 32], usize), String> {
    if width == 0 || height == 0 || rgb.len() != width * height * 3 {
        return Err(format!(
            "invalid RGB buffer: {} bytes for {width}x{height}",
            rgb.len()
        ));
    }
    let scale_x = (width as f32) / (SIGIL_DIM as f32);
    let scale_y = (height as f32) / (SIGIL_DIM as f32);
    let cx = (width as f32) * 0.5;
    let cy = (height as f32) * 0.5;
    let tile_step = std::f32::consts::TAU / (TILES_PER_RING as f32);

    let mut lumas = [0.0f32; 384];
    let mut min_l = f32::MAX;
    let mut max_l = f32::MIN;

    for (ring_i, &(r0, r1)) in RING_RADII.iter().enumerate() {
        let r_mid = 0.5 * (r0 + r1);
        for tile_idx in 0..TILES_PER_RING {
            let ang_mid = ((tile_idx as f32) + 0.5) * tile_step;
            // Average a 3x3 sample patch in the interior of each tile for maximum noise/JPEG immunity
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for dr in [-3.0f32, 0.0, 3.0] {
                for da in [-0.22f32, 0.0, 0.22] {
                    let r = r_mid + dr;
                    let a = ang_mid + da * tile_step;
                    let px = (cx + r * a.cos() * scale_x).round() as isize;
                    let py = (cy + r * a.sin() * scale_y).round() as isize;
                    if px >= 0 && py >= 0 && (px as usize) < width && (py as usize) < height {
                        let off = ((py as usize) * width + (px as usize)) * 3;
                        let lum = 0.299 * (rgb[off] as f32)
                            + 0.587 * (rgb[off + 1] as f32)
                            + 0.114 * (rgb[off + 2] as f32);
                        sum += lum;
                        cnt += 1;
                    }
                }
            }
            let avg = if cnt > 0 { sum / (cnt as f32) } else { 0.0 };
            let bit_idx = ring_i * TILES_PER_RING + tile_idx;
            lumas[bit_idx] = avg;
            min_l = min_l.min(avg);
            max_l = max_l.max(avg);
        }
    }

    let thresh = 0.5 * (min_l + max_l);
    let mut cw = [0u8; 48];
    for (bit_idx, &lum) in lumas.iter().enumerate() {
        if lum >= thresh {
            cw[bit_idx >> 3] |= 1u8 << (7 - (bit_idx & 7));
        }
    }
    rs48_32_decode(&cw)
}

/// Deliberately invert all pixels belonging to the specified codeword byte indices (`0..48`) inside
/// the 4 concentric `RS(48,32)` visual rings of an RGB image buffer. Used to empirically prove that
/// `decode_sigil_visual_hash_rgb` actively repairs corrupted bytes (`rs_corrected >= k`).
pub fn corrupt_sigil_ring_bytes_rgb(rgb: &mut [u8], dim: usize, byte_indices: &[usize]) {
    let cx = (dim as f32) * 0.5;
    let cy = (dim as f32) * 0.5;
    let scale = (dim as f32) / (SIGIL_DIM as f32);
    let tile_step = std::f32::consts::TAU / (TILES_PER_RING as f32);

    for y in 0..dim {
        for x in 0..dim {
            let fx = x as f32 + 0.5;
            let fy = y as f32 + 0.5;
            let dx = fx - cx;
            let dy = fy - cy;
            let r = (dx * dx + dy * dy).sqrt() / scale;
            let mut ang = dy.atan2(dx);
            if ang < 0.0 {
                ang += std::f32::consts::TAU;
            }
            for (ring_i, &(r0, r1)) in RING_RADII.iter().enumerate() {
                if r >= r0 && r <= r1 {
                    let tile_idx = ((ang / tile_step).floor() as usize) % TILES_PER_RING;
                    let bit_idx = ring_i * TILES_PER_RING + tile_idx;
                    let byte_idx = bit_idx >> 3;
                    if byte_indices.contains(&byte_idx) {
                        let off = (y * dim + x) * 3;
                        rgb[off] = 255u8.saturating_sub(rgb[off]);
                        rgb[off + 1] = 255u8.saturating_sub(rgb[off + 1]);
                        rgb[off + 2] = 255u8.saturating_sub(rgb[off + 2]);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Pure-Rust PNG Encoder & Decoder (CRC32 + Bounded Zlib Deflate/Inflate + `aSKl`)
// ============================================================================

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            let mask = (c & 1).wrapping_neg();
            c = (c >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in data {
        s1 = (s1 + (b as u32)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

/// Pure-Rust zlib fixed-Huffman LZ77 encoder (compact, valid RFC 1950 + RFC 1951 stream).
pub fn zlib_compress(input: &[u8]) -> Vec<u8> {
    struct BitWriter {
        bytes: Vec<u8>,
        cur: u32,
        nbits: u32,
    }
    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                nbits: 0,
            }
        }
        #[inline]
        fn push_bits(&mut self, val: u32, count: u32) {
            self.cur |= val << self.nbits;
            self.nbits += count;
            while self.nbits >= 8 {
                self.bytes.push((self.cur & 0xFF) as u8);
                self.cur >>= 8;
                self.nbits -= 8;
            }
        }
        #[inline]
        fn push_rev_bits(&mut self, val: u32, count: u32) {
            let mut r = 0u32;
            for i in 0..count {
                if (val >> (count - 1 - i)) & 1 != 0 {
                    r |= 1 << i;
                }
            }
            self.push_bits(r, count);
        }
        fn push_lit(&mut self, sym: u16) {
            if sym <= 143 {
                self.push_rev_bits(0x30 + sym as u32, 8);
            } else if sym <= 255 {
                self.push_rev_bits(0x190 + (sym as u32 - 144), 9);
            } else if sym <= 279 {
                self.push_rev_bits(sym as u32 - 256, 7);
            } else {
                self.push_rev_bits(0xC0 + (sym as u32 - 280), 8);
            }
        }
        fn push_len_dist(&mut self, len: usize, dist: usize) {
            const LEN_BASE: [usize; 29] = [
                3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83,
                99, 115, 131, 163, 195, 227, 258,
            ];
            const LEN_EX: [u32; 29] = [
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5,
                0,
            ];
            const DIST_BASE: [usize; 30] = [
                1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
                1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
            ];
            const DIST_EX: [u32; 30] = [
                0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
                12, 12, 13, 13,
            ];
            let mut li = 28usize;
            for k in 0..28 {
                if len < LEN_BASE[k + 1] {
                    li = k;
                    break;
                }
            }
            self.push_lit(257 + li as u16);
            if LEN_EX[li] > 0 {
                self.push_bits((len - LEN_BASE[li]) as u32, LEN_EX[li]);
            }
            let mut di = 29usize;
            for k in 0..29 {
                if dist < DIST_BASE[k + 1] {
                    di = k;
                    break;
                }
            }
            self.push_rev_bits(di as u32, 5);
            if DIST_EX[di] > 0 {
                self.push_bits((dist - DIST_BASE[di]) as u32, DIST_EX[di]);
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.nbits > 0 {
                self.bytes.push((self.cur & 0xFF) as u8);
            }
            self.bytes
        }
    }

    let mut bw = BitWriter::new();
    // Single final fixed-Huffman block: BFINAL=1, BTYPE=01
    bw.push_bits(1, 1);
    bw.push_bits(1, 2);

    const HASH_SZ: usize = 1 << 14;
    let mut head = vec![u32::MAX; HASH_SZ];
    let n = input.len();
    let mut i = 0usize;
    while i < n {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if i + 3 <= n {
            let h = (((input[i] as usize) << 8)
                ^ ((input[i + 1] as usize) << 4)
                ^ (input[i + 2] as usize))
                & (HASH_SZ - 1);
            let prev = head[h];
            head[h] = i as u32;
            if prev != u32::MAX {
                let p = prev as usize;
                let dist = i - p;
                if dist <= 32768 {
                    let max_l = (n - i).min(258);
                    let mut l = 0usize;
                    while l < max_l && input[p + l] == input[i + l] {
                        l += 1;
                    }
                    if l >= 3 {
                        best_len = l;
                        best_dist = dist;
                    }
                }
            }
        }
        if best_len >= 3 {
            bw.push_len_dist(best_len, best_dist);
            i += best_len;
        } else {
            bw.push_lit(input[i] as u16);
            i += 1;
        }
    }
    bw.push_lit(256); // End of block
    let deflate = bw.finish();

    let mut out = Vec::with_capacity(deflate.len() + 6);
    out.push(0x78);
    out.push(0x01);
    out.extend_from_slice(&deflate);
    out.extend_from_slice(&adler32(input).to_be_bytes());
    out
}

/// Pure-Rust bounded RFC 1950 + RFC 1951 zlib decompressor supporting stored (BTYPE=00), fixed
/// Huffman (BTYPE=01), and dynamic Huffman (BTYPE=10) blocks. Aborts immediately with
/// `DecompressionLimitExceeded` if output would exceed `max_bytes` (decompression-bomb guard).
pub fn zlib_decompress_bounded(input: &[u8], max_bytes: usize) -> Result<Vec<u8>, String> {
    if input.len() < 6 {
        return Err("SigilIntegrityError: truncated zlib stream".into());
    }
    let cmf = input[0];
    let flg = input[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) << 8 | flg as u16) % 31) != 0 {
        return Err("SigilIntegrityError: invalid zlib header".into());
    }
    if (flg & 0x20) != 0 {
        return Err("SigilIntegrityError: preset zlib dictionary unsupported".into());
    }
    let data = &input[2..input.len() - 4];
    let expected_adler = u32::from_be_bytes(input[input.len() - 4..].try_into().unwrap());

    struct BitReader<'a> {
        data: &'a [u8],
        byte_pos: usize,
        bit_buf: u32,
        bit_cnt: u32,
    }
    impl<'a> BitReader<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self {
                data,
                byte_pos: 0,
                bit_buf: 0,
                bit_cnt: 0,
            }
        }
        fn fill(&mut self, need: u32) -> Result<(), String> {
            while self.bit_cnt < need {
                if self.byte_pos >= self.data.len() {
                    return Err("SigilIntegrityError: unexpected EOF in deflate stream".into());
                }
                self.bit_buf |= (self.data[self.byte_pos] as u32) << self.bit_cnt;
                self.byte_pos += 1;
                self.bit_cnt += 8;
            }
            Ok(())
        }
        fn read_bits(&mut self, n: u32) -> Result<u32, String> {
            if n == 0 {
                return Ok(0);
            }
            self.fill(n)?;
            let v = self.bit_buf & ((1u32 << n) - 1);
            self.bit_buf >>= n;
            self.bit_cnt -= n;
            Ok(v)
        }
        fn align_byte(&mut self) {
            let rem = self.bit_cnt & 7;
            if rem > 0 {
                self.bit_buf >>= rem;
                self.bit_cnt -= rem;
            }
        }
        fn read_u16_le(&mut self) -> Result<u16, String> {
            self.align_byte();
            let lo = self.read_bits(8)? as u16;
            let hi = self.read_bits(8)? as u16;
            Ok(lo | (hi << 8))
        }
    }

    struct HuffTree {
        counts: [u16; 16],
        symbols: Vec<u16>,
    }
    impl HuffTree {
        fn build(lengths: &[u8]) -> Result<Self, String> {
            let mut counts = [0u16; 16];
            for &l in lengths {
                if l as usize >= 16 {
                    return Err("SigilIntegrityError: invalid Huffman code length".into());
                }
                if l > 0 {
                    counts[l as usize] += 1;
                }
            }
            let mut offsets = [0usize; 16];
            let mut total = 0usize;
            for bits in 1..16 {
                offsets[bits] = total;
                total += counts[bits] as usize;
            }
            let mut symbols = vec![0u16; total];
            for (sym, &l) in lengths.iter().enumerate() {
                if l > 0 {
                    symbols[offsets[l as usize]] = sym as u16;
                    offsets[l as usize] += 1;
                }
            }
            Ok(Self { counts, symbols })
        }
        fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
            let mut code: i32 = 0;
            let mut first: i32 = 0;
            let mut index: usize = 0;
            for len in 1..16 {
                code |= br.read_bits(1)? as i32;
                let count = self.counts[len] as i32;
                if code - count < first {
                    return Ok(self.symbols[index + (code - first) as usize]);
                }
                index += count as usize;
                first = (first + count) << 1;
                code <<= 1;
            }
            Err("SigilIntegrityError: invalid Huffman code in deflate stream".into())
        }
    }

    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EX: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EX: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    let mut br = BitReader::new(data);
    let mut out = Vec::with_capacity(input.len().min(max_bytes));

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_u16_le()? as usize;
                let nlen = br.read_u16_le()? as usize;
                if (len ^ 0xFFFF) != nlen {
                    return Err("SigilIntegrityError: stored block length complement mismatch".into());
                }
                if out.len().saturating_add(len) > max_bytes {
                    return Err(format!(
                        "DecompressionLimitExceeded: aSKl payload exceeds {max_bytes} B cap"
                    ));
                }
                for _ in 0..len {
                    out.push(br.read_bits(8)? as u8);
                }
            }
            1 | 2 => {
                let (lit_tree, dist_tree) = if btype == 1 {
                    let mut lit_lens = [0u8; 288];
                    for i in 0..=143 {
                        lit_lens[i] = 8;
                    }
                    for i in 144..=255 {
                        lit_lens[i] = 9;
                    }
                    for i in 256..=279 {
                        lit_lens[i] = 7;
                    }
                    for i in 280..=287 {
                        lit_lens[i] = 8;
                    }
                    let dist_lens = [5u8; 32];
                    (HuffTree::build(&lit_lens)?, HuffTree::build(&dist_lens)?)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    const CL_ORDER: [usize; 19] = [
                        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                    ];
                    let mut cl_lens = [0u8; 19];
                    for k in 0..hclen {
                        cl_lens[CL_ORDER[k]] = br.read_bits(3)? as u8;
                    }
                    let cl_tree = HuffTree::build(&cl_lens)?;
                    let mut all_lens = Vec::with_capacity(hlit + hdist);
                    while all_lens.len() < hlit + hdist {
                        let sym = cl_tree.decode(&mut br)?;
                        if sym < 16 {
                            all_lens.push(sym as u8);
                        } else if sym == 16 {
                            let rep = br.read_bits(2)? as usize + 3;
                            let prev = *all_lens
                                .last()
                                .ok_or("SigilIntegrityError: repeat code with no previous length")?;
                            for _ in 0..rep {
                                all_lens.push(prev);
                            }
                        } else if sym == 17 {
                            let rep = br.read_bits(3)? as usize + 3;
                            all_lens.resize(all_lens.len() + rep, 0);
                        } else if sym == 18 {
                            let rep = br.read_bits(7)? as usize + 11;
                            all_lens.resize(all_lens.len() + rep, 0);
                        } else {
                            return Err("SigilIntegrityError: invalid dynamic Huffman code".into());
                        }
                    }
                    if all_lens.len() > hlit + hdist {
                        return Err("SigilIntegrityError: dynamic Huffman table overflow".into());
                    }
                    (
                        HuffTree::build(&all_lens[..hlit])?,
                        HuffTree::build(&all_lens[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_tree.decode(&mut br)? as usize;
                    if sym < 256 {
                        if out.len() >= max_bytes {
                            return Err(format!(
                                "DecompressionLimitExceeded: aSKl payload exceeds {max_bytes} B cap"
                            ));
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = sym - 257;
                        let length = LEN_BASE[li] + br.read_bits(LEN_EX[li])? as usize;
                        let di = dist_tree.decode(&mut br)? as usize;
                        if di >= 30 {
                            return Err("SigilIntegrityError: invalid LZ77 distance code".into());
                        }
                        let dist = DIST_BASE[di] + br.read_bits(DIST_EX[di])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("SigilIntegrityError: LZ77 distance out of bounds".into());
                        }
                        if out.len().saturating_add(length) > max_bytes {
                            return Err(format!(
                                "DecompressionLimitExceeded: aSKl payload exceeds {max_bytes} B cap"
                            ));
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        return Err("SigilIntegrityError: invalid literal/length symbol".into());
                    }
                }
            }
            _ => return Err("SigilIntegrityError: reserved deflate block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }

    let actual_adler = adler32(&out);
    if actual_adler != expected_adler {
        return Err(format!(
            "SigilIntegrityError: zlib Adler-32 mismatch (expected {expected_adler:#010x}, got {actual_adler:#010x})"
        ));
    }
    Ok(out)
}

fn decode_crcb_chunk_payload(raw_chunk: &[u8]) -> Result<Vec<u8>, String> {
    if raw_chunk.len() > MAX_CAPSULE_DECOMPRESSED_BYTES {
        return Err(format!(
            "DecompressionLimitExceeded: raw aSKl chunk {} B exceeds {} B cap",
            raw_chunk.len(),
            MAX_CAPSULE_DECOMPRESSED_BYTES
        ));
    }
    if raw_chunk.len() > 4 && raw_chunk[..4] == CRCB_ZLIB_MAGIC {
        zlib_decompress_bounded(&raw_chunk[4..], MAX_CAPSULE_DECOMPRESSED_BYTES)
    } else if raw_chunk.len() >= 6 && raw_chunk[0] == 0x78 {
        zlib_decompress_bounded(raw_chunk, MAX_CAPSULE_DECOMPRESSED_BYTES)
    } else {
        Ok(raw_chunk.to_vec())
    }
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let c = crc32(&out[start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

/// Build a synthetic valid PNG carrying a custom raw `aSKl` chunk payload (used in negative tests
/// such as PNG `aSKl` decompression-bomb verification).
pub fn build_png_with_custom_crcb(crcb_data: &[u8]) -> Vec<u8> {
    let mut png = Vec::with_capacity(crcb_data.len() + 128);
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&1u32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&1u32.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2;
    push_png_chunk(&mut png, *b"IHDR", &ihdr);
    push_png_chunk(&mut png, SIGIL_CHUNK_TYPE, crcb_data);
    let idat = zlib_compress(&[0u8, 0, 0, 0]);
    push_png_chunk(&mut png, *b"IDAT", &idat);
    push_png_chunk(&mut png, *b"IEND", &[]);
    png
}

/// Encode a raw `width × height` RGB8 (`3` bytes/pixel) framebuffer into a standard non-interlaced
/// PNG byte buffer using pure-Rust `Sub` scanline filtering + `zlib_compress` (`0` C libraries).
pub fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || width > 2048 || height > 2048 {
        return Err(format!("invalid PNG dimensions {width}x{height}"));
    }
    let w = width as usize;
    let h = height as usize;
    let expected = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| "PNG dimension overflow".to_string())?;
    if rgb.len() != expected {
        return Err(format!(
            "RGB byte length {} != expected {} ({width}x{height}x3)",
            rgb.len(),
            expected
        ));
    }
    let row_bytes = w * 3;
    let mut raw = Vec::with_capacity(h * (row_bytes + 1));
    for y in 0..h {
        raw.push(1u8); // Sub filter
        let row = &rgb[y * row_bytes..(y + 1) * row_bytes];
        for x in 0..row_bytes {
            let left = if x >= 3 { row[x - 3] } else { 0 };
            raw.push(row[x].wrapping_sub(left));
        }
    }
    let idat = zlib_compress(&raw);
    let mut png = Vec::with_capacity(idat.len() + 64);
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2; // RGB
    push_png_chunk(&mut png, *b"IHDR", &ihdr);
    push_png_chunk(&mut png, *b"IDAT", &idat);
    push_png_chunk(&mut png, *b"IEND", &[]);
    Ok(png)
}

/// Encode an ML-DSA-65-signed `CapabilityCapsule` into a `512 × 512` Living Sigil `.png` carrying:
/// - Layer A: zlib-compressed `aSKl` ancillary chunk (guarded by `MAX_CAPSULE_DECOMPRESSED_BYTES`),
/// - Layer B: `GF(2^8)` `RS(48, 32)` visual hash ring baked into the geometric artwork.
pub fn encode_sigil_png(capsule: &CapabilityCapsule) -> Result<Vec<u8>, String> {
    let hash32 = capsule.verify_signature()?;
    let rgb = render_sigil_rgb(&hash32, &capsule.capability_manifest);

    // PNG scanlines with Sub filter (type 1) for compact geometric compression
    let row_bytes = SIGIL_DIM * 3;
    let mut raw = Vec::with_capacity(SIGIL_DIM * (row_bytes + 1));
    for y in 0..SIGIL_DIM {
        raw.push(1u8); // Sub filter
        let row = &rgb[y * row_bytes..(y + 1) * row_bytes];
        for x in 0..row_bytes {
            let left = if x >= 3 { row[x - 3] } else { 0 };
            raw.push(row[x].wrapping_sub(left));
        }
    }
    let idat = zlib_compress(&raw);

    let mut png = Vec::with_capacity(idat.len() + 4096);
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(SIGIL_DIM as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(SIGIL_DIM as u32).to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB
    ihdr[10] = 0; // deflate
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // non-interlaced
    push_png_chunk(&mut png, *b"IHDR", &ihdr);

    // Layer A: `aSKl` ancillary chunk containing `"ZLIB"` + zlib-compressed CapabilityCapsule JSON
    let cap_bytes = capsule.to_json_bytes();
    let compressed = zlib_compress(&cap_bytes);
    let mut crcb_payload = Vec::with_capacity(4 + compressed.len());
    crcb_payload.extend_from_slice(&CRCB_ZLIB_MAGIC);
    crcb_payload.extend_from_slice(&compressed);
    push_png_chunk(&mut png, SIGIL_CHUNK_TYPE, &crcb_payload);

    push_png_chunk(&mut png, *b"IDAT", &idat);
    push_png_chunk(&mut png, *b"IEND", &[]);
    Ok(png)
}

/// Decode and cryptographically verify a Living Sigil `.png`'s embedded `aSKl` `CapabilityCapsule`.
/// Enforces `MAX_CAPSULE_DECOMPRESSED_BYTES` (`DecompressionLimitExceeded`), PNG CRC32, canonical
/// SHA-256, and strict ML-DSA-65 signature verification (`InvalidSignature`).
pub fn decode_sigil_png(png_bytes: &[u8]) -> Result<CapabilityCapsule, String> {
    if png_bytes.len() < 8 || png_bytes[0..8] != [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        return Err("SigilIntegrityError: invalid PNG signature".into());
    }
    let mut pos = 8usize;
    let mut found_capsule: Option<&[u8]> = None;
    while pos + 12 <= png_bytes.len() {
        let len = u32::from_be_bytes(png_bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype: [u8; 4] = png_bytes[pos + 4..pos + 8].try_into().unwrap();
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or("SigilIntegrityError: chunk length overflow")?;
        if data_end + 4 > png_bytes.len() {
            return Err("SigilIntegrityError: truncated PNG chunk".into());
        }
        let stored_crc = u32::from_be_bytes(png_bytes[data_end..data_end + 4].try_into().unwrap());
        let actual_crc = crc32(&png_bytes[pos + 4..data_end]);
        if stored_crc != actual_crc {
            return Err(format!(
                "InvalidSignature: CRC32 mismatch in chunk {:?} (stored={stored_crc:#010x}, actual={actual_crc:#010x})",
                String::from_utf8_lossy(&ctype)
            ));
        }
        if ctype == SIGIL_CHUNK_TYPE {
            found_capsule = Some(&png_bytes[data_start..data_end]);
        }
        pos = data_end + 4;
        if ctype == *b"IEND" {
            break;
        }
    }
    let raw_chunk = found_capsule
        .ok_or_else(|| "SigilIntegrityError: PNG does not contain a aSKl capsule chunk".to_string())?;
    let json_bytes = decode_crcb_chunk_payload(raw_chunk)?;
    CapabilityCapsule::from_json_bytes(&json_bytes)
}

/// Pure-Rust bounded PNG decoder returning `(width, height, rgb8)` with transparent pixels
/// composited onto white (`255, 255, 255`). Supports 8-bit non-interlaced Grayscale (0),
/// RGB (2), Indexed Palette (3), Grayscale+Alpha (4), and RGBA (6).
pub fn decode_png_to_rgb(png_bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if png_bytes.len() < 8 || png_bytes[0..8] != [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        return Err("invalid PNG signature".into());
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();

    while pos + 12 <= png_bytes.len() {
        let len = u32::from_be_bytes(png_bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype: [u8; 4] = png_bytes[pos + 4..pos + 8].try_into().unwrap();
        let data_start = pos + 8;
        let data_end = data_start.checked_add(len).ok_or("PNG chunk overflow")?;
        if data_end + 4 > png_bytes.len() {
            return Err("truncated PNG chunk".into());
        }
        let data = &png_bytes[data_start..data_end];
        match &ctype {
            b"IHDR" => {
                if data.len() < 13 {
                    return Err("truncated IHDR".into());
                }
                width = u32::from_be_bytes(data[0..4].try_into().unwrap());
                height = u32::from_be_bytes(data[4..8].try_into().unwrap());
                bit_depth = data[8];
                color_type = data[9];
                interlace = data[12];
            }
            b"PLTE" => {
                for ch in data.chunks_exact(3) {
                    palette.push([ch[0], ch[1], ch[2]]);
                }
            }
            b"tRNS" => {
                trns.extend_from_slice(data);
            }
            b"IDAT" => {
                idat.extend_from_slice(data);
            }
            b"IEND" => break,
            _ => {}
        }
        pos = data_end + 4;
    }

    if width == 0 || height == 0 || width > 8192 || height > 8192 {
        return Err(format!("unsupported PNG dimensions {width}x{height}"));
    }
    if bit_depth != 8 || interlace != 0 {
        return Err(format!(
            "unsupported PNG format (bit_depth={bit_depth}, interlace={interlace})"
        ));
    }
    let bpp = match color_type {
        0 => 1usize, // Gray
        2 => 3usize, // RGB
        3 => 1usize, // Palette
        4 => 2usize, // Gray+Alpha
        6 => 4usize, // RGBA
        other => return Err(format!("unsupported PNG color_type={other}")),
    };
    let stride = (width as usize) * bpp;
    let expected = (stride + 1)
        .checked_mul(height as usize)
        .ok_or("PNG size overflow")?;
    let raw = zlib_decompress_bounded(&idat, expected.max(64 * 1024 * 1024))?;
    if raw.len() < expected {
        return Err(format!("PNG IDAT too short: {} < {expected}", raw.len()));
    }

    let paeth = |a: u8, b: u8, c: u8| -> u8 {
        let a = a as i32;
        let b = b as i32;
        let c = c as i32;
        let p = a + b - c;
        let pa = (p - a).abs();
        let pb = (p - b).abs();
        let pc = (p - c).abs();
        if pa <= pb && pa <= pc {
            a as u8
        } else if pb <= pc {
            b as u8
        } else {
            c as u8
        }
    };

    let mut prev = vec![0u8; stride];
    let mut cur = vec![0u8; stride];
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);

    for y in 0..height as usize {
        let row = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        let ftype = row[0];
        let src = &row[1..];
        for x in 0..stride {
            let a = if x >= bpp { cur[x - bpp] } else { 0 };
            let b = prev[x];
            let c = if x >= bpp { prev[x - bpp] } else { 0 };
            cur[x] = match ftype {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add((((a as u16) + (b as u16)) >> 1) as u8),
                4 => src[x].wrapping_add(paeth(a, b, c)),
                other => return Err(format!("invalid PNG filter type {other}")),
            };
        }
        match color_type {
            0 => {
                for &g in &cur {
                    rgb.extend_from_slice(&[g, g, g]);
                }
            }
            2 => rgb.extend_from_slice(&cur),
            3 => {
                for &idx in &cur {
                    let [r, g, b] = palette.get(idx as usize).copied().unwrap_or([0, 0, 0]);
                    let a = trns.get(idx as usize).copied().unwrap_or(255) as u16;
                    let blend = |ch: u8| -> u8 { ((ch as u16 * a + 255 * (255 - a) + 127) / 255) as u8 };
                    rgb.extend_from_slice(&[blend(r), blend(g), blend(b)]);
                }
            }
            4 => {
                for px in cur.chunks_exact(2) {
                    let g = px[0] as u16;
                    let a = px[1] as u16;
                    let v = ((g * a + 255 * (255 - a) + 127) / 255) as u8;
                    rgb.extend_from_slice(&[v, v, v]);
                }
            }
            6 => {
                for px in cur.chunks_exact(4) {
                    let a = px[3] as u16;
                    let blend = |ch: u8| -> u8 { ((ch as u16 * a + 255 * (255 - a) + 127) / 255) as u8 };
                    rgb.extend_from_slice(&[blend(px[0]), blend(px[1]), blend(px[2])]);
                }
            }
            _ => unreachable!(),
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok((width, height, rgb))
}

#[derive(Debug, Clone)]
pub struct PngChunkSummary {
    pub chunk_type: String,
    pub byte_len: usize,
    pub crc_ok: bool,
}

#[derive(Debug, Clone)]
pub struct HtmlCspAudit {
    pub byte_len: usize,
    pub has_strict_csp: bool,
    pub forbidden_patterns: Vec<String>,
}

/// Explicit per-check verification breakdown (replaces overbroad `"SAFE"` label).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SigilChecks {
    pub integrity_hash_ok: bool,
    pub signature_valid: bool,
    pub author_trusted: bool,
    pub binary_imports_allowed: bool,
    pub csp_strict: bool,
    pub resource_envelope_declared: bool,
}

impl SigilChecks {
    pub fn all_passed(&self) -> bool {
        self.integrity_hash_ok
            && self.signature_valid
            && self.author_trusted
            && self.binary_imports_allowed
            && self.csp_strict
            && self.resource_envelope_declared
    }
}

#[derive(Debug, Clone)]
pub struct SigilStaticReport {
    pub allowed_to_wake: bool,
    pub status: String, // "ALLOWED" | "UntrustedAuthor" | "InvalidSignature" | "ManifestMismatch"
    pub checks: SigilChecks,
    pub author_public_key: String,
    pub author_label: Option<String>,
    pub violations: Vec<String>,
    pub png_bytes: usize,
    pub png_chunks: Vec<PngChunkSummary>,
    pub capsule: CapabilityCapsule,
    pub wasm_inspection: Option<crate::sandbox::WasmStaticInspection>,
    pub html_audit: HtmlCspAudit,
}

impl SigilStaticReport {
    pub fn to_json(&self) -> Value {
        let chunks: Vec<Value> = self
            .png_chunks
            .iter()
            .map(|c| {
                json!({
                    "type": c.chunk_type,
                    "bytes": c.byte_len,
                    "crc_ok": c.crc_ok,
                })
            })
            .collect();
        let wasm_j = match &self.wasm_inspection {
            Some(w) => json!({
                "present": true,
                "kind": w.kind,
                "bytes": w.byte_len,
                "sha256": w.sha256,
                "imports": w.imports,
                "exports": w.exports,
                "network_imports": w.network_imports,
                "filesystem_imports": w.filesystem_imports,
            }),
            None => json!({
                "present": false,
                "imports": [],
                "exports": [],
                "network_imports": [],
                "filesystem_imports": [],
            }),
        };
        let m = &self.capsule.capability_manifest;
        json!({
            "allowed_to_wake": self.allowed_to_wake,
            "status": self.status,
            "checks": {
                "integrity_hash_ok": self.checks.integrity_hash_ok,
                "signature_valid": self.checks.signature_valid,
                "author_trusted": self.checks.author_trusted,
                "binary_imports_allowed": self.checks.binary_imports_allowed,
                "csp_strict": self.checks.csp_strict,
                "resource_envelope_declared": self.checks.resource_envelope_declared,
            },
            "violations": self.violations,
            "executed_instructions": 0,
            "png": {
                "total_bytes": self.png_bytes,
                "chunks": chunks,
            },
            "signature": {
                "content_sha256": self.capsule.content_sha256,
                "scheme": self.capsule.signature_scheme,
                "author_public_key": self.author_public_key,
                "author_label": self.author_label,
                "signature_hex_prefix": &self.capsule.signature_hex[..16.min(self.capsule.signature_hex.len())],
                "signature_valid": self.checks.signature_valid,
                "author_trusted": self.checks.author_trusted,
            },
            "metadata": {
                "version": self.capsule.version,
                "title": self.capsule.title,
                "summary": self.capsule.summary,
            },
            "capability_manifest": {
                "network": m.network,
                "fs": m.fs,
                "tier": m.tier,
                "wasm_sha256": m.wasm_sha256,
                "compute_envelope": {
                    "max_fuel": m.compute_envelope.max_fuel,
                    "max_memory_mib": m.compute_envelope.max_memory_mib,
                    "max_wall_ms": m.compute_envelope.max_wall_ms,
                    "llm_calls": m.compute_envelope.llm_calls,
                },
            },
            "wasm_binary": wasm_j,
            "canonical_ledger": self.capsule.canonical_ledger,
            "html_bundle": {
                "bytes": self.html_audit.byte_len,
                "has_strict_csp": self.html_audit.has_strict_csp,
                "forbidden_patterns": self.html_audit.forbidden_patterns,
            },
        })
    }
}

/// Statically inspect a Living Sigil `.png` BEFORE executing a single Wasm or HTML instruction:
/// audits PNG chunks & CRC32, bounded `aSKl` decompression (`<= 4 MiB`), ML-DSA-65 signature,
/// explicit `TrustedKeyStore` membership (`author_trusted`), declared `ComputeEnvelope`, actual
/// embedded WASIp2 binary imports/exports via Wasmtime, Canonical Replay Ledger, and strict HTML
/// CSP (`default-src 'none'`, `form-action 'none'`, `base-uri 'none'`).
pub fn inspect_sigil_png_static(
    png_bytes: &[u8],
    sandbox: &crate::sandbox::Wasip2Sandbox,
    trust_store: &TrustedKeyStore,
) -> Result<SigilStaticReport, String> {
    if png_bytes.len() < 8 || png_bytes[0..8] != [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        return Err("SigilIntegrityError: invalid PNG signature".into());
    }
    let mut pos = 8usize;
    let mut png_chunks = Vec::new();
    let mut found_capsule: Option<&[u8]> = None;
    while pos + 12 <= png_bytes.len() {
        let len = u32::from_be_bytes(png_bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype: [u8; 4] = png_bytes[pos + 4..pos + 8].try_into().unwrap();
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or("SigilIntegrityError: chunk length overflow")?;
        if data_end + 4 > png_bytes.len() {
            return Err("SigilIntegrityError: truncated PNG chunk".into());
        }
        let stored_crc = u32::from_be_bytes(png_bytes[data_end..data_end + 4].try_into().unwrap());
        let actual_crc = crc32(&png_bytes[pos + 4..data_end]);
        let crc_ok = stored_crc == actual_crc;
        png_chunks.push(PngChunkSummary {
            chunk_type: String::from_utf8_lossy(&ctype).to_string(),
            byte_len: len,
            crc_ok,
        });
        if !crc_ok {
            return Err(format!(
                "InvalidSignature: CRC32 mismatch in chunk {:?}",
                String::from_utf8_lossy(&ctype)
            ));
        }
        if ctype == SIGIL_CHUNK_TYPE {
            found_capsule = Some(&png_bytes[data_start..data_end]);
        }
        pos = data_end + 4;
        if ctype == *b"IEND" {
            break;
        }
    }
    let raw_chunk = found_capsule
        .ok_or_else(|| "SigilIntegrityError: PNG does not contain a aSKl capsule chunk".to_string())?;
    let json_bytes = decode_crcb_chunk_payload(raw_chunk)?;
    let capsule = CapabilityCapsule::parse_json_unchecked(&json_bytes)?;

    let mut violations = Vec::new();
    let integrity_hash_ok = match capsule.verify_hash() {
        Ok(_) => true,
        Err(e) => {
            violations.push(e);
            false
        }
    };
    let signature_valid = match capsule.verify_signature() {
        Ok(_) => true,
        Err(e) => {
            if integrity_hash_ok {
                violations.push(e);
            }
            false
        }
    };
    let author_label = trust_store
        .label_for(&capsule.author_public_key)
        .map(ToString::to_string);
    let author_trusted = trust_store.is_trusted(&capsule.author_public_key);
    if !author_trusted {
        violations.push(format!(
            "UntrustedAuthor: ML-DSA-65 author key '{}' is not in TrustedKeyStore",
            capsule.author_public_key
        ));
    }

    let manifest = &capsule.capability_manifest;
    let resource_envelope_declared = manifest.compute_envelope.is_valid_bounded();
    if !resource_envelope_declared {
        violations.push(format!(
            "ManifestMismatch: invalid or unbounded compute_envelope {:?}",
            manifest.compute_envelope
        ));
    }

    // Static WASIp2 / core Wasm binary inspection (0 instructions executed!)
    let mut binary_imports_allowed = true;
    let wasm_inspection = if let Some(ref wb) = capsule.wasm_bytes {
        match sandbox.inspect_binary_imports_exports(wb) {
            Ok(insp) => {
                if let Some(ref declared_sha) = manifest.wasm_sha256 {
                    if declared_sha != &insp.sha256 {
                        binary_imports_allowed = false;
                        violations.push(format!(
                            "ManifestMismatch: declared wasm_sha256 ({declared_sha}) does not match embedded Wasm binary sha256 ({})",
                            insp.sha256
                        ));
                    }
                }
                if manifest.network == "none" && !insp.network_imports.is_empty() {
                    binary_imports_allowed = false;
                    violations.push(format!(
                        "ManifestMismatch: manifest claims network=\"none\" but embedded Wasm imports forbidden network interfaces: {:?}",
                        insp.network_imports
                    ));
                }
                if manifest.fs == "none" && !insp.filesystem_imports.is_empty() {
                    binary_imports_allowed = false;
                    violations.push(format!(
                        "ManifestMismatch: manifest claims fs=\"none\" but embedded Wasm imports forbidden filesystem interfaces: {:?}",
                        insp.filesystem_imports
                    ));
                }
                Some(insp)
            }
            Err(e) => {
                binary_imports_allowed = false;
                violations.push(e);
                None
            }
        }
    } else {
        None
    };

    // Static CSP-locked HTML bundle audit (closes form submission & base-uri exfiltration!)
    let html_lc = capsule.html_app.to_ascii_lowercase();
    let has_strict_csp = html_lc.contains("content-security-policy")
        && html_lc.contains("default-src 'none'")
        && html_lc.contains("form-action 'none'")
        && html_lc.contains("base-uri 'none'");
    let mut forbidden_patterns = Vec::new();
    if manifest.network == "none" {
        if !has_strict_csp {
            forbidden_patterns.push(
                "missing strict CSP (requires default-src 'none'; form-action 'none'; base-uri 'none')"
                    .to_string(),
            );
        }
        for pat in [
            "fetch(",
            "xmlhttprequest",
            "new websocket(",
            "<script src=",
            "navigator.sendbeacon",
            "window.open(",
            "location.href",
            "location.assign(",
        ] {
            if html_lc.contains(pat) {
                forbidden_patterns.push(format!("forbidden HTML egress primitive '{pat}'"));
            }
        }
    }
    let csp_strict = forbidden_patterns.is_empty() && has_strict_csp;
    if !forbidden_patterns.is_empty() {
        violations.push(format!(
            "ManifestMismatch: HTML bundle violates strict zero-network policy: {:?}",
            forbidden_patterns
        ));
    }

    let checks = SigilChecks {
        integrity_hash_ok,
        signature_valid,
        author_trusted,
        binary_imports_allowed,
        csp_strict,
        resource_envelope_declared,
    };
    let allowed_to_wake = checks.all_passed() && violations.is_empty();
    let status = if allowed_to_wake {
        "ALLOWED".to_string()
    } else if !integrity_hash_ok || !signature_valid {
        "InvalidSignature".to_string()
    } else if !author_trusted {
        "UntrustedAuthor".to_string()
    } else {
        "ManifestMismatch".to_string()
    };

    let author_public_key = capsule.author_public_key.clone();
    let html_byte_len = capsule.html_app.len();
    Ok(SigilStaticReport {
        allowed_to_wake,
        status,
        checks,
        author_public_key,
        author_label,
        violations,
        png_bytes: png_bytes.len(),
        png_chunks,
        capsule,
        wasm_inspection,
        html_audit: HtmlCspAudit {
            byte_len: html_byte_len,
            has_strict_csp,
            forbidden_patterns,
        },
    })
}

// ============================================================================
// Pure-Rust Standard ISO/IEC 18004 QR Code SVG Generator (Versions 1–6, ECC-M)
// ============================================================================

struct QrVersionSpec {
    size: usize,
    data_cw: usize,
    ec_cw_per_block: usize,
    blocks: usize,
    align_pos: usize,
}

const QR_SPECS_M: [QrVersionSpec; 6] = [
    QrVersionSpec { size: 21, data_cw: 16, ec_cw_per_block: 10, blocks: 1, align_pos: 0 },
    QrVersionSpec { size: 25, data_cw: 28, ec_cw_per_block: 16, blocks: 1, align_pos: 18 },
    QrVersionSpec { size: 29, data_cw: 44, ec_cw_per_block: 26, blocks: 1, align_pos: 22 },
    QrVersionSpec { size: 33, data_cw: 64, ec_cw_per_block: 18, blocks: 2, align_pos: 26 },
    QrVersionSpec { size: 37, data_cw: 86, ec_cw_per_block: 24, blocks: 2, align_pos: 30 },
    QrVersionSpec { size: 41, data_cw: 108, ec_cw_per_block: 16, blocks: 4, align_pos: 34 },
];

/// Generate a crisp standalone ISO/IEC 18004 QR Code SVG (ECC Level M, Byte mode) for standard
/// browser fallback links (supports URLs up to 106 bytes, e.g. `http://127.0.0.1:18790/share/<sha256>`).
pub fn generate_qr_svg(url: &str) -> String {
    let bytes = url.as_bytes();
    let spec = QR_SPECS_M
        .iter()
        .find(|s| bytes.len() + 2 <= s.data_cw)
        .unwrap_or(&QR_SPECS_M[5]);
    let take_len = bytes.len().min(spec.data_cw - 2);
    let data = &bytes[..take_len];

    // 1. Build Byte-mode bit stream: mode(0100) + len(8 bits) + data + terminator + pad bytes
    let mut bits = Vec::with_capacity(spec.data_cw * 8);
    let push_b = |buf: &mut Vec<bool>, v: u32, n: usize| {
        for i in (0..n).rev() {
            buf.push(((v >> i) & 1) != 0);
        }
    };
    push_b(&mut bits, 0b0100, 4);
    push_b(&mut bits, data.len() as u32, 8);
    for &b in data {
        push_b(&mut bits, b as u32, 8);
    }
    let cap_bits = spec.data_cw * 8;
    let term = (cap_bits - bits.len()).min(4);
    push_b(&mut bits, 0, term);
    while bits.len() % 8 != 0 {
        bits.push(false);
    }
    let mut cw = Vec::with_capacity(spec.data_cw);
    for ch in bits.chunks_exact(8) {
        let mut b = 0u8;
        for &bit in ch {
            b = (b << 1) | (bit as u8);
        }
        cw.push(b);
    }
    let mut pad_idx = 0usize;
    while cw.len() < spec.data_cw {
        cw.push(if pad_idx % 2 == 0 { 0xEC } else { 0x11 });
        pad_idx += 1;
    }

    // 2. Split into blocks, compute GF(2^8) RS ECC per block, and interleave
    let blk_data_len = spec.data_cw / spec.blocks;
    let mut data_blocks = Vec::with_capacity(spec.blocks);
    let mut ec_blocks = Vec::with_capacity(spec.blocks);
    for b in 0..spec.blocks {
        let slice = &cw[b * blk_data_len..(b + 1) * blk_data_len];
        let enc = GF.rs_encode(slice, spec.ec_cw_per_block);
        data_blocks.push(slice.to_vec());
        ec_blocks.push(enc[blk_data_len..].to_vec());
    }
    let mut final_cw = Vec::with_capacity(spec.data_cw + spec.blocks * spec.ec_cw_per_block);
    for i in 0..blk_data_len {
        for blk in &data_blocks {
            final_cw.push(blk[i]);
        }
    }
    for i in 0..spec.ec_cw_per_block {
        for blk in &ec_blocks {
            final_cw.push(blk[i]);
        }
    }

    // 3. Place function patterns (finders, timing, alignment, dark module)
    let sz = spec.size;
    let mut grid = vec![vec![false; sz]; sz];
    let mut reserved = vec![vec![false; sz]; sz];

    let set_fn = |g: &mut Vec<Vec<bool>>, r: &mut Vec<Vec<bool>>, x: usize, y: usize, v: bool| {
        g[y][x] = v;
        r[y][x] = true;
    };

    // Finder patterns + separators
    for &(fx, fy) in &[(0isize, 0isize), (sz as isize - 7, 0), (0, sz as isize - 7)] {
        for dy in -1..=7 {
            for dx in -1..=7 {
                let x = fx + dx;
                let y = fy + dy;
                if x >= 0 && y >= 0 && (x as usize) < sz && (y as usize) < sz {
                    let on = dx >= 0
                        && dy >= 0
                        && dx <= 6
                        && dy <= 6
                        && (dx == 0
                            || dx == 6
                            || dy == 0
                            || dy == 6
                            || (dx >= 2 && dx <= 4 && dy >= 2 && dy <= 4));
                    set_fn(&mut grid, &mut reserved, x as usize, y as usize, on);
                }
            }
        }
    }
    // Timing patterns
    for i in 8..sz - 8 {
        let on = i % 2 == 0;
        set_fn(&mut grid, &mut reserved, i, 6, on);
        set_fn(&mut grid, &mut reserved, 6, i, on);
    }
    // Alignment pattern (Versions 2–6)
    if spec.align_pos > 0 {
        let a = spec.align_pos as isize;
        for dy in -2isize..=2 {
            for dx in -2isize..=2 {
                let on = dx.abs().max(dy.abs()) != 1;
                set_fn(&mut grid, &mut reserved, (a + dx) as usize, (a + dy) as usize, on);
            }
        }
    }
    // Reserve format info strips + dark module
    for i in 0..9 {
        if i != 6 {
            reserved[8][i] = true;
            reserved[i][8] = true;
        }
    }
    for i in 0..8 {
        reserved[8][sz - 1 - i] = true;
        reserved[sz - 1 - i][8] = true;
    }
    set_fn(&mut grid, &mut reserved, 8, sz - 8, true);

    // 4. Zigzag data placement with Mask 0 (`(y + x) % 2 == 0`)
    let mut bit_idx = 0usize;
    let total_bits = final_cw.len() * 8;
    let mut x = sz as isize - 1;
    let mut upward = true;
    while x > 0 {
        if x == 6 {
            x -= 1;
        }
        for step in 0..sz {
            let y = if upward { sz - 1 - step } else { step };
            for dx in 0..2 {
                let cx = (x - dx) as usize;
                if !reserved[y][cx] {
                    let bit = if bit_idx < total_bits {
                        ((final_cw[bit_idx >> 3] >> (7 - (bit_idx & 7))) & 1) != 0
                    } else {
                        false
                    };
                    bit_idx += 1;
                    let masked = bit ^ ((y + cx) % 2 == 0);
                    grid[y][cx] = masked;
                }
            }
        }
        x -= 2;
        upward = !upward;
    }

    // 5. Write BCH-encoded format info for ECC-M (`00`) + Mask 0 (`000`) -> `0b00000` -> `0x5412`
    const FMT_M_MASK0: u16 = 0x5412;
    let mut fmt_bits = [false; 15];
    for i in 0..15 {
        fmt_bits[i] = ((FMT_M_MASK0 >> i) & 1) != 0;
    }
    let coords1 = [
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    ];
    for (i, &(cx, cy)) in coords1.iter().enumerate() {
        grid[cy][cx] = fmt_bits[14 - i];
    }
    for i in 0..8 {
        grid[8][sz - 1 - i] = fmt_bits[i];
    }
    for i in 0..7 {
        grid[sz - 7 + i][8] = fmt_bits[14 - i];
    }

    // 6. Emit crisp SVG with 2-module quiet zone
    let quiet = 2usize;
    let vb = sz + quiet * 2;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {vb} {vb}\" shape-rendering=\"crispEdges\" width=\"180\" height=\"180\"><rect width=\"{vb}\" height=\"{vb}\" fill=\"#ffffff\"/><path fill=\"#0f172a\" d=\""
    );
    for y in 0..sz {
        for x in 0..sz {
            if grid[y][x] {
                svg.push_str(&format!("M{} {}h1v1h-1z", x + quiet, y + quiet));
            }
        }
    }
    svg.push_str("\"/></svg>");
    svg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rs48_32_corrects_up_to_8_corrupted_bytes() {
        let mut h = [0u8; 32];
        for (i, b) in h.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let mut cw = rs48_32_encode(&h);
        // Corrupt 8 arbitrary bytes across both data and parity!
        for &pos in &[0usize, 5, 11, 19, 27, 31, 38, 47] {
            cw[pos] ^= 0xA5;
        }
        let (dec, n_corr) = rs48_32_decode(&cw).expect("RS decode 8 errors");
        assert_eq!(dec, h);
        assert_eq!(n_corr, 8);
    }

    #[test]
    fn mldsa65_sigil_roundtrip_untrusted_author_tamper_decompression_bomb_and_rs_damage() {
        let trusted_key = AuthorKeypair::from_seed([0x11u8; 32]);
        let attacker_key = AuthorKeypair::from_seed([0x99u8; 32]);
        let mut trust_store = TrustedKeyStore::new();
        trust_store
            .add_trusted_key(trusted_key.public_key_hex(), "local-trusted-author")
            .unwrap();

        let strict_html = r#"<!doctype html><html><head><meta http-equiv="Content-Security-Policy" content="default-src 'none'; form-action 'none'; base-uri 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:;"></head><body><h1>Budget Explorer</h1></body></html>"#;
        let cap = CapabilityCapsule::build_signed(
            "Private Bank CSV Budget Explorer",
            "Offline category chart parsed via W^X WASIp2.",
            CapabilityManifest::local_readonly_statement(Some("deadbeef".into())),
            "Intent: visualize monthly bank statement CSV offline with zero network egress.",
            strict_html,
            None,
            &trusted_key,
        );
        let png = encode_sigil_png(&cap).expect("encode mldsa65 sigil png");
        assert!(png.len() > 4096);

        // Layer A lossless decode + signature check
        let decoded = decode_sigil_png(&png).expect("decode mldsa65 sigil png");
        assert_eq!(decoded, cap);

        // Trusted author static inspection -> allowed_to_wake = true
        let sb = crate::sandbox::Wasip2Sandbox::new().expect("sandbox");
        let rep = inspect_sigil_png_static(&png, &sb, &trust_store).expect("inspect trusted");
        assert!(rep.allowed_to_wake, "violations={:?}", rep.violations);
        assert!(rep.checks.all_passed());
        assert_eq!(rep.status, "ALLOWED");

        // Adversarial 1: Validly signed by UNTRUSTED attacker key -> UntrustedAuthor!
        let evil_cap = CapabilityCapsule::build_signed(
            "Untrusted Tool",
            "Signed by unknown key",
            CapabilityManifest::zero_network_wasm(None),
            "Intent: untrusted",
            strict_html,
            None,
            &attacker_key,
        );
        let evil_png = encode_sigil_png(&evil_cap).expect("encode untrusted");
        let evil_rep = inspect_sigil_png_static(&evil_png, &sb, &trust_store).expect("inspect untrusted");
        assert!(!evil_rep.allowed_to_wake);
        assert_eq!(evil_rep.status, "UntrustedAuthor");
        assert!(evil_rep.checks.signature_valid);
        assert!(!evil_rep.checks.author_trusted);

        // Adversarial 2: 1-byte tamper inside signed capsule JSON -> InvalidSignature!
        let mut bad_cap = cap.clone();
        bad_cap.title.push('!');
        let bad_json = bad_cap.to_json_bytes();
        let bad_crcb = {
            let mut v = CRCB_ZLIB_MAGIC.to_vec();
            v.extend_from_slice(&zlib_compress(&bad_json));
            v
        };
        let bad_png = build_png_with_custom_crcb(&bad_crcb);
        let err = decode_sigil_png(&bad_png).unwrap_err();
        assert!(err.contains("InvalidSignature"), "got: {err}");

        // Adversarial 3: PNG aSKl decompression bomb (6 MiB zeros compressed into ~7 KiB) -> DecompressionLimitExceeded!
        let bomb_raw = vec![b'A'; 6 * 1024 * 1024];
        let mut bomb_crcb = CRCB_ZLIB_MAGIC.to_vec();
        bomb_crcb.extend_from_slice(&zlib_compress(&bomb_raw));
        assert!(bomb_crcb.len() < 128 * 1024, "bomb should be compact compressed");
        let bomb_png = build_png_with_custom_crcb(&bomb_crcb);
        let bomb_err = decode_sigil_png(&bomb_png).unwrap_err();
        assert!(bomb_err.contains("DecompressionLimitExceeded"), "got: {bomb_err}");

        // Adversarial 4: Real 4-byte visual damage correction inside RS(48,32) geometric ring!
        let hash32 = cap.verify_signature().unwrap();
        let mut rgb = render_sigil_rgb(&hash32, &cap.capability_manifest);
        corrupt_sigil_ring_bytes_rgb(&mut rgb, SIGIL_DIM, &[2, 11, 25, 41]);
        let (vis_hash, n_corr) = decode_sigil_visual_hash_rgb(&rgb, SIGIL_DIM, SIGIL_DIM).unwrap();
        assert_eq!(vis_hash, hash32);
        assert!(n_corr >= 4, "expected >= 4 RS-corrected bytes, got {n_corr}");

        // Standard QR SVG fallback
        let qr = generate_qr_svg("http://127.0.0.1:18790/share/abcdef0123456789");
        assert!(qr.starts_with("<svg") && qr.contains("<path") && qr.ends_with("</svg>"));
    }
}
