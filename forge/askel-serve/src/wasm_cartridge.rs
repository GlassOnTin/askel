//! Signed Single-File `.ask` (`ASKELCB1`) `WASIp2` Stack Cartridges & Live Proof Auditor (`V56`).
//!
//! Packages a verified `WASIp2` tool (and its transitive `askel:tools/compose` callees,
//! referenced `askel:blobs/cas` weight blobs, optional `.rs` provenance sources, and
//! cumulative regression test cases) into a single tamper-evident, FIPS 204 `ML-DSA-65`-signed `.ask` file:
//!
//! - **Binary layout (`5,313`-byte header + JSON manifest + raw immutable blobs):**
//!   - `0..8`: `b"ASKELCB1"`
//!   - `8..12`: `version: u32 = 1` (LE)
//!   - `12..1964`: `author_pubkey: [u8; 1952]` (NIST FIPS 204 `ML-DSA-65` public key)
//!   - `1964..5273`: `signature: [u8; 3309]` (`ML-DSA-65` signature over
//!     `b"askel-cartridge-v1\n" || manifest_sha256 || payload_sha256`)
//!   - `5273..5305`: `payload_sha256: [u8; 32]` (`SHA-256` over `manifest_bytes || blob_section`)
//!   - `5305..5313`: `manifest_len: u64` (LE, `<= 4 MiB`)
//!   - `5313 .. 5313 + manifest_len`: UTF-8 JSON manifest
//!   - `5313 + manifest_len .. EOF`: concatenated immutable `.wasm`, `.rs`, and `CAS` blobs
//!
//! - **Zero ambient authority on import:** Importing a `.ask` cartridge verifies `ML-DSA-65` origin,
//!   recomputes every `SHA-256` digest, audits `0` `wasi:filesystem`/`wasi:sockets`/`wasi:http`
//!   imports, restores `CAS` blobs, and re-executes every regression test inside `Wasip2Sandbox`
//!   with `hw_bus = None`. Hardware capabilities (`askel:hw/bus@0.1.0`) are reported as
//!   advisory requirements and NEVER granted by cartridge import.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use askel_runtime::sandbox::{WasmResourceLimits, Wasip2Sandbox};
use askel_runtime::sha256::{digest_to_hex, sha256_bytes};
use askel_runtime::sigil::{
    decode_hex, pubkey_fingerprint_hex, verify_mldsa65_signature, ML_DSA_65_PUBKEY_BYTES,
    ML_DSA_65_SIG_BYTES,
};

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}
use serde_json::{json, Value};

use crate::wasm_cas::normalize_sha256_hex;
use crate::wasm_tool_store::{validate_tool_name, WasmToolStore, WasmToolTestCase};

pub const CARTRIDGE_MAGIC: [u8; 8] = *b"ASKELCB1";
pub const CARTRIDGE_VERSION: u32 = 1;
const PUBKEY_OFFSET: usize = 12;
const SIG_OFFSET: usize = PUBKEY_OFFSET + ML_DSA_65_PUBKEY_BYTES; // 1964
const PAYLOAD_SHA_OFFSET: usize = SIG_OFFSET + ML_DSA_65_SIG_BYTES; // 5273
const MANIFEST_LEN_OFFSET: usize = PAYLOAD_SHA_OFFSET + 32; // 5305
pub const CARTRIDGE_HEADER_BYTES: usize = MANIFEST_LEN_OFFSET + 8; // 5313
const MAX_CARTRIDGE_MANIFEST_BYTES: usize = 4 * 1024 * 1024;
const MAX_CARTRIDGE_TOTAL_BYTES: usize = 512 * 1024 * 1024;

/// Author trust policy when importing a `.ask` cartridge onto a host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CartridgeTrustPolicy {
    /// Accept only cartridges signed by this host's `owner.key` or a key already in `TrustedKeyStore`.
    LocalOrTrustedOnly,
    /// Accept local/trusted keys OR a cartridge signed by this exact 64-hex SHA-256 fingerprint (or full 3904-hex ML-DSA-65 public key).
    TrustExpectedPubkey(String),
    /// Accept any valid ML-DSA-65-signed cartridge after full WASI purity + sandbox test verification.
    TrustAnyValidAuthor,
}

#[derive(Debug, Clone)]
pub struct CartridgeToolSummary {
    pub name: String,
    pub description: String,
    pub version: u32,
    pub wasm_sha256: String,
    pub wasm_len: usize,
    pub has_source: bool,
    pub test_cases: Vec<WasmToolTestCase>,
    pub quickcheck_laws: Vec<String>,
    pub compose_deps: Vec<String>,
    pub cas_deps: Vec<String>,
    pub capabilities: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CartridgeCasSummary {
    pub sha256: String,
    pub byte_len: usize,
}

#[derive(Debug, Clone)]
pub struct CartridgeInspection {
    pub entry_tool: String,
    pub author_pubkey_hex: String,
    pub author_fingerprint_hex: String,
    pub signature_hex: String,
    pub manifest_sha256: String,
    pub payload_sha256: String,
    pub total_bytes: usize,
    pub required_capabilities: Vec<String>,
    pub tools: Vec<CartridgeToolSummary>,
    pub cas_blobs: Vec<CartridgeCasSummary>,
}

#[derive(Debug, Clone)]
pub struct CartridgeExportReceipt {
    pub entry_tool: String,
    pub author_pubkey_hex: String,
    pub payload_sha256: String,
    pub total_bytes: usize,
    pub tools_packed: Vec<String>,
    pub cas_blobs_packed: Vec<String>,
    pub required_capabilities: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CartridgeImportReceipt {
    pub entry_tool: String,
    pub author_pubkey_hex: String,
    pub tools_imported: Vec<String>,
    pub cas_blobs_imported: Vec<String>,
    pub required_capabilities: Vec<String>,
    pub total_tests_passed: usize,
}

/// Live cryptographic + sandbox regression proof receipt for one registered `WASIp2` tool.
#[derive(Debug, Clone)]
pub struct ToolVerifyReceipt {
    pub name: String,
    pub version: u32,
    pub sha256: String,
    pub byte_len: usize,
    pub capabilities: Vec<String>,
    pub tests_run: usize,
    pub laws_checked: Vec<String>,
    pub max_fuel: u64,
    pub total_exec_us: f64,
}

fn canonical_cartridge_sign_message(manifest_sha: &[u8; 32], payload_sha: &[u8; 32]) -> Vec<u8> {
    let mut msg = Vec::with_capacity(24 + 64);
    msg.extend_from_slice(b"askel-cartridge-v1\n");
    msg.extend_from_slice(manifest_sha);
    msg.extend_from_slice(payload_sha);
    msg
}

/// Extract 64-char hex SHA-256 digests referenced in `haystack` that exist in `store.cas()`.
fn discover_cas_digests_in_bytes(haystack: &[u8], store: &WasmToolStore, out: &mut BTreeSet<String>) {
    if haystack.len() < 64 {
        return;
    }
    let mut i = 0usize;
    while i + 64 <= haystack.len() {
        let win = &haystack[i..i + 64];
        if win.iter().all(u8::is_ascii_hexdigit) {
            let prev_hex = i > 0 && haystack[i - 1].is_ascii_hexdigit();
            let next_hex = i + 64 < haystack.len() && haystack[i + 64].is_ascii_hexdigit();
            if !prev_hex && !next_hex {
                if let Ok(s) = std::str::from_utf8(win) {
                    let lc = s.to_ascii_lowercase();
                    if store.cas().has_blob(&lc) {
                        out.insert(lc);
                    }
                }
            }
            i += 64;
        } else {
            i += 1;
        }
    }
}

/// Discover composed tool names referenced in `.rs` source or `.wasm` data sections.
pub(crate) fn discover_composed_callees(
    self_name: &str,
    has_compose_import: bool,
    wasm_bytes: &[u8],
    rust_source: Option<&str>,
    known_tools: &BTreeSet<String>,
) -> Vec<String> {
    if !has_compose_import {
        return Vec::new();
    }
    let mut deps = BTreeSet::new();
    if let Some(src) = rust_source {
        for cand in known_tools {
            if cand == self_name {
                continue;
            }
            let pat_exact = format!("\"{cand}\"");
            let pat_pinned = format!("\"{cand}@");
            if src.contains(&pat_exact) || src.contains(&pat_pinned) {
                deps.insert(cand.clone());
            }
        }
    }
    for cand in known_tools {
        if cand == self_name || deps.contains(cand) {
            continue;
        }
        let needle = cand.as_bytes();
        if needle.len() >= 3
            && wasm_bytes
                .windows(needle.len())
                .any(|w| w == needle)
        {
            deps.insert(cand.clone());
        }
    }
    deps.into_iter().collect()
}

/// Pre-compile composed callees into `store`'s `Wasip2Sandbox` BEFORE arming a caller's guest
/// execution `epoch_deadline`, so host Cranelift JIT time is never charged against guest wall timeouts.
pub(crate) fn prewarm_composed_callees(
    store: &WasmToolStore,
    self_name: &str,
    has_compose_import: bool,
    wasm_bytes: &[u8],
    rust_source: Option<&str>,
) {
    if !has_compose_import {
        return;
    }
    let known: BTreeSet<String> = store.list_tool_names().into_iter().collect();
    let mut queue = discover_composed_callees(self_name, true, wasm_bytes, rust_source, &known);
    let mut visited = BTreeSet::new();
    visited.insert(self_name.to_string());
    while let Some(callee) = queue.pop() {
        if !visited.insert(callee.clone()) {
            continue;
        }
        if let Ok((_entry, insp, c_bytes, c_src)) = store.ensure_tool_prewarmed(&callee) {
            if !insp.compose_imports.is_empty() {
                for sub in discover_composed_callees(&callee, true, &c_bytes, c_src.as_deref(), &known) {
                    if !visited.contains(&sub) {
                        queue.push(sub);
                    }
                }
            }
        }
    }
}

struct RawToolNode {
    name: String,
    description: String,
    version: u32,
    wasm_sha256: String,
    wasm_bytes: Vec<u8>,
    source_sha256: Option<String>,
    source_bytes: Option<Vec<u8>>,
    test_cases: Vec<WasmToolTestCase>,
    quickcheck_laws: Vec<String>,
    compose_deps: Vec<String>,
    cas_deps: Vec<String>,
    capabilities: Vec<String>,
}

/// Topologically order tools (leaves first, composed callers after callees).
fn topo_order_tools(nodes: &BTreeMap<String, RawToolNode>) -> Vec<String> {
    let mut visited = BTreeSet::new();
    let mut visiting = BTreeSet::new();
    let mut order = Vec::with_capacity(nodes.len());

    fn dfs(
        cur: &str,
        nodes: &BTreeMap<String, RawToolNode>,
        visiting: &mut BTreeSet<String>,
        visited: &mut BTreeSet<String>,
        order: &mut Vec<String>,
    ) {
        if visited.contains(cur) || visiting.contains(cur) {
            return;
        }
        visiting.insert(cur.to_string());
        if let Some(node) = nodes.get(cur) {
            for dep in &node.compose_deps {
                if nodes.contains_key(dep) {
                    dfs(dep, nodes, visiting, visited, order);
                }
            }
        }
        visiting.remove(cur);
        visited.insert(cur.to_string());
        order.push(cur.to_string());
    }

    for k in nodes.keys() {
        dfs(k, nodes, &mut visiting, &mut visited, &mut order);
    }
    order
}

/// Export one or more root `WASIp2` tools (plus transitive `compose` callees and `CAS` blobs)
/// into an ML-DSA-65-signed `ASKELCB1` binary cartridge in memory.
pub fn export_cartridge_bytes(
    store: &WasmToolStore,
    root_tools: &[String],
    explicit_cas_blobs: &[String],
) -> Result<(Vec<u8>, CartridgeExportReceipt), String> {
    if root_tools.is_empty() {
        return Err("export_cartridge requires at least one tool name".into());
    }
    for r in root_tools {
        validate_tool_name(r)?;
    }
    let entry_tool = root_tools[0].clone();
    let known_tools: BTreeSet<String> = store.list_tool_names().into_iter().collect();

    let mut queue: Vec<String> = root_tools.to_vec();
    let mut nodes: BTreeMap<String, RawToolNode> = BTreeMap::new();
    let mut all_cas_shas: BTreeSet<String> = BTreeSet::new();
    for raw_sha in explicit_cas_blobs {
        let clean = normalize_sha256_hex(raw_sha)?;
        if !store.cas().has_blob(&clean) {
            return Err(format!("BlobNotFound: explicit CAS blob '{clean}' not in store"));
        }
        all_cas_shas.insert(clean);
    }

    while let Some(name) = queue.pop() {
        if nodes.contains_key(&name) {
            continue;
        }
        let (entry, insp, wasm_bytes, src_opt) = store.read_verified_tool_bundle(&name)?;
        let has_compose = !insp.compose_imports.is_empty();
        let compose_deps = crate::wasm_guest_shims::collect_cartridge_node_deps(
            &name,
            has_compose,
            &wasm_bytes,
            src_opt.as_deref(),
            &entry.quickcheck_laws,
            &known_tools,
        )?;
        for dep in &compose_deps {
            if !nodes.contains_key(dep) {
                queue.push(dep.clone());
            }
        }

        let mut tool_cas = BTreeSet::new();
        if let Some(ref s) = src_opt {
            discover_cas_digests_in_bytes(s.as_bytes(), store, &mut tool_cas);
        }
        discover_cas_digests_in_bytes(&wasm_bytes, store, &mut tool_cas);
        for sha in &tool_cas {
            all_cas_shas.insert(sha.clone());
        }

        let mut caps = Vec::new();
        for c in insp
            .compose_imports
            .iter()
            .chain(insp.blob_imports.iter())
            .chain(insp.hw_imports.iter())
        {
            if !caps.contains(c) {
                caps.push(c.clone());
            }
        }
        caps.sort();

        nodes.insert(
            name.clone(),
            RawToolNode {
                name,
                description: entry.description,
                version: entry.version,
                wasm_sha256: entry.sha256,
                wasm_bytes,
                source_sha256: entry.source_sha256,
                source_bytes: src_opt.map(String::into_bytes),
                test_cases: entry.test_cases,
                quickcheck_laws: entry.quickcheck_laws,
                compose_deps,
                cas_deps: tool_cas.into_iter().collect(),
                capabilities: caps,
            },
        );
    }

    let ordered_names = topo_order_tools(&nodes);
    let mut blob_section: Vec<u8> = Vec::new();
    let mut manifest_tools: Vec<Value> = Vec::with_capacity(ordered_names.len());
    let mut all_caps: BTreeSet<String> = BTreeSet::new();

    for tname in &ordered_names {
        let node = &nodes[tname];
        for c in &node.capabilities {
            all_caps.insert(c.clone());
        }
        let wasm_offset = blob_section.len();
        let wasm_len = node.wasm_bytes.len();
        blob_section.extend_from_slice(&node.wasm_bytes);

        let (src_off, src_len) = match node.source_bytes {
            Some(ref sb) => {
                let off = blob_section.len();
                let l = sb.len();
                blob_section.extend_from_slice(sb);
                (off, l)
            }
            None => (0, 0),
        };

        let cases_json: Vec<Value> = node
            .test_cases
            .iter()
            .map(|tc| {
                json!({
                    "input": tc.input,
                    "expected_output_substr": tc.expected_output_substr,
                })
            })
            .collect();

        manifest_tools.push(json!({
            "name": node.name,
            "description": node.description,
            "version": node.version,
            "wasm_sha256": node.wasm_sha256,
            "wasm_offset": wasm_offset,
            "wasm_len": wasm_len,
            "source_sha256": node.source_sha256,
            "source_offset": src_off,
            "source_len": src_len,
            "test_cases": cases_json,
            "quickcheck_laws": node.quickcheck_laws,
            "compose_deps": node.compose_deps,
            "cas_deps": node.cas_deps,
            "capabilities": node.capabilities,
        }));
    }

    let mut manifest_cas: Vec<Value> = Vec::with_capacity(all_cas_shas.len());
    let cas_vec: Vec<String> = all_cas_shas.into_iter().collect();
    for csha in &cas_vec {
        let cbytes = store.cas().read_all_bytes(csha)?;
        let off = blob_section.len();
        let len = cbytes.len();
        blob_section.extend_from_slice(&cbytes);
        manifest_cas.push(json!({
            "sha256": csha,
            "offset": off,
            "byte_len": len,
        }));
    }

    let req_caps: Vec<String> = all_caps.into_iter().collect();
    let author_hex = store.owner_pubkey_hex();
    let manifest_doc = json!({
        "schema": "askel-cartridge-v1",
        "entry_tool": entry_tool,
        "author_pubkey_hex": author_hex,
        "required_capabilities": req_caps,
        "tools": manifest_tools,
        "cas_blobs": manifest_cas,
    });
    let manifest_bytes = manifest_doc.to_string().into_bytes();
    if manifest_bytes.len() > MAX_CARTRIDGE_MANIFEST_BYTES {
        return Err(format!(
            "CartridgeTooLarge: manifest {} B > {MAX_CARTRIDGE_MANIFEST_BYTES} B",
            manifest_bytes.len()
        ));
    }

    let manifest_sha = sha256_bytes(&manifest_bytes);
    let mut payload_preimage = Vec::with_capacity(manifest_bytes.len() + blob_section.len());
    payload_preimage.extend_from_slice(&manifest_bytes);
    payload_preimage.extend_from_slice(&blob_section);
    if CARTRIDGE_HEADER_BYTES + payload_preimage.len() > MAX_CARTRIDGE_TOTAL_BYTES {
        return Err("CartridgeTooLarge: exceeds 512 MiB cartridge ceiling".into());
    }
    let payload_sha = sha256_bytes(&payload_preimage);
    let sign_msg = canonical_cartridge_sign_message(&manifest_sha, &payload_sha);
    let (pk_bytes, pk_hex, fp_hex, sig_hex) = store.sign_owner_message(&sign_msg);
    let sig_bytes = decode_hex(&sig_hex)?;
    if pk_bytes.len() != ML_DSA_65_PUBKEY_BYTES || sig_bytes.len() != ML_DSA_65_SIG_BYTES {
        return Err("internal ML-DSA-65 key/signature length error".into());
    }

    let mut out = Vec::with_capacity(CARTRIDGE_HEADER_BYTES + payload_preimage.len());
    out.extend_from_slice(&CARTRIDGE_MAGIC);
    out.extend_from_slice(&CARTRIDGE_VERSION.to_le_bytes());
    out.extend_from_slice(&pk_bytes);
    out.extend_from_slice(&sig_bytes);
    out.extend_from_slice(&payload_sha);
    out.extend_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload_preimage);

    let receipt = CartridgeExportReceipt {
        entry_tool,
        author_pubkey_hex: fp_hex,
        payload_sha256: digest_to_hex(&payload_sha),
        total_bytes: out.len(),
        tools_packed: ordered_names,
        cas_blobs_packed: cas_vec,
        required_capabilities: req_caps,
    };
    let _ = pk_hex;
    Ok((out, receipt))
}

/// Export a signed `.ask` cartridge atomically to `dst_path`.
pub fn export_cartridge_file(
    store: &WasmToolStore,
    root_tools: &[String],
    explicit_cas_blobs: &[String],
    dst_path: &Path,
) -> Result<CartridgeExportReceipt, String> {
    let (bytes, receipt) = export_cartridge_bytes(store, root_tools, explicit_cas_blobs)?;
    if let Some(parent) = dst_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let tmp = dst_path.with_extension(format!("ask.tmp.{}", std::process::id()));
    fs::write(&tmp, &bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, dst_path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), dst_path.display())
    })?;
    Ok(receipt)
}

struct ParsedCartridge<'a> {
    inspection: CartridgeInspection,
    tools_raw: Vec<(CartridgeToolSummary, &'a [u8], Option<&'a str>)>,
    cas_raw: Vec<(String, &'a [u8])>,
}

fn parse_and_verify_cartridge<'a>(raw: &'a [u8]) -> Result<ParsedCartridge<'a>, String> {
    if raw.len() < CARTRIDGE_HEADER_BYTES {
        return Err(format!(
            "InvalidCartridge: file shorter than {CARTRIDGE_HEADER_BYTES}-byte ASKELCB1 header"
        ));
    }
    if raw.len() > MAX_CARTRIDGE_TOTAL_BYTES {
        return Err("CartridgeTooLarge: exceeds 512 MiB limit".into());
    }
    if &raw[0..8] != &CARTRIDGE_MAGIC {
        return Err("InvalidCartridge: bad magic (expected ASKELCB1)".into());
    }
    let ver = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    if ver != CARTRIDGE_VERSION {
        return Err(format!("UnsupportedCartridgeVersion: {ver}"));
    }
    let pk_slice = &raw[PUBKEY_OFFSET..SIG_OFFSET];
    let author_pk_hex = bytes_to_hex(pk_slice);
    let author_fp_hex = pubkey_fingerprint_hex(pk_slice);
    let sig_hex = bytes_to_hex(&raw[SIG_OFFSET..PAYLOAD_SHA_OFFSET]);
    let mut expected_payload_sha = [0u8; 32];
    expected_payload_sha.copy_from_slice(&raw[PAYLOAD_SHA_OFFSET..MANIFEST_LEN_OFFSET]);
    let mut mlen_arr = [0u8; 8];
    mlen_arr.copy_from_slice(&raw[MANIFEST_LEN_OFFSET..CARTRIDGE_HEADER_BYTES]);
    let manifest_len = u64::from_le_bytes(mlen_arr) as usize;
    if manifest_len == 0 || manifest_len > MAX_CARTRIDGE_MANIFEST_BYTES {
        return Err(format!(
            "InvalidCartridge: invalid manifest_len {manifest_len}"
        ));
    }
    let payload = &raw[CARTRIDGE_HEADER_BYTES..];
    if payload.len() < manifest_len {
        return Err("InvalidCartridge: truncated manifest section".into());
    }

    let actual_payload_sha = sha256_bytes(payload);
    if actual_payload_sha != expected_payload_sha {
        return Err(format!(
            "PayloadTampered: cartridge payload sha256 {} != header {}",
            digest_to_hex(&actual_payload_sha),
            digest_to_hex(&expected_payload_sha)
        ));
    }

    let manifest_slice = &payload[..manifest_len];
    let blob_section = &payload[manifest_len..];
    let manifest_sha = sha256_bytes(manifest_slice);
    let sign_msg = canonical_cartridge_sign_message(&manifest_sha, &actual_payload_sha);
    verify_mldsa65_signature(&author_pk_hex, &sign_msg, &sig_hex)?;

    let doc: Value = serde_json::from_slice(manifest_slice)
        .map_err(|e| format!("InvalidCartridge: malformed JSON manifest: {e}"))?;
    let manifest_author = doc
        .get("author_pubkey_hex")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !manifest_author.eq_ignore_ascii_case(&author_pk_hex) {
        return Err("InvalidCartridge: manifest author_pubkey_hex does not match header key".into());
    }
    let entry_tool = doc
        .get("entry_tool")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    validate_tool_name(&entry_tool)?;

    let slice_blob = |off: usize, len: usize, label: &str| -> Result<&'a [u8], String> {
        let end = off
            .checked_add(len)
            .ok_or_else(|| format!("InvalidCartridge: overflow slicing {label}"))?;
        if end > blob_section.len() {
            return Err(format!(
                "InvalidCartridge: out-of-bounds slice for {label} ({off}..{end} > {})",
                blob_section.len()
            ));
        }
        Ok(&blob_section[off..end])
    };

    let sb = Wasip2Sandbox::new()?;
    let mut tools_summary = Vec::new();
    let mut tools_raw = Vec::new();
    let mut union_caps = BTreeSet::new();

    let tools_arr = doc
        .get("tools")
        .and_then(Value::as_array)
        .ok_or_else(|| "InvalidCartridge: missing tools array".to_string())?;
    if tools_arr.is_empty() {
        return Err("InvalidCartridge: cartridge contains 0 tools".into());
    }

    for item in tools_arr {
        let name = item.get("name").and_then(Value::as_str).unwrap_or("");
        validate_tool_name(name)?;
        let description = item
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("Imported WASIp2 tool")
            .to_string();
        let version = item
            .get("version")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .max(1) as u32;
        let wasm_sha = normalize_sha256_hex(
            item.get("wasm_sha256")
                .and_then(Value::as_str)
                .unwrap_or(""),
        )?;
        let wasm_off = item
            .get("wasm_offset")
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("InvalidCartridge: tool '{name}' missing wasm_offset"))?
            as usize;
        let wasm_len = item
            .get("wasm_len")
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("InvalidCartridge: tool '{name}' missing wasm_len"))?
            as usize;
        let wasm_bytes = slice_blob(wasm_off, wasm_len, name)?;
        let actual_wsha = digest_to_hex(&sha256_bytes(wasm_bytes));
        if actual_wsha != wasm_sha {
            return Err(format!(
                "DigestMismatch: tool '{name}' wasm sha256 {actual_wsha} != {wasm_sha}"
            ));
        }
        // Static WASI 0-net/0-FS purity audit!
        let insp = sb.inspect_binary_imports_exports(wasm_bytes)?;
        if insp.kind != "wasip2_component"
            || !insp.network_imports.is_empty()
            || !insp.filesystem_imports.is_empty()
        {
            return Err(format!(
                "PolicyDenied: cartridge tool '{name}' failed WASIp2 purity audit (kind={}, net={:?}, fs={:?})",
                insp.kind, insp.network_imports, insp.filesystem_imports
            ));
        }

        let mut caps = Vec::new();
        for c in insp
            .compose_imports
            .iter()
            .chain(insp.blob_imports.iter())
            .chain(insp.hw_imports.iter())
        {
            union_caps.insert(c.clone());
            if !caps.contains(c) {
                caps.push(c.clone());
            }
        }
        caps.sort();

        let src_sha_opt = item
            .get("source_sha256")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let src_str_opt = if let Some(ssha_raw) = src_sha_opt {
            let ssha = normalize_sha256_hex(ssha_raw)?;
            let soff = item
                .get("source_offset")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let slen = item
                .get("source_len")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let sbytes = slice_blob(soff, slen, &format!("{name}.rs"))?;
            let actual_ssha = digest_to_hex(&sha256_bytes(sbytes));
            if actual_ssha != ssha {
                return Err(format!(
                    "SourceDigestMismatch: tool '{name}' source sha256 {actual_ssha} != {ssha}"
                ));
            }
            let s = std::str::from_utf8(sbytes)
                .map_err(|_| format!("InvalidCartridge: non-UTF8 source for '{name}'"))?;
            Some(s)
        } else {
            None
        };

        let test_cases: Vec<WasmToolTestCase> = item
            .get("test_cases")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|tc| WasmToolTestCase {
                        input: tc
                            .get("input")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        expected_output_substr: tc
                            .get("expected_output_substr")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                    })
                    .collect()
            })
            .unwrap_or_default();

        let compose_deps: Vec<String> = item
            .get("compose_deps")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let cas_deps: Vec<String> = item
            .get("cas_deps")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();

        let quickcheck_laws: Vec<String> = item
            .get("quickcheck_laws")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
            .unwrap_or_default();

        let summary = CartridgeToolSummary {
            name: name.to_string(),
            description,
            version,
            wasm_sha256: wasm_sha,
            wasm_len,
            has_source: src_str_opt.is_some(),
            test_cases,
            quickcheck_laws,
            compose_deps,
            cas_deps,
            capabilities: caps,
        };
        tools_summary.push(summary.clone());
        tools_raw.push((summary, wasm_bytes, src_str_opt));
    }

    let mut cas_summary = Vec::new();
    let mut cas_raw = Vec::new();
    if let Some(cas_arr) = doc.get("cas_blobs").and_then(Value::as_array) {
        for citem in cas_arr {
            let csha = normalize_sha256_hex(
                citem.get("sha256").and_then(Value::as_str).unwrap_or(""),
            )?;
            let coff = citem
                .get("offset")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("InvalidCartridge: cas blob '{csha}' missing offset"))?
                as usize;
            let clen = citem
                .get("byte_len")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("InvalidCartridge: cas blob '{csha}' missing byte_len"))?
                as usize;
            let cbytes = slice_blob(coff, clen, &format!("cas:{csha}"))?;
            let actual_csha = digest_to_hex(&sha256_bytes(cbytes));
            if actual_csha != csha {
                return Err(format!(
                    "CasDigestMismatch: blob {csha} recomputed {actual_csha}"
                ));
            }
            cas_summary.push(CartridgeCasSummary {
                sha256: csha.clone(),
                byte_len: clen,
            });
            cas_raw.push((csha, cbytes));
        }
    }

    let inspection = CartridgeInspection {
        entry_tool,
        author_pubkey_hex: author_pk_hex,
        author_fingerprint_hex: author_fp_hex,
        signature_hex: sig_hex,
        manifest_sha256: digest_to_hex(&manifest_sha),
        payload_sha256: digest_to_hex(&actual_payload_sha),
        total_bytes: raw.len(),
        required_capabilities: union_caps.into_iter().collect(),
        tools: tools_summary,
        cas_blobs: cas_summary,
    };

    Ok(ParsedCartridge {
        inspection,
        tools_raw,
        cas_raw,
    })
}

/// Cryptographically verify and inspect a `.ask` cartridge without modifying local state.
pub fn inspect_cartridge_bytes(raw: &[u8]) -> Result<CartridgeInspection, String> {
    Ok(parse_and_verify_cartridge(raw)?.inspection)
}

pub fn inspect_cartridge_file(path: &Path) -> Result<CartridgeInspection, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    inspect_cartridge_bytes(&raw)
}

pub fn format_cartridge_inspection(insp: &CartridgeInspection) -> String {
    let mut out = format!(
        "=== Askel Signed Cartridge (ASKELCB1) ===\n\
         entry_tool:      {}\n\
         total_bytes:     {} B\n\
         author_pubkey:   {} (ML-DSA-65 signature VERIFIED)\n\
         payload_sha256:  {}\n\
         capabilities:    {} (0 ambient hardware grants)\n\
         tools ({}):\n",
        insp.entry_tool,
        insp.total_bytes,
        insp.author_fingerprint_hex,
        insp.payload_sha256,
        if insp.required_capabilities.is_empty() {
            "pure WASIp2 (none)".to_string()
        } else {
            insp.required_capabilities.join(", ")
        },
        insp.tools.len()
    );
    for t in &insp.tools {
        let short = &t.wasm_sha256[..12];
        out.push_str(&format!(
            "  - {:<18} v{:<2} {short}  {:>7} B  tests={}  laws={:?}  deps={:?}  caps={:?}\n",
            t.name, t.version, t.wasm_len, t.test_cases.len(), t.quickcheck_laws, t.compose_deps, t.capabilities
        ));
    }
    if !insp.cas_blobs.is_empty() {
        out.push_str(&format!("cas_blobs ({}):\n", insp.cas_blobs.len()));
        for b in &insp.cas_blobs {
            out.push_str(&format!("  - {}  {} B\n", b.sha256, b.byte_len));
        }
    }
    out
}

fn enforce_cartridge_trust_policy(
    author: &str,
    author_fp: &str,
    locally_trusted: bool,
    trust_policy: &CartridgeTrustPolicy,
) -> Result<(), String> {
    match trust_policy {
        CartridgeTrustPolicy::LocalOrTrustedOnly if !locally_trusted => Err(format!(
            "UntrustedAuthor: cartridge signed by external ML-DSA-65 key '{author_fp}' (inspect with `askel cartridge inspect <file.ask>`, then pass `--trust-pubkey {author_fp}` or `--trust-author`)"
        )),
        CartridgeTrustPolicy::TrustExpectedPubkey(expected) => {
            let clean_exp = expected.trim().to_ascii_lowercase();
            if !locally_trusted && !author.eq_ignore_ascii_case(&clean_exp) && !author_fp.eq_ignore_ascii_case(&clean_exp) {
                return Err(format!("UntrustedAuthor: cartridge key '{author_fp}' != expected '--trust-pubkey {clean_exp}'"));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Verify and import a `.ask` cartridge into `store`: enforces `trust_policy`, writes `CAS` blobs
/// first, then imports tools in topological dependency order (`hw_bus = None`).
pub fn import_cartridge_bytes(
    store: &WasmToolStore,
    raw: &[u8],
    trust_policy: &CartridgeTrustPolicy,
) -> Result<CartridgeImportReceipt, String> {
    let parsed = parse_and_verify_cartridge(raw)?;
    let author = &parsed.inspection.author_pubkey_hex;
    let author_fp = &parsed.inspection.author_fingerprint_hex;
    let locally_trusted = store.is_trusted_author(author) || store.is_trusted_author(author_fp);
    enforce_cartridge_trust_policy(author, author_fp, locally_trusted, trust_policy)?;

    let mut cas_imported = Vec::with_capacity(parsed.cas_raw.len());
    for (expected_sha, cbytes) in &parsed.cas_raw {
        let info = store.cas().put_bytes(cbytes)?;
        if &info.sha256 != expected_sha {
            return Err(format!(
                "CasDigestMismatch: imported CAS {} != {expected_sha}",
                info.sha256
            ));
        }
        cas_imported.push(info.sha256);
    }

    let mut tools_imported = Vec::with_capacity(parsed.tools_raw.len());
    let mut total_tests_passed = 0usize;
    for (summary, wasm_bytes, src_opt) in &parsed.tools_raw {
        let outcome = store.import_wasm_bytes_with_meta(
            &summary.name,
            &summary.description,
            wasm_bytes,
            *src_opt,
            &summary.test_cases,
            summary.version,
            &summary.quickcheck_laws,
        )?;
        total_tests_passed += outcome.total_test_cases;
        tools_imported.push(summary.name.clone());
    }
    crate::wasm_guest_shims::replay_imported_quickcheck_laws(store, &tools_imported)?;

    Ok(CartridgeImportReceipt {
        entry_tool: parsed.inspection.entry_tool,
        author_pubkey_hex: parsed.inspection.author_fingerprint_hex,
        tools_imported,
        cas_blobs_imported: cas_imported,
        required_capabilities: parsed.inspection.required_capabilities,
        total_tests_passed,
    })
}

pub fn import_cartridge_file(
    store: &WasmToolStore,
    path: &Path,
    trust_policy: &CartridgeTrustPolicy,
) -> Result<CartridgeImportReceipt, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    import_cartridge_bytes(store, &raw, trust_policy)
}

/// Pre-verify `.ask` signature and trust policy BEFORE opening/initializing an uninitialized
/// `store_dir`, so an `UntrustedAuthor` rejection leaves empty target directories untouched.
pub fn preflight_cartridge_trust_at_dir(
    store_dir: &Path,
    cartridge_path: &Path,
    trust_policy: &CartridgeTrustPolicy,
) -> Result<(), String> {
    if store_dir.join("owner.pub").is_file() {
        return Ok(());
    }
    let raw = fs::read(cartridge_path).map_err(|e| format!("read {}: {e}", cartridge_path.display()))?;
    let parsed = parse_and_verify_cartridge(&raw)?;
    enforce_cartridge_trust_policy(
        &parsed.inspection.author_pubkey_hex,
        &parsed.inspection.author_fingerprint_hex,
        false,
        trust_policy,
    )
}

/// Live on-demand verification of one registered `WASIp2` tool: checks ML-DSA-65 signature,
/// recomputes `.wasm` and `.rs` `SHA-256` digests on disk, audits `0` net/FS WASI imports,
/// and re-executes every pinned regression test and persisted QuickCheck law (`hw_bus = None`).
pub fn verify_tool_proofs(store: &WasmToolStore, name: &str) -> Result<ToolVerifyReceipt, String> {
    let (entry, insp, wasm_bytes, src_opt) = store.read_verified_tool_bundle(name)?;
    let sb = Wasip2Sandbox::new()?;
    let verify_key = format!("__verify_{name}");
    let _ = sb.load_component_bytes(&verify_key, &wasm_bytes)?;
    prewarm_composed_callees(
        store,
        name,
        !insp.compose_imports.is_empty(),
        &wasm_bytes,
        src_opt.as_deref(),
    );

    let mut caps = Vec::new();
    for c in insp
        .compose_imports
        .iter()
        .chain(insp.blob_imports.iter())
        .chain(insp.hw_imports.iter())
    {
        if !caps.contains(c) {
            caps.push(c.clone());
        }
    }
    caps.sort();

    let limits = if !insp.blob_imports.is_empty() {
        WasmResourceLimits::compute()
    } else {
        WasmResourceLimits {
            max_fuel: 50_000_000,
            max_memory_mib: 64,
            max_wall_ms: 5_000,
        }
    };

    let mut max_fuel = 0u64;
    let mut total_exec_us = 0.0f64;
    for (idx, tc) in entry.test_cases.iter().enumerate() {
        let res = sb.run_tool_with_all_caps(
            &verify_key,
            &[],
            tc.input.as_bytes(),
            limits,
            None,
            Some(store.composer_handle()),
            Some(store.blob_reader_handle()),
            0,
        )?;
        total_exec_us += res.instantiate_us + res.run_us;
        max_fuel = max_fuel.max(res.fuel_used);
        if !res.ok {
            return Err(format!(
                "VerifyProofFailed({name}): test_case[{idx}] trapped: {:?}",
                res.trap
            ));
        }
        if !tc.expected_output_substr.is_empty()
            && !crate::wasm_guest_shims::output_satisfies_expectation(
                &res.stdout,
                &tc.expected_output_substr,
            )
        {
            return Err(format!(
                "VerifyProofFailed({name}): test_case[{idx}] stdout missing expected {:?}",
                tc.expected_output_substr
            ));
        }
    }

    let mut laws_checked = Vec::with_capacity(entry.quickcheck_laws.len());
    for law_spec in &entry.quickcheck_laws {
        let law = crate::wasm_laws::QuickCheckLaw::parse(law_spec)?;
        let qc = crate::wasm_laws::run_quickcheck_on_loaded(&sb, &verify_key, store, &law, 32)?;
        total_exec_us += qc.total_exec_us;
        max_fuel = max_fuel.max(qc.max_fuel);
        laws_checked.push(qc.law);
    }

    Ok(ToolVerifyReceipt {
        name: entry.name,
        version: entry.version,
        sha256: entry.sha256,
        byte_len: entry.byte_len,
        capabilities: caps,
        tests_run: entry.test_cases.len(),
        laws_checked,
        max_fuel,
        total_exec_us,
    })
}

/// Live on-demand verification across every registered `WASIp2` tool in `store`.
pub fn verify_all_tool_proofs(store: &WasmToolStore) -> Result<Vec<ToolVerifyReceipt>, String> {
    let names = store.list_tool_names();
    let mut receipts = Vec::with_capacity(names.len());
    for n in names {
        receipts.push(verify_tool_proofs(store, &n)?);
    }
    Ok(receipts)
}

pub fn format_verify_receipts(receipts: &[ToolVerifyReceipt]) -> String {
    let mut out = format!(
        "=== Askel WASIp2 Proof Audit ({} tool(s), ML-DSA-65 + SHA-256 + 0-net/0-FS + sandbox replay) ===\n",
        receipts.len()
    );
    for r in receipts {
        let short = &r.sha256[..12];
        let cap_lbl = if r.capabilities.is_empty() {
            "pure".to_string()
        } else {
            r.capabilities.join("+")
        };
        let laws_sfx = if !r.laws_checked.is_empty() {
            format!("  laws=[{}]", r.laws_checked.join(","))
        } else if r.tests_run == 0 {
            "  (static-only)".to_string()
        } else {
            String::new()
        };
        out.push_str(&format!(
            "  PASS  {:<20} v{:<2} {short}  {:>7} B  tests={:<2}  fuel={:<9}  exec={:>7.1} us  caps={cap_lbl}{laws_sfx}\n",
            r.name, r.version, r.byte_len, r.tests_run, r.max_fuel, r.total_exec_us
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_cartridge_transitive_compose_cas_tamper_and_cross_store_import() {
        let base = std::env::temp_dir().join(format!(
            "crucible-v56-crb-unit-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let store_a = WasmToolStore::open(base.join("store-a")).unwrap();
        let store_b = WasmToolStore::open(base.join("store-b")).unwrap();
        assert_ne!(store_a.owner_pubkey_hex(), store_b.owner_pubkey_hex());

        // Seed a CAS lookup table in Store A ONLY!
        let weights: Vec<u8> = [2.0f32, 3.0f32, 4.0f32, 5.0f32]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let cas_info = store_a.cas().put_bytes(&weights).unwrap();
        let sha = cas_info.sha256;

        // Forge leaf CAS-backed tool + composed top-level tool in Store A
        let leaf_src = format!(
            "fn main() {{\n    let w = askel_blobs::read_f32_le(\"{sha}\", 0, 4).unwrap();\n    let sum: f32 = w.iter().sum();\n    print!(\"sum={{sum:.1}}\");\n}}\n"
        );
        store_a
            .forge_tool("cas_leaf", "Sum 4 CAS floats", &leaf_src, "", "sum=14.0")
            .unwrap();
        let top_src = "fn main() {\n    let inner = askel_tools::call_str(\"cas_leaf\", \"\").unwrap();\n    print!(\"top({inner})\");\n}\n";
        store_a
            .forge_tool(
                "composed_top",
                "Call cas_leaf via compose",
                top_src,
                "",
                "top(sum=14.0)",
            )
            .unwrap();

        // Export ONLY `composed_top` -> must automatically bundle `cas_leaf` AND the CAS blob!
        let crb_path = base.join("stack.ask");
        let exp = export_cartridge_file(&store_a, &[String::from("composed_top")], &[], &crb_path)
            .unwrap();
        assert_eq!(exp.tools_packed, vec!["cas_leaf", "composed_top"]);
        assert_eq!(exp.cas_blobs_packed, vec![sha.clone()]);

        // 1-byte tamper anywhere in payload must fail closed with `PayloadTampered`
        let mut tampered = fs::read(&crb_path).unwrap();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        let err_tamper = inspect_cartridge_bytes(&tampered).unwrap_err();
        assert!(err_tamper.contains("PayloadTampered"), "{err_tamper}");

        // Importing onto Store B (different owner.key, 0 CAS blobs) without trust flag must reject!
        let err_untrusted = import_cartridge_file(
            &store_b,
            &crb_path,
            &CartridgeTrustPolicy::LocalOrTrustedOnly,
        )
        .unwrap_err();
        assert!(err_untrusted.contains("UntrustedAuthor"), "{err_untrusted}");
        assert!(!store_b.has_tool("composed_top"));

        // Importing onto Store B with exact `--trust-pubkey` restores CAS blob + both tools + passes proofs!
        let imp = import_cartridge_file(
            &store_b,
            &crb_path,
            &CartridgeTrustPolicy::TrustExpectedPubkey(store_a.owner_pubkey_hex()),
        )
        .unwrap();
        assert_eq!(imp.tools_imported, vec!["cas_leaf", "composed_top"]);
        assert_eq!(imp.cas_blobs_imported, vec![sha]);
        assert!(imp.total_tests_passed >= 2);

        let run_b = store_b.invoke_tool("composed_top", b"").unwrap();
        assert!(run_b.ok);
        assert_eq!(run_b.stdout, "top(sum=14.0)");

        let vr = verify_tool_proofs(&store_b, "composed_top").unwrap();
        assert_eq!(vr.tests_run, 1);

        let _ = fs::remove_dir_all(&base);
    }
}
