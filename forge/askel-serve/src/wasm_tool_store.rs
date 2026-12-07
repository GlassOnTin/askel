//! Shared Content-Addressed & FIPS 204 `ML-DSA-65`-Signed `W^X` `WASIp2` Tool Store (`V37`).
//!
//! Stores pure-Rust `wasm32-wasip2` components shared across all Askel workspaces:
//! - Storage root: `ASKEL_TOOLS_DIR` -> `$XDG_DATA_HOME/askel/tools` -> `~/.local/share/askel/tools`.
//! - Local owner ML-DSA-65 seed (`owner.key`, `0600`) + public key (`owner.pub`) loaded into `TrustedKeyStore`.
//! - Content-addressed immutable blobs (`blobs/<sha256>.wasm`) + atomic `index.json` with ML-DSA-65
//!   signatures over `"askel-wasm-tool-v2\n..."`.
//! - Fail-closed verification on every `invoke_wasm_tool`: ML-DSA-65 signature + `TrustedKeyStore` +
//!   recomputed SHA-256 (`DigestMismatch` on 1-byte tamper) + static `0`-net/`0`-FS WASI import audit
//!   + resident precompiled `Wasip2Sandbox` execution (`0` `rwxp`, `10M` fuel, `16 MiB`, `500 ms`).
//! - Contained offline `forge_wasm_tool`: compiles zero-dependency Rust `fn main()` inside unprivileged
//!   `bwrap --unshare-all`, audits `0` net/FS imports, self-tests under fuel/memory caps, ML-DSA-65-signs,
//!   and registers across all workspaces.

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::io::Read;
use std::ops::Deref;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

use askel_runtime::sandbox::{
    inspect_proc_self_maps, BlobReader, HwBusCapability, ProcessMapsAudit, ToolComposer,
    WasmResourceLimits, WasmStaticInspection, Wasip2Sandbox,
};
use askel_runtime::sha256::{digest_to_hex, sha256_bytes};
use askel_runtime::sigil::{
    decode_hex, pubkey_fingerprint_hex, verify_mldsa65_signature, AuthorKeypair, TrustedKeyStore,
};
use serde_json::{json, Value};

pub use crate::wasm_cas::{normalize_sha256_hex, CasBlobInfo, CasBlobStore};
pub use crate::wasm_guest_shims::{
    compile_rust_to_wasip2_contained, discover_wasm_rustc, WasmToolchain,
    GUEST_ASKEL_BLOBS_SHIM, GUEST_ASKEL_HW_SHIM, GUEST_ASKEL_TOOLS_SHIM,
};
use crate::wasm_laws::{
    builtin_seed_specs, run_quickcheck_on_loaded, ArrowSig, PureComposeMemo, QuickCheckLaw,
    MEMO_HIT_FUEL_COST,
};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

const MAX_TOOL_TEST_CASES: usize = 32;
const MAX_INSPECT_SOURCE_LINES: usize = 160;
const MAX_INSPECT_SOURCE_BYTES: usize = 6_144;

/// Deterministic `stdin -> expected stdout substring` regression test case for a `WASIp2` tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmToolTestCase {
    pub input: String,
    pub expected_output_substr: String,
}

/// Full meta-inspection snapshot of a registered `WASIp2` tool (`V42`).
#[derive(Debug, Clone)]
pub struct WasmToolInspection {
    pub entry: WasmToolEntry,
    pub static_inspection: WasmStaticInspection,
    pub rust_source: Option<String>,
}

/// Signed metadata entry stored in `<tools_dir>/index.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmToolEntry {
    pub name: String,
    pub description: String,
    pub sha256: String,
    pub byte_len: usize,
    pub author_pubkey_hex: String,
    pub signature_hex: String,
    pub sig_version: u8,
    pub version: u32,
    pub source_sha256: Option<String>,
    pub prev_sha256: Option<String>,
    pub max_selftest_fuel: u64,
    pub test_cases: Vec<WasmToolTestCase>,
    pub quickcheck_laws: Vec<String>,
}

/// Telemetry and output from a verified `invoke_wasm_tool` execution.
#[derive(Debug, Clone)]
pub struct WasmToolExecOutcome {
    pub name: String,
    pub sha256: String,
    pub byte_len: usize,
    pub ok: bool,
    pub trap: Option<String>,
    pub stdout: String,
    pub stdout_bytes: Vec<u8>,
    pub stderr: String,
    pub verify_us: f64,
    pub instantiate_us: f64,
    pub run_us: f64,
    pub exec_us: f64,
    pub fuel_used: u64,
    pub cache_hit: bool,
}

/// Result of compiling, auditing, self-testing, signing, and storing a forged `WASIp2` tool.
#[derive(Debug, Clone)]
pub struct ForgeOutcome {
    pub entry: WasmToolEntry,
    pub inspection: WasmStaticInspection,
    pub compile_ms: f64,
    pub aot_ms: f64,
    pub selftest_us: f64,
    pub selftest_stdout: String,
    pub selftest_ppm: Option<(u32, u32, Vec<u8>)>,
    pub max_selftest_fuel: u64,
    pub prior_test_cases: usize,
    pub total_test_cases: usize,
    pub upgraded_from: Option<String>,
    pub containment: String,
}

/// Resolve the default shared WASIp2 tool store directory without hardcoded user paths.
pub fn default_tools_dir() -> PathBuf {
    if let Ok(v) = crate::askel_env("TOOLS_DIR") {
        let t = v.trim();
        if !t.is_empty() {
            return PathBuf::from(t);
        }
    }
    if let Ok(xdg) = env::var("XDG_DATA_HOME") {
        let t = xdg.trim();
        if !t.is_empty() {
            return PathBuf::from(t).join("askel/tools");
        }
    }
    if let Ok(home) = env::var("HOME") {
        let t = home.trim();
        if !t.is_empty() {
            return PathBuf::from(t).join(".local/share/askel/tools");
        }
    }
    env::temp_dir().join("askel-tools")
}

/// Validate a shared tool name (`[a-z0-9_-]{1,48}`, leading ASCII alphanumeric).
pub fn validate_tool_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > 48 {
        return Err(format!(
            "InvalidToolName: tool name '{name}' must be 1..=48 characters"
        ));
    }
    let bytes = name.as_bytes();
    if !bytes[0].is_ascii_lowercase() && !bytes[0].is_ascii_digit() {
        return Err(format!(
            "InvalidToolName: tool name '{name}' must start with [a-z0-9]"
        ));
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_' || *b == b'-')
    {
        return Err(format!(
            "InvalidToolName: tool name '{name}' may only contain [a-z0-9_-]"
        ));
    }
    Ok(())
}

/// Canonical `v1` signing payload for legacy binary-only shared `WASIp2` tool entries.
pub fn canonical_tool_sign_message(name: &str, sha256: &str, description: &str) -> Vec<u8> {
    format!("askel-wasm-tool-v1\n{name}\n{sha256}\n{description}").into_bytes()
}

/// Deterministic SHA-256 hex digest over an ordered slice of `WasmToolTestCase` items.
pub fn canonical_test_cases_sha256(cases: &[WasmToolTestCase]) -> String {
    let arr: Vec<Value> = cases
        .iter()
        .map(|c| {
            json!({
                "expected_output_substr": c.expected_output_substr,
                "input": c.input,
            })
        })
        .collect();
    digest_to_hex(&sha256_bytes(arr.iter().map(Value::to_string).collect::<Vec<_>>().join("\n").as_bytes()))
}

/// Canonical `v2` signing payload binding `.wasm` digest, `.rs` source digest, rollback lineage,
/// version counter, and cumulative regression test suite under ML-DSA-65 (`V42`).
pub fn canonical_tool_sign_message_v2(
    name: &str,
    sha256: &str,
    description: &str,
    version: u32,
    source_sha256: Option<&str>,
    prev_sha256: Option<&str>,
    test_cases: &[WasmToolTestCase],
) -> Vec<u8> {
    let tests_sha = canonical_test_cases_sha256(test_cases);
    format!(
        "askel-wasm-tool-v2\n{name}\n{sha256}\n{description}\nv={version}\nsrc={}\nprev={}\ntests={tests_sha}",
        source_sha256.unwrap_or("-"),
        prev_sha256.unwrap_or("-"),
    )
    .into_bytes()
}

/// Shared content-addressed, ML-DSA-65-signed `W^X` `WASIp2` tool store.
#[derive(Clone)]
pub struct WasmToolStore {
    inner: Arc<WasmToolStoreInner>,
}

pub struct WasmToolStoreInner {
    self_weak: Weak<WasmToolStoreInner>,
    root_dir: PathBuf,
    blobs_dir: PathBuf,
    sources_dir: PathBuf,
    meta_dir: PathBuf,
    aot_dir: PathBuf,
    aot_mac_key: [u8; 32],
    index_path: PathBuf,
    cas: Arc<CasBlobStore>,
    keypair: AuthorKeypair,
    trusted_keys: TrustedKeyStore,
    sandbox: Wasip2Sandbox,
    /// Maps loaded tool name -> precompiled SHA-256 hex inside `self.sandbox`.
    loaded_sha: Mutex<HashMap<String, String>>,
    forge_count: AtomicU64,
    store_epoch: AtomicU64,
    compose_memo: PureComposeMemo,
}

impl Deref for WasmToolStore {
    type Target = WasmToolStoreInner;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl ToolComposer for WasmToolStoreInner {
    fn call_composed(
        &self,
        target: &str,
        input: &[u8],
        fuel_budget: u64,
        depth: u32,
    ) -> Result<(Vec<u8>, u64), String> {
        let store = WasmToolStore {
            inner: self
                .self_weak
                .upgrade()
                .ok_or_else(|| "ToolStoreDropped".to_string())?,
        };
        let t = target.trim();
        if t.is_empty() {
            return Err("InvalidComposeTarget: empty target".into());
        }
        let (sandbox_key, resolved_sha, is_pure_no_hw, has_cas) =
            if let Some((opt_name, sha)) = t.split_once('@') {
                if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(format!(
                        "InvalidComposeDigest: expected 64-char hex sha256 after '@', got '{sha}'"
                    ));
                }
                let sha_lc = sha.to_ascii_lowercase();
                let label = if opt_name.is_empty() {
                    "@blob"
                } else {
                    validate_tool_name(opt_name)?;
                    opt_name
                };
                let wasm_bytes = store.verify_and_read_blob(label, &sha_lc)?;
                let cas_flag = wasm_bytes.windows(16).any(|w| w == b"askel:blobs/cas@");
                let pure_flag = !wasm_bytes.windows(13).any(|w| w == b"askel:hw/bus@");
                let key = format!("@blob_{sha_lc}");
                let already = self
                    .loaded_sha
                    .lock()
                    .ok()
                    .and_then(|g| g.get(&key).cloned())
                    .map(|s| s == sha_lc)
                    .unwrap_or(false);
                if !already {
                    let _ = store.load_or_compile_aot(&key, &sha_lc, &wasm_bytes)?;
                    if let Ok(mut g) = self.loaded_sha.lock() {
                        g.insert(key.clone(), sha_lc.clone());
                    }
                }
                (key, sha_lc, pure_flag, cas_flag)
            } else {
                validate_tool_name(t)?;
                let map = store.read_index_map()?;
                let entry = map.get(t).ok_or_else(|| {
                    format!("ToolNotFound: shared WASIp2 tool '{t}' is not registered")
                })?;
                store.verify_entry_signature(entry)?;
                let wasm_bytes = store.verify_and_read_blob(t, &entry.sha256)?;
                let cas_flag = wasm_bytes.windows(16).any(|w| w == b"askel:blobs/cas@");
                let pure_flag = !wasm_bytes.windows(13).any(|w| w == b"askel:hw/bus@");
                let already = self
                    .loaded_sha
                    .lock()
                    .ok()
                    .and_then(|g| g.get(t).cloned())
                    .map(|s| s == entry.sha256)
                    .unwrap_or(false);
                if !already {
                    let _ = store.load_or_compile_aot(t, &entry.sha256, &wasm_bytes)?;
                    if let Ok(mut g) = self.loaded_sha.lock() {
                        g.insert(t.to_string(), entry.sha256.clone());
                    }
                }
                (t.to_string(), entry.sha256.clone(), pure_flag, cas_flag)
            };

        let epoch = self.store_epoch.load(Ordering::Acquire);
        if is_pure_no_hw {
            if let Some(cached) = self.compose_memo.lookup(epoch, &resolved_sha, input) {
                if fuel_budget < MEMO_HIT_FUEL_COST {
                    return Err(format!(
                        "ComposedToolTrapped({t}): trap=Some(\"OutOfFuel\") stderr="
                    ));
                }
                return Ok((cached, MEMO_HIT_FUEL_COST));
            }
        }

        let base_limits = if has_cas {
            WasmResourceLimits::compute()
        } else {
            WasmResourceLimits {
                max_wall_ms: 2_000,
                ..WasmResourceLimits::default()
            }
        };
        let limits = WasmResourceLimits {
            max_fuel: fuel_budget.max(1),
            ..base_limits
        };
        // Zero ambient hardware escalation: composed inner calls never inherit `hw_bus`.
        let res = self.sandbox.run_tool_with_all_caps(
            &sandbox_key,
            &[],
            input,
            limits,
            None,
            Some(store.composer_handle()),
            Some(store.blob_reader_handle()),
            depth,
        )?;
        if !res.ok {
            return Err(format!(
                "ComposedToolTrapped({t}): trap={:?} stderr={}",
                res.trap,
                res.stderr.trim()
            ));
        }
        if is_pure_no_hw {
            self.compose_memo
                .insert(epoch, &resolved_sha, input, &res.stdout_bytes);
        }
        Ok((res.stdout_bytes, res.fuel_used))
    }
}

impl WasmToolStore {
    /// Open or initialize the shared tool store at `root_dir`, persisting local owner ML-DSA-65
    /// keys (`owner.key` `0600` + `owner.pub`) and seeding built-in artifacts when present.
    pub fn open(root_dir: PathBuf) -> Result<Self, String> {
        let blobs_dir = root_dir.join("blobs");
        let sources_dir = root_dir.join("sources");
        let meta_dir = root_dir.join("meta");
        let aot_dir = root_dir.join("aot");
        for dir in [&blobs_dir, &sources_dir, &meta_dir, &aot_dir] {
            fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
        }

        let key_path = root_dir.join("owner.key");
        let pub_path = root_dir.join("owner.pub");
        let (owner_seed, keypair) = if key_path.is_file() {
            let hex = fs::read_to_string(&key_path)
                .map_err(|e| format!("read {}: {e}", key_path.display()))?;
            let bytes = decode_hex(hex.trim())
                .map_err(|e| format!("corrupt {}: {e}", key_path.display()))?;
            let seed: [u8; 32] = bytes
                .try_into()
                .map_err(|_| format!("{} must be 32 bytes (64 hex chars)", key_path.display()))?;
            (seed, AuthorKeypair::from_seed(seed))
        } else {
            let mut seed = [0u8; 32];
            let mut f = fs::File::open("/dev/urandom")
                .map_err(|e| format!("open /dev/urandom for owner.key: {e}"))?;
            f.read_exact(&mut seed)
                .map_err(|e| format!("read /dev/urandom for owner.key: {e}"))?;
            let kp = AuthorKeypair::from_seed(seed);
            let mut hex = String::with_capacity(64);
            for b in seed {
                hex.push_str(&format!("{b:02x}"));
            }
            fs::write(&key_path, &hex)
                .map_err(|e| format!("write {}: {e}", key_path.display()))?;
            let _ = fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600));
            fs::write(&pub_path, kp.public_key_hex())
                .map_err(|e| format!("write {}: {e}", pub_path.display()))?;
            (seed, kp)
        };
        let aot_mac_key = crate::wasm_guest_shims::derive_aot_mac_key(&owner_seed);

        let expected_pub = keypair.public_key_hex();
        let existing_pub = fs::read_to_string(&pub_path).ok();
        if existing_pub.as_deref().map(str::trim) != Some(expected_pub.as_str()) {
            fs::write(&pub_path, &expected_pub)
                .map_err(|e| format!("write {}: {e}", pub_path.display()))?;
        }

        let mut trusted_keys = TrustedKeyStore::new();
        trusted_keys.add_trusted_key(keypair.public_key_hex(), "local-owner")?;

        let cas = Arc::new(CasBlobStore::open(root_dir.join("cas"))?);
        let sandbox = Wasip2Sandbox::new()?;
        let index_path = root_dir.join("index.json");
        let store = Self {
            inner: Arc::new_cyclic(|weak| WasmToolStoreInner {
                self_weak: weak.clone(),
                root_dir,
                blobs_dir,
                sources_dir,
                meta_dir,
                aot_dir,
                aot_mac_key,
                index_path,
                cas,
                keypair,
                trusted_keys,
                sandbox,
                loaded_sha: Mutex::new(HashMap::new()),
                forge_count: AtomicU64::new(0),
                store_epoch: AtomicU64::new(1),
                compose_memo: PureComposeMemo::new(),
            }),
        };
        store.seed_builtin_artifacts();
        Ok(store)
    }

    pub fn composer_handle(&self) -> Arc<dyn ToolComposer> {
        Arc::clone(&self.inner) as Arc<dyn ToolComposer>
    }

    pub fn cas(&self) -> &Arc<CasBlobStore> {
        &self.cas
    }

    pub fn blob_reader_handle(&self) -> Arc<dyn BlobReader> {
        Arc::clone(&self.cas) as Arc<dyn BlobReader>
    }

    pub fn open_default() -> Result<Self, String> {
        Self::open(default_tools_dir())
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn owner_pubkey_hex(&self) -> String {
        self.keypair.public_key_hex()
    }

    pub fn owner_fingerprint_hex(&self) -> String {
        self.keypair.public_key_fingerprint_hex()
    }

    pub(crate) fn sign_owner_message(&self, msg: &[u8]) -> (Vec<u8>, String, String, String) {
        let pk_bytes = self.keypair.public_key_bytes();
        let fp_hex = pubkey_fingerprint_hex(&pk_bytes);
        (
            pk_bytes,
            self.keypair.public_key_hex(),
            fp_hex,
            self.keypair.sign_bytes(msg),
        )
    }

    pub fn is_trusted_author(&self, pubkey_hex: &str) -> bool {
        self.trusted_keys.is_trusted(pubkey_hex)
    }

    pub(crate) fn sandbox_ref(&self) -> &Wasip2Sandbox {
        &self.sandbox
    }

    pub(crate) fn load_or_compile_aot(
        &self,
        sandbox_key: &str,
        wasm_sha256: &str,
        wasm_bytes: &[u8],
    ) -> Result<f64, String> {
        if let Some(cwasm) = crate::wasm_guest_shims::read_authenticated_aot_cwasm(
            &self.aot_dir,
            &self.aot_mac_key,
            wasm_sha256,
        ) {
            // SAFETY: `cwasm` passed `O_NOFOLLOW` regular-file checks and constant-time RFC 2104
            // `HMAC-SHA256` authentication under this store's `0600` owner secret bound to `wasm_sha256`.
            if let Ok((_, _, ms)) =
                unsafe { self.sandbox.load_authenticated_cwasm(sandbox_key, wasm_bytes.len(), &cwasm) }
            {
                return Ok(ms);
            }
        }
        let _ = self.audit_wasm_bytes(wasm_bytes)?;
        let (cwasm, _, ms) = self.sandbox.precompile_and_load_with_cwasm(sandbox_key, wasm_bytes)?;
        crate::wasm_guest_shims::write_authenticated_aot_cwasm(
            &self.aot_dir,
            &self.aot_mac_key,
            wasm_sha256,
            &cwasm,
        );
        Ok(ms)
    }

    pub(crate) fn ensure_tool_prewarmed(
        &self,
        name: &str,
    ) -> Result<(WasmToolEntry, bool, Vec<u8>, Option<String>), String> {
        validate_tool_name(name)?;
        let map = self.read_index_map()?;
        let entry = map
            .get(name)
            .cloned()
            .ok_or_else(|| format!("ToolNotFound: shared WASIp2 tool '{name}' is not registered"))?;
        self.verify_entry_signature(&entry)?;
        let wasm_bytes = self.verify_and_read_blob(name, &entry.sha256)?;
        let src = self.verify_and_read_source(name, &entry.sha256, entry.source_sha256.as_deref())?;
        let has_compose = wasm_bytes.windows(12).any(|w| w == b"askel:tools/");
        let already = self
            .loaded_sha
            .lock()
            .ok()
            .and_then(|g| g.get(name).cloned())
            .is_some_and(|s| s == entry.sha256);
        if !already {
            let _ = self.load_or_compile_aot(name, &entry.sha256, &wasm_bytes)?;
            if let Ok(mut g) = self.loaded_sha.lock() {
                g.insert(name.to_string(), entry.sha256.clone());
            }
        }
        Ok((entry, has_compose, wasm_bytes, src))
    }

    pub fn read_verified_entry_and_blob(
        &self,
        name: &str,
    ) -> Result<(WasmToolEntry, Vec<u8>), String> {
        validate_tool_name(name)?;
        let map = self.read_index_map()?;
        let entry = map
            .get(name)
            .cloned()
            .ok_or_else(|| format!("ToolNotFound: shared WASIp2 tool '{name}' is not registered"))?;
        self.verify_entry_signature(&entry)?;
        let wasm_bytes = self.verify_and_read_blob(name, &entry.sha256)?;
        Ok((entry, wasm_bytes))
    }

    pub fn read_verified_tool_bundle(
        &self,
        name: &str,
    ) -> Result<(WasmToolEntry, WasmStaticInspection, Vec<u8>, Option<String>), String> {
        let (entry, wasm_bytes) = self.read_verified_entry_and_blob(name)?;
        let insp = self.audit_wasm_bytes(&wasm_bytes)?;
        let src = self.verify_and_read_source(name, &entry.sha256, entry.source_sha256.as_deref())?;
        Ok((entry, insp, wasm_bytes, src))
    }

    pub fn forge_count(&self) -> u64 {
        self.forge_count.load(Ordering::Relaxed)
    }

    pub fn compose_memo_stats(&self) -> (u64, u64, usize, usize) {
        self.compose_memo.stats()
    }

    pub fn proc_maps_audit() -> Result<ProcessMapsAudit, String> {
        inspect_proc_self_maps()
    }

    /// Snapshot the signed active tool index (`name -> WasmToolEntry`) for CoW design branches.
    pub fn snapshot_tool_pins(&self) -> Result<BTreeMap<String, WasmToolEntry>, String> {
        self.read_index_map()
    }

    /// Atomically restore a previously snapshotted signed tool index, re-verifying every ML-DSA-65
    /// signature and invalidating in-memory `loaded_sha` caches so reverted tools reload cleanly.
    pub fn restore_tool_pins(&self, pins: &BTreeMap<String, WasmToolEntry>) -> Result<(), String> {
        for entry in pins.values() {
            self.verify_entry_signature(entry)?;
        }
        self.write_index_map_atomic(pins)?;
        self.store_epoch.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut g) = self.loaded_sha.lock() {
            g.clear();
        }
        Ok(())
    }

    fn seed_builtin_artifacts(&self) {
        let existing = self.read_index_map().unwrap_or_default();
        if crate::wasm_guest_shims::all_builtins_already_seeded(&existing) {
            return;
        }
        for spec in builtin_seed_specs() {
            let builtin_sha = digest_to_hex(&sha256_bytes(&spec.wasm_bytes));
            if let Some(cur) = existing.get(spec.name) {
                // Keep any custom/upgraded tool untouched; only backfill v2 source+tests when
                // the entry still points at the exact built-in binary without provenance.
                if cur.sha256 != builtin_sha || cur.source_sha256.is_some() {
                    continue;
                }
            }
            let _ = self.register_signed_version(
                spec.name, spec.description, &spec.wasm_bytes, spec.rust_source.as_deref(),
                None, 1, spec.max_selftest_fuel, &spec.test_cases, &[], false,
            );
        }
    }

    fn parse_test_cases_json(val: Option<&Value>) -> Vec<WasmToolTestCase> {
        val.and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|tc| WasmToolTestCase {
                        input: tc.get("input").and_then(Value::as_str).unwrap_or("").to_string(),
                        expected_output_substr: tc
                            .get("expected_output_substr")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn test_cases_to_json(cases: &[WasmToolTestCase]) -> Vec<Value> {
        cases
            .iter()
            .map(|c| {
                json!({
                    "input": c.input,
                    "expected_output_substr": c.expected_output_substr,
                })
            })
            .collect()
    }

    fn parse_string_vec_json(val: Option<&Value>) -> Vec<String> {
        val.and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
            .unwrap_or_default()
    }

    fn read_index_map(&self) -> Result<BTreeMap<String, WasmToolEntry>, String> {
        if !self.index_path.exists() {
            return Ok(BTreeMap::new());
        }
        let raw = fs::read_to_string(&self.index_path)
            .map_err(|e| format!("read {}: {e}", self.index_path.display()))?;
        let doc: Value = serde_json::from_str(&raw)
            .map_err(|e| format!("parse {}: {e}", self.index_path.display()))?;
        let mut map = BTreeMap::new();
        if let Some(arr) = doc.get("tools").and_then(Value::as_array) {
            for item in arr {
                let s_field = |k: &str| item.get(k).and_then(Value::as_str).unwrap_or("").to_string();
                let opt_s = |k: &str| item.get(k).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
                let entry = WasmToolEntry {
                    name: s_field("name"),
                    description: s_field("description"),
                    sha256: s_field("sha256"),
                    byte_len: item.get("byte_len").and_then(Value::as_u64).unwrap_or(0) as usize,
                    author_pubkey_hex: s_field("author_pubkey_hex"),
                    signature_hex: s_field("signature_hex"),
                    sig_version: item.get("sig_version").and_then(Value::as_u64).unwrap_or(1) as u8,
                    version: item.get("version").and_then(Value::as_u64).unwrap_or(1).max(1) as u32,
                    source_sha256: opt_s("source_sha256"),
                    prev_sha256: opt_s("prev_sha256"),
                    max_selftest_fuel: item.get("max_selftest_fuel").and_then(Value::as_u64).unwrap_or(0),
                    test_cases: Self::parse_test_cases_json(item.get("test_cases")),
                    quickcheck_laws: Self::parse_string_vec_json(item.get("quickcheck_laws")),
                };
                if !entry.name.is_empty() {
                    map.insert(entry.name.clone(), entry);
                }
            }
        }
        Ok(map)
    }

    fn write_index_map_atomic(&self, map: &BTreeMap<String, WasmToolEntry>) -> Result<(), String> {
        let arr: Vec<Value> = map
            .values()
            .map(|e| {
                json!({
                    "name": e.name,
                    "description": e.description,
                    "sha256": e.sha256,
                    "byte_len": e.byte_len,
                    "author_pubkey_hex": e.author_pubkey_hex,
                    "signature_hex": e.signature_hex,
                    "sig_version": e.sig_version,
                    "version": e.version,
                    "source_sha256": e.source_sha256,
                    "prev_sha256": e.prev_sha256,
                    "max_selftest_fuel": e.max_selftest_fuel,
                    "test_cases": Self::test_cases_to_json(&e.test_cases),
                    "quickcheck_laws": e.quickcheck_laws,
                })
            })
            .collect();
        let doc = json!({
            "schema_version": "askel.wasm-tools.v2",
            "tools": arr,
        });
        let tmp_id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self
            .root_dir
            .join(format!("index.json.tmp.{}.{tmp_id}", std::process::id()));
        fs::write(&tmp_path, serde_json::to_string_pretty(&doc).unwrap_or_else(|_| doc.to_string()))
            .map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, &self.index_path)
            .map_err(|e| format!("rename {} -> {}: {e}", tmp_path.display(), self.index_path.display()))
    }

    fn write_file_atomic(target: &Path, bytes: &[u8]) -> Result<(), String> {
        let tmp_id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let parent = target.parent().unwrap_or_else(|| Path::new("."));
        let fname = target
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("blob");
        let tmp_path = parent.join(format!("{fname}.tmp.{}.{tmp_id}", std::process::id()));
        fs::write(&tmp_path, bytes).map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, target)
            .map_err(|e| format!("rename {} -> {}: {e}", tmp_path.display(), target.display()))
    }

    fn verify_entry_signature(&self, entry: &WasmToolEntry) -> Result<(), String> {
        if !self.trusted_keys.is_trusted(&entry.author_pubkey_hex) {
            return Err(format!(
                "UntrustedAuthor: key '{}' for tool '{}' is not in TrustedKeyStore",
                entry.author_pubkey_hex, entry.name
            ));
        }
        let msg = if entry.sig_version <= 1 {
            canonical_tool_sign_message(&entry.name, &entry.sha256, &entry.description)
        } else {
            canonical_tool_sign_message_v2(
                &entry.name,
                &entry.sha256,
                &entry.description,
                entry.version,
                entry.source_sha256.as_deref(),
                entry.prev_sha256.as_deref(),
                &entry.test_cases,
            )
        };
        verify_mldsa65_signature(&entry.author_pubkey_hex, &msg, &entry.signature_hex)
    }

    fn verify_and_read_blob(&self, name: &str, sha256: &str) -> Result<Vec<u8>, String> {
        let blob_path = self.blobs_dir.join(format!("{sha256}.wasm"));
        let wasm_bytes = fs::read(&blob_path)
            .map_err(|e| format!("DigestMismatch: missing blob {}: {e}", blob_path.display()))?;
        let actual_sha = digest_to_hex(&sha256_bytes(&wasm_bytes));
        if actual_sha != sha256 {
            return Err(format!(
                "DigestMismatch: tool '{name}' blob sha256 {actual_sha} != signed {sha256}"
            ));
        }
        Ok(wasm_bytes)
    }

    fn verify_and_read_source(
        &self,
        name: &str,
        wasm_sha256: &str,
        expected_source_sha: Option<&str>,
    ) -> Result<Option<String>, String> {
        let Some(exp_sha) = expected_source_sha else {
            return Ok(None);
        };
        let src_path = self.sources_dir.join(format!("{wasm_sha256}.rs"));
        let src_bytes = fs::read(&src_path).map_err(|e| {
            format!(
                "SourceDigestMismatch: missing source {} for tool '{name}': {e}",
                src_path.display()
            )
        })?;
        let actual_sha = digest_to_hex(&sha256_bytes(&src_bytes));
        if actual_sha != exp_sha {
            return Err(format!(
                "SourceDigestMismatch: tool '{name}' source sha256 {actual_sha} != signed {exp_sha}"
            ));
        }
        let src_text = String::from_utf8(src_bytes)
            .map_err(|e| format!("SourceDigestMismatch: non-UTF8 source for '{name}': {e}"))?;
        Ok(Some(src_text))
    }

    /// Audit a `.wasm` binary strictly: must be a `wasip2_component` with `0` network and `0` FS imports.
    pub fn audit_wasm_bytes(&self, wasm_bytes: &[u8]) -> Result<WasmStaticInspection, String> {
        let insp = self.sandbox.inspect_binary_imports_exports(wasm_bytes)?;
        if insp.kind != "wasip2_component" {
            return Err(format!(
                "PolicyDenied: tool must be a wasip2_component, got {}",
                insp.kind
            ));
        }
        if !insp.network_imports.is_empty() {
            return Err(format!(
                "PolicyDenied: forbidden network WASI imports: {:?}",
                insp.network_imports
            ));
        }
        if !insp.filesystem_imports.is_empty() {
            return Err(format!(
                "PolicyDenied: forbidden filesystem WASI imports: {:?}",
                insp.filesystem_imports
            ));
        }
        Ok(insp)
    }

    #[allow(clippy::too_many_arguments)]
    fn register_signed_version(
        &self,
        name: &str,
        description: &str,
        wasm_bytes: &[u8],
        rust_source: Option<&str>,
        prev_sha256: Option<String>,
        version: u32,
        max_selftest_fuel: u64,
        test_cases: &[WasmToolTestCase],
        quickcheck_laws: &[String],
        precompile_now: bool,
    ) -> Result<(WasmToolEntry, WasmStaticInspection, f64), String> {
        validate_tool_name(name)?;
        let insp = self.audit_wasm_bytes(wasm_bytes)?;
        let sha256 = digest_to_hex(&sha256_bytes(wasm_bytes));
        let source_sha256 = rust_source.map(|s| digest_to_hex(&sha256_bytes(s.as_bytes())));

        let blob_path = self.blobs_dir.join(format!("{sha256}.wasm"));
        if !blob_path.exists() {
            Self::write_file_atomic(&blob_path, wasm_bytes)?;
        }
        if let Some(src) = rust_source {
            let src_path = self.sources_dir.join(format!("{sha256}.rs"));
            Self::write_file_atomic(&src_path, src.as_bytes())?;
        }

        let meta_doc = json!({
            "description": description,
            "version": version,
            "source_sha256": source_sha256,
            "prev_sha256": prev_sha256,
            "max_selftest_fuel": max_selftest_fuel,
            "test_cases": Self::test_cases_to_json(test_cases),
            "quickcheck_laws": quickcheck_laws,
        });
        let meta_path = self.meta_dir.join(format!("{sha256}.json"));
        Self::write_file_atomic(
            &meta_path,
            serde_json::to_string_pretty(&meta_doc)
                .unwrap_or_else(|_| meta_doc.to_string())
                .as_bytes(),
        )?;

        let sign_msg = canonical_tool_sign_message_v2(
            name,
            &sha256,
            description,
            version,
            source_sha256.as_deref(),
            prev_sha256.as_deref(),
            test_cases,
        );
        let signature_hex = self.keypair.sign_bytes(&sign_msg);
        let entry = WasmToolEntry {
            name: name.to_string(),
            description: description.to_string(),
            sha256: sha256.clone(),
            byte_len: wasm_bytes.len(),
            author_pubkey_hex: self.keypair.public_key_hex(),
            signature_hex,
            sig_version: 2,
            version,
            source_sha256,
            prev_sha256,
            max_selftest_fuel,
            test_cases: test_cases.to_vec(),
            quickcheck_laws: quickcheck_laws.to_vec(),
        };

        let aot_ms = if precompile_now {
            let (cwasm, _, ms) = self.sandbox.precompile_and_load_with_cwasm(name, wasm_bytes)?;
            crate::wasm_guest_shims::write_authenticated_aot_cwasm(
                &self.aot_dir,
                &self.aot_mac_key,
                &sha256,
                &cwasm,
            );
            if let Ok(mut g) = self.loaded_sha.lock() {
                g.insert(name.to_string(), sha256);
            }
            ms
        } else {
            0.0
        };

        let mut map = self.read_index_map()?;
        map.insert(name.to_string(), entry.clone());
        self.write_index_map_atomic(&map)?;
        self.store_epoch.fetch_add(1, Ordering::AcqRel);
        Ok((entry, insp, aot_ms))
    }

    /// List all registered tools from `index.json` in deterministic name order.
    pub fn list_tools(&self) -> Result<Vec<WasmToolEntry>, String> {
        Ok(self.read_index_map()?.into_values().collect())
    }

    /// List `(name, description)` pairs suitable for `agent-orchestrator.wasm`'s `init_interactive`.
    pub fn list_name_descriptions(&self) -> Vec<(String, String)> {
        self.list_tools()
            .unwrap_or_default()
            .into_iter()
            .map(|e| (e.name, e.description))
            .collect()
    }

    /// Returns `true` when `name` is currently registered in `<tools_dir>/index.json`.
    pub fn has_tool(&self, name: &str) -> bool {
        self.read_index_map()
            .map(|m| m.contains_key(name))
            .unwrap_or(false)
    }

    /// Return sorted registered tool names for passing into `agent-orchestrator.wasm`.
    pub fn list_tool_names(&self) -> Vec<String> {
        self.list_tools()
            .unwrap_or_default()
            .into_iter()
            .map(|e| e.name)
            .collect()
    }

    /// Fail-closed verification + warm resident execution of registered `WASIp2` tool `name`
    /// with zero hardware bus authority.
    pub fn invoke_tool(
        &self,
        name: &str,
        stdin_bytes: &[u8],
    ) -> Result<WasmToolExecOutcome, String> {
        self.invoke_tool_with_hw_bus(name, stdin_bytes, None)
    }

    /// Fail-closed verification + warm resident execution of registered `WASIp2` tool `name`
    /// with an optional capability-granted [`HwBusCapability`] handle.
    pub fn invoke_tool_with_hw_bus(
        &self,
        name: &str,
        stdin_bytes: &[u8],
        hw_bus: Option<Arc<dyn HwBusCapability>>,
    ) -> Result<WasmToolExecOutcome, String> {
        let limits = WasmResourceLimits {
            max_fuel: 50_000_000,
            ..WasmResourceLimits::default()
        };
        self.invoke_tool_with_options(name, &[], stdin_bytes, limits, hw_bus)
    }

    /// Fail-closed verification + warm resident execution of registered `WASIp2` tool `name`
    /// with explicit CLI arguments, [`WasmResourceLimits`] (e.g. [`WasmResourceLimits::compute`]),
    /// and optional [`HwBusCapability`].
    pub fn invoke_tool_with_options(
        &self,
        name: &str,
        args: &[&str],
        stdin_bytes: &[u8],
        limits: WasmResourceLimits,
        hw_bus: Option<Arc<dyn HwBusCapability>>,
    ) -> Result<WasmToolExecOutcome, String> {
        let t_ver = Instant::now();
        validate_tool_name(name)?;
        let map = self.read_index_map()?;
        let entry = map
            .get(name)
            .ok_or_else(|| format!("ToolNotFound: shared WASIp2 tool '{name}' is not registered"))?;

        self.verify_entry_signature(entry)?;
        let wasm_bytes = self.verify_and_read_blob(name, &entry.sha256)?;

        let already_loaded = self
            .loaded_sha
            .lock()
            .ok()
            .and_then(|g| g.get(name).cloned())
            .map(|s| s == entry.sha256)
            .unwrap_or(false);

        if !already_loaded {
            let has_compose = wasm_bytes.windows(12).any(|w| w == b"askel:tools/");
            crate::wasm_cartridge::prewarm_composed_callees(self, name, has_compose, &wasm_bytes, None);
            let _ = self.load_or_compile_aot(name, &entry.sha256, &wasm_bytes)?;
            if let Ok(mut g) = self.loaded_sha.lock() {
                g.insert(name.to_string(), entry.sha256.clone());
            }
        }
        let verify_us = t_ver.elapsed().as_secs_f64() * 1e6;

        let res = self.sandbox.run_tool_with_all_caps(
            name,
            args,
            stdin_bytes,
            limits,
            hw_bus,
            Some(self.composer_handle()),
            Some(self.blob_reader_handle()),
            0,
        )?;
        Ok(WasmToolExecOutcome {
            name: entry.name.clone(),
            sha256: entry.sha256.clone(),
            byte_len: entry.byte_len,
            ok: res.ok,
            trap: res.trap,
            stdout: res.stdout,
            stdout_bytes: res.stdout_bytes,
            stderr: res.stderr,
            verify_us,
            instantiate_us: res.instantiate_us,
            run_us: res.run_us,
            exec_us: res.instantiate_us + res.run_us,
            fuel_used: res.fuel_used,
            cache_hit: already_loaded,
        })
    }

    /// Fail-closed meta-inspection of a registered `WASIp2` tool: verifies ML-DSA-65 signature,
    /// `.wasm` SHA-256, `0`-net/`0`-FS WASI imports/exports, and `.rs` source SHA-256 (`V42`).
    pub fn inspect_tool(&self, name: &str) -> Result<WasmToolInspection, String> {
        validate_tool_name(name)?;
        let map = self.read_index_map()?;
        let entry = map
            .get(name)
            .ok_or_else(|| format!("ToolNotFound: shared WASIp2 tool '{name}' is not registered"))?
            .clone();
        self.verify_entry_signature(&entry)?;
        let wasm_bytes = self.verify_and_read_blob(name, &entry.sha256)?;
        let static_inspection = self.audit_wasm_bytes(&wasm_bytes)?;
        let rust_source =
            self.verify_and_read_source(name, &entry.sha256, entry.source_sha256.as_deref())?;
        Ok(WasmToolInspection {
            entry,
            static_inspection,
            rust_source,
        })
    }

    /// Format a bounded, line-numbered inspection report for `list_wasm_tools(name=...)` and `/tools <name>`.
    pub fn format_tool_inspection(
        &self,
        name: &str,
        start_line: Option<usize>,
        end_line: Option<usize>,
    ) -> Result<String, String> {
        let info = self.inspect_tool(name)?;
        let e = &info.entry;
        let si = &info.static_inspection;
        let mut out = String::with_capacity(2048);
        let sig = ArrowSig::infer_for_entry(e, None);
        out.push_str(&format!(
            "WASIp2 tool: {} (v{}, sig_v{})\n",
            e.name, e.version, e.sig_version
        ));
        out.push_str(&format!("signature: {sig}\n"));
        out.push_str(&format!("description: {}\n", e.description));
        out.push_str(&format!("wasm_sha256: {} ({} B)\n", e.sha256, e.byte_len));
        out.push_str(&format!(
            "source_sha256: {}\n",
            e.source_sha256.as_deref().unwrap_or("(binary-only)")
        ));
        out.push_str(&format!(
            "prev_sha256: {}\n",
            e.prev_sha256.as_deref().unwrap_or("(none)")
        ));
        out.push_str(&format!(
            "wasi_audit: kind={}, net_imports=0, fs_imports=0, hw_imports=[{}], compose_imports=[{}], blob_imports=[{}], imports={}, exports=[{}]\n",
            si.kind,
            si.hw_imports.join(", "),
            si.compose_imports.join(", "),
            si.blob_imports.join(", "),
            si.imports.len(),
            si.exports.join(", ")
        ));
        let replay_cap = if si.blob_imports.is_empty() { 50_000_000u64 } else { 500_000_000u64 };
        let laws_lbl = if e.quickcheck_laws.is_empty() {
            "(none)".to_string()
        } else {
            e.quickcheck_laws.join(", ")
        };
        out.push_str(&format!(
            "selftest: {} regression case(s), quickcheck_laws=[{laws_lbl}], max_fuel_used={} / {replay_cap}\n",
            e.test_cases.len(),
            e.max_selftest_fuel
        ));
        for (idx, tc) in e.test_cases.iter().enumerate() {
            out.push_str(&crate::wasm_guest_shims::format_test_case_line(idx, tc));
        }

        match info.rust_source {
            None => {
                out.push_str("rust_source: (not recorded for legacy v1 binary)\n");
            }
            Some(src) => {
                let lines: Vec<&str> = src.lines().collect();
                let total = lines.len();
                if total == 0 {
                    out.push_str("rust_source: (empty)\n");
                } else {
                    let s = start_line.unwrap_or(1).max(1);
                    if s > total {
                        out.push_str(&format!(
                            "rust_source: [requested start_line={s} > {total} total lines]\n"
                        ));
                    } else {
                        let full_unbounded = end_line == Some(usize::MAX);
                        let req_e = if full_unbounded {
                            total
                        } else {
                            end_line
                                .unwrap_or(s + MAX_INSPECT_SOURCE_LINES - 1)
                                .max(s)
                                .min(s + MAX_INSPECT_SOURCE_LINES - 1)
                                .min(total)
                        };
                        let mut body = String::new();
                        let mut actual_e = s - 1;
                        let mut truncated = false;
                        for (off, line) in lines[(s - 1)..req_e].iter().enumerate() {
                            let numbered = format!("{:>4} | {line}\n", s + off);
                            if !full_unbounded && off > 0 && body.len() + numbered.len() > MAX_INSPECT_SOURCE_BYTES {
                                truncated = true;
                                break;
                            }
                            body.push_str(&numbered);
                            actual_e = s + off;
                        }
                        out.push_str(&format!(
                            "rust_source [lines {s}..{actual_e} of {total}]:\n{body}"
                        ));
                        if truncated || actual_e < total {
                            let next_s = actual_e + 1;
                            let next_e = (actual_e + MAX_INSPECT_SOURCE_LINES).min(total);
                            out.push_str(&format!(
                                "[source truncated; run `askel tool inspect {} --lines {next_s}..{next_e}` (or pass start_line={next_s} end_line={next_e} to list_wasm_tools) to read further]\n",
                                e.name
                            ));
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Compile pure-Rust `rust_source` in offline `bwrap`, audit `0` net/FS imports, enforce
    /// monotonic regression ratcheting across all prior `test_cases` plus the new case(s),
    /// ML-DSA-65-sign `v2`, persist `blobs/<sha>.wasm` + `sources/<sha>.rs` + `meta/<sha>.json`,
    /// and precompile into the resident `W^X` sandbox.
    pub fn forge_tool(
        &self,
        name: &str,
        description: &str,
        rust_source: &str,
        test_input: &str,
        expected_output_substr: &str,
    ) -> Result<ForgeOutcome, String> {
        self.forge_tool_with_cases(
            name,
            description,
            rust_source,
            test_input,
            expected_output_substr,
            &[],
        )
    }

    /// Extended `forge_tool` accepting additional `extra_cases` alongside `(test_input, expected_output_substr)`.
    pub fn forge_tool_with_cases(
        &self,
        name: &str,
        description: &str,
        rust_source: &str,
        test_input: &str,
        expected_output_substr: &str,
        extra_cases: &[WasmToolTestCase],
    ) -> Result<ForgeOutcome, String> {
        self.forge_tool_with_cases_and_law(
            name,
            description,
            rust_source,
            test_input,
            expected_output_substr,
            extra_cases,
            None,
        )
    }

    /// Extended `forge_tool` with optional QuickCheck algebraic law (`no_trap`, `utf8`, `json`,
    /// `p6`, `idempotent`, `roundtrip:<inverse_tool>`, `bytes_roundtrip:<inverse_tool>`).
    #[allow(clippy::too_many_arguments)]
    pub fn forge_tool_with_cases_and_law(
        &self,
        name: &str,
        description: &str,
        rust_source: &str,
        test_input: &str,
        expected_output_substr: &str,
        extra_cases: &[WasmToolTestCase],
        quickcheck_law: Option<&str>,
    ) -> Result<ForgeOutcome, String> {
        validate_tool_name(name)?;
        let parsed_laws: Vec<QuickCheckLaw> = quickcheck_law
            .unwrap_or("")
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(QuickCheckLaw::parse)
            .collect::<Result<Vec<_>, _>>()?;
        let map = self.read_index_map()?;
        let prev_entry = if let Some(prev) = map.get(name) {
            self.verify_entry_signature(prev)?;
            let _ = self.verify_and_read_blob(name, &prev.sha256)?;
            Some(prev.clone())
        } else {
            None
        };
        let effective_desc = if crate::wasm_prelude_forge::is_zero_rustc_kernel_source(rust_source)
        {
            crate::wasm_prelude_forge::validate_and_describe_zero_rustc_kernel(
                self,
                rust_source,
                description,
            )?
        } else {
            let d = description.trim();
            if d.is_empty() {
                prev_entry
                    .as_ref()
                    .map(|p| p.description.clone())
                    .ok_or_else(|| "forge_wasm_tool requires non-empty description".to_string())?
            } else {
                d.to_string()
            }
        };
        let desc = effective_desc.as_str();

        let prior_cases: Vec<WasmToolTestCase> = prev_entry
            .as_ref()
            .map(|p| p.test_cases.clone())
            .unwrap_or_default();
        let prior_count = prior_cases.len();

        let mut cumulative = prior_cases;
        let push_dedup = |vec: &mut Vec<WasmToolTestCase>, tc: WasmToolTestCase| {
            if !vec.iter().any(|x| {
                x.input == tc.input && x.expected_output_substr == tc.expected_output_substr
            }) && vec.len() < MAX_TOOL_TEST_CASES
            {
                vec.push(tc);
            }
        };

        if !test_input.is_empty() || !expected_output_substr.is_empty() || cumulative.is_empty() {
            push_dedup(
                &mut cumulative,
                WasmToolTestCase {
                    input: test_input.to_string(),
                    expected_output_substr: expected_output_substr.to_string(),
                },
            );
        }
        for tc in extra_cases {
            push_dedup(&mut cumulative, tc.clone());
        }

        crate::wasm_guest_shims::validate_static_compose_literals(
            name,
            Some(rust_source),
            &map.keys().cloned().collect(),
        )?;
        let (wasm_bytes, compile_ms, containment) = compile_rust_to_wasip2_contained(rust_source)?;
        let insp = self.audit_wasm_bytes(&wasm_bytes)?;

        let selftest_key = format!("__selftest_{name}");
        let _ = self.sandbox.load_component_bytes(&selftest_key, &wasm_bytes)?;
        crate::wasm_cartridge::prewarm_composed_callees(self, name, !insp.compose_imports.is_empty(), &wasm_bytes, Some(rust_source));

        let mut total_selftest_us = 0.0f64;
        let mut max_selftest_fuel = 0u64;
        let mut last_stdout = String::new();
        let mut last_ppm: Option<(u32, u32, Vec<u8>)> = None;

        for (idx, tc) in cumulative.iter().enumerate() {
            let in_bytes = crate::wasm_guest_shims::decode_test_input_bytes(&tc.input)?;
            let st_res = self.sandbox.run_tool_with_all_caps(
                &selftest_key, &[], &in_bytes,
                WasmResourceLimits { max_fuel: 50_000_000, max_memory_mib: 64, max_wall_ms: 5_000 },
                None, Some(self.composer_handle()), Some(self.blob_reader_handle()), 0,
            )?;
            total_selftest_us += st_res.instantiate_us + st_res.run_us;
            max_selftest_fuel = max_selftest_fuel.max(st_res.fuel_used);
            if !st_res.ok {
                let kind = if idx < prior_count { "RegressionRatchetFailed: prior test_case" } else { "SelfTestTrapped: case" };
                return Err(format!("{kind}[{idx}] trap={:?} stderr={}", st_res.trap, st_res.stderr.trim()));
            }
            if st_res.stdout_bytes.starts_with(b"P6")
                && st_res.stdout_bytes.get(2).is_some_and(u8::is_ascii_whitespace)
                && crate::wasm_ui_server::parse_ppm_p6(&st_res.stdout_bytes).is_none()
            {
                let hdr_preview: String = st_res.stdout.chars().take(160).collect();
                return Err(format!(
                    "InvalidPpmP6: case[{idx}] starts with 'P6' but is not a valid Netpbm P6 frame (expected 'P6\\n[# state: ...\\n]<W> <H>\\n255\\n' followed by exact W*H*3 RGB bytes; header={hdr_preview:?}, total_bytes={})",
                    st_res.stdout_bytes.len()
                ));
            }
            if let Err(detail) = crate::wasm_guest_shims::evaluate_test_case_expectation(
                &tc.expected_output_substr, &st_res.stdout, &st_res.stdout_bytes, st_res.stderr.trim(),
            ) {
                let kind = if idx < prior_count { format!("RegressionRatchetFailed: prior test_case[{idx}]") } else { "SelfTestMismatch:".to_string() };
                return Err(format!("{kind} {detail}"));
            }
            last_stdout =
                if let Some(ppm) = crate::wasm_ui_server::parse_ppm_p6(&st_res.stdout_bytes) {
                    last_ppm = Some((ppm.width, ppm.height, ppm.rgb.to_vec()));
                    format!(
                        "[P6 {}x{} RGB frame, state={}]",
                        ppm.width,
                        ppm.height,
                        ppm.state_json.as_deref().unwrap_or("{}")
                    )
                } else {
                    st_res.stdout
                };
        }

        let mut cumulative_laws: Vec<String> = prev_entry
            .as_ref()
            .map(|p| p.quickcheck_laws.clone())
            .unwrap_or_default();
        for law in &parsed_laws {
            let lbl = law.label();
            if !cumulative_laws.contains(&lbl) {
                cumulative_laws.push(lbl);
            }
        }
        for law_spec in &cumulative_laws {
            let law = QuickCheckLaw::parse(law_spec)?;
            let qc = run_quickcheck_on_loaded(&self.sandbox, &selftest_key, self, &law, 64)?;
            total_selftest_us += qc.total_exec_us;
            max_selftest_fuel = max_selftest_fuel.max(qc.max_fuel);
        }

        let new_sha = digest_to_hex(&sha256_bytes(&wasm_bytes));
        let (next_version, prev_sha_link, upgraded_from) = match prev_entry {
            Some(ref p) if p.sha256 != new_sha => (
                p.version.saturating_add(1),
                Some(p.sha256.clone()),
                Some(p.sha256.clone()),
            ),
            Some(ref p) => (p.version, p.prev_sha256.clone(), None),
            None => (1, None, None),
        };

        let persisted_cases: Vec<WasmToolTestCase> = cumulative
            .into_iter()
            .filter(|c| !c.input.is_empty() || !c.expected_output_substr.is_empty())
            .collect();
        let total_test_cases = persisted_cases.len();

        let (entry, _, aot_ms) = self.register_signed_version(
            name, desc, &wasm_bytes, Some(rust_source), prev_sha_link,
            next_version, max_selftest_fuel, &persisted_cases, &cumulative_laws, true,
        )?;
        self.forge_count.fetch_add(1, Ordering::Relaxed);
        Ok(ForgeOutcome {
            entry,
            inspection: insp,
            compile_ms,
            aot_ms,
            selftest_us: total_selftest_us,
            selftest_stdout: last_stdout,
            selftest_ppm: last_ppm,
            max_selftest_fuel,
            prior_test_cases: prior_count,
            total_test_cases,
            upgraded_from,
            containment,
        })
    }

    /// Import a precompiled external `wasm32-wasip2` `.wasm` binary from disk (for example a
    /// multi-crate STT, TTS, DSP, or solver component), enforcing the exact same `0`-net/`0`-FS
    /// static WASI audit, monotonic regression ratchet across prior + supplied `test_cases`,
    /// ML-DSA-65 `v2` signing, and `W^X` AOT precompilation (`V54`).
    pub fn import_wasm_file(
        &self,
        name: &str,
        description: &str,
        wasm_path: &Path,
        test_cases: &[WasmToolTestCase],
    ) -> Result<ForgeOutcome, String> {
        let wasm_bytes =
            fs::read(wasm_path).map_err(|e| format!("read {}: {e}", wasm_path.display()))?;
        self.import_wasm_bytes(name, description, &wasm_bytes, test_cases)
    }

    /// Import in-memory `wasm32-wasip2` `.wasm` bytes with `0`-net/`0`-FS audit, regression
    /// testing, ML-DSA-65 signing, and `W^X` AOT precompilation (`V54`).
    pub fn import_wasm_bytes(
        &self,
        name: &str,
        description: &str,
        wasm_bytes: &[u8],
        extra_cases: &[WasmToolTestCase],
    ) -> Result<ForgeOutcome, String> {
        self.import_wasm_bytes_with_source(name, description, wasm_bytes, None, extra_cases)
    }

    /// Import in-memory `wasm32-wasip2` `.wasm` bytes with optional `.rs` provenance source.
    pub fn import_wasm_bytes_with_source(
        &self,
        name: &str,
        description: &str,
        wasm_bytes: &[u8],
        rust_source: Option<&str>,
        extra_cases: &[WasmToolTestCase],
    ) -> Result<ForgeOutcome, String> {
        self.import_wasm_bytes_with_meta(name, description, wasm_bytes, rust_source, extra_cases, 1, &[])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn import_wasm_bytes_with_meta(
        &self,
        name: &str,
        description: &str,
        wasm_bytes: &[u8],
        rust_source: Option<&str>,
        extra_cases: &[WasmToolTestCase],
        min_version: u32,
        quickcheck_laws: &[String],
    ) -> Result<ForgeOutcome, String> {
        validate_tool_name(name)?;
        let desc = description.trim();
        if desc.is_empty() {
            return Err("import_wasm_tool requires non-empty description".into());
        }
        let map = self.read_index_map()?;
        let prev_entry = if let Some(prev) = map.get(name) {
            self.verify_entry_signature(prev)?;
            let _ = self.verify_and_read_blob(name, &prev.sha256)?;
            Some(prev.clone())
        } else {
            None
        };

        let prior_cases: Vec<WasmToolTestCase> = prev_entry
            .as_ref()
            .map(|p| p.test_cases.clone())
            .unwrap_or_default();
        let prior_count = prior_cases.len();
        let mut cumulative = prior_cases;
        for tc in extra_cases {
            if !cumulative.iter().any(|x| {
                x.input == tc.input && x.expected_output_substr == tc.expected_output_substr
            }) && cumulative.len() < MAX_TOOL_TEST_CASES
            {
                cumulative.push(tc.clone());
            }
        }

        let insp = self.audit_wasm_bytes(wasm_bytes)?;
        let selftest_key = format!("__import_{name}");
        let _ = self.sandbox.load_component_bytes(&selftest_key, wasm_bytes)?;
        crate::wasm_cartridge::prewarm_composed_callees(self, name, !insp.compose_imports.is_empty(), wasm_bytes, rust_source);

        let mut total_selftest_us = 0.0f64;
        let mut max_selftest_fuel = 0u64;
        let mut last_stdout = String::new();
        let mut last_ppm: Option<(u32, u32, Vec<u8>)> = None;

        for (idx, tc) in cumulative.iter().enumerate() {
            let in_bytes = crate::wasm_guest_shims::decode_test_input_bytes(&tc.input)?;
            let st_res = self.sandbox.run_tool_with_all_caps(
                &selftest_key, &[], &in_bytes, WasmResourceLimits::compute(),
                None, Some(self.composer_handle()), Some(self.blob_reader_handle()), 0,
            )?;
            total_selftest_us += st_res.instantiate_us + st_res.run_us;
            max_selftest_fuel = max_selftest_fuel.max(st_res.fuel_used);
            if !st_res.ok {
                let kind = if idx < prior_count { "RegressionRatchetFailed" } else { "SelfTestTrapped" };
                return Err(format!("{kind}: case[{idx}] trap={:?} stderr={}", st_res.trap, st_res.stderr.trim()));
            }
            if let Err(detail) = crate::wasm_guest_shims::evaluate_test_case_expectation(
                &tc.expected_output_substr, &st_res.stdout, &st_res.stdout_bytes, st_res.stderr.trim(),
            ) {
                let kind = if idx < prior_count { "RegressionRatchetFailed" } else { "SelfTestMismatch" };
                return Err(format!("{kind}: case[{idx}] {detail}"));
            }
            if let Some(ppm) = crate::wasm_ui_server::parse_ppm_p6(&st_res.stdout_bytes) {
                last_ppm = Some((ppm.width, ppm.height, ppm.rgb.to_vec()));
            }
            last_stdout = st_res.stdout;
        }

        let mut merged_laws: Vec<String> = prev_entry
            .as_ref()
            .map(|p| p.quickcheck_laws.clone())
            .unwrap_or_default();
        for l in quickcheck_laws {
            if !merged_laws.contains(l) {
                merged_laws.push(l.clone());
            }
        }
        let new_sha = digest_to_hex(&sha256_bytes(wasm_bytes));
        let min_v = min_version.max(1);
        let (next_version, prev_sha_link, upgraded_from) = match prev_entry {
            Some(ref p) if p.sha256 != new_sha => (
                p.version.saturating_add(1).max(min_v),
                Some(p.sha256.clone()),
                Some(p.sha256.clone()),
            ),
            Some(ref p) => (p.version.max(min_v), p.prev_sha256.clone(), None),
            None => (min_v, None, None),
        };
        let total_test_cases = cumulative.len();
        let (entry, _, aot_ms) = self.register_signed_version(
            name, desc, wasm_bytes, rust_source, prev_sha_link,
            next_version, max_selftest_fuel, &cumulative, &merged_laws, true,
        )?;
        self.forge_count.fetch_add(1, Ordering::Relaxed);
        Ok(ForgeOutcome {
            entry,
            inspection: insp,
            compile_ms: 0.0,
            aot_ms,
            selftest_us: total_selftest_us,
            selftest_stdout: last_stdout,
            selftest_ppm: last_ppm,
            max_selftest_fuel,
            prior_test_cases: prior_count,
            total_test_cases,
            upgraded_from,
            containment: "static-wasi-audit+ml-dsa-65".into(),
        })
    }

    /// Atomically roll a registered tool back to its signed `prev_sha256` snapshot without
    /// recompilation, re-verifying `.wasm` + `.rs` digests, `0` net/FS imports, and restored self-tests.
    pub fn rollback_tool(&self, name: &str) -> Result<WasmToolEntry, String> {
        validate_tool_name(name)?;
        let map = self.read_index_map()?;
        let cur = map
            .get(name)
            .ok_or_else(|| format!("ToolNotFound: shared WASIp2 tool '{name}' is not registered"))?
            .clone();
        self.verify_entry_signature(&cur)?;
        let prev_sha = cur.prev_sha256.clone().ok_or_else(|| {
            format!(
                "RollbackUnavailable: tool '{name}' (v{}, sha256={}) has no previous version",
                cur.version,
                &cur.sha256[..cur.sha256.len().min(12)]
            )
        })?;

        let wasm_bytes = self.verify_and_read_blob(name, &prev_sha)?;
        let _ = self.audit_wasm_bytes(&wasm_bytes)?;

        let meta_path = self.meta_dir.join(format!("{prev_sha}.json"));
        let (desc, version, src_sha, older_prev, max_fuel, cases, laws) = if meta_path.is_file() {
            let raw = fs::read_to_string(&meta_path).map_err(|e| format!("read {}: {e}", meta_path.display()))?;
            let doc: Value = serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", meta_path.display()))?;
            let d = doc.get("description").and_then(Value::as_str).unwrap_or(&cur.description).to_string();
            let v = doc.get("version").and_then(Value::as_u64).unwrap_or_else(|| cur.version.saturating_sub(1).max(1) as u64) as u32;
            let s_sha = doc.get("source_sha256").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
            let p_sha = doc.get("prev_sha256").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
            let mf = doc.get("max_selftest_fuel").and_then(Value::as_u64).unwrap_or(0);
            let tc = Self::parse_test_cases_json(doc.get("test_cases"));
            let ql = Self::parse_string_vec_json(doc.get("quickcheck_laws"));
            (d, v, s_sha, p_sha, mf, tc, ql)
        } else {
            (cur.description.clone(), cur.version.saturating_sub(1).max(1), None, None, 0, Vec::new(), Vec::new())
        };

        let rust_src = self.verify_and_read_source(name, &prev_sha, src_sha.as_deref())?;
        let selftest_key = format!("__rollback_{name}");
        let _ = self.sandbox.load_component_bytes(&selftest_key, &wasm_bytes)?;
        for (idx, tc) in cases.iter().enumerate() {
            let r = self.sandbox.run_tool_with_all_caps(
                &selftest_key, &[], tc.input.as_bytes(), WasmResourceLimits::compute(),
                None, Some(self.composer_handle()), Some(self.blob_reader_handle()), 0,
            )?;
            if !r.ok || (!tc.expected_output_substr.is_empty() && !crate::wasm_guest_shims::output_satisfies_expectation(&r.stdout, &tc.expected_output_substr)) {
                return Err(format!("RollbackSelfTestFailed: restored case[{idx}] failed (ok={}, trap={:?})", r.ok, r.trap));
            }
        }
        let (restored, _, _) = self.register_signed_version(
            name, &desc, &wasm_bytes, rust_src.as_deref(), older_prev, version, max_fuel, &cases, &laws, true,
        )?;
        Ok(restored)
    }

    /// Remove a tool entry from `<tools_dir>/index.json` (`askel tool rm <name> [--force]`).
    pub fn remove_tool(&self, name: &str, force: bool) -> Result<WasmToolEntry, String> {
        validate_tool_name(name)?;
        if !force && builtin_seed_specs().iter().any(|s| s.name == name) {
            return Err(format!(
                "BuiltinToolProtected: '{name}' is part of the Starter Orchestra (pass `--force` to remove)"
            ));
        }
        let mut map = self.read_index_map()?;
        let removed = map
            .remove(name)
            .ok_or_else(|| format!("ToolNotFound: shared WASIp2 tool '{name}' is not registered"))?;
        self.write_index_map_atomic(&map)?;
        self.store_epoch.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut g) = self.loaded_sha.lock() {
            g.remove(name);
        }
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store_dir(tag: &str) -> PathBuf {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let d = env::temp_dir().join(format!(
            "crucible-v37-toolstore-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn tool_name_validation_and_signing_payload() {
        assert!(validate_tool_name("line_stats").is_ok());
        assert!(validate_tool_name("md-headings-2").is_ok());
        assert!(validate_tool_name("").is_err());
        assert!(validate_tool_name("../evil").is_err());
        assert!(validate_tool_name("BadCaps").is_err());
        assert!(validate_tool_name("-leading-dash").is_err());
        let msg = canonical_tool_sign_message("a", "deadbeef", "desc");
        assert_eq!(msg, b"askel-wasm-tool-v1\na\ndeadbeef\ndesc");
    }

    #[test]
    fn forge_invoke_tamper_and_infinite_loop_rejection() {
        let dir = temp_store_dir("full");
        let store = WasmToolStore::open(dir.clone()).expect("open WasmToolStore");

        let src = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let lines = s.lines().count();
    let bytes = s.len();
    println!("lines={lines} bytes={bytes}");
}
"#;
        let forged = store
            .forge_tool("line_stats", "Count lines and bytes on stdin", src, "a\nb\nc\n", "lines=3")
            .expect("forge line_stats");
        assert_eq!(forged.entry.name, "line_stats");
        assert!(forged.inspection.network_imports.is_empty());
        assert!(forged.inspection.filesystem_imports.is_empty());
        assert!(forged.selftest_stdout.contains("lines=3 bytes=6"));

        // Warm invocation across cached component
        let run1 = store.invoke_tool("line_stats", b"hello\nworld\n").unwrap();
        assert!(run1.ok);
        assert!(run1.cache_hit);
        assert_eq!(run1.stdout.trim(), "lines=2 bytes=12");

        // Infinite-loop Rust source MUST be rejected by OutOfFuel during self-test!
        let bomb_src = "fn main() { loop { std::hint::black_box(1u64); } }\n";
        let bomb_err = store
            .forge_tool("loop_bomb", "infinite loop", bomb_src, "", "")
            .unwrap_err();
        assert!(
            bomb_err.contains("SelfTestTrapped") && bomb_err.contains("OutOfFuel"),
            "expected OutOfFuel rejection, got: {bomb_err}"
        );

        // 1-byte tamper of blobs/<sha256>.wasm -> DigestMismatch!
        let blob_path = dir.join("blobs").join(format!("{}.wasm", forged.entry.sha256));
        let orig_blob = fs::read(&blob_path).unwrap();
        let mut bad_blob = orig_blob.clone();
        let mid = bad_blob.len() / 2;
        bad_blob[mid] ^= 0x01;
        fs::write(&blob_path, &bad_blob).unwrap();
        let err_blob = store.invoke_tool("line_stats", b"x").unwrap_err();
        assert!(
            err_blob.contains("DigestMismatch"),
            "expected DigestMismatch, got: {err_blob}"
        );
        fs::write(&blob_path, &orig_blob).unwrap();

        // 1-byte tamper of index.json description -> InvalidSignature!
        let idx_path = dir.join("index.json");
        let idx_orig = fs::read_to_string(&idx_path).unwrap();
        let idx_bad = idx_orig.replace("Count lines and bytes on stdin", "Count lines and bytes on stdix");
        assert_ne!(idx_orig, idx_bad);
        fs::write(&idx_path, &idx_bad).unwrap();
        let err_sig = store.invoke_tool("line_stats", b"x").unwrap_err();
        assert!(
            err_sig.contains("InvalidSignature"),
            "expected InvalidSignature, got: {err_sig}"
        );
        fs::write(&idx_path, &idx_orig).unwrap();

        // Restored store executes cleanly again, with rwxp == 0!
        let run2 = store.invoke_tool("line_stats", b"one\n").unwrap();
        assert!(run2.ok);
        assert_eq!(run2.stdout.trim(), "lines=1 bytes=4");
        assert!(run2.fuel_used > 0);
        let maps = WasmToolStore::proc_maps_audit().unwrap();
        assert_eq!(maps.rwxp_mappings, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn meta_inspect_monotonic_ratchet_source_tamper_and_rollback() {
        let dir = temp_store_dir("v42-ratchet");
        let store = WasmToolStore::open(dir.clone()).expect("open WasmToolStore");

        // 1. Built-in `code_outline` has inspectable source, WASI audit, fuel, and test cases
        let co_report = store
            .format_tool_inspection("code_outline", Some(1), Some(30))
            .expect("inspect built-in code_outline");
        assert!(co_report.contains("WASIp2 tool: code_outline (v1, sig_v2)"));
        assert!(co_report.contains("net_imports=0, fs_imports=0"));
        assert!(co_report.contains("rust_source [lines 1..30 of"));

        // 2. Forge v1 of `fn_counter`
        let src_v1 = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let fns = s.matches("fn ").count();
    println!("fn={fns}");
}
"#;
        let f1 = store
            .forge_tool(
                "fn_counter",
                "Count Rust fn items on stdin",
                src_v1,
                "fn a() {}\npub fn b() {}\n",
                "fn=2",
            )
            .expect("forge fn_counter v1");
        assert_eq!(f1.entry.version, 1);
        assert_eq!(f1.entry.prev_sha256, None);
        assert_eq!(f1.total_test_cases, 1);
        assert!(f1.max_selftest_fuel > 0);

        // 3. Regression attempt: v2_bad changes output key `fn=` -> `funcs=`, breaking v1's test case!
        let src_v2_bad = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let fns = s.matches("fn ").count();
    println!("funcs={fns}");
}
"#;
        let bad_err = store
            .forge_tool(
                "fn_counter",
                "Broken rename of fn key",
                src_v2_bad,
                "fn x() {}\n",
                "funcs=1",
            )
            .unwrap_err();
        assert!(
            bad_err.contains("RegressionRatchetFailed"),
            "expected RegressionRatchetFailed, got: {bad_err}"
        );
        // Active entry must still be v1!
        let still_v1 = store.inspect_tool("fn_counter").unwrap();
        assert_eq!(still_v1.entry.version, 1);
        assert_eq!(still_v1.entry.sha256, f1.entry.sha256);

        // 4. Valid additive upgrade: v2 keeps `fn=<N>` AND adds `struct=<M>`, passing prior + new test!
        let src_v2_ok = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let fns = s.matches("fn ").count();
    let structs = s.matches("struct ").count();
    println!("fn={fns} struct={structs}");
}
"#;
        let f2 = store
            .forge_tool(
                "fn_counter",
                "Count Rust fn and struct items on stdin",
                src_v2_ok,
                "struct Foo;\nfn bar() {}\n",
                "fn=1 struct=1",
            )
            .expect("forge fn_counter v2");
        assert_eq!(f2.entry.version, 2);
        assert_eq!(f2.entry.prev_sha256.as_deref(), Some(f1.entry.sha256.as_str()));
        assert_eq!(f2.prior_test_cases, 1);
        assert_eq!(f2.total_test_cases, 2);

        // 5. 1-byte tamper of `sources/<sha256>.rs` -> SourceDigestMismatch!
        let src_path = dir.join("sources").join(format!("{}.rs", f2.entry.sha256));
        let orig_src = fs::read(&src_path).unwrap();
        let mut bad_src = orig_src.clone();
        bad_src[0] ^= 0x01;
        fs::write(&src_path, &bad_src).unwrap();
        let src_err = store.inspect_tool("fn_counter").unwrap_err();
        assert!(
            src_err.contains("SourceDigestMismatch"),
            "expected SourceDigestMismatch, got: {src_err}"
        );
        fs::write(&src_path, &orig_src).unwrap();

        // 6. 1-byte tamper of `test_cases` in `index.json` -> InvalidSignature (blocks ratchet bypass)!
        let idx_path = dir.join("index.json");
        let idx_orig = fs::read_to_string(&idx_path).unwrap();
        let idx_bad = idx_orig.replace("\"fn=2\"", "\"fn=999\"");
        assert_ne!(idx_orig, idx_bad);
        fs::write(&idx_path, &idx_bad).unwrap();
        let bypass_err = store
            .forge_tool("fn_counter", "bypass attempt", src_v2_ok, "", "")
            .unwrap_err();
        assert!(
            bypass_err.contains("InvalidSignature"),
            "expected InvalidSignature on tampered test_cases, got: {bypass_err}"
        );
        fs::write(&idx_path, &idx_orig).unwrap();

        // 7. Atomic rollback restores v1 without recompiling!
        let rolled = store.rollback_tool("fn_counter").expect("rollback fn_counter");
        assert_eq!(rolled.version, 1);
        assert_eq!(rolled.sha256, f1.entry.sha256);
        assert_eq!(rolled.test_cases.len(), 1);
        let run_v1 = store.invoke_tool("fn_counter", b"struct Foo;\nfn bar() {}\n").unwrap();
        assert_eq!(run_v1.stdout.trim(), "fn=1");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn builtin_svg_render_and_compose_p6_pipeline() {
        let dir = env::temp_dir().join(format!("crucible-svg-render-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = WasmToolStore::open(dir.clone()).expect("open store");
        assert!(store.has_tool("svg_render"), "svg_render should be seeded");

        // 1. Direct SVG -> PPM P6 with gradient, curves, vector text, and # state/# fps headers
        let svg = r##"# state: {"mode":"scope","vpp":3.3}
# fps: 30
<svg viewBox="0 0 240 120" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#0b1220"/>
      <stop offset="100%" stop-color="#172554"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="240" height="120" fill="url(#bg)"/>
  <rect x="10" y="10" width="220" height="100" rx="8" fill="none" stroke="#38bdf8" stroke-width="2"/>
  <circle cx="44" cy="60" r="18" fill="#22c55e"/>
  <path d="M 80 85 Q 115 20 150 85 T 215 85" fill="none" stroke="#f59e0b" stroke-width="3"/>
  <text x="120" y="28" font-size="14" text-anchor="middle" fill="#ffffff">SCOPE 3.3V</text>
</svg>"##;
        let res = store.invoke_tool("svg_render", svg.as_bytes()).expect("invoke svg_render");
        assert!(res.ok, "svg_render failed: trap={:?} stderr={}", res.trap, res.stderr);
        eprintln!(
            "svg_render 240x120 direct: exec={:.1}us fuel={} out={}B",
            res.exec_us,
            res.fuel_used,
            res.stdout_bytes.len()
        );
        let ppm = crate::wasm_ui_server::parse_ppm_p6(&res.stdout_bytes).expect("valid P6");
        assert_eq!((ppm.width, ppm.height), (240, 120));
        assert_eq!(ppm.state_json.as_deref(), Some("{\"mode\":\"scope\",\"vpp\":3.3}"));
        assert_eq!(ppm.fps, Some(30));
        // Green circle center (44, 60) -> #22c55e = (34, 197, 94)
        let c_idx = (60 * 240 + 44) * 3;
        assert_eq!(&ppm.rgb[c_idx..c_idx + 3], &[34, 197, 94]);

        // 2. Composed WASIp2 UI tool calling `crucible_tools::call("svg_render", ...)` -> P6
        let ui_src = r##"
use std::io::{self, Read, Write};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let svg = "# state: {\"ok\":true}\n<svg viewBox=\"0 0 80 40\"><rect width=\"80\" height=\"40\" fill=\"#0f172a\"/><circle cx=\"40\" cy=\"20\" r=\"12\" fill=\"#3b82f6\"/><text x=\"40\" y=\"24\" font-size=\"10\" text-anchor=\"middle\" fill=\"#ffffff\">OK</text></svg>";
    let p6 = askel_tools::call("svg_render", svg.as_bytes()).expect("compose svg_render");
    io::stdout().write_all(&p6).unwrap();
}
"##;
        let forged = store
            .forge_tool("svg_ui_demo", "Composed SVG UI demo", ui_src, "{}", "P6\n")
            .expect("forge composed svg_ui_demo");
        assert_eq!(forged.entry.version, 1);
        let run = store.invoke_tool("svg_ui_demo", b"{}").expect("invoke svg_ui_demo");
        assert!(run.ok, "svg_ui_demo failed: {:?}", run.trap);
        eprintln!(
            "svg_ui_demo composed 80x40: exec={:.1}us fuel={} out={}B",
            run.exec_us,
            run.fuel_used,
            run.stdout_bytes.len()
        );
        let ppm2 = crate::wasm_ui_server::parse_ppm_p6(&run.stdout_bytes).expect("composed P6");
        assert_eq!((ppm2.width, ppm2.height), (80, 40));
        assert_eq!(ppm2.state_json.as_deref(), Some("{\"ok\":true}"));

        let _ = fs::remove_dir_all(&dir);
    }
}
