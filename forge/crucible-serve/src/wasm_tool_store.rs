//! Shared Content-Addressed & Ed25519-Signed `W^X` `WASIp2` Tool Store (`V37`).
//!
//! Stores pure-Rust `wasm32-wasip2` components shared across all Crucible workspaces:
//! - Storage root: `CRUCIBLE_TOOLS_DIR` -> `$XDG_DATA_HOME/crucible/tools` -> `~/.local/share/crucible/tools`.
//! - Local owner Ed25519 seed (`owner.key`, `0600`) + public key (`owner.pub`) loaded into `TrustedKeyStore`.
//! - Content-addressed immutable blobs (`blobs/<sha256>.wasm`) + atomic `index.json` with Ed25519
//!   signatures over `"crucible-wasm-tool-v1\n{name}\n{sha256}\n{description}"`.
//! - Fail-closed verification on every `invoke_wasm_tool`: Ed25519 signature + `TrustedKeyStore` +
//!   recomputed SHA-256 (`DigestMismatch` on 1-byte tamper) + static `0`-net/`0`-FS WASI import audit
//!   + resident precompiled `Wasip2Sandbox` execution (`0` `rwxp`, `10M` fuel, `16 MiB`, `500 ms`).
//! - Contained offline `forge_wasm_tool`: compiles zero-dependency Rust `fn main()` inside unprivileged
//!   `bwrap --unshare-all`, audits `0` net/FS imports, self-tests under fuel/memory caps, Ed25519-signs,
//!   and registers across all workspaces.

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crucible_runtime::sandbox::{
    inspect_proc_self_maps, ProcessMapsAudit, WasmResourceLimits, WasmStaticInspection,
    Wasip2Sandbox,
};
use crucible_runtime::sha256::{digest_to_hex, sha256_bytes};
use crucible_runtime::sigil::{
    decode_hex, verify_ed25519_signature, AuthorKeypair, TrustedKeyStore,
};
use serde_json::{json, Value};

use crate::cli_ux::discover_artifact;

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

const MAX_FORGE_SOURCE_BYTES: usize = 64 * 1024;
const FORGE_WALL_TIMEOUT_SECS: u64 = 15;

/// Signed metadata entry stored in `<tools_dir>/index.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmToolEntry {
    pub name: String,
    pub description: String,
    pub sha256: String,
    pub byte_len: usize,
    pub author_pubkey_hex: String,
    pub signature_hex: String,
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
    pub stderr: String,
    pub verify_us: f64,
    pub instantiate_us: f64,
    pub run_us: f64,
    pub exec_us: f64,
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
    pub containment: String,
}

/// Located `rustc` + sysroot carrying `lib/rustlib/wasm32-wasip2`.
#[derive(Debug, Clone)]
pub struct WasmToolchain {
    pub rustc: PathBuf,
    pub sysroot: PathBuf,
}

/// Resolve the default shared WASIp2 tool store directory without hardcoded user paths.
pub fn default_tools_dir() -> PathBuf {
    if let Ok(v) = env::var("CRUCIBLE_TOOLS_DIR") {
        let t = v.trim();
        if !t.is_empty() {
            return PathBuf::from(t);
        }
    }
    if let Ok(xdg) = env::var("XDG_DATA_HOME") {
        let t = xdg.trim();
        if !t.is_empty() {
            return PathBuf::from(t).join("crucible/tools");
        }
    }
    if let Ok(home) = env::var("HOME") {
        let t = home.trim();
        if !t.is_empty() {
            return PathBuf::from(t).join(".local/share/crucible/tools");
        }
    }
    env::temp_dir().join("crucible-tools")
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

/// Canonical signing payload for a shared `WASIp2` tool entry.
pub fn canonical_tool_sign_message(name: &str, sha256: &str, description: &str) -> Vec<u8> {
    format!("crucible-wasm-tool-v1\n{name}\n{sha256}\n{description}").into_bytes()
}

fn check_rustc_has_wasip2(rustc: &Path) -> Option<WasmToolchain> {
    if !rustc.is_file() {
        return None;
    }
    let out = Command::new(rustc)
        .args(["--print", "sysroot"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sysroot = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
    if sysroot.join("lib/rustlib/wasm32-wasip2").is_dir() {
        Some(WasmToolchain {
            rustc: fs::canonicalize(rustc).unwrap_or_else(|_| rustc.to_path_buf()),
            sysroot: fs::canonicalize(&sysroot).unwrap_or(sysroot),
        })
    } else {
        None
    }
}

/// Dynamically locate a `rustc` binary + sysroot containing `lib/rustlib/wasm32-wasip2`.
/// Checks `CRUCIBLE_WASM_RUSTC`, active `rustc`, `$RUSTUP_HOME/toolchains/*`, and `/usr`.
pub fn discover_wasm_rustc() -> Result<WasmToolchain, String> {
    if let Ok(explicit) = env::var("CRUCIBLE_WASM_RUSTC") {
        let p = PathBuf::from(explicit.trim());
        if let Some(tc) = check_rustc_has_wasip2(&p) {
            return Ok(tc);
        }
        return Err(format!(
            "CRUCIBLE_WASM_RUSTC='{}' does not have lib/rustlib/wasm32-wasip2",
            p.display()
        ));
    }

    // 1. Active `rustc` on PATH (works directly on CI where pinned 1.97.1 has wasm32-wasip2)
    if let Ok(out) = Command::new("rustc").args(["--print", "sysroot"]).output() {
        if out.status.success() {
            let sysroot = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
            let direct_rustc = sysroot.join("bin/rustc");
            if sysroot.join("lib/rustlib/wasm32-wasip2").is_dir() && direct_rustc.is_file() {
                return Ok(WasmToolchain {
                    rustc: fs::canonicalize(&direct_rustc).unwrap_or(direct_rustc),
                    sysroot: fs::canonicalize(&sysroot).unwrap_or(sysroot),
                });
            }
        }
    }

    // 2. Scan `$RUSTUP_HOME/toolchains/*` (honoring RUSTUP_HOME override, else $HOME/.rustup)
    let rustup_home = env::var("RUSTUP_HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::var("HOME")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(|h| PathBuf::from(h).join(".rustup"))
        });

    if let Some(rh) = rustup_home {
        let tc_dir = rh.join("toolchains");
        if let Ok(rd) = fs::read_dir(&tc_dir) {
            let mut dirs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort_by_key(|p| {
                let n = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_string();
                let rank = if n.starts_with("1.97") {
                    0u8
                } else if n.starts_with("stable") {
                    1u8
                } else {
                    2u8
                };
                (rank, n)
            });
            for d in dirs {
                if d.join("lib/rustlib/wasm32-wasip2").is_dir() {
                    let rustc = d.join("bin/rustc");
                    if rustc.is_file() {
                        return Ok(WasmToolchain {
                            rustc: fs::canonicalize(&rustc).unwrap_or(rustc),
                            sysroot: fs::canonicalize(&d).unwrap_or(d),
                        });
                    }
                }
            }
        }
    }

    // 3. System `/usr/bin/rustc`
    if let Some(tc) = check_rustc_has_wasip2(Path::new("/usr/bin/rustc")) {
        return Ok(tc);
    }

    Err("no rustc toolchain with lib/rustlib/wasm32-wasip2 found (install via `rustup target add wasm32-wasip2` or set CRUCIBLE_WASM_RUSTC)".into())
}

fn systemd_user_scope_available() -> bool {
    static PROBED: OnceLock<bool> = OnceLock::new();
    *PROBED.get_or_init(|| {
        let mut cmd = Command::new("systemd-run");
        if env::var_os("DBUS_SESSION_BUS_ADDRESS").is_none() {
            if let Ok(xdg) = env::var("XDG_RUNTIME_DIR") {
                let bus = PathBuf::from(xdg).join("bus");
                if bus.exists() {
                    cmd.env(
                        "DBUS_SESSION_BUS_ADDRESS",
                        format!("unix:path={}", bus.display()),
                    );
                }
            }
        }
        cmd.args(["--user", "--scope", "--quiet", "--", "/bin/true"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    })
}

fn run_with_timeout(mut child: std::process::Child, timeout: Duration) -> Result<(i32, String, String), String> {
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let mut stdout = String::new();
                let mut stderr = String::new();
                if let Some(mut o) = child.stdout.take() {
                    let _ = o.read_to_string(&mut stdout);
                }
                if let Some(mut e) = child.stderr.take() {
                    let _ = e.read_to_string(&mut stderr);
                }
                return Ok((status.code().unwrap_or(-1), stdout, stderr));
            }
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "forge compilation exceeded {}s wall timeout",
                        timeout.as_secs()
                    ));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(format!("wait forge compiler: {e}")),
        }
    }
}

/// Compile pure-Rust `rust_source` (`fn main()`) to a `wasm32-wasip2` component inside an
/// unprivileged offline `bwrap` namespace (`--unshare-all`, `0` network, RO sysroot).
pub fn compile_rust_to_wasip2_contained(rust_source: &str) -> Result<(Vec<u8>, f64, String), String> {
    if rust_source.trim().is_empty() {
        return Err("forge_wasm_tool requires non-empty rust_source".into());
    }
    if rust_source.len() > MAX_FORGE_SOURCE_BYTES {
        return Err(format!(
            "rust_source too large ({} bytes > {MAX_FORGE_SOURCE_BYTES} byte limit)",
            rust_source.len()
        ));
    }
    let tc = discover_wasm_rustc()?;
    let tmp_id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let work_dir = env::temp_dir().join(format!(
        "crucible-wasm-forge-{}-{tmp_id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir)
        .map_err(|e| format!("mkdir {}: {e}", work_dir.display()))?;
    let src_path = work_dir.join("tool.rs");
    let out_path = work_dir.join("tool.wasm");
    fs::write(&src_path, rust_source)
        .map_err(|e| format!("write {}: {e}", src_path.display()))?;

    let mut bwrap_args: Vec<String> = vec![
        "--unshare-all".into(),
        "--die-with-parent".into(),
        "--new-session".into(),
        "--clearenv".into(),
        "--setenv".into(),
        "PATH".into(),
        "/usr/bin:/bin".into(),
        "--setenv".into(),
        "HOME".into(),
        "/work".into(),
        "--setenv".into(),
        "TMPDIR".into(),
        "/work".into(),
        "--proc".into(),
        "/proc".into(),
        "--dev".into(),
        "/dev".into(),
        "--tmpfs".into(),
        "/tmp".into(),
    ];

    for ro in ["/usr", "/lib", "/lib64", "/bin", "/etc/alternatives"] {
        if Path::new(ro).exists() {
            bwrap_args.push("--ro-bind".into());
            bwrap_args.push(ro.into());
            bwrap_args.push(ro.into());
        }
    }

    let sysroot_str = tc.sysroot.to_string_lossy().to_string();
    bwrap_args.push("--ro-bind".into());
    bwrap_args.push(sysroot_str.clone());
    bwrap_args.push(sysroot_str.clone());

    if let Some(rustc_dir) = tc.rustc.parent() {
        if !rustc_dir.starts_with(&tc.sysroot) && !rustc_dir.starts_with("/usr") {
            let rd = rustc_dir.to_string_lossy().to_string();
            bwrap_args.push("--ro-bind".into());
            bwrap_args.push(rd.clone());
            bwrap_args.push(rd);
        }
    }

    bwrap_args.push("--bind".into());
    bwrap_args.push(work_dir.to_string_lossy().to_string());
    bwrap_args.push("/work".into());
    bwrap_args.push("--chdir".into());
    bwrap_args.push("/work".into());
    bwrap_args.push("--".into());

    bwrap_args.push(tc.rustc.to_string_lossy().to_string());
    bwrap_args.push("--edition=2024".into());
    bwrap_args.push("--target=wasm32-wasip2".into());
    bwrap_args.push("--sysroot".into());
    bwrap_args.push(sysroot_str);
    bwrap_args.push("-C".into());
    bwrap_args.push("opt-level=s".into());
    bwrap_args.push("-C".into());
    bwrap_args.push("strip=symbols".into());
    bwrap_args.push("/work/tool.rs".into());
    bwrap_args.push("-o".into());
    bwrap_args.push("/work/tool.wasm".into());

    let use_systemd = systemd_user_scope_available();
    let containment = if use_systemd {
        "systemd-run(MemoryMax=4G)+bwrap(unshare-all)".to_string()
    } else {
        "bwrap(unshare-all)".to_string()
    };

    let t0 = Instant::now();
    let mut cmd = if use_systemd {
        let mut c = Command::new("systemd-run");
        if env::var_os("DBUS_SESSION_BUS_ADDRESS").is_none() {
            if let Ok(xdg) = env::var("XDG_RUNTIME_DIR") {
                let bus = PathBuf::from(xdg).join("bus");
                if bus.exists() {
                    c.env(
                        "DBUS_SESSION_BUS_ADDRESS",
                        format!("unix:path={}", bus.display()),
                    );
                }
            }
        }
        c.args(["--user", "--scope", "-p", "MemoryMax=4G", "--quiet", "--", "bwrap"]);
        c.args(&bwrap_args);
        c
    } else {
        let mut c = Command::new("bwrap");
        c.args(&bwrap_args);
        c
    };

    let child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            let _ = fs::remove_dir_all(&work_dir);
            format!("spawn bwrap wasm compiler: {e}")
        })?;

    let res = run_with_timeout(child, Duration::from_secs(FORGE_WALL_TIMEOUT_SECS));
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let (code, _stdout, stderr) = match res {
        Ok(v) => v,
        Err(e) => {
            let _ = fs::remove_dir_all(&work_dir);
            return Err(e);
        }
    };

    if code != 0 || !out_path.is_file() {
        let _ = fs::remove_dir_all(&work_dir);
        let msg = stderr.trim();
        let brief: String = msg.chars().take(1200).collect();
        return Err(format!("CompileFailed (exit={code}): {brief}"));
    }

    let wasm_bytes = fs::read(&out_path).map_err(|e| {
        let _ = fs::remove_dir_all(&work_dir);
        format!("read compiled tool.wasm: {e}")
    })?;
    let _ = fs::remove_dir_all(&work_dir);
    Ok((wasm_bytes, compile_ms, containment))
}

/// Shared content-addressed, Ed25519-signed `W^X` `WASIp2` tool store.
pub struct WasmToolStore {
    root_dir: PathBuf,
    blobs_dir: PathBuf,
    index_path: PathBuf,
    keypair: AuthorKeypair,
    trusted_keys: TrustedKeyStore,
    sandbox: Wasip2Sandbox,
    /// Maps loaded tool name -> precompiled SHA-256 hex inside `self.sandbox`.
    loaded_sha: Mutex<HashMap<String, String>>,
    forge_count: AtomicU64,
}

impl WasmToolStore {
    /// Open or initialize the shared tool store at `root_dir`, persisting local owner Ed25519
    /// keys (`owner.key` `0600` + `owner.pub`) and seeding built-in artifacts when present.
    pub fn open(root_dir: PathBuf) -> Result<Self, String> {
        let blobs_dir = root_dir.join("blobs");
        fs::create_dir_all(&blobs_dir)
            .map_err(|e| format!("mkdir {}: {e}", blobs_dir.display()))?;

        let key_path = root_dir.join("owner.key");
        let pub_path = root_dir.join("owner.pub");
        let keypair = if key_path.is_file() {
            let hex = fs::read_to_string(&key_path)
                .map_err(|e| format!("read {}: {e}", key_path.display()))?;
            let bytes = decode_hex(hex.trim())
                .map_err(|e| format!("corrupt {}: {e}", key_path.display()))?;
            let seed: [u8; 32] = bytes
                .try_into()
                .map_err(|_| format!("{} must be 32 bytes (64 hex chars)", key_path.display()))?;
            AuthorKeypair::from_seed(seed)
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
            kp
        };

        if !pub_path.is_file() {
            fs::write(&pub_path, keypair.public_key_hex())
                .map_err(|e| format!("write {}: {e}", pub_path.display()))?;
        }

        let mut trusted_keys = TrustedKeyStore::new();
        trusted_keys.add_trusted_key(keypair.public_key_hex(), "local-owner")?;

        let sandbox = Wasip2Sandbox::new()?;
        let index_path = root_dir.join("index.json");
        let store = Self {
            root_dir,
            blobs_dir,
            index_path,
            keypair,
            trusted_keys,
            sandbox,
            loaded_sha: Mutex::new(HashMap::new()),
            forge_count: AtomicU64::new(0),
        };
        store.seed_builtin_artifacts();
        Ok(store)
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

    pub fn forge_count(&self) -> u64 {
        self.forge_count.load(Ordering::Relaxed)
    }

    pub fn proc_maps_audit() -> Result<ProcessMapsAudit, String> {
        inspect_proc_self_maps()
    }

    fn seed_builtin_artifacts(&self) {
        let builtins = [
            (
                "code_outline",
                "artifacts/code-outline.wasm",
                "Extract exact 1-indexed start..end symbol ranges (Rust/TS/JS/C/CUDA/Python/Markdown); optional input substring filter",
            ),
            (
                "statement-parse",
                "artifacts/statement-parse.wasm",
                "Parse CSV or OFX financial statements on stdin into JSON totals",
            ),
            (
                "kv-stats",
                "artifacts/kv-stats.wasm",
                "Compute summary statistics over JSON KV metrics on stdin",
            ),
        ];
        let existing = self.read_index_map().unwrap_or_default();
        for (name, rel, desc) in builtins {
            if existing.contains_key(name) {
                continue;
            }
            if let Some(p) = discover_artifact("", rel) {
                if let Ok(bytes) = fs::read(&p) {
                    let _ = self.register_signed_bytes(name, desc, &bytes);
                }
            }
        }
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
                let entry = WasmToolEntry {
                    name: item.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
                    description: item
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    sha256: item
                        .get("sha256")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    byte_len: item
                        .get("byte_len")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as usize,
                    author_pubkey_hex: item
                        .get("author_pubkey_hex")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    signature_hex: item
                        .get("signature_hex")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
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
                })
            })
            .collect();
        let doc = json!({
            "schema_version": "crucible.wasm-tools.v1",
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

    fn register_signed_bytes(
        &self,
        name: &str,
        description: &str,
        wasm_bytes: &[u8],
    ) -> Result<(WasmToolEntry, WasmStaticInspection, f64), String> {
        validate_tool_name(name)?;
        let insp = self.audit_wasm_bytes(wasm_bytes)?;
        let sha256 = digest_to_hex(&sha256_bytes(wasm_bytes));
        let sign_msg = canonical_tool_sign_message(name, &sha256, description);
        let signature_hex = self.keypair.sign_bytes(&sign_msg);
        let entry = WasmToolEntry {
            name: name.to_string(),
            description: description.to_string(),
            sha256: sha256.clone(),
            byte_len: wasm_bytes.len(),
            author_pubkey_hex: self.keypair.public_key_hex(),
            signature_hex,
        };

        let blob_path = self.blobs_dir.join(format!("{sha256}.wasm"));
        if !blob_path.exists() {
            let tmp_id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
            let tmp_blob = self
                .blobs_dir
                .join(format!("{sha256}.wasm.tmp.{}.{tmp_id}", std::process::id()));
            fs::write(&tmp_blob, wasm_bytes)
                .map_err(|e| format!("write {}: {e}", tmp_blob.display()))?;
            fs::rename(&tmp_blob, &blob_path)
                .map_err(|e| format!("rename blob {}: {e}", blob_path.display()))?;
        }

        let (_, _, aot_ms) = self.sandbox.load_component_bytes(name, wasm_bytes)?;
        if let Ok(mut g) = self.loaded_sha.lock() {
            g.insert(name.to_string(), sha256);
        }

        let mut map = self.read_index_map()?;
        map.insert(name.to_string(), entry.clone());
        self.write_index_map_atomic(&map)?;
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

    /// Fail-closed verification + warm resident execution of registered `WASIp2` tool `name`.
    pub fn invoke_tool(
        &self,
        name: &str,
        stdin_bytes: &[u8],
    ) -> Result<WasmToolExecOutcome, String> {
        let t_ver = Instant::now();
        validate_tool_name(name)?;
        let map = self.read_index_map()?;
        let entry = map
            .get(name)
            .ok_or_else(|| format!("ToolNotFound: shared WASIp2 tool '{name}' is not registered"))?;

        if !self.trusted_keys.is_trusted(&entry.author_pubkey_hex) {
            return Err(format!(
                "UntrustedAuthor: key '{}' for tool '{name}' is not in TrustedKeyStore",
                entry.author_pubkey_hex
            ));
        }

        let sign_msg = canonical_tool_sign_message(&entry.name, &entry.sha256, &entry.description);
        verify_ed25519_signature(&entry.author_pubkey_hex, &sign_msg, &entry.signature_hex)?;

        let blob_path = self.blobs_dir.join(format!("{}.wasm", entry.sha256));
        let wasm_bytes = fs::read(&blob_path)
            .map_err(|e| format!("DigestMismatch: missing blob {}: {e}", blob_path.display()))?;
        let actual_sha = digest_to_hex(&sha256_bytes(&wasm_bytes));
        if actual_sha != entry.sha256 {
            return Err(format!(
                "DigestMismatch: tool '{name}' blob sha256 {actual_sha} != signed {}",
                entry.sha256
            ));
        }

        let already_loaded = self
            .loaded_sha
            .lock()
            .ok()
            .and_then(|g| g.get(name).cloned())
            .map(|s| s == entry.sha256)
            .unwrap_or(false);

        if !already_loaded {
            let _ = self.audit_wasm_bytes(&wasm_bytes)?;
            let _ = self.sandbox.load_component_bytes(name, &wasm_bytes)?;
            if let Ok(mut g) = self.loaded_sha.lock() {
                g.insert(name.to_string(), entry.sha256.clone());
            }
        }
        let verify_us = t_ver.elapsed().as_secs_f64() * 1e6;

        // Verified Ed25519-signed tools run with 50M fuel headroom (so 8,000-line / 310 KiB
        // files like qwen4_sm120.cu or systems.tsx complete in ~1 ms without OutOfFuel) while
        // still enforcing 16 MiB memory and 500 ms wall-clock caps. Self-tests on freshly forged
        // tools keep strict 10M default fuel so adversarial infinite-loop bombs trap in < 5 ms.
        let limits = WasmResourceLimits {
            max_fuel: 50_000_000,
            ..WasmResourceLimits::default()
        };
        let res = self.sandbox.run_tool_with_limits(
            name,
            &[],
            stdin_bytes,
            limits,
        )?;
        Ok(WasmToolExecOutcome {
            name: entry.name.clone(),
            sha256: entry.sha256.clone(),
            byte_len: entry.byte_len,
            ok: res.ok,
            trap: res.trap,
            stdout: res.stdout,
            stderr: res.stderr,
            verify_us,
            instantiate_us: res.instantiate_us,
            run_us: res.run_us,
            exec_us: res.instantiate_us + res.run_us,
            cache_hit: already_loaded,
        })
    }

    /// Compile pure-Rust `rust_source` in offline `bwrap`, audit `0` net/FS imports, self-test
    /// in `Wasip2Sandbox` with `test_input` verifying `expected_output_substr`, Ed25519-sign,
    /// store content-addressed in `blobs/<sha256>.wasm` + atomic `index.json`, and precompile
    /// into the resident `W^X` sandbox.
    pub fn forge_tool(
        &self,
        name: &str,
        description: &str,
        rust_source: &str,
        test_input: &str,
        expected_output_substr: &str,
    ) -> Result<ForgeOutcome, String> {
        validate_tool_name(name)?;
        let desc = description.trim();
        if desc.is_empty() {
            return Err("forge_wasm_tool requires non-empty description".into());
        }

        let (wasm_bytes, compile_ms, containment) = compile_rust_to_wasip2_contained(rust_source)?;
        let insp = self.audit_wasm_bytes(&wasm_bytes)?;

        let selftest_key = format!("__selftest_{name}");
        let _ = self.sandbox.load_component_bytes(&selftest_key, &wasm_bytes)?;
        let st_res = self.sandbox.run_tool_with_limits(
            &selftest_key,
            &[],
            test_input.as_bytes(),
            WasmResourceLimits::default(),
        )?;
        if !st_res.ok {
            return Err(format!(
                "SelfTestTrapped: trap={:?} stderr={}",
                st_res.trap,
                st_res.stderr.trim()
            ));
        }
        if !expected_output_substr.is_empty() && !st_res.stdout.contains(expected_output_substr) {
            return Err(format!(
                "SelfTestMismatch: stdout {:?} does not contain expected {:?}",
                st_res.stdout, expected_output_substr
            ));
        }

        let (entry, _, aot_ms) = self.register_signed_bytes(name, desc, &wasm_bytes)?;
        self.forge_count.fetch_add(1, Ordering::Relaxed);
        Ok(ForgeOutcome {
            entry,
            inspection: insp,
            compile_ms,
            aot_ms,
            selftest_us: st_res.instantiate_us + st_res.run_us,
            selftest_stdout: st_res.stdout,
            containment,
        })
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
        assert_eq!(msg, b"crucible-wasm-tool-v1\na\ndeadbeef\ndesc");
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
        let maps = WasmToolStore::proc_maps_audit().unwrap();
        assert_eq!(maps.rwxp_mappings, 0);

        let _ = fs::remove_dir_all(&dir);
    }
}
