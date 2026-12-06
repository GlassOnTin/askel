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
use std::ops::Deref;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use crucible_runtime::sandbox::{
    inspect_proc_self_maps, HwBusCapability, ProcessMapsAudit, ToolComposer, WasmResourceLimits,
    WasmStaticInspection, Wasip2Sandbox,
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
const MAX_TOOL_TEST_CASES: usize = 32;
const MAX_INSPECT_SOURCE_LINES: usize = 160;
const MAX_INSPECT_SOURCE_BYTES: usize = 6_144;

/// Zero-dependency Canonical ABI guest shim for `crucible:hw/bus@0.1.0`, automatically linked into
/// single-file `rustc --target=wasm32-wasip2` builds when `rust_source` references `crucible_hw`.
pub const GUEST_CRUCIBLE_HW_SHIM: &str = r#"
#[allow(dead_code)]
pub mod crucible_hw {
    #[used]
    #[unsafe(link_section = "component-type:crucible:hw:0.1.0")]
    pub static _COMPONENT_TYPE: [u8; 254] = [0,97,115,109,13,0,1,0,0,25,22,119,105,116,45,99,111,109,112,111,110,101,110,116,45,101,110,99,111,100,105,110,103,4,0,7,153,1,1,65,2,1,65,2,1,66,10,1,106,1,115,1,115,1,64,0,0,0,4,0,4,105,110,102,111,1,1,1,112,125,1,106,1,2,1,115,1,64,2,2,116,120,2,6,114,120,45,108,101,110,121,0,3,4,0,4,120,102,101,114,1,4,1,106,1,121,1,115,1,64,1,7,115,97,109,112,108,101,115,2,0,5,4,0,9,112,99,109,45,119,114,105,116,101,1,6,3,0,21,99,114,117,99,105,98,108,101,58,104,119,47,98,117,115,64,48,46,49,46,48,5,0,4,0,24,99,114,117,99,105,98,108,101,58,104,119,47,100,114,105,118,101,114,64,48,46,49,46,48,4,0,11,12,1,0,6,100,114,105,118,101,114,3,0,0,0,47,9,112,114,111,100,117,99,101,114,115,1,12,112,114,111,99,101,115,115,101,100,45,98,121,1,13,119,105,116,45,99,111,109,112,111,110,101,110,116,7,48,46,50,54,51,46,48];

    #[repr(C, align(4))]
    struct RetArea([usize; 3]);

    #[link(wasm_import_module = "crucible:hw/bus@0.1.0")]
    unsafe extern "C" {
        #[link_name = "info"]
        fn raw_info(ret: *mut RetArea);
        #[link_name = "xfer"]
        fn raw_xfer(tx_ptr: *const u8, tx_len: usize, rx_len: i32, ret: *mut RetArea);
        #[link_name = "pcm-write"]
        fn raw_pcm_write(ptr: *const u8, len: usize, ret: *mut RetArea);
    }

    pub fn info() -> Result<String, String> {
        let mut r = RetArea([0; 3]);
        unsafe {
            raw_info(&mut r);
            if r.0[0] == 0 {
                Ok(String::from_raw_parts(r.0[1] as *mut u8, r.0[2], r.0[2]))
            } else {
                Err(String::from_raw_parts(r.0[1] as *mut u8, r.0[2], r.0[2]))
            }
        }
    }

    pub fn xfer(tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        let mut r = RetArea([0; 3]);
        unsafe {
            raw_xfer(tx.as_ptr(), tx.len(), rx_len as i32, &mut r);
            if r.0[0] == 0 {
                Ok(Vec::from_raw_parts(r.0[1] as *mut u8, r.0[2], r.0[2]))
            } else {
                Err(String::from_raw_parts(r.0[1] as *mut u8, r.0[2], r.0[2]))
            }
        }
    }

    pub fn pcm_write(samples: &[u8]) -> Result<u32, String> {
        let mut r = RetArea([0; 3]);
        unsafe {
            raw_pcm_write(samples.as_ptr(), samples.len(), &mut r);
            if r.0[0] == 0 {
                Ok(r.0[1] as u32)
            } else {
                Err(String::from_raw_parts(r.0[1] as *mut u8, r.0[2], r.0[2]))
            }
        }
    }

    pub fn pcm_flush() -> Result<u32, String> {
        pcm_write(b"FLUSH")
    }

    pub fn usb_descriptors(max_len: u32) -> Result<Vec<u8>, String> {
        xfer(&[0x00], max_len.clamp(18, 4096))
    }

    pub fn usb_control_in(
        req_type: u8,
        req: u8,
        w_value: u16,
        w_index: u16,
        rx_len: u16,
    ) -> Result<Vec<u8>, String> {
        let [vl, vh] = w_value.to_le_bytes();
        let [il, ih] = w_index.to_le_bytes();
        xfer(&[0x01, req_type | 0x80, req, vl, vh, il, ih], rx_len as u32)
    }

    pub fn usb_control_out(
        req_type: u8,
        req: u8,
        w_value: u16,
        w_index: u16,
        data: &[u8],
    ) -> Result<u32, String> {
        let [vl, vh] = w_value.to_le_bytes();
        let [il, ih] = w_index.to_le_bytes();
        let mut pkt = Vec::with_capacity(7 + data.len());
        pkt.extend_from_slice(&[0x01, req_type & !0x80, req, vl, vh, il, ih]);
        pkt.extend_from_slice(data);
        let b = xfer(&pkt, 4)?;
        Ok(if b.len() >= 4 {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            0
        })
    }

    pub fn usb_bulk_in(ep: u8, rx_len: u32) -> Result<Vec<u8>, String> {
        xfer(&[0x02, ep | 0x80], rx_len)
    }

    pub fn usb_bulk_out(ep: u8, data: &[u8]) -> Result<u32, String> {
        let mut pkt = Vec::with_capacity(2 + data.len());
        pkt.push(0x02);
        pkt.push(ep & !0x80);
        pkt.extend_from_slice(data);
        let b = xfer(&pkt, 4)?;
        Ok(if b.len() >= 4 {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            0
        })
    }

    pub fn gpio_chip_info() -> Result<Vec<u8>, String> {
        xfer(&[0x01], 68)
    }

    pub fn gpio_line_info(offset: u32) -> Result<Vec<u8>, String> {
        let [b0, b1, b2, b3] = offset.to_le_bytes();
        xfer(&[0x02, b0, b1, b2, b3], 256)
    }

    pub fn gpio_read_lines(offsets: &[u32]) -> Result<u64, String> {
        if offsets.is_empty() || offsets.len() > 64 {
            return Err("expected 1..=64 GPIO line offsets".into());
        }
        let mut pkt = Vec::with_capacity(2 + offsets.len() * 4);
        pkt.push(0x03);
        pkt.push(offsets.len() as u8);
        for &off in offsets {
            pkt.extend_from_slice(&off.to_le_bytes());
        }
        let b = xfer(&pkt, 8)?;
        if b.len() < 8 {
            return Err("short GPIO read response".into());
        }
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    pub fn hid_report_descriptor(max_len: u32) -> Result<Vec<u8>, String> {
        xfer(&[0x00], max_len.clamp(1, 4096))
    }
}
"#;

/// Zero-dependency Canonical ABI guest shim for `crucible:tools/compose@0.1.0`, automatically
/// linked into single-file `rustc --target=wasm32-wasip2` builds when `rust_source` references
/// `crucible_tools` (`V50`).
pub const GUEST_CRUCIBLE_TOOLS_SHIM: &str = r#"
#[allow(dead_code)]
pub mod crucible_tools {
    #[used]
    #[unsafe(link_section = "component-type:crucible:tools:0.1.0")]
    pub static _COMPONENT_TYPE: [u8; 212] = [0,97,115,109,13,0,1,0,0,25,22,119,105,116,45,99,111,109,112,111,110,101,110,116,45,101,110,99,111,100,105,110,103,4,0,7,112,1,65,2,1,65,2,1,66,4,1,112,125,1,106,1,0,1,115,1,64,2,6,116,97,114,103,101,116,115,5,105,110,112,117,116,0,0,1,4,0,4,99,97,108,108,1,2,3,0,28,99,114,117,99,105,98,108,101,58,116,111,111,108,115,47,99,111,109,112,111,115,101,64,48,46,49,46,48,5,0,4,0,27,99,114,117,99,105,98,108,101,58,116,111,111,108,115,47,99,97,108,108,101,114,64,48,46,49,46,48,4,0,11,12,1,0,6,99,97,108,108,101,114,3,0,0,0,47,9,112,114,111,100,117,99,101,114,115,1,12,112,114,111,99,101,115,115,101,100,45,98,121,1,13,119,105,116,45,99,111,109,112,111,110,101,110,116,7,48,46,50,54,51,46,48];

    #[repr(C, align(4))]
    struct RetArea([usize; 3]);

    #[link(wasm_import_module = "crucible:tools/compose@0.1.0")]
    unsafe extern "C" {
        #[link_name = "call"]
        fn raw_call(
            t_ptr: *const u8,
            t_len: usize,
            in_ptr: *const u8,
            in_len: usize,
            ret: *mut RetArea,
        );
    }

    pub fn call(target: &str, input: &[u8]) -> Result<Vec<u8>, String> {
        let mut r = RetArea([0; 3]);
        unsafe {
            raw_call(
                target.as_ptr(),
                target.len(),
                input.as_ptr(),
                input.len(),
                &mut r,
            );
            if r.0[0] == 0 {
                Ok(Vec::from_raw_parts(r.0[1] as *mut u8, r.0[2], r.0[2]))
            } else {
                Err(String::from_raw_parts(r.0[1] as *mut u8, r.0[2], r.0[2]))
            }
        }
    }

    pub fn call_str(target: &str, input: &str) -> Result<String, String> {
        let out = call(target, input.as_bytes())?;
        Ok(String::from_utf8_lossy(&out).trim().to_string())
    }
}
"#;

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

/// Canonical `v1` signing payload for legacy binary-only shared `WASIp2` tool entries.
pub fn canonical_tool_sign_message(name: &str, sha256: &str, description: &str) -> Vec<u8> {
    format!("crucible-wasm-tool-v1\n{name}\n{sha256}\n{description}").into_bytes()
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
/// version counter, and cumulative regression test suite under Ed25519 (`V42`).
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
        "crucible-wasm-tool-v2\n{name}\n{sha256}\n{description}\nv={version}\nsrc={}\nprev={}\ntests={tests_sha}",
        source_sha256.unwrap_or("-"),
        prev_sha256.unwrap_or("-"),
    )
    .into_bytes()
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
    let mut effective_source = rust_source.to_string();
    if rust_source.contains("crucible_hw") && !rust_source.contains("mod crucible_hw") {
        effective_source.push('\n');
        effective_source.push_str(GUEST_CRUCIBLE_HW_SHIM);
    }
    if rust_source.contains("crucible_tools") && !rust_source.contains("mod crucible_tools") {
        effective_source.push('\n');
        effective_source.push_str(GUEST_CRUCIBLE_TOOLS_SHIM);
    }
    fs::write(&src_path, effective_source)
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

#[derive(Clone)]
struct SeededBuiltinCache {
    name: &'static str,
    description: &'static str,
    wasm_bytes: Vec<u8>,
    rust_source: Option<String>,
    test_cases: Vec<WasmToolTestCase>,
    max_selftest_fuel: u64,
}

fn builtin_seed_specs() -> &'static [SeededBuiltinCache] {
    static CACHE: OnceLock<Vec<SeededBuiltinCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let specs: [(&'static str, &'static str, &'static str, &'static str, &[(&str, &str)]); 2] = [
            (
                "code_outline",
                "artifacts/code-outline.wasm",
                "crucible/wasm-tools/code-outline/src/main.rs",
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
                "statement-parse",
                "artifacts/statement-parse.wasm",
                "crucible/wasm-statement/src/main.rs",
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
        out
    })
}

/// Shared content-addressed, Ed25519-signed `W^X` `WASIp2` tool store.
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
    index_path: PathBuf,
    keypair: AuthorKeypair,
    trusted_keys: TrustedKeyStore,
    sandbox: Wasip2Sandbox,
    /// Maps loaded tool name -> precompiled SHA-256 hex inside `self.sandbox`.
    loaded_sha: Mutex<HashMap<String, String>>,
    forge_count: AtomicU64,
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
        let sandbox_key = if let Some((opt_name, sha)) = t.split_once('@') {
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
            let key = format!("@blob_{sha_lc}");
            let already = self
                .loaded_sha
                .lock()
                .ok()
                .and_then(|g| g.get(&key).cloned())
                .map(|s| s == sha_lc)
                .unwrap_or(false);
            if !already {
                let _ = store.audit_wasm_bytes(&wasm_bytes)?;
                let _ = self.sandbox.load_component_bytes(&key, &wasm_bytes)?;
                if let Ok(mut g) = self.loaded_sha.lock() {
                    g.insert(key.clone(), sha_lc);
                }
            }
            key
        } else {
            validate_tool_name(t)?;
            let map = store.read_index_map()?;
            let entry = map.get(t).ok_or_else(|| {
                format!("ToolNotFound: shared WASIp2 tool '{t}' is not registered")
            })?;
            store.verify_entry_signature(entry)?;
            let wasm_bytes = store.verify_and_read_blob(t, &entry.sha256)?;
            let already = self
                .loaded_sha
                .lock()
                .ok()
                .and_then(|g| g.get(t).cloned())
                .map(|s| s == entry.sha256)
                .unwrap_or(false);
            if !already {
                let _ = store.audit_wasm_bytes(&wasm_bytes)?;
                let _ = self.sandbox.load_component_bytes(t, &wasm_bytes)?;
                if let Ok(mut g) = self.loaded_sha.lock() {
                    g.insert(t.to_string(), entry.sha256.clone());
                }
            }
            t.to_string()
        };

        let limits = WasmResourceLimits {
            max_fuel: fuel_budget.max(1),
            ..WasmResourceLimits::default()
        };
        // Zero ambient hardware escalation: composed inner calls never inherit `hw_bus`.
        let res = self.sandbox.run_tool_with_caps(
            &sandbox_key,
            &[],
            input,
            limits,
            None,
            Some(store.composer_handle()),
            depth,
        )?;
        if !res.ok {
            return Err(format!(
                "ComposedToolTrapped({t}): trap={:?} stderr={}",
                res.trap,
                res.stderr.trim()
            ));
        }
        Ok((res.stdout_bytes, res.fuel_used))
    }
}

impl WasmToolStore {
    /// Open or initialize the shared tool store at `root_dir`, persisting local owner Ed25519
    /// keys (`owner.key` `0600` + `owner.pub`) and seeding built-in artifacts when present.
    pub fn open(root_dir: PathBuf) -> Result<Self, String> {
        let blobs_dir = root_dir.join("blobs");
        let sources_dir = root_dir.join("sources");
        let meta_dir = root_dir.join("meta");
        for dir in [&blobs_dir, &sources_dir, &meta_dir] {
            fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
        }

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
            inner: Arc::new_cyclic(|weak| WasmToolStoreInner {
                self_weak: weak.clone(),
                root_dir,
                blobs_dir,
                sources_dir,
                meta_dir,
                index_path,
                keypair,
                trusted_keys,
                sandbox,
                loaded_sha: Mutex::new(HashMap::new()),
                forge_count: AtomicU64::new(0),
            }),
        };
        store.seed_builtin_artifacts();
        Ok(store)
    }

    pub fn composer_handle(&self) -> Arc<dyn ToolComposer> {
        Arc::clone(&self.inner) as Arc<dyn ToolComposer>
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
        let existing = self.read_index_map().unwrap_or_default();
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
                spec.name,
                spec.description,
                &spec.wasm_bytes,
                spec.rust_source.as_deref(),
                None,
                1,
                spec.max_selftest_fuel,
                &spec.test_cases,
                false,
            );
        }
    }

    fn parse_test_cases_json(val: Option<&Value>) -> Vec<WasmToolTestCase> {
        let Some(arr) = val.and_then(Value::as_array) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(arr.len());
        for tc in arr {
            let input = tc
                .get("input")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let expected_output_substr = tc
                .get("expected_output_substr")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            out.push(WasmToolTestCase {
                input,
                expected_output_substr,
            });
        }
        out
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
                    sig_version: item
                        .get("sig_version")
                        .and_then(Value::as_u64)
                        .unwrap_or(1) as u8,
                    version: item
                        .get("version")
                        .and_then(Value::as_u64)
                        .unwrap_or(1)
                        .max(1) as u32,
                    source_sha256: item
                        .get("source_sha256")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                    prev_sha256: item
                        .get("prev_sha256")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                    max_selftest_fuel: item
                        .get("max_selftest_fuel")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                    test_cases: Self::parse_test_cases_json(item.get("test_cases")),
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
                })
            })
            .collect();
        let doc = json!({
            "schema_version": "crucible.wasm-tools.v2",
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
        verify_ed25519_signature(&entry.author_pubkey_hex, &msg, &entry.signature_hex)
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
        };

        let aot_ms = if precompile_now {
            let (_, _, ms) = self.sandbox.load_component_bytes(name, wasm_bytes)?;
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
            let _ = self.audit_wasm_bytes(&wasm_bytes)?;
            let _ = self.sandbox.load_component_bytes(name, &wasm_bytes)?;
            if let Ok(mut g) = self.loaded_sha.lock() {
                g.insert(name.to_string(), entry.sha256.clone());
            }
        }
        let verify_us = t_ver.elapsed().as_secs_f64() * 1e6;

        let limits = WasmResourceLimits {
            max_fuel: 50_000_000,
            ..WasmResourceLimits::default()
        };
        let res = self.sandbox.run_tool_with_caps(
            name,
            &[],
            stdin_bytes,
            limits,
            hw_bus,
            Some(self.composer_handle()),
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

    /// Fail-closed meta-inspection of a registered `WASIp2` tool: verifies Ed25519 signature,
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
        out.push_str(&format!(
            "WASIp2 tool: {} (v{}, sig_v{})\n",
            e.name, e.version, e.sig_version
        ));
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
            "wasi_audit: kind={}, net_imports=0, fs_imports=0, hw_imports=[{}], compose_imports=[{}], imports={}, exports=[{}]\n",
            si.kind,
            si.hw_imports.join(", "),
            si.compose_imports.join(", "),
            si.imports.len(),
            si.exports.join(", ")
        ));
        out.push_str(&format!(
            "selftest: {} regression case(s), max_fuel_used={} / 10000000\n",
            e.test_cases.len(),
            e.max_selftest_fuel
        ));
        for (idx, tc) in e.test_cases.iter().enumerate() {
            let inp_preview: String = tc.input.chars().take(160).collect();
            out.push_str(&format!(
                "  case[{idx}]: input={inp_preview:?} -> expects {:?}\n",
                tc.expected_output_substr
            ));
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
                        let req_e = end_line
                            .unwrap_or(s + MAX_INSPECT_SOURCE_LINES - 1)
                            .max(s)
                            .min(s + MAX_INSPECT_SOURCE_LINES - 1)
                            .min(total);
                        let mut body = String::new();
                        let mut actual_e = s - 1;
                        let mut truncated = false;
                        for (off, line) in lines[(s - 1)..req_e].iter().enumerate() {
                            let numbered = format!("{:>4} | {line}\n", s + off);
                            if off > 0 && body.len() + numbered.len() > MAX_INSPECT_SOURCE_BYTES {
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
                            out.push_str(&format!(
                                "[source truncated; pass name={:?} start_line={} end_line={} to list_wasm_tools to read further]\n",
                                e.name,
                                actual_e + 1,
                                (actual_e + MAX_INSPECT_SOURCE_LINES).min(total)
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
    /// Ed25519-sign `v2`, persist `blobs/<sha>.wasm` + `sources/<sha>.rs` + `meta/<sha>.json`,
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
        validate_tool_name(name)?;
        let desc = description.trim();
        if desc.is_empty() {
            return Err("forge_wasm_tool requires non-empty description".into());
        }

        let map = self.read_index_map()?;
        let prev_entry = if let Some(prev) = map.get(name) {
            // Fail-closed: verify existing entry signature + blob BEFORE trusting its test_cases
            // so tampering with `index.json` cannot strip prior regression tests!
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

        let (wasm_bytes, compile_ms, containment) = compile_rust_to_wasip2_contained(rust_source)?;
        let insp = self.audit_wasm_bytes(&wasm_bytes)?;

        let selftest_key = format!("__selftest_{name}");
        let _ = self.sandbox.load_component_bytes(&selftest_key, &wasm_bytes)?;

        let mut total_selftest_us = 0.0f64;
        let mut max_selftest_fuel = 0u64;
        let mut last_stdout = String::new();
        let mut last_ppm: Option<(u32, u32, Vec<u8>)> = None;

        for (idx, tc) in cumulative.iter().enumerate() {
            let st_res = self.sandbox.run_tool_with_caps(
                &selftest_key,
                &[],
                tc.input.as_bytes(),
                WasmResourceLimits::default(),
                None,
                Some(self.composer_handle()),
                0,
            )?;
            total_selftest_us += st_res.instantiate_us + st_res.run_us;
            max_selftest_fuel = max_selftest_fuel.max(st_res.fuel_used);
            if !st_res.ok {
                if idx < prior_count {
                    return Err(format!(
                        "RegressionRatchetFailed: prior test_case[{idx}] trapped: trap={:?} stderr={}",
                        st_res.trap,
                        st_res.stderr.trim()
                    ));
                }
                return Err(format!(
                    "SelfTestTrapped: case[{idx}] trap={:?} stderr={}",
                    st_res.trap,
                    st_res.stderr.trim()
                ));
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
            if !tc.expected_output_substr.is_empty()
                && !st_res.stdout.contains(&tc.expected_output_substr)
            {
                let preview: String = if st_res.stdout.chars().count() > 320 {
                    let head: String = st_res.stdout.chars().take(320).collect();
                    format!("{head}... ({} B total)", st_res.stdout_bytes.len())
                } else {
                    st_res.stdout.clone()
                };
                if idx < prior_count {
                    return Err(format!(
                        "RegressionRatchetFailed: prior test_case[{idx}] stdout {preview:?} missing expected {:?}",
                        tc.expected_output_substr
                    ));
                }
                return Err(format!(
                    "SelfTestMismatch: stdout {preview:?} does not contain expected {:?}",
                    tc.expected_output_substr
                ));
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

        // Do not store empty no-op `("", "")` synthetic test cases if `expected_output_substr` was empty
        // unless it was the sole case and `test_input` was non-empty.
        let persisted_cases: Vec<WasmToolTestCase> = cumulative
            .into_iter()
            .filter(|c| !c.input.is_empty() || !c.expected_output_substr.is_empty())
            .collect();
        let total_test_cases = persisted_cases.len();

        let (entry, _, aot_ms) = self.register_signed_version(
            name,
            desc,
            &wasm_bytes,
            Some(rust_source),
            prev_sha_link,
            next_version,
            max_selftest_fuel,
            &persisted_cases,
            true,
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
        let (desc, version, src_sha, older_prev, max_fuel, cases) = if meta_path.is_file() {
            let raw = fs::read_to_string(&meta_path)
                .map_err(|e| format!("read {}: {e}", meta_path.display()))?;
            let doc: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("parse {}: {e}", meta_path.display()))?;
            let d = doc
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or(&cur.description)
                .to_string();
            let v = doc
                .get("version")
                .and_then(Value::as_u64)
                .unwrap_or_else(|| cur.version.saturating_sub(1).max(1) as u64) as u32;
            let s_sha = doc
                .get("source_sha256")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let p_sha = doc
                .get("prev_sha256")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let mf = doc
                .get("max_selftest_fuel")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let tc = Self::parse_test_cases_json(doc.get("test_cases"));
            (d, v, s_sha, p_sha, mf, tc)
        } else {
            (
                cur.description.clone(),
                cur.version.saturating_sub(1).max(1),
                None,
                None,
                0,
                Vec::new(),
            )
        };

        let rust_src = self.verify_and_read_source(name, &prev_sha, src_sha.as_deref())?;

        // Re-verify restored self-tests fail-closed before activating
        let selftest_key = format!("__rollback_{name}");
        let _ = self.sandbox.load_component_bytes(&selftest_key, &wasm_bytes)?;
        for (idx, tc) in cases.iter().enumerate() {
            let r = self.sandbox.run_tool_with_limits(
                &selftest_key,
                &[],
                tc.input.as_bytes(),
                WasmResourceLimits::default(),
            )?;
            if !r.ok
                || (!tc.expected_output_substr.is_empty()
                    && !r.stdout.contains(&tc.expected_output_substr))
            {
                return Err(format!(
                    "RollbackSelfTestFailed: restored case[{idx}] failed (ok={}, trap={:?})",
                    r.ok, r.trap
                ));
            }
        }

        let (restored, _, _) = self.register_signed_version(
            name,
            &desc,
            &wasm_bytes,
            rust_src.as_deref(),
            older_prev,
            version,
            max_fuel,
            &cases,
            true,
        )?;
        Ok(restored)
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
}
