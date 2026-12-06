//! Zero-dependency Canonical ABI guest shims (`askel_hw`, `askel_tools`, `askel_blobs`, with
//! `crucible_*` compatibility aliases) and contained offline `bwrap` `rustc --target=wasm32-wasip2`
//! compiler (`+simd128`, `opt-level=3`).

use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) const MAX_FORGE_SOURCE_BYTES: usize = 64 * 1024;
const FORGE_WALL_TIMEOUT_SECS: u64 = 15;

/// Located `rustc` + sysroot carrying `lib/rustlib/wasm32-wasip2`.
#[derive(Debug, Clone)]
pub struct WasmToolchain {
    pub rustc: PathBuf,
    pub sysroot: PathBuf,
}

/// Zero-dependency Canonical ABI guest shim for `askel:hw/bus@0.1.0`, automatically linked into
/// single-file `rustc --target=wasm32-wasip2` builds when `rust_source` references `askel_hw`
/// or `crucible_hw`.
pub const GUEST_ASKEL_HW_SHIM: &str = r#"
#[allow(dead_code)]
pub mod askel_hw {
    #[used]
    #[unsafe(link_section = "component-type:askel:hw:0.1.0")]
    pub static _COMPONENT_TYPE: [u8; 248] = [0,97,115,109,13,0,1,0,0,25,22,119,105,116,45,99,111,109,112,111,110,101,110,116,45,101,110,99,111,100,105,110,103,4,0,7,147,1,1,65,2,1,65,2,1,66,10,1,106,1,115,1,115,1,64,0,0,0,4,0,4,105,110,102,111,1,1,1,112,125,1,106,1,2,1,115,1,64,2,2,116,120,2,6,114,120,45,108,101,110,121,0,3,4,0,4,120,102,101,114,1,4,1,106,1,121,1,115,1,64,1,7,115,97,109,112,108,101,115,2,0,5,4,0,9,112,99,109,45,119,114,105,116,101,1,6,3,0,18,97,115,107,101,108,58,104,119,47,98,117,115,64,48,46,49,46,48,5,0,4,0,21,97,115,107,101,108,58,104,119,47,100,114,105,118,101,114,64,48,46,49,46,48,4,0,11,12,1,0,6,100,114,105,118,101,114,3,0,0,0,47,9,112,114,111,100,117,99,101,114,115,1,12,112,114,111,99,101,115,115,101,100,45,98,121,1,13,119,105,116,45,99,111,109,112,111,110,101,110,116,7,48,46,50,54,51,46,48];

    #[repr(C, align(4))]
    struct RetArea([usize; 3]);

    #[link(wasm_import_module = "askel:hw/bus@0.1.0")]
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

    pub fn pcm_status() -> Result<String, String> {
        let b = xfer(&[0x00], 1024)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }

    pub fn pcm_read(rx_bytes: u32, timeout_ms: u16) -> Result<Vec<u8>, String> {
        let [t0, t1] = timeout_ms.to_le_bytes();
        xfer(&[0x01, t0, t1], rx_bytes)
    }

    pub fn pcm_configure(rate: u32, channels: u8) -> Result<u32, String> {
        let [r0, r1, r2, r3] = rate.to_le_bytes();
        let b = xfer(&[0x02, r0, r1, r2, r3, channels], 4)?;
        Ok(if b.len() >= 4 {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            0
        })
    }

    pub fn pcm_capture_stop() -> Result<(), String> {
        let _ = xfer(&[0x03, 0], 4)?;
        Ok(())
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
#[allow(unused_imports)]
pub use askel_hw as crucible_hw;
"#;
pub const GUEST_CRUCIBLE_HW_SHIM: &str = GUEST_ASKEL_HW_SHIM;

/// Zero-dependency Canonical ABI guest shim for `askel:tools/compose@0.1.0`, automatically
/// linked into single-file `rustc --target=wasm32-wasip2` builds when `rust_source` references
/// `askel_tools` or `crucible_tools` (`V50`).
pub const GUEST_ASKEL_TOOLS_SHIM: &str = r#"
#[allow(dead_code)]
pub mod askel_tools {
    #[used]
    #[unsafe(link_section = "component-type:askel:tools:0.1.0")]
    pub static _COMPONENT_TYPE: [u8; 206] = [0,97,115,109,13,0,1,0,0,25,22,119,105,116,45,99,111,109,112,111,110,101,110,116,45,101,110,99,111,100,105,110,103,4,0,7,106,1,65,2,1,65,2,1,66,4,1,112,125,1,106,1,0,1,115,1,64,2,6,116,97,114,103,101,116,115,5,105,110,112,117,116,0,0,1,4,0,4,99,97,108,108,1,2,3,0,25,97,115,107,101,108,58,116,111,111,108,115,47,99,111,109,112,111,115,101,64,48,46,49,46,48,5,0,4,0,24,97,115,107,101,108,58,116,111,111,108,115,47,99,97,108,108,101,114,64,48,46,49,46,48,4,0,11,12,1,0,6,99,97,108,108,101,114,3,0,0,0,47,9,112,114,111,100,117,99,101,114,115,1,12,112,114,111,99,101,115,115,101,100,45,98,121,1,13,119,105,116,45,99,111,109,112,111,110,101,110,116,7,48,46,50,54,51,46,48];

    #[repr(C, align(4))]
    struct RetArea([usize; 3]);

    #[link(wasm_import_module = "askel:tools/compose@0.1.0")]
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
#[allow(unused_imports)]
pub use askel_tools as crucible_tools;
"#;
pub const GUEST_CRUCIBLE_TOOLS_SHIM: &str = GUEST_ASKEL_TOOLS_SHIM;

/// Zero-dependency Canonical ABI guest shim for `askel:blobs/cas@0.1.0`, automatically linked
/// into single-file `rustc --target=wasm32-wasip2` builds when `rust_source` references
/// `askel_blobs` or `crucible_blobs` (`V54`).
pub const GUEST_ASKEL_BLOBS_SHIM: &str = r#"
#[allow(dead_code)]
pub mod askel_blobs {
    #[used]
    #[unsafe(link_section = "component-type:askel:blobs:0.1.0")]
    pub static _COMPONENT_TYPE: [u8; 199] = [0,97,115,109,13,0,1,0,0,25,22,119,105,116,45,99,111,109,112,111,110,101,110,116,45,101,110,99,111,100,105,110,103,4,0,7,99,1,65,2,1,65,2,1,66,4,1,112,125,1,106,1,0,1,115,1,64,2,6,115,104,97,50,53,54,115,3,114,101,113,0,0,1,4,0,3,103,101,116,1,2,3,0,21,97,115,107,101,108,58,98,108,111,98,115,47,99,97,115,64,48,46,49,46,48,5,0,4,0,24,97,115,107,101,108,58,98,108,111,98,115,47,114,101,97,100,101,114,64,48,46,49,46,48,4,0,11,12,1,0,6,114,101,97,100,101,114,3,0,0,0,47,9,112,114,111,100,117,99,101,114,115,1,12,112,114,111,99,101,115,115,101,100,45,98,121,1,13,119,105,116,45,99,111,109,112,111,110,101,110,116,7,48,46,50,54,51,46,48];

    #[repr(C, align(4))]
    struct RetArea([usize; 3]);

    #[link(wasm_import_module = "askel:blobs/cas@0.1.0")]
    unsafe extern "C" {
        #[link_name = "get"]
        fn raw_get(
            sha_ptr: *const u8,
            sha_len: usize,
            req_ptr: *const u8,
            req_len: usize,
            ret: *mut RetArea,
        );
    }

    fn call_get(sha256: &str, req: &[u8]) -> Result<Vec<u8>, String> {
        let mut r = RetArea([0; 3]);
        unsafe {
            raw_get(
                sha256.as_ptr(),
                sha256.len(),
                req.as_ptr(),
                req.len(),
                &mut r,
            );
            if r.0[0] == 0 {
                Ok(Vec::from_raw_parts(r.0[1] as *mut u8, r.0[2], r.0[2]))
            } else {
                Err(String::from_raw_parts(r.0[1] as *mut u8, r.0[2], r.0[2]))
            }
        }
    }

    pub fn len(sha256: &str) -> Result<u64, String> {
        let b = call_get(sha256, &[])?;
        if b.len() < 8 {
            return Err("short CAS len reply".into());
        }
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    pub fn read(sha256: &str, offset: u64, max_len: u32) -> Result<Vec<u8>, String> {
        let mut req = [0u8; 12];
        req[0..8].copy_from_slice(&offset.to_le_bytes());
        req[8..12].copy_from_slice(&max_len.to_le_bytes());
        call_get(sha256, &req)
    }

    pub fn read_f32_le(sha256: &str, float_offset: u64, count: u32) -> Result<Vec<f32>, String> {
        let raw = read(sha256, float_offset * 4, count * 4)?;
        let mut out = Vec::with_capacity(raw.len() / 4);
        for c in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }
}
#[allow(unused_imports)]
pub use askel_blobs as crucible_blobs;
"#;
pub const GUEST_CRUCIBLE_BLOBS_SHIM: &str = GUEST_ASKEL_BLOBS_SHIM;

fn check_rustc_has_wasip2(rustc: &Path) -> Option<WasmToolchain> {
    if !rustc.is_file() {
        return None;
    }
    let out = Command::new(rustc).args(["--print", "sysroot"]).output().ok()?;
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
/// Checks `ASKEL_WASM_RUSTC` (`CRUCIBLE_WASM_RUSTC`), active `rustc`, `$RUSTUP_HOME/toolchains/*`, and `/usr`.
pub fn discover_wasm_rustc() -> Result<WasmToolchain, String> {
    if let Ok(explicit) = crate::askel_env("WASM_RUSTC") {
        let p = PathBuf::from(explicit.trim());
        if let Some(tc) = check_rustc_has_wasip2(&p) {
            return Ok(tc);
        }
        return Err(format!(
            "ASKEL_WASM_RUSTC='{}' does not have lib/rustlib/wasm32-wasip2",
            p.display()
        ));
    }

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

    if let Some(tc) = check_rustc_has_wasip2(Path::new("/usr/bin/rustc")) {
        return Ok(tc);
    }

    Err("no rustc toolchain with lib/rustlib/wasm32-wasip2 found (install via `rustup target add wasm32-wasip2` or set ASKEL_WASM_RUSTC)".into())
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

fn run_with_timeout(
    mut child: std::process::Child,
    timeout: Duration,
) -> Result<(i32, String, String), String> {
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

/// Compile pure-Rust `rust_source` (`fn main()`) to a `wasm32-wasip2` component (`+simd128`,
/// `opt-level=3`) inside an unprivileged offline `bwrap` namespace (`--unshare-all`, `0` network).
pub fn compile_rust_to_wasip2_contained(
    rust_source: &str,
) -> Result<(Vec<u8>, f64, String), String> {
    if rust_source.trim().is_empty() {
        return Err("forge_wasm_tool requires non-empty rust_source".into());
    }
    if rust_source.len() > MAX_FORGE_SOURCE_BYTES {
        return Err(format!(
            "rust_source too large ({} bytes > {MAX_FORGE_SOURCE_BYTES} byte limit)",
            rust_source.len()
        ));
    }
    if crate::wasm_prelude_forge::is_zero_rustc_kernel_source(rust_source) {
        let (wasm_bytes, compile_ms) =
            crate::wasm_prelude_forge::compile_zero_rustc_wasip2(rust_source)?;
        return Ok((
            wasm_bytes,
            compile_ms,
            "in-process-wasip2-encoder (0 rustc)".to_string(),
        ));
    }
    let tc = discover_wasm_rustc().map_err(|e| {
        format!(
            "{e}; or forge immediately with 0 rustc using `pipe: t1 |> t2`, `stream: [in=csv|pcm|tone] [out=csv|json|svg|pcm] => <expr>`, or `shader: <W>x<H> r=<expr>; g=<expr>; b=<expr>`"
        )
    })?;
    let tmp_id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let work_dir = env::temp_dir().join(format!(
        "crucible-wasm-forge-{}-{tmp_id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir).map_err(|e| format!("mkdir {}: {e}", work_dir.display()))?;
    let src_path = work_dir.join("tool.rs");
    let out_path = work_dir.join("tool.wasm");
    let mut effective_source = rust_source.to_string();
    if (rust_source.contains("askel_hw") || rust_source.contains("crucible_hw"))
        && !rust_source.contains("mod askel_hw")
        && !rust_source.contains("mod crucible_hw")
    {
        effective_source.push('\n');
        effective_source.push_str(GUEST_ASKEL_HW_SHIM);
    }
    if (rust_source.contains("askel_tools") || rust_source.contains("crucible_tools"))
        && !rust_source.contains("mod askel_tools")
        && !rust_source.contains("mod crucible_tools")
    {
        effective_source.push('\n');
        effective_source.push_str(GUEST_ASKEL_TOOLS_SHIM);
    }
    if (rust_source.contains("askel_blobs") || rust_source.contains("crucible_blobs"))
        && !rust_source.contains("mod askel_blobs")
        && !rust_source.contains("mod crucible_blobs")
    {
        effective_source.push('\n');
        effective_source.push_str(GUEST_ASKEL_BLOBS_SHIM);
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
    bwrap_args.push("opt-level=3".into());
    bwrap_args.push("-C".into());
    bwrap_args.push("target-feature=+simd128".into());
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
