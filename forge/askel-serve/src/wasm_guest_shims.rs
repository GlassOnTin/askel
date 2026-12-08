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

    pub fn i2c_write_read(tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        xfer(tx, rx_len)
    }

    pub fn i2c_write_read_addr(addr: u8, tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        let mut pkt = Vec::with_capacity(1 + tx.len());
        pkt.push(addr);
        pkt.extend_from_slice(tx);
        xfer(&pkt, rx_len)
    }

    pub fn spi_transfer(tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        xfer(tx, rx_len)
    }

    pub fn usb_set_interface(interface: u8, alt_setting: u8) -> Result<(), String> {
        let _ = xfer(&[0x03, interface, alt_setting], 4)?;
        Ok(())
    }

    pub fn usb_iso_in(ep: u8, pkt_size: u16, num_pkts: u16) -> Result<Vec<u8>, String> {
        let [pl, ph] = pkt_size.to_le_bytes();
        let [nl, nh] = num_pkts.to_le_bytes();
        let cap = (pkt_size as u32).saturating_mul(num_pkts as u32);
        xfer(&[0x04, ep | 0x80, pl, ph, nl, nh], cap)
    }

    pub fn usb_iso_out(ep: u8, pkt_size: u16, num_pkts: u16, data: &[u8]) -> Result<u32, String> {
        let [pl, ph] = pkt_size.to_le_bytes();
        let [nl, nh] = num_pkts.to_le_bytes();
        let mut pkt = Vec::with_capacity(6 + data.len());
        pkt.extend_from_slice(&[0x04, ep & !0x80, pl, ph, nl, nh]);
        pkt.extend_from_slice(data);
        let b = xfer(&pkt, 4)?;
        Ok(if b.len() >= 4 {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            0
        })
    }
}
"#;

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
"#;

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
"#;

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
                .or_else(|_| env::var("USERPROFILE"))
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
                    let rustc = if d.join("bin/rustc.exe").is_file() {
                        d.join("bin/rustc.exe")
                    } else {
                        d.join("bin/rustc")
                    };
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
        "askel-wasm-forge-{}-{tmp_id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir).map_err(|e| format!("mkdir {}: {e}", work_dir.display()))?;
    let src_path = work_dir.join("tool.rs");
    let out_path = work_dir.join("tool.wasm");
    let mut effective_source = rust_source.to_string();
    if rust_source.contains("askel_hw") && !rust_source.contains("mod askel_hw") {
        effective_source.push('\n');
        effective_source.push_str(GUEST_ASKEL_HW_SHIM);
    }
    if rust_source.contains("askel_tools") && !rust_source.contains("mod askel_tools") {
        effective_source.push('\n');
        effective_source.push_str(GUEST_ASKEL_TOOLS_SHIM);
    }
    if rust_source.contains("askel_blobs") && !rust_source.contains("mod askel_blobs") {
        effective_source.push('\n');
        effective_source.push_str(GUEST_ASKEL_BLOBS_SHIM);
    }
    fs::write(&src_path, effective_source)
        .map_err(|e| format!("write {}: {e}", src_path.display()))?;

    let has_linux_bwrap = cfg!(target_os = "linux") && Path::new("/usr/bin/bwrap").is_file();
    let (containment, mut cmd) = if has_linux_bwrap {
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
        let label = if use_systemd {
            "systemd-run(MemoryMax=4G)+bwrap(unshare-all)".to_string()
        } else {
            "bwrap(unshare-all)".to_string()
        };
        let c = if use_systemd {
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
        (label, c)
    } else {
        // Cross-platform (macOS, Windows, or bwrap-less Linux container) fallback:
        // Reject compile-time host file/env macros (`0` proc-macro crates are ever linked).
        for forbidden in [
            "include!",
            "include_bytes!",
            "include_str!",
            "env!",
            "option_env!",
            "#[path",
        ] {
            if rust_source.contains(forbidden) {
                let _ = fs::remove_dir_all(&work_dir);
                return Err(format!(
                    "CompileMacroRejected: '{forbidden}' is forbidden without Linux bwrap namespace isolation"
                ));
            }
        }
        let mut c = Command::new(&tc.rustc);
        c.env_clear();
        if let Some(p) = env::var_os("PATH") {
            c.env("PATH", p);
        }
        if let Some(sr) = env::var_os("SystemRoot") {
            c.env("SystemRoot", sr);
        }
        c.env("HOME", &work_dir);
        c.env("TMPDIR", &work_dir);
        c.env("TEMP", &work_dir);
        c.env("TMP", &work_dir);
        c.current_dir(&work_dir);
        c.args([
            "--edition=2024",
            "--target=wasm32-wasip2",
            "--sysroot",
        ]);
        c.arg(&tc.sysroot);
        c.args([
            "-C",
            "opt-level=3",
            "-C",
            "target-feature=+simd128",
            "-C",
            "strip=symbols",
        ]);
        c.arg(&src_path);
        c.arg("-o");
        c.arg(&out_path);
        ("env-cleared-rustc(0-proc-macro,0-include)".to_string(), c)
    };

    let t0 = Instant::now();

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

// ---------------------------------------------------------------------------
// CLI Help, Guest SDK Reference, Smart Stdin & JSON-Subset Ratchet Helpers
// ---------------------------------------------------------------------------

/// Concise reference for the auto-injected Rust `wasm32-wasip2` guest modules (`askel tool sdk`).
pub fn format_guest_sdk_reference() -> &'static str {
    "\
=== Askel Rust WASIp2 Guest SDK (zero external crates, auto-injected on reference) ===

Compile any single-file Rust program (`fn main()`) reading `std::io::stdin()` and writing
`std::io::stdout()` via:
  askel tool forge <name> @tool.rs --desc \"...\" --sig \"csv -> json\" [--test-in ... --test-expect ...] [--quickcheck json]

When your `.rs` source mentions `askel_blobs`, `askel_tools`, or `askel_hw`, Askel automatically
links the corresponding zero-dependency Canonical ABI guest module (`0` network / `0` filesystem):

1. `askel_blobs` (`askel:blobs/cas@0.1.0`: content-addressed read-only blob store):
   - `askel_blobs::len(sha256_hex: &str) -> Result<u64, String>`
   - `askel_blobs::read(sha256_hex: &str, offset: u64, max_len: u32) -> Result<Vec<u8>, String>`
     (returns up to `max_len` bytes starting at `offset`, clamped to EOF; cap `4 MiB` per call)
   - `askel_blobs::read_f32_le(sha256_hex: &str, float_offset: u64, count: u32) -> Result<Vec<f32>, String>`
   Note: `askel pack` automatically bundles any 64-hex CAS digest literal referenced in your source!

2. `askel_tools` (`askel:tools/compose@0.1.0`: direct verified WASIp2-to-WASIp2 composition):
   - `askel_tools::call(target: &str, input: &[u8]) -> Result<Vec<u8>, String>`
     (`target` can be `\"tool_name\"`, `\"tool_name@<64hex_sha256>\"`, or `\"@<64hex_sha256>\"`; literal names must exist in store)
   - `askel_tools::call_str(target: &str, input: &str) -> Result<String, String>`
   Note: Built-in `svg_render` (`svg -> p6`) renders inline presentation attributes (`fill`, `stroke`, `font-size`,
   `<defs>/<linearGradient>/<use href>`); it does not parse `<style>` CSS class selectors.

3. `askel_hw` (`askel:hw/bus@0.1.0`: capability-gated hardware packet/PCM bus; requires `--hw <spec>`):
   - `askel_hw::info() -> Result<String, String>` (returns JSON bus descriptor string, or `Err(\"CapabilityDenied: ...\")` when `--hw` is omitted)
   - `askel_hw::xfer(tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String>` (sends raw `tx` bytes, returns up to `rx_len` raw response bytes unpadded)
   - `askel_hw::pcm_write(samples_s16le: &[u8]) -> Result<u32, String>` / `pcm_read(bytes, timeout_ms)`
   - Offline & exit contract: tests and `askel unpack` run with `hw_bus = None` (`0` ambient grants), where `askel_hw::*`
     returns `Err(\"CapabilityDenied: ...\")`; handle `Err` gracefully. Both returning from `main()` and `std::process::exit(0)` succeed cleanly.
   - Deterministic `.hwjsonl` trace format (`--hw hw:replay:<trace.hwjsonl>` / `--record <out.hwjsonl>`):
     `{\"op\":\"info\",\"ok\":\"{\\\"bus\\\":\\\"serial\\\",...}\"}` (idempotent metadata) and sequential byte-exact
     `{\"op\":\"xfer\",\"tx_hex\":\"a55a...\",\"rx_len\":64,\"ok_hex\":\"a55a...\"}` (`ReplayTxMismatch` on `tx` diff, `ReplayExhausted` at EOF).

Minimal CAS text/CSV reader example (`@calib_reader.rs`):
```rust
use std::io::{self, Read};

const CALIB_SHA: &str = \"<64-hex-sha256-from-askel-tool-blob-put>\";

fn main() {
    let raw_cal = askel_blobs::read(CALIB_SHA, 0, 65536).expect(\"read CAS blob\");
    let cal_txt = String::from_utf8_lossy(&raw_cal);
    let mut stdin_bytes = Vec::new();
    io::stdin().read_to_end(&mut stdin_bytes).unwrap();
    let input = String::from_utf8_lossy(&stdin_bytes);
    println!(\"{{\\\"cal_bytes\\\":{},\\\"input_len\\\":{}}}\", cal_txt.len(), input.trim().len());
}
```
Note on `--quickcheck json`: QuickCheck feeds arbitrary strings (including `\"NaN\"`, `\"inf\"`, and non-numeric text);
Rust `f64::parse(\"NaN\")` succeeds, so guard parsed numbers with `.is_finite()` before emitting JSON!

4. Self-Hosted `WASIp2` Web Front-Ends (`askel ui --root <tool>` · `0` host Rust HTML chrome):
   - Any pure `0`-net/`0`-FS `WASIp2` tool (`--sig \"json -> html\"`) writing `<!doctype html>...` to `stdout`
     can mount directly at `GET /` on `127.0.0.1` (`askel ui --root <tool> [--bind 127.0.0.1:PORT] [--check]`).
   - On `GET /`, your root `.wasm` receives `{\"request\":{...},\"topology\":{...}}` on `stdin` and its `stdout`
     is served raw with strict loopback CSP (`default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'` — use inline CSS/JS/SVG only, `0` external CDNs/fonts).
   - Same-origin loopback machine endpoints callable from your `.wasm`-emitted HTML/JS (`fetch` or `<img src>`):
     * `GET /api/tools` (or `/api/topology`): JSON `{ root_tool, tool_count, starter_count, custom_count, edge_count, tools: [{ name, version, sha256, byte_len, max_fuel, tests, quickcheck_laws, in_type, out_type, sig, starter, is_root_ui, capabilities, callees, pipeline_stages, description }], edges: [{ from, to, callee, caller, kind, port }] }`
     * `GET /api/session`: JSON `{ version, root_tool, zero_host_html_chrome, workspace, tool_count, custom_count, edge_count }`
     * `POST /api/run/<tool>` (raw body -> `stdin`) or `GET /api/run/<tool>?input=<str>`: runs `<tool>.wasm` and auto-serves Netpbm `P6` as `image/png` (usable directly in `<img src=\"/api/run/<p6_tool>?input=...\">`), `<svg` as `image/svg+xml`, JSON as `application/json`, or text as `text/plain` (with `X-Wasm-Sha256`, `X-Wasm-Fuel`, `X-Wasm-Exec-Us` headers).
     * `POST /api/step/<tool>` (`{state, event}` JSON protocol) and `GET /stream/<tool>?fps=20` (live `multipart/x-mixed-replace` PNG video).
"
}

/// Detailed per-subcommand `--help` text for `askel tool [subcmd] --help` and top-level aliases.
pub fn format_tool_cli_help(subcmd: Option<&str>) -> Option<&'static str> {
    match subcmd.unwrap_or("") {
        "" | "help" => Some(
            "\
askel tool - manage, forge, compose, verify, and package W^X WASIp2 functional blocks

Usage:
  askel tool list                           list registered WASIp2 tools, versions, signatures, hashes, and test counts
  askel tool find <query>                   search tools by arrow type (e.g. \"pcm -> csv\", \"-> p6\") or keyword
  askel tool forge <name> <src|@file>       forge a zero-rustc kernel (fn:/stream:/pipe:/shader:/html:/svg:) or Rust WASIp2 block
  askel tool sdk                            print Rust WASIp2 guest SDK (askel_blobs, askel_tools, askel_hw) & examples
  askel tool run <name> [flags]             execute a tool standalone at 0 MiB VRAM (--input, --input-file, -o, --hw)
  askel tool pipe <t1> <t2> [t3...] [flags] statically type-check and run a multi-stage WASIp2 pipeline
  askel tool inspect <name|file.ask>        inspect ML-DSA-65 signature, WASI audit, tests, laws, and source
  askel tool history <name>                 display content-addressed version lineage (vN -> ... -> v1)
  askel tool verify [name|--all|file.ask]   re-verify ML-DSA-65 + SHA-256 + 0-net/0-FS + sandbox test/law replay
  askel tool rollback <name> [--to <sha>]   atomically revert a tool by 1 step or to a specific historical hash
  askel tool rm <name> [--force]            remove a user-forged tool from the active store index
  askel tool import <name> <file.wasm>      audit, test, sign, and register a precompiled wasm32-wasip2 component
  askel tool blob-put [-q] <path>           store a file in the Content-Addressed Store (CAS) and print its SHA-256
  askel tool blobs                          list all CAS blobs and byte sizes in the active store
  askel tool pack <tool...> [-o out.ask]    export a signed single-file .ask stack cartridge (transitive tools + CAS)
  askel tool unpack <file.ask> [trust]      verify and import a signed .ask cartridge (0 rustc, 0 MiB VRAM)

Run `askel tool <subcmd> --help` (for example `askel tool forge --help`) for detailed flags and DSL syntax.
",
        ),
        "forge" => Some(
            "\
usage: askel tool forge <name> <source_or_@file.rs> [options]
  Tool names: 1..=48 chars matching `[a-z0-9][a-z0-9_-]*` (leading lowercase letter or digit).

Options:
  --desc, -d <text>             human description (required on v1 Rust forge unless `--sig` is set; inherited on v2+ upgrades)
  --sig <in -> out>             explicit port signature (e.g. --sig \"csv -> json\"; overrides heuristic inference)
  --test-in <text|@path>        deterministic regression stdin (repeatable; `@file` reads raw text or binary bytes)
  --test-in-hex <hex>           deterministic raw binary stdin given as even-length hex (e.g. `00ff80fe`)
  --test-expect <substr|json>   expected stdout substring (or JSON object key-subset when stdout & expect parse as `{...}`)
  --test-expect-exact <s|@path> expected exact byte-for-byte stdout (`@file` reads raw expected bytes)
  --test-expect-hex <hex>       expected exact byte-for-byte stdout given as hex
  --test-expect-empty           expected exact 0-byte stdout (locks clean rejection without matching non-empty output)
  --test-expect-stderr <substr> expected diagnostic substring on guest stderr (combinable with any stdout expectation)
  --quickcheck, --law <law>     property check (64 generated inputs in 0..=64 B + binary-chop shrinking):
                                  no_trap | utf8 | json | p6 | idempotent | roundtrip:<inv> | bytes_roundtrip:<inv>
                                (`roundtrip:<inv>` checks UTF-8 strings; `bytes_roundtrip:<inv>` checks arbitrary raw bytes;
                                 forge `<inv>` first so `<inv>(tool(x)) == x` can be checked and bundled by `askel pack`)

Tier A - Zero-rustc in-process WASIp2 kernels (~1 ms compile, ~5-8 KiB .wasm, 0 host compiler):
  1. `stream: in=<csv|pcm|tone> out=<csv|json|svg|pcm> [cas=<64hex>:<f32_count>] => <expr>`
     - Variables: `x` (current input), `i` (0-based index), `n` (sample count),
                  `prev`, `prev2` (input `x[i-1]`, `x[i-2]`, init `0.0`),
                  `y_prev`, `y_prev2` (output `y[i-1]`, `y[i-2]`, init `0.0`), `freq`, `amp` (constants: `pi`, `tau`, `e`)
     - Functions: `sin(x)`, `cos(x)`, `sqrt(x)`, `abs(x)`, `floor(x)`, `ceil(x)`, `round(x)`,
                  `min(a,b)`, `max(a,b)`, `clamp(x,lo,hi)`, `if(cond,t,f)`, `cas(idx)`, `fir()`
     - Numeric/framing notes: stream arithmetic evaluates in `f32`; `out=csv` emits comma-separated `0.0000`
       (4 decimals, no trailing newline, so `csv -> csv` pipes quantize intermediate values to 4 decimals);
       `out=json` emits fixed summary stats `{count,min,max,mean,rms,peak}`; `cas=` reads raw 4-byte little-endian
       `f32` binary arrays (for UTF-8/CSV text blobs or custom JSON schemas, use Tier B Rust `@file.rs` + `askel tool sdk`).
  2. `pipe: stage1 |> stage2 [|> stage3...]`
     - Statically type-checks adjacent `in -> out` ports and fuses calls via `askel:tools/compose@0.1.0`.
  3. `shader: <W>x<H> r=<expr>; g=<expr>; b=<expr>`  (infers signature `unit -> p6`)
     - Variables: `x`, `y`, `w`, `h` (pixels), `u`, `v` (normalized `0.0..1.0`), `t` (seconds from optional JSON stdin `{\"state\":{\"t\":...}}`).
     - Output: Netpbm `P6\\n# state: {\"t\":0.0000}\\n<W> <H>\\n255\\n<RGB bytes>` (use a comment-aware P6 parser).
     - IMPORTANT: `r`, `g`, `b` evaluate directly to `0..255` byte channels (use `r=255.0*u`, NOT `r=u`).
  4. `html: <!doctype html>...` or `@page.html` / `svg: <svg...>` or `@icon.svg`
     - Compiles raw HTML/SVG templates (`{{stdin}}`, `{{stdin_html}}`, `{{stdin_len}}`) directly to pure WASIp2 (`0` rustc).
  5. `fn: [in=<port>] [out=<port>] <imperative body>`  (Turing-complete zero-`rustc` WASIp2 compiler)
     - Statements: `let x = <expr>;`, `x = <expr>;` (`+=`, `-=`, `*=`, `&=`, `|=`, `^=`), `if`/`else`, `while`, `break;`, `continue;`, `return <expr>;`, `fn f(a, b) { ... }` (supports recursion).
     - Built-ins: `in_len()`, `in_u8(i)`, `in_u16le(i)`, `in_i16le(i)`, `in_u16be(i)`, `in_u32le(i)`, `in_u32be(i)`, `in_int(k)`; `mem_u8(i)`/`set_u8(i,v)`, `mem_i64(i)`/`set_i64(i,v)` (`256 KiB` scratch); `out_u8(v)`, `out_u16le(v)`, `out_u32le(v)`, `out_int(v)`, `out_hex(v,digits)`, `out_str(\"...\")`, `out_in(off,len)`, `out_mem(off,len)`, `out_rx(off,len)`.
     - Capabilities (imported only when called): `hw_info()`, `hw_xfer(tx_off, tx_len, rx_len)`, `tool_call_in(\"tool\", off, len)`, `tool_call_mem(\"tool\", off, len)`, `blob_len(\"64hex\")`, `blob_read(\"64hex\", off, max_len)` + `rx_len()`/`rx_u8(i)`.

Tier B - Custom Rust WASIp2 (`@path/to/tool.rs`, ~50-150 KiB .wasm compiled offline in `bwrap` via `rustc --target=wasm32-wasip2`):
  - Run `askel tool sdk` to see auto-injected `askel_blobs`, `askel_tools`, and `askel_hw` guest APIs.
  - Note: `--quickcheck json` feeds arbitrary strings including `\"NaN\"`; check `.is_finite()` on parsed floats.
  - Regression ratchet: prior test cases replay cumulatively on upgrades. Substring expectations match via
    `contains`; when both tool stdout and `--test-expect` parse as JSON `{...}` objects, key-subset matching allows additive v2+ fields.
",
        ),
        "sdk" | "wit" => Some(
            "\
usage: askel tool sdk
  Prints the auto-injected Rust `wasm32-wasip2` guest API (`askel_blobs`, `askel_tools`, `askel_hw`)
  and a minimal working example for reading CAS blobs and composing WASIp2 tools.
",
        ),
        "run" => Some(
            "\
usage: askel tool run <name> [options] [-- <args...>]

Options:
  --input <text|@path>       provide explicit stdin text (or `@file` to read bytes from disk)
  --input-file, -i <path>    read tool stdin directly from `<path>` (avoids blocking on open pipes)
  --output, -o <path>        write raw tool stdout bytes (e.g. binary Netpbm P6 or JSON) to `<path>`
  --compute                  raise sandbox budget to compute tier (500M fuel, 128 MiB RAM)
  --hw <spec>                grant explicit hardware bus capability:
                               hw:replay:<trace.hwjsonl> | hw:serial[:/dev/ttyUSB0@115200] | hw:usb[:vid:pid]
                               hw:i2c[:bus[:0xADDR]] | hw:spi[:bus.cs[@hz[:modeN]]] | hw:usb-iso[:vid:pid]
                               hw:pcm[:rate[:ch]] | hw:mic | hw:gpio[:N] | hw:hidraw[:N] | hw:cdrom
  --record <trace.hwjsonl>   record canonical `.hwjsonl` (`info`/`xfer`/`pcm_write`) traffic alongside `--hw <spec>`

Note: If no `--input`/`--input-file` is passed and stdin is redirected/piped, `run` reads stdin to EOF
(procedural `shader:` tools auto-continue with empty input if an unclosed pipe sends 0 bytes within 50 ms).
",
        ),
        "pipe" => Some(
            "\
usage: askel tool pipe <tool1> <tool2> [tool3...] [--input <text|@path>] [--input-file <path>] [-o <path>]

Statically verifies every adjacent `in -> out` ArrowSig before executing the pipeline in memory at 0 MiB VRAM.
Note: `csv -> csv` stream stages serialize intermediate values as 4-decimal ASCII numbers (`0.0000`).
",
        ),
        "find" | "hoogle" => Some(
            "\
usage: askel tool find <query>
  Search registered WASIp2 tools by arrow signature (`\"pcm -> csv\"`, `\"-> p6\"`, `\"csv ->\"`) or keyword.
",
        ),
        "list" | "ls" => Some(
            "\
usage: askel tool list
  List all registered WASIp2 tools in ASKEL_TOOLS_DIR (default ~/.local/share/askel/tools).
",
        ),
        "inspect" => Some(
            "\
usage: askel tool inspect <tool_name | file.ask> [--lines <start..end>]
  Verify ML-DSA-65 signature and display arrow signature, WASI capability audit, pinned regression
  tests, attached QuickCheck laws, fuel usage, and full line-numbered source (or `--lines S..E` slice).
",
        ),
        "verify" => Some(
            "\
usage: askel verify [tool_name | --all | file.ask] [--quickcheck <law>] [--cases <N>]
  Re-verify ML-DSA-65 signatures, on-disk `.wasm`/`.rs` SHA-256 digests, `0`-net/`0`-FS WASI purity,
  pinned regression test replay, and any persisted QuickCheck property laws (or verify a `.ask` cartridge).
",
        ),
        "pack" | "export" => Some(
            "\
usage: askel pack <entry_tool> [extra_tool...] [-o <out.ask>] [--blob <64hex_sha256>]
  Export an ML-DSA-65-signed single-file `.ask` (`ASKELCB1`) stack cartridge bundling the named tool(s),
  all transitive `askel:tools/compose` callees, any 64-hex CAS blob digests referenced in tool source/wasm
  (plus any explicit `--blob <sha256>`), regression tests, and QuickCheck laws.
",
        ),
        "unpack" | "import-cartridge" => Some(
            "\
usage: askel unpack <file.ask> [--trust-pubkey <64hex_or_full_pk> | --trust-author]
  Verify ML-DSA-65 signature and SHA-256 digests, enforce author trust (rejecting unknown keys by default
  with zero disk side effects), replay all bundled tests with `hw_bus = None` and `0` `rustc`, and import
  into `ASKEL_TOOLS_DIR` while preserving tool version numbers.
",
        ),
        "cartridge" | "inspect-cartridge" | "crb" => Some(
            "\
usage: askel cartridge <inspect <file.ask> | pack <tool...> [-o out.ask] [--blob <sha256>] | unpack <file.ask> [--trust-pubkey <64hex> | --trust-author]>
  Inspect, export, or import ML-DSA-65-signed `.ask` (`ASKELCB1`) stack cartridges.
  Trust flags on unpack:
    (default)                 reject external author keys (`UntrustedAuthor`) with zero disk side effects
    --trust-pubkey <64hex>    trust a specific author SHA-256 fingerprint (shown by `askel cartridge inspect`)
    --trust-author            trust any valid ML-DSA-65-signed cartridge after WASI purity + test replay
",
        ),
        "import" => Some(
            "\
usage: askel tool import <name> <file.wasm> [--desc <text>] [--sig <in->out>] [--test-in <s|@path>|--test-in-hex <hex>] [--test-expect <s|json>|--test-expect-exact <s|@path>|--test-expect-hex <hex>|--test-expect-empty] [--test-expect-stderr <s>]
  Audit (`0` net / `0` FS imports), self-test, ML-DSA-65-sign, and register a precompiled `wasm32-wasip2` component.
",
        ),
        "history" | "versions" => Some(
            "\
usage: askel tool history <name>
  Walk `<name>`'s content-addressed `prev_sha256` lineage and list reachable versions, hashes, test counts, and laws.
",
        ),
        "rollback" => Some(
            "\
usage: askel tool rollback <name> [--to <sha256_prefix>]
  Atomically revert `<name>` by one step (`prev_sha256`), or jump back to a specific historical hash prefix
  listed by `askel tool history <name>`.
",
        ),
        "rm" | "delete" | "remove" => Some(
            "\
usage: askel tool rm <name> [--force]
  Remove `<name>` from the active tool store index (pass `--force` to remove a built-in Starter Orchestra tool).
",
        ),
        "blob-put" => Some(
            "\
usage: askel tool blob-put [-q | --quiet] <path>
  Store `<path>` in the Content-Addressed Store (`cas/<sha256>.blob`) and print `<sha256>  <bytes> B`
  (or bare `<sha256>` with `-q` / `--quiet` for shell `SHA=$(askel tool blob-put -q file)` capture).
",
        ),
        "blobs" => Some(
            "\
usage: askel tool blobs
  List all content-addressed blobs (`sha256` and byte length) in `<ASKEL_TOOLS_DIR>/cas`.
",
        ),
        _ => None,
    }
}

fn json_is_subset(expected: &serde_json::Value, actual: &serde_json::Value) -> bool {
    use serde_json::Value;
    match (expected, actual) {
        (Value::Object(exp_map), Value::Object(act_map)) => exp_map
            .iter()
            .all(|(k, ev)| act_map.get(k).is_some_and(|av| json_is_subset(ev, av))),
        (Value::Number(en), Value::Number(an)) => {
            en == an
                || match (en.as_f64(), an.as_f64()) {
                    (Some(a), Some(b)) => (a - b).abs() <= 1e-9,
                    _ => false,
                }
        }
        _ => expected == actual,
    }
}

/// Check whether `actual_stdout` satisfies `expected`:
/// 1. Exact substring containment (`actual_stdout.contains(expected)`), OR
/// 2. Structural JSON object key-subset match when both `expected` and `actual_stdout` parse as
///    JSON objects (`{...}`), permitting additive schema evolution (`v1 -> v2` adding new fields)
///    while still rejecting any mutated or deleted `v1` field.
pub fn output_satisfies_expectation(actual_stdout: &str, expected: &str) -> bool {
    if expected.is_empty() || actual_stdout.contains(expected) {
        return true;
    }
    let exp_t = expected.trim();
    let act_t = actual_stdout.trim();
    if exp_t.starts_with('{') && exp_t.ends_with('}') && act_t.starts_with('{') && act_t.ends_with('}') {
        if let (Ok(ev), Ok(av)) = (
            serde_json::from_str::<serde_json::Value>(exp_t),
            serde_json::from_str::<serde_json::Value>(act_t),
        ) {
            if ev.is_object() && av.is_object() {
                return json_is_subset(&ev, &av);
            }
        }
    }
    false
}

/// Warn when a `shader:` kernel renders an all-near-zero frame (`max RGB <= 2`), typically caused
/// by writing normalized `0.0..1.0` expressions instead of `0..255` byte values.
pub fn detect_near_black_shader_warning(source: &str, ppm_rgb: &[u8]) -> Option<String> {
    let trimmed = source.trim_start();
    if !trimmed.starts_with("shader:") && !source.lines().any(|l| l.trim_start().starts_with("shader:")) {
        return None;
    }
    if ppm_rgb.is_empty() {
        return None;
    }
    let max_b = ppm_rgb.iter().copied().max().unwrap_or(0);
    if max_b <= 2 {
        Some(format!(
            "warning: shader rendered near-black pixels (max RGB byte = {max_b} / 255); shader `r`, `g`, `b` expressions use 0..255 byte scale while `u`, `v` are 0.0..1.0 (e.g. `r=255.0*u`)"
        ))
    } else {
        None
    }
}

/// Read stdin bytes for `askel tool run`: when `no_input_procedural` is true (e.g. a `shader:`
/// block) and stdin is an open non-TTY pipe with 0 bytes ready within 50 ms, return empty `Vec`
/// instead of blocking indefinitely on an unclosed parent pipe.
pub fn read_cli_stdin_smart(no_input_procedural: bool) -> Result<Vec<u8>, String> {
    use std::io::IsTerminal;
    if std::io::stdin().is_terminal() {
        return Ok(Vec::new());
    }
    if no_input_procedural {
        #[cfg(target_os = "linux")]
        {
            use crate::term_gfx::LinuxPollFd;
            unsafe extern "C" {
                fn poll(fds: *mut LinuxPollFd, nfds: u64, timeout: i32) -> i32;
            }
            let mut pfd = LinuxPollFd {
                fd: 0,
                events: 0x0001, // POLLIN
                revents: 0,
            };
            let rc = unsafe { poll(&mut pfd, 1, 50) };
            if rc <= 0 {
                return Ok(Vec::new());
            }
        }
    }
    let mut buf = Vec::new();
    std::io::stdin()
        .read_to_end(&mut buf)
        .map_err(|e| format!("read stdin: {e}"))?;
    Ok(buf)
}

/// Resolve `--input <text|@path>` into raw bytes.
pub fn resolve_cli_input_arg(raw: &str) -> Result<Vec<u8>, String> {
    if let Some(p) = raw.strip_prefix('@') {
        fs::read(p).map_err(|e| format!("read input file '{p}': {e}"))
    } else {
        Ok(raw.as_bytes().to_vec())
    }
}

/// Prefix an explicit `[in -> out]` arrow signature onto `desc` after validating `in -> out` syntax.
pub fn apply_explicit_sig_prefix(sig_opt: Option<&str>, desc: &str) -> Result<String, String> {
    let Some(raw_sig) = sig_opt.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(desc.to_string());
    };
    let parsed = crate::wasm_laws::ArrowSig::parse(raw_sig).ok_or_else(|| {
        format!("InvalidArrowSig: expected `<in> -> <out>` (e.g. `csv -> json`), got '{raw_sig}'")
    })?;
    let clean_desc = desc.trim();
    if clean_desc.is_empty() {
        Ok(format!("[{parsed}]"))
    } else {
        Ok(format!("[{parsed}] {clean_desc}"))
    }
}

/// Parse `askel unpack` CLI arguments into `(cartridge_path, CartridgeTrustPolicy)`.
pub fn parse_unpack_cli_args(
    args: &[String],
) -> Result<(PathBuf, crate::wasm_cartridge::CartridgeTrustPolicy), String> {
    use crate::wasm_cartridge::CartridgeTrustPolicy;
    let usage = "usage: askel unpack <file.ask> [--trust-pubkey <64hex> | --trust-author]";
    let mut crb_path: Option<PathBuf> = None;
    let mut trust_author = false;
    let mut trust_pubkey: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--trust-author" => {
                trust_author = true;
                i += 1;
            }
            "--trust-pubkey" if i + 1 < args.len() => {
                trust_pubkey = Some(args[i + 1].clone());
                i += 2;
            }
            tok if tok.starts_with('-') => return Err(format!("unknown flag '{tok}'; {usage}")),
            tok if crb_path.is_none() => {
                crb_path = Some(PathBuf::from(tok));
                i += 1;
            }
            _ => return Err(usage.into()),
        }
    }
    let path = crb_path.ok_or_else(|| usage.to_string())?;
    let policy = if trust_author {
        CartridgeTrustPolicy::TrustAnyValidAuthor
    } else if let Some(pk) = trust_pubkey {
        CartridgeTrustPolicy::TrustExpectedPubkey(pk)
    } else {
        CartridgeTrustPolicy::LocalOrTrustedOnly
    };
    Ok((path, policy))
}

/// Format the content-addressed version lineage (`vN (active) -> ... -> v1`) of `name` (`askel tool history <name>`).
pub fn format_tool_history(
    store: &crate::wasm_tool_store::WasmToolStore,
    name: &str,
) -> Result<String, String> {
    let cur = store.inspect_tool(name)?.entry;
    let mut out = format!("version history for '{}' (store {}):\n", cur.name, store.root_dir().display());
    out.push_str(&format!(
        "  * v{:<2} {}  {:>7} B  tests={:<2}  laws={:?}  (active)\n",
        cur.version,
        &cur.sha256[..12.min(cur.sha256.len())],
        cur.byte_len,
        cur.test_cases.len(),
        cur.quickcheck_laws,
    ));
    let mut cursor = cur.prev_sha256;
    let mut depth = 0usize;
    while let Some(sha) = cursor {
        if depth >= 32 {
            break;
        }
        depth += 1;
        let blob_p = store.root_dir().join("blobs").join(format!("{sha}.wasm"));
        let meta_p = store.root_dir().join("meta").join(format!("{sha}.json"));
        let blen = fs::metadata(&blob_p).map(|m| m.len()).unwrap_or(0);
        if let Ok(raw) = fs::read_to_string(&meta_p) {
            if let Ok(doc) = serde_json::from_str::<serde_json::Value>(&raw) {
                let ver = doc.get("version").and_then(serde_json::Value::as_u64).unwrap_or(1);
                let tcnt = doc.get("test_cases").and_then(serde_json::Value::as_array).map(Vec::len).unwrap_or(0);
                let laws: Vec<String> = doc
                    .get("quickcheck_laws")
                    .and_then(serde_json::Value::as_array)
                    .map(|a| a.iter().filter_map(serde_json::Value::as_str).map(str::to_string).collect())
                    .unwrap_or_default();
                out.push_str(&format!(
                    "    v{:<2} {}  {:>7} B  tests={:<2}  laws={:?}  (rollback --to {})\n",
                    ver,
                    &sha[..12.min(sha.len())],
                    blen,
                    tcnt,
                    laws,
                    &sha[..12.min(sha.len())],
                ));
                cursor = doc
                    .get("prev_sha256")
                    .and_then(serde_json::Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                continue;
            }
        }
        out.push_str(&format!("    v?  {}  {:>7} B\n", &sha[..12.min(sha.len())], blen));
        break;
    }
    Ok(out)
}

/// Roll `<name>` back by 1 step (`target_prefix == None`) or atomically step back to a historical
/// `sha256` prefix (`--to <sha_prefix>`), restoring the original store pins on mismatch.
pub fn rollback_tool_to_prefix(
    store: &crate::wasm_tool_store::WasmToolStore,
    name: &str,
    target_prefix: Option<&str>,
) -> Result<crate::wasm_tool_store::WasmToolEntry, String> {
    let Some(raw_pfx) = target_prefix.map(str::trim).filter(|s| !s.is_empty()) else {
        return store.rollback_tool(name);
    };
    let pfx = raw_pfx.to_ascii_lowercase();
    if pfx.len() < 6 || !pfx.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("InvalidHashPrefix: expected >= 6 hex chars for `--to`, got '{raw_pfx}'"));
    }
    let cur = store.inspect_tool(name)?.entry;
    if cur.sha256.starts_with(&pfx) {
        return Ok(cur);
    }
    let snap = store.snapshot_tool_pins()?;
    for _ in 0..32 {
        match store.rollback_tool(name) {
            Ok(entry) if entry.sha256.starts_with(&pfx) => return Ok(entry),
            Ok(_) => continue,
            Err(_) => {
                let _ = store.restore_tool_pins(&snap);
                return Err(format!(
                    "RollbackTargetNotFound: hash prefix '{pfx}' not found in '{name}' lineage (run `askel tool history {name}`)"
                ));
            }
        }
    }
    let _ = store.restore_tool_pins(&snap);
    Err(format!("RollbackTargetNotFound: hash prefix '{pfx}' exceeded 32-step lineage cap"))
}

/// Extract inverse tool names referenced by `roundtrip:<inv>` / `bytes_roundtrip:<inv>` QuickCheck laws.
pub fn extract_quickcheck_inverse_deps(laws: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for raw in laws {
        let s = raw.trim();
        if let Some(inv) = s
            .strip_prefix("roundtrip:")
            .or_else(|| s.strip_prefix("ascii_roundtrip:"))
            .or_else(|| s.strip_prefix("utf8_roundtrip:"))
            .or_else(|| s.strip_prefix("bytes_roundtrip:"))
        {
            let clean = inv.trim();
            if !clean.is_empty() && !out.iter().any(|x| x == clean) {
                out.push(clean.to_string());
            }
        }
    }
    out
}

/// Strip `// ...` line comments while preserving string literals so comment examples never trigger
/// false static dependency checks.
fn strip_rust_line_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut in_str = false;
    let mut esc = false;
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
        } else if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else {
            out.push(b as char);
            i += 1;
        }
    }
    out
}

/// Statically verify that any plain string literal `"target"` passed to `askel_tools::call` /
/// `askel_tools::call_str` names a tool currently registered in `known_tools` (ignoring `@<sha256>`
/// pure-hash pins and dynamic variable targets).
pub fn validate_static_compose_literals(
    self_name: &str,
    rust_source: Option<&str>,
    known_tools: &std::collections::BTreeSet<String>,
) -> Result<(), String> {
    let Some(raw_src) = rust_source else {
        return Ok(());
    };
    if crate::wasm_prelude_forge::is_zero_rustc_kernel_source(raw_src) {
        return Ok(());
    }
    let clean = strip_rust_line_comments(raw_src);
    for pat in [
        "askel_tools::call(",
        "askel_tools::call_str(",
        "crucible_tools::call(",
        "crucible_tools::call_str(",
    ] {
        let mut rest = clean.as_str();
        while let Some(pos) = rest.find(pat) {
            let after = rest[pos + pat.len()..].trim_start();
            if let Some(lit_rest) = after.strip_prefix('"') {
                let mut target = String::new();
                let mut esc = false;
                let mut closed = false;
                for ch in lit_rest.chars() {
                    if esc {
                        target.push(ch);
                        esc = false;
                    } else if ch == '\\' {
                        esc = true;
                    } else if ch == '"' {
                        closed = true;
                        break;
                    } else {
                        target.push(ch);
                    }
                }
                if closed {
                    let base_name = target.split('@').next().unwrap_or("").trim();
                    if !base_name.is_empty()
                        && base_name != self_name
                        && !known_tools.contains(base_name)
                    {
                        return Err(format!(
                            "ToolNotFound: composed target '{base_name}' referenced in `{pat}\"{target}\", ...)` is not registered in store"
                        ));
                    }
                }
            }
            rest = &rest[pos + pat.len()..];
        }
    }
    Ok(())
}

/// Compute transitive dependency edges for `.ask` cartridge packaging: merges `askel:tools/compose`
/// callees with QuickCheck `roundtrip:<inv>` / `bytes_roundtrip:<inv>` inverse tools and rejects
/// any missing static literal or law inverse with `ToolNotFound`.
pub fn collect_cartridge_node_deps(
    self_name: &str,
    has_compose: bool,
    wasm_bytes: &[u8],
    rust_source: Option<&str>,
    quickcheck_laws: &[String],
    known_tools: &std::collections::BTreeSet<String>,
) -> Result<Vec<String>, String> {
    validate_static_compose_literals(self_name, rust_source, known_tools)?;
    let mut deps = crate::wasm_cartridge::discover_composed_callees(
        self_name,
        has_compose,
        wasm_bytes,
        rust_source,
        known_tools,
    );
    for inv in extract_quickcheck_inverse_deps(quickcheck_laws) {
        if inv == self_name {
            continue;
        }
        if !known_tools.contains(&inv) {
            return Err(format!(
                "ToolNotFound: QuickCheck law on '{self_name}' requires inverse tool '{inv}', which is not registered"
            ));
        }
        if !deps.contains(&inv) {
            deps.push(inv);
        }
    }
    deps.sort();
    Ok(deps)
}

/// Replay persisted QuickCheck property laws across tools freshly imported from a `.ask` cartridge.
pub fn replay_imported_quickcheck_laws(
    store: &crate::wasm_tool_store::WasmToolStore,
    imported_tools: &[String],
) -> Result<(), String> {
    for tname in imported_tools {
        let info = store.inspect_tool(tname)?;
        for law_spec in &info.entry.quickcheck_laws {
            let law = crate::wasm_laws::QuickCheckLaw::parse(law_spec)?;
            let _ = crate::wasm_laws::run_quickcheck_registered(store, tname, &law, 64)?;
        }
    }
    Ok(())
}

/// Parse `askel tool inspect <name | file.ask> [--lines <start..end>]` CLI arguments.
/// Defaults to full source (`1..=usize::MAX`) on the CLI unless `--lines` is specified.
pub fn parse_inspect_cli_args(args: &[String]) -> Result<(String, Option<usize>, Option<usize>), String> {
    let usage = "usage: askel tool inspect <name | file.ask> [--lines <start..end>]";
    let mut target: Option<String> = None;
    let mut start_line: Option<usize> = Some(1);
    let mut end_line: Option<usize> = Some(usize::MAX);
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--lines" | "-l" if i + 1 < args.len() => {
                let spec = args[i + 1].trim();
                let (s_str, e_str) = spec
                    .split_once("..")
                    .or_else(|| spec.split_once('-'))
                    .ok_or_else(|| format!("invalid --lines '{spec}' (expected e.g. `1..80` or `80-160`)"))?;
                let e_clean = e_str.trim_start_matches('=');
                let s: usize = s_str.trim().parse().map_err(|_| format!("invalid start line in '{spec}'"))?;
                let e: usize = e_clean.trim().parse().map_err(|_| format!("invalid end line in '{spec}'"))?;
                start_line = Some(s.max(1));
                end_line = Some(e.max(s.max(1)));
                i += 2;
            }
            "--full" => {
                start_line = Some(1);
                end_line = Some(usize::MAX);
                i += 1;
            }
            tok if tok.starts_with('-') => return Err(format!("unknown flag '{tok}'; {usage}")),
            tok if target.is_none() => {
                target = Some(tok.to_string());
                i += 1;
            }
            _ => return Err(usage.into()),
        }
    }
    let name = target.ok_or_else(|| usage.to_string())?;
    Ok((name, start_line, end_line))
}

// ---------------------------------------------------------------------------
// Authenticated Local `.cwasm` AOT Cache (`ASKLAOT1` + RFC 2104 `HMAC-SHA256`)
// & Rich Binary/Exact/Empty/Stderr Regression Test Case Codec (`V62`)
// ---------------------------------------------------------------------------

const AOT_CACHE_MAGIC: [u8; 8] = *b"ASKLAOT1";
const AOT_CACHE_HDR_LEN: usize = 40; // 8-byte magic + 32-byte HMAC-SHA256
const RICH_INPUT_HEX_PFX: &str = "__askel_in_hex__:";
const RICH_EXPECT_V1_PFX: &str = "__askel_expect_v1__:";

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const AOT_O_NOFOLLOW: i32 = 0o100000;
#[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
const AOT_O_NOFOLLOW: i32 = 0o400000;

/// Derive a domain-separated 32-byte local AOT MAC key from `owner.key`'s 32-byte secret seed.
pub fn derive_aot_mac_key(owner_seed: &[u8; 32]) -> [u8; 32] {
    use askel_runtime::sha256::sha256_bytes;
    let mut buf = [0u8; 22 + 32];
    buf[..22].copy_from_slice(b"askel-aot-mac-key-v1\0\0");
    buf[22..].copy_from_slice(owner_seed);
    sha256_bytes(&buf)
}

/// Compute RFC 2104 `HMAC-SHA256(mac_key, b"askel-aot-v1\0" || wasm_sha256 || b"\0" || cwasm_bytes)`.
pub fn compute_aot_cwasm_mac(
    mac_key: &[u8; 32],
    wasm_sha256_hex: &str,
    cwasm_bytes: &[u8],
) -> [u8; 32] {
    use askel_runtime::sha256::sha256_bytes;
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..32 {
        ipad[i] ^= mac_key[i];
        opad[i] ^= mac_key[i];
    }
    let mut inner = Vec::with_capacity(64 + 16 + wasm_sha256_hex.len() + cwasm_bytes.len());
    inner.extend_from_slice(&ipad);
    inner.extend_from_slice(b"askel-aot-v1\0");
    inner.extend_from_slice(wasm_sha256_hex.as_bytes());
    inner.push(0);
    inner.extend_from_slice(cwasm_bytes);
    let inner_hash = sha256_bytes(&inner);

    let mut outer = [0u8; 64 + 32];
    outer[..64].copy_from_slice(&opad);
    outer[64..].copy_from_slice(&inner_hash);
    sha256_bytes(&outer)
}

/// Read and authenticate `<aot_dir>/<wasm_sha256>.cwasm` using `O_NOFOLLOW` + regular-file check
/// + constant-time `HMAC-SHA256`. Returns `None` on any miss, symlink, truncation, or MAC mismatch.
pub fn read_authenticated_aot_cwasm(
    aot_dir: &Path,
    mac_key: &[u8; 32],
    wasm_sha256: &str,
) -> Option<Vec<u8>> {
    let path = aot_dir.join(format!("{wasm_sha256}.cwasm"));
    let lmeta = fs::symlink_metadata(&path).ok()?;
    if lmeta.file_type().is_symlink() || !lmeta.is_file() {
        return None;
    }
    #[cfg(target_os = "linux")]
    let raw = {
        use std::os::unix::fs::OpenOptionsExt;
        let mut buf = Vec::with_capacity(lmeta.len() as usize);
        let mut f = fs::OpenOptions::new()
            .read(true)
            .custom_flags(AOT_O_NOFOLLOW)
            .open(&path)
            .ok()?;
        if !f.metadata().ok()?.is_file() {
            return None;
        }
        f.read_to_end(&mut buf).ok()?;
        buf
    };
    #[cfg(not(target_os = "linux"))]
    let raw = fs::read(&path).ok()?;
    if raw.len() <= AOT_CACHE_HDR_LEN || raw[..8] != AOT_CACHE_MAGIC {
        return None;
    }
    let cwasm = &raw[AOT_CACHE_HDR_LEN..];
    let expected = compute_aot_cwasm_mac(mac_key, wasm_sha256, cwasm);
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= raw[8 + i] ^ expected[i];
    }
    if diff != 0 {
        return None;
    }
    Some(cwasm.to_vec())
}

/// Atomically persist `<aot_dir>/<wasm_sha256>.cwasm` (`0o600`) with `ASKLAOT1` + `HMAC-SHA256`.
pub fn write_authenticated_aot_cwasm(
    aot_dir: &Path,
    mac_key: &[u8; 32],
    wasm_sha256: &str,
    cwasm_bytes: &[u8],
) {
    if fs::create_dir_all(aot_dir).is_err() {
        return;
    }
    let mac = compute_aot_cwasm_mac(mac_key, wasm_sha256, cwasm_bytes);
    let mut payload = Vec::with_capacity(AOT_CACHE_HDR_LEN + cwasm_bytes.len());
    payload.extend_from_slice(&AOT_CACHE_MAGIC);
    payload.extend_from_slice(&mac);
    payload.extend_from_slice(cwasm_bytes);

    let tmp = aot_dir.join(format!(
        "{wasm_sha256}.cwasm.tmp.{}.{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let dst = aot_dir.join(format!("{wasm_sha256}.cwasm"));
    if fs::write(&tmp, &payload).is_ok() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
        }
        let _ = fs::rename(&tmp, &dst);
    } else {
        let _ = fs::remove_file(&tmp);
    }
}

/// Generate a cryptographic 256-bit ML-DSA-65 owner seed (`/dev/urandom` on Unix,
/// `BCryptGenRandom` on Windows) and persist `owner.key` (`0600`) + `owner.pub`.
pub fn generate_and_persist_owner_seed(
    key_path: &Path,
    pub_path: &Path,
) -> Result<([u8; 32], askel_runtime::sigil::AuthorKeypair), String> {
    let mut seed = [0u8; 32];
    #[cfg(unix)]
    {
        let mut f = fs::File::open("/dev/urandom")
            .map_err(|e| format!("open /dev/urandom for owner.key: {e}"))?;
        f.read_exact(&mut seed)
            .map_err(|e| format!("read /dev/urandom for owner.key: {e}"))?;
    }
    #[cfg(windows)]
    {
        #[link(name = "bcrypt")]
        unsafe extern "system" {
            fn BCryptGenRandom(
                alg: *mut core::ffi::c_void,
                buf: *mut u8,
                len: u32,
                flags: u32,
            ) -> i32;
        }
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        let rc = unsafe {
            BCryptGenRandom(
                core::ptr::null_mut(),
                seed.as_mut_ptr(),
                seed.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if rc != 0 {
            return Err(format!("BCryptGenRandom failed for owner.key: status=0x{rc:08x}"));
        }
    }
    let kp = askel_runtime::sigil::AuthorKeypair::from_seed(seed);
    let mut hex = String::with_capacity(64);
    for b in seed {
        hex.push_str(&format!("{b:02x}"));
    }
    fs::write(key_path, &hex).map_err(|e| format!("write {}: {e}", key_path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(key_path, fs::Permissions::from_mode(0o600));
    }
    fs::write(pub_path, kp.public_key_hex())
        .map_err(|e| format!("write {}: {e}", pub_path.display()))?;
    Ok((seed, kp))
}

/// Fast-path `< 0.2 ms` check for `WasmToolStore::open`: returns `true` when all Starter Orchestra
/// tools are already present in `existing` with `v2` provenance (`source_sha256.is_some()`),
/// avoiding `builtin_seed_specs()`'s throwaway `Wasip2Sandbox` + 9 Cranelift compilations.
pub fn all_builtins_already_seeded(
    existing: &std::collections::BTreeMap<String, crate::wasm_tool_store::WasmToolEntry>,
) -> bool {
    use crate::cli_ux::discover_artifact;
    for prelude_name in [
        "num_stats",
        "pcm_samples",
        "tone_pcm",
        "plot_svg",
        "hex_encode",
        "hex_decode",
    ] {
        if !existing
            .get(prelude_name)
            .is_some_and(|e| e.source_sha256.is_some())
        {
            return false;
        }
    }
    for (art_name, wasm_rel) in [
        ("code_outline", "artifacts/code-outline.wasm"),
        ("svg_render", "artifacts/svg-render.wasm"),
        ("statement-parse", "artifacts/statement-parse.wasm"),
    ] {
        if discover_artifact("", wasm_rel).is_some()
            && !existing
                .get(art_name)
                .is_some_and(|e| e.source_sha256.is_some())
        {
            return false;
        }
    }
    true
}

fn bytes_to_lower_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Encode raw binary test input bytes into `WasmToolTestCase::input` (preserving plain UTF-8 when valid).
pub fn encode_test_input_bytes(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) if !s.starts_with(RICH_INPUT_HEX_PFX) && !bytes.contains(&0) => s.to_string(),
        _ => format!("{RICH_INPUT_HEX_PFX}{}", bytes_to_lower_hex(bytes)),
    }
}

/// Decode `WasmToolTestCase::input` into exact guest `stdin` bytes.
pub fn decode_test_input_bytes(raw_field: &str) -> Result<Vec<u8>, String> {
    if let Some(hex_s) = raw_field.strip_prefix(RICH_INPUT_HEX_PFX) {
        askel_runtime::sigil::decode_hex(hex_s.trim())
            .map_err(|e| format!("InvalidTestInputHex: {e}"))
    } else {
        Ok(raw_field.as_bytes().to_vec())
    }
}

#[derive(Debug, Clone, Default)]
struct RichExpectBuilder {
    mode: Option<&'static str>, // "substr" | "exact" | "hex" | "empty"
    val: String,
    stderr_substr: Option<String>,
}

impl RichExpectBuilder {
    fn is_empty(&self) -> bool {
        self.mode.is_none() && self.stderr_substr.is_none()
    }

    fn build(self) -> String {
        if self.stderr_substr.is_none() {
            match self.mode {
                None => return String::new(),
                Some("substr") if !self.val.starts_with(RICH_EXPECT_V1_PFX) => return self.val,
                _ => {}
            }
        }
        let doc = serde_json::json!({
            "mode": self.mode.unwrap_or("any"),
            "val": self.val,
            "stderr": self.stderr_substr.unwrap_or_default(),
        });
        format!("{RICH_EXPECT_V1_PFX}{doc}")
    }
}

/// Evaluate a `WasmToolTestCase::expected_output_substr` (supporting both legacy substring/JSON-subset
/// expectations and `__askel_expect_v1__:{mode,val,stderr}` exact/hex/empty/stderr specs).
pub fn evaluate_test_case_expectation(
    expected_field: &str,
    stdout_trimmed: &str,
    stdout_raw: &[u8],
    stderr_trimmed: &str,
) -> Result<(), String> {
    if expected_field.is_empty() {
        return Ok(());
    }
    if let Some(json_s) = expected_field.strip_prefix(RICH_EXPECT_V1_PFX) {
        let v: serde_json::Value = serde_json::from_str(json_s)
            .map_err(|e| format!("corrupt rich test expectation: {e}"))?;
        let mode = v.get("mode").and_then(serde_json::Value::as_str).unwrap_or("any");
        let val = v.get("val").and_then(serde_json::Value::as_str).unwrap_or("");
        let exp_stderr = v.get("stderr").and_then(serde_json::Value::as_str).unwrap_or("");
        match mode {
            "any" => {}
            "empty" => {
                if !stdout_raw.is_empty() {
                    return Err(format!(
                        "expected empty 0-byte stdout, got {} B ({:?})",
                        stdout_raw.len(),
                        String::from_utf8_lossy(&stdout_raw[..stdout_raw.len().min(120)])
                    ));
                }
            }
            "exact" => {
                if stdout_raw != val.as_bytes() {
                    return Err(format!(
                        "exact stdout mismatch: got {} B ({:?}) != expected {} B ({val:?})",
                        stdout_raw.len(),
                        String::from_utf8_lossy(&stdout_raw[..stdout_raw.len().min(160)]),
                        val.len()
                    ));
                }
            }
            "hex" => {
                let exp_bytes = askel_runtime::sigil::decode_hex(val)
                    .map_err(|e| format!("invalid expected hex: {e}"))?;
                if stdout_raw != exp_bytes.as_slice() {
                    return Err(format!(
                        "hex stdout mismatch: got 0x{} ({} B) != expected 0x{val} ({} B)",
                        bytes_to_lower_hex(&stdout_raw[..stdout_raw.len().min(48)]),
                        stdout_raw.len(),
                        exp_bytes.len()
                    ));
                }
            }
            "substr" => {
                if !val.is_empty() && !output_satisfies_expectation(stdout_trimmed, val) {
                    return Err(format!("stdout {stdout_trimmed:?} does not satisfy expected {val:?}"));
                }
            }
            other => return Err(format!("unknown expectation mode '{other}'")),
        }
        if !exp_stderr.is_empty() && !stderr_trimmed.contains(exp_stderr) {
            return Err(format!(
                "stderr {:?} missing expected diagnostic {:?}",
                stderr_trimmed, exp_stderr
            ));
        }
        return Ok(());
    }
    if output_satisfies_expectation(stdout_trimmed, expected_field) {
        Ok(())
    } else {
        let preview: String = if stdout_trimmed.chars().count() > 320 {
            let head: String = stdout_trimmed.chars().take(320).collect();
            format!("{head}... ({} B total)", stdout_raw.len())
        } else {
            stdout_trimmed.to_string()
        };
        Err(format!("stdout {preview:?} does not contain expected {expected_field:?}"))
    }
}

/// Human-readable one-line summary of a `WasmToolTestCase` for `askel tool inspect`.
pub fn format_test_case_line(idx: usize, tc: &crate::wasm_tool_store::WasmToolTestCase) -> String {
    let inp_disp = if let Some(hex_s) = tc.input.strip_prefix(RICH_INPUT_HEX_PFX) {
        let clip: String = hex_s.chars().take(48).collect();
        format!("0x{clip}{} ({} B)", if hex_s.len() > 48 { "..." } else { "" }, hex_s.len() / 2)
    } else {
        let p: String = tc.input.chars().take(160).collect();
        format!("{p:?}")
    };
    let exp_disp = if let Some(json_s) = tc.expected_output_substr.strip_prefix(RICH_EXPECT_V1_PFX) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_s) {
            let mode = v.get("mode").and_then(serde_json::Value::as_str).unwrap_or("any");
            let val = v.get("val").and_then(serde_json::Value::as_str).unwrap_or("");
            let err = v.get("stderr").and_then(serde_json::Value::as_str).unwrap_or("");
            let mut parts = Vec::new();
            match mode {
                "empty" => parts.push("<empty 0 B>".to_string()),
                "exact" => parts.push(format!("exact({val:?})")),
                "hex" => {
                    let clip: String = val.chars().take(48).collect();
                    parts.push(format!("hex(0x{clip}{})", if val.len() > 48 { "..." } else { "" }));
                }
                "substr" if !val.is_empty() => parts.push(format!("{val:?}")),
                _ => {}
            }
            if !err.is_empty() {
                parts.push(format!("stderr~{err:?}"));
            }
            if parts.is_empty() { "\"\"".to_string() } else { parts.join(" + ") }
        } else {
            format!("{:?}", tc.expected_output_substr)
        }
    } else {
        format!("{:?}", tc.expected_output_substr)
    };
    format!("  case[{idx}]: input={inp_disp} -> expects {exp_disp}\n")
}

pub struct ParsedForgeCliArgs {
    pub name: String,
    pub source: String,
    pub desc: String,
    pub cases: Vec<crate::wasm_tool_store::WasmToolTestCase>,
    pub quickcheck: Option<String>,
}

fn parse_test_flags_step(
    args: &[String],
    i: &mut usize,
    cases: &mut Vec<crate::wasm_tool_store::WasmToolTestCase>,
    pending_in: &mut Option<String>,
    pending_exp: &mut RichExpectBuilder,
) -> Result<bool, String> {
    use crate::wasm_tool_store::WasmToolTestCase;
    let flush = |cases: &mut Vec<WasmToolTestCase>,
                 p_in: &mut Option<String>,
                 p_exp: &mut RichExpectBuilder| {
        if p_in.is_some() || !p_exp.is_empty() {
            let inp = p_in.take().unwrap_or_default();
            let exp = std::mem::take(p_exp).build();
            cases.push(WasmToolTestCase {
                input: inp,
                expected_output_substr: exp,
            });
        }
    };
    match args[*i].as_str() {
        "--test-in" if *i + 1 < args.len() => {
            flush(cases, pending_in, pending_exp);
            let raw = &args[*i + 1];
            let encoded = if let Some(p) = raw.strip_prefix('@') {
                let bytes = fs::read(p).map_err(|e| format!("read --test-in '@{p}': {e}"))?;
                encode_test_input_bytes(&bytes)
            } else {
                raw.clone()
            };
            *pending_in = Some(encoded);
            *i += 2;
            Ok(true)
        }
        "--test-in-file" if *i + 1 < args.len() => {
            flush(cases, pending_in, pending_exp);
            let p = &args[*i + 1];
            let bytes = fs::read(p).map_err(|e| format!("read --test-in-file '{p}': {e}"))?;
            *pending_in = Some(encode_test_input_bytes(&bytes));
            *i += 2;
            Ok(true)
        }
        "--test-in-hex" if *i + 1 < args.len() => {
            flush(cases, pending_in, pending_exp);
            let clean: String = args[*i + 1].chars().filter(|c| !c.is_ascii_whitespace()).collect();
            let bytes = askel_runtime::sigil::decode_hex(&clean)
                .map_err(|e| format!("invalid --test-in-hex: {e}"))?;
            *pending_in = Some(format!("{RICH_INPUT_HEX_PFX}{}", bytes_to_lower_hex(&bytes)));
            *i += 2;
            Ok(true)
        }
        "--test-expect" if *i + 1 < args.len() => {
            if pending_exp.mode.is_some() {
                flush(cases, pending_in, pending_exp);
            }
            pending_exp.mode = Some("substr");
            pending_exp.val = args[*i + 1].clone();
            *i += 2;
            Ok(true)
        }
        "--test-expect-exact" if *i + 1 < args.len() => {
            if pending_exp.mode.is_some() {
                flush(cases, pending_in, pending_exp);
            }
            let bytes = resolve_cli_input_arg(&args[*i + 1])?;
            match std::str::from_utf8(&bytes) {
                Ok(s) if !bytes.contains(&0) => {
                    pending_exp.mode = Some("exact");
                    pending_exp.val = s.to_string();
                }
                _ => {
                    pending_exp.mode = Some("hex");
                    pending_exp.val = bytes_to_lower_hex(&bytes);
                }
            }
            *i += 2;
            Ok(true)
        }
        "--test-expect-hex" if *i + 1 < args.len() => {
            if pending_exp.mode.is_some() {
                flush(cases, pending_in, pending_exp);
            }
            let clean: String = args[*i + 1].chars().filter(|c| !c.is_ascii_whitespace()).collect();
            let bytes = askel_runtime::sigil::decode_hex(&clean)
                .map_err(|e| format!("invalid --test-expect-hex: {e}"))?;
            pending_exp.mode = Some("hex");
            pending_exp.val = bytes_to_lower_hex(&bytes);
            *i += 2;
            Ok(true)
        }
        "--test-expect-empty" => {
            if pending_exp.mode.is_some() {
                flush(cases, pending_in, pending_exp);
            }
            pending_exp.mode = Some("empty");
            pending_exp.val.clear();
            *i += 1;
            Ok(true)
        }
        "--test-expect-stderr" if *i + 1 < args.len() => {
            if pending_exp.stderr_substr.is_some() {
                flush(cases, pending_in, pending_exp);
            }
            pending_exp.stderr_substr = Some(args[*i + 1].clone());
            *i += 2;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Parse `askel tool forge <name> <source_or_@file> [options]` CLI arguments.
pub fn parse_forge_cli_args(args: &[String]) -> Result<ParsedForgeCliArgs, String> {
    let usage = "usage: askel tool forge <name> <source_or_@file> [--desc <text>] [--sig <in->out>] [--test-in <s|@path>|--test-in-hex <hex>] [--test-expect <s|json>|--test-expect-exact <s|@path>|--test-expect-hex <hex>|--test-expect-empty] [--test-expect-stderr <s>] [--quickcheck <law>]";
    let name = args.first().ok_or_else(|| usage.to_string())?.clone();
    let raw_src = args.get(1).ok_or_else(|| usage.to_string())?;
    let source = if let Some(file_p) = raw_src.strip_prefix('@') {
        fs::read_to_string(file_p).map_err(|e| format!("read '{file_p}': {e}"))?
    } else if !raw_src.contains('\n') && (raw_src.ends_with(".rs") || Path::new(raw_src).is_file()) {
        return Err(format!(
            "source argument '{raw_src}' looks like a file path; prefix it with '@' to compile from disk: `askel tool forge {name} @{raw_src} ...`"
        ));
    } else {
        raw_src.clone()
    };
    let mut desc = String::new();
    let mut sig_opt: Option<String> = None;
    let mut cases = Vec::new();
    let mut pending_in: Option<String> = None;
    let mut pending_exp = RichExpectBuilder::default();
    let mut quickcheck: Option<String> = None;
    let mut i = 2usize;
    while i < args.len() {
        if parse_test_flags_step(args, &mut i, &mut cases, &mut pending_in, &mut pending_exp)? {
            continue;
        }
        match args[i].as_str() {
            "--desc" | "--description" | "-d" if i + 1 < args.len() => {
                desc = args[i + 1].clone();
                i += 2;
            }
            "--sig" if i + 1 < args.len() => {
                sig_opt = Some(args[i + 1].clone());
                i += 2;
            }
            "--quickcheck" | "--law" if i + 1 < args.len() => {
                let next = args[i + 1].trim();
                if !next.is_empty() {
                    quickcheck = Some(match quickcheck.take() {
                        Some(prev) => format!("{prev},{next}"),
                        None => next.to_string(),
                    });
                }
                i += 2;
            }
            "--compute" => {
                i += 1;
            }
            other => return Err(format!("unknown flag '{other}'; {usage}")),
        }
    }
    if pending_in.is_some() || !pending_exp.is_empty() {
        cases.push(crate::wasm_tool_store::WasmToolTestCase {
            input: pending_in.unwrap_or_default(),
            expected_output_substr: pending_exp.build(),
        });
    }
    desc = apply_explicit_sig_prefix(sig_opt.as_deref(), &desc)?;
    Ok(ParsedForgeCliArgs {
        name,
        source,
        desc,
        cases,
        quickcheck,
    })
}

/// Parse `askel tool import <name> <file.wasm> [options]` CLI arguments.
pub fn parse_import_cli_args(
    args: &[String],
) -> Result<(String, String, String, Vec<crate::wasm_tool_store::WasmToolTestCase>), String> {
    let usage = "usage: askel tool import <name> <file.wasm> [--desc <text>] [--sig <in->out>] [--test-in <s|@path>|--test-in-hex <hex>] [--test-expect <s|json>|--test-expect-exact <s|@path>|--test-expect-hex <hex>|--test-expect-empty] [--test-expect-stderr <s>]";
    let name = args.get(1).ok_or_else(|| usage.to_string())?.clone();
    let file_s = args.get(2).ok_or_else(|| usage.to_string())?.clone();
    let mut desc = format!("Imported WASIp2 component {name}");
    let mut sig_opt: Option<String> = None;
    let mut cases = Vec::new();
    let mut pending_in: Option<String> = None;
    let mut pending_exp = RichExpectBuilder::default();
    let mut i = 3usize;
    while i < args.len() {
        if parse_test_flags_step(args, &mut i, &mut cases, &mut pending_in, &mut pending_exp)? {
            continue;
        }
        match args[i].as_str() {
            "--desc" | "-d" if i + 1 < args.len() => {
                desc = args[i + 1].clone();
                i += 2;
            }
            "--sig" if i + 1 < args.len() => {
                sig_opt = Some(args[i + 1].clone());
                i += 2;
            }
            other if !other.starts_with('-') => {
                desc = args[i..].join(" ");
                break;
            }
            other => return Err(format!("unknown flag '{other}'; {usage}")),
        }
    }
    if pending_in.is_some() || !pending_exp.is_empty() {
        cases.push(crate::wasm_tool_store::WasmToolTestCase {
            input: pending_in.unwrap_or_default(),
            expected_output_substr: pending_exp.build(),
        });
    }
    desc = apply_explicit_sig_prefix(sig_opt.as_deref(), &desc)?;
    Ok((name, file_s, desc, cases))
}

#[cfg(test)]
mod ux_feedback_tests {
    use super::*;
    use crate::wasm_cartridge::{
        export_cartridge_file, import_cartridge_file, preflight_cartridge_trust_at_dir,
        verify_tool_proofs, CartridgeTrustPolicy,
    };
    use crate::wasm_laws::{hoogle_search_tools, ArrowSig};
    use crate::wasm_tool_store::WasmToolStore;

    #[test]
    fn cloud_feedback_fixes_json_ratchet_laws_cas_diag_shader_fuel_and_clean_unpack() {
        let base = env::temp_dir().join(format!("askel-ux-fixes-ut-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let store_a = WasmToolStore::open(base.join("store-a")).unwrap();

        // 1. Subcommand help & SDK reference cover every verb and guest module
        for verb in ["", "forge", "sdk", "run", "pipe", "inspect", "verify", "pack", "unpack", "cartridge", "rm", "blob-put", "blobs"] {
            let h = format_tool_cli_help(Some(verb)).expect(verb);
            assert!(h.contains("askel"), "missing help body for '{verb}'");
        }
        let sdk = format_guest_sdk_reference();
        assert!(sdk.contains("askel_blobs::read") && sdk.contains("askel_tools::call") && sdk.contains("askel_hw::xfer"));

        // 2. `hoogle_search_tools("cas")` does NOT match `hex_encode` ("lowercase")
        let cas_hits = hoogle_search_tools(&store_a, "cas").unwrap();
        assert!(
            !cas_hits.iter().any(|(e, _)| e.name == "hex_encode"),
            "short keyword 'cas' falsely matched 'lowercase' in hex_encode"
        );

        // 3. `stream: cas=` rejects UTF-8/CSV text blobs cleanly instead of silently reading ASCII as IEEE-754 f32
        let txt_blob = store_a.cas().put_bytes(b"scale_mm_s=12.50\ndc_offset=0.04\n").unwrap();
        let bad_cas_err = store_a
            .forge_tool(
                "bad_text_cas",
                "",
                &format!("stream: in=csv out=csv cas={}:2 => cas(0)", txt_blob.sha256),
                "1,2",
                "",
            )
            .unwrap_err();
        assert!(bad_cas_err.contains("CasFormatMismatch"), "got: {bad_cas_err}");

        // 4. `fir(x)` arity error explains `fir()` takes 0 args
        let raw_f32_blob = store_a
            .cas()
            .put_bytes(&[0.5f32.to_le_bytes(), 0.5f32.to_le_bytes()].concat())
            .unwrap();
        let fir_err = store_a
            .forge_tool(
                "bad_fir_arity",
                "",
                &format!("stream: in=csv out=csv cas={}:2 => fir(x)", raw_f32_blob.sha256),
                "1,2",
                "",
            )
            .unwrap_err();
        assert!(fir_err.contains("`fir()` takes 0 arguments"), "got: {fir_err}");

        // 5. `shader:` infers `unit -> p6`, triggers near-black warning on 0..1 channels, and passes >10M fuel in `verify`
        let black_out = store_a
            .forge_tool_with_cases_and_law(
                "black_sh",
                "",
                "shader: 16x16 r=u; g=v; b=0.25",
                "",
                "P6",
                &[],
                Some("p6"),
            )
            .unwrap();
        assert_eq!(ArrowSig::infer_for_entry(&black_out.entry, None).to_string(), "unit -> p6");
        let (_, _, ref black_rgb) = black_out.selftest_ppm.expect("ppm");
        assert!(detect_near_black_shader_warning("shader: 16x16 r=u; g=v; b=0.25", black_rgb).is_some());

        // Heavy 160x80 two-harmonic shader (>10M fuel) passes both `forge` AND `verify_tool_proofs`
        let heavy_src = "shader: 160x80 r=128+127*sin(6.283*u)*cos(6.283*v); g=128+127*sin(12.566*u+v); b=255*u";
        let heavy = store_a
            .forge_tool_with_cases_and_law("heavy_sh", "", heavy_src, "", "P6", &[], Some("p6"))
            .unwrap();
        let (_, _, ref bright_rgb) = heavy.selftest_ppm.expect("bright ppm");
        assert!(detect_near_black_shader_warning(heavy_src, bright_rgb).is_none());
        let v_heavy = verify_tool_proofs(&store_a, "heavy_sh").expect("verify >10M fuel shader");
        assert_eq!(v_heavy.laws_checked, vec!["p6".to_string()]);

        // 6. Additive JSON schema evolution (`v1` full `{...}` with trailing `}` -> `v2` adds field; `v3` mutation still rejected!)
        let v1_src = r#"
            use std::io::{self, Read};
            fn main() {
                let mut b = Vec::new();
                let _ = io::stdin().read_to_end(&mut b);
                println!("{{\"sample_count\":3,\"iso_zone\":\"NOMINAL\"}}");
            }
        "#;
        let desc_v1 = apply_explicit_sig_prefix(Some("csv -> json"), "Vibration judge").unwrap();
        let j1 = store_a
            .forge_tool_with_cases_and_law(
                "judge_evol",
                &desc_v1,
                v1_src,
                "0.1,0.2,0.1",
                r#"{"sample_count":3,"iso_zone":"NOMINAL"}"#,
                &[],
                Some("json"),
            )
            .unwrap();
        assert_eq!(j1.entry.version, 1);
        assert_eq!(ArrowSig::infer_for_entry(&j1.entry, None).to_string(), "csv -> json");

        let v2_src = r#"
            use std::io::{self, Read};
            fn main() {
                let mut b = Vec::new();
                let _ = io::stdin().read_to_end(&mut b);
                println!("{{\"sample_count\":3,\"iso_zone\":\"NOMINAL\",\"margin_mm_s\":5.7062}}");
            }
        "#;
        let j2 = store_a
            .forge_tool_with_cases_and_law(
                "judge_evol",
                &desc_v1,
                v2_src,
                "0.1,0.2,0.1",
                r#""margin_mm_s":5.7062"#,
                &[],
                None, // inherits v1 `json` law automatically!
            )
            .unwrap();
        assert_eq!(j2.entry.version, 2);
        assert_eq!(j2.entry.quickcheck_laws, vec!["json".to_string()]);
        let insp_txt = store_a.format_tool_inspection("judge_evol", None, None).unwrap();
        assert!(insp_txt.contains("quickcheck_laws=[json]"), "insp={insp_txt}");

        let v3_broken = r#"
            fn main() {
                println!("{{\"sample_count\":3,\"iso_zone\":\"OK\",\"margin_mm_s\":5.7062}}");
            }
        "#;
        let ratchet_err = store_a
            .forge_tool("judge_evol", &desc_v1, v3_broken, "0.1,0.2,0.1", "")
            .unwrap_err();
        assert!(ratchet_err.contains("RegressionRatchetFailed"), "got: {ratchet_err}");

        // 7. `remove_tool` protects Starter Orchestra without --force and removes scratch tools
        assert!(store_a.remove_tool("num_stats", false).unwrap_err().contains("BuiltinToolProtected"));
        store_a.remove_tool("black_sh", false).unwrap();
        assert!(!store_a.has_tool("black_sh"));

        // 8. Cartridge export -> preflight untrusted check leaves empty dir with 0 files -> trusted unpack preserves `v2` & `laws`!
        let ask_path = base.join("judge_evol.ask");
        export_cartridge_file(&store_a, &["judge_evol".to_string()], &[], &ask_path).unwrap();

        let empty_target = base.join("clean-empty-target");
        let untrusted_err = preflight_cartridge_trust_at_dir(
            &empty_target,
            &ask_path,
            &CartridgeTrustPolicy::LocalOrTrustedOnly,
        )
        .unwrap_err();
        assert!(untrusted_err.contains("UntrustedAuthor"));
        assert!(!empty_target.exists(), "preflight UntrustedAuthor must not create target store dir");

        let store_b = WasmToolStore::open(empty_target).unwrap();
        import_cartridge_file(&store_b, &ask_path, &CartridgeTrustPolicy::TrustAnyValidAuthor).unwrap();
        let b_insp = store_b.inspect_tool("judge_evol").unwrap();
        assert_eq!(b_insp.entry.version, 2, "unpacked v2 tool must preserve version=2");
        assert_eq!(b_insp.entry.quickcheck_laws, vec!["json".to_string()]);

        // 9. Compile & run the VERBATIM fenced Rust example from `askel tool sdk` (`--quickcheck json`)!
        let fence_start = sdk.find("```rust\n").expect("sdk rust fence") + "```rust\n".len();
        let fence_end = sdk[fence_start..].find("\n```").expect("sdk rust fence close") + fence_start;
        let sdk_example_rs = sdk[fence_start..fence_end]
            .replace("<64-hex-sha256-from-askel-tool-blob-put>", &txt_blob.sha256);
        let sdk_forged = store_a
            .forge_tool_with_cases_and_law(
                "sdk-doc-example",
                "Verbatim SDK example test",
                &sdk_example_rs,
                "1.0,2.0",
                r#"{"cal_bytes":32,"input_len":7}"#,
                &[],
                Some("json"),
            )
            .expect("verbatim `askel tool sdk` example must compile and emit valid single-brace JSON");
        assert_eq!(sdk_forged.entry.version, 1);

        // 10. QuickCheck trap diagnostic includes `guest_stderr`
        let stderr_trap_rs = r#"
            use std::io::{self, Read};
            fn main() {
                let mut s = String::new();
                let _ = io::stdin().read_to_string(&mut s);
                if s.contains('a') {
                    eprintln!("invalid CSV sample 'a'");
                    std::process::exit(1);
                }
                println!("{{}}");
            }
        "#;
        let qc_err = store_a
            .forge_tool_with_cases_and_law("qc_stderr_probe", "stderr probe", stderr_trap_rs, "", "{}", &[], Some("json"))
            .unwrap_err();
        assert!(qc_err.contains("guest_stderr=") && qc_err.contains("invalid CSV sample"), "qc_err={qc_err}");

        // 11. Upgrading an existing Rust tool with empty `--desc` inherits prior `[csv -> json]` description,
        //     `format_tool_history` shows v3 -> v2 -> v1, and `rollback_tool_to_prefix` jumps v3 -> v1!
        let v3_valid = r#"
            fn main() {
                println!("{{\"sample_count\":3,\"iso_zone\":\"NOMINAL\",\"margin_mm_s\":5.7062,\"rev\":3}}");
            }
        "#;
        let j3 = store_a
            .forge_tool("judge_evol", "", v3_valid, "0.1,0.2,0.1", r#""rev":3"#)
            .expect("upgrade without --desc must inherit v2 description");
        assert_eq!(j3.entry.version, 3);
        assert_eq!(ArrowSig::infer_for_entry(&j3.entry, None).to_string(), "csv -> json");
        let hist = format_tool_history(&store_a, "judge_evol").unwrap();
        assert!(hist.contains("v3") && hist.contains("v2") && hist.contains("v1"), "hist={hist}");
        let jumped = rollback_tool_to_prefix(&store_a, "judge_evol", Some(&j1.entry.sha256[..8])).unwrap();
        assert_eq!(jumped.version, 1);
        assert_eq!(jumped.sha256, j1.entry.sha256);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn round3_fixes_i32exit0_law_closure_static_compose_full_inspect_and_tool_xml() {
        use crate::protocol::parse_assistant_output;
        use crate::wasm_cartridge::verify_all_tool_proofs;
        use crate::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};

        let base = env::temp_dir().join(format!("askel-r3-fixes-ut-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let store_a = WasmToolStore::open(base.join("store-a")).unwrap();

        // 1. `std::process::exit(0)` is treated as a clean exit (`no_trap` passes), while `exit(3)` reports `exit_nonzero(3)`
        let dec_exit0_rs = r#"
            use std::io::{self, Read, Write};
            // Commented call must not trigger static check: askel_tools::call("not_real_in_comment", b"")
            fn main() {
                let mut hex = String::new();
                let _ = io::stdin().read_to_string(&mut hex);
                let t = hex.trim();
                if t.len() % 2 != 0 || !t.bytes().all(|b| b.is_ascii_hexdigit()) {
                    eprintln!("bad hex");
                    std::process::exit(0);
                }
                let mut out = Vec::with_capacity(t.len() / 2);
                let bytes = t.as_bytes();
                let mut i = 0;
                while i < bytes.len() {
                    let s = std::str::from_utf8(&bytes[i..i + 2]).unwrap();
                    out.push(u8::from_str_radix(s, 16).unwrap());
                    i += 2;
                }
                io::stdout().write_all(&out).unwrap();
                std::process::exit(0);
            }
        "#;
        store_a
            .forge_tool_with_cases_and_law(
                "r3_dec",
                "[hex -> bytes] exit(0) hex decoder",
                dec_exit0_rs,
                "4142",
                "AB",
                &[],
                Some("no_trap"),
            )
            .expect("std::process::exit(0) must succeed under --quickcheck no_trap");

        let exit3_rs = r#"fn main() { eprintln!("boom3"); std::process::exit(3); }"#;
        let exit3_err = store_a.forge_tool("r3_exit3", "exit 3 probe", exit3_rs, "", "").unwrap_err();
        assert!(
            exit3_err.contains("exit_nonzero") && exit3_err.contains("boom3"),
            "exit3_err={exit3_err}"
        );

        // 2. Static `askel_tools::call("missing_xyz", ...)` fails immediately at forge time
        let missing_dep_rs = r#"
            fn main() {
                let _ = askel_tools::call("no_such_tool_xyz", b"hi");
            }
        "#;
        let dep_err = store_a
            .forge_tool("r3_bad_caller", "missing dep probe", missing_dep_rs, "", "")
            .unwrap_err();
        assert!(
            dep_err.contains("ToolNotFound") && dep_err.contains("no_such_tool_xyz"),
            "dep_err={dep_err}"
        );

        // 3. `bytes_roundtrip` shrunk counterexample shows `decoded ... != expected ...` + hex,
        //    and packing `r3_enc` alone automatically bundles inverse `r3_dec` into the `.ask` closure!
        let enc_buggy_rs = r#"
            use std::io::{self, Read};
            fn main() {
                let mut b = Vec::new();
                io::stdin().read_to_end(&mut b).unwrap();
                if b.len() >= 3 { b[0] ^= 0xff; }
                for byte in b { print!("{byte:02x}"); }
            }
        "#;
        let shrink_err = store_a
            .forge_tool_with_cases_and_law(
                "r3_enc_buggy",
                "[bytes -> hex] buggy",
                enc_buggy_rs,
                "A",
                "41",
                &[],
                Some("bytes_roundtrip:r3_dec"),
            )
            .unwrap_err();
        assert!(
            shrink_err.contains("decoded ") && shrink_err.contains("!= expected ") && shrink_err.contains("0x"),
            "shrink_err={shrink_err}"
        );

        let enc_ok_rs = r#"
            use std::io::{self, Read};
            fn main() {
                let mut b = Vec::new();
                io::stdin().read_to_end(&mut b).unwrap();
                for byte in b { print!("{byte:02x}"); }
            }
        "#;
        let mut padded_src = String::from(enc_ok_rs);
        for line_no in 0..180 {
            padded_src.push_str(&format!("// pad line {line_no}\n"));
        }
        store_a
            .forge_tool_with_cases_and_law(
                "r3_enc",
                "[bytes -> hex] valid encoder",
                &padded_src,
                "AB",
                "4142",
                &[],
                Some("bytes_roundtrip:r3_dec"),
            )
            .expect("forge valid r3_enc");

        // 4. Full CLI `format_tool_inspection` (`Some(usize::MAX)`) renders >180 lines with 0 truncation
        let full_insp = store_a.format_tool_inspection("r3_enc", Some(1), Some(usize::MAX)).unwrap();
        assert!(full_insp.contains("pad line 179") && !full_insp.contains("[source truncated"), "full_insp={full_insp}");
        let (_, sl, el) = parse_inspect_cli_args(&["inspect".into(), "r3_enc".into(), "--lines".into(), "5..12".into()]).unwrap();
        assert_eq!((sl, el), (Some(5), Some(12)));

        // 5. Packing `r3_enc` alone bundles `r3_dec`, replays `bytes_roundtrip:r3_dec` on unpack, and passes `verify --all`!
        let ask_path = base.join("r3_enc_only.ask");
        let pack_rec = export_cartridge_file(&store_a, &["r3_enc".to_string()], &[], &ask_path).unwrap();
        assert!(
            pack_rec.tools_packed.contains(&"r3_dec".to_string())
                && pack_rec.tools_packed.contains(&"r3_enc".to_string()),
            "packed tools={:?}",
            pack_rec.tools_packed
        );

        let store_b = WasmToolStore::open(base.join("store-b")).unwrap();
        let imp_rec = import_cartridge_file(&store_b, &ask_path, &CartridgeTrustPolicy::TrustAnyValidAuthor).unwrap();
        assert!(imp_rec.tools_imported.contains(&"r3_dec".to_string()));
        let receipts = verify_all_tool_proofs(&store_b).expect("verify --all on unpacked inverse closure");
        let enc_v = receipts.iter().find(|r| r.name == "r3_enc").expect("r3_enc receipt");
        assert_eq!(enc_v.laws_checked, vec!["bytes_roundtrip:r3_dec".to_string()]);

        // 6. `<tool_call>function=NAME>` (missing `<`) parses cleanly, and unparseable `<tool_call>` triggers `ContinueWithFeedback`
        let elided_xml = "Checking signature.<tool_call>function=list_wasm_tools>\n<parameter=sig>\nsvg -> p6\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_assistant_output(elided_xml, false);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "list_wasm_tools");

        let orch = WasmTurnOrchestrator::load_default().unwrap();
        let (dec_ok, _) = orch
            .decide_interactive_with_tools(elided_xml, "Clean", &[], 1, 8, false, &[])
            .unwrap();
        match dec_ok {
            OrchestratorDecision::ExecuteToolCalls { tool_calls, .. } => {
                assert_eq!(tool_calls.len(), 1);
                assert_eq!(tool_calls[0].name, "list_wasm_tools");
            }
            other => panic!("expected ExecuteToolCalls on elided `<`, got {other:?}"),
        }

        let broken_xml = "Trying a call.<tool_call>not valid xml or json</tool_call>";
        let (dec_fb, _) = orch
            .decide_interactive_with_tools(broken_xml, "Clean", &[], 1, 8, false, &[])
            .unwrap();
        assert!(
            matches!(dec_fb, OrchestratorDecision::ContinueWithFeedback { .. }),
            "expected ContinueWithFeedback on malformed <tool_call>, got {dec_fb:?}"
        );

        let _ = fs::remove_dir_all(&base);
    }
}
