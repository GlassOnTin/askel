//! Minimal Capability-Scoped Hardware Bus Floor (`crucible:hw/bus@0.1.0`).
//!
//! Axiom 1 (`VISION.md`): native code owns only raw bus transport and isolation invariants;
//! device protocols (SCSI/MMC `0x12`/`0x43`/`0xBE`, TOC parsing, LBA state, DSP/VU metering,
//! and UI rendering) live 100% inside signed `W^X` `WASIp2` components.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crucible_runtime::sandbox::HwBusCapability;
use serde_json::json;

#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;

const MAX_PACKET_TX_BYTES: usize = 64;
const MAX_PACKET_RX_BYTES: usize = 256 * 1024;
const PCM_RING_CAP_BYTES: usize = 256 * 1024; // ~1.48 s at 44.1 kHz s16le stereo (176,400 B/s)
const PCM_BYTES_PER_SEC: u64 = 44_100 * 4;

#[cfg(target_os = "linux")]
const O_NONBLOCK: i32 = 0o4000;
#[cfg(target_os = "linux")]
const SG_IO: usize = 0x2285;
#[cfg(target_os = "linux")]
const SG_DXFER_NONE: i32 = -1;
#[cfg(target_os = "linux")]
const SG_DXFER_FROM_DEV: i32 = -3;

#[cfg(target_os = "linux")]
#[repr(C)]
struct SgIoHdr {
    interface_id: i32,
    dxfer_direction: i32,
    cmd_len: u8,
    mx_sb_len: u8,
    iovec_count: u16,
    dxfer_len: u32,
    dxferp: *mut u8,
    cmdp: *const u8,
    sbp: *mut u8,
    timeout: u32,
    flags: u32,
    pack_id: i32,
    usr_ptr: *mut core::ffi::c_void,
    status: u8,
    masked_status: u8,
    msg_status: u8,
    sb_len_wr: u8,
    host_status: u16,
    driver_status: u16,
    resid: i32,
    duration: u32,
    info: u32,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn ioctl(fd: i32, req: usize, ...) -> i32;
    fn getuid() -> u32;
}

/// Returns `true` when `spec` names a capability-brokered hardware bus target (`hw:*`).
pub fn is_hw_bus_spec(spec: &str) -> bool {
    matches!(
        spec.trim().to_ascii_lowercase().as_str(),
        "hw:scsi" | "hw:cdrom" | "hw:cd" | "hw:sr0" | "hw:sr1" | "hw:sg0" | "hw:sg1" | "hw:pcm"
    )
}

fn ensure_xdg_runtime_dir(cmd: &mut Command) {
    #[cfg(target_os = "linux")]
    if std::env::var_os("XDG_RUNTIME_DIR").is_none() {
        let uid = unsafe { getuid() };
        let run_dir = format!("/run/user/{uid}");
        if Path::new(&run_dir).is_dir() {
            cmd.env("XDG_RUNTIME_DIR", run_dir);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cmd;
}

fn resolve_bus_device_node(spec: &str) -> Option<PathBuf> {
    if let Ok(env_dev) = std::env::var("CRUCIBLE_HW_BUS_DEV") {
        let p = PathBuf::from(env_dev.trim());
        if p.exists() {
            return Some(p);
        }
    }
    let clean = spec.trim().to_ascii_lowercase();
    if let Some(dev_tail) = clean.strip_prefix("hw:") {
        if matches!(dev_tail, "sr0" | "sr1" | "sg0" | "sg1") {
            let explicit = PathBuf::from(format!("/dev/{dev_tail}"));
            if explicit.exists() {
                return Some(explicit);
            }
        }
    }
    for cand in ["/dev/sr0", "/dev/sr1", "/dev/cdrom", "/dev/sg0"] {
        let p = Path::new(cand);
        if p.exists() {
            return Some(fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));
        }
    }
    None
}

fn detect_sysfs_bus_path(dev_path: &Path) -> String {
    let name = dev_path.file_name().and_then(|s| s.to_str()).unwrap_or("sr0");
    for class in ["/sys/class/block", "/sys/class/scsi_generic"] {
        if let Ok(canon) = fs::canonicalize(Path::new(class).join(name)) {
            let s = canon.to_string_lossy();
            let parts: Vec<&str> = s.split('/').collect();
            if let Some(pos) = parts.iter().position(|seg| seg.starts_with("usb")) {
                return parts[pos..parts.len().min(pos + 4)].join("/");
            }
        }
    }
    "pci/scsi".into()
}

fn detect_audio_sink_name() -> String {
    let mut wp = Command::new("wpctl");
    wp.args(["inspect", "@DEFAULT_AUDIO_SINK@"]);
    ensure_xdg_runtime_dir(&mut wp);
    if let Ok(out) = wp.output() {
        if out.status.success() {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let t = line.trim().trim_start_matches('*').trim();
                if let Some(rest) = t.strip_prefix("node.description") {
                    if let Some((_, val)) = rest.split_once('=') {
                        let clean = val.trim().trim_matches('"').trim();
                        if !clean.is_empty() {
                            return clean.to_string();
                        }
                    }
                }
            }
        }
    }
    if Path::new("/usr/bin/paplay").is_file() {
        "PipeWire/PulseAudio".into()
    } else if Path::new("/usr/bin/aplay").is_file() {
        "ALSA".into()
    } else {
        "none".into()
    }
}

struct PcmQueueState {
    ring: VecDeque<u8>,
    flush_gen: u64,
    stop: bool,
}

struct BoundedPcmSink {
    state: Arc<(Mutex<PcmQueueState>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl BoundedPcmSink {
    fn new() -> Self {
        Self {
            state: Arc::new((
                Mutex::new(PcmQueueState {
                    ring: VecDeque::with_capacity(65536),
                    flush_gen: 0,
                    stop: false,
                }),
                Condvar::new(),
            )),
            worker: Mutex::new(None),
        }
    }

    fn write_or_flush(&self, samples: &[u8]) -> Result<u32, String> {
        let (lock, cvar) = &*self.state;
        if samples == b"FLUSH" {
            let mut g = lock.lock().map_err(|_| "pcm lock poisoned")?;
            g.ring.clear();
            g.flush_gen = g.flush_gen.wrapping_add(1);
            cvar.notify_all();
            return Ok(0);
        }
        if samples.is_empty() {
            let g = lock.lock().map_err(|_| "pcm lock poisoned")?;
            return Ok(((g.ring.len() as u64 * 1000) / PCM_BYTES_PER_SEC) as u32);
        }
        {
            let mut w = self.worker.lock().map_err(|_| "pcm worker lock poisoned")?;
            if w.is_none() {
                let st_bg = Arc::clone(&self.state);
                *w = thread::Builder::new()
                    .name("crucible-hw-pcm".into())
                    .spawn(move || pcm_drain_loop(st_bg))
                    .ok();
            }
        }
        let mut g = lock.lock().map_err(|_| "pcm lock poisoned")?;
        let avail = PCM_RING_CAP_BYTES.saturating_sub(g.ring.len());
        let aligned = (samples.len().min(avail)) & !3usize;
        if aligned > 0 {
            g.ring.extend(&samples[..aligned]);
            cvar.notify_one();
        }
        Ok(((g.ring.len() as u64 * 1000) / PCM_BYTES_PER_SEC) as u32)
    }
}

impl Drop for BoundedPcmSink {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.state;
        if let Ok(mut g) = lock.lock() {
            g.ring.clear();
            g.stop = true;
            cvar.notify_all();
        }
        if let Ok(mut w) = self.worker.lock() {
            if let Some(h) = w.take() {
                let _ = h.join();
            }
        }
    }
}

fn spawn_pcm_child() -> Option<Child> {
    if Path::new("/usr/bin/paplay").is_file() {
        let mut cmd = Command::new("/usr/bin/paplay");
        ensure_xdg_runtime_dir(&mut cmd);
        if let Ok(c) = cmd
            .args([
                "--raw",
                "--rate=44100",
                "--format=s16le",
                "--channels=2",
                "--client-name=crucible-hw-pcm",
                "--latency-msec=60",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            return Some(c);
        }
    }
    if Path::new("/usr/bin/aplay").is_file() {
        if let Ok(c) = Command::new("/usr/bin/aplay")
            .args(["-f", "cd", "-t", "raw", "-q"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            return Some(c);
        }
    }
    None
}

fn kill_child(child_opt: &mut Option<Child>) {
    if let Some(mut c) = child_opt.take() {
        drop(c.stdin.take());
        let _ = c.kill();
        let _ = c.wait();
    }
}

fn pcm_drain_loop(state: Arc<(Mutex<PcmQueueState>, Condvar)>) {
    let (lock, cvar) = &*state;
    let mut child: Option<Child> = None;
    let mut seen_gen = 0u64;
    let mut chunk = vec![0u8; 8192];

    loop {
        let n = {
            let mut g = match lock.lock() {
                Ok(g) => g,
                Err(_) => break,
            };
            while g.ring.is_empty() && !g.stop && g.flush_gen == seen_gen {
                let (ng, timeout) = match cvar.wait_timeout(g, Duration::from_millis(250)) {
                    Ok(v) => v,
                    Err(_) => return,
                };
                g = ng;
                if timeout.timed_out() && g.ring.is_empty() {
                    kill_child(&mut child);
                }
            }
            if g.stop {
                break;
            }
            if g.flush_gen != seen_gen {
                seen_gen = g.flush_gen;
                kill_child(&mut child);
                if g.ring.is_empty() {
                    continue;
                }
            }
            let take = g.ring.len().min(chunk.len());
            for (dst, b) in chunk[..take].iter_mut().zip(g.ring.drain(..take)) {
                *dst = b;
            }
            take
        };

        if child.is_none() {
            child = spawn_pcm_child();
        }
        if let Some(ref mut c) = child {
            if let Some(ref mut sin) = c.stdin {
                if sin.write_all(&chunk[..n]).is_err() {
                    kill_child(&mut child);
                }
            }
        } else {
            // Pace drain at real-time 44.1 kHz when host has no audio binary installed
            let ms = ((n as u64) * 1000 / PCM_BYTES_PER_SEC).max(5);
            thread::sleep(Duration::from_millis(ms));
        }
    }
    kill_child(&mut child);
}

/// Generic Linux raw `SG_IO` packet + bounded PCM sink handle (`0` device-specific logic).
pub struct LinuxRawPacketBus {
    spec: String,
    dev_path: Option<PathBuf>,
    bus_path: String,
    audio_sink: String,
    #[cfg(target_os = "linux")]
    dev_file: Mutex<Option<File>>,
    pcm: BoundedPcmSink,
}

/// Open a capability-scoped hardware bus handle for `spec` (caller must enforce `Clean` taint).
pub fn open_linux_hw_bus(spec: &str) -> Arc<dyn HwBusCapability> {
    let dev_path = resolve_bus_device_node(spec);
    let bus_path = dev_path
        .as_deref()
        .map(detect_sysfs_bus_path)
        .unwrap_or_else(|| "none".into());
    Arc::new(LinuxRawPacketBus {
        spec: spec.trim().to_string(),
        dev_path,
        bus_path,
        audio_sink: detect_audio_sink_name(),
        #[cfg(target_os = "linux")]
        dev_file: Mutex::new(None),
        pcm: BoundedPcmSink::new(),
    })
}

impl HwBusCapability for LinuxRawPacketBus {
    fn info(&self) -> Result<String, String> {
        let dev_str = self
            .dev_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "none".into());
        Ok(json!({
            "bus": "sg_io",
            "spec": self.spec,
            "connected": self.dev_path.is_some(),
            "device": dev_str,
            "bus_path": self.bus_path,
            "audio_sink": self.audio_sink,
        })
        .to_string())
    }

    fn xfer(&self, tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        if tx.is_empty() || tx.len() > MAX_PACKET_TX_BYTES {
            return Err(format!(
                "InvalidPacketLen: tx={} B (expected 1..={MAX_PACKET_TX_BYTES})",
                tx.len()
            ));
        }
        let rx_cap = rx_len as usize;
        if rx_cap > MAX_PACKET_RX_BYTES {
            return Err(format!(
                "RxLimitExceeded: requested {rx_cap} B > {MAX_PACKET_RX_BYTES} B"
            ));
        }
        let Some(ref path) = self.dev_path else {
            return Err("DeviceUnavailable: no hardware bus node present".into());
        };

        #[cfg(not(target_os = "linux"))]
        {
            let _ = path;
            Err("UnsupportedPlatform: Linux SG_IO unavailable".into())
        }

        #[cfg(target_os = "linux")]
        {
            let mut guard = self.dev_file.lock().map_err(|_| "bus fd lock poisoned")?;
            if guard.is_none() {
                let f = OpenOptions::new()
                    .read(true)
                    .custom_flags(O_NONBLOCK)
                    .open(path)
                    .map_err(|e| format!("BusOpenFailed({}): {e}", path.display()))?;
                *guard = Some(f);
            }
            let fd = guard.as_ref().unwrap().as_raw_fd();
            let mut rx = vec![0u8; rx_cap];
            let mut sense = [0u8; 32];
            let mut hdr = SgIoHdr {
                interface_id: b'S' as i32,
                dxfer_direction: if rx_cap > 0 {
                    SG_DXFER_FROM_DEV
                } else {
                    SG_DXFER_NONE
                },
                cmd_len: tx.len() as u8,
                mx_sb_len: sense.len() as u8,
                iovec_count: 0,
                dxfer_len: rx_len,
                dxferp: if rx_cap > 0 {
                    rx.as_mut_ptr()
                } else {
                    core::ptr::null_mut()
                },
                cmdp: tx.as_ptr(),
                sbp: sense.as_mut_ptr(),
                timeout: 5_000,
                flags: 0,
                pack_id: 0,
                usr_ptr: core::ptr::null_mut(),
                status: 0,
                masked_status: 0,
                msg_status: 0,
                sb_len_wr: 0,
                host_status: 0,
                driver_status: 0,
                resid: 0,
                duration: 0,
                info: 0,
            };
            let rc = unsafe { ioctl(fd, SG_IO, &mut hdr as *mut SgIoHdr) };
            if rc != 0 || hdr.status != 0 || hdr.host_status != 0 {
                let sw = (hdr.sb_len_wr as usize).min(sense.len());
                let sense_hex: String = sense[..sw].iter().map(|b| format!("{b:02x}")).collect();
                return Err(format!(
                    "BusIoFault: SG_IO rc={rc} status=0x{:02x} host=0x{:04x} sense={sense_hex}",
                    hdr.status, hdr.host_status
                ));
            }
            let resid = hdr.resid.max(0) as usize;
            let actual = rx_cap.saturating_sub(resid);
            rx.truncate(actual);
            Ok(rx)
        }
    }

    fn pcm_write(&self, samples: &[u8]) -> Result<u32, String> {
        self.pcm.write_or_flush(samples)
    }
}

/// Deterministic in-memory mock packet bus for headless CI and unit tests without physical hardware.
pub struct MockPacketBus<F>
where
    F: Fn(&[u8], u32) -> Result<Vec<u8>, String> + Send + Sync,
{
    info_json: String,
    handler: F,
    pcm_bytes: Mutex<usize>,
    flushes: AtomicBool,
}

impl<F> MockPacketBus<F>
where
    F: Fn(&[u8], u32) -> Result<Vec<u8>, String> + Send + Sync,
{
    pub fn new(info_json: impl Into<String>, handler: F) -> Self {
        Self {
            info_json: info_json.into(),
            handler,
            pcm_bytes: Mutex::new(0),
            flushes: AtomicBool::new(false),
        }
    }

    pub fn total_pcm_bytes(&self) -> usize {
        *self.pcm_bytes.lock().unwrap()
    }

    pub fn was_flushed(&self) -> bool {
        self.flushes.load(Ordering::Relaxed)
    }
}

impl<F> HwBusCapability for MockPacketBus<F>
where
    F: Fn(&[u8], u32) -> Result<Vec<u8>, String> + Send + Sync,
{
    fn info(&self) -> Result<String, String> {
        Ok(self.info_json.clone())
    }

    fn xfer(&self, tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        (self.handler)(tx, rx_len)
    }

    fn pcm_write(&self, samples: &[u8]) -> Result<u32, String> {
        if samples == b"FLUSH" {
            *self.pcm_bytes.lock().unwrap() = 0;
            self.flushes.store(true, Ordering::Relaxed);
            return Ok(0);
        }
        let mut g = self.pcm_bytes.lock().unwrap();
        *g += samples.len();
        Ok(((*g as u64 * 1000) / PCM_BYTES_PER_SEC) as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hw_bus_spec_matcher_and_mock_packet_bus_enforce_bounds() {
        assert!(is_hw_bus_spec("hw:cdrom"));
        assert!(is_hw_bus_spec("HW:SCSI"));
        assert!(is_hw_bus_spec("hw:sr0"));
        assert!(!is_hw_bus_spec("src/lib.rs"));

        let mock = MockPacketBus::new(r#"{"bus":"mock"}"#, |tx, _rx| match tx.first().copied() {
            Some(0x12) => Ok(b"MOCK_INQUIRY".to_vec()),
            other => Err(format!("unexpected opcode {other:?}")),
        });
        assert_eq!(mock.info().unwrap(), r#"{"bus":"mock"}"#);
        assert_eq!(mock.xfer(&[0x12, 0, 0, 0, 12, 0], 12).unwrap(), b"MOCK_INQUIRY");
        let q_ms = mock.pcm_write(&vec![0u8; 17_640]).unwrap();
        assert_eq!(q_ms, 100);
        assert_eq!(mock.pcm_write(b"FLUSH").unwrap(), 0);
        assert!(mock.was_flushed());
    }
}
