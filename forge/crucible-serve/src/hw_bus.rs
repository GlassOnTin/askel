//! Minimal Capability-Scoped Hardware Bus Floor (`crucible:hw/bus@0.1.0`).
//!
//! Axiom 1 (`VISION.md`): native code owns only raw kernel bus transport (`SG_IO`, `usbfs`,
//! `termios` serial, `gpiochip` v2, `hidraw`, and bounded PCM drain) plus capability/taint
//! invariants. Device protocols (`SCSI/MMC`, `USB` vendor classes, `SCPI`/`NMEA` serial framing,
//! `GPIO` pin maps, `HID` usage pages, DSP, and UI rendering) live 100% inside signed `W^X`
//! `WASIp2` components.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crucible_runtime::sandbox::HwBusCapability;
use serde_json::json;

#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;

const MAX_SG_TX_BYTES: usize = 64;
const MAX_BUS_TX_BYTES: usize = 4_096;
const MAX_PACKET_RX_BYTES: usize = 256 * 1024;
const PCM_RING_CAP_BYTES: usize = 256 * 1024; // ~1.48 s at 44.1 kHz s16le stereo (176,400 B/s)
const PCM_BYTES_PER_SEC: u64 = 44_100 * 4;

#[cfg(target_os = "linux")]
const O_RDWR_FLAG: i32 = 0o2;
#[cfg(target_os = "linux")]
const O_NOCTTY_FLAG: i32 = 0o400;
#[cfg(target_os = "linux")]
const O_NONBLOCK: i32 = 0o4000;

// Linux `SG_IO` (`<scsi/sg.h>`)
#[cfg(target_os = "linux")]
const SG_IO: usize = 0x2285;
#[cfg(target_os = "linux")]
const SG_DXFER_NONE: i32 = -1;
#[cfg(target_os = "linux")]
const SG_DXFER_FROM_DEV: i32 = -3;

// Linux `usbfs` (`<linux/usbdevice_fs.h>`)
#[cfg(target_os = "linux")]
const USBDEVFS_CONTROL: usize = 0xC018_5500;
#[cfg(target_os = "linux")]
const USBDEVFS_BULK: usize = 0xC018_5502;
#[cfg(target_os = "linux")]
const USBDEVFS_CLAIMINTERFACE: usize = 0x8004_550F;

// Linux `gpio` v2 character device (`<linux/gpio.h>`)
#[cfg(target_os = "linux")]
const GPIO_GET_CHIPINFO_IOCTL: usize = 0x8044_B401;
#[cfg(target_os = "linux")]
const GPIO_V2_GET_LINEINFO_IOCTL: usize = 0xC100_B405;
#[cfg(target_os = "linux")]
const GPIO_V2_GET_LINE_IOCTL: usize = 0xC250_B407;
#[cfg(target_os = "linux")]
const GPIO_V2_LINE_GET_VALUES_IOCTL: usize = 0xC010_B40E;
#[cfg(target_os = "linux")]
const GPIO_V2_LINE_SET_VALUES_IOCTL: usize = 0xC010_B40F;
#[cfg(target_os = "linux")]
const GPIO_V2_LINE_FLAG_INPUT: u64 = 0x4;
#[cfg(target_os = "linux")]
const GPIO_V2_LINE_FLAG_OUTPUT: u64 = 0x8;

// Linux `hidraw` (`<linux/hidraw.h>`)
#[cfg(target_os = "linux")]
const HIDIOCGRDESCSIZE: usize = 0x8004_4801;
#[cfg(target_os = "linux")]
const HIDIOCGRDESC: usize = 0x9004_4802;

#[cfg(target_os = "linux")]
#[inline]
const fn hidiocsfeature(len: usize) -> usize {
    (3usize << 30) | ((b'H' as usize) << 8) | 0x06 | ((len & 0x3FFF) << 16)
}

#[cfg(target_os = "linux")]
#[inline]
const fn hidiocgfeature(len: usize) -> usize {
    (3usize << 30) | ((b'H' as usize) << 8) | 0x07 | ((len & 0x3FFF) << 16)
}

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
#[repr(C)]
struct UsbdevfsCtrltransfer {
    b_request_type: u8,
    b_request: u8,
    w_value: u16,
    w_index: u16,
    w_length: u16,
    timeout: u32,
    data: *mut core::ffi::c_void,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct UsbdevfsBulktransfer {
    ep: u32,
    len: u32,
    timeout: u32,
    data: *mut core::ffi::c_void,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const _: () = {
    assert!(core::mem::size_of::<UsbdevfsCtrltransfer>() == 24);
    assert!(core::mem::size_of::<UsbdevfsBulktransfer>() == 24);
};

#[cfg(target_os = "linux")]
use crate::line_editor::LinuxTermios;
#[cfg(target_os = "linux")]
use crate::term_gfx::LinuxPollFd;

#[cfg(target_os = "linux")]
const POLLIN: i16 = 0x0001;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn ioctl(fd: i32, req: usize, ...) -> i32;
    fn pread(fd: i32, buf: *mut core::ffi::c_void, count: usize, offset: i64) -> isize;
    fn read(fd: i32, buf: *mut core::ffi::c_void, count: usize) -> isize;
    fn write(fd: i32, buf: *const core::ffi::c_void, count: usize) -> isize;
    fn close(fd: i32) -> i32;
    fn poll(fds: *mut LinuxPollFd, nfds: u64, timeout: i32) -> i32;
    fn tcgetattr(fd: i32, termios_p: *mut LinuxTermios) -> i32;
    fn tcsetattr(fd: i32, optional_actions: i32, termios_p: *const LinuxTermios) -> i32;
    fn cfmakeraw(termios_p: *mut LinuxTermios);
    fn cfsetspeed(termios_p: *mut LinuxTermios, speed: u32) -> i32;
    fn posix_openpt(flags: i32) -> i32;
    fn grantpt(fd: i32) -> i32;
    fn unlockpt(fd: i32) -> i32;
    fn ptsname_r(fd: i32, buf: *mut u8, buflen: usize) -> i32;
    fn getuid() -> u32;
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParsedBusSpec {
    SgIo { dev_hint: Option<String> },
    PcmOnly,
    Usb { selector: Option<String> },
    Serial { dev_hint: Option<String>, baud: u32 },
    Gpio { chip_idx: u32 },
    HidRaw { dev_idx: Option<u32> },
}

fn is_hex4(s: &str) -> bool {
    s.len() == 4 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_digits(s: &str, max_len: usize) -> bool {
    !s.is_empty() && s.len() <= max_len && s.bytes().all(|b| b.is_ascii_digit())
}

fn parse_baud_rate(raw: &str) -> Option<u32> {
    let b: u32 = raw.parse().ok()?;
    matches!(
        b,
        1200 | 2400 | 4800 | 9600 | 19200 | 38400 | 57600 | 115200 | 230400 | 460800 | 921600
    )
    .then_some(b)
}

#[cfg(target_os = "linux")]
fn baud_to_termios_const(baud: u32) -> u32 {
    match baud {
        1200 => 0o000011,
        2400 => 0o000013,
        4800 => 0o000014,
        9600 => 0o000015,
        19200 => 0o000016,
        38400 => 0o000017,
        57600 => 0o010001,
        115200 => 0o010002,
        230400 => 0o010003,
        460800 => 0o010004,
        921600 => 0o010007,
        _ => 0o010002,
    }
}

fn parse_serial_dev_name(s: &str) -> Option<String> {
    if let Some(rest) = s.strip_prefix("pts/") {
        if is_digits(rest, 5) {
            return Some(format!("pts/{rest}"));
        }
        return None;
    }
    for prefix in ["ttyUSB", "ttyACM", "ttyAMA", "ttyS"] {
        if s.len() > prefix.len()
            && s[..prefix.len()].eq_ignore_ascii_case(prefix)
            && is_digits(&s[prefix.len()..], 3)
        {
            return Some(format!("{prefix}{}", &s[prefix.len()..]));
        }
    }
    None
}

fn parse_hw_bus_spec(spec: &str) -> Option<ParsedBusSpec> {
    let t = spec.trim();
    if t.len() < 3
        || !t[..3].eq_ignore_ascii_case("hw:")
        || t.contains("..")
        || t.contains('\0')
        || t.bytes().any(|b| b.is_ascii_whitespace())
    {
        return None;
    }
    let body = &t[3..];
    let lower = body.to_ascii_lowercase();
    match lower.as_str() {
        "scsi" | "cdrom" | "cd" => return Some(ParsedBusSpec::SgIo { dev_hint: None }),
        "pcm" => return Some(ParsedBusSpec::PcmOnly),
        "usb" => return Some(ParsedBusSpec::Usb { selector: None }),
        "serial" => {
            return Some(ParsedBusSpec::Serial {
                dev_hint: None,
                baud: 115_200,
            })
        }
        "gpio" => return Some(ParsedBusSpec::Gpio { chip_idx: 0 }),
        "hidraw" => return Some(ParsedBusSpec::HidRaw { dev_idx: None }),
        _ => {}
    }
    if let Some(rest) = lower.strip_prefix("sr") {
        if is_digits(rest, 2) {
            return Some(ParsedBusSpec::SgIo {
                dev_hint: Some(format!("sr{rest}")),
            });
        }
    }
    if let Some(rest) = lower.strip_prefix("sg") {
        if is_digits(rest, 2) {
            return Some(ParsedBusSpec::SgIo {
                dev_hint: Some(format!("sg{rest}")),
            });
        }
    }
    if let Some(rest) = lower.strip_prefix("usb:") {
        if let Some((vid, pid)) = rest.split_once(':') {
            if is_hex4(vid) && is_hex4(pid) {
                return Some(ParsedBusSpec::Usb {
                    selector: Some(format!("{vid}:{pid}")),
                });
            }
        } else if let Some((bus_s, dev_s)) = rest.split_once('/') {
            if bus_s.len() == 3
                && dev_s.len() == 3
                && is_digits(bus_s, 3)
                && is_digits(dev_s, 3)
            {
                return Some(ParsedBusSpec::Usb {
                    selector: Some(format!("{bus_s}/{dev_s}")),
                });
            }
        }
        return None;
    }
    if let Some(rest_orig) = body
        .get(7..)
        .filter(|_| lower.starts_with("serial:"))
    {
        let (dev_part, baud) = match rest_orig.split_once('@') {
            Some((d, b)) => (d, parse_baud_rate(b)?),
            None => (rest_orig, 115_200),
        };
        if dev_part.is_empty() {
            return Some(ParsedBusSpec::Serial {
                dev_hint: None,
                baud,
            });
        }
        let clean_dev = parse_serial_dev_name(dev_part)?;
        return Some(ParsedBusSpec::Serial {
            dev_hint: Some(clean_dev),
            baud,
        });
    }
    if let Some(rest) = lower.strip_prefix("serial@") {
        let baud = parse_baud_rate(rest)?;
        return Some(ParsedBusSpec::Serial {
            dev_hint: None,
            baud,
        });
    }
    if let Some(rest) = lower.strip_prefix("gpio:") {
        let idx_s = rest.strip_prefix("gpiochip").unwrap_or(rest);
        if is_digits(idx_s, 2) {
            return Some(ParsedBusSpec::Gpio {
                chip_idx: idx_s.parse().ok()?,
            });
        }
        return None;
    }
    if let Some(rest) = lower.strip_prefix("hidraw:") {
        let idx_s = rest.strip_prefix("hidraw").unwrap_or(rest);
        if is_digits(idx_s, 2) {
            return Some(ParsedBusSpec::HidRaw {
                dev_idx: Some(idx_s.parse().ok()?),
            });
        }
        return None;
    }
    None
}

/// Returns `true` when `spec` names a capability-brokered hardware bus target (`hw:*`).
pub fn is_hw_bus_spec(spec: &str) -> bool {
    parse_hw_bus_spec(spec).is_some()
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

fn resolve_sg_device_node(dev_hint: Option<&str>) -> Option<PathBuf> {
    if let Ok(env_dev) = std::env::var("CRUCIBLE_HW_BUS_DEV") {
        let p = PathBuf::from(env_dev.trim());
        if p.exists() {
            return Some(p);
        }
    }
    if let Some(hint) = dev_hint {
        let explicit = PathBuf::from(format!("/dev/{hint}"));
        if explicit.exists() {
            return Some(explicit);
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

fn read_usb_vid_pid(path: &Path) -> Option<(u16, u16, u16)> {
    let f = File::open(path).ok()?;
    #[cfg(target_os = "linux")]
    {
        let mut hdr = [0u8; 18];
        let n = unsafe {
            pread(
                f.as_raw_fd(),
                hdr.as_mut_ptr() as *mut core::ffi::c_void,
                hdr.len(),
                0,
            )
        };
        if n >= 14 && hdr[1] == 0x01 {
            let bcd_usb = u16::from_le_bytes([hdr[2], hdr[3]]);
            let vid = u16::from_le_bytes([hdr[8], hdr[9]]);
            let pid = u16::from_le_bytes([hdr[10], hdr[11]]);
            return Some((vid, pid, bcd_usb));
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = f;
    None
}

fn resolve_usb_device_node(selector: Option<&str>) -> (Option<PathBuf>, Option<(u16, u16, u16)>) {
    if let Ok(env_dev) = std::env::var("CRUCIBLE_HW_USB_DEV") {
        let p = PathBuf::from(env_dev.trim());
        if p.exists() {
            let ids = read_usb_vid_pid(&p);
            return (Some(p), ids);
        }
    }
    if let Some(sel) = selector {
        if let Some((bus_s, dev_s)) = sel.split_once('/') {
            let p = PathBuf::from(format!("/dev/bus/usb/{bus_s}/{dev_s}"));
            if p.exists() {
                let ids = read_usb_vid_pid(&p);
                return (Some(p), ids);
            }
            return (None, None);
        }
        if let Some((want_v, want_p)) = sel.split_once(':') {
            let wv = u16::from_str_radix(want_v, 16).unwrap_or(0);
            let wp = u16::from_str_radix(want_p, 16).unwrap_or(0);
            if let Ok(buses) = fs::read_dir("/dev/bus/usb") {
                let mut bus_dirs: Vec<PathBuf> = buses.flatten().map(|e| e.path()).collect();
                bus_dirs.sort();
                for bd in bus_dirs {
                    let Ok(devs) = fs::read_dir(&bd) else {
                        continue;
                    };
                    let mut dev_paths: Vec<PathBuf> = devs.flatten().map(|e| e.path()).collect();
                    dev_paths.sort();
                    for dp in dev_paths {
                        if let Some((v, p, bcd)) = read_usb_vid_pid(&dp) {
                            if v == wv && p == wp {
                                return (Some(dp), Some((v, p, bcd)));
                            }
                        }
                    }
                }
            }
            return (None, None);
        }
    }
    // Default `hw:usb`: choose first non-root-hub (`vid != 0x1d6b`) accessible `usbfs` device
    if let Ok(buses) = fs::read_dir("/dev/bus/usb") {
        let mut bus_dirs: Vec<PathBuf> = buses.flatten().map(|e| e.path()).collect();
        bus_dirs.sort();
        for bd in bus_dirs {
            let Ok(devs) = fs::read_dir(&bd) else {
                continue;
            };
            let mut dev_paths: Vec<PathBuf> = devs.flatten().map(|e| e.path()).collect();
            dev_paths.sort();
            for dp in dev_paths {
                if let Some((v, p, bcd)) = read_usb_vid_pid(&dp) {
                    if v != 0x1d6b {
                        return (Some(dp), Some((v, p, bcd)));
                    }
                }
            }
        }
    }
    (None, None)
}

fn resolve_serial_device_node(dev_hint: Option<&str>) -> Option<PathBuf> {
    if let Ok(env_dev) = std::env::var("CRUCIBLE_HW_SERIAL_DEV") {
        let p = PathBuf::from(env_dev.trim());
        if p.exists() {
            return Some(p);
        }
    }
    if let Some(hint) = dev_hint {
        let explicit = PathBuf::from(format!("/dev/{hint}"));
        if explicit.exists() {
            return Some(explicit);
        }
        return None;
    }
    for prefix in ["ttyUSB", "ttyACM"] {
        for idx in 0..8 {
            let p = PathBuf::from(format!("/dev/{prefix}{idx}"));
            if p.exists() {
                return Some(p);
            }
        }
    }
    None
}

fn resolve_gpio_device_node(chip_idx: u32) -> Option<PathBuf> {
    if let Ok(env_dev) = std::env::var("CRUCIBLE_HW_GPIO_DEV") {
        let p = PathBuf::from(env_dev.trim());
        if p.exists() {
            return Some(p);
        }
    }
    let p = PathBuf::from(format!("/dev/gpiochip{chip_idx}"));
    p.exists().then_some(p)
}

fn resolve_hidraw_device_node(dev_idx: Option<u32>) -> Option<PathBuf> {
    if let Ok(env_dev) = std::env::var("CRUCIBLE_HW_HID_DEV") {
        let p = PathBuf::from(env_dev.trim());
        if p.exists() {
            return Some(p);
        }
    }
    if let Some(i) = dev_idx {
        let p = PathBuf::from(format!("/dev/hidraw{i}"));
        return p.exists().then_some(p);
    }
    for i in 0..16 {
        let p = PathBuf::from(format!("/dev/hidraw{i}"));
        if p.exists() {
            return Some(p);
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
            let ms = ((n as u64) * 1000 / PCM_BYTES_PER_SEC).max(5);
            thread::sleep(Duration::from_millis(ms));
        }
    }
    kill_child(&mut child);
}

enum BusKind {
    SgIo {
        bus_path: String,
    },
    PcmOnly,
    Usb {
        ids: Option<(u16, u16, u16)>,
        claimed_mask: Mutex<u32>,
    },
    Serial {
        baud: u32,
        configured: AtomicBool,
    },
    Gpio,
    HidRaw,
}

/// Generic Linux raw kernel bus (`SG_IO`, `usbfs`, `termios` serial, `gpiochip` v2, `hidraw`) +
/// bounded PCM sink handle (`0` device-specific protocols in host code).
pub struct LinuxRawPacketBus {
    spec: String,
    dev_path: Option<PathBuf>,
    audio_sink: String,
    kind: BusKind,
    #[cfg(target_os = "linux")]
    dev_file: Mutex<Option<File>>,
    pcm: BoundedPcmSink,
}

/// Open a capability-scoped hardware bus handle for `spec` (caller must enforce `Clean` taint).
pub fn open_linux_hw_bus(spec: &str) -> Arc<dyn HwBusCapability> {
    let parsed = parse_hw_bus_spec(spec).unwrap_or(ParsedBusSpec::SgIo { dev_hint: None });
    let (dev_path, kind) = match parsed {
        ParsedBusSpec::SgIo { dev_hint } => {
            let dp = resolve_sg_device_node(dev_hint.as_deref());
            let bp = dp
                .as_deref()
                .map(detect_sysfs_bus_path)
                .unwrap_or_else(|| "none".into());
            (dp, BusKind::SgIo { bus_path: bp })
        }
        ParsedBusSpec::PcmOnly => (None, BusKind::PcmOnly),
        ParsedBusSpec::Usb { selector } => {
            let (dp, ids) = resolve_usb_device_node(selector.as_deref());
            (
                dp,
                BusKind::Usb {
                    ids,
                    claimed_mask: Mutex::new(0),
                },
            )
        }
        ParsedBusSpec::Serial { dev_hint, baud } => (
            resolve_serial_device_node(dev_hint.as_deref()),
            BusKind::Serial {
                baud,
                configured: AtomicBool::new(false),
            },
        ),
        ParsedBusSpec::Gpio { chip_idx } => (resolve_gpio_device_node(chip_idx), BusKind::Gpio),
        ParsedBusSpec::HidRaw { dev_idx } => (resolve_hidraw_device_node(dev_idx), BusKind::HidRaw),
    };

    Arc::new(LinuxRawPacketBus {
        spec: spec.trim().to_string(),
        dev_path,
        audio_sink: detect_audio_sink_name(),
        kind,
        #[cfg(target_os = "linux")]
        dev_file: Mutex::new(None),
        pcm: BoundedPcmSink::new(),
    })
}

#[cfg(target_os = "linux")]
fn configure_raw_serial_fd(fd: i32, baud: u32) -> Result<(), String> {
    const CREAD: u32 = 0o000200;
    const CLOCAL: u32 = 0o004000;
    const HUPCL: u32 = 0o002000;
    const TCSANOW: i32 = 0;

    let mut tio = LinuxTermios {
        c_iflag: 0,
        c_oflag: 0,
        c_cflag: 0,
        c_lflag: 0,
        c_line: 0,
        c_cc: [0u8; 32],
        c_ispeed: 0,
        c_ospeed: 0,
    };
    if unsafe { tcgetattr(fd, &mut tio) } != 0 {
        return Err(format!(
            "SerialConfigFailed: tcgetattr: {}",
            std::io::Error::last_os_error()
        ));
    }
    unsafe { cfmakeraw(&mut tio) };
    // Never assert HUPCL so closing the fd does not pulse DTR and reset attached MCUs.
    tio.c_cflag = (tio.c_cflag & !HUPCL) | CREAD | CLOCAL;
    let speed_c = baud_to_termios_const(baud);
    unsafe {
        let _ = cfsetspeed(&mut tio, speed_c);
    }
    if unsafe { tcsetattr(fd, TCSANOW, &tio) } != 0 {
        return Err(format!(
            "SerialConfigFailed: tcsetattr: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn write_all_nonblock(fd: i32, mut data: &[u8], timeout_ms: i32) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(10) as u64);
    while !data.is_empty() {
        let n = unsafe { write(fd, data.as_ptr() as *const core::ffi::c_void, data.len()) };
        if n > 0 {
            data = &data[n as usize..];
            continue;
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::WouldBlock
            || err.kind() == std::io::ErrorKind::Interrupted
        {
            if Instant::now() >= deadline {
                return Err("BusWriteTimeout: device TX buffer full".into());
            }
            thread::sleep(Duration::from_millis(2));
            continue;
        }
        return Err(format!("BusWriteFailed: {err}"));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
impl LinuxRawPacketBus {
    fn open_cached_fd(&self, read_write: bool, no_ctty: bool) -> Result<i32, String> {
        let Some(ref path) = self.dev_path else {
            return Err("DeviceUnavailable: no hardware bus node present".into());
        };
        let mut guard = self.dev_file.lock().map_err(|_| "bus fd lock poisoned")?;
        if guard.is_none() {
            let mut flags = O_NONBLOCK;
            if no_ctty {
                flags |= O_NOCTTY_FLAG;
            }
            let f = if read_write {
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .custom_flags(flags)
                    .open(path)
                    .or_else(|_| {
                        OpenOptions::new()
                            .read(true)
                            .custom_flags(flags)
                            .open(path)
                    })
            } else {
                OpenOptions::new()
                    .read(true)
                    .custom_flags(flags)
                    .open(path)
            }
            .map_err(|e| format!("BusOpenFailed({}): {e}", path.display()))?;
            *guard = Some(f);
        }
        Ok(guard.as_ref().unwrap().as_raw_fd())
    }

    fn xfer_sg_io(&self, tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        if tx.is_empty() || tx.len() > MAX_SG_TX_BYTES {
            return Err(format!(
                "InvalidPacketLen: tx={} B (expected 1..={MAX_SG_TX_BYTES})",
                tx.len()
            ));
        }
        let rx_cap = rx_len as usize;
        let fd = self.open_cached_fd(false, false)?;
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
        rx.truncate(rx_cap.saturating_sub(resid));
        Ok(rx)
    }

    fn xfer_usb(&self, claimed_mask: &Mutex<u32>, tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        if tx.is_empty() || tx.len() > MAX_BUS_TX_BYTES {
            return Err(format!(
                "InvalidPacketLen: usb tx={} B (expected 1..={MAX_BUS_TX_BYTES})",
                tx.len()
            ));
        }
        let op = tx[0];
        let rx_cap = rx_len as usize;
        match op {
            // 0x00: Read raw binary USB Device + Config + Interface + Endpoint descriptors via pread(0)
            0x00 => {
                let fd = self.open_cached_fd(true, false)?;
                let cap = rx_cap.clamp(18, 4096);
                let mut buf = vec![0u8; cap];
                let n = unsafe {
                    pread(
                        fd,
                        buf.as_mut_ptr() as *mut core::ffi::c_void,
                        buf.len(),
                        0,
                    )
                };
                if n < 0 {
                    return Err(format!(
                        "UsbDescriptorReadFailed: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                buf.truncate(n as usize);
                Ok(buf)
            }
            // 0x01: USBDEVFS_CONTROL [0x01, bmRequestType, bRequest, wValLo, wValHi, wIdxLo, wIdxHi, payload...]
            0x01 => {
                if tx.len() < 7 {
                    return Err("InvalidUsbControlPacket: expected >= 7 bytes [0x01, reqType, req, wVal_le2, wIdx_le2, ...]".into());
                }
                let fd = self.open_cached_fd(true, false)?;
                let req_type = tx[1];
                let req = tx[2];
                let w_value = u16::from_le_bytes([tx[3], tx[4]]);
                let w_index = u16::from_le_bytes([tx[5], tx[6]]);
                let is_in = (req_type & 0x80) != 0;
                if is_in {
                    let cap = rx_cap.min(65_535);
                    let mut buf = vec![0u8; cap];
                    let mut ctrl = UsbdevfsCtrltransfer {
                        b_request_type: req_type,
                        b_request: req,
                        w_value,
                        w_index,
                        w_length: cap as u16,
                        timeout: 2_000,
                        data: if cap > 0 {
                            buf.as_mut_ptr() as *mut core::ffi::c_void
                        } else {
                            core::ptr::null_mut()
                        },
                    };
                    let rc = unsafe {
                        ioctl(fd, USBDEVFS_CONTROL, &mut ctrl as *mut UsbdevfsCtrltransfer)
                    };
                    if rc < 0 {
                        return Err(format!(
                            "UsbControlInFault: {}",
                            std::io::Error::last_os_error()
                        ));
                    }
                    buf.truncate((rc as usize).min(cap));
                    Ok(buf)
                } else {
                    let mut out_data = tx[7..].to_vec();
                    let mut ctrl = UsbdevfsCtrltransfer {
                        b_request_type: req_type,
                        b_request: req,
                        w_value,
                        w_index,
                        w_length: out_data.len() as u16,
                        timeout: 2_000,
                        data: if out_data.is_empty() {
                            core::ptr::null_mut()
                        } else {
                            out_data.as_mut_ptr() as *mut core::ffi::c_void
                        },
                    };
                    let rc = unsafe {
                        ioctl(fd, USBDEVFS_CONTROL, &mut ctrl as *mut UsbdevfsCtrltransfer)
                    };
                    if rc < 0 {
                        return Err(format!(
                            "UsbControlOutFault: {}",
                            std::io::Error::last_os_error()
                        ));
                    }
                    Ok((rc as u32).to_le_bytes().to_vec())
                }
            }
            // 0x02: USBDEVFS_BULK [0x02, ep, payload...]
            0x02 => {
                if tx.len() < 2 {
                    return Err("InvalidUsbBulkPacket: expected >= 2 bytes [0x02, ep, ...]".into());
                }
                let fd = self.open_cached_fd(true, false)?;
                let ep = tx[1];
                {
                    let mut mask = claimed_mask.lock().map_err(|_| "usb claim lock poisoned")?;
                    if (*mask & 1) == 0 {
                        let mut iface: u32 = 0;
                        let _ = unsafe {
                            ioctl(fd, USBDEVFS_CLAIMINTERFACE, &mut iface as *mut u32)
                        };
                        *mask |= 1;
                    }
                }
                if (ep & 0x80) != 0 {
                    let mut buf = vec![0u8; rx_cap];
                    let mut bulk = UsbdevfsBulktransfer {
                        ep: ep as u32,
                        len: rx_len,
                        timeout: 2_000,
                        data: if rx_cap > 0 {
                            buf.as_mut_ptr() as *mut core::ffi::c_void
                        } else {
                            core::ptr::null_mut()
                        },
                    };
                    let rc =
                        unsafe { ioctl(fd, USBDEVFS_BULK, &mut bulk as *mut UsbdevfsBulktransfer) };
                    if rc < 0 {
                        return Err(format!(
                            "UsbBulkInFault(ep=0x{ep:02x}): {}",
                            std::io::Error::last_os_error()
                        ));
                    }
                    buf.truncate((rc as usize).min(rx_cap));
                    Ok(buf)
                } else {
                    let mut out_data = tx[2..].to_vec();
                    let mut bulk = UsbdevfsBulktransfer {
                        ep: ep as u32,
                        len: out_data.len() as u32,
                        timeout: 2_000,
                        data: if out_data.is_empty() {
                            core::ptr::null_mut()
                        } else {
                            out_data.as_mut_ptr() as *mut core::ffi::c_void
                        },
                    };
                    let rc =
                        unsafe { ioctl(fd, USBDEVFS_BULK, &mut bulk as *mut UsbdevfsBulktransfer) };
                    if rc < 0 {
                        return Err(format!(
                            "UsbBulkOutFault(ep=0x{ep:02x}): {}",
                            std::io::Error::last_os_error()
                        ));
                    }
                    Ok((rc as u32).to_le_bytes().to_vec())
                }
            }
            other => Err(format!(
                "UnsupportedUsbOp: 0x{other:02x} (expected 0x00 descriptors, 0x01 control, 0x02 bulk)"
            )),
        }
    }

    fn xfer_serial(
        &self,
        baud: u32,
        configured: &AtomicBool,
        tx: &[u8],
        rx_len: u32,
    ) -> Result<Vec<u8>, String> {
        if tx.len() > MAX_BUS_TX_BYTES || (tx.is_empty() && rx_len == 0) {
            return Err(format!(
                "InvalidSerialPacket: tx={} B rx_len={rx_len}",
                tx.len()
            ));
        }
        let fd = self.open_cached_fd(true, true)?;
        if !configured.load(Ordering::Acquire) {
            configure_raw_serial_fd(fd, baud)?;
            configured.store(true, Ordering::Release);
        }
        if !tx.is_empty() {
            write_all_nonblock(fd, tx, 500)?;
        }
        let rx_cap = rx_len as usize;
        if rx_cap == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(rx_cap.min(1024));
        let mut scratch = [0u8; 512];
        let mut wait_ms = 150i32;
        while out.len() < rx_cap {
            let mut pfd = LinuxPollFd {
                fd,
                events: POLLIN,
                revents: 0,
            };
            let prc = unsafe { poll(&mut pfd as *mut LinuxPollFd, 1, wait_ms) };
            if prc <= 0 || (pfd.revents & POLLIN) == 0 {
                break;
            }
            let want = (rx_cap - out.len()).min(scratch.len());
            let n = unsafe { read(fd, scratch.as_mut_ptr() as *mut core::ffi::c_void, want) };
            if n > 0 {
                out.extend_from_slice(&scratch[..n as usize]);
                wait_ms = 15; // short inter-byte frame gap once first byte arrives
            } else {
                break;
            }
        }
        Ok(out)
    }

    fn xfer_gpio(&self, tx: &[u8], _rx_len: u32) -> Result<Vec<u8>, String> {
        if tx.is_empty() || tx.len() > MAX_BUS_TX_BYTES {
            return Err(format!("InvalidGpioPacket: tx={} B", tx.len()));
        }
        let fd = self.open_cached_fd(true, false)?;
        match tx[0] {
            // 0x01: GPIO_GET_CHIPINFO_IOCTL -> 68-byte `gpiochip_info` (`name[32]`, `label[32]`, `lines: u32`)
            0x01 => {
                let mut info = [0u8; 68];
                let rc = unsafe { ioctl(fd, GPIO_GET_CHIPINFO_IOCTL, info.as_mut_ptr()) };
                if rc < 0 {
                    return Err(format!(
                        "GpioChipInfoFault: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                Ok(info.to_vec())
            }
            // 0x02: GPIO_V2_GET_LINEINFO_IOCTL [0x02, offset_u32_le(4)] -> 256-byte `gpio_v2_line_info`
            0x02 => {
                if tx.len() < 5 {
                    return Err("InvalidGpioLineInfoPacket: expected [0x02, offset_u32_le(4)]".into());
                }
                let mut li = [0u8; 256];
                li[64..68].copy_from_slice(&tx[1..5]);
                let rc = unsafe { ioctl(fd, GPIO_V2_GET_LINEINFO_IOCTL, li.as_mut_ptr()) };
                if rc < 0 {
                    return Err(format!(
                        "GpioLineInfoFault: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                Ok(li.to_vec())
            }
            // 0x03: Read 1..=64 input lines [0x03, count, offsets_u32_le...] -> 8-byte `bits: u64` LE
            0x03 => {
                if tx.len() < 6 {
                    return Err("InvalidGpioReadPacket: expected [0x03, count, offsets_u32_le...]".into());
                }
                let count = tx[1] as usize;
                if count == 0 || count > 64 || tx.len() < 2 + count * 4 {
                    return Err(format!("InvalidGpioLineCount: {count}"));
                }
                let mut req = [0u8; 592];
                req[0..count * 4].copy_from_slice(&tx[2..2 + count * 4]);
                req[256..268].copy_from_slice(b"crucible-hw\0");
                req[288..296].copy_from_slice(&GPIO_V2_LINE_FLAG_INPUT.to_le_bytes());
                req[560..564].copy_from_slice(&(count as u32).to_le_bytes());
                let rc = unsafe { ioctl(fd, GPIO_V2_GET_LINE_IOCTL, req.as_mut_ptr()) };
                if rc < 0 {
                    return Err(format!(
                        "GpioRequestInputFault: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                let line_fd = i32::from_le_bytes([req[588], req[589], req[590], req[591]]);
                let mut vals = [0u8; 16];
                let mask: u64 = if count == 64 {
                    u64::MAX
                } else {
                    (1u64 << count) - 1
                };
                vals[8..16].copy_from_slice(&mask.to_le_bytes());
                let vrc = unsafe { ioctl(line_fd, GPIO_V2_LINE_GET_VALUES_IOCTL, vals.as_mut_ptr()) };
                unsafe {
                    let _ = close(line_fd);
                }
                if vrc < 0 {
                    return Err(format!(
                        "GpioGetValuesFault: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                Ok(vals[0..8].to_vec())
            }
            // 0x04: Write 1..=64 output lines [0x04, count, bits_u64_le(8), mask_u64_le(8), offsets_u32_le...]
            0x04 => {
                if tx.len() < 22 {
                    return Err(
                        "InvalidGpioWritePacket: expected [0x04, count, bits_u64_le, mask_u64_le, offsets...]"
                            .into(),
                    );
                }
                let count = tx[1] as usize;
                if count == 0 || count > 64 || tx.len() < 18 + count * 4 {
                    return Err(format!("InvalidGpioLineCount: {count}"));
                }
                let mut req = [0u8; 592];
                req[0..count * 4].copy_from_slice(&tx[18..18 + count * 4]);
                req[256..268].copy_from_slice(b"crucible-hw\0");
                req[288..296].copy_from_slice(&GPIO_V2_LINE_FLAG_OUTPUT.to_le_bytes());
                req[560..564].copy_from_slice(&(count as u32).to_le_bytes());
                let rc = unsafe { ioctl(fd, GPIO_V2_GET_LINE_IOCTL, req.as_mut_ptr()) };
                if rc < 0 {
                    return Err(format!(
                        "GpioRequestOutputFault: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                let line_fd = i32::from_le_bytes([req[588], req[589], req[590], req[591]]);
                let mut vals = [0u8; 16];
                vals.copy_from_slice(&tx[2..18]);
                let vrc = unsafe { ioctl(line_fd, GPIO_V2_LINE_SET_VALUES_IOCTL, vals.as_mut_ptr()) };
                unsafe {
                    let _ = close(line_fd);
                }
                if vrc < 0 {
                    return Err(format!(
                        "GpioSetValuesFault: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                Ok(vals[0..8].to_vec())
            }
            other => Err(format!(
                "UnsupportedGpioOp: 0x{other:02x} (expected 0x01 chipinfo, 0x02 lineinfo, 0x03 read, 0x04 write)"
            )),
        }
    }

    fn xfer_hidraw(&self, tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        if tx.is_empty() || tx.len() > MAX_BUS_TX_BYTES {
            return Err(format!("InvalidHidPacket: tx={} B", tx.len()));
        }
        let rx_cap = rx_len as usize;
        match tx[0] {
            // 0x00: Read raw binary HID Report Descriptor
            0x00 => {
                let fd = self.open_cached_fd(false, false)?;
                let mut sz: u32 = 0;
                if unsafe { ioctl(fd, HIDIOCGRDESCSIZE, &mut sz as *mut u32) } < 0 {
                    return Err(format!(
                        "HidDescSizeFault: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                let want = (sz as usize).min(4096);
                let mut desc = vec![0u8; 4100];
                desc[0..4].copy_from_slice(&(want as u32).to_le_bytes());
                if unsafe { ioctl(fd, HIDIOCGRDESC, desc.as_mut_ptr()) } < 0 {
                    return Err(format!(
                        "HidDescReadFault: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                let out_len = want.min(if rx_cap == 0 { want } else { rx_cap });
                Ok(desc[4..4 + out_len].to_vec())
            }
            // 0x01: Output report write (if tx.len() > 1) + optional Input report poll/read
            0x01 => {
                let fd = self.open_cached_fd(tx.len() > 1, false)?;
                if tx.len() > 1 {
                    write_all_nonblock(fd, &tx[1..], 300)?;
                }
                if rx_cap == 0 {
                    return Ok(Vec::new());
                }
                let mut pfd = LinuxPollFd {
                    fd,
                    events: POLLIN,
                    revents: 0,
                };
                let prc = unsafe { poll(&mut pfd as *mut LinuxPollFd, 1, 100) };
                if prc <= 0 || (pfd.revents & POLLIN) == 0 {
                    return Ok(Vec::new());
                }
                let mut buf = vec![0u8; rx_cap.min(4096)];
                let n = unsafe { read(fd, buf.as_mut_ptr() as *mut core::ffi::c_void, buf.len()) };
                if n < 0 {
                    return Err(format!(
                        "HidInputReadFault: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                buf.truncate(n as usize);
                Ok(buf)
            }
            // 0x02: HIDIOCGFEATURE [0x02, report_id]
            0x02 => {
                if tx.len() < 2 || rx_cap == 0 || rx_cap > 4096 {
                    return Err("InvalidHidGetFeature: expected [0x02, report_id] and 1..=4096 rx_len".into());
                }
                let fd = self.open_cached_fd(true, false)?;
                let mut buf = vec![0u8; rx_cap];
                buf[0] = tx[1];
                let rc = unsafe { ioctl(fd, hidiocgfeature(rx_cap), buf.as_mut_ptr()) };
                if rc < 0 {
                    return Err(format!(
                        "HidGetFeatureFault: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                buf.truncate((rc as usize).min(rx_cap));
                Ok(buf)
            }
            // 0x03: HIDIOCSFEATURE [0x03, report_id, payload...]
            0x03 => {
                if tx.len() < 2 || tx.len() > 4097 {
                    return Err("InvalidHidSetFeature: expected [0x03, report_id, ...]".into());
                }
                let fd = self.open_cached_fd(true, false)?;
                let mut buf = tx[1..].to_vec();
                let rc = unsafe { ioctl(fd, hidiocsfeature(buf.len()), buf.as_mut_ptr()) };
                if rc < 0 {
                    return Err(format!(
                        "HidSetFeatureFault: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                Ok((rc as u32).to_le_bytes().to_vec())
            }
            other => Err(format!(
                "UnsupportedHidOp: 0x{other:02x} (expected 0x00 rdesc, 0x01 io, 0x02 gfeature, 0x03 sfeature)"
            )),
        }
    }
}

impl HwBusCapability for LinuxRawPacketBus {
    fn info(&self) -> Result<String, String> {
        let dev_str = self
            .dev_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "none".into());
        let doc = match &self.kind {
            BusKind::SgIo { bus_path } => json!({
                "bus": "sg_io",
                "spec": self.spec,
                "connected": self.dev_path.is_some(),
                "device": dev_str,
                "bus_path": bus_path,
                "audio_sink": self.audio_sink,
            }),
            BusKind::PcmOnly => json!({
                "bus": "pcm",
                "spec": self.spec,
                "connected": self.audio_sink != "none",
                "device": "none",
                "audio_sink": self.audio_sink,
            }),
            BusKind::Usb { ids, .. } => {
                let (vid, pid, usb_bcd) = ids
                    .map(|(v, p, b)| {
                        (
                            format!("{v:04x}"),
                            format!("{p:04x}"),
                            format!("{b:04x}"),
                        )
                    })
                    .unwrap_or_else(|| ("0000".into(), "0000".into(), "0000".into()));
                json!({
                    "bus": "usb",
                    "spec": self.spec,
                    "connected": self.dev_path.is_some(),
                    "device": dev_str,
                    "vid": vid,
                    "pid": pid,
                    "usb_bcd": usb_bcd,
                })
            }
            BusKind::Serial { baud, .. } => json!({
                "bus": "serial",
                "spec": self.spec,
                "connected": self.dev_path.is_some(),
                "device": dev_str,
                "baud": baud,
                "mode": "8N1",
            }),
            BusKind::Gpio => json!({
                "bus": "gpio",
                "spec": self.spec,
                "connected": self.dev_path.is_some(),
                "device": dev_str,
            }),
            BusKind::HidRaw => json!({
                "bus": "hidraw",
                "spec": self.spec,
                "connected": self.dev_path.is_some(),
                "device": dev_str,
            }),
        };
        Ok(doc.to_string())
    }

    fn xfer(&self, tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        if (rx_len as usize) > MAX_PACKET_RX_BYTES {
            return Err(format!(
                "RxLimitExceeded: requested {rx_len} B > {MAX_PACKET_RX_BYTES} B"
            ));
        }

        #[cfg(not(target_os = "linux"))]
        {
            let _ = tx;
            Err("UnsupportedPlatform: Linux hardware bus unavailable".into())
        }

        #[cfg(target_os = "linux")]
        match &self.kind {
            BusKind::SgIo { .. } => self.xfer_sg_io(tx, rx_len),
            BusKind::PcmOnly => Err("BusIoUnsupported: hw:pcm supports pcm_write only".into()),
            BusKind::Usb { claimed_mask, .. } => self.xfer_usb(claimed_mask, tx, rx_len),
            BusKind::Serial { baud, configured } => self.xfer_serial(*baud, configured, tx, rx_len),
            BusKind::Gpio => self.xfer_gpio(tx, rx_len),
            BusKind::HidRaw => self.xfer_hidraw(tx, rx_len),
        }
    }

    fn pcm_write(&self, samples: &[u8]) -> Result<u32, String> {
        self.pcm.write_or_flush(samples)
    }
}

/// Allocate an isolated POSIX kernel PTY master (`File`) + slave `/dev/pts/<N>` path for
/// deterministic `termios` serial verification without touching any physical `/dev/tty*` port.
#[cfg(target_os = "linux")]
pub fn open_kernel_pty_pair() -> Result<(File, PathBuf), String> {
    use std::os::unix::io::FromRawFd;
    let mfd = unsafe { posix_openpt(O_RDWR_FLAG | O_NOCTTY_FLAG | O_NONBLOCK) };
    if mfd < 0 {
        return Err(format!(
            "posix_openpt failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    let master = unsafe { File::from_raw_fd(mfd) };
    if unsafe { grantpt(mfd) } != 0 || unsafe { unlockpt(mfd) } != 0 {
        return Err(format!(
            "grantpt/unlockpt failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    let mut name_buf = [0u8; 128];
    if unsafe { ptsname_r(mfd, name_buf.as_mut_ptr(), name_buf.len()) } != 0 {
        return Err(format!(
            "ptsname_r failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    let end = name_buf
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(name_buf.len());
    let path_str = std::str::from_utf8(&name_buf[..end]).map_err(|e| e.to_string())?;
    let mut tio = LinuxTermios {
        c_iflag: 0,
        c_oflag: 0,
        c_cflag: 0,
        c_lflag: 0,
        c_line: 0,
        c_cc: [0u8; 32],
        c_ispeed: 0,
        c_ospeed: 0,
    };
    let sfile = OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(O_NOCTTY_FLAG | O_NONBLOCK)
        .open(path_str)
        .map_err(|e| format!("open slave {path_str}: {e}"))?;
    let sfd = sfile.as_raw_fd();
    if unsafe { tcgetattr(sfd, &mut tio) } == 0 {
        unsafe {
            cfmakeraw(&mut tio);
            let _ = tcsetattr(sfd, 0, &tio);
        }
    }
    drop(sfile);
    Ok((master, PathBuf::from(path_str)))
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
    fn hw_bus_spec_matcher_accepts_multi_bus_and_rejects_traversal() {
        for ok_spec in [
            "hw:cdrom",
            "HW:SCSI",
            "hw:sr0",
            "hw:usb",
            "hw:usb:0483:f123",
            "hw:usb:009/002",
            "hw:serial",
            "hw:serial@9600",
            "hw:serial:ttyUSB0@115200",
            "hw:serial:ttyACM1",
            "hw:serial:pts/4@57600",
            "hw:gpio",
            "hw:gpio:0",
            "hw:gpio:gpiochip2",
            "hw:hidraw",
            "hw:hidraw:0",
            "hw:hidraw:hidraw3",
            "hw:pcm",
        ] {
            assert!(is_hw_bus_spec(ok_spec), "expected valid hw spec: {ok_spec}");
        }
        for bad_spec in [
            "src/lib.rs",
            "hw:",
            "hw:unknown",
            "hw:serial:../../etc/passwd",
            "hw:serial:/etc/shadow",
            "hw:serial:ttyUSB0@99999",
            "hw:usb:zzzz:1234",
            "hw:usb:1/2",
            "hw:gpio:../0",
            "hw:hidraw:999",
        ] {
            assert!(
                !is_hw_bus_spec(bad_spec),
                "expected invalid hw spec: {bad_spec}"
            );
        }

        let mock = MockPacketBus::new(r#"{"bus":"mock"}"#, |tx, _rx| match tx.first().copied() {
            Some(0x12) => Ok(b"MOCK_INQUIRY".to_vec()),
            other => Err(format!("unexpected opcode {other:?}")),
        });
        assert_eq!(mock.info().unwrap(), r#"{"bus":"mock"}"#);
        assert_eq!(
            mock.xfer(&[0x12, 0, 0, 0, 12, 0], 12).unwrap(),
            b"MOCK_INQUIRY"
        );
        let q_ms = mock.pcm_write(&vec![0u8; 17_640]).unwrap();
        assert_eq!(q_ms, 100);
        assert_eq!(mock.pcm_write(b"FLUSH").unwrap(), 0);
        assert!(mock.was_flushed());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn kernel_pty_serial_bus_roundtrips_framed_bytes_without_hupcl() {
        use std::io::Read;
        let (mut master, slave_path) = open_kernel_pty_pair().unwrap();
        let pts_rel = slave_path
            .strip_prefix("/dev/")
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let spec = format!("hw:serial:{pts_rel}@115200");
        assert!(is_hw_bus_spec(&spec));

        let responder = thread::spawn(move || {
            let mut buf = [0u8; 64];
            let deadline = Instant::now() + Duration::from_secs(2);
            let mut got = Vec::new();
            while Instant::now() < deadline {
                match master.read(&mut buf) {
                    Ok(n) if n > 0 => {
                        got.extend_from_slice(&buf[..n]);
                        if got.ends_with(b"\n") {
                            break;
                        }
                    }
                    _ => thread::sleep(Duration::from_millis(5)),
                }
            }
            assert_eq!(got, b"*IDN?\n");
            let _ = master.write_all(b"CRUCIBLE,SIM-OSC,V49\n");
            thread::sleep(Duration::from_millis(50));
        });

        let bus = open_linux_hw_bus(&spec);
        let info = bus.info().unwrap();
        assert!(info.contains("\"bus\":\"serial\""));
        let rx = bus.xfer(b"*IDN?\n", 128).unwrap();
        assert_eq!(rx, b"CRUCIBLE,SIM-OSC,V49\n");
        responder.join().unwrap();
    }
}
