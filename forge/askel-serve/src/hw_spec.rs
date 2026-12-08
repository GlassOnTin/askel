//! Hardware bus target specifier parser (`hw:*`), sysfs/device node resolvers, and isolated
//! kernel PTY helper for [`crate::hw_bus`].

#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports, unused_variables))]
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};

#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;

#[cfg(target_os = "linux")]
use crate::line_editor::LinuxTermios;

#[cfg(target_os = "linux")]
pub(crate) const O_RDWR_FLAG: i32 = 0o2;
#[cfg(target_os = "linux")]
pub(crate) const O_NOCTTY_FLAG: i32 = 0o400;
#[cfg(target_os = "linux")]
pub(crate) const O_NONBLOCK: i32 = 0o4000;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn pread(fd: i32, buf: *mut core::ffi::c_void, count: usize, offset: i64) -> isize;
    fn tcgetattr(fd: i32, termios_p: *mut LinuxTermios) -> i32;
    fn tcsetattr(fd: i32, optional_actions: i32, termios_p: *const LinuxTermios) -> i32;
    fn cfmakeraw(termios_p: *mut LinuxTermios);
    fn posix_openpt(flags: i32) -> i32;
    fn grantpt(fd: i32) -> i32;
    fn unlockpt(fd: i32) -> i32;
    fn ptsname_r(fd: i32, buf: *mut u8, buflen: usize) -> i32;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ParsedBusSpec {
    SgIo { dev_hint: Option<String> },
    Pcm { rate: u32, channels: u8 },
    Usb { selector: Option<String> },
    Serial { dev_hint: Option<String>, baud: u32 },
    Gpio { chip_idx: u32 },
    HidRaw { dev_idx: Option<u32> },
    I2c { bus_idx: u32, addr: Option<u16> },
    Spi {
        bus_idx: u32,
        cs_idx: u32,
        speed_hz: u32,
        mode: u8,
    },
    Tty { cols: u16, rows: u16 },
    Gui { display: Option<String> },
    Hailo { model: Option<String> },
    Replay { path: PathBuf },
}

fn parse_i2c_addr7(raw: &str) -> Option<u16> {
    let hex = raw.strip_prefix("0x").unwrap_or(raw);
    if hex.is_empty() || hex.len() > 2 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let addr = u16::from_str_radix(hex, 16).ok()?;
    (0x03..=0x77).contains(&addr).then_some(addr)
}

fn parse_spi_spec_rest(rest: &str) -> Option<ParsedBusSpec> {
    let (dev_part, cfg_opt) = if let Some((d, c)) = rest.split_once('@') {
        (d, Some(c))
    } else if let Some((d, c)) = rest.split_once(':') {
        (d, Some(c))
    } else {
        (rest, None)
    };
    let dev_clean = dev_part.strip_prefix("spidev").unwrap_or(dev_part);
    let (bus_s, cs_s) = dev_clean.split_once('.')?;
    if !is_digits(bus_s, 2) || !is_digits(cs_s, 2) {
        return None;
    }
    let bus_idx: u32 = bus_s.parse().ok()?;
    let cs_idx: u32 = cs_s.parse().ok()?;
    let (speed_hz, mode) = match cfg_opt {
        None => (1_000_000u32, 0u8),
        Some(cfg) => {
            let (spd_s, mode_v) = match cfg.split_once(':') {
                Some((s, m_raw)) => {
                    let m_clean = m_raw.strip_prefix("mode").unwrap_or(m_raw);
                    let m: u8 = m_clean.parse().ok()?;
                    if m > 3 {
                        return None;
                    }
                    (s, m)
                }
                None => (cfg, 0u8),
            };
            let spd: u32 = spd_s.parse().ok()?;
            if !(1_000..=125_000_000).contains(&spd) {
                return None;
            }
            (spd, mode_v)
        }
    };
    Some(ParsedBusSpec::Spi {
        bus_idx,
        cs_idx,
        speed_hz,
        mode,
    })
}

fn is_hex4(s: &str) -> bool {
    s.len() == 4 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_digits(s: &str, max_len: usize) -> bool {
    !s.is_empty() && s.len() <= max_len && s.bytes().all(|b| b.is_ascii_digit())
}

pub(crate) fn is_supported_pcm_rate(rate: u32) -> bool {
    matches!(rate, 8_000 | 16_000 | 22_050 | 24_000 | 44_100 | 48_000)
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
pub(crate) fn baud_to_termios_const(baud: u32) -> u32 {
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

pub(crate) fn parse_hw_bus_spec(spec: &str) -> Option<ParsedBusSpec> {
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
        "pcm" | "audio" => {
            return Some(ParsedBusSpec::Pcm {
                rate: 44_100,
                channels: 2,
            })
        }
        "mic" => {
            return Some(ParsedBusSpec::Pcm {
                rate: 16_000,
                channels: 1,
            })
        }
        "usb" | "usb-iso" => return Some(ParsedBusSpec::Usb { selector: None }),
        "i2c" => {
            return Some(ParsedBusSpec::I2c {
                bus_idx: 0,
                addr: None,
            })
        }
        "spi" => {
            return Some(ParsedBusSpec::Spi {
                bus_idx: 0,
                cs_idx: 0,
                speed_hz: 1_000_000,
                mode: 0,
            })
        }
        "serial" => {
            return Some(ParsedBusSpec::Serial {
                dev_hint: None,
                baud: 115_200,
            })
        }
        "gpio" => return Some(ParsedBusSpec::Gpio { chip_idx: 0 }),
        "hidraw" => return Some(ParsedBusSpec::HidRaw { dev_idx: None }),
        "tty" | "pty" => {
            return Some(ParsedBusSpec::Tty {
                cols: 100,
                rows: 30,
            })
        }
        "gui" | "cua" | "desktop" | "x11" => return Some(ParsedBusSpec::Gui { display: None }),
        "hailo" | "npu" => return Some(ParsedBusSpec::Hailo { model: None }),
        _ => {}
    }
    if let Some(rest) = lower
        .strip_prefix("pcm:")
        .or_else(|| lower.strip_prefix("mic:"))
        .or_else(|| lower.strip_prefix("audio:"))
    {
        let default_ch = if lower.starts_with("mic:") { 1u8 } else { 2u8 };
        let (rate_s, ch) = match rest.split_once(':') {
            Some((r, c)) => {
                let ch_v: u8 = c.parse().ok()?;
                if ch_v != 1 && ch_v != 2 {
                    return None;
                }
                (r, ch_v)
            }
            None => (rest, default_ch),
        };
        let rate: u32 = rate_s.parse().ok()?;
        if !is_supported_pcm_rate(rate) {
            return None;
        }
        return Some(ParsedBusSpec::Pcm { rate, channels: ch });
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
    if let Some(rest) = lower
        .strip_prefix("usb:")
        .or_else(|| lower.strip_prefix("usb-iso:"))
    {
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
    if let Some(rest_orig) = body.get(7..).filter(|_| lower.starts_with("serial:")) {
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
    if let Some(rest) = lower.strip_prefix("i2c:") {
        let (bus_raw, addr) = match rest.split_once(':') {
            Some((b, a)) => (b, Some(parse_i2c_addr7(a)?)),
            None => (rest, None),
        };
        let bus_s = bus_raw.strip_prefix("i2c-").unwrap_or(bus_raw);
        if is_digits(bus_s, 2) {
            return Some(ParsedBusSpec::I2c {
                bus_idx: bus_s.parse().ok()?,
                addr,
            });
        }
        return None;
    }
    if let Some(rest) = lower.strip_prefix("spi:") {
        return parse_spi_spec_rest(rest);
    }
    if let Some(rest) = lower
        .strip_prefix("tty:")
        .or_else(|| lower.strip_prefix("pty:"))
    {
        let (c_s, r_s) = rest.split_once('x')?;
        if is_digits(c_s, 3) && is_digits(r_s, 3) {
            let cols: u16 = c_s.parse().ok()?;
            let rows: u16 = r_s.parse().ok()?;
            if (20..=240).contains(&cols) && (6..=120).contains(&rows) {
                return Some(ParsedBusSpec::Tty { cols, rows });
            }
        }
        return None;
    }
    if let Some(rest) = lower
        .strip_prefix("gui:")
        .or_else(|| lower.strip_prefix("cua:"))
        .or_else(|| lower.strip_prefix("desktop:"))
        .or_else(|| lower.strip_prefix("x11:"))
    {
        let clean = rest.strip_prefix(':').unwrap_or(rest);
        let (d_num, scr_opt) = match clean.split_once('.') {
            Some((d, s)) => (d, Some(s)),
            None => (clean, None),
        };
        if is_digits(d_num, 4) && scr_opt.map_or(true, |s| is_digits(s, 2)) {
            let disp = match scr_opt {
                Some(s) => format!(":{d_num}.{s}"),
                None => format!(":{d_num}"),
            };
            return Some(ParsedBusSpec::Gui {
                display: Some(disp),
            });
        }
        return None;
    }
    if let Some(rest_orig) = body
        .get(6..)
        .filter(|_| lower.starts_with("hailo:"))
        .or_else(|| body.get(4..).filter(|_| lower.starts_with("npu:")))
    {
        if rest_orig == "0" {
            return Some(ParsedBusSpec::Hailo { model: None });
        }
        if crate::hw_hailo::is_valid_hailo_model_token(rest_orig) {
            return Some(ParsedBusSpec::Hailo {
                model: Some(rest_orig.to_string()),
            });
        }
        return None;
    }
    if let Some(rest_orig) = body.get(7..).filter(|_| lower.starts_with("replay:")) {
        if !rest_orig.is_empty() {
            return Some(ParsedBusSpec::Replay {
                path: PathBuf::from(rest_orig),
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

pub(crate) fn resolve_sg_device_node(dev_hint: Option<&str>) -> Option<PathBuf> {
    if let Ok(env_dev) = crate::askel_env("HW_BUS_DEV") {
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

pub(crate) fn resolve_usb_device_node(
    selector: Option<&str>,
) -> (Option<PathBuf>, Option<(u16, u16, u16)>) {
    if let Ok(env_dev) = crate::askel_env("HW_USB_DEV") {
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

pub(crate) fn resolve_serial_device_node(dev_hint: Option<&str>) -> Option<PathBuf> {
    if let Ok(env_dev) = crate::askel_env("HW_SERIAL_DEV") {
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

pub(crate) fn resolve_gpio_device_node(chip_idx: u32) -> Option<PathBuf> {
    if let Ok(env_dev) = crate::askel_env("HW_GPIO_DEV") {
        let p = PathBuf::from(env_dev.trim());
        if p.exists() {
            return Some(p);
        }
    }
    let p = PathBuf::from(format!("/dev/gpiochip{chip_idx}"));
    p.exists().then_some(p)
}

pub(crate) fn resolve_hidraw_device_node(dev_idx: Option<u32>) -> Option<PathBuf> {
    if let Ok(env_dev) = crate::askel_env("HW_HID_DEV") {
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

pub(crate) fn resolve_i2c_device_node(bus_idx: u32) -> Option<PathBuf> {
    if let Ok(env_dev) = crate::askel_env("HW_I2C_DEV") {
        let p = PathBuf::from(env_dev.trim());
        if p.exists() {
            return Some(p);
        }
    }
    let p = PathBuf::from(format!("/dev/i2c-{bus_idx}"));
    p.exists().then_some(p)
}

pub(crate) fn resolve_spi_device_node(bus_idx: u32, cs_idx: u32) -> Option<PathBuf> {
    if let Ok(env_dev) = crate::askel_env("HW_SPI_DEV") {
        let p = PathBuf::from(env_dev.trim());
        if p.exists() {
            return Some(p);
        }
    }
    let p = PathBuf::from(format!("/dev/spidev{bus_idx}.{cs_idx}"));
    p.exists().then_some(p)
}

pub(crate) fn detect_sysfs_bus_path(dev_path: &Path) -> String {
    let name = dev_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("sr0");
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
