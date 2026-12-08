//! Minimal Capability-Scoped Hardware Bus Floor (`askel:hw/bus@0.1.0`).
//!
//! Axiom 1 (`VISION.md`): native code owns only raw kernel bus transport (`SG_IO`, `usbfs`,
//! `termios` serial, `gpiochip` v2, `hidraw`, and bounded PCM drain) plus capability/taint
//! invariants. Device protocols (`SCSI/MMC`, `USB` vendor classes, `SCPI`/`NMEA` serial framing,
//! `GPIO` pin maps, `HID` usage pages, DSP, and UI rendering) live 100% inside signed `W^X`
//! `WASIp2` components.

#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports, unused_variables))]
use std::fs::{File, OpenOptions};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use askel_runtime::sandbox::HwBusCapability;
use serde_json::json;

use crate::hw_pcm::{detect_audio_sink_name, detect_audio_source_name, BoundedPcmAudio};
use crate::hw_spec::{
    detect_sysfs_bus_path, parse_hw_bus_spec, resolve_gpio_device_node, resolve_hidraw_device_node,
    resolve_i2c_device_node, resolve_serial_device_node, resolve_sg_device_node,
    resolve_spi_device_node, resolve_usb_device_node, ParsedBusSpec,
};
#[cfg(target_os = "linux")]
use crate::hw_spec::{baud_to_termios_const, O_NOCTTY_FLAG, O_NONBLOCK};
pub use crate::hw_spec::is_hw_bus_spec;
#[cfg(target_os = "linux")]
pub use crate::hw_spec::open_kernel_pty_pair;

#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;

const MAX_SG_TX_BYTES: usize = 64;
const MAX_BUS_TX_BYTES: usize = 4_096;
const MAX_PACKET_RX_BYTES: usize = 256 * 1024;
const PCM_BYTES_PER_SEC: u64 = 44_100 * 4;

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
}

enum BusKind {
    SgIo {
        bus_path: String,
    },
    Pcm,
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
    I2c { bus_idx: u32, addr: Option<u16> },
    Spi { bus_idx: u32, cs_idx: u32, speed_hz: u32, mode: u8, configured: AtomicBool },
}

/// Generic Linux raw kernel bus (`SG_IO`, `usbfs`, `termios` serial, `gpiochip` v2, `hidraw`) +
/// symmetric bounded PCM audio playback/capture handle (`0` device-specific protocols in host code).
pub struct LinuxRawPacketBus {
    spec: String,
    dev_path: Option<PathBuf>,
    audio_sink: String,
    audio_source: String,
    kind: BusKind,
    #[cfg(target_os = "linux")]
    dev_file: Mutex<Option<File>>,
    pcm: BoundedPcmAudio,
}

/// Open a capability-scoped hardware bus handle for `spec` (caller must enforce `Clean` taint).
pub fn open_linux_hw_bus(spec: &str) -> Arc<dyn HwBusCapability> {
    open_linux_hw_bus_with_origin(spec, false)
}

/// Open a capability-scoped hardware bus handle, recording whether `--hw <spec>` came directly
/// from an explicit human CLI flag (`explicit_cli_grant = true`).
pub fn open_linux_hw_bus_with_origin(
    spec: &str,
    explicit_cli_grant: bool,
) -> Arc<dyn HwBusCapability> {
    let parsed = parse_hw_bus_spec(spec).unwrap_or(ParsedBusSpec::SgIo { dev_hint: None });
    match parsed {
        ParsedBusSpec::Replay { path } => return crate::hw_trace::ReplayHwBus::open_or_error_bus(&path),
        ParsedBusSpec::Tty { cols, rows } => {
            return crate::hw_tty::LinuxTtySeatBus::open_shared_or_new(
                spec,
                cols,
                rows,
                explicit_cli_grant,
            );
        }
        ParsedBusSpec::Gui { display } => {
            return Arc::new(crate::hw_gui::LinuxGuiSeatBus::new(
                spec,
                display,
                explicit_cli_grant,
            ));
        }
        ParsedBusSpec::Hailo { model } => {
            return crate::hw_hailo::open_linux_hailo_bus(spec, model);
        }
        _ => {}
    }
    let mut pcm_rate = 44_100u32;
    let mut pcm_ch = 2u8;
    let (dev_path, kind) = match parsed {
        ParsedBusSpec::SgIo { dev_hint } => {
            let dp = resolve_sg_device_node(dev_hint.as_deref());
            let bp = dp
                .as_deref()
                .map(detect_sysfs_bus_path)
                .unwrap_or_else(|| "none".into());
            (dp, BusKind::SgIo { bus_path: bp })
        }
        ParsedBusSpec::Pcm { rate, channels } => {
            pcm_rate = rate;
            pcm_ch = channels;
            (None, BusKind::Pcm)
        }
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
        ParsedBusSpec::I2c { bus_idx, addr } => (resolve_i2c_device_node(bus_idx), BusKind::I2c { bus_idx, addr }),
        ParsedBusSpec::Spi { bus_idx, cs_idx, speed_hz, mode } => (
            resolve_spi_device_node(bus_idx, cs_idx),
            BusKind::Spi { bus_idx, cs_idx, speed_hz, mode, configured: AtomicBool::new(false) },
        ),
        ParsedBusSpec::Replay { .. }
        | ParsedBusSpec::Tty { .. }
        | ParsedBusSpec::Gui { .. }
        | ParsedBusSpec::Hailo { .. } => unreachable!(),
    };

    Arc::new(LinuxRawPacketBus {
        spec: spec.trim().to_string(),
        dev_path,
        audio_sink: detect_audio_sink_name(),
        audio_source: detect_audio_source_name(),
        kind,
        #[cfg(target_os = "linux")]
        dev_file: Mutex::new(None),
        pcm: BoundedPcmAudio::new(pcm_rate, pcm_ch),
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
    // Set CBAUD | CBAUDEX (0o010017) directly in LinuxTermios so Linux binaries never
    // bind to glibc 2.42's re-versioned `cfsetspeed@GLIBC_2.42` symbol.
    const CBAUD_MASK: u32 = 0o010017;
    let speed_c = baud_to_termios_const(baud);
    tio.c_cflag = ((tio.c_cflag & !(HUPCL | CBAUD_MASK)) | CREAD | CLOCAL) | (speed_c & CBAUD_MASK);
    tio.c_ispeed = speed_c;
    tio.c_ospeed = speed_c;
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
            0x03 => {
                let fd = self.open_cached_fd(true, false)?;
                crate::hw_bus_wire::xfer_usb_set_interface_fd(fd, claimed_mask, tx)
            }
            0x04 => {
                let fd = self.open_cached_fd(true, false)?;
                crate::hw_bus_wire::xfer_usb_iso_fd(fd, claimed_mask, tx, rx_len)
            }
            other => Err(format!(
                "UnsupportedUsbOp: 0x{other:02x} (expected 0x00 desc, 0x01 ctrl, 0x02 bulk, 0x03 setiface, 0x04 iso)"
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
                req[256..265].copy_from_slice(b"askel-hw\0");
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
                req[256..265].copy_from_slice(b"askel-hw\0");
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
            BusKind::Pcm => {
                let (rate, channels) = self.pcm.format_pair();
                json!({
                    "bus": "pcm",
                    "spec": self.spec,
                    "connected": self.audio_sink != "none" || self.audio_source != "none",
                    "device": "none",
                    "rate": rate,
                    "channels": channels,
                    "audio_sink": self.audio_sink,
                    "audio_source": self.audio_source,
                })
            }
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
            BusKind::I2c { bus_idx, addr } => json!({
                "bus": "i2c",
                "spec": self.spec,
                "connected": self.dev_path.is_some(),
                "device": dev_str,
                "bus_idx": bus_idx,
                "addr": addr.map(|a| format!("0x{a:02x}")).unwrap_or_else(|| "dynamic".into()),
            }),
            BusKind::Spi { bus_idx, cs_idx, speed_hz, mode, .. } => json!({
                "bus": "spi", "spec": self.spec, "connected": self.dev_path.is_some(),
                "device": dev_str, "bus_idx": bus_idx, "cs_idx": cs_idx,
                "speed_hz": speed_hz, "mode": mode,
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

        if matches!(self.kind, BusKind::Pcm) {
            return self
                .pcm
                .xfer_pcm(tx, rx_len, &self.audio_sink, &self.audio_source);
        }

        #[cfg(not(target_os = "linux"))]
        {
            let _ = tx;
            Err("UnsupportedPlatform: Linux hardware bus unavailable".into())
        }

        #[cfg(target_os = "linux")]
        match &self.kind {
            BusKind::SgIo { .. } => self.xfer_sg_io(tx, rx_len),
            BusKind::Pcm => unreachable!(),
            BusKind::Usb { claimed_mask, .. } => self.xfer_usb(claimed_mask, tx, rx_len),
            BusKind::Serial { baud, configured } => self.xfer_serial(*baud, configured, tx, rx_len),
            BusKind::Gpio => self.xfer_gpio(tx, rx_len),
            BusKind::HidRaw => self.xfer_hidraw(tx, rx_len),
            BusKind::I2c { addr, .. } => {
                let fd = self.open_cached_fd(true, false)?;
                crate::hw_bus_wire::xfer_i2c_fd(fd, *addr, tx, rx_len)
            }
            BusKind::Spi { speed_hz, mode, configured, .. } => {
                let fd = self.open_cached_fd(true, false)?;
                crate::hw_bus_wire::xfer_spi_fd(fd, *speed_hz, *mode, configured, tx, rx_len)
            }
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
            "hw:mic",
            "hw:pcm:16000:1",
            "hw:pcm:24000:1",
            "hw:audio:48000:2",
            "hw:i2c",
            "hw:i2c:0",
            "hw:i2c:1:0x76",
            "hw:i2c:i2c-0:48",
            "hw:spi",
            "hw:spi:0.0",
            "hw:spi:0.1@8000000",
            "hw:spi:1.0@10000000:mode3",
            "hw:spi:spidev0.0:4000000:0",
            "hw:usb-iso",
            "hw:usb-iso:0483:f123",
            "hw:usb-iso:001/004",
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
            "hw:i2c:0:0x01",
            "hw:i2c:0:0x7f",
            "hw:spi:0.0@50",
            "hw:spi:0.0@1000000:mode9",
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
        use std::io::{Read, Write};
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
            let _ = master.write_all(b"ASKEL,SIM-OSC,V49\n");
            thread::sleep(Duration::from_millis(50));
        });

        let bus = open_linux_hw_bus(&spec);
        let info = bus.info().unwrap();
        assert!(info.contains("\"bus\":\"serial\""));
        let rx = bus.xfer(b"*IDN?\n", 128).unwrap();
        assert_eq!(rx, b"ASKEL,SIM-OSC,V49\n");
        responder.join().unwrap();
    }
}
