// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Linux `i2c-dev` (`I2C_RDWR`), `spidev` (`SPI_IOC_MESSAGE`), and `usbfs` isochronous URB
//! (`USBDEVFS_SUBMITURB` / `USBDEVFS_REAPURBNDELAY`) wire transports plus passive `/sys/class`
//! I2C/SPI discovery helpers (`V64`).

use std::fs;
#[cfg(target_os = "linux")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(target_os = "linux")]
use std::sync::Mutex;
#[cfg(target_os = "linux")]
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
use crate::term_gfx::LinuxPollFd;

const MAX_I2C_BYTES: usize = 4_096;
#[cfg(target_os = "linux")]
const MAX_ISO_PACKET_SIZE: usize = 8_192;
#[cfg(target_os = "linux")]
const MAX_ISO_PACKETS: usize = 128;
#[cfg(target_os = "linux")]
const MAX_WIRE_BYTES: usize = 256 * 1024;

// Linux `<linux/i2c.h>` and `<linux/i2c-dev.h>`
pub const I2C_SLAVE: usize = 0x0703;
pub const I2C_RDWR: usize = 0x0707;
pub const I2C_M_RD: u16 = 0x0001;

// Linux `<linux/spi/spidev.h>` (64-bit Linux `_IOW` / `_IOR`)
pub const SPI_IOC_WR_MODE: usize = 0x4001_6B01;
pub const SPI_IOC_WR_BITS_PER_WORD: usize = 0x4001_6B03;
pub const SPI_IOC_WR_MAX_SPEED_HZ: usize = 0x4004_6B04;
pub const SPI_IOC_MESSAGE_1: usize = 0x4020_6B00;

// Linux `<linux/usbdevice_fs.h>` (64-bit Linux)
pub const USBDEVFS_SETINTERFACE: usize = 0x8008_5504;
pub const USBDEVFS_SUBMITURB: usize = 0x8038_550A;
pub const USBDEVFS_DISCARDURB: usize = 0x0000_550B;
pub const USBDEVFS_REAPURB: usize = 0x4008_550C;
pub const USBDEVFS_REAPURBNDELAY: usize = 0x4008_550D;
#[cfg(target_os = "linux")]
const USBDEVFS_CLAIMINTERFACE: usize = 0x8004_550F;
pub const USBDEVFS_URB_TYPE_ISO: u8 = 0;
pub const USBDEVFS_URB_ISO_ASAP: u32 = 0x0000_0002;

#[repr(C)]
pub struct I2cMsg {
    pub addr: u16,
    pub flags: u16,
    pub len: u16,
    pub _pad: u16,
    pub buf: *mut u8,
}

#[repr(C)]
pub struct I2cRdwrIoctlData {
    pub msgs: *mut I2cMsg,
    pub nmsgs: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SpiIocTransfer {
    pub tx_buf: u64,
    pub rx_buf: u64,
    pub len: u32,
    pub speed_hz: u32,
    pub delay_usecs: u16,
    pub bits_per_word: u8,
    pub cs_change: u8,
    pub tx_nbits: u8,
    pub rx_nbits: u8,
    pub word_delay_usecs: u8,
    pub pad: u8,
}

#[repr(C)]
pub struct UsbdevfsSetinterface {
    pub interface: u32,
    pub altsetting: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UsbdevfsIsoPacketDesc {
    pub length: u32,
    pub actual_length: u32,
    pub status: u32,
}

#[repr(C)]
pub struct UsbdevfsUrbHeader {
    pub urb_type: u8,
    pub endpoint: u8,
    pub _pad0: u16,
    pub status: i32,
    pub flags: u32,
    pub _pad1: u32,
    pub buffer: *mut core::ffi::c_void,
    pub buffer_length: i32,
    pub actual_length: i32,
    pub start_frame: i32,
    pub number_of_packets: i32,
    pub error_count: i32,
    pub signr: u32,
    pub usercontext: *mut core::ffi::c_void,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const _: () = {
    assert!(core::mem::size_of::<I2cMsg>() == 16);
    assert!(core::mem::offset_of!(I2cMsg, addr) == 0);
    assert!(core::mem::offset_of!(I2cMsg, flags) == 2);
    assert!(core::mem::offset_of!(I2cMsg, len) == 4);
    assert!(core::mem::offset_of!(I2cMsg, buf) == 8);

    assert!(core::mem::size_of::<I2cRdwrIoctlData>() == 16);
    assert!(core::mem::offset_of!(I2cRdwrIoctlData, msgs) == 0);
    assert!(core::mem::offset_of!(I2cRdwrIoctlData, nmsgs) == 8);

    assert!(core::mem::size_of::<SpiIocTransfer>() == 32);
    assert!(core::mem::offset_of!(SpiIocTransfer, tx_buf) == 0);
    assert!(core::mem::offset_of!(SpiIocTransfer, rx_buf) == 8);
    assert!(core::mem::offset_of!(SpiIocTransfer, len) == 16);
    assert!(core::mem::offset_of!(SpiIocTransfer, speed_hz) == 20);
    assert!(core::mem::offset_of!(SpiIocTransfer, delay_usecs) == 24);
    assert!(core::mem::offset_of!(SpiIocTransfer, bits_per_word) == 26);
    assert!(core::mem::offset_of!(SpiIocTransfer, cs_change) == 27);
    assert!(core::mem::offset_of!(SpiIocTransfer, word_delay_usecs) == 30);

    assert!(core::mem::size_of::<UsbdevfsSetinterface>() == 8);
    assert!(core::mem::size_of::<UsbdevfsIsoPacketDesc>() == 12);
    assert!(core::mem::offset_of!(UsbdevfsIsoPacketDesc, actual_length) == 4);
    assert!(core::mem::offset_of!(UsbdevfsIsoPacketDesc, status) == 8);

    assert!(core::mem::size_of::<UsbdevfsUrbHeader>() == 56);
    assert!(core::mem::offset_of!(UsbdevfsUrbHeader, endpoint) == 1);
    assert!(core::mem::offset_of!(UsbdevfsUrbHeader, status) == 4);
    assert!(core::mem::offset_of!(UsbdevfsUrbHeader, flags) == 8);
    assert!(core::mem::offset_of!(UsbdevfsUrbHeader, buffer) == 16);
    assert!(core::mem::offset_of!(UsbdevfsUrbHeader, buffer_length) == 24);
    assert!(core::mem::offset_of!(UsbdevfsUrbHeader, actual_length) == 28);
    assert!(core::mem::offset_of!(UsbdevfsUrbHeader, start_frame) == 32);
    assert!(core::mem::offset_of!(UsbdevfsUrbHeader, number_of_packets) == 36);
    assert!(core::mem::offset_of!(UsbdevfsUrbHeader, error_count) == 40);
    assert!(core::mem::offset_of!(UsbdevfsUrbHeader, signr) == 44);
    assert!(core::mem::offset_of!(UsbdevfsUrbHeader, usercontext) == 48);
};

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn ioctl(fd: i32, req: usize, ...) -> i32;
    fn read(fd: i32, buf: *mut core::ffi::c_void, count: usize) -> isize;
    fn write(fd: i32, buf: *const core::ffi::c_void, count: usize) -> isize;
    fn poll(fds: *mut LinuxPollFd, nfds: u64, timeout: i32) -> i32;
}

/// Resolve target 7-bit I2C address and write slice from `pinned_addr` + raw `tx`.
pub fn decode_i2c_request(
    pinned_addr: Option<u16>,
    tx: &[u8],
    rx_len: u32,
) -> Result<(u16, &[u8]), String> {
    let (addr, write_slice) = match pinned_addr {
        Some(a) => (a, tx),
        None => {
            if tx.is_empty() {
                return Err(
                    "InvalidI2cPacket: bus-wide hw:i2c:<bus> requires tx[0] = 7-bit target addr"
                        .into(),
                );
            }
            (tx[0] as u16, &tx[1..])
        }
    };
    if !(0x03..=0x77).contains(&addr) {
        return Err(format!(
            "InvalidI2cAddress: 0x{addr:02x} outside standard 7-bit range 0x03..=0x77"
        ));
    }
    if write_slice.is_empty() && rx_len == 0 {
        return Err("InvalidI2cPacket: empty write and rx_len=0".into());
    }
    if write_slice.len() > MAX_I2C_BYTES || (rx_len as usize) > MAX_I2C_BYTES {
        return Err(format!(
            "InvalidI2cLen: tx={} B rx_len={rx_len} (max {MAX_I2C_BYTES})",
            write_slice.len()
        ));
    }
    Ok((addr, write_slice))
}

#[cfg(target_os = "linux")]
pub(crate) fn xfer_i2c_fd(
    fd: i32,
    pinned_addr: Option<u16>,
    tx: &[u8],
    rx_len: u32,
) -> Result<Vec<u8>, String> {
    let (addr, write_slice) = decode_i2c_request(pinned_addr, tx, rx_len)?;
    let rx_cap = rx_len as usize;
    let mut tx_copy = write_slice.to_vec();
    let mut rx_buf = vec![0u8; rx_cap];

    let mut msgs = [
        I2cMsg {
            addr,
            flags: 0,
            len: 0,
            _pad: 0,
            buf: core::ptr::null_mut(),
        },
        I2cMsg {
            addr,
            flags: 0,
            len: 0,
            _pad: 0,
            buf: core::ptr::null_mut(),
        },
    ];
    let mut nmsgs = 0usize;
    if !tx_copy.is_empty() {
        msgs[nmsgs] = I2cMsg {
            addr,
            flags: 0,
            len: tx_copy.len() as u16,
            _pad: 0,
            buf: tx_copy.as_mut_ptr(),
        };
        nmsgs += 1;
    }
    if rx_cap > 0 {
        msgs[nmsgs] = I2cMsg {
            addr,
            flags: I2C_M_RD,
            len: rx_cap as u16,
            _pad: 0,
            buf: rx_buf.as_mut_ptr(),
        };
        nmsgs += 1;
    }

    let mut rdwr = I2cRdwrIoctlData {
        msgs: msgs.as_mut_ptr(),
        nmsgs: nmsgs as u32,
        _pad: 0,
    };
    let rc = unsafe { ioctl(fd, I2C_RDWR, &mut rdwr as *mut I2cRdwrIoctlData) };
    if rc >= 0 {
        return Ok(rx_buf);
    }

    let rdwr_err = std::io::Error::last_os_error();
    // Fallback for SMBus-only controllers that reject `I2C_RDWR` with `EOPNOTSUPP`/`ENOTTY`.
    if matches!(rdwr_err.raw_os_error(), Some(25 | 95)) {
        if unsafe { ioctl(fd, I2C_SLAVE, addr as usize) } < 0 {
            return Err(format!(
                "I2cSlaveSelectFault(0x{addr:02x}): {}",
                std::io::Error::last_os_error()
            ));
        }
        if !tx_copy.is_empty() {
            let nw = unsafe {
                write(
                    fd,
                    tx_copy.as_ptr() as *const core::ffi::c_void,
                    tx_copy.len(),
                )
            };
            if nw != tx_copy.len() as isize {
                return Err(format!(
                    "I2cWriteFault(0x{addr:02x}): {}",
                    std::io::Error::last_os_error()
                ));
            }
        }
        if rx_cap > 0 {
            let nr = unsafe {
                read(
                    fd,
                    rx_buf.as_mut_ptr() as *mut core::ffi::c_void,
                    rx_buf.len(),
                )
            };
            if nr < 0 {
                return Err(format!(
                    "I2cReadFault(0x{addr:02x}): {}",
                    std::io::Error::last_os_error()
                ));
            }
            rx_buf.truncate(nr as usize);
        }
        return Ok(rx_buf);
    }

    Err(format!("I2cRdwrFault(0x{addr:02x}): {rdwr_err}"))
}

#[cfg(target_os = "linux")]
pub(crate) fn xfer_spi_fd(
    fd: i32,
    speed_hz: u32,
    mode: u8,
    configured: &AtomicBool,
    tx: &[u8],
    rx_len: u32,
) -> Result<Vec<u8>, String> {
    let rx_cap = rx_len as usize;
    if (tx.is_empty() && rx_cap == 0) || tx.len() > MAX_WIRE_BYTES || rx_cap > MAX_WIRE_BYTES {
        return Err(format!(
            "InvalidSpiPacket: tx={} B rx_len={rx_len}",
            tx.len()
        ));
    }
    if !configured.load(Ordering::Acquire) {
        let mut m = mode;
        let mut bpw: u8 = 8;
        let mut spd = speed_hz;
        if unsafe { ioctl(fd, SPI_IOC_WR_MODE, &mut m as *mut u8) } < 0 {
            return Err(format!(
                "SpiModeFault(mode={mode}): {}",
                std::io::Error::last_os_error()
            ));
        }
        let _ = unsafe { ioctl(fd, SPI_IOC_WR_BITS_PER_WORD, &mut bpw as *mut u8) };
        if unsafe { ioctl(fd, SPI_IOC_WR_MAX_SPEED_HZ, &mut spd as *mut u32) } < 0 {
            return Err(format!(
                "SpiSpeedFault({speed_hz} Hz): {}",
                std::io::Error::last_os_error()
            ));
        }
        configured.store(true, Ordering::Release);
    }

    let xfer_len = tx.len().max(rx_cap);
    let mut padded_tx = Vec::new();
    let tx_ptr = if tx.is_empty() {
        0u64
    } else if tx.len() == xfer_len {
        tx.as_ptr() as usize as u64
    } else {
        padded_tx.resize(xfer_len, 0u8);
        padded_tx[..tx.len()].copy_from_slice(tx);
        padded_tx.as_ptr() as usize as u64
    };
    let mut rx_buf = if rx_cap > 0 {
        vec![0u8; xfer_len]
    } else {
        Vec::new()
    };
    let rx_ptr = if rx_cap > 0 {
        rx_buf.as_mut_ptr() as usize as u64
    } else {
        0u64
    };

    let mut tr = SpiIocTransfer {
        tx_buf: tx_ptr,
        rx_buf: rx_ptr,
        len: xfer_len as u32,
        speed_hz,
        delay_usecs: 0,
        bits_per_word: 8,
        cs_change: 0,
        tx_nbits: 0,
        rx_nbits: 0,
        word_delay_usecs: 0,
        pad: 0,
    };
    let rc = unsafe { ioctl(fd, SPI_IOC_MESSAGE_1, &mut tr as *mut SpiIocTransfer) };
    if rc < 0 {
        return Err(format!(
            "SpiTransferFault: {}",
            std::io::Error::last_os_error()
        ));
    }
    rx_buf.truncate(rx_cap);
    Ok(rx_buf)
}

#[cfg(target_os = "linux")]
pub(crate) fn xfer_usb_set_interface_fd(
    fd: i32,
    claimed_mask: &Mutex<u32>,
    tx: &[u8],
) -> Result<Vec<u8>, String> {
    if tx.len() < 3 {
        return Err(
            "InvalidUsbSetInterface: expected [0x03, interface_u8, alt_setting_u8]".into(),
        );
    }
    let iface = tx[1] as u32;
    let alt = tx[2] as u32;
    if iface < 32 {
        let mut mask = claimed_mask.lock().map_err(|_| "usb claim lock poisoned")?;
        let bit = 1u32 << iface;
        if (*mask & bit) == 0 {
            let mut if_num = iface;
            let _ = unsafe { ioctl(fd, USBDEVFS_CLAIMINTERFACE, &mut if_num as *mut u32) };
            *mask |= bit;
        }
    }
    let mut req = UsbdevfsSetinterface {
        interface: iface,
        altsetting: alt,
    };
    let rc = unsafe {
        ioctl(
            fd,
            USBDEVFS_SETINTERFACE,
            &mut req as *mut UsbdevfsSetinterface,
        )
    };
    if rc < 0 {
        return Err(format!(
            "UsbSetInterfaceFault(iface={iface}, alt={alt}): {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(0u32.to_le_bytes().to_vec())
}

#[cfg(target_os = "linux")]
pub(crate) fn xfer_usb_iso_fd(
    fd: i32,
    claimed_mask: &Mutex<u32>,
    tx: &[u8],
    rx_len: u32,
) -> Result<Vec<u8>, String> {
    if tx.len() < 6 {
        return Err(
            "InvalidUsbIsoPacket: expected >= 6 bytes [0x04, ep, pkt_sz_le16, num_pkts_le16, ...]"
                .into(),
        );
    }
    let ep = tx[1];
    let pkt_size = u16::from_le_bytes([tx[2], tx[3]]) as usize;
    let num_pkts = u16::from_le_bytes([tx[4], tx[5]]) as usize;
    if pkt_size == 0 || pkt_size > MAX_ISO_PACKET_SIZE || num_pkts == 0 || num_pkts > MAX_ISO_PACKETS
    {
        return Err(format!(
            "InvalidUsbIsoGeometry: pkt_size={pkt_size} num_pkts={num_pkts}"
        ));
    }
    let total_bytes = pkt_size.saturating_mul(num_pkts);
    if total_bytes > MAX_WIRE_BYTES {
        return Err(format!(
            "InvalidUsbIsoTotalBytes: {total_bytes} > {MAX_WIRE_BYTES}"
        ));
    }
    let is_in = (ep & 0x80) != 0;
    if !is_in && tx.len() - 6 > total_bytes {
        return Err(format!(
            "InvalidUsbIsoOutPayload: {} B > {} B URB capacity",
            tx.len() - 6,
            total_bytes
        ));
    }

    {
        let mut mask = claimed_mask.lock().map_err(|_| "usb claim lock poisoned")?;
        if *mask == 0 {
            let mut iface: u32 = 0;
            let _ = unsafe { ioctl(fd, USBDEVFS_CLAIMINTERFACE, &mut iface as *mut u32) };
            *mask |= 1;
        }
    }

    let mut data_buf = vec![0u8; total_bytes];
    if !is_in && tx.len() > 6 {
        let payload = &tx[6..];
        data_buf[..payload.len()].copy_from_slice(payload);
    }

    let urb_bytes = core::mem::size_of::<UsbdevfsUrbHeader>()
        + num_pkts * core::mem::size_of::<UsbdevfsIsoPacketDesc>();
    let mut urb_words = vec![0u64; urb_bytes.div_ceil(8)];
    let urb_ptr = urb_words.as_mut_ptr() as *mut UsbdevfsUrbHeader;
    let desc_ptr = unsafe {
        (urb_ptr as *mut u8).add(core::mem::size_of::<UsbdevfsUrbHeader>())
            as *mut UsbdevfsIsoPacketDesc
    };
    unsafe {
        core::ptr::write(
            urb_ptr,
            UsbdevfsUrbHeader {
                urb_type: USBDEVFS_URB_TYPE_ISO,
                endpoint: ep,
                _pad0: 0,
                status: 0,
                flags: USBDEVFS_URB_ISO_ASAP,
                _pad1: 0,
                buffer: data_buf.as_mut_ptr() as *mut core::ffi::c_void,
                buffer_length: total_bytes as i32,
                actual_length: 0,
                start_frame: 0,
                number_of_packets: num_pkts as i32,
                error_count: 0,
                signr: 0,
                usercontext: urb_ptr as *mut core::ffi::c_void,
            },
        );
        for i in 0..num_pkts {
            core::ptr::write(
                desc_ptr.add(i),
                UsbdevfsIsoPacketDesc {
                    length: pkt_size as u32,
                    actual_length: 0,
                    status: 0,
                },
            );
        }
    }

    if unsafe { ioctl(fd, USBDEVFS_SUBMITURB, urb_ptr) } < 0 {
        return Err(format!(
            "UsbIsoSubmitFault(ep=0x{ep:02x}): {}",
            std::io::Error::last_os_error()
        ));
    }

    const POLLIN_OUT: i16 = 0x0001 | 0x0004;
    let deadline = Instant::now() + Duration::from_millis(2_000);
    let mut reaped = false;
    while Instant::now() < deadline {
        let mut reaped_ptr: *mut core::ffi::c_void = core::ptr::null_mut();
        let rrc = unsafe {
            ioctl(
                fd,
                USBDEVFS_REAPURBNDELAY,
                &mut reaped_ptr as *mut *mut core::ffi::c_void,
            )
        };
        if rrc == 0 && reaped_ptr == (urb_ptr as *mut core::ffi::c_void) {
            reaped = true;
            break;
        }
        let mut pfd = LinuxPollFd {
            fd,
            events: POLLIN_OUT,
            revents: 0,
        };
        let _ = unsafe { poll(&mut pfd as *mut LinuxPollFd, 1, 25) };
    }

    if !reaped {
        let _ = unsafe { ioctl(fd, USBDEVFS_DISCARDURB, urb_ptr) };
        let mut reaped_ptr: *mut core::ffi::c_void = core::ptr::null_mut();
        let _ = unsafe {
            ioctl(
                fd,
                USBDEVFS_REAPURB,
                &mut reaped_ptr as *mut *mut core::ffi::c_void,
            )
        };
        return Err(format!(
            "UsbIsoTimeout(ep=0x{ep:02x}): URB reaped after discard"
        ));
    }

    let urb_status = unsafe { (*urb_ptr).status };
    if urb_status != 0 {
        return Err(format!(
            "UsbIsoCompletionFault(ep=0x{ep:02x}): urb.status={urb_status}"
        ));
    }

    if is_in {
        let cap = (rx_len as usize).min(total_bytes);
        let mut out = Vec::with_capacity(cap);
        for i in 0..num_pkts {
            let desc = unsafe { *desc_ptr.add(i) };
            if desc.status == 0 && desc.actual_length > 0 {
                let take = (desc.actual_length as usize).min(pkt_size);
                let start = i * pkt_size;
                out.extend_from_slice(&data_buf[start..start + take]);
                if out.len() >= cap {
                    out.truncate(cap);
                    break;
                }
            }
        }
        Ok(out)
    } else {
        let mut sent = 0u32;
        for i in 0..num_pkts {
            let desc = unsafe { *desc_ptr.add(i) };
            if desc.status == 0 {
                sent = sent.saturating_add(desc.actual_length);
            }
        }
        if sent == 0 {
            sent = unsafe { (*urb_ptr).actual_length.max(0) as u32 };
        }
        Ok(sent.to_le_bytes().to_vec())
    }
}

fn sorted_sys_names(dir: &str, prefix: &str) -> Vec<String> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut v: Vec<String> = rd
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with(prefix))
        .collect();
    v.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    v
}

/// Passive `/sys/class/i2c-dev` + `/sys/class/spidev` summary (`0` `/dev/*` opens).
pub(crate) fn append_i2c_spi_passive_buses(buses: &mut Vec<String>) {
    let i2c = sorted_sys_names("/sys/class/i2c-dev", "i2c-");
    if !i2c.is_empty() {
        let preview: Vec<&str> = i2c.iter().take(3).map(String::as_str).collect();
        if i2c.len() > 3 {
            buses.push(format!(
                "i2c(hw:i2c {},+{} more)",
                preview.join(","),
                i2c.len() - 3
            ));
        } else {
            buses.push(format!("i2c(hw:i2c {})", preview.join(",")));
        }
    }
    let spi = sorted_sys_names("/sys/class/spidev", "spidev");
    if !spi.is_empty() {
        let preview: Vec<&str> = spi.iter().take(3).map(String::as_str).collect();
        buses.push(format!("spi(hw:spi {})", preview.join(",")));
    }
}

/// Detailed passive `/sys/class/i2c-dev`, `/sys/class/spidev`, and `hw:usb-iso` rows for `askel hw`.
pub(crate) fn append_i2c_spi_scan_lines(out: &mut String) {
    out.push_str(&format!(
        "  {:<26} Linux usbfs isochronous URB streaming (op 0x03 altsetting + 0x04 ISO URB)\n",
        "hw:usb-iso:<vid>:<pid>"
    ));
    let i2c = sorted_sys_names("/sys/class/i2c-dev", "i2c-");
    if i2c.is_empty() {
        out.push_str(&format!(
            "  {:<26} 0 i2c-dev controllers detected in /sys/class/i2c-dev\n",
            "hw:i2c:<bus>:<addr>"
        ));
    } else {
        for dev in i2c.iter().take(4) {
            let idx = dev.trim_start_matches("i2c-");
            let adapter = fs::read_to_string(format!("/sys/class/i2c-dev/{dev}/name"))
                .ok()
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| "I2C adapter".into());
            out.push_str(&format!(
                "  {:<26} {dev} I2C_RDWR controller ({adapter})\n",
                format!("hw:i2c:{idx}:<0x03..0x77>")
            ));
        }
        if i2c.len() > 4 {
            out.push_str(&format!(
                "  {:<26} +{} additional /sys/class/i2c-dev buses\n",
                "hw:i2c:<bus>:<addr>",
                i2c.len() - 4
            ));
        }
    }

    let spi = sorted_sys_names("/sys/class/spidev", "spidev");
    if spi.is_empty() {
        out.push_str(&format!(
            "  {:<26} 0 spidev controllers detected in /sys/class/spidev\n",
            "hw:spi:<bus>.<cs>@1000000"
        ));
    } else {
        for dev in spi.iter().take(4) {
            let bc = dev.trim_start_matches("spidev");
            out.push_str(&format!(
                "  {:<26} Full-duplex SPI_IOC_MESSAGE controller ({dev})\n",
                format!("hw:spi:{bc}@1000000")
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw_bus::MockPacketBus;
    use crate::hw_trace::{RecordingHwBus, ReplayHwBus};
    use askel_runtime::sandbox::HwBusCapability;
    use std::sync::Arc;

    #[test]
    fn hw_i2c_spi_usb_iso_decode_and_deterministic_replay() {
        assert_eq!(
            decode_i2c_request(Some(0x76), &[0xD0], 1).unwrap(),
            (0x76, &[0xD0][..])
        );
        assert_eq!(
            decode_i2c_request(None, &[0x48, 0x00], 2).unwrap(),
            (0x48, &[0x00][..])
        );
        assert!(decode_i2c_request(Some(0x01), &[0x00], 1).is_err());
        assert!(decode_i2c_request(None, &[], 1).is_err());

        let mock = Arc::new(MockPacketBus::new(
            r#"{"bus":"i2c","addr":"0x76"}"#,
            |tx, rx_len| match (tx, rx_len) {
                // BME280 chip-id register 0xD0 -> 0x60
                ([0xD0], 1) => Ok(vec![0x60]),
                // SPI JEDEC ID 0x9F -> EF 40 18
                ([0x9F, 0x00, 0x00, 0x00], 4) => Ok(vec![0x00, 0xEF, 0x40, 0x18]),
                // USB ISO IN ep 0x81, pkt_size=4, num_pkts=2 -> 8 bytes
                ([0x04, 0x81, 0x04, 0x00, 0x02, 0x00], 8) => {
                    Ok(vec![0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88])
                }
                other => Err(format!("unexpected wire op: {other:?}")),
            },
        ));
        let trace_path = std::env::temp_dir().join(format!(
            "askel-v64-wire-{}.hwjsonl",
            std::process::id()
        ));
        let rec = RecordingHwBus::wrap(mock, trace_path.clone()).unwrap();
        assert_eq!(rec.xfer(&[0xD0], 1).unwrap(), vec![0x60]);
        assert_eq!(
            rec.xfer(&[0x9F, 0x00, 0x00, 0x00], 4).unwrap(),
            vec![0x00, 0xEF, 0x40, 0x18]
        );
        assert_eq!(
            rec.xfer(&[0x04, 0x81, 0x04, 0x00, 0x02, 0x00], 8).unwrap(),
            vec![0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]
        );
        drop(rec);

        let rep = ReplayHwBus::from_file(&trace_path).unwrap();
        assert_eq!(rep.xfer(&[0xD0], 1).unwrap(), vec![0x60]);
        assert_eq!(
            rep.xfer(&[0x9F, 0x00, 0x00, 0x00], 4).unwrap(),
            vec![0x00, 0xEF, 0x40, 0x18]
        );
        assert_eq!(
            rep.xfer(&[0x04, 0x81, 0x04, 0x00, 0x02, 0x00], 8).unwrap(),
            vec![0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]
        );
        let _ = fs::remove_file(&trace_path);

        let scan = crate::hw_setting::build_detailed_hw_scan_report(None);
        assert!(scan.contains("hw:usb-iso:<vid>:<pid>"), "{scan}");
        assert!(scan.contains("i2c"), "{scan}");
    }
}
