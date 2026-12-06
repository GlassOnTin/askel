//! Symmetric bounded PCM audio playback (`pcm_write`) and capability-gated capture (`xfer` on
//! `hw:pcm` / `hw:mic`) for [`crate::hw_bus`] (`V54`).
//!
//! Security & privacy invariants:
//! - Audio capture NEVER starts when a bus handle is merely constructed; it starts ONLY when an
//!   explicitly attached `hw:pcm*` / `hw:mic` guest invokes `xfer` opcode `0x01` (`pcm_read`) or
//!   `0x03` (`mode = 1`).
//! - Stopping capture (`[0x03, 0]`) or dropping [`BoundedPcmAudio`] immediately terminates and
//!   reaps the capture child process (`parec` / `arecord`), releasing the OS microphone handle.
//! - Setting `CRUCIBLE_HW_PCM_CAPTURE_FILE` feeds deterministic `s16le` PCM (or `.wav`) bytes in
//!   headless/CI environments without touching any physical microphone.

use std::collections::VecDeque;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::json;

use crate::hw_spec::is_supported_pcm_rate;

pub(crate) const PCM_RING_CAP_BYTES: usize = 256 * 1024;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn getuid() -> u32;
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

pub(crate) fn detect_audio_sink_name() -> String {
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

pub(crate) fn detect_audio_source_name() -> String {
    if let Ok(p) = std::env::var("CRUCIBLE_HW_PCM_CAPTURE_FILE") {
        if !p.trim().is_empty() {
            return "file-fixture".into();
        }
    }
    let mut wp = Command::new("wpctl");
    wp.args(["inspect", "@DEFAULT_AUDIO_SOURCE@"]);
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
    if Path::new("/usr/bin/parec").is_file() {
        "PipeWire/PulseAudio".into()
    } else if Path::new("/usr/bin/arecord").is_file() {
        "ALSA".into()
    } else {
        "none".into()
    }
}

#[derive(Clone, Copy)]
struct PcmFormat {
    rate: u32,
    channels: u8,
}

impl PcmFormat {
    fn frame_bytes(self) -> usize {
        (self.channels as usize) * 2
    }

    fn bytes_per_sec(self) -> u64 {
        (self.rate as u64) * (self.channels as u64) * 2
    }
}

struct PcmTxState {
    ring: VecDeque<u8>,
    fmt: PcmFormat,
    flush_gen: u64,
    stop: bool,
}

struct PcmRxState {
    ring: VecDeque<u8>,
    fmt: PcmFormat,
    capturing: bool,
    eof: bool,
    stop: bool,
}

pub(crate) struct BoundedPcmAudio {
    tx: Arc<(Mutex<PcmTxState>, Condvar)>,
    tx_worker: Mutex<Option<JoinHandle<()>>>,
    rx: Arc<(Mutex<PcmRxState>, Condvar)>,
    rx_worker: Mutex<Option<JoinHandle<()>>>,
}

impl BoundedPcmAudio {
    pub(crate) fn new(rate: u32, channels: u8) -> Self {
        let fmt = PcmFormat { rate, channels };
        Self {
            tx: Arc::new((
                Mutex::new(PcmTxState {
                    ring: VecDeque::with_capacity(65_536),
                    fmt,
                    flush_gen: 0,
                    stop: false,
                }),
                Condvar::new(),
            )),
            tx_worker: Mutex::new(None),
            rx: Arc::new((
                Mutex::new(PcmRxState {
                    ring: VecDeque::with_capacity(65_536),
                    fmt,
                    capturing: false,
                    eof: false,
                    stop: false,
                }),
                Condvar::new(),
            )),
            rx_worker: Mutex::new(None),
        }
    }

    pub(crate) fn format_pair(&self) -> (u32, u8) {
        self.tx
            .0
            .lock()
            .map(|g| (g.fmt.rate, g.fmt.channels))
            .unwrap_or((44_100, 2))
    }

    pub(crate) fn write_or_flush(&self, samples: &[u8]) -> Result<u32, String> {
        let (lock, cvar) = &*self.tx;
        if samples == b"FLUSH" {
            let mut g = lock.lock().map_err(|_| "pcm tx lock poisoned")?;
            g.ring.clear();
            g.flush_gen = g.flush_gen.wrapping_add(1);
            cvar.notify_all();
            return Ok(0);
        }
        if samples.is_empty() {
            let g = lock.lock().map_err(|_| "pcm tx lock poisoned")?;
            let bps = g.fmt.bytes_per_sec().max(1);
            return Ok(((g.ring.len() as u64 * 1000) / bps) as u32);
        }
        {
            let mut w = self
                .tx_worker
                .lock()
                .map_err(|_| "pcm tx worker lock poisoned")?;
            if w.is_none() {
                let st_bg = Arc::clone(&self.tx);
                *w = thread::Builder::new()
                    .name("crucible-hw-pcm-tx".into())
                    .spawn(move || pcm_drain_loop(st_bg))
                    .ok();
            }
        }
        let mut g = lock.lock().map_err(|_| "pcm tx lock poisoned")?;
        let fb = g.fmt.frame_bytes();
        let avail = PCM_RING_CAP_BYTES.saturating_sub(g.ring.len());
        let aligned = (samples.len().min(avail) / fb) * fb;
        if aligned > 0 {
            g.ring.extend(&samples[..aligned]);
            cvar.notify_one();
        }
        let bps = g.fmt.bytes_per_sec().max(1);
        Ok(((g.ring.len() as u64 * 1000) / bps) as u32)
    }

    fn ensure_capture_started(&self) -> Result<(), String> {
        let mut w = self
            .rx_worker
            .lock()
            .map_err(|_| "pcm rx worker lock poisoned")?;
        if w.is_some() {
            return Ok(());
        }
        {
            let mut g = self.rx.0.lock().map_err(|_| "pcm rx lock poisoned")?;
            g.stop = false;
            g.eof = false;
            g.capturing = true;
        }
        let st_bg = Arc::clone(&self.rx);
        let handle = thread::Builder::new()
            .name("crucible-hw-pcm-rx".into())
            .spawn(move || pcm_capture_loop(st_bg))
            .map_err(|e| format!("spawn pcm capture worker: {e}"))?;
        *w = Some(handle);
        Ok(())
    }

    fn stop_capture(&self) -> Result<u32, String> {
        {
            let (lock, cvar) = &*self.rx;
            let mut g = lock.lock().map_err(|_| "pcm rx lock poisoned")?;
            g.stop = true;
            g.capturing = false;
            cvar.notify_all();
        }
        if let Ok(mut w) = self.rx_worker.lock() {
            if let Some(h) = w.take() {
                let _ = h.join();
            }
        }
        let mut g = self.rx.0.lock().map_err(|_| "pcm rx lock poisoned")?;
        g.ring.clear();
        Ok(0)
    }

    /// Execute symmetric PCM control / capture packets on `hw:pcm*` or `hw:mic`:
    /// - `[0x00]` -> JSON status (`rate`, `channels`, `capturing`, `rx_buffered_bytes`, `tx_buffered_ms`)
    /// - `[0x01]` or `[0x01, timeout_ms_lo, timeout_ms_hi]` -> read up to `rx_len` captured `s16le` bytes
    /// - `[0x02, rate_u32_le(4), channels_u8]` -> reconfigure `rate` and `channels` (`1 | 2`)
    /// - `[0x03, mode]` -> `0 = stop_and_release_mic`, `1 = start_capture`, `2 = flush_rx_ring`
    pub(crate) fn xfer_pcm(
        &self,
        tx_pkt: &[u8],
        rx_len: u32,
        audio_sink: &str,
        audio_source: &str,
    ) -> Result<Vec<u8>, String> {
        if tx_pkt.is_empty() {
            return Err(
                "InvalidPcmPacket: expected [op, ...] (0x00 status, 0x01 read, 0x02 config, 0x03 ctl)"
                    .into(),
            );
        }
        match tx_pkt[0] {
            0x00 => {
                let (tx_ms, rate, ch) = {
                    let g = self.tx.0.lock().map_err(|_| "pcm tx lock poisoned")?;
                    let bps = g.fmt.bytes_per_sec().max(1);
                    (
                        ((g.ring.len() as u64 * 1000) / bps) as u32,
                        g.fmt.rate,
                        g.fmt.channels,
                    )
                };
                let (rx_bytes, capturing) = {
                    let g = self.rx.0.lock().map_err(|_| "pcm rx lock poisoned")?;
                    (g.ring.len(), g.capturing)
                };
                let doc = json!({
                    "bus": "pcm",
                    "rate": rate,
                    "channels": ch,
                    "format": "s16le",
                    "audio_sink": audio_sink,
                    "audio_source": audio_source,
                    "capturing": capturing,
                    "rx_buffered_bytes": rx_bytes,
                    "tx_buffered_ms": tx_ms,
                });
                let mut b = doc.to_string().into_bytes();
                if rx_len > 0 && b.len() > rx_len as usize {
                    b.truncate(rx_len as usize);
                }
                Ok(b)
            }
            0x01 => {
                if rx_len == 0 {
                    return Ok(Vec::new());
                }
                let timeout_ms = if tx_pkt.len() >= 3 {
                    u16::from_le_bytes([tx_pkt[1], tx_pkt[2]]).min(2_000) as u64
                } else {
                    120
                };
                self.ensure_capture_started()?;
                let (lock, cvar) = &*self.rx;
                let deadline = Instant::now() + Duration::from_millis(timeout_ms);
                let mut g = lock.lock().map_err(|_| "pcm rx lock poisoned")?;
                let fb = g.fmt.frame_bytes();
                let want = ((rx_len as usize).min(PCM_RING_CAP_BYTES) / fb) * fb;
                if want == 0 {
                    return Ok(Vec::new());
                }
                while g.ring.len() < fb && !g.eof && !g.stop {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let (ng, _) = cvar
                        .wait_timeout(g, deadline.saturating_duration_since(now))
                        .map_err(|_| "pcm rx wait poisoned")?;
                    g = ng;
                }
                let take = ((g.ring.len().min(want)) / fb) * fb;
                let mut out = vec![0u8; take];
                for (dst, b) in out.iter_mut().zip(g.ring.drain(..take)) {
                    *dst = b;
                }
                Ok(out)
            }
            0x02 => {
                if tx_pkt.len() < 6 {
                    return Err(
                        "InvalidPcmConfigPacket: expected 6 bytes [0x02, rate_u32_le(4), channels]"
                            .into(),
                    );
                }
                let rate = u32::from_le_bytes([tx_pkt[1], tx_pkt[2], tx_pkt[3], tx_pkt[4]]);
                let channels = tx_pkt[5];
                if !is_supported_pcm_rate(rate) || (channels != 1 && channels != 2) {
                    return Err(format!(
                        "UnsupportedPcmFormat: rate={rate} channels={channels} (expected 8000..48000 Hz, 1..=2 ch)"
                    ));
                }
                let _ = self.stop_capture();
                let fmt = PcmFormat { rate, channels };
                {
                    let (lock, cvar) = &*self.tx;
                    let mut g = lock.lock().map_err(|_| "pcm tx lock poisoned")?;
                    g.ring.clear();
                    g.fmt = fmt;
                    g.flush_gen = g.flush_gen.wrapping_add(1);
                    cvar.notify_all();
                }
                {
                    let mut g = self.rx.0.lock().map_err(|_| "pcm rx lock poisoned")?;
                    g.ring.clear();
                    g.fmt = fmt;
                }
                Ok((fmt.bytes_per_sec() as u32).to_le_bytes().to_vec())
            }
            0x03 => {
                let mode = tx_pkt.get(1).copied().unwrap_or(0);
                match mode {
                    0 => {
                        let _ = self.stop_capture()?;
                        Ok(0u32.to_le_bytes().to_vec())
                    }
                    1 => {
                        self.ensure_capture_started()?;
                        let n = self
                            .rx
                            .0
                            .lock()
                            .map(|g| g.ring.len() as u32)
                            .unwrap_or(0);
                        Ok(n.to_le_bytes().to_vec())
                    }
                    2 => {
                        let mut g = self.rx.0.lock().map_err(|_| "pcm rx lock poisoned")?;
                        g.ring.clear();
                        Ok(0u32.to_le_bytes().to_vec())
                    }
                    other => Err(format!(
                        "UnsupportedPcmControlMode: {other} (expected 0 stop, 1 start, 2 flush)"
                    )),
                }
            }
            other => Err(format!(
                "UnsupportedPcmOp: 0x{other:02x} (expected 0x00 status, 0x01 read, 0x02 config, 0x03 ctl)"
            )),
        }
    }
}

impl Drop for BoundedPcmAudio {
    fn drop(&mut self) {
        let _ = self.stop_capture();
        let (lock, cvar) = &*self.tx;
        if let Ok(mut g) = lock.lock() {
            g.ring.clear();
            g.stop = true;
            cvar.notify_all();
        }
        if let Ok(mut w) = self.tx_worker.lock() {
            if let Some(h) = w.take() {
                let _ = h.join();
            }
        }
    }
}

fn spawn_pcm_tx_child(fmt: PcmFormat) -> Option<Child> {
    if Path::new("/usr/bin/paplay").is_file() {
        let mut cmd = Command::new("/usr/bin/paplay");
        ensure_xdg_runtime_dir(&mut cmd);
        if let Ok(c) = cmd
            .args([
                "--raw",
                &format!("--rate={}", fmt.rate),
                "--format=s16le",
                &format!("--channels={}", fmt.channels),
                "--client-name=crucible-hw-pcm",
                "--latency-msec=50",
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
            .args([
                "-r",
                &fmt.rate.to_string(),
                "-c",
                &fmt.channels.to_string(),
                "-f",
                "S16_LE",
                "-t",
                "raw",
                "-q",
            ])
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

fn spawn_pcm_rx_child(fmt: PcmFormat) -> Option<Child> {
    if Path::new("/usr/bin/parec").is_file() {
        let mut cmd = Command::new("/usr/bin/parec");
        ensure_xdg_runtime_dir(&mut cmd);
        if let Ok(c) = cmd
            .args([
                "--raw",
                &format!("--rate={}", fmt.rate),
                "--format=s16le",
                &format!("--channels={}", fmt.channels),
                "--client-name=crucible-hw-mic",
                "--latency-msec=40",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            return Some(c);
        }
    }
    if Path::new("/usr/bin/arecord").is_file() {
        if let Ok(c) = Command::new("/usr/bin/arecord")
            .args([
                "-r",
                &fmt.rate.to_string(),
                "-c",
                &fmt.channels.to_string(),
                "-f",
                "S16_LE",
                "-t",
                "raw",
                "-q",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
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
        drop(c.stdout.take());
        let _ = c.kill();
        let _ = c.wait();
    }
}

fn pcm_drain_loop(state: Arc<(Mutex<PcmTxState>, Condvar)>) {
    let (lock, cvar) = &*state;
    let mut child: Option<Child> = None;
    let mut seen_gen = 0u64;
    let mut chunk = vec![0u8; 8192];

    loop {
        let (n, fmt) = {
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
            (take, g.fmt)
        };

        if child.is_none() {
            child = spawn_pcm_tx_child(fmt);
        }
        if let Some(ref mut c) = child {
            if let Some(ref mut sin) = c.stdin {
                if sin.write_all(&chunk[..n]).is_err() {
                    kill_child(&mut child);
                }
            }
        } else {
            let bps = fmt.bytes_per_sec().max(1);
            let ms = ((n as u64) * 1000 / bps).max(5);
            thread::sleep(Duration::from_millis(ms));
        }
    }
    kill_child(&mut child);
}

fn strip_wav_header_if_present(raw: &[u8]) -> &[u8] {
    if raw.len() >= 44 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"WAVE" {
        let mut off = 12usize;
        while off + 8 <= raw.len() {
            let tag = &raw[off..off + 4];
            let sz = u32::from_le_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]])
                as usize;
            off += 8;
            if tag == b"data" {
                let end = raw.len().min(off.saturating_add(sz));
                return &raw[off..end];
            }
            off = off.saturating_add(sz + (sz & 1));
        }
        &raw[44..]
    } else {
        raw
    }
}

fn push_captured_bytes(state: &Arc<(Mutex<PcmRxState>, Condvar)>, data: &[u8]) -> bool {
    let (lock, cvar) = &**state;
    let Ok(mut g) = lock.lock() else {
        return false;
    };
    if g.stop {
        return false;
    }
    if data.len() >= PCM_RING_CAP_BYTES {
        g.ring.clear();
        g.ring
            .extend(&data[data.len() - PCM_RING_CAP_BYTES..]);
    } else {
        let overflow = (g.ring.len() + data.len()).saturating_sub(PCM_RING_CAP_BYTES);
        if overflow > 0 {
            let fb = g.fmt.frame_bytes();
            let drop_aligned = overflow.div_ceil(fb) * fb;
            let actual_drop = drop_aligned.min(g.ring.len());
            g.ring.drain(..actual_drop);
        }
        g.ring.extend(data);
    }
    cvar.notify_all();
    true
}

fn pcm_capture_loop(state: Arc<(Mutex<PcmRxState>, Condvar)>) {
    if let Ok(fixture_path) = std::env::var("CRUCIBLE_HW_PCM_CAPTURE_FILE") {
        let trimmed = fixture_path.trim();
        if !trimmed.is_empty() {
            let loaded = fs::read(trimmed).ok();
            let (lock, cvar) = &*state;
            if let Ok(mut g) = lock.lock() {
                if !g.stop {
                    if let Some(ref bytes) = loaded {
                        let pcm = strip_wav_header_if_present(bytes);
                        if pcm.len() >= PCM_RING_CAP_BYTES {
                            g.ring.clear();
                            g.ring.extend(&pcm[pcm.len() - PCM_RING_CAP_BYTES..]);
                        } else {
                            let overflow =
                                (g.ring.len() + pcm.len()).saturating_sub(PCM_RING_CAP_BYTES);
                            if overflow > 0 {
                                let fb = g.fmt.frame_bytes();
                                let drop_aligned = overflow.div_ceil(fb) * fb;
                                let actual_drop = drop_aligned.min(g.ring.len());
                                g.ring.drain(..actual_drop);
                            }
                            g.ring.extend(pcm);
                        }
                    }
                    g.eof = true;
                    g.capturing = false;
                }
                cvar.notify_all();
            }
            return;
        }
    }

    let fmt = match state.0.lock() {
        Ok(g) if !g.stop => g.fmt,
        _ => return,
    };

    let mut child = spawn_pcm_rx_child(fmt);
    let Some(ref mut proc_child) = child else {
        if let Ok(mut g) = state.0.lock() {
            g.eof = true;
            g.capturing = false;
            state.1.notify_all();
        }
        return;
    };

    let Some(mut out) = proc_child.stdout.take() else {
        kill_child(&mut child);
        return;
    };

    #[cfg(target_os = "linux")]
    {
        use crate::term_gfx::LinuxPollFd;
        use std::os::unix::io::AsRawFd;
        unsafe extern "C" {
            fn poll(fds: *mut LinuxPollFd, nfds: u64, timeout: i32) -> i32;
        }
        let rfd = out.as_raw_fd();
        let mut buf = [0u8; 4096];
        loop {
            if state.0.lock().map(|g| g.stop).unwrap_or(true) {
                break;
            }
            let mut pfd = LinuxPollFd {
                fd: rfd,
                events: 0x0001,
                revents: 0,
            };
            let prc = unsafe { poll(&mut pfd as *mut LinuxPollFd, 1, 50) };
            if prc <= 0 {
                continue;
            }
            match out.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if !push_captured_bytes(&state, &buf[..n]) {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mut buf = [0u8; 4096];
        while let Ok(n) = out.read(&mut buf) {
            if n == 0 || !push_captured_bytes(&state, &buf[..n]) {
                break;
            }
        }
    }

    drop(out);
    kill_child(&mut child);
    if let Ok(mut g) = state.0.lock() {
        g.eof = true;
        g.capturing = false;
        state.1.notify_all();
    }
}
