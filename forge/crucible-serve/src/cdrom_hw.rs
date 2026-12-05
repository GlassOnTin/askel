//! Capability-brokered Linux USB Audio CD (`hw:cdrom`) hardware probe, Red Book CD-DA
//! digital audio extractor (`CDROMREADAUDIO` + `SG_IO` MMC `0xBE` fallback), real-time
//! stereo VU/waveform analyzer, and PipeWire/ALSA (`paplay`/`aplay`) playback session.
//!
//! Keeps `WASIp2` tools strictly `0`-network, `0`-filesystem, and `0`-ioctl (`W^X`):
//! the trusted native host injects structured `"hw"` telemetry on `stdin` only when an
//! untainted (`WorkspaceTaint::Clean`) session explicitly binds the `hw:cdrom` lens, and
//! reconciles bounded transport state (`playing`, `track`, `seek_pct`, `cmd`) on `stdout`.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde_json::{json, Value};

#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;

const RED_BOOK_SECTOR_BYTES: usize = 2352;
const RED_BOOK_FPS: u32 = 75;
const CHUNK_FRAMES: u32 = 5; // 5 / 75 s = 66.7 ms per DAE read

#[cfg(target_os = "linux")]
const O_NONBLOCK: i32 = 0o4000;
#[cfg(target_os = "linux")]
const CDROMREADTOCHDR: usize = 0x5305;
#[cfg(target_os = "linux")]
const CDROMREADTOCENTRY: usize = 0x5306;
#[cfg(target_os = "linux")]
const CDROMREADAUDIO: usize = 0x530e;
#[cfg(target_os = "linux")]
const CDROM_DRIVE_STATUS: usize = 0x5326;
#[cfg(target_os = "linux")]
const CDROM_DISC_STATUS: usize = 0x5327;
#[cfg(target_os = "linux")]
const CDROM_LBA: u8 = 0x01;
#[cfg(target_os = "linux")]
const CDROM_LEADOUT: u8 = 0xAA;
#[cfg(target_os = "linux")]
const SG_IO: usize = 0x2285;

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Default)]
struct CdromTocHdr {
    cdth_trk0: u8,
    cdth_trk1: u8,
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
union CdromAddr {
    msf: [u8; 4],
    lba: i32,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct CdromTocEntry {
    cdte_track: u8,
    cdte_adr_ctrl: u8,
    cdte_format: u8,
    cdte_addr: CdromAddr,
    cdte_datamode: u8,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct CdromReadAudio {
    addr: CdromAddr,
    addr_format: u8,
    nframes: i32,
    buf: *mut u8,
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
unsafe extern "C" {
    fn ioctl(fd: i32, req: usize, ...) -> i32;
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

/// Returns `true` when `spec` names the brokered optical CD capability lens (`hw:cdrom` or `hw:cd`).
pub fn is_cdrom_lens_path(spec: &str) -> bool {
    matches!(
        spec.trim().to_ascii_lowercase().as_str(),
        "hw:cdrom" | "hw:cd" | "hw:sr0"
    )
}

/// Metadata for a single Red Book audio track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CdTrackInfo {
    pub num: u8,
    pub start_lba: u32,
    pub frames: u32,
    pub secs: u32,
    pub duration: String,
    pub is_audio: bool,
}

/// Complete hardware & disc connectivity report for a connected optical drive.
#[derive(Debug, Clone)]
pub struct CdDriveProbe {
    pub connected: bool,
    pub device: String,
    pub vendor_model: String,
    pub usb_path: String,
    pub audio_sink: String,
    pub disc_present: bool,
    pub disc_id: String,
    pub total_frames: u32,
    pub total_duration: String,
    pub dae_ok: bool,
    pub probe_peak_l: u16,
    pub probe_peak_r: u16,
    pub tracks: Vec<CdTrackInfo>,
    pub error: Option<String>,
}

impl CdDriveProbe {
    pub fn to_json(&self) -> Value {
        let tracks_json: Vec<Value> = self
            .tracks
            .iter()
            .map(|t| {
                json!({
                    "num": t.num,
                    "start_lba": t.start_lba,
                    "frames": t.frames,
                    "secs": t.secs,
                    "duration": t.duration,
                    "is_audio": t.is_audio,
                })
            })
            .collect();
        json!({
            "kind": "cdrom",
            "connected": self.connected,
            "device": self.device,
            "vendor_model": self.vendor_model,
            "usb_path": self.usb_path,
            "audio_sink": self.audio_sink,
            "disc_present": self.disc_present,
            "disc_id": self.disc_id,
            "total_frames": self.total_frames,
            "total_duration": self.total_duration,
            "dae_ok": self.dae_ok,
            "probe_peak_l": self.probe_peak_l,
            "probe_peak_r": self.probe_peak_r,
            "tracks": tracks_json,
            "error": self.error,
        })
    }

    /// Return the full `"hw"` telemetry schema (matching [`CdAudioSession::snapshot_json`]) in idle state.
    pub fn to_live_idle_json(&self) -> Value {
        let cur_trk = self.tracks.first();
        let track_num = cur_trk.map(|t| t.num).unwrap_or(1);
        let start_lba = cur_trk.map(|t| t.start_lba).unwrap_or(0);
        let trk_frames = cur_trk.map(|t| t.frames).unwrap_or(0);
        let track_s = trk_frames / RED_BOOK_FPS;
        let mut base = self.to_json();
        if let Some(obj) = base.as_object_mut() {
            obj.insert("playing".into(), Value::Bool(false));
            obj.insert("track".into(), json!(track_num));
            obj.insert("track_count".into(), json!(self.tracks.len()));
            obj.insert("lba".into(), json!(start_lba));
            obj.insert("pos_frames".into(), json!(0));
            obj.insert("track_frames".into(), json!(trk_frames));
            obj.insert("elapsed_s".into(), json!(0));
            obj.insert("elapsed_mm_ss".into(), json!("00:00"));
            obj.insert("track_s".into(), json!(track_s));
            obj.insert("track_mm_ss".into(), json!(format_mm_ss(trk_frames)));
            obj.insert("progress_pct".into(), json!(0));
            obj.insert("vu_l".into(), json!(0));
            obj.insert("vu_r".into(), json!(0));
            obj.insert("wave".into(), json!([0u8; 16].to_vec()));
            obj.insert("sectors_streamed".into(), json!(0));
        }
        base
    }
}

pub fn format_mm_ss(frames: u32) -> String {
    let total_s = frames / RED_BOOK_FPS;
    format!("{:02}:{:02}", total_s / 60, total_s % 60)
}

fn find_cdrom_device() -> Option<PathBuf> {
    if let Ok(env_dev) = std::env::var("CRUCIBLE_CDROM_DEV") {
        let p = PathBuf::from(env_dev.trim());
        if p.exists() {
            return Some(p);
        }
    }
    for cand in ["/dev/sr0", "/dev/sr1", "/dev/cdrom"] {
        let p = Path::new(cand);
        if p.exists() {
            return Some(fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));
        }
    }
    None
}

fn read_sysfs_drive_identity(dev_path: &Path) -> (String, String) {
    let dev_name = dev_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("sr0");
    let sys_block = PathBuf::from("/sys/class/block").join(dev_name);
    let vendor = fs::read_to_string(sys_block.join("device/vendor"))
        .unwrap_or_default()
        .trim()
        .to_string();
    let model = fs::read_to_string(sys_block.join("device/model"))
        .unwrap_or_default()
        .trim()
        .to_string();
    let vm = format!("{vendor} {model}").trim().to_string();
    let vendor_model = if vm.is_empty() {
        "Optical Drive".to_string()
    } else {
        vm
    };
    let canon = fs::canonicalize(&sys_block)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let usb_path = canon
        .split('/')
        .find(|seg| seg.starts_with("usb") || (seg.contains('-') && seg.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false)))
        .map(|_| {
            // Keep compact USB topology tail (e.g. `usb3/3-2.1.4`)
            let parts: Vec<&str> = canon.split('/').collect();
            if let Some(pos) = parts.iter().position(|s| s.starts_with("usb")) {
                parts[pos..parts.len().min(pos + 4)].join("/")
            } else {
                "usb".into()
            }
        })
        .unwrap_or_else(|| "ata/scsi".into());
    (vendor_model, usb_path)
}

fn detect_default_audio_sink() -> String {
    let mut wp = Command::new("wpctl");
    wp.args(["inspect", "@DEFAULT_AUDIO_SINK@"]);
    ensure_xdg_runtime_dir(&mut wp);
    if let Ok(out) = wp.output() {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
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
        "PipeWire / PulseAudio default".into()
    } else if Path::new("/usr/bin/aplay").is_file() {
        "ALSA default".into()
    } else {
        "none".into()
    }
}

fn compute_cddb_disc_id(tracks: &[CdTrackInfo], leadout_lba: u32) -> String {
    if tracks.is_empty() {
        return "00000000".into();
    }
    let mut n = 0u32;
    for t in tracks {
        let mut secs = (t.start_lba + 150) / RED_BOOK_FPS;
        while secs > 0 {
            n += secs % 10;
            secs /= 10;
        }
    }
    let total_secs = ((leadout_lba + 150) / RED_BOOK_FPS)
        .saturating_sub((tracks[0].start_lba + 150) / RED_BOOK_FPS);
    let id = ((n % 0xFF) << 24) | (total_secs << 8) | (tracks.len() as u32);
    format!("{id:08x}")
}

#[cfg(target_os = "linux")]
fn open_cdrom_nonblock(path: &Path) -> Result<File, String> {
    OpenOptions::new()
        .read(true)
        .custom_flags(O_NONBLOCK)
        .open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))
}

#[cfg(target_os = "linux")]
fn read_toc_entry(fd: i32, track: u8) -> Result<(u32, bool), String> {
    let mut ent = CdromTocEntry {
        cdte_track: track,
        cdte_adr_ctrl: 0,
        cdte_format: CDROM_LBA,
        cdte_addr: CdromAddr { lba: 0 },
        cdte_datamode: 0,
    };
    if unsafe { ioctl(fd, CDROMREADTOCENTRY, &mut ent as *mut CdromTocEntry) } != 0 {
        return Err(format!(
            "CDROMREADTOCENTRY({track}): {}",
            std::io::Error::last_os_error()
        ));
    }
    let lba = unsafe { ent.cdte_addr.lba }.max(0) as u32;
    // Bit 2 of `ctrl` (low nibble of `cdte_adr_ctrl` or high nibble depending on endian; Linux
    // packs `cdte_adr:4, cdte_ctrl:4` -> `ctrl = (cdte_adr_ctrl >> 4) & 0x0F`, `0x04` = data track).
    let ctrl = (ent.cdte_adr_ctrl >> 4) & 0x0F;
    let is_audio = (ctrl & 0x04) == 0;
    Ok((lba, is_audio))
}

#[cfg(target_os = "linux")]
fn read_cd_audio_sectors(fd: i32, lba: u32, frames: u8, dst: &mut [u8]) -> Result<(), String> {
    let needed = (frames as usize) * RED_BOOK_SECTOR_BYTES;
    if dst.len() < needed {
        return Err("PCM buffer smaller than requested Red Book frames".into());
    }
    let mut ra = CdromReadAudio {
        addr: CdromAddr { lba: lba as i32 },
        addr_format: CDROM_LBA,
        nframes: frames as i32,
        buf: dst.as_mut_ptr(),
    };
    if unsafe { ioctl(fd, CDROMREADAUDIO, &mut ra as *mut CdromReadAudio) } == 0 {
        return Ok(());
    }
    // Fallback: SCSI MMC `READ CD` (`0xBE`) via `SG_IO`
    let cdb: [u8; 12] = [
        0xBE,
        0x04,
        ((lba >> 24) & 0xFF) as u8,
        ((lba >> 16) & 0xFF) as u8,
        ((lba >> 8) & 0xFF) as u8,
        (lba & 0xFF) as u8,
        0,
        0,
        frames,
        0x10,
        0,
        0,
    ];
    let mut sense = [0u8; 32];
    let mut hdr = SgIoHdr {
        interface_id: b'S' as i32,
        dxfer_direction: -3,
        cmd_len: 12,
        mx_sb_len: sense.len() as u8,
        iovec_count: 0,
        dxfer_len: needed as u32,
        dxferp: dst.as_mut_ptr(),
        cmdp: cdb.as_ptr(),
        sbp: sense.as_mut_ptr(),
        timeout: 5000,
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
    if rc != 0 || hdr.status != 0 {
        return Err(format!(
            "CD DAE read failed at LBA {lba} (SG_IO rc={rc} status={})",
            hdr.status
        ));
    }
    Ok(())
}

/// Probe the connected USB optical drive, TOC, and a 4-frame live DAE connectivity sample.
pub fn probe_cdrom_hardware() -> CdDriveProbe {
    let audio_sink = detect_default_audio_sink();
    let Some(dev_path) = find_cdrom_device() else {
        return CdDriveProbe {
            connected: false,
            device: "/dev/sr0".into(),
            vendor_model: "none".into(),
            usb_path: "none".into(),
            audio_sink,
            disc_present: false,
            disc_id: "00000000".into(),
            total_frames: 0,
            total_duration: "00:00".into(),
            dae_ok: false,
            probe_peak_l: 0,
            probe_peak_r: 0,
            tracks: Vec::new(),
            error: Some("no optical CD drive (/dev/sr0) detected".into()),
        };
    };

    let (vendor_model, usb_path) = read_sysfs_drive_identity(&dev_path);
    let dev_str = dev_path.to_string_lossy().into_owned();

    #[cfg(not(target_os = "linux"))]
    {
        return CdDriveProbe {
            connected: true,
            device: dev_str,
            vendor_model,
            usb_path,
            audio_sink,
            disc_present: false,
            disc_id: "00000000".into(),
            total_frames: 0,
            total_duration: "00:00".into(),
            dae_ok: false,
            probe_peak_l: 0,
            probe_peak_r: 0,
            tracks: Vec::new(),
            error: Some("Linux CDROM ioctls unavailable on non-Linux target".into()),
        };
    }

    #[cfg(target_os = "linux")]
    {
        let file = match open_cdrom_nonblock(&dev_path) {
            Ok(f) => f,
            Err(e) => {
                return CdDriveProbe {
                    connected: true,
                    device: dev_str,
                    vendor_model,
                    usb_path,
                    audio_sink,
                    disc_present: false,
                    disc_id: "00000000".into(),
                    total_frames: 0,
                    total_duration: "00:00".into(),
                    dae_ok: false,
                    probe_peak_l: 0,
                    probe_peak_r: 0,
                    tracks: Vec::new(),
                    error: Some(e),
                };
            }
        };
        let fd = file.as_raw_fd();
        let _drive_st = unsafe { ioctl(fd, CDROM_DRIVE_STATUS, 0usize) };
        let _disc_st = unsafe { ioctl(fd, CDROM_DISC_STATUS, 0usize) };

        let mut hdr = CdromTocHdr::default();
        if unsafe { ioctl(fd, CDROMREADTOCHDR, &mut hdr as *mut CdromTocHdr) } != 0 {
            return CdDriveProbe {
                connected: true,
                device: dev_str,
                vendor_model,
                usb_path,
                audio_sink,
                disc_present: false,
                disc_id: "00000000".into(),
                total_frames: 0,
                total_duration: "00:00".into(),
                dae_ok: false,
                probe_peak_l: 0,
                probe_peak_r: 0,
                tracks: Vec::new(),
                error: Some(format!(
                    "no readable Audio CD TOC ({})",
                    std::io::Error::last_os_error()
                )),
            };
        }

        let leadout_lba = match read_toc_entry(fd, CDROM_LEADOUT) {
            Ok((lba, _)) => lba,
            Err(e) => {
                return CdDriveProbe {
                    connected: true,
                    device: dev_str,
                    vendor_model,
                    usb_path,
                    audio_sink,
                    disc_present: false,
                    disc_id: "00000000".into(),
                    total_frames: 0,
                    total_duration: "00:00".into(),
                    dae_ok: false,
                    probe_peak_l: 0,
                    probe_peak_r: 0,
                    tracks: Vec::new(),
                    error: Some(e),
                };
            }
        };

        let mut raw_starts = Vec::new();
        for t in hdr.cdth_trk0..=hdr.cdth_trk1 {
            if let Ok((s, is_audio)) = read_toc_entry(fd, t) {
                raw_starts.push((t, s, is_audio));
            }
        }
        let mut tracks = Vec::with_capacity(raw_starts.len());
        for i in 0..raw_starts.len() {
            let (num, start_lba, is_audio) = raw_starts[i];
            let end_lba = if i + 1 < raw_starts.len() {
                raw_starts[i + 1].1
            } else {
                leadout_lba
            };
            let frames = end_lba.saturating_sub(start_lba);
            tracks.push(CdTrackInfo {
                num,
                start_lba,
                frames,
                secs: frames / RED_BOOK_FPS,
                duration: format_mm_ss(frames),
                is_audio,
            });
        }

        let total_frames = tracks
            .first()
            .map(|first| leadout_lba.saturating_sub(first.start_lba))
            .unwrap_or(0);
        let disc_id = compute_cddb_disc_id(&tracks, leadout_lba);

        // Live 4-sector Red Book PCM connectivity check (~4 seconds into first audio track)
        let mut dae_ok = false;
        let mut probe_peak_l = 0u16;
        let mut probe_peak_r = 0u16;
        if let Some(first_audio) = tracks.iter().find(|t| t.is_audio && t.frames > 16) {
            let test_lba = first_audio.start_lba + (first_audio.frames / 2).min(300);
            let mut pcm = vec![0u8; 4 * RED_BOOK_SECTOR_BYTES];
            if read_cd_audio_sectors(fd, test_lba, 4, &mut pcm).is_ok() {
                dae_ok = true;
                let (pl, pr, _, _) = analyze_pcm_chunk(&pcm);
                probe_peak_l = pl;
                probe_peak_r = pr;
            }
        }

        CdDriveProbe {
            connected: true,
            device: dev_str,
            vendor_model,
            usb_path,
            audio_sink,
            disc_present: !tracks.is_empty(),
            disc_id,
            total_frames,
            total_duration: format_mm_ss(total_frames),
            dae_ok,
            probe_peak_l,
            probe_peak_r,
            tracks,
            error: None,
        }
    }
}

/// Compute raw 16-bit peaks `(peak_l, peak_r)`, perceptual `0..=100` VU `(vu_l, vu_r)`,
/// and a `16`-bin stereo envelope `wave[0..16]` (`0..=100`) from a Red Book `s16le` chunk.
pub fn analyze_pcm_chunk(pcm: &[u8]) -> (u16, u16, [u8; 2], [u8; 16]) {
    let mut peak_l = 0u32;
    let mut peak_r = 0u32;
    let total_samples = pcm.len() / 4;
    let bin_len = (total_samples / 16).max(1);
    let mut bins = [0u8; 16];

    for (idx, chunk) in pcm.chunks_exact(4).enumerate() {
        let l = (i16::from_le_bytes([chunk[0], chunk[1]]) as i32).unsigned_abs();
        let r = (i16::from_le_bytes([chunk[2], chunk[3]]) as i32).unsigned_abs();
        peak_l = peak_l.max(l);
        peak_r = peak_r.max(r);
        let b = (idx / bin_len).min(15);
        let mono = ((l + r) / 2) as u32;
        let scaled = scale_pcm_to_meter(mono);
        if scaled > bins[b] {
            bins[b] = scaled;
        }
    }

    let vu_l = scale_pcm_to_meter(peak_l);
    let vu_r = scale_pcm_to_meter(peak_r);
    (peak_l.min(32767) as u16, peak_r.min(32767) as u16, [vu_l, vu_r], bins)
}

fn scale_pcm_to_meter(amp: u32) -> u8 {
    if amp == 0 {
        return 0;
    }
    // Square-root perceptual compression (`sqrt(amp / 32768) * 100`) so normal -14 dBFS CD audio
    // (`~6,000/32,767`) registers cleanly around `42..85%` on VU meters.
    let norm = (amp as f64 / 32767.0).clamp(0.0, 1.0);
    (norm.sqrt() * 100.0).round().clamp(0.0, 100.0) as u8
}

struct SharedCdPlayback {
    probe: CdDriveProbe,
    playing: bool,
    track_idx: usize,
    cur_lba: u32,
    vu_l: u8,
    vu_r: u8,
    wave: [u8; 16],
    last_cmd_seq: i64,
    last_seen_playing: Option<bool>,
    last_seen_track: Option<u8>,
    last_seen_seek_pct: Option<i64>,
    sectors_streamed: u64,
}

/// Live background Red Book CD-DA audio player & telemetry broker for `/gfx <tool> ... hw:cdrom`.
pub struct CdAudioSession {
    shared: Arc<Mutex<SharedCdPlayback>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl CdAudioSession {
    pub fn open() -> Self {
        Self::open_with_probe(probe_cdrom_hardware(), true)
    }

    /// Construct a session from an explicit [`CdDriveProbe`]; when `spawn_worker` is `false`,
    /// state transitions and telemetry snapshots run deterministically in-memory without audio I/O.
    pub fn open_with_probe(probe: CdDriveProbe, spawn_worker: bool) -> Self {
        let start_lba = probe.tracks.first().map(|t| t.start_lba).unwrap_or(0);
        let shared = Arc::new(Mutex::new(SharedCdPlayback {
            probe,
            playing: false,
            track_idx: 0,
            cur_lba: start_lba,
            vu_l: 0,
            vu_r: 0,
            wave: [0u8; 16],
            last_cmd_seq: 0,
            last_seen_playing: None,
            last_seen_track: None,
            last_seen_seek_pct: None,
            sectors_streamed: 0,
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let worker = if spawn_worker {
            let sh_bg = Arc::clone(&shared);
            let stop_bg = Arc::clone(&stop);
            thread::Builder::new()
                .name("crucible-cd-dae".into())
                .spawn(move || cd_dae_worker_loop(sh_bg, stop_bg))
                .ok()
        } else {
            None
        };
        Self {
            shared,
            stop,
            worker,
        }
    }

    /// Snapshot live `"hw"` JSON telemetry to pass on `stdin` to a `WASIp2` UI tool.
    pub fn snapshot_json(&self) -> Value {
        let guard = self.shared.lock().unwrap();
        let p = &guard.probe;
        let cur_trk = p.tracks.get(guard.track_idx);
        let track_num = cur_trk.map(|t| t.num).unwrap_or(1);
        let trk_start = cur_trk.map(|t| t.start_lba).unwrap_or(0);
        let trk_frames = cur_trk.map(|t| t.frames).unwrap_or(1).max(1);
        let pos_frames = guard.cur_lba.saturating_sub(trk_start).min(trk_frames);
        let elapsed_s = pos_frames / RED_BOOK_FPS;
        let track_s = trk_frames / RED_BOOK_FPS;
        let pct = ((pos_frames as u64 * 100) / (trk_frames as u64)).min(100) as u32;
        let mut base = p.to_json();
        if let Some(obj) = base.as_object_mut() {
            obj.insert("playing".into(), Value::Bool(guard.playing));
            obj.insert("track".into(), json!(track_num));
            obj.insert("track_count".into(), json!(p.tracks.len()));
            obj.insert("lba".into(), json!(guard.cur_lba));
            obj.insert("pos_frames".into(), json!(pos_frames));
            obj.insert("track_frames".into(), json!(trk_frames));
            obj.insert("elapsed_s".into(), json!(elapsed_s));
            obj.insert("elapsed_mm_ss".into(), json!(format_mm_ss(pos_frames)));
            obj.insert("track_s".into(), json!(track_s));
            obj.insert("track_mm_ss".into(), json!(format_mm_ss(trk_frames)));
            obj.insert("progress_pct".into(), json!(pct));
            obj.insert("vu_l".into(), json!(guard.vu_l));
            obj.insert("vu_r".into(), json!(guard.vu_r));
            obj.insert("wave".into(), json!(guard.wave.to_vec()));
            obj.insert("sectors_streamed".into(), json!(guard.sectors_streamed));
        }
        base
    }

    /// Reconcile bounded transport commands emitted by the `WASIp2` tool in its `"state"` JSON.
    /// Supports both explicit `{"cmd":"play"|"pause"|"toggle"|"stop"|"next"|"prev"|"seek","cmd_seq":N}`
    /// and declarative state diffs (`"playing": bool`, `"track": 1..=N`, `"seek_pct": 0..=100`).
    pub fn apply_tool_state(&self, state: &Value) {
        let mut g = self.shared.lock().unwrap();
        if g.probe.tracks.is_empty() {
            return;
        }
        let n_tracks = g.probe.tracks.len();

        let cmd_seq = state.get("cmd_seq").and_then(Value::as_i64).unwrap_or(0);
        let has_new_cmd = cmd_seq > g.last_cmd_seq;
        if has_new_cmd {
            g.last_cmd_seq = cmd_seq;
        }

        if let Some(cmd) = state.get("cmd").and_then(Value::as_str) {
            if has_new_cmd || state.get("cmd_seq").is_none() {
                match cmd.trim().to_ascii_lowercase().as_str() {
                    "play" => g.playing = true,
                    "pause" => g.playing = false,
                    "toggle" | "play_pause" => g.playing = !g.playing,
                    "stop" => {
                        g.playing = false;
                        let start = g.probe.tracks[g.track_idx].start_lba;
                        g.cur_lba = start;
                        g.vu_l = 0;
                        g.vu_r = 0;
                        g.wave = [0u8; 16];
                    }
                    "next" => {
                        g.track_idx = (g.track_idx + 1) % n_tracks;
                        g.cur_lba = g.probe.tracks[g.track_idx].start_lba;
                    }
                    "prev" => {
                        g.track_idx = if g.track_idx == 0 {
                            n_tracks - 1
                        } else {
                            g.track_idx - 1
                        };
                        g.cur_lba = g.probe.tracks[g.track_idx].start_lba;
                    }
                    "seek" => {
                        if let Some(pct) = state.get("seek_pct").and_then(Value::as_i64) {
                            let p = pct.clamp(0, 99) as u32;
                            let trk = &g.probe.tracks[g.track_idx];
                            g.cur_lba = trk.start_lba + (trk.frames * p) / 100;
                        }
                    }
                    _ => {}
                }
            }
        }

        // Also reconcile declarative `track`, `playing`, and `seek_pct` changes when the tool updates them directly!
        if let Some(req_trk) = state.get("track").and_then(Value::as_u64).map(|v| v as u8) {
            if g.last_seen_track != Some(req_trk) {
                g.last_seen_track = Some(req_trk);
                if let Some(pos) = g.probe.tracks.iter().position(|t| t.num == req_trk) {
                    if pos != g.track_idx {
                        g.track_idx = pos;
                        g.cur_lba = g.probe.tracks[pos].start_lba;
                    }
                }
            }
        }
        if let Some(req_play) = state.get("playing").and_then(Value::as_bool) {
            if g.last_seen_playing != Some(req_play) {
                g.last_seen_playing = Some(req_play);
                g.playing = req_play;
                if !req_play {
                    g.vu_l = 0;
                    g.vu_r = 0;
                    g.wave = [0u8; 16];
                }
            }
        }
        if let Some(req_seek) = state.get("seek_pct").and_then(Value::as_i64) {
            if g.last_seen_seek_pct != Some(req_seek) {
                g.last_seen_seek_pct = Some(req_seek);
                let p = req_seek.clamp(0, 99) as u32;
                let trk = &g.probe.tracks[g.track_idx];
                g.cur_lba = trk.start_lba + (trk.frames * p) / 100;
            }
        }
    }

    pub fn is_playing(&self) -> bool {
        self.shared.lock().unwrap().playing
    }
}

impl Drop for CdAudioSession {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(mut g) = self.shared.lock().ok() {
            g.playing = false;
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn spawn_audio_sink_pipe() -> Option<Child> {
    if Path::new("/usr/bin/paplay").is_file() {
        let mut cmd = Command::new("/usr/bin/paplay");
        ensure_xdg_runtime_dir(&mut cmd);
        if let Ok(c) = cmd
            .args([
                "--raw",
                "--rate=44100",
                "--format=s16le",
                "--channels=2",
                "--client-name=crucible-cd",
                "--stream-name=USB Audio CD",
                "--latency-msec=80",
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

fn stop_sink_child(child_opt: &mut Option<Child>) {
    if let Some(mut c) = child_opt.take() {
        drop(c.stdin.take());
        let _ = c.kill();
        let _ = c.wait();
    }
}

fn cd_dae_worker_loop(shared: Arc<Mutex<SharedCdPlayback>>, stop: Arc<AtomicBool>) {
    #[cfg(target_os = "linux")]
    let mut cd_file: Option<File> = None;
    let mut sink_child: Option<Child> = None;
    let mut pcm_buf = vec![0u8; (CHUNK_FRAMES as usize) * RED_BOOK_SECTOR_BYTES];

    while !stop.load(Ordering::Relaxed) {
        let (want_play, dev_str, cur_lba, trk_end_lba, n_tracks, trk_idx) = {
            let g = shared.lock().unwrap();
            let end_lba = g
                .probe
                .tracks
                .get(g.track_idx)
                .map(|t| t.start_lba + t.frames)
                .unwrap_or(0);
            (
                g.playing && g.probe.disc_present,
                g.probe.device.clone(),
                g.cur_lba,
                end_lba,
                g.probe.tracks.len(),
                g.track_idx,
            )
        };

        if !want_play {
            stop_sink_child(&mut sink_child);
            #[cfg(target_os = "linux")]
            {
                cd_file = None;
            }
            thread::sleep(Duration::from_millis(25));
            continue;
        }

        if cur_lba >= trk_end_lba {
            let mut g = shared.lock().unwrap();
            if trk_idx + 1 < n_tracks {
                g.track_idx = trk_idx + 1;
                let (next_lba, next_num) = {
                    let next_trk = &g.probe.tracks[g.track_idx];
                    (next_trk.start_lba, next_trk.num)
                };
                g.cur_lba = next_lba;
                g.last_seen_track = Some(next_num);
            } else {
                g.playing = false;
                g.last_seen_playing = Some(false);
                g.vu_l = 0;
                g.vu_r = 0;
                g.wave = [0u8; 16];
            }
            continue;
        }

        #[cfg(target_os = "linux")]
        {
            if cd_file.is_none() {
                cd_file = open_cdrom_nonblock(Path::new(&dev_str)).ok();
                if cd_file.is_none() {
                    let mut g = shared.lock().unwrap();
                    g.playing = false;
                    continue;
                }
            }
            if sink_child.is_none() {
                sink_child = spawn_audio_sink_pipe();
            }

            let frames_to_read = (trk_end_lba - cur_lba).min(CHUNK_FRAMES) as u8;
            let nbytes = (frames_to_read as usize) * RED_BOOK_SECTOR_BYTES;
            let fd = cd_file.as_ref().unwrap().as_raw_fd();
            if read_cd_audio_sectors(fd, cur_lba, frames_to_read, &mut pcm_buf[..nbytes]).is_ok() {
                let (_, _, [vu_l, vu_r], bins) = analyze_pcm_chunk(&pcm_buf[..nbytes]);
                {
                    let mut g = shared.lock().unwrap();
                    // Only advance cur_lba if user didn't seek to a different LBA during our 15 ms read
                    if g.cur_lba == cur_lba {
                        g.cur_lba = cur_lba + (frames_to_read as u32);
                    }
                    g.vu_l = vu_l;
                    g.vu_r = vu_r;
                    g.wave = bins;
                    g.sectors_streamed += frames_to_read as u64;
                }
                if let Some(ref mut child) = sink_child {
                    if let Some(ref mut sin) = child.stdin {
                        if sin.write_all(&pcm_buf[..nbytes]).is_err() {
                            stop_sink_child(&mut sink_child);
                        }
                    }
                } else {
                    thread::sleep(Duration::from_millis(65));
                }
            } else {
                thread::sleep(Duration::from_millis(40));
            }
        }

        #[cfg(not(target_os = "linux"))]
        {
            let _ = (dev_str, pcm_buf.len());
            thread::sleep(Duration::from_millis(50));
        }
    }

    stop_sink_child(&mut sink_child);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cddb_disc_id_mm_ss_and_pcm_vu_analyzer_are_accurate() {
        assert_eq!(format_mm_ss(0), "00:00");
        assert_eq!(format_mm_ss(19679), "04:22");
        assert!(is_cdrom_lens_path("hw:cdrom"));
        assert!(is_cdrom_lens_path("HW:CD"));
        assert!(!is_cdrom_lens_path("src/lib.rs"));

        let tracks = vec![
            CdTrackInfo {
                num: 1,
                start_lba: 0,
                frames: 19679,
                secs: 262,
                duration: "04:22".into(),
                is_audio: true,
            },
            CdTrackInfo {
                num: 2,
                start_lba: 19679,
                frames: 13059,
                secs: 174,
                duration: "02:54".into(),
                is_audio: true,
            },
        ];
        let id = compute_cddb_disc_id(&tracks, 32738);
        assert_eq!(id.len(), 8);

        // Synthetic 64-sample stereo frame: L = 8192 (~50% sqrt VU), R = 0
        let mut pcm = Vec::with_capacity(64 * 4);
        for _ in 0..64 {
            pcm.extend_from_slice(&8192i16.to_le_bytes());
            pcm.extend_from_slice(&0i16.to_le_bytes());
        }
        let (pl, pr, [vl, vr], bins) = analyze_pcm_chunk(&pcm);
        assert_eq!(pl, 8192);
        assert_eq!(pr, 0);
        assert!((49..=51).contains(&vl), "expected ~50% VU, got {vl}");
        assert_eq!(vr, 0);
        assert!(bins[0] > 0);

        // Deterministic transport state transitions (`play`, `next`, `seek_pct`, `stop`)
        let fake_probe = CdDriveProbe {
            connected: true,
            device: "/dev/sr0".into(),
            vendor_model: "ASUS SDRW-08U9M-U".into(),
            usb_path: "usb3/3-2.1.4".into(),
            audio_sink: "SMSL USB AUDIO Pro".into(),
            disc_present: true,
            disc_id: id,
            total_frames: 32738,
            total_duration: "07:16".into(),
            dae_ok: true,
            probe_peak_l: 5600,
            probe_peak_r: 5500,
            tracks,
            error: None,
        };
        let sess = CdAudioSession::open_with_probe(fake_probe, false);
        assert!(!sess.is_playing());
        sess.apply_tool_state(&json!({ "playing": true, "track": 2, "seek_pct": 50 }));
        assert!(sess.is_playing());
        let snap = sess.snapshot_json();
        assert_eq!(snap["track"], 2);
        assert_eq!(snap["playing"], true);
        assert!((49..=50).contains(&snap["progress_pct"].as_u64().unwrap()));
        sess.apply_tool_state(&json!({ "cmd": "stop", "cmd_seq": 1 }));
        assert!(!sess.is_playing());
        assert_eq!(sess.snapshot_json()["progress_pct"], 0);
    }
}
