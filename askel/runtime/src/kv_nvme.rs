//! NVMe block store for the MFlashKV-inspired KV tier (Stage 1).
//!
//! [`NvmeKvBlockStore`] implements [`KvBlockTransport`] over per-session
//! append-only files in a caller-chosen directory (`ASKEL_KV_NVME_DIR` at the
//! serve layer; never the boot drive — see the host-safety culture in
//! `docs/b12-safe-test-strategy.md`):
//!
//! ```text
//! <dir>/manifest.json                   identity: (model_sha256, ledger_sha256)
//! <dir>/sessions/<sess:016x>.payload    append-only 32 KiB blocks, O_DIRECT
//! <dir>/sessions/<sess:016x>.idx        append-only 64 B index entries
//! ```
//!
//! Blocks are **write-once**: a re-spill of a CoW-mutated page appends under a
//! new `generation` key instead of overwriting, so siblings sharing the block
//! keep valid bytes and stale generations are never looked up. The index entry
//! is appended *after* the payload, so a torn write leaves either an absent
//! block (miss) or a CRC mismatch (miss) — never silent corruption. Payload
//! files are opened `O_DIRECT` by default (the KV data is a regenerable cache
//! per the VISION.md ledger contract; page-cache double-buffering would evict
//! `/home` data for nothing); the small index and manifest use buffered I/O.
//! Unaligned caller buffers are bounced through an aligned scratch slot.
//!
//! Durability posture: no hot-path `fsync`. A crash loses at most the tail of
//! an append, which reads back as a miss and re-spills or falls back to
//! ledger replay. `sweep_sessions_older_than` reclaims sessions untouched for
//! `max_age` with nothing in flight or staged.

#![cfg(unix)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::io_uring::{IoBatchReq, IoUring};
use crate::kv_transport::{
    kv_block_crc32, AlignedBuf, BlockKey, KvBlockTransport, StagedBlock, TransportStats,
    KV_BLOCK_BYTES,
};

/// Manifest magic + format version.
pub const KV_NVME_MAGIC: &str = "ASKVKV1";
pub const KV_NVME_VERSION: u32 = 1;
/// Index entries are fixed-size records (magic u16 + key + offset + crc + len
/// + padding), appended after the payload they describe.
const IDX_ENTRY_BYTES: usize = 64;
const IDX_MAGIC: u16 = 0x4B56; // "KV"

#[derive(Debug, Clone)]
pub struct NvmeStoreConfig {
    /// Open payload files with `O_DIRECT` (falls back to buffered I/O when
    /// the filesystem refuses); the effective mode is recorded in the manifest
    /// and reported by [`NvmeKvBlockStore::io_engine`].
    pub direct_io: bool,
    /// Hard capacity ceiling for the directory; `write_once` fails past it and
    /// the planner demotes to DDR5-only. 0 = unbounded.
    pub quota_bytes: u64,
    /// Prefetch staging ring size in slots (default 256 × 32 KiB = 8 MiB).
    pub staging_slots: usize,
    /// Maximum requests per `io_uring_enter` (QD for batched reads).
    pub batch_qd: usize,
}

impl Default for NvmeStoreConfig {
    fn default() -> Self {
        Self {
            direct_io: true,
            quota_bytes: 64 * 1024 * 1024 * 1024,
            staging_slots: 256,
            batch_qd: 32,
        }
    }
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// Remove stale per-session files on disk that are NOT in `loaded` and whose
/// mtime is older than `max_age` (V73 reclamation). Session ids are per-process,
/// so a prior run's blocks are never looked up again; this bounds disk growth
/// across runs. Loaded sessions are always skipped (a live branch or CoW fork
/// may still reference their blocks), and the age guard protects recent files
/// (same-process reopen, concurrent processes). Best-effort: KV is a regenerable
/// cache, so removing an orphan only forces a re-spill, never corruption.
fn sweep_orphan_files(dir: &Path, loaded: &HashSet<u64>, max_age: Duration) -> Result<usize, String> {
    let cutoff = SystemTime::now().checked_sub(max_age).unwrap_or(UNIX_EPOCH);
    let rd = match std::fs::read_dir(dir.join("sessions")) {
        Ok(rd) => rd,
        Err(_) => return Ok(0),
    };
    let mut removed = 0;
    for ent in rd.flatten() {
        let path = ent.path();
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext != "payload" && ext != "idx" {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { continue };
        let Ok(session) = u64::from_str_radix(stem, 16) else { continue };
        if loaded.contains(&session) {
            continue;
        }
        let old = ent
            .metadata()
            .and_then(|m| m.modified())
            .map(|t| t < cutoff)
            .unwrap_or(false);
        if old && std::fs::remove_file(&path).is_ok() {
            removed += 1;
        }
    }
    Ok(removed)
}

#[derive(Clone, Copy)]
struct IdxEntry {
    key: BlockKey,
    offset: u64,
    crc32: u32,
    len: u32,
}

impl IdxEntry {
    fn encode(&self) -> [u8; IDX_ENTRY_BYTES] {
        let mut b = [0u8; IDX_ENTRY_BYTES];
        b[0..2].copy_from_slice(&IDX_MAGIC.to_le_bytes());
        b[2..10].copy_from_slice(&self.key.session.to_le_bytes());
        b[10..14].copy_from_slice(&self.key.kv_slot.to_le_bytes());
        b[14..18].copy_from_slice(&self.key.page.to_le_bytes());
        b[18..22].copy_from_slice(&self.key.generation.to_le_bytes());
        b[22..30].copy_from_slice(&self.offset.to_le_bytes());
        b[30..34].copy_from_slice(&self.crc32.to_le_bytes());
        b[34..38].copy_from_slice(&self.len.to_le_bytes());
        b
    }

    /// `None` for a torn or short trailing record (crash mid-append).
    fn decode(b: &[u8; IDX_ENTRY_BYTES]) -> Option<Self> {
        if u16::from_le_bytes([b[0], b[1]]) != IDX_MAGIC {
            return None;
        }
        Some(Self {
            key: BlockKey {
                session: u64::from_le_bytes(b[2..10].try_into().ok()?),
                kv_slot: u32::from_le_bytes(b[10..14].try_into().ok()?),
                page: u32::from_le_bytes(b[14..18].try_into().ok()?),
                generation: u32::from_le_bytes(b[18..22].try_into().ok()?),
            },
            offset: u64::from_le_bytes(b[22..30].try_into().ok()?),
            crc32: u32::from_le_bytes(b[30..34].try_into().ok()?),
            len: u32::from_le_bytes(b[34..38].try_into().ok()?),
        })
    }
}

struct SessionState {
    payload: Option<std::fs::File>,
    /// True when the payload file is an `O_DIRECT` descriptor: reads and
    /// writes must go through aligned buffers (the store's scratch slot).
    payload_direct: bool,
    idx: std::fs::File,
    payload_len: u64,
    idx_len: u64,
    used_bytes: u64,
    entries: HashMap<BlockKey, IdxEntry>,
    last_active_ns: u64,
}

struct InflightRec {
    key: BlockKey,
    slot: usize,
    crc32: u32,
}

struct Inner {
    ring: Option<IoUring>,
    /// Dedicated ring for asynchronous prefetch (V73). Keeping prefetch CQEs off
    /// `ring` means a synchronous read/write batch can never consume a prefetch
    /// completion (or vice versa), which on a shared ring caused spurious CRC
    /// corruption and a permanent `poll_wait` hang.
    prefetch_ring: Option<IoUring>,
    io_engine: &'static str,
    sessions: HashMap<u64, SessionState>,
    used_bytes: u64,
    /// Staging ring: `staged[slot]` keeps its `AlignedBuf` allocated for the
    /// store's lifetime (prefetch writes into it in place; `take_staged`
    /// clones out and returns the slot to `free_slots`, so the ring never
    /// loses capacity).
    staged: Vec<Option<AlignedBuf>>,
    staged_index: HashMap<BlockKey, usize>,
    staged_crc: HashMap<usize, u32>,
    free_slots: VecDeque<usize>,
    inflight: HashMap<u64, InflightRec>,
    next_ud: u64,
    scratch: Option<AlignedBuf>,
}

#[derive(Default)]
struct StatsAtoms {
    reads: AtomicU64,
    read_bytes: AtomicU64,
    writes: AtomicU64,
    write_bytes: AtomicU64,
    sync_stall_us: AtomicU64,
    prefetch_issued: AtomicU64,
    prefetch_completed: AtomicU64,
    errors: AtomicU64,
}

/// [`KvBlockTransport`] over per-session append-only files. One instance per
/// process (the serve layer shares it across engine stages via `Arc`); decode
/// is single-threaded per stage and every entry point takes the inner lock.
pub struct NvmeKvBlockStore {
    dir: PathBuf,
    cfg: NvmeStoreConfig,
    inner: Mutex<Inner>,
    stats: StatsAtoms,
}

impl NvmeKvBlockStore {
    /// Open (or create) the store directory. Fails with a `stale cache
    /// manifest` error when an existing manifest's `(model_sha256,
    /// ledger_sha256)` identity differs — the caller then disables the tier
    /// and ledger replay stays authoritative (VISION.md contract).
    pub fn open(
        dir: &Path,
        model_sha256: &str,
        ledger_sha256: &str,
        cfg: NvmeStoreConfig,
    ) -> Result<Self, String> {
        std::fs::create_dir_all(dir.join("sessions"))
            .map_err(|e| format!("create KV store dir {}: {e}", dir.display()))?;
        let manifest_path = dir.join("manifest.json");
        if manifest_path.is_file() {
            let raw = std::fs::read_to_string(&manifest_path)
                .map_err(|e| format!("read manifest {}: {e}", manifest_path.display()))?;
            let v: serde_json::Value = serde_json::from_str(&raw)
                .map_err(|e| format!("parse manifest {}: {e}", manifest_path.display()))?;
            let ok = v["magic"].as_str() == Some(KV_NVME_MAGIC)
                && v["version"].as_u64() == Some(KV_NVME_VERSION as u64)
                && v["block_bytes"].as_u64() == Some(KV_BLOCK_BYTES as u64)
                && v["model_sha256"].as_str() == Some(model_sha256)
                && v["ledger_sha256"].as_str() == Some(ledger_sha256);
            if !ok {
                return Err(format!(
                    "stale KV cache manifest at {} (model/ledger identity or format changed); \
                     refusing the tier — ledger replay remains authoritative",
                    dir.display()
                ));
            }
        } else {
            let manifest = serde_json::json!({
                "magic": KV_NVME_MAGIC,
                "version": KV_NVME_VERSION,
                "block_bytes": KV_BLOCK_BYTES,
                "model_sha256": model_sha256,
                "ledger_sha256": ledger_sha256,
                "created_ns": now_ns(),
            });
            let mut f = std::fs::File::create(&manifest_path)
                .map_err(|e| format!("create manifest {}: {e}", manifest_path.display()))?;
            use std::io::Write;
            f.write_all(manifest.to_string().as_bytes())
                .and_then(|()| f.sync_all())
                .map_err(|e| format!("write manifest {}: {e}", manifest_path.display()))?;
        }

        // V73: reclaim stale prior-run orphan session files (best-effort; never
        // refuses the tier). No sessions are loaded yet at open; the age guard
        // protects recent files (same-process reopen, concurrent processes).
        let _ = sweep_orphan_files(dir, &HashSet::new(), Duration::from_secs(24 * 3600));
        let ring = IoUring::new(256).ok();
        let prefetch_ring = IoUring::new(256).ok();
        let io_engine = if ring.is_some() { "io_uring" } else { "std" };
        let scratch = AlignedBuf::new().ok();
        let direct_io = cfg.direct_io && scratch.is_some();
        let staged = (0..cfg.staging_slots)
            .map(|_| AlignedBuf::new().ok())
            .collect::<Vec<Option<AlignedBuf>>>();
        let free_slots = (0..cfg.staging_slots)
            .filter(|&i| staged[i].is_some())
            .collect::<VecDeque<usize>>();
        Ok(Self {
            dir: dir.to_path_buf(),
            cfg: NvmeStoreConfig { direct_io, ..cfg },
            inner: Mutex::new(Inner {
                ring,
                prefetch_ring,
                io_engine,
                sessions: HashMap::new(),
                used_bytes: 0,
                staged,
                staged_index: HashMap::new(),
                staged_crc: HashMap::new(),
                free_slots,
                inflight: HashMap::new(),
                next_ud: 1,
                scratch,
            }),
            stats: StatsAtoms::default(),
        })
    }

    /// `"io_uring"` or `"std"` — recorded in gate evidence.
    pub fn io_engine(&self) -> &'static str {
        self.inner.lock().expect("kv store poison").io_engine
    }

    pub fn used_bytes(&self) -> u64 {
        self.inner.lock().expect("kv store poison").used_bytes
    }

    /// V73 reclamation: remove stale per-session files on disk that this process
    /// has NOT loaded (prior-run orphans) and whose mtime is older than
    /// `max_age`. Session ids are per-process (`session_base` entropy), so a
    /// prior run's blocks are never looked up again; this bounds disk growth
    /// across runs. Loaded sessions are always skipped (a live branch or CoW
    /// fork may still reference their blocks, so immediate drop is unsafe); the
    /// age guard also protects a concurrent process's recent files. KV is a
    /// regenerable cache (VISION.md): removing an orphan only forces a re-spill,
    /// never corruption. Best-effort.
    pub fn sweep_orphan_files_older_than(&self, max_age: Duration) -> Result<usize, String> {
        let loaded: HashSet<u64> =
            self.inner.lock().expect("kv store poison").sessions.keys().copied().collect();
        sweep_orphan_files(&self.dir, &loaded, max_age)
    }
}

impl std::fmt::Debug for NvmeKvBlockStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NvmeKvBlockStore")
            .field("dir", &self.dir)
            .field("io_engine", &self.io_engine())
            .field("used_bytes", &self.used_bytes())
            .finish_non_exhaustive()
    }
}

impl NvmeKvBlockStore {
    fn session_path(&self, session: u64, ext: &str) -> PathBuf {
        self.dir
            .join("sessions")
            .join(format!("{session:016x}.{ext}"))
    }

    /// Lazily open (and index-load) a session's files. Caller holds the lock.
    fn session_mut_locked(&self, inner: &mut Inner, session: u64) -> Result<(), String> {
        if inner.sessions.contains_key(&session) {
            return Ok(());
        }
        let payload_path = self.session_path(session, "payload");
        let idx_path = self.session_path(session, "idx");
        let mut payload_direct = false;
        let payload = if self.cfg.direct_io {
            match IoUring::open_direct_file(&payload_path) {
                Ok(f) => {
                    payload_direct = true;
                    Some(f)
                }
                // Filesystem without O_DIRECT support: buffered fallback.
                Err(_) => None,
            }
        } else {
            None
        };
        let payload = match payload {
            Some(f) => Some(f),
            None => Some(
                std::fs::OpenOptions::new()
                    .create(true)
                    .read(true)
                    .write(true)
                    .open(&payload_path)
                    .map_err(|e| format!("open {}: {e}", payload_path.display()))?,
            ),
        };
        let idx = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&idx_path)
            .map_err(|e| format!("open {}: {e}", idx_path.display()))?;
        let mut payload_len = payload
            .as_ref()
            .and_then(|f| f.metadata().ok())
            .map(|m| m.len())
            .unwrap_or(0);
        // V73 torn-tail recovery: a crash mid-append leaves a partial trailing
        // block. Truncate to the last whole-block boundary instead of refusing
        // the whole session — KV is a regenerable cache (VISION.md), so at most
        // the tail block is lost; the intact prefix stays usable.
        if payload_len % KV_BLOCK_BYTES as u64 != 0 {
            let truncated = payload_len - (payload_len % KV_BLOCK_BYTES as u64);
            if let Some(f) = payload.as_ref() {
                f.set_len(truncated)
                    .map_err(|e| format!("truncate torn KV session {session:016x} tail: {e}"))?;
            }
            payload_len = truncated;
        }
        let idx_raw = std::fs::read(&idx_path).map_err(|e| format!("read {}: {e}", idx_path.display()))?;
        // Drop a torn trailing idx record too, so appends resume at a whole
        // entry boundary rather than after a partial record.
        let idx_whole = (idx_raw.len() / IDX_ENTRY_BYTES) * IDX_ENTRY_BYTES;
        if idx_whole != idx_raw.len() {
            idx.set_len(idx_whole as u64)
                .map_err(|e| format!("truncate torn KV session {session:016x} idx tail: {e}"))?;
        }
        let mut entries = HashMap::new();
        let mut used = 0u64;
        for chunk in idx_raw[..idx_whole].chunks_exact(IDX_ENTRY_BYTES) {
            if let Some(e) = IdxEntry::decode(chunk.try_into().expect("chunk sized")) {
                // Only accept blocks whose payload survived the tail truncation.
                if e.len as usize == KV_BLOCK_BYTES
                    && e.offset.saturating_add(KV_BLOCK_BYTES as u64) <= payload_len
                    && !entries.contains_key(&e.key)
                {
                    entries.insert(e.key, e);
                    used += KV_BLOCK_BYTES as u64;
                }
            }
        }
        inner.sessions.insert(
            session,
            SessionState {
                payload,
                payload_direct,
                idx,
                payload_len,
                idx_len: idx_whole as u64,
                used_bytes: used,
                entries,
                last_active_ns: now_ns(),
            },
        );
        inner.used_bytes += used;
        Ok(())
    }

    /// Like [`Self::session_mut_locked`], but a no-op when nothing exists on
    /// disk for the session: read/contains probes must not create files.
    fn ensure_session_loaded(&self, inner: &mut Inner, session: u64) -> Result<(), String> {
        if inner.sessions.contains_key(&session) {
            return Ok(());
        }
        if !self.session_path(session, "payload").exists() {
            return Ok(());
        }
        self.session_mut_locked(inner, session)
    }

    /// Write `src` at `offset`, bouncing through the aligned scratch slot when
    /// the payload fd is O_DIRECT (caller buffers carry no alignment
    /// guarantee). Caller holds the lock.
    fn write_payload_locked(
        &self,
        inner: &mut Inner,
        session: u64,
        offset: u64,
        src: &[u8],
    ) -> Result<(), String> {
        let direct = inner
            .sessions
            .get(&session)
            .map(|s| s.payload_direct)
            .unwrap_or(false);
        if !direct {
            let f = inner
                .sessions
                .get(&session)
                .and_then(|s| s.payload.as_ref())
                .ok_or("payload file not open")?;
            if let Err(e) = f.write_all_at(src, offset) {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                return Err(format!("KV payload write at {offset}: {e}"));
            }
            return Ok(());
        }
        {
            let scratch = inner.scratch.as_mut().ok_or("scratch unavailable")?;
            scratch.as_mut_slice().copy_from_slice(src);
        }
        let fd = inner
            .sessions
            .get(&session)
            .and_then(|s| s.payload.as_ref())
            .map(|f| std::os::fd::AsRawFd::as_raw_fd(f))
            .ok_or("payload file not open")?;
        let addr = inner
            .scratch
            .as_ref()
            .expect("scratch taken above")
            .as_slice()
            .as_ptr() as *mut u8;
        let reqs = [IoBatchReq {
            fd,
            off: offset,
            addr,
            len: KV_BLOCK_BYTES as u32,
        }];
        match inner.ring.as_mut() {
            Some(ring) => {
                let res = ring.write_batches(&reqs, 0)?;
                if res[0].1 != KV_BLOCK_BYTES as i32 {
                    self.stats.errors.fetch_add(1, Ordering::Relaxed);
                    return Err(format!("KV payload direct write failed: errno {}", -res[0].1));
                }
                Ok(())
            }
            None => {
                let f = inner
                    .sessions
                    .get(&session)
                    .and_then(|s| s.payload.as_ref())
                    .ok_or("payload file not open")?;
                if let Err(e) = f.write_all_at(src, offset) {
                    self.stats.errors.fetch_add(1, Ordering::Relaxed);
                    return Err(format!("KV payload write at {offset}: {e}"));
                }
                Ok(())
            }
        }
    }

    /// Read one block into `dst` (any alignment; bounced via scratch when the
    /// payload fd is O_DIRECT) and verify its CRC. Caller holds the lock.
    fn read_one_locked(
        &self,
        inner: &mut Inner,
        key: &BlockKey,
        dst: &mut [u8],
    ) -> Result<(), String> {
        self.ensure_session_loaded(inner, key.session)?;
        let Some(entry) = inner
            .sessions
            .get(&key.session)
            .and_then(|s| s.entries.get(key))
            .copied()
        else {
            return Err(format!("block {key:?} absent"));
        };
        let direct = inner
            .sessions
            .get(&key.session)
            .map(|s| s.payload_direct)
            .unwrap_or(false);
        let read_result: Result<(), String> = if direct && inner.ring.is_some() {
            let fd = inner
                .sessions
                .get(&key.session)
                .and_then(|s| s.payload.as_ref())
                .map(|f| std::os::fd::AsRawFd::as_raw_fd(f))
                .ok_or("payload file not open")?;
            let scratch = inner.scratch.as_mut().ok_or("scratch unavailable")?;
            let reqs = [IoBatchReq {
                fd,
                off: entry.offset,
                addr: scratch.as_mut_slice().as_mut_ptr(),
                len: KV_BLOCK_BYTES as u32,
            }];
            let ring = inner.ring.as_mut().expect("ring checked above");
            let res = ring.read_batches(&reqs, 0)?;
            if res[0].1 != KV_BLOCK_BYTES as i32 {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                Err(format!("KV payload direct read failed: errno {}", -res[0].1))
            } else {
                Ok(())
            }
        } else {
            let f = inner
                .sessions
                .get(&key.session)
                .and_then(|s| s.payload.as_ref())
                .ok_or("payload file not open")?;
            let target: &mut [u8] = if direct {
                inner.scratch.as_mut().ok_or("scratch unavailable")?
            } else {
                dst
            };
            if let Err(e) = f.read_exact_at(target, entry.offset) {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                return Err(format!("KV payload read at {}: {e}", entry.offset));
            }
            Ok(())
        };
        read_result?;
        let verified = if direct {
            let scratch = inner.scratch.as_ref().expect("scratch filled");
            if kv_block_crc32(scratch.as_slice()) != entry.crc32 {
                false
            } else {
                dst.copy_from_slice(scratch.as_slice());
                true
            }
        } else {
            kv_block_crc32(dst) == entry.crc32
        };
        if !verified {
            self.stats.errors.fetch_add(1, Ordering::Relaxed);
            return Err(format!("block {key:?} corrupt (CRC mismatch)"));
        }
        if let Some(s) = inner.sessions.get_mut(&key.session) {
            s.last_active_ns = now_ns();
        }
        Ok(())
    }

    /// Batched read helper (caller holds the lock). Single-session windows
    /// over an O_DIRECT payload go through one batched `io_uring_enter`;
    /// everything else reads per block (buffered direct into the aligned
    /// destinations, or bounced through scratch for O_DIRECT payloads).
    fn read_batch_locked(
        &self,
        inner: &mut Inner,
        keys: &[BlockKey],
        dsts: &mut [AlignedBuf],
    ) -> Result<(), String> {
        for key in keys {
            self.ensure_session_loaded(inner, key.session)?;
        }
        let mut entries = Vec::with_capacity(keys.len());
        for (i, key) in keys.iter().enumerate() {
            let Some(entry) = inner
                .sessions
                .get(&key.session)
                .and_then(|s| s.entries.get(key))
                .copied()
            else {
                return Err(format!("block {key:?} absent (index {i})"));
            };
            entries.push(entry);
        }
        let qd = self.cfg.batch_qd.max(1);
        let mut window = 0usize;
        while window < entries.len() {
            let end = (window + qd).min(entries.len());
            let same_session = entries[window..end]
                .windows(2)
                .all(|w| w[0].key.session == w[1].key.session);
            let direct = inner
                .sessions
                .get(&entries[window].key.session)
                .map(|s| s.payload_direct)
                .unwrap_or(false);
            if direct && same_session && inner.ring.is_some() {
                let fd = inner.sessions[&entries[window].key.session]
                    .payload
                    .as_ref()
                    .map(|f| std::os::fd::AsRawFd::as_raw_fd(f))
                    .ok_or("payload file not open")?;
                let reqs: Vec<IoBatchReq> = entries[window..end]
                    .iter()
                    .zip(dsts[window..end].iter_mut())
                    .map(|(e, d)| IoBatchReq {
                        fd,
                        off: e.offset,
                        addr: d.as_mut_slice().as_mut_ptr(),
                        len: KV_BLOCK_BYTES as u32,
                    })
                    .collect();
                let ring = inner.ring.as_mut().expect("ring checked above");
                let res = ring.read_batches(&reqs, 0)?;
                for (e, (d, (_, r))) in entries[window..end]
                    .iter()
                    .zip(dsts[window..end].iter_mut().zip(res.iter()))
                {
                    if *r != KV_BLOCK_BYTES as i32 {
                        self.stats.errors.fetch_add(1, Ordering::Relaxed);
                        return Err(format!("batched KV read failed: errno {}", -*r));
                    }
                    if kv_block_crc32(d.as_slice()) != e.crc32 {
                        self.stats.errors.fetch_add(1, Ordering::Relaxed);
                        return Err(format!("block {:?} corrupt (CRC mismatch)", e.key));
                    }
                }
            } else {
                for (e_idx, e) in entries[window..end].iter().enumerate() {
                    let dst_idx = window + e_idx;
                    let direct_e = inner
                        .sessions
                        .get(&e.key.session)
                        .map(|s| s.payload_direct)
                        .unwrap_or(false);
                    let f = inner.sessions[&e.key.session]
                        .payload
                        .as_ref()
                        .ok_or("payload file not open")?;
                    if direct_e {
                        let scratch = inner.scratch.as_mut().ok_or("scratch unavailable")?;
                        if let Err(err) = f.read_exact_at(scratch.as_mut_slice(), e.offset) {
                            self.stats.errors.fetch_add(1, Ordering::Relaxed);
                            return Err(format!("KV payload read at {}: {err}", e.offset));
                        }
                        if kv_block_crc32(scratch.as_slice()) != e.crc32 {
                            self.stats.errors.fetch_add(1, Ordering::Relaxed);
                            return Err(format!("block {:?} corrupt (CRC mismatch)", e.key));
                        }
                        dsts[dst_idx].as_mut_slice().copy_from_slice(scratch.as_slice());
                    } else {
                        if let Err(err) = f.read_exact_at(dsts[dst_idx].as_mut_slice(), e.offset) {
                            self.stats.errors.fetch_add(1, Ordering::Relaxed);
                            return Err(format!("KV payload read at {}: {err}", e.offset));
                        }
                        if kv_block_crc32(dsts[dst_idx].as_slice()) != e.crc32 {
                            self.stats.errors.fetch_add(1, Ordering::Relaxed);
                            return Err(format!("block {:?} corrupt (CRC mismatch)", e.key));
                        }
                    }
                }
            }
            window = end;
        }
        for key in keys {
            if let Some(s) = inner.sessions.get_mut(&key.session) {
                s.last_active_ns = now_ns();
            }
        }
        Ok(())
    }

    /// Reap in-flight prefetch completions into staging. Non-blocking peek
    /// first; a bounded wait only while completions remain outstanding.
    fn reap_completions(&self, inner: &mut Inner) -> Result<usize, String> {
        let mut results = match inner.prefetch_ring.as_mut() {
            Some(ring) => ring.poll_peek(inner.inflight.len()),
            None => Vec::new(),
        };
        if results.len() < inner.inflight.len() {
            if let Some(ring) = inner.prefetch_ring.as_mut() {
                results.extend(ring.poll_wait((inner.inflight.len() - results.len()) as u32)?);
            }
        }
        let mut newly = 0usize;
        for (ud, res) in results {
            let Some(rec) = inner.inflight.remove(&ud) else {
                continue;
            };
            let slot_ok = res == KV_BLOCK_BYTES as i32;
            let crc_ok = slot_ok
                && inner.staged[rec.slot]
                    .as_ref()
                    .is_some_and(|b| kv_block_crc32(b.as_slice()) == rec.crc32);
            if !slot_ok || !crc_ok {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                inner.free_slots.push_back(rec.slot);
                continue;
            }
            inner.staged_index.insert(rec.key, rec.slot);
            inner.staged_crc.insert(rec.slot, rec.crc32);
            self.stats.prefetch_completed.fetch_add(1, Ordering::Relaxed);
            newly += 1;
        }
        Ok(newly)
    }

    fn remove_session_locked(&self, inner: &mut Inner, session: u64) -> Result<(), String> {
        let Some(s) = inner.sessions.remove(&session) else {
            return Ok(());
        };
        inner.used_bytes = inner.used_bytes.saturating_sub(s.used_bytes);
        for ext in ["payload", "idx"] {
            let path = self.session_path(session, ext);
            if path.exists() {
                std::fs::remove_file(&path)
                    .map_err(|e| format!("unlink {}: {e}", path.display()))?;
            }
        }
        Ok(())
    }
}

impl KvBlockTransport for NvmeKvBlockStore {
    fn block_bytes(&self) -> usize {
        KV_BLOCK_BYTES
    }

    fn read_into(&self, key: &BlockKey, dst: &mut [u8]) -> Result<(), String> {
        if dst.len() != KV_BLOCK_BYTES {
            return Err(format!(
                "read_into destination is {} bytes, expected {KV_BLOCK_BYTES}",
                dst.len()
            ));
        }
        let started = Instant::now();
        let mut inner = self.inner.lock().expect("kv store poison");
        let result = self.read_one_locked(&mut inner, key, dst);
        self.stats
            .sync_stall_us
            .fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        drop(inner);
        if result.is_ok() {
            self.stats.reads.fetch_add(1, Ordering::Relaxed);
            self.stats
                .read_bytes
                .fetch_add(KV_BLOCK_BYTES as u64, Ordering::Relaxed);
        }
        result
    }

    fn read_batch(&self, keys: &[BlockKey], dsts: &mut [AlignedBuf]) -> Result<(), String> {
        if keys.len() != dsts.len() {
            return Err(format!(
                "read_batch has {} keys but {} destinations",
                keys.len(),
                dsts.len()
            ));
        }
        let started = Instant::now();
        let mut inner = self.inner.lock().expect("kv store poison");
        let result = self.read_batch_locked(&mut inner, keys, dsts);
        self.stats
            .sync_stall_us
            .fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        drop(inner);
        if result.is_ok() {
            self.stats.reads.fetch_add(keys.len() as u64, Ordering::Relaxed);
            self.stats
                .read_bytes
                .fetch_add(keys.len() as u64 * KV_BLOCK_BYTES as u64, Ordering::Relaxed);
        }
        result
    }

    fn prefetch_submit(&self, keys: &[BlockKey]) -> Result<usize, String> {
        let mut guard = self.inner.lock().expect("kv store poison");
        // Shadow the guard with a plain `&mut Inner` so disjoint field
        // borrows (sessions/staged/ring/inflight) check cleanly.
        let inner = &mut *guard;
        // Open every referenced session first so fds are stable for submit.
        let mut wanted: Vec<u64> = Vec::new();
        for key in keys {
            if !inner.sessions.contains_key(&key.session) && !wanted.contains(&key.session) {
                wanted.push(key.session);
            }
        }
        for s in wanted {
            self.ensure_session_loaded(inner, s)?;
        }
        let qd = self.cfg.batch_qd.max(1);
        let mut accepted = 0usize;
        for chunk_keys in keys.chunks(qd) {
            let mut picks: Vec<(BlockKey, usize, u32, u64)> = Vec::new();
            for key in chunk_keys {
                if inner.staged_index.contains_key(key)
                    || inner.inflight.values().any(|r| r.key == *key)
                {
                    continue;
                }
                let Some(entry) = inner
                    .sessions
                    .get(&key.session)
                    .and_then(|s| s.entries.get(key))
                    .copied()
                else {
                    continue; // absent: a later read misses and re-spills
                };
                let Some(slot) = inner.free_slots.pop_front() else {
                    break; // staging full: the step proceeds unprefetched
                };
                picks.push((*key, slot, entry.crc32, entry.offset));
            }
            if picks.is_empty() {
                continue;
            }
            // Contiguous user_data per chunk (base + index), matching the
            // ring's assignment.
            let ud_base = inner.next_ud;
            inner.next_ud = inner.next_ud.wrapping_add(picks.len() as u64);
            let reqs: Vec<IoBatchReq> = picks
                .iter()
                .map(|(key, slot, _, off)| IoBatchReq {
                    fd: inner.sessions[&key.session]
                        .payload
                        .as_ref()
                        .map(|f| std::os::fd::AsRawFd::as_raw_fd(f))
                        .unwrap_or(-1),
                    off: *off,
                    addr: inner.staged[*slot]
                        .as_mut()
                        .expect("free slot holds its buffer")
                        .as_mut_slice()
                        .as_mut_ptr(),
                    len: KV_BLOCK_BYTES as u32,
                })
                .collect();
            if let Some(ring) = inner.prefetch_ring.as_mut() {
                if let Err(e) = ring.submit_read_batches(&reqs, ud_base) {
                    for (_, slot, _, _) in &picks {
                        inner.free_slots.push_back(*slot);
                    }
                    return Err(e);
                }
                for (i, (key, slot, crc, _)) in picks.iter().enumerate() {
                    inner.inflight.insert(
                        ud_base + i as u64,
                        InflightRec {
                            key: *key,
                            slot: *slot,
                            crc32: *crc,
                        },
                    );
                }
            } else {
                // std fallback: synchronous read straight into the staging slot.
                for ((key, slot, crc, off), _req) in picks.iter().zip(reqs.iter()) {
                    let dst = inner.staged[*slot]
                        .as_mut()
                        .expect("free slot holds its buffer")
                        .as_mut_slice();
                    let f = inner.sessions[&key.session]
                        .payload
                        .as_ref()
                        .ok_or("payload file not open")?;
                    f.read_exact_at(dst, *off)
                        .map_err(|e| format!("std prefetch read: {e}"))?;
                    if kv_block_crc32(dst) != *crc {
                        self.stats.errors.fetch_add(1, Ordering::Relaxed);
                        inner.free_slots.push_back(*slot);
                        continue;
                    }
                    inner.staged_index.insert(*key, *slot);
                    inner.staged_crc.insert(*slot, *crc);
                    self.stats.prefetch_completed.fetch_add(1, Ordering::Relaxed);
                }
            }
            accepted += picks.len();
        }
        self.stats
            .prefetch_issued
            .fetch_add(accepted as u64, Ordering::Relaxed);
        Ok(accepted)
    }

    fn prefetch_poll(&self) -> Result<usize, String> {
        let mut inner = self.inner.lock().expect("kv store poison");
        self.reap_completions(&mut inner)
    }

    fn take_staged(&self, key: &BlockKey) -> Option<StagedBlock> {
        let mut guard = self.inner.lock().expect("kv store poison");
        let inner = &mut *guard;
        let slot = *inner.staged_index.get(key)?;
        let crc = *inner.staged_crc.get(&slot)?;
        // Clone out and recycle the slot immediately: the ring never loses
        // capacity, and the extra 32 KiB memcpy (~µs) is noise next to the
        // H2D the engine is about to issue.
        let clone = inner.staged[slot].as_ref().map(|b| b.clone())?;
        inner.staged_index.remove(key);
        inner.staged_crc.remove(&slot);
        inner.free_slots.push_back(slot);
        Some(StagedBlock {
            key: *key,
            buf: clone,
            crc32: crc,
        })
    }

    fn write_once(&self, key: &BlockKey, src: &[u8]) -> Result<(), String> {
        if src.len() != KV_BLOCK_BYTES {
            return Err(format!(
                "write_once source is {} bytes, expected {KV_BLOCK_BYTES}",
                src.len()
            ));
        }
        let mut guard = self.inner.lock().expect("kv store poison");
        let inner = &mut *guard;
        if self.cfg.quota_bytes > 0
            && inner.used_bytes.saturating_add(KV_BLOCK_BYTES as u64) > self.cfg.quota_bytes
        {
            self.stats.errors.fetch_add(1, Ordering::Relaxed);
            return Err("KV NVMe quota exceeded".into());
        }
        self.session_mut_locked(inner, key.session)?;
        {
            let s = inner.sessions.get(&key.session).expect("opened above");
            if s.entries.contains_key(key) {
                return Err(format!(
                    "write_once: block {key:?} already exists (write-once; bump the generation)"
                ));
            }
        }
        let offset = {
            let s = inner.sessions.get(&key.session).expect("opened above");
            s.payload_len
        };
        let crc = kv_block_crc32(src);
        self.write_payload_locked(inner, key.session, offset, src)?;
        {
            let s = inner.sessions.get_mut(&key.session).expect("opened above");
            s.payload_len += KV_BLOCK_BYTES as u64;
            s.used_bytes += KV_BLOCK_BYTES as u64;
            s.last_active_ns = now_ns();
        }
        inner.used_bytes += KV_BLOCK_BYTES as u64;
        let entry = IdxEntry {
            key: *key,
            offset,
            crc32: crc,
            len: KV_BLOCK_BYTES as u32,
        };
        let entry_bytes = entry.encode();
        {
            let s = inner.sessions.get_mut(&key.session).expect("opened above");
            if let Err(e) = s.idx.write_all_at(&entry_bytes, s.idx_len) {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                return Err(format!("append KV index entry for {key:?}: {e}"));
            }
            s.idx_len += IDX_ENTRY_BYTES as u64;
            s.entries.insert(*key, entry);
        }
        self.stats.writes.fetch_add(1, Ordering::Relaxed);
        self.stats
            .write_bytes
            .fetch_add(KV_BLOCK_BYTES as u64, Ordering::Relaxed);
        Ok(())
    }

    fn contains(&self, key: &BlockKey) -> bool {
        let mut guard = self.inner.lock().expect("kv store poison");
        let inner = &mut *guard;
        if self.ensure_session_loaded(inner, key.session).is_err() {
            return false;
        }
        inner
            .sessions
            .get(&key.session)
            .is_some_and(|s| s.entries.contains_key(key))
    }

    fn drop_session(&self, session: u64) -> Result<(), String> {
        let mut inner = self.inner.lock().expect("kv store poison");
        self.remove_session_locked(&mut inner, session)
    }

    fn sweep_sessions_older_than(&self, max_age: Duration) -> Result<usize, String> {
        let cutoff = now_ns().saturating_sub(max_age.as_nanos() as u64);
        let mut guard = self.inner.lock().expect("kv store poison");
        let inner = &mut *guard;
        let victims: Vec<u64> = inner
            .sessions
            .iter()
            .filter(|(s, st)| {
                st.last_active_ns < cutoff
                    && !inner.inflight.values().any(|r| r.key.session == **s)
                    && !inner.staged_index.keys().any(|k| k.session == **s)
            })
            .map(|(s, _)| *s)
            .collect();
        let mut removed = 0;
        for s in victims {
            if self.remove_session_locked(inner, s).is_ok() {
                removed += 1;
            }
        }
        Ok(removed)
    }

    fn stats(&self) -> TransportStats {
        let inner = self.inner.lock().expect("kv store poison");
        let (sqes, cqes) = inner
            .ring
            .as_ref()
            .map(|r| (r.sqes_submitted, r.cqes_completed))
            .unwrap_or((0, 0));
        TransportStats {
            reads: self.stats.reads.load(Ordering::Relaxed),
            read_bytes: self.stats.read_bytes.load(Ordering::Relaxed),
            writes: self.stats.writes.load(Ordering::Relaxed),
            write_bytes: self.stats.write_bytes.load(Ordering::Relaxed),
            sync_stall_us: self.stats.sync_stall_us.load(Ordering::Relaxed),
            prefetch_issued: self.stats.prefetch_issued.load(Ordering::Relaxed),
            prefetch_completed: self.stats.prefetch_completed.load(Ordering::Relaxed),
            errors: self.stats.errors.load(Ordering::Relaxed),
            sqes,
            cqes,
        }
    }

    fn flush(&self) {
        // Cache posture (VISION.md ledger contract): block data is regenerable
        // and never fsync'd on the hot path; the manifest was fsync'd at
        // creation. Stage 1 has no background writer, so there is nothing to
        // join.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_sha() -> String {
        "a".repeat(64)
    }
    fn ledger_sha() -> String {
        "b".repeat(64)
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("askel-kv-nvme-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn key(session: u64, slot: u32, page: u32, generation: u32) -> BlockKey {
        BlockKey {
            session,
            kv_slot: slot,
            page,
            generation,
        }
    }

    fn pattern(seed: u8) -> Vec<u8> {
        (0..KV_BLOCK_BYTES)
            .map(|i| seed.wrapping_mul((i as u8).wrapping_add(7)) ^ (i as u8))
            .collect()
    }

    fn open_store(dir: &Path) -> NvmeKvBlockStore {
        NvmeKvBlockStore::open(dir, &model_sha(), &ledger_sha(), NvmeStoreConfig::default())
            .expect("store opens")
    }

    #[test]
    fn store_roundtrip_manifest_and_blocks() {
        let dir = temp_dir("roundtrip");
        let store = open_store(&dir);
        assert!(dir.join("manifest.json").is_file());
        let mut written = Vec::new();
        for i in 0..64u32 {
            let k = key(7, i % 13, i, 0);
            let data = pattern(i as u8 + 1);
            store.write_once(&k, &data).expect("write_once");
            written.push((k, data));
        }
        for (k, data) in &written {
            assert!(store.contains(k));
            let mut back = AlignedBuf::new().expect("aligned");
            store.read_into(k, back.as_mut_slice()).expect("read_into");
            assert_eq!(back.as_slice(), data.as_slice());
        }
        // Absent key is an error, not partial data.
        let mut dst = vec![0u8; KV_BLOCK_BYTES];
        assert!(store.read_into(&key(7, 0, 9999, 0), &mut dst).is_err());
        let st = store.stats();
        assert_eq!(st.writes, 64);
        assert_eq!(st.reads, 64);
        assert_eq!(st.errors, 0);
        assert_eq!(store.used_bytes(), 64 * KV_BLOCK_BYTES as u64);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_manifest_model_and_ledger_sha_rejected() {
        let dir = temp_dir("stale-manifest");
        let store = open_store(&dir);
        store.write_once(&key(1, 0, 0, 0), &pattern(1)).expect("write");
        drop(store);
        let other_model =
            NvmeKvBlockStore::open(&dir, &"c".repeat(64), &ledger_sha(), NvmeStoreConfig::default());
        assert!(other_model.is_err(), "model sha mismatch must refuse");
        assert!(other_model.unwrap_err().contains("stale KV cache manifest"));
        let other_ledger =
            NvmeKvBlockStore::open(&dir, &model_sha(), &"d".repeat(64), NvmeStoreConfig::default());
        assert!(other_ledger.is_err(), "ledger sha mismatch must refuse");
        // Same identity reopens and still sees the old block.
        let reopened = open_store(&dir);
        assert!(reopened.contains(&key(1, 0, 0, 0)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_once_generation_keys_never_collide() {
        let dir = temp_dir("generations");
        let store = open_store(&dir);
        let k0 = key(3, 2, 17, 0);
        let k1 = key(3, 2, 17, 1);
        let d0 = pattern(11);
        let d1 = pattern(22);
        store.write_once(&k0, &d0).expect("gen 0");
        store.write_once(&k1, &d1).expect("gen 1");
        assert!(store
            .write_once(&k0, &pattern(99))
            .is_err(), "write-once rejects an existing key");
        let mut b0 = vec![0u8; KV_BLOCK_BYTES];
        let mut b1 = vec![0u8; KV_BLOCK_BYTES];
        store.read_into(&k0, &mut b0).expect("read gen 0");
        store.read_into(&k1, &mut b1).expect("read gen 1");
        assert_eq!(b0, d0, "generation 0 bytes unchanged after gen 1 append");
        assert_eq!(b1, d1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_payload_crc_detected_as_miss() {
        let dir = temp_dir("corrupt");
        let store = open_store(&dir);
        let k = key(5, 1, 3, 0);
        store.write_once(&k, &pattern(42)).expect("write");
        drop(store);
        // Flip one payload byte behind the store's back.
        let payload = dir.join("sessions").join(format!("{:016x}.payload", 5u64));
        let mut raw = std::fs::read(&payload).expect("read payload");
        raw[KV_BLOCK_BYTES / 2] ^= 0xFF;
        std::fs::write(&payload, &raw).expect("write payload");
        let reopened = open_store(&dir);
        assert!(reopened.contains(&k), "index still lists the block");
        let mut dst = vec![0u8; KV_BLOCK_BYTES];
        let err = reopened.read_into(&k, &mut dst).unwrap_err();
        assert!(err.contains("corrupt"), "CRC mismatch surfaces as corrupt: {err}");
        assert!(reopened.stats().errors >= 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn torn_payload_tail_recovers_intact_prefix() {
        // V73: a crash mid-append leaves a partial trailing block + idx record.
        // Reopen must truncate the tail and keep the intact prefix usable, not
        // refuse the whole session.
        let dir = temp_dir("torn-tail");
        let store = open_store(&dir);
        let k0 = key(13, 0, 0, 0);
        let k1 = key(13, 0, 1, 0);
        store.write_once(&k0, &pattern(1)).expect("write k0");
        store.write_once(&k1, &pattern(2)).expect("write k1");
        drop(store);
        let payload = dir.join("sessions").join(format!("{:016x}.payload", 13u64));
        let mut raw = std::fs::read(&payload).expect("read payload");
        raw.extend_from_slice(&[0xAB; 100]); // partial third block
        std::fs::write(&payload, &raw).expect("append torn tail");
        let idx = dir.join("sessions").join(format!("{:016x}.idx", 13u64));
        let mut iraw = std::fs::read(&idx).expect("read idx");
        iraw.extend_from_slice(&[0xCD; 5]); // partial idx record
        std::fs::write(&idx, &iraw).expect("append torn idx");
        let reopened = open_store(&dir);
        assert!(reopened.contains(&k0) && reopened.contains(&k1), "intact prefix survives");
        let mut b0 = vec![0u8; KV_BLOCK_BYTES];
        let mut b1 = vec![0u8; KV_BLOCK_BYTES];
        reopened.read_into(&k0, &mut b0).expect("read k0 after recovery");
        reopened.read_into(&k1, &mut b1).expect("read k1 after recovery");
        assert_eq!(b0, pattern(1));
        assert_eq!(b1, pattern(2));
        assert_eq!(reopened.used_bytes(), 2 * KV_BLOCK_BYTES as u64);
        // A fresh write appends at the cleaned boundary and reads back.
        let k2 = key(13, 0, 2, 0);
        reopened.write_once(&k2, &pattern(3)).expect("write after recovery");
        let mut b2 = vec![0u8; KV_BLOCK_BYTES];
        reopened.read_into(&k2, &mut b2).expect("read k2");
        assert_eq!(b2, pattern(3));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn std_buffered_mode_roundtrip_uses_exact_io() {
        // V73: the buffered (non-O_DIRECT) path uses write_all_at/read_exact_at,
        // so a short write/read errors instead of silently advancing the index.
        let dir = temp_dir("std-mode");
        let store = NvmeKvBlockStore::open(
            &dir,
            &model_sha(),
            &ledger_sha(),
            NvmeStoreConfig { direct_io: false, ..Default::default() },
        )
        .expect("open std store");
        let k = key(14, 0, 0, 0);
        store.write_once(&k, &pattern(9)).expect("std write");
        let mut b = vec![0u8; KV_BLOCK_BYTES];
        store.read_into(&k, &mut b).expect("std read");
        assert_eq!(b, pattern(9));
        assert!(store.read_into(&key(14, 0, 999, 0), &mut b).is_err(), "absent key errors");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn orphan_file_sweep_skips_loaded_sessions() {
        // V73: the disk-orphan sweep removes stale unloaded session files but
        // never a loaded session (a live branch/fork may reference its blocks).
        let dir = temp_dir("orphan-sweep");
        let store = open_store(&dir);
        let ka = key(21, 0, 0, 0);
        store.write_once(&ka, &pattern(5)).expect("write loaded session");
        let orphan = dir.join("sessions").join(format!("{:016x}.payload", 999u64));
        std::fs::write(&orphan, vec![0u8; KV_BLOCK_BYTES]).expect("create orphan");
        let f = std::fs::OpenOptions::new().write(true).open(&orphan).expect("open orphan");
        f.set_modified(std::time::UNIX_EPOCH).expect("age orphan");
        drop(f);
        let removed = store.sweep_orphan_files_older_than(Duration::from_secs(0)).expect("sweep");
        assert!(removed >= 1, "orphan removed");
        assert!(!orphan.exists(), "orphan file gone");
        assert!(store.contains(&ka), "loaded session survives");
        let mut b = vec![0u8; KV_BLOCK_BYTES];
        store.read_into(&ka, &mut b).expect("loaded session intact");
        assert_eq!(b, pattern(5));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prefetch_submit_poll_take_roundtrip() {
        let dir = temp_dir("prefetch");
        let store = open_store(&dir);
        let keys: Vec<BlockKey> = (0..8u32).map(|i| key(9, i % 4, i, 0)).collect();
        for (i, k) in keys.iter().enumerate() {
            store.write_once(k, &pattern(i as u8 + 3)).expect("write");
        }
        let accepted = store.prefetch_submit(&keys).expect("submit");
        assert_eq!(accepted, 8);
        let reaped = store.prefetch_poll().expect("poll");
        assert_eq!(reaped, 8);
        for (i, k) in keys.iter().enumerate() {
            let staged = store.take_staged(k).expect("staged hit");
            assert_eq!(staged.key, *k);
            assert_eq!(staged.buf.as_slice(), pattern(i as u8 + 3).as_slice());
        }
        // The slots are recycled: a second submit/poll/take still works.
        let again = store.prefetch_submit(&keys[..2]).expect("resubmit");
        assert_eq!(again, 2);
        assert_eq!(store.prefetch_poll().expect("poll2"), 2);
        assert!(store.take_staged(&keys[0]).is_some());
        assert!(store.take_staged(&keys[0]).is_none(), "take consumes once");
        let st = store.stats();
        assert_eq!(st.prefetch_issued, 10);
        assert_eq!(st.prefetch_completed, 10);
        assert_eq!(st.errors, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_read_while_prefetch_inflight_keeps_completion_streams_disjoint() {
        // V73 regression: a synchronous read must not consume an in-flight
        // prefetch CQE (and vice versa). On a shared ring the sync read steals
        // a prefetch completion -> CRC over stale scratch -> spurious "corrupt",
        // and the orphaned inflight record makes the next prefetch_poll block
        // forever in io_uring_enter(GETEVENTS). A dedicated prefetch ring keeps
        // the two streams disjoint.
        let dir = temp_dir("prefetch-sync-interleave");
        let store = open_store(&dir);
        let ka = key(11, 0, 0, 0);
        let da = pattern(101);
        store.write_once(&ka, &da).expect("write A");
        let ks: Vec<BlockKey> = (0..8u32).map(|i| key(11, 0, i + 1, 0)).collect();
        for (i, k) in ks.iter().enumerate() {
            store.write_once(k, &pattern(i as u8 + 1)).expect("write prefetch block");
        }
        for _ in 0..8 {
            let accepted = store.prefetch_submit(&ks).expect("submit prefetch");
            assert_eq!(accepted, 8, "all 8 blocks accepted for prefetch");
            // Let the prefetch CQEs publish into the completion ring before the
            // sync read runs, so a shared ring would deterministically steal one.
            std::thread::sleep(std::time::Duration::from_millis(2));
            let mut back = AlignedBuf::new().expect("aligned");
            store
                .read_into(&ka, back.as_mut_slice())
                .expect("sync read A while prefetch inflight");
            assert_eq!(back.as_slice(), da.as_slice(), "A bytes intact");
            let reaped = store.prefetch_poll().expect("poll prefetch");
            assert_eq!(reaped, 8, "every prefetch completion reaped");
            for (i, k) in ks.iter().enumerate() {
                let staged = store.take_staged(k).expect("staged hit");
                assert_eq!(staged.buf.as_slice(), pattern(i as u8 + 1).as_slice());
            }
        }
        assert_eq!(store.stats().errors, 0, "no spurious CRC corruption");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_batch_roundtrip_and_absent_key() {
        let dir = temp_dir("read-batch");
        let store = open_store(&dir);
        let keys: Vec<BlockKey> = (0..6u32).map(|i| key(11, 0, i, 0)).collect();
        for (i, k) in keys.iter().enumerate() {
            store.write_once(k, &pattern(i as u8 + 5)).expect("write");
        }
        let mut dsts: Vec<AlignedBuf> = (0..6)
            .map(|_| AlignedBuf::new().expect("aligned"))
            .collect();
        store.read_batch(&keys, &mut dsts).expect("batch read");
        for (i, d) in dsts.iter().enumerate() {
            assert_eq!(d.as_slice(), pattern(i as u8 + 5).as_slice());
        }
        let mut bad_keys = keys.clone();
        bad_keys[2] = key(11, 0, 999, 0);
        assert!(
            store.read_batch(&bad_keys, &mut dsts).is_err(),
            "absent key fails the batch"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn quota_rejects_and_drop_session_unlinks() {
        let dir = temp_dir("quota");
        let store = NvmeKvBlockStore::open(
            &dir,
            &model_sha(),
            &ledger_sha(),
            NvmeStoreConfig {
                quota_bytes: (KV_BLOCK_BYTES * 2) as u64,
                ..Default::default()
            },
        )
        .expect("store opens");
        store.write_once(&key(1, 0, 0, 0), &pattern(1)).expect("first write fits");
        store.write_once(&key(1, 0, 1, 0), &pattern(2)).expect("second write fits");
        let err = store
            .write_once(&key(1, 0, 2, 0), &pattern(3))
            .unwrap_err();
        assert!(err.contains("quota"), "quota exceeded: {err}");
        store.drop_session(1).expect("drop session");
        assert!(!dir
            .join("sessions")
            .join(format!("{:016x}.payload", 1u64))
            .exists());
        assert_eq!(store.used_bytes(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sweep_removes_idle_sessions_only() {
        let dir = temp_dir("sweep");
        let store = open_store(&dir);
        store.write_once(&key(21, 0, 0, 0), &pattern(1)).expect("write");
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(
            store.sweep_sessions_older_than(Duration::ZERO).expect("sweep"),
            1,
            "an idle session is swept"
        );
        assert!(!store.contains(&key(21, 0, 0, 0)));
        store.write_once(&key(22, 0, 0, 0), &pattern(2)).expect("write 2");
        assert_eq!(
            store
                .sweep_sessions_older_than(Duration::from_secs(3600))
                .expect("sweep"),
            0,
            "a fresh session survives"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unopenable_dir_fails_cleanly() {
        // A regular file where a directory is expected: ENOTDIR even for root.
        let dir = temp_dir("notdir");
        std::fs::write(&dir, b"i am not a directory").expect("write file");
        let res = NvmeKvBlockStore::open(
            &dir,
            &model_sha(),
            &ledger_sha(),
            NvmeStoreConfig::default(),
        );
        assert!(res.is_err());
        let _ = std::fs::remove_file(&dir);
    }

    #[test]
    fn reopen_indexes_existing_blocks_and_appends_after_reload() {
        let dir = temp_dir("reopen");
        {
            let store = open_store(&dir);
            store.write_once(&key(31, 4, 9, 2), &pattern(77)).expect("write");
            store.write_once(&key(31, 4, 10, 0), &pattern(78)).expect("write");
        }
        let store = open_store(&dir);
        assert!(store.contains(&key(31, 4, 9, 2)));
        let mut back = vec![0u8; KV_BLOCK_BYTES];
        store.read_into(&key(31, 4, 10, 0), &mut back).expect("read");
        assert_eq!(back, pattern(78));
        // A third append lands after the reloaded payload_len, not over data.
        store.write_once(&key(31, 4, 11, 0), &pattern(79)).expect("append after reload");
        let mut b9 = vec![0u8; KV_BLOCK_BYTES];
        store.read_into(&key(31, 4, 9, 2), &mut b9).expect("reread gen");
        assert_eq!(b9, pattern(77));
        let _ = std::fs::remove_dir_all(&dir);
    }
}