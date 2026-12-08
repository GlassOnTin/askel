//! Tiered content-addressed immutable slab store (`DDR5 mmap(MADV_HUGEPAGE)` + async NVMe disk).
//!
//! Every KV-cache page, SSM hidden-state tensor, or multimodal binary span is addressed by its
//! SHA-256 content digest. Arenas are mapped strictly `PROT_READ | PROT_WRITE` (never executable,
//! preserving process-wide `W^X`), advised with `MADV_HUGEPAGE` for 2 MiB THP backing, and
//! persisted asynchronously to an NVMe directory via a dedicated background writer thread.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};

use crate::io_uring::IoUring;
use crate::sha256::{digest_to_hex, sha256_bytes, Sha256Digest};

#[cfg(unix)]
const PROT_READ: i32 = 0x1;
#[cfg(unix)]
const PROT_WRITE: i32 = 0x2;
#[cfg(unix)]
const MAP_PRIVATE: i32 = 0x02;
#[cfg(target_os = "linux")]
const MAP_ANONYMOUS: i32 = 0x20;
#[cfg(all(unix, not(target_os = "linux")))]
const MAP_ANONYMOUS: i32 = 0x1000;
#[cfg(target_os = "linux")]
const MADV_HUGEPAGE: i32 = 14;
const MAP_FAILED: *mut u8 = usize::MAX as *mut u8;

#[cfg(unix)]
unsafe extern "C" {
    fn mmap(
        addr: *mut u8,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut u8;
    fn munmap(addr: *mut u8, length: usize) -> i32;
    #[cfg(target_os = "linux")]
    fn madvise(addr: *mut u8, length: usize, advice: i32) -> i32;
}

#[cfg(windows)]
const MEM_COMMIT_RESERVE: u32 = 0x0000_1000 | 0x0000_2000;
#[cfg(windows)]
const MEM_RELEASE: u32 = 0x0000_8000;
#[cfg(windows)]
const PAGE_READWRITE: u32 = 0x04;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(addr: *mut u8, size: usize, alloc_type: u32, protect: u32) -> *mut u8;
    fn VirtualFree(addr: *mut u8, size: usize, free_type: u32) -> i32;
}

/// Content-addressed immutable slab identifier (`SHA-256` digest).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlabId(pub Sha256Digest);

impl SlabId {
    pub fn to_hex(&self) -> String {
        digest_to_hex(&self.0)
    }

    pub fn short_hex(&self) -> String {
        let h = self.to_hex();
        h[..16].to_string()
    }

    pub fn from_hex(hex: &str) -> Result<Self, String> {
        let b = hex.as_bytes();
        if b.len() != 64 {
            return Err(format!("invalid SlabId hex length {} (expected 64)", b.len()));
        }
        let mut out = [0u8; 32];
        for i in 0..32 {
            let hi = hex_nibble(b[i * 2])?;
            let lo = hex_nibble(b[i * 2 + 1])?;
            out[i] = (hi << 4) | lo;
        }
        Ok(SlabId(out))
    }
}

fn hex_nibble(c: u8) -> Result<u8, String> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(format!("invalid hex byte 0x{c:02x}")),
    }
}

/// Logical tag distinguishing KV pages, SSM hidden states, and multimodal binary spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabKind {
    KvPage,
    SsmState,
    VisionPatch,
    BinaryBlob,
}

impl SlabKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            SlabKind::KvPage => "kv_page",
            SlabKind::SsmState => "ssm_state",
            SlabKind::VisionPatch => "vision_patch",
            SlabKind::BinaryBlob => "binary_blob",
        }
    }
}

/// Single `mmap(PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS)` + `MADV_HUGEPAGE` DDR5 arena.
struct HugepageArena {
    base: *mut u8,
    capacity: usize,
    used: usize,
    madv_hugepage_ok: bool,
}

// SAFETY: `HugepageArena` owns its anonymous `mmap` region exclusively; access is synchronized
// through `SlabStore`'s `Mutex<SlabInner>` and immutable slices live until arena drop.
unsafe impl Send for HugepageArena {}

impl HugepageArena {
    fn new(capacity: usize) -> Result<Self, String> {
        let align_2m = 2 * 1024 * 1024;
        let cap = capacity.max(align_2m).div_ceil(align_2m) * align_2m;
        #[cfg(unix)]
        let (ptr, madv_ok) = {
            let p = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    cap,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if p == MAP_FAILED || p.is_null() {
                return Err(format!("mmap({cap} bytes) failed"));
            }
            #[cfg(target_os = "linux")]
            let ok = unsafe { madvise(p, cap, MADV_HUGEPAGE) } == 0;
            #[cfg(not(target_os = "linux"))]
            let ok = false;
            (p, ok)
        };
        #[cfg(windows)]
        let (ptr, madv_ok) = {
            let p = unsafe {
                VirtualAlloc(std::ptr::null_mut(), cap, MEM_COMMIT_RESERVE, PAGE_READWRITE)
            };
            if p.is_null() {
                return Err(format!("VirtualAlloc({cap} bytes) failed"));
            }
            (p, false)
        };
        Ok(Self {
            base: ptr,
            capacity: cap,
            used: 0,
            madv_hugepage_ok: madv_ok,
        })
    }

    fn try_alloc(&mut self, len: usize) -> Option<(usize, *mut u8)> {
        // 64-byte cacheline / AVX-512 alignment
        let aligned_used = (self.used + 63) & !63;
        let end = aligned_used.checked_add(len)?;
        if end > self.capacity {
            return None;
        }
        self.used = end;
        Some((aligned_used, unsafe { self.base.add(aligned_used) }))
    }

    unsafe fn slice(&self, offset: usize, len: usize) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.base.add(offset), len) }
    }
}

impl Drop for HugepageArena {
    fn drop(&mut self) {
        if !self.base.is_null() && self.base != MAP_FAILED {
            #[cfg(unix)]
            unsafe {
                let _ = munmap(self.base, self.capacity);
            }
            #[cfg(windows)]
            unsafe {
                let _ = VirtualFree(self.base, 0, MEM_RELEASE);
            }
        }
    }
}

struct SlabRecord {
    arena_idx: usize,
    offset: usize,
    len: usize,
    kind: SlabKind,
    refcount: usize,
    persisted_nvme: bool,
}

struct FreeSlot {
    arena_idx: usize,
    offset: usize,
    len: usize,
}

enum PersistMsg {
    Write { id: SlabId, data: Vec<u8> },
    Flush(mpsc::Sender<()>),
    Shutdown,
}

struct SlabInner {
    arenas: Vec<HugepageArena>,
    arena_chunk_bytes: usize,
    slabs: HashMap<SlabId, SlabRecord>,
    free_slots: Vec<FreeSlot>,
    reclaimed_slabs: u64,
    reclaimed_bytes: u64,
    dedup_hits: u64,
    nvme_loads: u64,
}

#[derive(Debug, Clone)]
pub struct SlabStoreStats {
    pub arena_count: usize,
    pub arena_total_bytes: usize,
    pub madv_hugepage_arenas: usize,
    pub live_slab_count: usize,
    pub live_unique_bytes: usize,
    pub total_ref_count: usize,
    pub dedup_hits: u64,
    pub reclaimed_slabs: u64,
    pub reclaimed_bytes: u64,
    pub nvme_persisted_slabs: u64,
    pub nvme_loads: u64,
    pub nvme_dir: Option<String>,
    pub io_uring_active: bool,
    pub io_uring_sqes: u64,
    pub io_uring_cqes: u64,
}

/// Content-addressed tiered DDR5 hugepage + raw Linux `io_uring` async NVMe slab store.
pub struct SlabStore {
    inner: Mutex<SlabInner>,
    nvme_dir: Option<PathBuf>,
    persist_tx: Option<mpsc::Sender<PersistMsg>>,
    persist_thread: Mutex<Option<JoinHandle<()>>>,
    read_ring: Mutex<Option<IoUring>>,
    nvme_persisted_count: Arc<AtomicU64>,
    io_uring_active: Arc<AtomicBool>,
    io_uring_sqes: Arc<AtomicU64>,
    io_uring_cqes: Arc<AtomicU64>,
}

impl SlabStore {
    /// Create a new slab store backed by `arena_chunk_bytes`-sized `mmap(MADV_HUGEPAGE)` DDR5
    /// arenas and optional raw Linux `io_uring` asynchronous NVMe persistence in `nvme_dir`.
    pub fn new(arena_chunk_bytes: usize, nvme_dir: Option<PathBuf>) -> Result<Self, String> {
        let initial_arena = HugepageArena::new(arena_chunk_bytes)?;
        let nvme_persisted_count = Arc::new(AtomicU64::new(0));
        let io_uring_active = Arc::new(AtomicBool::new(false));
        let io_uring_sqes = Arc::new(AtomicU64::new(0));
        let io_uring_cqes = Arc::new(AtomicU64::new(0));
        let read_ring = if nvme_dir.is_some() {
            IoUring::new(32).ok()
        } else {
            None
        };
        if read_ring.is_some() {
            io_uring_active.store(true, Ordering::Relaxed);
        }

        let (persist_tx, persist_thread) = if let Some(ref dir) = nvme_dir {
            fs::create_dir_all(dir)
                .map_err(|e| format!("failed to create NVMe slab dir {}: {e}", dir.display()))?;
            let (tx, rx) = mpsc::channel::<PersistMsg>();
            let dir_owned = dir.clone();
            let persisted_counter = Arc::clone(&nvme_persisted_count);
            let uring_flag = Arc::clone(&io_uring_active);
            let sqe_cnt = Arc::clone(&io_uring_sqes);
            let cqe_cnt = Arc::clone(&io_uring_cqes);
            let handle = thread::Builder::new()
                .name("askel-iouring-nvme".into())
                .spawn(move || {
                    let mut ring = IoUring::new(64).ok();
                    if ring.is_some() {
                        uring_flag.store(true, Ordering::Relaxed);
                    }
                    while let Ok(msg) = rx.recv() {
                        match msg {
                            PersistMsg::Write { id, data } => {
                                let final_path = slab_disk_path(&dir_owned, &id);
                                if !final_path.exists() {
                                    let tmp_path = dir_owned.join(format!("{}.tmp", id.to_hex()));
                                    if let Ok(mut f) = fs::File::create(&tmp_path) {
                                        let write_ok = if let Some(ref mut r) = ring {
                                            let s0 = r.sqes_submitted;
                                            let c0 = r.cqes_completed;
                                            let ok = r.write_file_and_fsync(&f, &data).is_ok();
                                            sqe_cnt.fetch_add(r.sqes_submitted - s0, Ordering::Relaxed);
                                            cqe_cnt.fetch_add(r.cqes_completed - c0, Ordering::Relaxed);
                                            ok
                                        } else {
                                            f.write_all(&data).is_ok() && f.sync_data().is_ok()
                                        };
                                        drop(f);
                                        if write_ok && fs::rename(&tmp_path, &final_path).is_ok() {
                                            persisted_counter.fetch_add(1, Ordering::Relaxed);
                                        }
                                    }
                                }
                            }
                            PersistMsg::Flush(ack) => {
                                let _ = ack.send(());
                            }
                            PersistMsg::Shutdown => break,
                        }
                    }
                })
                .map_err(|e| format!("failed to spawn io_uring NVMe slab writer: {e}"))?;
            (Some(tx), Some(handle))
        } else {
            (None, None)
        };

        Ok(Self {
            inner: Mutex::new(SlabInner {
                arenas: vec![initial_arena],
                arena_chunk_bytes,
                slabs: HashMap::new(),
                free_slots: Vec::new(),
                reclaimed_slabs: 0,
                reclaimed_bytes: 0,
                dedup_hits: 0,
                nvme_loads: 0,
            }),
            nvme_dir,
            persist_tx,
            persist_thread: Mutex::new(persist_thread),
            read_ring: Mutex::new(read_ring),
            nvme_persisted_count,
            io_uring_active,
            io_uring_sqes,
            io_uring_cqes,
        })
    }

    /// Insert or deduplicate an immutable slab in DDR5 hugepage memory (refcount += 1) and
    /// enqueue asynchronous NVMe persistence.
    pub fn put(&self, kind: SlabKind, data: &[u8]) -> Result<SlabId, String> {
        let id = SlabId(sha256_bytes(data));
        let mut inner = self.inner.lock().map_err(|_| "slab store poisoned".to_string())?;
        if let Some(rec) = inner.slabs.get_mut(&id) {
            rec.refcount += 1;
            inner.dedup_hits += 1;
            return Ok(id);
        }

        let (arena_idx, offset, dst_ptr) = Self::alloc_slot_locked(&mut inner, data.len())?;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr, data.len());
        }
        let has_nvme = self.persist_tx.is_some();
        inner.slabs.insert(
            id,
            SlabRecord {
                arena_idx,
                offset,
                len: data.len(),
                kind,
                refcount: 1,
                persisted_nvme: has_nvme,
            },
        );
        drop(inner);

        if let Some(ref tx) = self.persist_tx {
            let _ = tx.send(PersistMsg::Write {
                id,
                data: data.to_vec(),
            });
        }
        Ok(id)
    }

    fn alloc_slot_locked(
        inner: &mut SlabInner,
        len: usize,
    ) -> Result<(usize, usize, *mut u8), String> {
        // Reuse an exact-size reclaimed slot first (common for fixed KV pages / SSM tensors)
        if let Some(pos) = inner.free_slots.iter().position(|s| s.len == len) {
            let slot = inner.free_slots.swap_remove(pos);
            let ptr = unsafe { inner.arenas[slot.arena_idx].base.add(slot.offset) };
            return Ok((slot.arena_idx, slot.offset, ptr));
        }
        let last_idx = inner.arenas.len() - 1;
        if let Some((off, ptr)) = inner.arenas[last_idx].try_alloc(len) {
            return Ok((last_idx, off, ptr));
        }
        let next_cap = inner.arena_chunk_bytes.max(len + 64);
        let mut new_arena = HugepageArena::new(next_cap)?;
        let (off, ptr) = new_arena
            .try_alloc(len)
            .ok_or_else(|| format!("slab len {len} exceeds newly allocated arena"))?;
        inner.arenas.push(new_arena);
        Ok((inner.arenas.len() - 1, off, ptr))
    }

    /// Increment reference count for an existing slab during O(1) CoW `fork()`.
    pub fn retain(&self, id: SlabId) -> Result<(), String> {
        let mut inner = self.inner.lock().map_err(|_| "slab store poisoned".to_string())?;
        let rec = inner
            .slabs
            .get_mut(&id)
            .ok_or_else(|| format!("retain: missing slab {}", id.short_hex()))?;
        rec.refcount += 1;
        Ok(())
    }

    /// Decrement reference count during `rollback()` or GC; reclaims the DDR5 slot immediately
    /// when `refcount == 0`.
    pub fn release(&self, id: SlabId) -> Result<bool, String> {
        let mut inner = self.inner.lock().map_err(|_| "slab store poisoned".to_string())?;
        let should_remove = match inner.slabs.get_mut(&id) {
            Some(rec) => {
                rec.refcount = rec.refcount.saturating_sub(1);
                rec.refcount == 0
            }
            None => return Ok(false),
        };
        if should_remove {
            if let Some(rec) = inner.slabs.remove(&id) {
                inner.reclaimed_slabs += 1;
                inner.reclaimed_bytes += rec.len as u64;
                inner.free_slots.push(FreeSlot {
                    arena_idx: rec.arena_idx,
                    offset: rec.offset,
                    len: rec.len,
                });
            }
            return Ok(true);
        }
        Ok(false)
    }

    fn read_nvme_file(&self, path: &Path) -> Result<Vec<u8>, String> {
        let f = fs::File::open(path)
            .map_err(|e| format!("failed to open NVMe slab {}: {e}", path.display()))?;
        let len = f
            .metadata()
            .map_err(|e| format!("stat NVMe slab {} failed: {e}", path.display()))?
            .len() as usize;
        if let Ok(mut guard) = self.read_ring.lock() {
            if let Some(ref mut r) = *guard {
                let s0 = r.sqes_submitted;
                let c0 = r.cqes_completed;
                let res = r.read_file_exact(&f, len);
                self.io_uring_sqes
                    .fetch_add(r.sqes_submitted - s0, Ordering::Relaxed);
                self.io_uring_cqes
                    .fetch_add(r.cqes_completed - c0, Ordering::Relaxed);
                return res;
            }
        }
        fs::read(path).map_err(|e| format!("failed to read NVMe slab {}: {e}", path.display()))
    }

    /// Cold-restart wake: load an immutable slab directly from NVMe via `io_uring`, verify its
    /// SHA-256 content digest, and pin it into a DDR5 `mmap(MADV_HUGEPAGE)` arena without
    /// re-persisting to disk.
    pub fn hydrate_from_nvme(&self, kind: SlabKind, id: SlabId) -> Result<SlabId, String> {
        {
            let mut inner = self.inner.lock().map_err(|_| "slab store poisoned".to_string())?;
            if let Some(rec) = inner.slabs.get_mut(&id) {
                rec.refcount += 1;
                inner.dedup_hits += 1;
                return Ok(id);
            }
        }
        let dir = self
            .nvme_dir
            .as_ref()
            .ok_or_else(|| "hydrate_from_nvme requires an NVMe slab directory".to_string())?;
        let path = slab_disk_path(dir, &id);
        let bytes = self.read_nvme_file(&path)?;
        let verified = SlabId(sha256_bytes(&bytes));
        if verified != id {
            return Err(format!(
                "NVMe slab integrity mismatch: expected {}, got {}",
                id.short_hex(),
                verified.short_hex()
            ));
        }
        let mut inner = self.inner.lock().map_err(|_| "slab store poisoned".to_string())?;
        inner.nvme_loads += 1;
        if let Some(rec) = inner.slabs.get_mut(&id) {
            rec.refcount += 1;
            return Ok(id);
        }
        let (arena_idx, offset, dst_ptr) = Self::alloc_slot_locked(&mut inner, bytes.len())?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_ptr, bytes.len());
        }
        inner.slabs.insert(
            id,
            SlabRecord {
                arena_idx,
                offset,
                len: bytes.len(),
                kind,
                refcount: 1,
                persisted_nvme: true,
            },
        );
        Ok(id)
    }

    /// Read slab bytes from DDR5 hugepage memory, falling back to `io_uring` NVMe read on cold wake.
    pub fn get(&self, id: SlabId) -> Result<Vec<u8>, String> {
        {
            let inner = self.inner.lock().map_err(|_| "slab store poisoned".to_string())?;
            if let Some(rec) = inner.slabs.get(&id) {
                let slice = unsafe { inner.arenas[rec.arena_idx].slice(rec.offset, rec.len) };
                return Ok(slice.to_vec());
            }
        }
        // Cold wake fallback: load from NVMe slab directory via io_uring if present
        if let Some(ref dir) = self.nvme_dir {
            let path = slab_disk_path(dir, &id);
            if path.is_file() {
                let bytes = self.read_nvme_file(&path)?;
                let verified = SlabId(sha256_bytes(&bytes));
                if verified != id {
                    return Err(format!(
                        "NVMe slab integrity mismatch: expected {}, got {}",
                        id.short_hex(),
                        verified.short_hex()
                    ));
                }
                let mut inner = self.inner.lock().map_err(|_| "slab store poisoned".to_string())?;
                inner.nvme_loads += 1;
                return Ok(bytes);
            }
        }
        Err(format!("slab {} not found in DDR5 or NVMe", id.short_hex()))
    }

    /// Zero-copy read access to a live DDR5 hugepage slab without copying its payload.
    pub fn with_slab_bytes<R, F: FnOnce(&[u8]) -> R>(&self, id: SlabId, f: F) -> Result<R, String> {
        let inner = self.inner.lock().map_err(|_| "slab store poisoned".to_string())?;
        let rec = inner
            .slabs
            .get(&id)
            .ok_or_else(|| format!("slab {} not live in DDR5", id.short_hex()))?;
        let slice = unsafe { inner.arenas[rec.arena_idx].slice(rec.offset, rec.len) };
        Ok(f(slice))
    }

    /// Resolve a sequence of live DDR5 slab IDs into read-only `(ptr, byte_len, meta)` tuples
    /// under a single mutex acquisition with zero payload copies.
    ///
    /// Safety invariant for callers: each `SlabId` must retain `refcount >= 1` for the entire
    /// lifetime during which the returned pointers are dereferenced (arenas are append-only mmap
    /// regions whose base addresses never move while `SlabStore` lives).
    pub fn resolve_live_slab_ptrs(
        &self,
        ids: &[(SlabId, usize)],
        out: &mut Vec<(*const u8, usize, usize)>,
    ) -> Result<(), String> {
        out.clear();
        if ids.is_empty() {
            return Ok(());
        }
        let inner = self.inner.lock().map_err(|_| "slab store poisoned".to_string())?;
        out.reserve(ids.len());
        for &(id, meta) in ids {
            let rec = inner
                .slabs
                .get(&id)
                .ok_or_else(|| format!("slab {} not live in DDR5", id.short_hex()))?;
            let ptr = unsafe { inner.arenas[rec.arena_idx].base.add(rec.offset) } as *const u8;
            out.push((ptr, rec.len, meta));
        }
        Ok(())
    }

    pub fn contains_live(&self, id: SlabId) -> bool {
        self.inner
            .lock()
            .map(|i| i.slabs.contains_key(&id))
            .unwrap_or(false)
    }

    pub fn slab_meta(&self, id: SlabId) -> Option<(SlabKind, usize, usize, bool)> {
        self.inner.lock().ok().and_then(|i| {
            i.slabs
                .get(&id)
                .map(|r| (r.kind, r.len, r.refcount, r.persisted_nvme))
        })
    }

    /// Wait until all queued async NVMe writes have been synced to disk.
    pub fn flush_nvme(&self) {
        if let Some(ref tx) = self.persist_tx {
            let (ack_tx, ack_rx) = mpsc::channel();
            if tx.send(PersistMsg::Flush(ack_tx)).is_ok() {
                let _ = ack_rx.recv();
            }
        }
    }

    pub fn stats(&self) -> SlabStoreStats {
        let inner = self.inner.lock().expect("slab store lock");
        let arena_total_bytes: usize = inner.arenas.iter().map(|a| a.capacity).sum();
        let madv_hugepage_arenas = inner.arenas.iter().filter(|a| a.madv_hugepage_ok).count();
        let live_unique_bytes: usize = inner.slabs.values().map(|r| r.len).sum();
        let total_ref_count: usize = inner.slabs.values().map(|r| r.refcount).sum();
        SlabStoreStats {
            arena_count: inner.arenas.len(),
            arena_total_bytes,
            madv_hugepage_arenas,
            live_slab_count: inner.slabs.len(),
            live_unique_bytes,
            total_ref_count,
            dedup_hits: inner.dedup_hits,
            reclaimed_slabs: inner.reclaimed_slabs,
            reclaimed_bytes: inner.reclaimed_bytes,
            nvme_persisted_slabs: self.nvme_persisted_count.load(Ordering::Relaxed),
            nvme_loads: inner.nvme_loads,
            nvme_dir: self.nvme_dir.as_ref().map(|p| p.display().to_string()),
            io_uring_active: self.io_uring_active.load(Ordering::Relaxed),
            io_uring_sqes: self.io_uring_sqes.load(Ordering::Relaxed),
            io_uring_cqes: self.io_uring_cqes.load(Ordering::Relaxed),
        }
    }
}

impl Drop for SlabStore {
    fn drop(&mut self) {
        if let Some(ref tx) = self.persist_tx {
            let _ = tx.send(PersistMsg::Shutdown);
        }
        if let Ok(mut guard) = self.persist_thread.lock() {
            if let Some(h) = guard.take() {
                let _ = h.join();
            }
        }
    }
}

fn slab_disk_path(dir: &Path, id: &SlabId) -> PathBuf {
    dir.join(format!("{}.slab", id.to_hex()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_addressed_dedup_reclaim_and_nvme_roundtrip() {
        let dir = std::env::temp_dir().join(format!("crucible-slab-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = SlabStore::new(4 * 1024 * 1024, Some(dir.clone())).expect("slab store");

        let payload = vec![0xA5u8; 4096];
        let id1 = store.put(SlabKind::KvPage, &payload).expect("put 1");
        let id2 = store.put(SlabKind::KvPage, &payload).expect("put 2 dedup");
        assert_eq!(id1, id2);
        assert_eq!(store.stats().dedup_hits, 1);
        assert_eq!(store.stats().live_slab_count, 1);

        store.flush_nvme();
        assert_eq!(store.stats().nvme_persisted_slabs, 1);
        assert_eq!(store.get(id1).expect("get DDR5"), payload);

        // Release both refs -> reclaimed from DDR5, but cold wake still loads & verifies from NVMe
        assert!(!store.release(id1).unwrap());
        assert!(store.release(id1).unwrap());
        assert!(!store.contains_live(id1));
        assert_eq!(store.stats().reclaimed_slabs, 1);
        assert_eq!(store.get(id1).expect("cold wake NVMe"), payload);
        assert_eq!(store.stats().nvme_loads, 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
