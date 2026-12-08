//! Read-only `mmap`-cached content-addressed blob store (`crucible:blobs/cas@0.1.0`, `V54`).
//!
//! Lets pure `WASIp2` components stream immutable weight tensors (`.safetensors`, `.gguf`),
//! voice embeddings, FIR tables, or lookup tables of arbitrary size by exact 64-hex `sha256`
//! without `wasi:filesystem` authority, path traversal, or loading multi-MiB assets into Wasm
//! linear memory at once.

#![cfg_attr(not(unix), allow(dead_code, unused_imports))]
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use askel_runtime::sandbox::{BlobReader, MAX_CAS_READ_BYTES};
use askel_runtime::sha256::{digest_to_hex, sha256_bytes, Sha256};

#[cfg(unix)]
struct ReadOnlyMmap {
    ptr: *const u8,
    len: usize,
}

#[cfg(unix)]
unsafe impl Send for ReadOnlyMmap {}
#[cfg(unix)]
unsafe impl Sync for ReadOnlyMmap {}

#[cfg(unix)]
unsafe extern "C" {
    fn mmap(
        addr: *mut core::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
}

#[cfg(unix)]
impl ReadOnlyMmap {
    fn open(path: &Path) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        let f = File::open(path).map_err(|e| format!("open cas blob {}: {e}", path.display()))?;
        let len = f
            .metadata()
            .map_err(|e| format!("stat cas blob {}: {e}", path.display()))?
            .len() as usize;
        if len == 0 {
            return Ok(Self {
                ptr: core::ptr::NonNull::<u8>::dangling().as_ptr(),
                len: 0,
            });
        }
        const PROT_READ: i32 = 0x1;
        const MAP_PRIVATE: i32 = 0x02;
        let raw = unsafe {
            mmap(
                core::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                f.as_raw_fd(),
                0,
            )
        };
        if raw == usize::MAX as *mut core::ffi::c_void {
            return Err(format!(
                "mmap cas blob {} failed: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
        Ok(Self {
            ptr: raw as *const u8,
            len,
        })
    }

    fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

#[cfg(unix)]
impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe {
                let _ = munmap(self.ptr as *mut core::ffi::c_void, self.len);
            }
        }
    }
}

/// Summary of an immutable content-addressed blob stored in `<tools_dir>/cas/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CasBlobInfo {
    pub sha256: String,
    pub byte_len: u64,
}

/// Thread-safe, `mmap`-cached content-addressed read-only blob store.
pub struct CasBlobStore {
    cas_dir: PathBuf,
    #[cfg(unix)]
    cache: Mutex<HashMap<String, Arc<ReadOnlyMmap>>>,
}

pub fn normalize_sha256_hex(raw: &str) -> Result<String, String> {
    let t = raw.trim().strip_prefix("sha256:").unwrap_or(raw.trim());
    if t.len() != 64 || !t.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "InvalidBlobDigest: expected 64-char hex sha256, got '{raw}'"
        ));
    }
    Ok(t.to_ascii_lowercase())
}

impl CasBlobStore {
    pub fn open(cas_dir: PathBuf) -> Result<Self, String> {
        fs::create_dir_all(&cas_dir)
            .map_err(|e| format!("mkdir {}: {e}", cas_dir.display()))?;
        Ok(Self {
            cas_dir,
            #[cfg(unix)]
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn cas_dir(&self) -> &Path {
        &self.cas_dir
    }

    fn blob_path(&self, clean_sha: &str) -> PathBuf {
        self.cas_dir.join(format!("{clean_sha}.bin"))
    }

    /// Store in-memory bytes as an immutable content-addressed blob (`<cas_dir>/<sha256>.bin`).
    pub fn put_bytes(&self, data: &[u8]) -> Result<CasBlobInfo, String> {
        let sha = digest_to_hex(&sha256_bytes(data));
        let dst = self.blob_path(&sha);
        if !dst.is_file() {
            let tmp = self
                .cas_dir
                .join(format!(".tmp-{sha}-{}", std::process::id()));
            fs::write(&tmp, data).map_err(|e| format!("write {}: {e}", tmp.display()))?;
            fs::rename(&tmp, &dst).map_err(|e| format!("rename {}: {e}", dst.display()))?;
        }
        Ok(CasBlobInfo {
            sha256: sha,
            byte_len: data.len() as u64,
        })
    }

    /// Stream an arbitrary host file (e.g. `.safetensors`, `.gguf`, `.wav`) into the CAS store,
    /// computing its streaming SHA-256 without loading the whole file into heap RAM.
    pub fn put_file(&self, src_path: &Path) -> Result<CasBlobInfo, String> {
        let mut src =
            File::open(src_path).map_err(|e| format!("open {}: {e}", src_path.display()))?;
        let tmp = self.cas_dir.join(format!(
            ".tmp-import-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let mut out = File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 256 * 1024];
        let mut total = 0u64;
        loop {
            let n = src.read(&mut buf).map_err(|e| {
                let _ = fs::remove_file(&tmp);
                format!("read {}: {e}", src_path.display())
            })?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n]).map_err(|e| {
                let _ = fs::remove_file(&tmp);
                format!("write {}: {e}", tmp.display())
            })?;
            total += n as u64;
        }
        drop(out);
        let sha = digest_to_hex(&hasher.finalize());
        let dst = self.blob_path(&sha);
        if dst.is_file() {
            let _ = fs::remove_file(&tmp);
        } else {
            fs::rename(&tmp, &dst).map_err(|e| {
                let _ = fs::remove_file(&tmp);
                format!("rename {}: {e}", dst.display())
            })?;
        }
        Ok(CasBlobInfo {
            sha256: sha,
            byte_len: total,
        })
    }

    pub fn list_blobs(&self) -> Result<Vec<CasBlobInfo>, String> {
        let rd = fs::read_dir(&self.cas_dir)
            .map_err(|e| format!("read_dir {}: {e}", self.cas_dir.display()))?;
        let mut out = Vec::new();
        for ent in rd.flatten() {
            let p = ent.path();
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(stem) = name.strip_suffix(".bin") else {
                continue;
            };
            if let Ok(sha) = normalize_sha256_hex(stem) {
                if let Ok(meta) = ent.metadata() {
                    out.push(CasBlobInfo {
                        sha256: sha,
                        byte_len: meta.len(),
                    });
                }
            }
        }
        out.sort_by(|a, b| a.sha256.cmp(&b.sha256));
        Ok(out)
    }

    pub fn has_blob(&self, sha256: &str) -> bool {
        normalize_sha256_hex(sha256)
            .map(|clean| self.blob_path(&clean).is_file())
            .unwrap_or(false)
    }

    /// Read and SHA-256-verify the full contents of a CAS blob (`<cas_dir>/<sha256>.bin`).
    pub fn read_all_bytes(&self, sha256: &str) -> Result<Vec<u8>, String> {
        let clean = normalize_sha256_hex(sha256)?;
        let path = self.blob_path(&clean);
        let bytes = fs::read(&path).map_err(|_| format!("BlobNotFound: {clean}"))?;
        let actual = digest_to_hex(&sha256_bytes(&bytes));
        if actual != clean {
            return Err(format!(
                "CasDigestMismatch: blob {clean} recomputed sha256 {actual}"
            ));
        }
        Ok(bytes)
    }

    #[cfg(unix)]
    fn get_or_map(&self, sha256: &str) -> Result<Arc<ReadOnlyMmap>, String> {
        let clean = normalize_sha256_hex(sha256)?;
        {
            let guard = self.cache.lock().map_err(|_| "cas cache lock poisoned")?;
            if let Some(m) = guard.get(&clean) {
                return Ok(Arc::clone(m));
            }
        }
        let path = self.blob_path(&clean);
        if !path.is_file() {
            return Err(format!("BlobNotFound: {clean}"));
        }
        let mapped = Arc::new(ReadOnlyMmap::open(&path)?);
        let mut guard = self.cache.lock().map_err(|_| "cas cache lock poisoned")?;
        Ok(Arc::clone(guard.entry(clean).or_insert(mapped)))
    }
}

impl BlobReader for CasBlobStore {
    fn blob_len(&self, sha256: &str) -> Result<u64, String> {
        #[cfg(unix)]
        {
            let m = self.get_or_map(sha256)?;
            Ok(m.len as u64)
        }
        #[cfg(not(unix))]
        {
            let clean = normalize_sha256_hex(sha256)?;
            let path = self.blob_path(&clean);
            let meta = fs::metadata(&path).map_err(|_| format!("BlobNotFound: {clean}"))?;
            Ok(meta.len())
        }
    }

    fn blob_read(&self, sha256: &str, offset: u64, max_len: u32) -> Result<Vec<u8>, String> {
        let cap = (max_len.min(MAX_CAS_READ_BYTES)) as usize;
        #[cfg(unix)]
        {
            let m = self.get_or_map(sha256)?;
            let bytes = m.as_slice();
            if offset >= bytes.len() as u64 || cap == 0 {
                return Ok(Vec::new());
            }
            let start = offset as usize;
            let end = bytes.len().min(start.saturating_add(cap));
            Ok(bytes[start..end].to_vec())
        }
        #[cfg(not(unix))]
        {
            let clean = normalize_sha256_hex(sha256)?;
            let data = fs::read(self.blob_path(&clean))
                .map_err(|_| format!("BlobNotFound: {clean}"))?;
            if offset >= data.len() as u64 || cap == 0 {
                return Ok(Vec::new());
            }
            let start = offset as usize;
            let end = data.len().min(start.saturating_add(cap));
            Ok(data[start..end].to_vec())
        }
    }
}
