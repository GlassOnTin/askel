//! Tamper-Evident `"CRUCCPU\0"` NVMe & DDR5 Parked KV+Hybrid Snapshot Codec
//! for [`crate::cpu_mux::CpuWorkspaceManager`] (`0` `libcuda`, `0 MiB` GPU VRAM).

use std::fs;
use std::path::Path;
use std::sync::Arc;

use crucible_engine::state_tree::{NvmeSnapshotMeta, SnapshotError};
use crucible_runtime::qwen_engine::NeuralKvBranch;
use crucible_runtime::sha256::{sha256_bytes, Sha256Digest};
use crucible_runtime::slab::{SlabKind, SlabStore};

pub const CPU_SNAPSHOT_MAGIC: [u8; 8] = *b"CRUCCPU\0";
pub const CPU_SNAPSHOT_VERSION: u32 = 1;

/// Parked CPU KV+Hybrid state in owned host RAM (`0` live slabs retained in `SlabStore`).
#[derive(Clone)]
pub struct ParkedCpuState {
    pub n_layer: usize,
    pub n_kv_embd: usize,
    pub tokens_committed: usize,
    /// Per-layer sequence of `(page_tokens, raw_kv_page_slab_bytes)`.
    pub layer_pages: Vec<Vec<(usize, Vec<u8>)>>,
    /// Optional hybrid `Qwen4FullBranch` serialized state (`SSM + PLE + KV + QSA`).
    pub hybrid_bytes: Option<Vec<u8>>,
}

impl ParkedCpuState {
    pub fn approx_bytes(&self) -> usize {
        let dense: usize = self
            .layer_pages
            .iter()
            .flat_map(|l| l.iter())
            .map(|(_, b)| b.len() + 8)
            .sum();
        dense + self.hybrid_bytes.as_ref().map(|b| b.len()).unwrap_or(0)
    }
}

pub fn park_cpu_branch(mut br: NeuralKvBranch) -> Result<ParkedCpuState, String> {
    br.commit_all_tails()?;
    let hybrid_bytes = match br.hybrid.take() {
        Some(mut hb) => Some(hb.park_to_bytes()?),
        None => None,
    };
    let mut layer_pages = Vec::with_capacity(br.n_layer);
    for l in 0..br.n_layer {
        let mut pages = Vec::with_capacity(br.pages[l].len());
        for &(sid, p_toks) in br.pages[l].iter() {
            let bytes = br.slabs.get(sid)?;
            pages.push((p_toks, bytes));
        }
        layer_pages.push(pages);
    }
    let n_layer = br.n_layer;
    let n_kv_embd = br.n_kv_embd;
    let tokens_committed = br.tokens_committed;
    let _ = br.release_all()?;
    Ok(ParkedCpuState {
        n_layer,
        n_kv_embd,
        tokens_committed,
        layer_pages,
        hybrid_bytes,
    })
}

pub fn wake_cpu_branch(
    parked: &ParkedCpuState,
    slabs: Arc<SlabStore>,
) -> Result<NeuralKvBranch, String> {
    let mut br = NeuralKvBranch::new(Arc::clone(&slabs), parked.n_layer, parked.n_kv_embd);
    for (l, pages) in parked.layer_pages.iter().enumerate() {
        let vec_mut = Arc::make_mut(&mut br.pages[l]);
        for (p_toks, bytes) in pages {
            let sid = br.slabs.put(SlabKind::KvPage, bytes)?;
            vec_mut.push((sid, *p_toks));
        }
    }
    if let Some(ref hb_bytes) = parked.hybrid_bytes {
        let hb = crucible_runtime::qwen4_full::Qwen4FullBranch::wake_from_bytes(slabs, hb_bytes)?;
        br.hybrid = Some(Box::new(hb));
    }
    br.tokens_committed = parked.tokens_committed;
    Ok(br)
}

/// Serialize a [`ParkedCpuState`] into a tamper-evident `"CRUCCPU\0"` NVMe snapshot bound to
/// `model_head4m_sha256`, `ledger_sha256`, and full `payload_sha256`.
pub fn save_cpu_parked_to_nvme(
    parked: &ParkedCpuState,
    path: &Path,
    model_head4m_sha256: Sha256Digest,
    ledger_sha256: Sha256Digest,
) -> Result<NvmeSnapshotMeta, SnapshotError> {
    let mut payload = Vec::with_capacity(parked.approx_bytes() + 256);
    payload.extend_from_slice(&(parked.n_layer as u32).to_le_bytes());
    payload.extend_from_slice(&(parked.n_kv_embd as u32).to_le_bytes());
    payload.extend_from_slice(&(parked.tokens_committed as u64).to_le_bytes());
    payload.extend_from_slice(&(parked.layer_pages.len() as u32).to_le_bytes());
    for layer in &parked.layer_pages {
        payload.extend_from_slice(&(layer.len() as u32).to_le_bytes());
        for (p_toks, bytes) in layer {
            payload.extend_from_slice(&(*p_toks as u32).to_le_bytes());
            payload.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            payload.extend_from_slice(bytes);
        }
    }
    if let Some(ref hb) = parked.hybrid_bytes {
        payload.extend_from_slice(b"CRUCHYB1");
        payload.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        payload.extend_from_slice(hb);
    }

    let payload_sha256 = sha256_bytes(&payload);
    let mut file_bytes = Vec::with_capacity(116 + payload.len());
    file_bytes.extend_from_slice(&CPU_SNAPSHOT_MAGIC);
    file_bytes.extend_from_slice(&CPU_SNAPSHOT_VERSION.to_le_bytes());
    file_bytes.extend_from_slice(&model_head4m_sha256);
    file_bytes.extend_from_slice(&ledger_sha256);
    file_bytes.extend_from_slice(&payload_sha256);
    file_bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&payload);

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| SnapshotError::Io(format!("mkdir {}: {e}", parent.display())))?;
    }
    let tmp = path.with_extension("snap.tmp");
    fs::write(&tmp, &file_bytes)
        .map_err(|e| SnapshotError::Io(format!("write {}: {e}", tmp.display())))?;
    fs::rename(&tmp, path)
        .map_err(|e| SnapshotError::Io(format!("rename {}: {e}", path.display())))?;

    Ok(NvmeSnapshotMeta {
        bytes_written: file_bytes.len(),
        payload_sha256,
        model_head4m_sha256,
        ledger_sha256,
    })
}

pub fn load_cpu_parked_from_nvme(
    path: &Path,
    expected_model_sha: Sha256Digest,
    expected_ledger_sha: Sha256Digest,
) -> Result<ParkedCpuState, SnapshotError> {
    let raw =
        fs::read(path).map_err(|e| SnapshotError::Io(format!("read {}: {e}", path.display())))?;
    if raw.len() < 116 {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(
            "CPU snapshot too short".into(),
        ));
    }
    if &raw[0..8] != &CPU_SNAPSHOT_MAGIC {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(
            "invalid CPU snapshot magic (expected CRUCCPU\\0)".into(),
        ));
    }
    let ver = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    if ver != CPU_SNAPSHOT_VERSION {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(format!(
            "unsupported CPU snapshot version {ver}"
        )));
    }
    if &raw[12..44] != expected_model_sha.as_slice() {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(
            "model_head4m_sha256 mismatch".into(),
        ));
    }
    if &raw[44..76] != expected_ledger_sha.as_slice() {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(
            "ledger_sha256 mismatch".into(),
        ));
    }
    let stored_sha = &raw[76..108];
    let payload_len = u64::from_le_bytes([
        raw[108], raw[109], raw[110], raw[111], raw[112], raw[113], raw[114], raw[115],
    ]) as usize;
    let payload = &raw[116..];
    if payload.len() != payload_len {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(
            "CPU snapshot payload length mismatch".into(),
        ));
    }
    let actual_sha = sha256_bytes(payload);
    if actual_sha.as_slice() != stored_sha {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(
            "payload_sha256 verification failed (1-byte or multi-byte corruption detected)".into(),
        ));
    }

    let mut pos = 0usize;
    let read_exact = |p: &mut usize, n: usize| -> Result<&[u8], SnapshotError> {
        let end = p
            .checked_add(n)
            .ok_or_else(|| SnapshotError::SnapshotStaleOrCorrupt("overflow".into()))?;
        if end > payload.len() {
            return Err(SnapshotError::SnapshotStaleOrCorrupt("truncated".into()));
        }
        let s = &payload[*p..end];
        *p = end;
        Ok(s)
    };
    let read_u32 = |p: &mut usize| -> Result<u32, SnapshotError> {
        let b = read_exact(p, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let read_u64 = |p: &mut usize| -> Result<u64, SnapshotError> {
        let b = read_exact(p, 8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    };

    let n_layer = read_u32(&mut pos)? as usize;
    let n_kv_embd = read_u32(&mut pos)? as usize;
    let tokens_committed = read_u64(&mut pos)? as usize;
    let nl = read_u32(&mut pos)? as usize;
    let mut layer_pages = Vec::with_capacity(nl);
    for _ in 0..nl {
        let np = read_u32(&mut pos)? as usize;
        let mut pages = Vec::with_capacity(np);
        for _ in 0..np {
            let p_toks = read_u32(&mut pos)? as usize;
            let blen = read_u64(&mut pos)? as usize;
            let bytes = read_exact(&mut pos, blen)?.to_vec();
            pages.push((p_toks, bytes));
        }
        layer_pages.push(pages);
    }
    let hybrid_bytes = if pos < payload.len() {
        let magic = read_exact(&mut pos, 8)?;
        if magic != b"CRUCHYB1" {
            return Err(SnapshotError::SnapshotStaleOrCorrupt(
                "unexpected trailing trailer in CPU snapshot".into(),
            ));
        }
        let hlen = read_u64(&mut pos)? as usize;
        let hb = read_exact(&mut pos, hlen)?.to_vec();
        if pos != payload.len() {
            return Err(SnapshotError::SnapshotStaleOrCorrupt(
                "trailing bytes after CRUCHYB1 trailer".into(),
            ));
        }
        Some(hb)
    } else {
        None
    };
    Ok(ParkedCpuState {
        n_layer,
        n_kv_embd,
        tokens_committed,
        layer_pages,
        hybrid_bytes,
    })
}
