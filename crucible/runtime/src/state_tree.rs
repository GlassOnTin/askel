//! Content-Addressed Copy-on-Write Hybrid KV+SSM State Trees & Two-Layer "KV-Cache Apps".
//!
//! Each named workspace (e.g. `app/fieldsmith`, `app/esp138d`, `app/darter`) has two linked layers:
//! 1. **Canonical Replay Ledger** (model-independent, append-only human-readable constitution).
//! 2. **Compiled Hybrid KV+SSM Slab Cache** keyed strictly by `(model_sha256, ledger_hash)`,
//!    managing both paged attention KV blocks (`kv_layers`) and recurrent SSM hidden states
//!    (`ssm_layers`) with O(1) copy-on-write `fork()`, `rollback()`, and `promote_head()`.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crucible_gb202::limb::{
    HybridStateSnapshot, KvPageHandle, KvPageTableHandle, SsmStateHandle,
};

use crate::sha256::{digest_to_hex, fnv1a64, Sha256};
use crate::slab::{SlabId, SlabKind, SlabStore};
use crate::taint::{email_send_digest, has_untrusted_taint, EmailDraft, TaintTag};

/// Hybrid model geometry profile. Default matches `Qwen3.8-Flash-Next` (`12` KV + `36` SSM layers).
#[derive(Debug, Clone, Copy)]
pub struct HybridModelProfile {
    pub name: &'static str,
    pub kv_layers: usize,
    pub ssm_layers: usize,
    pub kv_page_tokens: u32,
    pub kv_page_bytes: usize,
    pub ssm_state_bytes: usize,
}

impl HybridModelProfile {
    /// North-star `Qwen3.8-Flash-Next` hybrid layer ratio (`12` KV + `36` SSM layers) with
    /// realistic `16 KiB` KV pages and `16 KiB` SSM state slabs (`768 KiB` per full state set).
    pub const fn qwen3_8_flash_next() -> Self {
        Self {
            name: "qwen3.8-flash-next-hybrid-12kv-36ssm",
            kv_layers: 12,
            ssm_layers: 36,
            kv_page_tokens: 16,
            kv_page_bytes: 16 * 1024,
            ssm_state_bytes: 16 * 1024,
        }
    }

    /// Compact profile matching `V7`'s bare-metal GB202 single-block geometry.
    pub const fn v7_single_block() -> Self {
        Self {
            name: "v7-gb202-hybrid-1kv-1ssm",
            kv_layers: 1,
            ssm_layers: 1,
            kv_page_tokens: 4,
            kv_page_bytes: 4096,
            ssm_state_bytes: 8192,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LedgerEntryKind {
    Constitution,
    Schema,
    Measurement,
    PromotedConclusion,
    SessionLog,
    CompactedSummary,
}

impl LedgerEntryKind {
    pub const fn as_str(&self) -> &'static str {
        match self {
            LedgerEntryKind::Constitution => "constitution",
            LedgerEntryKind::Schema => "schema",
            LedgerEntryKind::Measurement => "measurement",
            LedgerEntryKind::PromotedConclusion => "promoted_conclusion",
            LedgerEntryKind::SessionLog => "session_log",
            LedgerEntryKind::CompactedSummary => "compacted_summary",
        }
    }
}

/// One immutable record in a KV-cache app's Canonical Replay Ledger.
#[derive(Debug, Clone)]
pub struct LedgerEntry {
    pub seq: u64,
    pub timestamp_s: u64,
    pub kind: LedgerEntryKind,
    pub key: String,
    pub content: String,
    pub source_branch: Option<String>,
    pub oracle_passed: bool,
    pub entry_hash: String,
}

/// Held-out domain canary verified before promoting a compacted ledger head.
#[derive(Debug, Clone)]
pub struct DomainCanary {
    pub name: String,
    pub required_key: String,
    pub required_substring: String,
}

/// Result of canary-verified offline ledger compaction.
#[derive(Debug, Clone)]
pub struct CompactionResult {
    pub app_name: String,
    pub promoted: bool,
    pub raw_entries_before: usize,
    pub active_entries_before: usize,
    pub active_entries_after: usize,
    pub canaries_passed: usize,
    pub canaries_total: usize,
    pub failed_canaries: Vec<String>,
    pub old_head_branch: String,
    pub new_head_branch: String,
    pub old_ledger_hash: String,
    pub new_ledger_hash: String,
}

/// Result of a model checkpoint swap (`model_sha256` upgrade -> automatic ledger replay rebuild).
#[derive(Debug, Clone)]
pub struct CheckpointSwapResult {
    pub app_name: String,
    pub old_model_sha256: String,
    pub new_model_sha256: String,
    pub ledger_hash: String,
    pub entries_replayed: usize,
    pub old_slabs_reclaimed: u64,
    pub new_head_branch: String,
    pub new_kv_pages_total: usize,
    pub new_ssm_layers_total: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchStatus {
    Active,
    Promoted,
    RolledBack,
}

impl BranchStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            BranchStatus::Active => "active",
            BranchStatus::Promoted => "promoted",
            BranchStatus::RolledBack => "rolled_back",
        }
    }
}

/// Copy-on-write Hybrid KV+SSM Branch State.
///
/// Cloning `kv_layers` and `ssm_layers` on `fork()` is O(1) — only `Arc` pointer copies and
/// slab refcount increments occur until a branch mutates a specific layer.
#[derive(Debug, Clone)]
pub struct BranchState {
    pub branch_id: String,
    pub app_name: String,
    pub parent_id: Option<String>,
    pub status: BranchStatus,
    pub model_sha256: String,
    pub ledger_hash: String,
    pub tokens_committed: u32,
    /// Per-KV-layer sequence of immutable content-addressed KV page slabs (`Arc` CoW).
    pub kv_layers: Arc<Vec<Arc<Vec<SlabId>>>>,
    /// Per-SSM-layer immutable content-addressed recurrent state slab (`Arc` CoW).
    pub ssm_layers: Arc<Vec<SlabId>>,
    /// Branch-local scratch notes / tool observations before promotion.
    pub pending_notes: Vec<(String, String)>,
    /// Untrusted data provenance carried by this branch (inherited across `fork()`).
    pub taint_tags: Vec<TaintTag>,
    /// Tier 2 reversible email drafts isolated strictly within this branch.
    pub drafts: Vec<EmailDraft>,
}

impl BranchState {
    /// Materialize a `V7`-compatible `crucible_gb202::limb::HybridStateSnapshot` view for layer 0
    /// so bare-metal `GB202` `ComputeLimb` hooks attach seamlessly in Stage B.
    pub fn to_limb_snapshot(&self, slabs: &SlabStore) -> HybridStateSnapshot {
        let mut pages = [KvPageHandle::empty(); 4];
        let mut num_pages = 0u32;
        if let Some(layer0) = self.kv_layers.first() {
            for (idx, sid) in layer0.iter().take(4).enumerate() {
                let bytes = slabs.slab_meta(*sid).map(|m| m.1 as u32).unwrap_or(0);
                let digest_fnv = fnv1a64(&sid.0);
                pages[idx] = KvPageHandle {
                    page_index: idx as u32,
                    gpu_va: 0,
                    vram_phys: 0,
                    bytes,
                    fnv1a64: digest_fnv,
                };
                num_pages += 1;
            }
        }
        let ssm_handle = if let Some(ssm0) = self.ssm_layers.first() {
            let bytes = slabs.slab_meta(*ssm0).map(|m| m.1 as u32).unwrap_or(0);
            SsmStateHandle {
                gpu_va: 0,
                vram_phys: 0,
                bytes,
                n_heads: 4,
                state_dim: 16,
                head_dim: 32,
                fnv1a64: fnv1a64(&ssm0.0),
            }
        } else {
            SsmStateHandle::empty()
        };
        HybridStateSnapshot {
            kv_pages: KvPageTableHandle {
                page_table_va: 0,
                page_tokens: 16,
                num_pages,
                pages,
            },
            ssm_state: ssm_handle,
            tokens_committed: self.tokens_committed,
        }
    }

    pub fn total_kv_pages(&self) -> usize {
        self.kv_layers.iter().map(|l| l.len()).sum()
    }

    pub fn state_fingerprint(&self) -> String {
        let mut h = Sha256::new();
        h.update(self.model_sha256.as_bytes());
        h.update(self.ledger_hash.as_bytes());
        for layer in self.kv_layers.iter() {
            for p in layer.iter() {
                h.update(&p.0);
            }
        }
        for s in self.ssm_layers.iter() {
            h.update(&s.0);
        }
        digest_to_hex(&h.finalize())
    }
}

/// Two-Layer "KV-Cache App": Canonical Replay Ledger + Compiled `(model_sha256, ledger_hash)` Head.
#[derive(Debug, Clone)]
pub struct KvCacheApp {
    pub name: String,
    pub profile: HybridModelProfile,
    pub model_sha256: String,
    /// Strictly append-only raw Canonical Replay Ledger (never truncated or overwritten).
    pub raw_ledger: Vec<LedgerEntry>,
    /// Active view of ledger entries currently compiled into the hot slab cache
    /// (equals `raw_ledger` until canary-verified compaction distills verbose `SessionLog` rows).
    pub active_ledger: Vec<LedgerEntry>,
    /// Current compiled head cache key `(model_sha256, ledger_hash)` -> `head_branch_id`.
    pub compiled_cache_key: (String, String),
    pub head_branch_id: String,
    pub compaction_generation: u64,
    pub checkpoint_rebuild_count: u64,
}

/// Resident Hybrid KV+SSM State Tree engine managing multiple named KV-cache apps and branches.
pub struct HybridStateTree {
    pub slabs: Arc<SlabStore>,
    pub apps: BTreeMap<String, KvCacheApp>,
    pub branches: BTreeMap<String, BranchState>,
    next_branch_seq: u64,
}

impl HybridStateTree {
    pub fn new(slabs: Arc<SlabStore>) -> Self {
        Self {
            slabs,
            apps: BTreeMap::new(),
            branches: BTreeMap::new(),
            next_branch_seq: 1,
        }
    }

    fn alloc_branch_id(&mut self, app_name: &str, label: &str) -> String {
        let id = format!("{app_name}#{label}-{}", self.next_branch_seq);
        self.next_branch_seq += 1;
        id
    }

    /// Create a named KV-cache app with its Base Root constitutional ledger entry and initial
    /// compiled Hybrid KV+SSM slab tree keyed by `(model_sha256, ledger_hash)`.
    pub fn create_app(
        &mut self,
        app_name: &str,
        profile: HybridModelProfile,
        model_sha256: &str,
        constitution: &str,
    ) -> Result<String, String> {
        if self.apps.contains_key(app_name) {
            return Err(format!("app '{app_name}' already exists"));
        }
        let root_entry = make_ledger_entry(
            1,
            LedgerEntryKind::Constitution,
            "base_root",
            constitution,
            None,
            true,
        );
        let raw_ledger = vec![root_entry.clone()];
        let active_ledger = vec![root_entry];
        let ledger_hash = compute_ledger_hash(&active_ledger);
        let head_branch_id = self.alloc_branch_id(app_name, "head");
        let branch = self.compile_ledger_to_branch(
            &head_branch_id,
            app_name,
            None,
            profile,
            model_sha256,
            &ledger_hash,
            &active_ledger,
        )?;
        self.branches.insert(head_branch_id.clone(), branch);

        self.apps.insert(
            app_name.to_string(),
            KvCacheApp {
                name: app_name.to_string(),
                profile,
                model_sha256: model_sha256.to_string(),
                raw_ledger,
                active_ledger,
                compiled_cache_key: (model_sha256.to_string(), ledger_hash),
                head_branch_id: head_branch_id.clone(),
                compaction_generation: 0,
                checkpoint_rebuild_count: 0,
            },
        );
        Ok(head_branch_id)
    }

    /// Deterministically compile a Canonical Replay Ledger into content-addressed DDR5/NVMe
    /// KV-page + SSM-state slabs keyed by `(model_sha256, ledger_hash)`.
    #[allow(clippy::too_many_arguments)]
    fn compile_ledger_to_branch(
        &self,
        branch_id: &str,
        app_name: &str,
        parent_id: Option<String>,
        profile: HybridModelProfile,
        model_sha256: &str,
        ledger_hash: &str,
        entries: &[LedgerEntry],
    ) -> Result<BranchState, String> {
        let tokens_per_entry = 16u32;
        let total_tokens = (entries.len() as u32).saturating_mul(tokens_per_entry);
        let pages_per_layer = (total_tokens as usize)
            .div_ceil(profile.kv_page_tokens as usize)
            .max(1);

        let mut kv_layers = Vec::with_capacity(profile.kv_layers);
        for layer_idx in 0..profile.kv_layers {
            let mut layer_pages = Vec::with_capacity(pages_per_layer);
            for page_idx in 0..pages_per_layer {
                let bytes = synthesize_slab_bytes(
                    model_sha256,
                    ledger_hash,
                    "kv",
                    layer_idx,
                    page_idx,
                    profile.kv_page_bytes,
                );
                let sid = self.slabs.put(SlabKind::KvPage, &bytes)?;
                layer_pages.push(sid);
            }
            kv_layers.push(Arc::new(layer_pages));
        }

        let mut ssm_layers = Vec::with_capacity(profile.ssm_layers);
        for layer_idx in 0..profile.ssm_layers {
            let bytes = synthesize_slab_bytes(
                model_sha256,
                ledger_hash,
                "ssm",
                layer_idx,
                entries.len(),
                profile.ssm_state_bytes,
            );
            let sid = self.slabs.put(SlabKind::SsmState, &bytes)?;
            ssm_layers.push(sid);
        }

        Ok(BranchState {
            branch_id: branch_id.to_string(),
            app_name: app_name.to_string(),
            parent_id,
            status: BranchStatus::Promoted,
            model_sha256: model_sha256.to_string(),
            ledger_hash: ledger_hash.to_string(),
            tokens_committed: total_tokens,
            kv_layers: Arc::new(kv_layers),
            ssm_layers: Arc::new(ssm_layers),
            pending_notes: Vec::new(),
            taint_tags: Vec::new(),
            drafts: Vec::new(),
        })
    }

    /// O(1) Copy-on-Write fork of an existing branch (or an app's current head).
    /// Shares all KV pages and SSM state slabs without copying tensor bytes.
    pub fn fork(&mut self, parent_or_app: &str, label: &str) -> Result<String, String> {
        let parent_id = if let Some(app) = self.apps.get(parent_or_app) {
            app.head_branch_id.clone()
        } else {
            parent_or_app.to_string()
        };
        let parent = self
            .branches
            .get(&parent_id)
            .ok_or_else(|| format!("fork: parent branch '{parent_id}' not found"))?
            .clone();
        if parent.status == BranchStatus::RolledBack {
            return Err(format!("fork: cannot fork rolled-back branch '{parent_id}'"));
        }

        // Retain slab references for O(1) CoW sharing
        for layer in parent.kv_layers.iter() {
            for &sid in layer.iter() {
                self.slabs.retain(sid)?;
            }
        }
        for &sid in parent.ssm_layers.iter() {
            self.slabs.retain(sid)?;
        }

        let new_id = self.alloc_branch_id(&parent.app_name, label);
        let child = BranchState {
            branch_id: new_id.clone(),
            app_name: parent.app_name.clone(),
            parent_id: Some(parent_id),
            status: BranchStatus::Active,
            model_sha256: parent.model_sha256.clone(),
            ledger_hash: parent.ledger_hash.clone(),
            tokens_committed: parent.tokens_committed,
            kv_layers: Arc::clone(&parent.kv_layers),
            ssm_layers: Arc::clone(&parent.ssm_layers),
            pending_notes: Vec::new(),
            taint_tags: parent.taint_tags.clone(),
            drafts: parent.drafts.clone(),
        };
        self.branches.insert(new_id.clone(), child);
        Ok(new_id)
    }

    /// Ingest untrusted external content (e.g. inbound email from a read-only Maildir bridge) into
    /// an active CoW branch, marking it `TaintLabel::UntrustedExternal`. Child forks inherit this
    /// taint automatically; rolling back to an untainted parent restores clean state.
    pub fn ingest_external(
        &mut self,
        branch_id: &str,
        source: &str,
        entry_id: &str,
        content: &str,
    ) -> Result<TaintTag, String> {
        let branch = self
            .branches
            .get_mut(branch_id)
            .ok_or_else(|| format!("ingest_external: branch '{branch_id}' not found"))?;
        if branch.status != BranchStatus::Active {
            return Err(format!(
                "ingest_external: branch '{branch_id}' is {:?}, not Active",
                branch.status
            ));
        }
        let tag = TaintTag::untrusted(source, entry_id);
        branch.taint_tags.push(tag.clone());
        branch
            .pending_notes
            .push((format!("untrusted:{source}:{entry_id}"), content.to_string()));
        Ok(tag)
    }

    /// Tier 2 reversible in-branch email draft (zero external side effect; discarded on rollback).
    pub fn draft_email(
        &mut self,
        branch_id: &str,
        recipient: &str,
        subject: &str,
        body: &str,
    ) -> Result<EmailDraft, String> {
        let branch = self
            .branches
            .get_mut(branch_id)
            .ok_or_else(|| format!("draft_email: branch '{branch_id}' not found"))?;
        if branch.status != BranchStatus::Active {
            return Err(format!(
                "draft_email: branch '{branch_id}' is {:?}, not Active",
                branch.status
            ));
        }
        let digest = email_send_digest(recipient, subject, body);
        let draft = EmailDraft {
            draft_id: format!("draft-{}-{}", branch.drafts.len() + 1, &digest[..12]),
            recipient: recipient.to_string(),
            subject: subject.to_string(),
            body: body.to_string(),
            digest_sha256: digest,
        };
        branch.drafts.push(draft.clone());
        Ok(draft)
    }

    pub fn branch_taint_tags(&self, branch_id: &str) -> Result<Vec<TaintTag>, String> {
        let branch = self
            .branches
            .get(branch_id)
            .ok_or_else(|| format!("branch '{branch_id}' not found"))?;
        Ok(branch.taint_tags.clone())
    }

    pub fn is_branch_tainted(&self, branch_id: &str) -> Result<bool, String> {
        let branch = self
            .branches
            .get(branch_id)
            .ok_or_else(|| format!("branch '{branch_id}' not found"))?;
        Ok(has_untrusted_taint(&branch.taint_tags))
    }

    /// Advance a speculative branch by one KV page + SSM state transition (CoW on touched layers
    /// only; parent and sibling branches remain bit-identical).
    pub fn step_branch(
        &mut self,
        branch_id: &str,
        note_key: &str,
        note_content: &str,
        delta_tokens: u32,
    ) -> Result<(usize, usize), String> {
        let app_name = self
            .branches
            .get(branch_id)
            .ok_or_else(|| format!("step_branch: branch '{branch_id}' not found"))?
            .app_name
            .clone();
        let profile = self
            .apps
            .get(&app_name)
            .ok_or_else(|| format!("step_branch: app '{app_name}' not found"))?
            .profile;

        let branch = self
            .branches
            .get_mut(branch_id)
            .ok_or_else(|| format!("branch '{branch_id}' missing"))?;
        if branch.status != BranchStatus::Active {
            return Err(format!(
                "step_branch: branch '{branch_id}' is {:?}, not Active",
                branch.status
            ));
        }

        let step_tag = format!("{note_key}:{note_content}:{}", branch.tokens_committed);
        // Copy-on-write append one KV page on layer 0 (or all KV layers if full step)
        let kv_vec = Arc::make_mut(&mut branch.kv_layers);
        let mut kv_added = 0usize;
        for (l_idx, layer_arc) in kv_vec.iter_mut().enumerate() {
            let page_bytes = synthesize_slab_bytes(
                &branch.model_sha256,
                &step_tag,
                "kv_step",
                l_idx,
                layer_arc.len(),
                profile.kv_page_bytes,
            );
            let sid = self.slabs.put(SlabKind::KvPage, &page_bytes)?;
            let pages = Arc::make_mut(layer_arc);
            pages.push(sid);
            kv_added += 1;
        }

        // Copy-on-write replace SSM recurrent states across all SSM layers
        let ssm_vec = Arc::make_mut(&mut branch.ssm_layers);
        let mut ssm_updated = 0usize;
        for (l_idx, slot) in ssm_vec.iter_mut().enumerate() {
            let old_sid = *slot;
            let new_bytes = synthesize_slab_bytes(
                &branch.model_sha256,
                &step_tag,
                "ssm_step",
                l_idx,
                branch.tokens_committed as usize,
                profile.ssm_state_bytes,
            );
            let new_sid = self.slabs.put(SlabKind::SsmState, &new_bytes)?;
            *slot = new_sid;
            let _ = self.slabs.release(old_sid);
            ssm_updated += 1;
        }

        branch.tokens_committed = branch.tokens_committed.saturating_add(delta_tokens);
        branch
            .pending_notes
            .push((note_key.to_string(), note_content.to_string()));
        Ok((kv_added, ssm_updated))
    }

    /// O(1) rollback of an unpromoted speculative branch, immediately releasing its unique slabs.
    pub fn rollback(&mut self, branch_id: &str) -> Result<u64, String> {
        let branch = self
            .branches
            .get_mut(branch_id)
            .ok_or_else(|| format!("rollback: branch '{branch_id}' not found"))?;
        if branch.status == BranchStatus::Promoted {
            return Err(format!(
                "rollback: cannot roll back promoted head branch '{branch_id}'"
            ));
        }
        if branch.status == BranchStatus::RolledBack {
            return Ok(0);
        }
        let mut reclaimed = 0u64;
        for layer in branch.kv_layers.iter() {
            for &sid in layer.iter() {
                if self.slabs.release(sid)? {
                    reclaimed += 1;
                }
            }
        }
        for &sid in branch.ssm_layers.iter() {
            if self.slabs.release(sid)? {
                reclaimed += 1;
            }
        }
        branch.kv_layers = Arc::new(Vec::new());
        branch.ssm_layers = Arc::new(Vec::new());
        branch.status = BranchStatus::RolledBack;
        Ok(reclaimed)
    }

    /// Append a verified entry directly into an app's Canonical Replay Ledger (e.g. session log,
    /// schema, or measurement) and advance the compiled head.
    pub fn append_ledger_entry(
        &mut self,
        app_name: &str,
        kind: LedgerEntryKind,
        key: &str,
        content: &str,
        oracle_passed: bool,
    ) -> Result<String, String> {
        let (profile, model_sha, next_seq, old_head) = {
            let app = self
                .apps
                .get(app_name)
                .ok_or_else(|| format!("app '{app_name}' not found"))?;
            (
                app.profile,
                app.model_sha256.clone(),
                (app.raw_ledger.len() as u64) + 1,
                app.head_branch_id.clone(),
            )
        };
        let entry = make_ledger_entry(next_seq, kind, key, content, None, oracle_passed);
        let new_ledger_hash = {
            let app = self.apps.get_mut(app_name).unwrap();
            app.raw_ledger.push(entry.clone());
            app.active_ledger.push(entry);
            compute_ledger_hash(&app.active_ledger)
        };
        // Fork head and advance it with this entry
        let new_head = self.fork(&old_head, "append")?;
        self.step_branch(&new_head, key, content, profile.kv_page_tokens)?;
        if let Some(b) = self.branches.get_mut(&new_head) {
            b.status = BranchStatus::Promoted;
            b.ledger_hash = new_ledger_hash.clone();
        }
        let app = self.apps.get_mut(app_name).unwrap();
        app.compiled_cache_key = (model_sha, new_ledger_hash.clone());
        app.head_branch_id = new_head;
        Ok(new_ledger_hash)
    }

    /// Promote a verified speculative branch to its app's Canonical Replay Ledger and hot head.
    pub fn promote_head(
        &mut self,
        app_name: &str,
        branch_id: &str,
        summary_key: &str,
        summary_content: &str,
    ) -> Result<(String, String), String> {
        let branch = self
            .branches
            .get(branch_id)
            .ok_or_else(|| format!("promote_head: branch '{branch_id}' not found"))?;
        if branch.app_name != app_name {
            return Err(format!(
                "promote_head: branch '{branch_id}' belongs to '{}', not '{app_name}'",
                branch.app_name
            ));
        }
        if branch.status != BranchStatus::Active {
            return Err(format!(
                "promote_head: branch '{branch_id}' is {:?}, not Active",
                branch.status
            ));
        }
        if has_untrusted_taint(&branch.taint_tags) {
            let sources: Vec<String> = branch
                .taint_tags
                .iter()
                .map(|t| format!("{}:{}", t.source, t.entry_id))
                .collect();
            return Err(format!(
                "TaintEscalationDenied: cannot promote_head from tainted branch '{branch_id}' (UntrustedExternal: {})",
                sources.join(", ")
            ));
        }
        let next_seq = {
            let app = self
                .apps
                .get(app_name)
                .ok_or_else(|| format!("app '{app_name}' not found"))?;
            (app.raw_ledger.len() as u64) + 1
        };
        let entry = make_ledger_entry(
            next_seq,
            LedgerEntryKind::PromotedConclusion,
            summary_key,
            summary_content,
            Some(branch_id.to_string()),
            true,
        );
        let (model_sha, new_ledger_hash) = {
            let app = self.apps.get_mut(app_name).unwrap();
            app.raw_ledger.push(entry.clone());
            app.active_ledger.push(entry);
            let lh = compute_ledger_hash(&app.active_ledger);
            app.compiled_cache_key = (app.model_sha256.clone(), lh.clone());
            app.head_branch_id = branch_id.to_string();
            (app.model_sha256.clone(), lh)
        };
        if let Some(b) = self.branches.get_mut(branch_id) {
            b.status = BranchStatus::Promoted;
            b.model_sha256 = model_sha;
            b.ledger_hash = new_ledger_hash.clone();
        }
        Ok((branch_id.to_string(), new_ledger_hash))
    }

    /// Checkpoint-swap rebuild: invalidates the old `(old_model_sha256, ledger_hash)` slab cache
    /// and deterministically rebuilds a fresh KV+SSM slab tree from the Canonical Replay Ledger
    /// with zero lost entries.
    pub fn swap_model_checkpoint(
        &mut self,
        app_name: &str,
        new_model_sha256: &str,
    ) -> Result<CheckpointSwapResult, String> {
        let (old_model, old_head, profile, active_entries, ledger_hash) = {
            let app = self
                .apps
                .get(app_name)
                .ok_or_else(|| format!("swap_model_checkpoint: app '{app_name}' not found"))?;
            (
                app.model_sha256.clone(),
                app.head_branch_id.clone(),
                app.profile,
                app.active_ledger.clone(),
                compute_ledger_hash(&app.active_ledger),
            )
        };

        // Release old compiled head slabs
        let mut old_reclaimed = 0u64;
        if let Some(old_branch) = self.branches.get_mut(&old_head) {
            for layer in old_branch.kv_layers.iter() {
                for &sid in layer.iter() {
                    if self.slabs.release(sid)? {
                        old_reclaimed += 1;
                    }
                }
            }
            for &sid in old_branch.ssm_layers.iter() {
                if self.slabs.release(sid)? {
                    old_reclaimed += 1;
                }
            }
            old_branch.kv_layers = Arc::new(Vec::new());
            old_branch.ssm_layers = Arc::new(Vec::new());
            old_branch.status = BranchStatus::RolledBack;
        }

        let new_head_id = self.alloc_branch_id(app_name, "rebuilt");
        let new_branch = self.compile_ledger_to_branch(
            &new_head_id,
            app_name,
            None,
            profile,
            new_model_sha256,
            &ledger_hash,
            &active_entries,
        )?;
        let new_kv_pages_total = new_branch.total_kv_pages();
        let new_ssm_layers_total = new_branch.ssm_layers.len();
        self.branches.insert(new_head_id.clone(), new_branch);

        let app = self.apps.get_mut(app_name).unwrap();
        app.model_sha256 = new_model_sha256.to_string();
        app.compiled_cache_key = (new_model_sha256.to_string(), ledger_hash.clone());
        app.head_branch_id = new_head_id.clone();
        app.checkpoint_rebuild_count += 1;

        Ok(CheckpointSwapResult {
            app_name: app_name.to_string(),
            old_model_sha256: old_model,
            new_model_sha256: new_model_sha256.to_string(),
            ledger_hash,
            entries_replayed: active_entries.len(),
            old_slabs_reclaimed: old_reclaimed,
            new_head_branch: new_head_id,
            new_kv_pages_total,
            new_ssm_layers_total,
        })
    }

    /// Canary-verified offline ledger compaction.
    ///
    /// Distills verbose `SessionLog` entries into a single `CompactedSummary` entry while keeping
    /// `raw_ledger` strictly append-only. Evaluates all held-out `canaries` against the candidate
    /// compacted view: if ANY canary fails (e.g. when `inject_corruption_drop_key` drops a canary
    /// fact for negative testing), compaction is **rejected** and the old head is preserved intact.
    pub fn compact_ledger(
        &mut self,
        app_name: &str,
        canaries: &[DomainCanary],
        inject_corruption_drop_key: Option<&str>,
    ) -> Result<CompactionResult, String> {
        let (profile, model_sha, old_head, raw_len, old_active) = {
            let app = self
                .apps
                .get(app_name)
                .ok_or_else(|| format!("compact_ledger: app '{app_name}' not found"))?;
            (
                app.profile,
                app.model_sha256.clone(),
                app.head_branch_id.clone(),
                app.raw_ledger.len(),
                app.active_ledger.clone(),
            )
        };
        let old_ledger_hash = compute_ledger_hash(&old_active);

        // Build candidate compacted active ledger: keep non-SessionLog entries + distill SessionLogs
        let mut candidate: Vec<LedgerEntry> = Vec::new();
        let mut distilled_parts: Vec<String> = Vec::new();
        for e in &old_active {
            if let Some(drop_k) = inject_corruption_drop_key {
                if e.key == drop_k {
                    // Deliberate negative-test corruption: drop a canary-protected fact
                    continue;
                }
            }
            if e.kind == LedgerEntryKind::SessionLog {
                distilled_parts.push(format!("{}={}", e.key, e.content));
            } else {
                candidate.push(e.clone());
            }
        }
        if !distilled_parts.is_empty() {
            let summary = make_ledger_entry(
                (raw_len as u64) + 1,
                LedgerEntryKind::CompactedSummary,
                "compacted_session_summary",
                &distilled_parts.join(" | "),
                Some(old_head.clone()),
                true,
            );
            candidate.push(summary);
        }

        // Evaluate held-out domain canaries against candidate compacted state
        let mut failed_canaries = Vec::new();
        for c in canaries {
            let hit = candidate.iter().any(|e| {
                (e.key == c.required_key || e.kind == LedgerEntryKind::CompactedSummary)
                    && e.content.contains(&c.required_substring)
            });
            if !hit {
                failed_canaries.push(c.name.clone());
            }
        }

        let passed_count = canaries.len() - failed_canaries.len();
        if !failed_canaries.is_empty() {
            // REJECT: preserve old head and old active ledger untouched
            return Ok(CompactionResult {
                app_name: app_name.to_string(),
                promoted: false,
                raw_entries_before: raw_len,
                active_entries_before: old_active.len(),
                active_entries_after: old_active.len(),
                canaries_passed: passed_count,
                canaries_total: canaries.len(),
                failed_canaries,
                old_head_branch: old_head.clone(),
                new_head_branch: old_head,
                old_ledger_hash: old_ledger_hash.clone(),
                new_ledger_hash: old_ledger_hash,
            });
        }

        // PROMOTE: compile candidate into fresh head slabs, keep raw_ledger strictly append-only
        let new_ledger_hash = compute_ledger_hash(&candidate);
        let new_head_id = self.alloc_branch_id(app_name, "compacted");
        let new_branch = self.compile_ledger_to_branch(
            &new_head_id,
            app_name,
            Some(old_head.clone()),
            profile,
            &model_sha,
            &new_ledger_hash,
            &candidate,
        )?;
        self.branches.insert(new_head_id.clone(), new_branch);

        let app = self.apps.get_mut(app_name).unwrap();
        // Append the compaction record to raw_ledger so raw history remains strictly append-only
        if let Some(last) = candidate.last() {
            if last.kind == LedgerEntryKind::CompactedSummary {
                app.raw_ledger.push(last.clone());
            }
        }
        app.active_ledger = candidate.clone();
        app.compiled_cache_key = (model_sha, new_ledger_hash.clone());
        app.head_branch_id = new_head_id.clone();
        app.compaction_generation += 1;

        Ok(CompactionResult {
            app_name: app_name.to_string(),
            promoted: true,
            raw_entries_before: raw_len,
            active_entries_before: old_active.len(),
            active_entries_after: candidate.len(),
            canaries_passed: passed_count,
            canaries_total: canaries.len(),
            failed_canaries: Vec::new(),
            old_head_branch: old_head,
            new_head_branch: new_head_id,
            old_ledger_hash,
            new_ledger_hash,
        })
    }
}

fn now_epoch_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn make_ledger_entry(
    seq: u64,
    kind: LedgerEntryKind,
    key: &str,
    content: &str,
    source_branch: Option<String>,
    oracle_passed: bool,
) -> LedgerEntry {
    let mut h = Sha256::new();
    h.update(&seq.to_le_bytes());
    h.update(kind.as_str().as_bytes());
    h.update(b":");
    h.update(key.as_bytes());
    h.update(b":");
    h.update(content.as_bytes());
    LedgerEntry {
        seq,
        timestamp_s: now_epoch_s(),
        kind,
        key: key.to_string(),
        content: content.to_string(),
        source_branch,
        oracle_passed,
        entry_hash: digest_to_hex(&h.finalize()),
    }
}

pub fn compute_ledger_hash(entries: &[LedgerEntry]) -> String {
    let mut h = Sha256::new();
    for e in entries {
        h.update(e.kind.as_str().as_bytes());
        h.update(b"|");
        h.update(e.key.as_bytes());
        h.update(b"|");
        h.update(e.content.as_bytes());
        h.update(b"\n");
    }
    digest_to_hex(&h.finalize())
}

/// Deterministically materialize content-addressed slab bytes for `(model, context, kind, layer, page)`.
fn synthesize_slab_bytes(
    model_sha256: &str,
    context_hash: &str,
    kind_tag: &str,
    layer_idx: usize,
    page_idx: usize,
    byte_len: usize,
) -> Vec<u8> {
    let mut seed_h = Sha256::new();
    seed_h.update(model_sha256.as_bytes());
    seed_h.update(b"|");
    seed_h.update(context_hash.as_bytes());
    seed_h.update(b"|");
    seed_h.update(kind_tag.as_bytes());
    seed_h.update(&(layer_idx as u64).to_le_bytes());
    seed_h.update(&(page_idx as u64).to_le_bytes());
    let seed = seed_h.finalize();

    let mut s = u64::from_le_bytes(seed[0..8].try_into().unwrap()) | 1;
    let mut out = vec![0u8; byte_len];
    let mut i = 0;
    while i + 8 <= byte_len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out[i..i + 8].copy_from_slice(&s.to_le_bytes());
        i += 8;
    }
    if i < byte_len {
        let rem = s.to_le_bytes();
        out[i..byte_len].copy_from_slice(&rem[..byte_len - i]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::sha256_bytes;
    use std::time::Instant;

    #[test]
    fn cow_fork_under_5ms_checkpoint_swap_and_canary_compaction() {
        let slabs = Arc::new(SlabStore::new(32 * 1024 * 1024, None).expect("slab store"));
        let mut tree = HybridStateTree::new(Arc::clone(&slabs));
        let profile = HybridModelProfile::qwen3_8_flash_next();
        let model_v1 = digest_to_hex(&sha256_bytes(b"qwen3.8-flash-next-v1"));
        let model_v2 = digest_to_hex(&sha256_bytes(b"qwen3.8-flash-next-v2"));

        let head = tree
            .create_app("app/fieldsmith", profile, &model_v1, "SI units; verify via fieldsmith-mcp")
            .expect("create_app");
        let base_slabs = slabs.stats().live_slab_count;
        assert_eq!(base_slabs, 12 + 36);

        // Benchmark 120 O(1) CoW forks on 12 KV + 36 SSM layers (< 5 ms gate)
        let mut fork_us = Vec::with_capacity(120);
        let mut forks = Vec::with_capacity(120);
        for i in 0..120 {
            let t0 = Instant::now();
            let fid = tree.fork(&head, &format!("bench{i}")).expect("fork");
            fork_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
            forks.push(fid);
        }
        // Zero new physical slabs allocated across 120 forks!
        assert_eq!(slabs.stats().live_slab_count, base_slabs);
        fork_us.sort_by(|a, b| a.total_cmp(b));
        let p95_us = fork_us[(fork_us.len() * 95) / 100];
        assert!(p95_us < 5_000.0, "CoW fork p95 {p95_us:.1} us exceeded 5 ms");

        for fid in forks {
            tree.rollback(&fid).expect("rollback");
        }

        // Step a speculative fork and prove rollback reclaims its unique slabs
        let f_spec = tree.fork(&head, "spec").unwrap();
        let before_step = slabs.stats().live_slab_count;
        tree.step_branch(&f_spec, "probe", "hertz=250N", 16).unwrap();
        assert_eq!(slabs.stats().live_slab_count, before_step + 12 + 36);
        let reclaimed = tree.rollback(&f_spec).unwrap();
        assert_eq!(reclaimed, (12 + 36) as u64);
        assert_eq!(slabs.stats().live_slab_count, before_step);

        // Append verbose session logs + canary-protected measurement
        tree.append_ledger_entry(
            "app/fieldsmith",
            LedgerEntryKind::Measurement,
            "al6061_yield",
            "yield_target_mpa=276.0",
            true,
        )
        .unwrap();
        for i in 0..4 {
            tree.append_ledger_entry(
                "app/fieldsmith",
                LedgerEntryKind::SessionLog,
                &format!("trace_{i}"),
                &format!("intermediate sweep step {i}"),
                true,
            )
            .unwrap();
        }
        let canaries = vec![DomainCanary {
            name: "al6061_yield_preserved".into(),
            required_key: "al6061_yield".into(),
            required_substring: "276.0".into(),
        }];

        // Negative test: corrupting canary fact MUST reject compaction and preserve old head
        let bad = tree
            .compact_ledger("app/fieldsmith", &canaries, Some("al6061_yield"))
            .unwrap();
        assert!(!bad.promoted);
        assert_eq!(bad.failed_canaries, vec!["al6061_yield_preserved"]);
        assert_eq!(bad.old_head_branch, bad.new_head_branch);

        // Positive test: valid compaction distills 4 session logs -> 1 summary, raw ledger append-only
        let good = tree.compact_ledger("app/fieldsmith", &canaries, None).unwrap();
        assert!(good.promoted);
        assert!(good.active_entries_after < good.active_entries_before);
        assert!(tree.apps["app/fieldsmith"].raw_ledger.len() > good.raw_entries_before);

        // Checkpoint-swap rebuild: changing model_sha256 rebuilds all 12 KV + 36 SSM slabs
        let swap = tree.swap_model_checkpoint("app/fieldsmith", &model_v2).unwrap();
        assert_eq!(swap.new_model_sha256, model_v2);
        assert_eq!(swap.entries_replayed, good.active_entries_after);
        assert_eq!(swap.new_ssm_layers_total, 36);
        assert_eq!(tree.apps["app/fieldsmith"].compiled_cache_key.0, model_v2);
    }
}
