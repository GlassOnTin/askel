//! Resident Multi-Project Context Switcher (`WorkspaceManager`, `V24` Deliverable 1B).
//!
//! Manages `N` simultaneous named project workspaces (`ws/fieldsmith`, `ws/crucible-rt`,
//! `ws/rf-link`, `ws/untrusted-inbox`, plus named sub-branches `<name>@<branch>`):
//! - **Single-Active-GPU-Workspace Invariant:** Switching `switch_workspace(target)` automatically
//!   parks the outgoing active workspace to DDR5 (`0` GPU slabs held while parked) and wakes
//!   `target` onto GPU (`36xSSM + 12xKV` bit-exact restoration).
//! - **Strict Per-Workspace Isolation:** Taint (`Clean` / `UntrustedExternal` / `PrivateFinancial`),
//!   Canonical Replay Ledger (`ledger.jsonl`), immutable paths, and `bwrap` workspace root are
//!   strictly scoped per workspace and never leak across switches.
//! - **Cross-Process NVMe Cold Wake:** Persists any workspace into a tamper-evident `"CRUCV24\0"`
//!   snapshot bound to `model_head4m_sha256` + `ledger_sha256`, with clean Canonical Replay Ledger
//!   fallback on stale or corrupted snapshots.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crucible_engine::prefix_cache::{ServerBranch, ServerEngine, ServerPools};
use crucible_engine::state_tree::{
    load_parked_from_nvme, save_parked_to_nvme, CowStateApi, NvmeSnapshotMeta, ParkedHybridState,
    SnapshotError,
};
use crucible_runtime::gguf::QwenBpeTokenizer;
use crucible_runtime::sha256::{sha256_bytes, Sha256Digest};
use serde_json::{json, Value};

use crate::agent_loop::NATIVE_AGENT_SYSTEM_PROMPT;
use crate::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceTaint {
    Clean,
    UntrustedExternal,
    PrivateFinancial,
}

impl WorkspaceTaint {
    pub fn as_str(&self) -> &'static str {
        match self {
            WorkspaceTaint::Clean => "Clean",
            WorkspaceTaint::UntrustedExternal => "UntrustedExternal",
            WorkspaceTaint::PrivateFinancial => "PrivateFinancial",
        }
    }

    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "clean" => Ok(WorkspaceTaint::Clean),
            "untrusted" | "untrustedexternal" | "untrusted_external" => {
                Ok(WorkspaceTaint::UntrustedExternal)
            }
            "financial" | "privatefinancial" | "private_financial" => {
                Ok(WorkspaceTaint::PrivateFinancial)
            }
            other => Err(format!("unknown workspace taint '{other}'")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LedgerEntry {
    pub seq: usize,
    pub role: String,
    pub content: String,
    pub token_count: usize,
}

pub enum BranchSlot {
    ActiveGpu(ServerBranch),
    ParkedDdr5(ParkedHybridState),
}

pub struct WorkspaceEntry {
    pub name: String,
    pub workspace_root: PathBuf,
    pub immutable_rel_paths: Vec<String>,
    pub taint: WorkspaceTaint,
    pub ledger_path: PathBuf,
    pub ledger_entries: Vec<LedgerEntry>,
    pub slot: BranchSlot,
    pub committed_tokens: usize,
    pub initial_prefill_ms: f64,
}

#[derive(Debug, Clone)]
pub struct SwitchMetrics {
    pub outgoing: Option<String>,
    pub target: String,
    pub park_ms: f64,
    pub wake_ms: f64,
    pub total_ms: f64,
    pub outgoing_slabs_released: (usize, usize),
    pub active_slabs_after: (usize, usize),
}

#[derive(Debug, Clone)]
pub struct ForkMetrics {
    pub parent: String,
    pub child: String,
    pub cow_fork_us: f64,
    pub parent_park_ms: f64,
    pub active_slabs_after: (usize, usize),
}

#[derive(Debug, Clone)]
pub struct WorkspaceStatusRow {
    pub name: String,
    pub location: String,
    pub committed_tokens: usize,
    pub taint: String,
    pub ddr5_mib: f64,
    pub workspace_root: PathBuf,
    pub ledger_entries: usize,
}

fn sanitize_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '@' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn serialize_ledger_jsonl(entries: &[LedgerEntry]) -> String {
    let mut out = String::new();
    for e in entries {
        let line = json!({
            "seq": e.seq,
            "role": e.role,
            "content": e.content,
            "token_count": e.token_count,
        });
        out.push_str(&line.to_string());
        out.push('\n');
    }
    out
}

fn parse_ledger_jsonl(raw: &str) -> Result<Vec<LedgerEntry>, String> {
    let mut entries = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let v: Value =
            serde_json::from_str(t).map_err(|e| format!("ledger line {}: {e}", idx + 1))?;
        entries.push(LedgerEntry {
            seq: v.get("seq").and_then(Value::as_u64).unwrap_or(idx as u64) as usize,
            role: v
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user")
                .to_string(),
            content: v
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            token_count: v.get("token_count").and_then(Value::as_u64).unwrap_or(0) as usize,
        });
    }
    Ok(entries)
}

/// Build the exact chat prompt string represented by a Canonical Replay Ledger.
pub fn render_ledger_prompt(entries: &[LedgerEntry]) -> String {
    let mut prompt = String::new();
    for e in entries {
        if e.role == "raw" {
            prompt.push_str(&e.content);
        } else {
            prompt.push_str(&format!(
                "<|im_start|>{}\n{}<|im_end|>\n",
                e.role, e.content
            ));
        }
    }
    prompt
}

/// Multi-workspace resident context switcher with single-active-GPU-workspace DDR5 parking.
pub struct WorkspaceManager {
    state_dir: PathBuf,
    workspaces: BTreeMap<String, WorkspaceEntry>,
    active_name: Option<String>,
}

impl WorkspaceManager {
    pub fn new(state_dir: PathBuf) -> Result<Self, String> {
        fs::create_dir_all(&state_dir)
            .map_err(|e| format!("mkdir {}: {e}", state_dir.display()))?;
        Ok(Self {
            state_dir,
            workspaces: BTreeMap::new(),
            active_name: None,
        })
    }

    pub fn active_name(&self) -> Option<&str> {
        self.active_name.as_deref()
    }

    pub fn get(&self, name: &str) -> Option<&WorkspaceEntry> {
        self.workspaces.get(name)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut WorkspaceEntry> {
        self.workspaces.get_mut(name)
    }

    /// Count how many workspaces currently hold GPU slabs (invariant: always `<= 1`).
    pub fn active_gpu_workspace_count(&self) -> usize {
        self.workspaces
            .values()
            .filter(|w| matches!(w.slot, BranchSlot::ActiveGpu(_)))
            .count()
    }

    /// Park the currently active workspace (if any) to host DDR5 RAM, releasing ALL its GPU slabs.
    pub fn park_active_to_ddr5<'c0, 'c1>(
        &mut self,
        engine: &ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
    ) -> Result<Option<(String, f64, (usize, usize))>, String> {
        let Some(cur_name) = self.active_name.take() else {
            return Ok(None);
        };
        let entry = self
            .workspaces
            .get_mut(&cur_name)
            .ok_or_else(|| format!("active workspace '{cur_name}' missing"))?;
        let t0 = Instant::now();
        let placeholder = BranchSlot::ParkedDdr5(ParkedHybridState::Single(
            crucible_engine::state_tree::ParkedStageState {
                tokens_committed: 0,
                mtp_kv_len: 0,
                token_history: Vec::new(),
                ssm_state_slabs: Vec::new(),
                ssm_conv_slabs: Vec::new(),
                ple_conv_slab: Vec::new(),
                idx_raw_tail_slabs: Vec::new(),
                kv_layers: Vec::new(),
                gpu_slabs_released: 0,
            },
        ));
        let prev = std::mem::replace(&mut entry.slot, placeholder);
        match prev {
            BranchSlot::ActiveGpu(br) => {
                let parked = engine.park_branch_to_ddr5(br, pools)?;
                let released = parked.gpu_slabs_released();
                let park_ms = t0.elapsed().as_secs_f64() * 1000.0;
                entry.slot = BranchSlot::ParkedDdr5(parked);
                Ok(Some((cur_name, park_ms, released)))
            }
            BranchSlot::ParkedDdr5(p) => {
                entry.slot = BranchSlot::ParkedDdr5(p);
                Ok(Some((cur_name, 0.0, (0, 0))))
            }
        }
    }

    /// Open a new named workspace, park any previous active workspace to DDR5, prefill
    /// `initial_context` onto GPU, persist its Canonical Replay Ledger (`ledger.jsonl`), and
    /// make it the single active GPU workspace.
    #[allow(clippy::too_many_arguments)]
    pub fn open_workspace<'c0, 'c1>(
        &mut self,
        name: &str,
        workspace_root: PathBuf,
        immutable_rel_paths: Vec<String>,
        taint: WorkspaceTaint,
        initial_context: &str,
        engine: &mut ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
        tok: &QwenBpeTokenizer,
    ) -> Result<(usize, f64), String> {
        if self.workspaces.contains_key(name) {
            return Err(format!("workspace '{name}' is already open"));
        }
        // Single-active-GPU invariant: park outgoing workspace first!
        let _ = self.park_active_to_ddr5(engine, pools)?;

        let ws_dir = self.state_dir.join(sanitize_name(name));
        fs::create_dir_all(&ws_dir).map_err(|e| format!("mkdir {}: {e}", ws_dir.display()))?;
        let ledger_path = ws_dir.join("ledger.jsonl");

        let sys_entry = LedgerEntry {
            seq: 0,
            role: "raw".into(),
            content: NATIVE_AGENT_SYSTEM_PROMPT.to_string(),
            token_count: tok.encode(NATIVE_AGENT_SYSTEM_PROMPT, true).len(),
        };
        let usr_entry = LedgerEntry {
            seq: 1,
            role: "user".into(),
            content: initial_context.to_string(),
            token_count: tok.encode(initial_context, false).len(),
        };
        let ledger_entries = vec![sys_entry, usr_entry];
        let prompt = render_ledger_prompt(&ledger_entries);
        let ids = tok.encode(&prompt, true);

        let mut br = engine.cow_new_branch(pools)?;
        let t0 = Instant::now();
        let _ = engine.prefill_tokens_batched(&ids, false, false, pools, &mut br)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let ledger_text = serialize_ledger_jsonl(&ledger_entries);
        fs::write(&ledger_path, &ledger_text)
            .map_err(|e| format!("write {}: {e}", ledger_path.display()))?;

        let committed = ids.len();
        self.workspaces.insert(
            name.to_string(),
            WorkspaceEntry {
                name: name.to_string(),
                workspace_root,
                immutable_rel_paths,
                taint,
                ledger_path,
                ledger_entries,
                slot: BranchSlot::ActiveGpu(br),
                committed_tokens: committed,
                initial_prefill_ms: prefill_ms,
            },
        );
        self.active_name = Some(name.to_string());
        Ok((committed, prefill_ms))
    }

    /// Switch the single active GPU workspace to `target`, parking the outgoing workspace to DDR5
    /// (`0` GPU slabs retained) and waking `target` onto GPU.
    pub fn switch_workspace<'c0, 'c1>(
        &mut self,
        target: &str,
        engine: &ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
    ) -> Result<SwitchMetrics, String> {
        if !self.workspaces.contains_key(target) {
            return Err(format!("workspace '{target}' not found"));
        }
        if self.active_name.as_deref() == Some(target) {
            return Ok(SwitchMetrics {
                outgoing: Some(target.to_string()),
                target: target.to_string(),
                park_ms: 0.0,
                wake_ms: 0.0,
                total_ms: 0.0,
                outgoing_slabs_released: (0, 0),
                active_slabs_after: engine.cow_live_slabs(pools),
            });
        }
        let t_all = Instant::now();
        let (outgoing, park_ms, outgoing_slabs_released) =
            match self.park_active_to_ddr5(engine, pools)? {
                Some((out_name, ms, rel)) => (Some(out_name), ms, rel),
                None => (None, 0.0, (0, 0)),
            };

        // Wake target from DDR5 onto GPU!
        let entry = self
            .workspaces
            .get_mut(target)
            .ok_or_else(|| format!("workspace '{target}' missing"))?;
        let t_wake = Instant::now();
        let live_br = match &entry.slot {
            BranchSlot::ParkedDdr5(parked) => engine.wake_branch_from_ddr5(parked, pools)?,
            BranchSlot::ActiveGpu(_) => {
                return Err(format!("invariant error: '{target}' already ActiveGpu"));
            }
        };
        let wake_ms = t_wake.elapsed().as_secs_f64() * 1000.0;
        entry.slot = BranchSlot::ActiveGpu(live_br);
        self.active_name = Some(target.to_string());

        Ok(SwitchMetrics {
            outgoing,
            target: target.to_string(),
            park_ms,
            wake_ms,
            total_ms: t_all.elapsed().as_secs_f64() * 1000.0,
            outgoing_slabs_released,
            active_slabs_after: engine.cow_live_slabs(pools),
        })
    }

    /// Create a named sub-branch (`<parent>@<branch_label>`) via `O(1)` CoW fork (if parent is
    /// active on GPU) or DDR5 clone (if parent is parked), preserving the single-active-GPU
    /// invariant by parking the outgoing parent to DDR5 and activating the child branch!
    pub fn fork_sub_branch<'c0, 'c1>(
        &mut self,
        parent_name: &str,
        branch_label: &str,
        engine: &ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
    ) -> Result<ForkMetrics, String> {
        let child_name = format!("{parent_name}@{branch_label}");
        if self.workspaces.contains_key(&child_name) {
            return Err(format!("sub-branch '{child_name}' already exists"));
        }
        if !self.workspaces.contains_key(parent_name) {
            return Err(format!("parent workspace '{parent_name}' not found"));
        }

        // If parent is NOT currently active, switch to it (or clone from DDR5).
        // If parent IS active on GPU: O(1) CoW fork, then park parent to DDR5 so ONLY child holds GPU!
        let (child_slot, cow_fork_us, parent_park_ms) =
            if self.active_name.as_deref() == Some(parent_name) {
                let t_fork = Instant::now();
                let child_br = match &self.workspaces[parent_name].slot {
                    BranchSlot::ActiveGpu(br) => engine.cow_fork(br, pools),
                    BranchSlot::ParkedDdr5(_) => {
                        return Err("invariant violation: active parent not on GPU".into());
                    }
                };
                let fork_us = t_fork.elapsed().as_secs_f64() * 1e6;
                // Park parent to DDR5 so only child stays active on GPU!
                let park_ms = self
                    .park_active_to_ddr5(engine, pools)?
                    .map(|(_, ms, _)| ms)
                    .unwrap_or(0.0);
                (BranchSlot::ActiveGpu(child_br), fork_us, park_ms)
            } else {
                // Park whatever else is active, then wake a DDR5 clone of parent!
                let park_ms = self
                    .park_active_to_ddr5(engine, pools)?
                    .map(|(_, ms, _)| ms)
                    .unwrap_or(0.0);
                let t_fork = Instant::now();
                let parked_clone = match &self.workspaces[parent_name].slot {
                    BranchSlot::ParkedDdr5(p) => p.clone(),
                    BranchSlot::ActiveGpu(_) => {
                        return Err("invariant violation: inactive parent on GPU".into());
                    }
                };
                let fork_us = t_fork.elapsed().as_secs_f64() * 1e6;
                let child_br = engine.wake_branch_from_ddr5(&parked_clone, pools)?;
                (BranchSlot::ActiveGpu(child_br), fork_us, park_ms)
            };

        let parent = &self.workspaces[parent_name];
        let ws_dir = self.state_dir.join(sanitize_name(&child_name));
        fs::create_dir_all(&ws_dir).map_err(|e| format!("mkdir {}: {e}", ws_dir.display()))?;
        let ledger_path = ws_dir.join("ledger.jsonl");
        let ledger_entries = parent.ledger_entries.clone();
        fs::write(&ledger_path, serialize_ledger_jsonl(&ledger_entries))
            .map_err(|e| format!("write {}: {e}", ledger_path.display()))?;

        let entry = WorkspaceEntry {
            name: child_name.clone(),
            workspace_root: parent.workspace_root.clone(),
            immutable_rel_paths: parent.immutable_rel_paths.clone(),
            taint: parent.taint,
            ledger_path,
            ledger_entries,
            slot: child_slot,
            committed_tokens: parent.committed_tokens,
            initial_prefill_ms: 0.0,
        };
        self.workspaces.insert(child_name.clone(), entry);
        self.active_name = Some(child_name.clone());

        Ok(ForkMetrics {
            parent: parent_name.to_string(),
            child: child_name,
            cow_fork_us,
            parent_park_ms,
            active_slabs_after: engine.cow_live_slabs(pools),
        })
    }

    /// Drop a workspace or sub-branch cleanly, releasing all GPU slabs if active.
    pub fn drop_workspace<'c0, 'c1>(
        &mut self,
        name: &str,
        engine: &ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
    ) -> Result<(), String> {
        let mut entry = self
            .workspaces
            .remove(name)
            .ok_or_else(|| format!("workspace '{name}' not found"))?;
        if let BranchSlot::ActiveGpu(ref mut br) = entry.slot {
            engine.cow_rollback(br, pools);
        }
        if self.active_name.as_deref() == Some(name) {
            self.active_name = None;
        }
        Ok(())
    }

    /// Close all open workspaces cleanly and release every GPU slab (`(0, 0)` leaked).
    pub fn close_all<'c0, 'c1>(
        &mut self,
        engine: &ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
    ) {
        let names: Vec<String> = self.workspaces.keys().cloned().collect();
        for name in names {
            let _ = self.drop_workspace(&name, engine, pools);
        }
    }

    /// Compute the SHA-256 digest of a workspace's persisted Canonical Replay Ledger.
    pub fn ledger_sha256(&self, name: &str) -> Result<Sha256Digest, String> {
        let entry = self
            .workspaces
            .get(name)
            .ok_or_else(|| format!("workspace '{name}' not found"))?;
        let bytes = fs::read(&entry.ledger_path)
            .map_err(|e| format!("read {}: {e}", entry.ledger_path.display()))?;
        Ok(sha256_bytes(&bytes))
    }

    /// Persist a workspace (`ledger.jsonl` + `state.crucv24`) to `snap_dir` on NVMe.
    /// If the workspace is currently active on GPU, parks it to DDR5 first (then keeps it parked
    /// cleanly so zero GPU slabs remain held unless woken).
    pub fn save_workspace_to_nvme<'c0, 'c1>(
        &mut self,
        name: &str,
        snap_dir: &Path,
        model_head4m_sha256: Sha256Digest,
        engine: &ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
    ) -> Result<(NvmeSnapshotMeta, Sha256Digest), String> {
        if !self.workspaces.contains_key(name) {
            return Err(format!("workspace '{name}' not found"));
        }
        if self.active_name.as_deref() == Some(name) {
            let _ = self.park_active_to_ddr5(engine, pools)?;
        }
        fs::create_dir_all(snap_dir)
            .map_err(|e| format!("mkdir {}: {e}", snap_dir.display()))?;
        let entry = self
            .workspaces
            .get(name)
            .ok_or_else(|| format!("workspace '{name}' missing"))?;
        let ledger_text = serialize_ledger_jsonl(&entry.ledger_entries);
        let ledger_dst = snap_dir.join("ledger.jsonl");
        fs::write(&ledger_dst, &ledger_text)
            .map_err(|e| format!("write {}: {e}", ledger_dst.display()))?;
        let ledger_sha = sha256_bytes(ledger_text.as_bytes());

        let parked = match &entry.slot {
            BranchSlot::ParkedDdr5(p) => p,
            BranchSlot::ActiveGpu(_) => {
                return Err("expected parked state after park_active_to_ddr5".into());
            }
        };
        let snap_path = snap_dir.join("state.crucv24");
        let meta = save_parked_to_nvme(parked, &snap_path, model_head4m_sha256, ledger_sha)
            .map_err(|e| e.to_string())?;
        Ok((meta, ledger_sha))
    }

    /// Cold-wake a workspace from an NVMe snapshot directory (`ledger.jsonl` + `state.crucv24`)
    /// into a fresh or running process, strictly verifying `model_head4m_sha256`, `ledger_sha256`,
    /// and `payload_sha256`. Returns `Err(SnapshotError::SnapshotStaleOrCorrupt(_))` on any
    /// corruption or stale ledger so the caller can fall back to [`Self::rebuild_from_ledger`].
    #[allow(clippy::too_many_arguments)]
    pub fn wake_workspace_from_nvme<'c0, 'c1>(
        &mut self,
        name: &str,
        workspace_root: PathBuf,
        snap_dir: &Path,
        immutable_rel_paths: Vec<String>,
        taint: WorkspaceTaint,
        expected_model_sha: Sha256Digest,
        engine: &ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
    ) -> Result<(usize, f64), SnapshotError> {
        let ledger_path = snap_dir.join("ledger.jsonl");
        let ledger_raw = fs::read_to_string(&ledger_path)
            .map_err(|e| SnapshotError::Io(format!("read {}: {e}", ledger_path.display())))?;
        let ledger_sha = sha256_bytes(ledger_raw.as_bytes());
        let ledger_entries =
            parse_ledger_jsonl(&ledger_raw).map_err(SnapshotError::SnapshotStaleOrCorrupt)?;

        let snap_path = snap_dir.join("state.crucv24");
        let t0 = Instant::now();
        let parked = load_parked_from_nvme(&snap_path, expected_model_sha, ledger_sha)?;

        // Park any currently active workspace before waking the NVMe state onto GPU.
        self.park_active_to_ddr5(engine, pools)
            .map_err(SnapshotError::Io)?;
        let br = engine
            .wake_branch_from_ddr5(&parked, pools)
            .map_err(SnapshotError::Io)?;
        let wake_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let committed = parked.tokens_committed();

        let ws_dir = self.state_dir.join(sanitize_name(name));
        let _ = fs::create_dir_all(&ws_dir);
        let local_ledger = ws_dir.join("ledger.jsonl");
        let _ = fs::write(&local_ledger, &ledger_raw);

        self.workspaces.insert(
            name.to_string(),
            WorkspaceEntry {
                name: name.to_string(),
                workspace_root,
                immutable_rel_paths,
                taint,
                ledger_path: local_ledger,
                ledger_entries,
                slot: BranchSlot::ActiveGpu(br),
                committed_tokens: committed,
                initial_prefill_ms: wake_ms,
            },
        );
        self.active_name = Some(name.to_string());
        Ok((committed, wake_ms))
    }

    /// Clean fallback when an NVMe snapshot is stale or corrupted: rebuild the workspace's GPU
    /// state directly from its human-readable Canonical Replay Ledger (`<snap_dir>/ledger.jsonl`).
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_from_ledger<'c0, 'c1>(
        &mut self,
        name: &str,
        workspace_root: PathBuf,
        snap_dir: &Path,
        immutable_rel_paths: Vec<String>,
        taint: WorkspaceTaint,
        engine: &mut ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
        tok: &QwenBpeTokenizer,
    ) -> Result<(usize, f64), String> {
        let ledger_path = snap_dir.join("ledger.jsonl");
        let ledger_raw = fs::read_to_string(&ledger_path)
            .map_err(|e| format!("read {}: {e}", ledger_path.display()))?;
        let ledger_entries = parse_ledger_jsonl(&ledger_raw)?;
        let prompt = render_ledger_prompt(&ledger_entries);
        let ids = tok.encode(&prompt, true);

        let _ = self.park_active_to_ddr5(engine, pools)?;
        if self.workspaces.contains_key(name) {
            self.drop_workspace(name, engine, pools)?;
        }
        let mut br = engine.cow_new_branch(pools)?;
        let t0 = Instant::now();
        let _ = engine.prefill_tokens_batched(&ids, false, false, pools, &mut br)?;
        let rebuild_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let ws_dir = self.state_dir.join(sanitize_name(name));
        fs::create_dir_all(&ws_dir).map_err(|e| format!("mkdir {}: {e}", ws_dir.display()))?;
        let local_ledger = ws_dir.join("ledger.jsonl");
        fs::write(&local_ledger, &ledger_raw)
            .map_err(|e| format!("write {}: {e}", local_ledger.display()))?;

        let committed = ids.len();
        self.workspaces.insert(
            name.to_string(),
            WorkspaceEntry {
                name: name.to_string(),
                workspace_root,
                immutable_rel_paths,
                taint,
                ledger_path: local_ledger,
                ledger_entries,
                slot: BranchSlot::ActiveGpu(br),
                committed_tokens: committed,
                initial_prefill_ms: rebuild_ms,
            },
        );
        self.active_name = Some(name.to_string());
        Ok((committed, rebuild_ms))
    }

    /// Borrow the active workspace's live GPU `ServerBranch` for direct engine probes / decode.
    pub fn active_branch_mut(&mut self) -> Result<&mut ServerBranch, String> {
        let active = self
            .active_name
            .clone()
            .ok_or_else(|| "no active GPU workspace".to_string())?;
        let entry = self
            .workspaces
            .get_mut(&active)
            .ok_or_else(|| format!("active workspace '{active}' missing"))?;
        match &mut entry.slot {
            BranchSlot::ActiveGpu(br) => Ok(br),
            BranchSlot::ParkedDdr5(_) => {
                Err(format!("workspace '{active}' is parked in DDR5, not ActiveGpu"))
            }
        }
    }

    /// Enforce per-workspace taint policy via `artifacts/agent-orchestrator.wasm`.
    pub fn evaluate_assistant_turn_in_wasm(
        &self,
        orchestrator: &WasmTurnOrchestrator,
        name: &str,
        raw_assistant_text: &str,
        turn_idx: usize,
        max_turns: usize,
        last_test_passed: bool,
    ) -> Result<(OrchestratorDecision, f64), String> {
        let entry = self
            .workspaces
            .get(name)
            .ok_or_else(|| format!("workspace '{name}' not found"))?;
        orchestrator.decide(
            raw_assistant_text,
            entry.taint.as_str(),
            &entry.immutable_rel_paths,
            turn_idx,
            max_turns,
            last_test_passed,
        )
    }

    /// Enforce Tier 3/4 taint gate directly on a workspace (`UntrustedExternal` -> `TaintEscalationDenied`).
    pub fn require_clean_for_tier3_or_4(&self, name: &str) -> Result<(), String> {
        let entry = self
            .workspaces
            .get(name)
            .ok_or_else(|| format!("workspace '{name}' not found"))?;
        if entry.taint == WorkspaceTaint::UntrustedExternal {
            return Err(format!(
                "TaintEscalationDenied: workspace '{}' has UntrustedExternal taint",
                entry.name
            ));
        }
        Ok(())
    }

    /// Append a new user/assistant turn to the active workspace's GPU branch and Canonical Replay Ledger.
    pub fn append_turn_text<'c0, 'c1>(
        &mut self,
        role: &str,
        content: &str,
        engine: &mut ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
        tok: &QwenBpeTokenizer,
    ) -> Result<usize, String> {
        let active = self
            .active_name
            .clone()
            .ok_or_else(|| "no active GPU workspace".to_string())?;
        let chunk = format!("<|im_start|>{role}\n{content}<|im_end|>\n");
        let ids = tok.encode(&chunk, true);
        let entry = self
            .workspaces
            .get_mut(&active)
            .ok_or_else(|| format!("active workspace '{active}' missing"))?;
        let br = match &mut entry.slot {
            BranchSlot::ActiveGpu(b) => b,
            BranchSlot::ParkedDdr5(_) => return Err("active workspace not on GPU".into()),
        };
        let _ = engine.prefill_tokens_batched(&ids, false, false, pools, br)?;
        entry.committed_tokens += ids.len();
        let next_seq = entry.ledger_entries.len();
        entry.ledger_entries.push(LedgerEntry {
            seq: next_seq,
            role: role.to_string(),
            content: content.to_string(),
            token_count: ids.len(),
        });
        fs::write(&entry.ledger_path, serialize_ledger_jsonl(&entry.ledger_entries))
            .map_err(|e| format!("write {}: {e}", entry.ledger_path.display()))?;
        Ok(ids.len())
    }

    pub fn list_workspaces(&self) -> Vec<WorkspaceStatusRow> {
        self.workspaces
            .values()
            .map(|w| {
                let (loc, ddr5_mib) = match &w.slot {
                    BranchSlot::ActiveGpu(_) => ("GPU (active)".to_string(), 0.0),
                    BranchSlot::ParkedDdr5(p) => (
                        "DDR5 (parked, 0 GPU slabs)".to_string(),
                        (p.approx_ddr5_bytes() as f64) / (1024.0 * 1024.0),
                    ),
                };
                WorkspaceStatusRow {
                    name: w.name.clone(),
                    location: loc,
                    committed_tokens: w.committed_tokens,
                    taint: w.taint.as_str().to_string(),
                    ddr5_mib,
                    workspace_root: w.workspace_root.clone(),
                    ledger_entries: w.ledger_entries.len(),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_roundtrip_and_taint_parsing() {
        let entries = vec![
            LedgerEntry {
                seq: 0,
                role: "system".into(),
                content: "sys".into(),
                token_count: 5,
            },
            LedgerEntry {
                seq: 1,
                role: "user".into(),
                content: "hello\nworld".into(),
                token_count: 4,
            },
        ];
        let raw = serialize_ledger_jsonl(&entries);
        let parsed = parse_ledger_jsonl(&raw).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[1].content, "hello\nworld");
        assert_eq!(
            WorkspaceTaint::from_str("UntrustedExternal").unwrap(),
            WorkspaceTaint::UntrustedExternal
        );
        assert_eq!(
            WorkspaceTaint::from_str("Clean").unwrap(),
            WorkspaceTaint::Clean
        );
    }
}
