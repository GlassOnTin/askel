//! Zero-GPU Pure-Rust CPU Backend for `crucible-mux` (`--backend cpu`, `V25` Deliverable 1).
//!
//! Runs directly on `askel_runtime::qwen_engine::{QwenModel, NeuralKvBranch}` + `SlabStore`
//! with **ZERO `libcuda.so` calls and `0 MiB` GPU VRAM** so any Linux developer on a CPU-only
//! laptop can open, switch (DDR5 park/wake with `0.000e0` logit restoration), fork (`O(1)` CoW),
//! diff, promote, rollback, save/cold-wake (tamper-evident `"CRUCCPU\0"` NVMe snapshots), ask,
//! and run contained `bwrap` + `WASIp2` coding tasks.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use askel_engine::state_tree::{NvmeSnapshotMeta, SnapshotError};
use askel_runtime::gguf::QwenBpeTokenizer;
use askel_runtime::qwen_engine::{argmax_f32, NeuralKvBranch, QwenModel};
use askel_runtime::sha256::{sha256_bytes, Sha256Digest};
use askel_runtime::slab::SlabStore;

use crate::context_mgmt::{
    compact_ledger_entries, normalize_legacy_ledger_entries, normalize_tool_response_chatml,
    CompactMetrics,
};
use crate::cow_forge_fold::{
    build_folded_forge_exchange, CowBranchSession, ForgeEpisode,
};
pub use crate::cpu_snapshot::*;
use crate::git_worktree::{
    create_worktree_fork, format_worktree_branch_name, git_worktree_diff,
    git_worktree_diff_verified, git_worktree_rollback, git_worktree_rollback_verified,
    is_git_repo, promote_to_git_branch_verified, remove_worktree, GitWorktreeMeta,
};
use crate::resident_tools::{
    build_interactive_system_prompt, execute_resident_tool_call_cancellable, format_tool_trace,
    inject_step_limit_note, ToolAskMetrics, ToolCallStreamFilter,
};
use crate::sandbox_exec::{
    run_contained_cargo_test, upgrade_legacy_interactive_immutables, write_workspace_file_nofollow,
    WorkspaceSnapshot,
};
use crate::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};
use crate::wasm_tool_store::WasmToolStore;
use crate::workspace_mux::{
    apply_promoted_changes, capture_snapshot_or_empty, compute_workspace_diff,
    heal_dangling_tool_call_ledger, parse_ledger_jsonl, read_auto_save_manifest,
    refresh_ledger_system_prompt, render_ledger_prompt, sanitize_name, serialize_ledger_jsonl,
    write_auto_save_manifest, AskMetrics, AutoSaveWorkspaceMeta, LedgerEntry, PromoteResult,
    WorkspaceDiff, WorkspaceStatusRow, WorkspaceTaint,
};

pub enum CpuBranchSlot {
    Active(NeuralKvBranch),
    Parked(ParkedCpuState),
}

pub struct CpuWorkspaceEntry {
    pub name: String,
    pub workspace_root: PathBuf,
    pub parent_root: Option<PathBuf>,
    pub git_worktree: Option<GitWorktreeMeta>,
    pub immutable_rel_paths: Vec<String>,
    pub taint: WorkspaceTaint,
    pub ledger_path: PathBuf,
    pub ledger_entries: Vec<LedgerEntry>,
    pub baseline_snapshot: WorkspaceSnapshot,
    pub checkpoint_parked: Option<ParkedCpuState>,
    pub checkpoint_ledger_len: Option<usize>,
    pub slot: CpuBranchSlot,
    pub committed_tokens: usize,
    pub initial_prefill_ms: f64,
    pub poisoned: bool,
}

#[derive(Debug, Clone)]
pub struct CpuSwitchMetrics {
    pub outgoing: Option<String>,
    pub target: String,
    pub park_ms: f64,
    pub wake_ms: f64,
    pub total_ms: f64,
    pub active_slabs_after: usize,
}

#[derive(Debug, Clone)]
pub struct CpuForkMetrics {
    pub parent: String,
    pub child: String,
    pub cow_fork_us: f64,
    pub git_worktree_ms: f64,
    pub parent_park_ms: f64,
    pub git_branch: Option<String>,
}

/// Zero-GPU Pure-Rust CPU Multi-Project Workspace Switcher.
pub struct CpuWorkspaceManager {
    state_dir: PathBuf,
    slabs: Arc<SlabStore>,
    workspaces: BTreeMap<String, CpuWorkspaceEntry>,
    active_name: Option<String>,
}

impl CpuWorkspaceManager {
    pub fn new(state_dir: PathBuf) -> Result<Self, String> {
        fs::create_dir_all(&state_dir)
            .map_err(|e| format!("mkdir {}: {e}", state_dir.display()))?;
        let slabs = Arc::new(SlabStore::new(16 * 1024 * 1024, None)?);
        Ok(Self {
            state_dir,
            slabs,
            workspaces: BTreeMap::new(),
            active_name: None,
        })
    }

    pub fn active_name(&self) -> Option<&str> {
        self.active_name.as_deref()
    }

    pub fn state_dir(&self) -> &Path {
        &self.state_dir
    }

    pub fn live_slab_count(&self) -> usize {
        self.slabs.stats().live_slab_count
    }

    pub fn active_workspace_count(&self) -> usize {
        self.workspaces
            .values()
            .filter(|w| matches!(w.slot, CpuBranchSlot::Active(_)))
            .count()
    }

    pub fn get(&self, name: &str) -> Option<&CpuWorkspaceEntry> {
        self.workspaces.get(name)
    }

    pub fn park_active(&mut self) -> Result<Option<(String, f64)>, String> {
        let Some(cur_name) = self.active_name.take() else {
            return Ok(None);
        };
        let entry = self
            .workspaces
            .get_mut(&cur_name)
            .ok_or_else(|| format!("active CPU workspace '{cur_name}' missing"))?;
        let t0 = Instant::now();
        let placeholder = CpuBranchSlot::Parked(ParkedCpuState {
            n_layer: 0,
            n_kv_embd: 0,
            tokens_committed: 0,
            layer_pages: Vec::new(),
            hybrid_bytes: None,
        });
        let prev = std::mem::replace(&mut entry.slot, placeholder);
        match prev {
            CpuBranchSlot::Active(br) => {
                let parked = park_cpu_branch(br)?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                entry.slot = CpuBranchSlot::Parked(parked);
                Ok(Some((cur_name, ms)))
            }
            CpuBranchSlot::Parked(p) => {
                entry.slot = CpuBranchSlot::Parked(p);
                Ok(Some((cur_name, 0.0)))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_workspace(
        &mut self,
        name: &str,
        workspace_root: PathBuf,
        immutable_rel_paths: Vec<String>,
        taint: WorkspaceTaint,
        initial_context: &str,
        model: &QwenModel,
        tok: &QwenBpeTokenizer,
    ) -> Result<(usize, f64), String> {
        self.open_workspace_with_system_prompt(
            name,
            workspace_root,
            immutable_rel_paths,
            taint,
            initial_context,
            WasmTurnOrchestrator::default_system_prompt(),
            model,
            tok,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_workspace_with_system_prompt(
        &mut self,
        name: &str,
        workspace_root: PathBuf,
        immutable_rel_paths: Vec<String>,
        taint: WorkspaceTaint,
        initial_context: &str,
        sys_prompt: &str,
        model: &QwenModel,
        tok: &QwenBpeTokenizer,
    ) -> Result<(usize, f64), String> {
        if self.workspaces.contains_key(name) {
            return Err(format!("workspace '{name}' is already open"));
        }
        let _ = self.park_active()?;

        let ws_dir = self.state_dir.join(sanitize_name(name));
        fs::create_dir_all(&ws_dir).map_err(|e| format!("mkdir {}: {e}", ws_dir.display()))?;
        let ledger_path = ws_dir.join("ledger.jsonl");

        let ledger_entries = vec![
            LedgerEntry {
                seq: 0,
                role: "raw".into(),
                content: sys_prompt.to_string(),
                token_count: tok.encode(sys_prompt, true).len(),
            },
            LedgerEntry {
                seq: 1,
                role: "user".into(),
                content: initial_context.to_string(),
                token_count: tok.encode(initial_context, false).len(),
            },
        ];
        let prompt = render_ledger_prompt(&ledger_entries);
        let ids = tok.encode(&prompt, true);

        let mut br = NeuralKvBranch::new(
            Arc::clone(&self.slabs),
            model.cfg.n_layer,
            model.cfg.n_kv_embd,
        );
        let t0 = Instant::now();
        let _ = model.prefill(&ids, &mut br)?;
        br.commit_all_tails()?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

        fs::write(&ledger_path, serialize_ledger_jsonl(&ledger_entries))
            .map_err(|e| format!("write {}: {e}", ledger_path.display()))?;

        let baseline_snapshot = capture_snapshot_or_empty(&workspace_root);
        let committed = ids.len();
        self.workspaces.insert(
            name.to_string(),
            CpuWorkspaceEntry {
                name: name.to_string(),
                workspace_root,
                parent_root: None,
                git_worktree: None,
                immutable_rel_paths,
                taint,
                ledger_path,
                ledger_entries,
                baseline_snapshot,
                checkpoint_parked: None,
                checkpoint_ledger_len: None,
                slot: CpuBranchSlot::Active(br),
                committed_tokens: committed,
                initial_prefill_ms: prefill_ms,
                poisoned: false,
            },
        );
        self.active_name = Some(name.to_string());
        Ok((committed, prefill_ms))
    }

    pub fn switch_workspace(&mut self, target: &str) -> Result<CpuSwitchMetrics, String> {
        if !self.workspaces.contains_key(target) {
            return Err(format!("workspace '{target}' not found"));
        }
        if self.active_name.as_deref() == Some(target) {
            return Ok(CpuSwitchMetrics {
                outgoing: Some(target.to_string()),
                target: target.to_string(),
                park_ms: 0.0,
                wake_ms: 0.0,
                total_ms: 0.0,
                active_slabs_after: self.live_slab_count(),
            });
        }
        let t_all = Instant::now();
        let (outgoing, park_ms) = match self.park_active()? {
            Some((n, ms)) => (Some(n), ms),
            None => (None, 0.0),
        };
        let entry = self
            .workspaces
            .get_mut(target)
            .ok_or_else(|| format!("workspace '{target}' missing"))?;
        let t_wake = Instant::now();
        let br = match &entry.slot {
            CpuBranchSlot::Parked(p) => wake_cpu_branch(p, Arc::clone(&self.slabs))?,
            CpuBranchSlot::Active(_) => return Err("invariant error: already active".into()),
        };
        let wake_ms = t_wake.elapsed().as_secs_f64() * 1000.0;
        entry.slot = CpuBranchSlot::Active(br);
        self.active_name = Some(target.to_string());

        Ok(CpuSwitchMetrics {
            outgoing,
            target: target.to_string(),
            park_ms,
            wake_ms,
            total_ms: t_all.elapsed().as_secs_f64() * 1000.0,
            active_slabs_after: self.live_slab_count(),
        })
    }

    pub fn fork_sub_branch(
        &mut self,
        parent_name: &str,
        branch_label: &str,
    ) -> Result<CpuForkMetrics, String> {
        let child_name = format!("{parent_name}@{branch_label}");
        if self.workspaces.contains_key(&child_name) {
            return Err(format!("sub-branch '{child_name}' already exists"));
        }
        if !self.workspaces.contains_key(parent_name) {
            return Err(format!("parent workspace '{parent_name}' not found"));
        }

        let (child_slot, cow_fork_us, parent_park_ms, ckpt) =
            if self.active_name.as_deref() == Some(parent_name) {
                let t_f = Instant::now();
                let child_br = match &mut self.workspaces.get_mut(parent_name).unwrap().slot {
                    CpuBranchSlot::Active(br) => br.fork()?,
                    CpuBranchSlot::Parked(_) => return Err("invariant error".into()),
                };
                let fork_us = t_f.elapsed().as_secs_f64() * 1e6;
                let park_ms = self.park_active()?.map(|(_, ms)| ms).unwrap_or(0.0);
                let ckpt = match &self.workspaces[parent_name].slot {
                    CpuBranchSlot::Parked(p) => Some(p.clone()),
                    CpuBranchSlot::Active(_) => None,
                };
                (CpuBranchSlot::Active(child_br), fork_us, park_ms, ckpt)
            } else {
                let park_ms = self.park_active()?.map(|(_, ms)| ms).unwrap_or(0.0);
                let t_f = Instant::now();
                let p_clone = match &self.workspaces[parent_name].slot {
                    CpuBranchSlot::Parked(p) => p.clone(),
                    CpuBranchSlot::Active(_) => return Err("invariant error".into()),
                };
                let fork_us = t_f.elapsed().as_secs_f64() * 1e6;
                let child_br = wake_cpu_branch(&p_clone, Arc::clone(&self.slabs))?;
                (
                    CpuBranchSlot::Active(child_br),
                    fork_us,
                    park_ms,
                    Some(p_clone),
                )
            };

        let parent = &self.workspaces[parent_name];
        let ws_dir = self.state_dir.join(sanitize_name(&child_name));
        fs::create_dir_all(&ws_dir).map_err(|e| format!("mkdir {}: {e}", ws_dir.display()))?;
        let ledger_path = ws_dir.join("ledger.jsonl");
        let ledger_entries = parent.ledger_entries.clone();
        fs::write(&ledger_path, serialize_ledger_jsonl(&ledger_entries))
            .map_err(|e| format!("write {}: {e}", ledger_path.display()))?;

        let parent_snap = capture_snapshot_or_empty(&parent.workspace_root);
        let t_wt = Instant::now();
        let (child_root, parent_root_opt, git_wt_opt, git_worktree_ms) =
            if parent.workspace_root.exists() {
                let isolated = ws_dir.join("worktree");
                // P0.1: Never invoke host `git worktree` on UntrustedExternal repositories!
                if parent.taint != WorkspaceTaint::UntrustedExternal
                    && is_git_repo(&parent.workspace_root)
                {
                    let branch = format_worktree_branch_name(branch_label);
                    let wt_meta = create_worktree_fork(&parent.workspace_root, &branch, &isolated)?;
                    let wt_ms = t_wt.elapsed().as_secs_f64() * 1000.0;
                    let pr = wt_meta.parent_repo.clone();
                    (wt_meta.worktree_dir.clone(), Some(pr), Some(wt_meta), wt_ms)
                } else {
                    parent_snap.materialize_into(&isolated)?;
                    (isolated, Some(parent.workspace_root.clone()), None, 0.0)
                }
            } else {
                (parent.workspace_root.clone(), None, None, 0.0)
            };
        let git_branch_out = git_wt_opt.as_ref().map(|w| w.branch_name.clone());

        let ckpt_ledger_len = Some(ledger_entries.len());
        let entry = CpuWorkspaceEntry {
            name: child_name.clone(),
            workspace_root: child_root,
            parent_root: parent_root_opt,
            git_worktree: git_wt_opt,
            immutable_rel_paths: parent.immutable_rel_paths.clone(),
            taint: parent.taint,
            ledger_path,
            ledger_entries,
            baseline_snapshot: parent_snap,
            checkpoint_parked: ckpt,
            checkpoint_ledger_len: ckpt_ledger_len,
            slot: child_slot,
            committed_tokens: parent.committed_tokens,
            initial_prefill_ms: 0.0,
            poisoned: false,
        };
        self.workspaces.insert(child_name.clone(), entry);
        self.active_name = Some(child_name.clone());

        Ok(CpuForkMetrics {
            parent: parent_name.to_string(),
            child: child_name,
            cow_fork_us,
            git_worktree_ms,
            parent_park_ms,
            git_branch: git_branch_out,
        })
    }

    pub fn diff_workspace(&self, name_opt: Option<&str>) -> Result<WorkspaceDiff, String> {
        let name = name_opt
            .or(self.active_name.as_deref())
            .ok_or_else(|| "no active workspace".to_string())?;
        let entry = self
            .workspaces
            .get(name)
            .ok_or_else(|| format!("workspace '{name}' not found"))?;
        if entry.poisoned {
            return Err(format!(
                "WorkspacePoisoned: workspace '{name}' is poisoned after a prior rollback or metadata failure"
            ));
        }
        if let Some(ref wt) = entry.git_worktree {
            git_worktree_diff_verified(wt)
        } else if entry.taint != WorkspaceTaint::UntrustedExternal
            && is_git_repo(&entry.workspace_root)
        {
            git_worktree_diff(&entry.workspace_root)
        } else {
            compute_workspace_diff(&entry.baseline_snapshot, &entry.workspace_root)
        }
    }

    pub fn promote_workspace(&mut self, name_opt: Option<&str>) -> Result<PromoteResult, String> {
        self.promote_workspace_with_message(name_opt, None)
    }

    pub fn promote_workspace_with_message(
        &mut self,
        name_opt: Option<&str>,
        commit_msg: Option<&str>,
    ) -> Result<PromoteResult, String> {
        let name = name_opt
            .map(|s| s.to_string())
            .or_else(|| self.active_name.clone())
            .ok_or_else(|| "no active workspace".to_string())?;
        let entry = self
            .workspaces
            .get_mut(&name)
            .ok_or_else(|| format!("workspace '{name}' not found"))?;
        if entry.poisoned {
            return Err(format!(
                "WorkspacePoisoned: refusing to promote poisoned workspace '{}'",
                entry.name
            ));
        }
        let res = if let Some(ref mut wt) = entry.git_worktree {
            let msg = commit_msg.unwrap_or("");
            let gp = match promote_to_git_branch_verified(
                &entry.name,
                entry.taint,
                wt,
                &entry.immutable_rel_paths,
                msg,
            ) {
                Ok(gp) => gp,
                Err(e) => {
                    if e.contains("WorktreeMetadataTampered") {
                        wt.poisoned = true;
                        entry.poisoned = true;
                    }
                    return Err(e);
                }
            };
            wt.promoted_commit_sha = Some(gp.commit_sha.clone());
            PromoteResult {
                workspace: entry.name.clone(),
                target_root: wt.parent_repo.clone(),
                files_promoted: gp.files_promoted,
                diff_sha256: gp.diff_sha256,
                git_branch: Some(gp.branch_name),
                commit_sha: Some(gp.commit_sha),
            }
        } else {
            let dst_root = entry
                .parent_root
                .clone()
                .unwrap_or_else(|| entry.workspace_root.clone());
            apply_promoted_changes(
                &entry.name,
                entry.taint,
                &entry.baseline_snapshot,
                &entry.workspace_root,
                &dst_root,
                &entry.immutable_rel_paths,
            )?
        };
        entry.baseline_snapshot = capture_snapshot_or_empty(&entry.workspace_root);
        let seq = entry.ledger_entries.len();
        entry.ledger_entries.push(LedgerEntry {
            seq,
            role: "system".into(),
            content: format!(
                "PROMOTED workspace={} target={} branch={:?} commit={:?} files={:?} diff_sha256={}",
                entry.name,
                res.target_root.display(),
                res.git_branch,
                res.commit_sha,
                res.files_promoted,
                res.diff_sha256
            ),
            token_count: 0,
        });
        fs::write(&entry.ledger_path, serialize_ledger_jsonl(&entry.ledger_entries))
            .map_err(|e| format!("write {}: {e}", entry.ledger_path.display()))?;
        Ok(res)
    }

    pub fn rollback_workspace(&mut self, name_opt: Option<&str>) -> Result<String, String> {
        let name = name_opt
            .map(|s| s.to_string())
            .or_else(|| self.active_name.clone())
            .ok_or_else(|| "no active workspace".to_string())?;
        let entry = self
            .workspaces
            .get_mut(&name)
            .ok_or_else(|| format!("workspace '{name}' not found"))?;
        if entry.workspace_root.exists() {
            let rb_res = if let Some(ref mut wt) = entry.git_worktree {
                let r = git_worktree_rollback_verified(wt);
                if r.is_err() {
                    wt.poisoned = true;
                }
                r
            } else if entry.taint != WorkspaceTaint::UntrustedExternal
                && is_git_repo(&entry.workspace_root)
            {
                git_worktree_rollback(&entry.workspace_root)
            } else {
                entry.baseline_snapshot.restore_to(&entry.workspace_root)
            };
            if let Err(e) = rb_res {
                entry.poisoned = true;
                return Err(format!(
                    "RollbackFailed (workspace '{name}' marked poisoned): {e}"
                ));
            }
        }
        let mut kv_reverted = false;
        if let Some(ref ckpt) = entry.checkpoint_parked {
            match &mut entry.slot {
                CpuBranchSlot::Active(br) => {
                    let _ = br.release_all()?;
                    let restored = wake_cpu_branch(ckpt, Arc::clone(&self.slabs))?;
                    entry.committed_tokens = ckpt.tokens_committed;
                    entry.slot = CpuBranchSlot::Active(restored);
                    kv_reverted = true;
                }
                CpuBranchSlot::Parked(_) => {
                    entry.committed_tokens = ckpt.tokens_committed;
                    entry.slot = CpuBranchSlot::Parked(ckpt.clone());
                    kv_reverted = true;
                }
            }
        }
        if let Some(n_len) = entry.checkpoint_ledger_len {
            if entry.ledger_entries.len() > n_len {
                entry.ledger_entries.truncate(n_len);
                let _ = fs::write(&entry.ledger_path, serialize_ledger_jsonl(&entry.ledger_entries));
            }
        }
        Ok(format!(
            "ROLLBACK {name}: files restored to baseline, kv_state_reverted={kv_reverted}, live_slabs={}",
            self.live_slab_count()
        ))
    }

    pub fn drop_workspace(&mut self, name: &str) -> Result<(), String> {
        let mut entry = self
            .workspaces
            .remove(name)
            .ok_or_else(|| format!("workspace '{name}' not found"))?;
        if let CpuBranchSlot::Active(ref mut br) = entry.slot {
            let _ = br.release_all()?;
        }
        if let Some(ref wt) = entry.git_worktree {
            let delete_unpromoted_branch = wt.promoted_commit_sha.is_none();
            let _ = remove_worktree(
                &wt.parent_repo,
                &wt.worktree_dir,
                Some(&wt.branch_name),
                delete_unpromoted_branch,
            );
        } else if entry.parent_root.is_some() && entry.workspace_root.starts_with(&self.state_dir) {
            let _ = fs::remove_dir_all(&entry.workspace_root);
        }
        if self.active_name.as_deref() == Some(name) {
            self.active_name = None;
        }
        Ok(())
    }

    pub fn close_all(&mut self) {
        let names: Vec<String> = self.workspaces.keys().cloned().collect();
        for n in names {
            let _ = self.drop_workspace(&n);
        }
    }

    /// Release all in-memory CPU KV slabs on auto-save shutdown WITHOUT deleting
    /// persisted `/fork` git worktrees or unpromoted branches on disk.
    pub fn close_all_preserving_worktrees(&mut self) {
        self.workspaces.clear();
        self.active_name = None;
    }

    pub fn probe_logits(&mut self, model: &QwenModel, probe_tok: u32) -> Result<Vec<f32>, String> {
        let active = self
            .active_name
            .clone()
            .ok_or_else(|| "no active CPU workspace".to_string())?;
        let entry = self
            .workspaces
            .get_mut(&active)
            .ok_or_else(|| format!("active workspace '{active}' missing"))?;
        let br = match &mut entry.slot {
            CpuBranchSlot::Active(b) => b,
            CpuBranchSlot::Parked(_) => return Err("active workspace not live".into()),
        };
        let mut probe_br = br.fork()?;
        let logits = model.forward_token(probe_tok, &mut probe_br)?;
        let _ = probe_br.release_all()?;
        Ok(logits)
    }

    pub fn ask_streaming<F: FnMut(&str)>(
        &mut self,
        prompt: &str,
        model: &QwenModel,
        tok: &QwenBpeTokenizer,
        max_tokens: usize,
        mut on_piece: F,
    ) -> Result<AskMetrics, String> {
        let active = self
            .active_name
            .clone()
            .ok_or_else(|| "no active CPU workspace; run `open` first".to_string())?;
        let chunk = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
        let ids = tok.encode(&chunk, true);
        let entry = self
            .workspaces
            .get_mut(&active)
            .ok_or_else(|| format!("active workspace '{active}' missing"))?;
        let pre_ledger_len = entry.ledger_entries.len();
        let br = match &mut entry.slot {
            CpuBranchSlot::Active(b) => b,
            CpuBranchSlot::Parked(_) => return Err("active workspace not live".into()),
        };

        // Snapshot pre-ask CoW branch so `rollback` restores exact 0.000e0 pre-turn KV state
        let pre_fork = br.fork()?;
        let pre_parked = park_cpu_branch(pre_fork)?;

        let t_pf = Instant::now();
        let mut logits = model.prefill(&ids, br)?;
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        let im_end_id = tok.encode("<|im_end|>", true).first().copied();
        let eot_id = tok.encode("<|endoftext|>", true).first().copied();
        let t_dec = Instant::now();
        let mut out = Vec::with_capacity(max_tokens);
        let mut emitted_bytes = 0usize;
        for step in 0..max_tokens {
            let next = argmax_f32(&logits);
            if next == tok.eos_token_id || im_end_id == Some(next) || eot_id == Some(next) {
                break;
            }
            out.push(next);
            let decoded = tok.decode(&out);
            if decoded.len() > emitted_bytes && !decoded[emitted_bytes..].contains('\u{FFFD}') {
                on_piece(&decoded[emitted_bytes..]);
                emitted_bytes = decoded.len();
            }
            if step + 1 == max_tokens {
                break;
            }
            logits = model.forward_token(next, br)?;
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let ans = tok.decode(&out);
        if ans.len() > emitted_bytes {
            on_piece(&ans[emitted_bytes..]);
        }

        let _ = model.forward_tokens_batched(&tok.encode("<|im_end|>\n", true), br, false)?;
        br.commit_all_tails()?;
        entry.checkpoint_parked = Some(pre_parked);
        entry.checkpoint_ledger_len = Some(pre_ledger_len);
        entry.committed_tokens = br.tokens_committed;
        let seq = entry.ledger_entries.len();
        entry.ledger_entries.push(LedgerEntry {
            seq,
            role: "user".into(),
            content: prompt.to_string(),
            token_count: ids.len(),
        });
        entry.ledger_entries.push(LedgerEntry {
            seq: seq + 1,
            role: "assistant".into(),
            content: ans.clone(),
            token_count: out.len(),
        });
        fs::write(&entry.ledger_path, serialize_ledger_jsonl(&entry.ledger_entries))
            .map_err(|e| format!("write {}: {e}", entry.ledger_path.display()))?;

        let decode_tok_s = if out.is_empty() {
            0.0
        } else {
            (out.len() as f64) / (decode_ms / 1000.0).max(1e-9)
        };
        Ok(AskMetrics {
            workspace: active,
            answer: ans,
            out_tokens: out.len(),
            prefill_ms,
            decode_ms,
            decode_tok_s,
        })
    }

    /// Resident multi-step `WASIp2`-gated interactive tool loop directly on the live CPU CoW
    /// `NeuralKvBranch` (`0 MiB` VRAM, `V37`).
    #[allow(clippy::too_many_arguments)]
    pub fn ask_streaming_with_tools<FP, FT>(
        &mut self,
        prompt: &str,
        model: &QwenModel,
        tok: &QwenBpeTokenizer,
        orchestrator: &WasmTurnOrchestrator,
        tool_store: Option<&WasmToolStore>,
        max_tokens_per_step: usize,
        max_tool_steps: usize,
        on_piece: FP,
        on_tool_event: FT,
    ) -> Result<ToolAskMetrics, String>
    where
        FP: FnMut(&str),
        FT: FnMut(&str),
    {
        self.ask_streaming_with_tools_cancellable(
            prompt,
            model,
            tok,
            orchestrator,
            tool_store,
            max_tokens_per_step,
            max_tool_steps,
            None,
            on_piece,
            on_tool_event,
        )
    }

    /// Resident multi-step `WASIp2`-gated CPU tool loop with cooperative `cancel_flag` (`SIGINT`).
    /// On cancellation, restores pre-turn CoW KV state and any workspace files edited during this
    /// turn so zero partial edits or half-turns pollute `ledger.jsonl`.
    #[allow(clippy::too_many_arguments)]
    pub fn ask_streaming_with_tools_cancellable<FP, FT>(
        &mut self,
        prompt: &str,
        model: &QwenModel,
        tok: &QwenBpeTokenizer,
        orchestrator: &WasmTurnOrchestrator,
        tool_store: Option<&WasmToolStore>,
        max_tokens_per_step: usize,
        max_tool_steps: usize,
        cancel_flag: Option<&AtomicBool>,
        mut on_piece: FP,
        mut on_tool_event: FT,
    ) -> Result<ToolAskMetrics, String>
    where
        FP: FnMut(&str),
        FT: FnMut(&str),
    {
        let is_cancelled = || cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed));
        let active = self
            .active_name
            .clone()
            .ok_or_else(|| "no active CPU workspace; run `open` first".to_string())?;

        let (ws_root, imm_paths, taint, pre_ledger_len, pre_parked) = {
            let entry = self
                .workspaces
                .get_mut(&active)
                .ok_or_else(|| format!("active workspace '{active}' missing"))?;
            let br = match &mut entry.slot {
                CpuBranchSlot::Active(b) => b,
                CpuBranchSlot::Parked(_) => return Err("active workspace not live".into()),
            };
            let pre_fork = br.fork()?;
            let pre_parked = park_cpu_branch(pre_fork)?;
            (
                entry.workspace_root.clone(),
                entry.immutable_rel_paths.clone(),
                entry.taint,
                entry.ledger_entries.len(),
                pre_parked,
            )
        };

        let im_end_id = tok.encode("<|im_end|>", true).first().copied();
        let eot_id = tok.encode("<|endoftext|>", true).first().copied();

        let first_chunk = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
        let mut next_prefill_ids = tok.encode(&first_chunk, true);
        let mut new_ledger: Vec<LedgerEntry> = Vec::new();
        let mut next_seq = pre_ledger_len;
        new_ledger.push(LedgerEntry {
            seq: next_seq,
            role: "user".into(),
            content: prompt.to_string(),
            token_count: next_prefill_ids.len(),
        });
        next_seq += 1;

        let mut total_prefill_ms = 0.0f64;
        let mut total_decode_ms = 0.0f64;
        let mut total_out_tokens = 0usize;
        let mut visible_answer = String::new();
        let mut tool_steps = 0usize;
        let mut tool_calls_executed = Vec::new();
        let mut edited_files = Vec::new();
        let mut pre_turn_file_backups: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let pre_turn_tool_pins = tool_store.and_then(|s| s.snapshot_tool_pins().ok());
        let mut wasm_tool_exec_us = Vec::new();
        let mut orchestrator_latencies_us = Vec::new();
        let mut forged_tools: Vec<String> = Vec::new();
        let mut folded_forge_episodes = 0usize;
        let mut evicted_forge_tokens = 0usize;
        let mut forge_episode: Option<ForgeEpisode<NeuralKvBranch>> = None;
        let mut cow_session: CowBranchSession<ParkedCpuState> = CowBranchSession::default();
        let mut policy_denied = None;
        let mut turn_cancelled = false;
        let mut any_tool_forged = false;

        let loop_res: Result<(), String> = (|| {
            for step_idx in 1..=(max_tool_steps + 1) {
                if is_cancelled() {
                    turn_cancelled = true;
                    break;
                }
                let prefill_step_len = next_prefill_ids.len();
                let t_pf = Instant::now();
                let (mut logits, mut step_pre_decode) = {
                    let entry = self
                        .workspaces
                        .get_mut(&active)
                        .ok_or_else(|| format!("active workspace '{active}' missing"))?;
                    let br = match &mut entry.slot {
                        CpuBranchSlot::Active(b) => b,
                        CpuBranchSlot::Parked(_) => return Err("active workspace not live".into()),
                    };
                    let lg = model.prefill(&next_prefill_ids, br)?;
                    let fork_pre = br.fork()?;
                    (lg, Some(fork_pre))
                };
                total_prefill_ms += t_pf.elapsed().as_secs_f64() * 1000.0;
                let step_pre_ledger_len = new_ledger.len();
                let step_pre_seq = next_seq;

                if is_cancelled() {
                    if let Some(mut b) = step_pre_decode.take() {
                        let _ = b.release_all();
                    }
                    turn_cancelled = true;
                    break;
                }

                let mut filter = ToolCallStreamFilter::new();
                let mut emit_visible = |piece: &str| {
                    visible_answer.push_str(piece);
                    on_piece(piece);
                };

                let t_dec = Instant::now();
                let mut step_out = Vec::with_capacity(max_tokens_per_step);
                let mut emitted_bytes = 0usize;
                let dec_res: Result<(), String> = (|| {
                    let entry = self
                        .workspaces
                        .get_mut(&active)
                        .ok_or_else(|| format!("active workspace '{active}' missing"))?;
                    let br = match &mut entry.slot {
                        CpuBranchSlot::Active(b) => b,
                        CpuBranchSlot::Parked(_) => return Err("active workspace not live".into()),
                    };
                    for step in 0..max_tokens_per_step {
                        if is_cancelled() {
                            turn_cancelled = true;
                            break;
                        }
                        let next = argmax_f32(&logits);
                        if next == tok.eos_token_id
                            || im_end_id == Some(next)
                            || eot_id == Some(next)
                        {
                            break;
                        }
                        step_out.push(next);
                        let decoded = tok.decode(&step_out);
                        if decoded.len() > emitted_bytes
                            && !decoded[emitted_bytes..].contains('\u{FFFD}')
                        {
                            filter.push(&decoded[emitted_bytes..], &mut emit_visible);
                            emitted_bytes = decoded.len();
                        }
                        if step + 1 == max_tokens_per_step || is_cancelled() {
                            if is_cancelled() {
                                turn_cancelled = true;
                            }
                            break;
                        }
                        logits = model.forward_token(next, br)?;
                    }
                    Ok(())
                })();
                if let Err(e) = dec_res {
                    if let Some(mut b) = step_pre_decode.take() {
                        let _ = b.release_all();
                    }
                    return Err(e);
                }
                total_decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
                if turn_cancelled {
                    if let Some(mut b) = step_pre_decode.take() {
                        let _ = b.release_all();
                    }
                    break;
                }

                let step_raw = tok.decode(&step_out);
                if step_raw.len() > emitted_bytes {
                    filter.push(&step_raw[emitted_bytes..], &mut emit_visible);
                }
                filter.finish(&mut emit_visible);
                drop(emit_visible);

                total_out_tokens += step_out.len();
                new_ledger.push(LedgerEntry {
                    seq: next_seq,
                    role: "assistant".into(),
                    content: step_raw.clone(),
                    token_count: step_out.len(),
                });
                next_seq += 1;

                let shared_names = tool_store
                    .map(WasmToolStore::list_tool_names)
                    .unwrap_or_default();
                let (decision, orch_us) = match orchestrator.decide_interactive_with_tools(
                    &step_raw,
                    taint.as_str(),
                    &imm_paths,
                    step_idx,
                    max_tool_steps,
                    false,
                    &shared_names,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        if let Some(mut b) = step_pre_decode.take() {
                            let _ = b.release_all();
                        }
                        return Err(e);
                    }
                };
                orchestrator_latencies_us.push(orch_us);

                match decision {
                    OrchestratorDecision::FinishSummary { .. }
                    | OrchestratorDecision::RequestRollbackAndRetry { .. } => {
                        if let Some(mut b) = step_pre_decode.take() {
                            let _ = b.release_all();
                        }
                        break;
                    }
                    OrchestratorDecision::ContinueWithFeedback { feedback_prompt, .. } => {
                        if let Some(mut b) = step_pre_decode.take() {
                            let _ = b.release_all();
                        }
                        if feedback_prompt.trim().is_empty() || step_idx >= max_tool_steps {
                            break;
                        }
                        let fb_clean = feedback_prompt
                            .strip_suffix("<think>\n\n</think>\n\n")
                            .unwrap_or(&feedback_prompt);
                        let delta_chunk = format!("<|im_end|>\n{fb_clean}");
                        next_prefill_ids = tok.encode(&delta_chunk, true);
                        let norm_resp = normalize_tool_response_chatml(fb_clean);
                        let norm_toks = tok.encode(&norm_resp, true).len();
                        new_ledger.push(LedgerEntry {
                            seq: next_seq,
                            role: "raw".into(),
                            content: norm_resp,
                            token_count: norm_toks,
                        });
                        next_seq += 1;
                    }
                    OrchestratorDecision::AbortBudget { .. } => {
                        if let Some(mut b) = step_pre_decode.take() {
                            let _ = b.release_all();
                        }
                        if let Some(mut ep) = forge_episode.take() {
                            let _ = ep.base_branch.release_all();
                        }
                        if is_cancelled() {
                            turn_cancelled = true;
                            break;
                        }
                        let synth_prefix = "Based on the workspace files, ";
                        let synth_user = "<tool_response>\n[tool limit reached; answer in plain text now]\n</tool_response>";
                        let synth_chunk = format!(
                            "<|im_end|>\n<|im_start|>user\n{synth_user}\n<|im_end|>\n<|im_start|>assistant\n{synth_prefix}"
                        );
                        let synth_ids = tok.encode(&synth_chunk, true);
                        new_ledger.push(LedgerEntry {
                            seq: next_seq,
                            role: "user".into(),
                            content: synth_user.to_string(),
                            token_count: synth_ids.len(),
                        });
                        next_seq += 1;

                        let t_spf = Instant::now();
                        let mut synth_logits = {
                            let entry = self
                                .workspaces
                                .get_mut(&active)
                                .ok_or_else(|| format!("active workspace '{active}' missing"))?;
                            let br = match &mut entry.slot {
                                CpuBranchSlot::Active(b) => b,
                                CpuBranchSlot::Parked(_) => {
                                    return Err("active workspace not live".into());
                                }
                            };
                            model.prefill(&synth_ids, br)?
                        };
                        total_prefill_ms += t_spf.elapsed().as_secs_f64() * 1000.0;

                        let need_prefix = visible_answer.trim().is_empty();
                        let mut emit_synth = |piece: &str| {
                            visible_answer.push_str(piece);
                            on_piece(piece);
                        };
                        if need_prefix {
                            emit_synth(synth_prefix);
                        }
                        let mut sfilter = ToolCallStreamFilter::new();
                        let t_sdec = Instant::now();
                        let mut synth_out = Vec::with_capacity(max_tokens_per_step);
                        let mut s_emitted = 0usize;
                        {
                            let entry = self
                                .workspaces
                                .get_mut(&active)
                                .ok_or_else(|| format!("active workspace '{active}' missing"))?;
                            let br = match &mut entry.slot {
                                CpuBranchSlot::Active(b) => b,
                                CpuBranchSlot::Parked(_) => {
                                    return Err("active workspace not live".into());
                                }
                            };
                            for sstep in 0..max_tokens_per_step {
                                if is_cancelled() {
                                    turn_cancelled = true;
                                    break;
                                }
                                let next = argmax_f32(&synth_logits);
                                if next == tok.eos_token_id
                                    || im_end_id == Some(next)
                                    || eot_id == Some(next)
                                {
                                    break;
                                }
                                synth_out.push(next);
                                let decoded = tok.decode(&synth_out);
                                if decoded.contains("<tool_call>") {
                                    break;
                                }
                                if decoded.len() > s_emitted
                                    && !decoded[s_emitted..].contains('\u{FFFD}')
                                {
                                    sfilter.push(&decoded[s_emitted..], &mut emit_synth);
                                    s_emitted = decoded.len();
                                }
                                if sstep + 1 == max_tokens_per_step {
                                    break;
                                }
                                synth_logits = model.forward_token(next, br)?;
                            }
                        }
                        total_decode_ms += t_sdec.elapsed().as_secs_f64() * 1000.0;
                        if turn_cancelled {
                            break;
                        }
                        let s_raw = tok.decode(&synth_out);
                        if s_raw.len() > s_emitted {
                            sfilter.push(&s_raw[s_emitted..], &mut emit_synth);
                        }
                        sfilter.finish(&mut emit_synth);
                        total_out_tokens += synth_out.len();
                        new_ledger.push(LedgerEntry {
                            seq: next_seq,
                            role: "assistant".into(),
                            content: format!(
                                "{synth_prefix}{}",
                                s_raw.split("<tool_call>").next().unwrap_or("")
                            ),
                            token_count: synth_out.len(),
                        });
                        break;
                    }
                    OrchestratorDecision::DenyPolicy { reason, detail } => {
                        if let Some(mut b) = step_pre_decode.take() {
                            let _ = b.release_all();
                        }
                        let msg = format!("{reason}: {detail}");
                        on_tool_event(&format!("denied: {msg}"));
                        policy_denied = Some(msg);
                        break;
                    }
                    OrchestratorDecision::ExecuteToolCalls { tool_calls, text, .. } => {
                        tool_steps += 1;
                        let trace = format_tool_trace(&tool_calls);
                        on_tool_event(&trace);

                        // Standalone model-driven `cow_branch(...)` execution:
                        if tool_calls.len() == 1 && tool_calls[0].name == "cow_branch" {
                            if let Some(mut ep) = forge_episode.take() {
                                let _ = ep.base_branch.release_all();
                            }
                            tool_calls_executed.push("cow_branch".to_string());
                            let pre_br = step_pre_decode.take().unwrap();
                            let pre_ledger_slice = new_ledger[..step_pre_ledger_len].to_vec();
                            let slabs_ref = Arc::clone(&self.slabs);
                            let mut woke_branch: Option<NeuralKvBranch> = None;
                            let mut unit_ctx = ();
                            let (out_msg, stub_opt) = cow_session.execute_call(
                                &mut unit_ctx,
                                &tool_calls[0],
                                taint,
                                pre_br,
                                pre_ledger_slice,
                                pre_ledger_len,
                                &ws_root,
                                tool_store,
                                &mut new_ledger,
                                &mut next_seq,
                                |_, b| park_cpu_branch(b),
                                |_, p| wake_cpu_branch(p, Arc::clone(&slabs_ref)),
                                |_, mut b| {
                                    let _ = b.release_all();
                                },
                                &mut woke_branch,
                            )?;
                            if let Some(woke) = woke_branch {
                                let entry = self.workspaces.get_mut(&active).unwrap();
                                if let CpuBranchSlot::Active(ref mut cur_br) = entry.slot {
                                    let _ = cur_br.release_all();
                                }
                                entry.slot = CpuBranchSlot::Active(woke);
                            }

                            let (fmt, fmt_us) =
                                orchestrator.format_tool_response(&[("cow_branch", &out_msg)], 8192)?;
                            orchestrator_latencies_us.push(fmt_us);
                            let formatted_turn = if step_idx == max_tool_steps {
                                inject_step_limit_note(&fmt.chatml_turn)
                            } else {
                                fmt.chatml_turn
                            };
                            let turn_clean = formatted_turn
                                .strip_suffix("<think>\n\n</think>\n\n")
                                .unwrap_or(&formatted_turn);
                            if let Some(stub_asst) = stub_opt {
                                let stub_toks = tok.encode(&stub_asst, true).len();
                                new_ledger.push(LedgerEntry {
                                    seq: next_seq,
                                    role: "assistant".into(),
                                    content: stub_asst.clone(),
                                    token_count: stub_toks,
                                });
                                next_seq += 1;
                                let chunk = format!("{stub_asst}<|im_end|>\n{turn_clean}");
                                next_prefill_ids = tok.encode(&chunk, true);
                            } else {
                                let delta_chunk = format!("<|im_end|>\n{turn_clean}");
                                next_prefill_ids = tok.encode(&delta_chunk, true);
                            }
                            let norm_resp = normalize_tool_response_chatml(turn_clean);
                            let norm_toks = tok.encode(&norm_resp, true).len();
                            new_ledger.push(LedgerEntry {
                                seq: next_seq,
                                role: "raw".into(),
                                content: norm_resp,
                                token_count: norm_toks,
                            });
                            next_seq += 1;
                            continue;
                        }

                        // Check if this step is a pure `forge_wasm_tool` episode candidate:
                        let is_pure_forge = !tool_calls.is_empty()
                            && tool_calls.iter().all(|tc| tc.name == "forge_wasm_tool");
                        if is_pure_forge {
                            if let Some(ref mut ep) = forge_episode {
                                if let Some(mut b) = step_pre_decode.take() {
                                    let _ = b.release_all();
                                }
                                ep.raw_tokens += prefill_step_len + step_out.len();
                                ep.attempts += 1;
                            } else if let Some(base_br) = step_pre_decode.take() {
                                forge_episode = Some(ForgeEpisode {
                                    base_branch: base_br,
                                    base_ledger_len: step_pre_ledger_len,
                                    base_seq: step_pre_seq,
                                    raw_tokens: step_out.len(),
                                    visible_prose: String::new(),
                                    attempts: 1,
                                });
                            }
                            if let Some(ref mut ep) = forge_episode {
                                let t_trim = text.trim();
                                if !t_trim.is_empty() {
                                    if !ep.visible_prose.is_empty() {
                                        ep.visible_prose.push('\n');
                                    }
                                    ep.visible_prose.push_str(t_trim);
                                }
                            }
                        } else {
                            if let Some(mut b) = step_pre_decode.take() {
                                let _ = b.release_all();
                            }
                            if let Some(mut ep) = forge_episode.take() {
                                let _ = ep.base_branch.release_all();
                            }
                        }

                        let mut raw_outputs: Vec<(String, String)> =
                            Vec::with_capacity(tool_calls.len());
                        let mut step_forges_ok = is_pure_forge;
                        for tc in &tool_calls {
                            if is_cancelled() {
                                turn_cancelled = true;
                                break;
                            }
                            if tc.name == "cow_branch" {
                                tool_calls_executed.push("cow_branch".to_string());
                                raw_outputs.push((
                                    "cow_branch".to_string(),
                                    "ERROR: emit cow_branch as a standalone single <tool_call> step so prior calls commit cleanly before branching".to_string(),
                                ));
                                continue;
                            }
                            tool_calls_executed.push(tc.name.clone());
                            let res = execute_resident_tool_call_cancellable(
                                tc,
                                &ws_root,
                                &imm_paths,
                                taint,
                                tool_store,
                                cancel_flag,
                            );
                            if let Some((rel, orig_bytes)) = res.pre_edit_bytes {
                                pre_turn_file_backups.entry(rel).or_insert(orig_bytes);
                            }
                            if res.cancelled || is_cancelled() {
                                turn_cancelled = true;
                                break;
                            }
                            if let Some(ef) = res.edited_file {
                                if !edited_files.contains(&ef) {
                                    edited_files.push(ef);
                                }
                            }
                            if let Some(we) = res.wasm_exec_us {
                                wasm_tool_exec_us.push(we);
                            }
                            if let Some(ref ft) = res.forged_tool {
                                any_tool_forged = true;
                                if !forged_tools.contains(ft) {
                                    forged_tools.push(ft.clone());
                                }
                            } else if tc.name == "forge_wasm_tool" {
                                step_forges_ok = false;
                            }
                            raw_outputs.push((res.tool_name, res.output));
                        }
                        if turn_cancelled {
                            break;
                        }

                        // Ephemeral CoW Forge Folding on CPU:
                        if step_forges_ok && forge_episode.is_some() {
                            let prose_ref = forge_episode
                                .as_ref()
                                .map(|e| e.visible_prose.as_str())
                                .unwrap_or("");
                            let (folded_asst, folded_outs, forged_names) =
                                build_folded_forge_exchange(prose_ref, &tool_calls, tool_store);
                            let f_refs: Vec<(&str, &str)> = folded_outs
                                .iter()
                                .map(|(n, o)| (n.as_str(), o.as_str()))
                                .collect();
                            let (f_fmt, f_us) = orchestrator.format_tool_response(&f_refs, 8192)?;
                            orchestrator_latencies_us.push(f_us);
                            let f_formatted = if step_idx == max_tool_steps {
                                inject_step_limit_note(&f_fmt.chatml_turn)
                            } else {
                                f_fmt.chatml_turn
                            };
                            let f_turn_clean = f_formatted
                                .strip_suffix("<think>\n\n</think>\n\n")
                                .unwrap_or(&f_formatted);

                            let normal_refs: Vec<(&str, &str)> = raw_outputs
                                .iter()
                                .map(|(n, o)| (n.as_str(), o.as_str()))
                                .collect();
                            let (n_fmt, _) =
                                orchestrator.format_tool_response(&normal_refs, 24_576)?;
                            let n_clean = n_fmt
                                .chatml_turn
                                .strip_suffix("<think>\n\n</think>\n\n")
                                .unwrap_or(&n_fmt.chatml_turn);
                            let raw_total = forge_episode.as_ref().unwrap().raw_tokens
                                + tok.encode(&format!("<|im_end|>\n{n_clean}"), true).len();
                            let folded_chunk = format!("{folded_asst}<|im_end|>\n{f_turn_clean}");
                            let folded_ids = tok.encode(&folded_chunk, true);

                            if raw_total > folded_ids.len() {
                                let ep = forge_episode.take().unwrap();
                                {
                                    let entry = self.workspaces.get_mut(&active).unwrap();
                                    if let CpuBranchSlot::Active(ref mut cur_br) = entry.slot {
                                        let _ = cur_br.release_all();
                                    }
                                    entry.slot = CpuBranchSlot::Active(ep.base_branch);
                                }
                                new_ledger.truncate(ep.base_ledger_len);
                                next_seq = ep.base_seq;
                                let f_asst_toks = tok.encode(&folded_asst, true).len();
                                new_ledger.push(LedgerEntry {
                                    seq: next_seq,
                                    role: "assistant".into(),
                                    content: folded_asst,
                                    token_count: f_asst_toks,
                                });
                                next_seq += 1;
                                let norm_resp = normalize_tool_response_chatml(f_turn_clean);
                                let norm_toks = tok.encode(&norm_resp, true).len();
                                new_ledger.push(LedgerEntry {
                                    seq: next_seq,
                                    role: "raw".into(),
                                    content: norm_resp,
                                    token_count: norm_toks,
                                });
                                next_seq += 1;
                                let saved_toks = raw_total - folded_ids.len();
                                folded_forge_episodes += 1;
                                evicted_forge_tokens += saved_toks;
                                on_tool_event(&format!(
                                    "cow_fold: {} (attempts={}, -{} tokens evicted)",
                                    forged_names.join(","),
                                    ep.attempts,
                                    saved_toks
                                ));
                                next_prefill_ids = folded_ids;
                                continue;
                            } else if let Some(mut ep) = forge_episode.take() {
                                let _ = ep.base_branch.release_all();
                            }
                        } else if step_idx == max_tool_steps {
                            if let Some(mut ep) = forge_episode.take() {
                                let _ = ep.base_branch.release_all();
                            }
                        }

                        let refs: Vec<(&str, &str)> = raw_outputs
                            .iter()
                            .map(|(n, o)| (n.as_str(), o.as_str()))
                            .collect();
                        let (fmt, fmt_us) = orchestrator.format_tool_response(&refs, 24_576)?;
                        orchestrator_latencies_us.push(fmt_us);

                        let formatted_turn = if step_idx == max_tool_steps {
                            inject_step_limit_note(&fmt.chatml_turn)
                        } else {
                            fmt.chatml_turn
                        };
                        let turn_clean = formatted_turn
                            .strip_suffix("<think>\n\n</think>\n\n")
                            .unwrap_or(&formatted_turn);
                        let delta_chunk = format!("<|im_end|>\n{turn_clean}");
                        next_prefill_ids = tok.encode(&delta_chunk, true);
                        let norm_resp = normalize_tool_response_chatml(turn_clean);
                        let norm_toks = tok.encode(&norm_resp, true).len();
                        new_ledger.push(LedgerEntry {
                            seq: next_seq,
                            role: "raw".into(),
                            content: norm_resp,
                            token_count: norm_toks,
                        });
                        next_seq += 1;
                    }
                }
            }
            Ok(())
        })();

        if let Some(mut ep) = forge_episode.take() {
            let _ = ep.base_branch.release_all();
        }
        let cow_branch_ops = std::mem::take(&mut cow_session.ops);
        cow_session.clear();
        loop_res?;

        if turn_cancelled {
            for (rel, orig_bytes) in &pre_turn_file_backups {
                let _ = write_workspace_file_nofollow(&ws_root, rel, orig_bytes, &imm_paths);
            }
            if let (Some(store), Some(pins)) = (tool_store, pre_turn_tool_pins.as_ref()) {
                let _ = store.restore_tool_pins(pins);
            }
            let restored = wake_cpu_branch(&pre_parked, Arc::clone(&self.slabs))?;
            if let Some(entry) = self.workspaces.get_mut(&active) {
                entry.committed_tokens = restored.tokens_committed;
                let old_slot = std::mem::replace(&mut entry.slot, CpuBranchSlot::Active(restored));
                if let CpuBranchSlot::Active(mut dirty_br) = old_slot {
                    let _ = dirty_br.release_all();
                }
            }
            let decode_tok_s = if total_out_tokens == 0 {
                0.0
            } else {
                (total_out_tokens as f64) / (total_decode_ms / 1000.0).max(1e-9)
            };
            return Ok(ToolAskMetrics {
                workspace: active,
                answer: visible_answer,
                out_tokens: total_out_tokens,
                prefill_ms: total_prefill_ms,
                decode_ms: total_decode_ms,
                decode_tok_s,
                tool_steps,
                tool_calls_executed,
                edited_files: Vec::new(),
                wasm_tool_exec_us,
                orchestrator_latencies_us,
                visual_frames_fed: 0,
                visual_tokens_fed: 0,
                forged_tools,
                folded_forge_episodes,
                evicted_forge_tokens,
                cow_branch_ops,
                policy_denied,
                cancelled: true,
            });
        }

        let end_ids = tok.encode("<|im_end|>\n", true);
        {
            let entry = self
                .workspaces
                .get_mut(&active)
                .ok_or_else(|| format!("active workspace '{active}' missing"))?;
            let br = match &mut entry.slot {
                CpuBranchSlot::Active(b) => b,
                CpuBranchSlot::Parked(_) => return Err("active workspace not live".into()),
            };
            let _ = model.forward_tokens_batched(&end_ids, br, false)?;
            br.commit_all_tails()?;
            entry.checkpoint_parked = Some(pre_parked);
            entry.checkpoint_ledger_len = Some(pre_ledger_len);
            entry.committed_tokens = br.tokens_committed;
            entry.ledger_entries.extend(new_ledger);
            if any_tool_forged {
                let refreshed_sys = build_interactive_system_prompt(Some(orchestrator), tool_store);
                if let Some(first) = entry.ledger_entries.first_mut() {
                    if first.role == "raw" {
                        first.token_count = tok.encode(&refreshed_sys, true).len();
                        first.content = refreshed_sys;
                    }
                }
            }
            fs::write(&entry.ledger_path, serialize_ledger_jsonl(&entry.ledger_entries))
                .map_err(|e| format!("write {}: {e}", entry.ledger_path.display()))?;
        }

        let decode_tok_s = if total_out_tokens == 0 {
            0.0
        } else {
            (total_out_tokens as f64) / (total_decode_ms / 1000.0).max(1e-9)
        };
        Ok(ToolAskMetrics {
            workspace: active,
            answer: visible_answer,
            out_tokens: total_out_tokens,
            prefill_ms: total_prefill_ms,
            decode_ms: total_decode_ms,
            decode_tok_s,
            tool_steps,
            tool_calls_executed,
            edited_files,
            wasm_tool_exec_us,
            orchestrator_latencies_us,
            visual_frames_fed: 0,
            visual_tokens_fed: 0,
            forged_tools,
            folded_forge_episodes,
            evicted_forge_tokens,
            cow_branch_ops,
            policy_denied,
            cancelled: false,
        })
    }

    /// Update `seq=0` (`role: "raw"`) in the active workspace's persisted `ledger.jsonl` after an
    /// out-of-turn tool store change such as `/tools rollback <name>`.
    pub fn refresh_active_system_prompt(&mut self, refreshed_sys: &str, tok: &QwenBpeTokenizer) {
        let Some(active) = self.active_name.clone() else {
            return;
        };
        if let Some(entry) = self.workspaces.get_mut(&active) {
            if let Some(first) = entry.ledger_entries.first_mut() {
                if first.role == "raw" {
                    first.token_count = tok.encode(refreshed_sys, true).len();
                    first.content = refreshed_sys.to_string();
                    let _ = fs::write(
                        &entry.ledger_path,
                        serialize_ledger_jsonl(&entry.ledger_entries),
                    );
                }
            }
        }
    }

    /// Append one prefilled turn (`role = "raw" | "user" | "assistant"`) to the active CPU
    /// workspace's live KV branch and Canonical Replay Ledger (mirroring `WorkspaceManager::append_turn_text`).
    pub fn append_turn_text(
        &mut self,
        role: &str,
        content: &str,
        model: &QwenModel,
        tok: &QwenBpeTokenizer,
    ) -> Result<usize, String> {
        let active = self
            .active_name
            .clone()
            .ok_or_else(|| "no active CPU workspace".to_string())?;
        let chunk = if role == "raw" {
            let mut s = content.to_string();
            if !s.is_empty() && !s.ends_with('\n') {
                s.push('\n');
            }
            s
        } else {
            format!("<|im_start|>{role}\n{content}<|im_end|>\n")
        };
        let ids = tok.encode(&chunk, true);
        let entry = self
            .workspaces
            .get_mut(&active)
            .ok_or_else(|| format!("active workspace '{active}' missing"))?;
        let br = match &mut entry.slot {
            CpuBranchSlot::Active(b) => b,
            CpuBranchSlot::Parked(_) => return Err("active workspace not live".into()),
        };
        let _ = model.forward_tokens_batched(&ids, br, false)?;
        br.commit_all_tails()?;
        let seq = entry.ledger_entries.len();
        entry.ledger_entries.push(LedgerEntry {
            seq,
            role: role.to_string(),
            content: content.to_string(),
            token_count: ids.len(),
        });
        entry.committed_tokens = br.tokens_committed;
        fs::write(&entry.ledger_path, serialize_ledger_jsonl(&entry.ledger_entries))
            .map_err(|e| format!("write {}: {e}", entry.ledger_path.display()))?;
        Ok(ids.len())
    }

    pub fn ask_greedy(
        &mut self,
        prompt: &str,
        model: &QwenModel,
        tok: &QwenBpeTokenizer,
        max_tokens: usize,
    ) -> Result<String, String> {
        self.ask_streaming(prompt, model, tok, max_tokens, |_| {})
            .map(|m| m.answer)
    }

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

    pub fn run_bwrap_task_check(
        &self,
        name_opt: Option<&str>,
        orchestrator: &WasmTurnOrchestrator,
    ) -> Result<String, String> {
        let name = name_opt
            .or(self.active_name.as_deref())
            .ok_or_else(|| "no active workspace".to_string())?;
        let entry = self
            .workspaces
            .get(name)
            .ok_or_else(|| format!("workspace '{name}' not found"))?;
        let probe_call = "<tool_call>\n<function=run_cargo_test>\n</function>\n</tool_call>";
        let (dec, _) = orchestrator.decide(
            probe_call,
            entry.taint.as_str(),
            &entry.immutable_rel_paths,
            1,
            1,
            false,
        )?;
        if let OrchestratorDecision::DenyPolicy { reason, detail } = dec {
            return Err(format!("{reason}: {detail}"));
        }
        let res = run_contained_cargo_test(
            &entry.workspace_root,
            &entry.immutable_rel_paths,
            &[],
            60,
        )?;
        Ok(format!(
            "bwrap cargo test on {name}: exit={} passed={} failed={} wall={:.0} ms",
            res.exit_code, res.passed, res.failed, res.wall_ms
        ))
    }

    pub fn save_workspace_to_nvme(
        &mut self,
        name: &str,
        snap_dir: &Path,
        model_head4m_sha256: Sha256Digest,
    ) -> Result<(NvmeSnapshotMeta, Sha256Digest), String> {
        if !self.workspaces.contains_key(name) {
            return Err(format!("workspace '{name}' not found"));
        }
        if self.active_name.as_deref() == Some(name) {
            let _ = self.park_active()?;
        }
        fs::create_dir_all(snap_dir)
            .map_err(|e| format!("mkdir {}: {e}", snap_dir.display()))?;
        let entry = &self.workspaces[name];
        let ledger_text = serialize_ledger_jsonl(&entry.ledger_entries);
        fs::write(snap_dir.join("ledger.jsonl"), &ledger_text)
            .map_err(|e| format!("write ledger.jsonl: {e}"))?;
        let ledger_sha = sha256_bytes(ledger_text.as_bytes());
        let parked = match &entry.slot {
            CpuBranchSlot::Parked(p) => p,
            CpuBranchSlot::Active(_) => return Err("expected parked CPU state".into()),
        };
        let meta = save_cpu_parked_to_nvme(
            parked,
            &snap_dir.join("state.cruccpu"),
            model_head4m_sha256,
            ledger_sha,
        )
        .map_err(|e| e.to_string())?;
        Ok((meta, ledger_sha))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wake_workspace_from_nvme(
        &mut self,
        name: &str,
        workspace_root: PathBuf,
        snap_dir: &Path,
        immutable_rel_paths: Vec<String>,
        taint: WorkspaceTaint,
        expected_model_sha: Sha256Digest,
    ) -> Result<(usize, f64), SnapshotError> {
        let ledger_path = snap_dir.join("ledger.jsonl");
        let ledger_raw = fs::read_to_string(&ledger_path)
            .map_err(|e| SnapshotError::Io(format!("read {}: {e}", ledger_path.display())))?;
        let ledger_sha = sha256_bytes(ledger_raw.as_bytes());
        let ledger_entries =
            parse_ledger_jsonl(&ledger_raw).map_err(SnapshotError::SnapshotStaleOrCorrupt)?;

        let t0 = Instant::now();
        let parked = load_cpu_parked_from_nvme(
            &snap_dir.join("state.cruccpu"),
            expected_model_sha,
            ledger_sha,
        )?;
        self.park_active().map_err(SnapshotError::Io)?;
        let br = wake_cpu_branch(&parked, Arc::clone(&self.slabs)).map_err(SnapshotError::Io)?;
        let wake_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let committed = parked.tokens_committed;

        let ws_dir = self.state_dir.join(sanitize_name(name));
        let _ = fs::create_dir_all(&ws_dir);
        let local_ledger = ws_dir.join("ledger.jsonl");
        let _ = fs::write(&local_ledger, &ledger_raw);
        let baseline_snapshot = capture_snapshot_or_empty(&workspace_root);

        let ckpt_ledger_len = Some(ledger_entries.len());
        self.workspaces.insert(
            name.to_string(),
            CpuWorkspaceEntry {
                name: name.to_string(),
                workspace_root,
                parent_root: None,
                git_worktree: None,
                immutable_rel_paths,
                taint,
                ledger_path: local_ledger,
                ledger_entries,
                baseline_snapshot,
                checkpoint_parked: Some(parked),
                checkpoint_ledger_len: ckpt_ledger_len,
                slot: CpuBranchSlot::Active(br),
                committed_tokens: committed,
                initial_prefill_ms: wake_ms,
                poisoned: false,
            },
        );
        self.active_name = Some(name.to_string());
        Ok((committed, wake_ms))
    }

    pub fn auto_save_all(
        &mut self,
        auto_dir: &Path,
        model_head4m_sha256: Sha256Digest,
    ) -> Result<usize, String> {
        let was_active = self.active_name.clone();
        let names: Vec<String> = self.workspaces.keys().cloned().collect();
        let mut items = Vec::with_capacity(names.len());
        for name in &names {
            let sub = sanitize_name(name);
            let _ = self.save_workspace_to_nvme(name, &auto_dir.join(&sub), model_head4m_sha256)?;
            let w = &self.workspaces[name];
            items.push(AutoSaveWorkspaceMeta {
                name: w.name.clone(),
                subdir: sub,
                workspace_root: w.workspace_root.clone(),
                parent_root: w.parent_root.clone(),
                taint: w.taint,
                immutable_rel_paths: w.immutable_rel_paths.clone(),
                was_active: was_active.as_deref() == Some(name.as_str()),
                git_worktree: w.git_worktree.clone(),
            });
        }
        write_auto_save_manifest(auto_dir, "cpu", &items)?;
        Ok(items.len())
    }

    /// Rebuild a CPU workspace KV branch cleanly from a healed `ledger.jsonl`.
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_from_ledger(
        &mut self,
        name: &str,
        workspace_root: PathBuf,
        snap_dir: &Path,
        immutable_rel_paths: Vec<String>,
        taint: WorkspaceTaint,
        model: &QwenModel,
        tok: &QwenBpeTokenizer,
    ) -> Result<(usize, f64), String> {
        let ledger_path = snap_dir.join("ledger.jsonl");
        let ledger_raw = fs::read_to_string(&ledger_path)
            .map_err(|e| format!("read {}: {e}", ledger_path.display()))?;
        let parsed = parse_ledger_jsonl(&ledger_raw)?;
        let (ledger_entries, removed) = heal_dangling_tool_call_ledger(&parsed);
        let ledger_out = if removed > 0 {
            serialize_ledger_jsonl(&ledger_entries)
        } else {
            ledger_raw
        };
        let prompt = render_ledger_prompt(&ledger_entries);
        let ids = tok.encode(&prompt, true);

        let _ = self.park_active()?;
        if self.workspaces.contains_key(name) {
            self.drop_workspace(name)?;
        }
        let mut br = NeuralKvBranch::new(
            Arc::clone(&self.slabs),
            model.cfg.n_layer,
            model.cfg.n_kv_embd,
        );
        let t0 = Instant::now();
        let _ = model.forward_tokens_batched(&ids, &mut br, false)?;
        br.commit_all_tails()?;
        let rebuild_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let ws_dir = self.state_dir.join(sanitize_name(name));
        fs::create_dir_all(&ws_dir).map_err(|e| format!("mkdir {}: {e}", ws_dir.display()))?;
        let local_ledger = ws_dir.join("ledger.jsonl");
        fs::write(&local_ledger, &ledger_out)
            .map_err(|e| format!("write {}: {e}", local_ledger.display()))?;
        let baseline_snapshot = capture_snapshot_or_empty(&workspace_root);
        let committed = br.tokens_committed;

        self.workspaces.insert(
            name.to_string(),
            CpuWorkspaceEntry {
                name: name.to_string(),
                workspace_root,
                parent_root: None,
                git_worktree: None,
                immutable_rel_paths,
                taint,
                ledger_path: local_ledger,
                ledger_entries,
                baseline_snapshot,
                checkpoint_parked: None,
                checkpoint_ledger_len: None,
                slot: CpuBranchSlot::Active(br),
                committed_tokens: committed,
                initial_prefill_ms: rebuild_ms,
                poisoned: false,
            },
        );
        self.active_name = Some(name.to_string());
        Ok((committed, rebuild_ms))
    }

    pub fn auto_load_dir(
        &mut self,
        auto_dir: &Path,
        expected_model_sha: Sha256Digest,
    ) -> Result<usize, String> {
        self.auto_load_dir_inner(auto_dir, expected_model_sha, None, None)
    }

    /// Reload saved CPU workspaces, automatically self-healing any dangling `<tool_call>` ledger
    /// via `rebuild_from_ledger`.
    pub fn auto_load_dir_with_heal(
        &mut self,
        auto_dir: &Path,
        expected_model_sha: Sha256Digest,
        model: &QwenModel,
        tok: &QwenBpeTokenizer,
    ) -> Result<usize, String> {
        self.auto_load_dir_inner(auto_dir, expected_model_sha, Some((model, tok)), None)
    }

    /// Reload saved CPU workspaces, self-healing dangling `<tool_call>` ledgers and refreshing
    /// `ledger_entries[0]` (`role == "raw"`) whenever `current_system_prompt` has updated tools.
    pub fn auto_load_dir_with_heal_and_prompt(
        &mut self,
        auto_dir: &Path,
        expected_model_sha: Sha256Digest,
        model: &QwenModel,
        tok: &QwenBpeTokenizer,
        current_system_prompt: Option<&str>,
    ) -> Result<usize, String> {
        self.auto_load_dir_inner(
            auto_dir,
            expected_model_sha,
            Some((model, tok)),
            current_system_prompt,
        )
    }

    fn auto_load_dir_inner(
        &mut self,
        auto_dir: &Path,
        expected_model_sha: Sha256Digest,
        rebuild_ctx: Option<(&QwenModel, &QwenBpeTokenizer)>,
        current_system_prompt: Option<&str>,
    ) -> Result<usize, String> {
        let Some((_backend, items)) = read_auto_save_manifest(auto_dir)? else {
            return Ok(0);
        };
        let mut loaded = 0usize;
        let mut target_active: Option<String> = None;
        for item in &items {
            let sub_dir = auto_dir.join(&item.subdir);
            let ledger_file = sub_dir.join("ledger.jsonl");
            let mut needs_rebuild = false;
            let (imm, _) = upgrade_legacy_interactive_immutables(&item.immutable_rel_paths);
            if let Ok(raw) = fs::read_to_string(&ledger_file) {
                if let Ok(entries) = parse_ledger_jsonl(&raw) {
                    let (healed, removed) = heal_dangling_tool_call_ledger(&entries);
                    let (normalized, legacy_migrated) = match rebuild_ctx {
                        Some((_, tok)) => normalize_legacy_ledger_entries(&healed, tok),
                        None => (healed, false),
                    };
                    let (final_entries, prompt_refreshed) = match (current_system_prompt, rebuild_ctx) {
                        (Some(sys_p), Some((_, tok))) => {
                            refresh_ledger_system_prompt(&normalized, sys_p, tok)
                        }
                        _ => (normalized, false),
                    };
                    if removed > 0 || legacy_migrated || prompt_refreshed {
                        let _ = fs::write(&ledger_file, serialize_ledger_jsonl(&final_entries));
                        needs_rebuild = true;
                    }
                }
            }
            let ok = if !needs_rebuild
                && self
                    .wake_workspace_from_nvme(
                        &item.name,
                        item.workspace_root.clone(),
                        &sub_dir,
                        imm.clone(),
                        item.taint,
                        expected_model_sha,
                    )
                    .is_ok()
            {
                true
            } else if let Some((model, tok)) = rebuild_ctx {
                self.rebuild_from_ledger(
                    &item.name,
                    item.workspace_root.clone(),
                    &sub_dir,
                    imm,
                    item.taint,
                    model,
                    tok,
                )
                .is_ok()
            } else {
                false
            };
            if ok {
                loaded += 1;
                if let Some(entry) = self.workspaces.get_mut(&item.name) {
                    if let Some(ref pr) = item.parent_root {
                        entry.parent_root = Some(pr.clone());
                        entry.baseline_snapshot = capture_snapshot_or_empty(pr);
                    }
                    if let Some(ref wt) = item.git_worktree {
                        if wt.worktree_dir.exists() {
                            entry.git_worktree = Some(wt.clone());
                        }
                    }
                }
                if item.was_active {
                    target_active = Some(item.name.clone());
                }
            }
        }
        if let Some(ref act) = target_active {
            if self.active_name.as_deref() != Some(act.as_str()) {
                let _ = self.switch_workspace(act)?;
            }
        }
        Ok(loaded)
    }

    /// Hot-swap the active CPU [`QwenModel`] + [`QwenBpeTokenizer`] in place, releasing 100% of
    /// prior KV slabs (`0` leaks) and rebuilding every open workspace's KV state from `ledger.jsonl`
    /// while preserving `/fork` git worktrees, `parent_root`, `baseline_snapshot`, and `taint`.
    pub fn swap_model_in_place(
        &mut self,
        old_model_sha: Sha256Digest,
        new_model_sha: Sha256Digest,
        new_model: &QwenModel,
        new_tok: &QwenBpeTokenizer,
        current_system_prompt: &str,
    ) -> Result<(usize, f64), String> {
        if self.workspaces.is_empty() {
            self.slabs = Arc::new(SlabStore::new(16 * 1024 * 1024, None)?);
            return Ok((0, 0.0));
        }
        let stage_dir = self
            .state_dir
            .join(format!(".cpu-model-swap-{}", std::process::id()));
        let _ = fs::remove_dir_all(&stage_dir);
        // If `old_model_sha == new_model_sha` (e.g. duplicate file copy), tag saved snapshot with
        // inverted byte 0 so `auto_load_dir_with_heal_and_prompt` always runs a fresh rebuild.
        let mut save_sha = old_model_sha;
        if save_sha == new_model_sha {
            save_sha[0] ^= 0xFF;
        }
        self.auto_save_all(&stage_dir, save_sha)?;
        self.close_all_preserving_worktrees();
        self.slabs = Arc::new(SlabStore::new(16 * 1024 * 1024, None)?);
        let t0 = Instant::now();
        let res = self.auto_load_dir_with_heal_and_prompt(
            &stage_dir,
            new_model_sha,
            new_model,
            new_tok,
            Some(current_system_prompt),
        );
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let _ = fs::remove_dir_all(&stage_dir);
        let count = res?;
        Ok((count, elapsed_ms))
    }

    /// In-place `/clear` & `/reset`: releases old CPU KV slabs (`0` leaks) and rebuilds
    /// `[seq=0 (fresh_sys_prompt), seq=1 (fresh_repo_context)]` WITHOUT dropping `/fork` git
    /// worktrees, `parent_root`, `baseline_snapshot`, `immutable_rel_paths`, or `taint`.
    pub fn reset_workspace_context(
        &mut self,
        name: &str,
        fresh_sys_prompt: &str,
        fresh_repo_context: &str,
        model: &QwenModel,
        tok: &QwenBpeTokenizer,
    ) -> Result<(usize, usize, f64), String> {
        if !self.workspaces.contains_key(name) {
            return Err(format!("workspace '{name}' not found"));
        }
        if self.active_name.as_deref() != Some(name) {
            let _ = self.park_active()?;
        }
        let new_ledger = vec![
            LedgerEntry {
                seq: 0,
                role: "raw".into(),
                content: fresh_sys_prompt.to_string(),
                token_count: tok.encode(fresh_sys_prompt, true).len(),
            },
            LedgerEntry {
                seq: 1,
                role: "user".into(),
                content: fresh_repo_context.to_string(),
                token_count: tok.encode(fresh_repo_context, false).len(),
            },
        ];
        let prompt = render_ledger_prompt(&new_ledger);
        let ids = tok.encode(&prompt, true);

        let (before_tokens, ledger_path) = {
            let entry = self
                .workspaces
                .get_mut(name)
                .ok_or_else(|| format!("workspace '{name}' not found"))?;
            let before = entry.committed_tokens;
            let empty_br = NeuralKvBranch::new(
                Arc::clone(&self.slabs),
                model.cfg.n_layer,
                model.cfg.n_kv_embd,
            );
            // Release old branch slabs explicitly before prefill (`0` leaked CPU slabs).
            let old_slot = std::mem::replace(&mut entry.slot, CpuBranchSlot::Active(empty_br));
            if let CpuBranchSlot::Active(mut old_br) = old_slot {
                let _ = old_br.release_all();
            }
            entry.checkpoint_parked = None;
            entry.checkpoint_ledger_len = None;
            (before, entry.ledger_path.clone())
        };

        let mut br = NeuralKvBranch::new(
            Arc::clone(&self.slabs),
            model.cfg.n_layer,
            model.cfg.n_kv_embd,
        );
        let t0 = Instant::now();
        let _ = model.forward_tokens_batched(&ids, &mut br, false)?;
        br.commit_all_tails()?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let after_tokens = br.tokens_committed;

        let serialized = serialize_ledger_jsonl(&new_ledger);
        let tmp_path = ledger_path.with_extension("jsonl.tmp");
        fs::write(&tmp_path, &serialized)
            .map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, &ledger_path)
            .map_err(|e| format!("rename {}: {e}", ledger_path.display()))?;

        if let Some(entry) = self.workspaces.get_mut(name) {
            entry.slot = CpuBranchSlot::Active(br);
            entry.checkpoint_parked = None;
            entry.checkpoint_ledger_len = None;
            entry.poisoned = false;
            entry.committed_tokens = after_tokens;
            entry.ledger_entries = new_ledger;
        }
        self.active_name = Some(name.to_string());
        Ok((before_tokens, after_tokens, prefill_ms))
    }

    /// In-place `/compact [keep_recent_tool_steps]`: folds bulky older `<tool_response>` entries
    /// while preserving live `WASIp2` tools in `seq=0`, fresh repo context in `seq=1`, human user
    /// turns, final assistant syntheses, and `/fork` git worktrees with `0` leaked CPU slabs.
    #[allow(clippy::too_many_arguments)]
    pub fn compact_workspace_context(
        &mut self,
        name: &str,
        fresh_sys_prompt: &str,
        fresh_repo_context: &str,
        keep_recent_tool_steps: usize,
        wasm_tools_preserved: usize,
        model: &QwenModel,
        tok: &QwenBpeTokenizer,
    ) -> Result<CompactMetrics, String> {
        if !self.workspaces.contains_key(name) {
            return Err(format!("workspace '{name}' not found"));
        }
        if self.active_name.as_deref() != Some(name) {
            let _ = self.park_active()?;
        }

        let (before_tokens, before_entries, compacted, folded_tool_steps, ledger_path) = {
            let entry = self
                .workspaces
                .get_mut(name)
                .ok_or_else(|| format!("workspace '{name}' not found"))?;
            let before_tok = entry.committed_tokens;
            let before_ent = entry.ledger_entries.len();
            let (compacted, folded) = compact_ledger_entries(
                &entry.ledger_entries,
                fresh_sys_prompt,
                fresh_repo_context,
                keep_recent_tool_steps,
                tok,
            );
            let empty_br = NeuralKvBranch::new(
                Arc::clone(&self.slabs),
                model.cfg.n_layer,
                model.cfg.n_kv_embd,
            );
            let old_slot = std::mem::replace(&mut entry.slot, CpuBranchSlot::Active(empty_br));
            if let CpuBranchSlot::Active(mut old_br) = old_slot {
                let _ = old_br.release_all();
            }
            entry.checkpoint_parked = None;
            entry.checkpoint_ledger_len = None;
            (before_tok, before_ent, compacted, folded, entry.ledger_path.clone())
        };

        let prompt = render_ledger_prompt(&compacted);
        let ids = tok.encode(&prompt, true);
        let mut br = NeuralKvBranch::new(
            Arc::clone(&self.slabs),
            model.cfg.n_layer,
            model.cfg.n_kv_embd,
        );
        let t0 = Instant::now();
        let _ = model.forward_tokens_batched(&ids, &mut br, false)?;
        br.commit_all_tails()?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let after_tokens = br.tokens_committed;
        let after_entries = compacted.len();

        let serialized = serialize_ledger_jsonl(&compacted);
        let tmp_path = ledger_path.with_extension("jsonl.tmp");
        fs::write(&tmp_path, &serialized)
            .map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, &ledger_path)
            .map_err(|e| format!("rename {}: {e}", ledger_path.display()))?;

        if let Some(entry) = self.workspaces.get_mut(name) {
            entry.slot = CpuBranchSlot::Active(br);
            entry.checkpoint_parked = None;
            entry.checkpoint_ledger_len = None;
            entry.poisoned = false;
            entry.committed_tokens = after_tokens;
            entry.ledger_entries = compacted;
        }
        self.active_name = Some(name.to_string());
        Ok(CompactMetrics {
            workspace: name.to_string(),
            before_tokens,
            after_tokens,
            before_entries,
            after_entries,
            folded_tool_steps,
            prefill_ms,
            wasm_tools_preserved,
        })
    }

    pub fn list_workspaces(&self) -> Vec<WorkspaceStatusRow> {
        self.workspaces
            .values()
            .map(|w| {
                let (loc, mem_mib) = match &w.slot {
                    CpuBranchSlot::Active(_) => ("CPU (active)".to_string(), 0.0),
                    CpuBranchSlot::Parked(p) => (
                        "DDR5 (parked)".to_string(),
                        (p.approx_bytes() as f64) / (1024.0 * 1024.0),
                    ),
                };
                let dirty_files = if w.poisoned {
                    0
                } else if let Some(ref wt) = w.git_worktree {
                    git_worktree_diff_verified(wt)
                        .map(|d| d.total_dirty())
                        .unwrap_or(0)
                } else if w.taint != WorkspaceTaint::UntrustedExternal
                    && is_git_repo(&w.workspace_root)
                {
                    git_worktree_diff(&w.workspace_root)
                        .map(|d| d.total_dirty())
                        .unwrap_or(0)
                } else {
                    compute_workspace_diff(&w.baseline_snapshot, &w.workspace_root)
                        .map(|d| d.total_dirty())
                        .unwrap_or(0)
                };
                WorkspaceStatusRow {
                    name: w.name.clone(),
                    location: loc,
                    committed_tokens: w.committed_tokens,
                    taint: w.taint.as_str().to_string(),
                    mem_mib,
                    dirty_files,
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
    fn cpu_nvme_snapshot_roundtrip_and_tamper_rejection() {
        let tmp = std::env::temp_dir().join(format!(
            "crucible-v25-cpu-snap-{}.cruccpu",
            std::process::id()
        ));
        let orig = ParkedCpuState {
            n_layer: 2,
            n_kv_embd: 128,
            tokens_committed: 19,
            layer_pages: vec![
                vec![(16, vec![0xAAu8; 64]), (3, vec![0xBBu8; 16])],
                vec![(16, vec![0xCCu8; 64]), (3, vec![0xDDu8; 16])],
            ],
            hybrid_bytes: None,
        };
        let m_sha = sha256_bytes(b"qwen2.5-0.5b");
        let l_sha = sha256_bytes(b"ledger-v1");
        let meta = save_cpu_parked_to_nvme(&orig, &tmp, m_sha, l_sha).unwrap();
        assert!(meta.bytes_written > 116);

        let loaded = load_cpu_parked_from_nvme(&tmp, m_sha, l_sha).unwrap();
        assert_eq!(loaded.tokens_committed, 19);
        assert_eq!(loaded.layer_pages[1][0].1, vec![0xCCu8; 64]);

        // 1-byte tamper rejected
        let mut raw = fs::read(&tmp).unwrap();
        let idx = raw.len() - 1;
        raw[idx] ^= 0x01;
        fs::write(&tmp, &raw).unwrap();
        assert!(matches!(
            load_cpu_parked_from_nvme(&tmp, m_sha, l_sha),
            Err(SnapshotError::SnapshotStaleOrCorrupt(_))
        ));

        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn untrusted_external_skips_git_worktree_and_failed_rollback_poisons_promote() {
        use crate::sandbox_exec::default_immutable_rel_paths;
        use std::process::Command;

        let base = std::env::temp_dir().join(format!(
            "crucible-v30-cpumux-poison-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let repo = base.join("repo");
        let state_dir = base.join("state");
        fs::create_dir_all(repo.join("src")).unwrap();
        fs::write(repo.join("src/lib.rs"), "pub fn v() -> i32 { 1 }\n").unwrap();
        let git_ok = |args: &[&str]| {
            let st = Command::new("git")
                .arg("-C")
                .arg(&repo)
                .args(args)
                .status()
                .unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        git_ok(&["init", "-b", "main"]);
        git_ok(&["config", "user.name", "Tester"]);
        git_ok(&["config", "user.email", "test@example.com"]);
        git_ok(&["add", "-A"]);
        git_ok(&["commit", "-m", "init"]);

        let mut mgr = CpuWorkspaceManager::new(state_dir.clone()).unwrap();
        let dummy_parked = ParkedCpuState {
            n_layer: 1,
            n_kv_embd: 16,
            tokens_committed: 1,
            layer_pages: vec![vec![(1, vec![0u8; 16])]],
            hybrid_bytes: None,
        };
        // Insert two entries directly (no GGUF needed for unit-testing fork/rollback/poison logic!):
        // ws/untrusted starts Parked, ws/clean starts Active (preserving single-active invariant).
        for (idx, (name, taint)) in [
            ("ws/untrusted", WorkspaceTaint::UntrustedExternal),
            ("ws/clean", WorkspaceTaint::Clean),
        ]
        .into_iter()
        .enumerate()
        {
            let ldir = state_dir.join(sanitize_name(name));
            fs::create_dir_all(&ldir).unwrap();
            let lpath = ldir.join("ledger.jsonl");
            fs::write(&lpath, "").unwrap();
            let slot = if idx == 0 {
                CpuBranchSlot::Parked(dummy_parked.clone())
            } else {
                let br = wake_cpu_branch(&dummy_parked, Arc::clone(&mgr.slabs)).unwrap();
                CpuBranchSlot::Active(br)
            };
            mgr.workspaces.insert(
                name.to_string(),
                CpuWorkspaceEntry {
                    name: name.to_string(),
                    workspace_root: repo.clone(),
                    parent_root: None,
                    git_worktree: None,
                    immutable_rel_paths: default_immutable_rel_paths(),
                    taint,
                    ledger_path: lpath,
                    ledger_entries: Vec::new(),
                    baseline_snapshot: WorkspaceSnapshot::capture(&repo).unwrap(),
                    checkpoint_parked: Some(dummy_parked.clone()),
                    checkpoint_ledger_len: Some(0),
                    slot,
                    committed_tokens: 1,
                    initial_prefill_ms: 0.0,
                    poisoned: false,
                },
            );
            if idx == 1 {
                mgr.active_name = Some(name.to_string());
            }
        }

        // 1. UntrustedExternal MUST NOT create a host git worktree (uses WorkspaceSnapshot fallback!)
        let ut_fork = mgr.fork_sub_branch("ws/untrusted", "probe").unwrap();
        assert!(
            ut_fork.git_branch.is_none(),
            "UntrustedExternal must never use host git worktree"
        );
        assert_eq!(ut_fork.git_worktree_ms, 0.0);
        let ut_entry = mgr.get("ws/untrusted@probe").unwrap();
        assert!(ut_entry.git_worktree.is_none());
        assert!(!ut_entry.workspace_root.join(".git").exists());

        // 2. Clean repo fork creates verified git worktree; tampering .git mid-rollback MUST fail
        //    closed, mark workspace poisoned, and refuse subsequent promote even if .git is restored!
        let cl_fork = mgr.fork_sub_branch("ws/clean", "fix").unwrap();
        assert!(cl_fork.git_branch.is_some());
        let wt_root = mgr.get("ws/clean@fix").unwrap().workspace_root.clone();
        let saved_dot_git = fs::read_to_string(wt_root.join(".git")).unwrap();
        fs::write(wt_root.join("src/lib.rs"), "pub fn v() -> i32 { 2 }\n").unwrap();
        fs::remove_file(wt_root.join(".git")).unwrap();

        let rb_err = mgr.rollback_workspace(Some("ws/clean@fix")).unwrap_err();
        assert!(
            rb_err.contains("RollbackFailed") && rb_err.contains("WorktreeMetadataTampered"),
            "expected fail-closed rollback error, got: {rb_err}"
        );
        assert!(mgr.get("ws/clean@fix").unwrap().poisoned);

        // Even after restoring `.git`, poisoned workspace MUST refuse promote and diff!
        fs::write(wt_root.join(".git"), saved_dot_git).unwrap();
        let prom_err = mgr
            .promote_workspace_with_message(Some("ws/clean@fix"), Some("should fail"))
            .unwrap_err();
        assert!(
            prom_err.contains("WorkspacePoisoned"),
            "poisoned workspace must refuse promote, got: {prom_err}"
        );
        assert!(mgr
            .diff_workspace(Some("ws/clean@fix"))
            .unwrap_err()
            .contains("WorkspacePoisoned"));

        mgr.close_all();
        let _ = fs::remove_dir_all(&base);
    }
}
