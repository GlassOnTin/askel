//! Resident Multi-Project Context Switcher (`WorkspaceManager`, `V24` / `V25`).
//!
//! Manages `N` simultaneous named project workspaces (`ws/fieldsmith`, `ws/crucible-rt`,
//! `ws/rf-link`, `ws/untrusted-inbox`, plus named sub-branches `<name>@<branch>`):
//! - **Single-Active-GPU-Workspace Invariant:** Switching `switch_workspace(target)` automatically
//!   parks the outgoing active workspace to DDR5 (`0` GPU slabs held while parked) and wakes
//!   `target` onto GPU (`36xSSM + 12xKV` bit-exact restoration).
//! - **Ergonomic Daily-Driver UX (`V25`):** Clean aligned `list` table, unified `diff` against
//!   baseline `WorkspaceSnapshot`, taint-checked `promote` (refusing `UntrustedExternal` with
//!   `TaintEscalationDenied` and recording promoted diff SHA-256 in `ledger.jsonl`), transactional
//!   `rollback` (restoring BOTH files and CoW state), and `--auto-save <dir>` session persistence.
//! - **Cross-Process NVMe Cold Wake:** Persists any workspace into a tamper-evident `"CRUCV24\0"`
//!   snapshot bound to `model_head4m_sha256` + `ledger_sha256`, with clean Canonical Replay Ledger
//!   fallback on stale or corrupted snapshots.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crucible_engine::prefix_cache::{ServerBranch, ServerEngine, ServerPools};
use crucible_engine::state_tree::{
    load_parked_from_nvme, save_parked_to_nvme, CowStateApi, NvmeSnapshotMeta, ParkedHybridState,
    ParkedStageState, SnapshotError,
};
use crucible_runtime::gguf::QwenBpeTokenizer;
use crucible_runtime::sha256::{digest_to_hex, sha256_bytes, Sha256Digest};
use serde_json::{json, Value};

use crate::context_mgmt::{
    active_gpu_branch_mem_mib, compact_ledger_entries, normalize_legacy_ledger_entries,
    normalize_tool_response_chatml, CompactMetrics,
};
pub use crate::context_mgmt::{
    heal_dangling_tool_call_ledger, refresh_ledger_system_prompt, render_ledger_prompt,
};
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
    is_immutable_rel_path, upgrade_legacy_interactive_immutables, write_workspace_file_nofollow,
    WorkspaceSnapshot,
};
use crate::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};
use crate::wasm_tool_store::WasmToolStore;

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
    pub parent_root: Option<PathBuf>,
    pub git_worktree: Option<GitWorktreeMeta>,
    pub immutable_rel_paths: Vec<String>,
    pub taint: WorkspaceTaint,
    pub ledger_path: PathBuf,
    pub ledger_entries: Vec<LedgerEntry>,
    pub baseline_snapshot: WorkspaceSnapshot,
    pub checkpoint_parked: Option<ParkedHybridState>,
    pub checkpoint_ledger_len: Option<usize>,
    pub slot: BranchSlot,
    pub committed_tokens: usize,
    pub initial_prefill_ms: f64,
    pub poisoned: bool,
}

#[derive(Debug, Clone)]
pub struct AskMetrics {
    pub workspace: String,
    pub answer: String,
    pub out_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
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
    pub git_worktree_ms: f64,
    pub parent_park_ms: f64,
    pub active_slabs_after: (usize, usize),
    pub git_branch: Option<String>,
}

#[derive(Debug, Clone)]
pub struct WorkspaceStatusRow {
    pub name: String,
    pub location: String,
    pub committed_tokens: usize,
    pub taint: String,
    pub mem_mib: f64,
    pub dirty_files: usize,
    pub workspace_root: PathBuf,
    pub ledger_entries: usize,
}

/// Unified diff summary between a workspace's baseline `WorkspaceSnapshot` and its current files.
#[derive(Debug, Clone)]
pub struct WorkspaceDiff {
    pub modified_files: Vec<String>,
    pub added_files: Vec<String>,
    pub deleted_files: Vec<String>,
    pub unified_diff: String,
    pub diff_sha256: String,
}

impl WorkspaceDiff {
    pub fn total_dirty(&self) -> usize {
        self.modified_files.len() + self.added_files.len() + self.deleted_files.len()
    }
    pub fn is_clean(&self) -> bool {
        self.total_dirty() == 0
    }
}

/// Summary returned when promoting a verified workspace or sub-branch back to its target directory
/// or reviewable Git branch.
#[derive(Debug, Clone)]
pub struct PromoteResult {
    pub workspace: String,
    pub target_root: PathBuf,
    pub files_promoted: Vec<String>,
    pub diff_sha256: String,
    pub git_branch: Option<String>,
    pub commit_sha: Option<String>,
}

pub fn capture_snapshot_or_empty(workspace_root: &Path) -> WorkspaceSnapshot {
    if workspace_root.exists() {
        WorkspaceSnapshot::capture(workspace_root).unwrap_or(WorkspaceSnapshot {
            files: BTreeMap::new(),
        })
    } else {
        WorkspaceSnapshot {
            files: BTreeMap::new(),
        }
    }
}

/// Render a clean unified line-diff between two UTF-8 text files (context radius = 3 lines).
fn unified_diff_file(rel: &str, old_text: &str, new_text: &str) -> String {
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();
    // Find minimal changed prefix/suffix window for concise, readable hunks.
    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix + prefix < old_lines.len()
        && suffix + prefix < new_lines.len()
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }
    if prefix == old_lines.len() && prefix == new_lines.len() {
        return String::new();
    }
    let ctx = 3usize;
    let old_start = prefix.saturating_sub(ctx);
    let old_end = (old_lines.len() - suffix + ctx).min(old_lines.len());
    let new_start = prefix.saturating_sub(ctx);
    let new_end = (new_lines.len() - suffix + ctx).min(new_lines.len());

    let mut out = format!(
        "--- a/{rel}\n+++ b/{rel}\n@@ -{},{} +{},{} @@\n",
        old_start + 1,
        old_end - old_start,
        new_start + 1,
        new_end - new_start
    );
    for l in &old_lines[old_start..prefix] {
        out.push(' ');
        out.push_str(l);
        out.push('\n');
    }
    for l in &old_lines[prefix..(old_lines.len() - suffix)] {
        out.push('-');
        out.push_str(l);
        out.push('\n');
    }
    for l in &new_lines[prefix..(new_lines.len() - suffix)] {
        out.push('+');
        out.push_str(l);
        out.push('\n');
    }
    let old_tail_start = old_lines.len() - suffix;
    let tail_end = (old_tail_start + ctx).min(old_lines.len());
    for l in &old_lines[old_tail_start..tail_end] {
        out.push(' ');
        out.push_str(l);
        out.push('\n');
    }
    out
}

/// Compute a clean unified diff of every modified, added, or deleted file in `workspace_root`
/// relative to `baseline`.
pub fn compute_workspace_diff(
    baseline: &WorkspaceSnapshot,
    workspace_root: &Path,
) -> Result<WorkspaceDiff, String> {
    let current = capture_snapshot_or_empty(workspace_root);
    let mut all_keys: BTreeSet<&PathBuf> = BTreeSet::new();
    for k in baseline.files.keys() {
        all_keys.insert(k);
    }
    for k in current.files.keys() {
        all_keys.insert(k);
    }

    let mut modified_files = Vec::new();
    let mut added_files = Vec::new();
    let mut deleted_files = Vec::new();
    let mut unified_diff = String::new();

    for rel in all_keys {
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        match (baseline.files.get(rel), current.files.get(rel)) {
            (Some(a), Some(b)) if a == b => {}
            (Some(a), Some(b)) => {
                modified_files.push(rel_str.clone());
                let old_s = String::from_utf8_lossy(a);
                let new_s = String::from_utf8_lossy(b);
                unified_diff.push_str(&unified_diff_file(&rel_str, &old_s, &new_s));
            }
            (None, Some(b)) => {
                added_files.push(rel_str.clone());
                let new_s = String::from_utf8_lossy(b);
                unified_diff.push_str(&format!("--- /dev/null\n+++ b/{rel_str}\n"));
                for l in new_s.lines() {
                    unified_diff.push('+');
                    unified_diff.push_str(l);
                    unified_diff.push('\n');
                }
            }
            (Some(a), None) => {
                deleted_files.push(rel_str.clone());
                let old_s = String::from_utf8_lossy(a);
                unified_diff.push_str(&format!("--- a/{rel_str}\n+++ /dev/null\n"));
                for l in old_s.lines() {
                    unified_diff.push('-');
                    unified_diff.push_str(l);
                    unified_diff.push('\n');
                }
            }
            (None, None) => {}
        }
    }

    let diff_sha256 = digest_to_hex(&sha256_bytes(unified_diff.as_bytes()));
    Ok(WorkspaceDiff {
        modified_files,
        added_files,
        deleted_files,
        unified_diff,
        diff_sha256,
    })
}

/// Apply mutable file changes from `src_root` relative to `baseline` into `dst_root`, rejecting
/// any attempt to promote changes touching `immutable_rel_paths` or tainted `UntrustedExternal`.
pub fn apply_promoted_changes(
    workspace_name: &str,
    taint: WorkspaceTaint,
    baseline: &WorkspaceSnapshot,
    src_root: &Path,
    dst_root: &Path,
    immutable_rel_paths: &[String],
) -> Result<PromoteResult, String> {
    if taint == WorkspaceTaint::UntrustedExternal {
        return Err(format!(
            "TaintEscalationDenied: cannot promote UntrustedExternal workspace '{workspace_name}'"
        ));
    }
    let diff = compute_workspace_diff(baseline, src_root)?;
    let mut touched: Vec<String> = Vec::new();
    touched.extend(diff.modified_files.iter().cloned());
    touched.extend(diff.added_files.iter().cloned());
    touched.extend(diff.deleted_files.iter().cloned());
    for rel in &touched {
        if is_immutable_rel_path(rel, immutable_rel_paths) {
            return Err(format!(
                "ImmutablePathDenied: refusing to promote change to immutable path '{rel}'"
            ));
        }
    }
    if src_root != dst_root {
        let current = capture_snapshot_or_empty(src_root);
        for rel in diff.modified_files.iter().chain(diff.added_files.iter()) {
            if let Some(bytes) = current.files.get(Path::new(rel)) {
                let dst = dst_root.join(rel);
                if let Some(parent) = dst.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
                }
                fs::write(&dst, bytes).map_err(|e| format!("promote write {}: {e}", dst.display()))?;
            }
        }
        for rel in &diff.deleted_files {
            let dst = dst_root.join(rel);
            if dst.exists() {
                let _ = fs::remove_file(&dst);
            }
        }
    }
    Ok(PromoteResult {
        workspace: workspace_name.to_string(),
        target_root: dst_root.to_path_buf(),
        files_promoted: touched,
        diff_sha256: diff.diff_sha256,
        git_branch: None,
        commit_sha: None,
    })
}

/// Render an aligned ASCII workspace table (`WORKSPACE | STATE | TOKENS | MEM (MiB) | TAINT | DIRTY | PATH`).
pub fn format_workspace_table(rows: &[WorkspaceStatusRow]) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{:<24} | {:<18} | {:>7} | {:>9} | {:<17} | {:>5} | {}\n",
        "WORKSPACE", "STATE", "TOKENS", "MEM (MiB)", "TAINT", "DIRTY", "PATH"
    ));
    out.push_str(&format!(
        "{:-<24}-+-{:-<18}-+-{:-<7}-+-{:-<9}-+-{:-<17}-+-{:-<5}-+-{:-<24}\n",
        "", "", "", "", "", "", ""
    ));
    for r in rows {
        out.push_str(&format!(
            "{:<24} | {:<18} | {:>7} | {:>9.1} | {:<17} | {:>5} | {}\n",
            r.name,
            r.location,
            r.committed_tokens,
            r.mem_mib,
            r.taint,
            r.dirty_files,
            r.workspace_root.display()
        ));
    }
    out
}

pub fn sanitize_name(name: &str) -> String {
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

pub fn serialize_ledger_jsonl(entries: &[LedgerEntry]) -> String {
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

pub fn parse_ledger_jsonl(raw: &str) -> Result<Vec<LedgerEntry>, String> {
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

/// Auto-save manifest entry stored in `<auto_save_dir>/manifest.json`.
#[derive(Debug, Clone)]
pub struct AutoSaveWorkspaceMeta {
    pub name: String,
    pub subdir: String,
    pub workspace_root: PathBuf,
    pub parent_root: Option<PathBuf>,
    pub taint: WorkspaceTaint,
    pub immutable_rel_paths: Vec<String>,
    pub was_active: bool,
    pub git_worktree: Option<GitWorktreeMeta>,
}

pub const AUTO_SAVE_SCHEMA_VERSION: &str = "crucible-sessions-v2";

fn empty_parked_placeholder() -> ParkedHybridState {
    ParkedHybridState::Single(ParkedStageState {
        tokens_committed: 0,
        rope_pos: 0,
        mtp_kv_len: 0,
        token_history: Vec::new(),
        ssm_state_slabs: Vec::new(),
        ssm_conv_slabs: Vec::new(),
        ple_conv_slab: Vec::new(),
        idx_raw_tail_slabs: Vec::new(),
        kv_layers: Vec::new(),
        gpu_slabs_released: 0,
    })
}

pub fn write_auto_save_manifest(
    dir: &Path,
    backend: &str,
    items: &[AutoSaveWorkspaceMeta],
) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let arr: Vec<Value> = items
        .iter()
        .map(|m| {
            let wt_val = m.git_worktree.as_ref().map(|wt| {
                json!({
                    "parent_repo": wt.parent_repo.to_string_lossy(),
                    "worktree_dir": wt.worktree_dir.to_string_lossy(),
                    "branch_name": wt.branch_name,
                    "base_head_sha": wt.base_head_sha,
                    "trusted_git_dir": wt.trusted_git_dir.to_string_lossy(),
                    "parent_dirty_files": wt.parent_dirty_files,
                    "promoted_commit_sha": wt.promoted_commit_sha,
                    "poisoned": wt.poisoned,
                })
            });
            json!({
                "name": m.name,
                "subdir": m.subdir,
                "workspace_root": m.workspace_root.to_string_lossy(),
                "parent_root": m.parent_root.as_ref().map(|p| p.to_string_lossy().to_string()),
                "taint": m.taint.as_str(),
                "immutable_rel_paths": m.immutable_rel_paths,
                "was_active": m.was_active,
                "git_worktree": wt_val,
            })
        })
        .collect();
    let doc = json!({
        "schema_version": AUTO_SAVE_SCHEMA_VERSION,
        "backend": backend,
        "workspaces": arr,
    });
    fs::write(dir.join("manifest.json"), doc.to_string())
        .map_err(|e| format!("write manifest.json: {e}"))
}

pub fn read_auto_save_manifest(dir: &Path) -> Result<Option<(String, Vec<AutoSaveWorkspaceMeta>)>, String> {
    let mp = dir.join("manifest.json");
    if !mp.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&mp).map_err(|e| format!("read {}: {e}", mp.display()))?;
    let v: Value = serde_json::from_str(&raw).map_err(|e| format!("parse manifest.json: {e}"))?;
    let schema = v.get("schema_version").and_then(Value::as_str).unwrap_or("");
    if schema != AUTO_SAVE_SCHEMA_VERSION {
        // Stale pre-V37 snapshot schema: ignore cleanly so workspaces rebuild with init_interactive.
        return Ok(None);
    }
    let backend = v
        .get("backend")
        .and_then(Value::as_str)
        .unwrap_or("gpu")
        .to_string();
    let mut out = Vec::new();
    if let Some(arr) = v.get("workspaces").and_then(Value::as_array) {
        for item in arr {
            let name = item.get("name").and_then(Value::as_str).unwrap_or("").to_string();
            let subdir = item.get("subdir").and_then(Value::as_str).unwrap_or("").to_string();
            let ws_root = PathBuf::from(
                item.get("workspace_root")
                    .and_then(Value::as_str)
                    .unwrap_or("/tmp"),
            );
            let parent_root = item
                .get("parent_root")
                .and_then(Value::as_str)
                .map(PathBuf::from);
            let taint = WorkspaceTaint::from_str(
                item.get("taint").and_then(Value::as_str).unwrap_or("Clean"),
            )
            .unwrap_or(WorkspaceTaint::Clean);
            let imm: Vec<String> = item
                .get("immutable_rel_paths")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(|s| s.to_string())
                        .collect()
                })
                .unwrap_or_default();
            let was_active = item
                .get("was_active")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let git_worktree = item.get("git_worktree").and_then(Value::as_object).and_then(|o| {
                let parent_repo = PathBuf::from(o.get("parent_repo")?.as_str()?);
                let worktree_dir = PathBuf::from(o.get("worktree_dir")?.as_str()?);
                let branch_name = o.get("branch_name")?.as_str()?.to_string();
                let base_head_sha = o.get("base_head_sha")?.as_str()?.to_string();
                let trusted_git_dir = PathBuf::from(o.get("trusted_git_dir")?.as_str()?);
                let parent_dirty_files = o
                    .get("parent_dirty_files")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .map(ToOwned::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                let promoted_commit_sha = o
                    .get("promoted_commit_sha")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let poisoned = o.get("poisoned").and_then(Value::as_bool).unwrap_or(false);
                Some(GitWorktreeMeta {
                    parent_repo,
                    worktree_dir,
                    branch_name,
                    base_head_sha,
                    trusted_git_dir,
                    parent_dirty_files,
                    promoted_commit_sha,
                    poisoned,
                })
            });
            if !name.is_empty() && !subdir.is_empty() {
                out.push(AutoSaveWorkspaceMeta {
                    name,
                    subdir,
                    workspace_root: ws_root,
                    parent_root,
                    taint,
                    immutable_rel_paths: imm,
                    was_active,
                    git_worktree,
                });
            }
        }
    }
    Ok(Some((backend, out)))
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
                rope_pos: 0,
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
    /// `initial_context` onto GPU, capture its baseline `WorkspaceSnapshot`, persist its
    /// Canonical Replay Ledger (`ledger.jsonl`), and make it the single active GPU workspace.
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
        self.open_workspace_with_system_prompt(
            name,
            workspace_root,
            immutable_rel_paths,
            taint,
            initial_context,
            WasmTurnOrchestrator::default_system_prompt(),
            engine,
            pools,
            tok,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_workspace_with_system_prompt<'c0, 'c1>(
        &mut self,
        name: &str,
        workspace_root: PathBuf,
        immutable_rel_paths: Vec<String>,
        taint: WorkspaceTaint,
        initial_context: &str,
        sys_prompt: &str,
        engine: &mut ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
        tok: &QwenBpeTokenizer,
    ) -> Result<(usize, f64), String> {
        if self.workspaces.contains_key(name) {
            return Err(format!("workspace '{name}' is already open"));
        }
        let _ = self.park_active_to_ddr5(engine, pools)?;

        let ws_dir = self.state_dir.join(sanitize_name(name));
        fs::create_dir_all(&ws_dir).map_err(|e| format!("mkdir {}: {e}", ws_dir.display()))?;
        let ledger_path = ws_dir.join("ledger.jsonl");

        let sys_entry = LedgerEntry {
            seq: 0,
            role: "raw".into(),
            content: sys_prompt.to_string(),
            token_count: tok.encode(sys_prompt, true).len(),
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

        let baseline_snapshot = capture_snapshot_or_empty(&workspace_root);
        let committed = ids.len();
        self.workspaces.insert(
            name.to_string(),
            WorkspaceEntry {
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
                slot: BranchSlot::ActiveGpu(br),
                committed_tokens: committed,
                initial_prefill_ms: prefill_ms,
                poisoned: false,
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

    /// Create a named sub-branch (`<parent>@<branch_label>`) via `O(1)` CoW fork (or DDR5 clone),
    /// materializing an isolated workspace directory when the parent directory exists on disk so
    /// edits can be inspected with `diff`, committed via `promote`, or discarded via `rollback`.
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

        let (child_slot, cow_fork_us, parent_park_ms, checkpoint_parked) =
            if self.active_name.as_deref() == Some(parent_name) {
                let t_fork = Instant::now();
                let child_br = match &self.workspaces[parent_name].slot {
                    BranchSlot::ActiveGpu(br) => engine.cow_fork(br, pools),
                    BranchSlot::ParkedDdr5(_) => {
                        return Err("invariant violation: active parent not on GPU".into());
                    }
                };
                let fork_us = t_fork.elapsed().as_secs_f64() * 1e6;
                let park_ms = self
                    .park_active_to_ddr5(engine, pools)?
                    .map(|(_, ms, _)| ms)
                    .unwrap_or(0.0);
                let ckpt = match &self.workspaces[parent_name].slot {
                    BranchSlot::ParkedDdr5(p) => Some(p.clone()),
                    BranchSlot::ActiveGpu(_) => None,
                };
                (BranchSlot::ActiveGpu(child_br), fork_us, park_ms, ckpt)
            } else {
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
                (
                    BranchSlot::ActiveGpu(child_br),
                    fork_us,
                    park_ms,
                    Some(parked_clone),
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
        let entry = WorkspaceEntry {
            name: child_name.clone(),
            workspace_root: child_root,
            parent_root: parent_root_opt,
            git_worktree: git_wt_opt,
            immutable_rel_paths: parent.immutable_rel_paths.clone(),
            taint: parent.taint,
            ledger_path,
            ledger_entries,
            baseline_snapshot: parent_snap,
            checkpoint_parked,
            checkpoint_ledger_len: ckpt_ledger_len,
            slot: child_slot,
            committed_tokens: parent.committed_tokens,
            initial_prefill_ms: 0.0,
            poisoned: false,
        };
        self.workspaces.insert(child_name.clone(), entry);
        self.active_name = Some(child_name.clone());

        Ok(ForkMetrics {
            parent: parent_name.to_string(),
            child: child_name,
            cow_fork_us,
            git_worktree_ms,
            parent_park_ms,
            active_slabs_after: engine.cow_live_slabs(pools),
            git_branch: git_branch_out,
        })
    }

    /// Compute unified diff of modified/added/deleted files in `name` (or active workspace).
    /// Uses real `git status`/`git diff HEAD` for verified clean Git-backed workspaces and
    /// `WorkspaceSnapshot` fallback for non-Git or `UntrustedExternal` directories.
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

    /// Promote verified edits from `name` (or active workspace) with a default commit message.
    pub fn promote_workspace(&mut self, name_opt: Option<&str>) -> Result<PromoteResult, String> {
        self.promote_workspace_with_message(name_opt, None)
    }

    /// Promote verified edits from `name` (or active workspace). For `git worktree`-backed
    /// sub-branches, verifies worktree metadata identity, stages and commits verified edits onto
    /// the isolated reviewable branch without touching the parent repository checkout. Refuses
    /// poisoned workspaces, `UntrustedExternal` taint (`TaintEscalationDenied`), and tampered
    /// worktrees (`WorktreeMetadataTampered`).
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

    /// Transactionally roll back BOTH filesystem changes (real `git checkout -- . && git clean -fd -e target/`
    /// for verified Git worktrees, or `WorkspaceSnapshot::restore_to` fallback) AND the CoW GPU branch
    /// (to `checkpoint_parked` if present), reclaiming any speculative GPU slabs (`0` leaks).
    /// Fails closed on any worktree verification or filesystem restore error, marking the workspace
    /// poisoned so it can never be promoted.
    pub fn rollback_workspace<'c0, 'c1>(
        &mut self,
        name_opt: Option<&str>,
        engine: &ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
    ) -> Result<String, String> {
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
        let mut gpu_reverted = false;
        if let Some(ref ckpt) = entry.checkpoint_parked {
            match &mut entry.slot {
                BranchSlot::ActiveGpu(br) => {
                    engine.cow_rollback(br, pools);
                    let restored = engine.wake_branch_from_ddr5(ckpt, pools)?;
                    entry.committed_tokens = ckpt.tokens_committed();
                    entry.slot = BranchSlot::ActiveGpu(restored);
                    gpu_reverted = true;
                }
                BranchSlot::ParkedDdr5(_) => {
                    entry.committed_tokens = ckpt.tokens_committed();
                    entry.slot = BranchSlot::ParkedDdr5(ckpt.clone());
                    gpu_reverted = true;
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
            "ROLLBACK {name}: files restored to baseline, gpu_state_reverted={gpu_reverted}, live_slabs={:?}",
            engine.cow_live_slabs(pools)
        ))
    }

    /// Drop a workspace or sub-branch cleanly, releasing all GPU slabs if active and pruning
    /// any forked `git worktree` (deleting unpromoted branches automatically).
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

    /// Release every live GPU slab (`[0, 0, 0]`) on auto-save shutdown WITHOUT deleting
    /// persisted `/fork` git worktrees or unpromoted branches on disk.
    pub fn close_all_preserving_worktrees<'c0, 'c1>(
        &mut self,
        engine: &ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
    ) {
        for (_, mut entry) in std::mem::take(&mut self.workspaces) {
            if let BranchSlot::ActiveGpu(ref mut br) = entry.slot {
                engine.cow_rollback(br, pools);
            }
        }
        self.active_name = None;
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

    /// Auto-save every open workspace + `manifest.json` into `auto_dir` on shutdown.
    pub fn auto_save_all<'c0, 'c1>(
        &mut self,
        auto_dir: &Path,
        model_head4m_sha256: Sha256Digest,
        engine: &ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
    ) -> Result<usize, String> {
        let was_active = self.active_name.clone();
        let names: Vec<String> = self.workspaces.keys().cloned().collect();
        let mut items = Vec::with_capacity(names.len());
        for name in &names {
            let sub = sanitize_name(name);
            let sub_dir = auto_dir.join(&sub);
            let _ = self.save_workspace_to_nvme(name, &sub_dir, model_head4m_sha256, engine, pools)?;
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
        write_auto_save_manifest(auto_dir, "gpu", &items)?;
        Ok(items.len())
    }

    /// Reload all workspaces previously persisted by [`Self::auto_save_all`] from `auto_dir`.
    pub fn auto_load_dir<'c0, 'c1>(
        &mut self,
        auto_dir: &Path,
        expected_model_sha: Sha256Digest,
        engine: &mut ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
        tok: &QwenBpeTokenizer,
    ) -> Result<usize, String> {
        self.auto_load_dir_with_prompt(auto_dir, expected_model_sha, engine, pools, tok, None)
    }

    /// Reload saved GPU workspaces, self-healing dangling `<tool_call>` ledgers and refreshing
    /// `ledger_entries[0]` (`role == "raw"`) whenever `current_system_prompt` has updated tools.
    pub fn auto_load_dir_with_prompt<'c0, 'c1>(
        &mut self,
        auto_dir: &Path,
        expected_model_sha: Sha256Digest,
        engine: &mut ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
        tok: &QwenBpeTokenizer,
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
                    let (normalized, legacy_migrated) =
                        normalize_legacy_ledger_entries(&healed, tok);
                    let (final_entries, prompt_refreshed) = match current_system_prompt {
                        Some(sys_p) => refresh_ledger_system_prompt(&normalized, sys_p, tok),
                        None => (normalized, false),
                    };
                    if removed > 0 || legacy_migrated || prompt_refreshed {
                        let _ = fs::write(&ledger_file, serialize_ledger_jsonl(&final_entries));
                        needs_rebuild = true;
                    }
                }
            }
            if !needs_rebuild
                && self
                    .wake_workspace_from_nvme(
                        &item.name,
                        item.workspace_root.clone(),
                        &sub_dir,
                        imm.clone(),
                        item.taint,
                        expected_model_sha,
                        engine,
                        pools,
                    )
                    .is_ok()
            {
                loaded += 1;
            } else {
                let _ = self.rebuild_from_ledger(
                    &item.name,
                    item.workspace_root.clone(),
                    &sub_dir,
                    imm,
                    item.taint,
                    engine,
                    pools,
                    tok,
                )?;
                loaded += 1;
            }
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
        if let Some(ref act) = target_active {
            if self.active_name.as_deref() != Some(act.as_str()) {
                let _ = self.switch_workspace(act, engine, pools)?;
            }
        }
        Ok(loaded)
    }

    /// Cold-wake a workspace from an NVMe snapshot directory (`ledger.jsonl` + `state.crucv24`).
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
        let baseline_snapshot = capture_snapshot_or_empty(&workspace_root);

                let ckpt_ledger_len = Some(ledger_entries.len());
        self.workspaces.insert(
            name.to_string(),
            WorkspaceEntry {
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
                slot: BranchSlot::ActiveGpu(br),
                committed_tokens: committed,
                initial_prefill_ms: wake_ms,
                poisoned: false,
            },
        );
        self.active_name = Some(name.to_string());
        Ok((committed, wake_ms))
    }

    /// Clean fallback when an NVMe snapshot is stale or corrupted: rebuild GPU state from `ledger.jsonl`.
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
        let parsed_entries = parse_ledger_jsonl(&ledger_raw)?;
        let (ledger_entries, removed) = heal_dangling_tool_call_ledger(&parsed_entries);
        let ledger_out = if removed > 0 {
            serialize_ledger_jsonl(&ledger_entries)
        } else {
            ledger_raw
        };
        let prompt = render_ledger_prompt(&ledger_entries);
        let ids = tok.encode(&prompt, true);

        let _ = self.park_active_to_ddr5(engine, pools)?;
        if self.workspaces.contains_key(name) {
            self.drop_workspace(name, engine, pools)?;
        }
        let mut br = engine.cow_new_branch(pools)?;
        let t0 = Instant::now();
        if let Err(e) = engine.prefill_tokens_batched(&ids, false, false, pools, &mut br) {
            br.release(pools);
            return Err(e);
        }
        let rebuild_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let ws_dir = self.state_dir.join(sanitize_name(name));
        if let Err(e) = fs::create_dir_all(&ws_dir) {
            br.release(pools);
            return Err(format!("mkdir {}: {e}", ws_dir.display()));
        }
        let local_ledger = ws_dir.join("ledger.jsonl");
        if let Err(e) = fs::write(&local_ledger, &ledger_out) {
            br.release(pools);
            return Err(format!("write {}: {e}", local_ledger.display()));
        }
        let baseline_snapshot = capture_snapshot_or_empty(&workspace_root);

        let committed = ids.len();
        self.workspaces.insert(
            name.to_string(),
            WorkspaceEntry {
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
                slot: BranchSlot::ActiveGpu(br),
                committed_tokens: committed,
                initial_prefill_ms: rebuild_ms,
                poisoned: false,
            },
        );
        self.active_name = Some(name.to_string());
        Ok((committed, rebuild_ms))
    }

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

    /// Run a greedy streaming `ask` turn on the active GPU workspace: checkpoints the pre-ask
    /// CoW branch + ledger so `rollback` restores pre-turn state cleanly, uses lossless `K=2`
    /// `MTP` speculative decoding when the model has an MTP head (unless `CRUCIBLE_DISABLE_MTP`
    /// is set), streams each decoded UTF-8 piece via `on_piece`, and records the exchange into
    /// `ledger.jsonl`.
    #[allow(clippy::too_many_arguments)]
    pub fn ask_streaming<'c0, 'c1, F: FnMut(&str)>(
        &mut self,
        prompt: &str,
        engine: &mut ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
        tok: &QwenBpeTokenizer,
        max_tokens: usize,
        on_piece: F,
    ) -> Result<AskMetrics, String> {
        let use_mtp = engine.has_mtp() && std::env::var_os("CRUCIBLE_DISABLE_MTP").is_none();
        self.ask_streaming_opts(prompt, engine, pools, tok, max_tokens, use_mtp, on_piece)
    }

    /// Explicit `K=1` (`use_mtp = false`) or lossless `K=2` `MTP` (`use_mtp = true`) variant of
    /// [`Self::ask_streaming`].
    #[allow(clippy::too_many_arguments)]
    pub fn ask_streaming_opts<'c0, 'c1, F: FnMut(&str)>(
        &mut self,
        prompt: &str,
        engine: &mut ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
        tok: &QwenBpeTokenizer,
        max_tokens: usize,
        use_mtp: bool,
        mut on_piece: F,
    ) -> Result<AskMetrics, String> {
        let active = self
            .active_name
            .clone()
            .ok_or_else(|| "no active GPU workspace; run `open` first".to_string())?;
        let chunk = format!(
            "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let ids = tok.encode(&chunk, true);
        let entry = self
            .workspaces
            .get_mut(&active)
            .ok_or_else(|| format!("active workspace '{active}' missing"))?;
        let pre_ledger_len = entry.ledger_entries.len();
        let br = match &mut entry.slot {
            BranchSlot::ActiveGpu(b) => b,
            BranchSlot::ParkedDdr5(_) => return Err("active workspace not on GPU".into()),
        };
        // Snapshot pre-ask state so `rollback` restores exact pre-turn KV+SSM state
        let pre_fork = engine.cow_fork(br, pools);
        let pre_parked = engine.park_branch_to_ddr5(pre_fork, pools)?;

        let t_pf = Instant::now();
        let (st, _) = engine.prefill_tokens_batched(&ids, true, false, pools, br)?;
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        let im_end_id = tok.encode("<|im_end|>", true).first().copied();
        let eot_id = tok.encode("<|endoftext|>", true).first().copied();
        let is_stop = |t: u32| t == tok.eos_token_id || im_end_id == Some(t) || eot_id == Some(t);
        let mtp_enabled = use_mtp && engine.has_mtp();

        let t_dec = Instant::now();
        let mut out = Vec::with_capacity(max_tokens);
        let mut cur = st.next_token;
        let mut emitted_bytes = 0usize;
        let mut res_slot = 0usize;

        while out.len() < max_tokens {
            if is_stop(cur) {
                break;
            }
            out.push(cur);
            let decoded = tok.decode(&out);
            if decoded.len() > emitted_bytes && !decoded[emitted_bytes..].contains('\u{FFFD}') {
                on_piece(&decoded[emitted_bytes..]);
                emitted_bytes = decoded.len();
            }
            if out.len() >= max_tokens {
                break;
            }

            if mtp_enabled && out.len() + 1 < max_tokens {
                let trunk_pos = br.tokens_committed().saturating_sub(1);
                let draft = engine.run_mtp_draft(cur, res_slot, trunk_pos, pools, br)?;
                let (k2, mut br_mid) =
                    engine.forward_k2_with_mid(cur, draft.draft_token, pools, br)?;

                if k2.target_1 == draft.draft_token {
                    if is_stop(k2.target_1) {
                        // Stop token matched draft: roll back to exact post-`cur` branch so the
                        // stop token is NOT committed before `<|im_end|>\n` (100% parity with K=1).
                        br_mid.sync_mtp_kv_len_from(br);
                        br.release(pools);
                        *br = br_mid;
                        break;
                    }
                    // Draft ACCEPTED: keep post-`[cur, target_1]` branch, emit `target_1`,
                    // and advance `cur` to exact `bonus_2` (`res_slot = 1`).
                    br_mid.release(pools);
                    out.push(k2.target_1);
                    let decoded = tok.decode(&out);
                    if decoded.len() > emitted_bytes
                        && !decoded[emitted_bytes..].contains('\u{FFFD}')
                    {
                        on_piece(&decoded[emitted_bytes..]);
                        emitted_bytes = decoded.len();
                    }
                    cur = k2.bonus_2;
                    res_slot = 1;
                } else {
                    // Draft REJECTED: O(1) zero-penalty commit of post-`cur` `br_mid`.
                    br_mid.sync_mtp_kv_len_from(br);
                    br.release(pools);
                    *br = br_mid;
                    cur = k2.target_1;
                    res_slot = 0;
                }
            } else {
                let s = engine.forward_token(cur, true, pools, br)?;
                cur = s.next_token;
                res_slot = 0;
            }
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let full = tok.decode(&out);
        if full.len() > emitted_bytes {
            on_piece(&full[emitted_bytes..]);
        }
        let end_ids = tok.encode("<|im_end|>\n", true);
        let _ = engine.prefill_tokens_batched(&end_ids, false, false, pools, br)?;

        entry.checkpoint_parked = Some(pre_parked);
        entry.checkpoint_ledger_len = Some(pre_ledger_len);
        entry.committed_tokens += ids.len() + out.len() + end_ids.len();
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
            content: full.clone(),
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
            answer: full,
            out_tokens: out.len(),
            prefill_ms,
            decode_ms,
            decode_tok_s,
        })
    }

    /// Non-destructively probe full `vocab_size` logits on the active GPU branch via an O(1) CoW fork.
    pub fn probe_logits<'c0, 'c1>(
        &mut self,
        engine: &mut ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
        probe_tok: u32,
    ) -> Result<Vec<f32>, String> {
        let active = self
            .active_name
            .clone()
            .ok_or_else(|| "no active GPU workspace".to_string())?;
        let entry = self
            .workspaces
            .get_mut(&active)
            .ok_or_else(|| format!("active workspace '{active}' missing"))?;
        let br = match &mut entry.slot {
            BranchSlot::ActiveGpu(b) => b,
            BranchSlot::ParkedDdr5(_) => return Err("active workspace not on GPU".into()),
        };
        let mut probe_br = engine.cow_fork(br, pools);
        let (_, lg_opt) =
            engine.forward_token_with_logits(probe_tok, true, true, pools, &mut probe_br)?;
        probe_br.release(pools);
        lg_opt.ok_or_else(|| "probe_logits did not return logits".to_string())
    }

    /// Resident multi-step `WASIp2`-gated interactive tool loop directly on the live GPU CoW
    /// KV+SSM branch (`V37`).
    ///
    /// - Snapshots a single pre-turn CoW checkpoint before step 0 so `rollback_workspace` reverts
    ///   the entire multi-step turn (all intermediate `<tool_response>` prefills and any `edit_file`
    ///   mutations) back to exact `0.000e0` pre-turn logits and clean files.
    /// - Streams visible prose live through [`ToolCallStreamFilter`] (`0` raw `<tool_call>` XML).
    /// - Routes each assistant step through `agent-orchestrator.wasm` (`decide_interactive`) and
    ///   prefills ONLY the delta `<tool_response>` tokens onto the live branch.
    #[allow(clippy::too_many_arguments)]
    pub fn ask_streaming_with_tools<'c0, 'c1, FP, FT>(
        &mut self,
        prompt: &str,
        engine: &mut ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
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
            engine,
            pools,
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

    /// Resident multi-step `WASIp2`-gated interactive tool loop with cooperative `cancel_flag`
    /// (`SIGINT` turn cancellation). On cancellation, restores the pre-turn CoW KV+SSM checkpoint
    /// and any workspace files modified during this turn so zero partial edits or half-turns
    /// pollute `ledger.jsonl` or GPU state.
    #[allow(clippy::too_many_arguments)]
    pub fn ask_streaming_with_tools_cancellable<'c0, 'c1, FP, FT>(
        &mut self,
        prompt: &str,
        engine: &mut ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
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
            .ok_or_else(|| "no active GPU workspace; run `open` first".to_string())?;
        let use_mtp = engine.has_mtp() && std::env::var_os("CRUCIBLE_DISABLE_MTP").is_none();

        let (ws_root, imm_paths, taint, pre_ledger_len, pre_parked) = {
            let entry = self
                .workspaces
                .get_mut(&active)
                .ok_or_else(|| format!("active workspace '{active}' missing"))?;
            let br = match &mut entry.slot {
                BranchSlot::ActiveGpu(b) => b,
                BranchSlot::ParkedDdr5(_) => return Err("active workspace not on GPU".into()),
            };
            let pre_fork = engine.cow_fork(br, pools);
            let pre_parked = engine.park_branch_to_ddr5(pre_fork, pools)?;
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
        let is_stop = |t: u32| t == tok.eos_token_id || im_end_id == Some(t) || eot_id == Some(t);
        let mtp_enabled = use_mtp && engine.has_mtp();

        let first_chunk = format!(
            "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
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
        let mut total_committed_delta = 0usize;
        let mut visible_answer = String::new();
        let mut tool_steps = 0usize;
        let mut tool_calls_executed = Vec::new();
        let mut edited_files = Vec::new();
        let mut pre_turn_file_backups: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut wasm_tool_exec_us = Vec::new();
        let mut orchestrator_latencies_us = Vec::new();
        let mut visual_frames_fed = 0usize;
        let mut visual_tokens_fed = 0usize;
        let mut pending_vision_chunks: Vec<crucible_engine::mmproj::EncodedVisionChunk> = Vec::new();
        let mut policy_denied = None;
        let mut turn_cancelled = false;
        let mut any_tool_forged = false;

        for step_idx in 1..=(max_tool_steps + 1) {
            if is_cancelled() {
                turn_cancelled = true;
                break;
            }
            let t_pf = Instant::now();
            let step_vis = std::mem::take(&mut pending_vision_chunks);
            let first_next_tok = {
                let entry = self
                    .workspaces
                    .get_mut(&active)
                    .ok_or_else(|| format!("active workspace '{active}' missing"))?;
                let br = match &mut entry.slot {
                    BranchSlot::ActiveGpu(b) => b,
                    BranchSlot::ParkedDdr5(_) => return Err("active workspace not on GPU".into()),
                };
                let (st, _) = engine.prefill_tokens_with_vision(
                    &next_prefill_ids,
                    &step_vis,
                    true,
                    false,
                    pools,
                    br,
                )?;
                total_committed_delta += next_prefill_ids.len();
                st.next_token
            };
            total_prefill_ms += t_pf.elapsed().as_secs_f64() * 1000.0;

            if is_cancelled() {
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
            let mut cur = first_next_tok;
            let mut emitted_bytes = 0usize;
            let mut res_slot = 0usize;

            {
                let entry = self
                    .workspaces
                    .get_mut(&active)
                    .ok_or_else(|| format!("active workspace '{active}' missing"))?;
                let br = match &mut entry.slot {
                    BranchSlot::ActiveGpu(b) => b,
                    BranchSlot::ParkedDdr5(_) => return Err("active workspace not on GPU".into()),
                };
                while step_out.len() < max_tokens_per_step {
                    if is_cancelled() {
                        turn_cancelled = true;
                        break;
                    }
                    if is_stop(cur) {
                        break;
                    }
                    step_out.push(cur);
                    let decoded = tok.decode(&step_out);
                    if decoded.len() > emitted_bytes
                        && !decoded[emitted_bytes..].contains('\u{FFFD}')
                    {
                        filter.push(&decoded[emitted_bytes..], &mut emit_visible);
                        emitted_bytes = decoded.len();
                    }
                    if step_out.len() >= max_tokens_per_step || is_cancelled() {
                        if is_cancelled() {
                            turn_cancelled = true;
                        }
                        break;
                    }

                    if mtp_enabled && step_out.len() + 1 < max_tokens_per_step {
                        let trunk_pos = br.rope_pos().saturating_sub(1);
                        let draft = engine.run_mtp_draft(cur, res_slot, trunk_pos, pools, br)?;
                        let (k2, mut br_mid) =
                            engine.forward_k2_with_mid(cur, draft.draft_token, pools, br)?;

                        if k2.target_1 == draft.draft_token {
                            if is_stop(k2.target_1) {
                                br_mid.sync_mtp_kv_len_from(br);
                                br.release(pools);
                                *br = br_mid;
                                break;
                            }
                            br_mid.release(pools);
                            step_out.push(k2.target_1);
                            let decoded = tok.decode(&step_out);
                            if decoded.len() > emitted_bytes
                                && !decoded[emitted_bytes..].contains('\u{FFFD}')
                            {
                                filter.push(&decoded[emitted_bytes..], &mut emit_visible);
                                emitted_bytes = decoded.len();
                            }
                            cur = k2.bonus_2;
                            res_slot = 1;
                        } else {
                            br_mid.sync_mtp_kv_len_from(br);
                            br.release(pools);
                            *br = br_mid;
                            cur = k2.target_1;
                            res_slot = 0;
                        }
                    } else {
                        let s = engine.forward_token(cur, true, pools, br)?;
                        cur = s.next_token;
                        res_slot = 0;
                    }
                }
            }
            total_decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
            if turn_cancelled {
                break;
            }
            let step_raw = tok.decode(&step_out);
            if step_raw.len() > emitted_bytes {
                filter.push(&step_raw[emitted_bytes..], &mut emit_visible);
            }
            filter.finish(&mut emit_visible);
            drop(emit_visible);

            total_out_tokens += step_out.len();
            total_committed_delta += step_out.len();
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
            let (decision, orch_us) = orchestrator.decide_interactive_with_tools(
                &step_raw,
                taint.as_str(),
                &imm_paths,
                step_idx,
                max_tool_steps,
                false,
                &shared_names,
            )?;
            orchestrator_latencies_us.push(orch_us);

            match decision {
                OrchestratorDecision::FinishSummary { .. }
                | OrchestratorDecision::ContinueWithFeedback { .. }
                | OrchestratorDecision::RequestRollbackAndRetry { .. } => {
                    break;
                }
                OrchestratorDecision::AbortBudget { .. } => {
                    if is_cancelled() {
                        turn_cancelled = true;
                        break;
                    }
                    // Safety net: model still emitted `<tool_call>` after step budget exhausted.
                    // Close the dangling `<tool_call>` with a synthetic `<tool_response>` and force
                    // one plain-text synthesis pass so stdout is never blank and ledger stays valid.
                    let synth_prefix = "Based on the workspace files, ";
                    let synth_user = "<tool_response>\n[tool limit reached; answer in plain text now]\n</tool_response>";
                    let synth_chunk = format!(
                        "<|im_end|>\n<|im_start|>user\n{synth_user}\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{synth_prefix}"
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
                    let first_synth_tok = {
                        let entry = self
                            .workspaces
                            .get_mut(&active)
                            .ok_or_else(|| format!("active workspace '{active}' missing"))?;
                        let br = match &mut entry.slot {
                            BranchSlot::ActiveGpu(b) => b,
                            BranchSlot::ParkedDdr5(_) => {
                                return Err("active workspace not on GPU".into());
                            }
                        };
                        let (st, _) = engine.prefill_tokens_batched(
                            &synth_ids, true, false, pools, br,
                        )?;
                        total_committed_delta += synth_ids.len();
                        st.next_token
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
                    let mut cur_s = first_synth_tok;
                    let mut s_emitted = 0usize;
                    {
                        let entry = self
                            .workspaces
                            .get_mut(&active)
                            .ok_or_else(|| format!("active workspace '{active}' missing"))?;
                        let br = match &mut entry.slot {
                            BranchSlot::ActiveGpu(b) => b,
                            BranchSlot::ParkedDdr5(_) => {
                                return Err("active workspace not on GPU".into());
                            }
                        };
                        while synth_out.len() < max_tokens_per_step {
                            if is_cancelled() {
                                turn_cancelled = true;
                                break;
                            }
                            if is_stop(cur_s) {
                                break;
                            }
                            synth_out.push(cur_s);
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
                            if synth_out.len() >= max_tokens_per_step {
                                break;
                            }
                            let s = engine.forward_token(cur_s, true, pools, br)?;
                            cur_s = s.next_token;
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
                    total_committed_delta += synth_out.len();
                    new_ledger.push(LedgerEntry {
                        seq: next_seq,
                        role: "assistant".into(),
                        content: format!("{synth_prefix}{}", s_raw.split("<tool_call>").next().unwrap_or("")),
                        token_count: synth_out.len(),
                    });
                    break;
                }
                OrchestratorDecision::DenyPolicy { reason, detail } => {
                    let msg = format!("{reason}: {detail}");
                    on_tool_event(&format!("denied: {msg}"));
                    policy_denied = Some(msg);
                    break;
                }
                OrchestratorDecision::ExecuteToolCalls { tool_calls, .. } => {
                    tool_steps += 1;
                    let trace = format_tool_trace(&tool_calls);
                    on_tool_event(&trace);

                    let mut raw_outputs: Vec<(String, String)> = Vec::with_capacity(tool_calls.len());
                    let mut step_encoded_frames: Vec<crucible_engine::mmproj::EncodedVisionChunk> =
                        Vec::new();
                    for tc in &tool_calls {
                        if is_cancelled() {
                            turn_cancelled = true;
                            break;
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
                        if res.forged_tool.is_some() {
                            any_tool_forged = true;
                        }
                        let mut out_text = res.output;
                        if engine.has_vision() {
                            if let Some((pw, ph, ref rgb)) = res.visual_p6 {
                                if let Ok(vis) = engine.encode_vision_ui_frame(pw, ph, rgb) {
                                    out_text.push_str(&format!(
                                        "\n[visual_self_attention: {pw}x{ph} rendered frame -> {}x{} ({} ViT tokens, {:.0}ms) attached below]",
                                        vis.width,
                                        vis.height,
                                        vis.n_tokens(),
                                        vis.encode_ms
                                    ));
                                    visual_frames_fed += 1;
                                    visual_tokens_fed += vis.n_tokens();
                                    step_encoded_frames.push(vis);
                                }
                            }
                        }
                        raw_outputs.push((res.tool_name, out_text));
                    }
                    if turn_cancelled {
                        break;
                    }

                    let refs: Vec<(&str, &str)> = raw_outputs
                        .iter()
                        .map(|(n, o)| (n.as_str(), o.as_str()))
                        .collect();
                    let (fmt, fmt_us) = orchestrator.format_tool_response(&refs, 24_576)?;
                    orchestrator_latencies_us.push(fmt_us);

                    let turn_body = if step_idx == max_tool_steps {
                        inject_step_limit_note(&fmt.chatml_turn)
                    } else {
                        fmt.chatml_turn
                    };
                    let delta_chunk = format!("<|im_end|>\n{turn_body}");
                    if step_encoded_frames.is_empty() {
                        next_prefill_ids = tok.encode(&delta_chunk, true);
                    } else if let Some(split_pos) = delta_chunk.rfind("\n</tool_response>\n") {
                        let (before, after) = delta_chunk.split_at(split_pos);
                        let mut ids = tok.encode(before, true);
                        for vis in &step_encoded_frames {
                            ids.extend_from_slice(&tok.encode("\n", true));
                            ids.push(crucible_engine::mmproj::VISION_START_TOKEN_ID);
                            ids.extend(std::iter::repeat_n(
                                crucible_engine::mmproj::IMAGE_PAD_TOKEN_ID,
                                vis.n_tokens(),
                            ));
                            ids.push(crucible_engine::mmproj::VISION_END_TOKEN_ID);
                        }
                        ids.extend_from_slice(&tok.encode(after, true));
                        next_prefill_ids = ids;
                        pending_vision_chunks = step_encoded_frames;
                    } else {
                        next_prefill_ids = tok.encode(&delta_chunk, true);
                    }
                    let norm_resp = normalize_tool_response_chatml(&turn_body);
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

        if turn_cancelled {
            // Restore any workspace files edited during this cancelled turn and roll GPU KV+SSM
            // cleanly back to `pre_parked`, leaving `ledger.jsonl` untouched at `pre_ledger_len`.
            for (rel, orig_bytes) in &pre_turn_file_backups {
                let _ = write_workspace_file_nofollow(&ws_root, rel, orig_bytes, &imm_paths);
            }
            let entry = self
                .workspaces
                .get_mut(&active)
                .ok_or_else(|| format!("active workspace '{active}' missing"))?;
            let old_slot = std::mem::replace(&mut entry.slot, BranchSlot::ParkedDdr5(pre_parked));
            if let BranchSlot::ActiveGpu(mut dirty_br) = old_slot {
                dirty_br.release(pools);
            }
            let restored_br = match &entry.slot {
                BranchSlot::ParkedDdr5(p) => engine.wake_branch_from_ddr5(p, pools)?,
                BranchSlot::ActiveGpu(_) => unreachable!(),
            };
            entry.slot = BranchSlot::ActiveGpu(restored_br);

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
                visual_frames_fed,
                visual_tokens_fed,
                policy_denied,
                cancelled: true,
            });
        }

        // Commit final `<|im_end|>\n`, store single pre-turn checkpoint, and flush ledger.
        let end_ids = tok.encode("<|im_end|>\n", true);
        {
            let entry = self
                .workspaces
                .get_mut(&active)
                .ok_or_else(|| format!("active workspace '{active}' missing"))?;
            let br = match &mut entry.slot {
                BranchSlot::ActiveGpu(b) => b,
                BranchSlot::ParkedDdr5(_) => return Err("active workspace not on GPU".into()),
            };
            let _ = engine.prefill_tokens_batched(&end_ids, false, false, pools, br)?;
            entry.checkpoint_parked = Some(pre_parked);
            entry.checkpoint_ledger_len = Some(pre_ledger_len);
            entry.committed_tokens += total_committed_delta + end_ids.len();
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
            visual_frames_fed,
            visual_tokens_fed,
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

    /// In-place `/clear` & `/reset`: releases old GPU KV+SSM slabs (`0` leaks) and rebuilds
    /// `[seq=0 (fresh_sys_prompt), seq=1 (fresh_repo_context)]` WITHOUT dropping `/fork` git
    /// worktrees, `parent_root`, `baseline_snapshot`, `immutable_rel_paths`, or `taint`.
    #[allow(clippy::too_many_arguments)]
    pub fn reset_workspace_context<'c0, 'c1>(
        &mut self,
        name: &str,
        fresh_sys_prompt: &str,
        fresh_repo_context: &str,
        engine: &mut ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
        tok: &QwenBpeTokenizer,
    ) -> Result<(usize, usize, f64), String> {
        if !self.workspaces.contains_key(name) {
            return Err(format!("workspace '{name}' not found"));
        }
        if self.active_name.as_deref() != Some(name) {
            let _ = self.park_active_to_ddr5(engine, pools)?;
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
            let old_slot = std::mem::replace(
                &mut entry.slot,
                BranchSlot::ParkedDdr5(empty_parked_placeholder()),
            );
            if let BranchSlot::ActiveGpu(mut old_br) = old_slot {
                old_br.release(pools);
            }
            (before, entry.ledger_path.clone())
        };

        let mut br = engine.cow_new_branch(pools)?;
        let t0 = Instant::now();
        if let Err(e) = engine.prefill_tokens_batched(&ids, false, false, pools, &mut br) {
            br.release(pools);
            return Err(e);
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let after_tokens = ids.len();

        let serialized = serialize_ledger_jsonl(&new_ledger);
        let tmp_path = ledger_path.with_extension("jsonl.tmp");
        if let Err(e) = fs::write(&tmp_path, &serialized) {
            br.release(pools);
            return Err(format!("write {}: {e}", tmp_path.display()));
        }
        if let Err(e) = fs::rename(&tmp_path, &ledger_path) {
            br.release(pools);
            return Err(format!("rename {}: {e}", ledger_path.display()));
        }

        if let Some(entry) = self.workspaces.get_mut(name) {
            entry.slot = BranchSlot::ActiveGpu(br);
            entry.checkpoint_parked = None;
            entry.checkpoint_ledger_len = None;
            entry.poisoned = false;
            entry.committed_tokens = after_tokens;
            entry.ledger_entries = new_ledger;
        } else {
            br.release(pools);
        }
        self.active_name = Some(name.to_string());
        Ok((before_tokens, after_tokens, prefill_ms))
    }

    /// In-place `/compact [keep_recent_tool_steps]`: folds bulky older `<tool_response>` entries
    /// while preserving live `WASIp2` tools in `seq=0`, fresh repo context in `seq=1`, human user
    /// turns, final assistant syntheses, and `/fork` git worktrees with `0` leaked GPU slabs.
    #[allow(clippy::too_many_arguments)]
    pub fn compact_workspace_context<'c0, 'c1>(
        &mut self,
        name: &str,
        fresh_sys_prompt: &str,
        fresh_repo_context: &str,
        keep_recent_tool_steps: usize,
        wasm_tools_preserved: usize,
        engine: &mut ServerEngine<'c0, 'c1>,
        pools: &mut ServerPools<'c0, 'c1>,
        tok: &QwenBpeTokenizer,
    ) -> Result<CompactMetrics, String> {
        if !self.workspaces.contains_key(name) {
            return Err(format!("workspace '{name}' not found"));
        }
        if self.active_name.as_deref() != Some(name) {
            let _ = self.park_active_to_ddr5(engine, pools)?;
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
            let old_slot = std::mem::replace(
                &mut entry.slot,
                BranchSlot::ParkedDdr5(empty_parked_placeholder()),
            );
            if let BranchSlot::ActiveGpu(mut old_br) = old_slot {
                old_br.release(pools);
            }
            (before_tok, before_ent, compacted, folded, entry.ledger_path.clone())
        };

        let prompt = render_ledger_prompt(&compacted);
        let ids = tok.encode(&prompt, true);
        let mut br = engine.cow_new_branch(pools)?;
        let t0 = Instant::now();
        if let Err(e) = engine.prefill_tokens_batched(&ids, false, false, pools, &mut br) {
            br.release(pools);
            return Err(e);
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let after_tokens = ids.len();
        let after_entries = compacted.len();

        let serialized = serialize_ledger_jsonl(&compacted);
        let tmp_path = ledger_path.with_extension("jsonl.tmp");
        if let Err(e) = fs::write(&tmp_path, &serialized) {
            br.release(pools);
            return Err(format!("write {}: {e}", tmp_path.display()));
        }
        if let Err(e) = fs::rename(&tmp_path, &ledger_path) {
            br.release(pools);
            return Err(format!("rename {}: {e}", ledger_path.display()));
        }

        if let Some(entry) = self.workspaces.get_mut(name) {
            entry.slot = BranchSlot::ActiveGpu(br);
            entry.checkpoint_parked = None;
            entry.checkpoint_ledger_len = None;
            entry.poisoned = false;
            entry.committed_tokens = after_tokens;
            entry.ledger_entries = compacted;
        } else {
            br.release(pools);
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
                    BranchSlot::ActiveGpu(_) => (
                        "GPU (active)".to_string(),
                        active_gpu_branch_mem_mib(w.committed_tokens),
                    ),
                    BranchSlot::ParkedDdr5(p) => (
                        "DDR5 (parked)".to_string(),
                        (p.approx_ddr5_bytes() as f64) / (1024.0 * 1024.0),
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
    use crate::sandbox_exec::default_immutable_rel_paths;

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

    #[test]
    fn diff_promote_taint_block_rollback_and_autosave_manifest_roundtrip() {
        let base = std::env::temp_dir().join(format!("crucible-v25-mux-ux-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let parent_dir = base.join("parent");
        let child_dir = base.join("child");
        fs::create_dir_all(parent_dir.join("src")).unwrap();
        fs::write(parent_dir.join("Cargo.toml"), "[package]\nname=\"t\"\n").unwrap();
        fs::write(parent_dir.join("src/lib.rs"), "pub fn f() -> i32 { 1 }\n").unwrap();

        let snap = WorkspaceSnapshot::capture(&parent_dir).unwrap();
        snap.materialize_into(&child_dir).unwrap();
        // Modify src/lib.rs and add src/extra.rs in child
        fs::write(child_dir.join("src/lib.rs"), "pub fn f() -> i32 { 42 }\n").unwrap();
        fs::write(child_dir.join("src/extra.rs"), "pub fn g() -> i32 { 7 }\n").unwrap();

        // 1. Unified diff captures modified + added files accurately
        let diff = compute_workspace_diff(&snap, &child_dir).unwrap();
        assert_eq!(diff.modified_files, vec!["src/lib.rs"]);
        assert_eq!(diff.added_files, vec!["src/extra.rs"]);
        assert!(diff.unified_diff.contains("-pub fn f() -> i32 { 1 }"));
        assert!(diff.unified_diff.contains("+pub fn f() -> i32 { 42 }"));

        // 2. UntrustedExternal workspace refuses promotion with TaintEscalationDenied
        let imm = default_immutable_rel_paths();
        let err = apply_promoted_changes(
            "ws/untrusted@exp",
            WorkspaceTaint::UntrustedExternal,
            &snap,
            &child_dir,
            &parent_dir,
            &imm,
        )
        .unwrap_err();
        assert!(err.contains("TaintEscalationDenied"), "got: {err}");
        assert_eq!(
            fs::read_to_string(parent_dir.join("src/lib.rs")).unwrap(),
            "pub fn f() -> i32 { 1 }\n"
        );

        // 3. Clean promotion copies edits cleanly to parent_dir
        let prom = apply_promoted_changes(
            "ws/clean@exp",
            WorkspaceTaint::Clean,
            &snap,
            &child_dir,
            &parent_dir,
            &imm,
        )
        .unwrap();
        assert_eq!(prom.files_promoted.len(), 2);
        assert_eq!(
            fs::read_to_string(parent_dir.join("src/lib.rs")).unwrap(),
            "pub fn f() -> i32 { 42 }\n"
        );
        assert_eq!(
            fs::read_to_string(parent_dir.join("src/extra.rs")).unwrap(),
            "pub fn g() -> i32 { 7 }\n"
        );

        // 4. Rollback restores child_dir back to baseline (removes src/extra.rs, restores src/lib.rs)
        snap.restore_to(&child_dir).unwrap();
        let after_rb = compute_workspace_diff(&snap, &child_dir).unwrap();
        assert!(after_rb.is_clean(), "expected clean after rollback: {after_rb:?}");
        assert!(!child_dir.join("src/extra.rs").exists());

        // 5. Auto-save manifest roundtrip (including optional git_worktree persistence)
        let auto_dir = base.join("autosave");
        let wt_meta = GitWorktreeMeta {
            parent_repo: parent_dir.clone(),
            worktree_dir: child_dir.clone(),
            branch_name: "crucible/orient-opt".into(),
            base_head_sha: "0123456789abcdef0123456789abcdef01234567".into(),
            trusted_git_dir: parent_dir.join(".git/worktrees/orient-opt"),
            parent_dirty_files: vec!["README.md".into()],
            promoted_commit_sha: None,
            poisoned: false,
        };
        let meta = vec![AutoSaveWorkspaceMeta {
            name: "ws/alpha".into(),
            subdir: "ws_alpha".into(),
            workspace_root: parent_dir.clone(),
            parent_root: None,
            taint: WorkspaceTaint::Clean,
            immutable_rel_paths: imm,
            was_active: true,
            git_worktree: Some(wt_meta),
        }];
        write_auto_save_manifest(&auto_dir, "cpu", &meta).unwrap();
        let (backend, loaded) = read_auto_save_manifest(&auto_dir).unwrap().unwrap();
        assert_eq!(backend, "cpu");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].name, "ws/alpha");
        assert!(loaded[0].was_active);
        let rt_wt = loaded[0].git_worktree.as_ref().expect("git_worktree preserved");
        assert_eq!(rt_wt.branch_name, "crucible/orient-opt");
        assert_eq!(rt_wt.worktree_dir, child_dir);
        assert_eq!(rt_wt.parent_dirty_files, vec!["README.md"]);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn heal_dangling_tool_call_ledger_recovers_aborted_turn_and_preserves_clean_ledger() {
        let clean = vec![
            LedgerEntry { seq: 0, role: "system".into(), content: "sys".into(), token_count: 10 },
            LedgerEntry { seq: 1, role: "user".into(), content: "ctx".into(), token_count: 20 },
            LedgerEntry { seq: 2, role: "user".into(), content: "hi".into(), token_count: 2 },
            LedgerEntry { seq: 3, role: "assistant".into(), content: "hello".into(), token_count: 2 },
        ];
        let (healed_clean, removed_clean) = heal_dangling_tool_call_ledger(&clean);
        assert_eq!(removed_clean, 0);
        assert_eq!(healed_clean.len(), 4);

        // Simulate fieldsmith seq=0..19 ending on dangling `<tool_call>` with no `<tool_response>`
        let mut broken = clean.clone();
        broken.push(LedgerEntry {
            seq: 4,
            role: "user".into(),
            content: "what is the next priority?".into(),
            token_count: 6,
        });
        broken.push(LedgerEntry {
            seq: 5,
            role: "assistant".into(),
            content: "<tool_call><function=read_file><parameter=path>VISION.md</parameter></function></tool_call>".into(),
            token_count: 15,
        });
        broken.push(LedgerEntry {
            seq: 6,
            role: "user".into(),
            content: "<tool_response>\n[read_file]\n...\n</tool_response>".into(),
            token_count: 40,
        });
        broken.push(LedgerEntry {
            seq: 7,
            role: "assistant".into(),
            content: "<tool_call><function=read_file><parameter=path>VISION.md</parameter></function></tool_call>".into(),
            token_count: 15,
        });

        let (healed, removed) = heal_dangling_tool_call_ledger(&broken);
        assert_eq!(removed, 4);
        assert_eq!(healed.len(), 4);
        assert_eq!(healed.last().unwrap().content, "hello");
        assert!(!healed.iter().any(|e| e.content.contains("<tool_call>")));
    }
}
