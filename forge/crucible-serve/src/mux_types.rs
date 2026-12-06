//! Shared Workspace Types, Unified Diff, Promotion, Ledger JSONL, and Auto-Save Manifest
//! Helpers for [`crate::workspace_mux::WorkspaceManager`] and [`crate::cpu_mux::CpuWorkspaceManager`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crucible_runtime::sha256::{digest_to_hex, sha256_bytes};
use serde_json::{json, Value};

use crate::git_worktree::GitWorktreeMeta;
use crate::sandbox_exec::{is_immutable_rel_path, WorkspaceSnapshot};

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

pub fn read_auto_save_manifest(
    dir: &Path,
) -> Result<Option<(String, Vec<AutoSaveWorkspaceMeta>)>, String> {
    let mp = dir.join("manifest.json");
    if !mp.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&mp).map_err(|e| format!("read {}: {e}", mp.display()))?;
    let v: Value = serde_json::from_str(&raw).map_err(|e| format!("parse manifest.json: {e}"))?;
    let schema = v.get("schema_version").and_then(Value::as_str).unwrap_or("");
    if schema != AUTO_SAVE_SCHEMA_VERSION {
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
