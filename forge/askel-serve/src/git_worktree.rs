//! Pure-`std` hardened transactional `git worktree` backend for `crucible-mux` (`V28`/`V30`).
//!
//! Zero external git crates: invokes `/usr/bin/git` (or `git` on `PATH=/usr/bin:/bin`) exclusively
//! through a single hardened runner (`run_git_raw`):
//! - `env_clear()` + minimal safe environment (`PATH=/usr/bin:/bin`, `HOME=/nonexistent`,
//!   `GIT_CONFIG_NOSYSTEM=1`, `GIT_CONFIG_GLOBAL=/dev/null`, `GIT_TERMINAL_PROMPT=0`) so no
//!   inherited `GIT_DIR`, `GIT_WORK_TREE`, `GIT_CONFIG_*`, or `GIT_SSH_COMMAND` can poison host git.
//! - Mandatory safe `-c` overrides disabling hooks, fsmonitor, external diff, SSH commands, `ext::`,
//!   credential helpers, LFS filters, and autocrlf on every invocation.
//! - Hard wall-clock timeout (`30 s` default, `child.kill()` on expiry) and `2 MiB` stdout/stderr cap.
//! - Strict `GitWorktreeMeta::verify_integrity` checking `.git` file type (`O_NOFOLLOW`, regular file,
//!   not symlink/dir), `gitdir:` canonical target identity, and `rev-parse --git-dir`/`--git-common-dir`
//!   before every diff, rollback, and promote.

use std::fs;
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use askel_runtime::sha256::{digest_to_hex, sha256_bytes};

use crate::sandbox_exec::{is_always_immutable_rel_path, is_immutable_rel_path};
use crate::workspace_mux::{WorkspaceDiff, WorkspaceTaint};

/// Platform `O_NOFOLLOW` / `FILE_FLAG_OPEN_REPARSE_POINT` flag.
#[cfg(target_os = "linux")]
const O_NOFOLLOW_OS: i32 = 0x20000;
#[cfg(all(unix, not(target_os = "linux")))]
const O_NOFOLLOW_OS: i32 = 0x0100;
#[cfg(windows)]
const O_NOFOLLOW_OS: u32 = 0x0020_0000;

/// Default hard timeout for any host `git` invocation (`30 s`).
pub const GIT_DEFAULT_TIMEOUT_SECS: u64 = 30;

/// Maximum bytes captured from a single host `git` stdout or stderr stream (`2 MiB`).
pub const MAX_GIT_OUTPUT_BYTES: usize = 2 * 1024 * 1024;

/// Mandatory `-c` config overrides applied to every host `git` invocation so untrusted repo
/// config cannot execute hooks, fsmonitor daemons, external diff drivers, or SSH commands.
const HARDENED_GIT_CONFIG_ARGS: &[&str] = &[
    "-c", "core.hooksPath=/dev/null",
    "-c", "core.fsmonitor=false",
    "-c", "diff.external=",
    "-c", "core.sshCommand=/bin/false",
    "-c", "protocol.ext.allow=never",
    "-c", "credential.helper=",
    "-c", "filter.lfs.smudge=",
    "-c", "filter.lfs.clean=",
    "-c", "core.autocrlf=false",
];

/// Metadata tracking a live `git worktree` forked from a parent repository.
#[derive(Debug, Clone)]
pub struct GitWorktreeMeta {
    pub parent_repo: PathBuf,
    pub worktree_dir: PathBuf,
    pub branch_name: String,
    pub base_head_sha: String,
    pub trusted_git_dir: PathBuf,
    pub parent_dirty_files: Vec<String>,
    pub promoted_commit_sha: Option<String>,
    pub poisoned: bool,
}

impl GitWorktreeMeta {
    /// Fail-closed metadata identity check executed before every diff, rollback, and promote.
    ///
    /// Confirms:
    /// 1. The worktree is not marked poisoned from a prior failed rollback or tamper event.
    /// 2. `<worktree>/.git` exists and is a regular file (NOT a symlink, NOT a directory).
    /// 3. `<worktree>/.git` (`O_NOFOLLOW`) contains a `gitdir:` pointer whose canonical path
    ///    matches `self.trusted_git_dir` inside `<parent_repo>/.git`.
    /// 4. Hardened `git rev-parse --git-dir` and `--git-common-dir` resolve canonically to
    ///    `self.trusted_git_dir` and `<parent_repo>/.git` respectively.
    pub fn verify_integrity(&self) -> Result<(), String> {
        if self.poisoned {
            return Err(format!(
                "WorktreeMetadataTampered: worktree '{}' is marked poisoned after a prior failure",
                self.worktree_dir.display()
            ));
        }

        let dot_git = self.worktree_dir.join(".git");
        let meta = fs::symlink_metadata(&dot_git).map_err(|e| {
            format!(
                "WorktreeMetadataTampered: missing or unreadable '{}': {e}",
                dot_git.display()
            )
        })?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "WorktreeMetadataTampered: '{}' is a symlink (expected regular gitdir pointer file)",
                dot_git.display()
            ));
        }
        if meta.is_dir() || !meta.is_file() {
            return Err(format!(
                "WorktreeMetadataTampered: '{}' is not a regular file (is_dir={})",
                dot_git.display(),
                meta.is_dir()
            ));
        }

        let mut f = fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_OS)
            .open(&dot_git)
            .map_err(|e| {
                format!(
                    "WorktreeMetadataTampered: O_NOFOLLOW open '{}' failed: {e}",
                    dot_git.display()
                )
            })?;
        let mut raw = String::new();
        f.read_to_string(&mut raw).map_err(|e| {
            format!(
                "WorktreeMetadataTampered: read '{}' failed: {e}",
                dot_git.display()
            )
        })?;
        let first_line = raw.lines().next().unwrap_or("").trim();
        let target_raw = first_line.strip_prefix("gitdir:").map(str::trim).ok_or_else(|| {
            format!(
                "WorktreeMetadataTampered: '{}' missing 'gitdir:' prefix",
                dot_git.display()
            )
        })?;
        if target_raw.is_empty() {
            return Err(format!(
                "WorktreeMetadataTampered: '{}' has empty gitdir target",
                dot_git.display()
            ));
        }

        let target_path = if Path::new(target_raw).is_absolute() {
            PathBuf::from(target_raw)
        } else {
            self.worktree_dir.join(target_raw)
        };
        let target_canon = fs::canonicalize(&target_path).map_err(|e| {
            format!(
                "WorktreeMetadataTampered: cannot canonicalize gitdir target '{}': {e}",
                target_path.display()
            )
        })?;
        let trusted_canon = fs::canonicalize(&self.trusted_git_dir)
            .unwrap_or_else(|_| self.trusted_git_dir.clone());
        if target_canon != trusted_canon {
            return Err(format!(
                "WorktreeMetadataTampered: gitdir '{}' != trusted '{}'",
                target_canon.display(),
                trusted_canon.display()
            ));
        }

        let parent_git_canon = fs::canonicalize(self.parent_repo.join(".git")).map_err(|e| {
            format!(
                "WorktreeMetadataTampered: parent .git '{}' missing: {e}",
                self.parent_repo.join(".git").display()
            )
        })?;
        if !target_canon.starts_with(&parent_git_canon) {
            return Err(format!(
                "WorktreeMetadataTampered: gitdir '{}' escapes parent .git '{}'",
                target_canon.display(),
                parent_git_canon.display()
            ));
        }

        let rev_git_dir_raw = run_git(&self.worktree_dir, &["rev-parse", "--git-dir"])
            .map_err(|e| format!("WorktreeMetadataTampered: rev-parse --git-dir failed: {e}"))?;
        let rev_git_dir = resolve_git_rel(&self.worktree_dir, rev_git_dir_raw.trim())?;
        if rev_git_dir != trusted_canon {
            return Err(format!(
                "WorktreeMetadataTampered: rev-parse --git-dir '{}' != trusted '{}'",
                rev_git_dir.display(),
                trusted_canon.display()
            ));
        }

        let rev_common_raw = run_git(&self.worktree_dir, &["rev-parse", "--git-common-dir"])
            .map_err(|e| {
                format!("WorktreeMetadataTampered: rev-parse --git-common-dir failed: {e}")
            })?;
        let rev_common = resolve_git_rel(&self.worktree_dir, rev_common_raw.trim())?;
        if rev_common != parent_git_canon {
            return Err(format!(
                "WorktreeMetadataTampered: rev-parse --git-common-dir '{}' != parent '{}'",
                rev_common.display(),
                parent_git_canon.display()
            ));
        }

        Ok(())
    }
}

/// Receipt returned when promoting verified changes onto a reviewable Git branch inside a worktree.
#[derive(Debug, Clone)]
pub struct GitPromoteResult {
    pub branch_name: String,
    pub commit_sha: String,
    pub files_promoted: Vec<String>,
    pub diff_sha256: String,
}

fn resolve_git_rel(base: &Path, raw: &str) -> Result<PathBuf, String> {
    let p = if Path::new(raw).is_absolute() {
        PathBuf::from(raw)
    } else {
        base.join(raw)
    };
    fs::canonicalize(&p).map_err(|e| {
        format!(
            "WorktreeMetadataTampered: cannot canonicalize '{}': {e}",
            p.display()
        )
    })
}

fn read_capped_git<R: Read>(mut r: R, cap: usize) -> (Vec<u8>, bool) {
    let mut buf = Vec::with_capacity(cap.min(8192));
    let mut tmp = [0u8; 4096];
    let mut truncated = false;
    loop {
        match r.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                if buf.len() < cap {
                    let take = n.min(cap - buf.len());
                    buf.extend_from_slice(&tmp[..take]);
                    if take < n {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
            Err(_) => break,
        }
    }
    (buf, truncated)
}

struct GitRunOutput {
    success: bool,
    exit_code: Option<i32>,
    timed_out: bool,
    stdout: String,
    stderr: String,
}

/// Single hardened host `git` runner used by ALL functions in this module.
fn run_git_raw(dir: &Path, args: &[&str], timeout_secs: u64) -> Result<GitRunOutput, String> {
    let git_bin = if Path::new("/usr/bin/git").exists() {
        "/usr/bin/git"
    } else {
        "git"
    };
    let mut cmd = Command::new(git_bin);
    cmd.env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", "/nonexistent")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_TERMINAL_PROMPT", "0")
        .args(HARDENED_GIT_CONFIG_ARGS)
        .arg("-C")
        .arg(dir)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let t0 = Instant::now();
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("spawn hardened git {:?} in {}: {e}", args, dir.display()))?;

    let stdout_pipe = child.stdout.take().ok_or("missing git stdout pipe")?;
    let stderr_pipe = child.stderr.take().ok_or("missing git stderr pipe")?;
    let t_out = std::thread::spawn(move || read_capped_git(stdout_pipe, MAX_GIT_OUTPUT_BYTES));
    let t_err = std::thread::spawn(move || read_capped_git(stderr_pipe, MAX_GIT_OUTPUT_BYTES));

    let deadline = Duration::from_secs(timeout_secs.max(1));
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if t0.elapsed() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    break child
                        .wait()
                        .map_err(|e| format!("wait after git timeout kill: {e}"))?;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(format!("try_wait hardened git: {e}")),
        }
    };

    let (out_bytes, out_trunc) = t_out.join().unwrap_or_default();
    let (err_bytes, _) = t_err.join().unwrap_or_default();
    let mut stdout = String::from_utf8_lossy(&out_bytes).to_string();
    if out_trunc {
        stdout.push_str("\n[git output truncated at 2 MiB cap]\n");
    }
    let stderr = String::from_utf8_lossy(&err_bytes).to_string();
    Ok(GitRunOutput {
        success: !timed_out && status.success(),
        exit_code: if timed_out { Some(124) } else { status.code() },
        timed_out,
        stdout,
        stderr,
    })
}

fn run_git(dir: &Path, args: &[&str]) -> Result<String, String> {
    let out = run_git_raw(dir, args, GIT_DEFAULT_TIMEOUT_SECS)?;
    if out.timed_out {
        return Err(format!(
            "git {} timed out after {GIT_DEFAULT_TIMEOUT_SECS}s",
            args.join(" ")
        ));
    }
    if !out.success {
        let stderr = out.stderr.trim().to_string();
        let stdout = out.stdout.trim().to_string();
        let detail = if !stderr.is_empty() { stderr } else { stdout };
        return Err(format!(
            "git {} failed (exit={:?}): {detail}",
            args.join(" "),
            out.exit_code
        ));
    }
    Ok(out.stdout)
}

fn run_git_status_ok(dir: &Path, args: &[&str]) -> bool {
    run_git_raw(dir, args, GIT_DEFAULT_TIMEOUT_SECS)
        .map(|o| o.success)
        .unwrap_or(false)
}

/// Returns `true` when `dir` exists and lies inside a valid Git working tree.
pub fn is_git_repo(dir: &Path) -> bool {
    if !dir.exists() {
        return false;
    }
    match run_git_raw(
        dir,
        &["rev-parse", "--is-inside-work-tree"],
        GIT_DEFAULT_TIMEOUT_SECS,
    ) {
        Ok(out) if out.success => out.stdout.trim() == "true",
        _ => false,
    }
}

/// Resolve the canonical top-level repository root containing `dir`.
pub fn git_repo_root(dir: &Path) -> Result<PathBuf, String> {
    let raw = run_git(dir, &["rev-parse", "--show-toplevel"])?;
    let p = PathBuf::from(raw.trim());
    fs::canonicalize(&p).or(Ok(p))
}

/// Read the current `HEAD` commit SHA (40-char hex) for `dir`.
pub fn git_head_sha(dir: &Path) -> Result<String, String> {
    Ok(run_git(dir, &["rev-parse", "HEAD"])?.trim().to_string())
}

/// Read the current checked-out branch name (or `"HEAD"` when detached).
pub fn git_current_branch(dir: &Path) -> Result<String, String> {
    Ok(run_git(dir, &["rev-parse", "--abbrev-ref", "HEAD"])?
        .trim()
        .to_string())
}

/// List staged, unstaged, and untracked non-ignored files in `dir` via porcelain status.
pub fn git_dirty_files(dir: &Path) -> Result<Vec<String>, String> {
    let porcelain = run_git(dir, &["status", "--porcelain=v1", "-uall"])?;
    let mut dirty = Vec::new();
    for line in porcelain.lines() {
        if line.len() < 4 {
            continue;
        }
        let raw_path = line[3..].trim();
        let rel = if let Some((_, rhs)) = raw_path.split_once(" -> ") {
            rhs.trim_matches('"').to_string()
        } else {
            raw_path.trim_matches('"').to_string()
        };
        if !rel.is_empty() && !dirty.contains(&rel) {
            dirty.push(rel);
        }
    }
    Ok(dirty)
}

/// Format a branch label into a safe Git branch name (`askel/<label>`).
pub fn format_worktree_branch_name(label: &str) -> String {
    let cleaned: String = label
        .trim()
        .trim_start_matches("askel/")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches(|c| c == '/' || c == '.' || c == '-');
    let suffix = if trimmed.is_empty() { "branch" } else { trimmed };
    format!("askel/{suffix}")
}

fn git_branch_exists(repo_root: &Path, branch: &str) -> bool {
    let ref_name = format!("refs/heads/{branch}");
    run_git_status_ok(repo_root, &["show-ref", "--verify", "--quiet", &ref_name])
}

/// Create an isolated `git worktree` on a new branch `<branch_name>` anchored at committed `HEAD`,
/// respecting `.gitignore` and leaving `parent_repo`'s working tree untouched.
///
/// Records `trusted_git_dir` (canonical `<parent>/.git/worktrees/<name>`) for subsequent
/// [`GitWorktreeMeta::verify_integrity`] checks and `parent_dirty_files` (staged, unstaged, and
/// untracked non-ignored files present in `parent_repo` at fork time) so the `HEAD`-fork contract
/// is explicit.
pub fn create_worktree_fork(
    parent_repo: &Path,
    branch_name: &str,
    worktree_dir: &Path,
) -> Result<GitWorktreeMeta, String> {
    let repo_root = git_repo_root(parent_repo)?;
    let base_head_sha = git_head_sha(&repo_root)?;
    let parent_dirty_files = git_dirty_files(&repo_root).unwrap_or_default();
    let _ = run_git(&repo_root, &["worktree", "prune"]);

    if worktree_dir.exists() {
        let _ = remove_worktree(&repo_root, worktree_dir, None, false);
        if worktree_dir.exists() {
            fs::remove_dir_all(worktree_dir)
                .map_err(|e| format!("remove stale {}: {e}", worktree_dir.display()))?;
        }
    }
    if let Some(parent) = worktree_dir.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }

    let mut chosen_branch = branch_name.to_string();
    if git_branch_exists(&repo_root, &chosen_branch) {
        let mut suffix = 2usize;
        while git_branch_exists(&repo_root, &format!("{branch_name}-{suffix}")) {
            suffix += 1;
        }
        chosen_branch = format!("{branch_name}-{suffix}");
    }

    let wt_str = worktree_dir.to_string_lossy().to_string();
    run_git(
        &repo_root,
        &["worktree", "add", "-b", &chosen_branch, &wt_str, "HEAD"],
    )?;

    let wt_canon = fs::canonicalize(worktree_dir).unwrap_or_else(|_| worktree_dir.to_path_buf());
    let git_dir_raw = run_git(&wt_canon, &["rev-parse", "--git-dir"])?;
    let trusted_git_dir = resolve_git_rel(&wt_canon, git_dir_raw.trim())?;

    let meta = GitWorktreeMeta {
        parent_repo: repo_root,
        worktree_dir: wt_canon,
        branch_name: chosen_branch,
        base_head_sha,
        trusted_git_dir,
        parent_dirty_files,
        promoted_commit_sha: None,
        poisoned: false,
    };
    meta.verify_integrity()?;
    Ok(meta)
}

/// Compute a clean Git diff after verifying worktree metadata integrity (`verify_integrity`).
pub fn git_worktree_diff_verified(meta: &GitWorktreeMeta) -> Result<WorkspaceDiff, String> {
    meta.verify_integrity()?;
    git_worktree_diff(&meta.worktree_dir)
}

/// Compute a clean Git diff (`git status --porcelain` + `git diff HEAD` + untracked non-ignored files)
/// inside `worktree_dir`, respecting `.gitignore`.
pub fn git_worktree_diff(worktree_dir: &Path) -> Result<WorkspaceDiff, String> {
    let porcelain = run_git(worktree_dir, &["status", "--porcelain=v1", "-uall"])?;
    let mut modified_files = Vec::new();
    let mut added_files = Vec::new();
    let mut deleted_files = Vec::new();

    for line in porcelain.lines() {
        if line.len() < 4 {
            continue;
        }
        let code = &line[0..2];
        let raw_path = line[3..].trim();
        let rel = if let Some((_, rhs)) = raw_path.split_once(" -> ") {
            rhs.trim_matches('"').to_string()
        } else {
            raw_path.trim_matches('"').to_string()
        };
        if code == "??" {
            added_files.push(rel);
        } else if code.contains('D') {
            deleted_files.push(rel);
        } else if code.contains('A') {
            added_files.push(rel);
        } else {
            modified_files.push(rel);
        }
    }

    let mut unified_diff = run_git(
        worktree_dir,
        &["diff", "--no-ext-diff", "--no-textconv", "HEAD"],
    )?;
    for rel in &added_files {
        let full = worktree_dir.join(rel);
        if full.is_file() {
            // Only synthesize diff hunk for untracked files (staged files already appear in `git diff HEAD`)
            let is_tracked = run_git_status_ok(worktree_dir, &["ls-files", "--error-unmatch", rel]);
            if !is_tracked {
                let bytes = fs::read(&full).unwrap_or_default();
                let text = String::from_utf8_lossy(&bytes);
                unified_diff.push_str(&format!("--- /dev/null\n+++ b/{rel}\n"));
                for l in text.lines() {
                    unified_diff.push('+');
                    unified_diff.push_str(l);
                    unified_diff.push('\n');
                }
            }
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

/// Transactionally roll back a verified `git worktree` (refuses tampered/poisoned worktrees).
pub fn git_worktree_rollback_verified(meta: &GitWorktreeMeta) -> Result<(), String> {
    meta.verify_integrity()?;
    git_worktree_rollback(&meta.worktree_dir)
}

/// Cleanly roll back modified tracked files (`git checkout -- .`) and remove untracked non-ignored
/// files (`git clean -fd -e target/`) inside `worktree_dir`, preserving `target/`.
pub fn git_worktree_rollback(worktree_dir: &Path) -> Result<(), String> {
    run_git(worktree_dir, &["reset", "--mixed", "HEAD"])?;
    run_git(worktree_dir, &["checkout", "--", "."])?;
    run_git(worktree_dir, &["clean", "-fd", "-e", "target/"])?;
    Ok(())
}

/// Stage verified edits inside a verified `git worktree` and commit them onto `meta.branch_name`.
/// Fails closed if `meta.verify_integrity()` fails, if `taint == UntrustedExternal`, or if any
/// touched path is immutable (including `.git`/`.cargo`).
pub fn promote_to_git_branch_verified(
    workspace_name: &str,
    taint: WorkspaceTaint,
    meta: &GitWorktreeMeta,
    immutable_rel_paths: &[String],
    commit_msg: &str,
) -> Result<GitPromoteResult, String> {
    meta.verify_integrity()?;
    promote_to_git_branch(
        workspace_name,
        taint,
        &meta.worktree_dir,
        &meta.branch_name,
        immutable_rel_paths,
        commit_msg,
    )
}

/// Stage verified edits inside `worktree_dir` and commit them onto `branch_name` without touching
/// the parent repository's checkout or uncommitted files.
/// Refuses `UntrustedExternal` workspaces (`TaintEscalationDenied`) and immutable verifier paths
/// (`ImmutablePathDenied`).
pub fn promote_to_git_branch(
    workspace_name: &str,
    taint: WorkspaceTaint,
    worktree_dir: &Path,
    branch_name: &str,
    immutable_rel_paths: &[String],
    commit_msg: &str,
) -> Result<GitPromoteResult, String> {
    if taint == WorkspaceTaint::UntrustedExternal {
        return Err(format!(
            "TaintEscalationDenied: cannot promote UntrustedExternal workspace '{workspace_name}' to git branch '{branch_name}'"
        ));
    }

    let diff = git_worktree_diff(worktree_dir)?;
    let mut touched = Vec::new();
    touched.extend(diff.modified_files.iter().cloned());
    touched.extend(diff.added_files.iter().cloned());
    touched.extend(diff.deleted_files.iter().cloned());
    for rel in &touched {
        if is_always_immutable_rel_path(rel) || is_immutable_rel_path(rel, immutable_rel_paths) {
            return Err(format!(
                "ImmutablePathDenied: refusing to promote change to immutable path '{rel}'"
            ));
        }
    }

    if touched.is_empty() {
        let sha = git_head_sha(worktree_dir)?;
        return Ok(GitPromoteResult {
            branch_name: branch_name.to_string(),
            commit_sha: sha,
            files_promoted: Vec::new(),
            diff_sha256: diff.diff_sha256,
        });
    }

    run_git(worktree_dir, &["add", "-A"])?;
    let has_user_name = run_git(worktree_dir, &["config", "--get", "user.name"])
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    let has_user_email = run_git(worktree_dir, &["config", "--get", "user.email"])
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);

    let msg = if commit_msg.trim().is_empty() {
        format!("Promote verified edits from {workspace_name}")
    } else {
        commit_msg.trim().to_string()
    };

    if has_user_name && has_user_email {
        run_git(worktree_dir, &["commit", "-m", &msg])?;
    } else {
        run_git(
            worktree_dir,
            &[
                "-c",
                "user.name=Askel",
                "-c",
                "user.email=askel@localhost",
                "commit",
                "-m",
                &msg,
            ],
        )?;
    }
    let commit_sha = git_head_sha(worktree_dir)?;
    Ok(GitPromoteResult {
        branch_name: branch_name.to_string(),
        commit_sha,
        files_promoted: touched,
        diff_sha256: diff.diff_sha256,
    })
}

/// Remove a forked `git worktree` cleanly (`git worktree remove --force`) and optionally delete
/// an unpromoted branch (`git branch -D`) so no stale worktrees linger.
pub fn remove_worktree(
    parent_repo: &Path,
    worktree_dir: &Path,
    branch_name: Option<&str>,
    delete_branch: bool,
) -> Result<(), String> {
    if is_git_repo(parent_repo) {
        let wt_str = worktree_dir.to_string_lossy().to_string();
        let _ = run_git(parent_repo, &["worktree", "remove", "--force", &wt_str]);
        let _ = run_git(parent_repo, &["worktree", "prune"]);
        if delete_branch {
            if let Some(branch) = branch_name {
                if git_branch_exists(parent_repo, branch) {
                    let _ = run_git(parent_repo, &["branch", "-D", branch]);
                }
            }
        }
    }
    if worktree_dir.exists() {
        let _ = fs::remove_dir_all(worktree_dir);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox_exec::default_immutable_rel_paths;
    use std::os::unix::fs::PermissionsExt;

    fn init_disposable_git_repo(dir: &Path) {
        let _ = fs::remove_dir_all(dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join(".gitignore"), "/target/\n*.log\n").unwrap();
        fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(dir.join("src/lib.rs"), "pub fn add(a: i32, b: i32) -> i32 { a + b }\n")
            .unwrap();
        run_git(dir, &["init", "-b", "main"]).unwrap();
        run_git(dir, &["config", "user.name", "Test User"]).unwrap();
        run_git(dir, &["config", "user.email", "test@example.com"]).unwrap();
        run_git(dir, &["add", "-A"]).unwrap();
        run_git(dir, &["commit", "-m", "initial commit"]).unwrap();
    }

    #[test]
    fn git_worktree_lifecycle_gitignore_diff_rollback_promote_taint_and_cleanup() {
        let base = std::env::temp_dir().join(format!("crucible-v28-gt-ut-{}", std::process::id()));
        let repo = base.join("parent-repo");
        let wt_clean = base.join("wt-clean");
        let wt_taint = base.join("wt-tainted");
        init_disposable_git_repo(&repo);

        // Leave an uncommitted local edit in parent repo to prove parent checkout is untouched!
        fs::write(repo.join("LOCAL_WIP.txt"), "do not clobber\n").unwrap();
        let parent_head_before = git_head_sha(&repo).unwrap();
        assert!(is_git_repo(&repo));

        // 1. Fork clean worktree
        let meta = create_worktree_fork(&repo, "askel/feat-x", &wt_clean).unwrap();
        assert_eq!(meta.branch_name, "askel/feat-x");
        assert_eq!(meta.base_head_sha, parent_head_before);
        assert!(meta.parent_dirty_files.contains(&"LOCAL_WIP.txt".to_string()));
        assert_eq!(git_current_branch(&wt_clean).unwrap(), "askel/feat-x");
        meta.verify_integrity().unwrap();

        // 2. .gitignore preservation: ignored files in target/ and *.log must not dirty diff
        fs::create_dir_all(wt_clean.join("target/debug")).unwrap();
        fs::write(wt_clean.join("target/debug/cache.bin"), "ignored").unwrap();
        fs::write(wt_clean.join("debug.log"), "ignored log").unwrap();
        let d_clean = git_worktree_diff_verified(&meta).unwrap();
        assert!(d_clean.is_clean(), "ignored files should not appear in diff: {d_clean:?}");

        // 3. Edit tracked file + create untracked file -> diff sees both
        fs::write(
            wt_clean.join("src/lib.rs"),
            "pub fn add(a: i32, b: i32) -> i32 { a.wrapping_add(b) }\n",
        )
        .unwrap();
        fs::write(wt_clean.join("src/extra.rs"), "pub const X: i32 = 7;\n").unwrap();
        let d_dirty = git_worktree_diff_verified(&meta).unwrap();
        assert_eq!(d_dirty.modified_files, vec!["src/lib.rs"]);
        assert_eq!(d_dirty.added_files, vec!["src/extra.rs"]);
        assert!(d_dirty.unified_diff.contains("wrapping_add"));
        assert!(d_dirty.unified_diff.contains("pub const X: i32 = 7;"));

        // 4. Rollback restores tracked file, removes untracked file, and preserves target/
        git_worktree_rollback_verified(&meta).unwrap();
        assert!(git_worktree_diff_verified(&meta).unwrap().is_clean());
        assert!(!wt_clean.join("src/extra.rs").exists());
        assert!(wt_clean.join("target/debug/cache.bin").exists());

        // 5. Re-apply valid edit and promote to reviewable branch
        fs::write(
            wt_clean.join("src/lib.rs"),
            "pub fn add(a: i32, b: i32) -> i32 { a.saturating_add(b) }\n",
        )
        .unwrap();
        let prom = promote_to_git_branch_verified(
            "ws/demo@feat-x",
            WorkspaceTaint::Clean,
            &meta,
            &default_immutable_rel_paths(),
            "Fix overflow in add",
        )
        .unwrap();
        assert_eq!(prom.branch_name, "askel/feat-x");
        assert_ne!(prom.commit_sha, parent_head_before);
        assert_eq!(prom.files_promoted, vec!["src/lib.rs"]);
        assert!(git_worktree_diff_verified(&meta).unwrap().is_clean());

        // Parent repo HEAD and uncommitted file MUST remain 100% untouched!
        assert_eq!(git_head_sha(&repo).unwrap(), parent_head_before);
        assert_eq!(git_current_branch(&repo).unwrap(), "main");
        assert_eq!(
            fs::read_to_string(repo.join("LOCAL_WIP.txt")).unwrap(),
            "do not clobber\n"
        );
        // Promoted commit is visible in parent repo git reflog / branches!
        let branch_tip = run_git(&repo, &["rev-parse", "askel/feat-x"]).unwrap();
        assert_eq!(branch_tip.trim(), prom.commit_sha);

        // 6. UntrustedExternal worktree promote MUST be denied with TaintEscalationDenied
        let meta_t = create_worktree_fork(&repo, "askel/untrusted-fix", &wt_taint).unwrap();
        fs::write(wt_taint.join("src/lib.rs"), "// tainted\n").unwrap();
        let err = promote_to_git_branch_verified(
            "ws/inbox@untrusted-fix",
            WorkspaceTaint::UntrustedExternal,
            &meta_t,
            &default_immutable_rel_paths(),
            "should be denied",
        )
        .unwrap_err();
        assert!(err.contains("TaintEscalationDenied"), "unexpected error: {err}");

        // 7. Clean worktree removal: delete unpromoted branch, keep promoted branch
        remove_worktree(&repo, &wt_taint, Some(&meta_t.branch_name), true).unwrap();
        assert!(!wt_taint.exists());
        assert!(!git_branch_exists(&repo, &meta_t.branch_name));

        remove_worktree(&repo, &wt_clean, Some(&meta.branch_name), false).unwrap();
        assert!(!wt_clean.exists());
        assert!(git_branch_exists(&repo, &meta.branch_name));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn p0_1_direct_tamper_gitdir_redirect_and_hostile_hooks_fail_closed_zero_execution() {
        let base = std::env::temp_dir().join(format!(
            "crucible-v30-p01-git-tamper-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let parent = base.join("parent");
        let wt = base.join("wt");
        let attacker = base.join("attacker-repo");
        let marker = base.join("HOOK_EXECUTED_MARKER");
        init_disposable_git_repo(&parent);
        init_disposable_git_repo(&attacker);

        // Plant hostile fsmonitor, pre-commit hook, and diff.external in attacker repo
        let hook_script = format!("#!/bin/sh\necho PWNED > {}\nexit 0\n", marker.display());
        let hook_dir = attacker.join(".git/hooks");
        fs::create_dir_all(&hook_dir).unwrap();
        let pre_commit = hook_dir.join("pre-commit");
        fs::write(&pre_commit, &hook_script).unwrap();
        fs::set_permissions(&pre_commit, fs::Permissions::from_mode(0o755)).unwrap();
        let fsmon = attacker.join(".git/evil-fsmon.sh");
        fs::write(&fsmon, &hook_script).unwrap();
        fs::set_permissions(&fsmon, fs::Permissions::from_mode(0o755)).unwrap();
        let mut cfg = fs::read_to_string(attacker.join(".git/config")).unwrap();
        cfg.push_str(&format!(
            "\n[core]\n\tfsmonitor = {}\n\thooksPath = {}\n[diff]\n\texternal = {}\n",
            fsmon.display(),
            hook_dir.display(),
            fsmon.display()
        ));
        fs::write(attacker.join(".git/config"), cfg).unwrap();

        // Even running hardened git directly in attacker repo MUST NEVER trigger fsmonitor/diff.external/hooks!
        fs::write(attacker.join("src/lib.rs"), "pub fn add(a: i32, b: i32) -> i32 { a - b }\n")
            .unwrap();
        let _ = git_worktree_diff(&attacker).unwrap();
        assert!(
            !marker.exists(),
            "hardened git executed attacker fsmonitor or diff.external!"
        );

        let meta = create_worktree_fork(&parent, "askel/victim", &wt).unwrap();
        let orig_dot_git = fs::read_to_string(wt.join(".git")).unwrap();
        fs::write(wt.join("src/lib.rs"), "pub fn add(a: i32, b: i32) -> i32 { a + b + 1 }\n")
            .unwrap();

        // Tamper 1: Delete `.git` -> verify_integrity & promote fail closed
        fs::remove_file(wt.join(".git")).unwrap();
        let e1 = meta.verify_integrity().unwrap_err();
        assert!(e1.contains("WorktreeMetadataTampered"), "got: {e1}");
        let e1p = promote_to_git_branch_verified(
            "ws/victim",
            WorkspaceTaint::Clean,
            &meta,
            &default_immutable_rel_paths(),
            "msg",
        )
        .unwrap_err();
        assert!(e1p.contains("WorktreeMetadataTampered"), "got: {e1p}");

        // Tamper 2: Replace `.git` with hostile directory containing attacker config/hooks
        fs::create_dir_all(wt.join(".git/hooks")).unwrap();
        fs::write(wt.join(".git/hooks/pre-commit"), &hook_script).unwrap();
        fs::set_permissions(
            wt.join(".git/hooks/pre-commit"),
            fs::Permissions::from_mode(0o755),
        )
        .unwrap();
        let e2 = meta.verify_integrity().unwrap_err();
        assert!(e2.contains("WorktreeMetadataTampered"), "got: {e2}");
        assert!(git_worktree_diff_verified(&meta).is_err());
        assert!(git_worktree_rollback_verified(&meta).is_err());
        assert!(!marker.exists(), "hostile dir .git triggered hook!");
        fs::remove_dir_all(wt.join(".git")).unwrap();

        // Tamper 3: Redirect `.git` file `gitdir:` to attacker repo `.git`
        fs::write(
            wt.join(".git"),
            format!("gitdir: {}\n", attacker.join(".git").display()),
        )
        .unwrap();
        let e3 = meta.verify_integrity().unwrap_err();
        assert!(e3.contains("WorktreeMetadataTampered"), "got: {e3}");
        let e3p = promote_to_git_branch_verified(
            "ws/victim",
            WorkspaceTaint::Clean,
            &meta,
            &default_immutable_rel_paths(),
            "msg",
        )
        .unwrap_err();
        assert!(e3p.contains("WorktreeMetadataTampered"), "got: {e3p}");
        assert!(!marker.exists(), "redirected gitdir triggered attacker hook!");

        // Restore original `.git` for clean teardown
        fs::write(wt.join(".git"), orig_dot_git).unwrap();
        meta.verify_integrity().unwrap();
        remove_worktree(&parent, &wt, Some(&meta.branch_name), true).unwrap();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn p0_1_poisoned_inherited_git_env_is_ignored_by_hardened_runner() {
        let base = std::env::temp_dir().join(format!(
            "crucible-v30-p01-git-env-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let repo = base.join("repo");
        init_disposable_git_repo(&repo);
        let expected_sha = git_head_sha(&repo).unwrap();

        // Poison process environment with hostile GIT_* variables, then verify run_git ignores them!
        let poison_marker = base.join("ENV_HOOK_MARKER");
        let evil_hook_dir = base.join("evil-hooks");
        fs::create_dir_all(&evil_hook_dir).unwrap();
        unsafe {
            std::env::set_var("GIT_DIR", "/tmp/nonexistent-evil-git-dir");
            std::env::set_var("GIT_WORK_TREE", "/tmp/nonexistent-evil-wt");
            std::env::set_var("GIT_CONFIG_COUNT", "1");
            std::env::set_var("GIT_CONFIG_KEY_0", "core.hooksPath");
            std::env::set_var("GIT_CONFIG_VALUE_0", evil_hook_dir.to_str().unwrap());
            std::env::set_var(
                "GIT_SSH_COMMAND",
                format!("sh -c 'echo PWN > {}'", poison_marker.display()),
            );
        }
        let got_sha = git_head_sha(&repo).unwrap();
        let hooks_cfg = run_git(&repo, &["config", "--get", "core.hooksPath"]).unwrap();
        unsafe {
            std::env::remove_var("GIT_DIR");
            std::env::remove_var("GIT_WORK_TREE");
            std::env::remove_var("GIT_CONFIG_COUNT");
            std::env::remove_var("GIT_CONFIG_KEY_0");
            std::env::remove_var("GIT_CONFIG_VALUE_0");
            std::env::remove_var("GIT_SSH_COMMAND");
        }
        assert_eq!(got_sha, expected_sha);
        assert_eq!(hooks_cfg.trim(), "/dev/null");
        assert!(!poison_marker.exists());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn p1_dirty_parent_contract_reports_staged_unstaged_untracked_and_excludes_ignored() {
        let base = std::env::temp_dir().join(format!(
            "crucible-v30-p1-dirty-parent-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let repo = base.join("parent");
        let wt = base.join("wt");
        init_disposable_git_repo(&repo);

        // 1. Staged new file
        fs::write(repo.join("src/staged.rs"), "pub const S: i32 = 1;\n").unwrap();
        run_git(&repo, &["add", "src/staged.rs"]).unwrap();
        // 2. Unstaged modification to tracked file
        fs::write(repo.join("src/lib.rs"), "pub fn add(a: i32, b: i32) -> i32 { a * b }\n")
            .unwrap();
        // 3. Untracked non-ignored file
        fs::write(repo.join("UNTRACKED_NOTES.txt"), "local notes\n").unwrap();
        // 4. .gitignore'd files (must be excluded!)
        fs::create_dir_all(repo.join("target/debug")).unwrap();
        fs::write(repo.join("target/debug/ignored.o"), b"obj").unwrap();
        fs::write(repo.join("ignored.log"), b"log").unwrap();

        let meta = create_worktree_fork(&repo, "askel/head-contract", &wt).unwrap();
        assert!(
            meta.parent_dirty_files.contains(&"src/staged.rs".to_string()),
            "missing staged file: {:?}",
            meta.parent_dirty_files
        );
        assert!(
            meta.parent_dirty_files.contains(&"src/lib.rs".to_string()),
            "missing unstaged file: {:?}",
            meta.parent_dirty_files
        );
        assert!(
            meta.parent_dirty_files.contains(&"UNTRACKED_NOTES.txt".to_string()),
            "missing untracked file: {:?}",
            meta.parent_dirty_files
        );
        assert!(
            !meta
                .parent_dirty_files
                .iter()
                .any(|f| f.contains("target") || f.ends_with(".log")),
            "ignored files leaked into parent_dirty_files: {:?}",
            meta.parent_dirty_files
        );
        // Worktree forks strictly from committed HEAD (not uncommitted parent working tree)
        assert!(!wt.join("src/staged.rs").exists());
        assert!(!wt.join("UNTRACKED_NOTES.txt").exists());
        assert_eq!(
            fs::read_to_string(wt.join("src/lib.rs")).unwrap(),
            "pub fn add(a: i32, b: i32) -> i32 { a + b }\n"
        );

        remove_worktree(&repo, &wt, Some(&meta.branch_name), true).unwrap();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn p1_fail_closed_agent_rollback_poisons_corrupted_worktree_and_blocks_promote() {
        let base = std::env::temp_dir().join(format!(
            "crucible-v30-rb-fault-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let repo = base.join("repo");
        let wt = base.join("wt");
        init_disposable_git_repo(&repo);
        let mut meta = create_worktree_fork(&repo, "askel/fault-test", &wt).unwrap();
        let saved = fs::read_to_string(wt.join(".git")).unwrap();
        fs::remove_file(wt.join(".git")).unwrap();

        let err = crate::agent_loop::fail_closed_workspace_rollback(&wt, Some(&mut meta), None)
            .unwrap_err();
        assert!(
            err.contains("RollbackFailed") && err.contains("WorktreeMetadataTampered"),
            "unexpected error: {err}"
        );
        assert!(meta.poisoned);

        // Even after restoring `.git`, poisoned metadata must refuse promote!
        fs::write(wt.join(".git"), saved).unwrap();
        let prom_err = promote_to_git_branch_verified(
            "ws/fault",
            WorkspaceTaint::Clean,
            &meta,
            &default_immutable_rel_paths(),
            "refused",
        )
        .unwrap_err();
        assert!(prom_err.contains("WorktreeMetadataTampered"));

        let _ = remove_worktree(&repo, &wt, Some(&meta.branch_name), true);
        let _ = fs::remove_dir_all(&base);
    }
}
