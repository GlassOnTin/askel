//! Pure-`std` transactional `git worktree` backend for `crucible-mux` (`V28`).
//!
//! Zero external git crates: invokes the host `git` CLI cleanly via `std::process::Command`
//! with explicit `-C <dir>` scoping so parent checkouts, uncommitted files, and `.gitignore`
//! rules are strictly preserved. Non-Git directories transparently fall back to
//! `WorkspaceSnapshot` in `workspace_mux.rs` / `cpu_mux.rs`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crucible_runtime::sha256::{digest_to_hex, sha256_bytes};

use crate::sandbox_exec::is_immutable_rel_path;
use crate::workspace_mux::{WorkspaceDiff, WorkspaceTaint};

/// Metadata tracking a live `git worktree` forked from a parent repository.
#[derive(Debug, Clone)]
pub struct GitWorktreeMeta {
    pub parent_repo: PathBuf,
    pub worktree_dir: PathBuf,
    pub branch_name: String,
    pub base_head_sha: String,
    pub promoted_commit_sha: Option<String>,
}

/// Receipt returned when promoting verified changes onto a reviewable Git branch inside a worktree.
#[derive(Debug, Clone)]
pub struct GitPromoteResult {
    pub branch_name: String,
    pub commit_sha: String,
    pub files_promoted: Vec<String>,
    pub diff_sha256: String,
}

fn run_git(dir: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .map_err(|e| format!("spawn git {:?} in {}: {e}", args, dir.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let detail = if !stderr.is_empty() { stderr } else { stdout };
        return Err(format!(
            "git {} failed (exit={:?}): {detail}",
            args.join(" "),
            out.status.code()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

/// Returns `true` when `dir` exists and lies inside a valid Git working tree.
pub fn is_git_repo(dir: &Path) -> bool {
    if !dir.exists() {
        return false;
    }
    match Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["rev-parse", "--is-inside-work-tree"])
        .output()
    {
        Ok(out) if out.status.success() => {
            String::from_utf8_lossy(&out.stdout).trim() == "true"
        }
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

/// Format a branch label into a safe Git branch name (`crucible/<label>`).
pub fn format_worktree_branch_name(label: &str) -> String {
    let cleaned: String = label
        .trim()
        .trim_start_matches("crucible/")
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
    format!("crucible/{suffix}")
}

fn git_branch_exists(repo_root: &Path, branch: &str) -> bool {
    let ref_name = format!("refs/heads/{branch}");
    Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["show-ref", "--verify", "--quiet", &ref_name])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Create an isolated `git worktree` on a new branch `<branch_name>` anchored at `HEAD`,
/// respecting `.gitignore` and leaving `parent_repo`'s working tree untouched.
pub fn create_worktree_fork(
    parent_repo: &Path,
    branch_name: &str,
    worktree_dir: &Path,
) -> Result<GitWorktreeMeta, String> {
    let repo_root = git_repo_root(parent_repo)?;
    let base_head_sha = git_head_sha(&repo_root)?;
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

    Ok(GitWorktreeMeta {
        parent_repo: repo_root,
        worktree_dir: worktree_dir.to_path_buf(),
        branch_name: chosen_branch,
        base_head_sha,
        promoted_commit_sha: None,
    })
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

    let mut unified_diff = run_git(worktree_dir, &["diff", "HEAD"])?;
    for rel in &added_files {
        let full = worktree_dir.join(rel);
        if full.is_file() {
            // Only synthesize diff hunk for untracked files (staged files already appear in `git diff HEAD`)
            let is_tracked = Command::new("git")
                .arg("-C")
                .arg(worktree_dir)
                .args(["ls-files", "--error-unmatch", rel])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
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

/// Cleanly roll back modified tracked files (`git checkout -- .`) and remove untracked non-ignored
/// files (`git clean -fd -e target/`) inside `worktree_dir`, preserving `target/`.
pub fn git_worktree_rollback(worktree_dir: &Path) -> Result<(), String> {
    let _ = run_git(worktree_dir, &["reset", "--mixed", "HEAD"]);
    run_git(worktree_dir, &["checkout", "--", "."])?;
    run_git(worktree_dir, &["clean", "-fd", "-e", "target/"])?;
    Ok(())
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
        if is_immutable_rel_path(rel, immutable_rel_paths) {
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
                "user.name=Crucible",
                "-c",
                "user.email=crucible@localhost",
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
        let meta = create_worktree_fork(&repo, "crucible/feat-x", &wt_clean).unwrap();
        assert_eq!(meta.branch_name, "crucible/feat-x");
        assert_eq!(meta.base_head_sha, parent_head_before);
        assert_eq!(git_current_branch(&wt_clean).unwrap(), "crucible/feat-x");

        // 2. .gitignore preservation: ignored files in target/ and *.log must not dirty diff
        fs::create_dir_all(wt_clean.join("target/debug")).unwrap();
        fs::write(wt_clean.join("target/debug/cache.bin"), "ignored").unwrap();
        fs::write(wt_clean.join("debug.log"), "ignored log").unwrap();
        let d_clean = git_worktree_diff(&wt_clean).unwrap();
        assert!(d_clean.is_clean(), "ignored files should not appear in diff: {d_clean:?}");

        // 3. Edit tracked file + create untracked file -> diff sees both
        fs::write(
            wt_clean.join("src/lib.rs"),
            "pub fn add(a: i32, b: i32) -> i32 { a.wrapping_add(b) }\n",
        )
        .unwrap();
        fs::write(wt_clean.join("src/extra.rs"), "pub const X: i32 = 7;\n").unwrap();
        let d_dirty = git_worktree_diff(&wt_clean).unwrap();
        assert_eq!(d_dirty.modified_files, vec!["src/lib.rs"]);
        assert_eq!(d_dirty.added_files, vec!["src/extra.rs"]);
        assert!(d_dirty.unified_diff.contains("wrapping_add"));
        assert!(d_dirty.unified_diff.contains("pub const X: i32 = 7;"));

        // 4. Rollback restores tracked file, removes untracked file, and preserves target/
        git_worktree_rollback(&wt_clean).unwrap();
        assert!(git_worktree_diff(&wt_clean).unwrap().is_clean());
        assert!(!wt_clean.join("src/extra.rs").exists());
        assert!(wt_clean.join("target/debug/cache.bin").exists());

        // 5. Re-apply valid edit and promote to reviewable branch
        fs::write(
            wt_clean.join("src/lib.rs"),
            "pub fn add(a: i32, b: i32) -> i32 { a.saturating_add(b) }\n",
        )
        .unwrap();
        let prom = promote_to_git_branch(
            "ws/demo@feat-x",
            WorkspaceTaint::Clean,
            &wt_clean,
            &meta.branch_name,
            &default_immutable_rel_paths(),
            "Fix overflow in add",
        )
        .unwrap();
        assert_eq!(prom.branch_name, "crucible/feat-x");
        assert_ne!(prom.commit_sha, parent_head_before);
        assert_eq!(prom.files_promoted, vec!["src/lib.rs"]);
        assert!(git_worktree_diff(&wt_clean).unwrap().is_clean());

        // Parent repo HEAD and uncommitted file MUST remain 100% untouched!
        assert_eq!(git_head_sha(&repo).unwrap(), parent_head_before);
        assert_eq!(git_current_branch(&repo).unwrap(), "main");
        assert_eq!(
            fs::read_to_string(repo.join("LOCAL_WIP.txt")).unwrap(),
            "do not clobber\n"
        );
        // Promoted commit is visible in parent repo git reflog / branches!
        let branch_tip = run_git(&repo, &["rev-parse", "crucible/feat-x"]).unwrap();
        assert_eq!(branch_tip.trim(), prom.commit_sha);

        // 6. UntrustedExternal worktree promote MUST be denied with TaintEscalationDenied
        let meta_t = create_worktree_fork(&repo, "crucible/untrusted-fix", &wt_taint).unwrap();
        fs::write(wt_taint.join("src/lib.rs"), "// tainted\n").unwrap();
        let err = promote_to_git_branch(
            "ws/inbox@untrusted-fix",
            WorkspaceTaint::UntrustedExternal,
            &wt_taint,
            &meta_t.branch_name,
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
}
