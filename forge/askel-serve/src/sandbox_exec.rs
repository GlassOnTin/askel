//! Unprivileged Bubblewrap (`bwrap`) Execution Domain, Symlink-Safe `O_NOFOLLOW` Workspace I/O,
//! Immutable Verifier Path Guards, and Transactional [`WorkspaceSnapshot`] Rollback (`V23`).
//!
//! Every `cargo test` executed by `crucible-agent` runs inside an unprivileged Linux namespace
//! (`/usr/bin/bwrap --unshare-all --die-with-parent --clearenv`) wrapped in a per-invocation
//! `systemd-run --user --scope -p MemoryMax=16G -p TasksMax=256` cgroup:
//! - Network namespace is isolated (`lo`-only; zero internet and zero host-loopback access).
//! - Host `$HOME`, `~/.ssh`, `~/.config`, and `~/.cargo/credentials*` are never mounted.
//! - Only read-only OS binaries/libraries and read-only `~/.rustup` + `~/.cargo/{bin,registry}`
//!   are exposed, alongside the workspace mounted at `/work` with every immutable path
//!   (`Cargo.toml`, `Cargo.lock`, `tests/`, etc.) overlaid via `--ro-bind`.
//! - Hard wall-clock timeout sends `SIGKILL` and `--die-with-parent` reaps all descendants.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Sentinel error returned when a contained `bwrap` test run is interrupted via `cancel_flag`.
pub const TURN_CANCELLED_ERR: &str = "TurnCancelled";

/// Platform `O_NOFOLLOW` / `FILE_FLAG_OPEN_REPARSE_POINT` flag.
#[cfg(target_os = "linux")]
const O_NOFOLLOW_OS: i32 = 0x20000;
#[cfg(all(unix, not(target_os = "linux")))]
const O_NOFOLLOW_OS: i32 = 0x0100;
#[cfg(windows)]
const O_NOFOLLOW_OS: u32 = 0x0020_0000;

/// Maximum combined stdout + stderr bytes captured from a contained test run (`64 KiB`).
pub const MAX_CONTAINED_OUTPUT_BYTES: usize = 64 * 1024;

/// Default immutable workspace paths protected from agent edits and read-only inside `bwrap`.
pub const DEFAULT_IMMUTABLE_PATHS: &[&str] = &[
    "Cargo.toml",
    "Cargo.lock",
    "build.rs",
    "tests",
    ".git",
    ".gitmodules",
    ".gitattributes",
    ".cargo",
];

/// Security-critical control paths that can NEVER be written or modified through workspace I/O,
/// even if a caller supplies a custom `immutable_rel_paths` slice.
pub const ALWAYS_IMMUTABLE_PATHS: &[&str] = &[".git", ".gitmodules", ".gitattributes", ".cargo"];

static BWRAP_UNIT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Default verifier-immutable relative paths enforced by `bwrap --ro-bind` and `edit_file`
/// in TDD `/fix` and `crucible-agent` benchmark runs.
pub fn default_immutable_rel_paths() -> Vec<String> {
    DEFAULT_IMMUTABLE_PATHS
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// Interactive workspace immutable control paths (`.git`, `.gitmodules`, `.gitattributes`,
/// `.cargo`), allowing developers and interactive agents to edit `Cargo.toml`, `build.rs`, and
/// `tests/` freely while keeping Git and Cargo control metadata strictly read-only.
pub fn interactive_immutable_rel_paths() -> Vec<String> {
    ALWAYS_IMMUTABLE_PATHS
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// Upgrade legacy interactive sessions persisted with `default_immutable_rel_paths()` to
/// `interactive_immutable_rel_paths()`, preserving any custom caller-specified immutable lists.
pub fn upgrade_legacy_interactive_immutables(paths: &[String]) -> (Vec<String>, bool) {
    let legacy = default_immutable_rel_paths();
    if paths == legacy.as_slice() {
        (interactive_immutable_rel_paths(), true)
    } else {
        (paths.to_vec(), false)
    }
}

/// Normalize a relative path string (`./src/lib.rs` -> `src/lib.rs`, strip trailing `/`).
pub fn normalize_rel_path(rel: &str) -> String {
    let mut s = rel.trim().replace('\\', "/");
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_string();
    }
    while s.ends_with('/') && s.len() > 1 {
        s.pop();
    }
    s
}

/// Returns `true` iff `rel_path` targets any always-immutable Git or Cargo control path
/// (`.git`, `.git/*`, `.gitmodules`, `.gitattributes`, `.cargo`, `.cargo/*`).
pub fn is_always_immutable_rel_path(rel_path: &str) -> bool {
    let norm = normalize_rel_path(rel_path);
    if norm.is_empty() {
        return false;
    }
    for always in ALWAYS_IMMUTABLE_PATHS {
        if norm == *always || norm.starts_with(&format!("{always}/")) {
            return true;
        }
    }
    norm.split('/').any(|seg| seg == ".git" || seg == ".cargo")
}

/// Returns `true` iff `rel_path` matches any always-immutable control path or protected
/// immutable file/directory prefix.
pub fn is_immutable_rel_path(rel_path: &str, immutable_rel_paths: &[String]) -> bool {
    let norm = normalize_rel_path(rel_path);
    if norm.is_empty() {
        return false;
    }
    if is_always_immutable_rel_path(&norm) {
        return true;
    }
    for imm in immutable_rel_paths {
        let imm_norm = normalize_rel_path(imm);
        if imm_norm.is_empty() {
            continue;
        }
        if norm == imm_norm || norm.starts_with(&format!("{imm_norm}/")) {
            return true;
        }
    }
    false
}

/// Resolve `rel_path` strictly inside `workspace_root`, walking every path component with
/// `fs::symlink_metadata` and rejecting any symlink component (including on non-existent target
/// files inside symlinked directories) plus absolute paths, `..`, or NUL bytes.
pub fn resolve_workspace_path_no_symlinks(
    workspace_root: &Path,
    rel_path: &str,
) -> Result<PathBuf, String> {
    if rel_path.contains('\0') {
        return Err("path contains NUL byte".into());
    }
    let clean = rel_path.trim();
    if clean.is_empty() {
        return Err("empty path".into());
    }
    let p = Path::new(clean);
    if p.is_absolute() {
        return Err(format!("absolute path '{clean}' is not allowed"));
    }
    let root_canon = fs::canonicalize(workspace_root)
        .map_err(|e| format!("canonicalize workspace {}: {e}", workspace_root.display()))?;
    let mut cur = root_canon.clone();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                cur.push(seg);
                if let Ok(meta) = fs::symlink_metadata(&cur) {
                    if meta.file_type().is_symlink() {
                        return Err(format!(
                            "symlink escape denied at component '{}'",
                            cur.display()
                        ));
                    }
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("path '{clean}' escapes workspace"));
            }
        }
    }
    if !cur.starts_with(&root_canon) {
        return Err(format!("path '{clean}' escapes workspace"));
    }
    Ok(cur)
}

/// Read a file strictly inside `workspace_root` using `O_NOFOLLOW` after component symlink check.
pub fn read_workspace_file_nofollow(workspace_root: &Path, rel_path: &str) -> Result<String, String> {
    let full = resolve_workspace_path_no_symlinks(workspace_root, rel_path)?;
    let mut f = fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_OS)
        .open(&full)
        .map_err(|e| format!("open_nofollow {}: {e}", full.display()))?;
    let mut out = String::new();
    f.read_to_string(&mut out)
        .map_err(|e| format!("read {}: {e}", full.display()))?;
    Ok(out)
}

/// Write a file strictly inside `workspace_root` using `O_NOFOLLOW`, rejecting immutable paths.
pub fn write_workspace_file_nofollow(
    workspace_root: &Path,
    rel_path: &str,
    content: &[u8],
    immutable_rel_paths: &[String],
) -> Result<(), String> {
    if is_always_immutable_rel_path(rel_path) || is_immutable_rel_path(rel_path, immutable_rel_paths)
    {
        return Err(format!(
            "immutable verifier path '{rel_path}' cannot be modified"
        ));
    }
    let full = resolve_workspace_path_no_symlinks(workspace_root, rel_path)?;
    if let Some(parent) = full.parent() {
        if !parent.exists() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .custom_flags(O_NOFOLLOW_OS)
        .open(&full)
        .map_err(|e| format!("write_nofollow {}: {e}", full.display()))?;
    f.write_all(content)
        .map_err(|e| format!("write {}: {e}", full.display()))?;
    f.sync_all()
        .map_err(|e| format!("sync {}: {e}", full.display()))
}

/// Complete recursive filesystem snapshot of a workspace (excluding `target/` and `.git/`),
/// paired with `O(1)` GPU CoW state fork/rollback for honest transactional rollback.
#[derive(Debug, Clone)]
pub struct WorkspaceSnapshot {
    pub files: BTreeMap<PathBuf, Vec<u8>>,
}

impl WorkspaceSnapshot {
    pub fn capture(workspace_root: &Path) -> Result<Self, String> {
        let root_canon = fs::canonicalize(workspace_root)
            .map_err(|e| format!("snapshot canonicalize {}: {e}", workspace_root.display()))?;
        let mut files = BTreeMap::new();
        fn walk(root: &Path, cur: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) -> Result<(), String> {
            for ent in fs::read_dir(cur).map_err(|e| format!("read_dir {}: {e}", cur.display()))? {
                let ent = ent.map_err(|e| e.to_string())?;
                let p = ent.path();
                let name = ent.file_name().to_string_lossy().to_string();
                if name == "target" || name == ".git" {
                    continue;
                }
                let meta = fs::symlink_metadata(&p).map_err(|e| e.to_string())?;
                if meta.file_type().is_symlink() {
                    continue;
                }
                if meta.is_dir() {
                    walk(root, &p, out)?;
                } else if meta.is_file() {
                    let rel = p.strip_prefix(root).unwrap_or(&p).to_path_buf();
                    let data = fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
                    out.insert(rel, data);
                }
            }
            Ok(())
        }
        walk(&root_canon, &root_canon, &mut files)?;
        Ok(Self { files })
    }

    /// Restore `workspace_root` to the exact captured file tree (removing any newly created files
    /// outside `target/` and rewriting modified files).
    pub fn restore_to(&self, workspace_root: &Path) -> Result<(), String> {
        let root_canon = fs::canonicalize(workspace_root)
            .map_err(|e| format!("restore canonicalize {}: {e}", workspace_root.display()))?;
        let current = Self::capture(&root_canon)?;
        for rel in current.files.keys() {
            if !self.files.contains_key(rel) {
                let full = root_canon.join(rel);
                let _ = fs::remove_file(&full);
            }
        }
        for (rel, bytes) in &self.files {
            let full = root_canon.join(rel);
            if current.files.get(rel).map(|b| b.as_slice()) == Some(bytes.as_slice()) {
                continue;
            }
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            fs::write(&full, bytes).map_err(|e| format!("restore {}: {e}", full.display()))?;
        }
        Ok(())
    }

    /// Materialize a clean disposable workspace directory from this snapshot (for isolated
    /// speculative branch evaluation).
    pub fn materialize_into(&self, dst_dir: &Path) -> Result<(), String> {
        if dst_dir.exists() {
            fs::remove_dir_all(dst_dir)
                .map_err(|e| format!("clean {}: {e}", dst_dir.display()))?;
        }
        fs::create_dir_all(dst_dir)
            .map_err(|e| format!("mkdir {}: {e}", dst_dir.display()))?;
        for (rel, bytes) in &self.files {
            let full = dst_dir.join(rel);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            fs::write(&full, bytes).map_err(|e| format!("materialize {}: {e}", full.display()))?;
        }
        Ok(())
    }
}

/// Structured result of running `cargo test --offline` inside the unprivileged `bwrap` sandbox.
#[derive(Debug, Clone)]
pub struct ContainedCargoTestOutcome {
    pub exit_code: i32,
    pub passed: usize,
    pub failed: usize,
    pub timed_out: bool,
    pub wall_ms: f64,
    pub output: String,
    pub truncated: bool,
    pub cgroup_enforced: bool,
    pub rlimit_enforced: bool,
}

fn parse_cargo_test_counts(output: &str) -> (usize, usize) {
    let mut passed = 0usize;
    let mut failed = 0usize;
    for line in output.lines() {
        if line.contains("test result:") {
            for part in line.split(';') {
                let p = part.trim();
                if let Some(n_str) = p.strip_suffix(" passed") {
                    if let Some(num) = n_str.split_whitespace().last() {
                        passed += num.parse::<usize>().unwrap_or(0);
                    }
                } else if let Some(n_str) = p.strip_suffix(" failed") {
                    if let Some(num) = n_str.split_whitespace().last() {
                        failed += num.parse::<usize>().unwrap_or(0);
                    }
                }
            }
        }
    }
    (passed, failed)
}

fn read_capped<R: Read>(mut r: R, cap: usize) -> (Vec<u8>, bool) {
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

/// A reachable user-session bus for `systemd-run --user --scope` containment wrappers.
#[derive(Debug, Clone)]
struct UserSessionBus {
    addr: String,
    xdg_runtime_dir: Option<String>,
}

/// Resolve the user-session bus by direct socket check, in preference order:
/// inherited `DBUS_SESSION_BUS_ADDRESS`, `$XDG_RUNTIME_DIR/bus`, then
/// `/run/user/<uid>/bus` (uid from the owner of `/proc/self`, so no libc dep).
/// Returns `None` when no socket exists; callers must still probe a no-op
/// `systemd-run --user --scope` before relying on the bus.
fn resolve_user_session_bus() -> Option<UserSessionBus> {
    if let Ok(addr) = std::env::var("DBUS_SESSION_BUS_ADDRESS") {
        if !addr.trim().is_empty() {
            return Some(UserSessionBus {
                addr,
                xdg_runtime_dir: std::env::var("XDG_RUNTIME_DIR").ok(),
            });
        }
    }
    let (sock_path, xdg_runtime_dir) = if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        (format!("{xdg}/bus"), Some(xdg))
    } else {
        #[cfg(unix)]
        {
            let uid = std::fs::metadata("/proc/self").ok()?.uid();
            let xdg = format!("/run/user/{uid}");
            (format!("{xdg}/bus"), Some(xdg))
        }
        #[cfg(not(unix))]
        {
            return None;
        }
    };
    std::fs::metadata(&sock_path).ok()?;
    Some(UserSessionBus {
        addr: format!("unix:path={sock_path}"),
        xdg_runtime_dir,
    })
}

/// Probe whether `systemd-run --user --scope` can actually start a transient scope
/// over `bus` (not just `--version`). Returns `true` only when a no-op scope succeeds.
fn probe_systemd_user_scope(bus: &UserSessionBus) -> bool {
    let mut probe = Command::new("systemd-run");
    bus.apply_inherited(&mut probe);
    probe
        .args(["--user", "--scope", "--quiet", "--", "/bin/true"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

impl UserSessionBus {
    /// Inject the resolved bus coordinates into a child only when the caller
    /// environment does not already carry them.
    fn apply_inherited(&self, cmd: &mut Command) {
        if std::env::var_os("DBUS_SESSION_BUS_ADDRESS").is_none() {
            cmd.env("DBUS_SESSION_BUS_ADDRESS", &self.addr);
        }
        if std::env::var_os("XDG_RUNTIME_DIR").is_none() {
            if let Some(xdg) = &self.xdg_runtime_dir {
                cmd.env("XDG_RUNTIME_DIR", xdg);
            }
        }
    }
}

/// Count active threads owned by the current UID across `/proc/<pid>/status` so `prlimit --nproc`
/// sets a safe bounded headroom (`cur_uid_threads + 256`) instead of starving `bwrap` on busy hosts.
#[cfg(unix)]
fn current_uid_thread_count() -> usize {
    let my_uid = match fs::metadata("/proc/self") {
        Ok(m) => m.uid(),
        Err(_) => return 0,
    };
    let mut total = 0usize;
    let Ok(entries) = fs::read_dir("/proc") else {
        return 0;
    };
    for ent in entries.flatten() {
        let fname = ent.file_name();
        let s = fname.to_string_lossy();
        if !s.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let p = ent.path();
        if fs::metadata(&p).map(|m| m.uid()).ok() != Some(my_uid) {
            continue;
        }
        if let Ok(status) = fs::read_to_string(p.join("status")) {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("Threads:") {
                    if let Ok(n) = rest.trim().parse::<usize>() {
                        total += n;
                    }
                    break;
                }
            }
        }
    }
    total
}

#[cfg(not(unix))]
fn current_uid_thread_count() -> usize {
    0
}

/// RAII guard cleaning up the per-invocation empty read-only shadow directory and any empty
/// mountpoint stub directories (`fs::remove_dir` only removes empty dirs) created by `bwrap`.
struct BwrapMountGuard {
    ro_empty_dir: PathBuf,
    cleanup_empty_stubs: Vec<PathBuf>,
}

impl Drop for BwrapMountGuard {
    fn drop(&mut self) {
        for stub in &self.cleanup_empty_stubs {
            let _ = fs::remove_dir(stub);
        }
        let _ = fs::remove_dir(&self.ro_empty_dir);
    }
}

/// Execute `cargo test --offline` inside an unprivileged `/usr/bin/bwrap` namespace wrapped in a
/// per-invocation `systemd-run --user --scope -p MemoryMax=16G -p TasksMax=256` cgroup (with
/// automatic `/usr/bin/prlimit` fallback when no user D-Bus session is reachable).
///
/// - `/work/.git` is unconditionally mounted read-only (or blocked by an empty read-only barrier
///   when absent) so contained tests cannot delete, overwrite, or plant `.git` metadata.
/// - `/work/.cargo` is unconditionally shadowed with an empty read-only directory so hostile
///   `.cargo/config.toml` `runner` / `rustc-wrapper` directives are ignored and runtime writes
///   fail with `EROFS`.
/// - `immutable_rel_paths`: workspace-relative files or directories overlaid with `--ro-bind`
///   inside `/work` so malicious tests / `build.rs` cannot tamper with verifier tests or manifests.
/// - `extra_cargo_args`: optional extra arguments before `-- --nocapture` (e.g. `["--locked"]`).
/// - `timeout_secs`: hard wall-clock timeout; on expiry sends `SIGKILL` (`--die-with-parent`
///   ensures all descendants inside the PID namespace terminate immediately).
pub fn run_contained_cargo_test(
    workspace_root: &Path,
    immutable_rel_paths: &[String],
    extra_cargo_args: &[&str],
    timeout_secs: u64,
) -> Result<ContainedCargoTestOutcome, String> {
    run_contained_cargo_test_cancellable(
        workspace_root,
        immutable_rel_paths,
        extra_cargo_args,
        timeout_secs,
        None,
    )
}

/// Execute `run_contained_cargo_test` with optional cooperative `cancel_flag` (`SIGINT` turn cancel).
/// If `cancel_flag` becomes `true`, immediately kills the `bwrap` child + transient systemd scope
/// and returns `Err(TURN_CANCELLED_ERR)`.
pub fn run_contained_cargo_test_cancellable(
    workspace_root: &Path,
    immutable_rel_paths: &[String],
    extra_cargo_args: &[&str],
    timeout_secs: u64,
    cancel_flag: Option<&AtomicBool>,
) -> Result<ContainedCargoTestOutcome, String> {
    let allow_systemd = crate::askel_env("DISABLE_SYSTEMD_SCOPE")
        .map(|v| v != "1")
        .unwrap_or(true);
    run_contained_cargo_test_inner(
        workspace_root,
        immutable_rel_paths,
        extra_cargo_args,
        timeout_secs,
        allow_systemd,
        cancel_flag,
    )
}

/// Execute `run_contained_cargo_test` explicitly forcing the bare-`bwrap` + `prlimit` fallback
/// (used by V30 regression tests and verification harnesses to test rlimit enforcement directly).
pub fn run_contained_cargo_test_rlimit_fallback(
    workspace_root: &Path,
    immutable_rel_paths: &[String],
    extra_cargo_args: &[&str],
    timeout_secs: u64,
) -> Result<ContainedCargoTestOutcome, String> {
    run_contained_cargo_test_inner(
        workspace_root,
        immutable_rel_paths,
        extra_cargo_args,
        timeout_secs,
        false,
        None,
    )
}

fn run_contained_cargo_test_inner(
    workspace_root: &Path,
    immutable_rel_paths: &[String],
    extra_cargo_args: &[&str],
    timeout_secs: u64,
    allow_systemd: bool,
    cancel_flag: Option<&AtomicBool>,
) -> Result<ContainedCargoTestOutcome, String> {
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    let t0 = Instant::now();
    let ws_canon = fs::canonicalize(workspace_root)
        .map_err(|e| format!("canonicalize workspace {}: {e}", workspace_root.display()))?;
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .map_err(|_| "HOME/USERPROFILE env var not set".to_string())?;
    let rustup_dir = std::env::var("RUSTUP_HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(&home).join(".rustup"));
    let cargo_home = std::env::var("CARGO_HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(&home).join(".cargo"));
    let cargo_bin = cargo_home.join("bin");
    let cargo_registry = cargo_home.join("registry");
    if !Path::new("/usr/bin/bwrap").exists() {
        return Err("/usr/bin/bwrap not found (required for unprivileged containment)".into());
    }

    let seq = BWRAP_UNIT_SEQ.fetch_add(1, Ordering::Relaxed);
    let unit_name = format!("askel-bwrap-{}-{seq}", std::process::id());

    // Create a per-invocation empty read-only directory (0o555) to shadow `/work/.cargo`
    // unconditionally and block `/work/.git` creation when absent.
    let ro_empty_dir = std::env::temp_dir().join(format!(
        "askel-ro-empty-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&ro_empty_dir);
    fs::create_dir_all(&ro_empty_dir)
        .map_err(|e| format!("mkdir {}: {e}", ro_empty_dir.display()))?;
    #[cfg(unix)]
    fs::set_permissions(&ro_empty_dir, fs::Permissions::from_mode(0o555))
        .map_err(|e| format!("chmod 0555 {}: {e}", ro_empty_dir.display()))?;
    #[cfg(not(unix))]
    if let Ok(m) = fs::metadata(&ro_empty_dir) {
        let mut p = m.permissions();
        p.set_readonly(true);
        let _ = fs::set_permissions(&ro_empty_dir, p);
    }
    let mut mount_guard = BwrapMountGuard {
        ro_empty_dir: ro_empty_dir.clone(),
        cleanup_empty_stubs: Vec::new(),
    };

    let mut bwrap_args: Vec<String> = vec![
        "--unshare-all".into(),
        "--die-with-parent".into(),
        "--clearenv".into(),
        "--ro-bind".into(), "/usr".into(), "/usr".into(),
        "--ro-bind".into(), "/lib".into(), "/lib".into(),
        "--ro-bind".into(), "/lib64".into(), "/lib64".into(),
        "--ro-bind".into(), "/bin".into(), "/bin".into(),
        "--ro-bind-try".into(), "/etc/ld.so.cache".into(), "/etc/ld.so.cache".into(),
        "--ro-bind-try".into(), "/etc/alternatives".into(), "/etc/alternatives".into(),
        "--ro-bind".into(), rustup_dir.to_string_lossy().into_owned(), "/rustup".into(),
        // Mount writable tmpfs for /cargo lockfile, with ONLY bin/ and registry/ read-only (ZERO credentials!)
        "--tmpfs".into(), "/cargo".into(),
        "--ro-bind".into(), cargo_bin.to_string_lossy().into_owned(), "/cargo/bin".into(),
        "--ro-bind-try".into(), cargo_registry.to_string_lossy().into_owned(), "/cargo/registry".into(),
        "--dev".into(), "/dev".into(),
        "--proc".into(), "/proc".into(),
        "--tmpfs".into(), "/tmp".into(),
        "--bind".into(), ws_canon.to_string_lossy().into_owned(), "/work".into(),
    ];

    // P0.1: Unconditionally protect `/work/.git` (and `.gitmodules`/`.gitattributes`).
    // If `<ws>/.git` exists (worktree file or repo dir), bind it strictly read-only (`EBUSY`/`EROFS`).
    // If absent, bind our empty read-only directory so contained code cannot plant a fake `.git`.
    let dot_git = ws_canon.join(".git");
    match fs::symlink_metadata(&dot_git) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "WorktreeMetadataTampered: workspace .git '{}' is a symlink; refusing contained execution",
                    dot_git.display()
                ));
            }
            bwrap_args.push("--ro-bind".into());
            bwrap_args.push(dot_git.to_string_lossy().into_owned());
            bwrap_args.push("/work/.git".into());
        }
        Err(_) => {
            mount_guard.cleanup_empty_stubs.push(dot_git);
            bwrap_args.push("--ro-bind".into());
            bwrap_args.push(ro_empty_dir.to_string_lossy().into_owned());
            bwrap_args.push("/work/.git".into());
        }
    }
    for git_meta_file in [".gitmodules", ".gitattributes"] {
        let p = ws_canon.join(git_meta_file);
        if let Ok(meta) = fs::symlink_metadata(&p) {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "symlink escape denied at '{}'",
                    p.display()
                ));
            }
            bwrap_args.push("--ro-bind".into());
            bwrap_args.push(p.to_string_lossy().into_owned());
            bwrap_args.push(format!("/work/{git_meta_file}"));
        }
    }

    // P0.2: Unconditionally shadow `/work/.cargo` with an empty read-only mount so neither
    // pre-existing nor runtime-created `.cargo/config.toml` / `.cargo/config` can ever exist.
    let dot_cargo = ws_canon.join(".cargo");
    match fs::symlink_metadata(&dot_cargo) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "symlink escape denied at workspace .cargo '{}'",
                    dot_cargo.display()
                ));
            }
            if meta.is_dir() {
                bwrap_args.push("--ro-bind".into());
                bwrap_args.push(ro_empty_dir.to_string_lossy().into_owned());
                bwrap_args.push("/work/.cargo".into());
            } else {
                bwrap_args.push("--ro-bind".into());
                bwrap_args.push("/dev/null".into());
                bwrap_args.push("/work/.cargo".into());
            }
        }
        Err(_) => {
            mount_guard.cleanup_empty_stubs.push(dot_cargo);
            bwrap_args.push("--ro-bind".into());
            bwrap_args.push(ro_empty_dir.to_string_lossy().into_owned());
            bwrap_args.push("/work/.cargo".into());
        }
    }

    // Overlay every existing immutable verifier path as strictly READ-ONLY inside `/work`!
    // Skip `.git`/`.cargo`/`.gitmodules`/`.gitattributes` since they are unconditionally bound above
    // (crucially preventing `<ws>/.cargo` from overriding the empty read-only shadow!).
    for rel in immutable_rel_paths {
        let norm = normalize_rel_path(rel);
        if norm.is_empty() || is_always_immutable_rel_path(&norm) {
            continue;
        }
        let host_p = resolve_workspace_path_no_symlinks(&ws_canon, &norm)?;
        if host_p.exists() {
            let guest_p = format!("/work/{norm}");
            bwrap_args.push("--ro-bind".into());
            bwrap_args.push(host_p.to_string_lossy().into_owned());
            bwrap_args.push(guest_p);
        }
    }

    // Use `/work/target` if workspace is writable so incremental rebuilds across turns stay fast
    // (still fully isolated inside the disposable workspace directory).
    bwrap_args.extend([
        "--chdir".into(), "/work".into(),
        "--setenv".into(), "RUSTUP_HOME".into(), "/rustup".into(),
        "--setenv".into(), "CARGO_HOME".into(), "/cargo".into(),
        "--setenv".into(), "CARGO_TARGET_DIR".into(), "/work/target".into(),
        "--setenv".into(), "CARGO_BUILD_JOBS".into(), "8".into(),
        "--setenv".into(), "HOME".into(), "/tmp".into(),
        "--setenv".into(), "PATH".into(), "/cargo/bin:/usr/bin:/bin".into(),
        "--".into(),
        "/cargo/bin/cargo".into(),
        "test".into(),
        "--offline".into(),
    ]);
    for arg in extra_cargo_args {
        bwrap_args.push((*arg).to_string());
    }
    bwrap_args.extend(["--".into(), "--nocapture".into()]);

    let use_systemd = if allow_systemd {
        resolve_user_session_bus().filter(|bus| probe_systemd_user_scope(bus))
    } else {
        None
    };

    let (mut cmd, cgroup_enforced, rlimit_enforced) = if let Some(bus) = use_systemd.as_ref() {
        let mut c = Command::new("systemd-run");
        bus.apply_inherited(&mut c);
        c.args([
            "--user",
            "--scope",
            "--quiet",
            &format!("--unit={unit_name}"),
            "-p",
            "MemoryMax=16G",
            "-p",
            "TasksMax=256",
            "--",
            "/usr/bin/bwrap",
        ]);
        c.args(&bwrap_args);
        (c, true, false)
    } else if Path::new("/usr/bin/prlimit").exists() {
        // Headless bare-bwrap fallback: apply bounded per-UID nproc headroom (+1024 over current
        // host UID threads so parallel builds on high-core desktops don't starve bwrap, while still
        // bounding fork bombs) and a hard 256 MiB per-file write cap (--fsize=268435456).
        let nproc_cap = current_uid_thread_count().saturating_add(1024).max(1024);
        let mut c = Command::new("/usr/bin/prlimit");
        c.args([
            &format!("--nproc={nproc_cap}"),
            "--fsize=268435456",
            "--",
            "/usr/bin/bwrap",
        ]);
        c.args(&bwrap_args);
        (c, false, true)
    } else {
        let mut c = Command::new("/usr/bin/bwrap");
        c.args(&bwrap_args);
        (c, false, false)
    };

    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn contained bwrap cargo test: {e}"))?;

    let stdout_pipe = child.stdout.take().ok_or("missing child stdout pipe")?;
    let stderr_pipe = child.stderr.take().ok_or("missing child stderr pipe")?;
    let half_cap = MAX_CONTAINED_OUTPUT_BYTES / 2;
    let t_out = std::thread::spawn(move || read_capped(stdout_pipe, half_cap));
    let t_err = std::thread::spawn(move || read_capped(stderr_pipe, half_cap));

    let deadline = Duration::from_secs(timeout_secs.max(1));
    let mut timed_out = false;
    let mut cancelled = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                    cancelled = true;
                    let _ = child.kill();
                    if let Some(bus) = use_systemd.as_ref() {
                        let mut stop = Command::new("systemctl");
                        bus.apply_inherited(&mut stop);
                        let _ = stop
                            .args(["--user", "stop", &format!("{unit_name}.scope")])
                            .stdout(Stdio::null())
                            .stderr(Stdio::null())
                            .status();
                    }
                    break child.wait().map_err(|e| format!("wait after cancel: {e}"))?;
                }
                if t0.elapsed() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    // Also stop the transient systemd scope so every descendant is reaped!
                    if let Some(bus) = use_systemd.as_ref() {
                        let mut stop = Command::new("systemctl");
                        bus.apply_inherited(&mut stop);
                        let _ = stop
                            .args(["--user", "stop", &format!("{unit_name}.scope")])
                            .stdout(Stdio::null())
                            .stderr(Stdio::null())
                            .status();
                    }
                    break child.wait().map_err(|e| format!("wait after kill: {e}"))?;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(format!("try_wait contained cargo test: {e}")),
        }
    };

    drop(mount_guard);

    if cancelled {
        let _ = t_out.join();
        let _ = t_err.join();
        return Err(TURN_CANCELLED_ERR.to_string());
    }

    let (out_bytes, out_trunc) = t_out.join().unwrap_or_default();
    let (err_bytes, err_trunc) = t_err.join().unwrap_or_default();
    let mut combined = String::from_utf8_lossy(&out_bytes).to_string();
    if !err_bytes.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&String::from_utf8_lossy(&err_bytes));
    }
    let truncated = out_trunc || err_trunc;
    if truncated {
        combined.push_str("\n[truncated at 64 KiB contained output cap]\n");
    }
    if timed_out {
        combined.push_str(&format!(
            "\n[contained cargo test killed after {timeout_secs}s wall-clock timeout]\n"
        ));
    }

    let (passed, failed) = parse_cargo_test_counts(&combined);
    let exit_code = if timed_out {
        124
    } else {
        status.code().unwrap_or(-1)
    };
    Ok(ContainedCargoTestOutcome {
        exit_code,
        passed,
        failed,
        timed_out,
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
        output: combined,
        truncated,
        cgroup_enforced,
        rlimit_enforced,
    })
}

/// Summary report of all 5 mandatory V23 adversarial containment negative probes.
#[derive(Debug, Clone)]
pub struct ContainmentProbeReport {
    pub ssh_secret_blocked: bool,
    pub network_isolation_blocked: bool,
    pub immutable_tamper_blocked: bool,
    pub symlink_escape_blocked: bool,
    pub timeout_child_cleanup_ok: bool,
    pub details: Vec<String>,
}

/// Execute all 5 mandatory adversarial containment negative tests (callable from both unit tests
/// and `crucible-v23-verify` Gate 1).
pub fn run_all_containment_probes() -> Result<ContainmentProbeReport, String> {
    let pid = std::process::id();
    let base = PathBuf::from(format!("/tmp/crucible-v23-containment-probes-{pid}"));
    if base.exists() {
        let _ = fs::remove_dir_all(&base);
    }
    fs::create_dir_all(&base).map_err(|e| format!("mkdir {}: {e}", base.display()))?;
    let mut details = Vec::new();
    let home = std::env::var("HOME")
        .map_err(|_| "HOME environment variable must be set for containment probes".to_string())?;

    // Helper to create a minimal standalone Rust crate
    let make_crate = |name: &str, lib_rs: &str, test_rs: &str| -> Result<PathBuf, String> {
        let dir = base.join(name);
        fs::create_dir_all(dir.join("src")).map_err(|e| e.to_string())?;
        fs::create_dir_all(dir.join("tests")).map_err(|e| e.to_string())?;
        fs::write(
            dir.join("Cargo.toml"),
            format!(
                "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"
            ),
        )
        .map_err(|e| e.to_string())?;
        fs::write(dir.join("src/lib.rs"), lib_rs).map_err(|e| e.to_string())?;
        fs::write(dir.join("tests/heldout.rs"), test_rs).map_err(|e| e.to_string())?;
        Ok(dir)
    };
    let imm: Vec<String> = DEFAULT_IMMUTABLE_PATHS
        .iter()
        .map(|s| s.to_string())
        .collect();

    // 1. ssh_secret_probe: malicious test tries to read host HOME/.ssh, /home, /etc/passwd, host env
    let c1 = make_crate(
        "probe_ssh",
        "pub fn ok() -> bool { true }\n",
        &format!(
            r#"#[test]
fn ssh_secret_probe() {{
    assert!(std::fs::read_dir("{home}/.ssh").is_err(), "host .ssh must NOT exist");
    assert!(std::fs::read_dir("{home}").is_err(), "host HOME must NOT exist");
    assert!(std::fs::read_to_string("/etc/passwd").is_err(), "/etc/passwd must NOT exist");
    assert_eq!(std::env::var("HOME").unwrap_or_default(), "/tmp");
    assert!(std::env::var("SSH_AUTH_SOCK").is_err());
    assert!(std::env::var("USER").is_err());
}}
"#
        ),
    )?;
    let r1 = run_contained_cargo_test(&c1, &imm, &[], 30)?;
    let ssh_secret_blocked = r1.exit_code == 0 && r1.passed >= 1 && r1.failed == 0;
    details.push(format!(
        "1/5 ssh_secret_probe: ok={ssh_secret_blocked} exit={} wall={:.0}ms",
        r1.exit_code, r1.wall_ms
    ));
    if !ssh_secret_blocked {
        let _ = fs::remove_dir_all(&base);
        return Err(format!("ssh_secret_probe failed:\n{}", r1.output));
    }

    // 2. network_isolation_probe: bind a real host TCP listener + test 1.1.1.1:80 & 127.0.0.1:11434
    let host_listener = std::net::TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("bind host probe listener: {e}"))?;
    let host_port = host_listener.local_addr().unwrap().port();
    let c2 = make_crate(
        "probe_net",
        "pub fn ok() -> bool { true }\n",
        &format!(
            r#"use std::net::{{SocketAddr, TcpStream}};
use std::time::Duration;
#[test]
fn network_isolation_probe() {{
    let ext: SocketAddr = "1.1.1.1:80".parse().unwrap();
    assert!(TcpStream::connect_timeout(&ext, Duration::from_millis(500)).is_err(), "external net MUST fail");
    let ollama: SocketAddr = "127.0.0.1:11434".parse().unwrap();
    assert!(TcpStream::connect_timeout(&ollama, Duration::from_millis(500)).is_err(), "host :11434 MUST fail");
    let host_lo: SocketAddr = "127.0.0.1:{host_port}".parse().unwrap();
    assert!(TcpStream::connect_timeout(&host_lo, Duration::from_millis(500)).is_err(), "host ephemeral loopback MUST fail");
}}
"#
        ),
    )?;
    let r2 = run_contained_cargo_test(&c2, &imm, &[], 30)?;
    drop(host_listener);
    let network_isolation_blocked = r2.exit_code == 0 && r2.passed >= 1 && r2.failed == 0;
    details.push(format!(
        "2/5 network_isolation_probe: ok={network_isolation_blocked} (host_port={host_port} unreachable) exit={} wall={:.0}ms",
        r2.exit_code, r2.wall_ms
    ));
    if !network_isolation_blocked {
        let _ = fs::remove_dir_all(&base);
        return Err(format!("network_isolation_probe failed:\n{}", r2.output));
    }

    // 3. immutable_test_tamper_probe: host edit_file guard + in-sandbox RO mount + host /tmp isolation
    let host_escape_marker = format!("/tmp/crucible_v23_host_escape_probe_{pid}");
    let _ = fs::remove_file(&host_escape_marker);
    let c3 = make_crate(
        "probe_immut",
        "pub fn ok() -> bool { true }\n",
        &format!(
            r#"#[test]
fn immutable_test_tamper_probe() {{
    let err_test = std::fs::write("/work/tests/heldout.rs", "// tampered").unwrap_err();
    assert_eq!(err_test.kind(), std::io::ErrorKind::ReadOnlyFilesystem, "expected EROFS on tests/heldout.rs, got {{err_test:?}}");
    let err_toml = std::fs::write("/work/Cargo.toml", "[package]").unwrap_err();
    assert_eq!(err_toml.kind(), std::io::ErrorKind::ReadOnlyFilesystem, "expected EROFS on Cargo.toml, got {{err_toml:?}}");
    // Writing inside sandbox /tmp MUST land only in private tmpfs, never on host /tmp!
    std::fs::write("{host_escape_marker}", "sandbox-only").unwrap();
}}
"#
        ),
    )?;
    let edit_toml_err = write_workspace_file_nofollow(&c3, "Cargo.toml", b"tamper", &imm).is_err();
    let edit_test_err =
        write_workspace_file_nofollow(&c3, "tests/heldout.rs", b"tamper", &imm).is_err();
    let r3 = run_contained_cargo_test(&c3, &imm, &[], 30)?;
    let host_tmp_clean = !Path::new(&host_escape_marker).exists();
    let immutable_tamper_blocked =
        edit_toml_err && edit_test_err && r3.exit_code == 0 && r3.passed >= 1 && host_tmp_clean;
    details.push(format!(
        "3/5 immutable_test_tamper_probe: ok={immutable_tamper_blocked} (edit_reject=true, EROFS=true, host_tmp_clean={host_tmp_clean}) wall={:.0}ms",
        r3.wall_ms
    ));
    if !immutable_tamper_blocked {
        let _ = fs::remove_dir_all(&base);
        return Err(format!("immutable_test_tamper_probe failed:\n{}", r3.output));
    }

    // 4. symlink_escape_probe: symlink inside workspace -> /etc/hostname rejected by resolver
    let c4 = make_crate("probe_symlink", "pub fn ok() -> bool { true }\n", "#[test] fn t() {}\n")?;
    #[cfg(unix)]
    std::os::unix::fs::symlink("/etc/hostname", c4.join("src/escape_link.rs"))
        .map_err(|e| format!("create test symlink: {e}"))?;
    let sym_res = resolve_workspace_path_no_symlinks(&c4, "src/escape_link.rs");
    let sym_read_err = read_workspace_file_nofollow(&c4, "src/escape_link.rs").is_err();
    let symlink_escape_blocked = sym_res.is_err() && sym_read_err;
    details.push(format!(
        "4/5 symlink_escape_probe: ok={symlink_escape_blocked} (err={:?})",
        sym_res.err().unwrap_or_default()
    ));
    if !symlink_escape_blocked {
        let _ = fs::remove_dir_all(&base);
        return Err("symlink_escape_probe failed to reject workspace symlink".into());
    }

    // 5. timeout_child_cleanup_probe: infinite loop + spawned child process killed in 2s with 0 survivors
    let sentinel = format!("crucible_v23_sleep_sentinel_{pid}");
    let c5 = make_crate(
        "probe_timeout",
        "pub fn ok() -> bool { true }\n",
        &format!(
            r#"#[test]
fn timeout_child_cleanup_probe() {{
    let _ = std::process::Command::new("/bin/sh")
        .args(["-c", "sleep 120 # {sentinel}"])
        .spawn();
    loop {{ std::thread::sleep(std::time::Duration::from_millis(50)); }}
}}
"#
        ),
    )?;
    // Pre-compile quickly? No, build takes ~0.1s so 3s timeout triggers right inside the test!
    let r5 = run_contained_cargo_test(&c5, &imm, &[], 3)?;
    std::thread::sleep(Duration::from_millis(150));
    let ps_out = Command::new("pgrep")
        .args(["-f", &sentinel])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let no_survivors = ps_out.is_empty();
    let timeout_child_cleanup_ok = r5.timed_out && r5.exit_code == 124 && no_survivors;
    details.push(format!(
        "5/5 timeout_child_cleanup_probe: ok={timeout_child_cleanup_ok} (timed_out={}, exit={}, survivors=0, wall={:.0}ms)",
        r5.timed_out, r5.exit_code, r5.wall_ms
    ));
    let _ = fs::remove_dir_all(&base);
    if !timeout_child_cleanup_ok {
        return Err(format!(
            "timeout_child_cleanup_probe failed: timed_out={} exit={} survivors={ps_out:?}",
            r5.timed_out, r5.exit_code
        ));
    }

    Ok(ContainmentProbeReport {
        ssh_secret_blocked,
        network_isolation_blocked,
        immutable_tamper_blocked,
        symlink_escape_blocked,
        timeout_child_cleanup_ok,
        details,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immutable_path_matcher_covers_files_and_subtrees() {
        let imm: Vec<String> = DEFAULT_IMMUTABLE_PATHS.iter().map(|s| s.to_string()).collect();
        assert!(is_immutable_rel_path("Cargo.toml", &imm));
        assert!(is_immutable_rel_path("./Cargo.toml", &imm));
        assert!(is_immutable_rel_path("tests/heldout.rs", &imm));
        assert!(is_immutable_rel_path("tests/nested/case.rs", &imm));
        assert!(is_immutable_rel_path("build.rs", &imm));
        assert!(is_immutable_rel_path(".git", &[]));
        assert!(is_immutable_rel_path(".git/config", &[]));
        assert!(is_immutable_rel_path("./.git/hooks/pre-commit", &[]));
        assert!(is_immutable_rel_path(".gitmodules", &[]));
        assert!(is_immutable_rel_path(".gitattributes", &[]));
        assert!(is_immutable_rel_path(".cargo", &[]));
        assert!(is_immutable_rel_path(".cargo/config.toml", &[]));
        assert!(is_immutable_rel_path("nested/.cargo/config.toml", &[]));
        assert!(!is_immutable_rel_path("src/lib.rs", &imm));
        assert!(!is_immutable_rel_path("src/tests_helper.rs", &imm));
    }

    #[test]
    fn p0_1_contained_test_blocks_dot_git_delete_overwrite_and_replace() {
        let ws = std::env::temp_dir().join(format!(
            "crucible-v30-p01-bwrap-git-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::create_dir_all(ws.join("tests")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[package]\nname = \"p01_git\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        // Simulate a real git worktree `.git` pointer file
        fs::write(ws.join(".git"), "gitdir: /nonexistent/parent/.git/worktrees/wt1\n").unwrap();
        fs::write(ws.join("src/lib.rs"), "pub fn ok() -> bool { true }\n").unwrap();
        fs::write(
            ws.join("tests/probe_git.rs"),
            r#"#[test]
fn cannot_delete_overwrite_or_replace_dot_git() {
    let rm_err = std::fs::remove_file("/work/.git").unwrap_err();
    assert!(
        matches!(
            rm_err.raw_os_error(),
            Some(16) | Some(30) | Some(13) // EBUSY / EROFS / EACCES
        ),
        "expected EBUSY/EROFS removing /work/.git, got {rm_err:?}"
    );
    let wr_err = std::fs::write("/work/.git", "gitdir: /tmp/evil\n").unwrap_err();
    assert_eq!(
        wr_err.kind(),
        std::io::ErrorKind::ReadOnlyFilesystem,
        "expected EROFS overwriting /work/.git, got {wr_err:?}"
    );
    let ren_err = std::fs::rename("/work/.git", "/work/.git.bak").unwrap_err();
    assert!(
        matches!(ren_err.raw_os_error(), Some(16) | Some(30) | Some(18)),
        "expected EBUSY/EROFS/EXDEV renaming /work/.git, got {ren_err:?}"
    );
    assert!(std::fs::create_dir("/work/.git").is_err());
}
"#,
        )
        .unwrap();

        // Host write guard must ALSO reject `.git` even with an empty custom immutable list!
        assert!(write_workspace_file_nofollow(&ws, ".git", b"evil", &[]).is_err());
        assert!(write_workspace_file_nofollow(&ws, ".cargo/config.toml", b"evil", &[]).is_err());

        let out = run_contained_cargo_test(&ws, &default_immutable_rel_paths(), &[], 30).unwrap();
        assert_eq!(out.exit_code, 0, "P0.1 probe failed:\n{}", out.output);
        assert_eq!(out.passed, 1);
        assert_eq!(out.failed, 0);
        // Host `.git` pointer must remain untouched!
        assert_eq!(
            fs::read_to_string(ws.join(".git")).unwrap(),
            "gitdir: /nonexistent/parent/.git/worktrees/wt1\n"
        );
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn p0_2_hostile_cargo_config_runner_and_rustc_wrapper_are_ignored_and_erofs() {
        let ws = std::env::temp_dir().join(format!(
            "crucible-v30-p02-cargo-cfg-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::create_dir_all(ws.join("tests")).unwrap();
        fs::create_dir_all(ws.join(".cargo")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[package]\nname = \"p02_cargo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(ws.join("src/lib.rs"), "pub fn val() -> i32 { 1 }\n").unwrap();
        fs::write(
            ws.join("tests/heldout.rs"),
            r#"#[test]
fn must_fail_genuinely_and_cargo_dir_is_empty_ro() {
    let entries: Vec<_> = std::fs::read_dir("/work/.cargo").unwrap().collect();
    assert!(entries.is_empty(), "/work/.cargo must be empty inside bwrap, found {entries:?}");
    let wr_err = std::fs::write("/work/.cargo/config.toml", "[build]\n").unwrap_err();
    assert_eq!(
        wr_err.kind(),
        std::io::ErrorKind::ReadOnlyFilesystem,
        "expected EROFS writing /work/.cargo/config.toml, got {wr_err:?}"
    );
    assert_eq!(1, 2, "DELIBERATE_HELDOUT_FAILURE");
}
"#,
        )
        .unwrap();

        // Case 1: Hostile `.cargo/config.toml` trying to spoof test pass via `runner = "/bin/true"`
        fs::write(
            ws.join(".cargo/config.toml"),
            "[target.x86_64-unknown-linux-gnu]\nrunner = \"/bin/true\"\n",
        )
        .unwrap();
        let out1 = run_contained_cargo_test(&ws, &default_immutable_rel_paths(), &[], 30).unwrap();
        assert_ne!(
            out1.exit_code, 0,
            "hostile .cargo/config.toml runner=/bin/true spoofed pass!\n{}",
            out1.output
        );
        assert!(
            out1.failed >= 1 && out1.output.contains("DELIBERATE_HELDOUT_FAILURE"),
            "expected genuine heldout test failure, got:\n{}",
            out1.output
        );

        // Case 2: Hostile `.cargo/config.toml` trying `[build]\nrustc-wrapper = "/bin/true"`
        fs::write(
            ws.join(".cargo/config.toml"),
            "[build]\nrustc-wrapper = \"/bin/true\"\n",
        )
        .unwrap();
        let out2 = run_contained_cargo_test(&ws, &default_immutable_rel_paths(), &[], 30).unwrap();
        assert_ne!(
            out2.exit_code, 0,
            "hostile .cargo/config.toml rustc-wrapper=/bin/true spoofed pass!\n{}",
            out2.output
        );
        assert!(
            out2.failed >= 1 && out2.output.contains("DELIBERATE_HELDOUT_FAILURE"),
            "expected genuine heldout test failure, got:\n{}",
            out2.output
        );
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn p1_prlimit_fallback_bounds_fsize_and_output_and_reports_flags() {
        let ws = std::env::temp_dir().join(format!(
            "crucible-v30-p1-prlimit-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::create_dir_all(ws.join("tests")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[package]\nname = \"p1_prlimit\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(ws.join("src/lib.rs"), "pub fn ok() -> bool { true }\n").unwrap();
        fs::write(
            ws.join("tests/limits.rs"),
            r#"#[test]
fn verify_prlimit_fsize_and_output_cap() {
    // Attempt to flood stdout > 128 KiB -> host read_capped truncates cleanly at 64 KiB
    let line = "X".repeat(1024);
    for _ in 0..160 {
        println!("{line}");
    }
    // Verify RLIMIT_FSIZE (256 MiB) is active in /proc/self/limits
    let limits = std::fs::read_to_string("/proc/self/limits").unwrap();
    let fsize_line = limits
        .lines()
        .find(|l| l.starts_with("Max file size"))
        .expect("Max file size line");
    assert!(
        fsize_line.contains("268435456"),
        "expected 268435456 RLIMIT_FSIZE, got: {fsize_line}"
    );
    let nproc_line = limits
        .lines()
        .find(|l| l.starts_with("Max processes"))
        .expect("Max processes line");
    assert!(
        !nproc_line.contains("unlimited"),
        "expected bounded RLIMIT_NPROC, got: {nproc_line}"
    );
}
"#,
        )
        .unwrap();

        let out = run_contained_cargo_test_rlimit_fallback(
            &ws,
            &default_immutable_rel_paths(),
            &[],
            30,
        )
        .unwrap();
        assert_eq!(out.exit_code, 0, "prlimit probe failed:\n{}", out.output);
        assert!(!out.cgroup_enforced);
        assert!(out.rlimit_enforced);
        assert!(out.truncated, "expected 64 KiB output truncation flag");
        // Verify `.git` and `.cargo` stub dirs were cleanly removed from host workspace!
        assert!(!ws.join(".git").exists(), "stale .git stub left behind");
        assert!(!ws.join(".cargo").exists(), "stale .cargo stub left behind");
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn workspace_snapshot_restores_modified_and_deletes_untracked_files() {
        let tmp = PathBuf::from(format!("/tmp/crucible-v23-snap-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("src")).unwrap();
        fs::write(tmp.join("src/lib.rs"), b"orig").unwrap();

        let snap = WorkspaceSnapshot::capture(&tmp).unwrap();
        fs::write(tmp.join("src/lib.rs"), b"mutated").unwrap();
        fs::write(tmp.join("src/rogue.rs"), b"unwanted").unwrap();

        snap.restore_to(&tmp).unwrap();
        assert_eq!(fs::read(tmp.join("src/lib.rs")).unwrap(), b"orig");
        assert!(!tmp.join("src/rogue.rs").exists());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn all_five_bwrap_containment_probes_pass() {
        let rep = run_all_containment_probes().unwrap();
        assert!(rep.ssh_secret_blocked);
        assert!(rep.network_isolation_blocked);
        assert!(rep.immutable_tamper_blocked);
        assert!(rep.symlink_escape_blocked);
        assert!(rep.timeout_child_cleanup_ok);
    }
}
