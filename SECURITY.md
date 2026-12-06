# Crucible Security Policy & Trust Boundaries

This document defines the active containment boundaries in Crucible (`v0.1.0`), what they prevent, and what remains outside the threat model.

## Active Trust Boundaries

1. **Unprivileged Build & Test Containment (`forge/crucible-serve/src/sandbox_exec.rs`)**
   - Every agent-invoked `cargo test --offline` runs inside `/usr/bin/bwrap --unshare-all --die-with-parent --clearenv` with isolated network (`lo` only; no external network or host loopback), no host `$HOME`, no `~/.ssh`, and no host Cargo credentials.
   - When a user D-Bus session is reachable, each invocation runs inside a transient `systemd-run --user --scope -p MemoryMax=16G -p TasksMax=256` cgroup (`cgroup_enforced = true`).
   - When no user D-Bus session is reachable (headless shells or CI containers), `bwrap` is wrapped in `/usr/bin/prlimit --nproc=<cur_uid_threads+256> --fsize=268435456` (`rlimit_enforced = true`) alongside hard wall-clock timeouts (`SIGKILL` + `--die-with-parent`) and a `64 KiB` stdout/stderr capture cap.
   - `/work/.git` is unconditionally mounted read-only (`--ro-bind`) when present, or blocked by an empty read-only mount when absent, preventing deletion, overwrite, rename, or planting of fake `.git` metadata.
   - `/work/.cargo` is unconditionally shadowed by an empty read-only directory (`0o555`), ignoring pre-existing hostile `.cargo/config.toml` directives (`runner`, `rustc-wrapper`) and failing runtime writes with `EROFS`.
   - `Cargo.toml`, `Cargo.lock`, `build.rs`, `tests`, `.git`, `.gitmodules`, `.gitattributes`, and `.cargo` are immutable by default. `.git`, `.gitmodules`, `.gitattributes`, and `.cargo` are always denied by `write_workspace_file_nofollow` and `artifacts/agent-orchestrator.wasm::decide_turn`, regardless of caller-supplied path lists.

2. **Hardened Host Git Worktree Executor (`forge/crucible-serve/src/git_worktree.rs`)**
   - All host `git` commands run through a single hardened runner with `env_clear()`, minimal safe environment (`PATH=/usr/bin:/bin`, `HOME=/nonexistent`, `GIT_CONFIG_NOSYSTEM=1`, `GIT_CONFIG_GLOBAL=/dev/null`, `GIT_TERMINAL_PROMPT=0`), mandatory safe `-c` overrides (`core.hooksPath=/dev/null`, `core.fsmonitor=false`, `diff.external=`, `core.sshCommand=/bin/false`, `protocol.ext.allow=never`, `credential.helper=`, `filter.lfs.smudge=`, `filter.lfs.clean=`, `core.autocrlf=false`), `--no-ext-diff --no-textconv` on diffs, a `30 s` kill timeout, and a `2 MiB` output cap.
   - Every `git_worktree_diff_verified`, `git_worktree_rollback_verified`, and `promote_to_git_branch_verified` first executes `GitWorktreeMeta::verify_integrity()`, confirming `<worktree>/.git` is a regular file (not a symlink or directory, opened with `O_NOFOLLOW`), its `gitdir:` target canonicalizes to `trusted_git_dir` under `<parent_repo>/.git`, and `rev-parse --git-dir` / `--git-common-dir` match. Any mismatch fails closed with `WorktreeMetadataTampered`.
   - `WorkspaceTaint::UntrustedExternal` workspaces never invoke host `git worktree`; they are forced onto `WorkspaceSnapshot` fallback and hard-denied on `promote` (`TaintEscalationDenied`).
   - Any rollback verification or filesystem restore failure fails closed (`RollbackFailed`), marks the workspace/worktree `poisoned = true`, aborts generation, and permanently refuses subsequent `diff` or `promote` (`WorkspacePoisoned`).

3. **`W^X` `WASIp2` Orchestrator, Tool Composition, Content-Addressed Blobs, Hardware Bus & Sandboxing (`crucible/runtime/src/sandbox.rs`, `forge/crucible-serve/src/{hw_bus.rs,hw_pcm.rs,wasm_cas.rs,wasm_tool_store.rs}`, `artifacts/agent-orchestrator.wasm`)**
   - Turn-state transitions, XML tool parsing, taint checks, and output truncation run inside `wasmtime` with `0` `rwxp` mappings and `0` WASI network or filesystem imports (`wasi:sockets`, `wasi:http`, `wasi:filesystem` absent; verified on rebuild in CI and enforced via static `PolicyDenied` inspection on `crucible tool import`).
   - Direct `WASIp2`-to-`WASIp2` composition (`crucible:tools/compose@0.1.0::call`) enforces a hard recursion cap (`MAX_COMPOSE_DEPTH = 8`), deducts callee fuel + call overhead from the caller's remaining fuel budget so nested calls cannot amplify compute limits, and executes inner tools with `hw_bus = None` so unattached callers cannot escalate into hardware access through composition.
   - Read-only content-addressed blob streaming (`crucible:blobs/cas@0.1.0::get`) accepts strictly `64`-char lowercase hex `SHA-256` digests (`0` `wasi:filesystem` imports, `0` directory listing or path discovery), caps slices at `4 MiB` per call, and charges caller `wasmtime` fuel proportional to bytes read (`16 MiB` / `10M` fuel default; `128 MiB` / `500M` fuel under `WasmResourceLimits::compute()`).
   - Hardware access (`crucible:hw/bus@0.1.0`: `info`, `xfer`, `pcm-write`, and `xfer` PCM capture opcodes across `SG_IO`, `usbfs`, `hidraw`, `termios` `8N1` `!HUPCL` serial, `gpiochip` v2, and PipeWire/ALSA PCM audio) enforces `O_NOFOLLOW`, explicit path attachment (`0` ambient device enumeration), and a `64 KiB` packet cap (`256 KiB` PCM capture ring cap). Microphone capture spawns lazily only when an explicitly attached tool requests capture and terminates via `SIGKILL` + `wait()` on stop or drop. Hardware attachment is denied by default on unattached tool invocations and `forge_wasm_tool` selftests (`CapabilityDenied`), and is permitted only when `WorkspaceTaint::Clean` holds (`UntrustedExternal` fails closed with `TaintEscalationDenied` across `agent-orchestrator.wasm`, `/pipe`, and the host floor).
   - Model-driven in-turn CoW design branching (`cow_branch` in `forge/crucible-serve/src/cow_forge_fold.rs`) caps concurrent branches at `MAX_IN_TURN_COW_BRANCHES = 4`, parks inactive checkpoints in host RAM (`0` GPU VRAM slabs retained), re-verifies Ed25519 signatures on `WasmToolStore::restore_tool_pins`, and fails closed with `TaintEscalationDenied` on `WorkspaceTaint::UntrustedExternal` in both `agent-orchestrator.wasm` and the host mux. Passive startup hardware discovery (`forge/crucible-serve/src/hw_setting.rs`) reads `/proc` and `/sys` metadata only (`0` `/dev/*` opens, `0` subprocesses).
   - Release installs (`install.sh`) verify `SHA256SUMS.txt` digests prior to archive extraction and abort without modifying `$PREFIX` on any mismatch.
   - `crucible-runtime` links strictly `libgcc_s.so.1`, `libm.so.6`, and `libc.so.6` (`0` `libcuda`, `0` `libpython`, `0` `libssl`).

4. **Local HTTP & Egress Surface (`forge/crucible-serve/src/main.rs`)**
   - `crucible-serve` binds loopback (`127.0.0.1:18790`) by default, enforces `Host`/`Origin` checks against DNS rebinding and CSRF, caps request bodies, and requires explicit flags plus bearer authentication for non-loopback binds.

## Non-Guarantees & Scope Limits

- **Immutable vs Unreadable Tests:** Verifier tests mounted `--ro-bind` at `/work/tests` are immutable (cannot be edited or bypassed), not unreadable; the agent can read test assertions inside `/work/tests`.
- **Same-UID Kernel/Hardware Boundary:** `bwrap` and `prlimit` provide unprivileged namespace and resource isolation, not a VM boundary against Linux kernel or speculative-execution exploits. In headless mode without `systemd-run --user`, `RLIMIT_NPROC` is per-UID across the host, so Crucible sets `--nproc=<cur_uid_threads+256>` rather than a global container PID cgroup.
- **Dirty Parent Worktrees:** `git worktree` forks anchor strictly at committed `HEAD`. Staged, unstaged, and untracked parent files are recorded in `parent_dirty_files` and left untouched in the parent checkout.
- **Remote Transport:** TLS termination and multi-tenant remote deployment are outside `v0.1.0` scope.

## Reporting a Vulnerability

Report security issues privately to the repository maintainer via GitHub Security Advisories on the project repository with reproduction steps, commit SHA, and host environment details (`uname -a`, `bwrap --version`, `git --version`).
