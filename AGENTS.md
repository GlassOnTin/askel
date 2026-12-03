# Agent rails for crucible sessions

Rules for any agent (human- or AI-driven) working in this repository. If your
harness reads a different context file, point it here.

## Green light

Work is done when these all pass in sequence, run from the repo root:

```bash
cargo build --release --workspace
cargo test --workspace
./target/release/crucible-bwrap-test --selfcheck
```

`--selfcheck` runs the whole workspace with the session bus scrubbed; a suite
that only passes with a desktop session attached is broken, not done.

## Environment facts (verified 2026-12-02)

- Toolchain: `rust-toolchain.toml` pins rustc 1.97.1 — wasmtime 51 requires
  >= 1.97.0 and the distro `/usr/bin/rustc` (1.93.1) fails at resolution. Use a
  rustup shim; `RUSTUP_TOOLCHAIN=1.97.1` also works.
- Headless shells have no user bus. `run_contained_cargo_test`
  (`forge/crucible-serve/src/sandbox_exec.rs`) probes a no-op `systemd-run
  --user --scope` and falls back to bare `bwrap`; keep any new gate working in
  both modes. Do not restore the version-check-only gate.
- GPUs are in use by `llama-qwen` (`systemctl --user status llama-qwen.service`).
  GPU gates (`crucible-v*-verify`) assert 0 MiB on all GPUs and fail while the
  service holds VRAM. Stop it for a dedicated gate window, then restart it:
  `systemctl --user stop llama-qwen.service` … `start`.
- Sandbox binds `$HOME/.rustup` and `$HOME/.cargo`; honor `RUSTUP_HOME` /
  `CARGO_HOME` overrides in anything you add. Paths like `/home/ian` do not
  belong in library code — the pre-existing ones live in test/verify code only
  (found by the 2026-12-02 cohort audit).

## Claim discipline

- Every claim in a report carries a receipt: the command run and its output,
  left under `evidence/` or quoted from a re-runnable file.
- Unmeasured absolutes are not allowed. "47/47 unit tests pass" is a claim;
  "fully tested" is not.
- Falsifying a README or V-report claim with evidence is an expected finding,
  not a failure: record it, fix the doc or the code, whichever is wrong.
- Milestones follow house style: extend `forge/crucible-verify` with
  pre-registered gates and write the single-run evidence log to
  `forge/verification/V<N>.md` before landing. No milestone ships without its
  gate run.

## Services

Do not restart, stop, or configure anything outside this repository without an
explicit human instruction. `host/systemd/*.service.d` drop-ins are templates,
applied manually, never automatically.
