# Agent rails for Askel sessions

Rules for any agent (human- or AI-driven) working in this repository. If your
harness reads a different context file, point it here.

## Green light

Work is done when these all pass in sequence, run from the repo root:

```bash
cargo build --release --workspace
cargo test --workspace
./target/release/askel-bwrap-test --selfcheck
```

`--selfcheck` runs the whole workspace with the session bus scrubbed; a suite
that only passes with a desktop session attached is broken, not done.

EFI changes additionally require `./target/release/askel-v67-verify --require-ovmf`
and `./target/release/askel-v68-verify --tcg --artifact-dir <NEW_RUN_DIR>`, with
the retained V67/V68 evidence described in `CONTRIBUTING.md`.

## Environment facts (verified 2026-12-02)

- Toolchain: `rust-toolchain.toml` pins rustc 1.97.1 — wasmtime 51 requires
  >= 1.97.0 and the distro `/usr/bin/rustc` (1.93.1) fails at resolution. Use a
  rustup shim; `RUSTUP_TOOLCHAIN=1.97.1` also works.
- Headless shells may have no reachable user bus. `run_contained_cargo_test`
  (`forge/askel-serve/src/sandbox_exec.rs`) resolves the user bus with a
  `unix:path=` address, probes a no-op `systemd-run --user --scope -- /bin/true`,
  and falls back to bare `bwrap` when the probe fails. Keep any new gate working
  in both modes. Do not restore a `--version`-only gate.
- GPU gates (`askel-v*-verify`) assert `0 MiB` on isolated GPUs and fail
  while any resident host GPU service holds VRAM. Do not stop or restart host
  services autonomously; request explicit human approval before stopping a
  resident GPU daemon for a gate window.
- Sandbox binds `RUSTUP_HOME` (default `$HOME/.rustup`) and `CARGO_HOME`
  (default `$HOME/.cargo`). Honor `RUSTUP_HOME` / `CARGO_HOME` overrides in
  anything you add. Hardcoded user home paths do not belong in library or
  production CLI code.

## Claim discipline

- Every claim in a report carries a receipt: the command run and its output,
  left under `evidence/` or quoted from a re-runnable file.
- Unmeasured absolutes are not allowed. "47/47 unit tests pass" is a claim;
  "fully tested" is not.
- Falsifying a README or V-report claim with evidence is an expected finding,
  not a failure: record it, fix the doc or the code, whichever is wrong.
- Milestones follow house style: extend `forge/askel-verify` with
  pre-registered gates and write the single-run evidence log to
  `forge/verification/V<N>.md` before landing. No milestone ships without its
  gate run.

## Architectural rails

- Device drivers, binary protocol parsers, and interactive UIs belong in `W^X`
  `WASIp2` components over `askel:hw/bus@0.1.0` and `PPM P6`/JSON stdio,
  never as per-device shims in native Rust (`cdrom_hw.rs` was retired in `V47`).
- Rendered `P6` tool frames automatically feed native `mmproj` visual
  self-attention (`V48`) while keeping `ledger.jsonl` text-clean; do not add
  separate visual-inspection tool names or external font/asset dependencies to
  the native floor.
- Keep `forge/askel-engine/src/engine.rs` `< 2,500` LOC and
  `forge/askel-serve/src/agent_loop.rs` `< 1,050` LOC.

## Services

Do not restart, stop, or configure anything outside this repository without an
explicit human instruction. `host/systemd/*.service.d` drop-ins are templates,
applied manually, never automatically.
