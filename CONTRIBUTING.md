# Contributing to Askel

Askel is licensed under `AGPL-3.0-or-later` ([LICENSE](LICENSE), [NOTICE](NOTICE)). Independent `.wasm` components and signed `.ask` cartridges authored by users and invoked over `WASIp2`, `stdio`, or explicit capability interfaces are separate works and carry their authors' chosen licenses.

## Build and test prerequisites

- Rust `1.97.1` via `rustup` (pinned automatically by [rust-toolchain.toml](rust-toolchain.toml); `wasmtime` 51 requires `rustc >= 1.97.0`):
  ```sh
  rustup toolchain install 1.97.1 --profile minimal
  rustup target add wasm32-wasip2
  ```
- Optional on Linux: `bubblewrap` (`bwrap`) for unprivileged namespace containment during offline Rust guest compilation and `askel-bwrap-test`.

## Required checks before opening a pull request

Run the green-light sequence from the repository root:

```sh
# 1. Fast i18n, translation-export, and 12-README parity gates (< 10 s)
./scripts/check-i18n-hardcoded.sh
python3 scripts/check-i18n-coverage.py
python3 scripts/i18n_export.py && git diff --exit-code -- docs/i18n/strings.json
python3 scripts/check-readme-i18n.py

# 2. Workspace release build, unit tests, and headless bwrap self-check
cargo build --release --workspace --locked
cargo test --workspace --locked
./target/release/askel-bwrap-test --selfcheck
```

For CPU-only runs on a GPU workstation, set `CUDA_VISIBLE_DEVICES=""` and `ASKEL_VULKAN_VISIBLE_DEVICES=""`. Otherwise parallel Vulkan tests can load vendor GLX libraries into the same process as the W^X mapping assertions. GPU-free CI does not need these overrides.

On macOS and Windows (where `askel-host` is Linux-only), build and verify the portable binary directly:

```sh
RUSTFLAGS="-D warnings" cargo build --release --locked --bin askel
./target/release/askel doctor
./target/release/askel tour --no-gfx
```

## EFI development and recording

The x86_64 UEFI application is **experimental**. Physical motherboard boot is verified on one board: on 2026-12-11 `ASKEL.EFI` booted from USB virtual media on a GMKtec M6 Ultra, completed its run, and persisted a `PASS` `AskelReceipt` that the companion `askel-receipt-viewer` read back on-panel. Physical GPU execution, Secure Boot, runtime-service virtualization, and native reset behavior remain unverified. The commands below use an isolated synthetic ESP and writable OVMF variable store; they do not modify `/boot/efi` or reboot the host.

On Linux, install the additional development dependencies:

```sh
rustup target add x86_64-unknown-uefi
sudo apt-get install qemu-system-x86 ovmf dosfstools mtools
```

Build the workspace, then run the original regression gate and the retained-evidence runner:

```sh
cargo build --release --workspace --locked
./target/release/askel-v67-verify --require-ovmf
./target/release/askel-v68-verify --tcg --artifact-dir target/efi-runs/manual-tcg
```

V67 retains its optional OVMF skip unless `--require-ovmf` is present and always uses TCG for a portable regression boot. V68 always performs an OVMF boot inside QEMU; it does not test physical firmware. Use a new or empty artifact directory for each run. Without `--tcg`, V68 uses accessible KVM and falls back to TCG. `--efi-bin <ASKEL.EFI>` tests a supplied image instead of rebuilding it, including an image extracted from a release archive.

Each run records `manifest.json` (`askel.efi.run.v1`), exact EFI/ESP/OVMF inputs, hashes, tool versions and argv, serial/QEMU/QMP logs, GOP screenshots when available, and staging/receipt/uninstall evidence. Failed runs use the same layout and retain their failure gate and error. `source.diff` is added for a dirty tracked worktree; untracked filenames are listed in `git-status.txt`, but their contents are not included in that diff. Release evidence requires a clean tree. This is artifact recording, not deterministic QEMU replay.

Two further gates build on the same runner. `askel-v70-verify` (B2.2) exercises the bounded post-ExitBootServices reset: a `fault=panic|trap` key in the staged `boot.cfg` injects a fault before the receipt write, and each scenario (1 completion + 3 panic + 3 trap by default) retains its own evidence directory; fault scenarios boot without `-no-reboot` so a guest reset is observed rather than converted to shutdown. `askel-v71-verify` (B1.2 skeleton) boots OVMF with a vfio-pci-attached GB202 and the real firmware bundle; its preflight refuses cleanly unless the target is already bound to `vfio-pci` (it never binds or unbinds anything itself) and KVM is available (no TCG fallback). The live B1.2 run procedure is `docs/b12-safe-test-strategy.md`.

For interactive machine-level debugging, start QEMU paused with a loopback-only gdbstub. GDB mode always selects TCG; this is the configuration verified for attach/continue:

```sh
./target/release/askel-v68-verify --gdb 1234 --artifact-dir target/efi-runs/manual-gdb

gdb -nx askel/efi/target/x86_64-unknown-uefi/release/askel-efi.efi \
  -ex 'target remote 127.0.0.1:1234' \
  -ex 'info registers' \
  -ex 'x/16i $rip'
```

Inspect registers, memory, and disassembly. `info files` reports the PE entry address; for an automated debug run, use `break *<entry>` followed by `continue`, then `delete breakpoints` and `detach` after inspecting the stopped image. Detaching resumes the VM without keeping GDB connected during `ResetSystem`. Use `continue` directly for interactive sessions and check the recorded receipt afterward. `--timeout <seconds>` changes the boot bound for failure reproduction; GDB mode defaults to 3600 seconds.

QEMU's gdbstub has no authentication; keep it on loopback and only use a disposable VM. Source-level debugging is not claimed unless the PE image supplies usable symbols and the load-address relocation is verified separately. See [baremetal-gates.md](docs/baremetal-gates.md) for the physical gates that remain pending.

## Translations (12 locales)

You can improve or add a translation without installing Rust using the browser-based [translation editor](docs/translate.html), or by editing `locales/<code>.json` and regenerating `docs/i18n/strings.json` via `python3 scripts/i18n_export.py`. The README pages under `docs/<locale>/` are English-first stubs; translate one by editing the file directly and opening a pull request. See [docs/i18n.md](docs/i18n.md) for details.

## Engineering and claim discipline

- Read [AGENTS.md](AGENTS.md) and [SECURITY.md](SECURITY.md) before changing sandbox, capability, or state-tree code.
- Device drivers, protocol codecs, and web UIs belong in `W^X` `WASIp2` components (`0` network and `0` filesystem WASI imports), not as device-specific shims in native Rust.
- Back performance, security, and verification claims with reproducible commands and measured counts; avoid unmeasured marketing adjectives.
- Write commit messages and pull request descriptions in plain English without AI attribution footers.
