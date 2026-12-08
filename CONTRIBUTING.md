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

On macOS and Windows (where `askel-host` is Linux-only), build and verify the portable binary directly:

```sh
RUSTFLAGS="-D warnings" cargo build --release --locked --bin askel
./target/release/askel doctor
./target/release/askel tour --no-gfx
```

## Translations (12 locales)

You can improve or add a translation without installing Rust using the browser-based [translation editor](docs/translate.html), or by editing `locales/<code>.json` and regenerating `docs/i18n/strings.json` via `python3 scripts/i18n_export.py`. See [docs/i18n.md](docs/i18n.md) for details.

## Engineering and claim discipline

- Read [AGENTS.md](AGENTS.md) and [SECURITY.md](SECURITY.md) before changing sandbox, capability, or state-tree code.
- Device drivers, protocol codecs, and web UIs belong in `W^X` `WASIp2` components (`0` network and `0` filesystem WASI imports), not as device-specific shims in native Rust.
- Back performance, security, and verification claims with reproducible commands and measured counts; avoid unmeasured marketing adjectives.
- Write commit messages and pull request descriptions in plain English without AI attribution footers.
