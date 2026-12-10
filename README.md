# Askel

[![Release](https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date)](https://github.com/GlassOnTin/askel/releases/latest)
[![Build](https://img.shields.io/github/actions/workflow/status/GlassOnTin/askel/ci.yml?branch=main&style=flat-square)](https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-orange?style=flat-square)](LICENSE)

Askel is a resident runtime for local language models. A GGUF model stays
loaded while it forges small WebAssembly tools, tests them against recorded
cases, and composes them into working systems. Finished tools run on their
own with the model unloaded, pack into signed single-file `.ask` cartridges,
and sit on a copy-on-write tree that rolls back workspace files and model
state together.

A chat model plus Python or shell is simpler for a one-off answer. Askel is
for tools you keep, test, and reuse.

English · [简体中文](docs/zh/README.md) · [Español](docs/es/README.md) · [Français](docs/fr/README.md) · [Deutsch](docs/de/README.md) · [Português](docs/pt/README.md) · [Русский](docs/ru/README.md) · [日本語](docs/ja/README.md) · [한국어](docs/ko/README.md) · [العربية](docs/ar/README.md) · [हिन्दी](docs/hi/README.md) · [বাংলা](docs/bn/README.md)

## Install

Linux `x86_64`/`aarch64` and macOS Apple Silicon:

```sh
curl -fsSL https://raw.githubusercontent.com/GlassOnTin/askel/main/install.sh | sh
```

Windows `x86_64`: download the `.zip` from [releases](https://github.com/GlassOnTin/askel/releases)
and check it against `SHA256SUMS.txt` (`Get-FileHash -Algorithm SHA256`).
`install.sh` does the same check on Linux and macOS before extracting.

Or build from source; the repo pins Rust 1.97.1:

```sh
git clone https://github.com/GlassOnTin/askel.git
cd askel
cargo build --release --bin askel
export PATH="$PWD/target/release:$PATH"   # PowerShell: add target\release to PATH
```

First run. `tour` needs no model download and no GPU:

```sh
askel tour                 # capability tour: WASIp2 forge, QuickCheck, .ask cartridge
askel doctor               # readiness tiers for this machine
askel models               # hardware fit and Qwen presets
askel pull qwen2.5-1.5b    # ~1.1 GiB download, ~1.7 GiB RAM, 0 MiB VRAM
askel --auto               # pick the best model and backend for this host
```

A forged tool with a UI serves on loopback with `askel ui --root <tool>`.

## A first run

`askel tour` runs the loop a session uses, without a model download: probe
the host, load the 9-tool WASIp2 prelude, forge a typed tool with zero
rustc, run QuickCheck laws, check the sandbox and a deterministic hardware
replay, then pack and tamper-test a signed `.ask` cartridge. Recorded output
on a 3x RTX 5090 workstation; step 1 reflects the host it ran on:

```text
askel 0.1.0 · tour (0 GGUF · 0 rustc required · 0 MiB VRAM · disposable sandbox)
[1/6] setting:   AMD Ryzen 9 9950X 16-Core Processor (32T, AVX-512 VNNI), RAM 192.7/249.4 GiB avail, 3x NVIDIA PCIe GPU, display=sixel/P6 capable · forge=rustc+kernel (2.2 ms, 0 /dev opens)
[2/6] prelude:   9 verified WASIp2 tools · Hoogle `pcm -> csv`=pcm_samples, `csv -> svg`=plot_svg, `svg -> p6`=svg_render
[3/6] forge:     cas_fir3 (0.86 ms) + 5-stage tour_scope :: utf8 -> p6 (1.09 ms, 5981 B, ill-typed pipe rejected)
[4/6] laws:      QuickCheck roundtrip=64/64 PASS + shrinker caught partial input · compose memo 1589x fuel speedup (5 hits)
[5/6] safety:    hw:replay deterministic bus (0 /dev opens) + UntrustedExternal -> TaintEscalationDenied
[6/6] cartridge: packed tour_scope.ask (368784 B, 6 tools + 1 CAS blob, 1B tamper=PayloadTampered) -> 320x160 P6

Tour complete in 6321 ms (0 GGUF, 0 MiB VRAM).
```

In an interactive session the same loop runs against a real model: describe
what you want, and the model forges, tests, and composes tools, folding
drafts away once their gates pass.

Walkthroughs with CLI reproduction commands: [docs/examples/](docs/examples/).
Those pages document equivalent CLI tools; they do not replay the recorded
model sessions.

## What you get

- Tools carry a typed `in -> out` signature, regression tests, a content hash,
  and optional QuickCheck properties with counterexample shrinking. An upgrade
  that breaks a prior test is rejected, and any version rolls back by hash.
- Tools run as WASIp2 components with fuel and memory caps and no ambient
  access to host memory, filesystem, network, or devices. Hardware (USB, SCSI
  SG_IO, HID, serial, I2C, SPI, GPIO, PCM audio) is an explicit capability
  grant on `askel:hw/bus`; a recorded session can replay hardware effects
  deterministically from a `.hwjsonl` transcript.
- Workspace files and model KV/SSM state live on one copy-on-write tree: fork
  a branch, park it in RAM or NVMe, or rewind bit-for-bit. Rollback does not
  undo hardware or other external side effects.
- `askel pack` bundles tools, tests, and weight blobs into a signed
  single-file `.ask` cartridge (ML-DSA-65 + SHA-256). `askel unpack` verifies
  the signature, rejects unknown authors by default, and replays every bundled
  test with no hardware attached.

## Platforms

Native `x86_64` and `aarch64` Linux, including Raspberry Pi 5, plus `aarch64`
macOS and `x86_64` Windows. Compute backends: CUDA `sm_80` to `sm_120` with
multi-GPU pipeline parallel, Vulkan, and AVX-512 and ARM NEON/SDOT CPU paths.
Direct hardware bus bindings and the human-seat buses
(`hw:tty`, `hw:gui`) need Linux. UEFI bare-metal execution is experimental:
tested under QEMU/OVMF only ([docs/baremetal-gates.md](docs/baremetal-gates.md)).
Verification records and benchmarks against llama.cpp: [forge/verification/](forge/verification/).

## Limits

- Local reasoning scales with your RAM and VRAM; there is no cloud fallback.
- Tools get no shell or desktop access unless you grant it (`--allow-tty`,
  `--allow-gui`).
- aarch64 verification is qemu-aarch64 plus native ARM64 CI, not physical
  Raspberry Pi 5 silicon.
- The gates check recorded cases, properties, resource limits, and imports.
  They catch regressions and capability leaks; they do not prove full
  correctness.

## More

- [VISION.md](VISION.md): thesis, axioms, non-goals
- [SECURITY.md](SECURITY.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md)
- CLI, session, and loopback UI in 12 languages; follows `ASKEL_LANG`/`LANG`
  or `--lang <code>`. UI strings go through the [translation
  page](docs/translate.html); the README is English-first, and the locale
  pages (`docs/<locale>/README.md`) are stubs you can translate. Details in
  [docs/i18n.md](docs/i18n.md).
- Host runtime: AGPL-3.0-or-later. Tools and `.ask` cartridges you build carry
  your own license ([NOTICE](NOTICE)).

*Askel* comes from Old Norse *Áskell*, the root of *Haskell*, and Finnish
*askel*, a step.

Copyright (C) 2026 GlassOnTin.