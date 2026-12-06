# Crucible

Resident local LLM runtime and WebAssembly tool sandbox for Linux, written in Rust. Model weights and conversation state stay in memory across repositories; tools, UIs, and device drivers compile on the fly into isolated `WASIp2` components. Licensed AGPL-3.0-or-later.

```bash
cargo build --release --bin crucible
./target/release/crucible models            # check RAM/GPU fit and model presets
./target/release/crucible pull qwen2.5-1.5b # download a GGUF model
./target/release/crucible --auto            # open the current directory
```

Requires x86_64 Linux, `rustup` (`rustc >= 1.97.0`, pinned in `rust-toolchain.toml`), and `bubblewrap` (`bwrap`). Runs on CPU at `0 MiB` VRAM by default, or across NVIDIA Blackwell GPUs (`--gpu` or `--auto`) with zero Python or cuBLAS dependencies. `crucible doctor` and `crucible test` work with no model installed.

## How It Works

```text
+------------------------------------------------------------------+
|  WASIp2 Tools, Drivers & UIs   (0 network/filesystem authority)  |
+------------------------------------------------------------------+
|  Minimal Native Floor          (inference, CoW state, W^X host)  |
+------------------------------------------------------------------+
|  Linux Supervisor              (namespaces, IOMMU, raw buses)    |
+------------------------------------------------------------------+
```

- **Copy-on-write state across projects:** Model state (`KV` and recurrent `SSM` slabs) forms a copy-on-write tree. Background workspaces park to host RAM or NVMe at `0 MiB` GPU VRAM and wake in milliseconds instead of re-reading prompts; `/rollback` restores both Git files and model state together.
- **Tools and drivers in WebAssembly:** The model writes and upgrades its own `WASIp2` tools inside offline `bwrap` builds (`0` WASI network or filesystem imports). Hardware access goes through a minimal capability-gated packet and audio bus (`crucible:hw/bus`), keeping device protocols in WebAssembly rather than native Rust.
- **Closed-loop visual output:** Tools can emit raw pixel frames (`PPM P6`) for interactive terminal graphics (`Kitty`, `iTerm2`, `Sixel` over SSH) or local browser views. When a vision projector (`mmproj`) is present, rendered tool frames automatically feed back into the model's visual layers so it can inspect and fix its own UIs.
- **Contained workspace tests:** Agent test runs and `crucible test` execute `cargo test --offline` inside unprivileged `bwrap` namespaces with read-only `tests/`, `Cargo.toml`, `Cargo.lock`, and `build.rs`.

## Commands

```text
crucible [dir]            interactive workspace REPL (--auto selects model/backend; /help inside)
crucible models [--all]   list hardware fit, local models, and downloadable Qwen presets
crucible pull <preset>    download a Qwen GGUF preset (0.5B to 125B, --dry-run supported)
crucible ask <prompt...>  single-shot answer with automatic NVMe session save/wake
crucible gfx <tool> [arg] run a WASIp2 graphical tool in the terminal at 0 MiB VRAM
crucible test [dir]       run contained offline cargo test via bwrap
crucible demo [--auto]    guided disposable tour (open, ask, fork, test, rollback, promote)
crucible doctor           verify bwrap, rustc pin, sandbox containment, models, and GPUs
```

## Measured Performance

Single-run measurements on a Ryzen 9 9950X (`MemoryMax=16G`) and RTX 5090 GPUs. Full hardware receipts and step logs live in [forge/verification/](forge/verification/) (`V1` through `V48`).

| Workload | Crucible | Notes |
| :--- | :--- | :--- |
| `Qwen4-35B-A3B` (`Q4_K_XL`, `1×` RTX 5090) | `3,749 tok/s` prefill, `131 tok/s` decode | `169 tok/s` with `K=2` speculative decode; idle GPUs stay at `0 MiB` |
| `Qwen3.8-125B` (`Q4_K_XL`, `3×` RTX 5090) | `2,663 tok/s` prefill, `76-101 tok/s` decode | `1.55×` `llama.cpp` prefill; `llama.cpp` is faster past `2k` decode (`96.5 tok/s`) |
| `Qwen2.5-1.5B` (`Q4_K_M`, `16`-thread CPU) | `1,311 tok/s` prefill, `48.2 tok/s` decode | `0 MiB` VRAM; `93.5%` of `llama.cpp` CPU decode (`51.6 tok/s`) |
| `4`-project switch (`125B`, `12,673` tokens) | `514 ms` wake vs `88.7 s` re-prefill | `0` logit drift on wake; `0` GPU slabs held while parked |
| Host vision feedback (`mmproj-BF16`) | `0 MiB` extra GPU VRAM | `4.6e-4` max diff vs `llama.cpp` reference projector |

## Limits

- GPU acceleration currently targets NVIDIA Blackwell (`sm_120`); other x86_64 machines use the CPU backend (`Qwen2.5` and `Qwen3` GGUFs).
- Steady `> 2k`-token GPU decode on `125B` (`76.0` vs `96.5 tok/s`) and CPU decode (`-6.5%`) remain behind `llama.cpp`.
- Linux raw hardware passthrough currently covers `SG_IO` packet devices (`/dev/sr*`, `/dev/sg*`); raw USB, serial, and bare-metal DMA backends are not wired yet.
- Automatic visual feedback supports `Qwen4`'s static-frame `mmproj` projector; multi-frame video streams and CPU-mode vision models are not wired yet.
- `crucible-serve` binds loopback (`127.0.0.1:18790`) by default; TLS termination is out of scope.

## Build & Verify

```bash
cargo build --release --workspace --locked
cargo test --workspace --locked
./target/release/crucible-bwrap-test --selfcheck
```

## Lineage & Docs

Built on ideas from [llm.asm](https://github.com/alesha-pro/llm.asm) (minimal native floor), [llama.cpp](https://github.com/ggml-org/llama.cpp) (GGUF formats and reference benchmarks), [tinygrad](https://github.com/tinygrad/tinygrad) (version-pinned GPU headers), [Wasmtime](https://github.com/bytecodealliance/wasmtime) (`W^X` `WASIp2` sandboxing), and [bubblewrap](https://github.com/containers/bubblewrap) (unprivileged Linux namespaces).

- [VISION.md](VISION.md): thesis, axioms, split-plane architecture, and capability horizons.
- [SECURITY.md](SECURITY.md): trust boundaries, containment guarantees, and threat-model limits.
- [AGENTS.md](AGENTS.md): verification gates, claim discipline, and contributor rails.
- [forge/verification/](forge/verification/): empirical verification reports (`V1` through `V48`).
- [LICENSE](LICENSE): GNU Affero General Public License v3.0 or later.
