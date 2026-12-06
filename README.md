# Crucible

Run a local AI agent on Linux that reads, edits, and tests your code, builds its own reusable tools and graphical apps, and talks to attached hardware. Everything runs privately on your own CPU or GPU with no API keys, cloud accounts, or Python runtime. Licensed AGPL-3.0-or-later.

```bash
cargo build --release --bin crucible
./target/release/crucible models            # see which Qwen models fit your RAM / GPUs
./target/release/crucible pull qwen2.5-1.5b # download a model locally
cd my-project && /path/to/crucible --auto   # open an interactive session
```

Inside a session, talk to it in plain English or use slash commands (`/help` lists them):

```text
my-project> find why the parser test is failing and fix it
my-project> /diff                           # inspect edits (/rollback to undo, /promote to commit)
my-project> build a terminal CD player for the connected USB optical drive
my-project> /gfx cd_deck kitty hw:cdrom     # run the compiled app directly in the terminal
```

## What It Does

- **Safe code editing and rollback:** Explores repositories, runs `cargo test --offline` inside an unprivileged `bubblewrap` (`bwrap`) sandbox with read-only tests, and stages edits on an isolated branch. `/rollback` rewinds both the files and the model's memory to before the attempt.
- **Builds its own tools and UIs:** When a task needs a custom analyzer, calculator, or interactive UI, the model writes Rust, compiles it offline to a sandboxed WebAssembly (`WASIp2`) component with zero network or filesystem permissions, and saves it so you can re-run it anytime (including standalone via `crucible gfx` with `0 MiB` VRAM and no model loaded).
- **Sees its own graphical output:** Graphical tools render pixel frames (`PPM P6`) to your terminal (`Kitty`, `iTerm2`, `Sixel`, including over SSH to mobile terminals) or a local browser tab. When a vision projector (`mmproj`) is present, rendered frames automatically feed back into the model's visual layers so it can spot and fix layout or font bugs itself.
- **Fast project switching:** Model state stays in memory as a copy-on-write tree. Background projects park to RAM or NVMe at `0 MiB` GPU VRAM and resume in milliseconds when you `/switch` back; `/model` swaps between CPU and GPU models mid-session without losing history.

## CLI Commands

Requires x86_64 Linux, `rustup` (`rustc >= 1.97.0`, pinned in `rust-toolchain.toml`), and `bwrap`. `crucible doctor` and `crucible test` work before downloading any model.

```text
crucible [dir]            open a project interactively (--auto picks best model/backend)
crucible ask <prompt...>  one-shot question in the current directory (saves/resumes session)
crucible models [--all]   check host RAM/VRAM fit, installed models, and download presets
crucible pull <preset>    download a Qwen GGUF model (0.5B to 125B, --dry-run supported)
crucible gfx <tool> [arg] run a saved WebAssembly graphical tool in the terminal (0 MiB VRAM)
crucible test [dir]       run sandboxed offline cargo test on a Rust workspace
crucible demo [--auto]    run a disposable guided tour of open, ask, fork, test, and rollback
crucible doctor           check bwrap, rustc pin, sandbox mode, installed models, and GPUs
```

## Architecture

Crucible keeps the native host small (inspired by [llm.asm](https://github.com/alesha-pro/llm.asm), [llama.cpp](https://github.com/ggml-org/llama.cpp), [tinygrad](https://github.com/tinygrad/tinygrad), [Wasmtime](https://github.com/bytecodealliance/wasmtime), and [bubblewrap](https://github.com/containers/bubblewrap)) and pushes orchestration, tools, device protocols, and UIs into WebAssembly:

```text
+------------------------------------------------------------------+
|  WASIp2 Tools, Drivers & UIs   (0 network/filesystem authority)  |
+------------------------------------------------------------------+
|  Minimal Native Floor          (inference, CoW state, W^X host)  |
+------------------------------------------------------------------+
|  Linux Supervisor              (namespaces, IOMMU, raw buses)    |
+------------------------------------------------------------------+
```

Hardware access is exposed only as a capability-gated raw packet and PCM audio bus (`crucible:hw/bus`), so device drivers compile into WebAssembly components rather than bloating the host binary.

## Speed & Hardware Fit

Runs at `0 MiB` VRAM on x86_64 CPUs by default, or across `1` to `3` NVIDIA Blackwell GPUs (`--gpu` / `--auto`). Single-run measurements on a Ryzen 9 9950X (`MemoryMax=16G`) and RTX 5090 GPUs (full logs in [forge/verification/](forge/verification/), `V1` to `V48`):

| Workload | Measured | Notes |
| :--- | :--- | :--- |
| `Qwen4-35B-A3B` (`Q4_K_XL`, `1×` RTX 5090) | `3,749 tok/s` prompt, `131 tok/s` gen | `169 tok/s` with `K=2` speculative decode; idle GPUs stay at `0 MiB` |
| `Qwen3.8-125B` (`Q4_K_XL`, `3×` RTX 5090) | `2,663 tok/s` prompt, `76-101 tok/s` gen | `1.55×` `llama.cpp` prompt speed; `llama.cpp` is faster past `2k` context (`96.5 tok/s`) |
| `Qwen2.5-1.5B` (`Q4_K_M`, `16`-thread CPU) | `1,311 tok/s` prompt, `48.2 tok/s` gen | `0 MiB` VRAM; `93.5%` of `llama.cpp` CPU generation (`51.6 tok/s`) |
| Switching across `4` open repos (`125B`) | `514 ms` wake vs `88.7 s` re-read | Exact state restore; parked projects hold `0 MiB` GPU VRAM |

## Current Limits

- GPU mode currently supports NVIDIA Blackwell (`sm_120`); other x86_64 machines run CPU mode (`Qwen2.5` and `Qwen3` GGUFs).
- Long-context (`> 2k`) `125B` GPU generation (`76.0` vs `96.5 tok/s`) and CPU generation (`-6.5%`) are slightly slower than `llama.cpp`.
- Linux hardware passthrough currently covers `SG_IO` packet devices (`/dev/sr*`, `/dev/sg*`); raw USB, serial, and bare-metal DMA backends are not wired yet.
- Visual self-inspection currently supports `Qwen4` static-frame `mmproj` projectors; video streams and CPU-mode vision models are not wired yet.
- `crucible-serve` binds `127.0.0.1:18790` by default; TLS termination is out of scope.

## Build & Docs

```bash
cargo build --release --workspace --locked
cargo test --workspace --locked
./target/release/crucible-bwrap-test --selfcheck
```

- [VISION.md](VISION.md) · [SECURITY.md](SECURITY.md) · [AGENTS.md](AGENTS.md) · [Verification Logs (`V1`-`V48`)](forge/verification/) · [LICENSE](LICENSE)
