# Crucible

A local AI workspace for Linux, built from a single Rust binary. It holds your open repositories and the model's working memory together, runs the code and tools it writes inside sandboxes, and works with no cloud account or API key.

## What you can actually do with Crucible

You type into a prompt in your terminal. A local open-weight model reads your repository, edits files, runs tests, and shows its work. The things you can do with it:

- **Change code with a real undo.** Ask it to refactor a module or fix a failing test. Every session is a branch: file changes and the model's memory of your conversation are versioned together, so one `/rollback` command returns both to where they were. No half-applied edits with a model that still thinks they landed.
- **Ask for small tools that stay built.** Request a log analyzer, a unit converter, or an interactive UI with buttons and a canvas, in the terminal or the browser. The result is saved as a reusable WebAssembly tool you can run again anytime, even with no model loaded.
- **Talk to hardware.** Plug in a USB Audio CD drive and it can write the packet-command driver and a touch-controlled player on the spot, then look at its own rendered screen, feed the pixels back into the model, and fix a broken layout or mirrored font without you describing the visual bug.
- **Keep several projects open at once.** Parked repositories sit on disk or RAM using 0 MiB of GPU memory and wake in about half a second with their context intact, instead of making the model re-read everything from scratch. All of it runs on your machine, offline.

A session looks like this:

```text
$ crucible --auto
crucible 0.1.0, qwen2.5-1.5b on CPU, workspace: ~/src/my-project

my-project> the csv export drops empty columns, find out why and fix it
  read src/export.rs, tests/export.rs
  patched header alignment, 2 files changed
  cargo test --offline (sandboxed): 41 passed

my-project> /rollback
  rolled back files and conversation state

my-project> build me a tiny terminal UI that plots csv column sizes
  forged tool csv_plot (run anytime with: crucible gfx csv_plot)

my-project> /open ../other-repo
  parked my-project (0 MiB VRAM), opened other-repo
```

## Install and run

Requirements: an x86_64 Linux machine (Ubuntu, Debian, Arch, or Fedora), `git`, `bubblewrap`, and `rustup`. The repository pins its compiler in `rust-toolchain.toml`, so rustup automatically uses `rustc` 1.97.1.

```sh
# 1. Prerequisites (Debian/Ubuntu example; use pacman/dnf elsewhere)
sudo apt install git bubblewrap
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# 2. Clone and build
git clone https://github.com/GlassOnTin/crucible.git
cd crucible
cargo build --release --bin crucible
export PATH="$PWD/target/release:$PATH"

# 3. Check your machine and pick a model
crucible doctor              # verifies sandbox, rustc, wasm, models, GPUs
crucible models              # shows what fits your RAM/VRAM, numbered presets
crucible pull qwen2.5-1.5b   # small CPU model; use qwen4 on supported GPUs

# 4. Open a workspace (auto-selects model and backend)
cd ~/src/my-project
crucible --auto
```

`crucible demo --auto` gives a guided, disposable tour of switching, forking, testing, and rollback.

If you are contributing, run the workspace self-check before sending changes:

```sh
cargo build --release --workspace --locked
cargo test --workspace --locked
./target/release/crucible-bwrap-test --selfcheck
```

## Pros and cons vs. the status quo

The usual setup today is an agent CLI (Claude Code, OpenCode, Cursor) running on a normal OS, talking over HTTP to a cloud API or a local `ollama`/`llama-server`, and executing bash directly on your machine. Crucible replaces that stack with one runtime.

**Pros**

- **Undo that covers both sides.** File edits and model memory live in one copy-on-write state tree, so rollback is exact. A shell agent can `git checkout` your files, yet it cannot un-say a conversation.
- **Cheap project switching.** Parked workspaces hold 0 MiB VRAM and resume in ~0.5 s from saved state, rather than re-prefilling the whole context.
- **Generated code has no ambient power.** Synthesized tools, UIs, and device drivers run as WebAssembly with write-xor-execute memory and zero network or filesystem access by default; hardware access needs an explicit grant. The status quo runs model-written shell commands with your full user permissions.
- **It can see its own output.** Rendered frames feed back into the model's attention at 0 MiB extra GPU VRAM, so it can debug visual layouts itself.
- **Small operational footprint.** One Rust binary, offline, private, no Python or Node runtime, no API keys, and GPU memory returns to 0 MiB on exit.

**Cons**

- **Platform:** Linux x86_64 only, and you build from source (Rust 1.97.1 plus `bubblewrap`).
- **GPU support is narrow:** acceleration currently targets NVIDIA Blackwell (`sm_120`) cards. Other machines run CPU mode with Qwen2.5/Qwen3 models.
- **Model quality is bounded by your hardware.** Open-weight models that fit in laptop RAM trail frontier cloud models on hard tasks.
- **Slightly slower decode than `llama.cpp`:** a 125B model sustained past 2k tokens measured 76 vs 96.5 tok/s on GPU, and CPU decode measured -6.5%.
- **Hardware passthrough is limited:** Linux `SG_IO` packet devices (`/dev/sr*`, `/dev/sg*`) today, not raw USB, serial, or GPIO.
- **The sandbox is deliberately closed.** WebAssembly tools cannot open sockets or arbitrary files, so a workflow built on `curl` and `pip install` inside the tool has to run outside it.

## Further reading

- [VISION.md](VISION.md): architecture, trust tiers, and roadmap.
- [SECURITY.md](SECURITY.md): active containment boundaries and their limits.
- [AGENTS.md](AGENTS.md): working on this repository with an agent.
- [forge/verification/](forge/verification/): empirical benchmarks and lineage, V1 through V48.
- [LICENSE](LICENSE): AGPL-3.0-or-later.
