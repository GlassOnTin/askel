# Crucible

Crucible is a small runtime close to bare-metal hardware.
It starts nearly empty: a local model, resident memory, a raw hardware bus, and a WebAssembly sandbox.
Ask in plain words. Crucible uses an existing tool or builds the driver and screen interface it needs.
You need no coding knowledge. The model handles code out of sight.

## What you can do

- Play an audio CD from a plugged-in USB drive, with touch controls.
- Chart readings or other data.
- Inspect a statement and explain what it contains.
- Build a small controller for attached hardware.

Crucible knows the attached hardware and its inventory of tools.
Tools are tiny, stateless WebAssembly components with zero ambient permissions.
They live in the model's normal context and copy-on-write memory tree, ready for new work without weighing the machine down.

Hardware replies and rendered screen pixels return directly to the model.
Pixels enter its visual layers with 0 MiB extra GPU VRAM.
It sees its own output and corrects mistakes before handing the result to you.

```text
You: Make a CD player for the connected USB audio CD.
Crucible: Found ASUS optical drive (5 tracks). Building disc driver and touch screen...
Crucible: Text rendered mirrored on first pass; fixed glyph layout and active track badge.
Crucible: Ready. Tap PLAY, |<<, >>|, or any track on screen.
You: Launch the player again later without loading the model.
$ crucible gfx cd_deck kitty hw:cdrom
```

## Install

x86_64 Linux, from source:

```sh
# Install git, bubblewrap, and rustup first.
git clone https://github.com/GlassOnTin/crucible.git
cd crucible
cargo build --release --bin crucible
export PATH="$PWD/target/release:$PATH"
crucible models
crucible pull qwen2.5-1.5b   # or: crucible pull qwen4
crucible --auto
```

## Pros and cons

A conventional OS gives an agent thousands of pre-installed apps, drivers, services, and your full shell permissions.
Crucible keeps a minimal hardware floor and builds sandboxed WebAssembly tools and drivers only as needed.

**Pros**

- Less pre-installed software and zero ambient network or filesystem authority inside tools.
- Little tool clutter: capabilities stay small, stateless, and part of the model's normal context.
- Direct hardware and visual pixel feedback (`0 MiB` extra VRAM) so it spots and fixes its own bugs.
- Undo rewinds state and model memory together; parked sessions hold `0 MiB` VRAM and wake in ~0.5 s.

**Cons**

- Today it builds from source on x86_64 Linux (`rustc` 1.97.1 + `bubblewrap`); the bare-metal microVM path currently covers GPU compute queues.
- GPU acceleration currently requires NVIDIA Blackwell (`sm_120`); other machines run CPU mode (`Qwen2.5`/`Qwen3`).
- The raw hardware bus currently covers Linux `SG_IO` packet devices (such as optical and block drives); raw USB, serial, and GPIO are still to come.
- Local model capability is bounded by your RAM and VRAM, and long-context decode is ~7-20% behind `llama.cpp`.
- Tools are self-contained rather than wrapping desktop apps or internet scripts.

Read [VISION.md](VISION.md), [SECURITY.md](SECURITY.md), [AGENTS.md](AGENTS.md), [verification V1-V48](forge/verification/), and [LICENSE](LICENSE) (AGPL-3.0-or-later).
