# Crucible

Minimal runtime for hardware-resident language models. AGPL-3.0-or-later.

It starts nearly empty close to bare-metal hardware: a local model, a copy-on-write memory tree, a raw hardware bus, and a WebAssembly sandbox. Describe what you want in plain language; the model writes small WebAssembly tools, tests them, and composes them into working systems.

No coding knowledge required. Deep engineering stays available when you want it.

The model is the interface. Verified tools are the product.

## Scaling to complex engineering

Large codebases fail when a model must hold thousands of mutable lines in context at once. Crucible avoids that ceiling by building like a functional programming language for a language model.

Each tool is a small, stateless, verified function: a packet codec, an FFT, an FEM solver, a parser, a renderer, an instrument controller.

Tools are content-addressed. A monotonic regression ratchet rejects any upgrade that breaks a prior test, and any version rolls back by hash.

Once verified, a tool's internals leave active context. The model remembers the compact interface and tool inventory, then composes higher layers from trusted parts without growing prompt clutter.

Competing designs run on copy-on-write state branches. Dead branches discard both their state and the model's memory of them cleanly; surviving branches carry their proofs forward.

Hardware replies and rendered screen pixels feed directly back into the model's attention (at `0 MiB` extra GPU VRAM) so it checks and corrects its own output. Finished tools also run standalone at `0 MiB` VRAM without the model loaded.

This is how a plain-language request grows into a device driver, a physics simulation, a signal chain, or a full instrument stack. Small proofs, composed.

## Why WebAssembly

`WASIp2` is the contract that makes functional tooling hold on real hardware.

**Enforced purity.** Zero ambient memory, filesystem, network, or hardware access. A call receives only the capabilities explicitly passed to it, such as `crucible:hw/bus`. Tools behave as pure functions and cannot pollute host state across rollbacks.

**Deterministic bounds.** Write-xor-execute (`W^X`) machine code with hard fuel and memory limits. Bad code traps in milliseconds as structured feedback instead of hanging the machine.

**Microsecond composition.** Roughly `10` to `20 µs` per instantiation, thousands of times lighter than containers or Python processes. Composing dozens of small tools costs almost nothing.

**Bare-metal portability.** The same `.wasm` binary runs over a thin Linux supervisor today and a bare-metal kernel (`Plane D`) tomorrow.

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

## Pros and cons vs. a conventional OS + agent

A conventional OS gives an agent thousands of pre-installed apps, drivers, mutable files, and your full shell permissions. Crucible starts nearly empty on the hardware floor and builds pure WebAssembly tools as needed.

**Pros**

- Pure, content-addressed tools with enforced capabilities, regression proofs, and hash rollback.
- Complex systems assemble from small verified parts, so active context stays flat as systems grow.
- Copy-on-write state tree rewinds world state and model memory together; parked sessions hold `0 MiB` VRAM and wake in ~0.5 s.
- Hardware and pixel feedback (`0 MiB` extra VRAM) let the model check its own work against reality, and finished tools run standalone without the model.

**Cons**

- Linux x86_64 source build today (`rustc` 1.97.1 + `bubblewrap`); the bare-metal microVM path currently covers GPU compute queues while everyday host housekeeping runs on Linux.
- GPU acceleration currently requires NVIDIA Blackwell (`sm_120`); other hardware runs CPU mode (`Qwen2.5`/`Qwen3`).
- Raw hardware passthrough currently covers Linux `SG_IO` packet devices (`/dev/sr*`, `/dev/sg*`); raw USB, serial, and GPIO are still to come.
- Local model capability is bounded by your RAM and VRAM, and long-context decode runs ~7-20% behind `llama.cpp`.
- Tools are self-contained rather than wrapping desktop apps or internet scripts.

Read [VISION.md](VISION.md), [SECURITY.md](SECURITY.md), [AGENTS.md](AGENTS.md), [verification V1-V48](forge/verification/), and [LICENSE](LICENSE) (AGPL-3.0-or-later).
