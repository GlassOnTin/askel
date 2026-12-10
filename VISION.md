# Vision

Askel is a minimal runtime for hardware-resident language models: a thin native floor where a local model builds, tests, and composes WebAssembly tools and drivers on demand. Licensed AGPL-3.0-or-later.

> **Status note:** The axioms below are design rules for the runtime; the Horizons are targets, and their timing figures are goals, not measured receipts. Several Horizon 5 items ship in v0.1.0 (tool ratchets, zero-`rustc` forging, `.ask` cartridges, `askel:tools/compose` memoization, CoW folding). Current verified behavior is documented in [README.md](README.md), [SECURITY.md](SECURITY.md), and `forge/verification/`.

## Lineage

- [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm): strip inference to a small native runtime.
- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp): build on open GGUF/GGML weight formats and benchmark honestly against a strong reference.
- [`tinygrad/tinygrad`](https://github.com/tinygrad/tinygrad) (`NV`): extract version-pinned GPU RPC bindings directly from `open-gpu-kernel-modules`.
- [`bytecodealliance/wasmtime`](https://github.com/bytecodealliance/wasmtime): isolate agency and tools in `W^X` `WASIp2` components.
- [`containers/bubblewrap`](https://github.com/containers/bubblewrap): contain builds and tests in unprivileged Linux namespaces.

## Thesis

1. Weights and recurrent/KV state stay resident in memory.
2. Only four hardware primitives belong in the native floor:
   - Direct GPU and wide-SIMD tensor execution (including zero-VRAM host vision projection and 2D M-RoPE).
   - `O(1)` copy-on-write hybrid `SSM + KV` state trees tiered across VRAM, DDR5 hugepages, and NVMe.
   - Token-level grammar masking on logits.
   - A `W^X` `WASIp2` host enforcing fuel, memory, taint, and capability limits (including capability-gated raw hardware packet/DMA bus `askel:hw/bus@0.1.0` so device drivers live in `WASIp2`, not native code).
3. Everything above the floor lives in KV+SSM state and `W^X` `WASIp2` components: complex systems assemble functionally from small, stateless, tested building blocks whose internals can leave active context once their gates pass.
4. Thin Linux remains the permanent supervisor for hardware housekeeping: UEFI, IOMMU, USB4/Thunderbolt tunnels, NVMe HMB, networking, and PCIe FLR.
5. External coding harnesses are temporary day-1 bootstrappers, retired once Askel self-hosts.

Concrete reference hardware bring-up logs live in `forge/verification/` and `host/`.

## Axioms

1. **Minimal floor.** Native code owns only silicon hot paths and state invariants; device protocols, solvers, parsers, and interfaces live in `WASIp2`.
2. **State is a tree.** Every session and candidate design is a copy-on-write branch that forks, parks to RAM, wakes from NVMe, or rolls back bit-for-bit alongside the model's memory.
3. **Functional composition.** Systems grow bottom-up from small, stateless, content-addressed `WASIp2` functions with `in -> out` port signatures locked behind a monotonic regression and QuickCheck property ratchet; once their gates pass, internals can leave active context and higher layers compose directly against compact interfaces (`askel:tools/compose@0.1.0`, with referentially transparent memoization on pure calls) without routing intermediate buffers through token generation.
4. **Zero ambient authority.** Synthesized components run in `W^X` `WASIp2` with deterministic fuel/memory caps and zero network or filesystem imports; hardware access requires an explicit `askel:hw/bus` capability on an untainted branch. Host builds and tests run offline inside unprivileged `bwrap` with immutable verifier paths.
5. **Closed sensory loop.** CPU/GPU/`WASIp2` traps, bus sense bytes, and rendered `P6` frames return directly to the model (projecting pixels through native `mmproj` + 2D M-RoPE into self-attention at `0 MiB` extra GPU VRAM), so it checks its own work against reality.
6. **Empirical closure.** No layer is retired without a parity test and a controlled benchmark against the reference stack.
7. **Portable outputs.** Durable artifacts ship as standard `WASIp2` `.wasm` (with intended portability to thin Linux and bare-metal `Plane D`), ML-DSA-65-signed single-file `.ask` stack cartridges (`0` `rustc`, `0` ambient hardware grants), GGUF/safetensors, JSONL ledgers, terminal `P6`/Kitty streams, and `MCP`/HTTP interfaces.

## Non-Goals

- Askel is not a `llama-server` or `ollama` clone built to sit behind external Node.js harnesses.
- Askel is not a vector-RAG wrapper over cloud APIs.
- Askel does not replace Linux, desktop compositors, web browsers, `rustc`, Git, or authenticated banking sessions.
- Studio templates and PNG Sigils are secondary experimental demos, not the core product.

## Split-Plane Model

Consumer workstations are asymmetric.

- **Plane A (Human & Web Edge):** Desktop and mobile terminals (`Kitty`/`Sixel` touch over SSH), browser UIs, authenticated web/banking sessions, hardware 2FA.
- **Plane B (Thin Linux Supervisor):** Permanent hardware housekeeping (`iommu=pt`, `vfio-pci`, USB4/TB tunnels, NVMe HMB, networking, FLR).
- **Plane C (Resident Tensor Forge):** Compute GPUs plus host DDR5 hugepages. High-bandwidth internal PCIe holds hot expert caches; bandwidth-constrained USB4/TB eGPUs carry compact pipeline activations; wide-SIMD host cores run spilled MoE experts.
- **Plane D (Bare-Metal Askel):** Optional `vfio-pci` GPU inside a `KVM` microVM for `no_std` queue bring-up, fault injection, and bare-metal execution of the same `WASIp2` components.

## Trust & Consent

1. **Tier 1 (Observe):** Read-only state, telemetry, and bridge inspection. No prompt.
2. **Tier 2 (Ephemeral):** Sandboxed `W^X` `WASIp2`, speculative CoW forks, and offline `bwrap` tests inside `MemoryMax` and timeout caps.
3. **Tier 3 (Standing Policy):** Scoped, expiring, auditable grants with a kill-switch.
4. **Tier 4 (Irreversible):** Promoting adapters, mutating replay ledgers, changing host config, flashing firmware, outbound email, or physical actuation. Always requires explicit human approval.

Structural invariants:

- **Taint provenance:** Untrusted input taints its CoW branch and all child forks. Tainted branches cannot promote, mutate workspaces, or invoke Tier 3/4 actions. Rolling back to a clean ancestor restores clean state.
- **Digest-bound approval:** Outbound Tier 4 actions require single-use tokens bound to exact destination and payload SHA-256.
- **Hard banking deny-list:** Authenticated banking origins are non-overridably blocked at the bridge layer.

## Immutable Contracts

1. **Wire contract:** Versioned `MCP` and loopback-default HTTP (`Host`/`Origin` checks, header/body caps, I/O timeouts, explicit opt-in plus bearer auth for non-loopback).
2. **Ledger contract:** Every workspace owns a human-readable Canonical Replay Ledger on disk (with inline `P6` frames summarized in text so binary pixels never bloat the ledger). Binary KV+SSM snapshots (plus `ROPEPOS1` multimodal M-RoPE trailers) are caches keyed by `(model_sha256, ledger_sha256)`; hash mismatch or tamper falls back to ledger replay.
3. **Isolation contract:** Headless compute GPUs, `MemoryMax`-bounded builds, `0` `rwxp` pages in `WASIp2`, offline `bwrap` with `--ro-bind` verifier paths, and `0 MiB` GPU VRAM on exit.
4. **Trajectory contract:** Only oracle-verified recoveries and `(rejected, accepted)` CoW preference pairs enter `forge/trajectories/`.

## Horizons

- **Horizon 0 (Isolation & FLR):** Tenancy masks, USB4/TB `BAR1` expansion, 20-cycle `vfio-pci` + FLR stability.
- **Horizon 1 (KVM Harness):** `no_std` kernel booting in `< 150 ms` against `vfio-pci` with structured trap telemetry and `WASIp2` export.
- **Horizon 2 (Direct Dispatch):** Version-pinned GSP-RM init, GPU page tables, `< 1 us` user-mode doorbell dispatch, `< 1 s` MMU fault recovery.
- **Horizon 3 (State Trees & `WASIp2` Agency):** `O(1)` CoW hybrid `SSM + KV` trees, DDR5/NVMe parking with `0.000e0` cold wake, `W^X` `WASIp2` turn orchestration, zero Python or user-space CUDA in `askel-runtime`.
- **Horizon 4 (Self-Hosting):** Multi-project workspace mux and `WASIp2` agents reliably editing, testing, and verifying real multi-file repositories (including Askel itself) on both CPU laptops and multi-GPU workstations, retiring external harnesses.
- **Horizon 5 (Functional Synthesis & Closed Sensory Loop):** Content-addressed `WASIp2` tool ratchets (`10-20 µs` instantiation, `SIMD128` compute, 9-tool Starter Orchestra `Prelude`, zero-`rustc` in-process `pipe:`/`stream:`/`shader:` `WASIp2` forging alongside `bwrap` `rustc` `wasm32-wasip2`, memoized `askel:tools/compose` DAG calls, QuickCheck property shrinking, `in -> out` Hoogle signature lookup and typed pipes, read-only `askel:blobs/cas` weight streaming, `O(1)` hash rollback, automatic CoW forge-context folding, model-driven `cow_branch` design tournaments, and signed single-file `.ask` stack cartridges via `askel pack` / `unpack` / `verify`), passive `/sys` hardware setting discovery (`askel hw`), capability-gated `askel:hw/bus` device drivers in WebAssembly (`SG_IO`, `usbfs`, `hidraw`, `termios` serial, `gpiochip` v2, symmetric PCM audio, and deterministic `--record` / `hw:replay:` effect transcripts), generic `.wasm` I/O pipes (`/pipe`), standalone `0 MiB`-VRAM `P6` interfaces, `0 MiB`-VRAM `Unlimited-SVG` raster-to-SVG tracing (`askel trace` + raster `read_file`), and closed-loop `mmproj` visual self-correction.

## Repository Layout

```text
host/        # Thin Linux scripts: ReBAR resize, tenancy masks, vfio-pci, FLR
bindgen/     # Version-pinned open-gpu-kernel-modules header extractor
askel/    # Minimal native floor: bare-metal queues, SIMD math, state tree, WASIp2 host
forge/       # askel-engine, askel-mux, askel-agent, askel-serve, askel-verify
artifacts/   # Portable W^X WASIp2 .wasm components
```
