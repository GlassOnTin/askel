# Askel

Like Haskell, for functional LLMs. Minimal runtime for hardware-resident language models. AGPL-3.0-or-later.

![Askel recorded session: starting from a bare TTY, forging pure WASIp2 signal and orbital physics blocks plus its own zero-host-HTML web studio, upgrading v1 to v2 with shared primitives, and showing three independent WASIp2 UI variations](assets/askel-hero.webp)

*Askel* comes from Old Norse *Áskell* (the root of *Haskell*, meaning cauldron or crucible) and Finnish *askel* (a step).

It starts nearly empty close to bare-metal hardware: a local model, a copy-on-write memory tree, a raw hardware bus, and a WebAssembly sandbox. Describe what you want in plain language; the model writes small WebAssembly tools, tests them, and composes them into working systems.

No coding knowledge required. Deep engineering stays available when you want it.

The model is the interface. Verified tools are the product.

## Scaling to complex engineering

Large codebases fail when a model must hold thousands of mutable lines in context at once. Askel avoids that ceiling by building like a functional programming language for a language model.

Each tool is a small, stateless, verified function: a packet codec, an FFT, an FEM solver, a parser, a renderer, an instrument controller.

Tools are content-addressed with compact `in -> out` port signatures (`askel tool find` / `pipe`). A monotonic regression and QuickCheck property ratchet (with automatic counterexample shrinking) rejects any upgrade that breaks a prior test or algebraic law, and any version rolls back by hash.

Once verified, a tool's internals leave active context. The model remembers the compact interface and tool inventory, then composes higher layers from trusted parts without growing prompt clutter.

Competing designs run on copy-on-write state branches. Dead branches discard both their state and the model's memory of them cleanly; surviving branches carry their proofs forward.

Hardware replies and rendered screen pixels feed directly back into the model's attention (at `0 MiB` extra GPU VRAM) so it checks and corrects its own output, and `askel trace` (plus raster `read_file`) traces bitmaps back into compact editable `<svg>` paths on CPU when optional `Unlimited-SVG` weights are present. Finished tools also import, run standalone at `0 MiB` VRAM without the model loaded, pack into signed single-file `.ask` cartridges (carrying transitive `compose` callees, `CAS` blobs, and regression proofs with `0` `rustc` required on target hosts), or attach as live input and output pipes such as voice and ears.

This is how a plain-language request grows into a device driver, a physics simulation, a signal chain, or a full instrument stack. Small proofs, composed.

## In practice

Interactive session on a single GPU (`ASKEL_WASM_RUSTC=/nonexistent/rustc`, `0` host compiler, `mmproj` visual self-inspection at `0 MiB` extra VRAM):

```text
askel 0.1.0 · gpu · Qwen4-35B-A3B-UD-Q4_K_XL · single-GPU · 10496 hot slots · K=2 MTP
workspace: ws · 3393 tok · 1.06 s · type a prompt or /help
> Forge a zero-rustc 160x80 P6 plasma shader named plasma_demo, invoke it at t=0.5 to inspect the frame, and describe its colors in one short sentence.
  -> forge_wasm_tool(plasma_demo)
  -> cow_fold: plasma_demo (attempts=1, -227 tokens evicted)
  -> invoke_wasm_tool(plasma_demo)
The frame rendered as a smooth, slowly shifting gradient of deep blues and purples with subtle hints of magenta and teal.
(256 tok · 156.7 tok/s · 2 tool step(s) · 2 visual frame(s), 400 ViT tok)
```

Standalone CLI tool forging, static arrow type-checking, and `.ask` cartridge signing (`0` GGUF model loaded, `0` `rustc`, `0 MiB` VRAM):

```text
$ askel tool find "pcm -> csv"
  pcm_samples          :: pcm -> csv     v1   [pcm -> csv] Decode raw s16le PCM audio bytes into normalized [-1, 1] float samples
$ askel tool forge ema_lp "stream: in=csv out=csv => 0.4*x + 0.6*y_prev" --test-in "0, 10, 10" --test-expect "0.0000,4.0000,6.4000" --quickcheck no_trap
forged ema_lp -> v1 (1e779d08b807, 5531 B, compile=0.55 ms [in-process-wasip2-encoder (0 rustc)], aot=4.5 ms, tests=1, fuel=5677)
$ askel tool forge scope "pipe: tone_pcm |> pcm_samples |> ema_lp |> plot_svg |> svg_render" --test-in "660,12,0.85" --test-expect "P6"
forged scope -> v1 (58b2e8c5183f, 5981 B, compile=0.77 ms [in-process-wasip2-encoder (0 rustc)], aot=4.8 ms, tests=1, fuel=9212404)
$ askel pack scope -o scope.ask
packed scope.ask (367843 B, entry=scope, tools=["ema_lp", "pcm_samples", "plot_svg", "svg_render", "tone_pcm", "scope"], cas_blobs=0, author=6ba8e66e33c8, payload_sha256=7d3d114bcda2, 0 ambient hw grants)
```

Run `askel tool forge --help` for the built-in `stream:`, `pipe:`, and `shader:` (`0..255` RGB byte scale) DSL reference, and `askel tool sdk` for the auto-injected Rust `WASIp2` guest APIs (`askel_blobs`, `askel_tools`, `askel_hw`) and `CAS` commands (`askel tool blob-put -q <file>`, `askel tool blobs`).

## Why WebAssembly

`WASIp2` is the contract that makes functional tooling hold on real hardware.

**Enforced purity.** Zero ambient memory, filesystem, network, or hardware access. A call receives only the capabilities explicitly passed to it, such as `askel:hw/bus` for raw I/O or `askel:blobs/cas` for read-only weight tables. Tools behave as pure functions and cannot pollute host state across rollbacks.

**Deterministic bounds.** Write-xor-execute (`W^X`) machine code with hard fuel and memory limits. Bad code traps in milliseconds as structured feedback instead of hanging the machine.

**Microsecond composition.** Roughly `10` to `20 µs` per instantiation, and verified tools call each other directly through `askel:tools/compose` in under a millisecond (with automatic `(epoch, sha256, input)` memoization on pure tools) without routing intermediate data back through token generation.

**Bare-metal portability.** The same `.wasm` binary runs over a thin Linux supervisor today and a bare-metal kernel (`Plane D`) tomorrow.

## Install

Linux (`x86_64` and `aarch64`), from source:

```sh
# Install git, bubblewrap, and rustup first.
git clone https://github.com/GlassOnTin/askel.git
cd askel
cargo build --release --bin askel
export PATH="$PWD/target/release:$PATH"
askel tour                # zero-model WASIp2 + QuickCheck + .ask tour (0 GGUF, 0 MiB VRAM)
askel doctor              # check Tier 1-3 readiness on this machine
askel models
askel pull qwen2.5-1.5b   # or: askel pull qwen4
askel --auto
```

To deploy without a Rust compiler on target hosts (`askel` ships a 9-tool `WASIp2` Starter Orchestra and compiles `pipe:`, `stream:`, and `shader:` `.wasm` components in-process with `0` `rustc`; host `rustc` `wasm32-wasip2` is only needed for custom general-purpose Rust `.wasm` tools), package a tarball with `./host/package-release.sh` or install a tagged GitHub Release via `./install.sh` (SHA-256 verified before extraction).

## Pros and cons vs. a conventional OS + agent

A conventional OS gives an agent thousands of pre-installed apps, drivers, mutable files, and your full shell permissions. Askel starts nearly empty on the hardware floor and builds pure WebAssembly tools as needed.

**Pros**

- Pure, content-addressed tools with enforced capabilities, regression proofs, direct `WASIp2`-to-`WASIp2` composition, and hash rollback.
- Complex systems assemble from small verified parts, so active context stays flat as systems grow.
- Copy-on-write state tree rewinds world state and model memory together; parked sessions hold `0 MiB` VRAM and wake in ~0.25-0.5 s.
- Hardware and pixel feedback (`0 MiB` extra VRAM) let the model check its own work against reality, and finished tools run standalone without the model.

**Cons**

- Linux only (`x86_64` and `aarch64`, plus `bubblewrap`); the bare-metal microVM path covers GPU compute queues while everyday host housekeeping stays on Linux. Zero-`rustc` `.wasm` forging covers typed `pipe:`, `stream:` DSP/CSV/PCM/CAS, and `shader:` `P6` kernels, while arbitrary custom Rust `.wasm` tools still invoke `rustc` (`wasm32-wasip2`). `aarch64` has been verified under `qemu-aarch64` rather than benchmarked on physical ARM silicon.
- `Qwen2.5`, `Qwen3`, and `Qwen4` run on CPU at `0 MiB` VRAM, and `qwen4_cuda.fatbin` builds native SASS for NVIDIA `sm_80` through `sm_120` (`Ampere` to `Blackwell`), though physical GPU benchmarks so far are on `sm_120` (`RTX 5090`). AMD and Apple GPUs are unsupported.
- Raw hardware passthrough (`askel:hw/bus`) covers `SG_IO`, `usbfs` control/bulk/interrupt, `hidraw`, `termios` serial, `gpiochip` v2, framebuffers, cameras, and PCM audio capture and playback; `I2C`, `SPI`, and isochronous USB transfers are not wired yet.
- Local model capability is bounded by your RAM and VRAM; prefill leads `llama.cpp` by `18-73%`, CPU decode sits within `0-3%`, and 3-GPU `125B` pipeline-parallel decode runs at `99.2-114.6 tok/s` with lossless `K=2 MTP` (`+7%` to `+25%` vs `llama.cpp` at `91.6-92.7 tok/s`, or `90.6-103.7 tok/s` at non-speculative `K=1`).
- Tools are self-contained `WASIp2` components and do not wrap mutable desktop apps or host shell scripts.

## Proofs, trust, and license

- **What tool proofs check:** Every registered tool carries deterministic input/output regression cases, optional `QuickCheck` property laws (`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`) with counterexample shrinking, static `0`-net/`0`-FS WASI import verification, bounded fuel, and NIST FIPS 204 `ML-DSA-65` post-quantum signatures. These gates catch regressions, panics, and capability leaks rather than proving full formal specification equivalence.
- **Cartridge trust:** `askel unpack <file.ask>` verifies `ML-DSA-65` + SHA-256 integrity (`PayloadTampered` on any byte flip), rejects unknown external keys by default (`UntrustedAuthor` unless `--trust-pubkey <64hex>` or `--trust-author` is passed), replays every bundled test with `hw_bus = None`, and never grants ambient hardware access (`--hw <spec>` remains explicit at runtime).
- **License boundary:** The Askel host runtime is `AGPL-3.0-or-later`. Independent `.wasm` tools and `.ask` cartridges that you build and exchange over standard `WASIp2` / stdio interfaces carry your own chosen license.

Copyright (C) 2026 GlassOnTin. Read [VISION.md](VISION.md), [SECURITY.md](SECURITY.md), [AGENTS.md](AGENTS.md), [verification V1-V63](forge/verification/), [NOTICE](NOTICE), and [LICENSE](LICENSE) (AGPL-3.0-or-later).
