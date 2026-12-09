# Askel

**Already have an LLM?** Askel turns a prompt into a small [WASIp2](https://wasi.dev/) tool you can test, reuse, and run with bounded resources and explicit hardware permissions. You can compose tools, save them as signed [`.ask`](docs/examples/02-web-studio-and-cartridges.md) cartridges, and roll back changes to both the workspace and model state. It gives you working artifacts that remain useful after the chat has finished.

<p align="center">
  <a href="https://github.com/GlassOnTin/askel/releases/latest"><img src="https://img.shields.io/github/v/release/GlassOnTin/askel?style=flat-square&label=release&color=blue&sort=date" alt="Release" /></a>
  <a href="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/GlassOnTin/askel/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-orange?style=flat-square" alt="License: AGPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/sandbox-WASIp2-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASIp2" />
  <a href="https://github.com/GlassOnTin/askel/releases"><img src="https://img.shields.io/github/downloads/GlassOnTin/askel/total?style=flat-square&label=downloads&cacheSeconds=3600" alt="Downloads" /></a>
  <a href="https://ko-fi.com/glassontin"><img src="https://img.shields.io/badge/Ko--fi-support-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white" alt="Support on Ko-fi" /></a>
</p>

<p align="center">
  <b>English</b> · <a href="docs/zh/README.md">简体中文</a> · <a href="docs/es/README.md">Español</a> · <a href="docs/fr/README.md">Français</a> · <a href="docs/de/README.md">Deutsch</a> · <a href="docs/pt/README.md">Português</a> · <a href="docs/ru/README.md">Русский</a> · <a href="docs/ja/README.md">日本語</a> · <a href="docs/ko/README.md">한국어</a> · <a href="docs/ar/README.md">العربية</a> · <a href="docs/hi/README.md">हिन्दी</a> · <a href="docs/bn/README.md">বাংলা</a>
</p>

![Askel recorded session: starting from everyday plain-English prompts, forging and visually checking small WebAssembly tools, then scaling up to self-hosted WASIp2 web studios](assets/askel-hero.webp)

> **Recorded steps above (click any step to reproduce):**
>
> 1. **[Everyday prompts](docs/examples/01-everyday-prompts.md)** in `$ askel`: summarizing daily coffee expenses (`4.50, 3.80, 5.20, 4.10, 4.90` -> `22.50` total, `4.50`/day), drawing a sunset sky gradient that Askel renders and visually checks itself (`sunset_gradient`, `-1645` draft tokens folded), and building a reusable moving-average filter for noisy sensor readings (`smooth_filter`).
> 2. **[Browser studio & `.ask` cartridge](docs/examples/02-web-studio-and-cartridges.md)**: scaling up from small tools to a self-hosted web UI (`askel ui --root askel_ui`, `0` host HTML) and a signed `.ask` cartridge.
> 3. **[Live RF & audio signal chain](docs/examples/03-rf-signal-chain.md)**: `askel_ui` v1 on `127.0.0.1`, switching `660 Hz` to `1378.1 Hz` (`BIN 32`) and panning across the verified call tree.
> 4. **[Orbital slingshot & shared primitives](docs/examples/04-orbital-slingshot-reuse.md)**: upgraded v2 studio adding a two-body RK4 gravity slingshot (`WIDE` to `CLOSE` flyby) that shares verified blocks (`SHARED ×2`, `SHARED ×3` in amber) with the signal chain.
> 5. **[Multi-model studios](docs/examples/05-multi-model-studios.md)**: two other models (`DeepSeek-V4.1` and `GLM-5.3`) independently forging their own `WASIp2` web studios.

*Askel* comes from Old Norse *Áskell*, the root of *Haskell*, and Finnish *askel*, a step.

Askel starts close to the hardware floor: a local model, a copy-on-write memory tree, a raw hardware bus, and a WebAssembly sandbox. You describe what you want. The model writes small WebAssembly tools, tests them, and composes them into working systems.

No coding knowledge is required. Deep engineering stays available when you want it.

The model is the interface. Verified tools are the product.

## Scaling to complex engineering

Large codebases fail when a model must hold thousands of mutable lines in context at once. Askel builds like a functional programming language for a language model.

Each tool is a small, stateless, verified function: a packet codec, an FFT, an FEM solver, a parser, a renderer, an instrument controller.

Tools are content-addressed with compact `in -> out` port signatures. Use `askel tool find` to inspect them and `pipe` to compose them. Regression tests and QuickCheck property ratchets reject upgrades that break prior tests or algebraic laws. Any version can roll back by hash.

Once verified, a tool's internals leave active context. The model remembers the compact interface and tool inventory, then composes higher layers from trusted parts without growing prompt clutter.

Competing designs run on copy-on-write state branches. Dead branches discard both their state and the model's memory of them cleanly. Surviving branches carry their proofs forward.

Hardware replies and rendered screen pixels feed back into the model's attention so it can check and correct its own output. Finished tools can import, run standalone without the model loaded, pack into signed single-file `.ask` cartridges, or attach as live input and output pipes such as voice and ears.

This is how a plain-language request grows into a device driver, a physics simulation, a signal chain, or a full instrument stack. Small proofs, composed.

## In practice

Interactive session on a single GPU:

```text
askel 0.1.0 · gpu · Qwen4-35B-A3B-UD-Q4_K_XL · single-GPU · 10496 hot slots · K=2 MTP
workspace: demo · 3366 tok · 1.06 s · type a prompt or /help
demo> Summarize my daily coffee expenses: 4.50, 3.80, 5.20, 4.10, 4.90.
  -> invoke_wasm_tool(num_stats)
Your daily coffee expenses over the 5 days: Total 22.50, Average 4.50 per day (range 3.80-5.20, RMS 4.53).
(165 tok · 198.5 tok/s · 1 tool step(s))
demo> Draw a warm sunset sky gradient and describe its colors in one sentence.
  -> forge_wasm_tool(sunset_gradient)
  -> forge_wasm_tool(sunset_gradient)
  -> cow_fold: sunset_gradient (attempts=2, -1645 tokens evicted)
  -> invoke_wasm_tool(sunset_gradient)
The gradient flows from a deep twilight indigo through rich violet and soft magenta into a warm coral-pink, ending in a glowing golden-orange horizon that evokes the last light of day.
(1309 tok · 197.8 tok/s · 3 tool step(s) · 2 visual frame(s), 400 ViT tok)
```

Standalone CLI tool forging, static arrow type-checking, and `.ask` cartridge signing:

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

Run `askel tool forge --help` for the built-in `fn:`, `stream:`, `pipe:`, `shader:`, `html:`, and `svg:` zero-`rustc` DSL reference. Run `askel tool sdk` for the auto-injected Rust `WASIp2` guest APIs (`askel_blobs`, `askel_tools`, `askel_hw`) and `CAS` commands.

If a tool exposes a UI, run it with:

```sh
askel ui --root <tool>
```

## Why WebAssembly

`WASIp2` is the contract that makes functional tooling hold on real hardware.

**Enforced purity.** Tools have zero ambient memory, filesystem, network, or hardware access. A call receives only the capabilities explicitly passed to it, such as `askel:hw/bus` for raw I/O or `askel:blobs/cas` for read-only weight tables. Tools behave as pure functions and cannot pollute host state across rollbacks.

**Deterministic bounds.** Write-xor-execute machine code runs with hard fuel and memory limits. Bad code traps in milliseconds as structured feedback instead of hanging the machine.

**Microsecond composition.** Verified tools call each other directly through `askel:tools/compose` without routing intermediate data back through token generation. Pure tools use automatic `(epoch, sha256, input)` memoization.

**Bare-metal portability.** The same `.wasm` binary runs over a thin Linux supervisor today and a bare-metal kernel tomorrow.

## Platforms and hardware

![Platform: Linux, macOS, Windows, Pi 5, UEFI experimental](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Pi%205%20%7C%20UEFI%20%28experimental%29-4c566a?style=flat-square)
![Compute: CUDA sm80-120, Vulkan, AVX-512, NEON/SDOT, Hailo](https://img.shields.io/badge/compute-CUDA%20sm80--120%20%7C%20Vulkan%20%7C%20AVX--512%20%7C%20NEON%2FSDOT%20%7C%20Hailo-2e8b57?style=flat-square)
![Hardware I/O: USB, I2C, SPI, GPIO, CSI/Hailo, fb0, PCM, TTY/GUI](https://img.shields.io/badge/hardware%20I%2FO-USB%20%7C%20I2C%20%7C%20SPI%20%7C%20GPIO%20%7C%20CSI%20%7C%20fb0%20%7C%20PCM%20%7C%20TTY%2FGUI-007ec6?style=flat-square)

- **Platforms:** Native `x86_64` and `aarch64` Linux (including Raspberry Pi 5 `askel.target`), `aarch64` macOS (Apple Silicon), and `x86_64` Windows (`WASIp2` sandbox, zero-`rustc` compilers, signed `.ask` cartridges, and loopback web UI).
- **Compute targets:** Multi-GPU tensor-parallel CUDA (`sm_80` to `sm_120`, `K=2 MTP`), single-GPU quantized Vulkan 1.0+ and MoltenVK, multi-threaded CPU (`AVX-512` and ARM64 `NEON`/`SDOT`), `Hailo-10H` PCIe NPU (`hw:hailo`), Blackwell `QMDV05_00` / `0xCAB5` CoW (PVH/KVM), and Raspberry Pi 5 `tryboot` limbs. **Experimental:** `#![no_std]` `x86_64` UEFI (`ASKEL.EFI`) is tested under QEMU/OVMF only; physical motherboard boot and physical EFI GPU execution are not verified ([baremetal-gates.md](docs/baremetal-gates.md), [EFI development and recording](CONTRIBUTING.md#efi-development-and-recording)).
- **I/O and silicon (`askel:hw/bus`):** Capability-gated Linux device, display, camera, and human-seat buses (`USB`, `SCSI SG_IO`, `HID`, `serial`, `I2C`, `SPI`, `GPIO`, `ALSA/PipeWire PCM`, `/dev/fb0` + `evdev` touch, `PiSP` CSI camera + `hw:hailo`, `hw:tty`, `hw:gui`), plus zero-`/dev` deterministic `.hwjsonl` replay on Linux, macOS, and Windows.

![Askel on Raspberry Pi 5: plain-English WASIp2 camera tool forging, 6 ms Hailo-10H NPU classification, and native 720x1280 /dev/fb0 Touch Display 2 HUD](assets/askel-pi5-hailo-hero.webp)

> **Recorded on Raspberry Pi 5 (`askel.target`, `363 MiB` OS RAM):** local `Qwen3-1.7B` on Cortex-A76 `SDOT` forges and composes a `WASIp2` `IMX708` CSI camera + `Hailo-10H` (`40 TOPS`) `resnet_v1_50` classifier from a plain-English prompt, classifying 4 live camera scenes in `5.88-6.01 ms` per frame while driving a native `720×1280` `/dev/fb0` HUD on Touch Display 2.

## Install

Linux (`x86_64` and `aarch64`), macOS (`aarch64` Apple Silicon), and Windows (`x86_64`), from source:

```sh
# Option A: Prebuilt release binary on Linux (x86_64/aarch64) or macOS (Apple Silicon):
curl -fsSL https://raw.githubusercontent.com/GlassOnTin/askel/main/install.sh | sh

# Option B: Build from source on Linux, macOS, or Windows (install git and rustup 1.97.1 first):
git clone https://github.com/GlassOnTin/askel.git
cd askel
cargo build --release --bin askel
export PATH="$PWD/target/release:$PATH"

# Verify and pull a local model matching your hardware:
askel tour                # zero-model WASIp2 + QuickCheck + .ask tour (0 MiB RAM/VRAM weights)
askel doctor              # check Tier 1-3 readiness on this machine
askel models
askel pull qwen2.5-1.5b   # ~1.5 GB RAM/VRAM (CPU, laptop iGPU, or Vulkan)
# askel pull qwen4        # ~24 GB VRAM (35B-A3B MoE shown in the recorded GPU session)
askel --auto
```

Tagged `v*` GitHub Releases publish prebuilt archives and `SHA256SUMS.txt` for Linux (`x86_64`, `aarch64`), macOS (`aarch64`), and Windows (`x86_64` `.zip`; verify with `Get-FileHash -Algorithm SHA256` against `SHA256SUMS.txt`). `install.sh` verifies SHA-256 digests before extraction (`--version v0.1.0` pins an exact tag), and `./host/package-release.sh` packages offline tarballs without requiring `rustc` on target hosts. Linux archives include `askel-host`; the x86_64 Linux archive also contains `ASKEL.EFI`. Installation copies these files without staging an ESP or rebooting. EFI remains experimental and QEMU/OVMF-tested only.

Askel ships a 9-tool `WASIp2` Starter Orchestra and compiles `fn:`, `pipe:`, `stream:`, `shader:`, `html:`, and `svg:` `.wasm` components in-process with `0` `rustc`. Host `rustc` `wasm32-wasip2` is only needed for custom crate-style Rust `.wasm` tools.

## Pros and cons vs. a conventional OS + agent

A conventional OS gives an agent thousands of pre-installed apps, drivers, mutable files, and your full shell permissions. Askel starts nearly empty on the hardware floor and builds pure WebAssembly tools as needed.

**Pros**

- Pure, content-addressed tools with enforced capabilities, regression proofs, direct `WASIp2`-to-`WASIp2` composition, and hash rollback.
- Complex systems assemble from small verified parts, so active context stays flat as systems grow.
- Copy-on-write state tree rewinds world state and model memory together.
- Hardware and pixel feedback let the model check its own work against reality, finished tools run standalone without the model, and explicit human-seat grants (`--allow-tty` / `hw:tty` and `--allow-gui` / `hw:gui`) let `WASIp2` tools drive Linux terminals and desktop UIs like a human user.

**Cons**

- Local reasoning scales with your RAM and VRAM.
- Multi-GPU tensor parallelism and `K=2 MTP` CUDA-graph kernels target NVIDIA `sm_80` to `sm_120`.
- `--vulkan` runs single-GPU quantized dense and `Qwen4` MoE models on Vulkan 1.0+ and MoltenVK.
- Tools have zero ambient host shell or desktop access unless you explicitly grant `hw:tty` (`--allow-tty`) or `hw:gui` (`--allow-gui`).
- Direct `/dev` hardware bus bindings (`hw:i2c`, `hw:spi`, `hw:usb*`, `hw:pcm`) and human-seat buses (`hw:tty`, `hw:gui`) require Linux.

## Languages

The CLI, interactive session, loopback UI index, and README are available in 12 languages: English, Chinese (Simplified), Spanish, Hindi, Arabic (with RTL UI layout), Portuguese, Bengali, Russian, Japanese, Korean, French, and German. Askel follows `ASKEL_LANG` / `LC_ALL` / `LANG` by default, or takes `--lang <code>` on the CLI and `/lang <code>` inside a session.

To improve a phrasing or start a new language without a local Rust build, open the [translation page](docs/translate.html); edits hand off straight to GitHub's pull-request editor. See [Languages and translation](docs/i18n.md) for details.

## Proofs, trust, and license

- **What tool proofs check:** Every registered tool carries deterministic input/output regression cases, optional `QuickCheck` property laws (`no_trap`, `utf8`, `json`, `p6`, `idempotent`, `roundtrip`, `bytes_roundtrip`) with counterexample shrinking, static `0`-net/`0`-FS WASI import verification, bounded fuel, and NIST FIPS 204 `ML-DSA-65` post-quantum signatures. These gates catch regressions, panics, and capability leaks rather than proving full formal specification equivalence.
- **Cartridge trust:** `askel unpack <file.ask>` verifies `ML-DSA-65` + SHA-256 integrity, rejects unknown external keys by default (`UntrustedAuthor`; pass `--trust-pubkey <64hex>`), replays every bundled test with `hw_bus = None`, and never grants ambient hardware access. Hardware access remains explicit at runtime.
- **License boundary:** The Askel host runtime is `AGPL-3.0-or-later`. Independent `.wasm` tools and `.ask` cartridges that you build and exchange over standard `WASIp2` / stdio interfaces carry your own chosen license.

Copyright (C) 2026 GlassOnTin. Read [VISION.md](VISION.md), [SECURITY.md](SECURITY.md), [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md), [verification V1-V68](forge/verification/), [NOTICE](NOTICE), and [LICENSE](LICENSE) (AGPL-3.0-or-later).
