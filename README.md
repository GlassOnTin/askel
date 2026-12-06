# Crucible

Resident tensor runtime, copy-on-write state tree, and `W^X` `WASIp2` sandbox for Linux workstations. Licensed AGPL-3.0-or-later.

## Lineage

Crucible builds on five ideas from existing systems work:

- [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm): keep the native floor minimal and free of framework bloat.
- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp): use open GGUF/GGML formats and measure honestly against a strong reference engine.
- [`tinygrad/tinygrad`](https://github.com/tinygrad/tinygrad) (`NV`): extract version-pinned GPU RPC bindings directly from `open-gpu-kernel-modules`.
- [`bytecodealliance/wasmtime`](https://github.com/bytecodealliance/wasmtime): run untrusted orchestration and tools inside `W^X` `WASIp2` micro-sandboxes.
- [`containers/bubblewrap`](https://github.com/containers/bubblewrap): contain every workspace build and test in unprivileged Linux namespaces.

## Architecture

One thin native floor owns silicon hot paths and capability boundaries. Device protocols, tools, and UIs live above it in KV+SSM state and `W^X` `WASIp2`.

```text
+----------------------------------------------------------------------+
|  KV+SSM State Trees + W^X WASIp2 Agency                              |
|  crucible-mux | orchestrator, drivers & P6 UIs | bwrap workspaces    |
+----------------------------------------------------------------------+
|  Minimal Native Floor (Rust + AVX-512 VNNI + sm_120 SASS)            |
|  tensor + mmproj | O(1) CoW SSM+KV paging | PDA | W^X + hw/bus host  |
+----------------------------------------------------------------------+
|  Thin Linux Supervisor (IOMMU, USB4/TB, SG_IO, NVMe HMB, FLR)        |
+----------------------------------------------------------------------+
```

- Background workspaces park to host DDR5 and hold `0 MiB` of GPU KV/SSM slabs; switching repositories restores exact `248,320`-logit state in milliseconds.
- `WASIp2` tools run with `0` WASI network or filesystem imports; hardware access uses capability-gated `crucible:hw/bus@0.1.0` raw packet/PCM passthrough, and rendered `PPM P6` frames automatically feed native `mmproj` visual self-attention (`0 MiB` extra VRAM).
- Workspace `cargo test --offline` runs inside unprivileged `bwrap` with read-only `tests/`, `Cargo.toml`, `Cargo.lock`, and `build.rs` (invoked by the agent harness or directly as `crucible-bwrap-test --ws <dir>`).
- `crucible-bwrap-test --selfcheck` re-runs the workspace with `DBUS_SESSION_BUS_ADDRESS` and `XDG_RUNTIME_DIR` scrubbed and rejects toolchains older than `rust-toolchain.toml`.

## Quickstart (`0 MiB` GPU VRAM by Default)

Runs on x86_64 Linux with rustup (`rustc >= 1.97.0` pinned in `rust-toolchain.toml`), `bwrap`, and a `Qwen2.5`, `Qwen3`, or `Qwen4` GGUF (`crucible models` / `crucible pull <preset>`). `crucible doctor` and `crucible test` work with no model.

```bash
cargo build --release --bin crucible
./target/release/crucible demo
cd my-project && /path/to/crucible
```

```text
crucible [dir]            open workspace interactively (--auto picks best model/backend; /help for slash commands)
crucible models [--all]   inspect host RAM/VRAM fit, local models (#1..#N), and Qwen pull presets
crucible pull <preset>    download a curated Qwen GGUF (0.5B..125B, multi-shard PLE, --dry-run)
crucible gfx <tool> [arg] run a shared WASIp2 P6 app in terminal at 0 MiB VRAM (e.g. kitty hw:cdrom)
crucible demo [--auto]    guided disposable tour (open, switch, ask, fork, bwrap test, rollback, promote)
crucible test [dir]       run contained bwrap `cargo test --offline` (no model required)
crucible ask <prompt...>  single-shot streamed answer with automatic NVMe session save/wake
crucible doctor           check bwrap, rustc pin, containment mode, wasm, models, and GPUs
```

Interactive commands: `/models`, `/model <#|alias|name>` (live CPU/GPU model swap), `/open <dir> [--untrusted]`, `/switch <name>`, `/fork <label>`, `/test`, `/diff`, `/rollback`, `/promote [msg]`, `/list`, `/status`, `/tools [name | rollback <name>]`, `/gfx <tool> [proto] [path]`, `/ui [tool [path] | stop]`, `/compact [keep]`, `/clear`, `/reset`, `/drop [name]`, `/fix <task>`, `/quit`.

## Multi-GPU Workstation (`--backend gpu`)

- **`183` custom `sm_120` SASS kernels** (`0` cuBLAS, `0` `STL`/`LDL` spills verified by `scripts/verify_sass_sm120.py`): `Q8_1` `__dp4a` `MMVQ`, INT8 `IMMA` `MMQ`, `HMMA` causal FA2 prefill, `170`-SM Split-KV Flash-Decode, GPU expert-grouped MoE (`Q4_K`/`Q5_K`/`Q6_K`/`Q5_1`/`Q8_0`/`BF16`), in-graph GPU QSA Top-K, concurrent `K=2` MTP MoE, and zero-copy CoW GDN.
- **Topology auto-routing:** Models `<= 26 GiB` (`Qwen4-35B-A3B-UD-Q4_K_XL` + split PLE shard) bind to single Gen5 x16 GPU `0` leaving peer GPUs at `0 MiB`; larger models (`UD-Q8_K_XL`, `Qwen3.8-125B`) span `2x` (`DualQwen4V17Engine`) or `3x` GPUs (`TriQwen4Engine`, `96 GiB` GDDR7).
- **Zero-VRAM vision (`mmproj.rs`):** Memory-maps `mmproj-BF16.gguf` (`qwen3vl_merger`) on host `AVX-512` (`0 MiB` extra GPU VRAM, `CRUCIBLE_MMPROJ=none` disables) with decoupled 2D `IMRoPE` inside static `CUgraphExec` decode.
- **Dynamic library purity:** `dlopen("libnvidia-ml.so.1")` powers `crucible doctor` (`11.1 ms` median) and `/status`; `crucible-runtime` links only `libgcc_s`, `libm`, and `libc` (`0` `libcuda`).

```bash
./target/release/crucible --gpu
./target/release/crucible-mux --backend gpu --auto-save /tmp/crucible-gpu-sessions
./target/release/crucible-serve --bind 127.0.0.1:18790
```

## Measured Numbers (`V1`-`V48`)

Single-run canonical measurements on Ryzen 9 9950X (`16`-`32` threads, `MemoryMax=16G`) and `1x`/`2x`/`3x` RTX 5090 (`01:00.0` PCIe Gen5 x16, `19:00.0` USB4/TB5 eGPU, `49:00.0`). Full receipts live in [`forge/verification/`](forge/verification/).

| Capability | Measured Result | Notes |
| :--- | :--- | :--- |
| Closed-loop `mmproj` visual self-attention (`V48`) | `4.59e-4` max diff vs `libmtmd.so`; `1x` 5090 `Qwen4-35B` (`142.3 tok/s`) visually diagnosed & fixed `3` UI bugs in `cd_deck` | `0 MiB` extra VRAM (`AVX-512`), `2x` pixel upscale (`150` ViT tok), `0.000e0` CoW rollback |
| `crucible:hw/bus@0.1.0` & `WASIp2` SCSI driver (`V47`) | `-1,040` LOC native shim deleted; `Qwen4-35B` (`143.6 tok/s`) forged `103 KiB` Wasm SCSI `0x12`/`0x43`/`0xBE` CD player | `CapabilityDenied` unattached; Haven touch -> `/dev/sr0` -> PipeWire `44.1 kHz` PCM |
| Hardware advisor & live `/model` CPU/GPU swap (`V45`) | `0.5B` (`0 MiB`) -> `Qwen4-35B` (`1x` 5090) -> `0.5B` (`0 MiB` post-swap) in `13.52 s`; CPU `0.5B->1.5B` in `2.19 s` | `7` hardware tiers (`3 GiB` VM to `96 GiB` VRAM), `14` Qwen pull presets |
| Terminal `/gfx` (`Kitty`/`iTerm2`/`Sixel`) & `/ui` (`V43`/`V44`) | `Qwen4-35B` zero-retry forge (`158.2` / `152.2 tok/s`), `90.6 us` step, `336/336` exact Sixel px, `152.1x` ledger summary | `0` net/FS WASI imports, `$TMUX` DCS passthrough, mobile aspect sizing, `127.0.0.1` CSRF guards |
| Meta `WASIp2` provenance & regression ratchet (`V42`) | `Qwen4-35B` `v1->v2` self-upgrade (`149.6 tok/s`, `fuel=15,468`), `0`-recompile `rollback_tool` | Ed25519 `sig_v2` binds `.wasm` + `.rs` + `prev_sha256` + `test_cases` |
| Official `Qwen4-35B-A3B` (`Q4_K_XL` / `Q8_K_XL`, `V41`) | `1x` 5090 `Q4_K_XL`: `pp(2048)` `3,749.0 tok/s`, `K=1` `131.2`, `K=2 MTP` agent `169.1 tok/s`; `2x` `Q8_K_XL`: `137.1 tok/s` | `100%` resident (`8.21 s` load, GPUs `1,2` at `0 MiB` on `Q4_K_XL`); `32/32` MTP parity |
| Context `/compact`, `code-outline` & `WASIp2` forge (`V37`-`V40`) | `39,213 -> 2,526` tok `/compact` (`15.5x`, `940.6 ms`); `648/648` files outlined (`13.5 us` warm med); `10.7 us` tool invoke | `SIGINT` reverts staged edits & slabs cleanly; `/fork` worktrees survive save/reload |
| `3x` RTX 5090 `TriQwen4Engine` (`125B`, `V36`) | `2,258`-tok pp `2,663.2` vs `1,716.2 tok/s` (`llama.cpp`, `1.55x`); decode `81.0` `K=1` / `101.1 tok/s` `K=2` (`<= 2k`), `76.0` vs `96.5` (`> 2k`) | `25,088/25,088` experts resident; `134.3 ms` DDR5 wake & `498.2 ms` NVMe wake (`0.000e0`); `llama.cpp` faster `> 2k` |
| Bare-metal `vfio-pci` `QMDV05_00` (`0000:49:00.0`, `V31`) | `7/7` `qwen4_sm120.cubin` outputs bit-exact vs `CUDA 13.3`; `256 KiB` `0xCAB5` CoW fork `41.5 us` (`0.000e0`) | `0` `libcuda` in PVH `no_std` guest; `3/3` boots identical (`0/0/0` AER); `P8` boot clocks |
| CPU-only `1.5B` `Q4_K_M` (`16` threads, `0 MiB` VRAM, `V30`/`V36`) | `1,310.6 tok/s` pp (`+11.0%`), `48.24` vs `51.62 tok/s` decode (`93.5%` of `llama.cpp`); `64/64` parity (`mean_KL = 6.43e-3`) | Zero-copy paged `SlabStore` GQA + `AVX-512 VNNI`; `3`-project switch `79.7 ms` (`0.000e0`), `-6.5%` decode gap |
| Multi-project CoW switch, NVMe wake & tiered KV (`V25`-`V34`) | `125B` `4`-project switch `513.6 ms` vs `88.7 s` (`172.6x`, `0.000e0`); `16,914`-tok `64 MiB/GPU` cap `144.7 tok/s` (`3/3` needles) | `421.3 MiB` NVMe wake `1.56 s` (`1`-byte tamper rejected); `0` GPU slabs when parked |
| `bwrap` containment, `git worktree` rollback & self-host (`V23`-`V30`) | `9/9` adversarial probes blocked (`0` hook execs); `3/3` self-host & `fieldsmith-mesh` (`7,937` LOC) solved (`3` vs `12` turns seeded) | `.git` RO, `.cargo` empty RO, `rwxp = 0`, `0.000e0` CoW rollback -> `crucible/fix` worktree |

## Scope Limits

- `Qwen3` per-head Q/K RMSNorm is unit-tested; live end-to-end CPU parity is measured on `Qwen2.5-1.5B` (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`), with a `-6.5%` CPU decode gap vs `llama.cpp` and slower steady `> 2k` `125B` GPU decode (`76.0` vs `96.5 tok/s`).
- Live GPU prefill is measured up to `16,914` tokens; `262,144` native and `1,048,576` tiered KV directories are unit-tested beyond `16,914` tokens.
- Linux supervisor mode currently implements `HwBusCapability::xfer` over `SG_IO` (`/dev/sr*`, `/dev/sg*`); USB `usbfs`, serial, and bare-metal `Plane D` DMA rings share the `3`-method trait and remain to be wired.
- `mmproj.rs` supports `Qwen4`'s non-deepstack `qwen3vl_merger` projector on static `P6` frames; intermediate `deepstack` ViT hooks, multi-frame video tubes, and `CpuMux` `Qwen2.5-VL` encoders are not wired.
- `crucible-serve` is loopback-only (`127.0.0.1:18790`) by default; remote TLS termination is out of scope.

## Verified Commands

```bash
cargo build --release --workspace --locked
cargo test --workspace --locked
./target/release/crucible-bwrap-test --selfcheck
./target/release/crucible-runtime verify-v20
./target/release/crucible-runtime verify-v18
./target/release/crucible-traj validate forge/trajectories/horizon4-v28-git-rollback.jsonl
```

## Documentation

- [VISION.md](VISION.md): thesis, axioms, split-plane boundary, and capability horizons.
- [SECURITY.md](SECURITY.md): trust boundaries, containment guarantees, and scope limits.
- [AGENTS.md](AGENTS.md): verification gates, claim discipline, and architectural rails.
- [forge/verification/](forge/verification/): canonical empirical reports (`V1` through `V48`).
- [LICENSE](LICENSE): GNU Affero General Public License v3.0 or later.
