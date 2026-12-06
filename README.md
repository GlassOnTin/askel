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

One thin native floor owns the hardware. Everything above it moves into KV+SSM state and `W^X` `WASIp2`.

```text
+----------------------------------------------------------------------+
|  KV+SSM State Trees + W^X WASIp2 Agency                              |
|  crucible-mux | agent-orchestrator.wasm (0 net/FS) | bwrap workspaces|
+----------------------------------------------------------------------+
|  Minimal Native Floor (Rust + AVX-512 VNNI + sm_120 SASS)            |
|  tensor execution | O(1) CoW 36xSSM+12xKV paging | PDA | W^X host    |
+----------------------------------------------------------------------+
|  Thin Linux Supervisor (IOMMU, USB4/TB, NVMe HMB, FLR, namespaces)   |
+----------------------------------------------------------------------+
```

- Crucible is not a `llama-server` clone built behind external Node.js harnesses.
- Background workspaces park to host DDR5 and hold `0 MiB` of GPU KV/SSM slabs.
- Switching repositories restores exact `248,320`-logit state in milliseconds instead of re-prefilling.
- Workspace `cargo test --offline` runs inside unprivileged `bwrap` with read-only `tests/`, `Cargo.toml`, `Cargo.lock`, and `build.rs` (the same `run_contained_cargo_test` domain the agent harness uses; humans invoke it directly as `crucible-bwrap-test --ws <dir>`).
- `crucible-bwrap-test --selfcheck` re-runs the whole workspace with the session bus scrubbed (`DBUS_SESSION_BUS_ADDRESS`, `XDG_RUNTIME_DIR` removed) and rejects toolchains older than the `rust-toolchain.toml` pin, so no test silently depends on a desktop session or a stale `PATH` toolchain.

## Quickstart (`0 MiB` GPU VRAM by Default)

Runs on any x86_64 Linux machine with rustup, `bwrap`, and a `Qwen2.5` or `Qwen3` GGUF (`Q4_K_M`, `Q5_K_M`, `Q6_K`, or `Q8_0`) placed in `~/.cache/crucible/models/` (or passed via `--model` / `CRUCIBLE_MODEL`). The toolchain is pinned in `rust-toolchain.toml` (`wasmtime 51` requires `rustc >= 1.97.0`). `crucible doctor` and `crucible test` work immediately with no model.

```bash
cargo build --release --bin crucible
./target/release/crucible demo
cd my-project && /path/to/crucible
```

Top-level `crucible` modes (zero-GPU CPU default at `0 MiB` VRAM; `--auto` picks the best Qwen model and backend for detected RAM/VRAM; `--gpu` or `--model qwen4` routes to `qwen4exp`):

```text
crucible [dir]            open workspace interactively (--auto picks best model/backend; /help for slash commands)
crucible models [--all]   inspect host RAM/VRAM fit, local models (#1..#N), and Qwen pull presets
crucible pull <preset>    download a curated Qwen GGUF (0.5B..125B, multi-shard PLE, --dry-run)
crucible gfx <tool> [arg] run a shared WASIp2 graphical app in terminal at 0 MiB VRAM (e.g. kitty hw:cdrom)
crucible demo [--auto]    guided disposable tour (open, switch, ask, fork, bwrap test, rollback, promote)
crucible test [dir]       run contained bwrap `cargo test --offline` (no model required)
crucible ask <prompt...>  single-shot streamed answer with automatic NVMe session save/wake
crucible doctor           check bwrap, rustc pin, containment mode, wasm, models, and GPUs
```

Inside the interactive prompt (`my-crate> ` or `my-crate@exp> `): type plain text to ask (backed by resident `WASIp2`-gated tools and shared `W^X` Wasm tools), or use `/models`, `/model <#|alias|name>` (live in-session model & CPU/GPU swap preserving `ledger.jsonl` and `/fork` worktrees), `/open <dir> [--untrusted]`, `/switch <name>`, `/fork <label>`, `/test`, `/diff`, `/rollback`, `/promote [commit message]`, `/list`, `/status`, `/tools [name | rollback <name>]`, `/gfx <tool> [proto] [path]`, `/ui [tool [path] | stop]`, `/compact [keep_steps]`, `/clear`, `/reset`, `/drop [name]`, `/fix <task>` (`--gpu`), and `/quit`.

Low-level workspace binaries (`crucible-mux`, `crucible-agent`, `crucible-serve`, `crucible-bwrap-test`) remain available unchanged:

```bash
cargo build --release --workspace
cargo test --workspace
./target/release/crucible-bwrap-test --selfcheck
```

## Multi-GPU Workstation (`--backend gpu`)

Uses `183` custom `sm_120` SASS kernels (`0` cuBLAS, `0` `STL`/`LDL` spills verified by `scripts/verify_sass_sm120.py`: `Q8_1` + `__dp4a` `MMVQ`, Blackwell INT8 `IMMA` `MMQ`, `HMMA` causal FlashAttention-2 prefill, `170`-SM Split-KV Flash-Decode, GPU expert-grouped MoE across `Q4_K`/`Q5_K`/`Q6_K`/`Q5_1`/`Q8_0`/`BF16`, deterministic in-graph GPU QSA Top-K, fused `hc_4stream_mix_q8_1`, concurrent `2`-slot `K=2` MoE, and coalesced zero-copy CoW GDN) plus `AVX-512 VNNI` CPU MoE. Supports both official `Qwen4-35B-A3B` (`256` experts, split-shard `-00002-of-*` / `--ple` PLE tables, fused `hc_*_down_inject`/`attn_qkv_gate`/`ssm_beta_alpha`, `blk.40.nextn.hc_head`) and `Qwen3.8-Flash-Next` (`125B`, `512` experts). Auto-routes models `<= 26 GiB` (e.g. `Qwen4-35B-A3B-UD-Q4_K_XL` at `23.02 GiB`) to single Gen5 x16 GPU `0` while spreading larger models (`UD-Q8_K_XL`, `125B`) across `3x` GPUs (`0,1,2`, `TriQwen4Engine`, `100.0%` expert + MTP residency in `96 GiB` GDDR7) or `DualQwen4V17Engine` when the third GPU is isolated on `vfio-pci` (overridable via `--gpus` or `CUDA_VISIBLE_DEVICES`). Runtime `dlopen("libnvidia-ml.so.1")` telemetry powers sub-15ms `crucible doctor` (`11.1 ms` median) and live `/status` without linking `libcuda` or `libnvidia-ml`.

```bash
export CRUCIBLE_MODEL=/path/to/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf
export CRUCIBLE_CUBIN=target/qwen4_sm120.cubin

./target/release/crucible-mux --backend gpu --auto-save /tmp/crucible-gpu-sessions
./target/release/crucible-agent --workspace ./my-crate --task "Diagnose and fix failing tests"
./target/release/crucible-serve --bind 127.0.0.1:18790
```

## Measured Numbers (`V23`-`V48`)

Single-run canonical measurements on Ryzen 9 9950X (`16` threads, `MemoryMax=16G`), dual RTX 5090 (`01:00.0` PCIe Gen 5 x16 + `19:00.0` USB4/TB5 eGPU; third GPU `49:00.0` at `0 MiB` for `V23`-`V31`), and `1x`/`2x`/`3x` RTX 5090 (`01:00.0` + `19:00.0` + `49:00.0`, up to `96 GiB` GDDR7 for `V34`-`V48`).

| Capability | Measured Result | Notes |
| :--- | :--- | :--- |
| Native `mmproj` (`qwen3vl_merger`) ViT, decoupled 2D `IMRoPE` & closed-loop `P6` visual self-attention (`V48`) | Zero-VRAM `AVX-512` `mmproj-BF16.gguf` encoder matches `llama.cpp` `libmtmd.so` within **`4.59e-4`** max abs diff (`45 ms` `64x64`, `1,161 ms` `480x320`); live `1x` RTX 5090 `Qwen4-35B-A3B-UD-Q4_K_XL` (`7.18 s` load, GPUs `1,2` at `0 MiB`) inspected its own `240x160` `cd_deck` `P6` pixels (`3` frames, `450` ViT tokens), diagnosed all `3` visual bugs (mirrored `"SUSA"`/`"10/10"`, missing `\|`/`>` glyphs, off-by-one blue badge `"2"` on `track=1`), and forged + visually verified the upright `cd_deck` in `7` steps at **`142.3 tok/s`** (`0.000e0` multimodal CoW rollback, `[0]` slabs); live `/dev/sr0` `60x46` Kitty stream (`7.94 ms` initial render) verified `ASUS`, `01/05 -> 02/05`, `\|<<` / `PLAY->PAUSE` / `>>\|` | `0` new model tool names (`forge_wasm_tool` selftest and `invoke_wasm_tool` automatically splice `<\|vision_start\|><\|image_pad\|>...<\|vision_end\|>` inside `<tool_response>` when `mmproj` is present; `CRUCIBLE_MMPROJ=none` disables); `step_meta[2..4]` decouples `rope_pos` from `kv_write_pos` in static `CUgraphExec` `K=1`/`K=2`, and `ROPEPOS1` preserves diverged `rope_pos` across NVMe snapshots; `196/196` workspace tests (`392` with `--selfcheck`) under `MemoryMax=16G` |
| Minimal `crucible:hw/bus@0.1.0` raw packet + PCM floor & `WASIp2`-resident SCSI MMC driver (`V47`) | Deleted `1,040`-LOC `cdrom_hw.rs` (`0` CDROM structs/ioctls in native Rust); live `1x` RTX 5090 `Qwen4-35B-A3B-UD-Q4_K_XL` (`8.29 s` load, GPUs `1,2` at `0 MiB`) forged pure-Wasm SCSI MMC `0x12`/`0x43`/`0xBE` driver + `240x160` Kitty player (`cd_deck.wasm`, `103,169 B`, `0` net/FS imports) in `5` steps at **`143.6 tok/s`** (`0.000e0` CoW rollback, `[0]` slabs); physical touchscreen taps on Haven (`adb` -> `tmux` -> `0 MiB` VRAM `crucible gfx cd_deck kitty hw:cdrom`) drove `PLAY`, `NEXT` (`01/05 -> 02/05`), and `SEEK` off `/dev/sr0` to PipeWire `SMSL USB AUDIO Pro` (`[active]`) | `HwBusCapability` (`info`, `xfer`, `pcm-write`) in `crucible-runtime` denies unattached calls (`CapabilityDenied`) and rejects `UntrustedExternal` (`TaintEscalationDenied` in both Wasm orchestrator and host floor); `forge_wasm_tool` auto-links zero-crate `254`-byte `component-type` shim when `crucible_hw` is referenced; `193/193` workspace tests (`386` with `--selfcheck`) under `MemoryMax=16G` |
| Capability-brokered `hw:cdrom` USB Audio CD lens, aspect-aware mobile Kitty `/gfx`, and live `Qwen4-35B-A3B` CD player synthesis (`V46`) | Live `1x` Gen5 x16 RTX 5090 `Qwen4-35B-A3B-UD-Q4_K_XL` (`8.59 s` load, GPUs `1,2` at `0 MiB`): `2`-turn / `7`-step live probe of `/dev/sr0` (`ASUS SDRW-08U9M-U`, `5` tracks, `25:33`, `dae_ok=true`) + autonomous `rustc` self-repair (`cd_deck` `93,397 B`, `240x160` `P6`, `0` net/FS imports, `4.49M` fuel) + live `hw:cdrom` render at **`135.9 tok/s`**, `0.000e0` CoW rollback, `[0]` slabs; `0 MiB` VRAM `crucible gfx cd_deck kitty hw:cdrom` streamed `29` + `21` live `8 fps` Kitty frames with real `44.1 kHz` Red Book audio to PipeWire `SMSL USB AUDIO Pro` (`[active]`) across SGR touch `PLAY` and `NEXT` | `0` new model tool names (`hw:cdrom` gated on `WorkspaceTaint::Clean` in both `agent-orchestrator.wasm` and native floor; `TaintEscalationDenied` on `UntrustedExternal`); added `placement_cells_for_frame` aspect sizing for mobile terminals, `InvalidPpmP6` selftest check, and `XDG_RUNTIME_DIR` fallback inside SSH `tmux`; `193/193` workspace tests (`386` with `--selfcheck`) under `MemoryMax=16G` |
| Hardware-aware Qwen advisor (`crucible models`), `crucible pull`, `--auto` & live `/model` CPU/GPU swap (`V45`) | Live CLI session swap `qwen2.5-0.5b` (`0 MiB` VRAM) -> `Qwen4-35B-A3B-UD-Q4_K_XL` (`1x` RTX 5090 `0`, GPUs `1,2` at `0 MiB`) -> `qwen2.5-0.5b` (`CUDA` context destroyed) in **`13.52 s`** wall with `[0, 0, 0]` MiB post-exit VRAM; in-place CPU `0.5B -> 1.5B` swap rebuilt `2` workspaces (with `/fork` worktree) in **`2.19 s`** (`0` leaked slabs) | `HardwareProfile` probes `/proc/meminfo`, cgroup `MemoryMax`, NVML + sysfs BAR1 (`0 MiB` VRAM, `< 10 ms`), and `sm_120` capability across `7` verified hardware tiers (`3 GiB` VM to `3x 32 GiB` / `1x 96 GiB`); `14` curated Qwen GGUF presets (`0.5B`..`125B`, 2-shard PLE) with `aria2c`/`curl` resumable `crucible pull`; `192/192` workspace tests (`384` with `--selfcheck`) under `MemoryMax=16G` |
| Native terminal graphics (`Kitty`, `iTerm2`, `Sixel`, `Halfblock`, `$TMUX`), zero-KV-bloat inline frames & `/gfx` SGR touch (`V44`) | Live `1x` Gen5 x16 RTX 5090 `Qwen4-35B-A3B-UD-Q4_K_XL` (`8.24 s` load, GPUs `1,2` at `0 MiB`): `2`-step zero-retry forge + inline invoke at **`158.2 tok/s`** (`ripple_pad` `160x90` `P6`), SGR touch tap -> `{"cx":39,"cy":26,"taps":1}` verified across `kitty` (Haven `a=T` + Mutiny `a=t` + `tmux` DCS), `iterm2` (`OSC 1337`), and `sixel` (`336/336` exact pixels in Gate 1); `21,600 B -> 142 B` (`152.1x`) KV summary (`0` `U+FFFD` in `ledger.jsonl`), `0.000e0` CoW rollback, `[0]` slabs | `0` new model tool names, `0` HTTP ports needed over SSH; `/gfx <tool> [kitty\|iterm2\|sixel\|blocks] [path]` (`--tty` alias) runs alternate-screen SGR mouse/touch + key loop; `WasmTurnOrchestrator` raised to `50M` fuel; `190/190` workspace tests (`380` with `--selfcheck`) under `MemoryMax=16G` |
| Loopback `WASIp2` `/ui` substrate, `P6` multipart video stream & live `Qwen4-35B-A3B` UI synthesis (`V43`) | Live `1x` Gen5 x16 RTX 5090 `Qwen4-35B-A3B-UD-Q4_K_XL` (`8.34 s` load, GPUs `1,2` at `0 MiB`): `2`-step zero-retry forge at **`152.2 tok/s`** (`orbit_calc` interactive slider/button/SVG UI `400->500->35,786 km` GEO = `3.075 km/s`, `1435.7 min` in **`90.6 us`**, `fuel=50,213` + `wave_stream` `64x48` `P6` streaming `4` animated PNG frames, `8,497 B`), `0.000e0` CoW rollback, `[0]` slabs | `0` new model tool names (`0` net/FS WASI imports); `WasmUiServer` (`127.0.0.1` only, `403` Host/Origin CSRF guards, strict CSP) auto-detects `ui`+`svg`, `?path=` workspace lens, `P6` `<canvas>` + `/stream/<tool>` `multipart/x-mixed-replace` PNG video, and `<iframe sandbox="allow-scripts">` HTML/WebGPU (`window.crucible.step`), with state-preserving `v1->v2` hot-reload; `188/188` workspace tests (`376` with `--selfcheck`) under `MemoryMax=16G` |
| Meta `WASIp2` tool provenance, monotonic regression ratchet, rollback & live `Qwen4-35B-A3B` self-upgrade (`V42`) | Live `1x` Gen5 x16 RTX 5090 `Qwen4-35B-A3B-UD-Q4_K_XL` (`8.21 s` load, GPUs `1,2` at `0 MiB`): `3`-step autonomous tool upgrade at **`149.6 tok/s`** (`list_wasm_tools(rust_item_audit)` -> `forge_wasm_tool` `v1->v2` passing `2` prior + `1` new test, `fuel=15,468` -> `invoke_wasm_tool` `"fn=3 struct=2"`), `0.000e0` CoW rollback (`248,320` logits), `v2->v1` `rollback_tool` (`0` recompiles), `[0]` slabs post-close | `0` new tool names (`list_wasm_tools(name?, start_line?, end_line?)` overloaded; `/tools [name \| rollback <name>]`); Ed25519 `sig_v2` binds `.wasm` + `sources/<sha>.rs` + `prev_sha256` + `test_cases` (`SourceDigestMismatch` on 1-byte `.rs` tamper, `InvalidSignature` on `test_cases` tamper, `RegressionRatchetFailed` on breaking `v2`); plain `crucible --gpu` defaults to `Qwen4-35B-A3B-UD-Q4_K_XL`; `370/370` workspace tests under `MemoryMax=16G` |
| Official `Qwen4-35B-A3B` (`UD-Q4_K_XL` & `UD-Q8_K_XL`) native bring-up & topology matrix (`V41`) | `UD-Q4_K_XL` on `1x` Gen5 x16 RTX 5090 (`8.21 s` load, `10,496/10,496` 100% resident): `pp(2048)` `3,749.0 tok/s`, `K=1` `131.2 tok/s`, live `4`-step `WASIp2` coding agent (`MTP K=2`) **`169.1 tok/s`** (`1p/0f`, `/compact` `1631->892`, `32/32` parity, `0.000e0` rollback); `UD-Q8_K_XL` on `2x` PCIe (`0,2`): `K=1` `112.1 tok/s`, live `4`-step coding agent **`137.1 tok/s`** (`1p/0f`); `3x` (`0,1,2`): `pp(2048)` `1,932.6 tok/s`, `27.46 s` load | `183/183` `sm_120` kernels (`+29` V41 MoE kernels across `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`BF16`, `0` `STL`/`LDL` spills, `9/9` Stage D `gemv_*` intact); auto-discovers split `-00002-of-*` PLE shards (`--ple` / `CRUCIBLE_PLE` override); fused `hc_*_down_inject`/`attn_qkv_gate`/`ssm_beta_alpha` + `blk.40.nextn.hc_head`; auto-routes `<= 26 GiB` models to GPU `0` (`0 MiB` on idle GPUs); `--model <name|dir>` selector (`qwen4`, `qwen4-q8`, `qwen3.8`); `369/369` workspace tests under `MemoryMax=16G` |
| Live `3x` RTX 5090 `125B` audit, direct `WASIp2` tools, corpus-scale `code-outline`, single-alloc `/compact` & `/fork` persistence (`V40`) | `648/648` real + stress files outlined (`0` traps, down from `24`; `310 KiB` / `8,182`-line `qwen4_sm120.cu` in `1,115.5 us`, `p50=45.2 us`, `viewport.ts` `32` class methods); live `39K`-tok session `/compact` `39,213 -> 2,526` tok (`15.5x`, `940.6 ms`), GPU slabs `[29441, 29441, 29442] -> [1925, 1925, 1926]`, `/list` `1,061.5 -> 174.8 MiB`, `0`-step `125B` recall (`79.5 tok/s`); live `4`-step direct `code_outline` + `edit_file` + scoped `bwrap` test (`96.5 tok/s`, `1p/0f`) | Interactive `immutable_rel_paths` allows `Cargo.toml`/`tests/` while blocking `.git`/`.cargo` (auto-upgraded on wake); `19 -> 0` legacy double-wrapped ledger rows auto-migrated; `close_all_preserving_worktrees` fixes unpromoted `/fork` worktree wipe on saved exit (`crucible/orient-opt` survived reload + `/promote` with `main` untouched); mid-turn `SIGINT` reverted staged `edit_file` byte-for-byte with `[1373, 1373, 1374]` exact GPU slabs (`0` leaked) and `[0, 0, 0]` post-close (`0 MiB` on all 3 GPUs) |
| Resident context lifecycle (`/clear`, `/compact`, auto-compact) & `WASIp2` preservation (`V39`, `0 MiB` VRAM) | `46`-entry (`47,959`-tok) ledger compacted to `1,044` tok (`45.9x` reduction, `keep=0`) / `5,845` tok (`keep=2`) with `0` double-wrapped ChatML and `100%` human turns + final syntheses verbatim; live CPU `/fork` preserved git worktree, dirty file, and forged `v39_line_counter` (`19.2 us`) across `/compact` (`4,998 -> 748` tok, `6.7x`, slabs `8,960 -> 1,316`) & `/clear` (`748 -> 601` tok, `0` slabs after `close_all`) | Shared `context_mgmt.rs` (`536` LOC); mid-turn `forge_wasm_tool` syncs `seq=0`; `CRUCIBLE_AUTO_COMPACT_TOKENS` defaults (`49,152` GPU / `12,288` CPU) verified in live PTY at `2,200` tok; `/list` reports active GPU KV+SSM+QSA MiB (`1,273.0 -> 139.2 MiB`); live GPU reset/compact compile-verified only |
| Built-in `code-outline.wasm`, scoped `run_cargo_test(package?, filter?)`, `SIGINT` turn cancel & catalog refresh (`V38`, `0 MiB` VRAM) | `artifacts/code-outline.wasm` (`108,704 B`, `0` net/FS imports) warm median `13.5 us`; `2,501`-line Rust file `147,339 B -> 2,285 B` (`64.5x` compression, exact `start..end` ranges); scoped `bwrap` `run_cargo_test(package=crate-a, filter=test_fast_target)` `passed=1, failed=0` skipping `crate-b` failure; live PTY `Ctrl-C` preserves pre-turn state (`0` leaked turns) | `2,048`-tok step cap, `24` tool steps, `CARGO_BUILD_JOBS=8` (`90 s` scoped / `120 s` workspace timeout); `FlagInjectionDenied` in both `agent-orchestrator.wasm` (`122,093 B`) and host; session wake refreshes `ledger_entries[0]` with newly forged shared `WASIp2` tools while preserving conversation history |
| Resident `WASIp2` tool loop & shared tool forge (`V37`, `3x` RTX 5090 `125B` + CPU `1.5B`) | Offline `bwrap` `forge_wasm_tool` `121.0 ms`, warm `invoke_wasm_tool` `10.7 us` (Gate 1) / `46.0 us` (live `125B` cross-workspace); live `125B` multi-file `read_file` (`86.0 tok/s`), autonomous `forge_wasm_tool` (`90.3 tok/s`), cross-workspace invoke (`0` recompiles, `86.9 tok/s`), `edit_file` + `0.000e0` rollback (`248,320` logits) | `agent-orchestrator.wasm` (`0` net/FS imports) gates XML/JSON tool calls & `UntrustedExternal` taint; `ToolCallStreamFilter` leaks `0` XML; Ed25519 + SHA-256 fail-closed store rejects 1-byte `.wasm`/`index.json` tamper and `OutOfFuel` loops; CPU `1.5B` tool turn + `0.000e0` rollback (`151,936` logits) at `0 MiB` VRAM |
| `3x` RTX 5090 `TriQwen4Engine` (`125B`, `V36`, `N=3` median) | `2,258`-tok pp `2,663.2` vs `1,716.2 tok/s` (`1.55x` faster, `9.96x` over V34); decode at `2,258` tok `K=1` `76.0` / `K=2 MTP` `76.2 tok/s` vs `96.5 tok/s` (`llama-completion -ngl 999`); `8K` (`8,192` tok) `74.0 tok/s` (`+7.2%` over legacy) | `25,088/25,088` (`100.0%`) experts resident (`43.57 s` load); `154/154` `sm_120` kernels `0` `STL`/`LDL` spills; `HMMA` FA2 prefill `KL = 2.564e-5`; `<= 2k` ctx reaches `81.0-82.4 tok/s` `K=1` / `94.7-101.1 tok/s` `K=2 MTP` (`32/32` parity); `[31, 31, 31]` in-graph QSA replays (`0` rollbacks); `134.3 ms` DDR5 wake (`0.000e0`), `498.2 ms` NVMe cold wake (`0.000e0`); `llama-completion` remains faster on steady `> 2k` decode |
| Bare-metal `vfio-pci` `QMDV05_00` (`0000:49:00.0`, `V31`) | `7/7` production `qwen4_sm120.cubin` outputs bit-exact vs `CUDA 13.3` (`0000:01:00.0`) | Zero `libcuda` in PVH guest; `3/3` boots identical (`0/0/0` AER); `256 KiB` VRAM-to-VRAM `0xCAB5` CoW SSM fork `41.5 us` / rollback `42.0 us` (`0.000e0`); `P8` boot clocks |
| CPU-only `1.5B` `Q4_K_M` (`16` threads, `0 MiB` VRAM, `V36`) | `1,310.6 tok/s` prefill (`+11.0%`), `48.24 [45.98..50.08] tok/s` decode (`93.5%`, `N=3` median vs `llama.cpp` `1,181.3` / `51.62 tok/s`) | Zero-copy paged `SlabStore` GQA (`0` `copy_layer_kv_flat`), group-fused AVX-512 online softmax, `dot_panel16_q5_k_q8_k_vnni_1` + 2-row `Q4_K`; `64/64` exact parity (`128/128` across 4 quants in `v29-verify`); decode rose `+10.6%` over V29 (`43.6 -> 48.24 tok/s`), `-6.5%` gap remains |
| CPU-only 256-step repack quality (`Q4_K_M`, `4x64` tok, `V30`) | `5/256` top-1 flips (`1.95%`), `95.08%` top-5 overlap, `mean_KL = 6.43e-3` | `2/4` exact `64/64` vs `llama-completion` (`code`, `math`); `p99_KL = 5.51e-2` |
| CPU-only 3-project switch (`1.5B` `Q4_K_M`, `0 MiB` VRAM) | `79.7 ms` vs `454.9 ms` prefill (`5.7x`); `0.000e0` logit diff | Streaming `ask` + `rollback` `0.000e0`; NVMe cold wake `157.2 ms` (`0.000e0`) |
| Dual-GPU 4-project switch (`125B`, `12,673` tok) | `513.6 ms` vs `88.7 s` prefill (`172.6x`); `0.000e0` logit diff | `1` active GPU workspace; `0` GPU slabs when parked |
| Cross-process NVMe wake (`125B`, `421.3 MiB`) | `1.56 s` (`56.8x` vs prefill); `0.000e0` across `248,320` logits | 1-byte tamper and stale ledger rejected (`SnapshotStaleOrCorrupt`) |
| `W^X` `WASIp2` turn-state machine (`agent-orchestrator.wasm`) | `110 KiB`, `0` net/FS imports, `rwxp = 0`, `16.0 us` warm med | Denies `.git`/`.cargo` unconditionally; `agent_loop.rs` `1,038` LOC |
| `git worktree` + live `125B` rollback-path test (`V28`) | `0.000e0` CoW rollback (`248,320` logits) -> `4`-turn recovery (`23.9 s`) | Injected speculative compile regression triggered `RequestRollbackAndRetry`; promoted on `crucible/fix` (parent `main` untouched); `1` preference pair |
| Horizon 4 self-hosting (2-crate Crucible snapshot in `bwrap`) | `3/3` candidates solved both regressions (`4p/0f` immutable verifier tests) | Winner `c0`: `2` turns (`12.8 s`); `3x` CoW fork `519.1 us` (`27,354` tok saved); rollback `0.000e0` |
| `bwrap` + host Git containment (`V23`/`V30`) | `9/9` adversarial probes blocked (`0` host hook executions) | `.git` RO, `.cargo` empty RO (`runner`/`rustc-wrapper` blocked), `gitdir:` verified, `prlimit` fallback, fail-closed rollback poison |
| 2-bug real crate (`fieldsmith-mesh`, `7,937` LOC) | `3/3` candidates solved both bugs (`3p/0f` immutable tests) | Seeded `c1`: `3` turns (`26.8 s`) vs greedy `c0`: `12` turns (`93.2 s`) |
| `2,239`-tok prefill (`N=3` median vs `llama.cpp` `87a068c00`) | `156.33` vs `185.05 tok/s` (`llama-completion -t 16`) | `llama-completion` is faster on matched non-speculative prefill |
| Decode (`N=3` median vs `llama.cpp` `87a068c00`) | `K=1`: `19.54` vs `21.83 tok/s`; `K=2` MTP: `27.52`/`29.83 tok/s` | `llama-completion` is faster on `K=1`; `K=2` MTP is speculative |
| `VNNI` vs `FP32` CPU MoE (`256` steps, `4` prompts) | `0/256` top-1 flips, `93.59%` top-5 overlap, `KL = 7.52e-3` | `B=64/256/1024` batch diff `0.000e0` |
| Live tiered KV (`16,914` tok, `64 MiB/GPU` cap) | `144.69 tok/s`, `3/3` needles recalled, `0/6` distractors | `4,096`-tok dense vs `16 MiB/GPU` spill diff `0.000e0` |

## Scope Limits

- `Qwen3` per-head Q/K RMSNorm is unit-tested; live end-to-end CPU parity is verified on `Qwen2.5-1.5B` (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`).
- Live GPU prefill is measured up to `16,914` tokens; `262,144` native and `1,048,576` tiered KV directories are unit-tested beyond `16,914` tokens.
- On the 4-task hard suite, seeded `K=3` CoW racing converged faster on `fieldsmith-mesh` (`3` vs `12` turns) and tied binary pass rate (`4/4` vs `4/4`).
- `crucible-serve` is loopback-only (`127.0.0.1:18790`) by default; remote TLS termination is out of scope.
- Earlier `3x` RTX 5090 `code16k` numbers (`2,084-2,379 tok/s` prefill, `109-154 tok/s` decode) used `96 GiB` GDDR7 across three GPUs; `V21`-`V25` keep the third GPU at `0 MiB` (`64 GiB` + DDR5 MoE).

## Verified Commands

`crucible-runtime` links only `libgcc_s`, `libm`, and `libc` (`0` `libcuda`, `0` `libpython`, `0` `libssl`, `0` `rwxp`).

```bash
cargo test --workspace
cargo run --release -p crucible-trajectories --bin crucible-traj -- validate forge/trajectories/horizon4-v28-git-rollback.jsonl
cargo run --release -p crucible-runtime -- verify-v20
cargo run --release -p crucible-runtime -- verify-v18
cargo run --release -p crucible-serve --bin crucible-mux -- --help
cargo run --release -p crucible-serve --bin crucible-agent -- --help
cargo run --release -p crucible-serve --bin crucible-serve -- --help
```

## Documentation

- [SECURITY.md](SECURITY.md): trust boundaries, containment guarantees, and scope limits.
- [VISION.md](VISION.md): axioms, two-layer microkernel boundary, and capability horizons.
- [forge/verification/](forge/verification/): canonical empirical reports (`V1` through `V48`).
- [LICENSE](LICENSE): GNU Affero General Public License v3.0 or later.
