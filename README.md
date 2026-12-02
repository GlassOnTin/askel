# Crucible

Experimental Rust resident tensor runtime and `W^X` `WASIp2` sandbox built for single-owner Linux workstations (`AVX-512 VNNI`, `sm_120` Blackwell GPUs, copy-on-write `36xSSM + 12xKV` state trees, unprivileged `bwrap` workspace containment, and an in-process coding loop).

Crucible is not a `llama-server` or `ollama` clone meant to sit behind external Node.js chat wrappers. The goal is one resident process where the model's `36xSSM + 12xKV` state tree, `sm_120` execution, contained workspace tools, and `W^X` `WASIp2` micro-sandboxes share the same inner loop.

## Current Status and Empirical Performance (`V23`)

Measured in one canonical run (`crucible-v23-verify`, `run_id=1796239247`) on `125B` `Qwen3.8-Flash-Next` (`UD-Q4_K_XL-MTP`) across two RTX 5090 GPUs (`0000:01:00.0` PCIe Gen 5 x16 + `0000:19:00.0` USB4/TB5 eGPU; `0000:49:00.0` untouched at `0 MiB`) with CPU-spilled MoE experts on a Ryzen 9 9950X (`16` threads, `MemoryMax=16G`). Controlled comparator is `llama-completion` (pinned commit `87a068c00`) with matched flags `-ngl 99 -ot "\.ffn_.*_exps\.=CPU" -t 16 -tb 16 -b 2048 -ub 1024 -fa on --temp 0 --seed 1 --no-warmup -no-cnv`:

| Measurement (`N = 3` trials or Gate count) | Crucible `V23` | `llama-completion` (`87a068c00`) | Notes |
| :--- | :--- | :--- | :--- |
| `2,239`-tok prefill (median `[min..max]`) | `156.33 [140.89..159.85] tok/s` | `185.05 [184.83..186.05] tok/s` | `llama-completion` is faster on apples-to-apples prefill under matched `-t 16 -tb 16 -b 2048 -ub 1024 -fa on` |
| `K = 1` non-speculative decode (median `[min..max]`) | `19.54 [15.46..19.62] tok/s` | `21.83 [21.30..21.93] tok/s` | `llama-completion` is faster on matched `K = 1` decode without speculation |
| `K = 2` MTP speculative decode (cold / warm) | `27.52 [27.47..28.07]` / `29.83 [27.52..31.21] tok/s` | Not enabled in comparator | `72.2%` cold / `88.2%` warm MTP acceptance; feature-asymmetric vs `K = 1` baseline |
| Differential `VNNI-on` vs `VNNI-off` (`FP32` CPU MoE) | `0/256` top-1 flips (`0.00%`), `93.59%` top-5 overlap, `KL mean = 7.52e-3` | Reference is Crucible `FP32` CPU MoE | `4` prompts x `64` steps (`0/4` free-running greedy divergences); `B=64/256/1024` batch diff `0.000e0` |
| Tiered-KV parity (`4,096` tok dense vs `16 MiB/GPU` cap) | `max_logit_diff = 0.000e0`, `16/16` exact greedy | N/A | `86,598` page-pairs spilled to DDR5, `82,478` hydrated, `(0, 0)` leaked slabs |
| `16,914`-tok 3-needle + 6-distractor (`64 MiB/GPU` cap) | `144.69 tok/s`, `3/3` needles recalled, `0/6` distractors | N/A | Needles at `[2672, 8807, 14391]`; `336.4M` QSA blocks evicted, `308,500` spilled, `291,156` hydrated, `0` NaN/Inf |
| `bwrap` workspace containment negative suite | `5/5` adversarial probes PASS | N/A | Blocks `/home/ian/.ssh`, external/host-loopback net, immutable test tamper (`EROFS`), symlink escape, and runaway child processes |
| `O(1)` CoW `K = 3` branch racing (`6` held-out crates) | `6/6` linear (`c0`), `6/6` CoW `K = 3` race | Re-prefills `36xSSM` layers per fork | Includes read-only `fieldsmith-mesh` (`7,937` LOC) canary; `18` forks in `427.7 µs` total, `54,700` prefill tokens saved, `(0, 0)` leaked slabs |

Hardware baseline note: earlier `3x` RTX 5090 `code16k` benchmarks (`2,084-2,379 tok/s` prefill, `109-154 tok/s` decode) used `96 GiB` GDDR7 across three GPUs with most of the `106 GiB` model VRAM-resident. `V21`-`V23` keep `0000:49:00.0` strictly at `0 MiB`, running on `64 GiB` across two RTX 5090s with DDR5-resident CPU MoE experts (`-ot "\.ffn_.*_exps\.=CPU"`).

Scope limits: live GPU prefill has been measured up to `16,914` tokens (the `262,144` native / `1,048,576`-scalable page directory is verified by unit tests beyond `16,914` tokens); on the 6-task held-out suite, `c0` solved `6/6` so pass-rate lift from `K = 3` CoW racing over linear retry on harder multi-bug repos is not yet established; `crucible-serve` is tested on loopback only.

## Security Boundaries Enforced in Code

- **Contained coding-agent execution (`forge/crucible-serve/src/sandbox_exec.rs`):** Every `cargo test` runs inside unprivileged `/usr/bin/bwrap --unshare-all --die-with-parent --clearenv` wrapped in a per-invocation `systemd-run --user --scope -p MemoryMax=16G -p TasksMax=256`. Host `$HOME`, `~/.ssh`, `~/.cargo/credentials*`, and host loopback ports are unreachable; `Cargo.toml`, `Cargo.lock`, `build.rs`, and `tests/` are mounted `--ro-bind`. Workspace reads/writes walk components via `fs::symlink_metadata` and open with `O_NOFOLLOW`, and `edit_file` rejects immutable paths.
- **HTTP server hardening (`crucible/runtime/src/mcp_server.rs`, `forge/crucible-serve/src/main.rs`):** Both servers bind to `127.0.0.1:18790` by default, refuse non-loopback binds without `--allow-non-loopback` plus an auth token, validate `Host`/`Origin` (`403`), cap headers at `16 KiB` (`431`) and request bodies at `2 MiB` (`413`), enforce `30 s` socket I/O timeouts, bound concurrent connections (`503`), and set strict `Content-Security-Policy` headers on `GET /share/<sha>`.
- **`W^X` `WASIp2` sandbox and egress isolation (`crucible/runtime/`):** `Wasip2Sandbox` enforces Wasmtime fuel metering (`OutOfFuel` trap in `< 1 ms`), `StoreLimits` linear-memory caps (`16 MiB`), and epoch deadlines. `RemoteApiLimb` speaks plain `http://` only (`0` `libssl`, `0` `curl` shell-out), blocks `PrivateFinancial` and `UntrustedExternal` egress unless overridden by a single-use digest-bound Tier 4 token (`UntrustedExternal` cannot be overridden), and applies a compiled banking-origin deny-list.
- **Experimental Living Sigil demo modules (`sigil.rs`, `studio_ui.rs`):** Secondary experimental demo modules verified by `verify-v20` (`ed25519-dalek` signatures against `TrustedKeyStore`, `4 MiB` PNG decompression cap, per-check static pre-wake inspection).

## Verified Commands

The pure-Rust `crucible-runtime` binary links only `libgcc_s`, `libm`, and `libc` (`0` `libcuda`, `0` `libpython`, `0` `libssl`, `0` `rwxp` mappings). Every command below was executed and verified in `V23`:

```bash
# Run workspace unit tests (runtime, engine, serve, verify, host, bindgen, gb202, trajectories)
cargo test --workspace

# Validate Contract #4 trajectories emitted by V23 6-task CoW branch racing
cargo run --release -p crucible-trajectories --bin crucible-traj -- validate forge/trajectories/horizon4-v23-cow-racing.jsonl

# Run V20 adversarial security verification (Ed25519, TrustedKeyStore, Wasm/decompression bombs, HTTP hardening, exact-body egress)
cargo run --release -p crucible-runtime -- verify-v20

# Run V18 email taint, digest-bound send, banking deny-list, and W^X WASIp2 statement parser verification
cargo run --release -p crucible-runtime -- verify-v18

# Inspect the native in-process 125B coding agent CLI (no Node.js, no external HTTP harness)
cargo run --release -p crucible-serve --bin crucible-agent -- --help

# Inspect the local loopback GPU server flags (defaults to --bind 127.0.0.1:18790, --max-ctx 262144)
cargo run --release -p crucible-serve --bin crucible-serve -- --help
```

## Architecture and Verification Reports

Crucible is licensed under AGPL-3.0-or-later. Detailed architecture and numbered empirical verification logs live in:

- [VISION.md](VISION.md): hardware topology, anti-drift non-goals, four-tier consent ladder, and horizon roadmap
- [forge/verification/](forge/verification/): reproducible verification reports (`V1` through `V23`)
- [forge/verification/V23.md](forge/verification/V23.md): `bwrap` containment probes, differential `VNNI` vs `FP32` quality, controlled `N = 3` `llama.cpp` comparison, `16,914`-tok 3-needle tiered-KV parity, `engine.rs` modularization, and 6-task CoW branch-racing report
