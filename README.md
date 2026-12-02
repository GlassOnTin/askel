# Crucible

Experimental Rust resident tensor runtime and `W^X` `WASIp2` sandbox built for single-owner Linux workstations (`AVX-512 VNNI`, `sm_120` Blackwell GPUs, copy-on-write `36xSSM + 12xKV` state trees, DDR5/NVMe hybrid state parking, unprivileged `bwrap` workspace containment, and an in-process coding loop).

Crucible is not a `llama-server` or `ollama` clone meant to sit behind external Node.js chat wrappers. The goal is one resident process where the model's `36xSSM + 12xKV` state tree, `sm_120` execution, multi-project context switcher (`crucible-mux`), contained workspace tools, and `W^X` `WASIp2` micro-sandboxes share the same inner loop.

## Current Status and Empirical Results (`V23` / `V24`)

Measured on `125B` `Qwen3.8-Flash-Next` (`UD-Q4_K_XL-MTP`, `106 GiB` GGUF) across two RTX 5090 GPUs (`0000:01:00.0` PCIe Gen 5 x16 + `0000:19:00.0` USB4/TB5 eGPU; `0000:49:00.0` untouched at `0 MiB`) with CPU-spilled MoE experts on a Ryzen 9 9950X (`16` threads, `MemoryMax=16G`).

### Resident Multi-Project Context Switching & `WASIp2` Orchestrator (`V24`, `run_id=1796244319`)

| Measurement | Observed Result (`crucible-v24-verify`) | Notes |
| :--- | :--- | :--- |
| 4-project DDR5 context switch (`12,673`-tok `ws/fieldsmith`) | `513.6 ms` (`park=103.3 ms`, `wake=407.4 ms`) vs `88,652.6 ms` cold prefill (`172.6x` speedup) | Single active GPU workspace (`active_gpu_ws=1`, parked workspaces hold `0` GPU slabs); `248,320`-logit `max_abs_diff = 0.000e0` after 3 intermediate project switches |
| `O(1)` CoW sub-branching (`ws/fieldsmith@exp`) | `81.1 us` fork; post-drop parity `0.000e0` | Interleaved switches across `ws/rf-link` and `@exp`; `(0, 0)` leaked slabs |
| Cross-process NVMe cold wake (`421.31 MiB` `"CRUCV24\0"` snapshot) | `1,560.8 ms` wake in separate child process (`56.8x` vs cold prefill); `max_abs_diff = 0.000e0` | Exact `248,320`-logit SHA-256 match across processes; 1-byte flip and mutated `ledger.jsonl` rejected (`SnapshotStaleOrCorrupt`) with Canonical Replay Ledger rebuild |
| `W^X` `WASIp2` turn orchestrator (`artifacts/agent-orchestrator.wasm`) | `101,486 B`, `0` net imports, `0` FS imports, `rwxp = 0`, `11.7 us` warm median (`50` runs) | Enforces `UntrustedExternal` (`TaintEscalationDenied`) and immutable-path (`ImmutablePathDenied`) checks before host execution; `119.1 us` median across `75` live GPU-interleaved turns |
| Seeded `K = 3` CoW branch racing (`4` harder multi-bug crates) | Linear `c0`: `3/4` \| CoW `K = 3` race: `3/4` (tie) | `12` forks in `415.1 us`, `54,150` prefill tokens saved, `(0, 0)` leaked slabs; solved `ring-buffer-concurrent`, `fixed-point-pid`, `sparse-csr-cg`; `fieldsmith-mesh-hard-canary` exhausted its 6-turn budget without editing |

### Controlled Inference & Containment Baseline (`V23`, `run_id=1796239247`)

Controlled comparator is `llama-completion` (pinned commit `87a068c00`) with matched flags `-ngl 99 -ot "\.ffn_.*_exps\.=CPU" -t 16 -tb 16 -b 2048 -ub 1024 -fa on --temp 0 --seed 1 --no-warmup -no-cnv`:

| Measurement (`N = 3` trials or Gate count) | Crucible `V23` | `llama-completion` (`87a068c00`) | Notes |
| :--- | :--- | :--- | :--- |
| `2,239`-tok prefill (median `[min..max]`) | `156.33 [140.89..159.85] tok/s` | `185.05 [184.83..186.05] tok/s` | `llama-completion` is faster on apples-to-apples prefill under matched flags |
| `K = 1` non-speculative decode (median `[min..max]`) | `19.54 [15.46..19.62] tok/s` | `21.83 [21.30..21.93] tok/s` | `llama-completion` is faster on matched `K = 1` decode without speculation |
| `K = 2` MTP speculative decode (cold / warm) | `27.52 [27.47..28.07]` / `29.83 [27.52..31.21] tok/s` | Not enabled in comparator | `72.2%` cold / `88.2%` warm MTP acceptance; feature-asymmetric vs `K = 1` baseline |
| Differential `VNNI-on` vs `VNNI-off` (`FP32` CPU MoE) | `0/256` top-1 flips (`0.00%`), `93.59%` top-5 overlap, `KL mean = 7.52e-3` | Reference is Crucible `FP32` CPU MoE | `4` prompts x `64` steps (`0/4` free-running greedy divergences); `B=64/256/1024` batch diff `0.000e0` |
| Tiered-KV parity (`4,096` tok dense vs `16 MiB/GPU` cap) | `max_logit_diff = 0.000e0`, `16/16` exact greedy | N/A | `86,598` page-pairs spilled to DDR5, `82,478` hydrated, `(0, 0)` leaked slabs |
| `16,914`-tok 3-needle + 6-distractor (`64 MiB/GPU` cap) | `144.69 tok/s`, `3/3` needles recalled, `0/6` distractors | N/A | Needles at `[2672, 8807, 14391]`; `336.4M` QSA blocks evicted, `308,500` spilled, `291,156` hydrated |
| `bwrap` workspace containment negative suite | `5/5` adversarial probes PASS | N/A | Blocks `/home/ian/.ssh`, external/host-loopback net, immutable test tamper (`EROFS`), symlink escape, and runaway child processes |

Hardware baseline note: earlier `3x` RTX 5090 benchmarks in this repo (`2,084-2,379 tok/s` prefill, `109-154 tok/s` decode) kept weights VRAM-resident across `96 GiB` GDDR7. `V21`-`V24` keep `0000:49:00.0` strictly at `0 MiB`, running on `64 GiB` across two RTX 5090s with DDR5-resident CPU MoE experts for the `106 GiB` GGUF.

Scope limits: live GPU prefill has been measured up to `16,914` tokens (the `262,144` native / `1,048,576`-scalable page directory is verified by unit tests beyond `16,914` tokens); on the V24 4-task hard suite, seeded `K = 3` CoW racing tied linear `c0` (`3/4` vs `3/4`) and did not solve the 2-bug `fieldsmith-mesh` canary within 6 candidate turns; `crucible-serve` is tested on loopback only.

## Security Boundaries Enforced in Code

- **Contained coding-agent execution (`forge/crucible-serve/src/sandbox_exec.rs`):** Every `cargo test` runs inside unprivileged `/usr/bin/bwrap --unshare-all --die-with-parent --clearenv` wrapped in a per-invocation `systemd-run --user --scope -p MemoryMax=16G -p TasksMax=256`. Host `$HOME`, `~/.ssh`, `~/.cargo/credentials*`, and host loopback ports are unreachable; `Cargo.toml`, `Cargo.lock`, `build.rs`, and `tests/` are mounted `--ro-bind`. Workspace reads/writes walk components via `fs::symlink_metadata` and open with `O_NOFOLLOW`.
- **`W^X` `WASIp2` turn orchestration and sandbox (`artifacts/agent-orchestrator.wasm`, `crucible/runtime/`):** `agent-orchestrator.wasm` (`0` net imports, `0` FS imports, `rwxp = 0`) parses XML tool calls and rejects `UntrustedExternal` mutating calls (`TaintEscalationDenied`) and immutable-path edits (`ImmutablePathDenied`) before host execution. `Wasip2Sandbox` enforces Wasmtime fuel metering (`OutOfFuel` trap in `< 1 ms`), `StoreLimits` linear-memory caps (`16 MiB`), and epoch deadlines.
- **HTTP server hardening (`crucible/runtime/src/mcp_server.rs`, `forge/crucible-serve/src/main.rs`):** Both servers bind to `127.0.0.1:18790` by default, refuse non-loopback binds without `--allow-non-loopback` plus an auth token, validate `Host`/`Origin` (`403`), cap headers at `16 KiB` (`431`) and request bodies at `2 MiB` (`413`), enforce `30 s` socket I/O timeouts, bound concurrent connections (`503`), and set strict `Content-Security-Policy` headers on `GET /share/<sha>`.
- **Egress isolation and experimental demo modules (`crucible/runtime/`):** `RemoteApiLimb` speaks plain `http://` only (`0` `libssl`, `0` `curl` shell-out), enforces single-use digest-bound Tier 4 tokens for `PrivateFinancial`, blocks `UntrustedExternal` egress non-overridably, and enforces a compiled banking-origin deny-list. `sigil.rs` and `studio_ui.rs` are secondary experimental demo modules verified by `verify-v20`.

## Verified Commands

The pure-Rust `crucible-runtime` binary links only `libgcc_s`, `libm`, and `libc` (`0` `libcuda`, `0` `libpython`, `0` `libssl`, `0` `rwxp` mappings). Every command below was executed and verified in `V24`:

```bash
# Run workspace unit tests (runtime, engine, serve, verify, host, bindgen, gb202, trajectories)
cargo test --workspace

# Validate Contract #4 trajectories emitted by V24 seeded CoW branch racing
cargo run --release -p crucible-trajectories --bin crucible-traj -- validate forge/trajectories/horizon4-v24-workspace-mux.jsonl

# Run V20 adversarial security verification (Ed25519, TrustedKeyStore, Wasm/decompression bombs, HTTP hardening, exact-body egress)
cargo run --release -p crucible-runtime -- verify-v20

# Run V18 email taint, digest-bound send, banking deny-list, and W^X WASIp2 statement parser verification
cargo run --release -p crucible-runtime -- verify-v18

# Inspect the resident multi-project context switcher CLI (DDR5 parking, NVMe cold wake, CoW sub-forking)
cargo run --release -p crucible-serve --bin crucible-mux -- --help

# Inspect the native in-process 125B coding agent CLI (no Node.js, no external HTTP harness)
cargo run --release -p crucible-serve --bin crucible-agent -- --help

# Inspect the local loopback GPU server flags (defaults to --bind 127.0.0.1:18790, --max-ctx 262144)
cargo run --release -p crucible-serve --bin crucible-serve -- --help
```

## Architecture and Verification Reports

Crucible is licensed under AGPL-3.0-or-later. Detailed architecture and numbered empirical verification logs live in:

- [VISION.md](VISION.md): hardware topology, anti-drift non-goals, four-tier consent ladder, and horizon roadmap
- [forge/verification/](forge/verification/): reproducible verification reports (`V1` through `V24`)
- [forge/verification/V24.md](forge/verification/V24.md): 4-project DDR5 context switching, cross-process NVMe cold wake, `WASIp2` `agent-orchestrator.wasm`, and seeded `K = 3` CoW branch racing report
- [forge/verification/V23.md](forge/verification/V23.md): `bwrap` containment probes, differential `VNNI` vs `FP32` quality, controlled `N = 3` `llama.cpp` comparison, and `16,914`-tok 3-needle tiered-KV parity report
