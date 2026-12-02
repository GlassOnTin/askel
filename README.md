# Crucible

Crucible is an AGPL-3.0 Rust resident tensor runtime, multi-project workspace switcher (`crucible-mux`), unprivileged `bwrap` coding sandbox, and `W^X` `WASIp2` turn microkernel for Linux workstations and laptops.

Instead of running an external chat wrapper that re-prefills tens of thousands of tokens every time you switch repositories or retry a failed edit, Crucible keeps the model's `36xSSM + 12xKV` state tree, workspace snapshots, `bwrap` test containment, and `WASIp2` policy checks inside one resident process.

- **Sub-second multi-project switching:** Park inactive repositories from GPU or CPU memory to DDR5 (`0` active GPU slabs when parked) and wake a `12,673`-token repo back in `514 ms` (`172.6x` faster than `88.7 s` cold prefill) with `0.000e0` max diff across `248,320` logits.
- **Cross-process NVMe cold wake:** Persist a workspace and its Canonical Replay Ledger into a SHA-256-verified binary snapshot (`CRUCV24\0` / `CRUCCPU\0`) and wake it in a new process in `67 ms` (CPU `0.5B`) or `1.56 s` (Dual-RTX-5090 `125B`) with `0.000e0` logit parity.
- **Zero-GPU laptop mode (`--backend cpu`):** Clone, build, and run `crucible-mux --backend cpu` on any Linux laptop with a `Q8_0` GGUF (`0 MiB` GPU VRAM, zero `libcuda.so` calls).
- **Airtight unprivileged containment:** Every agent `cargo test` runs inside `/usr/bin/bwrap --unshare-all --die-with-parent --clearenv` + `systemd-run --user --scope -p MemoryMax=16G -p TasksMax=256`, mounting `Cargo.toml`, `Cargo.lock`, `build.rs`, and `tests/` read-only (`--ro-bind`) with zero `$HOME` or network access.
- **`11 us` `W^X` `WASIp2` turn orchestration:** Every assistant turn is parsed and policy-checked inside `artifacts/agent-orchestrator.wasm` (`0` net imports, `0` filesystem imports, `/proc/self/maps rwxp = 0`) before touching the host filesystem.

## Architecture (`llm.asm` Microkernel Split)

```text
+-----------------------------------------------------------------------------+
|  Layer 2: Contained Agency & Policy (W^X WASIp2 + Unprivileged bwrap)       |
|                                                                             |
|  artifacts/agent-orchestrator.wasm  (0 net, 0 FS, rwxp=0, ~11 us warm)      |
|    -> Parses XML tool calls, enforces UntrustedExternal & immutable paths   |
|  sandbox_exec.rs  (bwrap --unshare-all + --ro-bind tests/ + O_NOFOLLOW)     |
|    -> Runs offline cargo test with zero $HOME, zero net, 0 child survivors  |
|  workspace_mux.rs / cpu_mux.rs  (crucible-mux CLI)                          |
|    -> open | switch | fork | diff | promote | rollback | save | wake | quit |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
|  Layer 1: Resident Tensor & State-Tree Floor (Pure Rust + Optional sm_120)  |
|                                                                             |
|  CowStateApi: O(1) refcounted 36xSSM + 12xKV forks (~24-81 us)              |
|    -> DDR5 Hybrid State Parking (0 GPU slabs held while parked)             |
|    -> Tamper-Evident NVMe Snapshots (model_sha256 + ledger_sha256 + payload)|
|    -> Dual Backends: --backend cpu (pure Rust Q8_0) | --backend gpu (sm_120)|
+-----------------------------------------------------------------------------+
```

## 60-Second Linux Laptop Quickstart (`--backend cpu`, Zero NVIDIA GPU)

Prerequisites: Linux with Rust (`cargo`), `bubblewrap` (`/usr/bin/bwrap`), and any `Qwen2.5` `Q8_0` GGUF file (for example `qwen2.5-0.5b-instruct-q8_0.gguf`, `645 MiB`).

```bash
# 1. Build the workspace (pure-Rust crucible-runtime links only libgcc_s, libm, libc)
cargo build --release --workspace

# 2. Run workspace unit tests (includes 5/5 bwrap containment probes, diff/promote/rollback, NVMe snapshots)
cargo test --workspace

# 3. Launch crucible-mux on CPU only (0 MiB GPU VRAM, zero CUDA calls)
export CRUCIBLE_MODEL=/path/to/qwen2.5-0.5b-instruct-q8_0.gguf
CUDA_VISIBLE_DEVICES="" ./target/release/crucible-mux --backend cpu --auto-save /tmp/crucible-session
```

Inside the interactive `crucible-mux[cpu]>` prompt (or via `--script <file>`):

```text
open ws/repo-a /path/to/repo-a
open ws/repo-b /path/to/repo-b
open ws/inbox  /path/to/inbox --taint untrusted
list
switch ws/repo-a
fork ws/repo-a fix-bug
diff
rollback
promote ws/repo-a@fix-bug
quit
```

Quitting with `--auto-save /tmp/crucible-session` persists every open workspace and its Canonical Replay Ledger to NVMe; re-running the same command auto-loads them in milliseconds.

## Multi-GPU Workstation Mode (`--backend gpu`)

On NVIDIA Blackwell (`sm_120`) workstations with a compiled `target/qwen4_sm120.cubin` and a `Qwen3.8-Flash-Next` GGUF (`106 GiB`), pass `--model` (or `CRUCIBLE_MODEL`):

```bash
export CRUCIBLE_MODEL=/path/to/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf

# Resident multi-project switcher across GPUs 0,1 (DDR5 parking + NVMe cold wake)
./target/release/crucible-mux --backend gpu --auto-save /tmp/crucible-gpu-session

# Native in-process coding agent (test-first + grep_files + ranged read_file + bwrap + WASIp2)
./target/release/crucible-agent --workspace /path/to/crate --task "Fix failing tests"

# Local loopback HTTP server (127.0.0.1:18790, Host/Origin 403, 16 KiB header 431, 2 MiB body 413)
./target/release/crucible-serve --bind 127.0.0.1:18790
```

## Measured Empirical Results (`V23` / `V24` / `V25`)

### Product RC, Zero-GPU CPU Mode & 2-Bug `fieldsmith-mesh` Canary (`V25`, `run_id=1796247464`)

| Measurement | Observed Result (`crucible-v25-verify`) | Notes |
| :--- | :--- | :--- |
| Zero-GPU CPU laptop switch (`qwen2.5-0.5b` `Q8_0`, `CUDA_VISIBLE_DEVICES=""`) | `33.61 ms` (`park=2.41 ms`, `wake=31.17 ms`) vs `12,536.0 ms` prefill (`373.0x`) | `0 MiB` VRAM on all GPUs; `0.000e0` logit diff; `UntrustedExternal` blocked in Wasm & `promote` |
| Zero-GPU CPU cross-process NVMe cold wake (`13.19 MiB`) | `66.81 ms` wake in child process; `0.000e0` diff across `151,936` logits | 1-byte payload flip rejected (`SnapshotStaleOrCorrupt`); live CLI `--auto-save` restored `3/3` workspaces |
| Rebuilt `W^X` `WASIp2` orchestrator (`artifacts/agent-orchestrator.wasm`) | `102,120 B`, `0` net imports, `0` FS imports, `rwxp = 0`, `11.3 us` warm median (`50` runs) | `5/5` policy probes PASS (taint, immutable paths, path traversal, ranged `read_file`); `118.6 us` live median across `81` turns |
| 2-bug `7,937`-LOC `fieldsmith-mesh` canary + `3` multi-bug crates (`bwrap` + `WASIp2`) | Linear `c0`: `4/4` \| Seeded CoW `K=3` race: `4/4` (`12/12` held-out PASS) | Ranged `read_file` + test-first cut `fieldsmith-mesh` parent context from `18,267` -> `8,973` tok (`-50.9%`); seeded `c1` solved both `quality.rs` & `export.rs` bugs in `3` turns (`26.8 s`) vs greedy `c0`'s `12` turns (`93.2 s`); `12` CoW forks in `289.7 us`, `35,834` prefill tokens saved, `(0, 0)` leaked slabs |

### Multi-Project GPU Context Switching & Controlled `llama.cpp` Baseline (`V23` / `V24`)

Measured on `125B` `Qwen3.8-Flash-Next` (`106 GiB` GGUF) across two RTX 5090 GPUs (`0000:01:00.0` PCIe Gen 5 x16 + `0000:19:00.0` USB4/TB5 eGPU; `0000:49:00.0` untouched at `0 MiB`) with `16`-thread AVX-512 VNNI CPU MoE (`MemoryMax=16G`). Controlled comparator is pinned `llama-completion` (`87a068c00`) with matched `-ngl 99 -ot "\.ffn_.*_exps\.=CPU" -t 16 -tb 16 -b 2048 -ub 1024 -fa on --temp 0 --seed 1 --no-warmup -no-cnv`:

| Measurement | Crucible | Comparator / Reference | Notes |
| :--- | :--- | :--- | :--- |
| 4-project GPU DDR5 switch (`12,673`-tok `ws/fieldsmith`, `V24`) | `513.6 ms` (`172.6x` vs `88,652.6 ms` prefill) | Cold re-prefill (`88.7 s`) | `active_gpu_ws=1` (`0` GPU slabs when parked); `0.000e0` diff across `248,320` logits |
| Cross-process GPU NVMe cold wake (`421.31 MiB`, `V24`) | `1,560.8 ms` (`56.8x` vs cold prefill) | Cold re-prefill (`88.7 s`) | Exact `248,320`-logit SHA-256 match across processes; tamper & stale-ledger fallback PASS |
| `2,239`-tok prefill (`N=3` median `[min..max]`, `V23`) | `156.33 [140.89..159.85] tok/s` | `185.05 [184.83..186.05] tok/s` (`llama-completion`) | `llama-completion` is faster on apples-to-apples prefill under matched flags |
| `K=1` decode (`N=3` median `[min..max]`, `V23`) | `19.54 [15.46..19.62] tok/s` | `21.83 [21.30..21.93] tok/s` (`llama-completion`) | `llama-completion` is faster on matched `K=1` non-speculative decode |
| `K=2` MTP speculative decode (cold / warm, `V23`) | `27.52` / `29.83 tok/s` | Not enabled in comparator | `72.2%` cold / `88.2%` warm MTP acceptance; feature-asymmetric vs `K=1` |
| Differential `VNNI-on` vs `VNNI-off` (`FP32` CPU MoE, `V23`) | `0/256` top-1 flips (`0.00%`), `93.59%` top-5 overlap, `KL=7.52e-3` | Crucible `FP32` CPU MoE | `4` prompts x `64` steps; `B=64/256/1024` batch diff `0.000e0` |
| `16,914`-tok 3-needle + 6-distractor (`64 MiB/GPU` cap, `V23`) | `144.69 tok/s`, `3/3` needles recalled, `0/6` distractors | Dense-vs-spill `4,096` tok: `0.000e0` diff | `336.4M` QSA blocks evicted, `308,500` spilled, `291,156` hydrated |
| `bwrap` workspace containment negative suite (`V23`) | `5/5` adversarial probes PASS | N/A | Blocks `$HOME/.ssh`, external/host-loopback net, immutable test tamper (`EROFS`), symlinks, runaway children |

Scope limits: `--backend cpu` currently supports `Qwen2.5` `Q8_0` GGUFs (not `Q4_K`/`Q5_K`); live GPU prefill has been measured up to `16,914` tokens (the `262,144` native / `1,048,576`-scalable page directory is verified by unit tests beyond `16,914` tokens); on the V25 4-task suite, seeded `K=3` CoW racing matched linear `c0` at `4/4` (solving the 2-bug `fieldsmith-mesh` canary in `3` turns vs `12` turns); `crucible-serve` is verified on `127.0.0.1` loopback only.

## Verified Commands

The pure-Rust `crucible-runtime` binary links only `libgcc_s`, `libm`, and `libc` (`0` `libcuda`, `0` `libpython`, `0` `libssl`, `0` `rwxp` mappings). Every command below was executed and verified in `V25`:

```bash
# Run workspace unit tests (runtime, engine, serve, verify, host, bindgen, gb202, trajectories)
cargo test --workspace

# Validate Contract #4 trajectories emitted by V25 4-task CoW racing (including 2-bug fieldsmith-mesh)
cargo run --release -p crucible-trajectories --bin crucible-traj -- validate forge/trajectories/horizon4-v25-product-rc.jsonl

# Run V20 adversarial security verification (Ed25519, TrustedKeyStore, Wasm/decompression bombs, HTTP hardening, exact-body egress)
cargo run --release -p crucible-runtime -- verify-v20

# Run V18 email taint, digest-bound send, banking deny-list, and W^X WASIp2 statement parser verification
cargo run --release -p crucible-runtime -- verify-v18

# Inspect the resident multi-project context switcher CLI (--backend auto|cpu|gpu, --auto-save, diff/promote/rollback)
cargo run --release -p crucible-serve --bin crucible-mux -- --help

# Inspect the native in-process coding agent CLI
cargo run --release -p crucible-serve --bin crucible-agent -- --help

# Inspect the local loopback HTTP server flags
cargo run --release -p crucible-serve --bin crucible-serve -- --help
```

## License, Architecture & Verification Reports

Crucible is licensed under AGPL-3.0-or-later. Detailed architecture and reproducible verification logs live in:

- [VISION.md](VISION.md): hardware topology, anti-drift non-goals, four-tier consent ladder, and horizon roadmap
- [forge/verification/](forge/verification/): reproducible verification reports (`V1` through `V25`)
- [forge/verification/V25.md](forge/verification/V25.md): zero-GPU `--backend cpu` laptop mode, scripted GPU `crucible-mux`, rebuilt `WASIp2` orchestrator, and 2-bug `fieldsmith-mesh` canary solution report
- [forge/verification/V24.md](forge/verification/V24.md): 4-project DDR5 context switching (`514 ms`) and cross-process NVMe cold wake (`1.56 s`) report
- [forge/verification/V23.md](forge/verification/V23.md): `bwrap` containment probes, differential `VNNI` vs `FP32` quality, and controlled `N=3` `llama.cpp` comparison
