# Crucible

Experimental Rust resident tensor runtime and `W^X` `WASIp2` sandbox built for single-owner Linux workstations (`AVX-512 VNNI`, `sm_120` Blackwell GPUs, copy-on-write `36×SSM + 12×KV` state trees, and an in-process coding loop).

Crucible is not a `llama-server` or `ollama` clone meant to sit behind external Node.js chat wrappers. The goal is one resident process where the model's `36×SSM + 12×KV` state tree, `sm_120` execution, workspace tools, and `W^X` `WASIp2` micro-sandboxes share the same inner loop.

## Current Status and Empirical Performance (`V22`)

Measured on `125B` `Qwen3.8-Flash-Next` (`UD-Q4_K_XL-MTP`) across two RTX 5090 GPUs (`0000:01:00.0` PCIe Gen 5 x16 + `0000:19:00.0` USB4/TB5 eGPU; `0000:49:00.0` untouched at `0 MiB`) with CPU-spilled MoE experts on a Ryzen 9 9950X (`16` physical cores). Comparator is `llama-completion -ngl 99 -ot "\.ffn_.*_exps\.=CPU"` on the same two GPUs:

| Subsystem | Crucible `V18` | Crucible `V21` | Crucible `V22` | Reference (`llama-completion`) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Cold `2,239`-tok prefill | `152.0 s` (`14.6 tok/s`) | `45.51 s` (`49.19 tok/s`) | `15.91 s` (`140.70 tok/s`, `9.64×` vs V18) | `16.43 s` (`136.26 tok/s`) | `AVX-512 VNNI` MoE (`Q4_K`/`Q5_K`/`Q5_1`/`Q8_0`) + `B=1024` batched SSM/FullAttn |
| USB4 eGPU decode (`01:00` + `19:00`) | `2.38-3.99 tok/s` | `12.66 -> 14.44 tok/s` | `23.32 tok/s` cold -> `27.08 tok/s` warm (`K=2` `MTP`, `72-88%` accept) | `22.37 tok/s` | 8-warp Flash-Decode + overlapped `K=2` VNNI MoE; `24.80-31.99 tok/s` in agent turns |
| Greedy decode parity (`16` tok) | `16/16` | `16/16` | `16/16` exact tokens on both Prompts 1 and 2 (`text_eq=true`) | Reference | Batched vs sequential exact greedy argmax (`16` and `128` tok); `mean_abs_diff = 9.88e-2` under INT8 VNNI rounding |
| Live long-context + Tiered KV | `4,096` dense slab | `4,470` tok (`8.88M` QSA evicted, `0` DDR5 spill) | `16,770` tok (`142.96 tok/s`), `327.3M` QSA blocks evicted, `255,382` spilled to DDR5, `238,326` hydrated | Dense KV / hybrid cache | `64 MiB/GPU` KV cap; exact recall of both planted needles (`4829.6 kPa` @ ~1860, `9174.2 MHz` @ ~14959), `0` NaN/Inf, `0` leaks |
| `O(1)` CoW `36×SSM + 12×KV` branch & rollback | `2.05-2.68 µs` fork | `5.31 µs` rollback (`0.0e0`) | `17.25 µs` fork + rollback (`max_abs_diff = 0.0e0` across `248,320` logits, `0` leaked slabs) | Re-prefills hybrid SSM layers | Verified in `crucible-v22-verify` |
| Native `crucible-agent` autonomous fix | External CLI wrapper | 1-file Hertz (`2/4 -> 4/4`, 4 turns) | 4-file RF crate (`3/6 -> 6/6`, 11 turns, `51.9 s`, `90.0%` MTP accept, model-authored summary) | External harness required | Prompt names zero files, zero bug-hint comments; uses `list_files`, `grep_files`, `read_file`, `edit_file`, `run_cargo_test` |
| Live `crucible-serve` loopback GPU smoke | Unit tests only | Unit tests only | `/healthz` `200` (`4.8 s`), `Host`/`Origin` `403`, 2-turn `/v1/messages` + `/slots` CoW hit, `SIGTERM` clean | N/A | `0000:49:00.0` at `0 MiB` throughout; `0 MiB` on all 3 GPUs on exit |
| `W^X` `WASIp2` CSV/OFX statement parser | `19.9 µs` warm (`verify-v18`) | `850 µs` cold | `835 µs` cold inside `crucible-v22-verify` (`0` net/FS imports, `0` `rwxp` pages) | N/A | Fuel, `16 MiB` memory, and epoch limits enforced |

Scope limits: live GPU prefill has been measured up to `16,770` tokens (the `262,144` native / `1,048,576`-scalable page directory is verified by unit tests beyond `16,770` tokens), `0000:49:00.0` is kept at `0 MiB`, and `crucible-serve` is tested on loopback only.

## Security Boundaries Enforced in Code

All security checks below are backed by adversarial negative tests in `crucible-runtime verify-v20` and `verify-v18`, and `Host`/`Origin` rejection is also exercised live against the GPU server in `crucible-v22-verify`:

- Experimental Living Sigil `.png` capsules carry an Ed25519 signature (`ed25519-dalek`) verified against an explicit `TrustedKeyStore` allowlist. Untrusted keys fail with `UntrustedAuthor`, 1-byte tampering fails with `InvalidSignature`, and static pre-wake inspection returns per-check booleans (`integrity_hash_ok`, `signature_valid`, `author_trusted`, `binary_imports_allowed`, `csp_strict`, `resource_envelope_declared`) rather than a single blanket label.
- `Wasip2Sandbox` enforces Wasmtime fuel metering (`OutOfFuel` trap in `< 1 ms` on infinite-loop bombs), `StoreLimits` linear-memory caps (`16 MiB` limit rejecting `+32 MiB` `memory.grow` bombs), and background epoch deadlines. PNG `crCb` chunk inflation is hard-capped at `4 MiB` (`DecompressionLimitExceeded`).
- Both `crucible-runtime serve` and `crucible-serve` bind to `127.0.0.1:18790` by default and refuse non-loopback binds unless both `--allow-non-loopback` and `--auth-token` (or `CRUCIBLE_AUTH_TOKEN`) are supplied. Both servers enforce `Host` validation (`403`), `Origin` validation on mutating requests (`403`), a `2 MiB` pre-allocation request body cap (`413`), and strict HTTP `Content-Security-Policy` (`sandbox allow-scripts; default-src 'none'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'`) on `GET /share/<sha>`.
- `RemoteApiLimb` speaks pure `http://` only (zero `libssl`, zero `curl` shell-out; point `--upstream-url` at a local HTTP server or your own local TLS reverse proxy). Raw `PrivateFinancial` and `UntrustedExternal` branches are blocked from remote egress with `0` bytes sent unless overridden by a single-use Tier 4 token bound to exact `sha256(endpoint || "\0" || outbound_body)` (`UntrustedExternal` can never be overridden). A compiled banking-origin deny-list blocks banking domains at the bridge layer.

## Verified Commands

The pure-Rust `crucible-runtime` binary links only `libgcc_s`, `libm`, and `libc` (`0` `libcuda`, `0` `libpython`, `0` `libssl`, `0` `rwxp` mappings). Every command below was executed and verified in `V22`:

```bash
# Run all workspace unit tests (crucible-runtime, crucible-engine, crucible-serve, host, bindgen, gb202, trajectories)
cargo test --workspace

# Validate the Contract #4 preference trajectory emitted by native multi-file crucible-agent
cargo run --release -p crucible-trajectories --bin crucible-traj -- validate forge/trajectories/horizon4-v22-multifile-agent.jsonl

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
- [forge/verification/](forge/verification/): reproducible verification reports (`V1` through `V22`)
- [forge/verification/V22.md](forge/verification/V22.md): AVX-512 VNNI MoE, `16,770`-tok live DDR5 KV spill/hydrate, 4-file native `crucible-agent`, and live `crucible-serve` GPU smoke report
