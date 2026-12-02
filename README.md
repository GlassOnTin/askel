# Crucible

Experimental Rust resident tensor runtime and `W^X` `WASIp2` sandbox built for single-owner Linux workstations (`AVX-512`, `sm_120` Blackwell GPUs, copy-on-write `36×SSM + 12×KV` state trees, and an in-process coding loop).

Crucible is not a `llama-server` or `ollama` clone meant to sit behind external Node.js chat wrappers. The goal is one resident process where the model's `36×SSM + 12×KV` state tree, `sm_120` execution, workspace tools, and `W^X` `WASIp2` micro-sandboxes share the same inner loop.

## Current Status and Honest Performance (`V21`)

Measured on `125B` `Qwen3.8-Flash-Next` (`UD-Q4_K_XL-MTP`) across two RTX 5090 GPUs (`0000:01:00.0` PCIe Gen 5 ×16 + `0000:19:00.0` USB4/TB5 eGPU; `0000:49:00.0` untouched at `0 MiB`) with CPU-spilled MoE experts on a Ryzen 9 9950X. Comparator is `llama-completion -ngl 99 -ot "\.ffn_.*_exps\.=CPU"` on the same two GPUs:

| Subsystem | Crucible `V18` | Crucible `V21` | Reference (`llama-completion`) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Cold `2,239`-tok prefill | `152.0 s` (`14.6 tok/s`, token-by-token GEMV) | `45.51 s` (`49.19 tok/s`, `3.37×`, `B=256` batched GEMM + grouped CPU MoE) | `16.24 s` (`137.86 tok/s`) | Still `2.8×` slower than `llama-completion` on cold DDR5 MoE prefill |
| USB4 eGPU decode (`01:00` + `19:00`) | `2.38-3.99 tok/s` (USB4 sync promotion stalls) | `12.66 tok/s` cold -> `14.44 tok/s` warm -> `15.28-17.38 tok/s` in agent turns (`K=2` `MTP`, `72-94%` accept) | `22.38 tok/s` | `5.3×` faster cold decode than `V18`; still trails `llama-completion` on CPU-spilled MoE |
| Batched vs sequential parity & greedy decode | Sequential only | `max_abs_diff = 5.233e-4` (`128` tok); `16/16` exact greedy tokens on both standard prompts | Reference | Deterministic `f64` worker reduction in `MoeThreadPool` |
| Paged `FP16` KV + live `QSA` Top-2048 eviction | Fixed `4,096`-tok dense slab | `262,144` native / `1,048,576`-scalable page directory (`24 KiB/tok` + `108 MiB` SSM); live `4,470`-tok prompt evicted `8,879,160` QSA blocks with exact `"7391.4 MPa"` needle recall | Dense KV / hybrid cache | `1M`-token math verified in unit tests; live `> 4,470`-tok prefill not yet run |
| `O(1)` CoW `36×SSM + 12×KV` branch & rollback | `2.05-2.68 µs` prefix fork | `5.31 µs` speculative fork + rollback (`max_abs_diff = 0.0e0` across `248,320` logits, `0` leaked slabs) | Re-prefills hybrid SSM layers | Verified in `crucible-v21-verify` |
| Native `crucible-agent` 2-bug Rust fix | External CLI wrapper | `2/4` FAIL -> `4/4` PASS in `4` turns (`58.8 s`, `0` Node.js, `0` HTTP, validated Contract #4 trajectory) | External harness required | Fixed 2 Hertzian contact bugs autonomously |
| `W^X` `WASIp2` CSV/OFX statement parser | `19.9 µs` warm (`verify-v18`) | `850 µs` cold inside `crucible-v21-verify` (`0` net/FS imports, `0` `rwxp` pages) | N/A | Fuel, `16 MiB` memory, and epoch limits enforced |

## Security Boundaries Enforced in Code

All security checks below are backed by adversarial negative tests in `crucible-runtime verify-v20` and `verify-v18`:

- Experimental Living Sigil `.png` capsules carry an Ed25519 signature (`ed25519-dalek`) verified against an explicit `TrustedKeyStore` allowlist. Untrusted keys fail with `UntrustedAuthor`, 1-byte tampering fails with `InvalidSignature`, and static pre-wake inspection returns per-check booleans (`integrity_hash_ok`, `signature_valid`, `author_trusted`, `binary_imports_allowed`, `csp_strict`, `resource_envelope_declared`) rather than a single blanket label.
- `Wasip2Sandbox` enforces Wasmtime fuel metering (`OutOfFuel` trap in `< 1 ms` on infinite-loop bombs), `StoreLimits` linear-memory caps (`16 MiB` limit rejecting `+32 MiB` `memory.grow` bombs), and background epoch deadlines. PNG `crCb` chunk inflation is hard-capped at `4 MiB` (`DecompressionLimitExceeded`).
- Both `crucible-runtime serve` and `crucible-serve` bind to `127.0.0.1:18790` by default and refuse non-loopback binds unless both `--allow-non-loopback` and `--auth-token` (or `CRUCIBLE_AUTH_TOKEN`) are supplied. Both servers enforce `Host` validation (`403`), `Origin` validation on mutating requests (`403`), a `2 MiB` pre-allocation request body cap (`413`), and strict HTTP `Content-Security-Policy` (`sandbox allow-scripts; default-src 'none'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'`) on `GET /share/<sha>`.
- `RemoteApiLimb` speaks pure `http://` only (zero `libssl`, zero `curl` shell-out; point `--upstream-url` at a local HTTP server or your own local TLS reverse proxy). Raw `PrivateFinancial` and `UntrustedExternal` branches are blocked from remote egress with `0` bytes sent unless overridden by a single-use Tier 4 token bound to exact `sha256(endpoint || "\0" || outbound_body)` (`UntrustedExternal` can never be overridden). A compiled banking-origin deny-list blocks banking domains at the bridge layer.

## Verified Commands

The pure-Rust `crucible-runtime` binary links only `libgcc_s`, `libm`, and `libc` (`0` `libcuda`, `0` `libpython`, `0` `libssl`, `0` `rwxp` mappings). Every command below was executed and verified in `V21`:

```bash
# Run all workspace unit tests (crucible-runtime, crucible-engine, crucible-serve, host, bindgen, gb202, trajectories)
cargo test --workspace

# Validate the Contract #4 preference trajectory emitted by native crucible-agent
cargo run --release -p crucible-trajectories --bin crucible-traj -- validate forge/trajectories/horizon4-v21-native-agent.jsonl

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
- [forge/verification/](forge/verification/): reproducible verification reports (`V1` through `V21`)
- [forge/verification/V21.md](forge/verification/V21.md): batched prefill, paged `262k`/`1M` KV + live `QSA` eviction, `K=2` `MTP`, and native `crucible-agent` report
