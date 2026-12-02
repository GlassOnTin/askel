# Crucible

Experimental Rust tensor runtime and `W^X` `WASIp2` sandbox built for single-owner Linux workstations (`AVX-512`, `sm_120` Blackwell GPUs, copy-on-write `36×SSM + 12×KV` state trees, and a local micro-app Studio).

![Crucible Local Studio Demo](artifacts/demo-microapp.gif)

*Captured from local `crucible-runtime serve` running the built-in CSV Budget Explorer template with on-device `W^X` `WASIp2` statement parsing.*

## Current Status and Honest Performance

Crucible is under active engineering (`V20`) and is not yet a drop-in daily-driver replacement for `llama-server` on cold prompts. Here is what has been measured and what still needs work:

| Subsystem | Measured in Crucible | Reference (`llama-server`) | Status |
| :--- | :--- | :--- | :--- |
| `W^X` `WASIp2` CSV/OFX statement parser | `19.9 µs` warm median with fuel/memory/epoch limits (`0` net/FS imports, `0` `rwxp` pages) | N/A | Working and verified (`V18`/`V20`) |
| `O(1)` CoW `36×SSM + 12×KV` GPU prefix fork | `2.05-2.68 µs` (`98.4%` hit on multi-turn `Read` tool loop) | Re-prefills hybrid SSM layers | Working and verified (`V18`) |
| Warm single-token `125B` `cuGraphExec` decode | `55-68 tok/s` on cached experts (`sm_120` SASS) | `109-154 tok/s` with MTP | Working on cached experts (`V17`) |
| Cold `2,220`-token prefill (`crucible-serve`) | `~152 s` (token-by-token GEMV) | `~1 s` (batched GEMM) | **Not daily-driver ready** (batched prefill is `V21`) |
| Early uncached USB4 eGPU decode | `2.4-4.0 tok/s` while cold experts warm | `109-154 tok/s` | **Not daily-driver ready** |
| `crucible-serve` context limit | `4,096` tokens | `16k+` tokens | **Limited** (`16k` context planned in `V21`) |
| Offline Studio micro-app synthesis | `3` fixed built-in templates (Budget, Workshop, Schedule) | Open-ended generation | Template-based unless attached to an HTTP LLM endpoint |

## Security Boundaries Enforced in Code

All security checks below are backed by adversarial negative tests in `crucible-runtime verify-v20` and `verify-v18`:

- Experimental Living Sigil `.png` capsules carry an Ed25519 signature (`ed25519-dalek`) verified against an explicit `TrustedKeyStore` allowlist. Untrusted keys fail with `UntrustedAuthor`, 1-byte tampering fails with `InvalidSignature`, and static pre-wake inspection returns per-check booleans (`integrity_hash_ok`, `signature_valid`, `author_trusted`, `binary_imports_allowed`, `csp_strict`, `resource_envelope_declared`) rather than a single blanket label.
- `Wasip2Sandbox` enforces Wasmtime fuel metering (`OutOfFuel` trap in `< 1 ms` on infinite-loop bombs), `StoreLimits` linear-memory caps (`16 MiB` limit rejecting `+32 MiB` `memory.grow` bombs), and background epoch deadlines. PNG `crCb` chunk inflation is hard-capped at `4 MiB` (`DecompressionLimitExceeded`).
- Both `crucible-runtime serve` and `crucible-serve` bind to `127.0.0.1:18790` by default and refuse non-loopback binds unless both `--allow-non-loopback` and `--auth-token` (or `CRUCIBLE_AUTH_TOKEN`) are supplied. Both servers enforce `Host` validation (`403`), `Origin` validation on mutating requests (`403`), a `2 MiB` pre-allocation request body cap (`413`), and strict HTTP `Content-Security-Policy` (`sandbox allow-scripts; default-src 'none'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'`) on `GET /share/<sha>`.
- `RemoteApiLimb` speaks pure `http://` only (zero `libssl`, zero `curl` shell-out; point `--upstream-url` at a local HTTP server or your own local TLS reverse proxy). Raw `PrivateFinancial` and `UntrustedExternal` branches are blocked from remote egress with `0` bytes sent unless overridden by a single-use Tier 4 token bound to exact `sha256(endpoint || "\0" || outbound_body)` (`UntrustedExternal` can never be overridden). A compiled banking-origin deny-list blocks banking domains at the bridge layer.

## Experimental Living Sigils

Crucible includes an experimental PNG container (`crucible/runtime/src/sigil.rs`) for offline local capsules. A minted `512 × 512` `.png` stores a zlib-compressed, Ed25519-signed capsule inside an ancillary `crCb` chunk alongside an optional `GF(2^8)` `RS(48,32)` visual hash ring in the outer geometric tiles. Lossy JPEG recompression strips the `crCb` capsule payload and leaves only the 32-byte content digest pointer (with active Reed-Solomon repair verified against 4 corrupted ring bytes after JPEG quality-75 decode).

## Verified Commands

The pure-Rust `crucible-runtime` binary links only `libgcc_s`, `libm`, and `libc` (`0` `libcuda`, `0` `libpython`, `0` `libssl`, `0` `rwxp` mappings). Every command below was executed and verified in `V20`:

```bash
# Run all workspace unit tests (crucible-runtime, crucible-engine, crucible-serve, host, bindgen, gb202, trajectories)
cargo test --workspace

# Run V20 adversarial security verification (Ed25519, TrustedKeyStore, Wasm/decompression bombs, HTTP hardening, exact-body egress)
cargo run --release -p crucible-runtime -- verify-v20

# Run V18 email taint, digest-bound send, banking deny-list, and W^X WASIp2 statement parser verification
cargo run --release -p crucible-runtime -- verify-v18

# Start local loopback Studio & MCP server on http://127.0.0.1:18790 (zero GPU required)
cargo run --release -p crucible-runtime -- serve --bind 127.0.0.1:18790

# Inspect GPU server flags (defaults to --bind 127.0.0.1:18790 matching host/bin/cclaude)
cargo run --release -p crucible-serve -- --help
```

## Architecture and Verification Reports

Crucible is licensed under AGPL-3.0-or-later. Detailed architecture and numbered empirical verification logs live in:

- [VISION.md](VISION.md): hardware topology, four-tier consent ladder, and horizon roadmap
- [forge/verification/](forge/verification/): reproducible verification reports (`V1` through `V20`)
- [forge/verification/V20.md](forge/verification/V20.md): red-team security hardening and `crucible-engine` consolidation report
