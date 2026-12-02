# Crucible

Ask for a small private tool in plain language, run it offline on your own data, and share it as a single image or link.

![Crucible Disposable Micro-App Demo](artifacts/demo-microapp.gif)

## Why Crucible Exists

People already have a shared language for intent: plain English. What has been missing is a universal, permission-checked language for small executable actions that you can actually trust with personal files.

Crucible pairs plain-language intent (a human-readable Canonical Replay Ledger) with hardware `W^X` `WASIp2` modules for computation and single-file HTML for the interface. When you need a quick budget explorer for a bank CSV, a workshop torque calculator, or a visual schedule scratchpad, you describe what you want in Crucible Studio, drop in your local file, tweak the result in seconds, and keep or discard the tool when you are done.

When a tool turns out useful enough to share, Crucible mints it into a **Living Sigil** (a `512 × 512` geometric `.png` file, like [artifacts/sample-sigil.png](artifacts/sample-sigil.png)). Inside that image live two layers:

- A lossless `crCb` PNG chunk carrying the signed Capability Capsule (plain-language intent, compute budget, standalone CSP-locked HTML, and optional `WASIp2` binary) so dragging the PNG into Crucible wakes the tool offline with zero server.
- A Reed-Solomon `RS(48,32)` visual hash ring woven directly into the outer geometric tiles so the content digest survives lossy JPEG compression or messaging apps that strip metadata.

Before a single WebAssembly or HTML instruction runs, Crucible opens an interactive **Pre-Wake Sigil Inspection Tree** that statically inspects the embedded binary's actual WASI imports, compute limits, PNG chunks, and Content Security Policy. If a Sigil claims `network: "none"` while hiding a socket import, Crucible flags it red and refuses to wake it. For friends who do not have Crucible installed yet, every minted Sigil also comes with a plain browser link and standard QR code that opens the zero-network `.html` tool directly in any browser.

## Start on Whatever Hardware You Have

You do not need a multi-GPU workstation to try Crucible. The pure-Rust `crucible-runtime` binary has zero CUDA, zero Python, and zero OpenSSL runtime dependencies.

| Setup | Best For | Quickstart |
| :--- | :--- | :--- |
| **No-GPU Laptop + Remote API Key** | Trying Crucible Studio right away while keeping private CSVs strictly on-device | `cargo run --release -p crucible-runtime -- serve --bind 127.0.0.1:18790 --upstream-url https://api.openai.com --upstream-format openai --upstream-model gpt-4o-mini --upstream-api-key-env OPENAI_API_KEY` |
| **CPU-Only Local Laptop** | 100% offline Studio with built-in micro-app synthesis and `W^X` `WASIp2` execution | `cargo run --release -p crucible-runtime -- serve --bind 127.0.0.1:18790` then open `http://127.0.0.1:18790` |
| **One-Click Docker / Cloud Deploy** | Spinning up a self-hosted container locally or on Fly.io / Railway | `docker compose up` (or deploy with [Dockerfile](Dockerfile), [host/deploy/fly.toml](host/deploy/fly.toml), or [host/deploy/railway.json](host/deploy/railway.json)) |
| **Multi-GPU Workstation (`125B` `sm_120`)** | Running local `125B` hybrid SSM+MoE inference on Blackwell GPUs with `O(1)` CoW prefix caching | `cargo run --release -p crucible-serve -- --bind 127.0.0.1:18791 --gpus 0,1 --max-ctx 4096` (or container template [Dockerfile.gpu](Dockerfile.gpu)) |

## Safety and Everyday Life

Most people do not want an AI agent anywhere near their banking login or raw financial records. Crucible enforces those boundaries in compiled code rather than polite prompt instructions.

Your regular Linux browser stays separate for authenticated banking and hardware 2FA sessions. A compiled, non-overridable banking-origin deny-list blocks payment and banking domains at the bridge layer, even if a higher-tier approval token is present.

Exported bank CSV or OFX statements never leave your machine. When you use Crucible with a remote API key, the local privacy egress guard blocks any branch marked with private financial data (`PrivateFinancial`) or untrusted external text (`UntrustedExternal`) with zero bytes sent over the wire. During micro-app synthesis on a local CSV, only the sanitized column names (such as `date`, `description`, `category`, `amount`) go upstream while the actual rows stay on-device inside a zero-network, zero-filesystem `W^X` `WASIp2` sandbox (`14.4 µs` median parse time).

Untrusted external text, such as incoming email bodies, automatically taints its copy-on-write state branch. Prompt injections inside a tainted branch can draft text in isolation, but structural taint checks block them from sending email, invoking standing-policy bridges, or promoting state. Rolling back to the clean parent branch restores an untainted session in microseconds.

## Under the Hood and Empirical Proof

Crucible is licensed under AGPL-3.0-or-later and built in Rust from the bare-metal GPU queues up to the Studio front door. Every capability is backed by a numbered, reproducible verification report before it graduates into daily use:

- Architecture, hardware topology, four-tier consent ladder, and horizon roadmap: [VISION.md](VISION.md)
- Reproducible verification reports (`V1` through `V19`): [forge/verification/](forge/verification/)
- Latest front-door and Living Sigil verification report: [forge/verification/V19.md](forge/verification/V19.md)
- Live sample Living Sigil you can inspect or drag into Studio: [artifacts/sample-sigil.png](artifacts/sample-sigil.png)

To run the pure-Rust front-door verification suite locally (Living Sigil roundtrip, lossy JPEG quality-75 Reed-Solomon recovery, malicious socket-import `ManifestMismatch` rejection, remote privacy egress guard, live Studio HTTP endpoints, and `/proc/self/maps` `W^X` check):

```bash
cargo run --release -p crucible-runtime -- verify-v19
```
