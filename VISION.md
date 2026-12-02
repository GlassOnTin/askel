# Vision: From OS-Hosted Inference to a Resident Tensor Substrate

## Thesis

Conventional AI stacks invert the economics of local compute. A language or world model holds tens of gigabytes of active weights and recurrent/KV state, yet POSIX treats it as a transient guest process behind Python interpreters, C++ wrappers, opaque driver daemons, and stateless HTTP chat loops. Meanwhile, agent tooling spawns heavyweight Node.js harnesses, shells, and containers for work that needs microseconds of sandboxed compute.

Crucible builds a **resident, sovereign tensor substrate** for single-owner heterogeneous workstations (licensed AGPL-3.0-or-later). Inspired by `llm.asm`'s minimal-floor ethos, the architecture draws a sharp microkernel boundary between silicon and agency:

1. **Minimal Native Silicon Floor (irreducible hardware layer):** Only the four primitives that require direct hardware access live in native Rust, SIMD, and GPU kernels:
   - Direct accelerator and SIMD tensor execution (quantized GEMM/MoE, attention, recurrent scans, speculative draft/verify).
   - Content-addressed, copy-on-write (`O(1)`) hybrid state trees covering both attention KV pages and recurrent SSM hidden states, tiered across VRAM, host hugepages, and NVMe.
   - Token-level constrained decoding (grammar/PDA masks applied directly to logits).
   - A `W^X` `WASIp2` micro-sandbox host enforcing fuel, memory, taint provenance, and capability boundaries.
2. **Everything Above the Floor in KV+SSM State and `W^X` `WASIp2`:** Agent loops, workspace tools, parsers, protocol adapters, and domain workflows live as persistent KV+SSM state trees paired with ephemeral `WASIp2` components calling into the native floor, rather than growing a fat native monolith or delegating agency to external harnesses.

To avoid stalling real engineering in the blank-slate OS trap, **thin Linux remains the permanent supervisor for boring hardware housekeeping** (UEFI boot, IOMMU isolation, USB4/Thunderbolt tunnel enumeration, NVMe Host Memory Buffers, networking, USB passthrough, and PCIe Function-Level Reset). External coding harnesses (`agy`, Git, `MCP`) serve strictly as **temporary day-1 bootstrappers** to build, fault-inject, and benchmark Crucible until Crucible's own native resident loop self-hosts. Because the bare-metal core compiles as a self-contained `no_std` image, the same substrate runs supervised alongside a Linux workstation today and can boot standalone from UEFI on dedicated headless compute nodes later.

Concrete PCIe/USB4 topology, reference bring-up hardware (`sm_120` / `GB202` and `AVX-512 VNNI`), and measured benchmark logs live in `forge/verification/` and `host/`.

---

## 1. Design Axioms

1. **Bootstrap to Self-Hosting:** Day-1 engineering runs through external agents, Git, and `MCP` on an existing Linux host. Those agents write, boot, fault-inject, and benchmark the native substrate until Crucible's own resident loop replaces external harnesses for real multi-file engineering work.
2. **Separate Hardware Housekeeping From the Tensor Hot Path:** Writing USB4 connection managers, Wi-Fi, 10GbE, or browser engines in Ring 0 adds zero tokens per second. Native and `no_std` code stays restricted to deterministic memory management, accelerator command rings, hybrid state paging, SIMD routing, and `WASIp2` sandboxing. High-entropy surfaces (DOM/JS rendering, OAuth, desktop compositing, CAD/SDR/mobile toolchains) remain across `MCP` and `HTTPS` boundaries.
3. **Ephemeral Internal Compute, Standard External Artifacts:** Inside the substrate, task-specific glue, parsers, and data transforms compile on demand into `W^X` `WASIp2` micro-modules or accelerator kernels and unmap on exit. Anything persisted or shared externally ships as portable standards: versioned `MCP` tools, `WASIp2` `.wasm` binaries, standalone HTML/WebGPU bundles, and open weight formats (`safetensors` / `GGUF`).
4. **Hardware Faults Are Closed-Loop Telemetry:** CPU traps (`#PF`, `#DE`, `#UD`), `WASIp2` resource/capability traps, and GPU MMU faults inside isolated planes are captured as structured diagnostic records, fed back into the engineering loop, and cleared via channel teardown or sub-second PCIe Function-Level Reset (`FLR`) without dropping host networking or sibling workloads.
5. **Empirical Closure Before Layer Retirement:** No runtime layer is retired on aesthetic grounds. Every native replacement must pass a pre-declared parity test and a measured latency/throughput benchmark against the reference stack running beside it.

### Non-Goals (Anti-Drift Guardrails)
To keep engineering focused on the resident tensor substrate rather than rebuilding existing stacks:
- Crucible is **not** a `llama-server` or `ollama` HTTP clone built to sit behind external Node.js harnesses or chat wrappers. The target is one resident process where the model's live hybrid `SSM + KV` state tree, direct accelerator execution, token-level tool constraints, and `W^X` `WASIp2` sandboxes share the same inner loop.
- Crucible is **not** a vector-embedding RAG wrapper around an external cloud LLM API.
- Crucible does **not** replace Linux, desktop compositors, web browsers, `rustc`, Git, or authenticated Plane A banking sessions.
- Experimental Studio templates and PNG Sigils are secondary demos, not the primary product. The primary bar is Crucible's own native resident CoW loop solving real multi-file engineering work faster and cleaner than a linear chat harness.

---

## 2. Heterogeneous Workstation Topology & Split-Plane Model

Single-owner workstations rarely have symmetric datacenter NVLink fabrics. Crucible is designed around asymmetric consumer hardware physics:

| Resource Class | Role & Interconnect Physics | Architectural Consequence |
| :--- | :--- | :--- |
| **SIMD Host CPU + Large DDR5 Pool** | Wide SIMD (`AVX-512 VNNI` or equivalent) + `1 GiB` hugepages | Runs CPU-spilled MoE experts, grammar masking, and tiered host KV+SSM backing storage |
| **Primary Internal Compute GPU** | High-bandwidth internal PCIe (`Gen 4/5 x16`) with full Resizable BAR (`BAR1`) | Primary forge stage, hot expert cache residency, and fast CPU-to-GPU DMA |
| **External Tunnelled Compute GPUs (Optional)** | Bandwidth-constrained USB4/Thunderbolt docks with independent PSUs | Run at full stock TDP via Pipeline Parallelism (`PP`), layer sharding, or isolated replicas; never chatty per-layer tensor all-reduces |
| **Isolated Bare-Metal Test GPU (Optional)** | Dedicated GPU bound to `vfio-pci` inside a `KVM` microVM | Hardware-isolated proving ground for `no_std` queue bring-up and fault injection; merges back into the multi-GPU pool when idle |
| **Dedicated Display GPU / iGPU** | Separate from compute GPUs | Drives the local desktop so all compute GPUs stay 100% headless with zero compositor VRAM contention |
| **Host Storage & Networking** | NVMe (including DRAM-less HMB drives) + wired/VPN links | Managed permanently by the thin Linux supervisor, exposed to the substrate via `io_uring` and loopback/VPN sockets |

The system is partitioned into four planes:

| Plane | Allocation | Role |
| :--- | :--- | :--- |
| **Plane A: Human & Web Edge** | Desktop, mobile (`Haven`), laptop browser | Operator console, authenticated web/banking sessions, hardware 2FA, and portable artifact consumer |
| **Plane B: Host Supervisor** | Thin Linux (`iommu=pt`, `vfio-pci`, `FLR`) | Permanent hardware housekeeping for USB4/TB tunnels, NVMe HMB, networking, device reset, and sibling POSIX tools |
| **Plane C: Resident Tensor Forge** | Primary compute GPUs + DDR5 hugepage pool | Always-on resident inference, CoW hybrid state trees, native coding/engineering loops, and `W^X` `WASIp2` execution |
| **Plane D: Bare-Metal Crucible** | Isolated `vfio-pci` GPU + `KVM` microVM | Proving ground for `no_std` firmware init, direct user-mode GPU queues, and sub-second MMU/FLR fault recovery |

---

## 3. Target Shift Across Subsystems

| Subsystem | Starting Stack (OS-Hosted Processes) | Target Substrate (Resident Tensor Runtime) |
| :--- | :--- | :--- |
| **Runtime State** | Stateless HTTP/CLI requests re-prefilling or linearly truncating context | Content-addressed hybrid `SSM + KV` trees across VRAM + DDR5 hugepages (`< 1 ms` fork and rollback) |
| **GPU Cold Init** | Closed user-space CUDA/framework stack + background daemons | Version-pinned Rust bindings generated directly from open kernel headers + signed GSP firmware |
| **GPU Hot Dispatch** | Python -> C++ framework -> runtime ioctl (`5-25 µs`) | Direct user-mode command ring write + compute descriptor + doorbell poke (`< 1.0 µs`, zero syscalls) |
| **CPU Routing & MoE** | Python wrappers or ungrouped scalar evaluation | Native Rust + fused wide-SIMD (`AVX-512 VNNI`) grouped MoE, tokenization, and grammar masks |
| **Agency & Tooling** | External Node.js CLI harnesses + container cold starts (`100 ms - 10 s`) | In-process native loop migrating to ephemeral `W^X` `WASIp2` components (`< 100 µs` instantiate, zero ambient authority) |
| **Fault Recovery** | Poisoned GPU context requiring process kill and full weight reload | Isolated MMU / `WASIp2` trap -> structured error -> channel reset or single-GPU `FLR` (`< 1.0 s`) |

---

## 4. Capability-Gated Horizons

Each horizon defines an empirical pass/fail gate before advancing.

### Horizon 0: Tunnel ReBAR Expansion, Tenancy Masks & `FLR` Hygiene
Lock down physical isolation on a dedicated test GPU without disrupting host services.
* Enforce device tenancy masks so host daemons leave the isolated GPU at `0 MiB` VRAM.
* Reallocate PCI bridge windows across USB4/Thunderbolt tunnels where needed to unlock full `BAR1` apertures and document tunnel limits empirically.
* **Exit Gate:** Automated detach to `vfio-pci`, verified `BAR1` aperture and power envelope, clean sysfs PCIe `FLR` across the tunnel without dropping the link, reattach to host driver, and zero interruption to sibling workloads across 20 consecutive cycles.

### Horizon 1: Split-Plane Baseline & `KVM` Crucible Harness
Stand up local multi-GPU serving on Plane C alongside automated bare-metal boot/trap testing on Plane D.
* Configure Plane C serving plus deterministic CPU-side grammar/routing and automated `WASIp2` build pipelines.
* Build a minimal `no_std` Rust kernel booting in `< 150 ms` under `KVM` with a `vfio-pci` GPU passed through, streaming structured JSON trap telemetry (`#PF`, `#DE`, `#UD`, PCIe AER) back to the supervisor.
* **Exit Gate:** Compile and boot the `no_std` kernel against the isolated GPU, map `BAR0`/`BAR1`, trigger and catch a CPU page fault and a bounded DMA fault, reset cleanly in `< 1.0 s`, and export a verified `WASIp2` tool.

### Horizon 2: Pinned GSP-RM Init & Direct User-Mode Compute Dispatch
Eliminate Python, closed user-space CUDA wrappers, and runtime ioctl overhead on the Crucible GPU.
* Generate version-pinned Rust RPC structures directly from a single locked open kernel-module tag and matching signed GSP firmware digest.
* Boot GSP-RM over `BAR0`/`BAR1`, construct GPU page tables, and allocate user-mode compute channels (command ring, compute descriptor, doorbell).
* Build a model-agnostic tensor execution primitive set: quantized grouped MoE GEMM, FlashAttention/sparse attention, hybrid SSM recurrent scan, low-rank `LoRA` (`+ B·A·x`) deltas, and hugepage-to-`BAR1` DMA tuned to heterogeneous PCIe vs USB4 link bandwidths.
* **Exit Gate:** `< 1.0 µs` median host-to-doorbell kernel launch latency, bounded/exact output parity on hybrid-SSM + MoE blocks against Plane C, and `< 1.0 s` automated recovery from an injected GPU MMU fault.

### Horizon 3: Content-Addressed Hybrid State Trees ("KV-Cache Apps") & `WASIp2` Agency
Turn the tensor engine into a stateful reasoning and synthesis substrate.
* Implement content-addressed, copy-on-write hybrid state trees covering both attention KV pages and recurrent SSM hidden states, tiered across VRAM and host DDR5 hugepages (`< 5 ms` branch, fork, and rollback), with asynchronous NVMe persistence via `io_uring`.
* Model persistent workspaces ("KV-cache apps") as two linked layers to prevent checkpoint lock-in:
  1. **Canonical Replay Ledger (source of truth):** Model-independent curated history of schemas, measurements, and promoted conclusions on disk.
  2. **Compiled Hybrid KV+SSM Slab Cache (hot binary):** Content-addressed slab tree keyed by `(model_sha256, ledger_hash)` for millisecond wake, rebuilt in the background when the base checkpoint upgrades.
* Support oracle-gated offline consolidation during idle cycles (append-only raw ledgers; zero unverified self-modification): tree pruning with canary regression checks, and speculative overnight forks gated by deterministic verifiers (`WASIp2`, `KVM`, `cargo test`, physics assertions).
* Embed pure-Rust tokenization, typed multimodal/slab input spans, constrained decoding, and an AOT `W^X` `WASIp2` host inside the resident process so tools and agent orchestration run with explicit capabilities and zero ambient filesystem/network authority.
* **Exit Gate:** Multi-branch task executing end-to-end with `< 5 ms` hybrid SSM+KV fork latency, verified ledger-to-slab rebuild across a checkpoint swap, `< 100 µs` `WASIp2` warm start, and zero Python or user-space CUDA libraries in the pure-Rust runtime binary.

### Horizon 4: Unified Multi-GPU Resident Fabric & Native Self-Hosting
Scale the verified engine across all available workstation GPUs and host hugepages without breaking workstation coexistence, and retire external coding harnesses.
* Consume open-weight checkpoints (`safetensors` / `GGUF`) as interchangeable upstream commodities, targeting `~100 GiB`-class hybrid SSM+Attention MoE models with speculative `MTP` heads and paged long-context sparse attention (`262k` native / `1M`-scalable page directories backed by DDR5 hugepages).
* Place CPU-spilled MoE experts on wide-SIMD host threads (`AVX-512 VNNI`) and pin hot GPU expert caches to high-bandwidth internal PCIe GPUs while keeping cross-tunnel USB4/TB traffic to compact activations.
* Support episodic-to-procedural consolidation on idle GPUs: distill verifier-passed `(input, tool_trace, pass_report)` and `(rejected_fork, accepted_fork)` trajectories into hot-swappable `LoRA` deltas promoted only when regression suites pass.
* Maintain two deployment targets from one workspace:
  1. **Supervised Mode (Default on workstations):** Runs under thin Linux (`Plane B`) so Linux keeps managing USB4 tunnels, NVMe HMB, networking, and sibling engineering tools.
  2. **Standalone UEFI Mode (For dedicated headless nodes):** Links minimal network/NVMe drivers to boot directly from UEFI.
* **Self-Hosting Gate:** Crucible's own native resident CoW loop (`crucible-agent`, migrating its orchestration and tools into `WASIp2` components over the minimal native floor) autonomously explores, edits, tests, and rolls back failed branches across multi-file repositories (including Crucible itself and sibling engineering repos) with zero external Node.js harness dependency. Optional loopback `/v1/messages` and `/mcp` compatibility remains available for external Plane A clients, strictly secondary to the native loop.
* **Exit Gate:** Sustained 72-hour soak running native self-hosted multi-file coding and verification workloads matching or exceeding the local `llama.cpp` reference baseline on the same hardware, verified `< 5 ms` hybrid SSM+KV branching/rollback, zero unrecovered GPU or USB4 tunnel faults, and clean `0 MiB` teardown on exit.

---

## 5. Coupling Into the Environment: Limbs, Bridges, Shared Presence & Consent

A tensor runtime isolated from its environment is only a benchmark box. Crucible composes with external hardware and peer tools across explicit capability boundaries:

### Build vs Delegate
* **Build inside `crucible`:** Anything on the sub-millisecond inner loop (direct accelerator rings, hybrid KV+SSM state trees, zero-copy hugepage slabs, `W^X` `WASIp2` hosting, constrained decoding, and verified trajectory capture).
* **Delegate across Bridges:** Boring OS hardware housekeeping (thin Linux supervisor), mobile presence and phone-brokered sensors (`Haven`), desktop terminal presence (`mutiny`), multiphysics CAD/FEA/RF verification (`fieldsmith-mcp`), authenticated web browsing, and bench/flashing toolchains.

### Uniform Limb & Bridge Registry (`list_bridges`)
1. **Compute Limbs (Swappable Accelerators & Peer Nodes):** Direct `sm_120` execution is the first concrete backend behind a swappable tensor-execution trait so future NVIDIA/AMD/ARM accelerators or LAN/WireGuard peers attach without rewriting the hybrid state tree, `WASIp2` host, or capability layer.
2. **Environment Bridges (Senses & Actuators):** External capabilities attach as typed `source -> slab / MCP stream -> sink` Bridges behind one inspectable registry and one consent ladder (mobile sensors, physics/CAD verifiers, SDR streams, flight telemetry, CNC controllers, routers, and power buses).

### Shared Observable Presence
* Every active app branch, speculative fork, slab allocation, attached Bridge, and consolidation candidate is inspectable by the human operator rather than hidden inside opaque tensors.
* Each app's **Canonical Replay Ledger** is its human-readable, editable constitution; editing or reverting an entry recompiles the derived KV+SSM slab cache.

### Four-Tier Consent Ladder
Trust is a property of the verb, enforced in code:
* **Tier 1 (Observe):** Read-only inspection of state trees, telemetry, slab metrics, and Bridges. No prompt.
* **Tier 2 (Ephemeral & Reversible):** Sandboxed `W^X` `WASIp2` execution (`0` ambient authority), speculative KV+SSM forks, and bounded read-only checks inside `MemoryMax` and timeout envelopes.
* **Tier 3 (Standing Policy):** Scoped, rate-limited, expiring grants (e.g., isolated GPU `FLR` gate, overnight oracle-gated sweeps) with a live kill-switch and audit trail.
* **Tier 4 (Irreversible, Physical, or Constitutional):** Promoting a `LoRA` adapter, modifying a Canonical Replay Ledger constitution, changing host system config, flashing firmware, sending outbound email, or actuating physical hardware. Requires explicit per-action human approval.

### Email & Banking Trust Boundaries
* **Untrusted Data Taint (`UntrustedExternal`):** Every branch in the CoW state tree carries taint provenance. Ingesting untrusted external text taints the branch and all forked children; rolling back to a clean ancestor restores untainted state. Tainted branches are structurally denied Tier 3 and Tier 4 actions (`TaintEscalationDenied`), while Tier 2 reversible work stays isolated.
* **Digest-Bound Tier 4 Approval:** Outbound actions such as `email:send` or remote egress overrides require a single-use Tier 4 token cryptographically bound to the exact SHA-256 digest of the destination and payload (`ApprovalDigestMismatch` on a 1-byte tamper, replay denied).
* **Non-Overridable Banking-Origin Deny-List:** Authenticated banking sessions and hardware 2FA remain strictly on Plane A. Banking/payment origins (with subdomain, case, port, and punycode normalization) are compiled into a hard deny-list (`OriginHardBlocked`) that neither the model, Tier 3 policies, nor Tier 4 tokens can override.
* **Read-Only `W^X` `WASIp2` Statement Analysis:** Exported CSV/OFX analysis runs strictly read-only inside `WASIp2` (`0` network imports, `0` filesystem imports, `0` `rwxp` pages).

---

## 6. Growth Seams

1. **Minimal native floor (`llm.asm` pattern):** Keep native code small, inspectable, and free of Python/framework bloat; push orchestration and tools into `WASIp2` + KV+SSM state.
2. **Backend- and model-agnostic tensor execution:** Grouped MoE, hybrid SSM/attention, quantized formats, and `MTP` speculative heads sit behind a swappable Compute Limb contract.
3. **First-class hybrid state trees:** Content-addressed CoW snapshots across both attention KV pages and recurrent SSM states, tiered across VRAM, DDR5 hugepages, and NVMe.
4. **In-loop deterministic verifiers:** Constrained decoding, `< 100 µs` `WASIp2` tools, `cargo test`, and `< 1 s` `KVM` fault traps operate inside the generation loop.
5. **Typed multimodal & slab inputs:** Prompt streams carry token spans, vision/audio patches, or hugepage binary handles rather than UTF-8-only strings.
6. **Verified trajectory capture & hot `LoRA` deltas:** Only machine-verified recoveries and CoW preference pairs enter adapter distillation.

---

## 7. Immutable Contracts

1. **The Wire Contract (`MCP` + `HTTPS`):** Plane A clients and sibling tools communicate across versioned `MCP` JSON-RPC and `HTTPS` boundaries (loopback-only by default; explicit opt-in + bearer auth for non-loopback).
2. **The Artifact Contract (`WASIp2` + WebGPU + Open Weights + AGPL-3.0):** Exported utilities and UIs run unmodified on standard Linux, macOS, Windows, Android, and browser runtimes. Experimental Living Sigil `.png` capsules remain secondary demos backed by Ed25519 signatures against an explicit `TrustedKeyStore`, strict pre-wake import auditing, bounded decompression, and `RS(48,32)` visual hash recovery.
3. **The Hardware Isolation Contract:** Headless compute GPUs separated from desktop display, independent PSU limits respected, `MemoryMax`-bounded builds/runs, hardware `W^X` (`0` `rwxp`) on all sandboxed code pages, and tested `FLR` + tunnel stability remain active in every horizon.
4. **The Verified Trajectory Contract (`forge/trajectories/`):** All training/distillation logs use one canonical multi-turn JSONL schema (`system` -> `user` -> `assistant` -> `tool` -> `assistant`) stamped with a machine-written `oracle` verdict (`verifier`, `passed`, `metrics`, `git_rev`, `artifact_sha256`), capturing verified recoveries and `(rejected, accepted)` CoW preference pairs with secrets scrubbed.

---

## 8. Repository Layout

```text
host/        # Thin Linux supervisor scripts: USB4/TB ReBAR resize, tenancy masks, vfio-pci & FLR harness
bindgen/     # Version-pinned open-gpu-kernel-modules + GSP-RM header extractor
crucible/    # Core Rust + SIMD + bare-metal substrate: GSP init, command rings, hybrid state tree, WASIp2 host
forge/       # Unified crucible-engine, crucible-agent, crucible-serve, and V1..Vn empirical parity reports
artifacts/   # Validated portable outputs: WASIp2 .wasm tools, standalone bundles, MCP schemas
```

`host/` stays small and boring; `bindgen/` isolates driver/firmware churn behind a single version-locked generator; `crucible/` holds the minimal native floor; and `forge/` enforces numbered `V1..Vn` empirical parity reports before any capability migrates into daily use.
