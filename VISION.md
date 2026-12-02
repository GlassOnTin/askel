# Vision: From OS-Hosted Inference to a Resident Tensor Substrate

## Thesis

Conventional software stacks invert the economics of local AI. A language or world model holds tens of gigabytes of active weights and KV state, yet POSIX treats it as a transient guest process behind Python interpreters, C++ framework wrappers, user-space CUDA libraries, and opaque kernel drivers. Meanwhile, tool execution spawns heavyweight shell processes, package managers, and container layers for tasks that need microseconds of sandboxed compute.

This project builds a **resident, sovereign tensor computing substrate** on single-owner consumer hardware (`x86_64` AMD Ryzen 9 9950X, `256 GiB` DDR5, `3× RTX 5090` `GB202` totaling `96 GiB` GDDR7), licensed AGPL-3.0-or-later. In the target architecture, the persistent model state, content-addressed KV-cache tree, direct GPU hardware queues (`GPFIFO` / `QMD`), and deterministic `W^X` micro-sandboxes (`WASIp2`) form the primary runtime environment.

To get there without stalling real engineering work in the Blank-Slate OS Trap, we treat **thin Linux and `agy` as permanent supervisor and bootstrapper rather than an adversary to delete on day one**. Linux retains boring hardware housekeeping (UEFI boot, IOMMU isolation, USB4/Thunderbolt tunnel enumeration, NVMe Host Memory Buffers, 10GbE networking, USB hardware passthrough, and PCIe Function-Level Reset), while the tensor substrate claims dedicated GPUs and hugepage memory slabs via `vfio-pci` and `KVM`. Because the native core compiles as a self-contained `no_std` unikernel image, the same binary runs supervised alongside an active Linux engineering workstation today and boots standalone from UEFI on dedicated headless nodes tomorrow.

---

## 1. Design Axioms

1. **Bootstrap From Live Agency:** Day-one engineering runs through `agy`, Git, and `MCP` on the existing Linux host. Working agents write, boot, fault-inject, and benchmark the native runtime that gradually replaces their own inference and tool-execution layers.
2. **Separate Hardware Housekeeping From the Tensor Hot Path:** Writing USB4 connection managers, Wi-Fi 7, 10GbE, or browser engines in Ring 0 adds zero tokens per second. Bare-metal and `no_std` code is restricted to deterministic memory management, pinned GSP initialization, user-mode GPU command rings, KV-cache slab paging, SIMD routing, and `WASIp2` sandboxing. High-entropy surfaces (DOM/JS rendering, OAuth, desktop compositing, CAD/SDR/mobile toolchains) stay across `MCP` and `HTTPS` boundaries.
3. **Ephemeral Internal Compute, Standard External Artifacts:** Inside the substrate, task-specific glue, parsers, and data transforms are synthesized on demand into `W^X` `WASIp2` micro-modules or `sm_120` kernels and unmapped on exit. Anything persisted or shared externally ships as portable standards: versioned `MCP` tools, `WASIp2` `.wasm` binaries, standalone HTML + WebGPU bundles, and standard weight formats (`safetensors` / `GGUF`).
4. **Hardware Faults Are Closed-Loop Telemetry:** CPU traps (`#PF`, `#DE`, `#UD`), `WASIp2` capability traps, and GPU MMU (`GMMU`) faults inside experimental planes are captured as structured diagnostic records, fed back to the supervising agent, and cleared via channel teardown or sub-second PCIe Function-Level Reset (`FLR`) without dropping host networking or sibling workloads.
5. **Empirical Closure Before Layer Retirement:** No runtime layer is retired on aesthetic grounds. Every native replacement must pass a pre-declared bit-exact or bounded-error parity test and a measured latency/throughput benchmark against the reference stack running beside it.

### Non-Goals (Anti-Drift Guardrails)
To keep engineering focused on the resident tensor substrate rather than rebuilding existing stacks:
- Crucible is **not** a `llama-server` or `ollama` HTTP clone built to sit behind external Node.js harnesses or chat wrappers. The target is one resident process where the model's live `36×SSM + 12×KV` state tree, direct `sm_120` execution, token-level tool constraints, and `W^X` `WASIp2` sandboxes share the same inner loop.
- Crucible is **not** a vector-embedding RAG wrapper around an external cloud LLM API.
- Crucible does **not** replace Linux, KDE, web browsers, `rustc`, Git, or authenticated Plane A banking sessions.
- Experimental Studio templates and PNG Sigils are secondary demos, not the primary product. The primary bar is Crucible's own native resident CoW loop solving real multi-file engineering work faster and cleaner than a linear chat harness.

---

## 2. Measured Hardware Substrate & Split-Plane Topology

Architecture follows the actual bus and power physics of `msi-z790` rather than idealized symmetric diagrams:

| Resource | Physical Device | Measured Bus, Power & MMIO Capability | Architectural Consequence |
| :--- | :--- | :--- | :--- |
| **CPU & RAM** | Ryzen 9 9950X (16C/32T) + `256 GiB` DDR5 | AVX-512, single NUMA node, `1 GiB` hugepages | Serves as deterministic SIMD router (`llm.asm`) and `128+ GiB` tiered KV-cache backing store |
| **GPU 0 (Internal)** | RTX 5090 (`01:00.0`, IOMMU group 13) | **PCIe Gen 5 ×16** (`32 GT/s`, ~64 GB/s) on CPU root `00:01.1`, `32 GiB` `BAR1`, host PSU (`575 W` stock TDP) | High-bandwidth primary forge or full-speed CPU-to-`BAR1` DMA target |
| **GPU 1 (eGPU A)** | RTX 5090 (`19:00.0`, IOMMU group 21) | **Intel `JHL9480` TB5 dock** via `ASM4242` USB4 port `12:00.0` (`~3.8 GB/s` tunnel), dedicated external PSU (`575 W` stock TDP), `128 GiB` upstream MMIO64 window (`b000000000-cfffffffff`) | Runs unthrottled at full `575 W` TDP; paired via Pipeline Parallelism (`PP`), layer sharding, or independent replica serving |
| **GPU 2 (eGPU B)** | RTX 5090 (`49:00.0`, IOMMU group 22) | **Intel `JHL9480` TB5 dock** via `ASM4242` USB4 port `12:01.0` (`~3.8 GB/s` tunnel), dedicated external PSU (`575 W` stock TDP), `128 GiB` upstream MMIO64 window (`d000000000-efffffffff`) | Default hardware-isolated `vfio-pci` Bare-Metal Crucible at full `575 W` TDP; merges into the `96 GiB` pool when idle |
| **Display Edge** | AMD Granite Ridge iGPU (`79:00.0`) | Gen 4 ×16 internal fabric | Drives local desktop/`mutiny` display so all three `GB202` cards run 100% headless with zero compositor `BAR1` contention |
| **Storage & Net** | Dual Lexar NM790 NVMe + `AQC113` 10GbE + `I226-V` 2.5GbE | DRAM-less NVMe (uses Linux `HMB`) | Linux supervisor retains NVMe `HMB`, USB4 tunnel management, and NIC drivers, exposing raw `io_uring` / `virtio` rings |

**Power & Interconnect Consequences:**
* **Full Stock TDP (`3 × 575 W`):** Because `GPU 1` and `GPU 2` live in external Thunderbolt 5 enclosures with independent PSUs, all three `GB202` cards run safely at full `575 W` stock power envelopes without artificial power throttling.
* **USB4 Tunnel Bandwidth & ReBAR Headroom:** Both `19:00.0` and `49:00.0` tunnel through the dual-port `ASMedia ASM4242` USB4 host router behind CPU root port `00:02.2` (`~3.8 GB/s` per USB4 40G tunnel, sharing `~7.8 GB/s` Gen 4 ×4 upstream). UEFI already reserves **`128 GiB` of 64-bit prefetchable MMIO space per USB4 port** (`12:00.0` and `12:01.0`); the current `256 MiB` `BAR1` on `19:00.0` and `49:00.0` is solely Linux's conservative hotplug bridge sizing on `JHL9480` (`17:00.0`/`47:00.0`, `583 MiB`), allowing sysfs bridge reallocation + `resource1_resize` to unlock `32 GiB` `BAR1` in software.
* **Parallelism Strategy:** Multi-card inference avoids chatty `TP=2` per-layer all-reduces across the `3.8 GB/s` USB4 tunnels and instead uses **Pipeline Parallelism (`PP=2` / `PP=3`)**, **speculative draft-and-verify**, or **task-isolated replicas** where cross-card activation transfers stay under a few megabytes per step.

The system is partitioned into four planes:

| Plane | Allocation | Day-One Role | Mature Role |
| :--- | :--- | :--- | :--- |
| **Plane A: Human & Web Edge** | `mutiny` desktop, `Haven` mobile, laptop browser | Drives `agy` and `MCP` services; isolates authenticated web sessions and UI rendering | Unchanged operator console and portable artifact consumer |
| **Plane B: Host Supervisor** | Thin Linux (`iommu=pt`, `preempt=full`, `rcu_nocbs=all`) | Manages USB4/TB5 tunnels, NVMe `HMB`, 10GbE/WireGuard, `vfio-pci` binding, PCIe `FLR`, and sibling POSIX tools | Permanent minimal hypervisor on shared workstations (optional retirement only on dedicated internal-PCIe nodes) |
| **Plane C: Tensor Forge** | 2× RTX 5090 (`64 GiB`) + DDR5 hugepage pool | Always-on local model serving, `agy` sub-agent execution, and `WASIp2` / WebGPU compilation | Resident `GPFIFO`-driven tensor fabric with tiered GDDR7 + DDR5 content-addressed KV-cache trees |
| **Plane D: Bare-Metal Crucible** | 1× RTX 5090 (`32 GiB`, `vfio-pci` on `49:00.0`) + `KVM` microVM | Hardware-isolated proving ground where `agy` boots `no_std` kernels and tests direct `GB202` queues | Rebinds dynamically into Plane C for `96 GiB` `PP=3` serving, distillation, or batch sweeps |

---

## 3. Target Shift Across Subsystems

| Subsystem | Starting Stack (OS-Hosted Processes) | Target Substrate (Resident Tensor Runtime) |
| :--- | :--- | :--- |
| **Runtime State** | Stateless HTTP/CLI requests re-tokenizing or linearly evicting context | Content-addressed KV-cache trees in `32 GiB` VRAM + `128 GiB` `1 GiB` hugepages (`< 5 ms` branch, fork, and rollback) |
| **GPU Cold Init** | Full closed user-space CUDA driver stack (`libcuda.so` + daemons) | Auto-generated Rust bindings against one pinned `open-gpu-kernel-modules` + signed `GB202` GSP firmware release |
| **GPU Hot Dispatch** | Python -> C++ framework -> CUDA Runtime -> kernel ioctl (`5-25 µs`) | Direct user-mode `GPFIFO` ring write + `QMD` descriptor + `BAR` doorbell poke (`< 1.0 µs`, zero syscalls) |
| **CPU Inference & Routing** | Python asyncio / heavyweight tokenizer wrappers | Deterministic `no_std` Rust + AVX-512 assembly (`llm.asm` pattern) for tokenization, grammar masks, and fast routing |
| **Tool Synthesis** | Shell scripts, `pip`/`npm` installs, container cold starts (`100 ms - 10 s`) | Ephemeral `WASIp2` AOT modules in hardware `W^X` pages (`< 100 µs` instantiate, zero ambient authority, unmapped on exit) |
| **Fault Recovery** | Poisoned CUDA context requiring process kill and multi-second `60+ GiB` weight reload | Isolated `GMMU` / `WASIp2` fault trap -> structured error to agent -> channel reset or single-GPU `FLR` (`< 1.0 s`) |

---

## 4. Capability-Gated Horizons

Each horizon defines a concrete pass/fail verification gate before advancing.

### Horizon 0: Tunnel ReBAR Expansion, Tenancy Masks & `FLR` Hygiene
Lock down physical isolation on `49:00.0` (`eGPU B`) without disrupting host services.
* Pin host daemons (`fieldsmith-mcp`, `radio-translator`, `llama-server`) with explicit `CUDA_VISIBLE_DEVICES` / Vulkan device filters when Crucible mode is active so `49:00.0` holds `0 MiB` stray host contexts.
* Script sysfs PCI bridge window reallocation across the `JHL9480` tunnel bridges (`47:00.0` -> `48:00.0` inside `12:01.0`'s pre-reserved `128 GiB` prefetchable aperture) + `resource1_resize` to expand `49:00.0` (and `19:00.0`) from `256 MiB` to full `32 GiB` `BAR1` (`rebar=0xffc0`), documenting any USB4 tunnel controller limits empirically.
* **Exit Gate:** Automated script cleanly detaches `49:00.0` to `vfio-pci`, verifies its expanded `BAR1` aperture and `575 W` power budget, executes a sysfs PCIe `FLR` across the USB4 tunnel without dropping the `JHL9480` link, reattaches to `nvidia`, and verifies zero interruption to Plane C inference or sibling `MCP` daemons across 20 consecutive cycles.

### Horizon 1: Split-Plane Baseline & `KVM` Crucible Harness
Stand up productive daily synthesis on Plane C alongside automated bare-metal boot/trap testing on Plane D.
* Configure Plane C serving (`PP=2` or dual-model layout across `01:00.0` + `19:00.0`) plus deterministic CPU-side grammar/routing and automated `WASIp2` + WebGPU build pipelines.
* Build the minimal `no_std` Rust + `x86_64` `crucible` kernel booting in `< 150 ms` under `KVM` with `49:00.0` passed through via `vfio-pci` (`iommu=pt`), streaming structured JSON trap telemetry (`#PF`, `#DE`, `#UD`, PCIe AER) back to `agy` over `virtio-serial` / shared memory.
* **Exit Gate:** `agy` compiles a `no_std` test kernel, boots it against `49:00.0`, maps `BAR0`/`BAR1`, deliberately triggers and catches a CPU page fault and a bounded DMA fault, resets cleanly in `< 1.0 s`, and exports a verified `WASIp2` tool consumed from Plane A.

### Horizon 2: Pinned GSP-RM Init & Direct `sm_120` `GPFIFO` Dispatch
Eliminate Python, `libcuda.so`, and runtime ioctl overhead on the Crucible GPU.
* Generate version-pinned Rust RPC structures directly from a single locked `open-gpu-kernel-modules` tag and matching signed `GB202` GSP firmware digest (`tinygrad` `NV` pattern: never hand-maintain drifting GSP headers).
* Boot `GB202` GSP-RM over `BAR0`/`BAR1` inside `crucible/`, construct `GMMU` virtual page tables, and allocate user-mode compute channels (`GPFIFO` + `QMD` + doorbell).
* Build a **model-agnostic `sm_120` tensor execution primitive set** rather than one hardcoded dense loop: grouped MoE GEMM (`Q4_K` / `Q5_1` / `Q8_0` / `FP8` / Blackwell `NVFP4`), FlashAttention, hybrid SSM recurrent scan, optional low-rank `LoRA` (`+ B·A·x`) deltas, and pinned-hugepage-to-`BAR1` DMA staged to respect `01:00.0` (`~64 GB/s`) vs `19:00.0`/`49:00.0` (`~3.8 GB/s`) link rates.
* Validate bring-up on a single `< 32 GiB` hybrid-SSM/MoE test checkpoint on `49:00.0` alone before multi-GPU scale-out.
* **Exit Gate:** `< 1.0 µs` median host-to-doorbell kernel launch latency; bit-exact output parity (or pre-declared ULP bound for reduced precision) on hybrid-SSM + MoE transformer blocks against Plane C; `< 1.0 s` automated recovery from an injected out-of-bounds `GMMU` address fault.

### Horizon 3: Content-Addressed Hybrid State Trees ("KV-Cache Apps") & Ephemeral `WASIp2` Synthesis
Turn the raw GPU queue engine into a stateful reasoning and synthesis appliance.
* Implement content-addressed, copy-on-write **hybrid state trees** covering both attention KV pages and recurrent SSM hidden-state tensors, tiered across `32 GiB` GDDR7 and `128 GiB` pinned `1 GiB` DDR5 hugepages, supporting `< 5 ms` branch/fork/rollback for parallel tree search and multi-agent rollouts, backed asynchronously to NVMe via `io_uring`.
* Model persistent workspaces ("KV-cache apps" such as `app/fieldsmith`, `app/esp138d`, `app/darter`) as **two linked layers** to prevent checkpoint lock-in:
  1. **Canonical Replay Ledger (source of truth):** Model-independent curated history of schemas, measurements, and promoted branch conclusions stored durably on disk.
  2. **Compiled Hybrid KV+SSM Slab Cache (hot binary):** Content-addressed slab tree keyed by `(model_sha256, ledger_hash)` in DDR5 hugepages / NVMe for `< 5–50 ms` instant wake, automatically recompiled in the background whenever the base checkpoint upgrades.
* Support **oracle-gated offline consolidation** during idle cycles (strictly append-only raw ledgers; zero unverified self-modification):
  1. **Tree pruning & canary-verified ledger compaction:** Garbage-collect unpromoted forks and verbose logs, distill recurring invariants, and swap the hot KV+SSM head only if a held-out domain canary suite passes with zero regression.
  2. **Oracle-gated cross-domain exploration:** Run speculative overnight branches across pre-warmed domain apps against deterministic verifiers (`WASIp2`, `KVM`, `fieldsmith` `@assert`, `cargo test`), discarding failing branches immediately and surfacing only verified candidates.
* Embed pure `no_std` Rust + inline AVX-512 tokenization, typed multimodal/slab input spans (`mmproj` vision and raw binary handles), grammar-constrained decoding, and an AOT `W^X` `WASIp2` micro-sandbox inside the resident process so synthesized tools and single-file HTML/WebGPU views execute on demand with zero filesystem or network authority unless explicitly granted via `MCP` capabilities (and unmap on exit unless promoted to `artifacts/`).
* Expose a native Streamable HTTP `MCP` endpoint and capability-based router (`reflex`, `synth`, `verify`, `escalate`) directly from the resident runtime.
* **Exit Gate:** Live multi-branch agent task executing end-to-end against Plane D's native `MCP` endpoint with `< 5 ms` hybrid SSM+KV tree fork latency, verified ledger-to-slab rebuild across a checkpoint swap, `< 100 µs` `WASIp2` tool cold start, and zero Python or CUDA user-space libraries loaded in the Plane D address space.

### Horizon 4: Unified `96 GiB` Resident Fabric & `Qwen3.8-Flash-Next` Parity
Scale the verified Plane D engine across all three RTX 5090s (`96 GiB` GDDR7 + `256 GiB` DDR5 hugepages) without breaking workstation coexistence.
* Consume open-weight checkpoints (`safetensors` / `GGUF`) as upstream commodities (no base-model pre-training required). Support **episodic-to-procedural consolidation** on idle `96 GiB` GDDR7: optionally distill verifier-passed `(input, tool_trace, pass_report)` trajectories from `forge/` into compact hot-swappable domain `LoRA` deltas (`+ B·A·x`) or speculative draft heads, promoted only if `(base + LoRA + compact KV)` matches or beats `(base + full KV)` on `V1..Vn` regression suites.
* Target **`Qwen3.8-Flash-Next` (`125B` Hybrid SSM+Attention MoE, `512` experts / `10` active, `12/48` KV layers + `36/48` recurrent SSM layers, `~103.7 GiB` weights, confidence-gated `MTP` draft head, `mmproj-BF16` vision)** as the concrete North-Star reference workload:
  * Layer-pipeline split across all 3 GPUs (`01:00.0`, `19:00.0`, `49:00.0`) so USB4/TB5 tunnels only carry small activations.
  * All RAM-spilled MoE experts (`blk.5..12`, `~12 GiB` in pinned `1 GiB` DDR5 hugepages) and the unified GPU LRU expert cache pinned exclusively to `GPU 0` (`01:00.0`, PCIe Gen 5 ×16 @ ~64 GB/s).
  * Native `< 5 ms` copy-on-write branching of all `12` KV layers and `36` recurrent SSM state tensors (unlocking tree search and context rollback that `llama_memory_hybrid_idx` cannot perform).
* Maintain two deployment targets from the same `crucible/` workspace:
  1. **Supervised Mode (Default on `msi-z790`):** Runs under Thin Linux (`Plane B`) via `vfio-pci` / user-mode queues so Linux continues managing USB4 tunnels, NVMe `HMB`, 10GbE, and sibling organs (`fieldsmith`, `Haven`, `mutiny`, `radio-translator`, `darter`, `esp138d`).
  2. **Standalone UEFI Mode (For Dedicated Internal-PCIe Nodes):** Links `smoltcp` + `rustls` + minimal NVMe queue driver to boot directly from UEFI on dedicated headless tensor boxes.
* **Daily-Driver Gate (Ahead of Full Bare-Metal Cutover):** Before switching `0000:49:00.0` into permanent bare-metal VFIO service, Crucible earns daily use on Plane C while leaving the Plane A Linux desktop (`79:00.0`) untouched for authenticated browser and YubiKey workflows. Daily value is proven first by serving `125B` `Qwen3.8-Flash-Next` over drop-in Anthropic `/v1/messages`, OpenAI `/v1/chat/completions`, `/slots`, and `/mcp` endpoints for `agy` and `claude-code` with `O(1)` CoW `36×SSM + 12×KV` prefix session caching across multi-turn tool loops.
* **Exit Gate:** Sustained 72-hour soak running production `agy` coding and synthesis workloads on `Qwen3.8-Flash-Next` (or successor open checkpoint) matching or exceeding the local `llama-server` `code16k` baseline (**`2,084–2,379 tok/s` prefill**, **`109–154 tok/s` decode** with `MTP`), verified `< 5 ms` hybrid SSM+KV tree branching, zero unrecovered GPU or USB4 tunnel faults, and full `MCP` compatibility with Plane A clients.

---

## 5. Coupling Into the Environment: Limbs, Bridges, Shared Presence & Consent

A tensor runtime isolated from its environment is just a benchmark box. Following the architectural pattern proven in Haven (`VISION.md`) and `meta` (`VISION.md`), `crucible` treats **composition with external hardware and peer organs** as a first-class design principle rather than an afterthought:

### Build vs Delegate
* **Build inside `crucible`:** Anything on the sub-millisecond inner composition loop (direct accelerator command rings, hybrid KV+SSM state trees, zero-copy hugepage slabs, `W^X` `WASIp2` sandboxing, constrained decoding, and verified trajectory capture).
* **Delegate across Bridges:** Hardware housekeeping (thin Linux supervisor), mobile presence and phone-brokered physical sensors (`Haven`), desktop terminal presence (`mutiny`), multiphysics CAD/FEA/RF verification (`fieldsmith-mcp`), authenticated web browsing, and bench/flashing toolchains.

### Uniform Limb & Bridge Registry (`list_bridges`)
Just as we decouple the core from any single model checkpoint (`Qwen3.8` -> `Qwen4`), we decouple it from any single accelerator or peripheral by exposing two uniform registries:
1. **Compute Limbs (Swappable Accelerators & Peer Nodes):** `GB202` `GPFIFO` is the first concrete backend, behind a clean tensor-execution trait so future accelerators (next-gen NVIDIA, AMD RDNA/CDNA, ARM/Apple NPUs, remote LAN/WireGuard compute peers, or cloud escalation endpoints) attach as peer Compute Limbs without rewriting the hybrid state tree, `WASIp2` sandbox, or `MCP` layer.
2. **Environment Bridges (Senses & Actuators):** External capabilities attach as typed `source -> hugepage slab / MCP stream -> sink` Bridges behind one inspectable registry and one consent rail:
   * **Mobile & Physical Senses (`Haven`):** Camera frames, GPS, IMU, clipboard, USB/IP hardware keys (`YubiKey`), and mobile consent sheets.
   * **Engineering & Bench Organs:** `fieldsmith-mcp` (63-tool physics/CAD/RF verifier), SDR IQ/waterfall streams (`esp138d`, `sdr`, `radio-translator`), flight telemetry (`darter`, `lr2021`), CNC controllers, OpenWrt routers, and Victron power buses.
   * One new Bridge immediately lights up every KV-cache app branch (`app/fieldsmith`, `app/darter`, `app/esp138d`), and one new app branch immediately inherits every registered Bridge.

### Shared Observable Presence (No Black-Box Brain)
Human and agent operate on the same observable ground truth:
* Every active app branch, live speculative fork, hugepage slab allocation, attached Bridge, and overnight consolidation candidate is exposed as an addressable, inspectable resource to `mutiny`, `Haven`, and any `MCP` client.
* Each app's **Canonical Replay Ledger** is its human-readable, human-editable **constitution**; editing or reverting an entry immediately recompiles the derived KV+SSM slab cache rather than hiding state inside opaque binary tensors.

### Four-Tier Consent Ladder
Trust is a property of the verb, enforced uniformly across both `crucible` and peer organs (`Haven` / `mutiny`):
* **Tier 1 (Observe):** Read-only inspection of state trees, `BAR0` telemetry, slab metrics, and Bridges. Free, no prompt.
* **Tier 2 (Ephemeral & Reversible):** Sandboxed `W^X` `WASIp2` execution (`0` ambient authority), speculative KV forks, and bounded read-only simulations. Auto-allowed inside `MemoryMax` and timeout envelopes.
* **Tier 3 (Standing Policy):** Scoped, rate-limited, expiring grants (e.g., `crucible-host flr-gate` on `49:00.0`, overnight Tier 1–3 oracle-gated consolidation, bounded `fieldsmith-mcp` sweeps) with a live kill-switch and full audit trail.
* **Tier 4 (Irreversible, Physical, or Constitutional):** Promoting a distilled `LoRA`, modifying a named app's Canonical Replay Ledger constitution, changing host `/etc`/udev/bootloader config, flashing device firmware, sending outbound email, or actuating physical machines (CNC, drones, power). Always explicit per-action human approval, surfaced on desktop (`mutiny`) or mobile (`Haven` consent sheet).

### Email & Banking Trust Boundaries
Daily-driver workflows introduce untrusted external text and high-consequence financial sessions that require structural invariants enforced in code rather than prompt instructions:
* **Untrusted Data Taint (`UntrustedExternal`):** Every branch in the CoW state tree carries taint provenance. Ingesting external content (such as email bodies from a read-only Maildir bridge) marks the branch `UntrustedExternal`; child `fork_branch()` calls inherit taint automatically while `rollback_branch()` to an untainted ancestor restores clean state. A tainted branch is structurally denied Tier 3 standing-policy actuators and Tier 4 irreversible actions (`TaintEscalationDenied`), while Tier 2 reversible work (such as drafting a reply inside the CoW branch) stays isolated with zero external side effects.
* **Digest-Bound Tier 4 Send Approval (`email:send`):** Crucible holds zero raw email credentials. Any outbound `email:send` action requires a single-use Tier 4 human approval token cryptographically bound to `sha256(recipient || "\0" || subject || "\0" || body)`; modifying even one byte of the recipient, subject, or body rejects the token (`ApprovalDigestMismatch`).
* **Non-Overridable Banking-Origin Deny-List:** Authenticated banking sessions and hardware 2FA remain strictly on Plane A (the normal Linux browser). Banking and payment origins (with subdomain, case, port, and punycode normalization) are compiled into a hard deny-list at the Bridge layer (`OriginHardBlocked`) that neither the model, Tier 3 standing policies, nor Tier 4 approval tokens can override.
* **Read-Only `W^X` `WASIp2` Financial Statement Analysis:** Optional analysis of exported CSV/OFX statements runs strictly read-only inside `crucible-runtime`'s hardware `W^X` `WASIp2` sandbox (`0` network imports, `0` filesystem imports, `0` `rwxp` mappings).

---

## 6. Growth Seams Baked Into Horizons 1–4

To keep future base-model and hardware jumps a clean swap rather than a runtime rewrite:
1. **Pure `no_std` Rust + targeted inline AVX-512 ASM:** Inspired by `llm.asm`'s zero-bloat ethos without coupling to its pure-NASM CPU codebase.
2. **Backend- and model-agnostic tensor execution:** Grouped MoE, hybrid SSM/attention, `NVFP4`/`FP8`/`Q4_K` quant primitives, and `MTP` speculative heads expressed over a swappable Compute Limb trait (`GB202` `sm_120` first, other accelerators/peers behind the same contract).
3. **First-class hybrid state trees:** Content-addressed copy-on-write snapshots across both attention KV blocks and recurrent SSM states.
4. **In-loop deterministic verifiers:** Constrained decoding + `< 100 µs` `WASIp2` execution + `< 1 s` `KVM` fault traps as siblings inside the generation loop.
5. **Typed multimodal & slab inputs:** Prompt streams carry token spans, vision/audio patch tensors (`mmproj`), or hugepage binary handles fed from any registered Bridge rather than UTF-8-only strings.
6. **Capability routing & hot `LoRA` deltas:** Route across local fast/deep models, peer compute limbs, and optional remote escalation behind the same `MCP`/`HTTPS` wire contract, with zero-copy low-rank adapter hooks and verified trajectory logging in `forge/`.

---

## 7. Immutable Contracts Across Every Horizon

1. **The Wire Contract (`MCP` + `HTTPS`):** Plane A clients and sibling workshop organs talk to the substrate strictly over versioned `MCP` JSON-RPC and `HTTPS`. Swapping `llama-server` (Horizon 1) for the native `crucible` runtime (Horizon 3/4) requires zero client changes.
2. **The Artifact Contract (`WASIp2` + WebGPU + Living Sigils + Open Weights + AGPL-3.0):** Persistent utilities, simulations, and UIs exported by the substrate run unmodified on standard Linux, macOS, Windows, Android (`Haven`), and browser runtimes. Portable tools can also be minted as self-contained **Living Sigil** `.png` Capability Capsules: a lossless `crCb` chunk carries the cryptographically sealed bundle (`Canonical Replay Ledger`, `CapabilityManifest`, `ComputeEnvelope`, standalone CSP-locked HTML, and `W^X` `WASIp2` binary) for offline wake with static pre-wake import auditing, while a Reed-Solomon `RS(48,32)` visual hash ring baked into the artwork survives lossy recompression and a standard hyperlink plus QR code lets non-Crucible browsers open the standalone HTML tool directly.
3. **The Hardware Isolation Contract:** Headless `GB202` operation (local display stays on `79:00.0`), independent PSU budgets respected (`3 × 575 W` stock envelopes safe with external eGPU PSUs), `MemoryMax`-bounded host builds, hardware `W^X` enforcement on all synthesized code pages, and tested `FLR` + USB4 tunnel stability remain active in every horizon.
4. **The Verified Trajectory Contract (`forge/trajectories/`):** All training/distillation logs are captured from day one in one canonical multi-turn JSONL schema (`system` -> `user` -> `assistant(reasoning + tool_calls)` -> `tool(symbolized, <= 8 KiB)` -> `assistant`) stamped with a machine-written `oracle` verdict (`verifier`, `passed`, `metrics`, `git_rev`, `artifact_sha256`), capturing both verified `(error -> diagnosis -> fix)` recoveries and `(rejected_fork, accepted_fork)` preference pairs with secrets scrubbed at write time. Unverified outputs and flattened single-turn Q&A summaries never enter `LoRA` or draft-head training sets.

---

## 8. Repository Layout

```text
host/        # Thin Linux supervisor scripts: USB4/TB5 ReBAR resize, tenancy masks, vfio-pci & FLR harness
bindgen/     # Pinned open-gpu-kernel-modules + GB202 GSP-RM header extractor (single locked version)
crucible/    # Core no_std Rust + inline AVX-512 engine: GSP init, GPFIFO/QMD, hybrid state tree, WASIp2 host
forge/       # Plane C serving configs, sm_120 kernel pipelines, and bit-exact parity harnesses (V1..Vn)
artifacts/   # Validated portable outputs: WASIp2 .wasm tools, standalone WebGPU bundles, MCP schemas
```

`host/` stays deliberately small and boring; `bindgen/` isolates NVIDIA firmware churn behind a single version-locked generator; `crucible/` holds zero-bloat permanent systems code; and `forge/` enforces numbered `V1..Vn` empirical parity reports before any capability migrates into daily use.
