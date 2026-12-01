# `bindgen/` — Version-Pinned `GB202` GSP-RM Extraction Boundary

This crate isolates NVIDIA GSP-RM ABI churn behind a single version-locked pin (`VISION.md` §4 Horizon 2). Rather than hand-maintaining C/Rust RPC headers that drift across driver releases, `crucible/` consumes bindings generated strictly against one locked `open-gpu-kernel-modules` tag paired with its matching signed GSP firmware digest.

## Locked Target Pin (Observed on `msi-z790`)

| Field | Locked Value |
| :--- | :--- |
| **Driver release** | `595.99.02` (`nvidia-driver-595-open`, `Dual MIT/GPL`) |
| **Target silicon** | `GB202` (`NVIDIA GeForce RTX 5090`, PCI `0x10de:0x2b85`, `NV_FIRMWARE_CHIP_FAMILY_GB20X`) |
| **Signed GSP image** | `/lib/firmware/nvidia/595.99.02/gsp_ga10x.bin` |
| **Firmware size** | `72,873,968` bytes |
| **Firmware SHA-256** | `f2848c5da315a636a4b03945b9edebb762eda2140df750ce2cf140b9d4b19fc3` |
| **Firmware mapping proof** | `/usr/src/nvidia-595.99.02/common/inc/nv-firmware.h` maps `NV_FIRMWARE_CHIP_FAMILY_GB20X` -> `"gsp_ga10x"` |

Companion file present on disk (not used by `GB202`):
- `/lib/firmware/nvidia/595.99.02/gsp_tu10x.bin` (`30,077,824` bytes, SHA-256 `be2d93637db645dcf9c36bddb69be8cef53cb718eb7692b750ca4c3742a57812`).

## Local Disk Inventory vs. Horizon 2 Requirement

* **Already present on `msi-z790`:**
  - Signed `595.99.02` `GB202` GSP ELF firmware at `/lib/firmware/nvidia/595.99.02/gsp_ga10x.bin` (verified by `crucible-bindgen verify-pin`).
  - Ubuntu DKMS wrapper headers under `/usr/src/nvidia-595.99.02/` (`common/inc/nv-firmware.h`, `common/inc/nv-ioctl.h`, `nvidia-uvm/hwref/blackwell/gb100/dev_fault.h`).
  - `clang` (`/usr/bin/clang`) available for future `libclang`-based header parsing.
* **Not present in the Ubuntu DKMS package (required in Horizon 2):**
  - Ubuntu's `nvidia-kernel-source-595-open` ships pre-linked `/usr/src/nvidia-595.99.02/nvidia/nv-kernel.o_binary` rather than the full upstream RM source tree.
  - Horizon 2 will fetch/vendor the exact matching upstream `NVIDIA/open-gpu-kernel-modules` `595.99.02` tag to extract:
    1. `src/nvidia/inc/kernel/gpu/gsp/` and `src/nvidia/arch/nvalloc/common/inc/gsp/` — GSP boot arguments (`GspSystemInfo`, `GSP_VF_INFO`, `LIBOS_MEMORY_REGION_INIT_ARGUMENTS`), RPC ring headers (`rpc_message_header_v`), and message opcodes (`NV_VGPU_MSG_FUNCTION_*`).
    2. `src/common/sdk/nvidia/inc/ctrl/` — RM control call parameter structs (`NV2080_CTRL_*`, `NV0080_CTRL_*`, `NVA06F_CTRL_*`).
    3. `src/common/sdk/nvidia/inc/class/` — Blackwell `sm_120` compute / `GPFIFO` / `QMD` / doorbell class definitions (`cl*` headers).
    4. `src/nvidia/generated/` — RPC struct serialization wrappers (`g_rpc-structures.h`).

## Usage (Horizon 0 Read-Only Pin Check)

```bash
cargo run --release -p crucible-bindgen -- verify-pin
```
