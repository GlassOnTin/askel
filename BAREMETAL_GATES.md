# Crucible Bare-Metal Transition Gates (Route A to Route B)

This document defines the pre-registered engineering gates for moving from a host-OS Crucible installation to a selectable GRUB / UEFI boot target:

- **Route A (Thin-Linux Appliance):** Dedicated GRUB / UEFI boot target (`crucible.target`) that boots the host Linux kernel directly into `crucible` on `tty1` with zero desktop environment, retaining Linux NVMe, filesystems, `bwrap`, and USB4/Thunderbolt connection management.
- **Route B (Native UEFI `CRUCIBLE.EFI`):** Standalone `x86_64-unknown-uefi` PE/COFF image booted directly by UEFI firmware or GRUB `chainloader`, with zero Linux kernel, zero KVM, zero `nvidia.ko`, and zero `libcuda.so`.

Each stage is a strict go/no-go boundary. No stage may modify `/boot/efi` or attempt bare-metal UEFI boot until every preceding gate passes with recorded receipts.

---

## Stage 0: Route A Proven on Real Hardware (`V33`)

Goal: prove a reversible, zero-desktop GRUB boot mode that runs the full Crucible stack on `tty1`.

Status: `V33` CLI (`crucible-host boot-status`, `boot-install`, `boot-uninstall`) and pre-write validators (`systemd-analyze verify` + `grub-script-check`) are implemented and verified under dry-run and staged `--root-dir` runs ([V33.md](forge/verification/V33.md)); live GRUB reboot sign-off into `crucible.target` is pending human reboot.

| Gate | Requirement | Pass Criterion |
| :--- | :--- | :--- |
| **A1** | Reversible GRUB + `crucible.target` install | `crucible-host boot-install --dry-run` passes `systemd-analyze verify` (`0` errors) and `grub-script-check` (`0` errors). Selecting the GRUB **Crucible Appliance** entry boots into `crucible` on `tty1` with `0` X11/Wayland/desktop processes, `tty2`-`tty6` and SSH active as escape hatches, and the default OS entry unchanged. |
| **A2** | Full appliance stack + clean uninstall | Inside `crucible.target`: `crucible doctor`, CPU `crucible demo --auto` (`0 MiB` VRAM), multi-GPU `125B` mode, and `crucible-v31-verify` on the isolated `vfio-pci` GPU all pass. `crucible-host boot-uninstall` removes all Crucible unit and GRUB files cleanly with zero residue. |

---

## Stage 1: Native `CRUCIBLE.EFI` Proven Under QEMU OVMF UEFI

Goal: prove the entire `x86_64-unknown-uefi` boot path in a virtual UEFI machine before touching any real host EFI System Partition (ESP).

| Gate | Requirement | Pass Criterion |
| :--- | :--- | :--- |
| **B1.1** | UEFI GOP console, memory map, and `ExitBootServices` | `CRUCIBLE.EFI` boots under QEMU OVMF, loads `gb202-fw-bundle.bin` from a FAT32 disk image via UEFI `SimpleFileSystem`, renders a readable text console directly to the UEFI GOP linear framebuffer (no serial cable required), parses the `> 4 GiB` physical memory map and ACPI `MCFG`, calls `ExitBootServices()`, loads Crucible page tables + IDT, passes `#DE`/`#UD`/`#PF` trap self-tests, and exits cleanly. |
| **B1.2** | ACPI `MCFG` ECAM + real Blackwell silicon under OVMF | Under QEMU OVMF with a live `vfio-pci` RTX 5090 (`BAR1 = 32 GiB`), `CRUCIBLE.EFI` discovers the GPU via ACPI `MCFG` ECAM (not legacy `0xCF8` I/O alone), boots `FSP -> GSP-RM 595.99.02`, and passes the full `V31` gate (`7/7` bit-exact production `qwen4_sm120.cubin` `QMDV05_00` kernels + hardware `0xCAB5` VRAM-to-VRAM CoW SSM fork/rollback) across `3/3` consecutive runs with `0/0/0` PCIe AER delta. |

---

## Stage 2: Real-Hardware Pre-Flight Safety Rails

Goal: eliminate bricking or blind-hang risk before the first native UEFI boot on real silicon.

| Gate | Requirement | Pass Criterion |
| :--- | :--- | :--- |
| **B2.1** | Multi-GPU enumeration & display preservation | `CRUCIBLE.EFI` enumerates multi-bus host PCIe topology without touching the active display GPU (preserving the live GOP framebuffer on DisplayPort/HDMI for console output) and binds strictly to the target internal PCIe Gen 5 x16 compute GPU (`BAR1 = 32 GiB` assigned by firmware). |
| **B2.2** | Non-destructive `BootNext` & persistent receipt capture | Install `CRUCIBLE.EFI` and `gb202-fw-bundle.bin` only inside an isolated `/boot/efi/EFI/crucible/` directory (never modifying the host OS loader). Trigger first boots via one-shot `efibootmgr --bootnext` or manual BIOS boot menu / GRUB `chainloader` so any reset automatically returns to the host OS. Include a bounded completion/panic reset timer and write a structured telemetry receipt (UEFI NVRAM variable or pre-allocated log buffer) readable after reboot. |

---

## Stage 3: First Zero-Linux Bare-Metal Silicon Proof

Goal: prove live Blackwell compute and hardware CoW state management directly out of motherboard UEFI firmware.

| Gate | Requirement | Pass Criterion |
| :--- | :--- | :--- |
| **B3.1** | Bare-metal `QMDV05_00` on internal PCIe Gen 5 x16 GPU | Boot `CRUCIBLE.EFI` directly from UEFI firmware (BIOS boot menu or GRUB `chainloader`) with zero Linux kernel, zero KVM, zero `nvidia.ko`, and zero `libcuda.so`. Live GOP monitor output and post-reboot telemetry receipt confirm `V6` (`Xid 31` fault recovery), `V7` (`2 MiB` large-page bulk DMA), and `V31` (`7/7` bit-exact production `qwen4_sm120.cubin` `QMDV05_00` kernels + hardware `0xCAB5` CoW SSM fork/rollback) all PASS, followed by clean reboot back to the host OS. |

---

## Stage 4: Bare-Metal Autonomy Threshold (Optional, Post-B3.1)

Route B becomes a standalone compute/inference boot mode rather than a verification proof only after all three gates below pass:

| Gate | Requirement | Pass Criterion |
| :--- | :--- | :--- |
| **B4.1** | P-state clock boost (`P8` to `P0`) | Invoke `NV2080_CTRL_CMD_PERF_*` so bare-metal silicon runs at full `P0` SM and GDDR7 clocks rather than idle boot clocks. |
| **B4.2** | Bare-metal GGUF loading + token parity | Load a GGUF into host DDR5 (via UEFI `SimpleFileSystem` prior to `ExitBootServices()` or a minimal `#![no_std]` NVMe submission/completion queue driver) and match `llama.cpp` `16/16` greedy tokens on bare metal. |
| **B4.3** | Minimal interactive I/O | Add a minimal xHCI USB keyboard driver paired with the GOP text console (only required for interactive typing in zero-Linux mode; otherwise Route A remains the daily-driver workstation shell and Route B serves as the dedicated bare-metal compute kernel). |

---

## Scope & Hardware Notes

- **External USB4 / Thunderbolt GPUs:** Under Route A, the Linux USB4 Connection Manager enumerates and maintains PCIe tunnels automatically. Under Route B, external USB4 GPUs remain visible after `ExitBootServices()` only if firmware pre-boot PCIe tunneling persists across handoff; otherwise a bare-metal USB4 NHI connection manager is required.
- **No firmware redistribution:** `gb202-fw-bundle.bin` embeds vendor-signed `595.99.02` firmware built locally via `crucible-bindgen pack-fw` and is never committed to the repository.
