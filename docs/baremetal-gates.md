# Askel Bare-Metal Transition Gates (Route A to Route B)

This document defines the pre-registered engineering gates for moving from a host-OS Askel installation to a selectable GRUB / UEFI boot target:

- **Route A (Thin-Linux Appliance):** Dedicated GRUB / UEFI boot target (`askel.target`) that boots the host Linux kernel directly into `askel` on `tty1` with zero desktop environment, retaining Linux NVMe, filesystems, `bwrap`, and USB4/Thunderbolt connection management.
- **Route B (Native UEFI `ASKEL.EFI`):** Standalone `x86_64-unknown-uefi` PE/COFF image booted directly by UEFI firmware or GRUB `chainloader`, with zero Linux kernel, zero KVM, zero `nvidia.ko`, and zero `libcuda.so`.

Each stage is a strict go/no-go boundary. No stage may modify `/boot/efi` or attempt bare-metal UEFI boot until every preceding gate passes with recorded receipts.

---

## Stage 0: Route A Proven on Real Hardware (`V33`)

Goal: prove a reversible, zero-desktop GRUB boot mode that runs the full Askel stack on `tty1`.

Status: `V33` CLI (`askel-host boot-status`, `boot-install`, `boot-uninstall`) and pre-write validators (`systemd-analyze verify` + `grub-script-check`) are implemented and verified under dry-run and staged `--root-dir` runs ([V33.md](../forge/verification/V33.md)); live GRUB reboot sign-off into `askel.target` is pending human reboot.

| Gate | Requirement | Pass Criterion |
| :--- | :--- | :--- |
| **A1** | Reversible GRUB + `askel.target` install | `askel-host boot-install --dry-run` passes `systemd-analyze verify` (`0` errors) and `grub-script-check` (`0` errors). Selecting the GRUB **Askel Appliance** entry boots into `askel` on `tty1` with `0` X11/Wayland/desktop processes, `tty2`-`tty6` and SSH active as escape hatches, and the default OS entry unchanged. |
| **A2** | Full appliance stack + clean uninstall | Inside `askel.target`: `askel doctor`, CPU `askel demo --auto` (`0 MiB` VRAM), multi-GPU `125B` mode, and `askel-v31-verify` on the isolated `vfio-pci` GPU all pass. `askel-host boot-uninstall` removes Askel unit and GRUB files cleanly with zero residue. |

---

## Stage 1: Native `ASKEL.EFI` Proven Under QEMU OVMF UEFI

Goal: prove the entire `x86_64-unknown-uefi` boot path in a virtual UEFI machine before touching any real host EFI System Partition (ESP).

Status: **Gate B1.1** passed a forced QEMU/OVMF KVM run at commit `16d3d7a` with `4608 MiB` RAM, a `1280×800` GOP console, ESP file loading, MCFG/ECAM discovery, ExitBootServices, a greater-than-4-GiB RAM canary, `3/3` trap recoveries, NVRAM receipt persistence, and staged safety/uninstall checks ([V67 backfilled receipt](../forge/verification/V67.md)). A 2026-12-11 GMKtec M6 Ultra run verified physical motherboard boot and gate completion outside QEMU, with the verdict read back on-panel by the companion `askel-receipt-viewer` ([V69](../forge/verification/V69.md)). **Gate B1.2** (`GB202` `V6`/`V7`/`V31` under OVMF with a physical VFIO GPU) remains pending: the operator runbook is [b12-safe-test-strategy.md](b12-safe-test-strategy.md) and the `askel-v71-verify` harness has landed with its refusal path verified, but the live `3/3` GPU run awaits a human-approved window.

V68 adds a shared runner with retained pass/fail bundles, serial stage logs, screenshots, exact input images, and an optional loopback QEMU gdbstub. Use the [EFI development and recording guide](../CONTRIBUTING.md#efi-development-and-recording) and see the [V68 evidence](../forge/verification/V68.md). These are QEMU/OVMF development aids, not deterministic VM replay and not evidence for B1.2 or any physical-firmware gate.

| Gate | Requirement | Pass Criterion |
| :--- | :--- | :--- |
| **B1.1** | UEFI GOP console, memory map, and `ExitBootServices` | `ASKEL.EFI` boots under QEMU OVMF, loads `gb202-fw-bundle.bin` from a FAT32 disk image via UEFI `SimpleFileSystem`, renders a readable text console directly to the UEFI GOP linear framebuffer (no serial cable required), parses the `> 4 GiB` physical memory map and ACPI `MCFG`, calls `ExitBootServices()`, loads Askel page tables + IDT, passes `#DE`/`#UD`/`#PF` trap self-tests, and exits cleanly. |
| **B1.2** | ACPI `MCFG` ECAM + real Blackwell silicon under OVMF | Under QEMU OVMF with a live `vfio-pci` RTX 5090 (`BAR1 = 32 GiB`), `ASKEL.EFI` discovers the GPU via ACPI `MCFG` ECAM (not legacy `0xCF8` I/O alone), boots `FSP -> GSP-RM 595.99.02`, and passes the full `V31` gate (`7/7` bit-exact production `qwen4_sm120.cubin` `QMDV05_00` kernels + hardware `0xCAB5` VRAM-to-VRAM CoW SSM fork/rollback) across `3/3` consecutive runs with `0/0/0` PCIe AER delta. |

---

## Stage 2: Real-Hardware Pre-Flight Safety Rails

Goal: eliminate bricking or blind-hang risk before the first native UEFI boot on real silicon.

Status: **Gates B2.1 & B2.2** host safety tooling (`askel-host efi-status`, `efi-stage`, `efi-bootnext`, `efi-receipt`, and `efi-uninstall`) is implemented and exercised under staged ESP + OVMF NVRAM runs ([V67](../forge/verification/V67.md)), including passive Secure Boot detection, active display-GPU collision rejection, isolated `EFI/askel/` staging (`host_loaders_untouched = true`), a 120 s pre-ExitBootServices watchdog, post-ExitBootServices `AskelReceipt` persistence under OVMF, and `zero_residue = true` uninstall. Live `/boot/efi/EFI/askel/` staging and motherboard `BootNext` reboot (**Gate B3.1**) remain human-gated. A bounded post-ExitBootServices completion/panic reset is implemented and verified under QEMU/OVMF ([V70](../forge/verification/V70.md)): injected panic and trap faults run a bounded reset ladder (TSC-bounded UART drain, 8042 keyboard pulse, terminal triple fault) and the guest re-enters `ASKEL.EFI` without host intervention; the normal completion path is unchanged and emits no ladder events. Real-firmware reset behavior remains unverified and physical sign-off is human-gated under B3.1.

| Gate | Requirement | Pass Criterion |
| :--- | :--- | :--- |
| **B2.1** | Multi-GPU enumeration & display preservation | `ASKEL.EFI` enumerates multi-bus host PCIe topology without touching the active display GPU (preserving the live GOP framebuffer on DisplayPort/HDMI for console output) and binds strictly to the target internal PCIe Gen 5 x16 compute GPU (`BAR1 = 32 GiB` assigned by firmware). |
| **B2.2** | Non-destructive `BootNext` & persistent receipt capture | Install `ASKEL.EFI` and `gb202-fw-bundle.bin` only inside an isolated `/boot/efi/EFI/askel/` directory (never modifying the host OS loader). Trigger first boots via one-shot `efibootmgr --bootnext` or manual BIOS boot menu / GRUB `chainloader` so any reset automatically returns to the host OS. Write a structured telemetry receipt (UEFI NVRAM variable or pre-allocated log buffer) readable after reboot. A bounded post-ExitBootServices completion/panic reset is implemented and verified under QEMU/OVMF with injected faults ([V70](../forge/verification/V70.md)); real-firmware sign-off remains human-gated. |

---

## Stage 3: First Zero-Linux Bare-Metal Silicon Proof

Goal: prove live Blackwell compute and hardware CoW state management directly out of motherboard UEFI firmware.

| Gate | Requirement | Pass Criterion |
| :--- | :--- | :--- |
| **B3.1** | Bare-metal `QMDV05_00` on internal PCIe Gen 5 x16 GPU | Boot `ASKEL.EFI` directly from UEFI firmware (BIOS boot menu or GRUB `chainloader`) with zero Linux kernel, zero KVM, zero `nvidia.ko`, and zero `libcuda.so`. Live GOP monitor output and post-reboot telemetry receipt confirm `V6` (`Xid 31` fault recovery), `V7` (`2 MiB` large-page bulk DMA), and `V31` (`7/7` bit-exact production `qwen4_sm120.cubin` `QMDV05_00` kernels + hardware `0xCAB5` CoW SSM fork/rollback) all PASS, followed by clean reboot back to the host OS. |

---

## Stage 4: Bare-Metal Autonomy Threshold (Optional, Post-B3.1)

Route B becomes a standalone compute/inference boot mode rather than a verification proof only after all three gates below pass:

| Gate | Requirement | Pass Criterion |
| :--- | :--- | :--- |
| **B4.1** | P-state clock boost (`P8` to `P0`) | Invoke `NV2080_CTRL_CMD_PERF_*` so bare-metal silicon runs at full `P0` SM and GDDR7 clocks rather than idle boot clocks. |
| **B4.2** | Bare-metal GGUF loading + token parity | Load a GGUF into host DDR5 (via UEFI `SimpleFileSystem` prior to `ExitBootServices()` or a minimal `#![no_std]` NVMe submission/completion queue driver) and match `llama.cpp` `16/16` greedy tokens on bare metal. |
| **B4.3** | Minimal interactive I/O | Add a minimal xHCI USB keyboard driver paired with the GOP text console (only required for interactive typing in zero-Linux mode; otherwise Route A remains the daily-driver workstation shell and Route B serves as the dedicated bare-metal compute kernel). |

---

## ARM64 Companion Track: Raspberry Pi 5 (`BCM2712` + `RP1`, `tryboot.txt`)

Raspberry Pi 5 (`BCM2712` C1 and D0 steppings, including 16 GB boards) uses the factory SPI EEPROM's hardware-backed one-shot `/boot/firmware/tryboot.txt` (`sudo reboot "0 tryboot"`) rather than archived community `EDK2` ports, so `/boot/firmware/config.txt` and `/boot/firmware/cmdline.txt` remain untouched and any reset returns automatically to Raspberry Pi OS:

| Gate | Requirement | Pass Criterion |
| :--- | :--- | :--- |
| **P1** | Cortex-A76 `SDOT` + `16 KiB`-page runtime parity | `askel` (`aarch64-unknown-linux-gnu`, `0` strong `GLIBC_2.35+` symbols) passes `askel doctor`, `askel tour --no-gfx` (`6/6`), `askel hw` (passive `ARM64 NEON+SDOT`, `Hailo-10H`, `VideoCore VII V3D`, `ttyAMA*`), `quant_k` `SDOT` parity tests, and resident CoW KV-snapshot save/wake on a live `PAGESIZE=16384` Pi 5. |
| **P2** | Unprivileged `/dev/kvm` bare-metal `askel_2712.img` proof | `askel/pi5-kernel` (`aarch64-unknown-none` -> `askel_2712.img`, valid `0x644d5241` `ARM\x64` header) passes `askel-host pi-kvm-run` on live BCM2712 Cortex-A76 silicon (`EL1` 39-bit identity MMU, FDT `.dtb` parse, `2/2` `VBAR_EL1` `SVC64`+`UDF` trap recovery, bit-exact `SDOT`, and `8×16` linear framebuffer glyph rendering). |
| **P3** | Reversible `tryboot.txt` appliance & bare-metal staging | `askel-host pi-boot-install` (`--pi-mode appliance` and `--pi-mode baremetal`) stages `tryboot.txt` without modifying `config.txt` or `cmdline.txt`, passes `systemd-analyze verify`, and `pi-boot-uninstall` removes staged files with `zero_residue = true`. Live `sudo reboot "0 tryboot"` sign-off is human-gated. |

---

## Scope & Hardware Notes

- **External USB4 / Thunderbolt GPUs:** Under Route A, the Linux USB4 Connection Manager enumerates and maintains PCIe tunnels automatically. Under Route B, external USB4 GPUs remain visible after `ExitBootServices()` only if firmware pre-boot PCIe tunneling persists across handoff; otherwise a bare-metal USB4 NHI connection manager is required.
- **No firmware redistribution:** `gb202-fw-bundle.bin` embeds vendor-signed `595.99.02` firmware built locally via `askel-bindgen pack-fw` and is never committed to the repository.
