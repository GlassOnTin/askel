# B1.2 Safe Test Strategy (msi-z790)

Operator runbook for [Gate B1.2](baremetal-gates.md) on the local `msi-z790`
workstation: `ASKEL.EFI` under QEMU OVMF with a live `vfio-pci` RTX 5090,
without risking the host boot. Every host fact below was verified on
2026-12-12 with read-only commands; the pre-flight section re-verifies them at
run time.

Gate B1.2 pass criteria (from `docs/baremetal-gates.md`):

- GPU discovered via ACPI `MCFG` ECAM, not legacy `0xCF8` I/O alone.
- `FSP -> GSP-RM 595.99.02` boot.
- Full `V31` gate: `7/7` bit-exact production `qwen4_sm120.cubin` `QMDV05_00`
  kernels plus hardware `0xCAB5` VRAM-to-VRAM CoW SSM fork/rollback.
- `3/3` consecutive runs.
- `0/0/0` PCIe AER delta (correctable/nonfatal/fatal).

## Kernel constraint

The running kernel is `7.0.0-38-generic`. It is the only sanctioned boot
target on this machine:

- `7.0.0-42` and `7.0.0-44` are installed but do not boot. Journal evidence:
  boot `-3` (2026-12-01 22:19) ran `7.0.0-44-generic` and the journal ends
  5 seconds after boot. No boot in the journal ever ran `-42` despite its
  vmlinuz/initrd being installed.
- GRUB default is explicitly pinned to `7.0.0-38-generic`
  (`GRUB_DEFAULT="gnulinux-advanced-...>gnulinux-7.0.0-38-generic-advanced-..."`
  in `/etc/default/grub`) with `GRUB_TIMEOUT=0` and hidden style, so an
  unplanned reboot recovers to `-38` without interaction.

Rules for this runbook:

1. Never remove the `-38` kernel.
2. Never change `GRUB_DEFAULT` or the GRUB timeout.
3. Prefer zero host reboots. B1.2 executes entirely inside QEMU; nothing in
   this procedure requires a host reboot.
4. If a host reboot becomes unavoidable (recovery ladder, last resort),
   verify `uname -r` equals `7.0.0-38-generic` before proceeding.

## Verified host facts (2026-12-12)

| Fact | Value |
| --- | --- |
| Host | `msi-z790`, Ubuntu 26.04.1 LTS |
| Running kernel | `7.0.0-38-generic` (known-good; `-42`/`-44` do not boot) |
| Installed kernels | `-28`/`-29`/`-30`/`-31`/`-38`/`-44` (modules); vmlinuz for `-30`/`-38`/`-42` |
| GRUB default | Pinned to `7.0.0-38-generic`, `GRUB_TIMEOUT=0` hidden |
| Kernel cmdline | `iommu=pt` active; `pcie_aspm.policy=performance`, `rcu_nocbs=all`, `preempt=full`; no `vfio-pci.ids=` (binding is runtime sysfs, no reboot needed) |
| GPUs | 3x RTX 5090 (GB202 `10de:2b85`): `01:00.0` (card0), `19:00.0` (card2), `49:00.0` (card3). Display: AMD Granite Ridge iGPU `79:00.0` (card1, driver `amdgpu`). No 5090 is console-critical |
| GPU occupancy at verification | All three 5090s bound to `nvidia`; systemd user unit `llama-qwen.service` active and serving; `comfyui.service` inactive; `nvidia-persistenced` active; `ollama.service` active but holds no VRAM |
| Topology | `01:00.0` internal Gen5 x16 (BAR1 already 32 GiB); `19:00.0` and `49:00.0` behind JHL9480 USB4/TB5 docks (`49:00.0` under `12:01.0`). B1.2 target stays `0000:49:00.0`, the established V31/VFIO baseline (IOMMU group 22, `reset_method = "flr bus"`) |
| IOMMU/VFIO | `vfio`, `vfio_pci`, `vfio_iommu_type1` loaded; group 22 intact for `0000:49:00.0`; 0 devices bound at verification time, so `/dev/vfio/22` does not exist yet (the per-group node appears once the device binds). `host/udev/99-askel-vfio.rules` grants group `kvm` rw on `/dev/vfio/*` |
| QEMU tooling | `qemu-system-x86_64` 10.2.1; OVMF 4M pair at `/usr/share/OVMF/OVMF_CODE_4M.fd` + `OVMF_VARS_4M.fd`; `mtools`/`mcopy`/`mkfs.fat` present |
| Firmware bundle | **Absent.** `.cache/gb202-fw-bundle.bin` does not exist, and every `gb202-fw-bundle.bin` under `target/efi-runs/` is the 8192-byte synthetic bundle the V67/V68 gates stage. The real bundle (`ASKEL_FW_BUNDLE_V4`, 75,214,848 B per V31.md) must be regenerated. See prerequisites |
| qwen4 cubin | `target/qwen4_sm120.cubin` present but drifted since V31: 3,100,792 B (Dec 7) vs the 1,678,576 B / `aea0fc77...` recorded in V31.md. Record fresh SHA-256s; never reuse V31-era hashes |
| Locked memory | `ulimit -l` already `unlimited` in the operator shell at verification time |

These are a snapshot. The pre-flight checks below re-verify each item at run
time.

## Boot-safety invariants

1. Never touch `/boot/efi`, `efibootmgr`, GRUB config, or installed kernels.
   B1.2 executes entirely inside QEMU.
2. All UEFI execution uses a synthetic ESP image and a disposable OVMF VARS
   copy under `target/efi-runs/<dir>/` (the V68 pattern). No host disk
   passthrough; no NVRAM writes outside the disposable VARS file.
3. The guest console comes from QEMU's default virtual VGA. With `rombar=0`
   the passed-through 5090 exposes no OVMF GOP, so the EFI's display-protection
   logic sees the virtual VGA as the protected display and the 5090 as the
   sole unprotected GB202 compute target. The harness omits `target_bdf=`
   from the staged `boot.cfg` after staging: the host BDF `0000:49:00.0` can
   never match inside the guest (a PCI devfn is 5 bits, so `0x49` > 31 does
   not exist on any guest bus), and QEMU assigns the passed-through device
   its own BDF (empirically `00:02.0`, the first free bus-0 slot). With no
   `target_bdf` the EFI selects the sole unprotected GB202 itself. If
   debugging is needed, use the loopback-only gdbstub per `CONTRIBUTING.md`;
   never expose it beyond loopback.
4. The other two 5090s (`01:00.0`, `19:00.0`) and the iGPU (`79:00.0`) are
   untouched by this procedure.
5. The harness never binds or unbinds anything. Binding is an explicit,
   separate operator step (same division of labor as `kvm-run`/V31).

## Human-approval gate (required before the window)

`AGENTS.md` forbids autonomous stop/restart of resident GPU daemons. The
resident workload is the systemd **user** unit `llama-qwen.service`
(its `ExecStart` runs the local serve script — inspect with
`systemctl --user cat llama-qwen.service`; `Restart=on-failure`,
`Conflicts=comfyui.service`, drop-in `60-vision.conf` with `ENABLE_VISION=1`).
It was serving live inference traffic at verification time, so starting the
window is a human decision.

- It must be stopped explicitly: `systemctl --user stop llama-qwen.service`.
  An unbind-induced crash would auto-restart (`Restart=on-failure`) and fight
  the test.
- Confirm `comfyui.service` is inactive before proceeding.
- Alternative if serving must continue: apply the tenancy-mask drop-ins from
  `host/systemd/README.md` (`10-askel-mask.conf`, `CUDA_VISIBLE_DEVICES=0,1`
  hides GPU 2 = `0000:49:00.0`) to `fieldsmith-mcp.service` and
  `radio-translator`, and switch `llama-qwen` to a 2-GPU serving layout.
  Caveat: the current serve script targets 3 GPUs (`--tensor-split
  18,14,16`), so the mask requires a 2-GPU script variant. Default in this
  runbook: full stop.

## Prerequisites (hard blockers)

1. **Regenerate the real firmware bundle.** B1.2 needs the real
   `gb202-fw-bundle.bin` (GSP-RM `595.99.02` + qwen4 cubin, ~75 MB,
   gitignored), which is absent from this host. Regeneration:

   ```sh
   ./target/release/askel-bindgen pack-fw \
     --open-gpu-src <open-gpu-kernel-modules checkout at 595.99.02> \
     --qwen4-cubin target/qwen4_sm120.cubin \
     --out .cache/gb202-fw-bundle.bin
   ```

   `--open-gpu-src` is required and no `open-gpu-kernel-modules` checkout was
   found under `~/Code` at verification time. Locate or clone the 595.99.02
   tree first; `askel-bindgen verify-pin --open-gpu-src <DIR>` checks the pin.
2. **Decide the cubin question.** `target/qwen4_sm120.cubin` has drifted from
   the V31-recorded artifact (3,100,792 B vs 1,678,576 B). B1.2 requires the
   "bit-exact production `qwen4_sm120.cubin` `QMDV05_00` kernels". Record the
   SHA-256 of the cubin actually packed into the bundle and of the bundle
   itself in the evidence; if the drifted cubin is not the production
   artifact, restore the production one before packing.
3. **Green build.** `cargo build --release --workspace --locked` plus the EFI
   app: `cargo build --manifest-path askel/efi/Cargo.toml --release --locked
   --target x86_64-unknown-uefi`.

## Pre-flight checks

All read-only unless marked. Run from the repo root.

1. Kernel/GRUB unchanged:

   ```sh
   uname -r   # must equal 7.0.0-38-generic
   grep -E '^GRUB_DEFAULT|^GRUB_TIMEOUT' /etc/default/grub
   ```

2. Workload drained and approval obtained (see the approval gate above):

   ```sh
   systemctl --user is-active llama-qwen.service   # must print: inactive
   systemctl --user is-active comfyui.service      # must print: inactive
   ```

3. Target idle, no FD holders:

   ```sh
   ./target/release/askel-host audit --json
   ```

   `0000:49:00.0` must show zero compute apps and zero `/dev/nvidia*` FD
   holders. Lesson from V1.md: 21 blocking PIDs held `/dev/nvidia2` with
   *zero* compute apps; desktop-session FD holders block too. The tenancy
   gate is fail-closed: `askel-bind` refuses with exit 2 (`refused_busy`) and
   zero sysfs writes when anything occupies the target.

4. IOMMU group and topology:

   ```sh
   readlink /sys/bus/pci/devices/0000:49:00.0/iommu_group   # .../iommu_groups/22
   readlink /sys/bus/pci/devices/0000:49:00.0/driver        # .../nvidia before bind
   readlink /sys/bus/pci/devices/0000:79:00.0/driver        # .../amdgpu always
   ```

5. Locked-memory limit for the unprivileged QEMU run (vfio pins guest RAM):

   ```sh
   ulimit -l   # must be unlimited (or >= guest RAM); V31 used systemd-run --user --scope
   ```

6. QEMU tooling and artifacts, with fresh hashes recorded in the evidence:

   ```sh
   qemu-system-x86_64 --version
   ls -l /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_VARS_4M.fd
   sha256sum .cache/gb202-fw-bundle.bin target/qwen4_sm120.cubin
   ```

## Bind / run / release procedure

No repo tooling combines bind + run + release; sequence them explicitly. Root
steps use `sudo` (or `pkexec`, per V2.md); the run step is unprivileged
(`kvm` group + the `99-askel-vfio.rules` udev rule, per V3.md).

1. Drain (mutating, needs the approval gate):

   ```sh
   systemctl --user stop llama-qwen.service
   ```

2. Confirm idle:

   ```sh
   ./target/release/askel-host audit --json
   ```

3. Bind the target (mutating):

   ```sh
   sudo ./target/release/askel-host askel-bind --bdf 0000:49:00.0 --rebar-gib 32
   ```

   The bind sequence (`host/src/ops.rs`): unbind the target and companion
   functions (e.g. `49:00.1` audio), optional `resource1_resize` while
   unbound, modprobe `vfio-pci`, bind, verify. After binding, `/dev/vfio/22`
   appears with `root:kvm 0660`.

4. Run the gate (unprivileged, KVM required; vfio is rejected under TCG):

   ```sh
   ./target/release/askel-v71-verify \
     --fw-bundle .cache/gb202-fw-bundle.bin \
     --artifact-dir target/efi-runs/b12-<date>
   ```

   `3/3` consecutive cold boots of `ASKEL.EFI` under QEMU OVMF with the
   vfio 5090 attached. The harness refuses cleanly (exit non-zero, no QEMU
   spawn) unless `0000:49:00.0` is bound to `vfio-pci` and `0000:79:00.0` is
   on `amdgpu`. It never binds or unbinds anything itself. Staging uses the
   real bundle with `--require-gpu --require-v31`, so the receipt's own
   `status` field gates the GB202 attempt and the V31 stage; after staging,
   the harness rewrites `esp/EFI/askel/boot.cfg` to drop `target_bdf=` (the
   host BDF is unreachable in-guest; see invariant 3) before the ESP image
   is built, and retains the rewritten copy as authoritative.

5. Release the target (mutating):

   ```sh
   sudo ./target/release/askel-host askel-release --bdf 0000:49:00.0
   ```

   Reverses the bind and polls `nvidia-smi` up to 10 s for re-enumeration.

6. Restore the workload (mutating, needs approval to have started it this way):

   ```sh
   systemctl --user start llama-qwen.service
   nvidia-smi   # health check: all three 5090s enumerated
   ```

7. Record evidence: the bundle lands under
   `target/efi-runs/<dir>/` (`manifest.json` schema `askel.efi.run.v1`,
   `SHA256SUMS.txt`, serial logs, screenshots, exact argv). Write
   `forge/verification/V71.md` in house style before landing, and update
   `docs/baremetal-gates.md` B1.2 status only once the evidence exists.

## Pass criteria (B1.2)

Per run, asserted from the receipt and serial log:

- `mcfg_segments >= 1` and a non-zero `mcfg_ecam0` (MCFG ECAM discovery, not
  `0xCF8` alone).
- `gb202_attempted = true`, `gb202_gsp_init_done = true` (FSP -> GSP-RM
  `595.99.02`).
- `gb202_stage_b`, `gb202_stage_c`, `gb202_stage_d_v31` all true (`V6`/`V7`/
  `V31`: `7/7` bit-exact `QMDV05_00` kernels + hardware `0xCAB5` CoW SSM
  fork/rollback, with `gb202_cow_fork_ns`/`gb202_cow_rollback_ns` recorded).
- `3/3` consecutive runs pass.
- `0/0/0` AER delta, snapshotted before/after with the `v31_verify.rs`
  `read_aer_total`/`snapshot_aer` pattern over `aer_dev_{correctable,
  nonfatal,fatal}`.
- Post-run VRAM `0 MiB` on every `nvidia-smi`-enumerated GPU. The vfio-bound
  target is not enumerated by `nvidia-smi`, so this check proves the run
  never touched the other two 5090s.

## Recovery ladder

If the guest wedges the GPU or QEMU dies mid-run, in order:

1. Kill the QEMU process (the harness's `ChildGuard` does this on timeout;
   kill manually if it is somehow still running).
2. Function-level reset:

   ```sh
   sudo ./target/release/askel-host flr-gate --bdf 0000:49:00.0 --cycles 1
   ```

   (or the manual sysfs equivalent:
   `echo 1 | sudo tee /sys/bus/pci/devices/0000:49:00.0/reset`). V2.md:49
   historically used `--cycles 20` for a stability proof; 1 cycle is the
   recovery minimum.
3. Release back to nvidia:

   ```sh
   sudo ./target/release/askel-host askel-release --bdf 0000:49:00.0
   ```

4. Last resort: host reboot. It lands on `7.0.0-38-generic` per the pinned
   GRUB default. After reboot: `uname -r` check, `nvidia-smi` health check
   (all three 5090s), then restart the workload.

## Rollback

Every host mutation is runtime-reversible: sysfs bind/unbind, and the ReBAR
resize is a documented step of the bind sequence (`host/src/ops.rs`). Nothing
is persisted to disk or firmware: the ESP and OVMF VARS are synthetic copies
under `target/`, and no host EFI variable is written.

## Scope limits

- This runbook covers B1.2 only. B3.1 (native motherboard UEFI boot of
  `ASKEL.EFI`) remains human-gated and out of scope.
- Live execution is deferred to a human-approved window. The `askel-v71-verify`
  harness skeleton lands with this strategy; its refusal path is testable
  without a GPU, its happy path is not.
- Gate registry and other stages: `docs/baremetal-gates.md`.