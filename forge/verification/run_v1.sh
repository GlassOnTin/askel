#!/usr/bin/env bash
# Reproducible non-disruptive Horizon 0 V1 verification harness.
# Performs read-only sysfs/nvidia-smi discovery, ReBAR mathematical validation,
# tenancy refusal safety checks, dry-run gate verification, and bindgen pin checks.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HOST_BIN="$REPO_ROOT/target/release/crucible-host"
BINDGEN_BIN="$REPO_ROOT/target/release/crucible-bindgen"

echo "=== [V1.0] Workspace unit tests & release build (MemoryMax=16G) ==="
systemd-run --user --scope -p MemoryMax=16G bash -c "
  cd '$REPO_ROOT' &&
  cargo test --workspace &&
  cargo build --release --workspace
"

echo
echo "=== [V1.1] Live sysfs + NVIDIA discovery (audit) ==="
"$HOST_BIN" audit
AUDIT_JSON="$("$HOST_BIN" audit --json)"
python3 - <<'PY' "$AUDIT_JSON"
import json, sys
data = json.loads(sys.argv[1])
gpus = {d["bdf"]: d for d in data["pci_gpus"]}
for bdf in ("0000:01:00.0", "0000:19:00.0", "0000:49:00.0", "0000:79:00.0"):
    assert bdf in gpus, f"missing {bdf}"
assert gpus["0000:01:00.0"]["bar1"]["size_bytes"] == 32 * 1024**3
assert gpus["0000:01:00.0"]["current_link_width"] == 16
for egpu, port in (("0000:19:00.0", "0000:12:00.0"), ("0000:49:00.0", "0000:12:01.0")):
    assert gpus[egpu]["resource1_resize_mask_hex"] == "0x000000000000ffc0"
    bridges = {b["bdf"]: b for b in gpus[egpu]["upstream_bridges"]}
    assert port in bridges, f"missing upstream {port}"
    assert bridges[port]["pref64_window"]["size_bytes"] == 128 * 1024**3
nvs = {g["bdf"]: g for g in data["nvidia_gpus"]}
for bdf in ("0000:01:00.0", "0000:19:00.0", "0000:49:00.0"):
    assert nvs[bdf]["power_limit_w"] >= 575.0, f"{bdf} power < 575 W"
assert gpus["0000:79:00.0"]["driver"] == "amdgpu"
print("V1.1 JSON assertions: PASS")
PY

echo
echo "=== [V1.2] Mathematical ReBAR 32 GiB bridge-window proof ==="
"$HOST_BIN" rebar-plan
REBAR_JSON="$("$HOST_BIN" rebar-plan --json)"
python3 - <<'PY' "$REBAR_JSON"
import json, sys
data = json.loads(sys.argv[1])
assert data["all_feasible"] is True
by_bdf = {p["gpu_bdf"]: p for p in data["plans"]}
for bdf, exp_start, exp_end in (
    ("0000:49:00.0", "0x000000d000000000", "0x000000efffffffff"),
    ("0000:19:00.0", "0x000000b000000000", "0x000000cfffffffff"),
):
    p = by_bdf[bdf]
    assert p["feasible"] is True
    assert p["target_resize_shift"] == 15
    assert p["bar1_naturally_aligned"] is True
    assert p["bar3_naturally_aligned"] is True
    assert p["non_overlapping"] is True
    assert p["fits_host_aperture"] is True
    assert p["host_aperture"]["start_hex"] == exp_start
    assert p["host_aperture"]["end_hex"] == exp_end
    assert p["planned_bar1"]["size_bytes"] == 32 * 1024**3
    assert p["planned_bar3"]["size_bytes"] == 32 * 1024**2
print("V1.2 ReBAR mathematical proof assertions: PASS")
PY

echo
echo "=== [V1.3] Refusal safety test (live 0000:49:00.0 must refuse with exit 2) ==="
set +e
BIND_JSON="$("$HOST_BIN" crucible-bind --bdf 0000:49:00.0 --rebar-gib 32 --json)"
BIND_RC=$?
set -e
echo "crucible-bind exit code: $BIND_RC"
python3 - <<'PY' "$BIND_JSON" "$BIND_RC"
import json, sys
doc = json.loads(sys.argv[1])
rc = int(sys.argv[2])
assert rc == 2, f"expected exit 2, got {rc}"
assert doc["status"] == "refused_busy"
assert doc["tenancy"]["idle"] is False
assert len(doc["tenancy"]["blocking_pids"]) > 0
print(f"V1.3 refusal safety check: PASS (exit=2, {len(doc['tenancy']['blocking_pids'])} blocking PID(s) reported)")
PY

echo
echo "=== [V1.4] Dry-run sequence verification (bind, release, 20-cycle flr-gate) ==="
"$HOST_BIN" crucible-bind --bdf 0000:49:00.0 --rebar-gib 32 --dry-run --simulate-idle > /dev/null
"$HOST_BIN" crucible-release --bdf 0000:49:00.0 --dry-run > /dev/null
"$HOST_BIN" flr-gate --bdf 0000:49:00.0 --rebar-gib 32 --cycles 20 --dry-run --simulate-idle > /dev/null
echo "V1.4 dry-run commands: PASS"

echo
echo "=== [V1.5] Bindgen 595.99.02 driver & GB202 GSP firmware pin verification ==="
"$BINDGEN_BIN" verify-pin
echo "=== V1 HARNESS COMPLETE: ALL CHECKS PASSED ==="
