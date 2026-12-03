#!/usr/bin/env python3
"""Static sm_120 SASS & Resource Audit for target/qwen4_sm120.cubin.

Uses `nvdisasm -b SM120` and `cuobjdump --dump-resource-usage` to verify:
  1. Zero local-memory register spills (`STL` / `LDL` == 0) across EVERY kernel.
  2. Zero accidental FP64 instructions (`DMUL`/`DFMA`/`DADD`/`DMMA`) in hot
     GEMV / MMVQ / MMQ / MoE / GQA / FlashAttention / GDN / HC kernels.
  3. All V31 Stage D f32-input `gemv_*` entry points are preserved.
  4. Hardware instruction receipts for `HMMA`, `IMMA`, `IDP` (`__dp4a`), and `LDG.E.128`.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict

STAGE_D_REQUIRED_KERNELS = [
    "gemv_q8_0_sm120",
    "gemv_q4_k_sm120",
    "gemv_q5_0_sm120",
    "gemv_q5_1_sm120",
    "gemv_q5_k_sm120",
    "gemv_q6_k_sm120",
    "gemv_iq4_nl_sm120",
    "gemv_bf16_sm120",
    "gemv_f32_sm120",
]

# Kernels that legitimately use FP64 for offline V20 DPO training gradient verification
# (finite-difference analytical backward & FP64 log-softmax).
TRAINING_BWD_FP64_ALLOWLIST = {
    "shexp_scale_bwd_sm120",
    "gqa_bwd_sm120",
    "rmsnorm_bwd_sm120",
    "softmax_logprob_stats_sm120",
}

# Forward RoPE kernels (may still use FP64 RMSNorm reduction or FP32 RoPE).
ROPE_FP64_ALLOWLIST = {
    "qwen4_split_q_gate_norm_rope_sm120",
    "qwen4_split_q_gate_norm_rope_dyn_sm120",
    "qwen4_split_q_gate_norm_rope_batch_sm120",
    "head_rmsnorm_partial_rope_sm120",
    "head_rmsnorm_partial_rope_dyn_sm120",
    "head_rmsnorm_partial_rope_batch_sm120",
    "qsa_pool4_norm_rope_sm120",
    "qsa_pool4_norm_rope_ind_sm120",
    "qsa_pool4_paged_f16_sm120",
    "qsa_pool4_paged_f16_ind_sm120",
    "qsa_pool4_paged_f16_batch_sm120",
}

RE_FUNC_HDR = re.compile(r"^\s*\.global\s+([A-Za-z0-9_]+)\b")
RE_LABEL_DEF = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):")
RE_SPILL = re.compile(r"\b(STL|LDL)(\.[A-Z0-9]+)*\b")
RE_FP64_ARITH = re.compile(r"\b(DMUL|DFMA|DADD|DMMA)(\.[A-Z0-9]+)*\b")
RE_HMMA = re.compile(r"\bHMMA(\.[A-Z0-9]+)*\b")
RE_IMMA = re.compile(r"\bIMMA(\.[A-Z0-9]+)*\b")
RE_IDP = re.compile(r"\bIDP(\.[A-Z0-9]+)*\b")
RE_LDG128 = re.compile(r"\bLDG\.E\.128\b")

RE_RES_FUNC = re.compile(r"Function\s+([A-Za-z0-9_]+):")
RE_RES_LINE = re.compile(
    r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)\s+CONSTANT\[0\]:(\d+)"
)


def find_cuda_tool(name: str) -> str:
    cand = f"/usr/local/cuda/bin/{name}"
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"CUDA tool '{name}' not found in /usr/local/cuda/bin or PATH")


def parse_resource_usage(cuobjdump_bin: str, cubin: str) -> dict:
    proc = subprocess.run(
        [cuobjdump_bin, "--dump-resource-usage", cubin],
        capture_output=True,
        text=True,
        check=True,
    )
    res = {}
    cur = None
    for line in proc.stdout.splitlines():
        m = RE_RES_FUNC.search(line)
        if m:
            cur = m.group(1)
            continue
        if cur:
            r = RE_RES_LINE.search(line)
            if r:
                res[cur] = {
                    "reg": int(r.group(1)),
                    "stack": int(r.group(2)),
                    "shared": int(r.group(3)),
                    "local": int(r.group(4)),
                }
                cur = None
    return res


def parse_sass(nvdisasm_bin: str, cubin: str) -> tuple[str, dict]:
    proc = subprocess.run(
        [nvdisasm_bin, cubin],
        capture_output=True,
        text=True,
        check=True,
    )
    target_arch = ""
    stats = {}
    cur = None
    in_text = False
    for line in proc.stdout.splitlines():
        s = line.strip()
        if s.startswith(".target"):
            parts = s.split()
            if len(parts) >= 2:
                target_arch = parts[1]
            continue
        if s.startswith(".section"):
            if ".text." in s:
                sec = s.split(".text.", 1)[1].split(",", 1)[0].strip()
                cur = sec
                in_text = True
                if cur not in stats:
                    stats[cur] = {
                        "spills": 0,
                        "fp64": 0,
                        "hmma": 0,
                        "imma": 0,
                        "idp": 0,
                        "ldg128": 0,
                        "insns": 0,
                    }
            else:
                cur = None
                in_text = False
            continue
        if not in_text or cur is None:
            continue
        if "/*" not in line or "*/" not in line:
            continue
        code = line.split("*/", 1)[1].split("//", 1)[0].strip()
        if not code or code.startswith("."):
            continue
        st = stats[cur]
        st["insns"] += 1
        if RE_SPILL.search(code):
            st["spills"] += 1
        if RE_FP64_ARITH.search(code):
            st["fp64"] += 1
        if RE_HMMA.search(code):
            st["hmma"] += 1
        if RE_IMMA.search(code):
            st["imma"] += 1
        if RE_IDP.search(code):
            st["idp"] += 1
        if RE_LDG128.search(code):
            st["ldg128"] += 1
    return target_arch, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Static sm_120 SASS & spill verifier")
    ap.add_argument("cubin", nargs="?", default="target/qwen4_sm120.cubin")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    ap.add_argument("--strict-rope-fp32", action="store_true", help="Disallow FP64 even in RoPE kernels")
    args = ap.parse_args()

    if not os.path.isfile(args.cubin):
        print(f"ERROR: cubin not found: {args.cubin}", file=sys.stderr)
        return 2

    nvdisasm_bin = find_cuda_tool("nvdisasm")
    cuobjdump_bin = find_cuda_tool("cuobjdump")

    res = parse_resource_usage(cuobjdump_bin, args.cubin)
    target_arch, sass = parse_sass(nvdisasm_bin, args.cubin)

    total_kernels = len(sass)
    spill_kernels = {k: v["spills"] for k, v in sass.items() if v["spills"] > 0}
    local_mem_kernels = {
        k: (v["stack"], v["local"])
        for k, v in res.items()
        if v["stack"] > 0 or v["local"] > 0
    }
    fp64_all = {k: v["fp64"] for k, v in sass.items() if v["fp64"] > 0}
    fp64_allow = TRAINING_BWD_FP64_ALLOWLIST | (set() if args.strict_rope_fp32 else ROPE_FP64_ALLOWLIST)
    fp64_hot_violations = {
        k: c
        for k, c in fp64_all.items()
        if k not in fp64_allow
    }
    missing_stage_d = [k for k in STAGE_D_REQUIRED_KERNELS if k not in sass]

    hmma_kernels = {k: v["hmma"] for k, v in sass.items() if v["hmma"] > 0}
    imma_kernels = {k: v["imma"] for k, v in sass.items() if v["imma"] > 0}
    idp_kernels = {k: v["idp"] for k, v in sass.items() if v["idp"] > 0}
    ldg128_kernels = {k: v["ldg128"] for k, v in sass.items() if v["ldg128"] > 0}
    max_reg_kernel = max(res.items(), key=lambda kv: kv[1]["reg"]) if res else ("none", {"reg": 0})

    ok = (
        target_arch == "sm_120"
        and total_kernels > 0
        and len(spill_kernels) == 0
        and len(local_mem_kernels) == 0
        and len(fp64_hot_violations) == 0
        and len(missing_stage_d) == 0
    )

    report = {
        "cubin": args.cubin,
        "target_arch": target_arch,
        "pass": ok,
        "total_kernels": total_kernels,
        "total_stl_ldl_spills": sum(spill_kernels.values()),
        "spill_kernels": spill_kernels,
        "local_mem_kernels": local_mem_kernels,
        "fp64_hot_violations": fp64_hot_violations,
        "fp64_rope_allowlisted": {k: c for k, c in fp64_all.items() if k in ROPE_FP64_ALLOWLIST},
        "missing_stage_d_kernels": missing_stage_d,
        "max_reg_kernel": {"name": max_reg_kernel[0], "reg": max_reg_kernel[1]["reg"]},
        "hmma_kernel_count": len(hmma_kernels),
        "imma_kernel_count": len(imma_kernels),
        "idp_kernel_count": len(idp_kernels),
        "ldg128_kernel_count": len(ldg128_kernels),
        "hmma_kernels": hmma_kernels,
        "imma_kernels": imma_kernels,
    }

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"=== sm_120 SASS & Resource Audit: {args.cubin} ===")
        print(f"  Total kernels          : {total_kernels}")
        print(f"  STL/LDL spill insns    : {report['total_stl_ldl_spills']} (violating kernels: {len(spill_kernels)})")
        print(f"  STACK/LOCAL > 0        : {len(local_mem_kernels)}")
        print(f"  FP64 hot violations    : {len(fp64_hot_violations)}")
        print(f"  FP64 RoPE allowlisted  : {len(report['fp64_rope_allowlisted'])} ({sum(report['fp64_rope_allowlisted'].values())} insns)")
        print(f"  Stage D gemv_* present : {len(STAGE_D_REQUIRED_KERNELS) - len(missing_stage_d)}/{len(STAGE_D_REQUIRED_KERNELS)}")
        print(f"  Max registers/thread   : {max_reg_kernel[1]['reg']} ({max_reg_kernel[0]})")
        print(f"  Tensor Core HMMA       : {len(hmma_kernels)} kernels ({sum(hmma_kernels.values())} insns)")
        print(f"  Tensor Core IMMA       : {len(imma_kernels)} kernels ({sum(imma_kernels.values())} insns)")
        print(f"  INT8 dp4a (IDP)        : {len(idp_kernels)} kernels ({sum(idp_kernels.values())} insns)")
        print(f"  LDG.E.128 vectorized   : {len(ldg128_kernels)} kernels ({sum(ldg128_kernels.values())} insns)")
        if spill_kernels:
            print(f"  FAIL spill_kernels     : {spill_kernels}")
        if local_mem_kernels:
            print(f"  FAIL local_mem_kernels : {local_mem_kernels}")
        if fp64_hot_violations:
            print(f"  FAIL fp64_hot          : {fp64_hot_violations}")
        if missing_stage_d:
            print(f"  FAIL missing_stage_d   : {missing_stage_d}")
        print(f"  VERDICT                : {'PASS' if ok else 'FAIL'}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
