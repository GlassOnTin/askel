#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 GlassOnTin
#
# Build Askel's multi-architecture CUDA kernel fatbin (`sm_80` Ampere, `sm_86`,
# `sm_89` Ada, `sm_90` Hopper, `sm_120` Blackwell + `compute_80` PTX forward-compat)
# and verify 0 register spills across every compiled kernel.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
CU_SRC="$ROOT/askel/gb202/kernels/qwen4_sm120.cu"
OUT_DIR="${1:-$ROOT/target}"
mkdir -p "$OUT_DIR"

FATBIN="$OUT_DIR/qwen4_cuda.fatbin"
CUBIN="$OUT_DIR/qwen4_sm120.cubin"
PTX_LOG="$OUT_DIR/qwen4_cuda_ptxas.log"

"$NVCC" -O3 --ptxas-options=-v -fatbin \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 \
  -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_80,code=compute_80 \
  "$CU_SRC" -o "$FATBIN" 2> "$PTX_LOG"

if grep -qE '[1-9][0-9]* bytes spill' "$PTX_LOG"; then
  echo "ERROR: non-zero register spills detected in $PTX_LOG:" >&2
  grep -B1 -E '[1-9][0-9]* bytes spill' "$PTX_LOG" >&2
  exit 1
fi

"$NVCC" -O3 -arch=sm_120 -cubin "$CU_SRC" -o "$CUBIN"
echo "OK: built $FATBIN (sm_80/86/89/90/120 + compute_80 PTX, 0 spills) and $CUBIN"
