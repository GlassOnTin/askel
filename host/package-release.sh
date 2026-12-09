#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 GlassOnTin
#
# Package a precompiled Askel Linux/macOS release tarball + SHA256SUMS.txt entry.
# Usage: ./host/package-release.sh [--efi-bin PATH] <target> <version> <out_dir> [bin_dir]
set -euo pipefail

EFI_BIN=""
if [ "$#" -gt 0 ] && [ "$1" = "--efi-bin" ]; then
    if [ "$#" -lt 2 ]; then
        echo "usage: $0 [--efi-bin PATH] <target> <version> <out_dir> [bin_dir]" >&2
        exit 2
    fi
    EFI_BIN="$2"
    shift 2
fi

if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
    echo "usage: $0 [--efi-bin PATH] <target> <version> <out_dir> [bin_dir]" >&2
    exit 2
fi

TARGET="$1"
VERSION="$2"
OUT_DIR="$3"

if [ -n "${EFI_BIN}" ]; then
    if [ "${TARGET}" != "x86_64-unknown-linux-gnu" ]; then
        echo "error: --efi-bin is only valid for x86_64-unknown-linux-gnu" >&2
        exit 2
    fi
    if [ ! -f "${EFI_BIN}" ]; then
        echo "error: missing EFI image ${EFI_BIN}" >&2
        exit 1
    fi
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ "$#" -eq 4 ]; then
    BIN_DIR="$4"
elif [ -d "${REPO_ROOT}/target/${TARGET}/release" ] && [ -x "${REPO_ROOT}/target/${TARGET}/release/askel" ]; then
    BIN_DIR="${REPO_ROOT}/target/${TARGET}/release"
else
    BIN_DIR="${REPO_ROOT}/target/release"
fi

if [ ! -x "${BIN_DIR}/askel" ]; then
    echo "error: missing executable ${BIN_DIR}/askel" >&2
    exit 1
fi

for wasm in agent-orchestrator.wasm code-outline.wasm; do
    if [ ! -f "${REPO_ROOT}/artifacts/${wasm}" ]; then
        echo "error: missing ${REPO_ROOT}/artifacts/${wasm}" >&2
        exit 1
    fi
done

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

PKG_NAME="askel-${VERSION}-${TARGET}"
STAGE_ROOT="$(mktemp -d)"
trap 'rm -rf "${STAGE_ROOT}"' EXIT

STAGE="${STAGE_ROOT}/${PKG_NAME}"
mkdir -p "${STAGE}/bin" "${STAGE}/share/askel/artifacts"

for bin in askel askel-runtime askel-traj askel-serve askel-mux askel-agent askel-bwrap-test; do
    if [ -x "${BIN_DIR}/${bin}" ]; then
        install -m 0755 "${BIN_DIR}/${bin}" "${STAGE}/bin/${bin}"
    fi
done
case "${TARGET}" in
    x86_64-unknown-linux-gnu|aarch64-unknown-linux-gnu)
        if [ ! -x "${BIN_DIR}/askel-host" ]; then
            echo "error: missing executable ${BIN_DIR}/askel-host required for Linux releases" >&2
            exit 1
        fi
        install -m 0755 "${BIN_DIR}/askel-host" "${STAGE}/bin/askel-host"
        ;;
esac

install -m 0644 "${REPO_ROOT}/artifacts/agent-orchestrator.wasm" "${STAGE}/share/askel/artifacts/agent-orchestrator.wasm"
install -m 0644 "${REPO_ROOT}/artifacts/code-outline.wasm" "${STAGE}/share/askel/artifacts/code-outline.wasm"
for opt_wasm in svg-render.wasm statement-parse.wasm; do
    if [ -f "${REPO_ROOT}/artifacts/${opt_wasm}" ]; then
        install -m 0644 "${REPO_ROOT}/artifacts/${opt_wasm}" "${STAGE}/share/askel/artifacts/${opt_wasm}"
    fi
done

if [ -f "${REPO_ROOT}/target/qwen4_cuda.fatbin" ]; then
    install -m 0644 "${REPO_ROOT}/target/qwen4_cuda.fatbin" "${STAGE}/share/askel/artifacts/qwen4_cuda.fatbin"
fi
if [ -n "${EFI_BIN}" ]; then
    install -m 0644 "${EFI_BIN}" "${STAGE}/share/askel/artifacts/ASKEL.EFI"
fi

if [ -f "${REPO_ROOT}/LICENSE" ]; then
    install -m 0644 "${REPO_ROOT}/LICENSE" "${STAGE}/LICENSE"
fi
if [ -f "${REPO_ROOT}/NOTICE" ]; then
    install -m 0644 "${REPO_ROOT}/NOTICE" "${STAGE}/NOTICE"
fi

TARBALL="${OUT_DIR}/${PKG_NAME}.tar.gz"
if tar --version 2>/dev/null | grep -qi "gnu"; then
    tar -C "${STAGE_ROOT}" --owner=0 --group=0 --numeric-owner -czf "${TARBALL}" "${PKG_NAME}"
else
    tar -C "${STAGE_ROOT}" -czf "${TARBALL}" "${PKG_NAME}"
fi

SHA_FILE="${OUT_DIR}/SHA256SUMS.txt"
if command -v sha256sum >/dev/null 2>&1; then
    HASH="$(sha256sum "${TARBALL}" | awk '{print $1}')"
else
    HASH="$(shasum -a 256 "${TARBALL}" | awk '{print $1}')"
fi
BASE="$(basename "${TARBALL}")"

if [ -f "${SHA_FILE}" ]; then
    grep -v "  ${BASE}\$" "${SHA_FILE}" > "${SHA_FILE}.tmp" || true
    mv "${SHA_FILE}.tmp" "${SHA_FILE}"
fi
printf "%s  %s\n" "${HASH}" "${BASE}" >> "${SHA_FILE}"

echo "packaged ${TARBALL} (sha256=${HASH})"
