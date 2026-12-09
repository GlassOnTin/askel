#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 GlassOnTin
# Minimal checksum-verified binary installer for Askel (Linux x86_64/aarch64 & macOS Apple Silicon).
# Installs `askel` and verified WASIp2 tools with zero Rust compiler required on the host.
set -eu

REPO="${ASKEL_RELEASE_REPO:-GlassOnTin/askel}"
VERSION="${ASKEL_VERSION:-latest}"
PREFIX="${ASKEL_PREFIX:-${HOME}/.local}"
FROM_TARBALL=""
SHA256_FILE=""
ARCH_OVERRIDE="${ASKEL_ARCH_OVERRIDE:-}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --prefix)
            PREFIX="$2"
            shift 2
            ;;
        --version)
            VERSION="$2"
            shift 2
            ;;
        --repo)
            REPO="$2"
            shift 2
            ;;
        --from-tarball)
            FROM_TARBALL="$2"
            shift 2
            ;;
        --sha256-file)
            SHA256_FILE="$2"
            shift 2
            ;;
        --arch)
            ARCH_OVERRIDE="$2"
            shift 2
            ;;
        -h|--help)
            cat <<'EOF'
Usage: install.sh [options]

Options:
  --prefix <dir>          Install prefix (default: $HOME/.local)
  --version <tag>         Release tag to download, e.g. v0.1.0 (default: latest)
  --repo <owner/repo>     GitHub repository (default: GlassOnTin/askel)
  --from-tarball <path>   Install from a local release tarball (offline mode)
  --sha256-file <path>    Path to SHA256SUMS.txt for --from-tarball
  --arch <x86_64|aarch64> Override detected CPU architecture
EOF
            exit 0
            ;;
        *)
            echo "error: unknown option '$1'" >&2
            exit 2
            ;;
    esac
done

OS_NAME="$(uname -s)"
RAW_ARCH="${ARCH_OVERRIDE:-$(uname -m)}"
case "${OS_NAME}" in
    Linux)
        case "${RAW_ARCH}" in
            x86_64|amd64)
                TARGET="x86_64-unknown-linux-gnu"
                ;;
            aarch64|arm64)
                TARGET="aarch64-unknown-linux-gnu"
                ;;
            *)
                echo "error: unsupported Linux CPU architecture '${RAW_ARCH}' (expected x86_64 or aarch64)" >&2
                exit 1
                ;;
        esac
        ;;
    Darwin)
        case "${RAW_ARCH}" in
            arm64|aarch64)
                TARGET="aarch64-apple-darwin"
                ;;
            *)
                echo "error: unsupported macOS CPU architecture '${RAW_ARCH}' (expected arm64 / Apple Silicon)" >&2
                exit 1
                ;;
        esac
        ;;
    *)
        echo "error: unsupported OS '${OS_NAME}' (expected Linux or Darwin; on Windows use the .zip release bundle)" >&2
        exit 1
        ;;
esac

compute_sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo "error: neither sha256sum nor shasum found in PATH" >&2
        exit 1
    fi
}

fetch_url() {
    url="$1"
    dst="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$url" -o "$dst"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "$dst" "$url"
    else
        echo "error: neither curl nor wget found in PATH" >&2
        exit 1
    fi
}

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

if [ -n "${FROM_TARBALL}" ]; then
    if [ ! -f "${FROM_TARBALL}" ]; then
        echo "error: tarball not found: ${FROM_TARBALL}" >&2
        exit 1
    fi
    if [ -z "${SHA256_FILE}" ] || [ ! -f "${SHA256_FILE}" ]; then
        echo "error: --from-tarball requires a valid --sha256-file <SHA256SUMS.txt>" >&2
        exit 1
    fi
    TAR_PATH="${FROM_TARBALL}"
    SUMS_PATH="${SHA256_FILE}"
    TAR_BASE="$(basename "${TAR_PATH}")"
else
    if [ "${VERSION}" = "latest" ]; then
        API_JSON="${WORK_DIR}/release.json"
        fetch_url "https://api.github.com/repos/${REPO}/releases/latest" "${API_JSON}"
        VERSION="$(sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' "${API_JSON}" | head -n 1)"
        if [ -z "${VERSION}" ]; then
            echo "error: could not resolve latest release tag for ${REPO}" >&2
            exit 1
        fi
    fi
    TAR_BASE="askel-${VERSION}-${TARGET}.tar.gz"
    BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
    TAR_PATH="${WORK_DIR}/${TAR_BASE}"
    SUMS_PATH="${WORK_DIR}/SHA256SUMS.txt"
    fetch_url "${BASE_URL}/${TAR_BASE}" "${TAR_PATH}"
    fetch_url "${BASE_URL}/SHA256SUMS.txt" "${SUMS_PATH}"
fi

EXPECTED_SHA="$(awk -v f="${TAR_BASE}" '$2 == f || $2 == ("*" f) { print $1; exit }' "${SUMS_PATH}")"
if [ -z "${EXPECTED_SHA}" ]; then
    echo "error: ${TAR_BASE} not listed in ${SUMS_PATH}" >&2
    exit 1
fi

ACTUAL_SHA="$(compute_sha256 "${TAR_PATH}")"
if [ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]; then
    echo "error: SHA-256 mismatch for ${TAR_BASE}: expected ${EXPECTED_SHA}, got ${ACTUAL_SHA}" >&2
    exit 1
fi

# Reject absolute paths, `..` traversal, and link/special entries before extracting archive.
ARCHIVE_NAMES="${WORK_DIR}/archive-names.txt"
if ! tar -tzf "${TAR_PATH}" > "${ARCHIVE_NAMES}"; then
    echo "error: could not list archive ${TAR_BASE}" >&2
    exit 1
fi
if ! awk '/^\// || /(^|\/)\.\.(\/|$)/ { bad=1; exit 1 } END { exit (bad ? 1 : 0) }' "${ARCHIVE_NAMES}"; then
    echo "error: unsafe path entry detected in ${TAR_BASE}" >&2
    exit 1
fi

ARCHIVE_LIST="${WORK_DIR}/archive-list.txt"
if ! tar -tvzf "${TAR_PATH}" > "${ARCHIVE_LIST}"; then
    echo "error: could not inspect archive ${TAR_BASE}" >&2
    exit 1
fi
if ! awk 'substr($0, 1, 1) != "-" && substr($0, 1, 1) != "d" { bad=1 } END { exit (bad ? 1 : 0) }' "${ARCHIVE_LIST}"; then
    echo "error: links and special entries are not allowed in ${TAR_BASE}" >&2
    exit 1
fi

EXTRACT_DIR="${WORK_DIR}/extract"
mkdir -p "${EXTRACT_DIR}"
tar -xzf "${TAR_PATH}" -C "${EXTRACT_DIR}"

EXPECTED_DIR="${TAR_BASE%.tar.gz}"
SRC_DIR="${EXTRACT_DIR}/${EXPECTED_DIR}"
ENTRY_COUNT="$(find "${EXTRACT_DIR}" -mindepth 1 -maxdepth 1 | awk 'END { print NR }')"
if [ "${ENTRY_COUNT}" != "1" ]; then
    echo "error: expected 1 top-level entry in ${TAR_BASE}, found ${ENTRY_COUNT}" >&2
    exit 1
fi
if [ ! -d "${SRC_DIR}" ] || [ -L "${SRC_DIR}" ]; then
    echo "error: expected top-level directory '${EXPECTED_DIR}' in ${TAR_BASE}" >&2
    exit 1
fi
if [ ! -f "${SRC_DIR}/bin/askel" ] || [ -L "${SRC_DIR}/bin/askel" ] || [ ! -x "${SRC_DIR}/bin/askel" ]; then
    echo "error: expected regular executable '${EXPECTED_DIR}/bin/askel' in ${TAR_BASE}" >&2
    exit 1
fi

mkdir -p "${PREFIX}/bin" "${PREFIX}/share/askel/artifacts"

for b in "${SRC_DIR}/bin/"*; do
    if [ -f "$b" ]; then
        dst="${PREFIX}/bin/$(basename "$b")"
        tmp="${dst}.tmp.$$"
        cp "$b" "$tmp"
        chmod 0755 "$tmp"
        mv -f "$tmp" "$dst"
    fi
done

for a in "${SRC_DIR}/share/askel/artifacts/"*; do
    if [ -f "$a" ]; then
        dst="${PREFIX}/share/askel/artifacts/$(basename "$a")"
        tmp="${dst}.tmp.$$"
        cp "$a" "$tmp"
        chmod 0644 "$tmp"
        mv -f "$tmp" "$dst"
    fi
done

echo "installed askel (${TARGET}, sha256=${ACTUAL_SHA}) -> ${PREFIX}/bin/askel"
case ":${PATH:-}:" in
    *":${PREFIX}/bin:"*) ;;
    *) echo "note: add ${PREFIX}/bin to your PATH to run 'askel' directly" ;;
esac
