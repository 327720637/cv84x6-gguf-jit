#!/usr/bin/env bash
# Build the clean-room 22-symbol link-only libbmlib.so.0 ABI stub for
# hardware-free AArch64 CI cross-compilation and QEMU dlopen verification.
#
# Output layout matches CV84X6_SOPHON_DIR:
#   <out-dir>/include/bmlib_runtime.h
#   <out-dir>/lib/libbmlib.so.0
#   <out-dir>/lib/libbmlib.so -> libbmlib.so.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/out}"
CC="${CC:-aarch64-linux-gnu-gcc}"
SYSROOT="${SYSROOT:-}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Build the 22-symbol link-only libbmlib.so.0 ABI stub.

Options:
  --out-dir DIR   Output prefix directory (default: ${OUT_DIR})
  --cc COMPILER   C cross-compiler (default: ${CC})
  --sysroot DIR   Optional sysroot passed via --sysroot=DIR
  -h, --help      Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --cc)      CC="$2"; shift 2 ;;
        --sysroot) SYSROOT="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

die() {
    echo "ERROR: $*" >&2
    exit 1
}

command -v "${CC}" >/dev/null 2>&1 || die "Compiler not found in PATH: ${CC}"
command -v readelf >/dev/null 2>&1 || die "readelf not found in PATH"

ALLOWLIST="${SCRIPT_DIR}/allowed_bmlib_symbols.txt"
HEADER="${SCRIPT_DIR}/include/bmlib_runtime.h"
SOURCE="${SCRIPT_DIR}/bmlib_stub.c"

[ -f "${ALLOWLIST}" ] || die "Missing symbol allowlist: ${ALLOWLIST}"
[ -f "${HEADER}" ]    || die "Missing stub header: ${HEADER}"
[ -f "${SOURCE}" ]    || die "Missing stub source: ${SOURCE}"

mkdir -p "${OUT_DIR}/include" "${OUT_DIR}/lib"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

install -m 0644 "${HEADER}" "${OUT_DIR}/include/bmlib_runtime.h"

CFLAGS=(
    -shared
    -fPIC
    -O2
    -Wall -Wextra -Wpedantic -Werror
    -fvisibility=hidden
    -I"${SCRIPT_DIR}/include"
    -Wl,-soname,libbmlib.so.0
)
if [ -n "${SYSROOT}" ]; then
    CFLAGS+=("--sysroot=${SYSROOT}")
fi

"${CC}" "${CFLAGS[@]}" "${SOURCE}" -o "${OUT_DIR}/lib/libbmlib.so.0"
ln -sfn libbmlib.so.0 "${OUT_DIR}/lib/libbmlib.so"

# Verify SONAME and exact 22-symbol export set against allowed_bmlib_symbols.txt
SONAME="$(readelf -d "${OUT_DIR}/lib/libbmlib.so.0" | sed -nE 's/.*\(SONAME\).*Library soname: \[([^]]+)\].*/\1/p')"
[ "${SONAME}" = "libbmlib.so.0" ] || die "Unexpected SONAME '${SONAME}' (expected libbmlib.so.0)"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

grep -Ev '^[[:space:]]*(#|$)' "${ALLOWLIST}" | LC_ALL=C sort -u > "${TMP_DIR}/expected.txt"
readelf -Ws --dyn-syms "${OUT_DIR}/lib/libbmlib.so.0" \
    | awk '$4 == "FUNC" && $5 == "GLOBAL" && $7 != "UND" && ($8 ~ /^bm_/ || $8 ~ /^tpu_kernel_/) { sub(/@.*/, "", $8); print $8 }' \
    | LC_ALL=C sort -u > "${TMP_DIR}/actual.txt"

if ! diff -u "${TMP_DIR}/expected.txt" "${TMP_DIR}/actual.txt"; then
    die "Exported stub symbols do not match ${ALLOWLIST}"
fi

SYM_COUNT="$(wc -l < "${TMP_DIR}/actual.txt" | tr -d '[:space:]')"
echo "PASS: Built link-only libbmlib.so.0 stub (${SYM_COUNT} exported symbols) in ${OUT_DIR}"
