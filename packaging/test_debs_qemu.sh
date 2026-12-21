#!/usr/bin/env bash
# G5 Hardware-Free ARM64 QEMU Container Acceptance Test for Dual .deb Packages.
#
# SPDX-License-Identifier: Apache-2.0
#
# Runs inside a clean ubuntu:22.04 (--platform linux/arm64) Docker container:
#   1. Verifies SHA256SUMS and confirms zero CI stub files were packaged into .deb.
#   2. Installs a local virtual sophon-soc-libsophon meta-package providing the
#      22-symbol link-only libbmlib.so.0 stub at /opt/sophon/libsophon-current/lib/.
#   3. Validates preinst command-shadow rejection when /usr/local/bin/llama-cli exists,
#      then removes the fake binary and verifies clean apt-get installation.
#   4. Opens a fresh login shell (bash -lc) with clean environment and checks:
#      - which llama-cli == /opt/sophon/cv84x6-llama-cpp/bin/llama-cli
#      - GGML_BACKEND_PATH == /opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so
#      - LLAMA_CACHE == /data/llama-data (directory exists, mode 1777)
#      - /etc/environment.d/90-cv84x6-*.conf (and systemd environment-d generator if present)
#      - llama-cli --version exits 0 under QEMU arm64
#      - dlopen(libggml-cv84x6.so, RTLD_NOW) + dlsym(ggml_backend_reg / ggml_backend_score)
#   5. Creates /data/llama-data/user_keep_test.gguf, runs apt-get purge on both
#      packages, verifies full cleanup of /opt/sophon/cv84x6-llama-cpp and
#      /etc/{profile.d,environment.d} configs, and confirms user data is preserved.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEB_DIR="${DEB_DIR:-}"
STUB_LIB="${STUB_LIB:-}"
DOCKER_IMAGE="${DOCKER_IMAGE:-ubuntu:22.04}"
DOCKER_PLATFORM="${DOCKER_PLATFORM:-linux/arm64}"
INSTALL_PREFIX="${INSTALL_PREFIX:-/opt/sophon/cv84x6-llama-cpp}"
LLAMA_CACHE_DIR="${LLAMA_CACHE_DIR:-/data/llama-data}"
LIBSOPHON_LIB_DIR="${LIBSOPHON_LIB_DIR:-/opt/sophon/libsophon-current/lib}"

usage() {
    cat <<EOF
Usage: $(basename "$0") --deb-dir DIR [options]

Run full G5 dual-.deb lifecycle verification inside an arm64 Ubuntu 22.04 container.

Required:
  --deb-dir DIR           Directory containing cv84x6-llama-cpp_*.deb,
                          libggml-cv84x6_*.deb, and SHA256SUMS

Optional:
  --stub-lib PATH         Path to 22-symbol CI libbmlib.so.0 stub (if omitted,
                          built automatically via packaging/ci_bmlib_stub/build_stub.sh)
  --image IMAGE           Docker base image (default: ${DOCKER_IMAGE})
  --platform PLATFORM     Docker platform (default: ${DOCKER_PLATFORM})
  --prefix DIR            Expected install prefix (default: ${INSTALL_PREFIX})
  --cache-dir DIR         Expected LLAMA_CACHE dir (default: ${LLAMA_CACHE_DIR})
  --libsophon-lib-dir DIR Board libsophon lib dir (default: ${LIBSOPHON_LIB_DIR})
  -h, --help              Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --deb-dir)           DEB_DIR="$2"; shift 2 ;;
        --stub-lib)          STUB_LIB="$2"; shift 2 ;;
        --image)             DOCKER_IMAGE="$2"; shift 2 ;;
        --platform)          DOCKER_PLATFORM="$2"; shift 2 ;;
        --prefix)            INSTALL_PREFIX="$2"; shift 2 ;;
        --cache-dir)         LLAMA_CACHE_DIR="$2"; shift 2 ;;
        --libsophon-lib-dir) LIBSOPHON_LIB_DIR="$2"; shift 2 ;;
        -h|--help)           usage; exit 0 ;;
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

[ -n "${DEB_DIR}" ] || die "--deb-dir is required"
[ -d "${DEB_DIR}" ] || die "DEB_DIR does not exist: ${DEB_DIR}"
DEB_DIR="$(cd "${DEB_DIR}" && pwd)"
[ -f "${DEB_DIR}/SHA256SUMS" ] || die "Missing SHA256SUMS in ${DEB_DIR}"

command -v docker >/dev/null 2>&1 || die "docker not found in PATH"

TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/cv84x6-qemu-test.XXXXXX")"
trap 'rm -rf "${TMP_WORK}"' EXIT

if [ -z "${STUB_LIB}" ]; then
    STUB_BUILDER="${SCRIPT_DIR}/ci_bmlib_stub/build_stub.sh"
    [ -x "${STUB_BUILDER}" ] || die "Missing ${STUB_BUILDER} and --stub-lib not provided"
    bash "${STUB_BUILDER}" --out-dir "${TMP_WORK}/stub"
    STUB_LIB="${TMP_WORK}/stub/lib/libbmlib.so.0"
else
    [ -f "${STUB_LIB}" ] || die "STUB_LIB does not exist: ${STUB_LIB}"
    STUB_LIB="$(cd "$(dirname "${STUB_LIB}")" && pwd)/$(basename "${STUB_LIB}")"
fi

# Verify host-side SHA256SUMS & zero stub leakage before launching container
(
    cd "${DEB_DIR}"
    sha256sum -c SHA256SUMS
)

if command -v dpkg-deb >/dev/null 2>&1; then
    for deb in "${DEB_DIR}"/*.deb; do
        if dpkg-deb --contents "${deb}" | grep -Eq 'libbmlib\.so|bmlib_runtime\.h|ci_bmlib_stub'; then
            die "CI stub leaked into release archive: $(basename "${deb}")"
        fi
    done
fi

echo "=== Starting G5 ARM64 QEMU container test (image=${DOCKER_IMAGE}, platform=${DOCKER_PLATFORM}) ==="
echo "  DEB_DIR  = ${DEB_DIR}"
echo "  STUB_LIB = ${STUB_LIB}"

docker run --rm \
    --platform "${DOCKER_PLATFORM}" \
    -v "${DEB_DIR}:/work/debs:ro" \
    -v "${STUB_LIB}:/work/stub/libbmlib.so.0:ro" \
    -e "INSTALL_PREFIX=${INSTALL_PREFIX}" \
    -e "LLAMA_CACHE_DIR=${LLAMA_CACHE_DIR}" \
    -e "LIBSOPHON_LIB_DIR=${LIBSOPHON_LIB_DIR}" \
    -e "DEBIAN_FRONTEND=noninteractive" \
    "${DOCKER_IMAGE}" \
    bash -euo pipefail -c '
echo "=== [1/6] Container environment & SHA256SUMS ==="
uname -m
test "$(uname -m)" = "aarch64"
(cd /work/debs && sha256sum -c SHA256SUMS)

shopt -s nullglob
PKG1_CANDIDATES=(/work/debs/cv84x6-llama-cpp_*_arm64.deb)
PKG2_CANDIDATES=(/work/debs/libggml-cv84x6_*_arm64.deb)
shopt -u nullglob
test "${#PKG1_CANDIDATES[@]}" -eq 1
test "${#PKG2_CANDIDATES[@]}" -eq 1
PKG1_DEB="${PKG1_CANDIDATES[0]}"
PKG2_DEB="${PKG2_CANDIDATES[0]}"
echo "PKG1=${PKG1_DEB}"
echo "PKG2=${PKG2_DEB}"

echo "=== [2/6] Install minimal test prerequisites & virtual sophon-soc-libsophon stub ==="
apt-get update -qq
apt-get install -y -qq --no-install-recommends python3

META_DIR="/tmp/virtual-libsophon"
mkdir -p "${META_DIR}/DEBIAN" "${META_DIR}${LIBSOPHON_LIB_DIR}"
install -m 0644 /work/stub/libbmlib.so.0 "${META_DIR}${LIBSOPHON_LIB_DIR}/libbmlib.so.0"
ln -sfn libbmlib.so.0 "${META_DIR}${LIBSOPHON_LIB_DIR}/libbmlib.so"
cat > "${META_DIR}/DEBIAN/control" <<EOF
Package: sophon-soc-libsophon
Version: 0.0.1-ci-stub
Architecture: arm64
Maintainer: CI Verification <noreply@example.com>
Section: libs
Priority: optional
Description: Virtual test-only sophon-soc-libsophon meta-package with 22-symbol ABI stub
EOF
dpkg-deb --root-owner-group --build "${META_DIR}" /tmp/sophon-soc-libsophon_ci_arm64.deb
dpkg -i /tmp/sophon-soc-libsophon_ci_arm64.deb
rm -rf "${META_DIR}" /tmp/sophon-soc-libsophon_ci_arm64.deb

echo "=== [3/6] Verify preinst command-shadow conflict guard ==="
mkdir -p /usr/local/bin
printf "#!/bin/sh\necho fake\n" > /usr/local/bin/llama-cli
chmod 0755 /usr/local/bin/llama-cli

set +e
CONFLICT_OUT="$(apt-get install -y "${PKG1_DEB}" "${PKG2_DEB}" 2>&1)"
CONFLICT_RC=$?
set -e
printf "%s\n" "${CONFLICT_OUT}"
if [ "${CONFLICT_RC}" -eq 0 ]; then
    echo "ERROR: preinst failed to reject conflicting /usr/local/bin/llama-cli" >&2
    exit 1
fi
if ! printf "%s\n" "${CONFLICT_OUT}" | grep -q "/usr/local/bin/llama-cli"; then
    echo "ERROR: preinst rejection output did not mention /usr/local/bin/llama-cli" >&2
    exit 1
fi
echo "PASS: preinst rejected conflicting /usr/local/bin/llama-cli (exit=${CONFLICT_RC})"

# Clean up fake shadow binary and install both packages cleanly
rm -f /usr/local/bin/llama-cli
dpkg --purge cv84x6-llama-cpp libggml-cv84x6 >/dev/null 2>&1 || true
apt-get install -y "${PKG1_DEB}" "${PKG2_DEB}"
echo "PASS: Clean apt-get install succeeded for both packages"

echo "=== [4/6] Verify zero-env login shell (bash -lc), environment.d, llama-cli & dlopen ==="
env -i HOME=/root USER=root TERM=xterm \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    INSTALL_PREFIX="${INSTALL_PREFIX}" \
    LLAMA_CACHE_DIR="${LLAMA_CACHE_DIR}" \
    bash -lc '\''
set -euo pipefail
GOT_CLI="$(command -v llama-cli)"
EXPECTED_CLI="${INSTALL_PREFIX}/bin/llama-cli"
echo "which llama-cli     = ${GOT_CLI}"
echo "GGML_BACKEND_PATH   = ${GGML_BACKEND_PATH:-<unset>}"
echo "LLAMA_CACHE         = ${LLAMA_CACHE:-<unset>}"
test "${GOT_CLI}" = "${EXPECTED_CLI}"
test "${GGML_BACKEND_PATH:-}" = "${INSTALL_PREFIX}/lib/libggml-cv84x6.so"
test "${LLAMA_CACHE:-}" = "${LLAMA_CACHE_DIR}"

test -d "${LLAMA_CACHE_DIR}"
CACHE_MODE="$(stat -c "%a" "${LLAMA_CACHE_DIR}")"
echo "LLAMA_CACHE mode    = ${CACHE_MODE}"
test "${CACHE_MODE}" = "1777"

# Verify systemd environment.d drop-in files (and generator output when systemd is installed)
test -f /etc/environment.d/90-cv84x6-llama-cpp.conf
test -f /etc/environment.d/90-cv84x6-gguf-jit.conf
if [ -x /usr/lib/systemd/user-environment-generators/30-systemd-environment-d-generator ]; then
    GEN_OUT="$(/usr/lib/systemd/user-environment-generators/30-systemd-environment-d-generator)"
    printf "%s\n" "${GEN_OUT}" | grep -qx "LLAMA_CACHE=${LLAMA_CACHE_DIR}"
    printf "%s\n" "${GEN_OUT}" | grep -qx "GGML_BACKEND_PATH=${INSTALL_PREFIX}/lib/libggml-cv84x6.so"
    echo "PASS: systemd 30-systemd-environment-d-generator verified"
else
    python3 - "${INSTALL_PREFIX}" "${LLAMA_CACHE_DIR}" <<PY
import glob, sys
prefix, cache_dir = sys.argv[1], sys.argv[2]
env_map = {}
for path in sorted(glob.glob("/etc/environment.d/90-cv84x6-*.conf")):
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            k, v = line.split("=", 1)
            env_map[k.strip()] = v.strip()
assert env_map.get("LLAMA_CACHE") == cache_dir, f"Unexpected LLAMA_CACHE: {env_map}"
assert env_map.get("GGML_BACKEND_PATH") == f"{prefix}/lib/libggml-cv84x6.so", f"Unexpected GGML_BACKEND_PATH: {env_map}"
print("PASS: /etc/environment.d/90-cv84x6-*.conf parsed:", env_map)
PY
fi

echo "--- llama-cli --version ---"
llama-cli --version

echo "--- dlopen(libggml-cv84x6.so, RTLD_NOW) + symbol check ---"
python3 - "${GGML_BACKEND_PATH}" <<PY
import ctypes, os, sys
so_path = sys.argv[1]
lib = ctypes.CDLL(so_path, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
init_fn = getattr(lib, "ggml_backend_init")
reg_fn = getattr(lib, "ggml_backend_cv84x6_reg")
score_fn = getattr(lib, "ggml_backend_score")
assert init_fn is not None and reg_fn is not None and score_fn is not None
score_fn.restype = ctypes.c_int
score_val = score_fn()
assert score_val == 0, f"Expected score=0 against link-only stub, got {score_val}"
print(
    f"PASS: dlopen({so_path}, RTLD_NOW) resolved all deps + "
    f"ggml_backend_init + ggml_backend_cv84x6_reg + ggml_backend_score (stub score={score_val})"
)
PY
'\''

echo "=== [5/6] Verify clean apt-get purge & user data preservation ==="
SENTINEL="${LLAMA_CACHE_DIR}/user_keep_test.gguf"
SENTINEL_CONTENT="cv84x6-user-data-preservation-test-payload"
printf "%s\n" "${SENTINEL_CONTENT}" > "${SENTINEL}"
BEFORE_SHA="$(sha256sum "${SENTINEL}" | awk "{print \$1}")"

apt-get purge -y libggml-cv84x6 cv84x6-llama-cpp

test ! -e "${INSTALL_PREFIX}"
test ! -e /etc/profile.d/cv84x6-llama-cpp.sh
test ! -e /etc/profile.d/cv84x6-gguf-jit.sh
test ! -e /etc/environment.d/90-cv84x6-llama-cpp.conf
test ! -e /etc/environment.d/90-cv84x6-gguf-jit.conf
! dpkg -s cv84x6-llama-cpp >/dev/null 2>&1
! dpkg -s libggml-cv84x6 >/dev/null 2>&1

test -f "${SENTINEL}"
AFTER_SHA="$(sha256sum "${SENTINEL}" | awk "{print \$1}")"
test "${BEFORE_SHA}" = "${AFTER_SHA}"
echo "PASS: Purge removed install prefix and conffiles while preserving ${SENTINEL} (sha256=${AFTER_SHA})"

echo "=== [6/6] G5 ARM64 QEMU DUAL-DEB ACCEPTANCE PASSED ==="
'
