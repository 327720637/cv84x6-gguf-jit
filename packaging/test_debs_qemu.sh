#!/usr/bin/env bash
# G5 Hardware-Free ARM64 QEMU Container Acceptance Test for Unified Single .deb.
#
# SPDX-License-Identifier: Apache-2.0
#
# Runs inside a clean ubuntu:22.04 (--platform linux/arm64) Docker container:
#   1. Verifies SHA256SUMS and confirms zero CI stub files were packaged into .deb.
#   2. Validates preinst command-shadow rejection across all three suites
#      (/usr/local/bin/llama-cli, /usr/local/bin/whisper-cli, /usr/local/bin/sd-cli).
#   3. Validates smooth upgrade from legacy v1.0.0 dual packages
#      (cv84x6-llama-cpp + libggml-cv84x6) with /data/llama-data/user_keep_test.gguf
#      preserved and legacy packages automatically replaced/removed.
#   4. Opens a clean login shell (bash -lc) with zero env and checks:
#      - which llama-cli / whisper-cli / sd-cli -> /opt/sophon/cv84x6-gguf-jit/bin/*
#      - LLAMA_CACHE == /data/llama-data (mode 1777)
#      - GGML_BACKEND_PATH == /opt/sophon/cv84x6-gguf-jit/libexec/llama/lib/libggml-cv84x6.so
#      - /etc/environment.d/90-cv84x6-gguf-jit.conf
#      - llama-cli --version, whisper-cli --help, sd-cli --help all exit 0 under QEMU arm64
#   5. Verifies dual-ABI dlopen(RTLD_NOW) + dlsym(ggml_backend_init / ggml_backend_cv84x6_reg /
#      ggml_backend_score) for both ABI v3 (llama + whisper) and ABI v4 (sd), plus wrapper
#      ABI auto-switching (default v3 -> v4 for sd-cli, v4 -> v3 for llama/whisper) and
#      respect for custom external GGML_BACKEND_PATH overrides.
#   6. Runs apt-get purge cv84x6-gguf-jit and verifies /opt/sophon/cv84x6-gguf-jit and
#      /etc/{profile.d,environment.d} configs are completely removed while
#      /data/llama-data/user_keep_test.gguf remains intact.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEB_DIR="${DEB_DIR:-}"
STUB_LIB="${STUB_LIB:-}"
DOCKER_IMAGE="${DOCKER_IMAGE:-ubuntu:22.04}"
DOCKER_PLATFORM="${DOCKER_PLATFORM:-linux/arm64}"
INSTALL_PREFIX="${INSTALL_PREFIX:-/opt/sophon/cv84x6-gguf-jit}"
LLAMA_CACHE_DIR="${LLAMA_CACHE_DIR:-/data/llama-data}"
LIBSOPHON_LIB_DIR="${LIBSOPHON_LIB_DIR:-/opt/sophon/libsophon-current/lib}"
APT_MIRROR="${APT_MIRROR:-}"

usage() {
    cat <<EOF
Usage: $(basename "$0") --deb-dir DIR [options]

Run full G5 unified single-.deb lifecycle verification inside an arm64 Ubuntu 22.04 container.

Required:
  --deb-dir DIR           Directory containing cv84x6-gguf-jit_*_arm64.deb and SHA256SUMS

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

# Host-side SHA256SUMS & zero stub leakage check before launching container
(
    cd "${DEB_DIR}"
    sha256sum -c SHA256SUMS
)

if command -v dpkg-deb >/dev/null 2>&1; then
    shopt -s nullglob
    HOST_DEBS=("${DEB_DIR}"/*.deb)
    shopt -u nullglob
    [ "${#HOST_DEBS[@]}" -eq 1 ] || die "Expected exactly 1 unified .deb in ${DEB_DIR}, found ${#HOST_DEBS[@]}"
    for deb in "${HOST_DEBS[@]}"; do
        if dpkg-deb --contents "${deb}" | grep -Eq 'libbmlib\.so|bmlib_runtime\.h|ci_bmlib_stub'; then
            die "CI stub leaked into release archive: $(basename "${deb}")"
        fi
    done
fi

echo "=== Starting G5 ARM64 QEMU unified-.deb container test (image=${DOCKER_IMAGE}, platform=${DOCKER_PLATFORM}) ==="
echo "  DEB_DIR  = ${DEB_DIR}"
echo "  STUB_LIB = ${STUB_LIB}"

docker run --rm \
    --platform "${DOCKER_PLATFORM}" \
    -v "${DEB_DIR}:/work/debs:ro" \
    -v "${STUB_LIB}:/work/stub/libbmlib.so.0:ro" \
    -e "INSTALL_PREFIX=${INSTALL_PREFIX}" \
    -e "LLAMA_CACHE_DIR=${LLAMA_CACHE_DIR}" \
    -e "LIBSOPHON_LIB_DIR=${LIBSOPHON_LIB_DIR}" \
    -e "APT_MIRROR=${APT_MIRROR}" \
    -e "DEBIAN_FRONTEND=noninteractive" \
    "${DOCKER_IMAGE}" \
    bash -euo pipefail -c '
echo "=== [1/6] Container environment, SHA256SUMS & zero stub leakage ==="
uname -m
test "$(uname -m)" = "aarch64"
(cd /work/debs && sha256sum -c SHA256SUMS)

shopt -s nullglob
ALL_DEBS=(/work/debs/*.deb)
PKG_CANDIDATES=(/work/debs/cv84x6-gguf-jit_*_arm64.deb)
shopt -u nullglob
test "${#ALL_DEBS[@]}" -eq 1
test "${#PKG_CANDIDATES[@]}" -eq 1
PKG_DEB="${PKG_CANDIDATES[0]}"
echo "PKG_DEB=${PKG_DEB}"
if dpkg-deb --contents "${PKG_DEB}" | grep -Eq "libbmlib\.so|bmlib_runtime\.h|ci_bmlib_stub"; then
    echo "ERROR: CI stub leaked into ${PKG_DEB}" >&2
    exit 1
fi
echo "PASS: Single unified .deb verified (SHA256SUMS OK, zero CI stub leakage)"

if [ -n "${APT_MIRROR}" ]; then
    sed -i "s|http://ports.ubuntu.com/ubuntu-ports|${APT_MIRROR}|g" /etc/apt/sources.list
fi
apt-get update -qq
apt-get install -y -qq --no-install-recommends python3

# Install local virtual sophon-soc-libsophon providing the 22-symbol ABI stub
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

echo "=== [2/6] Verify preinst command-shadow guard across all 3 suites ==="
mkdir -p /usr/local/bin
for shadow_cmd in llama-cli whisper-cli sd-cli; do
    shadow_path="/usr/local/bin/${shadow_cmd}"
    printf "#!/bin/sh\necho fake-%s\n" "${shadow_cmd}" > "${shadow_path}"
    chmod 0755 "${shadow_path}"

    set +e
    CONFLICT_OUT="$(apt-get install -y "${PKG_DEB}" 2>&1)"
    CONFLICT_RC=$?
    set -e
    if [ "${CONFLICT_RC}" -eq 0 ]; then
        echo "ERROR: preinst failed to reject conflicting ${shadow_path}" >&2
        printf "%s\n" "${CONFLICT_OUT}" >&2
        exit 1
    fi
    if ! printf "%s\n" "${CONFLICT_OUT}" | grep -q "${shadow_path}"; then
        echo "ERROR: preinst rejection output did not mention ${shadow_path}" >&2
        printf "%s\n" "${CONFLICT_OUT}" >&2
        exit 1
    fi
    echo "PASS: preinst rejected conflicting ${shadow_path} (exit=${CONFLICT_RC})"
    rm -f "${shadow_path}"
    dpkg --purge cv84x6-gguf-jit >/dev/null 2>&1 || true
done

echo "=== [3/6] Verify smooth upgrade from legacy v1.0.0 dual packages ==="
LEGACY_ROOT="/tmp/legacy-dual-debs"
mkdir -p "${LEGACY_ROOT}/pkg1/DEBIAN" \
         "${LEGACY_ROOT}/pkg1/opt/sophon/cv84x6-llama-cpp/bin" \
         "${LEGACY_ROOT}/pkg1/etc/profile.d" \
         "${LEGACY_ROOT}/pkg2/DEBIAN" \
         "${LEGACY_ROOT}/pkg2/opt/sophon/cv84x6-llama-cpp/lib" \
         "${LEGACY_ROOT}/pkg2/etc/profile.d"

printf "#!/bin/sh\necho legacy-llama\n" > "${LEGACY_ROOT}/pkg1/opt/sophon/cv84x6-llama-cpp/bin/llama-cli"
chmod 0755 "${LEGACY_ROOT}/pkg1/opt/sophon/cv84x6-llama-cpp/bin/llama-cli"
printf "# legacy profile\n" > "${LEGACY_ROOT}/pkg1/etc/profile.d/cv84x6-llama-cpp.sh"
cat > "${LEGACY_ROOT}/pkg1/DEBIAN/control" <<EOF
Package: cv84x6-llama-cpp
Version: 1.0.0
Architecture: arm64
Maintainer: CI Verification <noreply@example.com>
Section: utils
Priority: optional
Description: Legacy v1.0.0 dual-deb placeholder (cv84x6-llama-cpp)
EOF

printf "legacy-plugin\n" > "${LEGACY_ROOT}/pkg2/opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so"
printf "# legacy plugin profile\n" > "${LEGACY_ROOT}/pkg2/etc/profile.d/cv84x6-gguf-jit.sh"
cat > "${LEGACY_ROOT}/pkg2/DEBIAN/control" <<EOF
Package: libggml-cv84x6
Version: 1.0.0
Architecture: arm64
Maintainer: CI Verification <noreply@example.com>
Section: libs
Priority: optional
Depends: cv84x6-llama-cpp (>= 1.0.0), sophon-soc-libsophon
Description: Legacy v1.0.0 dual-deb placeholder (libggml-cv84x6)
EOF

dpkg-deb --root-owner-group --build "${LEGACY_ROOT}/pkg1" "${LEGACY_ROOT}/cv84x6-llama-cpp_1.0.0_arm64.deb"
dpkg-deb --root-owner-group --build "${LEGACY_ROOT}/pkg2" "${LEGACY_ROOT}/libggml-cv84x6_1.0.0_arm64.deb"
apt-get install -y "${LEGACY_ROOT}/cv84x6-llama-cpp_1.0.0_arm64.deb" "${LEGACY_ROOT}/libggml-cv84x6_1.0.0_arm64.deb"
rm -rf "${LEGACY_ROOT}"

# Create user model sentinel before upgrading from legacy dual-deb to unified single-deb
mkdir -p "${LLAMA_CACHE_DIR}"
SENTINEL="${LLAMA_CACHE_DIR}/user_keep_test.gguf"
printf "cv84x6-user-data-preservation-test-payload\n" > "${SENTINEL}"
BEFORE_SHA="$(sha256sum "${SENTINEL}" | awk "{print \$1}")"

# Smooth APT upgrade/replacement to unified cv84x6-gguf-jit
apt-get install -y "${PKG_DEB}"

for legacy_pkg in cv84x6-llama-cpp libggml-cv84x6; do
    STATUS="$(dpkg-query -W -f="\${Status}\n" "${legacy_pkg}" 2>/dev/null || true)"
    case "${STATUS}" in
        *"install ok installed"*)
            echo "ERROR: legacy package ${legacy_pkg} is still installed after upgrade: ${STATUS}" >&2
            exit 1
            ;;
    esac
done
test -f "${SENTINEL}"
UPGRADE_SHA="$(sha256sum "${SENTINEL}" | awk "{print \$1}")"
test "${BEFORE_SHA}" = "${UPGRADE_SHA}"
echo "PASS: Smooth upgrade replaced legacy dual packages and preserved ${SENTINEL} (sha256=${UPGRADE_SHA})"

echo "=== [4/6] Verify zero-env login shell (bash -lc), environment.d & 3-suite CLI execution ==="
env -i HOME=/root USER=root TERM=xterm \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    INSTALL_PREFIX="${INSTALL_PREFIX}" \
    LLAMA_CACHE_DIR="${LLAMA_CACHE_DIR}" \
    bash -lc '\''
set -euo pipefail
for cmd in llama-cli whisper-cli sd-cli; do
    GOT="$(command -v "${cmd}")"
    EXP="${INSTALL_PREFIX}/bin/${cmd}"
    echo "which ${cmd} = ${GOT}"
    test "${GOT}" = "${EXP}"
done
echo "GGML_BACKEND_PATH = ${GGML_BACKEND_PATH:-<unset>}"
echo "LLAMA_CACHE       = ${LLAMA_CACHE:-<unset>}"
test "${GGML_BACKEND_PATH:-}" = "${INSTALL_PREFIX}/libexec/llama/lib/libggml-cv84x6.so"
test "${LLAMA_CACHE:-}" = "${LLAMA_CACHE_DIR}"

test -d "${LLAMA_CACHE_DIR}"
CACHE_MODE="$(stat -c "%a" "${LLAMA_CACHE_DIR}")"
echo "LLAMA_CACHE mode  = ${CACHE_MODE}"
test "${CACHE_MODE}" = "1777"

test -f /etc/environment.d/90-cv84x6-gguf-jit.conf
if [ -x /usr/lib/systemd/user-environment-generators/30-systemd-environment-d-generator ]; then
    GEN_OUT="$(/usr/lib/systemd/user-environment-generators/30-systemd-environment-d-generator)"
    printf "%s\n" "${GEN_OUT}" | grep -qx "LLAMA_CACHE=${LLAMA_CACHE_DIR}"
    printf "%s\n" "${GEN_OUT}" | grep -qx "GGML_BACKEND_PATH=${INSTALL_PREFIX}/libexec/llama/lib/libggml-cv84x6.so"
    echo "PASS: systemd 30-systemd-environment-d-generator verified"
else
    python3 - "${INSTALL_PREFIX}" "${LLAMA_CACHE_DIR}" <<PY
import sys
prefix, cache_dir = sys.argv[1], sys.argv[2]
env_map = {}
with open("/etc/environment.d/90-cv84x6-gguf-jit.conf", "r", encoding="utf-8") as f:
    for raw in f:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        k, v = line.split("=", 1)
        env_map[k.strip()] = v.strip()
assert env_map.get("LLAMA_CACHE") == cache_dir, f"Unexpected LLAMA_CACHE: {env_map}"
assert env_map.get("GGML_BACKEND_PATH") == f"{prefix}/libexec/llama/lib/libggml-cv84x6.so", f"Unexpected GGML_BACKEND_PATH: {env_map}"
print("PASS: /etc/environment.d/90-cv84x6-gguf-jit.conf parsed:", env_map)
PY
fi

echo "--- llama-cli --version ---"
llama-cli --version
echo "--- whisper-cli --help (head) ---"
WHISPER_HELP="$(whisper-cli --help 2>&1)"
printf "%s\n" "${WHISPER_HELP}" | sed -n "1,5p"
echo "--- sd-cli --help (head) ---"
SD_HELP="$(sd-cli --help 2>&1)"
printf "%s\n" "${SD_HELP}" | sed -n "1,5p"
echo "PASS: All 3 upstream suites executed cleanly under QEMU arm64"
'\''

echo "=== [5/6] Verify dual-ABI dlopen(RTLD_NOW) + dlsym & wrapper ABI routing ==="
# Test 5a: ABI v3 plugin (llama)
python3 - "${INSTALL_PREFIX}/libexec/llama/lib/libggml-cv84x6.so" <<PY
import ctypes, os, sys
so_path = sys.argv[1]
lib = ctypes.CDLL(so_path, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
init_fn = getattr(lib, "ggml_backend_init")
reg_fn = getattr(lib, "ggml_backend_cv84x6_reg")
score_fn = getattr(lib, "ggml_backend_score")
assert init_fn is not None and reg_fn is not None and score_fn is not None
score_fn.restype = ctypes.c_int
score_val = score_fn()
assert score_val == 0, f"Expected ABI v3 score=0 against stub, got {score_val}"
print(f"PASS: ABI v3 dlopen({so_path}, RTLD_NOW) + dlsym OK (stub score={score_val})")
PY

# Test 5b: ABI v3 plugin loaded against whisper.cpp libggml-base.so.1
python3 - "${INSTALL_PREFIX}/libexec/whisper/lib/libggml-base.so.1" "${INSTALL_PREFIX}/libexec/whisper/lib/libggml-cv84x6.so" <<PY
import ctypes, os, sys
base_so, plugin_so = sys.argv[1], sys.argv[2]
ctypes.CDLL(base_so, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
lib = ctypes.CDLL(plugin_so, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
score_fn = getattr(lib, "ggml_backend_score")
score_fn.restype = ctypes.c_int
score_val = score_fn()
assert score_val == 0, f"Expected whisper ABI v3 score=0 against stub, got {score_val}"
print(f"PASS: Whisper ABI v3 dlopen({plugin_so} on {base_so}) + dlsym OK (stub score={score_val})")
PY

# Test 5c: ABI v4 plugin (stable-diffusion) in isolated process
python3 - "${INSTALL_PREFIX}/libexec/sd/lib/libggml-cv84x6.so" <<PY
import ctypes, os, sys
so_path = sys.argv[1]
lib = ctypes.CDLL(so_path, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
init_fn = getattr(lib, "ggml_backend_init")
reg_fn = getattr(lib, "ggml_backend_cv84x6_reg")
score_fn = getattr(lib, "ggml_backend_score")
assert init_fn is not None and reg_fn is not None and score_fn is not None
score_fn.restype = ctypes.c_int
score_val = score_fn()
assert score_val == 0, f"Expected ABI v4 score=0 against stub, got {score_val}"
print(f"PASS: ABI v4 dlopen({so_path}, RTLD_NOW) + dlsym OK (stub score={score_val})")
PY

# Test 5d: Wrapper ABI auto-switching & custom external override preservation
V3_SO="${INSTALL_PREFIX}/libexec/llama/lib/libggml-cv84x6.so"
V4_SO="${INSTALL_PREFIX}/libexec/sd/lib/libggml-cv84x6.so"
CUSTOM_SO="/tmp/custom-external-backend.so"

# Default v3 -> sd-cli must auto-switch to v4
SD_TRACE="$(GGML_BACKEND_PATH="${V3_SO}" sh -x "${INSTALL_PREFIX}/bin/sd-cli" --help 2>&1 >/dev/null)"
printf "%s\n" "${SD_TRACE}" | grep -Fq "export GGML_BACKEND_PATH=${V4_SO}"
echo "PASS: bin/sd-cli auto-switched GGML_BACKEND_PATH from default ABI v3 to ABI v4"

# Custom external GGML_BACKEND_PATH -> sd-cli must NOT override it
SD_CUSTOM_TRACE="$(GGML_BACKEND_PATH="${CUSTOM_SO}" sh -x "${INSTALL_PREFIX}/bin/sd-cli" --help 2>&1 >/dev/null)"
if printf "%s\n" "${SD_CUSTOM_TRACE}" | grep -Fq "export GGML_BACKEND_PATH="; then
    echo "ERROR: bin/sd-cli overwrote custom external GGML_BACKEND_PATH" >&2
    printf "%s\n" "${SD_CUSTOM_TRACE}" >&2
    exit 1
fi
echo "PASS: bin/sd-cli respected custom external GGML_BACKEND_PATH=${CUSTOM_SO}"

# v4 -> llama-cli & whisper-cli must auto-switch back to v3; custom external must be preserved
for v3_cmd in llama-cli whisper-cli; do
    flag="--version"
    [ "${v3_cmd}" = "whisper-cli" ] && flag="--help"
    TRACE_SW="$(GGML_BACKEND_PATH="${V4_SO}" sh -x "${INSTALL_PREFIX}/bin/${v3_cmd}" "${flag}" 2>&1 >/dev/null)"
    printf "%s\n" "${TRACE_SW}" | grep -Fq "export GGML_BACKEND_PATH=${V3_SO}"
    TRACE_CU="$(GGML_BACKEND_PATH="${CUSTOM_SO}" sh -x "${INSTALL_PREFIX}/bin/${v3_cmd}" "${flag}" 2>&1 >/dev/null)"
    if printf "%s\n" "${TRACE_CU}" | grep -Fq "export GGML_BACKEND_PATH="; then
        echo "ERROR: bin/${v3_cmd} overwrote custom external GGML_BACKEND_PATH" >&2
        exit 1
    fi
done
echo "PASS: bin/llama-cli and bin/whisper-cli auto-switched v4->v3 and respected custom external override"

echo "=== [6/6] Verify clean apt-get purge & user data preservation ==="
apt-get purge -y cv84x6-gguf-jit

test ! -e "${INSTALL_PREFIX}"
test ! -e /etc/profile.d/cv84x6-gguf-jit.sh
test ! -e /etc/environment.d/90-cv84x6-gguf-jit.conf
! dpkg -s cv84x6-gguf-jit >/dev/null 2>&1

test -f "${SENTINEL}"
AFTER_SHA="$(sha256sum "${SENTINEL}" | awk "{print \$1}")"
test "${BEFORE_SHA}" = "${AFTER_SHA}"
echo "PASS: Purge removed ${INSTALL_PREFIX} and conffiles while preserving ${SENTINEL} (sha256=${AFTER_SHA})"

echo "=== G5 ARM64 QEMU UNIFIED SINGLE-DEB ACCEPTANCE PASSED (6/6) ==="
'
