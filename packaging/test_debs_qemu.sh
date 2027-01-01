#!/usr/bin/env bash
# G5 Hardware-Free ARM64 QEMU Container Acceptance Test for Unified Single .deb.
#
# SPDX-License-Identifier: Apache-2.0
#
# Runs inside a clean ubuntu:22.04 (--platform linux/arm64) Docker container:
#   1. Verifies SHA256SUMS / .sha256 and confirms zero CI stub files were packaged.
#   2. Validates preinst command-shadow rejection across all four suites
#      (llama-cli, whisper-cli, sd-cli, llama-omni-server).
#   3. Validates smooth upgrade from legacy dual packages:
#      - either real legacy v1.4.x dual .debs (--old-main-deb + --old-omni-deb)
#      - or synthetic legacy cv84x6-llama-cpp + libggml-cv84x6 + cv84x6-gguf-jit-omni
#      confirming legacy packages are automatically replaced/removed, old omni
#      conffiles are cleaned up, and /data/llama-data/user_keep_test.gguf is preserved.
#   4. Opens a clean login shell (bash -lc) with zero env and checks:
#      - 18 wrappers in /opt/sophon/cv84x6-gguf-jit/bin
#      - which llama-cli / whisper-cli / sd-cli / llama-omni-server / llama-omni-cli
#      - LLAMA_CACHE == /data/llama-data (mode 1777)
#      - GGML_BACKEND_PATH == /opt/sophon/cv84x6-gguf-jit/libexec/llama/lib/libggml-cv84x6.so
#      - /etc/environment.d/90-cv84x6-gguf-jit.conf & /usr/share/doc/cv84x6-gguf-jit/*
#      - llama-cli --version, whisper-cli --help, sd-cli --help,
#        llama-omni-server --help, llama-omni-cli --help all exit 0 under QEMU arm64
#   5. Verifies 4-suite dlopen(RTLD_NOW) + dlsym (llama v3, whisper v3, sd v4, omni)
#      plus wrapper ABI auto-switching, custom GGML_BACKEND_PATH preservation, and
#      llama-omni-* default OMNI_O5_WARMUP_SPEECH=1 / =0 override.
#   6. Runs apt-get purge cv84x6-gguf-jit and verifies /opt/sophon/cv84x6-gguf-jit and
#      /etc/{profile.d,environment.d} configs are completely removed while
#      /data/llama-data/user_keep_test.gguf remains intact.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEB_DIR="${DEB_DIR:-}"
STUB_LIB="${STUB_LIB:-}"
OLD_MAIN_DEB="${OLD_MAIN_DEB:-}"
OLD_OMNI_DEB="${OLD_OMNI_DEB:-}"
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
  --stub-lib PATH         Path to 25-symbol CI libbmlib.so.0 stub (if omitted,
                          built automatically via packaging/ci_bmlib_stub/build_stub.sh)
  --old-main-deb PATH     Optional real legacy cv84x6-gguf-jit_*_arm64.deb (e.g. v1.4.2)
                          to test real dual-deb -> unified single-deb in-place upgrade
  --old-omni-deb PATH     Optional real legacy cv84x6-gguf-jit-omni_*_arm64.deb (e.g. v1.4.2)
                          paired with --old-main-deb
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
        --old-main-deb)      OLD_MAIN_DEB="$2"; shift 2 ;;
        --old-omni-deb)      OLD_OMNI_DEB="$2"; shift 2 ;;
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

if [ -n "${OLD_MAIN_DEB}" ] || [ -n "${OLD_OMNI_DEB}" ]; then
    [ -f "${OLD_MAIN_DEB}" ] || die "OLD_MAIN_DEB not found: ${OLD_MAIN_DEB}"
    [ -f "${OLD_OMNI_DEB}" ] || die "OLD_OMNI_DEB not found: ${OLD_OMNI_DEB}"
    OLD_MAIN_DEB="$(cd "$(dirname "${OLD_MAIN_DEB}")" && pwd)/$(basename "${OLD_MAIN_DEB}")"
    OLD_OMNI_DEB="$(cd "$(dirname "${OLD_OMNI_DEB}")" && pwd)/$(basename "${OLD_OMNI_DEB}")"
fi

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

shopt -s nullglob
ARM64_DEBS=("${DEB_DIR}"/cv84x6-gguf-jit_*_arm64.deb)
shopt -u nullglob
[ "${#ARM64_DEBS[@]}" -eq 1 ] || die "Expected exactly 1 arm64 unified .deb in ${DEB_DIR}, found ${#ARM64_DEBS[@]}"
PKG_BASE="$(basename "${ARM64_DEBS[0]}")"

# Host-side SHA256SUMS & zero stub leakage check before launching container
(
    cd "${DEB_DIR}"
    if [ -f "${PKG_BASE}.sha256" ]; then
        sha256sum -c "${PKG_BASE}.sha256"
    fi
    grep " ${PKG_BASE}$" SHA256SUMS | sha256sum -c -
)

audit_deb_no_stub() {
    local deb_path="$1"
    local deb_label="$2"
    local listing_file err_file grep_rc
    listing_file="$(mktemp "${TMP_WORK}/deb-contents.XXXXXX")"
    err_file="${listing_file}.err"
    if ! dpkg-deb --contents "${deb_path}" > "${listing_file}" 2>"${err_file}"; then
        if [ -s "${err_file}" ]; then
            cat "${err_file}" >&2
        fi
        rm -f "${listing_file}" "${err_file}"
        die "Failed to list .deb archive contents (corrupt or unreadable): ${deb_label}"
    fi
    if [ ! -s "${listing_file}" ]; then
        rm -f "${listing_file}" "${err_file}"
        die "Empty .deb archive listing (corrupt archive): ${deb_label}"
    fi
    set +e
    grep -Eq 'libbmlib\.so|bmlib_runtime\.h|ci_bmlib_stub' "${listing_file}"
    grep_rc=$?
    set -e
    rm -f "${listing_file}" "${err_file}"
    if [ "${grep_rc}" -eq 0 ]; then
        die "CI stub leaked into release archive: ${deb_label}"
    elif [ "${grep_rc}" -ne 1 ]; then
        die "Error scanning .deb archive listing for ${deb_label} (grep rc=${grep_rc})"
    fi
}

if command -v dpkg-deb >/dev/null 2>&1; then
    audit_deb_no_stub "${ARM64_DEBS[0]}" "${PKG_BASE}"
fi

EXTRA_DOCKER_MOUNTS=()
HAS_REAL_OLD_DUAL=0
if [ -n "${OLD_MAIN_DEB}" ] && [ -n "${OLD_OMNI_DEB}" ]; then
    EXTRA_DOCKER_MOUNTS+=(
        -v "${OLD_MAIN_DEB}:/work/old/old-main.deb:ro"
        -v "${OLD_OMNI_DEB}:/work/old/old-omni.deb:ro"
    )
    HAS_REAL_OLD_DUAL=1
fi

echo "=== Starting G5 ARM64 QEMU unified-.deb container test (image=${DOCKER_IMAGE}, platform=${DOCKER_PLATFORM}) ==="
echo "  DEB_DIR           = ${DEB_DIR} (${PKG_BASE})"
echo "  STUB_LIB          = ${STUB_LIB}"
echo "  HAS_REAL_OLD_DUAL = ${HAS_REAL_OLD_DUAL}"

docker run --rm \
    --platform "${DOCKER_PLATFORM}" \
    -v "${DEB_DIR}:/work/debs:ro" \
    -v "${STUB_LIB}:/work/stub/libbmlib.so.0:ro" \
    "${EXTRA_DOCKER_MOUNTS[@]}" \
    -e "PKG_BASE=${PKG_BASE}" \
    -e "HAS_REAL_OLD_DUAL=${HAS_REAL_OLD_DUAL}" \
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
(
    cd /work/debs
    if [ -f "${PKG_BASE}.sha256" ]; then
        sha256sum -c "${PKG_BASE}.sha256"
    fi
    grep " ${PKG_BASE}$" SHA256SUMS | sha256sum -c -
)

PKG_DEB="/work/debs/${PKG_BASE}"
test -f "${PKG_DEB}"
echo "PKG_DEB=${PKG_DEB}"
DEB_LISTING_FILE="$(mktemp /tmp/deb-contents.XXXXXX)"
if ! dpkg-deb --contents "${PKG_DEB}" > "${DEB_LISTING_FILE}"; then
    rm -f "${DEB_LISTING_FILE}"
    echo "ERROR: Failed to list .deb archive contents (corrupt or unreadable): ${PKG_DEB}" >&2
    exit 1
fi
if [ ! -s "${DEB_LISTING_FILE}" ]; then
    rm -f "${DEB_LISTING_FILE}"
    echo "ERROR: Empty .deb archive listing (corrupt archive): ${PKG_DEB}" >&2
    exit 1
fi
set +e
grep -Eq "libbmlib\.so|bmlib_runtime\.h|ci_bmlib_stub" "${DEB_LISTING_FILE}"
STUB_RC=$?
set -e
rm -f "${DEB_LISTING_FILE}"
if [ "${STUB_RC}" -eq 0 ]; then
    echo "ERROR: CI stub leaked into ${PKG_DEB}" >&2
    exit 1
elif [ "${STUB_RC}" -ne 1 ]; then
    echo "ERROR: Failed scanning .deb listing for ${PKG_DEB} (grep rc=${STUB_RC})" >&2
    exit 1
fi
echo "PASS: Single unified arm64 .deb verified (SHA256 OK, zero CI stub leakage)"

if [ -n "${APT_MIRROR}" ]; then
    sed -i "s|http://ports.ubuntu.com/ubuntu-ports|${APT_MIRROR}|g" /etc/apt/sources.list
fi
apt-get update -qq
rm -f /etc/dpkg/dpkg.cfg.d/excludes
apt-get install -y -qq --no-install-recommends python3

# Install local virtual sophon-soc-libsophon providing the 25-symbol ABI stub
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
Description: Virtual test-only sophon-soc-libsophon meta-package with 25-symbol ABI stub
EOF
dpkg-deb --root-owner-group --build "${META_DIR}" /tmp/sophon-soc-libsophon_ci_arm64.deb
dpkg -i /tmp/sophon-soc-libsophon_ci_arm64.deb
rm -rf "${META_DIR}" /tmp/sophon-soc-libsophon_ci_arm64.deb

echo "=== [2/6] Verify preinst command-shadow guard across all 4 suites ==="
mkdir -p /usr/local/bin
for shadow_cmd in llama-cli whisper-cli sd-cli llama-omni-server; do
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

echo "=== [3/6] Verify smooth upgrade from legacy dual packages to unified single-deb ==="
mkdir -p "${LLAMA_CACHE_DIR}"
SENTINEL="${LLAMA_CACHE_DIR}/user_keep_test.gguf"
printf "cv84x6-user-data-preservation-test-payload\n" > "${SENTINEL}"
BEFORE_SHA="$(sha256sum "${SENTINEL}" | awk "{print \$1}")"

if [ "${HAS_REAL_OLD_DUAL}" = "1" ]; then
    echo "--- Installing real legacy dual packages (/work/old/old-main.deb + /work/old/old-omni.deb) ---"
    apt-get install -y /work/old/old-main.deb /work/old/old-omni.deb
    echo "Installed legacy main: $(dpkg-query -W -f="\${Version}" cv84x6-gguf-jit)"
    echo "Installed legacy omni: $(dpkg-query -W -f="\${Version}" cv84x6-gguf-jit-omni)"
    test -f /etc/profile.d/cv84x6-gguf-jit-omni.sh
    test -f /etc/environment.d/91-cv84x6-gguf-jit-omni.conf
    # Smooth APT upgrade replacing dual packages with single unified package
    apt-get install -y --allow-downgrades "${PKG_DEB}"
    LEGACY_CHECK_PKGS=(cv84x6-gguf-jit-omni)
else
    echo "--- Installing synthetic legacy v1.0.0 dual + v1.4.2 omni packages ---"
    LEGACY_ROOT="/tmp/legacy-dual-debs"
    mkdir -p "${LEGACY_ROOT}/pkg1/DEBIAN" \
             "${LEGACY_ROOT}/pkg1/opt/sophon/cv84x6-llama-cpp/bin" \
             "${LEGACY_ROOT}/pkg1/etc/profile.d" \
             "${LEGACY_ROOT}/pkg2/DEBIAN" \
             "${LEGACY_ROOT}/pkg2/opt/sophon/cv84x6-llama-cpp/lib" \
             "${LEGACY_ROOT}/pkg2/etc/profile.d" \
             "${LEGACY_ROOT}/pkg3/DEBIAN" \
             "${LEGACY_ROOT}/pkg3/opt/sophon/cv84x6-gguf-jit-omni/bin" \
             "${LEGACY_ROOT}/pkg3/etc/profile.d" \
             "${LEGACY_ROOT}/pkg3/etc/environment.d"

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

    printf "#!/bin/sh\necho legacy-omni\n" > "${LEGACY_ROOT}/pkg3/opt/sophon/cv84x6-gguf-jit-omni/bin/llama-omni-server"
    chmod 0755 "${LEGACY_ROOT}/pkg3/opt/sophon/cv84x6-gguf-jit-omni/bin/llama-omni-server"
    printf "# legacy omni profile\n" > "${LEGACY_ROOT}/pkg3/etc/profile.d/cv84x6-gguf-jit-omni.sh"
    printf "PATH=\${PATH}:/opt/sophon/cv84x6-gguf-jit-omni/bin\n" > "${LEGACY_ROOT}/pkg3/etc/environment.d/91-cv84x6-gguf-jit-omni.conf"
    cat > "${LEGACY_ROOT}/pkg3/DEBIAN/conffiles" <<EOF
/etc/profile.d/cv84x6-gguf-jit-omni.sh
/etc/environment.d/91-cv84x6-gguf-jit-omni.conf
EOF
    cat > "${LEGACY_ROOT}/pkg3/DEBIAN/control" <<EOF
Package: cv84x6-gguf-jit-omni
Version: 1.4.2
Architecture: arm64
Maintainer: CI Verification <noreply@example.com>
Section: utils
Priority: optional
Depends: sophon-soc-libsophon
Description: Legacy standalone omni package placeholder
EOF

    dpkg-deb --root-owner-group --build "${LEGACY_ROOT}/pkg1" "${LEGACY_ROOT}/cv84x6-llama-cpp_1.0.0_arm64.deb"
    dpkg-deb --root-owner-group --build "${LEGACY_ROOT}/pkg2" "${LEGACY_ROOT}/libggml-cv84x6_1.0.0_arm64.deb"
    dpkg-deb --root-owner-group --build "${LEGACY_ROOT}/pkg3" "${LEGACY_ROOT}/cv84x6-gguf-jit-omni_1.4.2_arm64.deb"
    apt-get install -y "${LEGACY_ROOT}/cv84x6-llama-cpp_1.0.0_arm64.deb" \
                       "${LEGACY_ROOT}/libggml-cv84x6_1.0.0_arm64.deb" \
                       "${LEGACY_ROOT}/cv84x6-gguf-jit-omni_1.4.2_arm64.deb"
    rm -rf "${LEGACY_ROOT}"
    apt-get install -y "${PKG_DEB}"
    LEGACY_CHECK_PKGS=(cv84x6-llama-cpp libggml-cv84x6 cv84x6-gguf-jit-omni)
fi

for legacy_pkg in "${LEGACY_CHECK_PKGS[@]}"; do
    STATUS="$(dpkg-query -W -f="\${Status}\n" "${legacy_pkg}" 2>/dev/null || true)"
    case "${STATUS}" in
        *"install ok installed"*)
            echo "ERROR: legacy package ${legacy_pkg} is still installed after upgrade: ${STATUS}" >&2
            exit 1
            ;;
    esac
done
test ! -e /etc/profile.d/cv84x6-gguf-jit-omni.sh
test ! -e /etc/environment.d/91-cv84x6-gguf-jit-omni.conf
test -f "${SENTINEL}"
UPGRADE_SHA="$(sha256sum "${SENTINEL}" | awk "{print \$1}")"
test "${BEFORE_SHA}" = "${UPGRADE_SHA}"
echo "PASS: Smooth upgrade replaced legacy packages, cleaned legacy omni conffiles, and preserved ${SENTINEL} (sha256=${UPGRADE_SHA})"

echo "=== [4/6] Verify zero-env login shell (bash -lc), 18 wrappers & 4-suite CLI execution ==="
BIN_COUNT="$(find "${INSTALL_PREFIX}/bin" -mindepth 1 -maxdepth 1 | wc -l | tr -d "[:space:]")"
test "${BIN_COUNT}" -eq 18
test -f /usr/share/doc/cv84x6-gguf-jit/LICENSE.llama-cpp-omni
test -f /usr/share/doc/cv84x6-gguf-jit/llama-cpp-omni-fixes.patch
test -f /usr/share/doc/cv84x6-gguf-jit/README.upstream

env -i HOME=/root USER=root TERM=xterm \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    INSTALL_PREFIX="${INSTALL_PREFIX}" \
    LLAMA_CACHE_DIR="${LLAMA_CACHE_DIR}" \
    bash -lc '\''
set -euo pipefail
for cmd in llama-cli whisper-cli sd-cli llama-omni-server llama-omni-cli; do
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
assert env_map.get("LLAMA_CACHE") == cache_dir, "Unexpected LLAMA_CACHE: {}".format(env_map)
assert env_map.get("GGML_BACKEND_PATH") == "{}/libexec/llama/lib/libggml-cv84x6.so".format(prefix), "Unexpected GGML_BACKEND_PATH: {}".format(env_map)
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
echo "--- llama-omni-server --help (head) ---"
OMNI_SRV_HELP="$(llama-omni-server --help 2>&1)"
printf "%s\n" "${OMNI_SRV_HELP}" | sed -n "1,5p"
echo "--- llama-omni-cli --help (head) ---"
OMNI_CLI_HELP="$(llama-omni-cli --help 2>&1)"
printf "%s\n" "${OMNI_CLI_HELP}" | sed -n "1,5p"
echo "PASS: All 4 upstream suites executed cleanly under QEMU arm64"
'\''

echo "=== [5/6] Verify 4-suite dlopen(RTLD_NOW) + dlsym & wrapper ABI/warmup routing ==="
# Test 5a: ABI v3 plugin (llama)
python3 - "${INSTALL_PREFIX}/libexec/llama/lib/libggml-cv84x6.so" <<PY
import ctypes, os, sys
so_path = sys.argv[1]
lib = ctypes.CDLL(so_path, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
for fn in ("ggml_backend_init", "ggml_backend_cv84x6_reg", "ggml_backend_score"):
    assert getattr(lib, fn) is not None
lib.ggml_backend_score.restype = ctypes.c_int
score_val = lib.ggml_backend_score()
assert score_val == 0, "Expected ABI v3 score=0 against stub, got {}".format(score_val)
print("PASS: ABI v3 dlopen({}, RTLD_NOW) + dlsym OK (stub score={})".format(so_path, score_val))
PY

# Test 5b: ABI v3 plugin loaded against whisper.cpp libggml-base.so.1
python3 - "${INSTALL_PREFIX}/libexec/whisper/lib/libggml-base.so.1" "${INSTALL_PREFIX}/libexec/whisper/lib/libggml-cv84x6.so" <<PY
import ctypes, os, sys
base_so, plugin_so = sys.argv[1], sys.argv[2]
ctypes.CDLL(base_so, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
lib = ctypes.CDLL(plugin_so, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
lib.ggml_backend_score.restype = ctypes.c_int
score_val = lib.ggml_backend_score()
assert score_val == 0, "Expected whisper ABI v3 score=0 against stub, got {}".format(score_val)
print("PASS: Whisper ABI v3 dlopen({} on {}) + dlsym OK (stub score={})".format(plugin_so, base_so, score_val))
PY

# Test 5c: ABI v4 plugin (stable-diffusion) in isolated process
python3 - "${INSTALL_PREFIX}/libexec/sd/lib/libggml-cv84x6.so" <<PY
import ctypes, os, sys
so_path = sys.argv[1]
lib = ctypes.CDLL(so_path, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
for fn in ("ggml_backend_init", "ggml_backend_cv84x6_reg", "ggml_backend_score"):
    assert getattr(lib, fn) is not None
lib.ggml_backend_score.restype = ctypes.c_int
score_val = lib.ggml_backend_score()
assert score_val == 0, "Expected ABI v4 score=0 against stub, got {}".format(score_val)
print("PASS: ABI v4 dlopen({}, RTLD_NOW) + dlsym OK (stub score={})".format(so_path, score_val))
PY

# Test 5d: Omni plugin loaded against omni libggml-base.so.0 in isolated process
python3 - "${INSTALL_PREFIX}/libexec/omni/lib/libggml-base.so.0" "${INSTALL_PREFIX}/libexec/omni/lib/libggml-cv84x6.so" <<PY
import ctypes, os, sys
base_so, plugin_so = sys.argv[1], sys.argv[2]
ctypes.CDLL(base_so, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
lib = ctypes.CDLL(plugin_so, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
for fn in ("ggml_backend_init", "ggml_backend_cv84x6_reg", "ggml_backend_score"):
    assert getattr(lib, fn) is not None
lib.ggml_backend_score.restype = ctypes.c_int
score_val = lib.ggml_backend_score()
assert score_val == 0, "Expected omni score=0 against stub, got {}".format(score_val)
print("PASS: Omni dlopen({} on {}) + dlsym OK (stub score={})".format(plugin_so, base_so, score_val))
PY

# Test 5e: Wrapper ABI auto-switching, omni warmup defaults, & custom external override preservation
V3_SO="${INSTALL_PREFIX}/libexec/llama/lib/libggml-cv84x6.so"
V4_SO="${INSTALL_PREFIX}/libexec/sd/lib/libggml-cv84x6.so"
OMNI_SO="${INSTALL_PREFIX}/libexec/omni/lib/libggml-cv84x6.so"
CUSTOM_SO="/tmp/custom-external-backend.so"

# Probe actual child process environment exported by a wrapper without relying on
# shell-specific `sh -x` trace formatting across dash/bash.
probe_wrapper_env() {
    local wrap_path="$1"
    local exp_exec="$2"
    shift 2
    grep -Fq "exec \"${exp_exec}\" \"\$@\"" "${wrap_path}" || {
        echo "ERROR: wrapper ${wrap_path} missing expected exec target ${exp_exec}" >&2
        return 1
    }
    local probe_tmp out rc=0
    probe_tmp="$(mktemp /tmp/cv84x6-wrap-probe.XXXXXX)"
    sed "s|exec \"${exp_exec}\" \"\\\$@\"|exec env|" "${wrap_path}" > "${probe_tmp}"
    chmod 0755 "${probe_tmp}"
    out="$(env -i PATH=/usr/bin:/bin "$@" sh "${probe_tmp}")" || rc=$?
    rm -f "${probe_tmp}"
    [ "${rc}" -eq 0 ] || return "${rc}"
    printf "%s\n" "${out}"
}

# Default v3 -> sd-cli must auto-switch to v4
ENV_SD="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/sd-cli" "${INSTALL_PREFIX}/libexec/sd/bin/sd-cli" GGML_BACKEND_PATH="${V3_SO}")"
printf "%s\n" "${ENV_SD}" | grep -Fxq "GGML_BACKEND_PATH=${V4_SO}"
echo "PASS: bin/sd-cli auto-switched GGML_BACKEND_PATH from default ABI v3 to ABI v4"

# Custom external GGML_BACKEND_PATH -> sd-cli must NOT override it
ENV_SD_CU="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/sd-cli" "${INSTALL_PREFIX}/libexec/sd/bin/sd-cli" GGML_BACKEND_PATH="${CUSTOM_SO}")"
printf "%s\n" "${ENV_SD_CU}" | grep -Fxq "GGML_BACKEND_PATH=${CUSTOM_SO}"
echo "PASS: bin/sd-cli respected custom external GGML_BACKEND_PATH=${CUSTOM_SO}"

# v4 / omni -> llama-cli & whisper-cli must auto-switch back to v3; custom external must be preserved
for v3_cmd in llama-cli whisper-cli; do
    suite_dir="llama"
    [ "${v3_cmd}" = "whisper-cli" ] && suite_dir="whisper"
    ENV_SW="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/${v3_cmd}" "${INSTALL_PREFIX}/libexec/${suite_dir}/bin/${v3_cmd}" GGML_BACKEND_PATH="${V4_SO}")"
    printf "%s\n" "${ENV_SW}" | grep -Fxq "GGML_BACKEND_PATH=${V3_SO}"
    ENV_SW2="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/${v3_cmd}" "${INSTALL_PREFIX}/libexec/${suite_dir}/bin/${v3_cmd}" GGML_BACKEND_PATH="${OMNI_SO}")"
    printf "%s\n" "${ENV_SW2}" | grep -Fxq "GGML_BACKEND_PATH=${V3_SO}"
    ENV_CU="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/${v3_cmd}" "${INSTALL_PREFIX}/libexec/${suite_dir}/bin/${v3_cmd}" GGML_BACKEND_PATH="${CUSTOM_SO}")"
    printf "%s\n" "${ENV_CU}" | grep -Fxq "GGML_BACKEND_PATH=${CUSTOM_SO}"
done
echo "PASS: bin/llama-cli and bin/whisper-cli auto-switched v4/omni->v3 and respected custom override"

# Omni wrappers: default OMNI_O5_WARMUP_SPEECH=1, OMNI_T2W_DEVICE=gpu:0, auto-route to omni plugin, respect =0 override
for omni_cmd in llama-omni-server llama-omni-cli; do
    ENV_DEF="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/${omni_cmd}" "${INSTALL_PREFIX}/libexec/omni/bin/${omni_cmd}")"
    printf "%s\n" "${ENV_DEF}" | grep -Fxq "GGML_BACKEND_PATH=${OMNI_SO}"
    printf "%s\n" "${ENV_DEF}" | grep -Fxq "OMNI_T2W_DEVICE=gpu:0"
    printf "%s\n" "${ENV_DEF}" | grep -Fxq "OMNI_O5_WARMUP_SPEECH=1"

    ENV_OMNI="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/${omni_cmd}" "${INSTALL_PREFIX}/libexec/omni/bin/${omni_cmd}" GGML_BACKEND_PATH="${V3_SO}")"
    printf "%s\n" "${ENV_OMNI}" | grep -Fxq "GGML_BACKEND_PATH=${OMNI_SO}"
    printf "%s\n" "${ENV_OMNI}" | grep -Fxq "OMNI_T2W_DEVICE=gpu:0"
    printf "%s\n" "${ENV_OMNI}" | grep -Fxq "OMNI_O5_WARMUP_SPEECH=1"

    ENV_OMNI_OFF="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/${omni_cmd}" "${INSTALL_PREFIX}/libexec/omni/bin/${omni_cmd}" OMNI_O5_WARMUP_SPEECH=0 OMNI_T2W_DEVICE=cpu CV84X6_OMNI_BACKEND_PATH="${CUSTOM_SO}")"
    printf "%s\n" "${ENV_OMNI_OFF}" | grep -Fxq "GGML_BACKEND_PATH=${CUSTOM_SO}"
    printf "%s\n" "${ENV_OMNI_OFF}" | grep -Fxq "OMNI_T2W_DEVICE=cpu"
    printf "%s\n" "${ENV_OMNI_OFF}" | grep -Fxq "OMNI_O5_WARMUP_SPEECH=0"

    ENV_OMNI_CU="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/${omni_cmd}" "${INSTALL_PREFIX}/libexec/omni/bin/${omni_cmd}" GGML_BACKEND_PATH="${CUSTOM_SO}")"
    printf "%s\n" "${ENV_OMNI_CU}" | grep -Fxq "GGML_BACKEND_PATH=${CUSTOM_SO}"
done
echo "PASS: bin/llama-omni-server & bin/llama-omni-cli routing and OMNI_O5_WARMUP_SPEECH default/override verified"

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
