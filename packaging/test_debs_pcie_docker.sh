#!/usr/bin/env bash
# Multi-Distro PCIe (amd64) Docker Acceptance Test for Unified Single .deb.
#
# SPDX-License-Identifier: Apache-2.0
#
# Validates cv84x6-gguf-jit_<ver>_amd64.deb inside clean Ubuntu containers
# (default: ubuntu:16.04 and ubuntu:22.04) with zero host runtime contamination:
#   1. SHA256SUMS / .sha256 integrity, zero CI stub leakage, and portable Depends
#      (zero libstdc++6 / libgcc-s1 / libssl3 host version hard dependencies).
#   2. preinst command-shadow rejection across all 4 suites.
#   3. Smooth upgrade from legacy dual packages (cv84x6-gguf-jit + cv84x6-gguf-jit-omni)
#      with legacy omni conffiles cleaned up and /data/llama-data preserved.
#   4. Clean zero-env login shell (bash -lc) verifying 18 wrappers, global
#      GGML_BACKEND_PATH (llama), and clean execution of llama-cli, llama-server,
#      whisper-cli, sd-cli, llama-omni-server, llama-omni-cli (--help).
#   5. dlopen(RTLD_NOW) + dlsym on all 4 suites' libggml-cv84x6.so plugins and
#      wrapper ABI routing + OMNI_O5_WARMUP_SPEECH=1 default / =0 override.
#   6. Clean apt-get purge removing /opt/sophon/cv84x6-gguf-jit and conffiles
#      while preserving /data/llama-data user models.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEB_DIR="${DEB_DIR:-}"
STUB_LIB="${STUB_LIB:-}"
IMAGES="${IMAGES:-ubuntu:16.04 ubuntu:22.04}"
BUILDER_IMAGE="${BUILDER_IMAGE:-cv84x6-pcie-builder:ubuntu16}"
INSTALL_PREFIX="${INSTALL_PREFIX:-/opt/sophon/cv84x6-gguf-jit}"
LLAMA_CACHE_DIR="${LLAMA_CACHE_DIR:-/data/llama-data}"
LIBSOPHON_LIB_DIR="${LIBSOPHON_LIB_DIR:-/opt/sophon/libsophon-current/lib}"

usage() {
    cat <<EOF
Usage: $(basename "$0") --deb-dir DIR [options]

Run multi-distro PCIe amd64 Docker container acceptance on cv84x6-gguf-jit_*_amd64.deb.

Required:
  --deb-dir DIR           Directory containing cv84x6-gguf-jit_*_amd64.deb and SHA256SUMS

Optional:
  --stub-lib PATH         Path to amd64 25-symbol CI libbmlib.so.0 stub (glibc <= 2.23).
                          If omitted, built inside ${BUILDER_IMAGE}.
  --images "IMG1 IMG2"    Space-separated Docker images to test (default: "${IMAGES}")
  --builder-image TAG     Builder image used to compile stub if --stub-lib is omitted
                          (default: ${BUILDER_IMAGE})
  --prefix DIR            Expected install prefix (default: ${INSTALL_PREFIX})
  --cache-dir DIR         Expected LLAMA_CACHE dir (default: ${LLAMA_CACHE_DIR})
  --libsophon-lib-dir DIR Runtime libsophon lib dir (default: ${LIBSOPHON_LIB_DIR})
  -h, --help              Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --deb-dir)           DEB_DIR="$2"; shift 2 ;;
        --stub-lib)          STUB_LIB="$2"; shift 2 ;;
        --images)            IMAGES="$2"; shift 2 ;;
        --builder-image)     BUILDER_IMAGE="$2"; shift 2 ;;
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

die() { echo "ERROR: $*" >&2; exit 1; }

[ -n "${DEB_DIR}" ] || die "--deb-dir is required"
[ -d "${DEB_DIR}" ] || die "DEB_DIR does not exist: ${DEB_DIR}"
DEB_DIR="$(cd "${DEB_DIR}" && pwd)"
command -v docker >/dev/null 2>&1 || die "docker not found in PATH"

shopt -s nullglob
AMD64_DEBS=("${DEB_DIR}"/cv84x6-gguf-jit_*_amd64.deb)
shopt -u nullglob
[ "${#AMD64_DEBS[@]}" -eq 1 ] || die "Expected exactly 1 amd64 .deb in ${DEB_DIR}, found ${#AMD64_DEBS[@]}"
PKG_DEB="${AMD64_DEBS[0]}"
PKG_BASE="$(basename "${PKG_DEB}")"

TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/cv84x6-pcie-test.XXXXXX")"
trap 'rm -rf "${TMP_WORK}"' EXIT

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

# Host-side checksum & stub-leakage verification
(
    cd "${DEB_DIR}"
    if [ -f "${PKG_BASE}.sha256" ]; then
        sha256sum -c "${PKG_BASE}.sha256"
    fi
    if [ -f SHA256SUMS ]; then
        grep " ${PKG_BASE}$" SHA256SUMS | sha256sum -c -
    fi
)
if command -v dpkg-deb >/dev/null 2>&1; then
    audit_deb_no_stub "${PKG_DEB}" "${PKG_BASE}"
fi

if [ -z "${STUB_LIB}" ]; then
    docker image inspect "${BUILDER_IMAGE}" >/dev/null 2>&1 \
        || die "Missing --stub-lib and builder image ${BUILDER_IMAGE} not found"
    mkdir -p "${TMP_WORK}/stub"
    docker run --rm \
        -v "${SCRIPT_DIR}/ci_bmlib_stub:/src/stub:ro" \
        -v "${TMP_WORK}/stub:/out" \
        "${BUILDER_IMAGE}" \
        bash -ec "bash /src/stub/build_stub.sh --cc gcc --out-dir /out && chown -R $(id -u):$(id -g) /out"
    STUB_LIB="${TMP_WORK}/stub/lib/libbmlib.so.0"
else
    [ -f "${STUB_LIB}" ] || die "STUB_LIB does not exist: ${STUB_LIB}"
    STUB_LIB="$(cd "$(dirname "${STUB_LIB}")" && pwd)/$(basename "${STUB_LIB}")"
fi

run_container_test() {
    local img="$1"
    echo ""
    echo "================================================================================"
    echo "=== Running PCIe amd64 acceptance test in container: ${img} ==="
    echo "================================================================================"

    docker run --rm \
        --platform linux/amd64 \
        -v "${DEB_DIR}:/work/debs:ro" \
        -v "${STUB_LIB}:/work/stub/libbmlib.so.0:ro" \
        -e "PKG_BASE=${PKG_BASE}" \
        -e "INSTALL_PREFIX=${INSTALL_PREFIX}" \
        -e "LLAMA_CACHE_DIR=${LLAMA_CACHE_DIR}" \
        -e "LIBSOPHON_LIB_DIR=${LIBSOPHON_LIB_DIR}" \
        -e "DEBIAN_FRONTEND=noninteractive" \
        "${img}" \
        bash -euo pipefail -c '
echo "=== [1/6] Container OS/glibc, control Depends & zero stub leakage ==="
uname -m
test "$(uname -m)" = "x86_64"
ldd --version | awk "NR==1"
if [ -f /etc/os-release ]; then
    grep -E "^(PRETTY_NAME|VERSION_ID)=" /etc/os-release || true
fi

cp "/work/debs/${PKG_BASE}" "/tmp/${PKG_BASE}"
chmod 0644 "/tmp/${PKG_BASE}"
PKG_DEB="/tmp/${PKG_BASE}"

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

DEPENDS_LINE="$(dpkg-deb -f "${PKG_DEB}" Depends)"
echo "Depends: ${DEPENDS_LINE}"
printf "%s\n" "${DEPENDS_LINE}" | grep -q "sophon-libsophon"
printf "%s\n" "${DEPENDS_LINE}" | grep -q "libc6"
if printf "%s\n" "${DEPENDS_LINE}" | grep -Eq "libstdc\+\+6|libgcc-s1|libssl3"; then
    echo "ERROR: Portable amd64 package must not hard-depend on host libstdc++6/libgcc-s1/libssl3: ${DEPENDS_LINE}" >&2
    exit 1
fi
echo "PASS [1/6]: Portable amd64 Depends verified"

apt-get update -qq
rm -f /etc/dpkg/dpkg.cfg.d/excludes
apt-get install -y -qq --no-install-recommends python3

# Install virtual sophon-libsophon meta-package providing 25-symbol amd64 CI stub
META_DIR="/tmp/virtual-libsophon"
mkdir -p "${META_DIR}/DEBIAN" "${META_DIR}${LIBSOPHON_LIB_DIR}"
install -m 0644 /work/stub/libbmlib.so.0 "${META_DIR}${LIBSOPHON_LIB_DIR}/libbmlib.so.0"
ln -sfn libbmlib.so.0 "${META_DIR}${LIBSOPHON_LIB_DIR}/libbmlib.so"
cat > "${META_DIR}/DEBIAN/control" <<EOF
Package: sophon-libsophon
Version: 0.0.1-ci-stub
Architecture: amd64
Maintainer: CI Verification <noreply@example.com>
Section: libs
Priority: optional
Description: Virtual test-only sophon-libsophon meta-package with 25-symbol ABI stub
EOF
dpkg-deb --build "${META_DIR}" /tmp/sophon-libsophon_ci_amd64.deb
dpkg -i /tmp/sophon-libsophon_ci_amd64.deb
rm -rf "${META_DIR}" /tmp/sophon-libsophon_ci_amd64.deb

echo "=== [2/6] Verify preinst command-shadow guard across all 4 suites ==="
mkdir -p /usr/local/bin
for shadow_cmd in llama-cli whisper-cli sd-cli llama-omni-server; do
    shadow_path="/usr/local/bin/${shadow_cmd}"
    printf "#!/bin/sh\necho fake-%s\n" "${shadow_cmd}" > "${shadow_path}"
    chmod 0755 "${shadow_path}"

    set +e
    CONFLICT_OUT="$(dpkg -i "${PKG_DEB}" 2>&1)"
    CONFLICT_RC=$?
    set -e
    if [ "${CONFLICT_RC}" -eq 0 ]; then
        echo "ERROR: preinst failed to reject conflicting ${shadow_path}" >&2
        printf "%s\n" "${CONFLICT_OUT}" >&2
        exit 1
    fi
    printf "%s\n" "${CONFLICT_OUT}" | grep -q "${shadow_path}"
    rm -f "${shadow_path}"
    dpkg --purge cv84x6-gguf-jit >/dev/null 2>&1 || true
    echo "PASS: preinst rejected conflicting ${shadow_path} (rc=${CONFLICT_RC})"
done

echo "=== [3/6] Verify smooth replacement of legacy cv84x6-gguf-jit-omni & dpkg/apt install ==="
LEGACY_ROOT="/tmp/legacy-omni"
mkdir -p "${LEGACY_ROOT}/DEBIAN" \
         "${LEGACY_ROOT}/opt/sophon/cv84x6-gguf-jit-omni/bin" \
         "${LEGACY_ROOT}/etc/profile.d" \
         "${LEGACY_ROOT}/etc/environment.d"
printf "#!/bin/sh\necho legacy-omni\n" > "${LEGACY_ROOT}/opt/sophon/cv84x6-gguf-jit-omni/bin/llama-omni-server"
chmod 0755 "${LEGACY_ROOT}/opt/sophon/cv84x6-gguf-jit-omni/bin/llama-omni-server"
printf "# legacy omni profile\n" > "${LEGACY_ROOT}/etc/profile.d/cv84x6-gguf-jit-omni.sh"
printf "PATH=\${PATH}:/opt/sophon/cv84x6-gguf-jit-omni/bin\n" > "${LEGACY_ROOT}/etc/environment.d/91-cv84x6-gguf-jit-omni.conf"
cat > "${LEGACY_ROOT}/DEBIAN/conffiles" <<EOF
/etc/profile.d/cv84x6-gguf-jit-omni.sh
/etc/environment.d/91-cv84x6-gguf-jit-omni.conf
EOF
cat > "${LEGACY_ROOT}/DEBIAN/control" <<EOF
Package: cv84x6-gguf-jit-omni
Version: 1.4.2
Architecture: amd64
Maintainer: CI Verification <noreply@example.com>
Section: utils
Priority: optional
Depends: sophon-libsophon
Description: Legacy standalone omni package placeholder
EOF
dpkg-deb --build "${LEGACY_ROOT}" /tmp/cv84x6-gguf-jit-omni_1.4.2_amd64.deb
dpkg -i /tmp/cv84x6-gguf-jit-omni_1.4.2_amd64.deb
rm -rf "${LEGACY_ROOT}" /tmp/cv84x6-gguf-jit-omni_1.4.2_amd64.deb

mkdir -p "${LLAMA_CACHE_DIR}"
SENTINEL="${LLAMA_CACHE_DIR}/user_keep_test.gguf"
printf "cv84x6-pcie-user-data-preservation-sentinel\n" > "${SENTINEL}"
BEFORE_SHA="$(sha256sum "${SENTINEL}" | awk "{print \$1}")"

# Install unified single .deb via apt-get (handles Breaks/Conflicts/Replaces smoothly)
apt-get install -y "${PKG_DEB}"

OMNI_STATUS="$(dpkg-query -W -f="\${Status}\n" cv84x6-gguf-jit-omni 2>/dev/null || true)"
case "${OMNI_STATUS}" in
    *"install ok installed"*)
        echo "ERROR: legacy cv84x6-gguf-jit-omni still installed: ${OMNI_STATUS}" >&2
        exit 1
        ;;
esac
test ! -e /etc/profile.d/cv84x6-gguf-jit-omni.sh
test ! -e /etc/environment.d/91-cv84x6-gguf-jit-omni.conf
test -f "${SENTINEL}"
test "$(sha256sum "${SENTINEL}" | awk "{print \$1}")" = "${BEFORE_SHA}"
echo "PASS [3/6]: Unified amd64 .deb installed cleanly, replaced legacy omni, cleaned old conffiles, preserved sentinel"

echo "=== [4/6] Zero-env login shell (bash -lc), 18 wrappers & all 4 suites CLI --help ==="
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
for cmd in llama-cli llama-server whisper-cli sd-cli llama-omni-server llama-omni-cli; do
    GOT="$(command -v "${cmd}")"
    EXP="${INSTALL_PREFIX}/bin/${cmd}"
    echo "which ${cmd} = ${GOT}"
    test "${GOT}" = "${EXP}"
done
test "${GGML_BACKEND_PATH}" = "${INSTALL_PREFIX}/libexec/llama/lib/libggml-cv84x6.so"
test "${LLAMA_CACHE}" = "${LLAMA_CACHE_DIR}"
test "$(stat -c "%a" "${LLAMA_CACHE_DIR}")" = "1777"

for cmd in llama-cli llama-server whisper-cli sd-cli llama-omni-server llama-omni-cli; do
    echo "--- ${cmd} --help ---"
    HELP_OUT="$("${cmd}" --help 2>&1)"
    printf "%s\n" "${HELP_OUT}" | sed -n "1,4p"
done
'\''
echo "PASS [4/6]: All 4 suites (llama/whisper/sd/omni) started cleanly with bundled runtime libs"

echo "=== [5/6] Verify 4-suite dlopen(RTLD_NOW) + dlsym & wrapper routing/warmup ==="
python3 - "${INSTALL_PREFIX}/libexec/llama/lib/libggml-cv84x6.so" <<PY
import ctypes, os, sys
lib = ctypes.CDLL(sys.argv[1], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
for fn in ("ggml_backend_init", "ggml_backend_cv84x6_reg", "ggml_backend_score"):
    assert getattr(lib, fn) is not None
lib.ggml_backend_score.restype = ctypes.c_int
s = lib.ggml_backend_score()
assert s == 0, "expected llama stub score=0, got {}".format(s)
print("PASS: llama ABI v3 dlopen({}) OK (stub score={})".format(sys.argv[1], s))
PY

python3 - "${INSTALL_PREFIX}/libexec/whisper/lib/libggml-base.so.1" "${INSTALL_PREFIX}/libexec/whisper/lib/libggml-cv84x6.so" <<PY
import ctypes, os, sys
ctypes.CDLL(sys.argv[1], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
lib = ctypes.CDLL(sys.argv[2], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
lib.ggml_backend_score.restype = ctypes.c_int
s = lib.ggml_backend_score()
assert s == 0, "expected whisper stub score=0, got {}".format(s)
print("PASS: whisper ABI v3 dlopen({}) OK (stub score={})".format(sys.argv[2], s))
PY

python3 - "${INSTALL_PREFIX}/libexec/sd/lib/libggml-cv84x6.so" <<PY
import ctypes, os, sys
lib = ctypes.CDLL(sys.argv[1], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
for fn in ("ggml_backend_init", "ggml_backend_cv84x6_reg", "ggml_backend_score"):
    assert getattr(lib, fn) is not None
lib.ggml_backend_score.restype = ctypes.c_int
s = lib.ggml_backend_score()
assert s == 0, "expected sd stub score=0, got {}".format(s)
print("PASS: sd ABI v4 dlopen({}) OK (stub score={})".format(sys.argv[1], s))
PY

python3 - "${INSTALL_PREFIX}/libexec/omni/lib/libggml-base.so.0" "${INSTALL_PREFIX}/libexec/omni/lib/libggml-cv84x6.so" <<PY
import ctypes, os, sys
ctypes.CDLL(sys.argv[1], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
lib = ctypes.CDLL(sys.argv[2], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
for fn in ("ggml_backend_init", "ggml_backend_cv84x6_reg", "ggml_backend_score"):
    assert getattr(lib, fn) is not None
lib.ggml_backend_score.restype = ctypes.c_int
s = lib.ggml_backend_score()
assert s == 0, "expected omni stub score=0, got {}".format(s)
print("PASS: omni dlopen({}) OK (stub score={})".format(sys.argv[2], s))
PY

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

# Omni wrapper default OMNI_O5_WARMUP_SPEECH=1, OMNI_T2W_DEVICE=gpu:0, GGML_BACKEND_PATH routing & overrides
for omni_cmd in llama-omni-server llama-omni-cli; do
    ENV_DEF="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/${omni_cmd}" "${INSTALL_PREFIX}/libexec/omni/bin/${omni_cmd}")"
    printf "%s\n" "${ENV_DEF}" | grep -Fxq "GGML_BACKEND_PATH=${OMNI_SO}"
    printf "%s\n" "${ENV_DEF}" | grep -Fxq "OMNI_T2W_DEVICE=gpu:0"
    printf "%s\n" "${ENV_DEF}" | grep -Fxq "OMNI_O5_WARMUP_SPEECH=1"

    ENV_SW="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/${omni_cmd}" "${INSTALL_PREFIX}/libexec/omni/bin/${omni_cmd}" GGML_BACKEND_PATH="${V3_SO}")"
    printf "%s\n" "${ENV_SW}" | grep -Fxq "GGML_BACKEND_PATH=${OMNI_SO}"
    printf "%s\n" "${ENV_SW}" | grep -Fxq "OMNI_T2W_DEVICE=gpu:0"
    printf "%s\n" "${ENV_SW}" | grep -Fxq "OMNI_O5_WARMUP_SPEECH=1"

    ENV_OFF="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/${omni_cmd}" "${INSTALL_PREFIX}/libexec/omni/bin/${omni_cmd}" OMNI_O5_WARMUP_SPEECH=0 OMNI_T2W_DEVICE=cpu CV84X6_OMNI_BACKEND_PATH="${CUSTOM_SO}")"
    printf "%s\n" "${ENV_OFF}" | grep -Fxq "GGML_BACKEND_PATH=${CUSTOM_SO}"
    printf "%s\n" "${ENV_OFF}" | grep -Fxq "OMNI_T2W_DEVICE=cpu"
    printf "%s\n" "${ENV_OFF}" | grep -Fxq "OMNI_O5_WARMUP_SPEECH=0"

    ENV_CU="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/${omni_cmd}" "${INSTALL_PREFIX}/libexec/omni/bin/${omni_cmd}" GGML_BACKEND_PATH="${CUSTOM_SO}")"
    printf "%s\n" "${ENV_CU}" | grep -Fxq "GGML_BACKEND_PATH=${CUSTOM_SO}"
done

# sd-cli auto-switch v3->v4 and custom override preservation
ENV_SD="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/sd-cli" "${INSTALL_PREFIX}/libexec/sd/bin/sd-cli" GGML_BACKEND_PATH="${V3_SO}")"
printf "%s\n" "${ENV_SD}" | grep -Fxq "GGML_BACKEND_PATH=${V4_SO}"
ENV_SD_CU="$(probe_wrapper_env "${INSTALL_PREFIX}/bin/sd-cli" "${INSTALL_PREFIX}/libexec/sd/bin/sd-cli" GGML_BACKEND_PATH="${CUSTOM_SO}")"
printf "%s\n" "${ENV_SD_CU}" | grep -Fxq "GGML_BACKEND_PATH=${CUSTOM_SO}"
echo "PASS [5/6]: 4-suite dlopen & wrapper routing/warmup checks passed"

echo "=== [6/6] Verify clean apt-get purge & user data preservation ==="
apt-get purge -y cv84x6-gguf-jit
test ! -e "${INSTALL_PREFIX}"
test ! -e /etc/profile.d/cv84x6-gguf-jit.sh
test ! -e /etc/environment.d/90-cv84x6-gguf-jit.conf
! dpkg -s cv84x6-gguf-jit >/dev/null 2>&1
test -f "${SENTINEL}"
test "$(sha256sum "${SENTINEL}" | awk "{print \$1}")" = "${BEFORE_SHA}"
echo "PASS [6/6]: Purge cleaned program & conffiles while preserving ${SENTINEL}"
echo "=== PCIE AMD64 ACCEPTANCE PASSED (6/6) ON ${PKG_BASE} ==="
'
}

for image in ${IMAGES}; do
    run_container_test "${image}"
done

echo ""
echo "=== ALL PCIE AMD64 MULTI-DISTRO DOCKER TESTS PASSED (${IMAGES}) ==="
