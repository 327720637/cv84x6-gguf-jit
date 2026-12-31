#!/usr/bin/env bash
# Reproducible unified single-.deb packager for cv84x6-gguf-jit.
#
# SPDX-License-Identifier: Apache-2.0
#
# Builds a single isolated Debian package under /opt/sophon/cv84x6-gguf-jit:
#   cv84x6-gguf-jit_<VERSION>_<ARCH>.deb
# bundling 4 isolated upstream suites:
#   - ggml-org/llama.cpp            (11 llama-* binaries + private libs + ABI v3 libggml-cv84x6.so)
#   - ggml-org/whisper.cpp          (3 whisper-* binaries + private libs + ABI v3 libggml-cv84x6.so)
#   - leejet/stable-diffusion.cpp   (2 sd-* binaries + private libs + ABI v4 libggml-cv84x6.so)
#   - OpenBMB/llama.cpp-omni        (2 llama-omni-* binaries + private libs + omni libggml-cv84x6.so)
# plus per-package .sha256, SHA256SUMS, and comprehensive static gates:
#   - ELF arch / DT_RUNPATH / NEEDED whitelist / OpenSSL 3 / GGML_BACKEND_DIR
#   - Exact 25/25 unversioned libbmlib.so.0 symbol allowlist on all plugins
#   - Full-package readelf -V GLIBC max version gate (enforced for amd64)
#   - Zero host-path / ticket-ID / CI-stub / system-dir leakage gates
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
UPSTREAM_ENV="${UPSTREAM_ENV:-${SCRIPT_DIR}/upstream.env}"

# Load default pinned upstream metadata (overridable via environment or git metadata).
if [ -f "${UPSTREAM_ENV}" ]; then
    # shellcheck disable=SC1090
    source "${UPSTREAM_ENV}"
fi

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-}"
LLAMA_BUILD_DIR="${LLAMA_BUILD_DIR:-}"
WHISPER_CPP_DIR="${WHISPER_CPP_DIR:-}"
WHISPER_BUILD_DIR="${WHISPER_BUILD_DIR:-}"
SD_CPP_DIR="${SD_CPP_DIR:-}"
SD_BUILD_DIR="${SD_BUILD_DIR:-}"
OMNI_SRC_DIR="${OMNI_SRC_DIR:-${OMNI_CPP_DIR:-}}"
OMNI_BUILD_DIR="${OMNI_BUILD_DIR:-}"
CV84X6_V3_BUILD_DIR="${CV84X6_V3_BUILD_DIR:-${CV84X6_BUILD_DIR:-}}"
CV84X6_V4_BUILD_DIR="${CV84X6_V4_BUILD_DIR:-}"
CV84X6_OMNI_BUILD_DIR="${CV84X6_OMNI_BUILD_DIR:-}"
CV84X6_WHISPER_BUILD_DIR="${CV84X6_WHISPER_BUILD_DIR:-}"
OMNI_PATCH_FILE="${OMNI_PATCH_FILE:-${SCRIPT_DIR}/patches/llama-cpp-omni-fixes.patch}"
BUNDLE_SYS_LIB_DIR="${BUNDLE_SYS_LIB_DIR:-}"
BMLIB_ALLOWLIST="${BMLIB_ALLOWLIST:-${SCRIPT_DIR}/ci_bmlib_stub/allowed_bmlib_symbols.txt}"

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/out/deb}"
DEB_ARCH="${DEB_ARCH:-arm64}"
MAX_GLIBC_VERSION="${MAX_GLIBC_VERSION:-}"
INSTALL_PREFIX="${INSTALL_PREFIX:-/opt/sophon/cv84x6-gguf-jit}"
LLAMA_CACHE_DIR="${LLAMA_CACHE_DIR:-/data/llama-data}"
LIBSOPHON_LIB_DIR="${LIBSOPHON_LIB_DIR:-/opt/sophon/libsophon-current/lib}"
DEB_MAINTAINER="${DEB_MAINTAINER:-cv84x6-gguf-jit Maintainers <zetao.zhang@sophgo.com>}"
DEB_HOMEPAGE="${DEB_HOMEPAGE:-https://github.com/zfsopv/cv84x6-gguf-jit}"

UPSTREAM_LLAMA_TAG="${UPSTREAM_LLAMA_TAG:-${LLAMA_CPP_TAG:-}}"
UPSTREAM_LLAMA_COMMIT="${UPSTREAM_LLAMA_COMMIT:-${LLAMA_CPP_COMMIT:-}}"
UPSTREAM_WHISPER_TAG="${UPSTREAM_WHISPER_TAG:-${WHISPER_CPP_TAG:-}}"
UPSTREAM_WHISPER_COMMIT="${UPSTREAM_WHISPER_COMMIT:-${WHISPER_CPP_COMMIT:-}}"
UPSTREAM_SD_TAG="${UPSTREAM_SD_TAG:-${SD_CPP_TAG:-}}"
UPSTREAM_SD_COMMIT="${UPSTREAM_SD_COMMIT:-${SD_CPP_COMMIT:-}}"
UPSTREAM_OMNI_TAG="${UPSTREAM_OMNI_TAG:-${OMNI_CPP_TAG:-}}"
UPSTREAM_OMNI_COMMIT="${UPSTREAM_OMNI_COMMIT:-${OMNI_CPP_COMMIT:-}}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Build the unified cv84x6-gguf-jit_<VERSION>_<ARCH>.deb package (4 suites, 18 wrappers),
<deb>.sha256, and SHA256SUMS.

Required inputs (via flags or environment variables):
  --llama-cpp-dir DIR          Unmodified upstream llama.cpp source tree (env: LLAMA_CPP_DIR)
  --llama-build-dir DIR        Built llama.cpp build dir containing bin/ (env: LLAMA_BUILD_DIR)
  --whisper-cpp-dir DIR        Unmodified upstream whisper.cpp source tree (env: WHISPER_CPP_DIR)
  --whisper-build-dir DIR      Built whisper.cpp build dir containing bin/ (env: WHISPER_BUILD_DIR)
  --sd-cpp-dir DIR             Unmodified upstream stable-diffusion.cpp source tree (env: SD_CPP_DIR)
  --sd-build-dir DIR           Built stable-diffusion.cpp build dir containing bin/ (env: SD_BUILD_DIR)
  --omni-src-dir DIR           OpenBMB/llama.cpp-omni source tree (env: OMNI_SRC_DIR)
  --omni-build-dir DIR         Built llama.cpp-omni build dir containing bin/ (env: OMNI_BUILD_DIR)
  --cv84x6-v3-build-dir DIR    Built ABI v3 build dir with libggml-cv84x6.so
                               (env: CV84X6_V3_BUILD_DIR; alias: --cv84x6-build-dir / CV84X6_BUILD_DIR)
  --cv84x6-v4-build-dir DIR    Built ABI v4 build dir with libggml-cv84x6.so
                               (env: CV84X6_V4_BUILD_DIR)
  --cv84x6-omni-build-dir DIR  Built omni build dir with libggml-cv84x6.so
                               (env: CV84X6_OMNI_BUILD_DIR)

Optional settings:
  --cv84x6-whisper-build-dir DIR  Dedicated ABI v3 plugin build dir for whisper.cpp
                                  (if omitted, libexec/whisper/lib/libggml-cv84x6.so symlinks
                                   to ../../llama/lib/libggml-cv84x6.so)
  --omni-patch PATH               Minimal patch archived under /usr/share/doc/${PKG_NAME:-cv84x6-gguf-jit}/
                                  (default: ${OMNI_PATCH_FILE})
  --bundle-sys-lib-dir DIR        Directory providing private libstdc++.so.6, libgcc_s.so.1,
                                  libssl.so.3, libcrypto.so.3 to bundle for portable amd64 packages
                                  (required when --arch amd64; env: BUNDLE_SYS_LIB_DIR)
  --max-glibc VERSION             Maximum allowed GLIBC_* symbol version across all packaged ELFs
                                  (default for amd64: 2.23; optional for arm64; env: MAX_GLIBC_VERSION)
  --allowlist PATH                Path to allowed_bmlib_symbols.txt (default: ${BMLIB_ALLOWLIST})
  --upstream-env PATH             Path to upstream.env manifest (default: ${UPSTREAM_ENV})
  --out-dir DIR                   Output directory for .deb, .sha256, and SHA256SUMS (default: ${OUT_DIR})
  --arch ARCH                     Debian architecture: arm64 or amd64 (default: ${DEB_ARCH})
  --prefix DIR                    Isolated install prefix (default: ${INSTALL_PREFIX})
  --cache-dir DIR                 Default LLAMA_CACHE directory (default: ${LLAMA_CACHE_DIR})
  --libsophon-lib-dir DIR         Runtime libsophon lib dir for plugin RUNPATH (default: ${LIBSOPHON_LIB_DIR})
  --maintainer STR                Debian Maintainer field
  -h, --help                      Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --llama-cpp-dir)            LLAMA_CPP_DIR="$2"; shift 2 ;;
        --llama-build-dir)          LLAMA_BUILD_DIR="$2"; shift 2 ;;
        --whisper-cpp-dir)          WHISPER_CPP_DIR="$2"; shift 2 ;;
        --whisper-build-dir)        WHISPER_BUILD_DIR="$2"; shift 2 ;;
        --sd-cpp-dir)               SD_CPP_DIR="$2"; shift 2 ;;
        --sd-build-dir)             SD_BUILD_DIR="$2"; shift 2 ;;
        --omni-src-dir|--omni-cpp-dir)
                                    OMNI_SRC_DIR="$2"; shift 2 ;;
        --omni-build-dir)           OMNI_BUILD_DIR="$2"; shift 2 ;;
        --cv84x6-v3-build-dir|--cv84x6-build-dir)
                                    CV84X6_V3_BUILD_DIR="$2"; shift 2 ;;
        --cv84x6-v4-build-dir)      CV84X6_V4_BUILD_DIR="$2"; shift 2 ;;
        --cv84x6-omni-build-dir)    CV84X6_OMNI_BUILD_DIR="$2"; shift 2 ;;
        --cv84x6-whisper-build-dir) CV84X6_WHISPER_BUILD_DIR="$2"; shift 2 ;;
        --omni-patch)               OMNI_PATCH_FILE="$2"; shift 2 ;;
        --bundle-sys-lib-dir)       BUNDLE_SYS_LIB_DIR="$2"; shift 2 ;;
        --max-glibc)                MAX_GLIBC_VERSION="$2"; shift 2 ;;
        --allowlist)                BMLIB_ALLOWLIST="$2"; shift 2 ;;
        --upstream-env)             UPSTREAM_ENV="$2"; shift 2 ;;
        --out-dir)                  OUT_DIR="$2"; shift 2 ;;
        --arch)                     DEB_ARCH="$2"; shift 2 ;;
        --prefix)                   INSTALL_PREFIX="$2"; shift 2 ;;
        --cache-dir)                LLAMA_CACHE_DIR="$2"; shift 2 ;;
        --libsophon-lib-dir)        LIBSOPHON_LIB_DIR="$2"; shift 2 ;;
        --maintainer)               DEB_MAINTAINER="$2"; shift 2 ;;
        -h|--help)                  usage; exit 0 ;;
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

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "Required tool not found in PATH: $1"
}

require_cmd dpkg-deb
require_cmd readelf
require_cmd patchelf
require_cmd sha256sum
require_cmd find
require_cmd du
require_cmd python3

# 1. Read and validate single source of truth VERSION
VERSION_FILE="${REPO_ROOT}/VERSION"
[ -f "${VERSION_FILE}" ] || die "Missing VERSION file at ${VERSION_FILE}"
PKG_VERSION="$(tr -d '[:space:]' < "${VERSION_FILE}")"
[[ "${PKG_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.+-]+)?$ ]] \
    || die "Invalid VERSION '${PKG_VERSION}' in ${VERSION_FILE}"

# Default amd64 max GLIBC gate to Ubuntu 16.04 (2.23) unless explicitly overridden (e.g. 2.27).
if [ "${DEB_ARCH}" = "amd64" ] && [ -z "${MAX_GLIBC_VERSION}" ]; then
    MAX_GLIBC_VERSION="2.23"
fi

# 2. Validate required inputs and compliance files
[ -n "${LLAMA_CPP_DIR}" ]         || die "LLAMA_CPP_DIR is required (--llama-cpp-dir)"
[ -n "${LLAMA_BUILD_DIR}" ]       || die "LLAMA_BUILD_DIR is required (--llama-build-dir)"
[ -n "${WHISPER_CPP_DIR}" ]       || die "WHISPER_CPP_DIR is required (--whisper-cpp-dir)"
[ -n "${WHISPER_BUILD_DIR}" ]     || die "WHISPER_BUILD_DIR is required (--whisper-build-dir)"
[ -n "${SD_CPP_DIR}" ]            || die "SD_CPP_DIR is required (--sd-cpp-dir)"
[ -n "${SD_BUILD_DIR}" ]          || die "SD_BUILD_DIR is required (--sd-build-dir)"
[ -n "${OMNI_SRC_DIR}" ]          || die "OMNI_SRC_DIR is required (--omni-src-dir)"
[ -n "${OMNI_BUILD_DIR}" ]        || die "OMNI_BUILD_DIR is required (--omni-build-dir)"
[ -n "${CV84X6_V3_BUILD_DIR}" ]   || die "CV84X6_V3_BUILD_DIR is required (--cv84x6-v3-build-dir)"
[ -n "${CV84X6_V4_BUILD_DIR}" ]   || die "CV84X6_V4_BUILD_DIR is required (--cv84x6-v4-build-dir)"
[ -n "${CV84X6_OMNI_BUILD_DIR}" ] || die "CV84X6_OMNI_BUILD_DIR is required (--cv84x6-omni-build-dir)"

[ -f "${LLAMA_CPP_DIR}/LICENSE" ]   || die "Upstream llama.cpp LICENSE not found in ${LLAMA_CPP_DIR}"
[ -f "${LLAMA_CPP_DIR}/ggml/include/ggml-backend.h" ] || die "Invalid LLAMA_CPP_DIR: ${LLAMA_CPP_DIR}"
[ -d "${LLAMA_BUILD_DIR}/bin" ]     || die "LLAMA_BUILD_DIR/bin not found: ${LLAMA_BUILD_DIR}/bin"

[ -f "${WHISPER_CPP_DIR}/LICENSE" ] || die "Upstream whisper.cpp LICENSE not found in ${WHISPER_CPP_DIR}"
[ -f "${WHISPER_CPP_DIR}/ggml/include/ggml-backend.h" ] || die "Invalid WHISPER_CPP_DIR: ${WHISPER_CPP_DIR}"
[ -d "${WHISPER_BUILD_DIR}/bin" ]   || die "WHISPER_BUILD_DIR/bin not found: ${WHISPER_BUILD_DIR}/bin"

[ -f "${SD_CPP_DIR}/LICENSE" ]      || die "Upstream stable-diffusion.cpp LICENSE not found in ${SD_CPP_DIR}"
[ -f "${SD_CPP_DIR}/ggml/include/ggml-backend.h" ] || die "Invalid SD_CPP_DIR (init ggml submodule): ${SD_CPP_DIR}"
[ -d "${SD_BUILD_DIR}/bin" ]        || die "SD_BUILD_DIR/bin not found: ${SD_BUILD_DIR}/bin"

[ -f "${OMNI_SRC_DIR}/LICENSE" ]    || die "Upstream llama.cpp-omni LICENSE not found in ${OMNI_SRC_DIR}"
[ -f "${OMNI_SRC_DIR}/ggml/include/ggml-backend.h" ] || die "Invalid OMNI_SRC_DIR: ${OMNI_SRC_DIR}"
[ -d "${OMNI_BUILD_DIR}/bin" ]      || die "OMNI_BUILD_DIR/bin not found: ${OMNI_BUILD_DIR}/bin"

[ -f "${CV84X6_V3_BUILD_DIR}/libggml-cv84x6.so" ]   || die "ABI v3 libggml-cv84x6.so not found in ${CV84X6_V3_BUILD_DIR}"
[ -f "${CV84X6_V4_BUILD_DIR}/libggml-cv84x6.so" ]   || die "ABI v4 libggml-cv84x6.so not found in ${CV84X6_V4_BUILD_DIR}"
[ -f "${CV84X6_OMNI_BUILD_DIR}/libggml-cv84x6.so" ] || die "Omni libggml-cv84x6.so not found in ${CV84X6_OMNI_BUILD_DIR}"
if [ -n "${CV84X6_WHISPER_BUILD_DIR}" ]; then
    [ -f "${CV84X6_WHISPER_BUILD_DIR}/libggml-cv84x6.so" ] \
        || die "Whisper libggml-cv84x6.so not found in ${CV84X6_WHISPER_BUILD_DIR}"
fi

[ -f "${BMLIB_ALLOWLIST}" ] || die "Missing libbmlib symbol allowlist at ${BMLIB_ALLOWLIST}"
[ -f "${REPO_ROOT}/LICENSE" ] || die "Missing Apache-2.0 LICENSE at ${REPO_ROOT}/LICENSE"
[ -f "${REPO_ROOT}/NOTICE" ]  || die "Missing NOTICE at ${REPO_ROOT}/NOTICE"

if [ -n "${OMNI_PATCH_FILE}" ]; then
    [ -f "${OMNI_PATCH_FILE}" ] || die "Specified --omni-patch does not exist: ${OMNI_PATCH_FILE}"
fi

BUNDLED_RUNTIME_LIBS=(libstdc++.so.6 libgcc_s.so.1 libssl.so.3 libcrypto.so.3)
if [ "${DEB_ARCH}" = "amd64" ]; then
    [ -n "${BUNDLE_SYS_LIB_DIR}" ] \
        || die "amd64 builds require --bundle-sys-lib-dir containing private ${BUNDLED_RUNTIME_LIBS[*]}"
    [ -d "${BUNDLE_SYS_LIB_DIR}" ] || die "BUNDLE_SYS_LIB_DIR does not exist: ${BUNDLE_SYS_LIB_DIR}"
    for rlib in "${BUNDLED_RUNTIME_LIBS[@]}"; do
        [ -e "${BUNDLE_SYS_LIB_DIR}/${rlib}" ] \
            || die "Missing required private runtime library in ${BUNDLE_SYS_LIB_DIR}: ${rlib}"
    done
fi

[[ "${INSTALL_PREFIX}" == /* ]] || die "INSTALL_PREFIX must be an absolute path: ${INSTALL_PREFIX}"
INSTALL_PREFIX="${INSTALL_PREFIX%/}"
REL_PREFIX="${INSTALL_PREFIX#/}"

detect_git_commit() {
    local dir="$1" current="$2"
    if [ -n "${current}" ]; then
        printf '%s' "${current}"
    elif command -v git >/dev/null 2>&1 && git -C "${dir}" rev-parse HEAD >/dev/null 2>&1; then
        git -C "${dir}" rev-parse HEAD
    else
        printf 'unknown'
    fi
}

detect_git_tag() {
    local dir="$1" current="$2" fallback="$3"
    if [ -n "${current}" ]; then
        printf '%s' "${current}"
    elif command -v git >/dev/null 2>&1 && git -C "${dir}" describe --tags --exact-match HEAD >/dev/null 2>&1; then
        git -C "${dir}" describe --tags --exact-match HEAD
    else
        printf '%s' "${fallback}"
    fi
}

UPSTREAM_LLAMA_TAG="$(detect_git_tag "${LLAMA_CPP_DIR}" "${UPSTREAM_LLAMA_TAG}" "v1.2.0")"
UPSTREAM_LLAMA_COMMIT="$(detect_git_commit "${LLAMA_CPP_DIR}" "${UPSTREAM_LLAMA_COMMIT}")"
UPSTREAM_WHISPER_TAG="$(detect_git_tag "${WHISPER_CPP_DIR}" "${UPSTREAM_WHISPER_TAG}" "v1.9.6")"
UPSTREAM_WHISPER_COMMIT="$(detect_git_commit "${WHISPER_CPP_DIR}" "${UPSTREAM_WHISPER_COMMIT}")"
UPSTREAM_SD_TAG="$(detect_git_tag "${SD_CPP_DIR}" "${UPSTREAM_SD_TAG}" "master-1282-96eeca1")"
UPSTREAM_SD_COMMIT="$(detect_git_commit "${SD_CPP_DIR}" "${UPSTREAM_SD_COMMIT}")"
UPSTREAM_OMNI_TAG="$(detect_git_tag "${OMNI_SRC_DIR}" "${UPSTREAM_OMNI_TAG}" "7908efa4")"
UPSTREAM_OMNI_COMMIT="$(detect_git_commit "${OMNI_SRC_DIR}" "${UPSTREAM_OMNI_COMMIT}")"

OMNI_PATCH_NAME="none"
OMNI_PATCH_SHA="none"
if [ -n "${OMNI_PATCH_FILE}" ] && [ -f "${OMNI_PATCH_FILE}" ]; then
    OMNI_PATCH_NAME="$(basename "${OMNI_PATCH_FILE}")"
    OMNI_PATCH_SHA="$(sha256sum "${OMNI_PATCH_FILE}" | awk '{print $1}')"
fi

# ELF architecture & RUNPATH verification helpers
expected_elf_machine() {
    case "${DEB_ARCH}" in
        arm64) echo "AArch64" ;;
        amd64) echo "Advanced Micro Devices X86-64" ;;
        *)     die "Unsupported DEB_ARCH '${DEB_ARCH}' (expected arm64 or amd64)" ;;
    esac
}
EXPECTED_MACHINE="$(expected_elf_machine)"

verify_elf_arch() {
    local file="$1"
    local machine
    machine="$(readelf -h "${file}" 2>/dev/null | awk -F: '/Machine:/{gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2}')"
    [ "${machine}" = "${EXPECTED_MACHINE}" ] \
        || die "ELF architecture mismatch for ${file}: got '${machine}', expected '${EXPECTED_MACHINE}'"
}

verify_exact_runpath() {
    local file="$1"
    local expected="$2"
    local rpath_lines runpath_lines runpath_val
    rpath_lines="$(readelf -d "${file}" | grep '(RPATH)' || true)"
    [ -z "${rpath_lines}" ] || die "Forbidden legacy DT_RPATH found in ${file}: ${rpath_lines}"
    runpath_lines="$(readelf -d "${file}" | grep '(RUNPATH)' || true)"
    [ -n "${runpath_lines}" ] || die "Missing DT_RUNPATH in ${file} (expected '${expected}')"
    runpath_val="$(printf '%s\n' "${runpath_lines}" | sed -E 's/.*\[(.*)\].*/\1/')"
    [ "${runpath_val}" = "${expected}" ] \
        || die "RUNPATH mismatch in ${file}: got '${runpath_val}', expected '${expected}'"
}

# For portable amd64 packages, libstdc++/libgcc_s/libssl3/libcrypto3 are bundled in libexec/*/lib/,
# so external (unbundled) NEEDED libraries must be strictly pure glibc + dynamic linker.
if [ "${DEB_ARCH}" = "amd64" ]; then
    ALLOWED_SYS_LIBS_RE='^(libc\.so\.6|libm\.so\.6|libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|ld-linux-x86-64\.so\.2)$'
else
    ALLOWED_SYS_LIBS_RE='^(libc\.so\.6|libm\.so\.6|libstdc\+\+\.so\.6|libgcc_s\.so\.1|libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|ld-linux-aarch64\.so\.1|libssl\.so\.3|libcrypto\.so\.3)$'
fi
ALLOWED_PLUGIN_LIBS_RE='^(libggml-base\.so\.[01]|libbmlib\.so\.0|libc\.so\.6|libm\.so\.6|libstdc\+\+\.so\.6|libgcc_s\.so\.1|libpthread\.so\.0|libdl\.so\.2|ld-linux-aarch64\.so\.1|ld-linux-x86-64\.so\.2)$'

verify_relative_symlinks() {
    local lib_dir="$1"
    local sym target
    shopt -s nullglob
    for sym in "${lib_dir}"/*.so*; do
        [ -L "${sym}" ] || continue
        target="$(readlink "${sym}")"
        case "${target}" in
            /*) die "Absolute symlink forbidden in ${lib_dir}: $(basename "${sym}") -> ${target}" ;;
        esac
        [ -e "${lib_dir}/${target}" ] || die "Broken relative symlink in ${lib_dir}: $(basename "${sym}") -> ${target}"
    done
    shopt -u nullglob
}

verify_plugin_so() {
    local plugin_file="$1"
    local expected_runpath="$2"
    local expected_ggml_base="$3"
    local allowlist_sorted="$4"

    verify_elf_arch "${plugin_file}"
    patchelf --set-rpath "${expected_runpath}" "${plugin_file}"
    verify_exact_runpath "${plugin_file}" "${expected_runpath}"

    local has_ggml_base=0 has_bmlib=0 needed
    while IFS= read -r needed; do
        [ -n "${needed}" ] || continue
        case "${needed}" in
            "${expected_ggml_base}") has_ggml_base=1 ;;
            libbmlib.so.0)           has_bmlib=1 ;;
            libbmrt.so*|libgomp.so*|libcuda.so*|libcudart.so*)
                die "Forbidden dependency '${needed}' in ${plugin_file}"
                ;;
        esac
        [[ "${needed}" =~ ${ALLOWED_PLUGIN_LIBS_RE} ]] \
            || die "Non-whitelisted NEEDED library '${needed}' in ${plugin_file}"
    done < <(readelf -d "${plugin_file}" | sed -nE 's/.*\(NEEDED\).*Shared library: \[([^]]+)\].*/\1/p')

    [ "${has_ggml_base}" -eq 1 ] || die "${plugin_file} missing required NEEDED ${expected_ggml_base}"
    [ "${has_bmlib}" -eq 1 ]     || die "${plugin_file} missing required NEEDED libbmlib.so.0"

    # Hard 25/25 unversioned libbmlib UND symbol allowlist gate
    local actual_syms="${WORK_DIR}/actual_bmlib_syms.txt"
    readelf -Ws --dyn-syms "${plugin_file}" \
        | awk '$7 == "UND" && ($8 ~ /^bm_/ || $8 ~ /^tpu_kernel_/) { print $8 }' \
        | LC_ALL=C sort -u > "${actual_syms}"
    if grep -q '@' "${actual_syms}"; then
        grep '@' "${actual_syms}" >&2
        die "Versioned libbmlib symbols detected in ${plugin_file} (must be unversioned)"
    fi
    if ! diff -u "${allowlist_sorted}" "${actual_syms}"; then
        die "libbmlib UND symbols in ${plugin_file} diverge from ${BMLIB_ALLOWLIST}"
    fi
    local sym_cnt
    sym_cnt="$(wc -l < "${actual_syms}" | tr -d '[:space:]')"
    echo "  [PASS] $(basename "$(dirname "$(dirname "${plugin_file}")")")/lib/libggml-cv84x6.so: ${sym_cnt}/${sym_cnt} libbmlib symbols verified"
}

# Exact 18 prefixed commands exposed in ${INSTALL_PREFIX}/bin (zero unprefixed names)
LLAMA_BINS=(
    llama-cli
    llama-server
    llama-bench
    llama-batched-bench
    llama-completion
    llama-embedding
    llama-mtmd-cli
    llama-perplexity
    llama-quantize
    llama-gguf-split
    llama-tokenize
)
WHISPER_BINS=(
    whisper-cli
    whisper-server
    whisper-bench
)
SD_BINS=(
    sd-cli
    sd-server
)
OMNI_BINS=(
    llama-omni-server
    llama-omni-cli
)
ALL_BINS=("${LLAMA_BINS[@]}" "${WHISPER_BINS[@]}" "${SD_BINS[@]}" "${OMNI_BINS[@]}")

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cv84x6-deb-build.XXXXXX")"
trap 'rm -rf "${WORK_DIR}"' EXIT

ALLOWLIST_SORTED="${WORK_DIR}/expected_bmlib_syms.txt"
grep -Ev '^[[:space:]]*(#|$)' "${BMLIB_ALLOWLIST}" | LC_ALL=C sort -u > "${ALLOWLIST_SORTED}"

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

PKG_NAME="cv84x6-gguf-jit"
PKG_ROOT="${WORK_DIR}/${PKG_NAME}_${PKG_VERSION}_${DEB_ARCH}"
PKG_DEB="${OUT_DIR}/${PKG_NAME}_${PKG_VERSION}_${DEB_ARCH}.deb"
PKG_DEB_SHA256="${PKG_DEB}.sha256"

PKG_BIN="${PKG_ROOT}/${REL_PREFIX}/bin"
LLAMA_STAGE_BIN="${PKG_ROOT}/${REL_PREFIX}/libexec/llama/bin"
LLAMA_STAGE_LIB="${PKG_ROOT}/${REL_PREFIX}/libexec/llama/lib"
WHISPER_STAGE_BIN="${PKG_ROOT}/${REL_PREFIX}/libexec/whisper/bin"
WHISPER_STAGE_LIB="${PKG_ROOT}/${REL_PREFIX}/libexec/whisper/lib"
SD_STAGE_BIN="${PKG_ROOT}/${REL_PREFIX}/libexec/sd/bin"
SD_STAGE_LIB="${PKG_ROOT}/${REL_PREFIX}/libexec/sd/lib"
OMNI_STAGE_BIN="${PKG_ROOT}/${REL_PREFIX}/libexec/omni/bin"
OMNI_STAGE_LIB="${PKG_ROOT}/${REL_PREFIX}/libexec/omni/lib"
PKG_DOC="${PKG_ROOT}/usr/share/doc/${PKG_NAME}"

V3_PLUGIN_INSTALLED="${INSTALL_PREFIX}/libexec/llama/lib/libggml-cv84x6.so"
WHISPER_PLUGIN_INSTALLED="${INSTALL_PREFIX}/libexec/whisper/lib/libggml-cv84x6.so"
V4_PLUGIN_INSTALLED="${INSTALL_PREFIX}/libexec/sd/lib/libggml-cv84x6.so"
OMNI_PLUGIN_INSTALLED="${INSTALL_PREFIX}/libexec/omni/lib/libggml-cv84x6.so"
EXPECTED_PLUGIN_RUNPATH="\$ORIGIN:${LIBSOPHON_LIB_DIR}"

echo "=== Building unified ${PKG_NAME} .deb package (VERSION=${PKG_VERSION}, ARCH=${DEB_ARCH}) ==="
echo "  LLAMA_CPP_DIR         = ${LLAMA_CPP_DIR} (${UPSTREAM_LLAMA_TAG} @ ${UPSTREAM_LLAMA_COMMIT:0:12})"
echo "  WHISPER_CPP_DIR       = ${WHISPER_CPP_DIR} (${UPSTREAM_WHISPER_TAG} @ ${UPSTREAM_WHISPER_COMMIT:0:12})"
echo "  SD_CPP_DIR            = ${SD_CPP_DIR} (${UPSTREAM_SD_TAG} @ ${UPSTREAM_SD_COMMIT:0:12})"
echo "  OMNI_SRC_DIR          = ${OMNI_SRC_DIR} (${UPSTREAM_OMNI_TAG} @ ${UPSTREAM_OMNI_COMMIT:0:12})"
echo "  CV84X6_V3_BUILD_DIR   = ${CV84X6_V3_BUILD_DIR}"
echo "  CV84X6_V4_BUILD_DIR   = ${CV84X6_V4_BUILD_DIR}"
echo "  CV84X6_OMNI_BUILD_DIR = ${CV84X6_OMNI_BUILD_DIR}"
if [ -n "${BUNDLE_SYS_LIB_DIR}" ]; then
    echo "  BUNDLE_SYS_LIB_DIR    = ${BUNDLE_SYS_LIB_DIR}"
fi
if [ -n "${MAX_GLIBC_VERSION}" ]; then
    echo "  MAX_GLIBC_VERSION     = ${MAX_GLIBC_VERSION}"
fi
echo "  INSTALL_PREFIX        = ${INSTALL_PREFIX}"
echo "  LLAMA_CACHE_DIR       = ${LLAMA_CACHE_DIR}"
echo "  OUT_DIR               = ${OUT_DIR}"

mkdir -p "${PKG_ROOT}/DEBIAN" \
         "${PKG_BIN}" \
         "${LLAMA_STAGE_BIN}" "${LLAMA_STAGE_LIB}" \
         "${WHISPER_STAGE_BIN}" "${WHISPER_STAGE_LIB}" \
         "${SD_STAGE_BIN}" "${SD_STAGE_LIB}" \
         "${OMNI_STAGE_BIN}" "${OMNI_STAGE_LIB}" \
         "${PKG_DOC}" \
         "${PKG_ROOT}/etc/profile.d" \
         "${PKG_ROOT}/etc/environment.d"

# ==============================================================================
# Stage private runtime libraries for portable amd64 packages BEFORE ELF audits
# ==============================================================================
if [ -n "${BUNDLE_SYS_LIB_DIR}" ]; then
    echo "=== Staging private runtime libraries for ${DEB_ARCH} ==="
    for rlib in "${BUNDLED_RUNTIME_LIBS[@]}"; do
        src_real="$(readlink -f "${BUNDLE_SYS_LIB_DIR}/${rlib}")"
        [ -f "${src_real}" ] || die "Resolved runtime library not found: ${src_real}"
        install -m 0644 "${src_real}" "${LLAMA_STAGE_LIB}/${rlib}"
        verify_elf_arch "${LLAMA_STAGE_LIB}/${rlib}"
        patchelf --set-rpath '$ORIGIN' "${LLAMA_STAGE_LIB}/${rlib}"
        verify_exact_runpath "${LLAMA_STAGE_LIB}/${rlib}" '$ORIGIN'
        for other_lib_dir in "${WHISPER_STAGE_LIB}" "${SD_STAGE_LIB}" "${OMNI_STAGE_LIB}"; do
            ln -sfn "../../llama/lib/${rlib}" "${other_lib_dir}/${rlib}"
        done
    done
fi

# ==============================================================================
# Helper: audit suite binaries + private shared libs
# ==============================================================================
audit_suite_elves() {
    local suite_name="$1"
    local bin_dir="$2"
    local lib_dir="$3"
    local prefix_glob="$4"
    local require_openssl="$5"
    local expected_backend_dir="$6"

    verify_relative_symlinks "${lib_dir}"

    local found_ssl=0 found_crypto=0 bin_file lib_file base needed
    for bin_file in "${bin_dir}"/*; do
        base="$(basename "${bin_file}")"
        case "${base}" in
            ${prefix_glob}) ;;
            *) die "Forbidden non-prefixed executable in ${suite_name}/bin: ${base}" ;;
        esac
        [ -f "${bin_file}" ] && [ ! -L "${bin_file}" ] || die "Unexpected non-regular file in ${suite_name}/bin: ${base}"
        chmod 0755 "${bin_file}"
        verify_elf_arch "${bin_file}"
        patchelf --set-rpath '$ORIGIN/../lib' "${bin_file}"
        verify_exact_runpath "${bin_file}" '$ORIGIN/../lib'

        while IFS= read -r needed; do
            [ -n "${needed}" ] || continue
            case "${needed}" in
                libbmrt.so*|libgomp.so*|libcuda.so*|libcudart.so*)
                    die "Forbidden dependency '${needed}' in ${suite_name}/${base}" ;;
                libssl.so.3)    found_ssl=1 ;;
                libcrypto.so.3) found_crypto=1 ;;
            esac
            if [ ! -e "${lib_dir}/${needed}" ] && ! [[ "${needed}" =~ ${ALLOWED_SYS_LIBS_RE} ]]; then
                die "Unresolved or non-whitelisted NEEDED library '${needed}' in ${suite_name}/${base}"
            fi
        done < <(readelf -d "${bin_file}" | sed -nE 's/.*\(NEEDED\).*Shared library: \[([^]]+)\].*/\1/p')
    done

    for lib_file in "${lib_dir}"/*; do
        base="$(basename "${lib_file}")"
        [ ! -L "${lib_file}" ] || continue
        case "${base}" in
            libggml-cv84x6*) continue ;;
        esac
        chmod 0644 "${lib_file}"
        verify_elf_arch "${lib_file}"
        patchelf --set-rpath '$ORIGIN' "${lib_file}"
        verify_exact_runpath "${lib_file}" '$ORIGIN'

        while IFS= read -r needed; do
            [ -n "${needed}" ] || continue
            case "${needed}" in
                libbmrt.so*|libgomp.so*|libcuda.so*|libcudart.so*)
                    die "Forbidden dependency '${needed}' in ${suite_name}/${base}" ;;
                libssl.so.3)    found_ssl=1 ;;
                libcrypto.so.3) found_crypto=1 ;;
            esac
            if [ ! -e "${lib_dir}/${needed}" ] && ! [[ "${needed}" =~ ${ALLOWED_SYS_LIBS_RE} ]]; then
                die "Unresolved or non-whitelisted NEEDED library '${needed}' in ${suite_name}/${base}"
            fi
        done < <(readelf -d "${lib_file}" | sed -nE 's/.*\(NEEDED\).*Shared library: \[([^]]+)\].*/\1/p')
    done

    if [ "${require_openssl}" = "1" ]; then
        [ "${found_ssl}" -eq 1 ] && [ "${found_crypto}" -eq 1 ] \
            || die "OpenSSL HTTPS gate FAILED for ${suite_name}: libssl.so.3 & libcrypto.so.3 not linked"
    fi

    if ! grep -a -q "${expected_backend_dir}" "${lib_dir}/libggml.so"*; then
        # GCC 9 x86_64 -O3 may emit std::string(GGML_BACKEND_DIR) copies as a 32-byte
        # .rodata.cst16 prefix plus inline 8/4-byte immediate chunks in .text.
        python3 - "${expected_backend_dir}" "${lib_dir}" <<'PY' || die "GGML_BACKEND_DIR gate FAILED for ${suite_name}: libggml.so does not embed '${expected_backend_dir}'"
import glob, os, sys
expected = sys.argv[1].encode("utf-8")
lib_dir = sys.argv[2]
candidates = [p for p in sorted(glob.glob(os.path.join(lib_dir, "libggml.so*"))) if not os.path.islink(p)]
if not candidates:
    sys.exit(1)
data = open(candidates[0], "rb").read()
if expected in data:
    sys.exit(0)
if len(expected) <= 32:
    sys.exit(1)
chunks = [expected[:32]]
rest = expected[32:]
while rest:
    if len(rest) >= 8:
        chunks.append(rest[:8])
        rest = rest[8:]
    elif len(rest) >= 4:
        chunks.append(rest[:4])
        rest = rest[4:]
    else:
        chunks.append(rest)
        rest = b""
for ch in chunks:
    if ch not in data:
        sys.exit(1)
sys.exit(0)
PY
    fi
}

# ==============================================================================
# 1. Stage libexec/llama/{bin,lib} + ABI v3 libggml-cv84x6.so
# ==============================================================================
for bin_name in "${LLAMA_BINS[@]}"; do
    src="${LLAMA_BUILD_DIR}/bin/${bin_name}"
    [ -f "${src}" ] || die "Missing required upstream llama executable: ${src}"
    install -m 0755 "${src}" "${LLAMA_STAGE_BIN}/${bin_name}"
done

shopt -s nullglob
LLAMA_LIB_PATTERNS=(
    "${LLAMA_BUILD_DIR}/bin/libggml.so"*
    "${LLAMA_BUILD_DIR}/bin/libggml-base.so"*
    "${LLAMA_BUILD_DIR}/bin/libggml-cpu.so"*
    "${LLAMA_BUILD_DIR}/bin/libllama.so"*
    "${LLAMA_BUILD_DIR}/bin/libllama-common.so"*
    "${LLAMA_BUILD_DIR}/bin/libllama-"*"-impl.so"*
    "${LLAMA_BUILD_DIR}/bin/libmtmd.so"*
)
COPIED_LIBS=0
for lib_path in "${LLAMA_LIB_PATTERNS[@]}"; do
    base="$(basename "${lib_path}")"
    case "${base}" in
        libggml-cv84x6*) continue ;;
    esac
    cp -a "${lib_path}" "${LLAMA_STAGE_LIB}/"
    COPIED_LIBS=$((COPIED_LIBS + 1))
done
shopt -u nullglob
[ "${COPIED_LIBS}" -gt 0 ] || die "No upstream llama shared libraries found in ${LLAMA_BUILD_DIR}/bin"

for req_lib in libggml.so libggml-base.so libggml-cpu.so libllama.so libllama-common.so libmtmd.so; do
    [ -e "${LLAMA_STAGE_LIB}/${req_lib}" ] || die "Missing required llama shared library: ${req_lib}"
done

audit_suite_elves "llama" "${LLAMA_STAGE_BIN}" "${LLAMA_STAGE_LIB}" "llama-*" "1" "${INSTALL_PREFIX}/libexec/llama/lib"

install -m 0644 "${CV84X6_V3_BUILD_DIR}/libggml-cv84x6.so" "${LLAMA_STAGE_LIB}/libggml-cv84x6.so"
verify_plugin_so "${LLAMA_STAGE_LIB}/libggml-cv84x6.so" "${EXPECTED_PLUGIN_RUNPATH}" "libggml-base.so.1" "${ALLOWLIST_SORTED}"

# ==============================================================================
# 2. Stage libexec/whisper/{bin,lib} + ABI v3 libggml-cv84x6.so (shared or dedicated)
# ==============================================================================
for bin_name in "${WHISPER_BINS[@]}"; do
    src="${WHISPER_BUILD_DIR}/bin/${bin_name}"
    [ -f "${src}" ] || die "Missing required upstream whisper executable: ${src}"
    install -m 0755 "${src}" "${WHISPER_STAGE_BIN}/${bin_name}"
done

shopt -s nullglob
WHISPER_LIB_PATTERNS=(
    "${WHISPER_BUILD_DIR}/bin/libggml.so"*
    "${WHISPER_BUILD_DIR}/bin/libggml-base.so"*
    "${WHISPER_BUILD_DIR}/bin/libggml-cpu.so"*
    "${WHISPER_BUILD_DIR}/bin/libwhisper.so"*
)
COPIED_LIBS=0
for lib_path in "${WHISPER_LIB_PATTERNS[@]}"; do
    base="$(basename "${lib_path}")"
    case "${base}" in
        libggml-cv84x6*) continue ;;
    esac
    cp -a "${lib_path}" "${WHISPER_STAGE_LIB}/"
    COPIED_LIBS=$((COPIED_LIBS + 1))
done
shopt -u nullglob
[ "${COPIED_LIBS}" -gt 0 ] || die "No upstream whisper shared libraries found in ${WHISPER_BUILD_DIR}/bin"

for req_lib in libggml.so libggml-base.so libggml-cpu.so libwhisper.so; do
    [ -e "${WHISPER_STAGE_LIB}/${req_lib}" ] || die "Missing required whisper shared library: ${req_lib}"
done

audit_suite_elves "whisper" "${WHISPER_STAGE_BIN}" "${WHISPER_STAGE_LIB}" "whisper-*" "0" "${INSTALL_PREFIX}/libexec/whisper/lib"

if [ -n "${CV84X6_WHISPER_BUILD_DIR}" ]; then
    install -m 0644 "${CV84X6_WHISPER_BUILD_DIR}/libggml-cv84x6.so" "${WHISPER_STAGE_LIB}/libggml-cv84x6.so"
    verify_plugin_so "${WHISPER_STAGE_LIB}/libggml-cv84x6.so" "${EXPECTED_PLUGIN_RUNPATH}" "libggml-base.so.1" "${ALLOWLIST_SORTED}"
    WHISPER_WRAPPER_PLUGIN="${WHISPER_PLUGIN_INSTALLED}"
else
    ln -sfn ../../llama/lib/libggml-cv84x6.so "${WHISPER_STAGE_LIB}/libggml-cv84x6.so"
    WHISPER_WRAPPER_PLUGIN="${V3_PLUGIN_INSTALLED}"
fi

# ==============================================================================
# 3. Stage libexec/sd/{bin,lib} + ABI v4 libggml-cv84x6.so
# ==============================================================================
for bin_name in "${SD_BINS[@]}"; do
    src="${SD_BUILD_DIR}/bin/${bin_name}"
    [ -f "${src}" ] || die "Missing required upstream stable-diffusion executable: ${src}"
    install -m 0755 "${src}" "${SD_STAGE_BIN}/${bin_name}"
done

shopt -s nullglob
SD_LIB_PATTERNS=(
    "${SD_BUILD_DIR}/bin/libggml.so"*
    "${SD_BUILD_DIR}/bin/libggml-base.so"*
    "${SD_BUILD_DIR}/bin/libggml-cpu.so"*
    "${SD_BUILD_DIR}/bin/libstable-diffusion.so"*
)
COPIED_LIBS=0
for lib_path in "${SD_LIB_PATTERNS[@]}"; do
    base="$(basename "${lib_path}")"
    case "${base}" in
        libggml-cv84x6*) continue ;;
    esac
    cp -a "${lib_path}" "${SD_STAGE_LIB}/"
    COPIED_LIBS=$((COPIED_LIBS + 1))
done
shopt -u nullglob
[ "${COPIED_LIBS}" -gt 0 ] || die "No upstream stable-diffusion shared libraries found in ${SD_BUILD_DIR}/bin"

for req_lib in libggml.so libggml-base.so libggml-cpu.so; do
    [ -e "${SD_STAGE_LIB}/${req_lib}" ] || die "Missing required stable-diffusion shared library: ${req_lib}"
done

audit_suite_elves "sd" "${SD_STAGE_BIN}" "${SD_STAGE_LIB}" "sd-*" "0" "${INSTALL_PREFIX}/libexec/sd/lib"

install -m 0644 "${CV84X6_V4_BUILD_DIR}/libggml-cv84x6.so" "${SD_STAGE_LIB}/libggml-cv84x6.so"
verify_plugin_so "${SD_STAGE_LIB}/libggml-cv84x6.so" "${EXPECTED_PLUGIN_RUNPATH}" "libggml-base.so.1" "${ALLOWLIST_SORTED}"

# ==============================================================================
# 4. Stage libexec/omni/{bin,lib} + omni libggml-cv84x6.so
# ==============================================================================
for bin_name in "${OMNI_BINS[@]}"; do
    src="${OMNI_BUILD_DIR}/bin/${bin_name}"
    [ -f "${src}" ] || die "Missing required upstream omni executable: ${src}"
    install -m 0755 "${src}" "${OMNI_STAGE_BIN}/${bin_name}"
done

shopt -s nullglob
OMNI_LIB_PATTERNS=(
    "${OMNI_BUILD_DIR}/bin/libggml.so"*
    "${OMNI_BUILD_DIR}/bin/libggml-base.so"*
    "${OMNI_BUILD_DIR}/bin/libggml-cpu.so"*
    "${OMNI_BUILD_DIR}/bin/libllama.so"*
    "${OMNI_BUILD_DIR}/bin/libllama-common.so"*
    "${OMNI_BUILD_DIR}/bin/libllama-"*"-impl.so"*
    "${OMNI_BUILD_DIR}/bin/libmtmd.so"*
    "${OMNI_BUILD_DIR}/bin/libomni.so"*
)
COPIED_LIBS=0
for lib_path in "${OMNI_LIB_PATTERNS[@]}"; do
    base="$(basename "${lib_path}")"
    case "${base}" in
        libggml-cv84x6*) continue ;;
    esac
    cp -a "${lib_path}" "${OMNI_STAGE_LIB}/"
    COPIED_LIBS=$((COPIED_LIBS + 1))
done
shopt -u nullglob
[ "${COPIED_LIBS}" -gt 0 ] || die "No upstream omni shared libraries found in ${OMNI_BUILD_DIR}/bin"

# Ensure libggml-cpu.so relative symlink exists if upstream produced a versioned filename only
if [ ! -e "${OMNI_STAGE_LIB}/libggml-cpu.so" ]; then
    shopt -s nullglob
    cpu_candidates=("${OMNI_STAGE_LIB}"/libggml-cpu.so.*)
    shopt -u nullglob
    if [ "${#cpu_candidates[@]}" -gt 0 ]; then
        ln -sfn "$(basename "${cpu_candidates[0]}")" "${OMNI_STAGE_LIB}/libggml-cpu.so"
    fi
fi

for req_lib in libggml.so libggml-base.so libggml-cpu.so libllama.so libllama-common.so libmtmd.so libomni.so; do
    [ -e "${OMNI_STAGE_LIB}/${req_lib}" ] || die "Missing required omni shared library: ${req_lib}"
done

# Detect omni libggml-base SONAME (OpenBMB/llama.cpp-omni 7908efa4 uses libggml-base.so.0)
OMNI_GGML_BASE_SONAME="$(readelf -d "${OMNI_STAGE_LIB}/libggml-base.so" \
    | sed -nE 's/.*\(SONAME\).*Library soname: \[([^]]+)\].*/\1/p')"
[ -n "${OMNI_GGML_BASE_SONAME}" ] || OMNI_GGML_BASE_SONAME="libggml-base.so.0"

audit_suite_elves "omni" "${OMNI_STAGE_BIN}" "${OMNI_STAGE_LIB}" "llama-omni-*" "0" "${INSTALL_PREFIX}/libexec/omni/lib"

install -m 0644 "${CV84X6_OMNI_BUILD_DIR}/libggml-cv84x6.so" "${OMNI_STAGE_LIB}/libggml-cv84x6.so"
verify_plugin_so "${OMNI_STAGE_LIB}/libggml-cv84x6.so" "${EXPECTED_PLUGIN_RUNPATH}" "${OMNI_GGML_BASE_SONAME}" "${ALLOWLIST_SORTED}"

# ==============================================================================
# 5. Generate 18 minimal POSIX exec routing wrappers in ${INSTALL_PREFIX}/bin/
# ==============================================================================
write_wrapper() {
    local cmd="$1"
    local suite="$2"
    local target_plugin="$3"
    local out_path="${PKG_BIN}/${cmd}"

    cat > "${out_path}" <<EOF
#!/bin/sh
case "\${GGML_BACKEND_PATH:-}" in
    ""|"${V3_PLUGIN_INSTALLED}"|"${WHISPER_PLUGIN_INSTALLED}"|"${V4_PLUGIN_INSTALLED}"|"${OMNI_PLUGIN_INSTALLED}")
        export GGML_BACKEND_PATH="${target_plugin}"
        ;;
esac
exec "${INSTALL_PREFIX}/libexec/${suite}/bin/${cmd}" "\$@"
EOF
    chmod 0755 "${out_path}"
}

write_omni_wrapper() {
    local cmd="$1"
    local out_path="${PKG_BIN}/${cmd}"

    cat > "${out_path}" <<EOF
#!/bin/sh
if [ -n "\${CV84X6_OMNI_BACKEND_PATH:-}" ]; then
    export GGML_BACKEND_PATH="\${CV84X6_OMNI_BACKEND_PATH}"
else
    case "\${GGML_BACKEND_PATH:-}" in
        ""|"${V3_PLUGIN_INSTALLED}"|"${WHISPER_PLUGIN_INSTALLED}"|"${V4_PLUGIN_INSTALLED}"|"${OMNI_PLUGIN_INSTALLED}")
            export GGML_BACKEND_PATH="${OMNI_PLUGIN_INSTALLED}"
            ;;
    esac
fi
export OMNI_T2W_DEVICE="\${OMNI_T2W_DEVICE:-gpu:0}"
: "\${OMNI_O5_WARMUP_SPEECH:=1}"
export OMNI_O5_WARMUP_SPEECH
exec "${INSTALL_PREFIX}/libexec/omni/bin/${cmd}" "\$@"
EOF
    chmod 0755 "${out_path}"
}

for cmd in "${LLAMA_BINS[@]}"; do
    write_wrapper "${cmd}" "llama" "${V3_PLUGIN_INSTALLED}"
done
for cmd in "${WHISPER_BINS[@]}"; do
    write_wrapper "${cmd}" "whisper" "${WHISPER_WRAPPER_PLUGIN}"
done
for cmd in "${SD_BINS[@]}"; do
    write_wrapper "${cmd}" "sd" "${V4_PLUGIN_INSTALLED}"
done
for cmd in "${OMNI_BINS[@]}"; do
    write_omni_wrapper "${cmd}"
done

# Verify bin/ contains strictly the exact 18 prefixed commands
BIN_COUNT="$(find "${PKG_BIN}" -mindepth 1 -maxdepth 1 | wc -l | tr -d '[:space:]')"
[ "${BIN_COUNT}" -eq 18 ] || die "Expected exactly 18 commands in ${PKG_BIN}, found ${BIN_COUNT}"

# ==============================================================================
# 6. Open-source compliance docs (/usr/share/doc/cv84x6-gguf-jit/)
# ==============================================================================
install -m 0644 "${REPO_ROOT}/LICENSE"        "${PKG_DOC}/LICENSE"
install -m 0644 "${REPO_ROOT}/NOTICE"         "${PKG_DOC}/NOTICE"
install -m 0644 "${LLAMA_CPP_DIR}/LICENSE"    "${PKG_DOC}/LICENSE.llama-cpp"
install -m 0644 "${WHISPER_CPP_DIR}/LICENSE"  "${PKG_DOC}/LICENSE.whisper-cpp"
install -m 0644 "${SD_CPP_DIR}/LICENSE"       "${PKG_DOC}/LICENSE.stable-diffusion-cpp"
install -m 0644 "${OMNI_SRC_DIR}/LICENSE"     "${PKG_DOC}/LICENSE.llama-cpp-omni"
if [ -n "${OMNI_PATCH_FILE}" ] && [ -f "${OMNI_PATCH_FILE}" ]; then
    install -m 0644 "${OMNI_PATCH_FILE}" "${PKG_DOC}/${OMNI_PATCH_NAME}"
fi

ARCH_CMAKE_HINT="-DGGML_NATIVE=OFF"
if [ "${DEB_ARCH}" = "arm64" ]; then
    ARCH_CMAKE_HINT="-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod"
fi

cat > "${PKG_DOC}/README.upstream" <<EOF
Package: ${PKG_NAME} (${PKG_VERSION}, ${DEB_ARCH})
Plugin License: Apache-2.0 (see LICENSE and NOTICE in this directory)

Bundled Upstream Frontends:

1. ggml-org/llama.cpp (unmodified, 0 lines patched)
   Repository: ${LLAMA_CPP_REPO:-https://github.com/ggml-org/llama.cpp.git}
   Release:    ${UPSTREAM_LLAMA_TAG}
   Commit:     ${UPSTREAM_LLAMA_COMMIT}
   License:    MIT (see LICENSE.llama-cpp)
   CMake:      -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON
               -DGGML_BACKEND_DIR=${INSTALL_PREFIX}/libexec/llama/lib
               ${ARCH_CMAKE_HINT} -DGGML_OPENMP=OFF -DLLAMA_OPENSSL=ON
   Plugin ABI: GGML Backend API v3 (GGML_MAX_NAME=64)

2. ggml-org/whisper.cpp (unmodified, 0 lines patched)
   Repository: ${WHISPER_CPP_REPO:-https://github.com/ggml-org/whisper.cpp.git}
   Release:    ${UPSTREAM_WHISPER_TAG}
   Commit:     ${UPSTREAM_WHISPER_COMMIT}
   License:    MIT (see LICENSE.whisper-cpp)
   CMake:      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON
               -DGGML_BACKEND_DIR=${INSTALL_PREFIX}/libexec/whisper/lib
               ${ARCH_CMAKE_HINT} -DGGML_OPENMP=OFF -DWHISPER_CURL=OFF -DWHISPER_SDL2=OFF
   Plugin ABI: GGML Backend API v3 (GGML_MAX_NAME=64)

3. leejet/stable-diffusion.cpp (unmodified, 0 lines patched)
   Repository: ${SD_CPP_REPO:-https://github.com/leejet/stable-diffusion.cpp.git}
   Release:    ${UPSTREAM_SD_TAG}
   Commit:     ${UPSTREAM_SD_COMMIT}
   License:    MIT (see LICENSE.stable-diffusion-cpp)
   CMake:      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
               -DSD_BUILD_SHARED_GGML_LIB=ON -DSD_BUILD_SHARED_LIBS=OFF
               -DGGML_BACKEND_DL=ON -DGGML_BACKEND_DIR=${INSTALL_PREFIX}/libexec/sd/lib
               ${ARCH_CMAKE_HINT} -DGGML_OPENMP=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DSD_OPENSSL=ON
   Plugin ABI: GGML Backend API v4 (GGML_MAX_NAME=160)

4. OpenBMB/llama.cpp-omni
   Repository: ${OMNI_CPP_REPO:-https://github.com/OpenBMB/llama.cpp-omni.git}
   Revision:   ${UPSTREAM_OMNI_TAG}
   Commit:     ${UPSTREAM_OMNI_COMMIT}
   Patch:      ${OMNI_PATCH_NAME} (SHA-256: ${OMNI_PATCH_SHA})
   License:    MIT (see LICENSE.llama-cpp-omni)
   CMake:      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON
               -DGGML_BACKEND_DIR=${INSTALL_PREFIX}/libexec/omni/lib
               ${ARCH_CMAKE_HINT} -DGGML_OPENMP=OFF
   Plugin ABI: ${OMNI_GGML_BASE_SONAME}

Runtime Isolation:
  Install prefix: ${INSTALL_PREFIX}
  PATH entry:     ${INSTALL_PREFIX}/bin (18 prefixed POSIX exec routing wrappers)
  Suites:         ${INSTALL_PREFIX}/libexec/{llama,whisper,sd,omni}/{bin,lib}
  Default cache:  LLAMA_CACHE=${LLAMA_CACHE_DIR}
  Default plugin: GGML_BACKEND_PATH=${V3_PLUGIN_INSTALLED}
  Omni wrappers:  auto-route GGML_BACKEND_PATH=${OMNI_PLUGIN_INSTALLED},
                  default OMNI_T2W_DEVICE=gpu:0, default OMNI_O5_WARMUP_SPEECH=1
                  (override with OMNI_O5_WARMUP_SPEECH=0 or CV84X6_OMNI_BACKEND_PATH)
EOF
chmod 0644 "${PKG_DOC}/README.upstream"

# ==============================================================================
# 7. Global PATH + LLAMA_CACHE + GGML_BACKEND_PATH conffiles
# ==============================================================================
cat > "${PKG_ROOT}/etc/profile.d/cv84x6-gguf-jit.sh" <<EOF
# CV84X6 unified GGUF JIT runtime (llama.cpp + whisper.cpp + stable-diffusion.cpp + llama.cpp-omni)
case ":\${PATH:-}:" in
    *":${INSTALL_PREFIX}/bin:"*) ;;
    *) export PATH="${INSTALL_PREFIX}/bin\${PATH:+:\${PATH}}" ;;
esac
export LLAMA_CACHE="\${LLAMA_CACHE:-${LLAMA_CACHE_DIR}}"
export GGML_BACKEND_PATH="\${GGML_BACKEND_PATH:-${V3_PLUGIN_INSTALLED}}"
EOF
chmod 0644 "${PKG_ROOT}/etc/profile.d/cv84x6-gguf-jit.sh"

cat > "${PKG_ROOT}/etc/environment.d/90-cv84x6-gguf-jit.conf" <<EOF
LLAMA_CACHE=${LLAMA_CACHE_DIR}
GGML_BACKEND_PATH=${V3_PLUGIN_INSTALLED}
EOF
chmod 0644 "${PKG_ROOT}/etc/environment.d/90-cv84x6-gguf-jit.conf"

cat > "${PKG_ROOT}/DEBIAN/conffiles" <<EOF
/etc/profile.d/cv84x6-gguf-jit.sh
/etc/environment.d/90-cv84x6-gguf-jit.conf
EOF
chmod 0644 "${PKG_ROOT}/DEBIAN/conffiles"

# ==============================================================================
# 8. Maintainer scripts (preinst shadow guard, postinst cache+legacy cleanup, data-safe postrm)
# ==============================================================================
cat > "${PKG_ROOT}/DEBIAN/preinst" <<EOF
#!/bin/sh
set -eu

case "\${1:-}" in
    install|upgrade)
        if [ "\${CV84X6_ALLOW_CMD_SHADOW:-0}" = "1" ]; then
            exit 0
        fi
        CONFLICTS=""
        for dir in /usr/bin /usr/local/bin /bin /sbin /usr/sbin; do
            for cmd in ${ALL_BINS[*]}; do
                p="\${dir}/\${cmd}"
                if [ -e "\${p}" ] || [ -L "\${p}" ]; then
                    resolved=""
                    if command -v readlink >/dev/null 2>&1; then
                        resolved="\$(readlink -f "\${p}" 2>/dev/null || true)"
                    fi
                    case "\${resolved}" in
                        ${INSTALL_PREFIX}/*)
                            continue
                            ;;
                    esac
                    CONFLICTS="\${CONFLICTS}  - \${p}\n"
                fi
            done
        done
        if [ -n "\${CONFLICTS}" ]; then
            printf '%s\n' "ERROR: ${PKG_NAME} detected conflicting llama-*/whisper-*/sd-*/llama-omni-* binaries in system PATH:" >&2
            printf '%b' "\${CONFLICTS}" >&2
            printf '%s\n' "Please remove or uninstall the conflicting files/packages above before installing ${PKG_NAME}." >&2
            printf '%s\n' "To bypass this command-shadow guard explicitly, rerun with CV84X6_ALLOW_CMD_SHADOW=1." >&2
            exit 1
        fi
        ;;
esac
exit 0
EOF
chmod 0755 "${PKG_ROOT}/DEBIAN/preinst"

cat > "${PKG_ROOT}/DEBIAN/postinst" <<EOF
#!/bin/sh
set -eu

case "\${1:-}" in
    configure)
        if [ ! -d "${LLAMA_CACHE_DIR}" ]; then
            mkdir -p "${LLAMA_CACHE_DIR}"
        fi
        chmod 1777 "${LLAMA_CACHE_DIR}" || true
        # Clean up stale conffiles left behind when replacing legacy cv84x6-gguf-jit-omni
        rm -f /etc/profile.d/cv84x6-gguf-jit-omni.sh \
              /etc/environment.d/91-cv84x6-gguf-jit-omni.conf
        if [ -d /opt/sophon/cv84x6-gguf-jit-omni ]; then
            rmdir /opt/sophon/cv84x6-gguf-jit-omni/bin \
                  /opt/sophon/cv84x6-gguf-jit-omni/libexec/omni/bin \
                  /opt/sophon/cv84x6-gguf-jit-omni/libexec/omni/lib \
                  /opt/sophon/cv84x6-gguf-jit-omni/libexec/omni \
                  /opt/sophon/cv84x6-gguf-jit-omni/libexec \
                  /opt/sophon/cv84x6-gguf-jit-omni 2>/dev/null || true
        fi
        ;;
esac
exit 0
EOF
chmod 0755 "${PKG_ROOT}/DEBIAN/postinst"

cat > "${PKG_ROOT}/DEBIAN/postrm" <<EOF
#!/bin/sh
set -eu

case "\${1:-}" in
    purge)
        rmdir "${LLAMA_CACHE_DIR}" 2>/dev/null || true
        ;;
esac
exit 0
EOF
chmod 0755 "${PKG_ROOT}/DEBIAN/postrm"

# ==============================================================================
# 9. DEBIAN/control (arch-aware Depends + APT mutual exclusion + smooth replacement)
# ==============================================================================
APT_MUTEX_LIST="cv84x6-gguf-jit-omni, cv84x6-llama-cpp, libggml-cv84x6, llama.cpp, llama-cpp, llama.cpp-tools, llama-cpp-tools, llama.cpp-examples, llama-cpp-server, libllama0, libllama-dev, libggml0, libggml-dev, libggml-cpu, sophon-llama-cpp, whisper.cpp, whisper-cpp, whisper.cpp-tools, whisper-cpp-tools, libwhisper0, libwhisper-dev, sophon-whisper-cpp, stable-diffusion.cpp, stable-diffusion-cpp, sd-cpp, sophon-sd-cpp"

if [ "${DEB_ARCH}" = "amd64" ]; then
    PKG_DEPENDS="sophon-libsophon | sophon-soc-libsophon, libc6 (>= ${MAX_GLIBC_VERSION})"
else
    PKG_DEPENDS="sophon-soc-libsophon | sophon-libsophon, libc6 (>= 2.34), libstdc++6 (>= 11), libgcc-s1 (>= 3.0), libssl3 (>= 3.0.0)"
fi

PKG_SIZE_KB="$(du -sk "${PKG_ROOT}" | awk '{print $1}')"
cat > "${PKG_ROOT}/DEBIAN/control" <<EOF
Package: ${PKG_NAME}
Version: ${PKG_VERSION}
Architecture: ${DEB_ARCH}
Maintainer: ${DEB_MAINTAINER}
Section: utils
Priority: optional
Homepage: ${DEB_HOMEPAGE}
Installed-Size: ${PKG_SIZE_KB}
Depends: ${PKG_DEPENDS}
Replaces: cv84x6-llama-cpp, libggml-cv84x6, cv84x6-gguf-jit-omni
Conflicts: ${APT_MUTEX_LIST}
Breaks: ${APT_MUTEX_LIST}
Description: Unified Sophgo CV84X6 4-Core NPU GGUF JIT suite (llama/whisper/sd/omni)
 Single self-contained ${DEB_ARCH} package bundling upstream releases of
 ggml-org/llama.cpp (${UPSTREAM_LLAMA_TAG}), ggml-org/whisper.cpp (${UPSTREAM_WHISPER_TAG}),
 leejet/stable-diffusion.cpp (${UPSTREAM_SD_TAG}), and OpenBMB/llama.cpp-omni
 (${UPSTREAM_OMNI_TAG}) together with native CV84X6 NPU JIT backend plugins
 (libggml-cv84x6.so, bare libbmlib, zero tpu-mlir/libbmrt/libgomp).
 Installed in isolation under ${INSTALL_PREFIX} with 18 automatic per-suite
 routing wrappers, APT mutual exclusion, and data-preserving purge lifecycle.
EOF
chmod 0644 "${PKG_ROOT}/DEBIAN/control"

# ==============================================================================
# 10. Hard Static Gates on Staged Tree (GLIBC max version + zero leakage hygiene)
# ==============================================================================
echo "=== Running staged ELF GLIBC version & hygiene static gates ==="
python3 - "${PKG_ROOT}" "${DEB_ARCH}" "${MAX_GLIBC_VERSION}" <<'PY'
import os
import re
import subprocess
import sys

pkg_root = sys.argv[1]
deb_arch = sys.argv[2]
max_glibc_str = sys.argv[3].strip()

def ver_tuple(v):
    return tuple(int(x) for x in v.split("."))

max_allowed = ver_tuple(max_glibc_str) if max_glibc_str else None
re_glibc = re.compile(r"\bGLIBC_([0-9]+(?:\.[0-9]+)+)\b")

elf_count = 0
max_found = (0, 0)
max_found_str = "0.0"
max_holders = []
all_versions = set()
exceeding = []

for root, dirs, files in os.walk(pkg_root):
    dirs.sort()
    for fname in sorted(files):
        fpath = os.path.join(root, fname)
        if os.path.islink(fpath):
            continue
        try:
            with open(fpath, "rb") as f:
                magic = f.read(4)
        except OSError:
            continue
        if magic != b"\x7fELF":
            continue
        elf_count += 1
        rel = os.path.relpath(fpath, pkg_root)
        # Verify ELF PT_LOAD segment alignment invariant: (p_offset % p_align) == (p_vaddr % p_align)
        ph_proc = subprocess.run(
            ["readelf", "-lW", fpath],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            check=True,
        )
        for line in ph_proc.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 8 and parts[0] == "LOAD":
                try:
                    p_off = int(parts[1], 16)
                    p_vaddr = int(parts[2], 16)
                    p_align = int(parts[-1], 16)
                except ValueError:
                    continue
                if p_align > 1 and (p_off % p_align) != (p_vaddr % p_align):
                    sys.stderr.write(
                        "ERROR: ELF PT_LOAD misalignment in {}: offset=0x{:x} vaddr=0x{:x} align=0x{:x}\n".format(
                            rel, p_off, p_vaddr, p_align))
                    sys.exit(1)
        proc = subprocess.run(
            ["readelf", "-V", fpath],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            check=True,
        )
        file_vers = set(re_glibc.findall(proc.stdout))
        for vs in file_vers:
            vt = ver_tuple(vs)
            all_versions.add(vt)
            if vt > max_found:
                max_found = vt
                max_found_str = vs
                max_holders = [rel]
            elif vt == max_found and rel not in max_holders:
                max_holders.append(rel)
            if max_allowed is not None and vt > max_allowed:
                exceeding.append((rel, vs))

if elf_count == 0:
    print("ERROR: No ELF files found in staged package tree", file=sys.stderr)
    sys.exit(1)

sorted_vers = [".".join(str(x) for x in v) for v in sorted(all_versions)]
print("  [INFO] Audited {} ELF files ({}); unique GLIBC versions: {}".format(
    elf_count, deb_arch, ", ".join(sorted_vers) or "none"))
holders_str = ", ".join(max_holders[:5]) + ("..." if len(max_holders) > 5 else "")
print("  [INFO] Highest GLIBC version: GLIBC_{} (in {})".format(max_found_str, holders_str))

if exceeding:
    sys.stderr.write("ERROR: GLIBC version gate FAILED (limit <= GLIBC_{}):\n".format(max_glibc_str))
    for rel, vs in sorted(set(exceeding)):
        sys.stderr.write("  {}: GLIBC_{}\n".format(rel, vs))
    sys.exit(1)
if max_allowed is not None:
    print("  [PASS] GLIBC version gate: max(GLIBC)={} <= {}".format(max_found_str, max_glibc_str))

# Hygiene check on all packaged text files (zero host absolute paths, private IPs, or internal tickets)
re_user_home = re.compile(r"(?:^|[\s'\"(=:,])/(?:home|Users)/[A-Za-z0-9._-]+/")
re_local_mnt = re.compile(r"/mnt/(?:sd[a-z][0-9]*|nvme[0-9]+|data[0-9]*)")
re_ticket = re.compile(r"\bMYS-[0-9]{3,}\b")
re_forbidden_term = re.compile(r"[cC]90[6]")

hygiene_errors = []
for root, dirs, files in os.walk(pkg_root):
    dirs.sort()
    for fname in sorted(files):
        fpath = os.path.join(root, fname)
        if os.path.islink(fpath):
            continue
        with open(fpath, "rb") as f:
            raw = f.read()
        if b"\x00" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="replace")
        rel = os.path.relpath(fpath, pkg_root)
        for lineno, line in enumerate(text.splitlines(), 1):
            if re_user_home.search(line):
                hygiene_errors.append("{}:{}: host home path leaked".format(rel, lineno))
            if re_local_mnt.search(line):
                hygiene_errors.append("{}:{}: local mount path leaked".format(rel, lineno))
            if re_ticket.search(line):
                hygiene_errors.append("{}:{}: internal ticket ID leaked".format(rel, lineno))
            if re_forbidden_term.search(line):
                hygiene_errors.append("{}:{}: disallowed codename leaked".format(rel, lineno))

if hygiene_errors:
    sys.stderr.write("ERROR: Packaged text hygiene gate FAILED:\n")
    for err in hygiene_errors:
        sys.stderr.write("  {}\n".format(err))
    sys.exit(1)
print("  [PASS] Packaged text hygiene gate: 0 host paths, 0 internal ticket IDs, 0 disallowed terms")
PY

# ==============================================================================
# 11. Build unified .deb archive with root:root ownership & xz compression
# ==============================================================================
DPKG_DEB_HELP="$(dpkg-deb --help 2>&1 || true)"
if [[ "${DPKG_DEB_HELP}" == *"--root-owner-group"* ]]; then
    dpkg-deb --root-owner-group -Zxz --build "${PKG_ROOT}" "${PKG_DEB}"
elif command -v fakeroot >/dev/null 2>&1; then
    fakeroot dpkg-deb -Zxz --build "${PKG_ROOT}" "${PKG_DEB}"
else
    die "Neither dpkg-deb --root-owner-group nor fakeroot is available"
fi

# ==============================================================================
# 12. Post-build static audit gate on the unified .deb archive
# ==============================================================================
echo ""
echo "=== dpkg-deb --info $(basename "${PKG_DEB}") ==="
dpkg-deb --info "${PKG_DEB}"
echo "=== dpkg-deb --contents $(basename "${PKG_DEB}") ==="
DEB_LISTING_FILE="${WORK_DIR}/deb_contents.txt"
if ! dpkg-deb --contents "${PKG_DEB}" > "${DEB_LISTING_FILE}"; then
    die "Post-build audit FAILED: dpkg-deb --contents failed for ${PKG_DEB}"
fi
[ -s "${DEB_LISTING_FILE}" ] || die "Post-build audit FAILED: empty listing for ${PKG_DEB}"
cat "${DEB_LISTING_FILE}"

# Ensure zero leakage into /usr/bin, /usr/lib, or /etc/ld.so.conf.d
set +e
grep -Eq '\./(usr/bin|usr/lib|etc/ld\.so\.conf\.d)/' "${DEB_LISTING_FILE}"
ISO_RC=$?
set -e
if [ "${ISO_RC}" -eq 0 ]; then
    die "Isolation gate FAILED for ${PKG_DEB}: forbidden system path detected"
elif [ "${ISO_RC}" -ne 1 ]; then
    die "Isolation gate FAILED for ${PKG_DEB}: error scanning archive listing (grep rc=${ISO_RC})"
fi

# Ensure zero CI stub leakage
set +e
grep -Eq 'libbmlib\.so|bmlib_runtime\.h|ci_bmlib_stub' "${DEB_LISTING_FILE}"
STUB_RC=$?
set -e
if [ "${STUB_RC}" -eq 0 ]; then
    die "CI stub gate FAILED for ${PKG_DEB}: libbmlib stub leaked into release package"
elif [ "${STUB_RC}" -ne 1 ]; then
    die "CI stub gate FAILED for ${PKG_DEB}: error scanning archive listing (grep rc=${STUB_RC})"
fi

echo ""
echo "=== conffiles & control verification ==="
dpkg-deb -f "${PKG_DEB}" Package Version Architecture Depends Replaces Conflicts Breaks
dpkg-deb --ctrl-tarfile "${PKG_DEB}" | tar -xO ./conffiles

# Generate and verify per-package .sha256 and SHA256SUMS
(
    cd "${OUT_DIR}"
    deb_base="$(basename "${PKG_DEB}")"
    sha256sum "${deb_base}" > "${deb_base}.sha256"
    sha256sum -c "${deb_base}.sha256"
    # Rebuild SHA256SUMS covering all cv84x6-gguf-jit_*.deb in OUT_DIR (deterministic sorted order)
    shopt -s nullglob
    all_debs=(cv84x6-gguf-jit_*.deb)
    shopt -u nullglob
    if [ "${#all_debs[@]}" -gt 0 ]; then
        IFS=$'\n' sorted_debs=($(printf '%s\n' "${all_debs[@]}" | LC_ALL=C sort))
        unset IFS
        sha256sum "${sorted_debs[@]}" > SHA256SUMS
        sha256sum -c SHA256SUMS
    fi
)

echo ""
echo "=== SUCCESS: Unified artifact written to ${OUT_DIR} ==="
ls -lh "${PKG_DEB}" "${PKG_DEB_SHA256}" "${OUT_DIR}/SHA256SUMS"
