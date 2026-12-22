#!/usr/bin/env bash
# Reproducible unified single-.deb packager for cv84x6-gguf-jit.
#
# SPDX-License-Identifier: Apache-2.0
#
# Builds a single isolated arm64 Debian package under /opt/sophon/cv84x6-gguf-jit:
#   cv84x6-gguf-jit_<VERSION>_<ARCH>.deb
# bundling unmodified upstream release builds of:
#   - ggml-org/llama.cpp            (11 llama-* binaries + private libs + ABI v3 libggml-cv84x6.so)
#   - ggml-org/whisper.cpp          (3 whisper-* binaries + private libs + ABI v3 libggml-cv84x6.so)
#   - leejet/stable-diffusion.cpp   (2 sd-* binaries + private libs + ABI v4 libggml-cv84x6.so)
# plus SHA256SUMS and comprehensive ELF/RUNPATH/OpenSSL/GGML_BACKEND_DIR/isolation static gates.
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
CV84X6_V3_BUILD_DIR="${CV84X6_V3_BUILD_DIR:-${CV84X6_BUILD_DIR:-}}"
CV84X6_V4_BUILD_DIR="${CV84X6_V4_BUILD_DIR:-}"
CV84X6_WHISPER_BUILD_DIR="${CV84X6_WHISPER_BUILD_DIR:-}"

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/out/deb}"
DEB_ARCH="${DEB_ARCH:-arm64}"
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

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Build the unified cv84x6-gguf-jit_<VERSION>_<ARCH>.deb package and SHA256SUMS.

Required inputs (via flags or environment variables):
  --llama-cpp-dir DIR          Unmodified upstream llama.cpp source tree (env: LLAMA_CPP_DIR)
  --llama-build-dir DIR        Cross-compiled llama.cpp build dir containing bin/ (env: LLAMA_BUILD_DIR)
  --whisper-cpp-dir DIR        Unmodified upstream whisper.cpp source tree (env: WHISPER_CPP_DIR)
  --whisper-build-dir DIR      Cross-compiled whisper.cpp build dir containing bin/ (env: WHISPER_BUILD_DIR)
  --sd-cpp-dir DIR             Unmodified upstream stable-diffusion.cpp source tree (env: SD_CPP_DIR)
  --sd-build-dir DIR           Cross-compiled stable-diffusion.cpp build dir containing bin/ (env: SD_BUILD_DIR)
  --cv84x6-v3-build-dir DIR    Cross-compiled ABI v3 build dir with libggml-cv84x6.so
                               (env: CV84X6_V3_BUILD_DIR; alias: --cv84x6-build-dir / CV84X6_BUILD_DIR)
  --cv84x6-v4-build-dir DIR    Cross-compiled ABI v4 build dir with libggml-cv84x6.so
                               (env: CV84X6_V4_BUILD_DIR)

Optional settings:
  --cv84x6-whisper-build-dir DIR  Optional dedicated ABI v3 plugin build dir for whisper.cpp
                                  (if omitted, libexec/whisper/lib/libggml-cv84x6.so symlinks
                                   to ../../llama/lib/libggml-cv84x6.so)
  --upstream-env PATH             Path to upstream.env manifest (default: ${UPSTREAM_ENV})
  --out-dir DIR                   Output directory for .deb and SHA256SUMS (default: ${OUT_DIR})
  --arch ARCH                     Debian architecture (default: ${DEB_ARCH})
  --prefix DIR                    Isolated install prefix (default: ${INSTALL_PREFIX})
  --cache-dir DIR                 Default LLAMA_CACHE directory (default: ${LLAMA_CACHE_DIR})
  --libsophon-lib-dir DIR         Board libsophon lib dir for plugin RUNPATH (default: ${LIBSOPHON_LIB_DIR})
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
        --cv84x6-v3-build-dir|--cv84x6-build-dir)
                                    CV84X6_V3_BUILD_DIR="$2"; shift 2 ;;
        --cv84x6-v4-build-dir)      CV84X6_V4_BUILD_DIR="$2"; shift 2 ;;
        --cv84x6-whisper-build-dir) CV84X6_WHISPER_BUILD_DIR="$2"; shift 2 ;;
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

# 1. Read and validate single source of truth VERSION
VERSION_FILE="${REPO_ROOT}/VERSION"
[ -f "${VERSION_FILE}" ] || die "Missing VERSION file at ${VERSION_FILE}"
PKG_VERSION="$(tr -d '[:space:]' < "${VERSION_FILE}")"
[[ "${PKG_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.+-]+)?$ ]] \
    || die "Invalid VERSION '${PKG_VERSION}' in ${VERSION_FILE}"

# 2. Validate required inputs and compliance files
[ -n "${LLAMA_CPP_DIR}" ]       || die "LLAMA_CPP_DIR is required (--llama-cpp-dir)"
[ -n "${LLAMA_BUILD_DIR}" ]     || die "LLAMA_BUILD_DIR is required (--llama-build-dir)"
[ -n "${WHISPER_CPP_DIR}" ]     || die "WHISPER_CPP_DIR is required (--whisper-cpp-dir)"
[ -n "${WHISPER_BUILD_DIR}" ]   || die "WHISPER_BUILD_DIR is required (--whisper-build-dir)"
[ -n "${SD_CPP_DIR}" ]          || die "SD_CPP_DIR is required (--sd-cpp-dir)"
[ -n "${SD_BUILD_DIR}" ]        || die "SD_BUILD_DIR is required (--sd-build-dir)"
[ -n "${CV84X6_V3_BUILD_DIR}" ] || die "CV84X6_V3_BUILD_DIR is required (--cv84x6-v3-build-dir)"
[ -n "${CV84X6_V4_BUILD_DIR}" ] || die "CV84X6_V4_BUILD_DIR is required (--cv84x6-v4-build-dir)"

[ -f "${LLAMA_CPP_DIR}/LICENSE" ]   || die "Upstream llama.cpp LICENSE not found in ${LLAMA_CPP_DIR}"
[ -f "${LLAMA_CPP_DIR}/ggml/include/ggml-backend.h" ] || die "Invalid LLAMA_CPP_DIR: ${LLAMA_CPP_DIR}"
[ -d "${LLAMA_BUILD_DIR}/bin" ]     || die "LLAMA_BUILD_DIR/bin not found: ${LLAMA_BUILD_DIR}/bin"

[ -f "${WHISPER_CPP_DIR}/LICENSE" ] || die "Upstream whisper.cpp LICENSE not found in ${WHISPER_CPP_DIR}"
[ -f "${WHISPER_CPP_DIR}/ggml/include/ggml-backend.h" ] || die "Invalid WHISPER_CPP_DIR: ${WHISPER_CPP_DIR}"
[ -d "${WHISPER_BUILD_DIR}/bin" ]   || die "WHISPER_BUILD_DIR/bin not found: ${WHISPER_BUILD_DIR}/bin"

[ -f "${SD_CPP_DIR}/LICENSE" ]      || die "Upstream stable-diffusion.cpp LICENSE not found in ${SD_CPP_DIR}"
[ -f "${SD_CPP_DIR}/ggml/include/ggml-backend.h" ] || die "Invalid SD_CPP_DIR (init ggml submodule): ${SD_CPP_DIR}"
[ -d "${SD_BUILD_DIR}/bin" ]        || die "SD_BUILD_DIR/bin not found: ${SD_BUILD_DIR}/bin"

[ -f "${CV84X6_V3_BUILD_DIR}/libggml-cv84x6.so" ] || die "ABI v3 libggml-cv84x6.so not found in ${CV84X6_V3_BUILD_DIR}"
[ -f "${CV84X6_V4_BUILD_DIR}/libggml-cv84x6.so" ] || die "ABI v4 libggml-cv84x6.so not found in ${CV84X6_V4_BUILD_DIR}"
if [ -n "${CV84X6_WHISPER_BUILD_DIR}" ]; then
    [ -f "${CV84X6_WHISPER_BUILD_DIR}/libggml-cv84x6.so" ] \
        || die "Whisper libggml-cv84x6.so not found in ${CV84X6_WHISPER_BUILD_DIR}"
fi

[ -f "${REPO_ROOT}/LICENSE" ] || die "Missing Apache-2.0 LICENSE at ${REPO_ROOT}/LICENSE"
[ -f "${REPO_ROOT}/NOTICE" ]  || die "Missing NOTICE at ${REPO_ROOT}/NOTICE"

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

ALLOWED_SYS_LIBS_RE='^(libc\.so\.6|libm\.so\.6|libstdc\+\+\.so\.6|libgcc_s\.so\.1|libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|ld-linux-aarch64\.so\.1|ld-linux-x86-64\.so\.2|libssl\.so\.3|libcrypto\.so\.3)$'
ALLOWED_PLUGIN_LIBS_RE='^(libggml-base\.so\.1|libbmlib\.so\.0|libc\.so\.6|libm\.so\.6|libstdc\+\+\.so\.6|libgcc_s\.so\.1|libpthread\.so\.0|libdl\.so\.2|ld-linux-aarch64\.so\.1)$'

verify_plugin_so() {
    local plugin_file="$1"
    local expected_runpath="$2"
    verify_elf_arch "${plugin_file}"
    patchelf --set-rpath "${expected_runpath}" "${plugin_file}"
    verify_exact_runpath "${plugin_file}" "${expected_runpath}"

    local has_ggml_base=0 has_bmlib=0 needed
    while IFS= read -r needed; do
        [ -n "${needed}" ] || continue
        case "${needed}" in
            libggml-base.so.1) has_ggml_base=1 ;;
            libbmlib.so.0)     has_bmlib=1 ;;
            libbmrt.so*|libgomp.so*)
                die "Forbidden dependency '${needed}' in ${plugin_file}"
                ;;
        esac
        [[ "${needed}" =~ ${ALLOWED_PLUGIN_LIBS_RE} ]] \
            || die "Non-whitelisted NEEDED library '${needed}' in ${plugin_file}"
    done < <(readelf -d "${plugin_file}" | sed -nE 's/.*\(NEEDED\).*Shared library: \[([^]]+)\].*/\1/p')

    [ "${has_ggml_base}" -eq 1 ] || die "${plugin_file} missing required NEEDED libggml-base.so.1"
    [ "${has_bmlib}" -eq 1 ]     || die "${plugin_file} missing required NEEDED libbmlib.so.0"
}

# Exact 16 prefixed commands exposed in ${INSTALL_PREFIX}/bin (zero unprefixed names)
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
ALL_BINS=("${LLAMA_BINS[@]}" "${WHISPER_BINS[@]}" "${SD_BINS[@]}")

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cv84x6-deb-build.XXXXXX")"
trap 'rm -rf "${WORK_DIR}"' EXIT

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

PKG_NAME="cv84x6-gguf-jit"
PKG_ROOT="${WORK_DIR}/${PKG_NAME}_${PKG_VERSION}_${DEB_ARCH}"
PKG_DEB="${OUT_DIR}/${PKG_NAME}_${PKG_VERSION}_${DEB_ARCH}.deb"

PKG_BIN="${PKG_ROOT}/${REL_PREFIX}/bin"
LLAMA_STAGE_BIN="${PKG_ROOT}/${REL_PREFIX}/libexec/llama/bin"
LLAMA_STAGE_LIB="${PKG_ROOT}/${REL_PREFIX}/libexec/llama/lib"
WHISPER_STAGE_BIN="${PKG_ROOT}/${REL_PREFIX}/libexec/whisper/bin"
WHISPER_STAGE_LIB="${PKG_ROOT}/${REL_PREFIX}/libexec/whisper/lib"
SD_STAGE_BIN="${PKG_ROOT}/${REL_PREFIX}/libexec/sd/bin"
SD_STAGE_LIB="${PKG_ROOT}/${REL_PREFIX}/libexec/sd/lib"
PKG_DOC="${PKG_ROOT}/usr/share/doc/${PKG_NAME}"

V3_PLUGIN_INSTALLED="${INSTALL_PREFIX}/libexec/llama/lib/libggml-cv84x6.so"
WHISPER_PLUGIN_INSTALLED="${INSTALL_PREFIX}/libexec/whisper/lib/libggml-cv84x6.so"
V4_PLUGIN_INSTALLED="${INSTALL_PREFIX}/libexec/sd/lib/libggml-cv84x6.so"
EXPECTED_PLUGIN_RUNPATH="\$ORIGIN:${LIBSOPHON_LIB_DIR}"

echo "=== Building unified ${PKG_NAME} .deb package (VERSION=${PKG_VERSION}, ARCH=${DEB_ARCH}) ==="
echo "  LLAMA_CPP_DIR       = ${LLAMA_CPP_DIR} (${UPSTREAM_LLAMA_TAG} @ ${UPSTREAM_LLAMA_COMMIT:0:12})"
echo "  WHISPER_CPP_DIR     = ${WHISPER_CPP_DIR} (${UPSTREAM_WHISPER_TAG} @ ${UPSTREAM_WHISPER_COMMIT:0:12})"
echo "  SD_CPP_DIR          = ${SD_CPP_DIR} (${UPSTREAM_SD_TAG} @ ${UPSTREAM_SD_COMMIT:0:12})"
echo "  CV84X6_V3_BUILD_DIR = ${CV84X6_V3_BUILD_DIR}"
echo "  CV84X6_V4_BUILD_DIR = ${CV84X6_V4_BUILD_DIR}"
echo "  INSTALL_PREFIX      = ${INSTALL_PREFIX}"
echo "  LLAMA_CACHE_DIR     = ${LLAMA_CACHE_DIR}"
echo "  OUT_DIR             = ${OUT_DIR}"

mkdir -p "${PKG_ROOT}/DEBIAN" \
         "${PKG_BIN}" \
         "${LLAMA_STAGE_BIN}" "${LLAMA_STAGE_LIB}" \
         "${WHISPER_STAGE_BIN}" "${WHISPER_STAGE_LIB}" \
         "${SD_STAGE_BIN}" "${SD_STAGE_LIB}" \
         "${PKG_DOC}" \
         "${PKG_ROOT}/etc/profile.d" \
         "${PKG_ROOT}/etc/environment.d"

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
                libbmrt.so*|libgomp.so*) die "Forbidden dependency '${needed}' in ${suite_name}/${base}" ;;
                libssl.so.3)             found_ssl=1 ;;
                libcrypto.so.3)          found_crypto=1 ;;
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
                libbmrt.so*|libgomp.so*) die "Forbidden dependency '${needed}' in ${suite_name}/${base}" ;;
                libssl.so.3)             found_ssl=1 ;;
                libcrypto.so.3)          found_crypto=1 ;;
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
        die "GGML_BACKEND_DIR gate FAILED for ${suite_name}: libggml.so does not embed '${expected_backend_dir}'"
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
verify_plugin_so "${LLAMA_STAGE_LIB}/libggml-cv84x6.so" "${EXPECTED_PLUGIN_RUNPATH}"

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
    verify_plugin_so "${WHISPER_STAGE_LIB}/libggml-cv84x6.so" "${EXPECTED_PLUGIN_RUNPATH}"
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
verify_plugin_so "${SD_STAGE_LIB}/libggml-cv84x6.so" "${EXPECTED_PLUGIN_RUNPATH}"

# ==============================================================================
# 4. Generate 16 minimal POSIX exec routing wrappers in ${INSTALL_PREFIX}/bin/
# ==============================================================================
write_wrapper() {
    local cmd="$1"
    local suite="$2"
    local target_plugin="$3"
    local other_plugin="$4"
    local out_path="${PKG_BIN}/${cmd}"

    cat > "${out_path}" <<EOF
#!/bin/sh
if [ -z "\${GGML_BACKEND_PATH:-}" ] || [ "\${GGML_BACKEND_PATH}" = "${other_plugin}" ]; then
    export GGML_BACKEND_PATH="${target_plugin}"
fi
exec "${INSTALL_PREFIX}/libexec/${suite}/bin/${cmd}" "\$@"
EOF
    chmod 0755 "${out_path}"
}

for cmd in "${LLAMA_BINS[@]}"; do
    write_wrapper "${cmd}" "llama" "${V3_PLUGIN_INSTALLED}" "${V4_PLUGIN_INSTALLED}"
done
for cmd in "${WHISPER_BINS[@]}"; do
    write_wrapper "${cmd}" "whisper" "${WHISPER_WRAPPER_PLUGIN}" "${V4_PLUGIN_INSTALLED}"
done
for cmd in "${SD_BINS[@]}"; do
    write_wrapper "${cmd}" "sd" "${V4_PLUGIN_INSTALLED}" "${V3_PLUGIN_INSTALLED}"
done

# Verify bin/ contains strictly the exact 16 prefixed commands
BIN_COUNT="$(find "${PKG_BIN}" -mindepth 1 -maxdepth 1 | wc -l | tr -d '[:space:]')"
[ "${BIN_COUNT}" -eq 16 ] || die "Expected exactly 16 commands in ${PKG_BIN}, found ${BIN_COUNT}"

# ==============================================================================
# 5. Open-source compliance docs (/usr/share/doc/cv84x6-gguf-jit/)
# ==============================================================================
install -m 0644 "${REPO_ROOT}/LICENSE"        "${PKG_DOC}/LICENSE"
install -m 0644 "${REPO_ROOT}/NOTICE"         "${PKG_DOC}/NOTICE"
install -m 0644 "${LLAMA_CPP_DIR}/LICENSE"    "${PKG_DOC}/LICENSE.llama-cpp"
install -m 0644 "${WHISPER_CPP_DIR}/LICENSE"  "${PKG_DOC}/LICENSE.whisper-cpp"
install -m 0644 "${SD_CPP_DIR}/LICENSE"       "${PKG_DOC}/LICENSE.stable-diffusion-cpp"

cat > "${PKG_DOC}/README.upstream" <<EOF
Package: ${PKG_NAME} (${PKG_VERSION}, ${DEB_ARCH})
Plugin License: Apache-2.0 (see LICENSE and NOTICE in this directory)

Bundled Unmodified Upstream Frontends (0 lines modified):

1. ggml-org/llama.cpp
   Repository: ${LLAMA_CPP_REPO:-https://github.com/ggml-org/llama.cpp.git}
   Release:    ${UPSTREAM_LLAMA_TAG}
   Commit:     ${UPSTREAM_LLAMA_COMMIT}
   License:    MIT (see LICENSE.llama-cpp)
   CMake:      -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON
               -DGGML_BACKEND_DIR=${INSTALL_PREFIX}/libexec/llama/lib
               -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod
               -DGGML_OPENMP=OFF -DLLAMA_OPENSSL=ON
   Plugin ABI: GGML Backend API v3 (GGML_MAX_NAME=64)

2. ggml-org/whisper.cpp
   Repository: ${WHISPER_CPP_REPO:-https://github.com/ggml-org/whisper.cpp.git}
   Release:    ${UPSTREAM_WHISPER_TAG}
   Commit:     ${UPSTREAM_WHISPER_COMMIT}
   License:    MIT (see LICENSE.whisper-cpp)
   CMake:      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON
               -DGGML_BACKEND_DIR=${INSTALL_PREFIX}/libexec/whisper/lib
               -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod
               -DGGML_OPENMP=OFF -DWHISPER_CURL=OFF -DWHISPER_SDL2=OFF
   Plugin ABI: GGML Backend API v3 (GGML_MAX_NAME=64)

3. leejet/stable-diffusion.cpp
   Repository: ${SD_CPP_REPO:-https://github.com/leejet/stable-diffusion.cpp.git}
   Release:    ${UPSTREAM_SD_TAG}
   Commit:     ${UPSTREAM_SD_COMMIT}
   License:    MIT (see LICENSE.stable-diffusion-cpp)
   CMake:      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
               -DSD_BUILD_SHARED_GGML_LIB=ON -DSD_BUILD_SHARED_LIBS=OFF
               -DGGML_BACKEND_DL=ON -DGGML_BACKEND_DIR=${INSTALL_PREFIX}/libexec/sd/lib
               -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod
               -DGGML_OPENMP=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DSD_OPENSSL=ON
   Plugin ABI: GGML Backend API v4 (GGML_MAX_NAME=160)

Runtime Isolation:
  Install prefix: ${INSTALL_PREFIX}
  PATH entry:     ${INSTALL_PREFIX}/bin (16 prefixed POSIX exec routing wrappers)
  Suites:         ${INSTALL_PREFIX}/libexec/{llama,whisper,sd}/{bin,lib}
  Default cache:  LLAMA_CACHE=${LLAMA_CACHE_DIR}
  Default plugin: GGML_BACKEND_PATH=${V3_PLUGIN_INSTALLED}
EOF
chmod 0644 "${PKG_DOC}/README.upstream"

# ==============================================================================
# 6. Global PATH + LLAMA_CACHE + GGML_BACKEND_PATH conffiles
# ==============================================================================
cat > "${PKG_ROOT}/etc/profile.d/cv84x6-gguf-jit.sh" <<EOF
# CV84X6 unified GGUF JIT runtime (llama.cpp + whisper.cpp + stable-diffusion.cpp)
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
# 7. Maintainer scripts (preinst shadow guard, postinst cache dir, data-safe postrm)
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
            printf '%s\n' "ERROR: ${PKG_NAME} detected conflicting llama-*/whisper-*/sd-* binaries in system PATH:" >&2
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
# 8. DEBIAN/control (APT mutual exclusion + smooth legacy dual-deb replacement)
# ==============================================================================
APT_MUTEX_LIST="cv84x6-llama-cpp, libggml-cv84x6, llama.cpp, llama-cpp, llama.cpp-tools, llama-cpp-tools, llama.cpp-examples, llama-cpp-server, libllama0, libllama-dev, libggml0, libggml-dev, libggml-cpu, sophon-llama-cpp, whisper.cpp, whisper-cpp, whisper.cpp-tools, whisper-cpp-tools, libwhisper0, libwhisper-dev, sophon-whisper-cpp, stable-diffusion.cpp, stable-diffusion-cpp, sd-cpp, sophon-sd-cpp"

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
Depends: sophon-soc-libsophon, libc6 (>= 2.34), libstdc++6 (>= 11), libgcc-s1 (>= 3.0), libssl3 (>= 3.0.0)
Replaces: cv84x6-llama-cpp, libggml-cv84x6
Conflicts: ${APT_MUTEX_LIST}
Breaks: ${APT_MUTEX_LIST}
Description: Unified Sophgo CV84X6 4-Core NPU GGUF JIT suite (llama/whisper/sd)
 Single self-contained ${DEB_ARCH} package bundling unmodified upstream releases
 of ggml-org/llama.cpp (${UPSTREAM_LLAMA_TAG}), ggml-org/whisper.cpp (${UPSTREAM_WHISPER_TAG}),
 and leejet/stable-diffusion.cpp (${UPSTREAM_SD_TAG}) together with dual-ABI
 (GGML Backend API v3 and v4) native CV84X6 NPU JIT backend plugins
 (libggml-cv84x6.so, bare libbmlib, zero tpu-mlir/libbmrt/libgomp).
 Installed in isolation under ${INSTALL_PREFIX} with automatic per-suite ABI
 routing wrappers, APT mutual exclusion, and data-preserving purge lifecycle.
EOF
chmod 0644 "${PKG_ROOT}/DEBIAN/control"

# ==============================================================================
# 9. Build unified .deb archive with root:root ownership & xz compression
# ==============================================================================
if dpkg-deb --help 2>&1 | grep -q -- '--root-owner-group'; then
    dpkg-deb --root-owner-group -Zxz --build "${PKG_ROOT}" "${PKG_DEB}"
elif command -v fakeroot >/dev/null 2>&1; then
    fakeroot dpkg-deb -Zxz --build "${PKG_ROOT}" "${PKG_DEB}"
else
    die "Neither dpkg-deb --root-owner-group nor fakeroot is available"
fi

# ==============================================================================
# 10. Post-build static audit gate on the unified .deb archive
# ==============================================================================
echo ""
echo "=== dpkg-deb --info $(basename "${PKG_DEB}") ==="
dpkg-deb --info "${PKG_DEB}"
echo "=== dpkg-deb --contents $(basename "${PKG_DEB}") ==="
DEB_CONTENTS="$(dpkg-deb --contents "${PKG_DEB}")"
printf '%s\n' "${DEB_CONTENTS}"

# Ensure zero leakage into /usr/bin, /usr/lib, or /etc/ld.so.conf.d
if printf '%s\n' "${DEB_CONTENTS}" | grep -Eq '\./(usr/bin|usr/lib|etc/ld\.so\.conf\.d)/'; then
    die "Isolation gate FAILED for ${PKG_DEB}: forbidden system path detected"
fi

# Ensure zero CI stub leakage
if printf '%s\n' "${DEB_CONTENTS}" | grep -Eq 'libbmlib\.so|bmlib_runtime\.h|ci_bmlib_stub'; then
    die "CI stub gate FAILED for ${PKG_DEB}: libbmlib stub leaked into release package"
fi

echo ""
echo "=== conffiles & control verification ==="
dpkg-deb -f "${PKG_DEB}" Package Version Architecture Depends Replaces Conflicts Breaks
dpkg-deb --ctrl-tarfile "${PKG_DEB}" | tar -xO ./conffiles

# Generate and verify SHA256SUMS (unified single .deb only)
(
    cd "${OUT_DIR}"
    sha256sum "$(basename "${PKG_DEB}")" > SHA256SUMS
    sha256sum -c SHA256SUMS
)

echo ""
echo "=== SUCCESS: Unified artifact written to ${OUT_DIR} ==="
ls -lh "${PKG_DEB}" "${OUT_DIR}/SHA256SUMS"
