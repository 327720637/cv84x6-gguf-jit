#!/usr/bin/env bash
# Reproducible dual-.deb packager for cv84x6-gguf-jit + unmodified upstream llama.cpp.
#
# Builds two isolated arm64 Debian packages under /opt/sophon/cv84x6-llama-cpp:
#   1. cv84x6-llama-cpp_<VERSION>_<ARCH>.deb
#   2. libggml-cv84x6_<VERSION>_<ARCH>.deb
# Plus SHA256SUMS and comprehensive ELF/RUNPATH/conffile/isolation static gates.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-}"
LLAMA_BUILD_DIR="${LLAMA_BUILD_DIR:-}"
CV84X6_BUILD_DIR="${CV84X6_BUILD_DIR:-}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/out/deb}"
DEB_ARCH="${DEB_ARCH:-arm64}"
INSTALL_PREFIX="${INSTALL_PREFIX:-/opt/sophon/cv84x6-llama-cpp}"
LLAMA_CACHE_DIR="${LLAMA_CACHE_DIR:-/data/llama-data}"
LIBSOPHON_LIB_DIR="${LIBSOPHON_LIB_DIR:-/opt/sophon/libsophon-current/lib}"
DEB_MAINTAINER="${DEB_MAINTAINER:-cv84x6-gguf-jit Maintainers <zetao.zhang@sophgo.com>}"
DEB_HOMEPAGE="${DEB_HOMEPAGE:-https://github.com/zfsopv/cv84x6-gguf-jit}"
UPSTREAM_LLAMA_TAG="${UPSTREAM_LLAMA_TAG:-}"
UPSTREAM_LLAMA_COMMIT="${UPSTREAM_LLAMA_COMMIT:-}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Build cv84x6-llama-cpp and libggml-cv84x6 Debian packages using repo VERSION.

Required inputs (via flags or environment variables):
  --llama-cpp-dir DIR      Upstream unmodified llama.cpp source tree (env: LLAMA_CPP_DIR)
  --llama-build-dir DIR    Cross-compiled arm64 llama.cpp build dir containing bin/ (env: LLAMA_BUILD_DIR)
  --cv84x6-build-dir DIR   Cross-compiled arm64 cv84x6-gguf-jit build dir containing libggml-cv84x6.so
                           (env: CV84X6_BUILD_DIR)

Optional settings:
  --out-dir DIR            Output directory for .deb and SHA256SUMS (default: ${OUT_DIR})
  --arch ARCH              Debian architecture (default: ${DEB_ARCH})
  --prefix DIR             Isolated install prefix (default: ${INSTALL_PREFIX})
  --cache-dir DIR          Default LLAMA_CACHE directory (default: ${LLAMA_CACHE_DIR})
  --libsophon-lib-dir DIR  Board libsophon lib dir for plugin RUNPATH (default: ${LIBSOPHON_LIB_DIR})
  --maintainer STR         Debian Maintainer field
  -h, --help               Show this help message

Example:
  LLAMA_CPP_DIR=/path/to/llama.cpp \\
  LLAMA_BUILD_DIR=/path/to/llama-build-aarch64 \\
  CV84X6_BUILD_DIR=/path/to/cv84x6-build-aarch64 \\
  OUT_DIR=/path/to/out \\
  bash packaging/build_debs.sh
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --llama-cpp-dir)    LLAMA_CPP_DIR="$2"; shift 2 ;;
        --llama-build-dir)  LLAMA_BUILD_DIR="$2"; shift 2 ;;
        --cv84x6-build-dir) CV84X6_BUILD_DIR="$2"; shift 2 ;;
        --out-dir)          OUT_DIR="$2"; shift 2 ;;
        --arch)             DEB_ARCH="$2"; shift 2 ;;
        --prefix)           INSTALL_PREFIX="$2"; shift 2 ;;
        --cache-dir)        LLAMA_CACHE_DIR="$2"; shift 2 ;;
        --libsophon-lib-dir) LIBSOPHON_LIB_DIR="$2"; shift 2 ;;
        --maintainer)       DEB_MAINTAINER="$2"; shift 2 ;;
        -h|--help)          usage; exit 0 ;;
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

# 2. Validate required inputs and repo compliance files
[ -n "${LLAMA_CPP_DIR}" ]    || die "LLAMA_CPP_DIR is required (pass --llama-cpp-dir or set LLAMA_CPP_DIR)"
[ -n "${LLAMA_BUILD_DIR}" ]  || die "LLAMA_BUILD_DIR is required (pass --llama-build-dir or set LLAMA_BUILD_DIR)"
[ -n "${CV84X6_BUILD_DIR}" ] || die "CV84X6_BUILD_DIR is required (pass --cv84x6-build-dir or set CV84X6_BUILD_DIR)"

[ -f "${LLAMA_CPP_DIR}/LICENSE" ] || die "Upstream llama.cpp LICENSE not found in ${LLAMA_CPP_DIR}"
[ -f "${LLAMA_CPP_DIR}/ggml/include/ggml-backend.h" ] || die "Invalid LLAMA_CPP_DIR: ${LLAMA_CPP_DIR}"
[ -d "${LLAMA_BUILD_DIR}/bin" ] || die "LLAMA_BUILD_DIR/bin not found: ${LLAMA_BUILD_DIR}/bin"
[ -f "${CV84X6_BUILD_DIR}/libggml-cv84x6.so" ] || die "libggml-cv84x6.so not found in ${CV84X6_BUILD_DIR}"
[ -f "${REPO_ROOT}/LICENSE" ] || die "Missing Apache-2.0 LICENSE at ${REPO_ROOT}/LICENSE"
[ -f "${REPO_ROOT}/NOTICE" ]  || die "Missing NOTICE at ${REPO_ROOT}/NOTICE"

[[ "${INSTALL_PREFIX}" == /* ]] || die "INSTALL_PREFIX must be an absolute path: ${INSTALL_PREFIX}"
INSTALL_PREFIX="${INSTALL_PREFIX%/}"
REL_PREFIX="${INSTALL_PREFIX#/}"

# Detect upstream llama.cpp tag/commit if git metadata is available
if [ -z "${UPSTREAM_LLAMA_COMMIT}" ] && command -v git >/dev/null 2>&1 && git -C "${LLAMA_CPP_DIR}" rev-parse --short=8 HEAD >/dev/null 2>&1; then
    UPSTREAM_LLAMA_COMMIT="$(git -C "${LLAMA_CPP_DIR}" rev-parse --short=8 HEAD)"
fi
if [ -z "${UPSTREAM_LLAMA_TAG}" ] && command -v git >/dev/null 2>&1 && git -C "${LLAMA_CPP_DIR}" describe --tags --exact-match HEAD >/dev/null 2>&1; then
    UPSTREAM_LLAMA_TAG="$(git -C "${LLAMA_CPP_DIR}" describe --tags --exact-match HEAD)"
fi
UPSTREAM_LLAMA_TAG="${UPSTREAM_LLAMA_TAG:-v1.2.0}"
UPSTREAM_LLAMA_COMMIT="${UPSTREAM_LLAMA_COMMIT:-7b923e60}"

# Verify expected ELF architecture helper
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

# Required upstream llama-* executables (strictly llama-* prefixed; zero unprefixed names)
REQUIRED_BINS=(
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

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cv84x6-deb-build.XXXXXX")"
trap 'rm -rf "${WORK_DIR}"' EXIT

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

echo "=== Building cv84x6-gguf-jit dual .deb packages (VERSION=${PKG_VERSION}, ARCH=${DEB_ARCH}) ==="
echo "  LLAMA_CPP_DIR    = ${LLAMA_CPP_DIR} (${UPSTREAM_LLAMA_TAG} @ ${UPSTREAM_LLAMA_COMMIT})"
echo "  LLAMA_BUILD_DIR  = ${LLAMA_BUILD_DIR}"
echo "  CV84X6_BUILD_DIR = ${CV84X6_BUILD_DIR}"
echo "  INSTALL_PREFIX   = ${INSTALL_PREFIX}"
echo "  LLAMA_CACHE_DIR  = ${LLAMA_CACHE_DIR}"
echo "  OUT_DIR          = ${OUT_DIR}"

# ==============================================================================
# Package 1: cv84x6-llama-cpp_<VERSION>_<ARCH>.deb
# ==============================================================================
PKG1_NAME="cv84x6-llama-cpp"
PKG1_ROOT="${WORK_DIR}/${PKG1_NAME}_${PKG_VERSION}_${DEB_ARCH}"
PKG1_BIN="${PKG1_ROOT}/${REL_PREFIX}/bin"
PKG1_LIB="${PKG1_ROOT}/${REL_PREFIX}/lib"
PKG1_DOC="${PKG1_ROOT}/usr/share/doc/${PKG1_NAME}"
PKG1_DEB="${OUT_DIR}/${PKG1_NAME}_${PKG_VERSION}_${DEB_ARCH}.deb"

mkdir -p "${PKG1_ROOT}/DEBIAN" \
         "${PKG1_BIN}" \
         "${PKG1_LIB}" \
         "${PKG1_DOC}" \
         "${PKG1_ROOT}/etc/profile.d" \
         "${PKG1_ROOT}/etc/environment.d"

# Copy required llama-* executables
for bin_name in "${REQUIRED_BINS[@]}"; do
    [[ "${bin_name}" == llama-* ]] || die "Refusing non-prefixed executable: ${bin_name}"
    src="${LLAMA_BUILD_DIR}/bin/${bin_name}"
    [ -f "${src}" ] || die "Missing required upstream executable: ${src}"
    install -m 0755 "${src}" "${PKG1_BIN}/${bin_name}"
done

# Copy upstream shared libraries (preserving symlinks; excluding libggml-cv84x6*)
shopt -s nullglob
LIB_PATTERNS=(
    "${LLAMA_BUILD_DIR}/bin/libggml.so"*
    "${LLAMA_BUILD_DIR}/bin/libggml-base.so"*
    "${LLAMA_BUILD_DIR}/bin/libggml-cpu.so"*
    "${LLAMA_BUILD_DIR}/bin/libllama.so"*
    "${LLAMA_BUILD_DIR}/bin/libllama-common.so"*
    "${LLAMA_BUILD_DIR}/bin/libllama-"*"-impl.so"*
    "${LLAMA_BUILD_DIR}/bin/libmtmd.so"*
)
COPIED_LIBS=0
for lib_path in "${LIB_PATTERNS[@]}"; do
    base="$(basename "${lib_path}")"
    case "${base}" in
        libggml-cv84x6*) continue ;;
    esac
    cp -a "${lib_path}" "${PKG1_LIB}/"
    COPIED_LIBS=$((COPIED_LIBS + 1))
done
shopt -u nullglob
[ "${COPIED_LIBS}" -gt 0 ] || die "No upstream shared libraries found in ${LLAMA_BUILD_DIR}/bin"

# Verify mandatory upstream libraries exist
for req_lib in libggml.so libggml-base.so libggml-cpu.so libllama.so libllama-common.so libmtmd.so; do
    [ -e "${PKG1_LIB}/${req_lib}" ] || die "Missing required upstream shared library: ${req_lib}"
done

# Normalize permissions & RUNPATH + enforce ELF/prefix/dependency gates on Package 1
FOUND_SSL=0
FOUND_CRYPTO=0
ALLOWED_SYS_LIBS_RE='^(libc\.so\.6|libm\.so\.6|libstdc\+\+\.so\.6|libgcc_s\.so\.1|libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|ld-linux-aarch64\.so\.1|ld-linux-x86-64\.so\.2|libssl\.so\.3|libcrypto\.so\.3)$'

for bin_file in "${PKG1_BIN}"/*; do
    base="$(basename "${bin_file}")"
    [[ "${base}" == llama-* ]] || die "Forbidden non-llama-* executable in bin/: ${base}"
    [ -f "${bin_file}" ] && [ ! -L "${bin_file}" ] || die "Unexpected non-regular file in bin/: ${base}"
    chmod 0755 "${bin_file}"
    verify_elf_arch "${bin_file}"
    patchelf --set-rpath '$ORIGIN/../lib' "${bin_file}"
    verify_exact_runpath "${bin_file}" '$ORIGIN/../lib'

    while IFS= read -r needed; do
        [ -n "${needed}" ] || continue
        case "${needed}" in
            libbmrt.so*|libgomp.so*) die "Forbidden dependency '${needed}' in ${base}" ;;
            libssl.so.3)             FOUND_SSL=1 ;;
            libcrypto.so.3)          FOUND_CRYPTO=1 ;;
        esac
        if [ ! -e "${PKG1_LIB}/${needed}" ] && ! [[ "${needed}" =~ ${ALLOWED_SYS_LIBS_RE} ]]; then
            die "Unresolved or non-whitelisted NEEDED library '${needed}' in ${base}"
        fi
    done < <(readelf -d "${bin_file}" | sed -nE 's/.*\(NEEDED\).*Shared library: \[([^]]+)\].*/\1/p')
done

for lib_file in "${PKG1_LIB}"/*; do
    base="$(basename "${lib_file}")"
    [ ! -L "${lib_file}" ] || continue
    chmod 0644 "${lib_file}"
    verify_elf_arch "${lib_file}"
    patchelf --set-rpath '$ORIGIN' "${lib_file}"
    verify_exact_runpath "${lib_file}" '$ORIGIN'

    while IFS= read -r needed; do
        [ -n "${needed}" ] || continue
        case "${needed}" in
            libbmrt.so*|libgomp.so*) die "Forbidden dependency '${needed}' in ${base}" ;;
            libssl.so.3)             FOUND_SSL=1 ;;
            libcrypto.so.3)          FOUND_CRYPTO=1 ;;
        esac
        if [ ! -e "${PKG1_LIB}/${needed}" ] && ! [[ "${needed}" =~ ${ALLOWED_SYS_LIBS_RE} ]]; then
            die "Unresolved or non-whitelisted NEEDED library '${needed}' in ${base}"
        fi
    done < <(readelf -d "${lib_file}" | sed -nE 's/.*\(NEEDED\).*Shared library: \[([^]]+)\].*/\1/p')
done

[ "${FOUND_SSL}" -eq 1 ] && [ "${FOUND_CRYPTO}" -eq 1 ] \
    || die "OpenSSL HTTPS gate FAILED: upstream llama.cpp build must be configured with -DLLAMA_OPENSSL=ON (libssl.so.3 & libcrypto.so.3 not linked)"

# Verify GGML_BACKEND_DIR was compiled into libggml.so so libggml-cpu.so is discoverable in lib/
if ! grep -a -q "${INSTALL_PREFIX}/lib" "${PKG1_LIB}/libggml.so"*; then
    die "GGML_BACKEND_DIR gate FAILED: libggml.so does not embed '${INSTALL_PREFIX}/lib' (configure llama.cpp with -DGGML_BACKEND_DIR=${INSTALL_PREFIX}/lib)"
fi

# Upstream docs
install -m 0644 "${LLAMA_CPP_DIR}/LICENSE" "${PKG1_DOC}/LICENSE"
cat > "${PKG1_DOC}/README.upstream" <<EOF
Upstream Project: ggml-org/llama.cpp
Upstream Release: ${UPSTREAM_LLAMA_TAG}
Upstream Commit:  ${UPSTREAM_LLAMA_COMMIT}
Upstream License: MIT (see LICENSE in this directory)
Source Patching:  0 lines modified (unmodified upstream build)

CMake Build Configuration (CV84X6 ${DEB_ARCH}):
  -DCMAKE_BUILD_TYPE=Release
  -DGGML_BACKEND_DL=ON
  -DGGML_BACKEND_DIR=${INSTALL_PREFIX}/lib
  -DGGML_NATIVE=OFF
  -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod
  -DGGML_OPENMP=OFF
  -DLLAMA_OPENSSL=ON

Runtime Isolation:
  Install prefix: ${INSTALL_PREFIX}
  Binaries:       ${INSTALL_PREFIX}/bin (RUNPATH=\$ORIGIN/../lib)
  Shared libs:    ${INSTALL_PREFIX}/lib (RUNPATH=\$ORIGIN)
  Default cache:  LLAMA_CACHE=${LLAMA_CACHE_DIR}
EOF
chmod 0644 "${PKG1_DOC}/README.upstream"

# Global PATH + LLAMA_CACHE drop-in conffiles
cat > "${PKG1_ROOT}/etc/profile.d/cv84x6-llama-cpp.sh" <<EOF
# CV84X6 llama.cpp CLI tools and default GGUF download cache
case ":\${PATH:-}:" in
    *":${INSTALL_PREFIX}/bin:"*) ;;
    *) export PATH="${INSTALL_PREFIX}/bin\${PATH:+:\${PATH}}" ;;
esac
export LLAMA_CACHE="\${LLAMA_CACHE:-${LLAMA_CACHE_DIR}}"
EOF
chmod 0644 "${PKG1_ROOT}/etc/profile.d/cv84x6-llama-cpp.sh"

cat > "${PKG1_ROOT}/etc/environment.d/90-cv84x6-llama-cpp.conf" <<EOF
LLAMA_CACHE=${LLAMA_CACHE_DIR}
EOF
chmod 0644 "${PKG1_ROOT}/etc/environment.d/90-cv84x6-llama-cpp.conf"

cat > "${PKG1_ROOT}/DEBIAN/conffiles" <<EOF
/etc/profile.d/cv84x6-llama-cpp.sh
/etc/environment.d/90-cv84x6-llama-cpp.conf
EOF
chmod 0644 "${PKG1_ROOT}/DEBIAN/conffiles"

# preinst: command-level shadow guard across standard system PATH directories
cat > "${PKG1_ROOT}/DEBIAN/preinst" <<EOF
#!/bin/sh
set -eu

case "\${1:-}" in
    install|upgrade)
        if [ "\${CV84X6_ALLOW_CMD_SHADOW:-0}" = "1" ]; then
            exit 0
        fi
        CONFLICTS=""
        for dir in /usr/bin /usr/local/bin /bin /sbin /usr/sbin; do
            for cmd in ${REQUIRED_BINS[*]}; do
                p="\${dir}/\${cmd}"
                if [ -e "\${p}" ] || [ -L "\${p}" ]; then
                    resolved=""
                    if command -v readlink >/dev/null 2>&1; then
                        resolved="\$(readlink -f "\${p}" 2>/dev/null || true)"
                    fi
                    case "\${resolved}" in
                        ${INSTALL_PREFIX}/bin/*)
                            continue
                            ;;
                    esac
                    CONFLICTS="\${CONFLICTS}  - \${p}\n"
                fi
            done
        done
        if [ -n "\${CONFLICTS}" ]; then
            printf '%s\n' "ERROR: cv84x6-llama-cpp detected conflicting llama-* binaries in system PATH:" >&2
            printf '%b' "\${CONFLICTS}" >&2
            printf '%s\n' "Please remove or uninstall the conflicting files/packages above before installing cv84x6-llama-cpp." >&2
            printf '%s\n' "To bypass this command-shadow guard explicitly, rerun with CV84X6_ALLOW_CMD_SHADOW=1." >&2
            exit 1
        fi
        ;;
esac
exit 0
EOF
chmod 0755 "${PKG1_ROOT}/DEBIAN/preinst"

# postinst: ensure LLAMA_CACHE_DIR exists and is writable by non-root users (e.g. linaro)
cat > "${PKG1_ROOT}/DEBIAN/postinst" <<EOF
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
chmod 0755 "${PKG1_ROOT}/DEBIAN/postinst"

# postrm: NEVER rm -rf LLAMA_CACHE_DIR on purge; remove only if empty
cat > "${PKG1_ROOT}/DEBIAN/postrm" <<EOF
#!/bin/sh
set -eu

case "\${1:-}" in
    purge)
        rmdir "${LLAMA_CACHE_DIR}" 2>/dev/null || true
        ;;
esac
exit 0
EOF
chmod 0755 "${PKG1_ROOT}/DEBIAN/postrm"

PKG1_SIZE_KB="$(du -sk "${PKG1_ROOT}" | awk '{print $1}')"
cat > "${PKG1_ROOT}/DEBIAN/control" <<EOF
Package: ${PKG1_NAME}
Version: ${PKG_VERSION}
Architecture: ${DEB_ARCH}
Maintainer: ${DEB_MAINTAINER}
Section: utils
Priority: optional
Homepage: ${DEB_HOMEPAGE}
Installed-Size: ${PKG1_SIZE_KB}
Depends: libc6 (>= 2.34), libstdc++6 (>= 11), libgcc-s1 (>= 3.0), libssl3 (>= 3.0.0)
Conflicts: llama.cpp, llama-cpp, llama.cpp-tools, llama-cpp-tools, llama.cpp-examples, llama-cpp-server, libllama0, libllama-dev, libggml0, libggml-dev, libggml-cpu, sophon-llama-cpp
Breaks: llama.cpp, llama-cpp, llama.cpp-tools, llama-cpp-tools, llama.cpp-examples, llama-cpp-server, libllama0, libggml0, libggml-cpu, sophon-llama-cpp
Description: Unmodified upstream llama.cpp ${DEB_ARCH} runtime for Sophgo CV84X6
 Prebuilt ${DEB_ARCH} CLI tools and private shared libraries of unmodified upstream
 ggml-org/llama.cpp (${UPSTREAM_LLAMA_TAG}, commit ${UPSTREAM_LLAMA_COMMIT}), built with
 GGML_BACKEND_DL=ON, ARMv8.2-A+FP16+DotProd, and OpenSSL HTTPS support.
 Installed in isolation under ${INSTALL_PREFIX} with private \$ORIGIN RUNPATH
 and default model cache ${LLAMA_CACHE_DIR}.
EOF
chmod 0644 "${PKG1_ROOT}/DEBIAN/control"

# ==============================================================================
# Package 2: libggml-cv84x6_<VERSION>_<ARCH>.deb
# ==============================================================================
PKG2_NAME="libggml-cv84x6"
PKG2_ROOT="${WORK_DIR}/${PKG2_NAME}_${PKG_VERSION}_${DEB_ARCH}"
PKG2_LIB="${PKG2_ROOT}/${REL_PREFIX}/lib"
PKG2_DOC="${PKG2_ROOT}/usr/share/doc/${PKG2_NAME}"
PKG2_DEB="${OUT_DIR}/${PKG2_NAME}_${PKG_VERSION}_${DEB_ARCH}.deb"
PLUGIN_PATH="${INSTALL_PREFIX}/lib/libggml-cv84x6.so"

mkdir -p "${PKG2_ROOT}/DEBIAN" \
         "${PKG2_LIB}" \
         "${PKG2_DOC}" \
         "${PKG2_ROOT}/etc/profile.d" \
         "${PKG2_ROOT}/etc/environment.d"

install -m 0644 "${CV84X6_BUILD_DIR}/libggml-cv84x6.so" "${PKG2_LIB}/libggml-cv84x6.so"
verify_elf_arch "${PKG2_LIB}/libggml-cv84x6.so"

EXPECTED_PLUGIN_RUNPATH="\$ORIGIN:${LIBSOPHON_LIB_DIR}"
patchelf --set-rpath "${EXPECTED_PLUGIN_RUNPATH}" "${PKG2_LIB}/libggml-cv84x6.so"
verify_exact_runpath "${PKG2_LIB}/libggml-cv84x6.so" "${EXPECTED_PLUGIN_RUNPATH}"

# Strict readelf -d gate on libggml-cv84x6.so:
# Must link libggml-base.so.1 and libbmlib.so.0; 0 libbmrt.so, 0 libgomp.so, only whitelisted system libs.
PLUGIN_HAS_GGML_BASE=0
PLUGIN_HAS_BMLIB=0
ALLOWED_PLUGIN_LIBS_RE='^(libggml-base\.so\.1|libbmlib\.so\.0|libc\.so\.6|libm\.so\.6|libstdc\+\+\.so\.6|libgcc_s\.so\.1|libpthread\.so\.0|libdl\.so\.2|ld-linux-aarch64\.so\.1)$'

while IFS= read -r needed; do
    [ -n "${needed}" ] || continue
    case "${needed}" in
        libggml-base.so.1) PLUGIN_HAS_GGML_BASE=1 ;;
        libbmlib.so.0)     PLUGIN_HAS_BMLIB=1 ;;
        libbmrt.so*|libgomp.so*)
            die "Forbidden dependency '${needed}' in libggml-cv84x6.so"
            ;;
    esac
    [[ "${needed}" =~ ${ALLOWED_PLUGIN_LIBS_RE} ]] \
        || die "Non-whitelisted NEEDED library '${needed}' in libggml-cv84x6.so"
done < <(readelf -d "${PKG2_LIB}/libggml-cv84x6.so" | sed -nE 's/.*\(NEEDED\).*Shared library: \[([^]]+)\].*/\1/p')

[ "${PLUGIN_HAS_GGML_BASE}" -eq 1 ] || die "libggml-cv84x6.so missing required NEEDED libggml-base.so.1"
[ "${PLUGIN_HAS_BMLIB}" -eq 1 ]     || die "libggml-cv84x6.so missing required NEEDED libbmlib.so.0"

# Apache-2.0 LICENSE and NOTICE compliance docs
install -m 0644 "${REPO_ROOT}/LICENSE" "${PKG2_DOC}/LICENSE"
install -m 0644 "${REPO_ROOT}/NOTICE"  "${PKG2_DOC}/NOTICE"

# Global GGML_BACKEND_PATH drop-in conffiles (login shells + systemd user/service sessions)
cat > "${PKG2_ROOT}/etc/profile.d/cv84x6-gguf-jit.sh" <<EOF
# CV84X6 llama.cpp NPU backend plugin (libggml-cv84x6)
export GGML_BACKEND_PATH="${PLUGIN_PATH}"
EOF
chmod 0644 "${PKG2_ROOT}/etc/profile.d/cv84x6-gguf-jit.sh"

cat > "${PKG2_ROOT}/etc/environment.d/90-cv84x6-gguf-jit.conf" <<EOF
GGML_BACKEND_PATH=${PLUGIN_PATH}
EOF
chmod 0644 "${PKG2_ROOT}/etc/environment.d/90-cv84x6-gguf-jit.conf"

cat > "${PKG2_ROOT}/DEBIAN/conffiles" <<EOF
/etc/profile.d/cv84x6-gguf-jit.sh
/etc/environment.d/90-cv84x6-gguf-jit.conf
EOF
chmod 0644 "${PKG2_ROOT}/DEBIAN/conffiles"

PKG2_SIZE_KB="$(du -sk "${PKG2_ROOT}" | awk '{print $1}')"
cat > "${PKG2_ROOT}/DEBIAN/control" <<EOF
Package: ${PKG2_NAME}
Version: ${PKG_VERSION}
Architecture: ${DEB_ARCH}
Maintainer: ${DEB_MAINTAINER}
Section: libs
Priority: optional
Homepage: ${DEB_HOMEPAGE}
Installed-Size: ${PKG2_SIZE_KB}
Depends: ${PKG1_NAME} (>= ${PKG_VERSION}), sophon-soc-libsophon, libc6 (>= 2.34), libstdc++6 (>= 11)
Conflicts: llama.cpp, llama-cpp, libggml0, sophon-llama-cpp
Breaks: llama.cpp, llama-cpp, libggml0, sophon-llama-cpp
Description: Native Sophgo CV84X6 4-Core NPU GGML backend plugin for llama.cpp
 Out-of-tree GGML Backend API v3 dynamic plugin (libggml-cv84x6.so) that
 JIT-compiles unmodified GGUF models directly to CV84X6 TIU/GDMA hardware
 descriptors via bare libbmlib (zero tpu-mlir, zero libbmrt, zero libgomp).
 Configures GGML_BACKEND_PATH globally for zero-env llama.cpp execution.
EOF
chmod 0644 "${PKG2_ROOT}/DEBIAN/control"

# ==============================================================================
# Build both .deb archives with root:root ownership & xz compression
# ==============================================================================
build_deb() {
    local stage_dir="$1"
    local out_deb="$2"
    if dpkg-deb --help 2>&1 | grep -q -- '--root-owner-group'; then
        dpkg-deb --root-owner-group -Zxz --build "${stage_dir}" "${out_deb}"
    elif command -v fakeroot >/dev/null 2>&1; then
        fakeroot dpkg-deb -Zxz --build "${stage_dir}" "${out_deb}"
    else
        die "Neither dpkg-deb --root-owner-group nor fakeroot is available"
    fi
}

build_deb "${PKG1_ROOT}" "${PKG1_DEB}"
build_deb "${PKG2_ROOT}" "${PKG2_DEB}"

# ==============================================================================
# Post-build static audit gate on both .deb archives
# ==============================================================================
audit_deb() {
    local deb="$1"
    local contents
    echo ""
    echo "=== dpkg-deb --info $(basename "${deb}") ==="
    dpkg-deb --info "${deb}"
    echo "=== dpkg-deb --contents $(basename "${deb}") ==="
    contents="$(dpkg-deb --contents "${deb}")"
    printf '%s\n' "${contents}"

    # Ensure zero leakage into /usr/bin, /usr/lib, or /etc/ld.so.conf.d
    if printf '%s\n' "${contents}" | grep -Eq '\./(usr/bin|usr/lib|etc/ld\.so\.conf\.d)/'; then
        die "Isolation gate FAILED for ${deb}: forbidden system path detected"
    fi
}

audit_deb "${PKG1_DEB}"
audit_deb "${PKG2_DEB}"

# Verify conffiles embedded in both debs
echo ""
echo "=== conffiles verification ==="
echo "--- ${PKG1_NAME} ---"
dpkg-deb -f "${PKG1_DEB}" Package Version Architecture Depends Conflicts Breaks
dpkg-deb --ctrl-tarfile "${PKG1_DEB}" | tar -xO ./conffiles
echo "--- ${PKG2_NAME} ---"
dpkg-deb -f "${PKG2_DEB}" Package Version Architecture Depends Conflicts Breaks
dpkg-deb --ctrl-tarfile "${PKG2_DEB}" | tar -xO ./conffiles

# Generate and verify SHA256SUMS
(
    cd "${OUT_DIR}"
    sha256sum "$(basename "${PKG1_DEB}")" "$(basename "${PKG2_DEB}")" > SHA256SUMS
    sha256sum -c SHA256SUMS
)

echo ""
echo "=== SUCCESS: Artifacts written to ${OUT_DIR} ==="
ls -lh "${PKG1_DEB}" "${PKG2_DEB}" "${OUT_DIR}/SHA256SUMS"
