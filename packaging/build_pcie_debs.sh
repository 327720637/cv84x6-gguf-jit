#!/usr/bin/env bash
# Reproducible PCIe (amd64) unified single-.deb builder inside an Ubuntu 16.04
# (glibc 2.23) Docker container for cross-distro compatibility (Ubuntu 16.04-26.04).
#
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
UPSTREAM_ENV="${UPSTREAM_ENV:-${SCRIPT_DIR}/upstream.env}"

# shellcheck disable=SC1090
source "${UPSTREAM_ENV}"

DOCKERFILE="${DOCKERFILE:-${SCRIPT_DIR}/Dockerfile.pcie-ubuntu16}"
BUILDER_IMAGE="${BUILDER_IMAGE:-cv84x6-pcie-builder:ubuntu16}"
REBUILD_IMAGE=0
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/out/deb-pcie}"
WORK_DIR="${WORK_DIR:-}"
KEEP_WORK=0
INSTALL_PREFIX="${INSTALL_PREFIX:-/opt/sophon/cv84x6-gguf-jit}"
MAX_GLIBC="${MAX_GLIBC:-2.23}"
JOBS="${JOBS:-$(nproc)}"

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-}"
WHISPER_CPP_DIR="${WHISPER_CPP_DIR:-}"
SD_CPP_DIR="${SD_CPP_DIR:-}"
OMNI_SRC_DIR="${OMNI_SRC_DIR:-}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Build the portable PCIe amd64 unified single-.deb package (llama + whisper + sd + omni)
inside the Ubuntu 16.04 (glibc 2.23) Docker builder image.

Options:
  --out-dir DIR           Output directory for .deb, .sha256, and SHA256SUMS
                          (default: ${OUT_DIR})
  --work-dir DIR          Persistent workspace for upstream sources & CMake builds
                          (default: temporary directory cleaned up on exit)
  --keep-work             Keep temporary work directory on exit
  --image TAG             Docker builder image tag (default: ${BUILDER_IMAGE})
  --dockerfile PATH       Dockerfile for builder image (default: ${DOCKERFILE})
  --rebuild-image         Force rebuild of the Docker builder image
  --llama-cpp-dir DIR     Optional pre-fetched llama.cpp source tree (read-only)
  --whisper-cpp-dir DIR   Optional pre-fetched whisper.cpp source tree (read-only)
  --sd-cpp-dir DIR        Optional pre-fetched stable-diffusion.cpp source tree (read-only)
  --omni-src-dir DIR      Optional pre-fetched llama.cpp-omni source tree (read-only)
  --prefix DIR            Isolated install prefix (default: ${INSTALL_PREFIX})
  --max-glibc VERSION     Max allowed GLIBC symbol version (default: ${MAX_GLIBC})
  -j, --jobs N            Parallel build jobs (default: ${JOBS})
  -h, --help              Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --out-dir)         OUT_DIR="$2"; shift 2 ;;
        --work-dir)        WORK_DIR="$2"; shift 2 ;;
        --keep-work)       KEEP_WORK=1; shift ;;
        --image)           BUILDER_IMAGE="$2"; shift 2 ;;
        --dockerfile)      DOCKERFILE="$2"; shift 2 ;;
        --rebuild-image)   REBUILD_IMAGE=1; shift ;;
        --llama-cpp-dir)   LLAMA_CPP_DIR="$2"; shift 2 ;;
        --whisper-cpp-dir) WHISPER_CPP_DIR="$2"; shift 2 ;;
        --sd-cpp-dir)      SD_CPP_DIR="$2"; shift 2 ;;
        --omni-src-dir)    OMNI_SRC_DIR="$2"; shift 2 ;;
        --prefix)          INSTALL_PREFIX="$2"; shift 2 ;;
        --max-glibc)       MAX_GLIBC="$2"; shift 2 ;;
        -j|--jobs)         JOBS="$2"; shift 2 ;;
        -h|--help)         usage; exit 0 ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }
command -v docker >/dev/null 2>&1 || die "docker not found in PATH"
command -v git >/dev/null 2>&1    || die "git not found in PATH"
[ -f "${DOCKERFILE}" ] || die "Missing Dockerfile: ${DOCKERFILE}"

OMNI_PATCH="${SCRIPT_DIR}/patches/llama-cpp-omni-fixes.patch"
[ -f "${OMNI_PATCH}" ] || die "Missing omni patch: ${OMNI_PATCH}"

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

CREATED_TMP_WORK=0
if [ -z "${WORK_DIR}" ]; then
    WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cv84x6-pcie-build.XXXXXX")"
    CREATED_TMP_WORK=1
else
    mkdir -p "${WORK_DIR}"
    WORK_DIR="$(cd "${WORK_DIR}" && pwd)"
fi

cleanup() {
    if [ "${CREATED_TMP_WORK}" -eq 1 ] && [ "${KEEP_WORK}" -eq 0 ]; then
        rm -rf "${WORK_DIR}"
    fi
}
trap cleanup EXIT

# 1. Build builder image if absent or requested
if [ "${REBUILD_IMAGE}" -eq 1 ] || ! docker image inspect "${BUILDER_IMAGE}" >/dev/null 2>&1; then
    echo "=== Building PCIe Docker builder image ${BUILDER_IMAGE} from $(basename "${DOCKERFILE}") ==="
    docker build -f "${DOCKERFILE}" -t "${BUILDER_IMAGE}" "${SCRIPT_DIR}"
else
    echo "=== Reusing existing PCIe Docker builder image ${BUILDER_IMAGE} ==="
fi

# 2. Fetch / prepare exact pinned upstream sources on host (read-only mount into container)
SRC_DIR="${WORK_DIR}/src"
BUILD_DIR="${WORK_DIR}/build"
mkdir -p "${SRC_DIR}" "${BUILD_DIR}"

fetch_repo_if_needed() {
    local name="$1"
    local repo_url="$2"
    local commit="$3"
    local init_ggml_sub="$4"
    local dest="${SRC_DIR}/${name}"

    if [ -d "${dest}/.git" ] && [ "$(git -C "${dest}" rev-parse HEAD 2>/dev/null || true)" = "${commit}" ]; then
        echo "  [CACHE] ${name} already at ${commit:0:12}"
        return 0
    fi
    echo "  [FETCH] ${name} @ ${commit:0:12} from ${repo_url}"
    rm -rf "${dest}"
    git init -q "${dest}"
    git -C "${dest}" remote add origin "${repo_url}"
    git -C "${dest}" fetch --depth 1 origin "${commit}"
    git -C "${dest}" checkout -q --detach FETCH_HEAD
    if [ "${init_ggml_sub}" = "1" ]; then
        git -C "${dest}" submodule update --init --depth 1 ggml
    fi
}

if [ -n "${LLAMA_CPP_DIR}" ]; then
    LLAMA_SRC_HOST="$(cd "${LLAMA_CPP_DIR}" && pwd)"
else
    fetch_repo_if_needed "llama.cpp" "${LLAMA_CPP_REPO}" "${LLAMA_CPP_COMMIT}" 0
    LLAMA_SRC_HOST="${SRC_DIR}/llama.cpp"
fi

if [ -n "${WHISPER_CPP_DIR}" ]; then
    WHISPER_SRC_HOST="$(cd "${WHISPER_CPP_DIR}" && pwd)"
else
    fetch_repo_if_needed "whisper.cpp" "${WHISPER_CPP_REPO}" "${WHISPER_CPP_COMMIT}" 0
    WHISPER_SRC_HOST="${SRC_DIR}/whisper.cpp"
fi

if [ -n "${SD_CPP_DIR}" ]; then
    SD_SRC_HOST="$(cd "${SD_CPP_DIR}" && pwd)"
else
    fetch_repo_if_needed "stable-diffusion.cpp" "${SD_CPP_REPO}" "${SD_CPP_COMMIT}" 1
    SD_SRC_HOST="${SRC_DIR}/stable-diffusion.cpp"
fi

# Always materialize a clean patched copy of llama.cpp-omni inside WORK_DIR/src/llama.cpp-omni
OMNI_WORK_SRC="${SRC_DIR}/llama.cpp-omni"
if [ -n "${OMNI_SRC_DIR}" ]; then
    OMNI_IN_ABS="$(cd "${OMNI_SRC_DIR}" && pwd)"
    if [ ! -d "${OMNI_WORK_SRC}" ] || [ ! -f "${OMNI_WORK_SRC}/.patched-ok" ]; then
        echo "  [PREP] Copying clean llama.cpp-omni @ ${OMNI_CPP_COMMIT:0:12} and applying $(basename "${OMNI_PATCH}")"
        rm -rf "${OMNI_WORK_SRC}"
        git clone -q --no-checkout "${OMNI_IN_ABS}" "${OMNI_WORK_SRC}"
        git -C "${OMNI_WORK_SRC}" checkout -q --detach "${OMNI_CPP_COMMIT}"
        git -C "${OMNI_WORK_SRC}" apply "${OMNI_PATCH}"
        touch "${OMNI_WORK_SRC}/.patched-ok"
    else
        echo "  [CACHE] Patched llama.cpp-omni already prepared at ${OMNI_WORK_SRC}"
    fi
else
    if [ ! -f "${OMNI_WORK_SRC}/.patched-ok" ]; then
        fetch_repo_if_needed "llama.cpp-omni" "${OMNI_CPP_REPO}" "${OMNI_CPP_COMMIT}" 0
        git -C "${OMNI_WORK_SRC}" apply "${OMNI_PATCH}"
        touch "${OMNI_WORK_SRC}/.patched-ok"
    else
        echo "  [CACHE] Patched llama.cpp-omni already prepared at ${OMNI_WORK_SRC}"
    fi
fi

# 3. Run full build + static gates + .deb packaging inside Ubuntu 16.04 (glibc 2.23) container
HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

echo "=== Starting PCIe amd64 build inside ${BUILDER_IMAGE} (MAX_GLIBC=${MAX_GLIBC}, JOBS=${JOBS}) ==="
docker run --rm \
    -v "${REPO_ROOT}:/src/repo:ro" \
    -v "${LLAMA_SRC_HOST}:/src/llama.cpp:ro" \
    -v "${WHISPER_SRC_HOST}:/src/whisper.cpp:ro" \
    -v "${SD_SRC_HOST}:/src/stable-diffusion.cpp:ro" \
    -v "${OMNI_WORK_SRC}:/src/llama.cpp-omni:ro" \
    -v "${BUILD_DIR}:/work/build" \
    -v "${OUT_DIR}:/work/out" \
    -e "INSTALL_PREFIX=${INSTALL_PREFIX}" \
    -e "MAX_GLIBC=${MAX_GLIBC}" \
    -e "JOBS=${JOBS}" \
    -e "HOST_UID=${HOST_UID}" \
    -e "HOST_GID=${HOST_GID}" \
    "${BUILDER_IMAGE}" \
    bash -euo pipefail -c '
trap '\''chown -R "${HOST_UID}:${HOST_GID}" /work/build /work/out 2>/dev/null || true'\'' EXIT

echo "=== [1/7] Builder toolchain & glibc info ==="
gcc --version | awk "NR==1"
g++ --version | awk "NR==1"
cmake --version | awk "NR==1"
patchelf --version
ldd --version | awk "NR==1"

OPENSSL_ROOT="${PCIE_OPENSSL_DIR}"
OPENSSL_INC="${OPENSSL_ROOT}/include"
OPENSSL_SSL="${OPENSSL_ROOT}/lib/libssl.so.3"
OPENSSL_CRYPTO="${OPENSSL_ROOT}/lib/libcrypto.so.3"

echo "=== [2/7] Build clean-room 25-symbol amd64 ci_bmlib_stub ==="
bash /src/repo/packaging/ci_bmlib_stub/build_stub.sh \
    --cc gcc \
    --out-dir /work/build/ci-bmlib-stub

echo "=== [3/7] Build llama.cpp (amd64, GGML_NATIVE=OFF, private OpenSSL 3) ==="
cmake -S /src/llama.cpp -B /work/build/llama -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_BACKEND_DL=ON \
    -DGGML_BACKEND_DIR="${INSTALL_PREFIX}/libexec/llama/lib" \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF \
    -DLLAMA_OPENSSL=ON \
    -DOPENSSL_ROOT_DIR="${OPENSSL_ROOT}" \
    -DOPENSSL_INCLUDE_DIR="${OPENSSL_INC}" \
    -DOPENSSL_SSL_LIBRARY="${OPENSSL_SSL}" \
    -DOPENSSL_CRYPTO_LIBRARY="${OPENSSL_CRYPTO}" \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=ON \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_CONNECT=OFF
cmake --build /work/build/llama -j"${JOBS}" --target \
    ggml ggml-base ggml-cpu llama llama-common mtmd \
    llama-cli llama-server llama-bench llama-batched-bench \
    llama-completion llama-embedding llama-mtmd-cli \
    llama-perplexity llama-quantize llama-gguf-split llama-tokenize

echo "=== [4/7] Build whisper.cpp (amd64, GGML_NATIVE=OFF) ==="
# whisper.cpp CMakeLists.txt configures bindings/javascript/package.json inside its source tree;
# mirror into a writable container directory so the mounted host source tree stays read-only.
rm -rf /tmp/whisper-src && cp -a /src/whisper.cpp /tmp/whisper-src
cmake -S /tmp/whisper-src -B /work/build/whisper -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DGGML_BACKEND_DL=ON \
    -DGGML_BACKEND_DIR="${INSTALL_PREFIX}/libexec/whisper/lib" \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF \
    -DWHISPER_BUILD_TESTS=OFF \
    -DWHISPER_BUILD_EXAMPLES=ON \
    -DWHISPER_BUILD_SERVER=ON \
    -DWHISPER_CURL=OFF \
    -DWHISPER_SDL2=OFF
cmake --build /work/build/whisper -j"${JOBS}" --target \
    ggml ggml-base ggml-cpu whisper \
    whisper-cli whisper-server whisper-bench

echo "=== [5/7] Build stable-diffusion.cpp (amd64, GGML_NATIVE=OFF, private OpenSSL 3) ==="
cmake -S /src/stable-diffusion.cpp -B /work/build/sd -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DSD_BUILD_SHARED_GGML_LIB=ON \
    -DSD_BUILD_SHARED_LIBS=OFF \
    -DGGML_BACKEND_DL=ON \
    -DGGML_BACKEND_DIR="${INSTALL_PREFIX}/libexec/sd/lib" \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF \
    -DSD_BUILD_EXAMPLES=ON \
    -DSD_SERVER_BUILD_FRONTEND=OFF \
    -DSD_WEBP=OFF \
    -DSD_WEBM=OFF \
    -DSD_OPENSSL=ON \
    -DOPENSSL_ROOT_DIR="${OPENSSL_ROOT}" \
    -DOPENSSL_INCLUDE_DIR="${OPENSSL_INC}" \
    -DOPENSSL_SSL_LIBRARY="${OPENSSL_SSL}" \
    -DOPENSSL_CRYPTO_LIBRARY="${OPENSSL_CRYPTO}"
cmake --build /work/build/sd -j"${JOBS}" --target \
    ggml ggml-base ggml-cpu sd-cli sd-server

echo "=== [6/7] Build llama.cpp-omni (amd64, GGML_NATIVE=OFF, private OpenSSL 3) ==="
# Ubuntu 16.04 glibc 2.23 <resolv.h> defines enum enumerator res_error, which collides with
# file-local helper res_error() in tools/server/server-omni.cpp after httplib.h includes <resolv.h>.
COMPAT_HDR="/work/build/glibc223_resolv_compat.h"
if [ ! -f "${COMPAT_HDR}" ]; then
    cat > "${COMPAT_HDR}" <<'\''COMPAT_EOF'\''
#ifdef __cplusplus
#include <resolv.h>
#define res_error omni_server_res_error
#endif
COMPAT_EOF
fi
cmake -S /src/llama.cpp-omni -B /work/build/omni -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS="-fpermissive -include ${COMPAT_HDR}" \
    -DBUILD_SHARED_LIBS=ON \
    -DGGML_BACKEND_DL=ON \
    -DGGML_BACKEND_DIR="${INSTALL_PREFIX}/libexec/omni/lib" \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF \
    -DLLAMA_OPENSSL=ON \
    -DOPENSSL_ROOT_DIR="${OPENSSL_ROOT}" \
    -DOPENSSL_INCLUDE_DIR="${OPENSSL_INC}" \
    -DOPENSSL_SSL_LIBRARY="${OPENSSL_SSL}" \
    -DOPENSSL_CRYPTO_LIBRARY="${OPENSSL_CRYPTO}" \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_APP=OFF
cmake --build /work/build/omni -j"${JOBS}" --target \
    ggml ggml-base ggml-cpu llama llama-common mtmd omni
# libomni.so references ggml-cpu threadpool helpers; link libggml-cpu.so into omni executables
# when GGML_BACKEND_DL=ON separates ggml-cpu into its own shared library.
cmake -S /src/llama.cpp-omni -B /work/build/omni \
    -DCMAKE_EXE_LINKER_FLAGS="-L/work/build/omni/bin -Wl,--no-as-needed -lggml-cpu -Wl,--enable-new-dtags"
cmake --build /work/build/omni -j"${JOBS}" --target \
    llama-omni-server llama-omni-cli

echo "=== [7/7] Build CV84X6 plugins (v3, v4, omni) & assemble unified amd64 .deb ==="
# Static-link libstdc++ and libgcc into libggml-cv84x6.so with hidden symbol exclusion
# so external host processes across Ubuntu 16-26 can dlopen() libggml-cv84x6.so without
# GLIBCXX version conflicts.
PLUGIN_LINK_FLAGS="-static-libstdc++ -static-libgcc -Wl,--exclude-libs,libstdc++.a -Wl,--exclude-libs,libgcc.a -Wl,--exclude-libs,libgcc_eh.a"

cmake -S /src/repo -B /work/build/cv84x6-v3 -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCV84X6_BUILD_SIM=OFF \
    -DCV84X6_ENABLE_BMLIB=ON \
    -DCV84X6_BUILD_GGML_BACKEND=ON \
    -DCV84X6_BUILD_TESTS=OFF \
    -DCV84X6_SOPHON_DIR=/work/build/ci-bmlib-stub \
    -DCV84X6_LLAMA_CPP_DIR=/src/llama.cpp \
    -DCV84X6_LLAMA_BUILD_DIR=/work/build/llama \
    -DCMAKE_SHARED_LINKER_FLAGS="${PLUGIN_LINK_FLAGS}"
cmake --build /work/build/cv84x6-v3 -j"${JOBS}" --target ggml-cv84x6

cmake -S /src/repo -B /work/build/cv84x6-v4 -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCV84X6_BUILD_SIM=OFF \
    -DCV84X6_ENABLE_BMLIB=ON \
    -DCV84X6_BUILD_GGML_BACKEND=ON \
    -DCV84X6_BUILD_TESTS=OFF \
    -DCV84X6_SOPHON_DIR=/work/build/ci-bmlib-stub \
    -DCV84X6_GGML_DIR=/src/stable-diffusion.cpp/ggml \
    -DCV84X6_GGML_LIB_DIR=/work/build/sd/bin \
    -DCV84X6_GGML_MAX_NAME=160 \
    -DCMAKE_SHARED_LINKER_FLAGS="${PLUGIN_LINK_FLAGS}"
cmake --build /work/build/cv84x6-v4 -j"${JOBS}" --target ggml-cv84x6

cmake -S /src/repo -B /work/build/cv84x6-omni -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCV84X6_BUILD_SIM=OFF \
    -DCV84X6_ENABLE_BMLIB=ON \
    -DCV84X6_BUILD_GGML_BACKEND=ON \
    -DCV84X6_BUILD_TESTS=OFF \
    -DCV84X6_SOPHON_DIR=/work/build/ci-bmlib-stub \
    -DCV84X6_LLAMA_CPP_DIR=/src/llama.cpp-omni \
    -DCV84X6_LLAMA_BUILD_DIR=/work/build/omni \
    -DCMAKE_SHARED_LINKER_FLAGS="${PLUGIN_LINK_FLAGS}"
cmake --build /work/build/cv84x6-omni -j"${JOBS}" --target ggml-cv84x6

bash /src/repo/packaging/build_debs.sh \
    --arch amd64 \
    --prefix "${INSTALL_PREFIX}" \
    --max-glibc "${MAX_GLIBC}" \
    --bundle-sys-lib-dir "${PCIE_RUNTIME_LIBS_DIR}" \
    --llama-cpp-dir /src/llama.cpp \
    --llama-build-dir /work/build/llama \
    --whisper-cpp-dir /src/whisper.cpp \
    --whisper-build-dir /work/build/whisper \
    --sd-cpp-dir /src/stable-diffusion.cpp \
    --sd-build-dir /work/build/sd \
    --omni-src-dir /src/llama.cpp-omni \
    --omni-build-dir /work/build/omni \
    --cv84x6-v3-build-dir /work/build/cv84x6-v3 \
    --cv84x6-v4-build-dir /work/build/cv84x6-v4 \
    --cv84x6-omni-build-dir /work/build/cv84x6-omni \
    --out-dir /work/out
'

echo "=== PCIe amd64 unified package build complete ==="
ls -lh "${OUT_DIR}"
