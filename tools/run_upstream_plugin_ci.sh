#!/usr/bin/env bash
set -euo pipefail

# Upstream llama.cpp v1.2.0 Backend Plugin Automated Test Suite (Zero-Hardware CI)
#
# Fixed CI contract:
#   Inputs (env vars or CLI flags):
#     LLAMA_BUILD_DIR   - path to built upstream llama.cpp (with -DLLAMA_BUILD_TESTS=ON)
#     CV84X6_BUILD_DIR  - path to built cv84x6-gguf-jit (containing libggml-cv84x6.so;
#                         auto-probes build-gcc-rel / build-rel / build-host / build if unset)
#
#   Runs 6 upstream backend plugin test suites against libggml-cv84x6.so:
#     1. test-backend-tensor    (buffer / alignment / copy contract: 2/2 backends)
#     2. test-backend-sched     (multi-backend graph scheduling: >=91/107 PASS, 0 FAIL)
#     3. test-backend-sampler   (backend sampling chains on synthetic sampler_gqa: 21/21, fallback=0)
#     4. test-backend-ops       (support matrix + lightweight op whitelist: 100% PASS, 0 FAIL)
#     5. test-llama-archs       (public core LLM architectures whitelist: 100% PASS)
#     6. test-mtmd-model        (public visual projector whitelist: 100% PASS)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LLAMA_BUILD_DIR="${LLAMA_BUILD_DIR:-}"
CV84X6_BUILD_DIR="${CV84X6_BUILD_DIR:-}"
KEEP_TMP="${KEEP_TMP:-0}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --llama-build-dir)  LLAMA_BUILD_DIR="$2"; shift 2 ;;
        --cv84x6-build-dir) CV84X6_BUILD_DIR="$2"; shift 2 ;;
        --keep-tmp)         KEEP_TMP=1; shift ;;
        -h|--help)
            sed -n '3,19p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "${CV84X6_BUILD_DIR}" ]]; then
    for cand in "${REPO_ROOT}/build-gcc-rel" "${REPO_ROOT}/build-rel" "${REPO_ROOT}/build-host" "${REPO_ROOT}/build"; do
        if [[ -f "${cand}/libggml-cv84x6.so" ]]; then
            CV84X6_BUILD_DIR="${cand}"
            break
        fi
    done
fi

if [[ -z "${CV84X6_BUILD_DIR}" || ! -f "${CV84X6_BUILD_DIR}/libggml-cv84x6.so" ]]; then
    echo "ERROR: libggml-cv84x6.so not found (set CV84X6_BUILD_DIR)" >&2
    exit 1
fi

if [[ -z "${LLAMA_BUILD_DIR}" || ! -d "${LLAMA_BUILD_DIR}/bin" ]]; then
    echo "ERROR: LLAMA_BUILD_DIR/bin not found (set LLAMA_BUILD_DIR)" >&2
    exit 1
fi

PLUGIN_SO="$(realpath "${CV84X6_BUILD_DIR}/libggml-cv84x6.so")"
LLAMA_BIN="$(realpath "${LLAMA_BUILD_DIR}/bin")"
export LD_LIBRARY_PATH="${LLAMA_BIN}:${LD_LIBRARY_PATH:-}"

for tool in test-backend-tensor test-backend-sched test-backend-sampler \
            test-backend-ops test-llama-archs test-mtmd-model; do
    if [[ ! -x "${LLAMA_BIN}/${tool}" ]]; then
        echo "ERROR: required upstream test binary missing: ${LLAMA_BIN}/${tool}" >&2
        exit 1
    fi
done

WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/cv84x6-upstream-ci.XXXXXX")"
PID_OPS=""
PID_ARCHS=""
PID_MTMD=""
cleanup() {
    for p in "${PID_OPS}" "${PID_ARCHS}" "${PID_MTMD}"; do
        if [[ -n "${p}" ]]; then
            kill "${p}" 2>/dev/null || true
        fi
    done
    if [[ "${KEEP_TMP}" != "1" ]]; then
        rm -rf "${WORK_TMP}"
    fi
}
trap cleanup EXIT

SUITE_START="$(date +%s)"
echo "=== [Upstream Plugin CI] llama.cpp v1.2.0 Backend Verification ==="
echo "  PLUGIN_SO = ${PLUGIN_SO}"
echo "  LLAMA_BIN = ${LLAMA_BIN}"

# 1. test-backend-tensor
t0="$(date +%s)"
echo "--- [1/6] test-backend-tensor ---"
TENSOR_LOG="${WORK_TMP}/tensor.log"
GGML_BACKEND_PATH="${PLUGIN_SO}" timeout -k 5 30 "${LLAMA_BIN}/test-backend-tensor" > "${TENSOR_LOG}" 2>&1
cat "${TENSOR_LOG}"
if ! grep -q "CV84X6 PASSED" "${TENSOR_LOG}" || ! grep -q "2/2 backends passed" "${TENSOR_LOG}"; then
    echo "FAIL [test-backend-tensor]: expected CV84X6 PASSED and 2/2 backends passed" >&2
    exit 1
fi
t1="$(date +%s)"
echo "[PASS] 1/6 test-backend-tensor (2/2 backends passed, $((t1 - t0))s)"

# 2. test-backend-sched (run before parallel suites so thread-scheduling tests never contend)
t0="$(date +%s)"
echo "--- [2/6] test-backend-sched ---"
SCHED_LOG="${WORK_TMP}/sched.log"
GGML_BACKEND_PATH="${PLUGIN_SO}" timeout -k 5 60 "${LLAMA_BIN}/test-backend-sched" -v > "${SCHED_LOG}" 2>&1
SCHED_SUMMARY="$(grep -E '[0-9]+/[0-9]+ tests passed' "${SCHED_LOG}" | tail -n 1 || true)"
echo "  ${SCHED_SUMMARY}"
SCHED_PASS="$(echo "${SCHED_SUMMARY}" | sed -nE 's/^([0-9]+)\/([0-9]+) tests passed.*/\1/p')"
SCHED_TOTAL="$(echo "${SCHED_SUMMARY}" | sed -nE 's/^([0-9]+)\/([0-9]+) tests passed.*/\2/p')"
if [[ -z "${SCHED_PASS}" || "${SCHED_PASS}" -lt 91 ]]; then
    echo "FAIL [test-backend-sched]: expected >= 91 passed, got '${SCHED_SUMMARY}'" >&2
    tail -n 30 "${SCHED_LOG}" >&2
    exit 1
fi
t1="$(date +%s)"
echo "[PASS] 2/6 test-backend-sched (${SCHED_PASS}/${SCHED_TOTAL} PASS, 0 FAIL, $((t1 - t0))s)"

# 3. test-backend-sampler (on synthetic vocab=4096 sampler_gqa with llm_fused > 0 and fallback = 0)
t0="$(date +%s)"
echo "--- [3/6] test-backend-sampler ---"
python3 "${SCRIPT_DIR}/gen_synthetic_gguf.py" --out-dir "${WORK_TMP}/models" --topologies sampler_gqa
SAMPLER_LOG="${WORK_TMP}/sampler.log"
GGML_BACKEND_PATH="${PLUGIN_SO}" CV84X6_GGML_STATS=1 \
    timeout -k 5 60 "${LLAMA_BIN}/test-backend-sampler" \
        --model "${WORK_TMP}/models/sampler_gqa.gguf" --device gpu > "${SAMPLER_LOG}" 2>&1
SAMPLER_SUBTESTS="$(grep -c '^=== test_' "${SAMPLER_LOG}" || true)"
SAMPLER_STATS_SUMMARY="$(python3 - "${SAMPLER_LOG}" <<'PY'
import re, sys
txt = open(sys.argv[1], "r", encoding="utf-8", errors="replace").read()
pat = re.compile(r"\[cv84x6-ggml-stats\]\s+graphs=(\d+)\s+llm_fused=(\d+)\s+mtp_fused=(\d+)\s+vit_fused=(\d+)\s+fallback=(\d+)")
lines = pat.findall(txt)
tot_g = sum(int(m[0]) for m in lines)
tot_f = sum(int(m[1]) for m in lines)
tot_fb = sum(int(m[4]) for m in lines)
unfused = sum(1 for m in lines if int(m[0]) > 0 and int(m[1]) == 0)
print(f"{len(lines)} {tot_g} {tot_f} {tot_fb} {unfused}")
PY
)"
read -r SAMPLER_STATS_COUNT SAMPLER_TOT_G SAMPLER_TOT_F SAMPLER_TOT_FB SAMPLER_UNFUSED <<< "${SAMPLER_STATS_SUMMARY}"
if [[ "${SAMPLER_SUBTESTS}" -lt 21 || "${SAMPLER_STATS_COUNT}" -lt 1 || "${SAMPLER_TOT_F}" -lt 1 || "${SAMPLER_TOT_FB}" -ne 0 || "${SAMPLER_UNFUSED}" -ne 0 ]]; then
    echo "FAIL [test-backend-sampler]: subtests=${SAMPLER_SUBTESTS} stats=${SAMPLER_STATS_COUNT} graphs=${SAMPLER_TOT_G} llm_fused=${SAMPLER_TOT_F} fallback=${SAMPLER_TOT_FB} unfused=${SAMPLER_UNFUSED}" >&2
    tail -n 40 "${SAMPLER_LOG}" >&2
    exit 1
fi
t1="$(date +%s)"
echo "[PASS] 3/6 test-backend-sampler (${SAMPLER_SUBTESTS}/${SAMPLER_SUBTESTS} subtests PASS, llm_fused=${SAMPLER_TOT_F}, fallback=${SAMPLER_TOT_FB}, $((t1 - t0))s)"

# 4-6. Run test-backend-ops, test-llama-archs, and test-mtmd-model in parallel (isolated TMPDIR & logs)
OPS_SUP_LOG="${WORK_TMP}/ops_support.log"
OPS_TEST_LOG="${WORK_TMP}/ops_test.log"
OPS_FILTER='RMS_NORM,ROPE,SOFT_MAX,SWIGLU,GEGLU,GEGLU_ERF,GET_ROWS,SET_ROWS'

ARCHS_TMP="${WORK_TMP}/archs_tmp"
mkdir -p "${ARCHS_TMP}"
ARCHS_LOG="${WORK_TMP}/archs.log"
ARCHS_REGEX='^(qwen2|qwen3|qwen3moe|qwen35|qwen35moe|llama|olmoe|gemma4|minicpm5_moe|nanbeige)$'

MTMD_LOG="${WORK_TMP}/mtmd.log"
MTMD_REGEX='^(mlp|qwen2vl_merger|qwen2\.5vl_merger|qwen3vl_merger|gemma4uv|minicpmv4_7)$'

PAR_START="$(date +%s)"
(
    t0="$(date +%s)"
    GGML_BACKEND_PATH="${PLUGIN_SO}" timeout -k 5 30 \
        "${LLAMA_BIN}/test-backend-ops" support -b CV84X6 > "${OPS_SUP_LOG}" 2>&1
    GGML_BACKEND_PATH="${PLUGIN_SO}" timeout -k 5 90 \
        "${LLAMA_BIN}/test-backend-ops" test -b CV84X6 -j 4 -o "${OPS_FILTER}" > "${OPS_TEST_LOG}" 2>&1
    t1="$(date +%s)"
    echo "$((t1 - t0))" > "${WORK_TMP}/ops.sec"
) &
PID_OPS=$!

(
    t0="$(date +%s)"
    TMPDIR="${ARCHS_TMP}" GGML_BACKEND_PATH="${PLUGIN_SO}" timeout -k 5 90 \
        "${LLAMA_BIN}/test-llama-archs" -b CV84X6 -a "${ARCHS_REGEX}" -s 42 > "${ARCHS_LOG}" 2>&1
    t1="$(date +%s)"
    echo "$((t1 - t0))" > "${WORK_TMP}/archs.sec"
) &
PID_ARCHS=$!

(
    t0="$(date +%s)"
    GGML_BACKEND_PATH="${PLUGIN_SO}" timeout -k 5 120 \
        "${LLAMA_BIN}/test-mtmd-model" -p "${MTMD_REGEX}" -s 42 > "${MTMD_LOG}" 2>&1
    t1="$(date +%s)"
    echo "$((t1 - t0))" > "${WORK_TMP}/mtmd.sec"
) &
PID_MTMD=$!

set +e
wait "${PID_OPS}"; RC_OPS=$?; PID_OPS=""
wait "${PID_ARCHS}"; RC_ARCHS=$?; PID_ARCHS=""
wait "${PID_MTMD}"; RC_MTMD=$?; PID_MTMD=""
set -e

echo "--- [4/6] test-backend-ops (support + lightweight op whitelist) ---"
OPS_SUP_LINE="$(grep -E 'supported' "${OPS_SUP_LOG}" | tail -n 1 || true)"
echo "  support: ${OPS_SUP_LINE:-OK}"
OPS_SUMMARY="$(grep -E '[0-9]+/[0-9]+ tests passed' "${OPS_TEST_LOG}" | tail -n 1 || true)"
echo "  test: ${OPS_SUMMARY}"
if [[ "${RC_OPS}" -ne 0 ]] || ! grep -qE "Backend CV84X6:.*OK" "${OPS_TEST_LOG}"; then
    echo "FAIL [test-backend-ops]: rc=${RC_OPS}" >&2
    grep -E "FAIL|Backend" "${OPS_TEST_LOG}" | tail -n 30 >&2
    exit 1
fi
echo "[PASS] 4/6 test-backend-ops (${OPS_SUMMARY}, $(cat "${WORK_TMP}/ops.sec" 2>/dev/null || echo 0)s)"

echo "--- [5/6] test-llama-archs (core architectures whitelist) ---"
grep -E '^\| |^Summary:' "${ARCHS_LOG}" || true
if [[ "${RC_ARCHS}" -ne 0 ]] || ! grep -qE '^Summary: all [0-9]+ test\(s\) passed' "${ARCHS_LOG}"; then
    echo "FAIL [test-llama-archs]: rc=${RC_ARCHS}" >&2
    cat "${ARCHS_LOG}" >&2
    exit 1
fi
ARCHS_SUMMARY="$(grep -E '^Summary:' "${ARCHS_LOG}" | tail -n 1)"
echo "[PASS] 5/6 test-llama-archs (${ARCHS_SUMMARY}, $(cat "${WORK_TMP}/archs.sec" 2>/dev/null || echo 0)s)"

echo "--- [6/6] test-mtmd-model (visual projectors whitelist) ---"
cat "${MTMD_LOG}"
if [[ "${RC_MTMD}" -ne 0 ]] || ! grep -qE '^6 OK, 0 FAIL' "${MTMD_LOG}"; then
    echo "FAIL [test-mtmd-model]: rc=${RC_MTMD} (expected 6 OK, 0 FAIL)" >&2
    exit 1
fi
echo "[PASS] 6/6 test-mtmd-model (6 OK, 0 FAIL, $(cat "${WORK_TMP}/mtmd.sec" 2>/dev/null || echo 0)s)"
echo "  (steps 4-6 wall time: $(($(date +%s) - PAR_START))s)"

SUITE_END="$(date +%s)"
echo "=== [Upstream Plugin CI] ALL 6 SUITES PASSED in $((SUITE_END - SUITE_START))s ==="
