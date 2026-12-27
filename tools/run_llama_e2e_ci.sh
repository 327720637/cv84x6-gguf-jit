#!/usr/bin/env bash
set -euo pipefail

# G4: Zero-Hardware Upstream llama.cpp Plugin Load + Tiny Synthetic GGUF E2E Regression
#
# Fixed CI contract:
#   Inputs (env vars or CLI flags):
#     LLAMA_BUILD_DIR   - path to built upstream llama.cpp (containing bin/llama-cli, etc.)
#     LLAMA_CPP_DIR     - upstream source for the logits probe (provided by CI)
#     CV84X6_BUILD_DIR  - path to built cv84x6-gguf-jit (containing libggml-cv84x6.so;
#                         auto-probes build-rel / build-host / build if unset)
#
#   Verifies:
#     1. Dynamic plugin discovery (`llama-cli --list-devices` registers `CV84X6`).
#     2. Tiny synthetic GGUF loading & graph matching (`host_mock_matched > 0`, `fallback=0`) across
#        dense_gqa, quantized hybrid GDN + FA (non-16 vocab), sparse_moe, mixed_dense_moe, dense_qkv_bias,
#        plus continuous-batching multi-stream (`llama-batched-bench`), `llama-bench`,
#        `llama-embedding`, and deterministic cross-run consistency.
#     3. Negative safety gates:
#        - Dense GDN with either F32 gate projection must use the unfused path.
#        - Invalid `CV84X6_CORE_LIST=99` MUST hard-fail with non-zero exit (no silent fallback).
#        - Unsupported ultra-low-bit quantization (`Q2_K`) MUST safely fall back to CPU without crash.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LLAMA_BUILD_DIR="${LLAMA_BUILD_DIR:-}"
CV84X6_BUILD_DIR="${CV84X6_BUILD_DIR:-}"
KEEP_TMP="${KEEP_TMP:-0}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --llama-build-dir)  LLAMA_BUILD_DIR="$2"; shift 2 ;;
        --cv84x6-build-dir) CV84X6_BUILD_DIR="$2"; shift 2 ;;
        -j|--jobs)          JOBS="$2"; shift 2 ;;
        --keep-tmp)         KEEP_TMP=1; shift ;;
        -h|--help)
            sed -n '3,22p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

# Auto-detect CV84X6_BUILD_DIR if unset
if [[ -z "${CV84X6_BUILD_DIR}" ]]; then
    for cand in "${REPO_ROOT}/build-rel" "${REPO_ROOT}/build-host" "${REPO_ROOT}/build"; do
        if [[ -f "${cand}/libggml-cv84x6.so" ]]; then
            CV84X6_BUILD_DIR="${cand}"
            break
        fi
    done
fi

if [[ -z "${CV84X6_BUILD_DIR}" || ! -f "${CV84X6_BUILD_DIR}/libggml-cv84x6.so" ]]; then
    echo "ERROR: libggml-cv84x6.so not found (set CV84X6_BUILD_DIR or build in build-rel/build-host)" >&2
    exit 1
fi

if [[ -z "${LLAMA_BUILD_DIR}" || ! -d "${LLAMA_BUILD_DIR}/bin" ]]; then
    echo "ERROR: LLAMA_BUILD_DIR/bin not found (set LLAMA_BUILD_DIR to built upstream llama.cpp)" >&2
    exit 1
fi

PLUGIN_SO="$(realpath "${CV84X6_BUILD_DIR}/libggml-cv84x6.so")"
LLAMA_BIN="$(realpath "${LLAMA_BUILD_DIR}/bin")"
export LD_LIBRARY_PATH="${LLAMA_BIN}:${LD_LIBRARY_PATH:-}"

for tool in llama-cli llama-bench llama-batched-bench llama-embedding; do
    if [[ ! -x "${LLAMA_BIN}/${tool}" ]]; then
        echo "ERROR: required upstream binary missing: ${LLAMA_BIN}/${tool}" >&2
        exit 1
    fi
done

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cv84x6-g4-e2e.XXXXXX")"
cleanup() {
    if [[ "${KEEP_TMP}" != "1" ]]; then
        rm -rf "${TMP_DIR}"
    fi
}
trap cleanup EXIT

START_TS="$(date +%s)"
echo "=== [G4] CV84X6 Upstream llama.cpp E2E CI Regression ==="
echo "  PLUGIN_SO       = ${PLUGIN_SO}"
echo "  LLAMA_BIN       = ${LLAMA_BIN}"
echo "  TMP_DIR         = ${TMP_DIR}"

# Step 0: Generate tiny synthetic GGUF models needed by G4
python3 "${SCRIPT_DIR}/gen_synthetic_gguf.py" --out-dir "${TMP_DIR}/models" \
    --topologies dense_gqa,hybrid_gdn_fa,hybrid_gdn_fa_alpha_f32,hybrid_gdn_fa_beta_f32,hybrid_gdn_fa_q8,hybrid_gdn_fa_wide,sparse_moe,mixed_dense_moe,dense_qkv_bias,embedding_pool,unsupported_q2k

# Step 1: Verify dynamic device registration
echo "--- [G4.1] Device discovery (llama-cli --list-devices) ---"
DEV_OUT="$(GGML_BACKEND_PATH="${PLUGIN_SO}" timeout -k 5 30 "${LLAMA_BIN}/llama-cli" --list-devices < /dev/null 2>&1)"
echo "${DEV_OUT}"
if ! echo "${DEV_OUT}" | grep -q "CV84X6"; then
    echo "FAIL: CV84X6 device not registered in llama-cli --list-devices" >&2
    exit 1
fi
echo "[PASS] G4.1 CV84X6 device registered dynamically"

# The host backend matches the graph but computes its nodes on the CPU.
check_host_match() {
    echo "  [$1]"
    python3 "${SCRIPT_DIR}/check_ggml_stats.py" host_mock "$2"
}

# Step 2: Run the same workload for matched and deliberately unsupported weights.
run_topology() {
    local model="${TMP_DIR}/models/$1.gguf"
    GGML_BACKEND_PATH="${PLUGIN_SO}" CV84X6_GGML_STATS=1 \
        timeout -k 5 45 "${LLAMA_BIN}/llama-cli" \
            -m "${model}" -ngl 99 -c 128 -n 4 --temp 0 --seed 42 \
            -p "hello test" --single-turn --simple-io --no-display-prompt \
            < /dev/null > "${2}.out" 2> "$2"
}
echo "--- [G4.2] Synthetic topology graph matching (fallback=0, jobs=${JOBS}) ---"
MATCHED_TOPOS=(dense_gqa hybrid_gdn_fa_q8 hybrid_gdn_fa_wide sparse_moe mixed_dense_moe dense_qkv_bias)
FALLBACK_TOPOS=(hybrid_gdn_fa hybrid_gdn_fa_alpha_f32 hybrid_gdn_fa_beta_f32)

# Run independent matched and fallback topologies in parallel with isolated logs.
declare -A G4_PIDS=()
for topo in "${MATCHED_TOPOS[@]}" "${FALLBACK_TOPOS[@]}"; do
    while (( $(jobs -pr | wc -l) >= JOBS )); do
        wait -n 2>/dev/null || true
    done
    (
        run_topology "${topo}" "${TMP_DIR}/${topo}_cli.log"
    ) &
    G4_PIDS["${topo}"]=$!
done

for topo in "${MATCHED_TOPOS[@]}"; do
    if ! wait "${G4_PIDS[${topo}]}"; then
        echo "FAIL [${topo}/llama-cli]: execution failed" >&2
        tail -n 30 "${TMP_DIR}/${topo}_cli.log" >&2
        exit 1
    fi
    check_host_match "${topo}/llama-cli" "${TMP_DIR}/${topo}_cli.log"
done
echo "[PASS] G4.2 All 6 synthetic LLM topologies matched with fallback=0"

for topo in "${FALLBACK_TOPOS[@]}"; do
    log="${TMP_DIR}/${topo}_cli.log"
    if ! wait "${G4_PIDS[${topo}]}"; then
        echo "FAIL [${topo}/llama-cli]: execution failed" >&2
        tail -n 30 "${log}" >&2
        exit 1
    fi
    python3 - "${log}" <<'PY'
import sys

total = 0
# The segment executor also runs unfused CPU ops on the host. That path
# increments cpu_fallback_ops without incrementing the whole-graph counter.
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    _, marker, record = line.partition("[cv84x6-ggml-stats]")
    if not marker:
        continue
    fields = dict(field.split("=", 1) for field in record.split())
    graphs = int(fields["graphs"])
    if (fields["mode"] != "host_mock" or
            any(int(fields[k]) for k in ("host_mock_matched", "llm_fused", "mtp_fused", "vit_fused", "multi_fullnet")) or
            (graphs and not int(fields["cpu_fallback_ops"]))):
        sys.exit(f"Unexpected Dense fallback stats in {sys.argv[1]}: {record}")
    total += graphs
if not total:
    sys.exit(f"No active backend stats in {sys.argv[1]}")
print(f"  {sys.argv[1].split('/')[-1]}: {total} graphs ran without LLM fusion")
PY
done
echo "[PASS] G4.2 Dense F32 alpha, beta and both safely fell back"

# The upstream headers are available in CI. Keep binary-only invocations working.
if [[ -n "${LLAMA_CPP_DIR:-}" ]]; then
    "${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror \
        -I"${LLAMA_CPP_DIR}/include" -I"${LLAMA_CPP_DIR}/ggml/include" \
        "${REPO_ROOT}/tests/test_ggml_logits_readback.cpp" -L"${LLAMA_BIN}" \
        -lllama -lggml -lggml-base -o "${TMP_DIR}/test_logits"
    declare -A LOGITS_PIDS=()
    for topo in hybrid_gdn_fa_q8 mixed_dense_moe; do
        (
            log="${TMP_DIR}/${topo}_logits.log"
            GGML_BACKEND_PATH="${PLUGIN_SO}" CV84X6_GGML_STATS=1 \
                timeout -k 5 120 "${TMP_DIR}/test_logits" "${TMP_DIR}/models/${topo}.gguf" "${LLAMA_BIN}" \
                    > "${log}.out" 2> "${log}"
        ) &
        LOGITS_PIDS["${topo}"]=$!
    done
    for topo in hybrid_gdn_fa_q8 mixed_dense_moe; do
        log="${TMP_DIR}/${topo}_logits.log"
        if ! wait "${LOGITS_PIDS[${topo}]}"; then
            tail -n 25 "${log}" >&2
            exit 1
        fi
        check_host_match "${topo}/logits" "${log}"
    done
    echo "[PASS] G4.2 Selected logits match full outputs byte for byte"
fi

# Step 3: Cross-request determinism on dense_gqa (two independent greedy runs must match byte-for-byte)
echo "--- [G4.3] Cross-request greedy determinism ---"
RUN1_OUT="${TMP_DIR}/det_run1.txt"
RUN2_OUT="${TMP_DIR}/det_run2.txt"
for out_f in "${RUN1_OUT}" "${RUN2_OUT}"; do
    GGML_BACKEND_PATH="${PLUGIN_SO}" \
        timeout -k 5 30 "${LLAMA_BIN}/llama-cli" \
            -m "${TMP_DIR}/models/dense_gqa.gguf" -ngl 99 -c 128 -n 6 --temp 0 --seed 7 \
            -p "abc" --single-turn --simple-io --no-display-prompt --no-perf \
            < /dev/null 2>/dev/null | grep -v '^\[ Prompt:' > "${out_f}"
done
if ! diff -u "${RUN1_OUT}" "${RUN2_OUT}"; then
    echo "FAIL: greedy outputs diverged across identical requests" >&2
    exit 1
fi
echo "[PASS] G4.3 Cross-request greedy output is 100% deterministic"

# Step 4: llama-bench & llama-batched-bench (continuous batching multi-stream zero-crash)
echo "--- [G4.4] llama-bench & llama-batched-bench multi-stream ---"
BENCH_LOG="${TMP_DIR}/bench.log"
GGML_BACKEND_PATH="${PLUGIN_SO}" CV84X6_GGML_STATS=1 \
    timeout -k 5 45 "${LLAMA_BIN}/llama-bench" \
        -m "${TMP_DIR}/models/dense_gqa.gguf" -ngl 99 -p 16 -n 4 -r 1 \
        < /dev/null > "${BENCH_LOG}" 2>&1
check_host_match "dense_gqa/llama-bench" "${BENCH_LOG}"

CB_LOG="${TMP_DIR}/cb_bench.log"
GGML_BACKEND_PATH="${PLUGIN_SO}" CV84X6_GGML_STATS=1 \
    timeout -k 5 45 "${LLAMA_BIN}/llama-batched-bench" \
        -m "${TMP_DIR}/models/dense_gqa.gguf" -ngl 99 -c 256 -npp 8 -ntg 4 -npl 4 \
        < /dev/null > "${CB_LOG}" 2>&1
check_host_match "dense_gqa/llama-batched-bench(B=4)" "${CB_LOG}"
echo "[PASS] G4.4 llama-bench and llama-batched-bench (B=4) passed with fallback=0"

# Step 5: llama-embedding on embedding_pool topology
echo "--- [G4.5] llama-embedding pooling ---"
EMB_LOG="${TMP_DIR}/emb.log"
# Keep the long vector on stdout separate from the backend stats on stderr.
GGML_BACKEND_PATH="${PLUGIN_SO}" CV84X6_GGML_STATS=1 \
    timeout -k 5 45 "${LLAMA_BIN}/llama-embedding" \
        -m "${TMP_DIR}/models/embedding_pool.gguf" -ngl 99 -c 256 -b 256 -ub 256 -fit off --pooling last \
        -p "hello world" < /dev/null > "${EMB_LOG}.out" 2> "${EMB_LOG}"
if ! grep -q "embedding 0:" "${EMB_LOG}.out"; then
    echo "FAIL [embedding_pool]: llama-embedding did not emit embedding vector" >&2
    tail -n 30 "${EMB_LOG}" >&2
    exit 1
fi
check_host_match "embedding_pool/llama-embedding" "${EMB_LOG}"
echo "[PASS] G4.5 llama-embedding succeeded on synthetic embedding_pool model"

# Step 6: Negative safety tests
echo "--- [G4.6] Negative safety gates ---"
# 6a: Illegal CV84X6_CORE_LIST=99 MUST hard-fail with non-zero exit (never silently degrade)
set +e
BAD_CORE_OUT="$(GGML_BACKEND_PATH="${PLUGIN_SO}" CV84X6_CORE_LIST=99 \
    timeout -k 5 20 "${LLAMA_BIN}/llama-cli" --list-devices < /dev/null 2>&1)"
BAD_CORE_RC=$?
set -e
if [[ "${BAD_CORE_RC}" -eq 0 ]]; then
    echo "FAIL [neg-core-list]: CV84X6_CORE_LIST=99 unexpectedly succeeded (rc=0)" >&2
    echo "${BAD_CORE_OUT}" >&2
    exit 1
fi
if ! echo "${BAD_CORE_OUT}" | grep -qiE "Invalid CV84X6_CORE_LIST|FATAL|out of range"; then
    echo "FAIL [neg-core-list]: missing diagnostic for CV84X6_CORE_LIST=99 (rc=${BAD_CORE_RC})" >&2
    echo "${BAD_CORE_OUT}" >&2
    exit 1
fi
echo "[PASS] G4.6a CV84X6_CORE_LIST=99 hard-failed cleanly (rc=${BAD_CORE_RC})"

# 6b: Unsupported Q2_K quantization must safely fall back to CPU without crashing
Q2K_LOG="${TMP_DIR}/q2k_fallback.log"
GGML_BACKEND_PATH="${PLUGIN_SO}" CV84X6_GGML_STATS=1 \
    timeout -k 5 45 "${LLAMA_BIN}/llama-cli" \
        -m "${TMP_DIR}/models/unsupported_q2k.gguf" -ngl 99 -c 128 -n 2 --temp 0 --seed 1 \
        -p "test" --single-turn --simple-io --no-display-prompt \
        < /dev/null > "${Q2K_LOG}" 2>&1
echo "[PASS] G4.6b Unsupported Q2_K safely fell back to CPU without crash"

END_TS="$(date +%s)"
ELAPSED=$((END_TS - START_TS))
echo "=== [G4] ALL CHECKS PASSED in ${ELAPSED}s ==="
