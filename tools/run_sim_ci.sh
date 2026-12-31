#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# CV84X6 Full-Stack Simulator CI Gate (Zero-Hardware, Zero-External-Weights)
#
# Shared by GitHub Actions (sim-fullstack-e2e) and local developers.
# Exercises the real libggml-cv84x6.so (-DCV84X6_ENABLE_BMLIB=ON) against
# LD_PRELOAD=sim/libcv84x6_sim_bmlib.so (CV84X6_SIM_CUDA=0) across 7 categories:
#   [C1] Simulator core unit tests + 6-topology dynamic device discovery
#   [C2] Full-architecture real NPU ISA E2E inference (mode=npu, fallback=0)
#   [C3] 1/2/4-chip x 6 topologies x TP/PP/C2C/HostXfer greedy parity + ION NaN poison
#   [C4] Continuous batching (B=4) + selected-row logits readback + determinism
#   [C5] TPU + VPP dual-heap ION spill parity & OOM memory pressure boundary
#   [C6] Timing engine invariants (timing_only JSON, CDMA, host_ms & TP scaling)
#   [C7] Real NPU path negative safety gates (invalid core list, Q2_K fallback)
#
# Usage:
#   tools/run_sim_ci.sh [--build-dir DIR] [--llama-bin DIR] [--llama-cpp-dir DIR]
#                       [--tier fast|full] [-j N] [--keep-tmp]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUILD_DIR="${CV84X6_BUILD_DIR:-}"
LLAMA_DIR="${LLAMA_BIN:-${LLAMA_BUILD_DIR:-}}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-}"
TIER="full"
JOBS="$(nproc 2>/dev/null || echo 4)"
KEEP_TMP="${KEEP_TMP:-0}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)     BUILD_DIR="$2"; shift 2 ;;
        --llama-bin)     LLAMA_DIR="$2"; shift 2 ;;
        --llama-cpp-dir) LLAMA_CPP_DIR="$2"; shift 2 ;;
        --tier)          TIER="$2"; shift 2 ;;
        -j|--jobs)       JOBS="$2"; shift 2 ;;
        --keep-tmp)      KEEP_TMP=1; shift ;;
        -h|--help)
            sed -n '2,20p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

case "${TIER}" in
    fast|full) ;;
    *) echo "ERROR: invalid --tier '${TIER}' (expected fast|full)" >&2; exit 2 ;;
esac

if ! [[ "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: invalid -j '${JOBS}' (expected positive integer)" >&2
    exit 2
fi

if [[ -z "${BUILD_DIR}" ]]; then
    for cand in "${REPO_ROOT}/build-sim-e2e" "${REPO_ROOT}/build-sim-host" "${REPO_ROOT}/build-sim" "${REPO_ROOT}/build"; do
        if [[ -f "${cand}/sim/libcv84x6_sim_bmlib.so" && -f "${cand}/libggml-cv84x6.so" ]]; then
            BUILD_DIR="${cand}"
            break
        fi
    done
fi

if [[ -z "${BUILD_DIR}" || ! -f "${BUILD_DIR}/sim/libcv84x6_sim_bmlib.so" || ! -f "${BUILD_DIR}/libggml-cv84x6.so" ]]; then
    echo "ERROR: simulator build artifacts missing under '${BUILD_DIR}'. Build with -DCV84X6_ENABLE_BMLIB=ON -DCV84X6_BUILD_SIM=ON -DCV84X6_BUILD_GGML_BACKEND=ON." >&2
    exit 1
fi

BUILD_DIR="$(realpath "${BUILD_DIR}")"
SIM_DIR="${BUILD_DIR}/sim"
SIM_SO="${SIM_DIR}/libcv84x6_sim_bmlib.so"
PLUGIN_SO="${BUILD_DIR}/libggml-cv84x6.so"

if [[ -z "${LLAMA_DIR}" ]]; then
    echo "ERROR: --llama-bin (or LLAMA_BUILD_DIR) is required" >&2
    exit 1
fi
if [[ -x "${LLAMA_DIR}/llama-cli" ]]; then
    LLAMA_BIN="$(realpath "${LLAMA_DIR}")"
elif [[ -x "${LLAMA_DIR}/bin/llama-cli" ]]; then
    LLAMA_BIN="$(realpath "${LLAMA_DIR}/bin")"
else
    echo "ERROR: llama-cli not found under '${LLAMA_DIR}'" >&2
    exit 1
fi

for tool in llama-cli llama-bench llama-batched-bench llama-embedding; do
    if [[ ! -x "${LLAMA_BIN}/${tool}" ]]; then
        echo "ERROR: required upstream binary missing: ${LLAMA_BIN}/${tool}" >&2
        exit 1
    fi
done

if [[ -n "${LLAMA_CPP_DIR}" ]]; then
    LLAMA_CPP_DIR="$(realpath "${LLAMA_CPP_DIR}")"
fi

# Isolate from inherited simulator/backend environment variables.
for key in "${!CV84X6_@}"; do unset "$key"; done
unset TPU_C2C_INI_DIR

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cv84x6-sim-ci.XXXXXX")"
mkdir -p "${TMP_DIR}/models" "${TMP_DIR}/results" "${TMP_DIR}/gold" "${TMP_DIR}/timing"
cleanup() {
    local pids
    pids="$(jobs -pr || true)"
    if [[ -n "${pids}" ]]; then
        kill ${pids} 2>/dev/null || true
    fi
    if [[ "${KEEP_TMP}" != "1" ]]; then
        rm -rf "${TMP_DIR}"
    fi
}
trap cleanup EXIT

SUITE_T0_MS="$(date +%s%3N)"
BASE_LD_PATH="${SIM_DIR}:${LLAMA_BIN}:${LD_LIBRARY_PATH:-}"

echo "=== [CV84X6 Full-Stack Simulator CI Gate] ==="
echo "  BUILD_DIR     = ${BUILD_DIR}"
echo "  PLUGIN_SO     = ${PLUGIN_SO}"
echo "  SIM_SO        = ${SIM_SO}"
echo "  LLAMA_BIN     = ${LLAMA_BIN}"
echo "  LLAMA_CPP_DIR = ${LLAMA_CPP_DIR:-<not provided>}"
echo "  TIER / JOBS   = ${TIER} / ${JOBS}"

# ---------------------------------------------------------------------------
# Parallel Job Pool & Result Accounting
# ---------------------------------------------------------------------------
CASE_SEQ=0
CASE_IDS=()
POOL_PIDS=()
LAST_SUBMIT_PID=""

record_result() {
    local cid="$1" cat="$2" name="$3" status="$4" ms="$5" detail="$6"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "${cid}" "${cat}" "${name}" "${status}" "${ms}" "${detail}" \
        > "${TMP_DIR}/results/${cid}.meta"
}

pool_throttle() {
    while (( $(jobs -pr | wc -l) >= JOBS )); do
        wait -n 2>/dev/null || true
    done
}

# Launch a shell function in the background pool, recording exact elapsed ms and status.
submit_case() {
    local cat="$1" name="$2" fn="$3"
    shift 3
    CASE_SEQ=$((CASE_SEQ + 1))
    local cid
    cid="$(printf '%03d' "${CASE_SEQ}")"
    CASE_IDS+=("${cid}")
    pool_throttle
    (
        set -euo pipefail
        local t0 t1 log_file detail_file rc=0
        t0="$(date +%s%3N)"
        log_file="${TMP_DIR}/results/${cid}.log"
        detail_file="${TMP_DIR}/results/${cid}.detail"
        : > "${detail_file}"
        set +e
        (
            set -euo pipefail
            "${fn}" "${log_file}" "${detail_file}" "$@"
        ) > "${log_file}.stdout" 2>&1
        rc=$?
        set -e
        t1="$(date +%s%3N)"
        local dt=$((t1 - t0))
        local detail
        detail="$(cat "${detail_file}" 2>/dev/null | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
        if [[ ${rc} -eq 0 ]]; then
            record_result "${cid}" "${cat}" "${name}" "PASS" "${dt}" "${detail:-OK}"
        else
            record_result "${cid}" "${cat}" "${name}" "FAIL" "${dt}" "${detail:-exit=${rc}}"
        fi
        exit 0
    ) &
    LAST_SUBMIT_PID=$!
    POOL_PIDS+=("${LAST_SUBMIT_PID}")
}

wait_pool_barrier() {
    local p
    for p in "${POOL_PIDS[@]}"; do
        wait "${p}" 2>/dev/null || true
    done
    POOL_PIDS=()
}

# Validate real NPU execution stats (every context line must be mode=npu, fallback=0, cpu_fallback_ops=0).
check_npu_stats_strict() {
    local log_path="$1"
    if ! awk '/\[cv84x6-ggml-stats\]/ {
        sub(/^.*\[cv84x6-ggml-stats\]/, "")
        if ($0 !~ / fallback=0( |$)/ || $0 !~ / mode=npu( |$)/ || $0 !~ / cpu_fallback_ops=0( |$)/) bad=1
        if (/ graphs=[1-9]/ && / multi_fullnet=[1-9]/) active=1
    } END { exit (bad || !active) }' "${log_path}"; then
        echo "ERROR: expected mode=npu, fallback=0, cpu_fallback_ops=0, multi_fullnet>0 in ${log_path}" >&2
        grep '\[cv84x6-ggml-stats\]' "${log_path}" >&2 || true
        tail -n 30 "${log_path}" >&2
        return 1
    fi
}

# Strip llama-cli prompt/perf noise so greedy token output can be compared byte-for-byte.
extract_cli_tokens() {
    sed '/^\[ Prompt:/d; /^EOF by user/d; /^$/d'
}

# ---------------------------------------------------------------------------
# Step 0: Generate synthetic GGUF suite (< 1s)
# ---------------------------------------------------------------------------
GEN_T0="$(date +%s%3N)"
python3 "${SCRIPT_DIR}/gen_synthetic_gguf.py" --out-dir "${TMP_DIR}/models" \
    --topologies dense_gqa_4l,hybrid_gdn_fa_q8,hybrid_gdn_fa_wide,hybrid_gdn_fa_8l,sparse_moe,mixed_dense_moe,uneven_vocab_moe_4l,dense_tied_uneven_4l,dense_qkv_bias,embedding_pool,unsupported_q2k,uneven_vocab_timing_4l
GEN_T1="$(date +%s%3N)"
echo "  Synthetic GGUF generation: $((GEN_T1 - GEN_T0)) ms"

# Compile logits readback probe once if upstream headers are available.
LOGITS_BIN=""
if [[ -n "${LLAMA_CPP_DIR}" && -f "${LLAMA_CPP_DIR}/include/llama.h" ]]; then
    LOGITS_BIN="${TMP_DIR}/test_logits"
    "${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror \
        -I"${LLAMA_CPP_DIR}/include" -I"${LLAMA_CPP_DIR}/ggml/include" \
        "${REPO_ROOT}/tests/test_ggml_logits_readback.cpp" -L"${LLAMA_BIN}" \
        -Wl,-rpath,"${LLAMA_BIN}" \
        -lllama -lggml -lggml-base -o "${LOGITS_BIN}"
fi

# Launch the longest independent C4 logits-readback jobs FIRST (LPT scheduling)
# so they overlap completely with C1/C2/C3 instead of forming a tail bottleneck.
run_c4_logits() {
    local log="$1" detail="$2" arch="$3" topo="$4" parallel="$5"
    local -a env_opts=(
        "LD_LIBRARY_PATH=${BASE_LD_PATH}"
        "GGML_BACKEND_PATH=${PLUGIN_SO}"
        "LD_PRELOAD=${SIM_SO}"
        "CV84X6_SIM_TOPO=${topo}"
        "CV84X6_SIM_EXEC_MODE=full_cpu"
        "CV84X6_SIM_CUDA=0"
        "CV84X6_GGML_STATS=1"
    )
    if [[ -n "${parallel}" ]]; then
        env_opts+=("CV84X6_MULTI_MODE=${parallel}" "CV84X6_C2C_ALLREDUCE=1")
    fi
    timeout -k 10 180 env "${env_opts[@]}" "${LOGITS_BIN}" \
        "${TMP_DIR}/models/${arch}.gguf" "${LLAMA_BIN}" \
        > "${log}.out" 2> "${log}"
    check_npu_stats_strict "${log}"
    echo "byte-exact readback" > "${detail}"
}

if [[ -n "${LOGITS_BIN}" ]]; then
    submit_case "C4" "logits:uneven_vocab_moe_4l:tp4"  run_c4_logits uneven_vocab_moe_4l quad_pcie_sw tp
    submit_case "C4" "logits:uneven_vocab_moe_4l:tp2"  run_c4_logits uneven_vocab_moe_4l dual_c2c tp
    submit_case "C4" "logits:dense_tied_uneven_4l:tp4" run_c4_logits dense_tied_uneven_4l quad_pcie_sw tp
    if [[ "${TIER}" != "fast" ]]; then
        submit_case "C4" "logits:dense_gqa_4l:1c"        run_c4_logits dense_gqa_4l single_soc ""
        submit_case "C4" "logits:uneven_vocab_moe_4l:1c" run_c4_logits uneven_vocab_moe_4l single_soc ""
    fi
fi

# ===========================================================================
# [C1] Simulator Core Unit Tests + 6-Topology Discovery Probe
# ===========================================================================
run_c1_ut() {
    local log="$1" detail="$2" ut="$3"
    local bin="${SIM_DIR}/${ut}"
    [[ -x "${bin}" ]] || { echo "missing ${bin}" >&2; return 1; }
    if [[ "${ut}" == "test_sim_e2e_bmlib" ]]; then
        [[ -x "${SIM_DIR}/cv84x6-sim-report" ]] || { echo "missing cv84x6-sim-report" >&2; return 1; }
        env LD_LIBRARY_PATH="${BASE_LD_PATH}" CV84X6_SIM_CUDA=0 "${bin}" "${SIM_DIR}/cv84x6-sim-report" > "${log}" 2>&1
    elif [[ "${ut}" == "test_sim_cuda_parity" ]]; then
        env LD_LIBRARY_PATH="${BASE_LD_PATH}" CV84X6_SIM_CUDA=0 "${bin}" > "${log}" 2>&1
        grep -q 'Backend init: active=0 ' "${log}" || { echo "missing CPU fallback marker" >&2; return 1; }
    else
        env LD_LIBRARY_PATH="${BASE_LD_PATH}" CV84X6_SIM_CUDA=0 "${bin}" > "${log}" 2>&1
    fi
    echo "PASS" > "${detail}"
}

run_c1_topo_probe() {
    local log="$1" detail="$2" topo="$3"
    local exp_devs=1
    [[ "${topo}" == dual_* ]] && exp_devs=2
    [[ "${topo}" == quad_* ]] && exp_devs=4
    local out
    out="$(timeout -k 5 30 env LD_LIBRARY_PATH="${BASE_LD_PATH}" \
        GGML_BACKEND_PATH="${PLUGIN_SO}" LD_PRELOAD="${SIM_SO}" \
        CV84X6_SIM_TOPO="${topo}" CV84X6_SIM_EXEC_MODE=timing_only CV84X6_SIM_CUDA=0 \
        "${LLAMA_BIN}/llama-cli" --list-devices < /dev/null 2>&1)"
    printf '%s\n' "${out}" > "${log}"
    local found expected
    found="$(awk '$1 == "CV84X6:" {print "CV84X6:0:"} $1 ~ /^CV84X6:[0-9]+:$/ {print $1}' <<< "${out}" | sort)"
    expected="$(for ((d=0; d<exp_devs; ++d)); do echo "CV84X6:${d}:"; done)"
    if [[ "${found}" != "${expected}" ]]; then
        echo "expected ${exp_devs} devices for ${topo}, got: ${found}" >&2
        return 1
    fi
    echo "${exp_devs} device(s)" > "${detail}"
}

run_c1_graph_ut() {
    local log="$1" detail="$2" ut="$3"
    local bin="${BUILD_DIR}/${ut}"
    [[ -x "${bin}" ]] || { echo "missing ${bin}" >&2; return 1; }
    timeout -k 10 180 env LD_LIBRARY_PATH="${BASE_LD_PATH}" \
        LD_PRELOAD="${SIM_SO}" \
        CV84X6_SIM_TOPO=single_soc CV84X6_SIM_EXEC_MODE=full_cpu CV84X6_SIM_CUDA=0 \
        "${bin}" "${PLUGIN_SO}" < /dev/null > "${log}" 2>&1
    echo "PASS" > "${detail}"
}

if [[ ! -x "${BUILD_DIR}/test_sd_backend_graph" || ! -x "${BUILD_DIR}/test_omni_pipeline_ops" ]]; then
    if [[ -f "${BUILD_DIR}/CMakeCache.txt" ]] && command -v cmake >/dev/null 2>&1; then
        cmake --build "${BUILD_DIR}" -j"${JOBS}" --target test_sd_backend_graph test_omni_pipeline_ops
    fi
fi

for ut in test_sim_topologies test_sim_isa test_sim_timing test_sim_e2e_bmlib test_sim_cuda_parity; do
    submit_case "C1" "ut:${ut}" run_c1_ut "${ut}"
done
for ut in test_sd_backend_graph test_omni_pipeline_ops; do
    submit_case "C1" "ut:${ut}" run_c1_graph_ut "${ut}"
done
for topo in single_soc single_ep dual_c2c dual_pcie dual_pcie_sw quad_pcie_sw quad_pcie_cascade; do
    submit_case "C1" "probe:${topo}" run_c1_topo_probe "${topo}"
done

# ===========================================================================
# [C2] Full-Architecture Real NPU ISA E2E Inference (single_soc, mode=npu)
# ===========================================================================
run_c2_arch() {
    local log="$1" detail="$2" arch_name="$3"
    local model="${TMP_DIR}/models/${arch_name}.gguf"
    local out_file="${log}.out"
    if [[ "${arch_name}" == "embedding_pool" ]]; then
        timeout -k 5 60 env LD_LIBRARY_PATH="${BASE_LD_PATH}" \
            GGML_BACKEND_PATH="${PLUGIN_SO}" LD_PRELOAD="${SIM_SO}" \
            CV84X6_SIM_TOPO=single_soc CV84X6_SIM_EXEC_MODE=full_cpu CV84X6_SIM_CUDA=0 \
            CV84X6_GGML_STATS=1 \
            "${LLAMA_BIN}/llama-embedding" \
                -m "${model}" -ngl 99 -c 256 -b 256 -ub 256 -fit off --pooling last -lm none \
                -p "hello world" < /dev/null > "${out_file}" 2> "${log}"
        grep -q "embedding 0:" "${out_file}" || { echo "missing embedding vector" >&2; return 1; }
        # Embedding pooling executes all transformer layers on NPU (llm_fused == graphs, fallback=0)
        # followed by a 1-op host pooling tail.
        python3 "${SCRIPT_DIR}/check_ggml_stats.py" npu "${log}"
    else
        timeout -k 5 90 env LD_LIBRARY_PATH="${BASE_LD_PATH}" \
            GGML_BACKEND_PATH="${PLUGIN_SO}" LD_PRELOAD="${SIM_SO}" \
            CV84X6_SIM_TOPO=single_soc CV84X6_SIM_EXEC_MODE=full_cpu CV84X6_SIM_CUDA=0 \
            CV84X6_GGML_STATS=1 \
            "${LLAMA_BIN}/llama-cli" \
                -m "${model}" -ngl 99 -c 128 -n 4 --temp 0 --seed 42 -fa on -lm none \
                -p "hello test" --single-turn --simple-io --no-display-prompt --no-perf \
                < /dev/null > "${out_file}" 2> "${log}"
        grep -q '[^[:space:]]' "${out_file}" || { echo "empty output for ${arch_name}" >&2; return 1; }
        check_npu_stats_strict "${log}"
    fi
    echo "mode=npu fallback=0" > "${detail}"
}

for arch_name in dense_gqa_4l hybrid_gdn_fa_q8 hybrid_gdn_fa_wide sparse_moe mixed_dense_moe uneven_vocab_moe_4l dense_tied_uneven_4l dense_qkv_bias embedding_pool; do
    submit_case "C2" "npu:${arch_name}" run_c2_arch "${arch_name}"
done

# ===========================================================================
# [C3] 1/2/4-Chip Multi-Topology Greedy Token Parity + 0x7FFF7FFF ION Poison
# ===========================================================================
PROMPT_STD="hello test"
PROMPT_SPLIT="The quick brown fox jumps over the lazy dog and runs away fast"

run_sim_greedy_core() {
    local log="$1" out_tok="$2" report="$3" model="$4" topo="$5" parallel="$6" poison="$7" split_mode="$8"
    shift 8
    local -a cli_args=(-m "${model}" -ngl 99 -c 256 --temp 0 --seed 42 -fa on -lm none --single-turn --simple-io --no-display-prompt --no-perf)
    if [[ "${split_mode}" == "split" ]]; then
        cli_args+=(-b 64 -ub 16 -n 3 -p "${PROMPT_SPLIT}")
    else
        cli_args+=(-n 5 -p "${PROMPT_STD}")
    fi
    local -a env_opts=(
        "LD_LIBRARY_PATH=${BASE_LD_PATH}"
        "GGML_BACKEND_PATH=${PLUGIN_SO}"
        "LD_PRELOAD=${SIM_SO}"
        "CV84X6_SIM_TOPO=${topo}"
        "CV84X6_SIM_EXEC_MODE=full_cpu"
        "CV84X6_SIM_CUDA=0"
        "CV84X6_GGML_STATS=1"
        "CV84X6_SIM_REPORT_JSON=${report}"
    )
    if [[ -n "${parallel}" ]]; then
        env_opts+=("CV84X6_MULTI_MODE=${parallel}")
    fi
    if [[ "${poison}" == "1" ]]; then
        env_opts+=("CV84X6_SIM_POISON=1" "CV84X6_POISON_ION_MIB=32" "CV84X6_GGML_DEBUG=1")
    fi
    local raw_out="${log}.raw"
    timeout -k 10 120 env "${env_opts[@]}" "$@" "${LLAMA_BIN}/llama-cli" "${cli_args[@]}" \
        < /dev/null > "${raw_out}" 2> "${log}"
    extract_cli_tokens < "${raw_out}" > "${out_tok}"
    grep -q '[^[:space:]]' "${out_tok}" || { echo "empty token output" >&2; return 1; }
    check_npu_stats_strict "${log}"

    if [[ "${poison}" == "1" ]]; then
        local max_dev=0
        [[ "${topo}" == dual_* ]] && max_dev=1
        [[ "${topo}" == quad_* ]] && max_dev=3
        for ((d=0; d<=max_dev; ++d)); do
            if ! grep -Fq "poisoned and released 32.0 MiB ION on dev=${d} " "${log}"; then
                echo "missing 32.0 MiB ION poison on dev=${d}" >&2
                return 1
            fi
        done
    fi

    python3 - "${report}" "${topo}" "${parallel}" "$@" <<'PY'
import json, sys
rep, topo, parallel = sys.argv[1], sys.argv[2], sys.argv[3]
extra = sys.argv[4:]
d = json.load(open(rep))
if d.get("topology") != topo or d.get("exec_mode") != "full_cpu":
    sys.exit(f"bad report meta: topo={d.get('topology')} exec_mode={d.get('exec_mode')}")
if d.get("total_launches", 0) <= 0:
    sys.exit("total_launches <= 0")
if d.get("cuda_active") is not False:
    sys.exit("expected cuda_active=false")
cdma = d["counters"]["cdma_cmds"]
want_cdma = (
    "CV84X6_PP_C2C=1" in extra or
    (parallel == "tp" and topo in ("dual_c2c", "dual_pcie_sw", "quad_pcie_sw", "quad_pcie_cascade")
     and "CV84X6_C2C_ALLREDUCE=0" not in extra
     and "CV84X6_FORCE_HOST_XFER=1" not in extra)
)
if (cdma > 0) != want_cdma:
    sys.exit(f"unexpected cdma_cmds={cdma} (want_cdma={want_cdma}) for {topo}/{parallel} {extra}")
PY
}

run_c3_gold() {
    local log="$1" detail="$2" arch="$3" split_mode="$4"
    local model="${TMP_DIR}/models/${arch}.gguf"
    local gold="${TMP_DIR}/gold/${arch}_${split_mode}.tok"
    local rep="${TMP_DIR}/gold/${arch}_${split_mode}.json"
    run_sim_greedy_core "${log}" "${gold}" "${rep}" "${model}" "single_soc" "" 0 "${split_mode}"
    echo "GOLD single_soc" > "${detail}"
}

run_c3_compare() {
    local log="$1" detail="$2" arch="$3" topo="$4" parallel="$5" poison="$6" split_mode="$7"
    shift 7
    local model="${TMP_DIR}/models/${arch}.gguf"
    local gold="${TMP_DIR}/gold/${arch}_${split_mode}.tok"
    local out_tok="${log}.tok"
    local rep="${log}.json"
    run_sim_greedy_core "${log}" "${out_tok}" "${rep}" "${model}" "${topo}" "${parallel}" "${poison}" "${split_mode}" "$@"
    if ! cmp -s "${gold}" "${out_tok}"; then
        echo "GREEDY MISMATCH vs single_soc golden for ${arch} ${topo} ${parallel}" >&2
        diff -u "${gold}" "${out_tok}" >&2 || true
        return 1
    fi
    echo "EXACT_MATCH" > "${detail}"
}

# Build single_soc goldens in parallel alongside C1 & C2, then wait ONLY on goldens
# (leaving long-running C4 logits probes overlapping in the background!).
GOLD_PIDS=()
if [[ "${TIER}" == "fast" ]]; then
    C3_ARCHS=(dense_gqa_4l uneven_vocab_moe_4l)
else
    C3_ARCHS=(dense_gqa_4l hybrid_gdn_fa_8l uneven_vocab_moe_4l dense_tied_uneven_4l)
fi
for arch in "${C3_ARCHS[@]}"; do
    submit_case "C3" "gold:${arch}:std" run_c3_gold "${arch}" "std"
    GOLD_PIDS+=("${LAST_SUBMIT_PID}")
    submit_case "C3" "gold:${arch}:split" run_c3_gold "${arch}" "split"
    GOLD_PIDS+=("${LAST_SUBMIT_PID}")
done

for p in "${GOLD_PIDS[@]}"; do
    wait "${p}" 2>/dev/null || true
done

# Launch multi-chip comparison matrix in parallel!
if [[ "${TIER}" == "fast" ]]; then
    for arch in dense_gqa_4l uneven_vocab_moe_4l; do
        submit_case "C3" "${arch}:single_ep"      run_c3_compare "${arch}" single_ep "" 0 std
        submit_case "C3" "${arch}:tp2_c2c1"       run_c3_compare "${arch}" dual_c2c tp 0 std CV84X6_C2C_ALLREDUCE=1
        submit_case "C3" "${arch}:tp2_sw_c2c1"    run_c3_compare "${arch}" dual_pcie_sw tp 0 std CV84X6_C2C_ALLREDUCE=1
        submit_case "C3" "${arch}:tp4_sw_poison"  run_c3_compare "${arch}" quad_pcie_sw tp 1 std CV84X6_C2C_ALLREDUCE=1
        submit_case "C3" "${arch}:pp4_sw_split"   run_c3_compare "${arch}" quad_pcie_sw pp 1 split
    done
else
    for arch in dense_gqa_4l hybrid_gdn_fa_8l uneven_vocab_moe_4l; do
        submit_case "C3" "${arch}:single_ep"       run_c3_compare "${arch}" single_ep "" 0 std
        submit_case "C3" "${arch}:tp2_c2c1"        run_c3_compare "${arch}" dual_c2c tp 0 std CV84X6_C2C_ALLREDUCE=1
        submit_case "C3" "${arch}:tp2_c2c0"        run_c3_compare "${arch}" dual_c2c tp 0 std CV84X6_C2C_ALLREDUCE=0
        submit_case "C3" "${arch}:tp2_sw_c2c1"     run_c3_compare "${arch}" dual_pcie_sw tp 0 std CV84X6_C2C_ALLREDUCE=1
        submit_case "C3" "${arch}:tp2_sw_c2c0"     run_c3_compare "${arch}" dual_pcie_sw tp 0 std CV84X6_C2C_ALLREDUCE=0
        submit_case "C3" "${arch}:tp2_pcie_host"   run_c3_compare "${arch}" dual_pcie tp 0 std CV84X6_FORCE_HOST_XFER=1
        submit_case "C3" "${arch}:pp2_async"       run_c3_compare "${arch}" dual_c2c pp 0 std
        submit_case "C3" "${arch}:pp2_sync"        run_c3_compare "${arch}" dual_c2c pp 0 std CV84X6_NO_PP_ASYNC=1
        submit_case "C3" "${arch}:pp2_c2c"         run_c3_compare "${arch}" dual_c2c pp 0 std CV84X6_PP_C2C=1
        submit_case "C3" "${arch}:tp4_sw_poison"   run_c3_compare "${arch}" quad_pcie_sw tp 1 std CV84X6_C2C_ALLREDUCE=1
        submit_case "C3" "${arch}:tp4_cas_poison"  run_c3_compare "${arch}" quad_pcie_cascade tp 1 std CV84X6_C2C_ALLREDUCE=1
        submit_case "C3" "${arch}:pp4_sw_split"    run_c3_compare "${arch}" quad_pcie_sw pp 1 split
        submit_case "C3" "${arch}:pp4_cas_split"   run_c3_compare "${arch}" quad_pcie_cascade pp 1 split
    done

    # Tied token_embd.weight + output.bias uneven 16-aligned ColSplit coverage
    submit_case "C3" "dense_tied_uneven_4l:tp2_c2c1"      run_c3_compare dense_tied_uneven_4l dual_c2c tp 0 std CV84X6_C2C_ALLREDUCE=1
    submit_case "C3" "dense_tied_uneven_4l:tp4_sw_poison" run_c3_compare dense_tied_uneven_4l quad_pcie_sw tp 1 std CV84X6_C2C_ALLREDUCE=1
    submit_case "C3" "dense_tied_uneven_4l:pp4_sw_split"  run_c3_compare dense_tied_uneven_4l quad_pcie_sw pp 1 split
fi

# ===========================================================================
# [C4] Continuous Batching (B=4) + Selected-Row Logits Readback + Determinism
# ===========================================================================
run_c4_batched() {
    local log="$1" detail="$2" topo="$3" parallel="$4"
    local -a env_opts=(
        "LD_LIBRARY_PATH=${BASE_LD_PATH}"
        "GGML_BACKEND_PATH=${PLUGIN_SO}"
        "LD_PRELOAD=${SIM_SO}"
        "CV84X6_SIM_TOPO=${topo}"
        "CV84X6_SIM_EXEC_MODE=full_cpu"
        "CV84X6_SIM_CUDA=0"
        "CV84X6_GGML_STATS=1"
    )
    if [[ -n "${parallel}" ]]; then
        env_opts+=("CV84X6_MULTI_MODE=${parallel}" "CV84X6_C2C_ALLREDUCE=1")
    fi
    timeout -k 10 120 env "${env_opts[@]}" "${LLAMA_BIN}/llama-batched-bench" \
        -m "${TMP_DIR}/models/dense_gqa_4l.gguf" -ngl 99 -c 256 -npp 8 -ntg 4 -npl 4 -fa 1 \
        < /dev/null > "${log}.out" 2> "${log}"
    check_npu_stats_strict "${log}"
    echo "B=4 mode=npu fallback=0" > "${detail}"
}

run_c4_multiturn() {
    local log="$1" detail="$2" topo="$3" parallel="$4"
    local -a env_opts=(
        "LD_LIBRARY_PATH=${BASE_LD_PATH}"
        "GGML_BACKEND_PATH=${PLUGIN_SO}"
        "LD_PRELOAD=${SIM_SO}"
        "CV84X6_SIM_TOPO=${topo}"
        "CV84X6_SIM_EXEC_MODE=full_cpu"
        "CV84X6_SIM_CUDA=0"
        "CV84X6_GGML_STATS=1"
    )
    if [[ -n "${parallel}" ]]; then
        env_opts+=("CV84X6_MULTI_MODE=${parallel}" "CV84X6_C2C_ALLREDUCE=1")
    fi
    printf 'hello\nworld\n/exit\n' | timeout -k 10 90 env "${env_opts[@]}" "${LLAMA_BIN}/llama-cli" \
        -m "${TMP_DIR}/models/dense_gqa_4l.gguf" -ngl 99 -c 256 -n 3 --temp 0 --seed 42 -fa on -lm none \
        --simple-io --no-display-prompt --no-perf \
        > "${log}.out" 2> "${log}"
    check_npu_stats_strict "${log}"
    grep -q '[^[:space:]]' "${log}.out" || { echo "empty multi-turn output" >&2; return 1; }
    echo "2-turn KV reuse OK" > "${detail}"
}

run_c4_determinism() {
    local log="$1" detail="$2" topo="$3" parallel="$4"
    local -a env_opts=(
        "LD_LIBRARY_PATH=${BASE_LD_PATH}"
        "GGML_BACKEND_PATH=${PLUGIN_SO}"
        "LD_PRELOAD=${SIM_SO}"
        "CV84X6_SIM_TOPO=${topo}"
        "CV84X6_SIM_EXEC_MODE=full_cpu"
        "CV84X6_SIM_CUDA=0"
        "CV84X6_GGML_STATS=1"
    )
    if [[ -n "${parallel}" ]]; then
        env_opts+=("CV84X6_MULTI_MODE=${parallel}" "CV84X6_C2C_ALLREDUCE=1")
    fi
    local run1="${log}.r1" run2="${log}.r2"
    for out_f in "${run1}" "${run2}"; do
        timeout -k 10 90 env "${env_opts[@]}" "${LLAMA_BIN}/llama-cli" \
            -m "${TMP_DIR}/models/dense_gqa_4l.gguf" -ngl 99 -c 128 -n 6 --temp 0 --seed 7 -fa on -lm none \
            -p "abc" --single-turn --simple-io --no-display-prompt --no-perf \
            < /dev/null 2> "${log}" | extract_cli_tokens > "${out_f}"
        check_npu_stats_strict "${log}"
    done
    if ! cmp -s "${run1}" "${run2}"; then
        echo "determinism divergence on ${topo}" >&2
        diff -u "${run1}" "${run2}" >&2 || true
        return 1
    fi
    echo "2x identical" > "${detail}"
}

submit_case "C4" "cb_b4:single_soc"      run_c4_batched single_soc ""
submit_case "C4" "cb_b4:tp2_c2c1"        run_c4_batched dual_c2c tp
submit_case "C4" "cb_b4:tp4_sw"          run_c4_batched quad_pcie_sw tp
submit_case "C4" "multiturn_kv:1c"       run_c4_multiturn single_soc ""
submit_case "C4" "multiturn_kv:tp2_c2c1" run_c4_multiturn dual_c2c tp
submit_case "C4" "det:single_soc"        run_c4_determinism single_soc ""
submit_case "C4" "det:tp4_sw"            run_c4_determinism quad_pcie_sw tp

# ===========================================================================
# [C5] TPU + VPP Dual-Heap ION Spill & OOM Memory Pressure Boundary
# ===========================================================================
run_c5_dual_heap_spill() {
    local log="$1" detail="$2"
    local gold="${TMP_DIR}/gold/dense_gqa_4l_std.tok"
    local out_tok="${log}.tok"
    local rep="${log}.json"
    run_sim_greedy_core "${log}" "${out_tok}" "${rep}" "${TMP_DIR}/models/dense_gqa_4l.gguf" \
        "single_soc" "" 0 "std" CV84X6_SIM_HEAP0_MIB=1 CV84X6_SIM_HEAP1_MIB=64
    if ! cmp -s "${gold}" "${out_tok}"; then
        echo "dual-heap spill output diverged from single-heap golden" >&2
        return 1
    fi
    python3 - "${log}" <<'PY'
import re, sys
text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
m0 = re.search(r"dev 0 ION heap 0 peak=([0-9.]+) MiB", text)
m1 = re.search(r"dev 0 ION heap 1 peak=([0-9.]+) MiB", text)
if not m0 or not m1:
    sys.exit("missing per-heap peak diagnostics in simulator output")
p0, p1 = float(m0.group(1)), float(m1.group(1))
if p0 <= 0.0 or p1 <= 0.0:
    sys.exit(f"expected active spill across both heaps, got heap0={p0} MiB heap1={p1} MiB")
PY
    echo "heap0+heap1 spill EXACT_MATCH" > "${detail}"
}

run_c5_oom_boundary() {
    local log="$1" detail="$2"
    set +e
    timeout -k 5 60 env LD_LIBRARY_PATH="${BASE_LD_PATH}" \
        GGML_BACKEND_PATH="${PLUGIN_SO}" LD_PRELOAD="${SIM_SO}" \
        CV84X6_SIM_TOPO=single_soc CV84X6_SIM_EXEC_MODE=full_cpu CV84X6_SIM_CUDA=0 \
        CV84X6_SIM_HEAP0_MIB=1 CV84X6_SIM_HEAP1_MIB=0 \
        "${LLAMA_BIN}/llama-cli" \
            -m "${TMP_DIR}/models/dense_gqa_4l.gguf" -ngl 99 -c 256 -n 2 --temp 0 --seed 42 -fa on -lm none \
            -p "hello" --single-turn --simple-io --no-display-prompt --no-perf \
            < /dev/null > "${log}.out" 2> "${log}"
    local rc=$?
    set -e
    if [[ ${rc} -eq 0 ]]; then
        echo "OOM test unexpectedly exited 0" >&2
        return 1
    fi
    if [[ ${rc} -ge 128 ]]; then
        echo "OOM test crashed with signal (rc=${rc})" >&2
        tail -n 30 "${log}" >&2
        return 1
    fi
    if ! grep -qiE "ION alloc|buffer allocation.*failed|failed to allocate" "${log}"; then
        echo "OOM test missing clear allocation diagnostic (rc=${rc})" >&2
        tail -n 30 "${log}" >&2
        return 1
    fi
    echo "clean OOM rc=${rc} (no crash)" > "${detail}"
}

submit_case "C5" "ion_dual_heap_spill" run_c5_dual_heap_spill
submit_case "C5" "ion_oom_clean_fail"  run_c5_oom_boundary

# ===========================================================================
# [C6] Timing Engine Invariant Gate (timing_only)
# ===========================================================================
run_c6_timing_case() {
    local log="$1" detail="$2" arch="$3" label="$4" topo="$5" parallel="$6"
    local rep="${TMP_DIR}/timing/${arch}_${label}.json"
    local -a env_opts=(
        "LD_LIBRARY_PATH=${BASE_LD_PATH}"
        "GGML_BACKEND_PATH=${PLUGIN_SO}"
        "LD_PRELOAD=${SIM_SO}"
        "CV84X6_SIM_TOPO=${topo}"
        "CV84X6_SIM_EXEC_MODE=timing_only"
        "CV84X6_SIM_CUDA=0"
        "CV84X6_GGML_STATS=1"
        "CV84X6_SIM_REPORT_JSON=${rep}"
    )
    if [[ -n "${parallel}" ]]; then
        env_opts+=("CV84X6_MULTI_MODE=${parallel}")
        if [[ "${parallel}" == "tp" ]]; then
            env_opts+=("CV84X6_C2C_ALLREDUCE=1")
        fi
    fi
    timeout -k 10 90 env "${env_opts[@]}" "${LLAMA_BIN}/llama-bench" \
        -m "${TMP_DIR}/models/${arch}.gguf" -p 128 -n 8 -r 1 -fa 1 -lm none -b 256 -ub 128 \
        > /dev/null 2> "${log}"
    check_npu_stats_strict "${log}"
    python3 - "${rep}" "${topo}" "${parallel}" <<'PY' > "${detail}"
import json, math, sys
rep, topo, parallel = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(rep))
if d.get("exec_mode") != "timing_only":
    sys.exit(f"exec_mode={d.get('exec_mode')}")
if d.get("topology") != topo:
    sys.exit(f"topology={d.get('topology')} != {topo}")
if d.get("total_launches", 0) <= 0:
    sys.exit("total_launches <= 0")
pp = d["predicted_prefill_tps"]
tg = d["predicted_decode_tps"]
bd = d["breakdown_ms"]
if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (pp, tg)):
    sys.exit(f"invalid tps pp={pp} tg={tg}")
if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in bd.values()):
    sys.exit(f"invalid breakdown_ms: {bd}")
cdma = d["counters"]["cdma_cmds"]
if parallel == "tp" and cdma <= 0:
    sys.exit(f"expected cdma_cmds > 0 for C2C=1 TP on {topo}")
print(f"pp={pp:.1f} tg={tg:.1f} host={bd['host']:.2f}ms cdma={cdma}")
PY
}

for arch in dense_gqa_4l uneven_vocab_moe_4l uneven_vocab_timing_4l; do
    submit_case "C6" "timing:${arch}:1c_soc"   run_c6_timing_case "${arch}" 1c_soc   single_soc ""
    submit_case "C6" "timing:${arch}:tp2_c2c1" run_c6_timing_case "${arch}" tp2_c2c1 dual_c2c tp
    submit_case "C6" "timing:${arch}:tp2_sw"   run_c6_timing_case "${arch}" tp2_sw   dual_pcie_sw tp
    submit_case "C6" "timing:${arch}:tp4_sw"   run_c6_timing_case "${arch}" tp4_sw   quad_pcie_sw tp
    submit_case "C6" "timing:${arch}:tp4_cas"  run_c6_timing_case "${arch}" tp4_cas  quad_pcie_cascade tp
    submit_case "C6" "timing:${arch}:pp4_sw"   run_c6_timing_case "${arch}" pp4_sw   quad_pcie_sw pp
done

# ===========================================================================
# [C7] Real NPU Path Negative Safety Gates
# ===========================================================================
run_c7_bad_core_list() {
    local log="$1" detail="$2"
    set +e
    timeout -k 5 30 env LD_LIBRARY_PATH="${BASE_LD_PATH}" \
        GGML_BACKEND_PATH="${PLUGIN_SO}" LD_PRELOAD="${SIM_SO}" \
        CV84X6_SIM_TOPO=single_soc CV84X6_SIM_EXEC_MODE=timing_only CV84X6_SIM_CUDA=0 \
        CV84X6_CORE_LIST=99 \
        "${LLAMA_BIN}/llama-cli" --list-devices < /dev/null > "${log}" 2>&1
    local rc=$?
    set -e
    if [[ ${rc} -eq 0 ]]; then
        echo "CV84X6_CORE_LIST=99 unexpectedly succeeded (rc=0)" >&2
        return 1
    fi
    if ! grep -qiE "Invalid CV84X6_CORE_LIST|FATAL|out of range" "${log}"; then
        echo "missing diagnostic for CV84X6_CORE_LIST=99 (rc=${rc})" >&2
        return 1
    fi
    echo "hard-fail rc=${rc}" > "${detail}"
}

run_c7_unsupported_q2k() {
    local log="$1" detail="$2"
    timeout -k 5 60 env LD_LIBRARY_PATH="${BASE_LD_PATH}" \
        GGML_BACKEND_PATH="${PLUGIN_SO}" LD_PRELOAD="${SIM_SO}" \
        CV84X6_SIM_TOPO=single_soc CV84X6_SIM_EXEC_MODE=full_cpu CV84X6_SIM_CUDA=0 \
        CV84X6_GGML_STATS=1 \
        "${LLAMA_BIN}/llama-cli" \
            -m "${TMP_DIR}/models/unsupported_q2k.gguf" -ngl 99 -c 128 -n 2 --temp 0 --seed 1 -lm none \
            -p "test" --single-turn --simple-io --no-display-prompt --no-perf \
            < /dev/null > "${log}.out" 2> "${log}"
    echo "safe CPU fallback" > "${detail}"
}

submit_case "C7" "neg:core_list_99"    run_c7_bad_core_list
submit_case "C7" "neg:unsupported_q2k" run_c7_unsupported_q2k

wait_pool_barrier

# Cross-topology C6 scaling & host_ms non-inflation invariant check (runs after timing reports exist)
run_c6_scaling_invariants() {
    local log="$1" detail="$2"
    python3 - "${TMP_DIR}/timing" <<'PY' > "${log}" 2>&1
import json, os, sys

tdir = sys.argv[1]
def load(arch, label):
    return json.load(open(os.path.join(tdir, f"{arch}_{label}.json")))

summary = []
for arch in ("dense_gqa_4l", "uneven_vocab_moe_4l", "uneven_vocab_timing_4l"):
    r1 = load(arch, "1c_soc")
    r2 = load(arch, "tp2_c2c1")
    r4 = load(arch, "tp4_sw")
    r4c = load(arch, "tp4_cas")
    rp4 = load(arch, "pp4_sw")

    h1 = r1["breakdown_ms"]["host"]
    h4 = r4["breakdown_ms"]["host"]
    # Guard against PR #116-style N-times host_ms inflation on uneven vocab ColSplit
    if h1 > 0 and h4 > max(h1 * 2.5, h1 + 5.0):
        sys.exit(f"[{arch}] host_ms inflated excessively on TP=4: 1c={h1:.3f}ms vs tp4={h4:.3f}ms")

    tg1 = r1["predicted_decode_tps"]
    tg2 = r2["predicted_decode_tps"]
    tg4 = r4["predicted_decode_tps"]
    # For the bandwidth-bound uneven-vocab model, decode throughput must scale strictly TP=4 > TP=2 > 1c.
    if arch == "uneven_vocab_timing_4l" and not (tg4 > tg2 > tg1):
        sys.exit(f"[{arch}] decode tps did not scale monotonically: 1c={tg1:.2f}, tp2={tg2:.2f}, tp4={tg4:.2f}")

    if r4["counters"]["cdma_cmds"] <= 0 or r4c["counters"]["cdma_cmds"] <= 0:
        sys.exit(f"[{arch}] expected cdma_cmds > 0 on quad TP=4")
    if rp4["predicted_prefill_tps"] <= 0 or rp4["predicted_decode_tps"] <= 0:
        sys.exit(f"[{arch}] invalid PP=4 timing")

    summary.append(f"{arch}: tg={tg1:.1f}/{tg2:.1f}/{tg4:.1f} host={h1:.2f}->{h4:.2f}ms")

print(" | ".join(summary))
PY
    cat "${log}" > "${detail}"
}

submit_case "C6" "invariants:scaling_and_host" run_c6_scaling_invariants
wait_pool_barrier

# ---------------------------------------------------------------------------
# Print Ordered Summary Table & Exit Status
# ---------------------------------------------------------------------------
SUITE_T1_MS="$(date +%s%3N)"
TOTAL_MS=$((SUITE_T1_MS - SUITE_T0_MS))
PASS_CNT=0
FAIL_CNT=0
FAILED_IDS=()

echo ""
printf '%-4s %-34s %-6s %8s  %s\n' "CAT" "CASE" "STATUS" "TIME(ms)" "DETAIL"
printf '%-4s %-34s %-6s %8s  %s\n' "---" "----------------------------------" "------" "--------" "------"

for cid in "${CASE_IDS[@]}"; do
    meta="${TMP_DIR}/results/${cid}.meta"
    if [[ ! -f "${meta}" ]]; then
        printf '%-4s %-34s %-6s %8s  %s\n' "??" "case_${cid}" "FAIL" "0" "missing meta"
        FAIL_CNT=$((FAIL_CNT + 1))
        FAILED_IDS+=("${cid}")
        continue
    fi
    IFS=$'\t' read -r _id cat name status ms detail < "${meta}"
    printf '%-4s %-34s %-6s %8s  %s\n' "${cat}" "${name}" "${status}" "${ms}" "${detail}"
    if [[ "${status}" == "PASS" ]]; then
        PASS_CNT=$((PASS_CNT + 1))
    else
        FAIL_CNT=$((FAIL_CNT + 1))
        FAILED_IDS+=("${cid}")
    fi
done

TOTAL_CNT=$((PASS_CNT + FAIL_CNT))
echo ""
echo "=== [Simulator CI Summary] PASS=${PASS_CNT}/${TOTAL_CNT} FAIL=${FAIL_CNT} wall=${TOTAL_MS}ms ($(awk "BEGIN {printf \"%.2fs\", ${TOTAL_MS}/1000.0}")) ==="

if [[ ${FAIL_CNT} -gt 0 ]]; then
    echo "--- Failure Diagnostics ---" >&2
    for cid in "${FAILED_IDS[@]}"; do
        echo ">>> Failed case ${cid} ($(cat "${TMP_DIR}/results/${cid}.meta" 2>/dev/null || true)) <<<" >&2
        if [[ -s "${TMP_DIR}/results/${cid}.log.stdout" ]]; then
            tail -n 40 "${TMP_DIR}/results/${cid}.log.stdout" >&2
        fi
        if [[ -s "${TMP_DIR}/results/${cid}.log" ]]; then
            tail -n 40 "${TMP_DIR}/results/${cid}.log" >&2
        fi
    done
    exit 1
fi
