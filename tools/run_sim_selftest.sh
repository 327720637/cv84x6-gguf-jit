#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# CV84X6 Full-Stack Simulator Self-Test & Calibration Regression Suite
# Runs entirely on a host machine (no EVB hardware required):
#   [S1] 6-Topology Probe & Simulator Unit Tests (topologies, timing anchors, 1/2/4-chip C2C E2E)
#   [S2] CUDA vs CPU parity when available, plus explicit CPU fallback checks
#   [S3] 1/2/4-Chip Real-Model Functional & Poison Regression (optional: requires --model-dir & --llama-bin)
#   [S4] Calibration timing (5%, except 10% for 4B TP2 C2C-off prefill) (optional: requires --model-dir & --llama-bin)
#
# Usage:
#   tools/run_sim_selftest.sh [--build-dir DIR] [--llama-bin DIR] [--model-dir DIR] [--skip-cuda] [--skip-models]
#
# Environment variables (overridden by CLI flags):
#   CV84X6_BUILD_DIR  - Simulator build dir containing sim/libcv84x6_sim_bmlib.so & libggml-cv84x6.so
#   LLAMA_BUILD_DIR   - Upstream llama.cpp build dir (or bin dir containing llama-cli/llama-bench/llama-completion)
#   CV84X6_MODEL_DIR  - Directory containing GGUF test models (optional; enables S3 & S4 real-model checks)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUILD_DIR="${CV84X6_BUILD_DIR:-}"
LLAMA_DIR="${LLAMA_BUILD_DIR:-}"
MODEL_DIR="${CV84X6_MODEL_DIR:-}"
SKIP_CUDA=0
SKIP_MODELS=0

while [[ $# -gt 0 ]]; do
    if [[ $# -lt 2 && ( $1 == --build-dir || $1 == --llama-bin || $1 == --model-dir ) ]]; then
        echo "ERROR: missing value for $1" >&2
        exit 2
    fi
    case "$1" in
        --build-dir)   BUILD_DIR="$2"; shift 2 ;;
        --llama-bin)   LLAMA_DIR="$2"; shift 2 ;;
        --model-dir)   MODEL_DIR="$2"; shift 2 ;;
        --skip-cuda)   SKIP_CUDA=1; shift ;;
        --skip-models) SKIP_MODELS=1; shift ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "${BUILD_DIR}" ]]; then
    for cand in "${REPO_ROOT}/build-sim-host" "${REPO_ROOT}/build-sim" "${REPO_ROOT}/build"; do
        if [[ -f "${cand}/sim/libcv84x6_sim_bmlib.so" ]]; then
            BUILD_DIR="${cand}"
            break
        fi
    done
fi

if [[ -z "${BUILD_DIR}" || ! -f "${BUILD_DIR}/sim/libcv84x6_sim_bmlib.so" ]]; then
    echo "ERROR: libcv84x6_sim_bmlib.so not found. Build with -DCV84X6_BUILD_SIM=ON and pass --build-dir." >&2
    exit 1
fi

BUILD_DIR="$(realpath "${BUILD_DIR}")"
SIM_DIR="${BUILD_DIR}/sim"
SIM_SO="${SIM_DIR}/libcv84x6_sim_bmlib.so"
PLUGIN_SO="${BUILD_DIR}/libggml-cv84x6.so"

LLAMA_BIN=""
if [[ -n "${LLAMA_DIR}" ]]; then
    if [[ -x "${LLAMA_DIR}/llama-bench" ]]; then
        LLAMA_BIN="$(realpath "${LLAMA_DIR}")"
    elif [[ -x "${LLAMA_DIR}/bin/llama-bench" ]]; then
        LLAMA_BIN="$(realpath "${LLAMA_DIR}/bin")"
    else
        echo "ERROR: llama-bench not found under --llama-bin ${LLAMA_DIR}" >&2
        exit 1
    fi
fi

# Isolate the checks from inherited execution modes, tuning, token overrides,
# profile paths, and report destinations. Keep the requested CUDA policy.
CUDA_MODE="${CV84X6_SIM_CUDA:-auto}"
for key in "${!CV84X6_@}"; do unset "$key"; done
unset TPU_C2C_INI_DIR
if [[ $SKIP_CUDA -eq 1 ]]; then CUDA_MODE=0; fi
export CV84X6_SIM_CUDA="$CUDA_MODE"
TMP_WORK="$(mktemp -d)"
cleanup() { rm -rf "${TMP_WORK}"; }
trap cleanup EXIT
export TMPDIR="$TMP_WORK"
skipped=0

echo "=== CV84X6 Simulator Selftest Suite ==="
echo "  BUILD_DIR : ${BUILD_DIR}"
echo "  SIM_SO    : ${SIM_SO}"
echo "  LLAMA_BIN : ${LLAMA_BIN:-<not provided; unit-only mode>}"
echo "  MODEL_DIR : ${MODEL_DIR:-<not provided; real-model gates skipped>}"

# ---------------------------------------------------------------------------
# [S1] 6-Topology Probe & Core Simulator Unit Tests
# ---------------------------------------------------------------------------
echo "--- [S1] 6-Topology Probe & Simulator Unit Tests ---"
declare -A S1_UT_PIDS=()
for ut in test_sim_topologies test_sim_isa test_sim_timing test_sim_e2e_bmlib; do
    BIN="${SIM_DIR}/${ut}"
    if [[ ! -x "${BIN}" ]]; then
        echo "ERROR: missing simulator test binary: ${BIN}" >&2
        exit 1
    fi
    if [[ "${ut}" == "test_sim_e2e_bmlib" ]]; then
        [[ -x "${SIM_DIR}/cv84x6-sim-report" ]] || { echo "ERROR: missing report CLI" >&2; exit 1; }
        "${BIN}" "${SIM_DIR}/cv84x6-sim-report" > "${TMP_WORK}/ut_${ut}.log" 2>&1 &
    else
        "${BIN}" > "${TMP_WORK}/ut_${ut}.log" 2>&1 &
    fi
    S1_UT_PIDS["${ut}"]=$!
done
for ut in test_sim_topologies test_sim_isa test_sim_timing test_sim_e2e_bmlib; do
    rc=0
    wait "${S1_UT_PIDS[${ut}]}" || rc=$?
    cat "${TMP_WORK}/ut_${ut}.log"
    if [[ ${rc} -ne 0 ]]; then
        echo "ERROR: ${ut} failed (rc=${rc})" >&2
        exit "${rc}"
    fi
done

if [[ -n "$LLAMA_BIN" ]]; then
    if [[ ! -f "$PLUGIN_SO" || ! -x "$LLAMA_BIN/llama-cli" ]]; then
        echo "ERROR: device probes require the plugin and llama-cli" >&2
        exit 1
    fi
    declare -A S1_PROBE_PIDS=()
    for topo in single_soc single_ep dual_c2c dual_pcie quad_pcie_sw quad_pcie_cascade; do
        timeout -k 5 30 env LD_LIBRARY_PATH="${SIM_DIR}:${LLAMA_BIN}:${LD_LIBRARY_PATH:-}" \
            GGML_BACKEND_PATH="${PLUGIN_SO}" LD_PRELOAD="${SIM_SO}" \
            CV84X6_SIM_TOPO="${topo}" CV84X6_SIM_EXEC_MODE=timing_only CV84X6_SIM_CUDA=0 \
            "${LLAMA_BIN}/llama-cli" --list-devices < /dev/null > "${TMP_WORK}/probe_${topo}.out" 2>&1 &
        S1_PROBE_PIDS["${topo}"]=$!
    done
    for topo in single_soc single_ep dual_c2c dual_pcie quad_pcie_sw quad_pcie_cascade; do
        exp_devs=1
        [[ "${topo}" == dual_* ]] && exp_devs=2
        [[ "${topo}" == quad_* ]] && exp_devs=4
        rc=0
        wait "${S1_PROBE_PIDS[${topo}]}" || rc=$?
        PROBE_OUT="$(cat "${TMP_WORK}/probe_${topo}.out")"
        if [[ ${rc} -ne 0 ]]; then
            echo "ERROR: $topo probe failed (rc=${rc})" >&2
            echo "${PROBE_OUT}" >&2
            exit 1
        fi
        found_devs="$(awk '$1 == "CV84X6:" {print "CV84X6:0:"} $1 ~ /^CV84X6:[0-9]+:$/ {print $1}' <<< "$PROBE_OUT" | sort)"
        expected="$(for ((d=0; d<exp_devs; ++d)); do echo "CV84X6:$d:"; done)"
        if [[ "$found_devs" != "$expected" ]]; then
            echo "ERROR: $topo: expected $exp_devs distinct CV84X6 devices" >&2
            echo "${PROBE_OUT}" >&2
            exit 1
        fi
        echo "  [OK] llama-cli --list-devices (${topo}): ${exp_devs} device lines"
    done
    echo "[PASS] S1 unit tests and six topology probes"
else
    echo "[PASS] S1 unit tests"
    echo "[SKIP] S1 device probes require --llama-bin"
    skipped=1
fi

# ---------------------------------------------------------------------------
# [S2] CUDA vs CPU Parity Gate
# ---------------------------------------------------------------------------
echo "--- [S2] CUDA vs CPU Parity Gate ---"
CUDA_TEST="${SIM_DIR}/test_sim_cuda_parity"
if [[ ! -x "${CUDA_TEST}" ]]; then
    echo "ERROR: missing ${CUDA_TEST}" >&2
    exit 1
fi
CV84X6_SIM_CUDA=0 "$CUDA_TEST" | tee "$TMP_WORK/cpu.log"
grep -q 'Backend init: active=0 ' "$TMP_WORK/cpu.log"
have_cuda=0
if [[ "$SKIP_CUDA" -eq 0 ]]; then
    "$CUDA_TEST" | tee "$TMP_WORK/cuda.log"
    if grep -q 'Backend init: active=1 ' "$TMP_WORK/cuda.log"; then
        grep -q 'Speedup=' "$TMP_WORK/cuda.log"
        have_cuda=1
    fi
fi
if [[ $have_cuda -eq 1 ]]; then
    echo "[PASS] S2 CUDA parity, speedup and CPU fallback"
else
    echo "[PASS] S2 CPU fallback"
    echo "[SKIP] S2 GPU parity and speedup (disabled or unavailable)"
    skipped=1
fi

if [[ "$SKIP_MODELS" -eq 1 || -z "$MODEL_DIR" || -z "$LLAMA_BIN" ]]; then
    echo "[SKIP] S3+S4 require real models and llama binaries"
    exit 0
fi

# An idle device also prints fallback=0. Require a real graph and check every
# stats line, including those for other devices, for CPU fallback.
check_npu_stats() {
    # The llama logger can write a timestamp immediately before the plugin
    # prints its stats on the same stderr line.
    if ! awk '/\[cv84x6-ggml-stats\]/ {
        sub(/^.*\[cv84x6-ggml-stats\]/, "")
        if ($0 !~ / fallback=0( |$)/ || $0 !~ / mode=npu( |$)/ || $0 !~ / cpu_fallback_ops=0( |$)/) bad=1
        if (/ graphs=[1-9]/ && / multi_fullnet=[1-9]/) active=1
    } END {exit (bad || !active)}' "$1"; then
        echo "ERROR: expected real NPU launches with zero fallback" >&2
        tail -n 30 "$1" >&2
        exit 1
    fi
}

# ---------------------------------------------------------------------------
# [S3] 1/2/4-Chip Real-Model Functional & Poison Regression
# ---------------------------------------------------------------------------
echo "--- [S3] 1/2/4-Chip Functional & Poison Regression ---"
M06="${MODEL_DIR}/Qwen3-0.6B-Q4_K_M.gguf"
COMP_BIN="${LLAMA_BIN}/llama-completion"
if [[ -f "${M06}" && -x "${COMP_BIN}" ]]; then
    reference=gold
    completion_args=(-p "The capital of France is" -n 8)
    run_greedy() {
        local label="$1" backend="$2" topo="$3" parallel="$4" poison="$5"
        shift 5
        local log="$TMP_WORK/$label.log" out="$TMP_WORK/$label.out" report="$TMP_WORK/$label.json"
        local -a opts=("CV84X6_SIM_TOPO=$topo" "CV84X6_SIM_EXEC_MODE=full_$backend")
        if [[ "$backend" == cuda ]]; then opts+=(CV84X6_SIM_CUDA=1); else opts+=(CV84X6_SIM_CUDA=0); fi
        if [[ -n "$parallel" ]]; then opts+=("CV84X6_MULTI_MODE=$parallel"); fi
        if [[ "$poison" == 1 ]]; then
            opts+=(CV84X6_SIM_POISON=1 CV84X6_POISON_ION_MIB=1024 CV84X6_GGML_DEBUG=1)
        fi
        if ! timeout -k 10 300 env LD_LIBRARY_PATH="$SIM_DIR:$LLAMA_BIN:${LD_LIBRARY_PATH:-}" \
            GGML_BACKEND_PATH="$PLUGIN_SO" LD_PRELOAD="$SIM_SO" CV84X6_SIM_REPORT_JSON="$report" \
            CV84X6_GGML_STATS=1 "${opts[@]}" "$@" "$COMP_BIN" -m "$M06" -no-cnv "${completion_args[@]}" \
            --temp 0 --seed 42 -fa 1 -lm none --no-display-prompt < /dev/null >"$out" 2>"$log" ||
           ! grep -q '[^[:space:]]' "$out"; then
            echo "ERROR: $label failed or returned empty output" >&2
            tail -n 30 "$log" >&2
            exit 1
        fi
        check_npu_stats "$log"
        if [[ "$poison" == 1 ]]; then
            for d in 0 1 2 3; do
                if ! grep -Fq "poisoned and released 1024.0 MiB ION on dev=$d " "$log"; then
                    echo "ERROR: $label missing 1024 MiB poison on dev=$d" >&2
                    exit 1
                fi
            done
        fi
        python3 - "$report" "$topo" "$backend" "$parallel" "$@" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
gpu = sys.argv[3] == "cuda"
kernels = d["counters"]["cuda_kernels_launched"]
cdma = d["counters"]["cdma_cmds"]
want_cdma = ("CV84X6_PP_C2C=1" in sys.argv[5:] or
             (sys.argv[4] == "tp" and "CV84X6_C2C_ALLREDUCE=0" not in sys.argv[5:]))
if type(cdma) is not int or cdma < 0 or (cdma > 0) != want_cdma:
    sys.exit("ERROR: unexpected CDMA execution path")
if (d["topology"] != sys.argv[2] or d["exec_mode"] != "full_" + sys.argv[3] or
        type(d["total_launches"]) is not int or d["total_launches"] <= 0 or d["cuda_active"] is not gpu or
        type(kernels) is not int or (kernels <= 0 if gpu else kernels != 0)):
    sys.exit("ERROR: requested simulator mode or kernel execution not observed")
PYEOF
        if [[ "$label" != "$reference" ]]; then
            cmp "$TMP_WORK/$reference.out" "$out" || { echo "ERROR: $label greedy mismatch" >&2; exit 1; }
            echo "  [OK] $label: EXACT_MATCH (fallback=0)"
        fi
    }

    run_greedy gold cpu single_soc "" 0
    printf '  [GOLD] single_soc CPU: '
    cat "$TMP_WORK/gold.out"
    echo
    backends=(cpu)
    if [[ $have_cuda -eq 1 ]]; then backends+=(cuda); fi
    for backend in "${backends[@]}"; do
        run_greedy "${backend}_dual_c2c_tp2" "$backend" dual_c2c tp 0 CV84X6_C2C_ALLREDUCE=1
        run_greedy "${backend}_dual_c2c_tp2_c2c0" "$backend" dual_c2c tp 0 CV84X6_C2C_ALLREDUCE=0
        run_greedy "${backend}_dual_c2c_pp2" "$backend" dual_c2c pp 0
        run_greedy "${backend}_quad_sw_tp4" "$backend" quad_pcie_sw tp 0
        run_greedy "${backend}_quad_cas_tp4_poison" "$backend" quad_pcie_cascade tp 1
        run_greedy "${backend}_quad_cas_pp4_poison" "$backend" quad_pcie_cascade pp 1
    done

    # Split prefill changes the selected output rows between micro-batches.
    # Exercise the synchronous PP path after the pipeline has been created.
    reference=split_gold
    completion_args=(-b 128 -ub 16 -n 2 -p "Answer the following question using only the name of a city. For example, the capital of Italy is Rome. The capital of France is")
    run_greedy "$reference" cpu single_soc "" 0
    for backend in "${backends[@]}"; do
        run_greedy "${backend}_split_pp2_sync" "$backend" dual_c2c pp 0 CV84X6_NO_PP_ASYNC=1
        run_greedy "${backend}_split_pp2_c2c" "$backend" dual_c2c pp 0 CV84X6_PP_C2C=1
        run_greedy "${backend}_split_pp4" "$backend" quad_pcie_sw pp 0
    done
    echo "[PASS] S3 1/2/4-chip functional & poison regression passed"
else
    skipped=1
    echo "  [SKIP] S3: ${M06} or ${COMP_BIN} not present"
fi

# ---------------------------------------------------------------------------
# [S4] Calibration timing (5%, except 10% for 4B TP2 C2C-off prefill)
# ---------------------------------------------------------------------------
echo "--- [S4] Calibration timing (5%, except 10% for 4B TP2 C2C-off prefill) ---"
M4B="${MODEL_DIR}/Qwen3.5-4B-Q4_K_M.gguf"
if [[ -f "${M4B}" && -x "${LLAMA_BIN}/llama-bench" ]]; then
    check_timing() {
        local model_path="$1" label="$2" ub="$3" ref_pp="$4" ref_tg="$5" max_pp_err="$6" max_tg_err="$7"; shift 7
        local rep="${TMP_WORK}/s4_${label}.json"
        local log="$TMP_WORK/s4_${label}.log" topo="${1#CV84X6_SIM_TOPO=}"
        if ! timeout -k 10 240 env LD_LIBRARY_PATH="${SIM_DIR}:${LLAMA_BIN}:${LD_LIBRARY_PATH:-}" \
            GGML_BACKEND_PATH="${PLUGIN_SO}" LD_PRELOAD="${SIM_SO}" \
            CV84X6_GGML_STATS=1 CV84X6_SIM_CUDA=0 CV84X6_SIM_EXEC_MODE=timing_only CV84X6_SIM_REPORT_JSON="${rep}" "$@" \
            "${LLAMA_BIN}/llama-bench" \
            -m "${model_path}" -p 512 -n 4 -r 1 -fa 1 -lm none -b 2048 -ub "${ub}" >/dev/null 2>"$log"; then
            tail -n 30 "$log" >&2
            exit 1
        fi
        check_npu_stats "$log"
        python3 - "${label}" "${rep}" "${ref_pp}" "${ref_tg}" "${max_pp_err}" "${max_tg_err}" "$topo" << 'PYEOF'
import json, math, sys
label, rep = sys.argv[1], sys.argv[2]
rpp, rtg = float(sys.argv[3]), float(sys.argv[4])
mpp, mtg = float(sys.argv[5]), float(sys.argv[6])
d = json.load(open(rep))
pp, tg = d["predicted_prefill_tps"], d["predicted_decode_tps"]
if (d["exec_mode"] != "timing_only" or d["topology"] != sys.argv[7] or
        type(d["total_launches"]) is not int or d["total_launches"] <= 0 or
        not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in (rpp, rtg, pp, tg))):
    sys.exit(f"ERROR: [{label}] invalid timing report")
epp = abs(pp - rpp) / rpp * 100.0
etg = abs(tg - rtg) / rtg * 100.0
print(f"  [{label:22s}] pp={pp:7.2f} vs {rpp:7.2f} (err={epp:4.2f}%) | tg={tg:6.2f} vs {rtg:6.2f} (err={etg:4.2f}%)")
if epp > mpp or etg > mtg:
    print(f"ERROR: [{label}] exceeded calibration threshold ({mpp}%/{mtg}%)!", file=sys.stderr)
    sys.exit(1)
PYEOF
    }

    check_timing "${M4B}" "q35_4b_soc_4c"      512  2272.90 34.92 5.0 5.0 CV84X6_SIM_TOPO=single_soc
    check_timing "${M4B}" "q35_4b_ep_4c"       512  2143.74 34.07 5.0 5.0 CV84X6_SIM_TOPO=single_ep
    check_timing "${M4B}" "q35_4b_tp2_c2c1"    512  3201.84 61.21 5.0 5.0 CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=tp
    check_timing "${M4B}" "q35_4b_tp2_c2c0"    512  1973.32 27.50 10.0 5.0 CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=tp CV84X6_C2C_ALLREDUCE=0
    check_timing "${M4B}" "q35_4b_pp2_ub2k"    2048 2967.74 33.59 5.0 5.0 CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=pp

    M27B="${MODEL_DIR}/Qwen3.8-27B-UD-Q4_K_M.gguf"
    if [[ -f "${M27B}" ]]; then
        check_timing "${M27B}" "q38_27b_tp2_c2c0"    512  566.35 7.67 5.0 5.0 CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=tp CV84X6_C2C_ALLREDUCE=0
        check_timing "${M27B}" "q38_27b_tp2_hostxfer" 512 302.36 6.84 5.0 5.0 CV84X6_SIM_TOPO=dual_pcie CV84X6_MULTI_MODE=tp CV84X6_FORCE_HOST_XFER=1
        check_timing "${M27B}" "q38_27b_pp2_ub2k"    2048 620.28 5.86 5.0 5.0 CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=pp
    else
        skipped=1
        echo "[SKIP] S4 additional anchors require the 27B model"
    fi
    echo "[PASS] S4 calibration checks for available models"
else
    skipped=1
    echo "  [SKIP] S4: ${M4B} not present"
fi

if [[ $skipped -eq 0 ]]; then
    echo "=== CV84X6 Simulator Selftest Suite ALL PASSED ==="
else
    echo "=== Simulator checks completed with skips ==="
fi
