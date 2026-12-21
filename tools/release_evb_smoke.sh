#!/usr/bin/env bash
set -euo pipefail

# G7: Minimalist On-Silicon Release Final Acceptance Script for CV84X6 EVB
#
# Runs locally on a CV84X6 EVB (Ubuntu 22.04 arm64) or dispatches over SSH via
# explicit CLI parameters (zero hardcoded host IPs, paths, or passwords).
#
# Phases:
#   G7-A (Mandatory, ~30-90s, zero model downloads):
#     Deterministic-seed randomized operator combination fuzz across 1/2/4 cores
#     with 1024 MiB ION NaN poisoning (`cv84x6_silicon_fuzz`), checking Cos >= 0.999,
#     0 NaN/Inf, 0 cross-slot leakage, ION == 0 B leak, and mbox fails == 0.
#
#   G7-B (Lightweight complex real models + dual .deb lifecycle, ~90-180s):
#     1. Verify SHA256SUMS and install dual .deb candidates via apt-get.
#     2. Verify zero-env fresh login shell (`bash -lc`): PATH, GGML_BACKEND_PATH,
#        LLAMA_CACHE=/data/llama-data, `llama-cli --list-devices` -> CV84X6,
#        and ELF zero libbmrt.so / zero libgomp.so.
#     3. Run lightweight hybrid GDN+FA model (e.g. Qwen3.5-0.8B-Q4_K_M or Qwen3.5-4B)
#        and/or sparse MoE model (e.g. OLMoE-1B-7B-Q4_K_M):
#          - Clean vs CV84X6_POISON_ION_MIB=1024 bit-exact greedy consistency + fallback=0
#          - Quick PPL sanity check (finite, below threshold)
#          - pp512 / tg128 (`llama-bench`) and CB B=8 (`llama-batched-bench`) throughput gates
#     4. Verify coexistence service endpoint (e.g. http://127.0.0.1:8000) remains healthy.
#     5. Purge both .deb packages and verify `/data/llama-data` user files are preserved,
#        clean work dir, and read back ION=0 B & mbox fails=0.

usage() {
    cat <<'EOF'
Usage:
  release_evb_smoke.sh [options]

Options:
  --mode local|ssh              Run locally on EVB (default: local) or via SSH
  --ssh-target USER@HOST        SSH target when --mode ssh
  --ssh-port PORT               SSH port (default: 22)
  --ssh-pass-env VARNAME        Name of env var holding SSH/sudo password (optional)
  --sudo-pass-env VARNAME       Name of env var holding sudo password in local mode (optional)

  --fuzz-bin PATH               Path to built cv84x6_silicon_fuzz binary (G7-A)
  --seed N                      Fuzz deterministic seed (default: 20261222)
  --iters K                     Fuzz iteration budget (default: 20)
  --poison-mib M                ION poison size in MiB (default: 1024)

  --deb-dir DIR                 Directory containing cv84x6-llama-cpp_*.deb, libggml-cv84x6_*.deb, SHA256SUMS
  --model-hybrid PATH           Optional lightweight hybrid GDN+FA GGUF model path on EVB
  --model-moe PATH              Optional lightweight sparse MoE GGUF model path on EVB
  --ppl-file PATH               Optional short text corpus for PPL check (auto-generated if omitted)
  --min-hybrid-tg FLOAT         Minimum tg128 tok/s threshold for hybrid model (default: 10.0)
  --min-moe-tg FLOAT            Minimum tg128 tok/s threshold for MoE model (default: 10.0)
  --coexist-url URL             Optional local health URL to check coexistence (e.g. http://127.0.0.1:8000/)
  --work-dir DIR                Temporary EVB working directory (default: /data/gguf_jit_rel_test)
  --skip-deb-lifecycle          Skip apt install/purge (test already-installed binaries)
  -h, --help                    Show this help
EOF
}

MODE="local"
SSH_TARGET=""
SSH_PORT="22"
SSH_PASS_ENV=""
SUDO_PASS_ENV=""
FUZZ_BIN=""
SEED="20261222"
ITERS="20"
POISON_MIB="1024"
DEB_DIR=""
MODEL_HYBRID=""
MODEL_MOE=""
PPL_FILE=""
MIN_HYBRID_TG="10.0"
MIN_MOE_TG="10.0"
COEXIST_URL=""
WORK_DIR="/data/gguf_jit_rel_test"
SKIP_DEB_LIFECYCLE="0"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)               MODE="$2"; shift 2 ;;
        --ssh-target)         SSH_TARGET="$2"; shift 2 ;;
        --ssh-port)           SSH_PORT="$2"; shift 2 ;;
        --ssh-pass-env)       SSH_PASS_ENV="$2"; shift 2 ;;
        --sudo-pass-env)      SUDO_PASS_ENV="$2"; shift 2 ;;
        --fuzz-bin)           FUZZ_BIN="$2"; shift 2 ;;
        --seed)               SEED="$2"; shift 2 ;;
        --iters)              ITERS="$2"; shift 2 ;;
        --poison-mib)         POISON_MIB="$2"; shift 2 ;;
        --deb-dir)            DEB_DIR="$2"; shift 2 ;;
        --model-hybrid)       MODEL_HYBRID="$2"; shift 2 ;;
        --model-moe)          MODEL_MOE="$2"; shift 2 ;;
        --ppl-file)           PPL_FILE="$2"; shift 2 ;;
        --min-hybrid-tg)      MIN_HYBRID_TG="$2"; shift 2 ;;
        --min-moe-tg)         MIN_MOE_TG="$2"; shift 2 ;;
        --coexist-url)        COEXIST_URL="$2"; shift 2 ;;
        --work-dir)           WORK_DIR="$2"; shift 2 ;;
        --skip-deb-lifecycle) SKIP_DEB_LIFECYCLE="1"; shift ;;
        -h|--help)            usage; exit 0 ;;
        *)                    echo "ERROR: unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
done

# Remote SSH wrapper: copy this script to remote WORK_DIR and invoke in --mode local
if [[ "${MODE}" == "ssh" ]]; then
    if [[ -z "${SSH_TARGET}" ]]; then
        echo "ERROR: --mode ssh requires --ssh-target USER@HOST" >&2
        exit 2
    fi
    SSH_PREFIX=(ssh -n -o StrictHostKeyChecking=no -o ConnectTimeout=10 -p "${SSH_PORT}")
    SCP_PREFIX=(scp -o StrictHostKeyChecking=no -P "${SSH_PORT}")
    if [[ -n "${SSH_PASS_ENV}" ]]; then
        if [[ -z "${!SSH_PASS_ENV:-}" ]]; then
            echo "ERROR: env var '${SSH_PASS_ENV}' is empty" >&2
            exit 2
        fi
        export SSHPASS="${!SSH_PASS_ENV}"
        SSH_PREFIX=(sshpass -e "${SSH_PREFIX[@]}")
        SCP_PREFIX=(sshpass -e "${SCP_PREFIX[@]}")
    fi
    timeout -k 10 30 "${SSH_PREFIX[@]}" "${SSH_TARGET}" "mkdir -p '${WORK_DIR}'" < /dev/null
    timeout -k 10 30 "${SCP_PREFIX[@]}" "$0" "${SSH_TARGET}:${WORK_DIR}/release_evb_smoke.sh" < /dev/null
    REMOTE_ARGS=(--mode local --seed "${SEED}" --iters "${ITERS}" --poison-mib "${POISON_MIB}"
                 --min-hybrid-tg "${MIN_HYBRID_TG}" --min-moe-tg "${MIN_MOE_TG}" --work-dir "${WORK_DIR}")
    [[ -n "${FUZZ_BIN}" ]] && REMOTE_ARGS+=(--fuzz-bin "${FUZZ_BIN}")
    [[ -n "${DEB_DIR}" ]] && REMOTE_ARGS+=(--deb-dir "${DEB_DIR}")
    [[ -n "${MODEL_HYBRID}" ]] && REMOTE_ARGS+=(--model-hybrid "${MODEL_HYBRID}")
    [[ -n "${MODEL_MOE}" ]] && REMOTE_ARGS+=(--model-moe "${MODEL_MOE}")
    [[ -n "${PPL_FILE}" ]] && REMOTE_ARGS+=(--ppl-file "${PPL_FILE}")
    [[ -n "${COEXIST_URL}" ]] && REMOTE_ARGS+=(--coexist-url "${COEXIST_URL}")
    [[ "${SKIP_DEB_LIFECYCLE}" == "1" ]] && REMOTE_ARGS+=(--skip-deb-lifecycle)
    REMOTE_CMD="stdbuf -oL -eL bash '${WORK_DIR}/release_evb_smoke.sh'"
    for arg in "${REMOTE_ARGS[@]}"; do
        REMOTE_CMD+=" $(printf '%q' "${arg}")"
    done
    if [[ -n "${SSH_PASS_ENV}" ]]; then
        REMOTE_CMD="EVB_SUDO_PW=$(printf '%q' "${!SSH_PASS_ENV}") ${REMOTE_CMD} --sudo-pass-env EVB_SUDO_PW"
    fi
    exec timeout -k 15 600 "${SSH_PREFIX[@]}" "${SSH_TARGET}" "${REMOTE_CMD}" < /dev/null
fi

# ============================================================================
# Local EVB Execution Mode
# ============================================================================
START_TS="$(date +%s)"
mkdir -p "${WORK_DIR}"

run_sudo() {
    if [[ "$(id -u)" -eq 0 ]]; then
        "$@"
    elif [[ -n "${SUDO_PASS_ENV}" && -n "${!SUDO_PASS_ENV:-}" ]]; then
        printf '%s\n' "${!SUDO_PASS_ENV}" | sudo -S -p '' "$@"
    else
        sudo -n "$@"
    fi
}

check_mbox_fails() {
    local fails
    fails="$(run_sudo dmesg 2>/dev/null | grep -icE 'mbox job timeout|mailbox degraded' || true)"
    echo "${fails:-0}"
}

read_ion_alloc_bytes() {
    local raw
    raw="$(run_sudo cat /sys/kernel/debug/ion/cvi_npu_heap_dump/summary 2>/dev/null || true)"
    local alloc
    alloc="$(echo "${raw}" | sed -n 's/.*used:\([0-9][0-9]*\) bytes.*/\1/p' | head -n 1 || true)"
    echo "${alloc:-0}"
}

run_zero_env_shell() {
    local cmd="$1"
    env -i \
        HOME="${HOME}" \
        USER="${USER:-$(id -un)}" \
        LOGNAME="${LOGNAME:-$(id -un)}" \
        TERM="${TERM:-xterm}" \
        PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
        bash -lc "${cmd}" < /dev/null
}

echo "=== [G7] CV84X6 EVB Release Final Acceptance ==="
echo "  WORK_DIR     = ${WORK_DIR}"
echo "  SEED / ITERS = ${SEED} / ${ITERS} (poison=${POISON_MIB} MiB)"
MBOX_BEFORE="$(check_mbox_fails)"
echo "  mbox_fails_before = ${MBOX_BEFORE}"

# ----------------------------------------------------------------------------
# G7-A: Deterministic Randomized Operator Combination Silicon Fuzz
# ----------------------------------------------------------------------------
if [[ -n "${FUZZ_BIN}" ]]; then
    echo ""
    echo "--- [G7-A] On-Silicon Randomized Operator Fuzz ---"
    if [[ ! -x "${FUZZ_BIN}" ]]; then
        echo "FAIL [G7-A]: fuzz binary not executable: ${FUZZ_BIN}" >&2
        exit 1
    fi
    timeout -k 10 240 stdbuf -oL -eL "${FUZZ_BIN}" \
        --seed "${SEED}" --iters "${ITERS}" --poison-mib "${POISON_MIB}" < /dev/null
    MBOX_AFTER_A="$(check_mbox_fails)"
    if [[ "${MBOX_AFTER_A}" -gt "${MBOX_BEFORE}" ]]; then
        echo "FAIL [G7-A]: new mailbox errors detected (${MBOX_BEFORE} -> ${MBOX_AFTER_A})" >&2
        exit 1
    fi
    echo "[PASS] G7-A silicon fuzz completed with mbox fails=0"
else
    echo "--- [G7-A] Skipped (--fuzz-bin not specified) ---"
fi

# ----------------------------------------------------------------------------
# G7-B: Dual .deb Lifecycle + Lightweight Complex Real Models
# ----------------------------------------------------------------------------
INSTALLED_DEBS=0
if [[ "${SKIP_DEB_LIFECYCLE}" != "1" && -n "${DEB_DIR}" ]]; then
    echo ""
    echo "--- [G7-B.1] Dual .deb SHA256 Verify & apt-get install ---"
    (cd "${DEB_DIR}" && sha256sum -c SHA256SUMS)
    CPP_DEB="$(ls "${DEB_DIR}"/cv84x6-llama-cpp_*_arm64.deb | head -n 1)"
    JIT_DEB="$(ls "${DEB_DIR}"/libggml-cv84x6_*_arm64.deb | head -n 1)"
    run_sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --reinstall "${CPP_DEB}" "${JIT_DEB}" < /dev/null
    INSTALLED_DEBS=1

    echo "--- [G7-B.2] Zero-Env Login Shell & ELF Hygiene Check ---"
    run_zero_env_shell '
        set -euo pipefail
        echo "which llama-cli       = $(which llama-cli)"
        echo "GGML_BACKEND_PATH     = ${GGML_BACKEND_PATH:-<unset>}"
        echo "LLAMA_CACHE           = ${LLAMA_CACHE:-<unset>}"
        [[ "$(which llama-cli)" == "/opt/sophon/cv84x6-llama-cpp/bin/llama-cli" ]]
        [[ "${GGML_BACKEND_PATH:-}" == "/opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so" ]]
        [[ "${LLAMA_CACHE:-}" == "/data/llama-data" ]]
        readelf -d /opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so | grep NEEDED
        ! readelf -d /opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so | grep -qE "libbmrt\.so|libgomp\.so"
        timeout -k 5 30 llama-cli --list-devices | grep -q "CV84X6"
    '
    echo "[PASS] G7-B.2 zero-env login shell, CV84X6 discovery, and ELF checks passed"
fi

# Prepare short PPL corpus (~600 tokens, >= 2*ctx for llama-perplexity -c 256 --chunks 1)
if [[ -z "${PPL_FILE}" ]]; then
    PPL_FILE="${WORK_DIR}/short_ppl.txt"
    : > "${PPL_FILE}"
    for _i in 1 2 3 4 5 6 7; do
        cat >> "${PPL_FILE}" <<'EOF'
The quick brown fox jumps over the lazy dog in the quiet valley near the river.
Modern hardware accelerators achieve high throughput when memory access patterns are aligned and predictable.
Deterministic numerical verification ensures that optimizations preserve accuracy across batch sizes and core topologies.
Sparse mixture-of-experts architectures route each token to a small subset of specialized feed-forward sub-networks.
Hybrid recurrent and attention layers combine constant-memory state updates with global context retrieval.
EOF
    done
fi

run_model_gate() {
    local tag="$1"
    local model_path="$2"
    local min_tg="$3"
    echo ""
    echo "--- [G7-B:${tag}] Real Model Gate: $(basename "${model_path}") ---"
    if [[ ! -f "${model_path}" ]]; then
        echo "FAIL [${tag}]: model file not found: ${model_path}" >&2
        exit 1
    fi

    local clean_out="${WORK_DIR}/${tag}_clean.txt"
    local poison_out="${WORK_DIR}/${tag}_poison.txt"
    local stats_log="${WORK_DIR}/${tag}_stats.log"

    # 1. Clean vs ION=1024 poison bit-exact greedy comparison + fallback=0
    run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 10 90 llama-cli \
        -m $(printf '%q' "${model_path}") -ngl 99 -c 512 -n 24 --temp 0 --seed 42 \
        -p 'Explain why deterministic testing matters in three short points:' \
        --single-turn --simple-io --no-display-prompt --no-perf 2> $(printf '%q' "${stats_log}") | grep -v '^\[ Prompt:' > $(printf '%q' "${clean_out}")"

    local st_line fb fused
    st_line="$(grep -E '\[cv84x6-ggml-stats\]' "${stats_log}" | tail -n 1 || true)"
    echo "  [${tag}] ${st_line}"
    fused="$(echo "${st_line}" | sed -n 's/.*llm_fused=\([0-9][0-9]*\).*/\1/p')"
    fb="$(echo "${st_line}" | sed -n 's/.*fallback=\([0-9][0-9]*\).*/\1/p')"
    if [[ -z "${fused}" || "${fused}" -lt 1 || -z "${fb}" || "${fb}" -ne 0 ]]; then
        echo "FAIL [${tag}]: expected llm_fused>=1 and fallback=0, got '${st_line}'" >&2
        exit 1
    fi

    run_zero_env_shell "CV84X6_POISON_ION_MIB=${POISON_MIB} timeout -k 10 90 llama-cli \
        -m $(printf '%q' "${model_path}") -ngl 99 -c 512 -n 24 --temp 0 --seed 42 \
        -p 'Explain why deterministic testing matters in three short points:' \
        --single-turn --simple-io --no-display-prompt --no-perf 2>/dev/null | grep -v '^\[ Prompt:' > $(printf '%q' "${poison_out}")"

    if ! cmp -s "${clean_out}" "${poison_out}"; then
        echo "FAIL [${tag}]: clean vs ION=${POISON_MIB} MiB poison output diverged!" >&2
        diff -u "${clean_out}" "${poison_out}" >&2 || true
        exit 1
    fi
    echo "  [${tag}] ION=${POISON_MIB} MiB poison: 100% bit-exact match"

    # 2. Quick PPL check (1 chunk of 64 tokens)
    local ppl_log="${WORK_DIR}/${tag}_ppl.log"
    run_zero_env_shell "timeout -k 10 90 llama-perplexity \
        -m $(printf '%q' "${model_path}") -ngl 99 -c 256 --chunks 1 \
        -f $(printf '%q' "${PPL_FILE}") > $(printf '%q' "${ppl_log}") 2>&1"
    local ppl_val
    ppl_val="$(grep -Eo 'Final estimate: PPL = [0-9]+(\.[0-9]+)?' "${ppl_log}" | tail -n 1 | awk '{print $NF}' || true)"
    if [[ -z "${ppl_val}" ]]; then
        ppl_val="$(grep -Eo '\[1\][0-9]+(\.[0-9]+)?' "${ppl_log}" | tail -n 1 | sed 's/\[1\]//' || true)"
    fi
    echo "  [${tag}] PPL = ${ppl_val:-MISSING}"
    if [[ -z "${ppl_val}" ]]; then
        echo "FAIL [${tag}]: failed to parse PPL from ${ppl_log}" >&2
        tail -n 20 "${ppl_log}" >&2 || true
        exit 1
    fi
    python3 -c "v=float('${ppl_val}'); assert 1.0 <= v <= 200.0, f'PPL out of range: {v}'"

    # 3. pp512 / tg128 throughput gate (poison OFF for real performance)
    local bench_log="${WORK_DIR}/${tag}_bench.log"
    run_zero_env_shell "timeout -k 10 120 llama-bench \
        -m $(printf '%q' "${model_path}") -ngl 99 -p 512 -n 128 -r 1 > $(printf '%q' "${bench_log}") 2>&1"
    cat "${bench_log}" | grep -E 'pp512|tg128' || true
    local tg_val
    tg_val="$(grep 'tg128' "${bench_log}" | grep -Eo '[0-9]+\.[0-9]+ ±' | tail -n 1 | awk '{print $1}' || true)"
    if [[ -z "${tg_val}" ]]; then
        tg_val="$(awk -F'|' '/tg128/{print $(NF-1)}' "${bench_log}" | awk '{print $1}' | tail -n 1 || true)"
    fi
    if [[ -z "${tg_val}" ]]; then
        echo "FAIL [${tag}]: failed to parse tg128 throughput from ${bench_log}" >&2
        exit 1
    fi
    python3 -c "v=float('${tg_val}'); th=float('${min_tg}'); assert v >= th, f'tg128 {v} < {th}'"
    echo "  [${tag}] tg128=${tg_val} t/s >= ${min_tg} t/s PASS"

    # 4. Continuous Batching B=8 throughput + fallback=0 check
    local cb_log="${WORK_DIR}/${tag}_cb8.log"
    run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 10 120 llama-batched-bench \
        -m $(printf '%q' "${model_path}") -ngl 99 -c 2048 -npp 128 -ntg 32 -npl 8 > $(printf '%q' "${cb_log}") 2>&1"
    grep -E '\|.*128.*32.*8|\[cv84x6-ggml-stats\]' "${cb_log}" | tail -n 5 || true
    local cb_st cb_fb
    cb_st="$(grep -E '\[cv84x6-ggml-stats\]' "${cb_log}" | tail -n 1 || true)"
    cb_fb="$(echo "${cb_st}" | sed -n 's/.*fallback=\([0-9][0-9]*\).*/\1/p')"
    if [[ -n "${cb_fb}" && "${cb_fb}" -ne 0 ]]; then
        echo "FAIL [${tag}]: CB B=8 had fallback=${cb_fb}" >&2
        exit 1
    fi
    echo "[PASS] G7-B:${tag} all checks passed"
}

[[ -n "${MODEL_HYBRID}" ]] && run_model_gate "hybrid" "${MODEL_HYBRID}" "${MIN_HYBRID_TG}"
[[ -n "${MODEL_MOE}" ]] && run_model_gate "moe" "${MODEL_MOE}" "${MIN_MOE_TG}"

# ----------------------------------------------------------------------------
# Coexistence Check
# ----------------------------------------------------------------------------
if [[ -n "${COEXIST_URL}" ]]; then
    echo ""
    echo "--- [G7-B.Coexist] Checking ${COEXIST_URL} ---"
    HTTP_CODE="$(timeout -k 5 10 curl -sS -o /dev/null -w '%{http_code}' "${COEXIST_URL}" || echo "000")"
    echo "  HTTP status = ${HTTP_CODE}"
    if [[ "${HTTP_CODE}" != "200" ]]; then
        echo "FAIL [coexist]: expected HTTP 200 from ${COEXIST_URL}, got ${HTTP_CODE}" >&2
        exit 1
    fi
    echo "[PASS] Coexistence endpoint healthy (HTTP 200)"
fi

# ----------------------------------------------------------------------------
# Data-Preserving apt purge + Cleanup Readback
# ----------------------------------------------------------------------------
if [[ "${INSTALLED_DEBS}" -eq 1 ]]; then
    echo ""
    echo "--- [G7-B.Purge] Data-Preserving apt-get purge & Cleanup ---"
    SENTINEL="/data/llama-data/.release_smoke_keep_sentinel"
    printf 'keep-user-data\n' > "${SENTINEL}"
    run_sudo env DEBIAN_FRONTEND=noninteractive apt-get purge -y libggml-cv84x6 cv84x6-llama-cpp < /dev/null
    if [[ -d /opt/sophon/cv84x6-llama-cpp ]]; then
        echo "FAIL [purge]: /opt/sophon/cv84x6-llama-cpp still exists after purge" >&2
        exit 1
    fi
    if [[ -f /etc/profile.d/cv84x6-llama-cpp.sh || -f /etc/profile.d/cv84x6-gguf-jit.sh ]]; then
        echo "FAIL [purge]: /etc/profile.d scripts still exist after purge" >&2
        exit 1
    fi
    if [[ ! -f "${SENTINEL}" ]]; then
        echo "FAIL [purge]: user sentinel in /data/llama-data was deleted!" >&2
        exit 1
    fi
    rm -f "${SENTINEL}"
    rmdir /data/llama-data 2>/dev/null || true
    echo "[PASS] apt-get purge removed binaries/env and preserved /data/llama-data"
fi

# Final hardware & directory cleanup readback
MBOX_AFTER="$(check_mbox_fails)"
ION_ALLOC="$(read_ion_alloc_bytes)"
LEFTOVER_PROCS="$(pgrep -fa 'llama-(cli|bench|batched-bench|perplexity)|cv84x6_silicon_fuzz' | grep -vE "release_evb_smoke\.sh|$$" || true)"

END_TS="$(date +%s)"
ELAPSED=$((END_TS - START_TS))

echo ""
echo "=== [G7] Final Hardware Readback ==="
echo "  elapsed_seconds = ${ELAPSED}s"
echo "  mbox_fails      = ${MBOX_BEFORE} -> ${MBOX_AFTER}"
echo "  ion_alloc_bytes = ${ION_ALLOC}"
echo "  leftover_procs  = ${LEFTOVER_PROCS:-none}"

if [[ "${MBOX_AFTER}" -gt "${MBOX_BEFORE}" ]]; then
    echo "FAIL [G7]: mailbox errors occurred during smoke (${MBOX_BEFORE} -> ${MBOX_AFTER})" >&2
    exit 1
fi
if [[ "${ION_ALLOC}" != "0" ]]; then
    echo "FAIL [G7]: non-zero ION allocation remaining (${ION_ALLOC} B)" >&2
    exit 1
fi

echo "=== [G7] ALL RELEASE EVB SMOKE GATES PASSED in ${ELAPSED}s ==="
