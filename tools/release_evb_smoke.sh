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
#   G7-B (Lightweight complex real models + unified single .deb lifecycle, ~90-180s):
#     1. Verify SHA256SUMS and install unified cv84x6-gguf-jit arm64 .deb via apt-get.
#     2. Verify zero-env fresh login shell (`bash -lc`): PATH for all 3 suites
#        (`llama-cli`, `whisper-cli`, `sd-cli`), GGML_BACKEND_PATH,
#        LLAMA_CACHE=/data/llama-data, `llama-cli --list-devices` -> CV84X6,
#        `whisper-cli --help`, `sd-cli --help`, and ELF zero libbmrt.so / zero libgomp.so
#        on both ABI v3 and ABI v4 plugins.
#     3. Run lightweight hybrid GDN+FA model (e.g. Qwen3.5-0.8B-Q4_K_M or Qwen3.5-4B)
#        and/or sparse MoE model (e.g. OLMoE-1B-7B-Q4_K_M):
#          - Clean vs CV84X6_POISON_ION_MIB=1024 bit-exact greedy consistency + fallback=0
#          - Quick PPL sanity check (finite, below threshold)
#          - pp512 / tg128 (`llama-bench`) and CB B=8 (`llama-batched-bench`) throughput gates
#     4. Verify coexistence service endpoint (e.g. http://127.0.0.1:8000) remains healthy.
#     5. Purge cv84x6-gguf-jit and verify `/data/llama-data` user files are preserved,
#        clean work dir, and read back ION=0 B & mbox fails=0.

usage() {
    cat <<'EOF'
Usage:
  release_evb_smoke.sh [options]

Options:
  --mode local|ssh              Run locally on EVB (default: local) or via SSH
  --ssh-target USER@HOST        SSH target when --mode ssh
  --ssh-port PORT               SSH port (default: 22)
  --ssh-pass-env VARNAME        SSH password variable (sudo via AcceptEnv EVB_SUDO_PW or sudo -n)
  --sudo-pass-env VARNAME       Name of env var holding sudo password in local mode (optional)

  --fuzz-bin PATH               Path to built cv84x6_silicon_fuzz binary (G7-A)
  --allow-skip-g7a              Explicitly run G7-B only (at least one gate required)
  --seed N                      Fuzz deterministic seed (default: 20261222)
  --iters K                     Fuzz iteration budget (default: 20)
  --poison-mib M                ION poison size in MiB (default: 1024)

  --deb-dir DIR                 Directory containing cv84x6-gguf-jit_*_arm64.deb and SHA256SUMS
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

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
ALLOW_SKIP_G7A=0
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
        --allow-skip-g7a)     ALLOW_SKIP_G7A=1; shift ;;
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

fail() {
    echo "FAIL [G7]: $*" >&2
    exit 1
}

[[ "$MODE" == local || "$MODE" == ssh ]] || fail "invalid --mode"
[[ -n "$FUZZ_BIN" || "$ALLOW_SKIP_G7A" == 1 ]] || fail "--fuzz-bin required (or use --allow-skip-g7a)"
[[ "$SEED" =~ ^[0-9]{1,20}$ && "$ITERS" =~ ^[1-9][0-9]{0,9}$ && "$POISON_MIB" =~ ^[1-9][0-9]{0,9}$ &&
   "$ITERS" -lt 2147483647 && "$POISON_MIB" -le 2147483647 ]] ||
    fail "invalid seed, iteration count or poison size"
SEED="$(sed -E 's/^0+([0-9])/\1/' <<< "$SEED")"
# Compare equal-length decimal strings since bash arithmetic is signed.
# shellcheck disable=SC2071
[[ ${#SEED} -lt 20 || "$SEED" < "18446744073709551616" ]] || fail "seed exceeds uint64"
for name in "$SSH_PASS_ENV" "$SUDO_PASS_ENV"; do
    [[ -z "$name" || "$name" =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]] || fail "invalid environment variable name"
done
if [[ -z "$FUZZ_BIN$MODEL_HYBRID$MODEL_MOE" && ( -z "$DEB_DIR" || "$SKIP_DEB_LIFECYCLE" == 1 ) ]]; then
    fail "no executable gates selected"
fi

# Remote SSH wrapper: copy this script to remote WORK_DIR and invoke in --mode local
if [[ "${MODE}" == "ssh" ]]; then
    if [[ -z "${SSH_TARGET}" ]]; then
        echo "ERROR: --mode ssh requires --ssh-target USER@HOST" >&2
        exit 2
    fi
    SSH_PREFIX=(ssh -n -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -p "${SSH_PORT}")
    SCP_PREFIX=(scp -o StrictHostKeyChecking=accept-new -P "${SSH_PORT}")
    if [[ -n "${SSH_PASS_ENV}" ]]; then
        if [[ -z "${!SSH_PASS_ENV:-}" ]]; then
            echo "ERROR: env var '${SSH_PASS_ENV}' is empty" >&2
            exit 2
        fi
        export SSHPASS="${!SSH_PASS_ENV}"
        SSH_PREFIX=(sshpass -e "${SSH_PREFIX[@]}")
        SCP_PREFIX=(sshpass -e "${SCP_PREFIX[@]}")
    fi
    [[ "$WORK_DIR" =~ ^/[a-zA-Z0-9_./-]+$ ]] || fail "expected a simple absolute SSH work directory"
    timeout -k 10 30 stdbuf -oL -eL "${SSH_PREFIX[@]}" "${SSH_TARGET}" "mkdir -p '${WORK_DIR}'" < /dev/null
    timeout -k 10 30 stdbuf -oL -eL "${SCP_PREFIX[@]}" "$0" "$SCRIPT_DIR/check_ggml_stats.py" \
        "${SSH_TARGET}:${WORK_DIR}/" < /dev/null
    REMOTE_ARGS=(--mode local --seed "${SEED}" --iters "${ITERS}" --poison-mib "${POISON_MIB}"
                 --min-hybrid-tg "${MIN_HYBRID_TG}" --min-moe-tg "${MIN_MOE_TG}" --work-dir "${WORK_DIR}")
    [[ "$ALLOW_SKIP_G7A" == 1 ]] && REMOTE_ARGS+=(--allow-skip-g7a)
    [[ -n "${FUZZ_BIN}" ]] && REMOTE_ARGS+=(--fuzz-bin "${FUZZ_BIN}")
    [[ -n "${DEB_DIR}" ]] && REMOTE_ARGS+=(--deb-dir "${DEB_DIR}")
    [[ -n "${MODEL_HYBRID}" ]] && REMOTE_ARGS+=(--model-hybrid "${MODEL_HYBRID}")
    [[ -n "${MODEL_MOE}" ]] && REMOTE_ARGS+=(--model-moe "${MODEL_MOE}")
    [[ -n "${PPL_FILE}" ]] && REMOTE_ARGS+=(--ppl-file "${PPL_FILE}")
    [[ -n "${COEXIST_URL}" ]] && REMOTE_ARGS+=(--coexist-url "${COEXIST_URL}")
    [[ "${SKIP_DEB_LIFECYCLE}" == "1" ]] && REMOTE_ARGS+=(--skip-deb-lifecycle)
    REMOTE_CMD="timeout -k 10 580 stdbuf -oL -eL bash '${WORK_DIR}/release_evb_smoke.sh'"
    for arg in "${REMOTE_ARGS[@]}"; do
        REMOTE_CMD+=" $(printf '%q' "${arg}")"
    done
    if [[ -n "${SSH_PASS_ENV}" ]]; then
        # Keep secrets out of process arguments. Servers without AcceptEnv
        # must allow non-interactive sudo for the required operations.
        export EVB_SUDO_PW="${!SSH_PASS_ENV}"
        SSH_PREFIX+=(-o SendEnv=EVB_SUDO_PW)
        REMOTE_CMD+=" --sudo-pass-env EVB_SUDO_PW"
    fi
    exec timeout -k 15 600 stdbuf -oL -eL "${SSH_PREFIX[@]}" "${SSH_TARGET}" "${REMOTE_CMD}" < /dev/null
fi

# ============================================================================
# Local EVB Execution Mode
# ============================================================================
START_TS="$(date +%s)"
device_found=0
for device in /dev/bm-tpu* /dev/bm-sophon*; do
    if [[ -c "$device" ]]; then device_found=1; break; fi
done
[[ "$device_found" == 1 ]] || fail "no CV84X6 device node"
GATES=()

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
    local raw
    raw="$(run_sudo cat /proc/bmtpu/mbox_info)" || fail "cannot read mailbox state"
    awk '
        $1 == "mbox:" {
            for (i=2; i<=NF; i++) {
                if ($i ~ /^fails=/) { count++; value=substr($i,7) }
                if ($i ~ /^started=/) { started++; start_state=$i }
                if ($i ~ /^degraded=/) { degraded++; degraded_state=$i }
            }
        }
        END {
            if (count != 1 || value !~ /^[0-9]+$/ || started != 1 || start_state != "started=1" ||
                degraded != 1 || degraded_state != "degraded=0") exit 1
            print value
        }
    ' <<< "$raw" || fail "missing, malformed or degraded mailbox state"
}

read_ion_alloc_bytes() {
    local raw alloc
    raw="$(run_sudo cat /sys/kernel/debug/ion/cvi_npu_heap_dump/summary)" || fail "cannot read ION usage"
    alloc="$(sed -nE 's/.*npu heap .*used:[[:space:]]*([0-9]+)[[:space:]]+bytes([[:space:]].*)?$/\1/p' <<< "$raw")"
    [[ "$alloc" =~ ^[0-9]+$ ]] || fail "missing or malformed ION usage"
    echo "$alloc"
}

run_zero_env_shell() {
    local cmd="$1"
    env -i \
        HOME="${HOME}" \
        USER="${USER:-$(id -un)}" \
        LOGNAME="${LOGNAME:-$(id -un)}" \
        TERM="${TERM:-xterm}" \
        PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
        bash -lc "set -euo pipefail; ${cmd}" < /dev/null
}

SMOKE_PROC_REGEX='^(llama-(cli|bench|batched-b|perplexit|omni-)|whisper-(cli|bench|ser)|sd-(cli|server)|cv84x6_silicon_)'

read_proc_starttime() {
    local pid="$1"
    if [[ -r "/proc/${pid}/stat" ]]; then
        awk -F') ' '{ split($NF, f, /[[:space:]]+/); print f[20] }' "/proc/${pid}/stat" 2>/dev/null || echo "0"
    else
        echo "0"
    fi
}

# Snapshot matching smoke/inference processes with (pid, starttime, is_descendant, comm)
# so pre-existing external processes are excluded while any process spawned/leaked by
# this smoke run is reliably detected.
snapshot_smoke_procs() {
    local self_pid="$$"
    local pid ppid comm is_desc st
    while IFS=' ' read -r pid ppid comm is_desc; do
        [[ -n "${pid}" ]] || continue
        st="$(read_proc_starttime "${pid}")"
        printf '%s %s %s %s\n' "${pid}" "${st}" "${is_desc}" "${comm}"
    done < <(
        ps -eo pid=,ppid=,comm= | awk -v self_pid="${self_pid}" -v pat="${SMOKE_PROC_REGEX}" '
            {
                p = $1 + 0; pp = $2 + 0; c = $3;
                ppid_map[p] = pp;
                comm_map[p] = c;
                if (c ~ pat) {
                    matched[++n] = p;
                }
            }
            END {
                for (i = 1; i <= n; i++) {
                    p = matched[i];
                    cur = p;
                    desc = 0;
                    for (hops = 0; hops < 64 && cur > 1; hops++) {
                        if (ppid_map[cur] == self_pid) { desc = 1; break; }
                        nxt = ppid_map[cur];
                        if (nxt == "" || nxt == cur) break;
                        cur = nxt;
                    }
                    print p, ppid_map[p], comm_map[p], desc;
                }
            }
        '
    )
}

echo "=== [G7] CV84X6 EVB Release Final Acceptance ==="
echo "  WORK_DIR     = ${WORK_DIR}"
echo "  SEED / ITERS = ${SEED} / ${ITERS} (poison=${POISON_MIB} MiB)"
MBOX_BEFORE="$(check_mbox_fails)"
ION_BEFORE="$(read_ion_alloc_bytes)"
echo "  mbox_fails_before = ${MBOX_BEFORE}, ion_alloc_before = ${ION_BEFORE}"
[[ "$MBOX_BEFORE" == 0 && "$ION_BEFORE" == 0 ]] || fail "board not clean at start"
mkdir -p -- "$WORK_DIR"
WORK_DIR="$(mktemp -d "$WORK_DIR/g7.XXXXXXXX")"
BASELINE_PROCS_FILE="${WORK_DIR}/baseline_procs.txt"
snapshot_smoke_procs > "${BASELINE_PROCS_FILE}"

# ----------------------------------------------------------------------------
# G7-A: Deterministic Randomized Operator Combination Silicon Fuzz
# ----------------------------------------------------------------------------
if [[ -n "${FUZZ_BIN}" ]]; then
    echo ""
    echo "--- [G7-A] On-Silicon Randomized Operator Fuzz ---"
    if [[ ! -f "${FUZZ_BIN}" || ! -x "${FUZZ_BIN}" ]]; then
        echo "FAIL [G7-A]: fuzz binary not executable: ${FUZZ_BIN}" >&2
        exit 1
    fi
    timeout -k 10 240 stdbuf -oL -eL "${FUZZ_BIN}" \
        --seed "${SEED}" --iters "${ITERS}" --poison-mib "${POISON_MIB}" < /dev/null | tee "$WORK_DIR/fuzz.log"
    grep -Eq '^=== \[G7-A\] PASS \(([1-9][0-9]*)/\1 cases, 0 NaN/Inf, 0 ION leak,' "$WORK_DIR/fuzz.log" ||
        fail "missing successful silicon fuzz summary"
    if ! grep -Eq "^  seed=$SEED  iters=$ITERS  poison_mib=$POISON_MIB  topologies=[1-9][0-9]*$" "$WORK_DIR/fuzz.log" ||
       ! grep -Fxq "  Poisoning $POISON_MIB MiB ION with 0x7FFF7FFF..." "$WORK_DIR/fuzz.log" ||
       ! grep -Eq '^  ION free before=([1-9][0-9]*) B  after=\1 B  leaked_delta=0 B$' "$WORK_DIR/fuzz.log"; then
        fail "missing or inconsistent fuzz parameters, poison or ION evidence"
    fi
    MBOX_AFTER_A="$(check_mbox_fails)"
    if [[ "${MBOX_AFTER_A}" != 0 ]]; then
        echo "FAIL [G7-A]: new mailbox errors detected (${MBOX_BEFORE} -> ${MBOX_AFTER_A})" >&2
        exit 1
    fi
    GATES+=(G7-A)
    echo "[PASS] G7-A silicon fuzz completed with mbox fails=0"
else
    echo "--- [G7-A] Skipped (--fuzz-bin not specified) ---"
fi

# ----------------------------------------------------------------------------
# G7-B: Unified Single .deb Lifecycle + Lightweight Complex Real Models
# ----------------------------------------------------------------------------
INSTALLED_DEBS=0
if [[ "${SKIP_DEB_LIFECYCLE}" != "1" && -n "${DEB_DIR}" ]]; then
    echo ""
    echo "--- [G7-B.1] Single .deb SHA256 Verify & apt-get install ---"
    DEB_DIR="$(realpath "$DEB_DIR")"
    shopt -s nullglob
    pkgs=("$DEB_DIR"/cv84x6-gguf-jit_*_arm64.deb)
    shopt -u nullglob
    [[ ${#pkgs[@]} == 1 && -f "${pkgs[0]}" ]] ||
        fail "expected one cv84x6-gguf-jit_*_arm64.deb candidate"
    PKG_DEB="${pkgs[0]}"
    [[ -f "$DEB_DIR/SHA256SUMS" ]] || fail "missing SHA256SUMS in $DEB_DIR"
    (cd "$DEB_DIR" && sha256sum --strict -c SHA256SUMS)
    grep -Fxq "$(cd "$DEB_DIR" && sha256sum "${PKG_DEB##*/}")" "$DEB_DIR/SHA256SUMS" ||
        fail "candidate missing from SHA256SUMS"
    run_sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --reinstall "${PKG_DEB}" < /dev/null
    INSTALLED_DEBS=1

    echo "--- [G7-B.2] Zero-Env Login Shell, Three-Suite Probe & Dual-ABI ELF Hygiene ---"
    # shellcheck disable=SC2016 # Expand in the clean login shell.
    run_zero_env_shell '
        set -euo pipefail
        PREFIX="/opt/sophon/cv84x6-gguf-jit"
        echo "which llama-cli       = $(command -v llama-cli)"
        echo "which whisper-cli     = $(command -v whisper-cli)"
        echo "which sd-cli          = $(command -v sd-cli)"
        echo "GGML_BACKEND_PATH     = ${GGML_BACKEND_PATH:-<unset>}"
        echo "LLAMA_CACHE           = ${LLAMA_CACHE:-<unset>}"
        [[ "$(command -v llama-cli)" == "${PREFIX}/bin/llama-cli" ]]
        [[ "$(command -v whisper-cli)" == "${PREFIX}/bin/whisper-cli" ]]
        [[ "$(command -v sd-cli)" == "${PREFIX}/bin/sd-cli" ]]
        [[ "${GGML_BACKEND_PATH:-}" == "${PREFIX}/libexec/llama/lib/libggml-cv84x6.so" ]]
        [[ "${LLAMA_CACHE:-}" == "/data/llama-data" ]]
        for plugin in \
            "${PREFIX}/libexec/llama/lib/libggml-cv84x6.so" \
            "${PREFIX}/libexec/sd/lib/libggml-cv84x6.so"; do
            [[ -f "${plugin}" ]]
            echo "--- readelf -d ${plugin} ---"
            readelf -d "${plugin}" | grep NEEDED
            if readelf -d "${plugin}" | grep -E "libbmrt\.so|libgomp\.so"; then
                exit 1
            fi
        done
        timeout -k 5 30 stdbuf -oL -eL llama-cli --list-devices 2>&1 | grep "CV84X6"
        timeout -k 5 30 stdbuf -oL -eL whisper-cli --help >/dev/null
        timeout -k 5 30 stdbuf -oL -eL sd-cli --help >/dev/null
    '
    echo "[PASS] G7-B.2 zero-env login shell, three-suite probe, CV84X6 discovery, and dual-ABI ELF checks passed"
fi

# Prepare short PPL corpus (~600 tokens, >= 2*ctx for llama-perplexity -c 256 --chunks 1)
if [[ -z "${PPL_FILE}" && -n "$MODEL_HYBRID$MODEL_MOE" ]]; then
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
    run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 10 90 stdbuf -oL -eL llama-cli \
        -m $(printf '%q' "${model_path}") -ngl 99 -c 512 -n 24 --temp 0 --seed 42 \
        -p 'Explain why deterministic testing matters in three short points:' \
        --single-turn --simple-io --no-display-prompt --no-perf 2> $(printf '%q' "${stats_log}") | grep -v '^\[ Prompt:' > $(printf '%q' "${clean_out}")"

    python3 "$SCRIPT_DIR/check_ggml_stats.py" npu "$stats_log"
    local poison_log="$WORK_DIR/${tag}_poison.log"
    run_zero_env_shell "CV84X6_GGML_STATS=1 CV84X6_GGML_DEBUG=1 CV84X6_POISON_ION_MIB=${POISON_MIB} timeout -k 10 90 stdbuf -oL -eL llama-cli \
        -m $(printf '%q' "${model_path}") -ngl 99 -c 512 -n 24 --temp 0 --seed 42 \
        -p 'Explain why deterministic testing matters in three short points:' \
        --single-turn --simple-io --no-display-prompt --no-perf 2> $(printf '%q' "$poison_log") | grep -v '^\[ Prompt:' > $(printf '%q' "${poison_out}")"
    python3 "$SCRIPT_DIR/check_ggml_stats.py" npu "$poison_log"
    grep -Eq "poisoned and released ${POISON_MIB} MiB ION (on dev=[0-9]+ )?with 0x7FFF7FFF" "$poison_log" ||
        fail "no evidence of ION poisoning"
    grep -q '[^[:space:]]' "$clean_out" || fail "empty greedy output"
    if ! cmp -s "${clean_out}" "${poison_out}"; then
        echo "FAIL [${tag}]: clean vs ION=${POISON_MIB} MiB poison output diverged!" >&2
        diff -u "${clean_out}" "${poison_out}" >&2 || true
        exit 1
    fi
    echo "  [${tag}] ION=${POISON_MIB} MiB poison: 100% bit-exact match"

    # 2. Quick PPL check (1 chunk of 64 tokens)
    local ppl_log="${WORK_DIR}/${tag}_ppl.log"
    run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 10 90 stdbuf -oL -eL llama-perplexity \
        -m $(printf '%q' "${model_path}") -ngl 99 -c 256 --chunks 1 \
        -f $(printf '%q' "${PPL_FILE}") > $(printf '%q' "${ppl_log}") 2>&1"
    python3 "$SCRIPT_DIR/check_ggml_stats.py" npu "$ppl_log"
    python3 - "$ppl_log" <<'PY_PPL'
import re, sys
text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
matches = re.findall(r"Final estimate: PPL = (\S+)", text) or re.findall(r"\[1\](\S+)", text)
if not matches or not 1 <= float(matches[-1]) <= 200:
    sys.exit("FAIL: invalid or missing PPL")
print("PPL =", matches[-1])
PY_PPL

    # 3. pp512 / tg128 throughput gate (poison OFF for real performance)
    local bench_log="${WORK_DIR}/${tag}_bench.log"
    run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 10 120 stdbuf -oL -eL llama-bench \
        -m $(printf '%q' "${model_path}") -ngl 99 -p 512 -n 128 -r 1 > $(printf '%q' "${bench_log}") 2>&1"
    python3 "$SCRIPT_DIR/check_ggml_stats.py" npu "$bench_log"
    python3 - "$bench_log" "$min_tg" <<'PY_BENCH'
import math, sys
rates = {}
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    fields = [f.strip() for f in line.split("|")]
    if len(fields) > 3 and fields[-3] in ("pp512", "tg128"):
        rates[fields[-3]] = float(fields[-2].split()[0])
if len(rates) != 2 or not all(math.isfinite(v) and v > 0 for v in rates.values()) or not rates["tg128"] >= float(sys.argv[2]):
    sys.exit(f"FAIL: invalid, missing or slow benchmark: {rates}")
print(rates)
PY_BENCH

    # 4. Continuous Batching B=8 throughput + fallback=0 check
    local cb_log="${WORK_DIR}/${tag}_cb8.log"
    run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 10 120 stdbuf -oL -eL llama-batched-bench \
        -m $(printf '%q' "${model_path}") -ngl 99 -c 2048 -npp 128 -ntg 32 -npl 8 > $(printf '%q' "${cb_log}") 2>&1"
    python3 - "$cb_log" <<'PY_BATCH'
import math, sys
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    fields = [f.strip() for f in line.split("|")]
    if fields[1:4] == ["128", "32", "8"] and len(fields) >= 12:
        if all(math.isfinite(float(v)) and float(v) > 0 for v in fields[5:11]):
            print(line.strip())
            break
else:
    sys.exit("FAIL: missing or invalid B=8 result")
PY_BATCH
    python3 "$SCRIPT_DIR/check_ggml_stats.py" npu "$cb_log"
    GATES+=("G7-B:$tag")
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
    HTTP_CODE="$(timeout -k 5 10 stdbuf -oL -eL curl -sS -o /dev/null -w '%{http_code}' -- "${COEXIST_URL}")"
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
    SENTINEL="$(mktemp /data/llama-data/.release_smoke_keep.XXXXXXXX)"
    printf 'keep-user-data\n' > "${SENTINEL}"
    run_sudo env DEBIAN_FRONTEND=noninteractive apt-get purge -y cv84x6-gguf-jit < /dev/null
    if [[ -d /opt/sophon/cv84x6-gguf-jit ]]; then
        echo "FAIL [purge]: /opt/sophon/cv84x6-gguf-jit still exists after purge" >&2
        exit 1
    fi
    if [[ -f /etc/profile.d/cv84x6-gguf-jit.sh || -f /etc/environment.d/90-cv84x6-gguf-jit.conf ]]; then
        echo "FAIL [purge]: /etc/{profile.d,environment.d} scripts still exist after purge" >&2
        exit 1
    fi
    if [[ ! -f "${SENTINEL}" || "$(<"$SENTINEL")" != keep-user-data ]]; then
        echo "FAIL [purge]: user sentinel in /data/llama-data was deleted!" >&2
        exit 1
    fi
    rm -f "${SENTINEL}"
    # Leave the shared model directory intact.
    GATES+=(G7-B:packages)
    echo "[PASS] apt-get purge removed binaries/env and preserved /data/llama-data"
fi

# Final hardware & directory cleanup readback
MBOX_AFTER="$(check_mbox_fails)"
ION_ALLOC="$(read_ion_alloc_bytes)"
# Check process names (Linux comm is limited to 15 bytes). Exclude pre-existing
# external processes captured in BASELINE_PROCS_FILE unless they belong to this
# run's process tree, while catching any newly spawned/leaked process from this run.
AFTER_PROCS_FILE="${WORK_DIR}/after_procs.txt"
snapshot_smoke_procs > "${AFTER_PROCS_FILE}"
LEFTOVER_PROCS="$(awk -v base_file="${BASELINE_PROCS_FILE}" '
    FILENAME == base_file { base[$1 ":" $2] = 1; next }
    {
        key = $1 ":" $2;
        is_desc = $3;
        if (is_desc == 1 || !(key in base)) {
            print $1, $4;
        }
    }
' "${BASELINE_PROCS_FILE}" "${AFTER_PROCS_FILE}")"
EXECUTED_GATES="${#GATES[@]}"

END_TS="$(date +%s)"
ELAPSED=$((END_TS - START_TS))

echo ""
echo "=== [G7] Final Hardware Readback ==="
echo "  elapsed_seconds = ${ELAPSED}s"
echo "  mbox_fails      = ${MBOX_BEFORE} -> ${MBOX_AFTER}"
echo "  ion_alloc_bytes = ${ION_ALLOC}"
echo "  leftover_procs  = ${LEFTOVER_PROCS:-none}"

if [[ "${MBOX_AFTER}" != 0 ]]; then
    echo "FAIL [G7]: mailbox errors occurred during smoke (${MBOX_BEFORE} -> ${MBOX_AFTER})" >&2
    exit 1
fi
if [[ "${ION_ALLOC}" != "0" ]]; then
    echo "FAIL [G7]: non-zero ION allocation remaining (${ION_ALLOC} B)" >&2
    exit 1
fi

echo "  executed_gates  = $EXECUTED_GATES (${GATES[*]})"
[[ -z "$LEFTOVER_PROCS" ]] || fail "test processes still running"
(( EXECUTED_GATES > 0 )) || fail "no gates executed"
# Only remove our freshly allocated scratch directory, never its parent.
rm -rf -- "${WORK_DIR:?}"
echo "=== [G7] ALL RELEASE EVB SMOKE GATES PASSED in ${ELAPSED}s ==="
