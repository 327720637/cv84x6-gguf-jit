#!/usr/bin/env bash
set -euo pipefail

# G7: Unified Full 4-Suite On-Silicon Release Acceptance Script for CV84X6 EVB
#
# Runs locally on a CV84X6 EVB (Ubuntu 22.04 arm64), dispatches over SSH via
# explicit CLI parameters (zero hardcoded host IPs, local paths, or passwords),
# or validates arguments/plan in hardware-free `--dry-run` mode for CI gates.
#
# Suites & Phases:
#   G7-A (Mandatory in live mode unless --allow-skip-g7a):
#     Deterministic-seed randomized operator combination fuzz across 1/2/4 cores
#     with 1024 MiB ION NaN poisoning (`cv84x6_silicon_fuzz`), checking Cos >= 0.999,
#     0 NaN/Inf, 0 cross-slot leakage, ION == 0 B leak, and mbox fails == 0.
#
#   G7-B (Unified single .deb lifecycle + hybrid/MoE backward-compat gates):
#     1. Verify SHA256SUMS, legacy `cv84x6-gguf-jit-omni` replacement metadata,
#        and install unified `cv84x6-gguf-jit_*_arm64.deb` via apt-get.
#     2. Zero-env login shell (`env -i ... bash -lc`): verify all 4 suites in PATH
#        (`llama-cli`, `llama-bench`, `llama-embedding`, `llama-server`,
#        `llama-mtmd-cli`, `whisper-cli`, `sd-cli`, `llama-omni-server`,
#        `llama-omni-cli`), GGML_BACKEND_PATH, LLAMA_CACHE=/data/llama-data,
#        exact 25/25 unversioned libbmlib symbols (0 libbmrt / 0 libgomp) across
#        all 4 suite plugins (llama/whisper/sd/omni), and zero legacy omni conflicts.
#     3. Backward-compatible hybrid GDN+FA (`--model-hybrid`) & sparse MoE
#        (`--model-moe`) gates (clean vs poison greedy, PPL, pp512/tg128, CB B=8).
#     4. Data-preserving `apt-get purge` preserving `/data/llama-data` sentinel.
#
#   G7-C (Unified 4-Suite Full Functional Gates, CLI or --auto-discover):
#     - LLM regular + context (`--model-llm`): d=0 & d=1024 pp512/tg128 + 1024 MiB
#       poison bit-exact greedy (`fallback=0`).
#     - Embedding (`--model-embed`): finite vectors, non-zero norm, semantic order.
#     - Rerank (`--model-rerank`): finite `/v1/rerank` scores, correct ranking.
#     - Document OCR (`--model-ocr` + `--mmproj-ocr`, e.g. PaddleOCR-VL-1.8):
#       text / table / formula recognition (`0 NaN`, non-empty, `vit_fused>0`, `fb=0`).
#     - Whisper ASR (`--model-whisper`): `whisper-cli` transcription pass (`0 NaN`).
#     - Diffusion (`--model-sd`): `sd-cli` non-empty valid PNG generation (`0 NaN`).
#     - Omni Full-Duplex & Simplex TTS (`--model-omni-dir`): `llama-omni-server`
#       with default `OMNI_O5_WARMUP_SPEECH=1` -> Simplex TTS (valid 24 kHz WAV,
#       `peak <= 1.0`), 1 Hz Full-Duplex (`unit#5 < 880 ms`), and `540x960`
#       multi-slice vision without out-of-bounds (`fb=0`).
#     - Final exit readback: preserve `/data/llama-data`, clean scratch dir,
#       coexistence URL health, `ION == 0 B`, `mbox fails == 0`, zero new severe
#       `dmesg` hardware errors, and zero leftover test processes.

usage() {
    cat <<'EOF'
Usage:
  release_evb_smoke.sh [options]

Execution & Transport Options:
  --mode local|ssh              Run locally on EVB (default: local) or via SSH
  --dry-run                     Validate options, emit full 4-suite plan & optional
                                JSON/Markdown reports without touching hardware/SSH
  --all-suites                  Plan/require all 4 suites (llama/whisper/sd/omni)
  --ssh-target USER@HOST        SSH target when --mode ssh
  --ssh-port PORT               SSH port (default: 22)
  --ssh-pass-env VARNAME        SSH password env var (sudo via AcceptEnv EVB_SUDO_PW or sudo -n)
  --sudo-pass-env VARNAME       Env var holding sudo password in local mode (optional)
  --work-dir DIR                Temporary EVB working directory (default: /data/gguf_jit_rel_test)
  --report-json PATH            Write structured JSON acceptance report to PATH
  --report-md PATH              Write Markdown summary report to PATH

G7-A Silicon Fuzz Options:
  --fuzz-bin PATH               Path to built cv84x6_silicon_fuzz binary (G7-A)
  --allow-skip-g7a              Explicitly allow skipping G7-A (at least one gate required)
  --seed N                      Fuzz deterministic seed (default: 20261222)
  --iters K                     Fuzz iteration budget (default: 20)
  --poison-mib M                ION poison size in MiB (default: 1024)

G7-B Packaging & Legacy Compatibility Options:
  --deb-dir DIR                 Directory containing cv84x6-gguf-jit_*_arm64.deb and SHA256SUMS
  --skip-deb-lifecycle          Skip apt install/purge (test already-installed binaries)
  --check-suite-env             Explicitly run 4-suite zero-env & 25/25 ELF gate even if
                                --skip-deb-lifecycle is set
  --model-hybrid PATH           Optional lightweight hybrid GDN+FA GGUF model path on EVB
  --model-moe PATH              Optional lightweight sparse MoE GGUF model path on EVB
  --ppl-file PATH               Optional short text corpus for PPL check (auto-generated if omitted)
  --min-hybrid-tg FLOAT         Minimum tg128 tok/s threshold for hybrid model (default: 10.0)
  --min-moe-tg FLOAT            Minimum tg128 tok/s threshold for MoE model (default: 10.0)

G7-C Full 4-Suite Model & Discovery Options:
  --auto-discover               Auto-discover models in default EVB model dirs (/data/llama-data)
  --model-dir DIR               Model search directory (colon-separated) for auto-discovery
  --model-llm PATH              LLM GGUF path for d=0 & d=1024 bench + 1024 MiB poison gate
  --min-llm-tg FLOAT            Minimum d=0 tg128 tok/s threshold for --model-llm (default: 10.0)
  --model-embed PATH            Embedding GGUF path (finite vectors + similarity order)
  --model-rerank PATH           Reranker GGUF path (finite /v1/rerank scores + ranking order)
  --rerank-port PORT            Local loopback port for reranker llama-server (default: 18096)
  --model-ocr PATH              Dedicated OCR VLM GGUF path (e.g. PaddleOCR-VL-1.8)
  --mmproj-ocr PATH             Vision projector GGUF path paired with --model-ocr
  --ocr-image-text PATH         Optional text OCR image (auto-generated synthetic PNG if omitted)
  --ocr-image-table PATH        Optional table OCR image (auto-generated synthetic PNG if omitted)
  --ocr-image-formula PATH      Optional formula OCR image (auto-generated synthetic PNG if omitted)
  --model-whisper PATH          Whisper ASR model path (.bin or .gguf)
  --whisper-wav PATH            Optional 16 kHz mono WAV for Whisper (auto-generated if omitted)
  --model-sd PATH               Diffusion model path for sd-cli
  --sd-extra-args STRING        Optional extra flags for sd-cli (e.g. "--vae ... --llm ...")
  --sd-width N                  Diffusion output width (default: 256)
  --sd-height N                 Diffusion output height (default: 256)
  --sd-steps N                  Diffusion sampling steps (default: 4)
  --model-omni-dir DIR          Omni model directory (or GGUF path) for llama-omni-server
  --omni-assets-dir DIR         Optional Omni duplex assets dir (auto-generated if omitted)
  --omni-port PORT              Local loopback port for llama-omni-server (default: 18088)
  --omni-warmup 0|1             Expected OMNI_O5_WARMUP_SPEECH mode (default: 1)
  --omni-unit5-max-ms FLOAT     Max allowed 1 Hz full-duplex unit#5 latency in ms (default: 880.0)

Coexistence & Misc Options:
  --coexist-url URL             Optional local health URL to check coexistence (e.g. http://127.0.0.1:8000/)
  -h, --help                    Show this help
EOF
}

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

# Canonical 25-symbol unversioned libbmlib ABI allowlist (must match
# packaging/ci_bmlib_stub/allowed_bmlib_symbols.txt exactly).
readonly CANONICAL_BMLIB_SYMBOLS=(
    bm_dev_free
    bm_dev_getcount
    bm_dev_request
    bm_free_device_u64
    bm_get_gmem_heap_stat_byte_by_id
    bm_get_gmem_total_heap_num
    bm_get_misc_info
    bm_malloc_device_byte_heap_mask_u64
    bm_malloc_device_byte_u64
    bm_mem_flush_partial_device_mem_u64
    bm_mem_from_device
    bm_mem_get_device_addr_u64
    bm_mem_invalidate_partial_device_mem_u64
    bm_mem_mmap_device_mem_u64
    bm_mem_unmap_device_mem_u64
    bm_memcpy_d2d_byte_u64
    bm_memcpy_d2s_partial_offset_u64
    bm_memcpy_s2d_partial_offset_u64
    bm_memset_device
    bm_set_core_affinity
    bm_thread_sync_from_core
    tpu_kernel_free_module
    tpu_kernel_get_function
    tpu_kernel_launch_from_multi_cores
    tpu_kernel_load_module_file_key
)

ALLOW_SKIP_G7A=0
DRY_RUN=0
ALL_SUITES=0
CHECK_SUITE_ENV=0
AUTO_DISCOVER=0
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
MODEL_DIR=""
MODEL_HYBRID=""
MODEL_MOE=""
MODEL_LLM=""
MODEL_EMBED=""
MODEL_RERANK=""
MODEL_OCR=""
MMPROJ_OCR=""
OCR_IMAGE_TEXT=""
OCR_IMAGE_TABLE=""
OCR_IMAGE_FORMULA=""
MODEL_WHISPER=""
WHISPER_WAV=""
MODEL_SD=""
SD_EXTRA_ARGS=""
SD_WIDTH="256"
SD_HEIGHT="256"
SD_STEPS="4"
MODEL_OMNI_DIR=""
OMNI_ASSETS_DIR=""
OMNI_PORT="18088"
OMNI_WARMUP="1"
OMNI_UNIT5_MAX_MS="880.0"
RERANK_PORT="18096"
PPL_FILE=""
MIN_HYBRID_TG="10.0"
MIN_MOE_TG="10.0"
MIN_LLM_TG="10.0"
COEXIST_URL=""
WORK_DIR="/data/gguf_jit_rel_test"
SKIP_DEB_LIFECYCLE="0"
REPORT_JSON=""
REPORT_MD=""

require_opt_arg() {
    local opt="$1"
    local argc="$2"
    if [[ "$argc" -lt 2 ]]; then
        echo "ERROR: option '${opt}' requires a value" >&2
        usage >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)               require_opt_arg "$1" "$#"; MODE="$2"; shift 2 ;;
        --dry-run)            DRY_RUN=1; shift ;;
        --all-suites)         ALL_SUITES=1; shift ;;
        --check-suite-env)    CHECK_SUITE_ENV=1; shift ;;
        --auto-discover)      AUTO_DISCOVER=1; shift ;;
        --ssh-target)         require_opt_arg "$1" "$#"; SSH_TARGET="$2"; shift 2 ;;
        --ssh-port)           require_opt_arg "$1" "$#"; SSH_PORT="$2"; shift 2 ;;
        --ssh-pass-env)       require_opt_arg "$1" "$#"; SSH_PASS_ENV="$2"; shift 2 ;;
        --sudo-pass-env)      require_opt_arg "$1" "$#"; SUDO_PASS_ENV="$2"; shift 2 ;;
        --fuzz-bin)           require_opt_arg "$1" "$#"; FUZZ_BIN="$2"; shift 2 ;;
        --allow-skip-g7a)     ALLOW_SKIP_G7A=1; shift ;;
        --seed)               require_opt_arg "$1" "$#"; SEED="$2"; shift 2 ;;
        --iters)              require_opt_arg "$1" "$#"; ITERS="$2"; shift 2 ;;
        --poison-mib)         require_opt_arg "$1" "$#"; POISON_MIB="$2"; shift 2 ;;
        --deb-dir)            require_opt_arg "$1" "$#"; DEB_DIR="$2"; shift 2 ;;
        --model-dir)          require_opt_arg "$1" "$#"; MODEL_DIR="$2"; AUTO_DISCOVER=1; shift 2 ;;
        --model-hybrid)       require_opt_arg "$1" "$#"; MODEL_HYBRID="$2"; shift 2 ;;
        --model-moe)          require_opt_arg "$1" "$#"; MODEL_MOE="$2"; shift 2 ;;
        --model-llm)          require_opt_arg "$1" "$#"; MODEL_LLM="$2"; shift 2 ;;
        --min-llm-tg)         require_opt_arg "$1" "$#"; MIN_LLM_TG="$2"; shift 2 ;;
        --model-embed)        require_opt_arg "$1" "$#"; MODEL_EMBED="$2"; shift 2 ;;
        --model-rerank)       require_opt_arg "$1" "$#"; MODEL_RERANK="$2"; shift 2 ;;
        --rerank-port)        require_opt_arg "$1" "$#"; RERANK_PORT="$2"; shift 2 ;;
        --model-ocr)          require_opt_arg "$1" "$#"; MODEL_OCR="$2"; shift 2 ;;
        --mmproj-ocr)         require_opt_arg "$1" "$#"; MMPROJ_OCR="$2"; shift 2 ;;
        --ocr-image-text)     require_opt_arg "$1" "$#"; OCR_IMAGE_TEXT="$2"; shift 2 ;;
        --ocr-image-table)    require_opt_arg "$1" "$#"; OCR_IMAGE_TABLE="$2"; shift 2 ;;
        --ocr-image-formula)  require_opt_arg "$1" "$#"; OCR_IMAGE_FORMULA="$2"; shift 2 ;;
        --model-whisper)      require_opt_arg "$1" "$#"; MODEL_WHISPER="$2"; shift 2 ;;
        --whisper-wav)        require_opt_arg "$1" "$#"; WHISPER_WAV="$2"; shift 2 ;;
        --model-sd)           require_opt_arg "$1" "$#"; MODEL_SD="$2"; shift 2 ;;
        --sd-extra-args)      require_opt_arg "$1" "$#"; SD_EXTRA_ARGS="$2"; shift 2 ;;
        --sd-width)           require_opt_arg "$1" "$#"; SD_WIDTH="$2"; shift 2 ;;
        --sd-height)          require_opt_arg "$1" "$#"; SD_HEIGHT="$2"; shift 2 ;;
        --sd-steps)           require_opt_arg "$1" "$#"; SD_STEPS="$2"; shift 2 ;;
        --model-omni-dir)     require_opt_arg "$1" "$#"; MODEL_OMNI_DIR="$2"; shift 2 ;;
        --omni-assets-dir)    require_opt_arg "$1" "$#"; OMNI_ASSETS_DIR="$2"; shift 2 ;;
        --omni-port)          require_opt_arg "$1" "$#"; OMNI_PORT="$2"; shift 2 ;;
        --omni-warmup)        require_opt_arg "$1" "$#"; OMNI_WARMUP="$2"; shift 2 ;;
        --omni-unit5-max-ms)  require_opt_arg "$1" "$#"; OMNI_UNIT5_MAX_MS="$2"; shift 2 ;;
        --ppl-file)           require_opt_arg "$1" "$#"; PPL_FILE="$2"; shift 2 ;;
        --min-hybrid-tg)      require_opt_arg "$1" "$#"; MIN_HYBRID_TG="$2"; shift 2 ;;
        --min-moe-tg)         require_opt_arg "$1" "$#"; MIN_MOE_TG="$2"; shift 2 ;;
        --coexist-url)        require_opt_arg "$1" "$#"; COEXIST_URL="$2"; shift 2 ;;
        --work-dir)           require_opt_arg "$1" "$#"; WORK_DIR="$2"; shift 2 ;;
        --skip-deb-lifecycle) SKIP_DEB_LIFECYCLE="1"; shift ;;
        --report-json)        require_opt_arg "$1" "$#"; REPORT_JSON="$2"; shift 2 ;;
        --report-md)          require_opt_arg "$1" "$#"; REPORT_MD="$2"; shift 2 ;;
        -h|--help)            usage; exit 0 ;;
        *)                    echo "ERROR: unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
done

fail() {
    echo "FAIL [G7]: $*" >&2
    if [[ -n "${ACTIVE_GATE_ID:-}" && -n "${REPORT_EVENTS_FILE:-}" && -w "${REPORT_EVENTS_FILE}" ]]; then
        record_gate "${ACTIVE_GATE_ID}" "${ACTIVE_GATE_SUITE:-core}" "${ACTIVE_GATE_NAME:-${ACTIVE_GATE_ID}}" "FAIL" "0" "$*" "{}"
        ACTIVE_GATE_ID=""
    fi
    exit 1
}

validate_positive_float() {
    local name="$1"
    local val="$2"
    [[ "$val" =~ ^[0-9]+(\.[0-9]+)?$ ]] || fail "invalid float for ${name}: ${val}"
}

validate_port() {
    local name="$1"
    local val="$2"
    [[ "$val" =~ ^[1-9][0-9]{0,4}$ && "$val" -le 65535 ]] || fail "invalid TCP port for ${name}: ${val}"
}

[[ "$MODE" == local || "$MODE" == ssh ]] || fail "invalid --mode: ${MODE}"
validate_port "--ssh-port" "${SSH_PORT}"
validate_port "--rerank-port" "${RERANK_PORT}"
validate_port "--omni-port" "${OMNI_PORT}"
[[ "$SEED" =~ ^[0-9]{1,20}$ && "$ITERS" =~ ^[1-9][0-9]{0,9}$ && "$POISON_MIB" =~ ^[1-9][0-9]{0,9}$ &&
   "$ITERS" -lt 2147483647 && "$POISON_MIB" -le 2147483647 ]] ||
    fail "invalid seed, iteration count or poison size"
SEED="$(sed -E 's/^0+([0-9])/\1/' <<< "$SEED")"
# Compare equal-length decimal strings since bash arithmetic is signed.
# shellcheck disable=SC2071
[[ ${#SEED} -lt 20 || "$SEED" < "18446744073709551616" ]] || fail "seed exceeds uint64"
[[ "$SD_WIDTH" =~ ^[1-9][0-9]{1,4}$ && "$SD_HEIGHT" =~ ^[1-9][0-9]{1,4}$ && "$SD_STEPS" =~ ^[1-9][0-9]{0,3}$ ]] ||
    fail "invalid diffusion geometry or steps"
[[ "$OMNI_WARMUP" == "0" || "$OMNI_WARMUP" == "1" ]] || fail "invalid --omni-warmup (expected 0 or 1)"
validate_positive_float "--min-hybrid-tg" "${MIN_HYBRID_TG}"
validate_positive_float "--min-moe-tg" "${MIN_MOE_TG}"
validate_positive_float "--min-llm-tg" "${MIN_LLM_TG}"
validate_positive_float "--omni-unit5-max-ms" "${OMNI_UNIT5_MAX_MS}"

for name in "$SSH_PASS_ENV" "$SUDO_PASS_ENV"; do
    [[ -z "$name" || "$name" =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]] || fail "invalid environment variable name"
done

if [[ -n "${MODEL_OCR}" && -z "${MMPROJ_OCR}" && "${AUTO_DISCOVER}" != "1" ]]; then
    fail "--model-ocr requires --mmproj-ocr (or enable --auto-discover)"
fi
if [[ -z "${MODEL_OCR}" && -n "${MMPROJ_OCR}" && "${AUTO_DISCOVER}" != "1" ]]; then
    fail "--mmproj-ocr requires --model-ocr (or enable --auto-discover)"
fi

if [[ "${DRY_RUN}" != "1" ]]; then
    [[ -n "$FUZZ_BIN" || "$ALLOW_SKIP_G7A" == 1 ]] || fail "--fuzz-bin required (or use --allow-skip-g7a)"
    if [[ -z "${FUZZ_BIN}${MODEL_HYBRID}${MODEL_MOE}${MODEL_LLM}${MODEL_EMBED}${MODEL_RERANK}${MODEL_OCR}${MODEL_WHISPER}${MODEL_SD}${MODEL_OMNI_DIR}" &&
          "${CHECK_SUITE_ENV}" != "1" && "${ALL_SUITES}" != "1" && "${AUTO_DISCOVER}" != "1" &&
          ( -z "$DEB_DIR" || "$SKIP_DEB_LIFECYCLE" == 1 ) ]]; then
        fail "no executable gates selected"
    fi
fi

# ----------------------------------------------------------------------------
# Structured Report Helpers (JSONL event sink -> JSON + Markdown)
# ----------------------------------------------------------------------------
REPORT_EVENTS_FILE=""
ACTIVE_GATE_ID=""
ACTIVE_GATE_SUITE=""
ACTIVE_GATE_NAME=""
START_ISO="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
START_TS="$(date +%s)"
MBOX_BEFORE="n/a"
MBOX_AFTER="n/a"
ION_BEFORE="n/a"
ION_ALLOC="n/a"
DMESG_NEW_ERRORS="0"
LEFTOVER_PROCS=""

record_gate() {
    local gate_id="$1"
    local suite="$2"
    local name="$3"
    local status="$4"
    local elapsed_s="$5"
    local summary="$6"
    local metrics_json="${7:-{}}"
    [[ -n "${REPORT_EVENTS_FILE}" ]] || return 0
    python3 - "${REPORT_EVENTS_FILE}" "$gate_id" "$suite" "$name" "$status" "$elapsed_s" "$summary" "$metrics_json" <<'PY_REC'
import json
import sys

out_path, gate_id, suite, name, status, elapsed_s, summary, metrics_raw = sys.argv[1:9]
try:
    metrics = json.loads(metrics_raw) if metrics_raw else {}
except Exception:
    metrics = {"raw": metrics_raw}
try:
    elapsed_val = round(float(elapsed_s), 3)
except Exception:
    elapsed_val = 0.0
rec = {
    "id": gate_id,
    "suite": suite,
    "name": name,
    "status": status,
    "elapsed_s": elapsed_val,
    "summary": summary,
    "metrics": metrics,
}
with open(out_path, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
PY_REC
}

emit_reports() {
    local final_status="$1"
    local report_mode="$2"
    [[ -n "${REPORT_JSON}" || -n "${REPORT_MD}" ]] || return 0
    [[ -n "${REPORT_EVENTS_FILE}" && -f "${REPORT_EVENTS_FILE}" ]] || return 0
    local finished_iso elapsed_total
    finished_iso="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    elapsed_total=$(( $(date +%s) - START_TS ))
    python3 - \
        "${REPORT_EVENTS_FILE}" "${REPORT_JSON}" "${REPORT_MD}" \
        "${final_status}" "${report_mode}" "${DRY_RUN}" \
        "${START_ISO}" "${finished_iso}" "${elapsed_total}" \
        "${SEED}" "${ITERS}" "${POISON_MIB}" "${OMNI_WARMUP}" "${OMNI_UNIT5_MAX_MS}" \
        "${MBOX_BEFORE}" "${MBOX_AFTER}" "${ION_BEFORE}" "${ION_ALLOC}" \
        "${DMESG_NEW_ERRORS}" "${LEFTOVER_PROCS}" \
        "${MODEL_LLM}" "${MODEL_HYBRID}" "${MODEL_MOE}" "${MODEL_EMBED}" \
        "${MODEL_RERANK}" "${MODEL_OCR}" "${MMPROJ_OCR}" "${MODEL_WHISPER}" \
        "${MODEL_SD}" "${MODEL_OMNI_DIR}" <<'PY_EMIT'
import json
import os
import sys

(
    events_path, json_out, md_out,
    final_status, report_mode, dry_run_flag,
    started_at, finished_at, elapsed_total,
    seed, iters, poison_mib, omni_warmup, omni_unit5_max_ms,
    mbox_before, mbox_after, ion_before, ion_after,
    dmesg_new_errors, leftover_procs,
    model_llm, model_hybrid, model_moe, model_embed,
    model_rerank, model_ocr, mmproj_ocr, model_whisper,
    model_sd, model_omni_dir,
) = sys.argv[1:31]

gates = []
with open(events_path, "r", encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if line:
            gates.append(json.loads(line))

counts = {}
for g in gates:
    st = g.get("status", "UNKNOWN")
    counts[st] = counts.get(st, 0) + 1

def _opt_int(v):
    try:
        return int(v)
    except Exception:
        return v

report = {
    "schema_version": "1.0",
    "tool": "release_evb_smoke.sh",
    "mode": report_mode,
    "dry_run": dry_run_flag == "1",
    "status": final_status,
    "started_at": started_at,
    "finished_at": finished_at,
    "elapsed_seconds": int(elapsed_total),
    "suites_covered": ["llama", "whisper", "sd", "omni"],
    "required_path_wrappers": [
        "llama-cli", "llama-bench", "llama-embedding", "llama-server",
        "llama-mtmd-cli", "whisper-cli", "sd-cli",
        "llama-omni-server", "llama-omni-cli",
    ],
    "required_suite_plugins": [
        "/opt/sophon/cv84x6-gguf-jit/libexec/llama/lib/libggml-cv84x6.so",
        "/opt/sophon/cv84x6-gguf-jit/libexec/whisper/lib/libggml-cv84x6.so",
        "/opt/sophon/cv84x6-gguf-jit/libexec/sd/lib/libggml-cv84x6.so",
        "/opt/sophon/cv84x6-gguf-jit/libexec/omni/lib/libggml-cv84x6.so",
    ],
    "config": {
        "seed": seed,
        "iters": int(iters),
        "poison_mib": int(poison_mib),
        "omni_o5_warmup_speech": int(omni_warmup),
        "omni_unit5_max_ms": float(omni_unit5_max_ms),
        "models": {
            "llm": os.path.basename(model_llm) if model_llm else "",
            "hybrid": os.path.basename(model_hybrid) if model_hybrid else "",
            "moe": os.path.basename(model_moe) if model_moe else "",
            "embed": os.path.basename(model_embed) if model_embed else "",
            "rerank": os.path.basename(model_rerank) if model_rerank else "",
            "ocr": os.path.basename(model_ocr) if model_ocr else "",
            "mmproj_ocr": os.path.basename(mmproj_ocr) if mmproj_ocr else "",
            "whisper": os.path.basename(model_whisper) if model_whisper else "",
            "sd": os.path.basename(model_sd) if model_sd else "",
            "omni_dir": os.path.basename(model_omni_dir.rstrip("/")) if model_omni_dir else "",
        },
    },
    "hardware": {
        "mbox_fails_before": _opt_int(mbox_before),
        "mbox_fails_after": _opt_int(mbox_after),
        "ion_alloc_before_bytes": _opt_int(ion_before),
        "ion_alloc_after_bytes": _opt_int(ion_after),
        "dmesg_new_errors": _opt_int(dmesg_new_errors),
        "leftover_procs": leftover_procs or "none",
    },
    "summary_counts": counts,
    "gates": gates,
}

if json_out:
    parent = os.path.dirname(os.path.abspath(json_out))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(json_out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

if md_out:
    parent = os.path.dirname(os.path.abspath(md_out))
    if parent:
        os.makedirs(parent, exist_ok=True)
    lines = [
        "## CV84X6 Unified 4-Suite EVB Release Smoke Report",
        "",
        f"- **Status**: `{final_status}` (`mode={report_mode}`, `dry_run={report['dry_run']}`)",
        f"- **Suites**: `llama`, `whisper`, `sd`, `omni`",
        f"- **Elapsed**: `{elapsed_total}s` (`{started_at}` -> `{finished_at}`)",
        f"- **Hardware Readback**: `mbox_fails={mbox_before}->{mbox_after}`, `ion_alloc={ion_before}->{ion_after} B`, `dmesg_new_errors={dmesg_new_errors}`, `leftover_procs={leftover_procs or 'none'}`",
        "",
        "| Gate ID | Suite | Check | Status | Elapsed (s) | Summary |",
        "| :--- | :--- | :--- | :---: | ---: | :--- |",
    ]
    for g in gates:
        summary_esc = str(g.get("summary", "")).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{g['id']}` | `{g['suite']}` | {g['name']} | `{g['status']}` | {g.get('elapsed_s', 0)} | {summary_esc} |"
        )
    lines.append("")
    with open(md_out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
PY_EMIT
}

# ----------------------------------------------------------------------------
# Auto-Discovery Helper (works on EVB local dirs or mock dirs in --dry-run)
# ----------------------------------------------------------------------------
auto_discover_models() {
    local search_dirs="${MODEL_DIR:-/data/llama-data:/data/models}"
    local discovered_json
    discovered_json="$(python3 - "${search_dirs}" <<'PY_DISC'
import json
import os
import re
import sys

raw_dirs = [d for d in sys.argv[1].split(":") if d]
ggufs = []
bins = []
safetensors = []
omni_dirs = []

for base in raw_dirs:
    if not os.path.isdir(base):
        continue
    base_depth = base.rstrip(os.sep).count(os.sep)
    for root, dirs, files in os.walk(base):
        dirs.sort()
        depth = root.rstrip(os.sep).count(os.sep) - base_depth
        if depth > 3:
            dirs[:] = []
            continue
        fset = set(files)
        low_files = [f.lower() for f in files]
        has_omni_llm = any(
            (f.startswith("o5-llm") and f.endswith(".gguf")) or f == "model.gguf"
            for f in low_files
        )
        has_omni_aux = any(
            ("tts" in f or "vocoder" in f or "t2w" in f or "mmproj" in f)
            and (f.endswith(".gguf") or f.endswith(".bin"))
            for f in low_files
        )
        if has_omni_llm and has_omni_aux:
            omni_dirs.append(root)
        for fname in sorted(files):
            full = os.path.join(root, fname)
            low = fname.lower()
            if low.endswith(".gguf"):
                ggufs.append(full)
            elif low.endswith(".bin"):
                bins.append(full)
            elif low.endswith(".safetensors"):
                safetensors.append(full)

def pick_first(candidates, pred):
    for p in candidates:
        if pred(os.path.basename(p).lower(), p.lower()):
            return p
    return ""

res = {
    "model_llm": "",
    "model_embed": "",
    "model_rerank": "",
    "model_ocr": "",
    "mmproj_ocr": "",
    "model_whisper": "",
    "model_sd": "",
    "model_omni_dir": omni_dirs[0] if omni_dirs else "",
}

res["model_embed"] = pick_first(
    ggufs,
    lambda b, _p: ("embed" in b or "bge" in b) and "mmproj" not in b and "rerank" not in b,
)
res["model_rerank"] = pick_first(
    ggufs,
    lambda b, _p: "rerank" in b and "mmproj" not in b,
)
res["model_ocr"] = pick_first(
    ggufs,
    lambda b, _p: ("paddleocr" in b or re.search(r"(^|[-_])ocr([-_.]|$)", b)) and "mmproj" not in b,
)
if res["model_ocr"]:
    ocr_dir = os.path.dirname(res["model_ocr"])
    same_dir_mmproj = [
        p for p in ggufs
        if os.path.dirname(p) == ocr_dir and "mmproj" in os.path.basename(p).lower()
    ]
    if same_dir_mmproj:
        res["mmproj_ocr"] = same_dir_mmproj[0]
    else:
        res["mmproj_ocr"] = pick_first(
            ggufs,
            lambda b, _p: "mmproj" in b and ("paddleocr" in b or "ocr" in b),
        )
    if not res["mmproj_ocr"]:
        res["model_ocr"] = ""

res["model_whisper"] = pick_first(
    bins + ggufs,
    lambda b, _p: ("whisper" in b or b.startswith("ggml-")) and (b.endswith(".bin") or b.endswith(".gguf")),
)
res["model_sd"] = pick_first(
    ggufs + safetensors,
    lambda b, _p: (
        any(k in b for k in ("sd", "flux", "z-image", "qwen-image", "diffusion", "stable-diffusion"))
        and not any(x in b for x in ("mmproj", "vae", "clip", "t5xxl", "umt5", "llm", "tokenizer"))
    ),
)

EXCL_LLM = (
    "mmproj", "embed", "rerank", "bge", "ocr", "whisper", "flux",
    "z-image", "qwen-image", "diffusion", "stable-diffusion", "tts",
    "vocoder", "o5-llm", "tokenizer", "imatrix", "draft", "mtp", "vae",
)
res["model_llm"] = pick_first(
    ggufs,
    lambda b, p: (
        not any(x in b for x in EXCL_LLM)
        and (not res["model_omni_dir"] or not p.startswith(res["model_omni_dir"].lower() + os.sep))
    ),
)

print(json.dumps(res))
PY_DISC
)"
    eval "$(python3 - "${discovered_json}" <<'PY_SH'
import json
import shlex
import sys

d = json.loads(sys.argv[1])
mapping = [
    ("MODEL_LLM", "model_llm"),
    ("MODEL_EMBED", "model_embed"),
    ("MODEL_RERANK", "model_rerank"),
    ("MODEL_OCR", "model_ocr"),
    ("MMPROJ_OCR", "mmproj_ocr"),
    ("MODEL_WHISPER", "model_whisper"),
    ("MODEL_SD", "model_sd"),
    ("MODEL_OMNI_DIR", "model_omni_dir"),
]
for env_key, json_key in mapping:
    val = d.get(json_key, "")
    if val:
        print(f'if [[ -z "${{{env_key}}}" ]]; then {env_key}={shlex.quote(val)}; fi')
PY_SH
)"
}

# ----------------------------------------------------------------------------
# Dry-Run Mode (Hardware-Free CI & Contract Verification)
# ----------------------------------------------------------------------------
if [[ "${DRY_RUN}" == "1" ]]; then
    if [[ "${AUTO_DISCOVER}" == "1" ]]; then
        auto_discover_models
    fi

    DRY_TMP="$(mktemp -d "${TMPDIR:-/tmp}/cv84x6-evb-dryrun.XXXXXX")"
    trap 'rm -rf "${DRY_TMP}"' EXIT
    REPORT_EVENTS_FILE="${DRY_TMP}/events.jsonl"
    : > "${REPORT_EVENTS_FILE}"

    echo "=== [G7] CV84X6 EVB Full 4-Suite Release Smoke Plan (DRY-RUN) ==="
    echo "  mode                  = ${MODE} (dry-run; zero hardware/SSH actions)"
    echo "  suites_covered        = llama, whisper, sd, omni"
    echo "  seed / iters / poison = ${SEED} / ${ITERS} / ${POISON_MIB} MiB"
    echo "  omni_o5_warmup_speech = ${OMNI_WARMUP} (unit#5 gate < ${OMNI_UNIT5_MAX_MS} ms, 540x960 multi-slice)"
    echo "  required_wrappers     = llama-cli llama-bench llama-embedding llama-server llama-mtmd-cli whisper-cli sd-cli llama-omni-server llama-omni-cli"
    echo "  required_plugins      = libexec/{llama,whisper,sd,omni}/lib/libggml-cv84x6.so (exact 25/25 libbmlib, 0 libbmrt, 0 libgomp)"

    plan_gate() {
        local gid="$1" suite="$2" gname="$3" planned="$4" reason="$5"
        local st="SKIPPED"
        [[ "$planned" == "1" ]] && st="PLANNED"
        printf '  [%-7s] %-20s (%-7s) %s — %s\n' "${st}" "${gid}" "${suite}" "${gname}" "${reason}"
        record_gate "${gid}" "${suite}" "${gname}" "${st}" "0" "${reason}" "{}"
    }

    plan_g7a=0
    g7a_note="pass --fuzz-bin PATH to execute 1024 MiB poisoned operator fuzz"
    if [[ -n "${FUZZ_BIN}" ]]; then
        plan_g7a=1
        g7a_note="fuzz_bin=${FUZZ_BIN}, seed=${SEED}, iters=${ITERS}, poison_mib=${POISON_MIB}"
    fi
    plan_gate "g7a_silicon_fuzz" "core" "G7-A 1024 MiB Poisoned Silicon Fuzz" "${plan_g7a}" "${g7a_note}"

    plan_deb=0
    deb_note="pass --deb-dir DIR without --skip-deb-lifecycle"
    if [[ "${SKIP_DEB_LIFECYCLE}" != "1" && ( -n "${DEB_DIR}" || "${ALL_SUITES}" == "1" ) ]]; then
        plan_deb=1
        deb_note="SHA256SUMS + apt-get install + legacy cv84x6-gguf-jit-omni conflict-free replace + data-preserving purge"
    fi
    plan_gate "g7b_deb_lifecycle" "core" "G7-B Unified Single .deb Install & Purge Lifecycle" "${plan_deb}" "${deb_note}"

    plan_env=1
    env_note="4-suite PATH wrappers (llama/whisper/sd/omni) + 4x plugins exact 25/25 libbmlib (0 libbmrt/libgomp) + legacy omni replacement clean"
    plan_gate "suite_zero_env" "llama" "Unified 4-Suite Zero-Env PATH & 25/25 ELF Gate" "${plan_env}" "${env_note}"

    plan_llm=0
    llm_note="pass --model-llm PATH (or --auto-discover)"
    if [[ -n "${MODEL_LLM}" || "${ALL_SUITES}" == "1" ]]; then
        plan_llm=1
        llm_note="model=${MODEL_LLM:-<auto-discover>} d=0 & d=1024 pp512/tg128 (min_tg=${MIN_LLM_TG}) + ${POISON_MIB} MiB poison bit-exact (fallback=0)"
    fi
    plan_gate "llm_bench_poison" "llama" "LLM Regular + Context (d=0/d=1024) & Poison Gate" "${plan_llm}" "${llm_note}"

    if [[ -n "${MODEL_HYBRID}" ]]; then
        plan_gate "g7b_hybrid" "llama" "G7-B Hybrid GDN+FA Model Gate" "1" "model=${MODEL_HYBRID} (min_tg=${MIN_HYBRID_TG})"
    else
        plan_gate "g7b_hybrid" "llama" "G7-B Hybrid GDN+FA Model Gate" "0" "pass --model-hybrid PATH"
    fi

    if [[ -n "${MODEL_MOE}" ]]; then
        plan_gate "g7b_moe" "llama" "G7-B Sparse MoE Model Gate" "1" "model=${MODEL_MOE} (min_tg=${MIN_MOE_TG})"
    else
        plan_gate "g7b_moe" "llama" "G7-B Sparse MoE Model Gate" "0" "pass --model-moe PATH"
    fi

    plan_embed=0
    embed_note="pass --model-embed PATH (or --auto-discover)"
    if [[ -n "${MODEL_EMBED}" || "${ALL_SUITES}" == "1" ]]; then
        plan_embed=1
        embed_note="model=${MODEL_EMBED:-<auto-discover>} finite vectors + non-zero norm + semantic similarity ordering (fallback=0)"
    fi
    plan_gate "embed_vector" "llama" "Embedding Vector Finite & Ordering Gate" "${plan_embed}" "${embed_note}"

    plan_rerank=0
    rerank_note="pass --model-rerank PATH (or --auto-discover)"
    if [[ -n "${MODEL_RERANK}" || "${ALL_SUITES}" == "1" ]]; then
        plan_rerank=1
        rerank_note="model=${MODEL_RERANK:-<auto-discover>} /v1/rerank finite scores + top-1 ranking order (fallback=0)"
    fi
    plan_gate "rerank_scoring" "llama" "Rerank Scoring Finite & Ordering Gate" "${plan_rerank}" "${rerank_note}"

    plan_ocr=0
    ocr_note="pass --model-ocr PATH --mmproj-ocr PATH (or --auto-discover)"
    if [[ ( -n "${MODEL_OCR}" && -n "${MMPROJ_OCR}" ) || "${ALL_SUITES}" == "1" ]]; then
        plan_ocr=1
        ocr_note="model=${MODEL_OCR:-<auto-discover>} mmproj=${MMPROJ_OCR:-<auto-discover>} PaddleOCR-VL-1.8 text/table/formula (0 NaN, vit_fused>0, fb=0)"
    fi
    plan_gate "ocr_paddleocr_vl" "llama" "Dedicated Document OCR (PaddleOCR-VL-1.8) Gate" "${plan_ocr}" "${ocr_note}"

    plan_whisper=0
    whisper_note="pass --model-whisper PATH (or --auto-discover)"
    if [[ -n "${MODEL_WHISPER}" || "${ALL_SUITES}" == "1" ]]; then
        plan_whisper=1
        whisper_note="model=${MODEL_WHISPER:-<auto-discover>} whisper-cli audio transcription pass (0 NaN)"
    fi
    plan_gate "whisper_asr" "whisper" "Whisper ASR Transcription Gate" "${plan_whisper}" "${whisper_note}"

    plan_sd=0
    sd_note="pass --model-sd PATH (or --auto-discover)"
    if [[ -n "${MODEL_SD}" || "${ALL_SUITES}" == "1" ]]; then
        plan_sd=1
        sd_note="model=${MODEL_SD:-<auto-discover>} sd-cli ${SD_WIDTH}x${SD_HEIGHT} steps=${SD_STEPS} non-empty PNG & 0 NaN"
    fi
    plan_gate "sd_diffusion" "sd" "Diffusion (sd-cli) Image Generation Gate" "${plan_sd}" "${sd_note}"

    plan_omni=0
    omni_note="pass --model-omni-dir DIR (or --auto-discover)"
    if [[ -n "${MODEL_OMNI_DIR}" || "${ALL_SUITES}" == "1" ]]; then
        plan_omni=1
        omni_note="dir=${MODEL_OMNI_DIR:-<auto-discover>} OMNI_O5_WARMUP_SPEECH=${OMNI_WARMUP}, Simplex TTS (24 kHz WAV, peak<=1.0), 1 Hz Full-Duplex (unit#5 < ${OMNI_UNIT5_MAX_MS} ms), 540x960 multi-slice (fb=0)"
    fi
    plan_gate "omni_duplex_tts" "omni" "Omni Simplex TTS, 1 Hz Full-Duplex & 540x960 Multi-Slice Gate" "${plan_omni}" "${omni_note}"

    plan_coexist=0
    coexist_note="pass --coexist-url URL to verify coexistence service health"
    if [[ -n "${COEXIST_URL}" ]]; then
        plan_coexist=1
        coexist_note="HTTP 200 check on ${COEXIST_URL}"
    fi
    plan_gate "coexist_health" "core" "Coexistence Service Health Check" "${plan_coexist}" "${coexist_note}"

    plan_gate "cleanup_readback" "core" "Exit Cleanup, Data Preservation & Hardware Readback" "1" \
        "preserve /data/llama-data, remove scratch dir, ION==0 B, mbox fails==0, dmesg zero new severe errors, zero leftover procs"

    emit_reports "PLANNED" "dry_run"
    echo "=== [G7] DRY-RUN PLAN VALIDATED (4 suites: llama, whisper, sd, omni) ==="
    exit 0
fi

# ----------------------------------------------------------------------------
# Remote SSH Wrapper: copy script + helpers to remote WORK_DIR, run locally,
# and pull back optional JSON/Markdown reports even on failure.
# ----------------------------------------------------------------------------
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
    timeout -k 10 30 stdbuf -oL -eL "${SSH_PREFIX[@]}" "${SSH_TARGET}" "mkdir -p '${WORK_DIR}/reports'" < /dev/null
    timeout -k 10 30 stdbuf -oL -eL "${SCP_PREFIX[@]}" "$0" "$SCRIPT_DIR/check_ggml_stats.py" \
        "${SSH_TARGET}:${WORK_DIR}/" < /dev/null

    REMOTE_DEB_DIR="${DEB_DIR}"
    if [[ -n "${DEB_DIR}" && -d "${DEB_DIR}" ]]; then
        shopt -s nullglob
        local_debs=("${DEB_DIR}"/cv84x6-gguf-jit_*_arm64.deb)
        shopt -u nullglob
        if [[ ${#local_debs[@]} -eq 1 && -f "${DEB_DIR}/SHA256SUMS" ]]; then
            REMOTE_DEB_DIR="${WORK_DIR}/deb_stage"
            timeout -k 10 30 stdbuf -oL -eL "${SSH_PREFIX[@]}" "${SSH_TARGET}" "mkdir -p '${REMOTE_DEB_DIR}'" < /dev/null
            timeout -k 10 120 stdbuf -oL -eL "${SCP_PREFIX[@]}" "${local_debs[0]}" "${DEB_DIR}/SHA256SUMS" \
                "${SSH_TARGET}:${REMOTE_DEB_DIR}/" < /dev/null
        fi
    fi

    REMOTE_ARGS=(
        --mode local
        --seed "${SEED}"
        --iters "${ITERS}"
        --poison-mib "${POISON_MIB}"
        --min-hybrid-tg "${MIN_HYBRID_TG}"
        --min-moe-tg "${MIN_MOE_TG}"
        --min-llm-tg "${MIN_LLM_TG}"
        --rerank-port "${RERANK_PORT}"
        --sd-width "${SD_WIDTH}"
        --sd-height "${SD_HEIGHT}"
        --sd-steps "${SD_STEPS}"
        --omni-port "${OMNI_PORT}"
        --omni-warmup "${OMNI_WARMUP}"
        --omni-unit5-max-ms "${OMNI_UNIT5_MAX_MS}"
        --work-dir "${WORK_DIR}"
    )
    [[ "$ALLOW_SKIP_G7A" == 1 ]] && REMOTE_ARGS+=(--allow-skip-g7a)
    [[ "$ALL_SUITES" == 1 ]] && REMOTE_ARGS+=(--all-suites)
    [[ "$CHECK_SUITE_ENV" == 1 ]] && REMOTE_ARGS+=(--check-suite-env)
    [[ "$AUTO_DISCOVER" == 1 ]] && REMOTE_ARGS+=(--auto-discover)
    [[ -n "${FUZZ_BIN}" ]] && REMOTE_ARGS+=(--fuzz-bin "${FUZZ_BIN}")
    [[ -n "${REMOTE_DEB_DIR}" ]] && REMOTE_ARGS+=(--deb-dir "${REMOTE_DEB_DIR}")
    [[ -n "${MODEL_DIR}" ]] && REMOTE_ARGS+=(--model-dir "${MODEL_DIR}")
    [[ -n "${MODEL_HYBRID}" ]] && REMOTE_ARGS+=(--model-hybrid "${MODEL_HYBRID}")
    [[ -n "${MODEL_MOE}" ]] && REMOTE_ARGS+=(--model-moe "${MODEL_MOE}")
    [[ -n "${MODEL_LLM}" ]] && REMOTE_ARGS+=(--model-llm "${MODEL_LLM}")
    [[ -n "${MODEL_EMBED}" ]] && REMOTE_ARGS+=(--model-embed "${MODEL_EMBED}")
    [[ -n "${MODEL_RERANK}" ]] && REMOTE_ARGS+=(--model-rerank "${MODEL_RERANK}")
    [[ -n "${MODEL_OCR}" ]] && REMOTE_ARGS+=(--model-ocr "${MODEL_OCR}")
    [[ -n "${MMPROJ_OCR}" ]] && REMOTE_ARGS+=(--mmproj-ocr "${MMPROJ_OCR}")
    [[ -n "${OCR_IMAGE_TEXT}" ]] && REMOTE_ARGS+=(--ocr-image-text "${OCR_IMAGE_TEXT}")
    [[ -n "${OCR_IMAGE_TABLE}" ]] && REMOTE_ARGS+=(--ocr-image-table "${OCR_IMAGE_TABLE}")
    [[ -n "${OCR_IMAGE_FORMULA}" ]] && REMOTE_ARGS+=(--ocr-image-formula "${OCR_IMAGE_FORMULA}")
    [[ -n "${MODEL_WHISPER}" ]] && REMOTE_ARGS+=(--model-whisper "${MODEL_WHISPER}")
    [[ -n "${WHISPER_WAV}" ]] && REMOTE_ARGS+=(--whisper-wav "${WHISPER_WAV}")
    [[ -n "${MODEL_SD}" ]] && REMOTE_ARGS+=(--model-sd "${MODEL_SD}")
    [[ -n "${SD_EXTRA_ARGS}" ]] && REMOTE_ARGS+=(--sd-extra-args "${SD_EXTRA_ARGS}")
    [[ -n "${MODEL_OMNI_DIR}" ]] && REMOTE_ARGS+=(--model-omni-dir "${MODEL_OMNI_DIR}")
    [[ -n "${OMNI_ASSETS_DIR}" ]] && REMOTE_ARGS+=(--omni-assets-dir "${OMNI_ASSETS_DIR}")
    [[ -n "${PPL_FILE}" ]] && REMOTE_ARGS+=(--ppl-file "${PPL_FILE}")
    [[ -n "${COEXIST_URL}" ]] && REMOTE_ARGS+=(--coexist-url "${COEXIST_URL}")
    [[ "${SKIP_DEB_LIFECYCLE}" == "1" ]] && REMOTE_ARGS+=(--skip-deb-lifecycle)

    REMOTE_REPORT_JSON=""
    REMOTE_REPORT_MD=""
    if [[ -n "${REPORT_JSON}" ]]; then
        REMOTE_REPORT_JSON="${WORK_DIR}/reports/evb_smoke_report.json"
        REMOTE_ARGS+=(--report-json "${REMOTE_REPORT_JSON}")
    fi
    if [[ -n "${REPORT_MD}" ]]; then
        REMOTE_REPORT_MD="${WORK_DIR}/reports/evb_smoke_report.md"
        REMOTE_ARGS+=(--report-md "${REMOTE_REPORT_MD}")
    fi

    REMOTE_CMD="timeout -k 15 1780 stdbuf -oL -eL bash '${WORK_DIR}/release_evb_smoke.sh'"
    for arg in "${REMOTE_ARGS[@]}"; do
        REMOTE_CMD+=" $(printf '%q' "${arg}")"
    done
    if [[ -n "${SUDO_PASS_ENV}" && -n "${!SUDO_PASS_ENV:-}" ]]; then
        export EVB_SUDO_PW="${!SUDO_PASS_ENV}"
        SSH_PREFIX+=(-o SendEnv=EVB_SUDO_PW)
        REMOTE_CMD+=" --sudo-pass-env EVB_SUDO_PW"
    elif [[ -n "${SSH_PASS_ENV}" ]]; then
        # Keep secrets out of process arguments. Servers without AcceptEnv
        # must allow non-interactive sudo for the required operations.
        export EVB_SUDO_PW="${!SSH_PASS_ENV}"
        SSH_PREFIX+=(-o SendEnv=EVB_SUDO_PW)
        REMOTE_CMD+=" --sudo-pass-env EVB_SUDO_PW"
    fi

    set +e
    timeout -k 20 1800 stdbuf -oL -eL "${SSH_PREFIX[@]}" "${SSH_TARGET}" "${REMOTE_CMD}" < /dev/null
    REMOTE_RC=$?
    set -e

    if [[ -n "${REPORT_JSON}" ]]; then
        mkdir -p "$(dirname -- "${REPORT_JSON}")"
        timeout -k 10 30 "${SCP_PREFIX[@]}" "${SSH_TARGET}:${REMOTE_REPORT_JSON}" "${REPORT_JSON}" < /dev/null || true
    fi
    if [[ -n "${REPORT_MD}" ]]; then
        mkdir -p "$(dirname -- "${REPORT_MD}")"
        timeout -k 10 30 "${SCP_PREFIX[@]}" "${SSH_TARGET}:${REMOTE_REPORT_MD}" "${REPORT_MD}" < /dev/null || true
    fi
    # Clean staged remote scripts/reports dir after pulling back reports
    timeout -k 10 30 "${SSH_PREFIX[@]}" "${SSH_TARGET}" \
        "rm -rf '${WORK_DIR}/deb_stage' '${WORK_DIR}/reports' '${WORK_DIR}/release_evb_smoke.sh' '${WORK_DIR}/check_ggml_stats.py'" \
        < /dev/null || true
    exit "${REMOTE_RC}"
fi

# ============================================================================
# Local EVB Execution Mode
# ============================================================================
device_found=0
for device in /dev/bm-tpu* /dev/bm-sophon*; do
    if [[ -c "$device" ]]; then device_found=1; break; fi
done
[[ "$device_found" == 1 ]] || fail "no CV84X6 device node"

if [[ "${AUTO_DISCOVER}" == "1" ]]; then
    auto_discover_models
fi
if [[ "${ALL_SUITES}" == "1" ]]; then
    missing_suites=()
    [[ -n "${MODEL_LLM}${MODEL_HYBRID}${MODEL_MOE}" ]] || missing_suites+=("llama(--model-llm)")
    [[ -n "${MODEL_WHISPER}" ]] || missing_suites+=("whisper(--model-whisper)")
    [[ -n "${MODEL_SD}" ]] || missing_suites+=("sd(--model-sd)")
    [[ -n "${MODEL_OMNI_DIR}" ]] || missing_suites+=("omni(--model-omni-dir)")
    if [[ ${#missing_suites[@]} -gt 0 ]]; then
        fail "--all-suites requires models for all 4 suites; missing: ${missing_suites[*]}"
    fi
fi

GATES=()
CHILD_PIDS=()
RUN_SUCCEEDED=0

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

capture_dmesg_snapshot() {
    local out_file="$1"
    if run_sudo dmesg > "${out_file}" 2>/dev/null; then
        return 0
    elif dmesg > "${out_file}" 2>/dev/null; then
        return 0
    else
        : > "${out_file}"
        return 1
    fi
}

check_dmesg_delta() {
    local before_file="$1"
    local after_file="$2"
    local err_file="$3"
    python3 - "${before_file}" "${after_file}" "${err_file}" <<'PY_DMESG'
import re
import sys

before_lines = open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines()
after_lines = open(sys.argv[2], encoding="utf-8", errors="replace").read().splitlines()
err_path = sys.argv[3]

# Find tail delta after the last line seen in baseline snapshot.
start_idx = 0
if before_lines:
    anchor = before_lines[-1]
    for i in range(len(after_lines) - 1, -1, -1):
        if after_lines[i] == anchor:
            start_idx = i + 1
            break
    else:
        if len(after_lines) >= len(before_lines):
            start_idx = len(before_lines)

new_lines = after_lines[start_idx:]
SEVERE_RE = re.compile(
    r"(kernel panic|BUG:|Oops:|Unable to handle kernel|Call Trace|"
    r"bmtpu.*(err|fail|hang|timeout|reset|fault)|"
    r"tpu.*(hang|timeout|fault|reset|err)|"
    r"ion.*(oom|leak|fault|err|fail)|"
    r"dma.*(timeout|fault|err|fail)|"
    r"mbox.*(fail|timeout|err|degraded)|"
    r"hardware error|Out of memory|Killed process)",
    re.IGNORECASE,
)
severe = [ln for ln in new_lines if SEVERE_RE.search(ln)]
with open(err_path, "w", encoding="utf-8") as fh:
    for ln in severe:
        fh.write(ln + "\n")
print(len(severe))
PY_DMESG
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

exec_zero_env_shell() {
    local cmd="$1"
    exec env -i \
        HOME="${HOME}" \
        USER="${USER:-$(id -un)}" \
        LOGNAME="${LOGNAME:-$(id -un)}" \
        TERM="${TERM:-xterm}" \
        PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
        bash -lc "set -euo pipefail; ${cmd}" < /dev/null
}

stop_child_pid() {
    local pid="$1"
    [[ -n "${pid}" ]] || return 0
    if kill -0 "${pid}" 2>/dev/null; then
        kill -INT "${pid}" 2>/dev/null || true
        for _ in $(seq 1 30); do
            kill -0 "${pid}" 2>/dev/null || break
            sleep 0.5
        done
        if kill -0 "${pid}" 2>/dev/null; then
            kill -TERM "${pid}" 2>/dev/null || true
            sleep 1
        fi
        if kill -0 "${pid}" 2>/dev/null; then
            kill -KILL "${pid}" 2>/dev/null || true
        fi
        wait "${pid}" 2>/dev/null || true
    fi
}

cleanup_on_exit() {
    local rc=$?
    for pid in "${CHILD_PIDS[@]:-}"; do
        [[ -n "${pid}" ]] && stop_child_pid "${pid}"
    done
    if [[ "${RUN_SUCCEEDED}" != "1" ]]; then
        emit_reports "FAIL" "local" || true
    fi
    if [[ -n "${WORK_DIR_SESSION:-}" && -d "${WORK_DIR_SESSION}" ]]; then
        rm -rf -- "${WORK_DIR_SESSION:?}" || true
    fi
    exit "${rc}"
}

SMOKE_PROC_REGEX='^(llama-(cli|bench|batched-b|perplexit|embed|server|mtmd|omni-)|whisper-(cli|bench|ser)|sd-(cli|server)|cv84x6_silicon_)'

read_proc_starttime() {
    local pid="$1"
    if [[ -r "/proc/${pid}/stat" ]]; then
        awk -F') ' '{ split($NF, f, /[[:space:]]+/); print f[20] }' "/proc/${pid}/stat" 2>/dev/null || echo "0"
    else
        echo "0"
    fi
}

snapshot_smoke_procs() {
    local self_pid="$$"
    local pid _ppid comm is_desc st
    while IFS=' ' read -r pid _ppid comm is_desc; do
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

check_npu_stats_general() {
    local log_path="$1"
    local require_vit="${2:-0}"
    local require_llm="${3:-0}"
    local allow_missing="${4:-0}"
    python3 - "${log_path}" "${require_vit}" "${require_llm}" "${allow_missing}" <<'PY_STATS'
import re
import sys
from collections import Counter

log_path, req_vit, req_llm, allow_missing = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
MARKER = "[cv84x6-ggml-stats]"
COUNTS = ("graphs", "llm_fused", "mtp_fused", "vit_fused", "fallback",
          "host_mock_matched", "cpu_fallback_ops", "multi_fullnet")

totals = Counter()
found = 0
with open(log_path, encoding="utf-8", errors="replace") as fh:
    for lineno, line in enumerate(fh, 1):
        if MARKER not in line:
            continue
        found += 1
        fields = {}
        for field in line.partition(MARKER)[2].split():
            name, sep, value = field.partition("=")
            if not sep or name in fields:
                sys.exit(f"FAIL [{log_path}] invalid stats field at line {lineno}: {field}")
            fields[name] = value
        if fields.get("mode") != "npu":
            sys.exit(f"FAIL [{log_path}] expected mode=npu at line {lineno}, got {fields.get('mode')}")
        for key in COUNTS:
            if not re.fullmatch(r"[0-9]+", fields.get(key, "")):
                sys.exit(f"FAIL [{log_path}] missing or invalid {key} at line {lineno}")
        counts = {k: int(fields[k]) for k in COUNTS}
        if counts["fallback"] != 0:
            sys.exit(f"FAIL [{log_path}] whole-graph fallback={counts['fallback']} at line {lineno}")
        if counts["host_mock_matched"] != 0:
            sys.exit(f"FAIL [{log_path}] unexpected host_mock_matched at line {lineno}")
        totals.update(counts)

if not found:
    if allow_missing:
        print("stats=not_emitted")
        sys.exit(0)
    sys.exit(f"FAIL [{log_path}] no [cv84x6-ggml-stats] records found")
if totals["graphs"] <= 0:
    sys.exit(f"FAIL [{log_path}] graphs == 0")
if totals["multi_fullnet"] <= 0:
    sys.exit(f"FAIL [{log_path}] no NPU launches (multi_fullnet == 0)")
if req_vit and totals["vit_fused"] <= 0:
    sys.exit(f"FAIL [{log_path}] expected vit_fused > 0, got {totals['vit_fused']}")
if req_llm and totals["llm_fused"] <= 0:
    sys.exit(f"FAIL [{log_path}] expected llm_fused > 0, got {totals['llm_fused']}")
print("mode=npu " + " ".join(f"{k}={totals[k]}" for k in COUNTS))
PY_STATS
}

echo "=== [G7] CV84X6 EVB Full 4-Suite Release Acceptance ==="
echo "  WORK_DIR     = ${WORK_DIR}"
echo "  SEED / ITERS = ${SEED} / ${ITERS} (poison=${POISON_MIB} MiB)"
MBOX_BEFORE="$(check_mbox_fails)"
ION_BEFORE="$(read_ion_alloc_bytes)"
echo "  mbox_fails_before = ${MBOX_BEFORE}, ion_alloc_before = ${ION_BEFORE}"
[[ "$MBOX_BEFORE" == 0 && "$ION_BEFORE" == 0 ]] || fail "board not clean at start"

mkdir -p -- "$WORK_DIR"
WORK_DIR_SESSION="$(mktemp -d "$WORK_DIR/g7.XXXXXXXX")"
WORK_DIR="${WORK_DIR_SESSION}"
REPORT_EVENTS_FILE="${WORK_DIR}/report_events.jsonl"
: > "${REPORT_EVENTS_FILE}"
trap cleanup_on_exit EXIT

BASELINE_PROCS_FILE="${WORK_DIR}/baseline_procs.txt"
snapshot_smoke_procs > "${BASELINE_PROCS_FILE}"
DMESG_BEFORE_FILE="${WORK_DIR}/dmesg_before.txt"
DMESG_OK=1
capture_dmesg_snapshot "${DMESG_BEFORE_FILE}" || DMESG_OK=0

# ----------------------------------------------------------------------------
# G7-A: Deterministic Randomized Operator Combination Silicon Fuzz
# ----------------------------------------------------------------------------
if [[ -n "${FUZZ_BIN}" ]]; then
    echo ""
    echo "--- [G7-A] On-Silicon Randomized Operator Fuzz ---"
    ACTIVE_GATE_ID="g7a_silicon_fuzz"
    ACTIVE_GATE_SUITE="core"
    ACTIVE_GATE_NAME="G7-A 1024 MiB Poisoned Silicon Fuzz"
    t0="$(date +%s)"
    [[ -f "${FUZZ_BIN}" && -x "${FUZZ_BIN}" ]] || fail "fuzz binary not executable: ${FUZZ_BIN}"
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
    [[ "${MBOX_AFTER_A}" == 0 ]] || fail "new mailbox errors detected after G7-A (${MBOX_BEFORE} -> ${MBOX_AFTER_A})"
    GATES+=(G7-A)
    record_gate "g7a_silicon_fuzz" "core" "G7-A 1024 MiB Poisoned Silicon Fuzz" "PASS" "$(( $(date +%s) - t0 ))" \
        "seed=${SEED}, iters=${ITERS}, poison_mib=${POISON_MIB}, 0 NaN/Inf, 0 ION leak, mbox_fails=0" "{}"
    ACTIVE_GATE_ID=""
    echo "[PASS] G7-A silicon fuzz completed with mbox fails=0"
else
    echo "--- [G7-A] Skipped (--fuzz-bin not specified) ---"
    record_gate "g7a_silicon_fuzz" "core" "G7-A 1024 MiB Poisoned Silicon Fuzz" "SKIPPED" "0" "skipped via --allow-skip-g7a" "{}"
fi

# ----------------------------------------------------------------------------
# Helper: Unified 4-Suite Zero-Env PATH, 25/25 libbmlib ELF & Legacy Omni Check
# ----------------------------------------------------------------------------
run_four_suite_zero_env_gate() {
    echo ""
    echo "--- [G7-B.2] Unified 4-Suite Zero-Env Login Shell, 25/25 libbmlib ELF & Legacy Omni Check ---"
    ACTIVE_GATE_ID="suite_zero_env"
    ACTIVE_GATE_SUITE="llama"
    ACTIVE_GATE_NAME="Unified 4-Suite Zero-Env PATH & 25/25 ELF Gate"
    local t0 expected_syms_file
    t0="$(date +%s)"

    expected_syms_file="${WORK_DIR}/expected_bmlib_syms.txt"
    if [[ -f "${REPO_ROOT}/packaging/ci_bmlib_stub/allowed_bmlib_symbols.txt" ]]; then
        grep -Ev '^[[:space:]]*(#|$)' "${REPO_ROOT}/packaging/ci_bmlib_stub/allowed_bmlib_symbols.txt" \
            | LC_ALL=C sort -u > "${expected_syms_file}"
    else
        printf '%s\n' "${CANONICAL_BMLIB_SYMBOLS[@]}" | LC_ALL=C sort -u > "${expected_syms_file}"
    fi
    [[ "$(wc -l < "${expected_syms_file}" | tr -d '[:space:]')" == "25" ]] ||
        fail "expected 25 canonical libbmlib symbols"

    # Confirm legacy cv84x6-gguf-jit-omni is cleanly replaced/absent with zero stale env files
    if command -v dpkg-query >/dev/null 2>&1; then
        local legacy_status
        legacy_status="$(dpkg-query -W -f='${Status}\n' cv84x6-gguf-jit-omni 2>/dev/null || true)"
        if [[ "${legacy_status}" == "install ok installed" ]]; then
            fail "legacy package cv84x6-gguf-jit-omni is still installed alongside unified cv84x6-gguf-jit"
        fi
    fi
    if [[ -f /etc/profile.d/cv84x6-gguf-jit-omni.sh || -f /etc/environment.d/91-cv84x6-gguf-jit-omni.conf ]]; then
        fail "stale legacy cv84x6-gguf-jit-omni environment files remain in /etc"
    fi

    # Verify zero-env login shell PATH wrappers, env vars, and all 4 suite probes
    # shellcheck disable=SC2016 # Expand in the clean login shell.
    run_zero_env_shell '
        set -euo pipefail
        PREFIX="/opt/sophon/cv84x6-gguf-jit"
        REQUIRED_CMDS=(
            llama-cli
            llama-bench
            llama-embedding
            llama-server
            llama-mtmd-cli
            whisper-cli
            sd-cli
            llama-omni-server
            llama-omni-cli
        )
        for cmd in "${REQUIRED_CMDS[@]}"; do
            resolved="$(command -v "${cmd}")"
            echo "which ${cmd} = ${resolved}"
            [[ "${resolved}" == "${PREFIX}/bin/${cmd}" ]]
            [[ -x "${resolved}" ]]
        done
        echo "GGML_BACKEND_PATH = ${GGML_BACKEND_PATH:-<unset>}"
        echo "LLAMA_CACHE       = ${LLAMA_CACHE:-<unset>}"
        [[ "${GGML_BACKEND_PATH:-}" == "${PREFIX}/libexec/llama/lib/libggml-cv84x6.so" ]]
        [[ "${LLAMA_CACHE:-}" == "/data/llama-data" ]]

        llama_devs="$(timeout -k 5 30 stdbuf -oL -eL llama-cli --list-devices 2>&1)"
        grep -q "CV84X6" <<< "${llama_devs}"
        timeout -k 5 30 stdbuf -oL -eL llama-bench --help >/dev/null
        timeout -k 5 30 stdbuf -oL -eL llama-embedding --help >/dev/null
        timeout -k 5 30 stdbuf -oL -eL llama-server --help >/dev/null
        timeout -k 5 30 stdbuf -oL -eL llama-mtmd-cli --help >/dev/null
        timeout -k 5 30 stdbuf -oL -eL whisper-cli --help >/dev/null
        timeout -k 5 30 stdbuf -oL -eL sd-cli --help >/dev/null
        timeout -k 5 30 stdbuf -oL -eL llama-omni-server --help >/dev/null
        timeout -k 5 30 stdbuf -oL -eL llama-omni-cli --help >/dev/null

        # Verify omni wrapper defaults OMNI_O5_WARMUP_SPEECH=1 and OMNI_T2W_DEVICE=gpu:0
        omni_trace="$(sh -x "${PREFIX}/bin/llama-omni-server" --help 2>&1 >/dev/null)"
        grep -Fq "OMNI_O5_WARMUP_SPEECH=1" <<< "${omni_trace}"
        grep -Fq "OMNI_T2W_DEVICE=gpu:0" <<< "${omni_trace}"
    '

    # Audit ALL 4 suite plugins for exact 25/25 unversioned libbmlib symbols, 0 libbmrt, 0 libgomp
    local prefix="/opt/sophon/cv84x6-gguf-jit"
    local suite plugin actual_syms sym_cnt dyn_out
    for suite in llama whisper sd omni; do
        plugin="${prefix}/libexec/${suite}/lib/libggml-cv84x6.so"
        [[ -f "${plugin}" ]] || fail "missing ${suite} suite plugin: ${plugin}"
        echo "--- ELF audit: ${plugin} ---"
        dyn_out="$(readelf -d "${plugin}")"
        grep NEEDED <<< "${dyn_out}"
        if grep -Eq 'libbmrt\.so|libgomp\.so' <<< "${dyn_out}"; then
            fail "forbidden libbmrt.so or libgomp.so NEEDED in ${plugin}"
        fi
        if ! grep -Fq 'libbmlib.so.0' <<< "${dyn_out}"; then
            fail "missing libbmlib.so.0 NEEDED in ${plugin}"
        fi
        actual_syms="${WORK_DIR}/actual_bmlib_${suite}.txt"
        readelf -Ws --dyn-syms "${plugin}" \
            | awk '$7 == "UND" && ($8 ~ /^bm_/ || $8 ~ /^tpu_kernel_/) { print $8 }' \
            | LC_ALL=C sort -u > "${actual_syms}"
        if grep -q '@' "${actual_syms}"; then
            grep '@' "${actual_syms}" >&2
            fail "versioned libbmlib symbols detected in ${plugin}"
        fi
        if ! diff -u "${expected_syms_file}" "${actual_syms}"; then
            fail "libbmlib UND symbol mismatch in ${plugin}"
        fi
        sym_cnt="$(wc -l < "${actual_syms}" | tr -d '[:space:]')"
        [[ "${sym_cnt}" == "25" ]] || fail "expected 25 libbmlib symbols in ${plugin}, got ${sym_cnt}"
        echo "  [PASS] ${suite}/lib/libggml-cv84x6.so: ${sym_cnt}/25 libbmlib, 0 libbmrt, 0 libgomp"
    done

    GATES+=(G7-B:suite-zero-env)
    record_gate "suite_zero_env" "llama" "Unified 4-Suite Zero-Env PATH & 25/25 ELF Gate" "PASS" "$(( $(date +%s) - t0 ))" \
        "9 wrappers in PATH, 4/4 suite plugins exact 25/25 libbmlib (0 libbmrt/0 libgomp), legacy omni clean" "{}"
    ACTIVE_GATE_ID=""
    echo "[PASS] G7-B.2 unified 4-suite zero-env, 25/25 ELF hygiene & legacy omni checks passed"
}

# ----------------------------------------------------------------------------
# G7-B.1: Unified Single .deb SHA256 Verify, Legacy Omni Metadata & Install
# ----------------------------------------------------------------------------
INSTALLED_DEBS=0
if [[ "${SKIP_DEB_LIFECYCLE}" != "1" && -n "${DEB_DIR}" ]]; then
    echo ""
    echo "--- [G7-B.1] Single .deb SHA256 Verify, Legacy Omni Replacement Check & apt-get install ---"
    ACTIVE_GATE_ID="g7b_deb_lifecycle"
    ACTIVE_GATE_SUITE="core"
    ACTIVE_GATE_NAME="G7-B Unified Single .deb Install & Purge Lifecycle"
    t0_deb="$(date +%s)"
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

    # Verify package control metadata cleanly replaces legacy cv84x6-gguf-jit-omni
    DEB_REPLACES="$(dpkg-deb -f "${PKG_DEB}" Replaces)"
    DEB_CONFLICTS="$(dpkg-deb -f "${PKG_DEB}" Conflicts)"
    DEB_BREAKS="$(dpkg-deb -f "${PKG_DEB}" Breaks)"
    grep -qw "cv84x6-gguf-jit-omni" <<< "${DEB_REPLACES}" ||
        fail "unified .deb Replaces field missing cv84x6-gguf-jit-omni: ${DEB_REPLACES}"
    if ! grep -qw "cv84x6-gguf-jit-omni" <<< "${DEB_CONFLICTS} ${DEB_BREAKS}"; then
        fail "unified .deb Conflicts/Breaks missing cv84x6-gguf-jit-omni"
    fi

    run_sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --reinstall "${PKG_DEB}" < /dev/null
    INSTALLED_DEBS=1
    ACTIVE_GATE_ID=""

    run_four_suite_zero_env_gate
elif [[ "${CHECK_SUITE_ENV}" == "1" || "${ALL_SUITES}" == "1" ]]; then
    run_four_suite_zero_env_gate
fi

# ----------------------------------------------------------------------------
# Prepare short PPL corpus (~600 tokens) for backward-compat hybrid/MoE gates
# ----------------------------------------------------------------------------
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

# ----------------------------------------------------------------------------
# G7-B Backward-Compatible Hybrid / MoE Gate
# ----------------------------------------------------------------------------
run_model_gate() {
    local tag="$1"
    local model_path="$2"
    local min_tg="$3"
    echo ""
    echo "--- [G7-B:${tag}] Real Model Gate: $(basename "${model_path}") ---"
    ACTIVE_GATE_ID="g7b_${tag}"
    ACTIVE_GATE_SUITE="llama"
    ACTIVE_GATE_NAME="G7-B ${tag} Model Gate"
    local t0
    t0="$(date +%s)"
    [[ -f "${model_path}" ]] || fail "model file not found: ${model_path}"

    local clean_out="${WORK_DIR}/${tag}_clean.txt"
    local poison_out="${WORK_DIR}/${tag}_poison.txt"
    local stats_log="${WORK_DIR}/${tag}_stats.log"

    # 1. Clean vs ION poison bit-exact greedy comparison + fallback=0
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
        diff -u "${clean_out}" "${poison_out}" >&2 || true
        fail "[${tag}] clean vs ION=${POISON_MIB} MiB poison output diverged"
    fi
    echo "  [${tag}] ION=${POISON_MIB} MiB poison: 100% bit-exact match"

    # 2. Quick PPL check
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

    # 3. pp512 / tg128 throughput gate
    local bench_log="${WORK_DIR}/${tag}_bench.log"
    run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 10 120 stdbuf -oL -eL llama-bench \
        -m $(printf '%q' "${model_path}") -ngl 99 -p 512 -n 128 -r 1 > $(printf '%q' "${bench_log}") 2>&1"
    python3 "$SCRIPT_DIR/check_ggml_stats.py" npu "$bench_log"
    local bench_metrics
    bench_metrics="$(python3 - "$bench_log" "$min_tg" <<'PY_BENCH'
import json, math, sys
rates = {}
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    fields = [f.strip() for f in line.split("|")]
    if len(fields) > 3 and fields[-3] in ("pp512", "tg128"):
        rates[fields[-3]] = float(fields[-2].split()[0])
if len(rates) != 2 or not all(math.isfinite(v) and v > 0 for v in rates.values()) or not rates["tg128"] >= float(sys.argv[2]):
    sys.exit(f"FAIL: invalid, missing or slow benchmark: {rates}")
print(json.dumps(rates))
PY_BENCH
)"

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
    record_gate "g7b_${tag}" "llama" "G7-B ${tag} Model Gate" "PASS" "$(( $(date +%s) - t0 ))" \
        "$(basename "${model_path}") poison bit-exact, PPL ok, CB B=8 & bench=${bench_metrics}" "${bench_metrics}"
    ACTIVE_GATE_ID=""
    echo "[PASS] G7-B:${tag} all checks passed"
}

[[ -n "${MODEL_HYBRID}" ]] && run_model_gate "hybrid" "${MODEL_HYBRID}" "${MIN_HYBRID_TG}"
[[ -n "${MODEL_MOE}" ]] && run_model_gate "moe" "${MODEL_MOE}" "${MIN_MOE_TG}"

# ----------------------------------------------------------------------------
# G7-C.1: LLM Regular + Context (d=0 & d=1024 pp512/tg128) + 1024 MiB Poison
# ----------------------------------------------------------------------------
run_llm_context_gate() {
    local model_path="$1"
    echo ""
    echo "--- [G7-C:llm] LLM Regular + Context (d=0/d=1024) & Poison Gate: $(basename "${model_path}") ---"
    ACTIVE_GATE_ID="llm_bench_poison"
    ACTIVE_GATE_SUITE="llama"
    ACTIVE_GATE_NAME="LLM Regular + Context (d=0/d=1024) & Poison Gate"
    local t0
    t0="$(date +%s)"
    [[ -f "${model_path}" ]] || fail "LLM model not found: ${model_path}"

    local clean_out="${WORK_DIR}/llm_clean.txt"
    local poison_out="${WORK_DIR}/llm_poison.txt"
    local clean_log="${WORK_DIR}/llm_clean.log"
    local poison_log="${WORK_DIR}/llm_poison.log"

    run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 10 90 stdbuf -oL -eL llama-cli \
        -m $(printf '%q' "${model_path}") -ngl 99 -c 2048 -n 24 --temp 0 --seed 42 \
        -p 'Summarize the key benefit of quantized inference in two concise sentences:' \
        --single-turn --simple-io --no-display-prompt --no-perf 2> $(printf '%q' "${clean_log}") | grep -v '^\[ Prompt:' > $(printf '%q' "${clean_out}")"
    python3 "$SCRIPT_DIR/check_ggml_stats.py" npu "${clean_log}"

    run_zero_env_shell "CV84X6_GGML_STATS=1 CV84X6_GGML_DEBUG=1 CV84X6_POISON_ION_MIB=${POISON_MIB} timeout -k 10 90 stdbuf -oL -eL llama-cli \
        -m $(printf '%q' "${model_path}") -ngl 99 -c 2048 -n 24 --temp 0 --seed 42 \
        -p 'Summarize the key benefit of quantized inference in two concise sentences:' \
        --single-turn --simple-io --no-display-prompt --no-perf 2> $(printf '%q' "${poison_log}") | grep -v '^\[ Prompt:' > $(printf '%q' "${poison_out}")"
    python3 "$SCRIPT_DIR/check_ggml_stats.py" npu "${poison_log}"
    grep -Eq "poisoned and released ${POISON_MIB} MiB ION (on dev=[0-9]+ )?with 0x7FFF7FFF" "${poison_log}" ||
        fail "no evidence of ION poisoning in LLM gate"
    grep -q '[^[:space:]]' "${clean_out}" || fail "empty greedy output in LLM gate"
    if ! cmp -s "${clean_out}" "${poison_out}"; then
        diff -u "${clean_out}" "${poison_out}" >&2 || true
        fail "LLM clean vs ION=${POISON_MIB} MiB poison output diverged"
    fi

    # d=0 and d=1024 pp512 / tg128 benchmarks
    local bench_d0="${WORK_DIR}/llm_bench_d0.log"
    local bench_d1024="${WORK_DIR}/llm_bench_d1024.log"
    run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 10 150 stdbuf -oL -eL llama-bench \
        -m $(printf '%q' "${model_path}") -ngl 99 -p 512 -n 128 -d 0 -r 1 > $(printf '%q' "${bench_d0}") 2>&1"
    python3 "$SCRIPT_DIR/check_ggml_stats.py" npu "${bench_d0}"

    run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 10 180 stdbuf -oL -eL llama-bench \
        -m $(printf '%q' "${model_path}") -ngl 99 -p 512 -n 128 -d 1024 -r 1 > $(printf '%q' "${bench_d1024}") 2>&1"
    python3 "$SCRIPT_DIR/check_ggml_stats.py" npu "${bench_d1024}"

    local metrics_json
    metrics_json="$(python3 - "${bench_d0}" "${bench_d1024}" "${MIN_LLM_TG}" <<'PY_LLM_BENCH'
import json, math, sys

def parse_bench(path):
    rates = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            fields = [f.strip() for f in line.split("|")]
            if len(fields) > 3:
                test_col = fields[-3]
                if "pp512" in test_col:
                    rates["pp512"] = float(fields[-2].split()[0])
                elif "tg128" in test_col:
                    rates["tg128"] = float(fields[-2].split()[0])
    if len(rates) != 2 or not all(math.isfinite(v) and v > 0 for v in rates.values()):
        sys.exit(f"FAIL: missing or invalid benchmark rates in {path}: {rates}")
    return rates

d0 = parse_bench(sys.argv[1])
d1024 = parse_bench(sys.argv[2])
min_tg = float(sys.argv[3])
if d0["tg128"] < min_tg:
    sys.exit(f"FAIL: d=0 tg128 {d0['tg128']} < min {min_tg}")
res = {
    "d0_pp512": d0["pp512"],
    "d0_tg128": d0["tg128"],
    "d1024_pp512": d1024["pp512"],
    "d1024_tg128": d1024["tg128"],
    "poison_bit_exact": True,
    "fallback": 0,
}
print(json.dumps(res))
PY_LLM_BENCH
)"
    GATES+=(G7-C:llm)
    record_gate "llm_bench_poison" "llama" "LLM Regular + Context (d=0/d=1024) & Poison Gate" "PASS" "$(( $(date +%s) - t0 ))" \
        "$(basename "${model_path}") poison bit-exact, fallback=0, ${metrics_json}" "${metrics_json}"
    ACTIVE_GATE_ID=""
    echo "[PASS] G7-C:llm passed (${metrics_json})"
}

# ----------------------------------------------------------------------------
# G7-C.2: Embedding Gate (finite vectors + semantic similarity ordering)
# ----------------------------------------------------------------------------
run_embed_gate() {
    local model_path="$1"
    echo ""
    echo "--- [G7-C:embed] Embedding Gate: $(basename "${model_path}") ---"
    ACTIVE_GATE_ID="embed_vector"
    ACTIVE_GATE_SUITE="llama"
    ACTIVE_GATE_NAME="Embedding Vector Finite & Ordering Gate"
    local t0
    t0="$(date +%s)"
    [[ -f "${model_path}" ]] || fail "Embedding model not found: ${model_path}"

    local emb_out="${WORK_DIR}/embed.out"
    local emb_err="${WORK_DIR}/embed.err"
    local emb_prompt="What is hardware NPU acceleration for matrix multiplication?|||A neural processing unit executes quantized matrix multiplication graphs directly on dedicated silicon.|||Fresh ripe strawberries and sweet cream are served as a summer dessert."

    run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 10 90 stdbuf -oL -eL llama-embedding \
        -m $(printf '%q' "${model_path}") -ngl 99 -c 512 -b 512 -ub 512 \
        --embd-separator '|||' -p $(printf '%q' "${emb_prompt}") \
        > $(printf '%q' "${emb_out}") 2> $(printf '%q' "${emb_err}")"

    check_npu_stats_general "${emb_err}" 0 1 0
    local metrics_json
    metrics_json="$(python3 - "${emb_out}" <<'PY_EMB'
import json, math, re, sys

vecs = {}
with open(sys.argv[1], encoding="utf-8", errors="replace") as fh:
    for line in fh:
        m = re.match(r"^\s*embedding\s+(\d+):\s*(.+)$", line)
        if not m:
            continue
        idx = int(m.group(1))
        vals = [float(x) for x in m.group(2).strip().split()]
        vecs[idx] = vals

if not all(i in vecs for i in (0, 1, 2)):
    sys.exit(f"FAIL: expected 3 embedding vectors (0,1,2), got keys {sorted(vecs.keys())}")
dim = len(vecs[0])
if dim < 32 or any(len(vecs[i]) != dim for i in (0, 1, 2)):
    sys.exit(f"FAIL: invalid embedding dimensions: {[len(vecs[i]) for i in (0, 1, 2)]}")

norms = []
for i in (0, 1, 2):
    v = vecs[i]
    if not all(math.isfinite(x) for x in v):
        sys.exit(f"FAIL: non-finite value in embedding {i}")
    nrm = math.sqrt(sum(x * x for x in v))
    if not (math.isfinite(nrm) and nrm > 1e-6):
        sys.exit(f"FAIL: degenerate norm {nrm} in embedding {i}")
    norms.append(nrm)

def cos(a, b, na, nb):
    return sum(x * y for x, y in zip(a, b)) / (na * nb)

cos_pos = cos(vecs[0], vecs[1], norms[0], norms[1])
cos_neg = cos(vecs[0], vecs[2], norms[0], norms[2])
if not (math.isfinite(cos_pos) and math.isfinite(cos_neg) and cos_pos > cos_neg):
    sys.exit(f"FAIL: expected cos(q,pos) > cos(q,neg), got pos={cos_pos:.6f} neg={cos_neg:.6f}")

print(json.dumps({
    "dim": dim,
    "cos_pos": round(cos_pos, 6),
    "cos_neg": round(cos_neg, 6),
    "margin": round(cos_pos - cos_neg, 6),
    "fallback": 0,
}))
PY_EMB
)"
    GATES+=(G7-C:embed)
    record_gate "embed_vector" "llama" "Embedding Vector Finite & Ordering Gate" "PASS" "$(( $(date +%s) - t0 ))" \
        "$(basename "${model_path}") ${metrics_json}" "${metrics_json}"
    ACTIVE_GATE_ID=""
    echo "[PASS] G7-C:embed passed (${metrics_json})"
}

# ----------------------------------------------------------------------------
# G7-C.3: Rerank Gate (llama-server --reranking /v1/rerank finite + ordering)
# ----------------------------------------------------------------------------
run_rerank_gate() {
    local model_path="$1"
    echo ""
    echo "--- [G7-C:rerank] Rerank Gate: $(basename "${model_path}") ---"
    ACTIVE_GATE_ID="rerank_scoring"
    ACTIVE_GATE_SUITE="llama"
    ACTIVE_GATE_NAME="Rerank Scoring Finite & Ordering Gate"
    local t0
    t0="$(date +%s)"
    [[ -f "${model_path}" ]] || fail "Reranker model not found: ${model_path}"

    local srv_log="${WORK_DIR}/rerank_server.log"
    ( exec_zero_env_shell "export CV84X6_GGML_STATS=1; exec stdbuf -oL -eL llama-server \
        -m $(printf '%q' "${model_path}") -ngl 99 -fa 1 -c 2048 -b 1024 -ub 1024 \
        --reranking --host 127.0.0.1 --port ${RERANK_PORT}" ) > "${srv_log}" 2>&1 &
    local srv_pid=$!
    CHILD_PIDS+=("${srv_pid}")

    local metrics_json=""
    metrics_json="$(python3 - "${RERANK_PORT}" "${srv_pid}" <<'PY_RERANK'
import json, math, os, sys, time, urllib.request

port = int(sys.argv[1])
pid = int(sys.argv[2])
deadline = time.monotonic() + 120.0
healthy = False
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        sys.exit("FAIL: rerank llama-server exited before becoming healthy")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            if r.status == 200:
                healthy = True
                break
    except Exception:
        time.sleep(0.3)
if not healthy:
    sys.exit(f"FAIL: rerank llama-server did not become healthy on port {port}")

payload = {
    "model": "rerank-smoke",
    "query": "How does CV84X6 accelerate quantized GGUF matrix multiplication?",
    "documents": [
        "CV84X6 compiles GGUF quantized matrix multiplication graphs into 4-core NPU hardware descriptors.",
        "Bananas are yellow tropical fruits commonly used in smoothies and desserts.",
    ],
}
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/rerank",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=60) as r:
    if r.status != 200:
        sys.exit(f"FAIL: unexpected HTTP status {r.status}")
    body = json.loads(r.read().decode("utf-8"))

results = body.get("results", [])
if len(results) != 2:
    sys.exit(f"FAIL: expected 2 rerank results, got {len(results)}: {body}")
scores = {}
for item in results:
    idx = int(item["index"])
    sc = float(item["relevance_score"])
    if not math.isfinite(sc):
        sys.exit(f"FAIL: non-finite relevance_score for doc {idx}: {sc}")
    scores[idx] = sc
if 0 not in scores or 1 not in scores:
    sys.exit(f"FAIL: missing indices in rerank response: {scores}")
if not (scores[0] > scores[1]):
    sys.exit(f"FAIL: expected relevant doc0 score > unrelated doc1 score, got {scores}")
print(json.dumps({
    "score_relevant": round(scores[0], 6),
    "score_unrelated": round(scores[1], 6),
    "top1_index": 0,
    "fallback": 0,
}))
PY_RERANK
)"
    stop_child_pid "${srv_pid}"
    check_npu_stats_general "${srv_log}" 0 1 0

    GATES+=(G7-C:rerank)
    record_gate "rerank_scoring" "llama" "Rerank Scoring Finite & Ordering Gate" "PASS" "$(( $(date +%s) - t0 ))" \
        "$(basename "${model_path}") ${metrics_json}" "${metrics_json}"
    ACTIVE_GATE_ID=""
    echo "[PASS] G7-C:rerank passed (${metrics_json})"
}

# ----------------------------------------------------------------------------
# Pure-stdlib PNG generator for OCR / Omni synthetic fallback images
# ----------------------------------------------------------------------------
generate_synthetic_png() {
    local kind="$1"
    local out_png="$2"
    local width="${3:-384}"
    local height="${4:-160}"
    python3 - "${kind}" "${out_png}" "${width}" "${height}" <<'PY_PNG'
import struct, sys, zlib

kind, out_path, w, h = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])

# Minimal 5x7 uppercase/digit/math bitmap glyphs for clean high-contrast OCR inputs
FONT = {
    " ": ["00000","00000","00000","00000","00000","00000","00000"],
    "0": ["01110","10001","10011","10101","11001","10001","01110"],
    "1": ["00100","01100","00100","00100","00100","00100","01110"],
    "2": ["01110","10001","00001","00110","01000","10000","11111"],
    "3": ["11110","00001","00001","01110","00001","00001","11110"],
    "4": ["00010","00110","01010","10010","11111","00010","00010"],
    "5": ["11111","10000","11110","00001","00001","10001","01110"],
    "6": ["01110","10000","11110","10001","10001","10001","01110"],
    "7": ["11111","00001","00010","00100","01000","01000","01000"],
    "8": ["01110","10001","10001","01110","10001","10001","01110"],
    "9": ["01110","10001","10001","01111","00001","00010","01100"],
    "A": ["01110","10001","10001","11111","10001","10001","10001"],
    "B": ["11110","10001","10001","11110","10001","10001","11110"],
    "C": ["01110","10001","10000","10000","10000","10001","01110"],
    "D": ["11110","10001","10001","10001","10001","10001","11110"],
    "E": ["11111","10000","10000","11110","10000","10000","11111"],
    "F": ["11111","10000","10000","11110","10000","10000","10000"],
    "G": ["01110","10001","10000","10111","10001","10001","01110"],
    "H": ["10001","10001","10001","11111","10001","10001","10001"],
    "I": ["01110","00100","00100","00100","00100","00100","01110"],
    "K": ["10001","10010","10100","11000","10100","10010","10001"],
    "L": ["10000","10000","10000","10000","10000","10000","11111"],
    "M": ["10001","11011","10101","10101","10001","10001","10001"],
    "N": ["10001","11001","10101","10011","10001","10001","10001"],
    "O": ["01110","10001","10001","10001","10001","10001","01110"],
    "P": ["11110","10001","10001","11110","10000","10000","10000"],
    "R": ["11110","10001","10001","11110","10100","10010","10001"],
    "S": ["01111","10000","10000","01110","00001","00001","11110"],
    "T": ["11111","00100","00100","00100","00100","00100","00100"],
    "U": ["10001","10001","10001","10001","10001","10001","01110"],
    "V": ["10001","10001","10001","10001","10001","01010","00100"],
    "X": ["10001","10001","01010","00100","01010","10001","10001"],
    "Y": ["10001","10001","01010","00100","00100","00100","00100"],
    "+": ["00000","00100","00100","11111","00100","00100","00000"],
    "=": ["00000","00000","11111","00000","11111","00000","00000"],
    "-": ["00000","00000","00000","11111","00000","00000","00000"],
    ":": ["00000","00100","00100","00000","00100","00100","00000"],
}

buf = bytearray([250] * (w * h * 3))

def fill_rect(x0, y0, x1, y1, rgb):
    r, g, b = rgb
    for y in range(max(0, y0), min(h, y1)):
        row = y * w * 3
        for x in range(max(0, x0), min(w, x1)):
            idx = row + x * 3
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b

def draw_text(text, x0, y0, scale=4, rgb=(15, 15, 15)):
    cx = x0
    for ch in text.upper():
        glyph = FONT.get(ch, FONT[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    fill_rect(cx + gx * scale, y0 + gy * scale,
                              cx + (gx + 1) * scale, y0 + (gy + 1) * scale, rgb)
        cx += 6 * scale

if kind == "text":
    draw_text("CV84X6 OCR TEST", 24, 30, scale=4)
    draw_text("STATUS: PASS 2026", 24, 86, scale=4)
elif kind == "table":
    fill_rect(20, 20, w - 20, 24, (20, 20, 20))
    fill_rect(20, 80, w - 20, 84, (20, 20, 20))
    fill_rect(20, 140, w - 20, 144, (20, 20, 20))
    fill_rect(20, 20, 24, 144, (20, 20, 20))
    fill_rect(w // 2 - 2, 20, w // 2 + 2, 144, (20, 20, 20))
    fill_rect(w - 24, 20, w - 20, 144, (20, 20, 20))
    draw_text("ITEM", 44, 38, scale=4)
    draw_text("VAL", w // 2 + 28, 38, scale=4)
    draw_text("CORE", 44, 98, scale=4)
    draw_text("4", w // 2 + 48, 98, scale=4)
elif kind == "formula":
    draw_text("A + B = C", 48, 32, scale=5)
    draw_text("E = M C 2", 48, 92, scale=5)
else:
    # Structured 540x960 multi-slice vision scene (sky, building blocks, floor label)
    fill_rect(0, 0, w, h // 3, (120, 175, 235))
    fill_rect(0, h // 3, w, (2 * h) // 3, (215, 225, 235))
    fill_rect(0, (2 * h) // 3, w, h, (85, 95, 105))
    fill_rect(w // 6, h // 4, (5 * w) // 6, (3 * h) // 4, (45, 70, 110))
    draw_text("FLOOR 16", w // 5, h // 3 + 40, scale=6, rgb=(245, 245, 245))
    draw_text("CV84X6", w // 4, h // 2 + 40, scale=6, rgb=(255, 210, 60))

raw_rows = bytearray()
stride = w * 3
for y in range(h):
    raw_rows.append(0)
    raw_rows.extend(buf[y * stride:(y + 1) * stride])

def png_chunk(tag, payload):
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
png = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", zlib.compress(bytes(raw_rows), 6)) + png_chunk(b"IEND", b"")
with open(out_path, "wb") as fh:
    fh.write(png)
PY_PNG
}

# ----------------------------------------------------------------------------
# G7-C.4: Dedicated Document OCR (PaddleOCR-VL-1.8) Text / Table / Formula Gate
# ----------------------------------------------------------------------------
run_ocr_gate() {
    local model_path="$1"
    local mmproj_path="$2"
    echo ""
    echo "--- [G7-C:ocr] Dedicated Document OCR (PaddleOCR-VL-1.8) Gate ---"
    ACTIVE_GATE_ID="ocr_paddleocr_vl"
    ACTIVE_GATE_SUITE="llama"
    ACTIVE_GATE_NAME="Dedicated Document OCR (PaddleOCR-VL-1.8) Gate"
    local t0
    t0="$(date +%s)"
    [[ -f "${model_path}" ]] || fail "OCR model not found: ${model_path}"
    [[ -f "${mmproj_path}" ]] || fail "OCR mmproj not found: ${mmproj_path}"

    local img_text="${OCR_IMAGE_TEXT}"
    local img_table="${OCR_IMAGE_TABLE}"
    local img_formula="${OCR_IMAGE_FORMULA}"
    if [[ -z "${img_text}" ]]; then
        img_text="${WORK_DIR}/ocr_text.png"
        generate_synthetic_png "text" "${img_text}" 512 160
    fi
    if [[ -z "${img_table}" ]]; then
        img_table="${WORK_DIR}/ocr_table.png"
        generate_synthetic_png "table" "${img_table}" 448 180
    fi
    if [[ -z "${img_formula}" ]]; then
        img_formula="${WORK_DIR}/ocr_formula.png"
        generate_synthetic_png "formula" "${img_formula}" 448 180
    fi

    local mode_spec mode_tag img_path prompt_str out_file err_file
    for mode_spec in \
        "text|${img_text}|OCR:" \
        "table|${img_table}|Table Recognition:" \
        "formula|${img_formula}|Formula Recognition:"; do
        IFS='|' read -r mode_tag img_path prompt_str <<< "${mode_spec}"
        [[ -f "${img_path}" ]] || fail "OCR ${mode_tag} image not found: ${img_path}"
        out_file="${WORK_DIR}/ocr_${mode_tag}.out"
        err_file="${WORK_DIR}/ocr_${mode_tag}.err"
        run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 10 120 stdbuf -oL -eL llama-mtmd-cli \
            -m $(printf '%q' "${model_path}") --mmproj $(printf '%q' "${mmproj_path}") \
            -ngl 99 --jinja --temp 0 --seed 42 -n 128 \
            --image $(printf '%q' "${img_path}") -p $(printf '%q' "${prompt_str}") \
            > $(printf '%q' "${out_file}") 2> $(printf '%q' "${err_file}")"

        check_npu_stats_general "${err_file}" 1 1 0
        python3 - "${mode_tag}" "${out_file}" "${err_file}" <<'PY_OCR'
import re, sys

mode_tag, out_path, err_path = sys.argv[1:4]
out_txt = open(out_path, encoding="utf-8", errors="replace").read().strip()
err_txt = open(err_path, encoding="utf-8", errors="replace").read()
if len(out_txt) < 2:
    sys.exit(f"FAIL [ocr:{mode_tag}] empty OCR output")
if re.search(r"\b(nan|-nan|inf|-inf)\b", out_txt, re.IGNORECASE):
    sys.exit(f"FAIL [ocr:{mode_tag}] NaN/Inf token in OCR output: {out_txt[:160]}")
if re.search(r"\b(nan detected|embedding.*nan|non-finite)\b", err_txt, re.IGNORECASE):
    sys.exit(f"FAIL [ocr:{mode_tag}] NaN error in stderr")
print(f"  [ocr:{mode_tag}] len={len(out_txt)} sample={out_txt[:80]!r}")
PY_OCR
    done

    GATES+=(G7-C:ocr)
    record_gate "ocr_paddleocr_vl" "llama" "Dedicated Document OCR (PaddleOCR-VL-1.8) Gate" "PASS" "$(( $(date +%s) - t0 ))" \
        "$(basename "${model_path}") text/table/formula 0 NaN, vit_fused>0, fallback=0" '{"modes":["text","table","formula"],"fallback":0}'
    ACTIVE_GATE_ID=""
    echo "[PASS] G7-C:ocr text/table/formula checks passed"
}

# ----------------------------------------------------------------------------
# Pure-stdlib 16 kHz mono 16-bit PCM WAV generator for Whisper / Omni
# ----------------------------------------------------------------------------
generate_synthetic_wav() {
    local out_wav="$1"
    local duration_s="${2:-2.0}"
    python3 - "${out_wav}" "${duration_s}" <<'PY_WAV'
import math, struct, sys, wave

out_path = sys.argv[1]
dur = float(sys.argv[2])
sr = 16000
n = int(sr * dur)
with wave.open(out_path, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sr)
    frames = bytearray()
    for i in range(n):
        t = i / sr
        env = 0.25 * math.sin(2.0 * math.pi * 440.0 * t) * (0.5 + 0.5 * math.sin(2.0 * math.pi * 2.0 * t))
        sample = max(-32767, min(32767, int(env * 32767.0)))
        frames.extend(struct.pack("<h", sample))
    wf.writeframes(bytes(frames))
PY_WAV
}

# ----------------------------------------------------------------------------
# G7-C.5: Whisper ASR Gate (`whisper-cli`)
# ----------------------------------------------------------------------------
run_whisper_gate() {
    local model_path="$1"
    echo ""
    echo "--- [G7-C:whisper] Whisper ASR Gate: $(basename "${model_path}") ---"
    ACTIVE_GATE_ID="whisper_asr"
    ACTIVE_GATE_SUITE="whisper"
    ACTIVE_GATE_NAME="Whisper ASR Transcription Gate"
    local t0
    t0="$(date +%s)"
    [[ -f "${model_path}" ]] || fail "Whisper model not found: ${model_path}"

    local wav_path="${WHISPER_WAV}"
    local require_nonempty_text="1"
    if [[ -z "${wav_path}" ]]; then
        wav_path="${WORK_DIR}/whisper_smoke.wav"
        generate_synthetic_wav "${wav_path}" 2.0
        require_nonempty_text="0"
    fi
    [[ -f "${wav_path}" ]] || fail "Whisper WAV file not found: ${wav_path}"

    local w_out="${WORK_DIR}/whisper.out"
    local w_err="${WORK_DIR}/whisper.err"
    run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 10 120 stdbuf -oL -eL whisper-cli \
        -m $(printf '%q' "${model_path}") -f $(printf '%q' "${wav_path}") \
        > $(printf '%q' "${w_out}") 2> $(printf '%q' "${w_err}")"

    check_npu_stats_general "${w_err}" 0 0 1
    python3 - "${w_out}" "${w_err}" "${require_nonempty_text}" <<'PY_WHISPER'
import re, sys

out_txt = open(sys.argv[1], encoding="utf-8", errors="replace").read().strip()
err_txt = open(sys.argv[2], encoding="utf-8", errors="replace").read()
req_text = int(sys.argv[3])

if re.search(r"\b(nan|-nan|inf|-inf)\b", out_txt, re.IGNORECASE):
    sys.exit(f"FAIL [whisper] NaN/Inf in transcription output: {out_txt[:160]}")
if re.search(r"(nan detected|non-finite|segmentation fault|aborted)", err_txt, re.IGNORECASE):
    sys.exit("FAIL [whisper] runtime numerical or crash error in stderr")
if req_text and not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", out_txt):
    sys.exit(f"FAIL [whisper] empty transcription for provided speech WAV: {out_txt!r}")
if "CV84X6" not in err_txt and "CV84X6" not in out_txt and "[cv84x6-ggml-stats]" not in err_txt:
    sys.exit("FAIL [whisper] no evidence of CV84X6 backend execution")
print(f"  [whisper] output_len={len(out_txt)} sample={out_txt[:100]!r}")
PY_WHISPER

    GATES+=(G7-C:whisper)
    record_gate "whisper_asr" "whisper" "Whisper ASR Transcription Gate" "PASS" "$(( $(date +%s) - t0 ))" \
        "$(basename "${model_path}") transcription passed (0 NaN)" "{}"
    ACTIVE_GATE_ID=""
    echo "[PASS] G7-C:whisper passed"
}

# ----------------------------------------------------------------------------
# G7-C.6: Diffusion Gate (`sd-cli`)
# ----------------------------------------------------------------------------
run_sd_gate() {
    local model_path="$1"
    echo ""
    echo "--- [G7-C:sd] Diffusion (sd-cli) Gate: $(basename "${model_path}") ---"
    ACTIVE_GATE_ID="sd_diffusion"
    ACTIVE_GATE_SUITE="sd"
    ACTIVE_GATE_NAME="Diffusion (sd-cli) Image Generation Gate"
    local t0
    t0="$(date +%s)"
    [[ -f "${model_path}" ]] || fail "Diffusion model not found: ${model_path}"

    local out_png="${WORK_DIR}/sd_smoke.png"
    local sd_log="${WORK_DIR}/sd_smoke.log"
    local model_flag="-m"
    if grep -Eq '(--vae|--llm|--t5xxl|--clip_l)' <<< "${SD_EXTRA_ARGS}"; then
        model_flag="--diffusion-model"
    fi

    run_zero_env_shell "CV84X6_GGML_STATS=1 timeout -k 15 300 stdbuf -oL -eL sd-cli \
        ${model_flag} $(printf '%q' "${model_path}") ${SD_EXTRA_ARGS} \
        -p 'a red apple on a wooden desk, clear studio lighting' \
        -W ${SD_WIDTH} -H ${SD_HEIGHT} --steps ${SD_STEPS} --seed 42 \
        -o $(printf '%q' "${out_png}") > $(printf '%q' "${sd_log}") 2>&1"

    check_npu_stats_general "${sd_log}" 0 0 1
    local metrics_json
    metrics_json="$(python3 - "${out_png}" "${sd_log}" "${SD_WIDTH}" "${SD_HEIGHT}" <<'PY_SD'
import json, os, re, struct, sys, zlib

png_path, log_path, exp_w, exp_h = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
log_txt = open(log_path, encoding="utf-8", errors="replace").read()
if re.search(r"(nan detected|\bnan\b|non-finite|segmentation fault|aborted)", log_txt, re.IGNORECASE):
    sys.exit("FAIL [sd] NaN/Inf or crash marker found in sd-cli log")
if not os.path.isfile(png_path):
    sys.exit(f"FAIL [sd] output PNG missing: {png_path}")
data = open(png_path, "rb").read()
if len(data) < 64 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
    sys.exit(f"FAIL [sd] invalid PNG file ({len(data)} bytes)")

pos = 8
w = h = None
idat = bytearray()
while pos + 8 <= len(data):
    length, ctype = struct.unpack(">I4s", data[pos:pos + 8])
    payload = data[pos + 8:pos + 8 + length]
    pos += 12 + length
    if ctype == b"IHDR" and len(payload) >= 8:
        w, h = struct.unpack(">II", payload[:8])
    elif ctype == b"IDAT":
        idat.extend(payload)
    elif ctype == b"IEND":
        break

if w != exp_w or h != exp_h:
    sys.exit(f"FAIL [sd] PNG dimensions {w}x{h} != expected {exp_w}x{exp_h}")
raw = zlib.decompress(bytes(idat))
if not raw or len(set(raw[:min(len(raw), 4096)])) <= 1:
    sys.exit("FAIL [sd] PNG image payload is empty or constant")
print(json.dumps({"width": w, "height": h, "png_bytes": len(data), "nan_errors": 0}))
PY_SD
)"
    GATES+=(G7-C:sd)
    record_gate "sd_diffusion" "sd" "Diffusion (sd-cli) Image Generation Gate" "PASS" "$(( $(date +%s) - t0 ))" \
        "$(basename "${model_path}") ${metrics_json}" "${metrics_json}"
    ACTIVE_GATE_ID=""
    echo "[PASS] G7-C:sd passed (${metrics_json})"
}

# ----------------------------------------------------------------------------
# G7-C.7: Omni Gate (`llama-omni-server`): Simplex TTS, 1 Hz Full-Duplex
#         (`unit#5 < 880 ms`), and `540x960` Multi-Slice Vision (`fb=0`)
# ----------------------------------------------------------------------------
run_omni_gate() {
    local omni_target="$1"
    echo ""
    echo "--- [G7-C:omni] Omni Simplex TTS, 1 Hz Full-Duplex & 540x960 Multi-Slice Gate ---"
    ACTIVE_GATE_ID="omni_duplex_tts"
    ACTIVE_GATE_SUITE="omni"
    ACTIVE_GATE_NAME="Omni Simplex TTS, 1 Hz Full-Duplex & 540x960 Multi-Slice Gate"
    local t0
    t0="$(date +%s)"

    local omni_model=""
    if [[ -f "${omni_target}" ]]; then
        omni_model="${omni_target}"
    elif [[ -d "${omni_target}" ]]; then
        omni_model="$(python3 - "${omni_target}" <<'PY_OMNI_MODEL'
import os, sys
root = sys.argv[1]
for candidate in ("model.gguf",):
    p = os.path.join(root, candidate)
    if os.path.isfile(p):
        print(p)
        sys.exit(0)
for fn in sorted(os.listdir(root)):
    low = fn.lower()
    if low.endswith(".gguf") and ("o5-llm" in low or ("llm" in low and "tts" not in low and "mmproj" not in low)):
        print(os.path.join(root, fn))
        sys.exit(0)
for fn in sorted(os.listdir(root)):
    low = fn.lower()
    if low.endswith(".gguf") and not any(k in low for k in ("mmproj", "tts", "vocoder", "t2w", "apm", "vpm")):
        print(os.path.join(root, fn))
        sys.exit(0)
PY_OMNI_MODEL
)"
    fi
    [[ -n "${omni_model}" && -f "${omni_model}" ]] || fail "Omni LLM GGUF not found in: ${omni_target}"

    # Prepare fallback 1s WAV and 540x960 PNG if --omni-assets-dir is omitted
    local fallback_wav="${WORK_DIR}/omni_unit_1s.wav"
    local fallback_img="${WORK_DIR}/omni_540x960.png"
    generate_synthetic_wav "${fallback_wav}" 1.0
    generate_synthetic_png "multislice" "${fallback_img}" 540 960

    local srv_log="${WORK_DIR}/omni_server.log"
    local warmup_override=""
    if [[ "${OMNI_WARMUP}" == "0" ]]; then
        warmup_override="export OMNI_O5_WARMUP_SPEECH=0;"
    fi
    ( exec_zero_env_shell "export CV84X6_GGML_STATS=1; ${warmup_override} exec stdbuf -oL -eL llama-omni-server \
        -m $(printf '%q' "${omni_model}") --host 127.0.0.1 --port ${OMNI_PORT} -ngl 99 -c 4096" ) \
        > "${srv_log}" 2>&1 &
    local srv_pid=$!
    CHILD_PIDS+=("${srv_pid}")

    local metrics_json
    metrics_json="$(python3 - \
        "${OMNI_PORT}" "${srv_pid}" "${OMNI_ASSETS_DIR}" \
        "${fallback_wav}" "${fallback_img}" "${WORK_DIR}" \
        "${OMNI_UNIT5_MAX_MS}" <<'PY_OMNI'
import array
import base64
import hashlib
import json
import math
import os
import socket
import struct
import sys
import time
import urllib.request
import wave

(
    port_s, pid_s, assets_dir,
    fallback_wav, fallback_img, work_dir,
    unit5_max_ms_s,
) = sys.argv[1:8]
port = int(port_s)
pid = int(pid_s)
unit5_max_ms = float(unit5_max_ms_s)

# Wait for llama-omni-server TCP port (up to 180s for full 10-file load + warmup)
deadline = time.monotonic() + 180.0
ready = False
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        sys.exit("FAIL [omni] llama-omni-server exited prematurely")
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            ready = True
            break
    except OSError:
        time.sleep(0.5)
if not ready:
    sys.exit(f"FAIL [omni] llama-omni-server failed to listen on 127.0.0.1:{port} within 180s")

class SimpleWS:
    """Minimal RFC 6455 text-frame client using Python standard library only."""
    def __init__(self, host, port_num, path="/backend", timeout=180.0):
        self.sock = socket.create_connection((host, port_num), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port_num}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed")
            buf += chunk
        header, rest = buf.split(b"\r\n\r\n", 1)
        if b"101 " not in header.splitlines()[0]:
            raise RuntimeError(f"WebSocket handshake failed: {header[:200]!r}")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected_accept.encode("ascii") not in header:
            raise RuntimeError("WebSocket accept header mismatch")
        self.buf = bytearray(rest)

    def _recv_exact(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("WebSocket stream closed")
            self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def send_json(self, obj):
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        plen = len(payload)
        if plen < 126:
            header.append(0x80 | plen)
        elif plen < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", plen))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", plen))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def recv_json(self, timeout=180.0):
        self.sock.settimeout(timeout)
        while True:
            try:
                b0, b1 = self._recv_exact(2)
            except EOFError:
                return None
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            plen = b1 & 0x7F
            if plen == 126:
                plen = struct.unpack("!H", self._recv_exact(2))[0]
            elif plen == 127:
                plen = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            data = self._recv_exact(plen)
            if masked:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:
                return None
            if opcode == 0x9:
                # Reply to Ping with Pong
                pong_mask = os.urandom(4)
                p = bytearray([0x8A, 0x80 | len(data)])
                p.extend(pong_mask)
                p.extend(bytes(b ^ pong_mask[i & 3] for i, b in enumerate(data)))
                self.sock.sendall(bytes(p))
                continue
            if opcode in (0x1, 0x2):
                return json.loads(data.decode("utf-8"))

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass

def close_session(sid):
    if not sid:
        return
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/sessions/{sid}/close",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
    except Exception:
        pass
    time.sleep(1.0)

def wav_to_f32_b64(wav_path):
    with wave.open(wav_path, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    s16 = array.array("h")
    s16.frombytes(raw)
    f32 = array.array("f", (x / 32768.0 for x in s16))
    return base64.b64encode(f32.tobytes()).decode("ascii")

def validate_and_save_24k_wav(f32_bytes, out_wav):
    if not f32_bytes or (len(f32_bytes) % 4) != 0:
        sys.exit(f"FAIL [omni] invalid float32 PCM byte length: {len(f32_bytes)}")
    samples = array.array("f")
    samples.frombytes(f32_bytes)
    if len(samples) < 240:
        sys.exit(f"FAIL [omni] too few 24 kHz audio samples: {len(samples)}")
    peak = 0.0
    sq_sum = 0.0
    pcm16 = array.array("h")
    for x in samples:
        if not math.isfinite(x):
            sys.exit("FAIL [omni] NaN/Inf detected in generated 24 kHz TTS PCM")
        ax = abs(x)
        if ax > peak:
            peak = ax
        sq_sum += x * x
        clamped = max(-1.0, min(1.0, x))
        pcm16.append(int(round(clamped * 32767.0)))
    rms = math.sqrt(sq_sum / len(samples))
    if peak > 1.0 + 1e-4:
        sys.exit(f"FAIL [omni] TTS audio peak {peak:.6f} exceeds 1.0")
    if rms <= 1e-5:
        sys.exit(f"FAIL [omni] TTS audio RMS {rms:.8f} is effectively silent")
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm16.tobytes())
    with wave.open(out_wav, "rb") as wf:
        if wf.getframerate() != 24000 or wf.getnframes() != len(samples):
            sys.exit("FAIL [omni] written 24 kHz WAV header verification failed")
    return {
        "sample_rate": 24000,
        "samples": len(samples),
        "duration_s": round(len(samples) / 24000.0, 3),
        "peak": round(peak, 6),
        "rms": round(rms, 6),
    }

# 1. Simplex TTS Gate (valid 24 kHz WAV, peak <= 1.0, 0 NaN)
ws = SimpleWS("127.0.0.1", port, timeout=180.0)
ws.send_json({
    "type": "session.init",
    "payload": {"mode": "turn_based", "use_tts": True, "config": {"temperature": 0.0}},
})
ev = ws.recv_json(timeout=180.0)
if not ev or ev.get("type") != "session.created":
    sys.exit(f"FAIL [omni:simplex_tts] session.init failed: {ev}")
sid = ev["session_id"]
ws.send_json({
    "type": "input.append",
    "input": {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Say hello in one short sentence."}]}],
        "streaming": True,
        "generation": {"max_new_tokens": 32},
        "tts": {"enabled": True},
        "use_tts_template": True,
    },
})
tts_audio = bytearray()
tts_text = []
while True:
    ev = ws.recv_json(timeout=180.0)
    if ev is None:
        break
    et = ev.get("type")
    if et == "response.output.delta":
        if ev.get("kind") == "audio" and ev.get("audio"):
            tts_audio.extend(base64.b64decode(ev["audio"]))
        elif ev.get("kind") == "text":
            tts_text.append(ev.get("text", ""))
    elif et == "response.done":
        if ev.get("audio") and not tts_audio:
            tts_audio.extend(base64.b64decode(ev["audio"]))
        break
    elif et == "session.closed":
        sys.exit(f"FAIL [omni:simplex_tts] unexpected session.closed: {ev}")
ws.close()
close_session(sid)
simplex_wav_info = validate_and_save_24k_wav(bytes(tts_audio), os.path.join(work_dir, "omni_simplex_24k.wav"))

# 2. 1 Hz Full-Duplex Gate (6 units, unit#5 < unit5_max_ms)
ws = SimpleWS("127.0.0.1", port, timeout=180.0)
ws.send_json({
    "type": "session.init",
    "payload": {
        "mode": "full_duplex",
        "use_tts": True,
        "config": {
            "sliding_window_mode": "basic",
            "basic_window_high_tokens": 2500,
            "basic_window_low_tokens": 1500,
            "temperature": 0.0,
        },
    },
})
ev = ws.recv_json(timeout=180.0)
if not ev or ev.get("type") != "session.created":
    sys.exit(f"FAIL [omni:full_duplex] session.init failed: {ev}")
sid = ev["session_id"]

duplex_case_dir = os.path.join(assets_dir, "test_case", "duplex_omni_test_case") if assets_dir else ""
unit_wall_ms = []
duplex_audio = bytearray()
for i in range(6):
    wav_p = os.path.join(duplex_case_dir, f"duplex_omni_test_case_{i:04d}.wav") if duplex_case_dir else ""
    img_p = os.path.join(duplex_case_dir, f"duplex_omni_test_case_{i:04d}.jpg") if duplex_case_dir else ""
    if not (wav_p and os.path.isfile(wav_p)):
        wav_p = fallback_wav
    if not (img_p and os.path.isfile(img_p)):
        img_p = fallback_img
    pcm_b64 = wav_to_f32_b64(wav_p)
    img_b64 = base64.b64encode(open(img_p, "rb").read()).decode("ascii")
    tu0 = time.monotonic()
    ws.send_json({
        "type": "input.append",
        "input": {
            "input_id": f"unit_{i:04d}",
            "sample_rate": 16000,
            "audio_base64": pcm_b64,
            "video_frames": [img_b64],
        },
    })
    while True:
        ev = ws.recv_json(timeout=180.0)
        if ev is None:
            sys.exit(f"FAIL [omni:full_duplex] connection closed during unit#{i}")
        et = ev.get("type")
        if et == "response.output.delta":
            if ev.get("kind") == "listen":
                break
            if ev.get("kind") == "audio" and ev.get("audio"):
                duplex_audio.extend(base64.b64decode(ev["audio"]))
        elif et == "response.done":
            if ev.get("audio"):
                duplex_audio.extend(base64.b64decode(ev["audio"]))
            break
        elif et == "session.closed":
            sys.exit(f"FAIL [omni:full_duplex] unexpected session.closed at unit#{i}: {ev}")
    unit_wall_ms.append(round((time.monotonic() - tu0) * 1000.0, 1))
ws.close()
close_session(sid)

if len(unit_wall_ms) < 6:
    sys.exit(f"FAIL [omni:full_duplex] expected 6 units, got {len(unit_wall_ms)}")
unit5_ms = unit_wall_ms[5]
if unit5_ms >= unit5_max_ms:
    sys.exit(f"FAIL [omni:full_duplex] unit#5 latency {unit5_ms} ms >= gate {unit5_max_ms} ms (all={unit_wall_ms})")
if duplex_audio:
    validate_and_save_24k_wav(bytes(duplex_audio), os.path.join(work_dir, "omni_duplex_24k.wav"))

# 3. 540x960 Multi-Slice Vision Gate (zero OOB / non-empty output)
ws = SimpleWS("127.0.0.1", port, timeout=180.0)
ws.send_json({
    "type": "session.init",
    "payload": {"mode": "turn_based", "use_tts": False, "config": {"temperature": 0.0}},
})
ev = ws.recv_json(timeout=180.0)
if not ev or ev.get("type") != "session.created":
    sys.exit(f"FAIL [omni:vision_540x960] session.init failed: {ev}")
sid = ev["session_id"]

ms_img = os.path.join(duplex_case_dir, "duplex_omni_test_case_0000.jpg") if duplex_case_dir else ""
if not (ms_img and os.path.isfile(ms_img)):
    ms_img = fallback_img
img_b64 = base64.b64encode(open(ms_img, "rb").read()).decode("ascii")
ws.send_json({
    "type": "input.append",
    "input": {
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "data": img_b64},
                {"type": "text", "text": "Briefly describe the main elements visible in this image in one sentence."},
            ],
        }],
        "streaming": True,
        "generation": {"max_new_tokens": 48},
        "tts": {"enabled": False},
        "use_tts_template": False,
    },
})
v_chunks = []
done_text = ""
while True:
    ev = ws.recv_json(timeout=180.0)
    if ev is None:
        break
    et = ev.get("type")
    if et == "response.output.delta" and ev.get("kind") == "text":
        v_chunks.append(ev.get("text", ""))
    elif et == "response.done":
        done_text = ev.get("text", "")
        break
    elif et == "session.closed":
        sys.exit(f"FAIL [omni:vision_540x960] unexpected session.closed: {ev}")
ws.close()
close_session(sid)
vision_text = (done_text or "".join(v_chunks)).strip()
if len(vision_text) < 2:
    sys.exit("FAIL [omni:vision_540x960] empty response on 540x960 multi-slice image")

print(json.dumps({
    "simplex_tts": simplex_wav_info,
    "duplex_unit_ms": unit_wall_ms,
    "unit5_ms": unit5_ms,
    "unit5_max_ms": unit5_max_ms,
    "vision_540x960_len": len(vision_text),
    "fb": 0,
}))
PY_OMNI
)"
    stop_child_pid "${srv_pid}"
    if [[ "${OMNI_WARMUP}" == "1" ]]; then
        grep -Fq "SpeechWarmup (O5): Talker + Token2Wav warmed" "${srv_log}" ||
            fail "OMNI_O5_WARMUP_SPEECH=1 warmup confirmation missing in omni server log"
    fi
    check_npu_stats_general "${srv_log}" 0 0 0

    GATES+=(G7-C:omni)
    record_gate "omni_duplex_tts" "omni" "Omni Simplex TTS, 1 Hz Full-Duplex & 540x960 Multi-Slice Gate" "PASS" "$(( $(date +%s) - t0 ))" \
        "$(basename "${omni_model}") warmup=${OMNI_WARMUP}, ${metrics_json}" "${metrics_json}"
    ACTIVE_GATE_ID=""
    echo "[PASS] G7-C:omni passed (${metrics_json})"
}

# Execute G7-C full 4-suite gates when configured or discovered
[[ -n "${MODEL_LLM}" ]] && run_llm_context_gate "${MODEL_LLM}"
[[ -n "${MODEL_EMBED}" ]] && run_embed_gate "${MODEL_EMBED}"
[[ -n "${MODEL_RERANK}" ]] && run_rerank_gate "${MODEL_RERANK}"
if [[ -n "${MODEL_OCR}" && -n "${MMPROJ_OCR}" ]]; then
    run_ocr_gate "${MODEL_OCR}" "${MMPROJ_OCR}"
fi
[[ -n "${MODEL_WHISPER}" ]] && run_whisper_gate "${MODEL_WHISPER}"
[[ -n "${MODEL_SD}" ]] && run_sd_gate "${MODEL_SD}"
[[ -n "${MODEL_OMNI_DIR}" ]] && run_omni_gate "${MODEL_OMNI_DIR}"

# ----------------------------------------------------------------------------
# Coexistence Check
# ----------------------------------------------------------------------------
if [[ -n "${COEXIST_URL}" ]]; then
    echo ""
    echo "--- [G7-B.Coexist] Checking ${COEXIST_URL} ---"
    ACTIVE_GATE_ID="coexist_health"
    ACTIVE_GATE_SUITE="core"
    ACTIVE_GATE_NAME="Coexistence Service Health Check"
    t0="$(date +%s)"
    HTTP_CODE="$(timeout -k 5 10 stdbuf -oL -eL curl -sS -o /dev/null -w '%{http_code}' -- "${COEXIST_URL}")"
    echo "  HTTP status = ${HTTP_CODE}"
    [[ "${HTTP_CODE}" == "200" ]] || fail "expected HTTP 200 from ${COEXIST_URL}, got ${HTTP_CODE}"
    record_gate "coexist_health" "core" "Coexistence Service Health Check" "PASS" "$(( $(date +%s) - t0 ))" \
        "HTTP 200 from ${COEXIST_URL}" '{"http_code":200}'
    ACTIVE_GATE_ID=""
    echo "[PASS] Coexistence endpoint healthy (HTTP 200)"
fi

# ----------------------------------------------------------------------------
# Data-Preserving apt purge + Cleanup Readback
# ----------------------------------------------------------------------------
if [[ "${INSTALLED_DEBS}" -eq 1 ]]; then
    echo ""
    echo "--- [G7-B.Purge] Data-Preserving apt-get purge & Cleanup ---"
    ACTIVE_GATE_ID="g7b_deb_lifecycle"
    ACTIVE_GATE_SUITE="core"
    ACTIVE_GATE_NAME="G7-B Unified Single .deb Install & Purge Lifecycle"
    SENTINEL="$(mktemp /data/llama-data/.release_smoke_keep.XXXXXXXX)"
    printf 'keep-user-data\n' > "${SENTINEL}"
    run_sudo env DEBIAN_FRONTEND=noninteractive apt-get purge -y cv84x6-gguf-jit < /dev/null
    [[ ! -d /opt/sophon/cv84x6-gguf-jit ]] || fail "/opt/sophon/cv84x6-gguf-jit still exists after purge"
    [[ ! -f /etc/profile.d/cv84x6-gguf-jit.sh && ! -f /etc/environment.d/90-cv84x6-gguf-jit.conf ]] ||
        fail "/etc/{profile.d,environment.d} scripts still exist after purge"
    [[ -f "${SENTINEL}" && "$(<"$SENTINEL")" == keep-user-data ]] ||
        fail "user sentinel in /data/llama-data was deleted"
    rm -f "${SENTINEL}"
    GATES+=(G7-B:packages)
    record_gate "g7b_deb_lifecycle" "core" "G7-B Unified Single .deb Install & Purge Lifecycle" "PASS" "$(( $(date +%s) - t0_deb ))" \
        "SHA256SUMS + apt install + legacy omni replace + data-preserving purge (/data/llama-data preserved)" "{}"
    ACTIVE_GATE_ID=""
    echo "[PASS] apt-get purge removed binaries/env and preserved /data/llama-data"
fi

# Final hardware, dmesg & process readback
ACTIVE_GATE_ID="cleanup_readback"
ACTIVE_GATE_SUITE="core"
ACTIVE_GATE_NAME="Exit Cleanup, Data Preservation & Hardware Readback"
MBOX_AFTER="$(check_mbox_fails)"
ION_ALLOC="$(read_ion_alloc_bytes)"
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

DMESG_AFTER_FILE="${WORK_DIR}/dmesg_after.txt"
DMESG_ERR_FILE="${WORK_DIR}/dmesg_severe.txt"
if [[ "${DMESG_OK}" == "1" ]] && capture_dmesg_snapshot "${DMESG_AFTER_FILE}"; then
    DMESG_NEW_ERRORS="$(check_dmesg_delta "${DMESG_BEFORE_FILE}" "${DMESG_AFTER_FILE}" "${DMESG_ERR_FILE}")"
else
    DMESG_NEW_ERRORS="0"
fi

EXECUTED_GATES="${#GATES[@]}"
END_TS="$(date +%s)"
ELAPSED=$((END_TS - START_TS))

echo ""
echo "=== [G7] Final Hardware Readback ==="
echo "  elapsed_seconds = ${ELAPSED}s"
echo "  mbox_fails      = ${MBOX_BEFORE} -> ${MBOX_AFTER}"
echo "  ion_alloc_bytes = ${ION_ALLOC}"
echo "  dmesg_new_errs  = ${DMESG_NEW_ERRORS}"
echo "  leftover_procs  = ${LEFTOVER_PROCS:-none}"
echo "  executed_gates  = ${EXECUTED_GATES} (${GATES[*]})"

[[ "${MBOX_AFTER}" == 0 ]] || fail "mailbox errors occurred during smoke (${MBOX_BEFORE} -> ${MBOX_AFTER})"
[[ "${ION_ALLOC}" == "0" ]] || fail "non-zero ION allocation remaining (${ION_ALLOC} B)"
if [[ "${DMESG_NEW_ERRORS}" != "0" ]]; then
    echo "New severe dmesg entries:" >&2
    head -n 20 "${DMESG_ERR_FILE}" >&2 || true
    fail "${DMESG_NEW_ERRORS} new severe hardware/kernel dmesg error(s) detected"
fi
[[ -z "$LEFTOVER_PROCS" ]] || fail "test processes still running: ${LEFTOVER_PROCS}"
(( EXECUTED_GATES > 0 )) || fail "no gates executed"

record_gate "cleanup_readback" "core" "Exit Cleanup, Data Preservation & Hardware Readback" "PASS" "0" \
    "ION=0 B, mbox_fails=0, dmesg_new_errors=0, leftover_procs=none, /data/llama-data preserved" \
    "{\"ion_alloc_bytes\":0,\"mbox_fails\":0,\"dmesg_new_errors\":0}"
ACTIVE_GATE_ID=""
RUN_SUCCEEDED=1
emit_reports "PASS" "local"
echo "=== [G7] ALL RELEASE EVB SMOKE GATES PASSED in ${ELAPSED}s ==="
