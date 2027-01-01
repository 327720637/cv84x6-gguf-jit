#!/usr/bin/env bash
# Hardware-free contract, dry-run, auto-discovery, and report-schema self-test
# for tools/release_evb_smoke.sh.
#
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SMOKE="${SCRIPT_DIR}/release_evb_smoke.sh"
ALLOWLIST="${REPO_ROOT}/packaging/ci_bmlib_stub/allowed_bmlib_symbols.txt"

REQUIRE_SHELLCHECK=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --require-shellcheck) REQUIRE_SHELLCHECK=1; shift ;;
        -h|--help)
            echo "Usage: $(basename "$0") [--require-shellcheck]"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cv84x6-smoke-selftest.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

PASS_CNT=0
pass() {
    PASS_CNT=$((PASS_CNT + 1))
    echo "[PASS #${PASS_CNT}] $*"
}

fail() {
    echo "[FAIL] $*" >&2
    exit 1
}

# 1. Syntax & ShellCheck
bash -n "${SMOKE}"
bash -n "$0"
pass "bash -n syntax check passed for release_evb_smoke.sh and self-test"

if command -v shellcheck >/dev/null 2>&1; then
    shellcheck -S error "${SMOKE}"
    shellcheck "${SMOKE}"
    shellcheck "$0"
    pass "shellcheck passed with 0 errors and 0 warnings"
elif [[ "${REQUIRE_SHELLCHECK}" == "1" ]]; then
    fail "shellcheck not found in PATH (--require-shellcheck)"
else
    echo "[INFO] shellcheck not installed; skipping local shellcheck check"
fi

# 2. Canonical 25-symbol allowlist parity
python3 - "${SMOKE}" "${ALLOWLIST}" <<'PY_SYMS'
import re, sys

smoke_txt = open(sys.argv[1], encoding="utf-8").read()
allow_syms = sorted(
    ln.strip()
    for ln in open(sys.argv[2], encoding="utf-8")
    if ln.strip() and not ln.lstrip().startswith("#")
)
m = re.search(r"CANONICAL_BMLIB_SYMBOLS=\(([^)]*)\)", smoke_txt, re.S)
if not m:
    sys.exit("FAIL: CANONICAL_BMLIB_SYMBOLS array missing in release_evb_smoke.sh")
embedded = sorted(tok.strip() for tok in m.group(1).split() if tok.strip())
if len(allow_syms) != 25 or embedded != allow_syms:
    sys.exit(f"FAIL: embedded 25-symbol list diverges from allowlist ({len(embedded)} vs {len(allow_syms)})")
PY_SYMS
pass "embedded CANONICAL_BMLIB_SYMBOLS matches allowed_bmlib_symbols.txt (25/25)"

# 3. --help contract
HELP_OUT="$(bash "${SMOKE}" --help)"
for flag in \
    --dry-run --all-suites --auto-discover --model-dir \
    --fuzz-bin --allow-skip-g7a --deb-dir --skip-deb-lifecycle \
    --model-hybrid --model-moe --model-llm --model-embed --model-rerank \
    --model-ocr --mmproj-ocr --model-whisper --model-sd --model-omni-dir \
    --omni-warmup --omni-unit5-max-ms --coexist-url --report-json --report-md; do
    grep -Fq -- "${flag}" <<< "${HELP_OUT}" || fail "--help missing option ${flag}"
done
pass "--help exits 0 and documents all required CLI options"

# 4. --dry-run --all-suites checklist & JSON/Markdown report validation
DRY_JSON="${TMP_DIR}/all_suites.json"
DRY_MD="${TMP_DIR}/all_suites.md"
DRY_OUT="$(bash "${SMOKE}" --dry-run --all-suites --allow-skip-g7a \
    --report-json "${DRY_JSON}" --report-md "${DRY_MD}")"

for token in \
    "llama-cli" "llama-bench" "llama-embedding" "llama-server" \
    "whisper-cli" "sd-cli" "llama-omni-server" "llama-omni-cli" \
    "25/25 libbmlib" "cv84x6-gguf-jit-omni" \
    "d=0" "d=1024" "PaddleOCR-VL-1.8" "OMNI_O5_WARMUP_SPEECH=1" \
    "unit#5 < 880" "540x960" "ION==0 B" "mbox fails==0" "dmesg"; do
    grep -Fq -- "${token}" <<< "${DRY_OUT}" || fail "--dry-run output missing token: ${token}"
done

python3 - "${DRY_JSON}" "${DRY_MD}" <<'PY_DRY'
import json, sys

rep = json.load(open(sys.argv[1], encoding="utf-8"))
md = open(sys.argv[2], encoding="utf-8").read()

assert rep["schema_version"] == "1.0", rep
assert rep["status"] == "PLANNED", rep
assert rep["dry_run"] is True, rep
assert rep["suites_covered"] == ["llama", "whisper", "sd", "omni"], rep["suites_covered"]

gate_map = {g["id"]: g for g in rep["gates"]}
required_planned = [
    "g7b_deb_lifecycle",
    "suite_zero_env",
    "llm_bench_poison",
    "embed_vector",
    "rerank_scoring",
    "ocr_paddleocr_vl",
    "whisper_asr",
    "sd_diffusion",
    "omni_duplex_tts",
    "cleanup_readback",
]
for gid in required_planned:
    assert gid in gate_map, f"missing gate {gid}"
    assert gate_map[gid]["status"] == "PLANNED", f"expected {gid} PLANNED, got {gate_map[gid]}"
    assert f"`{gid}`" in md, f"markdown report missing gate {gid}"

assert gate_map["g7a_silicon_fuzz"]["status"] == "SKIPPED"
assert "| Gate ID | Suite | Check | Status |" in md
PY_DRY
pass "--dry-run --all-suites verified all 4 suites, JSON schema, and Markdown report"

# 5. Auto-discovery & explicit CLI override on synthetic model tree
MOCK_MODELS="${TMP_DIR}/mock_models"
mkdir -p "${MOCK_MODELS}/ocr" "${MOCK_MODELS}/omni_o55" "${MOCK_MODELS}/sd" "${MOCK_MODELS}/whisper"
: > "${MOCK_MODELS}/Qwen3-4B-Q4_K_M.gguf"
: > "${MOCK_MODELS}/Qwen3-Embedding-0.6B-Q8_0.gguf"
: > "${MOCK_MODELS}/Qwen3-Reranker-0.6B-Q8_0.gguf"
: > "${MOCK_MODELS}/ocr/PaddleOCR-VL-1.8-GGUF.gguf"
: > "${MOCK_MODELS}/ocr/PaddleOCR-VL-1.8-GGUF-mmproj.gguf"
: > "${MOCK_MODELS}/whisper/ggml-large-v3-turbo-q5_0.bin"
: > "${MOCK_MODELS}/sd/flux-klein-Q4_K_M.gguf"
: > "${MOCK_MODELS}/omni_o55/o5-llm-q4_k_m-dpo.gguf"
: > "${MOCK_MODELS}/omni_o55/o5-tts-F16.gguf"

DISC_JSON="${TMP_DIR}/discovered.json"
bash "${SMOKE}" --dry-run --model-dir "${MOCK_MODELS}" --report-json "${DISC_JSON}" >/dev/null

python3 - "${DISC_JSON}" <<'PY_DISC_CHECK'
import json, sys

rep = json.load(open(sys.argv[1], encoding="utf-8"))
models = rep["config"]["models"]
assert models["llm"] == "Qwen3-4B-Q4_K_M.gguf", models
assert models["embed"] == "Qwen3-Embedding-0.6B-Q8_0.gguf", models
assert models["rerank"] == "Qwen3-Reranker-0.6B-Q8_0.gguf", models
assert models["ocr"] == "PaddleOCR-VL-1.8-GGUF.gguf", models
assert models["mmproj_ocr"] == "PaddleOCR-VL-1.8-GGUF-mmproj.gguf", models
assert models["whisper"] == "ggml-large-v3-turbo-q5_0.bin", models
assert models["sd"] == "flux-klein-Q4_K_M.gguf", models
assert models["omni_dir"] == "omni_o55", models

gate_map = {g["id"]: g["status"] for g in rep["gates"]}
for gid in ("llm_bench_poison", "embed_vector", "rerank_scoring", "ocr_paddleocr_vl", "whisper_asr", "sd_diffusion", "omni_duplex_tts"):
    assert gate_map[gid] == "PLANNED", f"discovered gate {gid} was {gate_map[gid]}"
PY_DISC_CHECK

OVERRIDE_JSON="${TMP_DIR}/override.json"
bash "${SMOKE}" --dry-run --model-dir "${MOCK_MODELS}" \
    --model-llm "/custom/explicit-llm.gguf" --report-json "${OVERRIDE_JSON}" >/dev/null
python3 - "${OVERRIDE_JSON}" <<'PY_OVR'
import json, sys
rep = json.load(open(sys.argv[1], encoding="utf-8"))
assert rep["config"]["models"]["llm"] == "explicit-llm.gguf", rep["config"]["models"]
PY_OVR
pass "auto-discovery resolved all 4 suites and preserved explicit CLI overrides"

# 6. Backward compatibility with legacy G7-A + G7-B flags
COMPAT_JSON="${TMP_DIR}/compat.json"
bash "${SMOKE}" --dry-run \
    --fuzz-bin "/opt/test/cv84x6_silicon_fuzz" \
    --deb-dir "/opt/test/deb" \
    --model-hybrid "/opt/test/Qwen3.5-4B-Q4_K_M.gguf" \
    --model-moe "/opt/test/olmoe-q4_k_m.gguf" \
    --coexist-url "http://127.0.0.1:8000/" \
    --report-json "${COMPAT_JSON}" >/dev/null

python3 - "${COMPAT_JSON}" <<'PY_COMPAT'
import json, sys
rep = json.load(open(sys.argv[1], encoding="utf-8"))
gm = {g["id"]: g["status"] for g in rep["gates"]}
for gid in ("g7a_silicon_fuzz", "g7b_deb_lifecycle", "suite_zero_env", "g7b_hybrid", "g7b_moe", "coexist_health", "cleanup_readback"):
    assert gm[gid] == "PLANNED", f"compat gate {gid} was {gm[gid]}"
PY_COMPAT
pass "backward compatibility with legacy G7-A + G7-B CLI flags verified"

# 7. Negative contract tests (must reject invalid options cleanly)
expect_fail() {
    local desc="$1"
    shift
    set +e
    bash "${SMOKE}" "$@" >/dev/null 2>&1
    local rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]]; then
        fail "expected failure for: ${desc}"
    fi
}

expect_fail "unknown flag" --unknown-flag
expect_fail "missing value for --model-llm" --model-llm
expect_fail "invalid --mode" --dry-run --mode bogus
expect_fail "seed exceeds uint64" --dry-run --seed 18446744073709551616
expect_fail "ocr model without mmproj" --dry-run --model-ocr /tmp/ocr.gguf
expect_fail "ocr mmproj without model" --dry-run --mmproj-ocr /tmp/mmproj.gguf
expect_fail "invalid omni warmup" --dry-run --omni-warmup 2
expect_fail "invalid omni port" --dry-run --omni-port 99999
expect_fail "invalid env var name" --dry-run --ssh-pass-env "BAD-NAME"
expect_fail "live mode without fuzz-bin or allow-skip-g7a" --deb-dir /nonexistent
expect_fail "live mode with zero executable gates" --allow-skip-g7a --skip-deb-lifecycle
expect_fail "live mode with empty model-dir" --allow-skip-g7a --skip-deb-lifecycle --model-dir "${TMP_DIR}/empty_models"
expect_fail "live mode --all-suites with empty model-dir" --allow-skip-g7a --skip-deb-lifecycle --all-suites --model-dir "${TMP_DIR}/empty_models"
pass "all 13 negative contract tests rejected invalid arguments cleanly"

# 8. Real Omni wrapper generation (from packaging/build_debs.sh) & child-env gate check
WRAP_PREFIX="${TMP_DIR}/omni_wrap_prefix"
mkdir -p "${WRAP_PREFIX}/bin" "${WRAP_PREFIX}/libexec/omni/bin"
python3 - "${REPO_ROOT}/packaging/build_debs.sh" "${WRAP_PREFIX}/write_omni_wrapper.sh" <<'PY_EXT_WRAP'
import re, sys
src = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"write_omni_wrapper\(\)\s*\{.*?\n\}", src, re.S)
if not m:
    sys.exit("FAIL: write_omni_wrapper not found in packaging/build_debs.sh")
open(sys.argv[2], "w", encoding="utf-8").write(m.group(0) + "\n")
PY_EXT_WRAP
(
    export INSTALL_PREFIX="${WRAP_PREFIX}"
    export PKG_BIN="${WRAP_PREFIX}/bin"
    export V3_PLUGIN_INSTALLED="${WRAP_PREFIX}/libexec/llama/lib/libggml-cv84x6.so"
    export WHISPER_PLUGIN_INSTALLED="${WRAP_PREFIX}/libexec/whisper/lib/libggml-cv84x6.so"
    export V4_PLUGIN_INSTALLED="${WRAP_PREFIX}/libexec/sd/lib/libggml-cv84x6.so"
    export OMNI_PLUGIN_INSTALLED="${WRAP_PREFIX}/libexec/omni/lib/libggml-cv84x6.so"
    # shellcheck disable=SC1091
    source "${WRAP_PREFIX}/write_omni_wrapper.sh"
    write_omni_wrapper llama-omni-server
)
probe_wrap="${TMP_DIR}/omni_wrap_probe.sh"
grep -Fq "exec \"${WRAP_PREFIX}/libexec/omni/bin/llama-omni-server\"" "${WRAP_PREFIX}/bin/llama-omni-server" \
    || fail "generated omni wrapper missing expected exec target"
sed "s|exec \"${WRAP_PREFIX}/libexec/omni/bin/llama-omni-server\" \"\\\$@\"|exec env|" \
    "${WRAP_PREFIX}/bin/llama-omni-server" > "${probe_wrap}"
chmod 0755 "${probe_wrap}"
omni_env_default="$(env -i PATH="/usr/bin:/bin" sh "${probe_wrap}")"
grep -Fxq "OMNI_O5_WARMUP_SPEECH=1" <<< "${omni_env_default}" \
    || fail "real omni wrapper did not default OMNI_O5_WARMUP_SPEECH=1"
grep -Fxq "OMNI_T2W_DEVICE=gpu:0" <<< "${omni_env_default}" \
    || fail "real omni wrapper did not default OMNI_T2W_DEVICE=gpu:0"
grep -Fxq "GGML_BACKEND_PATH=${WRAP_PREFIX}/libexec/omni/lib/libggml-cv84x6.so" <<< "${omni_env_default}" \
    || fail "real omni wrapper did not set GGML_BACKEND_PATH to omni plugin"
omni_env_zero="$(env -i PATH="/usr/bin:/bin" OMNI_O5_WARMUP_SPEECH=0 sh "${probe_wrap}")"
grep -Fxq "OMNI_O5_WARMUP_SPEECH=0" <<< "${omni_env_zero}" \
    || fail "real omni wrapper did not honor explicit OMNI_O5_WARMUP_SPEECH=0 override"
pass "real omni wrapper from packaging/build_debs.sh verified child env (default=1, gpu:0, override=0)"

echo "=== RELEASE EVB SMOKE SELF-TEST PASSED (${PASS_CNT} checks) ==="
