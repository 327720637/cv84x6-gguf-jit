#!/usr/bin/env bash
# G6 Repository Compliance, Hygiene, and libbmlib ABI Allowlist Gate.
#
# SPDX-License-Identifier: Apache-2.0
#
# Checks:
#   1. VERSION SemVer validity (and exact tag == "v<VERSION>" in release mode).
#   2. Apache-2.0 LICENSE and NOTICE presence and non-emptiness.
#   3. Zero hardcoded model-architecture / model-type branching in src/ and include/.
#   4. Zero local-path, private-IP, secret-token, internal-ticket, or disallowed-term leakage.
#   5. Optional libggml-cv84x6.so NEEDED & 25-symbol libbmlib ABI allowlist audit.
#   6. Optional .deb directory audit confirming no CI stub files are bundled.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="pr"
TAG=""
PLUGIN_SOS=()
DEB_DIR=""
ALLOWLIST="${REPO_ROOT}/packaging/ci_bmlib_stub/allowed_bmlib_symbols.txt"
COMMIT_RANGE=""

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --mode pr|release      Compliance check mode (default: pr)
  --tag TAG              Release Git tag (required in release mode, e.g. v1.0.0)
  --plugin PATH          Path to cross-compiled libggml-cv84x6.so for ABI audit
                         (may be specified multiple times, e.g. v3, v4, and omni)
  --deb-dir DIR          Directory containing built .deb archives to verify zero stub leakage
  --allowlist PATH       Path to allowed_bmlib_symbols.txt (default: ${ALLOWLIST})
  --commit-range RANGE   Optional git commit range for PR commit-message ticket advisory
  -h, --help             Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --mode)         MODE="$2"; shift 2 ;;
        --tag)          TAG="$2"; shift 2 ;;
        --plugin)       PLUGIN_SOS+=("$2"); shift 2 ;;
        --deb-dir)      DEB_DIR="$2"; shift 2 ;;
        --allowlist)    ALLOWLIST="$2"; shift 2 ;;
        --commit-range) COMMIT_RANGE="$2"; shift 2 ;;
        -h|--help)      usage; exit 0 ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "${MODE}" in
    pr|release) ;;
    *)
        echo "ERROR: Invalid --mode '${MODE}' (expected 'pr' or 'release')" >&2
        exit 2
        ;;
esac

FAILURES=0
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cv84x6-compliance.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

pass() {
    echo "[PASS] $*"
}

warn() {
    echo "[WARN] $*" >&2
}

fail() {
    echo "[FAIL] $*" >&2
    FAILURES=$((FAILURES + 1))
}

# ==============================================================================
# Check 1: VERSION SemVer format & release tag consistency
# ==============================================================================
VERSION_FILE="${REPO_ROOT}/VERSION"
PKG_VERSION=""
if [ ! -f "${VERSION_FILE}" ]; then
    fail "Missing VERSION file at ${VERSION_FILE}"
else
    PKG_VERSION="$(tr -d '[:space:]' < "${VERSION_FILE}")"
    if [[ "${PKG_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.+-]+)?$ ]]; then
        pass "VERSION '${PKG_VERSION}' is valid SemVer"
    else
        fail "VERSION '${PKG_VERSION}' is not valid SemVer"
    fi
fi

if [ "${MODE}" = "release" ]; then
    if [ -z "${TAG}" ]; then
        fail "--mode release requires --tag v<VERSION>"
    elif [ "${TAG}" != "v${PKG_VERSION}" ]; then
        fail "Release tag '${TAG}' does not match 'v${PKG_VERSION}' from VERSION"
    else
        pass "Release tag '${TAG}' matches VERSION '${PKG_VERSION}'"
    fi
fi

# ==============================================================================
# Check 2: LICENSE (Apache-2.0) and NOTICE presence
# ==============================================================================
LICENSE_FILE="${REPO_ROOT}/LICENSE"
NOTICE_FILE="${REPO_ROOT}/NOTICE"

if [ -s "${LICENSE_FILE}" ] && grep -q "Apache License" "${LICENSE_FILE}" && grep -q "Version 2.0" "${LICENSE_FILE}"; then
    pass "LICENSE exists, non-empty, and identifies Apache License Version 2.0"
else
    fail "LICENSE missing, empty, or does not identify Apache License Version 2.0"
fi

if [ -s "${NOTICE_FILE}" ]; then
    pass "NOTICE exists and is non-empty"
else
    fail "NOTICE missing or empty"
fi

# ==============================================================================
# Check 3: Zero model-name / model-architecture string hardcoding in src/ & include/
# ==============================================================================
if python3 - "${REPO_ROOT}" <<'PY'
import os
import re
import sys

repo_root = sys.argv[1]
violations = []

# Explicit narrow allowlist for standalone GGUF spec parser only
# (never allowed in ggml_graph_plan, ggml_backend, jit_*, engine, vision).
ALLOWED_GGUF_PARSER_LINES = {
    ("src/gguf.cpp", 'key == "general.architecture"'),
}

re_arch_key = re.compile(r'\bgeneral\.architecture\b')
re_model_type = re.compile(r'\bmodel_type\b')
re_arch_cmp = re.compile(r'\b(?:architecture|arch|model_name)\s*(?:==|!=)\s*"')
re_str_model_cmp = re.compile(
    r'\b(?:std::)?(?:strcmp|strncmp|strstr)\s*\([^)]*(?:architecture|model_type|model_name)',
    re.IGNORECASE,
)

for base_dir in ("src", "include"):
    full_base = os.path.join(repo_root, base_dir)
    if not os.path.isdir(full_base):
        continue
    for root, dirs, files in os.walk(full_base):
        dirs[:] = sorted(d for d in dirs if d != "third_party")
        for fname in sorted(files):
            if not fname.endswith((".c", ".cc", ".cpp", ".h", ".hpp", ".inl")):
                continue
            fpath = os.path.join(root, fname)
            rel = os.path.relpath(fpath, repo_root).replace(os.sep, "/")
            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                for lineno, line in enumerate(f, 1):
                    stripped = line.strip()
                    if stripped.startswith("//") or stripped.startswith("*"):
                        continue
                    is_allowed = any(
                        rel == a_rel and a_sub in line
                        for a_rel, a_sub in ALLOWED_GGUF_PARSER_LINES
                    )
                    if is_allowed:
                        continue
                    if (
                        re_arch_key.search(line)
                        or re_model_type.search(line)
                        or re_arch_cmp.search(line)
                        or re_str_model_cmp.search(line)
                    ):
                        violations.append(f"{rel}:{lineno}: {stripped}")

if violations:
    print("Model-name/architecture hardcoding violations detected:", file=sys.stderr)
    for v in violations:
        print(f"  {v}", file=sys.stderr)
    sys.exit(1)
PY
then
    pass "Zero disallowed model-architecture / model-type string branching in src/ and include/"
else
    fail "Disallowed model-architecture / model-type string branching detected"
fi

# ==============================================================================
# Check 4: Zero local paths, private IPs, secrets, or internal ticket IDs
# ==============================================================================
if python3 - "${REPO_ROOT}" <<'PY'
import os
import re
import subprocess
import sys

repo_root = sys.argv[1]

# Collect tracked + untracked non-ignored files when inside a git worktree.
files_to_scan = []
try:
    out = subprocess.check_output(
        ["git", "-C", repo_root, "ls-files", "-co", "--exclude-standard", "-z"],
        stderr=subprocess.DEVNULL,
    )
    for entry in out.split(b"\x00"):
        if not entry:
            continue
        rel = entry.decode("utf-8", errors="surrogateescape")
        full = os.path.join(repo_root, rel)
        if os.path.isfile(full) and not os.path.islink(full):
            files_to_scan.append(rel)
except Exception:
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = sorted(
            d for d in dirs
            if d not in (".git", "build", "out") and not d.startswith("build-")
        )
        for fname in sorted(files):
            full = os.path.join(root, fname)
            if os.path.isfile(full) and not os.path.islink(full):
                files_to_scan.append(os.path.relpath(full, repo_root).replace(os.sep, "/"))

re_user_home = re.compile(r"(?:^|[\s'\"(=:,])/(?:home|Users)/[A-Za-z0-9._-]+/")
re_local_mnt = re.compile(r"/mnt/(?:sd[a-z][0-9]*|nvme[0-9]+|data[0-9]*)")
re_private_ip = re.compile(
    r"(?:^|[^0-9.])("
    r"10\.(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\."
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\."
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)"
    r"|172\.(?:1[6-9]|2[0-9]|3[01])\."
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\."
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)"
    r"|192\.168\."
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\."
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)"
    r")(?:[^0-9.]|$)"
)
re_secret = re.compile(
    r"(?:"
    r"\bghp_[A-Za-z0-9]{20,}\b"
    r"|\bgho_[A-Za-z0-9]{20,}\b"
    r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b"
    r"|\bhf_[A-Za-z0-9]{20,}\b"
    r"|\bsk-[A-Za-z0-9]{20,}\b"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
    r"|(?:password|passwd|api_key|secret_key|access_token)\s*[:=]\s*['\"][^'\"\s]{6,}['\"]"
    r")"
)
re_ticket = re.compile(r"\b([A-Z]{2,5})-([0-9]{3,})\b")
re_forbidden_term = re.compile(r"[cC]90[6]")

# Standard technical prefixes that match [A-Z]{2,5}-[0-9]{3,} legitimately.
ALLOWED_TICKET_PREFIXES = {
    "SHA", "ISO", "RFC", "CVE", "UTF", "GCC", "ABI", "API", "CPU", "NPU",
    "DMA", "ARM", "AMD", "INT", "FP", "BF", "IEEE", "POSIX", "SPDX", "HTTP",
    "LLVM", "SIMD", "NEON", "GGUF", "GGML", "CUDA", "ROCM", "DDR", "ION",
    "LMEM", "GDMA", "TIU", "BDC", "QSA", "PLE", "MTP", "MOE", "VIT", "VLM",
    "LLM", "KV", "CV", "BM", "SG", "CWE", "AES", "RSA", "TLS", "SSL",
    "AVX", "SSE", "SVE", "SME", "FMA", "HBM", "PCI", "PCIE", "USB", "SSH",
    "TCP", "UDP", "DNS", "JSON", "YAML", "HTML", "ANSI", "ASCII", "PR",
}

violations = []

for rel in sorted(files_to_scan):
    full = os.path.join(repo_root, rel)
    try:
        with open(full, "rb") as fb:
            raw = fb.read()
    except OSError:
        continue
    if b"\x00" in raw[:4096]:
        continue  # skip binary files
    text = raw.decode("utf-8", errors="replace")

    for lineno, line in enumerate(text.splitlines(), 1):
        # Skip self-definition of regexes inside this compliance script itself
        if rel == "tools/ci_compliance_check.sh":
            continue
        if re_user_home.search(line):
            violations.append(f"{rel}:{lineno}: local user-home path leaked")
        if re_local_mnt.search(line):
            violations.append(f"{rel}:{lineno}: local mount path leaked")
        if re_private_ip.search(line):
            violations.append(f"{rel}:{lineno}: private IPv4 address leaked")
        if re_secret.search(line):
            violations.append(f"{rel}:{lineno}: hardcoded secret/token/credential detected")
        for m in re_ticket.finditer(line):
            prefix = m.group(1)
            if prefix not in ALLOWED_TICKET_PREFIXES:
                violations.append(
                    f"{rel}:{lineno}: internal ticket identifier '{m.group(0)}' leaked"
                )
        if re_forbidden_term.search(line):
            violations.append(
                f"{rel}:{lineno}: disallowed coprocessor codename detected (use 'TPU协处理器' / 'TPU coprocessor')"
            )

if violations:
    print("Hygiene / leakage violations detected:", file=sys.stderr)
    for v in violations:
        print(f"  {v}", file=sys.stderr)
    sys.exit(1)
PY
then
    pass "Zero leaked local paths, private IPs, hardcoded credentials, internal ticket IDs, or disallowed codenames"
else
    fail "Repository hygiene / secret / path leakage check failed"
fi

# ==============================================================================
# Check 4b: Advisory check for internal ticket IDs in PR commit messages
# ==============================================================================
if [ "${MODE}" = "pr" ] || [ -n "${COMMIT_RANGE}" ]; then
    python3 - "${REPO_ROOT}" "${COMMIT_RANGE}" <<'PY'
import os
import re
import subprocess
import sys

repo_root = sys.argv[1]
explicit_range = sys.argv[2]

ALLOWED_TICKET_PREFIXES = {
    "SHA", "ISO", "RFC", "CVE", "UTF", "GCC", "ABI", "API", "CPU", "NPU",
    "DMA", "ARM", "AMD", "INT", "FP", "BF", "IEEE", "POSIX", "SPDX", "HTTP",
    "LLVM", "SIMD", "NEON", "GGUF", "GGML", "CUDA", "ROCM", "DDR", "ION",
    "LMEM", "GDMA", "TIU", "BDC", "QSA", "PLE", "MTP", "MOE", "VIT", "VLM",
    "LLM", "KV", "CV", "BM", "SG", "CWE", "AES", "RSA", "TLS", "SSL",
    "AVX", "SSE", "SVE", "SME", "FMA", "HBM", "PCI", "PCIE", "USB", "SSH",
    "TCP", "UDP", "DNS", "JSON", "YAML", "HTML", "ANSI", "ASCII", "PR",
}
re_ticket = re.compile(r"\b([A-Z]{2,5})-([0-9]{3,})\b")

def run_git(*args):
    return subprocess.run(
        ["git", "-C", repo_root, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )

if run_git("rev-parse", "--is-inside-work-tree").returncode != 0:
    sys.exit(0)

rev_args = []
if explicit_range:
    rev_args = [explicit_range]
else:
    base_ref = os.environ.get("GITHUB_BASE_REF", "")
    candidates = []
    if base_ref:
        candidates.append(f"origin/{base_ref}")
    candidates.extend(["origin/main", "main"])
    head_sha = run_git("rev-parse", "HEAD").stdout.strip()
    for ref in candidates:
        mb = run_git("merge-base", ref, "HEAD")
        if mb.returncode == 0:
            base_sha = mb.stdout.strip()
            if base_sha and base_sha != head_sha:
                rev_args = [f"{base_sha}..HEAD"]
                break
    if not rev_args:
        rev_args = ["-n", "1", "HEAD"]

log_proc = run_git("log", "--format=%H%x1f%B%x1e", *rev_args)
if log_proc.returncode != 0:
    sys.exit(0)

checked = 0
advisories = []
for record in log_proc.stdout.split("\x1e"):
    record = record.strip("\n")
    if not record or "\x1f" not in record:
        continue
    sha, msg = record.split("\x1f", 1)
    checked += 1
    seen = []
    for m in re_ticket.finditer(msg):
        if m.group(1) not in ALLOWED_TICKET_PREFIXES and m.group(0) not in seen:
            seen.append(m.group(0))
    if seen:
        advisories.append((sha[:8], seen))

if advisories:
    for short_sha, ids in advisories:
        print(
            f"[WARN] Commit {short_sha} message contains internal ticket ID(s): "
            f"{', '.join(ids)} — please strip internal ticket IDs from PR commit "
            f"messages and merge title/body before merging to public main.",
            file=sys.stderr,
        )
elif checked > 0:
    print(f"[PASS] Checked {checked} commit message(s): zero internal ticket IDs")
PY
fi

# ==============================================================================
# Check 5: Optional libggml-cv84x6.so NEEDED & 25-symbol libbmlib ABI allowlist
# ==============================================================================
if [ "${#PLUGIN_SOS[@]}" -gt 0 ]; then
    if [ ! -f "${ALLOWLIST}" ]; then
        fail "Missing libbmlib symbol allowlist: ${ALLOWLIST}"
    elif ! command -v readelf >/dev/null 2>&1; then
        fail "readelf not found in PATH"
    else
        grep -Ev '^[[:space:]]*(#|$)' "${ALLOWLIST}" | LC_ALL=C sort -u > "${TMP_DIR}/expected.txt"
        ALLOWED_NEEDED_RE='^(libggml-base\.so\.[01]|libbmlib\.so\.0|libc\.so\.6|libm\.so\.6|libstdc\+\+\.so\.6|libgcc_s\.so\.1|libpthread\.so\.0|libdl\.so\.2|ld-linux-aarch64\.so\.1|ld-linux-x86-64\.so\.2)$'

        PLUGIN_IDX=0
        for PLUGIN_SO in "${PLUGIN_SOS[@]}"; do
            PLUGIN_IDX=$((PLUGIN_IDX + 1))
            if [ ! -f "${PLUGIN_SO}" ]; then
                fail "Specified --plugin file does not exist: ${PLUGIN_SO}"
                continue
            fi

            NEEDED_LIST="$(readelf -d "${PLUGIN_SO}" | sed -nE 's/.*\(NEEDED\).*Shared library: \[([^]]+)\].*/\1/p')"
            HAS_BMLIB=0
            NEEDED_OK=1

            while IFS= read -r lib; do
                [ -n "${lib}" ] || continue
                case "${lib}" in
                    libbmlib.so.0) HAS_BMLIB=1 ;;
                    libbmrt.so*|libgomp.so*)
                        fail "Forbidden NEEDED library '${lib}' in ${PLUGIN_SO}"
                        NEEDED_OK=0
                        ;;
                esac
                if ! [[ "${lib}" =~ ${ALLOWED_NEEDED_RE} ]]; then
                    fail "Non-whitelisted NEEDED library '${lib}' in ${PLUGIN_SO}"
                    NEEDED_OK=0
                fi
            done <<< "${NEEDED_LIST}"

            if [ "${HAS_BMLIB}" -ne 1 ]; then
                fail "Plugin ${PLUGIN_SO} does not declare NEEDED libbmlib.so.0"
                NEEDED_OK=0
            fi
            if [ "${NEEDED_OK}" -eq 1 ]; then
                pass "Plugin #${PLUGIN_IDX} (${PLUGIN_SO}) NEEDED libraries strictly match whitelist (0 libbmrt, 0 libgomp)"
            fi

            ACTUAL_RAW="${TMP_DIR}/actual_raw_${PLUGIN_IDX}.txt"
            readelf -Ws --dyn-syms "${PLUGIN_SO}" \
                | awk '$7 == "UND" && ($8 ~ /^bm_/ || $8 ~ /^tpu_kernel_/) { print $8 }' \
                | LC_ALL=C sort -u > "${ACTUAL_RAW}"

            if grep -q '@' "${ACTUAL_RAW}"; then
                fail "Versioned libbmlib symbols detected in ${PLUGIN_SO} (must be unversioned):"
                grep '@' "${ACTUAL_RAW}" >&2
            elif diff -u "${TMP_DIR}/expected.txt" "${ACTUAL_RAW}"; then
                CNT="$(wc -l < "${ACTUAL_RAW}" | tr -d '[:space:]')"
                pass "Plugin #${PLUGIN_IDX} (${PLUGIN_SO}) libbmlib UND symbols (${CNT}/${CNT}) match ${ALLOWLIST} exactly"
            else
                fail "Plugin #${PLUGIN_IDX} (${PLUGIN_SO}) libbmlib UND symbols diverge from ${ALLOWLIST}"
            fi
        done
    fi
fi

# ==============================================================================
# Check 6: Optional .deb archive stub-isolation audit
# ==============================================================================
if [ -n "${DEB_DIR}" ]; then
    if [ ! -d "${DEB_DIR}" ]; then
        fail "Specified --deb-dir does not exist: ${DEB_DIR}"
    else
        command -v dpkg-deb >/dev/null 2>&1 || { fail "dpkg-deb not found in PATH"; exit 1; }
        DEB_OK=1
        DEB_COUNT=0
        shopt -s nullglob
        for deb in "${DEB_DIR}"/*.deb; do
            DEB_COUNT=$((DEB_COUNT + 1))
            deb_base="$(basename "${deb}")"
            listing_file="$(mktemp "${TMP_DIR}/deb-contents.XXXXXX")"
            err_file="${listing_file}.err"
            if ! dpkg-deb --contents "${deb}" > "${listing_file}" 2>"${err_file}"; then
                fail "Failed to list .deb archive contents (corrupt or unreadable): ${deb_base}"
                if [ -s "${err_file}" ]; then
                    sed 's/^/  /' "${err_file}" >&2
                fi
                DEB_OK=0
            elif [ ! -s "${listing_file}" ]; then
                fail "Empty .deb archive listing (corrupt archive): ${deb_base}"
                DEB_OK=0
            else
                set +e
                grep -Eq 'libbmlib\.so|bmlib_runtime\.h|ci_bmlib_stub' "${listing_file}"
                grep_rc=$?
                set -e
                if [ "${grep_rc}" -eq 0 ]; then
                    fail "CI bmlib stub artifact leaked into release package: ${deb_base}"
                    DEB_OK=0
                elif [ "${grep_rc}" -ne 1 ]; then
                    fail "Failed scanning .deb archive listing for ${deb_base} (grep rc=${grep_rc})"
                    DEB_OK=0
                fi
            fi
            rm -f "${listing_file}" "${err_file}"
        done
        shopt -u nullglob
        if [ "${DEB_COUNT}" -eq 0 ]; then
            fail "No .deb archives found in ${DEB_DIR}"
        elif [ "${DEB_OK}" -eq 1 ]; then
            pass "Audited ${DEB_COUNT} .deb archive(s): zero CI bmlib stub leakage"
        fi
    fi
fi

if [ "${FAILURES}" -gt 0 ]; then
    echo "=== COMPLIANCE CHECK FAILED (${FAILURES} failure(s)) ===" >&2
    exit 1
fi

echo "=== COMPLIANCE CHECK PASSED (mode=${MODE}) ==="
