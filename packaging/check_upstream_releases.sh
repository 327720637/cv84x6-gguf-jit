#!/usr/bin/env bash
# Check latest formal upstream releases against packaging/upstream.env.
#
# SPDX-License-Identifier: Apache-2.0
#
# Uses Python 3 standard library only (zero third-party dependencies).
# Honors GITHUB_TOKEN / GH_TOKEN to avoid unauthenticated GitHub API rate limits.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST_PATH="${SCRIPT_DIR}/upstream.env"
DO_UPDATE=0
JSON_OUT=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Compare pinned upstream revisions in packaging/upstream.env with the latest
formal GitHub releases for llama.cpp, whisper.cpp, and stable-diffusion.cpp.

Options:
  --manifest PATH   Path to upstream.env (default: ${MANIFEST_PATH})
  --update          Atomically update upstream.env with latest formal tags/commits
  --json            Output machine-readable JSON instead of a table
  -h, --help        Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --manifest) MANIFEST_PATH="$2"; shift 2 ;;
        --update)   DO_UPDATE=1; shift ;;
        --json)     JSON_OUT=1; shift ;;
        -h|--help)  usage; exit 0 ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

command -v python3 >/dev/null 2>&1 || {
    echo "ERROR: python3 is required" >&2
    exit 1
}

[ -f "${MANIFEST_PATH}" ] || {
    echo "ERROR: Manifest not found: ${MANIFEST_PATH}" >&2
    exit 1
}

python3 - "${MANIFEST_PATH}" "${DO_UPDATE}" "${JSON_OUT}" <<'PY'
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

manifest_path = sys.argv[1]
do_update = sys.argv[2] == "1"
json_out = sys.argv[3] == "1"

SPECS = [
    {
        "name": "llama.cpp",
        "prefix": "LLAMA_CPP",
        "require_v_tag": True,
        "skip_prerelease": True,
    },
    {
        "name": "whisper.cpp",
        "prefix": "WHISPER_CPP",
        "require_v_tag": True,
        "skip_prerelease": True,
    },
    {
        "name": "stable-diffusion.cpp",
        "prefix": "SD_CPP",
        "require_v_tag": False,
        "skip_prerelease": False,
    },
]


def parse_env(path):
    values = {}
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            values[k] = v
    return values


def repo_slug_from_url(url):
    m = re.match(r"^https://github\.com/([^/]+/[^/]+?)(?:\.git)?/?$", url.strip())
    if not m:
        raise ValueError(f"Unsupported GitHub repository URL: {url}")
    return m.group(1)


def github_get_json(url, token):
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "cv84x6-gguf-jit-upstream-checker",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GitHub API HTTP {exc.code} for {url}: {body[:300]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error querying {url}: {exc}") from exc


def release_matches(rel, spec):
    if rel.get("draft"):
        return False
    if spec["skip_prerelease"] and rel.get("prerelease"):
        return False
    tag = rel.get("tag_name") or ""
    if not tag:
        return False
    if spec["require_v_tag"] and not re.match(r"^v[0-9]", tag):
        return False
    return True


def fetch_latest_release(slug, spec, token):
    # Fast path: /releases/latest returns the latest non-draft, non-prerelease release.
    try:
        latest = github_get_json(f"https://api.github.com/repos/{slug}/releases/latest", token)
        if release_matches(latest, spec):
            return latest
    except RuntimeError:
        pass

    # Fallback: paginate /releases to find the latest matching release.
    for page in range(1, 6):
        rels = github_get_json(
            f"https://api.github.com/repos/{slug}/releases?per_page=100&page={page}",
            token,
        )
        if not rels:
            break
        for rel in rels:
            if release_matches(rel, spec):
                return rel
    raise RuntimeError(f"No matching formal release found for {slug}")


def resolve_tag_commit(slug, tag, token):
    quoted = urllib.parse.quote(tag, safe="")
    ref = github_get_json(f"https://api.github.com/repos/{slug}/git/ref/tags/{quoted}", token)
    obj = ref.get("object") or {}
    obj_type = obj.get("type")
    sha = obj.get("sha")
    if obj_type == "tag" and obj.get("url"):
        # Dereference annotated tag (handle nested tags defensively).
        hops = 0
        while obj_type == "tag" and obj.get("url") and hops < 4:
            tag_obj = github_get_json(obj["url"], token)
            obj = tag_obj.get("object") or {}
            obj_type = obj.get("type")
            sha = obj.get("sha")
            hops += 1
    if not sha or not re.match(r"^[0-9a-f]{40}$", sha):
        raise RuntimeError(f"Failed to dereference tag {tag} in {slug} to 40-char commit SHA (got {sha!r})")
    return sha


def atomic_update_manifest(path, updates):
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    remaining = dict(updates)
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in remaining:
                new_lines.append(f"{key}={remaining.pop(key)}\n")
                continue
        new_lines.append(line)

    if remaining:
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] += "\n"
        for key, val in remaining.items():
            new_lines.append(f"{key}={val}\n")

    parent = os.path.dirname(os.path.abspath(path))
    fd, tmp_path = tempfile.mkstemp(prefix=".upstream.env.", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tf:
            tf.writelines(new_lines)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
pinned = parse_env(manifest_path)

results = []
pending_updates = {}

for spec in SPECS:
    prefix = spec["prefix"]
    repo_url = pinned.get(f"{prefix}_REPO", "")
    if not repo_url:
        raise RuntimeError(f"Missing {prefix}_REPO in {manifest_path}")
    slug = repo_slug_from_url(repo_url)
    cur_tag = pinned.get(f"{prefix}_TAG", "")
    cur_commit = pinned.get(f"{prefix}_COMMIT", "")

    rel = fetch_latest_release(slug, spec, token)
    latest_tag = rel["tag_name"]
    latest_commit = resolve_tag_commit(slug, latest_tag, token)
    published_at = rel.get("published_at") or ""

    up_to_date = (cur_tag == latest_tag and cur_commit == latest_commit)
    status = "UP-TO-DATE" if up_to_date else "UPDATE-AVAILABLE"
    results.append(
        {
            "name": spec["name"],
            "repo": slug,
            "pinned_tag": cur_tag,
            "pinned_commit": cur_commit,
            "latest_tag": latest_tag,
            "latest_commit": latest_commit,
            "published_at": published_at,
            "prerelease": bool(rel.get("prerelease", False)),
            "status": status,
        }
    )
    if not up_to_date:
        pending_updates[f"{prefix}_TAG"] = latest_tag
        pending_updates[f"{prefix}_COMMIT"] = latest_commit

updated = False
if do_update and pending_updates:
    atomic_update_manifest(manifest_path, pending_updates)
    updated = True

if json_out:
    print(
        json.dumps(
            {
                "manifest": os.path.basename(manifest_path),
                "updated": updated,
                "upstreams": results,
            },
            indent=2,
        )
    )
else:
    header = (
        f"{'Project':<22} {'Pinned Tag':<22} {'Pinned Commit':<12} "
        f"{'Latest Tag':<22} {'Latest Commit':<12} {'Status'}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['name']:<22} {r['pinned_tag']:<22} {r['pinned_commit'][:10]:<12} "
            f"{r['latest_tag']:<22} {r['latest_commit'][:10]:<12} {r['status']}"
        )
    if updated:
        print(f"\nUpdated {os.path.basename(manifest_path)} atomically.")
    elif do_update:
        print(f"\n{os.path.basename(manifest_path)} is already up to date.")
PY
