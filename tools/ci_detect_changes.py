#!/usr/bin/env python3
"""Smart path-based CI change router (zero third-party dependencies).

Classifies changed files into three profiles for GitHub Actions ci.yml:
  - docs_only: only Markdown / docs / LICENSE / NOTICE / .gitignore changed
               -> runs compliance-fast only (~15s), skips all C++/AArch64 builds.
  - sim_only:  only sim/** / tools/run_sim_* (plus optional docs) changed
               -> runs sim-fullstack-e2e + host GCC/Clang/Sanitizers + compliance-fast,
                  skips aarch64-cross (SIM=OFF) and upstream plugin suites.
  - code_full: everything else (src/, include/, CMakeLists.txt, tests/, tools/,
               packaging/, .github/, VERSION, etc.) or unknown/empty diff
               -> fans out all 5 parallel CI jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Dict, Iterable, List, Sequence

DOC_EXACT = {"LICENSE", "NOTICE", ".gitignore"}
SIM_EXACT = {"tools/run_sim_ci.sh", "tools/run_sim_selftest.sh"}


def is_doc_path(path: str) -> bool:
    p = path.strip().lstrip("./")
    if not p:
        return False
    if p in DOC_EXACT:
        return True
    if p.startswith("docs/") or p.endswith(".md"):
        return True
    return False


def is_sim_path(path: str) -> bool:
    p = path.strip().lstrip("./")
    if not p:
        return False
    if p.startswith("sim/") or p in SIM_EXACT:
        return True
    return False


def classify_paths(paths: Sequence[str], force_full: bool = False) -> Dict[str, object]:
    cleaned = [p.strip().lstrip("./") for p in paths if p.strip()]
    if force_full or not cleaned:
        return {
            "profile": "code_full",
            "changed_count": len(cleaned),
            "docs_only": False,
            "run_host": True,
            "run_sim": True,
            "run_aarch64": True,
            "run_upstream": True,
        }

    if all(is_doc_path(p) for p in cleaned):
        return {
            "profile": "docs_only",
            "changed_count": len(cleaned),
            "docs_only": True,
            "run_host": False,
            "run_sim": False,
            "run_aarch64": False,
            "run_upstream": False,
        }

    if all(is_sim_path(p) or is_doc_path(p) for p in cleaned):
        return {
            "profile": "sim_only",
            "changed_count": len(cleaned),
            "docs_only": False,
            "run_host": True,
            "run_sim": True,
            "run_aarch64": False,
            "run_upstream": False,
        }

    return {
        "profile": "code_full",
        "changed_count": len(cleaned),
        "docs_only": False,
        "run_host": True,
        "run_sim": True,
        "run_aarch64": True,
        "run_upstream": True,
    }


def collect_git_diff_paths(base: str, head: str, cwd: str) -> List[str]:
    if not base or set(base) == {"0"}:
        return []
    cmd = ["git", "-C", cwd, "diff", "--name-only", f"{base}...{head}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        # Fallback to two-dot diff in shallow clones if merge-base is unavailable
        cmd2 = ["git", "-C", cwd, "diff", "--name-only", base, head]
        proc = subprocess.run(cmd2, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def format_bool(v: object) -> str:
    return "true" if bool(v) else "false"


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(description="Classify changed paths for CI workflow routing")
    ap.add_argument("--event", default="", help="GitHub event_name (pull_request, push, workflow_dispatch)")
    ap.add_argument("--base", default="", help="Base commit SHA")
    ap.add_argument("--head", default="HEAD", help="Head commit SHA")
    ap.add_argument("--cwd", default=".", help="Git repository root")
    ap.add_argument("--files", nargs="*", help="Explicit list of changed file paths (for testing)")
    ap.add_argument("--files-file", default="", help="File containing newline-separated changed paths")
    ap.add_argument("--github-output", default="", help="Optional path to $GITHUB_OUTPUT")
    ap.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    args = ap.parse_args(argv)

    force_full = (args.event == "workflow_dispatch")
    paths: List[str] = []
    if args.files is not None:
        paths = list(args.files)
    elif args.files_file:
        with open(args.files_file, "r", encoding="utf-8") as fh:
            paths = [line.strip() for line in fh if line.strip()]
    elif not force_full:
        paths = collect_git_diff_paths(args.base, args.head, args.cwd)

    result = classify_paths(paths, force_full=force_full)

    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as out:
            out.write(f"profile={result['profile']}\n")
            out.write(f"changed_count={result['changed_count']}\n")
            for key in ("docs_only", "run_host", "run_sim", "run_aarch64", "run_upstream"):
                out.write(f"{key}={format_bool(result[key])}\n")

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"[ci_detect_changes] profile={result['profile']} files={result['changed_count']} "
            f"docs_only={format_bool(result['docs_only'])} run_host={format_bool(result['run_host'])} "
            f"run_sim={format_bool(result['run_sim'])} run_aarch64={format_bool(result['run_aarch64'])} "
            f"run_upstream={format_bool(result['run_upstream'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
