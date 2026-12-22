"""Check every backend record in a model gate, including non-final contexts."""

import argparse
import re
from collections import Counter

MARKER = "[cv84x6-ggml-stats]"
COUNTS = ("graphs", "llm_fused", "mtp_fused", "vit_fused", "fallback",
          "host_mock_matched", "cpu_fallback_ops", "multi_fullnet")


def check(mode, lines):
    totals = Counter()
    for lineno, line in enumerate(lines, 1):
        if MARKER not in line:
            continue
        fields = {}
        for field in line.partition(MARKER)[2].split():
            name, sep, value = field.partition("=")
            if not sep or name in fields:
                raise ValueError(f"invalid stats field at line {lineno}: {field}")
            fields[name] = value
        if fields.get("mode") != mode:
            raise ValueError(f"expected mode={mode} at line {lineno}")
        for key in COUNTS:
            if not re.fullmatch("[0-9]+", fields.get(key, "")):
                raise ValueError(f"missing or invalid {key} at line {lineno}")
        counts = {key: int(fields[key]) for key in COUNTS}
        if counts["fallback"]:
            raise ValueError(f"whole-graph fallback at line {lineno}")
        graphs = counts["graphs"]
        if mode == "host_mock":
            if any(counts[k] for k in ("llm_fused", "mtp_fused", "vit_fused", "multi_fullnet")):
                raise ValueError(f"host mock reported NPU work at line {lineno}")
            if graphs != counts["host_mock_matched"] or (graphs and not counts["cpu_fallback_ops"]):
                raise ValueError(f"unexpected host execution counts at line {lineno}")
        elif counts["host_mock_matched"] or (graphs and not counts["llm_fused"]):
            raise ValueError(f"expected NPU LLM fusion at line {lineno}")
        totals.update(counts)
    if not totals["graphs"]:
        raise ValueError("no active backend stats")
    if mode == "npu" and not totals["multi_fullnet"]:
        raise ValueError("no NPU launches")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("host_mock", "npu"))
    parser.add_argument("log", type=argparse.FileType(encoding="utf-8", errors="replace"))
    args = parser.parse_args()
    try:
        stats = check(args.mode, args.log)
    except ValueError as error:
        parser.exit(1, f"FAIL [{args.log.name}] {error}\n")
    print("mode=" + args.mode, *(f"{key}={stats[key]}" for key in COUNTS))
