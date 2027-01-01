"""Check backend stats records and ION poison logs in EVB release smoke gates."""

import argparse
import math
import re
from collections import Counter

MARKER = "[cv84x6-ggml-stats]"
COUNTS = ("graphs", "llm_fused", "mtp_fused", "vit_fused", "fallback",
          "host_mock_matched", "cpu_fallback_ops", "multi_fullnet")

INIT_RE = re.compile(
    r"\[cv84x6-ggml\]\s+initialized BareRuntime\s+dev=([0-9]+)\b.*?\bheaps=([0-9]+)\s+heap_mask=0x([0-9A-Fa-f]+)"
)
HEAP_AVAIL_RE = re.compile(
    r"\[cv84x6-ggml\]\s+ION heap\s+([0-9]+):\s+avail=([0-9]+(?:\.[0-9]+)?)\s+MiB\s*/\s*total=([0-9]+(?:\.[0-9]+)?)\s+MiB"
)
POISON_RE = re.compile(
    r"poisoned and released\s+([0-9]+(?:\.[0-9]+)?)\s+MiB\s+ION"
    r"\s+on\s+dev=([0-9]+)\s+heap=([0-9]+)"
    r"\s+with\s+(0x[0-9A-Fa-f]+)(?:\s|$)"
)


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


def check_poison(expected_mib, lines):
    exp = float(expected_mib)
    if not (math.isfinite(exp) and exp > 0.0):
        raise ValueError(f"invalid expected poison MiB: {expected_mib}")

    current_dev = 0
    mask_heaps = {}
    avail_heaps = {}
    poisoned = []
    poisoned_by_dev = {}

    for lineno, line in enumerate(lines, 1):
        m_init = INIT_RE.search(line)
        if m_init:
            current_dev = int(m_init.group(1))
            hmask = int(m_init.group(3), 16)
            mask_heaps[current_dev] = {h for h in range(32) if (hmask & (1 << h))}
            continue

        m_hp = HEAP_AVAIL_RE.search(line)
        if m_hp:
            hid = int(m_hp.group(1))
            avail = float(m_hp.group(2))
            avail_heaps.setdefault(current_dev, {})[hid] = avail
            continue

        if "poisoned and released" in line:
            m_p = POISON_RE.search(line)
            if not m_p:
                raise ValueError(f"malformed ION poison log at line {lineno}: {line.strip()}")
            mib = float(m_p.group(1))
            dev_s = m_p.group(2)
            heap_s = m_p.group(3)
            pat = m_p.group(4).upper()
            if pat != "0X7FFF7FFF":
                raise ValueError(f"wrong ION poison pattern at line {lineno}: {pat} (expected 0x7FFF7FFF)")
            if not math.isfinite(mib) or mib < exp:
                raise ValueError(f"insufficient ION poison size at line {lineno}: {mib:.1f} MiB < {exp:.1f} MiB")
            if mib > exp + 0.15:
                raise ValueError(f"mismatched ION poison size at line {lineno}: {mib:.1f} MiB != {exp:.1f} MiB")
            dev = int(dev_s)
            heap = int(heap_s)
            poisoned.append((dev, heap, mib, pat))
            poisoned_by_dev.setdefault(dev, set()).add(heap)

    if not poisoned:
        raise ValueError("no evidence of ION poisoning")

    if not mask_heaps:
        raise ValueError("missing BareRuntime device initialization log for ION poison verification")

    unexpected_devs = sorted(d for d in poisoned_by_dev if d not in mask_heaps)
    if unexpected_devs:
        raise ValueError(
            f"ION poison logged for uninitialized device(s) {unexpected_devs} "
            f"(initialized devices: {sorted(mask_heaps.keys())})"
        )

    # Verify every eligible heap declared by (dev, heap_mask) on every initialized device was poisoned.
    # Never shrink mask_heaps when per-heap avail lines are missing; only exempt a heap when an
    # explicit ION heap avail record proves avail <= 64.0 MiB (below device.cpp poisonable chunk).
    for dev in sorted(mask_heaps.keys()):
        declared = set(mask_heaps[dev]) | set(avail_heaps.get(dev, {}).keys())
        dev_avail = avail_heaps.get(dev, {})
        req_heaps = {
            h for h in declared
            if not (h in dev_avail and dev_avail[h] <= 64.0)
        }
        if not req_heaps:
            continue
        seen = poisoned_by_dev.get(dev, set())
        missing = sorted(h for h in req_heaps if h not in seen)
        if missing:
            raise ValueError(
                f"incomplete ION poisoning on dev={dev}: missing heap(s) {missing} "
                f"(expected {sorted(req_heaps)}, poisoned {sorted(seen)})"
            )

    return poisoned


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("host_mock", "npu", "poison"))
    parser.add_argument("log", type=argparse.FileType(encoding="utf-8", errors="replace"))
    parser.add_argument("--expected-mib", type=float, default=1024.0)
    args = parser.parse_args()
    try:
        if args.mode == "poison":
            recs = check_poison(args.expected_mib, args.log)
            summary = ", ".join(
                f"dev={d}" + (f"/heap={h}" if h is not None else "") + f":{m:.1f}MiB"
                for d, h, m, _ in recs
            )
            print(f"poison_ok expected_mib={args.expected_mib:.1f} records={len(recs)} [{summary}]")
        else:
            stats = check(args.mode, args.log)
            print("mode=" + args.mode, *(f"{key}={stats[key]}" for key in COUNTS))
    except ValueError as error:
        parser.exit(1, f"FAIL [{args.log.name}] {error}\n")
