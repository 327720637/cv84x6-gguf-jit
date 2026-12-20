#!/usr/bin/env python3
"""Compare greedy token IDs from a running local llama-server -np 8 -cb."""

import argparse
import concurrent.futures
import json
import threading
import urllib.request
from pathlib import Path

TOPICS = ("Japan", "France", "Mexico", "Spain", "Italy", "Germany", "Canada", "Brazil")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--widths", nargs="+", type=int, choices=range(2, 9), default=list(range(2, 9)))
    parser.add_argument("--output", type=Path, help="Write the token arrays as JSON")
    args = parser.parse_args()

    def complete(topic, barrier=None):
        body = {
            "prompt": (f"Question: What is the capital of {topic}?\n"
                       f"Answer: The capital of {topic} is"),
            "temperature": 0, "seed": 3645, "n_predict": 24, "ignore_eos": True,
            "cache_prompt": False, "return_tokens": True,
        }
        request = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/completion", json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        if barrier is not None:
            barrier.wait(timeout=10)
        with urllib.request.urlopen(request, timeout=60) as response:
            ids = json.load(response)["tokens"]
        if len(ids) != 24 or not all(isinstance(t, int) for t in ids):
            raise ValueError(f"Missing token IDs for {topic}")
        return ids

    serial = [complete(topic) for topic in TOPICS]
    if len(set(map(tuple, serial))) != len(serial):
        raise ValueError("Serial continuations must be distinct for this isolation test")
    results = {"serial": serial}
    passed = True
    for width in args.widths:
        barrier = threading.Barrier(width)
        with concurrent.futures.ThreadPoolExecutor(width) as pool:
            requests = [pool.submit(complete, topic, barrier) for topic in TOPICS[:width]]
            batch = [req.result() for req in requests]
        results[str(width)] = batch
        errors = []
        for i, (ref, got) in enumerate(zip(serial, batch)):
            if ref != got:
                first = next(j for j in range(len(ref)) if ref[j] != got[j])
                errors.append(f"{TOPICS[i]} token {first + 1}: {ref[first]} vs {got[first]}")
        print(f"width={width} EXACT_MATCH={width - len(errors)}/{width}", *errors, flush=True)
        passed &= not errors
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
