#!/usr/bin/env python3
"""Run v0.6.76 fused4 on EVB via /opt/sophgo/cv84x6_llm_server/lib/libcv84x6_llm.so:
  1. Cold load + Static/Peak ION + Prefill (64..2048) + Decode (kv~64/512/2048) benchmark at cap=4096
  2. Exact 2,048-token continuous causal Perplexity (PPL) on ppl_tokens.txt
  3. 70-item deterministic Greedy capability eval on capability_prompts.tsv
"""
import argparse
import ctypes
import math
import os
import subprocess
import sys
import time
import numpy as np

LIB_PATH = "/opt/sophgo/cv84x6_llm_server/lib/libcv84x6_llm.so"
EOS_IDS = {248044, 248046}


def read_ion_bytes() -> int:
    try:
        out = subprocess.check_output(
            ["sudo", "cat", "/sys/kernel/debug/ion/cvi_npu_heap_dump/summary"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines():
            if "total" in line.lower() and "bytes" not in line.lower():
                pass
        # Fallback: parse 'usage' or sum sizes
        for line in out.splitlines():
            if "usage:" in line:
                # e.g. 'usage: 4123456789'
                for tok in line.split():
                    if tok.isdigit():
                        return int(tok)
    except Exception:
        pass
    return -1


def load_lib():
    lib = ctypes.CDLL(LIB_PATH)
    lib.cv_q35f_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.cv_q35f_open.restype = ctypes.c_void_p
    lib.cv_q35f_close.argtypes = [ctypes.c_void_p]
    lib.cv_q35f_close.restype = None
    lib.cv_q35f_last_error.argtypes = []
    lib.cv_q35f_last_error.restype = ctypes.c_char_p
    lib.cv_q35f_vocab_size.argtypes = [ctypes.c_void_p]
    lib.cv_q35f_vocab_size.restype = ctypes.c_int
    lib.cv_q35f_reset.argtypes = [ctypes.c_void_p]
    lib.cv_q35f_reset.restype = ctypes.c_bool
    lib.cv_q35f_append.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.cv_q35f_append.restype = ctypes.c_bool
    return lib


def append_toks(lib, h, toks_arr, logits_ptr=None):
    nxt = ctypes.c_int(-1)
    ok = lib.cv_q35f_append(
        h,
        toks_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(toks_arr),
        None,
        0,
        None,
        None,
        None,
        ctypes.byref(nxt),
        logits_ptr,
    )
    if not ok:
        err = lib.cv_q35f_last_error()
        raise RuntimeError(f"cv_q35f_append failed: {err.decode() if err else 'unknown'}")
    return int(nxt.value)


def run_bench(lib, h):
    print("\n=== v0.6.76 fused4 EVB Benchmark (cap=4096) ===", flush=True)
    for plen in [64, 256, 512, 1024, 2048]:
        arr = np.array([100 + (i * 37) % 50000 for i in range(plen)], dtype=np.int32)
        lib.cv_q35f_reset(h)
        t0 = time.perf_counter()
        append_toks(lib, h, arr)
        cold_ms = (time.perf_counter() - t0) * 1000.0

        iters = 3 if plen >= 1024 else 5
        wms = []
        for _ in range(iters):
            lib.cv_q35f_reset(h)
            t0 = time.perf_counter()
            append_toks(lib, h, arr)
            wms.append((time.perf_counter() - t0) * 1000.0)
        wms.sort()
        p50 = wms[len(wms) // 2]
        print(
            f"  Prefill {plen:4d} toks | cold_TTFT={cold_ms:8.2f} ms | "
            f"warm_p50_TTFT={p50:8.2f} ms | {plen / (p50 / 1000.0):7.1f} tok/s",
            flush=True,
        )

    for label, plen in [("kv~64", 32), ("kv~512", 480), ("kv~2048", 2016)]:
        seed = np.array([200 + (i * 19) % 50000 for i in range(plen)], dtype=np.int32)
        one = np.array([42], dtype=np.int32)
        # Warmup
        lib.cv_q35f_reset(h)
        nxt = append_toks(lib, h, seed)
        for _ in range(4):
            one[0] = nxt
            nxt = append_toks(lib, h, one)
        # Timed 64 steps
        lib.cv_q35f_reset(h)
        nxt = append_toks(lib, h, seed)
        t0 = time.perf_counter()
        for _ in range(64):
            one[0] = nxt
            nxt = append_toks(lib, h, one)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ms_tok = dt_ms / 64.0
        print(
            f"  Decode [{label}, prompt={plen}, steps=64] {ms_tok:.2f} ms/tok -> {1000.0 / ms_tok:.2f} tok/s",
            flush=True,
        )


def run_ppl(lib, h, tok_file, vocab):
    toks = [int(x) for x in open(tok_file).read().split()]
    n_steps = len(toks) - 1
    logits = np.empty(vocab, dtype=np.float32)
    lptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    one = np.empty(1, dtype=np.int32)
    lib.cv_q35f_reset(h)

    t0 = time.perf_counter()
    nll_sum = 0.0
    for i in range(n_steps):
        one[0] = toks[i]
        append_toks(lib, h, one, lptr)
        tgt = toks[i + 1]
        lg64 = logits.astype(np.float64)
        m = float(np.max(lg64))
        log_z = m + math.log(float(np.sum(np.exp(lg64 - m))))
        nll_sum += log_z - float(lg64[tgt])
        if (i + 1) % 512 == 0:
            print(
                f"  [fused4 PPL {i+1}/{n_steps}] running_PPL={math.exp(nll_sum/(i+1)):.6f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
    mean_nll = nll_sum / n_steps
    ppl = math.exp(mean_nll)
    print(
        f"=== v0.6.76 fused4 Continuous Corpus Perplexity (PPL) ===\n"
        f"  tokens={len(toks)} (predicted_steps={n_steps}) | mean_NLL={mean_nll:.6f} | "
        f"PPL={ppl:.6f} | elapsed={(time.perf_counter()-t0)*1000.0:.2f} ms",
        flush=True,
    )


def run_batch(lib, h, in_tsv, out_tsv):
    items = []
    with open(in_tsv, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            iid, max_tok, ids_str = line.split("\t")
            items.append((iid, int(max_tok), [int(x) for x in ids_str.split()]))

    one = np.empty(1, dtype=np.int32)
    t0 = time.perf_counter()
    with open(out_tsv, "w", encoding="utf-8") as ofs:
        for idx, (iid, max_new, prompt_ids) in enumerate(items):
            lib.cv_q35f_reset(h)
            arr = np.array(prompt_ids, dtype=np.int32)
            tp0 = time.perf_counter()
            nxt = append_toks(lib, h, arr)
            ttft_ms = (time.perf_counter() - tp0) * 1000.0
            gen = []
            reason = "length"
            for step in range(max_new):
                if nxt in EOS_IDS:
                    reason = "stop"
                    break
                gen.append(nxt)
                if step + 1 >= max_new:
                    break
                one[0] = nxt
                nxt = append_toks(lib, h, one)
            ofs.write(f"{iid}\t{reason}\t{' '.join(str(x) for x in gen)}\n")
            ofs.flush()
            print(
                f"[fused4 {idx+1:2d}/{len(items)}] {iid:12s} prompt={len(prompt_ids):4d} "
                f"gen={len(gen):3d} reason={reason:6s} ttft={ttft_ms:.1f}ms",
                flush=True,
            )
    print(f"fused4 batch eval complete: {len(items)} items in {time.perf_counter()-t0:.2f} s -> {out_tsv}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bmodel", required=True)
    ap.add_argument("--capacity", type=int, default=4096)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--ppl-tokens", default="")
    ap.add_argument("--batch-in", default="")
    ap.add_argument("--batch-out", default="")
    args = ap.parse_args()

    lib = load_lib()
    t0 = time.perf_counter()
    h = lib.cv_q35f_open(args.bmodel.encode(), 0, 248044, args.capacity)
    load_ms = (time.perf_counter() - t0) * 1000.0
    if not h:
        err = lib.cv_q35f_last_error()
        raise RuntimeError(f"cv_q35f_open failed: {err.decode() if err else 'unknown'}")
    try:
        vocab = lib.cv_q35f_vocab_size(h)
        print(f"Loaded fused4 bmodel in {load_ms:.2f} ms ({load_ms/1000.0:.3f} s) | vocab={vocab} cap={args.capacity}", flush=True)
        if args.bench:
            run_bench(lib, h)
        if args.ppl_tokens:
            run_ppl(lib, h, args.ppl_tokens, vocab)
        if args.batch_in and args.batch_out:
            run_batch(lib, h, args.batch_in, args.batch_out)
    finally:
        lib.cv_q35f_close(h)


if __name__ == "__main__":
    main()
