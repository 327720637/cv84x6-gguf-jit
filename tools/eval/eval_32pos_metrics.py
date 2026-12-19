#!/usr/bin/env python3
"""Compute Dimension 1 (each engine vs own FP32 source) and Dimension 2 (all anchored on official BF16 GT)
full-vocab (248,320) 32-position logit accuracy metrics for Qwen3.5-4B.
"""
import argparse
import json
import os
import numpy as np


def load_logits(path: str, n_pos: int, vocab: int) -> np.ndarray:
    if path.endswith(".npy"):
        arr = np.load(path).astype(np.float64)
    else:
        arr = np.fromfile(path, dtype=np.float32).reshape(n_pos, vocab).astype(np.float64)
    assert arr.shape == (n_pos, vocab), f"{path}: expected {(n_pos, vocab)}, got {arr.shape}"
    return arr


def log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=-1, keepdims=True))


def compare_pair(ref: np.ndarray, test: np.ndarray) -> dict:
    n_pos = ref.shape[0]
    nan_cnt = int(np.isnan(test).sum())
    inf_cnt = int(np.isinf(test).sum())

    cos_list = []
    kl_list = []
    top1_hits = 0
    top5_overlaps = []
    for i in range(n_pos):
        r = ref[i]
        t = test[i]
        cos = float(np.dot(r, t) / (np.linalg.norm(r) * np.linalg.norm(t) + 1e-30))
        cos_list.append(cos)

        lpr = log_softmax(r)
        lpt = log_softmax(t)
        pr = np.exp(lpr)
        kl = float(np.sum(pr * (lpr - lpt)))
        kl_list.append(max(0.0, kl))

        r_top5 = np.argpartition(-r, 5)[:5]
        t_top5 = np.argpartition(-t, 5)[:5]
        r_top1 = int(r_top5[np.argmax(r[r_top5])])
        t_top1 = int(t_top5[np.argmax(t[t_top5])])
        if r_top1 == t_top1:
            top1_hits += 1
        top5_overlaps.append(len(set(r_top5.tolist()) & set(t_top5.tolist())) / 5.0)

    kl_mean = float(np.mean(kl_list))
    return {
        "n_pos": n_pos,
        "cos_mean": float(np.mean(cos_list)),
        "cos_min": float(np.min(cos_list)),
        "kl_mean": kl_mean,
        "kl_max": float(np.max(kl_list)),
        "ppl_ratio": float(np.exp(kl_mean)),
        "top1_hits": top1_hits,
        "top1_pct": 100.0 * top1_hits / n_pos,
        "top5_overlap_pct": 100.0 * float(np.mean(top5_overlaps)),
        "nan": nan_cnt,
        "inf": inf_cnt,
    }


def fmt_row(name: str, m: dict) -> str:
    return (
        f"{name:44s} | cos={m['cos_mean']:.6f} (min {m['cos_min']:.6f}) | "
        f"KL={m['kl_mean']:.6f} (max {m['kl_max']:.6f}) | PPLx={m['ppl_ratio']:.5f} | "
        f"Top1={m['top1_hits']:2d}/{m['n_pos']} ({m['top1_pct']:5.1f}%) | "
        f"Top5={m['top5_overlap_pct']:5.1f}% | NaN/Inf={m['nan']}/{m['inf']}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-gt", default="/tmp/cv84x6_gguf_q35/bf16_gt_32pos.npy")
    ap.add_argument("--intel-fp32", default="/mnt/sda3/cv84x6_work_lossless_2a/pytorch_ref/qwen3.5-4b-128k/logits_ref_32pos.npy")
    ap.add_argument("--fused4-npu", default="/mnt/sda3/cv84x6_work_lossless_2a/results/qwen3.5-4b-128k/logits_dev_32pos.npy")
    ap.add_argument("--gguf-fp32", default="/tmp/cv84x6_gguf_q35/gguf_fp32_32pos.bin")
    ap.add_argument("--gguf-jit-base", default="/tmp/cv84x6_gguf_q35/npu_32pos.bin")
    ap.add_argument("--gguf-jit-opt", default="/tmp/cv84x6_gguf_q35/npu_opt_32pos.bin")
    ap.add_argument("--out-json", default="/tmp/cv84x6_gguf_q35/eval_32pos_summary.json")
    args = ap.parse_args()

    n_pos, vocab = 32, 248320
    bf16 = load_logits(args.bf16_gt, n_pos, vocab)
    intel_fp32 = load_logits(args.intel_fp32, n_pos, vocab)
    fused4 = load_logits(args.fused4_npu, n_pos, vocab)
    gguf_fp32 = load_logits(args.gguf_fp32, n_pos, vocab)
    jit_base = load_logits(args.gguf_jit_base, n_pos, vocab) if os.path.exists(args.gguf_jit_base) else None
    jit_opt = load_logits(args.gguf_jit_opt, n_pos, vocab) if os.path.exists(args.gguf_jit_opt) else None

    res = {"dim1": {}, "dim2": {}}

    print("=== DIMENSION 1: Each NPU Engine vs Its Own Upstream FP32 Source (32 pos, 248,320 vocab) ===")
    res["dim1"]["fused4_vs_intel_fp32"] = compare_pair(intel_fp32, fused4)
    print(fmt_row("v0.6.76 fused4 vs Intel AutoRound FP32", res["dim1"]["fused4_vs_intel_fp32"]))
    if jit_base is not None:
        res["dim1"]["gguf_jit_base_vs_gguf_fp32"] = compare_pair(gguf_fp32, jit_base)
        print(fmt_row("gguf-jit (baseline) vs Unsloth Q4_K_M FP32", res["dim1"]["gguf_jit_base_vs_gguf_fp32"]))
    if jit_opt is not None:
        res["dim1"]["gguf_jit_opt_vs_gguf_fp32"] = compare_pair(gguf_fp32, jit_opt)
        print(fmt_row("gguf-jit (optimized) vs Unsloth Q4_K_M FP32", res["dim1"]["gguf_jit_opt_vs_gguf_fp32"]))

    print("\n=== DIMENSION 2: Cross-Source Comparison Anchored on Official Qwen/Qwen3.5-4B BF16 GT ===")
    res["dim2"]["intel_fp32_vs_bf16"] = compare_pair(bf16, intel_fp32)
    print(fmt_row("Intel AutoRound INT4 (PyTorch FP32) vs BF16", res["dim2"]["intel_fp32_vs_bf16"]))
    res["dim2"]["fused4_npu_vs_bf16"] = compare_pair(bf16, fused4)
    print(fmt_row("v0.6.76 fused4 (EVB NPU) vs BF16", res["dim2"]["fused4_npu_vs_bf16"]))
    res["dim2"]["gguf_fp32_vs_bf16"] = compare_pair(bf16, gguf_fp32)
    print(fmt_row("Unsloth Q4_K_M GGUF (FP32) vs BF16", res["dim2"]["gguf_fp32_vs_bf16"]))
    if jit_base is not None:
        res["dim2"]["gguf_jit_base_vs_bf16"] = compare_pair(bf16, jit_base)
        print(fmt_row("gguf-jit (baseline NPU) vs BF16", res["dim2"]["gguf_jit_base_vs_bf16"]))
    if jit_opt is not None:
        res["dim2"]["gguf_jit_opt_vs_bf16"] = compare_pair(bf16, jit_opt)
        print(fmt_row("gguf-jit (optimized NPU) vs BF16", res["dim2"]["gguf_jit_opt_vs_bf16"]))

    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved JSON summary to {args.out_json}")


if __name__ == "__main__":
    main()
