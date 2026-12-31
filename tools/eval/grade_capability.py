#!/usr/bin/env python3
"""Objective auto-grader for CV84X6 Qwen3.5-4B 70-item capability suite.
Grades Math (numeric), MCQ (A/B/C/D), Python Code (sandboxed subprocess assert execution),
and Long-Context NIAH (2K/4K exact 6-digit passkey), plus per-item exact agreement vs Official BF16.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_TOKENIZER_DIR = os.path.join(REPO_ROOT, "models", "qwen35-4b-bf16")


def strip_think(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def grade_math(text: str, expected: float):
    t = strip_think(text)
    m = re.search(r"FINAL_ANSWER\s*[:：]\s*\$?([+-]?\d+(?:,\d{3})*(?:\.\d+)?)", t, re.IGNORECASE)
    if m:
        val_str = m.group(1).replace(",", "")
    else:
        nums = re.findall(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?", t)
        if not nums:
            return False, None
        val_str = nums[-1].replace(",", "")
    try:
        val = float(val_str)
    except ValueError:
        return False, val_str
    ok = abs(val - float(expected)) <= 1e-3 * max(1.0, abs(float(expected)))
    return ok, val


def grade_mcq(text: str, expected: str):
    t = strip_think(text)
    m = re.search(r"ANSWER\s*[:：]\s*([A-D])\b", t, re.IGNORECASE)
    if m:
        pred = m.group(1).upper()
    else:
        m2 = re.search(r"\b([A-D])\b", t)
        pred = m2.group(1).upper() if m2 else None
    return (pred == expected.upper()), pred


def extract_python_code(text: str) -> str:
    t = strip_think(text)
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", t, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    # Fallback: find first 'def '
    idx = t.find("def ")
    return t[idx:] if idx >= 0 else t


def grade_code(text: str, tests: str):
    code = extract_python_code(text)
    script = code + "\n\n" + tests + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tf_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, tf_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5,
            text=True,
        )
        ok = (proc.returncode == 0)
        detail = "PASS" if ok else (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"rc={proc.returncode}")
        return ok, detail
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        try:
            os.unlink(tf_path)
        except OSError:
            pass


def grade_niah(text: str, expected: str):
    t = strip_think(text)
    m = re.search(r"PASSKEY\s*[:：]\s*(\d{6})", t, re.IGNORECASE)
    if m:
        pred = m.group(1)
    else:
        m2 = re.search(r"\b(\d{6})\b", t)
        pred = m2.group(1) if m2 else None
    return (pred == expected), pred


def load_tsv(path: str, tok):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            iid = parts[0]
            reason = parts[1] if len(parts) > 1 else ""
            ids = [int(x) for x in parts[2].split()] if len(parts) > 2 and parts[2].strip() else []
            text = tok.decode(ids, skip_special_tokens=True)
            out[iid] = {"reason": reason, "token_ids": ids, "text": text}
    return out


def eval_engine(suite, preds):
    results = {}
    by_cat = {}
    for item in suite["items"]:
        iid = item["id"]
        cat = item["category"]
        if cat == "niah":
            subcat = f"niah_{item['tier']}"
        else:
            subcat = cat
        rec = preds.get(iid, {"text": "", "token_ids": [], "reason": "missing"})
        txt = rec["text"]
        if cat == "math":
            ok, pred = grade_math(txt, item["expected"])
        elif cat == "mcq":
            ok, pred = grade_mcq(txt, item["expected"])
        elif cat == "code":
            ok, pred = grade_code(txt, item["tests"])
        elif cat == "niah":
            ok, pred = grade_niah(txt, item["expected"])
        else:
            raise ValueError(cat)
        results[iid] = {
            "category": cat,
            "subcat": subcat,
            "ok": ok,
            "pred": pred,
            "token_ids": rec["token_ids"],
            "text": txt,
        }
        for key in {cat, subcat, "overall"}:
            if key not in by_cat:
                by_cat[key] = [0, 0]
            by_cat[key][0] += int(ok)
            by_cat[key][1] += 1
    return results, by_cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default=os.path.join(SCRIPT_DIR, "capability_suite.json"))
    ap.add_argument(
        "--tokenizer-dir",
        default=os.environ.get("CV84X6_EVAL_TOKENIZER_DIR", DEFAULT_TOKENIZER_DIR),
        help="HuggingFace tokenizer directory (env: CV84X6_EVAL_TOKENIZER_DIR)",
    )
    ap.add_argument("--bf16", required=True, help="Official BF16 output TSV")
    ap.add_argument("--fused4", required=True, help="v0.6.76 fused4 EVB output TSV")
    ap.add_argument("--gguf-jit", required=True, help="cv84x6-gguf-jit EVB output TSV")
    ap.add_argument("--out-json", default="/tmp/cv84x6_gguf_q35/capability_eval_summary.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    suite = json.load(open(args.suite, encoding="utf-8"))

    engines = {
        "bf16": load_tsv(args.bf16, tok),
        "fused4": load_tsv(args.fused4, tok),
        "gguf_jit": load_tsv(args.gguf_jit, tok),
    }

    graded = {}
    summaries = {}
    for name, preds in engines.items():
        graded[name], summaries[name] = eval_engine(suite, preds)

    # Compute per-item agreement vs BF16 (both pass/fail agreement and exact extracted-answer agreement)
    agreement = {}
    for name in ("fused4", "gguf_jit"):
        same_ok = 0
        same_pred = 0
        same_toks = 0
        n = len(suite["items"])
        diffs = []
        for item in suite["items"]:
            iid = item["id"]
            b = graded["bf16"][iid]
            t = graded[name][iid]
            if b["ok"] == t["ok"]:
                same_ok += 1
            if item["category"] == "code":
                sp = (b["ok"] == t["ok"])
            else:
                sp = (b["pred"] == t["pred"])
            if sp:
                same_pred += 1
            if b["token_ids"] == t["token_ids"]:
                same_toks += 1
            if not sp or b["ok"] != t["ok"]:
                diffs.append({
                    "id": iid,
                    "bf16_ok": b["ok"], "bf16_pred": b["pred"],
                    f"{name}_ok": t["ok"], f"{name}_pred": t["pred"],
                })
        agreement[name] = {
            "pass_fail_agree": f"{same_ok}/{n}",
            "pass_fail_agree_pct": round(100.0 * same_ok / n, 2),
            "answer_agree": f"{same_pred}/{n}",
            "answer_agree_pct": round(100.0 * same_pred / n, 2),
            "exact_token_agree": f"{same_toks}/{n}",
            "exact_token_agree_pct": round(100.0 * same_toks / n, 2),
            "diffs": diffs,
        }

    print("=== Objective Downstream Capability Evaluation (70 Items, Greedy temp=0) ===")
    cats = ["math", "mcq", "code", "niah_2K", "niah_4K", "niah", "overall"]
    header = f"{'Category':12s} | {'Official BF16':16s} | {'v0.6.76 fused4':16s} | {'cv84x6-gguf-jit':16s}"
    print(header)
    print("-" * len(header))
    for c in cats:
        row = f"{c:12s}"
        for name in ("bf16", "fused4", "gguf_jit"):
            p, tot = summaries[name].get(c, [0, 0])
            pct = 100.0 * p / tot if tot else 0.0
            row += f" | {p:2d}/{tot:<2d} ({pct:5.1f}%)  "
        print(row)

    print("\n=== Agreement vs Official Qwen/Qwen3.5-4B BF16 ===")
    for name in ("fused4", "gguf_jit"):
        ag = agreement[name]
        print(f"  {name:10s}: answer_agree={ag['answer_agree']} ({ag['answer_agree_pct']:.1f}%), "
              f"pass_fail_agree={ag['pass_fail_agree']} ({ag['pass_fail_agree_pct']:.1f}%), "
              f"exact_tokens={ag['exact_token_agree']} ({ag['exact_token_agree_pct']:.1f}%)")

    out = {"summaries": summaries, "agreement_vs_bf16": agreement}
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nSaved full summary to {args.out_json}")


if __name__ == "__main__":
    main()
