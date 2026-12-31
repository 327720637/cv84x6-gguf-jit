#!/usr/bin/env python3
"""Encode capability_suite.json prompts into identical Qwen3.5 --no-think token IDs TSV
so BF16 GT, v0.6.76 fused4, and cv84x6-gguf-jit consume the exact same input token IDs.
"""
import argparse
import json
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_TOKENIZER_DIR = os.path.join(REPO_ROOT, "models", "qwen35-4b-bf16")


def format_qwen35_nothink(user_prompt: str) -> str:
    return (
        "<|im_start|>user\n"
        + user_prompt
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def main():
    ap = argparse.ArgumentParser(description="Encode capability_suite.json prompts into token-ID TSV")
    ap.add_argument(
        "--tokenizer-dir",
        default=os.environ.get("CV84X6_EVAL_TOKENIZER_DIR", DEFAULT_TOKENIZER_DIR),
        help="HuggingFace tokenizer directory (env: CV84X6_EVAL_TOKENIZER_DIR)",
    )
    ap.add_argument("--suite", default=os.path.join(SCRIPT_DIR, "capability_suite.json"))
    ap.add_argument("--out-tsv", default=os.path.join(SCRIPT_DIR, "capability_prompts.tsv"))
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    suite = json.load(open(args.suite, encoding="utf-8"))
    out_tsv = args.out_tsv
    max_len = 0
    with open(out_tsv, "w", encoding="utf-8") as f:
        for item in suite["items"]:
            text = format_qwen35_nothink(item["prompt"])
            ids = tok.encode(text, add_special_tokens=False)
            max_len = max(max_len, len(ids))
            f.write(f"{item['id']}\t{item['max_tokens']}\t{' '.join(str(x) for x in ids)}\n")
    print(f"Wrote {out_tsv} ({len(suite['items'])} items, max_prompt_len={max_len} tokens)")


if __name__ == "__main__":
    main()
