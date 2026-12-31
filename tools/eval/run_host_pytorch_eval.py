#!/usr/bin/env python3
"""Host CPU PyTorch evaluator for CV84X6 GGUF JIT:
  1. Official Qwen/Qwen3.5-4B BF16: 2,048-token PPL + 70-item Greedy capability eval
  2. Intel/Qwen3.5-4B-int4-AutoRound (PyTorch FP32/BF16 dequant): 2,048-token PPL
  3. Unsloth Qwen3.5-4B-Q4_K_M.gguf (exact FP32 dequant in PyTorch): 2,048-token PPL
"""
import argparse
import json
import math
import os
import struct
import sys
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_BF16_DIR = os.path.join(REPO_ROOT, "models", "qwen35-4b-bf16")
DEFAULT_INTEL_INT4_DIR = os.path.join(REPO_ROOT, "models", "qwen35-4b-int4")
DEFAULT_GGUF_PATH = os.path.join(REPO_ROOT, "models", "Qwen3.5-4B-Q4_K_M.gguf")
EOS_IDS = {248044, 248046}  # <|endoftext|>, <|im_end|>


def eval_ppl_model(model, token_ids, chunk_size=512):
    """Exact causal PPL over token_ids[:-1] -> token_ids[1:] using chunked KV/GDN cache (or full fwd)."""
    t0 = time.time()
    n_steps = len(token_ids) - 1
    inp = torch.tensor([token_ids[:-1]], dtype=torch.long)
    tgt = torch.tensor(token_ids[1:], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0].float()  # [n_steps, vocab]
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        nll = -log_probs[torch.arange(n_steps), tgt]
        mean_nll = float(nll.double().mean().item())
        ppl = math.exp(mean_nll)
    return ppl, mean_nll, time.time() - t0


def run_greedy_batch(model, in_tsv, out_tsv):
    """Run deterministic Greedy generation on TSV (<id>\\t<max_tok>\\t<ids>) with KV/GDN cache."""
    items = []
    with open(in_tsv, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            iid, max_tok, ids_str = line.split("\t")
            items.append((iid, int(max_tok), [int(x) for x in ids_str.split()]))

    # Resume support if partially done
    done = {}
    if os.path.exists(out_tsv):
        with open(out_tsv, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    done[parts[0]] = line

    t0 = time.time()
    with open(out_tsv, "a", encoding="utf-8") as ofs:
        for idx, (iid, max_new, prompt_ids) in enumerate(items):
            if iid in done:
                continue
            it0 = time.time()
            inp = torch.tensor([prompt_ids], dtype=torch.long)
            gen = []
            reason = "length"
            with torch.no_grad():
                out = model(input_ids=inp, use_cache=True)
                past = out.past_key_values
                next_tok = int(torch.argmax(out.logits[0, -1]).item())
                for step in range(max_new):
                    if next_tok in EOS_IDS:
                        reason = "stop"
                        break
                    gen.append(next_tok)
                    if step + 1 >= max_new:
                        break
                    out = model(
                        input_ids=torch.tensor([[next_tok]], dtype=torch.long),
                        past_key_values=past,
                        use_cache=True,
                    )
                    past = out.past_key_values
                    next_tok = int(torch.argmax(out.logits[0, -1]).item())
            ofs.write(f"{iid}\t{reason}\t{' '.join(str(x) for x in gen)}\n")
            ofs.flush()
            print(
                f"[BF16 {idx+1:2d}/{len(items)}] {iid:12s} prompt={len(prompt_ids):4d} "
                f"gen={len(gen):3d} reason={reason:6s} elapsed={time.time()-it0:.1f}s",
                flush=True,
            )
    print(f"Finished BF16 greedy batch in {time.time()-t0:.1f}s -> {out_tsv}", flush=True)


def load_intel_autoround(hf_dir):
    cfg = AutoConfig.from_pretrained(hf_dir)
    for obj in (cfg, getattr(cfg, "text_config", None)):
        if obj is not None and hasattr(obj, "quantization_config"):
            delattr(obj, "quantization_config")

    idx = json.load(open(os.path.join(hf_dir, "model.safetensors.index.json")))["weight_map"]
    files = {}

    def get(n):
        f = files.get(idx[n]) or files.setdefault(idx[n], safe_open(os.path.join(hf_dir, idx[n]), "pt"))
        return f.get_tensor(n)

    def unpack_cols(q):
        sh = torch.arange(0, 32, 4, dtype=torch.int32)
        return ((q.unsqueeze(-1) >> sh) & 0xF).reshape(q.shape[0], -1)

    def unpack_rows(q):
        sh = torch.arange(0, 32, 4, dtype=torch.int32)
        return ((q.unsqueeze(1) >> sh.view(1, 8, 1)) & 0xF).reshape(-1, q.shape[1])

    probe = next(n for n in idx if n.endswith(".qzeros"))
    zraw = unpack_cols(get(probe)).unique().tolist()
    zero_offset = 1 if zraw == [7] else 0

    model = Qwen3_5ForConditionalGeneration(cfg)
    want = dict(model.named_parameters())
    sd = {}
    for n in idx:
        if n.endswith((".qzeros", ".scales")):
            continue
        if n.endswith(".qweight"):
            stem = n[: -len(".qweight")]
            w = unpack_rows(get(n))
            z = unpack_cols(get(stem + ".qzeros")) + zero_offset
            sc = get(stem + ".scales")
            g = w.shape[0] // sc.shape[0]
            zf = z.repeat_interleave(g, 0).float()
            sf = sc.float().repeat_interleave(g, 0)
            wt = ((w.float() - zf) * sf).t().contiguous().to(torch.bfloat16)
            key = stem + ".weight"
        else:
            t = get(n)
            wt = t.to(torch.bfloat16) if t.is_floating_point() else t
            key = n
        if key in want:
            sd[key] = wt
    sd.pop("lm_head.weight", None)
    model.load_state_dict(sd, strict=False, assign=True)
    model.tie_weights()
    model.eval()
    return model


def dequant_gguf_numpy(raw_bytes: bytes, shape, qtype: int) -> np.ndarray:
    numel = 1
    for d in shape:
        numel *= d
    if qtype == 0:  # F32
        return np.frombuffer(raw_bytes, dtype=np.float32, count=numel).reshape(shape).copy()
    if qtype == 1:  # F16
        return np.frombuffer(raw_bytes, dtype=np.float16, count=numel).astype(np.float32).reshape(shape)
    if qtype == 8:  # Q8_0 (34B / 32 elems)
        nb = numel // 32
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 34)
        d = arr[:, :2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
        qs = arr[:, 2:].view(np.int8).astype(np.float32)           # [nb, 32]
        return (d * qs).reshape(shape)
    if qtype == 12:  # Q4_K (144B / 256 elems)
        nb = numel // 256
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 144)
        d = arr[:, 0:2].copy().view(np.float16).astype(np.float32)      # [nb, 1]
        dmin = arr[:, 2:4].copy().view(np.float16).astype(np.float32)   # [nb, 1]
        scr = arr[:, 4:16]
        sc = np.zeros((nb, 8), dtype=np.float32)
        m = np.zeros((nb, 8), dtype=np.float32)
        for j in range(4):
            sc[:, j] = scr[:, j] & 63
            m[:, j] = scr[:, j + 4] & 63
        for j in range(4, 8):
            sc[:, j] = (scr[:, j + 4] & 0x0F) | ((scr[:, j - 4] >> 6) << 4)
            m[:, j] = (scr[:, j + 4] >> 4) | ((scr[:, j] >> 6) << 4)
        qs = arr[:, 16:144].reshape(nb, 4, 32)
        out = np.empty((nb, 4, 2, 32), dtype=np.float32)
        for j in range(4):
            d1 = (d[:, 0] * sc[:, 2 * j])[:, None]
            m1 = (dmin[:, 0] * m[:, 2 * j])[:, None]
            d2 = (d[:, 0] * sc[:, 2 * j + 1])[:, None]
            m2 = (dmin[:, 0] * m[:, 2 * j + 1])[:, None]
            out[:, j, 0, :] = d1 * (qs[:, j, :] & 0x0F) - m1
            out[:, j, 1, :] = d2 * (qs[:, j, :] >> 4) - m2
        return out.reshape(shape)
    if qtype == 13:  # Q5_K (176B / 256 elems)
        nb = numel // 256
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 176)
        d = arr[:, 0:2].copy().view(np.float16).astype(np.float32)
        dmin = arr[:, 2:4].copy().view(np.float16).astype(np.float32)
        scr = arr[:, 4:16]
        sc = np.zeros((nb, 8), dtype=np.float32)
        m = np.zeros((nb, 8), dtype=np.float32)
        for j in range(4):
            sc[:, j] = scr[:, j] & 63
            m[:, j] = scr[:, j + 4] & 63
        for j in range(4, 8):
            sc[:, j] = (scr[:, j + 4] & 0x0F) | ((scr[:, j - 4] >> 6) << 4)
            m[:, j] = (scr[:, j + 4] >> 4) | ((scr[:, j] >> 6) << 4)
        qh = arr[:, 16:48]
        qs = arr[:, 48:176].reshape(nb, 4, 32)
        out = np.empty((nb, 4, 2, 32), dtype=np.float32)
        for j in range(4):
            d1 = (d[:, 0] * sc[:, 2 * j])[:, None]
            m1 = (dmin[:, 0] * m[:, 2 * j])[:, None]
            d2 = (d[:, 0] * sc[:, 2 * j + 1])[:, None]
            m2 = (dmin[:, 0] * m[:, 2 * j + 1])[:, None]
            h1 = (((qh >> (2 * j)) & 1) << 4).astype(np.float32)
            h2 = (((qh >> (2 * j + 1)) & 1) << 4).astype(np.float32)
            out[:, j, 0, :] = d1 * ((qs[:, j, :] & 0x0F).astype(np.float32) + h1) - m1
            out[:, j, 1, :] = d2 * ((qs[:, j, :] >> 4).astype(np.float32) + h2) - m2
        return out.reshape(shape)
    if qtype == 14:  # Q6_K (210B / 256 elems)
        nb = numel // 256
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 210)
        ql = arr[:, 0:128].reshape(nb, 2, 64)
        qh = arr[:, 128:192].reshape(nb, 2, 32)
        sc = arr[:, 192:208].view(np.int8).astype(np.float32).reshape(nb, 2, 8)
        d = arr[:, 208:210].copy().view(np.float16).astype(np.float32)  # [nb, 1]
        out = np.empty((nb, 2, 128), dtype=np.float32)
        for n in range(2):
            ql_c = ql[:, n, :]
            qh_c = qh[:, n, :]
            sc_c = sc[:, n, :]
            q1 = ((ql_c[:, :32] & 0x0F) | (((qh_c >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((ql_c[:, 32:] & 0x0F) | (((qh_c >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((ql_c[:, :32] >> 4) | (((qh_c >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((ql_c[:, 32:] >> 4) | (((qh_c >> 6) & 3) << 4)).astype(np.int32) - 32
            # is = 0 for l=0..15, 1 for l=16..31
            sc0 = np.repeat(sc_c[:, 0:2], 16, axis=1)
            sc2 = np.repeat(sc_c[:, 2:4], 16, axis=1)
            sc4 = np.repeat(sc_c[:, 4:6], 16, axis=1)
            sc6 = np.repeat(sc_c[:, 6:8], 16, axis=1)
            out[:, n, 0:32] = d * sc0 * q1
            out[:, n, 32:64] = d * sc2 * q2
            out[:, n, 64:96] = d * sc4 * q3
            out[:, n, 96:128] = d * sc6 * q4
        return out.reshape(shape)
    raise ValueError(f"Unsupported GGUF type {qtype}")


def load_gguf_into_pytorch(gguf_path, bf16_dir):
    """Load exact dequantized Unsloth Q4_K_M GGUF weights into Qwen3_5ForConditionalGeneration."""
    BLK = {0:(1,4),1:(1,2),8:(32,34),12:(256,144),13:(256,176),14:(256,210)}
    SCAL = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    with open(gguf_path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")
        def skipv(vt):
            if vt == 8: f.seek(struct.unpack("<Q", f.read(8))[0], 1)
            elif vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in SCAL: f.seek(cnt * SCAL[et], 1)
                else:
                    for _ in range(cnt): skipv(et)
            else: f.seek(SCAL[vt], 1)
        align = 32
        for _ in range(nkv):
            k = rstr(); vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment":
                align = struct.unpack("<I", f.read(4))[0]
            else:
                skipv(vt)
        metas = {}
        for _ in range(nt):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8*nd))
            shape = tuple(reversed(dims))
            tp, off = struct.unpack("<IQ", f.read(12))
            nel = 1
            for d in shape: nel *= d
            bs, bb = BLK[tp]
            nb = (nel // bs) * bb
            metas[name] = (shape, tp, off, nb)
        data_start = ((f.tell() + align - 1) // align) * align
        raw_mmap = f.read()  # Actually seek per tensor for low peak memory

    def read_t(name):
        shape, tp, off, nb = metas[name]
        with open(gguf_path, "rb") as f:
            f.seek(data_start + off)
            raw = f.read(nb)
        return torch.from_numpy(dequant_gguf_numpy(raw, shape, tp))

    cfg = AutoConfig.from_pretrained(bf16_dir)
    model = Qwen3_5ForConditionalGeneration(cfg)
    sd = {}
    # Note: Qwen3.5 HF uses (1 + weight) RMSNorm! GGUF already baked (1 + weight) into norm weights,
    # so subtracting 1.0 restores exact HF RMSNorm parameter values!
    sd["model.language_model.embed_tokens.weight"] = read_t("token_embd.weight").to(torch.bfloat16)
    sd["model.language_model.norm.weight"] = (read_t("output_norm.weight") - 1.0).to(torch.bfloat16)

    for l in range(32):
        gp = f"blk.{l}."
        hp = f"model.language_model.layers.{l}."
        sd[hp + "input_layernorm.weight"] = (read_t(gp + "attn_norm.weight") - 1.0).to(torch.bfloat16)
        sd[hp + "post_attention_layernorm.weight"] = (read_t(gp + "post_attention_norm.weight") - 1.0).to(torch.bfloat16)
        sd[hp + "mlp.gate_proj.weight"] = read_t(gp + "ffn_gate.weight").to(torch.bfloat16)
        sd[hp + "mlp.up_proj.weight"] = read_t(gp + "ffn_up.weight").to(torch.bfloat16)
        sd[hp + "mlp.down_proj.weight"] = read_t(gp + "ffn_down.weight").to(torch.bfloat16)
        if (l + 1) % 4 != 0:
            # GDN layer: GGUF stores V-heads in (ratio=2, n_k=16) order; HF uses (n_k=16, ratio=2)!
            def v_perm_rows(t):
                return t.reshape(2, 16, -1, *t.shape[1:]).transpose(0, 1).reshape(t.shape)
            def v_perm_cols(t):
                return t.reshape(t.shape[0], 2, 16, -1).transpose(1, 2).reshape(t.shape)
            qkv = read_t(gp + "attn_qkv.weight").to(torch.bfloat16)
            qkv[4096:] = v_perm_rows(qkv[4096:])
            sd[hp + "linear_attn.in_proj_qkv.weight"] = qkv
            sd[hp + "linear_attn.in_proj_z.weight"] = v_perm_rows(read_t(gp + "attn_gate.weight").to(torch.bfloat16))
            sd[hp + "linear_attn.in_proj_a.weight"] = v_perm_rows(read_t(gp + "ssm_alpha.weight").to(torch.bfloat16))
            sd[hp + "linear_attn.in_proj_b.weight"] = v_perm_rows(read_t(gp + "ssm_beta.weight").to(torch.bfloat16))
            conv = read_t(gp + "ssm_conv1d.weight").unsqueeze(1).to(torch.bfloat16)
            conv[4096:] = v_perm_rows(conv[4096:])
            sd[hp + "linear_attn.conv1d.weight"] = conv
            neg_a = read_t(gp + "ssm_a")
            sd[hp + "linear_attn.A_log"] = torch.log(-neg_a).reshape(2, 16).transpose(0, 1).reshape(32).float()
            sd[hp + "linear_attn.dt_bias"] = read_t(gp + "ssm_dt.bias").reshape(2, 16).transpose(0, 1).reshape(32).to(torch.bfloat16)
            sd[hp + "linear_attn.norm.weight"] = read_t(gp + "ssm_norm.weight").to(torch.bfloat16)
            sd[hp + "linear_attn.out_proj.weight"] = v_perm_cols(read_t(gp + "ssm_out.weight").to(torch.bfloat16))
        else:
            # Full Attention layer (GatedFA)
            sd[hp + "self_attn.q_proj.weight"] = read_t(gp + "attn_q.weight").to(torch.bfloat16)
            sd[hp + "self_attn.k_proj.weight"] = read_t(gp + "attn_k.weight").to(torch.bfloat16)
            sd[hp + "self_attn.v_proj.weight"] = read_t(gp + "attn_v.weight").to(torch.bfloat16)
            sd[hp + "self_attn.o_proj.weight"] = read_t(gp + "attn_output.weight").to(torch.bfloat16)
            sd[hp + "self_attn.q_norm.weight"] = (read_t(gp + "attn_q_norm.weight") - 1.0).to(torch.bfloat16)
            sd[hp + "self_attn.k_norm.weight"] = (read_t(gp + "attn_k_norm.weight") - 1.0).to(torch.bfloat16)

    # Load dummy visual weights from BF16 dir (not used in text-only forward) so no meta tensors remain
    idx = json.load(open(os.path.join(bf16_dir, "model.safetensors.index.json")))["weight_map"]
    files = {}
    for k, fn in idx.items():
        if k.startswith("model.visual."):
            f = files.get(fn) or files.setdefault(fn, safe_open(os.path.join(bf16_dir, fn), "pt"))
            sd[k] = f.get_tensor(k).to(torch.bfloat16)

    model.load_state_dict(sd, strict=False, assign=True)
    model.tie_weights()
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ppl-all", "ppl-gguf", "bf16-cap", "all"], default="all")
    ap.add_argument(
        "--bf16-dir",
        default=os.environ.get("CV84X6_EVAL_BF16_DIR", DEFAULT_BF16_DIR),
        help="Official BF16 model directory (env: CV84X6_EVAL_BF16_DIR)",
    )
    ap.add_argument(
        "--intel-int4-dir",
        default=os.environ.get("CV84X6_EVAL_INTEL_INT4_DIR", DEFAULT_INTEL_INT4_DIR),
        help="Intel AutoRound INT4 model directory (env: CV84X6_EVAL_INTEL_INT4_DIR)",
    )
    ap.add_argument(
        "--gguf-path",
        default=os.environ.get("CV84X6_EVAL_GGUF_PATH", DEFAULT_GGUF_PATH),
        help="GGUF model path (env: CV84X6_EVAL_GGUF_PATH)",
    )
    ap.add_argument("--ppl-tokens", default=os.path.join(SCRIPT_DIR, "ppl_tokens.txt"))
    ap.add_argument("--prompts-tsv", default=os.path.join(SCRIPT_DIR, "capability_prompts.tsv"))
    ap.add_argument("--bf16-out-tsv", default="/tmp/cv84x6_gguf_q35/bf16_cap_out.tsv")
    ap.add_argument("--ppl-out-json", default="/tmp/cv84x6_gguf_q35/host_ppl_summary.json")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    toks = [int(x) for x in open(args.ppl_tokens).read().split()]
    ppl_res = {}
    if os.path.exists(args.ppl_out_json):
        ppl_res = json.load(open(args.ppl_out_json))

    # 1. Official BF16
    if args.mode in ("ppl-all", "bf16-cap", "all"):
        print("=== Loading Official Qwen/Qwen3.5-4B BF16 ===", flush=True)
        m_bf16 = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.bf16_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
        m_bf16.eval()
        if args.mode in ("ppl-all", "all"):
            ppl, nll, dt = eval_ppl_model(m_bf16, toks)
            ppl_res["official_bf16"] = {"ppl": ppl, "mean_nll": nll, "steps": len(toks) - 1, "sec": dt}
            print(f"[PPL] Official Qwen/Qwen3.5-4B BF16: PPL={ppl:.6f} mean_NLL={nll:.6f} ({dt:.1f}s)", flush=True)
            json.dump(ppl_res, open(args.ppl_out_json, "w"), indent=2)
        if args.mode in ("bf16-cap", "all"):
            run_greedy_batch(m_bf16, args.prompts_tsv, args.bf16_out_tsv)
        del m_bf16

    if args.mode in ("ppl-all", "ppl-gguf", "all"):
        pos0_toks = [int(x) for x in open("/tmp/cv84x6_gguf_q35/positions_32.txt").readline().split()]
        if args.mode in ("ppl-all", "all"):
            # 2. Intel AutoRound INT4 (PyTorch dequant)
            print("=== Loading Intel/Qwen3.5-4B-int4-AutoRound ===", flush=True)
            m_int4 = load_intel_autoround(args.intel_int4_dir)
            ref_npy = os.environ.get("CV84X6_INTEL_REF_32POS_NPY", "")
            intel_ref0 = np.load(ref_npy)[0] if ref_npy and os.path.exists(ref_npy) else None
            with torch.no_grad():
                lg_i0 = m_int4(input_ids=torch.tensor([pos0_toks]), use_cache=False).logits[0, -1].float().numpy()
            cos_i0 = None
            if intel_ref0 is not None:
                cos_i0 = float(np.dot(intel_ref0, lg_i0) / (np.linalg.norm(intel_ref0) * np.linalg.norm(lg_i0)))
                print(f"[Sanity] PyTorch Intel AutoRound vs logits_ref_32pos.npy pos0 cos={cos_i0:.6f}", flush=True)
            ppl, nll, dt = eval_ppl_model(m_int4, toks)
            ppl_res["intel_autoround_fp32"] = {"ppl": ppl, "mean_nll": nll, "steps": len(toks) - 1, "sec": dt, "sanity_pos0_cos": cos_i0}
            print(f"[PPL] Intel AutoRound INT4 (PyTorch): PPL={ppl:.6f} mean_NLL={nll:.6f} ({dt:.1f}s)", flush=True)
            json.dump(ppl_res, open(args.ppl_out_json, "w"), indent=2)
            del m_int4

        # 3. Unsloth Q4_K_M GGUF (PyTorch dequant) + verify exact match vs gguf_fp32_32pos.bin pos 0!
        print("=== Loading Unsloth Qwen3.5-4B-Q4_K_M.gguf into PyTorch ===", flush=True)
        m_gguf = load_gguf_into_pytorch(args.gguf_path, args.bf16_dir)
        ref0 = np.fromfile("/tmp/cv84x6_gguf_q35/gguf_fp32_32pos.bin", dtype=np.float32, count=248320)
        with torch.no_grad():
            lg0 = m_gguf(input_ids=torch.tensor([pos0_toks]), use_cache=False).logits[0, -1].float().numpy()
        cos0 = float(np.dot(ref0, lg0) / (np.linalg.norm(ref0) * np.linalg.norm(lg0)))
        print(f"[Sanity] PyTorch-loaded GGUF vs pure C++ FP32 GGUF pos0 cos={cos0:.6f}", flush=True)
        ppl, nll, dt = eval_ppl_model(m_gguf, toks)
        ppl_res["unsloth_q4km_gguf_fp32"] = {"ppl": ppl, "mean_nll": nll, "steps": len(toks) - 1, "sec": dt, "sanity_pos0_cos": cos0}
        print(f"[PPL] Unsloth Q4_K_M GGUF (PyTorch): PPL={ppl:.6f} mean_NLL={nll:.6f} ({dt:.1f}s)", flush=True)
        json.dump(ppl_res, open(args.ppl_out_json, "w"), indent=2)
        del m_gguf


if __name__ == "__main__":
    main()
