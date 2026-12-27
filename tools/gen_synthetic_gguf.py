#!/usr/bin/env python3
"""Generate tiny valid GGUF v3 synthetic models (pure Python stdlib, zero deps).

Used by G4 CI regression (tools/run_llama_e2e_ci.sh) to exercise unmodified
upstream llama.cpp + libggml-cv84x6.so across generic architecture topologies
without downloading external weights or requiring hardware.
"""

from __future__ import annotations

import argparse
import os
import random
import struct
import sys
from typing import Any, List, Sequence, Tuple

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30


class DetRng:
    """Deterministic PRNG (fast C-backed stdlib Mersenne Twister, zero external deps)."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def next_u32(self) -> int:
        return self._rng.getrandbits(32)

    def next_bytes(self, n: int) -> bytes:
        return self._rng.randbytes(n)


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(key: str, vtype: int, val: Any) -> bytes:
    buf = bytearray(_pack_string(key))
    buf += struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_UINT32:
        buf += struct.pack("<I", int(val))
    elif vtype == GGUF_TYPE_INT32:
        buf += struct.pack("<i", int(val))
    elif vtype == GGUF_TYPE_FLOAT32:
        buf += struct.pack("<f", float(val))
    elif vtype == GGUF_TYPE_BOOL:
        buf += struct.pack("<B", 1 if val else 0)
    elif vtype == GGUF_TYPE_STRING:
        buf += _pack_string(str(val))
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, elems = val
        buf += struct.pack("<IQ", elem_type, len(elems))
        if elem_type == GGUF_TYPE_STRING:
            for e in elems:
                buf += _pack_string(str(e))
        elif elem_type == GGUF_TYPE_INT32:
            buf += struct.pack(f"<{len(elems)}i", *elems)
        elif elem_type == GGUF_TYPE_UINT32:
            buf += struct.pack(f"<{len(elems)}I", *elems)
        elif elem_type == GGUF_TYPE_FLOAT32:
            buf += struct.pack(f"<{len(elems)}f", *elems)
        else:
            raise ValueError(f"Unsupported array elem_type {elem_type}")
    else:
        raise ValueError(f"Unsupported kv type {vtype}")
    return bytes(buf)


def _align_up(n: int, align: int = GGUF_ALIGN) -> int:
    return (n + align - 1) // align * align


def make_f32_const(numel: int, val: float) -> bytes:
    return struct.pack("<f", val) * numel


def make_f32_rand(rng: DetRng, numel: int, scale: float = 0.05) -> bytes:
    vals = [((rng.next_u32() / 4294967295.0) * 2.0 - 1.0) * scale for _ in range(numel)]
    return struct.pack(f"<{numel}f", *vals)


def _repeat_blocks(unit: bytes, n_blocks: int, unit_blocks: int) -> bytes:
    full, rem = divmod(n_blocks, unit_blocks)
    blk_sz = len(unit) // unit_blocks
    if full == 0:
        return unit[: rem * blk_sz]
    return unit * full + (unit[: rem * blk_sz] if rem else b"")


def make_q4_0_rand(rng: DetRng, numel: int) -> bytes:
    assert numel % 32 == 0
    n_blocks = numel // 32
    # FP16 scale = 0.03125 (0x2800) so weights stay well-conditioned in [-0.25, +0.22]
    d_f16 = struct.pack("<H", 0x2800)
    gen_blocks = min(n_blocks, 4096)
    raw = rng.next_bytes(gen_blocks * 16)
    out = bytearray(gen_blocks * 18)
    for b in range(gen_blocks):
        off = b * 18
        out[off : off + 2] = d_f16
        out[off + 2 : off + 18] = raw[b * 16 : (b + 1) * 16]
    return bytes(out) if gen_blocks == n_blocks else _repeat_blocks(bytes(out), n_blocks, gen_blocks)


def make_q8_0_rand(rng: DetRng, numel: int) -> bytes:
    assert numel % 32 == 0
    n_blocks = numel // 32
    # FP16 scale = 0.00390625 (0x1C00)
    d_f16 = struct.pack("<H", 0x1C00)
    gen_blocks = min(n_blocks, 4096)
    raw = rng.next_bytes(gen_blocks * 32)
    out = bytearray(gen_blocks * 34)
    for b in range(gen_blocks):
        off = b * 34
        out[off : off + 2] = d_f16
        out[off + 2 : off + 34] = raw[b * 32 : (b + 1) * 32]
    return bytes(out) if gen_blocks == n_blocks else _repeat_blocks(bytes(out), n_blocks, gen_blocks)


def make_q2_k_rand(rng: DetRng, numel: int) -> bytes:
    assert numel % 256 == 0
    n_blocks = numel // 256
    # Q2_K block layout (84 bytes): scales[16], qs[64], d(f16), dmin(f16)
    out = bytearray(n_blocks * 84)
    d_f16 = struct.pack("<H", 0x2400)
    dmin_f16 = struct.pack("<H", 0x2000)
    for b in range(n_blocks):
        off = b * 84
        out[off : off + 16] = b"\x11" * 16
        out[off + 16 : off + 80] = rng.next_bytes(64)
        out[off + 80 : off + 82] = d_f16
        out[off + 82 : off + 84] = dmin_f16
    return bytes(out)


def make_q5_k_rand(rng: DetRng, numel: int) -> bytes:
    assert numel % 256 == 0
    n_blocks = numel // 256
    # Q5_K block layout (176 bytes): d(f16), dmin(f16), scales[12], qh[32], qs[128].
    # Pack sc[0..7]=2, m[0..7]=32 with d=dmin=0.0078125 (0x2000) -> zero-centered [-0.25, +0.23].
    d_f16 = struct.pack("<H", 0x2000)
    dmin_f16 = struct.pack("<H", 0x2000)
    # scales[0..3]: low 6b = sc[0..3]=2, high 2b = sc[4..7]>>4 = 0 -> 0x02
    # scales[4..7]: low 6b = m[0..3]=32, high 2b = m[4..7]>>4 = 2 -> (2<<6)|32 = 0xA0
    # scales[8..11]: low 4b = sc[4..7]&0xF = 2, high 4b = m[4..7]&0xF = 0 -> 0x02
    scales = bytes([0x02, 0x02, 0x02, 0x02, 0xA0, 0xA0, 0xA0, 0xA0, 0x02, 0x02, 0x02, 0x02])
    out = bytearray(n_blocks * 176)
    for b in range(n_blocks):
        off = b * 176
        out[off : off + 2] = d_f16
        out[off + 2 : off + 4] = dmin_f16
        out[off + 4 : off + 16] = scales
        out[off + 16 : off + 48] = rng.next_bytes(32)
        out[off + 48 : off + 176] = rng.next_bytes(128)
    return bytes(out)


def make_q6_k_rand(rng: DetRng, numel: int) -> bytes:
    assert numel % 256 == 0
    n_blocks = numel // 256
    # Q6_K block layout (210 bytes): ql[128], qh[64], scales[16](i8), d(f16).
    # d=0.00390625 (0x1C00), sc=2 -> values in [-0.25, +0.24].
    scales = b"\x02" * 16
    d_f16 = struct.pack("<H", 0x1C00)
    out = bytearray(n_blocks * 210)
    for b in range(n_blocks):
        off = b * 210
        out[off : off + 128] = rng.next_bytes(128)
        out[off + 128 : off + 192] = rng.next_bytes(64)
        out[off + 192 : off + 208] = scales
        out[off + 208 : off + 210] = d_f16
    return bytes(out)


def make_weight_tensor(rng: DetRng, dims: Sequence[int], gtype: int) -> bytes:
    numel = 1
    for d in dims:
        numel *= d
    if gtype == GGML_TYPE_F32:
        return make_f32_rand(rng, numel, 0.05)
    if gtype == GGML_TYPE_Q4_0:
        return make_q4_0_rand(rng, numel)
    if gtype == GGML_TYPE_Q8_0:
        return make_q8_0_rand(rng, numel)
    if gtype == GGML_TYPE_Q2_K:
        return make_q2_k_rand(rng, numel)
    if gtype == GGML_TYPE_Q5_K:
        return make_q5_k_rand(rng, numel)
    if gtype == GGML_TYPE_Q6_K:
        return make_q6_k_rand(rng, numel)
    raise ValueError(f"Unsupported tensor type {gtype}")


class GgufWriter:
    def __init__(self) -> None:
        self.kvs: List[Tuple[str, int, Any]] = []
        self.tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = []

    def add_u32(self, k: str, v: int) -> None:
        self.kvs.append((k, GGUF_TYPE_UINT32, v))

    def add_i32(self, k: str, v: int) -> None:
        self.kvs.append((k, GGUF_TYPE_INT32, v))

    def add_f32(self, k: str, v: float) -> None:
        self.kvs.append((k, GGUF_TYPE_FLOAT32, v))

    def add_bool(self, k: str, v: bool) -> None:
        self.kvs.append((k, GGUF_TYPE_BOOL, v))

    def add_str(self, k: str, v: str) -> None:
        self.kvs.append((k, GGUF_TYPE_STRING, v))

    def add_array(self, k: str, elem_type: int, vals: Sequence[Any]) -> None:
        self.kvs.append((k, GGUF_TYPE_ARRAY, (elem_type, list(vals))))

    def add_tensor(self, name: str, dims: Sequence[int], gtype: int, data: bytes) -> None:
        self.tensors.append((name, tuple(int(d) for d in dims), gtype, data))

    def add_minimal_tokenizer(self, vocab_size: int) -> None:
        tokens: List[str] = ["<bos>", "<eos>", "<unk>", "<pad>"]
        # Cover printable ASCII single chars so any prompt tokenizes cleanly
        for ch in range(32, 127):
            c = chr(ch)
            tokens.append("\u0120" if c == " " else c)
        # Pad remaining vocabulary slots with unique synthetic tokens
        idx = 0
        while len(tokens) < vocab_size:
            tokens.append(f"tok_{idx}")
            idx += 1
        tokens = tokens[:vocab_size]
        token_types = [3, 3, 2, 3] + [1] * (vocab_size - 4)

        self.add_str("tokenizer.ggml.model", "gpt2")
        self.add_str("tokenizer.ggml.pre", "default")
        self.add_array("tokenizer.ggml.tokens", GGUF_TYPE_STRING, tokens)
        self.add_array("tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types)
        self.add_array("tokenizer.ggml.merges", GGUF_TYPE_STRING, [])
        self.add_u32("tokenizer.ggml.bos_token_id", 0)
        self.add_u32("tokenizer.ggml.eos_token_id", 1)
        self.add_u32("tokenizer.ggml.unknown_token_id", 2)
        self.add_u32("tokenizer.ggml.padding_token_id", 3)
        self.add_bool("tokenizer.ggml.add_bos_token", True)

    def write(self, path: str) -> int:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        header = bytearray()
        header += GGUF_MAGIC
        header += struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kvs))
        for k, vt, val in self.kvs:
            header += _pack_kv(k, vt, val)

        offset = 0
        tensor_infos = bytearray()
        for name, dims, gtype, data in self.tensors:
            tensor_infos += _pack_string(name)
            tensor_infos += struct.pack("<I", len(dims))
            for d in dims:
                tensor_infos += struct.pack("<Q", d)
            tensor_infos += struct.pack("<IQ", gtype, offset)
            offset = _align_up(offset + len(data))

        pre_data = bytes(header) + bytes(tensor_infos)
        data_start = _align_up(len(pre_data))
        pad_hdr = b"\x00" * (data_start - len(pre_data))

        with open(path, "wb") as f:
            f.write(pre_data)
            f.write(pad_hdr)
            cur = 0
            for _, _, _, data in self.tensors:
                f.write(data)
                cur += len(data)
                nxt = _align_up(cur)
                if nxt > cur:
                    f.write(b"\x00" * (nxt - cur))
                    cur = nxt
        return data_start + offset


def build_dense_gqa(path: str, seed: int = 101, wtype: int = GGML_TYPE_Q4_0,
                    pooling_type: int = 0) -> int:
    """Generic Dense GQA + QK-Norm + SwiGLU (or Embedding Pooling when pooling_type > 0)."""
    rng = DetRng(seed)
    arch = "qwen3"
    n_layers = 2
    n_embd = 256
    n_ff = 512
    n_head = 4
    n_head_kv = 4
    head_dim = 64
    vocab = 512

    w = GgufWriter()
    w.add_str("general.architecture", arch)
    w.add_str("general.name", "synthetic-embedding-pool" if pooling_type else "synthetic-dense-gqa")
    w.add_u32(f"{arch}.context_length", 256)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.block_count", n_layers)
    w.add_u32(f"{arch}.feed_forward_length", n_ff)
    w.add_u32(f"{arch}.attention.head_count", n_head)
    w.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
    w.add_u32(f"{arch}.attention.key_length", head_dim)
    w.add_u32(f"{arch}.attention.value_length", head_dim)
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_f32(f"{arch}.rope.freq_base", 10000.0)
    if pooling_type > 0:
        w.add_u32(f"{arch}.pooling_type", pooling_type)
    w.add_minimal_tokenizer(vocab)

    w.add_tensor("token_embd.weight", (n_embd, vocab), GGML_TYPE_Q8_0, make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q8_0))
    w.add_tensor("output_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
    w.add_tensor("output.weight", (n_embd, vocab), wtype, make_weight_tensor(rng, (n_embd, vocab), wtype))

    for i in range(n_layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "attn_q.weight", (n_embd, n_head * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head * head_dim), wtype))
        w.add_tensor(p + "attn_k.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_v.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_output.weight", (n_head * head_dim, n_embd), wtype, make_weight_tensor(rng, (n_head * head_dim, n_embd), wtype))
        w.add_tensor(p + "attn_q_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
        w.add_tensor(p + "attn_k_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
        w.add_tensor(p + "ffn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "ffn_gate.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_up.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_down.weight", (n_ff, n_embd), wtype, make_weight_tensor(rng, (n_ff, n_embd), wtype))
    return w.write(path)


def build_hybrid_gdn_fa(path: str, seed: int = 202, *, alpha_type: int = GGML_TYPE_F32,
                        beta_type: int = GGML_TYPE_F32, wide: bool = False) -> int:
    """Generic Hybrid Linear-Recurrent (GDN) + Full-Attention topology with non-16-aligned vocab."""
    rng = DetRng(seed)
    arch = "qwen35"
    n_layers = 4
    full_interval = 4
    n_embd = 256
    n_ff = 512
    n_head = 16 if wide else 4
    n_head_kv = 4
    head_dim = 256 if wide else 128
    rotary_dim = 64
    ssm_d_conv = 4
    ssm_d_state = 128
    ssm_n_group = 16 if wide else 4
    ssm_dt_rank = 32 if wide else 8
    ssm_d_inner = ssm_dt_rank * ssm_d_state
    key_dim = ssm_n_group * ssm_d_state
    conv_dim = 2 * key_dim + ssm_d_inner
    vocab = 523  # Intentionally non-16-aligned vocab tail (523 % 16 == 11)
    wtype = GGML_TYPE_Q4_0

    w = GgufWriter()
    w.add_str("general.architecture", arch)
    w.add_str("general.name", "synthetic-hybrid-gdn-fa")
    w.add_u32(f"{arch}.context_length", 256)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.block_count", n_layers)
    w.add_u32(f"{arch}.feed_forward_length", n_ff)
    w.add_u32(f"{arch}.attention.head_count", n_head)
    w.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
    w.add_u32(f"{arch}.attention.key_length", head_dim)
    w.add_u32(f"{arch}.attention.value_length", head_dim)
    w.add_u32(f"{arch}.rope.dimension_count", rotary_dim)
    w.add_array(f"{arch}.rope.dimension_sections", GGUF_TYPE_INT32, [11, 11, 10, 0])
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_f32(f"{arch}.rope.freq_base", 10000000.0 if wide else 10000.0)
    w.add_u32(f"{arch}.full_attention_interval", full_interval)
    w.add_u32(f"{arch}.ssm.conv_kernel", ssm_d_conv)
    w.add_u32(f"{arch}.ssm.inner_size", ssm_d_inner)
    w.add_u32(f"{arch}.ssm.state_size", ssm_d_state)
    w.add_u32(f"{arch}.ssm.time_step_rank", ssm_dt_rank)
    w.add_u32(f"{arch}.ssm.group_count", ssm_n_group)
    w.add_minimal_tokenizer(vocab)

    w.add_tensor("token_embd.weight", (n_embd, vocab), GGML_TYPE_Q8_0, make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q8_0))
    w.add_tensor("output_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
    w.add_tensor("output.weight", (n_embd, vocab), GGML_TYPE_Q8_0, make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q8_0))

    for i in range(n_layers):
        p = f"blk.{i}."
        is_full = ((i + 1) % full_interval == 0)
        w.add_tensor(p + "attn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "post_attention_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        if is_full:
            w.add_tensor(p + "attn_q.weight", (n_embd, n_head * head_dim * 2), wtype, make_weight_tensor(rng, (n_embd, n_head * head_dim * 2), wtype))
            w.add_tensor(p + "attn_k.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
            w.add_tensor(p + "attn_v.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
            w.add_tensor(p + "attn_output.weight", (n_head * head_dim, n_embd), wtype, make_weight_tensor(rng, (n_head * head_dim, n_embd), wtype))
            w.add_tensor(p + "attn_q_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
            w.add_tensor(p + "attn_k_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
        else:
            w.add_tensor(p + "attn_qkv.weight", (n_embd, conv_dim), wtype, make_weight_tensor(rng, (n_embd, conv_dim), wtype))
            w.add_tensor(p + "attn_gate.weight", (n_embd, ssm_d_inner), wtype, make_weight_tensor(rng, (n_embd, ssm_d_inner), wtype))
            w.add_tensor(p + "ssm_conv1d.weight", (ssm_d_conv, conv_dim), GGML_TYPE_F32, make_f32_rand(rng, ssm_d_conv * conv_dim, 0.1))
            w.add_tensor(p + "ssm_dt.bias", (ssm_dt_rank,), GGML_TYPE_F32, make_f32_const(ssm_dt_rank, 0.0))
            w.add_tensor(p + "ssm_a", (ssm_dt_rank,), GGML_TYPE_F32, make_f32_const(ssm_dt_rank, -0.25))
            for name, dtype in (("ssm_beta", beta_type), ("ssm_alpha", alpha_type)):
                dims = (n_embd, ssm_dt_rank)
                data = (make_f32_rand(rng, n_embd * ssm_dt_rank, 0.05) if dtype == GGML_TYPE_F32
                        else make_weight_tensor(rng, dims, dtype))
                w.add_tensor(p + name + ".weight", dims, dtype, data)
            w.add_tensor(p + "ssm_norm.weight", (ssm_d_state,), GGML_TYPE_F32, make_f32_const(ssm_d_state, 1.0))
            w.add_tensor(p + "ssm_out.weight", (ssm_d_inner, n_embd), wtype, make_weight_tensor(rng, (ssm_d_inner, n_embd), wtype))
        w.add_tensor(p + "ffn_gate.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_up.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_down.weight", (n_ff, n_embd), wtype, make_weight_tensor(rng, (n_ff, n_embd), wtype))
    return w.write(path)


def build_sparse_moe(path: str, seed: int = 303) -> int:
    """Generic Sparse MoE (QK-Norm + Router + 3D MUL_MAT_ID Experts)."""
    rng = DetRng(seed)
    arch = "olmoe"
    n_layers = 2
    n_embd = 256
    n_ff = 128
    n_head = 4
    n_head_kv = 4
    head_dim = 64
    n_expert = 8
    n_expert_used = 2
    vocab = 512
    wtype = GGML_TYPE_Q4_0

    w = GgufWriter()
    w.add_str("general.architecture", arch)
    w.add_str("general.name", "synthetic-sparse-moe")
    w.add_u32(f"{arch}.context_length", 256)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.block_count", n_layers)
    w.add_u32(f"{arch}.feed_forward_length", n_ff)
    w.add_u32(f"{arch}.attention.head_count", n_head)
    w.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
    w.add_u32(f"{arch}.expert_count", n_expert)
    w.add_u32(f"{arch}.expert_used_count", n_expert_used)
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_f32(f"{arch}.rope.freq_base", 10000.0)
    w.add_minimal_tokenizer(vocab)

    w.add_tensor("token_embd.weight", (n_embd, vocab), GGML_TYPE_Q8_0, make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q8_0))
    w.add_tensor("output_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
    w.add_tensor("output.weight", (n_embd, vocab), wtype, make_weight_tensor(rng, (n_embd, vocab), wtype))

    for i in range(n_layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "attn_q.weight", (n_embd, n_embd), wtype, make_weight_tensor(rng, (n_embd, n_embd), wtype))
        w.add_tensor(p + "attn_k.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_v.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_output.weight", (n_embd, n_embd), wtype, make_weight_tensor(rng, (n_embd, n_embd), wtype))
        w.add_tensor(p + "attn_q_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "attn_k_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "ffn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "ffn_gate_inp.weight", (n_embd, n_expert), GGML_TYPE_F32, make_f32_rand(rng, n_embd * n_expert, 0.05))
        w.add_tensor(p + "ffn_gate_exps.weight", (n_embd, n_ff, n_expert), wtype, make_weight_tensor(rng, (n_embd, n_ff, n_expert), wtype))
        w.add_tensor(p + "ffn_up_exps.weight", (n_embd, n_ff, n_expert), wtype, make_weight_tensor(rng, (n_embd, n_ff, n_expert), wtype))
        w.add_tensor(p + "ffn_down_exps.weight", (n_ff, n_embd, n_expert), wtype, make_weight_tensor(rng, (n_ff, n_embd, n_expert), wtype))
    return w.write(path)


def build_hybrid_moe_shared(path: str, seed: int = 404) -> int:
    """Generic Hybrid GDN + FA + Sparse MoE + Shared Expert + Scalar Gate topology."""
    rng = DetRng(seed)
    arch = "qwen35moe"
    n_layers = 4
    full_interval = 4
    n_embd = 256
    n_ff_exp = 128
    n_ff_shexp = 128
    n_head = 4
    n_head_kv = 4
    head_dim = 128
    rotary_dim = 64
    ssm_d_conv = 4
    ssm_d_state = 128
    ssm_n_group = 4
    ssm_dt_rank = 8
    ssm_d_inner = ssm_dt_rank * ssm_d_state
    key_dim = ssm_n_group * ssm_d_state
    conv_dim = 2 * key_dim + ssm_d_inner
    n_expert = 8
    n_expert_used = 2
    vocab = 512
    wtype = GGML_TYPE_Q4_0

    w = GgufWriter()
    w.add_str("general.architecture", arch)
    w.add_str("general.name", "synthetic-mixed-hybrid-moe")
    w.add_u32(f"{arch}.context_length", 256)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.block_count", n_layers)
    w.add_u32(f"{arch}.feed_forward_length", n_ff_exp)
    w.add_u32(f"{arch}.expert_feed_forward_length", n_ff_exp)
    w.add_u32(f"{arch}.expert_shared_feed_forward_length", n_ff_shexp)
    w.add_u32(f"{arch}.expert_count", n_expert)
    w.add_u32(f"{arch}.expert_used_count", n_expert_used)
    w.add_u32(f"{arch}.attention.head_count", n_head)
    w.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
    w.add_u32(f"{arch}.attention.key_length", head_dim)
    w.add_u32(f"{arch}.attention.value_length", head_dim)
    w.add_u32(f"{arch}.rope.dimension_count", rotary_dim)
    w.add_array(f"{arch}.rope.dimension_sections", GGUF_TYPE_INT32, [11, 11, 10, 0])
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_f32(f"{arch}.rope.freq_base", 10000.0)
    w.add_u32(f"{arch}.full_attention_interval", full_interval)
    w.add_u32(f"{arch}.ssm.conv_kernel", ssm_d_conv)
    w.add_u32(f"{arch}.ssm.inner_size", ssm_d_inner)
    w.add_u32(f"{arch}.ssm.state_size", ssm_d_state)
    w.add_u32(f"{arch}.ssm.time_step_rank", ssm_dt_rank)
    w.add_u32(f"{arch}.ssm.group_count", ssm_n_group)
    w.add_minimal_tokenizer(vocab)

    w.add_tensor("token_embd.weight", (n_embd, vocab), GGML_TYPE_Q8_0, make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q8_0))
    w.add_tensor("output_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
    w.add_tensor("output.weight", (n_embd, vocab), wtype, make_weight_tensor(rng, (n_embd, vocab), wtype))

    for i in range(n_layers):
        p = f"blk.{i}."
        is_full = ((i + 1) % full_interval == 0)
        w.add_tensor(p + "attn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "post_attention_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        if is_full:
            w.add_tensor(p + "attn_q.weight", (n_embd, n_head * head_dim * 2), wtype, make_weight_tensor(rng, (n_embd, n_head * head_dim * 2), wtype))
            w.add_tensor(p + "attn_k.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
            w.add_tensor(p + "attn_v.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
            w.add_tensor(p + "attn_output.weight", (n_head * head_dim, n_embd), wtype, make_weight_tensor(rng, (n_head * head_dim, n_embd), wtype))
            w.add_tensor(p + "attn_q_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
            w.add_tensor(p + "attn_k_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
        else:
            w.add_tensor(p + "attn_qkv.weight", (n_embd, conv_dim), wtype, make_weight_tensor(rng, (n_embd, conv_dim), wtype))
            w.add_tensor(p + "attn_gate.weight", (n_embd, ssm_d_inner), wtype, make_weight_tensor(rng, (n_embd, ssm_d_inner), wtype))
            w.add_tensor(p + "ssm_conv1d.weight", (ssm_d_conv, conv_dim), GGML_TYPE_F32, make_f32_rand(rng, ssm_d_conv * conv_dim, 0.1))
            w.add_tensor(p + "ssm_dt.bias", (ssm_dt_rank,), GGML_TYPE_F32, make_f32_const(ssm_dt_rank, 0.0))
            w.add_tensor(p + "ssm_a", (ssm_dt_rank,), GGML_TYPE_F32, make_f32_const(ssm_dt_rank, -0.25))
            w.add_tensor(p + "ssm_beta.weight", (n_embd, ssm_dt_rank), GGML_TYPE_F32, make_f32_rand(rng, n_embd * ssm_dt_rank, 0.05))
            w.add_tensor(p + "ssm_alpha.weight", (n_embd, ssm_dt_rank), GGML_TYPE_F32, make_f32_rand(rng, n_embd * ssm_dt_rank, 0.05))
            w.add_tensor(p + "ssm_norm.weight", (ssm_d_state,), GGML_TYPE_F32, make_f32_const(ssm_d_state, 1.0))
            w.add_tensor(p + "ssm_out.weight", (ssm_d_inner, n_embd), wtype, make_weight_tensor(rng, (ssm_d_inner, n_embd), wtype))
        w.add_tensor(p + "ffn_gate_inp.weight", (n_embd, n_expert), GGML_TYPE_F32, make_f32_rand(rng, n_embd * n_expert, 0.05))
        w.add_tensor(p + "ffn_gate_exps.weight", (n_embd, n_ff_exp, n_expert), wtype, make_weight_tensor(rng, (n_embd, n_ff_exp, n_expert), wtype))
        w.add_tensor(p + "ffn_up_exps.weight", (n_embd, n_ff_exp, n_expert), wtype, make_weight_tensor(rng, (n_embd, n_ff_exp, n_expert), wtype))
        w.add_tensor(p + "ffn_down_exps.weight", (n_ff_exp, n_embd, n_expert), wtype, make_weight_tensor(rng, (n_ff_exp, n_embd, n_expert), wtype))
        w.add_tensor(p + "ffn_gate_inp_shexp.weight", (n_embd,), GGML_TYPE_F32, make_f32_rand(rng, n_embd, 0.05))
        w.add_tensor(p + "ffn_gate_shexp.weight", (n_embd, n_ff_shexp), wtype, make_weight_tensor(rng, (n_embd, n_ff_shexp), wtype))
        w.add_tensor(p + "ffn_up_shexp.weight", (n_embd, n_ff_shexp), wtype, make_weight_tensor(rng, (n_embd, n_ff_shexp), wtype))
        w.add_tensor(p + "ffn_down_shexp.weight", (n_ff_shexp, n_embd), wtype, make_weight_tensor(rng, (n_ff_shexp, n_embd), wtype))
    return w.write(path)


def build_dense_qkv_bias(path: str, seed: int = 505) -> int:
    """Generic Dense GQA with F32 Q/K/V biases."""
    rng = DetRng(seed)
    arch = "qwen2"
    n_layers = 2
    n_embd = 256
    n_ff = 512
    n_head = 4
    n_head_kv = 4
    head_dim = 64
    vocab = 512
    wtype = GGML_TYPE_Q4_0

    w = GgufWriter()
    w.add_str("general.architecture", arch)
    w.add_str("general.name", "synthetic-dense-qkv-bias")
    w.add_u32(f"{arch}.context_length", 256)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.block_count", n_layers)
    w.add_u32(f"{arch}.feed_forward_length", n_ff)
    w.add_u32(f"{arch}.attention.head_count", n_head)
    w.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_f32(f"{arch}.rope.freq_base", 10000.0)
    w.add_minimal_tokenizer(vocab)

    w.add_tensor("token_embd.weight", (n_embd, vocab), GGML_TYPE_Q8_0, make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q8_0))
    w.add_tensor("output_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
    w.add_tensor("output.weight", (n_embd, vocab), wtype, make_weight_tensor(rng, (n_embd, vocab), wtype))

    for i in range(n_layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "attn_q.weight", (n_embd, n_embd), wtype, make_weight_tensor(rng, (n_embd, n_embd), wtype))
        w.add_tensor(p + "attn_q.bias", (n_embd,), GGML_TYPE_F32, make_f32_rand(rng, n_embd, 0.02))
        w.add_tensor(p + "attn_k.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_k.bias", (n_head_kv * head_dim,), GGML_TYPE_F32, make_f32_rand(rng, n_head_kv * head_dim, 0.02))
        w.add_tensor(p + "attn_v.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_v.bias", (n_head_kv * head_dim,), GGML_TYPE_F32, make_f32_rand(rng, n_head_kv * head_dim, 0.02))
        w.add_tensor(p + "attn_output.weight", (n_embd, n_embd), wtype, make_weight_tensor(rng, (n_embd, n_embd), wtype))
        w.add_tensor(p + "ffn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "ffn_gate.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_up.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_down.weight", (n_ff, n_embd), wtype, make_weight_tensor(rng, (n_ff, n_embd), wtype))
    return w.write(path)


def build_sampler_gqa(path: str, seed: int = 808) -> int:
    """Generic Dense GQA with vocab=4096 for upstream test-backend-sampler (all 21/21 subtests)."""
    rng = DetRng(seed)
    arch = "qwen3"
    n_layers = 2
    n_embd = 256
    n_ff = 512
    n_head = 4
    n_head_kv = 4
    head_dim = 64
    vocab = 4096
    wtype = GGML_TYPE_Q4_0

    w = GgufWriter()
    w.add_str("general.architecture", arch)
    w.add_str("general.name", "synthetic-sampler-gqa")
    w.add_u32(f"{arch}.context_length", 256)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.block_count", n_layers)
    w.add_u32(f"{arch}.feed_forward_length", n_ff)
    w.add_u32(f"{arch}.attention.head_count", n_head)
    w.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
    w.add_u32(f"{arch}.attention.key_length", head_dim)
    w.add_u32(f"{arch}.attention.value_length", head_dim)
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_f32(f"{arch}.rope.freq_base", 10000.0)
    w.add_minimal_tokenizer(vocab)

    # Give block 0 (channels 0..31) a small positive mean so unused synthetic padding rows
    # [128..4095] carry lower logits than real ASCII tokens [0..127], mimicking real LLM
    # vocab distributions so upstream test_logit_bias (+10.0) and test_cpu_mixed (tok 3834)
    # both pass deterministically.
    tok_w = bytearray(make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q8_0))
    tok_row_bytes = (n_embd // 32) * 34
    d_tok = struct.pack("<H", 0x2400)
    pos_blk = bytes([64] * 32)
    for row in range(vocab):
        off = row * tok_row_bytes
        tok_w[off : off + 2] = d_tok
        tok_w[off + 2 : off + 34] = pos_blk
    w.add_tensor("token_embd.weight", (n_embd, vocab), GGML_TYPE_Q8_0, bytes(tok_w))
    w.add_tensor("output_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))

    out_w = bytearray(make_weight_tensor(rng, (n_embd, vocab), wtype))
    out_row_bytes = (n_embd // 32) * 18
    d_neg = struct.pack("<H", 0x3000)
    neg_blk = b"\x00" * 16
    for row in range(128, vocab):
        off = row * out_row_bytes
        out_w[off : off + 2] = d_neg
        out_w[off + 2 : off + 18] = neg_blk
    w.add_tensor("output.weight", (n_embd, vocab), wtype, bytes(out_w))

    for i in range(n_layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "attn_q.weight", (n_embd, n_head * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head * head_dim), wtype))
        w.add_tensor(p + "attn_k.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_v.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_output.weight", (n_head * head_dim, n_embd), wtype, make_weight_tensor(rng, (n_head * head_dim, n_embd), wtype))
        w.add_tensor(p + "attn_q_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
        w.add_tensor(p + "attn_k_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
        w.add_tensor(p + "ffn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "ffn_gate.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_up.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_down.weight", (n_ff, n_embd), wtype, make_weight_tensor(rng, (n_ff, n_embd), wtype))
    return w.write(path)


def build_dense_gqa_4l(path: str, seed: int = 909) -> int:
    """Generic 4-layer Dense GQA (n_head=8, n_kv=2 -> kv_group_rep=2 on TP=4) with Q5_K/Q6_K weights."""
    rng = DetRng(seed)
    arch = "qwen3"
    n_layers = 4
    n_embd = 256
    n_ff = 512
    n_head = 8
    n_head_kv = 2
    head_dim = 128  # 128 * 2B (BF16) = 256B per KV token row -> hardware 256B Tag aligned at any pos
    vocab = 512
    w_q5 = GGML_TYPE_Q5_K
    w_q6 = GGML_TYPE_Q6_K

    w = GgufWriter()
    w.add_str("general.architecture", arch)
    w.add_str("general.name", "synthetic-dense-gqa-4l")
    w.add_u32(f"{arch}.context_length", 512)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.block_count", n_layers)
    w.add_u32(f"{arch}.feed_forward_length", n_ff)
    w.add_u32(f"{arch}.attention.head_count", n_head)
    w.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
    w.add_u32(f"{arch}.attention.key_length", head_dim)
    w.add_u32(f"{arch}.attention.value_length", head_dim)
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_f32(f"{arch}.rope.freq_base", 10000.0)
    w.add_minimal_tokenizer(vocab)

    w.add_tensor("token_embd.weight", (n_embd, vocab), GGML_TYPE_Q8_0, make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q8_0))
    w.add_tensor("output_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
    w.add_tensor("output.weight", (n_embd, vocab), w_q6, make_weight_tensor(rng, (n_embd, vocab), w_q6))

    for i in range(n_layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "attn_q.weight", (n_embd, n_head * head_dim), w_q5, make_weight_tensor(rng, (n_embd, n_head * head_dim), w_q5))
        w.add_tensor(p + "attn_k.weight", (n_embd, n_head_kv * head_dim), w_q5, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), w_q5))
        w.add_tensor(p + "attn_v.weight", (n_embd, n_head_kv * head_dim), w_q5, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), w_q5))
        w.add_tensor(p + "attn_output.weight", (n_head * head_dim, n_embd), w_q5, make_weight_tensor(rng, (n_head * head_dim, n_embd), w_q5))
        w.add_tensor(p + "attn_q_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
        w.add_tensor(p + "attn_k_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
        w.add_tensor(p + "ffn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "ffn_gate.weight", (n_embd, n_ff), w_q5, make_weight_tensor(rng, (n_embd, n_ff), w_q5))
        w.add_tensor(p + "ffn_up.weight", (n_embd, n_ff), w_q5, make_weight_tensor(rng, (n_embd, n_ff), w_q5))
        w.add_tensor(p + "ffn_down.weight", (n_ff, n_embd), w_q6, make_weight_tensor(rng, (n_ff, n_embd), w_q6))
    return w.write(path)


def build_uneven_vocab_moe_4l(path: str, seed: int = 1010) -> int:
    """Generic 4-layer Sparse MoE (qwen3moe, per-head QK-Norm) with 16-aligned uneven vocab (16*33=528)."""
    rng = DetRng(seed)
    arch = "qwen3moe"
    n_layers = 4
    n_embd = 256
    n_ff_exp = 256
    n_head = 4
    n_head_kv = 4
    head_dim = 128  # 128 * 2B (BF16) = 256B hardware-aligned KV rows
    n_expert = 4
    n_expert_used = 2
    vocab = 16 * 33  # 528: 16-aligned, uneven under TP=2 (272+256) and TP=4 (144+128+128+128)
    wtype = GGML_TYPE_Q4_0

    w = GgufWriter()
    w.add_str("general.architecture", arch)
    w.add_str("general.name", "synthetic-uneven-vocab-moe-4l")
    w.add_u32(f"{arch}.context_length", 512)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.block_count", n_layers)
    w.add_u32(f"{arch}.feed_forward_length", n_ff_exp)
    w.add_u32(f"{arch}.expert_feed_forward_length", n_ff_exp)
    w.add_u32(f"{arch}.attention.head_count", n_head)
    w.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
    w.add_u32(f"{arch}.attention.key_length", head_dim)
    w.add_u32(f"{arch}.attention.value_length", head_dim)
    w.add_u32(f"{arch}.expert_count", n_expert)
    w.add_u32(f"{arch}.expert_used_count", n_expert_used)
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_f32(f"{arch}.rope.freq_base", 10000.0)
    w.add_minimal_tokenizer(vocab)

    w.add_tensor("token_embd.weight", (n_embd, vocab), GGML_TYPE_Q8_0, make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q8_0))
    w.add_tensor("output_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
    w.add_tensor("output.weight", (n_embd, vocab), GGML_TYPE_Q6_K, make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q6_K))

    for i in range(n_layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "attn_q.weight", (n_embd, n_head * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head * head_dim), wtype))
        w.add_tensor(p + "attn_k.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_v.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_output.weight", (n_head * head_dim, n_embd), wtype, make_weight_tensor(rng, (n_head * head_dim, n_embd), wtype))
        w.add_tensor(p + "attn_q_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
        w.add_tensor(p + "attn_k_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
        w.add_tensor(p + "ffn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "ffn_gate_inp.weight", (n_embd, n_expert), GGML_TYPE_F32, make_f32_rand(rng, n_embd * n_expert, 0.05))
        w.add_tensor(p + "ffn_gate_exps.weight", (n_embd, n_ff_exp, n_expert), wtype, make_weight_tensor(rng, (n_embd, n_ff_exp, n_expert), wtype))
        w.add_tensor(p + "ffn_up_exps.weight", (n_embd, n_ff_exp, n_expert), wtype, make_weight_tensor(rng, (n_embd, n_ff_exp, n_expert), wtype))
        w.add_tensor(p + "ffn_down_exps.weight", (n_ff_exp, n_embd, n_expert), wtype, make_weight_tensor(rng, (n_ff_exp, n_embd, n_expert), wtype))
    return w.write(path)


def build_hybrid_gdn_fa_8l(path: str, seed: int = 1212) -> int:
    """Generic 8-layer Hybrid GDN+FA (full_interval=2, 16 GDN heads) sharding cleanly across TP=2/4 & PP=2/4."""
    rng = DetRng(seed)
    arch = "qwen35"
    n_layers = 8
    full_interval = 2  # 1 GDN + 1 FA per PP=4 stage so every stage has active KV & recurrent state
    n_embd = 256
    n_ff = 512
    n_head = 8
    n_head_kv = 4
    head_dim = 128
    rotary_dim = 64
    ssm_d_conv = 4
    ssm_d_state = 128
    ssm_n_group = 16   # 16 / (4 ranks * 4 cores) = 1 head/core under TP=4
    ssm_dt_rank = 16   # 16 / (4 ranks * 4 cores) = 1 head/core under TP=4
    ssm_d_inner = ssm_dt_rank * ssm_d_state
    key_dim = ssm_n_group * ssm_d_state
    conv_dim = 2 * key_dim + ssm_d_inner
    vocab = 523  # Non-16-aligned vocab tail (523 % 16 == 11)
    wtype = GGML_TYPE_Q4_0

    w = GgufWriter()
    w.add_str("general.architecture", arch)
    w.add_str("general.name", "synthetic-hybrid-gdn-fa-8l")
    w.add_u32(f"{arch}.context_length", 512)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.block_count", n_layers)
    w.add_u32(f"{arch}.feed_forward_length", n_ff)
    w.add_u32(f"{arch}.attention.head_count", n_head)
    w.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
    w.add_u32(f"{arch}.attention.key_length", head_dim)
    w.add_u32(f"{arch}.attention.value_length", head_dim)
    w.add_u32(f"{arch}.rope.dimension_count", rotary_dim)
    w.add_array(f"{arch}.rope.dimension_sections", GGUF_TYPE_INT32, [11, 11, 10, 0])
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_f32(f"{arch}.rope.freq_base", 10000.0)
    w.add_u32(f"{arch}.full_attention_interval", full_interval)
    w.add_u32(f"{arch}.ssm.conv_kernel", ssm_d_conv)
    w.add_u32(f"{arch}.ssm.inner_size", ssm_d_inner)
    w.add_u32(f"{arch}.ssm.state_size", ssm_d_state)
    w.add_u32(f"{arch}.ssm.time_step_rank", ssm_dt_rank)
    w.add_u32(f"{arch}.ssm.group_count", ssm_n_group)
    w.add_minimal_tokenizer(vocab)

    w.add_tensor("token_embd.weight", (n_embd, vocab), GGML_TYPE_Q8_0, make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q8_0))
    w.add_tensor("output_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
    w.add_tensor("output.weight", (n_embd, vocab), GGML_TYPE_Q8_0, make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q8_0))

    for i in range(n_layers):
        p = f"blk.{i}."
        is_full = ((i + 1) % full_interval == 0)
        w.add_tensor(p + "attn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "post_attention_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        if is_full:
            w.add_tensor(p + "attn_q.weight", (n_embd, n_head * head_dim * 2), wtype, make_weight_tensor(rng, (n_embd, n_head * head_dim * 2), wtype))
            w.add_tensor(p + "attn_k.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
            w.add_tensor(p + "attn_v.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
            w.add_tensor(p + "attn_output.weight", (n_head * head_dim, n_embd), wtype, make_weight_tensor(rng, (n_head * head_dim, n_embd), wtype))
            w.add_tensor(p + "attn_q_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
            w.add_tensor(p + "attn_k_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
        else:
            w.add_tensor(p + "attn_qkv.weight", (n_embd, conv_dim), wtype, make_weight_tensor(rng, (n_embd, conv_dim), wtype))
            w.add_tensor(p + "attn_gate.weight", (n_embd, ssm_d_inner), wtype, make_weight_tensor(rng, (n_embd, ssm_d_inner), wtype))
            w.add_tensor(p + "ssm_conv1d.weight", (ssm_d_conv, conv_dim), GGML_TYPE_F32, make_f32_rand(rng, ssm_d_conv * conv_dim, 0.1))
            w.add_tensor(p + "ssm_dt.bias", (ssm_dt_rank,), GGML_TYPE_F32, make_f32_const(ssm_dt_rank, 0.0))
            w.add_tensor(p + "ssm_a", (ssm_dt_rank,), GGML_TYPE_F32, make_f32_const(ssm_dt_rank, -0.25))
            w.add_tensor(p + "ssm_beta.weight", (n_embd, ssm_dt_rank), GGML_TYPE_Q8_0, make_weight_tensor(rng, (n_embd, ssm_dt_rank), GGML_TYPE_Q8_0))
            w.add_tensor(p + "ssm_alpha.weight", (n_embd, ssm_dt_rank), GGML_TYPE_Q8_0, make_weight_tensor(rng, (n_embd, ssm_dt_rank), GGML_TYPE_Q8_0))
            w.add_tensor(p + "ssm_norm.weight", (ssm_d_state,), GGML_TYPE_F32, make_f32_const(ssm_d_state, 1.0))
            w.add_tensor(p + "ssm_out.weight", (ssm_d_inner, n_embd), wtype, make_weight_tensor(rng, (ssm_d_inner, n_embd), wtype))
        w.add_tensor(p + "ffn_gate.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_up.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_down.weight", (n_ff, n_embd), wtype, make_weight_tensor(rng, (n_ff, n_embd), wtype))
    return w.write(path)


def build_uneven_vocab_timing_4l(path: str, seed: int = 1313) -> int:
    """Bandwidth-bound 4-layer Dense GQA (~105 MiB, uneven 16-aligned vocab=8208) for timing_only scaling checks."""
    rng = DetRng(seed)
    arch = "qwen3"
    n_layers = 4
    n_embd = 2048
    n_ff = 6144
    n_head = 16
    n_head_kv = 4
    head_dim = 128
    vocab = 16 * 513  # 8208: 16-aligned, uneven under TP=2 (4112+4096) and TP=4 (2064+2048*3)
    wtype = GGML_TYPE_Q4_0

    w = GgufWriter()
    w.add_str("general.architecture", arch)
    w.add_str("general.name", "synthetic-uneven-vocab-timing-4l")
    w.add_u32(f"{arch}.context_length", 512)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.block_count", n_layers)
    w.add_u32(f"{arch}.feed_forward_length", n_ff)
    w.add_u32(f"{arch}.attention.head_count", n_head)
    w.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
    w.add_u32(f"{arch}.attention.key_length", head_dim)
    w.add_u32(f"{arch}.attention.value_length", head_dim)
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_f32(f"{arch}.rope.freq_base", 10000.0)
    w.add_minimal_tokenizer(vocab)

    w.add_tensor("token_embd.weight", (n_embd, vocab), GGML_TYPE_Q4_0, make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q4_0))
    w.add_tensor("output_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
    w.add_tensor("output.weight", (n_embd, vocab), wtype, make_weight_tensor(rng, (n_embd, vocab), wtype))

    for i in range(n_layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "attn_q.weight", (n_embd, n_head * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head * head_dim), wtype))
        w.add_tensor(p + "attn_k.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_v.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_output.weight", (n_head * head_dim, n_embd), wtype, make_weight_tensor(rng, (n_head * head_dim, n_embd), wtype))
        w.add_tensor(p + "attn_q_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
        w.add_tensor(p + "attn_k_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_const(head_dim, 1.0))
        w.add_tensor(p + "ffn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "ffn_gate.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_up.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_down.weight", (n_ff, n_embd), wtype, make_weight_tensor(rng, (n_ff, n_embd), wtype))
    return w.write(path)


def build_dense_tied_uneven_4l(path: str, seed: int = 1111) -> int:
    """Generic 4-layer Dense GQA with tied token_embd.weight, output.bias, and uneven 16-aligned vocab (16*17=272)."""
    rng = DetRng(seed)
    arch = "qwen2"
    n_layers = 4
    n_embd = 256
    n_ff = 512
    n_head = 4
    n_head_kv = 4
    head_dim = 64
    vocab = 16 * 17  # 272: 16-aligned, uneven under TP=2 (144+128) and TP=4 (80+64+64+64)
    wtype = GGML_TYPE_Q4_0

    w = GgufWriter()
    w.add_str("general.architecture", arch)
    w.add_str("general.name", "synthetic-dense-tied-uneven-4l")
    w.add_u32(f"{arch}.context_length", 512)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.block_count", n_layers)
    w.add_u32(f"{arch}.feed_forward_length", n_ff)
    w.add_u32(f"{arch}.attention.head_count", n_head)
    w.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_f32(f"{arch}.rope.freq_base", 10000.0)
    w.add_minimal_tokenizer(vocab)

    # Deliberately omit output.weight to exercise tied token_embd.weight (!has_separate_output_weight)
    # together with uneven 16-aligned output.bias sharding.
    w.add_tensor("token_embd.weight", (n_embd, vocab), GGML_TYPE_Q8_0, make_weight_tensor(rng, (n_embd, vocab), GGML_TYPE_Q8_0))
    w.add_tensor("output_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
    w.add_tensor("output.bias", (vocab,), GGML_TYPE_F32, make_f32_rand(rng, vocab, 0.05))

    for i in range(n_layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "attn_q.weight", (n_embd, n_embd), wtype, make_weight_tensor(rng, (n_embd, n_embd), wtype))
        w.add_tensor(p + "attn_q.bias", (n_embd,), GGML_TYPE_F32, make_f32_rand(rng, n_embd, 0.02))
        w.add_tensor(p + "attn_k.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_k.bias", (n_head_kv * head_dim,), GGML_TYPE_F32, make_f32_rand(rng, n_head_kv * head_dim, 0.02))
        w.add_tensor(p + "attn_v.weight", (n_embd, n_head_kv * head_dim), wtype, make_weight_tensor(rng, (n_embd, n_head_kv * head_dim), wtype))
        w.add_tensor(p + "attn_v.bias", (n_head_kv * head_dim,), GGML_TYPE_F32, make_f32_rand(rng, n_head_kv * head_dim, 0.02))
        w.add_tensor(p + "attn_output.weight", (n_embd, n_embd), wtype, make_weight_tensor(rng, (n_embd, n_embd), wtype))
        w.add_tensor(p + "ffn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_const(n_embd, 1.0))
        w.add_tensor(p + "ffn_gate.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_up.weight", (n_embd, n_ff), wtype, make_weight_tensor(rng, (n_embd, n_ff), wtype))
        w.add_tensor(p + "ffn_down.weight", (n_ff, n_embd), wtype, make_weight_tensor(rng, (n_ff, n_embd), wtype))
    return w.write(path)


TOPOLOGIES = {
    "dense_gqa": lambda p: build_dense_gqa(p, seed=101, wtype=GGML_TYPE_Q4_0, pooling_type=0),
    "dense_gqa_4l": lambda p: build_dense_gqa_4l(p, seed=909),
    "hybrid_gdn_fa": lambda p: build_hybrid_gdn_fa(p, seed=202),
    "hybrid_gdn_fa_alpha_f32": lambda p: build_hybrid_gdn_fa(p, beta_type=GGML_TYPE_Q8_0),
    "hybrid_gdn_fa_beta_f32": lambda p: build_hybrid_gdn_fa(p, alpha_type=GGML_TYPE_Q8_0),
    "hybrid_gdn_fa_q8": lambda p: build_hybrid_gdn_fa(p, alpha_type=GGML_TYPE_Q8_0, beta_type=GGML_TYPE_Q8_0),
    "hybrid_gdn_fa_wide": lambda p: build_hybrid_gdn_fa(p, alpha_type=GGML_TYPE_Q8_0, beta_type=GGML_TYPE_Q8_0, wide=True),
    "hybrid_gdn_fa_8l": lambda p: build_hybrid_gdn_fa_8l(p, seed=1212),
    "sparse_moe": lambda p: build_sparse_moe(p, seed=303),
    "mixed_dense_moe": lambda p: build_hybrid_moe_shared(p, seed=404),
    "uneven_vocab_moe_4l": lambda p: build_uneven_vocab_moe_4l(p, seed=1010),
    "dense_tied_uneven_4l": lambda p: build_dense_tied_uneven_4l(p, seed=1111),
    "dense_qkv_bias": lambda p: build_dense_qkv_bias(p, seed=505),
    "embedding_pool": lambda p: build_dense_gqa(p, seed=606, wtype=GGML_TYPE_Q4_0, pooling_type=3),
    "unsupported_q2k": lambda p: build_dense_gqa(p, seed=707, wtype=GGML_TYPE_Q2_K, pooling_type=0),
    "sampler_gqa": lambda p: build_sampler_gqa(p, seed=808),
}

# Larger bandwidth-bound synthetic models selected explicitly (not part of default 'all').
EXTRA_TOPOLOGIES = {
    "uneven_vocab_timing_4l": lambda p: build_uneven_vocab_timing_4l(p, seed=1313),
}


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(description="Generate tiny synthetic GGUF models for CI E2E testing")
    ap.add_argument("--out-dir", required=True, help="Output directory for generated .gguf files")
    ap.add_argument(
        "--topologies",
        default="all",
        help=f"Comma-separated list of topologies or 'all' ({','.join(TOPOLOGIES.keys())})",
    )
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    all_builders = {**TOPOLOGIES, **EXTRA_TOPOLOGIES}
    selected = list(TOPOLOGIES.keys()) if args.topologies == "all" else [t.strip() for t in args.topologies.split(",") if t.strip()]
    for name in selected:
        if name not in all_builders:
            print(f"ERROR: unknown topology '{name}'", file=sys.stderr)
            return 2
        out_path = os.path.join(args.out_dir, f"{name}.gguf")
        nbytes = all_builders[name](out_path)
        print(f"[gen_synthetic_gguf] {name:24s} -> {out_path} ({nbytes / 1024.0:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
