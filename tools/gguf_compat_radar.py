#!/usr/bin/env python3
"""CV84X6 GGUF Compatibility Radar (Pure Python 3 Stdlib, Zero External Deps).

Inspects GGUF v2/v3 headers (offline local files or online HuggingFace Hub repos
via strict HTTP Range requests capped at 8 MiB — never downloading full weights)
to extract architecture metadata, tensor quantization distributions, and
structural topology feature flags, and optionally runs host-side live fusion
probes against `libggml-cv84x6.so` and upstream `llama.cpp` test binaries.

Usage examples:
  # Offline inspection of local GGUF file(s)
  python3 tools/gguf_compat_radar.py --local-gguf /path/to/model.gguf

  # Online HuggingFace Hub scan (HTTP Range header only, <= 8 MiB per file)
  python3 tools/gguf_compat_radar.py --limit-downloads 50 --limit-trending 50 \
      --out-json radar_report.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Constants: GGUF v2/v3 and GGML tensor types
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
MAX_RANGE_BYTES = 8 * 1024 * 1024  # Strict 8 MiB hard cap per remote file
FIRST_RANGE_BYTES = 256 * 1024     # Initial 256 KiB header probe

GGUF_SCALAR_FMT: Dict[int, Tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

GGML_TYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q1_0",
    42: "Q2_0",
    43: "F8_E4M3",
}

LLAMA_FTYPE_NAMES: Dict[int, str] = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "MOSTLY_Q4_0",
    3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1",
    10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M",
    13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K",
    19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_Q2_K_S",
    22: "MOSTLY_IQ3_XS",
    23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S",
    25: "MOSTLY_IQ4_NL",
    26: "MOSTLY_IQ3_S",
    27: "MOSTLY_IQ3_M",
    28: "MOSTLY_IQ2_S",
    29: "MOSTLY_IQ2_M",
    30: "MOSTLY_IQ4_XS",
    31: "MOSTLY_IQ1_M",
    32: "MOSTLY_BF16",
    36: "MOSTLY_TQ1_0",
    37: "MOSTLY_TQ2_0",
    38: "MOSTLY_MXFP4_MOE",
    39: "MOSTLY_NVFP4",
    40: "MOSTLY_Q1_0",
}

FTYPE_TO_BASE_GGML_TYPES: Dict[str, List[str]] = {
    "ALL_F32": ["F32"],
    "MOSTLY_F16": ["F16", "F32"],
    "MOSTLY_BF16": ["BF16", "F32"],
    "MOSTLY_Q4_0": ["Q4_0", "F32"],
    "MOSTLY_Q4_1": ["Q4_1", "F32"],
    "MOSTLY_Q8_0": ["Q8_0", "F32"],
    "MOSTLY_Q5_0": ["Q5_0", "F32"],
    "MOSTLY_Q5_1": ["Q5_1", "F32"],
    "MOSTLY_Q2_K": ["Q2_K", "Q4_K", "F32"],
    "MOSTLY_Q3_K_S": ["Q3_K", "F32"],
    "MOSTLY_Q3_K_M": ["Q3_K", "Q4_K", "Q5_K", "F32"],
    "MOSTLY_Q3_K_L": ["Q3_K", "Q4_K", "Q5_K", "F32"],
    "MOSTLY_Q4_K_S": ["Q4_K", "Q5_K", "F32"],
    "MOSTLY_Q4_K_M": ["Q4_K", "Q6_K", "F32"],
    "MOSTLY_Q5_K_S": ["Q5_K", "F32"],
    "MOSTLY_Q5_K_M": ["Q5_K", "Q6_K", "F32"],
    "MOSTLY_Q6_K": ["Q6_K", "F32"],
    "MOSTLY_IQ2_XXS": ["IQ2_XXS", "F32"],
    "MOSTLY_IQ2_XS": ["IQ2_XS", "F32"],
    "MOSTLY_IQ3_XXS": ["IQ3_XXS", "F32"],
    "MOSTLY_IQ3_S": ["IQ3_S", "F32"],
    "MOSTLY_IQ4_NL": ["IQ4_NL", "F32"],
    "MOSTLY_IQ4_XS": ["IQ4_XS", "F32"],
    "MOSTLY_TQ1_0": ["TQ1_0", "F32"],
    "MOSTLY_TQ2_0": ["TQ2_0", "F32"],
    "MOSTLY_MXFP4_MOE": ["MXFP4", "Q8_0", "F32"],
    "MOSTLY_NVFP4": ["NVFP4", "F32"],
    "MOSTLY_Q1_0": ["Q1_0", "F32"],
}

DEFAULT_CV84X6_SUPPORTED_QUANT_TYPES: Set[str] = {
    "F32", "F16", "BF16",
    "Q4_0", "Q4_1", "Q8_0",
    "Q3_K", "Q4_K", "Q5_K", "Q6_K",
    "IQ3_S", "IQ4_NL", "IQ4_XS",
}

DEFAULT_CV84X6_REPACKABLE_QUANT_TYPES: Set[str] = {
    "Q4_0", "Q4_1", "Q8_0",
    "Q3_K", "Q4_K", "Q5_K", "Q6_K",
    "IQ3_S", "IQ4_NL", "IQ4_XS",
}

AUX_GGUF_RE = re.compile(
    r"(^|/)(mmproj|imatrix|vocab|draft|mtp|lora|adapter|projector|vision|audio|whisper|wav|codec|tokenizer|vocoder)[._-]|"
    r"[-_.](mmproj|imatrix|vocab|lora|adapter|draft|mtp)(?:[-_.]|\.gguf$)(?!.*of-\d+)|"
    r"mmproj.*\.gguf$",
    re.IGNORECASE,
)

SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

QUANT_PREFERENCE = [
    (re.compile(r"(?:^|[-_.])UD-Q4_K_M(?:[-_.]|$)", re.I), 10),
    (re.compile(r"(?:^|[-_.])Q4_K_M(?:[-_.]|$)", re.I), 11),
    (re.compile(r"(?:^|[-_.])UD-Q4_K_XL(?:[-_.]|$)", re.I), 15),
    (re.compile(r"(?:^|[-_.])Q4_K_S(?:[-_.]|$)", re.I), 18),
    (re.compile(r"(?:^|[-_.])UD-Q4_K_S(?:[-_.]|$)", re.I), 19),
    (re.compile(r"(?:^|[-_.])Q4_0(?:[-_.]|$)", re.I), 22),
    (re.compile(r"(?:^|[-_.])IQ4_XS(?:[-_.]|$)", re.I), 24),
    (re.compile(r"(?:^|[-_.])IQ4_NL(?:[-_.]|$)", re.I), 25),
    (re.compile(r"(?:^|[-_.])Q5_K_M(?:[-_.]|$)", re.I), 28),
    (re.compile(r"(?:^|[-_.])Q6_K(?:[-_.]|$)", re.I), 32),
    (re.compile(r"(?:^|[-_.])Q8_0(?:[-_.]|$)", re.I), 35),
    (re.compile(r"(?:^|[-_.])MXFP4(?:[-_.]|$)", re.I), 38),
    (re.compile(r"(?:^|[-_.])Q3_K_M(?:[-_.]|$)", re.I), 42),
    (re.compile(r"(?:^|[-_.])BF16(?:[-_.]|$)", re.I), 50),
    (re.compile(r"(?:^|[-_.])F16(?:[-_.]|$)", re.I), 55),
    (re.compile(r"(?:^|[-_.])F32(?:[-_.]|$)", re.I), 70),
    (re.compile(r"(?:^|[-_.])(?:UD-)?(?:Q2_K|IQ2_|IQ1_|Q1_0|TQ1_|TQ2_)", re.I), 160),
]

MMPROJ_PREFERENCE = [
    (re.compile(r"BF16", re.I), 10),
    (re.compile(r"F16", re.I), 20),
    (re.compile(r"Q8_0", re.I), 30),
    (re.compile(r"F32", re.I), 40),
]

USER_AGENT = "cv84x6-gguf-compat-radar/1.0 (pure-stdlib; range-header-only)"


# ---------------------------------------------------------------------------
# HTTP Utilities (Strict Timeout, Exponential Backoff, Range Hard Cap)
# ---------------------------------------------------------------------------

def http_get_json(url: str, timeout: float = 20.0, retries: int = 3) -> Any:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (401, 403, 404):
                raise
            if e.code == 429 or e.code >= 500:
                retry_after = e.headers.get("Retry-After") if e.headers else None
                delay = float(retry_after) if (retry_after and retry_after.isdigit()) else (1.5 * (attempt + 1))
                time.sleep(min(delay, 10.0))
                continue
            raise
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"GET JSON failed for {url}: {last_err}")


def http_get_range_slice(
    url: str,
    start: int,
    end_inclusive: int,
    timeout: float = 15.0,
    retries: int = 2,
    max_range_bytes: int = MAX_RANGE_BYTES,
) -> bytes:
    want = end_inclusive - start + 1
    if end_inclusive + 1 > max_range_bytes:
        raise ValueError(f"Requested range end {end_inclusive} exceeds hard cap {max_range_bytes}")
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Range": f"bytes={start}-{end_inclusive}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read(want + 1)
                if len(data) > want:
                    data = data[:want]
                return data
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (401, 403, 404, 416):
                raise
            if e.code == 429 or e.code >= 500:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
        except Exception as e:
            last_err = e
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Range GET [{start}-{end_inclusive}] failed for {url}: {last_err}")


# ---------------------------------------------------------------------------
# Pure Python GGUF v2/v3 Header Parser (Partial & Streaming Safe)
# ---------------------------------------------------------------------------

class NeedMoreBytes(Exception):
    pass


class GgufBufReader:
    def __init__(self, data: bytes):
        self.data = data
        self.n = len(data)
        self.pos = 0

    def _need(self, k: int) -> None:
        if self.pos + k > self.n:
            raise NeedMoreBytes(f"need {k} bytes at {self.pos}, have {self.n}")

    def read_bytes(self, k: int) -> bytes:
        self._need(k)
        out = self.data[self.pos : self.pos + k]
        self.pos += k
        return out

    def skip(self, k: int) -> None:
        self._need(k)
        self.pos += k

    def read_u32(self) -> int:
        self._need(4)
        v = struct.unpack_from("<I", self.data, self.pos)[0]
        self.pos += 4
        return v

    def read_u64(self) -> int:
        self._need(8)
        v = struct.unpack_from("<Q", self.data, self.pos)[0]
        self.pos += 8
        return v

    def read_str(self) -> str:
        length = self.read_u64()
        if length > 16 * 1024 * 1024:
            raise ValueError(f"Implausible GGUF string length: {length}")
        raw = self.read_bytes(length)
        return raw.decode("utf-8", errors="replace")

    def skip_str(self) -> None:
        length = self.read_u64()
        if length > 16 * 1024 * 1024:
            raise ValueError(f"Implausible GGUF string length: {length}")
        self.skip(length)

    def read_val(self, vtype: int, keep: bool = True) -> Any:
        if vtype == 8:  # STRING
            if keep:
                return self.read_str()
            self.skip_str()
            return None
        if vtype == 9:  # ARRAY
            etype = self.read_u32()
            cnt = self.read_u64()
            if cnt > 20_000_000:
                raise ValueError(f"Implausible GGUF array length: {cnt}")
            if etype in GGUF_SCALAR_FMT:
                fmt, sz = GGUF_SCALAR_FMT[etype]
                byte_len = cnt * sz
                if not keep or cnt > 64:
                    self.skip(byte_len)
                    return f"<array:{cnt}>" if keep else None
                self._need(byte_len)
                vals = list(struct.unpack_from(f"<{cnt}{fmt[1]}", self.data, self.pos))
                self.pos += byte_len
                return vals
            if etype == 8:
                if not keep or cnt > 32:
                    for _ in range(cnt):
                        self.skip_str()
                    return f"<str_array:{cnt}>" if keep else None
                return [self.read_str() for _ in range(cnt)]
            vals = []
            for _ in range(cnt):
                v = self.read_val(etype, keep=keep and cnt <= 32)
                if keep and cnt <= 32:
                    vals.append(v)
            return vals if (keep and cnt <= 32) else (f"<array:{cnt}>" if keep else None)
        if vtype in GGUF_SCALAR_FMT:
            fmt, sz = GGUF_SCALAR_FMT[vtype]
            self._need(sz)
            v = struct.unpack_from(fmt, self.data, self.pos)[0]
            self.pos += sz
            return v if keep else None
        raise ValueError(f"Unknown GGUF value type: {vtype}")


def should_keep_kv(key: str) -> bool:
    if key.startswith("tokenizer.ggml.") and key not in (
        "tokenizer.ggml.model",
        "tokenizer.ggml.pre",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
    ):
        return False
    if key == "tokenizer.chat_template":
        return False
    return True


def parse_gguf_header_bytes(buf: bytes, allow_partial: bool = False) -> Dict[str, Any]:
    r = GgufBufReader(buf)
    magic = r.read_bytes(4)
    if magic != GGUF_MAGIC:
        raise ValueError(f"Not a GGUF file (magic={magic!r})")
    version = r.read_u32()
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version: {version}")
    n_tensors = r.read_u64()
    n_kv = r.read_u64()

    kv: Dict[str, Any] = {}
    all_kv_keys: List[str] = []
    truncated = False
    try:
        for _ in range(n_kv):
            key = r.read_str()
            vtype = r.read_u32()
            all_kv_keys.append(key)
            keep = should_keep_kv(key)
            val = r.read_val(vtype, keep=keep)
            if keep:
                kv[key] = val
    except NeedMoreBytes:
        if not allow_partial:
            raise
        truncated = True

    tensors: List[Dict[str, Any]] = []
    type_counts: Counter[str] = Counter()
    tensor_names: List[str] = []
    if not truncated:
        try:
            for _ in range(n_tensors):
                name = r.read_str()
                n_dims = r.read_u32()
                if n_dims > 8:
                    raise ValueError(f"Implausible n_dims={n_dims} for {name}")
                dims = [r.read_u64() for _ in range(n_dims)]
                t_type = r.read_u32()
                offset = r.read_u64()
                t_name = GGML_TYPE_NAMES.get(t_type, f"TYPE_{t_type}")
                type_counts[t_name] += 1
                tensor_names.append(name)
                tensors.append({"name": name, "dims": dims, "type": t_name, "type_id": t_type, "offset": offset})
        except NeedMoreBytes:
            if not allow_partial:
                raise
            truncated = True

    return {
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "header_end_offset": r.pos,
        "kv": kv,
        "all_kv_keys": all_kv_keys,
        "quant_type_counts": dict(type_counts.most_common()),
        "quant_types": sorted(type_counts.keys()),
        "tensor_names": tensor_names,
        "tensors_sample": tensors[:8],
        "header_truncated": truncated,
    }


def parse_local_gguf_header(path: str, max_bytes: int = MAX_RANGE_BYTES) -> Dict[str, Any]:
    with open(path, "rb") as f:
        buf = f.read(max_bytes)
    parsed = parse_gguf_header_bytes(buf, allow_partial=True)
    parsed["range_bytes_used"] = len(buf)
    parsed["total_bytes_fetched"] = len(buf)
    return parsed


def fetch_and_parse_remote_gguf_header(
    repo_id: str,
    file_path: str,
    fallback_shard_path: Optional[str] = None,
    deep_tensor_scan: bool = False,
    max_range_bytes: int = MAX_RANGE_BYTES,
) -> Dict[str, Any]:
    encoded_path = "/".join(urllib.parse.quote(seg, safe="") for seg in file_path.split("/"))
    url = f"https://huggingface.co/{repo_id}/resolve/main/{encoded_path}"

    if not deep_tensor_scan:
        buf = http_get_range_slice(url, 0, min(FIRST_RANGE_BYTES, max_range_bytes) - 1, max_range_bytes=max_range_bytes)
        parsed = parse_gguf_header_bytes(buf, allow_partial=True)
        parsed["range_bytes_used"] = len(buf)
        parsed["total_bytes_fetched"] = len(buf)
        parsed["url"] = url
        if parsed.get("header_truncated") and not parsed.get("quant_types") and fallback_shard_path:
            enc2 = "/".join(urllib.parse.quote(seg, safe="") for seg in fallback_shard_path.split("/"))
            url2 = f"https://huggingface.co/{repo_id}/resolve/main/{enc2}"
            try:
                buf2 = http_get_range_slice(url2, 0, min(FIRST_RANGE_BYTES, max_range_bytes) - 1, max_range_bytes=max_range_bytes)
                p2 = parse_gguf_header_bytes(buf2, allow_partial=True)
                if p2.get("quant_types"):
                    parsed["quant_types"] = p2["quant_types"]
                    parsed["quant_type_counts"] = p2["quant_type_counts"]
                    parsed["tensor_names"] = p2["tensor_names"]
                    parsed["shard2_probed"] = True
                    parsed["header_truncated"] = False
                    parsed["total_bytes_fetched"] += len(buf2)
            except Exception:
                pass
        return parsed

    last_err: Optional[Exception] = None
    for attempt in range(2):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Range": f"bytes=0-{max_range_bytes - 1}",
            },
        )
        buf_ba = bytearray()
        parsed = None
        try:
            with urllib.request.urlopen(req, timeout=25.0) as resp:
                while len(buf_ba) < max_range_bytes:
                    chunk = resp.read(262144)
                    if not chunk:
                        break
                    buf_ba.extend(chunk)
                    if len(buf_ba) > max_range_bytes:
                        del buf_ba[max_range_bytes:]
                    try:
                        parsed = parse_gguf_header_bytes(bytes(buf_ba), allow_partial=False)
                        break
                    except NeedMoreBytes:
                        continue
            if parsed is None:
                parsed = parse_gguf_header_bytes(bytes(buf_ba), allow_partial=True)
            parsed["range_bytes_used"] = len(buf_ba)
            parsed["total_bytes_fetched"] = len(buf_ba)
            parsed["url"] = url
            return parsed
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Deep streaming Range failed for {url}: {last_err}")


def extract_arch_metadata(parsed: Dict[str, Any]) -> Dict[str, Any]:
    kv = parsed.get("kv", {})
    all_keys = parsed.get("all_kv_keys", [])
    arch = str(kv.get("general.architecture", "unknown"))
    p = f"{arch}."

    def g(suffix: str, default: Any = None) -> Any:
        return kv.get(p + suffix, default)

    t_names = parsed.get("tensor_names", [])
    t_set_str = " ".join(t_names[:500])
    has_ssm = any(k.startswith(p + "ssm.") for k in all_keys) or ("ssm_" in t_set_str)
    has_gdn = any("ssm_alpha" in n or "ssm_beta" in n for n in t_names)
    has_shortconv = any(k.startswith(p + "shortconv.") for k in all_keys) or any("shortconv" in n for n in t_names)
    has_mla = (g("attention.kv_lora_rank", 0) or 0) > 0 or any("attn_kv_a_mqa" in n or "attn_kv_b" in n for n in t_names)
    has_deepstack = (g("n_deepstack_layers", 0) or 0) > 0 or any("deepstack" in k for k in all_keys)
    has_ple = (
        (g("embedding_length_per_layer_input", 0) or 0) > 0
        or any("per_layer" in k or "ple." in k for k in all_keys)
        or any("per_layer" in n or "inp_gate" in n for n in t_names)
    )
    has_hc = (g("hyper_connection.count", 0) or 0) > 0 or any("hc_" in n for n in t_names)
    has_qsa = (g("attention.indexer.head_count", 0) or 0) > 0 or any("indexer" in n for n in t_names)
    has_nextn = (g("nextn_predict_layers", 0) or 0) > 0 or any("nextn" in n for n in t_names)
    has_qkv_merged = any("attn_qkv.weight" in n for n in t_names)
    has_qkv_bias = any("attn_q.bias" in n or "attn_qkv.bias" in n for n in t_names)
    has_qk_norm = any("attn_q_norm.weight" in n or "attn_k_norm.weight" in n for n in t_names)
    has_post_norm = any("post_attention_norm" in n or "post_ffw_norm" in n for n in t_names)
    has_sinks = any("attn_sinks" in n for n in t_names)
    has_shared_exp = (g("expert_shared_count", 0) or 0) > 0 or any("shexp" in n for n in t_names)
    has_swa = (g("attention.sliding_window", 0) or 0) > 0
    has_softcap = (
        (g("final_logit_softcapping", 0.0) or 0.0) > 0.0
        or (g("attn_logit_softcapping", 0.0) or 0.0) > 0.0
    )

    rope_keys = {k[len(p) :]: kv[k] for k in kv if k.startswith(p + "rope.")}
    ssm_keys = {k[len(p) :]: kv[k] for k in kv if k.startswith(p + "ssm.")}

    ftype_id = kv.get("general.file_type")
    ftype_name = LLAMA_FTYPE_NAMES.get(ftype_id, f"FTYPE_{ftype_id}") if isinstance(ftype_id, int) else None
    q_types = list(parsed.get("quant_types", []))
    q_inferred = False
    if not q_types and ftype_name and ftype_name in FTYPE_TO_BASE_GGML_TYPES:
        q_types = list(FTYPE_TO_BASE_GGML_TYPES[ftype_name])
        q_inferred = True

    return {
        "architecture": arch,
        "general_name": kv.get("general.name"),
        "general_type": kv.get("general.type"),
        "general_file_type": ftype_name,
        "block_count": g("block_count"),
        "context_length": g("context_length"),
        "embedding_length": g("embedding_length"),
        "feed_forward_length": g("feed_forward_length"),
        "expert_feed_forward_length": g("expert_feed_forward_length"),
        "head_count": g("attention.head_count"),
        "head_count_kv": g("attention.head_count_kv"),
        "key_length": g("attention.key_length"),
        "value_length": g("attention.value_length"),
        "expert_count": g("expert_count"),
        "expert_used_count": g("expert_used_count"),
        "expert_shared_count": g("expert_shared_count"),
        "sliding_window": g("attention.sliding_window"),
        "pooling_type": g("pooling_type"),
        "hidden_act": g("hidden_act"),
        "attn_logit_softcapping": g("attn_logit_softcapping"),
        "final_logit_softcapping": g("final_logit_softcapping"),
        "full_attention_interval": g("full_attention_interval"),
        "rope": rope_keys,
        "ssm": ssm_keys,
        "features": {
            "ssm": has_ssm,
            "gdn": has_gdn,
            "shortconv": has_shortconv,
            "mla": has_mla,
            "deepstack": has_deepstack,
            "ple": has_ple,
            "hyper_connection": has_hc,
            "qsa_indexer": has_qsa,
            "nextn": has_nextn,
            "qkv_merged": has_qkv_merged,
            "qkv_bias": has_qkv_bias,
            "qk_norm": has_qk_norm,
            "post_norm": has_post_norm,
            "attn_sinks": has_sinks,
            "shared_expert": has_shared_exp,
            "sliding_window": has_swa,
            "softcap": has_softcap,
        },
        "quant_types": q_types,
        "quant_types_inferred_from_ftype": q_inferred,
        "quant_type_counts": parsed.get("quant_type_counts", {}),
        "n_tensors": parsed.get("n_tensors", 0),
        "range_bytes_used": parsed.get("range_bytes_used", 0),
        "total_bytes_fetched": parsed.get("total_bytes_fetched", 0),
    }


def extract_mmproj_metadata(parsed: Dict[str, Any]) -> Dict[str, Any]:
    kv = parsed.get("kv", {})
    v_proj = kv.get("clip.vision.projector_type")
    a_proj = kv.get("clip.audio.projector_type")
    g_proj = kv.get("clip.gen.audio.projector_type")
    proj = kv.get("clip.projector_type") or v_proj or a_proj or g_proj or "unknown"
    return {
        "projector_type": proj,
        "vision_projector_type": v_proj,
        "audio_projector_type": a_proj,
        "has_vision_encoder": kv.get("clip.has_vision_encoder"),
        "has_audio_encoder": kv.get("clip.has_audio_encoder"),
        "vision_block_count": kv.get("clip.vision.block_count"),
        "vision_embedding_length": kv.get("clip.vision.embedding_length"),
        "vision_projection_dim": kv.get("clip.vision.projection_dim"),
        "vision_patch_size": kv.get("clip.vision.patch_size"),
        "vision_image_size": kv.get("clip.vision.image_size"),
        "audio_block_count": kv.get("clip.audio.block_count"),
        "audio_embedding_length": kv.get("clip.audio.embedding_length"),
        "quant_types": parsed.get("quant_types", []),
        "quant_type_counts": parsed.get("quant_type_counts", {}),
        "n_tensors": parsed.get("n_tensors", 0),
        "range_bytes_used": parsed.get("range_bytes_used", 0),
        "total_bytes_fetched": parsed.get("total_bytes_fetched", 0),
    }


# ---------------------------------------------------------------------------
# File Selector & Size Tiering
# ---------------------------------------------------------------------------

def score_main_gguf(name: str, size_bytes: int) -> Tuple[int, float]:
    base = os.path.basename(name)
    prio = 60
    for pat, p in QUANT_PREFERENCE:
        if pat.search(base) or pat.search(name):
            prio = p
            break
    gb = size_bytes / (1024 ** 3)
    size_penalty = 0 if gb <= 28.0 else 45
    return (prio + size_penalty, abs(gb - 6.0))


def score_mmproj_gguf(name: str) -> int:
    base = os.path.basename(name)
    for pat, p in MMPROJ_PREFERENCE:
        if pat.search(base):
            return p
    return 60


def select_repo_gguf_files(tree: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], int]:
    ggufs = []
    for item in tree:
        if item.get("type") != "file":
            continue
        path = item.get("path", "")
        if not path.lower().endswith(".gguf"):
            continue
        size = int((item.get("lfs") or {}).get("size") or item.get("size") or 0)
        ggufs.append({"path": path, "size": size})

    if not ggufs:
        return None, None, 0

    mmprojs = [g for g in ggufs if "mmproj" in os.path.basename(g["path"]).lower()]
    mains_raw = [g for g in ggufs if not AUX_GGUF_RE.search(g["path"])]
    if not mains_raw:
        mains_raw = [g for g in ggufs if "mmproj" not in os.path.basename(g["path"]).lower()]
    if not mains_raw:
        mains_raw = ggufs

    grouped: List[Dict[str, Any]] = []
    shards: Dict[str, List[Tuple[int, int, Dict[str, Any]]]] = defaultdict(list)
    for g in mains_raw:
        m = SHARD_RE.match(g["path"])
        if m:
            prefix, idx, total = m.group(1), int(m.group(2)), int(m.group(3))
            shards[prefix].append((idx, total, g))
        else:
            grouped.append({
                "probe_path": g["path"],
                "display_name": os.path.basename(g["path"]),
                "total_bytes": g["size"],
                "n_shards": 1,
            })

    for prefix, items in shards.items():
        items.sort(key=lambda x: x[0])
        total_bytes = sum(x[2]["size"] for x in items)
        first = items[0][2]
        second = items[1][2] if len(items) >= 2 else None
        grouped.append({
            "probe_path": first["path"],
            "fallback_shard_path": second["path"] if second else None,
            "display_name": os.path.basename(prefix) + f" ({len(items)} shards)",
            "total_bytes": total_bytes,
            "n_shards": len(items),
        })

    grouped.sort(key=lambda x: score_main_gguf(x["probe_path"], x["total_bytes"]))
    chosen_main = grouped[0] if grouped else None

    chosen_mmproj = None
    if mmprojs:
        mmprojs.sort(key=lambda x: (score_mmproj_gguf(x["path"]), x["size"]))
        chosen_mmproj = {
            "probe_path": mmprojs[0]["path"],
            "display_name": os.path.basename(mmprojs[0]["path"]),
            "total_bytes": mmprojs[0]["size"],
        }

    return chosen_main, chosen_mmproj, len(ggufs)


def classify_size_tier(total_bytes: int) -> str:
    gib = total_bytes / (1024 ** 3)
    if gib <= 12.0:
        return "<=12GiB (32GB EVB friendly)"
    if gib <= 28.0:
        return "12-28GiB (64GB EVB friendly)"
    return ">28GiB (exceeds single-EVB ION)"


def classify_model_category(name_hint: str, meta: Dict[str, Any], has_mmproj: bool, tags: Sequence[str]) -> str:
    low = (name_hint + " " + str(meta.get("general_name") or "") + " " + " ".join(tags)).lower()
    arch = str(meta.get("architecture") or "").lower()
    pool = meta.get("pooling_type")
    if (
        "embed" in low or "rerank" in low or "bge" in low
        or "bert" in arch
        or (isinstance(pool, int) and pool in (1, 2, 3, 4))
    ):
        return "Embedding/Reranker"
    if arch in ("whisper", "moshi", "kokoro", "wavtokenizer-dec"):
        return "Audio/TTS/ASR"
    if has_mmproj or arch in ("qwen2vl", "qwen3vl", "qwen3vlmoe", "cogvlm"):
        return "VLM (Multimodal)"
    if (meta.get("expert_count") or 0) > 1 or "moe" in arch:
        return "Sparse MoE"
    return "Dense Chat/Instruct"


# ---------------------------------------------------------------------------
# Source Parsing: Upstream llama.cpp Registry & cv84x6-gguf-jit Quant Support
# ---------------------------------------------------------------------------

def parse_llama_cpp_registry(llama_cpp_dir: str) -> Tuple[Set[str], Set[str]]:
    archs: Set[str] = set()
    projs: Set[str] = set()
    if not llama_cpp_dir:
        return archs, projs
    arch_cpp = os.path.join(llama_cpp_dir, "src", "llama-arch.cpp")
    if os.path.exists(arch_cpp):
        with open(arch_cpp, "r", encoding="utf-8", errors="replace") as f:
            txt = f.read()
        m = re.search(r"LLM_ARCH_NAMES\s*=\s*\{(.*?)\};", txt, re.S)
        if m:
            for am in re.finditer(r'\{\s*LLM_ARCH_[A-Z0-9_]+\s*,\s*"([^"]+)"\s*\}', m.group(1)):
                if am.group(1) != "(unknown)":
                    archs.add(am.group(1))
    mtmd_h = os.path.join(llama_cpp_dir, "tools", "mtmd", "mtmd-impl.h")
    if os.path.exists(mtmd_h):
        with open(mtmd_h, "r", encoding="utf-8", errors="replace") as f:
            txt = f.read()
        m = re.search(r"PROJECTOR_TYPE_NAMES\s*=\s*\{(.*?)\};", txt, re.S)
        if m:
            for pm in re.finditer(r'\{\s*PROJECTOR_TYPE_[A-Z0-9_]+\s*,\s*"([^"]+)"\s*\}', m.group(1)):
                projs.add(pm.group(1))
    return archs, projs


def parse_cv84x6_quant_support(cv84x6_repo_dir: str) -> Tuple[Set[str], Set[str]]:
    supported = set(DEFAULT_CV84X6_SUPPORTED_QUANT_TYPES)
    repackable = set(DEFAULT_CV84X6_REPACKABLE_QUANT_TYPES)
    if not cv84x6_repo_dir:
        return supported, repackable
    plan_cpp = os.path.join(cv84x6_repo_dir, "src", "ggml_graph_plan.cpp")
    if os.path.exists(plan_cpp):
        with open(plan_cpp, "r", encoding="utf-8", errors="replace") as f:
            txt = f.read()
        m1 = re.search(r"is_supported_mm_weight_type\([^)]*\)\s*\{(.*?)\}", txt, re.S)
        if m1:
            found = set(re.findall(r"GGML_TYPE_([A-Z0-9_]+)", m1.group(1)))
            if found:
                supported = found
        m2 = re.search(r"is_quantized_mm_weight\([^)]*\)\s*\{(.*?)\}", txt, re.S)
        if m2:
            found = set(re.findall(r"GGML_TYPE_([A-Z0-9_]+)", m2.group(1)))
            if found:
                repackable = found
    return supported, repackable


# ---------------------------------------------------------------------------
# Live Host Probes (Optional: test-llama-archs, Q8_0 fusion, test-mtmd-model)
# ---------------------------------------------------------------------------

STATS_RE = re.compile(
    r"\[cv84x6-ggml-stats\]\s+graphs=(\d+)\s+llm_fused=(\d+)\s+mtp_fused=(\d+)\s+vit_fused=(\d+)\s+fallback=(\d+)"
)


def parse_stats_lines(text: str) -> Dict[str, int]:
    agg = {"graphs": 0, "llm_fused": 0, "mtp_fused": 0, "vit_fused": 0, "fallback": 0}
    for m in STATS_RE.finditer(text):
        agg["graphs"] += int(m.group(1))
        agg["llm_fused"] += int(m.group(2))
        agg["mtp_fused"] += int(m.group(3))
        agg["vit_fused"] += int(m.group(4))
        agg["fallback"] += int(m.group(5))
    return agg


def probe_arch_on_host(
    arch: str,
    llama_build_dir: str,
    backend_so: str,
    tmp_dir: str,
) -> Dict[str, Any]:
    bin_dir = os.path.join(llama_build_dir, "bin")
    test_archs = os.path.join(bin_dir, "test-llama-archs")
    quantize_bin = os.path.join(bin_dir, "llama-quantize")
    comp_bin = os.path.join(bin_dir, "llama-completion")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    env["GGML_BACKEND_PATH"] = backend_so
    env["CV84X6_GGML_STATS"] = "1"
    env["CV84X6_GGML_DEBUG"] = "1"
    env["TMPDIR"] = tmp_dir

    result: Dict[str, Any] = {
        "arch": arch,
        "raw_test_llama_archs": None,
        "q8_fusion_probes": [],
        "any_q8_fused": False,
        "unsupported_ops_observed": [],
    }

    if not (os.path.exists(test_archs) and os.path.exists(backend_so)):
        result["error"] = "missing host test binaries or libggml-cv84x6.so"
        return result

    try:
        p = subprocess.run(
            [test_archs, "-b", "CV84X6", "-a", f"^{re.escape(arch)}$", "-s", "42"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
        )
        out = p.stdout
        stats = parse_stats_lines(out)
        unsupported_ops = sorted(set(re.findall(r"supports_op=false op=([A-Z0-9_]+)", out)))
        nmse_matches = re.findall(r"(OK|FAIL|SKIP)\s*\(([^)]+)\)", out)
        result["raw_test_llama_archs"] = {
            "returncode": p.returncode,
            "stats": stats,
            "nmse_samples": [f"{a}({b})" for a, b in nmse_matches[:4]],
            "skipped": "SKIP" in out and "executed" not in out,
            "unsupported_ops": unsupported_ops,
        }
    except subprocess.TimeoutExpired:
        result["raw_test_llama_archs"] = {"error": "timeout"}
    except Exception as e:
        result["raw_test_llama_archs"] = {"error": str(e)}

    if os.path.exists(quantize_bin) and os.path.exists(comp_bin):
        arch_dir = os.path.join(tmp_dir, re.sub(r"[^a-zA-Z0-9_.-]", "_", arch))
        os.makedirs(arch_dir, exist_ok=True)
        try:
            subprocess.run(
                [test_archs, "-a", f"^{re.escape(arch)}$", "-s", "42", "-o", arch_dir],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=45,
            )
            exported = sorted(
                os.path.join(arch_dir, f)
                for f in os.listdir(arch_dir)
                if f.endswith(".gguf") and not f.endswith("-q8.gguf")
            )
            all_unsup: Set[str] = set()
            for fpath in exported:
                variant = os.path.basename(fpath).replace(".gguf", "")
                qpath = fpath.replace(".gguf", "-q8.gguf")
                qp = subprocess.run(
                    [quantize_bin, "--allow-requantize", fpath, qpath, "Q8_0"],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=30,
                )
                if qp.returncode != 0 or not os.path.exists(qpath):
                    result["q8_fusion_probes"].append({"variant": variant, "error": "quantize_failed"})
                    continue
                cp = subprocess.run(
                    [comp_bin, "-m", qpath, "-ngl", "99", "-fa", "on", "-n", "2", "-p", "hi", "--no-warmup", "-c", "256"],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=45,
                )
                cout = cp.stdout
                cstats = parse_stats_lines(cout)
                unsup = sorted(set(re.findall(r"supports_op=false op=([A-Z0-9_]+)", cout)))
                all_unsup.update(unsup)
                fb_lines = re.findall(r"fallback graph compute: n_nodes=(\d+) last_op=([A-Z0-9_]+)", cout)
                fused_ok = cstats["llm_fused"] > 0 and cstats["fallback"] == 0
                if fused_ok:
                    result["any_q8_fused"] = True
                result["q8_fusion_probes"].append({
                    "variant": variant,
                    "returncode": cp.returncode,
                    "stats": cstats,
                    "fused_zero_fallback": fused_ok,
                    "unsupported_ops": unsup,
                    "fallback_graphs": [f"n_nodes={n},last_op={op}" for n, op in fb_lines[:3]],
                })
                for p_rm in (qpath, fpath):
                    try:
                        os.remove(p_rm)
                    except OSError:
                        pass
            result["unsupported_ops_observed"] = sorted(all_unsup)
        except Exception as e:
            result["q8_probe_error"] = str(e)

    return result


def probe_projector_on_host(proj: str, llama_build_dir: str, backend_so: str) -> Dict[str, Any]:
    bin_dir = os.path.join(llama_build_dir, "bin")
    test_mtmd = os.path.join(bin_dir, "test-mtmd-model")
    if not (os.path.exists(test_mtmd) and os.path.exists(backend_so)):
        return {"error": "missing test-mtmd-model or backend"}
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    env["GGML_BACKEND_PATH"] = backend_so
    env["CV84X6_GGML_STATS"] = "1"
    try:
        p = subprocess.run(
            [test_mtmd, "-v", "-s", "42", "-p", f"^{re.escape(proj)}$"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
        )
        out = p.stdout
        stats = parse_stats_lines(out)
        unsup = sorted(set(re.findall(r"list of unsupported ops.*?\n((?:\s+[A-Z0-9_]+:.*\n)+)", out)))
        status = (
            "CRASH"
            if (p.returncode < 0 or p.returncode >= 128)
            else ("OK" if "1 OK, 0 FAIL" in out else ("FAIL" if "FAIL" in out else ("SKIP/NOT_COVERED" if "not covered" in out else "UNKNOWN")))
        )
        return {
            "projector": proj,
            "returncode": p.returncode,
            "status": status,
            "stats": stats,
            "non_finite": "NON-FINITE" in out,
            "unsupported_ops_hint": unsup[:3],
        }
    except subprocess.TimeoutExpired:
        return {"projector": proj, "status": "TIMEOUT"}
    except Exception as e:
        return {"projector": proj, "error": str(e)}


# ---------------------------------------------------------------------------
# Generic Structural Compatibility Classifier
# ---------------------------------------------------------------------------

KNOWN_PUBLIC_FUSED_LLM_ARCHS: Set[str] = {
    "llama", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "qwen35", "qwen35moe",
    "qwen2vl", "qwen3vl", "qwen3vlmoe", "qwen4exp", "olmoe", "internlm2",
    "baichuan", "mistral3", "olmo2", "nanbeige", "minicpm5_moe",
}

KNOWN_PUBLIC_FUSED_PROJECTORS: Set[str] = {
    "qwen2vl_merger", "qwen2.5vl_merger", "qwen3vl_merger", "gemma4v", "gemma4uv",
}


def diagnose_arch_family(
    arch: str,
    proj: Optional[str],
    family_info: Dict[str, Any],
    llama_archs: Set[str],
    llama_projs: Set[str],
    cv84x6_supported_quants: Set[str],
    host_probe: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    in_llama_cpp = (not llama_archs) or (arch in llama_archs)
    proj_in_llama_cpp = (proj is None) or (not llama_projs) or (proj in llama_projs)

    feats = family_info.get("features_union", {})
    quants = set(family_info.get("quant_types_union", []))
    unsupported_quants = sorted(q for q in quants if q not in cv84x6_supported_quants)
    min_gib = family_info.get("min_size_gib", 0.0)
    all_over_28g = min_gib > 28.0

    q8_fused = bool(host_probe and host_probe.get("any_q8_fused"))
    unsup_ops = (host_probe or {}).get("unsupported_ops_observed", [])

    gaps: List[str] = []
    tier = "YELLOW_PRIMITIVE_GAP"
    reason = ""

    if llama_archs and not in_llama_cpp:
        tier = "RED_STRUCTURAL_OR_HW_OR_UPSTREAM"
        gaps.append(f"architecture '{arch}' not registered in local llama.cpp")
        reason = "Requires upstream llama.cpp update"
    elif proj and llama_projs and not proj_in_llama_cpp:
        tier = "RED_STRUCTURAL_OR_HW_OR_UPSTREAM"
        gaps.append(f"projector '{proj}' not registered in local llama.cpp mtmd")
        reason = "Multimodal projector requires upstream llama.cpp update"
    elif arch in ("whisper", "moshi", "kokoro", "wavtokenizer-dec"):
        tier = "RED_STRUCTURAL_OR_HW_OR_UPSTREAM"
        gaps.append(f"audio/speech encoder-decoder graph ({arch})")
        reason = "Non-LLM audio/speech topology"
    elif feats.get("mla") or arch in ("deepseek2",):
        tier = "RED_STRUCTURAL_OR_HW_OR_UPSTREAM"
        gaps.append("Multi-Head Latent Attention (kv_lora_rank compressed KV)")
        reason = "MLA compressed-KV attention gap" + (" + >28 GiB ION" if all_over_28g else "")
    elif arch in ("mamba", "mamba2", "jamba", "rwkv6", "rwkv7"):
        tier = "RED_STRUCTURAL_OR_HW_OR_UPSTREAM"
        gaps.append("SSM_SCAN / WKV recurrent scan kernel not in JIT")
        reason = "Recurrent SSM_SCAN / RWKV topology gap"
    elif arch == "bitnet":
        tier = "RED_STRUCTURAL_OR_HW_OR_UPSTREAM"
        gaps.append("Ternary TQ1_0/TQ2_0 weight pipeline")
        reason = "Ternary quantization pipeline gap"
    elif q8_fused or arch in KNOWN_PUBLIC_FUSED_LLM_ARCHS:
        proj_native = (proj is None) or (proj in KNOWN_PUBLIC_FUSED_PROJECTORS)
        if all_over_28g:
            tier = "RED_STRUCTURAL_OR_HW_OR_UPSTREAM"
            gaps.append(f"min representative file {min_gib:.1f} GiB > 28 GiB single-device ION limit")
            reason = "Natively fused architecture, but representative weight exceeds 28 GiB ION"
        elif not proj_native:
            tier = "YELLOW_PRIMITIVE_GAP"
            gaps.append(f"LLM backbone natively fused; projector '{proj}' not yet matched by ViT fusion")
            reason = f"Text backbone fused; vision projector '{proj}' needs ViT matcher coverage"
        elif unsupported_quants and all(q in unsupported_quants for q in quants if q not in ("F32", "F16", "BF16")):
            tier = "YELLOW_PRIMITIVE_GAP"
            gaps.append(f"natively fused arch, but quant types {unsupported_quants} not in repacker")
            reason = f"Natively fused arch; unsupported weight quant format {unsupported_quants}"
        else:
            tier = "GREEN_NATIVE_FUSED"
            if unsupported_quants:
                gaps.append(f"secondary tensors use {unsupported_quants}")
            reason = "Natively fused (fallback=0)" + (f" + fused ViT ({proj})" if proj else "")
    else:
        extra = []
        if "bert" in arch:
            extra.append("bidirectional non-causal attention + LayerNorm + pooling")
        if feats.get("shortconv"):
            extra.append("gated shortconv (SSM_CONV)")
        if feats.get("softcap"):
            extra.append("logit_softcapping")
        if feats.get("sliding_window"):
            extra.append("sliding_window_attention")
        if feats.get("post_norm"):
            extra.append("post_norm_sandwich")
        if feats.get("attn_sinks"):
            extra.append("attention_sinks")
        if feats.get("qkv_merged"):
            extra.append("merged_qkv")
        if unsup_ops:
            extra.append("unsupported_ops=" + ",".join(unsup_ops))
        if extra:
            gaps.append("topology primitives needed: " + ", ".join(extra))
        if all_over_28g:
            tier = "RED_STRUCTURAL_OR_HW_OR_UPSTREAM"
            reason = "Unmatched topology and exceeds 28 GiB single-device ION"
        else:
            tier = "YELLOW_PRIMITIVE_GAP"
            reason = f"Unmatched topology variant ({arch})"

    if all_over_28g and tier == "YELLOW_PRIMITIVE_GAP":
        gaps.append(f"NOTE: min representative size {min_gib:.1f} GiB > 28 GiB single-device ION")

    if unsupported_quants and not any(q in " ".join(gaps) for q in unsupported_quants):
        gaps.append(f"unrepacked quant types observed: {unsupported_quants}")

    return {
        "tier": tier,
        "in_llama_cpp": in_llama_cpp,
        "projector_in_llama_cpp": proj_in_llama_cpp,
        "q8_host_fused_zero_fallback": q8_fused,
        "unsupported_quant_types": unsupported_quants,
        "unsupported_ops_observed": unsup_ops,
        "gaps": gaps,
        "summary_reason": reason,
    }


# ---------------------------------------------------------------------------
# Online & Offline Inspection Pipelines
# ---------------------------------------------------------------------------

def fetch_hf_candidate_repos(limit_downloads: int, limit_trending: int) -> List[Dict[str, Any]]:
    queries = [
        ("downloads", f"https://huggingface.co/api/models?filter=gguf&sort=downloads&direction=-1&limit={limit_downloads}"),
        ("trending", f"https://huggingface.co/api/models?filter=gguf&sort=trendingScore&direction=-1&limit={limit_trending}"),
        ("embedding_dl", "https://huggingface.co/api/models?filter=gguf&search=embedding&sort=downloads&direction=-1&limit=25"),
        ("reranker_dl", "https://huggingface.co/api/models?filter=gguf&search=reranker&sort=downloads&direction=-1&limit=15"),
        ("vlm_dl", "https://huggingface.co/api/models?filter=gguf&search=VL&sort=downloads&direction=-1&limit=25"),
    ]
    merged: Dict[str, Dict[str, Any]] = {}
    for src, url in queries:
        try:
            items = http_get_json(url, timeout=25.0)
        except Exception as e:
            print(f"[warn] query {src} failed: {e}", file=sys.stderr)
            continue
        for rank, m in enumerate(items, 1):
            rid = m.get("id")
            if not rid or m.get("private") or m.get("gated"):
                continue
            if rid not in merged:
                merged[rid] = {
                    "id": rid,
                    "downloads": int(m.get("downloads") or 0),
                    "likes": int(m.get("likes") or 0),
                    "trendingScore": float(m.get("trendingScore") or 0.0),
                    "tags": list(m.get("tags") or []),
                    "sources": [f"{src}#{rank}"],
                }
            else:
                cur = merged[rid]
                cur["downloads"] = max(cur["downloads"], int(m.get("downloads") or 0))
                cur["trendingScore"] = max(cur["trendingScore"], float(m.get("trendingScore") or 0.0))
                cur["sources"].append(f"{src}#{rank}")

    out = list(merged.values())
    out.sort(key=lambda x: (x["downloads"] + x["trendingScore"] * 5000.0), reverse=True)
    return out


def inspect_single_repo(repo: Dict[str, Any], max_range_bytes: int = MAX_RANGE_BYTES) -> Dict[str, Any]:
    rid = repo["id"]
    rec: Dict[str, Any] = {
        "repo_id": rid,
        "downloads": repo["downloads"],
        "likes": repo["likes"],
        "trendingScore": repo["trendingScore"],
        "sources": repo["sources"],
        "status": "ok",
    }
    try:
        tree_url = f"https://huggingface.co/api/models/{rid}/tree/main?recursive=true"
        tree = http_get_json(tree_url, timeout=20.0)
    except Exception as e:
        rec["status"] = f"tree_error:{e}"
        return rec

    main_file, mmproj_file, n_gguf = select_repo_gguf_files(tree)
    rec["n_gguf_files"] = n_gguf
    if not main_file:
        rec["status"] = "no_gguf_files"
        return rec

    rec["main_file"] = main_file
    rec["mmproj_file"] = mmproj_file
    total_bytes = main_file["total_bytes"] + (mmproj_file["total_bytes"] if mmproj_file else 0)
    rec["total_size_bytes"] = total_bytes
    rec["total_size_gib"] = round(total_bytes / (1024 ** 3), 3)
    rec["size_tier"] = classify_size_tier(total_bytes)

    try:
        parsed_main = fetch_and_parse_remote_gguf_header(
            rid,
            main_file["probe_path"],
            fallback_shard_path=main_file.get("fallback_shard_path"),
            max_range_bytes=max_range_bytes,
        )
        if not parsed_main.get("kv", {}).get("general.architecture"):
            rec["status"] = "header_error:missing_general_architecture"
            rec["bytes_fetched"] = parsed_main.get("total_bytes_fetched", 0)
            return rec
        meta = extract_arch_metadata(parsed_main)
        meta["header_truncated_at_cap"] = bool(parsed_main.get("header_truncated"))
        rec["gguf_meta"] = meta
    except Exception as e:
        rec["status"] = f"parse_error:{e}"
        return rec

    mmproj_meta = None
    if mmproj_file:
        try:
            parsed_mm = fetch_and_parse_remote_gguf_header(
                rid, mmproj_file["probe_path"], max_range_bytes=max_range_bytes
            )
            if not parsed_mm.get("header_truncated") and "error" not in parsed_mm:
                mmproj_meta = extract_mmproj_metadata(parsed_mm)
                rec["mmproj_meta"] = mmproj_meta
        except Exception as e:
            rec["mmproj_error"] = str(e)

    rec["bytes_fetched"] = meta.get("total_bytes_fetched", 0) + (
        mmproj_meta.get("total_bytes_fetched", 0) if mmproj_meta else 0
    )
    rec["category"] = classify_model_category(rid, meta, mmproj_file is not None, repo.get("tags", []))
    return rec


def inspect_local_gguf(path: str, max_range_bytes: int = MAX_RANGE_BYTES) -> Dict[str, Any]:
    abs_path = os.path.abspath(path)
    size_bytes = os.path.getsize(abs_path)
    parsed = parse_local_gguf_header(abs_path, max_bytes=max_range_bytes)
    kv = parsed.get("kv", {})
    is_clip = kv.get("general.architecture") == "clip" or any(
        k.startswith("clip.") for k in parsed.get("all_kv_keys", [])
    )
    rec: Dict[str, Any] = {
        "repo_id": os.path.basename(abs_path),
        "downloads": 0,
        "likes": 0,
        "trendingScore": 0.0,
        "sources": ["local"],
        "status": "ok",
        "main_file": {
            "probe_path": os.path.basename(abs_path),
            "display_name": os.path.basename(abs_path),
            "total_bytes": size_bytes,
            "n_shards": 1,
        },
        "mmproj_file": None,
        "total_size_bytes": size_bytes,
        "total_size_gib": round(size_bytes / (1024 ** 3), 3),
        "size_tier": classify_size_tier(size_bytes),
        "bytes_fetched": parsed.get("total_bytes_fetched", 0),
    }
    if is_clip:
        rec["mmproj_meta"] = extract_mmproj_metadata(parsed)
        rec["gguf_meta"] = {
            "architecture": "clip",
            "features": {},
            "quant_types": parsed.get("quant_types", []),
            "quant_type_counts": parsed.get("quant_type_counts", {}),
            "n_tensors": parsed.get("n_tensors", 0),
            "range_bytes_used": parsed.get("range_bytes_used", 0),
            "total_bytes_fetched": parsed.get("total_bytes_fetched", 0),
        }
        rec["category"] = "VLM (Multimodal)"
    else:
        meta = extract_arch_metadata(parsed)
        meta["header_truncated_at_cap"] = bool(parsed.get("header_truncated"))
        rec["gguf_meta"] = meta
        rec["category"] = classify_model_category(os.path.basename(abs_path), meta, False, [])
    return rec


def build_arg_parser() -> argparse.ArgumentParser:
    default_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(
        description="CV84X6 GGUF Compatibility Radar (Pure Python 3 Stdlib; offline & HTTP-Range online modes)"
    )
    ap.add_argument(
        "--local-gguf",
        action="append",
        default=[],
        help="Offline mode: inspect one or more local .gguf files (repeatable; skips HuggingFace network calls)",
    )
    ap.add_argument("--limit-downloads", type=int, default=50, help="Online mode: top N HF repos by downloads")
    ap.add_argument("--limit-trending", type=int, default=50, help="Online mode: top N HF repos by trendingScore")
    ap.add_argument("--max-repos", type=int, default=100, help="Online mode: cap total repos inspected")
    ap.add_argument("--workers", type=int, default=4, help="Online mode: HTTP concurrency (default: 4)")
    ap.add_argument(
        "--max-range-mib",
        type=int,
        default=8,
        help="Hard per-file HTTP Range / local header read cap in MiB (default: 8)",
    )
    ap.add_argument("--llama-cpp-dir", default="", help="Optional path to upstream llama.cpp source tree")
    ap.add_argument(
        "--cv84x6-repo-dir",
        default=default_repo,
        help="Path to cv84x6-gguf-jit repo root for quant-support parsing",
    )
    ap.add_argument("--llama-build-dir", default="", help="Optional path to built upstream llama.cpp (with tests)")
    ap.add_argument("--backend-so", default="", help="Optional path to host libggml-cv84x6.so for live probes")
    ap.add_argument("--skip-host-probes", action="store_true", help="Skip live host binary probes")
    ap.add_argument("--out-json", default="", help="Output JSON report path (prints summary to stdout if omitted)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    max_range_bytes = max(1, args.max_range_mib) * 1024 * 1024

    t_start = time.time()
    llama_archs, llama_projs = parse_llama_cpp_registry(args.llama_cpp_dir)
    cv_sup_quants, cv_repack_quants = parse_cv84x6_quant_support(args.cv84x6_repo_dir)

    repos_inspected: List[Dict[str, Any]] = []
    if args.local_gguf:
        for gpath in args.local_gguf:
            if not os.path.isfile(gpath):
                print(f"ERROR: local GGUF file not found: {gpath}", file=sys.stderr)
                return 2
            repos_inspected.append(inspect_local_gguf(gpath, max_range_bytes=max_range_bytes))
        candidates_count = len(repos_inspected)
    else:
        candidates = fetch_hf_candidate_repos(args.limit_downloads, args.limit_trending)[: args.max_repos]
        candidates_count = len(candidates)
        print(
            f"[radar] Inspecting {candidates_count} public non-gated repos via HTTP Range headers (cap={args.max_range_mib} MiB) ...",
            file=sys.stderr,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(inspect_single_repo, r, max_range_bytes) for r in candidates]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                repos_inspected.append(fut.result())
                if idx % 10 == 0 or idx == candidates_count:
                    ok_n = sum(1 for r in repos_inspected if r["status"] == "ok")
                    print(f"[radar] Progress: {idx}/{candidates_count} repos ({ok_n} parsed OK)", file=sys.stderr, flush=True)

    ok_repos = [r for r in repos_inspected if r["status"] == "ok"]
    ok_repos.sort(key=lambda x: (x["downloads"], x["trendingScore"]), reverse=True)

    families_map: Dict[Tuple[str, Optional[str]], List[Dict[str, Any]]] = defaultdict(list)
    for r in ok_repos:
        arch = r["gguf_meta"]["architecture"]
        proj = r.get("mmproj_meta", {}).get("projector_type")
        families_map[(arch, proj)].append(r)

    # Pass 2 (online only): streaming tensor-info scan up to cap for representative repos truncated in Pass 1
    if not args.local_gguf:
        deep_targets: List[Dict[str, Any]] = []
        for items in families_map.values():
            items.sort(key=lambda x: (x["downloads"], x["trendingScore"]), reverse=True)
            has_exact = any(
                not x["gguf_meta"].get("quant_types_inferred_from_ftype") and x["gguf_meta"].get("quant_type_counts")
                for x in items
            )
            if not has_exact:
                deep_targets.append(items[0])

        if deep_targets:
            def _deep_scan(rec: Dict[str, Any]) -> None:
                try:
                    p = fetch_and_parse_remote_gguf_header(
                        rec["repo_id"],
                        rec["main_file"]["probe_path"],
                        fallback_shard_path=rec["main_file"].get("fallback_shard_path"),
                        deep_tensor_scan=True,
                        max_range_bytes=max_range_bytes,
                    )
                    prev_bytes = rec.get("bytes_fetched", 0)
                    if p.get("kv", {}).get("general.architecture"):
                        new_meta = extract_arch_metadata(p)
                        new_meta["header_truncated_at_cap"] = bool(p.get("header_truncated"))
                        rec["gguf_meta"] = new_meta
                    rec["bytes_fetched"] = prev_bytes + p.get("total_bytes_fetched", 0)
                except Exception:
                    pass

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(max(1, args.workers), 4)) as ex:
                list(ex.map(_deep_scan, deep_targets))

    total_range_bytes = sum(r.get("bytes_fetched", 0) for r in repos_inspected)
    max_single_file_range = max(
        (
            max(
                r.get("gguf_meta", {}).get("range_bytes_used", 0),
                r.get("mmproj_meta", {}).get("range_bytes_used", 0),
            )
            for r in ok_repos
        ),
        default=0,
    )

    unique_archs = sorted({k[0] for k in families_map})
    unique_projs = sorted({k[1] for k in families_map if k[1] is not None})

    host_arch_probes: Dict[str, Dict[str, Any]] = {}
    host_proj_probes: Dict[str, Dict[str, Any]] = {}
    if not args.skip_host_probes and args.llama_build_dir and args.backend_so and os.path.exists(args.backend_so):
        with tempfile.TemporaryDirectory(prefix="cv84x6_radar_probe_") as tmp_dir:
            for a in unique_archs:
                if (not llama_archs) or (a in llama_archs):
                    host_arch_probes[a] = probe_arch_on_host(a, args.llama_build_dir, args.backend_so, tmp_dir)
            for p in unique_projs:
                if (not llama_projs) or (p in llama_projs):
                    host_proj_probes[p] = probe_projector_on_host(p, args.llama_build_dir, args.backend_so)

    families: List[Dict[str, Any]] = []
    for (arch, proj), items in families_map.items():
        items.sort(key=lambda x: (x["downloads"], x["trendingScore"]), reverse=True)
        total_dl = sum(x["downloads"] for x in items)
        max_trend = max(x["trendingScore"] for x in items)
        quants_union: Set[str] = set()
        feats_union: Dict[str, bool] = {}
        cats = Counter(x["category"] for x in items)
        tiers = Counter(x["size_tier"] for x in items)
        sizes = [x["total_size_gib"] for x in items]
        for x in items:
            quants_union.update(x["gguf_meta"].get("quant_types", []))
            for fk, fv in x["gguf_meta"].get("features", {}).items():
                if fv:
                    feats_union[fk] = True
            if "mmproj_meta" in x:
                quants_union.update(x["mmproj_meta"].get("quant_types", []))

        rep = items[0]
        finfo: Dict[str, Any] = {
            "family_key": f"{arch}+{proj}" if proj else arch,
            "architecture": arch,
            "projector_type": proj,
            "primary_category": cats.most_common(1)[0][0],
            "repo_count": len(items),
            "total_downloads": total_dl,
            "max_trending_score": round(max_trend, 2),
            "min_size_gib": round(min(sizes), 3),
            "max_size_gib": round(max(sizes), 3),
            "size_tiers": dict(tiers),
            "quant_types_union": sorted(quants_union),
            "features_union": feats_union,
            "representative": {
                "id": rep["repo_id"],
                "main_file": rep["main_file"]["display_name"],
                "mmproj_file": rep["mmproj_file"]["display_name"] if rep.get("mmproj_file") else None,
                "total_size_gib": rep["total_size_gib"],
                "size_tier": rep["size_tier"],
                "block_count": rep["gguf_meta"].get("block_count"),
                "embedding_length": rep["gguf_meta"].get("embedding_length"),
                "feed_forward_length": rep["gguf_meta"].get("feed_forward_length"),
                "head_count": rep["gguf_meta"].get("head_count"),
                "head_count_kv": rep["gguf_meta"].get("head_count_kv"),
                "expert_count": rep["gguf_meta"].get("expert_count"),
                "expert_used_count": rep["gguf_meta"].get("expert_used_count"),
                "quant_types": rep["gguf_meta"].get("quant_types", []),
            },
            "host_arch_probe": host_arch_probes.get(arch),
            "host_proj_probe": host_proj_probes.get(proj) if proj else None,
        }
        finfo["diagnosis"] = diagnose_arch_family(
            arch,
            proj,
            finfo,
            llama_archs,
            llama_projs,
            cv_sup_quants,
            host_arch_probes.get(arch),
        )
        families.append(finfo)

    families.sort(key=lambda x: (x["total_downloads"], x["max_trending_score"]), reverse=True)

    tier_counts = Counter(f["diagnosis"]["tier"] for f in families)
    tier_downloads: Dict[str, int] = defaultdict(int)
    for f in families:
        tier_downloads[f["diagnosis"]["tier"]] += f["total_downloads"]

    report = {
        "schema_version": "1.0",
        "mode": "offline" if args.local_gguf else "online",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t_start, 2),
        "config": {
            "max_range_bytes_cap": max_range_bytes,
            "limit_downloads": args.limit_downloads,
            "limit_trending": args.limit_trending,
            "max_repos": args.max_repos,
        },
        "baselines": {
            "llama_cpp_arch_count": len(llama_archs),
            "llama_cpp_projector_count": len(llama_projs),
            "cv84x6_supported_mm_quants": sorted(cv_sup_quants),
            "cv84x6_repackable_quants": sorted(cv_repack_quants),
        },
        "io_audit": {
            "candidates": candidates_count,
            "parsed_ok": len(ok_repos),
            "failed": len(repos_inspected) - len(ok_repos),
            "total_bytes_read": total_range_bytes,
            "max_single_file_bytes": max_single_file_range,
            "within_range_cap": max_single_file_range <= max_range_bytes,
        },
        "summary": {
            "deduplicated_families": len(families),
            "unique_llm_archs": len(unique_archs),
            "unique_projectors": len(unique_projs),
            "tier_family_counts": dict(tier_counts),
            "tier_download_totals": dict(tier_downloads),
            "category_counts": dict(Counter(r["category"] for r in ok_repos)),
            "size_tier_counts": dict(Counter(r["size_tier"] for r in ok_repos)),
        },
        "architecture_families": families,
    }

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[radar] Wrote {args.out_json} in {report['elapsed_sec']}s", file=sys.stderr)
        print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
