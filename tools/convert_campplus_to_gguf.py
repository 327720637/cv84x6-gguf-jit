#!/usr/bin/env python3
"""Convert a PyTorch CAM++ (FunASR / 3D-Speaker) checkpoint to a GGUF v3 file
compatible with unmodified upstream llama.cpp (libmtmd chatterbox_spkenc).

Example:
  python3 tools/convert_campplus_to_gguf.py \
      --input campplus_cn_common.bin \
      --output campplus_cn_common-F16.gguf \
      --outtype f16
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

# GGUF file_type enum values
LLAMA_FTYPE_ALL_F32 = 0
LLAMA_FTYPE_MOSTLY_F16 = 1


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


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
    else:
        raise ValueError(f"Unsupported GGUF metadata type: {vtype}")
    return bytes(buf)


def _align_up(n: int, align: int = GGUF_ALIGN) -> int:
    return (n + align - 1) // align * align


def _f32_to_f16_bytes(values_f32: bytes) -> bytes:
    """Convert contiguous little-endian float32 bytes to IEEE-754 float16 bytes."""
    count = len(values_f32) // 4
    if count == 0:
        return b""
    floats = struct.unpack(f"<{count}f", values_f32)
    out = bytearray(count * 2)
    for i, v in enumerate(floats):
        if v > 65504.0:
            v = 65504.0
        elif v < -65504.0:
            v = -65504.0
        struct.pack_into("<e", out, i * 2, v)
    return bytes(out)


def _validate_f32_bytes(name: str, raw: bytes, check_non_negative: bool = False) -> None:
    count = len(raw) // 4
    if count * 4 != len(raw):
        raise ValueError(f"Tensor {name}: byte length {len(raw)} is not a multiple of 4")
    vals = struct.unpack(f"<{count}f", raw)
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"Tensor {name}: contains non-finite value ({v})")
        if check_non_negative and v < 0.0:
            raise ValueError(f"Tensor {name}: running_var contains negative value ({v})")


def _expected_required_keys(state_keys: Iterable[str]) -> Tuple[List[str], Tuple[int, int, int]]:
    """Return the ordered list of required CAM++ checkpoint keys and block layer counts."""
    key_set = set(state_keys)
    required: List[str] = []

    def add_bn(prefix: str, affine: bool = True) -> None:
        if affine:
            required.extend([f"{prefix}.weight", f"{prefix}.bias"])
        required.extend([f"{prefix}.running_mean", f"{prefix}.running_var"])

    def add_res2d(prefix: str, has_shortcut: bool) -> None:
        required.append(f"{prefix}.conv1.weight")
        add_bn(f"{prefix}.bn1")
        required.append(f"{prefix}.conv2.weight")
        add_bn(f"{prefix}.bn2")
        if has_shortcut:
            required.append(f"{prefix}.shortcut.0.weight")
            add_bn(f"{prefix}.shortcut.1")

    required.append("head.conv1.weight")
    add_bn("head.bn1")
    add_res2d("head.layer1.0", has_shortcut=f"head.layer1.0.shortcut.0.weight" in key_set)
    add_res2d("head.layer1.1", has_shortcut=f"head.layer1.1.shortcut.0.weight" in key_set)
    add_res2d("head.layer2.0", has_shortcut=f"head.layer2.0.shortcut.0.weight" in key_set)
    add_res2d("head.layer2.1", has_shortcut=f"head.layer2.1.shortcut.0.weight" in key_set)
    required.append("head.conv2.weight")
    add_bn("head.bn2")

    required.append("xvector.tdnn.linear.weight")
    add_bn("xvector.tdnn.nonlinear.batchnorm")

    block_counts: List[int] = []
    for bi in (1, 2, 3):
        bp = f"xvector.block{bi}"
        li = 1
        while f"{bp}.tdnnd{li}.linear1.weight" in key_set:
            p = f"{bp}.tdnnd{li}"
            add_bn(f"{p}.nonlinear1.batchnorm")
            required.append(f"{p}.linear1.weight")
            add_bn(f"{p}.nonlinear2.batchnorm")
            required.extend([
                f"{p}.cam_layer.linear_local.weight",
                f"{p}.cam_layer.linear1.weight",
                f"{p}.cam_layer.linear1.bias",
                f"{p}.cam_layer.linear2.weight",
                f"{p}.cam_layer.linear2.bias",
            ])
            li += 1
        n_layers = li - 1
        if n_layers <= 0:
            raise ValueError(f"Missing CAMDenseTDNN layers in {bp}")
        block_counts.append(n_layers)
        tp = f"xvector.transit{bi}"
        add_bn(f"{tp}.nonlinear.batchnorm")
        required.append(f"{tp}.linear.weight")

    add_bn("xvector.out_nonlinear.batchnorm")
    required.append("xvector.dense.linear.weight")
    dense_affine = "xvector.dense.nonlinear.batchnorm.weight" in key_set
    add_bn("xvector.dense.nonlinear.batchnorm", affine=dense_affine)

    return required, (block_counts[0], block_counts[1], block_counts[2])


def write_gguf_v3(
    output_path: str,
    kv_entries: Sequence[Tuple[str, int, Any]],
    tensors: Sequence[Tuple[str, Tuple[int, ...], int, bytes]],
) -> int:
    """Write a 32-byte aligned GGUF v3 file using pure Python stdlib.

    Each tensor tuple is (name, ggml_ne_tuple, ggml_type, raw_bytes).
    Returns total bytes written.
    """
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_entries))

    for key, vtype, val in kv_entries:
        header += _pack_kv(key, vtype, val)

    cur_offset = 0
    padded_blobs: List[Tuple[bytes, int]] = []
    for name, ne, ggml_type, raw in tensors:
        header += _pack_string(name)
        header += struct.pack("<I", len(ne))
        for dim in ne:
            header += struct.pack("<Q", int(dim))
        header += struct.pack("<IQ", ggml_type, cur_offset)
        pad = _align_up(len(raw)) - len(raw)
        padded_blobs.append((raw, pad))
        cur_offset += len(raw) + pad

    header_pad = _align_up(len(header)) - len(header)
    if header_pad:
        header += b"\x00" * header_pad

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = output_path + ".tmp"
    total_bytes = 0
    with open(tmp_path, "wb") as f:
        f.write(header)
        total_bytes += len(header)
        for raw, pad in padded_blobs:
            f.write(raw)
            if pad:
                f.write(b"\x00" * pad)
            total_bytes += len(raw) + pad
    os.replace(tmp_path, output_path)
    return total_bytes


def convert_state_dict_to_gguf(
    tensors_f32: Mapping[str, Tuple[Tuple[int, ...], bytes]],
    output_path: str,
    outtype: str = "f16",
    model_name: str = "campplus",
    feat_dim: int = 80,
    embedding_dim: Optional[int] = None,
    include_compat_spkr_enc: bool = True,
    validate_values: bool = True,
    fast_f16_converter: Any = None,
) -> Dict[str, Any]:
    """Convert an in-memory state dict of (pytorch_shape, f32_bytes) into GGUF v3.

    PyTorch layout for Conv2D (OC, IC, KH, KW) and Conv1D (OC, IC, K) has identical
    memory order to GGML [KW, KH, IC, OC] and [K, IC, OC], so only the dimension
    tuple is reversed; raw element bytes are preserved without transposition.
    """
    if outtype not in ("f16", "f32"):
        raise ValueError(f"Unsupported outtype '{outtype}': expected 'f16' or 'f32'")

    # Strip optional DataParallel / module prefixes and skip BN step counters
    cleaned: Dict[str, Tuple[Tuple[int, ...], bytes]] = {}
    skipped_keys: List[str] = []
    for raw_key, (shape, data) in tensors_f32.items():
        k = raw_key
        for prefix in ("module.", "speaker_encoder.", "campplus.", "a.spk."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        if k.endswith(".num_batches_tracked") or k == "num_batches_tracked":
            skipped_keys.append(raw_key)
            continue
        cleaned[k] = (tuple(int(d) for d in shape), data)

    required_keys, block_counts = _expected_required_keys(cleaned.keys())
    missing = [k for k in required_keys if k not in cleaned]
    if missing:
        raise ValueError(
            f"Checkpoint is missing {len(missing)} required CAM++ tensors, e.g.: {missing[:5]}"
        )
    unexpected = sorted(set(cleaned.keys()) - set(required_keys))
    if unexpected:
        raise ValueError(
            f"Checkpoint contains {len(unexpected)} unexpected tensors, e.g.: {unexpected[:5]}"
        )

    dense_shape = cleaned["xvector.dense.linear.weight"][0]
    if len(dense_shape) not in (2, 3):
        raise ValueError(f"Unexpected xvector.dense.linear.weight shape: {dense_shape}")
    inferred_embd = dense_shape[0]
    if embedding_dim is None:
        embedding_dim = inferred_embd
    elif embedding_dim != inferred_embd:
        raise ValueError(
            f"Requested embedding_dim={embedding_dim} mismatches weight shape {dense_shape}"
        )

    gguf_tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = []
    n_f16 = 0
    n_f32 = 0

    for k in required_keys:
        pt_shape, raw_f32 = cleaned[k]
        expected_numel = 1
        for d in pt_shape:
            expected_numel *= d
        if len(raw_f32) != expected_numel * 4:
            raise ValueError(
                f"Tensor {k}: shape {pt_shape} expects {expected_numel * 4} bytes, got {len(raw_f32)}"
            )
        if validate_values:
            _validate_f32_bytes(k, raw_f32, check_non_negative=k.endswith(".running_var"))

        # Normalize 2D dense weight (OC, IC) -> 3D (OC, IC, 1) to match upstream GGML [1, IC, OC]
        if k == "xvector.dense.linear.weight" and len(pt_shape) == 2:
            pt_shape = (pt_shape[0], pt_shape[1], 1)

        ggml_ne = tuple(reversed(pt_shape))
        use_f16 = (outtype == "f16") and (len(ggml_ne) >= 2)
        if use_f16:
            if fast_f16_converter is not None:
                blob = fast_f16_converter(raw_f32)
            else:
                blob = _f32_to_f16_bytes(raw_f32)
            ggml_type = GGML_TYPE_F16
            n_f16 += 1
        else:
            blob = raw_f32
            ggml_type = GGML_TYPE_F32
            n_f32 += 1
        gguf_tensors.append((f"a.spk.{k}", ggml_ne, ggml_type, blob))

    if include_compat_spkr_enc:
        # Unmodified llama.cpp v1.2.0 mtmd_model::n_mmproj_embd() reads ne[1] of
        # a.cenc.spkr_enc.weight for PROJECTOR_TYPE_CHATTERBOX_SPKENC.
        compat_bytes = b"\x00" * (embedding_dim * 4)
        gguf_tensors.append(("a.cenc.spkr_enc.weight", (1, embedding_dim), GGML_TYPE_F32, compat_bytes))
        n_f32 += 1

    file_type = LLAMA_FTYPE_MOSTLY_F16 if outtype == "f16" else LLAMA_FTYPE_ALL_F32
    kv_entries: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "clip"),
        ("general.type", GGUF_TYPE_STRING, "mmproj"),
        ("general.name", GGUF_TYPE_STRING, model_name),
        ("general.file_type", GGUF_TYPE_UINT32, file_type),
        ("clip.has_vision_encoder", GGUF_TYPE_BOOL, False),
        ("clip.has_audio_encoder", GGUF_TYPE_BOOL, True),
        ("clip.audio.projector_type", GGUF_TYPE_STRING, "chatterbox_spkenc"),
        ("clip.audio.projection_dim", GGUF_TYPE_UINT32, feat_dim),
        ("clip.audio.num_mel_bins", GGUF_TYPE_UINT32, feat_dim),
        ("clip.audio.block_count", GGUF_TYPE_UINT32, 0),
        ("clip.audio.embedding_length", GGUF_TYPE_UINT32, embedding_dim),
        ("clip.audio.attention.head_count", GGUF_TYPE_UINT32, 1),
        ("clip.audio.feed_forward_length", GGUF_TYPE_UINT32, embedding_dim),
        ("clip.audio.attention.layer_norm_epsilon", GGUF_TYPE_FLOAT32, 1e-5),
    ]

    total_bytes = write_gguf_v3(output_path, kv_entries, gguf_tensors)
    return {
        "output_path": output_path,
        "total_bytes": total_bytes,
        "n_tensors": len(gguf_tensors),
        "n_f16": n_f16,
        "n_f32": n_f32,
        "n_skipped": len(skipped_keys),
        "block_layers": block_counts,
        "feat_dim": feat_dim,
        "embedding_dim": embedding_dim,
        "outtype": outtype,
    }


def _load_optional_config(input_path: str) -> Tuple[int, Optional[int]]:
    """Read optional sibling configuration.json to infer feat_dim / embedding_dim."""
    feat_dim = 80
    embd_dim: Optional[int] = None
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(input_path)), "configuration.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            model_cfg = cfg.get("model", {}).get("model_config", {})
            if "fbank_dim" in model_cfg:
                feat_dim = int(model_cfg["fbank_dim"])
            if "emb_size" in model_cfg:
                embd_dim = int(model_cfg["emb_size"])
        except Exception:
            pass
    return feat_dim, embd_dim


def _load_pytorch_checkpoint(input_path: str) -> Tuple[Dict[str, Tuple[Tuple[int, ...], bytes]], Any]:
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch (`torch`) is required to load .bin/.pt/.pth checkpoints."
        ) from exc

    try:
        ckpt = torch.load(input_path, map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(input_path, map_location="cpu")

    if isinstance(ckpt, Mapping):
        for wrapper_key in ("state_dict", "model", "model_state_dict"):
            if wrapper_key in ckpt and isinstance(ckpt[wrapper_key], Mapping):
                ckpt = ckpt[wrapper_key]
                break
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Checkpoint {input_path} did not deserialize to a state dict mapping")

    tensors_f32: Dict[str, Tuple[Tuple[int, ...], bytes]] = {}
    for k, v in ckpt.items():
        if not hasattr(v, "detach"):
            continue
        t = v.detach().cpu().contiguous()
        if str(k).endswith("num_batches_tracked"):
            tensors_f32[str(k)] = (tuple(int(d) for d in t.shape), b"")
            continue
        t_f32 = t.to(dtype=torch.float32)
        if not bool(torch.isfinite(t_f32).all()):
            raise ValueError(f"Tensor {k}: contains NaN or Inf values")
        if str(k).endswith(".running_var") and bool((t_f32 < 0).any()):
            raise ValueError(f"Tensor {k}: running_var contains negative values")
        raw = t_f32.numpy().astype("<f4", copy=False).tobytes()
        tensors_f32[str(k)] = (tuple(int(d) for d in t_f32.shape), raw)

    def fast_f16(raw_f32: bytes) -> bytes:
        import numpy as np  # type: ignore

        arr = np.frombuffer(raw_f32, dtype="<f4")
        return np.clip(arr, -65504.0, 65504.0).astype("<f2").tobytes()

    return tensors_f32, fast_f16


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a PyTorch CAM++ speaker encoder checkpoint to GGUF v3 (chatterbox_spkenc)."
    )
    parser.add_argument("--input", "-i", required=True, help="Path to PyTorch CAM++ checkpoint (.bin/.pt/.pth)")
    parser.add_argument("--output", "-o", required=True, help="Output GGUF file path")
    parser.add_argument("--outtype", choices=("f16", "f32"), default="f16", help="Weight dtype (default: f16)")
    parser.add_argument("--name", default="campplus", help="GGUF general.name metadata string")
    parser.add_argument("--feat-dim", type=int, default=0, help="Input fbank bins (default: auto/80)")
    parser.add_argument("--embedding-dim", type=int, default=0, help="Output embedding dim (default: auto/192)")
    parser.add_argument(
        "--no-compat-spkr-enc",
        action="store_true",
        help="Omit compatibility placeholder tensor a.cenc.spkr_enc.weight",
    )
    args = parser.parse_args(argv)

    cfg_feat, cfg_embd = _load_optional_config(args.input)
    feat_dim = args.feat_dim if args.feat_dim > 0 else cfg_feat
    embd_dim = args.embedding_dim if args.embedding_dim > 0 else cfg_embd

    tensors_f32, fast_f16 = _load_pytorch_checkpoint(args.input)
    info = convert_state_dict_to_gguf(
        tensors_f32=tensors_f32,
        output_path=args.output,
        outtype=args.outtype,
        model_name=args.name,
        feat_dim=feat_dim,
        embedding_dim=embd_dim,
        include_compat_spkr_enc=not args.no_compat_spkr_enc,
        validate_values=False,  # already validated via torch.isfinite
        fast_f16_converter=fast_f16,
    )
    print(
        f"Converted CAM++ -> {info['output_path']} "
        f"({info['total_bytes'] / (1024 * 1024):.2f} MiB, "
        f"{info['n_tensors']} tensors: {info['n_f16']} F16 + {info['n_f32']} F32, "
        f"skipped={info['n_skipped']}, blocks={info['block_layers']}, "
        f"feat_dim={info['feat_dim']}, embd={info['embedding_dim']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
