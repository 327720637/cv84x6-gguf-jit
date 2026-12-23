#!/usr/bin/env python3
"""Host unit tests for tools/convert_campplus_to_gguf.py (pure Python stdlib)."""

from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))

import convert_campplus_to_gguf as conv  # noqa: E402


def _read_gguf(path: str):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        assert version == 3

        def read_str() -> str:
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8")

        kvs = {}
        for _ in range(n_kv):
            key = read_str()
            vtype, = struct.unpack("<I", f.read(4))
            if vtype == conv.GGUF_TYPE_UINT32:
                val, = struct.unpack("<I", f.read(4))
            elif vtype == conv.GGUF_TYPE_INT32:
                val, = struct.unpack("<i", f.read(4))
            elif vtype == conv.GGUF_TYPE_FLOAT32:
                val, = struct.unpack("<f", f.read(4))
            elif vtype == conv.GGUF_TYPE_BOOL:
                val = struct.unpack("<B", f.read(1))[0] != 0
            elif vtype == conv.GGUF_TYPE_STRING:
                val = read_str()
            else:
                raise AssertionError(f"Unexpected vtype {vtype}")
            kvs[key] = (vtype, val)

        tinfo = {}
        for _ in range(n_tensors):
            name = read_str()
            nd, = struct.unpack("<I", f.read(4))
            ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ggml_type, offset = struct.unpack("<IQ", f.read(12))
            tinfo[name] = (ne, ggml_type, offset)

        data_start = conv._align_up(f.tell())
        f.seek(data_start)
        blob = f.read()
    return kvs, tinfo, blob


def _make_synthetic_campplus_state(block_layers=(2, 2, 2), embd=16, fcm_c=4):
    """Build a minimal structurally valid CAM++ state dict using stdlib only."""
    state = {}
    val_counter = [1]

    def put(name, shape, constant=None):
        numel = 1
        for d in shape:
            numel *= d
        if constant is not None:
            vals = [float(constant)] * numel
        else:
            base = val_counter[0]
            val_counter[0] += 1
            vals = [((base * 13 + i) % 17 - 8) * 0.0625 for i in range(numel)]
        state[name] = (tuple(shape), struct.pack(f"<{numel}f", *vals))

    def put_bn(prefix, c, affine=True):
        if affine:
            put(f"{prefix}.weight", (c,), constant=1.0)
            put(f"{prefix}.bias", (c,), constant=0.0)
        put(f"{prefix}.running_mean", (c,), constant=0.0)
        put(f"{prefix}.running_var", (c,), constant=1.0)
        state[f"{prefix}.num_batches_tracked"] = ((), b"")

    def put_res2d(prefix, c, shortcut):
        put(f"{prefix}.conv1.weight", (c, c, 3, 3))
        put_bn(f"{prefix}.bn1", c)
        put(f"{prefix}.conv2.weight", (c, c, 3, 3))
        put_bn(f"{prefix}.bn2", c)
        if shortcut:
            put(f"{prefix}.shortcut.0.weight", (c, c, 1, 1))
            put_bn(f"{prefix}.shortcut.1", c)

    put("head.conv1.weight", (fcm_c, 1, 3, 3))
    put_bn("head.bn1", fcm_c)
    put_res2d("head.layer1.0", fcm_c, shortcut=True)
    put_res2d("head.layer1.1", fcm_c, shortcut=False)
    put_res2d("head.layer2.0", fcm_c, shortcut=True)
    put_res2d("head.layer2.1", fcm_c, shortcut=False)
    put("head.conv2.weight", (fcm_c, fcm_c, 3, 3))
    put_bn("head.bn2", fcm_c)

    cur_c = 16
    put("xvector.tdnn.linear.weight", (cur_c, fcm_c * 10, 5))
    put_bn("xvector.tdnn.nonlinear.batchnorm", cur_c)

    growth = 4
    bn_c = 16
    for bi, n_layers in enumerate(block_layers, start=1):
        for li in range(1, n_layers + 1):
            p = f"xvector.block{bi}.tdnnd{li}"
            put_bn(f"{p}.nonlinear1.batchnorm", cur_c)
            put(f"{p}.linear1.weight", (bn_c, cur_c, 1))
            put_bn(f"{p}.nonlinear2.batchnorm", bn_c)
            put(f"{p}.cam_layer.linear_local.weight", (growth, bn_c, 3))
            put(f"{p}.cam_layer.linear1.weight", (bn_c // 2, bn_c, 1))
            put(f"{p}.cam_layer.linear1.bias", (bn_c // 2,))
            put(f"{p}.cam_layer.linear2.weight", (growth, bn_c // 2, 1))
            put(f"{p}.cam_layer.linear2.bias", (growth,))
            cur_c += growth
        tp = f"xvector.transit{bi}"
        put_bn(f"{tp}.nonlinear.batchnorm", cur_c)
        next_c = cur_c // 2
        put(f"{tp}.linear.weight", (next_c, cur_c, 1))
        cur_c = next_c

    put_bn("xvector.out_nonlinear.batchnorm", cur_c)
    put("xvector.dense.linear.weight", (embd, cur_c * 2, 1))
    put_bn("xvector.dense.nonlinear.batchnorm", embd, affine=False)
    return state


class TestConvertCampplus(unittest.TestCase):
    def test_f16_and_f32_roundtrip(self):
        state = _make_synthetic_campplus_state(block_layers=(2, 3, 2), embd=32, fcm_c=4)
        with tempfile.TemporaryDirectory() as tmp:
            out_f16 = os.path.join(tmp, "campplus-f16.gguf")
            info = conv.convert_state_dict_to_gguf(state, out_f16, outtype="f16", feat_dim=80)
            self.assertEqual(info["block_layers"], (2, 3, 2))
            self.assertEqual(info["embedding_dim"], 32)
            self.assertGreater(info["n_f16"], 0)
            self.assertGreater(info["n_f32"], 0)
            self.assertGreater(info["n_skipped"], 0)

            kvs, tinfo, blob = _read_gguf(out_f16)
            self.assertEqual(kvs["general.architecture"][1], "clip")
            self.assertEqual(kvs["general.type"][1], "mmproj")
            self.assertEqual(kvs["general.file_type"][1], conv.LLAMA_FTYPE_MOSTLY_F16)
            self.assertEqual(kvs["clip.audio.projector_type"][1], "chatterbox_spkenc")
            self.assertEqual(kvs["clip.audio.num_mel_bins"][1], 80)
            self.assertEqual(kvs["clip.audio.embedding_length"][1], 32)
            self.assertTrue(kvs["clip.has_audio_encoder"][1])
            self.assertFalse(kvs["clip.has_vision_encoder"][1])

            # Verify shape reversal, dtype separation (Conv=F16, BN/bias=F32), and compat tensor
            self.assertIn("a.cenc.spkr_enc.weight", tinfo)
            self.assertEqual(tinfo["a.cenc.spkr_enc.weight"][0], (1, 32))
            self.assertEqual(tinfo["a.cenc.spkr_enc.weight"][1], conv.GGML_TYPE_F32)

            conv1_ne, conv1_tt, conv1_off = tinfo["a.spk.head.conv1.weight"]
            self.assertEqual(conv1_ne, (3, 3, 1, 4))
            self.assertEqual(conv1_tt, conv.GGML_TYPE_F16)
            orig_f32 = struct.unpack("<36f", state["head.conv1.weight"][1])
            got_f16 = struct.unpack("<36e", blob[conv1_off : conv1_off + 36 * 2])
            for a, b in zip(orig_f32, got_f16):
                self.assertAlmostEqual(a, b, places=3)

            bn_ne, bn_tt, _ = tinfo["a.spk.head.bn1.running_var"]
            self.assertEqual(bn_ne, (4,))
            self.assertEqual(bn_tt, conv.GGML_TYPE_F32)

            # Verify F32 mode stores weights bit-exact in F32
            out_f32 = os.path.join(tmp, "campplus-f32.gguf")
            info32 = conv.convert_state_dict_to_gguf(
                state, out_f32, outtype="f32", include_compat_spkr_enc=False
            )
            self.assertEqual(info32["n_f16"], 0)
            kvs32, tinfo32, blob32 = _read_gguf(out_f32)
            self.assertEqual(kvs32["general.file_type"][1], conv.LLAMA_FTYPE_ALL_F32)
            self.assertNotIn("a.cenc.spkr_enc.weight", tinfo32)
            _, tt32, off32 = tinfo32["a.spk.head.conv1.weight"]
            self.assertEqual(tt32, conv.GGML_TYPE_F32)
            self.assertEqual(blob32[off32 : off32 + 36 * 4], state["head.conv1.weight"][1])

    def test_validation_rejects_missing_and_bad_values(self):
        state = _make_synthetic_campplus_state()
        bad_missing = dict(state)
        del bad_missing["head.conv2.weight"]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                conv.convert_state_dict_to_gguf(bad_missing, os.path.join(tmp, "a.gguf"))

            bad_var = dict(state)
            bad_var["head.bn1.running_var"] = ((4,), struct.pack("<4f", 1.0, -0.5, 1.0, 1.0))
            with self.assertRaises(ValueError):
                conv.convert_state_dict_to_gguf(bad_var, os.path.join(tmp, "b.gguf"))

            bad_nan = dict(state)
            bad_nan["head.conv1.weight"] = ((4, 1, 3, 3), struct.pack("<f", float("nan")) + state["head.conv1.weight"][1][4:])
            with self.assertRaises(ValueError):
                conv.convert_state_dict_to_gguf(bad_nan, os.path.join(tmp, "c.gguf"))


if __name__ == "__main__":
    unittest.main()
