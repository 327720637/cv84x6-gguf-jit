#include "cv84x6/cpu_ref.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace cv84x6;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

struct PackedLayerBlob {
    LayerQuantSpec quant;
    LayerWeightOffsets offsets;
    std::vector<uint8_t> bytes;
};

PackedLayerBlob pack_layer_weights(const GgufFile& gguf, uint32_t layer_idx) {
    PackedLayerBlob out;
    const std::string pfx = "blk." + std::to_string(layer_idx) + ".";
    auto append_aligned = [&](const void* ptr, size_t nbytes) -> uint64_t {
        size_t off = align_up_sz(out.bytes.size(), 256u);
        out.bytes.resize(off + nbytes, 0);
        std::memcpy(out.bytes.data() + off, ptr, nbytes);
        return static_cast<uint64_t>(off);
    };
    auto pack_norm = [&](const std::string& name) -> uint64_t {
        const auto* t = gguf.find_tensor(name);
        if (!t) throw std::runtime_error("Missing norm tensor: " + name);
        auto f = dequantize_tensor_to_f32(*t);
        return append_aligned(f.data(), f.size() * sizeof(float));
    };
    auto pack_lin = [&](const std::string& name, uint32_t& bits_out,
                        uint64_t& w_off, uint64_t& q_off) {
        const auto* t = gguf.find_tensor(name);
        if (!t) throw std::runtime_error("Missing linear tensor: " + name);
        auto dq = repack_tensor_to_dq2(*t);
        bits_out = dq.weight_bits;
        out.quant.group_size = dq.group_size;
        w_off = append_aligned(dq.weights.data(), dq.weights.size());
        q_off = append_aligned(dq.scale_zp.data(), dq.scale_zp.size() * sizeof(uint32_t));
    };

    out.offsets.attn_norm_w = pack_norm(pfx + "attn_norm.weight");
    pack_lin(pfx + "attn_q.weight", out.quant.q_bits, out.offsets.q_w, out.offsets.q_q);
    pack_lin(pfx + "attn_k.weight", out.quant.k_bits, out.offsets.k_w, out.offsets.k_q);
    pack_lin(pfx + "attn_v.weight", out.quant.v_bits, out.offsets.v_w, out.offsets.v_q);
    out.offsets.q_norm_w = pack_norm(pfx + "attn_q_norm.weight");
    out.offsets.k_norm_w = pack_norm(pfx + "attn_k_norm.weight");
    pack_lin(pfx + "attn_output.weight", out.quant.o_bits, out.offsets.o_w, out.offsets.o_q);
    out.offsets.ffn_norm_w = pack_norm(pfx + "ffn_norm.weight");
    pack_lin(pfx + "ffn_gate.weight", out.quant.gate_bits, out.offsets.gate_w, out.offsets.gate_q);
    pack_lin(pfx + "ffn_up.weight", out.quant.up_bits, out.offsets.up_w, out.offsets.up_q);
    pack_lin(pfx + "ffn_down.weight", out.quant.down_bits, out.offsets.down_w, out.offsets.down_q);
    return out;
}

bool verify_layer(BareRuntime& rt, const GgufFile& gguf, uint32_t layer_idx,
                  uint32_t M, uint32_t kv_bucket, uint32_t start_pos,
                  const PackedLayerBlob& blob, IonBuffer& w_ion,
                  IonBuffer& kv_k_ion, IonBuffer& kv_v_ion,
                  CpuRefKvCache& ref_kv, uint32_t max_seq,
                  bool bench_latency) {
    const auto& mc = gguf.model_config();
    const uint32_t H = mc.hidden_size;
    const uint32_t D = mc.head_dim;

    auto neuron = plan_neuron_layout(M, H, mc.ffn_size, mc.n_heads, mc.n_kv_heads, D);
    auto rope_mask = plan_rope_mask_layout(M, D, kv_bucket);

    TransformerLayerConfig lcfg;
    lcfg.M = M;
    lcfg.kv_bucket = kv_bucket;
    lcfg.max_seq = max_seq;
    lcfg.hidden_size = H;
    lcfg.ffn_size = mc.ffn_size;
    lcfg.n_heads = mc.n_heads;
    lcfg.n_kv_heads = mc.n_kv_heads;
    lcfg.head_dim = D;
    lcfg.rms_eps = mc.rms_eps;
    lcfg.has_qk_norm = true;
    lcfg.quant = blob.quant;
    lcfg.neuron = neuron;
    lcfg.rope_mask = rope_mask;
    // Generate template at offset 0 and patch to blob.offsets!
    auto t0 = Clock::now();
    auto cmd = jit_transformer_layer_4core(lcfg);
    auto t1 = Clock::now();
    size_t patched = patch_layer_cmd_buffer(cmd, blob.offsets, 0, 0);
    auto t2 = Clock::now();

    auto up = rt.upload_cmd_buffer(cmd, 1);
    auto neuron_ion = rt.alloc_ion(neuron.total_bytes);
    auto rope_ion = rt.alloc_ion(rope_mask.total_bytes);

    // Prepare real token embeddings as input hidden states
    std::vector<float> hidden_f32(static_cast<size_t>(M) * H);
    std::vector<uint16_t> hidden_bf16(static_cast<size_t>(M) * H);
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t tok = 1000u + (start_pos + m) * 137u;
        auto emb = cpu_ref_embed_token(gguf, tok);
        for (uint32_t d = 0; d < H; ++d) {
            hidden_bf16[static_cast<size_t>(m) * H + d] = f32_to_bf16(emb[d]);
            hidden_f32[static_cast<size_t>(m) * H + d] = emb[d];
        }
    }
    neuron_ion.upload(hidden_bf16.data(), hidden_bf16.size() * 2, neuron.hidden);

    std::vector<uint8_t> rope_host;
    fill_rope_and_mask_buffer(rope_host, rope_mask, start_pos, M, D, kv_bucket, mc.rope_theta);
    rope_ion.upload(rope_host.data(), rope_host.size(), 0);

    uint64_t kv_write_shift = static_cast<uint64_t>(start_pos) * D * 2ULL;

    MultiFullnetRequest req;
    req.inputs.push_back({neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0),
                          static_cast<uint32_t>(neuron_ion.size())});
    req.inputs.push_back({kv_k_ion.device_addr(), make_tagged_addr(kTagKvKRead, 0),
                          static_cast<uint32_t>(kv_k_ion.size())});
    req.inputs.push_back({kv_v_ion.device_addr(), make_tagged_addr(kTagKvVRead, 0),
                          static_cast<uint32_t>(kv_v_ion.size())});
    req.inputs.push_back({kv_k_ion.device_addr() + kv_write_shift, make_tagged_addr(kTagKvKWrite, 0),
                          static_cast<uint32_t>(kv_k_ion.size() - kv_write_shift)});
    req.inputs.push_back({kv_v_ion.device_addr() + kv_write_shift, make_tagged_addr(kTagKvVWrite, 0),
                          static_cast<uint32_t>(kv_v_ion.size() - kv_write_shift)});
    req.inputs.push_back({w_ion.device_addr(), make_tagged_addr(kTagLayerWeights, 0),
                          static_cast<uint32_t>(w_ion.size())});
    req.inputs.push_back({rope_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0),
                          static_cast<uint32_t>(rope_ion.size())});
    up.fill_request(req, 1);

    // Execute 1 MULTI_FULLNET!
    auto r0 = Clock::now();
    rt.launch_sync(req);
    auto r1 = Clock::now();

    std::vector<uint16_t> out_bf16(static_cast<size_t>(M) * H);
    neuron_ion.download(out_bf16.data(), out_bf16.size() * 2, neuron.hidden);
    std::vector<float> got_f32(out_bf16.size());
    for (size_t i = 0; i < out_bf16.size(); ++i) got_f32[i] = bf16_to_f32(out_bf16[i]);

    // Pure FP32/GGUF reference
    auto ref_f32 = cpu_ref_layer_forward(gguf, layer_idx, hidden_f32, M, start_pos, ref_kv);
    auto acc = compute_accuracy(ref_f32, got_f32);

    double p50_g1 = elapsed_us(r0, r1);
    double pure_npu = 0.0;
    if (bench_latency) {
        auto up8 = rt.upload_cmd_buffer(cmd, 8);
        MultiFullnetRequest req1 = req, req8 = req;
        up8.fill_request(req1, 1);
        up8.fill_request(req8, 8);
        // Warmup
        rt.launch_sync(req1);
        std::vector<double> t1s, t8s;
        for (int i = 0; i < 11; ++i) {
            auto a = Clock::now();
            rt.launch_sync(req1);
            auto b = Clock::now();
            t1s.push_back(elapsed_us(a, b));
        }
        for (int i = 0; i < 11; ++i) {
            auto a = Clock::now();
            rt.launch_sync(req8);
            auto b = Clock::now();
            t8s.push_back(elapsed_us(a, b));
        }
        std::sort(t1s.begin(), t1s.end());
        std::sort(t8s.begin(), t8s.end());
        p50_g1 = t1s[t1s.size() / 2];
        double p50_g8 = t8s[t8s.size() / 2];
        pure_npu = (p50_g8 - p50_g1) / 7.0;
    }

    bool pass = (acc.cosine >= 0.999) && (acc.nan_count == 0) && (acc.inf_count == 0);
    std::printf("[M2 Layer %u] M=%2u pos=%2u kv=%3u | jit=%.0fus patch=%.0fus(%zu slots) | "
                "G=1=%.1fus pure_npu=%.1fus launch_oh=%.1fus | cos=%.6f max_err=%.5f nan=%u inf=%u -> %s\n",
                layer_idx, M, start_pos, kv_bucket,
                elapsed_us(t0, t1), elapsed_us(t1, t2), patched,
                p50_g1, pure_npu, (bench_latency ? (p50_g1 - pure_npu) : 0.0),
                acc.cosine, acc.max_abs_err, acc.nan_count, acc.inf_count,
                pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <Qwen3-0.6B-Q4_K_M.gguf>\n", argv[0]);
        return 1;
    }
    GgufFile gguf;
    std::string err;
    if (!gguf.open(argv[1], &err)) {
        std::fprintf(stderr, "Failed to open GGUF: %s\n", err.c_str());
        return 1;
    }
    const auto& mc = gguf.model_config();
    std::printf("Loaded GGUF: %s (%s), layers=%u, hidden=%u, ffn=%u, heads=%u/%u, head_dim=%u\n",
                mc.name.c_str(), mc.architecture.c_str(), mc.n_layers, mc.hidden_size,
                mc.ffn_size, mc.n_heads, mc.n_kv_heads, mc.head_dim);

    BareRuntime rt;
    const uint32_t max_seq = 512;
    const size_t kv_bytes = static_cast<size_t>(mc.n_kv_heads) * max_seq * mc.head_dim * 2ULL;

    bool all_pass = true;

    // 1. Layer 0 (Q6_K v/down): M=64 Prefill at pos=0, then M=1 Decode at pos=64, 65 (tests multi-block kv_bucket=128!)
    {
        auto blob0 = pack_layer_weights(gguf, 0);
        auto w_ion = rt.alloc_ion(blob0.bytes.size());
        w_ion.upload(blob0.bytes.data(), blob0.bytes.size());

        auto kv_k = rt.alloc_ion(kv_bytes);
        auto kv_v = rt.alloc_ion(kv_bytes);
        std::vector<uint8_t> zeros(kv_bytes, 0);
        kv_k.upload(zeros.data(), zeros.size());
        kv_v.upload(zeros.data(), zeros.size());

        CpuRefKvCache ref_kv;
        ref_kv.init(mc.n_layers, mc.n_kv_heads, max_seq, mc.head_dim);

        // Prefill M=64 at pos=0 (kv_bucket=64)
        all_pass &= verify_layer(rt, gguf, 0, 64, 64, 0, blob0, w_ion, kv_k, kv_v, ref_kv, max_seq, false);
        // Decode M=1 at pos=64 (kv_bucket=128 -> exercises multi-block Online FlashAttention!)
        all_pass &= verify_layer(rt, gguf, 0, 1, 128, 64, blob0, w_ion, kv_k, kv_v, ref_kv, max_seq, false);
        // Decode M=1 at pos=65 (kv_bucket=128)
        all_pass &= verify_layer(rt, gguf, 0, 1, 128, 65, blob0, w_ion, kv_k, kv_v, ref_kv, max_seq, false);

        // Fresh KV for clean latency benchmark of Layer 0 M=1 (kv=64) and M=64 (kv=64)
        kv_k.upload(zeros.data(), zeros.size());
        kv_v.upload(zeros.data(), zeros.size());
        ref_kv.clear();
        all_pass &= verify_layer(rt, gguf, 0, 1, 64, 0, blob0, w_ion, kv_k, kv_v, ref_kv, max_seq, true);

        kv_k.upload(zeros.data(), zeros.size());
        kv_v.upload(zeros.data(), zeros.size());
        ref_kv.clear();
        all_pass &= verify_layer(rt, gguf, 0, 64, 64, 0, blob0, w_ion, kv_k, kv_v, ref_kv, max_seq, true);
    }

    // 2. Layer 3 (Q4_K v/down): verify Template B (all W4) as well!
    {
        auto blob3 = pack_layer_weights(gguf, 3);
        auto w_ion = rt.alloc_ion(blob3.bytes.size());
        w_ion.upload(blob3.bytes.data(), blob3.bytes.size());
        auto kv_k = rt.alloc_ion(kv_bytes);
        auto kv_v = rt.alloc_ion(kv_bytes);
        std::vector<uint8_t> zeros(kv_bytes, 0);
        kv_k.upload(zeros.data(), zeros.size());
        kv_v.upload(zeros.data(), zeros.size());
        CpuRefKvCache ref_kv;
        ref_kv.init(mc.n_layers, mc.n_kv_heads, max_seq, mc.head_dim);

        all_pass &= verify_layer(rt, gguf, 3, 1, 64, 0, blob3, w_ion, kv_k, kv_v, ref_kv, max_seq, true);
        kv_k.upload(zeros.data(), zeros.size());
        kv_v.upload(zeros.data(), zeros.size());
        ref_kv.clear();
        all_pass &= verify_layer(rt, gguf, 3, 64, 64, 0, blob3, w_ion, kv_k, kv_v, ref_kv, max_seq, false);
    }

    std::printf("\nM2 Single-Layer EVB Verification: %s\n", all_pass ? "ALL PASS" : "FAILED");
    return all_pass ? 0 : 1;
}
