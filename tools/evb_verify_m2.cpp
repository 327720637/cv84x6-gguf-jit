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
    const auto& mc = gguf.model_config();
    const bool is_gdn = mc.is_gdn_layer(layer_idx);
    out.quant.is_gdn = is_gdn;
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
    if (is_gdn) {
        pack_lin(pfx + "attn_qkv.weight", out.quant.qkv_bits, out.offsets.qkv_w, out.offsets.qkv_q);
        pack_lin(pfx + "attn_gate.weight", out.quant.z_bits, out.offsets.z_w, out.offsets.z_q);
        pack_lin(pfx + "ssm_alpha.weight", out.quant.alpha_bits, out.offsets.alpha_w, out.offsets.alpha_q);
        pack_lin(pfx + "ssm_beta.weight", out.quant.beta_bits, out.offsets.beta_w, out.offsets.beta_q);
        const auto* conv_t = gguf.find_tensor(pfx + "ssm_conv1d.weight");
        if (!conv_t || conv_t->shape.size() != 2) throw std::runtime_error("Missing ssm_conv1d.weight");
        auto conv_raw = dequantize_tensor_to_f32(*conv_t);
        size_t conv_dim = static_cast<size_t>(conv_t->shape[0]);
        size_t conv_k = static_cast<size_t>(conv_t->shape[1]);
        std::vector<float> conv_tm(conv_k * conv_dim);
        for (size_t ch = 0; ch < conv_dim; ++ch) {
            for (size_t k = 0; k < conv_k; ++k) {
                conv_tm[k * conv_dim + ch] = conv_raw[ch * conv_k + k];
            }
        }
        out.offsets.conv_w = append_aligned(conv_tm.data(), conv_tm.size() * sizeof(float));
        out.offsets.neg_a = pack_norm(pfx + "ssm_a");
        out.offsets.dt_bias = pack_norm(pfx + "ssm_dt.bias");
        out.offsets.ssm_norm_w = pack_norm(pfx + "ssm_norm.weight");
        pack_lin(pfx + "ssm_out.weight", out.quant.ssm_out_bits, out.offsets.ssm_out_w, out.offsets.ssm_out_q);
    } else {
        pack_lin(pfx + "attn_q.weight", out.quant.q_bits, out.offsets.q_w, out.offsets.q_q);
        pack_lin(pfx + "attn_k.weight", out.quant.k_bits, out.offsets.k_w, out.offsets.k_q);
        pack_lin(pfx + "attn_v.weight", out.quant.v_bits, out.offsets.v_w, out.offsets.v_q);
        if (gguf.find_tensor(pfx + "attn_q_norm.weight")) {
            out.offsets.q_norm_w = pack_norm(pfx + "attn_q_norm.weight");
            out.offsets.k_norm_w = pack_norm(pfx + "attn_k_norm.weight");
        }
        pack_lin(pfx + "attn_output.weight", out.quant.o_bits, out.offsets.o_w, out.offsets.o_q);
    }

    if (gguf.find_tensor(pfx + "ffn_norm.weight")) {
        out.offsets.ffn_norm_w = pack_norm(pfx + "ffn_norm.weight");
    } else {
        out.offsets.ffn_norm_w = pack_norm(pfx + "post_attention_norm.weight");
    }
    pack_lin(pfx + "ffn_gate.weight", out.quant.gate_bits, out.offsets.gate_w, out.offsets.gate_q);
    pack_lin(pfx + "ffn_up.weight", out.quant.up_bits, out.offsets.up_w, out.offsets.up_q);
    pack_lin(pfx + "ffn_down.weight", out.quant.down_bits, out.offsets.down_w, out.offsets.down_q);
    return out;
}

bool verify_layer(BareRuntime& rt, const GgufFile& gguf, uint32_t layer_idx,
                  uint32_t M, uint32_t kv_bucket, uint32_t start_pos,
                  const PackedLayerBlob& blob, IonBuffer& w_ion,
                  IonBuffer& kv_k_ion, IonBuffer& kv_v_ion,
                  IonBuffer* gdn_conv_ion, IonBuffer* gdn_rec_ion,
                  CpuRefKvCache& ref_kv, uint32_t max_seq,
                  bool bench_latency) {
    const auto& mc = gguf.model_config();
    const uint32_t H = mc.hidden_size;
    const uint32_t D = mc.head_dim;
    const uint32_t R = mc.effective_rotary_dim();
    const bool is_gdn = blob.quant.is_gdn;
    const std::string pfx = "blk." + std::to_string(layer_idx) + ".";
    const bool has_qk_norm = (!is_gdn && gguf.find_tensor(pfx + "attn_q_norm.weight") != nullptr);
    bool has_attn_gate = false;
    if (!is_gdn) {
        if (const auto* qt = gguf.find_tensor(pfx + "attn_q.weight")) {
            has_attn_gate = (qt->shape[0] == static_cast<uint64_t>(mc.n_heads) * D * 2ULL);
        }
    }

    auto neuron = plan_neuron_layout(M, H, mc.ffn_size, mc.n_heads, mc.n_kv_heads, D,
                                     has_attn_gate,
                                     is_gdn ? mc.ssm_group_count : 0u,
                                     is_gdn ? mc.ssm_time_step_rank : 0u,
                                     is_gdn ? mc.ssm_state_size : 0u);
    auto rope_mask = plan_rope_mask_layout(M, R, kv_bucket);

    TransformerLayerConfig lcfg;
    lcfg.M = M;
    lcfg.kv_bucket = kv_bucket;
    lcfg.max_seq = max_seq;
    lcfg.hidden_size = H;
    lcfg.ffn_size = mc.ffn_size;
    lcfg.n_heads = mc.n_heads;
    lcfg.n_kv_heads = mc.n_kv_heads;
    lcfg.head_dim = D;
    lcfg.rotary_dim = R;
    lcfg.rms_eps = mc.rms_eps;
    lcfg.has_qk_norm = has_qk_norm;
    lcfg.attn_output_gate = has_attn_gate;
    lcfg.is_gdn = is_gdn;
    lcfg.gdn_num_k_heads = mc.ssm_group_count;
    lcfg.gdn_num_v_heads = mc.ssm_time_step_rank;
    lcfg.gdn_head_dim = mc.ssm_state_size;
    lcfg.gdn_conv_kernel = mc.ssm_conv_kernel;
    lcfg.quant = blob.quant;
    lcfg.neuron = neuron;
    lcfg.rope_mask = rope_mask;
    // Generate template at offset 0 and patch to blob.offsets!
    auto t0 = Clock::now();
    auto cmd = jit_transformer_layer_4core(lcfg, rt.num_cores(), rt.core_start());
    auto t1 = Clock::now();
    size_t patched = is_gdn ? patch_gdn_layer_cmd_buffer(cmd, blob.offsets, 0, 0)
                            : patch_layer_cmd_buffer(cmd, blob.offsets, 0, 0);
    auto t2 = Clock::now();

    auto up = rt.upload_cmd_buffer(cmd, 1);
    auto neuron_ion = rt.alloc_ion(neuron.total_bytes);
    auto rope_ion = rt.alloc_ion(rope_mask.total_bytes);
    neuron_ion.zero();
    if (is_gdn) {
        std::vector<uint8_t> wy_const;
        fill_gdn_wy_constants(wy_const, kGdnWyChunkSize);
        neuron_ion.upload(wy_const.data(), wy_const.size(), static_cast<size_t>(neuron.gdn_wy_const));
    }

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
    fill_rope_and_mask_buffer(rope_host, rope_mask, start_pos, M, R, kv_bucket, mc.rope_theta);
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
    if (is_gdn && gdn_conv_ion && gdn_rec_ion) {
        req.inputs.push_back({gdn_conv_ion->device_addr(), make_tagged_addr(kTagGdnConvState, 0),
                              static_cast<uint32_t>(gdn_conv_ion->size())});
        req.inputs.push_back({gdn_rec_ion->device_addr(), make_tagged_addr(kTagGdnRecState, 0),
                              static_cast<uint32_t>(gdn_rec_ion->size())});
    }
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

    // For GDN layers, also compare final persistent recurrent_state [32, 128, 128] FP32 vs CPU ref!
    decltype(acc) state_acc{};
    bool check_state = (is_gdn && gdn_rec_ion != nullptr &&
                        ref_kv.gdn_rec.size() > layer_idx && !ref_kv.gdn_rec[layer_idx].empty());
    if (check_state) {
        std::vector<float> got_state(ref_kv.gdn_rec[layer_idx].size());
        gdn_rec_ion->download(got_state.data(), got_state.size() * sizeof(float), 0);
        state_acc = compute_accuracy(ref_kv.gdn_rec[layer_idx], got_state);
    }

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
    if (check_state) {
        pass &= (state_acc.cosine >= 0.9999) && (state_acc.nan_count == 0) && (state_acc.inf_count == 0);
    }
    std::printf("[M2 Layer %u (%s)] M=%3u pos=%2u kv=%3u | jit=%.0fus patch=%.0fus(%zu slots) | "
                "G=1=%.1fus pure_npu=%.1fus launch_oh=%.1fus | cos=%.6f max_err=%.5f nan=%u inf=%u",
                layer_idx, is_gdn ? "GDN" : (has_attn_gate ? "GatedFA" : "FA"),
                M, start_pos, kv_bucket,
                elapsed_us(t0, t1), elapsed_us(t1, t2), patched,
                p50_g1, pure_npu, (bench_latency ? (p50_g1 - pure_npu) : 0.0),
                acc.cosine, acc.max_abs_err, acc.nan_count, acc.inf_count);
    if (check_state) {
        std::printf(" | state_cos=%.6f state_max=%.5f", state_acc.cosine, state_acc.max_abs_err);
    }
    std::printf(" -> %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }
    GgufFile gguf;
    std::string err;
    if (!gguf.open(argv[1], &err)) {
        std::fprintf(stderr, "Failed to open GGUF: %s\n", err.c_str());
        return 1;
    }
    const auto& mc = gguf.model_config();
    std::printf("Loaded GGUF: %s (%s), layers=%u, hidden=%u, ffn=%u, heads=%u/%u, head_dim=%u, rot=%u, gdn_v=%u\n",
                mc.name.c_str(), mc.architecture.c_str(), mc.n_layers, mc.hidden_size,
                mc.ffn_size, mc.n_heads, mc.n_kv_heads, mc.head_dim,
                mc.effective_rotary_dim(), mc.ssm_time_step_rank);

    BareRuntime rt;
    const uint32_t max_seq = 512;
    const size_t kv_bytes = static_cast<size_t>(mc.n_kv_heads) * max_seq * mc.head_dim * 2ULL;

    IonBuffer gdn_conv_ion, gdn_rec_ion;
    if (mc.is_qwen35()) {
        const size_t conv_dim = (2u * mc.ssm_group_count + mc.ssm_time_step_rank) * mc.ssm_state_size;
        gdn_conv_ion = rt.alloc_ion(static_cast<size_t>(mc.ssm_conv_kernel) * conv_dim * 4ULL);
        gdn_rec_ion = rt.alloc_ion(static_cast<size_t>(mc.ssm_time_step_rank) *
                                   mc.ssm_state_size * mc.ssm_state_size * 4ULL);
    }

    bool all_pass = true;

    // 1. Layer 0 (Qwen3: Q6_K FA; Qwen3.5: GDN layer): M=64 Prefill -> M=1 Decode pos=64, 65 + fresh M=1/64 bench
    {
        auto blob0 = pack_layer_weights(gguf, 0);
        auto w_ion = rt.alloc_ion(blob0.bytes.size());
        w_ion.upload(blob0.bytes.data(), blob0.bytes.size());

        auto kv_k = rt.alloc_ion(kv_bytes);
        auto kv_v = rt.alloc_ion(kv_bytes);
        kv_k.zero();
        kv_v.zero();
        if (mc.is_qwen35()) { gdn_conv_ion.zero(); gdn_rec_ion.zero(); }

        CpuRefKvCache ref_kv;
        ref_kv.init(mc.n_layers, mc.n_kv_heads, max_seq, mc.head_dim);

        all_pass &= verify_layer(rt, gguf, 0, 64, 64, 0, blob0, w_ion, kv_k, kv_v,
                                 mc.is_qwen35() ? &gdn_conv_ion : nullptr,
                                 mc.is_qwen35() ? &gdn_rec_ion : nullptr,
                                 ref_kv, max_seq, false);
        all_pass &= verify_layer(rt, gguf, 0, 1, 128, 64, blob0, w_ion, kv_k, kv_v,
                                 mc.is_qwen35() ? &gdn_conv_ion : nullptr,
                                 mc.is_qwen35() ? &gdn_rec_ion : nullptr,
                                 ref_kv, max_seq, false);
        all_pass &= verify_layer(rt, gguf, 0, 1, 128, 65, blob0, w_ion, kv_k, kv_v,
                                 mc.is_qwen35() ? &gdn_conv_ion : nullptr,
                                 mc.is_qwen35() ? &gdn_rec_ion : nullptr,
                                 ref_kv, max_seq, false);

        kv_k.zero(); kv_v.zero();
        if (mc.is_qwen35()) { gdn_conv_ion.zero(); gdn_rec_ion.zero(); }
        ref_kv.clear();
        all_pass &= verify_layer(rt, gguf, 0, 1, 64, 0, blob0, w_ion, kv_k, kv_v,
                                 mc.is_qwen35() ? &gdn_conv_ion : nullptr,
                                 mc.is_qwen35() ? &gdn_rec_ion : nullptr,
                                 ref_kv, max_seq, true);

        kv_k.zero(); kv_v.zero();
        if (mc.is_qwen35()) { gdn_conv_ion.zero(); gdn_rec_ion.zero(); }
        ref_kv.clear();
        all_pass &= verify_layer(rt, gguf, 0, 64, 64, 0, blob0, w_ion, kv_k, kv_v,
                                 mc.is_qwen35() ? &gdn_conv_ion : nullptr,
                                 mc.is_qwen35() ? &gdn_rec_ion : nullptr,
                                 ref_kv, max_seq, true);

        if (mc.is_qwen35()) {
            for (uint32_t wy_m : {256u, 512u}) {
                kv_k.zero(); kv_v.zero();
                gdn_conv_ion.zero(); gdn_rec_ion.zero();
                ref_kv.clear();
                all_pass &= verify_layer(rt, gguf, 0, wy_m, wy_m, 0, blob0, w_ion, kv_k, kv_v,
                                         &gdn_conv_ion, &gdn_rec_ion,
                                         ref_kv, max_seq, true);
            }
        }
    }

    // 2. Layer 3 (Qwen3: all-Q4_K FA; Qwen3.5: Gated FA + Partial RoPE): M=64 Prefill + M=1 Decode pos=64 + fresh M=1/64
    {
        auto blob3 = pack_layer_weights(gguf, 3);
        auto w_ion = rt.alloc_ion(blob3.bytes.size());
        w_ion.upload(blob3.bytes.data(), blob3.bytes.size());
        auto kv_k = rt.alloc_ion(kv_bytes);
        auto kv_v = rt.alloc_ion(kv_bytes);
        kv_k.zero(); kv_v.zero();
        CpuRefKvCache ref_kv;
        ref_kv.init(mc.n_layers, mc.n_kv_heads, max_seq, mc.head_dim);

        all_pass &= verify_layer(rt, gguf, 3, 64, 64, 0, blob3, w_ion, kv_k, kv_v,
                                 nullptr, nullptr, ref_kv, max_seq, false);
        all_pass &= verify_layer(rt, gguf, 3, 1, 128, 64, blob3, w_ion, kv_k, kv_v,
                                 nullptr, nullptr, ref_kv, max_seq, false);
        kv_k.zero(); kv_v.zero();
        ref_kv.clear();
        all_pass &= verify_layer(rt, gguf, 3, 1, 64, 0, blob3, w_ion, kv_k, kv_v,
                                 nullptr, nullptr, ref_kv, max_seq, true);
        kv_k.zero(); kv_v.zero();
        ref_kv.clear();
        all_pass &= verify_layer(rt, gguf, 3, 64, 64, 0, blob3, w_ion, kv_k, kv_v,
                                 nullptr, nullptr, ref_kv, max_seq, true);
    }

    std::printf("\nM2 Single-Layer EVB Verification: %s\n", all_pass ? "ALL PASS" : "FAILED");
    return all_pass ? 0 : 1;
}
