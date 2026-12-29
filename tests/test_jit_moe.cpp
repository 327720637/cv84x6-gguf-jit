#include "cv84x6/jit_c2c.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/gguf.hpp"
#include "test_framework.hpp"
#include "../src/bounded_cache.hpp"
#include "../src/expert_gather.hpp"
#include "../src/moe_program.hpp"
#include "../src/parallel.hpp"

#include <atomic>
#include <limits>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

using namespace cv84x6;

TEST_CASE(contiguous_expert_views_preserve_full_byte_strides) {
    using namespace cv84x6::detail;
    std::array<ExpertProjection, 3> p{{
        {512, 2048, 4, kSymZpQ4_0, 0, 1048576, 1179648},
        {512, 2048, 4, kSymZpQ4_0, 524288, 1114112, 1179648},
        {2048, 512, 6, 0, 1ull<<32, (1ull<<32)+786432, 917504},
    }};
    ExpertGatherView v;
    ASSERT_TRUE(ExpertGatherView::plan(p, 256, 32, v));
    ASSERT_EQ(v.scale, 16u);
    for (size_t i = 0; i < p.size(); ++i) {
        auto& s = v.projections[i];
        ASSERT_TRUE(s.q_exp_stride / s.q_elem_bytes <= 65535u);
        ASSERT_TRUE(s.w0_exp_stride / 4 <= 65535u);
        for (uint32_t e = 0; e < 256; ++e) {
            const uint32_t id = e * v.scale;
            ASSERT_TRUE(id < s.n_experts);
            ASSERT_EQ(s.w0_base + id*s.w0_exp_stride, p[i].w + e*p[i].stride);
            ASSERT_EQ(s.q_base + id*s.q_exp_stride, p[i].q + e*p[i].stride);
            if (s.p1_kb) ASSERT_EQ(s.w1_base + id*s.w1_exp_stride,
                                   p[i].w + e*p[i].stride + p[i].n*s.p0_kb);
        }
    }
    ASSERT_TRUE(!ExpertGatherView::plan(p, 4096, 32, v));
    ASSERT_TRUE(!ExpertGatherView::plan(p, 256, 0, v));
    p[1].stride += 4;
    ASSERT_TRUE(!ExpertGatherView::plan(p, 256, 32, v));
    p[1].stride -= 4;
    p[0].q = kAddrMask40 - 1;
    ASSERT_TRUE(!ExpertGatherView::plan(p, 256, 32, v));
}

TEST_CASE(moe_prefill_tag_rebasing_preserves_addresses_and_shape) {
    using namespace cv84x6::detail;
    auto key = [](uint64_t delta, bool recurrent, bool multi, bool change_weight, bool change_eps) {
        TransformerLayerConfig c;
        c.is_gdn = c.quant.is_gdn = recurrent;
        c.fa_per_stream_kv_read = multi;
        c.rms_eps = change_eps ? 1e-5f : 1e-6f;
        auto& w = c.weights;
        w.attn_norm_w = delta;
        w.ffn_norm_w = delta + 128;
        w.q_w = w.k_w = w.v_w = w.o_w = w.qkv_w = w.z_w = w.ssm_out_w = delta + 4096;
        w.q_q = w.k_q = w.v_q = w.o_q = w.qkv_q = w.z_q = w.ssm_out_q = delta + 8192;
        w.q_norm_w = w.k_norm_w = w.ssm_norm_w = w.neg_a = w.dt_bias = delta + 512;
        w.alpha_w = w.alpha_q = w.beta_w = w.beta_q = delta + 1024;
        if (change_weight) w.ffn_norm_w += 64;
        c.gdn_conv_layer_offset = delta + 256;
        c.gdn_rec_layer_offset = delta + 768;
        c.kv_k_layer_offset = delta + 256;
        c.kv_v_layer_offset = delta + 768;
        MoeRouterConfig r;
        r.tag_weight = 13;
        r.offset_weight = delta * 2 + 96;
        uint64_t conv = delta * 2;
        MoeProgramBases shifts;
        const auto k = MoeProgramKey::attention(c, r, conv, shifts);
        MultiFullnetRequest req;
        for (uint8_t tag = 4; tag < 24; ++tag) {
            req.inputs.push_back({0x800000000ULL, make_tagged_addr(tag, 0), 0});
        }
        shifts.bind(req);
        const auto base = [&](uint8_t tag) { return req.inputs[tag - 4].user_addr - 0x800000000ULL; };
        ASSERT_EQ(base(kTagActNeuron), 0u);
        ASSERT_EQ(base(23), 0u);
        ASSERT_EQ(base(kTagLayerWeights) + w.attn_norm_w, delta);
        ASSERT_EQ(base(13) + r.offset_weight, delta * 2 + 96);
        if (recurrent) {
            ASSERT_EQ(base(13) + conv, delta * 2);
            ASSERT_EQ(base(kTagGdnRecState) + c.gdn_rec_layer_offset, delta + 768);
        } else {
            ASSERT_EQ(base(kTagKvKWrite) + c.kv_k_layer_offset, delta + 256);
            ASSERT_EQ(base(kTagKvVRead) + c.kv_v_layer_offset, delta + 768);
            if (multi) ASSERT_EQ(base(kTagKvVRead), 0u);
        }
        return k;
    };
    for (bool gdn : {false, true}) {
        auto initial = key(0, gdn, false, false, false);
        ASSERT_TRUE(initial == key(0x100010000ULL, gdn, false, false, false));
        ASSERT_TRUE(!(initial == key(4096, gdn, false, true, false)));
        ASSERT_TRUE(!(initial == key(4096, gdn, false, false, true)));
    }
    ASSERT_TRUE(!(key(0, false, true, false, false) == key(4096, false, true, false, false)));
    // ShortConv rebasing & 256B alignment & fa_kv_write_sub256_offs differentiation
    {
        auto sc_key = [](uint64_t delta, uint32_t sc_k) {
            TransformerLayerConfig c;
            c.is_shortconv = c.quant.is_shortconv = true;
            c.shortconv_has_state = true;
            c.shortconv_kernel = sc_k;
            c.shortconv_n_seqs = 2;
            c.shortconv_conv_w_tag = 13;
            c.shortconv_state_slot_stride = 16384;
            c.weights.attn_norm_w = delta;
            c.weights.ffn_norm_w = delta + 256;
            c.weights.sc_in_w = delta + 4096;
            c.weights.sc_in_q = delta + 8192;
            c.weights.sc_out_w = delta + 12288;
            c.weights.sc_out_q = delta + 16384;
            c.weights.sc_conv_w = delta * 2 + 512;
            c.shortconv_state_layer_offset = delta + 1024;
            MoeRouterConfig r;
            r.tag_weight = 13;
            r.offset_weight = delta * 2 + 128;
            uint64_t conv = 0;
            MoeProgramBases shifts;
            const auto k = MoeProgramKey::attention(c, r, conv, shifts);
            for (auto s : shifts.shift) {
                ASSERT_EQ(s & 255ULL, 0ULL);
            }
            ASSERT_EQ(shifts.shift[kTagLayerWeights] + c.weights.sc_in_w, delta + 4096);
            ASSERT_EQ(shifts.shift[13] + c.weights.sc_conv_w, delta * 2 + 512);
            ASSERT_EQ(shifts.shift[kTagGdnConvState] + c.shortconv_state_layer_offset, delta + 1024);
            return k;
        };
        ASSERT_TRUE(sc_key(0, 3) == sc_key(0x20000000ULL, 3));
        ASSERT_TRUE(!(sc_key(0, 3) == sc_key(0, 4)));

        TransformerLayerConfig fa_even, fa_odd;
        fa_even.fa_kv_write_sub256_offs[0] = 0;
        fa_odd.fa_kv_write_sub256_offs[0] = 128;
        MoeRouterConfig r0, r1;
        uint64_t c0 = 0, c1 = 0;
        MoeProgramBases b0, b1;
        ASSERT_TRUE(!(MoeProgramKey::attention(fa_even, r0, c0, b0) ==
                      MoeProgramKey::attention(fa_odd, r1, c1, b1)));
    }
    MoeFfnPrefillConfig shared;
    uint64_t shift = 0;
    auto k = MoeProgramKey::shared(shared, shift);
    shared.shexp_up_bits = 4;
    ASSERT_TRUE(!(k == MoeProgramKey::shared(shared, shift)));
}

TEST_CASE(moe_route_tokens_softmax_sigmoid_bias_renorm_buckets) {
    // 1. Softmax + renorm (Qwen3 / Qwen3.6 style)
    {
        MoeRoutingParams p;
        p.n_experts = 8;
        p.top_k = 2;
        p.gating_func = MoeGatingFunc::Softmax;
        p.normalize_weights = true;
        p.weights_scale = 1.0f;

        const float logits[16] = {
            0.1f, 3.0f, -1.0f, 2.0f, 0.0f, 0.5f, -2.0f, 1.0f, // tok 0: top2 = 1, 3
            -3.0f, -2.0f, 4.0f, 1.0f, 5.0f, 0.0f, -1.0f, 2.0f // tok 1: top2 = 4, 2
        };
        auto r = moe_route_tokens(logits, 2, p, false, nullptr, 64);
        ASSERT_EQ(r.M, 2u);
        ASSERT_EQ(r.top_k, 2u);
        ASSERT_EQ(r.expert_ids[0], 1u);
        ASSERT_EQ(r.expert_ids[1], 3u);
        ASSERT_EQ(r.expert_ids[2], 4u);
        ASSERT_EQ(r.expert_ids[3], 2u);
        ASSERT_TRUE(std::fabs((r.expert_weights[0] + r.expert_weights[1]) - 1.0f) < 1e-5f);
        ASSERT_TRUE(std::fabs((r.expert_weights[2] + r.expert_weights[3]) - 1.0f) < 1e-5f);
        ASSERT_TRUE(r.expert_weights[0] > r.expert_weights[1]);
        ASSERT_TRUE(r.expert_weights[2] > r.expert_weights[3]);
        ASSERT_EQ(r.buckets.size(), 4u);
        // Verify gather/scatter round-trip consistency
        for (uint32_t m = 0; m < 2; ++m) {
            for (uint32_t k = 0; k < 2; ++k) {
                uint32_t pos = r.scatter_pos[m * 2 + k];
                ASSERT_EQ(r.gather_tok[pos], m);
            }
        }
    }

    // 2. Softmax with norm_w = false (OLMoE style)
    {
        MoeRoutingParams p;
        p.n_experts = 4;
        p.top_k = 2;
        p.gating_func = MoeGatingFunc::Softmax;
        p.normalize_weights = false;
        const float logits[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        auto r = moe_route_tokens(logits, 1, p, false, nullptr, 64);
        ASSERT_TRUE(std::fabs(r.expert_weights[0] - 0.25f) < 1e-6f);
        ASSERT_TRUE(std::fabs(r.expert_weights[1] - 0.25f) < 1e-6f);
    }

    // 3. Sigmoid + exp_probs_b + weights_scale (DeepSeek-V3 style)
    {
        MoeRoutingParams p;
        p.n_experts = 4;
        p.top_k = 2;
        p.gating_func = MoeGatingFunc::Sigmoid;
        p.normalize_weights = true;
        p.norm_eps = 1e-20f;
        p.weights_scale = 2.5f;

        const float logits[4] = {2.0f, 0.0f, 1.0f, -1.0f};
        // Bias pushes expert 3 above expert 2 for selection, while weights still use unbiased sigmoid(logits)!
        const float bias[4] = {0.0f, 0.0f, 0.0f, 5.0f};
        auto r = moe_route_tokens(logits, 1, p, false, bias, 64);
        ASSERT_EQ(r.expert_ids[0], 3u);
        ASSERT_EQ(r.expert_ids[1], 0u);
        const float p3 = 1.0f / (1.0f + std::exp(1.0f));
        const float p0 = 1.0f / (1.0f + std::exp(-2.0f));
        const float exp_w0 = (p3 / (p3 + p0)) * 2.5f;
        const float exp_w1 = (p0 / (p3 + p0)) * 2.5f;
        ASSERT_TRUE(std::fabs(r.expert_weights[0] - exp_w0) < 1e-5f);
        ASSERT_TRUE(std::fabs(r.expert_weights[1] - exp_w1) < 1e-5f);
    }

    // 4. SoftmaxWeight (top-k on raw logits, then softmax over selected top-k)
    {
        MoeRoutingParams p;
        p.n_experts = 4;
        p.top_k = 2;
        p.gating_func = MoeGatingFunc::SoftmaxWeight;
        p.normalize_weights = false;
        const float logits[4] = {1.0f, 3.0f, 2.0f, -10.0f};
        auto r = moe_route_tokens(logits, 1, p, false, nullptr, 64);
        ASSERT_EQ(r.expert_ids[0], 1u);
        ASSERT_EQ(r.expert_ids[1], 2u);
        const float e0 = 1.0f;
        const float e1 = std::exp(-1.0f);
        ASSERT_TRUE(std::fabs(r.expert_weights[0] - e0 / (e0 + e1)) < 1e-5f);
        ASSERT_TRUE(std::fabs(r.expert_weights[1] - e1 / (e0 + e1)) < 1e-5f);
    }

    // 5. Bucket splitting when > max_bucket_tm tokens hit same expert
    {
        MoeRoutingParams p;
        p.n_experts = 4;
        p.top_k = 1;
        p.gating_func = MoeGatingFunc::Softmax;
        p.normalize_weights = true;
        std::vector<float> logits(100 * 4, 0.0f);
        for (uint32_t m = 0; m < 100; ++m) {
            logits[m * 4 + 2] = 5.0f; // All 100 tokens choose expert 2
        }
        auto r = moe_route_tokens(logits.data(), 100, p, false, nullptr, 32);
        ASSERT_EQ(r.buckets.size(), 4u); // 32 + 32 + 32 + 4 = 100
        ASSERT_EQ(r.buckets[0].count, 32u);
        ASSERT_EQ(r.buckets[1].count, 32u);
        ASSERT_EQ(r.buckets[2].count, 32u);
        ASSERT_EQ(r.buckets[3].count, 4u);
        for (const auto& b : r.buckets) {
            ASSERT_EQ(b.expert_id, 2u);
        }
    }
}

TEST_CASE(emit_moe_router_and_shared_gate_4core) {
    // 1. BF16 Router + FP32 Softmax (Qwen3.6 E=256, M=1 & M=16)
    for (uint32_t M : {1u, 16u}) {
        MultiCoreCmdBuffer cmd;
        MoeRouterConfig cfg;
        cfg.M = M;
        cfg.hidden_size = 2048;
        cfg.n_experts = 256;
        cfg.weight_is_quantized = false;
        cfg.apply_gating_on_npu = true;
        cfg.gating_func = MoeGatingFunc::Softmax;
        uint32_t peak = emit_moe_router_4core(cmd, cfg);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
        }
    }

    // 2. Quantized W8 Router + FP32 Sigmoid (E=64, M=4)
    {
        MultiCoreCmdBuffer cmd;
        MoeRouterConfig cfg;
        cfg.M = 4;
        cfg.hidden_size = 2048;
        cfg.n_experts = 64;
        cfg.weight_is_quantized = true;
        cfg.weight_bits = 8;
        cfg.group_size = 32;
        cfg.apply_gating_on_npu = true;
        cfg.gating_func = MoeGatingFunc::Sigmoid;
        uint32_t peak = emit_moe_router_4core(cmd, cfg);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
        }
    }

    // 3. Shared gate with a scalar broadcast and a multi-tile reduction.
    for (uint32_t M : {1u, 32u, 257u}) {
        MultiCoreCmdBuffer cmd;
        MoeSharedGateConfig cfg;
        cfg.M = M;
        cfg.hidden_size = M > 32 ? 5104 : 2048;
        cfg.weight_bf16 = M != 32;
        uint32_t peak = emit_moe_shared_gate_4core(cmd, cfg);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
        }
    }
}

TEST_CASE(emit_moe_ffn_decode_4core_sparse_active_only) {
    // 1. Qwen3.6-35B-A3B config: H=2048, ffn_exp=512, top_k=8, W4/W4/W5 + gated shared expert W8/W8/W8
    {
        MultiCoreCmdBuffer cmd;
        MoeFfnDecodeConfig cfg;
        cfg.hidden_size = 2048;
        cfg.ffn_exp_size = 512;
        cfg.group_size = 32;
        cfg.gate_bits = 4;
        cfg.up_bits = 4;
        cfg.down_bits = 5;
        cfg.has_shared_expert = true;
        cfg.has_shared_gate = true;
        cfg.ffn_shexp_size = 512;
        cfg.shexp_gate_bits = 8;
        cfg.shexp_up_bits = 8;
        cfg.shexp_down_bits = 8;

        const uint8_t gu_tags[8] = {16, 17, 18, 19, 20, 21, 22, 23};
        const uint8_t dn_tags[8] = {24, 25, 26, 27, 28, 29, 5, 6};
        cfg.slots.resize(8);
        for (size_t k = 0; k < 8; ++k) {
            cfg.slots[k].tag_gate_w = gu_tags[k];
            cfg.slots[k].tag_gate_q = gu_tags[k];
            cfg.slots[k].tag_up_w = gu_tags[k];
            cfg.slots[k].tag_up_q = gu_tags[k];
            cfg.slots[k].tag_down_w = dn_tags[k];
            cfg.slots[k].tag_down_q = dn_tags[k];
            cfg.slots[k].offset_up_w = 1024 * 512;
            cfg.slots[k].offset_down_q = 1024 * 640;
        }
        auto scr = plan_moe_scratch_layout(1, cfg.hidden_size, cfg.ffn_exp_size, 8, cfg.ffn_shexp_size);
        cfg.offset_moe_swiglu = scr.packed_swiglu;
        cfg.offset_shexp_swiglu = scr.shexp_swiglu;

        uint32_t peak = emit_moe_ffn_decode_4core(cmd, cfg);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 50);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 50);
        }
    }

    // 2. OLMoE-1B-7B config: H=2048, ffn_exp=1024, top_k=8, W4/W4/W6, NO shared expert
    {
        MultiCoreCmdBuffer cmd;
        MoeFfnDecodeConfig cfg;
        cfg.hidden_size = 2048;
        cfg.ffn_exp_size = 1024;
        cfg.group_size = 32;
        cfg.gate_bits = 4;
        cfg.up_bits = 4;
        cfg.down_bits = 6;
        cfg.has_shared_expert = false;
        cfg.has_shared_gate = false;
        cfg.slots.resize(8);
        for (size_t k = 0; k < 8; ++k) {
            cfg.slots[k].tag_gate_w = static_cast<uint8_t>(16 + k);
            cfg.slots[k].tag_gate_q = static_cast<uint8_t>(16 + k);
            cfg.slots[k].tag_up_w = static_cast<uint8_t>(16 + k);
            cfg.slots[k].tag_up_q = static_cast<uint8_t>(16 + k);
            cfg.slots[k].tag_down_w = static_cast<uint8_t>(k < 6 ? 24 + k : 14 + (k - 6));
            cfg.slots[k].tag_down_q = cfg.slots[k].tag_down_w;
        }
        uint32_t peak = emit_moe_ffn_decode_4core(cmd, cfg);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 50);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 50);
        }
    }
}

TEST_CASE(scatter_tail_does_not_move_weight_dma_into_previous_output) {
    for (uint32_t nc : {1u, 2u, 4u}) {
        // 64 + 48 rows. A compact tail placed the weight DMA at 96 KiB,
        // which was still live as the first block's output.
        MoeRouteResult rows;
        rows.M = nc * 112u;
        rows.top_k = 2;
        MoeFfnPrefillConfig cfg;
        cfg.M = rows.M;
        cfg.hidden_size = 2048;
        cfg.ffn_exp_size = 512;
        cfg.emit_stage1_gather = false;
        cfg.vectorize_scatter_64lane = true;
        cfg.offset_routing_w_t = 64ull << 20;
        cfg.offset_scatter_t = 65ull << 20;
        MultiCoreCmdBuffer cmd(nc);
        ASSERT_TRUE(emit_moe_ffn_prefill_4core(cmd, cfg, rows) <= kLaneSize);
        for (uint32_t c = 0; c < nc; ++c) {
            const auto& bytes = cmd.core(c).gdma_bytes();
            std::vector<uint64_t> weight_dst;
            for (size_t pos = 0; pos < bytes.size();) {
                const auto* d = bytes.data() + pos;
                if (d[0] & 8u) { pos += DmaSysDesc::kSize; continue; }
                pos += DmaTensorDesc::kSize;
                uint64_t src, dst;
                std::memcpy(&src, d + 64, sizeof(src));
                std::memcpy(&dst, d + 72, sizeof(dst));
                src &= kAddrMask45;
                const uint64_t begin = make_tagged_addr(cfg.tag_act, cfg.offset_routing_w_t);
                if (src >= begin && src < begin + rows.M * rows.top_k * 4u)
                    weight_dst.push_back(dst & kAddrMask45);
            }
            ASSERT_EQ(weight_dst.size(), 4u);
            ASSERT_EQ(weight_dst[0], weight_dst[2]);
            ASSERT_EQ(weight_dst[1], weight_dst[3]);
        }
    }
}

TEST_CASE(prefill_indexed_rows_keep_compute_while_removing_token_dmas) {
    for (const uint32_t m : {32u, 67u}) {
        MoeRoutingParams rp;
        rp.n_experts = 16;
        rp.top_k = 4;
        std::vector<float> logits(m * rp.n_experts);
        for (uint32_t i = 0; i < logits.size(); ++i) logits[i] = static_cast<float>((i * 17) % 13);
        auto route = moe_route_tokens(logits.data(), m, rp, false, nullptr, 64);
        MoeFfnPrefillConfig cfg;
        cfg.M = m;
        cfg.hidden_size = 2048;
        cfg.ffn_exp_size = 512;
        cfg.vectorize_scatter_64lane = true;
        const auto s = plan_moe_scratch_layout(m, 2048, 512, rp.top_k);
        const auto reused = plan_moe_scratch_layout(m, 2048, 512, rp.top_k, 0, true);
        ASSERT_EQ(reused.packed_in, reused.packed_out);
        ASSERT_EQ(s.total_bytes - reused.total_bytes, uint64_t(m) * 2048u * rp.top_k * 2u);
        ASSERT_TRUE(s.gather_tok >= s.routing_w_t + m * rp.top_k * sizeof(float));
        ASSERT_TRUE(s.scatter_t >= s.gather_tok + m * rp.top_k * sizeof(uint32_t));
        ASSERT_TRUE(s.router_scores >= s.scatter_t + m * rp.top_k * sizeof(uint32_t));
        cfg.offset_packed_in = s.packed_in;
        cfg.offset_packed_swiglu = s.packed_swiglu;
        cfg.offset_packed_out = s.packed_out;
        cfg.offset_routing_w_t = s.routing_w_t;
        for (uint32_t width : {1u, 2u, 4u}) {
            MultiCoreCmdBuffer ref(width), indexed(width);
            emit_moe_ffn_prefill_4core(ref, cfg, route);
            auto via_rows = cfg;
            via_rows.offset_gather_tok = s.gather_tok;
            via_rows.offset_scatter_t = s.scatter_t;
            emit_moe_ffn_prefill_4core(indexed, via_rows, route);
            via_rows.direct_gather = true;
            via_rows.offset_norm_x = (1ull << 33) + 512;
            via_rows.offset_gather_tok += (1ull << 34);
            MultiCoreCmdBuffer direct(width);
            std::array<size_t,kCoreNum> bdc{}, gdma{};
            estimate_moe_ffn_prefill_bytes(via_rows, route, bdc, gdma, width);
            emit_moe_ffn_prefill_4core(direct, via_rows, route);
            for (uint32_t c = 0; c < width; ++c) {
                ASSERT_EQ(indexed.core(c).bdc_cmd_count(), ref.core(c).bdc_cmd_count());
                ASSERT_TRUE(indexed.core(c).gdma_cmd_count() + m * rp.top_k / width < ref.core(c).gdma_cmd_count());
                ASSERT_TRUE(direct.core(c).gdma_cmd_count() < indexed.core(c).gdma_cmd_count());
                ASSERT_TRUE(direct.core(c).bdc_size() <= bdc[c]);
                const auto& raw = direct.core(c).gdma_bytes();
                ASSERT_TRUE(raw.size() <= gdma[c]);
                std::set<uint64_t> indices;
                for (size_t off = 0; off < raw.size();) {
                    const auto* d = raw.data() + off;
                    if (d[0] & 8u) {
                        off += DmaSysDesc::kSize;
                        continue;
                    }
                    off += DmaTensorDesc::kSize;
                    auto read = [d](uint32_t byte) {
                        uint64_t w;
                        std::memcpy(&w, d + byte, sizeof(w));
                        return w & kAddrMask45;
                    };
                    if ((d[4] & 31u) == DmaGatherDesc{}.cmd_type &&
                        read(64) == make_tagged_addr(cfg.tag_act, via_rows.offset_norm_x)) {
                        ASSERT_EQ(extract_tag(read(72)), kTagLocalMem);
                        indices.insert(read(80));
                    }
                }
                for (const auto& bucket : route.buckets)
                    ASSERT_TRUE(indices.count(make_tagged_addr(cfg.tag_act,
                        via_rows.offset_gather_tok + uint64_t(bucket.row_offset) * 4)) == 1);
            }
        }
    }
}

TEST_CASE(emit_moe_ffn_prefill_4core_bucketed_sparse) {
    // 1. Qwen3.6-35B-A3B Prefill (M=32, E=256, top_k=8, W4/W4/W5 + gated shared expert)
    {
        MoeRoutingParams rp;
        rp.n_experts = 256;
        rp.top_k = 8;
        rp.gating_func = MoeGatingFunc::Softmax;
        rp.normalize_weights = true;

        std::vector<float> logits(32 * 256, -1.0f);
        for (uint32_t m = 0; m < 32; ++m) {
            for (uint32_t k = 0; k < 8; ++k) {
                uint32_t e = (m * 3 + k * 7) % 32; // Active subset of 32 out of 256 experts
                logits[m * 256 + e] = 5.0f - static_cast<float>(k) * 0.2f;
            }
        }
        auto route = moe_route_tokens(logits.data(), 32, rp, false, nullptr, 64);
        ASSERT_TRUE(route.buckets.size() <= 32u); // Strictly skips inactive experts!

        MultiCoreCmdBuffer cmd;
        MoeFfnPrefillConfig cfg;
        cfg.M = 32;
        cfg.hidden_size = 2048;
        cfg.ffn_exp_size = 512;
        cfg.gate_bits = 4;
        cfg.up_bits = 4;
        cfg.down_bits = 5;
        cfg.stride_gate = 1024 * 600;
        cfg.stride_up = 1024 * 600;
        cfg.stride_down = 1024 * 700;
        cfg.has_shared_expert = true;
        cfg.has_shared_gate = true;
        cfg.ffn_shexp_size = 512;
        cfg.shexp_gate_bits = 8;
        cfg.shexp_up_bits = 8;
        cfg.shexp_down_bits = 8;

        auto scr = plan_moe_scratch_layout(cfg.M, cfg.hidden_size, cfg.ffn_exp_size, 8, cfg.ffn_shexp_size);
        ASSERT_TRUE(scr.total_bytes > 0);
        ASSERT_TRUE(scr.packed_in >= scr.packed_swiglu + static_cast<uint64_t>(cfg.M) * 8u * cfg.ffn_exp_size * 2ULL);
        ASSERT_TRUE(scr.packed_out >= scr.packed_in + static_cast<uint64_t>(cfg.M) * 8u * cfg.hidden_size * 2ULL);
        ASSERT_TRUE(scr.shexp_gate_f >= scr.shexp_out + static_cast<uint64_t>(cfg.M) * cfg.hidden_size * 2ULL);
        cfg.offset_packed_in = scr.packed_in;
        cfg.offset_packed_swiglu = scr.packed_swiglu;
        cfg.offset_packed_out = scr.packed_out;
        cfg.offset_shexp_swiglu = scr.shexp_swiglu;
        cfg.offset_shexp_out = scr.shexp_out;
        cfg.offset_shexp_gate_f = scr.shexp_gate_f;

        uint32_t peak = emit_moe_ffn_prefill_4core(cmd, cfg, route);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 100);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 100);
        }
    }

    // 2. OLMoE-1B-7B Prefill (M=16, E=64, top_k=8, W4/W4/W6, no shared expert)
    {
        MoeRoutingParams rp;
        rp.n_experts = 64;
        rp.top_k = 8;
        rp.gating_func = MoeGatingFunc::Softmax;
        rp.normalize_weights = false;

        std::vector<float> logits(16 * 64, 0.0f);
        for (uint32_t m = 0; m < 16; ++m) {
            for (uint32_t k = 0; k < 8; ++k) {
                logits[m * 64 + ((m + k) % 16)] = 2.0f;
            }
        }
        auto route = moe_route_tokens(logits.data(), 16, rp, false, nullptr, 64);

        MultiCoreCmdBuffer cmd;
        MoeFfnPrefillConfig cfg;
        cfg.M = 16;
        cfg.hidden_size = 2048;
        cfg.ffn_exp_size = 1024;
        cfg.gate_bits = 4;
        cfg.up_bits = 4;
        cfg.down_bits = 6;
        cfg.stride_gate = 1024 * 1200;
        cfg.stride_up = 1024 * 1200;
        cfg.stride_down = 1024 * 1600;
        cfg.has_shared_expert = false;
        cfg.has_shared_gate = false;

        uint32_t peak = emit_moe_ffn_prefill_4core(cmd, cfg, route);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 50);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 50);
        }
    }
}

TEST_CASE(template_append_bit_exact_equivalence) {
    // Verify CoreCmdStream::append_template matches direct emit byte-for-byte
    // when starting from non-zero (bdc_id, gdma_id)!
    const uint32_t M = 8, K = 256, N = 256;
    constexpr uint64_t kShift = 34;
    auto sbase = [](uint8_t k) { return static_cast<uint64_t>(k + 1u) << kShift; };

    MultiCoreCmdBuffer tpl_buf;
    for (uint32_t c = 0; c < kCoreNum; ++c) tpl_buf.core(c).set_record_cmd_offsets(true);
    Dq2MatMulConfig tpl_cfg;
    tpl_cfg.M = M;
    tpl_cfg.K = K;
    tpl_cfg.N = N;
    tpl_cfg.group_size = 32;
    tpl_cfg.weight_bits = 4;
    tpl_cfg.tag_input = 4;
    tpl_cfg.offset_input = sbase(0);
    tpl_cfg.tag_output = 4;
    tpl_cfg.offset_output = sbase(1);
    tpl_cfg.tag_weight = 9;
    tpl_cfg.tag_scale_zp = 9;
    tpl_cfg.offset_weight = sbase(2);
    tpl_cfg.offset_scale_zp = sbase(3);
    tpl_cfg.allow_k_outer_resident_y = true;
    tpl_cfg.emit_barriers = false;
    emit_dq2_matmul_4core(tpl_buf, tpl_cfg);

    // Extract per-core templates
    std::array<CoreCmdTemplate, kCoreNum> tpls;
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        const auto& st = tpl_buf.core(c);
        auto& out = tpls[c];
        out.bdc_bytes = st.bdc_bytes();
        out.gdma_bytes = st.gdma_bytes();
        out.bdc_count = st.bdc_cmd_count();
        out.gdma_count = st.gdma_cmd_count();
        for (uint32_t off : st.bdc_cmd_offsets()) {
            uint64_t w = 0;
            std::memcpy(&w, out.bdc_bytes.data() + off, sizeof(w));
            if (((w >> 17) & kCmdIdDepEnable) != 0) out.bdc_dep_offs.push_back(off);
        }
        const auto& g_offs = st.gdma_cmd_offsets();
        for (size_t i = 0; i < g_offs.size(); ++i) {
            uint32_t off = g_offs[i];
            size_t sz = (i + 1 < g_offs.size()) ? (g_offs[i + 1] - off) : (out.gdma_bytes.size() - off);
            uint32_t wd = 0;
            std::memcpy(&wd, out.gdma_bytes.data() + off + 8u, sizeof(wd));
            if ((wd & kCmdIdDepEnable) != 0) out.gdma_dep_offs.push_back(off);
            if (sz == DmaTensorDesc::kSize) {
                for (int side = 0; side < 2; ++side) {
                    bool is_dst = (side == 1);
                    uint64_t w = 0;
                    std::memcpy(&w, out.gdma_bytes.data() + off + (is_dst ? 72u : 64u), sizeof(w));
                    uint64_t a = w & kAddrMask45;
                    if (extract_tag(a) != kTagLocalMem) {
                        uint64_t ro = extract_offset(a);
                        uint8_t k = static_cast<uint8_t>((ro >> kShift) - 1u);
                        out.relocs.push_back(CoreCmdReloc{off, k, is_dst, ro - sbase(k)});
                    }
                }
            }
        }
    }

    // Build two streams starting from identical non-zero barrier state:
    // direct emission vs append_template with distinct target offsets/tags!
    MultiCoreCmdBuffer ref_cmd, fast_cmd;
    ref_cmd.emit_all_cores_barrier(0x18);
    fast_cmd.emit_all_cores_barrier(0x18);

    Dq2MatMulConfig live_cfg = tpl_cfg;
    live_cfg.tag_input = 5;
    live_cfg.offset_input = 0x12000ULL;
    live_cfg.tag_output = 6;
    live_cfg.offset_output = 0x34000ULL;
    live_cfg.tag_weight = 11;
    live_cfg.offset_weight = 0x56000ULL;
    live_cfg.tag_scale_zp = 12;
    live_cfg.offset_scale_zp = 0x78000ULL;
    emit_dq2_matmul_4core(ref_cmd, live_cfg);

    const uint8_t tags[4] = {5, 6, 11, 12};
    const uint64_t bases[4] = {0x12000ULL, 0x34000ULL, 0x56000ULL, 0x78000ULL};
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        fast_cmd.core(c).append_template(tpls[c], tags, bases);
    }

    ref_cmd.finalize();
    fast_cmd.finalize();
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        ASSERT_EQ(fast_cmd.core(c).bdc_cmd_count(), ref_cmd.core(c).bdc_cmd_count());
        ASSERT_EQ(fast_cmd.core(c).gdma_cmd_count(), ref_cmd.core(c).gdma_cmd_count());
        ASSERT_EQ(fast_cmd.core(c).bdc_bytes().size(), ref_cmd.core(c).bdc_bytes().size());
        ASSERT_EQ(fast_cmd.core(c).gdma_bytes().size(), ref_cmd.core(c).gdma_bytes().size());
        ASSERT_EQ(std::memcmp(fast_cmd.core(c).bdc_bytes().data(),
                              ref_cmd.core(c).bdc_bytes().data(),
                              ref_cmd.core(c).bdc_bytes().size()), 0);
        ASSERT_EQ(std::memcmp(fast_cmd.core(c).gdma_bytes().data(),
                              ref_cmd.core(c).gdma_bytes().data(),
                              ref_cmd.core(c).gdma_bytes().size()), 0);
    }
}

TEST_CASE(ncore_moe_decode_and_prefill_1_2_4_cores) {
    for (uint32_t nc : {1u, 2u, 4u}) {
        // 1. Router
        {
            MultiCoreCmdBuffer cmd(nc);
            MoeRouterConfig rc;
            rc.M = 16;
            rc.hidden_size = 2048;
            rc.n_experts = 64;
            rc.gating_func = MoeGatingFunc::Softmax;
            uint32_t peak = emit_moe_router_4core(cmd, rc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < nc; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0 && cmd.core(c).gdma_cmd_count() > 0);
            }
            for (uint32_t c = nc; c < kCoreNum; ++c) {
                ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
                ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 0u);
            }
        }
        // 2. Decode (with shared expert)
        {
            MultiCoreCmdBuffer cmd(nc);
            MoeFfnDecodeConfig dc;
            dc.hidden_size = 2048;
            dc.ffn_exp_size = 512;
            dc.group_size = 32;
            dc.gate_bits = 4; dc.up_bits = 4; dc.down_bits = 6;
            dc.slots.resize(8);
            for (uint32_t s = 0; s < 8; ++s) {
                dc.slots[s].tag_gate_w = static_cast<uint8_t>(16 + s);
                dc.slots[s].tag_gate_q = static_cast<uint8_t>(16 + s);
                dc.slots[s].tag_up_w = static_cast<uint8_t>(16 + s);
                dc.slots[s].tag_up_q = static_cast<uint8_t>(16 + s);
                dc.slots[s].tag_down_w = static_cast<uint8_t>(24 + s);
                dc.slots[s].tag_down_q = static_cast<uint8_t>(24 + s);
            }
            dc.has_shared_expert = true;
            dc.has_shared_gate = true;
            dc.ffn_shexp_size = 512;
            uint32_t peak = emit_moe_ffn_decode_4core(cmd, dc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < nc; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20u);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 20u);
            }
            for (uint32_t c = nc; c < kCoreNum; ++c) {
                ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
                ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 0u);
            }
        }
        // 3. Prefill (OLMoE shape)
        {
            MoeRoutingParams rp;
            rp.n_experts = 64;
            rp.top_k = 8;
            rp.gating_func = MoeGatingFunc::Softmax;
            rp.normalize_weights = false;
            std::vector<float> logits(16 * 64, 0.0f);
            for (uint32_t m = 0; m < 16; ++m) {
                for (uint32_t k = 0; k < 8; ++k) logits[m * 64 + ((m + k) % 16)] = 2.0f;
            }
            auto route = moe_route_tokens(logits.data(), 16, rp, false, nullptr, 64);

            MultiCoreCmdBuffer cmd(nc);
            MoeFfnPrefillConfig pc;
            pc.M = 16;
            pc.hidden_size = 2048;
            pc.ffn_exp_size = 1024;
            pc.gate_bits = 4; pc.up_bits = 4; pc.down_bits = 6;
            pc.stride_gate = 1024 * 1200;
            pc.stride_up = 1024 * 1200;
            pc.stride_down = 1024 * 1600;
            pc.has_shared_expert = false;
            uint32_t peak = emit_moe_ffn_prefill_4core(cmd, pc, route);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < nc; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 50u);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 50u);
            }
            for (uint32_t c = nc; c < kCoreNum; ++c) {
                ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
                ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 0u);
            }
        }
        // 4. Decode ExpertParallel & SharedExp Prefill (1/2/4-core + non-zero core_start)
        {
            const uint32_t cs = (nc == 1u) ? 3u : ((nc == 2u) ? 2u : 0u);
            MultiCoreCmdBuffer cmd(nc, cs);
            MoeFfnDecodeConfig dc;
            dc.hidden_size = 2048;
            dc.ffn_exp_size = 512;
            dc.group_size = 32;
            dc.gate_bits = 4; dc.up_bits = 4; dc.down_bits = 5;
            dc.decode_mode = MoeDecodeMode::ExpertParallel;
            dc.routing_w_eu_padded = true;
            dc.max_phase2_tn = 512;
            dc.slots.resize(8);
            for (uint32_t s = 0; s < 8; ++s) {
                dc.slots[s].tag_gate_w = static_cast<uint8_t>(16 + s);
                dc.slots[s].tag_gate_q = static_cast<uint8_t>(16 + s);
                dc.slots[s].tag_up_w = static_cast<uint8_t>(16 + s);
                dc.slots[s].tag_up_q = static_cast<uint8_t>(16 + s);
                dc.slots[s].tag_down_w = static_cast<uint8_t>(24 + s);
                dc.slots[s].tag_down_q = static_cast<uint8_t>(24 + s);
            }
            dc.has_shared_expert = true;
            dc.has_shared_gate = true;
            dc.ffn_shexp_size = 512;
            uint32_t peak = emit_moe_ffn_decode_4core(cmd, dc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < nc; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20u);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 20u);
            }
            for (uint32_t c = nc; c < kCoreNum; ++c) {
                ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
                ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 0u);
            }

            MultiCoreCmdBuffer shc(nc, cs);
            MoeFfnPrefillConfig sc;
            sc.M = 8;
            sc.hidden_size = 2048;
            sc.ffn_exp_size = 512;
            sc.has_shared_expert = true;
            sc.has_shared_gate = true;
            sc.ffn_shexp_size = 512;
            uint32_t sh_peak = emit_moe_shared_expert_prefill_4core(shc, sc);
            ASSERT_TRUE(sh_peak > 0 && sh_peak <= kLaneSize);
            shc.finalize();
            for (uint32_t c = 0; c < nc; ++c) {
                ASSERT_TRUE(shc.core(c).bdc_cmd_count() > 10u);
                ASSERT_TRUE(shc.core(c).gdma_cmd_count() > 10u);
            }
            for (uint32_t c = nc; c < kCoreNum; ++c) {
                ASSERT_EQ(shc.core(c).bdc_cmd_count(), 0u);
                ASSERT_EQ(shc.core(c).gdma_cmd_count(), 0u);
            }
        }
    }
}

TEST_CASE(emit_moe_ffn_decode_4core_modes_zb_ep_legacy) {
    auto make_qwen36_cfg = [](MoeDecodeMode mode, uint32_t p2_tn, bool eu_pad) {
        MoeFfnDecodeConfig cfg;
        cfg.hidden_size = 2048;
        cfg.ffn_exp_size = 512;
        cfg.group_size = 32;
        cfg.gate_bits = 4;
        cfg.up_bits = 4;
        cfg.down_bits = 5;
        cfg.has_shared_expert = true;
        cfg.has_shared_gate = true;
        cfg.ffn_shexp_size = 512;
        cfg.shexp_gate_bits = 8;
        cfg.shexp_up_bits = 8;
        cfg.shexp_down_bits = 8;
        cfg.decode_mode = mode;
        cfg.max_phase2_tn = p2_tn;
        cfg.routing_w_eu_padded = eu_pad;

        const uint8_t gu_tags[8] = {16, 17, 18, 19, 20, 21, 22, 23};
        const uint8_t dn_tags[8] = {24, 25, 26, 27, 28, 29, 5, 6};
        cfg.slots.resize(8);
        for (size_t k = 0; k < 8; ++k) {
            cfg.slots[k].tag_gate_w = gu_tags[k];
            cfg.slots[k].tag_gate_q = gu_tags[k];
            cfg.slots[k].tag_up_w = gu_tags[k];
            cfg.slots[k].tag_up_q = gu_tags[k];
            cfg.slots[k].tag_down_w = dn_tags[k];
            cfg.slots[k].tag_down_q = dn_tags[k];
            cfg.slots[k].offset_up_w = 1024 * 512;
            cfg.slots[k].offset_down_q = 1024 * 640;
        }
        auto scr = plan_moe_scratch_layout(1, cfg.hidden_size, cfg.ffn_exp_size, 8, cfg.ffn_shexp_size);
        cfg.offset_moe_swiglu = scr.packed_swiglu;
        cfg.offset_shexp_swiglu = scr.shexp_swiglu;
        cfg.offset_ep_partial = scr.ep_partial;
        return cfg;
    };

    uint32_t legacy_gdma = 0, zb_gdma = 0, ep_gdma = 0;
    for (MoeDecodeMode m : {MoeDecodeMode::Legacy, MoeDecodeMode::ZeroBubble, MoeDecodeMode::ExpertParallel}) {
        for (uint32_t tn : {256u, 512u}) {
            MultiCoreCmdBuffer cmd;
            auto cfg = make_qwen36_cfg(m, tn, m != MoeDecodeMode::Legacy);
            uint32_t peak = emit_moe_ffn_decode_4core(cmd, cfg);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 20);
            }
            if (tn == 512u) {
                if (m == MoeDecodeMode::Legacy) legacy_gdma = cmd.core(0).gdma_cmd_count();
                if (m == MoeDecodeMode::ZeroBubble) zb_gdma = cmd.core(0).gdma_cmd_count();
                if (m == MoeDecodeMode::ExpertParallel) ep_gdma = cmd.core(0).gdma_cmd_count();
            }
        }
    }
    // ZeroBubble eliminates repeated X/ws DMAs & intermediate WcTs compared to Legacy;
    // ExpertParallel eliminates intermediate SwiGLU DDR round-trip as well.
    ASSERT_TRUE(zb_gdma < legacy_gdma);
    ASSERT_TRUE(ep_gdma < legacy_gdma);

    // OLMoE-1B-7B (no shared expert, ffn_exp=1024, W4/W4/W6) in all 3 modes
    for (MoeDecodeMode m : {MoeDecodeMode::Legacy, MoeDecodeMode::ZeroBubble, MoeDecodeMode::ExpertParallel}) {
        MultiCoreCmdBuffer cmd;
        MoeFfnDecodeConfig cfg;
        cfg.hidden_size = 2048;
        cfg.ffn_exp_size = 1024;
        cfg.group_size = 32;
        cfg.gate_bits = 4;
        cfg.up_bits = 4;
        cfg.down_bits = 6;
        cfg.has_shared_expert = false;
        cfg.has_shared_gate = false;
        cfg.decode_mode = m;
        cfg.max_phase2_tn = 512;
        cfg.routing_w_eu_padded = (m != MoeDecodeMode::Legacy);
        cfg.slots.resize(8);
        for (size_t k = 0; k < 8; ++k) {
            cfg.slots[k].tag_gate_w = static_cast<uint8_t>(16 + k);
            cfg.slots[k].tag_gate_q = static_cast<uint8_t>(16 + k);
            cfg.slots[k].tag_up_w = static_cast<uint8_t>(16 + k);
            cfg.slots[k].tag_up_q = static_cast<uint8_t>(16 + k);
            cfg.slots[k].tag_down_w = static_cast<uint8_t>(k < 6 ? 24 + k : 14 + (k - 6));
            cfg.slots[k].tag_down_q = cfg.slots[k].tag_down_w;
        }
        auto scr = plan_moe_scratch_layout(1, cfg.hidden_size, cfg.ffn_exp_size, 8, 0);
        cfg.offset_moe_swiglu = scr.packed_swiglu;
        cfg.offset_ep_partial = scr.ep_partial;
        uint32_t peak = emit_moe_ffn_decode_4core(cmd, cfg);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 20);
        }
    }
}

TEST_CASE(core_cmd_stream_external_buffer_bit_exact) {
    // Verify CoreCmdStream external mapped-buffer mode + finalize_in_workers
    // produces byte-for-byte identical BDC and GDMA streams to heap vector mode.
    MoeRoutingParams rp;
    rp.n_experts = 64;
    rp.top_k = 8;
    rp.gating_func = MoeGatingFunc::Softmax;
    rp.normalize_weights = true;
    std::vector<float> logits(8 * 64, -1.0f);
    for (uint32_t m = 0; m < 8; ++m) {
        for (uint32_t k = 0; k < 8; ++k) {
            logits[m * 64 + ((m * 2 + k) % 16)] = 4.0f - 0.1f * static_cast<float>(k);
        }
    }
    auto route = moe_route_tokens(logits.data(), 8, rp, false, nullptr, 64);

    MoeFfnPrefillConfig cfg;
    cfg.M = 8;
    cfg.hidden_size = 2048;
    cfg.ffn_exp_size = 512;
    cfg.gate_bits = 4;
    cfg.up_bits = 4;
    cfg.down_bits = 5;
    cfg.stride_gate = 1024 * 600;
    cfg.stride_up = 1024 * 600;
    cfg.stride_down = 1024 * 700;
    cfg.has_shared_expert = false;
    cfg.vectorize_scatter_64lane = true;
    cfg.cross_bucket_zero_bubble = true;
    auto scr = plan_moe_scratch_layout(cfg.M, cfg.hidden_size, cfg.ffn_exp_size, 8, 0);
    cfg.offset_packed_in = scr.packed_in;
    cfg.offset_packed_swiglu = scr.packed_swiglu;
    cfg.offset_packed_out = scr.packed_out;

    // Reference: heap vector mode
    MultiCoreCmdBuffer ref_cmd;
    uint32_t ref_peak = emit_moe_ffn_prefill_4core(ref_cmd, cfg, route);
    ASSERT_TRUE(ref_peak > 0 && ref_peak <= kLaneSize);
    ref_cmd.finalize();

    // Estimate bytes and bind external buffers
    std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
    estimate_moe_ffn_prefill_bytes(cfg, route, bdc_cap, gdma_cap);
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        ASSERT_TRUE(bdc_cap[c] >= ref_cmd.core(c).bdc_bytes().size());
        ASSERT_TRUE(gdma_cap[c] >= ref_cmd.core(c).gdma_bytes().size());
    }

    std::array<std::vector<uint8_t>, kCoreNum> ext_bdc, ext_gdma;
    MultiCoreCmdBuffer ext_cmd;
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        ext_bdc[c].assign(bdc_cap[c], 0xCC);
        ext_gdma[c].assign(gdma_cap[c], 0xCC);
        ext_cmd.core(c).bind_external_buffers(ext_bdc[c].data(), ext_bdc[c].size(),
                                              ext_gdma[c].data(), ext_gdma[c].size());
    }
    std::array<uint32_t, kCoreNum> cb_seen = {0, 0, 0, 0};
    auto on_fin = [&cb_seen](uint32_t core_id, size_t bdc_sz, size_t gdma_sz) {
        if (bdc_sz > 0 && gdma_sz > 0) cb_seen[core_id] = 1;
    };
    uint32_t ext_peak = emit_moe_ffn_prefill_4core(ext_cmd, cfg, route, true, on_fin);
    ASSERT_EQ(ext_peak, ref_peak);
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        ASSERT_EQ(cb_seen[c], 1u);
        ASSERT_EQ(ext_cmd.core(c).bdc_size(), ref_cmd.core(c).bdc_bytes().size());
        ASSERT_EQ(ext_cmd.core(c).gdma_size(), ref_cmd.core(c).gdma_bytes().size());
        ASSERT_EQ(std::memcmp(ext_cmd.core(c).bdc_data(),
                              ref_cmd.core(c).bdc_bytes().data(),
                              ref_cmd.core(c).bdc_bytes().size()), 0);
        ASSERT_EQ(std::memcmp(ext_cmd.core(c).gdma_data(),
                              ref_cmd.core(c).gdma_bytes().data(),
                              ref_cmd.core(c).gdma_bytes().size()), 0);
    }
}

TEST_CASE(emit_moe_prefill_wave_split_shexp_and_cb_bucketing) {
    // 1. Static Shared Expert prefill/CB command stream (M=4, 8, 64, gated & ungated)
    for (uint32_t M : {4u, 8u, 64u}) {
        for (bool has_gate : {false, true}) {
            MultiCoreCmdBuffer cmd;
            MoeFfnPrefillConfig cfg;
            cfg.M = M;
            cfg.hidden_size = 2048;
            cfg.ffn_exp_size = 512;
            cfg.has_shared_expert = true;
            cfg.has_shared_gate = has_gate;
            cfg.ffn_shexp_size = 512;
            cfg.shexp_gate_bits = 8;
            cfg.shexp_up_bits = 8;
            cfg.shexp_down_bits = 8;
            auto scr = plan_moe_scratch_layout(M, cfg.hidden_size, cfg.ffn_exp_size, 8, cfg.ffn_shexp_size);
            cfg.offset_shexp_swiglu = scr.shexp_swiglu;
            cfg.offset_shexp_out = scr.shexp_out;
            cfg.offset_shexp_gate_f = scr.shexp_gate_f;
            uint32_t peak = emit_moe_shared_expert_prefill_4core(cmd, cfg);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 10);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 10);
            }
        }
    }

    // 2. Wave-Split (Wave 0 + Wave 1) with external SharedExp + 64-lane vectorized Scatter-Reduce
    {
        MoeRoutingParams rp;
        rp.n_experts = 256;
        rp.top_k = 8;
        rp.gating_func = MoeGatingFunc::Softmax;
        rp.normalize_weights = true;
        std::vector<float> logits(64 * 256, -2.0f);
        for (uint32_t m = 0; m < 64; ++m) {
            for (uint32_t k = 0; k < 8; ++k) {
                logits[m * 256 + ((m * 5 + k * 3) % 48)] = 5.0f - 0.1f * static_cast<float>(k);
            }
        }
        auto route = moe_route_tokens(logits.data(), 64, rp, false, nullptr, 64);
        ASSERT_TRUE(route.buckets.size() >= 12u);
        uint32_t split_bk = static_cast<uint32_t>(route.buckets.size() / 3u);

        MoeFfnPrefillConfig base;
        base.M = 64;
        base.hidden_size = 2048;
        base.ffn_exp_size = 512;
        base.gate_bits = 4;
        base.up_bits = 4;
        base.down_bits = 5;
        base.stride_gate = 1024 * 600;
        base.stride_up = 1024 * 600;
        base.stride_down = 1024 * 700;
        base.has_shared_expert = true;
        base.has_shared_gate = true;
        base.ffn_shexp_size = 512;
        base.shexp_gate_bits = 8;
        base.shexp_up_bits = 8;
        base.shexp_down_bits = 8;
        base.emit_shared_expert = false;
        base.vectorize_scatter_64lane = true;
        base.cross_bucket_zero_bubble = true;
        auto scr = plan_moe_scratch_layout(64, base.hidden_size, base.ffn_exp_size, 8, base.ffn_shexp_size);
        base.offset_packed_in = scr.packed_in;
        base.offset_packed_swiglu = scr.packed_swiglu;
        base.offset_packed_out = scr.packed_out;
        base.offset_shexp_swiglu = scr.shexp_swiglu;
        base.offset_shexp_out = scr.shexp_out;
        base.offset_shexp_gate_f = scr.shexp_gate_f;
        base.offset_routing_w_t = scr.routing_w_t;

        // Wave 0: Gather + buckets [0, split_bk)
        MoeFfnPrefillConfig w0 = base;
        w0.emit_stage1_gather = true;
        w0.emit_stage4_scatter = false;
        w0.bucket_begin = 0;
        w0.bucket_end = split_bk;
        MultiCoreCmdBuffer cmd0;
        uint32_t p0 = emit_moe_ffn_prefill_4core(cmd0, w0, route);
        ASSERT_TRUE(p0 > 0 && p0 <= kLaneSize);
        cmd0.finalize();

        // Wave 1: buckets [split_bk, nb) + Scatter-Reduce (with external shexp add + residual add)
        MoeFfnPrefillConfig w1 = base;
        w1.emit_stage1_gather = false;
        w1.emit_stage4_scatter = true;
        w1.bucket_begin = split_bk;
        w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
        MultiCoreCmdBuffer cmd1;
        uint32_t p1 = emit_moe_ffn_prefill_4core(cmd1, w1, route);
        ASSERT_TRUE(p1 > 0 && p1 <= kLaneSize);
        cmd1.finalize();

        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd0.core(c).bdc_cmd_count() > 20);
            ASSERT_TRUE(cmd1.core(c).bdc_cmd_count() > 20);
        }
    }

    // 3. CB B=8 deduplicated expert-union bucketing: verify shared experts merge into m>1 buckets
    {
        MoeRoutingParams rp;
        rp.n_experts = 64;
        rp.top_k = 8;
        rp.gating_func = MoeGatingFunc::Softmax;
        rp.normalize_weights = true;
        std::vector<float> logits(8 * 64, -3.0f);
        // 8 tokens share overlapping hot experts 0..15 -> strictly fewer buckets than 8*8=64
        for (uint32_t m = 0; m < 8; ++m) {
            for (uint32_t k = 0; k < 8; ++k) {
                uint32_t e = (k < 4) ? k : (4 + ((m + k) % 12));
                logits[m * 64 + e] = 6.0f - 0.2f * static_cast<float>(k);
            }
        }
        auto route = moe_route_tokens(logits.data(), 8, rp, false, nullptr, 64);
        ASSERT_TRUE(route.buckets.size() <= 16u);
        uint32_t total_assigned = 0;
        uint32_t max_bucket_m = 0;
        for (const auto& bk : route.buckets) {
            total_assigned += bk.count;
            if (bk.count > max_bucket_m) max_bucket_m = bk.count;
        }
        ASSERT_EQ(total_assigned, 64u);
        ASSERT_EQ(max_bucket_m, 8u); // hot experts 0..3 hit by all 8 tokens -> read weight ONCE!
    }
}

TEST_CASE(test_moe_sliced_layout_router_topk_and_onchip_decode_ncores) {
    MoeSlicedWeightLayout invalid;
    ASSERT_TRUE(!plan_moe_sliced_weight_layout(512, 2048, 65536, 4, 32, 0, invalid));
    ASSERT_TRUE(!plan_moe_sliced_weight_layout(512, 2048, 256, 3, 32, 0, invalid));
    ASSERT_TRUE(!plan_moe_sliced_weight_layout(512, 2048, 256, 4, 0, 0, invalid));
    ASSERT_TRUE(!plan_moe_sliced_weight_layout(512, 2048, 256, 6, 32, kSymZpQ4_0, invalid));
    ASSERT_TRUE(!invalid.enabled());
    // 1. plan_moe_sliced_weight_layout across Qwen3.6 (W4/W5/W6/W8, 4B & 2B scale) & OLMoE
    struct Shape { uint32_t E, N, K, bits; uint16_t zp; };
    const Shape shapes[] = {
        {256,  512, 2048, 4, 0},          // Qwen3.6 gate/up W4 4B
        {256,  512, 2048, 4, kSymZpQ4_0}, // Qwen3.6 gate/up W4 2B sym
        {256,  512, 2048, 5, 0},          // Qwen3.6 gate/up W5
        {256,  512, 2048, 6, 0},          // Qwen3.6 gate/up W6
        {256,  512, 2048, 8, kSymZpQ8_0}, // Qwen3.6 gate/up W8 2B sym
        {256, 2048,  512, 4, kSymZpQ4_0}, // Qwen3.6 down W4 2B sym
        {256, 2048,  512, 5, 0},          // Qwen3.6 down W5
        {256, 2048,  128, 5, 0},          // TP=4 sub-superblock down W5 (K=128)
        {256, 2048,  384, 5, 0},          // TP=4 sub-superblock down W5 (K=384)
        {256, 2048,  128, 6, 0},          // TP=4 sub-superblock down W6 (K=128)
        { 64, 1024, 2048, 4, 0},          // OLMoE gate/up W4
        { 64, 2048, 1024, 6, 0},          // OLMoE down W6
    };
    for (const auto& s : shapes) {
        MoeSlicedWeightLayout lay;
        ASSERT_TRUE(plan_moe_sliced_weight_layout(s.N, s.K, s.E, s.bits, 32, s.zp, lay));
        ASSERT_TRUE(lay.enabled());
        ASSERT_EQ(lay.n_slices % 4u, 0u);
        ASSERT_EQ(lay.slice_n % 16u, 0u);
        ASSERT_EQ(lay.n_slices * lay.slice_n, s.N);
        // Hardware DMA_gather 16-bit src_hstride <= 65535 (INT32 elements => <= 256 KiB per expert slice)
        ASSERT_TRUE(lay.w0_exp_stride / 4u <= 65535u);
        ASSERT_TRUE(lay.q_exp_stride / 4u <= 65535u);
        if (lay.w1_exp_stride > 0) {
            ASSERT_TRUE(lay.w1_exp_stride / 4u <= 65535u);
        }
        const uint32_t expected_qb = (s.zp != 0) ? 2u : 4u;
        ASSERT_EQ(lay.q_elem_bytes, expected_qb);
        ASSERT_EQ(lay.q_exp_stride, static_cast<uint64_t>(lay.slice_n) * (s.K / 32u) * expected_qb);
    }

    // 2. On-Chip Iterative Top-K Router across Softmax/Sigmoid/SoftmaxWeight, bias, and 1/2/4 cores
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (MoeGatingFunc gf : {MoeGatingFunc::Softmax, MoeGatingFunc::Sigmoid, MoeGatingFunc::SoftmaxWeight}) {
            for (bool bias : {false, true}) {
                for (uint32_t width : {1u, 2u, 3u, 4u, 8u}) {
                    MultiCoreCmdBuffer cmd(nc);
                    MoeRouterTopKConfig rcfg;
                    rcfg.M = width;
                    rcfg.hidden_size = 2048;
                    rcfg.n_experts = (gf == MoeGatingFunc::Sigmoid) ? 64u : 256u;
                    rcfg.top_k = 8;
                    rcfg.gating_func = gf;
                    rcfg.normalize_weights = (gf != MoeGatingFunc::SoftmaxWeight);
                    rcfg.has_exp_probs_bias = bias;
                    rcfg.weights_scale = (gf == MoeGatingFunc::Sigmoid) ? 2.5f : 1.0f;
                    rcfg.norm_eps = 1e-20f;
                    uint16_t msg = 0x18;
                    uint32_t peak = emit_moe_router_topk_4core(cmd, rcfg, msg);
                    ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
                    cmd.finalize();
                    for (uint32_t c = 0; c < nc; ++c) {
                        ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
                        ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
                    }
                    for (uint32_t c = nc; c < kCoreNum; ++c) {
                        ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
                        ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 0u);
                    }
                }
            }
        }
    }

    // 3. On-Chip GDMA_gather 1-Launch MoE Decode across 1/2/4 cores, W4/W5/W6/W8, 4B/2B sym scale, shared expert
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (uint32_t bits : {4u, 5u, 6u, 8u}) {
            const uint16_t zp = (bits == 4u) ? kSymZpQ4_0 : (bits == 8u ? kSymZpQ8_0 : 0u);
            MultiCoreCmdBuffer cmd(nc);
            MoeFfnOnChipDecodeConfig cfg;
            cfg.hidden_size = 2048;
            cfg.ffn_exp_size = 512;
            cfg.n_experts = 256;
            cfg.top_k = 8;
            cfg.group_size = 32;
            cfg.gate_bits = bits;
            cfg.up_bits = bits;
            cfg.down_bits = bits;
            cfg.gate_sym_zp = zp;
            cfg.up_sym_zp = zp;
            cfg.down_sym_zp = zp;
            ASSERT_TRUE(plan_moe_sliced_weight_layout(512, 2048, 256, bits, 32, zp, cfg.gate_sliced));
            ASSERT_TRUE(plan_moe_sliced_weight_layout(512, 2048, 256, bits, 32, zp, cfg.up_sliced));
            ASSERT_TRUE(plan_moe_sliced_weight_layout(2048, 512, 256, bits, 32, zp, cfg.down_sliced));
            cfg.has_shared_expert = true;
            cfg.has_shared_gate = true;
            cfg.ffn_shexp_size = 512;
            cfg.shexp_gate_bits = 8;
            cfg.shexp_up_bits = 8;
            cfg.shexp_down_bits = 8;
            cfg.shexp_gate_sym_zp = kSymZpQ8_0;
            cfg.shexp_up_sym_zp = kSymZpQ8_0;
            cfg.shexp_down_sym_zp = kSymZpQ8_0;
            uint16_t msg = 0x18;
            uint32_t peak = emit_moe_ffn_decode_onchip_4core(cmd, cfg, msg);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < nc; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 20);
            }
            for (uint32_t c = nc; c < kCoreNum; ++c) {
                ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
                ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 0u);
            }
        }
    }

    // 4. N-sliced Prefill & CB small-bucket emission on 1/2/4 cores
    for (uint32_t nc : {1u, 2u, 4u}) {
        MoeRoutingParams rp;
        rp.n_experts = 64;
        rp.top_k = 8;
        rp.gating_func = MoeGatingFunc::Softmax;
        rp.normalize_weights = true;
        std::vector<float> logits(8 * 64, -3.0f);
        for (uint32_t m = 0; m < 8; ++m) {
            for (uint32_t k = 0; k < 8; ++k) {
                logits[m * 64 + ((m * 3 + k) % 16)] = 5.0f - 0.2f * static_cast<float>(k);
            }
        }
        auto route = moe_route_tokens(logits.data(), 8, rp, false, nullptr, 64);

        MoeFfnPrefillConfig pc;
        pc.M = 8;
        pc.hidden_size = 2048;
        pc.ffn_exp_size = 512;
        pc.gate_bits = 4; pc.up_bits = 4; pc.down_bits = 4;
        pc.gate_sym_zp = kSymZpQ4_0; pc.up_sym_zp = kSymZpQ4_0; pc.down_sym_zp = kSymZpQ4_0;
        ASSERT_TRUE(plan_moe_sliced_weight_layout(512, 2048, 64, 4, 32, kSymZpQ4_0, pc.gate_sliced));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(512, 2048, 64, 4, 32, kSymZpQ4_0, pc.up_sliced));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(2048, 512, 64, 4, 32, kSymZpQ4_0, pc.down_sliced));
        auto scr = plan_moe_scratch_layout(8, 2048, 512, 8, 0);
        pc.offset_packed_in = scr.packed_in;
        pc.offset_packed_swiglu = scr.packed_swiglu;
        pc.offset_packed_out = scr.packed_out;
        pc.offset_routing_w_t = scr.routing_w_t;
        MultiCoreCmdBuffer cmd(nc);
        uint32_t peak = emit_moe_ffn_prefill_4core(cmd, pc, route);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < nc; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20);
        }
        for (uint32_t c = nc; c < kCoreNum; ++c) {
            ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
        }
    }
}

namespace {
template<class Exception, class F>
void expect_failure(F fn) {
    bool caught = false;
    try {
        fn();
    } catch (const Exception&) {
        caught = true;
    }
    ASSERT_TRUE(caught);
}
}

TEST_CASE(prefill_selected_rows_preserve_dense_normalization_and_ties) {
    constexpr uint32_t M = 65, E = 128;
    std::vector<float> scores(M*E);
    for (size_t i = E; i < scores.size(); ++i) scores[i] = float((i / 2 + i / E) % 31) / 64.0f;
    for (uint32_t j = 0; j < E; ++j) scores[j] = 1.0f / E;
    for (uint32_t k : {1u, 4u, 8u, 16u}) {
        MoeRoutingParams rp;
        rp.n_experts = E;
        rp.top_k = k;
        rp.normalize_weights = false;
        auto raw = moe_route_tokens(scores.data(), M, rp, true);
        std::vector<uint32_t> rows(M * (2*k+1));
        for (size_t m = 0; m < M; ++m) {
            auto* p = rows.data() + m * (2*k+1);
            std::memcpy(p, raw.expert_ids.data() + m*k, 4*k);
            std::memcpy(p+k, raw.expert_weights.data() + m*k, 4*k);
            p[2*k] = 0x3f800000;
        }
        for (float eps : {0.0f, 1e-6f}) {
            rp.normalize_weights = true;
            rp.norm_eps = eps;
            rp.weights_scale = 1.25f;
            auto ref = moe_route_tokens(scores.data(), M, rp, true, nullptr, 17);
            auto fast = moe_route_selected(rows.data(), M, rp, 17);
            ASSERT_TRUE(fast.expert_ids == ref.expert_ids);
            ASSERT_TRUE(fast.expert_weights == ref.expert_weights);
            ASSERT_TRUE(fast.gather_tok == ref.gather_tok && fast.scatter_pos == ref.scatter_pos);
            ASSERT_EQ(fast.buckets.size(), ref.buckets.size());
        }
        for (uint32_t off : {0u, k, 2*k}) {
            const uint32_t orig = rows[off];
            rows[off] = 0x7fc00000;
            expect_failure<std::domain_error>([&] { moe_route_selected(rows.data(), M, rp, 17); });
            rows[off] = orig;
        }
        if (k > 1) {
            std::swap(rows[0], rows[1]);
            expect_failure<std::domain_error>([&] { moe_route_selected(rows.data(), M, rp, 17); });
        }
    }
}

TEST_CASE(worker_pool_joins_failures_and_recovers) {
    detail::WorkerPool pool;
    std::atomic<unsigned> done{0};
    for (uint32_t failing : {0u, 3u}) {
        done = 0;
        expect_failure<std::domain_error>([&] {
            pool.run_4core([&](uint32_t slot) {
                if (slot == failing) throw std::domain_error("injected");
                ++done;
            });
        });
        ASSERT_EQ(done.load(), 3u);
        pool.run_ncore(2, [&](uint32_t) { ++done; });
        ASSERT_EQ(done.load(), 5u);
    }
    expect_failure<std::domain_error>([&] {
        pool.run_4core([](uint32_t slot) {
            if (slot == 0) throw std::domain_error("first");
            throw std::runtime_error("later");
        });
    });
    done = 0;
    pool.parallel_for(41, 4, [&](size_t b, size_t e) { done += e - b; });
    ASSERT_EQ(done.load(), 41u);
    expect_failure<std::invalid_argument>([&] { pool.run_ncore(0, [](uint32_t) {}); });
}

TEST_CASE(template_cache_counts_bytes_and_pins_active_plans) {
    detail::BoundedCache<int, int> cache(2, 10);
    auto put = [&](int key, size_t bytes) {
        return cache.insert(key, std::make_shared<int>(key), bytes);
    };
    auto a = put(1, 4);
    auto b = put(2, 4);
    ASSERT_TRUE(put(1, 4) == a);
    put(3, 1);
    ASSERT_TRUE(!cache.find(2) && cache.find(1) == a);
    ASSERT_EQ(*b, 2);
    put(4, 10);
    ASSERT_TRUE(!cache.find(1) && !cache.find(3));
    ASSERT_EQ(*put(5, 11), 5);
    ASSERT_TRUE(!cache.find(5) && cache.find(4));
    ASSERT_EQ(*a, 1);
}

TEST_CASE(moe_invalid_scores_worker_and_partial_sort) {
    MoeRoutingParams rp;
    rp.n_experts = 32;
    rp.normalize_weights = true;
    std::vector<float> rows(64 * rp.n_experts, 1.0f);
    std::vector<float> bias(rp.n_experts, 0.0f);
    for (uint32_t k : {2u, 17u}) {
        rp.top_k = k;
        for (size_t idx : {size_t(0), rows.size() - 1}) {
            for (float bad : {INFINITY, -INFINITY, std::numeric_limits<float>::quiet_NaN()}) {
                rows[idx] = bad;
                expect_failure<std::domain_error>([&] { moe_route_tokens(rows.data(), 64, rp, false); });
                rows[idx] = 1.0f;
                bias.back() = bad;
                expect_failure<std::domain_error>([&] { moe_route_tokens(rows.data(), 1, rp, true, bias.data()); });
                bias.back() = 0.0f;
            }
        }
        const auto ok = moe_route_tokens(rows.data(), 64, rp, false);
        ASSERT_EQ(ok.expert_ids.back(), k - 1);
    }
    expect_failure<std::invalid_argument>([&] { moe_route_tokens(nullptr, 1, rp, false); });
    rp.clamp_min = rp.norm_eps = 0;
    std::fill(rows.begin(), rows.end(), 0.0f);
    expect_failure<std::domain_error>([&] { moe_route_tokens(rows.data(), 1, rp, true); });
}

TEST_CASE(moe_eu_padded_batched_routing) {
    const float rows[] = {0.125f, 0.25f, 0.625f, 0.5f, 0.125f, 0.375f};
    MoeRoutingParams rp;
    rp.n_experts = 3;
    rp.top_k = 2;
    const auto reference = moe_route_tokens(rows, 2, rp, true, nullptr, 16);
    constexpr size_t stride = kEuBytes / 4;
    std::vector<uint32_t> ids(4 * stride, UINT32_MAX);
    std::vector<float> weights(4 * stride, NAN);
    for (size_t i = 0; i < 4; ++i) {
        ids[i * stride] = reference.expert_ids[i];
        weights[i * stride] = reference.expert_weights[i];
    }
    auto bucket = [&] { return moe_bucket_topk(ids.data(), weights.data(), 2, 3, 2, 16); };
    auto got = bucket();
    ASSERT_TRUE(reference.expert_ids == got.expert_ids && reference.expert_weights == got.expert_weights);
    ASSERT_TRUE(reference.scatter_pos == got.scatter_pos && reference.gather_tok == got.gather_tok);
    ids[stride] = 3;
    expect_failure<std::domain_error>(bucket);
    ids[stride] = reference.expert_ids[1];
    weights[3 * stride] = NAN;
    expect_failure<std::domain_error>(bucket);
}

TEST_CASE(moe_topk16_160_experts_sigmoid_bias_scale_and_shared_expert) {
    const uint32_t E = 160u;
    const uint32_t K = 16u;
    const uint32_t H = 2048u;
    const uint32_t FFN_EXP = 512u;

    // 1. Verify sliced on-chip gather layout fits 16-bit hardware stride
    MoeSlicedWeightLayout gate_sl, down_sl;
    ASSERT_TRUE(plan_moe_sliced_weight_layout(FFN_EXP, H, E, 4u, 32u, 0u, gate_sl));
    ASSERT_TRUE(plan_moe_sliced_weight_layout(H, FFN_EXP, E, 4u, 32u, 0u, down_sl));
    ASSERT_TRUE(gate_sl.enabled() && down_sl.enabled());
    ASSERT_TRUE(gate_sl.w0_exp_stride / 4u <= 65535u);
    ASSERT_TRUE(down_sl.w0_exp_stride / 4u <= 65535u);

    // 2. Host routing check: Sigmoid + exp_probs_b + normalize + weights_scale
    MoeRoutingParams rp;
    rp.n_experts = E;
    rp.top_k = K;
    rp.gating_func = MoeGatingFunc::Sigmoid;
    rp.normalize_weights = true;
    rp.weights_scale = 3.66f;
    std::vector<float> logits(4u * E);
    std::vector<float> bias(E);
    for (uint32_t i = 0; i < E; ++i) bias[i] = 0.005f * static_cast<float>(i % 17u);
    for (uint32_t m = 0; m < 4u; ++m) {
        for (uint32_t e = 0; e < E; ++e) {
            logits[m * E + e] = -1.0f + 0.02f * static_cast<float>((e * 7u + m * 13u) % E);
        }
    }
    auto route = moe_route_tokens(logits.data(), 4u, rp, true, bias.data(), 64u);
    ASSERT_EQ(route.expert_ids.size(), 4u * K);
    for (uint32_t m = 0; m < 4u; ++m) {
        double wsum = 0.0;
        for (uint32_t s = 0; s < K; ++s) {
            ASSERT_TRUE(route.expert_ids[m * K + s] < E);
            wsum += route.expert_weights[m * K + s];
        }
        ASSERT_NEAR(static_cast<float>(wsum), rp.weights_scale, 1e-3f);
    }

    // 3. On-chip Router Top-K=16 + On-chip Decode FFN (with ungated shared expert)
    {
        MultiCoreCmdBuffer cmd;
        uint16_t msg = 0x18;
        MoeRouterTopKConfig rcfg;
        rcfg.M = 1;
        rcfg.hidden_size = H;
        rcfg.n_experts = E;
        rcfg.top_k = K;
        rcfg.gating_func = MoeGatingFunc::Sigmoid;
        rcfg.has_exp_probs_bias = true;
        rcfg.normalize_weights = true;
        rcfg.weights_scale = 3.66f;
        uint32_t rpeak = emit_moe_router_topk_4core(cmd, rcfg, msg);
        ASSERT_TRUE(rpeak > 0 && rpeak <= kLaneSize);

        MoeFfnOnChipDecodeConfig dcfg;
        dcfg.hidden_size = H;
        dcfg.ffn_exp_size = FFN_EXP;
        dcfg.top_k = K;
        dcfg.group_size = 32;
        dcfg.gate_bits = 4; dcfg.up_bits = 4; dcfg.down_bits = 4;
        dcfg.gate_sliced = gate_sl;
        dcfg.up_sliced = gate_sl;
        dcfg.down_sliced = down_sl;
        dcfg.has_shared_expert = true;
        dcfg.has_shared_gate = false;
        dcfg.ffn_shexp_size = FFN_EXP;
        dcfg.shexp_gate_bits = 4; dcfg.shexp_up_bits = 4; dcfg.shexp_down_bits = 4;
        uint32_t dpeak = emit_moe_ffn_decode_onchip_4core(cmd, dcfg, msg);
        ASSERT_TRUE(dpeak > 0 && dpeak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 50u);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 50u);
        }
    }

    // 4. Prefill FFN with top_k=16 + ungated shared expert
    {
        MultiCoreCmdBuffer cmd;
        MoeFfnPrefillConfig pcfg;
        pcfg.M = 4;
        pcfg.hidden_size = H;
        pcfg.ffn_exp_size = FFN_EXP;
        pcfg.gate_bits = 4; pcfg.up_bits = 4; pcfg.down_bits = 4;
        pcfg.stride_gate = FFN_EXP * 1152u;
        pcfg.stride_up = FFN_EXP * 1152u;
        pcfg.stride_down = H * 288u;
        pcfg.has_shared_expert = true;
        pcfg.has_shared_gate = false;
        pcfg.ffn_shexp_size = FFN_EXP;
        auto scr = plan_moe_scratch_layout(4u, H, FFN_EXP, K, FFN_EXP);
        pcfg.offset_packed_in = scr.packed_in;
        pcfg.offset_packed_swiglu = scr.packed_swiglu;
        pcfg.offset_packed_out = scr.packed_out;
        pcfg.offset_shexp_swiglu = scr.shexp_swiglu;
        pcfg.offset_shexp_out = scr.shexp_out;
        pcfg.offset_shexp_gate_f = scr.shexp_gate_f;
        uint32_t ppeak = emit_moe_ffn_prefill_4core(cmd, pcfg, route);
        ASSERT_TRUE(ppeak > 0 && ppeak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20u);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 20u);
        }
    }
}

TEST_CASE(test_shared_expert_batched_gate_scale_124_cores) {
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (uint32_t M : {2u, 4u, 8u}) {
            MultiCoreCmdBuffer cmd(nc, 0u);
            MoeFfnPrefillConfig sc;
            sc.M = M;
            sc.hidden_size = 2048;
            sc.ffn_exp_size = 512;
            sc.ffn_shexp_size = 512;
            sc.group_size = 32;
            sc.has_shared_expert = true;
            sc.has_shared_gate = true;
            sc.apply_shared_gate_to_out = true;
            sc.shexp_gate_bits = 8;
            sc.shexp_up_bits = 8;
            sc.shexp_down_bits = 8;
            sc.emit_start_barrier = false;
            sc.emit_end_barrier = true;
            auto scr = plan_moe_scratch_layout(M, 2048, 512, 8, 512);
            sc.offset_shexp_swiglu = scr.shexp_swiglu;
            sc.offset_shexp_out = scr.shexp_out;
            sc.offset_shexp_gate_f = scr.shexp_gate_f;
            uint32_t peak = emit_moe_shared_expert_prefill_4core(cmd, sc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < nc; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 10u);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 10u);
            }
        }
    }
}

TEST_CASE(hc_merged_gate_up_sliced_lane_major_and_cb_tn512) {
    // 1. Merged gate_up_exps [2*F, H] with slice_mult=8 (half_s=4) enables lane_major on 1c & TP=2
    for (uint32_t F : {256u, 512u}) {
        MoeSlicedWeightLayout sl;
        ASSERT_TRUE(plan_moe_sliced_weight_layout(
            2u * F, 2048u, 256u, 4u, 32u, 0u, sl, /*lane_major=*/true, /*slice_mult=*/8u));
        ASSERT_TRUE(sl.enabled());
        ASSERT_TRUE(sl.lane_major);
        ASSERT_EQ(sl.n_slices % 8u, 0u);
        ASSERT_TRUE(sl.slice_n >= kNpuNum);
        ASSERT_TRUE((sl.slice_n % kNpuNum) == 0u);
        ASSERT_TRUE(sl.w0_exp_stride / 4u <= 65535u);
        ASSERT_TRUE(sl.q_exp_stride / sl.q_elem_bytes <= 65535u);
    }

    // 2. Router M>1 x_lmem hoist + on-chip select_k=8 (H=2048, E=256)
    {
        MultiCoreCmdBuffer cmd(4, 0);
        MoeRouterConfig rcfg;
        rcfg.M = 64u;
        rcfg.hidden_size = 2048u;
        rcfg.n_experts = 256u;
        rcfg.weight_is_quantized = false;
        rcfg.apply_gating_on_npu = true;
        rcfg.gating_func = MoeGatingFunc::Softmax;
        rcfg.select_k = 8u;
        rcfg.offset_iota_u32 = align_up_sz(64u * 256u * 4u, 64u);
        const uint32_t rpeak = emit_moe_router_4core(cmd, rcfg);
        ASSERT_TRUE(rpeak > 0u && rpeak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0u);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0u);
        }
    }

    // 3. Prefill FFN cb_down_lmem TN=512 path (M=64, H=2048, F=512, W4)
    {
        MoeRoutingParams rp;
        rp.n_experts = 16u;
        rp.top_k = 4u;
        std::vector<float> logits(64u * rp.n_experts, 0.0f);
        for (uint32_t m = 0; m < 64u; ++m) {
            for (uint32_t k = 0; k < 4u; ++k) logits[m * rp.n_experts + ((m + k) % rp.n_experts)] = 2.0f + 0.1f * k;
        }
        auto route = moe_route_tokens(logits.data(), 64u, rp, false, nullptr, 64u);
        MoeFfnPrefillConfig pc;
        pc.M = 64u;
        pc.hidden_size = 2048u;
        pc.ffn_exp_size = 512u;
        pc.gate_bits = 4u; pc.up_bits = 4u; pc.down_bits = 4u;
        pc.stride_gate = 512u * 1152u;
        pc.stride_up = 512u * 1152u;
        pc.stride_down = 2048u * 288u;
        auto scr = plan_moe_scratch_layout(64u, 2048u, 512u, 4u, 0u, true);
        pc.offset_packed_in = scr.packed_in;
        pc.offset_packed_swiglu = scr.packed_swiglu;
        pc.offset_packed_out = scr.packed_out;
        MultiCoreCmdBuffer cmd(4, 0);
        const uint32_t peak = emit_moe_ffn_prefill_4core(cmd, pc, route);
        ASSERT_TRUE(peak > 0u && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20u);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 20u);
        }
    }
}

TEST_CASE(tp4_subblock_w5_moe_decode_and_4way_sharded_router) {
    // 1. TP=4 MoE On-Chip Decode with sub-superblock W5/W6 ffn_exp_size = 128
    for (uint32_t bits : {5u, 6u}) {
        MultiCoreCmdBuffer cmd(4);
        MoeFfnOnChipDecodeConfig cfg;
        cfg.hidden_size = 2048u;
        cfg.ffn_exp_size = 128u;
        cfg.n_experts = 256u;
        cfg.top_k = 8u;
        cfg.group_size = 32u;
        cfg.gate_bits = 4u;
        cfg.up_bits = 4u;
        cfg.down_bits = bits;
        ASSERT_TRUE(plan_moe_sliced_weight_layout(128u, 2048u, 256u, 4u, 32u, 0u, cfg.gate_sliced));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(128u, 2048u, 256u, 4u, 32u, 0u, cfg.up_sliced));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(2048u, 128u, 256u, bits, 32u, 0u, cfg.down_sliced));
        uint16_t msg = 0x18u;
        const uint32_t peak = emit_moe_ffn_decode_onchip_4core(cmd, cfg, msg);
        ASSERT_TRUE(peak > 0u && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0u);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0u);
        }
    }

    // 2. 4-way Sharded Router Top-K (Switch Ring AllGather & Cascade 3-Stage AllGather)
    for (bool is_cascade : {false, true}) {
        for (uint32_t r = 0; r < 4u; ++r) {
            MultiCoreCmdBuffer cmd(4, 0);
            MoeRouterTopKConfig rcfg;
            rcfg.M = 1u;
            rcfg.hidden_size = 2048u;
            rcfg.n_experts = 256u;
            rcfg.top_k = 8u;
            rcfg.gating_func = MoeGatingFunc::Softmax;
            rcfg.normalize_weights = true;
            rcfg.router_shard_count = 4u;
            rcfg.router_shard_rank = r | (is_cascade ? kRouterShardCascadeFlag : 0u);
            uint16_t msg = 0x18u;
            uint32_t c2c_seq = 0u;
            rcfg.router_c2c_seq = &c2c_seq;
            const uint32_t peak = emit_moe_router_topk_4core(cmd, rcfg, msg);
            ASSERT_TRUE(peak > 0u && peak <= kLaneSize);
            ASSERT_TRUE(cmd.has_cdma());
            const uint32_t expected_steps = is_cascade ? ((r == 1u || r == 2u) ? 3u : 2u) : 3u;
            ASSERT_EQ(cmd.cdma().cmd_count(), expected_steps * 10u);
            cmd.finalize();
        }
    }
}

TEST_CASE(prefill_overlap_c2c_ar_core3_cdma_and_estimate) {
    constexpr uint32_t kMaxC2cChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u);
    for (uint32_t M : {8u, 64u, 512u}) {
        MoeRoutingParams rp;
        rp.n_experts = 128u;
        rp.top_k = 8u;
        rp.gating_func = MoeGatingFunc::Softmax;
        rp.normalize_weights = true;
        std::vector<float> logits(static_cast<size_t>(M) * rp.n_experts, -5.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < rp.top_k; ++k) {
                logits[static_cast<size_t>(m) * rp.n_experts + ((m * 3u + k * 7u) % rp.n_experts)] =
                    3.0f - 0.1f * static_cast<float>(k);
            }
        }
        auto route = moe_route_tokens(logits.data(), M, rp, false, nullptr, 2048u);

        MoeFfnPrefillConfig pc;
        pc.M = M;
        pc.hidden_size = 2816u;
        pc.ffn_exp_size = 384u;
        pc.group_size = 32u;
        pc.gate_bits = 4u;
        pc.up_bits = 4u;
        pc.down_bits = 4u;
        ASSERT_TRUE(plan_moe_sliced_weight_layout(384u, 2816u, 128u, 4u, 32u, 0u, pc.gate_sliced));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(384u, 2816u, 128u, 4u, 32u, 0u, pc.up_sliced));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(2816u, 384u, 128u, 4u, 32u, 0u, pc.down_sliced));
        auto scr = plan_moe_scratch_layout(M, 2816u, 384u, 8u, 0u, /*reuse_input_rows=*/true);
        pc.offset_packed_in = scr.packed_in;
        pc.offset_packed_swiglu = scr.packed_swiglu;
        pc.offset_packed_out = scr.packed_out;
        pc.fuse_residual_add = false;
        pc.emit_start_barrier = false;
        pc.emit_end_barrier = true;
        pc.overlap_c2c_ar_elems = M * 2816u;
        pc.overlap_c2c_ar_tag = kTagActNeuron;
        pc.overlap_c2c_ar_offset = 4096u;

        std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
        estimate_moe_ffn_prefill_bytes(pc, route, bdc_cap, gdma_cap, kCoreNum);

        MultiCoreCmdBuffer cmd(kCoreNum, 0u);
        const uint32_t peak = emit_moe_ffn_prefill_4core(cmd, pc, route, /*finalize_in_workers=*/true);
        ASSERT_TRUE(peak > 0u && peak <= kLaneSize);
        const uint32_t expected_chunks = div_up(pc.overlap_c2c_ar_elems, kMaxC2cChunkElems);
        ASSERT_TRUE(cmd.has_cdma());
        // 10 CDMA cmds per chunk + 1 chain_end emitted by finalize()
        ASSERT_EQ(cmd.cdma().cmd_count(), expected_chunks * 10u + 1u);
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_size() <= bdc_cap[c]);
            ASSERT_TRUE(cmd.core(c).gdma_size() <= gdma_cap[c]);
        }
    }
}

int main() {
    return test_fw::run_all("test_jit_moe");
}
