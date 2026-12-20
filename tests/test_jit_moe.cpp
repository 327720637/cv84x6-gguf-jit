#include "cv84x6/jit_moe.hpp"
#include "cv84x6/gguf.hpp"
#include "test_framework.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

using namespace cv84x6;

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

    // 3. Shared Expert Scalar Gate (M=1 & M=32)
    for (uint32_t M : {1u, 32u}) {
        MultiCoreCmdBuffer cmd;
        MoeSharedGateConfig cfg;
        cfg.M = M;
        cfg.hidden_size = 2048;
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
                MultiCoreCmdBuffer cmd(nc);
                MoeRouterTopKConfig rcfg;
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

int main() {
    return test_fw::run_all("test_jit_moe");
}
