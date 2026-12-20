#include "cv84x6/cpu_ref.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/runtime.hpp"
#include "test_framework.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

using namespace cv84x6;

TEST_CASE(test_rmsnorm_swiglu_resadd_4core) {
    for (uint32_t M : {1u, 17u, 64u}) {
        MultiCoreCmdBuffer cmd;
        RmsNormConfig rn;
        rn.M = M;
        rn.hidden = 1024;
        rn.patch_slot_id = 1;
        uint32_t lmem_rn = emit_rmsnorm_4core(cmd, rn);
        ASSERT_TRUE(lmem_rn <= kLaneSize);

        SwiGluConfig sg;
        sg.M = M;
        sg.ffn_size = 3072;
        uint32_t lmem_sg = emit_swiglu_4core(cmd, sg);
        ASSERT_TRUE(lmem_sg <= kLaneSize);

        ResidualAddConfig add;
        add.M = M;
        add.hidden = 1024;
        uint32_t lmem_add = emit_residual_add_4core(cmd, add);
        ASSERT_TRUE(lmem_add <= kLaneSize);

        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0u);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0u);
            ASSERT_EQ(cmd.core(c).bdc_bytes().size() % kCmdAlignBytes, 0u);
            ASSERT_EQ(cmd.core(c).gdma_bytes().size() % kCmdAlignBytes, 0u);
        }
        // RMSNorm weight slot must be recorded in PatchTable
        size_t w_slots = 0;
        for (const auto& s : cmd.patch_table()) {
            if (s.role == PatchRole::Weight && s.slot_id == 1) w_slots++;
        }
        ASSERT_TRUE(w_slots >= ((M == 1u) ? 1u : 4u));
    }
}

TEST_CASE(test_gqa_flash_attention_decode_and_prefill) {
    const std::pair<uint32_t, uint32_t> shapes[] = {
        {1u, 64u}, {1u, 128u}, {1u, 512u}, {1u, 2048u},
        {17u, 64u}, {64u, 64u}, {64u, 256u}, {64u, 512u},
    };
    for (auto [M, kv_bucket] : shapes) {
        MultiCoreCmdBuffer cmd;
        GqaAttentionConfig attn;
        attn.M = M;
        attn.kv_bucket = kv_bucket;
        attn.max_seq = 2048;
        attn.n_heads = 16;
        attn.n_kv_heads = 8;
        attn.head_dim = 128;
        attn.has_qk_norm = true;
        attn.slot_q_norm_w = kSlotQNormW;
        attn.slot_k_norm_w = kSlotKNormW;
        attn.slot_kv_k_read = kSlotKvKRead;
        attn.slot_kv_v_read = kSlotKvVRead;
        attn.slot_kv_k_write = kSlotKvKWrite;
        attn.slot_kv_v_write = kSlotKvVWrite;

        uint32_t lmem = emit_gqa_attention_4core(cmd, attn);
        ASSERT_TRUE(lmem <= kLaneSize);
        cmd.finalize();

        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 10u);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 10u);
            ASSERT_EQ(cmd.core(c).bdc_bytes().size() % kCmdAlignBytes, 0u);
            ASSERT_EQ(cmd.core(c).gdma_bytes().size() % kCmdAlignBytes, 0u);
        }
    }
}

TEST_CASE(test_rope_and_causal_mask_buffer) {
    const uint32_t M = 4, D = 128, kv = 64;
    auto layout = plan_rope_mask_layout(M, D, kv);
    std::vector<uint8_t> buf;
    fill_rope_and_mask_buffer(buf, layout, /*start_pos=*/10, M, D, kv, 1000000.0f);
    ASSERT_EQ(buf.size(), static_cast<size_t>(layout.total_bytes));

    const auto* cos_p = reinterpret_cast<const float*>(buf.data() + layout.cos_off);
    const auto* sin_p = reinterpret_cast<const float*>(buf.data() + layout.sin_off);
    const auto* mask_p = reinterpret_cast<const float*>(buf.data() + layout.mask_off);

    // Check trig identity cos^2 + sin^2 == 1 and exact freq_0 (pos=10 -> angle=10.0)
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t i = 0; i < D / 2; ++i) {
            float c = cos_p[m * (D / 2) + i];
            float s = sin_p[m * (D / 2) + i];
            ASSERT_NEAR(c * c + s * s, 1.0f, 1e-5f);
        }
        ASSERT_NEAR(cos_p[m * (D / 2) + 0], std::cos(static_cast<float>(10 + m)), 1e-5f);
        ASSERT_NEAR(sin_p[m * (D / 2) + 0], std::sin(static_cast<float>(10 + m)), 1e-5f);

        // Causal mask: k <= 10 + m -> 0.0f, k > 10 + m -> -1e9f
        for (uint32_t k = 0; k < kv; ++k) {
            float expected = (k <= 10u + m) ? 0.0f : -1e9f;
            ASSERT_EQ(mask_p[m * kv + k], expected);
        }
    }
}

TEST_CASE(test_28_layer_cmd_patching_and_multi_fullnet_payload) {
    auto neuron = plan_neuron_layout(64, 1024, 3072, 16, 8, 128);
    auto rm_dec = plan_rope_mask_layout(1, 128, 64);

    // Template A (Q6_K v/down) & Template B (Q4_K v/down)
    TransformerLayerConfig cfg;
    cfg.M = 1;
    cfg.kv_bucket = 64;
    cfg.max_seq = 2048;
    cfg.neuron = neuron;
    cfg.rope_mask = rm_dec;
    cfg.quant = LayerQuantSpec{4, 4, 8, 4, 4, 4, 8, 32};
    auto tmpl_q6 = jit_transformer_layer_4core(cfg);

    cfg.quant = LayerQuantSpec{4, 4, 4, 4, 4, 4, 4, 32};
    auto tmpl_q4 = jit_transformer_layer_4core(cfg);

    // Clone & patch across 28 layers and verify bit-exact rollback to 0!
    std::vector<MultiCoreCmdBuffer> layers;
    layers.reserve(28);
    for (uint32_t l = 0; l < 28; ++l) {
        bool is_q6 = (l % 2 == 0);
        auto cmd = is_q6 ? tmpl_q6 : tmpl_q4;
        LayerWeightOffsets w;
        uint64_t base = static_cast<uint64_t>(l + 1) * 0x1000000ULL;
        w.attn_norm_w = base + 0x100;
        w.q_w = base + 0x2000; w.q_q = base + 0x102000;
        w.k_w = base + 0x200000; w.k_q = base + 0x300000;
        w.v_w = base + 0x400000; w.v_q = base + 0x500000;
        w.q_norm_w = base + 0x600000;
        w.k_norm_w = base + 0x601000;
        w.o_w = base + 0x700000; w.o_q = base + 0x800000;
        w.ffn_norm_w = base + 0x900000;
        w.gate_w = base + 0xA00000; w.gate_q = base + 0xB00000;
        w.up_w = base + 0xC00000; w.up_q = base + 0xD00000;
        w.down_w = base + 0xE00000; w.down_q = base + 0xF00000;
        uint64_t kv_off = static_cast<uint64_t>(l) * 0x800000ULL;

        size_t patched = patch_layer_cmd_buffer(cmd, w, kv_off, kv_off);
        ASSERT_TRUE(patched > 150u);

        // Spot check patched addresses match expected offsets
        for (const auto& s : cmd.patch_table()) {
            uint64_t addr = cmd.read_patched_addr(s);
            if (s.slot_id == kSlotAttnNormW) {
                ASSERT_EQ(extract_tag(addr), kTagLayerWeights);
                ASSERT_EQ(extract_offset(addr), extract_offset(s.base_addr45) + w.attn_norm_w);
            } else if (s.slot_id == kSlotKvKWrite) {
                ASSERT_EQ(extract_tag(addr), kTagKvKWrite);
                ASSERT_EQ(extract_offset(addr), extract_offset(s.base_addr45) + kv_off);
            } else if (s.slot_id == kSlotDownProj && s.role == PatchRole::Weight) {
                ASSERT_EQ(extract_offset(addr), extract_offset(s.base_addr45) + w.down_w);
            }
        }

        // Verify rollback to 0 restores exact template GDMA bytes!
        if (l == 5) {
            MultiCoreCmdBuffer rollback = cmd;
            patch_layer_cmd_buffer(rollback, LayerWeightOffsets{}, 0, 0);
            const auto& orig = is_q6 ? tmpl_q6 : tmpl_q4;
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(rollback.core(c).gdma_bytes() == orig.core(c).gdma_bytes());
            }
        }
        layers.push_back(std::move(cmd));
    }

    // Build output_norm + lm_head (vocab=151936, W8-g32)
    OutputHeadConfig hcfg;
    hcfg.vocab_size = 151936;
    hcfg.lm_head_bits = 8;
    hcfg.tag_input = 13;
    auto head_cmd = jit_output_head_4core(hcfg);

    // Pack all 29 cmd_groups (28 layers + output_head) into ONE MultiFullnetRequest!
    MultiFullnetRequest req;
    for (uint8_t t = 4; t <= 13; ++t) {
        if (t == 12) continue;
        req.inputs.push_back({0x100000000ULL + t * 0x1000000ULL, make_tagged_addr(t, 0), 4096});
    }
    req.outputs.push_back({0x200000000ULL, make_tagged_addr(12, 0), 151936 * 2});
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        for (uint32_t l = 0; l < 28; ++l) {
            req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(layers[l].core(c).bdc_cmd_count()),
                static_cast<int32_t>(layers[l].core(c).gdma_cmd_count()),
                static_cast<uint32_t>(layers[l].core(c).bdc_bytes().size()),
                static_cast<uint32_t>(layers[l].core(c).gdma_bytes().size()),
            });
        }
        req.cmd_groups[c].push_back(CmdGroupDesc{
            static_cast<int32_t>(head_cmd.core(c).bdc_cmd_count()),
            static_cast<int32_t>(head_cmd.core(c).gdma_cmd_count()),
            static_cast<uint32_t>(head_cmd.core(c).bdc_bytes().size()),
            static_cast<uint32_t>(head_cmd.core(c).gdma_bytes().size()),
        });
    }

    auto payload = build_multi_fullnet_payload(req);
    ASSERT_TRUE(payload.size() > 2000u);
    ASSERT_TRUE(payload.size() <= kMaxMultiFullnetPayloadBytes);
}

TEST_CASE(test_parallel_repack_bit_exact_and_accuracy_helper) {
    // Check parallel repacker matches single-threaded bit-for-bit on real Qwen3 GGUF if available
    const std::string gguf_path = "/home/zzt/workspace/cv84x2/mys_gguf_research/gguf/Qwen3-0.6B-Q4_K_M.gguf";
    std::ifstream probe(gguf_path);
    if (probe.good()) {
        GgufFile f;
        ASSERT_TRUE(f.open(gguf_path));
        const auto* t = f.find_tensor("blk.0.ffn_down.weight");
        ASSERT_TRUE(t != nullptr);
        auto single = repack_tensor_to_dq2(*t);
        auto parallel = repack_tensor_to_dq2_parallel(*t, 4);
        ASSERT_EQ(single.weights.size(), parallel.weights.size());
        ASSERT_EQ(single.scale_zp.size(), parallel.scale_zp.size());
        ASSERT_TRUE(single.weights == parallel.weights);
        ASSERT_TRUE(single.scale_zp == parallel.scale_zp);

        auto emb = cpu_ref_embed_token(f, 0);
        ASSERT_EQ(emb.size(), static_cast<size_t>(f.model_config().hidden_size));
    }

    std::vector<float> a = {1.0f, -2.0f, 3.0f, 4.0f};
    std::vector<float> b = {1.0f, -2.0f, 3.0f, 4.0f};
    auto acc = compute_accuracy(a, b);
    ASSERT_NEAR(acc.cosine, 1.0, 1e-7);
    ASSERT_NEAR(acc.max_abs_err, 0.0f, 1e-7f);
    ASSERT_EQ(acc.nan_count, 0u);
    ASSERT_EQ(acc.inf_count, 0u);
}

TEST_CASE(test_qwen35_gdn_and_gated_fa_32layer_patch_and_single_launch) {
    // Verify Qwen3.5-4B hybrid 32-layer architecture:
    //   24 GDN layers (16 k-heads, 32 v-heads, d=128, conv_k=4, Q5_K qkv/out, Q8_0 a/b, Q4_K z)
    //   + 8 Gated FA layers (n_q=16, n_kv=4, head_dim=256, rotary_dim=64, attn_output_gate=true)
    //   + output_norm + lm_head (vocab=248,320) -> 33 cmd_groups in ONE MULTI_FULLNET (<= 8192B)!
    const uint32_t H = 2560, F = 9216, n_q = 16, n_kv = 4, D = 256, R = 64;
    auto neuron = plan_neuron_layout(64, H, F, n_q, n_kv, D, /*attn_output_gate=*/true, 16, 32, 128);
    ASSERT_TRUE(neuron.gdn_conv_buf > 0 && neuron.gdn_o_buf > 0);

    // 1. Test standalone GDN core M=1, M=37 (partial), M=64, M=256, M=512 (Chunkwise WY) LMEM budget & patch slots
    auto neuron512 = plan_neuron_layout(512, H, F, n_q, n_kv, D, /*attn_output_gate=*/true, 16, 32, 128);
    std::vector<uint8_t> wy_consts;
    fill_gdn_wy_constants(wy_consts, kGdnWyChunkSize);
    auto wy_lay = plan_gdn_wy_const_layout(kGdnWyChunkSize);
    ASSERT_EQ(wy_consts.size(), static_cast<size_t>(wy_lay.total_bytes));
    const auto* eye_f32 = reinterpret_cast<const float*>(wy_consts.data() + wy_lay.eye_off);
    ASSERT_NEAR(eye_f32[0], 1.0f, 1e-6f);
    ASSERT_NEAR(eye_f32[1], 0.0f, 1e-6f);
    ASSERT_NEAR(eye_f32[kGdnWyChunkSize + 1], 1.0f, 1e-6f);

    for (uint32_t M : {1u, 37u, 64u, 256u, 512u}) {
        MultiCoreCmdBuffer cmd;
        GdnCoreConfig gdn;
        gdn.M = M;
        gdn.num_k_heads = 16;
        gdn.num_v_heads = 32;
        gdn.head_dim = 128;
        gdn.conv_kernel = 4;
        gdn.use_chunkwise_wy = (M > 1u);
        gdn.offset_qkv = neuron512.gdn_qkv;
        gdn.offset_z = neuron512.gdn_z;
        gdn.offset_alpha = neuron512.gdn_alpha;
        gdn.offset_beta = neuron512.gdn_beta;
        gdn.offset_conv_buf = neuron512.gdn_conv_buf;
        gdn.offset_qkv_act = neuron512.gdn_qkv_act;
        gdn.offset_gb_buf = neuron512.gdn_gb_buf;
        gdn.offset_o_buf = neuron512.gdn_o_buf;
        gdn.offset_wy_const = neuron512.gdn_wy_const;
        gdn.offset_out = neuron512.attn_out;
        gdn.slot_conv_w = kSlotGdnConvW;
        gdn.slot_neg_a = kSlotGdnNegA;
        gdn.slot_dt_bias = kSlotGdnDtBias;
        gdn.slot_ssm_norm = kSlotGdnSsmNorm;
        gdn.slot_conv_state = kSlotGdnConvState;
        gdn.slot_rec_state = kSlotGdnRecState;

        uint32_t peak = emit_gdn_core_4core(cmd, gdn);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20u);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 10u);
        }
    }

    // 2. Test standalone Gated FA + Partial RoPE M=1 and M=64
    for (uint32_t M : {1u, 64u}) {
        MultiCoreCmdBuffer cmd;
        auto rm = plan_rope_mask_layout(M, R, 128);
        GqaAttentionConfig attn;
        attn.M = M;
        attn.kv_bucket = 128;
        attn.max_seq = 4096;
        attn.n_heads = n_q;
        attn.n_kv_heads = n_kv;
        attn.head_dim = D;
        attn.rotary_dim = R;
        attn.has_qk_norm = true;
        attn.attn_output_gate = true;
        attn.offset_q = neuron.q;
        attn.offset_k = neuron.k;
        attn.offset_v = neuron.v;
        attn.offset_out = neuron.attn_out;
        attn.offset_rope_cos = rm.cos_off;
        attn.offset_rope_sin = rm.sin_off;
        attn.offset_attn_mask = rm.mask_off;
        uint32_t peak = emit_gqa_attention_4core(cmd, attn);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
    }

    // 3. Build 2 templates (GDN + Gated FA) for M=1, patch all 32 layers + output head -> 33 groups!
    auto rm1 = plan_rope_mask_layout(1, R, 64);
    TransformerLayerConfig gdn_cfg;
    gdn_cfg.M = 1; gdn_cfg.kv_bucket = 64; gdn_cfg.max_seq = 4096;
    gdn_cfg.hidden_size = H; gdn_cfg.ffn_size = F;
    gdn_cfg.n_heads = n_q; gdn_cfg.n_kv_heads = n_kv;
    gdn_cfg.head_dim = D; gdn_cfg.rotary_dim = R;
    gdn_cfg.is_gdn = true;
    gdn_cfg.gdn_num_k_heads = 16; gdn_cfg.gdn_num_v_heads = 32;
    gdn_cfg.gdn_head_dim = 128; gdn_cfg.gdn_conv_kernel = 4;
    gdn_cfg.quant.is_gdn = true;
    gdn_cfg.quant.qkv_bits = 8; gdn_cfg.quant.z_bits = 4;
    gdn_cfg.quant.alpha_bits = 8; gdn_cfg.quant.beta_bits = 8;
    gdn_cfg.quant.ssm_out_bits = 8; gdn_cfg.quant.down_bits = 8;
    gdn_cfg.neuron = neuron; gdn_cfg.rope_mask = rm1;

    TransformerLayerConfig fa_cfg = gdn_cfg;
    fa_cfg.is_gdn = false;
    fa_cfg.quant.is_gdn = false;
    fa_cfg.has_qk_norm = true;
    fa_cfg.attn_output_gate = true;
    fa_cfg.quant.v_bits = 8;

    auto tmpl_gdn = jit_transformer_layer_4core(gdn_cfg);
    auto tmpl_fa = jit_transformer_layer_4core(fa_cfg);

    std::vector<MultiCoreCmdBuffer> layers;
    layers.reserve(32);
    for (uint32_t l = 0; l < 32u; ++l) {
        bool is_gdn = ((l + 1u) % 4u != 0u);
        MultiCoreCmdBuffer cmd = is_gdn ? tmpl_gdn : tmpl_fa;
        LayerWeightOffsets w;
        uint64_t base = static_cast<uint64_t>(l + 1u) * 0x4000000ULL;
        w.attn_norm_w = base;
        w.qkv_w = base + 0x1000; w.qkv_q = base + 0x2000;
        w.z_w = base + 0x3000; w.z_q = base + 0x4000;
        w.alpha_w = base + 0x5000; w.alpha_q = base + 0x6000;
        w.beta_w = base + 0x7000; w.beta_q = base + 0x8000;
        w.conv_w = base + 0x9000; w.neg_a = base + 0xA000;
        w.dt_bias = base + 0xB000; w.ssm_norm_w = base + 0xC000;
        w.ssm_out_w = base + 0xD000; w.ssm_out_q = base + 0xE000;
        w.q_w = base + 0x1000; w.q_q = base + 0x2000;
        w.k_w = base + 0x3000; w.k_q = base + 0x4000;
        w.v_w = base + 0x5000; w.v_q = base + 0x6000;
        w.q_norm_w = base + 0x7000; w.k_norm_w = base + 0x8000;
        w.o_w = base + 0x9000; w.o_q = base + 0xA000;
        w.ffn_norm_w = base + 0xF000;
        w.gate_w = base + 0x10000; w.gate_q = base + 0x11000;
        w.up_w = base + 0x12000; w.up_q = base + 0x13000;
        w.down_w = base + 0x14000; w.down_q = base + 0x15000;

        size_t np = is_gdn
            ? patch_gdn_layer_cmd_buffer(cmd, w, l * 0x20000ULL, l * 0x200000ULL)
            : patch_layer_cmd_buffer(cmd, w, l * 0x800000ULL, l * 0x800000ULL);
        ASSERT_TRUE(np > 50u);

        // Verify rollback restores original template GDMA bytes bit-for-bit!
        if (l == 0 || l == 3) {
            MultiCoreCmdBuffer rb = cmd;
            if (is_gdn) patch_gdn_layer_cmd_buffer(rb, LayerWeightOffsets{}, 0, 0);
            else patch_layer_cmd_buffer(rb, LayerWeightOffsets{}, 0, 0);
            const auto& orig = is_gdn ? tmpl_gdn : tmpl_fa;
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(rb.core(c).gdma_bytes() == orig.core(c).gdma_bytes());
            }
        }
        layers.push_back(std::move(cmd));
    }

    OutputHeadConfig hcfg;
    hcfg.hidden_size = H;
    hcfg.vocab_size = 248320;
    hcfg.lm_head_bits = 8;
    hcfg.tag_input = 13;
    auto head_cmd = jit_output_head_4core(hcfg);

    MultiFullnetRequest req;
    for (uint8_t t : {uint8_t(4), uint8_t(5), uint8_t(6), uint8_t(7), uint8_t(8),
                      uint8_t(9), uint8_t(10), uint8_t(11), uint8_t(13), uint8_t(14), uint8_t(15)}) {
        req.inputs.push_back({0x100000000ULL + t * 0x1000000ULL, make_tagged_addr(t, 0), 4096});
    }
    req.outputs.push_back({0x200000000ULL, make_tagged_addr(12, 0), 248320 * 2});
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        for (uint32_t l = 0; l < 32u; ++l) {
            req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(layers[l].core(c).bdc_cmd_count()),
                static_cast<int32_t>(layers[l].core(c).gdma_cmd_count()),
                static_cast<uint32_t>(layers[l].core(c).bdc_bytes().size()),
                static_cast<uint32_t>(layers[l].core(c).gdma_bytes().size()),
            });
        }
        req.cmd_groups[c].push_back(CmdGroupDesc{
            static_cast<int32_t>(head_cmd.core(c).bdc_cmd_count()),
            static_cast<int32_t>(head_cmd.core(c).gdma_cmd_count()),
            static_cast<uint32_t>(head_cmd.core(c).bdc_bytes().size()),
            static_cast<uint32_t>(head_cmd.core(c).gdma_bytes().size()),
        });
    }
    auto payload = build_multi_fullnet_payload(req);
    ASSERT_TRUE(payload.size() > 3000u);
    ASSERT_TRUE(payload.size() <= kMaxMultiFullnetPayloadBytes);
}

TEST_CASE(test_gdn_bf16_state_and_multistream_fa_decode) {
    // 1. GDN Core multi-seq decode with both rec_state_bf16=true and rec_state_bf16=false
    for (bool bf16_state : {false, true}) {
        for (uint32_t B : {1u, 2u, 4u, 8u}) {
            MultiCoreCmdBuffer cmd;
            GdnCoreConfig gdn;
            gdn.M = B;
            gdn.n_seqs = B;
            gdn.num_k_heads = 16;
            gdn.num_v_heads = 32;
            gdn.head_dim = 128;
            gdn.conv_kernel = 4;
            gdn.conv_state_slot_stride = 8192u * 4u * 4u;
            gdn.rec_state_slot_stride = 32u * 128u * 128u * 4u;
            gdn.rec_state_bf16 = bf16_state;
            uint32_t peak = emit_gdn_core_4core(cmd, gdn);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20u);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 10u);
            }
        }
    }

    // 2. Multi-stream FA decode across B=1/2/4/8, kv_bucket=64/256/512, gated & standard GQA
    for (bool gated : {false, true}) {
        for (uint32_t kv_b : {64u, 256u, 512u}) {
            for (uint32_t B : {1u, 2u, 4u, 8u}) {
                MultiCoreCmdBuffer cmd;
                GqaAttentionConfig fa;
                fa.M = B;
                fa.n_streams = B;
                fa.kv_bucket = kv_b;
                fa.max_seq = 4096;
                fa.n_heads = gated ? 16u : 24u;
                fa.n_kv_heads = gated ? 4u : 8u;
                fa.head_dim = gated ? 256u : 128u;
                fa.rotary_dim = gated ? 64u : 128u;
                fa.has_qk_norm = gated;
                fa.attn_output_gate = gated;
                fa.per_token_kv_write = (B > 1u);
                fa.per_stream_kv_read = (B > 1u);
                uint32_t peak = emit_gqa_attention_4core(cmd, fa);
                ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
                cmd.finalize();
                for (uint32_t c = 0; c < kCoreNum; ++c) {
                    ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 10u);
                    ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 5u);
                }
            }
        }
    }
}

TEST_CASE(test_ncore_ops_and_layers_1_2_4_cores) {
    const uint32_t H = 2560, F = 9216, n_q = 16, n_kv = 4, D = 256, R = 64;

    // 1. Standalone column-tiled ops on 1-core (largest width F=9216) must fit within 256 KiB/lane LMEM
    for (uint32_t nc : {1u, 2u, 4u}) {
        {
            MultiCoreCmdBuffer cmd(nc);
            SwiGluConfig sc;
            sc.M = 64; sc.ffn_size = F;
            uint32_t peak = emit_swiglu_4core(cmd, sc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = nc; c < kCoreNum; ++c) ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
        }
        {
            MultiCoreCmdBuffer cmd(nc);
            ResidualAddConfig rc;
            rc.M = 64; rc.hidden = F;
            uint32_t peak = emit_residual_add_4core(cmd, rc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = nc; c < kCoreNum; ++c) ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
        }
        {
            MultiCoreCmdBuffer cmd(nc);
            PosEmbedBilinearConfig pc;
            pc.grid_h = 16; pc.grid_w = 16; pc.hidden = 1024;
            uint32_t peak = emit_pos_embed_bilinear_4core(cmd, pc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = nc; c < kCoreNum; ++c) ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
        }
    }

    // 2. Full Qwen3.5-4B hybrid layers (GDN + Gated FA) + OutputHead across 1/2/4 cores
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (uint32_t M : {1u, 4u, 64u, 512u}) {
            auto neuron = plan_neuron_layout(M, H, F, n_q, n_kv, D, true, 16, 32, 128);
            auto rm = plan_rope_mask_layout(M, R, (M <= 4u) ? 256u : 512u);

            for (bool is_gdn : {false, true}) {
                TransformerLayerConfig cfg;
                cfg.M = M;
                cfg.kv_bucket = (M <= 4u) ? 256u : 512u;
                cfg.max_seq = 4096;
                cfg.hidden_size = H;
                cfg.ffn_size = F;
                cfg.n_heads = n_q;
                cfg.n_kv_heads = n_kv;
                cfg.head_dim = D;
                cfg.rotary_dim = R;
                cfg.is_gdn = is_gdn;
                cfg.gdn_chunkwise_wy = (M > 1u);
                cfg.gdn_num_k_heads = 16;
                cfg.gdn_num_v_heads = 32;
                cfg.gdn_head_dim = 128;
                cfg.gdn_conv_kernel = 4;
                cfg.has_qk_norm = !is_gdn;
                cfg.attn_output_gate = !is_gdn;
                cfg.quant.is_gdn = is_gdn;
                cfg.neuron = neuron;
                cfg.rope_mask = rm;
                if (M == 4u) {
                    cfg.fa_n_streams = 4u;
                    cfg.fa_per_token_kv_write = true;
                    cfg.fa_per_stream_kv_read = true;
                    cfg.gdn_n_seqs = 4u;
                    cfg.gdn_conv_slot_stride = 8192u * 4u * 4u;
                    cfg.gdn_rec_slot_stride = 32u * 128u * 128u * 4u;
                }

                MultiCoreCmdBuffer cmd = jit_transformer_layer_4core(cfg, nc);
                ASSERT_EQ(cmd.num_cores(), nc);
                for (uint32_t c = 0; c < nc; ++c) {
                    ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20u);
                    ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 10u);
                    ASSERT_EQ(cmd.core(c).bdc_bytes().size() % kCmdAlignBytes, 0u);
                    ASSERT_EQ(cmd.core(c).gdma_bytes().size() % kCmdAlignBytes, 0u);
                }
                for (uint32_t c = nc; c < kCoreNum; ++c) {
                    ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
                    ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 0u);
                }
            }
        }

        OutputHeadConfig hcfg;
        hcfg.hidden_size = H;
        hcfg.vocab_size = 248320;
        hcfg.lm_head_bits = 6;
        hcfg.tag_input = 13;
        MultiCoreCmdBuffer head = jit_output_head_4core(hcfg, nc);
        ASSERT_EQ(head.num_cores(), nc);
        for (uint32_t c = 0; c < nc; ++c) {
            ASSERT_TRUE(head.core(c).bdc_cmd_count() > 0u);
            ASSERT_TRUE(head.core(c).gdma_cmd_count() > 0u);
        }
        for (uint32_t c = nc; c < kCoreNum; ++c) {
            ASSERT_EQ(head.core(c).bdc_cmd_count(), 0u);
            ASSERT_EQ(head.core(c).gdma_cmd_count(), 0u);
        }
    }
}

int main() {
    return test_fw::run_all("test_jit_ops_layer");
}
