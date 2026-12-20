#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/runtime.hpp"
#include "cv84x6/vision.hpp"
#include "test_framework.hpp"
#include "../src/vision_device.hpp"

#include <cmath>
#include <cstring>
#include <vector>

using namespace cv84x6;

namespace {

VisionConfig make_qwen35_vcfg() {
    VisionConfig vc;
    vc.has_vision_encoder = true;
    vc.projector_type = "qwen3vl_merger";
    vc.n_layers = 24;
    vc.hidden_size = 1024;
    vc.ffn_size = 4096;
    vc.n_heads = 16;
    vc.head_dim = 64;
    vc.patch_size = 16;
    vc.temporal_patch_size = 2;
    vc.spatial_merge_size = 2;
    vc.projection_dim = 2560;
    vc.num_position_embeddings = 2304;
    vc.ln_eps = 1e-6f;
    vc.use_gelu = true;
    return vc;
}

ImageRgb make_synthetic_image(uint32_t w, uint32_t h) {
    ImageRgb img;
    img.width = w;
    img.height = h;
    img.rgb.resize(static_cast<size_t>(w) * h * 3u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
            img.rgb[idx + 0] = static_cast<uint8_t>((x * 255u) / std::max(1u, w - 1u));
            img.rgb[idx + 1] = static_cast<uint8_t>((y * 255u) / std::max(1u, h - 1u));
            img.rgb[idx + 2] = static_cast<uint8_t>(((x + y) * 127u) / std::max(1u, w + h - 2u));
        }
    }
    return img;
}

TEST_CASE(smart_resize_and_preprocess_5_resolutions) {
    VisionConfig vc = make_qwen35_vcfg();

    struct ResCase {
        uint32_t w, h;
        uint32_t exp_gh, exp_gw;
    };
    const std::vector<ResCase> cases = {
        {224, 224, 16, 16}, // 224*224=50176 < min_pixels(65536) -> smart_resize upscales to 256x256 (16x16)
        {384, 384, 24, 24},
        {560, 560, 36, 36}, // 560/32 = 17.5 -> banker's round to even = 18 -> 576/16 = 36
        {768, 512, 32, 48},
        {1024, 768, 48, 64},
    };

    for (const auto& rc : cases) {
        ImageRgb img = make_synthetic_image(rc.w, rc.h);
        PreprocessedImage prep;
        std::string err;
        ASSERT_TRUE(preprocess_qwen35_image(img, vc, prep, 65536ULL, 16777216ULL, &err));
        ASSERT_EQ(prep.grid_h, rc.exp_gh);
        ASSERT_EQ(prep.grid_w, rc.exp_gw);
        ASSERT_EQ(prep.num_patches, rc.exp_gh * rc.exp_gw);
        ASSERT_EQ(prep.num_vis_tokens, (rc.exp_gh * rc.exp_gw) / 4u);
        ASSERT_EQ(prep.patch_dim, 1536u);
        ASSERT_EQ(prep.pixels_bf16.size(), static_cast<size_t>(prep.num_patches) * 1536u);
        ASSERT_EQ(prep.rope_cos.size(), static_cast<size_t>(prep.num_patches) * 32u);
        ASSERT_EQ(prep.rope_sin.size(), static_cast<size_t>(prep.num_patches) * 32u);
        ASSERT_EQ(prep.bh_bf16.size(), static_cast<size_t>(rc.exp_gh) * 48u);
        ASSERT_EQ(prep.bw_even_bf16.size(), static_cast<size_t>(rc.exp_gw / 2u) * 48u);
        ASSERT_EQ(prep.bw_odd_bf16.size(), static_cast<size_t>(rc.exp_gw / 2u) * 48u);

        // Verify normalized pixel values are in [-1.0, 1.0] and temporal frames t=0, t=1 match
        for (size_t i = 0; i < prep.pixels_f32.size(); ++i) {
            ASSERT_TRUE(prep.pixels_f32[i] >= -1.0001f && prep.pixels_f32[i] <= 1.0001f);
        }
        for (uint32_t k = 0; k < 768u; ++k) {
            ASSERT_NEAR(prep.pixels_f32[k], prep.pixels_f32[768u + k], 1e-7f);
        }

        // Verify each bilinear row of B_h sums to ~1.0
        for (uint32_t y = 0; y < rc.exp_gh; ++y) {
            float s = 0.0f;
            for (uint32_t j = 0; j < 48u; ++j) s += bf16_to_f32(prep.bh_bf16[y * 48u + j]);
            ASSERT_NEAR(s, 1.0f, 0.02f);
        }
    }
}

TEST_CASE(mrope_3d_interleaved_and_multi_image) {
    // Prompt: [BOS, <|vision_start|>, 4x <|image_pad|>, <|vision_end|>, T1, <|vision_start|>, 6x <|image_pad|>, <|vision_end|>, T2]
    const uint32_t IMG_PAD = 248056u;
    const uint32_t VIS_ST = 248053u;
    const uint32_t VIS_ED = 248054u;
    std::vector<uint32_t> ids = {
        10, VIS_ST,
        IMG_PAD, IMG_PAD, IMG_PAD, IMG_PAD, // image 0: grid (1, 4, 4) -> merged (1, 2, 2)
        VIS_ED, 20, VIS_ST,
        IMG_PAD, IMG_PAD, IMG_PAD, IMG_PAD, IMG_PAD, IMG_PAD, // image 1: grid (1, 4, 6) -> merged (1, 2, 3)
        VIS_ED, 30
    };
    std::vector<ImageGridDim> grids = {{1, 4, 4}, {1, 4, 6}};
    std::vector<int32_t> pos3;
    int32_t next_pos = build_mrope_position_ids(ids, grids, IMG_PAD, 2u, 0, pos3);

    const size_t n = ids.size();
    ASSERT_EQ(pos3.size(), n * 3u);
    // Token 0,1 (text + <|vision_start|>): 0, 1
    ASSERT_EQ(pos3[0], 0); ASSERT_EQ(pos3[n + 0], 0); ASSERT_EQ(pos3[2 * n + 0], 0);
    ASSERT_EQ(pos3[1], 1); ASSERT_EQ(pos3[n + 1], 1); ASSERT_EQ(pos3[2 * n + 1], 1);
    // Image 0 pads at indices 2..5: t=2, h in {2,3}, w in {2,3}
    ASSERT_EQ(pos3[2], 2); ASSERT_EQ(pos3[n + 2], 2); ASSERT_EQ(pos3[2 * n + 2], 2);
    ASSERT_EQ(pos3[3], 2); ASSERT_EQ(pos3[n + 3], 2); ASSERT_EQ(pos3[2 * n + 3], 3);
    ASSERT_EQ(pos3[4], 2); ASSERT_EQ(pos3[n + 4], 3); ASSERT_EQ(pos3[2 * n + 4], 2);
    ASSERT_EQ(pos3[5], 2); ASSERT_EQ(pos3[n + 5], 3); ASSERT_EQ(pos3[2 * n + 5], 3);
    // st_idx after image 0 = 2 + max(1, 2, 2) = 4; VIS_ED(6)->4, 20(7)->5, VIS_ST(8)->6
    ASSERT_EQ(pos3[6], 4);
    ASSERT_EQ(pos3[7], 5);
    ASSERT_EQ(pos3[8], 6);
    // Image 1 pads at indices 9..14: t=7, h in {7,8}, w in {7,8,9}
    ASSERT_EQ(pos3[9], 7);  ASSERT_EQ(pos3[n + 9], 7);  ASSERT_EQ(pos3[2 * n + 9], 7);
    ASSERT_EQ(pos3[14], 7); ASSERT_EQ(pos3[n + 14], 8); ASSERT_EQ(pos3[2 * n + 14], 9);
    // st_idx after image 1 = 7 + max(1, 2, 3) = 10; VIS_ED(15)->10, 30(16)->11; next_pos = 12
    ASSERT_EQ(pos3[15], 10);
    ASSERT_EQ(pos3[16], 11);
    ASSERT_EQ(next_pos, 12);

    // Verify fill_mrope_and_mask_buffer matches 1D RoPE when t == h == w, and interleaves [11,11,10]
    const uint32_t sec[3] = {11, 11, 10};
    auto rml = plan_rope_mask_layout(static_cast<uint32_t>(n), 64u, 64u);
    std::vector<uint8_t> buf;
    fill_mrope_and_mask_buffer(buf, rml, pos3.data(), 0u, static_cast<uint32_t>(n),
                               64u, 64u, 10000000.0f, sec, /*interleaved=*/true);
    const auto* cos_p = reinterpret_cast<const float*>(buf.data() + rml.cos_off);
    const auto* sin_p = reinterpret_cast<const float*>(buf.data() + rml.sin_off);
    // Check image 1 last pad (row 14: t=7, h=8, w=9):
    // bin 0 -> T(7), bin 1 -> H(8), bin 2 -> W(9), bin 3 -> T(7), bin 31 -> H(8) (1 + 3*10 = 31)
    auto check_bin = [&](uint32_t bin, double pos_val) {
        double inv_f = 1.0 / std::pow(10000000.0, (2.0 * bin) / 64.0);
        ASSERT_NEAR(cos_p[14 * 32 + bin], static_cast<float>(std::cos(pos_val * inv_f)), 1e-6f);
        ASSERT_NEAR(sin_p[14 * 32 + bin], static_cast<float>(std::sin(pos_val * inv_f)), 1e-6f);
    };
    check_bin(0, 7.0);
    check_bin(1, 8.0);
    check_bin(2, 9.0);
    check_bin(3, 7.0);
    check_bin(30, 7.0);
    check_bin(31, 8.0);
}

TEST_CASE(generic_k_outer_multi_proj_fused_swiglu_and_bf16) {
    // 1. K-outer resident-Y on Qwen3.5 down_proj (M=512, K=9216, N=2560, W4 & W6)
    for (uint32_t bits : {4u, 5u, 6u, 8u}) {
        Dq2MatMulConfig cfg;
        cfg.M = 512; cfg.K = 9216; cfg.N = 2560;
        cfg.weight_bits = bits; cfg.group_size = 32;
        cfg.allow_k_outer_resident_y = true;
        Dq2MatMulTilingInfo ti;
        MultiCoreCmdBuffer cmd = jit_dq2_matmul_4core(cfg, &ti);
        ASSERT_TRUE(ti.peak_lmem_bytes_per_lane <= kLaneSize);
        if (bits == 4u || bits == 6u) {
            ASSERT_TRUE(ti.use_k_outer_resident_y);
            ASSERT_EQ(ti.tm, 512u); // 1 single weight pass instead of 4x-8x!
        }
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0u);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0u);
        }
    }

    // 2. Generic Multi-Projection Shared-Input MatMul (GDN 4-way + FA 3-way, M=1 and M=512)
    for (uint32_t M : {1u, 512u}) {
        MultiCoreCmdBuffer cmd;
        Dq2MultiMatMulConfig multi;
        multi.M = M; multi.K = 2560;
        multi.tag_input = kTagActNeuron;
        multi.projs = {
            {8192, 32, 6, false, kTagActNeuron, kTagLayerWeights, kTagLayerWeights, 0, 0, 0, 16},
            {4096, 32, 4, false, kTagActNeuron, kTagLayerWeights, kTagLayerWeights, 0, 0, 0, 17},
            {32,   32, 8, false, kTagActNeuron, kTagLayerWeights, kTagLayerWeights, 0, 0, 0, 18},
            {32,   32, 8, false, kTagActNeuron, kTagLayerWeights, kTagLayerWeights, 0, 0, 0, 19},
        };
        uint32_t peak = emit_dq2_multi_matmul_4core(cmd, multi);
        cmd.finalize();
        ASSERT_TRUE(peak <= kLaneSize);
        ASSERT_TRUE(cmd.patch_addresses(PatchRole::Weight, kTagLayerWeights, 4096, 16) > 0u);
        ASSERT_TRUE(cmd.patch_addresses(PatchRole::Weight, kTagLayerWeights, 8192, 17) > 0u);
        ASSERT_TRUE(cmd.patch_addresses(PatchRole::Weight, kTagLayerWeights, 12288, 18) > 0u);
        ASSERT_TRUE(cmd.patch_addresses(PatchRole::Weight, kTagLayerWeights, 16384, 19) > 0u);
    }

    // 3. Generic Fused Dual-Proj + SwiGLU (Qwen3.5 2560->9216 & Qwen3-0.6B 1024->3072, M=1 and M=512)
    for (auto [K, N, gb, ub] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>>{
             {2560, 9216, 4, 4}, {2560, 9216, 5, 4}, {1024, 3072, 4, 4}, {1024, 3072, 6, 4}}) {
        for (uint32_t M : {1u, 64u, 512u}) {
            MultiCoreCmdBuffer cmd;
            Dq2FusedSwiGluConfig fsg;
            fsg.M = M; fsg.K = K; fsg.N = N;
            fsg.gate_bits = gb; fsg.up_bits = ub;
            fsg.slot_gate = 13; fsg.slot_up = 14;
            uint32_t peak = emit_dq2_fused_swiglu_4core(cmd, fsg);
            cmd.finalize();
            ASSERT_TRUE(peak <= kLaneSize);
            ASSERT_TRUE(cmd.patch_addresses(PatchRole::Weight, kTagLayerWeights, 4096, 13) > 0u);
            ASSERT_TRUE(cmd.patch_addresses(PatchRole::Weight, kTagLayerWeights, 8192, 14) > 0u);
            ASSERT_TRUE(cmd.patch_addresses(PatchRole::ScaleZp, kTagLayerWeights, 12288, 13) > 0u);
            ASSERT_TRUE(cmd.patch_addresses(PatchRole::ScaleZp, kTagLayerWeights, 16384, 14) > 0u);
        }
    }

    // 4. Generic BF16 MatMul (+ Bias + GELU_tanh / GELU_erf + Fused Residual + K-outer)
    for (MatMulPostAct act : {MatMulPostAct::None, MatMulPostAct::GeluTanh, MatMulPostAct::GeluErf}) {
        MultiCoreCmdBuffer cmd;
        Bf16MatMulConfig bf;
        bf.M = 576; bf.K = 4096; bf.N = 1024;
        bf.has_bias = true;
        bf.post_act = act;
        bf.fuse_residual = (act == MatMulPostAct::None);
        bf.patch_slot_id = 211;
        bf.bias_slot_id = 212;
        uint32_t peak = emit_bf16_matmul_4core(cmd, bf);
        cmd.finalize();
        ASSERT_TRUE(peak <= kLaneSize);
        ASSERT_TRUE(cmd.patch_addresses(PatchRole::Weight, kTagVitWeights, 4096, 211) > 0u);
        ASSERT_TRUE(cmd.patch_addresses(PatchRole::Bias, kTagVitWeights, 8192, 212) > 0u);
    }
}

TEST_CASE(vit_batch_keeps_independent_coordinates_and_tail_masks) {
    auto vc = make_qwen35_vcfg();
    std::vector<PreprocessedImage> items(4);
    for (size_t i = 0; i < items.size(); ++i) {
        auto img = make_synthetic_image(224, 224);
        img.rgb[0] = uint8_t(i * 50);
        ASSERT_TRUE(preprocess_qwen35_image(img, vc, items[i], 1));
        PreprocessedImage device;
        ASSERT_TRUE(detail::prepare_vision_input(img, vc, device, 1, 16777216u, nullptr));
        ASSERT_TRUE(device.pixels_f32.empty());
        ASSERT_TRUE(device.pixels_bf16 == items[i].pixels_bf16);
        ASSERT_TRUE(device.rope_cos == items[i].rope_cos && device.rope_sin == items[i].rope_sin);
    }
    for (unsigned b : {2u, 3u, 4u}) {
        auto act = plan_vit_act_layout(14, 14, vc, b);
        auto dyn = plan_vit_dynamic_layout(14, 14, vc, b);
        ASSERT_EQ(act.s_pad, 256u);
        std::vector<uint8_t> buf;
        fill_vit_dynamic_batch(buf, dyn, items.data(), b, vc);
        std::vector<uint8_t> mapped(dyn.total_bytes);
        detail::write_vision_inputs(mapped.data(), mapped.size(), dyn, items.data(), b, vc);
        ASSERT_TRUE(buf == mapped);
        const auto* mask = reinterpret_cast<const float*>(buf.data() + dyn.tail_mask_off);
        ASSERT_EQ(mask[195], 0.f);
        ASSERT_TRUE(mask[196] < -1e8f);
        for (size_t i = 0; i < b; ++i) {
            const auto& px = items[i].pixels_bf16;
            const size_t bytes = px.size() * sizeof(uint16_t);
            ASSERT_EQ(std::memcmp(buf.data() + dyn.pixels_off + bytes * i, px.data(), bytes), 0);
        }
        for (unsigned nc : {1u, 2u, 4u}) {
            auto stem = jit_vit_stem_4core(14, 14, vc, act, dyn, {}, nc);
            auto blk = jit_vit_block_4core(196 * b, vc, act, dyn, {}, nc);
            auto merge = jit_vit_merger_4core(196 * b, vc, act, {}, true, nc);
            ASSERT_TRUE(stem.core(0).gdma_size() && merge.core(0).gdma_size());
            ASSERT_TRUE(patch_vit_block_cmd_buffer(blk, {}) > 0);
        }
    }
    auto dyn = plan_vit_dynamic_layout(14, 14, vc, 2);
    items[1].grid_h = 16;
    std::vector<uint8_t> buf;
    bool rejected = false;
    try { fill_vit_dynamic_batch(buf, dyn, items.data(), 2, vc); }
    catch (const std::invalid_argument&) { rejected = true; }
    ASSERT_TRUE(rejected);
    rejected = false;
    try { plan_vit_act_layout(64, 64, vc, 2); }
    catch (const std::invalid_argument&) { rejected = true; }
    ASSERT_TRUE(rejected);
}

TEST_CASE(vit_full_26group_jit_and_payload_budget) {
    VisionConfig vc = make_qwen35_vcfg();

    for (auto [gh, gw] : std::vector<std::pair<uint32_t, uint32_t>>{
             {14, 14}, {24, 24}, {36, 36}, {32, 48}, {48, 64}}) {
        const uint32_t S = gh * gw;
        auto act = plan_vit_act_layout(gh, gw, vc);
        auto dyn = plan_vit_dynamic_layout(gh, gw, vc);
        VitWeightOffsets w;
        w.blocks.resize(vc.n_layers);

        MultiCoreCmdBuffer stem = jit_vit_stem_4core(gh, gw, vc, act, dyn, w);
        MultiCoreCmdBuffer blk_tmpl = jit_vit_block_4core(S, vc, act, dyn);
        MultiCoreCmdBuffer merger = jit_vit_merger_4core(S, vc, act, w, true);

        // Verify PatchTable covers all 12 block weight/bias slots across all 4 cores
        MultiCoreCmdBuffer blk0 = blk_tmpl;
        VitBlockWeightOffsets bw0;
        bw0.ln1_w = 1024; bw0.ln1_b = 2048;
        bw0.qkv_w = 4096; bw0.qkv_b = 8192;
        bw0.out_w = 12288; bw0.out_b = 16384;
        bw0.ln2_w = 20480; bw0.ln2_b = 24576;
        bw0.up_w = 28672; bw0.up_b = 32768;
        bw0.down_w = 36864; bw0.down_b = 40960;
        size_t patched = patch_vit_block_cmd_buffer(blk0, bw0);
        ASSERT_TRUE(patched > 48u);
        size_t bound = 0;
        for (uint32_t c = 0; c < blk_tmpl.num_cores(); ++c) {
            const auto& core = blk_tmpl.core(c);
            auto dst = core.gdma_bytes();
            bound += detail::bind_vision_block(core, dst.data(), bw0);
            ASSERT_TRUE(dst == blk0.core(c).gdma_bytes());
        }
        ASSERT_EQ(patched, bound);

        // Verify 26-group MULTI_FULLNET payload stays well within TPU coprocessor 8192B limit!
        MultiFullnetRequest req;
        req.inputs.push_back({0x100000000ULL, make_tagged_addr(kTagVitAct, 0), 1024});
        req.inputs.push_back({0x110000000ULL, make_tagged_addr(kTagVitWeights, 0), 1024});
        req.inputs.push_back({0x120000000ULL, make_tagged_addr(kTagVitDynamic, 0), 1024});
        req.outputs.push_back({0x130000000ULL, make_tagged_addr(kTagVitOut, 0), 1024});
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            auto push_g = [&](const MultiCoreCmdBuffer& m) {
                req.cmd_groups[c].push_back({
                    static_cast<int32_t>(m.core(c).bdc_cmd_count()),
                    static_cast<int32_t>(m.core(c).gdma_cmd_count()),
                    static_cast<uint32_t>(m.core(c).bdc_bytes().size()),
                    static_cast<uint32_t>(m.core(c).gdma_bytes().size()),
                });
            };
            push_g(stem);
            for (uint32_t l = 0; l < vc.n_layers; ++l) push_g(blk0);
            push_g(merger);
        }
        auto payload = build_multi_fullnet_payload(req);
        ASSERT_TRUE(payload.size() <= kMaxMultiFullnetPayloadBytes);
    }
}

TEST_CASE(optimized_transformer_layers_qwen35_and_qwen3) {
    // Verify BOTH Qwen3.5 (FA + GDN) and Qwen3-0.6B generate cleanly with all generic opts enabled
    for (bool is_gdn : {false, true}) {
        for (uint32_t M : {1u, 512u}) {
            TransformerLayerConfig lcfg;
            lcfg.M = M;
            lcfg.kv_bucket = (M == 1u) ? 256u : 512u;
            lcfg.max_seq = 4096u;
            lcfg.hidden_size = 2560u;
            lcfg.ffn_size = 9216u;
            lcfg.n_heads = 16u;
            lcfg.n_kv_heads = 4u;
            lcfg.head_dim = 256u;
            lcfg.rotary_dim = 64u;
            lcfg.attn_output_gate = true;
            lcfg.is_gdn = is_gdn;
            lcfg.gdn_chunkwise_wy = true;
            lcfg.use_multi_proj = true;
            lcfg.use_fused_swiglu = true;
            lcfg.use_fused_res_norm = true;
            lcfg.use_k_outer_resident_y = true;
            lcfg.quant.is_gdn = is_gdn;
            lcfg.quant.qkv_bits = 6u;
            lcfg.quant.gate_bits = 5u;
            lcfg.quant.down_bits = 6u;
            lcfg.neuron = plan_neuron_layout(M, 2560, 9216, 16, 4, 256, true, 16, 32, 128, false);
            lcfg.rope_mask = plan_rope_mask_layout(M, 64, lcfg.kv_bucket);

            MultiCoreCmdBuffer cmd = jit_transformer_layer_4core(lcfg);
            LayerWeightOffsets w{};
            w.attn_norm_w = 256; w.ffn_norm_w = 512;
            w.gate_w = 4096; w.up_w = 8192; w.down_w = 12288;
            size_t patched = is_gdn
                                 ? patch_gdn_layer_cmd_buffer(cmd, w, 1024, 2048)
                                 : patch_layer_cmd_buffer(cmd, w, 1024, 2048);
            ASSERT_TRUE(patched > 40u);
        }
    }

    // Qwen3-0.6B automatic generic optimization verification (zero Qwen3-specific code!)
    for (uint32_t M : {1u, 64u}) {
        TransformerLayerConfig q3;
        q3.M = M; q3.kv_bucket = 256u; q3.max_seq = 2048u;
        q3.hidden_size = 1024u; q3.ffn_size = 3072u;
        q3.n_heads = 16u; q3.n_kv_heads = 8u; q3.head_dim = 128u;
        q3.has_qk_norm = true; q3.attn_output_gate = false; q3.is_gdn = false;
        q3.use_multi_proj = true; q3.use_fused_swiglu = true;
        q3.use_fused_res_norm = true; q3.use_k_outer_resident_y = true;
        q3.neuron = plan_neuron_layout(M, 1024, 3072, 16, 8, 128, false, 0, 0, 0, false);
        q3.rope_mask = plan_rope_mask_layout(M, 128, 256);

        MultiCoreCmdBuffer cmd = jit_transformer_layer_4core(q3);
        LayerWeightOffsets w{};
        size_t patched = patch_layer_cmd_buffer(cmd, w, 1024, 2048);
        ASSERT_TRUE(patched > 40u);
    }
}

TEST_CASE(mmproj_gguf_metadata_parsing) {
    GgufFile mm;
    if (!mm.open("/tmp/cv84x6_gguf_q35/mmproj-BF16.gguf")) {
        // Optional when file is not present on host CI
        return;
    }
    const auto& vc = mm.vision_config();
    ASSERT_TRUE(vc.has_vision_encoder);
    ASSERT_EQ(vc.n_layers, 24u);
    ASSERT_EQ(vc.hidden_size, 1024u);
    ASSERT_EQ(vc.ffn_size, 4096u);
    ASSERT_EQ(vc.n_heads, 16u);
    ASSERT_EQ(vc.head_dim, 64u);
    ASSERT_EQ(vc.patch_size, 16u);
    ASSERT_EQ(vc.spatial_merge_size, 2u);
    ASSERT_EQ(vc.projection_dim, 2560u);
    ASSERT_EQ(vc.num_position_embeddings, 2304u);
    ASSERT_NEAR(vc.ln_eps, 1e-6f, 1e-8f);
    ASSERT_TRUE(mm.find_tensor("v.patch_embd.weight") != nullptr);
    ASSERT_TRUE(mm.find_tensor("v.patch_embd.weight.1") != nullptr);
    ASSERT_TRUE(mm.find_tensor("v.position_embd.weight") != nullptr);
    ASSERT_TRUE(mm.find_tensor("mm.0.weight") != nullptr);
    ASSERT_TRUE(mm.find_tensor("mm.2.weight") != nullptr);
}

TEST_CASE(vit_and_transformer_1_2_4_cores) {
    VisionConfig vc;
    vc.has_vision_encoder = true;
    vc.n_layers = 24;
    vc.hidden_size = 1024;
    vc.ffn_size = 4096;
    vc.n_heads = 16;
    vc.head_dim = 64;
    vc.patch_size = 16;
    vc.spatial_merge_size = 2;
    vc.projection_dim = 2560;
    vc.num_position_embeddings = 2304;

    const uint32_t gh = 16, gw = 16;
    const uint32_t S = gh * gw;
    auto act = plan_vit_act_layout(gh, gw, vc);
    auto dyn = plan_vit_dynamic_layout(gh, gw, vc);
    VitWeightOffsets w{};
    w.blocks.resize(vc.n_layers);
    w.patch_w = 0; w.patch_b = 4096; w.pos_emb_w = 8192;
    w.post_ln_w = 16384; w.post_ln_b = 20480;
    w.mm0_w = 24576; w.mm0_b = 28672; w.mm2_w = 32768; w.mm2_b = 36864;

    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer stem = jit_vit_stem_4core(gh, gw, vc, act, dyn, w, nc);
        MultiCoreCmdBuffer blk = jit_vit_block_4core(S, vc, act, dyn, {}, nc);
        MultiCoreCmdBuffer merger = jit_vit_merger_4core(S, vc, act, w, true, nc);

        for (const auto* m : {&stem, &blk, &merger}) {
            ASSERT_EQ(m->num_cores(), nc);
            for (uint32_t c = 0; c < nc; ++c) {
                ASSERT_TRUE(m->core(c).bdc_cmd_count() > 0u);
                ASSERT_TRUE(m->core(c).gdma_cmd_count() > 0u);
            }
            for (uint32_t c = nc; c < kCoreNum; ++c) {
                ASSERT_EQ(m->core(c).bdc_cmd_count(), 0u);
                ASSERT_EQ(m->core(c).gdma_cmd_count(), 0u);
            }
        }

        MultiFullnetRequest req;
        req.num_cores = nc;
        req.inputs.push_back({0x100000000ULL, make_tagged_addr(kTagVitAct, 0), 1024});
        req.inputs.push_back({0x110000000ULL, make_tagged_addr(kTagVitWeights, 0), 1024});
        req.inputs.push_back({0x120000000ULL, make_tagged_addr(kTagVitDynamic, 0), 1024});
        req.outputs.push_back({0x130000000ULL, make_tagged_addr(kTagVitOut, 0), 1024});
        for (uint32_t c = 0; c < nc; ++c) {
            auto push_g = [&](const MultiCoreCmdBuffer& m) {
                req.cmd_groups[c].push_back({
                    static_cast<int32_t>(m.core(c).bdc_cmd_count()),
                    static_cast<int32_t>(m.core(c).gdma_cmd_count()),
                    static_cast<uint32_t>(m.core(c).bdc_bytes().size()),
                    static_cast<uint32_t>(m.core(c).gdma_bytes().size()),
                });
            };
            push_g(stem);
            for (uint32_t l = 0; l < vc.n_layers; ++l) push_g(blk);
            push_g(merger);
        }
        auto payload = build_multi_fullnet_payload(req);
        ASSERT_TRUE(payload.size() > 0u && payload.size() <= kMaxMultiFullnetPayloadBytes);
    }
}

} // namespace

int main() {
    return test_fw::run_all("test_vision_and_opt");
}
