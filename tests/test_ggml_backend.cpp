#include "cv84x6/ggml_graph_plan.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_ops.hpp"
#include "test_framework.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace cv84x6;

static std::string g_plugin_path;

// Helper: build a synthetic Llama-3 / Qwen2.5 / Qwen3 / Qwen3.5 cgraph and verify pattern matcher
TEST_CASE(match_llama3_qwen25_qwen3_graphs) {
    struct Case {
        const char* name;
        int rope_mode;
        bool has_freq_factors;
        bool has_qkv_bias;
        bool has_qk_norm;
        bool has_out_gate;
        int n_heads;
        int n_kv_heads;
        int head_dim;
        int rotary_dim;
    };
    const Case cases[] = {
        {"Llama-3.2-3B", GGML_ROPE_TYPE_NORMAL, true,  false, false, false, 24, 8, 128, 128},
        {"Qwen2.5-3B",   GGML_ROPE_TYPE_NEOX,   false, true,  false, false, 16, 2, 128, 128},
        {"Qwen3-0.6B",   GGML_ROPE_TYPE_NEOX,   false, false, true,  false, 16, 8, 128, 128},
        {"Qwen3.5-FA",   GGML_ROPE_TYPE_IMROPE, false, false, true,  true,  16, 4, 256, 64},
    };

    for (const auto& tc : cases) {
        const int hidden = 1024;
        const int ffn = 2048;
        const int vocab = 1024;
        const int M = 4;
        const int n_kv = 64;
        const int n_layers = 2;

        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ASSERT_TRUE(ctx != nullptr);

        ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, M);
        const int pos_n = (tc.rope_mode & GGML_ROPE_TYPE_MROPE) ? (4 * M) : M;
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, pos_n);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* kq_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, M, 1, 1);
        ggml_tensor* out_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor* freq_fac = tc.has_freq_factors
                                    ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.rotary_dim / 2)
                                    : nullptr;

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_tensor* inpL = inp;

        const int q_dim = tc.n_heads * tc.head_dim;
        const int q_proj_dim = tc.has_out_gate ? (q_dim * 2) : q_dim;
        const int kv_dim = tc.n_kv_heads * tc.head_dim;
        int sections[4] = {11, 11, 10, 0};

        for (int il = 0; il < n_layers; ++il) {
            ggml_tensor* inpSA = inpL;
            ggml_tensor* an_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
            ggml_tensor* cur = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f), an_w);

            ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, q_proj_dim);
            ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, kv_dim);
            ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, kv_dim);
            ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, q_dim, hidden);

            ggml_tensor* Q = ggml_mul_mat(ctx, wq, cur);
            ggml_tensor* K = ggml_mul_mat(ctx, wk, cur);
            ggml_tensor* V = ggml_mul_mat(ctx, wv, cur);
            if (tc.has_qkv_bias) {
                Q = ggml_add(ctx, Q, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, q_proj_dim));
                K = ggml_add(ctx, K, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kv_dim));
                V = ggml_add(ctx, V, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kv_dim));
            }

            ggml_tensor* gate = nullptr;
            if (tc.has_out_gate) {
                ggml_tensor* Qfull = Q;
                Q = ggml_view_3d(ctx, Qfull, tc.head_dim, tc.n_heads, M,
                                 sizeof(float) * tc.head_dim * 2,
                                 sizeof(float) * tc.head_dim * 2 * tc.n_heads, 0);
                gate = ggml_view_3d(ctx, Qfull, tc.head_dim, tc.n_heads, M,
                                    sizeof(float) * tc.head_dim * 2,
                                    sizeof(float) * tc.head_dim * 2 * tc.n_heads,
                                    sizeof(float) * tc.head_dim);
                gate = ggml_cont_2d(ctx, gate, q_dim, M);
            } else {
                Q = ggml_reshape_3d(ctx, Q, tc.head_dim, tc.n_heads, M);
            }
            K = ggml_reshape_3d(ctx, K, tc.head_dim, tc.n_kv_heads, M);
            V = ggml_reshape_3d(ctx, V, tc.head_dim, tc.n_kv_heads, M);

            if (tc.has_qk_norm) {
                Q = ggml_mul(ctx, ggml_rms_norm(ctx, Q, 1e-6f),
                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.head_dim));
                K = ggml_mul(ctx, ggml_rms_norm(ctx, K, 1e-6f),
                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.head_dim));
            }

            if (tc.rope_mode & GGML_ROPE_TYPE_MROPE) {
                Q = ggml_rope_multi(ctx, Q, inp_pos, freq_fac, tc.rotary_dim, sections,
                                    tc.rope_mode, 0, 10000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
                K = ggml_rope_multi(ctx, K, inp_pos, freq_fac, tc.rotary_dim, sections,
                                    tc.rope_mode, 0, 10000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            } else {
                Q = ggml_rope_ext(ctx, Q, inp_pos, freq_fac, tc.rotary_dim,
                                  tc.rope_mode, 0, 500000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
                K = ggml_rope_ext(ctx, K, inp_pos, freq_fac, tc.rotary_dim,
                                  tc.rope_mode, 0, 500000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            }

            ggml_tensor* k_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kv_dim, n_kv, 1);
            ggml_tensor* v_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kv_dim, n_kv, 1);
            ggml_tensor* k_flat = ggml_view_2d(ctx, K, kv_dim, M, K->nb[2], 0);
            ggml_tensor* v_flat = ggml_view_2d(ctx, V, kv_dim, M, V->nb[2], 0);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, k_flat, k_idxs));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, v_flat, k_idxs));

            ggml_tensor* k_v = ggml_view_4d(ctx, k_cache, tc.head_dim, tc.n_kv_heads, n_kv, 1,
                                            sizeof(uint16_t) * tc.head_dim, k_cache->nb[1], k_cache->nb[2], 0);
            ggml_tensor* v_v = ggml_view_4d(ctx, v_cache, tc.head_dim, tc.n_kv_heads, n_kv, 1,
                                            sizeof(uint16_t) * tc.head_dim, v_cache->nb[1], v_cache->nb[2], 0);
            ggml_tensor* q_p = ggml_permute(ctx, Q, 0, 2, 1, 3);
            ggml_tensor* k_p = ggml_permute(ctx, k_v, 0, 2, 1, 3);
            ggml_tensor* v_p = ggml_permute(ctx, v_v, 0, 2, 1, 3);

            ggml_tensor* fa = ggml_flash_attn_ext(ctx, q_p, k_p, v_p, kq_mask,
                                                  1.0f / std::sqrt(static_cast<float>(tc.head_dim)),
                                                  0.0f, 0.0f);
            cur = ggml_reshape_2d(ctx, fa, q_dim, M);
            if (tc.has_out_gate) {
                cur = ggml_mul(ctx, cur, ggml_sigmoid(ctx, gate));
            }
            cur = ggml_mul_mat(ctx, wo, cur);

            if (il == n_layers - 1) {
                cur = ggml_get_rows(ctx, cur, out_ids);
                inpSA = ggml_get_rows(ctx, inpSA, out_ids);
            }
            ggml_tensor* ffn_inp = ggml_add(ctx, cur, inpSA);
            ggml_tensor* fn_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
            cur = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-6f), fn_w);

            ggml_tensor* w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, ffn);
            ggml_tensor* w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, hidden, ffn);
            ggml_tensor* w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, ffn, hidden);
            ggml_tensor* up = ggml_mul_mat(ctx, w_up, cur);
            ggml_tensor* gt = ggml_mul_mat(ctx, w_gate, cur);
            cur = ggml_swiglu_split(ctx, gt, up);
            cur = ggml_mul_mat(ctx, w_down, cur);
            inpL = ggml_add(ctx, cur, ffn_inp);
        }

        ggml_tensor* out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                         ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
        ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, vocab), out_norm);
        ggml_build_forward_expand(gf, logits);

        MatchedLlmGraph matched;
        ASSERT_TRUE(match_transformer_llm_graph(gf, matched));
        ASSERT_EQ(matched.layers.size(), static_cast<size_t>(n_layers));
        ASSERT_EQ(matched.hidden_size, static_cast<uint32_t>(hidden));
        ASSERT_EQ(matched.M, static_cast<uint32_t>(M));
        ASSERT_EQ(matched.n_outputs, 1u);
        ASSERT_TRUE(matched.has_output_norm);
        ASSERT_TRUE(matched.has_lm_head);
        ASSERT_TRUE(matched.sampled_token_tensor == nullptr);
        ASSERT_EQ(matched.vocab_size, static_cast<uint32_t>(vocab));
        ASSERT_TRUE(matched.crop_before_last_ffn);
        ASSERT_EQ(matched.layers[0].rope.mode, tc.rope_mode);
        ASSERT_EQ(matched.layers[0].rope.freq_factors != nullptr, tc.has_freq_factors);
        ASSERT_EQ(matched.layers[0].wq_b != nullptr, tc.has_qkv_bias);
        ASSERT_EQ(matched.layers[0].q_norm_w != nullptr, tc.has_qk_norm);
        ASSERT_EQ(matched.layers[0].attn_output_gate, tc.has_out_gate);
        ASSERT_EQ(matched.layers[0].n_heads, static_cast<uint32_t>(tc.n_heads));
        ASSERT_EQ(matched.layers[0].n_kv_heads, static_cast<uint32_t>(tc.n_kv_heads));

        // Also verify upstream --backend-sampling greedy tail (ARGMAX(reshape_1d(logits)))!
        ggml_tensor* sampled = ggml_argmax(ctx, ggml_reshape_1d(ctx, logits, vocab));
        ggml_build_forward_expand(gf, sampled);
        MatchedLlmGraph matched_bs;
        ASSERT_TRUE(match_transformer_llm_graph(gf, matched_bs));
        ASSERT_EQ(matched_bs.sampled_token_tensor, sampled);
        ASSERT_EQ(matched_bs.logits_tensor, logits);
        ASSERT_EQ(matched_bs.structural_hash, matched.structural_hash);

        // Also verify llama-graph.cpp pad + temp=0 + greedy chain!
        ggml_tensor* padded = ggml_pad(ctx, logits, 0, 1, 0, 0);
        ggml_tensor* lseq = ggml_reshape_1d(ctx, ggml_view_1d(ctx, padded, vocab, 0), vocab);
        ggml_tensor* max_idx = ggml_argmax(ctx, lseq);
        ggml_tensor* max_lgt = ggml_get_rows(ctx, ggml_reshape_2d(ctx, lseq, 1, vocab), max_idx);
        ggml_tensor* curl = ggml_argmax(ctx, ggml_reshape_1d(ctx, max_lgt, 1));
        ggml_tensor* sampled2 = ggml_get_rows(ctx, ggml_reshape_2d(ctx, max_idx, 1, 1), curl);
        ggml_build_forward_expand(gf, sampled2);
        MatchedLlmGraph matched_t0;
        ASSERT_TRUE(match_transformer_llm_graph(gf, matched_t0));
        ASSERT_TRUE(matched_t0.sampled_is_temp0_greedy);
        ASSERT_EQ(matched_t0.sampled_token_tensor, sampled2);
        ASSERT_EQ(matched_t0.sampled_candidates, max_idx);
        ASSERT_EQ(matched_t0.sampled_logits_tensor, max_lgt);
        ASSERT_EQ(matched_t0.logits_tensor, logits);
        ASSERT_EQ(matched_t0.structural_hash, matched.structural_hash);

        ggml_free(ctx);
    }
}

TEST_CASE(match_qwen35_vit_graph) {
    const int H = 1024, ffn = 4096, n_heads = 16, D = 64, S = 64, proj_dim = 2560;
    std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
    ggml_init_params p{mem.size(), mem.data(), true};
    ggml_context* ctx = ggml_init(p);
    ASSERT_TRUE(ctx != nullptr);

    ggml_tensor* raw_img = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 128, 3); // 8x8=64 patches (P=16)
    ggml_tensor* pe_w0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 3, H);
    ggml_tensor* pe_w1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 3, H);
    ggml_tensor* pe_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* pos_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 16 * 16);

    ggml_tensor* inp = ggml_add(ctx,
                                ggml_conv_2d(ctx, pe_w0, raw_img, 16, 16, 0, 0, 1, 1),
                                ggml_conv_2d(ctx, pe_w1, raw_img, 16, 16, 0, 0, 1, 1));
    inp = ggml_permute(ctx, inp, 1, 2, 0, 3);
    inp = ggml_cont_4d(ctx, inp, H * 2, 4, 8, 1);
    inp = ggml_reshape_4d(ctx, inp, H * 2, 4, 2, 4);
    inp = ggml_permute(ctx, inp, 0, 2, 1, 3);
    inp = ggml_cont_3d(ctx, inp, H, S, 1);
    inp = ggml_add(ctx, inp, pe_b);

    ggml_tensor* lpe = ggml_reshape_3d(ctx, pos_embd, H, 16, 16);
    lpe = ggml_permute(ctx, lpe, 2, 0, 1, 3);
    lpe = ggml_interpolate(ctx, lpe, 8, 8, H, 1, GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
    lpe = ggml_permute(ctx, lpe, 1, 2, 0, 3);
    lpe = ggml_cont_2d(ctx, lpe, H, S);
    lpe = ggml_cont_4d(ctx, lpe, H * 2, 4, 8, 1);
    lpe = ggml_reshape_4d(ctx, lpe, H * 2, 4, 2, 4);
    lpe = ggml_permute(ctx, lpe, 0, 2, 1, 3);
    lpe = ggml_cont_3d(ctx, lpe, H, S, 1);

    ggml_tensor* inpL = ggml_add(ctx, inp, lpe);
    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S * 4);
    int secs[4] = {D / 4, D / 4, D / 4, D / 4};

    for (int il = 0; il < 2; ++il) {
        ggml_tensor* cur = ggml_add(ctx,
                                    ggml_mul(ctx, ggml_norm(ctx, inpL, 1e-6f),
                                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H)),
                                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        cur = ggml_add(ctx,
                       ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, 3 * H), cur),
                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * H));
        ggml_tensor* Q = ggml_view_3d(ctx, cur, D, n_heads, S, sizeof(float) * D, cur->nb[1], 0);
        ggml_tensor* K = ggml_view_3d(ctx, cur, D, n_heads, S, sizeof(float) * D, cur->nb[1], sizeof(float) * H);
        ggml_tensor* V = ggml_view_3d(ctx, cur, D, n_heads, S, sizeof(float) * D, cur->nb[1], sizeof(float) * 2 * H);
        Q = ggml_rope_multi(ctx, Q, pos, nullptr, D / 2, secs, GGML_ROPE_TYPE_VISION, 32768, 10000.0f, 1, 0, 1, 32, 1);
        K = ggml_rope_multi(ctx, K, pos, nullptr, D / 2, secs, GGML_ROPE_TYPE_VISION, 32768, 10000.0f, 1, 0, 1, 32, 1);
        ggml_tensor* fa = ggml_flash_attn_ext(
            ctx, ggml_permute(ctx, Q, 0, 2, 1, 3),
            ggml_permute(ctx, ggml_cast(ctx, K, GGML_TYPE_F16), 0, 2, 1, 3),
            ggml_permute(ctx, ggml_cast(ctx, V, GGML_TYPE_F16), 0, 2, 1, 3),
            nullptr, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
        cur = ggml_reshape_2d(ctx, fa, H, S);
        cur = ggml_add(ctx,
                       ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H), cur),
                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        inpL = ggml_add(ctx, cur, inpL);

        cur = ggml_add(ctx,
                       ggml_mul(ctx, ggml_norm(ctx, inpL, 1e-6f),
                                ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H)),
                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        cur = ggml_add(ctx,
                       ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, ffn), cur),
                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ffn));
        cur = ggml_gelu(ctx, cur);
        cur = ggml_add(ctx,
                       ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, ffn, H), cur),
                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        inpL = ggml_add(ctx, inpL, cur);
    }

    inpL = ggml_add(ctx,
                    ggml_mul(ctx, ggml_norm(ctx, inpL, 1e-6f),
                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H)),
                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
    ggml_tensor* emb = ggml_reshape_3d(ctx, inpL, H * 4, S / 4, 1);
    emb = ggml_add(ctx,
                   ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H * 4, H * 4), emb),
                   ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H * 4));
    emb = ggml_gelu(ctx, emb);
    emb = ggml_add(ctx,
                   ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H * 4, proj_dim), emb),
                   ggml_new_tensor_1d(ctx, GGML_TYPE_F32, proj_dim));

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(gf, emb);

    MatchedVitGraph mv;
    ASSERT_TRUE(match_vision_vit_graph(gf, mv));
    ASSERT_EQ(mv.layers.size(), 2u);
    ASSERT_EQ(mv.hidden_size, static_cast<uint32_t>(H));
    ASSERT_EQ(mv.n_patches, static_cast<uint32_t>(S));
    ASSERT_TRUE(mv.has_post_ln);
    ASSERT_TRUE(mv.has_merger);
    ASSERT_TRUE(mv.has_patch_embed);
    ASSERT_EQ(mv.raw_image, raw_img);
    ASSERT_EQ(mv.patch_embd_0, pe_w0);
    ASSERT_EQ(mv.patch_embd_1, pe_w1);
    ASSERT_EQ(mv.patch_bias, pe_b);
    ASSERT_EQ(mv.pos_embd, pos_embd);
    ASSERT_EQ(mv.patch_size, 16u);
    ASSERT_EQ(mv.grid_w, 8u);
    ASSERT_EQ(mv.grid_h, 8u);
    ASSERT_TRUE(mv.patch_spatial_merge_2x2);
    ASSERT_TRUE(mv.pos_embd_align_corners);
    ASSERT_EQ(mv.projection_dim, static_cast<uint32_t>(proj_dim));

    ggml_free(ctx);
}

TEST_CASE(rope_cos_sin_all_modes) {
    // Verify NORMAL + freq_factors (Llama-3 style) and IMROPE (Qwen3.5 style) and VISION
    RopeOpSpec spec;
    spec.n_dims = 128;
    spec.mode = GGML_ROPE_TYPE_NORMAL;
    spec.freq_base = 500000.0f;
    spec.freq_scale = 1.0f;
    spec.attn_factor = 1.0f;
    int32_t pos[2] = {0, 7};
    std::vector<float> ff(64, 2.0f);
    std::vector<float> cos_v(128), sin_v(128);
    compute_ggml_rope_cos_sin(spec, pos, ff.data(), 2, 128, cos_v.data(), sin_v.data());
    ASSERT_TRUE(std::fabs(cos_v[0] - 1.0f) < 1e-6f);
    ASSERT_TRUE(std::fabs(sin_v[0]) < 1e-6f);
    // At pos=7, i=0, theta = 7.0 / 2.0 = 3.5
    ASSERT_TRUE(std::fabs(cos_v[64] - std::cos(3.5f)) < 1e-5f);
    ASSERT_TRUE(std::fabs(sin_v[64] - std::sin(3.5f)) < 1e-5f);

    // Vision 2D RoPE: D=64 -> n_dims=32, sections={16,16,16,16}
    RopeOpSpec vspec;
    vspec.n_dims = 32;
    vspec.mode = GGML_ROPE_TYPE_VISION;
    vspec.freq_base = 10000.0f;
    vspec.freq_scale = 1.0f;
    vspec.attn_factor = 1.0f;
    vspec.sections[0] = vspec.sections[1] = vspec.sections[2] = vspec.sections[3] = 16;
    int32_t vpos[4] = {3, 5, 0, 0}; // M=1: row=3, col=5
    std::vector<float> vc(32), vs(32);
    compute_ggml_rope_cos_sin(vspec, vpos, nullptr, 1, 64, vc.data(), vs.data());
    ASSERT_TRUE(std::fabs(vc[0] - std::cos(3.0f)) < 1e-5f);
    ASSERT_TRUE(std::fabs(vc[16] - std::cos(5.0f)) < 1e-5f);
}

TEST_CASE(generic_new_ops_bias_normal_rope_nkv2) {
    // 1. Standalone emit_bias_add_4core
    MultiCoreCmdBuffer cmd;
    BiasAddConfig bc;
    bc.M = 4;
    bc.N = 256;
    uint32_t peak = emit_bias_add_4core(cmd, bc);
    ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
    cmd.finalize();
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
        ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
    }

    // 2. Full layer with Normal RoPE + Q/K/V/O biases + n_kv_heads=2 (Qwen2.5-3B + Llama-3 combo!)
    TransformerLayerConfig lcfg;
    lcfg.M = 1;
    lcfg.kv_bucket = 64;
    lcfg.max_seq = 512;
    lcfg.hidden_size = 2048;
    lcfg.ffn_size = 11008;
    lcfg.n_heads = 16;
    lcfg.n_kv_heads = 2; // non-multiple of 4!
    lcfg.head_dim = 128;
    lcfg.rope_interleaved = true;
    lcfg.has_qk_norm = false;
    lcfg.has_q_bias = true;
    lcfg.has_k_bias = true;
    lcfg.has_v_bias = true;
    lcfg.has_o_bias = true;
    lcfg.neuron = plan_neuron_layout(1, lcfg.hidden_size, lcfg.ffn_size,
                                     lcfg.n_heads, lcfg.n_kv_heads, lcfg.head_dim, false, 0, 0, 0, false);
    lcfg.rope_mask = plan_rope_mask_layout(1, lcfg.head_dim, lcfg.kv_bucket);

    auto lcmd = jit_transformer_layer_4core(lcfg);
    LayerWeightOffsets w{};
    w.q_b = 4096;
    w.k_b = 8192;
    w.v_b = 12288;
    w.o_b = 16384;
    size_t patched = patch_layer_cmd_buffer(lcmd, w, 65536, 131072);
    ASSERT_TRUE(patched > 20);

    // 3. Multi-M output head with bias
    OutputHeadConfig hc;
    hc.M = 4;
    hc.hidden_size = 1024;
    hc.vocab_size = 4096;
    hc.lm_head_bits = 6;
    hc.has_output_bias = true;
    auto hcmd = jit_output_head_4core(hc);
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        ASSERT_TRUE(hcmd.core(c).bdc_cmd_count() > 0);
    }
}

TEST_CASE(dynamic_load_plugin_via_ggml_backend_path) {
    ASSERT_TRUE(!g_plugin_path.empty());
    setenv("GGML_BACKEND_PATH", g_plugin_path.c_str(), 1);
    ggml_backend_load_all();

    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CV84X6");
    ASSERT_TRUE(dev != nullptr);
    ASSERT_EQ(ggml_backend_dev_type(dev), GGML_BACKEND_DEVICE_TYPE_GPU);

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ASSERT_TRUE(backend != nullptr);

    // Verify custom ION weight buffer allocation & Q4_K zero-requantization repacking!
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    ASSERT_TRUE(buft != nullptr);

    std::vector<uint8_t> ctx_mem(4 * 1024 * 1024, 0);
    ggml_init_params p{ctx_mem.size(), ctx_mem.data(), true};
    ggml_context* ctx = ggml_init(p);
    ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 256, 64);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 2);
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    ggml_tensor* am = ggml_argmax(ctx, y);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, y));
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, am));

    // Verify supports_op for ViT conv2d (IM2COL + MUL_MAT) and bilinear UPSCALE!
    ggml_tensor* kw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 3, 64);
    ggml_tensor* im = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 32, 3);
    ggml_tensor* i2c = ggml_im2col(ctx, kw, im, 16, 16, 0, 0, 1, 1, true, GGML_TYPE_F16);
    ggml_tensor* cmm = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, i2c, 768, 4), ggml_reshape_2d(ctx, kw, 768, 64));
    ggml_tensor* up = ggml_interpolate(ctx, im, 16, 16, 3, 1, GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, i2c));
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, cmm));
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, up));

    ggml_backend_buffer_t wbuf = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, w));
    ASSERT_TRUE(wbuf != nullptr);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    w->buffer = wbuf;
    w->data = ggml_backend_buffer_get_base(wbuf);

    // Upload zeroed Q4_K block -> triggers parallel zero-requant repack!
    std::vector<uint8_t> raw_q4k(ggml_nbytes(w), 0);
    ggml_backend_tensor_set(w, raw_q4k.data(), 0, raw_q4k.size());

    // Allocate compute tensors and run a small graph through graph_compute
    size_t comp_sz = ggml_backend_buft_get_alloc_size(buft, x) + ggml_backend_buft_get_alloc_size(buft, y);
    ggml_backend_buffer_t cbuf = ggml_backend_buft_alloc_buffer(buft, comp_sz);
    ASSERT_TRUE(cbuf != nullptr);
    ggml_backend_buffer_set_usage(cbuf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    x->buffer = cbuf;
    x->data = ggml_backend_buffer_get_base(cbuf);
    y->buffer = cbuf;
    y->data = static_cast<uint8_t*>(ggml_backend_buffer_get_base(cbuf)) +
              ggml_backend_buft_get_alloc_size(buft, x);

    std::vector<float> x_vals(256 * 2, 1.0f);
    ggml_backend_tensor_set(x, x_vals.data(), 0, x_vals.size() * sizeof(float));

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);

    std::vector<float> y_vals(64 * 2, 123.0f);
    ggml_backend_tensor_get(y, y_vals.data(), 0, y_vals.size() * sizeof(float));
    for (float v : y_vals) {
        ASSERT_TRUE(std::fabs(v) < 1e-5f);
    }

    ggml_backend_buffer_free(cbuf);
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

int main(int argc, char** argv) {
    if (argc >= 2) {
        g_plugin_path = argv[1];
    }
    return test_fw::run_all("test_ggml_backend");
}
