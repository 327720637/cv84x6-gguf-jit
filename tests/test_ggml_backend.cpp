#include "cv84x6/ggml_graph_plan.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_ops.hpp"
#include "backend/loop/weight_key.hpp"
#include "backend/weight_pack_cache.hpp"
#include "backend/weight_tags.hpp"
#include "../src/sampling_prefix.hpp"
#include "../src/backend/multi/pp_policy.hpp"
#define CV84X6_PP_C2C_CACHE_ONLY
#include "../src/backend/multi/pp_internal.hpp"
#undef CV84X6_PP_C2C_CACHE_ONLY
#include "test_framework.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <unistd.h>

using namespace cv84x6;

static std::string g_plugin_path;

namespace {

// Reuse the real attention and state writers below. Each variation builds a
// complete residual, FFN, output norm and head, so a suffix match also fails.
struct SelectionTail {
    ggml_context* ctx;
    ggml_cgraph* prefix;
    ggml_tensor* residual;
    ggml_tensor* wo;

    ggml_tensor* ids(int64_t n) const { return ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n); }

    ggml_cgraph* build(ggml_tensor* pre, ggml_tensor* residual_ids,
                       ggml_tensor* projected_ids, ggml_tensor* norm_ids) const {
        const int64_t h = residual->ne[0];
        auto linear = [&](ggml_tensor* x) {
            return ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, h, h), x);
        };
        auto norm = [&](ggml_tensor* x) {
            return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, h));
        };
        auto* attn = ggml_mul_mat(ctx, wo, pre);
        if (projected_ids) attn = ggml_get_rows(ctx, attn, projected_ids);
        auto* skip = residual_ids ? ggml_get_rows(ctx, residual, residual_ids) : residual;
        auto* sum = attn->ne[1] < skip->ne[1] ? ggml_add(ctx, skip, attn) : ggml_add(ctx, attn, skip);
        auto* x = norm(sum);
        x = norm(ggml_add(ctx, linear(ggml_swiglu_split(ctx, linear(x), linear(x))), sum));
        if (norm_ids) x = ggml_get_rows(ctx, x, norm_ids);
        auto* graph = ggml_graph_dup(ctx, prefix, false);
        ggml_build_forward_expand(graph, linear(x));
        return graph;
    }

    bool matches(ggml_tensor* pre, ggml_tensor* residual_ids = nullptr,
                 ggml_tensor* projected_ids = nullptr, ggml_tensor* norm_ids = nullptr) const {
        auto* graph = build(pre, residual_ids, projected_ids, norm_ids);
        MatchedLlmGraph plan;
        if (!match_transformer_llm_graph(graph, plan)) return false;
        ASSERT_TRUE(plan.has_lm_head && plan.logits_tensor);
        ASSERT_EQ(plan.M, static_cast<uint32_t>(residual->ne[1]));
        ASSERT_EQ(plan.n_outputs, static_cast<uint32_t>(plan.logits_tensor->ne[1]));
        ASSERT_EQ(plan.inp_out_ids, norm_ids ? norm_ids : residual_ids);
        ASSERT_EQ(plan.crop_before_last_ffn, residual_ids != nullptr);
        return true;
    }

    void check(ggml_tensor* gated, bool allow_before) const {
        const int64_t m = residual->ne[1];
        auto* pair = ids(2);
        auto* full = ids(m);
        auto* backing = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 2);
        auto* strided = ggml_transpose(ctx, ggml_view_2d(ctx, backing, 1, 2, backing->nb[1], 0));
        auto crop = [&](ggml_tensor* index) { return ggml_get_rows(ctx, gated, index); };

        ASSERT_TRUE(matches(gated, pair, pair));                // after projection
        ASSERT_TRUE(matches(gated, nullptr, nullptr, pair));    // after output norm only
        ASSERT_EQ(matches(crop(pair), pair), allow_before);
        ASSERT_TRUE(!matches(crop(ids(2)), pair));              // different index tensors
        ASSERT_TRUE(!matches(crop(full)));                      // full length can still reorder
        ASSERT_TRUE(!matches(crop(ids(1))));                    // broadcast ADD
        ASSERT_TRUE(!matches(crop(strided), strided));
        ASSERT_TRUE(!matches(crop(pair), pair, nullptr, ids(2)));
        ASSERT_TRUE(!matches(crop(full), pair, pair));
        ASSERT_TRUE(!matches(gated, full));
        ASSERT_TRUE(!matches(gated, pair, ids(2)));
        ASSERT_TRUE(!matches(gated, strided, strided));
        ASSERT_TRUE(!matches(gated, nullptr, nullptr, strided));
        ASSERT_TRUE(!matches(gated, pair, pair, ids(1)));
        auto* computed = ggml_dup(ctx, pair); // unavailable before the prefix runs
        ASSERT_TRUE(!matches(gated, computed, computed));
    }
};

} // namespace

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
        bool native_bf16 = false;
        bool native_half = false;
        bool empty_crop = false;
        int tokens = 4;
        bool mid_crop = false;
        bool qk_norm_post_rope = false;
    };
    const Case cases[] = {
        {"Llama-3.2-3B", GGML_ROPE_TYPE_NORMAL, true,  false, false, false, 24, 8, 128, 128},
        {"Qwen2.5-3B",   GGML_ROPE_TYPE_NEOX,   false, true,  false, false, 16, 2, 128, 128},
        {"Qwen3-0.6B",   GGML_ROPE_TYPE_NEOX,   false, false, true,  false, 16, 8, 128, 128},
        {"PostRoPE-QKN", GGML_ROPE_TYPE_NEOX,   false, false, true,  false, 16, 8, 128, 128, false, false, false, 4, false, true},
        {"Qwen3.5-FA",   GGML_ROPE_TYPE_IMROPE, false, false, true,  true,  16, 4, 256, 64},
        {"No-output",    GGML_ROPE_TYPE_IMROPE, false, false, true,  true,  16, 4, 256, 64, false, false, true},
        {"Paired rows",  GGML_ROPE_TYPE_NEOX,   false, false, true,  true,   4, 4, 128, 64, false, false, false, 8},
        {"Middle crop",  GGML_ROPE_TYPE_NEOX,   false, false, true,  true,   4, 4, 128, 64, false, false, false, 8, true},
        {"BF16-encoder", GGML_ROPE_TYPE_NEOX,   false, false, true,  false, 16, 8, 128, 128, true},
        {"FP16-encoder", GGML_ROPE_TYPE_NEOX,   false, false, true,  false, 16, 8, 128, 128, false, true},
    };

    for (const auto& tc : cases) {
        const int hidden = 1024;
        const int ffn = 2048;
        const int vocab = 1024;
        const int M = tc.tokens;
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

            const auto weight = tc.native_half ? GGML_TYPE_F16 :
                                (tc.native_bf16 ? GGML_TYPE_BF16 : GGML_TYPE_Q4_K);
            ggml_tensor* wq = ggml_new_tensor_2d(ctx, weight, hidden, q_proj_dim);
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

            if (tc.has_qk_norm && !tc.qk_norm_post_rope) {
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

            if (tc.has_qk_norm && tc.qk_norm_post_rope) {
                Q = ggml_mul(ctx, ggml_rms_norm(ctx, Q, 1e-6f),
                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.head_dim));
                K = ggml_mul(ctx, ggml_rms_norm(ctx, K, 1e-6f),
                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.head_dim));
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
                if (il == n_layers - 1 && !tc.empty_crop && !tc.mid_crop) {
                    SelectionTail tail{ctx, gf, inpSA, wo};
                    auto* ids = tail.ids(2);
                    auto* raw = ggml_get_rows(ctx, cur, ids);
                    auto legacy = [&](ggml_tensor* index) {
                        return ggml_mul(ctx, raw, ggml_sigmoid(ctx, ggml_get_rows(ctx, gate, index)));
                    };
                    ASSERT_TRUE(tail.matches(legacy(ids), ids));
                    ASSERT_TRUE(!tail.matches(legacy(tail.ids(2)), ids));
                    ASSERT_TRUE(!tail.matches(legacy(tail.ids(1)), ids));
                    ASSERT_TRUE(!tail.matches(raw, ids)); // selection without a gate

                    auto* heads = ggml_reshape_3d(ctx, fa, tc.head_dim, tc.n_heads, M);
                    auto* gated = ggml_mul(ctx, heads, ggml_sigmoid(ctx, gate->src[0]));
                    auto* flat = ggml_reshape_2d(ctx, gated, q_dim, M);
                    tail.check(flat, true);
                    // Selecting the Q half as the gate keeps all extents unchanged.
                    auto* gate_view = gate->src[0];
                    const size_t offset = gate_view->view_offs;
                    gate_view->view_offs = 0;
                    ASSERT_TRUE(!tail.matches(ggml_get_rows(ctx, flat, ids), ids));
                    ASSERT_TRUE(!tail.matches(legacy(ids), ids));
                    gate_view->view_offs = offset;
                }
                cur = ggml_mul(ctx, cur, ggml_sigmoid(ctx, gate));
            }
            if (tc.mid_crop && il == 0) cur = ggml_get_rows(ctx, cur, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M));
            cur = ggml_mul_mat(ctx, wo, cur);

            if (il == n_layers - 1 && !tc.empty_crop && !tc.mid_crop) {
                cur = ggml_get_rows(ctx, cur, out_ids);
                inpSA = ggml_get_rows(ctx, inpSA, out_ids);
            }
            ggml_tensor* ffn_inp = ggml_add(ctx, cur, inpSA);
            ggml_tensor* fn_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
            cur = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-6f), fn_w);

            ggml_tensor* w_up = ggml_new_tensor_2d(ctx, weight, hidden, ffn);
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
        ggml_build_forward_expand(gf, out_norm);
        if (tc.mid_crop) {
            MatchedLlmGraph partial;
            ASSERT_TRUE(!match_transformer_llm_graph(gf, partial));
            ggml_free(ctx);
            continue;
        }
        if (tc.empty_crop) {
            auto* empty = ggml_graph_dup(ctx, gf, false);
            auto* ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 0);
            auto* rows = ggml_get_rows(ctx, out_norm, ids);
            auto* w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, vocab);
            auto* scores = ggml_mul_mat(ctx, w, rows);
            ggml_build_forward_expand(empty, ggml_argmax(ctx, ggml_pad(ctx, scores, 0, 1, 0, 0)));
            MatchedLlmGraph zero;
            ASSERT_TRUE(match_transformer_llm_graph(empty, zero));
            ASSERT_TRUE(zero.has_lm_head);
            ASSERT_EQ(zero.n_outputs, 0u);
            ASSERT_EQ(zero.inp_out_ids, ids);
            ASSERT_EQ(zero.M, static_cast<uint32_t>(M));
            ASSERT_EQ(ggml_graph_node(empty, zero.last_node_idx), scores);
            ggml_free(ctx);
            continue;
        }
        {
            MatchedLlmGraph emb;
            ASSERT_TRUE(match_transformer_llm_graph(gf, emb));
            ASSERT_EQ(emb.layers.size(), static_cast<size_t>(n_layers));
            ASSERT_EQ(emb.h_nextn_tensor, out_norm);
            ASSERT_TRUE(emb.has_output_norm && !emb.has_lm_head);
            const int end = ggml_graph_n_nodes(gf) - 1;
            auto* pool = ggml_graph_dup(ctx, gf, false);
            auto* rows = ggml_get_rows(ctx, out_norm, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1));
            ggml_build_forward_expand(pool, rows);
            MatchedLlmGraph pooled;
            ASSERT_TRUE(match_transformer_llm_graph(pool, pooled));
            ASSERT_EQ(pooled.last_node_idx, end);
            ASSERT_EQ(pooled.h_nextn_tensor, out_norm);
            auto* cls = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hidden, 2);
            ggml_build_forward_expand(pool, ggml_soft_max(ctx, ggml_mul_mat(ctx, cls, rows)));
            MatchedLlmGraph rank;
            ASSERT_TRUE(match_transformer_llm_graph(pool, rank));
            ASSERT_EQ(rank.last_node_idx, end);
            ASSERT_TRUE(rank.has_output_norm && !rank.has_lm_head);
        }
        ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, vocab), out_norm);
        ggml_build_forward_expand(gf, logits);

        MatchedLlmGraph matched;
        if (tc.native_half) {
            // Only pooling models use two-term binary16 projections.
            ASSERT_TRUE(!match_transformer_llm_graph(gf, matched));
            ggml_free(ctx);
            continue;
        }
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
        ASSERT_EQ(matched.layers[0].qk_norm_post_rope, tc.qk_norm_post_rope);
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
    // IQ4_NL with a non-256 K is packed as W8, plus 4 bytes per group.
    auto* narrow = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ4_NL, 128, 1024);
    ASSERT_TRUE(ggml_backend_buft_get_alloc_size(buft, narrow) >= 1024u * (128u + 16u));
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

    // Also verify 3D expert tensor repacking & MUL_MAT_ID / MoE ops support!
    {
        std::vector<uint8_t> ctx2_mem(8 * 1024 * 1024, 0);
        ggml_init_params p2{ctx2_mem.size(), ctx2_mem.data(), true};
        ggml_context* ctx2 = ggml_init(p2);
        ASSERT_TRUE(ctx2 != nullptr);

        // 4 experts, K=256, N=64 (Q8_0 for clean exact check), M=2, top_k=2
        ggml_tensor* exps = ggml_new_tensor_3d(ctx2, GGML_TYPE_Q8_0, 256, 64, 4);
        ggml_tensor* x2 = ggml_new_tensor_3d(ctx2, GGML_TYPE_F32, 256, 1, 2);
        ggml_tensor* ids = ggml_new_tensor_2d(ctx2, GGML_TYPE_I32, 2, 2);
        ggml_tensor* mmid = ggml_mul_mat_id(ctx2, exps, x2, ids);
        ggml_tensor* sm = ggml_soft_max(ctx2, x2);
        ggml_tensor* tk = ggml_top_k(ctx2, sm, 2);
        ggml_tensor* sr = ggml_sum_rows(ctx2, sm);
        ggml_tensor* cl = ggml_clamp(ctx2, sr, 1e-5f, 1e9f);
        ggml_tensor* dv = ggml_div(ctx2, sm, cl);
        ASSERT_TRUE(ggml_backend_dev_supports_op(dev, mmid));
        ASSERT_TRUE(ggml_backend_dev_supports_op(dev, sm));
        ASSERT_TRUE(ggml_backend_dev_supports_op(dev, tk));
        ASSERT_TRUE(ggml_backend_dev_supports_op(dev, sr));
        ASSERT_TRUE(ggml_backend_dev_supports_op(dev, cl));
        ASSERT_TRUE(ggml_backend_dev_supports_op(dev, dv));

        // Upload 3D Q8_0 experts where expert e has all weights = (e + 1)
        ggml_backend_buffer_t ebuf =
            ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, exps));
        ASSERT_TRUE(ebuf != nullptr);
        ggml_backend_buffer_set_usage(ebuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        exps->buffer = ebuf;
        exps->data = ggml_backend_buffer_get_base(ebuf);

        // Build raw Q8_0 data: each block (32 vals) is fp16 scale d + 32 int8 qs
        std::vector<uint8_t> raw_q8(ggml_nbytes(exps), 0);
        const size_t blk_sz = 34; // sizeof(block_q8_0) = 2 + 32
        const size_t blks_per_row = 256 / 32;
        for (size_t e = 0; e < 4; ++e) {
            for (size_t r = 0; r < 64; ++r) {
                for (size_t b = 0; b < blks_per_row; ++b) {
                    size_t off = ((e * 64 + r) * blks_per_row + b) * blk_sz;
                    uint16_t one_f16 = 0x3C00; // 1.0 in IEEE fp16
                    std::memcpy(raw_q8.data() + off, &one_f16, 2);
                    std::memset(raw_q8.data() + off + 2, static_cast<int8_t>(e + 1), 32);
                }
            }
        }
        // Deliver the tail first, twice, then overlap it from the head. The
        // verified expert values below require the whole upload to be present.
        const size_t half = raw_q8.size() / 2;
        for (int repeat = 0; repeat < 2; ++repeat) {
            ggml_backend_tensor_set(exps, raw_q8.data() + half, half, half);
        }
        ggml_backend_tensor_set(exps, raw_q8.data(), 0, half + blk_sz);

        size_t csz = ggml_backend_buft_get_alloc_size(buft, x2) +
                     ggml_backend_buft_get_alloc_size(buft, ids) +
                     ggml_backend_buft_get_alloc_size(buft, mmid);
        ggml_backend_buffer_t cbuf2 = ggml_backend_buft_alloc_buffer(buft, csz);
        ASSERT_TRUE(cbuf2 != nullptr);
        ggml_backend_buffer_set_usage(cbuf2, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        uint8_t* base = static_cast<uint8_t*>(ggml_backend_buffer_get_base(cbuf2));
        x2->buffer = cbuf2;
        x2->data = base;
        base += ggml_backend_buft_get_alloc_size(buft, x2);
        ids->buffer = cbuf2;
        ids->data = base;
        base += ggml_backend_buft_get_alloc_size(buft, ids);
        mmid->buffer = cbuf2;
        mmid->data = base;

        std::vector<float> x2_vals(256 * 2, 1.0f);
        for (size_t i = 0; i < 256; ++i) x2_vals[256 + i] = 2.0f;
        int32_t id_vals[4] = {0, 3, 2, 1}; // tok0: exp 0 & 3; tok1: exp 2 & 1
        ggml_backend_tensor_set(x2, x2_vals.data(), 0, x2_vals.size() * sizeof(float));
        ggml_backend_tensor_set(ids, id_vals, 0, sizeof(id_vals));

        ggml_cgraph* gf2 = ggml_new_graph(ctx2);
        ggml_build_forward_expand(gf2, mmid);
        ASSERT_EQ(ggml_backend_graph_compute(backend, gf2), GGML_STATUS_SUCCESS);

        std::vector<float> out_vals(64 * 2 * 2, 0.0f);
        ggml_backend_tensor_get(mmid, out_vals.data(), 0, out_vals.size() * sizeof(float));
        // tok0 slot0 (exp0 -> w=1, x=1): 256.0; tok0 slot1 (exp3 -> w=4, x=1): 1024.0
        // tok1 slot0 (exp2 -> w=3, x=2): 1536.0; tok1 slot1 (exp1 -> w=2, x=2): 1024.0
        ASSERT_TRUE(std::fabs(out_vals[0] - 256.0f) < 1e-3f);
        ASSERT_TRUE(std::fabs(out_vals[64] - 1024.0f) < 1e-3f);
        ASSERT_TRUE(std::fabs(out_vals[128] - 1536.0f) < 1e-3f);
        ASSERT_TRUE(std::fabs(out_vals[192] - 1024.0f) < 1e-3f);

        ggml_backend_buffer_free(cbuf2);
        ggml_backend_buffer_free(ebuf);
        ggml_free(ctx2);
    }

    ggml_backend_free(backend);
}

static ggml_backend_t backend_with_stats() {
    auto dev = ggml_backend_dev_by_name("CV84X6");
    ASSERT_TRUE(dev);
    const char* old = std::getenv("CV84X6_GGML_STATS");
    const std::string saved = old ? old : "";
    setenv("CV84X6_GGML_STATS", "1", 1);
    auto backend = ggml_backend_dev_init(dev, nullptr);
    if (old) setenv("CV84X6_GGML_STATS", saved.c_str(), 1);
    else unsetenv("CV84X6_GGML_STATS");
    ASSERT_TRUE(backend);
    return backend;
}

static std::string collect_stats(ggml_backend_t backend) {
    // Only the destructor prints the final per-backend counters.
    int fds[2];
    ASSERT_EQ(pipe(fds), 0);
    const int saved_err = dup(STDERR_FILENO);
    ASSERT_TRUE(saved_err >= 0);
    ASSERT_EQ(dup2(fds[1], STDERR_FILENO), STDERR_FILENO);
    close(fds[1]);
    ggml_backend_free(backend);
    std::fflush(stderr);
    ASSERT_EQ(dup2(saved_err, STDERR_FILENO), STDERR_FILENO);
    close(saved_err);
    char log[4096]{};
    const auto count = read(fds[0], log, sizeof(log) - 1);
    close(fds[0]);
    ASSERT_TRUE(count > 0);
    return log;
}

TEST_CASE(stats_distinguish_graph_fallback_from_cpu_nodes) {
    auto backend = backend_with_stats();
    auto* ctx = ggml_init({1024 * 1024, nullptr, true});
    auto* src = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    auto* view = ggml_view_1d(ctx, src, 4, sizeof(float));
    auto* reshaped = ggml_reshape_2d(ctx, view, 2, 2);
    auto* output = ggml_scale(ctx, ggml_sqrt(ctx, reshaped), 2.0f);
    auto* graph = ggml_new_graph_custom(ctx, 16, false);
    // A dormant embedding branch must not read or count its invalid index.
    auto* inactive_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    auto* inactive = ggml_get_rows(ctx, reshaped, inactive_idx);
    ggml_build_forward_order(graph, inactive);
    ggml_build_forward_expand(graph, output);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ASSERT_TRUE(buffer);
    ggml_backend_buffer_clear(buffer, 0);
    const int32_t invalid = -1;
    ggml_backend_tensor_set(inactive_idx, &invalid, 0, sizeof(invalid));
    ASSERT_EQ(ggml_backend_graph_compute(backend, graph), GGML_STATUS_SUCCESS);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);

    const auto stats = collect_stats(backend);
    ASSERT_TRUE(stats.find("graphs=1 llm_fused=0 mtp_fused=0 vit_fused=0 fallback=1 ") != std::string::npos);
    ASSERT_TRUE(stats.find(" host_mock_matched=0 cpu_fallback_ops=2 ") != std::string::npos);
#ifdef CV84X6_ENABLE_BMLIB
    ASSERT_TRUE(stats.find(" mode=npu ") != std::string::npos);
#else
    ASSERT_TRUE(stats.find(" mode=host_mock ") != std::string::npos);
#endif
}

TEST_CASE(output_indices_precede_state_writes_and_follow_cache_inputs) {
    auto backend = backend_with_stats();
    auto* ctx = ggml_init({2 * 1024 * 1024, nullptr, true});
    auto* prefix = ggml_new_graph_custom(ctx, 256, false);
    constexpr int h = 256, d = 64, heads = h / d, m = 8, kv = 64;
    auto* state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h, m);
    auto* x = ggml_scale_inplace(ctx, state, 2.0f); // replaying the prefix doubles it again
    auto* norm = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, h));
    auto* positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, m);
    auto* indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, m);
    auto* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv, m);
    auto project = [&](int n) {
        return ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, h, n), norm);
    };
    auto rope = [&](ggml_tensor* a) {
        return ggml_rope_ext(ctx, a, positions, nullptr, d, GGML_ROPE_TYPE_NEOX, 0, 10000, 1, 0, 1, 32, 1);
    };
    auto cache = [&](ggml_tensor* a) {
        auto* b = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, h, kv, 1);
        ggml_build_forward_expand(prefix, ggml_set_rows(ctx, b, ggml_reshape_2d(ctx, a, h, m), indices));
        return ggml_permute(ctx, ggml_reshape_3d(ctx, b, d, heads, kv), 0, 2, 1, 3);
    };
    auto* qg = project(2 * h);
    auto* q = ggml_view_3d(ctx, qg, d, heads, m, 2 * d * sizeof(float), qg->nb[1], 0);
    auto* gate = ggml_view_3d(ctx, qg, d, heads, m, q->nb[1], q->nb[2], d * sizeof(float));
    auto* k = cache(rope(ggml_reshape_3d(ctx, project(h), d, heads, m)));
    auto* v = cache(project(h));
    auto* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, rope(q), 0, 2, 1, 3), k, v, mask, 0.125f, 0, 0);
    auto* gated = ggml_mul(ctx, ggml_reshape_3d(ctx, fa, d, heads, m), ggml_sigmoid(ctx, gate));
    auto* source = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    auto* ids = ggml_view_1d(ctx, source, 2, 0);
    auto* other = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    auto* selected = ggml_get_rows(ctx, ggml_reshape_2d(ctx, gated, h, m), ids);
    SelectionTail tail{ctx, prefix, x, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, h, h)};
    auto* graph = tail.build(selected, ids, nullptr, nullptr);
    MatchedLlmGraph plan;
    ASSERT_TRUE(match_transformer_llm_graph(graph, plan));
    ASSERT_EQ(plan.input_embd, x);

    // Compute-buffer projections intentionally lack repacked metadata.
    // A device executor must decline them without replaying the prefix.
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ASSERT_TRUE(buffer);
    ggml_backend_buffer_clear(buffer, 0);
    const int64_t slots[m] = {0, 1, 2, 3, 4, 5, 6, 7};
    ggml_backend_tensor_set(indices, slots, 0, sizeof(slots));
    auto run = [&](int32_t second, bool valid) {
        const int32_t rows[] = {3, second, 7, 1};
        const float one = 1.0f;
        const uint16_t marker = 0x3c00;
        ggml_backend_tensor_set(source, rows, 0, sizeof(rows));
        ggml_backend_tensor_set(state, &one, 0, sizeof(one));
        ggml_backend_tensor_set(k->view_src, &marker, 0, sizeof(marker));
        const auto status = ggml_backend_graph_compute(backend, graph);
        ASSERT_EQ(status, valid ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED);
        float after;
        uint16_t key;
        ggml_backend_tensor_get(state, &after, 0, sizeof(after));
        ggml_backend_tensor_get(k->view_src, &key, 0, sizeof(key));
        ASSERT_EQ(after, valid ? 2.0f : one);
        ASSERT_EQ(key, valid ? 0u : marker);
    };
    run(7, true);
    run(-1, false);
    run(m, false);
    run(3, true);
    ids->view_offs = sizeof(int32_t);
    ids->data = static_cast<char*>(source->data) + ids->view_offs;
    run(1, true); // new contiguous range
    ids->nb[0] *= 2;
    run(1, true); // strided, must rematch and decline
    ids->nb[0] /= 2;
    selected->src[1] = other;
    run(1, true); // only one branch changed its index source
    selected->src[1] = ids;
    run(-1, false); // return to the paired graph after the unfused runs
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    const auto stats = collect_stats(backend);
#ifdef CV84X6_ENABLE_BMLIB
    // A failed weight binding must not be cached as a usable device plan.
    ASSERT_TRUE(stats.find(" cgraph_hits=0 ") != std::string::npos);
#else
    ASSERT_TRUE(stats.find(" cgraph_hits=4 ") != std::string::npos);
#endif
}

TEST_CASE(isa_patch_keep_existing_tag) {
    // Emit a B=4 multi-stream GQA attention command buffer with distinct per-stream KV tags,
    // then patch KV_CACHE_K / KV_CACHE_V with kKeepExistingTag and verify every descriptor
    // kept its exact 5-bit tag while shifting its 40-bit byte offset!
    MultiCoreCmdBuffer cmd;
    GqaAttentionConfig gcfg;
    gcfg.M = 4;
    gcfg.kv_bucket = 64;
    gcfg.max_seq = 128;
    gcfg.n_heads = 8;
    gcfg.n_kv_heads = 4;
    gcfg.head_dim = 64;
    gcfg.n_streams = 4;
    gcfg.per_token_kv_write = true;
    gcfg.per_stream_kv_read = true;
    const uint8_t rtags[4] = {5, 6, 7, 8};
    const uint8_t wtags[4] = {22, 23, 24, 25};
    for (int s = 0; s < 4; ++s) {
        gcfg.kv_read_tags[s] = rtags[s];
        gcfg.kv_write_tags[s] = wtags[s];
    }
    uint32_t peak = emit_gqa_attention_4core(cmd, gcfg);
    ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
    cmd.finalize();

    const uint64_t k_delta = 0x10000;
    const uint64_t v_delta = 0x20000;
    const size_t nk = cmd.patch_addresses(PatchRole::KvCacheK, kKeepExistingTag, k_delta);
    const size_t nv = cmd.patch_addresses(PatchRole::KvCacheV, kKeepExistingTag, v_delta);
    ASSERT_TRUE(nk > 0);
    ASSERT_TRUE(nv > 0);

    bool seen_rtag = false;
    bool seen_wtag = false;
    for (const auto& slot : cmd.patch_table()) {
        if (slot.role == PatchRole::KvCacheK || slot.role == PatchRole::KvCacheV) {
            const uint64_t delta = (slot.role == PatchRole::KvCacheK) ? k_delta : v_delta;
            const uint64_t patched = cmd.read_patched_addr(slot);
            const uint8_t orig_tag = extract_tag(slot.base_addr45);
            const uint64_t orig_off = extract_offset(slot.base_addr45);
            ASSERT_EQ(extract_tag(patched), orig_tag);
            ASSERT_EQ(extract_offset(patched), orig_off + delta);
            for (uint8_t t : rtags) {
                if (orig_tag == t) seen_rtag = true;
            }
            for (uint8_t t : wtags) {
                if (orig_tag == t) seen_wtag = true;
            }
        }
    }
    ASSERT_TRUE(seen_rtag);
    ASSERT_TRUE(seen_wtag);
}

TEST_CASE(match_multi_stream_fa_and_unified_kv_rows) {
    // Test A: kv_unified=false, n_streams=4, n_tps=1 (B=4 decode) and n_tps=16 (perplexity 4x16)
    for (int n_tps : {1, 16}) {
        const int n_streams = 4;
        const int M = n_streams * n_tps;
        const int hidden = 512, ffn = 1024, vocab = 512;
        const int n_heads = 8, n_kv_heads = 4, head_dim = 64, kv_size = 128;
        const int q_dim = n_heads * head_dim, kv_dim = n_kv_heads * head_dim;

        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ASSERT_TRUE(ctx != nullptr);

        ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, M);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* kq_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv_size, n_tps, 1, n_streams);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_tensor* inpSA = inp;
        ggml_tensor* cur = ggml_mul(ctx, ggml_rms_norm(ctx, inp, 1e-6f),
                                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
        ggml_tensor* Q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, q_dim), cur),
                                         head_dim, n_heads, M);
        ggml_tensor* K = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, kv_dim), cur),
                                         head_dim, n_kv_heads, M);
        ggml_tensor* V = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, kv_dim), cur),
                                         head_dim, n_kv_heads, M);
        Q = ggml_rope_ext(ctx, Q, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 500000.0f, 1, 0, 1, 32, 1);
        K = ggml_rope_ext(ctx, K, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 500000.0f, 1, 0, 1, 32, 1);

        ggml_tensor* k_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kv_dim, kv_size, n_streams);
        ggml_tensor* v_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kv_dim, kv_size, n_streams);
        ggml_tensor* k_flat_dst = ggml_view_2d(ctx, k_cache, kv_dim, kv_size * n_streams, k_cache->nb[1], 0);
        ggml_tensor* v_flat_dst = ggml_view_2d(ctx, v_cache, kv_dim, kv_size * n_streams, v_cache->nb[1], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_flat_dst, ggml_view_2d(ctx, K, kv_dim, M, K->nb[2], 0), k_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_flat_dst, ggml_view_2d(ctx, V, kv_dim, M, V->nb[2], 0), k_idxs));

        ggml_tensor* q_4d = ggml_reshape_4d(ctx, Q, head_dim, n_heads, n_tps, n_streams);
        ggml_tensor* k_v = ggml_view_4d(ctx, k_cache, head_dim, n_kv_heads, kv_size, n_streams,
                                        sizeof(uint16_t) * head_dim, k_cache->nb[1], k_cache->nb[2], 0);
        ggml_tensor* v_v = ggml_view_4d(ctx, v_cache, head_dim, n_kv_heads, kv_size, n_streams,
                                        sizeof(uint16_t) * head_dim, v_cache->nb[1], v_cache->nb[2], 0);
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q_4d, 0, 2, 1, 3),
                                              ggml_permute(ctx, k_v, 0, 2, 1, 3),
                                              ggml_permute(ctx, v_v, 0, 2, 1, 3),
                                              kq_mask, 1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f, 0.0f);
        cur = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, q_dim, hidden), ggml_reshape_2d(ctx, fa, q_dim, M));
        ggml_tensor* ffn_inp = ggml_add(ctx, cur, inpSA);
        cur = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
        cur = ggml_swiglu_split(ctx,
                                ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, ffn), cur),
                                ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, ffn), cur));
        ggml_tensor* inpL = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, ffn, hidden), cur), ffn_inp);
        ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, vocab),
                                           ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden)));
        ggml_build_forward_expand(gf, logits);

        MatchedLlmGraph matched;
        ASSERT_TRUE(match_transformer_llm_graph(gf, matched));
        ASSERT_EQ(matched.layers.size(), 1u);
        ASSERT_EQ(matched.M, static_cast<uint32_t>(M));
        ASSERT_EQ(matched.layers[0].fa_n_streams, static_cast<uint32_t>(n_streams));
        ASSERT_EQ(matched.layers[0].fa_n_tps, static_cast<uint32_t>(n_tps));
        ASSERT_TRUE(matched.layers[0].k_cache_view != nullptr);
        ASSERT_TRUE(matched.layers[0].kv_rows == nullptr);
        ggml_free(ctx);
    }

    // Test B: kv_unified=true with ggml_flash_attn_ext_rows (src[5] = kv_rows)
    {
        const int M = 6, hidden = 512, ffn = 1024, vocab = 512;
        const int n_heads = 8, n_kv_heads = 4, head_dim = 64, kv_size = 256, n_kv_active = 32;
        const int q_dim = n_heads * head_dim, kv_dim = n_kv_heads * head_dim;

        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ASSERT_TRUE(ctx != nullptr);

        ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, M);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* kq_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_active, M, 1, 1);
        ggml_tensor* kv_rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_active, 1);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_tensor* inpSA = inp;
        ggml_tensor* cur = ggml_mul(ctx, ggml_rms_norm(ctx, inp, 1e-6f),
                                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
        ggml_tensor* Q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, q_dim), cur),
                                         head_dim, n_heads, M);
        ggml_tensor* K = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, kv_dim), cur),
                                         head_dim, n_kv_heads, M);
        ggml_tensor* V = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, kv_dim), cur),
                                         head_dim, n_kv_heads, M);
        Q = ggml_rope_ext(ctx, Q, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 500000.0f, 1, 0, 1, 32, 1);
        K = ggml_rope_ext(ctx, K, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 500000.0f, 1, 0, 1, 32, 1);

        ggml_tensor* k_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kv_dim, kv_size, 1);
        ggml_tensor* v_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kv_dim, kv_size, 1);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, ggml_view_2d(ctx, K, kv_dim, M, K->nb[2], 0), k_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, ggml_view_2d(ctx, V, kv_dim, M, V->nb[2], 0), k_idxs));

        ggml_tensor* k_v = ggml_view_4d(ctx, k_cache, head_dim, n_kv_heads, kv_size, 1,
                                        sizeof(uint16_t) * head_dim, k_cache->nb[1], k_cache->nb[2], 0);
        ggml_tensor* v_v = ggml_view_4d(ctx, v_cache, head_dim, n_kv_heads, kv_size, 1,
                                        sizeof(uint16_t) * head_dim, v_cache->nb[1], v_cache->nb[2], 0);
        ggml_tensor* fa = ggml_flash_attn_ext_rows(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3),
                                                   ggml_permute(ctx, k_v, 0, 2, 1, 3),
                                                   ggml_permute(ctx, v_v, 0, 2, 1, 3),
                                                   kq_mask, kv_rows,
                                                   1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f, 0.0f);
        cur = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, q_dim, hidden), ggml_reshape_2d(ctx, fa, q_dim, M));
        ggml_tensor* ffn_inp = ggml_add(ctx, cur, inpSA);
        cur = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
        cur = ggml_swiglu_split(ctx,
                                ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, ffn), cur),
                                ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, ffn), cur));
        ggml_tensor* inpL = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, ffn, hidden), cur), ffn_inp);
        ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, vocab),
                                           ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden)));
        ggml_build_forward_expand(gf, logits);

        MatchedLlmGraph matched;
        ASSERT_TRUE(match_transformer_llm_graph(gf, matched));
        ASSERT_EQ(matched.layers.size(), 1u);
        ASSERT_EQ(matched.layers[0].fa_n_streams, 1u);
        ASSERT_EQ(matched.layers[0].fa_n_tps, static_cast<uint32_t>(M));
        ASSERT_EQ(matched.layers[0].kv_rows, kv_rows);
        ggml_free(ctx);
    }
}

TEST_CASE(match_multi_slot_gdn_and_rs_lifecycle) {
    // Test GDN layer with n_seqs=4, n_seq_tokens=1, rs_head=2, rs_zero (FILL), s_copy (GET_ROWS+CPY)
    struct Case { bool in_place; int n_seqs; int head_dim; };
    for (auto [in_place, n_seqs, head_dim] : {Case{false, 4, 128}, Case{true, 4, 128},
                                             Case{true, 1, 128}, Case{true, 1, 256}}) {
        const int hidden = 512, ffn = 1024, vocab = 512;
        const int n_k_heads = 4, n_v_heads = 8;
        const int qkv_dim = n_k_heads * head_dim * 2 + n_v_heads * head_dim;
        const int v_dim = n_v_heads * head_dim;
        const int conv_k = 4;
        const int n_seq_tokens = n_seqs == 1 ? 8 : 1, M = n_seqs * n_seq_tokens;
        const int n_rows = 8;
        const int rs_head = 2;

        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ASSERT_TRUE(ctx != nullptr);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, M);
        ggml_tensor* cur = ggml_mul(ctx, ggml_rms_norm(ctx, inp, 1e-6f),
                                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));

        ggml_tensor* qkv = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, qkv_dim), cur);
        ggml_tensor* z = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, v_dim), cur);
        ggml_tensor* alpha = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hidden, n_v_heads), cur);
        ggml_tensor* beta_lin = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hidden, n_v_heads), cur);

        // Recurrent caches [slot_elems, n_rows]
        ggml_tensor* r_l = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, qkv_dim * (conv_k - 1), n_rows);
        ggml_tensor* s_l = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_dim * head_dim * n_v_heads, n_rows);

        ggml_tensor* s_copy_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        if (!in_place) {
            // rs_zero = 1 slot at row 5
            ggml_tensor* z_view = ggml_view_2d(ctx, r_l, r_l->ne[0], 1, r_l->nb[1], 5 * r_l->nb[1]);
            ggml_build_forward_expand(gf, ggml_fill_inplace(ctx, z_view, 0.0f));
            ggml_tensor* sz_view = ggml_view_2d(ctx, s_l, s_l->ne[0], 1, s_l->nb[1], 5 * s_l->nb[1]);
            ggml_build_forward_expand(gf, ggml_fill_inplace(ctx, sz_view, 0.0f));
            // rs_s_copy: get_rows(r_l, s_copy_ids) -> cpy into r_l[rs_head..rs_head+n_seqs]
            ggml_tensor* gathered_r = ggml_get_rows(ctx, r_l, s_copy_ids);
            ggml_tensor* dst_r = ggml_view_2d(ctx, r_l, r_l->ne[0], n_seqs, r_l->nb[1], rs_head * r_l->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, gathered_r, dst_r));
            ggml_tensor* gathered_s = ggml_get_rows(ctx, s_l, s_copy_ids);
            ggml_tensor* dst_s = ggml_view_2d(ctx, s_l, s_l->ne[0], n_seqs, s_l->nb[1], rs_head * s_l->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, gathered_s, dst_s));
        }

        // Read conv state slice [conv_k-1, qkv_dim, n_seqs] at rs_head (matches llama.cpp build_conv_state)
        ggml_tensor* conv_state = ggml_view_3d(ctx, r_l, conv_k - 1, qkv_dim, n_seqs,
                                               sizeof(float) * (conv_k - 1), r_l->nb[1], rs_head * r_l->nb[1]);
        ggml_tensor* qkv_3d = ggml_permute(ctx, ggml_reshape_3d(ctx, qkv, qkv_dim, n_seq_tokens, n_seqs), 1, 0, 2, 3);
        ggml_tensor* conv_in = ggml_concat(ctx, conv_state, ggml_cont(ctx, qkv_3d), 0);
        ggml_tensor* new_conv = ggml_view_3d(ctx, conv_in, conv_k - 1, qkv_dim, n_seqs,
                                             conv_in->nb[1], conv_in->nb[2], sizeof(float) * n_seq_tokens);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, new_conv, conv_state));

        ggml_tensor* conv_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, conv_k, qkv_dim);
        ggml_tensor* conv_out = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, conv_w));

        ggml_tensor* q_s = ggml_l2_norm(ctx, ggml_view_4d(ctx, conv_out, head_dim, n_k_heads, n_seq_tokens, n_seqs,
                                                          sizeof(float) * head_dim, conv_out->nb[1], conv_out->nb[2], 0), 1e-6f);
        ggml_tensor* k_s = ggml_l2_norm(ctx, ggml_view_4d(ctx, conv_out, head_dim, n_k_heads, n_seq_tokens, n_seqs,
                                                          sizeof(float) * head_dim, conv_out->nb[1], conv_out->nb[2],
                                                          sizeof(float) * n_k_heads * head_dim), 1e-6f);
        ggml_tensor* v_s = ggml_view_4d(ctx, conv_out, head_dim, n_v_heads, n_seq_tokens, n_seqs,
                                        sizeof(float) * head_dim, conv_out->nb[1], conv_out->nb[2],
                                        sizeof(float) * 2 * n_k_heads * head_dim);
        ggml_tensor* dt_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_v_heads);
        ggml_tensor* ssm_a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_v_heads);
        ggml_tensor* g = ggml_reshape_4d(ctx, ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt_b)), ssm_a),
                                         1, n_v_heads, n_seq_tokens, n_seqs);
        ggml_tensor* beta = ggml_reshape_4d(ctx, ggml_sigmoid(ctx, beta_lin), 1, n_v_heads, n_seq_tokens, n_seqs);
        ggml_tensor* s_state = ggml_view_4d(ctx, s_l, head_dim, head_dim, n_v_heads, n_seqs,
                                            sizeof(float) * head_dim, sizeof(float) * head_dim * head_dim,
                                            s_l->nb[1], rs_head * s_l->nb[1]);

        ggml_tensor* gdn_out = ggml_gated_delta_net_ext(ctx, q_s, k_s, v_s, g, beta, s_state,
                                                        nullptr, nullptr, nullptr, nullptr, false);
        ggml_tensor* attn = ggml_view_4d(ctx, gdn_out, head_dim, n_v_heads, n_seq_tokens, n_seqs,
                                         sizeof(float) * head_dim, sizeof(float) * v_dim, sizeof(float) * v_dim * n_seq_tokens, 0);
        ggml_tensor* new_s = ggml_view_4d(ctx, gdn_out, head_dim, head_dim, n_v_heads, n_seqs,
                                          sizeof(float) * head_dim, sizeof(float) * head_dim * head_dim,
                                          sizeof(float) * head_dim * head_dim * n_v_heads,
                                          sizeof(float) * v_dim * M);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, new_s, s_state));

        ggml_tensor* norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim);
        auto* norm = ggml_mul(ctx, ggml_rms_norm(ctx, attn, 1e-6f), norm_w);
        auto* act = ggml_silu(ctx, ggml_reshape_4d(ctx, z, head_dim, n_v_heads, n_seq_tokens, n_seqs));
        auto* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, v_dim, hidden);
        auto* gated = ggml_reshape_2d(ctx, ggml_mul(ctx, norm, act), v_dim, M);
        if (n_seq_tokens == n_v_heads && head_dim == 128) {
            SelectionTail tail{ctx, gf, inp, wo};
            tail.check(gated, false);
            // Equal extents make head/token transposes invisible to a shape-only check.
            auto* swapped = ggml_view_4d(ctx, norm, head_dim, n_v_heads, n_seq_tokens, n_seqs,
                                         norm->nb[2], norm->nb[1], norm->nb[3], 0);
            auto* offset = ggml_view_4d(ctx, norm, head_dim, n_v_heads, 1, n_seqs,
                                        norm->nb[1], norm->nb[2], norm->nb[3], norm->nb[2]);
            for (auto* invalid : {swapped, ggml_permute(ctx, norm, 0, 2, 1, 3), offset}) {
                ASSERT_TRUE(!tail.matches(ggml_reshape_2d(ctx, ggml_mul(ctx, act, invalid), v_dim, M)));
            }
            for (auto* proj : {alpha, beta_lin}) {
                auto* quant = proj->src[0];
                proj->src[0] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_v_heads);
                ASSERT_TRUE(!tail.matches(gated));
                proj->src[0] = quant;
                const size_t stride = quant->nb[1];
                quant->nb[1] *= 2;
                ASSERT_TRUE(!tail.matches(gated));
                quant->nb[1] = stride;
            }
        }
        ggml_tensor* ssm_o = ggml_mul_mat(ctx, wo, gated);

        ggml_tensor* ffn_inp = ggml_add(ctx, ssm_o, inp);
        cur = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
        cur = ggml_swiglu_split(ctx,
                                ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, ffn), cur),
                                ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, ffn), cur));
        ggml_tensor* inpL = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, ffn, hidden), cur), ffn_inp);
        ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, vocab),
                                           ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden)));
        ggml_build_forward_expand(gf, logits);

        MatchedLlmGraph matched;
        if (head_dim == 256) {
            ASSERT_TRUE(!match_transformer_llm_graph(gf, matched));
            ggml_free(ctx);
            continue;
        }
        ASSERT_TRUE(match_transformer_llm_graph(gf, matched));
        ASSERT_EQ(matched.layers.size(), 1u);
        ASSERT_TRUE(matched.layers[0].is_gdn);
        ASSERT_EQ(matched.layers[0].gdn_n_seqs, static_cast<uint32_t>(n_seqs));
        ASSERT_EQ(matched.layers[0].gdn_n_seq_tokens, static_cast<uint32_t>(n_seq_tokens));
        ASSERT_EQ(matched.layers[0].gdn_rs_head, static_cast<uint32_t>(rs_head));
        ASSERT_EQ(matched.layers[0].gdn_rs_in_place, in_place);
        if (!in_place) {
            ASSERT_EQ(matched.layers[0].gdn_rs_zero, 5);
            ASSERT_EQ(matched.layers[0].gdn_s_copy, s_copy_ids);
        } else {
            ASSERT_EQ(matched.layers[0].gdn_rs_zero, -1);
            ASSERT_TRUE(matched.layers[0].gdn_s_copy == nullptr);
        }
        ggml_free(ctx);
    }
}

TEST_CASE(dequant_raw_to_bf16_and_rope_freq_table_exact) {
    // 1. Verify dequantize_raw_to_bf16 matches f32_to_bf16(dequantize_raw_to_f32 * scale) across ALL types!
    const size_t N = 256;
    std::vector<float> src_f32(N);
    for (size_t i = 0; i < N; ++i) {
        src_f32[i] = std::sin(static_cast<float>(i) * 0.13f) * 3.5f;
    }
    const float scales[] = {1.0f, 0.25f, 16.0f};
    for (float sc : scales) {
        // F32
        std::vector<uint16_t> out(N);
        dequantize_raw_to_bf16(reinterpret_cast<const uint8_t*>(src_f32.data()), N, GgmlType::F32, out.data(), sc);
        for (size_t i = 0; i < N; ++i) {
            ASSERT_EQ(out[i], f32_to_bf16(src_f32[i] * sc));
        }
        // F16
        std::vector<uint16_t> f16_in(N);
        for (size_t i = 0; i < N; ++i) f16_in[i] = f32_to_f16(src_f32[i]);
        dequantize_raw_to_bf16(reinterpret_cast<const uint8_t*>(f16_in.data()), N, GgmlType::F16, out.data(), sc);
        for (size_t i = 0; i < N; ++i) {
            ASSERT_EQ(out[i], f32_to_bf16(f16_to_f32(f16_in[i]) * sc));
        }
        // BF16
        std::vector<uint16_t> bf16_in(N);
        for (size_t i = 0; i < N; ++i) bf16_in[i] = f32_to_bf16(src_f32[i]);
        dequantize_raw_to_bf16(reinterpret_cast<const uint8_t*>(bf16_in.data()), N, GgmlType::BF16, out.data(), sc);
        for (size_t i = 0; i < N; ++i) {
            ASSERT_EQ(out[i], f32_to_bf16(bf16_to_f32(bf16_in[i]) * sc));
        }
        // Quantized blocks: Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K (non-trivial synthetic bytes)
        const GgmlType qtypes[] = {
            GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_1,
            GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K
        };
        for (GgmlType qt : qtypes) {
            size_t be = 0, bb = 0;
            ggml_type_block_info(qt, be, bb);
            std::vector<uint8_t> raw((N / be) * bb, 0);
            for (size_t b = 0; b < raw.size(); ++b) {
                raw[b] = static_cast<uint8_t>((b * 37u + 13u) & 0xFFu);
            }
            // Write valid finite FP16 scales in block headers so no NaN/Inf occurs
            uint16_t valid_d = f32_to_f16(0.125f);
            uint16_t valid_m = f32_to_f16(0.0625f);
            for (size_t blk = 0; blk < N / be; ++blk) {
                uint8_t* p = raw.data() + blk * bb;
                if (qt == GgmlType::Q6_K) {
                    std::memcpy(p + bb - 2, &valid_d, 2);
                } else {
                    std::memcpy(p, &valid_d, 2);
                    if (qt == GgmlType::Q4_1 || qt == GgmlType::Q4_K || qt == GgmlType::Q5_K) {
                        std::memcpy(p + 2, &valid_m, 2);
                    }
                }
            }
            auto ref_f32 = dequantize_raw_to_f32(raw.data(), N, qt);
            dequantize_raw_to_bf16(raw.data(), N, qt, out.data(), sc);
            for (size_t i = 0; i < N; ++i) {
                ASSERT_EQ(out[i], f32_to_bf16(ref_f32[i] * sc));
            }
        }
    }

    // 2. Verify RopeFreqTable + compute_ggml_rope_cos_sin_fast is bit-exact with compute_ggml_rope_cos_sin!
    const int32_t modes[] = {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_VISION};
    std::vector<float> ff(64, 1.0f);
    for (int i = 0; i < 64; ++i) ff[i] = 1.0f + 0.05f * static_cast<float>(i);
    for (int32_t mode : modes) {
        RopeOpSpec spec;
        spec.n_dims = (mode == GGML_ROPE_TYPE_MROPE) ? 64 : 128;
        spec.mode = mode;
        spec.freq_base = 500000.0f;
        spec.freq_scale = 1.0f;
        spec.ext_factor = (mode == GGML_ROPE_TYPE_NEOX) ? 0.5f : 0.0f;
        spec.attn_factor = 1.0f;
        spec.n_ctx_orig = 8192;
        spec.sections[0] = 11; spec.sections[1] = 11; spec.sections[2] = 10; spec.sections[3] = 0;

        const uint32_t M = 8;
        const bool is_4d = (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_VISION);
        std::vector<int32_t> pos(is_4d ? (4u * M) : M);
        for (size_t i = 0; i < pos.size(); ++i) pos[i] = static_cast<int32_t>((i * 7u + 3u) % 512u);

        const float* ff_ptr = (mode == GGML_ROPE_TYPE_NORMAL) ? ff.data() : nullptr;
        RopeFreqTable tbl;
        build_rope_freq_table(spec, ff_ptr, 128u, tbl);
        ASSERT_TRUE(tbl.matches(spec, 128u, ff_ptr));

        std::vector<float> c_ref(M * 64, 0.0f), s_ref(M * 64, 0.0f);
        std::vector<float> c_fast(M * 64, 0.0f), s_fast(M * 64, 0.0f);
        compute_ggml_rope_cos_sin(spec, pos.data(), ff_ptr, M, 128u, c_ref.data(), s_ref.data());
        compute_ggml_rope_cos_sin_fast(tbl, pos.data(), M, c_fast.data(), s_fast.data());
        for (size_t i = 0; i < c_ref.size(); ++i) {
            ASSERT_TRUE(std::fabs(c_ref[i] - c_fast[i]) < 5e-5f);
            ASSERT_TRUE(std::fabs(s_ref[i] - s_fast[i]) < 5e-5f);
        }
    }
}

TEST_CASE(match_stochastic_sampling_chains_and_fallback) {
    // Build a 1-layer Transformer + fused GET_ROWS(Q4_K tok_embd) + full stochastic sampling chain:
    //   TopK(40) -> TopP(0.95) -> MinP(0.05) -> Temp(0.8) -> Dist(uniform)
    const int H = 1024, ffn = 2048, n_heads = 8, n_kv_heads = 2, D = 128, vocab = 4096, max_seq = 128;
    auto build_base_graph = [&](ggml_context* ctx, int M, ggml_tensor*& out_logits) {
        ggml_tensor* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, vocab);
        ggml_tensor* inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* cur = ggml_get_rows(ctx, tok_embd, inp_tokens);

        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* kq_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, max_seq, M);

        ggml_tensor* attn_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* ffn_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, n_heads * D);
        ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, n_kv_heads * D);
        ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, n_kv_heads * D);
        ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_heads * D, H);
        ggml_tensor* w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, ffn);
        ggml_tensor* w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, ffn);
        ggml_tensor* w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, ffn, H);
        ggml_tensor* k_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, max_seq, n_kv_heads);
        ggml_tensor* v_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, max_seq, n_kv_heads);

        ggml_tensor* inpSA = cur;
        ggml_tensor* norm = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), attn_norm_w);
        ggml_tensor* Q = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, norm), D, n_heads, M),
                                       inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor* K = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, norm), D, n_kv_heads, M),
                                       inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor* V = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wv, norm), D, n_kv_heads, M);
        ggml_tensor* k_set = ggml_set_rows(ctx, k_cache, ggml_permute(ctx, K, 0, 2, 1, 3), k_idxs);
        ggml_tensor* v_set = ggml_set_rows(ctx, v_cache, ggml_permute(ctx, V, 0, 2, 1, 3), k_idxs);
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3), k_cache, v_cache,
                                              kq_mask, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
        ggml_tensor* attn_out = ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, n_heads * D, M));
        ggml_tensor* res1 = ggml_add(ctx, attn_out, inpSA);
        ggml_tensor* fnorm = ggml_mul(ctx, ggml_rms_norm(ctx, res1, 1e-6f), ffn_norm_w);
        ggml_tensor* ffn_out = ggml_mul_mat(ctx, w_down, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, w_gate, fnorm), ggml_mul_mat(ctx, w_up, fnorm)));
        ggml_tensor* res2 = ggml_add(ctx, ffn_out, res1);
        ggml_tensor* out_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* out_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, vocab);
        out_logits = ggml_mul_mat(ctx, out_w, ggml_mul(ctx, ggml_rms_norm(ctx, res2, 1e-6f), out_norm_w));

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_build_forward_expand(gf, k_set);
        ggml_build_forward_expand(gf, v_set);
        ggml_build_forward_expand(gf, out_logits);
        return gf;
    };

    // Case A: Full 5-stage stochastic chain (TopK -> TopP -> MinP -> Temp -> Dist) + fused GET_ROWS!
    {
        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ggml_tensor* logits = nullptr;
        ggml_cgraph* gf = build_base_graph(ctx, 1, logits);

        // Mirror llama-sampler.cpp backend_apply graph construction
        ggml_tensor* lcur = ggml_reshape_1d(ctx, logits, vocab);
        // 1. TopK(40)
        ggml_tensor* tk = ggml_top_k(ctx, lcur, 40);
        ggml_tensor* cands = tk;
        lcur = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, lcur, 1, vocab), tk), 40);
        // 2. TopP(0.95)
        ggml_tensor* sidx = ggml_argsort(ctx, lcur, GGML_SORT_ORDER_DESC);
        ggml_tensor* slgt = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, lcur, 1, 40), sidx), 40);
        cands = ggml_get_rows(ctx, ggml_reshape_2d(ctx, cands, 1, 40), sidx);
        ggml_tensor* sfx = ggml_soft_max(ctx, slgt);
        ggml_tensor* cdf = ggml_cumsum(ctx, sfx);
        ggml_tensor* mask = ggml_step(ctx, ggml_scale_bias(ctx, cdf, -1.0f, 0.95f));
        ggml_tensor* idxf = ggml_clamp(ctx, ggml_sum(ctx, mask), 0.0f, 39.0f);
        ggml_tensor* ones = ggml_scale_bias(ctx, idxf, 0.0f, 1.0f);
        ggml_tensor* mask_inc = ggml_set_rows(ctx, ggml_reshape_2d(ctx, mask, 1, 40),
                                              ones, ggml_cast(ctx, idxf, GGML_TYPE_I32));
        lcur = ggml_add(ctx, slgt, ggml_log(ctx, ggml_reshape_1d(ctx, mask_inc, 40)));
        // 3. MinP(0.05)
        ggml_tensor* midx = ggml_argmax(ctx, lcur);
        ggml_tensor* mlgt = ggml_get_rows(ctx, ggml_reshape_2d(ctx, lcur, 1, 40), midx);
        ggml_tensor* mth = ggml_scale_bias(ctx, mlgt, 1.0f, std::log(0.05f));
        lcur = ggml_add(ctx, lcur, ggml_log(ctx, ggml_step(ctx, ggml_sub(ctx, lcur, mth))));
        // 4. Temp(0.8)
        lcur = ggml_scale(ctx, lcur, 1.0f / 0.8f);
        // 5. Dist
        ggml_tensor* uni = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_tensor* dprobs = ggml_soft_max(ctx, lcur);
        ggml_tensor* dcs = ggml_cumsum(ctx, dprobs);
        ggml_tensor* dmask = ggml_step(ctx, ggml_sub(ctx, dcs, uni));
        ggml_tensor* didx = ggml_cast(ctx, ggml_scale_bias(ctx, ggml_clamp(ctx, ggml_sum(ctx, dmask), 1.0f, 40.0f), -1.0f, 40.0f), GGML_TYPE_I32);
        ggml_tensor* tok = ggml_get_rows(ctx, ggml_reshape_2d(ctx, cands, 1, 40), didx);
        ggml_build_forward_expand(gf, tok);

        MatchedLlmGraph m;
        ASSERT_TRUE(match_transformer_llm_graph(gf, m));
        ASSERT_TRUE(m.has_fused_get_rows);
        ASSERT_TRUE(m.sampling_tail.valid);
        ASSERT_EQ(m.sampling_tail.stages.size(), static_cast<size_t>(5));
        ASSERT_TRUE(m.sampling_tail.stages[0].kind == SamplingStage::Kind::TopK);
        ASSERT_EQ(m.sampling_tail.stages[0].k, 40);
        ASSERT_TRUE(m.sampling_tail.stages[1].kind == SamplingStage::Kind::TopP);
        ASSERT_TRUE(std::fabs(m.sampling_tail.stages[1].param - 0.95f) < 1e-5f);
        ASSERT_TRUE(m.sampling_tail.stages[2].kind == SamplingStage::Kind::MinP);
        ASSERT_TRUE(std::fabs(m.sampling_tail.stages[2].param - std::log(0.05f)) < 1e-5f);
        ASSERT_TRUE(m.sampling_tail.stages[3].kind == SamplingStage::Kind::Temp);
        ASSERT_TRUE(std::fabs(m.sampling_tail.stages[3].param - (1.0f / 0.8f)) < 1e-5f);
        ASSERT_TRUE(m.sampling_tail.stages[4].kind == SamplingStage::Kind::Dist);
        ASSERT_EQ(m.sampling_tail.stages[4].inp_uniform, uni);
        ASSERT_EQ(m.sampling_tail.sampled_token, tok);
        ASSERT_EQ(m.sampling_tail.sampled_probs, dprobs);
        ASSERT_EQ(m.last_node_idx, ggml_graph_n_nodes(gf) - 1);
        ggml_free(ctx);
    }

    // Case B: Unrecognized op (e.g. logit bias) before Dist -> matcher cleanly stops at lm_head for tail fallback!
    {
        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ggml_tensor* logits = nullptr;
        ggml_cgraph* gf = build_base_graph(ctx, 1, logits);

        ggml_tensor* bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, vocab);
        ggml_tensor* biased = ggml_add(ctx, ggml_reshape_1d(ctx, logits, vocab), bias);
        ggml_tensor* tok = ggml_argmax(ctx, biased);
        ggml_build_forward_expand(gf, tok);

        MatchedLlmGraph m;
        ASSERT_TRUE(match_transformer_llm_graph(gf, m));
        ASSERT_TRUE(!m.sampling_tail.valid);
        ASSERT_EQ(m.logits_tensor, logits);
        ASSERT_TRUE(m.last_node_idx < ggml_graph_n_nodes(gf) - 1);
        ggml_free(ctx);
    }

    // Case C: Multi-row logits (M=2) with sampling -> stops at lm_head cleanly!
    {
        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ggml_tensor* logits = nullptr;
        ggml_cgraph* gf = build_base_graph(ctx, 2, logits);

        ggml_tensor* tok = ggml_argmax(ctx, logits);
        ggml_build_forward_expand(gf, tok);

        MatchedLlmGraph m;
        ASSERT_TRUE(match_transformer_llm_graph(gf, m));
        ASSERT_TRUE(!m.sampling_tail.valid);
        ASSERT_EQ(m.logits_tensor, logits);
        ASSERT_EQ(m.n_outputs, 2u);
        ASSERT_TRUE(m.last_node_idx < ggml_graph_n_nodes(gf) - 1);
        ggml_free(ctx);
    }
}

TEST_CASE(emit_multi_stream_gqa_and_gdn_lmem_bounds) {
    // 1. B=8 multi-stream GQA batched decode (Qwen3.5-4B FA shape: 16Q/4KV, D=256)
    {
        MultiCoreCmdBuffer cmd;
        GqaAttentionConfig gcfg;
        gcfg.M = 8;
        gcfg.kv_bucket = 128;
        gcfg.max_seq = 512;
        gcfg.n_heads = 16;
        gcfg.n_kv_heads = 4;
        gcfg.head_dim = 256;
        gcfg.n_streams = 8;
        gcfg.per_token_kv_write = true;
        gcfg.per_stream_kv_read = true;
        const uint8_t rtags[8] = {5, 6, 7, 8, 11, 13, 17, 18};
        const uint8_t wtags[8] = {22, 23, 24, 25, 26, 27, 28, 29};
        for (int s = 0; s < 8; ++s) {
            gcfg.kv_read_tags[s] = rtags[s];
            gcfg.kv_write_tags[s] = wtags[s];
        }
        uint32_t peak = emit_gqa_attention_4core(cmd, gcfg);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
        }
    }

    // 2. Mixed Prefill+Decode via kv_write_runs (128 prefill + 2 decode = 130 tokens)
    {
        MultiCoreCmdBuffer cmd;
        GqaAttentionConfig gcfg;
        gcfg.M = 130;
        gcfg.kv_bucket = 256;
        gcfg.max_seq = 1024;
        gcfg.n_heads = 24;
        gcfg.n_kv_heads = 8;
        gcfg.head_dim = 128;
        gcfg.n_streams = 1;
        gcfg.kv_write_runs = {{0, 128, 0}, {128, 1, 256}, {129, 1, 512}};
        uint32_t peak = emit_gqa_attention_4core(cmd, gcfg);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
        }
    }

    // 3. B=8 multi-slot GDN decode & 4x64 multi-slot GDN prefill (Qwen3.5-4B GDN shape)
    for (auto [n_seqs, n_seq_tokens] : std::vector<std::pair<uint32_t, uint32_t>>{{8, 1}, {4, 64}}) {
        MultiCoreCmdBuffer cmd;
        GdnCoreConfig gcfg;
        gcfg.M = n_seqs * n_seq_tokens;
        gcfg.n_seqs = n_seqs;
        gcfg.num_k_heads = 16;
        gcfg.num_v_heads = 32;
        gcfg.head_dim = 128;
        gcfg.conv_kernel = 4;
        gcfg.conv_state_slot_stride = 8192u * 4u * 2u;
        gcfg.rec_state_slot_stride = 32u * 128u * 128u * 4u;
        uint32_t peak = emit_gdn_core_4core(cmd, gcfg);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
        }
    }
}

TEST_CASE(plugin_supports_multiseq_fa_gdn_and_raw_cpy) {
    ASSERT_TRUE(!g_plugin_path.empty());
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CV84X6");
    ASSERT_TRUE(dev != nullptr);

    std::vector<uint8_t> ctx_mem(8 * 1024 * 1024, 0);
    ggml_init_params p{ctx_mem.size(), ctx_mem.data(), true};
    ggml_context* ctx = ggml_init(p);

    // 1. supports_op: multi-stream FLASH_ATTN_EXT (ne[3]=4) & unified kv_rows (src[5])
    ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 1, 16, 4);
    ggml_tensor* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 128, 64, 4, 4);
    ggml_tensor* v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 128, 64, 4, 4);
    ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 1, 1, 4);
    ggml_tensor* fa_ms = ggml_flash_attn_ext(ctx, q, k, v, mask, 0.1f, 0.0f, 0.0f);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, fa_ms));

    ggml_tensor* q1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 4, 16, 1);
    ggml_tensor* k1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 128, 128, 4, 1);
    ggml_tensor* v1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 128, 128, 4, 1);
    ggml_tensor* mask1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 4, 1, 1);
    ggml_tensor* kv_rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 1);
    ggml_tensor* fa_rows = ggml_flash_attn_ext_rows(ctx, q1, k1, v1, mask1, kv_rows, 0.1f, 0.0f, 0.0f);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, fa_rows));

    // 2. supports_op: multi-slot GATED_DELTA_NET (ne[3]=4, head_dim=128)
    ggml_tensor* gq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 4, 1, 4);
    ggml_tensor* gk = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 4, 1, 4);
    ggml_tensor* gv = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 8, 1, 4);
    ggml_tensor* gg = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 8, 1, 4);
    ggml_tensor* gb = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 8, 1, 4);
    ggml_tensor* gs = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 128, 8, 4);
    ggml_tensor* gdn_ms = ggml_gated_delta_net_ext(ctx, gq, gk, gv, gg, gb, gs,
                                                   nullptr, nullptr, nullptr, nullptr, false);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, gdn_ms));

    // 3. Raw-byte F16-to-F16 copy must preserve BF16 bit patterns (incl. F16 NaN patterns!)
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    ggml_tensor* src = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 8);
    ggml_tensor* dst = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 8);
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(
        buft, ggml_backend_buft_get_alloc_size(buft, src) + ggml_backend_buft_get_alloc_size(buft, dst));
    ASSERT_TRUE(buf != nullptr);
    src->buffer = buf;
    src->data = ggml_backend_buffer_get_base(buf);
    dst->buffer = buf;
    dst->data = static_cast<uint8_t*>(ggml_backend_buffer_get_base(buf)) +
                ggml_backend_buft_get_alloc_size(buft, src);

    const uint16_t raw_in[8] = {0x3F80, 0xBF80, 0x7FC1, 0x7FFF, 0xFFFF, 0x4049, 0x0001, 0x8000};
    uint16_t raw_out[8] = {0};
    ggml_backend_tensor_set(src, raw_in, 0, sizeof(raw_in));
    ggml_backend_tensor_copy(src, dst);
    ggml_backend_tensor_get(dst, raw_out, 0, sizeof(raw_out));
    for (int i = 0; i < 8; ++i) {
        ASSERT_EQ(raw_out[i], raw_in[i]);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

TEST_CASE(interlayer_fusion_fused_qkv_bias_and_16lane_norm) {
    // 1. Verify 16-lane M==1 fast path AND M=4 batched path in emit_rmsnorm_4core / emit_residual_rmsnorm_4core
    for (uint32_t M_test : {1u, 4u}) {
        for (uint32_t hidden : {1024u, 2048u, 2560u, 3072u, 128u}) {
            MultiCoreCmdBuffer cmd;
            RmsNormConfig rn;
            rn.M = M_test; rn.hidden = hidden;
            uint32_t lmem1 = emit_rmsnorm_4core(cmd, rn);
            ASSERT_TRUE(lmem1 <= kLaneSize);
            ResidualRmsNormConfig rrn;
            rrn.M = M_test; rrn.hidden = hidden;
            uint32_t lmem2 = emit_residual_rmsnorm_4core(cmd, rrn);
            ASSERT_TRUE(lmem2 <= kLaneSize);
            cmd.finalize();
            ASSERT_TRUE(cmd.core(0).bdc_cmd_count() > 0);
            ASSERT_TRUE(cmd.core(0).gdma_cmd_count() > 0);
        }
    }

    // 2. Verify Inter-Layer Fusion (skip_start_barrier + fuse_input_res_norm + skip_end_residual)
    //    AND fused Q/K/V biases inside Dq2MultiMatMul for BOTH M=1 single-stream AND M=4 batched!
    for (uint32_t M_test : {1u, 4u}) {
        TransformerLayerConfig base;
        base.M = M_test; base.kv_bucket = 64u; base.max_seq = 512u;
        base.hidden_size = 2048u; base.ffn_size = 11008u;
        base.n_heads = 16u; base.n_kv_heads = 2u; base.head_dim = 128u;
        base.has_qk_norm = false;
        base.has_q_bias = true; base.has_k_bias = true; base.has_v_bias = true;
        base.fa_n_streams = M_test;
        base.fa_per_token_kv_write = (M_test > 1u);
        base.neuron = plan_neuron_layout(M_test, base.hidden_size, base.ffn_size,
                                         base.n_heads, base.n_kv_heads, base.head_dim, false, 0, 0, 0, false);
        base.rope_mask = plan_rope_mask_layout(M_test, base.head_dim, base.kv_bucket);

        TransformerLayerConfig fused = base;
        fused.skip_start_barrier = true;
        fused.fuse_input_res_norm = true;
        fused.skip_end_residual = true;

        auto cmd_base = jit_transformer_layer_4core(base);
        auto cmd_fused = jit_transformer_layer_4core(fused);
        ASSERT_TRUE(cmd_fused.core(0).bdc_cmd_count() < cmd_base.core(0).bdc_cmd_count());

        LayerWeightOffsets w{};
        w.attn_norm_w = 4096; w.q_b = 8192; w.k_b = 12288; w.v_b = 16384;
        size_t n_patched = patch_layer_cmd_buffer(cmd_fused, w, 65536, 131072);
        ASSERT_TRUE(n_patched > 20);
    }

    // 3. Verify fused OutputHead (skip_start_barrier + fuse_input_res_norm) for M=1 and M=4
    for (uint32_t M_test : {1u, 4u}) {
        NeuronLayout nl = plan_neuron_layout(M_test, 2048u, 11008u, 16u, 2u, 128u, false, 0, 0, 0, false);
        OutputHeadConfig hc;
        hc.M = M_test; hc.hidden_size = 2048u; hc.vocab_size = 4096u;
        hc.lm_head_bits = 4u;
        hc.skip_start_barrier = true;
        hc.fuse_input_res_norm = true;
        hc.offset_input = nl.hidden;
        hc.offset_res_b = nl.proj_tmp;
        hc.offset_norm_tmp = nl.norm;
        auto hcmd = jit_output_head_4core(hc);
        ASSERT_TRUE(hcmd.core(0).bdc_cmd_count() > 0);
    }
}

TEST_CASE(plugin_host_buft_ngl0_guard_and_sampling_fallback_ops) {
    ASSERT_TRUE(!g_plugin_path.empty());
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CV84X6");
    ASSERT_TRUE(dev != nullptr);

    // Verify mmap_support=true and host buffer support!
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);
    ASSERT_TRUE(props.caps.mmap_support);

    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    ASSERT_TRUE(ggml_backend_dev_supports_buft(dev, cpu_buft));

    // Verify -ngl 0 guard: MUL_MAT with CPU host WEIGHTS buffer is REJECTED,
    // while GET_ROWS with CPU host Q4_K WEIGHTS buffer is ACCEPTED!
    std::vector<uint8_t> ctx_mem(8 * 1024 * 1024, 0);
    ggml_init_params p{ctx_mem.size(), ctx_mem.data(), true};
    ggml_context* ctx = ggml_init(p);

    ggml_tensor* w_host = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 256, 32);
    ggml_backend_buffer_t hbuf = ggml_backend_buft_alloc_buffer(cpu_buft, ggml_nbytes(w_host));
    ASSERT_TRUE(hbuf != nullptr);
    ggml_backend_buffer_set_usage(hbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    w_host->buffer = hbuf;
    w_host->data = ggml_backend_buffer_get_base(hbuf);

    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 2);
    ggml_tensor* mm_host = ggml_mul_mat(ctx, w_host, x);
    ASSERT_TRUE(!ggml_backend_dev_supports_op(dev, mm_host)); // -ngl 0 guard!

    ggml_tensor* tids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    ggml_tensor* gr_host = ggml_get_rows(ctx, w_host, tids);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, gr_host)); // Fused GET_ROWS accepted!

    // End-to-end fallback execution of stochastic sampling ops + partial-slice get_tensor + buffer_clear!
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ASSERT_TRUE(backend != nullptr);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    ggml_tensor* logits = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    ggml_tensor* uni = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor* tk = ggml_top_k(ctx, logits, 4);
    ggml_tensor* tk_lgt = ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, logits, 1, 8), tk), 4);
    ggml_tensor* probs = ggml_soft_max(ctx, tk_lgt);
    ggml_set_output(probs); // Keep the slice live across the entire graph.
    ggml_tensor* cs = ggml_cumsum(ctx, probs);
    ggml_tensor* mask = ggml_step(ctx, ggml_sub(ctx, cs, uni));
    ggml_tensor* idxf = ggml_clamp(ctx, ggml_sum(ctx, mask), 1.0f, 4.0f);
    ggml_tensor* idx = ggml_cast(ctx, ggml_scale_bias(ctx, idxf, -1.0f, 4.0f), GGML_TYPE_I32);
    ggml_tensor* tok = ggml_get_rows(ctx, ggml_reshape_2d(ctx, tk, 1, 4), idx);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, tok);

    // Allocate all compute tensors in CV84X6 buffer via ggml_gallocr (identical to llama.cpp!)
    ggml_gallocr_t gallocr = ggml_gallocr_new(buft);
    ASSERT_TRUE(gallocr != nullptr);
    ASSERT_TRUE(ggml_gallocr_alloc_graph(gallocr, gf));
    ASSERT_TRUE(logits->buffer != nullptr);
    ggml_backend_buffer_t cbuf = logits->buffer;
    ggml_backend_buffer_set_usage(cbuf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

    // Logits: best=id 5 (10.0), 2nd=id 2 (2.0), 3rd=id 7 (1.0), 4th=id 0 (0.0)
    const float lvals[8] = {0.0f, -5.0f, 2.0f, -3.0f, -4.0f, 10.0f, -6.0f, 1.0f};
    const float u_low = 0.01f;  // Should pick id 5 (highest prob > 0.999)
    ggml_backend_tensor_set(logits, lvals, 0, sizeof(lvals));
    ggml_backend_tensor_set(uni, &u_low, 0, sizeof(float));
    ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);

    int32_t out_tok = -1;
    ggml_backend_tensor_get(tok, &out_tok, 0, sizeof(int32_t));
    ASSERT_EQ(out_tok, 5);

    // Verify partial-slice get_tensor on probs (read element 1 and 2 only!)
    float p_slice[2] = {-1.0f, -1.0f};
    ggml_backend_tensor_get(probs, p_slice, 1 * sizeof(float), 2 * sizeof(float));
    // The pinned CPU TOP_K permutation is [2, 5, 7, 0].
    const float z = std::exp(-8.0f) + 1.0f + std::exp(-9.0f) + std::exp(-10.0f);
    ASSERT_NEAR(p_slice[0], 1.0f / z, 1e-6f);
    ASSERT_NEAR(p_slice[1], std::exp(-9.0f) / z, 1e-7f);

    // Verify buffer_clear resets cleanly and re-running with u=0.99999 picks tail token!
    ggml_backend_buffer_clear(cbuf, 0);
    const float u_high = 0.99999f;
    ggml_backend_tensor_set(logits, lvals, 0, sizeof(lvals));
    ggml_backend_tensor_set(uni, &u_high, 0, sizeof(float));
    ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(tok, &out_tok, 0, sizeof(int32_t));
    ASSERT_EQ(out_tok, 0); // 4th candidate in top-4 is id 0!

    ggml_gallocr_free(gallocr);
    ggml_backend_buffer_free(hbuf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

TEST_CASE(match_multirow_backend_sampling_and_unhandled_tail) {
    const int H = 256, F = 512, n_heads = 4, n_kv = 4, D = 64, vocab = 128, max_seq = 64;
    const int B = 8;

    // 1. Multi-row (B=8) temp=0 + greedy sampling tails (exact llama-server -np 8 --backend-sampling graph)
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);

        ggml_tensor* inp_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, B);
        ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, B);
        ggml_tensor* kq_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, max_seq, 1, 1, B);

        ggml_tensor* attn_nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, n_heads * D);
        ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, n_kv * D);
        ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, n_kv * D);
        ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_heads * D, H);
        ggml_tensor* k_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_kv * D, max_seq, B);
        ggml_tensor* v_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_kv * D, max_seq, B);
        ggml_tensor* ffn_nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, F);
        ggml_tensor* w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, F);
        ggml_tensor* w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, F, H);
        ggml_tensor* out_nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* lm_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, vocab);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);

        ggml_tensor* cur = ggml_mul(ctx, ggml_rms_norm(ctx, inp_embd, 1e-6f), attn_nw);
        ggml_tensor* q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, cur), D, n_heads, B);
        ggml_tensor* k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, cur), D, n_kv, B);
        ggml_tensor* v = ggml_mul_mat(ctx, wv, cur);
        q = ggml_rope_ext(ctx, q, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        k = ggml_rope_ext(ctx, k, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor* k_flat = ggml_reshape_2d(ctx, k, n_kv * D, B);
        ggml_tensor* k_cache_2d = ggml_view_2d(ctx, k_cache, n_kv * D, max_seq * B, k_cache->nb[1], 0);
        ggml_tensor* v_cache_2d = ggml_view_2d(ctx, v_cache, n_kv * D, max_seq * B, v_cache->nb[1], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache_2d, k_flat, k_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache_2d, v, k_idxs));

        ggml_tensor* q4 = ggml_permute(ctx, ggml_reshape_4d(ctx, q, D, n_heads, 1, B), 0, 2, 1, 3);
        ggml_tensor* k4 = ggml_permute(ctx, ggml_reshape_4d(ctx, k_cache, D, n_kv, max_seq, B), 0, 2, 1, 3);
        ggml_tensor* v4 = ggml_permute(ctx, ggml_reshape_4d(ctx, v_cache, D, n_kv, max_seq, B), 0, 2, 1, 3);
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, q4, k4, v4, kq_mask, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
        ggml_tensor* attn_out = ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, n_heads * D, B));
        ggml_tensor* res1 = ggml_add(ctx, attn_out, inp_embd);

        ggml_tensor* ffn_in = ggml_mul(ctx, ggml_rms_norm(ctx, res1, 1e-6f), ffn_nw);
        ggml_tensor* ffn_act = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, w_gate, ffn_in), ggml_mul_mat(ctx, w_up, ffn_in));
        ggml_tensor* res2 = ggml_add(ctx, ggml_mul_mat(ctx, w_down, ffn_act), res1);
        ggml_tensor* normed = ggml_mul(ctx, ggml_rms_norm(ctx, res2, 1e-6f), out_nw);
        ggml_tensor* logits = ggml_mul_mat(ctx, lm_w, normed);
        ggml_build_forward_expand(gf, logits);

        // Append B=8 temp=0 + greedy sampling tails
        ggml_tensor* padded = ggml_pad(ctx, logits, 0, 1, 0, 0);
        std::vector<ggml_tensor*> exp_toks(B), exp_cands(B), exp_lgts(B);
        for (int r = 0; r < B; ++r) {
            ggml_tensor* lseq = ggml_reshape_1d(ctx, ggml_view_1d(ctx, padded, vocab, static_cast<size_t>(r) * padded->nb[1]), vocab);
            ggml_tensor* max_idx = ggml_argmax(ctx, lseq);
            ggml_tensor* max_lgt = ggml_get_rows(ctx, ggml_reshape_2d(ctx, lseq, 1, vocab), max_idx);
            ggml_tensor* curl = ggml_argmax(ctx, ggml_reshape_1d(ctx, max_lgt, 1));
            ggml_tensor* sampled = ggml_get_rows(ctx, ggml_reshape_2d(ctx, max_idx, 1, 1), curl);
            exp_toks[r] = sampled;
            exp_cands[r] = max_idx;
            exp_lgts[r] = max_lgt;
            ggml_build_forward_expand(gf, sampled);
            ggml_build_forward_expand(gf, max_lgt);
            ggml_build_forward_expand(gf, max_idx);
        }

        MatchedLlmGraph m;
        ASSERT_TRUE(match_transformer_llm_graph(gf, m));
        ASSERT_TRUE(!m.has_unhandled_tail);
        ASSERT_EQ(m.M, static_cast<uint32_t>(B));
        ASSERT_EQ(m.n_outputs, static_cast<uint32_t>(B));
        ASSERT_EQ(m.sampled_rows.size(), static_cast<size_t>(B));
        for (int r = 0; r < B; ++r) {
            ASSERT_EQ(m.sampled_rows[r].row_idx, static_cast<uint32_t>(r));
            ASSERT_EQ(m.sampled_rows[r].token_tensor, exp_toks[r]);
            ASSERT_EQ(m.sampled_rows[r].candidates, exp_cands[r]);
            ASSERT_EQ(m.sampled_rows[r].logits_tensor, exp_lgts[r]);
            ASSERT_TRUE(m.sampled_rows[r].is_temp0_greedy);
        }

        // Now append a non-greedy tail op (SOFT_MAX) -> must flag has_unhandled_tail and leave sampled_rows empty!
        ggml_tensor* sm = ggml_soft_max(ctx, logits);
        ggml_build_forward_expand(gf, sm);
        MatchedLlmGraph m_sm;
        ASSERT_TRUE(match_transformer_llm_graph(gf, m_sm));
        ASSERT_TRUE(m_sm.has_unhandled_tail);
        ASSERT_TRUE(m_sm.sampled_rows.empty());
        ASSERT_EQ(m_sm.logits_tensor, logits);
        ASSERT_EQ(m_sm.h_nextn_write_idx, -1);

        // A mixed sampler tail must preserve the exact hidden-state write
        // (and leave the remaining sampling nodes for normal execution).
        auto* dev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, normed->ne[0], B + 1);
        auto* idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, B);
        auto* scatter = ggml_set_rows(ctx, dev, ggml_reshape_2d(ctx, normed, normed->ne[0], B), idxs);
        ggml_build_forward_expand(gf, scatter);
        MatchedLlmGraph mixed;
        ASSERT_TRUE(match_transformer_llm_graph(gf, mixed));
        ASSERT_TRUE(mixed.has_unhandled_tail);
        ASSERT_TRUE(mixed.h_nextn_write_idx > mixed.last_node_idx);
        ASSERT_EQ(ggml_graph_node(gf, mixed.h_nextn_write_idx), scatter);
        ASSERT_EQ(mixed.h_nextn_dev, dev);
        ASSERT_EQ(mixed.h_nextn_dev_idxs, idxs);

        ggml_free(ctx);
    }
}

// Helper: build a MoE FFN subgraph matching llama.cpp's build_moe_ffn() topology
static ggml_tensor* build_synthetic_moe_ffn(ggml_context* ctx,
                                            ggml_tensor* cur,
                                            int hidden,
                                            int ffn_exp,
                                            int n_experts,
                                            int top_k,
                                            MoeGatingFunc gating_func,
                                            bool norm_w,
                                            bool has_probs_bias,
                                            float w_scale,
                                            bool merged_gate_up,
                                            bool has_shared_expert,
                                            int ffn_shexp,
                                            bool has_shared_gate,
                                            bool shared_gate_silu_div) {
    const int M = static_cast<int>(cur->ne[1]);
    ggml_tensor* w_router = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_experts);
    ggml_tensor* logits = ggml_mul_mat(ctx, w_router, cur);

    ggml_tensor* probs = nullptr;
    if (gating_func == MoeGatingFunc::Softmax) {
        probs = ggml_soft_max(ctx, logits);
    } else if (gating_func == MoeGatingFunc::Sigmoid) {
        probs = ggml_sigmoid(ctx, logits);
    } else {
        probs = logits;
    }

    ggml_tensor* sel_in = probs;
    if (has_probs_bias) {
        ggml_tensor* bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_experts);
        sel_in = ggml_add(ctx, probs, bias);
    }
    ggml_tensor* sel = ggml_top_k(ctx, sel_in, top_k);

    ggml_tensor* weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_experts, M), sel);
    weights = ggml_reshape_2d(ctx, weights, top_k, M);
    if (gating_func == MoeGatingFunc::SoftmaxWeight) {
        weights = ggml_soft_max(ctx, weights);
    }
    if (norm_w) {
        ggml_tensor* wsum = ggml_sum_rows(ctx, weights);
        wsum = ggml_clamp(ctx, wsum, 6.103515625e-5f, 1e9f);
        weights = ggml_div(ctx, weights, wsum);
    }
    if (w_scale != 1.0f) {
        weights = ggml_scale(ctx, weights, w_scale);
    }
    weights = ggml_reshape_3d(ctx, weights, 1, top_k, M);

    ggml_tensor* cur_3d = ggml_reshape_3d(ctx, cur, hidden, 1, M);
    ggml_tensor* exp_out = nullptr;
    if (merged_gate_up) {
        ggml_tensor* w_gu = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, hidden, 2 * ffn_exp, n_experts);
        ggml_tensor* gu = ggml_mul_mat_id(ctx, w_gu, cur_3d, sel);
        ggml_tensor* gt = ggml_view_3d(ctx, gu, ffn_exp, top_k, M, gu->nb[1], gu->nb[2], 0);
        ggml_tensor* up = ggml_view_3d(ctx, gu, ffn_exp, top_k, M, gu->nb[1], gu->nb[2],
                                       static_cast<size_t>(ffn_exp) * sizeof(float));
        exp_out = ggml_swiglu_split(ctx, gt, up);
    } else {
        ggml_tensor* w_up = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, hidden, ffn_exp, n_experts);
        ggml_tensor* w_gt = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, hidden, ffn_exp, n_experts);
        ggml_tensor* up = ggml_mul_mat_id(ctx, w_up, cur_3d, sel);
        ggml_tensor* gt = ggml_mul_mat_id(ctx, w_gt, cur_3d, sel);
        exp_out = ggml_swiglu_split(ctx, gt, up);
    }
    ggml_tensor* w_dn = ggml_new_tensor_3d(ctx, GGML_TYPE_Q5_K, ffn_exp, hidden, n_experts);
    exp_out = ggml_mul_mat_id(ctx, w_dn, exp_out, sel);
    exp_out = ggml_mul(ctx, exp_out, weights);

    // Weighted sum across top_k rows (mirrors llama.cpp build_moe_ffn accumulation chain)
    ggml_tensor* acc = ggml_view_2d(ctx, exp_out, hidden, M, exp_out->nb[2], 0);
    for (int k = 1; k < top_k; ++k) {
        ggml_tensor* vk = ggml_view_2d(ctx, exp_out, hidden, M, exp_out->nb[2],
                                       static_cast<size_t>(k) * exp_out->nb[1]);
        acc = ggml_add(ctx, acc, vk);
    }

    if (has_shared_expert) {
        ggml_tensor* sh_up = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hidden, ffn_shexp), cur);
        ggml_tensor* sh_gt = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hidden, ffn_shexp), cur);
        ggml_tensor* sh = ggml_swiglu_split(ctx, sh_gt, sh_up);
        sh = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ffn_shexp, hidden), sh);
        if (has_shared_gate) {
            ggml_tensor* sh_g = ggml_mul_mat(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden), cur);
            if (shared_gate_silu_div) {
                sh_g = ggml_div(ctx, ggml_silu(ctx, sh_g), sh_g);
            } else {
                sh_g = ggml_sigmoid(ctx, sh_g);
            }
            sh = ggml_mul(ctx, sh, sh_g);
        }
        acc = ggml_add(ctx, acc, sh);
    }
    return acc;
}

TEST_CASE(match_moe_and_hybrid_gdn_moe_graphs) {
    struct Case {
        const char* name;
        bool full_qk_norm;
        bool has_out_gate;
        MoeGatingFunc gating_func;
        bool norm_w;
        bool has_probs_bias;
        float w_scale;
        bool merged_gate_up;
        bool has_shared_expert;
        bool has_shared_gate;
        bool shared_gate_silu_div;
    };
    const Case cases[] = {
        {"Qwen3-MoE",      false, false, MoeGatingFunc::Softmax, true,  false, 1.0f, false, false, false, false},
        {"OLMoE-1B-7B",    true,  false, MoeGatingFunc::Softmax, false, false, 1.0f, false, false, false, false},
        {"Qwen3.6-35B-FA", false, true,  MoeGatingFunc::Softmax, true,  false, 1.0f, false, true,  true,  false},
        {"DSv3-Sigmoid",   false, false, MoeGatingFunc::Sigmoid, true,  true,  2.5f, true,  true,  true,  true},
    };

    for (const auto& tc : cases) {
        const int hidden = 1024;
        const int ffn_exp = 512;
        const int n_experts = 16;
        const int top_k = 4;
        const int n_heads = 8;
        const int n_kv_heads = 4;
        const int head_dim = 128;
        const int q_dim = n_heads * head_dim;
        const int kv_dim = n_kv_heads * head_dim;
        const int vocab = 1024;
        const int M = 2;
        const int n_kv = 64;

        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ASSERT_TRUE(ctx != nullptr);

        ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, M);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* kq_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, M, 1, 1);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_tensor* inpL = inp;

        for (int il = 0; il < 2; ++il) {
            ggml_tensor* inpSA = inpL;
            ggml_tensor* cur = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
            const int q_proj_dim = tc.has_out_gate ? (2 * q_dim) : q_dim;
            ggml_tensor* Q = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, q_proj_dim), cur);
            ggml_tensor* K = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, kv_dim), cur);
            ggml_tensor* V = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, kv_dim), cur);

            ggml_tensor* gate = nullptr;
            if (tc.full_qk_norm) {
                Q = ggml_mul(ctx, ggml_rms_norm(ctx, Q, 1e-5f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, q_dim));
                K = ggml_mul(ctx, ggml_rms_norm(ctx, K, 1e-5f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kv_dim));
                Q = ggml_reshape_3d(ctx, Q, head_dim, n_heads, M);
                K = ggml_reshape_3d(ctx, K, head_dim, n_kv_heads, M);
            } else if (tc.has_out_gate) {
                ggml_tensor* Qfull = Q;
                Q = ggml_view_3d(ctx, Qfull, head_dim, n_heads, M,
                                 sizeof(float) * head_dim * 2, sizeof(float) * head_dim * 2 * n_heads, 0);
                gate = ggml_view_3d(ctx, Qfull, head_dim, n_heads, M,
                                    sizeof(float) * head_dim * 2, sizeof(float) * head_dim * 2 * n_heads,
                                    sizeof(float) * head_dim);
                gate = ggml_cont_2d(ctx, gate, q_dim, M);
                K = ggml_reshape_3d(ctx, K, head_dim, n_kv_heads, M);
                Q = ggml_mul(ctx, ggml_rms_norm(ctx, Q, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim));
                K = ggml_mul(ctx, ggml_rms_norm(ctx, K, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim));
            } else {
                Q = ggml_reshape_3d(ctx, Q, head_dim, n_heads, M);
                K = ggml_reshape_3d(ctx, K, head_dim, n_kv_heads, M);
                Q = ggml_mul(ctx, ggml_rms_norm(ctx, Q, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim));
                K = ggml_mul(ctx, ggml_rms_norm(ctx, K, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim));
            }
            V = ggml_reshape_3d(ctx, V, head_dim, n_kv_heads, M);

            Q = ggml_rope_ext(ctx, Q, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1, 0, 1, 32, 1);
            K = ggml_rope_ext(ctx, K, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1, 0, 1, 32, 1);

            ggml_tensor* k_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kv_dim, n_kv, 1);
            ggml_tensor* v_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kv_dim, n_kv, 1);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, ggml_view_2d(ctx, K, kv_dim, M, K->nb[2], 0), k_idxs));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, ggml_view_2d(ctx, V, kv_dim, M, V->nb[2], 0), k_idxs));

            ggml_tensor* k_v = ggml_view_4d(ctx, k_cache, head_dim, n_kv_heads, n_kv, 1,
                                            sizeof(uint16_t) * head_dim, k_cache->nb[1], k_cache->nb[2], 0);
            ggml_tensor* v_v = ggml_view_4d(ctx, v_cache, head_dim, n_kv_heads, n_kv, 1,
                                            sizeof(uint16_t) * head_dim, v_cache->nb[1], v_cache->nb[2], 0);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3),
                                                  ggml_permute(ctx, k_v, 0, 2, 1, 3),
                                                  ggml_permute(ctx, v_v, 0, 2, 1, 3),
                                                  kq_mask, 1.0f / std::sqrt(static_cast<float>(head_dim)), 0, 0);
            cur = ggml_reshape_2d(ctx, fa, q_dim, M);
            if (tc.has_out_gate) {
                cur = ggml_mul(ctx, cur, ggml_sigmoid(ctx, gate));
            }
            cur = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, q_dim, hidden), cur);
            ggml_tensor* ffn_inp = ggml_add(ctx, cur, inpSA);
            ggml_tensor* ffn_norm = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-6f),
                                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
            ggml_tensor* moe_out = build_synthetic_moe_ffn(
                ctx, ffn_norm, hidden, ffn_exp, n_experts, top_k,
                tc.gating_func, tc.norm_w, tc.has_probs_bias, tc.w_scale,
                tc.merged_gate_up, tc.has_shared_expert, 512,
                tc.has_shared_gate, tc.shared_gate_silu_div);
            inpL = ggml_add(ctx, moe_out, ffn_inp);
        }

        ggml_tensor* out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                         ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
        ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, vocab), out_norm);
        ggml_build_forward_expand(gf, logits);

        MatchedLlmGraph matched;
        ASSERT_TRUE(match_transformer_llm_graph(gf, matched));
        ASSERT_TRUE(matched.has_moe);
        ASSERT_EQ(matched.layers.size(), 2u);
        for (size_t il = 0; il < 2; ++il) {
            const auto& L = matched.layers[il];
            ASSERT_TRUE(L.is_moe);
            ASSERT_EQ(L.has_full_qk_norm, tc.full_qk_norm);
            ASSERT_EQ(L.attn_output_gate, tc.has_out_gate);
            ASSERT_EQ(L.moe.n_experts, static_cast<uint32_t>(n_experts));
            ASSERT_EQ(L.moe.top_k, static_cast<uint32_t>(top_k));
            ASSERT_EQ(L.moe.ffn_exp_size, static_cast<uint32_t>(ffn_exp));
            ASSERT_EQ(static_cast<int>(L.moe.gating_func), static_cast<int>(tc.gating_func));
            ASSERT_EQ(L.moe.normalize_weights, tc.norm_w);
            ASSERT_EQ(L.moe.exp_probs_b != nullptr, tc.has_probs_bias);
            ASSERT_TRUE(std::fabs(L.moe.weights_scale - tc.w_scale) < 1e-5f);
            ASSERT_EQ(L.moe.gate_up_exps_w != nullptr, tc.merged_gate_up);
            ASSERT_EQ(L.moe.has_shared_expert, tc.has_shared_expert);
            ASSERT_EQ(L.moe.shexp_gate_inp_w != nullptr, tc.has_shared_gate);
            ASSERT_TRUE(L.moe.down_exps_w != nullptr);
            if (tc.merged_gate_up) {
                ASSERT_TRUE(L.moe.gate_up_exps_w != nullptr);
            } else {
                ASSERT_TRUE(L.moe.gate_exps_w != nullptr);
                ASSERT_TRUE(L.moe.up_exps_w != nullptr);
            }
        }
        ggml_free(ctx);
    }
}

TEST_CASE(match_moe_cb_multi_stream_gdn_and_sampled_rows) {
    // Hybrid GDN + FA + MoE graph with B=8 Continuous Batching:
    //   Layer 0: Multi-slot GDN (n_seqs=8, n_seq_tokens=1, s_copy + rs_zero) + MoE (with gated SharedExp)
    //   Layer 1: Multi-stream FA (n_streams=8, n_tps=1, attn_output_gate=true) + MoE (with gated SharedExp)
    //   Tail:    B=8 --backend-sampling greedy sampled_rows
    const int B = 8;
    const int M = B;
    const int hidden = 1024;
    const int ffn_exp = 512;
    const int n_experts = 16;
    const int top_k = 4;
    const int n_heads = 8;
    const int n_kv_heads = 4;
    const int head_dim = 128;
    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int kv_size = 64;
    const int vocab = 512;
    const int n_k_heads = 4, n_v_heads = 8;
    const int qkv_dim = n_k_heads * head_dim * 2 + n_v_heads * head_dim;
    const int v_dim = n_v_heads * head_dim;
    const int conv_k = 4;
    const int n_rows = 12;
    const int rs_head = 1;

    std::vector<uint8_t> mem(48 * 1024 * 1024, 0);
    ggml_init_params p{mem.size(), mem.data(), true};
    ggml_context* ctx = ggml_init(p);
    ASSERT_TRUE(ctx != nullptr);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 8192, false);
    ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, M);
    ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
    ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
    ggml_tensor* kq_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv_size, 1, 1, B);

    // Layer 0: Multi-slot GDN + MoE
    ggml_tensor* inpL = inp;
    {
        ggml_tensor* cur = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
        ggml_tensor* qkv = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, qkv_dim), cur);
        ggml_tensor* z = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, v_dim), cur);
        ggml_tensor* alpha = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hidden, n_v_heads), cur);
        ggml_tensor* beta_lin = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hidden, n_v_heads), cur);

        ggml_tensor* r_l = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, qkv_dim * (conv_k - 1), n_rows);
        ggml_tensor* s_l = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_dim * head_dim * n_v_heads, n_rows);
        ggml_tensor* s_copy_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);

        ggml_tensor* dst_r = ggml_view_2d(ctx, r_l, r_l->ne[0], B, r_l->nb[1], rs_head * r_l->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_get_rows(ctx, r_l, s_copy_ids), dst_r));
        ggml_tensor* dst_s = ggml_view_2d(ctx, s_l, s_l->ne[0], B, s_l->nb[1], rs_head * s_l->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_get_rows(ctx, s_l, s_copy_ids), dst_s));

        ggml_tensor* conv_state = ggml_view_3d(ctx, r_l, conv_k - 1, qkv_dim, B,
                                               sizeof(float) * (conv_k - 1), r_l->nb[1], rs_head * r_l->nb[1]);
        ggml_tensor* qkv_3d = ggml_permute(ctx, ggml_reshape_3d(ctx, qkv, qkv_dim, 1, B), 1, 0, 2, 3);
        ggml_tensor* conv_in = ggml_concat(ctx, conv_state, ggml_cont(ctx, qkv_3d), 0);
        ggml_tensor* new_conv = ggml_view_3d(ctx, conv_in, conv_k - 1, qkv_dim, B,
                                             conv_in->nb[1], conv_in->nb[2], sizeof(float));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, new_conv, conv_state));

        ggml_tensor* conv_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, conv_k, qkv_dim);
        ggml_tensor* conv_out = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, conv_w));

        ggml_tensor* q_s = ggml_l2_norm(ctx, ggml_view_4d(ctx, conv_out, head_dim, n_k_heads, 1, B,
                                                          sizeof(float) * head_dim, conv_out->nb[1], conv_out->nb[2], 0), 1e-6f);
        ggml_tensor* k_s = ggml_l2_norm(ctx, ggml_view_4d(ctx, conv_out, head_dim, n_k_heads, 1, B,
                                                          sizeof(float) * head_dim, conv_out->nb[1], conv_out->nb[2],
                                                          sizeof(float) * n_k_heads * head_dim), 1e-6f);
        ggml_tensor* v_s = ggml_view_4d(ctx, conv_out, head_dim, n_v_heads, 1, B,
                                        sizeof(float) * head_dim, conv_out->nb[1], conv_out->nb[2],
                                        sizeof(float) * 2 * n_k_heads * head_dim);
        ggml_tensor* dt_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_v_heads);
        ggml_tensor* ssm_a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_v_heads);
        ggml_tensor* g = ggml_reshape_4d(ctx, ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt_b)), ssm_a),
                                         1, n_v_heads, 1, B);
        ggml_tensor* beta = ggml_reshape_4d(ctx, ggml_sigmoid(ctx, beta_lin), 1, n_v_heads, 1, B);
        ggml_tensor* s_state = ggml_view_4d(ctx, s_l, head_dim, head_dim, n_v_heads, B,
                                            sizeof(float) * head_dim, sizeof(float) * head_dim * head_dim,
                                            s_l->nb[1], rs_head * s_l->nb[1]);
        ggml_tensor* gdn_out = ggml_gated_delta_net_ext(ctx, q_s, k_s, v_s, g, beta, s_state,
                                                        nullptr, nullptr, nullptr, nullptr, false);
        ggml_tensor* attn = ggml_view_4d(ctx, gdn_out, head_dim, n_v_heads, 1, B,
                                         sizeof(float) * head_dim, sizeof(float) * v_dim, sizeof(float) * v_dim, 0);
        ggml_tensor* new_s = ggml_view_4d(ctx, gdn_out, head_dim, head_dim, n_v_heads, B,
                                          sizeof(float) * head_dim, sizeof(float) * head_dim * head_dim,
                                          sizeof(float) * head_dim * head_dim * n_v_heads,
                                          sizeof(float) * v_dim * M);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, new_s, s_state));

        ggml_tensor* gated = ggml_mul(ctx,
                                      ggml_mul(ctx, ggml_rms_norm(ctx, attn, 1e-6f),
                                               ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim)),
                                      ggml_silu(ctx, ggml_reshape_4d(ctx, z, head_dim, n_v_heads, 1, B)));
        ggml_tensor* ssm_o = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, v_dim, hidden),
                                          ggml_reshape_2d(ctx, gated, v_dim, M));
        ggml_tensor* ffn_inp = ggml_add(ctx, ssm_o, inpL);
        ggml_tensor* ffn_norm = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-6f),
                                         ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
        ggml_tensor* moe_out = build_synthetic_moe_ffn(
            ctx, ffn_norm, hidden, ffn_exp, n_experts, top_k,
            MoeGatingFunc::Softmax, true, false, 1.0f, false, true, 512, true, false);
        inpL = ggml_add(ctx, moe_out, ffn_inp);
    }

    // Layer 1: Multi-stream FA (B=8) with output gate + MoE
    {
        ggml_tensor* inpSA = inpL;
        ggml_tensor* cur = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
        ggml_tensor* Qfull = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, 2 * q_dim), cur);
        ggml_tensor* K = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, kv_dim), cur);
        ggml_tensor* V = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, kv_dim), cur);
        ggml_tensor* Q = ggml_view_3d(ctx, Qfull, head_dim, n_heads, M,
                                      sizeof(float) * head_dim * 2, sizeof(float) * head_dim * 2 * n_heads, 0);
        ggml_tensor* gate = ggml_cont_2d(ctx,
            ggml_view_3d(ctx, Qfull, head_dim, n_heads, M,
                         sizeof(float) * head_dim * 2, sizeof(float) * head_dim * 2 * n_heads,
                         sizeof(float) * head_dim),
            q_dim, M);
        K = ggml_reshape_3d(ctx, K, head_dim, n_kv_heads, M);
        V = ggml_reshape_3d(ctx, V, head_dim, n_kv_heads, M);
        Q = ggml_mul(ctx, ggml_rms_norm(ctx, Q, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim));
        K = ggml_mul(ctx, ggml_rms_norm(ctx, K, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim));
        Q = ggml_rope_ext(ctx, Q, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1, 0, 1, 32, 1);
        K = ggml_rope_ext(ctx, K, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1, 0, 1, 32, 1);

        ggml_tensor* k_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kv_dim, kv_size, B);
        ggml_tensor* v_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kv_dim, kv_size, B);
        ggml_tensor* k_flat = ggml_view_2d(ctx, k_cache, kv_dim, kv_size * B, k_cache->nb[1], 0);
        ggml_tensor* v_flat = ggml_view_2d(ctx, v_cache, kv_dim, kv_size * B, v_cache->nb[1], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_flat, ggml_view_2d(ctx, K, kv_dim, M, K->nb[2], 0), k_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_flat, ggml_view_2d(ctx, V, kv_dim, M, V->nb[2], 0), k_idxs));

        ggml_tensor* q_4d = ggml_reshape_4d(ctx, Q, head_dim, n_heads, 1, B);
        ggml_tensor* k_v = ggml_view_4d(ctx, k_cache, head_dim, n_kv_heads, kv_size, B,
                                        sizeof(uint16_t) * head_dim, k_cache->nb[1], k_cache->nb[2], 0);
        ggml_tensor* v_v = ggml_view_4d(ctx, v_cache, head_dim, n_kv_heads, kv_size, B,
                                        sizeof(uint16_t) * head_dim, v_cache->nb[1], v_cache->nb[2], 0);
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q_4d, 0, 2, 1, 3),
                                              ggml_permute(ctx, k_v, 0, 2, 1, 3),
                                              ggml_permute(ctx, v_v, 0, 2, 1, 3),
                                              kq_mask, 1.0f / std::sqrt(static_cast<float>(head_dim)), 0, 0);
        cur = ggml_mul(ctx, ggml_reshape_2d(ctx, fa, q_dim, M), ggml_sigmoid(ctx, gate));
        cur = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, q_dim, hidden), cur);
        ggml_tensor* ffn_inp = ggml_add(ctx, cur, inpSA);
        ggml_tensor* ffn_norm = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-6f),
                                         ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
        ggml_tensor* moe_out = build_synthetic_moe_ffn(
            ctx, ffn_norm, hidden, ffn_exp, n_experts, top_k,
            MoeGatingFunc::Softmax, true, false, 1.0f, false, true, 512, true, false);
        inpL = ggml_add(ctx, moe_out, ffn_inp);
    }

    ggml_tensor* out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                     ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
    ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, vocab), out_norm);
    ggml_build_forward_expand(gf, logits);

    // B=8 --backend-sampling greedy tail
    ggml_tensor* padded = ggml_pad(ctx, logits, 0, 1, 0, 0);
    for (int r = 0; r < B; ++r) {
        ggml_tensor* lseq = ggml_reshape_1d(ctx, ggml_view_1d(ctx, padded, vocab, static_cast<size_t>(r) * padded->nb[1]), vocab);
        ggml_tensor* max_idx = ggml_argmax(ctx, lseq);
        ggml_tensor* max_lgt = ggml_get_rows(ctx, ggml_reshape_2d(ctx, lseq, 1, vocab), max_idx);
        ggml_tensor* curl = ggml_argmax(ctx, ggml_reshape_1d(ctx, max_lgt, 1));
        ggml_tensor* sampled = ggml_get_rows(ctx, ggml_reshape_2d(ctx, max_idx, 1, 1), curl);
        ggml_build_forward_expand(gf, sampled);
        ggml_build_forward_expand(gf, max_lgt);
        ggml_build_forward_expand(gf, max_idx);
    }

    MatchedLlmGraph matched;
    ASSERT_TRUE(match_transformer_llm_graph(gf, matched));
    ASSERT_TRUE(matched.has_moe);
    ASSERT_EQ(matched.M, static_cast<uint32_t>(B));
    ASSERT_EQ(matched.layers.size(), 2u);
    ASSERT_TRUE(matched.layers[0].is_gdn);
    ASSERT_TRUE(matched.layers[0].is_moe);
    ASSERT_EQ(matched.layers[0].gdn_n_seqs, static_cast<uint32_t>(B));
    ASSERT_EQ(matched.layers[0].gdn_n_seq_tokens, 1u);
    ASSERT_TRUE(matched.layers[0].gdn_s_copy != nullptr);
    ASSERT_TRUE(!matched.layers[1].is_gdn);
    ASSERT_TRUE(matched.layers[1].is_moe);
    ASSERT_EQ(matched.layers[1].fa_n_streams, static_cast<uint32_t>(B));
    ASSERT_EQ(matched.layers[1].fa_n_tps, 1u);
    ASSERT_EQ(matched.sampled_rows.size(), static_cast<size_t>(B));
    ASSERT_TRUE(!matched.has_unhandled_tail);

    ggml_free(ctx);
}

TEST_CASE(match_multislot_single_output_backend_sampling_no_skip) {
    // Regression guard: llama-server -np 8 --backend-sampling builds 8 sampler chains even when
    // a ubatch produces only n_outputs=1 (e.g. slot 0 finishes prefill while slots 1..7 are inactive
    // and point at row 0 of padded logits). Single-row sampling_tail MUST NOT claim only slot 7's
    // trailing chain while skipping slots 0..6; it must fall into sampled_rows with all 8 targets!
    ggml_init_params p{64ULL * 1024ULL * 1024ULL, nullptr, true};
    ggml_context* ctx = ggml_init(p);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);

    const int64_t hidden = 256, ffn = 512, n_heads = 4, n_kv_heads = 2, head_dim = 64;
    const int64_t kv_size = 64, vocab = 256, M = 1, n_slots = 8;
    const int64_t q_dim = n_heads * head_dim, kv_dim = n_kv_heads * head_dim;

    ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, M);
    ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
    ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
    ggml_tensor* kq_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv_size, M, 1, 1);

    ggml_tensor* cur = ggml_mul(ctx, ggml_rms_norm(ctx, inp, 1e-6f),
                                ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
    ggml_tensor* Q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, q_dim), cur),
                                     head_dim, n_heads, M);
    ggml_tensor* K = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, kv_dim), cur),
                                     head_dim, n_kv_heads, M);
    ggml_tensor* V = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, kv_dim), cur),
                                     head_dim, n_kv_heads, M);
    Q = ggml_rope_ext(ctx, Q, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1, 0, 1, 32, 1);
    K = ggml_rope_ext(ctx, K, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1, 0, 1, 32, 1);
    ggml_tensor* k_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv_dim, kv_size);
    ggml_tensor* v_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv_dim, kv_size);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, ggml_view_2d(ctx, K, kv_dim, M, K->nb[2], 0), k_idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, ggml_view_2d(ctx, V, kv_dim, M, V->nb[2], 0), k_idxs));
    ggml_tensor* k_v = ggml_view_3d(ctx, k_cache, head_dim, n_kv_heads, kv_size,
                                    sizeof(uint16_t) * head_dim, k_cache->nb[1], 0);
    ggml_tensor* v_v = ggml_view_3d(ctx, v_cache, head_dim, n_kv_heads, kv_size,
                                    sizeof(uint16_t) * head_dim, v_cache->nb[1], 0);
    ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3),
                                          ggml_permute(ctx, k_v, 0, 2, 1, 3),
                                          ggml_permute(ctx, v_v, 0, 2, 1, 3),
                                          kq_mask, 1.0f / std::sqrt(static_cast<float>(head_dim)), 0, 0);
    ggml_tensor* ffn_inp = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, q_dim, hidden),
                                                      ggml_reshape_2d(ctx, fa, q_dim, M)), inp);
    ggml_tensor* fn = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-6f),
                               ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
    ggml_tensor* sw = ggml_swiglu_split(ctx,
                                        ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, ffn), fn),
                                        ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, ffn), fn));
    ggml_tensor* inpL = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, ffn, hidden), sw), ffn_inp);
    ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, vocab),
                                       ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                                ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden)));
    ggml_build_forward_expand(gf, logits);

    ggml_tensor* padded = ggml_pad(ctx, logits, 0, 1, 0, 0);
    std::vector<ggml_tensor*> sampled_tokens;
    for (int s = 0; s < n_slots; ++s) {
        ggml_tensor* lseq = ggml_reshape_1d(ctx, ggml_view_1d(ctx, padded, vocab, 0), vocab);
        ggml_tensor* max_idx = ggml_argmax(ctx, lseq);
        ggml_tensor* max_lgt = ggml_get_rows(ctx, ggml_reshape_2d(ctx, lseq, 1, vocab), max_idx);
        ggml_tensor* curl = ggml_argmax(ctx, ggml_reshape_1d(ctx, max_lgt, 1));
        ggml_tensor* sampled = ggml_get_rows(ctx, ggml_reshape_2d(ctx, max_idx, 1, 1), curl);
        sampled_tokens.push_back(sampled);
        ggml_build_forward_expand(gf, sampled);
        ggml_build_forward_expand(gf, max_lgt);
        ggml_build_forward_expand(gf, max_idx);
    }

    MatchedLlmGraph matched;
    ASSERT_TRUE(match_transformer_llm_graph(gf, matched));
    ASSERT_TRUE(!matched.sampling_tail.valid);
    ASSERT_EQ(matched.sampled_rows.size(), static_cast<size_t>(n_slots));
    ASSERT_EQ(matched.sampled_rows[0].token_tensor, sampled_tokens[0]);
    ASSERT_EQ(matched.sampled_rows[n_slots - 1].token_tensor, sampled_tokens[n_slots - 1]);
    ASSERT_TRUE(!matched.has_unhandled_tail);

    ggml_free(ctx);
}

TEST_CASE(match_qwen4_hc_qsa_ple_gdn_topology) {
    // Pure GGML op topology test (zero model-name strings!): 2-layer synthetic qwen4exp graph:
    //   Layer 0: HC + PLE (IQ4_NL lazy table + CONV_2D_DW) + GDN (merged wqkv_z + merged ssm_beta_alpha_cat + sigmoid(z)) + MoE (IQ4_XS)
    //   Layer 1: HC + QSA (LIGHTNING_INDEXER + TOP_K + ggml_internal_top_k_rows + FLASH_ATTN_EXT) + MoE + HC Head + LM Head
    ggml_init_params p{128ULL * 1024ULL * 1024ULL, nullptr, true};
    ggml_context* ctx = ggml_init(p);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 8192, false);

    const int64_t H = 256, hc = 4, hc_dim = H * hc, hc_lr = 64;
    const int64_t n_heads = 4, n_kv_heads = 2, head_dim = 64, rot_dim = 64;
    const int64_t idx_heads = 2, idx_dim = 64, kpool = 4, n_pool = 8, n_new_g = 2, top_k_tok = 16;
    const int64_t gdn_nk = 2, gdn_nv = 4, gdn_hd = 128;
    const int64_t gdn_kdim = gdn_nk * gdn_hd, gdn_vdim = gdn_nv * gdn_hd, gdn_cdim = 2 * gdn_kdim + gdn_vdim;
    const int64_t n_exp = 8, top_k_exp = 2, ffn_exp = 256, ffn_shexp = 256;
    const int64_t ple_hd = 32, ple_nh = 8, ple_dim = ple_hd * ple_nh, ple_kern = 4, ple_dil = 3, ple_hist = (ple_kern - 1) * ple_dil;
    const int64_t kv_size = 64, vocab = 256, M = 4;

    auto build_hc_mix_node = [&](ggml_tensor* res_hc, bool with_inject, bool fused_pre,
                                 ggml_tensor*& out_inj) -> ggml_tensor* {
        ggml_tensor* w_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, hc);
        ggml_tensor* xn = ggml_mul(ctx, ggml_rms_norm(ctx, res_hc, 1e-6f), w_norm);
        xn = ggml_reshape_2d(ctx, xn, hc_dim, M);
        ggml_tensor* lo = nullptr;
        out_inj = nullptr;
        if (with_inject) {
            ggml_tensor* w_di = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hc_dim, hc_lr + hc);
            ggml_tensor* li = ggml_scale(ctx, ggml_mul_mat(ctx, w_di, xn), 1.0f / static_cast<float>(hc));
            lo = ggml_view_2d(ctx, li, hc_lr, M, li->nb[1], 0);
            out_inj = ggml_view_2d(ctx, li, hc, M, li->nb[1], ggml_row_size(li->type, hc_lr));
        } else {
            ggml_tensor* w_d = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hc_dim, hc_lr);
            lo = ggml_scale(ctx, ggml_mul_mat(ctx, w_d, xn), 1.0f / static_cast<float>(hc));
        }
        lo = ggml_silu(ctx, lo);
        ggml_tensor* w_u = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hc_lr, hc_dim);
        ggml_tensor* gate = ggml_mul_mat(ctx, w_u, lo);
        if (fused_pre) {
            return ggml_dsv4_hc_pre_gated(ctx,
                ggml_reshape_3d(ctx, xn, H, hc, M),
                ggml_reshape_3d(ctx, gate, H, hc, M), 1.0f / static_cast<float>(hc));
        }
        ggml_tensor* gated = ggml_reshape_3d(ctx, ggml_mul(ctx, xn, ggml_sigmoid(ctx, gate)), H, hc, M);
        ggml_tensor* acc = ggml_cont(ctx, ggml_view_2d(ctx, gated, H, M, ggml_row_size(gated->type, H) * hc, 0));
        for (int64_t s = 1; s < hc; ++s) {
            acc = ggml_add(ctx, acc, ggml_view_2d(ctx, gated, H, M,
                ggml_row_size(gated->type, H) * hc, ggml_row_size(gated->type, H) * s));
        }
        return ggml_scale(ctx, acc, 1.0f / static_cast<float>(hc));
    };

    auto build_hc_combine_node = [&](ggml_tensor* res_hc, ggml_tensor* blk_out, ggml_tensor* inj) -> ggml_tensor* {
        ggml_tensor* w = ggml_scale(ctx, ggml_sigmoid(ctx, inj), 2.0f);
        return ggml_dsv4_hc_post(ctx, blk_out, res_hc, w, nullptr);
    };

    auto build_moe_node = [&](ggml_tensor* cur, ggml_type exp_tp) -> ggml_tensor* {
        ggml_tensor* w_r = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, n_exp);
        ggml_tensor* logits = ggml_mul_mat(ctx, w_r, cur);
        ggml_tensor* probs = ggml_soft_max(ctx, logits);
        ggml_tensor* sel = ggml_top_k(ctx, probs, top_k_exp);
        ggml_tensor* weights = ggml_reshape_3d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_exp, M), sel), 1, top_k_exp, M);
        weights = ggml_div(ctx, weights, ggml_clamp(ctx, ggml_sum_rows(ctx, weights), 1e-6f, 1e9f));
        ggml_tensor* w_g = ggml_new_tensor_3d(ctx, exp_tp, H, ffn_exp, n_exp);
        ggml_tensor* w_u = ggml_new_tensor_3d(ctx, exp_tp, H, ffn_exp, n_exp);
        ggml_tensor* w_d = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, ffn_exp, H, n_exp);
        ggml_tensor* cur3 = ggml_reshape_3d(ctx, cur, H, 1, M);
        ggml_tensor* up = ggml_mul_mat_id(ctx, w_u, cur3, sel);
        ggml_tensor* gate = ggml_mul_mat_id(ctx, w_g, cur3, sel);
        ggml_tensor* sw = ggml_swiglu_split(ctx, gate, up);
        ggml_tensor* exps = ggml_mul_mat_id(ctx, w_d, sw, sel);
        exps = ggml_mul(ctx, exps, weights);
        ggml_tensor* acc = ggml_view_2d(ctx, exps, H, M, exps->nb[2], 0);
        for (int64_t e = 1; e < top_k_exp; ++e) {
            acc = ggml_add(ctx, acc, ggml_view_2d(ctx, exps, H, M, exps->nb[2], e * exps->nb[1]));
        }
        // Shared expert + sigmoid gate
        ggml_tensor* sg = ggml_sigmoid(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 1), cur));
        ggml_tensor* sh_sw = ggml_swiglu_split(ctx,
            ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, ffn_shexp), cur),
            ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, ffn_shexp), cur));
        ggml_tensor* sh_out = ggml_mul(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, ffn_shexp, H), sh_sw), sg);
        return ggml_add(ctx, acc, sh_out);
    };

    // Input tokens & embeddings
    ggml_tensor* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, vocab);
    ggml_tensor* inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
    ggml_tensor* inpL = ggml_get_rows(ctx, tok_embd, inp_tok);
    ggml_tensor* res_hc = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, inpL, H, 1, M), H, hc, M, 1);

    // PLE table (IQ4_NL lazy host) + PLE layer before Layer 0!
    ggml_tensor* ple_tbl = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ4_NL, ple_hd, 1024);
    ggml_tensor* ple_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ple_nh * M);
    ggml_tensor* ple_emb = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ple_tbl, ple_rows), ple_dim, M);
    {
        ggml_tensor* w_pk = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, ple_dim, hc_dim);
        ggml_tensor* w_pv = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, ple_dim, H);
        ggml_tensor* w_nk = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, hc);
        ggml_tensor* w_nq = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, hc);
        ggml_tensor* w_nc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, hc);
        ggml_tensor* w_cv = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, ple_kern, 1, hc_dim);
        ggml_tensor* ple_st = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ple_hist * hc_dim, 2);

        ggml_tensor* key = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_pk, ple_emb), H, hc, M), 1e-6f), w_nk);
        ggml_tensor* qry = ggml_mul(ctx, ggml_rms_norm(ctx, res_hc, 1e-6f), w_nq);
        ggml_tensor* val = ggml_mul_mat(ctx, w_pv, ple_emb);
        ggml_tensor* s = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, key, qry)), 1.0f / std::sqrt(static_cast<float>(H)));
        ggml_tensor* gate = ggml_sigmoid(ctx, ggml_mul(ctx, ggml_sgn(ctx, s), ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, s), 1e-6f, 1e9f))));
        ggml_tensor* gated = ggml_mul(ctx, ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, val, H, 1, M), H, hc, M, 1), gate);
        ggml_tensor* nrm = ggml_reshape_2d(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, gated, 1e-6f), w_nc), hc_dim, M);
        ggml_tensor* st_v = ggml_reshape_3d(ctx, ggml_view_2d(ctx, ple_st, ple_hist * hc_dim, 1, ple_st->nb[1], 0), ple_hist, hc_dim, 1);
        ggml_tensor* padded = ggml_concat(ctx, st_v, ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_3d(ctx, nrm, hc_dim, M, 1))), 0);
        ggml_tensor* y = ggml_conv_2d_dw_direct(ctx, ggml_reshape_4d(ctx, w_cv, ple_kern, 1, 1, hc_dim),
                                                ggml_reshape_4d(ctx, padded, padded->ne[0], 1, hc_dim, 1),
                                                1, 1, 0, 0, ple_dil, 1);
        ggml_tensor* cv_out = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_3d(ctx, y, M, hc_dim, 1)));
        ggml_tensor* delta = ggml_add(ctx, gated, ggml_reshape_3d(ctx, ggml_silu(ctx, cv_out), H, hc, M));
        res_hc = ggml_add(ctx, res_hc, delta);
    }

    // Layer 0: HC + GDN (merged wqkv_z + merged ssm_beta_alpha_cat + sigmoid(z)) + MoE (IQ4_XS)
    {
        ggml_tensor* a_inj = nullptr;
        ggml_tensor* cur = build_hc_mix_node(res_hc, true, true, a_inj);
        ggml_tensor* w_qkvz = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, gdn_cdim + gdn_vdim);
        ggml_tensor* qkvz = ggml_mul_mat(ctx, w_qkvz, cur);
        ggml_tensor* qkv_m = ggml_cont(ctx, ggml_view_2d(ctx, qkvz, gdn_cdim, M, qkvz->nb[1], 0));
        ggml_tensor* z_m = ggml_cont(ctx, ggml_view_2d(ctx, qkvz, gdn_vdim, M, qkvz->nb[1], ggml_row_size(qkvz->type, gdn_cdim)));
        ggml_tensor* w_ba = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, 2 * gdn_nv);
        ggml_tensor* ba = ggml_mul_mat(ctx, w_ba, cur);
        ggml_tensor* beta = ggml_sigmoid(ctx, ggml_view_2d(ctx, ba, gdn_nv, M, ba->nb[1], 0));
        ggml_tensor* alpha = ggml_view_2d(ctx, ba, gdn_nv, M, ba->nb[1], ggml_row_size(ba->type, gdn_nv));
        ggml_tensor* dt_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, gdn_nv);
        ggml_tensor* ssm_a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, gdn_nv);
        ggml_tensor* g = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt_b)), ssm_a);
        ggml_tensor* r_states = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * gdn_cdim, 2);
        ggml_tensor* s_states = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gdn_hd * gdn_hd * gdn_nv, 2);
        ggml_tensor* conv_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, gdn_cdim);
        ggml_tensor* conv_cat = ggml_concat(ctx,
            ggml_reshape_3d(ctx, ggml_view_2d(ctx, r_states, 3 * gdn_cdim, 1, r_states->nb[1], 0), 3, gdn_cdim, 1),
            ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_3d(ctx, qkv_m, gdn_cdim, M, 1))), 0);
        ggml_tensor* conv_y = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_cat, conv_w));
        ggml_tensor* q_g = ggml_l2_norm(ctx, ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, conv_y, gdn_kdim, M, conv_y->nb[1], 0)), gdn_hd, gdn_nk, M, 1), 1e-6f);
        ggml_tensor* k_g = ggml_l2_norm(ctx, ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, conv_y, gdn_kdim, M, conv_y->nb[1], ggml_row_size(conv_y->type, gdn_kdim))), gdn_hd, gdn_nk, M, 1), 1e-6f);
        ggml_tensor* v_g = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, conv_y, gdn_vdim, M, conv_y->nb[1], ggml_row_size(conv_y->type, 2 * gdn_kdim))), gdn_hd, gdn_nv, M, 1);
        ggml_tensor* gdn = ggml_gated_delta_net_ext(
            ctx, q_g, k_g, v_g,
            ggml_reshape_4d(ctx, g, 1, gdn_nv, M, 1),
            ggml_reshape_4d(ctx, beta, 1, gdn_nv, M, 1),
            ggml_reshape_4d(ctx, ggml_view_2d(ctx, s_states, gdn_hd * gdn_hd * gdn_nv, 1, s_states->nb[1], 0), gdn_hd, gdn_hd, gdn_nv, 1),
            nullptr, nullptr, nullptr, nullptr, false);
        ggml_tensor* gdn_out = ggml_view_3d(ctx, gdn, gdn_hd, gdn_nv, M,
                                            gdn_hd * sizeof(float), gdn_hd * gdn_nv * sizeof(float), 0);
        ggml_tensor* ssm_n = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, gdn_hd);
        // Qwen4 GDN output gate uses SIGMOID(z) instead of SILU(z)!
        ggml_tensor* gated_o = ggml_mul(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, gdn_out, 1e-6f), ssm_n),
                                        ggml_sigmoid(ctx, ggml_reshape_3d(ctx, z_m, gdn_hd, gdn_nv, M)));
        ggml_tensor* attn_out = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, gdn_vdim, H),
                                             ggml_reshape_2d(ctx, gated_o, gdn_vdim, M));
        res_hc = build_hc_combine_node(res_hc, attn_out, a_inj);
        ggml_tensor* f_inj = nullptr;
        ggml_tensor* ffn_in = build_hc_mix_node(res_hc, true, true, f_inj);
        ggml_tensor* ffn_out = build_moe_node(ffn_in, GGML_TYPE_IQ4_XS);
        res_hc = build_hc_combine_node(res_hc, ffn_out, f_inj);
    }

    // Layer 1: HC + QSA (Lightning Indexer + TopK + sel_rows + FLASH_ATTN_EXT) + MoE
    {
        ggml_tensor* a_inj = nullptr;
        ggml_tensor* cur = build_hc_mix_node(res_hc, true, true, a_inj);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * M);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);

        // QSA Compressed Indexer branch (exact raw|pooled 2-half idx_cache topology)
        ggml_tensor* idx_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2 * idx_dim, kv_size);
        ggml_tensor* idx_k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* new_pool_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_new_g);
        ggml_tensor* new_pool_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_new_g);
        ggml_tensor* new_pool_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_new_g);
        ggml_tensor* pool_cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool);
        ggml_tensor* pool_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_pool);
        ggml_tensor* pool_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_pool, M);
        ggml_tensor* tail_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool - 1, M);

        ggml_tensor* w_iq = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, idx_heads * idx_dim);
        ggml_tensor* w_ik = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, idx_dim);
        ggml_tensor* w_iqn = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, idx_dim);
        ggml_tensor* w_ikn = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, idx_dim);

        int sections[4] = {11, 11, 10, 0};
        ggml_tensor* k_raw = ggml_mul_mat(ctx, w_ik, cur);
        ggml_tensor* pzero = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, idx_dim, M), 0.0f);
        ggml_tensor* packed_k = ggml_reshape_3d(ctx, ggml_concat(ctx, k_raw, pzero, 0), 2 * idx_dim, 1, M);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, idx_cache, ggml_reshape_2d(ctx, packed_k, 2 * idx_dim, M), idx_k_idxs));

        ggml_tensor* idx_raw_v = ggml_view_2d(ctx, idx_cache, idx_dim, kv_size, idx_cache->nb[1], 0);
        ggml_tensor* idx_pool_v = ggml_view_2d(ctx, idx_cache, idx_dim, kv_size, idx_cache->nb[1], idx_dim * sizeof(uint16_t));
        ggml_tensor* pool_rows = ggml_reshape_3d(ctx, ggml_get_rows(ctx, idx_raw_v, ggml_reshape_1d(ctx, new_pool_idxs, kpool * n_new_g)), idx_dim, kpool, n_new_g);
        ggml_tensor* pooled = nullptr;
        for (int64_t j = 0; j < kpool; ++j) {
            ggml_tensor* sl = ggml_view_2d(ctx, pool_rows, idx_dim, n_new_g, pool_rows->nb[2], j * pool_rows->nb[1]);
            pooled = pooled ? ggml_add(ctx, pooled, sl) : ggml_cont(ctx, sl);
        }
        pooled = ggml_scale(ctx, pooled, 1.0f / static_cast<float>(kpool));
        pooled = ggml_mul(ctx, ggml_rms_norm(ctx, pooled, 1e-6f), w_ikn);
        pooled = ggml_rope_multi(ctx, ggml_reshape_3d(ctx, pooled, idx_dim, 1, n_new_g), new_pool_pos, nullptr, rot_dim, sections, GGML_ROPE_TYPE_IMROPE, 0, 1000000.0f, 1, 0, 1, 32, 1);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, idx_pool_v, ggml_reshape_2d(ctx, pooled, idx_dim, n_new_g), new_pool_rep));

        ggml_tensor* q_idx = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_iq, cur), idx_dim, idx_heads, M), 1e-6f), w_iqn);
        q_idx = ggml_rope_multi(ctx, q_idx, inp_pos, nullptr, rot_dim, sections, GGML_ROPE_TYPE_IMROPE, 0, 1000000.0f, 1, 0, 1, 32, 1);
        ggml_tensor* k_pool = ggml_reshape_3d(ctx, ggml_get_rows(ctx, idx_pool_v, pool_cells), idx_dim, 1, n_pool);
        ggml_tensor* idx_w = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, idx_heads, M),
                                       1.0f / std::sqrt(static_cast<float>(idx_dim)));
        ggml_tensor* score = ggml_lightning_indexer(ctx, q_idx, k_pool, idx_w, pool_mask);
        ggml_tensor* top_k = ggml_top_k(ctx, score, top_k_tok / kpool);
        ggml_tensor* args[] = { top_k, score, pool_idxs, tail_idxs };
        ggml_tensor* sel_rows = ggml_custom_4d(ctx, GGML_TYPE_I32, top_k_tok + kpool - 1, 1, 1, 1, args, 4,
                                               nullptr, GGML_N_TASKS_MAX, const_cast<char*>("ggml_internal_top_k_rows"));
        ggml_tensor* sel_mask = ggml_custom_4d(ctx, GGML_TYPE_F16, top_k_tok + kpool - 1, M, 1, 1, args, 4,
                                               nullptr, GGML_N_TASKS_MAX, const_cast<char*>("ggml_internal_top_k_rows"));

        // Gated Full Attention consuming sel_mask & sel_rows!
        ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, n_heads * head_dim * 2);
        ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, n_kv_heads * head_dim);
        ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, n_kv_heads * head_dim);
        ggml_tensor* qfull = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, cur), head_dim * 2, n_heads, M);
        ggml_tensor* Q = ggml_cont(ctx, ggml_view_3d(ctx, qfull, head_dim, n_heads, M, qfull->nb[1], qfull->nb[2], 0));
        ggml_tensor* Qg = ggml_sigmoid(ctx, ggml_cont(ctx, ggml_view_3d(ctx, qfull, head_dim, n_heads, M, qfull->nb[1], qfull->nb[2], head_dim * sizeof(float))));
        Q = ggml_mul(ctx, ggml_rms_norm(ctx, Q, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim));
        ggml_tensor* K = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, cur), head_dim, n_kv_heads, M), 1e-6f),
                                  ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim));
        ggml_tensor* V = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wv, cur), head_dim, n_kv_heads, M);
        Q = ggml_rope_multi(ctx, Q, inp_pos, nullptr, rot_dim, sections, GGML_ROPE_TYPE_IMROPE, 0, 1000000.0f, 1, 0, 1, 32, 1);
        K = ggml_rope_multi(ctx, K, inp_pos, nullptr, rot_dim, sections, GGML_ROPE_TYPE_IMROPE, 0, 1000000.0f, 1, 0, 1, 32, 1);

        ggml_tensor* k_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv_heads * head_dim, kv_size);
        ggml_tensor* v_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv_heads * head_dim, kv_size);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, ggml_view_2d(ctx, K, n_kv_heads * head_dim, M, K->nb[2], 0), k_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, ggml_view_2d(ctx, V, n_kv_heads * head_dim, M, V->nb[2], 0), k_idxs));
        ggml_tensor* kv_k = ggml_view_3d(ctx, k_cache, head_dim, n_kv_heads, kv_size, sizeof(uint16_t) * head_dim, k_cache->nb[1], 0);
        ggml_tensor* kv_v = ggml_view_3d(ctx, v_cache, head_dim, n_kv_heads, kv_size, sizeof(uint16_t) * head_dim, v_cache->nb[1], 0);
        ggml_tensor* fa = ggml_flash_attn_ext_rows(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3),
                                                   ggml_permute(ctx, kv_k, 0, 2, 1, 3),
                                                   ggml_permute(ctx, kv_v, 0, 2, 1, 3),
                                                   sel_mask, sel_rows,
                                                   1.0f / std::sqrt(static_cast<float>(head_dim)), 0, 0);
        ggml_tensor* fa_g = ggml_mul(ctx, ggml_reshape_2d(ctx, fa, n_heads * head_dim, M),
                                     ggml_reshape_2d(ctx, Qg, n_heads * head_dim, M));
        ggml_tensor* attn_out = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_heads * head_dim, H), fa_g);
        res_hc = build_hc_combine_node(res_hc, attn_out, a_inj);
        ggml_tensor* f_inj = nullptr;
        ggml_tensor* ffn_in = build_hc_mix_node(res_hc, true, true, f_inj);
        ggml_tensor* ffn_out = build_moe_node(ffn_in, GGML_TYPE_Q4_K);
        res_hc = build_hc_combine_node(res_hc, ffn_out, f_inj);
    }

    // HC Head Mixer (unfused decomposed path) + LM Head
    ggml_tensor* head_inj = nullptr;
    ggml_tensor* head_cur = build_hc_mix_node(res_hc, false, false, head_inj);
    ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, vocab), head_cur);
    ggml_build_forward_expand(gf, logits);

    MatchedLlmGraph m;
    ASSERT_TRUE(match_transformer_llm_graph(gf, m));
    ASSERT_TRUE(m.has_hc);
    ASSERT_EQ(m.hc_mult, 4u);
    ASSERT_EQ(m.hc_low_rank, 64u);
    ASSERT_TRUE(m.hc_head.active);
    ASSERT_TRUE(m.has_ple);
    ASSERT_EQ(m.ple_n_heads, static_cast<uint32_t>(ple_nh));
    ASSERT_EQ(m.ple_head_dim, static_cast<uint32_t>(ple_hd));
    ASSERT_TRUE(m.has_moe);
    ASSERT_TRUE(m.has_fused_get_rows);
    ASSERT_EQ(m.layers.size(), static_cast<size_t>(2));
    // Layer 0: PLE + GDN (merged wqkv_z & ssm_beta_alpha_cat & sigmoid gate) + IQ4_XS MoE
    ASSERT_TRUE(m.layers[0].ple.active);
    ASSERT_EQ(m.layers[0].ple.conv_kernel, 4u);
    ASSERT_EQ(m.layers[0].ple.conv_dilation, 3u);
    ASSERT_TRUE(m.layers[0].is_gdn);
    ASSERT_TRUE(m.layers[0].gdn_wqkv_z != nullptr);
    ASSERT_TRUE(m.layers[0].gdn_wbeta_alpha != nullptr);
    ASSERT_TRUE(m.layers[0].gdn_output_gate_sigmoid);
    ASSERT_TRUE(m.layers[0].is_moe);
    // Layer 1: QSA Compressed Indexer + Gated FA + MoE
    ASSERT_TRUE(!m.layers[1].is_gdn);
    ASSERT_TRUE(m.layers[1].qsa.active);
    ASSERT_EQ(m.layers[1].qsa.idx_n_heads, static_cast<uint32_t>(idx_heads));
    ASSERT_EQ(m.layers[1].qsa.idx_head_dim, static_cast<uint32_t>(idx_dim));
    ASSERT_EQ(m.layers[1].qsa.kpool, static_cast<uint32_t>(kpool));
    ASSERT_EQ(m.layers[1].qsa.top_k_tokens, static_cast<uint32_t>(top_k_tok));
    ASSERT_TRUE(m.layers[1].attn_output_gate);
    ASSERT_TRUE(m.layers[1].k_cache_view != nullptr);
    ASSERT_EQ(m.layers[1].k_cache_view->ne[1], kv_size);
    ASSERT_TRUE(m.ple_table_w != nullptr);

    ggml_free(ctx);
}

TEST_CASE(sampling_prefix_matches_full_sort) {
    std::vector<float> x(983), bias(37), delta(x.size()), values, scores;
    std::vector<int32_t> ids(37), expected(x.size()), order;
    for (int round = 0; round < 32; ++round) {
        for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>((i * 31 + round) % 41);
        std::fill(delta.begin(), delta.end(), 0.0f);
        for (size_t i = 0; i < ids.size(); ++i) {
            ids[i] = static_cast<int32_t>(((i % 24) * 53 + round * 97) % x.size());
            bias[i] = i % 6 == 0 ? -INFINITY : static_cast<float>(i) - 9;
            delta[ids[i]] = bias[i];
        }
        for (bool pad : {false, true}) {
            auto score = [&](int a) { return (pad ? 0.0f : x[a]) + delta[a]; };
            std::iota(expected.begin(), expected.end(), 0);
            std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return score(a) > score(b); });
            for (int k : {1, 2, 16, 40, 128}) {
                std::vector<int32_t> best(x.size());
                std::iota(best.begin(), best.end(), 0);
                auto read = [&](int a) { return pad ? 0.0f : x[a]; };
                std::stable_sort(best.begin(), best.end(), [&](int a, int b) { return read(a) > read(b); });
                best.resize(k + ids.size());
                std::vector<int32_t> merged;
                std::vector<float> changed;
                ASSERT_TRUE(detail::SamplingPrefix::merge(x.size(), k, best, bias.data(), ids.data(),
                                                          ids.size(), read, merged, changed));
                ASSERT_TRUE(detail::SamplingPrefix::select(pad ? nullptr : x.data(), x.size(), k,
                            bias.data(), ids.data(), ids.size(), order, values, scores));
                ASSERT_TRUE(merged == order && values == changed);
                for (int j = 0; j < k; ++j) {
                    ASSERT_EQ(order[j], expected[j]);
                    ASSERT_EQ(values[j], score(expected[j]));
                }
            }
        }
    }
}

TEST_CASE(sampling_prefix_bias_and_padding) {
    using Plan = detail::SamplingPrefix;
    const float logits[] = {4, 3, 2, 1};
    const float bias[] = {-10, 8, 1, 2};
    const int32_t ids[] = {0, 2, 2, 3};
    std::vector<int32_t> order;
    std::vector<float> values, scores;
    ASSERT_TRUE(Plan::select(logits, 4, 3, bias, ids, 4, order, values, scores));
    for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(order[i], i + 1);
        ASSERT_EQ(values[i], 3.0f);
    }
    ASSERT_TRUE(Plan::select(nullptr, 4, 1, bias, ids, 4, order, values, scores));
    ASSERT_EQ(order[0], 3);
    ASSERT_EQ(values[0], 2.0f);
    int32_t outside = 4;
    ASSERT_TRUE(!Plan::select(logits, 4, 1, bias, &outside, 1, order, values, scores));

    std::vector<uint8_t> arena(2 << 20);
    auto* ctx = ggml_init({arena.size(), arena.data(), true});
    ASSERT_TRUE(ctx != nullptr);
    auto* graph = ggml_new_graph(ctx);
    auto* src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 2);
    auto* pad = ggml_pad(ctx, src, 0, 1, 0, 0);
    ggml_tensor* extra = nullptr;
    for (int r : {1, 0, 2}) {
        auto* view = ggml_view_1d(ctx, pad, 128, r * pad->nb[1]);
        auto* buf = ggml_reshape_2d(ctx, ggml_fill(ctx, view, 0.0f), 1, 128);
        auto* delta = ggml_set_rows(ctx, buf, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 3),
                                    ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3));
        auto* add = ggml_add(ctx, view, ggml_reshape_1d(ctx, delta, 128));
        auto* row = ggml_reshape_1d(ctx, add, 128);
        auto* top = ggml_top_k(ctx, row, 4);
        ggml_build_forward_expand(graph, ggml_reshape_1d(ctx, top, 4));
        ggml_build_forward_expand(graph, ggml_get_rows(ctx, ggml_reshape_2d(ctx, row, 1, 128), top));
        extra = add;
    }
    auto plan = Plan::match(graph, 0, src);
    ASSERT_EQ(plan.rows.size(), 3u);
    ASSERT_EQ(plan.rows[0].index, 1u);
    ASSERT_EQ(plan.rows[1].index, 0u);
    ASSERT_EQ(plan.rows[2].index, 2u);
    ggml_build_forward_expand(graph, ggml_soft_max(ctx, extra));
    ASSERT_TRUE(Plan::match(graph, 0, src).rows.empty());
    ggml_free(ctx);
}

TEST_CASE(match_pooling_embedding_rerank_bf16_and_f16_vit) {
    // 1. Embedding (LAST pooling) + Reranker (RANK pooling with small cls_out + SOFT_MAX) + mixed BF16 attention weights!
    const int H = 1024, ffn = 3072, n_heads = 16, n_kv_heads = 8, D = 128, M = 4, max_seq = 64;
    auto build_pooling_graph = [&](ggml_context* ctx, bool is_rank, bool bf16_attn, ggml_tensor*& out_norm) {
        ggml_tensor* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, 1024);
        ggml_tensor* inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* cur = ggml_get_rows(ctx, tok_embd, inp_tokens);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* kq_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, max_seq, M);

        const ggml_type attn_tp = bf16_attn ? GGML_TYPE_BF16 : GGML_TYPE_Q8_0;
        ggml_tensor* attn_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* ffn_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* wq = ggml_new_tensor_2d(ctx, attn_tp, H, n_heads * D);
        ggml_tensor* wk = ggml_new_tensor_2d(ctx, attn_tp, H, n_kv_heads * D);
        ggml_tensor* wv = ggml_new_tensor_2d(ctx, attn_tp, H, n_kv_heads * D);
        ggml_tensor* wo = ggml_new_tensor_2d(ctx, attn_tp, n_heads * D, H);
        ggml_tensor* w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, ffn);
        ggml_tensor* w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, ffn);
        ggml_tensor* w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ffn, H);
        ggml_tensor* k_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, max_seq, n_kv_heads);
        ggml_tensor* v_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, max_seq, n_kv_heads);

        ggml_tensor* inpSA = cur;
        ggml_tensor* norm = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), attn_norm_w);
        ggml_tensor* Q = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, norm), D, n_heads, M),
                                       inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor* K = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, norm), D, n_kv_heads, M),
                                       inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor* V = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wv, norm), D, n_kv_heads, M);
        ggml_tensor* k_set = ggml_set_rows(ctx, k_cache, ggml_permute(ctx, K, 0, 2, 1, 3), k_idxs);
        ggml_tensor* v_set = ggml_set_rows(ctx, v_cache, ggml_permute(ctx, V, 0, 2, 1, 3), k_idxs);
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3), k_cache, v_cache,
                                              kq_mask, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
        ggml_tensor* attn_out = ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, n_heads * D, M));
        ggml_tensor* res1 = ggml_add(ctx, attn_out, inpSA);
        ggml_tensor* fnorm = ggml_mul(ctx, ggml_rms_norm(ctx, res1, 1e-6f), ffn_norm_w);
        ggml_tensor* ffn_out = ggml_mul_mat(ctx, w_down,
                                            ggml_swiglu_split(ctx, ggml_mul_mat(ctx, w_gate, fnorm),
                                                              ggml_mul_mat(ctx, w_up, fnorm)));
        ggml_tensor* res2 = ggml_add(ctx, ffn_out, res1);
        ggml_tensor* out_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, res2, 1e-6f), out_norm_w);

        ggml_tensor* inp_cls = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor* pooled = ggml_get_rows(ctx, out_norm, inp_cls);
        ggml_tensor* tail = pooled;
        if (is_rank) {
            ggml_tensor* cls_out_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, 2);
            tail = ggml_soft_max(ctx, ggml_mul_mat(ctx, cls_out_w, pooled));
        }

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_build_forward_expand(gf, k_set);
        ggml_build_forward_expand(gf, v_set);
        ggml_build_forward_expand(gf, tail);
        return gf;
    };

    // Case A: LAST pooling with BF16 attention + Q8_0 FFN (WeMM-0.9B pattern)
    {
        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ggml_tensor* out_norm = nullptr;
        ggml_cgraph* gf = build_pooling_graph(ctx, /*is_rank=*/false, /*bf16_attn=*/true, out_norm);
        MatchedLlmGraph m;
        ASSERT_TRUE(match_transformer_llm_graph(gf, m));
        ASSERT_TRUE(m.has_output_norm);
        ASSERT_TRUE(m.embedding_output);
        ASSERT_TRUE(!m.has_lm_head);
        ASSERT_EQ(m.output_norm_tensor, out_norm);
        ASSERT_EQ(m.layers.size(), static_cast<size_t>(1));
        ASSERT_EQ(m.layers[0].wq->type, GGML_TYPE_BF16);
        ASSERT_EQ(m.n_outputs, static_cast<uint32_t>(M));
        ASSERT_TRUE(m.last_node_idx < ggml_graph_n_nodes(gf) - 1);
        ggml_free(ctx);
    }

    // Case B: RANK pooling with Q8_0 cls_out [1024, 2] + SOFT_MAX (Qwen3-Reranker-0.6B pattern)
    {
        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ggml_tensor* out_norm = nullptr;
        ggml_cgraph* gf = build_pooling_graph(ctx, /*is_rank=*/true, /*bf16_attn=*/false, out_norm);
        MatchedLlmGraph m;
        ASSERT_TRUE(match_transformer_llm_graph(gf, m));
        ASSERT_TRUE(m.has_output_norm);
        ASSERT_TRUE(m.embedding_output);
        ASSERT_TRUE(!m.has_lm_head);
        ASSERT_EQ(m.output_norm_tensor, out_norm);
        ASSERT_EQ(m.layers.size(), static_cast<size_t>(1));
        ASSERT_EQ(m.n_outputs, static_cast<uint32_t>(M));
        ASSERT_TRUE(m.last_node_idx < ggml_graph_n_nodes(gf) - 1);
        ggml_free(ctx);
    }

    // Case C: JIT layer emission with mixed BF16 attention (bits=16) + Q8_0 FFN verifies LMEM & Weight patches!
    {
        TransformerLayerConfig cfg;
        cfg.M = 4;
        cfg.kv_bucket = 64;
        cfg.max_seq = 128;
        cfg.hidden_size = 1024;
        cfg.ffn_size = 3072;
        cfg.n_heads = 16;
        cfg.n_kv_heads = 8;
        cfg.head_dim = 128;
        cfg.rotary_dim = 128;
        cfg.quant.q_bits = 16;
        cfg.quant.k_bits = 16;
        cfg.quant.v_bits = 16;
        cfg.quant.o_bits = 16;
        cfg.quant.gate_bits = 8;
        cfg.quant.up_bits = 8;
        cfg.quant.down_bits = 8;
        cfg.quant.group_size = 32;
        cfg.use_multi_proj = true;
        cfg.use_fused_swiglu = true;
        cfg.neuron = plan_neuron_layout(cfg.M, cfg.hidden_size, cfg.ffn_size,
                                        cfg.n_heads, cfg.n_kv_heads, cfg.head_dim,
                                        false, 0, 0, 0, false);
        cfg.rope_mask = plan_rope_mask_layout(cfg.M, cfg.rotary_dim, cfg.kv_bucket);
        auto cmd = jit_transformer_layer_4core(cfg);
        ASSERT_TRUE(cmd.core(0).bdc_cmd_count() > 0);
        LayerWeightOffsets woff;
        woff.q_w = 0x1000; woff.k_w = 0x2000; woff.v_w = 0x3000; woff.o_w = 0x4000;
        size_t patched = patch_layer_cmd_buffer(cmd, woff, 0, 0);
        ASSERT_TRUE(patched > 0);
    }

    // Case D: F16 ViT block + 2x2 spatial merger matches match_vision_vit_graph (WeMM mmproj.gguf pattern)
    {
        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        const int S = 16, VH = 768, VFFN = 3072, VH_N = 12, VD = 64, PROJ = 1024;
        ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, VH, S);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S * 4);
        ggml_tensor* ln1_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
        ggml_tensor* ln1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
        ggml_tensor* qkv_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, VH, VH * 3);
        ggml_tensor* qkv_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH * 3);
        ggml_tensor* o_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, VH, VH);
        ggml_tensor* o_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
        ggml_tensor* ln2_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
        ggml_tensor* ln2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
        ggml_tensor* fc1_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, VH, VFFN);
        ggml_tensor* fc1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VFFN);
        ggml_tensor* fc2_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, VFFN, VH);
        ggml_tensor* fc2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);

        ggml_tensor* n1 = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, inp, 1e-6f), ln1_w), ln1_b);
        ggml_tensor* qkv = ggml_add(ctx, ggml_mul_mat(ctx, qkv_w, n1), qkv_b);
        ggml_tensor* Q = ggml_view_3d(ctx, qkv, VD, VH_N, S, VD * 4, VH * 3 * 4, 0);
        ggml_tensor* K = ggml_view_3d(ctx, qkv, VD, VH_N, S, VD * 4, VH * 3 * 4, VH * 4);
        ggml_tensor* V = ggml_view_3d(ctx, qkv, VD, VH_N, S, VD * 4, VH * 3 * 4, VH * 2 * 4);
        int sections[4] = {16, 16, 0, 0};
        Q = ggml_rope_multi(ctx, Q, inp_pos, nullptr, VD, sections, GGML_ROPE_TYPE_VISION, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        K = ggml_rope_multi(ctx, K, inp_pos, nullptr, VD, sections, GGML_ROPE_TYPE_VISION, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3),
                                              ggml_permute(ctx, K, 0, 2, 1, 3),
                                              ggml_permute(ctx, V, 0, 2, 1, 3),
                                              nullptr, 1.0f / std::sqrt(static_cast<float>(VD)), 0.0f, 0.0f);
        ggml_tensor* ao = ggml_add(ctx, ggml_mul_mat(ctx, o_w, ggml_reshape_2d(ctx, fa, VH, S)), o_b);
        ggml_tensor* r1 = ggml_add(ctx, ao, inp);
        ggml_tensor* n2 = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, r1, 1e-6f), ln2_w), ln2_b);
        ggml_tensor* f1 = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, fc1_w, n2), fc1_b));
        ggml_tensor* f2 = ggml_add(ctx, ggml_mul_mat(ctx, fc2_w, f1), fc2_b);
        ggml_tensor* r2 = ggml_add(ctx, f2, r1);
        ggml_tensor* pln_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
        ggml_tensor* pln_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
        ggml_tensor* pln = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, r2, 1e-6f), pln_w), pln_b);
        ggml_tensor* merged = ggml_reshape_2d(ctx, pln, VH * 4, S / 4);
        ggml_tensor* mm0_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, VH * 4, VH * 4);
        ggml_tensor* mm0_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH * 4);
        ggml_tensor* mm1_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, VH * 4, PROJ);
        ggml_tensor* mm1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, PROJ);
        ggml_tensor* out = ggml_add(ctx, ggml_mul_mat(ctx, mm1_w,
                                    ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, mm0_w, merged), mm0_b))), mm1_b);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_build_forward_expand(gf, out);

        MatchedVitGraph mv;
        ASSERT_TRUE(match_vision_vit_graph(gf, mv));
        ASSERT_EQ(mv.layers.size(), static_cast<size_t>(1));
        ASSERT_EQ(mv.layers[0].qkv_w->type, GGML_TYPE_F16);
        ASSERT_TRUE(mv.has_merger);
        ASSERT_EQ(mv.mm0_w->type, GGML_TYPE_F16);
        ASSERT_EQ(mv.projection_dim, static_cast<uint32_t>(PROJ));
        const auto key = mv.structural_hash;
        for (auto* t : {o_w, fc2_w, mm1_w}) {
            t->type = GGML_TYPE_BF16;
            MatchedVitGraph changed;
            ASSERT_TRUE(match_vision_vit_graph(gf, changed));
            ASSERT_TRUE(key != changed.structural_hash);
            t->type = GGML_TYPE_F16;
        }
        ggml_free(ctx);
    }
}

TEST_CASE(match_unaligned_lm_head_separate_attn_gate_mixed_moe_and_vision_segments) {
    // 1. Unaligned lm_head (vocab=190, 270) matched BOTH without and with backend sampling,
    //    combined with separate attention output gate projection AND mixed leading Dense + Sparse MoE (top_k=16, E=160)
    for (int vocab : {190, 270}) {
        for (bool with_sampling : {false, true}) {
            const int H = 512, dense_ffn = 1024, exp_ffn = 256, E = 160, top_k = 16;
            const int NH = 8, NKV = 2, D = 64, M = 1, max_seq = 64;
            std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
            ggml_init_params p{mem.size(), mem.data(), true};
            ggml_context* ctx = ggml_init(p);

            ggml_tensor* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, vocab);
            ggml_tensor* inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
            ggml_tensor* cur = ggml_get_rows(ctx, tok_embd, inp_tokens);
            ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
            ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
            ggml_tensor* kq_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, max_seq, M);
            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);

            for (int il = 0; il < 2; ++il) {
                ggml_tensor* inpSA = cur;
                ggml_tensor* attn_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
                ggml_tensor* norm = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), attn_norm_w);

                ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, NH * D);
                ggml_tensor* wgate_a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, NH * D);
                ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, NKV * D);
                ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, NKV * D);
                ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, NH * D, H);

                ggml_tensor* Q = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, norm), D, NH, M),
                                               inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
                ggml_tensor* K = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, norm), D, NKV, M),
                                               inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
                ggml_tensor* V = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wv, norm), D, NKV, M);
                ggml_tensor* k_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, max_seq, NKV);
                ggml_tensor* v_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, max_seq, NKV);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, ggml_permute(ctx, K, 0, 2, 1, 3), k_idxs));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, ggml_permute(ctx, V, 0, 2, 1, 3), k_idxs));

                ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3), k_cache, v_cache,
                                                      kq_mask, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
                ggml_tensor* fa_2d = ggml_reshape_2d(ctx, fa, NH * D, M);
                // Separate attention output gate projection: gate = sigmoid(mul_mat(w_attn_gate, norm))
                ggml_tensor* ag = ggml_sigmoid(ctx, ggml_mul_mat(ctx, wgate_a, norm));
                ggml_tensor* fa_gated = ggml_mul(ctx, fa_2d, ag);
                ggml_tensor* ao = ggml_mul_mat(ctx, wo, fa_gated);
                ggml_tensor* res1 = ggml_add(ctx, ao, inpSA);

                ggml_tensor* ffn_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
                ggml_tensor* fnorm = ggml_mul(ctx, ggml_rms_norm(ctx, res1, 1e-6f), ffn_norm_w);
                ggml_tensor* ffn_out = nullptr;
                if (il == 0) {
                    // Layer 0: Dense SwiGLU
                    ggml_tensor* wg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, dense_ffn);
                    ggml_tensor* wu = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, dense_ffn);
                    ggml_tensor* wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, dense_ffn, H);
                    ffn_out = ggml_mul_mat(ctx, wd, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, fnorm),
                                                                      ggml_mul_mat(ctx, wu, fnorm)));
                } else {
                    // Layer 1: Sparse MoE (E=160, top_k=16, Sigmoid + exp_probs_b + scale=3.66 + ungated shared expert)
                    ggml_tensor* gate_inp_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, E);
                    ggml_tensor* exp_probs_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
                    ggml_tensor* logits_e = ggml_mul_mat(ctx, gate_inp_w, fnorm);
                    ggml_tensor* probs = ggml_sigmoid(ctx, logits_e);
                    ggml_tensor* sel_p = ggml_add(ctx, probs, exp_probs_b);
                    ggml_tensor* sel_e = ggml_view_2d(ctx, ggml_argsort(ctx, sel_p, GGML_SORT_ORDER_DESC),
                                                      top_k, M, sel_p->nb[1], 0);
                    ggml_tensor* w_sel = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, E, M), sel_e);
                    ggml_tensor* w_norm = ggml_div(ctx, w_sel, ggml_clamp(ctx, ggml_sum_rows(ctx, w_sel), 1e-6f, INFINITY));
                    w_norm = ggml_scale(ctx, w_norm, 3.66f);

                    ggml_tensor* ge = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, H, exp_ffn, E);
                    ggml_tensor* ue = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, H, exp_ffn, E);
                    ggml_tensor* de = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, exp_ffn, H, E);
                    ggml_tensor* up_m = ggml_mul_mat_id(ctx, ue, ggml_reshape_3d(ctx, fnorm, H, 1, M), sel_e);
                    ggml_tensor* ga_m = ggml_mul_mat_id(ctx, ge, ggml_reshape_3d(ctx, fnorm, H, 1, M), sel_e);
                    ggml_tensor* sw_m = ggml_swiglu_split(ctx, ga_m, up_m);
                    ggml_tensor* dn_m = ggml_mul_mat_id(ctx, de, sw_m, sel_e);
                    ggml_tensor* wm = ggml_mul(ctx, dn_m, ggml_reshape_3d(ctx, w_norm, 1, top_k, M));
                    ggml_tensor* moe_sum = nullptr;
                    for (int k = 0; k < top_k; ++k) {
                        ggml_tensor* sl = ggml_view_2d(ctx, wm, H, M, wm->nb[2], k * wm->nb[1]);
                        moe_sum = moe_sum ? ggml_add(ctx, moe_sum, sl) : sl;
                    }
                    // Ungated shared expert
                    ggml_tensor* sge = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, exp_ffn);
                    ggml_tensor* sue = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, exp_ffn);
                    ggml_tensor* sde = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, exp_ffn, H);
                    ggml_tensor* shexp = ggml_mul_mat(ctx, sde, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, sge, fnorm),
                                                                                  ggml_mul_mat(ctx, sue, fnorm)));
                    ffn_out = ggml_add(ctx, moe_sum, shexp);
                }
                cur = ggml_add(ctx, ffn_out, res1);
            }

            ggml_tensor* out_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), out_norm_w);
            ggml_tensor* lm_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, vocab);
            ggml_tensor* logits = ggml_mul_mat(ctx, lm_w, out_norm);
            ggml_tensor* out_leaf = logits;
            if (with_sampling) {
                out_leaf = ggml_argmax(ctx, logits);
            }
            ggml_build_forward_expand(gf, out_leaf);

            MatchedLlmGraph m;
            ASSERT_TRUE(match_transformer_llm_graph(gf, m));
            ASSERT_TRUE(m.has_lm_head);
            ASSERT_EQ(m.vocab_size, static_cast<uint32_t>(vocab));
            ASSERT_EQ(m.layers.size(), static_cast<size_t>(2));
            ASSERT_TRUE(m.has_moe);
            // Layer 0: Dense + separate attn_gate
            ASSERT_TRUE(!m.layers[0].is_moe);
            ASSERT_TRUE(m.layers[0].attn_output_gate);
            ASSERT_TRUE(m.layers[0].attn_gate_w != nullptr);
            // Layer 1: Sparse MoE (top_k=16, E=160) + separate attn_gate + shared expert
            ASSERT_TRUE(m.layers[1].is_moe);
            ASSERT_TRUE(m.layers[1].attn_output_gate);
            ASSERT_TRUE(m.layers[1].attn_gate_w != nullptr);
            ASSERT_EQ(m.layers[1].moe.n_experts, static_cast<uint32_t>(E));
            ASSERT_EQ(m.layers[1].moe.top_k, static_cast<uint32_t>(top_k));
            ASSERT_TRUE(m.layers[1].moe.gating_func == MoeGatingFunc::Sigmoid);
            ASSERT_TRUE(m.layers[1].moe.exp_probs_b != nullptr);
            ASSERT_NEAR(m.layers[1].moe.weights_scale, 3.66f, 1e-4f);
            ASSERT_TRUE(m.layers[1].moe.has_shared_expert);
            ASSERT_TRUE(m.layers[1].moe.shexp_gate_inp_w == nullptr);
            if (with_sampling) {
                ASSERT_TRUE(m.sampling_tail.valid);
            }
            ggml_free(ctx);
        }
    }

    // 2. Multi-stage non-RoPE separate-QKV ViT + mid VisionMlp (with residual) + tail VisionMlp (GELU_ERF)
    {
        const int VH = 512, VFFN = 1024, NH = 8, D = 64, S0 = 64, S1 = 16, PROJ = 256;
        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);

        auto add_non_rope_vit_block = [&](ggml_tensor* x, int S) -> ggml_tensor* {
            ggml_tensor* ln1_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
            ggml_tensor* ln1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
            ggml_tensor* n1 = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-6f), ln1_w), ln1_b);
            ggml_tensor* qw = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, VH, VH);
            ggml_tensor* qb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
            ggml_tensor* kw = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, VH, VH);
            ggml_tensor* kb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
            ggml_tensor* vw = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, VH, VH);
            ggml_tensor* vb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
            ggml_tensor* ow = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, VH, VH);
            ggml_tensor* ob = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
            ggml_tensor* Q = ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, qw, n1), qb), D, NH, S);
            ggml_tensor* K = ggml_cast(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, kw, n1), kb), D, NH, S), GGML_TYPE_F16);
            ggml_tensor* V = ggml_cast(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, vw, n1), vb), D, NH, S), GGML_TYPE_F16);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3),
                                                  ggml_permute(ctx, K, 0, 2, 1, 3),
                                                  ggml_permute(ctx, V, 0, 2, 1, 3),
                                                  nullptr, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
            ggml_tensor* ao = ggml_add(ctx, ggml_mul_mat(ctx, ow, ggml_reshape_2d(ctx, fa, VH, S)), ob);
            ggml_tensor* r1 = ggml_add(ctx, ao, x);
            ggml_tensor* ln2_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
            ggml_tensor* ln2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
            ggml_tensor* n2 = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, r1, 1e-6f), ln2_w), ln2_b);
            ggml_tensor* fc1_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, VH, VFFN);
            ggml_tensor* fc1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VFFN);
            ggml_tensor* fc2_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, VFFN, VH);
            ggml_tensor* fc2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH);
            ggml_tensor* f1 = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, fc1_w, n2), fc1_b));
            ggml_tensor* f2 = ggml_add(ctx, ggml_mul_mat(ctx, fc2_w, f1), fc2_b);
            return ggml_add(ctx, f2, r1);
        };

        ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, VH, S0);
        // Stage 1: 2 non-RoPE separate-QKV ViT blocks at S0
        ggml_tensor* cur = add_non_rope_vit_block(add_non_rope_vit_block(inp, S0), S0);
        // Mid 2x2 spatial gather + VisionMlp with residual
        ggml_tensor* idx0 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S1);
        ggml_tensor* idx1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S1);
        ggml_tensor* idx2 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S1);
        ggml_tensor* idx3 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S1);
        ggml_tensor* p0 = ggml_get_rows(ctx, cur, idx0);
        ggml_tensor* p1 = ggml_get_rows(ctx, cur, idx1);
        ggml_tensor* p2 = ggml_get_rows(ctx, cur, idx2);
        ggml_tensor* p3 = ggml_get_rows(ctx, cur, idx3);
        ggml_tensor* mean_res = ggml_scale(ctx, ggml_add(ctx, ggml_add(ctx, ggml_add(ctx, p0, p1), p2), p3), 0.25f);
        ggml_tensor* cat = ggml_concat(ctx, ggml_concat(ctx, ggml_concat(ctx, p0, p1, 0), p2, 0), p3, 0);
        ggml_tensor* ds_ln = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cat, 1e-6f),
                                                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH * 4)),
                                      ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH * 4));
        ggml_tensor* ds_f1 = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, VH * 4, VH * 4), ds_ln),
                                                     ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH * 4)));
        ggml_tensor* ds_f2 = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, VH * 4, VH), ds_f1),
                                      ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH));
        cur = ggml_add(ctx, ds_f2, mean_res);
        // Stage 2: 2 non-RoPE separate-QKV ViT blocks at S1
        cur = add_non_rope_vit_block(add_non_rope_vit_block(cur, S1), S1);
        // Post LN + final 2x2 gather + tail VisionMlp (GELU_ERF)
        cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, 1e-6f),
                                     ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH)),
                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH));
        ggml_tensor* ti0 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S1 / 4);
        ggml_tensor* ti1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S1 / 4);
        ggml_tensor* ti2 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S1 / 4);
        ggml_tensor* ti3 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S1 / 4);
        ggml_tensor* tcat = ggml_concat(ctx, ggml_concat(ctx, ggml_concat(ctx,
                            ggml_get_rows(ctx, cur, ti0), ggml_get_rows(ctx, cur, ti1), 0),
                            ggml_get_rows(ctx, cur, ti2), 0), ggml_get_rows(ctx, cur, ti3), 0);
        ggml_tensor* m_ln = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, tcat, 1e-6f),
                                                   ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH * 4)),
                                     ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH * 4));
        ggml_tensor* m_f1 = ggml_gelu_erf(ctx, ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, VH * 4, VH * 2), m_ln),
                                                        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, VH * 2)));
        ggml_tensor* out = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, VH * 2, PROJ), m_f1),
                                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, PROJ));

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_build_forward_expand(gf, out);

        std::vector<VisionGraphSegment> segs;
        ASSERT_TRUE(plan_vision_graph_segments(gf, segs));
        size_t n_vit = 0, n_mlp = 0;
        for (const auto& s : segs) {
            if (s.kind == VisionGraphSegment::Kind::VitStack) {
                ++n_vit;
                ASSERT_EQ(s.vit.layers.size(), static_cast<size_t>(2));
                ASSERT_TRUE(!s.vit.layers[0].has_rope);
                ASSERT_TRUE(s.vit.layers[0].separate_qkv);
            } else if (s.kind == VisionGraphSegment::Kind::VisionMlp) {
                ++n_mlp;
            }
        }
        ASSERT_EQ(n_vit, static_cast<size_t>(2));
        ASSERT_EQ(n_mlp, static_cast<size_t>(2));
        ggml_free(ctx);
    }

    // 3. Cross-Attention VisionResampler segment matching
    {
        const int E = 512, NH = 8, D = 64, NQ = 32, NKV = 128, PROJ = 256;
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);

        ggml_tensor* q_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, NQ);
        ggml_tensor* kv_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, NKV);
        ggml_tensor* Q = ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, E), q_in),
                                                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E)), D, NH, NQ);
        ggml_tensor* K = ggml_cast(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, E), kv_in),
                                                                      ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E)), D, NH, NKV), GGML_TYPE_F16);
        ggml_tensor* V = ggml_cast(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, E), kv_in),
                                                                      ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E)), D, NH, NKV), GGML_TYPE_F16);
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3),
                                              ggml_permute(ctx, K, 0, 2, 1, 3),
                                              ggml_permute(ctx, V, 0, 2, 1, 3),
                                              nullptr, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
        ggml_tensor* ao = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, E),
                                                     ggml_reshape_2d(ctx, fa, E, NQ)),
                                   ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E));
        ggml_tensor* ln = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, ao, 1e-6f),
                                                 ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E)),
                                   ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E));
        ggml_tensor* out = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, PROJ), ln);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 1024, false);
        ggml_build_forward_expand(gf, out);

        std::vector<VisionGraphSegment> segs;
        ASSERT_TRUE(plan_vision_graph_segments(gf, segs));
        ASSERT_EQ(segs.size(), static_cast<size_t>(1));
        ASSERT_TRUE(segs[0].kind == VisionGraphSegment::Kind::VisionResampler);
        ASSERT_EQ(segs[0].resampler.num_queries, static_cast<uint32_t>(NQ));
        ASSERT_EQ(segs[0].resampler.num_kv, static_cast<uint32_t>(NKV));
        ASSERT_EQ(segs[0].resampler.out_dim, static_cast<uint32_t>(PROJ));
        ggml_free(ctx);
    }
}

TEST_CASE(generic_geglu_4norm_kvshare_ple_prune_softcap_and_vit_match) {
    // 1. Pure-DAG heterogeneous 4-Norm GEGLU + V-RMSNorm + k_eq_v + KV sharing
    //    + mid-graph prune_shared + gated PLE + out_scale + final logit softcap + greedy tail
    {
        const int H = 256, FFN0 = 512, FFN1 = 1024, PLE = 128, V = 1024;
        const int M = 4, POST_M = 2, MAX_SEQ = 64, NH = 4, NKV = 2, D0 = 64, D1 = 128;
        std::vector<uint8_t> mem(48 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);

        ggml_tensor* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, V);
        ggml_tensor* inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* k_idxs0 = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* k_idxs1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* prune_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, POST_M);
        ggml_tensor* keep_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

        ggml_tensor* emb = ggml_scale(ctx, ggml_get_rows(ctx, tok_embd, inp_tok), std::sqrt(static_cast<float>(H)));

        // Gated PLE prologue (3 layers): [PLE, 3, M] -> permute(0, 2, 1, 3) -> [PLE, M, 3]
        ggml_tensor* ple_tok_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, PLE * 3, V);
        ggml_tensor* ple_tok = ggml_scale(ctx, ggml_get_rows(ctx, ple_tok_w, inp_tok), std::sqrt(static_cast<float>(PLE)));
        ple_tok = ggml_reshape_3d(ctx, ple_tok, PLE, 3, M);
        ggml_tensor* ple_proj_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, PLE * 3);
        ggml_tensor* ple_m = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ple_proj_w, emb), PLE, 3, M);
        ggml_tensor* ple_pn_w = ggml_scale(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, PLE), 1.0f / std::sqrt(2.0f));
        ple_m = ggml_mul(ctx, ggml_rms_norm(ctx, ple_m, 1e-6f * static_cast<float>(H)), ple_pn_w);
        ggml_tensor* ple_all = ggml_permute(ctx, ggml_add(ctx, ple_m, ggml_scale(ctx, ple_tok, 1.0f / std::sqrt(2.0f))), 0, 2, 1, 3);

        ggml_tensor* kc0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, NKV * D0, MAX_SEQ, 1);
        ggml_tensor* vc0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, NKV * D0, MAX_SEQ, 1);
        ggml_tensor* kc1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, NKV * D1, MAX_SEQ, 1);
        ggml_tensor* vc1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, NKV * D1, MAX_SEQ, 1);
        ggml_tensor* mask0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_SEQ, M);
        ggml_tensor* mask1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_SEQ, M);
        ggml_tensor* mask2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_SEQ, POST_M);

        ggml_tensor* cur = emb;
        ggml_tensor* pos_pruned = ggml_get_rows(ctx, ggml_reshape_2d(ctx, inp_pos, 1, M), prune_ids);
        pos_pruned = ggml_reshape_1d(ctx, pos_pruned, POST_M);
        std::vector<ggml_tensor*> kv_writes;

        for (int il = 0; il < 3; ++il) {
            const bool shared = (il == 2);
            const bool k_eq_v = (il == 1);
            const int D = (il == 1) ? D1 : D0;
            const int FFN = (il == 1) ? FFN1 : FFN0;
            const int cur_M = shared ? POST_M : M;
            if (il == 2) {
                cur = ggml_get_rows(ctx, cur, prune_ids);
            }
            ggml_tensor* inpL = cur;
            ggml_tensor* an = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, H, NH * D), an), D, NH, cur_M);
            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D));
            q = ggml_rope_ext(ctx, q, shared ? pos_pruned : inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor* k_cache = (il == 1) ? kc1 : kc0;
            ggml_tensor* v_cache = (il == 1) ? vc1 : vc0;
            if (!shared) {
                ggml_tensor* k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, H, NKV * D), an), D, NKV, cur_M);
                ggml_tensor* v_src = k_eq_v
                                         ? k
                                         : ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, H, NKV * D), an), D, NKV, cur_M);
                k = ggml_mul(ctx, ggml_rms_norm(ctx, k, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D));
                k = ggml_rope_ext(ctx, k, inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                ggml_tensor* v = ggml_rms_norm(ctx, v_src, 1e-6f);
                ggml_tensor* ks = ggml_set_rows(ctx, k_cache, ggml_reshape_2d(ctx, k, NKV * D, cur_M), (il == 1) ? k_idxs1 : k_idxs0);
                ggml_tensor* vs = ggml_set_rows(ctx, v_cache, ggml_reshape_2d(ctx, v, NKV * D, cur_M), (il == 1) ? k_idxs1 : k_idxs0);
                kv_writes.push_back(ks);
                kv_writes.push_back(vs);
            }
            ggml_tensor* kv_k = ggml_permute(ctx, ggml_view_3d(ctx, k_cache, D, NKV, MAX_SEQ, D * 2, NKV * D * 2, 0), 0, 2, 1, 3);
            ggml_tensor* kv_v = ggml_permute(ctx, ggml_view_3d(ctx, v_cache, D, NKV, MAX_SEQ, D * 2, NKV * D * 2, 0), 0, 2, 1, 3);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), kv_k, kv_v,
                                                  il == 0 ? mask0 : (il == 1 ? mask1 : mask2), 1.0f, 0.0f, 0.0f);
            ggml_tensor* ao = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, NH * D, H), ggml_reshape_2d(ctx, fa, NH * D, cur_M));
            ao = ggml_mul(ctx, ggml_rms_norm(ctx, ao, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* res1 = ggml_add(ctx, ao, inpL);

            ggml_tensor* fn = ggml_mul(ctx, ggml_rms_norm(ctx, res1, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* g = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, H, FFN), fn);
            ggml_tensor* u = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, H, FFN), fn);
            ggml_tensor* fd = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, FFN, H), ggml_geglu_split(ctx, g, u));
            fd = ggml_mul(ctx, ggml_rms_norm(ctx, fd, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* res2 = ggml_add(ctx, fd, res1);

            // Gated PLE per-layer residual block
            ggml_tensor* ple_slice = ggml_view_2d(ctx, ple_all, PLE, M, ple_all->nb[1], static_cast<size_t>(il) * ple_all->nb[2]);
            if (shared) ple_slice = ggml_get_rows(ctx, ple_slice, prune_ids);
            ggml_tensor* pg = ggml_gelu(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, H, PLE), res2));
            ggml_tensor* pp = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, PLE, H), ggml_mul(ctx, pg, ple_slice));
            pp = ggml_mul(ctx, ggml_rms_norm(ctx, pp, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            cur = ggml_mul(ctx, ggml_add(ctx, res2, pp), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1));
        }

        cur = ggml_get_rows(ctx, cur, keep_ids);
        ggml_tensor* out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, V), out_norm);
        logits = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, logits, 1.0f / 20.0f)), 20.0f);
        ggml_tensor* argm = ggml_argmax(ctx, logits);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        for (auto* kw : kv_writes) ggml_build_forward_expand(gf, kw);
        ggml_build_forward_expand(gf, argm);

        MatchedLlmGraph matched;
        ASSERT_TRUE(match_transformer_llm_graph(gf, matched));
        ASSERT_EQ(matched.layers.size(), static_cast<size_t>(3));
        ASSERT_TRUE(matched.has_gated_ple);
        ASSERT_EQ(matched.gated_ple_dim, static_cast<uint32_t>(PLE));
        ASSERT_EQ(matched.prune_before_layer, 2);
        ASSERT_EQ(matched.post_prune_M, static_cast<uint32_t>(POST_M));
        ASSERT_EQ(matched.inp_prune_keep, keep_ids);
        ASSERT_TRUE(!matched.layers[0].kv_shared && matched.layers[0].has_v_norm && !matched.layers[0].k_eq_v);
        ASSERT_TRUE(!matched.layers[1].kv_shared && matched.layers[1].has_v_norm && matched.layers[1].k_eq_v);
        ASSERT_TRUE(matched.layers[2].kv_shared && matched.layers[2].kv_owner_layer == 0);
        ASSERT_EQ(matched.layers[0].head_dim, static_cast<uint32_t>(D0));
        ASSERT_EQ(matched.layers[1].head_dim, static_cast<uint32_t>(D1));
        ASSERT_EQ(matched.layers[0].ffn_size, static_cast<uint32_t>(FFN0));
        ASSERT_EQ(matched.layers[1].ffn_size, static_cast<uint32_t>(FFN1));
        ASSERT_TRUE(matched.layers[0].ffn_glu_act == GluAct::GeluTanh);
        ASSERT_TRUE(matched.layers[0].attn_post_norm_w != nullptr && matched.layers[0].ffn_post_norm_w != nullptr);
        ASSERT_TRUE(matched.layers[0].out_scale != nullptr);
        ASSERT_NEAR(matched.logit_softcap, 20.0f, 1e-5f);
        ASSERT_TRUE(matched.sampling_tail.valid && matched.sampled_token_tensor == argm);
        ASSERT_TRUE(!matched.has_unhandled_tail);
        ggml_free(ctx);
    }

    // 2. Pure-DAG RMSNorm 4-Norm ClippableLinear GEGLU + Split-2D NeoX RoPE ViT matcher
    {
        const int H = 256, FFN = 512, S = 32, NH = 4, D = 64;
        std::vector<uint8_t> mem(24 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);

        auto clip_mm = [&](ggml_tensor* w, ggml_tensor* x, float lo, float hi) {
            return ggml_clamp(ctx, ggml_mul_mat(ctx, w, ggml_clamp(ctx, x, lo, hi)), -hi, hi);
        };
        ggml_tensor* pos_x = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        ggml_tensor* pos_y = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        ggml_tensor* cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, S);

        for (int il = 0; il < 2; ++il) {
            ggml_tensor* inpL = cur;
            ggml_tensor* n1 = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* q = ggml_reshape_4d(ctx, clip_mm(ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H), n1, -4.0f, 4.0f), D, NH, S, 1);
            ggml_tensor* k = ggml_reshape_4d(ctx, clip_mm(ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H), n1, -4.0f, 4.0f), D, NH, S, 1);
            ggml_tensor* v = ggml_reshape_4d(ctx, clip_mm(ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H), n1, -4.0f, 4.0f), D, NH, S, 1);
            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D));
            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D));
            auto rope_2d = [&](ggml_tensor* t) {
                t = ggml_rope_ext(ctx, t, pos_x, nullptr, D / 2, GGML_ROPE_TYPE_NEOX, 0, 100.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                t = ggml_rope_ext(ctx, t, pos_y, nullptr, D / 2, GGML_ROPE_TYPE_NEOX, 0, 100.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                return ggml_rope_set_offset(t, D / 2);
            };
            q = rope_2d(q);
            k = rope_2d(k);
            v = ggml_rms_norm(ctx, v, 1e-6f);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3),
                                                  ggml_permute(ctx, k, 0, 2, 1, 3),
                                                  ggml_permute(ctx, v, 0, 2, 1, 3),
                                                  nullptr, 1.0f, 0.0f, 0.0f);
            ggml_tensor* ao = clip_mm(ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H), ggml_reshape_2d(ctx, fa, H, S), -5.0f, 5.0f);
            ao = ggml_mul(ctx, ggml_rms_norm(ctx, ao, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* res1 = ggml_add(ctx, ao, inpL);

            ggml_tensor* n2 = ggml_mul(ctx, ggml_rms_norm(ctx, res1, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* g = clip_mm(ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, FFN), n2, -6.0f, 6.0f);
            ggml_tensor* u = clip_mm(ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, FFN), n2, -6.0f, 6.0f);
            ggml_tensor* fd = clip_mm(ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, FFN, H), ggml_geglu_split(ctx, g, u), -7.0f, 7.0f);
            fd = ggml_mul(ctx, ggml_rms_norm(ctx, fd, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            cur = ggml_add(ctx, res1, fd);
        }

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_build_forward_expand(gf, cur);

        MatchedVitGraph vit;
        ASSERT_TRUE(match_vision_vit_graph(gf, vit));
        ASSERT_EQ(vit.layers.size(), static_cast<size_t>(2));
        ASSERT_TRUE(vit.layers[0].is_rmsnorm && vit.layers[0].is_glu_ffn);
        ASSERT_TRUE(vit.layers[0].rope_split_2d && vit.layers[0].rope_pos_y == pos_y);
        ASSERT_TRUE(vit.layers[0].q_norm_w != nullptr && vit.layers[0].k_norm_w != nullptr && vit.layers[0].has_v_norm);
        ASSERT_TRUE(vit.layers[0].attn_post_norm_w != nullptr && vit.layers[0].ffn_post_norm_w != nullptr);
        ASSERT_TRUE(vit.layers[0].q_clamp.has_in && vit.layers[0].q_clamp.has_out);
        ASSERT_NEAR(vit.layers[0].down_clamp.in_max, 7.0f, 1e-5f);
        ggml_free(ctx);
    }
}

TEST_CASE(loop_weight_key_tracks_packed_inputs_across_request_shapes) {
    ggml_tensor a{}, b{};
    MatchedLoopGraph graph;
    graph.hidden_size = 256;
    graph.visits.resize(2);
    graph.visits[0].wq = &a;
    graph.visits[1].wq = &b;
    const auto key = backend::loop_weight_key(graph);
    graph.M = 128;
    graph.n_outputs = 1;
    graph.structural_hash = 123;
    graph.visits[0].k_cache = &b;
    graph.visits[0].conv_states_all = &a;
    graph.visits[1].conv_n_seqs = 4;
    graph.visits[1].conv_n_seq_tokens = 32;
    ASSERT_EQ(backend::loop_weight_key(graph), key);

    auto distinct = [&](auto change) {
        auto other = graph;
        change(other);
        ASSERT_TRUE(backend::loop_weight_key(other) != key);
    };
    distinct([&](auto& g) { g.output_res_mix.query = &a; });
    distinct([&](auto& g) { g.visits[0].attn_norm_w[2] = &b; });
    distinct([&](auto& g) { g.visits[1].loop_ctrl[3].ctrl_forget = &a; });
    distinct([&](auto& g) { g.visits[1].v_conv.dyn_proj_w = &b; });
    distinct([&](auto& g) { g.visits[0].ffn_gate_up_scale = &a; });
    distinct([](auto& g) { g.visits[1].rel_extent = 256; });
    distinct([](auto& g) { std::swap(g.visits[0], g.visits[1]); });
    ggml_backend_buffer buffer{};
    a.buffer = &buffer;
    ASSERT_TRUE(backend::loop_weight_key(graph) != key);
    a.buffer = nullptr;
    a.data = &b;
    ASSERT_TRUE(backend::loop_weight_key(graph) != key);
}

TEST_CASE(weight_pack_publishes_complete_metadata_and_reuses_one_plan_budget) {
    struct Plans {};
    struct Pack {
        uint32_t heads = 0;
        std::shared_ptr<Plans> shared_plans;
    };
    std::mutex mu;
    backend::WeightPackCache<Pack, Plans> cache(mu);
    using Handle = std::shared_ptr<const Pack>;
    Handle winner;
    std::weak_ptr<Pack> discarded;
    auto result = cache.get_or_build(7, [&] {
        auto partial = std::make_shared<Pack>();
        discarded = partial;
        // A different backend finishes the same shape while this build is incomplete.
        winner = std::async(std::launch::async, [&] {
            ASSERT_TRUE(!cache.find(7));
            return cache.get_or_build(7, [] {
                auto pack = std::make_shared<Pack>();
                pack->heads = 16;
                return pack;
            });
        }).get();
        partial->heads = 32;
        return partial;
    });
    ASSERT_TRUE(discarded.expired());
    ASSERT_TRUE(result && result == winner && result->shared_plans);
    ASSERT_EQ(result->heads, 16u);
    auto fail = []() -> std::shared_ptr<Pack> { throw std::bad_alloc(); };
    ASSERT_TRUE(cache.get_or_build(7, fail) == winner);
    bool threw = false;
    try {
        cache.get_or_build(8, fail);
    } catch (const std::bad_alloc&) {
        threw = true;
    }
    ASSERT_TRUE(threw && !cache.find(8));
    auto variant = cache.get_or_build(8, [] { return std::make_shared<Pack>(); });
    ASSERT_TRUE(variant != winner && variant->shared_plans == winner->shared_plans);
    cache.clear();
    ASSERT_TRUE(!cache.find(7) && !cache.find(8));
    ASSERT_EQ(winner->heads, 16u);
}

TEST_CASE(weight_buffer_tags_preserve_order_capacity_and_bindings) {
    auto* dev = ggml_backend_dev_by_name("CV84X6");
    if (!dev) {
        ggml_backend_load(g_plugin_path.c_str());
        dev = ggml_backend_dev_by_name("CV84X6");
    }
    ASSERT_TRUE(dev);
    auto* type = ggml_backend_dev_buffer_type(dev);
    using Buf = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    std::vector<Buf> buffers;
    for (int i = 0; i < 9; ++i) {
        buffers.emplace_back(ggml_backend_buft_alloc_buffer(type, 4096), ggml_backend_buffer_free);
        ASSERT_TRUE(buffers.back());
    }
    auto buffer = [&](size_t i) { return static_cast<backend::BufferContext*>(buffers[i]->context); };
    backend::WeightTagTable tags;
    uint8_t tag = 0;
    ASSERT_TRUE(!tags.register_buf(nullptr, tag));
    constexpr uint8_t expected[] = {9, 21, 22, 23, 24, 25, 26, 27};
    for (size_t i = 0; i < 8; ++i) {
        ASSERT_TRUE(tags.register_buf(buffer(i), tag));
        ASSERT_EQ(tag, expected[i]);
    }
    auto restored = tags;
    ASSERT_TRUE(!restored.register_buf(buffer(8), tag));
    ASSERT_EQ(tag, 27u);
    ASSERT_TRUE(restored.register_buf(buffer(1), tag));
    ASSERT_EQ(tag, 21u);
    std::vector<TensorBinding> inputs(1);
    restored.bind(inputs);
    ASSERT_EQ(inputs.size(), 9u);
    for (size_t i = 0; i < 8; ++i) {
        const auto base = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(buffers[i].get()));
        ASSERT_EQ(inputs[i + 1].user_addr, base);
        ASSERT_EQ(inputs[i + 1].compiled_addr, make_tagged_addr(expected[i], 0));
        ASSERT_EQ(inputs[i + 1].bytes, 0u);
    }
}

TEST_CASE(fallback_ops_and_supports_op_regression) {
    ASSERT_TRUE(!g_plugin_path.empty());
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CV84X6");
    if (!dev) {
        ggml_backend_load(g_plugin_path.c_str());
        dev = ggml_backend_dev_by_name("CV84X6");
    }
    ASSERT_TRUE(dev != nullptr);
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ASSERT_TRUE(backend != nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ASSERT_TRUE(cpu != nullptr);

    auto run_graph_and_get = [&](ggml_backend_t bk, ggml_context* ctx, ggml_tensor* out,
                                 const std::vector<std::pair<ggml_tensor*, std::vector<uint8_t>>>& inputs) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ASSERT_TRUE(buf != nullptr);
        for (const auto& kv : inputs) {
            ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size());
        }
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ASSERT_EQ(ggml_backend_graph_compute(bk, gf), GGML_STATUS_SUCCESS);
        std::vector<float> res(static_cast<size_t>(ggml_nelements(out)), 0.0f);
        if (out->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
        } else if (out->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> tmp(res.size());
            ggml_backend_tensor_get(out, tmp.data(), 0, tmp.size() * sizeof(ggml_fp16_t));
            for (size_t i = 0; i < res.size(); ++i) res[i] = ggml_fp16_to_fp32(tmp[i]);
        }
        ggml_backend_buffer_free(buf);
        return res;
    };

    auto to_bytes = [](const auto& vec) {
        std::vector<uint8_t> b(vec.size() * sizeof(vec[0]));
        std::memcpy(b.data(), vec.data(), b.size());
        return b;
    };

    // 1. GGML_OP_ROPE v1.2.0 op_params[3] (no_trunc) + YaRN + VISION RoPE vs CPU reference
    {
        for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX}) {
            std::vector<float> x_vals(32 * 2 * 3);
            for (size_t i = 0; i < x_vals.size(); ++i) x_vals[i] = 0.1f * static_cast<float>(static_cast<int>(i % 13) - 6);
            std::vector<int32_t> pos_vals = {0, 5, 17};

            auto run_one = [&](ggml_backend_t bk) {
                std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
                ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
                ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 2, 3, 1);
                ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
                ggml_tensor* y = ggml_rope_ext(ctx, x, pos, nullptr, 32, mode, 128,
                                               10000.0f, 0.5f, 1.0f, 1.0f, 32.0f, 1.0f);
                ASSERT_TRUE(ggml_backend_dev_supports_op(dev, y));
                auto res = run_graph_and_get(bk, ctx, y, {{x, to_bytes(x_vals)}, {pos, to_bytes(pos_vals)}});
                ggml_free(ctx);
                return res;
            };
            auto ref = run_one(cpu);
            auto got = run_one(backend);
            ASSERT_EQ(ref.size(), got.size());
            for (size_t i = 0; i < ref.size(); ++i) {
                ASSERT_TRUE(std::isfinite(got[i]));
                ASSERT_NEAR(got[i], ref[i], 1e-4f);
            }
        }
    }

    // 2. GGML_OP_IM2COL 1D (is_2d == 0) & batched 2D (N=2, is_2d == 1) vs CPU reference (zero SIGSEGV)
    {
        std::vector<float> k1d(3 * 4 * 2, 0.25f);
        std::vector<float> x1d(10 * 4 * 2);
        for (size_t i = 0; i < x1d.size(); ++i) x1d[i] = static_cast<float>(i) * 0.05f - 1.0f;

        auto run_im2col_1d = [&](ggml_backend_t bk) {
            std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
            ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
            ggml_tensor* kern = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 4, 2);
            ggml_tensor* img = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 10, 4, 2);
            ggml_tensor* y = ggml_im2col(ctx, kern, img, 2, 0, 1, 0, 1, 0, false, GGML_TYPE_F32);
            ASSERT_TRUE(ggml_backend_dev_supports_op(dev, y));
            auto res = run_graph_and_get(bk, ctx, y, {{kern, to_bytes(k1d)}, {img, to_bytes(x1d)}});
            ggml_free(ctx);
            return res;
        };
        auto ref1d = run_im2col_1d(cpu);
        auto got1d = run_im2col_1d(backend);
        ASSERT_EQ(ref1d.size(), got1d.size());
        for (size_t i = 0; i < ref1d.size(); ++i) {
            ASSERT_NEAR(got1d[i], ref1d[i], 1e-5f);
        }

        std::vector<float> k2d(3 * 3 * 2 * 2, 0.25f);
        std::vector<float> x2d(8 * 8 * 2 * 2);
        for (size_t i = 0; i < x2d.size(); ++i) x2d[i] = static_cast<float>(i % 19) * 0.1f;

        auto run_im2col_2d = [&](ggml_backend_t bk) {
            std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
            ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
            ggml_tensor* kern = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, 2, 2);
            ggml_tensor* img = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 8, 8, 2, 2);
            ggml_tensor* y = ggml_im2col(ctx, kern, img, 2, 2, 1, 1, 1, 1, true, GGML_TYPE_F32);
            auto res = run_graph_and_get(bk, ctx, y, {{kern, to_bytes(k2d)}, {img, to_bytes(x2d)}});
            ggml_free(ctx);
            return res;
        };
        auto ref2d = run_im2col_2d(cpu);
        auto got2d = run_im2col_2d(backend);
        ASSERT_EQ(ref2d.size(), got2d.size());
        for (size_t i = 0; i < ref2d.size(); ++i) {
            ASSERT_NEAR(got2d[i], ref2d[i], 1e-5f);
        }
    }

    // 3. GGML_OP_FLASH_ATTN_EXT with kv_rows (src[5], n_cols < n_kv) vs CPU reference (zero SIGSEGV)
    {
        const int64_t D = 16, n_q = 2, n_hq = 4, n_hkv = 2, n_kv = 32, n_cols = 6;
        std::vector<float> q_v(D * n_q * n_hq);
        for (size_t i = 0; i < q_v.size(); ++i) q_v[i] = 0.05f * static_cast<float>(static_cast<int>(i % 11) - 5);
        std::vector<ggml_fp16_t> k_v(D * n_kv * n_hkv), v_v(D * n_kv * n_hkv);
        for (size_t i = 0; i < k_v.size(); ++i) {
            k_v[i] = ggml_fp32_to_fp16(0.05f * static_cast<float>(static_cast<int>(i % 7) - 3));
            v_v[i] = ggml_fp32_to_fp16(0.08f * static_cast<float>(static_cast<int>(i % 9) - 4));
        }
        std::vector<ggml_fp16_t> m_v(n_cols * n_q, ggml_fp32_to_fp16(0.0f));
        m_v[5] = ggml_fp32_to_fp16(-INFINITY);
        std::vector<int32_t> kr_v = {0, 3, 7, 15, 29, 31};

        auto run_fa = [&](ggml_backend_t bk) {
            std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
            ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
            ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n_q, n_hq, 1);
            ggml_tensor* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_kv, n_hkv, 1);
            ggml_tensor* v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_kv, n_hkv, 1);
            ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_cols, n_q, 1, 1);
            ggml_tensor* krows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_cols, 1);
            ggml_tensor* y = ggml_flash_attn_ext_rows(ctx, q, k, v, mask, krows, 0.25f, 0.0f, 0.0f);
            ASSERT_TRUE(ggml_backend_dev_supports_op(dev, y));
            auto res = run_graph_and_get(bk, ctx, y, {
                {q, to_bytes(q_v)}, {k, to_bytes(k_v)}, {v, to_bytes(v_v)},
                {mask, to_bytes(m_v)}, {krows, to_bytes(kr_v)},
            });
            ggml_free(ctx);
            return res;
        };
        auto ref = run_fa(cpu);
        auto got = run_fa(backend);
        ASSERT_EQ(ref.size(), got.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            ASSERT_TRUE(std::isfinite(got[i]));
            ASSERT_NEAR(got[i], ref[i], 1e-3f);
        }
    }

    // 3b. GGML_OP_FLASH_ATTN_EXT with 0-row pruned query & mask (intermediate prefill ubatch with n_outputs == 0)
    {
        std::vector<uint8_t> mem(2 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        ggml_tensor* q0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 0, 4, 1);
        ggml_tensor* k0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 16, 32, 2, 1);
        ggml_tensor* v0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 16, 32, 2, 1);
        ggml_tensor* m0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 0, 1, 1);
        ggml_tensor* y0 = ggml_flash_attn_ext(ctx, q0, k0, v0, m0, 0.25f, 0.0f, 0.0f);
        ASSERT_TRUE(ggml_backend_dev_supports_op(dev, y0));
        // Non-empty query with empty mask must still be rejected
        ggml_tensor* q1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 2, 4, 1);
        ggml_tensor* m_bad = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 0, 1, 1);
        ggml_tensor* y_bad = ggml_flash_attn_ext(ctx, q1, k0, v0, m_bad, 0.25f, 0.0f, 0.0f);
        ASSERT_TRUE(!ggml_backend_dev_supports_op(dev, y_bad));
        ggml_free(ctx);
    }

    // 4. GGML_OP_SET_ROWS multi-dim (ne[2]>1, ne[3]>1, broadcast + view idxs) vs CPU reference
    {
        const int64_t D = 8, dst_rows = 5, r = 4, d2 = 2, d3 = 2;
        std::vector<float> dst_init(D * dst_rows * d2 * d3, -1.0f);
        std::vector<float> src_init(D * r * d2 * d3);
        for (size_t i = 0; i < src_init.size(); ++i) src_init[i] = static_cast<float>(i) * 0.25f;
        std::vector<int64_t> idx_init = {1, 3, 0, 4, 2, 0, 1, 3}; // [r=4, ne2=1, ne3=2]

        auto run_sr = [&](ggml_backend_t bk) {
            std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
            ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
            ggml_tensor* dst = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, dst_rows, d2, d3);
            ggml_tensor* src = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, r, d2, d3);
            ggml_tensor* idxs = ggml_new_tensor_3d(ctx, GGML_TYPE_I64, r, 1, d3);
            ggml_tensor* src_v = ggml_view_4d(ctx, src, D, r / 2, d2, d3, src->nb[1], src->nb[2], src->nb[3], 0);
            ggml_tensor* idx_v = ggml_view_3d(ctx, idxs, r / 2, 1, d3, idxs->nb[1], idxs->nb[2], 0);
            ggml_tensor* y = ggml_set_rows(ctx, dst, src_v, idx_v);
            ASSERT_TRUE(ggml_backend_dev_supports_op(dev, y));
            auto res = run_graph_and_get(bk, ctx, y, {
                {dst, to_bytes(dst_init)}, {src, to_bytes(src_init)}, {idxs, to_bytes(idx_init)},
            });
            ggml_free(ctx);
            return res;
        };
        auto ref = run_sr(cpu);
        auto got = run_sr(backend);
        ASSERT_EQ(ref.size(), got.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            ASSERT_NEAR(got[i], ref[i], 1e-5f);
        }
    }

    // 5. GGML_OP_MUL_MAT dim-2/3 broadcast (i2 / (X2/W2)) + supports_op guards for quantized views
    {
        std::vector<ggml_fp16_t> w_v(32 * 16 * 3 * 2);
        for (size_t i = 0; i < w_v.size(); ++i) w_v[i] = ggml_fp32_to_fp16(0.05f * static_cast<float>(static_cast<int>(i % 9) - 4));
        std::vector<float> x_v(32 * 2 * 6 * 2);
        for (size_t i = 0; i < x_v.size(); ++i) x_v[i] = 0.1f * static_cast<float>(static_cast<int>(i % 7) - 3);

        auto run_mm = [&](ggml_backend_t bk) {
            std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
            ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
            ggml_tensor* w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 16, 3, 2);
            ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 2, 6, 2);
            ggml_tensor* y = ggml_mul_mat(ctx, w, x);
            ASSERT_TRUE(ggml_backend_dev_supports_op(dev, y));
            auto res = run_graph_and_get(bk, ctx, y, {{w, to_bytes(w_v)}, {x, to_bytes(x_v)}});
            ggml_free(ctx);
            return res;
        };
        auto ref = run_mm(cpu);
        auto got = run_mm(backend);
        ASSERT_EQ(ref.size(), got.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            ASSERT_NEAR(got[i], ref[i], 1e-3f);
        }

        // 5b. 4D batched F32 activation MUL_MAT (e.g. chunked local RPE attention [D, S, B, H] x [D, C, B, H])
        {
            const int64_t D = 16, S = 6, C = 4, B = 2, H = 8;
            std::vector<float> a_v(D * S * B * H);
            std::vector<float> b_v(D * C * B * H);
            for (size_t i = 0; i < a_v.size(); ++i) a_v[i] = 0.05f * static_cast<float>(static_cast<int>(i % 11) - 5);
            for (size_t i = 0; i < b_v.size(); ++i) b_v[i] = 0.07f * static_cast<float>(static_cast<int>(i % 9) - 4);
            auto run_mm4d = [&](ggml_backend_t bk) {
                std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
                ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
                ggml_tensor* a_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, S, B, H);
                ggml_tensor* a_act = ggml_scale(ctx, a_in, 1.0f); // non-leaf activation tensor
                ggml_tensor* b_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, C, B, H);
                ggml_tensor* y = ggml_mul_mat(ctx, a_act, b_in);
                ASSERT_TRUE(ggml_backend_dev_supports_op(dev, y));
                auto res = run_graph_and_get(bk, ctx, y, {{a_in, to_bytes(a_v)}, {b_in, to_bytes(b_v)}});
                ggml_free(ctx);
                return res;
            };
            auto ref4 = run_mm4d(cpu);
            auto got4 = run_mm4d(backend);
            ASSERT_EQ(ref4.size(), got4.size());
            for (size_t i = 0; i < ref4.size(); ++i) {
                ASSERT_NEAR(got4[i], ref4[i], 1e-4f);
            }
        }

        // Quantized non-contiguous views must be rejected by supports_op() for MUL_MAT and MUL_MAT_ID
        std::vector<uint8_t> mem(2 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        ggml_tensor* qw_base = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 64, 32);
        ggml_tensor* qw_view = ggml_view_2d(ctx, qw_base, 32, 32, qw_base->nb[1], 0);
        ggml_tensor* qx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 2);
        ggml_tensor* qmm_view = ggml_mul_mat(ctx, qw_view, qx);
        ASSERT_TRUE(!ggml_backend_dev_supports_op(dev, qmm_view));

        ggml_tensor* qm_base = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, 32, 32, 4);
        ggml_tensor* qm_view = ggml_view_3d(ctx, qm_base, 32, 16, 4, qm_base->nb[1], qm_base->nb[2], 0);
        ggml_tensor* qmx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 1, 2);
        ggml_tensor* qmids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 2);
        ggml_tensor* qmmid_view = ggml_mul_mat_id(ctx, qm_view, qmx, qmids);
        ASSERT_TRUE(!ggml_backend_dev_supports_op(dev, qmmid_view));
        ggml_free(ctx);
    }

    // 6. Host virtual buffer base must be non-null and unique across buffers
    {
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        ggml_backend_buffer_t b1 = ggml_backend_buft_alloc_buffer(buft, 4096);
        ggml_backend_buffer_t b2 = ggml_backend_buft_alloc_buffer(buft, 4096);
        ASSERT_TRUE(b1 != nullptr && b2 != nullptr);
        ASSERT_TRUE(ggml_backend_buffer_get_base(b1) != nullptr);
        ASSERT_TRUE(ggml_backend_buffer_get_base(b2) != nullptr);
        ASSERT_TRUE(ggml_backend_buffer_get_base(b1) != ggml_backend_buffer_get_base(b2));
        ggml_backend_buffer_free(b1);
        ggml_backend_buffer_free(b2);
    }

    ggml_backend_free(cpu);
    ggml_backend_free(backend);
}

TEST_CASE(match_hybrid_swa_nope_4norm_sep_gate_crop_and_scaled_softcap) {
    // Pure-DAG 3:1 SWA(RoPE) + Full(NoPE) + weightless embd_norm + QK-norm + separate attn_gate
    // + last-layer inp_out_ids crop before attn_gate/wo/post_norm/FFN + 4-Norm (1e-5 / 1e-8)
    // + non-256-aligned vocab lm_head + logit_scale + logit_softcap (+ optional backend sampling tail)
    auto build_graph = [&](int M, bool with_out_ids, bool with_argmax, bool mismatch_gate_crop,
                           bool asymmetric_rope, bool layer3_has_rope, MatchedLlmGraph& out) -> bool {
        const int H = 256, FFN = 512, V = 1088; // 1088 % 64 == 0, 1088 % 256 != 0
        const int MAX_SWA = 64, MAX_FULL = 128, NH = 4, NKV = 2, D = 64;
        std::vector<uint8_t> mem(48 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);

        ggml_tensor* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, V);
        ggml_tensor* inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* inp_out_ids = with_out_ids ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1) : nullptr;
        ggml_tensor* alt_out_ids = mismatch_gate_crop ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1) : nullptr;
        ggml_tensor* k_idxs_swa = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* k_idxs_full = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* mask_swa = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_SWA, M);
        ggml_tensor* mask_full = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_FULL, M);

        // Weightless input embd_norm
        ggml_tensor* inpL = ggml_rms_norm(ctx, ggml_get_rows(ctx, tok_embd, inp_tok), 1e-5f);
        std::vector<ggml_tensor*> kv_writes;

        for (int il = 0; il < 4; ++il) {
            const bool is_swa = (il < 3);
            const bool use_rope = is_swa || layer3_has_rope;
            const int max_seq = is_swa ? MAX_SWA : MAX_FULL;
            ggml_tensor* inpSA = inpL;
            ggml_tensor* attn_inp = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-5f),
                                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));

            ggml_tensor* q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, NH * D), attn_inp), D, NH, M);
            ggml_tensor* k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, NKV * D), attn_inp), D, NKV, M);
            ggml_tensor* v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, NKV * D), attn_inp), D, NKV, M);
            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-5f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D));
            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, 1e-5f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D));

            if (use_rope) {
                q = ggml_rope_ext(ctx, q, inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 500000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                if (!asymmetric_rope || il != 0) {
                    k = ggml_rope_ext(ctx, k, inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 500000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                }
            }

            ggml_tensor* kc = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, NKV * D, max_seq, 1);
            ggml_tensor* vc = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, NKV * D, max_seq, 1);
            ggml_tensor* ks = ggml_set_rows(ctx, kc, ggml_reshape_2d(ctx, k, NKV * D, M), is_swa ? k_idxs_swa : k_idxs_full);
            ggml_tensor* vs = ggml_set_rows(ctx, vc, ggml_reshape_2d(ctx, v, NKV * D, M), is_swa ? k_idxs_swa : k_idxs_full);
            kv_writes.push_back(ks);
            kv_writes.push_back(vs);

            ggml_tensor* kv_k = ggml_permute(ctx, ggml_view_3d(ctx, kc, D, NKV, max_seq, D * 2, NKV * D * 2, 0), 0, 2, 1, 3);
            ggml_tensor* kv_v = ggml_permute(ctx, ggml_view_3d(ctx, vc, D, NKV, max_seq, D * 2, NKV * D * 2, 0), 0, 2, 1, 3);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), kv_k, kv_v,
                                                  is_swa ? mask_swa : mask_full, 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
            ggml_tensor* cur = ggml_reshape_2d(ctx, fa, NH * D, M);

            if (il == 3 && inp_out_ids) {
                cur = ggml_get_rows(ctx, cur, inp_out_ids);
                attn_inp = ggml_get_rows(ctx, attn_inp, mismatch_gate_crop ? alt_out_ids : inp_out_ids);
                inpSA = ggml_get_rows(ctx, inpSA, inp_out_ids);
            }

            ggml_tensor* gate = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, NH * D), attn_inp);
            gate = ggml_sigmoid(ctx, gate);
            cur = ggml_mul(ctx, cur, gate);
            cur = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, NH * D, H), cur);

            cur = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-8f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* ffn_inp = ggml_add(ctx, cur, inpSA);

            ggml_tensor* fn = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-5f),
                                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* fg = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, FFN), fn);
            ggml_tensor* fu = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, FFN), fn);
            ggml_tensor* fd = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, FFN, H), ggml_swiglu_split(ctx, fg, fu));
            fd = ggml_mul(ctx, ggml_rms_norm(ctx, fd, 1e-8f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            inpL = ggml_add(ctx, fd, ffn_inp);
        }

        ggml_tensor* out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-5f),
                                         ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, V), out_norm);
        logits = ggml_scale(ctx, logits, 0.19611613f);
        logits = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, logits, 1.0f / 20.0f)), 20.0f);
        ggml_tensor* term = with_argmax ? ggml_argmax(ctx, logits) : logits;

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        for (auto* kw : kv_writes) ggml_build_forward_expand(gf, kw);
        ggml_build_forward_expand(gf, term);

        const bool ok = match_transformer_llm_graph(gf, out);
        ggml_free(ctx);
        return ok;
    };

    // 1. Prefill M=4 with last-layer inp_out_ids crop before attn_gate + wo + post_norm + FFN
    {
        MatchedLlmGraph m;
        ASSERT_TRUE(build_graph(4, true, false, false, false, false, m));
        ASSERT_TRUE(m.has_fused_get_rows);
        ASSERT_TRUE(m.has_embd_norm);
        ASSERT_NEAR(m.embd_norm_eps, 1e-5f, 1e-9f);
        ASSERT_TRUE(m.crop_before_last_ffn);
        ASSERT_TRUE(m.inp_out_ids != nullptr);
        ASSERT_EQ(m.M, 4u);
        ASSERT_EQ(m.n_outputs, 1u);
        ASSERT_EQ(m.vocab_size, 1088u);
        ASSERT_EQ(m.layers.size(), 4u);
        ASSERT_TRUE(m.layers[0].has_rope && m.layers[1].has_rope && m.layers[2].has_rope);
        ASSERT_TRUE(!m.layers[3].has_rope);
        ASSERT_TRUE(m.layers[3].attn_output_gate && m.layers[3].attn_gate_w != nullptr);
        ASSERT_NEAR(m.layers[3].attn_post_norm_eps, 1e-8f, 1e-11f);
        ASSERT_NEAR(m.layers[3].ffn_post_norm_eps, 1e-8f, 1e-11f);
        ASSERT_NEAR(m.logit_scale, 0.19611613f, 1e-6f);
        ASSERT_NEAR(m.logit_softcap, 20.0f, 1e-5f);
    }

    // 2. Decode M=1 with backend greedy sampling tail over scaled + softcapped logits
    {
        MatchedLlmGraph m_nope, m_rope;
        ASSERT_TRUE(build_graph(1, false, true, false, false, false, m_nope));
        ASSERT_TRUE(m_nope.sampling_tail.valid && !m_nope.has_unhandled_tail);
        ASSERT_NEAR(m_nope.logit_scale, 0.19611613f, 1e-6f);
        ASSERT_NEAR(m_nope.logit_softcap, 20.0f, 1e-5f);
        ASSERT_TRUE(!m_nope.layers[3].has_rope);

        ASSERT_TRUE(build_graph(1, false, true, false, false, true, m_rope));
        ASSERT_TRUE(m_rope.layers[3].has_rope);
        ASSERT_TRUE(m_nope.structural_hash != m_rope.structural_hash);
    }

    // 3. Negative counterexamples: mismatched gate crop ids & asymmetric Q-only RoPE must reject
    {
        MatchedLlmGraph bad1, bad2;
        ASSERT_TRUE(!build_graph(4, true, false, true, false, false, bad1));
        ASSERT_TRUE(!build_graph(4, true, false, false, true, false, bad2));
    }
}

TEST_CASE(match_linear_hc_gdp_mqa_latent_moe_graph) {
    auto run_case = [](int M, bool sparse_indexer, bool with_crop, MatchedLlmGraph& out) -> bool {
        std::vector<uint8_t> mem(64 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);

        const int64_t H = 256;
        const int64_t S = 3;
        const int64_t V = 512;
        const int64_t n_ff = 512;
        const int64_t lat = 128;
        const int64_t ffn_exp = 256;
        const int64_t E = 16;
        const int64_t top_k_e = 4;
        const int64_t h_gdp = 4;
        const int64_t d_gdp = 128;
        const int64_t v_gdp = 64;
        const int64_t r_gdp = 3;
        const int64_t k_conv = 4;
        const int64_t ch_gdp = h_gdp * (d_gdp + r_gdp * (d_gdp + v_gdp));
        const int64_t max_seq = sparse_indexer ? 64 : 16;
        const int64_t idx_heads = 4;
        const int64_t idx_dim = 128;
        const int64_t idx_top_k = 16;

        ggml_tensor* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, V);
        ggml_tensor* inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* x0 = ggml_get_rows(ctx, tok_embd, inp_tok);
        ggml_tensor* streams = ggml_repeat_4d(ctx, ggml_reshape_2d(ctx, x0, 1, H * M), S, H * M, 1, 1);

        std::vector<ggml_tensor*> side_effects;
        auto lhc_read = [&](ggml_tensor* s_in, ggml_tensor* w_r, ggml_tensor* nw, float eps) {
            ggml_tensor* sum = ggml_mul_mat(ctx, w_r, s_in);
            return ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_2d(ctx, sum, H, M), eps), nw);
        };
        auto lhc_write = [&](ggml_tensor* s_in, ggml_tensor* w_m, ggml_tensor* w_w, ggml_tensor* upd) {
            ggml_tensor* w = ggml_reshape_2d(ctx, w_w, 1, S);
            ggml_tensor* u = ggml_reshape_2d(ctx, upd, 1, H * M);
            return ggml_add(ctx, ggml_mul_mat(ctx, w_m, s_in), ggml_mul_mat(ctx, w, u));
        };
        auto relu_cap_sqr = [&](ggml_tensor* x, float lim) {
            ggml_tensor* t = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f / lim)), lim);
            return ggml_sqr(ctx, ggml_relu(ctx, t));
        };
        auto build_gdp = [&](ggml_tensor* cur) {
            ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, h_gdp * d_gdp);
            ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, h_gdp * d_gdp * r_gdp);
            ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, h_gdp * v_gdp * r_gdp);
            ggml_tensor* wg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, h_gdp * v_gdp);
            ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, h_gdp * v_gdp, H);
            ggml_tensor* cw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_conv, ch_gdp);
            ggml_tensor* wa = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, h_gdp);
            ggml_tensor* wb = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, h_gdp * r_gdp);
            ggml_tensor* ssm_a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, h_gdp);
            ggml_tensor* dt_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, h_gdp);
            ggml_tensor* snw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, h_gdp * v_gdp);
            ggml_tensor* r_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (k_conv - 1) * ch_gdp, 2);
            ggml_tensor* s_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_gdp * d_gdp * h_gdp, 2);

            ggml_tensor* qkv = ggml_concat(ctx, ggml_mul_mat(ctx, wq, cur), ggml_mul_mat(ctx, wk, cur), 0);
            qkv = ggml_concat(ctx, qkv, ggml_mul_mat(ctx, wv, cur), 0);
            qkv = ggml_reshape_3d(ctx, qkv, ch_gdp, M, 1);
            ggml_tensor* c_st = ggml_view_2d(ctx, r_all, (k_conv - 1) * ch_gdp, 1, r_all->nb[1], 0);
            ggml_tensor* c_in = ggml_concat(ctx, ggml_reshape_3d(ctx, c_st, k_conv - 1, ch_gdp, 1),
                                            ggml_transpose(ctx, qkv), 0);
            ggml_tensor* mixed = ggml_silu(ctx, ggml_ssm_conv(ctx, c_in, cw));
            auto part = [&](int64_t off, int64_t w, int64_t st) {
                return ggml_view_4d(ctx, mixed, w, h_gdp, st, M,
                                    w * mixed->nb[0], w * h_gdp * mixed->nb[0], mixed->nb[1], off * mixed->nb[0]);
            };
            ggml_tensor* q = ggml_scale(ctx, ggml_rms_norm(ctx, part(0, d_gdp, 1), 1e-6f / float(d_gdp)),
                                        1.0f / std::sqrt(float(d_gdp)));
            ggml_tensor* k = ggml_scale(ctx, ggml_rms_norm(ctx, part(h_gdp * d_gdp, d_gdp, r_gdp), 1e-6f / float(d_gdp)),
                                        1.0f / std::sqrt(float(d_gdp)));
            ggml_tensor* val = part(h_gdp * d_gdp * (1 + r_gdp), v_gdp, r_gdp);
            ggml_tensor* beta = ggml_sigmoid(ctx, ggml_mul_mat(ctx, wb, cur));
            ggml_tensor* g = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, ggml_mul_mat(ctx, wa, cur), dt_b)), ssm_a);
            q = ggml_pad_ext(ctx, q, 0, 0, 0, 0, r_gdp - 1, 0, 0, 0);
            g = ggml_pad(ctx, ggml_reshape_3d(ctx, g, h_gdp, 1, M), 0, r_gdp - 1, 0, 0);
            val = ggml_pad(ctx, val, d_gdp - v_gdp, 0, 0, 0);
            ggml_tensor* st = ggml_reshape_4d(ctx, ggml_view_2d(ctx, s_all, d_gdp * d_gdp * h_gdp, 1, s_all->nb[1], 0),
                                              d_gdp, d_gdp, h_gdp, 1);
            ggml_tensor* res = ggml_gated_delta_net_ext(
                ctx,
                ggml_reshape_4d(ctx, q, d_gdp, h_gdp, M * r_gdp, 1),
                ggml_reshape_4d(ctx, k, d_gdp, h_gdp, M * r_gdp, 1),
                ggml_reshape_4d(ctx, val, d_gdp, h_gdp, M * r_gdp, 1),
                ggml_reshape_4d(ctx, g, 1, h_gdp, M * r_gdp, 1),
                ggml_reshape_4d(ctx, beta, 1, h_gdp, M * r_gdp, 1),
                st, nullptr, nullptr, nullptr, nullptr, false);
            ggml_tensor* g_out = ggml_view_4d(ctx, res, d_gdp, h_gdp, M * r_gdp, 1,
                                              ggml_row_size(res->type, d_gdp),
                                              ggml_row_size(res->type, d_gdp * h_gdp),
                                              ggml_row_size(res->type, d_gdp * h_gdp * M * r_gdp), 0);
            g_out = ggml_view_3d(ctx, g_out, v_gdp, h_gdp, M, g_out->nb[1], r_gdp * g_out->nb[2],
                                 (r_gdp - 1) * g_out->nb[2]);
            g_out = ggml_cont_2d(ctx, g_out, v_gdp * h_gdp, M);
            g_out = ggml_mul(ctx, g_out, ggml_silu(ctx, ggml_mul_mat(ctx, wg, cur)));
            g_out = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, g_out, v_gdp, h_gdp, M), 1e-5f);
            g_out = ggml_mul(ctx, ggml_reshape_2d(ctx, g_out, v_gdp * h_gdp, M), snw);
            return ggml_mul_mat(ctx, wo, g_out);
        };

        // Layer 0: GDP + Dense soft-capped ReLU^2 FFN
        {
            ggml_tensor* cur = lhc_read(streams, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S),
                                        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H), 1e-5f);
            cur = build_gdp(cur);
            streams = lhc_write(streams, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S),
                                ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S), cur);
            cur = lhc_read(streams, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S),
                           ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H), 1e-5f);
            ggml_tensor* w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, n_ff);
            ggml_tensor* w_dn = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_ff, H);
            cur = ggml_mul_mat(ctx, w_dn, relu_cap_sqr(ggml_mul_mat(ctx, w_up, cur), 16.0f));
            streams = lhc_write(streams, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S),
                                ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S), cur);
        }

        // Layer 1: NoPE MQA (16Q/1KV, d=256) + Direct Lightning Indexer + Attention-Only (NO FFN!)
        {
            const int64_t n_head = 16, n_kv = 1, hd = 256;
            ggml_tensor* cur = lhc_read(streams, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S),
                                        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H), 1e-5f);
            ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, n_head * hd);
            ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, n_kv * hd);
            ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, n_kv * hd);
            ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_head * hd, H);
            ggml_tensor* kc = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_kv * hd, max_seq, 1);
            ggml_tensor* vc = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_kv * hd, max_seq, 1);
            ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
            ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, max_seq, M, 1, 1);

            ggml_tensor* q = ggml_permute(ctx, ggml_reshape_4d(ctx, ggml_mul_mat(ctx, wq, cur), hd, n_head, M, 1), 0, 2, 1, 3);
            ggml_tensor* k_cur = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, wk, cur), n_kv * hd, M);
            ggml_tensor* v_cur = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, wv, cur), n_kv * hd, M);
            side_effects.push_back(ggml_set_rows(ctx, kc, k_cur, k_idxs));
            side_effects.push_back(ggml_set_rows(ctx, vc, v_cur, k_idxs));

            // Direct Lightning Indexer K write
            ggml_tensor* idx_k_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, idx_dim);
            ggml_tensor* idx_kn_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, idx_dim);
            ggml_tensor* idx_kn_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, idx_dim);
            ggml_tensor* idx_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, idx_dim, max_seq, 1);
            ggml_tensor* idx_k = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, ggml_mul_mat(ctx, idx_k_w, cur), 1e-6f),
                                                        idx_kn_w), idx_kn_b);
            side_effects.push_back(ggml_set_rows(ctx, idx_cache, ggml_reshape_2d(ctx, idx_k, idx_dim, M), k_idxs));

            ggml_tensor* fa_mask = mask;
            if (sparse_indexer) {
                ggml_tensor* idx_qn_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
                ggml_tensor* idx_qn_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
                ggml_tensor* idx_q_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, idx_heads * idx_dim);
                ggml_tensor* idx_p_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, idx_heads);
                ggml_tensor* iq_in = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, 1e-6f), idx_qn_w), idx_qn_b);
                ggml_tensor* iq = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, idx_q_w, iq_in), idx_dim, idx_heads, M, 1);
                ggml_tensor* iw = ggml_reshape_4d(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, idx_p_w, cur),
                                                                  1.0f / std::sqrt(float(idx_dim * idx_heads))),
                                                  idx_heads, M, 1, 1);
                ggml_tensor* ikeys = ggml_view_4d(ctx, idx_cache, idx_dim, 1, max_seq, 1,
                                                  idx_cache->nb[1], idx_cache->nb[1], idx_cache->nb[2], 0);
                ggml_tensor* scores = ggml_lightning_indexer(ctx, iq, ikeys, iw, mask);
                ggml_tensor* tk = ggml_top_k(ctx, scores, idx_top_k);
#if GGML_BACKEND_API_VERSION >= 3
                fa_mask = ggml_top_k_mask(ctx, mask, ggml_reshape_4d(ctx, tk, idx_top_k, M, 1, 1),
                                          nullptr, nullptr, nullptr);
#else
                ggml_tensor* m_all = ggml_fill(ctx, mask, -INFINITY);
                m_all = ggml_view_4d(ctx, m_all, 1, max_seq, M, 1, m_all->nb[0], m_all->nb[1], m_all->nb[2], 0);
                ggml_tensor* zeros = ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, idx_top_k, M, 1), 0.0f);
                ggml_tensor* m_tk = ggml_set_rows(ctx, m_all, zeros,
                                                  ggml_view_4d(ctx, tk, idx_top_k, M, 1, 1, tk->nb[1], tk->nb[2], tk->nb[3], 0));
                fa_mask = ggml_add(ctx, ggml_view_4d(ctx, m_tk, max_seq, M, 1, 1, m_tk->nb[2], m_tk->nb[3], m_tk->nb[3], 0), mask);
#endif
            }

            ggml_tensor* kv = ggml_view_4d(ctx, kc, hd, max_seq, n_kv, 1, kc->nb[1], kc->nb[2], kc->nb[2], 0);
            ggml_tensor* vv = ggml_view_4d(ctx, vc, hd, max_seq, n_kv, 1, vc->nb[1], vc->nb[2], vc->nb[2], 0);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, q, kv, vv, fa_mask, 1.0f / std::sqrt(float(hd)), 0.0f, 0.0f);
            ggml_tensor* ao = ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, n_head * hd, M));
            streams = lhc_write(streams, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S),
                                ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S), ao);
        }

        // Layer 2: GDP + Latent Shortcut MoE (MXFP4 experts + ReLU^2 + shared expert)
        {
            ggml_tensor* cur = lhc_read(streams, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S),
                                        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H), 1e-5f);
            ggml_tensor* shortcut = lhc_read(streams, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S),
                                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H), 1e-5f);
            cur = build_gdp(cur);
            streams = lhc_write(streams, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S),
                                ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S), cur);

            ggml_tensor* ffn_in = lhc_read(streams, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S),
                                           ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H), 1e-5f);
            ggml_tensor* w_gate_inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, E);
            ggml_tensor* exp_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
            ggml_tensor* w_lat_dn = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, lat);
            ggml_tensor* w_lat_up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, lat, H);
            ggml_tensor* w_rn = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, lat);
            ggml_tensor* w_up_exps = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, lat, ffn_exp, E);
            ggml_tensor* w_dn_exps = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, ffn_exp, lat, E);
            ggml_tensor* w_su = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, ffn_exp);
            ggml_tensor* w_sd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ffn_exp, H);

            ggml_tensor* r_logits = ggml_mul_mat(ctx, w_gate_inp, shortcut);
            ggml_tensor* r_probs = ggml_sigmoid(ctx, r_logits);
            ggml_tensor* sel_probs = ggml_add(ctx, r_probs, exp_b);
            ggml_tensor* sel = ggml_top_k(ctx, sel_probs, top_k_e);
            ggml_tensor* w_sel = ggml_get_rows(ctx, ggml_reshape_3d(ctx, r_probs, 1, E, M), sel);
            w_sel = ggml_reshape_2d(ctx, w_sel, top_k_e, M);
            ggml_tensor* w_sum = ggml_clamp(ctx, ggml_sum_rows(ctx, w_sel), 6.103515625e-5f, INFINITY);
            w_sel = ggml_scale(ctx, ggml_reshape_3d(ctx, ggml_div(ctx, w_sel, w_sum), 1, top_k_e, M), 3.16f);

            ggml_tensor* latent = ggml_mul_mat(ctx, w_lat_dn, shortcut);
            ggml_tensor* up_e = ggml_mul_mat_id(ctx, w_up_exps, ggml_reshape_3d(ctx, latent, lat, 1, M), sel);
            ggml_tensor* act_e = relu_cap_sqr(up_e, 16.0f);
            ggml_tensor* dn_e = ggml_mul_mat_id(ctx, w_dn_exps, act_e, sel);
            ggml_tensor* weighted = ggml_mul(ctx, dn_e, w_sel);
            ggml_tensor* acc = ggml_view_2d(ctx, weighted, lat, M, weighted->nb[2], 0);
            for (int64_t k = 1; k < top_k_e; ++k) {
                ggml_tensor* sl = ggml_view_2d(ctx, weighted, lat, M, weighted->nb[2], k * weighted->nb[1]);
                acc = ggml_add(ctx, acc, sl);
            }
            ggml_tensor* routed = ggml_mul_mat(ctx, w_lat_up, ggml_mul(ctx, ggml_rms_norm(ctx, acc, 1e-5f), w_rn));
            ggml_tensor* shared = ggml_mul_mat(ctx, w_sd, relu_cap_sqr(ggml_mul_mat(ctx, w_su, ffn_in), 16.0f));
            streams = lhc_write(streams, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S),
                                ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S), ggml_add(ctx, shared, routed));
        }

        // Head: lhc_head_read + optional crop + lm_head
        ggml_tensor* head = lhc_read(streams, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S),
                                     ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H), 1e-5f);
        if (with_crop) {
            ggml_tensor* out_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            head = ggml_get_rows(ctx, head, out_ids);
        }
        ggml_tensor* w_out = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, V);
        ggml_tensor* logits = ggml_mul_mat(ctx, w_out, head);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        for (auto* se : side_effects) ggml_build_forward_expand(gf, se);
        ggml_build_forward_expand(gf, logits);

        const bool ok = match_transformer_llm_graph(gf, out);
        ggml_free(ctx);
        return ok;
    };

    // Case 1: Decode M=1, non-sparse direct indexer (n_kv <= top_k)
    {
        MatchedLlmGraph m;
        ASSERT_TRUE(run_case(1, false, false, m));
        ASSERT_TRUE(m.has_linear_hc);
        ASSERT_EQ(m.hc_mult, 3u);
        ASSERT_TRUE(m.lhc_head_read.active);
        ASSERT_TRUE(m.has_fused_get_rows);
        ASSERT_TRUE(m.has_moe);
        ASSERT_EQ(m.M, 1u);
        ASSERT_EQ(m.n_outputs, 1u);
        ASSERT_EQ(m.layers.size(), 3u);

        // Layer 0: GDP + Dense ReLU^2
        ASSERT_TRUE(m.layers[0].is_linear_hc && m.layers[0].is_gdp && m.layers[0].has_ffn && !m.layers[0].is_moe);
        ASSERT_TRUE(m.layers[0].ffn_is_non_gated_relu_sqr);
        ASSERT_NEAR(m.layers[0].ffn_relu_cap_limit, 16.0f, 1e-5f);
        ASSERT_EQ(m.layers[0].gdp.num_heads, 4u);
        ASSERT_EQ(m.layers[0].gdp.state_dim, 128u);
        ASSERT_EQ(m.layers[0].gdp.val_dim, 64u);
        ASSERT_EQ(m.layers[0].gdp.householder, 3u);

        // Layer 1: NoPE MQA + Direct Indexer (non-sparse) + Attention-Only
        ASSERT_TRUE(!m.layers[1].is_gdp && !m.layers[1].has_rope && !m.layers[1].has_ffn);
        ASSERT_TRUE(m.layers[1].direct_idx.active && !m.layers[1].direct_idx.sparse_active);
        ASSERT_EQ(m.layers[1].direct_idx.idx_head_dim, 128u);

        // Layer 2: GDP + Latent Shortcut MoE (MXFP4)
        ASSERT_TRUE(m.layers[2].is_gdp && m.layers[2].has_ffn && m.layers[2].is_moe);
        ASSERT_TRUE(m.layers[2].lhc_moe_read.active);
        ASSERT_TRUE(m.layers[2].moe.is_non_gated_relu_sqr);
        ASSERT_EQ(m.layers[2].moe.latent_dim, 128u);
        ASSERT_EQ(m.layers[2].moe.n_experts, 16u);
        ASSERT_EQ(m.layers[2].moe.top_k, 4u);
        ASSERT_NEAR(m.layers[2].moe.relu_cap_limit, 16.0f, 1e-5f);
        ASSERT_NEAR(m.layers[2].moe.weights_scale, 3.16f, 1e-5f);
        ASSERT_TRUE(m.layers[2].moe.has_shared_expert && m.layers[2].moe.shexp_is_non_gated_relu_sqr);
    }

    // Case 2: Prefill M=4 with inp_out_ids crop + Sparse Direct Indexer (n_kv > top_k)
    {
        MatchedLlmGraph m_dense, m_sparse;
        ASSERT_TRUE(run_case(4, false, true, m_dense));
        ASSERT_TRUE(run_case(4, true, true, m_sparse));
        ASSERT_EQ(m_sparse.M, 4u);
        ASSERT_EQ(m_sparse.n_outputs, 1u);
        ASSERT_TRUE(m_sparse.inp_out_ids != nullptr);
        ASSERT_TRUE(m_sparse.layers[1].direct_idx.active && m_sparse.layers[1].direct_idx.sparse_active);
        ASSERT_EQ(m_sparse.layers[1].direct_idx.idx_n_heads, 4u);
        ASSERT_EQ(m_sparse.layers[1].direct_idx.top_k_tokens, 16u);
        ASSERT_TRUE(m_sparse.structural_hash != m_dense.structural_hash);
    }
}

TEST_CASE(match_deepstack_multimodal_and_padded_text_graphs) {
    auto run_case = [](bool zero_padded_text, bool bad_root, MatchedLlmGraph& out) -> bool {
        const int hidden = 256;
        const int ffn = 512;
        const int vocab = 512;
        const int M = 4;
        const int n_kv = 32;
        const int n_layers = 4;
        const int n_ds = 3;
        const int n_heads = 4;
        const int n_kv_heads = 2;
        const int head_dim = 64;

        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        ASSERT_TRUE(ctx != nullptr);

        ggml_tensor* inp_root = nullptr;
        if (zero_padded_text) {
            ggml_tensor* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hidden, vocab);
            ggml_tensor* inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
            ggml_tensor* embd0 = ggml_get_rows(ctx, tok_embd, inp_tokens);
            inp_root = ggml_pad(ctx, embd0, n_ds * hidden, 0, 0, 0);
        } else {
            inp_root = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (1 + n_ds) * hidden, M);
        }
        ggml_tensor* other_root = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (1 + n_ds) * hidden, M);

        ggml_tensor* inpL = ggml_view_2d(ctx, inp_root, hidden, M, inp_root->nb[1], 0);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * M);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* kq_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, M, 1, 1);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        int sections[4] = {12, 10, 10, 0};

        for (int il = 0; il < n_layers; ++il) {
            ggml_tensor* inpSA = inpL;
            ggml_tensor* cur = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
            ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, n_heads * head_dim);
            ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, n_kv_heads * head_dim);
            ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, n_kv_heads * head_dim);
            ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_heads * head_dim, hidden);

            ggml_tensor* Q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, cur), head_dim, n_heads, M);
            ggml_tensor* K = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, cur), head_dim, n_kv_heads, M);
            ggml_tensor* V = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wv, cur), head_dim, n_kv_heads, M);
            Q = ggml_mul(ctx, ggml_rms_norm(ctx, Q, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim));
            K = ggml_mul(ctx, ggml_rms_norm(ctx, K, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim));
            Q = ggml_rope_multi(ctx, Q, inp_pos, nullptr, head_dim, sections,
                                GGML_ROPE_TYPE_IMROPE, 0, 5000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            K = ggml_rope_multi(ctx, K, inp_pos, nullptr, head_dim, sections,
                                GGML_ROPE_TYPE_IMROPE, 0, 5000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

            ggml_tensor* k_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_kv_heads * head_dim, n_kv, 1);
            ggml_tensor* v_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_kv_heads * head_dim, n_kv, 1);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, ggml_view_2d(ctx, K, n_kv_heads * head_dim, M, K->nb[2], 0), k_idxs));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, ggml_view_2d(ctx, V, n_kv_heads * head_dim, M, V->nb[2], 0), k_idxs));

            ggml_tensor* k_v = ggml_view_4d(ctx, k_cache, head_dim, n_kv_heads, n_kv, 1,
                                            sizeof(uint16_t) * head_dim, k_cache->nb[1], k_cache->nb[2], 0);
            ggml_tensor* v_v = ggml_view_4d(ctx, v_cache, head_dim, n_kv_heads, n_kv, 1,
                                            sizeof(uint16_t) * head_dim, v_cache->nb[1], v_cache->nb[2], 0);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3),
                                                  ggml_permute(ctx, k_v, 0, 2, 1, 3),
                                                  ggml_permute(ctx, v_v, 0, 2, 1, 3),
                                                  kq_mask, 1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f, 0.0f);
            cur = ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, n_heads * head_dim, M));
            ggml_tensor* ffn_inp = ggml_add(ctx, cur, inpSA);
            cur = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-6f),
                           ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
            ggml_tensor* wg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, ffn);
            ggml_tensor* wu = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, hidden, ffn);
            ggml_tensor* wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, ffn, hidden);
            cur = ggml_mul_mat(ctx, wd, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, cur), ggml_mul_mat(ctx, wu, cur)));
            cur = ggml_add(ctx, cur, ffn_inp);
            if (il < n_ds) {
                ggml_tensor* ds_src = (bad_root && il == 0) ? other_root : inp_root;
                ggml_tensor* ds = ggml_view_2d(ctx, ds_src, hidden, M, ds_src->nb[1],
                                               static_cast<size_t>(il + 1) * hidden * sizeof(float));
                cur = ggml_add(ctx, cur, ds);
            }
            inpL = cur;
        }
        ggml_tensor* out_n = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                      ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
        ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, hidden, vocab), out_n);
        ggml_build_forward_expand(gf, logits);

        const bool ok = match_transformer_llm_graph(gf, out);
        ggml_free(ctx);
        return ok;
    };

    MatchedLlmGraph m_text, m_mm, m_bad;
    ASSERT_TRUE(run_case(true, false, m_text));
    ASSERT_EQ(m_text.layers.size(), 4u);
    ASSERT_TRUE(m_text.has_deepstack);
    ASSERT_TRUE(m_text.deepstack_zero_padded);
    ASSERT_TRUE(!m_text.has_fused_get_rows);
    ASSERT_TRUE(m_text.layers[0].deepstack_add != nullptr);
    ASSERT_TRUE(m_text.layers[1].deepstack_add != nullptr);
    ASSERT_TRUE(m_text.layers[2].deepstack_add != nullptr);
    ASSERT_TRUE(m_text.layers[3].deepstack_add == nullptr);

    ASSERT_TRUE(run_case(false, false, m_mm));
    ASSERT_EQ(m_mm.layers.size(), 4u);
    ASSERT_TRUE(m_mm.has_deepstack);
    ASSERT_TRUE(!m_mm.deepstack_zero_padded);
    ASSERT_TRUE(!m_mm.has_fused_get_rows);
    ASSERT_TRUE(m_mm.layers[0].deepstack_add != nullptr);
    ASSERT_TRUE(m_mm.layers[1].deepstack_add != nullptr);
    ASSERT_TRUE(m_mm.layers[2].deepstack_add != nullptr);
    ASSERT_TRUE(m_mm.layers[3].deepstack_add == nullptr);
    ASSERT_TRUE(m_mm.structural_hash != m_text.structural_hash);

    // Mismatched root tensor must not be accepted as a valid 4-layer DeepStack match.
    const bool bad_ok = run_case(false, true, m_bad);
    ASSERT_TRUE(!bad_ok || m_bad.layers.size() < 4u);
}

TEST_CASE(plan_vision_deepstack_stack_split_and_reshaped_mlp) {
    const int H = 256, ffn = 512, n_heads = 4, D = 64, S = 64, proj_dim = 512;
    std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
    ASSERT_TRUE(ctx != nullptr);

    ggml_tensor* inpL = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, S);
    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S * 4);
    int secs[4] = {D / 4, D / 4, D / 4, D / 4};

    auto make_deepstack_branch = [&](ggml_tensor* tap) -> ggml_tensor* {
        ggml_tensor* x = ggml_reshape_3d(ctx, tap, H * 4, S / 4, 1);
        x = ggml_add(ctx,
                     ggml_mul(ctx, ggml_norm(ctx, x, 1e-6f),
                              ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H * 4)),
                     ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H * 4));
        x = ggml_add(ctx,
                     ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H * 4, H * 4), x),
                     ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H * 4));
        x = ggml_gelu(ctx, x);
        x = ggml_add(ctx,
                     ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H * 4, proj_dim), x),
                     ggml_new_tensor_1d(ctx, GGML_TYPE_F32, proj_dim));
        return x;
    };

    std::vector<ggml_tensor*> ds_outs;
    for (int il = 0; il < 6; ++il) {
        ggml_tensor* cur = ggml_add(ctx,
                                    ggml_mul(ctx, ggml_norm(ctx, inpL, 1e-6f),
                                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H)),
                                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        cur = ggml_add(ctx,
                       ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, 3 * H), cur),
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
                       ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H), cur),
                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        inpL = ggml_add(ctx, cur, inpL);

        cur = ggml_add(ctx,
                       ggml_mul(ctx, ggml_norm(ctx, inpL, 1e-6f),
                                ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H)),
                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        cur = ggml_add(ctx,
                       ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, ffn), cur),
                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ffn));
        cur = ggml_gelu(ctx, cur);
        cur = ggml_add(ctx,
                       ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ffn, H), cur),
                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        inpL = ggml_add(ctx, inpL, cur);

        if (il == 1 || il == 3) {
            ds_outs.push_back(make_deepstack_branch(inpL));
        }
    }

    inpL = ggml_add(ctx,
                    ggml_mul(ctx, ggml_norm(ctx, inpL, 1e-6f),
                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H)),
                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
    ggml_tensor* emb = ggml_reshape_3d(ctx, inpL, H * 4, S / 4, 1);
    emb = ggml_add(ctx,
                   ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H * 4, H * 4), emb),
                   ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H * 4));
    emb = ggml_gelu(ctx, emb);
    emb = ggml_add(ctx,
                   ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H * 4, proj_dim), emb),
                   ggml_new_tensor_1d(ctx, GGML_TYPE_F32, proj_dim));

    ggml_tensor* final_out = emb;
    for (ggml_tensor* ds : ds_outs) {
        final_out = ggml_concat(ctx, final_out, ds, 0);
    }

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(gf, final_out);

    std::vector<VisionGraphSegment> segs;
    ASSERT_TRUE(plan_vision_graph_segments(gf, segs));
    size_t n_vit = 0, n_mlp = 0, total_vit_layers = 0;
    for (const auto& s : segs) {
        if (s.kind == VisionGraphSegment::Kind::VitStack) {
            ++n_vit;
            total_vit_layers += s.vit.layers.size();
        } else if (s.kind == VisionGraphSegment::Kind::VisionMlp) {
            ++n_mlp;
            // Must use reshaped row count (S/4=16), NOT pre-reshape S=64!
            ASSERT_EQ(s.mlp.M, static_cast<uint32_t>(S / 4));
            ASSERT_EQ(s.mlp.in_dim, static_cast<uint32_t>(H * 4));
            ASSERT_EQ(s.mlp.hidden_dim, static_cast<uint32_t>(H * 4));
            ASSERT_EQ(s.mlp.out_dim, static_cast<uint32_t>(proj_dim));
            ASSERT_TRUE(s.mlp.ln_w != nullptr && s.mlp.ln_b != nullptr);
            ASSERT_EQ(ggml_nelements(s.mlp.input_tensor), static_cast<int64_t>(S) * H);
        }
    }
    ASSERT_EQ(n_vit, 3u);
    ASSERT_EQ(total_vit_layers, 6u);
    ASSERT_EQ(n_mlp, 2u);
    ggml_free(ctx);
}

TEST_CASE(pp4_micro_chunk_policy_preserves_pp2_and_avoids_over_splitting_inter_ubatch) {
    using cv84x6::backend::build_pp_pingpong_schedule;
    using cv84x6::backend::choose_pp_micro_chunk_policy;

    // 1. PP=2 policy must remain 100% unchanged (zero regression).
    ASSERT_EQ(choose_pp_micro_chunk_policy(512u,  true,  false, true,  0, 2u), 512u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, true,  false, true,  0, 2u), 2048u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(4096u, true,  false, true,  0, 2u), 1024u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(512u,  false, false, true,  0, 2u), 512u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, false, false, true,  0, 2u), 256u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, true,  true,  false, 0, 2u), 1024u);

    // 2. PP=4 inter_ubatch_async: avoid chopping MoE/HC -ub 512 into 4x128 while keeping
    //    M=2048 well-pipelined across 4 stages (K=4 per ubatch -> 8 chunks over pp4K).
    ASSERT_EQ(choose_pp_micro_chunk_policy(512u,  true,  false, true,  0, 4u), 512u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(512u,  true,  true,  true,  0, 4u), 512u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, true,  false, true,  0, 4u), 512u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, true,  true,  true,  0, 4u), 512u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(512u,  false, false, true,  0, 4u), 256u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, false, false, true,  0, 4u), 256u);

    // 3. PP=4 single-ubatch: preserve K >= n_ranks to bound pipeline bubble.
    ASSERT_EQ(choose_pp_micro_chunk_policy(512u,  true,  false, false, 0, 4u), 128u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, true,  false, false, 0, 4u), 512u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(4096u, true,  true,  false, 0, 4u), 1024u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(512u,  false, false, false, 0, 4u), 128u);
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, false, false, false, 0, 4u), 256u);

    // 4. Env override always respected.
    ASSERT_EQ(choose_pp_micro_chunk_policy(2048u, true, false, true, 1024, 4u), 1024u);

    const auto sched4 = build_pp_pingpong_schedule(8u, 4u);
    ASSERT_EQ(sched4.n_steps, 11u);
    ASSERT_NEAR(sched4.bubble_fraction, 3.0 / 11.0, 1e-9);
}

TEST_CASE(pp_nstage_async_scheduler_4stage_overlap_tail_ordering_and_error_recovery) {
    using cv84x6::backend::PpAsyncScheduler;

    for (size_t n_stages : {size_t(2), size_t(4)}) {
        const size_t n_hops = n_stages - 1u;
        constexpr uint32_t kChunks = 8u;

        // Per-hop double-buffered handoff slots (tested under TSan for zero data races!).
        std::vector<std::array<uint64_t, 2>> stage_out_buf(n_hops, {0u, 0u});
        std::vector<std::array<uint64_t, 2>> stage_in_buf(n_hops, {0u, 0u});
        std::vector<uint64_t> stage_local(n_stages, 0u);
        std::vector<std::vector<uint64_t>> stage_seen(n_stages);

        std::atomic<int> active_stages{0};
        std::atomic<int> max_active_stages{0};
        std::atomic<uint64_t> tail_ran_after_count{0};
        std::atomic<bool> tail_ran{false};

        auto xfer_fn = [&](size_t hop, uint32_t slot, size_t bytes) {
            ASSERT_EQ(bytes, sizeof(uint64_t));
            stage_in_buf[hop][slot] = stage_out_buf[hop][slot];
        };
        auto copy_out_fn = [&](size_t rank, uint32_t out_slot, size_t bytes) {
            ASSERT_EQ(bytes, sizeof(uint64_t));
            stage_out_buf[rank][out_slot] = stage_local[rank];
        };

        PpAsyncScheduler sched(n_stages, xfer_fn, copy_out_fn);

        for (uint32_t k = 0; k < kChunks; ++k) {
            const uint64_t v0 = static_cast<uint64_t>(k + 1u) * 100u;
            stage_local[0] = v0;
            stage_seen[0].push_back(v0);

            const uint32_t slot0 = sched.acquire_out_slot();
            stage_out_buf[0][slot0] = stage_local[0];

            std::vector<PpAsyncScheduler::StageFn> fns(n_hops);
            for (size_t r = 1; r < n_stages; ++r) {
                fns[r - 1u] = [&, r](uint32_t in_slot, const std::function<void()>& release_in) {
                    const uint64_t in_val = stage_in_buf[r - 1u][in_slot];
                    release_in(); // Early release of upstream slot before compute!
                    const int cur = active_stages.fetch_add(1, std::memory_order_acq_rel) + 1;
                    int prev = max_active_stages.load(std::memory_order_relaxed);
                    while (cur > prev && !max_active_stages.compare_exchange_weak(prev, cur)) {}
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    const uint64_t out_val = in_val + static_cast<uint64_t>(r);
                    stage_local[r] = out_val;
                    stage_seen[r].push_back(out_val);
                    active_stages.fetch_sub(1, std::memory_order_acq_rel);
                };
            }
            sched.submit_handoff(slot0, sizeof(uint64_t), std::move(fns));
        }

        sched.submit_tail([&]() {
            tail_ran_after_count.store(stage_seen[n_stages - 1u].size(), std::memory_order_release);
            tail_ran.store(true, std::memory_order_release);
        });
        sched.drain();

        ASSERT_TRUE(!sched.has_inflight());
        ASSERT_TRUE(tail_ran.load());
        ASSERT_EQ(tail_ran_after_count.load(), size_t(kChunks));
        for (size_t r = 0; r < n_stages; ++r) {
            ASSERT_EQ(stage_seen[r].size(), size_t(kChunks));
            for (uint32_t k = 0; k < kChunks; ++k) {
                const uint64_t expected = static_cast<uint64_t>(k + 1u) * 100u + (r * (r + 1u)) / 2u;
                ASSERT_EQ(stage_seen[r][k], expected);
            }
        }
        if (n_stages == 4u) {
            ASSERT_TRUE(max_active_stages.load() >= 2);
        }

        // Verify exception propagation at every stage & hop + clean recovery after drain().
        for (size_t fail_stage = 1; fail_stage < n_stages; ++fail_stage) {
            bool caught = false;
            for (uint32_t k = 0; k < 3u; ++k) {
                uint32_t s = 0;
                try {
                    s = sched.acquire_out_slot();
                } catch (const std::runtime_error& ex) {
                    if (std::string(ex.what()) == "injected-stage-error") caught = true;
                    break;
                }
                stage_out_buf[0][s] = 777u;
                std::vector<PpAsyncScheduler::StageFn> fns(n_hops);
                for (size_t r = 1; r < n_stages; ++r) {
                    fns[r - 1u] = [&, r, k, fail_stage](uint32_t in_slot, const std::function<void()>& release_in) {
                        const uint64_t v = stage_in_buf[r - 1u][in_slot];
                        release_in();
                        if (k == 0u && r == fail_stage) {
                            throw std::runtime_error("injected-stage-error");
                        }
                        stage_local[r] = v + 1u;
                    };
                }
                sched.submit_handoff(s, sizeof(uint64_t), std::move(fns));
            }
            try {
                sched.drain();
            } catch (const std::runtime_error& ex) {
                if (std::string(ex.what()) == "injected-stage-error") caught = true;
            }
            ASSERT_TRUE(caught);
            ASSERT_TRUE(!sched.has_inflight());

            // Post-error recovery: next normal chunk must succeed!
            uint64_t recovered = 0;
            const uint32_t s_ok = sched.acquire_out_slot();
            stage_out_buf[0][s_ok] = 900u;
            std::vector<PpAsyncScheduler::StageFn> fns_ok(n_hops);
            for (size_t r = 1; r < n_stages; ++r) {
                fns_ok[r - 1u] = [&, r](uint32_t in_slot, const std::function<void()>& release_in) {
                    const uint64_t v = stage_in_buf[r - 1u][in_slot];
                    release_in();
                    stage_local[r] = v + 1u;
                    if (r + 1u == n_stages) recovered = stage_local[r];
                };
            }
            sched.submit_handoff(s_ok, sizeof(uint64_t), std::move(fns_ok));
            sched.drain();
            ASSERT_EQ(recovered, 900u + static_cast<uint64_t>(n_hops));
        }
    }
}

TEST_CASE(pp_c2c_program_cache_concurrent_eviction_and_inflight_safety) {
    using cv84x6::backend::PpC2cProgramCache;
    struct FakeProgEntry {
        uint64_t key = 0;
        uint64_t magic = 0;
        std::atomic<int>* live = nullptr;
        FakeProgEntry(uint64_t k, std::atomic<int>* l)
            : key(k), magic(k * 0x9e3779b97f4a7c15ULL), live(l) {
            live->fetch_add(1, std::memory_order_relaxed);
        }
        ~FakeProgEntry() {
            live->fetch_sub(1, std::memory_order_relaxed);
        }
    };

    std::atomic<int> live{0};
    {
        PpC2cProgramCache<FakeProgEntry> cache(8u, 1024u);
        constexpr int kThreads = 6;
        constexpr int kIters = 180;
        std::vector<std::thread> workers;
        workers.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            workers.emplace_back([&, t]() {
                for (int i = 0; i < kIters; ++i) {
                    const uint64_t k = static_cast<uint64_t>((i * 5 + t * 2) % 20 + 1);
                    auto entry = cache.get_or_build(k, [&, k]() {
                        return std::make_pair(std::make_shared<FakeProgEntry>(k, &live), size_t(96));
                    });
                    ASSERT_TRUE(entry != nullptr);
                    std::this_thread::yield();
                    ASSERT_EQ(entry->key, k);
                    ASSERT_EQ(entry->magic, k * 0x9e3779b97f4a7c15ULL);
                    ASSERT_TRUE(cache.size() <= 8u);
                    ASSERT_TRUE(cache.total_bytes() <= 1024u);
                }
            });
        }
        for (auto& w : workers) w.join();
        ASSERT_TRUE(cache.evictions() > 0u);
        cache.clear();
        ASSERT_EQ(cache.size(), 0u);
        ASSERT_EQ(cache.total_bytes(), 0u);
    }
    ASSERT_EQ(live.load(), 0);
}

TEST_CASE(match_fused_qkv_per_head_scalar_gate_3to1_swa_partial_rope_gelu_erf) {
    // Pure-DAG 3:1 SWA(rotary_dim=256, freq_base=10000) + Full(rotary_dim=64, freq_base=5000000)
    // + fused wqkv (Q6_K) + per-head scalar attn_gate (BF16 {H, n_head} -> sigmoid -> [1, n_head, M'])
    // + GELU_ERF GLU + last-layer inp_out_ids crop before attn_gate/mul/wo
    auto build_graph = [&](int M, bool with_out_ids, bool with_argmax,
                           bool bad_gate_shape, bool bad_qkv_off, bool bad_gate_crop,
                           bool per_elem_gate, MatchedLlmGraph& out) -> bool {
        const int H = 256, FFN = 512, V = 512;
        const int MAX_SWA = 64, MAX_FULL = 128, NH = 4, NKV = 2, D = 64;
        const int Q_DIM = NH * D, KV_DIM = NKV * D;
        std::vector<uint8_t> mem(48 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);

        ggml_tensor* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, V);
        ggml_tensor* inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* inp_out_ids = with_out_ids ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1) : nullptr;
        ggml_tensor* alt_out_ids = bad_gate_crop ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1) : nullptr;
        ggml_tensor* k_idxs_swa = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* k_idxs_full = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* mask_swa = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_SWA, M);
        ggml_tensor* mask_full = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_FULL, M);

        ggml_tensor* inpL = ggml_get_rows(ctx, tok_embd, inp_tok);
        std::vector<ggml_tensor*> kv_writes;

        for (int il = 0; il < 4; ++il) {
            const bool is_swa = (il < 3);
            const int max_seq = is_swa ? MAX_SWA : MAX_FULL;
            const int rdim = is_swa ? D : (D / 2);
            const float fbase = is_swa ? 10000.0f : 5000000.0f;

            ggml_tensor* inpSA = inpL;
            ggml_tensor* attn_inp = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));

            ggml_tensor* wqkv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, Q_DIM + 2 * KV_DIM);
            ggml_tensor* qkv = ggml_mul_mat(ctx, wqkv, attn_inp);
            const size_t k_off_bytes = static_cast<size_t>(Q_DIM + (bad_qkv_off && il == 0 ? 16 : 0)) * sizeof(float);
            const size_t v_off_bytes = static_cast<size_t>(Q_DIM + KV_DIM) * sizeof(float);
            ggml_tensor* q = ggml_view_3d(ctx, qkv, D, NH, M, D * sizeof(float), qkv->nb[1], 0);
            ggml_tensor* k = ggml_view_3d(ctx, qkv, D, NKV, M, D * sizeof(float), qkv->nb[1], k_off_bytes);
            ggml_tensor* v = ggml_view_3d(ctx, qkv, D, NKV, M, D * sizeof(float), qkv->nb[1], v_off_bytes);

            q = ggml_rope_ext(ctx, q, inp_pos, nullptr, rdim, GGML_ROPE_TYPE_NEOX, 0, fbase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, k, inp_pos, nullptr, rdim, GGML_ROPE_TYPE_NEOX, 0, fbase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor* kc = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, KV_DIM, max_seq, 1);
            ggml_tensor* vc = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, KV_DIM, max_seq, 1);
            // Cover both llama_kv_cache::cpy_k/cpy_v nested VIEW_2D(VIEW_3D(qkv)) (!v_trans) and CONT paths.
            ggml_tensor* k_flat = (il % 2 == 0)
                ? ggml_view_2d(ctx, k, KV_DIM, M, k->nb[2], 0)
                : ggml_reshape_2d(ctx, ggml_cont(ctx, k), KV_DIM, M);
            ggml_tensor* v_flat = (il % 2 == 0)
                ? ggml_view_2d(ctx, v, KV_DIM, M, v->nb[2], 0)
                : ggml_reshape_2d(ctx, ggml_cont(ctx, v), KV_DIM, M);
            ggml_tensor* ks = ggml_set_rows(ctx, kc, k_flat, is_swa ? k_idxs_swa : k_idxs_full);
            ggml_tensor* vs = ggml_set_rows(ctx, vc, v_flat, is_swa ? k_idxs_swa : k_idxs_full);
            kv_writes.push_back(ks);
            kv_writes.push_back(vs);

            ggml_tensor* kv_k = ggml_permute(ctx, ggml_view_3d(ctx, kc, D, NKV, max_seq, D * 2, KV_DIM * 2, 0), 0, 2, 1, 3);
            ggml_tensor* kv_v = ggml_permute(ctx, ggml_view_3d(ctx, vc, D, NKV, max_seq, D * 2, KV_DIM * 2, 0), 0, 2, 1, 3);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), kv_k, kv_v,
                                                  is_swa ? mask_swa : mask_full, 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
            ggml_tensor* cur = ggml_reshape_2d(ctx, fa, Q_DIM, M);

            if (il == 3 && inp_out_ids) {
                cur = ggml_get_rows(ctx, cur, inp_out_ids);
                attn_inp = ggml_get_rows(ctx, attn_inp, bad_gate_crop ? alt_out_ids : inp_out_ids);
                inpSA = ggml_get_rows(ctx, inpSA, inp_out_ids);
            }

            const int64_t m_cur = cur->ne[1];
            if (per_elem_gate) {
                ggml_tensor* gate = ggml_sigmoid(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, Q_DIM), attn_inp));
                cur = ggml_mul(ctx, cur, gate);
            } else if (bad_gate_shape && il == 0) {
                // Invalid broadcast shape: [2, NH, M] instead of [1, NH, M]
                ggml_tensor* gate = ggml_sigmoid(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, 2 * NH), attn_inp));
                cur = ggml_reshape_3d(ctx, cur, D, NH, m_cur);
                gate = ggml_reshape_3d(ctx, gate, 2, NH, m_cur);
                cur = ggml_mul(ctx, cur, gate);
                cur = ggml_reshape_2d(ctx, cur, Q_DIM, m_cur);
            } else {
                ggml_tensor* gate = ggml_sigmoid(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, NH), attn_inp));
                cur = ggml_reshape_3d(ctx, cur, D, NH, m_cur);
                gate = ggml_reshape_3d(ctx, gate, 1, NH, m_cur);
                cur = ggml_mul(ctx, cur, gate);
                cur = ggml_reshape_2d(ctx, cur, Q_DIM, m_cur);
            }

            cur = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, Q_DIM, H), cur);
            ggml_tensor* ffn_inp = ggml_add(ctx, cur, inpSA);

            ggml_tensor* fn = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-6f),
                                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* fg = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, FFN), fn);
            ggml_tensor* fu = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, FFN), fn);
            ggml_tensor* fd = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, FFN, H), ggml_geglu_erf_split(ctx, fg, fu));
            inpL = ggml_add(ctx, fd, ffn_inp);
        }

        ggml_tensor* out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f),
                                         ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, V), out_norm);
        ggml_tensor* term = with_argmax ? ggml_argmax(ctx, logits) : logits;

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        for (auto* kw : kv_writes) ggml_build_forward_expand(gf, kw);
        ggml_build_forward_expand(gf, term);

        const bool ok = match_transformer_llm_graph(gf, out);
        if (ok && !per_elem_gate) {
            for (const auto& ly : out.layers) {
                ASSERT_TRUE(ly.attn_gate_w != nullptr && ly.attn_gate_w->ne[1] == NH);
                ASSERT_TRUE(ly.wqkv != nullptr && ly.wqkv->ne[1] == Q_DIM + 2 * KV_DIM);
            }
        }
        ggml_free(ctx);
        return ok;
    };

    // 1. Prefill M=4 with last-layer inp_out_ids crop before per-head scalar gate
    {
        MatchedLlmGraph m;
        ASSERT_TRUE(build_graph(4, true, false, false, false, false, false, m));
        ASSERT_TRUE(m.crop_before_last_ffn);
        ASSERT_EQ(m.M, 4u);
        ASSERT_EQ(m.n_outputs, 1u);
        ASSERT_EQ(m.layers.size(), 4u);
        for (size_t i = 0; i < 4; ++i) {
            ASSERT_TRUE(m.layers[i].wqkv != nullptr);
            ASSERT_TRUE(m.layers[i].wq == nullptr && m.layers[i].wk == nullptr && m.layers[i].wv == nullptr);
            ASSERT_TRUE(m.layers[i].attn_output_gate);
            ASSERT_TRUE(m.layers[i].attn_output_gate_per_head);
            ASSERT_TRUE(m.layers[i].attn_gate_w != nullptr);
            ASSERT_TRUE(m.layers[i].ffn_glu_act == GluAct::GeluErf);
            ASSERT_EQ(m.layers[i].rope.n_dims, (i < 3) ? 64 : 32);
        }
    }

    // 2. Decode M=1 with argmax sampling tail + distinct structural hash vs per-element gate
    {
        MatchedLlmGraph m_head, m_elem;
        ASSERT_TRUE(build_graph(1, false, true, false, false, false, false, m_head));
        ASSERT_TRUE(build_graph(1, false, true, false, false, false, true, m_elem));
        ASSERT_TRUE(m_head.sampling_tail.valid && !m_head.has_unhandled_tail);
        ASSERT_TRUE(m_head.layers[0].attn_output_gate_per_head);
        ASSERT_TRUE(!m_elem.layers[0].attn_output_gate_per_head);
        ASSERT_TRUE(m_head.structural_hash != m_elem.structural_hash);
    }

    // 3. Negative counterexamples: bad broadcast shape, shifted wqkv slice offset, mismatched crop ids
    {
        MatchedLlmGraph b1, b2, b3;
        ASSERT_TRUE(!build_graph(4, false, false, true, false, false, false, b1));
        ASSERT_TRUE(!build_graph(4, false, false, false, true, false, false, b2));
        ASSERT_TRUE(!build_graph(4, true, false, false, false, true, false, b3));
    }
}

TEST_CASE(match_hybrid_shortconv_l7_swa_scalar_gate_4norm) {
    // Pure-topology hybrid graph:
    //   Layer 0: Gated shortconv (L_cache=7, d_conv=6) + Sandwich 4-Norm + SwiGLU
    //   Layer 1: SWA GQA (16/4, D=128, freq_base=1e4) + QK-Norm + per-head scalar attn_gate + Sandwich 4-Norm + SwiGLU
    //   Layer 2: Full GQA (16/4, D=128, freq_base=1e6, rope_freqs) + QK-Norm + per-head scalar attn_gate + Sandwich 4-Norm
    auto build_hybrid = [](int M, bool crop_last_layer, MatchedLlmGraph& out) -> bool {
        const int H = 256, FFN = 512, NH = 4, NKV = 2, D = 64, V = 128;
        const int L_CACHE = 7, D_CONV = 6, MAX_SWA = 64, MAX_FULL = 256;

        ggml_init_params p{128 * 1024 * 1024, nullptr, true};
        ggml_context* ctx = ggml_init(p);

        ggml_tensor* inp_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* k_idxs_swa = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* k_idxs_full = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* mask_swa = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_SWA, M);
        ggml_tensor* mask_full = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_FULL, M);
        ggml_tensor* rope_freqs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D / 2);

        std::vector<ggml_tensor*> side_effects;
        ggml_tensor* cur = inp_embd;

        for (int il = 0; il < 3; ++il) {
            ggml_tensor* prev = cur;
            ggml_tensor* an_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* xn = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-5f), an_w);
            ggml_tensor* op_out = nullptr;

            if (il == 0) {
                ggml_tensor* win = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, 3 * H);
                ggml_tensor* wconv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L_CACHE, H);
                ggml_tensor* wout = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, H);
                ggml_tensor* state_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D_CONV * H, 4);

                ggml_tensor* bcx = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, win, xn), 3 * H, M, 1);
                const size_t cb = static_cast<size_t>(H) * sizeof(float);
                ggml_tensor* b = ggml_view_3d(ctx, bcx, H, M, 1, bcx->nb[1], bcx->nb[2], 0);
                ggml_tensor* c = ggml_view_3d(ctx, bcx, H, M, 1, bcx->nb[1], bcx->nb[2], cb);
                ggml_tensor* x = ggml_view_3d(ctx, bcx, H, M, 1, bcx->nb[1], bcx->nb[2], 2 * cb);
                ggml_tensor* bx = ggml_transpose(ctx, ggml_mul(ctx, b, x));
                ggml_tensor* cs_view = ggml_view_2d(ctx, state_all, D_CONV * H, 1, state_all->nb[1], 0);
                ggml_tensor* conv_rs = ggml_reshape_3d(ctx, cs_view, D_CONV, H, 1);
                ggml_tensor* bx_cat = ggml_concat(ctx, conv_rs, bx, 0);
                ggml_tensor* new_st = ggml_view_3d(ctx, bx_cat, D_CONV, H, 1, bx_cat->nb[1], bx_cat->nb[2],
                                                   static_cast<size_t>(M) * bx_cat->nb[0]);
                side_effects.push_back(ggml_cpy(ctx, new_st, conv_rs));
                ggml_tensor* conv_out = ggml_ssm_conv(ctx, bx_cat, wconv);
                ggml_tensor* y = ggml_reshape_2d(ctx, ggml_mul(ctx, c, conv_out), H, M);
                op_out = ggml_mul_mat(ctx, wout, y);
            } else {
                const bool is_swa = (il == 1);
                const int max_s = is_swa ? MAX_SWA : MAX_FULL;
                ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, NH * D);
                ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, NKV * D);
                ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, NKV * D);
                ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, NH * D, H);
                ggml_tensor* wg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, NH);
                ggml_tensor* qnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                ggml_tensor* knw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                ggml_tensor* kc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, NKV * D, max_s);
                ggml_tensor* vc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, NKV * D, max_s);

                ggml_tensor* q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, xn), D, NH, M);
                ggml_tensor* k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, xn), D, NKV, M);
                ggml_tensor* v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wv, xn), D, NKV, M);
                q = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-5f), qnw);
                k = ggml_mul(ctx, ggml_rms_norm(ctx, k, 1e-5f), knw);
                q = ggml_rope_ext(ctx, q, inp_pos, is_swa ? nullptr : rope_freqs, D,
                                  GGML_ROPE_TYPE_NEOX, 0, is_swa ? 10000.0f : 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
                k = ggml_rope_ext(ctx, k, inp_pos, is_swa ? nullptr : rope_freqs, D,
                                  GGML_ROPE_TYPE_NEOX, 0, is_swa ? 10000.0f : 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

                side_effects.push_back(ggml_set_rows(ctx, kc, ggml_reshape_2d(ctx, k, NKV * D, M),
                                                     is_swa ? k_idxs_swa : k_idxs_full));
                side_effects.push_back(ggml_set_rows(ctx, vc, ggml_reshape_2d(ctx, v, NKV * D, M),
                                                     is_swa ? k_idxs_swa : k_idxs_full));

                ggml_tensor* k_v = ggml_permute(ctx, ggml_reshape_3d(ctx, kc, D, NKV, max_s), 0, 2, 1, 3);
                ggml_tensor* v_v = ggml_permute(ctx, ggml_reshape_3d(ctx, vc, D, NKV, max_s), 0, 2, 1, 3);
                ggml_tensor* q_p = ggml_permute(ctx, q, 0, 2, 1, 3);
                ggml_tensor* fa = ggml_flash_attn_ext(ctx, q_p, k_v, v_v,
                                                      is_swa ? mask_swa : mask_full,
                                                      1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
                ggml_tensor* attn_2d = ggml_reshape_2d(ctx, fa, NH * D, M);
                ggml_tensor* gate = ggml_sigmoid(ctx, ggml_mul_mat(ctx, wg, xn));
                ggml_tensor* attn_3d = ggml_reshape_3d(ctx, attn_2d, D, NH, M);
                ggml_tensor* gate_3d = ggml_reshape_3d(ctx, gate, 1, NH, M);
                ggml_tensor* gated = ggml_reshape_2d(ctx, ggml_mul(ctx, attn_3d, gate_3d), NH * D, M);
                op_out = ggml_mul_mat(ctx, wo, gated);
            }

            // Sandwich post-operator norm + optional last-layer GET_ROWS crop + Residual 1
            ggml_tensor* apn_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            op_out = ggml_mul(ctx, ggml_rms_norm(ctx, op_out, 1e-5f), apn_w);
            if (crop_last_layer && il == 2) {
                ggml_tensor* out_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
                op_out = ggml_get_rows(ctx, op_out, out_ids);
                prev = ggml_get_rows(ctx, prev, out_ids);
            }
            cur = ggml_add(ctx, op_out, prev);

            // Pre-FFN norm + SwiGLU + Sandwich post-FFN norm + Residual 2
            ggml_tensor* fn_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* fn = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-5f), fn_w);
            ggml_tensor* wg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, FFN);
            ggml_tensor* wu = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, FFN);
            ggml_tensor* wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, FFN, H);
            ggml_tensor* ffn = ggml_mul_mat(ctx, wd, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, fn),
                                                                       ggml_mul_mat(ctx, wu, fn)));
            ggml_tensor* fpn_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ffn = ggml_mul(ctx, ggml_rms_norm(ctx, ffn, 1e-5f), fpn_w);
            cur = ggml_add(ctx, ffn, cur);
        }

        ggml_tensor* out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-5f),
                                         ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, V), out_norm);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        for (auto* se : side_effects) ggml_build_forward_expand(gf, se);
        ggml_build_forward_expand(gf, logits);

        const bool ok = match_transformer_llm_graph(gf, out);
        ggml_free(ctx);
        return ok;
    };

    MatchedLlmGraph m;
    ASSERT_TRUE(build_hybrid(4, false, m));
    ASSERT_TRUE(m.has_shortconv);
    ASSERT_EQ(m.layers.size(), 3u);
    ASSERT_TRUE(m.layers[0].is_shortconv);
    ASSERT_EQ(m.layers[0].shortconv_kernel, 7u);
    ASSERT_TRUE(m.layers[0].attn_post_norm_w != nullptr && m.layers[0].ffn_post_norm_w != nullptr);
    ASSERT_TRUE(!m.layers[1].is_shortconv && !m.layers[2].is_shortconv);
    ASSERT_TRUE(m.layers[1].attn_output_gate && m.layers[1].attn_output_gate_per_head);
    ASSERT_TRUE(m.layers[2].attn_output_gate && m.layers[2].attn_output_gate_per_head);
    ASSERT_TRUE(m.layers[1].q_norm_w != nullptr && m.layers[1].k_norm_w != nullptr);
    ASSERT_NEAR(m.layers[1].rope.freq_base, 10000.0f, 1e-3f);
    ASSERT_NEAR(m.layers[2].rope.freq_base, 1000000.0f, 1e-1f);
    ASSERT_TRUE(m.layers[1].rope.freq_factors == nullptr && m.layers[2].rope.freq_factors != nullptr);
    ASSERT_TRUE(m.layers[1].kq_mask != m.layers[2].kq_mask);

    // Also verify last-layer post-operator RMSNorm preceding GET_ROWS(inp_out_ids)
    MatchedLlmGraph m_crop;
    ASSERT_TRUE(build_hybrid(4, true, m_crop));
    ASSERT_TRUE(m_crop.has_shortconv);
    ASSERT_TRUE(m_crop.crop_before_last_ffn);
    ASSERT_EQ(m_crop.n_outputs, 1u);
    ASSERT_EQ(m_crop.layers.size(), 3u);
    ASSERT_TRUE(m_crop.layers[2].attn_post_norm_w != nullptr);
    ASSERT_TRUE(m_crop.layers[2].ffn_post_norm_w != nullptr);
}

TEST_CASE(match_hybrid_conv2d_gqa_vision_tower) {
    // Pure-topology hybrid vision tower:
    //   patch_conv2d (16x16) -> embedding_rms_norm ->
    //   Block 0: RMSNorm + Gated Conv2D_DW(3x3) + RMSNorm + SwiGLU
    //   Block 1: RMSNorm + GQA (16/8, D=64) + QK-Norm + 2D Vision RoPE + RMSNorm + SwiGLU
    //   Tail: LayerNorm -> 2x2 Spatial Interleave -> mm0 + GELU_ERF + mm1
    auto build_vis = [](int conv_dil, MatchedVitGraph& out) -> bool {
        const int P = 16, GW = 8, GH = 8, S = GW * GH;
        const int H = 1024, FFN = 2560, NH = 16, NKV = 8, D = 64, PROJ = 2048;

        ggml_init_params p{128 * 1024 * 1024, nullptr, true};
        ggml_context* ctx = ggml_init(p);

        ggml_tensor* raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, GW * P, GH * P, 3, 1);
        ggml_tensor* pw0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, P, P, 3, H);
        ggml_tensor* en_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S * 4);

        ggml_tensor* inp = ggml_conv_2d(ctx, pw0, raw, P, P, 0, 0, 1, 1);
        inp = ggml_reshape_2d(ctx, inp, S, H);
        inp = ggml_cont(ctx, ggml_transpose(ctx, inp));
        inp = ggml_mul(ctx, ggml_rms_norm(ctx, inp, 1e-5f), en_w);

        ggml_tensor* cur = inp;
        // Layer 0: Gated Spatial Conv2D_DW(3x3) + SwiGLU
        {
            ggml_tensor* ln1 = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-5f),
                                        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* win = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, 3 * H);
            ggml_tensor* wsp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, 1, H);
            ggml_tensor* wout = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H);
            ggml_tensor* proj = ggml_mul_mat(ctx, win, ln1);
            ggml_tensor* first = ggml_view_2d(ctx, proj, H, S, proj->nb[1], 0);
            ggml_tensor* mid = ggml_view_2d(ctx, proj, H, S, proj->nb[1], ggml_row_size(proj->type, H));
            ggml_tensor* third = ggml_view_2d(ctx, proj, H, S, proj->nb[1], ggml_row_size(proj->type, 2 * H));
            ggml_tensor* gated = ggml_mul(ctx, first, third);
            ggml_tensor* g3 = ggml_reshape_4d(ctx, gated, H, GW, GH, 1);
            ggml_tensor* g2 = ggml_cont(ctx, ggml_permute(ctx, g3, 2, 0, 1, 3));
            ggml_tensor* dw = ggml_conv_2d_dw_direct(ctx, wsp, g2, 1, 1, conv_dil, conv_dil, conv_dil, conv_dil);
            ggml_tensor* cout = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, dw, 1, 2, 0, 3)), H, S);
            ggml_tensor* op = ggml_mul_mat(ctx, wout, ggml_mul(ctx, mid, cout));
            cur = ggml_add(ctx, op, cur);

            ggml_tensor* ln2 = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-5f),
                                        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* wg = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, FFN);
            ggml_tensor* wu = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, FFN);
            ggml_tensor* wd = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, FFN, H);
            ggml_tensor* ffn = ggml_mul_mat(ctx, wd, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, ln2),
                                                                       ggml_mul_mat(ctx, wu, ln2)));
            cur = ggml_add(ctx, cur, ffn);
        }
        // Layer 1: GQA (16/8) + QK-Norm + 2D Vision RoPE + SwiGLU
        {
            ggml_tensor* ln1 = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-5f),
                                        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, NH * D);
            ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, NKV * D);
            ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, NKV * D);
            ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, NH * D, H);
            ggml_tensor* qnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
            ggml_tensor* knw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
            ggml_tensor* q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, ln1), D, NH, S);
            ggml_tensor* k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, ln1), D, NKV, S);
            ggml_tensor* v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wv, ln1), D, NKV, S);
            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-5f), qnw);
            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, 1e-5f), knw);
            int sects[4] = {D / 4, D / 4, 0, 0};
            q = ggml_rope_multi(ctx, q, positions, nullptr, D / 2, sects, GGML_ROPE_TYPE_VISION,
                                32768, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            k = ggml_rope_multi(ctx, k, positions, nullptr, D / 2, sects, GGML_ROPE_TYPE_VISION,
                                32768, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3),
                                                  ggml_cast(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), GGML_TYPE_F16),
                                                  ggml_cast(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), GGML_TYPE_F16),
                                                  nullptr, 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
            ggml_tensor* op = ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, NH * D, S));
            cur = ggml_add(ctx, op, cur);

            ggml_tensor* ln2 = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-5f),
                                        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* wg = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, FFN);
            ggml_tensor* wu = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, FFN);
            ggml_tensor* wd = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, FFN, H);
            ggml_tensor* ffn = ggml_mul_mat(ctx, wd, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, ln2),
                                                                       ggml_mul_mat(ctx, wu, ln2)));
            cur = ggml_add(ctx, cur, ffn);
        }

        // Projector input LayerNorm + 2x2 Spatial Interleave + GELU_ERF MLP
        ggml_tensor* pn_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* pn_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, 1e-6f), pn_w), pn_b);
        cur = ggml_cont_4d(ctx, cur, H * 2, GW / 2, GH, 1);
        cur = ggml_reshape_4d(ctx, cur, H * 2, GW / 2, 2, GH / 2);
        cur = ggml_permute(ctx, cur, 0, 2, 1, 3);
        cur = ggml_cont_3d(ctx, cur, H, S, 1);
        cur = ggml_reshape_3d(ctx, cur, H * 4, S / 4, 1);
        ggml_tensor* mm0_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H * 4, PROJ);
        ggml_tensor* mm0_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, PROJ);
        ggml_tensor* mm1_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, PROJ, PROJ);
        ggml_tensor* mm1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, PROJ);
        cur = ggml_add(ctx, ggml_mul_mat(ctx, mm0_w, cur), mm0_b);
        cur = ggml_gelu_erf(ctx, cur);
        cur = ggml_add(ctx, ggml_mul_mat(ctx, mm1_w, cur), mm1_b);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_build_forward_expand(gf, cur);
        const bool ok = match_vision_vit_graph(gf, out);
        ggml_free(ctx);
        return ok;
    };

    MatchedVitGraph vit;
    ASSERT_TRUE(build_vis(1, vit));
    ASSERT_TRUE(vit.has_patch_embed);
    ASSERT_TRUE(vit.has_pre_embd_norm && vit.pre_embd_norm_w != nullptr);
    ASSERT_EQ(vit.layers.size(), 2u);
    ASSERT_TRUE(vit.layers[0].is_conv2d_layer);
    ASSERT_EQ(vit.layers[0].conv2d_kh, 3u);
    ASSERT_EQ(vit.layers[0].conv2d_kw, 3u);
    ASSERT_EQ(vit.layers[0].conv2d_grid_w, 8u);
    ASSERT_EQ(vit.layers[0].conv2d_grid_h, 8u);
    ASSERT_TRUE(!vit.layers[1].is_conv2d_layer);
    ASSERT_EQ(vit.layers[1].n_heads, 16u);
    ASSERT_EQ(vit.layers[1].n_kv_heads, 8u);
    ASSERT_EQ(vit.layers[1].head_dim, 64u);
    ASSERT_TRUE(vit.layers[1].q_norm_w != nullptr && vit.layers[1].k_norm_w != nullptr);
    ASSERT_TRUE(vit.has_post_ln && vit.post_ln_w != nullptr && vit.post_ln_b != nullptr);
    ASSERT_TRUE(vit.has_merger && vit.merger_interleave_2x2 && vit.mm0_gelu_erf);
    ASSERT_EQ(vit.merger_grid_w, 8u);
    ASSERT_EQ(vit.merger_grid_h, 8u);
    ASSERT_EQ(vit.projection_dim, 2048u);

    // Negative counterexample: stride=2 conv2d must not match layer 0 (so stack stops at layer 1 only)
    MatchedVitGraph neg;
    ASSERT_TRUE(build_vis(2, neg));
    ASSERT_EQ(neg.layers.size(), 1u);
    ASSERT_TRUE(!neg.layers[0].is_conv2d_layer);
}

TEST_CASE(graph_match_swa_full_sinks_swiglu_oai_moe_bias) {
    auto build_graph = [](bool with_sinks, bool with_exps_bias, MatchedLlmGraph& out) -> bool {
        const int64_t H = 256, D = 64, NH = 8, NKV = 2, Q_DIM = NH * D, KV_DIM = NKV * D;
        const int64_t E = 8, K_TOP = 2, EF = 256, V = 512, M = 4;
        const size_t mem_sz = 16u * 1024u * 1024u;
        ggml_init_params p{mem_sz, nullptr, true};
        ggml_context* ctx = ggml_init(p);

        ggml_tensor* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, V);
        ggml_tensor* tok_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* k_idxs_swa = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* k_idxs_full = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* mask_swa = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, M);
        ggml_tensor* mask_full = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, M);

        ggml_tensor* inpL = ggml_get_rows(ctx, tok_embd, tok_ids);
        std::vector<ggml_tensor*> kv_writes;
        for (int il = 0; il < 2; ++il) {
            const bool is_swa = (il % 2 == 0);
            const int64_t max_seq = is_swa ? 128 : 256;
            ggml_tensor* inpSA = inpL;

            ggml_tensor* cur = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-5f),
                                        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* q = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, Q_DIM), cur),
                                      ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Q_DIM));
            ggml_tensor* k = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, KV_DIM), cur),
                                      ggml_new_tensor_1d(ctx, GGML_TYPE_F32, KV_DIM));
            ggml_tensor* v = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, KV_DIM), cur),
                                      ggml_new_tensor_1d(ctx, GGML_TYPE_F32, KV_DIM));

            q = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, q, D, NH, M), inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 4096,
                              150000.0f, 1.0f / 32.0f, 1.0f, 1.0f, 32.0f, 1.0f);
            k = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, k, D, NKV, M), inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 4096,
                              150000.0f, 1.0f / 32.0f, 1.0f, 1.0f, 32.0f, 1.0f);

            ggml_tensor* kc = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, KV_DIM, max_seq);
            ggml_tensor* vc = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, KV_DIM, max_seq);
            kv_writes.push_back(ggml_set_rows(ctx, kc, ggml_reshape_2d(ctx, k, KV_DIM, M), is_swa ? k_idxs_swa : k_idxs_full));
            kv_writes.push_back(ggml_set_rows(ctx, vc, ggml_reshape_2d(ctx, v, KV_DIM, M), is_swa ? k_idxs_swa : k_idxs_full));

            ggml_tensor* kv_k = ggml_permute(ctx, ggml_view_3d(ctx, kc, D, NKV, max_seq, D * 2, KV_DIM * 2, 0), 0, 2, 1, 3);
            ggml_tensor* kv_v = ggml_permute(ctx, ggml_view_3d(ctx, vc, D, NKV, max_seq, D * 2, KV_DIM * 2, 0), 0, 2, 1, 3);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), kv_k, kv_v,
                                                  is_swa ? mask_swa : mask_full, 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
            if (with_sinks) {
                ggml_flash_attn_ext_set_sinks(fa, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NH));
            }
            cur = ggml_reshape_2d(ctx, fa, Q_DIM, M);
            cur = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, Q_DIM, H), cur),
                           ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* ffn_inp = ggml_add(ctx, cur, inpSA);

            ggml_tensor* fn = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-5f),
                                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            // Router with bias + SOFTMAX_WEIGHT (top-k on logits, then softmax on top-k)
            ggml_tensor* logits = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, E), fn),
                                           ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E));
            ggml_tensor* selected = ggml_view_2d(ctx, ggml_argsort(ctx, logits, GGML_SORT_ORDER_DESC), K_TOP, M,
                                                 E * sizeof(int32_t), 0);
            ggml_tensor* probs = ggml_soft_max(ctx, ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, logits, 1, E, M), selected), K_TOP, M));
            ggml_tensor* weights = ggml_reshape_3d(ctx, probs, 1, K_TOP, M);

            ggml_tensor* fn3 = ggml_reshape_3d(ctx, fn, H, 1, M);
            ggml_tensor* g_exp = ggml_mul_mat_id(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, H, EF, E), fn3, selected);
            ggml_tensor* u_exp = ggml_mul_mat_id(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, H, EF, E), fn3, selected);
            if (with_exps_bias) {
                g_exp = ggml_add_id(ctx, g_exp, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, EF, E), selected);
                u_exp = ggml_add_id(ctx, u_exp, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, EF, E), selected);
            }
            ggml_tensor* act = ggml_swiglu_oai(ctx, g_exp, u_exp, 1.702f, 7.0f);
            ggml_tensor* d_exp = ggml_mul_mat_id(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, EF, H, E), act, selected);
            if (with_exps_bias) {
                d_exp = ggml_add_id(ctx, d_exp, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, E), selected);
            }
            d_exp = ggml_mul(ctx, d_exp, weights);
            ggml_tensor* e0 = ggml_view_2d(ctx, d_exp, H, M, d_exp->nb[2], 0);
            ggml_tensor* e1 = ggml_view_2d(ctx, d_exp, H, M, d_exp->nb[2], d_exp->nb[1]);
            inpL = ggml_add(ctx, ggml_add(ctx, e0, e1), ffn_inp);
        }

        ggml_tensor* out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-5f),
                                         ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, V), out_norm);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        for (auto* kw : kv_writes) ggml_build_forward_expand(gf, kw);
        ggml_build_forward_expand(gf, logits);

        const bool ok = match_transformer_llm_graph(gf, out);
        ggml_free(ctx);
        return ok;
    };

    MatchedLlmGraph m_full, m_nosinks, m_nobias;
    ASSERT_TRUE(build_graph(true, true, m_full));
    ASSERT_TRUE(build_graph(false, true, m_nosinks));
    ASSERT_TRUE(build_graph(true, false, m_nobias));

    ASSERT_EQ(m_full.layers.size(), 2u);
    ASSERT_TRUE(m_full.has_moe);
    ASSERT_TRUE(m_full.structural_hash != m_nosinks.structural_hash);
    ASSERT_TRUE(m_full.structural_hash != m_nobias.structural_hash);
    for (size_t i = 0; i < 2u; ++i) {
        const auto& ly = m_full.layers[i];
        ASSERT_TRUE(ly.attn_sinks != nullptr);
        ASSERT_TRUE(ly.wo_b != nullptr);
        ASSERT_TRUE(ly.is_moe);
        ASSERT_TRUE(ly.moe.gating_func == MoeGatingFunc::SoftmaxWeight);
        ASSERT_TRUE(ly.moe.gate_inp_b != nullptr);
        ASSERT_TRUE(ly.moe.gate_exps_b != nullptr);
        ASSERT_TRUE(ly.moe.up_exps_b != nullptr);
        ASSERT_TRUE(ly.moe.down_exps_b != nullptr);
        ASSERT_TRUE(ly.moe.glu_act == GluAct::SwigluOai);
        ASSERT_TRUE(std::fabs(ly.moe.glu_alpha - 1.702f) < 1e-5f);
        ASSERT_TRUE(std::fabs(ly.moe.glu_limit - 7.0f) < 1e-5f);
    }
}

TEST_CASE(gdn_3d_state_and_pre_norm_output_crop_matching_and_fallback) {
    // 1. Matcher test: 3D GDN state [d*d*H, K, B, 1] (op_params[0] = 0) + trailing RESHAPE_2D
    //    on linear_attn_out + pre-output_norm GET_ROWS(cur, inp_out_ids).
    auto build_3d_gdn_llm = [](int64_t K_snaps, int64_t n_out, MatchedLlmGraph& out,
                               ggml_tensor*& out_ids_ptr) -> bool {
        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const int64_t H = 512, FFN = 512, V = 512, M = 4;
        const int64_t d = 128, nk = 2, nv = 4, conv_k = 4;
        const int64_t v_dim = d * nv;
        const int64_t qkv_dim = d * nk * 2 + v_dim;
        const int64_t s_row = d * d * nv;

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M);
        ggml_tensor* r_l = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, qkv_dim * (conv_k - 1), 1);
        ggml_tensor* s_l = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s_row * K_snaps, 1);

        ggml_tensor* an = ggml_mul(ctx, ggml_rms_norm(ctx, inp, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        ggml_tensor* qkv = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, qkv_dim), an);
        ggml_tensor* z = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, v_dim), an);
        ggml_tensor* alpha = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, nv), an);
        ggml_tensor* beta_lin = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, nv), an);

        ggml_tensor* conv_state = ggml_view_3d(ctx, r_l, conv_k - 1, qkv_dim, 1,
                                               sizeof(float) * (conv_k - 1), r_l->nb[1], 0);
        ggml_tensor* qkv_3d = ggml_permute(ctx, ggml_reshape_3d(ctx, qkv, qkv_dim, M, 1), 1, 0, 2, 3);
        ggml_tensor* conv_in = ggml_concat(ctx, conv_state, ggml_cont(ctx, qkv_3d), 0);
        ggml_tensor* new_conv = ggml_view_3d(ctx, conv_in, conv_k - 1, qkv_dim, 1,
                                             conv_in->nb[1], conv_in->nb[2], sizeof(float) * M);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, new_conv, conv_state));

        ggml_tensor* conv_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, conv_k, qkv_dim);
        ggml_tensor* conv_out = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, conv_w));
        ggml_tensor* q_s = ggml_l2_norm(ctx, ggml_view_4d(ctx, conv_out, d, nk, M, 1,
                                                          sizeof(float) * d, conv_out->nb[1], conv_out->nb[2], 0), 1e-6f);
        ggml_tensor* k_s = ggml_l2_norm(ctx, ggml_view_4d(ctx, conv_out, d, nk, M, 1,
                                                          sizeof(float) * d, conv_out->nb[1], conv_out->nb[2],
                                                          sizeof(float) * nk * d), 1e-6f);
        ggml_tensor* v_s = ggml_view_4d(ctx, conv_out, d, nv, M, 1,
                                        sizeof(float) * d, conv_out->nb[1], conv_out->nb[2],
                                        sizeof(float) * 2 * nk * d);
        ggml_tensor* dt_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nv);
        ggml_tensor* ssm_a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nv);
        ggml_tensor* g = ggml_reshape_4d(ctx, ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt_b)), ssm_a),
                                         1, nv, M, 1);
        ggml_tensor* beta = ggml_reshape_4d(ctx, ggml_sigmoid(ctx, beta_lin), 1, nv, M, 1);

        // 3D snapshot state [d*d*H, K, B, 1] with op_params[0] = 0
        ggml_tensor* s_state = ggml_view_3d(ctx, s_l, s_row, K_snaps, 1,
                                            sizeof(float) * s_row, s_l->nb[1], 0);
        ggml_tensor* gdn_out = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, v_dim * M + s_row * K_snaps);
        gdn_out->op = GGML_OP_GATED_DELTA_NET;
        gdn_out->src[0] = q_s;
        gdn_out->src[1] = k_s;
        gdn_out->src[2] = v_s;
        gdn_out->src[3] = g;
        gdn_out->src[4] = beta;
        gdn_out->src[5] = s_state;
        const int32_t zero_param = 0;
        std::memcpy(gdn_out->op_params, &zero_param, sizeof(zero_param));

        ggml_tensor* attn = ggml_view_4d(ctx, gdn_out, d, nv, M, 1,
                                         sizeof(float) * d, sizeof(float) * v_dim, sizeof(float) * v_dim * M, 0);
        ggml_tensor* new_s = ggml_view_3d(ctx, gdn_out, s_row, K_snaps, 1,
                                          sizeof(float) * s_row, sizeof(float) * s_row * K_snaps,
                                          sizeof(float) * v_dim * M);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, new_s, s_state));

        ggml_tensor* norm = ggml_mul(ctx, ggml_rms_norm(ctx, attn, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d));
        ggml_tensor* act = ggml_silu(ctx, ggml_reshape_4d(ctx, z, d, nv, M, 1));
        ggml_tensor* gated = ggml_reshape_3d(ctx, ggml_mul(ctx, norm, act), v_dim, M, 1);
        ggml_tensor* ssm_o = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, v_dim, H), gated);
        // Trailing reshape_2d on linear_attn_out (as in ggml 0.13.1 hybrid graphs)
        ssm_o = ggml_reshape_2d(ctx, ssm_o, H, M);

        ggml_tensor* ffn_inp = ggml_add(ctx, ssm_o, inp);
        ggml_tensor* fn = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        ggml_tensor* ffn_act = ggml_swiglu_split(ctx,
                                                 ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, FFN), fn),
                                                 ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, FFN), fn));
        ggml_tensor* inpL = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, FFN, H), ffn_act), ffn_inp);

        // Pre-output_norm row selection: GET_ROWS(inpL, inp_out_ids) -> output_norm -> lm_head
        ggml_tensor* ids_base = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, std::max<int64_t>(1, n_out));
        ggml_tensor* out_ids = (n_out == 0) ? ggml_view_1d(ctx, ids_base, 0, 0) : ids_base;
        out_ids_ptr = out_ids;
        ggml_tensor* cropped = ggml_get_rows(ctx, inpL, out_ids);
        ggml_tensor* out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, cropped, 1e-6f),
                                         ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        ggml_tensor* logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, V), out_norm);
        ggml_build_forward_expand(gf, logits);

        const bool ok = match_transformer_llm_graph(gf, out);
        ggml_free(ctx);
        return ok;
    };

    MatchedLlmGraph m_k1, m_k1_zero, m_k2;
    ggml_tensor *ids1 = nullptr, *ids0 = nullptr, *ids2 = nullptr;
    ASSERT_TRUE(build_3d_gdn_llm(1, 1, m_k1, ids1));
    ASSERT_EQ(m_k1.layers.size(), 1u);
    ASSERT_TRUE(m_k1.layers[0].is_gdn);
    ASSERT_TRUE(m_k1.inp_out_ids == ids1);
    ASSERT_TRUE(m_k1.inp_prune_keep == nullptr);
    ASSERT_EQ(m_k1.n_outputs, 1u);

    ASSERT_TRUE(build_3d_gdn_llm(1, 0, m_k1_zero, ids0));
    ASSERT_EQ(m_k1_zero.layers.size(), 1u);
    ASSERT_TRUE(m_k1_zero.inp_out_ids == ids0);
    ASSERT_TRUE(m_k1_zero.inp_prune_keep == nullptr);
    ASSERT_EQ(m_k1_zero.n_outputs, 0u);

    ASSERT_TRUE(!build_3d_gdn_llm(2, 1, m_k2, ids2));

    // 2. Backend supports_op & numerical fallback parity for 3D GDN (K=2, B=2)
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CV84X6");
    if (!dev && !g_plugin_path.empty()) {
        ggml_backend_load(g_plugin_path.c_str());
        dev = ggml_backend_dev_by_name("CV84X6");
    }
    ASSERT_TRUE(dev != nullptr);
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    ASSERT_TRUE(be != nullptr);
    {
        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const int64_t d = 128, H = 2, T = 3, B = 2, K = 2;
        const int64_t s_row = d * d * H;
        ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, 1, T, B);
        ggml_tensor* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, 1, T, B);
        ggml_tensor* v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, H, T, B);
        ggml_tensor* g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, B);
        ggml_tensor* beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, B);
        ggml_tensor* st = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s_row, K, B);

        ggml_tensor* out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d * H, (T + K * d) * B);
        out->op = GGML_OP_GATED_DELTA_NET;
        out->src[0] = q;
        out->src[1] = k;
        out->src[2] = v;
        out->src[3] = g;
        out->src[4] = beta;
        out->src[5] = st;
        const int32_t zero_param = 0;
        std::memcpy(out->op_params, &zero_param, sizeof(zero_param));
        ASSERT_TRUE(ggml_backend_dev_supports_op(dev, out));

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ASSERT_TRUE(buf != nullptr);
        auto fill_det = [](ggml_tensor* t, int seed, float scale) {
            std::vector<float> vals(static_cast<size_t>(ggml_nelements(t)));
            for (size_t i = 0; i < vals.size(); ++i) {
                vals[i] = std::sin(static_cast<float>((i + 1) * seed) * 0.17f) * scale;
            }
            ggml_backend_tensor_set(t, vals.data(), 0, vals.size() * sizeof(float));
            return vals;
        };
        auto qv = fill_det(q, 3, 0.1f);
        auto kv = fill_det(k, 5, 0.1f);
        auto vv = fill_det(v, 7, 0.2f);
        auto gv = fill_det(g, 11, -0.05f);
        auto bv = fill_det(beta, 13, 0.25f);
        for (float& x : bv) x = std::fabs(x) + 0.1f;
        ggml_backend_tensor_set(beta, bv.data(), 0, bv.size() * sizeof(float));
        auto sv = fill_det(st, 17, 0.05f);

        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);

        std::vector<float> got(static_cast<size_t>(ggml_nelements(out)), 0.0f);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

        // Exact scalar reference for 3D GDN (K=2 snapshots = last 2 tokens in chronological order)
        std::vector<float> ref(got.size(), 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(d));
        const size_t attn_elems = static_cast<size_t>(d * H * T * B);
        const size_t snap_elems = static_cast<size_t>(s_row * B);
        for (int64_t b_i = 0; b_i < B; ++b_i) {
            for (int64_t h_i = 0; h_i < H; ++h_i) {
                std::vector<float> sw(static_cast<size_t>(d * d));
                std::memcpy(sw.data(),
                            sv.data() + static_cast<size_t>(b_i * s_row * K + h_i * d * d),
                            sw.size() * sizeof(float));
                for (int64_t t_i = 0; t_i < T; ++t_i) {
                    const float* qd = qv.data() + static_cast<size_t>((b_i * T + t_i) * d);
                    const float* kd = kv.data() + static_cast<size_t>((b_i * T + t_i) * d);
                    const float* vd = vv.data() + static_cast<size_t>(((b_i * T + t_i) * H + h_i) * d);
                    const float eg = std::exp(gv[static_cast<size_t>((b_i * T + t_i) * H + h_i)]);
                    const float bval = bv[static_cast<size_t>((b_i * T + t_i) * H + h_i)];
                    for (float& x : sw) x *= eg;
                    for (int64_t j = 0; j < d; ++j) {
                        float sum = 0.0f;
                        for (int64_t i = 0; i < d; ++i) sum += sw[static_cast<size_t>(j * d + i)] * kd[i];
                        const float dj = (vd[j] - sum) * bval;
                        for (int64_t i = 0; i < d; ++i) sw[static_cast<size_t>(j * d + i)] += dj * kd[i];
                    }
                    float* ao = ref.data() + static_cast<size_t>(((b_i * T + t_i) * H + h_i) * d);
                    for (int64_t j = 0; j < d; ++j) {
                        float sum = 0.0f;
                        for (int64_t i = 0; i < d; ++i) sum += sw[static_cast<size_t>(j * d + i)] * qd[i];
                        ao[j] = sum * scale;
                    }
                    const int64_t slot = t_i - (T - K);
                    if (slot >= 0 && slot < K) {
                        std::memcpy(ref.data() + attn_elems + static_cast<size_t>(slot) * snap_elems +
                                        static_cast<size_t>((b_i * H + h_i) * d * d),
                                    sw.data(), sw.size() * sizeof(float));
                    }
                }
            }
        }
        float max_diff = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
        }
        ASSERT_TRUE(max_diff < 1e-4f);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(be);
}

TEST_CASE(vit_layer_template_reuse_multires_deepstack_eviction) {
    if (g_plugin_path.empty()) return;
    setenv("GGML_BACKEND_PATH", g_plugin_path.c_str(), 1);
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CV84X6");
    ASSERT_TRUE(dev != nullptr);

    struct ScopedEnv {
        const char* name;
        bool had_prev = false;
        std::string prev;
        ScopedEnv(const char* n, const char* val) : name(n) {
            if (const char* cur = std::getenv(n)) {
                had_prev = true;
                prev = cur;
            }
            setenv(n, val, 1);
        }
        ~ScopedEnv() {
            if (had_prev) setenv(name, prev.c_str(), 1);
            else unsetenv(name);
        }
    };

    auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b, float& max_abs) -> double {
        ASSERT_EQ(a.size(), b.size());
        double dot = 0.0, na = 0.0, nb = 0.0;
        max_abs = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            ASSERT_TRUE(std::isfinite(a[i]));
            ASSERT_TRUE(std::isfinite(b[i]));
            dot += static_cast<double>(a[i]) * b[i];
            na += static_cast<double>(a[i]) * a[i];
            nb += static_cast<double>(b[i]) * b[i];
            max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
        }
        return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : (max_abs == 0.0f ? 1.0 : 0.0);
    };

    auto fill_tensor = [](ggml_tensor* t, std::mt19937& rng, bool is_norm = false) {
        const size_t n = static_cast<size_t>(ggml_nelements(t));
        std::uniform_real_distribution<float> dist(is_norm ? 0.85f : -0.06f, is_norm ? 1.15f : 0.06f);
        if (t->type == GGML_TYPE_F32) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
            ggml_backend_tensor_set(t, v.data(), 0, n * sizeof(float));
        } else if (t->type == GGML_TYPE_BF16) {
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(dist(rng));
            ggml_backend_tensor_set(t, v.data(), 0, n * sizeof(uint16_t));
        }
    };

    struct VitTestCfg {
        int n_layers = 6;
        int H = 256;
        int ffn = 512;
        int n_heads = 4;
        int proj_dim = 320;
        bool deepstack = false;
        bool misalign_layers = false;
        bool custom_rmsnorm_glu_qknorm = false;
    };

    // Build & execute one ViT graph on a backend and return output F32 vector
    auto run_vit_graph = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft,
                             const VitTestCfg& cfg,
                             const std::vector<std::pair<int, int>>& grids,
                             uint32_t seed) -> std::vector<std::vector<float>> {
        const int H = cfg.H, ffn = cfg.ffn, n_heads = cfg.n_heads;
        const int D = H / n_heads;
        const int proj_dim = cfg.proj_dim;
        ggml_context* wctx = ggml_init({8ULL * 1024ULL * 1024ULL, nullptr, true});
        ASSERT_TRUE(wctx != nullptr);

        struct LayerW {
            ggml_tensor *ln1_w = nullptr, *ln1_b = nullptr;
            ggml_tensor *qkv_w = nullptr, *qkv_b = nullptr;
            ggml_tensor *q_w = nullptr, *k_w = nullptr, *v_w = nullptr;
            ggml_tensor *q_norm_w = nullptr, *k_norm_w = nullptr;
            ggml_tensor *o_w = nullptr, *o_b = nullptr, *attn_post_w = nullptr;
            ggml_tensor *ln2_w = nullptr, *ln2_b = nullptr;
            ggml_tensor *gate_w = nullptr, *fc1_w = nullptr, *fc1_b = nullptr;
            ggml_tensor *fc2_w = nullptr, *fc2_b = nullptr, *ffn_post_w = nullptr;
        };
        ggml_tensor* misalign_blob = cfg.misalign_layers
                                         ? ggml_new_tensor_1d(wctx, GGML_TYPE_F32, (cfg.n_layers + 2) * (H + 64))
                                         : nullptr;
        std::vector<LayerW> lw(cfg.n_layers);
        for (int i = 0; i < cfg.n_layers; ++i) {
            auto& l = lw[i];
            if (cfg.misalign_layers) {
                const size_t base_off = static_cast<size_t>(i) * (static_cast<size_t>(H) * sizeof(float) + 256u);
                const size_t shift = static_cast<size_t>((i * 64) % 256);
                l.ln1_w = ggml_view_1d(wctx, misalign_blob, H, base_off + shift);
            } else {
                l.ln1_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            }
            if (!cfg.custom_rmsnorm_glu_qknorm) {
                l.ln1_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
                l.qkv_w = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, H, 3 * H);
                l.qkv_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, 3 * H);
                l.o_w = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, H, H);
                l.o_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
                l.ln2_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
                l.ln2_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
                l.fc1_w = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, H, ffn);
                l.fc1_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, ffn);
                l.fc2_w = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, ffn, H);
                l.fc2_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            } else {
                l.q_w = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, H, H);
                l.k_w = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, H, H);
                l.v_w = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, H, H);
                l.q_norm_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, D);
                l.k_norm_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, D);
                l.o_w = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, H, H);
                l.attn_post_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
                l.ln2_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
                l.gate_w = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, H, ffn);
                l.fc1_w = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, H, ffn);
                l.fc2_w = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, ffn, H);
                l.ffn_post_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            }
        }
        ggml_tensor* post_ln_w = cfg.custom_rmsnorm_glu_qknorm ? nullptr : ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* post_ln_b = cfg.custom_rmsnorm_glu_qknorm ? nullptr : ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* mm0_w = cfg.custom_rmsnorm_glu_qknorm ? nullptr : ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, H * 4, H * 4);
        ggml_tensor* mm0_b = cfg.custom_rmsnorm_glu_qknorm ? nullptr : ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H * 4);
        ggml_tensor* mm1_w = cfg.custom_rmsnorm_glu_qknorm ? nullptr : ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, H * 4, proj_dim);
        ggml_tensor* mm1_b = cfg.custom_rmsnorm_glu_qknorm ? nullptr : ggml_new_tensor_1d(wctx, GGML_TYPE_F32, proj_dim);

        struct DsW {
            ggml_tensor *ln_w, *ln_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b;
        };
        std::vector<DsW> dsw;
        if (cfg.deepstack) {
            dsw.resize(2);
            for (auto& ds : dsw) {
                ds.ln_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H * 4);
                ds.ln_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H * 4);
                ds.fc1_w = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, H * 4, H * 4);
                ds.fc1_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H * 4);
                ds.fc2_w = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, H * 4, proj_dim);
                ds.fc2_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, proj_dim);
            }
        }

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
        ASSERT_TRUE(wbuf != nullptr);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::mt19937 rng(seed);
        if (misalign_blob) {
            fill_tensor(misalign_blob, rng, true);
        }
        for (auto& l : lw) {
            if (!cfg.misalign_layers) fill_tensor(l.ln1_w, rng, true);
            if (!cfg.custom_rmsnorm_glu_qknorm) {
                fill_tensor(l.ln1_b, rng);
                fill_tensor(l.qkv_w, rng);
                fill_tensor(l.qkv_b, rng);
                fill_tensor(l.o_w, rng);
                fill_tensor(l.o_b, rng);
                fill_tensor(l.ln2_w, rng, true);
                fill_tensor(l.ln2_b, rng);
                fill_tensor(l.fc1_w, rng);
                fill_tensor(l.fc1_b, rng);
                fill_tensor(l.fc2_w, rng);
                fill_tensor(l.fc2_b, rng);
            } else {
                fill_tensor(l.q_w, rng);
                fill_tensor(l.k_w, rng);
                fill_tensor(l.v_w, rng);
                fill_tensor(l.q_norm_w, rng, true);
                fill_tensor(l.k_norm_w, rng, true);
                fill_tensor(l.o_w, rng);
                fill_tensor(l.attn_post_w, rng, true);
                fill_tensor(l.ln2_w, rng, true);
                fill_tensor(l.gate_w, rng);
                fill_tensor(l.fc1_w, rng);
                fill_tensor(l.fc2_w, rng);
                fill_tensor(l.ffn_post_w, rng, true);
            }
        }
        if (post_ln_w) {
            fill_tensor(post_ln_w, rng, true);
            fill_tensor(post_ln_b, rng);
            fill_tensor(mm0_w, rng);
            fill_tensor(mm0_b, rng);
            fill_tensor(mm1_w, rng);
            fill_tensor(mm1_b, rng);
        }
        for (auto& ds : dsw) {
            fill_tensor(ds.ln_w, rng, true);
            fill_tensor(ds.ln_b, rng);
            fill_tensor(ds.fc1_w, rng);
            fill_tensor(ds.fc1_b, rng);
            fill_tensor(ds.fc2_w, rng);
            fill_tensor(ds.fc2_b, rng);
        }

        std::vector<std::vector<float>> results;
        for (size_t gi = 0; gi < grids.size(); ++gi) {
            const int gh = grids[gi].first;
            const int gw = grids[gi].second;
            const int S = gh * gw;
            std::vector<uint8_t> gmem(16ULL * 1024ULL * 1024ULL, 0);
            ggml_context* gctx = ggml_init({gmem.size(), gmem.data(), true});
            ASSERT_TRUE(gctx != nullptr);

            ggml_tensor* inp = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, H, S);
            ggml_tensor* pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, S * 4);
            ggml_tensor* inpL = inp;
            int secs[4] = {D / 4, D / 4, D / 4, D / 4};
            std::vector<ggml_tensor*> ds_outs;

            for (int il = 0; il < cfg.n_layers; ++il) {
                auto& l = lw[il];
                if (!cfg.custom_rmsnorm_glu_qknorm) {
                    ggml_tensor* cur = ggml_add(gctx, ggml_mul(gctx, ggml_norm(gctx, inpL, 1e-6f), l.ln1_w), l.ln1_b);
                    cur = ggml_add(gctx, ggml_mul_mat(gctx, l.qkv_w, cur), l.qkv_b);
                    ggml_tensor* Q = ggml_view_3d(gctx, cur, D, n_heads, S, sizeof(float) * D, cur->nb[1], 0);
                    ggml_tensor* K = ggml_view_3d(gctx, cur, D, n_heads, S, sizeof(float) * D, cur->nb[1], sizeof(float) * H);
                    ggml_tensor* V = ggml_view_3d(gctx, cur, D, n_heads, S, sizeof(float) * D, cur->nb[1], sizeof(float) * 2 * H);
                    Q = ggml_rope_multi(gctx, Q, pos, nullptr, D / 2, secs, GGML_ROPE_TYPE_VISION, 32768, 10000.0f, 1, 0, 1, 32, 1);
                    K = ggml_rope_multi(gctx, K, pos, nullptr, D / 2, secs, GGML_ROPE_TYPE_VISION, 32768, 10000.0f, 1, 0, 1, 32, 1);
                    ggml_tensor* fa = ggml_flash_attn_ext(
                        gctx, ggml_permute(gctx, Q, 0, 2, 1, 3),
                        ggml_permute(gctx, ggml_cast(gctx, K, GGML_TYPE_F16), 0, 2, 1, 3),
                        ggml_permute(gctx, ggml_cast(gctx, V, GGML_TYPE_F16), 0, 2, 1, 3),
                        nullptr, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
                    cur = ggml_reshape_2d(gctx, fa, H, S);
                    cur = ggml_add(gctx, ggml_mul_mat(gctx, l.o_w, cur), l.o_b);
                    inpL = ggml_add(gctx, cur, inpL);

                    cur = ggml_add(gctx, ggml_mul(gctx, ggml_norm(gctx, inpL, 1e-6f), l.ln2_w), l.ln2_b);
                    cur = ggml_add(gctx, ggml_mul_mat(gctx, l.fc1_w, cur), l.fc1_b);
                    cur = ggml_gelu(gctx, cur);
                    cur = ggml_add(gctx, ggml_mul_mat(gctx, l.fc2_w, cur), l.fc2_b);
                    inpL = ggml_add(gctx, inpL, cur);

                    if (cfg.deepstack && (il == 1 || il == 3)) {
                        auto& ds = dsw[il == 1 ? 0 : 1];
                        ggml_tensor* x = ggml_reshape_3d(gctx, inpL, H * 4, S / 4, 1);
                        x = ggml_add(gctx, ggml_mul(gctx, ggml_norm(gctx, x, 1e-6f), ds.ln_w), ds.ln_b);
                        x = ggml_add(gctx, ggml_mul_mat(gctx, ds.fc1_w, x), ds.fc1_b);
                        x = ggml_gelu(gctx, x);
                        x = ggml_add(gctx, ggml_mul_mat(gctx, ds.fc2_w, x), ds.fc2_b);
                        ds_outs.push_back(x);
                    }
                } else {
                    ggml_tensor* cur = ggml_mul(gctx, ggml_rms_norm(gctx, inpL, 1e-6f), l.ln1_w);
                    ggml_tensor* Q = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, l.q_w, cur), D, n_heads, S);
                    ggml_tensor* K = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, l.k_w, cur), D, n_heads, S);
                    ggml_tensor* V = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, l.v_w, cur), D, n_heads, S);
                    Q = ggml_mul(gctx, ggml_rms_norm(gctx, Q, 1e-6f), l.q_norm_w);
                    K = ggml_mul(gctx, ggml_rms_norm(gctx, K, 1e-6f), l.k_norm_w);
                    Q = ggml_rope_multi(gctx, Q, pos, nullptr, D / 2, secs, GGML_ROPE_TYPE_VISION, 32768, 10000.0f, 1, 0, 1, 32, 1);
                    K = ggml_rope_multi(gctx, K, pos, nullptr, D / 2, secs, GGML_ROPE_TYPE_VISION, 32768, 10000.0f, 1, 0, 1, 32, 1);
                    ggml_tensor* fa = ggml_flash_attn_ext(
                        gctx, ggml_permute(gctx, Q, 0, 2, 1, 3),
                        ggml_permute(gctx, ggml_cast(gctx, K, GGML_TYPE_F16), 0, 2, 1, 3),
                        ggml_permute(gctx, ggml_cast(gctx, V, GGML_TYPE_F16), 0, 2, 1, 3),
                        nullptr, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
                    cur = ggml_mul_mat(gctx, l.o_w, ggml_reshape_2d(gctx, fa, H, S));
                    cur = ggml_mul(gctx, ggml_rms_norm(gctx, cur, 1e-6f), l.attn_post_w);
                    inpL = ggml_add(gctx, inpL, cur);

                    cur = ggml_mul(gctx, ggml_rms_norm(gctx, inpL, 1e-6f), l.ln2_w);
                    ggml_tensor* g_proj = ggml_mul_mat(gctx, l.gate_w, cur);
                    ggml_tensor* u_proj = ggml_mul_mat(gctx, l.fc1_w, cur);
                    cur = ggml_mul(gctx, ggml_gelu(gctx, g_proj), u_proj);
                    cur = ggml_mul_mat(gctx, l.fc2_w, cur);
                    cur = ggml_mul(gctx, ggml_rms_norm(gctx, cur, 1e-6f), l.ffn_post_w);
                    inpL = ggml_add(gctx, inpL, cur);
                }
            }

            ggml_tensor* out_t = inpL;
            if (!cfg.custom_rmsnorm_glu_qknorm) {
                ggml_tensor* post = ggml_add(gctx, ggml_mul(gctx, ggml_norm(gctx, inpL, 1e-6f), post_ln_w), post_ln_b);
                ggml_tensor* emb = ggml_reshape_3d(gctx, post, H * 4, S / 4, 1);
                emb = ggml_add(gctx, ggml_mul_mat(gctx, mm0_w, emb), mm0_b);
                emb = ggml_gelu(gctx, emb);
                emb = ggml_add(gctx, ggml_mul_mat(gctx, mm1_w, emb), mm1_b);
                out_t = emb;
                if (cfg.deepstack) {
                    for (auto* d : ds_outs) out_t = ggml_concat(gctx, out_t, d, 0);
                }
            }

            ggml_cgraph* gf = ggml_new_graph_custom(gctx, 4096, false);
            ggml_build_forward_expand(gf, out_t);
            ggml_gallocr_t alloc = ggml_gallocr_new(buft);
            ASSERT_TRUE(ggml_gallocr_alloc_graph(alloc, gf));

            std::mt19937 irng(seed ^ static_cast<uint32_t>(gi * 97 + S));
            std::uniform_real_distribution<float> idist(-0.5f, 0.5f);
            std::vector<float> inp_v(static_cast<size_t>(S) * H);
            for (float& x : inp_v) x = idist(irng);
            ggml_backend_tensor_set(inp, inp_v.data(), 0, inp_v.size() * sizeof(float));

            std::vector<int32_t> pos_v(static_cast<size_t>(S) * 4u, 0);
            for (int s = 0; s < S; ++s) {
                pos_v[s] = s / gw;
                pos_v[S + s] = s % gw;
            }
            ggml_backend_tensor_set(pos, pos_v.data(), 0, pos_v.size() * sizeof(int32_t));

            ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);

            std::vector<float> got(static_cast<size_t>(ggml_nelements(out_t)), 0.0f);
            ggml_backend_tensor_get(out_t, got.data(), 0, got.size() * sizeof(float));
            results.push_back(std::move(got));

            ggml_gallocr_free(alloc);
            ggml_free(gctx);
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return results;
    };

    ggml_backend_t cpu_be = ggml_backend_cpu_init();
    ASSERT_TRUE(cpu_be != nullptr);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_type_t cv_buft = ggml_backend_dev_buffer_type(dev);

    // 1. Standard 6L ViT: reuse mode vs CPU ref (Cos >= 0.9999) AND bit-exact vs inline 1-launch mode
    {
        VitTestCfg cfg;
        const std::vector<std::pair<int, int>> grids = {{8, 8}, {8, 8}}; // cold + warm
        auto ref = run_vit_graph(cpu_be, cpu_buft, cfg, grids, 1001u);

        std::vector<std::vector<float>> out_reuse, out_inline;
        {
            ScopedEnv env("CV84X6_VIT_REUSE_THRESHOLD_MIB", "0");
            ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
            ASSERT_TRUE(be != nullptr);
            out_reuse = run_vit_graph(be, cv_buft, cfg, grids, 1001u);
            ggml_backend_free(be);
        }
        {
            ScopedEnv env("CV84X6_VIT_REUSE_THRESHOLD_MIB", "1024");
            ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
            ASSERT_TRUE(be != nullptr);
            out_inline = run_vit_graph(be, cv_buft, cfg, grids, 1001u);
            ggml_backend_free(be);
        }
        for (size_t i = 0; i < grids.size(); ++i) {
            float max_abs_ref = 0.0f, max_abs_inline = 0.0f;
            const double c_ref = cos_sim(out_reuse[i], ref[i], max_abs_ref);
            const double c_inl = cos_sim(out_reuse[i], out_inline[i], max_abs_inline);
            ASSERT_TRUE(c_ref >= 0.9999);
            ASSERT_TRUE(c_inl >= 0.999999 && max_abs_inline == 0.0f);
        }
    }

    // 2. DeepStack 6L (3 segments + 2 DeepStack MLP branches) in reuse mode vs CPU ref
    {
        VitTestCfg cfg;
        cfg.deepstack = true;
        const std::vector<std::pair<int, int>> grids = {{8, 8}, {6, 10}};
        auto ref = run_vit_graph(cpu_be, cpu_buft, cfg, grids, 2002u);
        ScopedEnv env("CV84X6_VIT_REUSE_THRESHOLD_MIB", "0");
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(be != nullptr);
        auto got = run_vit_graph(be, cv_buft, cfg, grids, 2002u);
        ggml_backend_free(be);
        for (size_t i = 0; i < grids.size(); ++i) {
            float ma = 0.0f;
            ASSERT_TRUE(cos_sim(got[i], ref[i], ma) >= 0.9999);
        }
    }

    // 3. Asymmetric multi-resolution continuous switching + kMaxVitPlans (4) LRU eviction + post-eviction re-run
    //    5 distinct patch counts (S=64, 60, 80, 96, 100) + asymmetric hit (10x6 == 60) + post-eviction re-run (8x8 == 64)
    {
        VitTestCfg cfg;
        const std::vector<std::pair<int, int>> grids = {
            {8, 8}, {6, 10}, {10, 6}, {8, 10}, {8, 12}, {10, 10}, {8, 8}
        };
        auto ref = run_vit_graph(cpu_be, cpu_buft, cfg, grids, 3003u);
        ScopedEnv env("CV84X6_VIT_REUSE_THRESHOLD_MIB", "0");
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(be != nullptr);
        auto got = run_vit_graph(be, cv_buft, cfg, grids, 3003u);
        ggml_backend_free(be);
        for (size_t i = 0; i < grids.size(); ++i) {
            float ma = 0.0f;
            ASSERT_TRUE(cos_sim(got[i], ref[i], ma) >= 0.9999);
        }
    }

    // 4. Custom RMSNorm + Separate QKV + QK-Norm + GLU FFN + PostNorms in reuse mode vs CPU ref
    {
        VitTestCfg cfg;
        cfg.custom_rmsnorm_glu_qknorm = true;
        const std::vector<std::pair<int, int>> grids = {{6, 8}, {8, 6}};
        auto ref = run_vit_graph(cpu_be, cpu_buft, cfg, grids, 4004u);
        ScopedEnv env("CV84X6_VIT_REUSE_THRESHOLD_MIB", "0");
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(be != nullptr);
        auto got = run_vit_graph(be, cv_buft, cfg, grids, 4004u);
        ggml_backend_free(be);
        for (size_t i = 0; i < grids.size(); ++i) {
            float ma = 0.0f;
            ASSERT_TRUE(cos_sim(got[i], ref[i], ma) >= 0.9999);
        }
    }

    // 5. Misaligned per-layer weight offsets (forces Split-Attention shared fallback) vs CPU ref
    {
        VitTestCfg cfg;
        cfg.misalign_layers = true;
        const std::vector<std::pair<int, int>> grids = {{8, 8}};
        auto ref = run_vit_graph(cpu_be, cpu_buft, cfg, grids, 5005u);
        ScopedEnv env("CV84X6_VIT_REUSE_THRESHOLD_MIB", "0");
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(be != nullptr);
        auto got = run_vit_graph(be, cv_buft, cfg, grids, 5005u);
        ggml_backend_free(be);
        float ma = 0.0f;
        ASSERT_TRUE(cos_sim(got[0], ref[0], ma) >= 0.9999);
    }

    ggml_backend_free(cpu_be);
}

TEST_CASE(vit_grouped_block_diag_and_explicit_mask_e2e) {
    if (g_plugin_path.empty()) return;
    setenv("GGML_BACKEND_PATH", g_plugin_path.c_str(), 1);
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CV84X6");
    ASSERT_TRUE(dev != nullptr);

    struct ScopedEnv {
        const char* name;
        bool had_prev = false;
        std::string prev;
        ScopedEnv(const char* n, const char* val) : name(n) {
            if (const char* cur = std::getenv(n)) {
                had_prev = true;
                prev = cur;
            }
            setenv(n, val, 1);
        }
        ~ScopedEnv() {
            if (had_prev) setenv(name, prev.c_str(), 1);
            else unsetenv(name);
        }
    };

    auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b, float& max_abs) -> double {
        ASSERT_EQ(a.size(), b.size());
        double dot = 0.0, na = 0.0, nb = 0.0;
        max_abs = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            ASSERT_TRUE(std::isfinite(a[i]));
            ASSERT_TRUE(std::isfinite(b[i]));
            dot += static_cast<double>(a[i]) * b[i];
            na += static_cast<double>(a[i]) * a[i];
            nb += static_cast<double>(b[i]) * b[i];
            max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
        }
        return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : (max_abs == 0.0f ? 1.0 : 0.0);
    };

    auto fill_w = [](ggml_tensor* t, std::mt19937& rng, bool is_norm = false) {
        const size_t n = static_cast<size_t>(ggml_nelements(t));
        std::uniform_real_distribution<float> dist(is_norm ? 0.85f : -0.06f, is_norm ? 1.15f : 0.06f);
        if (t->type == GGML_TYPE_F32) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
            ggml_backend_tensor_set(t, v.data(), 0, n * sizeof(float));
        } else if (t->type == GGML_TYPE_BF16) {
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(dist(rng));
            ggml_backend_tensor_set(t, v.data(), 0, n * sizeof(uint16_t));
        } else if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = ggml_fp32_to_fp16(dist(rng));
            ggml_backend_tensor_set(t, v.data(), 0, n * sizeof(ggml_fp16_t));
        }
    };

    ggml_backend_t cpu_be = ggml_backend_cpu_init();
    ASSERT_TRUE(cpu_be != nullptr);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_type_t cv_buft = ggml_backend_dev_buffer_type(dev);

    enum class AttnMode { GroupedConcat, ExplicitMaskFaF16, ExplicitMaskSmF32 };

    auto run_grouped_vit = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft,
                               ggml_type wtype, AttnMode mode,
                               const std::vector<int>& chunks,
                               const std::vector<float>& inp_v,
                               const std::vector<float>* override_mask_f32,
                               uint32_t seed) -> std::vector<float> {
        const int n_layers = 4;
        const int H = 256, ffn = 512, n_heads = 4, D = H / n_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        int S = 0;
        for (int c : chunks) S += c;

        ggml_context* wctx = ggml_init({8ULL * 1024ULL * 1024ULL, nullptr, true});
        ASSERT_TRUE(wctx != nullptr);
        struct LW {
            ggml_tensor *ln1_w, *ln1_b, *qw, *qb, *kw, *kb, *vw, *vb, *ow, *ob;
            ggml_tensor *ln2_w, *ln2_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b;
        };
        std::vector<LW> lw(n_layers);
        const bool with_patch = (mode != AttnMode::GroupedConcat);
        const bool with_merger = (mode == AttnMode::ExplicitMaskSmF32);
        const int P = 2;
        ggml_tensor* patch_w = with_patch ? ggml_new_tensor_4d(wctx, wtype, P, P, 3, H) : nullptr;
        ggml_tensor* patch_b = with_patch ? ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H) : nullptr;
        ggml_tensor* post_ln_w = with_merger ? ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H) : nullptr;
        ggml_tensor* post_ln_b = with_merger ? ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H) : nullptr;
        ggml_tensor* mm0_w = with_merger ? ggml_new_tensor_2d(wctx, wtype, H * 4, H * 2) : nullptr;
        ggml_tensor* mm0_b = with_merger ? ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H * 2) : nullptr;
        ggml_tensor* mm1_w = with_merger ? ggml_new_tensor_2d(wctx, wtype, H * 2, H) : nullptr;
        ggml_tensor* mm1_b = with_merger ? ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H) : nullptr;
        for (int i = 0; i < n_layers; ++i) {
            auto& l = lw[i];
            l.ln1_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            l.ln1_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            l.qw = ggml_new_tensor_2d(wctx, wtype, H, H);
            l.qb = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            l.kw = ggml_new_tensor_2d(wctx, wtype, H, H);
            l.kb = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            l.vw = ggml_new_tensor_2d(wctx, wtype, H, H);
            l.vb = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            l.ow = ggml_new_tensor_2d(wctx, wtype, H, H);
            l.ob = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            l.ln2_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            l.ln2_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            l.fc1_w = ggml_new_tensor_2d(wctx, wtype, H, ffn);
            l.fc1_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, ffn);
            l.fc2_w = ggml_new_tensor_2d(wctx, wtype, ffn, H);
            l.fc2_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        }
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
        ASSERT_TRUE(wbuf != nullptr);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::mt19937 rng(seed);
        if (with_patch) {
            fill_w(patch_w, rng);
            fill_w(patch_b, rng);
        }
        if (with_merger) {
            fill_w(post_ln_w, rng, true);
            fill_w(post_ln_b, rng);
            fill_w(mm0_w, rng);
            fill_w(mm0_b, rng);
            fill_w(mm1_w, rng);
            fill_w(mm1_b, rng);
        }
        for (auto& l : lw) {
            fill_w(l.ln1_w, rng, true); fill_w(l.ln1_b, rng);
            fill_w(l.qw, rng); fill_w(l.qb, rng);
            fill_w(l.kw, rng); fill_w(l.kb, rng);
            fill_w(l.vw, rng); fill_w(l.vb, rng);
            fill_w(l.ow, rng); fill_w(l.ob, rng);
            fill_w(l.ln2_w, rng, true); fill_w(l.ln2_b, rng);
            fill_w(l.fc1_w, rng); fill_w(l.fc1_b, rng);
            fill_w(l.fc2_w, rng); fill_w(l.fc2_b, rng);
        }

        std::vector<uint8_t> gmem(16ULL * 1024ULL * 1024ULL, 0);
        ggml_context* gctx = ggml_init({gmem.size(), gmem.data(), true});
        ASSERT_TRUE(gctx != nullptr);
        ggml_tensor* inp = with_patch
                               ? ggml_new_tensor_3d(gctx, GGML_TYPE_F32, S * P, P, 3)
                               : ggml_new_tensor_2d(gctx, GGML_TYPE_F32, H, S);
        ggml_tensor* rope_pos = with_patch
                                    ? ggml_new_tensor_1d(gctx, GGML_TYPE_I32, S * 4)
                                    : nullptr;
        ggml_tensor* mask_t = nullptr;
        if (mode == AttnMode::ExplicitMaskFaF16) {
            mask_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, S, S);
        } else if (mode == AttnMode::ExplicitMaskSmF32) {
            mask_t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, S, S);
        }
        int rope_secs[4] = {D / 4, D / 4, D / 4, D / 4};
        ggml_tensor* inpL = inp;
        if (with_patch) {
            ggml_tensor* conv = ggml_conv_2d(gctx, patch_w, inp, P, P, 0, 0, 1, 1);
            conv = ggml_cont(gctx, ggml_transpose(gctx, ggml_reshape_2d(gctx, conv, S, H)));
            inpL = ggml_add(gctx, conv, patch_b);
        }
        for (int il = 0; il < n_layers; ++il) {
            auto& l = lw[il];
            ggml_tensor* cur = ggml_add(gctx, ggml_mul(gctx, ggml_norm(gctx, inpL, 1e-6f), l.ln1_w), l.ln1_b);
            ggml_tensor* Q3 = ggml_reshape_3d(gctx, ggml_add(gctx, ggml_mul_mat(gctx, l.qw, cur), l.qb), D, n_heads, S);
            ggml_tensor* K3 = ggml_reshape_3d(gctx, ggml_add(gctx, ggml_mul_mat(gctx, l.kw, cur), l.kb), D, n_heads, S);
            ggml_tensor* V3 = ggml_reshape_3d(gctx, ggml_add(gctx, ggml_mul_mat(gctx, l.vw, cur), l.vb), D, n_heads, S);
            if (rope_pos != nullptr) {
                Q3 = ggml_rope_multi(gctx, Q3, rope_pos, nullptr, D / 2, rope_secs, GGML_ROPE_TYPE_VISION,
                                     32768, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
                K3 = ggml_rope_multi(gctx, K3, rope_pos, nullptr, D / 2, rope_secs, GGML_ROPE_TYPE_VISION,
                                     32768, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            }

            ggml_tensor* attn = nullptr;
            if (mode == AttnMode::GroupedConcat) {
                std::vector<ggml_tensor*> outs;
                int off = 0;
                for (size_t i = 0; i < chunks.size();) {
                    const int L = chunks[i];
                    size_t j = i + 1;
                    while (j < chunks.size() && chunks[j] == L) ++j;
                    const int Bg = static_cast<int>(j - i);
                    const int toks = L * Bg;
                    auto slice4 = [&](ggml_tensor* t) {
                        if (off == 0 && toks == S) {
                            return ggml_reshape_4d(gctx, t, D, n_heads, L, Bg);
                        }
                        auto* v = ggml_view_3d(gctx, t, D, n_heads, toks, t->nb[1], t->nb[2],
                                               static_cast<size_t>(off) * t->nb[2]);
                        return ggml_reshape_4d(gctx, v, D, n_heads, L, Bg);
                    };
                    auto* q = ggml_permute(gctx, slice4(Q3), 0, 2, 1, 3);
                    auto* k = ggml_cast(gctx, ggml_permute(gctx, slice4(K3), 0, 2, 1, 3), GGML_TYPE_F16);
                    auto* v = ggml_cast(gctx, ggml_permute(gctx, slice4(V3), 0, 2, 1, 3), GGML_TYPE_F16);
                    auto* fa = ggml_flash_attn_ext(gctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
                    outs.push_back(ggml_reshape_2d(gctx, fa, H, toks));
                    off += toks;
                    i = j;
                }
                attn = outs[0];
                for (size_t k = 1; k < outs.size(); ++k) attn = ggml_concat(gctx, attn, outs[k], 1);
            } else if (mode == AttnMode::ExplicitMaskFaF16) {
                auto* q = ggml_permute(gctx, Q3, 0, 2, 1, 3);
                auto* k = ggml_cast(gctx, ggml_permute(gctx, K3, 0, 2, 1, 3), GGML_TYPE_F16);
                auto* v = ggml_cast(gctx, ggml_permute(gctx, V3, 0, 2, 1, 3), GGML_TYPE_F16);
                auto* fa = ggml_flash_attn_ext(gctx, q, k, v, mask_t, scale, 0.0f, 0.0f);
                attn = ggml_reshape_2d(gctx, fa, H, S);
            } else {
                auto* q = ggml_permute(gctx, Q3, 0, 2, 1, 3);
                auto* k = ggml_permute(gctx, K3, 0, 2, 1, 3);
                auto* v = ggml_cont(gctx, ggml_permute(gctx, V3, 1, 2, 0, 3));
                auto* kq = ggml_soft_max_ext(gctx, ggml_mul_mat(gctx, k, q), mask_t, scale, 0.0f);
                auto* kqv = ggml_permute(gctx, ggml_mul_mat(gctx, v, kq), 0, 2, 1, 3);
                attn = ggml_cont_2d(gctx, kqv, H, S);
            }
            cur = ggml_add(gctx, ggml_mul_mat(gctx, l.ow, attn), l.ob);
            inpL = ggml_add(gctx, cur, inpL);
            cur = ggml_add(gctx, ggml_mul(gctx, ggml_norm(gctx, inpL, 1e-6f), l.ln2_w), l.ln2_b);
            cur = ggml_add(gctx, ggml_mul_mat(gctx, l.fc2_w,
                                              ggml_gelu(gctx, ggml_add(gctx, ggml_mul_mat(gctx, l.fc1_w, cur), l.fc1_b))),
                           l.fc2_b);
            inpL = ggml_add(gctx, inpL, cur);
        }

        if (with_merger) {
            ggml_tensor* post = ggml_add(gctx, ggml_mul(gctx, ggml_norm(gctx, inpL, 1e-6f), post_ln_w), post_ln_b);
            ggml_tensor* emb = ggml_reshape_3d(gctx, post, H * 4, S / 4, 1);
            emb = ggml_gelu(gctx, ggml_add(gctx, ggml_mul_mat(gctx, mm0_w, emb), mm0_b));
            inpL = ggml_add(gctx, ggml_mul_mat(gctx, mm1_w, emb), mm1_b);
        }

        ggml_cgraph* gf = ggml_new_graph_custom(gctx, 4096, false);
        ggml_build_forward_expand(gf, inpL);
        ggml_gallocr_t alloc = ggml_gallocr_new(buft);
        ASSERT_TRUE(ggml_gallocr_alloc_graph(alloc, gf));

        ggml_backend_tensor_set(inp, inp_v.data(), 0, inp_v.size() * sizeof(float));
        if (rope_pos != nullptr) {
            std::vector<int32_t> pos_v(static_cast<size_t>(S) * 4u, 0);
            for (int s = 0; s < S; ++s) {
                pos_v[s] = s / 16;
                pos_v[S + s] = s % 16;
            }
            ggml_backend_tensor_set(rope_pos, pos_v.data(), 0, pos_v.size() * sizeof(int32_t));
        }
        if (mask_t != nullptr) {
            std::vector<float> mf32(static_cast<size_t>(S) * S, -INFINITY);
            if (override_mask_f32 != nullptr) {
                mf32 = *override_mask_f32;
            } else {
                int off = 0;
                for (int L : chunks) {
                    for (int r = off; r < off + L; ++r) {
                        for (int c = off; c < off + L; ++c) {
                            mf32[static_cast<size_t>(r) * S + c] = 0.0f;
                        }
                    }
                    off += L;
                }
            }
            if (mask_t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(mask_t, mf32.data(), 0, mf32.size() * sizeof(float));
            } else {
                std::vector<ggml_fp16_t> mf16(mf32.size());
                for (size_t i = 0; i < mf32.size(); ++i) mf16[i] = ggml_fp32_to_fp16(mf32[i]);
                ggml_backend_tensor_set(mask_t, mf16.data(), 0, mf16.size() * sizeof(ggml_fp16_t));
            }
        }

        ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
        std::vector<float> got(static_cast<size_t>(ggml_nelements(inpL)), 0.0f);
        ggml_backend_tensor_get(inpL, got.data(), 0, got.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return got;
    };

    auto make_inp = [](int S, int H, uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> v(static_cast<size_t>(S) * H);
        for (float& x : v) x = dist(rng);
        return v;
    };

    // 1. Heterogeneous 66+64+64=194 grouped CONCAT (F16 weights): reuse vs inline vs CPU + cross-chunk isolation
    {
        const std::vector<int> chunks = {66, 64, 64};
        const auto inp_a = make_inp(194, 256, 7001u);
        auto inp_b = inp_a;
        for (int r = 66; r < 130; ++r) {
            for (int d = 0; d < 256; ++d) inp_b[static_cast<size_t>(r) * 256 + d] += 10.0f;
        }
        auto ref_a = run_grouped_vit(cpu_be, cpu_buft, GGML_TYPE_F16, AttnMode::GroupedConcat, chunks, inp_a, nullptr, 7100u);

        std::vector<float> reuse_a, reuse_b, inline_a;
        {
            ScopedEnv env("CV84X6_VIT_REUSE_THRESHOLD_MIB", "0");
            ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
            ASSERT_TRUE(be != nullptr);
            reuse_a = run_grouped_vit(be, cv_buft, GGML_TYPE_F16, AttnMode::GroupedConcat, chunks, inp_a, nullptr, 7100u);
            reuse_b = run_grouped_vit(be, cv_buft, GGML_TYPE_F16, AttnMode::GroupedConcat, chunks, inp_b, nullptr, 7100u);
            ggml_backend_free(be);
        }
        {
            ScopedEnv env("CV84X6_VIT_REUSE_THRESHOLD_MIB", "1024");
            ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
            ASSERT_TRUE(be != nullptr);
            inline_a = run_grouped_vit(be, cv_buft, GGML_TYPE_F16, AttnMode::GroupedConcat, chunks, inp_a, nullptr, 7100u);
            ggml_backend_free(be);
        }
        float ma_ref = 0.0f, ma_inl = 0.0f;
        ASSERT_TRUE(cos_sim(reuse_a, ref_a, ma_ref) >= 0.9998);
        ASSERT_TRUE(cos_sim(reuse_a, inline_a, ma_inl) >= 0.999999 && ma_inl == 0.0f);
        // Cross-chunk isolation: chunks 0 and 2 must be bit-identical despite +10.0 perturbation in chunk 1
        for (int r = 0; r < 66; ++r) {
            for (int d = 0; d < 256; ++d) {
                ASSERT_EQ(reuse_a[static_cast<size_t>(r) * 256 + d], reuse_b[static_cast<size_t>(r) * 256 + d]);
            }
        }
        for (int r = 130; r < 194; ++r) {
            for (int d = 0; d < 256; ++d) {
                ASSERT_EQ(reuse_a[static_cast<size_t>(r) * 256 + d], reuse_b[static_cast<size_t>(r) * 256 + d]);
            }
        }
    }

    // 2. Uniform 64+64+64=192 grouped Bg=3 (BF16 weights): verify Bg>1 isolation & CPU parity
    {
        const std::vector<int> chunks = {64, 64, 64};
        const auto inp_a = make_inp(192, 256, 7002u);
        auto inp_b = inp_a;
        for (int r = 0; r < 64; ++r) {
            for (int d = 0; d < 256; ++d) inp_b[static_cast<size_t>(r) * 256 + d] -= 10.0f;
        }
        auto ref_a = run_grouped_vit(cpu_be, cpu_buft, GGML_TYPE_BF16, AttnMode::GroupedConcat, chunks, inp_a, nullptr, 7200u);
        ScopedEnv env("CV84X6_VIT_REUSE_THRESHOLD_MIB", "0");
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(be != nullptr);
        auto got_a = run_grouped_vit(be, cv_buft, GGML_TYPE_BF16, AttnMode::GroupedConcat, chunks, inp_a, nullptr, 7200u);
        auto got_b = run_grouped_vit(be, cv_buft, GGML_TYPE_BF16, AttnMode::GroupedConcat, chunks, inp_b, nullptr, 7200u);
        ggml_backend_free(be);
        float ma = 0.0f;
        ASSERT_TRUE(cos_sim(got_a, ref_a, ma) >= 0.9998);
        for (int r = 64; r < 192; ++r) {
            for (int d = 0; d < 256; ++d) {
                ASSERT_EQ(got_a[static_cast<size_t>(r) * 256 + d], got_b[static_cast<size_t>(r) * 256 + d]);
            }
        }
    }

    // 3. Explicit 2D block-diagonal kq_mask (F16 FA + F32 SoftMax + dynamic partition switch + causal fallback)
    {
        const std::vector<int> c_het = {66, 64, 64};
        const std::vector<int> c_alt = {97, 97};
        const std::vector<int> c_sm = {68, 64, 64};
        const auto inp_a = make_inp(194 * 2 * 2, 3, 7003u);
        const auto inp_sm = make_inp(196 * 2 * 2, 3, 7004u);
        auto ref_fa = run_grouped_vit(cpu_be, cpu_buft, GGML_TYPE_F16, AttnMode::ExplicitMaskFaF16, c_het, inp_a, nullptr, 7300u);
        auto ref_alt = run_grouped_vit(cpu_be, cpu_buft, GGML_TYPE_F16, AttnMode::ExplicitMaskFaF16, c_alt, inp_a, nullptr, 7300u);
        auto ref_sm = run_grouped_vit(cpu_be, cpu_buft, GGML_TYPE_BF16, AttnMode::ExplicitMaskSmF32, c_sm, inp_sm, nullptr, 7301u);

        std::vector<float> causal_mask(194u * 194u, -INFINITY);
        for (int r = 0; r < 194; ++r) {
            for (int c = 0; c <= r; ++c) causal_mask[static_cast<size_t>(r) * 194 + c] = 0.0f;
        }
        auto ref_causal = run_grouped_vit(cpu_be, cpu_buft, GGML_TYPE_F16, AttnMode::ExplicitMaskFaF16, c_het, inp_a, &causal_mask, 7300u);

        ScopedEnv env("CV84X6_VIT_REUSE_THRESHOLD_MIB", "0");
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(be != nullptr);
        auto got_fa = run_grouped_vit(be, cv_buft, GGML_TYPE_F16, AttnMode::ExplicitMaskFaF16, c_het, inp_a, nullptr, 7300u);
        auto got_alt = run_grouped_vit(be, cv_buft, GGML_TYPE_F16, AttnMode::ExplicitMaskFaF16, c_alt, inp_a, nullptr, 7300u);
        auto got_sm = run_grouped_vit(be, cv_buft, GGML_TYPE_BF16, AttnMode::ExplicitMaskSmF32, c_sm, inp_sm, nullptr, 7301u);
        auto got_causal = run_grouped_vit(be, cv_buft, GGML_TYPE_F16, AttnMode::ExplicitMaskFaF16, c_het, inp_a, &causal_mask, 7300u);
        ggml_backend_free(be);

        float ma = 0.0f;
        ASSERT_TRUE(cos_sim(got_fa, ref_fa, ma) >= 0.9998);
        ASSERT_TRUE(cos_sim(got_alt, ref_alt, ma) >= 0.9998);
        ASSERT_TRUE(cos_sim(got_sm, ref_sm, ma) >= 0.9998);
        ASSERT_TRUE(cos_sim(got_causal, ref_causal, ma) >= 0.9998);
        // Verify partition switch actually changed outputs (not stale cached plan)
        float diff_part = 0.0f;
        cos_sim(got_fa, got_alt, diff_part);
        ASSERT_TRUE(diff_part > 1e-3f);
    }

    // 4. Batched window self-attention (W=4, Bg=S/4, mask=nullptr) end-to-end via plan_vision_graph_segments
    {
        const int S = 64, H = 256, n_heads = 4, D = H / n_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        auto run_batched_win = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft, uint32_t seed) {
            ggml_context* wctx = ggml_init({4ULL * 1024ULL * 1024ULL, nullptr, true});
            ASSERT_TRUE(wctx != nullptr);
            auto* ln_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            auto* ln_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            auto* qw = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, H, H);
            auto* qb = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            auto* kw = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, H, H);
            auto* kb = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            auto* vw = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, H, H);
            auto* vb = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            auto* ow = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, H, H);
            auto* ob = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
            ASSERT_TRUE(wbuf != nullptr);
            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            std::mt19937 rng(seed);
            fill_w(ln_w, rng, true); fill_w(ln_b, rng);
            fill_w(qw, rng); fill_w(qb, rng);
            fill_w(kw, rng); fill_w(kb, rng);
            fill_w(vw, rng); fill_w(vb, rng);
            fill_w(ow, rng); fill_w(ob, rng);

            std::vector<uint8_t> gmem(8ULL * 1024ULL * 1024ULL, 0);
            ggml_context* gctx = ggml_init({gmem.size(), gmem.data(), true});
            ASSERT_TRUE(gctx != nullptr);
            auto* inp = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, H, S);
            auto* w_idx = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, S);
            auto* iw_idx = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, S);
            auto* cur = ggml_get_rows(gctx, ggml_add(gctx, ggml_mul(gctx, ggml_norm(gctx, inp, 1e-6f), ln_w), ln_b), w_idx);
            auto* q4 = ggml_reshape_4d(gctx, ggml_reshape_3d(gctx, ggml_add(gctx, ggml_mul_mat(gctx, qw, cur), qb), D, n_heads, S), D, n_heads, 4, S / 4);
            auto* k4 = ggml_reshape_4d(gctx, ggml_reshape_3d(gctx, ggml_add(gctx, ggml_mul_mat(gctx, kw, cur), kb), D, n_heads, S), D, n_heads, 4, S / 4);
            auto* v4 = ggml_reshape_4d(gctx, ggml_reshape_3d(gctx, ggml_add(gctx, ggml_mul_mat(gctx, vw, cur), vb), D, n_heads, S), D, n_heads, 4, S / 4);
            auto* fa = ggml_flash_attn_ext(gctx, ggml_permute(gctx, q4, 0, 2, 1, 3),
                                           ggml_cast(gctx, ggml_permute(gctx, k4, 0, 2, 1, 3), GGML_TYPE_F16),
                                           ggml_cast(gctx, ggml_permute(gctx, v4, 0, 2, 1, 3), GGML_TYPE_F16),
                                           nullptr, scale, 0.0f, 0.0f);
            auto* o = ggml_add(gctx, ggml_mul_mat(gctx, ow, ggml_reshape_2d(gctx, fa, H, S)), ob);
            auto* out = ggml_add(gctx, ggml_get_rows(gctx, o, iw_idx), inp);

            ggml_cgraph* gf = ggml_new_graph_custom(gctx, 2048, false);
            ggml_build_forward_expand(gf, out);
            ggml_gallocr_t alloc = ggml_gallocr_new(buft);
            ASSERT_TRUE(ggml_gallocr_alloc_graph(alloc, gf));

            const auto inp_v = make_inp(S, H, seed ^ 0x99u);
            ggml_backend_tensor_set(inp, inp_v.data(), 0, inp_v.size() * sizeof(float));
            std::vector<int32_t> perm(S), inv_perm(S);
            for (int i = 0; i < S; ++i) {
                const int p = (i * 5 + 3) % S;
                perm[i] = p;
                inv_perm[p] = i;
            }
            ggml_backend_tensor_set(w_idx, perm.data(), 0, perm.size() * sizeof(int32_t));
            ggml_backend_tensor_set(iw_idx, inv_perm.data(), 0, inv_perm.size() * sizeof(int32_t));

            ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
            std::vector<float> got(static_cast<size_t>(ggml_nelements(out)), 0.0f);
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

            ggml_gallocr_free(alloc);
            ggml_free(gctx);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
            return got;
        };
        auto ref_w = run_batched_win(cpu_be, cpu_buft, 7400u);
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(be != nullptr);
        auto got_w = run_batched_win(be, cv_buft, 7400u);
        ggml_backend_free(be);
        float ma = 0.0f;
        ASSERT_TRUE(cos_sim(got_w, ref_w, ma) >= 0.9998);
    }

    ggml_backend_free(cpu_be);
}

TEST_CASE(match_dual_rope_swa_full_unaligned_vocab_and_parallel_shortconv_value_res_relusqr) {
    // Pure-topology Graph A: SWA/Full mixed QK-Norm GQA with distinct per-layer RoPE YaRN vs SWA params
    // and tied non-16-aligned Q5_K vocab (V=131).
    {
        const int H = 256, FFN = 512, NH = 4, NKV = 2, D = 64, V = 131, M = 3;
        const int MAX_SWA = 64, MAX_FULL = 256;
        ggml_init_params p{64 * 1024 * 1024, nullptr, true};
        ggml_context* ctx = ggml_init(p);

        ggml_tensor* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, H, V);
        ggml_tensor* inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* k_idxs_swa = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* k_idxs_full = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* mask_swa = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_SWA, M);
        ggml_tensor* mask_full = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_FULL, M);

        std::vector<ggml_tensor*> se;
        ggml_tensor* cur = ggml_get_rows(ctx, tok_embd, inp_tok);
        for (int il = 0; il < 2; ++il) {
            const bool is_swa = (il == 0);
            const int max_s = is_swa ? MAX_SWA : MAX_FULL;
            ggml_tensor* prev = cur;
            ggml_tensor* xn = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, NH * D), xn), D, NH, M);
            ggml_tensor* k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, NKV * D), xn), D, NKV, M);
            ggml_tensor* v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, NKV * D), xn), D, NKV, M);
            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D));
            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D));
            q = ggml_rope_ext(ctx, q, inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX,
                              is_swa ? 32768 : 2048, is_swa ? 10000.0f : 32000.0f,
                              is_swa ? 1.0f : 0.0625f, is_swa ? 0.0f : 1.0f,
                              is_swa ? 1.0f : 1.277f, is_swa ? 0.0f : 32.0f, is_swa ? 0.0f : 1.0f);
            k = ggml_rope_ext(ctx, k, inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX,
                              is_swa ? 32768 : 2048, is_swa ? 10000.0f : 32000.0f,
                              is_swa ? 1.0f : 0.0625f, is_swa ? 0.0f : 1.0f,
                              is_swa ? 1.0f : 1.277f, is_swa ? 0.0f : 32.0f, is_swa ? 0.0f : 1.0f);
            ggml_tensor* kc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, NKV * D, max_s);
            ggml_tensor* vc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, NKV * D, max_s);
            se.push_back(ggml_set_rows(ctx, kc, ggml_reshape_2d(ctx, k, NKV * D, M), is_swa ? k_idxs_swa : k_idxs_full));
            se.push_back(ggml_set_rows(ctx, vc, ggml_reshape_2d(ctx, v, NKV * D, M), is_swa ? k_idxs_swa : k_idxs_full));
            ggml_tensor* fa = ggml_flash_attn_ext(
                ctx, ggml_permute(ctx, q, 0, 2, 1, 3),
                ggml_permute(ctx, ggml_reshape_3d(ctx, kc, D, NKV, max_s), 0, 2, 1, 3),
                ggml_permute(ctx, ggml_reshape_3d(ctx, vc, D, NKV, max_s), 0, 2, 1, 3),
                is_swa ? mask_swa : mask_full, 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
            ggml_tensor* ao = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, NH * D, H), ggml_reshape_2d(ctx, fa, NH * D, M));
            cur = ggml_add(ctx, ao, prev);
            ggml_tensor* fn = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* ffn = ggml_mul_mat(
                ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, FFN, H),
                ggml_swiglu_split(ctx,
                                  ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, FFN), fn),
                                  ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, FFN), fn)));
            cur = ggml_add(ctx, ffn, cur);
        }
        ggml_tensor* out_n = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        ggml_tensor* logits = ggml_mul_mat(ctx, tok_embd, out_n);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        for (auto* t : se) ggml_build_forward_expand(gf, t);
        ggml_build_forward_expand(gf, logits);

        MatchedLlmGraph m;
        ASSERT_TRUE(match_transformer_llm_graph(gf, m));
        ASSERT_EQ(m.layers.size(), 2u);
        ASSERT_EQ(m.vocab_size, static_cast<uint32_t>(V));
        ASSERT_TRUE(m.has_fused_get_rows);
        ASSERT_EQ(m.layers[0].rope.n_ctx_orig, 32768);
        ASSERT_EQ(m.layers[1].rope.n_ctx_orig, 2048);
        ASSERT_NEAR(m.layers[0].rope.freq_base, 10000.0f, 1e-2f);
        ASSERT_NEAR(m.layers[1].rope.freq_base, 32000.0f, 1e-2f);
        ASSERT_NEAR(m.layers[1].rope.beta_fast, 32.0f, 1e-3f);
        ASSERT_NEAR(m.layers[0].rope.beta_fast, 0.0f, 1e-3f);
        ggml_free(ctx);
    }

    // Pure-topology Graph B: weighted embd_norm + Layer 0 (SWA+sinks+parallel ShortConv+local_mix+v0 anchor)
    // + Layer 1 (Global GQA+rope_freqs+Layer-0 Value Residual+last-layer inp_out_ids crop)
    // + 4-Norm sandwich + scaled residuals + gated ReLU^2 FFN + F32 tied lm_head.
    {
        const int H = 256, FFN = 512, NH = 4, NKV0 = 4, NKV1 = 2, D = 64, V = 128, M = 4;
        const int L_CACHE = 4, D_CONV = 3, MAX_SWA = 64, MAX_FULL = 256;
        ggml_init_params p{128 * 1024 * 1024, nullptr, true};
        ggml_context* ctx = ggml_init(p);

        ggml_tensor* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, V);
        ggml_tensor* tok_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* inp_out_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor* k_idxs_swa = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* k_idxs_full = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* mask_swa = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_SWA, M);
        ggml_tensor* mask_full = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, MAX_FULL, M);
        ggml_tensor* rope_freqs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D / 2);

        std::vector<ggml_tensor*> se;
        ggml_tensor* cur = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_get_rows(ctx, tok_embd, inp_tok), 1e-6f), tok_norm_w);
        ggml_tensor* v0_t = nullptr;

        for (int il = 0; il < 2; ++il) {
            const bool is_swa = (il == 0);
            const int nkv = is_swa ? NKV0 : NKV1;
            const int max_s = is_swa ? MAX_SWA : MAX_FULL;
            const float n_mix = 2.0f * il + 2.0f;
            const float n_mlp = n_mix + 1.0f;
            ggml_tensor* prev = cur;
            ggml_tensor* x = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, NH * D), x), D, NH, M);
            ggml_tensor* k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, nkv * D), x), D, nkv, M);
            ggml_tensor* v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, nkv * D), x), D, nkv, M);

            if (il == 0) {
                v0_t = ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3));
            } else {
                ggml_tensor* wz = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, nkv * (1 + NKV0));
                ggml_tensor* wlam = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NKV0, nkv);
                ggml_tensor* z = ggml_scale(ctx, ggml_mul_mat(ctx, wz, x), 1.0f / std::sqrt(float(H)));
                ggml_tensor* gate = ggml_reshape_3d(
                    ctx, ggml_scale(ctx, ggml_sigmoid(ctx, ggml_cont(ctx, ggml_view_2d(ctx, z, nkv, M, z->nb[1], 0))), 2.0f),
                    1, nkv, M);
                ggml_tensor* mix = ggml_add(
                    ctx,
                    ggml_reshape_3d(
                        ctx, ggml_tanh(ctx, ggml_cont(ctx, ggml_view_2d(ctx, z, nkv * NKV0, M, z->nb[1], nkv * sizeof(float)))),
                        NKV0, nkv, M),
                    wlam);
                ggml_tensor* v_res = ggml_mul_mat(ctx, v0_t, mix);
                v = ggml_add(ctx, ggml_mul(ctx, v, gate), v_res);
            }

            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D));
            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D));
            q = ggml_rope_ext(ctx, q, inp_pos, is_swa ? nullptr : rope_freqs, D, GGML_ROPE_TYPE_NEOX,
                              0, is_swa ? 10000.0f : 4000000.0f, 1.0f, 0.0f, is_swa ? 1.0f : 1.2f, 32.0f, 1.0f);
            k = ggml_rope_ext(ctx, k, inp_pos, is_swa ? nullptr : rope_freqs, D, GGML_ROPE_TYPE_NEOX,
                              0, is_swa ? 10000.0f : 4000000.0f, 1.0f, 0.0f, is_swa ? 1.0f : 1.2f, 32.0f, 1.0f);
            ggml_tensor* kc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nkv * D, max_s);
            ggml_tensor* vc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nkv * D, max_s);
            se.push_back(ggml_set_rows(ctx, kc, ggml_reshape_2d(ctx, k, nkv * D, M), is_swa ? k_idxs_swa : k_idxs_full));
            se.push_back(ggml_set_rows(ctx, vc, ggml_reshape_2d(ctx, v, nkv * D, M), is_swa ? k_idxs_swa : k_idxs_full));
            ggml_tensor* fa = ggml_flash_attn_ext(
                ctx, ggml_permute(ctx, q, 0, 2, 1, 3),
                ggml_permute(ctx, ggml_reshape_3d(ctx, kc, D, nkv, max_s), 0, 2, 1, 3),
                ggml_permute(ctx, ggml_reshape_3d(ctx, vc, D, nkv, max_s), 0, 2, 1, 3),
                is_swa ? mask_swa : mask_full, 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
            if (is_swa) {
                ggml_flash_attn_ext_set_sinks(fa, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NH));
            }
            ggml_tensor* y = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, NH * D, H), ggml_reshape_2d(ctx, fa, NH * D, M));

            if (is_swa) {
                ggml_tensor* win = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, 3 * H);
                ggml_tensor* wconv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L_CACHE, H);
                ggml_tensor* wout = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
                ggml_tensor* st_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D_CONV * H, 4);
                ggml_tensor* bcx = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, win, x), 3 * H, M, 1);
                const size_t cb = static_cast<size_t>(H) * sizeof(float);
                ggml_tensor* b = ggml_view_3d(ctx, bcx, H, M, 1, bcx->nb[1], bcx->nb[2], 0);
                ggml_tensor* c = ggml_view_3d(ctx, bcx, H, M, 1, bcx->nb[1], bcx->nb[2], cb);
                ggml_tensor* xx = ggml_view_3d(ctx, bcx, H, M, 1, bcx->nb[1], bcx->nb[2], 2 * cb);
                ggml_tensor* bx = ggml_transpose(ctx, ggml_mul(ctx, b, xx));
                ggml_tensor* cs_v = ggml_view_2d(ctx, st_all, D_CONV * H, 1, st_all->nb[1], 0);
                ggml_tensor* conv_rs = ggml_reshape_3d(ctx, cs_v, D_CONV, H, 1);
                ggml_tensor* bx_cat = ggml_concat(ctx, conv_rs, bx, 0);
                ggml_tensor* new_st = ggml_view_3d(ctx, bx_cat, D_CONV, H, 1, bx_cat->nb[1], bx_cat->nb[2],
                                                   static_cast<size_t>(M) * bx_cat->nb[0]);
                se.push_back(ggml_cpy(ctx, new_st, conv_rs));
                ggml_tensor* y_conv = ggml_mul_mat(ctx, wout, ggml_reshape_2d(ctx, ggml_mul(ctx, c, ggml_ssm_conv(ctx, bx_cat, wconv)), H, M));
                ggml_tensor* lmix = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
                y = ggml_add(ctx, y_conv, ggml_mul(ctx, ggml_sub(ctx, y, y_conv), lmix));
            }

            if (il == 1) {
                y = ggml_get_rows(ctx, y, inp_out_ids);
                prev = ggml_get_rows(ctx, prev, inp_out_ids);
            }
            y = ggml_mul(ctx, ggml_rms_norm(ctx, y, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            cur = ggml_add(ctx, ggml_scale(ctx, prev, std::sqrt((n_mix - 1.0f) / n_mix)),
                           ggml_scale(ctx, y, 1.0f / std::sqrt(n_mix)));

            ggml_tensor* h = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* fg = ggml_sqr(ctx, ggml_relu(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, FFN), h)));
            ggml_tensor* fu = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, FFN), h);
            h = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, FFN, H), ggml_mul(ctx, fg, fu));
            h = ggml_mul(ctx, ggml_rms_norm(ctx, h, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            cur = ggml_add(ctx, ggml_scale(ctx, cur, std::sqrt((n_mlp - 1.0f) / n_mlp)),
                           ggml_scale(ctx, h, 1.0f / std::sqrt(n_mlp)));
        }

        ggml_tensor* out_n = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        ggml_tensor* logits = ggml_mul_mat(ctx, tok_embd, out_n);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        for (auto* t : se) ggml_build_forward_expand(gf, t);
        ggml_build_forward_expand(gf, logits);

        MatchedLlmGraph m;
        ASSERT_TRUE(match_transformer_llm_graph(gf, m));
        ASSERT_EQ(m.layers.size(), 2u);
        ASSERT_TRUE(m.has_embd_norm && m.embd_norm_w == tok_norm_w);
        ASSERT_TRUE(m.has_shortconv && m.has_value_residual && m.has_scaled_residual);
        ASSERT_TRUE(m.has_fused_get_rows && m.crop_before_last_ffn);
        ASSERT_EQ(m.n_outputs, 1u);
        ASSERT_TRUE(m.lm_head_w == tok_embd && m.lm_head_w->type == GGML_TYPE_F32);
        ASSERT_TRUE(m.layers[0].has_parallel_shortconv && m.layers[0].local_mix_w != nullptr);
        ASSERT_TRUE(m.layers[0].attn_sinks != nullptr && m.layers[0].is_value_residual_anchor);
        ASSERT_TRUE(!m.layers[1].has_parallel_shortconv && m.layers[1].has_value_residual);
        ASSERT_EQ(m.layers[1].value_res_owner_layer, 0);
        ASSERT_NEAR(m.layers[1].value_res_z_scale, 1.0f / std::sqrt(float(H)), 1e-5f);
        ASSERT_NEAR(m.layers[1].value_res_gate_scale, 2.0f, 1e-5f);
        ASSERT_TRUE(m.layers[0].ffn_glu_act == GluAct::ReluSqr && m.layers[1].ffn_glu_act == GluAct::ReluSqr);
        ASSERT_NEAR(m.layers[0].attn_res_scale, std::sqrt(1.0f / 2.0f), 1e-5f);
        ASSERT_NEAR(m.layers[0].ffn_branch_scale, 1.0f / std::sqrt(3.0f), 1e-5f);
        ggml_free(ctx);
    }
}

TEST_CASE(multidomain_non_identity_single_and_gt4_streams) {
    // Regression test for MultiDomainRequest non-identity stream KV tag binding:
    //   1) M=1 decode on non-zero stream slot (per_stream_read=true, per_token_write=false)
    //      must bind kDomSingleWriteTags[d] (not kDomMsWriteTags[d][0]).
    //   2) M=5 decode across non-identity streams [1..5] (graph_fa_streams > 4, !use_stride_read)
    //      must split into <=4-stream groups with fallback=0 and match CPU reference.
    if (g_plugin_path.empty()) return;
    setenv("GGML_BACKEND_PATH", g_plugin_path.c_str(), 1);
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CV84X6");
    ASSERT_TRUE(dev != nullptr);
    ggml_backend_t cv_be = ggml_backend_dev_init(dev, nullptr);
    ASSERT_TRUE(cv_be != nullptr);
    ggml_backend_t cpu_be = ggml_backend_cpu_init();
    ASSERT_TRUE(cpu_be != nullptr);

    const int H = 256, FFN = 512, NH = 4, NKV = 2, D = 128, V = 128;
    const int MAX_SWA = 64, MAX_FULL = 128, N_KV_STREAMS = 6;
    const int Q_DIM = NH * D, KV_DIM = NKV * D;

    auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += double(a[i]) * double(b[i]);
            na += double(a[i]) * double(a[i]);
            nb += double(b[i]) * double(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };

    struct ModelWeights {
        ggml_context* wctx = nullptr;
        ggml_backend_buffer_t wbuf = nullptr;
        ggml_context* kvctx = nullptr;
        ggml_backend_buffer_t kvbuf[2] = {nullptr, nullptr};
        ggml_tensor* an[2] = {};
        ggml_tensor* wq[2] = {};
        ggml_tensor* wk[2] = {};
        ggml_tensor* wv[2] = {};
        ggml_tensor* wo[2] = {};
        ggml_tensor* fn[2] = {};
        ggml_tensor* wg[2] = {};
        ggml_tensor* wu[2] = {};
        ggml_tensor* wd[2] = {};
        ggml_tensor* on = nullptr;
        ggml_tensor* lm = nullptr;
        ggml_tensor* kc[2] = {};
        ggml_tensor* vc[2] = {};
        ~ModelWeights() {
            for (int i = 0; i < 2; ++i) if (kvbuf[i]) ggml_backend_buffer_free(kvbuf[i]);
            if (kvctx) ggml_free(kvctx);
            if (wbuf) ggml_backend_buffer_free(wbuf);
            if (wctx) ggml_free(wctx);
        }
    };

    auto make_model = [&](ggml_backend_t be, uint32_t seed) {
        auto mw = std::make_unique<ModelWeights>();
        mw->wctx = ggml_init({8ULL * 1024ULL * 1024ULL, nullptr, true});
        for (int il = 0; il < 2; ++il) {
            mw->an[il] = ggml_new_tensor_1d(mw->wctx, GGML_TYPE_F32, H);
            mw->wq[il] = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_BF16, H, Q_DIM);
            mw->wk[il] = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_BF16, H, KV_DIM);
            mw->wv[il] = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_BF16, H, KV_DIM);
            mw->wo[il] = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_BF16, Q_DIM, H);
            mw->fn[il] = ggml_new_tensor_1d(mw->wctx, GGML_TYPE_F32, H);
            mw->wg[il] = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_BF16, H, FFN);
            mw->wu[il] = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_BF16, H, FFN);
            mw->wd[il] = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_BF16, FFN, H);
        }
        mw->on = ggml_new_tensor_1d(mw->wctx, GGML_TYPE_F32, H);
        mw->lm = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_BF16, H, V);
        mw->wbuf = ggml_backend_alloc_ctx_tensors(mw->wctx, be);
        ggml_backend_buffer_set_usage(mw->wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dw(-0.08f, 0.08f);
        std::uniform_real_distribution<float> dn(0.9f, 1.1f);
        auto fill = [&](ggml_tensor* t, bool is_norm) {
            const size_t ne = static_cast<size_t>(ggml_nelements(t));
            if (t->type == GGML_TYPE_F32) {
                std::vector<float> v(ne);
                for (float& x : v) x = is_norm ? dn(rng) : dw(rng);
                ggml_backend_tensor_set(t, v.data(), 0, ne * sizeof(float));
            } else {
                std::vector<uint16_t> v(ne);
                for (uint16_t& x : v) x = f32_to_bf16(dw(rng));
                ggml_backend_tensor_set(t, v.data(), 0, ne * sizeof(uint16_t));
            }
        };
        for (int il = 0; il < 2; ++il) {
            fill(mw->an[il], true);  fill(mw->wq[il], false); fill(mw->wk[il], false);
            fill(mw->wv[il], false); fill(mw->wo[il], false); fill(mw->fn[il], true);
            fill(mw->wg[il], false); fill(mw->wu[il], false); fill(mw->wd[il], false);
        }
        fill(mw->on, true); fill(mw->lm, false);

        mw->kvctx = ggml_init({4ULL * 1024ULL * 1024ULL, nullptr, true});
        const int max_s[2] = {MAX_SWA, MAX_FULL};
        for (int il = 0; il < 2; ++il) {
            mw->kc[il] = ggml_new_tensor_3d(mw->kvctx, GGML_TYPE_F16, KV_DIM, max_s[il], N_KV_STREAMS);
            mw->vc[il] = ggml_new_tensor_3d(mw->kvctx, GGML_TYPE_F16, KV_DIM, max_s[il], N_KV_STREAMS);
        }
        // Allocate both KV domains in one backend buffer (2 domains distinguished by max_seq & RoPE freq_base)
        mw->kvbuf[0] = ggml_backend_alloc_ctx_tensors(mw->kvctx, be);
        ggml_backend_buffer_clear(mw->kvbuf[0], 0);
        return mw;
    };

    auto run_step = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft, const ModelWeights& mw,
                        int n_tps, int strm0, int n_strms,
                        const std::vector<float>& inp_data,
                        const std::vector<int32_t>& pos_data,
                        const std::vector<int64_t>& kidx_swa,
                        const std::vector<int64_t>& kidx_full,
                        const std::vector<uint16_t>& mask_swa_f16,
                        const std::vector<uint16_t>& mask_full_f16) -> std::vector<float> {
        const int M = n_tps * n_strms;
        const int max_s[2] = {MAX_SWA, MAX_FULL};
        std::vector<uint8_t> gmem(16ULL * 1024ULL * 1024ULL, 0);
        ggml_context* gctx = ggml_init({gmem.size(), gmem.data(), true});
        ggml_tensor* inp = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, H, M);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, M);
        ggml_tensor* ki[2] = {
            ggml_new_tensor_1d(gctx, GGML_TYPE_I64, M),
            ggml_new_tensor_1d(gctx, GGML_TYPE_I64, M),
        };
        ggml_tensor* msk[2] = {
            ggml_new_tensor_4d(gctx, GGML_TYPE_F16, MAX_SWA, n_tps, 1, n_strms),
            ggml_new_tensor_4d(gctx, GGML_TYPE_F16, MAX_FULL, n_tps, 1, n_strms),
        };

        ggml_cgraph* gf = ggml_new_graph_custom(gctx, 4096, false);
        ggml_tensor* cur = inp;
        for (int il = 0; il < 2; ++il) {
            const float fbase = (il == 0) ? 10000.0f : 32000.0f;
            ggml_tensor* prev = cur;
            ggml_tensor* xn = ggml_mul(gctx, ggml_rms_norm(gctx, cur, 1e-6f), mw.an[il]);
            ggml_tensor* q = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, mw.wq[il], xn), D, NH, M);
            ggml_tensor* k = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, mw.wk[il], xn), D, NKV, M);
            ggml_tensor* v = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, mw.wv[il], xn), D, NKV, M);
            q = ggml_rope_ext(gctx, q, inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, fbase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, fbase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor* kf_dst = ggml_view_2d(gctx, mw.kc[il], KV_DIM, max_s[il] * N_KV_STREAMS, mw.kc[il]->nb[1], 0);
            ggml_tensor* vf_dst = ggml_view_2d(gctx, mw.vc[il], KV_DIM, max_s[il] * N_KV_STREAMS, mw.vc[il]->nb[1], 0);
            ggml_build_forward_expand(gf, ggml_set_rows(gctx, kf_dst, ggml_view_2d(gctx, k, KV_DIM, M, k->nb[2], 0), ki[il]));
            ggml_build_forward_expand(gf, ggml_set_rows(gctx, vf_dst, ggml_view_2d(gctx, v, KV_DIM, M, v->nb[2], 0), ki[il]));

            ggml_tensor* q4 = ggml_reshape_4d(gctx, q, D, NH, n_tps, n_strms);
            const size_t s_off = static_cast<size_t>(strm0) * mw.kc[il]->nb[2];
            ggml_tensor* kv4 = ggml_view_4d(gctx, mw.kc[il], D, NKV, max_s[il], n_strms,
                                            sizeof(uint16_t) * D, mw.kc[il]->nb[1], mw.kc[il]->nb[2], s_off);
            ggml_tensor* vv4 = ggml_view_4d(gctx, mw.vc[il], D, NKV, max_s[il], n_strms,
                                            sizeof(uint16_t) * D, mw.vc[il]->nb[1], mw.vc[il]->nb[2], s_off);
            ggml_tensor* fa = ggml_flash_attn_ext(gctx, ggml_permute(gctx, q4, 0, 2, 1, 3),
                                                  ggml_permute(gctx, kv4, 0, 2, 1, 3),
                                                  ggml_permute(gctx, vv4, 0, 2, 1, 3),
                                                  msk[il], 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
            ggml_tensor* ao = ggml_mul_mat(gctx, mw.wo[il], ggml_reshape_2d(gctx, fa, Q_DIM, M));
            cur = ggml_add(gctx, ao, prev);
            ggml_tensor* fn = ggml_mul(gctx, ggml_rms_norm(gctx, cur, 1e-6f), mw.fn[il]);
            ggml_tensor* ffn = ggml_mul_mat(gctx, mw.wd[il],
                                            ggml_swiglu_split(gctx, ggml_mul_mat(gctx, mw.wg[il], fn),
                                                              ggml_mul_mat(gctx, mw.wu[il], fn)));
            cur = ggml_add(gctx, ffn, cur);
        }
        ggml_tensor* logits = ggml_mul_mat(gctx, mw.lm, ggml_mul(gctx, ggml_rms_norm(gctx, cur, 1e-6f), mw.on));
        ggml_build_forward_expand(gf, logits);

        ggml_gallocr_t alloc = ggml_gallocr_new(buft);
        ASSERT_TRUE(ggml_gallocr_alloc_graph(alloc, gf));
        ggml_backend_tensor_set(inp, inp_data.data(), 0, inp_data.size() * sizeof(float));
        ggml_backend_tensor_set(inp_pos, pos_data.data(), 0, pos_data.size() * sizeof(int32_t));
        ggml_backend_tensor_set(ki[0], kidx_swa.data(), 0, kidx_swa.size() * sizeof(int64_t));
        ggml_backend_tensor_set(ki[1], kidx_full.data(), 0, kidx_full.size() * sizeof(int64_t));
        ggml_backend_tensor_set(msk[0], mask_swa_f16.data(), 0, mask_swa_f16.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(msk[1], mask_full_f16.data(), 0, mask_full_f16.size() * sizeof(uint16_t));

        ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
        std::vector<float> out(static_cast<size_t>(M) * V, 0.0f);
        ggml_backend_tensor_get(logits, out.data(), 0, out.size() * sizeof(float));
        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        return out;
    };

    auto make_mask = [](int cols, int n_tps, int n_strms, const std::vector<int>& vis_end) {
        const uint16_t neg_inf = 0xFC00u; // -inf in FP16
        std::vector<uint16_t> m(static_cast<size_t>(cols) * n_tps * n_strms, neg_inf);
        for (int s = 0; s < n_strms; ++s) {
            for (int t = 0; t < n_tps; ++t) {
                const int row = s * n_tps + t;
                const int end = vis_end[static_cast<size_t>(row)];
                for (int c = 0; c <= end && c < cols; ++c) {
                    m[static_cast<size_t>(row) * cols + c] = 0u; // 0.0f in FP16
                }
            }
        }
        return m;
    };

    auto mw_cpu = make_model(cpu_be, 20270101u);
    auto mw_cv = make_model(cv_be, 20270101u);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_get_default_buffer_type(cpu_be);
    ggml_backend_buffer_type_t cv_buft = ggml_backend_get_default_buffer_type(cv_be);

    std::mt19937 irng(9911u);
    std::uniform_real_distribution<float> di(-0.5f, 0.5f);
    auto rand_inp = [&](int M) {
        std::vector<float> v(static_cast<size_t>(M) * H);
        for (float& x : v) x = di(irng);
        return v;
    };

    // Step 1: Prefill 3 tokens on non-zero slot 2
    {
        auto x = rand_inp(3);
        std::vector<int32_t> pos = {0, 1, 2};
        std::vector<int64_t> ks = {2 * MAX_SWA + 0, 2 * MAX_SWA + 1, 2 * MAX_SWA + 2};
        std::vector<int64_t> kf = {2 * MAX_FULL + 0, 2 * MAX_FULL + 1, 2 * MAX_FULL + 2};
        auto ms = make_mask(MAX_SWA, 3, 1, {0, 1, 2});
        auto mf = make_mask(MAX_FULL, 3, 1, {0, 1, 2});
        auto ref = run_step(cpu_be, cpu_buft, *mw_cpu, 3, 2, 1, x, pos, ks, kf, ms, mf);
        auto got = run_step(cv_be, cv_buft, *mw_cv, 3, 2, 1, x, pos, ks, kf, ms, mf);
        ASSERT_TRUE(cos_sim(got, ref) >= 0.999);
    }
    // Step 2: M=1 decode on slot 2 (per_stream_read=true, per_token_write=false!)
    {
        auto x = rand_inp(1);
        std::vector<int32_t> pos = {3};
        std::vector<int64_t> ks = {2 * MAX_SWA + 3};
        std::vector<int64_t> kf = {2 * MAX_FULL + 3};
        auto ms = make_mask(MAX_SWA, 1, 1, {3});
        auto mf = make_mask(MAX_FULL, 1, 1, {3});
        auto ref = run_step(cpu_be, cpu_buft, *mw_cpu, 1, 2, 1, x, pos, ks, kf, ms, mf);
        auto got = run_step(cv_be, cv_buft, *mw_cv, 1, 2, 1, x, pos, ks, kf, ms, mf);
        ASSERT_TRUE(cos_sim(got, ref) >= 0.999);
    }
    // Step 3: Second M=1 decode on slot 2 (reads back KV written in Step 2 — catches wrong write tag!)
    {
        auto x = rand_inp(1);
        std::vector<int32_t> pos = {4};
        std::vector<int64_t> ks = {2 * MAX_SWA + 4};
        std::vector<int64_t> kf = {2 * MAX_FULL + 4};
        auto ms = make_mask(MAX_SWA, 1, 1, {4});
        auto mf = make_mask(MAX_FULL, 1, 1, {4});
        auto ref = run_step(cpu_be, cpu_buft, *mw_cpu, 1, 2, 1, x, pos, ks, kf, ms, mf);
        auto got = run_step(cv_be, cv_buft, *mw_cv, 1, 2, 1, x, pos, ks, kf, ms, mf);
        ASSERT_TRUE(cos_sim(got, ref) >= 0.999);
    }
    // Step 4: M=5 decode on 5 non-identity streams [1,2,3,4,5] (graph_fa_streams > 4 stream-group split!)
    {
        auto x = rand_inp(5);
        std::vector<int32_t> pos = {0, 5, 0, 0, 0};
        std::vector<int64_t> ks = {1 * MAX_SWA + 0, 2 * MAX_SWA + 5, 3 * MAX_SWA + 0, 4 * MAX_SWA + 0, 5 * MAX_SWA + 0};
        std::vector<int64_t> kf = {1 * MAX_FULL + 0, 2 * MAX_FULL + 5, 3 * MAX_FULL + 0, 4 * MAX_FULL + 0, 5 * MAX_FULL + 0};
        auto ms = make_mask(MAX_SWA, 1, 5, {0, 5, 0, 0, 0});
        auto mf = make_mask(MAX_FULL, 1, 5, {0, 5, 0, 0, 0});
        auto ref = run_step(cpu_be, cpu_buft, *mw_cpu, 1, 1, 5, x, pos, ks, kf, ms, mf);
        auto got = run_step(cv_be, cv_buft, *mw_cv, 1, 1, 5, x, pos, ks, kf, ms, mf);
        ASSERT_TRUE(cos_sim(got, ref) >= 0.999);
    }

    ggml_backend_free(cv_be);
    ggml_backend_free(cpu_be);
}

TEST_CASE(multidomain_moe_non_identity_single_and_gt4_streams) {
    // Regression test for MultiDomainRequest MoE (pmoe_decode / pmoe_prefill) non-identity KV streams:
    //   1) M=1 decode on non-zero stream slot (per_stream_read=true, per_token_write=false)
    //      must bind kDomSingleWriteTags[d] (not kDomMsWriteTags[d][0]) so subsequent steps read valid KV.
    //   2) M=5 decode across non-identity streams [1..5] (graph_fa_streams > 4, !use_stride_read)
    //      must split into <=4-stream groups with fallback=0 and match CPU reference.
    if (g_plugin_path.empty()) return;
    setenv("GGML_BACKEND_PATH", g_plugin_path.c_str(), 1);
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CV84X6");
    ASSERT_TRUE(dev != nullptr);
    ggml_backend_t cv_be = ggml_backend_dev_init(dev, nullptr);
    ASSERT_TRUE(cv_be != nullptr);
    ggml_backend_t cpu_be = ggml_backend_cpu_init();
    ASSERT_TRUE(cpu_be != nullptr);

    const int H = 256, EF = 256, E = 4, K_TOP = 2, NH = 4, NKV = 2, D = 64, V = 128;
    const int MAX_SWA = 64, MAX_FULL = 128, N_KV_STREAMS = 6;
    const int Q_DIM = NH * D, KV_DIM = NKV * D;

    auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += double(a[i]) * double(b[i]);
            na += double(a[i]) * double(a[i]);
            nb += double(b[i]) * double(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };

    auto make_q8_0 = [](const std::vector<float>& src) {
        const size_t nb = src.size() / 32u;
        std::vector<uint8_t> out(nb * 34u, 0);
        for (size_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (size_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(src[b * 32u + i]));
            const float d = amax / 127.0f;
            const uint16_t d16 = ggml_fp32_to_fp16(d);
            std::memcpy(out.data() + b * 34u, &d16, 2);
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int8_t* qs = reinterpret_cast<int8_t*>(out.data() + b * 34u + 2u);
            for (size_t i = 0; i < 32u; ++i) {
                const int q = static_cast<int>(std::lround(src[b * 32u + i] * inv));
                qs[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
        }
        return out;
    };

    struct MoeWeights {
        ggml_context* wctx = nullptr;
        ggml_backend_buffer_t wbuf = nullptr;
        ggml_context* kvctx = nullptr;
        ggml_backend_buffer_t kvbuf = nullptr;
        ggml_tensor* an[2] = {};
        ggml_tensor* wq[2] = {};
        ggml_tensor* wk[2] = {};
        ggml_tensor* wv[2] = {};
        ggml_tensor* wo[2] = {};
        ggml_tensor* sinks[2] = {};
        ggml_tensor* fn[2] = {};
        ggml_tensor* rtr[2] = {};
        ggml_tensor* wg[2] = {};
        ggml_tensor* wu[2] = {};
        ggml_tensor* wd[2] = {};
        ggml_tensor* on = nullptr;
        ggml_tensor* lm = nullptr;
        ggml_tensor* kc[2] = {};
        ggml_tensor* vc[2] = {};
        ~MoeWeights() {
            if (kvbuf) ggml_backend_buffer_free(kvbuf);
            if (kvctx) ggml_free(kvctx);
            if (wbuf) ggml_backend_buffer_free(wbuf);
            if (wctx) ggml_free(wctx);
        }
    };

    auto make_model = [&](ggml_backend_t be, uint32_t seed) {
        auto mw = std::make_unique<MoeWeights>();
        mw->wctx = ggml_init({8ULL * 1024ULL * 1024ULL, nullptr, true});
        for (int il = 0; il < 2; ++il) {
            mw->an[il] = ggml_new_tensor_1d(mw->wctx, GGML_TYPE_F32, H);
            mw->wq[il] = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_Q8_0, H, Q_DIM);
            mw->wk[il] = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_Q8_0, H, KV_DIM);
            mw->wv[il] = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_Q8_0, H, KV_DIM);
            mw->wo[il] = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_Q8_0, Q_DIM, H);
            mw->sinks[il] = ggml_new_tensor_1d(mw->wctx, GGML_TYPE_F32, NH);
            mw->fn[il] = ggml_new_tensor_1d(mw->wctx, GGML_TYPE_F32, H);
            mw->rtr[il] = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_F32, H, E);
            mw->wg[il] = ggml_new_tensor_3d(mw->wctx, GGML_TYPE_Q8_0, H, EF, E);
            mw->wu[il] = ggml_new_tensor_3d(mw->wctx, GGML_TYPE_Q8_0, H, EF, E);
            mw->wd[il] = ggml_new_tensor_3d(mw->wctx, GGML_TYPE_Q8_0, EF, H, E);
        }
        mw->on = ggml_new_tensor_1d(mw->wctx, GGML_TYPE_F32, H);
        mw->lm = ggml_new_tensor_2d(mw->wctx, GGML_TYPE_Q8_0, H, V);
        mw->wbuf = ggml_backend_alloc_ctx_tensors(mw->wctx, be);
        ggml_backend_buffer_set_usage(mw->wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dw(-0.08f, 0.08f);
        std::uniform_real_distribution<float> dn(0.9f, 1.1f);
        auto fill = [&](ggml_tensor* t, bool is_norm) {
            const size_t ne = static_cast<size_t>(ggml_nelements(t));
            std::vector<float> v(ne);
            for (float& x : v) x = is_norm ? dn(rng) : dw(rng);
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(t, v.data(), 0, ne * sizeof(float));
            } else {
                auto q = make_q8_0(v);
                ggml_backend_tensor_set(t, q.data(), 0, q.size());
            }
        };
        for (int il = 0; il < 2; ++il) {
            fill(mw->an[il], true);  fill(mw->wq[il], false); fill(mw->wk[il], false);
            fill(mw->wv[il], false); fill(mw->wo[il], false); fill(mw->sinks[il], false);
            fill(mw->fn[il], true);  fill(mw->rtr[il], false);
            fill(mw->wg[il], false); fill(mw->wu[il], false); fill(mw->wd[il], false);
        }
        fill(mw->on, true); fill(mw->lm, false);

        mw->kvctx = ggml_init({4ULL * 1024ULL * 1024ULL, nullptr, true});
        const int max_s[2] = {MAX_SWA, MAX_FULL};
        for (int il = 0; il < 2; ++il) {
            mw->kc[il] = ggml_new_tensor_3d(mw->kvctx, GGML_TYPE_F16, KV_DIM, max_s[il], N_KV_STREAMS);
            mw->vc[il] = ggml_new_tensor_3d(mw->kvctx, GGML_TYPE_F16, KV_DIM, max_s[il], N_KV_STREAMS);
        }
        mw->kvbuf = ggml_backend_alloc_ctx_tensors(mw->kvctx, be);
        ggml_backend_buffer_clear(mw->kvbuf, 0);
        return mw;
    };

    auto run_step = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft, const MoeWeights& mw,
                        int n_tps, int strm0, int n_strms,
                        const std::vector<float>& inp_data,
                        const std::vector<int32_t>& pos_data,
                        const std::vector<int64_t>& kidx_swa,
                        const std::vector<int64_t>& kidx_full,
                        const std::vector<uint16_t>& mask_swa_f16,
                        const std::vector<uint16_t>& mask_full_f16) -> std::vector<float> {
        const int M = n_tps * n_strms;
        const int max_s[2] = {MAX_SWA, MAX_FULL};
        std::vector<uint8_t> gmem(16ULL * 1024ULL * 1024ULL, 0);
        ggml_context* gctx = ggml_init({gmem.size(), gmem.data(), true});
        ggml_tensor* inp = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, H, M);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, M);
        ggml_tensor* ki[2] = {
            ggml_new_tensor_1d(gctx, GGML_TYPE_I64, M),
            ggml_new_tensor_1d(gctx, GGML_TYPE_I64, M),
        };
        ggml_tensor* msk[2] = {
            ggml_new_tensor_4d(gctx, GGML_TYPE_F16, MAX_SWA, n_tps, 1, n_strms),
            ggml_new_tensor_4d(gctx, GGML_TYPE_F16, MAX_FULL, n_tps, 1, n_strms),
        };

        ggml_cgraph* gf = ggml_new_graph_custom(gctx, 4096, false);
        ggml_tensor* cur = inp;
        for (int il = 0; il < 2; ++il) {
            const float fbase = (il == 0) ? 10000.0f : 32000.0f;
            ggml_tensor* prev = cur;
            ggml_tensor* xn = ggml_mul(gctx, ggml_rms_norm(gctx, cur, 1e-5f), mw.an[il]);
            ggml_tensor* q = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, mw.wq[il], xn), D, NH, M);
            ggml_tensor* k = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, mw.wk[il], xn), D, NKV, M);
            ggml_tensor* v = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, mw.wv[il], xn), D, NKV, M);
            q = ggml_rope_ext(gctx, q, inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, fbase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, inp_pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, fbase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor* kf_dst = ggml_view_2d(gctx, mw.kc[il], KV_DIM, max_s[il] * N_KV_STREAMS, mw.kc[il]->nb[1], 0);
            ggml_tensor* vf_dst = ggml_view_2d(gctx, mw.vc[il], KV_DIM, max_s[il] * N_KV_STREAMS, mw.vc[il]->nb[1], 0);
            ggml_build_forward_expand(gf, ggml_set_rows(gctx, kf_dst, ggml_view_2d(gctx, k, KV_DIM, M, k->nb[2], 0), ki[il]));
            ggml_build_forward_expand(gf, ggml_set_rows(gctx, vf_dst, ggml_view_2d(gctx, v, KV_DIM, M, v->nb[2], 0), ki[il]));

            ggml_tensor* q4 = ggml_reshape_4d(gctx, q, D, NH, n_tps, n_strms);
            const size_t s_off = static_cast<size_t>(strm0) * mw.kc[il]->nb[2];
            ggml_tensor* kv4 = ggml_view_4d(gctx, mw.kc[il], D, NKV, max_s[il], n_strms,
                                            sizeof(uint16_t) * D, mw.kc[il]->nb[1], mw.kc[il]->nb[2], s_off);
            ggml_tensor* vv4 = ggml_view_4d(gctx, mw.vc[il], D, NKV, max_s[il], n_strms,
                                            sizeof(uint16_t) * D, mw.vc[il]->nb[1], mw.vc[il]->nb[2], s_off);
            ggml_tensor* fa = ggml_flash_attn_ext(gctx, ggml_permute(gctx, q4, 0, 2, 1, 3),
                                                  ggml_permute(gctx, kv4, 0, 2, 1, 3),
                                                  ggml_permute(gctx, vv4, 0, 2, 1, 3),
                                                  msk[il], 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
            ggml_flash_attn_ext_set_sinks(fa, mw.sinks[il]);
            ggml_tensor* ao = ggml_mul_mat(gctx, mw.wo[il], ggml_reshape_2d(gctx, fa, Q_DIM, M));
            ggml_tensor* ffn_inp = ggml_add(gctx, ao, prev);

            ggml_tensor* fn = ggml_mul(gctx, ggml_rms_norm(gctx, ffn_inp, 1e-5f), mw.fn[il]);
            ggml_tensor* rlogits = ggml_mul_mat(gctx, mw.rtr[il], fn);
            ggml_tensor* selected = ggml_view_2d(gctx, ggml_argsort(gctx, rlogits, GGML_SORT_ORDER_DESC),
                                                 K_TOP, M, E * sizeof(int32_t), 0);
            ggml_tensor* probs = ggml_soft_max(
                gctx, ggml_reshape_2d(gctx, ggml_get_rows(gctx, ggml_reshape_3d(gctx, rlogits, 1, E, M), selected),
                                      K_TOP, M));
            ggml_tensor* weights = ggml_reshape_3d(gctx, probs, 1, K_TOP, M);
            ggml_tensor* fn3 = ggml_reshape_3d(gctx, fn, H, 1, M);
            ggml_tensor* g_exp = ggml_mul_mat_id(gctx, mw.wg[il], fn3, selected);
            ggml_tensor* u_exp = ggml_mul_mat_id(gctx, mw.wu[il], fn3, selected);
            ggml_tensor* act = ggml_swiglu_oai(gctx, g_exp, u_exp, 1.702f, 7.0f);
            ggml_tensor* d_exp = ggml_mul(gctx, ggml_mul_mat_id(gctx, mw.wd[il], act, selected), weights);
            ggml_tensor* e0 = ggml_view_2d(gctx, d_exp, H, M, d_exp->nb[2], 0);
            ggml_tensor* e1 = ggml_view_2d(gctx, d_exp, H, M, d_exp->nb[2], d_exp->nb[1]);
            cur = ggml_add(gctx, ggml_add(gctx, e0, e1), ffn_inp);
        }
        ggml_tensor* logits = ggml_mul_mat(gctx, mw.lm, ggml_mul(gctx, ggml_rms_norm(gctx, cur, 1e-5f), mw.on));
        ggml_build_forward_expand(gf, logits);

        ggml_gallocr_t alloc = ggml_gallocr_new(buft);
        ASSERT_TRUE(ggml_gallocr_alloc_graph(alloc, gf));
        ggml_backend_tensor_set(inp, inp_data.data(), 0, inp_data.size() * sizeof(float));
        ggml_backend_tensor_set(inp_pos, pos_data.data(), 0, pos_data.size() * sizeof(int32_t));
        ggml_backend_tensor_set(ki[0], kidx_swa.data(), 0, kidx_swa.size() * sizeof(int64_t));
        ggml_backend_tensor_set(ki[1], kidx_full.data(), 0, kidx_full.size() * sizeof(int64_t));
        ggml_backend_tensor_set(msk[0], mask_swa_f16.data(), 0, mask_swa_f16.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(msk[1], mask_full_f16.data(), 0, mask_full_f16.size() * sizeof(uint16_t));

        ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
        std::vector<float> out(static_cast<size_t>(M) * V, 0.0f);
        ggml_backend_tensor_get(logits, out.data(), 0, out.size() * sizeof(float));
        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        return out;
    };

    auto make_mask = [](int cols, int n_tps, int n_strms, const std::vector<int>& vis_end) {
        const uint16_t neg_inf = 0xFC00u;
        std::vector<uint16_t> m(static_cast<size_t>(cols) * n_tps * n_strms, neg_inf);
        for (int s = 0; s < n_strms; ++s) {
            for (int t = 0; t < n_tps; ++t) {
                const int row = s * n_tps + t;
                const int end = vis_end[static_cast<size_t>(row)];
                for (int c = 0; c <= end && c < cols; ++c) {
                    m[static_cast<size_t>(row) * cols + c] = 0u;
                }
            }
        }
        return m;
    };

    auto mw_cpu = make_model(cpu_be, 20270102u);
    auto mw_cv = make_model(cv_be, 20270102u);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_get_default_buffer_type(cpu_be);
    ggml_backend_buffer_type_t cv_buft = ggml_backend_get_default_buffer_type(cv_be);

    std::mt19937 irng(9922u);
    std::uniform_real_distribution<float> di(-0.5f, 0.5f);
    auto rand_inp = [&](int M) {
        std::vector<float> v(static_cast<size_t>(M) * H);
        for (float& x : v) x = di(irng);
        return v;
    };

    // Step 1: Prefill 3 tokens on non-zero slot 3
    {
        auto x = rand_inp(3);
        std::vector<int32_t> pos = {0, 1, 2};
        std::vector<int64_t> ks = {3 * MAX_SWA + 0, 3 * MAX_SWA + 1, 3 * MAX_SWA + 2};
        std::vector<int64_t> kf = {3 * MAX_FULL + 0, 3 * MAX_FULL + 1, 3 * MAX_FULL + 2};
        auto ms = make_mask(MAX_SWA, 3, 1, {0, 1, 2});
        auto mf = make_mask(MAX_FULL, 3, 1, {0, 1, 2});
        auto ref = run_step(cpu_be, cpu_buft, *mw_cpu, 3, 3, 1, x, pos, ks, kf, ms, mf);
        auto got = run_step(cv_be, cv_buft, *mw_cv, 3, 3, 1, x, pos, ks, kf, ms, mf);
        ASSERT_TRUE(cos_sim(got, ref) >= 0.998);
    }
    // Step 2: M=1 decode on slot 3 (per_stream_read=true, per_token_write=false!)
    {
        auto x = rand_inp(1);
        std::vector<int32_t> pos = {3};
        std::vector<int64_t> ks = {3 * MAX_SWA + 3};
        std::vector<int64_t> kf = {3 * MAX_FULL + 3};
        auto ms = make_mask(MAX_SWA, 1, 1, {3});
        auto mf = make_mask(MAX_FULL, 1, 1, {3});
        auto ref = run_step(cpu_be, cpu_buft, *mw_cpu, 1, 3, 1, x, pos, ks, kf, ms, mf);
        auto got = run_step(cv_be, cv_buft, *mw_cv, 1, 3, 1, x, pos, ks, kf, ms, mf);
        ASSERT_TRUE(cos_sim(got, ref) >= 0.998);
    }
    // Step 3: Second M=1 decode on slot 3 (reads KV written by Step 2 — catches wrong write tag!)
    {
        auto x = rand_inp(1);
        std::vector<int32_t> pos = {4};
        std::vector<int64_t> ks = {3 * MAX_SWA + 4};
        std::vector<int64_t> kf = {3 * MAX_FULL + 4};
        auto ms = make_mask(MAX_SWA, 1, 1, {4});
        auto mf = make_mask(MAX_FULL, 1, 1, {4});
        auto ref = run_step(cpu_be, cpu_buft, *mw_cpu, 1, 3, 1, x, pos, ks, kf, ms, mf);
        auto got = run_step(cv_be, cv_buft, *mw_cv, 1, 3, 1, x, pos, ks, kf, ms, mf);
        ASSERT_TRUE(cos_sim(got, ref) >= 0.998);
    }
    // Step 4: M=5 decode on 5 non-identity streams [1,2,3,4,5] (graph_fa_streams > 4 stream-group split!)
    {
        auto x = rand_inp(5);
        std::vector<int32_t> pos = {0, 0, 5, 0, 0};
        std::vector<int64_t> ks = {1 * MAX_SWA + 0, 2 * MAX_SWA + 0, 3 * MAX_SWA + 5, 4 * MAX_SWA + 0, 5 * MAX_SWA + 0};
        std::vector<int64_t> kf = {1 * MAX_FULL + 0, 2 * MAX_FULL + 0, 3 * MAX_FULL + 5, 4 * MAX_FULL + 0, 5 * MAX_FULL + 0};
        auto ms = make_mask(MAX_SWA, 1, 5, {0, 0, 5, 0, 0});
        auto mf = make_mask(MAX_FULL, 1, 5, {0, 0, 5, 0, 0});
        auto ref = run_step(cpu_be, cpu_buft, *mw_cpu, 1, 1, 5, x, pos, ks, kf, ms, mf);
        auto got = run_step(cv_be, cv_buft, *mw_cv, 1, 1, 5, x, pos, ks, kf, ms, mf);
        ASSERT_TRUE(cos_sim(got, ref) >= 0.998);
    }

    ggml_backend_free(cv_be);
    ggml_backend_free(cpu_be);
}

TEST_CASE(graph_match_vit_double_post_ln_pixel_unshuffle_antialias_pos) {
    // Pure-topology test covering:
    //  1) Conv2D patch embed + antialiased bilinear pos_embd upscale (GGML_SCALE_FLAG_ANTIALIAS)
    //  2) Separate Q/K/V + head_dim=72 + GGML_ROPE_TYPE_VISION (sections={18,18,18,18}) + LayerNorm + GELU
    //  3) Two consecutive Post-LayerNorms (post_ln eps=1e-6 -> input_norm eps=1e-5)
    //  4) pixel_unshuffle / build_patch_merge_permute(scale_factor=2) 2x2 spatial interleave + 2-layer MLP
    auto build_vit = [](uint32_t interp_flags, float post_ln2_eps, bool insert_pad, bool bad_perm,
                        MatchedVitGraph& out) -> bool {
        const int64_t D = 72, NH = 8, H = D * NH; // H = 576 (multiple of 64)
        const int64_t FFN = 400; // multiple of 16, non-64-aligned
        const int64_t P = 14, GW = 6, GH = 6, S = GW * GH, POS_SIDE = 8; // downscale 8x8 -> 6x6
        const int64_t PROJ = 256;
        const size_t mem_sz = 32u * 1024u * 1024u;
        ggml_init_params p{mem_sz, nullptr, true};
        ggml_context* ctx = ggml_init(p);

        ggml_tensor* inp_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, GW * P, GH * P, 3, 1);
        ggml_tensor* patch_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, P, P, 3, H);
        ggml_tensor* patch_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* pos_tbl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, POS_SIDE * POS_SIDE);
        ggml_tensor* positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S * 4);

        // build_inp()
        ggml_tensor* inp = ggml_conv_2d(ctx, patch_w, inp_raw, P, P, 0, 0, 1, 1);
        inp = ggml_reshape_3d(ctx, inp, S, H, 1);
        inp = ggml_cont(ctx, ggml_transpose(ctx, inp));
        inp = ggml_add(ctx, inp, patch_b);

        // resize_position_embeddings()
        ggml_tensor* pos = ggml_reshape_3d(ctx, pos_tbl, H, POS_SIDE, POS_SIDE);
        pos = ggml_permute(ctx, pos, 2, 0, 1, 3);
        pos = ggml_interpolate(ctx, pos, GW, GH, H, 1, uint32_t(GGML_SCALE_MODE_BILINEAR) | interp_flags);
        pos = ggml_permute(ctx, pos, 1, 2, 0, 3);
        pos = ggml_cont_2d(ctx, pos, H, S);

        ggml_tensor* cur = ggml_add(ctx, inp, pos);
        cur = ggml_reshape_2d(ctx, cur, H, S);

        int sects[4] = {int(D / 4), int(D / 4), int(D / 4), int(D / 4)};
        for (int il = 0; il < 2; ++il) {
            ggml_tensor* inpL = cur;
            cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H)),
                           ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));

            ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H);
            ggml_tensor* bq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H);
            ggml_tensor* bk = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H);
            ggml_tensor* bv = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H);
            ggml_tensor* bo = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

            ggml_tensor* q = ggml_reshape_4d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, wq, cur), bq), D, NH, S, 1);
            ggml_tensor* k = ggml_reshape_4d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, wk, cur), bk), D, NH, S, 1);
            ggml_tensor* v = ggml_reshape_4d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, wv, cur), bv), D, NH, S, 1);
            q = ggml_rope_multi(ctx, q, positions, nullptr, int(D / 2), sects, GGML_ROPE_TYPE_VISION,
                                32768, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            k = ggml_rope_multi(ctx, k, positions, nullptr, int(D / 2), sects, GGML_ROPE_TYPE_VISION,
                                32768, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor* fa = ggml_flash_attn_ext(
                ctx, ggml_permute(ctx, q, 0, 2, 1, 3),
                ggml_permute(ctx, ggml_cast(ctx, k, GGML_TYPE_F16), 0, 2, 1, 3),
                ggml_permute(ctx, ggml_cast(ctx, v, GGML_TYPE_F16), 0, 2, 1, 3),
                nullptr, 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
            cur = ggml_add(ctx, ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, H, S)), bo);
            cur = ggml_add(ctx, cur, inpL);
            inpL = cur;

            cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H)),
                           ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
            ggml_tensor* wu = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, FFN);
            ggml_tensor* bu = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, FFN);
            ggml_tensor* wd = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, FFN, H);
            ggml_tensor* bd = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            cur = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, wu, cur), bu));
            cur = ggml_add(ctx, ggml_mul_mat(ctx, wd, cur), bd);
            cur = ggml_add(ctx, inpL, cur);
        }

        // First post-LN (inside build_vit) + 3D reshape
        cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H)),
                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        cur = ggml_reshape_3d(ctx, cur, H, S, 1);

        // Second post-LN (projector input_norm)
        cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, post_ln2_eps), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H)),
                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));

        // build_patch_merge_permute(scale_factor=2)
        int64_t gw = GW, gh = GH;
        cur = ggml_reshape_3d(ctx, cur, H, gw, gh);
        if (insert_pad) {
            cur = ggml_pad(ctx, cur, 0, 2, 0, 0);
            gw += 2;
        }
        cur = ggml_reshape_3d(ctx, cur, H * 2, gw / 2, gh);
        cur = ggml_permute(ctx, cur, 0, 2, 1, 3);
        cur = ggml_cont_3d(ctx, cur, H * 4, gh / 2, gw / 2);
        if (bad_perm) {
            cur = ggml_permute(ctx, cur, 0, 1, 2, 3);
        } else {
            cur = ggml_permute(ctx, cur, 0, 2, 1, 3);
        }
        cur = ggml_cont_2d(ctx, cur, H * 4, (gw / 2) * (gh / 2));

        ggml_tensor* mm1_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H * 4, H * 4);
        ggml_tensor* mm1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H * 4);
        ggml_tensor* mm2_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H * 4, PROJ);
        ggml_tensor* mm2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, PROJ);
        cur = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, mm1_w, cur), mm1_b));
        cur = ggml_add(ctx, ggml_mul_mat(ctx, mm2_w, cur), mm2_b);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_build_forward_expand(gf, cur);
        const bool ok = match_vision_vit_graph(gf, out);
        ggml_free(ctx);
        return ok;
    };

    MatchedVitGraph vit;
    ASSERT_TRUE(build_vit(uint32_t(GGML_SCALE_FLAG_ANTIALIAS), 1e-5f, false, false, vit));
    ASSERT_TRUE(vit.has_patch_embed);
    ASSERT_TRUE(vit.pos_embd_antialias);
    ASSERT_TRUE(!vit.pos_embd_align_corners);
    ASSERT_EQ(vit.patch_size, 14u);
    ASSERT_EQ(vit.grid_w, 6u);
    ASSERT_EQ(vit.grid_h, 6u);
    ASSERT_EQ(vit.layers.size(), 2u);
    ASSERT_EQ(vit.layers[0].head_dim, 72u);
    ASSERT_EQ(vit.layers[0].ffn_size, 400u);
    ASSERT_TRUE(vit.has_post_ln && vit.post_ln_w != nullptr && vit.post_ln_b != nullptr);
    ASSERT_TRUE(vit.has_post_ln2 && vit.post_ln2_w != nullptr && vit.post_ln2_b != nullptr);
    ASSERT_TRUE(std::fabs(vit.post_ln_eps - 1e-6f) < 1e-9f);
    ASSERT_TRUE(std::fabs(vit.post_ln2_eps - 1e-5f) < 1e-9f);
    ASSERT_TRUE(vit.has_merger && vit.merger_interleave_2x2 && !vit.mm0_gelu_erf);
    ASSERT_EQ(vit.merger_grid_w, 6u);
    ASSERT_EQ(vit.merger_grid_h, 6u);
    ASSERT_EQ(vit.projection_dim, 256u);

    // Structural hash must distinguish antialias and post_ln2_eps
    MatchedVitGraph vit_no_aa;
    ASSERT_TRUE(build_vit(0u, 1e-5f, false, false, vit_no_aa));
    ASSERT_TRUE(!vit_no_aa.pos_embd_antialias);
    ASSERT_TRUE(vit.structural_hash != vit_no_aa.structural_hash);

    MatchedVitGraph vit_diff_eps;
    ASSERT_TRUE(build_vit(uint32_t(GGML_SCALE_FLAG_ANTIALIAS), 1e-4f, false, false, vit_diff_eps));
    ASSERT_TRUE(vit.structural_hash != vit_diff_eps.structural_hash);

    // Negative counterexamples: padded unshuffle or mismatched permute must NOT match
    MatchedVitGraph neg_pad;
    ASSERT_TRUE(!build_vit(uint32_t(GGML_SCALE_FLAG_ANTIALIAS), 1e-5f, true, false, neg_pad));
    MatchedVitGraph neg_perm;
    ASSERT_TRUE(!build_vit(uint32_t(GGML_SCALE_FLAG_ANTIALIAS), 1e-5f, false, true, neg_perm));
}

TEST_CASE(bidir_rank_repacked_q8_and_planar_qkv_odd_seq) {
    // Regression test for two cross-encoder BidirPoolKind::Rank defects:
    //  1) Quantized Q8_0 cls_w repacked in-place inside device BufferContext must be
    //     read via repacked_map/fetch_tensor_as_f32_flat instead of raw GGUF blocks
    //     (which previously produced NaN).
    //  2) Planar Q/K/V activation scratch allocation with odd S (S*H*2 not 4096B aligned)
    //     must reserve align_up(S*q*2,4096) + 2*align_up(S*kv*2,4096) so off_v does not
    //     overlap off_k_scr and corrupt the trailing sequence in a batch.
    ASSERT_TRUE(!g_plugin_path.empty());
    setenv("GGML_BACKEND_PATH", g_plugin_path.c_str(), 1);
    ggml_backend_load_all();

    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CV84X6");
    ASSERT_TRUE(dev != nullptr);
    ggml_backend_t npu_be = ggml_backend_dev_init(dev, nullptr);
    ASSERT_TRUE(npu_be != nullptr);
    ggml_backend_t cpu_be = ggml_backend_cpu_init();
    ASSERT_TRUE(cpu_be != nullptr);

    constexpr int64_t H = 256;
    constexpr int64_t F = 512;
    constexpr int64_t S = 5; // Odd S: S*H*2 = 2560 B (not 4096B aligned)
    constexpr int64_t n_heads = 4;
    constexpr int64_t hd = H / n_heads;
    constexpr int64_t n_seqs = 2; // seq0=[0,1], seq1=[2,3,4]

    auto make_q8_0 = [](size_t ne, uint32_t seed, float scale) {
        constexpr size_t blk_sz = 34; // fp16 d (2B) + 32 int8 qs
        const size_t nblk = ne / 32u;
        std::vector<uint8_t> raw(nblk * blk_sz, 0);
        const uint16_t d16 = ggml_fp32_to_fp16(scale);
        uint32_t st = seed;
        for (size_t b = 0; b < nblk; ++b) {
            uint8_t* p = raw.data() + b * blk_sz;
            std::memcpy(p, &d16, sizeof(d16));
            for (size_t j = 0; j < 32u; ++j) {
                st = st * 1664525u + 1013904223u;
                const int8_t q = static_cast<int8_t>(static_cast<int32_t>((st >> 24) & 63u) - 32);
                p[2 + j] = static_cast<uint8_t>(q);
            }
        }
        return raw;
    };

    auto make_f32 = [](size_t ne, uint32_t seed, float amp, float bias = 0.0f) {
        std::vector<float> v(ne);
        uint32_t st = seed;
        for (size_t i = 0; i < ne; ++i) {
            st = st * 1664525u + 1013904223u;
            const float u = static_cast<float>(st >> 16) / 65535.0f;
            v[i] = bias + (u * 2.0f - 1.0f) * amp;
        }
        return v;
    };

    const auto wq_raw = make_q8_0(H * H, 101u, 0.004f);
    const auto wk_raw = make_q8_0(H * H, 102u, 0.004f);
    const auto wv_raw = make_q8_0(H * H, 103u, 0.006f);
    const auto wo_raw = make_q8_0(H * H, 104u, 0.004f);
    const auto wup_raw = make_q8_0(H * F, 105u, 0.004f);
    const auto wdn_raw = make_q8_0(F * H, 106u, 0.004f);
    const auto cls_w_raw = make_q8_0(H * H, 107u, 0.005f);

    const auto wq_b_v = make_f32(H, 201u, 0.05f);
    const auto wk_b_v = make_f32(H, 202u, 0.05f);
    const auto wv_b_v = make_f32(H, 203u, 0.05f);
    const auto wo_b_v = make_f32(H, 204u, 0.05f);
    const auto anw_v = make_f32(H, 205u, 0.1f, 1.0f);
    const auto anb_v = make_f32(H, 206u, 0.05f);
    const auto bup_v = make_f32(F, 207u, 0.05f);
    const auto bdn_v = make_f32(H, 208u, 0.05f);
    const auto fnw_v = make_f32(H, 209u, 0.1f, 1.0f);
    const auto fnb_v = make_f32(H, 210u, 0.05f);
    const auto cls_b_v = make_f32(H, 211u, 0.1f);
    const auto cls_out_w_v = make_f32(H, 212u, 0.25f);
    const auto cls_out_b_v = std::vector<float>{0.15f};

    std::vector<float> x_vals = make_f32(H * S, 301u, 1.0f);
    // Give seq1 tokens distinct sign/magnitude so seq0 and seq1 scores clearly differ
    for (int64_t t = 2; t < S; ++t) {
        for (int64_t h = 0; h < H; ++h) {
            x_vals[static_cast<size_t>(t * H + h)] = -1.25f * x_vals[static_cast<size_t>(t * H + h)] + 0.35f;
        }
    }
    const std::vector<int32_t> cls_ids_v = {0, 2};
    // Block-diagonal 2-sequence F16 attention mask [S, S]: seq0={0,1}, seq1={2,3,4}
    std::vector<ggml_fp16_t> mask_vals(S * S);
    for (int64_t r = 0; r < S; ++r) {
        for (int64_t c = 0; c < S; ++c) {
            const bool same_seq = ((r < 2) == (c < 2));
            mask_vals[static_cast<size_t>(r * S + c)] = ggml_fp32_to_fp16(same_seq ? 0.0f : -INFINITY);
        }
    }

    auto run_on_backend = [&](ggml_backend_t be, bool check_match) -> std::vector<float> {
        std::vector<uint8_t> wctx_mem(1024 * 1024, 0);
        std::vector<uint8_t> gctx_mem(2 * 1024 * 1024, 0);
        ggml_context* wctx = ggml_init(ggml_init_params{wctx_mem.size(), wctx_mem.data(), true});
        ggml_context* gctx = ggml_init(ggml_init_params{gctx_mem.size(), gctx_mem.data(), true});
        ASSERT_TRUE(wctx != nullptr && gctx != nullptr);

        ggml_tensor* wq = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, H, H);
        ggml_tensor* wq_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* wk = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, H, H);
        ggml_tensor* wk_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* wv = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, H, H);
        ggml_tensor* wv_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* wo = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, H, H);
        ggml_tensor* wo_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* anw = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* anb = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* wup = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, H, F);
        ggml_tensor* bup = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, F);
        ggml_tensor* wdn = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, F, H);
        ggml_tensor* bdn = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* fnw = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* fnb = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* cls_w = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, H, H);
        ggml_tensor* cls_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H);
        ggml_tensor* cls_out_w = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, H, 1);
        ggml_tensor* cls_out_b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, 1);

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
        ASSERT_TRUE(wbuf != nullptr);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        ggml_backend_tensor_set(wq, wq_raw.data(), 0, wq_raw.size());
        ggml_backend_tensor_set(wq_b, wq_b_v.data(), 0, wq_b_v.size() * sizeof(float));
        ggml_backend_tensor_set(wk, wk_raw.data(), 0, wk_raw.size());
        ggml_backend_tensor_set(wk_b, wk_b_v.data(), 0, wk_b_v.size() * sizeof(float));
        ggml_backend_tensor_set(wv, wv_raw.data(), 0, wv_raw.size());
        ggml_backend_tensor_set(wv_b, wv_b_v.data(), 0, wv_b_v.size() * sizeof(float));
        ggml_backend_tensor_set(wo, wo_raw.data(), 0, wo_raw.size());
        ggml_backend_tensor_set(wo_b, wo_b_v.data(), 0, wo_b_v.size() * sizeof(float));
        ggml_backend_tensor_set(anw, anw_v.data(), 0, anw_v.size() * sizeof(float));
        ggml_backend_tensor_set(anb, anb_v.data(), 0, anb_v.size() * sizeof(float));
        ggml_backend_tensor_set(wup, wup_raw.data(), 0, wup_raw.size());
        ggml_backend_tensor_set(bup, bup_v.data(), 0, bup_v.size() * sizeof(float));
        ggml_backend_tensor_set(wdn, wdn_raw.data(), 0, wdn_raw.size());
        ggml_backend_tensor_set(bdn, bdn_v.data(), 0, bdn_v.size() * sizeof(float));
        ggml_backend_tensor_set(fnw, fnw_v.data(), 0, fnw_v.size() * sizeof(float));
        ggml_backend_tensor_set(fnb, fnb_v.data(), 0, fnb_v.size() * sizeof(float));
        ggml_backend_tensor_set(cls_w, cls_w_raw.data(), 0, cls_w_raw.size());
        ggml_backend_tensor_set(cls_b, cls_b_v.data(), 0, cls_b_v.size() * sizeof(float));
        ggml_backend_tensor_set(cls_out_w, cls_out_w_v.data(), 0, cls_out_w_v.size() * sizeof(float));
        ggml_backend_tensor_set(cls_out_b, cls_out_b_v.data(), 0, cls_out_b_v.size() * sizeof(float));

        ggml_tensor* x_in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, H, S);
        ggml_tensor* kq_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, S, S);
        ggml_tensor* cls_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_seqs);
        ggml_set_input(x_in);
        ggml_set_input(kq_mask);
        ggml_set_input(cls_ids);

        auto make_ln = [&](ggml_tensor* inp, ggml_tensor* lw, ggml_tensor* lb) {
            ggml_tensor* y = ggml_norm(gctx, inp, 1e-5f);
            y = ggml_mul(gctx, y, lw);
            return ggml_add(gctx, y, lb);
        };

        ggml_tensor* cur = x_in;
        ggml_tensor* q = ggml_add(gctx, ggml_mul_mat(gctx, wq, cur), wq_b);
        ggml_tensor* k = ggml_add(gctx, ggml_mul_mat(gctx, wk, cur), wk_b);
        ggml_tensor* v = ggml_add(gctx, ggml_mul_mat(gctx, wv, cur), wv_b);
        q = ggml_permute(gctx, ggml_reshape_3d(gctx, q, hd, n_heads, S), 0, 2, 1, 3);
        k = ggml_cast(gctx, ggml_permute(gctx, ggml_reshape_3d(gctx, k, hd, n_heads, S), 0, 2, 1, 3), GGML_TYPE_F16);
        v = ggml_cast(gctx, ggml_permute(gctx, ggml_reshape_3d(gctx, v, hd, n_heads, S), 0, 2, 1, 3), GGML_TYPE_F16);
        ggml_tensor* fa = ggml_flash_attn_ext(gctx, q, k, v, kq_mask, 1.0f / std::sqrt(static_cast<float>(hd)), 0.0f, 0.0f);
        ggml_tensor* ao = ggml_add(gctx, ggml_mul_mat(gctx, wo, ggml_reshape_2d(gctx, fa, H, S)), wo_b);
        cur = make_ln(ggml_add(gctx, ao, x_in), anw, anb);

        ggml_tensor* res2 = cur;
        ggml_tensor* ff = ggml_gelu(gctx, ggml_add(gctx, ggml_mul_mat(gctx, wup, cur), bup));
        ff = ggml_add(gctx, ggml_mul_mat(gctx, wdn, ff), bdn);
        cur = make_ln(ggml_add(gctx, ff, res2), fnw, fnb);

        // Cross-Encoder Rank head: CLS -> Q8_0 cls_w + cls_b -> Tanh -> F32 cls_out_w + cls_out_b
        ggml_tensor* pooled = ggml_get_rows(gctx, cur, cls_ids);
        ggml_tensor* dense = ggml_tanh(gctx, ggml_add(gctx, ggml_mul_mat(gctx, cls_w, pooled), cls_b));
        ggml_tensor* out = ggml_add(gctx, ggml_mul_mat(gctx, cls_out_w, dense), cls_out_b);
        ggml_set_output(out);

        ggml_cgraph* gf = ggml_new_graph_custom(gctx, 1024, false);
        ggml_build_forward_expand(gf, out);

        if (check_match) {
            MatchedBidirEncoderGraph m;
            ASSERT_TRUE(match_bidir_encoder_graph(gf, m));
            ASSERT_EQ(m.S, static_cast<uint32_t>(S));
            ASSERT_EQ(m.layers.size(), 1u);
            ASSERT_EQ(static_cast<int>(m.pool_kind), static_cast<int>(BidirPoolKind::Rank));
            ASSERT_EQ(m.cls_w, cls_w);
            ASSERT_EQ(m.cls_out_w, cls_out_w);
        }

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        ASSERT_TRUE(alloc != nullptr);
        ASSERT_TRUE(ggml_gallocr_alloc_graph(alloc, gf));

        ggml_backend_tensor_set(x_in, x_vals.data(), 0, x_vals.size() * sizeof(float));
        ggml_backend_tensor_set(kq_mask, mask_vals.data(), 0, mask_vals.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(cls_ids, cls_ids_v.data(), 0, cls_ids_v.size() * sizeof(int32_t));

        ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);

        std::vector<float> scores(n_seqs, -999.0f);
        ggml_backend_tensor_get(out, scores.data(), 0, scores.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_backend_buffer_free(wbuf);
        ggml_free(gctx);
        ggml_free(wctx);
        return scores;
    };

    const auto ref_scores = run_on_backend(cpu_be, false);
    const auto npu_scores = run_on_backend(npu_be, true);

    ASSERT_EQ(ref_scores.size(), static_cast<size_t>(n_seqs));
    ASSERT_EQ(npu_scores.size(), static_cast<size_t>(n_seqs));
    ASSERT_TRUE(std::fabs(ref_scores[0] - ref_scores[1]) > 1e-3f);
    for (size_t i = 0; i < static_cast<size_t>(n_seqs); ++i) {
        ASSERT_TRUE(std::isfinite(ref_scores[i]));
        ASSERT_TRUE(std::isfinite(npu_scores[i]));
        ASSERT_TRUE(std::fabs(npu_scores[i] - ref_scores[i]) < 0.05f);
    }

    ggml_backend_free(cpu_be);
    ggml_backend_free(npu_be);
}

int main(int argc, char** argv) {
    if (argc >= 2) {
        g_plugin_path = argv[1];
    }
    return test_fw::run_all("test_ggml_backend");
}
