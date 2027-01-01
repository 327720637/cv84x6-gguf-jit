#include "cv84x6/ggml_graph_plan.hpp"
#include "cv84x6/types.hpp"
#include "test_framework.hpp"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace cv84x6;

namespace {

std::string g_plugin_path;

ggml_backend_dev_t load_cv84x6_dev() {
    static ggml_backend_dev_t cached = nullptr;
    if (cached) return cached;
    ggml_backend_reg_t reg = ggml_backend_load(g_plugin_path.c_str());
    ASSERT_TRUE(reg != nullptr);
    ASSERT_TRUE(ggml_backend_reg_dev_count(reg) >= 1);
    cached = ggml_backend_reg_dev_get(reg, 0);
    ASSERT_TRUE(cached != nullptr);
    return cached;
}

struct XorShift {
    uint64_t s = 0x5EEDCAFE12345679ULL;
    uint64_t next() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    float f32(float lo = -0.5f, float hi = 0.5f) {
        double u = static_cast<double>(next() >> 11) / static_cast<double>(1ULL << 53);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

std::vector<float> rand_f32(XorShift& rng, size_t n, float lo = -0.35f, float hi = 0.35f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.f32(lo, hi);
    return v;
}

std::vector<ggml_fp16_t> to_f16(const std::vector<float>& src) {
    std::vector<ggml_fp16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = ggml_fp32_to_fp16(src[i]);
    return dst;
}

std::vector<ggml_bf16_t> to_bf16(const std::vector<float>& src) {
    std::vector<ggml_bf16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = ggml_fp32_to_bf16(src[i]);
    return dst;
}

double cosine_sim(const std::vector<float>& ref, const std::vector<float>& got, float& max_err_out) {
    ASSERT_EQ(ref.size(), got.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_e = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i]));
        dot += static_cast<double>(ref[i]) * static_cast<double>(got[i]);
        na += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        nb += static_cast<double>(got[i]) * static_cast<double>(got[i]);
        float e = std::fabs(ref[i] - got[i]);
        if (e > max_e) max_e = e;
    }
    max_err_out = max_e;
    return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

struct TensorInit {
    ggml_tensor* t = nullptr;
    std::vector<uint8_t> bytes;
};

template <typename T>
TensorInit make_init(ggml_tensor* t, const std::vector<T>& v) {
    TensorInit ti;
    ti.t = t;
    ti.bytes.resize(v.size() * sizeof(T));
    std::memcpy(ti.bytes.data(), v.data(), ti.bytes.size());
    return ti;
}

std::vector<float> exec_graph_on_backend(ggml_backend_t backend, ggml_context* ctx_w, ggml_context* ctx_g,
                                         ggml_tensor* out, const std::vector<TensorInit>& weights,
                                         const std::vector<TensorInit>& inputs) {
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    ASSERT_TRUE(wbuf != nullptr);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto& wi : weights) {
        ggml_backend_tensor_set(wi.t, wi.bytes.data(), 0, wi.bytes.size());
    }

    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(ctx_g, backend);
    ASSERT_TRUE(gbuf != nullptr);
    for (const auto& ii : inputs) {
        ggml_backend_tensor_set(ii.t, ii.bytes.data(), 0, ii.bytes.size());
    }

    ggml_cgraph* gf = ggml_new_graph_custom(ctx_g, 4096, false);
    ggml_build_forward_expand(gf, out);
    ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);

    std::vector<float> res(static_cast<size_t>(ggml_nelements(out)));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

    ggml_backend_buffer_free(gbuf);
    ggml_backend_buffer_free(wbuf);
    return res;
}

} // namespace

// ----------------------------------------------------------------------------
// 1. Audio Encoder: Inline 2x Conv1D Stem + 2L MHA + ReLU MLP + AvgPool1D(5,5)
// ----------------------------------------------------------------------------
TEST_CASE(whisper_conv1d_stem_relu_mlp_avgpool5_plan_and_parity) {
    const int n_mels = 32, n_frames = 40, n_state = 64, n_head = 4, d_head = 16, n_ffn = 128, n_out = 96;
    const int n_tokens = n_frames / 2; // 20 -> avg_pool(5,5) -> 4 tokens
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d_head));

    auto run_once = [&](bool use_npu, bool check_plan) -> std::vector<float> {
        XorShift rng;
        std::vector<uint8_t> wmeta(512 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});

        std::vector<TensorInit> w_inits;
        auto add_w_f16 = [&](int64_t ne0, int64_t ne1, int64_t ne2 = 1) {
            ggml_tensor* t = (ne2 > 1) ? ggml_new_tensor_3d(ctx_w, GGML_TYPE_F16, ne0, ne1, ne2)
                                       : ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, ne0, ne1);
            w_inits.push_back(make_init(t, to_f16(rand_f32(rng, static_cast<size_t>(ne0 * ne1 * ne2), -0.15f, 0.15f))));
            return t;
        };
        auto add_w_bf16 = [&](int64_t ne0, int64_t ne1) {
            ggml_tensor* t = ggml_new_tensor_2d(ctx_w, GGML_TYPE_BF16, ne0, ne1);
            w_inits.push_back(make_init(t, to_bf16(rand_f32(rng, static_cast<size_t>(ne0 * ne1), -0.15f, 0.15f))));
            return t;
        };
        auto add_b_f32 = [&](int64_t ne0, int64_t ne1 = 1, float lo = -0.05f, float hi = 0.05f) {
            ggml_tensor* t = (ne1 > 1) ? ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, ne0, ne1)
                                       : ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, ne0);
            w_inits.push_back(make_init(t, rand_f32(rng, static_cast<size_t>(ne0 * ne1), lo, hi)));
            return t;
        };

        ggml_tensor* c1_w = add_w_f16(3, n_mels, n_state);
        ggml_tensor* c1_b = add_b_f32(1, n_state);
        ggml_tensor* c2_w = add_w_f16(3, n_state, n_state);
        ggml_tensor* c2_b = add_b_f32(1, n_state);
        ggml_tensor* pe_w = add_b_f32(n_state, 64, -0.1f, 0.1f);

        struct Ly { ggml_tensor *ln1_w, *ln1_b, *qw, *qb, *kw, *vw, *vb, *ow, *ob, *ln2_w, *ln2_b, *f1w, *f1b, *f2w, *f2b; };
        std::vector<Ly> lys(2);
        for (auto& l : lys) {
            l.ln1_w = add_b_f32(n_state, 1, 0.8f, 1.2f);
            l.ln1_b = add_b_f32(n_state);
            l.qw = add_w_bf16(n_state, n_state); l.qb = add_b_f32(n_state);
            l.kw = add_w_bf16(n_state, n_state);
            l.vw = add_w_bf16(n_state, n_state); l.vb = add_b_f32(n_state);
            l.ow = add_w_bf16(n_state, n_state); l.ob = add_b_f32(n_state);
            l.ln2_w = add_b_f32(n_state, 1, 0.8f, 1.2f);
            l.ln2_b = add_b_f32(n_state);
            l.f1w = add_w_bf16(n_state, n_ffn); l.f1b = add_b_f32(n_ffn);
            l.f2w = add_w_bf16(n_ffn, n_state); l.f2b = add_b_f32(n_state);
        }
        ggml_tensor* lnf_w = add_b_f32(n_state, 1, 0.8f, 1.2f);
        ggml_tensor* lnf_b = add_b_f32(n_state);
        ggml_tensor* p1_w = add_w_bf16(n_state, n_out); ggml_tensor* p1_b = add_b_f32(n_out);
        ggml_tensor* p2_w = add_w_bf16(n_out, n_out);   ggml_tensor* p2_b = add_b_f32(n_out);

        ggml_tensor* inp = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, n_frames, n_mels);
        std::vector<TensorInit> g_inits = { make_init(inp, rand_f32(rng, static_cast<size_t>(n_frames * n_mels), -0.8f, 0.8f)) };

        ggml_tensor* cur = ggml_gelu(ctx_g, ggml_add(ctx_g, ggml_conv_1d_ph(ctx_g, c1_w, inp, 1, 1), c1_b));
        cur = ggml_gelu(ctx_g, ggml_add(ctx_g, ggml_conv_1d_ph(ctx_g, c2_w, cur, 2, 1), c2_b));
        ggml_tensor* pe_v = ggml_view_2d(ctx_g, pe_w, n_state, n_tokens, pe_w->ne[0] * sizeof(float), 0);
        ggml_tensor* inpL = ggml_add(ctx_g, pe_v, ggml_cont(ctx_g, ggml_transpose(ctx_g, cur)));

        for (const auto& l : lys) {
            cur = ggml_add(ctx_g, ggml_mul(ctx_g, ggml_norm(ctx_g, inpL, 1e-5f), l.ln1_w), l.ln1_b);
            ggml_tensor* Q = ggml_permute(ctx_g, ggml_reshape_3d(ctx_g, ggml_add(ctx_g, ggml_mul_mat(ctx_g, l.qw, cur), l.qb), d_head, n_head, n_tokens), 0, 2, 1, 3);
            ggml_tensor* K = ggml_permute(ctx_g, ggml_cast(ctx_g, ggml_reshape_3d(ctx_g, ggml_mul_mat(ctx_g, l.kw, cur), d_head, n_head, n_tokens), GGML_TYPE_F16), 0, 2, 1, 3);
            ggml_tensor* V = ggml_cast(ctx_g, ggml_permute(ctx_g, ggml_reshape_3d(ctx_g, ggml_add(ctx_g, ggml_mul_mat(ctx_g, l.vw, cur), l.vb), d_head, n_head, n_tokens), 1, 2, 0, 3), GGML_TYPE_F16);
            ggml_tensor* KQ_sm = ggml_soft_max_ext(ctx_g, ggml_mul_mat(ctx_g, K, Q), nullptr, kq_scale, 0.0f);
            cur = ggml_cont_2d(ctx_g, ggml_permute(ctx_g, ggml_mul_mat(ctx_g, V, KQ_sm), 0, 2, 1, 3), n_state, n_tokens);
            ggml_tensor* inpFF = ggml_add(ctx_g, ggml_add(ctx_g, ggml_mul_mat(ctx_g, l.ow, cur), l.ob), inpL);
            cur = ggml_add(ctx_g, ggml_mul(ctx_g, ggml_norm(ctx_g, inpFF, 1e-5f), l.ln2_w), l.ln2_b);
            cur = ggml_gelu(ctx_g, ggml_add(ctx_g, ggml_mul_mat(ctx_g, l.f1w, cur), l.f1b));
            inpL = ggml_add(ctx_g, ggml_add(ctx_g, ggml_mul_mat(ctx_g, l.f2w, cur), l.f2b), inpFF);
        }
        cur = ggml_add(ctx_g, ggml_mul(ctx_g, ggml_norm(ctx_g, inpL, 1e-5f), lnf_w), lnf_b);
        cur = ggml_relu(ctx_g, ggml_add(ctx_g, ggml_mul_mat(ctx_g, p1_w, cur), p1_b));
        cur = ggml_add(ctx_g, ggml_mul_mat(ctx_g, p2_w, cur), p2_b);
        cur = ggml_cpy(ctx_g, ggml_permute(ctx_g, cur, 1, 0, 2, 3), ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, n_tokens, n_out));
        cur = ggml_pool_1d(ctx_g, cur, GGML_OP_POOL_AVG, 5, 5, 0);
        cur = ggml_cpy(ctx_g, ggml_permute(ctx_g, cur, 1, 0, 2, 3), ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, n_out, n_tokens / 5));

        if (check_plan) {
            ggml_cgraph* gf = ggml_new_graph_custom(ctx_g, 4096, false);
            ggml_build_forward_expand(gf, cur);
            MatchedAudioEncoderGraph plan;
            ASSERT_TRUE(match_audio_encoder_graph(gf, plan));
            ASSERT_EQ(plan.conv1d_stem.size(), 2u);
            ASSERT_EQ(plan.layers.size(), 2u);
            ASSERT_TRUE(plan.mlp_head.valid);
            ASSERT_TRUE(plan.mlp_head.act == EncoderMlpAct::Relu);
            ASSERT_TRUE(plan.avg_pool.valid);
            ASSERT_EQ(plan.avg_pool.kernel, 5u);
            ASSERT_EQ(plan.avg_pool.stride, 5u);
            ASSERT_EQ(plan.avg_pool.out_tokens, 4u);
        }

        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);
        auto out_v = exec_graph_on_backend(be, ctx_w, ctx_g, cur, w_inits, g_inits);
        ggml_backend_free(be);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return out_v;
    };

    auto ref = run_once(false, true);
    auto got = run_once(true, false);
    float max_e = 0.0f;
    double cos = cosine_sim(ref, got, max_e);
    ASSERT_TRUE(cos >= 0.999);
    ASSERT_TRUE(max_e <= 0.05f);
}

// ----------------------------------------------------------------------------
// 2. DiT Block: B=2 Shared Masked Attention + NLC CausalConv1D + Decomposed Mish
// ----------------------------------------------------------------------------
TEST_CASE(dit_cfg_batch2_masked_attn_causal_conv1d_mish_parity) {
    const int T = 16, B = 2, H = 64, n_head = 4, d_head = 16;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d_head));

    auto run_once = [&](bool use_npu) -> std::vector<float> {
        XorShift rng;
        std::vector<uint8_t> wmeta(256 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});

        std::vector<TensorInit> w_inits;
        auto add_bf16 = [&](int64_t ne0, int64_t ne1, int64_t ne2 = 1) {
            ggml_tensor* t = (ne2 > 1) ? ggml_new_tensor_3d(ctx_w, GGML_TYPE_BF16, ne0, ne1, ne2)
                                       : ggml_new_tensor_2d(ctx_w, GGML_TYPE_BF16, ne0, ne1);
            w_inits.push_back(make_init(t, to_bf16(rand_f32(rng, static_cast<size_t>(ne0 * ne1 * ne2), -0.15f, 0.15f))));
            return t;
        };
        auto add_f32 = [&](int64_t ne0, float lo = -0.05f, float hi = 0.05f) {
            ggml_tensor* t = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, ne0);
            w_inits.push_back(make_init(t, rand_f32(rng, static_cast<size_t>(ne0), lo, hi)));
            return t;
        };

        ggml_tensor* q_w = add_bf16(H, H); ggml_tensor* q_b = add_f32(H);
        ggml_tensor* k_w = add_bf16(H, H); ggml_tensor* k_b = add_f32(H);
        ggml_tensor* v_w = add_bf16(H, H); ggml_tensor* v_b = add_f32(H);
        ggml_tensor* o_w = add_bf16(H, H); ggml_tensor* o_b = add_f32(H);
        ggml_tensor* qn_w = add_f32(d_head, 0.8f, 1.2f); ggml_tensor* qn_b = add_f32(d_head);
        ggml_tensor* kn_w = add_f32(d_head, 0.8f, 1.2f); ggml_tensor* kn_b = add_f32(d_head);
        ggml_tensor* c1_w = add_bf16(3, H, H); ggml_tensor* c1_b = add_f32(H);
        ggml_tensor* cln_w = add_f32(H, 0.8f, 1.2f); ggml_tensor* cln_b = add_f32(H);
        ggml_tensor* c2_w = add_bf16(3, H, H); ggml_tensor* c2_b = add_f32(H);

        ggml_tensor* x_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, H, T, B);
        ggml_tensor* mask_4d = ggml_new_tensor_4d(ctx_g, GGML_TYPE_F32, T, T, 1, B);
        std::vector<float> mask_v(static_cast<size_t>(T * T * B), 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int q = 0; q < T; ++q) {
                for (int k = 0; k < T; ++k) {
                    if (k > q + (b == 0 ? 2 : 4)) mask_v[static_cast<size_t>((b * T + q) * T + k)] = -1e9f;
                }
            }
        }
        std::vector<TensorInit> g_inits = {
            make_init(x_in, rand_f32(rng, static_cast<size_t>(H * T * B), -0.5f, 0.5f)),
            make_init(mask_4d, mask_v),
        };

        // Shared broadcast-per-head mask (reused twice to test shared mask peeling)
        ggml_tensor* mask_3d = ggml_reshape_3d(
            ctx_g, ggml_cont(ctx_g, ggml_repeat(ctx_g, mask_4d, ggml_new_tensor_4d(ctx_g, GGML_TYPE_F32, T, T, n_head, B))),
            T, T, n_head * B);

        auto attn_block = [&](ggml_tensor* x) {
            ggml_tensor* q = ggml_add(ctx_g, ggml_mul_mat(ctx_g, q_w, x), q_b);
            ggml_tensor* k = ggml_add(ctx_g, ggml_mul_mat(ctx_g, k_w, x), k_b);
            ggml_tensor* v = ggml_add(ctx_g, ggml_mul_mat(ctx_g, v_w, x), v_b);
            q = ggml_add(ctx_g, ggml_mul(ctx_g, ggml_norm(ctx_g, ggml_reshape_4d(ctx_g, q, d_head, n_head, T, B), 1e-5f), qn_w), qn_b);
            k = ggml_add(ctx_g, ggml_mul(ctx_g, ggml_norm(ctx_g, ggml_reshape_4d(ctx_g, k, d_head, n_head, T, B), 1e-5f), kn_w), kn_b);
            v = ggml_reshape_4d(ctx_g, v, d_head, n_head, T, B);
            ggml_tensor* q3 = ggml_reshape_3d(ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, q, 0, 2, 1, 3)), d_head, T, n_head * B);
            ggml_tensor* k3 = ggml_reshape_3d(ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, k, 0, 2, 1, 3)), d_head, T, n_head * B);
            ggml_tensor* vh = ggml_cont(ctx_g, ggml_permute(ctx_g, v, 0, 2, 1, 3));
            ggml_tensor* v3 = ggml_reshape_3d(ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, vh, 1, 0, 2, 3)), T, d_head, n_head * B);
            ggml_tensor* sm = ggml_soft_max_ext(ctx_g, ggml_mul_mat(ctx_g, k3, q3), mask_3d, kq_scale, 0.0f);
            ggml_tensor* c4 = ggml_reshape_4d(ctx_g, ggml_mul_mat(ctx_g, v3, sm), d_head, T, n_head, B);
            ggml_tensor* cm = ggml_reshape_3d(ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, c4, 0, 2, 1, 3)), H, T, B);
            return ggml_add(ctx_g, x, ggml_add(ctx_g, ggml_mul_mat(ctx_g, o_w, cm), o_b));
        };
        auto causal_conv_nlc = [&](ggml_tensor* x, ggml_tensor* w, ggml_tensor* b) {
            ggml_tensor* x_tcb = ggml_cont(ctx_g, ggml_permute(ctx_g, x, 1, 0, 2, 3));
            ggml_tensor* x_pad = ggml_pad_ext(ctx_g, x_tcb, 2, 0, 0, 0, 0, 0, 0, 0);
            ggml_tensor* col = ggml_im2col(ctx_g, w, x_pad, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
            ggml_tensor* col2 = ggml_reshape_2d(ctx_g, col, 3 * H, T * B);
            ggml_tensor* w2 = ggml_reshape_2d(ctx_g, w, 3 * H, H);
            ggml_tensor* y = ggml_reshape_3d(ctx_g, ggml_mul_mat(ctx_g, w2, col2), H, T, B);
            return ggml_add(ctx_g, y, ggml_reshape_3d(ctx_g, b, H, 1, 1));
        };

        ggml_tensor* x = attn_block(x_in);
        x = attn_block(x);
        ggml_tensor* xc = causal_conv_nlc(x, c1_w, c1_b);
        xc = ggml_add(ctx_g, ggml_mul(ctx_g, ggml_norm(ctx_g, xc, 1e-5f), cln_w), cln_b);
        // Decomposed Mish: x * tanh(log(exp(x) + exp(x - x)))
        ggml_tensor* zeros = ggml_sub(ctx_g, xc, xc);
        ggml_tensor* ones = ggml_exp(ctx_g, zeros);
        ggml_tensor* sp = ggml_log(ctx_g, ggml_add(ctx_g, ggml_exp(ctx_g, xc), ones));
        xc = ggml_mul(ctx_g, xc, ggml_tanh(ctx_g, sp));
        xc = causal_conv_nlc(xc, c2_w, c2_b);
        ggml_tensor* out = ggml_add(ctx_g, x, xc);

        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);
        auto out_v = exec_graph_on_backend(be, ctx_w, ctx_g, out, w_inits, g_inits);
        ggml_backend_free(be);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return out_v;
    };

    auto ref = run_once(false);
    auto got = run_once(true);
    float max_e = 0.0f;
    double cos = cosine_sim(ref, got, max_e);
    ASSERT_TRUE(cos >= 0.999);
    ASSERT_TRUE(max_e <= 0.05f);
}

// ----------------------------------------------------------------------------
// 3. Causal Vocoder Block: Causal Pad+Conv1D + ELU + LeakyReLU + Snake1D
// ----------------------------------------------------------------------------
TEST_CASE(causal_vocoder_conv1d_snake_leakyrelu_elu_parity) {
    const int T = 32, C = 32;

    auto run_once = [&](bool use_npu) -> std::vector<float> {
        XorShift rng;
        std::vector<uint8_t> wmeta(128 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(2048 * ggml_tensor_overhead() + ggml_graph_overhead_custom(2048, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});

        std::vector<TensorInit> w_inits;
        auto add_f32_3d = [&](int64_t ne0, int64_t ne1, int64_t ne2) {
            ggml_tensor* t = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, ne0, ne1, ne2);
            w_inits.push_back(make_init(t, rand_f32(rng, static_cast<size_t>(ne0 * ne1 * ne2), -0.15f, 0.15f)));
            return t;
        };
        auto add_f32_1d = [&](int64_t ne0, float lo, float hi) {
            ggml_tensor* t = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, ne0);
            w_inits.push_back(make_init(t, rand_f32(rng, static_cast<size_t>(ne0), lo, hi)));
            return t;
        };

        ggml_tensor* w1 = add_f32_3d(4, C, C); ggml_tensor* b1 = add_f32_1d(C, -0.05f, 0.05f);
        ggml_tensor* w2 = add_f32_3d(3, C, C); ggml_tensor* b2 = add_f32_1d(C, -0.05f, 0.05f);
        ggml_tensor* alpha = add_f32_1d(C, 0.4f, 1.5f);

        ggml_tensor* x_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, T, C, 1);
        std::vector<TensorInit> g_inits = { make_init(x_in, rand_f32(rng, static_cast<size_t>(T * C), -1.0f, 1.0f)) };

        auto conv1d_ncl = [&](ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int pad_l, int dil) {
            const int64_t K = w->ne[0];
            ggml_tensor* xp = ggml_pad_ext(ctx_g, x, pad_l, 0, 0, 0, 0, 0, 0, 0);
            ggml_tensor* col = ggml_im2col(ctx_g, w, xp, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
            ggml_tensor* col2 = ggml_cont(ctx_g, ggml_reshape_2d(ctx_g, col, col->ne[0], col->ne[2] * col->ne[1]));
            ggml_tensor* w2d = ggml_cont(ctx_g, ggml_reshape_2d(ctx_g, w, K * C, C));
            ggml_tensor* mm = ggml_mul_mat(ctx_g, col2, w2d);
            ggml_tensor* y = ggml_cont(ctx_g, ggml_reshape_3d(ctx_g, mm, col->ne[1], C, 1));
            ggml_tensor* b1d = ggml_cont(ctx_g, ggml_reshape_3d(ctx_g, b, 1, C, 1));
            return ggml_add(ctx_g, y, ggml_repeat(ctx_g, b1d, y));
        };

        ggml_tensor* x = conv1d_ncl(x_in, w1, b1, 3, 1);
        x = ggml_elu(ctx_g, x);
        x = ggml_leaky_relu(ctx_g, x, 0.1f, false);
        // Snake1D with REPEAT(RESHAPE(alpha)) + ggml_scale_bias(alpha_rep, 1.0, 1e-9)
        ggml_tensor* a_rep = ggml_repeat(ctx_g, ggml_reshape_3d(ctx_g, alpha, 1, C, 1), x);
        ggml_tensor* s = ggml_sin(ctx_g, ggml_mul(ctx_g, x, a_rep));
        ggml_tensor* xt = ggml_add(ctx_g, x, ggml_div(ctx_g, ggml_mul(ctx_g, s, s), ggml_scale_bias(ctx_g, a_rep, 1.0f, 1e-9f)));
        xt = conv1d_ncl(xt, w2, b2, 6, 3);
        ggml_tensor* out = ggml_add(ctx_g, x, xt);

        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);
        auto out_v = exec_graph_on_backend(be, ctx_w, ctx_g, out, w_inits, g_inits);
        ggml_backend_free(be);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return out_v;
    };

    auto ref = run_once(false);
    auto got = run_once(true);
    float max_e = 0.0f;
    double cos = cosine_sim(ref, got, max_e);
    ASSERT_TRUE(cos >= 0.999);
    ASSERT_TRUE(max_e <= 0.05f);
}

// ----------------------------------------------------------------------------
// 4. Dense D=64 Odd-Position KV Sub-256B Alignment Invariant
// ----------------------------------------------------------------------------
TEST_CASE(dense_head_dim_64_kv_write_sub256_alignment) {
    constexpr uint32_t head_dim = 64u;
    constexpr uint32_t max_seq = 256u;
    constexpr uint64_t kv_stream_bytes = static_cast<uint64_t>(max_seq) * head_dim * 2ULL;
    for (uint32_t strm = 0; strm < 4u; ++strm) {
        for (uint32_t cell = 0; cell < 16u; ++cell) {
            const uint64_t raw_shift = static_cast<uint64_t>(strm) * kv_stream_bytes +
                                       static_cast<uint64_t>(cell) * head_dim * 2ULL;
            const uint64_t aligned = raw_shift & ~255ULL;
            const uint32_t sub256 = static_cast<uint32_t>(raw_shift & 255ULL);
            ASSERT_EQ(aligned % 256ULL, 0ULL);
            ASSERT_EQ(aligned + sub256, raw_shift);
            ASSERT_EQ(sub256, (cell & 1u) ? 128u : 0u);
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Fused B=2 CFG AdaLN-Zero DiT Block (2 layers sharing mask, Conv1D + QK-Norm)
// ----------------------------------------------------------------------------
TEST_CASE(fused_cfg_dit_block_b2_shared_mask_conv_qknorm_parity) {
    const int H = 512, n_head = 8, d_head = 64, FFN = 1024, T = 16, B = 2, n_blk = 2;
    const float eps = 1e-5f;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d_head));

    auto run_once = [&](bool use_npu) -> std::vector<float> {
        XorShift rng;
        std::vector<uint8_t> wmeta(512 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});
        std::vector<TensorInit> w_inits, g_inits;

        auto make_w2 = [&](int64_t ne0, int64_t ne1, float s = 0.08f) {
            auto* t = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, ne0, ne1);
            w_inits.push_back(make_init(t, rand_f32(rng, static_cast<size_t>(ne0 * ne1), -s, s)));
            return t;
        };
        auto make_w1 = [&](int64_t ne0, float lo = -0.1f, float hi = 0.1f) {
            auto* t = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, ne0);
            w_inits.push_back(make_init(t, rand_f32(rng, static_cast<size_t>(ne0), lo, hi)));
            return t;
        };
        auto make_c1 = [&](int64_t k, int64_t ic, int64_t oc) {
            auto* t = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F16, k, ic, oc);
            w_inits.push_back(make_init(t, to_f16(rand_f32(rng, static_cast<size_t>(k * ic * oc), -0.06f, 0.06f))));
            return t;
        };

        auto* x_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, H, T, B);
        auto* c_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, H, 1, B);
        auto* mask_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, T, T, B);
        g_inits.push_back(make_init(x_in, rand_f32(rng, static_cast<size_t>(H * T * B), -0.4f, 0.4f)));
        g_inits.push_back(make_init(c_in, rand_f32(rng, static_cast<size_t>(H * B), -0.4f, 0.4f)));
        std::vector<float> mvals(static_cast<size_t>(T * T * B), 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < T; ++r) {
                for (int c = 0; c < T; ++c) {
                    if (c > r + 2) mvals[static_cast<size_t>((b * T + r) * T + c)] = -1e4f;
                }
            }
        }
        g_inits.push_back(make_init(mask_in, mvals));

        // Shared broadcast mask across both blocks (directly exercises non-exclusive mask ownership)
        ggml_tensor* mask_4d = ggml_reshape_4d(ctx_g, mask_in, T, T, 1, B);
        ggml_tensor* mask_rep = ggml_repeat(ctx_g, mask_4d, ggml_new_tensor_4d(ctx_g, GGML_TYPE_F32, T, T, n_head, B));
        ggml_tensor* mask_3d = ggml_reshape_3d(ctx_g, ggml_cont(ctx_g, mask_rep), T, T, n_head * B);

        auto causal_conv_nlc = [&](ggml_tensor* x, ggml_tensor* w, ggml_tensor* b) {
            ggml_tensor* ncl = ggml_cont(ctx_g, ggml_permute(ctx_g, x, 1, 0, 2, 3));
            ggml_tensor* padded = ggml_pad_ext(ctx_g, ncl, 2, 0, 0, 0, 0, 0, 0, 0);
            ggml_tensor* y = ggml_conv_1d(ctx_g, w, padded, 1, 0, 1);
            ggml_tensor* nlc = ggml_cont(ctx_g, ggml_permute(ctx_g, y, 1, 0, 2, 3));
            return ggml_add(ctx_g, nlc, b);
        };

        ggml_tensor* x = x_in;
        for (int l = 0; l < n_blk; ++l) {
            auto* ada_w = make_w2(H, 9 * H, 0.15f);
            auto* ada_b = make_w1(9 * H, -0.1f, 0.1f);
            auto* q_w = make_w2(H, H); auto* q_b = make_w1(H);
            auto* k_w = make_w2(H, H); auto* k_b = make_w1(H);
            auto* v_w = make_w2(H, H); auto* v_b = make_w1(H);
            auto* qn_w = make_w1(d_head, 0.8f, 1.2f);
            auto* kn_w = make_w1(d_head, 0.8f, 1.2f);
            auto* o_w = make_w2(H, H); auto* o_b = make_w1(H);
            auto* c1_w = make_c1(3, H, H); auto* c1_b = make_w1(H);
            auto* cln_w = make_w1(H, 0.8f, 1.2f); auto* cln_b = make_w1(H);
            auto* c2_w = make_c1(3, H, H); auto* c2_b = make_w1(H);
            auto* fc1_w = make_w2(H, FFN); auto* fc1_b = make_w1(FFN);
            auto* fc2_w = make_w2(FFN, H); auto* fc2_b = make_w1(H);

            ggml_tensor* cs = ggml_silu(ctx_g, c_in);
            ggml_tensor* ada = ggml_add(ctx_g, ggml_mul_mat(ctx_g, ada_w, cs), ada_b);
            auto slice_ada = [&](int idx) {
                return ggml_view_3d(ctx_g, ada, H, 1, B, ada->nb[1], ada->nb[2],
                                    static_cast<size_t>(idx) * static_cast<size_t>(H) * sizeof(float));
            };
            ggml_tensor* sh_msa = slice_ada(0); ggml_tensor* sc_msa = slice_ada(1); ggml_tensor* gt_msa = slice_ada(2);
            ggml_tensor* sh_mlp = slice_ada(3); ggml_tensor* sc_mlp = slice_ada(4); ggml_tensor* gt_mlp = slice_ada(5);
            ggml_tensor* sh_cnv = slice_ada(6); ggml_tensor* sc_cnv = slice_ada(7); ggml_tensor* gt_cnv = slice_ada(8);

            // Sub-block 1: AdaLN -> QKV + QK-RMSNorm -> Attn -> OutProj -> GatedRes
            ggml_tensor* xn = ggml_norm(ctx_g, x, eps);
            ggml_tensor* xm = ggml_add(ctx_g, ggml_add(ctx_g, xn, ggml_mul(ctx_g, xn, sc_msa)), sh_msa);
            ggml_tensor* q = ggml_add(ctx_g, ggml_mul_mat(ctx_g, q_w, xm), q_b);
            ggml_tensor* k = ggml_add(ctx_g, ggml_mul_mat(ctx_g, k_w, xm), k_b);
            ggml_tensor* v = ggml_add(ctx_g, ggml_mul_mat(ctx_g, v_w, xm), v_b);
            q = ggml_mul(ctx_g, ggml_rms_norm(ctx_g, ggml_reshape_4d(ctx_g, q, d_head, n_head, T, B), eps), qn_w);
            k = ggml_mul(ctx_g, ggml_rms_norm(ctx_g, ggml_reshape_4d(ctx_g, k, d_head, n_head, T, B), eps), kn_w);
            v = ggml_reshape_4d(ctx_g, v, d_head, n_head, T, B);
            ggml_tensor* qp = ggml_reshape_3d(ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, q, 0, 2, 1, 3)), d_head, T, n_head * B);
            ggml_tensor* kp = ggml_reshape_3d(ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, k, 0, 2, 1, 3)), d_head, T, n_head * B);
            ggml_tensor* vp = ggml_reshape_3d(ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, v, 1, 2, 0, 3)), T, d_head, n_head * B);
            ggml_tensor* kq = ggml_soft_max_ext(ctx_g, ggml_mul_mat(ctx_g, kp, qp), mask_3d, kq_scale, 0.0f);
            ggml_tensor* av = ggml_reshape_4d(ctx_g, ggml_mul_mat(ctx_g, vp, kq), d_head, T, n_head, B);
            av = ggml_reshape_3d(ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, av, 0, 2, 1, 3)), H, T, B);
            ggml_tensor* ao = ggml_add(ctx_g, ggml_mul_mat(ctx_g, o_w, av), o_b);
            x = ggml_add(ctx_g, x, ggml_mul(ctx_g, ao, gt_msa));

            // Sub-block 2: AdaLN -> CausalConv1D -> LN -> Decomposed Mish -> CausalConv1D -> GatedRes
            ggml_tensor* cn = ggml_norm(ctx_g, x, eps);
            ggml_tensor* cm = ggml_add(ctx_g, ggml_add(ctx_g, cn, ggml_mul(ctx_g, cn, sc_cnv)), sh_cnv);
            ggml_tensor* ch = causal_conv_nlc(cm, c1_w, c1_b);
            ch = ggml_add(ctx_g, ggml_mul(ctx_g, ggml_norm(ctx_g, ch, eps), cln_w), cln_b);
            ggml_tensor* mish_sp = ggml_log(ctx_g, ggml_add(ctx_g, ggml_exp(ctx_g, ch), ggml_exp(ctx_g, ggml_sub(ctx_g, ch, ch))));
            ch = ggml_mul(ctx_g, ch, ggml_tanh(ctx_g, mish_sp));
            ch = causal_conv_nlc(ch, c2_w, c2_b);
            x = ggml_add(ctx_g, x, ggml_mul(ctx_g, ch, gt_cnv));

            // Sub-block 3: AdaLN -> FC1 -> GELU_ERF -> FC2 -> GatedRes
            ggml_tensor* mn = ggml_norm(ctx_g, x, eps);
            ggml_tensor* mm = ggml_add(ctx_g, ggml_add(ctx_g, mn, ggml_mul(ctx_g, mn, sc_mlp)), sh_mlp);
            ggml_tensor* fh = ggml_gelu_erf(ctx_g, ggml_add(ctx_g, ggml_mul_mat(ctx_g, fc1_w, mm), fc1_b));
            ggml_tensor* fo = ggml_add(ctx_g, ggml_mul_mat(ctx_g, fc2_w, fh), fc2_b);
            x = ggml_add(ctx_g, x, ggml_mul(ctx_g, fo, gt_mlp));
        }

        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);
        auto out_v = exec_graph_on_backend(be, ctx_w, ctx_g, x, w_inits, g_inits);
        ggml_backend_free(be);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return out_v;
    };

    auto ref = run_once(false);
    auto got = run_once(true);
    float max_e = 0.0f;
    double cos = cosine_sim(ref, got, max_e);
    ASSERT_TRUE(cos >= 0.999);
    ASSERT_TRUE(max_e <= 0.05f);
}

// ----------------------------------------------------------------------------
// 6. Fused Norm + Linear + Unary + Linear + Residual Parity
// ----------------------------------------------------------------------------
TEST_CASE(fused_norm_mlp_res_silu_parity) {
    const int H = 64, FFN = 128, T = 24;
    const float eps = 1e-5f;

    auto run_once = [&](bool use_npu) -> std::vector<float> {
        XorShift rng;
        std::vector<uint8_t> wmeta(64 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(512 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});
        std::vector<TensorInit> w_inits, g_inits;

        auto* nw = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, H);
        auto* nb = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, H);
        auto* w1 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, H, FFN);
        auto* b1 = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, FFN);
        auto* w2 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, FFN, H);
        auto* b2 = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, H);
        w_inits.push_back(make_init(nw, rand_f32(rng, H, 0.8f, 1.2f)));
        w_inits.push_back(make_init(nb, rand_f32(rng, H, -0.2f, 0.2f)));
        w_inits.push_back(make_init(w1, rand_f32(rng, H * FFN, -0.25f, 0.25f)));
        w_inits.push_back(make_init(b1, rand_f32(rng, FFN, -0.2f, 0.2f)));
        w_inits.push_back(make_init(w2, rand_f32(rng, FFN * H, -0.25f, 0.25f)));
        w_inits.push_back(make_init(b2, rand_f32(rng, H, -0.2f, 0.2f)));

        auto* x = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, H, T);
        g_inits.push_back(make_init(x, rand_f32(rng, H * T, -0.5f, 0.5f)));

        ggml_tensor* h = ggml_add(ctx_g, ggml_mul(ctx_g, ggml_norm(ctx_g, x, eps), nw), nb);
        h = ggml_silu(ctx_g, ggml_add(ctx_g, ggml_mul_mat(ctx_g, w1, h), b1));
        h = ggml_add(ctx_g, ggml_mul_mat(ctx_g, w2, h), b2);
        ggml_tensor* out = ggml_add(ctx_g, h, x);

        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);
        auto out_v = exec_graph_on_backend(be, ctx_w, ctx_g, out, w_inits, g_inits);
        ggml_backend_free(be);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return out_v;
    };

    auto ref = run_once(false);
    auto got = run_once(true);
    float max_e = 0.0f;
    double cos = cosine_sim(ref, got, max_e);
    ASSERT_TRUE(cos >= 0.9995);
    ASSERT_TRUE(max_e <= 0.03f);
}

// ----------------------------------------------------------------------------
// 7. Vision F16 Weight Pack Cache Persistence + Invalidation on Weight Mutation
// ----------------------------------------------------------------------------
TEST_CASE(vision_f16_pack_cache_persistence_and_invalidation) {
    const int H = 64, FFN = 128, T = 16;
    XorShift rng;
    auto w1_a = to_f16(rand_f32(rng, H * FFN, -0.3f, 0.3f));
    auto w1_b = to_f16(rand_f32(rng, H * FFN, -0.3f, 0.3f));
    auto b1_v = rand_f32(rng, FFN, -0.1f, 0.1f);
    auto w2_v = to_f16(rand_f32(rng, FFN * H, -0.3f, 0.3f));
    auto b2_v = rand_f32(rng, H, -0.1f, 0.1f);
    auto x_v = rand_f32(rng, H * T, -0.5f, 0.5f);

    auto run_cpu = [&](const std::vector<ggml_fp16_t>& w1_cur) {
        std::vector<uint8_t> wmeta(32 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});
        auto* w1 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, H, FFN);
        auto* b1 = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, FFN);
        auto* w2 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, FFN, H);
        auto* b2 = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, H);
        auto* x = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, H, T);
        ggml_tensor* h = ggml_gelu(ctx_g, ggml_add(ctx_g, ggml_mul_mat(ctx_g, w1, x), b1));
        ggml_tensor* out = ggml_add(ctx_g, ggml_mul_mat(ctx_g, w2, h), b2);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu, 1);
        auto res = exec_graph_on_backend(
            cpu, ctx_w, ctx_g, out,
            {make_init(w1, w1_cur), make_init(b1, b1_v), make_init(w2, w2_v), make_init(b2, b2_v)},
            {make_init(x, x_v)});
        ggml_backend_free(cpu);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return res;
    };

    auto ref_a = run_cpu(w1_a);
    auto ref_b = run_cpu(w1_b);

    std::vector<uint8_t> wmeta(32 * ggml_tensor_overhead());
    std::vector<uint8_t> gmeta(128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false));
    ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
    ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});
    auto* w1 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, H, FFN);
    auto* b1 = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, FFN);
    auto* w2 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, FFN, H);
    auto* b2 = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, H);
    auto* x = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, H, T);
    ggml_tensor* h = ggml_gelu(ctx_g, ggml_add(ctx_g, ggml_mul_mat(ctx_g, w1, x), b1));
    ggml_tensor* out = ggml_add(ctx_g, ggml_mul_mat(ctx_g, w2, h), b2);

    ggml_backend_t npu = ggml_backend_dev_init(load_cv84x6_dev(), nullptr);
    ASSERT_TRUE(npu != nullptr);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx_w, npu);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(w1, w1_a.data(), 0, w1_a.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(b1, b1_v.data(), 0, b1_v.size() * sizeof(float));
    ggml_backend_tensor_set(w2, w2_v.data(), 0, w2_v.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(b2, b2_v.data(), 0, b2_v.size() * sizeof(float));

    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(ctx_g, npu);
    ggml_backend_tensor_set(x, x_v.data(), 0, x_v.size() * sizeof(float));
    ggml_cgraph* gf = ggml_new_graph_custom(ctx_g, 128, false);
    ggml_build_forward_expand(gf, out);

    // Run 1 (cold pack) and Run 2 (cached hit) must be bit-identical and match CPU ref_a
    ASSERT_EQ(ggml_backend_graph_compute(npu, gf), GGML_STATUS_SUCCESS);
    std::vector<float> got_a1(H * T), got_a2(H * T), got_b(H * T);
    ggml_backend_tensor_get(out, got_a1.data(), 0, got_a1.size() * sizeof(float));
    ASSERT_EQ(ggml_backend_graph_compute(npu, gf), GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(out, got_a2.data(), 0, got_a2.size() * sizeof(float));
    ASSERT_TRUE(got_a1 == got_a2);

    float max_e = 0.0f;
    ASSERT_TRUE(cosine_sim(ref_a, got_a1, max_e) >= 0.999);

    // Mutating F16 weight must invalidate cached BF16 slab and match CPU ref_b
    ggml_backend_tensor_set(w1, w1_b.data(), 0, w1_b.size() * sizeof(ggml_fp16_t));
    ASSERT_EQ(ggml_backend_graph_compute(npu, gf), GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(out, got_b.data(), 0, got_b.size() * sizeof(float));
    ASSERT_TRUE(cosine_sim(ref_b, got_b, max_e) >= 0.999);

    ggml_backend_buffer_free(gbuf);
    ggml_backend_buffer_free(wbuf);
    ggml_backend_free(npu);
    ggml_free(ctx_g);
    ggml_free(ctx_w);
}

// ----------------------------------------------------------------------------
// 8. Generative F16 Dense LLM Matching + Dual-Output (Logits & Norm Output Flag)
// ----------------------------------------------------------------------------
TEST_CASE(dense_f16_generative_llm_graph_match_and_output_flag) {
    const int hidden = 128, ffn = 256, n_heads = 2, n_kv_heads = 2, head_dim = 64, vocab = 128, n_kv = 16, M = 4;
    std::vector<uint8_t> mem(512 * ggml_tensor_overhead() + ggml_graph_overhead_custom(512, false));
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 512, false);

    auto* tok_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hidden, vocab);
    auto* inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
    auto* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
    auto* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
    auto* kq_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, M, 1, 1);
    auto* k_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv_heads * head_dim, n_kv);
    auto* v_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv_heads * head_dim, n_kv);

    ggml_tensor* inpL = ggml_get_rows(ctx, tok_emb, inp_tok);
    auto* ln1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
    auto* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hidden, n_heads * head_dim);
    auto* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hidden, n_kv_heads * head_dim);
    auto* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hidden, n_kv_heads * head_dim);
    auto* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_heads * head_dim, hidden);
    auto* ln2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
    auto* wg = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hidden, ffn);
    auto* wu = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hidden, ffn);
    auto* wd = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ffn, hidden);

    ggml_tensor* cur = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f), ln1);
    ggml_tensor* q = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, cur), head_dim, n_heads, M),
                                   inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor* k = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, cur), head_dim, n_kv_heads, M),
                                   inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor* v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wv, cur), head_dim, n_kv_heads, M);
    ggml_tensor* k_flat = ggml_reshape_2d(ctx, k, n_kv_heads * head_dim, M);
    ggml_tensor* v_flat = ggml_reshape_2d(ctx, v, n_kv_heads * head_dim, M);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, k_flat, k_idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, v_flat, k_idxs));

    ggml_tensor* k_v = ggml_view_4d(ctx, k_cache, head_dim, n_kv_heads, n_kv, 1,
                                    sizeof(uint16_t) * head_dim, k_cache->nb[1], k_cache->nb[2], 0);
    ggml_tensor* v_v = ggml_view_4d(ctx, v_cache, head_dim, n_kv_heads, n_kv, 1,
                                    sizeof(uint16_t) * head_dim, v_cache->nb[1], v_cache->nb[2], 0);
    ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3),
                                          ggml_permute(ctx, k_v, 0, 2, 1, 3),
                                          ggml_permute(ctx, v_v, 0, 2, 1, 3),
                                          kq_mask, 1.0f / std::sqrt(float(head_dim)), 0.0f, 0.0f);
    ggml_tensor* ffn_inp = ggml_add(ctx, ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, n_heads * head_dim, M)), inpL);
    ggml_tensor* fn = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, 1e-6f), ln2);
    ggml_tensor* ffn_out = ggml_mul_mat(ctx, wd, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, fn), ggml_mul_mat(ctx, wu, fn)));
    inpL = ggml_add(ctx, ffn_out, ffn_inp);

    ggml_tensor* out_norm = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden));
    ggml_set_output(out_norm);
    ggml_tensor* logits = ggml_mul_mat(ctx, tok_emb, out_norm);
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);

    MatchedLlmGraph matched;
    ASSERT_TRUE(match_transformer_llm_graph(gf, matched));
    ASSERT_EQ(matched.layers.size(), 1u);
    ASSERT_TRUE(matched.has_output_norm && matched.has_lm_head);
    ASSERT_EQ(matched.lm_head_w, tok_emb);
    ASSERT_EQ(matched.h_nextn_tensor, out_norm);
    ASSERT_TRUE((matched.h_nextn_tensor->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);
    ggml_free(ctx);
}

// ----------------------------------------------------------------------------
// 9. Transformer-XL / Conformer RelPosSelfAttn (Q/K/V/P_rel + pos_bias_u/v + rel_shift + valid mask)
// ----------------------------------------------------------------------------
TEST_CASE(relpos_self_attn_with_valid_mask_parity) {
    const int S = 20, H_q = 4, D = 32, H = H_q * D, Tp = 2 * S - 1;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(D));

    auto run_once = [&](bool use_npu) -> std::vector<float> {
        XorShift rng;
        std::vector<uint8_t> wmeta(64 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(512 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});
        std::vector<TensorInit> w_inits, g_inits;

        auto* pb_u = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, D, H_q);
        auto* pb_v = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, D, H_q);
        w_inits.push_back(make_init(pb_u, rand_f32(rng, H, -0.2f, 0.2f)));
        w_inits.push_back(make_init(pb_v, rand_f32(rng, H, -0.2f, 0.2f)));

        auto* q_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, H, S, 1);
        auto* k_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, H, S, 1);
        auto* v_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, H, S, 1);
        auto* p_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, H, Tp, 1);
        auto* mask_in = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, S, 1);
        g_inits.push_back(make_init(q_in, rand_f32(rng, H * S, -0.4f, 0.4f)));
        g_inits.push_back(make_init(k_in, rand_f32(rng, H * S, -0.4f, 0.4f)));
        g_inits.push_back(make_init(v_in, rand_f32(rng, H * S, -0.4f, 0.4f)));
        g_inits.push_back(make_init(p_in, rand_f32(rng, H * Tp, -0.4f, 0.4f)));
        std::vector<float> mv(S, 1.0f);
        mv[S - 1] = 0.0f;
        mv[S - 2] = 0.0f;
        g_inits.push_back(make_init(mask_in, mv));

        auto flat_qk = [&](ggml_tensor* h4, int T) {
            return ggml_reshape_3d(ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, h4, 0, 2, 1, 3)), D, T, H_q);
        };
        ggml_tensor* qh = ggml_reshape_4d(ctx_g, q_in, D, H_q, S, 1);
        ggml_tensor* kh = ggml_reshape_4d(ctx_g, k_in, D, H_q, S, 1);
        ggml_tensor* vh = ggml_reshape_4d(ctx_g, v_in, D, H_q, S, 1);
        ggml_tensor* ph = ggml_reshape_4d(ctx_g, p_in, D, H_q, Tp, 1);

        ggml_tensor* u_rep = ggml_repeat_4d(ctx_g, ggml_reshape_4d(ctx_g, pb_u, D, H_q, 1, 1), D, H_q, S, 1);
        ggml_tensor* v_rep = ggml_repeat_4d(ctx_g, ggml_reshape_4d(ctx_g, pb_v, D, H_q, 1, 1), D, H_q, S, 1);
        ggml_tensor* ac = ggml_mul_mat(ctx_g, flat_qk(kh, S), flat_qk(ggml_add(ctx_g, qh, u_rep), S));
        ggml_tensor* bd_raw = ggml_mul_mat(ctx_g, flat_qk(ph, Tp), flat_qk(ggml_add(ctx_g, qh, v_rep), S));

        // Exact Transformer-XL rel_shift graph
        ggml_tensor* zpad = ggml_repeat_4d(ctx_g, ggml_arange(ctx_g, 0.0f, 1.0f, 1.0f), 1, S, H_q, 1);
        ggml_tensor* xpad = ggml_cont(ctx_g, ggml_concat(ctx_g, zpad, ggml_reshape_4d(ctx_g, bd_raw, Tp, S, H_q, 1), 0));
        ggml_tensor* xv = ggml_reshape_4d(ctx_g, xpad, S, Tp + 1, H_q, 1);
        ggml_tensor* xs = ggml_cont(ctx_g, ggml_view_4d(ctx_g, xv, S, Tp, H_q, 1, xv->nb[1], xv->nb[2], xv->nb[3], xv->nb[1]));
        ggml_tensor* xa = ggml_reshape_4d(ctx_g, xs, Tp, S, H_q, 1);
        ggml_tensor* bd_s = ggml_cont(ctx_g, ggml_view_4d(ctx_g, xa, S, S, H_q, 1, xa->nb[1], xa->nb[2], xa->nb[3], 0));
        ggml_tensor* bd = ggml_reshape_3d(ctx_g, bd_s, S, S, H_q);

        ggml_tensor* scores = ggml_reshape_3d(
            ctx_g, ggml_cont(ctx_g, ggml_reshape_4d(ctx_g, ggml_scale(ctx_g, ggml_add(ctx_g, ac, bd), kq_scale), S, S, H_q, 1)),
            S, S, H_q);
        ggml_tensor* m_tqb = ggml_repeat(ctx_g, ggml_reshape_3d(ctx_g, mask_in, S, 1, 1), ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, S, S, 1));
        ggml_tensor* valid_bh = ggml_reshape_3d(
            ctx_g, ggml_cont(ctx_g, ggml_repeat(ctx_g, ggml_reshape_4d(ctx_g, m_tqb, S, S, 1, 1),
                                                ggml_new_tensor_4d(ctx_g, GGML_TYPE_F32, S, S, H_q, 1))),
            S, S, H_q);
        ggml_tensor* neg_v = ggml_neg(ctx_g, valid_bh);
        ggml_tensor* one_r = ggml_repeat(ctx_g, ggml_arange(ctx_g, 1.0f, 2.0f, 1.0f), neg_v);
        ggml_tensor* sm = ggml_soft_max(ctx_g, ggml_add(ctx_g, scores, ggml_scale(ctx_g, ggml_add(ctx_g, neg_v, one_r), -1e9f)));
        ggml_tensor* probs = ggml_mul(ctx_g, sm, valid_bh);

        ggml_tensor* vf = ggml_reshape_3d(ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, flat_qk(vh, S), 1, 0, 2, 3)), S, D, H_q);
        ggml_tensor* c = ggml_mul_mat(ctx_g, vf, probs);
        ggml_tensor* out = ggml_reshape_3d(
            ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, ggml_reshape_4d(ctx_g, c, D, S, H_q, 1), 0, 2, 1, 3)),
            H, S, 1);

        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);
        auto out_v = exec_graph_on_backend(be, ctx_w, ctx_g, out, w_inits, g_inits);
        ggml_backend_free(be);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return out_v;
    };

    auto ref = run_once(false);
    auto got = run_once(true);
    float max_e = 0.0f;
    double cos = cosine_sim(ref, got, max_e);
    ASSERT_TRUE(cos >= 0.9995);
    ASSERT_TRUE(max_e <= 0.03f);
}

TEST_CASE(relpos_self_attn_asymmetric_streaming_parity) {
    // Streaming Conformer RelPosSelfAttn with asymmetric Q_len != KV_len (KV = cache + chunk).
    constexpr int D = 64, H_q = 4, H = D * H_q;
    constexpr int S_q = 12, S_kv = 20, Tp = 2 * S_kv - 1;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(D));

    auto run_once = [&](bool use_npu) -> std::vector<float> {
        XorShift rng;
        std::vector<uint8_t> wmeta(64 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(512 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});
        std::vector<TensorInit> w_inits, g_inits;

        auto* pb_u = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, D, H_q);
        auto* pb_v = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, D, H_q);
        w_inits.push_back(make_init(pb_u, rand_f32(rng, H, -0.2f, 0.2f)));
        w_inits.push_back(make_init(pb_v, rand_f32(rng, H, -0.2f, 0.2f)));

        auto* q_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, H, S_q, 1);
        auto* k_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, H, S_kv, 1);
        auto* v_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, H, S_kv, 1);
        auto* p_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, H, Tp, 1);
        g_inits.push_back(make_init(q_in, rand_f32(rng, H * S_q, -0.4f, 0.4f)));
        g_inits.push_back(make_init(k_in, rand_f32(rng, H * S_kv, -0.4f, 0.4f)));
        g_inits.push_back(make_init(v_in, rand_f32(rng, H * S_kv, -0.4f, 0.4f)));
        g_inits.push_back(make_init(p_in, rand_f32(rng, H * Tp, -0.4f, 0.4f)));

        auto flat_qk = [&](ggml_tensor* h4, int T) {
            return ggml_reshape_3d(ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, h4, 0, 2, 1, 3)), D, T, H_q);
        };
        ggml_tensor* qh = ggml_reshape_4d(ctx_g, q_in, D, H_q, S_q, 1);
        ggml_tensor* kh = ggml_reshape_4d(ctx_g, k_in, D, H_q, S_kv, 1);
        ggml_tensor* vh = ggml_reshape_4d(ctx_g, v_in, D, H_q, S_kv, 1);
        ggml_tensor* ph = ggml_reshape_4d(ctx_g, p_in, D, H_q, Tp, 1);

        ggml_tensor* u_rep = ggml_repeat_4d(ctx_g, ggml_reshape_4d(ctx_g, pb_u, D, H_q, 1, 1), D, H_q, S_q, 1);
        ggml_tensor* v_rep = ggml_repeat_4d(ctx_g, ggml_reshape_4d(ctx_g, pb_v, D, H_q, 1, 1), D, H_q, S_q, 1);
        ggml_tensor* ac = ggml_mul_mat(ctx_g, flat_qk(kh, S_kv), flat_qk(ggml_add(ctx_g, qh, u_rep), S_q));
        ggml_tensor* bd_raw = ggml_mul_mat(ctx_g, flat_qk(ph, Tp), flat_qk(ggml_add(ctx_g, qh, v_rep), S_q));

        // Asymmetric Transformer-XL rel_shift for [Tp, S_q, H_q, 1] -> [S_kv, S_q, H_q]
        ggml_tensor* zpad = ggml_repeat_4d(ctx_g, ggml_arange(ctx_g, 0.0f, 1.0f, 1.0f), 1, S_q, H_q, 1);
        ggml_tensor* xpad = ggml_cont(ctx_g, ggml_concat(ctx_g, zpad, ggml_reshape_4d(ctx_g, bd_raw, Tp, S_q, H_q, 1), 0));
        ggml_tensor* xv = ggml_reshape_4d(ctx_g, xpad, S_q, Tp + 1, H_q, 1);
        ggml_tensor* xs = ggml_cont(ctx_g, ggml_view_4d(ctx_g, xv, S_q, Tp, H_q, 1, xv->nb[1], xv->nb[2], xv->nb[3], xv->nb[1]));
        ggml_tensor* xa = ggml_reshape_4d(ctx_g, xs, Tp, S_q, H_q, 1);
        ggml_tensor* bd_s = ggml_cont(ctx_g, ggml_view_4d(ctx_g, xa, S_kv, S_q, H_q, 1, xa->nb[1], xa->nb[2], xa->nb[3], 0));
        ggml_tensor* bd = ggml_reshape_3d(ctx_g, bd_s, S_kv, S_q, H_q);

        ggml_tensor* scores = ggml_scale(ctx_g, ggml_add(ctx_g, ac, bd), kq_scale);
        ggml_tensor* probs = ggml_soft_max(ctx_g, scores);
        ggml_tensor* vf = ggml_reshape_3d(ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, flat_qk(vh, S_kv), 1, 0, 2, 3)), S_kv, D, H_q);
        ggml_tensor* c = ggml_mul_mat(ctx_g, vf, probs);
        ggml_tensor* out = ggml_reshape_3d(
            ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, ggml_reshape_4d(ctx_g, c, D, S_q, H_q, 1), 0, 2, 1, 3)),
            H, S_q, 1);

        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);
        auto out_v = exec_graph_on_backend(be, ctx_w, ctx_g, out, w_inits, g_inits);
        ggml_backend_free(be);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return out_v;
    };

    auto ref = run_once(false);
    auto got = run_once(true);
    float max_e = 0.0f;
    double cos = cosine_sim(ref, got, max_e);
    ASSERT_TRUE(cos >= 0.999);
    ASSERT_TRUE(max_e <= 0.03f);
}

TEST_CASE(streaming_f16_kv_cache_append_joint_attention_parity) {
    // Streaming audio encoder F16 KV-cache append + 3D non-leaf F16 MUL_MAT attention across 2 iters.
    constexpr int D = 64, H_q = 4, H = D * H_q;
    constexpr int S_new = 8, MAX_T = 32;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(D));

    auto run_two_iters = [&](bool use_npu) -> std::pair<std::vector<float>, std::vector<float>> {
        XorShift rng;
        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);

        // Persistent F16 KV cache buffer
        std::vector<uint8_t> kv_meta(16 * ggml_tensor_overhead());
        ggml_context* ctx_kv = ggml_init({kv_meta.size(), kv_meta.data(), true});
        auto* k_cache = ggml_new_tensor_3d(ctx_kv, GGML_TYPE_F16, D, MAX_T, H_q);
        auto* v_cache = ggml_new_tensor_3d(ctx_kv, GGML_TYPE_F16, D, MAX_T, H_q);
        ggml_backend_buffer_t kv_buf = ggml_backend_alloc_ctx_tensors(ctx_kv, be);
        ASSERT_TRUE(kv_buf != nullptr);
        ggml_backend_buffer_clear(kv_buf, 0);

        auto run_iter = [&](int iter) -> std::vector<float> {
            const int past = iter * S_new;
            const int total = past + S_new;
            std::vector<uint8_t> gmeta(256 * ggml_tensor_overhead() + ggml_graph_overhead_custom(2048, false));
            ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});

            auto* q_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, D, S_new, H_q);
            auto* k_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, D, S_new, H_q);
            auto* v_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, D, S_new, H_q);

            auto* k_dst = ggml_view_3d(ctx_g, k_cache, D, S_new, H_q,
                                       k_cache->nb[1], k_cache->nb[2], past * k_cache->nb[1]);
            auto* v_dst = ggml_view_3d(ctx_g, v_cache, D, S_new, H_q,
                                       v_cache->nb[1], v_cache->nb[2], past * v_cache->nb[1]);
            auto* k_cpy = ggml_cpy(ctx_g, k_in, k_dst);
            auto* v_cpy = ggml_cpy(ctx_g, v_in, v_dst);

            auto* k_view = ggml_view_3d(ctx_g, k_cache, D, total, H_q, k_cache->nb[1], k_cache->nb[2], 0);
            auto* v_view = ggml_view_3d(ctx_g, v_cache, D, total, H_q, v_cache->nb[1], v_cache->nb[2], 0);

            auto* kq = ggml_mul_mat(ctx_g, k_view, q_in);
            auto* probs = ggml_soft_max_ext(ctx_g, kq, nullptr, kq_scale, 0.0f);
            auto* v_t = ggml_cont(ctx_g, ggml_transpose(ctx_g, v_view));
            auto* ctx_att = ggml_mul_mat(ctx_g, v_t, probs);
            auto* out = ggml_reshape_2d(ctx_g, ggml_cont(ctx_g, ggml_permute(ctx_g, ctx_att, 0, 2, 1, 3)), H, S_new);

            ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(ctx_g, be);
            ASSERT_TRUE(gbuf != nullptr);
            auto qv = rand_f32(rng, H * S_new, -0.5f, 0.5f);
            auto kv = rand_f32(rng, H * S_new, -0.5f, 0.5f);
            auto vv = rand_f32(rng, H * S_new, -0.5f, 0.5f);
            ggml_backend_tensor_set(q_in, qv.data(), 0, qv.size() * sizeof(float));
            ggml_backend_tensor_set(k_in, kv.data(), 0, kv.size() * sizeof(float));
            ggml_backend_tensor_set(v_in, vv.data(), 0, vv.size() * sizeof(float));

            ggml_cgraph* gf = ggml_new_graph(ctx_g);
            ggml_build_forward_expand(gf, k_cpy);
            ggml_build_forward_expand(gf, v_cpy);
            ggml_build_forward_expand(gf, out);
            ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);

            std::vector<float> res(static_cast<size_t>(ggml_nelements(out)));
            ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
            ggml_backend_buffer_free(gbuf);
            ggml_free(ctx_g);
            return res;
        };

        auto o0 = run_iter(0);
        auto o1 = run_iter(1);
        ggml_backend_buffer_free(kv_buf);
        ggml_free(ctx_kv);
        ggml_backend_free(be);
        return {o0, o1};
    };

    auto [ref0, ref1] = run_two_iters(false);
    auto [got0, got1] = run_two_iters(true);
    float me0 = 0.0f, me1 = 0.0f;
    double c0 = cosine_sim(ref0, got0, me0);
    double c1 = cosine_sim(ref1, got1, me1);
    ASSERT_TRUE(c0 >= 0.999);
    ASSERT_TRUE(c1 >= 0.999);
    ASSERT_TRUE(me0 <= 0.03f);
    ASSERT_TRUE(me1 <= 0.03f);
}

TEST_CASE(causal_zero_pad_concat_snake_conv1d_upsample_repeat_parity) {
    // Exercises pure-topological causal zero-pad CONCAT folding into AudioConv1D (including
    // strided time_suffix VIEW), Snake1D -> AudioConv1D fusion, 1D nearest-neighbor REPEAT
    // upsampling, and non-multiple-of-16 contiguous UNARY GELU flattening.
    constexpr int T = 25, C = 32, RATE = 2;

    auto run_once = [&](bool use_npu) -> std::vector<float> {
        XorShift rng;
        std::vector<uint8_t> wmeta(128 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(2048 * ggml_tensor_overhead() + ggml_graph_overhead_custom(2048, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});

        std::vector<TensorInit> w_inits;
        auto add_f32_3d = [&](int64_t ne0, int64_t ne1, int64_t ne2) {
            ggml_tensor* t = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, ne0, ne1, ne2);
            w_inits.push_back(make_init(t, rand_f32(rng, static_cast<size_t>(ne0 * ne1 * ne2), -0.12f, 0.12f)));
            return t;
        };
        auto add_f32_1d = [&](int64_t ne0, float lo, float hi) {
            ggml_tensor* t = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, ne0);
            w_inits.push_back(make_init(t, rand_f32(rng, static_cast<size_t>(ne0), lo, hi)));
            return t;
        };

        ggml_tensor* w1 = add_f32_3d(3, C, C); ggml_tensor* b1 = add_f32_1d(C, -0.05f, 0.05f);
        ggml_tensor* w2 = add_f32_3d(3, C, C); ggml_tensor* b2 = add_f32_1d(C, -0.05f, 0.05f);
        ggml_tensor* alpha = add_f32_1d(C, 0.5f, 1.4f);

        ggml_tensor* x_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, T, C, 1);
        std::vector<TensorInit> g_inits = { make_init(x_in, rand_f32(rng, static_cast<size_t>(T * C), -0.8f, 0.8f)) };

        auto time_zeros = [&](ggml_tensor* t, int64_t frames) {
            ggml_tensor* one = ggml_cont(ctx_g, ggml_view_3d(ctx_g, t, 1, t->ne[1], t->ne[2], t->nb[1], t->nb[2], 0));
            ggml_tensor* zero = ggml_scale(ctx_g, one, 0.0f);
            ggml_tensor* shape = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, frames, t->ne[1], t->ne[2]);
            return ggml_repeat(ctx_g, zero, shape);
        };
        auto conv_pad_concat = [&](ggml_tensor* t, ggml_tensor* w, ggml_tensor* b, int64_t pl, int64_t pr) {
            if (pl > 0) t = ggml_concat(ctx_g, time_zeros(t, pl), t, 0);
            if (pr > 0) t = ggml_concat(ctx_g, t, time_zeros(t, pr), 0);
            if (!ggml_is_contiguous(t)) t = ggml_cont(ctx_g, t);
            ggml_tensor* col = ggml_im2col(ctx_g, w, t, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
            ggml_tensor* col2 = ggml_reshape_2d(ctx_g, col, col->ne[0], col->ne[1]);
            ggml_tensor* w2d = ggml_reshape_2d(ctx_g, w, w->ne[0] * w->ne[1], w->ne[2]);
            ggml_tensor* mm = ggml_mul_mat(ctx_g, col2, w2d);
            ggml_tensor* y = ggml_reshape_3d(ctx_g, mm, mm->ne[0], w->ne[2], 1);
            return ggml_add(ctx_g, y, ggml_reshape_3d(ctx_g, b, 1, b->ne[0], 1));
        };

        // 1D nearest-neighbor upsample via REPEAT([1, T, C, 1] -> [RATE, T, C, 1]) -> [50, 32, 1]
        ggml_tensor* single = ggml_reshape_4d(ctx_g, x_in, 1, T, C, 1);
        ggml_tensor* rep_shape = ggml_new_tensor_4d(ctx_g, GGML_TYPE_F32, RATE, T, C, 1);
        ggml_tensor* up = ggml_reshape_3d(ctx_g, ggml_repeat(ctx_g, single, rep_shape), RATE * T, C, 1);
        // Non-multiple-of-16 row width (ne[0] = 50, total = 1600 % 16 == 0) contiguous GELU
        ggml_tensor* g = ggml_gelu(ctx_g, up);
        // Strided time_suffix view -> Snake1D -> zero-pad CONCAT AudioConv1D (fused Snake1D + AudioConv1D)
        ggml_tensor* suf = ggml_view_3d(ctx_g, g, RATE * T - 2, C, 1, g->nb[1], g->nb[2], 2 * g->nb[0]);
        ggml_tensor* a_rep = ggml_repeat(ctx_g, ggml_reshape_3d(ctx_g, alpha, 1, C, 1), suf);
        ggml_tensor* s = ggml_sin(ctx_g, ggml_mul(ctx_g, suf, a_rep));
        ggml_tensor* sn = ggml_add(ctx_g, suf, ggml_div(ctx_g, ggml_mul(ctx_g, s, s), ggml_scale_bias(ctx_g, a_rep, 1.0f, 1e-9f)));
        ggml_tensor* c1 = conv_pad_concat(sn, w1, b1, 2, 0);
        // Strided time_suffix directly into zero-pad CONCAT AudioConv1D (left + right pad)
        ggml_tensor* suf2 = ggml_view_3d(ctx_g, c1, c1->ne[0] - 4, C, 1, c1->nb[1], c1->nb[2], 4 * c1->nb[0]);
        ggml_tensor* out = conv_pad_concat(suf2, w2, b2, 1, 1);

        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);
        auto out_v = exec_graph_on_backend(be, ctx_w, ctx_g, out, w_inits, g_inits);
        ggml_backend_free(be);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return out_v;
    };

    auto ref = run_once(false);
    auto got = run_once(true);
    float max_e = 0.0f;
    double cos = cosine_sim(ref, got, max_e);
    ASSERT_TRUE(cos >= 0.999);
    ASSERT_TRUE(max_e <= 0.05f);
}

TEST_CASE(pad_reflect_1d_avg_pool_1d_transpose_cpy_ext_unary_parity) {
    // Pure-topological parity test covering:
    //   1) GGML_OP_PAD_REFLECT_1D (asymmetric & symmetric mirror pad)
    //   2) GGML_OP_TRANSPOSE -> CONT and GGML_OP_PERMUTE(1,0,2,3) -> CPY
    //   3) GGML_OP_POOL_1D (GGML_OP_POOL_AVG, k=5, s=5, p=0)
    //   4) Extended unary ops (RELU, CLAMP, EXP, ABS, NEG)
    //   5) Broadcast GGML_OP_REPEAT via 4D strided copy (src_hstride=0)
    constexpr int T = 50, C = 32;

    auto run_once = [&](bool use_npu) -> std::vector<float> {
        XorShift rng;
        std::vector<uint8_t> wmeta(64 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(1024 * ggml_tensor_overhead() + ggml_graph_overhead_custom(1024, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});

        // Static linear weight so the graph is classified as a 2D/audio graph
        ggml_tensor* w_lin = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, C, C);
        std::vector<TensorInit> w_inits = {
            make_init(w_lin, rand_f32(rng, static_cast<size_t>(C * C), -0.15f, 0.15f))
        };

        ggml_tensor* x_in = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, T, C);
        ggml_tensor* b_in = ggml_new_tensor_4d(ctx_g, GGML_TYPE_F32, 10, 1, C, 1);
        std::vector<TensorInit> g_inits = {
            make_init(x_in, rand_f32(rng, static_cast<size_t>(T * C), -1.0f, 1.0f)),
            make_init(b_in, rand_f32(rng, static_cast<size_t>(10 * C), -0.3f, 0.3f))
        };

        // 1. PAD_REFLECT_1D [50, 32] -> [66, 32] -> slice back to [50, 32]
        ggml_tensor* pr = ggml_pad_reflect_1d(ctx_g, x_in, 8, 8);
        ggml_tensor* pr_sl = ggml_cont(ctx_g, ggml_view_2d(ctx_g, pr, T, C, pr->nb[1], 8 * sizeof(float)));
        // 2. TRANSPOSE -> CONT ([32, 50]) -> Linear -> RELU -> CLAMP -> EXP -> ABS -> NEG
        ggml_tensor* tr = ggml_cont(ctx_g, ggml_transpose(ctx_g, pr_sl));
        ggml_tensor* h = ggml_mul_mat(ctx_g, w_lin, tr);
        h = ggml_relu(ctx_g, h);
        h = ggml_clamp(ctx_g, h, 0.0f, 0.8f);
        h = ggml_exp(ctx_g, h);
        h = ggml_abs(ctx_g, ggml_neg(ctx_g, h));
        // 3. PERMUTE(1,0,2,3) -> CPY -> POOL_1D(AVG, k=5, s=5) -> PERMUTE(1,0,2,3) -> CPY ([32, 10])
        ggml_tensor* p1 = ggml_cpy(ctx_g, ggml_permute(ctx_g, h, 1, 0, 2, 3),
                                   ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, h->ne[1], h->ne[0]));
        ggml_tensor* pl = ggml_pool_1d(ctx_g, p1, GGML_OP_POOL_AVG, 5, 5, 0);
        ggml_tensor* p2 = ggml_cpy(ctx_g, ggml_permute(ctx_g, pl, 1, 0, 2, 3),
                                   ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, pl->ne[1], pl->ne[0]));
        // 4. Broadcast REPEAT_4D ([10, 1, 32, 1] -> [10, 16, 32, 1]) + combine with pooled output
        ggml_tensor* rep = ggml_repeat_4d(ctx_g, b_in, 10, 16, C, 1);
        ggml_tensor* rep_sl = ggml_cont(ctx_g, ggml_view_2d(ctx_g, rep, 10, C, rep->nb[2], 0));
        ggml_tensor* rep_t = ggml_cont(ctx_g, ggml_transpose(ctx_g, rep_sl));
        ggml_tensor* out = ggml_add(ctx_g, p2, rep_t);

        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);
        auto out_v = exec_graph_on_backend(be, ctx_w, ctx_g, out, w_inits, g_inits);
        ggml_backend_free(be);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return out_v;
    };

    auto ref = run_once(false);
    auto got = run_once(true);
    float max_e = 0.0f;
    double cos = cosine_sim(ref, got, max_e);
    ASSERT_TRUE(cos >= 0.999);
    ASSERT_TRUE(max_e <= 0.05f);
}

TEST_CASE(audio_conv1d_fused_residual_and_post_act_parity) {
    // Pure-topological parity test covering fused [Snake1D ->] AudioConv1D [-> ResidualAdd(strided) | ELU | LeakyRelu].
    constexpr int T = 40, C = 32;

    auto run_once = [&](bool use_npu) -> std::vector<float> {
        XorShift rng;
        std::vector<uint8_t> wmeta(128 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(2048 * ggml_tensor_overhead() + ggml_graph_overhead_custom(2048, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});

        std::vector<TensorInit> w_inits;
        auto add_w = [&](int64_t k, int64_t ic, int64_t oc) {
            ggml_tensor* t = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, k, ic, oc);
            w_inits.push_back(make_init(t, rand_f32(rng, static_cast<size_t>(k * ic * oc), -0.12f, 0.12f)));
            return t;
        };
        auto add_1d = [&](int64_t n, float lo, float hi) {
            ggml_tensor* t = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, n);
            w_inits.push_back(make_init(t, rand_f32(rng, static_cast<size_t>(n), lo, hi)));
            return t;
        };

        ggml_tensor* w1 = add_w(3, C, C); ggml_tensor* b1 = add_1d(C, -0.05f, 0.05f);
        ggml_tensor* w2 = add_w(3, C, C); ggml_tensor* b2 = add_1d(C, -0.05f, 0.05f);
        ggml_tensor* w3 = add_w(3, C, C); ggml_tensor* b3 = add_1d(C, -0.05f, 0.05f);
        ggml_tensor* alpha = add_1d(C, 0.5f, 1.3f);

        ggml_tensor* x_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, T, C, 1);
        std::vector<TensorInit> g_inits = {
            make_init(x_in, rand_f32(rng, static_cast<size_t>(T * C), -0.7f, 0.7f))
        };

        auto conv1d = [&](ggml_tensor* t, ggml_tensor* w, ggml_tensor* b) {
            ggml_tensor* col = ggml_im2col(ctx_g, w, t, 1, 0, 1, 0, 1, 0, false, GGML_TYPE_F32);
            ggml_tensor* col2 = ggml_reshape_2d(ctx_g, col, col->ne[0], col->ne[1]);
            ggml_tensor* w2d = ggml_reshape_2d(ctx_g, w, w->ne[0] * w->ne[1], w->ne[2]);
            ggml_tensor* mm = ggml_mul_mat(ctx_g, col2, w2d);
            ggml_tensor* y = ggml_reshape_3d(ctx_g, mm, mm->ne[0], w->ne[2], 1);
            return ggml_add(ctx_g, y, ggml_reshape_3d(ctx_g, b, 1, b->ne[0], 1));
        };

        // 1. AudioConv1D -> ELU
        ggml_tensor* c1 = ggml_elu(ctx_g, conv1d(x_in, w1, b1));
        // 2. AudioConv1D -> LeakyRelu(0.1f)
        ggml_tensor* c2 = ggml_leaky_relu(ctx_g, conv1d(c1, w2, b2), 0.1f, false);
        // 3. Strided time_suffix -> Snake1D -> AudioConv1D -> Residual ADD(strided time_suffix of c2)
        ggml_tensor* c2_crop = ggml_view_3d(ctx_g, c2, T - 4, C, 1, c2->nb[1], c2->nb[2], 4 * c2->nb[0]);
        ggml_tensor* a_rep = ggml_repeat(ctx_g, ggml_reshape_3d(ctx_g, alpha, 1, C, 1), c2_crop);
        ggml_tensor* s = ggml_sin(ctx_g, ggml_mul(ctx_g, c2_crop, a_rep));
        ggml_tensor* sn = ggml_add(ctx_g, c2_crop, ggml_div(ctx_g, ggml_mul(ctx_g, s, s), ggml_scale_bias(ctx_g, a_rep, 1.0f, 1e-9f)));
        ggml_tensor* c3 = conv1d(sn, w3, b3);
        ggml_tensor* out = ggml_add(ctx_g, c3, c2_crop);

        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);
        auto out_v = exec_graph_on_backend(be, ctx_w, ctx_g, out, w_inits, g_inits);
        ggml_backend_free(be);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return out_v;
    };

    auto ref = run_once(false);
    auto got = run_once(true);
    float max_e = 0.0f;
    double cos = cosine_sim(ref, got, max_e);
    ASSERT_TRUE(cos >= 0.999);
    ASSERT_TRUE(max_e <= 0.05f);
}

TEST_CASE(structural_graph_plan_cache_rebind_parity) {
    // Verifies pointer-independent structural graph plan caching across fresh ggml_contexts
    // (> 64 nodes) with distinct input/weight buffers and values (no stale pointer reuse).
    constexpr int T = 36, C = 32, LAYERS = 5;

    auto run_pair = [&](bool use_npu, uint32_t seed) -> std::vector<float> {
        XorShift rng;
        rng.s = seed;
        std::vector<uint8_t> wmeta(256 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});

        std::vector<TensorInit> w_inits;
        ggml_tensor* x_in = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, T, C, 1);
        std::vector<TensorInit> g_inits = {
            make_init(x_in, rand_f32(rng, static_cast<size_t>(T * C), -0.5f, 0.5f))
        };

        ggml_tensor* cur = x_in;
        for (int l = 0; l < LAYERS; ++l) {
            ggml_tensor* w = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, 3, C, C);
            ggml_tensor* b = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, C);
            ggml_tensor* al = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, C);
            w_inits.push_back(make_init(w, rand_f32(rng, static_cast<size_t>(3 * C * C), -0.1f, 0.1f)));
            w_inits.push_back(make_init(b, rand_f32(rng, static_cast<size_t>(C), -0.05f, 0.05f)));
            w_inits.push_back(make_init(al, rand_f32(rng, static_cast<size_t>(C), 0.6f, 1.2f)));

            ggml_tensor* a_rep = ggml_repeat(ctx_g, ggml_reshape_3d(ctx_g, al, 1, C, 1), cur);
            ggml_tensor* s = ggml_sin(ctx_g, ggml_mul(ctx_g, cur, a_rep));
            ggml_tensor* sn = ggml_add(ctx_g, cur, ggml_div(ctx_g, ggml_mul(ctx_g, s, s), ggml_scale_bias(ctx_g, a_rep, 1.0f, 1e-9f)));
            ggml_tensor* col = ggml_im2col(ctx_g, w, sn, 1, 0, 1, 0, 1, 0, false, GGML_TYPE_F32);
            ggml_tensor* col2 = ggml_reshape_2d(ctx_g, col, col->ne[0], col->ne[1]);
            ggml_tensor* w2d = ggml_reshape_2d(ctx_g, w, w->ne[0] * w->ne[1], w->ne[2]);
            ggml_tensor* mm = ggml_mul_mat(ctx_g, col2, w2d);
            ggml_tensor* y = ggml_add(ctx_g, ggml_reshape_3d(ctx_g, mm, mm->ne[0], w->ne[2], 1),
                                      ggml_reshape_3d(ctx_g, b, 1, C, 1));
            cur = ggml_add(ctx_g, y, cur);
        }

        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);
        auto out_v = exec_graph_on_backend(be, ctx_w, ctx_g, cur, w_inits, g_inits);
        ggml_backend_free(be);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return out_v;
    };

    // Run 1 populates the structural graph plan cache; Run 2 hits & rebinds to fresh context/buffers!
    auto ref1 = run_pair(false, 0x11112222u);
    auto got1 = run_pair(true,  0x11112222u);
    auto ref2 = run_pair(false, 0x33334444u);
    auto got2 = run_pair(true,  0x33334444u);

    float me1 = 0.0f, me2 = 0.0f;
    ASSERT_TRUE(cosine_sim(ref1, got1, me1) >= 0.999);
    ASSERT_TRUE(cosine_sim(ref2, got2, me2) >= 0.999);
    ASSERT_TRUE(me1 <= 0.05f);
    ASSERT_TRUE(me2 <= 0.05f);
    // Confirm the two distinct runs actually produced distinct outputs (no stale buffer read)
    float me_cross = 0.0f;
    ASSERT_TRUE(cosine_sim(got1, got2, me_cross) < 0.95);
}

TEST_CASE(inplace_clamp_followed_by_offset_view_cont_parity) {
    // Reproduces the exact streaming vocoder tail pattern where an in-place GGML_OP_CLAMP
    // (out->view_src == src[0], resident in resident_ion) is followed by an offset VIEW
    // (whose flattened view_src skips past the in-place op back to the pre-clamp tensor)
    // and CONT (matched by try_parse_2d_strided_view -> LayoutTransform2D strided copy).
    constexpr int C = 16;
    constexpr int T = 483; // C * T = 7728 >= 2048
    constexpr int N = C * T;
    constexpr int SKIP = 40;
    constexpr int OUT_N = N - SKIP;

    auto run_one = [&](bool use_npu) -> std::vector<float> {
        XorShift rng;
        rng.s = 0x55667788u;
        std::vector<uint8_t> wmeta(64 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(512 * ggml_tensor_overhead() + ggml_graph_overhead_custom(512, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});

        // Identity linear projection classifies the graph as an SD/audio NPU graph.
        ggml_tensor* w_lin = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, C, C);
        std::vector<float> eye(static_cast<size_t>(C * C), 0.0f);
        for (int i = 0; i < C; ++i) eye[static_cast<size_t>(i * C + i)] = 1.0f;
        std::vector<TensorInit> w_inits = { make_init(w_lin, std::move(eye)) };

        ggml_tensor* x_in = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, C, T);
        std::vector<TensorInit> g_inits = {
            make_init(x_in, rand_f32(rng, static_cast<size_t>(N), -35.0f, 35.0f))
        };

        // Pre-clamp tensor computed on NPU -> resident in resident_ion with values in [-35, 35].
        ggml_tensor* mm = ggml_mul_mat(ctx_g, w_lin, x_in);
        ggml_tensor* pre = ggml_cont(ctx_g, ggml_reshape_2d(ctx_g, mm, N, 1));
        ggml_tensor* clamped = ggml_clamp_inplace(ctx_g, pre, -0.99f, 0.99f);
        ggml_tensor* tail = ggml_view_1d(ctx_g, clamped, OUT_N, static_cast<size_t>(SKIP) * sizeof(float));
        ggml_tensor* out = ggml_cont(ctx_g, tail);

        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);
        auto out_v = exec_graph_on_backend(be, ctx_w, ctx_g, out, w_inits, g_inits);
        ggml_backend_free(be);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return out_v;
    };

    auto ref = run_one(false);
    auto got = run_one(true);
    ASSERT_EQ(ref.size(), static_cast<size_t>(OUT_N));
    ASSERT_EQ(got.size(), static_cast<size_t>(OUT_N));
    float got_peak = 0.0f;
    for (float v : got) got_peak = std::max(got_peak, std::fabs(v));
    ASSERT_TRUE(got_peak <= 1.0f);
    float max_e = 0.0f;
    double cos = cosine_sim(ref, got, max_e);
    ASSERT_TRUE(cos >= 0.9999);
    ASSERT_TRUE(max_e <= 0.02f);
}

TEST_CASE(inplace_clamp_followed_by_4d_strided_view_cont_and_repeat_parity) {
    // Covers try_parse_4d_strided_view (non-contiguous VIEW -> CONT) and GGML_OP_REPEAT
    // downstream of an in-place GGML_OP_CLAMP whose flattened view_src points to pre-clamp data.
    constexpr int W = 64, H = 40;
    constexpr int CW = 32, CH = 36, OFF_X = 8, OFF_Y = 2;

    auto run_one = [&](bool use_npu) -> std::vector<float> {
        XorShift rng;
        rng.s = 0x99AABBCCu;
        std::vector<uint8_t> wmeta(64 * ggml_tensor_overhead());
        std::vector<uint8_t> gmeta(512 * ggml_tensor_overhead() + ggml_graph_overhead_custom(512, false));
        ggml_context* ctx_w = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_context* ctx_g = ggml_init({gmeta.size(), gmeta.data(), true});

        ggml_tensor* w_lin = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, W, W);
        std::vector<float> eye(static_cast<size_t>(W * W), 0.0f);
        for (int i = 0; i < W; ++i) eye[static_cast<size_t>(i * W + i)] = 1.0f;
        std::vector<TensorInit> w_inits = { make_init(w_lin, std::move(eye)) };

        ggml_tensor* x_in = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, W, H);
        ggml_tensor* rep_like = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, CW, CH, 2);
        std::vector<TensorInit> g_inits = {
            make_init(x_in, rand_f32(rng, static_cast<size_t>(W * H), -20.0f, 20.0f)),
            make_init(rep_like, std::vector<float>(static_cast<size_t>(CW * CH * 2), 0.0f))
        };

        ggml_tensor* pre = ggml_mul_mat(ctx_g, w_lin, x_in);
        ggml_tensor* clamped = ggml_clamp_inplace(ctx_g, pre, -0.99f, 0.99f);
        // Strided 2D crop (non-contiguous -> DirectCopy4D via try_parse_4d_strided_view)
        ggml_tensor* crop = ggml_view_2d(ctx_g, clamped, CW, CH, clamped->nb[1],
                                         static_cast<size_t>(OFF_Y * W + OFF_X) * sizeof(float));
        ggml_tensor* cont_crop = ggml_cont(ctx_g, crop);
        // Repeat directly on strided view of in-place clamped tensor -> DirectCopy4D REPEAT
        ggml_tensor* rep = ggml_repeat(ctx_g, crop, rep_like);
        ggml_tensor* out = ggml_add(ctx_g, rep, ggml_reshape_3d(ctx_g, cont_crop, CW, CH, 1));

        ggml_backend_t be = use_npu ? ggml_backend_dev_init(load_cv84x6_dev(), nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);
        auto out_v = exec_graph_on_backend(be, ctx_w, ctx_g, out, w_inits, g_inits);
        ggml_backend_free(be);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        return out_v;
    };

    auto ref = run_one(false);
    auto got = run_one(true);
    ASSERT_EQ(ref.size(), static_cast<size_t>(CW * CH * 2));
    ASSERT_EQ(got.size(), static_cast<size_t>(CW * CH * 2));
    float got_peak = 0.0f;
    for (float v : got) got_peak = std::max(got_peak, std::fabs(v));
    ASSERT_TRUE(got_peak <= 2.0f);
    float max_e = 0.0f;
    double cos = cosine_sim(ref, got, max_e);
    ASSERT_TRUE(cos >= 0.9999);
    ASSERT_TRUE(max_e <= 0.03f);
}

TEST_CASE(audio_feedback_full_graph_coverage_and_mutable_lookup_invalidation) {
    // Regression: audio feedback fast-path must not drop preceding ops or extra
    // GGML_TENSOR_FLAG_OUTPUT tensors, and must never cache mutable lookup buffers.
    constexpr int H = 64, C = 4, V = 8;
    const char* modes[] = {"leaf", "plus", "plus-output", "extra", "gather", "lookup", "lookup-extra"};
    ggml_backend_dev_t dev = load_cv84x6_dev();

    for (const char* mode_c : modes) {
        const std::string kind(mode_c);
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(be != nullptr);

        std::vector<uint8_t> gmeta(4u << 20, 0);
        ggml_context* ctx = ggml_init({gmeta.size(), gmeta.data(), true});
        ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, C);
        ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, C);
        ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, V * C);
        ggml_tensor* ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, C);

        ggml_tensor* x = a;
        ggml_tensor* extra = nullptr;
        const bool is_lookup = (kind == "lookup" || kind == "lookup-extra" || kind == "gather");
        if (is_lookup) {
            ggml_tensor* view = ggml_reshape_3d(ctx, w, H, V, C);
            x = ggml_reshape_2d(ctx, ggml_get_rows(ctx, view, ids), H, C);
        }
        if (kind == "plus") x = ggml_add(ctx, a, b);
        if (kind == "plus-output") { x = ggml_add(ctx, a, b); extra = x; }
        if (kind == "lookup-extra" || kind == "extra") extra = ggml_add(ctx, a, b);
        ggml_tensor* y = ggml_reshape_1d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, x))), H);
        if (kind == "gather") y = x;

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 256, false);
        if (extra) {
            ggml_set_output(extra);
            ggml_build_forward_expand(gf, extra);
        }
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ASSERT_TRUE(buf != nullptr);
        ggml_backend_buffer_clear(buf, 0);

        std::vector<float> av(H * C, 1.0f), bv(H * C, 2.0f), wv(H * V * C), got(ggml_nelements(y)), extra_v(H * C);
        const int32_t iv[C] = {0, 1, 2, 3};
        ggml_backend_tensor_set(a, av.data(), 0, av.size() * sizeof(float));
        ggml_backend_tensor_set(b, bv.data(), 0, bv.size() * sizeof(float));
        ggml_backend_tensor_set(ids, iv, 0, sizeof(iv));

        for (int run = 0; run < 2; ++run) {
            std::fill(wv.begin(), wv.end(), static_cast<float>(1 + run));
            ggml_backend_tensor_set(w, wv.data(), 0, wv.size() * sizeof(float));
            ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));
            const float expected = static_cast<float>(kind == "gather" ? 1 : C) *
                                   (is_lookup ? static_cast<float>(1 + run)
                                              : (kind.rfind("plus", 0) == 0 ? 3.0f : 1.0f));
            for (float v : got) ASSERT_TRUE(std::fabs(v - expected) <= 1e-4f);
            if (extra) {
                ggml_backend_tensor_get(extra, extra_v.data(), 0, extra_v.size() * sizeof(float));
                for (float v : extra_v) ASSERT_TRUE(std::fabs(v - 3.0f) <= 1e-4f);
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(be);
    }
}

TEST_CASE(depthformer_hot_switch_feedback_head_and_cold_variants) {
    // Regression: Depthformer fused path must key weights/programs by feedback table
    // and head norm identity on hot switches, and must honor non-sequential positions,
    // custom mask scale/bias, Q!=K RMSNorm eps, and non-zero FA softcap on cold runs.
    constexpr int H = 256, D = 64, N = 4, K = 2, F = 512, V = 128, C = 4;
    ggml_backend_dev_t dev = load_cv84x6_dev();

    auto run_seq = [&](bool use_npu, const std::vector<std::string>& modes) {
        ggml_backend_t be = use_npu ? ggml_backend_dev_init(dev, nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);

        std::vector<uint8_t> wmeta(4u << 20, 0);
        ggml_context* wc = ggml_init({wmeta.size(), wmeta.data(), true});
        std::vector<ggml_tensor*> ww;
        auto mat = [&](int in, int out, int e = 1) {
            ggml_tensor* t = ggml_new_tensor_3d(wc, GGML_TYPE_Q8_0, in, out, e);
            ww.push_back(t);
            return t;
        };
        auto val = [&](int in, int out = 1) {
            ggml_tensor* t = ggml_new_tensor_2d(wc, GGML_TYPE_F32, in, out);
            ww.push_back(t);
            return t;
        };

        ggml_tensor *proj = mat(H, H * C), *bias = val(H * C), *emb = mat(H, V, C), *maskw = val(H), *n1 = val(H);
        ggml_tensor *wq = mat(H, D * N), *wk = mat(H, D * K), *wv = mat(H, D * K), *wo = mat(D * N, H);
        ggml_tensor *qn = val(D), *kn = val(D), *n2 = val(H), *up = mat(H, F), *gate = mat(H, F), *down = mat(F, H);
        ggml_tensor *norm = val(H), *hn = val(H, C), *back1 = val(H, V * C), *back2 = val(H, V * C), *alt = val(H, C);

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wc, be);
        ASSERT_TRUE(wbuf != nullptr);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        XorShift rng;
        rng.s = 0xDE074F000048ULL;
        for (ggml_tensor* t : ww) {
            const size_t count = static_cast<size_t>(ggml_nelements(t));
            std::vector<float> data(count);
            for (float& f : data) {
                const float u = rng.f32(-1.0f, 1.0f);
                if (t == back1) f = 1.0f;
                else if (t == back2) f = 2.0f;
                else if (t == bias) f = u * 0.025f;
                else if (t == maskw) f = u * 0.4f;
                else if (t == alt) f = -1.0f + u * 0.1f;
                else if (t->type == GGML_TYPE_F32) f = 1.0f + u * 0.1f;
                else f = 1.45f * u / std::sqrt(static_cast<float>(t->ne[0]));
            }
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(t, data.data(), 0, count * sizeof(float));
            } else {
                std::vector<uint8_t> qbuf(ggml_nbytes(t));
                const size_t written = ggml_quantize_chunk(
                    t->type, data.data(), qbuf.data(), 0, count / static_cast<size_t>(t->ne[0]), t->ne[0], nullptr);
                ASSERT_EQ(written, qbuf.size());
                ggml_backend_tensor_set(t, qbuf.data(), 0, qbuf.size());
            }
        }

        std::vector<std::pair<std::vector<float>, std::vector<float>>> results;
        for (const std::string& mode : modes) {
            std::vector<uint8_t> gmeta(8u << 20, 0);
            ggml_context* ctx = ggml_init({gmeta.size(), gmeta.data(), true});
            ggml_tensor* hs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 1);
            ggml_tensor* ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, C);
            ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, C);
            ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, C);
            for (ggml_tensor* t : {hs, ids, pos, mask}) ggml_set_input(t);

            auto mm = [&](ggml_tensor* w, ggml_tensor* x) { return ggml_mul_mat(ctx, w, x); };
            auto rn = [&](ggml_tensor* x, ggml_tensor* w, float eps = 1e-5f) {
                return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
            };
            ggml_tensor* tokens = ggml_reshape_2d(ctx, ggml_get_rows(ctx, emb, ids), H, C);
            ggml_tensor* fill = ggml_repeat(ctx, maskw, tokens);
            ggml_tensor* inv = ggml_scale_bias(ctx, mask, mode == "scale" ? 1.0f : -1.0f, mode == "scale" ? 0.0f : 1.0f);
            ggml_tensor* input = ggml_add(ctx,
                ggml_reshape_2d(ctx, ggml_add(ctx, mm(proj, hs), bias), H, C),
                ggml_add(ctx, ggml_mul(ctx, tokens, mask), ggml_mul(ctx, fill, inv)));
            ggml_tensor* ln = rn(input, n1);
            auto qp = [&](ggml_tensor* w, ggml_tensor* nw, int nh) {
                ggml_tensor* x = rn(ggml_reshape_3d(ctx, mm(w, ln), D, nh, C), nw, (nw == kn && mode == "eps") ? 0.75f : 1e-5f);
                return ggml_rope_ext(ctx, x, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 512, 10000, 1, 0, 1, 32, 1);
            };
            auto perm = [&](ggml_tensor* t) { return ggml_permute(ctx, t, 0, 2, 1, 3); };
            ggml_tensor* q = qp(wq, qn, N);
            ggml_tensor* k = qp(wk, kn, K);
            ggml_tensor* v = ggml_reshape_3d(ctx, mm(wv, ln), D, K, C);
            ggml_tensor* fa = ggml_flash_attn_ext(
                ctx, perm(q), perm(ggml_cast(ctx, k, GGML_TYPE_F16)), perm(ggml_cast(ctx, v, GGML_TYPE_F16)),
                nullptr, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, mode == "cap" ? 0.2f : 0.0f);
            ggml_tensor* mid = ggml_add(ctx, input, mm(wo, ggml_reshape_2d(ctx, fa, H, C)));
            ggml_tensor* n = rn(mid, n2);
            ggml_tensor* out = ggml_add(ctx, mid, mm(down, ggml_swiglu_split(ctx, mm(gate, n), mm(up, n))));
            ggml_tensor* z = rn(rn(out, norm), mode == "alt" ? alt : hn);
            ggml_tensor* logits = mm(emb, ggml_reshape_3d(ctx, z, H, 1, C));

            ggml_cgraph* g = ggml_new_graph_custom(ctx, 256, false);
            ggml_set_output(logits);
            ggml_build_forward_expand(g, logits);
            ggml_tensor* fb = nullptr;
            if (mode == "fb1" || mode == "fb2") {
                ggml_tensor* tbl = ggml_reshape_3d(ctx, mode == "fb1" ? back1 : back2, H, V, C);
                ggml_tensor* gathered = ggml_reshape_2d(ctx, ggml_get_rows(ctx, tbl, ids), H, C);
                fb = ggml_reshape_1d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, gathered))), H);
                ggml_set_output(fb);
                ggml_build_forward_expand(g, fb);
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ASSERT_TRUE(buf != nullptr);
            ggml_backend_buffer_clear(buf, 0);

            std::vector<float> xv(H), mv(C), res_logits(V * C), res_fb(H, 0.0f);
            std::vector<int32_t> iv(C), pv(C);
            for (int i = 0; i < H; ++i) xv[i] = 0.2f * std::sin(i * 0.538f);
            for (int i = 0; i < C; ++i) {
                iv[i] = (1 + 9 * i) % V;
                pv[i] = (mode == "pos") ? i * (i + 5) : i;
                mv[i] = static_cast<float>(i % 2);
            }
            ggml_backend_tensor_set(hs, xv.data(), 0, xv.size() * sizeof(float));
            ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(float));
            ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(float));
            ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * sizeof(float));

            ASSERT_EQ(ggml_backend_graph_compute(be, g), GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(logits, res_logits.data(), 0, res_logits.size() * sizeof(float));
            if (fb) ggml_backend_tensor_get(fb, res_fb.data(), 0, res_fb.size() * sizeof(float));
            results.emplace_back(std::move(res_logits), std::move(res_fb));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(wc);
        ggml_backend_free(be);
        return results;
    };

    // 1. Hot switches on one backend: base -> fb1 -> fb2 -> fb1 -> alt
    const std::vector<std::string> hot_modes = {"base", "fb1", "fb2", "fb1", "alt"};
    auto cpu_hot = run_seq(false, hot_modes);
    auto npu_hot = run_seq(true, hot_modes);
    for (size_t i = 0; i < hot_modes.size(); ++i) {
        float me = 0.0f;
        const double cos = cosine_sim(cpu_hot[i].first, npu_hot[i].first, me);
        ASSERT_TRUE(cos >= 0.999);
        if (hot_modes[i] == "fb1" || hot_modes[i] == "fb2") {
            const float exp_fb = (hot_modes[i] == "fb1") ? static_cast<float>(C) : static_cast<float>(2 * C);
            for (float v : npu_hot[i].second) ASSERT_TRUE(std::fabs(v - exp_fb) <= 1e-4f);
        }
    }

    // 2. Cold semantic variants (fresh backend each): pos, scale, eps, cap
    for (const char* vmode : {"pos", "scale", "eps", "cap"}) {
        auto cpu_v = run_seq(false, {std::string(vmode)});
        auto npu_v = run_seq(true, {std::string(vmode)});
        float me = 0.0f;
        const double cos = cosine_sim(cpu_v[0].first, npu_v[0].first, me);
        ASSERT_TRUE(cos >= 0.999);
    }
}

TEST_CASE(streaming_codec_weight_switch_reload_and_shifted_state_view) {
    // Regression: streaming audio codec must invalidate cached weights on switch/reload
    // and fall back cleanly when state writeback VIEW uses a non-tail shift offset.
    constexpr int H = 256, D = 64, N = 4, K = 2, F = 512, V = 128;
    constexpr int C = 4, L = 8, DW = 3, O = 130, Q = 128, KV = D * K, P = 16;
    ggml_backend_dev_t dev = load_cv84x6_dev();

    auto run_codec = [&](bool use_npu, const std::vector<std::string>& modes, uint64_t seed) {
        ggml_backend_t be = use_npu ? ggml_backend_dev_init(dev, nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);

        std::vector<uint8_t> wmeta(4u << 20, 0);
        ggml_context* wc = ggml_init({wmeta.size(), wmeta.data(), true});
        std::vector<ggml_tensor*> ww;
        auto mat = [&](int in, int out) {
            ggml_tensor* t = ggml_new_tensor_2d(wc, GGML_TYPE_Q8_0, in, out);
            ww.push_back(t);
            return t;
        };
        auto val = [&](int in, int out = 1) {
            ggml_tensor* t = ggml_new_tensor_2d(wc, GGML_TYPE_F32, in, out);
            ww.push_back(t);
            return t;
        };

        ggml_tensor *tab = val(L, V), *tab2 = val(L, V), *qm = mat(C * L, Q), *qb = val(Q), *proj = mat(Q, H), *bias = val(H);
        ggml_tensor *nc = val(H), *pw = mat(H, H * 3), *dw = val(DW + 1, H), *pw2 = mat(H, H);
        ggml_tensor *nc2 = val(H), *upc = mat(H, F), *gatec = mat(H, F), *downc = mat(F, H);
        ggml_tensor *n1 = val(H), *wq = mat(H, D * N), *wk = mat(H, D * K), *wv = mat(H, D * K), *wo = mat(D * N, H);
        ggml_tensor *qn = val(D), *kn = val(D), *n2 = val(H), *up = mat(H, F), *gate = mat(H, F), *down = mat(F, H);
        ggml_tensor *norm = val(H), *opf = mat(H, O), *ob = val(O);

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wc, be);
        ASSERT_TRUE(wbuf != nullptr);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        XorShift rng;
        rng.s = seed;
        for (ggml_tensor* t : ww) {
            const size_t count = static_cast<size_t>(ggml_nelements(t));
            std::vector<float> data(count);
            for (float& f : data) {
                const float u = rng.f32(-1.0f, 1.0f);
                if (t == tab || t == tab2) f = u;
                else if (t == bias || t == qb || t == ob) f = u * 0.025f;
                else if (t == dw) f = u * 0.43f;
                else if (t->type == GGML_TYPE_F32) f = 1.0f + u * 0.1f;
                else f = 1.25f * u / std::sqrt(static_cast<float>(t->ne[0]));
            }
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(t, data.data(), 0, count * sizeof(float));
            } else {
                std::vector<uint8_t> qbuf(ggml_nbytes(t));
                const size_t written = ggml_quantize_chunk(
                    t->type, data.data(), qbuf.data(), 0, count / static_cast<size_t>(t->ne[0]), t->ne[0], nullptr);
                ASSERT_EQ(written, qbuf.size());
                ggml_backend_tensor_set(t, qbuf.data(), 0, qbuf.size());
            }
        }

        std::vector<float> k0(P * KV), v0(P * KV), d0(DW * H);
        for (auto* vec : {&k0, &v0, &d0}) {
            for (size_t i = 0; i < vec->size(); ++i) (*vec)[i] = 0.25f * std::sin(static_cast<float>(i) * 0.13f);
        }

        std::vector<std::vector<float>> all_outs;
        for (const std::string& mode : modes) {
            const int M = 2, S = 2 * M;
            const int shift = (mode.find("shift") != std::string::npos) ? 1 : 0;
            const bool alt = (mode.find("alt") != std::string::npos);

            std::vector<uint8_t> gmeta(8u << 20, 0);
            ggml_context* ctx = ggml_init({gmeta.size(), gmeta.data(), true});
            ggml_tensor* ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M * C);
            ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
            ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, P + S, S);
            ggml_tensor* pi = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
            ggml_tensor* ki = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, KV, P);
            ggml_tensor* vi = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, KV, P);
            ggml_tensor* ci = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, DW, H);
            for (ggml_tensor* t : {ids, pos, mask, pi, ki, vi, ci}) ggml_set_input(t);

            auto mm = [&](ggml_tensor* w, ggml_tensor* x) { return ggml_mul_mat(ctx, w, x); };
            auto rn = [&](ggml_tensor* x, ggml_tensor* w) { return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-5f), w); };
            auto rs = [&](ggml_tensor* t, int ne0, int ne1) { return ggml_reshape_2d(ctx, t, ne0, ne1); };

            ggml_tensor* fs = rs(ggml_get_rows(ctx, alt ? tab2 : tab, ids), L * C, M);
            ggml_tensor* x = ggml_add(ctx, mm(proj, ggml_add(ctx, mm(qm, fs), qb)), bias);
            ggml_tensor* input = rs(ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x, H, 1, M), H, 2, M, 1), H, S);
            ggml_tensor* bcx = mm(pw, rn(input, nc));
            auto sl = [&](int i) { return ggml_view_2d(ctx, bcx, H, S, bcx->nb[1], static_cast<size_t>(i * H) * sizeof(float)); };
            ggml_tensor* bx = ggml_cont(ctx, ggml_transpose(ctx, ggml_mul(ctx, sl(0), sl(2))));
            ggml_tensor* cc = ggml_concat(ctx, ci, bx, 0);
            ggml_tensor* conv = ggml_ssm_conv(ctx, ggml_reshape_3d(ctx, cc, S + DW, H, 1), dw);
            ggml_tensor* midc = ggml_add(ctx, input, mm(pw2, ggml_mul(ctx, sl(1), rs(conv, H, S))));
            ggml_tensor* n = rn(midc, nc2);
            ggml_tensor* sc = ggml_add(ctx, midc, mm(downc, ggml_swiglu_split(ctx, mm(gatec, n), mm(upc, n))));
            ggml_tensor* ln = rn(sc, n1);
            auto qp = [&](ggml_tensor* w, ggml_tensor* nw, int nh) {
                ggml_tensor* r = rn(ggml_reshape_3d(ctx, mm(w, ln), D, nh, S), nw);
                return ggml_rope_ext(ctx, r, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 10000, 1, 0, 1, 0, 0);
            };
            auto perm = [&](ggml_tensor* t) { return ggml_permute(ctx, t, 0, 2, 1, 3); };
            ggml_tensor* q = qp(wq, qn, N);
            ggml_tensor* k = rs(qp(wk, kn, K), KV, S);
            ggml_tensor* v = mm(wv, ln);
            ggml_tensor* kc = ggml_concat(ctx, ki, k, 1);
            ggml_tensor* vc = ggml_concat(ctx, vi, v, 1);
            auto interior = [&](ggml_tensor* a, int nh, int ns, int first) {
                ggml_tensor* v0 = ggml_reshape_4d(ctx, a, first, 8, D / (8 * first), nh * ns);
                ggml_tensor* v1 = ggml_cont(ctx, ggml_permute(ctx, v0, 0, 2, 1, 3));
                return ggml_reshape_3d(ctx, v1, D, nh, ns);
            };
            ggml_tensor* qa = (mode == "2qinner") ? interior(q, N, S, 2) : q;
            ggml_tensor* ka = (mode == "2kinner") ? interior(kc, K, P + S, 2) : kc;
            ggml_tensor* va = (mode == "2vinner") ? interior(vc, K, P + S, 2)
                                                  : ((mode == "2vcontrol") ? interior(vc, K, P + S, 1) : vc);
            auto f16 = [&](ggml_tensor* t) { return perm(ggml_cast(ctx, ggml_reshape_3d(ctx, t, D, K, P + S), GGML_TYPE_F16)); };
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, perm(qa), f16(ka), f16(va), mask, 1.0f / std::sqrt(static_cast<float>(D)), 0, 0);
            ggml_tensor* mid = ggml_add(ctx, sc, mm(wo, rs(fa, H, S)));
            n = rn(mid, n2);
            ggml_tensor* out = ggml_add(ctx, mid, mm(down, ggml_swiglu_split(ctx, mm(gate, n), mm(up, n))));
            ggml_tensor* y = ggml_add(ctx, mm(opf, rn(out, norm)), ob);
            ggml_tensor* po = ggml_scale_bias(ctx, pi, 1.0f, static_cast<float>(S));
            ggml_tensor* co = ggml_cont(ctx, ggml_view_2d(ctx, cc, DW, H, cc->nb[1], static_cast<size_t>(S - shift) * cc->nb[0]));
            ggml_tensor* ko = ggml_cont(ctx, ggml_view_2d(ctx, kc, KV, P, kc->nb[1], static_cast<size_t>(S - shift) * kc->nb[1]));
            ggml_tensor* vo = ggml_cont(ctx, ggml_view_2d(ctx, vc, KV, P, vc->nb[1], static_cast<size_t>(S - shift) * vc->nb[1]));

            ggml_cgraph* g = ggml_new_graph_custom(ctx, 384, false);
            for (ggml_tensor* t : {po, co, ko, vo, y}) {
                ggml_set_output(t);
                ggml_build_forward_expand(g, t);
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ASSERT_TRUE(buf != nullptr);
            ggml_backend_buffer_clear(buf, 0);

            std::vector<int32_t> iv(M * C), pv(S);
            std::vector<ggml_fp16_t> mv((P + S) * S);
            float posin = 64.0f;
            for (int i = 0; i < M * C; ++i) iv[i] = (13 * i + 5 + 64) % V;
            for (int i = 0; i < S; ++i) {
                pv[i] = 64 + i;
                for (int j = 0; j < P + S; ++j) {
                    mv[i * (P + S) + j] = ggml_fp32_to_fp16((j >= i && j <= P + i) ? 0.0f : -INFINITY);
                }
            }
            ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
            ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(int32_t));
            ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(pi, &posin, 0, sizeof(float));
            ggml_backend_tensor_set(ki, k0.data(), 0, k0.size() * sizeof(float));
            ggml_backend_tensor_set(vi, v0.data(), 0, v0.size() * sizeof(float));
            ggml_backend_tensor_set(ci, d0.data(), 0, d0.size() * sizeof(float));

            ASSERT_EQ(ggml_backend_graph_compute(be, g), GGML_STATUS_SUCCESS);

            std::vector<float> flat;
            auto append_out = [&](ggml_tensor* t) {
                const size_t n_el = static_cast<size_t>(ggml_nelements(t));
                const size_t base = flat.size();
                flat.resize(base + n_el);
                ggml_backend_tensor_get(t, flat.data() + base, 0, n_el * sizeof(float));
            };
            append_out(po); append_out(co); append_out(ko); append_out(vo); append_out(y);
            all_outs.push_back(std::move(flat));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(wc);
        ggml_backend_free(be);
        return all_outs;
    };

    const std::vector<std::string> codec_modes = {"2", "2alt", "2shift"};
    auto cpu_res = run_codec(false, codec_modes, 0xC0DEC48ULL);
    auto npu_res = run_codec(true, codec_modes, 0xC0DEC48ULL);
    for (size_t i = 0; i < codec_modes.size(); ++i) {
        float me = 0.0f;
        const double cos = cosine_sim(cpu_res[i], npu_res[i], me);
        ASSERT_TRUE(cos >= 0.999);
    }
    // Verify second weight seed produces distinct output and still matches CPU (no stale cache).
    auto cpu_reloaded = run_codec(false, {"2"}, 0xC0DEC99ULL);
    auto npu_reloaded = run_codec(true, {"2"}, 0xC0DEC99ULL);
    float me_rel = 0.0f;
    ASSERT_TRUE(cosine_sim(cpu_reloaded[0], npu_reloaded[0], me_rel) >= 0.999);
    float me_diff = 0.0f;
    ASSERT_TRUE(cosine_sim(npu_res[0], npu_reloaded[0], me_diff) < 0.98);
}

TEST_CASE(streaming_encoder_weight_switch_shifted_view_and_left_pad) {
    // Regression: streaming audio encoder must invalidate cached stem weights on hot
    // switch and fall back cleanly when stem VIEW is shifted or PAD is on the left.
    constexpr int H = 256, D = 64, N = 4, K = 2, F = 512;
    constexpr int MEL = 64, CH = 32, DW = 3, O = 256, Q = 512, KV = D * K, P = 16;
    ggml_backend_dev_t dev = load_cv84x6_dev();

    auto run_enc = [&](bool use_npu, const std::vector<std::string>& modes) {
        ggml_backend_t be = use_npu ? ggml_backend_dev_init(dev, nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);

        std::vector<uint8_t> wmeta(4u << 20, 0);
        ggml_context* wc = ggml_init({wmeta.size(), wmeta.data(), true});
        std::vector<ggml_tensor*> ww;
        auto mat = [&](int in, int out) {
            ggml_tensor* t = ggml_new_tensor_2d(wc, GGML_TYPE_Q8_0, in, out);
            ww.push_back(t);
            return t;
        };
        auto val = [&](int in, int out = 1) {
            ggml_tensor* t = ggml_new_tensor_2d(wc, GGML_TYPE_F32, in, out);
            ww.push_back(t);
            return t;
        };
        auto k4 = [&](int k, int in, int out) {
            ggml_tensor* t = ggml_new_tensor_4d(wc, GGML_TYPE_F32, k, k, in, out);
            ww.push_back(t);
            return t;
        };
        auto cb = [&]() {
            ggml_tensor* t = ggml_new_tensor_3d(wc, GGML_TYPE_F32, 1, 1, CH);
            ww.push_back(t);
            return t;
        };

        ggml_tensor *conv0 = k4(3, 1, CH), *conv0alt = k4(3, 1, CH), *conv1 = k4(3, 1, CH), *conv2 = k4(3, 1, CH);
        ggml_tensor *point1 = k4(1, CH, CH), *point2 = k4(1, CH, CH);
        ggml_tensor *bc0 = cb(), *bc1 = cb(), *bc2 = cb(), *bp1 = cb(), *bp2 = cb();
        ggml_tensor *proj = mat(MEL / 8 * CH, H), *bias = val(H);
        ggml_tensor *ln0 = val(H), *lb0 = val(H), *mm1 = mat(H, Q), *mb1 = val(Q), *mm3 = mat(Q, O), *mb3 = val(O);
        ggml_tensor *nc = val(H), *pw = mat(H, H * 3), *dw = val(DW + 1, H), *pw2 = mat(H, H);
        ggml_tensor *nc2 = val(H), *upc = mat(H, F), *gatec = mat(H, F), *downc = mat(F, H);
        ggml_tensor *n1 = val(H), *wq = mat(H, D * N), *wk = mat(H, D * K), *wv = mat(H, D * K), *wo = mat(D * N, H);
        ggml_tensor *qn = val(D), *kn = val(D), *n2 = val(H), *up = mat(H, F), *gate = mat(H, F), *down = mat(F, H), *norm = val(H);

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wc, be);
        ASSERT_TRUE(wbuf != nullptr);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        XorShift rng;
        rng.s = 0xE2C0DE48ULL;
        for (ggml_tensor* t : ww) {
            const size_t count = static_cast<size_t>(ggml_nelements(t));
            std::vector<float> data(count);
            for (float& f : data) {
                const float u = rng.f32(-1.0f, 1.0f);
                if (t == conv0 || t == conv0alt || t == conv1 || t == conv2) f = u * 0.55f;
                else if (t == point1 || t == point2) f = u * 0.30f;
                else if (t == bias || t == lb0 || t == mb1 || t == mb3 || t->ne[0] == 1) f = u * 0.025f;
                else if (t == dw) f = u * 0.43f;
                else if (t->type == GGML_TYPE_F32) f = 1.0f + u * 0.1f;
                else f = 1.25f * u / std::sqrt(static_cast<float>(t->ne[0]));
            }
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(t, data.data(), 0, count * sizeof(float));
            } else {
                std::vector<uint8_t> qbuf(ggml_nbytes(t));
                const size_t written = ggml_quantize_chunk(
                    t->type, data.data(), qbuf.data(), 0, count / static_cast<size_t>(t->ne[0]), t->ne[0], nullptr);
                ASSERT_EQ(written, qbuf.size());
                ggml_backend_tensor_set(t, qbuf.data(), 0, qbuf.size());
            }
        }

        std::vector<float> k0(P * KV), v0(P * KV), d0(DW * H);
        for (auto* vec : {&k0, &v0, &d0}) {
            for (size_t i = 0; i < vec->size(); ++i) (*vec)[i] = 0.25f * std::sin(static_cast<float>(i) * 0.11f);
        }
        std::vector<float> dinit[3] = {
            std::vector<float>(MEL),
            std::vector<float>(MEL / 2 * CH),
            std::vector<float>(MEL / 4 * CH),
        };
        for (int z = 0; z < 3; ++z) {
            for (size_t i = 0; i < dinit[z].size(); ++i) dinit[z][i] = 0.15f * std::sin(static_cast<float>(i) * 0.09f);
        }

        std::vector<std::vector<float>> all_outs;
        for (const std::string& mode : modes) {
            const int M = 32, S = (M + 7) / 8;
            const int shift = (mode.find("shift") != std::string::npos) ? 1 : 0;
            const bool alt = (mode.find("alt") != std::string::npos);
            const bool lpad = (mode.find("left") != std::string::npos);

            std::vector<uint8_t> gmeta(8u << 20, 0);
            ggml_context* ctx = ggml_init({gmeta.size(), gmeta.data(), true});
            ggml_tensor* raw = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, M, MEL, 1);
            ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
            ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, P + S, S);
            ggml_tensor* pi = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
            ggml_tensor* ki = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, KV, P);
            ggml_tensor* vi = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, KV, P);
            ggml_tensor* ci = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, DW, H);
            for (ggml_tensor* t : {raw, pos, mask, pi, ki, vi, ci}) ggml_set_input(t);

            auto mm = [&](ggml_tensor* w, ggml_tensor* x) { return ggml_mul_mat(ctx, w, x); };
            auto rn = [&](ggml_tensor* x, ggml_tensor* w) { return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-5f), w); };
            auto rs = [&](ggml_tensor* t, int ne0, int ne1) { return ggml_reshape_2d(ctx, t, ne0, ne1); };

            ggml_tensor *di[3], *dout[3];
            auto stem = [&](ggml_tensor* x, int idx, ggml_tensor* w, ggml_tensor* b, ggml_tensor* pwt, ggml_tensor* pbt) {
                const int f = static_cast<int>(x->ne[1]), c = static_cast<int>(x->ne[2]);
                di[idx] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, f * c);
                ggml_set_input(di[idx]);
                ggml_tensor* cat = ggml_concat(ctx, ggml_reshape_4d(ctx, di[idx], 1, f, c, 1), x, 0);
                ggml_tensor* tail = ggml_view_4d(
                    ctx, cat, 1, f, c, 1, cat->nb[1], cat->nb[2], cat->nb[3],
                    static_cast<size_t>(cat->ne[0] - 1 - shift) * cat->nb[0]);
                dout[idx] = rs(ggml_cont(ctx, tail), 1, f * c);
                ggml_tensor* pad = ggml_pad_ext(ctx, cat, lpad ? 1 : 0, lpad ? 0 : 1, 0, 0, 0, 0, 0, 0);
                ggml_tensor* y = idx ? ggml_conv_2d_dw_direct(ctx, w, pad, 2, 2, 0, 1, 1, 1)
                                     : ggml_conv_2d(ctx, w, pad, 2, 2, 0, 1, 1, 1);
                y = ggml_add(ctx, y, b);
                if (idx) y = ggml_add(ctx, ggml_conv_2d_direct(ctx, pwt, y, 1, 1, 0, 0, 1, 1), pbt);
                return ggml_silu(ctx, y);
            };
            ggml_tensor* y0 = stem(raw, 0, alt ? conv0alt : conv0, bc0, nullptr, nullptr);
            ggml_tensor* y1 = stem(y0, 1, conv1, bc1, point1, bp1);
            ggml_tensor* y2 = stem(y1, 2, conv2, bc2, point2, bp2);
            ggml_tensor* input = ggml_add(ctx, mm(proj, ggml_cont(ctx, ggml_transpose(ctx, rs(y2, S, MEL / 8 * CH)))), bias);
            ggml_tensor* bcx = mm(pw, rn(input, nc));
            auto sl = [&](int i) { return ggml_view_2d(ctx, bcx, H, S, bcx->nb[1], static_cast<size_t>(i * H) * sizeof(float)); };
            ggml_tensor* bx = ggml_cont(ctx, ggml_transpose(ctx, ggml_mul(ctx, sl(0), sl(2))));
            ggml_tensor* cc = ggml_concat(ctx, ci, bx, 0);
            ggml_tensor* conv = ggml_ssm_conv(ctx, ggml_reshape_3d(ctx, cc, S + DW, H, 1), dw);
            ggml_tensor* midc = ggml_add(ctx, input, mm(pw2, ggml_mul(ctx, sl(1), rs(conv, H, S))));
            ggml_tensor* n = rn(midc, nc2);
            ggml_tensor* sc = ggml_add(ctx, midc, mm(downc, ggml_swiglu_split(ctx, mm(gatec, n), mm(upc, n))));
            ggml_tensor* ln = rn(sc, n1);
            auto qp = [&](ggml_tensor* w, ggml_tensor* nw, int nh) {
                ggml_tensor* r = rn(ggml_reshape_3d(ctx, mm(w, ln), D, nh, S), nw);
                return ggml_rope_ext(ctx, r, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 10000, 1, 0, 1, 0, 0);
            };
            auto perm = [&](ggml_tensor* t) { return ggml_permute(ctx, t, 0, 2, 1, 3); };
            ggml_tensor* q = qp(wq, qn, N);
            ggml_tensor* k = rs(qp(wk, kn, K), KV, S);
            ggml_tensor* v = mm(wv, ln);
            ggml_tensor* kc = ggml_concat(ctx, ki, k, 1);
            ggml_tensor* vc = ggml_concat(ctx, vi, v, 1);
            auto interior = [&](ggml_tensor* a, int nh, int ns, int first) {
                ggml_tensor* v0 = ggml_reshape_4d(ctx, a, first, 8, D / (8 * first), nh * ns);
                ggml_tensor* v1 = ggml_cont(ctx, ggml_permute(ctx, v0, 0, 2, 1, 3));
                return ggml_reshape_3d(ctx, v1, D, nh, ns);
            };
            ggml_tensor* qa = (mode == "2qinner") ? interior(q, N, S, 2) : q;
            ggml_tensor* ka = (mode == "2kinner") ? interior(kc, K, P + S, 2) : kc;
            ggml_tensor* va = (mode == "2vinner") ? interior(vc, K, P + S, 2)
                                                  : ((mode == "2vcontrol") ? interior(vc, K, P + S, 1) : vc);
            auto f16 = [&](ggml_tensor* t) { return perm(ggml_cast(ctx, ggml_reshape_3d(ctx, t, D, K, P + S), GGML_TYPE_F16)); };
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, perm(qa), f16(ka), f16(va), mask, 1.0f / std::sqrt(static_cast<float>(D)), 0, 0);
            ggml_tensor* mid = ggml_add(ctx, sc, mm(wo, rs(fa, H, S)));
            n = rn(mid, n2);
            ggml_tensor* out = ggml_add(ctx, mid, mm(down, ggml_swiglu_split(ctx, mm(gate, n), mm(up, n))));
            ggml_tensor* projin = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, rn(out, norm), 1e-5f), ln0), lb0);
            ggml_tensor* y = ggml_add(ctx, mm(mm3, ggml_gelu_erf(ctx, ggml_add(ctx, mm(mm1, projin), mb1))), mb3);
            ggml_tensor* po = ggml_scale_bias(ctx, pi, 1.0f, static_cast<float>(S));
            ggml_tensor* co = ggml_cont(ctx, ggml_view_2d(ctx, cc, DW, H, cc->nb[1], static_cast<size_t>(S) * cc->nb[0]));
            ggml_tensor* ko = ggml_cont(ctx, ggml_view_2d(ctx, kc, KV, P, kc->nb[1], static_cast<size_t>(S) * kc->nb[1]));
            ggml_tensor* vo = ggml_cont(ctx, ggml_view_2d(ctx, vc, KV, P, vc->nb[1], static_cast<size_t>(S) * vc->nb[1]));

            ggml_cgraph* g = ggml_new_graph_custom(ctx, 384, false);
            for (ggml_tensor* t : {dout[0], dout[1], dout[2], po, co, ko, vo, y}) {
                ggml_set_output(t);
                ggml_build_forward_expand(g, t);
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ASSERT_TRUE(buf != nullptr);
            ggml_backend_buffer_clear(buf, 0);

            std::vector<float> xv(M * MEL);
            std::vector<int32_t> pv(S);
            std::vector<ggml_fp16_t> mv((P + S) * S);
            float posin = 64.0f;
            for (int i = 0; i < M * MEL; ++i) xv[i] = 0.7f * std::sin(i * 0.35f + posin) + 0.2f * std::cos(i * 0.061f);
            for (int i = 0; i < S; ++i) {
                pv[i] = 64 + i;
                for (int j = 0; j < P + S; ++j) {
                    mv[i * (P + S) + j] = ggml_fp32_to_fp16((j >= i && j <= P + i) ? 0.0f : -INFINITY);
                }
            }
            ggml_backend_tensor_set(raw, xv.data(), 0, xv.size() * sizeof(float));
            ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(int32_t));
            ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * sizeof(ggml_fp16_t));
            for (int z = 0; z < 3; ++z) ggml_backend_tensor_set(di[z], dinit[z].data(), 0, dinit[z].size() * sizeof(float));
            ggml_backend_tensor_set(pi, &posin, 0, sizeof(float));
            ggml_backend_tensor_set(ki, k0.data(), 0, k0.size() * sizeof(float));
            ggml_backend_tensor_set(vi, v0.data(), 0, v0.size() * sizeof(float));
            ggml_backend_tensor_set(ci, d0.data(), 0, d0.size() * sizeof(float));

            ASSERT_EQ(ggml_backend_graph_compute(be, g), GGML_STATUS_SUCCESS);

            std::vector<float> flat;
            auto append_out = [&](ggml_tensor* t) {
                const size_t n_el = static_cast<size_t>(ggml_nelements(t));
                const size_t base = flat.size();
                flat.resize(base + n_el);
                ggml_backend_tensor_get(t, flat.data() + base, 0, n_el * sizeof(float));
            };
            append_out(dout[0]); append_out(dout[1]); append_out(dout[2]);
            append_out(po); append_out(co); append_out(ko); append_out(vo); append_out(y);
            all_outs.push_back(std::move(flat));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(wc);
        ggml_backend_free(be);
        return all_outs;
    };

    const std::vector<std::string> enc_modes = {"32", "32alt", "32shift", "32left"};
    auto cpu_res = run_enc(false, enc_modes);
    auto npu_res = run_enc(true, enc_modes);
    for (size_t i = 0; i < enc_modes.size(); ++i) {
        float me = 0.0f;
        const double cos = cosine_sim(cpu_res[i], npu_res[i], me);
        ASSERT_TRUE(cos >= 0.998);
    }
}

TEST_CASE(audio_feedback_inplace_weight_invalidation) {
    ggml_backend_reg_t reg = ggml_backend_load(g_plugin_path.c_str());
    ASSERT_TRUE(reg != nullptr);
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ASSERT_TRUE(dev != nullptr);

    constexpr int H = 64, V = 16, C = 4;
    for (ggml_backend_buffer_usage usage :
         {GGML_BACKEND_BUFFER_USAGE_WEIGHTS, GGML_BACKEND_BUFFER_USAGE_COMPUTE,
          GGML_BACKEND_BUFFER_USAGE_ANY}) {
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(be != nullptr);

        std::vector<uint8_t> wmeta(2u << 20, 0);
        ggml_context* wc = ggml_init({wmeta.size(), wmeta.data(), true});
        ggml_tensor* w = ggml_new_tensor_2d(wc, GGML_TYPE_F32, H, V * C);
        ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors(wc, be);
        ASSERT_TRUE(wb != nullptr);
        ggml_backend_buffer_set_usage(wb, usage);

        std::vector<uint8_t> gmeta(4u << 20, 0);
        ggml_context* ctx = ggml_init({gmeta.size(), gmeta.data(), true});
        ggml_tensor* ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, C);
        ggml_set_input(ids);
        ggml_tensor* tbl = ggml_reshape_3d(ctx, w, H, V, C);
        ggml_tensor* gathered = ggml_reshape_2d(ctx, ggml_get_rows(ctx, tbl, ids), H, C);
        ggml_tensor* out = ggml_cont_1d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, gathered))), H);
        ggml_set_output(out);
        ggml_cgraph* rd = ggml_new_graph_custom(ctx, 128, false);
        ggml_build_forward_expand(rd, out);

        ggml_tensor* sc = ggml_scale_inplace(ctx, w, 2.0f);
        ggml_set_output(sc);
        ggml_cgraph* upd = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(upd, sc);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ASSERT_TRUE(buf != nullptr);
        ASSERT_TRUE(sc->data == w->data);

        std::vector<int32_t> iv = {1, 3, 5, 7};
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
        std::vector<float> wv(static_cast<size_t>(H) * V * C, 1.0f);
        std::vector<float> got(H, 0.0f);
        const float want[] = {4.0f, 8.0f, 16.0f, 16.0f, 32.0f};
        for (int r = 0; r < 5; ++r) {
            if (r == 0 || r == 3) {
                std::fill(wv.begin(), wv.end(), want[r] / static_cast<float>(C));
                ggml_backend_tensor_set(w, wv.data(), 0, wv.size() * sizeof(float));
            } else {
                ASSERT_EQ(ggml_backend_graph_compute(be, upd), GGML_STATUS_SUCCESS);
            }
            ASSERT_EQ(ggml_backend_graph_compute(be, rd), GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
            for (int i = 0; i < H; ++i) {
                ASSERT_TRUE(std::fabs(got[i] - want[r]) < 1e-3f);
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_buffer_free(wb);
        ggml_free(wc);
        ggml_backend_free(be);
    }
}

TEST_CASE(audio_depthformer_layout_guards_upstream_arange_and_inplace) {
    ggml_backend_reg_t reg = ggml_backend_load(g_plugin_path.c_str());
    ASSERT_TRUE(reg != nullptr);
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ASSERT_TRUE(dev != nullptr);

    constexpr int H = 256, D = 64, N = 4, K = 2, F = 512, V = 128, C = 4;
    auto run_depth_suite = [&](bool use_npu, const std::vector<std::string>& modes) {
        ggml_backend_t be = use_npu ? ggml_backend_dev_init(dev, nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);

        std::vector<uint8_t> wmeta(4u << 20, 0);
        ggml_context* wc = ggml_init({wmeta.size(), wmeta.data(), true});
        std::vector<ggml_tensor*> ww;
        auto mat = [&](int in, int out, int e = 1) {
            ggml_tensor* t = ggml_new_tensor_3d(wc, GGML_TYPE_Q8_0, in, out, e);
            ww.push_back(t);
            return t;
        };
        auto val = [&](int in, int out = 1) {
            ggml_tensor* t = ggml_new_tensor_2d(wc, GGML_TYPE_F32, in, out);
            ww.push_back(t);
            return t;
        };
        ggml_tensor *proj = mat(H, H * C), *bias = val(H * C), *emb = mat(H, V, C), *maskw = val(H), *n1 = val(H);
        ggml_tensor *wq = mat(H, D * N), *wk = mat(H, D * K), *wv = mat(H, D * K), *wo = mat(D * N, H);
        ggml_tensor *qn = val(D), *kn = val(D), *n2 = val(H), *up = mat(H, F), *gate = mat(H, F), *down = mat(F, H);
        ggml_tensor *norm = val(H), *hn = val(H, C), *back1 = val(H, V * C);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wc, be);
        ASSERT_TRUE(wbuf != nullptr);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        XorShift rng;
        rng.s = 0xD3974F02ULL;
        for (ggml_tensor* t : ww) {
            const size_t count = static_cast<size_t>(ggml_nelements(t));
            std::vector<float> data(count);
            for (float& f : data) {
                const float u = rng.f32(-1.0f, 1.0f);
                if (t == back1) f = 1.0f;
                else if (t == bias) f = u * 0.025f;
                else if (t == maskw) f = u * 0.4f;
                else if (t->type == GGML_TYPE_F32) f = 1.0f + u * 0.1f;
                else f = 1.45f * u / std::sqrt(static_cast<float>(t->ne[0]));
            }
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(t, data.data(), 0, count * sizeof(float));
            } else {
                std::vector<uint8_t> qbuf(ggml_nbytes(t));
                ASSERT_EQ(ggml_quantize_chunk(t->type, data.data(), qbuf.data(), 0,
                                              count / static_cast<size_t>(t->ne[0]), t->ne[0], nullptr),
                          qbuf.size());
                ggml_backend_tensor_set(t, qbuf.data(), 0, qbuf.size());
            }
        }

        std::vector<std::vector<float>> outs;
        for (const std::string& mode : modes) {
            if (mode == "inplace_neg") {
                std::vector<uint8_t> umeta(2u << 20, 0);
                ggml_context* uctx = ggml_init({umeta.size(), umeta.data(), true});
                ggml_tensor* neg = ggml_scale_inplace(uctx, hn, -1.0f);
                ggml_cgraph* ug = ggml_new_graph_custom(uctx, 64, false);
                ggml_build_forward_expand(ug, neg);
                if (!neg->buffer) ASSERT_EQ(ggml_backend_view_init(neg), GGML_STATUS_SUCCESS);
                ASSERT_EQ(ggml_backend_graph_compute(be, ug), GGML_STATUS_SUCCESS);
                ggml_free(uctx);
            }
            std::vector<uint8_t> gmeta(8u << 20, 0);
            ggml_context* ctx = ggml_init({gmeta.size(), gmeta.data(), true});
            ggml_tensor* hs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 1);
            ggml_tensor* ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, C);
            const bool gen_pos = (mode == "upstream");
            ggml_tensor* pos = gen_pos ? ggml_cast(ctx, ggml_arange(ctx, 0.0f, static_cast<float>(C), 1.0f), GGML_TYPE_I32)
                                       : ggml_new_tensor_1d(ctx, GGML_TYPE_I32, C);
            ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, C);
            for (ggml_tensor* t : {hs, ids, mask}) ggml_set_input(t);
            if (!gen_pos) ggml_set_input(pos);

            auto mm = [&](ggml_tensor* w, ggml_tensor* x) { return ggml_mul_mat(ctx, w, x); };
            auto mul = [&](ggml_tensor* x, ggml_tensor* w) { return ggml_mul(ctx, x, w); };
            auto add = [&](ggml_tensor* x, ggml_tensor* y) { return ggml_add(ctx, x, y); };
            auto rn = [&](ggml_tensor* x, ggml_tensor* w) { return mul(ggml_rms_norm(ctx, x, 1e-5f), w); };
            auto perm = [&](ggml_tensor* t) { return ggml_permute(ctx, t, 0, 2, 1, 3); };

            ggml_tensor* tokens = ggml_reshape_2d(ctx, ggml_get_rows(ctx, emb, ids), H, C);
            ggml_tensor* fill = ggml_repeat(ctx, maskw, tokens);
            ggml_tensor* inv = ggml_scale_bias(ctx, mask, -1.0f, 1.0f);
            ggml_tensor* m_tok = (mode == "broadcast") ? ggml_reshape_2d(ctx, mask, C, 1) : mask;
            ggml_tensor* m_inv = (mode == "inv_axis") ? ggml_reshape_2d(ctx, inv, C, 1) : inv;
            ggml_tensor* input = add(ggml_reshape_2d(ctx, add(mm(proj, hs), bias), H, C),
                                     add(mul(tokens, m_tok), mul(fill, m_inv)));
            ggml_tensor* ln = (mode == "norm_axis")
                                  ? mul(ggml_reshape_2d(ctx, ggml_rms_norm(ctx, ggml_reshape_2d(ctx, input, H / 2, 2 * C), 1e-5f), H, C), n1)
                                  : rn(input, n1);
            auto qp = [&](ggml_tensor* w, ggml_tensor* nw, int nh) {
                ggml_tensor* x = rn(ggml_reshape_3d(ctx, mm(w, ln), D, nh, C), nw);
                return ggml_rope_ext(ctx, x, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 512, 10000, 1, 0, 1, 32, 1);
            };
            auto reorder = [&](ggml_tensor* x, int nh, int first) {
                ggml_tensor* y = ggml_reshape_4d(ctx, x, first, 8, D / (8 * first), nh * C);
                ggml_tensor* z = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
                return ggml_reshape_3d(ctx, z, D, nh, C);
            };
            ggml_tensor* q = qp(wq, qn, N);
            ggml_tensor* k = qp(wk, kn, K);
            ggml_tensor* v = ggml_reshape_3d(ctx, mm(wv, ln), D, K, C);
            if (mode == "q_inner") q = reorder(q, N, 2);
            if (mode == "k_inner") k = reorder(k, K, 2);
            if (mode == "v_inner") v = reorder(v, K, 2);
            if (mode == "v_control") v = reorder(v, K, 1);
            ggml_tensor* qa = (mode == "q_axes") ? q : perm(q);
            ggml_tensor* ka = (mode == "k_axes") ? ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F16), D, C, K)
                                                 : perm(ggml_cast(ctx, k, GGML_TYPE_F16));
            ggml_tensor* va = (mode == "v_axes") ? ggml_reshape_3d(ctx, ggml_cast(ctx, v, GGML_TYPE_F16), D, C, K)
                                                 : perm(ggml_cast(ctx, v, GGML_TYPE_F16));
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, qa, ka, va, nullptr, 1.0f / std::sqrt(static_cast<float>(D)), 0, 0);
            ggml_tensor* mid = add(input, mm(wo, ggml_reshape_2d(ctx, fa, H, C)));
            ggml_tensor* n = rn(mid, n2);
            ggml_tensor* out = add(mid, mm(down, ggml_swiglu_split(ctx, mm(gate, n), mm(up, n))));
            ggml_tensor* z = rn(rn(out, norm), hn);
            ggml_tensor* logits = mm(emb, ggml_reshape_3d(ctx, z, H, 1, C));
            if (mode == "upstream") logits = ggml_reshape_2d(ctx, logits, V, C);

            ggml_cgraph* g = ggml_new_graph_custom(ctx, 256, false);
            ggml_set_output(logits);
            ggml_build_forward_expand(g, logits);
            ggml_tensor* fb = nullptr;
            if (mode == "upstream") {
                ggml_tensor* tbl = ggml_reshape_3d(ctx, back1, H, V, C);
                ggml_tensor* gathered = ggml_reshape_2d(ctx, ggml_get_rows(ctx, tbl, ids), H, C);
                fb = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, gathered))), H, 1);
                ggml_set_output(fb);
                ggml_build_forward_expand(g, fb);
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ASSERT_TRUE(buf != nullptr);
            ggml_backend_buffer_clear(buf, 0);
            std::vector<float> xv(H), mv(C);
            std::vector<int32_t> iv(C), pv(C);
            for (int i = 0; i < H; ++i) xv[i] = 0.2f * std::sin(i * 0.538f);
            for (int i = 0; i < C; ++i) { iv[i] = (1 + 9 * i) % V; pv[i] = i; mv[i] = static_cast<float>(i % 2); }
            ggml_backend_tensor_set(hs, xv.data(), 0, xv.size() * sizeof(float));
            ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
            if (!gen_pos) ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(int32_t));
            ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * sizeof(float));

            ASSERT_EQ(ggml_backend_graph_compute(be, g), GGML_STATUS_SUCCESS);
            std::vector<float> res(V * C);
            ggml_backend_tensor_get(logits, res.data(), 0, res.size() * sizeof(float));
            outs.push_back(std::move(res));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        ggml_backend_buffer_free(wbuf);
        ggml_free(wc);
        ggml_backend_free(be);
        return outs;
    };

    const std::vector<std::string> modes = {
        "base", "upstream", "broadcast", "inv_axis", "q_axes", "k_axes", "v_axes",
        "q_inner", "k_inner", "v_inner", "v_control", "norm_axis", "inplace_neg"
    };
    auto cpu_res = run_depth_suite(false, modes);
    auto npu_res = run_depth_suite(true, modes);
    for (size_t i = 0; i < modes.size(); ++i) {
        float me = 0.0f;
        const double cos = cosine_sim(cpu_res[i], npu_res[i], me);
        ASSERT_TRUE(cos >= 0.999);
    }
    // In-place negation of head_norm_w must flip output sign relative to base.
    float me_diff = 0.0f;
    ASSERT_TRUE(cosine_sim(npu_res.front(), npu_res.back(), me_diff) < -0.99);
}

TEST_CASE(audio_codec_repeat_axis_bcx_stride_and_inplace) {
    ggml_backend_reg_t reg = ggml_backend_load(g_plugin_path.c_str());
    ASSERT_TRUE(reg != nullptr);
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ASSERT_TRUE(dev != nullptr);

    constexpr int H = 256, D = 64, N = 4, K = 2, F = 512, V = 128;
    constexpr int C = 4, L = 8, DW = 3, O = 130, Q = 128, KV = D * K, P = 16;

    auto run_codec_suite = [&](bool use_npu, const std::vector<std::string>& modes) {
        ggml_backend_t be = use_npu ? ggml_backend_dev_init(dev, nullptr) : ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr);
        if (!use_npu) ggml_backend_cpu_set_n_threads(be, 1);

        std::vector<uint8_t> wmeta(4u << 20, 0);
        ggml_context* wc = ggml_init({wmeta.size(), wmeta.data(), true});
        std::vector<ggml_tensor*> ww;
        auto mat = [&](int in, int out) {
            ggml_tensor* t = ggml_new_tensor_2d(wc, GGML_TYPE_Q8_0, in, out);
            ww.push_back(t);
            return t;
        };
        auto val = [&](int in, int out = 1) {
            ggml_tensor* t = ggml_new_tensor_2d(wc, GGML_TYPE_F32, in, out);
            ww.push_back(t);
            return t;
        };
        ggml_tensor *tab = val(L, V), *qm = mat(C * L, Q), *qb = val(Q), *proj = mat(Q, H), *bias = val(H);
        ggml_tensor *nc = val(H), *pw = mat(H, H * 3), *dw = val(DW + 1, H), *pw2 = mat(H, H);
        ggml_tensor *nc2 = val(H), *upc = mat(H, F), *gatec = mat(H, F), *downc = mat(F, H);
        ggml_tensor *n1 = val(H), *wq = mat(H, D * N), *wk = mat(H, D * K), *wv = mat(H, D * K), *wo = mat(D * N, H);
        ggml_tensor *qn = val(D), *kn = val(D), *n2 = val(H), *up = mat(H, F), *gate = mat(H, F), *down = mat(F, H);
        ggml_tensor *norm = val(H), *opf = mat(H, O), *ob = val(O);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wc, be);
        ASSERT_TRUE(wbuf != nullptr);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        XorShift rng;
        rng.s = 0xC0DEC48ULL;
        for (ggml_tensor* t : ww) {
            const size_t count = static_cast<size_t>(ggml_nelements(t));
            std::vector<float> data(count);
            for (float& f : data) {
                const float u = rng.f32(-1.0f, 1.0f);
                if (t == tab) f = u;
                else if (t == bias || t == qb || t == ob) f = u * 0.025f;
                else if (t == dw) f = u * 0.43f;
                else if (t->type == GGML_TYPE_F32) f = 1.0f + u * 0.1f;
                else f = 1.25f * u / std::sqrt(static_cast<float>(t->ne[0]));
            }
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(t, data.data(), 0, count * sizeof(float));
            } else {
                std::vector<uint8_t> qbuf(ggml_nbytes(t));
                ASSERT_EQ(ggml_quantize_chunk(t->type, data.data(), qbuf.data(), 0,
                                              count / static_cast<size_t>(t->ne[0]), t->ne[0], nullptr),
                          qbuf.size());
                ggml_backend_tensor_set(t, qbuf.data(), 0, qbuf.size());
            }
        }

        std::vector<float> k0(P * KV), v0(P * KV), d0(DW * H);
        for (auto* vec : {&k0, &v0, &d0}) {
            for (size_t i = 0; i < vec->size(); ++i) (*vec)[i] = 0.25f * std::sin(static_cast<float>(i) * 0.07f);
        }

        std::vector<std::vector<float>> outs;
        for (const std::string& mode : modes) {
            if (mode == "inplace_neg") {
                std::vector<uint8_t> umeta(2u << 20, 0);
                ggml_context* uctx = ggml_init({umeta.size(), umeta.data(), true});
                ggml_tensor* neg = ggml_scale_inplace(uctx, norm, -1.0f);
                ggml_cgraph* ug = ggml_new_graph_custom(uctx, 64, false);
                ggml_build_forward_expand(ug, neg);
                if (!neg->buffer) ASSERT_EQ(ggml_backend_view_init(neg), GGML_STATUS_SUCCESS);
                ASSERT_EQ(ggml_backend_graph_compute(be, ug), GGML_STATUS_SUCCESS);
                ggml_free(uctx);
            }
            constexpr int M = 2, S = 4;
            std::vector<uint8_t> gmeta(8u << 20, 0);
            ggml_context* ctx = ggml_init({gmeta.size(), gmeta.data(), true});
            ggml_tensor* ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M * C);
            ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
            ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, P + S, S);
            ggml_tensor* pi = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
            ggml_tensor* ki = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, KV, P);
            ggml_tensor* vi = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, KV, P);
            ggml_tensor* ci = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, DW, H);
            for (ggml_tensor* t : {ids, pos, mask, pi, ki, vi, ci}) ggml_set_input(t);

            auto mm = [&](ggml_tensor* w, ggml_tensor* x) { return ggml_mul_mat(ctx, w, x); };
            auto rn = [&](ggml_tensor* x, ggml_tensor* w) { return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-5f), w); };
            auto rs = [&](ggml_tensor* t, int ne0, int ne1) { return ggml_reshape_2d(ctx, t, ne0, ne1); };
            auto perm = [&](ggml_tensor* t) { return ggml_permute(ctx, t, 0, 2, 1, 3); };

            ggml_tensor* fs = rs(ggml_get_rows(ctx, tab, ids), L * C, M);
            ggml_tensor* x = ggml_add(ctx, mm(proj, ggml_add(ctx, mm(qm, fs), qb)), bias);
            ggml_tensor* rep_src = (mode == "2time") ? ggml_reshape_3d(ctx, x, H, M, 1)
                                                     : ggml_reshape_3d(ctx, x, H, 1, M);
            ggml_tensor* input = rs(ggml_repeat_4d(ctx, rep_src, H, 2, M, 1), H, S);
            ggml_tensor* bcx = mm(pw, rn(input, nc));
            const size_t sl_nb1 = (mode == "2stride") ? static_cast<size_t>(H) * sizeof(float) : bcx->nb[1];
            auto sl = [&](int i) { return ggml_view_2d(ctx, bcx, H, S, sl_nb1, static_cast<size_t>(i * H) * sizeof(float)); };
            ggml_tensor* bx = ggml_cont(ctx, ggml_transpose(ctx, ggml_mul(ctx, sl(0), sl(2))));
            ggml_tensor* cc = ggml_concat(ctx, ci, bx, 0);
            ggml_tensor* conv = ggml_ssm_conv(ctx, ggml_reshape_3d(ctx, cc, S + DW, H, 1), dw);
            ggml_tensor* midc = ggml_add(ctx, input, mm(pw2, ggml_mul(ctx, sl(1), rs(conv, H, S))));
            ggml_tensor* n = rn(midc, nc2);
            ggml_tensor* sc = ggml_add(ctx, midc, mm(downc, ggml_swiglu_split(ctx, mm(gatec, n), mm(upc, n))));
            ggml_tensor* ln = rn(sc, n1);
            auto qp = [&](ggml_tensor* w, ggml_tensor* nw, int nh) {
                ggml_tensor* r = rn(ggml_reshape_3d(ctx, mm(w, ln), D, nh, S), nw);
                return ggml_rope_ext(ctx, r, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 10000, 1, 0, 1, 0, 0);
            };
            ggml_tensor* q = qp(wq, qn, N);
            ggml_tensor* k = rs(qp(wk, kn, K), KV, S);
            ggml_tensor* v = mm(wv, ln);
            ggml_tensor* kc = ggml_concat(ctx, ki, k, 1);
            ggml_tensor* vc = ggml_concat(ctx, vi, v, 1);
            auto interior = [&](ggml_tensor* a, int nh, int ns, int first) {
                ggml_tensor* v0 = ggml_reshape_4d(ctx, a, first, 8, D / (8 * first), nh * ns);
                ggml_tensor* v1 = ggml_cont(ctx, ggml_permute(ctx, v0, 0, 2, 1, 3));
                return ggml_reshape_3d(ctx, v1, D, nh, ns);
            };
            ggml_tensor* qa = (mode == "2qinner") ? interior(q, N, S, 2) : q;
            ggml_tensor* ka = (mode == "2kinner") ? interior(kc, K, P + S, 2) : kc;
            ggml_tensor* va = (mode == "2vinner") ? interior(vc, K, P + S, 2)
                                                  : ((mode == "2vcontrol") ? interior(vc, K, P + S, 1) : vc);
            auto f16 = [&](ggml_tensor* t) { return perm(ggml_cast(ctx, ggml_reshape_3d(ctx, t, D, K, P + S), GGML_TYPE_F16)); };
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, perm(qa), f16(ka), f16(va), mask, 1.0f / std::sqrt(static_cast<float>(D)), 0, 0);
            ggml_tensor* mid = ggml_add(ctx, sc, mm(wo, rs(fa, H, S)));
            n = rn(mid, n2);
            ggml_tensor* out = ggml_add(ctx, mid, mm(down, ggml_swiglu_split(ctx, mm(gate, n), mm(up, n))));
            ggml_tensor* y = ggml_add(ctx, mm(opf, rn(out, norm)), ob);
            ggml_tensor* po = ggml_scale_bias(ctx, pi, 1.0f, static_cast<float>(S));
            ggml_tensor* co = ggml_cont(ctx, ggml_view_2d(ctx, cc, DW, H, cc->nb[1], static_cast<size_t>(S) * cc->nb[0]));
            ggml_tensor* ko = ggml_cont(ctx, ggml_view_2d(ctx, kc, KV, P, kc->nb[1], static_cast<size_t>(S) * kc->nb[1]));
            ggml_tensor* vo = ggml_cont(ctx, ggml_view_2d(ctx, vc, KV, P, vc->nb[1], static_cast<size_t>(S) * vc->nb[1]));

            ggml_cgraph* g = ggml_new_graph_custom(ctx, 384, false);
            for (ggml_tensor* t : {po, co, ko, vo, y}) {
                ggml_set_output(t);
                ggml_build_forward_expand(g, t);
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ASSERT_TRUE(buf != nullptr);
            ggml_backend_buffer_clear(buf, 0);
            std::vector<int32_t> iv(M * C), pv(S);
            std::vector<ggml_fp16_t> mv((P + S) * S);
            float posin = 64.0f;
            for (int i = 0; i < M * C; ++i) iv[i] = (13 * i + 69) % V;
            for (int i = 0; i < S; ++i) {
                pv[i] = 64 + i;
                for (int j = 0; j < P + S; ++j) mv[i * (P + S) + j] = ggml_fp32_to_fp16((j >= i && j <= P + i) ? 0.0f : -INFINITY);
            }
            ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
            ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(int32_t));
            ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(pi, &posin, 0, sizeof(float));
            ggml_backend_tensor_set(ki, k0.data(), 0, k0.size() * sizeof(float));
            ggml_backend_tensor_set(vi, v0.data(), 0, v0.size() * sizeof(float));
            ggml_backend_tensor_set(ci, d0.data(), 0, d0.size() * sizeof(float));

            ASSERT_EQ(ggml_backend_graph_compute(be, g), GGML_STATUS_SUCCESS);
            std::vector<float> flat;
            auto append_out = [&](ggml_tensor* t) {
                const size_t n_el = static_cast<size_t>(ggml_nelements(t));
                const size_t base = flat.size();
                flat.resize(base + n_el);
                ggml_backend_tensor_get(t, flat.data() + base, 0, n_el * sizeof(float));
            };
            append_out(po); append_out(co); append_out(ko); append_out(vo); append_out(y);
            outs.push_back(std::move(flat));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        ggml_backend_buffer_free(wbuf);
        ggml_free(wc);
        ggml_backend_free(be);
        return outs;
    };

    const std::vector<std::string> modes = {
        "2", "2time", "2stride", "2qinner", "2kinner", "2vinner", "2vcontrol", "inplace_neg"
    };
    auto cpu_res = run_codec_suite(false, modes);
    auto npu_res = run_codec_suite(true, modes);
    for (size_t i = 0; i < modes.size(); ++i) {
        float me = 0.0f;
        const double cos = cosine_sim(cpu_res[i], npu_res[i], me);
        if (cos < 0.999) {
            std::fprintf(stderr, "  [diag] codec mode=%s cos=%.6f maxerr=%.6f\n", modes[i].c_str(), cos, me);
        }
        ASSERT_TRUE(cos >= 0.999);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <path/to/libggml-cv84x6.so>\n", argv[0]);
        return 1;
    }
    g_plugin_path = argv[1];
    return test_fw::run_all("test_omni_pipeline_ops");
}
