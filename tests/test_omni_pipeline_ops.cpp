#include "cv84x6/ggml_graph_plan.hpp"
#include "cv84x6/types.hpp"
#include "test_framework.hpp"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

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

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <path/to/libggml-cv84x6.so>\n", argv[0]);
        return 1;
    }
    g_plugin_path = argv[1];
    return test_fw::run_all("test_omni_pipeline_ops");
}
