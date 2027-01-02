#include "cv84x6/jit_diffusion_2d.hpp"
#include "cv84x6/types.hpp"
#include "test_framework.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unistd.h>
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
    uint64_t s = 0x5D2D432198765431ULL;
    uint64_t next() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    float f32(float lo = -1.0f, float hi = 1.0f) {
        double u = static_cast<double>(next() >> 11) / static_cast<double>(1ULL << 53);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

std::vector<float> rand_vec(XorShift& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.f32(lo, hi);
    return v;
}

void assert_close(const std::vector<float>& ref, const std::vector<float>& got, float tol, const char* tag) {
    ASSERT_EQ(ref.size(), got.size());
    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i]));
        float e = std::fabs(ref[i] - got[i]);
        if (e > max_err) max_err = e;
    }
    if (max_err > tol) {
        std::fprintf(stderr, "[FAIL %s] max_err=%g > tol=%g\n", tag, max_err, tol);
    }
    ASSERT_TRUE(max_err <= tol);
}

void assert_close_bf16_rel(const std::vector<float>& ref, const std::vector<float>& got,
                           float atol, float rtol, double min_cos, const char* tag) {
    ASSERT_EQ(ref.size(), got.size());
    float worst_excess = 0.0f;
    size_t worst_idx = 0;
    double dot = 0.0, n_ref = 0.0, n_got = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i]));
        const float err = std::fabs(ref[i] - got[i]);
        const float limit = atol + rtol * std::fabs(ref[i]);
        if (err - limit > worst_excess) {
            worst_excess = err - limit;
            worst_idx = i;
        }
        dot += static_cast<double>(ref[i]) * static_cast<double>(got[i]);
        n_ref += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        n_got += static_cast<double>(got[i]) * static_cast<double>(got[i]);
    }
    const double denom = std::sqrt(n_ref * n_got);
    const double cos_sim = (denom > 0.0) ? (dot / denom) : 1.0;
    if (worst_excess > 0.0f || cos_sim < min_cos) {
        std::fprintf(stderr,
                     "[FAIL %s] idx=%zu ref=%g got=%g err=%g limit=%g cos=%.6f (min=%.6f)\n",
                     tag, worst_idx, ref[worst_idx], got[worst_idx],
                     std::fabs(ref[worst_idx] - got[worst_idx]),
                     atol + rtol * std::fabs(ref[worst_idx]), cos_sim, min_cos);
    }
    ASSERT_TRUE(worst_excess <= 0.0f);
    ASSERT_TRUE(cos_sim >= min_cos);
}

void run_graph_and_read(ggml_backend_dev_t dev, ggml_context* ctx, ggml_tensor* out,
                        const std::vector<std::pair<ggml_tensor*, std::vector<float>>>& f32_inputs,
                        const std::vector<std::pair<ggml_tensor*, std::vector<ggml_fp16_t>>>& f16_inputs,
                        std::vector<float>& out_vals,
                        const std::vector<std::pair<ggml_tensor*, std::vector<int32_t>>>& i32_inputs = {}) {
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ASSERT_TRUE(backend != nullptr);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ASSERT_TRUE(buf != nullptr);

    for (const auto& kv : f32_inputs) {
        ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size() * sizeof(float));
    }
    for (const auto& kv : f16_inputs) {
        ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size() * sizeof(ggml_fp16_t));
    }
    for (const auto& kv : i32_inputs) {
        ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size() * sizeof(int32_t));
    }

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(gf, out);
    ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);

    out_vals.resize(static_cast<size_t>(ggml_nelements(out)));
    ggml_backend_tensor_get(out, out_vals.data(), 0, out_vals.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
}

} // namespace

TEST_CASE(sd_supports_op_and_offload_matrix) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    std::vector<uint8_t> mem(8 * 1024 * 1024, 0);
    ggml_init_params p{mem.size(), mem.data(), true};
    ggml_context* ctx = ggml_init(p);

    ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 8, 8, 32, 1);
    ggml_tensor* gn = ggml_group_norm(ctx, x, 8, 1e-6f);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, gn));

    ggml_tensor* w16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 32, 32);
    ggml_tensor* c_im2col = ggml_conv_2d(ctx, w16, x, 1, 1, 1, 1, 1, 1);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, c_im2col));
    // Verify the inner MUL_MAT(reshape(IM2COL), reshape(F16_weight)) is supported!
    ggml_tensor* i2c = ggml_im2col(ctx, w16, x, 1, 1, 1, 1, 1, 1, true, GGML_TYPE_F16);
    ggml_tensor* mm_f16w = ggml_mul_mat(ctx,
                                        ggml_reshape_2d(ctx, i2c, i2c->ne[0], i2c->ne[1] * i2c->ne[2]),
                                        ggml_reshape_2d(ctx, w16, 3 * 3 * 32, 32));
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, mm_f16w));

    ggml_tensor* c_dir = ggml_conv_2d_direct(ctx, w16, x, 1, 1, 1, 1, 1, 1);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, c_dir));

    ggml_tensor* up_n = ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST);
    ggml_tensor* up_b = ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_BILINEAR);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, up_n));
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, up_b));

    ggml_tensor* ts = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
    ggml_tensor* te = ggml_timestep_embedding(ctx, ts, 64, 10000);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, te));

    ggml_tensor* ar = ggml_arange(ctx, 0.0f, 16.0f, 1.0f);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, ar));

    ggml_tensor* gq = ggml_gelu_quick(ctx, x);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, gq));

    ggml_tensor* cat2 = ggml_concat(ctx, x, x, 2);
    ggml_tensor* cat3 = ggml_concat(ctx, x, x, 3);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, cat2));
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, cat3));

    // 30-head DiT & 1-head VAE FLASH_ATTN_EXT
    ggml_tensor* q30 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 16, 30, 1);
    ggml_tensor* k30 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 16, 30, 1);
    ggml_tensor* v30 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 16, 30, 1);
    ggml_tensor* fa30 = ggml_flash_attn_ext(ctx, q30, k30, v30, nullptr, 0.125f, 0.0f, 0.0f);
    ASSERT_TRUE(ggml_backend_dev_supports_op(dev, fa30));

    ggml_free(ctx);
}

TEST_CASE(sd_weight_lifetime_across_backend_instances) {
    using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    auto dev = load_cv84x6_dev();
    Backend survivor{ggml_backend_dev_init(dev, nullptr), ggml_backend_free};
    ASSERT_TRUE(survivor);

    // Reuse the graph arena and the same shape with opposite weights.
    // A stale pack would return the previous sign for every nonzero element.
    std::vector<uint8_t> arena(2 * 1024 * 1024);
    for (float sign : {1.0f, -1.0f, 1.0f}) {
        Backend owner{ggml_backend_dev_init(dev, nullptr), ggml_backend_free};
        ASSERT_TRUE(owner);
        Context ctx{ggml_init({arena.size(), arena.data(), true}), ggml_free};
        ASSERT_TRUE(ctx);
        constexpr int channels = 16;
        auto* x = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 4, 3, channels, 1);
        auto* w = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, 1, 1, channels, channels);
        auto* y = ggml_conv_2d_direct(ctx.get(), w, x, 1, 1, 0, 0, 1, 1);
        auto* graph = ggml_new_graph_custom(ctx.get(), 64, false);
        ggml_build_forward_expand(graph, y);
        Buffer buf{ggml_backend_alloc_ctx_tensors(ctx.get(), owner.get()), ggml_backend_buffer_free};
        ASSERT_TRUE(buf);
        std::vector<ggml_fp16_t> weights(channels * channels, ggml_fp32_to_fp16(0.0f));
        for (int c = 0; c < channels; ++c) weights[c * channels + c] = ggml_fp32_to_fp16(sign);
        ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));

        auto check = [&](ggml_backend_t backend, int shift) {
            std::vector<float> values(ggml_nelements(x)), result(ggml_nelements(y));
            for (size_t i = 0; i < values.size(); ++i) values[i] = float(int(i % 17) - shift);
            ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
            ASSERT_EQ(ggml_backend_graph_compute(backend, graph), GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
            ASSERT_EQ(result.size(), values.size());
            for (size_t i = 0; i < values.size(); ++i) ASSERT_EQ(result[i], sign * values[i]);
        };
        check(owner.get(), 1);
        check(survivor.get(), 3);
        owner.reset();
        check(survivor.get(), 5);
        // Freeing the shared buffer must invalidate the survivor's pack.
        buf.reset();
    }
}

TEST_CASE(sd_graph_conv2d_groupnorm_upsample_resnet_e2e) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
    ggml_init_params p{mem.size(), mem.data(), true};
    ggml_context* ctx = ggml_init(p);

    const uint32_t IC = 16, OC = 32, H = 6, W = 6, G = 8;
    ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, IC, 1);
    ggml_tensor* gn1_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, IC);
    ggml_tensor* gn1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, IC);
    ggml_tensor* c1_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, IC, OC);
    ggml_tensor* c1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);
    ggml_tensor* temb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);
    ggml_tensor* gn2_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);
    ggml_tensor* gn2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);
    ggml_tensor* c2_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, OC, OC);
    ggml_tensor* c2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);
    ggml_tensor* sc_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 1, 1, IC, OC);
    ggml_tensor* sc_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);

    // ResNet2D block (same topology as stable-diffusion.cpp UNet / VAE) + Nearest 2x Upsample
    ggml_tensor* h = ggml_group_norm(ctx, x, G, 1e-6f);
    h = ggml_mul(ctx, h, ggml_reshape_4d(ctx, gn1_w, 1, 1, IC, 1));
    h = ggml_add(ctx, h, ggml_reshape_4d(ctx, gn1_b, 1, 1, IC, 1));
    h = ggml_silu(ctx, h);
    h = ggml_conv_2d(ctx, c1_w, h, 1, 1, 1, 1, 1, 1);
    h = ggml_add(ctx, h, ggml_reshape_4d(ctx, c1_b, 1, 1, OC, 1));
    h = ggml_add(ctx, h, ggml_reshape_4d(ctx, temb, 1, 1, OC, 1));

    h = ggml_group_norm(ctx, h, G, 1e-6f);
    h = ggml_mul(ctx, h, ggml_reshape_4d(ctx, gn2_w, 1, 1, OC, 1));
    h = ggml_add(ctx, h, ggml_reshape_4d(ctx, gn2_b, 1, 1, OC, 1));
    h = ggml_silu(ctx, h);
    h = ggml_conv_2d(ctx, c2_w, h, 1, 1, 1, 1, 1, 1);
    h = ggml_add(ctx, h, ggml_reshape_4d(ctx, c2_b, 1, 1, OC, 1));

    ggml_tensor* skip = ggml_conv_2d_direct(ctx, sc_w, x, 1, 1, 0, 0, 1, 1);
    skip = ggml_add(ctx, skip, ggml_reshape_4d(ctx, sc_b, 1, 1, OC, 1));
    ggml_tensor* rn_out = ggml_add(ctx, h, skip);
    ggml_tensor* up_out = ggml_upscale(ctx, rn_out, 2, GGML_SCALE_MODE_NEAREST);

    auto xv = rand_vec(rng, IC * H * W, -1.0f, 1.0f);
    auto g1w = rand_vec(rng, IC, 0.5f, 1.5f), g1b = rand_vec(rng, IC, -0.2f, 0.2f);
    auto g2w = rand_vec(rng, OC, 0.5f, 1.5f), g2b = rand_vec(rng, OC, -0.2f, 0.2f);
    auto b1 = rand_vec(rng, OC, -0.2f, 0.2f), b2 = rand_vec(rng, OC, -0.2f, 0.2f);
    auto tb = rand_vec(rng, OC, -0.2f, 0.2f), sb = rand_vec(rng, OC, -0.2f, 0.2f);

    auto make_f16_and_f32 = [&](size_t n) {
        auto vf = rand_vec(rng, n, -0.2f, 0.2f);
        std::vector<ggml_fp16_t> vh(n);
        for (size_t i = 0; i < n; ++i) {
            vh[i] = ggml_fp32_to_fp16(vf[i]);
            vf[i] = ggml_fp16_to_fp32(vh[i]);
        }
        return std::make_pair(vf, vh);
    };
    auto [c1wf, c1wh] = make_f16_and_f32(3 * 3 * IC * OC);
    auto [c2wf, c2wh] = make_f16_and_f32(3 * 3 * OC * OC);
    auto [scwf, scwh] = make_f16_and_f32(IC * OC);

    std::vector<float> got;
    run_graph_and_read(dev, ctx, up_out,
                       {{x, xv}, {gn1_w, g1w}, {gn1_b, g1b}, {c1_b, b1}, {temb, tb},
                        {gn2_w, g2w}, {gn2_b, g2b}, {c2_b, b2}, {sc_b, sb}},
                       {{c1_w, c1wh}, {c2_w, c2wh}, {sc_w, scwh}}, got);

    auto r1 = cpu_ref_groupnorm_2d(xv, g1w.data(), g1b.data(), 1, IC, H, W, G, 1e-6f, DiffusionActKind::Silu);
    auto r2 = cpu_ref_conv2d_nchw(r1, c1wf, b1.data(), 1, IC, H, W, OC, 3, 3, 1, 1, 1, 1, 1, 1);
    for (uint32_t c = 0; c < OC; ++c)
        for (uint32_t i = 0; i < H * W; ++i) r2[c * H * W + i] += tb[c];
    auto r3 = cpu_ref_groupnorm_2d(r2, g2w.data(), g2b.data(), 1, OC, H, W, G, 1e-6f, DiffusionActKind::Silu);
    auto r_skip = cpu_ref_conv2d_nchw(xv, scwf, sb.data(), 1, IC, H, W, OC, 1, 1, 1, 1, 0, 0, 0, 0);
    auto r4 = cpu_ref_conv2d_nchw(r3, c2wf, b2.data(), 1, OC, H, W, OC, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, r_skip.data());
    auto ref = cpu_ref_upsample_2d_nchw(r4, 1, OC, H, W, H * 2, W * 2, UpsampleMode2d::Nearest, false);

    assert_close(ref, got, 5e-2f, "resnet2d_plus_upsample");
    ggml_free(ctx);
}

TEST_CASE(sd_graph_dit_adaln_gated_res_and_aux_ops) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
    ggml_init_params p{mem.size(), mem.data(), true};
    ggml_context* ctx = ggml_init(p);

    const uint32_t H = 32, M = 8;
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M);
    ggml_tensor* scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* shift = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* gate = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

    // AdaLN-Zero (RMSNorm + (1+scale) + shift) -> Gated Residual with tanh(gate)
    ggml_tensor* nrm = ggml_rms_norm(ctx, x, 1e-6f);
    ggml_tensor* mod = ggml_add(ctx, ggml_add(ctx, nrm, ggml_mul(ctx, nrm, scale)), shift);
    ggml_tensor* out = ggml_add(ctx, x, ggml_mul(ctx, mod, ggml_tanh(ctx, gate)));

    auto xv = rand_vec(rng, M * H, -1.0f, 1.0f);
    auto scv = rand_vec(rng, H, -0.5f, 0.5f);
    auto shv = rand_vec(rng, H, -0.3f, 0.3f);
    auto gv = rand_vec(rng, H, -1.0f, 1.0f);

    std::vector<float> got;
    run_graph_and_read(dev, ctx, out, {{x, xv}, {scale, scv}, {shift, shv}, {gate, gv}}, {}, got);

    auto mod_ref = cpu_ref_adaln_zero(xv, nullptr, nullptr, scv.data(), shv.data(),
                                      M, H, DiffusionNormKind::RmsNorm, 1e-6f, false);
    auto ref = cpu_ref_gated_residual(xv, mod_ref, gv.data(), M, H, true, false);
    assert_close(ref, got, 5e-2f, "dit_adaln_gated_res");

    // 30-head DiT JointAttention (FLASH_ATTN_EXT, uneven 4-core split [8,8,7,7])
    {
        const uint32_t D = 64, S_q = 20, S_kv = 24, H_q = 30;
        ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, S_q, H_q, 1);
        ggml_tensor* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, S_kv, H_q, 1);
        ggml_tensor* v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, S_kv, H_q, 1);
        const float sc = 1.0f / std::sqrt(static_cast<float>(D));
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, q, k, v, nullptr, sc, 0.0f, 0.0f);

        auto qf = rand_vec(rng, static_cast<size_t>(H_q) * S_q * D, -1.0f, 1.0f);
        auto kf = rand_vec(rng, static_cast<size_t>(H_q) * S_kv * D, -1.0f, 1.0f);
        auto vf = rand_vec(rng, static_cast<size_t>(H_q) * S_kv * D, -1.0f, 1.0f);
        std::vector<ggml_fp16_t> kh(kf.size()), vh(vf.size());
        for (size_t i = 0; i < kf.size(); ++i) {
            kh[i] = ggml_fp32_to_fp16(kf[i]); kf[i] = ggml_fp16_to_fp32(kh[i]);
            vh[i] = ggml_fp32_to_fp16(vf[i]); vf[i] = ggml_fp16_to_fp32(vh[i]);
        }

        std::vector<float> fa_got;
        run_graph_and_read(dev, ctx, fa, {{q, qf}}, {{k, kh}, {v, vh}}, fa_got);

        // Convert head-major [H, S, D] -> token-major [S, H, D] for cpu_ref_joint_attention
        std::vector<float> q_tok(qf.size()), k_tok(kf.size()), v_tok(vf.size());
        for (uint32_t h = 0; h < H_q; ++h) {
            for (uint32_t s = 0; s < S_q; ++s)
                std::memcpy(q_tok.data() + (static_cast<size_t>(s) * H_q + h) * D,
                            qf.data() + (static_cast<size_t>(h) * S_q + s) * D, D * sizeof(float));
            for (uint32_t s = 0; s < S_kv; ++s) {
                std::memcpy(k_tok.data() + (static_cast<size_t>(s) * H_q + h) * D,
                            kf.data() + (static_cast<size_t>(h) * S_kv + s) * D, D * sizeof(float));
                std::memcpy(v_tok.data() + (static_cast<size_t>(s) * H_q + h) * D,
                            vf.data() + (static_cast<size_t>(h) * S_kv + s) * D, D * sizeof(float));
            }
        }
        auto fa_ref = cpu_ref_joint_attention(q_tok, k_tok, v_tok, S_q, S_kv, H_q, H_q, D, sc);
        assert_close(fa_ref, fa_got, 5e-2f, "dit_30head_flash_attn_ext");
    }

    // Auxiliary SD ops: TIMESTEP_EMBEDDING, ARANGE, GELU_QUICK, CONCAT dim=2
    ggml_tensor* ts = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
    ggml_tensor* te = ggml_timestep_embedding(ctx, ts, 16, 10000);
    std::vector<float> te_got;
    run_graph_and_read(dev, ctx, te, {{ts, {0.0f, 500.0f}}}, {}, te_got);
    ASSERT_EQ(te_got.size(), 32u);
    ASSERT_NEAR(te_got[0], 1.0f, 1e-5f); // cos(0) = 1
    ASSERT_NEAR(te_got[8], 0.0f, 1e-5f); // sin(0) = 0

    ggml_tensor* ar = ggml_arange(ctx, 2.0f, 10.0f, 2.0f);
    std::vector<float> ar_got;
    run_graph_and_read(dev, ctx, ar, {}, {}, ar_got);
    ASSERT_EQ(ar_got.size(), 4u);
    ASSERT_NEAR(ar_got[0], 2.0f, 1e-6f);
    ASSERT_NEAR(ar_got[3], 8.0f, 1e-6f);

    ggml_tensor* a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 3, 1);
    ggml_tensor* b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 5, 1);
    ggml_tensor* cat = ggml_concat(ctx, a, b, 2);
    std::vector<float> av(12, 1.5f), bv(20, -2.5f), cat_got;
    run_graph_and_read(dev, ctx, cat, {{a, av}, {b, bv}}, {}, cat_got);
    ASSERT_EQ(cat_got.size(), 32u);
    ASSERT_NEAR(cat_got[0], 1.5f, 1e-6f);
    ASSERT_NEAR(cat_got[11], 1.5f, 1e-6f);
    ASSERT_NEAR(cat_got[12], -2.5f, 1e-6f);
    ASSERT_NEAR(cat_got[31], -2.5f, 1e-6f);

    // GGML_OP_REPEAT (4D RoPE-style [1, 8, 6, 4] -> [2, 8, 6, 4]) & GGML_OP_SQRT
    ggml_tensor* r_src = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 8, 6, 4);
    ggml_tensor* r_tmpl = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 8, 6, 4);
    ggml_tensor* r_out = ggml_repeat(ctx, r_src, r_tmpl);
    std::vector<float> r_in(1u * 8u * 6u * 4u);
    for (size_t i = 0; i < r_in.size(); ++i) r_in[i] = static_cast<float>(i + 1) * 0.25f;
    std::vector<float> r_got;
    run_graph_and_read(dev, ctx, r_out, {{r_src, r_in}}, {}, r_got);
    ASSERT_EQ(r_got.size(), r_in.size() * 2u);
    for (size_t i = 0; i < r_in.size(); ++i) {
        ASSERT_NEAR(r_got[2 * i], r_in[i], 1e-6f);
        ASSERT_NEAR(r_got[2 * i + 1], r_in[i], 1e-6f);
    }

    ggml_tensor* sq_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor* sq_out = ggml_sqrt(ctx, sq_in);
    std::vector<float> sq_got;
    run_graph_and_read(dev, ctx, sq_out, {{sq_in, {1.0f, 4.0f, 9.0f, 16.0f}}}, {}, sq_got);
    ASSERT_EQ(sq_got.size(), 4u);
    ASSERT_NEAR(sq_got[0], 1.0f, 1e-6f);
    ASSERT_NEAR(sq_got[1], 2.0f, 1e-6f);
    ASSERT_NEAR(sq_got[2], 3.0f, 1e-6f);
    ASSERT_NEAR(sq_got[3], 4.0f, 1e-6f);

    // GGML_OP_ROPE (NEOX, freq_base=1e6, n_ctx_orig=40960) - verifies op_params[4..14] ABI alignment
    {
        const uint32_t D = 16, H = 2, S = 3;
        ggml_tensor* q_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, S, 1);
        ggml_tensor* pos_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        ggml_tensor* q_rot = ggml_rope_ext(ctx, q_in, pos_t, nullptr, D, GGML_ROPE_TYPE_NEOX,
                                           40960, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        std::vector<float> qv(D * H * S);
        for (size_t i = 0; i < qv.size(); ++i) qv[i] = std::sin(static_cast<float>(i) * 0.13f + 0.2f);
        std::vector<int32_t> pv = {0, 1, 2};
        std::vector<float> rot_got;
        run_graph_and_read(dev, ctx, q_rot, {{q_in, qv}}, {}, rot_got, {{pos_t, pv}});
        ASSERT_EQ(rot_got.size(), qv.size());
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t h = 0; h < H; ++h) {
                for (uint32_t p = 0; p < D / 2; ++p) {
                    const float freq = std::pow(1000000.0f, -2.0f * static_cast<float>(p) / static_cast<float>(D));
                    const float ang = static_cast<float>(pv[s]) * freq;
                    const float c = std::cos(ang), sn = std::sin(ang);
                    const size_t base = (static_cast<size_t>(s) * H + h) * D;
                    const float e0 = qv[base + p] * c - qv[base + D / 2 + p] * sn;
                    const float e1 = qv[base + p] * sn + qv[base + D / 2 + p] * c;
                    ASSERT_NEAR(rot_got[base + p], e0, 1e-4f);
                    ASSERT_NEAR(rot_got[base + D / 2 + p], e1, 1e-4f);
                }
            }
        }
    }

    ggml_free(ctx);
}

TEST_CASE(sd_p0_resnet2d_batch2_with_temb) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});

    const uint32_t N = 2, IC = 16, OC = 32, H = 6, W = 6, G = 8;
    ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, IC, N);
    ggml_tensor* gn1_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, IC);
    ggml_tensor* gn1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, IC);
    ggml_tensor* c1_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, IC, OC);
    ggml_tensor* c1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);
    ggml_tensor* temb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);
    ggml_tensor* gn2_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);
    ggml_tensor* gn2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);
    ggml_tensor* c2_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, OC, OC);
    ggml_tensor* c2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);
    ggml_tensor* sc_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 1, 1, IC, OC);
    ggml_tensor* sc_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);

    ggml_tensor* h = ggml_group_norm(ctx, x, G, 1e-6f);
    h = ggml_mul(ctx, h, ggml_reshape_4d(ctx, gn1_w, 1, 1, IC, 1));
    h = ggml_add(ctx, h, ggml_reshape_4d(ctx, gn1_b, 1, 1, IC, 1));
    h = ggml_silu(ctx, h);
    h = ggml_conv_2d_direct(ctx, c1_w, h, 1, 1, 1, 1, 1, 1);
    h = ggml_add(ctx, h, ggml_reshape_4d(ctx, c1_b, 1, 1, OC, 1));
    h = ggml_add(ctx, h, ggml_reshape_4d(ctx, temb, 1, 1, OC, 1));

    h = ggml_group_norm(ctx, h, G, 1e-6f);
    h = ggml_mul(ctx, h, ggml_reshape_4d(ctx, gn2_w, 1, 1, OC, 1));
    h = ggml_add(ctx, h, ggml_reshape_4d(ctx, gn2_b, 1, 1, OC, 1));
    h = ggml_silu(ctx, h);
    h = ggml_conv_2d_direct(ctx, c2_w, h, 1, 1, 1, 1, 1, 1);
    h = ggml_add(ctx, h, ggml_reshape_4d(ctx, c2_b, 1, 1, OC, 1));

    ggml_tensor* skip = ggml_conv_2d_direct(ctx, sc_w, x, 1, 1, 0, 0, 1, 1);
    skip = ggml_add(ctx, skip, ggml_reshape_4d(ctx, sc_b, 1, 1, OC, 1));
    ggml_tensor* rn_out = ggml_add(ctx, h, skip);

    auto xv = rand_vec(rng, N * IC * H * W, -1.0f, 1.0f);
    auto g1w = rand_vec(rng, IC, 0.5f, 1.5f), g1b = rand_vec(rng, IC, -0.2f, 0.2f);
    auto g2w = rand_vec(rng, OC, 0.5f, 1.5f), g2b = rand_vec(rng, OC, -0.2f, 0.2f);
    auto b1 = rand_vec(rng, OC, -0.2f, 0.2f), b2 = rand_vec(rng, OC, -0.2f, 0.2f);
    auto tb = rand_vec(rng, OC, -0.5f, 0.5f), sb = rand_vec(rng, OC, -0.2f, 0.2f);

    auto make_f16_and_f32 = [&](size_t n) {
        auto vf = rand_vec(rng, n, -0.2f, 0.2f);
        std::vector<ggml_fp16_t> vh(n);
        for (size_t i = 0; i < n; ++i) {
            vh[i] = ggml_fp32_to_fp16(vf[i]);
            vf[i] = ggml_fp16_to_fp32(vh[i]);
        }
        return std::make_pair(vf, vh);
    };
    auto [c1wf, c1wh] = make_f16_and_f32(3 * 3 * IC * OC);
    auto [c2wf, c2wh] = make_f16_and_f32(3 * 3 * OC * OC);
    auto [scwf, scwh] = make_f16_and_f32(IC * OC);

    std::vector<float> got;
    run_graph_and_read(dev, ctx, rn_out,
                       {{x, xv}, {gn1_w, g1w}, {gn1_b, g1b}, {c1_b, b1}, {temb, tb},
                        {gn2_w, g2w}, {gn2_b, g2b}, {c2_b, b2}, {sc_b, sb}},
                       {{c1_w, c1wh}, {c2_w, c2wh}, {sc_w, scwh}}, got);

    auto r1 = cpu_ref_groupnorm_2d(xv, g1w.data(), g1b.data(), N, IC, H, W, G, 1e-6f, DiffusionActKind::Silu);
    auto r2 = cpu_ref_conv2d_nchw(r1, c1wf, b1.data(), N, IC, H, W, OC, 3, 3, 1, 1, 1, 1, 1, 1);
    for (uint32_t n = 0; n < N; ++n)
        for (uint32_t c = 0; c < OC; ++c)
            for (uint32_t i = 0; i < H * W; ++i)
                r2[(n * OC + c) * H * W + i] += tb[c];
    auto r3 = cpu_ref_groupnorm_2d(r2, g2w.data(), g2b.data(), N, OC, H, W, G, 1e-6f, DiffusionActKind::Silu);
    auto r_skip = cpu_ref_conv2d_nchw(xv, scwf, sb.data(), N, IC, H, W, OC, 1, 1, 1, 1, 0, 0, 0, 0);
    auto ref = cpu_ref_conv2d_nchw(r3, c2wf, b2.data(), N, OC, H, W, OC, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, r_skip.data());

    assert_close(ref, got, 5e-2f, "resnet2d_batch2_temb");
    // Batch 0 and batch 1 must differ significantly (guards against N=1 truncation).
    float diff01 = 0.0f;
    const size_t batch_elems = static_cast<size_t>(OC) * H * W;
    for (size_t i = 0; i < batch_elems; ++i) diff01 = std::max(diff01, std::fabs(got[i] - got[batch_elems + i]));
    ASSERT_TRUE(diff01 > 0.1f);
    ggml_free(ctx);
}

TEST_CASE(sd_p0_auto_attn_probe_graph) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;
    constexpr int heads = 4, d_head = 64, seq_len = 64;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d_head));

    auto q_in = rand_vec(rng, static_cast<size_t>(d_head * heads) * seq_len, -0.5f, 0.5f);
    auto k_in = rand_vec(rng, static_cast<size_t>(d_head * heads) * seq_len, -0.5f, 0.5f);
    auto v_in = rand_vec(rng, static_cast<size_t>(d_head * heads) * seq_len, -0.5f, 0.5f);

    auto run_probe = [&](bool flash) {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        ggml_tensor* q0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_head * heads, seq_len, 1);
        ggml_tensor* k0 = ggml_dup_tensor(ctx, q0);
        ggml_tensor* v0 = ggml_dup_tensor(ctx, q0);

        ggml_tensor* q = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, q0, d_head, heads, seq_len, 1), 0, 2, 1, 3)), d_head, seq_len, heads);
        ggml_tensor* k = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, k0, d_head, heads, seq_len, 1), 0, 2, 1, 3)), d_head, seq_len, heads);
        ggml_tensor* v = ggml_reshape_4d(ctx, v0, d_head, heads, seq_len, 1);
        ggml_tensor* out = nullptr;
        if (flash) {
            ggml_tensor* kf = ggml_cast(ctx, k, GGML_TYPE_F16);
            ggml_tensor* vf = ggml_reshape_3d(ctx, ggml_cast(ctx, ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3)), GGML_TYPE_F16), d_head, seq_len, heads);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, q, kf, vf, nullptr, scale, 0.0f, 0.0f);
            out = ggml_reshape_3d(ctx, ggml_cont(ctx, fa), d_head * heads, seq_len, 1);
        } else {
            ggml_tensor* vp = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3)), seq_len, d_head, heads);
            ggml_tensor* kq = ggml_mul_mat(ctx, k, q);
            kq = ggml_scale_inplace(ctx, kq, scale);
            kq = ggml_soft_max_inplace(ctx, kq);
            ggml_tensor* kqv = ggml_mul_mat(ctx, vp, kq);
            kqv = ggml_permute(ctx, ggml_reshape_4d(ctx, kqv, d_head, seq_len, heads, 1), 0, 2, 1, 3);
            out = ggml_reshape_3d(ctx, ggml_cont(ctx, kqv), d_head * heads, seq_len, 1);
        }
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 256, false);
        ggml_build_forward_expand(gf, out);
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ASSERT_TRUE(ggml_backend_dev_supports_op(dev, ggml_graph_node(gf, i)));
        }
        std::vector<float> res;
        run_graph_and_read(dev, ctx, out, {{q0, q_in}, {k0, k_in}, {v0, v_in}}, {}, res);
        ggml_free(ctx);
        return res;
    };

    auto ref_out = run_probe(false);
    auto fa_out = run_probe(true);
    ASSERT_EQ(ref_out.size(), fa_out.size());
    for (size_t i = 0; i < ref_out.size(); ++i) {
        ASSERT_TRUE(std::isfinite(ref_out[i]) && std::isfinite(fa_out[i]));
        const float tol = 0.005f + 0.02f * std::fabs(ref_out[i]);
        ASSERT_TRUE(std::fabs(ref_out[i] - fa_out[i]) <= tol);
    }

    // Negative counterexamples: leaf 3D F32 weights and 4D F32 activations stay rejected.
    {
        std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        ggml_tensor* leaf3d = ggml_mul_mat(ctx,
            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 12, 4),
            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 8, 4));
        ASSERT_TRUE(!ggml_backend_dev_supports_op(dev, leaf3d));

        ggml_tensor* act4d_src = ggml_reshape_4d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 8, 4), 16, 8, 2, 2);
        ggml_tensor* act4d = ggml_mul_mat(ctx, act4d_src, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 4, 2, 2));
        ASSERT_TRUE(!ggml_backend_dev_supports_op(dev, act4d));
        ggml_free(ctx);
    }
}

TEST_CASE(sd_p0_linear_dq2_template_reuse_and_cgraph_cache) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ASSERT_TRUE(backend != nullptr);

    constexpr int K = 256, N = 64, M = 8;
    std::vector<float> x_vals(M * K);
    std::vector<float> w1_f32(N * K), w2_f32(N * K);
    for (size_t i = 0; i < x_vals.size(); ++i) x_vals[i] = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.1f;
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            w1_f32[static_cast<size_t>(n) * K + k] = (k == n) ? 1.0f : 0.0f;
            w2_f32[static_cast<size_t>(n) * K + k] = (k == n) ? -2.0f : ((k == n + 64) ? 0.5f : 0.0f);
        }
    }
    std::vector<uint8_t> w1_q(ggml_row_size(GGML_TYPE_Q4_K, K) * N);
    std::vector<uint8_t> w2_q(ggml_row_size(GGML_TYPE_Q4_K, K) * N);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, w1_f32.data(), w1_q.data(), 0, N, K, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, w2_f32.data(), w2_q.data(), 0, N, K, nullptr);

    std::vector<uint8_t> mem(8 * 1024 * 1024, 0);
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
    ggml_tensor* w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
    ggml_tensor* w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor* y1 = ggml_mul_mat(ctx, w1, x);
    ggml_tensor* y2 = ggml_mul_mat(ctx, w2, x);
    ggml_tensor* out = ggml_add(ctx, y1, ggml_scale(ctx, y2, 0.5f));

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ASSERT_TRUE(wbuf != nullptr);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(w1, w1_q.data(), 0, w1_q.size());
    ggml_backend_tensor_set(w2, w2_q.data(), 0, w2_q.size());
    ggml_backend_tensor_set(x, x_vals.data(), 0, x_vals.size() * sizeof(float));

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(gf, out);
    // Run twice to exercise both DQ2 template reuse (w1 & w2 share shape) and cgraph_sd_cache hit!
    for (int iter = 0; iter < 2; ++iter) {
        ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
        std::vector<float> got1(M * N), got2(M * N);
        ggml_backend_tensor_get(y1, got1.data(), 0, got1.size() * sizeof(float));
        ggml_backend_tensor_get(y2, got2.data(), 0, got2.size() * sizeof(float));
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                const float exp1 = x_vals[static_cast<size_t>(m) * K + n];
                const float exp2 = -2.0f * x_vals[static_cast<size_t>(m) * K + n] +
                                   0.5f * x_vals[static_cast<size_t>(m) * K + n + 64];
                ASSERT_NEAR(got1[static_cast<size_t>(m) * N + n], exp1, 2e-2f);
                ASSERT_NEAR(got2[static_cast<size_t>(m) * N + n], exp2, 4e-2f);
            }
        }
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

TEST_CASE(sd_p1_direct_b2_self_and_cross_attn) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});

    // Exact SD 1.5 CFG B=2 Cross-Attention topology with odd S_kv=77 (49280B % 256 == 128!) and D=40, H=8
    const uint32_t D = 40, H = 8, S_q = 64, S_kv = 77, B = 2;
    const uint32_t C = H * D; // 320
    ggml_tensor* q_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, S_q, B);
    ggml_tensor* k_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, S_kv, B);
    ggml_tensor* v_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, S_kv, B);

    ggml_tensor* q = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, q_in, D, H, S_q, B), 0, 2, 1, 3)), D, S_q, H * B);
    ggml_tensor* k_f32 = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, k_in, D, H, S_kv, B), 0, 2, 1, 3)), D, S_kv, H * B);
    ggml_tensor* k = ggml_cpy(ctx, k_f32, ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, S_kv, H * B));
    ggml_tensor* v_p = ggml_permute(ctx, ggml_reshape_4d(ctx, v_in, D, H, S_kv, B), 0, 2, 1, 3);
    ggml_tensor* v = ggml_reshape_3d(ctx, ggml_cpy(ctx, v_p, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, S_kv, H, B)), D, S_kv, H * B);

    const float sc = 1.0f / std::sqrt(static_cast<float>(D));
    ggml_tensor* fa = ggml_flash_attn_ext(ctx, q, k, v, nullptr, sc, 0.0f, 0.0f);
    // Un-interleave [D, H*B, S_q, 1] -> VIEW([D, H, S_q, B]) -> CONT -> RESHAPE([C, S_q, B])
    ggml_tensor* vw = ggml_view_4d(ctx, fa, D, H, S_q, B,
                                   D * sizeof(float),
                                   H * B * D * sizeof(float),
                                   H * D * sizeof(float), 0);
    ggml_tensor* out = ggml_reshape_3d(ctx, ggml_cont(ctx, vw), C, S_q, B);

    auto qv = rand_vec(rng, static_cast<size_t>(B) * S_q * C, -1.0f, 1.0f);
    auto kv = rand_vec(rng, static_cast<size_t>(B) * S_kv * C, -1.0f, 1.0f);
    auto vv = rand_vec(rng, static_cast<size_t>(B) * S_kv * C, -1.0f, 1.0f);

    std::vector<float> got;
    run_graph_and_read(dev, ctx, out, {{q_in, qv}, {k_in, kv}, {v_in, vv}}, {}, got);

    std::vector<float> ref(static_cast<size_t>(B) * S_q * C, 0.0f);
    for (uint32_t b = 0; b < B; ++b) {
        std::vector<float> qb(qv.begin() + static_cast<ptrdiff_t>(b * S_q * C),
                              qv.begin() + static_cast<ptrdiff_t>((b + 1) * S_q * C));
        std::vector<float> kb(kv.begin() + static_cast<ptrdiff_t>(b * S_kv * C),
                              kv.begin() + static_cast<ptrdiff_t>((b + 1) * S_kv * C));
        std::vector<float> vb(vv.begin() + static_cast<ptrdiff_t>(b * S_kv * C),
                              vv.begin() + static_cast<ptrdiff_t>((b + 1) * S_kv * C));
        auto rb = cpu_ref_joint_attention(qb, kb, vb, S_q, S_kv, H, H, D, sc);
        std::memcpy(ref.data() + static_cast<size_t>(b) * S_q * C, rb.data(), rb.size() * sizeof(float));
    }
    assert_close(ref, got, 5e-2f, "sd_p1_direct_b2_cross_attn");

    // Also test SD 1.5 B=2 Self-Attention (S_q=128, S_kv=128, D=40, H=8, B=2)
    {
        const uint32_t Sq2 = 128, Skv2 = 128;
        ggml_tensor* q2_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, Sq2, B);
        ggml_tensor* k2_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, Skv2, B);
        ggml_tensor* v2_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, Skv2, B);
        ggml_tensor* q2 = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, q2_in, D, H, Sq2, B), 0, 2, 1, 3)), D, Sq2, H * B);
        ggml_tensor* k2_f = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, k2_in, D, H, Skv2, B), 0, 2, 1, 3)), D, Skv2, H * B);
        ggml_tensor* k2 = ggml_cpy(ctx, k2_f, ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, Skv2, H * B));
        ggml_tensor* v2_p = ggml_permute(ctx, ggml_reshape_4d(ctx, v2_in, D, H, Skv2, B), 0, 2, 1, 3);
        ggml_tensor* v2 = ggml_reshape_3d(ctx, ggml_cpy(ctx, v2_p, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, Skv2, H, B)), D, Skv2, H * B);
        ggml_tensor* fa2 = ggml_flash_attn_ext(ctx, q2, k2, v2, nullptr, sc, 0.0f, 0.0f);
        ggml_tensor* vw2 = ggml_view_4d(ctx, fa2, D, H, Sq2, B,
                                        D * sizeof(float), H * B * D * sizeof(float), H * D * sizeof(float), 0);
        ggml_tensor* out2 = ggml_reshape_3d(ctx, ggml_cont(ctx, vw2), C, Sq2, B);

        auto q2v = rand_vec(rng, static_cast<size_t>(B) * Sq2 * C, -0.5f, 0.5f);
        auto k2v = rand_vec(rng, static_cast<size_t>(B) * Skv2 * C, -0.5f, 0.5f);
        auto v2v = rand_vec(rng, static_cast<size_t>(B) * Skv2 * C, -0.5f, 0.5f);
        std::vector<float> got2;
        run_graph_and_read(dev, ctx, out2, {{q2_in, q2v}, {k2_in, k2v}, {v2_in, v2v}}, {}, got2);

        for (uint32_t b = 0; b < B; ++b) {
            std::vector<float> qb(q2v.begin() + static_cast<ptrdiff_t>(b * Sq2 * C),
                                  q2v.begin() + static_cast<ptrdiff_t>((b + 1) * Sq2 * C));
            std::vector<float> kb(k2v.begin() + static_cast<ptrdiff_t>(b * Skv2 * C),
                                  k2v.begin() + static_cast<ptrdiff_t>((b + 1) * Skv2 * C));
            std::vector<float> vb(v2v.begin() + static_cast<ptrdiff_t>(b * Skv2 * C),
                                  v2v.begin() + static_cast<ptrdiff_t>((b + 1) * Skv2 * C));
            auto rb = cpu_ref_joint_attention(qb, kb, vb, Sq2, Skv2, H, H, D, sc);
            std::vector<float> gb(got2.begin() + static_cast<ptrdiff_t>(b * Sq2 * C),
                                  got2.begin() + static_cast<ptrdiff_t>((b + 1) * Sq2 * C));
            assert_close(rb, gb, 5e-2f, "sd_p1_direct_b2_self_attn");
        }
    }
    ggml_free(ctx);
}

TEST_CASE(sd_p1_dit_qkv_qknorm_pe_rope_scale_attn) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});

    // Exact DiT packed QKV -> strided VIEW -> QK-RMSNorm -> 2x2 PE 3D RoPE -> SCALE(1/128) -> FA -> SCALE(128)
    const uint32_t D = 64, half_d = D / 2u, H = 8, S = 32;
    const uint32_t C = H * D;
    ggml_tensor* qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * C, S);
    ggml_tensor* qnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
    ggml_tensor* knw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
    ggml_tensor* pe  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, half_d, S);

    ggml_tensor* qkv3 = ggml_reshape_3d(ctx, qkv, D, 3 * H, S);
    const size_t s_nb1 = D * sizeof(float);
    const size_t s_nb2 = 3 * C * sizeof(float);
    ggml_tensor* qv = ggml_view_3d(ctx, qkv3, D, H, S, s_nb1, s_nb2, 0);
    ggml_tensor* kv = ggml_view_3d(ctx, qkv3, D, H, S, s_nb1, s_nb2, static_cast<size_t>(C) * sizeof(float));
    ggml_tensor* vv = ggml_view_3d(ctx, qkv3, D, H, S, s_nb1, s_nb2, static_cast<size_t>(2 * C) * sizeof(float));

    auto apply_pe_rope = [&](ggml_tensor* x_hsd) -> ggml_tensor* {
        ggml_tensor* x4 = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, x_hsd, 2, half_d, S, H), 3, 0, 1, 2));
        const size_t half_bytes = static_cast<size_t>(half_d) * S * H * sizeof(float);
        ggml_tensor* x0 = ggml_repeat(ctx, ggml_reshape_4d(ctx, ggml_view_4d(ctx, x4, half_d, S, H, 1,
                                      x4->nb[1], x4->nb[2], x4->nb[3], 0), 1, half_d, S, H),
                                      ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, half_d, S, H));
        ggml_tensor* x1 = ggml_repeat(ctx, ggml_reshape_4d(ctx, ggml_view_4d(ctx, x4, half_d, S, H, 1,
                                      x4->nb[1], x4->nb[2], x4->nb[3], half_bytes), 1, half_d, S, H),
                                      ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, half_d, S, H));
        ggml_tensor* pe_c = ggml_cont(ctx, ggml_permute(ctx, pe, 3, 0, 1, 2));
        const size_t pe_half = static_cast<size_t>(2u) * half_d * S * sizeof(float);
        ggml_tensor* p0 = ggml_view_4d(ctx, pe_c, 2, half_d, S, 1, pe_c->nb[1], pe_c->nb[2], pe_c->nb[3], 0);
        ggml_tensor* p1 = ggml_view_4d(ctx, pe_c, 2, half_d, S, 1, pe_c->nb[1], pe_c->nb[2], pe_c->nb[3], pe_half);
        ggml_tensor* rot = ggml_add(ctx, ggml_mul(ctx, x0, p0), ggml_mul(ctx, x1, p1));
        return ggml_reshape_4d(ctx, rot, D, S, H, 1);
    };

    ggml_tensor* q_n = ggml_mul(ctx, ggml_rms_norm(ctx, qv, 1e-5f), qnw);
    ggml_tensor* q_p = ggml_cont(ctx, ggml_permute(ctx, q_n, 0, 2, 1, 3));
    ggml_tensor* q_r = apply_pe_rope(q_p);

    ggml_tensor* k_n = ggml_mul(ctx, ggml_rms_norm(ctx, kv, 1e-5f), knw);
    ggml_tensor* k_p = ggml_cont(ctx, ggml_permute(ctx, k_n, 0, 2, 1, 3));
    ggml_tensor* k_r = apply_pe_rope(k_p);
    ggml_tensor* k_f = ggml_cpy(ctx, ggml_scale(ctx, k_r, 1.0f / 128.0f), ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, S, H, 1));

    ggml_tensor* v_s = ggml_scale(ctx, ggml_cont(ctx, vv), 1.0f / 128.0f);
    ggml_tensor* v_f = ggml_reshape_4d(ctx, ggml_cpy(ctx, ggml_permute(ctx, v_s, 0, 2, 1, 3),
                                       ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, S, H, 1)), D, S, H, 1);

    const float sc = 1.0f / std::sqrt(static_cast<float>(D));
    ggml_tensor* fa = ggml_flash_attn_ext(ctx, q_r, k_f, v_f, nullptr, sc * 128.0f, 0.0f, 0.0f);
    ggml_tensor* out = ggml_reshape_2d(ctx, ggml_view_4d(ctx, ggml_scale(ctx, fa, 128.0f), D, H, S, 1,
                                       D * sizeof(float), C * sizeof(float), C * S * sizeof(float), 0), C, S);

    auto qkv_v = rand_vec(rng, static_cast<size_t>(S) * 3 * C, -1.0f, 1.0f);
    auto qnw_v = rand_vec(rng, D, 0.5f, 1.5f);
    auto knw_v = rand_vec(rng, D, 0.5f, 1.5f);
    std::vector<float> pe_v(static_cast<size_t>(S) * half_d * 4u);
    std::vector<float> cos_v(static_cast<size_t>(S) * half_d), sin_v(static_cast<size_t>(S) * half_d);
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t p = 0; p < half_d; ++p) {
            const float ang = static_cast<float>(s + 1) * 0.07f * static_cast<float>(p + 1);
            const float c = std::cos(ang), sn = std::sin(ang);
            cos_v[static_cast<size_t>(s) * half_d + p] = c;
            sin_v[static_cast<size_t>(s) * half_d + p] = sn;
            const size_t base = (static_cast<size_t>(s) * half_d + p) * 4u;
            pe_v[base + 0] = c;  pe_v[base + 1] = -sn;
            pe_v[base + 2] = sn; pe_v[base + 3] = c;
        }
    }

    std::vector<float> got;
    run_graph_and_read(dev, ctx, out, {{qkv, qkv_v}, {qnw, qnw_v}, {knw, knw_v}, {pe, pe_v}}, {}, got);

    std::vector<float> q_ref(static_cast<size_t>(S) * C), k_ref(static_cast<size_t>(S) * C), v_ref(static_cast<size_t>(S) * C);
    for (uint32_t s = 0; s < S; ++s) {
        std::memcpy(q_ref.data() + static_cast<size_t>(s) * C, qkv_v.data() + static_cast<size_t>(s) * 3 * C + 0 * C, C * sizeof(float));
        std::memcpy(k_ref.data() + static_cast<size_t>(s) * C, qkv_v.data() + static_cast<size_t>(s) * 3 * C + 1 * C, C * sizeof(float));
        std::memcpy(v_ref.data() + static_cast<size_t>(s) * C, qkv_v.data() + static_cast<size_t>(s) * 3 * C + 2 * C, C * sizeof(float));
    }
    auto ref = cpu_ref_joint_attention(q_ref, k_ref, v_ref, S, S, H, H, D, sc,
                                       qnw_v.data(), knw_v.data(), 1e-5f,
                                       cos_v.data(), sin_v.data(), cos_v.data(), sin_v.data(),
                                       D, /*rope_interleaved=*/true);
    assert_close(ref, got, 5e-2f, "sd_p1_dit_qkv_qknorm_pe_rope_scale_attn");
    ggml_free(ctx);
}

TEST_CASE(sd_p1_lightweight_ops_fusions_and_resident_invariants) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});

    // 1. NCHW->NHWC LayoutTransform2D -> LayerNorm -> Linear+Bias+GEGLU(swapped) -> Linear+Bias+Residual -> NHWC->NCHW
    //    + Concat2D(dim=2) + CPU fallback (SQRT) reading dirty resident output & feeding NPU Scale!
    const uint32_t H = 4, W = 4, S = H * W, C = 64, FFN = 128;
    ggml_tensor* x_nchw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, C, 1);
    ggml_tensor* ln_w   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
    ggml_tensor* ln_b   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
    ggml_tensor* w_proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C, 2 * FFN);
    ggml_tensor* b_proj = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * FFN);
    ggml_tensor* w_out  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, FFN, C);
    ggml_tensor* b_out  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
    ggml_tensor* extra  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, 16, 1);

    // NCHW -> NHWC
    ggml_tensor* x_nhwc = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, x_nchw, 1, 2, 0, 3)), C, S, 1);
    // LayerNorm (Norm2D)
    ggml_tensor* nrm = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x_nhwc, 1e-5f), ln_w), ln_b);
    // Linear + Bias + swapped GEGLU (FusedLinearGlu)
    ggml_tensor* proj = ggml_add(ctx, ggml_mul_mat(ctx, w_proj, nrm), b_proj);
    ggml_tensor* act  = ggml_geglu_swapped(ctx, proj);
    // Reciprocal SCALE -> Linear + Bias + Residual (FusedLinearResidual)
    ggml_tensor* lin_out = ggml_add(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w_out, act), b_out), x_nhwc);
    // NHWC -> NCHW
    ggml_tensor* y_nchw = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, lin_out, 1, 0, 2, 3)), W, H, C, 1);
    // Concat2D (dim=2) -> Elementwise2D (Add positive shift so SQRT is well-defined) -> CPU fallback SQRT -> NPU Scale
    ggml_tensor* cat = ggml_concat(ctx, y_nchw, extra, 2);
    ggml_tensor* pos = ggml_scale_bias(ctx, cat, 0.01f, 4.0f);
    ggml_tensor* sq  = ggml_sqrt(ctx, pos);     // CPU fallback reading dirty resident output + overwriting buffer!
    ggml_tensor* out = ggml_scale(ctx, sq, 2.0f); // NPU op reading fresh CPU fallback output (invalidation check!)

    auto xv = rand_vec(rng, C * S, -0.5f, 0.5f);
    auto lnwv = rand_vec(rng, C, 0.8f, 1.2f);
    auto lnbv = rand_vec(rng, C, -0.1f, 0.1f);
    auto bpv = rand_vec(rng, 2 * FFN, -0.1f, 0.1f);
    auto bov = rand_vec(rng, C, -0.1f, 0.1f);
    auto extv = rand_vec(rng, 16 * S, -0.5f, 0.5f);
    auto make_f16_and_f32 = [&](size_t n) {
        auto vf = rand_vec(rng, n, -0.15f, 0.15f);
        std::vector<ggml_fp16_t> vh(n);
        for (size_t i = 0; i < n; ++i) { vh[i] = ggml_fp32_to_fp16(vf[i]); vf[i] = ggml_fp16_to_fp32(vh[i]); }
        return std::make_pair(vf, vh);
    };
    auto [wpf, wph] = make_f16_and_f32(static_cast<size_t>(2 * FFN) * C);
    auto [wof, woh] = make_f16_and_f32(static_cast<size_t>(C) * FFN);

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ASSERT_TRUE(backend != nullptr);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ASSERT_TRUE(buf != nullptr);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(x_nchw, xv.data(), 0, xv.size() * sizeof(float));
    ggml_backend_tensor_set(ln_w, lnwv.data(), 0, lnwv.size() * sizeof(float));
    ggml_backend_tensor_set(ln_b, lnbv.data(), 0, lnbv.size() * sizeof(float));
    ggml_backend_tensor_set(w_proj, wph.data(), 0, wph.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(b_proj, bpv.data(), 0, bpv.size() * sizeof(float));
    ggml_backend_tensor_set(w_out, woh.data(), 0, woh.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(b_out, bov.data(), 0, bov.size() * sizeof(float));
    ggml_backend_tensor_set(extra, extv.data(), 0, extv.size() * sizeof(float));

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(gf, out);
    ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);

    std::vector<float> got(static_cast<size_t>(ggml_nelements(out)));
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

    // Exact FP32 CPU reference for the whole chain
    std::vector<float> nhwc(S * C);
    for (uint32_t c = 0; c < C; ++c)
        for (uint32_t p = 0; p < S; ++p) nhwc[p * C + c] = xv[c * S + p];
    std::vector<float> ln_r(S * C);
    for (uint32_t p = 0; p < S; ++p) {
        double m = 0.0;
        for (uint32_t c = 0; c < C; ++c) m += nhwc[p * C + c];
        m /= C;
        double v = 0.0;
        for (uint32_t c = 0; c < C; ++c) { double d = nhwc[p * C + c] - m; v += d * d; }
        double inv = 1.0 / std::sqrt(v / C + 1e-5);
        for (uint32_t c = 0; c < C; ++c) ln_r[p * C + c] = static_cast<float>((nhwc[p * C + c] - m) * inv * lnwv[c] + lnbv[c]);
    }
    std::vector<float> pr_r(S * 2 * FFN, 0.0f);
    for (uint32_t p = 0; p < S; ++p)
        for (uint32_t n = 0; n < 2 * FFN; ++n) {
            float acc = bpv[n];
            for (uint32_t k = 0; k < C; ++k) acc += ln_r[p * C + k] * wpf[n * C + k];
            pr_r[p * 2 * FFN + n] = acc;
        }
    std::vector<float> act_r(S * FFN);
    for (uint32_t p = 0; p < S; ++p)
        for (uint32_t n = 0; n < FFN; ++n) {
            // swapped GEGLU: val = first half, gate = second half -> val * gelu_tanh(gate)
            float val = pr_r[p * 2 * FFN + n];
            float g   = pr_r[p * 2 * FFN + FFN + n];
            float gelu = 0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
            act_r[p * FFN + n] = val * gelu;
        }
    std::vector<float> lo_r(S * C);
    for (uint32_t p = 0; p < S; ++p)
        for (uint32_t c = 0; c < C; ++c) {
            float acc = bov[c] + nhwc[p * C + c];
            for (uint32_t k = 0; k < FFN; ++k) acc += act_r[p * FFN + k] * wof[c * FFN + k];
            lo_r[p * C + c] = acc;
        }
    std::vector<float> ref((C + 16) * S);
    for (uint32_t c = 0; c < C; ++c)
        for (uint32_t p = 0; p < S; ++p) ref[c * S + p] = 2.0f * std::sqrt(lo_r[p * C + c] * 0.01f + 4.0f);
    for (uint32_t c = 0; c < 16; ++c)
        for (uint32_t p = 0; p < S; ++p) ref[(C + c) * S + p] = 2.0f * std::sqrt(extv[c * S + p] * 0.01f + 4.0f);

    assert_close(ref, got, 5e-2f, "sd_p1_lightweight_fusions_and_resident");
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
}

TEST_CASE(sd_p2_partial_neox_rope_unweighted_qknorm_and_concat_dim01) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});

    // Head-interleaved QKV [3*D, H, S, 1] -> unweighted QK-RMSNorm -> partial NeoX RoPE (D=64, R=48)
    // with dynamically computed PE (COS/SIN/NEG/CONCAT/RESHAPE) -> FA -> Concat(dim=1) + Concat(dim=0)
    const uint32_t D = 64, R = 48, half_R = R / 2u, H = 4, S = 16;
    const uint32_t C = H * D;
    ggml_tensor* qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * C, S);
    ggml_tensor* ang = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, half_R, S);
    ggml_tensor* extra_tok = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, 4);
    ggml_tensor* extra_ch = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, S + 4);

    // Dynamic in-graph PE [2, 2, half_R, S] from angles [half_R, S]
    ggml_tensor* c_t = ggml_reshape_4d(ctx, ggml_cos(ctx, ang), 1, 1, half_R, S);
    ggml_tensor* s_t = ggml_reshape_4d(ctx, ggml_sin(ctx, ang), 1, 1, half_R, S);
    ggml_tensor* ns_t = ggml_neg(ctx, s_t);
    ggml_tensor* row0 = ggml_concat(ctx, c_t, ns_t, 0);
    ggml_tensor* row1 = ggml_concat(ctx, s_t, c_t, 0);
    ggml_tensor* pe = ggml_concat(ctx, row0, row1, 1);

    ggml_tensor* qkv4 = ggml_reshape_4d(ctx, qkv, 3 * D, H, S, 1);
    ggml_tensor* qv = ggml_view_4d(ctx, qkv4, D, H, S, 1, qkv4->nb[1], qkv4->nb[2], qkv4->nb[3], 0);
    ggml_tensor* kv = ggml_view_4d(ctx, qkv4, D, H, S, 1, qkv4->nb[1], qkv4->nb[2], qkv4->nb[3], D * sizeof(float));
    ggml_tensor* vv = ggml_view_4d(ctx, qkv4, D, H, S, 1, qkv4->nb[1], qkv4->nb[2], qkv4->nb[3], 2 * D * sizeof(float));

    auto apply_partial_neox = [&](ggml_tensor* x) -> ggml_tensor* {
        ggml_tensor* x_rot_sl = ggml_cont(ctx, ggml_view_4d(ctx, x, R, H, S, 1, x->nb[1], x->nb[2], x->nb[3], 0));
        ggml_tensor* x_rot_p = ggml_cont(ctx, ggml_permute(ctx, x_rot_sl, 0, 2, 1, 3));
        ggml_tensor* x0 = ggml_view_3d(ctx, x_rot_p, half_R, S, H, x_rot_p->nb[1], x_rot_p->nb[2], 0);
        ggml_tensor* x1 = ggml_view_3d(ctx, x_rot_p, half_R, S, H, x_rot_p->nb[1], x_rot_p->nb[2], half_R * sizeof(float));
        ggml_tensor* pe2 = ggml_cont(ctx, ggml_permute(ctx, pe, 2, 3, 0, 1));
        ggml_tensor* cos_v = ggml_view_2d(ctx, pe2, half_R, S, pe2->nb[1], 0);
        ggml_tensor* sin_v = ggml_view_2d(ctx, pe2, half_R, S, pe2->nb[1], pe2->nb[3]);
        ggml_tensor* p0 = ggml_sub(ctx, ggml_mul(ctx, x0, cos_v), ggml_mul(ctx, x1, sin_v));
        ggml_tensor* p1 = ggml_add(ctx, ggml_mul(ctx, x0, sin_v), ggml_mul(ctx, x1, cos_v));
        ggml_tensor* rotated = ggml_concat(ctx, p0, p1, 0);

        ggml_tensor* tail_sl = ggml_cont(ctx, ggml_view_4d(ctx, x, D - R, H, S, 1, x->nb[1], x->nb[2], x->nb[3], R * sizeof(float)));
        ggml_tensor* tail = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, tail_sl, 0, 2, 1, 3)), D - R, S, H);
        return ggml_concat(ctx, rotated, tail, 0);
    };

    ggml_tensor* qr = apply_partial_neox(ggml_rms_norm(ctx, qv, 1e-5f));
    ggml_tensor* kr = ggml_cpy(ctx, apply_partial_neox(ggml_rms_norm(ctx, kv, 1e-5f)),
                               ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, S, H));
    ggml_tensor* vf = ggml_cpy(ctx, ggml_cont(ctx, ggml_permute(ctx, vv, 0, 2, 1, 3)),
                               ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, S, H));

    const float sc = 1.0f / std::sqrt(static_cast<float>(D));
    ggml_tensor* fa = ggml_flash_attn_ext(ctx, qr, kr, vf, nullptr, sc, 0.0f, 0.0f);
    ggml_tensor* flat = ggml_reshape_2d(ctx, fa, C, S);
    ggml_tensor* cat1 = ggml_concat(ctx, flat, extra_tok, 1);
    ggml_tensor* out = ggml_concat(ctx, cat1, extra_ch, 0);

    auto qkv_v = rand_vec(rng, static_cast<size_t>(S) * 3 * C, -1.0f, 1.0f);
    auto ang_v = rand_vec(rng, static_cast<size_t>(S) * half_R, -3.14f, 3.14f);
    auto etok_v = rand_vec(rng, static_cast<size_t>(4) * C, -0.5f, 0.5f);
    auto ech_v = rand_vec(rng, static_cast<size_t>(S + 4) * 32, -0.5f, 0.5f);

    std::vector<float> got;
    run_graph_and_read(dev, ctx, out, {{qkv, qkv_v}, {ang, ang_v}, {extra_tok, etok_v}, {extra_ch, ech_v}}, {}, got);

    std::vector<float> q_ref(static_cast<size_t>(S) * C), k_ref(static_cast<size_t>(S) * C), v_ref(static_cast<size_t>(S) * C);
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t h = 0; h < H; ++h) {
            const size_t sb = (static_cast<size_t>(s) * H * 3u + h * 3u) * D;
            const size_t db = (static_cast<size_t>(s) * H + h) * D;
            std::memcpy(q_ref.data() + db, qkv_v.data() + sb + 0 * D, D * sizeof(float));
            std::memcpy(k_ref.data() + db, qkv_v.data() + sb + 1 * D, D * sizeof(float));
            std::memcpy(v_ref.data() + db, qkv_v.data() + sb + 2 * D, D * sizeof(float));
        }
    }
    std::vector<float> cos_v(ang_v.size()), sin_v(ang_v.size());
    for (size_t i = 0; i < ang_v.size(); ++i) {
        cos_v[i] = std::cos(ang_v[i]);
        sin_v[i] = std::sin(ang_v[i]);
    }
    auto attn_ref = cpu_ref_joint_attention(q_ref, k_ref, v_ref, S, S, H, H, D, sc,
                                            nullptr, nullptr, 1e-5f,
                                            cos_v.data(), sin_v.data(), cos_v.data(), sin_v.data(),
                                            R, /*rope_interleaved=*/false, nullptr, /*unweighted_qk_norm=*/true);
    std::vector<float> ref((S + 4) * (C + 32), 0.0f);
    for (uint32_t r = 0; r < S + 4; ++r) {
        const float* lhs = (r < S) ? (attn_ref.data() + r * C) : (etok_v.data() + (r - S) * C);
        std::memcpy(ref.data() + r * (C + 32), lhs, C * sizeof(float));
        std::memcpy(ref.data() + r * (C + 32) + C, ech_v.data() + r * 32, 32 * sizeof(float));
    }
    assert_close(ref, got, 5e-2f, "sd_p2_partial_neox_rope_unweighted_qknorm_and_concat_dim01");
    ggml_free(ctx);
}

TEST_CASE(sd_p2_conv1d_gemm_dilated_bias_parity) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});

    // Dilated 1D Conv (IC=32, OC=32, K=3, stride=1, pad=3, dilation=3, N=2, L=48) + channel bias
    // Note: ggml API v2 (v0.22.0) ggml_conv_1d omitted the batch/channel permute for N > 1.
#if GGML_BACKEND_API_VERSION >= 3
    const int64_t N = 2;
#else
    const int64_t N = 1;
#endif
    const int64_t IC = 32, OC = 32, KW = 3, L = 48;
    const int s0 = 1, p0 = 3, d0 = 3;
    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, L, IC, N);
    ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, KW, IC, OC);
    ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);

    ggml_tensor* y = ggml_conv_1d(ctx, w, x, s0, p0, d0);
    ggml_tensor* out = ggml_add(ctx, y, ggml_reshape_4d(ctx, b, 1, OC, 1, 1));

    auto xv = rand_vec(rng, static_cast<size_t>(N * IC * L), -1.0f, 1.0f);
    auto wf = rand_vec(rng, static_cast<size_t>(OC * IC * KW), -0.3f, 0.3f);
    auto bv = rand_vec(rng, static_cast<size_t>(OC), -0.5f, 0.5f);
    std::vector<ggml_fp16_t> wh(wf.size());
    for (size_t i = 0; i < wf.size(); ++i) {
        wh[i] = ggml_fp32_to_fp16(wf[i]);
        wf[i] = ggml_fp16_to_fp32(wh[i]);
    }

    std::vector<float> got;
    run_graph_and_read(dev, ctx, out, {{x, xv}, {b, bv}}, {{w, wh}}, got);

    const int64_t OL = y->ne[0];
    ASSERT_EQ(OL, L);
    std::vector<float> ref(static_cast<size_t>(N * OC * OL), 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t oc = 0; oc < OC; ++oc) {
            for (int64_t ol = 0; ol < OL; ++ol) {
                double acc = bv[static_cast<size_t>(oc)];
                for (int64_t ic = 0; ic < IC; ++ic) {
                    for (int64_t kw = 0; kw < KW; ++kw) {
                        const int64_t ix = ol * s0 + kw * d0 - p0;
                        if (ix < 0 || ix >= L) continue;
                        acc += static_cast<double>(xv[static_cast<size_t>((n * IC + ic) * L + ix)]) *
                               static_cast<double>(wf[static_cast<size_t>((oc * IC + ic) * KW + kw)]);
                    }
                }
                ref[static_cast<size_t>((n * OC + oc) * OL + ol)] = static_cast<float>(acc);
            }
        }
    }
    assert_close(ref, got, 6e-2f, "sd_p2_conv1d_gemm_dilated_bias_parity");
    ggml_free(ctx);
}

TEST_CASE(sd_p2_attention_scaled_v_and_nested_view_parity) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});

    // Regression test for:
    //  1) TokenRefiner-style V chain: RESHAPE -> SCALE(1/128) -> CPY(F16) into FLASH_ATTN_EXT + SCALE(128)
    //  2) Nested VIEW-of-VIEW where node->view_offs is cumulative from root while op_params holds relative offset
    const uint32_t S = 16, H = 4, D = 32, C = H * D;
    ggml_tensor* qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * C, S);
    ggml_tensor* mod_buf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, 4);

    // Nested VIEW-of-VIEW: take rows [1..3), then take row [1] relative to inner view (global row 2)
    ggml_tensor* v_outer = ggml_view_2d(ctx, mod_buf, C, 2, mod_buf->nb[1], static_cast<size_t>(C) * sizeof(float));
    ggml_tensor* v_inner = ggml_view_2d(ctx, v_outer, C, 1, v_outer->nb[1], static_cast<size_t>(C) * sizeof(float));

    ggml_tensor* q_sl = ggml_view_2d(ctx, qkv, C, S, qkv->nb[1], 0);
    ggml_tensor* k_sl = ggml_view_2d(ctx, qkv, C, S, qkv->nb[1], static_cast<size_t>(C) * sizeof(float));
    ggml_tensor* v_sl = ggml_view_2d(ctx, qkv, C, S, qkv->nb[1], static_cast<size_t>(2 * C) * sizeof(float));

    ggml_tensor* q4 = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, ggml_cont(ctx, q_sl), D, H, S, 1), 0, 2, 1, 3));
    ggml_tensor* k4 = ggml_cpy(ctx,
        ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, ggml_cont(ctx, k_sl), D, H, S, 1), 0, 2, 1, 3)),
        ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, S, H));
    ggml_tensor* v_pre = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, ggml_cont(ctx, v_sl), D, H, S, 1), 0, 2, 1, 3));
    ggml_tensor* v_scaled = ggml_scale(ctx, v_pre, 1.0f / 128.0f);
    ggml_tensor* v4 = ggml_cpy(ctx, v_scaled, ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, S, H));

    const float sc = 1.0f / std::sqrt(static_cast<float>(D));
    ggml_tensor* fa = ggml_flash_attn_ext(ctx, q4, k4, v4, nullptr, sc, 0.0f, 0.0f);
    ggml_tensor* flat = ggml_scale(ctx, ggml_reshape_2d(ctx, fa, C, S), 128.0f);
    ggml_tensor* out = ggml_add(ctx, flat, v_inner);

    auto qkv_v = rand_vec(rng, static_cast<size_t>(S) * 3 * C, -1.0f, 1.0f);
    auto mod_v = rand_vec(rng, static_cast<size_t>(4) * C, -0.5f, 0.5f);

    std::vector<float> got;
    run_graph_and_read(dev, ctx, out, {{qkv, qkv_v}, {mod_buf, mod_v}}, {}, got);

    std::vector<float> q_ref(static_cast<size_t>(S) * C), k_ref(static_cast<size_t>(S) * C), v_ref(static_cast<size_t>(S) * C);
    for (uint32_t s = 0; s < S; ++s) {
        std::memcpy(q_ref.data() + s * C, qkv_v.data() + s * 3 * C + 0 * C, C * sizeof(float));
        std::memcpy(k_ref.data() + s * C, qkv_v.data() + s * 3 * C + 1 * C, C * sizeof(float));
        std::memcpy(v_ref.data() + s * C, qkv_v.data() + s * 3 * C + 2 * C, C * sizeof(float));
    }
    auto attn_ref = cpu_ref_joint_attention(q_ref, k_ref, v_ref, S, S, H, H, D, sc,
                                            nullptr, nullptr, 1e-5f,
                                            nullptr, nullptr, nullptr, nullptr,
                                            0, false, nullptr, false);
    std::vector<float> ref(attn_ref.size());
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t c = 0; c < C; ++c) {
            // Row 2 of mod_buf = outer offset 1 + inner offset 1
            ref[s * C + c] = attn_ref[s * C + c] + mod_v[2 * C + c];
        }
    }
    assert_close(ref, got, 5e-2f, "sd_p2_attention_scaled_v_and_nested_view_parity");
    ggml_free(ctx);
}

TEST_CASE(sd_p3_batched_linear_and_mlp_block_parity) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});

    // Two independent branches (M0=12, M1=20) sharing identical W_out, W_fc1, W_fc2 weights,
    // with per-branch GatedResidual + AdaLNZero + Split-GLU + GatedResidual + Concat(dim=1).
    const uint32_t H = 64, FFN = 128, M0 = 12, M1 = 20;
    ggml_tensor* x0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M0);
    ggml_tensor* x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M1);
    ggml_tensor* r0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M0);
    ggml_tensor* r1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M1);
    ggml_tensor* g0a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* g0b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* sc0 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* sh0 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* sc1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* sh1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* g1a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* g1b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* w_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
    ggml_tensor* w_fc1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, 2 * FFN);
    ggml_tensor* w_fc2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, FFN, H);

    auto build_branch = [&](ggml_tensor* x, ggml_tensor* res, ggml_tensor* g_pre,
                            ggml_tensor* sc, ggml_tensor* sh, ggml_tensor* g_post) -> ggml_tensor* {
        ggml_tensor* p0 = ggml_mul_mat(ctx, w_out, x);
        ggml_tensor* mid = ggml_add(ctx, res, ggml_mul(ctx, p0, g_pre));
        ggml_tensor* nrm = ggml_rms_norm(ctx, mid, 1e-6f);
        ggml_tensor* mod = ggml_add(ctx, ggml_add(ctx, nrm, ggml_mul(ctx, nrm, sc)), sh);
        ggml_tensor* fc1 = ggml_mul_mat(ctx, w_fc1, mod);
        ggml_tensor* gate = ggml_view_2d(ctx, fc1, FFN, x->ne[1], fc1->nb[1], 0);
        ggml_tensor* up = ggml_view_2d(ctx, fc1, FFN, x->ne[1], fc1->nb[1], static_cast<size_t>(FFN) * sizeof(float));
        ggml_tensor* glu = ggml_mul(ctx, ggml_silu(ctx, ggml_cont(ctx, gate)), ggml_cont(ctx, up));
        ggml_tensor* fc2 = ggml_mul_mat(ctx, w_fc2, glu);
        return ggml_add(ctx, mid, ggml_mul(ctx, fc2, g_post));
    };

    ggml_tensor* y0 = build_branch(x0, r0, g0a, sc0, sh0, g1a);
    ggml_tensor* y1 = build_branch(x1, r1, g0b, sc1, sh1, g1b);
    ggml_tensor* out = ggml_concat(ctx, y0, y1, 1);

    auto make_f16 = [&](size_t n, float lo, float hi) {
        auto vf = rand_vec(rng, n, lo, hi);
        std::vector<ggml_fp16_t> vh(n);
        for (size_t i = 0; i < n; ++i) {
            vh[i] = ggml_fp32_to_fp16(vf[i]);
            vf[i] = ggml_fp16_to_fp32(vh[i]);
        }
        return std::make_pair(vf, vh);
    };

    auto x0v = rand_vec(rng, M0 * H, -0.5f, 0.5f), x1v = rand_vec(rng, M1 * H, -0.5f, 0.5f);
    auto r0v = rand_vec(rng, M0 * H, -0.5f, 0.5f), r1v = rand_vec(rng, M1 * H, -0.5f, 0.5f);
    auto g0av = rand_vec(rng, H, -0.5f, 0.5f), g0bv = rand_vec(rng, H, -0.5f, 0.5f);
    auto sc0v = rand_vec(rng, H, -0.3f, 0.3f), sh0v = rand_vec(rng, H, -0.2f, 0.2f);
    auto sc1v = rand_vec(rng, H, -0.3f, 0.3f), sh1v = rand_vec(rng, H, -0.2f, 0.2f);
    auto g1av = rand_vec(rng, H, -0.5f, 0.5f), g1bv = rand_vec(rng, H, -0.5f, 0.5f);
    const auto wo = make_f16(H * H, -0.2f, 0.2f);
    const auto w1 = make_f16(H * 2 * FFN, -0.2f, 0.2f);
    const auto w2 = make_f16(FFN * H, -0.2f, 0.2f);

    std::vector<float> got;
    run_graph_and_read(dev, ctx, out,
                       {{x0, x0v}, {x1, x1v}, {r0, r0v}, {r1, r1v},
                        {g0a, g0av}, {g0b, g0bv}, {sc0, sc0v}, {sh0, sh0v},
                        {sc1, sc1v}, {sh1, sh1v}, {g1a, g1av}, {g1b, g1bv}},
                       {{w_out, wo.second}, {w_fc1, w1.second}, {w_fc2, w2.second}}, got);

    auto matmul_ref = [](const std::vector<float>& a, const std::vector<float>& w, uint32_t M, uint32_t K, uint32_t N) {
        std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(a[m * K + k]) * w[n * K + k];
                y[m * N + n] = static_cast<float>(acc);
            }
        return y;
    };
    auto ref_branch = [&](const std::vector<float>& xv, const std::vector<float>& rv,
                          const std::vector<float>& gp, const std::vector<float>& sc,
                          const std::vector<float>& sh, const std::vector<float>& gq, uint32_t M) {
        auto p0 = matmul_ref(xv, wo.first, M, H, H);
        auto mid = cpu_ref_gated_residual(rv, p0, gp.data(), M, H, false, false);
        auto mod = cpu_ref_adaln_zero(mid, nullptr, nullptr, sc.data(), sh.data(), M, H, DiffusionNormKind::RmsNorm, 1e-6f, false);
        auto f1 = matmul_ref(mod, w1.first, M, H, 2 * FFN);
        std::vector<float> glu(static_cast<size_t>(M) * FFN);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t j = 0; j < FFN; ++j) {
                float gv = f1[m * (2 * FFN) + j];
                float uv = f1[m * (2 * FFN) + FFN + j];
                glu[m * FFN + j] = (gv / (1.0f + std::exp(-gv))) * uv;
            }
        auto f2 = matmul_ref(glu, w2.first, M, FFN, H);
        return cpu_ref_gated_residual(mid, f2, gq.data(), M, H, false, false);
    };

    auto ref0 = ref_branch(x0v, r0v, g0av, sc0v, sh0v, g1av, M0);
    auto ref1 = ref_branch(x1v, r1v, g0bv, sc1v, sh1v, g1bv, M1);
    std::vector<float> ref;
    ref.insert(ref.end(), ref0.begin(), ref0.end());
    ref.insert(ref.end(), ref1.begin(), ref1.end());
    assert_close(ref, got, 8e-2f, "sd_p3_batched_linear_and_mlp_block_parity");
    ggml_free(ctx);
}

TEST_CASE(sd_p3_fused_vit_block_parity) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});

    // Full ViT block: RMSNorm -> QKV -> Self-Attn (QK-RMSNorm) -> OutProj -> GatedResidual
    //              -> RMSNorm -> FC1 -> Split-GLU -> FC2 -> GatedResidual
    const uint32_t M = 16, H_q = 4, D = 32, H = H_q * D, FFN = 128;
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M);
    ggml_tensor* n1_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* w_qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, 3 * H);
    ggml_tensor* b_qkv = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * H);
    ggml_tensor* w_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
    ggml_tensor* b_out = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* gate1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* n2_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor* w_fc1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, 2 * FFN);
    ggml_tensor* w_fc2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, FFN, H);
    ggml_tensor* gate2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

    ggml_tensor* h1 = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), n1_w);
    ggml_tensor* qkv = ggml_add(ctx, ggml_mul_mat(ctx, w_qkv, h1), b_qkv);
    ggml_tensor* qkv4 = ggml_reshape_4d(ctx, qkv, 3 * D, H_q, M, 1);
    ggml_tensor* qv = ggml_view_4d(ctx, qkv4, D, H_q, M, 1, qkv4->nb[1], qkv4->nb[2], qkv4->nb[3], 0);
    ggml_tensor* kv = ggml_view_4d(ctx, qkv4, D, H_q, M, 1, qkv4->nb[1], qkv4->nb[2], qkv4->nb[3], D * sizeof(float));
    ggml_tensor* vv = ggml_view_4d(ctx, qkv4, D, H_q, M, 1, qkv4->nb[1], qkv4->nb[2], qkv4->nb[3], 2 * D * sizeof(float));
    ggml_tensor* qp = ggml_cont(ctx, ggml_permute(ctx, ggml_rms_norm(ctx, qv, 1e-6f), 0, 2, 1, 3));
    ggml_tensor* kp = ggml_cpy(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_rms_norm(ctx, kv, 1e-6f), 0, 2, 1, 3)),
                               ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, M, H_q));
    ggml_tensor* vp = ggml_cpy(ctx, ggml_cont(ctx, ggml_permute(ctx, vv, 0, 2, 1, 3)),
                               ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, M, H_q));
    const float sc = 1.0f / std::sqrt(static_cast<float>(D));
    ggml_tensor* fa = ggml_flash_attn_ext(ctx, qp, kp, vp, nullptr, sc, 0.0f, 0.0f);
    ggml_tensor* attn_flat = ggml_reshape_2d(ctx, ggml_view_4d(ctx, fa, D, H_q, M, 1, fa->nb[1], fa->nb[2], fa->nb[3], 0), H, M);
    ggml_tensor* proj = ggml_add(ctx, ggml_mul_mat(ctx, w_out, attn_flat), b_out);
    ggml_tensor* x_mid = ggml_add(ctx, x, ggml_mul(ctx, proj, gate1));

    ggml_tensor* h2 = ggml_mul(ctx, ggml_rms_norm(ctx, x_mid, 1e-6f), n2_w);
    ggml_tensor* fc1 = ggml_mul_mat(ctx, w_fc1, h2);
    ggml_tensor* g_sl = ggml_view_2d(ctx, fc1, FFN, M, fc1->nb[1], 0);
    ggml_tensor* u_sl = ggml_view_2d(ctx, fc1, FFN, M, fc1->nb[1], static_cast<size_t>(FFN) * sizeof(float));
    ggml_tensor* glu = ggml_mul(ctx, ggml_silu(ctx, ggml_cont(ctx, g_sl)), ggml_cont(ctx, u_sl));
    ggml_tensor* fc2 = ggml_mul_mat(ctx, w_fc2, glu);
    ggml_tensor* out = ggml_add(ctx, x_mid, ggml_mul(ctx, fc2, gate2));

    auto make_f16 = [&](size_t n) {
        auto vf = rand_vec(rng, n, -0.2f, 0.2f);
        std::vector<ggml_fp16_t> vh(n);
        for (size_t i = 0; i < n; ++i) {
            vh[i] = ggml_fp32_to_fp16(vf[i]);
            vf[i] = ggml_fp16_to_fp32(vh[i]);
        }
        return std::make_pair(vf, vh);
    };

    auto xv = rand_vec(rng, M * H, -0.6f, 0.6f);
    auto n1v = rand_vec(rng, H, 0.7f, 1.3f), n2v = rand_vec(rng, H, 0.7f, 1.3f);
    auto bqkv_v = rand_vec(rng, 3 * H, -0.1f, 0.1f), bout_v = rand_vec(rng, H, -0.1f, 0.1f);
    auto g1v = rand_vec(rng, H, -0.5f, 0.5f), g2v = rand_vec(rng, H, -0.5f, 0.5f);
    auto [wqkv_f, wqkv_h] = make_f16(H * 3 * H);
    auto [wout_f, wout_h] = make_f16(H * H);
    auto [wfc1_f, wfc1_h] = make_f16(H * 2 * FFN);
    auto [wfc2_f, wfc2_h] = make_f16(FFN * H);

    std::vector<float> got;
    run_graph_and_read(dev, ctx, out,
                       {{x, xv}, {n1_w, n1v}, {b_qkv, bqkv_v}, {b_out, bout_v},
                        {gate1, g1v}, {n2_w, n2v}, {gate2, g2v}},
                       {{w_qkv, wqkv_h}, {w_out, wout_h}, {w_fc1, wfc1_h}, {w_fc2, wfc2_h}}, got);

    auto rms_norm_ref = [](const std::vector<float>& a, const std::vector<float>& w, uint32_t rows, uint32_t cols) {
        std::vector<float> y(a.size());
        for (uint32_t r = 0; r < rows; ++r) {
            double s = 0.0;
            for (uint32_t c = 0; c < cols; ++c) s += static_cast<double>(a[r * cols + c]) * a[r * cols + c];
            float inv = 1.0f / std::sqrt(static_cast<float>(s / cols) + 1e-6f);
            for (uint32_t c = 0; c < cols; ++c) y[r * cols + c] = a[r * cols + c] * inv * w[c];
        }
        return y;
    };
    auto matmul_bias_ref = [](const std::vector<float>& a, const std::vector<float>& w, const float* b,
                              uint32_t rows, uint32_t K, uint32_t N) {
        std::vector<float> y(static_cast<size_t>(rows) * N);
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t n = 0; n < N; ++n) {
                double acc = b ? b[n] : 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(a[r * K + k]) * w[n * K + k];
                y[r * N + n] = static_cast<float>(acc);
            }
        return y;
    };

    auto h1_ref = rms_norm_ref(xv, n1v, M, H);
    auto qkv_ref = matmul_bias_ref(h1_ref, wqkv_f, bqkv_v.data(), M, H, 3 * H);
    std::vector<float> q_ref(M * H), k_ref(M * H), v_ref(M * H);
    for (uint32_t s = 0; s < M; ++s)
        for (uint32_t h = 0; h < H_q; ++h) {
            const size_t sb = (static_cast<size_t>(s) * H_q * 3u + h * 3u) * D;
            const size_t db = (static_cast<size_t>(s) * H_q + h) * D;
            std::memcpy(q_ref.data() + db, qkv_ref.data() + sb + 0 * D, D * sizeof(float));
            std::memcpy(k_ref.data() + db, qkv_ref.data() + sb + 1 * D, D * sizeof(float));
            std::memcpy(v_ref.data() + db, qkv_ref.data() + sb + 2 * D, D * sizeof(float));
        }
    auto att_ref = cpu_ref_joint_attention(q_ref, k_ref, v_ref, M, M, H_q, H_q, D, sc,
                                           nullptr, nullptr, 1e-6f,
                                           nullptr, nullptr, nullptr, nullptr,
                                           0, false, nullptr, /*unweighted_qk_norm=*/true);
    auto proj_ref = matmul_bias_ref(att_ref, wout_f, bout_v.data(), M, H, H);
    auto xmid_ref = cpu_ref_gated_residual(xv, proj_ref, g1v.data(), M, H, false, false);
    auto h2_ref = rms_norm_ref(xmid_ref, n2v, M, H);
    auto f1_ref = matmul_bias_ref(h2_ref, wfc1_f, nullptr, M, H, 2 * FFN);
    std::vector<float> glu_ref(M * FFN);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t j = 0; j < FFN; ++j) {
            float gv = f1_ref[m * (2 * FFN) + j];
            float uv = f1_ref[m * (2 * FFN) + FFN + j];
            glu_ref[m * FFN + j] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
    auto f2_ref = matmul_bias_ref(glu_ref, wfc2_f, nullptr, M, FFN, H);
    auto ref = cpu_ref_gated_residual(xmid_ref, f2_ref, g2v.data(), M, H, false, false);
    assert_close(ref, got, 8e-2f, "sd_p3_fused_vit_block_parity");
    ggml_free(ctx);
}

TEST_CASE(sd_p3_audio_vae_1d_conv_convtranspose_activation_parity) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});

    // Audio VAE 1D pipeline (2D [L, C] layout matching ggml_conv_transpose_1d):
    //   AudioConv1D(K=3, pad=1, bias)
    //   -> SnakeBeta1D (x + sin(x * exp(alpha))^2 / (exp(beta) + eps))
    //   -> ConvTranspose1D(K=8, stride=4, crop(2,2), bias)
    //   -> AudioConv1D(K=3, pad=1, bias, clamp(-1, 1))
    const uint32_t L = 32, C0 = 16, C1 = 16, C2 = 8;
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, C0);
    ggml_tensor* w1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, C0, C1);
    ggml_tensor* b1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C1);
    ggml_tensor* alpha = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C1);
    ggml_tensor* beta = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C1);
    ggml_tensor* eps_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor* w_ct = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, C2, C1);
    ggml_tensor* b_ct = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C2);
    ggml_tensor* w_out = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, C2, 2);
    ggml_tensor* b_out = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);

    // 1. AudioConv1D + bias
    ggml_tensor* c1 = ggml_add(ctx, ggml_conv_1d(ctx, ggml_cast(ctx, w1, GGML_TYPE_F16), x, 1, 1, 1),
                               ggml_reshape_2d(ctx, b1, 1, C1));

    // 2. SnakeBeta1D: x + (1 / (exp(beta) + eps)) * sin(x * exp(alpha))^2
    ggml_tensor* ea = ggml_reshape_2d(ctx, ggml_exp(ctx, alpha), 1, C1);
    ggml_tensor* eb = ggml_reshape_2d(ctx, ggml_exp(ctx, beta), 1, C1);
    ggml_tensor* sn = ggml_sin(ctx, ggml_mul(ctx, c1, ea));
    ggml_tensor* sn2 = ggml_mul(ctx, sn, sn);
    ggml_tensor* denom = ggml_add(ctx, eb, ggml_repeat(ctx, eps_t, eb));
    ggml_tensor* snake = ggml_add(ctx, c1, ggml_div(ctx, sn2, denom));

    // 3. ConvTranspose1D(K=8, stride=4) + crop(2,2) + bias
    ggml_tensor* ct = ggml_conv_transpose_1d(ctx, w_ct, snake, 4, 0, 1);
    const int64_t ct_len = ct->ne[0] - 4;
    ggml_tensor* ct_crop = ggml_cont(ctx, ggml_view_2d(ctx, ct, ct_len, C2, ct->nb[1],
                                                       2u * sizeof(float)));
    ggml_tensor* ct_b = ggml_add(ctx, ct_crop, ggml_reshape_2d(ctx, b_ct, 1, C2));

    // 4. AudioConv1D(K=3, pad=1) + bias + clamp(-1, 1)
    ggml_tensor* final_c = ggml_add(ctx, ggml_conv_1d(ctx, ggml_cast(ctx, w_out, GGML_TYPE_F16), ct_b, 1, 1, 1),
                                    ggml_reshape_2d(ctx, b_out, 1, 2));
    ggml_tensor* out = ggml_clamp(ctx, final_c, -1.0f, 1.0f);

    auto xv = rand_vec(rng, C0 * L, -0.5f, 0.5f);
    auto w1v = rand_vec(rng, C1 * C0 * 3, -0.25f, 0.25f);
    auto b1v = rand_vec(rng, C1, -0.1f, 0.1f);
    auto alphav = rand_vec(rng, C1, -0.4f, 0.4f);
    auto betav = rand_vec(rng, C1, -0.4f, 0.4f);
    std::vector<float> epsv = {1e-9f};
    auto wctv = rand_vec(rng, C1 * C2 * 8, -0.2f, 0.2f);
    auto bctv = rand_vec(rng, C2, -0.1f, 0.1f);
    auto woutv = rand_vec(rng, 2 * C2 * 3, -0.25f, 0.25f);
    auto boutv = rand_vec(rng, 2, -0.1f, 0.1f);

    std::vector<float> got;
    run_graph_and_read(dev, ctx, out,
                       {{x, xv}, {w1, w1v}, {b1, b1v},
                        {alpha, alphav}, {beta, betav}, {eps_t, epsv},
                        {w_ct, wctv}, {b_ct, bctv}, {w_out, woutv}, {b_out, boutv}},
                       {}, got);

    auto r1 = cpu_ref_conv1d_ncl(xv, w1v, b1v.data(), 1, C0, L, C1, 3, 1, 1, 1, 1);
    std::vector<float> ea_v(C1), inv_eb_v(C1);
    for (uint32_t c = 0; c < C1; ++c) {
        ea_v[c] = std::exp(alphav[c]);
        inv_eb_v[c] = 1.0f / (std::exp(betav[c]) + 1e-9f);
    }
    auto r2 = cpu_ref_snake_1d_ncl(r1, ea_v.data(), inv_eb_v.data(), 1, C1, L);
    auto r3 = cpu_ref_conv_transpose_1d_ncl(r2, wctv, bctv.data(), 1, C1, L, C2, 8, 4, 2, 2);
    auto ref = cpu_ref_conv1d_ncl(r3, woutv, boutv.data(), 1, C2, static_cast<uint32_t>(ct_len), 2, 3, 1, 1, 1, 1,
                                  true, -1.0f, 1.0f);
    assert_close(ref, got, 8e-2f, "sd_p3_audio_vae_1d_conv_convtranspose_activation_parity");
    ggml_free(ctx);
}

TEST_CASE(sd_prec_f32_and_small_norm_preserve_f32) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    // 1. F32 x F32 MUL_MAT with explicit GGML_PREC_F32 must preserve FP32 precision
    //    instead of downcasting weights/activations to 7-bit BF16.
    {
        std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t M = 8, K = 64, N = 32;
        ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        ggml_tensor* y = ggml_mul_mat(ctx, w, x);
        y->op_params[0] = static_cast<int32_t>(GGML_PREC_F32);

        auto wv = rand_vec(rng, N * K, -1.0f, 1.0f);
        auto xv = rand_vec(rng, M * K, -1.0f, 1.0f);
        std::vector<float> got;
        run_graph_and_read(dev, ctx, y, {{w, wv}, {x, xv}}, {}, got);

        std::vector<float> ref(M * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += static_cast<double>(xv[m * K + k]) * static_cast<double>(wv[n * K + k]);
                }
                ref[m * N + n] = static_cast<float>(acc);
            }
        }
        assert_close(ref, got, 1e-4f, "sd_prec_f32_matmul");
        ggml_free(ctx);
    }

    // 2. Tiny standalone LayerNorm (hidden < 64) must preserve FP32 precision.
    {
        std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t M = 6, H = 16;
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M);
        ggml_tensor* s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* y = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), s), b);

        auto xv = rand_vec(rng, M * H, -2.0f, 2.0f);
        auto sv = rand_vec(rng, H, 0.5f, 1.5f);
        auto bv = rand_vec(rng, H, -0.5f, 0.5f);
        std::vector<float> got;
        run_graph_and_read(dev, ctx, y, {{x, xv}, {s, sv}, {b, bv}}, {}, got);

        std::vector<float> ref(M * H, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            double mean = 0.0;
            for (uint32_t h = 0; h < H; ++h) mean += xv[m * H + h];
            mean /= H;
            double var = 0.0;
            for (uint32_t h = 0; h < H; ++h) {
                double d = xv[m * H + h] - mean;
                var += d * d;
            }
            double inv = 1.0 / std::sqrt(var / H + 1e-5);
            for (uint32_t h = 0; h < H; ++h) {
                ref[m * H + h] = static_cast<float>((xv[m * H + h] - mean) * inv * sv[h] + bv[h]);
            }
        }
        assert_close(ref, got, 1e-4f, "sd_small_norm_f32");
        ggml_free(ctx);
    }

    // 3. GGML_OP_ACC (sub-slice accumulate) + GGML_UNARY_OP_ELU parity.
    {
        std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const int64_t W = 8, H = 6;
        ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, H);
        ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
        ggml_tensor* acc = ggml_acc(ctx, a, b, a->nb[1], a->nb[2], a->nb[3],
                                    static_cast<size_t>(1 * a->nb[1] + 2 * sizeof(float)));
        ggml_tensor* out = ggml_elu(ctx, acc);

        auto av = rand_vec(rng, static_cast<size_t>(W * H), -2.0f, 2.0f);
        auto bv = rand_vec(rng, 12u, -1.5f, 1.5f);
        std::vector<float> got;
        run_graph_and_read(dev, ctx, out, {{a, av}, {b, bv}}, {}, got);

        std::vector<float> ref = av;
        for (int64_t r = 0; r < 3; ++r) {
            for (int64_t c = 0; c < 4; ++c) {
                ref[static_cast<size_t>((1 + r) * W + (2 + c))] += bv[static_cast<size_t>(r * 4 + c)];
            }
        }
        for (float& v : ref) {
            v = (v > 0.0f) ? v : std::expm1(v);
        }
        assert_close(ref, got, 1e-5f, "sd_acc_elu_parity");
        ggml_free(ctx);
    }
}

TEST_CASE(sd_causal_vae_conv_scale_bias_adaln_and_prefix_kv_cpy) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    // 1. Asymmetric spatial PAD + reciprocal SCALE(1/128) -> CONV_2D(reshaped weight) -> SCALE(128) + bias
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t IC = 16, OC = 16, H = 6, W = 6;
        ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, 1, IC);
        ggml_tensor* w_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, IC, OC);
        ggml_tensor* bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);

        // Causal-style asymmetric right/bottom pad (pl=0, pr=1, pt=0, pb=1) + T=1 layout reshape
        ggml_tensor* xp = ggml_pad(ctx, x, 1, 1, 0, 0);
        ggml_tensor* x4 = ggml_reshape_4d(ctx, xp, W + 1, H + 1, IC, 1);
        ggml_tensor* xs = ggml_scale(ctx, x4, 1.0f / 128.0f);
        ggml_tensor* w_r = ggml_reshape_4d(ctx, w_raw, 3, 3, IC, OC);
        ggml_tensor* c = ggml_conv_2d(ctx, w_r, xs, 2, 2, 0, 0, 1, 1);
        ggml_tensor* cu = ggml_scale(ctx, c, 128.0f);
        ggml_tensor* out = ggml_add(ctx, cu, ggml_reshape_4d(ctx, bias, 1, 1, OC, 1));

        auto xv = rand_vec(rng, IC * H * W, -1.0f, 1.0f);
        auto bv = rand_vec(rng, OC, -0.2f, 0.2f);
        auto wf = rand_vec(rng, 3 * 3 * IC * OC, -0.2f, 0.2f);
        std::vector<ggml_fp16_t> wh(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) {
            wh[i] = ggml_fp32_to_fp16(wf[i]);
            wf[i] = ggml_fp16_to_fp32(wh[i]);
        }

        std::vector<float> got;
        run_graph_and_read(dev, ctx, out, {{x, xv}, {bias, bv}}, {{w_raw, wh}}, got);

        auto ref = cpu_ref_conv2d_nchw(xv, wf, bv.data(), 1, IC, H, W, OC,
                                       3, 3, 2, 2, 0, 1, 0, 1);
        assert_close(ref, got, 5e-2f, "sd_asym_pad_reciprocal_scale_conv");
        ggml_free(ctx);
    }

    // 2. Weightless LayerNorm + SCALE_BIAS(s, 1.0, 1.0) AdaLN -> Linear parity
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t H = 64, M = 8, N = 32;
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M);
        ggml_tensor* scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, N);
        ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);

        ggml_tensor* nrm = ggml_norm(ctx, x, 1e-6f);
        ggml_tensor* mod = ggml_mul(ctx, nrm, ggml_scale_bias(ctx, scale, 1.0f, 1.0f));
        ggml_tensor* out = ggml_add(ctx, ggml_mul_mat(ctx, w, mod), b);

        auto xv = rand_vec(rng, M * H, -1.0f, 1.0f);
        auto sv = rand_vec(rng, H, -0.5f, 0.5f);
        auto bv = rand_vec(rng, N, -0.2f, 0.2f);
        auto wf = rand_vec(rng, N * H, -0.2f, 0.2f);
        std::vector<ggml_fp16_t> wh(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) {
            wh[i] = ggml_fp32_to_fp16(wf[i]);
            wf[i] = ggml_fp16_to_fp32(wh[i]);
        }

        std::vector<float> got;
        run_graph_and_read(dev, ctx, out, {{x, xv}, {scale, sv}, {b, bv}}, {{w, wh}}, got);

        auto mod_ref = cpu_ref_adaln_zero(xv, nullptr, nullptr, sv.data(), nullptr,
                                          M, H, DiffusionNormKind::LayerNorm, 1e-6f, false);
        std::vector<float> ref(M * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                double acc = bv[n];
                for (uint32_t k = 0; k < H; ++k) {
                    acc += static_cast<double>(mod_ref[m * H + k]) * static_cast<double>(wf[n * H + k]);
                }
                ref[m * N + n] = static_cast<float>(acc);
            }
        }
        assert_close(ref, got, 5e-2f, "sd_scale_bias_adaln_linear");
        ggml_free(ctx);
    }

    // 3. Unweighted standalone LayerNorm + (1,2,3,0)/(3,0,1,2) channel-first/last RMSNorm round-trip
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t W = 4, H = 4, C = 64;
        ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, 1, C);
        ggml_tensor* gamma = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);

        ggml_tensor* nhwc = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 3, 0));
        ggml_tensor* nrm = ggml_mul(ctx, ggml_rms_norm(ctx, nhwc, 1e-6f), gamma);
        ggml_tensor* back = ggml_cont(ctx, ggml_permute(ctx, nrm, 3, 0, 1, 2));

        auto xv = rand_vec(rng, C * H * W, -1.0f, 1.0f);
        auto gv = rand_vec(rng, C, 0.5f, 1.5f);
        std::vector<float> got;
        run_graph_and_read(dev, ctx, back, {{x, xv}, {gamma, gv}}, {}, got);

        std::vector<float> ref(C * H * W, 0.0f);
        for (uint32_t hw = 0; hw < H * W; ++hw) {
            double ss = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                double v = xv[static_cast<size_t>(c) * H * W + hw];
                ss += v * v;
            }
            double inv = 1.0 / std::sqrt(ss / C + 1e-6);
            for (uint32_t c = 0; c < C; ++c) {
                ref[static_cast<size_t>(c) * H * W + hw] =
                    static_cast<float>(xv[static_cast<size_t>(c) * H * W + hw] * inv * gv[c]);
            }
        }
        assert_close(ref, got, 5e-2f, "sd_vae_permute_rmsnorm_roundtrip");
        ggml_free(ctx);
    }

    // 4. Raw head-major FLASH_ATTN_EXT with exclusive CPY(F32 -> F16) on K/V
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t D = 64, S_q = 16, S_kv = 24, H = 4;
        const float sc = 1.0f / std::sqrt(static_cast<float>(D));
        ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, S_q, H, 1);
        ggml_tensor* k_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, S_kv, H, 1);
        ggml_tensor* v_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, S_kv, H, 1);
        ggml_tensor* k_f16 = ggml_cpy(ctx, k_f32, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, S_kv, H, 1));
        ggml_tensor* v_f16 = ggml_cpy(ctx, v_f32, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, S_kv, H, 1));
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, q, k_f16, v_f16, nullptr, sc, 0.0f, 0.0f);

        auto qv = rand_vec(rng, H * S_q * D, -1.0f, 1.0f);
        auto kv = rand_vec(rng, H * S_kv * D, -1.0f, 1.0f);
        auto vv = rand_vec(rng, H * S_kv * D, -1.0f, 1.0f);
        std::vector<float> got;
        run_graph_and_read(dev, ctx, fa, {{q, qv}, {k_f32, kv}, {v_f32, vv}}, {}, got);

        std::vector<float> q_tok(qv.size()), k_tok(kv.size()), v_tok(vv.size());
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t s = 0; s < S_q; ++s)
                std::memcpy(q_tok.data() + (static_cast<size_t>(s) * H + h) * D,
                            qv.data() + (static_cast<size_t>(h) * S_q + s) * D, D * sizeof(float));
            for (uint32_t s = 0; s < S_kv; ++s) {
                std::memcpy(k_tok.data() + (static_cast<size_t>(s) * H + h) * D,
                            kv.data() + (static_cast<size_t>(h) * S_kv + s) * D, D * sizeof(float));
                std::memcpy(v_tok.data() + (static_cast<size_t>(s) * H + h) * D,
                            vv.data() + (static_cast<size_t>(h) * S_kv + s) * D, D * sizeof(float));
            }
        }
        auto ref = cpu_ref_joint_attention(q_tok, k_tok, v_tok, S_q, S_kv, H, H, D, sc);
        assert_close(ref, got, 5e-2f, "sd_raw_fa_peel_kv_cpy");
        ggml_free(ctx);
    }

    // 5. Linear2D Q/K/V -> JointAttention with gallocr-style buffer reuse between Q_proj and K_proj:
    //    resident-producer fixpoint hazard check must keep JointAttention fused without corrupting output.
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t D = 64, H = 4, C = D * H, S = 16;
        const float sc = 1.0f / std::sqrt(static_cast<float>(D));
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, S);
        ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C, C);
        ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C, C);
        ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C, C);

        ggml_tensor* q_lin = ggml_mul_mat(ctx, wq, x);
        ggml_tensor* q = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, q_lin, D, H, S, 1), 0, 2, 1, 3));
        ggml_tensor* k_lin = ggml_mul_mat(ctx, wk, x);
        ggml_tensor* k = ggml_cpy(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, k_lin, D, H, S, 1), 0, 2, 1, 3)),
                                  ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, S, H, 1));
        ggml_tensor* v_lin = ggml_mul_mat(ctx, wv, x);
        ggml_tensor* v = ggml_cpy(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, v_lin, D, H, S, 1), 0, 2, 1, 3),
                                  ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, S, H, 1));
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, q, k, v, nullptr, sc, 0.0f, 0.0f);
        ggml_tensor* out = ggml_reshape_2d(ctx, fa, C, S);

        auto xv = rand_vec(rng, S * C, -0.5f, 0.5f);
        auto make_w = [&](size_t n) {
            auto wf = rand_vec(rng, n, -0.15f, 0.15f);
            std::vector<ggml_fp16_t> wh(n);
            for (size_t i = 0; i < n; ++i) {
                wh[i] = ggml_fp32_to_fp16(wf[i]);
                wf[i] = ggml_fp16_to_fp32(wh[i]);
            }
            return std::make_pair(wf, wh);
        };
        auto [wqf, wqh] = make_w(C * C);
        auto [wkf, wkh] = make_w(C * C);
        auto [wvf, wvh] = make_w(C * C);

        std::vector<float> got;
        run_graph_and_read(dev, ctx, out, {{x, xv}}, {{wq, wqh}, {wk, wkh}, {wv, wvh}}, got);

        auto mm = [&](const std::vector<float>& w) {
            std::vector<float> y(S * C, 0.0f);
            for (uint32_t s = 0; s < S; ++s)
                for (uint32_t o = 0; o < C; ++o) {
                    double acc = 0.0;
                    for (uint32_t k0 = 0; k0 < C; ++k0) acc += xv[s * C + k0] * w[o * C + k0];
                    y[s * C + o] = static_cast<float>(acc);
                }
            return y;
        };
        auto q_ref = mm(wqf), k_ref = mm(wkf), v_ref = mm(wvf);
        auto ref = cpu_ref_joint_attention(q_ref, k_ref, v_ref, S, S, H, H, D, sc);
        assert_close(ref, got, 5e-2f, "sd_qkv_linear_joint_attn_resident_deferral");
        ggml_free(ctx);
    }

    // 6. Prefix-cached raw FA with token-major V (RESHAPE<-CPY<-PERMUTE(0,2,1,3)) + dynamic
    //    resident norm_w feeding FusedNormLinearGlu (verifies prepare_cpu_read & attn_v_is_token_major).
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t D = 64, H = 4, C = D * H, S_q = 16, S_kv = 24;
        const float sc = 1.0f / std::sqrt(static_cast<float>(D));
        ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, S_q, H, 1);
        ggml_tensor* k_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, S_kv, H, 1);
        ggml_tensor* v_tok = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, S_kv, 1);
        ggml_tensor* k_f16 = ggml_cpy(ctx, k_f32, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, S_kv, H, 1));
        ggml_tensor* v_f16 = ggml_reshape_4d(
            ctx,
            ggml_cpy(ctx, ggml_permute(ctx, v_tok, 0, 2, 1, 3),
                     ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, S_kv, H, 1)),
            D, S_kv, H, 1);
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, q, k_f16, v_f16, nullptr, sc, 0.0f, 0.0f);
        ggml_tensor* fa2d = ggml_reshape_2d(ctx, fa, C, S_q);

        // Dynamic scale computed via SCALE_BIAS feeding Norm -> MUL -> Linear -> SWIGLU
        ggml_tensor* s_raw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
        ggml_tensor* s_dyn = ggml_scale_bias(ctx, s_raw, 1.0f, 1.0f);
        ggml_tensor* nrm = ggml_mul(ctx, ggml_norm(ctx, fa2d, 1e-6f), s_dyn);
        ggml_tensor* w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C, C); // 2 * (C/2) for SwiGLU
        ggml_tensor* out = ggml_swiglu(ctx, ggml_mul_mat(ctx, w_up, nrm));

        auto qv = rand_vec(rng, H * S_q * D, -1.0f, 1.0f);
        auto kv = rand_vec(rng, H * S_kv * D, -1.0f, 1.0f);
        auto vv_tok = rand_vec(rng, S_kv * H * D, -1.0f, 1.0f);
        auto sv = rand_vec(rng, C, -0.3f, 0.3f);
        auto wf = rand_vec(rng, C * C, -0.15f, 0.15f);
        std::vector<ggml_fp16_t> wh(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) {
            wh[i] = ggml_fp32_to_fp16(wf[i]);
            wf[i] = ggml_fp16_to_fp32(wh[i]);
        }

        std::vector<float> got;
        run_graph_and_read(dev, ctx, out, {{q, qv}, {k_f32, kv}, {v_tok, vv_tok}, {s_raw, sv}},
                           {{w_up, wh}}, got);

        std::vector<float> q_tok(qv.size()), k_tok(kv.size());
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t s = 0; s < S_q; ++s)
                std::memcpy(q_tok.data() + (static_cast<size_t>(s) * H + h) * D,
                            qv.data() + (static_cast<size_t>(h) * S_q + s) * D, D * sizeof(float));
            for (uint32_t s = 0; s < S_kv; ++s)
                std::memcpy(k_tok.data() + (static_cast<size_t>(s) * H + h) * D,
                            kv.data() + (static_cast<size_t>(h) * S_kv + s) * D, D * sizeof(float));
        }
        auto fa_ref = cpu_ref_joint_attention(q_tok, k_tok, vv_tok, S_q, S_kv, H, H, D, sc);
        auto nrm_ref = cpu_ref_adaln_zero(fa_ref, nullptr, nullptr, sv.data(), nullptr,
                                          S_q, C, DiffusionNormKind::LayerNorm, 1e-6f, false);
        const uint32_t FFN = C / 2u;
        std::vector<float> ref(S_q * FFN, 0.0f);
        for (uint32_t s = 0; s < S_q; ++s) {
            for (uint32_t j = 0; j < FFN; ++j) {
                double g = 0.0, u = 0.0;
                for (uint32_t k0 = 0; k0 < C; ++k0) {
                    g += static_cast<double>(nrm_ref[s * C + k0]) * wf[j * C + k0];
                    u += static_cast<double>(nrm_ref[s * C + k0]) * wf[(FFN + j) * C + k0];
                }
                const double silu = g / (1.0 + std::exp(-g));
                ref[s * FFN + j] = static_cast<float>(silu * u);
            }
        }
        // Multi-stage BF16 chain (FA -> LayerNorm -> MatMul -> quadratic SwiGLU) reaches
        // |ref| ~ 13.7 where 1 BF16 ULP is 0.0625; check combined atol + BF16 rtol + cosine.
        assert_close_bf16_rel(ref, got, 5e-2f, 1.5e-2f, 0.9999,
                              "sd_token_major_v_and_dynamic_norm_glu");
        ggml_free(ctx);
    }
}

TEST_CASE(sd_conv2d_silu_pool2d_and_q8_conv) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    // 1. Conv2D(1x1, spatial M-sharded) + Bias + SiLU -> Pool2D(Max 5x5 s=1 p=2)
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t N = 1, IC = 32, OC = 32, H = 16, W = 16;
        ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, IC, N);
        ggml_tensor* w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 1, 1, IC, OC);
        ggml_tensor* b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, OC, 1);
        ggml_tensor* c = ggml_conv_2d_direct(ctx, w, x, 1, 1, 0, 0, 1, 1);
        ggml_tensor* cb = ggml_add(ctx, c, b);
        ggml_tensor* s = ggml_silu(ctx, cb);
        ggml_tensor* out = ggml_pool_2d(ctx, s, GGML_OP_POOL_MAX, 5, 5, 1, 1, 2.0f, 2.0f);

        auto xv = rand_vec(rng, N * IC * H * W, -1.0f, 1.0f);
        auto wf = rand_vec(rng, OC * IC, -0.25f, 0.25f);
        auto bv = rand_vec(rng, OC, -0.1f, 0.1f);
        std::vector<ggml_fp16_t> wh(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) {
            wh[i] = ggml_fp32_to_fp16(wf[i]);
            wf[i] = ggml_fp16_to_fp32(wh[i]);
        }
        std::vector<float> got;
        run_graph_and_read(dev, ctx, out, {{x, xv}, {b, bv}}, {{w, wh}}, got);

        auto conv_ref = cpu_ref_conv2d_nchw(xv, wf, bv.data(), N, IC, H, W, OC, 1, 1,
                                            1, 1, 0, 0, 0, 0, 1, 1, nullptr, DiffusionActKind::Silu);
        std::vector<float> ref(conv_ref.size(), -std::numeric_limits<float>::max());
        for (uint32_t ch = 0; ch < OC; ++ch) {
            for (uint32_t oy = 0; oy < H; ++oy) {
                for (uint32_t ox = 0; ox < W; ++ox) {
                    float best = -std::numeric_limits<float>::max();
                    for (int dy = -2; dy <= 2; ++dy) {
                        const int iy = static_cast<int>(oy) + dy;
                        if (iy < 0 || iy >= static_cast<int>(H)) continue;
                        for (int dx = -2; dx <= 2; ++dx) {
                            const int ix = static_cast<int>(ox) + dx;
                            if (ix < 0 || ix >= static_cast<int>(W)) continue;
                            best = std::max(best, conv_ref[(ch * H + static_cast<uint32_t>(iy)) * W + static_cast<uint32_t>(ix)]);
                        }
                    }
                    ref[(ch * H + oy) * W + ox] = best;
                }
            }
        }
        assert_close(ref, got, 5e-2f, "sd_conv2d_silu_pool2d");
        ggml_free(ctx);
    }

    // 2. Q8_0 weight-first 1x1 NHWC Conv2D + Bias + SiLU (matches FusedConv2D DQ2 W8G32)
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t N = 1, IC = 32, OC = 32, H = 8, W = 8;
        ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, IC, N);
        ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, IC, OC);
        ggml_tensor* b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, OC, 1);

        ggml_tensor* nhwc = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        ggml_tensor* x2 = ggml_reshape_2d(ctx, nhwc, IC, N * H * W);
        ggml_tensor* mm = ggml_mul_mat(ctx, w, x2);
        ggml_tensor* y4 = ggml_reshape_4d(ctx, mm, OC, W, H, N);
        ggml_tensor* y_nchw = ggml_cont(ctx, ggml_permute(ctx, y4, 2, 0, 1, 3));
        ggml_tensor* out = ggml_silu(ctx, ggml_add(ctx, y_nchw, b));

        auto xv = rand_vec(rng, N * IC * H * W, -1.0f, 1.0f);
        auto wf = rand_vec(rng, OC * IC, -0.25f, 0.25f);
        auto bv = rand_vec(rng, OC, -0.1f, 0.1f);
        std::vector<uint8_t> wq(ggml_nbytes(w));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wq.data(), 0, OC, IC, nullptr);

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(backend != nullptr);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ASSERT_TRUE(wbuf != nullptr);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
        ggml_backend_tensor_set(b, bv.data(), 0, bv.size() * sizeof(float));

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 256, false);
        ggml_build_forward_expand(gf, out);
        ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
        std::vector<float> got(N * OC * H * W);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

        auto ref = cpu_ref_conv2d_nchw(xv, wf, bv.data(), N, IC, H, W, OC, 1, 1,
                                       1, 1, 0, 0, 0, 0, 1, 1, nullptr, DiffusionActKind::Silu);
        assert_close(ref, got, 6e-2f, "sd_q8_conv1x1_nhwc_silu");

        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
}

TEST_CASE(sd_umt5_rel_bias_wan_per_frame_and_causal_conv3d) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    // 7. UMT5-XXL manual attention with per-head T5 relative position bias + pad mask + K sqrt(D) scale
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t D = 64, H = 4, C = D * H, S = 16, n_bkt = 32;
        const float k_sc = std::sqrt(static_cast<float>(D));
        const float inv_sc = 1.0f / k_sc;

        ggml_tensor* q_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, S, 1);
        ggml_tensor* k_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, S, 1);
        ggml_tensor* v_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, S, 1);
        ggml_tensor* rel_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, n_bkt);
        ggml_tensor* bkt = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, S, S);
        ggml_tensor* pad_m = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, 1, 1);

        ggml_tensor* bkt_1d = ggml_reshape_3d(ctx, ggml_reshape_1d(ctx, bkt, S * S), S * S, 1, 1);
        ggml_tensor* bias_emb = ggml_reshape_3d(ctx, ggml_get_rows(ctx, rel_w, bkt_1d), H, S, S);
        ggml_tensor* bias = ggml_cont(ctx, ggml_permute(ctx, bias_emb, 2, 0, 1, 3));
        ggml_tensor* mask = ggml_add(ctx, ggml_repeat(ctx, pad_m, bias), bias);

        ggml_tensor* k_scaled = ggml_scale(ctx, k_in, k_sc);
        ggml_tensor* qh = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, q_in, D, H, S, 1), 0, 2, 1, 3)), D, S, H);
        ggml_tensor* kh = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, k_scaled, D, H, S, 1), 0, 2, 1, 3)), D, S, H);
        ggml_tensor* vh = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, v_in, D, H, S, 1), 1, 2, 0, 3)), S, D, H);

        ggml_tensor* kq = ggml_mul_mat(ctx, kh, qh);
        kq = ggml_scale(ctx, kq, inv_sc);
        kq = ggml_add(ctx, kq, mask);
        kq = ggml_soft_max(ctx, kq);
        ggml_tensor* kqv = ggml_mul_mat(ctx, vh, kq);
        kqv = ggml_reshape_4d(ctx, kqv, D, S, H, 1);
        kqv = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3));
        ggml_tensor* out = ggml_reshape_3d(ctx, kqv, C, S, 1);

        auto qv = rand_vec(rng, S * C, -0.5f, 0.5f);
        auto kv = rand_vec(rng, S * C, -0.5f, 0.5f);
        auto vv = rand_vec(rng, S * C, -0.5f, 0.5f);
        auto rw = rand_vec(rng, n_bkt * H, -0.4f, 0.4f);
        std::vector<float> pm(S * S, 0.0f);
        std::vector<int32_t> bv(S * S, 0);
        for (uint32_t iq = 0; iq < S; ++iq) {
            for (uint32_t ik = 0; ik < S; ++ik) {
                pm[iq * S + ik] = (ik >= S - 2u) ? -1e9f : 0.0f;
                bv[iq * S + ik] = static_cast<int32_t>((iq * 3u + ik * 5u) % n_bkt);
            }
        }

        // Run graph with I32 buckets tensor uploaded manually
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(be != nullptr);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ASSERT_TRUE(buf != nullptr);
        ggml_backend_tensor_set(q_in, qv.data(), 0, qv.size() * sizeof(float));
        ggml_backend_tensor_set(k_in, kv.data(), 0, kv.size() * sizeof(float));
        ggml_backend_tensor_set(v_in, vv.data(), 0, vv.size() * sizeof(float));
        ggml_backend_tensor_set(rel_w, rw.data(), 0, rw.size() * sizeof(float));
        ggml_backend_tensor_set(bkt, bv.data(), 0, bv.size() * sizeof(int32_t));
        ggml_backend_tensor_set(pad_m, pm.data(), 0, pm.size() * sizeof(float));
        ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
        std::vector<float> got(S * C);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_free(be);

        // Exact FP32 reference
        std::vector<float> ref(S * C, 0.0f);
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t iq = 0; iq < S; ++iq) {
                std::vector<float> sc(S, 0.0f);
                float mx = -1e30f;
                for (uint32_t ik = 0; ik < S; ++ik) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d)
                        dot += static_cast<double>(qv[(iq * H + h) * D + d]) * kv[(ik * H + h) * D + d];
                    const int32_t bi = bv[iq * S + ik];
                    sc[ik] = static_cast<float>(dot) + pm[iq * S + ik] + rw[static_cast<size_t>(bi) * H + h];
                    mx = std::max(mx, sc[ik]);
                }
                double sum = 0.0;
                for (uint32_t ik = 0; ik < S; ++ik) { sc[ik] = std::exp(sc[ik] - mx); sum += sc[ik]; }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t ik = 0; ik < S; ++ik)
                        acc += (sc[ik] / sum) * static_cast<double>(vv[(ik * H + h) * D + d]);
                    ref[(iq * H + h) * D + d] = static_cast<float>(acc);
                }
            }
        }
        assert_close(ref, got, 4e-2f, "sd_umt5_manual_attn_rel_pos_bias");
        ggml_free(ctx);
    }

    // 8. Wan2.2-TI2V per-frame 3D AdaLN + GatedResidual ([H, 1, T, 1] modulation)
    {
        std::vector<uint8_t> mem(8 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t H = 64, Sf = 8, T = 3, M = Sf * T;
        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, M, 1);
        ggml_tensor* scale = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, 1, T, 1);
        ggml_tensor* shift = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, 1, T, 1);
        ggml_tensor* gate = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, 1, T, 1);

        ggml_tensor* xn = ggml_reshape_4d(ctx, ggml_norm(ctx, x, 1e-6f), H, Sf, T, 1);
        ggml_tensor* y = ggml_add(ctx, ggml_add(ctx, xn, ggml_mul(ctx, xn, scale)), shift);
        y = ggml_reshape_3d(ctx, y, H, M, 1);
        ggml_tensor* y4 = ggml_reshape_4d(ctx, y, H, Sf, T, 1);
        ggml_tensor* gmul = ggml_reshape_3d(ctx, ggml_mul(ctx, y4, gate), H, M, 1);
        ggml_tensor* out = ggml_add(ctx, x, gmul);

        auto xv = rand_vec(rng, M * H, -1.0f, 1.0f);
        auto scv = rand_vec(rng, T * H, -0.3f, 0.3f);
        auto shv = rand_vec(rng, T * H, -0.2f, 0.2f);
        auto gtv = rand_vec(rng, T * H, -0.5f, 0.5f);
        std::vector<float> got;
        run_graph_and_read(dev, ctx, out, {{x, xv}, {scale, scv}, {shift, shv}, {gate, gtv}}, {}, got);

        std::vector<float> ref(M * H, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> xf(xv.begin() + static_cast<ptrdiff_t>(t * Sf * H),
                                  xv.begin() + static_cast<ptrdiff_t>((t + 1u) * Sf * H));
            auto yf = cpu_ref_adaln_zero(xf, nullptr, nullptr,
                                         scv.data() + t * H, shv.data() + t * H,
                                         Sf, H, DiffusionNormKind::LayerNorm, 1e-6f, false);
            for (uint32_t m = 0; m < Sf; ++m)
                for (uint32_t h = 0; h < H; ++h)
                    ref[(t * Sf + m) * H + h] = xf[m * H + h] + yf[m * H + h] * gtv[t * H + h];
        }
        assert_close(ref, got, 4e-2f, "sd_wan_per_frame_3d_adaln_gres");
        ggml_free(ctx);
    }

    // 9. Wan2.2_VAE CausalConv3D (PAD + IM2COL_3D + MUL_MAT + bias + SiLU) + 3D RMS_norm permute
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t IW = 6, IH = 4, ID = 3, IC = 16, OC = 16, KW = 3, KH = 3, KD = 3;
        ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, IW, IH, ID, IC);
        ggml_tensor* w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, KW, KH, KD, IC * OC);
        ggml_tensor* b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, 1, OC);
        ggml_tensor* gamma = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);

        // Causal pad: lp0=1,rp0=1, lp1=1,rp1=1, lp2=2,rp2=0
        ggml_tensor* xp = ggml_pad_ext(ctx, x, 1, 1, 1, 1, 2, 0, 0, 0);
        ggml_tensor* c3 = ggml_conv_3d(ctx, w, xp, IC, 1, 1, 1, 0, 0, 0, 1, 1, 1);
        c3 = ggml_silu(ctx, ggml_add(ctx, c3, b));
        // 3D RMS_norm: permute [W,H,T,C] -> [C,W,H,T] -> rms_norm -> mul(gamma) -> permute back
        ggml_tensor* nhwc = ggml_cont(ctx, ggml_permute(ctx, c3, 1, 2, 3, 0));
        nhwc = ggml_mul(ctx, ggml_rms_norm(ctx, nhwc, 1e-6f), gamma);
        ggml_tensor* out = ggml_cont(ctx, ggml_permute(ctx, nhwc, 3, 0, 1, 2));

        auto xv = rand_vec(rng, IC * ID * IH * IW, -0.5f, 0.5f);
        auto wf = rand_vec(rng, OC * IC * KD * KH * KW, -0.15f, 0.15f);
        std::vector<ggml_fp16_t> wh(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) {
            wh[i] = ggml_fp32_to_fp16(wf[i]);
            wf[i] = ggml_fp16_to_fp32(wh[i]);
        }
        auto bv = rand_vec(rng, OC, -0.1f, 0.1f);
        auto gv = rand_vec(rng, OC, 0.5f, 1.5f);

        std::vector<float> got;
        run_graph_and_read(dev, ctx, out, {{x, xv}, {b, bv}, {gamma, gv}}, {{w, wh}}, got);

        // Exact FP32 reference for CausalConv3D + SiLU + 3D channel RMS_norm
        std::vector<float> conv_ref(OC * ID * IH * IW, 0.0f);
        for (uint32_t oc = 0; oc < OC; ++oc) {
            for (uint32_t od = 0; od < ID; ++od) {
                for (uint32_t oy = 0; oy < IH; ++oy) {
                    for (uint32_t ox = 0; ox < IW; ++ox) {
                        double acc = bv[oc];
                        for (uint32_t ic = 0; ic < IC; ++ic) {
                            for (uint32_t kd = 0; kd < KD; ++kd) {
                                const int id = static_cast<int>(od) + static_cast<int>(kd) - 2;
                                if (id < 0 || id >= static_cast<int>(ID)) continue;
                                for (uint32_t ky = 0; ky < KH; ++ky) {
                                    const int iy = static_cast<int>(oy) + static_cast<int>(ky) - 1;
                                    if (iy < 0 || iy >= static_cast<int>(IH)) continue;
                                    for (uint32_t kx = 0; kx < KW; ++kx) {
                                        const int ix = static_cast<int>(ox) + static_cast<int>(kx) - 1;
                                        if (ix < 0 || ix >= static_cast<int>(IW)) continue;
                                        const size_t xidx = (((size_t(ic) * ID + size_t(id)) * IH + size_t(iy)) * IW + size_t(ix));
                                        const size_t widx = ((((size_t(oc) * IC + ic) * KD + kd) * KH + ky) * KW + kx);
                                        acc += static_cast<double>(xv[xidx]) * wf[widx];
                                    }
                                }
                            }
                        }
                        const float v = static_cast<float>(acc);
                        conv_ref[(((size_t(oc) * ID + od) * IH + oy) * IW + ox)] = v / (1.0f + std::exp(-v));
                    }
                }
            }
        }
        std::vector<float> ref(OC * ID * IH * IW, 0.0f);
        for (uint32_t od = 0; od < ID; ++od) {
            for (uint32_t oy = 0; oy < IH; ++oy) {
                for (uint32_t ox = 0; ox < IW; ++ox) {
                    double sq = 0.0;
                    for (uint32_t oc = 0; oc < OC; ++oc) {
                        const float v = conv_ref[(((size_t(oc) * ID + od) * IH + oy) * IW + ox)];
                        sq += static_cast<double>(v) * v;
                    }
                    const float inv = 1.0f / std::sqrt(static_cast<float>(sq / OC) + 1e-6f);
                    for (uint32_t oc = 0; oc < OC; ++oc) {
                        const size_t idx = (((size_t(oc) * ID + od) * IH + oy) * IW + ox);
                        ref[idx] = conv_ref[idx] * inv * gv[oc];
                    }
                }
            }
        }
        assert_close(ref, got, 5e-2f, "sd_wan_vae_causal_conv3d_and_rmsnorm");
        ggml_free(ctx);
    }

    // 10. M=1 dynamic residual ADD after Linear (e.g. dual time_in + ref_time_in embedders)
    //     must NOT be misclassified as a static bias leaf.
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t K = 512, N = 512;
        ggml_tensor* x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_tensor* x2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_tensor* w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, N);
        ggml_tensor* w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, N);
        ggml_tensor* y1 = ggml_mul_mat(ctx, w1, x1);
        ggml_tensor* y2 = ggml_mul_mat(ctx, w2, x2);
        ggml_tensor* out = ggml_add(ctx, y1, y2);

        auto x1v = rand_vec(rng, K, -0.5f, 0.5f);
        auto x2v = rand_vec(rng, K, -0.5f, 0.5f);
        auto w1f = rand_vec(rng, N * K, -0.1f, 0.1f);
        auto w2f = rand_vec(rng, N * K, -0.1f, 0.1f);
        std::vector<ggml_fp16_t> w1h(w1f.size()), w2h(w2f.size());
        for (size_t i = 0; i < w1f.size(); ++i) {
            w1h[i] = ggml_fp32_to_fp16(w1f[i]);
            w1f[i] = ggml_fp16_to_fp32(w1h[i]);
            w2h[i] = ggml_fp32_to_fp16(w2f[i]);
            w2f[i] = ggml_fp16_to_fp32(w2h[i]);
        }

        std::vector<float> got;
        run_graph_and_read(dev, ctx, out, {{x1, x1v}, {x2, x2v}}, {{w1, w1h}, {w2, w2h}}, got);

        std::vector<float> ref(N, 0.0f);
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(x1v[k]) * w1f[n * K + k] +
                       static_cast<double>(x2v[k]) * w2f[n * K + k];
            }
            ref[n] = static_cast<float>(acc);
        }
        assert_close(ref, got, 4e-2f, "sd_m1_linear_dynamic_add_not_static_bias");
        ggml_free(ctx);
    }
}

TEST_CASE(sd_ltxav_neox_rope_gated_attn_and_gemma4_manual_sdpa) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    // 1. Single-head flattened NeoX PE RoPE (H=1 Pattern B + CONT(PERMUTE)) +
    //    Per-head attention gating: out4 [D,H,S,1] * (2 * sigmoid(gate_logits [H,S,1]))
    {
        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t S = 8, H = 4, D = 64, half = D / 2u;
        const uint32_t SH = S * H;
        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H * D, S, 1);
        ggml_tensor* pe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, half, SH);
        ggml_tensor* g_logits = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, S, 1);

        // apply_hidden_rope (per-head flattened [D, 1, S*H, 1] -> CONT(PERMUTE) -> NeoX Pattern B)
        ggml_tensor* x_flat = ggml_reshape_4d(ctx, x, D, 1, SH, 1);
        ggml_tensor* x_perm = ggml_cont(ctx, ggml_permute(ctx, x_flat, 0, 2, 1, 3));
        ggml_tensor* x_0 = ggml_view_3d(ctx, x_perm, half, SH, 1, x_perm->nb[1], x_perm->nb[2], 0);
        ggml_tensor* x_1 = ggml_view_3d(ctx, x_perm, half, SH, 1, x_perm->nb[1], x_perm->nb[2], half * x_perm->nb[0]);
        ggml_tensor* pe_2 = ggml_cont(ctx, ggml_permute(ctx, pe, 2, 3, 0, 1));
        ggml_tensor* c_t = ggml_view_2d(ctx, pe_2, half, SH, pe_2->nb[1], 0);
        ggml_tensor* s_t = ggml_view_2d(ctx, pe_2, half, SH, pe_2->nb[1], pe_2->nb[3]);
        ggml_tensor* p0 = ggml_sub(ctx, ggml_mul(ctx, x_0, c_t), ggml_mul(ctx, x_1, s_t));
        ggml_tensor* p1 = ggml_add(ctx, ggml_mul(ctx, x_0, s_t), ggml_mul(ctx, x_1, c_t));
        ggml_tensor* roped = ggml_concat(ctx, p0, p1, 0);
        ggml_tensor* out4 = ggml_reshape_4d(ctx, roped, D, H, S, 1);

        // Per-head gating: sigmoid(g_logits) * 2.0 -> reshape [1, H, S, 1] -> mul(out4, gates) -> [H*D, S, 1]
        ggml_tensor* gates = ggml_sigmoid(ctx, g_logits);
        gates = ggml_scale(ctx, gates, 2.0f);
        gates = ggml_reshape_4d(ctx, gates, 1, H, S, 1);
        ggml_tensor* gated = ggml_mul(ctx, out4, gates);
        ggml_tensor* out = ggml_reshape_3d(ctx, gated, H * D, S, 1);

        auto xv = rand_vec(rng, S * H * D, -1.0f, 1.0f);
        auto gv = rand_vec(rng, S * H, -1.5f, 1.5f);
        std::vector<float> pev(static_cast<size_t>(SH) * half * 4u, 0.0f);
        for (uint32_t t = 0; t < SH; ++t) {
            for (uint32_t p = 0; p < half; ++p) {
                const float ang = 0.07f * static_cast<float>(t) * (1.0f + 0.05f * static_cast<float>(p));
                const float cv = std::cos(ang), sv = std::sin(ang);
                const size_t base = (static_cast<size_t>(t) * half + p) * 4u;
                pev[base + 0] = cv;
                pev[base + 1] = -sv;
                pev[base + 2] = sv;
                pev[base + 3] = cv;
            }
        }

        std::vector<float> got;
        run_graph_and_read(dev, ctx, out, {{x, xv}, {pe, pev}, {g_logits, gv}}, {}, got);

        std::vector<float> ref(S * H * D, 0.0f);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t h = 0; h < H; ++h) {
                const uint32_t row = s * H + h;
                const float gate = 2.0f / (1.0f + std::exp(-gv[row]));
                for (uint32_t p = 0; p < half; ++p) {
                    const size_t base = (static_cast<size_t>(row) * half + p) * 4u;
                    const float cv = pev[base + 0];
                    const float sv = pev[base + 2];
                    const float x0 = xv[row * D + p];
                    const float x1 = xv[row * D + half + p];
                    ref[row * D + p] = (x0 * cv - x1 * sv) * gate;
                    ref[row * D + half + p] = (x0 * sv + x1 * cv) * gate;
                }
            }
        }
        assert_close(ref, got, 4e-2f, "sd_ltxav_neox_rope_and_gated_head_mul");
        ggml_free(ctx);
    }

    // 2. Native GGML_OP_ROPE (with freq_factors) + 4D Q-scaled/V-normed manual GQA SDPA + layer_scalar MUL
    {
        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t S = 12, H_q = 4, H_kv = 2, D = 64;
        ggml_tensor* q_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H_q, S, 1);
        ggml_tensor* k_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H_kv, S, 1);
        ggml_tensor* v_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H_kv, S, 1);
        ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        ggml_tensor* ff = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D / 2u);
        ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S);
        ggml_tensor* lscalar = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

        ggml_tensor* v_n = ggml_rms_norm(ctx, v_in, 1e-6f);
        ggml_tensor* q_r = ggml_rope_ext(ctx, q_in, pos, ff, static_cast<int>(D), GGML_ROPE_TYPE_NEOX,
                                         8192, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor* k_r = ggml_rope_ext(ctx, k_in, pos, ff, static_cast<int>(D), GGML_ROPE_TYPE_NEOX,
                                         8192, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        // Unscaled attention pattern: scale Q by sqrt(D), then scale KQ by 1/sqrt(D) -> effective scale = 1.0
        ggml_tensor* q_sc = ggml_scale(ctx, q_r, std::sqrt(static_cast<float>(D)));
        ggml_tensor* q_h = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, q_sc, 0, 2, 1, 3)), D, S, H_q);
        ggml_tensor* k_h = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, k_r, 0, 2, 1, 3)), D, S, H_kv);
        ggml_tensor* v_h = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, v_n, 1, 2, 0, 3)), S, D, H_kv);
        ggml_tensor* kq = ggml_mul_mat(ctx, k_h, q_h);
        kq = ggml_scale(ctx, kq, 1.0f / std::sqrt(static_cast<float>(D)));
        kq = ggml_add(ctx, kq, mask);
        kq = ggml_soft_max(ctx, kq);
        ggml_tensor* kqv = ggml_mul_mat(ctx, v_h, kq);
        kqv = ggml_reshape_4d(ctx, kqv, D, S, H_q, 1);
        kqv = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3));
        kqv = ggml_reshape_3d(ctx, kqv, H_q * D, S, 1);
        ggml_tensor* out = ggml_mul(ctx, kqv, lscalar);

        auto qv = rand_vec(rng, S * H_q * D, -0.4f, 0.4f);
        auto kv = rand_vec(rng, S * H_kv * D, -0.4f, 0.4f);
        auto vv = rand_vec(rng, S * H_kv * D, -0.5f, 0.5f);
        std::vector<int32_t> pos_v(S);
        for (uint32_t s = 0; s < S; ++s) pos_v[s] = static_cast<int32_t>(s);
        std::vector<float> ff_v(D / 2u, 1.0f);
        for (uint32_t p = D / 4u; p < D / 2u; ++p) ff_v[p] = 1e30f; // partial rotary (Gemma4 global style)
        std::vector<float> mask_v(S * S, 0.0f);
        for (uint32_t iq = 0; iq < S; ++iq)
            for (uint32_t ik = iq + 1u; ik < S; ++ik)
                mask_v[iq * S + ik] = -1e9f;
        std::vector<float> ls_v{0.625f};

        std::vector<float> got;
        run_graph_and_read(dev, ctx, out,
                           {{q_in, qv}, {k_in, kv}, {v_in, vv}, {ff, ff_v}, {mask, mask_v}, {lscalar, ls_v}},
                           {}, got, {{pos, pos_v}});

        // Exact FP32 reference: partial NeoX RoPE (freq_factors) + v_norm + unscaled causal GQA SDPA + layer_scalar
        auto apply_neox_rope_ref = [&](const std::vector<float>& src, uint32_t H) {
            std::vector<float> dst = src;
            const uint32_t half_d = D / 2u;
            for (uint32_t s = 0; s < S; ++s) {
                for (uint32_t p = 0; p < half_d; ++p) {
                    const float inv_f = std::pow(10000.0f, -2.0f * static_cast<float>(p) / static_cast<float>(D)) / ff_v[p];
                    const float ang = static_cast<float>(pos_v[s]) * inv_f;
                    const float cv = std::cos(ang), sv = std::sin(ang);
                    for (uint32_t h = 0; h < H; ++h) {
                        const size_t base = (static_cast<size_t>(s) * H + h) * D;
                        const float x0 = src[base + p];
                        const float x1 = src[base + half_d + p];
                        dst[base + p] = x0 * cv - x1 * sv;
                        dst[base + half_d + p] = x0 * sv + x1 * cv;
                    }
                }
            }
            return dst;
        };
        auto qr_ref = apply_neox_rope_ref(qv, H_q);
        auto kr_ref = apply_neox_rope_ref(kv, H_kv);
        std::vector<float> vn_ref(vv.size(), 0.0f);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t h = 0; h < H_kv; ++h) {
                const size_t base = (static_cast<size_t>(s) * H_kv + h) * D;
                double sq = 0.0;
                for (uint32_t d = 0; d < D; ++d) sq += static_cast<double>(vv[base + d]) * vv[base + d];
                const float inv = 1.0f / std::sqrt(static_cast<float>(sq / D) + 1e-6f);
                for (uint32_t d = 0; d < D; ++d) vn_ref[base + d] = vv[base + d] * inv;
            }
        }
        std::vector<float> ref(static_cast<size_t>(S) * H_q * D, 0.0f);
        const uint32_t gqa = H_q / H_kv;
        for (uint32_t h = 0; h < H_q; ++h) {
            const uint32_t kh = h / gqa;
            for (uint32_t iq = 0; iq < S; ++iq) {
                std::vector<float> sc(S, 0.0f);
                float mx = -1e30f;
                for (uint32_t ik = 0; ik < S; ++ik) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        dot += static_cast<double>(qr_ref[(iq * H_q + h) * D + d]) *
                               static_cast<double>(kr_ref[(ik * H_kv + kh) * D + d]);
                    }
                    // Effective scale = sqrt(D) * (1/sqrt(D)) = 1.0
                    sc[ik] = static_cast<float>(dot) + mask_v[iq * S + ik];
                    mx = std::max(mx, sc[ik]);
                }
                double se = 0.0;
                for (uint32_t ik = 0; ik < S; ++ik) { sc[ik] = std::exp(sc[ik] - mx); se += sc[ik]; }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t ik = 0; ik < S; ++ik) {
                        acc += (sc[ik] / se) * static_cast<double>(vn_ref[(ik * H_kv + kh) * D + d]);
                    }
                    ref[(iq * H_q + h) * D + d] = static_cast<float>(acc) * ls_v[0];
                }
            }
        }
        assert_close(ref, got, 4e-2f, "sd_gemma4_rope_4d_sdpa_layer_scalar");
        ggml_free(ctx);
    }
}

TEST_CASE(sd_strided_mod_postln_rope_convtr_and_view_regressions) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    // 1. Strided per-token modulation (ADD(REPEAT(table), REPEAT(timestep)) -> VIEW -> PERMUTE(0,2,1,3)
    //    -> AdaLNZero + Linear + GatedResidual) — pure-topological multi-token DiT modulation path.
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t M = 16, H = 64, coeff = 6;
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M);
        ggml_tensor* ts = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H * coeff, M);
        ggml_tensor* tbl = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, coeff, 1);
        ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);

        ggml_tensor* t3 = ggml_reshape_3d(ctx, ts, H, coeff, M);
        ggml_tensor* s3 = ggml_reshape_3d(ctx, tbl, H, coeff, 1);
        ggml_tensor* e3 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, coeff, M);
        ggml_tensor* mod_all = ggml_add(ctx, ggml_repeat(ctx, s3, e3), ggml_repeat(ctx, t3, e3));
        auto slice_mod = [&](uint32_t idx) {
            ggml_tensor* v = ggml_view_3d(ctx, mod_all, H, 1, M, H * sizeof(float),
                                          coeff * H * sizeof(float), idx * H * sizeof(float));
            return ggml_permute(ctx, v, 0, 2, 1, 3);
        };
        ggml_tensor* sh = slice_mod(0);
        ggml_tensor* sc = slice_mod(1);
        ggml_tensor* gt = slice_mod(2);
        ggml_tensor* xn = ggml_rms_norm(ctx, x, 1e-6f);
        ggml_tensor* xm = ggml_add(ctx, ggml_add(ctx, xn, ggml_mul(ctx, xn, sc)), sh);
        ggml_tensor* proj = ggml_mul_mat(ctx, w, xm);
        ggml_tensor* out = ggml_add(ctx, x, ggml_mul(ctx, proj, gt));

        auto xv = rand_vec(rng, M * H, -1.0f, 1.0f);
        auto tsv = rand_vec(rng, M * coeff * H, -0.25f, 0.25f);
        auto tblv = rand_vec(rng, coeff * H, -0.2f, 0.2f);
        auto wf = rand_vec(rng, H * H, -0.15f, 0.15f);
        std::vector<ggml_fp16_t> wh(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) {
            wh[i] = ggml_fp32_to_fp16(wf[i]);
            wf[i] = ggml_fp16_to_fp32(wh[i]);
        }

        std::vector<float> got;
        run_graph_and_read(dev, ctx, out, {{x, xv}, {ts, tsv}, {tbl, tblv}}, {{w, wh}}, got);

        std::vector<float> sh_f(M * H), sc_f(M * H), gt_f(M * H);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < H; ++h) {
                sh_f[m * H + h] = tsv[(m * coeff + 0u) * H + h] + tblv[0u * H + h];
                sc_f[m * H + h] = tsv[(m * coeff + 1u) * H + h] + tblv[1u * H + h];
                gt_f[m * H + h] = tsv[(m * coeff + 2u) * H + h] + tblv[2u * H + h];
            }
        }
        auto ad = cpu_ref_adaln_zero(xv, nullptr, nullptr, sc_f.data(), sh_f.data(),
                                     M, H, DiffusionNormKind::RmsNorm, 1e-6f, true);
        std::vector<float> ref(M * H, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t j = 0; j < H; ++j) {
                double acc = 0.0;
                for (uint32_t k0 = 0; k0 < H; ++k0) acc += static_cast<double>(ad[m * H + k0]) * wf[j * H + k0];
                ref[m * H + j] = xv[m * H + j] + static_cast<float>(acc) * gt_f[m * H + j];
            }
        }
        assert_close(ref, got, 4e-2f, "sd_strided_per_token_adaln_gated_res");
        ggml_free(ctx);
    }

    // 2. Vision GET_ROWS with non-zero view_offs + dynamic size + 4D masked SDPA (regression lock)
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t H = 64, V = 32, S = 12, N_H = 4, D = 16;
        ggml_tensor* emb_table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, V);
        ggml_tensor* emb_slice = ggml_view_2d(ctx, emb_table, H, V / 2u, H * sizeof(float),
                                              static_cast<size_t>(V / 2u) * H * sizeof(float));
        ggml_tensor* idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        ggml_tensor* x0 = ggml_get_rows(ctx, emb_slice, idx);
        ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
        ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
        ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
        ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
        ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, 1, 1);

        ggml_tensor* q = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, ggml_mul_mat(ctx, wq, x0), D, N_H, S, 1), 0, 2, 1, 3));
        ggml_tensor* k = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, ggml_mul_mat(ctx, wk, x0), D, N_H, S, 1), 0, 2, 1, 3));
        ggml_tensor* v = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, ggml_mul_mat(ctx, wv, x0), D, N_H, S, 1), 1, 2, 0, 3));
        ggml_tensor* kq = ggml_scale(ctx, ggml_mul_mat(ctx, k, q), 1.0f / std::sqrt(static_cast<float>(D)));
        kq = ggml_soft_max(ctx, ggml_add(ctx, kq, mask));
        ggml_tensor* av = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, v, kq), 0, 2, 1, 3)), H, S);
        ggml_tensor* out = ggml_norm(ctx, ggml_add(ctx, x0, ggml_mul_mat(ctx, wo, av)), 1e-6f);

        auto tv = rand_vec(rng, V * H, -0.8f, 0.8f);
        std::vector<int32_t> iv(S);
        for (uint32_t s = 0; s < S; ++s) iv[s] = static_cast<int32_t>((s * 5u + 3u) % (V / 2u));
        auto mk_w = [&]() {
            auto wf = rand_vec(rng, H * H, -0.15f, 0.15f);
            std::vector<ggml_fp16_t> wh(wf.size());
            for (size_t i = 0; i < wf.size(); ++i) { wh[i] = ggml_fp32_to_fp16(wf[i]); wf[i] = ggml_fp16_to_fp32(wh[i]); }
            return std::make_pair(wf, wh);
        };
        auto [wqf, wqh] = mk_w();
        auto [wkf, wkh] = mk_w();
        auto [wvf, wvh] = mk_w();
        auto [wof, woh] = mk_w();
        std::vector<float> mv(S * S, 0.0f);
        for (uint32_t r = 0; r < S; ++r)
            for (uint32_t c = 0; c < S; ++c)
                if (c >= S - 2u) mv[r * S + c] = -1e4f;

        std::vector<float> got;
        run_graph_and_read(dev, ctx, out, {{emb_table, tv}, {mask, mv}},
                           {{wq, wqh}, {wk, wkh}, {wv, wvh}, {wo, woh}}, got, {{idx, iv}});

        std::vector<float> x0_ref(S * H);
        for (uint32_t s = 0; s < S; ++s) {
            std::memcpy(x0_ref.data() + s * H, tv.data() + (static_cast<size_t>(V / 2u) + iv[s]) * H, H * sizeof(float));
        }
        auto mm_ref = [&](const std::vector<float>& a, const std::vector<float>& w_f) {
            std::vector<float> y(S * H, 0.0f);
            for (uint32_t s = 0; s < S; ++s)
                for (uint32_t j = 0; j < H; ++j) {
                    double acc = 0.0;
                    for (uint32_t k0 = 0; k0 < H; ++k0) acc += static_cast<double>(a[s * H + k0]) * w_f[j * H + k0];
                    y[s * H + j] = static_cast<float>(acc);
                }
            return y;
        };
        auto qr = mm_ref(x0_ref, wqf), kr = mm_ref(x0_ref, wkf), vr = mm_ref(x0_ref, wvf);
        std::vector<float> avr(S * H, 0.0f);
        const float sc = 1.0f / std::sqrt(static_cast<float>(D));
        for (uint32_t h = 0; h < N_H; ++h) {
            for (uint32_t iq = 0; iq < S; ++iq) {
                std::vector<float> scv(S);
                float mx = -1e30f;
                for (uint32_t ik = 0; ik < S; ++ik) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += static_cast<double>(qr[(iq * N_H + h) * D + d]) * kr[(ik * N_H + h) * D + d];
                    scv[ik] = static_cast<float>(dot) * sc + mv[iq * S + ik];
                    mx = std::max(mx, scv[ik]);
                }
                double se = 0.0;
                for (uint32_t ik = 0; ik < S; ++ik) { scv[ik] = std::exp(scv[ik] - mx); se += scv[ik]; }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t ik = 0; ik < S; ++ik) acc += (scv[ik] / se) * static_cast<double>(vr[(ik * N_H + h) * D + d]);
                    avr[(iq * N_H + h) * D + d] = static_cast<float>(acc);
                }
            }
        }
        auto or_mm = mm_ref(avr, wof);
        std::vector<float> pre_ln(S * H);
        for (size_t i = 0; i < pre_ln.size(); ++i) pre_ln[i] = x0_ref[i] + or_mm[i];
        std::vector<float> ref(S * H);
        for (uint32_t s = 0; s < S; ++s) {
            double mu = 0.0;
            for (uint32_t h = 0; h < H; ++h) mu += pre_ln[s * H + h];
            mu /= H;
            double v2 = 0.0;
            for (uint32_t h = 0; h < H; ++h) { double d = pre_ln[s * H + h] - mu; v2 += d * d; }
            const float inv = 1.0f / std::sqrt(static_cast<float>(v2 / H) + 1e-6f);
            for (uint32_t h = 0; h < H; ++h) ref[s * H + h] = static_cast<float>(pre_ln[s * H + h] - mu) * inv;
        }
        assert_close(ref, got, 5e-2f, "sd_view_get_rows_and_postln_4d_sdpa");
        ggml_free(ctx);
    }

    // 3. Expanded ConvTranspose1D (MUL_MAT + K x ACC) + sibling-CONT residual ADD liveness regression
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t L_in = 16, IC = 32, OC = 32, K = 4, stride = 2;
        const uint32_t L_full = (L_in - 1u) * stride + K; // 34
        const uint32_t L_crop = L_full - 2u;              // 32
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L_in, IC);
        ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, IC, OC * K);
        ggml_tensor* z0 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

        ggml_tensor* xt = ggml_cont(ctx, ggml_transpose(ctx, x));
        ggml_tensor* cols = ggml_mul_mat(ctx, w, xt);
        ggml_tensor* cols3 = ggml_reshape_3d(ctx, cols, K, OC, L_in);
        ggml_tensor* perm = ggml_cont(ctx, ggml_permute(ctx, cols3, 2, 0, 1, 3));
        ggml_tensor* acc = ggml_repeat_4d(ctx, z0, OC, L_full, 1, 1);
        for (uint32_t kk = 0; kk < K; ++kk) {
            ggml_tensor* sl = ggml_view_2d(ctx, perm, OC, L_in, OC * sizeof(float),
                                           static_cast<size_t>(kk) * OC * L_in * sizeof(float));
            acc = ggml_acc(ctx, acc, sl, stride * OC * sizeof(float),
                           L_full * OC * sizeof(float), L_full * OC * sizeof(float),
                           kk * OC * sizeof(float));
        }
        ggml_tensor* ct_out = ggml_cont(ctx, ggml_transpose(ctx, acc)); // [L_full, OC]
        ggml_tensor* crop_v = ggml_view_2d(ctx, ct_out, L_crop, OC, L_full * sizeof(float), 0);
        ggml_tensor* crop_c = ggml_cont(ctx, crop_v);
        ggml_tensor* elu_y = ggml_elu(ctx, crop_c);
        ggml_tensor* out = ggml_add(ctx, crop_v, elu_y);

        auto xv = rand_vec(rng, L_in * IC, -0.5f, 0.5f);
        auto wf = rand_vec(rng, IC * OC * K, -0.2f, 0.2f);
        std::vector<ggml_fp16_t> wh(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) { wh[i] = ggml_fp32_to_fp16(wf[i]); wf[i] = ggml_fp16_to_fp32(wh[i]); }
        std::vector<float> zv{0.0f};

        std::vector<float> got;
        run_graph_and_read(dev, ctx, out, {{x, xv}, {z0, zv}}, {{w, wh}}, got);

        std::vector<float> full_ref(OC * L_full, 0.0f);
        for (uint32_t co = 0; co < OC; ++co) {
            for (uint32_t t = 0; t < L_in; ++t) {
                for (uint32_t kk = 0; kk < K; ++kk) {
                    double acc_v = 0.0;
                    for (uint32_t ci = 0; ci < IC; ++ci) {
                        acc_v += static_cast<double>(xv[ci * L_in + t]) * wf[(co * K + kk) * IC + ci];
                    }
                    full_ref[co * L_full + t * stride + kk] += static_cast<float>(acc_v);
                }
            }
        }
        std::vector<float> ref(OC * L_crop, 0.0f);
        for (uint32_t co = 0; co < OC; ++co) {
            for (uint32_t t = 0; t < L_crop; ++t) {
                const float v = full_ref[co * L_full + t];
                const float ev = (v >= 0.0f) ? v : (std::exp(v) - 1.0f);
                ref[co * L_crop + t] = v + ev;
            }
        }
        assert_close(ref, got, 5e-2f, "sd_expanded_convtr1d_and_sibling_cont_residual");
        ggml_free(ctx);
    }
}

TEST_CASE(sd_norm_cache_key_sub256_offsets_and_epsilons) {
    // Regression for Norm2D program cache key collisions between epsilon bits and
    // sub-256 byte offset remainders (0/64/128/192 B) within the same graph.
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng{0xBEEF0008ULL};

    std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
    ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
    ASSERT_TRUE(ctx != nullptr);

    // Build 4 sub-tensors starting at 0, 64, 128, 192 byte remainders inside a single
    // contiguous F32 buffer (dim=16 floats = 64 B per row; view rows at 0, 1, 2, 3),
    // plus a second group with 4 distinct epsilons so both offset and epsilon must be distinct.
    const uint32_t C = 64, N_rows = 4;
    // Stride-aligned parent [16, 4 + 16] so row offsets 0, 1, 2, 3 give 0, 64, 128, 192 B
    ggml_tensor* base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 20);
    const float epsilons[4] = {1e-5f, 1e-4f, 1e-3f, 1e-2f};
    ggml_tensor* outs[4] = {};
    for (uint32_t k = 0; k < 4; ++k) {
        const size_t byte_off = static_cast<size_t>(k) * 64u; // 0, 64, 128, 192 B
        ggml_tensor* sl = ggml_view_2d(ctx, base, 16, 4, 16u * sizeof(float), byte_off);
        outs[k] = ggml_rms_norm(ctx, sl, epsilons[k]);
    }
    ggml_tensor* sum01 = ggml_add(ctx, outs[0], outs[1]);
    ggml_tensor* sum23 = ggml_add(ctx, outs[2], outs[3]);
    ggml_tensor* combined = ggml_add(ctx, sum01, sum23);

    auto base_v = rand_vec(rng, 16u * 20u, -2.0f, 2.0f);
    auto qv = rand_vec(rng, C * N_rows, -2.0f, 2.0f);
    auto kv = rand_vec(rng, C * N_rows, -2.0f, 2.0f);

    std::vector<float> got_comb, got_qk;
    run_graph_and_read(dev, ctx, combined, {{base, base_v}}, {}, got_comb);
    ggml_free(ctx);

    {
        std::vector<uint8_t> mem2(8 * 1024 * 1024, 0);
        ggml_context* ctx2 = ggml_init({mem2.size(), mem2.data(), true});
        ASSERT_TRUE(ctx2 != nullptr);
        ggml_tensor* q_in2 = ggml_new_tensor_2d(ctx2, GGML_TYPE_F32, C, N_rows);
        ggml_tensor* k_in2 = ggml_new_tensor_2d(ctx2, GGML_TYPE_F32, C, N_rows);
        ggml_tensor* q_n2 = ggml_rms_norm(ctx2, q_in2, 1e-5f);
        ggml_tensor* k_n2 = ggml_rms_norm(ctx2, k_in2, 1e-2f);
        ggml_tensor* qk_out2 = ggml_concat(ctx2, q_n2, k_n2, 1);
        run_graph_and_read(dev, ctx2, qk_out2, {{q_in2, qv}, {k_in2, kv}}, {}, got_qk);
        ggml_free(ctx2);
    }

    auto rms_ref = [](const float* src, uint32_t dim, uint32_t rows, float eps) {
        std::vector<float> dst(dim * rows);
        for (uint32_t r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (uint32_t c = 0; c < dim; ++c) {
                const double v = src[r * dim + c];
                ss += v * v;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
            for (uint32_t c = 0; c < dim; ++c) dst[r * dim + c] = src[r * dim + c] * inv;
        }
        return dst;
    };

    std::vector<float> ref_comb(16u * 4u, 0.0f);
    for (uint32_t k = 0; k < 4; ++k) {
        auto rk = rms_ref(base_v.data() + k * 16u, 16u, 4u, epsilons[k]);
        for (size_t i = 0; i < ref_comb.size(); ++i) ref_comb[i] += rk[i];
    }
    assert_close(ref_comb, got_comb, 5e-2f, "sd_norm_cache_key_sub256_offsets_sum");

    auto rq = rms_ref(qv.data(), C, N_rows, 1e-5f);
    auto rk = rms_ref(kv.data(), C, N_rows, 1e-2f);
    std::vector<float> ref_qk;
    ref_qk.insert(ref_qk.end(), rq.begin(), rq.end());
    ref_qk.insert(ref_qk.end(), rk.begin(), rk.end());
    assert_close(ref_qk, got_qk, 3e-2f, "sd_norm_cache_key_qk_distinct_eps");
}

TEST_CASE(sd_hot_graph_same_ptr_conv_dilation_switch) {
    // Regression: switching Conv1D dilation (1 <-> 2) while keeping identical tensor pointers
    // and output shape must invalidate the cached SD graph plan and match CPU reference.
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng{0xBEEF0009ULL};

    const int IC = 32, OC = 32, K = 3, L_in = 16;
    const auto xv = rand_vec(rng, static_cast<size_t>(IC) * L_in, -0.75f, 0.75f);
    auto wf = rand_vec(rng, static_cast<size_t>(OC) * IC * K, -0.25f, 0.25f);
    std::vector<ggml_fp16_t> wh(wf.size());
    for (size_t i = 0; i < wf.size(); ++i) {
        wh[i] = ggml_fp32_to_fp16(wf[i]);
        wf[i] = ggml_fp16_to_fp32(wh[i]);
    }

    auto conv1d_ref = [&](int pad, int dil) {
        const int L_out = (L_in + 2 * pad - dil * (K - 1) - 1) + 1;
        ASSERT_EQ(L_out, L_in);
        std::vector<float> ref(static_cast<size_t>(OC) * L_out, 0.0f);
        for (int oc = 0; oc < OC; ++oc) {
            for (int t = 0; t < L_out; ++t) {
                double acc = 0.0;
                for (int ic = 0; ic < IC; ++ic) {
                    for (int k = 0; k < K; ++k) {
                        const int ti = t - pad + k * dil;
                        if (ti < 0 || ti >= L_in) continue;
                        acc += static_cast<double>(xv[static_cast<size_t>(ic) * L_in + ti]) *
                               wf[(static_cast<size_t>(oc) * IC + ic) * K + k];
                    }
                }
                ref[static_cast<size_t>(oc) * L_out + t] = static_cast<float>(acc);
            }
        }
        return ref;
    };

    const auto ref_d1 = conv1d_ref(1, 1);
    const auto ref_d2 = conv1d_ref(2, 2);

    // Run both orders (1 -> 2 -> 1 and 2 -> 1 -> 2) on the same backend and identical graph pointers
    for (int start_d : {1, 2}) {
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(backend != nullptr);
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        ASSERT_TRUE(ctx != nullptr);

        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, L_in, IC, 1);
        ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, K, IC, OC);
        ggml_tensor* out = ggml_conv_1d(ctx, w, x, 1, start_d, start_d);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ASSERT_TRUE(buf != nullptr);

        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
        ggml_backend_tensor_set(w, wh.data(), 0, wh.size() * sizeof(ggml_fp16_t));

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 256, false);
        ggml_build_forward_expand(gf, out);

        // Locate the IM2COL node inside gf whose op_params hold stride/pad/dilation
        ggml_tensor* im2col_node = nullptr;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor* n = ggml_graph_node(gf, i);
            if (n && n->op == GGML_OP_IM2COL) {
                im2col_node = n;
                break;
            }
        }
        ASSERT_TRUE(im2col_node != nullptr);

        const int seq[3] = {start_d, (start_d == 1 ? 2 : 1), start_d};
        for (int step = 0; step < 3; ++step) {
            const int d = seq[step];
            // Mutate padding (op_params[2]) and dilation (op_params[4]) in place on the SAME pointers
            im2col_node->op_params[2] = d;
            im2col_node->op_params[4] = d;
            ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);

            std::vector<float> got(static_cast<size_t>(ggml_nelements(out)));
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
            assert_close(d == 1 ? ref_d1 : ref_d2, got, 5e-2f,
                         d == 1 ? "sd_hot_conv_dilation_1" : "sd_hot_conv_dilation_2");
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
}

TEST_CASE(sd_standalone_flash_attn_softcap_and_alibi_parity) {
    // Regression: standalone FLASH_ATTN_EXT with non-zero logit_softcap or ALiBi max_bias
    // must NOT be silently fused without applying those parameters; fallback must match CPU ref.
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng{0xBEEF0010ULL};

    const int D = 64, NQ = 16, NKV = 16, NH = 4;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    auto qv = rand_vec(rng, static_cast<size_t>(D) * NQ * NH, -1.5f, 1.5f);
    auto kf = rand_vec(rng, static_cast<size_t>(D) * NKV * NH, -1.5f, 1.5f);
    auto vf = rand_vec(rng, static_cast<size_t>(D) * NKV * NH, -1.0f, 1.0f);
    std::vector<ggml_fp16_t> kh(kf.size()), vh(vf.size());
    for (size_t i = 0; i < kf.size(); ++i) { kh[i] = ggml_fp32_to_fp16(kf[i]); kf[i] = ggml_fp16_to_fp32(kh[i]); }
    for (size_t i = 0; i < vf.size(); ++i) { vh[i] = ggml_fp32_to_fp16(vf[i]); vf[i] = ggml_fp16_to_fp32(vh[i]); }
    std::vector<float> mask_f(static_cast<size_t>(NKV) * NQ, 0.0f);
    std::vector<ggml_fp16_t> mask_h(mask_f.size());
    for (int iq = 0; iq < NQ; ++iq) {
        for (int ik = 0; ik < NKV; ++ik) {
            const float m = (ik <= iq) ? static_cast<float>(ik - iq) : -INFINITY;
            mask_h[static_cast<size_t>(iq) * NKV + ik] = ggml_fp32_to_fp16(m);
            mask_f[static_cast<size_t>(iq) * NKV + ik] = ggml_fp16_to_fp32(mask_h[static_cast<size_t>(iq) * NKV + ik]);
        }
    }

    auto fa_ref = [&](bool use_mask, float max_bias, float softcap) {
        std::vector<float> ref(static_cast<size_t>(D) * NH * NQ, 0.0f);
        const uint32_t n_h_log2 = 1u << static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(NH))));
        const float m0 = std::pow(2.0f, -max_bias / static_cast<float>(n_h_log2));
        const float m1 = std::pow(2.0f, -(max_bias * 0.5f) / static_cast<float>(n_h_log2));
        const float eff_scale = (softcap != 0.0f) ? (scale / softcap) : scale;
        for (int h = 0; h < NH; ++h) {
            const float slope = (max_bias > 0.0f)
                                    ? (static_cast<uint32_t>(h) < n_h_log2
                                           ? std::pow(m0, static_cast<float>(h + 1))
                                           : std::pow(m1, static_cast<float>(2 * (h - static_cast<int>(n_h_log2)) + 1)))
                                    : 1.0f;
            for (int iq = 0; iq < NQ; ++iq) {
                std::vector<float> sc(NKV, -INFINITY);
                float ms = -INFINITY;
                for (int ik = 0; ik < NKV; ++ik) {
                    const float mv = use_mask ? (mask_f[static_cast<size_t>(iq) * NKV + ik] * slope) : 0.0f;
                    if (std::isinf(mv) && mv < 0.0f) continue;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(qv[(static_cast<size_t>(h) * NQ + iq) * D + d]) *
                               kf[(static_cast<size_t>(h) * NKV + ik) * D + d];
                    }
                    float s = static_cast<float>(dot) * eff_scale;
                    if (softcap != 0.0f) s = softcap * std::tanh(s);
                    s += mv;
                    sc[ik] = s;
                    if (s > ms) ms = s;
                }
                double se = 0.0;
                for (int ik = 0; ik < NKV; ++ik) {
                    if (!std::isfinite(sc[ik])) { sc[ik] = 0.0f; continue; }
                    sc[ik] = std::exp(sc[ik] - ms);
                    se += sc[ik];
                }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int ik = 0; ik < NKV; ++ik) {
                        acc += (sc[ik] / se) * vf[(static_cast<size_t>(h) * NKV + ik) * D + d];
                    }
                    ref[(static_cast<size_t>(iq) * NH + h) * D + d] = static_cast<float>(acc);
                }
            }
        }
        return ref;
    };

    struct FaCase { bool use_mask; float max_bias; float softcap; float tol; const char* tag; };
    const FaCase cases[] = {
        {false, 0.0f, 0.0f,   2e-2f, "fa_default_nomask"},
        {false, 0.0f, 0.125f, 1e-4f, "fa_softcap_0125_nomask"},
        {true,  0.0f, 0.125f, 1e-4f, "fa_softcap_0125_mask"},
        {true,  8.0f, 0.0f,   1e-4f, "fa_alibi_maxbias8_mask"},
    };
    std::vector<float> got_uncapped, got_capped;
    for (const auto& tc : cases) {
        std::vector<uint8_t> mem(8 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, NQ, NH, 1);
        ggml_tensor* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, NKV, NH, 1);
        ggml_tensor* v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, NKV, NH, 1);
        ggml_tensor* m = tc.use_mask ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, NKV, NQ, 1, 1) : nullptr;
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, q, k, v, m, scale, tc.max_bias, tc.softcap);

        if (tc.max_bias != 0.0f || tc.softcap != 0.0f) {
            ASSERT_TRUE(!ggml_backend_dev_supports_op(dev, fa));
        }

        std::vector<std::pair<ggml_tensor*, std::vector<ggml_fp16_t>>> f16s = {{k, kh}, {v, vh}};
        if (m) f16s.push_back({m, mask_h});
        std::vector<float> got;
        run_graph_and_read(dev, ctx, fa, {{q, qv}}, f16s, got);
        const auto ref = fa_ref(tc.use_mask, tc.max_bias, tc.softcap);
        assert_close(ref, got, tc.tol, tc.tag);
        if (!tc.use_mask && tc.softcap == 0.0f) got_uncapped = got;
        if (!tc.use_mask && tc.softcap == 0.125f) got_capped = got;
        ggml_free(ctx);
    }

    // Softcap=0.125 must produce a materially different result from softcap=0.0
    float max_diff = 0.0f;
    for (size_t i = 0; i < got_uncapped.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(got_uncapped[i] - got_capped[i]));
    }
    ASSERT_TRUE(max_diff > 0.1f);
}

TEST_CASE(sd_dual_mask_mod_reciprocal_bias_and_unaligned_vit_mlp) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;

    // 1. Dual-branch masked timestep modulation (zero_cond_t topology):
    //    t_emb [H, 2] -> SILU -> Linear(6*H) -> 12 chunks -> masked blend via REPEAT_4D(RESHAPE(mask_1d))
    //    -> LayerNorm1 + AdaLN + Linear(QKV, +bias)
    //    -> reciprocal SCALE(1/32) -> Linear(Out) -> SCALE(32) + bias -> GatedResidual1
    //    -> LayerNorm2 + AdaLN + Linear(FC1, +bias) -> GELU -> Linear(FC2, +bias) -> GatedResidual2
    {
        std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t H = 64, M = 24, FFN = 128;
        ggml_tensor* img = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, M, 1);
        ggml_tensor* t_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 2);
        ggml_tensor* mod_idx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, 1);
        ggml_tensor* w_mod = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, 6 * H);
        ggml_tensor* b_mod = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 6 * H);
        ggml_tensor* w_q = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
        ggml_tensor* b_q = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* w_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
        ggml_tensor* b_out = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* w_fc1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, FFN);
        ggml_tensor* b_fc1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, FFN);
        ggml_tensor* w_fc2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, FFN, H);
        ggml_tensor* b_fc2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

        ggml_tensor* mod_p = ggml_add(ctx, ggml_mul_mat(ctx, w_mod, ggml_silu(ctx, t_emb)), b_mod);
        ggml_tensor* mod_1d = ggml_reshape_1d(ctx, mod_p, ggml_nelements(mod_p));
        ggml_tensor* idx_3d = ggml_reshape_3d(ctx, mod_idx, 1, M, 1);
        ggml_tensor* idx_rep = ggml_repeat_4d(ctx, idx_3d, H, M, 1, 1);

        ggml_tensor* mods[6];
        for (int k = 0; k < 6; ++k) {
            ggml_tensor* v0 = ggml_view_1d(ctx, mod_1d, H, static_cast<size_t>(k) * H * sizeof(float));
            ggml_tensor* v1 = ggml_view_1d(ctx, mod_1d, H, static_cast<size_t>(k + 6) * H * sizeof(float));
            ggml_tensor* m0 = ggml_sub(ctx, ggml_repeat(ctx, v0, idx_rep), ggml_mul(ctx, idx_rep, v0));
            ggml_tensor* m1 = ggml_mul(ctx, idx_rep, v1);
            mods[k] = ggml_add(ctx, m0, m1);
        }

        // Stream 1: AdaLN -> Q -> reciprocal-scale Out + bias -> GatedRes1
        ggml_tensor* n1 = ggml_norm(ctx, img, 1e-6f);
        ggml_tensor* h1 = ggml_add(ctx, ggml_add(ctx, n1, ggml_mul(ctx, n1, mods[1])), mods[0]);
        ggml_tensor* q = ggml_add(ctx, ggml_mul_mat(ctx, w_q, h1), b_q);
        ggml_tensor* qs = ggml_scale(ctx, q, 1.0f / 32.0f);
        ggml_tensor* o_mm = ggml_mul_mat(ctx, w_out, qs);
        ggml_tensor* o_proj = ggml_add(ctx, ggml_scale(ctx, o_mm, 32.0f), b_out);
        ggml_tensor* img1 = ggml_add(ctx, img, ggml_mul(ctx, o_proj, mods[2]));

        // Stream 2: AdaLN2 -> FC1 -> GELU -> FC2 -> GatedRes2
        ggml_tensor* n2 = ggml_norm(ctx, img1, 1e-6f);
        ggml_tensor* h2 = ggml_add(ctx, ggml_add(ctx, n2, ggml_mul(ctx, n2, mods[4])), mods[3]);
        ggml_tensor* fc1 = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w_fc1, h2), b_fc1));
        ggml_tensor* fc2 = ggml_add(ctx, ggml_mul_mat(ctx, w_fc2, fc1), b_fc2);
        ggml_tensor* out = ggml_add(ctx, img1, ggml_mul(ctx, fc2, mods[5]));

        auto img_v = rand_vec(rng, M * H, -1.0f, 1.0f);
        auto temb_v = rand_vec(rng, 2 * H, -0.8f, 0.8f);
        std::vector<float> mask_v(M, 0.0f);
        for (uint32_t m = M / 2u; m < M; ++m) mask_v[m] = 1.0f;

        auto make_f16 = [&](size_t n, float lo, float hi, std::vector<float>& f_out) {
            f_out = rand_vec(rng, n, lo, hi);
            std::vector<ggml_fp16_t> h(n);
            for (size_t j = 0; j < n; ++j) {
                h[j] = ggml_fp32_to_fp16(f_out[j]);
                f_out[j] = ggml_fp16_to_fp32(h[j]);
            }
            return h;
        };
        std::vector<float> wf_mod, wf_q, wf_out, wf_fc1, wf_fc2;
        auto wh_mod = make_f16(6 * H * H, -0.15f, 0.15f, wf_mod);
        auto wh_q   = make_f16(H * H, -0.2f, 0.2f, wf_q);
        auto wh_out = make_f16(H * H, -0.2f, 0.2f, wf_out);
        auto wh_fc1 = make_f16(FFN * H, -0.15f, 0.15f, wf_fc1);
        auto wh_fc2 = make_f16(H * FFN, -0.15f, 0.15f, wf_fc2);
        auto bm_v = rand_vec(rng, 6 * H, -0.1f, 0.1f);
        auto bq_v = rand_vec(rng, H, -0.1f, 0.1f);
        auto bo_v = rand_vec(rng, H, -0.1f, 0.1f);
        auto b1_v = rand_vec(rng, FFN, -0.1f, 0.1f);
        auto b2_v = rand_vec(rng, H, -0.1f, 0.1f);

        std::vector<float> got;
        run_graph_and_read(dev, ctx, out,
                           {{img, img_v}, {t_emb, temb_v}, {mod_idx, mask_v},
                            {b_mod, bm_v}, {b_q, bq_v}, {b_out, bo_v}, {b_fc1, b1_v}, {b_fc2, b2_v}},
                           {{w_mod, wh_mod}, {w_q, wh_q}, {w_out, wh_out}, {w_fc1, wh_fc1}, {w_fc2, wh_fc2}},
                           got);

        // Exact FP32 CPU reference
        auto matmul_b = [](const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b,
                           uint32_t m_rows, uint32_t k_in, uint32_t n_out) {
            std::vector<float> y(m_rows * n_out, 0.0f);
            for (uint32_t r = 0; r < m_rows; ++r) {
                for (uint32_t c = 0; c < n_out; ++c) {
                    double acc = b[c];
                    for (uint32_t k = 0; k < k_in; ++k) acc += static_cast<double>(x[r * k_in + k]) * w[c * k_in + k];
                    y[r * n_out + c] = static_cast<float>(acc);
                }
            }
            return y;
        };
        std::vector<float> silu_t(2 * H);
        for (size_t j = 0; j < silu_t.size(); ++j) silu_t[j] = temb_v[j] / (1.0f + std::exp(-temb_v[j]));
        auto mp = matmul_b(silu_t, wf_mod, bm_v, 2, H, 6 * H);
        auto blend_mod = [&](int k) {
            std::vector<float> v(M * H);
            for (uint32_t r = 0; r < M; ++r) {
                for (uint32_t c = 0; c < H; ++c) {
                    float a0 = mp[k * H + c];
                    float a1 = mp[(6 + k) * H + c];
                    v[r * H + c] = a0 + mask_v[r] * (a1 - a0);
                }
            }
            return v;
        };
        auto sh1 = blend_mod(0), sc1 = blend_mod(1), gt1 = blend_mod(2);
        auto sh2 = blend_mod(3), sc2 = blend_mod(4), gt2 = blend_mod(5);
        auto h1_ref = cpu_ref_adaln_zero(img_v, nullptr, nullptr, sc1.data(), sh1.data(),
                                         M, H, DiffusionNormKind::LayerNorm, 1e-6f, true);
        auto q_ref = matmul_b(h1_ref, wf_q, bq_v, M, H, H);
        auto o_ref = matmul_b(q_ref, wf_out, bo_v, M, H, H);
        auto img1_ref = cpu_ref_gated_residual(img_v, o_ref, gt1.data(), M, H, false, true);
        auto h2_ref = cpu_ref_adaln_zero(img1_ref, nullptr, nullptr, sc2.data(), sh2.data(),
                                         M, H, DiffusionNormKind::LayerNorm, 1e-6f, true);
        auto fc1_ref = matmul_b(h2_ref, wf_fc1, b1_v, M, H, FFN);
        for (float& v : fc1_ref) {
            const float c = 0.7978845608f;
            v = 0.5f * v * (1.0f + std::tanh(c * (v + 0.044715f * v * v * v)));
        }
        auto fc2_ref = matmul_b(fc1_ref, wf_fc2, b2_v, M, FFN, H);
        auto out_ref = cpu_ref_gated_residual(img1_ref, fc2_ref, gt2.data(), M, H, false, true);

        assert_close(out_ref, got, 6e-2f, "sd_dual_mask_mod_and_reciprocal_bias_block");
        ggml_free(ctx);
    }

    // 2. Unaligned dense BF16 MLP (H=64, FFN=100 where 100 % 16 == 4):
    //    Linear2D(64->100, +b) x2 -> Dual SwiGLU(100) -> FusedLinearResidual(100->64, +b, +x)
    {
        std::vector<uint8_t> mem(16 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const uint32_t H = 64, FFN = 100, M = 19;
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M);
        ggml_tensor* w_g = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, FFN);
        ggml_tensor* b_g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, FFN);
        ggml_tensor* w_u = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, FFN);
        ggml_tensor* b_u = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, FFN);
        ggml_tensor* w_d = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, FFN, H);
        ggml_tensor* b_d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

        ggml_tensor* g = ggml_add(ctx, ggml_mul_mat(ctx, w_g, x), b_g);
        ggml_tensor* u = ggml_add(ctx, ggml_mul_mat(ctx, w_u, x), b_u);
        ggml_tensor* act = ggml_swiglu_split(ctx, g, u);
        ggml_tensor* dn = ggml_add(ctx, ggml_mul_mat(ctx, w_d, act), b_d);
        ggml_tensor* out = ggml_add(ctx, x, dn);

        auto xv = rand_vec(rng, M * H, -1.0f, 1.0f);
        auto make_f16 = [&](size_t n, std::vector<float>& f_out) {
            f_out = rand_vec(rng, n, -0.2f, 0.2f);
            std::vector<ggml_fp16_t> h(n);
            for (size_t j = 0; j < n; ++j) {
                h[j] = ggml_fp32_to_fp16(f_out[j]);
                f_out[j] = ggml_fp16_to_fp32(h[j]);
            }
            return h;
        };
        std::vector<float> wgf, wuf, wdf;
        auto wgh = make_f16(FFN * H, wgf);
        auto wuh = make_f16(FFN * H, wuf);
        auto wdh = make_f16(H * FFN, wdf);
        auto bgv = rand_vec(rng, FFN, -0.15f, 0.15f);
        auto buv = rand_vec(rng, FFN, -0.15f, 0.15f);
        auto bdv = rand_vec(rng, H, -0.15f, 0.15f);

        std::vector<float> got;
        run_graph_and_read(dev, ctx, out,
                           {{x, xv}, {b_g, bgv}, {b_u, buv}, {b_d, bdv}},
                           {{w_g, wgh}, {w_u, wuh}, {w_d, wdh}},
                           got);

        std::vector<float> gv(M * FFN), uv(M * FFN), av(M * FFN), ref(M * H);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t f = 0; f < FFN; ++f) {
                double ag = bgv[f], au = buv[f];
                for (uint32_t h = 0; h < H; ++h) {
                    ag += static_cast<double>(xv[m * H + h]) * wgf[f * H + h];
                    au += static_cast<double>(xv[m * H + h]) * wuf[f * H + h];
                }
                const float g_val = static_cast<float>(ag);
                const float u_val = static_cast<float>(au);
                av[m * FFN + f] = (g_val / (1.0f + std::exp(-g_val))) * u_val;
            }
            for (uint32_t h = 0; h < H; ++h) {
                double ad = bdv[h];
                for (uint32_t f = 0; f < FFN; ++f) {
                    ad += static_cast<double>(av[m * FFN + f]) * wdf[h * FFN + f];
                }
                ref[m * H + h] = xv[m * H + h] + static_cast<float>(ad);
            }
        }
        assert_close(ref, got, 5e-2f, "sd_unaligned_vit_mlp_100");
        ggml_free(ctx);
    }
}

TEST_CASE(sd_dual_mask_preserves_explicit_intermediate_outputs) {
    // Regression: marking intermediate tensors (mods[1], idx_rep, o_mm) with
    // GGML_TENSOR_FLAG_OUTPUT must never let dual-mask AdaLN/GatedResidual or
    // reciprocal-scale fusion swallow them and leave their output buffers zeroed.
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;
    rng.s = 0xD0A1007700112233ULL;

    struct Shape { uint32_t H; uint32_t M; bool fractional; };
    const Shape shapes[] = {
        {64u, 24u, false},
        {64u, 37u, true},
    };

    for (const Shape& sh : shapes) {
        const uint32_t H = sh.H, M = sh.M, FFN = 2u * H;
        for (int tap_kind = 1; tap_kind <= 3; ++tap_kind) {
            std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
            ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
            ggml_tensor* img = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, M, 1);
            ggml_tensor* t_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 2);
            ggml_tensor* mod_idx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, 1);
            ggml_tensor* w_mod = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, 6 * H);
            ggml_tensor* b_mod = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 6 * H);
            ggml_tensor* w_q = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            ggml_tensor* b_q = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* w_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            ggml_tensor* b_out = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* w_fc1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, FFN);
            ggml_tensor* b_fc1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, FFN);
            ggml_tensor* w_fc2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, FFN, H);
            ggml_tensor* b_fc2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

            ggml_tensor* mod_p = ggml_add(ctx, ggml_mul_mat(ctx, w_mod, ggml_silu(ctx, t_emb)), b_mod);
            ggml_tensor* mod_1d = ggml_reshape_1d(ctx, mod_p, ggml_nelements(mod_p));
            ggml_tensor* idx_3d = ggml_reshape_3d(ctx, mod_idx, 1, M, 1);
            ggml_tensor* idx_rep = ggml_repeat_4d(ctx, idx_3d, H, M, 1, 1);

            ggml_tensor* mods[6];
            for (int k = 0; k < 6; ++k) {
                ggml_tensor* v0 = ggml_view_1d(ctx, mod_1d, H, static_cast<size_t>(k) * H * sizeof(float));
                ggml_tensor* v1 = ggml_view_1d(ctx, mod_1d, H, static_cast<size_t>(k + 6) * H * sizeof(float));
                ggml_tensor* m0 = ggml_sub(ctx, ggml_repeat(ctx, v0, idx_rep), ggml_mul(ctx, idx_rep, v0));
                ggml_tensor* m1 = ggml_mul(ctx, idx_rep, v1);
                mods[k] = ggml_add(ctx, m0, m1);
            }

            ggml_tensor* n1 = ggml_norm(ctx, img, 1e-6f);
            ggml_tensor* h1 = ggml_add(ctx, ggml_add(ctx, n1, ggml_mul(ctx, n1, mods[1])), mods[0]);
            ggml_tensor* q = ggml_add(ctx, ggml_mul_mat(ctx, w_q, h1), b_q);
            ggml_tensor* qs = ggml_scale(ctx, q, 1.0f / 32.0f);
            ggml_tensor* o_mm = ggml_mul_mat(ctx, w_out, qs);
            ggml_tensor* o_proj = ggml_add(ctx, ggml_scale(ctx, o_mm, 32.0f), b_out);
            ggml_tensor* img1 = ggml_add(ctx, img, ggml_mul(ctx, o_proj, mods[2]));

            ggml_tensor* n2 = ggml_norm(ctx, img1, 1e-6f);
            ggml_tensor* h2 = ggml_add(ctx, ggml_add(ctx, n2, ggml_mul(ctx, n2, mods[4])), mods[3]);
            ggml_tensor* fc1 = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w_fc1, h2), b_fc1));
            ggml_tensor* fc2 = ggml_add(ctx, ggml_mul_mat(ctx, w_fc2, fc1), b_fc2);
            ggml_tensor* out = ggml_add(ctx, img1, ggml_mul(ctx, fc2, mods[5]));

            ggml_tensor* tap = (tap_kind == 1) ? mods[1] : (tap_kind == 2 ? idx_rep : o_mm);
            ggml_set_output(tap);
            ggml_set_output(out);

            auto img_v = rand_vec(rng, M * H, -1.0f, 1.0f);
            auto temb_v = rand_vec(rng, 2 * H, -0.8f, 0.8f);
            std::vector<float> mask_v(M, 0.0f);
            if (sh.fractional) {
                for (uint32_t m = 0; m < M; ++m) mask_v[m] = static_cast<float>((m * 7u) % 5u) / 4.0f;
            } else {
                for (uint32_t m = M / 2u; m < M; ++m) mask_v[m] = 1.0f;
            }

            auto make_f16 = [&](size_t n, float lo, float hi, std::vector<float>& f_out) {
                f_out = rand_vec(rng, n, lo, hi);
                std::vector<ggml_fp16_t> h(n);
                for (size_t j = 0; j < n; ++j) {
                    h[j] = ggml_fp32_to_fp16(f_out[j]);
                    f_out[j] = ggml_fp16_to_fp32(h[j]);
                }
                return h;
            };
            std::vector<float> wf_mod, wf_q, wf_out, wf_fc1, wf_fc2;
            auto wh_mod = make_f16(6 * H * H, -0.15f, 0.15f, wf_mod);
            auto wh_q   = make_f16(H * H, -0.2f, 0.2f, wf_q);
            auto wh_out = make_f16(H * H, -0.2f, 0.2f, wf_out);
            auto wh_fc1 = make_f16(FFN * H, -0.15f, 0.15f, wf_fc1);
            auto wh_fc2 = make_f16(H * FFN, -0.15f, 0.15f, wf_fc2);
            auto bm_v = rand_vec(rng, 6 * H, -0.1f, 0.1f);
            auto bq_v = rand_vec(rng, H, -0.1f, 0.1f);
            auto bo_v = rand_vec(rng, H, -0.1f, 0.1f);
            auto b1_v = rand_vec(rng, FFN, -0.1f, 0.1f);
            auto b2_v = rand_vec(rng, H, -0.1f, 0.1f);

            ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
            ASSERT_TRUE(backend != nullptr);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            ASSERT_TRUE(buf != nullptr);
            ggml_backend_buffer_clear(buf, 0);

            auto set_f32 = [](ggml_tensor* t, const std::vector<float>& v) {
                ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
            };
            auto set_f16 = [](ggml_tensor* t, const std::vector<ggml_fp16_t>& v) {
                ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(ggml_fp16_t));
            };
            set_f32(img, img_v); set_f32(t_emb, temb_v); set_f32(mod_idx, mask_v);
            set_f32(b_mod, bm_v); set_f32(b_q, bq_v); set_f32(b_out, bo_v);
            set_f32(b_fc1, b1_v); set_f32(b_fc2, b2_v);
            set_f16(w_mod, wh_mod); set_f16(w_q, wh_q); set_f16(w_out, wh_out);
            set_f16(w_fc1, wh_fc1); set_f16(w_fc2, wh_fc2);

            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
            ggml_build_forward_expand(gf, out);
            ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);

            std::vector<float> got_out(M * H), got_tap(M * H);
            ggml_backend_tensor_get(out, got_out.data(), 0, got_out.size() * sizeof(float));
            ggml_backend_tensor_get(tap, got_tap.data(), 0, got_tap.size() * sizeof(float));

            // Compute exact reference
            auto matmul_b = [](const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b,
                               uint32_t m_rows, uint32_t k_in, uint32_t n_out) {
                std::vector<float> y(m_rows * n_out, 0.0f);
                for (uint32_t r = 0; r < m_rows; ++r) {
                    for (uint32_t c = 0; c < n_out; ++c) {
                        double acc = b[c];
                        for (uint32_t k = 0; k < k_in; ++k) acc += static_cast<double>(x[r * k_in + k]) * w[c * k_in + k];
                        y[r * n_out + c] = static_cast<float>(acc);
                    }
                }
                return y;
            };
            std::vector<float> silu_t(2 * H);
            for (size_t j = 0; j < silu_t.size(); ++j) silu_t[j] = temb_v[j] / (1.0f + std::exp(-temb_v[j]));
            auto mp = matmul_b(silu_t, wf_mod, bm_v, 2, H, 6 * H);
            auto blend_mod = [&](int k) {
                std::vector<float> v(M * H);
                for (uint32_t r = 0; r < M; ++r) {
                    for (uint32_t c = 0; c < H; ++c) {
                        float a0 = mp[k * H + c];
                        float a1 = mp[(6 + k) * H + c];
                        v[r * H + c] = a0 + mask_v[r] * (a1 - a0);
                    }
                }
                return v;
            };
            auto sh1 = blend_mod(0), sc1 = blend_mod(1), gt1 = blend_mod(2);
            auto sh2 = blend_mod(3), sc2 = blend_mod(4), gt2 = blend_mod(5);
            auto h1_ref = cpu_ref_adaln_zero(img_v, nullptr, nullptr, sc1.data(), sh1.data(),
                                             M, H, DiffusionNormKind::LayerNorm, 1e-6f, true);
            auto q_ref = matmul_b(h1_ref, wf_q, bq_v, M, H, H);
            auto o_ref = matmul_b(q_ref, wf_out, bo_v, M, H, H);
            auto img1_ref = cpu_ref_gated_residual(img_v, o_ref, gt1.data(), M, H, false, true);
            auto h2_ref = cpu_ref_adaln_zero(img1_ref, nullptr, nullptr, sc2.data(), sh2.data(),
                                             M, H, DiffusionNormKind::LayerNorm, 1e-6f, true);
            auto fc1_ref = matmul_b(h2_ref, wf_fc1, b1_v, M, H, FFN);
            for (float& v : fc1_ref) {
                const float c = 0.7978845608f;
                v = 0.5f * v * (1.0f + std::tanh(c * (v + 0.044715f * v * v * v)));
            }
            auto fc2_ref = matmul_b(fc1_ref, wf_fc2, b2_v, M, FFN, H);
            auto out_ref = cpu_ref_gated_residual(img1_ref, fc2_ref, gt2.data(), M, H, false, true);

            std::vector<float> tap_ref(M * H);
            if (tap_kind == 1) {
                tap_ref = sc1;
            } else if (tap_kind == 2) {
                for (uint32_t r = 0; r < M; ++r) {
                    for (uint32_t c = 0; c < H; ++c) tap_ref[r * H + c] = mask_v[r];
                }
            } else {
                for (uint32_t i = 0; i < M * H; ++i) tap_ref[i] = (o_ref[i] - bo_v[i % H]) / 32.0f;
            }

            assert_close(tap_ref, got_tap, tap_kind == 3 ? 1.5e-3f : (tap_kind == 1 ? 2e-2f : 1e-6f),
                         "sd_dual_mask_intermediate_output");
            assert_close(out_ref, got_out, 6e-2f, "sd_dual_mask_final_output_with_tap");

            ggml_backend_buffer_free(buf);
            ggml_backend_free(backend);
            ggml_free(ctx);
        }
    }
}

TEST_CASE(sd_unaligned_bf16_2d_matmul_and_mlp) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    XorShift rng;
    rng.s = 0xBF162D34201280ULL;

    // 1. supports_op() positive & negative guard matrix for BF16 unaligned_2d
    {
        std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        const struct { int64_t K; int64_t N; int64_t M; } accepted[] = {
            {17, 29, 1}, {17, 29, 16}, {17, 29, 64},
            {30, 50, 1}, {30, 50, 16}, {30, 50, 64},
            {50, 64, 1}, {50, 64, 16}, {50, 64, 64},
            {3420, 1280, 1}, {3420, 1280, 16}, {3420, 1280, 64},
        };
        for (const auto& c : accepted) {
            ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, c.K, c.N);
            ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, c.M);
            ASSERT_TRUE(ggml_backend_dev_supports_op(dev, ggml_mul_mat(ctx, w, x)));
        }

        // Negative guards: K < 16, 3D leaf, non-leaf intermediate, non-contiguous view
        ASSERT_TRUE(!ggml_backend_dev_supports_op(
            dev, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 15, 64),
                              ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 15, 4))));
        ASSERT_TRUE(!ggml_backend_dev_supports_op(
            dev, ggml_mul_mat(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, 30, 64, 2),
                              ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 30, 4, 2))));
        ggml_tensor* w_a = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 30, 64);
        ggml_tensor* w_b = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 30, 64);
        ASSERT_TRUE(!ggml_backend_dev_supports_op(
            dev, ggml_mul_mat(ctx, ggml_add(ctx, w_a, w_b),
                              ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 30, 4))));
        ggml_tensor* w_base = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 32, 64);
        ggml_tensor* w_nc = ggml_view_2d(ctx, w_base, 30, 64, w_base->nb[1], 0);
        ASSERT_TRUE(!ggml_is_contiguous(w_nc));
        ASSERT_TRUE(!ggml_backend_dev_supports_op(
            dev, ggml_mul_mat(ctx, w_nc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 30, 4))));
        ggml_free(ctx);
    }

    auto make_bf16 = [&](size_t n, float lo, float hi, std::vector<float>& f_out) {
        f_out = rand_vec(rng, n, lo, hi);
        std::vector<ggml_bf16_t> b(n);
        for (size_t j = 0; j < n; ++j) {
            b[j] = ggml_fp32_to_bf16(f_out[j]);
            f_out[j] = ggml_bf16_to_fp32(b[j]);
        }
        return b;
    };

    auto run_bf16_graph = [&](ggml_context* ctx, ggml_tensor* out,
                              const std::vector<std::pair<ggml_tensor*, std::vector<float>>>& f32_inputs,
                              const std::vector<std::pair<ggml_tensor*, std::vector<ggml_bf16_t>>>& bf16_inputs,
                              std::vector<float>& out_vals,
                              bool expect_zero_cpu_fb_on_npu) {
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_build_forward_expand(gf, out);
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ASSERT_TRUE(ggml_backend_dev_supports_op(dev, ggml_graph_node(gf, i)));
        }

        const char* prev_stats = std::getenv("CV84X6_GGML_STATS");
        const bool had_stats = (prev_stats != nullptr);
        const std::string saved_stats = had_stats ? prev_stats : "";
        if (expect_zero_cpu_fb_on_npu) {
            setenv("CV84X6_GGML_STATS", "1", 1);
        }

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(backend != nullptr);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ASSERT_TRUE(buf != nullptr);

        for (const auto& kv : f32_inputs) {
            ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size() * sizeof(float));
        }
        for (const auto& kv : bf16_inputs) {
            ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size() * sizeof(ggml_bf16_t));
        }

        ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);

        out_vals.resize(static_cast<size_t>(ggml_nelements(out)));
        ggml_backend_tensor_get(out, out_vals.data(), 0, out_vals.size() * sizeof(float));
        ggml_backend_buffer_free(buf);

        // Capture [cv84x6-sd] stats emitted during ggml_backend_free() to verify zero CPU fallback on NPU.
        std::string stats_log;
        int pipefd[2] = {-1, -1};
        const bool capture = expect_zero_cpu_fb_on_npu && (pipe(pipefd) == 0);
        int saved_stderr = -1;
        if (capture) {
            std::fflush(stderr);
            saved_stderr = dup(STDERR_FILENO);
            if (saved_stderr >= 0) {
                dup2(pipefd[1], STDERR_FILENO);
            }
            close(pipefd[1]);
        }
        ggml_backend_free(backend);
        if (capture) {
            std::fflush(stderr);
            if (saved_stderr >= 0) {
                dup2(saved_stderr, STDERR_FILENO);
                close(saved_stderr);
            }
            char tmp[512];
            ssize_t nr = 0;
            while ((nr = read(pipefd[0], tmp, sizeof(tmp))) > 0) {
                stats_log.append(tmp, static_cast<size_t>(nr));
            }
            close(pipefd[0]);
        }
        if (had_stats) setenv("CV84X6_GGML_STATS", saved_stats.c_str(), 1);
        else unsetenv("CV84X6_GGML_STATS");

        if (expect_zero_cpu_fb_on_npu && !stats_log.empty()) {
            const size_t sd_pos = stats_log.find("[cv84x6-sd]");
            if (sd_pos != std::string::npos) {
                auto parse_u64 = [&](const char* key) -> uint64_t {
                    const size_t p = stats_log.find(key, sd_pos);
                    if (p == std::string::npos) return 0ULL;
                    return std::strtoull(stats_log.c_str() + p + std::strlen(key), nullptr, 10);
                };
                const uint64_t lin_bf16 = parse_u64("lin_bf16=");
                const uint64_t fused = parse_u64("fused=");
                const uint64_t cpu_fb = parse_u64("cpu_fb=");
                if (lin_bf16 + fused > 0ULL) {
                    ASSERT_EQ(cpu_fb, 0ULL);
                }
            }
        }
    };

    // 2. Standalone unaligned BF16 Linear2D + bias: odd/even K and N across M={1, 16, 64}
    const struct { uint32_t K; uint32_t N; uint32_t M; bool expect_npu; } lin_cases[] = {
        {17, 29, 1, false}, {17, 29, 16, true}, {17, 29, 64, true},
        {30, 50, 1, false}, {30, 50, 16, true}, {30, 50, 64, true},
        {50, 64, 1, false}, {50, 64, 16, true}, {50, 64, 64, true},
        {3420, 1280, 1, true}, {3420, 1280, 16, true}, {3420, 1280, 64, true},
    };
    for (const auto& c : lin_cases) {
        std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, c.M);
        ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, c.K, c.N);
        ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.N);
        ggml_tensor* out = ggml_add(ctx, ggml_mul_mat(ctx, w, x), b);

        auto xv = rand_vec(rng, static_cast<size_t>(c.M) * c.K, -0.5f, 0.5f);
        std::vector<float> wf;
        auto wb = make_bf16(static_cast<size_t>(c.N) * c.K, -0.15f, 0.15f, wf);
        auto bv = rand_vec(rng, c.N, -0.2f, 0.2f);

        std::vector<float> got;
        run_bf16_graph(ctx, out, {{x, xv}, {b, bv}}, {{w, wb}}, got, c.expect_npu);

        std::vector<float> ref(static_cast<size_t>(c.M) * c.N, 0.0f);
        for (uint32_t m = 0; m < c.M; ++m) {
            for (uint32_t n = 0; n < c.N; ++n) {
                double acc = bv[n];
                for (uint32_t k = 0; k < c.K; ++k) {
                    acc += static_cast<double>(xv[static_cast<size_t>(m) * c.K + k]) *
                           static_cast<double>(wf[static_cast<size_t>(n) * c.K + k]);
                }
                ref[static_cast<size_t>(m) * c.N + n] = static_cast<float>(acc);
            }
        }
        assert_close_bf16_rel(ref, got, 3e-2f, 2e-2f, 0.9995, "sd_unaligned_bf16_linear");
        ggml_free(ctx);
    }

    // 3. Full Dual-SwiGLU + FusedLinearResidual MLP with unaligned BF16 weights:
    //    (a) Small boundary: H=64, FFN=50 (50 % 16 == 2) across M={1, 16, 64}
    //    (b) Large vision-encoder shape: H=1280, FFN=3420 (3420 % 16 == 12) across M={1, 16, 64}
    const struct { uint32_t H; uint32_t FFN; uint32_t M; bool expect_npu; } mlp_cases[] = {
        {64, 50, 1, false}, {64, 50, 16, true}, {64, 50, 64, true},
        {1280, 3420, 1, true}, {1280, 3420, 16, true}, {1280, 3420, 64, true},
    };
    for (const auto& c : mlp_cases) {
        std::vector<uint8_t> mem(8 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.H, c.M);
        ggml_tensor* w_g = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, c.H, c.FFN);
        ggml_tensor* b_g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.FFN);
        ggml_tensor* w_u = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, c.H, c.FFN);
        ggml_tensor* b_u = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.FFN);
        ggml_tensor* w_d = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, c.FFN, c.H);
        ggml_tensor* b_d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.H);

        ggml_tensor* g = ggml_add(ctx, ggml_mul_mat(ctx, w_g, x), b_g);
        ggml_tensor* u = ggml_add(ctx, ggml_mul_mat(ctx, w_u, x), b_u);
        ggml_tensor* act = ggml_swiglu_split(ctx, g, u);
        ggml_tensor* dn = ggml_add(ctx, ggml_mul_mat(ctx, w_d, act), b_d);
        ggml_tensor* out = ggml_add(ctx, x, dn);

        const float w_scale = (c.FFN >= 1024u) ? 0.04f : 0.15f;
        auto xv = rand_vec(rng, static_cast<size_t>(c.M) * c.H, -0.5f, 0.5f);
        std::vector<float> wgf, wuf, wdf;
        auto wgb = make_bf16(static_cast<size_t>(c.FFN) * c.H, -w_scale, w_scale, wgf);
        auto wub = make_bf16(static_cast<size_t>(c.FFN) * c.H, -w_scale, w_scale, wuf);
        auto wdb = make_bf16(static_cast<size_t>(c.H) * c.FFN, -w_scale, w_scale, wdf);
        auto bgv = rand_vec(rng, c.FFN, -0.1f, 0.1f);
        auto buv = rand_vec(rng, c.FFN, -0.1f, 0.1f);
        auto bdv = rand_vec(rng, c.H, -0.1f, 0.1f);

        std::vector<float> got;
        run_bf16_graph(ctx, out,
                       {{x, xv}, {b_g, bgv}, {b_u, buv}, {b_d, bdv}},
                       {{w_g, wgb}, {w_u, wub}, {w_d, wdb}},
                       got, c.expect_npu);

        std::vector<float> av(static_cast<size_t>(c.M) * c.FFN, 0.0f);
        std::vector<float> ref(static_cast<size_t>(c.M) * c.H, 0.0f);
        for (uint32_t m = 0; m < c.M; ++m) {
            for (uint32_t f = 0; f < c.FFN; ++f) {
                double ag = bgv[f], au = buv[f];
                for (uint32_t h = 0; h < c.H; ++h) {
                    const double xh = xv[static_cast<size_t>(m) * c.H + h];
                    ag += xh * wgf[static_cast<size_t>(f) * c.H + h];
                    au += xh * wuf[static_cast<size_t>(f) * c.H + h];
                }
                const float g_val = static_cast<float>(ag);
                const float u_val = static_cast<float>(au);
                av[static_cast<size_t>(m) * c.FFN + f] = (g_val / (1.0f + std::exp(-g_val))) * u_val;
            }
            for (uint32_t h = 0; h < c.H; ++h) {
                double ad = bdv[h];
                for (uint32_t f = 0; f < c.FFN; ++f) {
                    ad += static_cast<double>(av[static_cast<size_t>(m) * c.FFN + f]) *
                          wdf[static_cast<size_t>(h) * c.FFN + f];
                }
                ref[static_cast<size_t>(m) * c.H + h] = xv[static_cast<size_t>(m) * c.H + h] + static_cast<float>(ad);
            }
        }
        assert_close_bf16_rel(ref, got, 5e-2f, 2.5e-2f, 0.999, "sd_unaligned_bf16_mlp");
        ggml_free(ctx);
    }
}

TEST_CASE(sd_dynamic_conv_compute_scheduler_and_joined_invalidation) {
    // Regression: dynamic conv2d weights computed in-graph (ggml_cast -> ggml_conv_2d_direct,
    // including default ggml_backend_sched_alloc_graph COMPUTE buffers) and mutated across
    // direct/graph/joined submissions must never serve stale cached weight packs, while
    // static WEIGHTS buffers retain cache hits across unwritten submits.
    ggml_backend_dev_t dev = load_cv84x6_dev();
    ASSERT_TRUE(dev != nullptr);

    constexpr int C = 16;
    const float signs[6] = {1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f};

    // 1. Default scheduler placement (auto COMPUTE buffer) for cast(F32->F16) -> conv_2d_direct
    {
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr && cpu != nullptr);
        std::vector<uint8_t> meta(2u << 20, 0);
        ggml_context* ctx = ggml_init({meta.size(), meta.data(), true});
        ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 3, C, 1);
        ggml_tensor* f = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, C, C);
        ggml_set_input(x);
        ggml_set_input(f);
        ggml_tensor* w = ggml_cast(ctx, f, GGML_TYPE_F16);
        ggml_tensor* y = ggml_conv_2d_direct(ctx, w, x, 1, 1, 0, 0, 1, 1);
        ggml_set_output(y);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(gf, y);
        ggml_backend_t backends[2] = {be, cpu};
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, true);
        ASSERT_TRUE(sched != nullptr);
        ASSERT_TRUE(ggml_backend_sched_alloc_graph(sched, gf));
        ASSERT_EQ(ggml_backend_buffer_get_usage(w->buffer), GGML_BACKEND_BUFFER_USAGE_COMPUTE);

        std::vector<float> xv(static_cast<size_t>(ggml_nelements(x))), out(xv.size());
        for (size_t i = 0; i < xv.size(); ++i) xv[i] = static_cast<float>(static_cast<int>(i % 11) + 1);
        std::vector<float> fv(C * C, 0.0f);
        for (float s : signs) {
            for (int i = 0; i < C; ++i) fv[static_cast<size_t>(i * C + i)] = s;
            ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
            ggml_backend_tensor_set(f, fv.data(), 0, ggml_nbytes(f));
            ASSERT_EQ(ggml_backend_sched_graph_compute(sched, gf), GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
            for (size_t i = 0; i < out.size(); ++i) {
                ASSERT_TRUE(std::fabs(out[i] - xv[i] * s) < 1e-3f);
            }
        }
        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        ggml_backend_free(cpu);
        ggml_backend_free(be);
    }

    // 2. Multi-buffer (12 buffers) COMPUTE/WEIGHTS mutation via direct, separate graph (cross-backend), and joined graph
    const char* modes[3] = {"direct", "graph", "joined"};
    const ggml_backend_buffer_usage usages[2] = {
        GGML_BACKEND_BUFFER_USAGE_COMPUTE,
        GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
    };
    for (const char* mode : modes) {
        for (ggml_backend_buffer_usage usage : usages) {
            ggml_backend_t reader = ggml_backend_dev_init(dev, nullptr);
            ggml_backend_t writer = (std::strcmp(mode, "graph") == 0)
                                        ? ggml_backend_dev_init(dev, nullptr)
                                        : reader;
            ASSERT_TRUE(reader != nullptr && writer != nullptr);
            constexpr int N = 12;
            std::vector<uint8_t> meta(4u << 20, 0);
            ggml_context* c = ggml_init({meta.size(), meta.data(), true});
            std::vector<std::vector<uint8_t>> wmetas(N, std::vector<uint8_t>(256u << 10, 0));
            std::array<ggml_context*, N> wc{};
            std::array<ggml_backend_buffer_t, N> wb{};
            std::array<ggml_tensor*, N> w{}, y{}, cp{}, z{};
            ggml_tensor* x = ggml_new_tensor_4d(c, GGML_TYPE_F32, 4, 3, C, 1);
            ggml_tensor* repl = ggml_new_tensor_4d(c, GGML_TYPE_F16, 1, 1, C, C);
            ggml_cgraph* full = ggml_new_graph_custom(c, 512, false);
            ggml_cgraph* write = ggml_new_graph_custom(c, 512, false);
            ggml_cgraph* joined = ggml_new_graph_custom(c, 512, false);
            for (int i = 0; i < N; ++i) {
                wc[i] = ggml_init({wmetas[static_cast<size_t>(i)].size(), wmetas[static_cast<size_t>(i)].data(), true});
                w[i] = ggml_new_tensor_4d(wc[i], GGML_TYPE_F16, 1, 1, C, C);
                wb[i] = ggml_backend_alloc_ctx_tensors(wc[i], reader);
                ASSERT_TRUE(wb[i] != nullptr);
                ggml_backend_buffer_set_usage(wb[i], usage);
                y[i] = ggml_conv_2d_direct(c, w[i], x, 1, 1, 0, 0, 1, 1);
                ggml_set_output(y[i]);
                ggml_build_forward_expand(full, y[i]);
                cp[i] = ggml_cpy(c, repl, w[i]);
                ggml_set_output(cp[i]);
                ggml_build_forward_expand(write, cp[i]);
                if (std::strcmp(mode, "joined") == 0) {
                    z[i] = ggml_conv_2d_direct(c, cp[i], x, 1, 1, 0, 0, 1, 1);
                    ggml_set_output(z[i]);
                    ggml_build_forward_expand(joined, z[i]);
                }
            }
            ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(c, reader);
            ASSERT_TRUE(cbuf != nullptr);
            ggml_backend_buffer_set_usage(cbuf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

            std::vector<float> xv(static_cast<size_t>(ggml_nelements(x))), out(xv.size());
            for (size_t i = 0; i < xv.size(); ++i) xv[i] = static_cast<float>(static_cast<int>(i % 17) - 5);
            ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
            auto set_diag = [](ggml_tensor* dst, float sign) {
                std::vector<ggml_fp16_t> mat(C * C, ggml_fp32_to_fp16(0.0f));
                for (int j = 0; j < C; ++j) mat[static_cast<size_t>(j * C + j)] = ggml_fp32_to_fp16(sign);
                ggml_backend_tensor_set(dst, mat.data(), 0, ggml_nbytes(dst));
            };
            for (int i = 0; i < N; ++i) set_diag(w[i], 1.0f);

            for (int k = 0; k < 6; ++k) {
                const float s = signs[k];
                const bool changing = (k == 2 || k == 4);
                const bool run_joined = (std::strcmp(mode, "joined") == 0) && changing;
                if (changing) {
                    set_diag(repl, s);
                    if (std::strcmp(mode, "direct") == 0) {
                        for (int i = 0; i < N; ++i) set_diag(w[i], s);
                    } else if (std::strcmp(mode, "graph") == 0) {
                        ASSERT_EQ(ggml_backend_graph_compute(writer, write), GGML_STATUS_SUCCESS);
                    }
                }
                ASSERT_EQ(ggml_backend_graph_compute(reader, run_joined ? joined : full), GGML_STATUS_SUCCESS);
                for (int i = 0; i < N; ++i) {
                    ggml_backend_tensor_get(run_joined ? z[i] : y[i], out.data(), 0, ggml_nbytes(y[i]));
                    for (size_t t = 0; t < out.size(); ++t) {
                        ASSERT_TRUE(std::fabs(out[t] - xv[t] * s) < 1e-3f);
                    }
                }
            }
            ggml_backend_buffer_free(cbuf);
            ggml_free(c);
            for (int i = 0; i < N; ++i) {
                ggml_backend_buffer_free(wb[i]);
                ggml_free(wc[i]);
            }
            if (writer != reader) ggml_backend_free(writer);
            ggml_backend_free(reader);
        }
    }

    // 3. Per-graph stats emission (CV84X6_GGML_PER_GRAPH_STATS=1) flushes [cv84x6-ggml-turn]
    //    before backend teardown so long-lived servers expose per-turn fallback counts.
    {
        const char* prev = std::getenv("CV84X6_GGML_PER_GRAPH_STATS");
        std::string saved = prev ? prev : "";
        const bool had_prev = (prev != nullptr);
        setenv("CV84X6_GGML_PER_GRAPH_STATS", "1", 1);
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(be != nullptr);
        std::vector<uint8_t> meta(2u << 20, 0);
        ggml_context* ctx = ggml_init({meta.size(), meta.data(), true});
        ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 3, C, 1);
        ggml_tensor* w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 1, 1, C, C);
        ggml_tensor* y = ggml_conv_2d_direct(ctx, w, x, 1, 1, 0, 0, 1, 1);
        ggml_set_output(y);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ASSERT_TRUE(buf != nullptr);
        ggml_backend_buffer_clear(buf, 0);

        int pipefd[2] = {-1, -1};
        int saved_stderr = -1;
        ASSERT_TRUE(pipe(pipefd) == 0);
        std::fflush(stderr);
        saved_stderr = dup(STDERR_FILENO);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[1]);
        ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
        // Capture BEFORE ggml_backend_free(be) to prove output does not wait for destructor.
        std::fflush(stderr);
        dup2(saved_stderr, STDERR_FILENO);
        close(saved_stderr);
        std::string turn_log;
        char tmp[512];
        ssize_t nr = 0;
        while ((nr = read(pipefd[0], tmp, sizeof(tmp))) > 0) {
            turn_log.append(tmp, static_cast<size_t>(nr));
        }
        close(pipefd[0]);
        ASSERT_TRUE(turn_log.find("[cv84x6-ggml-turn]") != std::string::npos);
        ASSERT_TRUE(turn_log.find("fallback=0") != std::string::npos);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(be);
        if (had_prev) setenv("CV84X6_GGML_PER_GRAPH_STATS", saved.c_str(), 1);
        else unsetenv("CV84X6_GGML_PER_GRAPH_STATS");
    }
}

TEST_CASE(sd_fused_adaln_mlp_multibuf_invalidation_and_multirow_stride) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    constexpr int H = 128;
    constexpr int F = 256;

    auto run_case = [&](int M, bool split_buf, bool via_graph_copy, bool compute_fc2,
                        bool equal_edges, bool fixed_fc2, bool capture_stats,
                        std::string* out_stats) {
        int pipefd[2] = {-1, -1};
        int saved_stderr = -1;
        std::string saved_stats_env;
        std::string saved_debug_env;
        const char* prev_stats = std::getenv("CV84X6_GGML_STATS");
        const char* prev_debug = std::getenv("CV84X6_GGML_DEBUG");
        if (capture_stats) {
            if (prev_stats) saved_stats_env = prev_stats;
            if (prev_debug) saved_debug_env = prev_debug;
            setenv("CV84X6_GGML_STATS", "1", 1);
            setenv("CV84X6_GGML_DEBUG", "1", 1);
            ASSERT_TRUE(pipe(pipefd) == 0);
            std::fflush(stderr);
            saved_stderr = dup(STDERR_FILENO);
            dup2(pipefd[1], STDERR_FILENO);
            close(pipefd[1]);
        }

        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr && cpu != nullptr);

        auto mk_ctx = []() { return ggml_init({4u << 20, nullptr, true}); };
        ggml_context* w_ctx = mk_ctx();
        ggml_context* wb_ctx = split_buf ? mk_ctx() : w_ctx;
        ggml_context* c_ctx = mk_ctx();

        auto make_mat = [](ggml_context* wc, int k, int n) {
            return ggml_new_tensor_2d(wc, GGML_TYPE_F16, k, n);
        };
        ggml_tensor* wa = make_mat(w_ctx, H, 3 * H);
        ggml_tensor* w1 = make_mat(w_ctx, H, F);
        ggml_tensor* w2 = make_mat(wb_ctx, F, H);
        ggml_tensor* one = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, 1);

        ggml_backend_buffer_t b1 = ggml_backend_alloc_ctx_tensors(w_ctx, be);
        ASSERT_TRUE(b1 != nullptr);
        ggml_backend_buffer_set_usage(b1, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t b2 = nullptr;
        if (split_buf) {
            b2 = ggml_backend_alloc_ctx_tensors(wb_ctx, be);
            ASSERT_TRUE(b2 != nullptr);
            ggml_backend_buffer_set_usage(
                b2, compute_fc2 ? GGML_BACKEND_BUFFER_USAGE_COMPUTE : GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ASSERT_TRUE(w2->buffer != wa->buffer);
        }

        ggml_tensor* x = ggml_new_tensor_2d(c_ctx, GGML_TYPE_F32, H, M);
        ggml_tensor* cond = ggml_dup_tensor(c_ctx, x);
        ggml_tensor* new_w = ggml_dup_tensor(c_ctx, w2);
        ggml_tensor* cpy = ggml_cpy(c_ctx, new_w, w2);
        ggml_set_output(cpy);
        ggml_cgraph* commit_gf = ggml_new_graph_custom(c_ctx, 16, false);
        ggml_build_forward_expand(commit_gf, cpy);

        ggml_tensor* ada = ggml_mul_mat(c_ctx, wa, cond);
        auto part = [&](int idx) {
            return ggml_view_2d(c_ctx, ada, H, M, ada->nb[1], static_cast<size_t>(idx) * H * sizeof(float));
        };
        ggml_tensor* shift = part(0);
        ggml_tensor* scale = part(1);
        ggml_tensor* gate = part(2);
        ggml_tensor* ln = ggml_norm(c_ctx, x, 1e-5f);
        ggml_tensor* mod = ggml_add(c_ctx, ggml_mul(c_ctx, ln, ggml_add(c_ctx, scale, one)), shift);
        ggml_tensor* h = ggml_relu(c_ctx, ggml_mul_mat(c_ctx, w1, mod));
        ggml_tensor* out = ggml_add(c_ctx, x, ggml_mul(c_ctx, ggml_mul_mat(c_ctx, w2, h), gate));
        ggml_set_output(out);
        ggml_cgraph* gf = ggml_new_graph_custom(c_ctx, 128, false);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(c_ctx, be);
        ASSERT_TRUE(cbuf != nullptr);
        ggml_backend_buffer_set_usage(cbuf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

        const float one_val = 1.0f;
        ggml_backend_tensor_set(one, &one_val, 0, sizeof(float));

        std::vector<float> xv(static_cast<size_t>(H * M), 1.0f);
        std::vector<float> cv(static_cast<size_t>(H * M), 1.0f);
        for (size_t i = 1; i < xv.size(); i += 2) xv[i] = -1.0f;
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(cond, cv.data(), 0, ggml_nbytes(cond));

        auto set_diag = [&](ggml_tensor* t, int sign, int row_off) {
            std::vector<ggml_fp16_t> mat(static_cast<size_t>(ggml_nelements(t)), ggml_fp32_to_fp16(0.0f));
            for (int i = 0; i < H; ++i) {
                mat[static_cast<size_t>(i + row_off) * static_cast<size_t>(t->ne[0]) + static_cast<size_t>(i)] =
                    ggml_fp32_to_fp16(static_cast<float>(sign));
            }
            ggml_backend_tensor_set(t, mat.data(), 0, ggml_nbytes(t));
        };

        if (equal_edges) {
            std::vector<ggml_fp16_t> a(static_cast<size_t>(3 * H * H), ggml_fp32_to_fp16(0.0f));
            for (int i = 0; i < 3 * H; ++i) {
                a[static_cast<size_t>(i) * H + static_cast<size_t>(i % H)] =
                    ggml_fp32_to_fp16((i / H == 1) ? 0.0f : 2.0f);
            }
            ggml_backend_tensor_set(wa, a.data(), 0, ggml_nbytes(wa));
        } else {
            set_diag(wa, 1, 2 * H);
        }
        set_diag(w1, 1, 0);

        int last_sign = 0;
        std::vector<float> got(xv.size(), 0.0f);
        const int seq[6] = {1, 1, -1, -1, 1, 1};
        for (int iter = 0; iter < 6; ++iter) {
            const int sign = fixed_fc2 ? 1 : seq[iter];
            if (sign != last_sign) {
                if (via_graph_copy && last_sign != 0) {
                    set_diag(new_w, sign, 0);
                    ASSERT_EQ(ggml_backend_graph_compute(be, commit_gf), GGML_STATUS_SUCCESS);
                    ggml_backend_synchronize(be);
                } else {
                    set_diag(w2, sign, 0);
                }
                last_sign = sign;
            }
            ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
            for (size_t i = 0; i < got.size(); ++i) {
                float z = xv[i] / std::sqrt(1.0f + 1e-5f);
                if (equal_edges) z = (z + 2.0f) * 2.0f;
                const float exp = xv[i] + std::max(0.0f, z) * static_cast<float>(sign);
                ASSERT_TRUE(std::isfinite(got[i]));
                ASSERT_TRUE(std::fabs(got[i] - exp) <= 0.02f);
            }
        }

        ggml_backend_buffer_free(cbuf);
        if (b2) ggml_backend_buffer_free(b2);
        ggml_backend_buffer_free(b1);
        ggml_free(c_ctx);
        if (split_buf) ggml_free(wb_ctx);
        ggml_free(w_ctx);
        ggml_backend_free(be);
        ggml_backend_free(cpu);

        if (capture_stats) {
            std::fflush(stderr);
            dup2(saved_stderr, STDERR_FILENO);
            close(saved_stderr);
            std::string captured;
            char buf[512];
            ssize_t n = 0;
            while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
                captured.append(buf, static_cast<size_t>(n));
            }
            close(pipefd[0]);
            if (prev_stats) setenv("CV84X6_GGML_STATS", saved_stats_env.c_str(), 1);
            else unsetenv("CV84X6_GGML_STATS");
            if (prev_debug) setenv("CV84X6_GGML_DEBUG", saved_debug_env.c_str(), 1);
            else unsetenv("CV84X6_GGML_DEBUG");
            if (out_stats) *out_stats = std::move(captured);
        }
    };

    // 1. Cross-buffer WEIGHTS direct mutation & CPY graph mutation invalidate multi-owner slab cache,
    //    while unchanged iterations preserve multi-owner weight cache hits (w_hit == 3, w_miss == 3).
    std::string split_stats;
    run_case(/*M=*/1, /*split=*/true, /*graph_copy=*/false, /*compute=*/false,
             /*equal_edges=*/false, /*fixed_fc2=*/false, /*capture_stats=*/true, &split_stats);
    if (split_stats.find("mode=npu") != std::string::npos) {
        ASSERT_TRUE(split_stats.find("w_hit=3 w_miss=3") != std::string::npos);
    }

    run_case(/*M=*/1, /*split=*/true, /*graph_copy=*/true, /*compute=*/false,
             /*equal_edges=*/false, /*fixed_fc2=*/false, /*capture_stats=*/false, nullptr);
    run_case(/*M=*/1, /*split=*/true, /*graph_copy=*/false, /*compute=*/true,
             /*equal_edges=*/false, /*fixed_fc2=*/false, /*capture_stats=*/false, nullptr);

    // 2. Multi-row AdaLN-Zero (M=2, M=3) must pass explicit 3*H row stride to modulation and gate ops,
    //    producing exact parity on every row for both same-buffer and split-buffer weights.
    std::string fixed_m2_stats;
    run_case(/*M=*/2, /*split=*/true, /*graph_copy=*/false, /*compute=*/false,
             /*equal_edges=*/false, /*fixed_fc2=*/true, /*capture_stats=*/true, &fixed_m2_stats);
    if (fixed_m2_stats.find("mode=npu") != std::string::npos) {
        ASSERT_TRUE(fixed_m2_stats.find("w_hit=5 w_miss=1") != std::string::npos);
    }

    run_case(/*M=*/2, /*split=*/false, /*graph_copy=*/false, /*compute=*/false,
             /*equal_edges=*/true, /*fixed_fc2=*/true, /*capture_stats=*/false, nullptr);
    run_case(/*M=*/3, /*split=*/true, /*graph_copy=*/false, /*compute=*/false,
             /*equal_edges=*/false, /*fixed_fc2=*/true, /*capture_stats=*/false, nullptr);

    // 3. Planner view stride guard: broadcast view (nb[1]==0) must NOT fuse as 3*H strided AdaLN
    //    and must match CPU reference on every row via the fallback path.
    {
        constexpr int M = 2;
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr && cpu != nullptr);
        auto run_broadcast = [&](ggml_backend_t backend) -> std::vector<float> {
            ggml_context* c = ggml_init({4u << 20, nullptr, true});
            ggml_tensor* wa = ggml_new_tensor_2d(c, GGML_TYPE_F16, H, 3 * H);
            ggml_tensor* w1 = ggml_new_tensor_2d(c, GGML_TYPE_F16, H, F);
            ggml_tensor* w2 = ggml_new_tensor_2d(c, GGML_TYPE_F16, F, H);
            ggml_tensor* one = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1);
            ggml_tensor* x = ggml_new_tensor_2d(c, GGML_TYPE_F32, H, M);
            ggml_tensor* cond = ggml_new_tensor_2d(c, GGML_TYPE_F32, H, M);
            ggml_tensor* ada = ggml_mul_mat(c, wa, cond);
            // Non-3H row stride (nb[1] == 0 broadcast row 0 to both rows)
            auto bview = [&](int idx) {
                return ggml_view_2d(c, ada, H, M, /*nb1=*/0, static_cast<size_t>(idx) * H * sizeof(float));
            };
            ggml_tensor* ln = ggml_norm(c, x, 1e-5f);
            ggml_tensor* mod = ggml_add(c, ggml_mul(c, ln, ggml_add(c, bview(1), one)), bview(0));
            ggml_tensor* h = ggml_relu(c, ggml_mul_mat(c, w1, mod));
            ggml_tensor* out = ggml_add(c, x, ggml_mul(c, ggml_mul_mat(c, w2, h), bview(2)));
            ggml_set_output(out);
            ggml_cgraph* gf = ggml_new_graph_custom(c, 128, false);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, backend);
            ASSERT_TRUE(buf != nullptr);

            const float one_val = 1.0f;
            ggml_backend_tensor_set(one, &one_val, 0, sizeof(float));
            std::vector<float> xv(H * M, 1.0f), cv(H * M, 0.0f);
            for (int i = 1; i < H * M; i += 2) xv[static_cast<size_t>(i)] = -1.0f;
            for (int i = 0; i < H; ++i) {
                cv[static_cast<size_t>(i)] = 1.0f;        // row 0: cond = 1
                cv[static_cast<size_t>(H + i)] = -2.0f;   // row 1: cond = -2 (ignored due to nb1==0)
            }
            ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
            ggml_backend_tensor_set(cond, cv.data(), 0, ggml_nbytes(cond));
            auto fill_diag = [&](ggml_tensor* t, int row_off) {
                std::vector<ggml_fp16_t> mat(static_cast<size_t>(ggml_nelements(t)), ggml_fp32_to_fp16(0.0f));
                for (int i = 0; i < H; ++i) {
                    mat[static_cast<size_t>(i + row_off) * static_cast<size_t>(t->ne[0]) + static_cast<size_t>(i)] =
                        ggml_fp32_to_fp16(1.0f);
                }
                ggml_backend_tensor_set(t, mat.data(), 0, ggml_nbytes(t));
            };
            fill_diag(wa, 2 * H);
            fill_diag(w1, 0);
            fill_diag(w2, 0);

            ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
            std::vector<float> res(H * M, 0.0f);
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_backend_buffer_free(buf);
            ggml_free(c);
            return res;
        };
        auto ref = run_broadcast(cpu);
        auto got = run_broadcast(be);
        assert_close(ref, got, 0.02f, "adaln_broadcast_view_fallback");
        ggml_backend_free(be);
        ggml_backend_free(cpu);
    }
}

TEST_CASE(sd_host_weights_bias_invalidation_and_device_cache_hits) {
    ggml_backend_dev_t dev = load_cv84x6_dev();
    constexpr int H = 128;
    constexpr int F = 256;

    auto run_bias_case = [&](int M, bool single_cell, bool rebuild_graph, bool capture_stats,
                             std::string* out_stats) {
        int pipefd[2] = {-1, -1};
        int saved_stderr = -1;
        std::string saved_stats_env;
        std::string saved_debug_env;
        const char* prev_stats = std::getenv("CV84X6_GGML_STATS");
        const char* prev_debug = std::getenv("CV84X6_GGML_DEBUG");
        if (capture_stats) {
            if (prev_stats) saved_stats_env = prev_stats;
            if (prev_debug) saved_debug_env = prev_debug;
            setenv("CV84X6_GGML_STATS", "1", 1);
            setenv("CV84X6_GGML_DEBUG", "1", 1);
            ASSERT_TRUE(pipe(pipefd) == 0);
            std::fflush(stderr);
            saved_stderr = dup(STDERR_FILENO);
            dup2(pipefd[1], STDERR_FILENO);
            close(pipefd[1]);
        }

        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ASSERT_TRUE(be != nullptr && cpu != nullptr);

        auto mk_ctx = []() { return ggml_init({4u << 20, nullptr, true}); };
        ggml_context* w_ctx = mk_ctx();
        ggml_context* wb_ctx = mk_ctx();

        auto make_mat = [](ggml_context* wc, int k, int n) {
            return ggml_new_tensor_2d(wc, GGML_TYPE_F16, k, n);
        };
        ggml_tensor* wa = make_mat(w_ctx, H, 3 * H);
        ggml_tensor* w1 = make_mat(w_ctx, H, F);
        ggml_tensor* w2 = make_mat(w_ctx, F, H);
        ggml_tensor* one = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, 1);
        ggml_tensor* b1 = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, F);
        ggml_tensor* b2 = ggml_new_tensor_1d(wb_ctx, GGML_TYPE_F32, H);

        ggml_backend_buffer_t dev_buf = ggml_backend_alloc_ctx_tensors(w_ctx, be);
        ggml_backend_buffer_type_t host_buft = ggml_backend_cpu_buffer_type();
        ASSERT_TRUE(dev_buf != nullptr && ggml_backend_supports_buft(be, host_buft));
        ggml_backend_buffer_t host_buf = ggml_backend_alloc_ctx_tensors_from_buft(wb_ctx, host_buft);
        ASSERT_TRUE(host_buf != nullptr && ggml_backend_buffer_is_host(host_buf));
        ggml_backend_buffer_set_usage(dev_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_set_usage(host_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<float> xv(static_cast<size_t>(H * M), 0.0f);
        std::vector<float> cv(static_cast<size_t>(H * M), 0.0f);
        std::vector<float> zeros(static_cast<size_t>(F), 0.0f);
        for (int i = 0; i < H * M; ++i) {
            xv[static_cast<size_t>(i)] = (i % 2) ? -1.0f : 1.0f;
            cv[static_cast<size_t>(i)] = static_cast<float>(1 + (i / H) % 4) * 0.5f;
        }
        const float one_val = 1.0f;
        ggml_backend_tensor_set(one, &one_val, 0, sizeof(float));
        ggml_backend_tensor_set(b1, zeros.data(), 0, ggml_nbytes(b1));
        auto fill_diag = [&](ggml_tensor* t, int row_off) {
            std::vector<ggml_fp16_t> mat(static_cast<size_t>(ggml_nelements(t)), ggml_fp32_to_fp16(0.0f));
            for (int i = 0; i < H; ++i) {
                mat[static_cast<size_t>(i + row_off) * static_cast<size_t>(t->ne[0]) + static_cast<size_t>(i)] =
                    ggml_fp32_to_fp16(1.0f);
            }
            ggml_backend_tensor_set(t, mat.data(), 0, ggml_nbytes(t));
        };
        fill_diag(wa, 2 * H);
        fill_diag(w1, 0);
        fill_diag(w2, 0);

        struct BuiltGraph {
            ggml_context* c_ctx = nullptr;
            ggml_tensor* x = nullptr;
            ggml_tensor* cond = nullptr;
            ggml_tensor* out = nullptr;
            ggml_cgraph* gf = nullptr;
            ggml_backend_sched_t sched = nullptr;
        };
        auto build_graph = [&]() -> BuiltGraph {
            BuiltGraph bg;
            bg.c_ctx = mk_ctx();
            bg.x = ggml_new_tensor_2d(bg.c_ctx, GGML_TYPE_F32, H, M);
            bg.cond = ggml_dup_tensor(bg.c_ctx, bg.x);
            ggml_set_input(bg.x);
            ggml_set_input(bg.cond);
            ggml_tensor* ada = ggml_mul_mat(bg.c_ctx, wa, bg.cond);
            auto part = [&](int idx) {
                return ggml_view_2d(bg.c_ctx, ada, H, M, ada->nb[1],
                                    static_cast<size_t>(idx) * H * sizeof(float));
            };
            ggml_tensor* ln = ggml_norm(bg.c_ctx, bg.x, 1e-5f);
            ggml_tensor* mod = ggml_add(bg.c_ctx, ggml_mul(bg.c_ctx, ln, ggml_add(bg.c_ctx, part(1), one)), part(0));
            ggml_tensor* h = ggml_relu(bg.c_ctx, ggml_add(bg.c_ctx, ggml_mul_mat(bg.c_ctx, w1, mod), b1));
            ggml_tensor* biased = ggml_add(bg.c_ctx, ggml_mul_mat(bg.c_ctx, w2, h), b2);
            bg.out = ggml_add(bg.c_ctx, bg.x, ggml_mul(bg.c_ctx, biased, part(2)));
            ggml_set_output(bg.out);
            bg.gf = ggml_new_graph_custom(bg.c_ctx, 128, false);
            ggml_build_forward_expand(bg.gf, bg.out);

            ggml_backend_t backends[2] = {be, cpu};
            bg.sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, true);
            ASSERT_TRUE(bg.sched != nullptr);
            ASSERT_TRUE(ggml_backend_sched_alloc_graph(bg.sched, bg.gf));
            const int n_nodes = ggml_graph_n_nodes(bg.gf);
            int assigned = 0;
            for (int i = 0; i < n_nodes; ++i) {
                ggml_tensor* node = ggml_graph_node(bg.gf, i);
                ASSERT_TRUE(ggml_backend_supports_op(be, node));
                if (ggml_backend_sched_get_tensor_backend(bg.sched, node) == be) ++assigned;
            }
            ASSERT_EQ(assigned, n_nodes);
            return bg;
        };
        auto destroy_graph = [](BuiltGraph& bg) {
            if (bg.sched) ggml_backend_sched_free(bg.sched);
            if (bg.c_ctx) ggml_free(bg.c_ctx);
            bg = BuiltGraph{};
        };

        BuiltGraph shared_bg;
        if (!rebuild_graph) shared_bg = build_graph();

        constexpr int kCellCol = 62;
        const int seq[6] = {1, 1, -1, -1, 1, 1};
        int last_sign = 0;
        std::vector<float> got(xv.size(), 0.0f);
        for (int iter = 0; iter < 6; ++iter) {
            const int sign = seq[iter];
            std::vector<float> want(static_cast<size_t>(H), single_cell ? 0.5f : static_cast<float>(sign) * 0.5f);
            if (single_cell) want[kCellCol] = static_cast<float>(sign) * 0.5f;
            if (single_cell) {
                if (last_sign == 0) {
                    ggml_backend_tensor_set(b2, want.data(), 0, ggml_nbytes(b2));
                } else if (last_sign != sign) {
                    ggml_backend_tensor_set(b2, &want[kCellCol], static_cast<size_t>(kCellCol) * sizeof(float),
                                            sizeof(float));
                }
            } else if (last_sign != sign) {
                ggml_backend_tensor_set(b2, want.data(), 0, ggml_nbytes(b2));
            }
            last_sign = sign;

            std::vector<float> readback(static_cast<size_t>(H), 0.0f);
            ggml_backend_tensor_get(b2, readback.data(), 0, ggml_nbytes(b2));
            ASSERT_TRUE(readback == want);

            BuiltGraph local_bg;
            BuiltGraph& bg = rebuild_graph ? (local_bg = build_graph()) : shared_bg;
            ggml_backend_tensor_set(bg.x, xv.data(), 0, ggml_nbytes(bg.x));
            ggml_backend_tensor_set(bg.cond, cv.data(), 0, ggml_nbytes(bg.cond));
            ASSERT_EQ(ggml_backend_sched_graph_compute(bg.sched, bg.gf), GGML_STATUS_SUCCESS);
            ggml_backend_sched_synchronize(bg.sched);
            ggml_backend_tensor_get(bg.out, got.data(), 0, ggml_nbytes(bg.out));

            for (size_t i = 0; i < got.size(); ++i) {
                const float z = xv[i] / std::sqrt(1.0f + 1e-5f);
                const float exp = xv[i] + cv[i] * (std::max(0.0f, z) + want[i % H]);
                ASSERT_TRUE(std::isfinite(got[i]));
                ASSERT_TRUE(std::fabs(got[i] - exp) <= 0.02f);
            }
            if (rebuild_graph) destroy_graph(local_bg);
        }
        if (!rebuild_graph) destroy_graph(shared_bg);

        ggml_backend_buffer_free(host_buf);
        ggml_backend_buffer_free(dev_buf);
        ggml_free(wb_ctx);
        ggml_free(w_ctx);
        ggml_backend_free(be);
        ggml_backend_free(cpu);

        if (capture_stats) {
            std::fflush(stderr);
            dup2(saved_stderr, STDERR_FILENO);
            close(saved_stderr);
            std::string captured;
            char buf[512];
            ssize_t n = 0;
            while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
                captured.append(buf, static_cast<size_t>(n));
            }
            close(pipefd[0]);
            if (prev_stats) setenv("CV84X6_GGML_STATS", saved_stats_env.c_str(), 1);
            else unsetenv("CV84X6_GGML_STATS");
            if (prev_debug) setenv("CV84X6_GGML_DEBUG", saved_debug_env.c_str(), 1);
            else unsetenv("CV84X6_GGML_DEBUG");
            if (out_stats) *out_stats = std::move(captured);
        }
    };

    // 1. M=3 whole-tensor host WEIGHTS F32 bias rewrite: must never reuse stale F32 slab while keeping
    //    fused NPU execution (fused=6, cpu_fb=0) and static device weight cache hits (w_hit=5, w_miss=1).
    std::string stats_m3;
    run_bias_case(/*M=*/3, /*single_cell=*/false, /*rebuild_graph=*/false, /*capture_stats=*/true, &stats_m3);
    if (stats_m3.find("mode=npu") != std::string::npos) {
        ASSERT_TRUE(stats_m3.find("fused=6 ") != std::string::npos);
        ASSERT_TRUE(stats_m3.find("cpu_fb=0") != std::string::npos);
        ASSERT_TRUE(stats_m3.find("w_hit=5 w_miss=1") != std::string::npos);
    }

    // 2. M=1 whole-tensor host WEIGHTS F32 bias rewrite
    run_bias_case(/*M=*/1, /*single_cell=*/false, /*rebuild_graph=*/false, /*capture_stats=*/false, nullptr);

    // 3. Single-element 4-byte host WEIGHTS F32 bias overwrite (col=62, offset=248)
    run_bias_case(/*M=*/3, /*single_cell=*/true, /*rebuild_graph=*/false, /*capture_stats=*/false, nullptr);

    // 4. Rebuilding graph and scheduler on every call with retained backend and weight buffers
    run_bias_case(/*M=*/3, /*single_cell=*/false, /*rebuild_graph=*/true, /*capture_stats=*/false, nullptr);
}

TEST_CASE(sd_nonzero_offset_bias_and_norm_views_parity) {
    ggml_backend_dev_t dev = load_cv84x6_dev();

    // 1. Standalone Linear2D and Norm+Linear with independent copy vs 0/256/512 B offset views
    //    and strided non-contiguous bias view safe fallback.
    {
        constexpr int K = 128, M = 4;
        for (int norm_mode = 0; norm_mode < 2; ++norm_mode) {
            for (int variant = 0; variant < 5; ++variant) {
                // variant: 0=copy, 1=view@0B, 2=view@256B, 3=view@512B, 4=strided non-contiguous view
                ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
                ASSERT_TRUE(be != nullptr);
                auto mk = []() { return ggml_init({2u << 20, nullptr, true}); };
                ggml_context* w_ctx = mk();
                ggml_context* b_ctx = mk();
                ggml_context* c_ctx = mk();

                ggml_tensor* kernel = ggml_new_tensor_2d(w_ctx, GGML_TYPE_F16, K, K);
                ggml_tensor* src = ggml_new_tensor_1d(b_ctx, GGML_TYPE_F32, 2 * K);
                ggml_tensor* bias = nullptr;
                int elem_off = 0;
                if (variant == 0) {
                    bias = ggml_new_tensor_1d(b_ctx, GGML_TYPE_F32, K);
                } else if (variant == 4) {
                    // Strided non-contiguous view [1, K] with stride 8 bytes -> must refuse absorption cleanly.
                    bias = ggml_view_2d(b_ctx, src, 1, K, 2u * sizeof(float), sizeof(float));
                } else {
                    elem_off = (variant == 1) ? 0 : (variant == 2 ? 64 : 128);
                    bias = ggml_view_1d(b_ctx, src, K, static_cast<size_t>(elem_off) * sizeof(float));
                }

                ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(w_ctx, be);
                ggml_backend_buffer_t b_buf = ggml_backend_alloc_ctx_tensors(b_ctx, be);
                ASSERT_TRUE(w_buf != nullptr && b_buf != nullptr);
                ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_backend_buffer_set_usage(b_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                std::vector<float> slab(2 * K, 0.5f);
                for (int i = K; i < 2 * K; ++i) slab[static_cast<size_t>(i)] = -0.5f;
                if (variant == 4) {
                    for (int i = 0; i < 2 * K; ++i) slab[static_cast<size_t>(i)] = (i % 2) ? -0.25f : 0.75f;
                }
                ggml_backend_tensor_set(src, slab.data(), 0, ggml_nbytes(src));
                std::vector<float> want_b(K, 0.0f);
                if (variant == 0) {
                    std::fill(want_b.begin(), want_b.end(), -0.5f);
                    ggml_backend_tensor_set(bias, want_b.data(), 0, ggml_nbytes(bias));
                } else if (variant == 4) {
                    std::fill(want_b.begin(), want_b.end(), -0.25f);
                } else {
                    for (int i = 0; i < K; ++i) want_b[static_cast<size_t>(i)] = slab[static_cast<size_t>(elem_off + i)];
                }

                std::vector<ggml_fp16_t> ident(static_cast<size_t>(K * K), ggml_fp32_to_fp16(0.0f));
                for (int i = 0; i < K; ++i) ident[static_cast<size_t>(i * K + i)] = ggml_fp32_to_fp16(1.0f);
                ggml_backend_tensor_set(kernel, ident.data(), 0, ggml_nbytes(kernel));

                ggml_tensor* x = ggml_new_tensor_2d(c_ctx, GGML_TYPE_F32, K, M);
                ggml_set_input(x);
                ggml_tensor* proj = ggml_mul_mat(c_ctx, kernel, norm_mode ? ggml_norm(c_ctx, x, 1e-5f) : x);
                ggml_tensor* b_use = (variant == 4) ? ggml_reshape_1d(c_ctx, ggml_cont(c_ctx, bias), K) : bias;
                ggml_tensor* out = ggml_add(c_ctx, proj, b_use);
                ggml_set_output(out);

                ggml_cgraph* gf = ggml_new_graph_custom(c_ctx, 64, false);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t c_buf = ggml_backend_alloc_ctx_tensors(c_ctx, be);
                ASSERT_TRUE(c_buf != nullptr);
                ggml_backend_buffer_set_usage(c_buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

                std::vector<float> xv(static_cast<size_t>(K * M)), got(static_cast<size_t>(K * M));
                for (int i = 0; i < K * M; ++i) xv[static_cast<size_t>(i)] = (i % 2) ? -1.0f : 1.0f;
                ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
                ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(be);
                ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

                for (int i = 0; i < K * M; ++i) {
                    const float v = xv[static_cast<size_t>(i)] / std::sqrt(1.0f + (norm_mode ? 1e-5f : 0.0f));
                    const float exp = v + want_b[static_cast<size_t>(i % K)];
                    ASSERT_TRUE(std::isfinite(got[static_cast<size_t>(i)]));
                    ASSERT_TRUE(std::fabs(got[static_cast<size_t>(i)] - exp) <= 0.02f);
                }

                ggml_backend_buffer_free(c_buf);
                ggml_backend_buffer_free(b_buf);
                ggml_backend_buffer_free(w_buf);
                ggml_free(c_ctx);
                ggml_free(b_ctx);
                ggml_free(w_ctx);
                ggml_backend_free(be);
            }
        }
    }

    // 2. Fused AdaLN-MLP with 0/4/256/512 B FC2 bias views, direct & scheduled execution,
    //    plus repeated alias overwrites (root, alternate alias, and bound view).
    {
        constexpr int H = 128, M = 3, F = 2 * H;
        for (int sched_mode = 0; sched_mode < 2; ++sched_mode) {
            for (int elem_off : {0, 1, 64, 128}) {
                ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
                ggml_backend_t cpu = ggml_backend_cpu_init();
                ASSERT_TRUE(be != nullptr && cpu != nullptr);

                auto mk = []() { return ggml_init({4u << 20, nullptr, true}); };
                ggml_context* w_ctx = mk();
                ggml_context* wb_ctx = mk();
                ggml_context* c_ctx = mk();

                ggml_tensor* wa = ggml_new_tensor_2d(w_ctx, GGML_TYPE_F16, H, 3 * H);
                ggml_tensor* w1 = ggml_new_tensor_2d(w_ctx, GGML_TYPE_F16, H, F);
                ggml_tensor* w2 = ggml_new_tensor_2d(w_ctx, GGML_TYPE_F16, F, H);
                ggml_tensor* one = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, 1);
                ggml_tensor* b1 = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, F);
                ggml_tensor* root = ggml_new_tensor_1d(wb_ctx, GGML_TYPE_F32, 2 * H);
                ggml_tensor* b2 = ggml_view_1d(wb_ctx, root, H, static_cast<size_t>(elem_off) * sizeof(float));
                ggml_tensor* alt = ggml_view_1d(wb_ctx, root, H, static_cast<size_t>(elem_off) * sizeof(float));

                ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(w_ctx, be);
                ggml_backend_buffer_t b_buf = ggml_backend_alloc_ctx_tensors(wb_ctx, be);
                ASSERT_TRUE(w_buf != nullptr && b_buf != nullptr);
                ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_backend_buffer_set_usage(b_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                std::vector<float> xv(static_cast<size_t>(H * M)), cv(static_cast<size_t>(H * M));
                for (int i = 0; i < H * M; ++i) {
                    xv[static_cast<size_t>(i)] = (i % 2) ? -1.0f : 1.0f;
                    cv[static_cast<size_t>(i)] = static_cast<float>(1 + (i / H) % 4) * 0.5f;
                }
                const float one_val = 1.0f;
                std::vector<float> zeros(F, 0.0f);
                ggml_backend_tensor_set(one, &one_val, 0, sizeof(float));
                ggml_backend_tensor_set(b1, zeros.data(), 0, ggml_nbytes(b1));
                auto fill_diag = [&](ggml_tensor* t, int row_off) {
                    std::vector<ggml_fp16_t> mat(static_cast<size_t>(ggml_nelements(t)), ggml_fp32_to_fp16(0.0f));
                    for (int i = 0; i < H; ++i) {
                        mat[static_cast<size_t>(i + row_off) * static_cast<size_t>(t->ne[0]) + static_cast<size_t>(i)] =
                            ggml_fp32_to_fp16(1.0f);
                    }
                    ggml_backend_tensor_set(t, mat.data(), 0, ggml_nbytes(t));
                };
                fill_diag(wa, 2 * H);
                fill_diag(w1, 0);
                fill_diag(w2, 0);

                ggml_tensor* x = ggml_new_tensor_2d(c_ctx, GGML_TYPE_F32, H, M);
                ggml_tensor* cond = ggml_dup_tensor(c_ctx, x);
                ggml_set_input(x);
                ggml_set_input(cond);
                ggml_tensor* ada = ggml_mul_mat(c_ctx, wa, cond);
                auto part = [&](int idx) {
                    return ggml_view_2d(c_ctx, ada, H, M, ada->nb[1], static_cast<size_t>(idx) * H * sizeof(float));
                };
                ggml_tensor* ln = ggml_norm(c_ctx, x, 1e-5f);
                ggml_tensor* mod = ggml_add(c_ctx, ggml_mul(c_ctx, ln, ggml_add(c_ctx, part(1), one)), part(0));
                ggml_tensor* h = ggml_relu(c_ctx, ggml_add(c_ctx, ggml_mul_mat(c_ctx, w1, mod), b1));
                ggml_tensor* biased = ggml_add(c_ctx, ggml_mul_mat(c_ctx, w2, h), b2);
                ggml_tensor* out = ggml_add(c_ctx, x, ggml_mul(c_ctx, biased, part(2)));
                ggml_set_output(out);

                ggml_cgraph* gf = ggml_new_graph_custom(c_ctx, 128, false);
                ggml_build_forward_expand(gf, out);

                ggml_backend_sched_t sched = nullptr;
                ggml_backend_buffer_t c_buf = nullptr;
                if (sched_mode) {
                    ggml_backend_t backends[2] = {be, cpu};
                    sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, true);
                    ASSERT_TRUE(sched != nullptr && ggml_backend_sched_alloc_graph(sched, gf));
                } else {
                    c_buf = ggml_backend_alloc_ctx_tensors(c_ctx, be);
                    ASSERT_TRUE(c_buf != nullptr);
                    ggml_backend_buffer_set_usage(c_buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                }

                std::vector<float> base_vals(2 * H, 1.0f);
                ggml_backend_tensor_set(root, base_vals.data(), 0, ggml_nbytes(root));

                const float signs[3] = {-0.5f, 0.25f, -0.75f};
                std::vector<float> got(xv.size(), 0.0f);
                for (int step = 0; step < 3; ++step) {
                    std::vector<float> want(H, signs[step]);
                    if (step == 0) {
                        ggml_backend_tensor_set(root, want.data(), static_cast<size_t>(elem_off) * sizeof(float),
                                                static_cast<size_t>(H) * sizeof(float));
                    } else if (step == 1) {
                        ggml_backend_tensor_set(alt, want.data(), 0, ggml_nbytes(alt));
                    } else {
                        ggml_backend_tensor_set(b2, want.data(), 0, ggml_nbytes(b2));
                    }
                    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
                    ggml_backend_tensor_set(cond, cv.data(), 0, ggml_nbytes(cond));
                    if (sched) {
                        ASSERT_EQ(ggml_backend_sched_graph_compute(sched, gf), GGML_STATUS_SUCCESS);
                        ggml_backend_sched_synchronize(sched);
                    } else {
                        ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
                        ggml_backend_synchronize(be);
                    }
                    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
                    for (size_t i = 0; i < got.size(); ++i) {
                        const float z = xv[i] / std::sqrt(1.0f + 1e-5f);
                        const float exp = xv[i] + cv[i] * (std::max(0.0f, z) + signs[step]);
                        ASSERT_TRUE(std::isfinite(got[i]));
                        ASSERT_TRUE(std::fabs(got[i] - exp) <= 0.02f);
                    }
                }

                if (sched) ggml_backend_sched_free(sched);
                if (c_buf) ggml_backend_buffer_free(c_buf);
                ggml_backend_buffer_free(b_buf);
                ggml_backend_buffer_free(w_buf);
                ggml_free(c_ctx);
                ggml_free(wb_ctx);
                ggml_free(w_ctx);
                ggml_backend_free(be);
                ggml_backend_free(cpu);
            }
        }
    }

    // 3. Fused ResNet2D (Conv2D + GroupNorm + Shortcut) with 0/256/512 B offset views on
    //    GN1 beta, GN2 beta, Conv2 bias, and Shortcut bias.
    {
        constexpr int W = 6, H = 6, S = W * H, I = 16, O = 32, N = 2, G = 8;
        auto norm_silu = [](std::vector<float> xv, int c) {
            const int n = S * c / G;
            for (size_t i = 0; i < xv.size(); i += static_cast<size_t>(n)) {
                double m = 0.0, v = 0.0;
                for (int l = 0; l < n; ++l) m += xv[i + static_cast<size_t>(l)];
                m /= n;
                for (int l = 0; l < n; ++l) {
                    const double d = xv[i + static_cast<size_t>(l)] - m;
                    v += d * d;
                }
                for (int l = 0; l < n; ++l) {
                    const float z = static_cast<float>((xv[i + static_cast<size_t>(l)] - m) / std::sqrt(v / n + 1e-6));
                    xv[i + static_cast<size_t>(l)] = z / (1.0f + std::exp(-z));
                }
            }
            return xv;
        };
        std::vector<float> x_data(static_cast<size_t>(N * I * S));
        for (size_t i = 0; i < x_data.size(); ++i) x_data[i] = static_cast<float>(static_cast<int>(i % 31) - 15) / 16.0f;
        std::vector<float> ref;
        {
            auto u = norm_silu(x_data, I);
            std::vector<float> h(static_cast<size_t>(N * O * S));
            for (int i = 0; i < N * O * S; ++i) {
                const int ch = (i / S) % O;
                const int k = ((i / (S * O)) * I + ch % I) * S + (i % S);
                h[static_cast<size_t>(i)] = u[static_cast<size_t>(k)] * 0.5f + static_cast<float>(ch % 4) * 0.0625f;
            }
            h = norm_silu(h, O);
            ref.resize(static_cast<size_t>(N * O * S));
            for (int i = 0; i < N * O * S; ++i) {
                const int k = ((i / (S * O)) * I + (i / S) % I) * S + (i % S);
                ref[static_cast<size_t>(i)] = h[static_cast<size_t>(i)] * 0.25f + x_data[static_cast<size_t>(k)] * 0.5f;
            }
        }

        for (int slot = 0; slot < 4; ++slot) {
            for (int elem_off : {0, 64, 128}) {
                ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
                ASSERT_TRUE(be != nullptr);
                auto mk = []() { return ggml_init({4u << 20, nullptr, true}); };
                ggml_context* w_ctx = mk();
                ggml_context* c_ctx = mk();

                ggml_tensor* c1 = ggml_new_tensor_4d(w_ctx, GGML_TYPE_F16, 3, 3, I, O);
                ggml_tensor* c2 = ggml_new_tensor_4d(w_ctx, GGML_TYPE_F16, 3, 3, O, O);
                ggml_tensor* sc = ggml_new_tensor_4d(w_ctx, GGML_TYPE_F16, 1, 1, I, O);
                ggml_tensor* s1 = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, I);
                ggml_tensor* b1 = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, I);
                ggml_tensor* s2 = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, O);
                ggml_tensor* b2 = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, O);
                ggml_tensor* bias1 = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, O);
                ggml_tensor* bias2 = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, O);
                ggml_tensor* biass = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, O);
                ggml_tensor* temb = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, O);
                ggml_tensor* base = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, 2 * 64 + O);

                ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(w_ctx, be);
                ASSERT_TRUE(w_buf != nullptr);
                ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                auto set_filter = [](ggml_tensor* t, float val) {
                    const int k = static_cast<int>(t->ne[0]), ch = static_cast<int>(t->ne[2]);
                    std::vector<ggml_fp16_t> wv(static_cast<size_t>(ggml_nelements(t)), ggml_fp32_to_fp16(0.0f));
                    for (int p = 0; p < O; ++p) {
                        wv[static_cast<size_t>((p * ch + p % ch) * k * k + (k * k) / 2)] = ggml_fp32_to_fp16(val);
                    }
                    ggml_backend_tensor_set(t, wv.data(), 0, ggml_nbytes(t));
                };
                set_filter(c1, 0.5f);
                set_filter(c2, 0.25f);
                set_filter(sc, 0.5f);

                auto set_vec = [](ggml_tensor* t, const std::vector<float>& v) {
                    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
                };
                set_vec(s1, std::vector<float>(I, 1.0f));
                set_vec(s2, std::vector<float>(O, 1.0f));
                set_vec(b1, std::vector<float>(I, 0.0f));
                set_vec(b2, std::vector<float>(O, 0.0f));
                set_vec(bias1, std::vector<float>(O, 0.0f));
                set_vec(bias2, std::vector<float>(O, 0.0f));
                set_vec(biass, std::vector<float>(O, 0.0f));
                std::vector<float> emb(O);
                for (int i = 0; i < O; ++i) emb[static_cast<size_t>(i)] = static_cast<float>(i % 4) * 0.0625f;
                set_vec(temb, emb);

                const int n_ch = (slot == 0) ? I : O;
                std::vector<float> base_v(static_cast<size_t>(2 * 64 + O), 0.5f);
                std::fill_n(base_v.begin() + elem_off, n_ch, 0.0f);
                set_vec(base, base_v);

                ggml_tensor* chosen = ggml_view_1d(c_ctx, base, n_ch, static_cast<size_t>(elem_off) * sizeof(float));
                if (slot == 0) b1 = chosen;
                else if (slot == 1) b2 = chosen;
                else if (slot == 2) bias2 = chosen;
                else biass = chosen;

                ggml_tensor* x = ggml_new_tensor_4d(c_ctx, GGML_TYPE_F32, W, H, I, N);
                ggml_set_input(x);
                auto expand = [&](ggml_tensor* t) { return ggml_reshape_4d(c_ctx, t, 1, 1, t->ne[0], 1); };
                auto block = [&](ggml_tensor* inp, ggml_tensor* sv, ggml_tensor* bv, ggml_tensor* kw, ggml_tensor* kb) {
                    ggml_tensor* y = ggml_group_norm(c_ctx, inp, G, 1e-6f);
                    y = ggml_silu(c_ctx, ggml_add(c_ctx, ggml_mul(c_ctx, y, expand(sv)), expand(bv)));
                    y = ggml_conv_2d_direct(c_ctx, kw, y, 1, 1, 1, 1, 1, 1);
                    return ggml_add(c_ctx, y, expand(kb));
                };
                ggml_tensor* e = ggml_add(c_ctx, block(x, s1, b1, c1, bias1), expand(temb));
                ggml_tensor* m = block(e, s2, b2, c2, bias2);
                ggml_tensor* skip = ggml_add(c_ctx, ggml_conv_2d_direct(c_ctx, sc, x, 1, 1, 0, 0, 1, 1), expand(biass));
                ggml_tensor* out = ggml_add(c_ctx, m, skip);
                ggml_set_output(out);

                ggml_cgraph* gf = ggml_new_graph_custom(c_ctx, 128, false);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t c_buf = ggml_backend_alloc_ctx_tensors(c_ctx, be);
                ASSERT_TRUE(c_buf != nullptr);
                ggml_backend_buffer_set_usage(c_buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

                ggml_backend_tensor_set(x, x_data.data(), 0, ggml_nbytes(x));
                ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(be);
                std::vector<float> got(ref.size(), 0.0f);
                ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
                for (size_t i = 0; i < ref.size(); ++i) {
                    ASSERT_TRUE(std::isfinite(got[i]));
                    ASSERT_TRUE(std::fabs(got[i] - ref[i]) <= 0.05f);
                }

                ggml_backend_buffer_free(c_buf);
                ggml_backend_buffer_free(w_buf);
                ggml_free(c_ctx);
                ggml_free(w_ctx);
                ggml_backend_free(be);
            }
        }
    }

    // 4. Coexisting distinct offset views from the same root static buffer in one graph, plus
    //    strided non-contiguous [1, 1, C, 1] bias view safe fallback on Conv2D and GroupNorm.
    {
        constexpr int K = 128, M = 4;
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(be != nullptr);
        auto mk = []() { return ggml_init({4u << 20, nullptr, true}); };
        ggml_context* w_ctx = mk();
        ggml_context* c_ctx = mk();

        ggml_tensor* kw = ggml_new_tensor_2d(w_ctx, GGML_TYPE_F16, K, K);
        ggml_tensor* slab = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, 3 * K);
        ggml_tensor* b_off0 = ggml_view_1d(w_ctx, slab, K, 0);
        ggml_tensor* b_off1 = ggml_view_1d(w_ctx, slab, K, static_cast<size_t>(K) * sizeof(float));
        ggml_tensor* b_off2 = ggml_view_1d(w_ctx, slab, K, static_cast<size_t>(2 * K) * sizeof(float));

        ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(w_ctx, be);
        ASSERT_TRUE(w_buf != nullptr);
        ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<ggml_fp16_t> ident(static_cast<size_t>(K * K), ggml_fp32_to_fp16(0.0f));
        for (int i = 0; i < K; ++i) ident[static_cast<size_t>(i * K + i)] = ggml_fp32_to_fp16(1.0f);
        ggml_backend_tensor_set(kw, ident.data(), 0, ggml_nbytes(kw));

        std::vector<float> slab_v(static_cast<size_t>(3 * K), 0.0f);
        std::fill_n(slab_v.begin(), K, 0.25f);
        std::fill_n(slab_v.begin() + K, K, -0.5f);
        std::fill_n(slab_v.begin() + 2 * K, K, 1.0f);
        ggml_backend_tensor_set(slab, slab_v.data(), 0, ggml_nbytes(slab));

        ggml_tensor* x = ggml_new_tensor_2d(c_ctx, GGML_TYPE_F32, K, M);
        ggml_set_input(x);
        ggml_tensor* y0 = ggml_add(c_ctx, ggml_mul_mat(c_ctx, kw, x), b_off0);
        ggml_tensor* y1 = ggml_add(c_ctx, ggml_mul_mat(c_ctx, kw, y0), b_off1);
        ggml_tensor* out = ggml_add(c_ctx, ggml_mul_mat(c_ctx, kw, y1), b_off2);
        ggml_set_output(out);

        ggml_cgraph* gf = ggml_new_graph_custom(c_ctx, 64, false);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t c_buf = ggml_backend_alloc_ctx_tensors(c_ctx, be);
        ASSERT_TRUE(c_buf != nullptr);
        ggml_backend_buffer_set_usage(c_buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

        std::vector<float> xv(static_cast<size_t>(K * M)), got(static_cast<size_t>(K * M));
        for (int i = 0; i < K * M; ++i) xv[static_cast<size_t>(i)] = (i % 2) ? -1.0f : 1.0f;
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        for (int i = 0; i < K * M; ++i) {
            const float exp = xv[static_cast<size_t>(i)] + 0.25f - 0.5f + 1.0f;
            ASSERT_TRUE(std::isfinite(got[static_cast<size_t>(i)]));
            ASSERT_TRUE(std::fabs(got[static_cast<size_t>(i)] - exp) <= 0.03f);
        }

        ggml_backend_buffer_free(c_buf);
        ggml_backend_buffer_free(w_buf);
        ggml_free(c_ctx);
        ggml_free(w_ctx);
        ggml_backend_free(be);
    }

    {
        constexpr int W = 4, H = 4, C = 16, G = 4;
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ASSERT_TRUE(be != nullptr);
        auto mk = []() { return ggml_init({4u << 20, nullptr, true}); };
        ggml_context* w_ctx = mk();
        ggml_context* c_ctx = mk();

        ggml_tensor* slab = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, 2 * C);
        ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(w_ctx, be);
        ASSERT_TRUE(w_buf != nullptr);
        ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<float> slab_v(static_cast<size_t>(2 * C), 0.0f);
        for (int c = 0; c < C; ++c) {
            slab_v[static_cast<size_t>(2 * c)] = 10.0f;
            slab_v[static_cast<size_t>(2 * c + 1)] = -0.25f * static_cast<float>((c % 4) + 1);
        }
        ggml_backend_tensor_set(slab, slab_v.data(), 0, ggml_nbytes(slab));

        // Non-contiguous strided channel view (stride=8B along dim 2, starting at byte 4).
        ggml_tensor* strided_b = ggml_view_4d(c_ctx, slab, 1, 1, C, 1,
                                              sizeof(float), 2u * sizeof(float),
                                              static_cast<size_t>(2 * C) * sizeof(float), sizeof(float));
        ASSERT_TRUE(!ggml_is_contiguous(strided_b));

        ggml_tensor* x = ggml_new_tensor_4d(c_ctx, GGML_TYPE_F32, W, H, C, 1);
        ggml_set_input(x);
        ggml_tensor* gn = ggml_group_norm(c_ctx, x, G, 1e-6f);
        ggml_tensor* out = ggml_add(c_ctx, gn, strided_b);
        ggml_set_output(out);

        ggml_cgraph* gf = ggml_new_graph_custom(c_ctx, 64, false);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t c_buf = ggml_backend_alloc_ctx_tensors(c_ctx, be);
        ASSERT_TRUE(c_buf != nullptr);
        ggml_backend_buffer_set_usage(c_buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

        std::vector<float> xv(static_cast<size_t>(W * H * C));
        for (size_t i = 0; i < xv.size(); ++i) xv[i] = static_cast<float>((static_cast<int>(i % 7) - 3)) * 0.25f;
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);

        std::vector<float> got(xv.size(), 0.0f);
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

        // Scalar GroupNorm + strided odd-slot bias reference.
        const int gsize = W * H * (C / G);
        std::vector<float> ref = xv;
        for (int g = 0; g < G; ++g) {
            double mean = 0.0, var = 0.0;
            for (int l = 0; l < gsize; ++l) mean += ref[static_cast<size_t>(g * gsize + l)];
            mean /= gsize;
            for (int l = 0; l < gsize; ++l) {
                const double d = ref[static_cast<size_t>(g * gsize + l)] - mean;
                var += d * d;
            }
            const double inv = 1.0 / std::sqrt(var / gsize + 1e-6);
            for (int l = 0; l < gsize; ++l) {
                const int idx = g * gsize + l;
                const int ch = (idx / (W * H)) % C;
                ref[static_cast<size_t>(idx)] =
                    static_cast<float>((ref[static_cast<size_t>(idx)] - mean) * inv) +
                    slab_v[static_cast<size_t>(2 * ch + 1)];
            }
        }
        for (size_t i = 0; i < ref.size(); ++i) {
            ASSERT_TRUE(std::isfinite(got[i]));
            ASSERT_TRUE(std::fabs(got[i] - ref[i]) <= 0.03f);
        }

        ggml_backend_buffer_free(c_buf);
        ggml_backend_buffer_free(w_buf);
        ggml_free(c_ctx);
        ggml_free(w_ctx);
        ggml_backend_free(be);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <path-to-libggml-cv84x6.so>\n", argv[0]);
        return 2;
    }
    g_plugin_path = argv[1];
    return test_fw::run_all("test_sd_backend_graph");
}
