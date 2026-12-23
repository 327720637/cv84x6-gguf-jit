#include "test_framework.hpp"

#include "cv84x6/isa.hpp"
#include "cv84x6/jit_audio_encdec.hpp"
#include "cv84x6/jit_diffusion_2d.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_tdnn.hpp"
#include "cv84x6/types.hpp"
#include "isa_emulator.hpp"
#include "isa_verifier.hpp"
#ifdef CV84X6_HAS_GGML_PLAN
#include "cv84x6/ggml_graph_plan.hpp"
#include "ggml.h"
#endif

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using namespace cv84x6;

namespace {

std::vector<float> rand_vec(size_t n, uint32_t seed, float lo = -1.5f, float hi = 1.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = dist(rng);
    return out;
}

std::vector<uint16_t> to_bf16(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) out[i] = f32_to_bf16(src[i]);
    return out;
}

std::vector<float> from_bf16(const std::vector<uint16_t>& src) {
    std::vector<float> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) out[i] = bf16_to_f32(src[i]);
    return out;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    ASSERT_EQ(a.size(), b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_TRUE(std::isfinite(a[i]));
        ASSERT_TRUE(std::isfinite(b[i]));
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

struct Topo {
    uint32_t num_cores;
    uint32_t core_start;
};

constexpr Topo kTopos[] = {{1, 0}, {2, 0}, {2, 2}, {4, 0}};

} // namespace

TEST_CASE(permute_nchw_to_nwch_g2_g3_multicore) {
    const uint32_t N = 2, C = 17, H = 16, W = 13;
    auto in_f32 = rand_vec(static_cast<size_t>(N) * C * H * W, 101);
    auto in_bf16 = to_bf16(in_f32);
    auto ref = cpu_ref_permute_nchw_to_nwch(from_bf16(in_bf16).data(), N, C, H, W);

    for (const auto& tp : kTopos) {
        MultiCoreCmdBuffer cmd(tp.num_cores, tp.core_start);

        PermuteNchwToNwchConfig cfg;
        cfg.N = N; cfg.C = C; cfg.H = H; cfg.W = W;
        cfg.tag_in = 4; cfg.tag_out = 5;
        cfg.offset_in = 0; cfg.offset_out = 0;
        emit_permute_nchw_to_nwch_4core(cmd, cfg);
        cmd.finalize();

        auto vr = verify_cmd_buffer(cmd);
        ASSERT_TRUE(vr.ok);

        IsaEmulator emu;
        emu.alloc_region(4, in_bf16.size() * 2u, true, true);
        emu.alloc_region(5, ref.size() * 2u, true, true);
        emu.write_region(4, 0, in_bf16.data(), in_bf16.size() * 2u);
        auto er = emu.execute(cmd, true);
        ASSERT_TRUE(er.ok);

        std::vector<uint16_t> got_bf(ref.size());
        emu.read_region(5, 0, got_bf.data(), got_bf.size() * 2u);
        auto got = from_bf16(got_bf);
        for (size_t i = 0; i < ref.size(); ++i) {
            ASSERT_NEAR(got[i], ref[i], 1e-6f);
        }
    }
}

TEST_CASE(channel_affine_act_strided_g2_g3_multicore) {
    const uint32_t T = 37, C = 48, in_stride = 64, out_stride = 48;
    auto raw_in = rand_vec(static_cast<size_t>(T) * C, 202);
    auto scale = rand_vec(C, 203, 0.2f, 2.0f);
    auto shift = rand_vec(C, 204, -0.5f, 0.5f);

    std::vector<uint16_t> in_strided_bf(static_cast<size_t>(T) * in_stride, 0x7FC0u);
    auto in_bf = to_bf16(raw_in);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t c = 0; c < C; ++c) {
            in_strided_bf[static_cast<size_t>(t) * in_stride + c] = in_bf[static_cast<size_t>(t) * C + c];
        }
    }

    for (TdnnActKind act : {TdnnActKind::None, TdnnActKind::Relu, TdnnActKind::Sigmoid, TdnnActKind::Silu}) {
        auto ref = cpu_ref_channel_affine_act(from_bf16(in_bf).data(), T, C, scale.data(), shift.data(), act);
        for (const auto& tp : kTopos) {
            MultiCoreCmdBuffer cmd(tp.num_cores, tp.core_start);

            ChannelAffineActConfig cfg;
            cfg.T = T; cfg.C = C;
            cfg.in_row_stride = in_stride;
            cfg.out_row_stride = out_stride;
            cfg.act = act;
            cfg.tag_in = 4; cfg.tag_out = 5; cfg.tag_params = 9;
            cfg.offset_scale = 0;
            cfg.offset_shift = align_up(C * 4u, 256u);
            emit_channel_affine_act_4core(cmd, cfg);
            cmd.finalize();

            auto vr = verify_cmd_buffer(cmd);
            ASSERT_TRUE(vr.ok);

            IsaEmulator emu;
            emu.alloc_region(4, in_strided_bf.size() * 2u, true, true);
            emu.alloc_region(5, ref.size() * 2u, true, true);
            emu.alloc_region(9, cfg.offset_shift + C * 4u, true, true);
            emu.write_region(4, 0, in_strided_bf.data(), in_strided_bf.size() * 2u);
            emu.write_region(9, cfg.offset_scale, scale.data(), C * 4u);
            emu.write_region(9, cfg.offset_shift, shift.data(), C * 4u);
            auto er = emu.execute(cmd, true);
            ASSERT_TRUE(er.ok);

            std::vector<uint16_t> got_bf(ref.size());
            emu.read_region(5, 0, got_bf.data(), got_bf.size() * 2u);
            auto got = from_bf16(got_bf);
            ASSERT_TRUE(cosine_sim(got, ref) > 0.9999);
        }
    }
}

TEST_CASE(segment_context_pool_and_gated_write_g2_g3_multicore) {
    const uint32_t T = 235, C = 128, seg_len = 100;
    const uint32_t S = div_up(T, seg_len);
    auto x_f32 = rand_vec(static_cast<size_t>(T) * C, 303);
    auto x_bf = to_bf16(x_f32);
    auto ref_ctx = cpu_ref_segment_context_pool(from_bf16(x_bf).data(), T, C, seg_len);

    const uint32_t Cg = 32, dst_stride = 96, dst_col_off = 32;
    auto y_f32 = rand_vec(static_cast<size_t>(T) * Cg, 304);
    auto y_bf = to_bf16(y_f32);
    auto m_f32 = rand_vec(static_cast<size_t>(S) * Cg, 305, 0.05f, 0.95f);
    auto m_bf = to_bf16(m_f32);
    auto ref_gate = cpu_ref_gated_mul_seg_write(from_bf16(y_bf).data(), from_bf16(m_bf).data(), T, Cg, seg_len);

    for (const auto& tp : kTopos) {
        MultiCoreCmdBuffer cmd(tp.num_cores, tp.core_start);

        SegmentContextPoolConfig scfg;
        scfg.T = T; scfg.C = C; scfg.seg_len = seg_len;
        scfg.tag_in = 4; scfg.tag_out = 5;
        emit_segment_context_pool_4core(cmd, scfg);

        GatedMulSegWriteConfig gcfg;
        gcfg.T = T; gcfg.C = Cg; gcfg.seg_len = seg_len;
        gcfg.dst_row_stride = dst_stride;
        gcfg.dst_col_offset = dst_col_off;
        gcfg.tag_y = 6; gcfg.tag_m_seg = 7; gcfg.tag_dst = 8;
        emit_gated_mul_seg_write_4core(cmd, gcfg);
        cmd.finalize();

        auto vr = verify_cmd_buffer(cmd);
        ASSERT_TRUE(vr.ok);

        IsaEmulator emu;
        emu.alloc_region(4, x_bf.size() * 2u, true, true);
        emu.alloc_region(5, ref_ctx.size() * 2u, true, true);
        emu.alloc_region(6, y_bf.size() * 2u, true, true);
        emu.alloc_region(7, m_bf.size() * 2u, true, true);
        emu.alloc_region(8, static_cast<size_t>(T) * dst_stride * 2u, true, true);
        emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
        emu.write_region(6, 0, y_bf.data(), y_bf.size() * 2u);
        emu.write_region(7, 0, m_bf.data(), m_bf.size() * 2u);
        auto er = emu.execute(cmd, true);
        ASSERT_TRUE(er.ok);

        std::vector<uint16_t> got_ctx_bf(ref_ctx.size());
        emu.read_region(5, 0, got_ctx_bf.data(), got_ctx_bf.size() * 2u);
        ASSERT_TRUE(cosine_sim(from_bf16(got_ctx_bf), ref_ctx) > 0.9998);

        std::vector<uint16_t> got_dst_bf(static_cast<size_t>(T) * dst_stride);
        emu.read_region(8, 0, got_dst_bf.data(), got_dst_bf.size() * 2u);
        std::vector<float> got_gate(ref_gate.size());
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t c = 0; c < Cg; ++c) {
                got_gate[static_cast<size_t>(t) * Cg + c] =
                    bf16_to_f32(got_dst_bf[static_cast<size_t>(t) * dst_stride + dst_col_off + c]);
            }
        }
        ASSERT_TRUE(cosine_sim(got_gate, ref_gate) > 0.9998);
    }
}

TEST_CASE(stats_pool_and_constant_channel_zero_var_g2_g3) {
    const uint32_t T = 149, C = 128;
    auto x_f32 = rand_vec(static_cast<size_t>(T) * C, 404, 0.0f, 3.0f);
    for (uint32_t t = 0; t < T; ++t) x_f32[static_cast<size_t>(t) * C] = 1.25f;
    auto x_bf = to_bf16(x_f32);
    auto ref = cpu_ref_stats_pool(from_bf16(x_bf).data(), T, C, true);

    for (const auto& tp : kTopos) {
        MultiCoreCmdBuffer cmd(tp.num_cores, tp.core_start);

        StatsPoolConfig cfg;
        cfg.T = T; cfg.C = C; cfg.unbiased = true;
        cfg.tag_in = 4; cfg.tag_out = 5;
        emit_stats_pool_4core(cmd, cfg);
        cmd.finalize();

        auto vr = verify_cmd_buffer(cmd);
        ASSERT_TRUE(vr.ok);

        IsaEmulator emu;
        emu.alloc_region(4, x_bf.size() * 2u, true, true);
        emu.alloc_region(5, ref.size() * 2u, true, true);
        emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
        auto er = emu.execute(cmd, true);
        ASSERT_TRUE(er.ok);

        std::vector<uint16_t> got_bf(ref.size());
        emu.read_region(5, 0, got_bf.data(), got_bf.size() * 2u);
        auto got = from_bf16(got_bf);
        ASSERT_TRUE(std::isfinite(got[C]));
        ASSERT_NEAR(got[0], 1.25f, 1e-2f);
        ASSERT_NEAR(got[C], 0.0f, 1e-3f);
        ASSERT_TRUE(cosine_sim(got, ref) > 0.9998);
    }
}

TEST_CASE(matmul_relu_sigmoid_and_conv2d_gelu_erf_relu_g2_g3) {
    const uint32_t M = 19, K = 64, N = 64;
    auto x_f32 = rand_vec(M * K, 501);
    auto w_f32 = rand_vec(N * K, 502, -0.3f, 0.3f);
    auto b_f32 = rand_vec(N, 503, -0.2f, 0.2f);
    auto x_bf = to_bf16(x_f32);
    auto w_bf = to_bf16(w_f32);
    auto xf = from_bf16(x_bf), wf = from_bf16(w_bf);

    for (MatMulPostAct act : {MatMulPostAct::Relu, MatMulPostAct::Sigmoid}) {
        std::vector<float> ref(M * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                double acc = b_f32[n];
                for (uint32_t k = 0; k < K; ++k) acc += xf[m * K + k] * wf[n * K + k];
                float v = static_cast<float>(acc);
                v = (act == MatMulPostAct::Relu) ? std::max(0.0f, v) : (1.0f / (1.0f + std::exp(-v)));
                ref[m * N + n] = v;
            }
        }
        MultiCoreCmdBuffer cmd(4, 0);
        Bf16MatMulConfig mm;
        mm.M = M; mm.K = K; mm.N = N;
        mm.tag_input = 4; mm.tag_weight = 5; mm.tag_bias = 6; mm.tag_output = 7;
        mm.has_bias = true;
        mm.post_act = act;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, x_bf.size() * 2u, true, true);
        emu.alloc_region(5, w_bf.size() * 2u, true, true);
        emu.alloc_region(6, b_f32.size() * 4u, true, true);
        emu.alloc_region(7, ref.size() * 2u, true, true);
        emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
        emu.write_region(5, 0, w_bf.data(), w_bf.size() * 2u);
        emu.write_region(6, 0, b_f32.data(), b_f32.size() * 4u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);
        std::vector<uint16_t> got_bf(ref.size());
        emu.read_region(7, 0, got_bf.data(), got_bf.size() * 2u);
        ASSERT_TRUE(cosine_sim(from_bf16(got_bf), ref) > 0.9995);
    }

    const uint32_t N2 = 1, IC = 16, OC = 32, IH = 12, IW = 14;
    auto cx_f32 = rand_vec(N2 * IC * IH * IW, 601);
    auto cw_f32 = rand_vec(OC * IC * 3 * 3, 602, -0.2f, 0.2f);
    auto cb_f32 = rand_vec(OC, 603, -0.1f, 0.1f);
    auto cx_bf = to_bf16(cx_f32);
    Conv2dConfig cfg;
    cfg.N = N2; cfg.IC = IC; cfg.OC = OC; cfg.IH = IH; cfg.IW = IW;
    cfg.KH = 3; cfg.KW = 3; cfg.stride_h = 2; cfg.stride_w = 1;
    cfg.pad_top = cfg.pad_bottom = cfg.pad_left = cfg.pad_right = 1;
    cfg.has_bias = true;
    cfg.post_act = DiffusionActKind::GeluErf;
    cfg.tag_in = 4; cfg.tag_out = 5; cfg.tag_scratch = 6; cfg.tag_weight = 7; cfg.tag_bias = 8;
    auto sp = plan_conv2d_scratch(cfg);
    cfg.offset_nhwc_in = 0;
    cfg.offset_im2col = sp.nhwc_in_bytes;
    cfg.offset_nhwc_out = sp.nhwc_in_bytes + sp.im2col_bytes;

    std::vector<uint16_t> w_pack;
    repack_conv2d_weight_f32_to_bf16(cw_f32.data(), 3, 3, IC, OC, sp.k_pad, sp.oc_pad, w_pack);

    MultiCoreCmdBuffer cmd(4, 0);
    emit_conv2d_4core(cmd, cfg);
    cmd.finalize();
    ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

    IsaEmulator emu;
    emu.alloc_region(4, cx_bf.size() * 2u, true, true);
    emu.alloc_region(5, static_cast<size_t>(N2) * OC * sp.OH * sp.OW * 2u, true, true);
    emu.alloc_region(6, static_cast<size_t>(sp.total_scratch_bytes + 4096u), true, true);
    emu.alloc_region(7, w_pack.size() * 2u, true, true);
    emu.alloc_region(8, cb_f32.size() * 4u, true, true);
    emu.write_region(4, 0, cx_bf.data(), cx_bf.size() * 2u);
    emu.write_region(7, 0, w_pack.data(), w_pack.size() * 2u);
    emu.write_region(8, 0, cb_f32.data(), cb_f32.size() * 4u);
    ASSERT_TRUE(emu.execute(cmd, true).ok);
    std::vector<uint16_t> got_bf(static_cast<size_t>(N2) * OC * sp.OH * sp.OW);
    emu.read_region(5, 0, got_bf.data(), got_bf.size() * 2u);
    auto got = from_bf16(got_bf);
    for (float v : got) ASSERT_TRUE(std::isfinite(v));
}

TEST_CASE(context_gated_tdnn_layer_end_to_end_g2_g3_multicore) {
    // Full fused context-gated TDNN layer + StatsPool on 1/2/4 cores:
    //   nl1_bn+ReLU -> linear1+nl2_bn+ReLU -> dilated local_conv1d(dil=2) * sigmoid(ctx2(relu(ctx1(gmean+seg))))
    //   -> strided write into dense_buf -> StatsPool (unbiased) -> Dense linear
    const uint32_t T = 23;
    const uint32_t C_in = 32;
    const uint32_t C_bn = 32;
    const uint32_t C_ctx = 16;
    const uint32_t C_growth = 16;
    const uint32_t C_total = C_in + C_growth;
    const uint32_t seg_len = 10;
    const uint32_t S = (T + seg_len - 1u) / seg_len;
    const uint32_t local_k = 3;
    const uint32_t local_dil = 2;
    const uint32_t local_pad = (local_k - 1u) / 2u * local_dil;

    const auto x_init = rand_vec(static_cast<size_t>(T) * C_in, 701, -1.2f, 1.2f);
    const auto nl1_a = rand_vec(C_in, 702, 0.5f, 1.5f);
    const auto nl1_b = rand_vec(C_in, 703, -0.3f, 0.3f);
    const auto lin1_w = rand_vec(static_cast<size_t>(C_bn) * C_in, 704, -0.3f, 0.3f);
    const auto lin1_b = rand_vec(C_bn, 705, -0.2f, 0.2f);
    const auto local_w = rand_vec(static_cast<size_t>(C_growth) * C_bn * local_k, 706, -0.3f, 0.3f);
    const auto ctx1_w = rand_vec(static_cast<size_t>(C_ctx) * C_bn, 707, -0.3f, 0.3f);
    const auto ctx1_b = rand_vec(C_ctx, 708, -0.2f, 0.2f);
    const auto ctx2_w = rand_vec(static_cast<size_t>(C_growth) * C_ctx, 709, -0.3f, 0.3f);
    const auto ctx2_b = rand_vec(C_growth, 710, -0.2f, 0.2f);

    std::vector<float> seg_inv(S);
    for (uint32_t s = 0; s < S; ++s) {
        const uint32_t len = std::min(seg_len, T - s * seg_len);
        seg_inv[s] = 1.0f / static_cast<float>(len);
    }

    // Pure FP32 reference
    std::vector<float> dense_ref(static_cast<size_t>(T) * C_total, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t c = 0; c < C_in; ++c) dense_ref[t * C_total + c] = x_init[t * C_in + c];
    }
    const auto x_act_ref = cpu_ref_channel_affine_act(x_init.data(), T, C_in, nl1_a.data(), nl1_b.data(), TdnnActKind::Relu);
    std::vector<float> h_ref(static_cast<size_t>(T) * C_bn, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t oc = 0; oc < C_bn; ++oc) {
            float acc = lin1_b[oc];
            for (uint32_t ic = 0; ic < C_in; ++ic) acc += x_act_ref[t * C_in + ic] * lin1_w[oc * C_in + ic];
            h_ref[t * C_bn + oc] = acc > 0.0f ? acc : 0.0f;
        }
    }
    // Reference dilated Conv1D: w layout [K, C_bn, C_growth] -> w[(oc*C_bn + ic)*K + k]
    std::vector<float> y_ref(static_cast<size_t>(T) * C_growth, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t oc = 0; oc < C_growth; ++oc) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < local_k; ++k) {
                const int64_t ti = static_cast<int64_t>(t) - static_cast<int64_t>(local_pad) +
                                   static_cast<int64_t>(k) * local_dil;
                if (ti < 0 || ti >= static_cast<int64_t>(T)) continue;
                for (uint32_t ic = 0; ic < C_bn; ++ic) {
                    acc += h_ref[static_cast<size_t>(ti) * C_bn + ic] *
                           local_w[(static_cast<size_t>(oc) * C_bn + ic) * local_k + k];
                }
            }
            y_ref[t * C_growth + oc] = acc;
        }
    }
    const auto ctx_seg_ref = cpu_ref_segment_context_pool(h_ref.data(), T, C_bn, seg_len);
    std::vector<float> ctx_mid_ref(static_cast<size_t>(S) * C_ctx, 0.0f);
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t oc = 0; oc < C_ctx; ++oc) {
            float acc = ctx1_b[oc];
            for (uint32_t ic = 0; ic < C_bn; ++ic) acc += ctx_seg_ref[s * C_bn + ic] * ctx1_w[oc * C_bn + ic];
            ctx_mid_ref[s * C_ctx + oc] = acc > 0.0f ? acc : 0.0f;
        }
    }
    std::vector<float> gate_ref(static_cast<size_t>(S) * C_growth, 0.0f);
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t oc = 0; oc < C_growth; ++oc) {
            float acc = ctx2_b[oc];
            for (uint32_t ic = 0; ic < C_ctx; ++ic) acc += ctx_mid_ref[s * C_ctx + ic] * ctx2_w[oc * C_ctx + ic];
            gate_ref[s * C_growth + oc] = 1.0f / (1.0f + std::exp(-acc));
        }
    }
    const auto ym_ref = cpu_ref_gated_mul_seg_write(y_ref.data(), gate_ref.data(), T, C_growth, seg_len);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t c = 0; c < C_growth; ++c) dense_ref[t * C_total + C_in + c] = ym_ref[t * C_growth + c];
    }
    const auto stats_ref = cpu_ref_stats_pool(dense_ref.data(), T, C_total, true);

    const auto local_w_pack = pack_conv1d_weight_f32_to_bf16(
        local_w.data(), local_k, C_bn, C_growth, C_bn, C_growth);

    uint32_t lo = 0, pr = 0, lpad = 0;
    plan_conv1d_input_padding(T, local_k, 1u, local_pad, local_dil, lo, pr, lpad);
    ASSERT_EQ(lo, T);

    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer cmd(nc, 0);
        cmd.emit_all_cores_barrier(0x18);

        const uint64_t off_dense = 0ULL;
        const uint64_t off_xact = 16384ULL;
        const uint64_t off_hpad = 32768ULL;
        const uint64_t off_hdata = off_hpad + static_cast<uint64_t>(local_pad) * C_bn * 2ULL;
        const uint64_t off_y = 65536ULL;
        const uint64_t off_ctx_seg = 81920ULL;
        const uint64_t off_ctx_mid = 98304ULL;
        const uint64_t off_gate = 114688ULL;
        const uint64_t off_stats = 131072ULL;

        const uint64_t off_nl1_a = 0ULL;
        const uint64_t off_nl1_b = 4096ULL;
        const uint64_t off_lin1_w = 8192ULL;
        const uint64_t off_lin1_b = 16384ULL;
        const uint64_t off_loc_w = 20480ULL;
        const uint64_t off_ctx1_w = 32768ULL;
        const uint64_t off_ctx1_b = 40960ULL;
        const uint64_t off_ctx2_w = 45056ULL;
        const uint64_t off_ctx2_b = 53248ULL;

        ChannelAffineActConfig ca;
        ca.T = T; ca.C = C_in; ca.in_row_stride = C_total; ca.out_row_stride = C_in;
        ca.act = TdnnActKind::Relu;
        ca.tag_in = 4; ca.offset_in = off_dense; ca.tag_out = 4; ca.offset_out = off_xact;
        ca.tag_params = 9; ca.offset_scale = off_nl1_a; ca.offset_shift = off_nl1_b;
        emit_channel_affine_act_4core(cmd, ca);

        Bf16MatMulConfig m1;
        m1.M = T; m1.K = C_in; m1.N = C_bn;
        m1.tag_input = 4; m1.offset_input = off_xact;
        m1.tag_output = 4; m1.offset_output = off_hdata;
        m1.tag_weight = 9; m1.offset_weight = off_lin1_w;
        m1.has_bias = true; m1.tag_bias = 9; m1.offset_bias = off_lin1_b;
        m1.post_act = MatMulPostAct::Relu; m1.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, m1);
        cmd.emit_all_cores_barrier(0x18);

        Conv1dConfig cc;
        cc.L_in = T; cc.C_in = C_bn; cc.C_out = C_growth;
        cc.kernel_size = local_k; cc.stride = 1; cc.padding = local_pad; cc.dilation = local_dil;
        cc.tag_input = 4; cc.offset_input = off_hpad;
        cc.tag_output = 4; cc.offset_output = off_y;
        cc.tag_weight = 9; cc.offset_weight = off_loc_w;
        cc.has_bias = false; cc.post_act = MatMulPostAct::None;
        cc.auto_zero_pad_rows = true; cc.emit_barriers = false;
        emit_conv1d_4core(cmd, cc);
        cmd.emit_all_cores_barrier(0x18);

        SegmentContextPoolConfig scp;
        scp.T = T; scp.C = C_bn; scp.seg_len = seg_len;
        scp.tag_in = 4; scp.offset_in = off_hdata;
        scp.tag_out = 4; scp.offset_out = off_ctx_seg;
        emit_segment_context_pool_4core(cmd, scp);

        Bf16MatMulConfig mc1;
        mc1.M = S; mc1.K = C_bn; mc1.N = C_ctx;
        mc1.tag_input = 4; mc1.offset_input = off_ctx_seg;
        mc1.tag_output = 4; mc1.offset_output = off_ctx_mid;
        mc1.tag_weight = 9; mc1.offset_weight = off_ctx1_w;
        mc1.has_bias = true; mc1.tag_bias = 9; mc1.offset_bias = off_ctx1_b;
        mc1.post_act = MatMulPostAct::Relu; mc1.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mc1);
        cmd.emit_all_cores_barrier(0x18);

        Bf16MatMulConfig mc2;
        mc2.M = S; mc2.K = C_ctx; mc2.N = C_growth;
        mc2.tag_input = 4; mc2.offset_input = off_ctx_mid;
        mc2.tag_output = 4; mc2.offset_output = off_gate;
        mc2.tag_weight = 9; mc2.offset_weight = off_ctx2_w;
        mc2.has_bias = true; mc2.tag_bias = 9; mc2.offset_bias = off_ctx2_b;
        mc2.post_act = MatMulPostAct::Sigmoid; mc2.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mc2);
        cmd.emit_all_cores_barrier(0x18);

        GatedMulSegWriteConfig gm;
        gm.T = T; gm.C = C_growth; gm.seg_len = seg_len;
        gm.dst_row_stride = C_total; gm.dst_col_offset = C_in;
        gm.tag_y = 4; gm.offset_y = off_y;
        gm.tag_m_seg = 4; gm.offset_m_seg = off_gate;
        gm.tag_dst = 4; gm.offset_dst = off_dense;
        emit_gated_mul_seg_write_4core(cmd, gm);

        StatsPoolConfig stp;
        stp.T = T; stp.C = C_total; stp.unbiased = true;
        stp.tag_in = 4; stp.offset_in = off_dense;
        stp.tag_out = 4; stp.offset_out = off_stats;
        emit_stats_pool_4core(cmd, stp);

        cmd.finalize();
        auto vr = verify_cmd_buffer(cmd);
        ASSERT_TRUE(vr.ok);

        IsaEmulator emu;
        emu.alloc_region(4, 262144);
        emu.alloc_region(9, 131072);
        emu.alloc_region(10, 4096);
        // Poison entire act region with NaN before writing only dense_buf[:, 0..C_in)
        std::vector<uint16_t> poison(262144 / 2, 0x7FC0u);
        emu.write_region(4, 0, poison.data(), poison.size() * 2);

        std::vector<uint16_t> dense_in_bf(static_cast<size_t>(T) * C_total, 0x7FC0u);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t c = 0; c < C_in; ++c) {
                dense_in_bf[t * C_total + c] = f32_to_bf16(x_init[t * C_in + c]);
            }
        }
        emu.write_region(4, off_dense, dense_in_bf.data(), dense_in_bf.size() * 2);
        emu.write_region(9, off_nl1_a, nl1_a.data(), nl1_a.size() * 4);
        emu.write_region(9, off_nl1_b, nl1_b.data(), nl1_b.size() * 4);
        const auto lin1_w_bf = to_bf16(lin1_w);
        const auto ctx1_w_bf = to_bf16(ctx1_w);
        const auto ctx2_w_bf = to_bf16(ctx2_w);
        emu.write_region(9, off_lin1_w, lin1_w_bf.data(), lin1_w_bf.size() * 2);
        emu.write_region(9, off_lin1_b, lin1_b.data(), lin1_b.size() * 4);
        emu.write_region(9, off_loc_w, local_w_pack.data(), local_w_pack.size() * 2);
        emu.write_region(9, off_ctx1_w, ctx1_w_bf.data(), ctx1_w_bf.size() * 2);
        emu.write_region(9, off_ctx1_b, ctx1_b.data(), ctx1_b.size() * 4);
        emu.write_region(9, off_ctx2_w, ctx2_w_bf.data(), ctx2_w_bf.size() * 2);
        emu.write_region(9, off_ctx2_b, ctx2_b.data(), ctx2_b.size() * 4);
        emu.write_region(10, 0, seg_inv.data(), seg_inv.size() * 4);

        ASSERT_TRUE(emu.execute(cmd).ok);
        std::vector<uint16_t> got_stats(C_total * 2);
        emu.read_region(4, off_stats, got_stats.data(), got_stats.size() * 2);
        const auto got_f = from_bf16(got_stats);
        for (float v : got_f) ASSERT_TRUE(std::isfinite(v));
        ASSERT_TRUE(cosine_sim(stats_ref, got_f) > 0.999);
    }
}

#ifdef CV84X6_HAS_GGML_PLAN
namespace {

struct GgmlCtxGuard {
    ggml_context* ctx = nullptr;
    explicit GgmlCtxGuard(size_t mb = 64) {
        ggml_init_params p{mb * 1024u * 1024u, nullptr, true};
        ctx = ggml_init(p);
    }
    ~GgmlCtxGuard() {
        if (ctx) ggml_free(ctx);
    }
};

ggml_tensor* make_bn(ggml_context* ctx, ggml_tensor* x, bool is_2d, bool affine) {
    const int64_t C = is_2d ? x->ne[2] : x->ne[0];
    auto* mean = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
    auto* var = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
    if (is_2d) {
        mean = ggml_reshape_4d(ctx, mean, 1, 1, C, 1);
        var = ggml_reshape_4d(ctx, var, 1, 1, C, 1);
    }
    auto* sd = ggml_sqrt(ctx, ggml_scale_bias(ctx, var, 1.0f, 1e-5f));
    if (!affine) return ggml_div(ctx, ggml_sub(ctx, x, mean), sd);
    auto* w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
    auto* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
    if (is_2d) {
        w = ggml_reshape_4d(ctx, w, 1, 1, C, 1);
        b = ggml_reshape_4d(ctx, b, 1, 1, C, 1);
    }
    auto* a = ggml_div(ctx, w, sd);
    auto* sh = ggml_sub(ctx, b, ggml_mul(ctx, mean, a));
    return ggml_add(ctx, ggml_mul(ctx, x, a), sh);
}

ggml_tensor* make_ch_conv1d(ggml_context* ctx, ggml_tensor* w, ggml_tensor* b,
                            ggml_tensor* x, int stride, int pad_l, int pad_r, int dil) {
    auto* xt = ggml_cont(ctx, ggml_transpose(ctx, x));
    if (pad_l > 0 || pad_r > 0) {
        if (dil == 1 && stride > 1) {
            xt = ggml_pad_ext(ctx, xt, pad_l, pad_r, 0, 0, 0, 0, 0, 0);
            auto* y = ggml_conv_1d(ctx, w, xt, stride, 0, 1);
            y = ggml_cont(ctx, ggml_transpose(ctx, y));
            return b ? ggml_add(ctx, y, b) : y;
        }
    }
    auto* y = ggml_conv_1d(ctx, w, xt, stride, pad_l, dil);
    y = ggml_cont(ctx, ggml_transpose(ctx, y));
    return b ? ggml_add(ctx, y, b) : y;
}

} // namespace

TEST_CASE(match_chunked_conv2d_audio_encoder_positive_and_negative) {
    // Positive: anonymous tensor names, 2 Conv2D+GELU_ERF stages -> permute(2,0,1,3) -> proj ->
    // repeated chunk pos_embd -> slice -> 2L bidirectional FA Transformer -> post_ln -> 2L MLP head.
    auto build_graph = [](ggml_context* ctx, bool bad_permute, bool add_rope) -> ggml_cgraph* {
        const int64_t n_frames = 150, n_mel = 32, chunk_sz = 100, n_chunks = 2;
        const int64_t H = 64, n_head = 4, hd = 16, n_ff = 128, out_dim = 96;
        auto* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_frames, n_mel);
        ggml_tensor* x = ggml_pad(ctx, inp, n_chunks * chunk_sz - n_frames, 0, 0, 0);
        const int64_t nf = x->ne[0];
        x = ggml_view_4d(ctx, x, chunk_sz, n_mel, 1, n_chunks,
                         nf * sizeof(float), chunk_sz * sizeof(float), chunk_sz * sizeof(float), 0);
        x = ggml_cont(ctx, x);

        auto* c1w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 1, 16);
        auto* c1b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        x = ggml_gelu_erf(ctx, ggml_add(ctx, ggml_conv_2d(ctx, c1w, x, 2, 2, 1, 1, 1, 1),
                                        ggml_reshape_4d(ctx, c1b, 1, 1, 16, 1)));
        auto* c2w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 16, 16);
        auto* c2b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        x = ggml_gelu_erf(ctx, ggml_add(ctx, ggml_conv_2d(ctx, c2w, x, 2, 2, 1, 1, 1, 1),
                                        ggml_reshape_4d(ctx, c2b, 1, 1, 16, 1)));
        const int64_t tok_per_chunk = x->ne[0];
        if (bad_permute) {
            x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 1, 0, 3));
        } else {
            x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        }
        x = ggml_reshape_2d(ctx, x, x->ne[0] * x->ne[1], x->ne[2] * x->ne[3]);
        auto* pw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, x->ne[0], H);
        x = ggml_mul_mat(ctx, pw, x);

        auto* pe = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 100);
        auto* pe_slice = ggml_view_2d(ctx, pe, H, tok_per_chunk, pe->nb[1], 0);
        auto* tgt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, x->ne[1]);
        x = ggml_add(ctx, x, ggml_repeat(ctx, pe_slice, tgt));

        const int64_t n_out = tok_per_chunk + 10;
        x = ggml_view_2d(ctx, x, H, n_out, x->nb[1], 0);
        x = ggml_reshape_2d(ctx, x, H, n_out);

        auto* pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_out);
        for (int il = 0; il < 2; ++il) {
            auto* ln1w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ln1b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* h = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), ln1w), ln1b);
            auto* qw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* kw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* vw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* ow = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* q = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, qw, h), hd, n_head, n_out, 1);
            auto* k = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, kw, h), hd, n_head, n_out, 1);
            auto* v = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, vw, h), hd, n_head, n_out, 1);
            if (add_rope) {
                q = ggml_rope(ctx, q, pos_ids, hd, 0);
                k = ggml_rope(ctx, k, pos_ids, hd, 0);
            }
            auto* fa = ggml_flash_attn_ext(
                ctx, ggml_permute(ctx, q, 0, 2, 1, 3),
                ggml_permute(ctx, ggml_cast(ctx, k, GGML_TYPE_F16), 0, 2, 1, 3),
                ggml_permute(ctx, ggml_cast(ctx, v, GGML_TYPE_F16), 0, 2, 1, 3),
                nullptr, 1.0f / std::sqrt(static_cast<float>(hd)), 0.0f, 0.0f);
            auto* ao = ggml_mul_mat(ctx, ow, ggml_reshape_2d(ctx, fa, H, n_out));
            x = ggml_add(ctx, ao, x);

            auto* ln2w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ln2b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* fh = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), ln2w), ln2b);
            auto* u = ggml_gelu_erf(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, n_ff), fh));
            auto* d = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_ff, H), u);
            x = ggml_add(ctx, x, d);
        }
        auto* plw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* plb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        x = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), plw), plb);
        x = ggml_reshape_3d(ctx, x, H, n_out, 1);
        auto* m1 = ggml_gelu_erf(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H), x));
        auto* m2 = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, out_dim), m1);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_build_forward_expand(gf, m2);
        return gf;
    };

    {
        GgmlCtxGuard g;
        ggml_cgraph* gf = build_graph(g.ctx, false, false);
        MatchedAudioEncoderGraph plan;
        ASSERT_TRUE(match_audio_encoder_graph(gf, plan));
        ASSERT_TRUE(plan.conv2d_stem.valid);
        ASSERT_EQ(plan.conv2d_stem.stages.size(), 2u);
        ASSERT_TRUE(plan.conv2d_stem.pos_repeated_per_chunk);
        ASSERT_TRUE(plan.mlp_head.valid);
        ASSERT_EQ(plan.mlp_head.out_size, 96u);
        ASSERT_EQ(plan.layers.size(), 2u);
    }
    {
        GgmlCtxGuard g;
        ggml_cgraph* gf = build_graph(g.ctx, true, false);
        MatchedAudioEncoderGraph plan;
        ASSERT_TRUE(!match_audio_encoder_graph(gf, plan));
    }
    {
        GgmlCtxGuard g;
        ggml_cgraph* gf = build_graph(g.ctx, false, true);
        MatchedAudioEncoderGraph plan;
        ASSERT_TRUE(!match_audio_encoder_graph(gf, plan));
    }
}

TEST_CASE(match_conv_tdnn_pool_positive_and_negative) {
    auto build_tdnn = [](ggml_context* ctx, bool bad_pool_max) -> ggml_cgraph* {
        const int64_t T = 40, F = 16;
        const int64_t T1 = (T - 1) / 2 + 1;
        const int64_t seg_len = 10;
        const int64_t S = (T1 + seg_len - 1) / seg_len;
        auto* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, F);
        auto* segfix = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);

        auto* x = ggml_reshape_4d(ctx, inp, T, F, 1, 1);
        x = ggml_relu(ctx, make_bn(ctx, ggml_conv_2d(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 1, 16), x, 1, 1, 1, 1, 1, 1), true, true));
        // 1 res2d block with shortcut (stride_h=2)
        auto* r1 = ggml_relu(ctx, make_bn(ctx, ggml_conv_2d(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 16, 16), x, 1, 2, 1, 1, 1, 1), true, true));
        r1 = make_bn(ctx, ggml_conv_2d(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 16, 16), r1, 1, 1, 1, 1, 1, 1), true, true);
        auto* sc = make_bn(ctx, ggml_conv_2d(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 1, 1, 16, 16), x, 1, 2, 0, 0, 1, 1), true, true);
        x = ggml_relu(ctx, ggml_add(ctx, r1, sc));
        // stem conv2 (stride_h=2 -> H=4, C=16 -> 64)
        x = ggml_relu(ctx, make_bn(ctx, ggml_conv_2d(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 16, 16), x, 1, 2, 1, 1, 1, 1), true, true));
        x = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, x, T, 64)));

        // TDNN k5 s2 p2
        x = make_ch_conv1d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 5, 64, 32), nullptr, x, 2, 2, 2, 1);
        x = ggml_relu(ctx, make_bn(ctx, x, false, true));

        // 1 Dense TDNN block with 2 layers
        int64_t cur_c = 32;
        for (int li = 0; li < 2; ++li) {
            auto* h = ggml_relu(ctx, make_bn(ctx, x, false, true));
            h = make_ch_conv1d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 1, cur_c, 32), nullptr, h, 1, 0, 0, 1);
            h = ggml_relu(ctx, make_bn(ctx, h, false, true));
            auto* y = make_ch_conv1d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 3, 32, 16), nullptr, h, 1, 1, 1, 1);
            auto* ht = ggml_cont(ctx, ggml_transpose(ctx, h));
            auto* gmean = ggml_cont(ctx, ggml_transpose(ctx, ggml_mean(ctx, ht)));
            auto* padded = (S * seg_len != T1) ? ggml_pad_ext(ctx, ht, 0, S * seg_len - T1, 0, 0, 0, 0, 0, 0) : ht;
            auto* pooled = ggml_pool_1d(ctx, padded, bad_pool_max ? GGML_OP_POOL_MAX : GGML_OP_POOL_AVG,
                                        static_cast<int>(seg_len), static_cast<int>(seg_len), 0);
            pooled = ggml_mul(ctx, pooled, segfix);
            auto* exp = ggml_interpolate(ctx, pooled, S * seg_len, 32, 1, 1, GGML_SCALE_MODE_NEAREST);
            exp = ggml_cont(ctx, ggml_view_2d(ctx, exp, T1, 32, exp->nb[1], 0));
            auto* seg = ggml_cont(ctx, ggml_transpose(ctx, exp));
            auto* ctx_v = ggml_add(ctx, seg, gmean);
            ctx_v = ggml_relu(ctx, make_ch_conv1d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 1, 32, 16),
                                                  ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16), ctx_v, 1, 0, 0, 1));
            auto* m = ggml_sigmoid(ctx, make_ch_conv1d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 1, 16, 16),
                                                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16), ctx_v, 1, 0, 0, 1));
            x = ggml_concat(ctx, x, ggml_mul(ctx, y, m), 0);
            cur_c += 16;
        }
        x = ggml_relu(ctx, make_bn(ctx, x, false, true));
        x = make_ch_conv1d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 1, cur_c, 32), nullptr, x, 1, 0, 0, 1);
        x = ggml_relu(ctx, make_bn(ctx, x, false, true));

        auto* xt = ggml_cont(ctx, ggml_transpose(ctx, x));
        auto* mean = ggml_mean(ctx, xt);
        auto* m2 = ggml_mean(ctx, ggml_mul(ctx, xt, xt));
        auto* var = ggml_scale(ctx, ggml_sub(ctx, m2, ggml_mul(ctx, mean, mean)),
                               static_cast<float>(T1) / static_cast<float>(T1 - 1));
        auto* sd = ggml_sqrt(ctx, ggml_relu(ctx, var));
        auto* stats = ggml_concat(ctx, ggml_cont(ctx, ggml_transpose(ctx, mean)),
                                  ggml_cont(ctx, ggml_transpose(ctx, sd)), 0);
        auto* dw = ggml_reshape_2d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 1, 64, 32), 64, 32);
        auto* emb = make_bn(ctx, ggml_mul_mat(ctx, dw, stats), false, false);
        emb = ggml_cont(ctx, ggml_reshape_1d(ctx, emb, 32));

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_build_forward_expand(gf, emb);
        return gf;
    };

    {
        GgmlCtxGuard g;
        ggml_cgraph* gf = build_tdnn(g.ctx, false);
        MatchedConvTdnnPoolGraph plan;
        ASSERT_TRUE(match_conv_tdnn_pool_graph(gf, plan));
        ASSERT_EQ(plan.T, 40u);
        ASSERT_EQ(plan.F, 16u);
        ASSERT_EQ(plan.T1, 20u);
        ASSERT_EQ(plan.res2d_blocks.size(), 1u);
        ASSERT_EQ(plan.blocks.size(), 1u);
        ASSERT_EQ(plan.blocks[0].layers.size(), 2u);
        ASSERT_EQ(plan.out_dim, 32u);
        ASSERT_TRUE(plan.unbiased_std);
    }
    {
        GgmlCtxGuard g;
        ggml_cgraph* gf = build_tdnn(g.ctx, true);
        MatchedConvTdnnPoolGraph plan;
        ASSERT_TRUE(!match_conv_tdnn_pool_graph(gf, plan));
    }
}
#endif

int main() { return test_fw::run_all("test_jit_tdnn"); }
