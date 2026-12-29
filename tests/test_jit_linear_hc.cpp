#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_linear_hc.hpp"
#include "cv84x6/jit_ops.hpp"
#include "isa_emulator.hpp"
#include "isa_verifier.hpp"
#include "test_framework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>

using namespace cv84x6;

namespace {

struct DetRng {
    uint64_t s;
    explicit DetRng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform_f32(float lo, float hi) {
        double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

std::vector<float> rand_f32(DetRng& rng, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.uniform_f32(lo, hi);
    return v;
}

std::vector<uint16_t> to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = f32_to_bf16(v[i]);
    return o;
}

std::vector<float> from_bf16(const std::vector<uint16_t>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = bf16_to_f32(v[i]);
    return o;
}

void check_cos(const std::vector<float>& ref, const std::vector<float>& got, double min_cos, const char* tag) {
    ASSERT_EQ(ref.size(), got.size());
    double dot = 0, na = 0, nb = 0, max_abs = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i]));
        dot += double(ref[i]) * got[i];
        na += double(ref[i]) * ref[i];
        nb += double(got[i]) * got[i];
        max_abs = std::max(max_abs, std::fabs(double(ref[i]) - got[i]));
    }
    double cos = (na == 0.0 && nb == 0.0) ? 1.0 : dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    if (cos < min_cos) {
        std::printf("  [FAIL] %s: cos=%.6f (min=%.6f) max_abs=%.5f\n", tag, cos, min_cos, max_abs);
    }
    ASSERT_TRUE(cos >= min_cos);
}

std::pair<Dq2PackedWeight, std::vector<float>> make_mxfp4_w(DetRng& rng, uint32_t N, uint32_t K) {
    const size_t nb = (static_cast<size_t>(N) * K) / 32u;
    std::vector<uint8_t> raw(nb * 17u);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = raw.data() + b * 17u;
        p[0] = static_cast<uint8_t>(122u + (rng.next_u64() % 5u));
        for (int j = 0; j < 16; ++j) {
            uint8_t lo = static_cast<uint8_t>(rng.next_u64() & 0x0Fu);
            uint8_t hi = static_cast<uint8_t>(rng.next_u64() & 0x0Fu);
            p[1 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    auto packed = repack_mxfp4_to_dq2_w4_g32(raw.data(), N, K);
    auto ref = dequantize_raw_to_f32(raw.data(), static_cast<size_t>(N) * K, GgmlType::MXFP4);
    return {std::move(packed), std::move(ref)};
}

void pack_moe_sliced_weight(const std::vector<Dq2PackedWeight>& exps,
                            const MoeSlicedWeightLayout& sl,
                            std::vector<uint8_t>& out) {
    out.assign(sl.total_bytes, 0u);
    const size_t n_per_lane = sl.slice_n / kNpuNum;
    const size_t q_row_bytes = static_cast<size_t>(sl.ng) * sl.q_elem_bytes;
    auto copy_slice = [&](uint8_t* dst, const uint8_t* src, size_t row_bytes, size_t exp_bytes) {
        if (sl.lane_major) {
            for (uint32_t r = 0; r < sl.slice_n; ++r) {
                const size_t lm_idx = (r % kNpuNum) * n_per_lane + (r / kNpuNum);
                std::memcpy(dst + lm_idx * row_bytes, src + static_cast<size_t>(r) * row_bytes, row_bytes);
            }
        } else {
            std::memcpy(dst, src, exp_bytes);
        }
    };
    for (uint32_t e = 0; e < sl.n_experts; ++e) {
        const auto& pk = exps[e];
        const uint8_t* p0 = pk.weights.data();
        const uint8_t* p1 = pk.weights.data() + pk.plane1_byte_offset();
        const uint8_t* q = pk.has_sym_scale_2b()
                               ? reinterpret_cast<const uint8_t*>(pk.scale_bf16.data())
                               : reinterpret_cast<const uint8_t*>(pk.scale_zp.data());
        for (uint32_t s = 0; s < sl.n_slices; ++s) {
            copy_slice(out.data() + sl.w0_base + s * sl.w0_slice_stride + e * sl.w0_exp_stride,
                       p0 + s * sl.w0_exp_stride, sl.p0_kb, sl.w0_exp_stride);
            if (sl.p1_kb > 0) {
                copy_slice(out.data() + sl.w1_base + s * sl.w1_slice_stride + e * sl.w1_exp_stride,
                           p1 + s * sl.w1_exp_stride, sl.p1_kb, sl.w1_exp_stride);
            }
            copy_slice(out.data() + sl.q_base + s * sl.q_slice_stride + e * sl.q_exp_stride,
                       q + s * sl.q_exp_stride, q_row_bytes, sl.q_exp_stride);
        }
    }
}

} // namespace

TEST_CASE(g3_emu_linear_hc_read_write_and_relu_sqr) {
    DetRng rng(0x11223344ULL);
    const std::vector<CoreTopology> topos = {{0, 1, true}, {2, 2, true}, {0, 4, true}};

    for (uint32_t M : {1u, 17u}) {
        const uint32_t H = 256u, S = 3u;
        auto st_bf = to_bf16(rand_f32(rng, M * S * H, -1.0f, 1.0f));
        auto upd_bf = to_bf16(rand_f32(rng, M * H, -0.8f, 0.8f));
        auto nw1 = rand_f32(rng, H, 0.7f, 1.3f);
        auto nw2 = rand_f32(rng, H, 0.7f, 1.3f);
        float wr1[3] = {0.4f, -0.25f, 0.85f};
        float wr2[3] = {0.15f, 0.65f, 0.2f};
        float mix[9] = {0.9f, 0.05f, -0.02f, 0.1f, 0.85f, 0.05f, -0.05f, 0.1f, 0.95f};
        float ww[3] = {0.5f, 0.3f, 0.2f};

        std::vector<float> ref_r1(M * H), ref_r2(M * H), ref_w(M * S * H);
        linear_hc_read_rmsnorm_ref_f32(from_bf16(st_bf).data(), wr1, nw1.data(), M, S, H, 1e-6f, ref_r1.data());
        linear_hc_read_rmsnorm_ref_f32(from_bf16(st_bf).data(), wr2, nw2.data(), M, S, H, 1e-6f, ref_r2.data());
        linear_hc_write_ref_f32(from_bf16(st_bf).data(), from_bf16(upd_bf).data(), mix, ww, M, S, H, ref_w.data());

        for (const auto& topo : topos) {
            // 1. Fused dual linear HC read + RMSNorm
            LinearHcReadConfig rc;
            rc.M = M; rc.hidden_size = H; rc.n_stream = S;
            for (uint32_t i = 0; i < S; ++i) { rc.w_read[i] = wr1[i]; rc.w_read2[i] = wr2[i]; }
            rc.has_second_read = true;
            rc.offset_streams = 0;
            rc.offset_out = 0x10000;
            rc.offset_out2 = 0x20000;
            rc.offset_norm_w = 0;
            rc.offset_norm_w2 = 0x1000;

            MultiCoreCmdBuffer cmd(topo);
            emit_linear_hc_read_rmsnorm_4core(cmd, rc);
            cmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(4, 0x40000);
            emu.alloc_region(9, 0x4000);
            emu.write_region(4, 0, st_bf.data(), st_bf.size() * 2u);
            emu.write_region(9, 0, nw1.data(), nw1.size() * 4u);
            emu.write_region(9, 0x1000, nw2.data(), nw2.size() * 4u);
            ASSERT_TRUE(emu.execute(cmd, true).ok);

            std::vector<uint16_t> g1(M * H), g2(M * H);
            emu.read_region(4, rc.offset_out, g1.data(), g1.size() * 2u);
            emu.read_region(4, rc.offset_out2, g2.data(), g2.size() * 2u);
            check_cos(ref_r1, from_bf16(g1), 0.9999, "linear_hc_read1");
            check_cos(ref_r2, from_bf16(g2), 0.9999, "linear_hc_read2");

            // 2. In-place linear HC write
            LinearHcWriteConfig wc;
            wc.M = M; wc.hidden_size = H; wc.n_stream = S;
            for (int i = 0; i < 9; ++i) wc.mix[i] = mix[i];
            for (int i = 0; i < 3; ++i) wc.w_write[i] = ww[i];
            wc.offset_streams_in = 0;
            wc.offset_streams_out = 0; // in-place!
            wc.offset_update = 0x20000;

            MultiCoreCmdBuffer wcmd(topo);
            emit_linear_hc_write_4core(wcmd, wc);
            wcmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(wcmd).ok);

            emu.write_region(4, 0, st_bf.data(), st_bf.size() * 2u);
            emu.write_region(4, 0x20000, upd_bf.data(), upd_bf.size() * 2u);
            ASSERT_TRUE(emu.execute(wcmd, true).ok);
            std::vector<uint16_t> gw(M * S * H);
            emu.read_region(4, 0, gw.data(), gw.size() * 2u);
            check_cos(ref_w, from_bf16(gw), 0.9999, "linear_hc_write");
        }
    }

    // 3. Soft-capped ReLU^2 (both cap=16.0 and cap=0.0, wide dynamic range [-40..40])
    for (float cap : {16.0f, 0.0f}) {
        const uint32_t M = 5u, N = 320u;
        auto x_bf = to_bf16(rand_f32(rng, M * N, -40.0f, 40.0f));
        std::vector<float> ref(M * N);
        relu_sqr_ref_f32(from_bf16(x_bf).data(), M * N, cap, ref.data());

        ReluSqrConfig rc;
        rc.M = M; rc.N = N; rc.cap_limit = cap;
        rc.offset_input = 0; rc.offset_output = 0; // in-place
        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        emit_relu_sqr_4core(cmd, rc);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, M * N * 2u + 256u);
        emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);
        std::vector<uint16_t> got(M * N);
        emu.read_region(4, 0, got.data(), got.size() * 2u);
        check_cos(ref, from_bf16(got), 0.9999, cap > 0 ? "relu_sqr_cap16" : "relu_sqr_uncapped");
    }
}

TEST_CASE(g3_emu_weighted_lightning_indexer) {
    DetRng rng(0x55667788ULL);
    const uint32_t H = 4u, D = 128u;
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(D * H));
    // Cover both small M <= 16 (single tile) and M = 36 > 16 (multi-slice tm = 32 + tail)
    for (const auto& shape : std::vector<std::pair<uint32_t, uint32_t>>{{5u, 192u}, {36u, 64u}}) {
        const uint32_t M = shape.first, n_kv = shape.second;
        auto q_bf = to_bf16(rand_f32(rng, M * H * D, -0.5f, 0.5f));
        auto k_bf = to_bf16(rand_f32(rng, n_kv * D, -0.5f, 0.5f));
        auto w_bf = to_bf16(rand_f32(rng, M * H, -1.0f, 1.0f));
        std::vector<float> mask(M * n_kv, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t lim = std::min(n_kv, (n_kv / 2u) + m);
            for (uint32_t ik = lim; ik < n_kv; ++ik) mask[m * n_kv + ik] = -1e4f;
        }

        std::vector<float> ref(M * n_kv);
        weighted_indexer_score_ref_f32(from_bf16(q_bf).data(), from_bf16(k_bf).data(),
                                       from_bf16(w_bf).data(), mask.data(),
                                       M, n_kv, H, D, w_scale, ref.data());

        for (const CoreTopology& topo : std::vector<CoreTopology>{{0, 1, true}, {0, 4, true}}) {
            WeightedIndexerScoreConfig ic;
            ic.M = M; ic.n_kv = n_kv; ic.idx_n_heads = H; ic.idx_head_dim = D; ic.w_scale = w_scale;
            ic.offset_q_idx = 0;
            ic.offset_w_idx = align_up_sz(q_bf.size() * 2u, 256u);
            MultiCoreCmdBuffer cmd(topo);
            emit_weighted_indexer_score_4core(cmd, ic);
            cmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(4, ic.offset_w_idx + w_bf.size() * 2u + 256u);
            emu.alloc_region(12, k_bf.size() * 2u + 256u);
            emu.alloc_region(10, mask.size() * 4u + 256u);
            emu.alloc_region(11, ref.size() * 4u + 256u);
            emu.write_region(4, ic.offset_q_idx, q_bf.data(), q_bf.size() * 2u);
            emu.write_region(4, ic.offset_w_idx, w_bf.data(), w_bf.size() * 2u);
            emu.write_region(12, 0, k_bf.data(), k_bf.size() * 2u);
            emu.write_region(10, 0, mask.data(), mask.size() * 4u);
            ASSERT_TRUE(emu.execute(cmd, true).ok);

            std::vector<float> got(M * n_kv);
            emu.read_region(11, 0, got.data(), got.size() * 4u);
            check_cos(ref, got, 0.9999, "weighted_lightning_indexer");
        }
    }
}

TEST_CASE(g3_emu_gdp_core_decode_and_wy_prefill) {
    DetRng rng(0x99AABBCCULL);
    const uint32_t H = 4u, D = 128u, V = 64u, R = 3u;
    const uint32_t q_dim = H * D, k_dim = R * H * D, v_dim = R * H * V, ch = q_dim + k_dim + v_dim;

    for (uint32_t M : {1u, 11u}) { // M=1 sequential decode AND M=11 (>8) Chunkwise WY prefill!
        auto q_bf = to_bf16(rand_f32(rng, M * q_dim, -0.4f, 0.4f));
        auto k_bf = to_bf16(rand_f32(rng, M * k_dim, -0.4f, 0.4f));
        auto v_bf = to_bf16(rand_f32(rng, M * v_dim, -0.4f, 0.4f));
        auto g_bf = to_bf16(rand_f32(rng, M * H * V, -0.8f, 0.8f));
        auto a_bf = to_bf16(rand_f32(rng, M * H, -0.5f, 0.5f));
        auto b_bf = to_bf16(rand_f32(rng, M * R * H, -0.5f, 0.5f));
        auto conv_w = rand_f32(rng, 4u * ch, -0.25f, 0.25f);
        auto ssm_a = rand_f32(rng, H, -0.5f, -0.05f);
        auto dt_b = rand_f32(rng, H, -0.2f, 0.2f);
        auto ssm_norm = rand_f32(rng, H * V, 0.7f, 1.3f);
        auto cstate0 = rand_f32(rng, 4u * ch, -0.2f, 0.2f);
        auto rstate0 = rand_f32(rng, H * D * D, -0.1f, 0.1f);
        // Zero inactive V..D rows of state (matches llama.cpp GDP invariant)
        for (uint32_t hh = 0; hh < H; ++hh) {
            for (uint32_t vi = V; vi < D; ++vi) {
                std::memset(rstate0.data() + (hh * D + vi) * D, 0, D * sizeof(float));
            }
        }

        auto cstate_ref = cstate0, rstate_ref = rstate0;
        std::vector<float> ref_out(M * H * V, 0.0f);
        gdp_core_ref_f32(from_bf16(q_bf).data(), from_bf16(k_bf).data(), from_bf16(v_bf).data(),
                         from_bf16(g_bf).data(), from_bf16(a_bf).data(), from_bf16(b_bf).data(),
                         conv_w.data(), ssm_a.data(), dt_b.data(), ssm_norm.data(),
                         cstate_ref.data(), rstate_ref.data(),
                         M, 1u, H, D, V, R, 1e-6f, 1e-6f, true, -2.0f, ref_out.data());

        std::vector<uint8_t> wy_const;
        fill_gdn_wy_constants(wy_const, kGdnWyChunkSize);

        uint64_t off = 0;
        auto alloc_off = [&](size_t bytes) { uint64_t a = off; off = align_up_sz(off + bytes, 256u); return a; };
        GdpCoreConfig gc;
        gc.M = M; gc.n_seqs = 1u; gc.num_heads = H; gc.head_k_dim = D; gc.head_v_dim = V; gc.r_steps = R;
        gc.has_decay_clamp = true; gc.decay_min = -2.0f;
        gc.offset_q_in = alloc_off(q_bf.size() * 2u);
        gc.offset_k_in = alloc_off(k_bf.size() * 2u);
        gc.offset_v_in = alloc_off(v_bf.size() * 2u);
        gc.offset_g_out = alloc_off(g_bf.size() * 2u);
        gc.offset_alpha = alloc_off(a_bf.size() * 2u);
        gc.offset_beta = alloc_off(b_bf.size() * 2u);
        gc.offset_conv_buf = alloc_off(4u * align_up_sz((3u + M) * D * 2u, 256u));
        gc.offset_q_act = alloc_off(H * M * R * D * 4u);
        gc.offset_k_act = alloc_off(H * M * R * D * 4u);
        gc.offset_v_act = alloc_off(H * M * R * V * 4u);
        gc.offset_g_buf = alloc_off(H * M * R * 4u);
        gc.offset_beta_buf = alloc_off(H * M * R * 4u);
        gc.offset_o_buf = alloc_off(H * M * R * V * 4u);
        gc.offset_out = alloc_off(M * H * V * 2u);
        gc.offset_wy_const = alloc_off(wy_const.size());

        gc.offset_conv_w = 0;
        gc.offset_ssm_a = 0;
        gc.offset_dt_bias = 256u;
        gc.offset_ssm_norm = 512u;

        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        emit_gdp_core_4core(cmd, gc);
        cmd.finalize();
        auto vr = verify_cmd_buffer(cmd);
        if (!vr.ok) std::printf("  [G2-FAIL] gdp M=%u: %s\n", M, vr.errors[0].c_str());
        ASSERT_TRUE(vr.ok);

        IsaEmulator emu;
        emu.alloc_region(4, off + 4096u);
        emu.alloc_region(9, 512u + ssm_norm.size() * 4u + 256u);
        emu.alloc_region(13, conv_w.size() * 4u + 256u);
        emu.alloc_region(14, cstate0.size() * 4u + 256u);
        emu.alloc_region(15, rstate0.size() * 4u + 256u);

        emu.write_region(4, gc.offset_q_in, q_bf.data(), q_bf.size() * 2u);
        emu.write_region(4, gc.offset_k_in, k_bf.data(), k_bf.size() * 2u);
        emu.write_region(4, gc.offset_v_in, v_bf.data(), v_bf.size() * 2u);
        emu.write_region(4, gc.offset_g_out, g_bf.data(), g_bf.size() * 2u);
        emu.write_region(4, gc.offset_alpha, a_bf.data(), a_bf.size() * 2u);
        emu.write_region(4, gc.offset_beta, b_bf.data(), b_bf.size() * 2u);
        emu.write_region(4, gc.offset_wy_const, wy_const.data(), wy_const.size());
        emu.write_region(9, gc.offset_ssm_a, ssm_a.data(), ssm_a.size() * 4u);
        emu.write_region(9, gc.offset_dt_bias, dt_b.data(), dt_b.size() * 4u);
        emu.write_region(9, gc.offset_ssm_norm, ssm_norm.data(), ssm_norm.size() * 4u);
        emu.write_region(13, 0, conv_w.data(), conv_w.size() * 4u);
        emu.write_region(14, 0, cstate0.data(), cstate0.size() * 4u);
        emu.write_region(15, 0, rstate0.data(), rstate0.size() * 4u);

        auto er = emu.execute(cmd, true);
        if (!er.ok) std::printf("  [EMU-FAIL] gdp M=%u: %s\n", M, er.error.c_str());
        ASSERT_TRUE(er.ok);

        std::vector<uint16_t> got_out(M * H * V);
        emu.read_region(4, gc.offset_out, got_out.data(), got_out.size() * 2u);
        check_cos(ref_out, from_bf16(got_out), 0.999, M == 1u ? "gdp_decode" : "gdp_wy_prefill");

        // Verify updated recurrent state matches CPU reference too!
        std::vector<float> got_rs(H * D * D);
        emu.read_region(15, 0, got_rs.data(), got_rs.size() * 4u);
        check_cos(rstate_ref, got_rs, 0.999, M == 1u ? "gdp_decode_state" : "gdp_wy_state");
    }
}

TEST_CASE(g3_emu_latent_moe_mxfp4_decode_and_prefill) {
    DetRng rng(0xDEADBEEF42ULL);
    const uint32_t L = 128u, F = 256u, E = 16u, K_top = 4u;
    const float cap = 16.0f;

    std::vector<Dq2PackedWeight> up_exps, dn_exps;
    std::vector<std::vector<float>> up_ref, dn_ref;
    for (uint32_t e = 0; e < E; ++e) {
        auto [pu, ru] = make_mxfp4_w(rng, F, L);
        auto [pd, rd] = make_mxfp4_w(rng, L, F);
        up_exps.push_back(std::move(pu)); up_ref.push_back(std::move(ru));
        dn_exps.push_back(std::move(pd)); dn_ref.push_back(std::move(rd));
    }
    auto run_ref = [&](const std::vector<float>& x, const MoeRouteResult& rt, uint32_t M) {
        std::vector<float> out(M * L, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < K_top; ++k) {
                const uint32_t e = rt.expert_ids[m * K_top + k];
                const float w = rt.expert_weights[m * K_top + k];
                std::vector<float> h(F, 0.0f);
                for (uint32_t f = 0; f < F; ++f) {
                    double s = 0.0;
                    for (uint32_t l = 0; l < L; ++l) s += double(x[m * L + l]) * up_ref[e][f * L + l];
                    float v = static_cast<float>(s);
                    v = std::max(cap * std::tanh(v / cap), 0.0f);
                    h[f] = v * v;
                }
                for (uint32_t l = 0; l < L; ++l) {
                    double s = 0.0;
                    for (uint32_t f = 0; f < F; ++f) s += double(h[f]) * dn_ref[e][l * F + f];
                    out[m * L + l] += w * static_cast<float>(s);
                }
            }
        }
        return out;
    };

    for (bool want_lm : {false, true}) {
        MoeSlicedWeightLayout sl_u, sl_d;
        ASSERT_TRUE(plan_moe_sliced_weight_layout(F, L, E, 4u, 32u, kSymZpMxfp4, sl_u, want_lm));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(L, F, E, 4u, 32u, kSymZpMxfp4, sl_d, want_lm));
        ASSERT_EQ(sl_u.lane_major, want_lm);
        ASSERT_EQ(sl_d.lane_major, want_lm);
        std::vector<uint8_t> buf_u, buf_d;
        pack_moe_sliced_weight(up_exps, sl_u, buf_u);
        pack_moe_sliced_weight(dn_exps, sl_d, buf_d);

        // 1. M=1 On-Chip Decode with split up/down weight tags (tests multi-heap tag binding!)
        {
            auto x_bf = to_bf16(rand_f32(rng, L, -0.8f, 0.8f));
            auto scores = rand_f32(rng, E, -2.0f, 2.0f);
            auto bias = rand_f32(rng, E, -0.5f, 0.5f);
            MoeRoutingParams rp;
            rp.n_experts = E; rp.top_k = K_top; rp.gating_func = MoeGatingFunc::Sigmoid;
            rp.normalize_weights = true; rp.weights_scale = 3.16f;
            auto route = moe_route_tokens(scores.data(), 1u, rp, false, bias.data());
            auto ref = run_ref(from_bf16(x_bf), route, 1u);

            std::vector<uint32_t> idx_eu(K_top * 8u, 0u);
            std::vector<float> w_eu(K_top * 8u, 0.0f);
            for (uint32_t k = 0; k < K_top; ++k) {
                idx_eu[k * 8u] = route.expert_ids[k];
                for (uint32_t j = 0; j < 8u; ++j) w_eu[k * 8u + j] = route.expert_weights[k];
            }

            LatentMoeOnChipDecodeConfig mc;
            mc.latent_dim = L; mc.ffn_exp_size = F; mc.n_experts = E; mc.top_k = K_top;
            mc.group_size = 32u; mc.up_bits = 4u; mc.down_bits = 4u;
            mc.up_sym_zp = kSymZpMxfp4; mc.down_sym_zp = kSymZpMxfp4;
            mc.relu_cap_limit = cap;
            mc.up_sliced = sl_u; mc.down_sliced = sl_d;
            mc.tag_act = 4; mc.tag_up_weights = 9; mc.tag_down_weights = 16; // Distinct tags!
            mc.offset_latent_in = 0;
            mc.offset_top_idx_eu = 0x1000;
            mc.offset_top_w_eu = 0x2000;
            mc.offset_exp_act = 0x4000;
            mc.offset_latent_out = 0x10000;

            MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
            uint16_t msg = 0x18;
            emit_latent_moe_decode_onchip_4core(cmd, mc, msg);
            cmd.finalize();
            auto vr = verify_cmd_buffer(cmd);
            if (!vr.ok) std::printf("  [G2-FAIL] latent_moe_decode: %s\n", vr.errors[0].c_str());
            ASSERT_TRUE(vr.ok);

            IsaEmulator emu;
            emu.alloc_region(4, 0x20000);
            emu.alloc_region(9, buf_u.size() + 256u);
            emu.alloc_region(16, buf_d.size() + 256u);
            emu.write_region(4, mc.offset_latent_in, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(4, mc.offset_top_idx_eu, idx_eu.data(), idx_eu.size() * 4u);
            emu.write_region(4, mc.offset_top_w_eu, w_eu.data(), w_eu.size() * 4u);
            emu.write_region(9, 0, buf_u.data(), buf_u.size());
            emu.write_region(16, 0, buf_d.data(), buf_d.size());

            auto er = emu.execute(cmd, true);
            if (!er.ok) std::printf("  [EMU-FAIL] latent_moe_decode: %s\n", er.error.c_str());
            ASSERT_TRUE(er.ok);

            std::vector<uint16_t> got(L);
            emu.read_region(4, mc.offset_latent_out, got.data(), got.size() * 2u);
            check_cos(ref, from_bf16(got), 0.999,
                      want_lm ? "latent_moe_mxfp4_decode_lm" : "latent_moe_mxfp4_decode");
        }

        // 2. M=7 Prefill Bucketed MXFP4 Latent MoE
        {
            const uint32_t M = 7u;
            auto x_bf = to_bf16(rand_f32(rng, M * L, -0.8f, 0.8f));
            auto scores = rand_f32(rng, M * E, -2.0f, 2.0f);
            MoeRoutingParams rp;
            rp.n_experts = E; rp.top_k = K_top; rp.gating_func = MoeGatingFunc::Sigmoid;
            rp.normalize_weights = true; rp.weights_scale = 3.16f;
            auto route = moe_route_tokens(scores.data(), M, rp, false, nullptr);
            auto ref = run_ref(from_bf16(x_bf), route, M);

            const uint32_t P = M * K_top;
            uint64_t off = 0;
            auto aoff = [&](size_t sz) { uint64_t r = off; off = align_up_sz(off + sz, 256u); return r; };
            LatentMoePrefillConfig pc;
            pc.M = M; pc.latent_dim = L; pc.ffn_exp_size = F; pc.n_experts = E;
            pc.group_size = 32u; pc.up_bits = 4u; pc.down_bits = 4u;
            pc.up_sym_zp = kSymZpMxfp4; pc.down_sym_zp = kSymZpMxfp4;
            pc.relu_cap_limit = cap;
            pc.up_sliced = sl_u; pc.down_sliced = sl_d;
            pc.tag_act = 4; pc.tag_up_weights = 9; pc.tag_down_weights = 16;
            pc.offset_latent_in = aoff(M * L * 2u);
            pc.offset_packed_in = aoff(P * L * 2u);
            pc.offset_packed_act = aoff(P * F * 2u);
            pc.offset_packed_out = aoff(P * L * 2u);
            pc.offset_latent_out = aoff(M * L * 2u);

            MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
            uint16_t msg = 0x18;
            emit_latent_moe_prefill_4core(cmd, pc, route, msg);
            cmd.finalize();
            auto vr = verify_cmd_buffer(cmd);
            if (!vr.ok) std::printf("  [G2-FAIL] latent_moe_prefill: %s\n", vr.errors[0].c_str());
            ASSERT_TRUE(vr.ok);

            IsaEmulator emu;
            emu.alloc_region(4, off + 4096u);
            emu.alloc_region(9, buf_u.size() + 256u);
            emu.alloc_region(16, buf_d.size() + 256u);
            emu.write_region(4, pc.offset_latent_in, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(9, 0, buf_u.data(), buf_u.size());
            emu.write_region(16, 0, buf_d.data(), buf_d.size());

            auto er = emu.execute(cmd, true);
            if (!er.ok) std::printf("  [EMU-FAIL] latent_moe_prefill: %s\n", er.error.c_str());
            ASSERT_TRUE(er.ok);

            std::vector<uint16_t> got(M * L);
            emu.read_region(4, pc.offset_latent_out, got.data(), got.size() * 2u);
            check_cos(ref, from_bf16(got), 0.999,
                      want_lm ? "latent_moe_mxfp4_prefill_lm" : "latent_moe_mxfp4_prefill");
        }
    }
}

TEST_CASE(latent_moe_prefill_multigroup_barriers) {
    // Regression: when UpProj spans multiple slice groups (e.g. L=768, F=4096, E=512 -> 8 slices,
    // up_n_grps=2), UpProj writes interleaved core slices while ReluSqr partitions F contiguously.
    // Every active bucket must emit BOTH an UpProj->ReluSqr barrier and a ReluSqr->DownProj barrier.
    const uint32_t L = 768u, F = 4096u, E = 512u, M = 4u, K_top = 4u;
    MoeSlicedWeightLayout sl_u{}, sl_d{};
    ASSERT_TRUE(plan_moe_sliced_weight_layout(F, L, E, 4u, 32u, kSymZpMxfp4, sl_u));
    ASSERT_TRUE(plan_moe_sliced_weight_layout(L, F, E, 4u, 32u, kSymZpMxfp4, sl_d));
    ASSERT_EQ(sl_u.n_slices, 8u);
    ASSERT_EQ(sl_d.n_slices, 8u);

    MoeRouteResult route;
    route.M = M;
    route.top_k = K_top;
    route.gather_tok.resize(M * K_top, 0u);
    route.scatter_pos.resize(M * K_top, 0u);
    route.expert_weights.assign(M * K_top, 0.25f);
    for (uint32_t i = 0; i < M * K_top; ++i) {
        route.gather_tok[i] = i / K_top;
        route.scatter_pos[i] = i;
    }
    route.buckets = {{0u, 0u, 4u}, {17u, 4u, 4u}, {255u, 8u, 4u}, {511u, 12u, 4u}};

    const uint32_t P = M * K_top;
    uint64_t off = 0;
    auto aoff = [&](size_t sz) { uint64_t r = off; off = align_up_sz(off + sz, 256u); return r; };
    LatentMoePrefillConfig pc;
    pc.M = M; pc.latent_dim = L; pc.ffn_exp_size = F; pc.n_experts = E;
    pc.group_size = 32u; pc.up_bits = 4u; pc.down_bits = 4u;
    pc.up_sym_zp = kSymZpMxfp4; pc.down_sym_zp = kSymZpMxfp4;
    pc.relu_cap_limit = 16.0f;
    pc.up_sliced = sl_u; pc.down_sliced = sl_d;
    pc.tag_act = 4; pc.tag_up_weights = 9; pc.tag_down_weights = 21;
    pc.offset_latent_in = aoff(M * L * 2u);
    pc.offset_packed_in = aoff(P * L * 2u);
    pc.offset_packed_act = aoff(P * F * 2u);
    pc.offset_packed_out = aoff(P * L * 2u);
    pc.offset_latent_out = aoff(M * L * 2u);

    MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
    uint16_t msg = 0x18;
    emit_latent_moe_prefill_4core(cmd, pc, route, msg);
    cmd.finalize();

    auto vr = verify_cmd_buffer(cmd);
    ASSERT_TRUE(vr.ok);
    // Expected all-cores barriers: 1 (after gather) + 2*4 (Up->ReluSqr & ReluSqr->Down per bucket)
    //                              + 1 (before scatter) + 1 (end) = 11 barriers.
    // Each 4-core barrier emits 4 cores * (BDC send+wait + GDMA send+wait) = 16 MsgSync ops.
    ASSERT_EQ(vr.total_msg_sync_ops, 11u * 16u);

    // Now test Cross-Bucket Zero-Bubble + Direct Gather + 64-Lane Batched Scatter on the exact same shape!
    LatentMoePrefillConfig pc_zb = pc;
    pc_zb.cross_bucket_zero_bubble = true;
    pc_zb.direct_gather = true;
    pc_zb.vectorize_scatter_64lane = true;
    pc_zb.offset_scatter_t = aoff(M * K_top * 4u);
    pc_zb.offset_routing_w_t = aoff(M * K_top * 4u);
    MultiCoreCmdBuffer cmd_zb(CoreTopology{0, 4, true});
    uint16_t msg_zb = 0x18;
    emit_latent_moe_prefill_4core(cmd_zb, pc_zb, route, msg_zb);
    cmd_zb.finalize();
    auto vr_zb = verify_cmd_buffer(cmd_zb);
    if (!vr_zb.ok) std::printf("  [G2-FAIL] latent_moe_prefill_zb: %s\n", vr_zb.errors[0].c_str());
    ASSERT_TRUE(vr_zb.ok);
    // Expected barriers: 1 (Phase 1 -> Phase 2) + 1 (Phase 2 -> Stage 3) + 1 (end) = 3 barriers!
    ASSERT_EQ(vr_zb.total_msg_sync_ops, 3u * 16u);
}

TEST_CASE(g3_emu_dq2_relu_sqr_fused) {
    DetRng rng(0xCAFE0001ULL);
    const uint32_t K = 256u, N = 320u;
    for (uint32_t M : {1u, 17u}) {
        for (float cap : {16.0f, 0.0f}) {
            auto x_bf = to_bf16(rand_f32(rng, M * K, -1.2f, 1.2f));
            auto [pw, w_ref] = make_mxfp4_w(rng, N, K);
            const auto x_f = from_bf16(x_bf);
            std::vector<float> ref(M * N, 0.0f);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < K; ++k) s += double(x_f[m * K + k]) * w_ref[n * K + k];
                    float v = static_cast<float>(s);
                    if (cap > 0.0f) v = cap * std::tanh(v / cap);
                    v = std::max(v, 0.0f);
                    ref[m * N + n] = v * v;
                }
            }
            const size_t w_bytes = pw.weights.size();
            const size_t q_off = align_up_sz(w_bytes, 256u);
            const size_t q_bytes = pw.scale_bf16.size() * sizeof(uint16_t);

            Dq2ReluSqrConfig cfg;
            cfg.M = M; cfg.K = K; cfg.N = N;
            cfg.group_size = 32u; cfg.weight_bits = 4u; cfg.sym_zp_bf16 = kSymZpMxfp4;
            cfg.cap_limit = cap;
            cfg.tag_input = 4; cfg.tag_output = 4;
            cfg.tag_weight = 9; cfg.tag_scale_zp = 9;
            cfg.offset_input = 0;
            cfg.offset_output = align_up_sz(M * K * 2u, 256u);
            cfg.offset_weight = 0;
            cfg.offset_scale_zp = q_off;

            MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
            emit_dq2_relu_sqr_4core(cmd, cfg);
            cmd.finalize();
            auto vr = verify_cmd_buffer(cmd);
            if (!vr.ok) std::printf("  [G2-FAIL] dq2_relu_sqr M=%u cap=%.1f: %s\n", M, cap, vr.errors[0].c_str());
            ASSERT_TRUE(vr.ok);

            IsaEmulator emu;
            emu.alloc_region(4, cfg.offset_output + M * N * 2u + 4096u);
            emu.alloc_region(9, q_off + q_bytes + 4096u);
            emu.write_region(4, cfg.offset_input, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(9, 0, pw.weights.data(), w_bytes);
            emu.write_region(9, q_off, pw.scale_bf16.data(), q_bytes);
            auto er = emu.execute(cmd, true);
            if (!er.ok) std::printf("  [EMU-FAIL] dq2_relu_sqr M=%u: %s\n", M, er.error.c_str());
            ASSERT_TRUE(er.ok);

            std::vector<uint16_t> got(M * N);
            emu.read_region(4, cfg.offset_output, got.data(), got.size() * 2u);
            check_cos(ref, from_bf16(got), 0.999, cap > 0 ? "dq2_relu_sqr_cap16" : "dq2_relu_sqr_uncapped");
        }
    }
}

TEST_CASE(g3_emu_linear_hc_m1_vectorized_and_fused_add) {
    DetRng rng(0xCAFE0002ULL);
    const std::vector<CoreTopology> topos = {{0, 1, true}, {2, 2, true}, {0, 4, true}};
    const uint32_t H = 256u, S = 3u;
    for (uint32_t M : {1u, 17u}) {
        auto st_bf = to_bf16(rand_f32(rng, M * S * H, -1.0f, 1.0f));
        auto upd1_bf = to_bf16(rand_f32(rng, M * H, -0.7f, 0.7f));
        auto upd2_bf = to_bf16(rand_f32(rng, M * H, -0.7f, 0.7f));
        auto nw1 = rand_f32(rng, H, 0.7f, 1.3f);
        auto nw2 = rand_f32(rng, H, 0.7f, 1.3f);
        float wr1[3] = {0.4f, -0.25f, 0.85f};
        float wr2[3] = {0.15f, 0.65f, 0.2f};
        float mix[9] = {0.9f, 0.05f, -0.02f, 0.1f, 0.85f, 0.05f, -0.05f, 0.1f, 0.95f};
        float ww[3] = {0.5f, 0.3f, 0.2f};

        std::vector<float> upd_sum(M * H);
        auto u1_f = from_bf16(upd1_bf), u2_f = from_bf16(upd2_bf);
        for (size_t i = 0; i < upd_sum.size(); ++i) upd_sum[i] = u1_f[i] + u2_f[i];
        std::vector<float> ref_r1(M * H), ref_r2(M * H), ref_w(M * S * H);
        linear_hc_read_rmsnorm_ref_f32(from_bf16(st_bf).data(), wr1, nw1.data(), M, S, H, 1e-6f, ref_r1.data());
        linear_hc_read_rmsnorm_ref_f32(from_bf16(st_bf).data(), wr2, nw2.data(), M, S, H, 1e-6f, ref_r2.data());
        linear_hc_write_ref_f32(from_bf16(st_bf).data(), upd_sum.data(), mix, ww, M, S, H, ref_w.data());

        for (const auto& topo : topos) {
            LinearHcReadConfig rc;
            rc.M = M; rc.hidden_size = H; rc.n_stream = S;
            rc.vectorize_m1 = true;
            for (uint32_t i = 0; i < S; ++i) { rc.w_read[i] = wr1[i]; rc.w_read2[i] = wr2[i]; }
            rc.has_second_read = true;
            rc.offset_streams = 0;
            rc.offset_out = 0x10000;
            rc.offset_out2 = 0x20000;
            rc.offset_norm_w = 0;
            rc.offset_norm_w2 = 0x1000;

            MultiCoreCmdBuffer cmd(topo);
            emit_linear_hc_read_rmsnorm_4core(cmd, rc);
            cmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(4, 0x50000);
            emu.alloc_region(9, 0x4000);
            emu.write_region(4, 0, st_bf.data(), st_bf.size() * 2u);
            emu.write_region(9, 0, nw1.data(), nw1.size() * 4u);
            emu.write_region(9, 0x1000, nw2.data(), nw2.size() * 4u);
            ASSERT_TRUE(emu.execute(cmd, true).ok);

            std::vector<uint16_t> g1(M * H), g2(M * H);
            emu.read_region(4, rc.offset_out, g1.data(), g1.size() * 2u);
            emu.read_region(4, rc.offset_out2, g2.data(), g2.size() * 2u);
            check_cos(ref_r1, from_bf16(g1), 0.9999, "vec_hc_read1");
            check_cos(ref_r2, from_bf16(g2), 0.9999, "vec_hc_read2");

            LinearHcWriteConfig wc;
            wc.M = M; wc.hidden_size = H; wc.n_stream = S;
            wc.vectorize_m1 = true;
            wc.has_second_update = true;
            for (int i = 0; i < 9; ++i) wc.mix[i] = mix[i];
            for (int i = 0; i < 3; ++i) wc.w_write[i] = ww[i];
            wc.offset_streams_in = 0;
            wc.offset_streams_out = 0;
            wc.offset_update = 0x20000;
            wc.offset_update2 = 0x30000;

            MultiCoreCmdBuffer wcmd(topo);
            emit_linear_hc_write_4core(wcmd, wc);
            wcmd.finalize();
            auto vr = verify_cmd_buffer(wcmd);
            if (!vr.ok) std::printf("  [G2-FAIL] vec_hc_write M=%u: %s\n", M, vr.errors[0].c_str());
            ASSERT_TRUE(vr.ok);

            emu.write_region(4, 0, st_bf.data(), st_bf.size() * 2u);
            emu.write_region(4, 0x20000, upd1_bf.data(), upd1_bf.size() * 2u);
            emu.write_region(4, 0x30000, upd2_bf.data(), upd2_bf.size() * 2u);
            ASSERT_TRUE(emu.execute(wcmd, true).ok);

            std::vector<uint16_t> gw(M * S * H);
            emu.read_region(4, 0, gw.data(), gw.size() * 2u);
            check_cos(ref_w, from_bf16(gw), 0.9999, "vec_hc_write_dual_upd");
        }
    }
}

TEST_CASE(g3_emu_indexer_bottomk_mask_onchip) {
    DetRng rng(0xCAFE0003ULL);
    struct Case { uint32_t kv_bucket; uint32_t n_kv; uint32_t top_k; };
    for (const auto& tc : std::vector<Case>{{256u, 237u, 224u}, {2176u, 2113u, 2048u}}) {
        std::vector<float> scores(tc.kv_bucket, -1e9f);
        std::vector<float> base_mask(tc.kv_bucket, -1e9f);
        for (uint32_t i = 0; i < tc.n_kv; ++i) {
            scores[i] = rng.uniform_f32(-5.0f, 5.0f);
            base_mask[i] = 0.0f;
        }
        // Inject exact ties across adjacent and distant slots to verify deterministic tie-breaking
        scores[10] = scores[50] = scores[120] = -4.5f;
        scores[11] = scores[200] = -4.5f;

        // CPU reference: select_top_k (larger score wins; smaller index breaks ties!)
        std::vector<uint32_t> ord(tc.n_kv);
        for (uint32_t i = 0; i < tc.n_kv; ++i) ord[i] = i;
        std::nth_element(ord.begin(), ord.begin() + tc.top_k, ord.end(), [&](uint32_t a, uint32_t b) {
            return (scores[a] != scores[b]) ? (scores[a] > scores[b]) : (a < b);
        });
        std::vector<float> ref_mask(tc.kv_bucket, -1e9f);
        for (uint32_t k = 0; k < tc.top_k; ++k) ref_mask[ord[k]] = base_mask[ord[k]];

        std::vector<uint32_t> iota1(tc.kv_bucket);
        for (uint32_t i = 0; i < tc.kv_bucket; ++i) iota1[i] = i + 1u;

        IndexerBottomKMaskConfig cfg;
        cfg.kv_bucket = tc.kv_bucket;
        cfg.top_k = tc.top_k;
        cfg.tag_scores = 19; cfg.offset_scores = 0;
        cfg.tag_base_mask = 20; cfg.offset_base_mask = 0;
        cfg.tag_aux = 13; cfg.offset_iota_u32 = 0;
        cfg.tag_out_mask = 10; cfg.offset_out_mask = 0;

        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        emit_indexer_bottomk_mask_4core(cmd, cfg);
        cmd.finalize();
        auto vr = verify_cmd_buffer(cmd);
        if (!vr.ok) std::printf("  [G2-FAIL] bottomk kv=%u: %s\n", tc.kv_bucket, vr.errors[0].c_str());
        ASSERT_TRUE(vr.ok);

        IsaEmulator emu;
        emu.alloc_region(19, tc.kv_bucket * 4u + 256u);
        emu.alloc_region(20, tc.kv_bucket * 4u + 256u);
        emu.alloc_region(13, tc.kv_bucket * 4u + 256u);
        emu.alloc_region(10, tc.kv_bucket * 4u + 256u);
        emu.write_region(19, 0, scores.data(), scores.size() * 4u);
        emu.write_region(20, 0, base_mask.data(), base_mask.size() * 4u);
        emu.write_region(13, 0, iota1.data(), iota1.size() * 4u);
        auto er = emu.execute(cmd, true);
        if (!er.ok) std::printf("  [EMU-FAIL] bottomk kv=%u: %s\n", tc.kv_bucket, er.error.c_str());
        ASSERT_TRUE(er.ok);

        std::vector<float> got_mask(tc.kv_bucket);
        emu.read_region(10, 0, got_mask.data(), got_mask.size() * 4u);
        uint32_t mismatches = 0;
        for (uint32_t i = 0; i < tc.kv_bucket; ++i) {
            if (got_mask[i] != ref_mask[i]) {
                if (mismatches < 5u) {
                    std::printf("  [MISMATCH] kv=%u idx=%u score=%.4f got=%.1f ref=%.1f\n",
                                tc.kv_bucket, i, scores[i], got_mask[i], ref_mask[i]);
                }
                ++mismatches;
            }
        }
        ASSERT_EQ(mismatches, 0u);
    }
}

TEST_CASE(g3_emu_gdp_core_m1_fused_single_pass) {
    DetRng rng(0xCAFE0004ULL);
    const uint32_t M = 1u, H = 8u, D = 128u, V = 64u, R = 3u;
    const uint32_t q_dim = H * D, k_dim = R * H * D, v_dim = R * H * V, ch = q_dim + k_dim + v_dim;

    auto q_bf = to_bf16(rand_f32(rng, q_dim, -0.4f, 0.4f));
    auto k_bf = to_bf16(rand_f32(rng, k_dim, -0.4f, 0.4f));
    auto v_bf = to_bf16(rand_f32(rng, v_dim, -0.4f, 0.4f));
    auto g_bf = to_bf16(rand_f32(rng, H * V, -0.8f, 0.8f));
    auto a_bf = to_bf16(rand_f32(rng, H, -0.5f, 0.5f));
    auto b_bf = to_bf16(rand_f32(rng, R * H, -0.5f, 0.5f));
    auto conv_w = rand_f32(rng, 4u * ch, -0.25f, 0.25f);
    auto ssm_a = rand_f32(rng, H, -0.5f, -0.05f);
    auto dt_b = rand_f32(rng, H, -0.2f, 0.2f);
    auto ssm_norm = rand_f32(rng, H * V, 0.7f, 1.3f);
    auto cstate0 = rand_f32(rng, 4u * ch, -0.2f, 0.2f);
    auto rstate0 = rand_f32(rng, H * D * D, -0.1f, 0.1f);
    for (uint32_t hh = 0; hh < H; ++hh) {
        for (uint32_t vi = V; vi < D; ++vi) {
            std::memset(rstate0.data() + (hh * D + vi) * D, 0, D * sizeof(float));
        }
    }

    auto cstate_ref = cstate0, rstate_ref = rstate0;
    std::vector<float> ref_out(H * V, 0.0f);
    gdp_core_ref_f32(from_bf16(q_bf).data(), from_bf16(k_bf).data(), from_bf16(v_bf).data(),
                     from_bf16(g_bf).data(), from_bf16(a_bf).data(), from_bf16(b_bf).data(),
                     conv_w.data(), ssm_a.data(), dt_b.data(), ssm_norm.data(),
                     cstate_ref.data(), rstate_ref.data(),
                     M, 1u, H, D, V, R, 1e-6f, 1e-6f, true, -2.0f, ref_out.data());

    uint64_t off = 0;
    auto alloc_off = [&](size_t bytes) { uint64_t a = off; off = align_up_sz(off + bytes, 256u); return a; };
    GdpCoreConfig gc;
    gc.M = M; gc.n_seqs = 1u; gc.num_heads = H; gc.head_k_dim = D; gc.head_v_dim = V; gc.r_steps = R;
    gc.has_decay_clamp = true; gc.decay_min = -2.0f;
    gc.use_fused_decode_m1 = true;
    gc.offset_q_in = alloc_off(q_bf.size() * 2u);
    gc.offset_k_in = alloc_off(k_bf.size() * 2u);
    gc.offset_v_in = alloc_off(v_bf.size() * 2u);
    gc.offset_g_out = alloc_off(g_bf.size() * 2u);
    gc.offset_alpha = alloc_off(a_bf.size() * 2u);
    gc.offset_beta = alloc_off(b_bf.size() * 2u);
    gc.offset_out = alloc_off(H * V * 2u);
    gc.offset_conv_w = 0;
    gc.offset_ssm_a = 0;
    gc.offset_dt_bias = 256u;
    gc.offset_ssm_norm = 512u;

    MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
    emit_gdp_core_4core(cmd, gc);
    cmd.finalize();
    auto vr = verify_cmd_buffer(cmd);
    if (!vr.ok) std::printf("  [G2-FAIL] gdp_m1_fused: %s\n", vr.errors[0].c_str());
    ASSERT_TRUE(vr.ok);

    IsaEmulator emu;
    emu.alloc_region(4, off + 4096u);
    emu.alloc_region(9, 512u + ssm_norm.size() * 4u + 256u);
    emu.alloc_region(13, conv_w.size() * 4u + 256u);
    emu.alloc_region(14, cstate0.size() * 4u + 256u);
    emu.alloc_region(15, rstate0.size() * 4u + 256u);

    emu.write_region(4, gc.offset_q_in, q_bf.data(), q_bf.size() * 2u);
    emu.write_region(4, gc.offset_k_in, k_bf.data(), k_bf.size() * 2u);
    emu.write_region(4, gc.offset_v_in, v_bf.data(), v_bf.size() * 2u);
    emu.write_region(4, gc.offset_g_out, g_bf.data(), g_bf.size() * 2u);
    emu.write_region(4, gc.offset_alpha, a_bf.data(), a_bf.size() * 2u);
    emu.write_region(4, gc.offset_beta, b_bf.data(), b_bf.size() * 2u);
    emu.write_region(9, gc.offset_ssm_a, ssm_a.data(), ssm_a.size() * 4u);
    emu.write_region(9, gc.offset_dt_bias, dt_b.data(), dt_b.size() * 4u);
    emu.write_region(9, gc.offset_ssm_norm, ssm_norm.data(), ssm_norm.size() * 4u);
    emu.write_region(13, 0, conv_w.data(), conv_w.size() * 4u);
    emu.write_region(14, 0, cstate0.data(), cstate0.size() * 4u);
    emu.write_region(15, 0, rstate0.data(), rstate0.size() * 4u);

    auto er = emu.execute(cmd, true);
    if (!er.ok) std::printf("  [EMU-FAIL] gdp_m1_fused: %s\n", er.error.c_str());
    ASSERT_TRUE(er.ok);

    std::vector<uint16_t> got_out(H * V);
    emu.read_region(4, gc.offset_out, got_out.data(), got_out.size() * 2u);
    check_cos(ref_out, from_bf16(got_out), 0.999, "gdp_m1_fused_out");

    std::vector<float> got_cs(4u * ch), got_rs(H * D * D);
    emu.read_region(14, 0, got_cs.data(), got_cs.size() * 4u);
    emu.read_region(15, 0, got_rs.data(), got_rs.size() * 4u);
    check_cos(cstate_ref, got_cs, 0.9999, "gdp_m1_fused_conv_state");
    check_cos(rstate_ref, got_rs, 0.999, "gdp_m1_fused_rec_state");
}

TEST_CASE(g3_emu_latent_moe_fast_decode_and_prefill_zb) {
    DetRng rng(0xCAFE0005ULL);
    const uint32_t L = 128u, F = 512u, E = 16u, K_top = 6u;
    const float cap = 16.0f;

    std::vector<Dq2PackedWeight> up_exps, dn_exps;
    std::vector<std::vector<float>> up_ref, dn_ref;
    for (uint32_t e = 0; e < E; ++e) {
        auto [pu, ru] = make_mxfp4_w(rng, F, L);
        auto [pd, rd] = make_mxfp4_w(rng, L, F);
        up_exps.push_back(std::move(pu)); up_ref.push_back(std::move(ru));
        dn_exps.push_back(std::move(pd)); dn_ref.push_back(std::move(rd));
    }
    auto run_ref = [&](const std::vector<float>& x, const MoeRouteResult& rt, uint32_t M) {
        std::vector<float> out(M * L, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < K_top; ++k) {
                const uint32_t e = rt.expert_ids[m * K_top + k];
                const float w = rt.expert_weights[m * K_top + k];
                std::vector<float> h(F, 0.0f);
                for (uint32_t f = 0; f < F; ++f) {
                    double s = 0.0;
                    for (uint32_t l = 0; l < L; ++l) s += double(x[m * L + l]) * up_ref[e][f * L + l];
                    float v = static_cast<float>(s);
                    v = std::max(cap * std::tanh(v / cap), 0.0f);
                    h[f] = v * v;
                }
                for (uint32_t l = 0; l < L; ++l) {
                    double s = 0.0;
                    for (uint32_t f = 0; f < F; ++f) s += double(h[f]) * dn_ref[e][l * F + f];
                    out[m * L + l] += w * static_cast<float>(s);
                }
            }
        }
        return out;
    };

    for (bool want_lm : {false, true}) {
        MoeSlicedWeightLayout sl_u, sl_d;
        ASSERT_TRUE(plan_moe_sliced_weight_layout(F, L, E, 4u, 32u, kSymZpMxfp4, sl_u, want_lm));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(L, F, E, 4u, 32u, kSymZpMxfp4, sl_d, want_lm));
        std::vector<uint8_t> buf_u, buf_d;
        pack_moe_sliced_weight(up_exps, sl_u, buf_u);
        pack_moe_sliced_weight(dn_exps, sl_d, buf_d);

        // 1. Decode with flatten_phase2=true + max_phase1_tn=512
        {
            auto x_bf = to_bf16(rand_f32(rng, L, -0.8f, 0.8f));
            auto scores = rand_f32(rng, E, -2.0f, 2.0f);
            MoeRoutingParams rp;
            rp.n_experts = E; rp.top_k = K_top; rp.gating_func = MoeGatingFunc::Sigmoid;
            rp.normalize_weights = true; rp.weights_scale = 3.16f;
            auto route = moe_route_tokens(scores.data(), 1u, rp, false, nullptr);
            auto ref = run_ref(from_bf16(x_bf), route, 1u);

            std::vector<uint32_t> idx_eu(K_top * 8u, 0u);
            std::vector<float> w_eu(K_top * 8u, 0.0f);
            for (uint32_t k = 0; k < K_top; ++k) {
                idx_eu[k * 8u] = route.expert_ids[k];
                for (uint32_t j = 0; j < 8u; ++j) w_eu[k * 8u + j] = route.expert_weights[k];
            }

            LatentMoeOnChipDecodeConfig mc;
            mc.latent_dim = L; mc.ffn_exp_size = F; mc.n_experts = E; mc.top_k = K_top;
            mc.group_size = 32u; mc.up_bits = 4u; mc.down_bits = 4u;
            mc.up_sym_zp = kSymZpMxfp4; mc.down_sym_zp = kSymZpMxfp4;
            mc.relu_cap_limit = cap;
            mc.up_sliced = sl_u; mc.down_sliced = sl_d;
            mc.tag_act = 4; mc.tag_up_weights = 9; mc.tag_down_weights = 16;
            mc.offset_latent_in = 0;
            mc.offset_top_idx_eu = 0x1000;
            mc.offset_top_w_eu = 0x2000;
            mc.offset_exp_act = 0x4000;
            mc.offset_latent_out = 0x10000;
            mc.flatten_phase2 = true;
            mc.max_phase1_tn = 512u;

            MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
            uint16_t msg = 0x18;
            emit_latent_moe_decode_onchip_4core(cmd, mc, msg);
            cmd.finalize();
            auto vr = verify_cmd_buffer(cmd);
            if (!vr.ok) std::printf("  [G2-FAIL] decode_flat: %s\n", vr.errors[0].c_str());
            ASSERT_TRUE(vr.ok);

            IsaEmulator emu;
            emu.alloc_region(4, 0x20000);
            emu.alloc_region(9, buf_u.size() + 256u);
            emu.alloc_region(16, buf_d.size() + 256u);
            emu.write_region(4, mc.offset_latent_in, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(4, mc.offset_top_idx_eu, idx_eu.data(), idx_eu.size() * 4u);
            emu.write_region(4, mc.offset_top_w_eu, w_eu.data(), w_eu.size() * 4u);
            emu.write_region(9, 0, buf_u.data(), buf_u.size());
            emu.write_region(16, 0, buf_d.data(), buf_d.size());
            auto er = emu.execute(cmd, true);
            if (!er.ok) std::printf("  [EMU-FAIL] decode_flat: %s\n", er.error.c_str());
            ASSERT_TRUE(er.ok);

            std::vector<uint16_t> got(L);
            emu.read_region(4, mc.offset_latent_out, got.data(), got.size() * 2u);
            check_cos(ref, from_bf16(got), 0.999, want_lm ? "decode_flat_lm" : "decode_flat");
        }

        // 2. Prefill Cross-Bucket Zero-Bubble + Direct Gather + 64-Lane Batched Scatter + 2-Wave Split + External Buffers
        {
            const uint32_t M = 21u; // P = 126
            auto x_bf = to_bf16(rand_f32(rng, M * L, -0.8f, 0.8f));
            auto scores = rand_f32(rng, M * E, -2.0f, 2.0f);
            MoeRoutingParams rp;
            rp.n_experts = E; rp.top_k = K_top; rp.gating_func = MoeGatingFunc::Sigmoid;
            rp.normalize_weights = true; rp.weights_scale = 3.16f;
            auto route = moe_route_tokens(scores.data(), M, rp, false, nullptr, /*max_bucket_tm=*/128u);
            auto ref = run_ref(from_bf16(x_bf), route, M);

            const uint32_t P = M * K_top;
            std::vector<uint32_t> scatter_t(P);
            std::vector<float> rw_t(P);
            for (uint32_t k = 0; k < K_top; ++k) {
                for (uint32_t m = 0; m < M; ++m) {
                    scatter_t[k * M + m] = route.scatter_pos[m * K_top + k];
                    rw_t[k * M + m] = route.expert_weights[m * K_top + k];
                }
            }

            uint64_t off = 0;
            auto aoff = [&](size_t sz) { uint64_t r = off; off = align_up_sz(off + sz, 256u); return r; };
            uint64_t roff = 0;
            auto ralloc = [&](size_t sz) { uint64_t r = roff; roff = align_up_sz(roff + sz, 256u); return r; };
            LatentMoePrefillConfig pc;
            pc.M = M; pc.latent_dim = L; pc.ffn_exp_size = F; pc.n_experts = E;
            pc.group_size = 32u; pc.up_bits = 4u; pc.down_bits = 4u;
            pc.up_sym_zp = kSymZpMxfp4; pc.down_sym_zp = kSymZpMxfp4;
            pc.relu_cap_limit = cap;
            pc.up_sliced = sl_u; pc.down_sliced = sl_d;
            pc.tag_act = 4; pc.tag_up_weights = 9; pc.tag_down_weights = 16; pc.tag_routing = 10;
            pc.offset_latent_in = aoff(M * L * 2u);
            pc.offset_packed_in = aoff(P * L * 2u);
            pc.offset_packed_act = aoff(P * F * 2u);
            pc.offset_packed_out = aoff(P * L * 2u);
            pc.offset_latent_out = aoff(M * L * 2u);
            pc.offset_gather_tok = ralloc(P * 4u);
            pc.offset_scatter_t = ralloc(P * 4u);
            pc.offset_routing_w_t = ralloc(P * 4u);
            pc.cross_bucket_zero_bubble = true;
            pc.direct_gather = true;
            pc.vectorize_scatter_64lane = true;

            IsaEmulator emu;
            emu.alloc_region(4, off + 4096u);
            emu.alloc_region(10, roff + 4096u);
            emu.alloc_region(9, buf_u.size() + 256u);
            emu.alloc_region(16, buf_d.size() + 256u);
            emu.write_region(4, pc.offset_latent_in, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(10, pc.offset_gather_tok, route.gather_tok.data(), route.gather_tok.size() * 4u);
            emu.write_region(10, pc.offset_scatter_t, scatter_t.data(), scatter_t.size() * 4u);
            emu.write_region(10, pc.offset_routing_w_t, rw_t.data(), rw_t.size() * 4u);
            emu.write_region(9, 0, buf_u.data(), buf_u.size());
            emu.write_region(16, 0, buf_d.data(), buf_d.size());

            // Split into 2 waves to verify act_row_base + external buffer byte estimator + finalize_in_workers!
            const size_t split_b = std::max<size_t>(1u, route.buckets.size() / 2u);
            for (int w = 0; w < 2; ++w) {
                LatentMoePrefillConfig wpc = pc;
                wpc.bucket_begin = (w == 0) ? 0u : split_b;
                wpc.bucket_end = (w == 0) ? split_b : route.buckets.size();
                if (wpc.bucket_begin >= wpc.bucket_end) continue;
                wpc.act_row_base = route.buckets[wpc.bucket_begin].row_offset;
                wpc.emit_stage1_gather = false;
                wpc.emit_stage3_scatter = (w == 1);

                std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
                estimate_latent_moe_prefill_bytes(wpc, route, bdc_cap, gdma_cap, 4u);
                std::array<std::vector<uint8_t>, kCoreNum> ext_bdc, ext_gdma;
                MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
                for (uint32_t c = 0; c < kCoreNum; ++c) {
                    ext_bdc[c].resize(bdc_cap[c]);
                    ext_gdma[c].resize(gdma_cap[c]);
                    cmd.core(c).bind_external_buffers(ext_bdc[c].data(), bdc_cap[c],
                                                      ext_gdma[c].data(), gdma_cap[c]);
                }
                uint16_t msg = 0x18;
                emit_latent_moe_prefill_4core(cmd, wpc, route, msg, /*finalize_in_workers=*/true);
                auto vr = verify_cmd_buffer(cmd);
                if (!vr.ok) std::printf("  [G2-FAIL] prefill_zb w=%d: %s\n", w, vr.errors[0].c_str());
                ASSERT_TRUE(vr.ok);
                auto er = emu.execute(cmd, true);
                if (!er.ok) std::printf("  [EMU-FAIL] prefill_zb w=%d: %s\n", w, er.error.c_str());
                ASSERT_TRUE(er.ok);
            }

            std::vector<uint16_t> got(M * L);
            emu.read_region(4, pc.offset_latent_out, got.data(), got.size() * 2u);
            check_cos(ref, from_bf16(got), 0.999, want_lm ? "prefill_zb_2wave_lm" : "prefill_zb_2wave");
        }
    }
}

TEST_CASE(g3_emu_bf16_s2s_2d_lmem_tag31_and_indexer_prefill) {
    // Regression for Linear HC 2D strided BF16 copy via Core 0 LMEM (S2L -> L2S):
    //   1) Bare 0u LMEM addresses lack Tag 31 and must be rejected by G2 strict verifier & G3 emulator.
    //   2) Tagged make_lmem_dma_addr(0u) passes G2/G3 with S2L dst Tag==31, L2S src Tag==31,
    //      zero Tag-0 accesses, and LMEM capacity <= kLaneSize.
    //   3) Multi-row non-16-aligned projection cropping (M>1, N not multiple of 16) and Direct
    //      Indexer K prefill writes (contiguous + multi-run scattered) match reference 100% bit-exact.
    auto emit_2d_copy = [](MultiCoreCmdBuffer& cmd, uint32_t rows, uint32_t cols,
                           uint32_t src_stride, uint32_t dst_stride,
                           uint8_t src_tag, uint64_t src_off,
                           uint8_t dst_tag, uint64_t dst_off,
                           uint16_t& msg, bool use_lmem_tag) {
        if (rows == 0 || cols == 0) return;
        const uint32_t w_eu = align_up(cols, kEuBytes / 2u);
        ASSERT_TRUE(static_cast<uint64_t>(w_eu) * 2ULL <= kLaneSize);
        const uint32_t max_slices = kLaneSize / (w_eu * 2u);
        const uint32_t max_rows_u16 = (UINT16_MAX / kNpuNum) * kNpuNum;
        const uint32_t tile_rows = std::min<uint32_t>(rows, std::min<uint32_t>(max_slices * kNpuNum, max_rows_u16));
        auto& st = cmd.core(0);
        const uint64_t lmem_addr = use_lmem_tag ? make_lmem_dma_addr(0u) : 0ULL;
        for (uint32_t r0 = 0; r0 < rows; r0 += tile_rows) {
            const uint32_t tr = std::min(tile_rows, rows - r0);
            const uint32_t n_slices = div_up(tr, kNpuNum);
            ASSERT_TRUE(static_cast<uint64_t>(n_slices) * w_eu * 2ULL <= kLaneSize);
            const uint64_t s_off = src_off + static_cast<uint64_t>(r0) * src_stride * 2ULL;
            const uint64_t d_off = dst_off + static_cast<uint64_t>(r0) * dst_stride * 2ULL;

            DmaTensorDesc s2l;
            s2l.stride_enable = 1;
            s2l.src_data_format = DmaFormat::Bf16;
            s2l.src_nsize = 1;
            s2l.src_csize = static_cast<uint16_t>(tr);
            s2l.src_hsize = 1;
            s2l.src_wsize = static_cast<uint16_t>(cols);
            s2l.src_nstride = tr * src_stride;
            s2l.src_cstride = src_stride;
            s2l.src_hstride = src_stride;
            s2l.src_wstride = 1;
            s2l.dst_nsize = 1;
            s2l.dst_csize = static_cast<uint16_t>(tr);
            s2l.dst_hsize = 1;
            s2l.dst_wsize = static_cast<uint16_t>(cols);
            s2l.dst_nstride = n_slices * w_eu;
            s2l.dst_cstride = w_eu;
            s2l.dst_hstride = w_eu;
            s2l.dst_wstride = 1;
            s2l.src_addr = make_tagged_addr(src_tag, s_off);
            s2l.dst_addr = lmem_addr;
            st.emit_dma_tensor(s2l);

            DmaTensorDesc l2s;
            l2s.stride_enable = 1;
            l2s.src_data_format = DmaFormat::Bf16;
            l2s.src_nsize = 1;
            l2s.src_csize = static_cast<uint16_t>(tr);
            l2s.src_hsize = 1;
            l2s.src_wsize = static_cast<uint16_t>(cols);
            l2s.src_nstride = n_slices * w_eu;
            l2s.src_cstride = w_eu;
            l2s.src_hstride = w_eu;
            l2s.src_wstride = 1;
            l2s.dst_nsize = 1;
            l2s.dst_csize = static_cast<uint16_t>(tr);
            l2s.dst_hsize = 1;
            l2s.dst_wsize = static_cast<uint16_t>(cols);
            l2s.dst_nstride = tr * dst_stride;
            l2s.dst_cstride = dst_stride;
            l2s.dst_hstride = dst_stride;
            l2s.dst_wstride = 1;
            l2s.src_addr = lmem_addr;
            l2s.dst_addr = make_tagged_addr(dst_tag, d_off);
            st.emit_dma_tensor(l2s);
        }
        cmd.emit_all_cores_barrier(msg++);
    };

    // 1. Negative check: bare 0u (missing LMEM Tag 31) must be rejected by strict verifier & emulator
    {
        MultiCoreCmdBuffer bad_cmd(CoreTopology{0, 4, true});
        uint16_t msg = 0x18;
        emit_2d_copy(bad_cmd, 4u, 4u, 16u, 4u, 4u, 0ULL, 4u, 256ULL, msg, /*use_lmem_tag=*/false);
        bad_cmd.finalize();
        VerifyOptions vopts;
        vopts.strict_bindings = true;
        std::vector<TensorBinding> binds = {{0x100000ULL, make_tagged_addr(4u, 0ULL), 4096u}};
        auto vrep = verify_cmd_buffer(bad_cmd, binds, vopts);
        ASSERT_TRUE(!vrep.ok);
        IsaEmulator emu;
        emu.alloc_region(4u, 4096u);
        auto er = emu.execute(bad_cmd, true);
        ASSERT_TRUE(!er.ok);
    }

    // 2. Positive multi-row non-16-aligned projection crop across 1/2/4 cores
    DetRng rng(0xBADC0FFEE1234ULL);
    struct CropCase { uint32_t M; uint32_t N; };
    const std::vector<CropCase> crop_cases = {{2u, 4u}, {4u, 4u}, {4u, 12u}, {17u, 7u}, {37u, 20u}, {19u, 33u}};
    for (const auto& cc : crop_cases) {
        const uint32_t N_pad = align_up(cc.N, 16u);
        std::vector<uint16_t> src_pad(static_cast<size_t>(cc.M) * N_pad, 0x7FC0u);
        std::vector<uint16_t> ref_crop(static_cast<size_t>(cc.M) * cc.N, 0u);
        for (uint32_t r = 0; r < cc.M; ++r) {
            for (uint32_t c = 0; c < cc.N; ++c) {
                const uint16_t v = f32_to_bf16(rng.uniform_f32(-3.0f, 3.0f));
                src_pad[static_cast<size_t>(r) * N_pad + c] = v;
                ref_crop[static_cast<size_t>(r) * cc.N + c] = v;
            }
            for (uint32_t c = cc.N; c < N_pad; ++c) {
                src_pad[static_cast<size_t>(r) * N_pad + c] = f32_to_bf16((c & 1u) ? -512.0f : 512.0f);
            }
        }

        const uint64_t off_src = 0ULL;
        const uint64_t off_dst = align_up_sz(src_pad.size() * 2u, 256u);
        const size_t total_b = static_cast<size_t>(off_dst) + align_up_sz(ref_crop.size() * 2u, 256u);

        for (uint32_t nc : {1u, 2u, 4u}) {
            MultiCoreCmdBuffer cmd(CoreTopology{0, nc, true});
            uint16_t msg = 0x18;
            emit_2d_copy(cmd, cc.M, cc.N, N_pad, cc.N, 4u, off_src, 4u, off_dst, msg, /*use_lmem_tag=*/true);
            cmd.finalize();

            VerifyOptions vopts;
            vopts.strict_bindings = true;
            std::vector<TensorBinding> binds = {{0x200000ULL, make_tagged_addr(4u, 0ULL), static_cast<uint32_t>(total_b)}};
            auto vrep = verify_cmd_buffer(cmd, binds, vopts);
            ASSERT_TRUE(vrep.ok);

            std::vector<DecodedGdma> gcmds;
            std::string derr;
            ASSERT_TRUE(decode_gdma_stream(cmd.core(0).gdma_data(), cmd.core(0).gdma_size(), gcmds, &derr));
            uint32_t tensor_pairs = 0;
            for (const auto& g : gcmds) {
                if (g.kind != GdmaKind::Tensor) continue;
                const auto& d = g.tensor;
                ASSERT_TRUE(extract_tag(d.src_addr) != 0u);
                ASSERT_TRUE(extract_tag(d.dst_addr) != 0u);
                if (extract_tag(d.src_addr) == 4u) {
                    ASSERT_EQ(extract_tag(d.dst_addr), kTagLocalMem);
                    ASSERT_EQ(extract_offset(d.dst_addr), 0ULL);
                } else {
                    ASSERT_EQ(extract_tag(d.src_addr), kTagLocalMem);
                    ASSERT_EQ(extract_offset(d.src_addr), 0ULL);
                    ASSERT_EQ(extract_tag(d.dst_addr), 4u);
                    tensor_pairs++;
                }
            }
            ASSERT_TRUE(tensor_pairs >= 1u);

            IsaEmulator emu;
            emu.alloc_region(4u, total_b + 256u);
            emu.write_region(4u, off_src, src_pad.data(), src_pad.size() * 2u);
            ASSERT_TRUE(emu.execute(cmd, true).ok);

            std::vector<uint16_t> got(ref_crop.size(), 0u);
            emu.read_region(4u, off_dst, got.data(), got.size() * 2u);
            ASSERT_TRUE(got == ref_crop);
        }
    }

    // 3. Direct Indexer K prefill writes (contiguous shifted write + scattered multi-run write)
    for (uint32_t idx_hd : {64u, 128u}) {
        const uint32_t M = 17u;
        const uint32_t max_seq = 64u;
        auto idx_k = to_bf16(rand_f32(rng, static_cast<size_t>(M) * idx_hd, -2.0f, 2.0f));
        const uint16_t sentinel = f32_to_bf16(-123.5f);
        std::vector<uint16_t> cache_init(static_cast<size_t>(max_seq) * idx_hd, sentinel);
        auto cache_ref = cache_init;

        // Multi-run scatter: rows [0..5) -> cells [3..8), rows [5..17) -> cells [20..32)
        const std::vector<std::pair<uint32_t, std::pair<uint32_t, uint32_t>>> runs = {
            {0u, {5u, 3u}}, {5u, {12u, 20u}}
        };
        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        uint16_t msg = 0x18;
        for (const auto& rn : runs) {
            const uint32_t tok0 = rn.first, len = rn.second.first, cell0 = rn.second.second;
            emit_2d_copy(cmd, len, idx_hd, idx_hd, idx_hd,
                         4u, static_cast<uint64_t>(tok0) * idx_hd * 2ULL,
                         12u, static_cast<uint64_t>(cell0) * idx_hd * 2ULL,
                         msg, /*use_lmem_tag=*/true);
            for (uint32_t i = 0; i < len; ++i) {
                std::memcpy(cache_ref.data() + static_cast<size_t>(cell0 + i) * idx_hd,
                            idx_k.data() + static_cast<size_t>(tok0 + i) * idx_hd,
                            idx_hd * sizeof(uint16_t));
            }
        }
        cmd.finalize();
        VerifyOptions vopts;
        vopts.strict_bindings = true;
        std::vector<TensorBinding> binds = {
            {0x300000ULL, make_tagged_addr(4u, 0ULL), static_cast<uint32_t>(idx_k.size() * 2u)},
            {0x400000ULL, make_tagged_addr(12u, 0ULL), static_cast<uint32_t>(cache_init.size() * 2u)},
        };
        ASSERT_TRUE(verify_cmd_buffer(cmd, binds, vopts).ok);

        IsaEmulator emu;
        emu.alloc_region(4u, idx_k.size() * 2u + 256u);
        emu.alloc_region(12u, cache_init.size() * 2u + 256u);
        emu.write_region(4u, 0ULL, idx_k.data(), idx_k.size() * 2u);
        emu.write_region(12u, 0ULL, cache_init.data(), cache_init.size() * 2u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);

        std::vector<uint16_t> cache_got(cache_init.size(), 0u);
        emu.read_region(12u, 0ULL, cache_got.data(), cache_got.size() * 2u);
        ASSERT_TRUE(cache_got == cache_ref);
    }
}

TEST_CASE(g3_emu_gdp_core_shared_subchunk_parity) {
    // Regression for layer-agnostic shared GDP core with per-I/O tag overrides and sub-chunking:
    //   Compile ONE shared gdp_core(sub_M=32) program and run it twice consecutively with shifted
    //   I/O tag bases to process M=64 tokens; output and final conv/rec states must match a single
    //   M=64 call 100% bit-for-bit across 1/2/4 cores (even with NaN-poisoned scratch!).
    DetRng rng(0x55AB12349876CDEFULL);
    const uint32_t M = 64u, sub_M = 32u;
    const uint32_t H = 4u, D = 16u, V = 16u, R = 2u, K = 4u;
    const uint32_t q_dim = H * D;
    const uint32_t k_dim = R * H * D;
    const uint32_t v_dim = R * H * V;
    const uint32_t g_dim = H * V;
    const uint32_t conv_ch = q_dim + k_dim + v_dim;

    auto q_in = to_bf16(rand_f32(rng, static_cast<size_t>(M) * q_dim, -0.8f, 0.8f));
    auto k_in = to_bf16(rand_f32(rng, static_cast<size_t>(M) * k_dim, -0.8f, 0.8f));
    auto v_in = to_bf16(rand_f32(rng, static_cast<size_t>(M) * v_dim, -0.8f, 0.8f));
    auto g_out = to_bf16(rand_f32(rng, static_cast<size_t>(M) * g_dim, -0.8f, 0.8f));
    auto alpha = to_bf16(rand_f32(rng, static_cast<size_t>(M) * H, -0.5f, 0.5f));
    auto beta = to_bf16(rand_f32(rng, static_cast<size_t>(M) * R * H, -0.5f, 0.5f));
    auto conv_w = rand_f32(rng, static_cast<size_t>(K) * conv_ch, -0.4f, 0.4f);
    auto ssm_a = rand_f32(rng, H, -1.2f, -0.1f);
    auto dt_b = rand_f32(rng, H, -0.3f, 0.3f);
    auto ssm_norm = rand_f32(rng, static_cast<size_t>(H) * V, 0.5f, 1.5f);
    auto conv_st_init = rand_f32(rng, static_cast<size_t>(K) * conv_ch, -0.5f, 0.5f);
    auto rec_st_init = rand_f32(rng, static_cast<size_t>(H) * D * V, -0.3f, 0.3f);

    std::vector<uint8_t> wy_const;
    fill_gdn_wy_constants(wy_const, kGdnWyChunkSize);

    // Pack contiguous aux block (conv_w, ssm_a, dt_b, ssm_norm)
    const size_t conv_b = align_up_sz(conv_w.size() * 4u, 256u);
    const size_t ssm_a_b = align_up_sz(ssm_a.size() * 4u, 256u);
    const size_t dt_b_b = align_up_sz(dt_b.size() * 4u, 256u);
    const size_t norm_b = align_up_sz(ssm_norm.size() * 4u, 256u);
    std::vector<uint8_t> aux_blob(conv_b + ssm_a_b + dt_b_b + norm_b, 0u);
    std::memcpy(aux_blob.data(), conv_w.data(), conv_w.size() * 4u);
    std::memcpy(aux_blob.data() + conv_b, ssm_a.data(), ssm_a.size() * 4u);
    std::memcpy(aux_blob.data() + conv_b + ssm_a_b, dt_b.data(), dt_b.size() * 4u);
    std::memcpy(aux_blob.data() + conv_b + ssm_a_b + dt_b_b, ssm_norm.data(), ssm_norm.size() * 4u);

    auto run_single = [&](uint32_t nc) {
        GdpCoreConfig gc;
        gc.M = M;
        gc.n_seqs = 1u;
        gc.num_heads = H;
        gc.head_k_dim = D;
        gc.head_v_dim = V;
        gc.r_steps = R;
        gc.conv_kernel = K;
        gc.has_decay_clamp = true;
        gc.decay_min = -2.0f;
        gc.use_chunkwise_wy = true;
        gc.tag_act = 4u;
        gc.tag_conv_w = 13u;
        gc.tag_ssm_a = 13u;
        gc.tag_dt_bias = 13u;
        gc.tag_ssm_norm = 13u;
        gc.offset_conv_w = 0u;
        gc.offset_ssm_a = conv_b;
        gc.offset_dt_bias = conv_b + ssm_a_b;
        gc.offset_ssm_norm = conv_b + ssm_a_b + dt_b_b;
        gc.tag_conv_state = 14u;
        gc.tag_rec_state = 15u;
        gc.rec_head_stride_bytes = static_cast<uint64_t>(D) * V * 4u;

        uint64_t off = 0;
        auto alloc = [&](size_t bytes) { uint64_t r = off; off += align_up_sz(bytes, 256u); return r; };
        gc.offset_q_in = alloc(q_in.size() * 2u);
        gc.offset_k_in = alloc(k_in.size() * 2u);
        gc.offset_v_in = alloc(v_in.size() * 2u);
        gc.offset_g_out = alloc(g_out.size() * 2u);
        gc.offset_alpha = alloc(alpha.size() * 2u);
        gc.offset_beta = alloc(beta.size() * 2u);
        gc.offset_out = alloc(static_cast<size_t>(M) * g_dim * 2u);
        gc.offset_wy_const = alloc(wy_const.size());
        const size_t core_cbuf = align_up_sz(static_cast<size_t>(3u + M) * D * 2u, 256u);
        gc.offset_conv_buf = alloc(static_cast<size_t>(kCoreNum) * core_cbuf);
        gc.offset_q_act = alloc(static_cast<size_t>(H) * M * std::max<size_t>(4u, static_cast<size_t>(R) * 2u) * D);
        gc.offset_k_act = alloc(static_cast<size_t>(H) * M * R * D * 4u);
        gc.offset_v_act = alloc(static_cast<size_t>(H) * M * R * V * 4u);
        gc.offset_g_buf = alloc(static_cast<size_t>(H) * M * R * 4u);
        gc.offset_beta_buf = alloc(static_cast<size_t>(H) * M * R * 4u);
        gc.offset_o_buf = alloc(static_cast<size_t>(H) * M * R * V * 4u);

        MultiCoreCmdBuffer cmd(CoreTopology{0, nc, true});
        emit_gdp_core_4core(cmd, gc);
        cmd.finalize();

        IsaEmulator emu;
        emu.alloc_region(4u, static_cast<size_t>(off) + 256u);
        emu.alloc_region(13u, aux_blob.size() + 256u);
        emu.alloc_region(14u, conv_st_init.size() * 4u + 256u);
        emu.alloc_region(15u, rec_st_init.size() * 4u + 256u);
        emu.write_region(4u, gc.offset_q_in, q_in.data(), q_in.size() * 2u);
        emu.write_region(4u, gc.offset_k_in, k_in.data(), k_in.size() * 2u);
        emu.write_region(4u, gc.offset_v_in, v_in.data(), v_in.size() * 2u);
        emu.write_region(4u, gc.offset_g_out, g_out.data(), g_out.size() * 2u);
        emu.write_region(4u, gc.offset_alpha, alpha.data(), alpha.size() * 2u);
        emu.write_region(4u, gc.offset_beta, beta.data(), beta.size() * 2u);
        emu.write_region(4u, gc.offset_wy_const, wy_const.data(), wy_const.size());
        emu.write_region(13u, 0u, aux_blob.data(), aux_blob.size());
        emu.write_region(14u, 0u, conv_st_init.data(), conv_st_init.size() * 4u);
        emu.write_region(15u, 0u, rec_st_init.data(), rec_st_init.size() * 4u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);

        std::vector<uint16_t> out(static_cast<size_t>(M) * g_dim);
        std::vector<float> cst(conv_st_init.size());
        std::vector<float> rst(rec_st_init.size());
        emu.read_region(4u, gc.offset_out, out.data(), out.size() * 2u);
        emu.read_region(14u, 0u, cst.data(), cst.size() * 4u);
        emu.read_region(15u, 0u, rst.data(), rst.size() * 4u);
        return std::make_tuple(std::move(out), std::move(cst), std::move(rst));
    };

    const auto [ref_out, ref_cst, ref_rst] = run_single(4u);

    for (uint32_t nc : {1u, 2u, 4u}) {
        // Build ONE shared sub_M=32 program using per-I/O tags 16..23 + scratch tag 4
        GdpCoreConfig gc;
        gc.M = sub_M;
        gc.n_seqs = 1u;
        gc.num_heads = H;
        gc.head_k_dim = D;
        gc.head_v_dim = V;
        gc.r_steps = R;
        gc.conv_kernel = K;
        gc.has_decay_clamp = true;
        gc.decay_min = -2.0f;
        gc.use_chunkwise_wy = true;
        gc.tag_act = 4u;
        gc.tag_q_in = 16u;
        gc.tag_k_in = 17u;
        gc.tag_v_in = 18u;
        gc.tag_g_out = 19u;
        gc.tag_alpha = 20u;
        gc.tag_beta = 21u;
        gc.tag_out = 22u;
        gc.tag_wy_const = 23u;
        gc.tag_conv_w = 13u;
        gc.tag_ssm_a = 13u;
        gc.tag_dt_bias = 13u;
        gc.tag_ssm_norm = 13u;
        gc.offset_conv_w = 0u;
        gc.offset_ssm_a = conv_b;
        gc.offset_dt_bias = conv_b + ssm_a_b;
        gc.offset_ssm_norm = conv_b + ssm_a_b + dt_b_b;
        gc.tag_conv_state = 14u;
        gc.tag_rec_state = 15u;
        gc.rec_head_stride_bytes = static_cast<uint64_t>(D) * V * 4u;

        uint64_t sc_off = 0;
        auto salloc = [&](size_t bytes) { uint64_t r = sc_off; sc_off += align_up_sz(bytes, 256u); return r; };
        const size_t core_cbuf = align_up_sz(static_cast<size_t>(3u + sub_M) * D * 2u, 256u);
        gc.offset_conv_buf = salloc(static_cast<size_t>(kCoreNum) * core_cbuf);
        gc.offset_q_act = salloc(static_cast<size_t>(H) * sub_M * std::max<size_t>(4u, static_cast<size_t>(R) * 2u) * D);
        gc.offset_k_act = salloc(static_cast<size_t>(H) * sub_M * R * D * 4u);
        gc.offset_v_act = salloc(static_cast<size_t>(H) * sub_M * R * V * 4u);
        gc.offset_g_buf = salloc(static_cast<size_t>(H) * sub_M * R * 4u);
        gc.offset_beta_buf = salloc(static_cast<size_t>(H) * sub_M * R * 4u);
        gc.offset_o_buf = salloc(static_cast<size_t>(H) * sub_M * R * V * 4u);

        MultiCoreCmdBuffer cmd(CoreTopology{0, nc, true});
        emit_gdp_core_4core(cmd, gc);
        cmd.finalize();

        // G2 strict verifier must accept all separate I/O tags 16..23
        VerifyOptions vopts;
        vopts.strict_bindings = true;
        std::vector<TensorBinding> binds = {
            {0x100000ULL, make_tagged_addr(4u, 0ULL), static_cast<uint32_t>(sc_off)},
            {0x200000ULL, make_tagged_addr(13u, 0ULL), static_cast<uint32_t>(aux_blob.size())},
            {0x300000ULL, make_tagged_addr(14u, 0ULL), static_cast<uint32_t>(conv_st_init.size() * 4u)},
            {0x400000ULL, make_tagged_addr(15u, 0ULL), static_cast<uint32_t>(rec_st_init.size() * 4u)},
            {0x500000ULL, make_tagged_addr(16u, 0ULL), static_cast<uint32_t>(sub_M * q_dim * 2u)},
            {0x600000ULL, make_tagged_addr(17u, 0ULL), static_cast<uint32_t>(sub_M * k_dim * 2u)},
            {0x700000ULL, make_tagged_addr(18u, 0ULL), static_cast<uint32_t>(sub_M * v_dim * 2u)},
            {0x800000ULL, make_tagged_addr(19u, 0ULL), static_cast<uint32_t>(sub_M * g_dim * 2u)},
            {0x900000ULL, make_tagged_addr(20u, 0ULL), static_cast<uint32_t>(sub_M * H * 2u)},
            {0xA00000ULL, make_tagged_addr(21u, 0ULL), static_cast<uint32_t>(sub_M * R * H * 2u)},
            {0xB00000ULL, make_tagged_addr(22u, 0ULL), static_cast<uint32_t>(sub_M * g_dim * 2u)},
            {0xC00000ULL, make_tagged_addr(23u, 0ULL), static_cast<uint32_t>(wy_const.size())},
        };
        ASSERT_TRUE(verify_cmd_buffer(cmd, binds, vopts).ok);

        // Execute TWO consecutive sub-chunks reusing the SAME program with NaN-poisoned scratch
        IsaEmulator emu;
        emu.alloc_region(4u, static_cast<size_t>(sc_off) + 256u);
        emu.alloc_region(13u, aux_blob.size() + 256u);
        emu.alloc_region(14u, conv_st_init.size() * 4u + 256u);
        emu.alloc_region(15u, rec_st_init.size() * 4u + 256u);
        emu.alloc_region(16u, sub_M * q_dim * 2u + 256u);
        emu.alloc_region(17u, sub_M * k_dim * 2u + 256u);
        emu.alloc_region(18u, sub_M * v_dim * 2u + 256u);
        emu.alloc_region(19u, sub_M * g_dim * 2u + 256u);
        emu.alloc_region(20u, sub_M * H * 2u + 256u);
        emu.alloc_region(21u, sub_M * R * H * 2u + 256u);
        emu.alloc_region(22u, sub_M * g_dim * 2u + 256u);
        emu.alloc_region(23u, wy_const.size() + 256u);
        emu.write_region(13u, 0u, aux_blob.data(), aux_blob.size());
        emu.write_region(14u, 0u, conv_st_init.data(), conv_st_init.size() * 4u);
        emu.write_region(15u, 0u, rec_st_init.data(), rec_st_init.size() * 4u);
        emu.write_region(23u, 0u, wy_const.data(), wy_const.size());

        std::vector<uint32_t> nan_poison(static_cast<size_t>(sc_off) / 4u, 0x7FC01234u);
        std::vector<uint16_t> got_out(static_cast<size_t>(M) * g_dim, 0u);
        for (uint32_t s = 0; s < 2u; ++s) {
            const uint32_t r0 = s * sub_M;
            emu.write_region(4u, 0u, nan_poison.data(), nan_poison.size() * 4u);
            emu.write_region(16u, 0u, q_in.data() + static_cast<size_t>(r0) * q_dim, sub_M * q_dim * 2u);
            emu.write_region(17u, 0u, k_in.data() + static_cast<size_t>(r0) * k_dim, sub_M * k_dim * 2u);
            emu.write_region(18u, 0u, v_in.data() + static_cast<size_t>(r0) * v_dim, sub_M * v_dim * 2u);
            emu.write_region(19u, 0u, g_out.data() + static_cast<size_t>(r0) * g_dim, sub_M * g_dim * 2u);
            emu.write_region(20u, 0u, alpha.data() + static_cast<size_t>(r0) * H, sub_M * H * 2u);
            emu.write_region(21u, 0u, beta.data() + static_cast<size_t>(r0) * R * H, sub_M * R * H * 2u);
            ASSERT_TRUE(emu.execute(cmd, true).ok);
            emu.read_region(22u, 0u, got_out.data() + static_cast<size_t>(r0) * g_dim, sub_M * g_dim * 2u);
        }
        std::vector<float> got_cst(conv_st_init.size());
        std::vector<float> got_rst(rec_st_init.size());
        emu.read_region(14u, 0u, got_cst.data(), got_cst.size() * 4u);
        emu.read_region(15u, 0u, got_rst.data(), got_rst.size() * 4u);

        ASSERT_TRUE(got_out == ref_out);
        ASSERT_TRUE(got_cst == ref_cst);
        ASSERT_TRUE(got_rst == ref_rst);
    }
}

TEST_CASE(g3_emu_indexer_topk_mask_prefill_onchip) {
    // Regression for 4-core on-chip exact Top-K prefill mask generator:
    //   Covers non-multiple-of-16 M=37, positive/negative/-0.0f/+0.0f scores, huge dynamic range,
    //   dense ties at the Top-K threshold (exact smallest-index tie-breaker), n_valid <= top_k rows,
    //   and NaN-poisoned scores at masked positions (base_mask == -1e9f) across 1/2/4 cores.
    DetRng rng(0x13572468ACE0BDF1ULL);
    const uint32_t M = 37u;
    const uint32_t W = 512u;
    const uint32_t top_k = 128u;

    std::vector<float> scores(static_cast<size_t>(M) * W, 0.0f);
    std::vector<float> base_mask(static_cast<size_t>(M) * W, -1e9f);
    std::vector<float> ref_mask(static_cast<size_t>(M) * W, -1e9f);
    std::vector<uint32_t> iota1(W);
    for (uint32_t c = 0; c < W; ++c) iota1[c] = c + 1u;

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (uint32_t m = 0; m < M; ++m) {
        // Vary valid prefix length across n_valid < top_k, == top_k, == top_k+1, and == W
        uint32_t n_valid = W;
        if (m == 0) n_valid = 64u;
        else if (m == 1) n_valid = top_k;
        else if (m == 2) n_valid = top_k + 1u;
        else if (m == 3) n_valid = top_k + 17u;
        else if (m < 10) n_valid = top_k + m * 31u;
        n_valid = std::min(n_valid, W);

        for (uint32_t c = 0; c < W; ++c) {
            const size_t idx = static_cast<size_t>(m) * W + c;
            if (c < n_valid) {
                base_mask[idx] = 0.0f;
                if (m == 4) {
                    // Dense ties at +0.0f / -0.0f around threshold
                    scores[idx] = (c % 5u == 0u) ? rng.uniform_f32(0.1f, 10.0f)
                                                 : ((c & 1u) ? -0.0f : 0.0f);
                } else if (m == 5) {
                    // All negative with ties at -3.5f
                    scores[idx] = (c % 3u == 0u) ? -3.5f : rng.uniform_f32(-1e5f, -0.01f);
                } else if (m == 6) {
                    // Extreme dynamic range [-1e6, +1e6]
                    scores[idx] = (c % 7u == 0u) ? 1e6f : ((c % 7u == 1u) ? -1e6f : rng.uniform_f32(-1e-3f, 1e-3f));
                } else {
                    scores[idx] = rng.uniform_f32(-20.0f, 50.0f);
                }
            } else {
                base_mask[idx] = -1e9f;
                // Poison masked slots with NaN or +Inf to verify poison guard
                scores[idx] = (c & 1u) ? qnan : 1e30f;
            }
        }

        // Exact CPU reference: keep top_k valid entries (descending score, tie-break smallest index)
        std::vector<uint32_t> order(n_valid);
        for (uint32_t c = 0; c < n_valid; ++c) order[c] = c;
        const float* sc_row = scores.data() + static_cast<size_t>(m) * W;
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return sc_row[a] > sc_row[b];
        });
        const uint32_t keep_n = std::min(n_valid, top_k);
        for (uint32_t i = 0; i < keep_n; ++i) {
            ref_mask[static_cast<size_t>(m) * W + order[i]] = 0.0f;
        }
    }

    IndexerTopKMaskPrefillConfig cfg;
    cfg.M = M;
    cfg.kv_bucket = W;
    cfg.top_k = top_k;
    cfg.tag_scores = 19u;
    cfg.tag_base_mask = 20u;
    cfg.tag_out_mask = 10u;
    cfg.tag_aux = 13u;

    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer cmd(CoreTopology{0, nc, true});
        const uint32_t lmem_used = emit_indexer_topk_mask_prefill_4core(cmd, cfg);
        ASSERT_TRUE(lmem_used <= kLaneSize);
        cmd.finalize();

        VerifyOptions vopts;
        vopts.strict_bindings = true;
        std::vector<TensorBinding> binds = {
            {0x100000ULL, make_tagged_addr(19u, 0ULL), static_cast<uint32_t>(scores.size() * 4u)},
            {0x200000ULL, make_tagged_addr(20u, 0ULL), static_cast<uint32_t>(base_mask.size() * 4u)},
            {0x300000ULL, make_tagged_addr(10u, 0ULL), static_cast<uint32_t>(ref_mask.size() * 4u)},
            {0x400000ULL, make_tagged_addr(13u, 0ULL), static_cast<uint32_t>(iota1.size() * 4u)},
        };
        ASSERT_TRUE(verify_cmd_buffer(cmd, binds, vopts).ok);

        IsaEmulator emu;
        emu.alloc_region(19u, scores.size() * 4u + 256u);
        emu.alloc_region(20u, base_mask.size() * 4u + 256u);
        emu.alloc_region(10u, ref_mask.size() * 4u + 256u);
        emu.alloc_region(13u, iota1.size() * 4u + 256u);
        emu.write_region(19u, 0u, scores.data(), scores.size() * 4u);
        emu.write_region(20u, 0u, base_mask.data(), base_mask.size() * 4u);
        emu.write_region(13u, 0u, iota1.data(), iota1.size() * 4u);
        // Poison output buffer before execution
        std::vector<uint32_t> out_poison(ref_mask.size(), 0x7FC0DEADu);
        emu.write_region(10u, 0u, out_poison.data(), out_poison.size() * 4u);

        ASSERT_TRUE(emu.execute(cmd, true).ok);
        std::vector<float> got_mask(ref_mask.size(), 0.0f);
        emu.read_region(10u, 0u, got_mask.data(), got_mask.size() * 4u);
        ASSERT_TRUE(std::memcmp(got_mask.data(), ref_mask.data(), ref_mask.size() * sizeof(float)) == 0);
    }
}

TEST_CASE(g3_emu_upgraded_tiles_and_ub2048_plan_cache_budget) {
    // 1. Numerical parity at upgraded tile sizes:
    //    - emit_linear_hc_write_4core (M=200 hitting tm=192 + tail=8)
    //    - emit_weighted_indexer_score_4core (M=140, n_kv=544 hitting tm=128, tk=512 + tails)
    DetRng rng(0xFEEDFACE01020304ULL);
    {
        const uint32_t M = 200u, H = 64u, S = 3u;
        auto streams = rand_f32(rng, static_cast<size_t>(M) * S * H, -1.0f, 1.0f);
        auto upd = rand_f32(rng, static_cast<size_t>(M) * H, -1.0f, 1.0f);
        auto upd2 = rand_f32(rng, static_cast<size_t>(M) * H, -1.0f, 1.0f);
        LinearHcWriteConfig wc;
        wc.M = M;
        wc.hidden_size = H;
        wc.n_stream = S;
        wc.mix = {0.7f, 0.2f, 0.1f, -0.1f, 0.8f, 0.3f, 0.2f, -0.2f, 0.9f};
        wc.w_write = {0.5f, -0.3f, 0.7f};
        wc.tag_act = 4u;
        wc.has_second_update = true;
        wc.offset_streams_in = 0u;
        wc.offset_update = align_up_sz(streams.size() * 2u, 256u);
        wc.offset_update2 = wc.offset_update + align_up_sz(upd.size() * 2u, 256u);
        wc.offset_streams_out = wc.offset_update2 + align_up_sz(upd2.size() * 2u, 256u);
        const size_t total_b = static_cast<size_t>(wc.offset_streams_out) + align_up_sz(streams.size() * 2u, 256u);

        std::vector<float> ref(streams.size(), 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t s = 0; s < S; ++s) {
                for (uint32_t h = 0; h < H; ++h) {
                    float acc = wc.w_write[s] * (upd[static_cast<size_t>(m) * H + h] +
                                                 upd2[static_cast<size_t>(m) * H + h]);
                    for (uint32_t j = 0; j < S; ++j) {
                        acc += wc.mix[s * S + j] * streams[(static_cast<size_t>(m) * S + j) * H + h];
                    }
                    ref[(static_cast<size_t>(m) * S + s) * H + h] = acc;
                }
            }
        }

        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        emit_linear_hc_write_4core(cmd, wc);
        cmd.finalize();
        IsaEmulator emu;
        emu.alloc_region(4u, total_b + 256u);
        auto st_bf = to_bf16(streams), u1_bf = to_bf16(upd), u2_bf = to_bf16(upd2);
        emu.write_region(4u, wc.offset_streams_in, st_bf.data(), st_bf.size() * 2u);
        emu.write_region(4u, wc.offset_update, u1_bf.data(), u1_bf.size() * 2u);
        emu.write_region(4u, wc.offset_update2, u2_bf.data(), u2_bf.size() * 2u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);
        std::vector<uint16_t> got_bf(streams.size());
        emu.read_region(4u, wc.offset_streams_out, got_bf.data(), got_bf.size() * 2u);
        check_cos(ref, from_bf16(got_bf), 0.9995, "hc_write_tm192_tail8");
    }

    {
        const uint32_t M = 140u, n_kv = 544u, nh = 4u, hd = 32u;
        const float w_scale = 0.125f;
        auto q_f = rand_f32(rng, static_cast<size_t>(M) * nh * hd, -0.6f, 0.6f);
        auto w_f = rand_f32(rng, static_cast<size_t>(M) * nh, -0.5f, 0.5f);
        auto k_f = rand_f32(rng, static_cast<size_t>(n_kv) * hd, -0.6f, 0.6f);
        std::vector<float> mask(static_cast<size_t>(M) * n_kv, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t c = 400u + m; c < n_kv; ++c) mask[static_cast<size_t>(m) * n_kv + c] = -1e9f;
        }
        std::vector<float> ref(static_cast<size_t>(M) * n_kv, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t c = 0; c < n_kv; ++c) {
                float sum = mask[static_cast<size_t>(m) * n_kv + c];
                for (uint32_t h = 0; h < nh; ++h) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) {
                        dot += q_f[(static_cast<size_t>(m) * nh + h) * hd + d] * k_f[static_cast<size_t>(c) * hd + d];
                    }
                    if (dot > 0.0f) sum += w_f[static_cast<size_t>(m) * nh + h] * w_scale * dot;
                }
                ref[static_cast<size_t>(m) * n_kv + c] = sum;
            }
        }

        WeightedIndexerScoreConfig sc;
        sc.M = M;
        sc.n_kv = n_kv;
        sc.idx_n_heads = nh;
        sc.idx_head_dim = hd;
        sc.w_scale = w_scale;
        sc.tag_q_idx = 4u;
        sc.tag_w_idx = 4u;
        sc.offset_q_idx = 0u;
        sc.offset_w_idx = align_up_sz(q_f.size() * 2u, 256u);
        sc.tag_k_cache = 12u;
        sc.tag_mask = 20u;
        sc.tag_scores = 19u;

        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        emit_weighted_indexer_score_4core(cmd, sc);
        cmd.finalize();
        IsaEmulator emu;
        emu.alloc_region(4u, static_cast<size_t>(sc.offset_w_idx) + align_up_sz(w_f.size() * 2u, 256u) + 256u);
        emu.alloc_region(12u, k_f.size() * 2u + 256u);
        emu.alloc_region(20u, mask.size() * 4u + 256u);
        emu.alloc_region(19u, ref.size() * 4u + 256u);
        auto q_bf = to_bf16(q_f), w_bf = to_bf16(w_f), k_bf = to_bf16(k_f);
        emu.write_region(4u, sc.offset_q_idx, q_bf.data(), q_bf.size() * 2u);
        emu.write_region(4u, sc.offset_w_idx, w_bf.data(), w_bf.size() * 2u);
        emu.write_region(12u, 0u, k_bf.data(), k_bf.size() * 2u);
        emu.write_region(20u, 0u, mask.data(), mask.size() * 4u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);
        std::vector<float> got(ref.size(), 0.0f);
        emu.read_region(19u, 0u, got.data(), got.size() * 4u);
        // Check unmasked entries for high cosine similarity
        std::vector<float> ref_v, got_v;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (mask[i] > -1e4f) { ref_v.push_back(ref[i]); got_v.push_back(got[i]); }
        }
        check_cos(ref_v, got_v, 0.999, "weighted_indexer_tm128_tk512");
    }

    // 2. -ub 2048 shared plan-cache budget guard (prevents 320 MiB thrash regression):
    //    Shared gdp_core(sub_M=512) + shared weighted_indexer_score(2048, 4096) +
    //    shared indexer_topk_mask_prefill(2048, 4096) must total < 16 MiB (vs >1,050 MiB unshared!).
    auto cmd_bytes = [](const MultiCoreCmdBuffer& cmd) {
        size_t tot = 0;
        for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
            tot += cmd.core(c).bdc_size() + cmd.core(c).gdma_size();
        }
        return tot;
    };
    size_t gdp_shared_b = 0, idx_shared_b = 0;
    {
        GdpCoreConfig gc;
        gc.M = 512u;
        gc.n_seqs = 1u;
        gc.num_heads = 24u;
        gc.head_k_dim = 128u;
        gc.head_v_dim = 128u;
        gc.r_steps = 2u;
        gc.conv_kernel = 4u;
        gc.use_chunkwise_wy = true;
        gc.tag_act = 4u;
        gc.tag_q_in = 16u; gc.tag_k_in = 17u; gc.tag_v_in = 18u; gc.tag_g_out = 19u;
        gc.tag_alpha = 20u; gc.tag_beta = 21u; gc.tag_out = 22u; gc.tag_wy_const = 23u;
        gc.tag_conv_w = 13u; gc.tag_ssm_a = 13u; gc.tag_dt_bias = 13u; gc.tag_ssm_norm = 13u;
        gc.tag_conv_state = 14u; gc.tag_rec_state = 15u;
        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        emit_gdp_core_4core(cmd, gc);
        cmd.finalize();
        gdp_shared_b = cmd_bytes(cmd);
    }
    {
        WeightedIndexerScoreConfig sc;
        sc.M = 2048u;
        sc.n_kv = 4096u;
        sc.idx_n_heads = 8u;
        sc.idx_head_dim = 128u;
        sc.w_scale = 0.088388f;
        sc.tag_q_idx = 4u; sc.tag_w_idx = 4u; sc.tag_k_cache = 12u; sc.tag_mask = 20u; sc.tag_scores = 19u;
        sc.emit_end_barrier = true;
        sc.barrier_msg_id = 0x18;

        IndexerTopKMaskPrefillConfig tk;
        tk.M = 2048u;
        tk.kv_bucket = 4096u;
        tk.top_k = 2048u;
        tk.tag_scores = 19u; tk.tag_base_mask = 20u; tk.tag_out_mask = 10u; tk.tag_aux = 13u;
        tk.emit_end_barrier = true;
        tk.barrier_msg_id = 0x19;

        MultiCoreCmdBuffer cmd(CoreTopology{0, 4, true});
        emit_weighted_indexer_score_4core(cmd, sc);
        emit_indexer_topk_mask_prefill_4core(cmd, tk);
        cmd.finalize();
        idx_shared_b = cmd_bytes(cmd);
    }
    std::printf("  [budget] shared gdp_core(512)=%.2f MiB, shared idx+topk(2048x4096)=%.2f MiB\n",
                gdp_shared_b / (1024.0 * 1024.0), idx_shared_b / (1024.0 * 1024.0));
    ASSERT_TRUE(gdp_shared_b < (10u << 20));
    ASSERT_TRUE(idx_shared_b < (6u << 20));
}

int main() {
    return test_fw::run_all("test_jit_linear_hc");
}
