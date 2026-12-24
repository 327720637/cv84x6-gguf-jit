#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_linear_hc.hpp"
#include "cv84x6/jit_ops.hpp"
#include "isa_emulator.hpp"
#include "isa_verifier.hpp"
#include "test_framework.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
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
}

int main() {
    return test_fw::run_all("test_jit_linear_hc");
}
