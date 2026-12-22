#include "cv84x6/cpu_ref.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_bidir_shortconv.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"
#ifdef CV84X6_HAS_GGML_PLAN
#include "cv84x6/ggml_graph_plan.hpp"
#include "ggml.h"
#endif

#include "isa_emulator.hpp"
#include "isa_verifier.hpp"
#include "test_framework.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

using namespace cv84x6;

namespace {

struct DetRng {
    uint64_t state;
    explicit DetRng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform_f32(float lo, float hi) {
        double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

std::vector<uint16_t> f32_to_bf16_vec(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i]);
    return out;
}

std::vector<float> bf16_to_f32_vec(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
    return out;
}

std::vector<float> make_rand_f32(DetRng& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.uniform_f32(lo, hi);
    return v;
}

Dq2PackedWeight make_rand_dq2_weight(DetRng& rng, uint32_t N, uint32_t K,
                                     uint32_t bits, uint32_t gsize, uint16_t sym_zp = 0) {
    Dq2PackedWeight p;
    p.N = N;
    p.K = K;
    p.group_size = gsize;
    p.weight_bits = bits;
    p.weight_signed = false;
    p.sym_zp_bf16 = sym_zp;

    const uint32_t ng = K / gsize;
    if (bits == 4u) {
        p.weights.resize(static_cast<size_t>(N) * (K / 2u));
    } else if (bits == 8u) {
        p.weights.resize(static_cast<size_t>(N) * K);
    }
    for (auto& b : p.weights) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);

    if (sym_zp != 0) {
        p.scale_bf16.resize(static_cast<size_t>(N) * ng);
        for (auto& s : p.scale_bf16) s = f32_to_bf16(rng.uniform_f32(0.005f, 0.04f));
    } else {
        p.scale_zp.resize(static_cast<size_t>(N) * ng);
        const float zp_lo = (bits == 4u) ? 6.0f : 120.0f;
        const float zp_hi = (bits == 4u) ? 9.0f : 136.0f;
        for (auto& sz : p.scale_zp) {
            sz = pack_dq2_scale_zp(f32_to_bf16(rng.uniform_f32(0.005f, 0.03f)),
                                   f32_to_bf16(rng.uniform_f32(zp_lo, zp_hi)));
        }
    }
    return p;
}

void upload_dq2_weight(IsaEmulator& emu, uint8_t tag_w, uint64_t off_w,
                       uint8_t tag_q, uint64_t off_q, const Dq2PackedWeight& pw) {
    emu.write_region(tag_w, off_w, pw.weights.data(), pw.weights.size());
    if (pw.has_sym_scale_2b()) {
        emu.write_region(tag_q, off_q, pw.scale_bf16.data(), pw.scale_bf16.size() * sizeof(uint16_t));
    } else {
        emu.write_region(tag_q, off_q, pw.scale_zp.data(), pw.scale_zp.size() * sizeof(uint32_t));
    }
}

void pack_moe_sliced_weight(const std::vector<Dq2PackedWeight>& exps,
                            const MoeSlicedWeightLayout& sl,
                            std::vector<uint8_t>& buf) {
    buf.assign(sl.total_bytes, 0);
    for (uint32_t s = 0; s < sl.n_slices; ++s) {
        const uint32_t n0 = s * sl.slice_n;
        for (uint32_t e = 0; e < sl.n_experts; ++e) {
            const auto& pw = exps[e];
            const uint64_t w0_dst = sl.w0_base + s * sl.w0_slice_stride + e * sl.w0_exp_stride;
            std::memcpy(buf.data() + w0_dst,
                        pw.weights.data() + static_cast<size_t>(n0) * sl.p0_kb,
                        static_cast<size_t>(sl.slice_n) * sl.p0_kb);
            if (sl.p1_kb > 0) {
                const uint64_t w1_dst = sl.w1_base + s * sl.w1_slice_stride + e * sl.w1_exp_stride;
                std::memcpy(buf.data() + w1_dst,
                            pw.weights.data() + pw.plane1_byte_offset() + static_cast<size_t>(n0) * sl.p1_kb,
                            static_cast<size_t>(sl.slice_n) * sl.p1_kb);
            }
            const uint64_t q_dst = sl.q_base + s * sl.q_slice_stride + e * sl.q_exp_stride;
            if (pw.has_sym_scale_2b()) {
                std::memcpy(buf.data() + q_dst,
                            pw.scale_bf16.data() + static_cast<size_t>(n0) * sl.ng,
                            static_cast<size_t>(sl.slice_n) * sl.ng * sizeof(uint16_t));
            } else {
                std::memcpy(buf.data() + q_dst,
                            pw.scale_zp.data() + static_cast<size_t>(n0) * sl.ng,
                            static_cast<size_t>(sl.slice_n) * sl.ng * sizeof(uint32_t));
            }
        }
    }
}

void print_verify_errors(const VerifyReport& vr, const char* label) {
    std::printf("  [G2-FAIL] %s (%zu errors):\n", label, vr.errors.size());
    for (size_t i = 0; i < std::min<size_t>(vr.errors.size(), 5u); ++i) {
        std::printf("    - %s\n", vr.errors[i].c_str());
    }
}

void run_emu_checked(IsaEmulator& emu, const MultiCoreCmdBuffer& cmd, const char* label) {
    VerifyReport vr = verify_cmd_buffer(cmd);
    if (!vr.ok) print_verify_errors(vr, label);
    ASSERT_TRUE(vr.ok);
    EmuResult er = emu.execute(cmd, /*poison_lmem=*/true);
    if (!er.ok) {
        std::printf("  [G3-EMU-FAIL] %s: %s\n", label, er.error.c_str());
    }
    ASSERT_TRUE(er.ok);
}

void assert_accuracy_ok(const std::vector<float>& ref, const std::vector<float>& got,
                        double min_cos, const char* label) {
    ASSERT_EQ(ref.size(), got.size());
    AccuracyStats st = compute_accuracy(ref, got);
    if (st.nan_count != 0 || st.inf_count != 0 || st.cosine < min_cos) {
        std::printf("  [G3-FAIL] %s: cos=%.6f max_abs=%.6f mean_abs=%.6f nan=%u inf=%u\n",
                    label, st.cosine, st.max_abs_err, st.mean_abs_err, st.nan_count, st.inf_count);
    }
    ASSERT_EQ(st.nan_count, 0u);
    ASSERT_EQ(st.inf_count, 0u);
    ASSERT_TRUE(st.cosine >= min_cos);
}

void build_rope_cos_sin(uint32_t S, uint32_t rotary_dim, float freq_base,
                        std::vector<float>& cos_out, std::vector<float>& sin_out) {
    const uint32_t half = rotary_dim / 2u;
    cos_out.resize(static_cast<size_t>(S) * half);
    sin_out.resize(static_cast<size_t>(S) * half);
    for (uint32_t t = 0; t < S; ++t) {
        for (uint32_t j = 0; j < half; ++j) {
            double theta = static_cast<double>(t) /
                           std::pow(static_cast<double>(freq_base),
                                    2.0 * static_cast<double>(j) / static_cast<double>(rotary_dim));
            cos_out[static_cast<size_t>(t) * half + j] = static_cast<float>(std::cos(theta));
            sin_out[static_cast<size_t>(t) * half + j] = static_cast<float>(std::sin(theta));
        }
    }
}

void apply_head_norm_f32(float* vec, uint32_t D, BidirNormKind kind,
                         const float* w, const float* b, float eps) {
    if (kind == BidirNormKind::None) return;
    double mean = 0.0;
    if (kind == BidirNormKind::LayerNorm) {
        for (uint32_t d = 0; d < D; ++d) mean += vec[d];
        mean /= static_cast<double>(D);
    }
    double ss = 0.0;
    for (uint32_t d = 0; d < D; ++d) {
        double x = static_cast<double>(vec[d]) - mean;
        ss += x * x;
    }
    double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
    for (uint32_t d = 0; d < D; ++d) {
        double y = (static_cast<double>(vec[d]) - mean) * inv;
        if (w) y *= w[d];
        if (b) y += b[d];
        vec[d] = static_cast<float>(y);
    }
}

void apply_rope_f32(float* vec, uint32_t rotary_dim, bool interleaved,
                    const float* cos_r, const float* sin_r) {
    const uint32_t half = rotary_dim / 2u;
    if (interleaved) {
        for (uint32_t j = 0; j < half; ++j) {
            float x0 = vec[2u * j], x1 = vec[2u * j + 1u];
            vec[2u * j]      = x0 * cos_r[j] - x1 * sin_r[j];
            vec[2u * j + 1u] = x1 * cos_r[j] + x0 * sin_r[j];
        }
    } else {
        for (uint32_t j = 0; j < half; ++j) {
            float x0 = vec[j], x1 = vec[j + half];
            vec[j]        = x0 * cos_r[j] - x1 * sin_r[j];
            vec[j + half] = x1 * cos_r[j] + x0 * sin_r[j];
        }
    }
}

std::vector<float> ref_bidir_attn_full(const float* q_or_qkv, const float* k_in, const float* v_in,
                                       const float* mask_f32, uint32_t kv_bucket,
                                       const float* cos_t, const float* sin_t,
                                       const float* qw, const float* kw,
                                       const float* qb, const float* kb,
                                       const BidirAttentionConfig& cfg) {
    const uint32_t S = cfg.S;
    const uint32_t D = cfg.head_dim;
    const uint32_t q_dim = cfg.n_heads * D;
    const uint32_t kv_dim = cfg.n_kv_heads * D;
    const uint32_t qkv_dim = q_dim + 2u * kv_dim;
    const uint32_t rdim = (cfg.rotary_dim > 0) ? cfg.rotary_dim : D;
    const uint32_t half = rdim / 2u;

    std::vector<float> Q(static_cast<size_t>(S) * q_dim);
    std::vector<float> K(static_cast<size_t>(S) * kv_dim);
    std::vector<float> V(static_cast<size_t>(S) * kv_dim);

    for (uint32_t s = 0; s < S; ++s) {
        if (cfg.qkv_planar) {
            std::memcpy(Q.data() + static_cast<size_t>(s) * q_dim, q_or_qkv + static_cast<size_t>(s) * q_dim, q_dim * 4u);
            std::memcpy(K.data() + static_cast<size_t>(s) * kv_dim, k_in + static_cast<size_t>(s) * kv_dim, kv_dim * 4u);
            std::memcpy(V.data() + static_cast<size_t>(s) * kv_dim, v_in + static_cast<size_t>(s) * kv_dim, kv_dim * 4u);
        } else {
            const float* row = q_or_qkv + static_cast<size_t>(s) * qkv_dim;
            std::memcpy(Q.data() + static_cast<size_t>(s) * q_dim, row, q_dim * 4u);
            std::memcpy(K.data() + static_cast<size_t>(s) * kv_dim, row + q_dim, kv_dim * 4u);
            std::memcpy(V.data() + static_cast<size_t>(s) * kv_dim, row + q_dim + kv_dim, kv_dim * 4u);
        }
        for (uint32_t h = 0; h < cfg.n_heads; ++h) {
            float* qh = Q.data() + static_cast<size_t>(s) * q_dim + h * D;
            apply_head_norm_f32(qh, D, cfg.qk_norm, qw, cfg.qk_norm_has_bias ? qb : nullptr, cfg.qk_norm_eps);
            if (cfg.apply_rope) apply_rope_f32(qh, rdim, cfg.rope_interleaved, cos_t + s * half, sin_t + s * half);
        }
        for (uint32_t h = 0; h < cfg.n_kv_heads; ++h) {
            float* kh = K.data() + static_cast<size_t>(s) * kv_dim + h * D;
            float* vh = V.data() + static_cast<size_t>(s) * kv_dim + h * D;
            apply_head_norm_f32(kh, D, cfg.qk_norm, kw, cfg.qk_norm_has_bias ? kb : nullptr, cfg.qk_norm_eps);
            if (cfg.apply_rope) apply_rope_f32(kh, rdim, cfg.rope_interleaved, cos_t + s * half, sin_t + s * half);
            if (cfg.has_v_norm) apply_head_norm_f32(vh, D, BidirNormKind::RmsNorm, nullptr, nullptr, cfg.v_norm_eps);
        }
    }

    std::vector<float> out(static_cast<size_t>(S) * q_dim, 0.0f);
    cpu_ref_bidir_attention(Q.data(), K.data(), V.data(), mask_f32, S, kv_bucket,
                            cfg.n_heads, cfg.n_kv_heads, D, cfg.attn_scale, out.data());
    return out;
}

float eval_glu_act(float v, GluAct act) {
    switch (act) {
        case GluAct::Silu:     return v / (1.0f + std::exp(-v));
        case GluAct::GeluTanh: return 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        case GluAct::GeluErf:  return 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f));
    }
    return v;
}

std::vector<float> rmsnorm_1d(const std::vector<float>& x, const float* w, float eps, float scale = 1.0f) {
    const size_t H = x.size();
    double ss = 0.0;
    for (size_t i = 0; i < H; ++i) ss += static_cast<double>(x[i]) * x[i];
    double inv = 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(eps));
    std::vector<float> out(H);
    for (size_t i = 0; i < H; ++i) {
        double v = static_cast<double>(x[i]) * inv * static_cast<double>(scale);
        if (w) v *= w[i];
        out[i] = static_cast<float>(v);
    }
    return out;
}

std::vector<float> matvec_nt(const std::vector<float>& x, const float* w, uint32_t N, uint32_t K) {
    std::vector<float> y(N, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        const float* wn = w + static_cast<size_t>(n) * K;
        for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(x[k]) * wn[k];
        y[n] = static_cast<float>(acc);
    }
    return y;
}

} // namespace

// ============================================================================
// 1. Bidirectional 2D-Masked FlashAttention (1/2/4-core, G2 + G3 NaN-Poison)
// ============================================================================

TEST_CASE(g3_bidir_attention_planar_packed_batch_and_padding_mask) {
    DetRng rng(0xB1D10001ULL);
    for (uint32_t ncores : {1u, 2u, 4u}) {
        for (uint32_t S : {19u, 73u}) {
            const uint32_t n_heads = 4u, n_kv_heads = 4u, head_dim = 64u;
            uint32_t kv_bucket = 0, b_kv = 0;
            plan_bidir_attention_scratch(S, head_dim, kv_bucket, b_kv);
            (void)b_kv;

            auto q_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(S) * n_heads * head_dim, -0.8f, 0.8f));
            auto k_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(S) * n_kv_heads * head_dim, -0.8f, 0.8f));
            auto v_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(S) * n_kv_heads * head_dim, -0.8f, 0.8f));
            auto q_ref_in = bf16_to_f32_vec(q_bf);
            auto k_ref_in = bf16_to_f32_vec(k_bf);
            auto v_ref_in = bf16_to_f32_vec(v_bf);

            // Packed 3-sequence block-diagonal non-causal 2D mask (B=3) + padded columns
            std::vector<float> mask_ion(static_cast<size_t>(S) * kv_bucket, -1e9f);
            const uint32_t s0 = S / 3u;
            const uint32_t s1 = (2u * S) / 3u;
            auto seg_id = [&](uint32_t idx) { return (idx < s0) ? 0u : ((idx < s1) ? 1u : 2u); };
            for (uint32_t i = 0; i < S; ++i) {
                for (uint32_t j = 0; j < S; ++j) {
                    mask_ion[static_cast<size_t>(i) * kv_bucket + j] = (seg_id(i) == seg_id(j)) ? 0.0f : -1e9f;
                }
            }

            BidirAttentionConfig cfg;
            cfg.S = S;
            cfg.n_heads = n_heads;
            cfg.n_kv_heads = n_kv_heads;
            cfg.head_dim = head_dim;
            cfg.attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
            cfg.qkv_planar = true;
            cfg.apply_rope = false;
            cfg.tag_act = 4u;
            cfg.offset_q = 0u;
            cfg.offset_k = align_up(static_cast<uint64_t>(S) * n_heads * head_dim * 2ULL, 4096ULL);
            cfg.offset_v = cfg.offset_k + align_up(static_cast<uint64_t>(S) * n_kv_heads * head_dim * 2ULL, 4096ULL);
            cfg.offset_k_scratch = cfg.offset_v + align_up(static_cast<uint64_t>(S) * n_kv_heads * head_dim * 2ULL, 4096ULL);
            cfg.offset_v_scratch = cfg.offset_k_scratch + align_up(static_cast<uint64_t>(n_kv_heads) * kv_bucket * head_dim * 2ULL, 4096ULL);
            cfg.offset_out = cfg.offset_v_scratch + align_up(static_cast<uint64_t>(n_kv_heads) * kv_bucket * head_dim * 2ULL, 4096ULL);
            cfg.tag_rope_mask = 10u;
            cfg.offset_attn_mask = 0u;

            const uint64_t act_sz = cfg.offset_out + align_up(static_cast<uint64_t>(S) * n_heads * head_dim * 2ULL, 4096ULL);
            const uint64_t rm_sz = align_up(static_cast<uint64_t>(S) * kv_bucket * sizeof(float), 4096ULL);

            MultiCoreCmdBuffer cmd(CoreTopology{0, ncores});
            cmd.emit_all_cores_barrier(0x18);
            emit_bidir_attention_4core(cmd, cfg);
            cmd.finalize();

            IsaEmulator emu;
            emu.alloc_region(4u, static_cast<size_t>(act_sz));
            emu.alloc_region(10u, static_cast<size_t>(rm_sz));
            emu.write_region(4u, cfg.offset_q, q_bf.data(), q_bf.size() * 2u);
            emu.write_region(4u, cfg.offset_k, k_bf.data(), k_bf.size() * 2u);
            emu.write_region(4u, cfg.offset_v, v_bf.data(), v_bf.size() * 2u);
            emu.write_region(10u, 0u, mask_ion.data(), mask_ion.size() * sizeof(float));

            run_emu_checked(emu, cmd, "bidir_attn_planar");

            std::vector<uint16_t> out_bf(static_cast<size_t>(S) * n_heads * head_dim);
            emu.read_region(4u, cfg.offset_out, out_bf.data(), out_bf.size() * 2u);
            auto got = bf16_to_f32_vec(out_bf);

            auto ref = ref_bidir_attn_full(
                q_ref_in.data(), k_ref_in.data(), v_ref_in.data(),
                mask_ion.data(), kv_bucket, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, cfg);
            assert_accuracy_ok(ref, got, 0.9995, "bidir_attn_planar");
        }
    }
}

TEST_CASE(g3_bidir_attention_fused_qkv_rope_gqa_qknorm_swa) {
    DetRng rng(0xB1D10002ULL);
    for (bool interleaved : {false, true}) {
        for (BidirNormKind qkn : {BidirNormKind::None, BidirNormKind::RmsNorm, BidirNormKind::LayerNorm}) {
            const uint32_t S = 35u, n_heads = 8u, n_kv_heads = 2u, head_dim = 64u, rotary_dim = 64u;
            uint32_t kv_bucket = 0, b_kv = 0;
            plan_bidir_attention_scratch(S, head_dim, kv_bucket, b_kv);
            (void)b_kv;
            const uint32_t q_dim = n_heads * head_dim;
            const uint32_t kv_dim = n_kv_heads * head_dim;
            const uint32_t qkv_dim = q_dim + 2u * kv_dim;

            auto qkv_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(S) * qkv_dim, -0.7f, 0.7f));
            auto qkv_ref_in = bf16_to_f32_vec(qkv_bf);

            auto qw = make_rand_f32(rng, head_dim, 0.5f, 1.5f);
            auto kw = make_rand_f32(rng, head_dim, 0.5f, 1.5f);
            auto qb = make_rand_f32(rng, head_dim, -0.2f, 0.2f);
            auto kb = make_rand_f32(rng, head_dim, -0.2f, 0.2f);

            std::vector<float> cos_t, sin_t;
            build_rope_cos_sin(S, rotary_dim, 10000.0f, cos_t, sin_t);

            std::vector<float> mask_ion(static_cast<size_t>(S) * kv_bucket, -1e9f);
            for (uint32_t i = 0; i < S; ++i) {
                for (uint32_t j = 0; j < S; ++j) {
                    const uint32_t dist = (i > j) ? (i - j) : (j - i);
                    mask_ion[static_cast<size_t>(i) * kv_bucket + j] = (dist <= 8u) ? 0.0f : -1e9f;
                }
            }

            BidirAttentionConfig cfg;
            cfg.S = S;
            cfg.n_heads = n_heads;
            cfg.n_kv_heads = n_kv_heads;
            cfg.head_dim = head_dim;
            cfg.rotary_dim = rotary_dim;
            cfg.attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
            cfg.qkv_planar = false;
            cfg.apply_rope = true;
            cfg.rope_interleaved = interleaved;
            cfg.qk_norm = qkn;
            cfg.qk_norm_has_bias = (qkn == BidirNormKind::LayerNorm);
            cfg.qk_norm_eps = 1e-5f;
            cfg.has_v_norm = (qkn == BidirNormKind::RmsNorm);
            cfg.v_norm_eps = 1e-5f;
            cfg.tag_act = 4u;
            cfg.offset_q = 0u;
            cfg.offset_k_scratch = align_up(static_cast<uint64_t>(S) * qkv_dim * 2ULL, 4096ULL);
            cfg.offset_v_scratch = cfg.offset_k_scratch + align_up(static_cast<uint64_t>(n_kv_heads) * kv_bucket * head_dim * 2ULL, 4096ULL);
            cfg.offset_out = cfg.offset_v_scratch + align_up(static_cast<uint64_t>(n_kv_heads) * kv_bucket * head_dim * 2ULL, 4096ULL);
            cfg.tag_qk_norm_w = 9u;
            cfg.offset_q_norm_w = 0u;
            cfg.offset_k_norm_w = 1024u;
            cfg.offset_q_norm_b = 2048u;
            cfg.offset_k_norm_b = 3072u;
            cfg.tag_rope_mask = 10u;
            cfg.offset_attn_mask = 0u;
            cfg.offset_rope_cos = align_up(static_cast<uint64_t>(S) * kv_bucket * sizeof(float), 256ULL);
            cfg.offset_rope_sin = cfg.offset_rope_cos + align_up(cos_t.size() * sizeof(float), 256ULL);

            MultiCoreCmdBuffer cmd(CoreTopology{0, 4});
            cmd.emit_all_cores_barrier(0x18);
            emit_bidir_attention_4core(cmd, cfg);
            cmd.finalize();

            IsaEmulator emu;
            emu.alloc_region(4u, static_cast<size_t>(cfg.offset_out + align_up(static_cast<uint64_t>(S) * q_dim * 2ULL, 4096ULL)));
            emu.alloc_region(9u, 8192u);
            emu.alloc_region(10u, static_cast<size_t>(cfg.offset_rope_sin + align_up(sin_t.size() * sizeof(float), 4096ULL)));
            emu.write_region(4u, cfg.offset_q, qkv_bf.data(), qkv_bf.size() * 2u);
            emu.write_region(9u, cfg.offset_q_norm_w, qw.data(), qw.size() * 4u);
            emu.write_region(9u, cfg.offset_k_norm_w, kw.data(), kw.size() * 4u);
            emu.write_region(9u, cfg.offset_q_norm_b, qb.data(), qb.size() * 4u);
            emu.write_region(9u, cfg.offset_k_norm_b, kb.data(), kb.size() * 4u);
            emu.write_region(10u, cfg.offset_attn_mask, mask_ion.data(), mask_ion.size() * 4u);
            emu.write_region(10u, cfg.offset_rope_cos, cos_t.data(), cos_t.size() * 4u);
            emu.write_region(10u, cfg.offset_rope_sin, sin_t.data(), sin_t.size() * 4u);

            run_emu_checked(emu, cmd, "bidir_attn_fused_rope_qknorm");

            std::vector<uint16_t> out_bf(static_cast<size_t>(S) * q_dim);
            emu.read_region(4u, cfg.offset_out, out_bf.data(), out_bf.size() * 2u);
            auto got = bf16_to_f32_vec(out_bf);

            auto ref = ref_bidir_attn_full(
                qkv_ref_in.data(), nullptr, nullptr,
                mask_ion.data(), kv_bucket, cos_t.data(), sin_t.data(),
                qw.data(), kw.data(), qb.data(), kb.data(), cfg);
            assert_accuracy_ok(ref, got, 0.999, "bidir_attn_fused_rope_qknorm");
        }
    }
}

// ============================================================================
// 2. Unary Activations, Split-GLU, and L2 Norm (1/2/4-core, G2 + G3)
// ============================================================================

TEST_CASE(g3_unary_act_split_glu_and_l2_norm) {
    DetRng rng(0xAC700001ULL);

    for (UnaryActKind kind : {UnaryActKind::GeluTanh, UnaryActKind::GeluErf,
                              UnaryActKind::Silu, UnaryActKind::Relu, UnaryActKind::Tanh}) {
        const uint32_t M = 17u, N = 256u;
        auto x_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(M) * N, -3.5f, 3.5f));
        auto x_ref = bf16_to_f32_vec(x_bf);

        UnaryActConfig cfg;
        cfg.M = M;
        cfg.N = N;
        cfg.kind = kind;
        cfg.tag_input = 4u;
        cfg.tag_output = 4u;
        cfg.offset_input = 0u;
        cfg.offset_output = align_up(x_bf.size() * 2ULL, 4096ULL);

        MultiCoreCmdBuffer cmd(CoreTopology{0, 4});
        cmd.emit_all_cores_barrier(0x18);
        emit_unary_act_4core(cmd, cfg);
        cmd.finalize();

        IsaEmulator emu;
        emu.alloc_region(4u, static_cast<size_t>(cfg.offset_output + align_up(x_bf.size() * 2ULL, 4096ULL)));
        emu.write_region(4u, 0u, x_bf.data(), x_bf.size() * 2u);
        run_emu_checked(emu, cmd, "unary_act");

        std::vector<uint16_t> y_bf(x_bf.size());
        emu.read_region(4u, cfg.offset_output, y_bf.data(), y_bf.size() * 2u);
        auto got = bf16_to_f32_vec(y_bf);

        std::vector<float> ref(x_ref.size());
        for (size_t i = 0; i < x_ref.size(); ++i) {
            float v = x_ref[i];
            switch (kind) {
                case UnaryActKind::GeluTanh:
                    ref[i] = 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
                    break;
                case UnaryActKind::GeluErf:
                    ref[i] = 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f));
                    break;
                case UnaryActKind::Silu:
                    ref[i] = v / (1.0f + std::exp(-v));
                    break;
                case UnaryActKind::Relu:
                    ref[i] = std::max(0.0f, v);
                    break;
                case UnaryActKind::Tanh:
                    ref[i] = std::tanh(v);
                    break;
            }
        }
        assert_accuracy_ok(ref, got, 0.9995, "unary_act");
    }

    for (bool swapped : {false, true}) {
        const uint32_t M = 9u, F = 192u;
        auto x_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(M) * 2u * F, -2.5f, 2.5f));
        auto x_ref = bf16_to_f32_vec(x_bf);

        SplitGluConfig cfg;
        cfg.M = M;
        cfg.ffn_size = F;
        cfg.act = swapped ? GluAct::Silu : GluAct::GeluErf;
        cfg.swapped = swapped;
        cfg.tag_input = 4u;
        cfg.tag_output = 4u;
        cfg.offset_input = 0u;
        cfg.offset_output = align_up(x_bf.size() * 2ULL, 4096ULL);

        MultiCoreCmdBuffer cmd(CoreTopology{0, 2});
        cmd.emit_all_cores_barrier(0x18);
        emit_split_glu_4core(cmd, cfg);
        cmd.finalize();

        IsaEmulator emu;
        emu.alloc_region(4u, static_cast<size_t>(cfg.offset_output + align_up(static_cast<uint64_t>(M) * F * 2ULL, 4096ULL)));
        emu.write_region(4u, 0u, x_bf.data(), x_bf.size() * 2u);
        run_emu_checked(emu, cmd, "split_glu");

        std::vector<uint16_t> y_bf(static_cast<size_t>(M) * F);
        emu.read_region(4u, cfg.offset_output, y_bf.data(), y_bf.size() * 2u);
        auto got = bf16_to_f32_vec(y_bf);

        std::vector<float> ref(static_cast<size_t>(M) * F);
        for (uint32_t m = 0; m < M; ++m) {
            const float* row = x_ref.data() + static_cast<size_t>(m) * 2u * F;
            const float* g = swapped ? (row + F) : row;
            const float* u = swapped ? row : (row + F);
            for (uint32_t j = 0; j < F; ++j) {
                ref[static_cast<size_t>(m) * F + j] = eval_glu_act(g[j], cfg.act) * u[j];
            }
        }
        assert_accuracy_ok(ref, got, 0.999, "split_glu");
    }

    {
        const uint32_t M = 8u, D = 256u;
        auto x = make_rand_f32(rng, static_cast<size_t>(M) * D, -1.5f, 1.5f);
        std::fill(x.begin(), x.begin() + D, 0.0f);
        auto x_bf = f32_to_bf16_vec(x);
        auto x_ref = bf16_to_f32_vec(x_bf);

        L2NormConfig cfg;
        cfg.M = M;
        cfg.hidden = D;
        cfg.eps = 1e-6f;
        cfg.tag_input = 4u;
        cfg.tag_output = 4u;
        cfg.offset_input = 0u;
        cfg.offset_output = align_up(x_bf.size() * 2ULL, 4096ULL);

        MultiCoreCmdBuffer cmd(CoreTopology{0, 4});
        cmd.emit_all_cores_barrier(0x18);
        emit_l2_norm_4core(cmd, cfg);
        cmd.finalize();

        IsaEmulator emu;
        emu.alloc_region(4u, static_cast<size_t>(cfg.offset_output + align_up(x_bf.size() * 2ULL, 4096ULL)));
        emu.write_region(4u, 0u, x_bf.data(), x_bf.size() * 2u);
        run_emu_checked(emu, cmd, "l2_norm");

        std::vector<uint16_t> y_bf(x_bf.size());
        emu.read_region(4u, cfg.offset_output, y_bf.data(), y_bf.size() * 2u);
        auto got = bf16_to_f32_vec(y_bf);

        std::vector<float> ref(x_ref.size(), 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            float ss = 0.0f;
            for (uint32_t j = 0; j < D; ++j) ss += x_ref[m * D + j] * x_ref[m * D + j];
            float inv = 1.0f / std::sqrt(std::max(ss, cfg.eps * cfg.eps));
            for (uint32_t j = 0; j < D; ++j) ref[m * D + j] = x_ref[m * D + j] * inv;
        }
        assert_accuracy_ok(ref, got, 0.9995, "l2_norm");
    }
}

// ============================================================================
// 3. Gated ShortConv Primitive (L_cache=3/4, Decode+Prefill, Multi-Stream, 1/2/4-core)
// ============================================================================

TEST_CASE(g3_gated_shortconv_prefill_decode_multistream_and_equivalence) {
    DetRng rng(0x5C000001ULL);

    for (uint32_t ncores : {1u, 2u, 4u}) {
        for (uint32_t l_cache : {3u, 4u}) {
            const uint32_t H = 256u;
            const uint32_t d_conv = l_cache - 1u;
            const uint32_t n_seqs = 3u;
            const uint32_t n_seq_tokens = (ncores == 4u && l_cache == 3u) ? 41u : 7u;
            const uint32_t total_M = n_seqs * n_seq_tokens;

            auto bcx_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(total_M) * 3u * H, -0.8f, 0.8f));
            auto bcx_ref = bf16_to_f32_vec(bcx_bf);
            auto conv_w = make_rand_f32(rng, static_cast<size_t>(l_cache) * H, -0.5f, 0.5f);
            auto init_state = make_rand_f32(rng, static_cast<size_t>(n_seqs) * d_conv * H, -0.5f, 0.5f);

            const uint64_t slot_stride = static_cast<uint64_t>(d_conv) * H * sizeof(float);
            GatedShortConvConfig cfg;
            cfg.hidden = H;
            cfg.conv_kernel = l_cache;
            cfg.n_seqs = n_seqs;
            cfg.n_seq_tokens = n_seq_tokens;
            cfg.has_state = true;
            cfg.tag_act = 4u;
            cfg.offset_bcx = 0u;
            cfg.offset_out = align_up(bcx_bf.size() * 2ULL, 4096ULL);
            cfg.tag_weights = 16u;
            cfg.offset_conv_w = 0u;
            cfg.conv_w_role = PatchRole::None;
            cfg.tag_conv_state = 14u;
            cfg.offset_conv_state = 0u;
            cfg.conv_state_slot_stride = slot_stride;
            cfg.conv_state_role = PatchRole::None;

            MultiCoreCmdBuffer cmd(CoreTopology{0, ncores});
            cmd.emit_all_cores_barrier(0x18);
            emit_gated_shortconv_4core(cmd, cfg);
            cmd.finalize();

            IsaEmulator emu;
            emu.alloc_region(4u, static_cast<size_t>(cfg.offset_out + align_up(static_cast<uint64_t>(total_M) * H * 2ULL, 4096ULL)));
            emu.alloc_region(16u, static_cast<size_t>(align_up(conv_w.size() * 4ULL, 4096ULL)));
            emu.alloc_region(14u, static_cast<size_t>(align_up(init_state.size() * 4ULL, 4096ULL)));
            emu.write_region(4u, cfg.offset_bcx, bcx_bf.data(), bcx_bf.size() * 2u);
            emu.write_region(16u, 0u, conv_w.data(), conv_w.size() * 4u);
            emu.write_region(14u, 0u, init_state.data(), init_state.size() * 4u);

            run_emu_checked(emu, cmd, "gated_shortconv_multistream");

            std::vector<uint16_t> out_bf(static_cast<size_t>(total_M) * H);
            emu.read_region(4u, cfg.offset_out, out_bf.data(), out_bf.size() * 2u);
            auto got = bf16_to_f32_vec(out_bf);

            std::vector<float> got_state(init_state.size());
            emu.read_region(14u, 0u, got_state.data(), got_state.size() * 4u);

            std::vector<float> ref_state = init_state;
            std::vector<float> ref(static_cast<size_t>(total_M) * H);
            cpu_ref_gated_shortconv(bcx_ref.data(), conv_w.data(), ref_state.data(),
                                    H, l_cache, n_seqs, n_seq_tokens, true, ref.data());

            assert_accuracy_ok(ref, got, 0.9995, "gated_shortconv_out");
            assert_accuracy_ok(ref_state, got_state, 0.9999, "gated_shortconv_state");
        }
    }

    // 3b. Prefill (T=15) + 5x Decode (T=1) stateful equivalence vs single-pass T=20
    {
        const uint32_t H = 256u, l_cache = 3u, d_conv = 2u;
        const uint32_t T_pre = 15u, T_dec = 5u, T_all = T_pre + T_dec;
        auto bcx_all_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(T_all) * 3u * H, -0.8f, 0.8f));
        auto bcx_all_ref = bf16_to_f32_vec(bcx_all_bf);
        auto conv_w = make_rand_f32(rng, static_cast<size_t>(l_cache) * H, -0.5f, 0.5f);
        std::vector<float> zero_state(static_cast<size_t>(d_conv) * H, 0.0f);

        std::vector<float> ref_full(static_cast<size_t>(T_all) * H);
        cpu_ref_gated_shortconv(bcx_all_ref.data(), conv_w.data(), nullptr,
                                H, l_cache, 1u, T_all, false, ref_full.data());

        IsaEmulator emu;
        const uint64_t out_off = align_up(static_cast<uint64_t>(T_all) * 3u * H * 2ULL, 4096ULL);
        emu.alloc_region(4u, static_cast<size_t>(out_off + align_up(static_cast<uint64_t>(T_all) * H * 2ULL, 4096ULL)));
        emu.alloc_region(16u, static_cast<size_t>(align_up(conv_w.size() * 4ULL, 4096ULL)));
        emu.alloc_region(14u, static_cast<size_t>(align_up(zero_state.size() * 4ULL, 4096ULL)));
        emu.write_region(16u, 0u, conv_w.data(), conv_w.size() * 4u);
        emu.write_region(14u, 0u, zero_state.data(), zero_state.size() * 4u);

        std::vector<float> stitched_got;
        stitched_got.reserve(static_cast<size_t>(T_all) * H);

        {
            GatedShortConvConfig cfg;
            cfg.hidden = H; cfg.conv_kernel = l_cache; cfg.n_seqs = 1u; cfg.n_seq_tokens = T_pre;
            cfg.has_state = true; cfg.tag_act = 4u; cfg.offset_bcx = 0u; cfg.offset_out = out_off;
            cfg.tag_weights = 16u; cfg.conv_w_role = PatchRole::None;
            cfg.tag_conv_state = 14u; cfg.conv_state_role = PatchRole::None;
            cfg.conv_state_slot_stride = static_cast<uint64_t>(d_conv) * H * 4ULL;
            MultiCoreCmdBuffer cmd(CoreTopology{0, 4});
            cmd.emit_all_cores_barrier(0x18);
            emit_gated_shortconv_4core(cmd, cfg);
            cmd.finalize();
            emu.write_region(4u, 0u, bcx_all_bf.data(), static_cast<size_t>(T_pre) * 3u * H * 2u);
            run_emu_checked(emu, cmd, "shortconv_prefill_step");
            std::vector<uint16_t> ob(static_cast<size_t>(T_pre) * H);
            emu.read_region(4u, out_off, ob.data(), ob.size() * 2u);
            auto of = bf16_to_f32_vec(ob);
            stitched_got.insert(stitched_got.end(), of.begin(), of.end());
        }

        {
            GatedShortConvConfig cfg;
            cfg.hidden = H; cfg.conv_kernel = l_cache; cfg.n_seqs = 1u; cfg.n_seq_tokens = 1u;
            cfg.has_state = true; cfg.tag_act = 4u; cfg.offset_bcx = 0u; cfg.offset_out = out_off;
            cfg.tag_weights = 16u; cfg.conv_w_role = PatchRole::None;
            cfg.tag_conv_state = 14u; cfg.conv_state_role = PatchRole::None;
            cfg.conv_state_slot_stride = static_cast<uint64_t>(d_conv) * H * 4ULL;
            MultiCoreCmdBuffer cmd(CoreTopology{0, 4});
            cmd.emit_all_cores_barrier(0x18);
            emit_gated_shortconv_4core(cmd, cfg);
            cmd.finalize();
            for (uint32_t d = 0; d < T_dec; ++d) {
                const uint32_t t = T_pre + d;
                emu.write_region(4u, 0u, bcx_all_bf.data() + static_cast<size_t>(t) * 3u * H,
                                 static_cast<size_t>(3u * H) * 2u);
                run_emu_checked(emu, cmd, "shortconv_decode_step");
                std::vector<uint16_t> ob(H);
                emu.read_region(4u, out_off, ob.data(), ob.size() * 2u);
                auto of = bf16_to_f32_vec(ob);
                stitched_got.insert(stitched_got.end(), of.begin(), of.end());
            }
        }
        assert_accuracy_ok(ref_full, stitched_got, 0.9995, "shortconv_prefill_plus_decode_equiv");
    }
}

// ============================================================================
// 4. Parallel Dense + Sparse MoE Dual-Branch FFN (G2 + G3 NaN-Poison, 1/4-core)
// ============================================================================

TEST_CASE(g3_parallel_dense_moe_geglu_and_swiglu) {
    DetRng rng(0xD00A1001ULL);

    for (uint32_t ncores : {1u, 4u}) {
        for (GluAct act : {GluAct::GeluTanh, GluAct::Silu}) {
            const uint32_t H = 256u;
            const uint32_t dense_ffn = 256u;
            const uint32_t moe_ffn = 128u;
            const uint32_t n_exp = 8u;
            const uint32_t top_k = 2u;
            const uint32_t gs = 32u;

            auto x_bf = f32_to_bf16_vec(make_rand_f32(rng, H, -0.8f, 0.8f));
            auto x_ref = bf16_to_f32_vec(x_bf);

            auto dense_pre_nw = make_rand_f32(rng, H, 0.6f, 1.4f);
            auto dense_post_nw = make_rand_f32(rng, H, 0.6f, 1.4f);
            auto moe_pre_nw = make_rand_f32(rng, H, 0.6f, 1.4f);
            auto moe_post_nw = make_rand_f32(rng, H, 0.6f, 1.4f);
            auto comb_post_nw = make_rand_f32(rng, H, 0.6f, 1.4f);
            auto router_scale = make_rand_f32(rng, H, 0.7f, 1.3f);

            auto dg_pw = make_rand_dq2_weight(rng, dense_ffn, H, 4u, gs);
            auto du_pw = make_rand_dq2_weight(rng, dense_ffn, H, 4u, gs);
            auto dd_pw = make_rand_dq2_weight(rng, H, dense_ffn, 4u, gs);
            auto dg_f32 = simulate_dq2_to_f32(dg_pw);
            auto du_f32 = simulate_dq2_to_f32(du_pw);
            auto dd_f32 = simulate_dq2_to_f32(dd_pw);

            std::vector<Dq2PackedWeight> mg_pws(n_exp), mu_pws(n_exp), md_pws(n_exp);
            std::vector<std::vector<float>> mg_f32(n_exp), mu_f32(n_exp), md_f32(n_exp);
            for (uint32_t e = 0; e < n_exp; ++e) {
                mg_pws[e] = make_rand_dq2_weight(rng, moe_ffn, H, 4u, gs);
                mu_pws[e] = make_rand_dq2_weight(rng, moe_ffn, H, 4u, gs);
                md_pws[e] = make_rand_dq2_weight(rng, H, moe_ffn, 4u, gs);
                mg_f32[e] = simulate_dq2_to_f32(mg_pws[e]);
                mu_f32[e] = simulate_dq2_to_f32(mu_pws[e]);
                md_f32[e] = simulate_dq2_to_f32(md_pws[e]);
            }

            MoeSlicedWeightLayout sl_g, sl_u, sl_d;
            ASSERT_TRUE(plan_moe_sliced_weight_layout(moe_ffn, H, n_exp, 4u, gs, 0, sl_g));
            ASSERT_TRUE(plan_moe_sliced_weight_layout(moe_ffn, H, n_exp, 4u, gs, 0, sl_u));
            ASSERT_TRUE(plan_moe_sliced_weight_layout(H, moe_ffn, n_exp, 4u, gs, 0, sl_d));
            std::vector<uint8_t> sl_g_bytes, sl_u_bytes, sl_d_bytes;
            pack_moe_sliced_weight(mg_pws, sl_g, sl_g_bytes);
            pack_moe_sliced_weight(mu_pws, sl_u, sl_u_bytes);
            pack_moe_sliced_weight(md_pws, sl_d, sl_d_bytes);

            auto router_w_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(n_exp) * H, -0.5f, 0.5f));
            auto router_w_f32 = bf16_to_f32_vec(router_w_bf);
            std::vector<uint32_t> iota_u32(n_exp);
            std::iota(iota_u32.begin(), iota_u32.end(), 0u);

            uint64_t wcur = 0;
            auto alloc_w = [&](uint64_t b) { uint64_t a = wcur; wcur = align_up(wcur + b, 4096ULL); return a; };
            const uint64_t off_dpn = alloc_w(H * 4ULL);
            const uint64_t off_dpost = alloc_w(H * 4ULL);
            const uint64_t off_mpn = alloc_w(H * 4ULL);
            const uint64_t off_mpost = alloc_w(H * 4ULL);
            const uint64_t off_cpost = alloc_w(H * 4ULL);
            const uint64_t off_rscale = alloc_w(H * 4ULL);
            const uint64_t off_rw = alloc_w(router_w_bf.size() * 2ULL);
            const uint64_t off_iota = alloc_w(iota_u32.size() * 4ULL);
            const uint64_t off_dg_w = alloc_w(dg_pw.weights.size());
            const uint64_t off_dg_q = alloc_w(dg_pw.scale_zp.size() * 4ULL);
            const uint64_t off_du_w = alloc_w(du_pw.weights.size());
            const uint64_t off_du_q = alloc_w(du_pw.scale_zp.size() * 4ULL);
            const uint64_t off_dd_w = alloc_w(dd_pw.weights.size());
            const uint64_t off_dd_q = alloc_w(dd_pw.scale_zp.size() * 4ULL);
            const uint64_t off_sl_g = alloc_w(sl_g_bytes.size());
            const uint64_t off_sl_u = alloc_w(sl_u_bytes.size());
            const uint64_t off_sl_d = alloc_w(sl_d_bytes.size());

            sl_g.w0_base += off_sl_g; if (sl_g.p1_kb) sl_g.w1_base += off_sl_g; sl_g.q_base += off_sl_g;
            sl_u.w0_base += off_sl_u; if (sl_u.p1_kb) sl_u.w1_base += off_sl_u; sl_u.q_base += off_sl_u;
            sl_d.w0_base += off_sl_d; if (sl_d.p1_kb) sl_d.w1_base += off_sl_d; sl_d.q_base += off_sl_d;

            uint64_t acur = 0;
            auto alloc_a = [&](uint64_t b) { uint64_t a = acur; acur = align_up(acur + b, 4096ULL); return a; };
            const uint64_t off_x = alloc_a(H * 2ULL);
            const uint64_t off_out = alloc_a(H * 2ULL);
            const uint64_t off_norm_d = alloc_a(H * 2ULL);
            const uint64_t off_norm_m = alloc_a(H * 2ULL);
            const uint64_t off_router_in = alloc_a(H * 2ULL);
            const uint64_t off_dgate = alloc_a(dense_ffn * 2ULL);
            const uint64_t off_dup = alloc_a(dense_ffn * 2ULL);
            const uint64_t off_dact = alloc_a(dense_ffn * 2ULL);
            const uint64_t off_dout = alloc_a(H * 2ULL);
            const uint64_t off_mact = alloc_a(static_cast<uint64_t>(top_k) * moe_ffn * 2ULL);
            const uint64_t off_mout = alloc_a(H * 2ULL);
            const uint64_t off_rscores = alloc_a(n_exp * 4ULL);
            const uint64_t off_top_idx = alloc_a(static_cast<uint64_t>(top_k) * 8u * 4ULL);
            const uint64_t off_top_w = alloc_a(static_cast<uint64_t>(top_k) * 8u * 4ULL);

            ParallelDenseMoeConfig cfg;
            cfg.hidden_size = H;
            cfg.dense_ffn_size = dense_ffn;
            cfg.moe_ffn_size = moe_ffn;
            cfg.n_experts = n_exp;
            cfg.top_k = top_k;
            cfg.group_size = gs;
            cfg.dense_glu_act = act;
            cfg.moe_glu_act = act;
            cfg.moe_gate_sliced = sl_g;
            cfg.moe_up_sliced = sl_u;
            cfg.moe_down_sliced = sl_d;
            cfg.gating_func = MoeGatingFunc::Softmax;
            cfg.normalize_weights = true;
            cfg.has_dense_pre_norm = true;
            cfg.has_dense_post_norm = true;
            cfg.has_moe_pre_norm = true;
            cfg.has_moe_post_norm = true;
            cfg.has_router_pre_norm = true;
            cfg.router_pre_norm_has_weight = true;
            cfg.router_in_scale = 1.0f / std::sqrt(static_cast<float>(H));
            cfg.has_combined_post_norm = true;
            cfg.fuse_residual_add = true;

            cfg.tag_weights = 9u;
            cfg.tag_aux = 9u;
            cfg.offset_dense_pre_norm_w = off_dpn;
            cfg.offset_dense_gate_w = off_dg_w; cfg.offset_dense_gate_q = off_dg_q;
            cfg.offset_dense_up_w = off_du_w;   cfg.offset_dense_up_q = off_du_q;
            cfg.offset_dense_down_w = off_dd_w; cfg.offset_dense_down_q = off_dd_q;
            cfg.offset_dense_post_norm_w = off_dpost;
            cfg.offset_moe_pre_norm_w = off_mpn;
            cfg.offset_router_pre_norm_w = off_rscale;
            cfg.offset_router_w = off_rw;
            cfg.offset_iota_u32 = off_iota;
            cfg.offset_moe_post_norm_w = off_mpost;
            cfg.offset_combined_post_norm_w = off_cpost;

            cfg.tag_act = 4u;
            cfg.offset_residual_in = off_x;
            cfg.offset_hidden_out = off_out;
            cfg.offset_norm_dense = off_norm_d;
            cfg.offset_norm_moe = off_norm_m;
            cfg.offset_router_in = off_router_in;
            cfg.offset_dense_gate = off_dgate;
            cfg.offset_dense_up = off_dup;
            cfg.offset_dense_act = off_dact;
            cfg.offset_dense_out = off_dout;
            cfg.offset_moe_act = off_mact;
            cfg.offset_moe_out = off_mout;
            cfg.offset_router_scores = off_rscores;
            cfg.offset_top_idx_eu = off_top_idx;
            cfg.offset_top_w_eu = off_top_w;

            MultiCoreCmdBuffer cmd(CoreTopology{0, ncores});
            uint16_t msg = 0x18;
            cmd.emit_all_cores_barrier(msg++);
            emit_parallel_dense_moe_4core(cmd, cfg, msg);
            cmd.finalize();

            IsaEmulator emu;
            emu.alloc_region(4u, static_cast<size_t>(acur));
            emu.alloc_region(9u, static_cast<size_t>(wcur));
            emu.write_region(4u, off_x, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(9u, off_dpn, dense_pre_nw.data(), dense_pre_nw.size() * 4u);
            emu.write_region(9u, off_dpost, dense_post_nw.data(), dense_post_nw.size() * 4u);
            emu.write_region(9u, off_mpn, moe_pre_nw.data(), moe_pre_nw.size() * 4u);
            emu.write_region(9u, off_mpost, moe_post_nw.data(), moe_post_nw.size() * 4u);
            emu.write_region(9u, off_cpost, comb_post_nw.data(), comb_post_nw.size() * 4u);
            emu.write_region(9u, off_rscale, router_scale.data(), router_scale.size() * 4u);
            emu.write_region(9u, off_rw, router_w_bf.data(), router_w_bf.size() * 2u);
            emu.write_region(9u, off_iota, iota_u32.data(), iota_u32.size() * 4u);
            upload_dq2_weight(emu, 9u, off_dg_w, 9u, off_dg_q, dg_pw);
            upload_dq2_weight(emu, 9u, off_du_w, 9u, off_du_q, du_pw);
            upload_dq2_weight(emu, 9u, off_dd_w, 9u, off_dd_q, dd_pw);
            emu.write_region(9u, off_sl_g, sl_g_bytes.data(), sl_g_bytes.size());
            emu.write_region(9u, off_sl_u, sl_u_bytes.data(), sl_u_bytes.size());
            emu.write_region(9u, off_sl_d, sl_d_bytes.data(), sl_d_bytes.size());

            run_emu_checked(emu, cmd, "parallel_dense_moe");

            std::vector<uint16_t> out_bf(H);
            emu.read_region(4u, off_out, out_bf.data(), out_bf.size() * 2u);
            auto got = bf16_to_f32_vec(out_bf);

            // Pure CPU FP32 reference for Parallel Dense + Sparse MoE
            auto dn = rmsnorm_1d(x_ref, dense_pre_nw.data(), cfg.dense_pre_norm_eps);
            auto dg = matvec_nt(dn, dg_f32.data(), dense_ffn, H);
            auto du = matvec_nt(dn, du_f32.data(), dense_ffn, H);
            std::vector<float> da(dense_ffn);
            for (uint32_t j = 0; j < dense_ffn; ++j) da[j] = eval_glu_act(dg[j], act) * du[j];
            auto dout = rmsnorm_1d(matvec_nt(da, dd_f32.data(), H, dense_ffn), dense_post_nw.data(), cfg.dense_post_norm_eps);

            auto rin = rmsnorm_1d(x_ref, router_scale.data(), cfg.router_pre_norm_eps, cfg.router_in_scale);
            auto rlog = matvec_nt(rin, router_w_f32.data(), n_exp, H);
            float mx = *std::max_element(rlog.begin(), rlog.end());
            std::vector<float> probs(n_exp);
            float sm = 0.0f;
            for (uint32_t e = 0; e < n_exp; ++e) { probs[e] = std::exp(rlog[e] - mx); sm += probs[e]; }
            for (uint32_t e = 0; e < n_exp; ++e) probs[e] /= sm;
            std::vector<uint32_t> ord(n_exp);
            std::iota(ord.begin(), ord.end(), 0u);
            std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
            float wsum = 0.0f;
            for (uint32_t k = 0; k < top_k; ++k) wsum += probs[ord[k]];

            auto mn = rmsnorm_1d(x_ref, moe_pre_nw.data(), cfg.moe_pre_norm_eps);
            std::vector<float> mout(H, 0.0f);
            for (uint32_t k = 0; k < top_k; ++k) {
                uint32_t eid = ord[k];
                float wt = probs[eid] / std::max(wsum, cfg.clamp_min);
                auto mg = matvec_nt(mn, mg_f32[eid].data(), moe_ffn, H);
                auto mu = matvec_nt(mn, mu_f32[eid].data(), moe_ffn, H);
                std::vector<float> ma(moe_ffn);
                for (uint32_t j = 0; j < moe_ffn; ++j) ma[j] = eval_glu_act(mg[j], act) * mu[j];
                auto md = matvec_nt(ma, md_f32[eid].data(), H, moe_ffn);
                for (uint32_t h = 0; h < H; ++h) mout[h] += wt * md[h];
            }
            mout = rmsnorm_1d(mout, moe_post_nw.data(), cfg.moe_post_norm_eps);

            std::vector<float> comb(H);
            for (uint32_t h = 0; h < H; ++h) comb[h] = dout[h] + mout[h];
            comb = rmsnorm_1d(comb, comb_post_nw.data(), cfg.combined_post_norm_eps);
            std::vector<float> ref(H);
            for (uint32_t h = 0; h < H; ++h) ref[h] = x_ref[h] + comb[h];

            assert_accuracy_ok(ref, got, 0.998, "parallel_dense_moe");
        }
    }
}

// ============================================================================
// 5. Pure-Topology GGML Graph Matchers & Zero-Collision Cache Keys
// ============================================================================

#ifdef CV84X6_HAS_GGML_PLAN

namespace {

struct ScopedGgmlCtx {
    ggml_context* ctx = nullptr;
    explicit ScopedGgmlCtx(size_t bytes = 16u * 1024u * 1024u) {
        ggml_init_params p{bytes, nullptr, /*no_alloc=*/true};
        ctx = ggml_init(p);
    }
    ~ScopedGgmlCtx() { if (ctx) ggml_free(ctx); }
};

ggml_tensor* make_ln(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, float eps) {
    ggml_tensor* n = ggml_norm(ctx, x, eps);
    n = ggml_mul(ctx, n, w);
    if (b) n = ggml_add(ctx, n, b);
    return n;
}

ggml_tensor* make_rmsn(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, float eps) {
    ggml_tensor* n = ggml_rms_norm(ctx, x, eps);
    if (w) n = ggml_mul(ctx, n, w);
    return n;
}

} // namespace

TEST_CASE(ggml_matcher_bidir_bert_nomic_modernbert_topologies) {
    // 5a. BERT Post-Norm (pos_embd + type_embd + tok_norm + sep QKV + biases + GELU MLP + CLS + L2)
    {
        ScopedGgmlCtx sc;
        ggml_context* ctx = sc.ctx;
        const int64_t H = 256, F = 512, S = 16, n_heads = 4, hd = 64, V = 1024;
        ggml_tensor* tok_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, V);
        ggml_tensor* tok_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        ggml_tensor* pos_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 512);
        ggml_tensor* pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        ggml_tensor* type_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* tok_nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* tok_nb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* kq_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, S, S);
        ggml_tensor* inp_cls = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);

        ggml_tensor* cur = ggml_get_rows(ctx, tok_w, tok_ids);
        cur = ggml_add(ctx, cur, type_w);
        cur = ggml_add(ctx, cur, ggml_get_rows(ctx, pos_w, pos_ids));
        cur = make_ln(ctx, cur, tok_nw, tok_nb, 1e-5f);

        for (int il = 0; il < 2; ++il) {
            ggml_tensor* res = cur;
            ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
            ggml_tensor* bq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
            ggml_tensor* bk = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
            ggml_tensor* bv = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
            ggml_tensor* bo = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* anw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* anb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wup = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, F);
            ggml_tensor* bup = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, F);
            ggml_tensor* wdn = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, F, H);
            ggml_tensor* bdn = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* fnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* fnb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

            ggml_tensor* q = ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, wq, cur), bq), hd, n_heads, S), 0, 2, 1, 3);
            ggml_tensor* k = ggml_cast(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, wk, cur), bk), hd, n_heads, S), 0, 2, 1, 3), GGML_TYPE_F16);
            ggml_tensor* v = ggml_cast(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, wv, cur), bv), hd, n_heads, S), 0, 2, 1, 3), GGML_TYPE_F16);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, q, k, v, kq_mask, 1.0f / std::sqrt(float(hd)), 0.0f, 0.0f);
            ggml_tensor* ao = ggml_add(ctx, ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, H, S)), bo);
            cur = make_ln(ctx, ggml_add(ctx, ao, res), anw, anb, 1e-5f);

            ggml_tensor* res2 = cur;
            ggml_tensor* ff = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, wup, cur), bup));
            ff = ggml_add(ctx, ggml_mul_mat(ctx, wdn, ff), bdn);
            cur = make_ln(ctx, ggml_add(ctx, ff, res2), fnw, fnb, 1e-5f);
        }
        cur = ggml_get_rows(ctx, cur, inp_cls);
        cur = ggml_l2_norm(ctx, cur, 1e-12f);

        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cur);

        MatchedBidirEncoderGraph m;
        ASSERT_TRUE(match_bidir_encoder_graph(gf, m));
        ASSERT_EQ(m.layers.size(), 2u);
        ASSERT_EQ(m.S, static_cast<uint32_t>(S));
        ASSERT_EQ(m.hidden_size, static_cast<uint32_t>(H));
        ASSERT_TRUE(m.has_fused_prologue);
        ASSERT_EQ(m.pos_embd_w, pos_w);
        ASSERT_EQ(m.type_embd_w, type_w);
        ASSERT_EQ(static_cast<int>(m.tok_norm_kind), static_cast<int>(BidirNormKind::LayerNorm));
        ASSERT_TRUE(m.layers[0].is_post_norm);
        ASSERT_EQ(static_cast<int>(m.layers[0].ffn_kind), static_cast<int>(BidirFfnKind::PlainMlp));
        ASSERT_EQ(static_cast<int>(m.pool_kind), static_cast<int>(BidirPoolKind::ClsOrLast));
        ASSERT_TRUE(m.has_l2_norm);
    }

    // 5b. Nomic-BERT Post-Norm (fused wqkv + RoPE + SwiGLU + MEAN pooling)
    {
        ScopedGgmlCtx sc;
        ggml_context* ctx = sc.ctx;
        const int64_t H = 256, F = 512, S = 12, n_heads = 4, hd = 64, V = 512;
        ggml_tensor* tok_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, V);
        ggml_tensor* tok_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        ggml_tensor* pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        ggml_tensor* kq_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, S, S);
        ggml_tensor* inp_mean = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, 2);

        ggml_tensor* cur = ggml_get_rows(ctx, tok_w, tok_ids);
        for (int il = 0; il < 2; ++il) {
            ggml_tensor* res = cur;
            ggml_tensor* wqkv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, 3 * H);
            ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
            ggml_tensor* anw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* anb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, F);
            ggml_tensor* wu = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, F);
            ggml_tensor* wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, F, H);
            ggml_tensor* fnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* fnb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

            ggml_tensor* qkv = ggml_mul_mat(ctx, wqkv, cur);
            ggml_tensor* q = ggml_view_3d(ctx, qkv, hd, n_heads, S, hd * sizeof(float), qkv->nb[1], 0);
            ggml_tensor* k = ggml_view_3d(ctx, qkv, hd, n_heads, S, hd * sizeof(float), qkv->nb[1], H * sizeof(float));
            ggml_tensor* v = ggml_view_3d(ctx, qkv, hd, n_heads, S, hd * sizeof(float), qkv->nb[1], 2 * H * sizeof(float));
            q = ggml_rope_ext(ctx, ggml_cont(ctx, q), pos_ids, nullptr, hd, GGML_ROPE_TYPE_NORMAL, 0, 1000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, ggml_cont(ctx, k), pos_ids, nullptr, hd, GGML_ROPE_TYPE_NORMAL, 0, 1000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            q = ggml_permute(ctx, q, 0, 2, 1, 3);
            k = ggml_cast(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), GGML_TYPE_F16);
            v = ggml_cast(ctx, ggml_permute(ctx, ggml_cont(ctx, v), 0, 2, 1, 3), GGML_TYPE_F16);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, q, k, v, kq_mask, 1.0f / std::sqrt(float(hd)), 0.0f, 0.0f);
            ggml_tensor* ao = ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, H, S));
            cur = make_ln(ctx, ggml_add(ctx, ao, res), anw, anb, 1e-12f);

            ggml_tensor* res2 = cur;
            ggml_tensor* ff = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, cur), ggml_mul_mat(ctx, wu, cur));
            ff = ggml_mul_mat(ctx, wd, ff);
            cur = make_ln(ctx, ggml_add(ctx, ff, res2), fnw, fnb, 1e-12f);
        }
        cur = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, cur)), inp_mean);

        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cur);

        MatchedBidirEncoderGraph m;
        ASSERT_TRUE(match_bidir_encoder_graph(gf, m));
        ASSERT_EQ(m.layers.size(), 2u);
        ASSERT_TRUE(m.layers[0].wqkv != nullptr);
        ASSERT_TRUE(m.layers[0].has_rope);
        ASSERT_EQ(static_cast<int>(m.layers[0].ffn_kind), static_cast<int>(BidirFfnKind::Glu));
        ASSERT_EQ(static_cast<int>(m.pool_kind), static_cast<int>(BidirPoolKind::Mean));
        ASSERT_EQ(m.pool_mean_w, inp_mean);
    }

    // 5c. ModernBERT Pre-Norm (layer 0 no attn_pre_norm + Dual-RoPE SWA + Split-GLU GEGLU_ERF + Rank Head)
    {
        ScopedGgmlCtx sc;
        ggml_context* ctx = sc.ctx;
        const int64_t H = 256, F = 512, S = 10, n_heads = 4, hd = 64, V = 512;
        ggml_tensor* tok_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, V);
        ggml_tensor* tok_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        ggml_tensor* pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        ggml_tensor* tok_nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* mask_global = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, S, S);
        ggml_tensor* mask_swa = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, S, S);
        ggml_tensor* out_nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* inp_cls = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor* cls_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, H);
        ggml_tensor* cls_nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* cls_out_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 1);
        ggml_tensor* cls_out_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

        ggml_tensor* cur = make_ln(ctx, ggml_get_rows(ctx, tok_w, tok_ids), tok_nw, nullptr, 1e-5f);
        for (int il = 0; il < 2; ++il) {
            ggml_tensor* res = cur;
            ggml_tensor* anw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* fnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wqkv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, 3 * H);
            ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
            ggml_tensor* wup = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, 2 * F);
            ggml_tensor* wdn = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, F, H);

            ggml_tensor* ain = (il == 0) ? cur : make_ln(ctx, cur, anw, nullptr, 1e-5f);
            ggml_tensor* qkv = ggml_mul_mat(ctx, wqkv, ain);
            ggml_tensor* q = ggml_view_3d(ctx, qkv, hd, n_heads, S, hd * sizeof(float), qkv->nb[1], 0);
            ggml_tensor* k = ggml_view_3d(ctx, qkv, hd, n_heads, S, hd * sizeof(float), qkv->nb[1], H * sizeof(float));
            ggml_tensor* v = ggml_view_3d(ctx, qkv, hd, n_heads, S, hd * sizeof(float), qkv->nb[1], 2 * H * sizeof(float));
            const float fbase = (il == 0) ? 160000.0f : 10000.0f;
            ggml_tensor* mask = (il == 0) ? mask_global : mask_swa;
            q = ggml_rope_ext(ctx, ggml_cont(ctx, q), pos_ids, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, fbase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, ggml_cont(ctx, k), pos_ids, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, fbase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            q = ggml_permute(ctx, q, 0, 2, 1, 3);
            k = ggml_cast(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), GGML_TYPE_F16);
            v = ggml_cast(ctx, ggml_permute(ctx, ggml_cont(ctx, v), 0, 2, 1, 3), GGML_TYPE_F16);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / std::sqrt(float(hd)), 0.0f, 0.0f);
            cur = ggml_add(ctx, res, ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, H, S)));

            ggml_tensor* fn = make_ln(ctx, cur, fnw, nullptr, 1e-5f);
            ggml_tensor* ff = ggml_geglu_erf(ctx, ggml_mul_mat(ctx, wup, fn));
            cur = ggml_add(ctx, cur, ggml_mul_mat(ctx, wdn, ff));
        }
        cur = make_ln(ctx, cur, out_nw, nullptr, 1e-5f);
        cur = ggml_get_rows(ctx, cur, inp_cls);
        cur = ggml_gelu_erf(ctx, ggml_mul_mat(ctx, cls_w, cur));
        cur = make_ln(ctx, cur, cls_nw, nullptr, 1e-5f);
        cur = ggml_add(ctx, ggml_mul_mat(ctx, cls_out_w, cur), cls_out_b);

        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cur);

        MatchedBidirEncoderGraph m;
        ASSERT_TRUE(match_bidir_encoder_graph(gf, m));
        ASSERT_EQ(m.layers.size(), 2u);
        ASSERT_TRUE(!m.layers[0].is_post_norm);
        ASSERT_EQ(static_cast<int>(m.layers[0].attn_pre_norm_kind), static_cast<int>(BidirNormKind::None));
        ASSERT_EQ(static_cast<int>(m.layers[1].attn_pre_norm_kind), static_cast<int>(BidirNormKind::LayerNorm));
        ASSERT_EQ(static_cast<int>(m.layers[0].ffn_kind), static_cast<int>(BidirFfnKind::SplitGlu));
        ASSERT_EQ(static_cast<int>(m.pool_kind), static_cast<int>(BidirPoolKind::Rank));
        ASSERT_EQ(m.cls_w, cls_w);
        ASSERT_EQ(m.cls_out_w, cls_out_w);
        ASSERT_TRUE(m.layers[0].rope.freq_base != m.layers[1].rope.freq_base);
        ASSERT_TRUE(m.layers[0].kq_mask != m.layers[1].kq_mask);
    }
}

TEST_CASE(ggml_matcher_lfm2_shortconv_parallel_moe_and_embd_norm_swa_zero_collision) {
    // 5d. LFM2 Hybrid (shortconv layer 0 + GQA layer 1)
    {
        ScopedGgmlCtx sc;
        ggml_context* ctx = sc.ctx;
        const int64_t H = 256, F = 512, M = 4, n_heads = 4, n_kv = 2, hd = 64, V = 512, max_seq = 64;
        ggml_tensor* tok_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, V);
        ggml_tensor* tok_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* kq_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, max_seq, M);

        ggml_tensor* cur = ggml_get_rows(ctx, tok_w, tok_ids);

        {
            ggml_tensor* anw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* win = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, 3 * H);
            ggml_tensor* cw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, H);
            ggml_tensor* wout = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, H);
            ggml_tensor* r_l = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * H, 4);
            ggml_tensor* fnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, F);
            ggml_tensor* wu = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, F);
            ggml_tensor* wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, F, H);

            ggml_tensor* an = make_rmsn(ctx, cur, anw, 1e-5f);
            ggml_tensor* bcx = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, win, an), 3 * H, M, 1);
            ggml_tensor* b = ggml_view_3d(ctx, bcx, H, M, 1, bcx->nb[1], bcx->nb[2], 0);
            ggml_tensor* c = ggml_view_3d(ctx, bcx, H, M, 1, bcx->nb[1], bcx->nb[2], H * sizeof(float));
            ggml_tensor* x = ggml_view_3d(ctx, bcx, H, M, 1, bcx->nb[1], bcx->nb[2], 2 * H * sizeof(float));
            ggml_tensor* bx = ggml_transpose(ctx, ggml_mul(ctx, b, x));
            ggml_tensor* conv_rs = ggml_view_2d(ctx, r_l, 2 * H, 1, r_l->nb[1], 0);
            ggml_tensor* conv_s = ggml_reshape_3d(ctx, conv_rs, 2, H, 1);
            bx = ggml_concat(ctx, conv_s, bx, 0);
            ggml_tensor* cout = ggml_ssm_conv(ctx, bx, cw);
            ggml_tensor* y = ggml_reshape_2d(ctx, ggml_mul(ctx, c, cout), H, M);
            cur = ggml_add(ctx, cur, ggml_mul_mat(ctx, wout, y));

            ggml_tensor* fn = make_rmsn(ctx, cur, fnw, 1e-5f);
            ggml_tensor* ff = ggml_mul_mat(ctx, wd, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, fn), ggml_mul_mat(ctx, wu, fn)));
            cur = ggml_add(ctx, cur, ff);
        }

        {
            ggml_tensor* anw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, n_heads * hd);
            ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, n_kv * hd);
            ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, n_kv * hd);
            ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_heads * hd, H);
            ggml_tensor* qnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hd);
            ggml_tensor* knw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hd);
            ggml_tensor* k_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv * hd, max_seq);
            ggml_tensor* v_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv * hd, max_seq);
            ggml_tensor* fnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, F);
            ggml_tensor* wu = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, F);
            ggml_tensor* wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, F, H);

            ggml_tensor* an = make_rmsn(ctx, cur, anw, 1e-5f);
            ggml_tensor* q = ggml_rope_ext(ctx, make_rmsn(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, an), hd, n_heads, M), qnw, 1e-5f),
                                           pos_ids, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* k = ggml_rope_ext(ctx, make_rmsn(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, an), hd, n_kv, M), knw, 1e-5f),
                                           pos_ids, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* v = ggml_mul_mat(ctx, wv, an);
            ggml_tensor* sk = ggml_set_rows(ctx, k_cache, ggml_reshape_2d(ctx, k, n_kv * hd, M), k_idxs);
            ggml_tensor* sv = ggml_set_rows(ctx, v_cache, v, k_idxs);
            ggml_tensor* kv_k = ggml_permute(ctx, ggml_reshape_3d(ctx, k_cache, hd, n_kv, max_seq), 0, 2, 1, 3);
            ggml_tensor* kv_v = ggml_permute(ctx, ggml_reshape_3d(ctx, v_cache, hd, n_kv, max_seq), 0, 2, 1, 3);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), kv_k, kv_v, kq_mask, 1.0f / std::sqrt(float(hd)), 0.0f, 0.0f);
            cur = ggml_add(ctx, cur, ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, n_heads * hd, M)));

            ggml_tensor* fn = make_rmsn(ctx, cur, fnw, 1e-5f);
            ggml_tensor* ff = ggml_mul_mat(ctx, wd, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, fn), ggml_mul_mat(ctx, wu, fn)));
            cur = ggml_add(ctx, cur, ff);

            ggml_tensor* onw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* lm_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, V);
            cur = ggml_mul_mat(ctx, lm_w, make_rmsn(ctx, cur, onw, 1e-5f));

            ggml_cgraph* gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, sk);
            ggml_build_forward_expand(gf, sv);
            ggml_build_forward_expand(gf, cur);

            MatchedLlmGraph m;
            ASSERT_TRUE(match_transformer_llm_graph(gf, m));
            ASSERT_EQ(m.layers.size(), 2u);
            ASSERT_TRUE(m.has_shortconv);
            ASSERT_TRUE(m.layers[0].is_shortconv);
            ASSERT_EQ(m.layers[0].shortconv_kernel, 3u);
            ASSERT_TRUE(!m.layers[1].is_shortconv);
        }
    }

    // 5e. Parallel Dense + Sparse MoE (Gemma-4-26B-A4B style) + Weightless embd_norm + SWA Dual-RoPE Zero-Collision
    auto build_and_match_dual_rope_parallel_moe = [&](float embd_eps, float freq_base_l1,
                                                      float freq_scale_l1, int n_dims_l1,
                                                      bool distinct_mask_l1, MatchedLlmGraph& out_m) {
        ScopedGgmlCtx sc;
        ggml_context* ctx = sc.ctx;
        const int64_t H = 256, F_d = 512, F_m = 256, E = 8, K = 2, M = 2, nh = 4, nkv = 2, hd = 64, V = 512, max_seq = 64;
        ggml_tensor* tok_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, V);
        ggml_tensor* tok_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* mask0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, max_seq, M);
        ggml_tensor* mask1 = distinct_mask_l1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, max_seq, M) : mask0;

        ggml_tensor* cur = ggml_rms_norm(ctx, ggml_get_rows(ctx, tok_w, tok_ids), embd_eps);
        ggml_cgraph* gf = ggml_new_graph(ctx);

        for (int il = 0; il < 2; ++il) {
            ggml_tensor* anw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, nh * hd);
            ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, nkv * hd);
            ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, nkv * hd);
            ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, nh * hd, H);
            ggml_tensor* k_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nkv * hd, max_seq);
            ggml_tensor* v_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nkv * hd, max_seq);

            ggml_tensor* an = make_rmsn(ctx, cur, anw, 1e-6f);
            const float fb = (il == 0) ? 10000.0f : freq_base_l1;
            const float fs = (il == 0) ? 1.0f : freq_scale_l1;
            const int nd = (il == 0) ? static_cast<int>(hd) : n_dims_l1;
            ggml_tensor* q = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, an), hd, nh, M),
                                           pos_ids, nullptr, nd, GGML_ROPE_TYPE_NEOX, 0, fb, fs, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* k = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, an), hd, nkv, M),
                                           pos_ids, nullptr, nd, GGML_ROPE_TYPE_NEOX, 0, fb, fs, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* v = ggml_mul_mat(ctx, wv, an);
            ggml_tensor* sk = ggml_set_rows(ctx, k_cache, ggml_reshape_2d(ctx, k, nkv * hd, M), k_idxs);
            ggml_tensor* sv = ggml_set_rows(ctx, v_cache, v, k_idxs);
            ggml_build_forward_expand(gf, sk);
            ggml_build_forward_expand(gf, sv);
            ggml_tensor* kv_k = ggml_permute(ctx, ggml_reshape_3d(ctx, k_cache, hd, nkv, max_seq), 0, 2, 1, 3);
            ggml_tensor* kv_v = ggml_permute(ctx, ggml_reshape_3d(ctx, v_cache, hd, nkv, max_seq), 0, 2, 1, 3);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), kv_k, kv_v,
                                                  (il == 0) ? mask0 : mask1, 1.0f / std::sqrt(float(hd)), 0.0f, 0.0f);
            cur = ggml_add(ctx, cur, ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, nh * hd, M)));

            ggml_tensor* d_pnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* d_postw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* d_wg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, F_d);
            ggml_tensor* d_wu = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, F_d);
            ggml_tensor* d_wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, F_d, H);
            ggml_tensor* dn = make_rmsn(ctx, cur, d_pnw, 1e-6f);
            ggml_tensor* d_out = make_rmsn(ctx, ggml_mul_mat(ctx, d_wd, ggml_geglu_split(ctx, ggml_mul_mat(ctx, d_wg, dn), ggml_mul_mat(ctx, d_wu, dn))), d_postw, 1e-6f);

            ggml_tensor* m_pnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* m_postw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* r_scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* r_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, E);
            ggml_tensor* m_wg = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, H, F_m, E);
            ggml_tensor* m_wu = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, H, F_m, E);
            ggml_tensor* m_wd = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, F_m, H, E);
            ggml_tensor* r_in = ggml_mul(ctx, ggml_scale(ctx, ggml_rms_norm(ctx, cur, 1e-6f), 1.0f / std::sqrt(float(H))), r_scale);
            ggml_tensor* probs = ggml_soft_max(ctx, ggml_mul_mat(ctx, r_w, r_in));
            ggml_tensor* sel = ggml_view_2d(ctx, ggml_argsort(ctx, probs, GGML_SORT_ORDER_DESC), K, M, E * 4, 0);
            ggml_tensor* wts = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, E, M), sel);
            wts = ggml_div(ctx, wts, ggml_sum_rows(ctx, ggml_reshape_2d(ctx, wts, K, M)));
            ggml_tensor* mn = make_rmsn(ctx, cur, m_pnw, 1e-6f);
            ggml_tensor* mn3 = ggml_reshape_3d(ctx, mn, H, 1, M);
            ggml_tensor* me = ggml_mul_mat_id(ctx, m_wd, ggml_geglu_split(ctx, ggml_mul_mat_id(ctx, m_wg, mn3, sel), ggml_mul_mat_id(ctx, m_wu, mn3, sel)), sel);
            me = ggml_mul(ctx, me, ggml_reshape_3d(ctx, wts, 1, K, M));
            ggml_tensor* m_sum = ggml_add(ctx, ggml_view_2d(ctx, me, H, M, me->nb[2], 0),
                                          ggml_view_2d(ctx, me, H, M, me->nb[2], me->nb[1]));
            ggml_tensor* m_out = make_rmsn(ctx, m_sum, m_postw, 1e-6f);

            ggml_tensor* comb_nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            cur = ggml_add(ctx, cur, make_rmsn(ctx, ggml_add(ctx, d_out, m_out), comb_nw, 1e-6f));
        }
        ggml_tensor* onw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* lm_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, V);
        cur = ggml_mul_mat(ctx, lm_w, make_rmsn(ctx, cur, onw, 1e-6f));
        ggml_build_forward_expand(gf, cur);
        ASSERT_TRUE(match_transformer_llm_graph(gf, out_m));
    };

    MatchedLlmGraph m_base, m_eps, m_fb, m_fs, m_nd, m_mask;
    build_and_match_dual_rope_parallel_moe(1e-6f, 1000000.0f, 1.0f, 64, true, m_base);
    ASSERT_TRUE(m_base.has_embd_norm);
    ASSERT_TRUE(m_base.has_parallel_dense_moe);
    ASSERT_EQ(m_base.layers.size(), 2u);
    ASSERT_TRUE(m_base.layers[0].is_parallel_dense_moe);
    ASSERT_TRUE(m_base.layers[0].parallel_moe.moe.router_pre_norm_w != nullptr);
    ASSERT_EQ(static_cast<int>(m_base.layers[0].parallel_moe.dense_glu_act), static_cast<int>(GluAct::GeluTanh));

    build_and_match_dual_rope_parallel_moe(1e-5f, 1000000.0f, 1.0f, 64, true, m_eps);
    build_and_match_dual_rope_parallel_moe(1e-6f, 500000.0f, 1.0f, 64, true, m_fb);
    build_and_match_dual_rope_parallel_moe(1e-6f, 1000000.0f, 0.5f, 64, true, m_fs);
    build_and_match_dual_rope_parallel_moe(1e-6f, 1000000.0f, 1.0f, 32, true, m_nd);
    build_and_match_dual_rope_parallel_moe(1e-6f, 1000000.0f, 1.0f, 64, false, m_mask);

    ASSERT_TRUE(m_base.structural_hash != m_eps.structural_hash);
    ASSERT_TRUE(m_base.structural_hash != m_fb.structural_hash);
    ASSERT_TRUE(m_base.structural_hash != m_fs.structural_hash);
    ASSERT_TRUE(m_base.structural_hash != m_nd.structural_hash);
    ASSERT_TRUE(m_base.structural_hash != m_mask.structural_hash);
}

TEST_CASE(bidir_imrope_sections_structural_hash) {
    const uint32_t H = 256, F = 512, nh = 4, nkv = 2, hd = 64, S = 8;
    auto build_imrope_bidir = [&](int sec0, int sec1, int sec2, MatchedBidirEncoderGraph& out) {
        std::vector<uint8_t> mem(4 * 1024 * 1024, 0);
        ggml_context* ctx = ggml_init({mem.size(), mem.data(), true});
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, S);
        ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * S);
        ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, S, S);
        ggml_tensor* anw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, nh * hd);
        ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, nkv * hd);
        ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, nkv * hd);
        ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, nh * hd, H);
        ggml_tensor* fnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* wg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, F);
        ggml_tensor* wu = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, F);
        ggml_tensor* wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, F, H);

        int sections[4] = {sec0, sec1, sec2, 0};
        ggml_tensor* an = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), anw);
        ggml_tensor* q = ggml_rope_multi(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, an), hd, nh, S),
                                         pos, nullptr, hd, sections, GGML_ROPE_TYPE_IMROPE, 0,
                                         1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor* k = ggml_rope_multi(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, an), hd, nkv, S),
                                         pos, nullptr, hd, sections, GGML_ROPE_TYPE_IMROPE, 0,
                                         1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor* v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wv, an), hd, nkv, S);
        ggml_tensor* fa = ggml_flash_attn_ext(ctx,
                                              ggml_permute(ctx, q, 0, 2, 1, 3),
                                              ggml_permute(ctx, k, 0, 2, 1, 3),
                                              ggml_permute(ctx, v, 0, 2, 1, 3),
                                              mask, 1.0f / std::sqrt(float(hd)), 0.0f, 0.0f);
        ggml_tensor* h1 = ggml_add(ctx, x, ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, nh * hd, S)));
        ggml_tensor* fn = ggml_mul(ctx, ggml_rms_norm(ctx, h1, 1e-6f), fnw);
        ggml_tensor* ffn = ggml_mul_mat(ctx, wd, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, fn), ggml_mul_mat(ctx, wu, fn)));
        ggml_tensor* cur = ggml_add(ctx, h1, ffn);

        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cur);
        ASSERT_TRUE(match_bidir_encoder_graph(gf, out));
        ggml_free(ctx);
    };

    MatchedBidirEncoderGraph g1, g2;
    build_imrope_bidir(12, 10, 10, g1);
    build_imrope_bidir(8, 12, 12, g2);
    ASSERT_EQ(g1.layers.size(), 1u);
    ASSERT_EQ(g1.layers[0].rope.mode, static_cast<int32_t>(GGML_ROPE_TYPE_IMROPE));
    ASSERT_EQ(g1.layers[0].rope.sections[0], 12);
    ASSERT_EQ(g1.layers[0].rope.sections[1], 10);
    ASSERT_EQ(g1.layers[0].rope.sections[2], 10);
    ASSERT_TRUE(g1.structural_hash != g2.structural_hash);
}

#endif // CV84X6_HAS_GGML_PLAN

int main() {
    return test_fw::run_all("test_jit_bidir_shortconv");
}
