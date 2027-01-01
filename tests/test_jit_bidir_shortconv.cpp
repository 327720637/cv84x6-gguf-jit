#include "cv84x6/cpu_ref.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_bidir_shortconv.hpp"
#include "cv84x6/jit_layer.hpp"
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
        case GluAct::Silu:      return v / (1.0f + std::exp(-v));
        case GluAct::GeluTanh:  return 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        case GluAct::GeluErf:   return 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f));
        case GluAct::SwigluOai: return v / (1.0f + std::exp(-1.702f * v));
        case GluAct::ReluSqr:   { const float r = std::max(0.0f, v); return r * r; }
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

TEST_CASE(g3_moe_geglu_down_exps_scale_decode_and_prefill_1_2_4core) {
    DetRng rng(0x6E645C01ULL);

    for (uint32_t ncores : {1u, 2u, 4u}) {
        const uint32_t H = 256u;
        const uint32_t E_ffn = 128u;
        const uint32_t n_exp = 8u;
        const uint32_t top_k = 2u;
        const uint32_t gs = 32u;

        std::vector<Dq2PackedWeight> mg_pws(n_exp), mu_pws(n_exp), md_pws(n_exp);
        std::vector<std::vector<float>> mg_f32(n_exp), mu_f32(n_exp), md_f32(n_exp);
        for (uint32_t e = 0; e < n_exp; ++e) {
            mg_pws[e] = make_rand_dq2_weight(rng, E_ffn, H, 4u, gs);
            mu_pws[e] = make_rand_dq2_weight(rng, E_ffn, H, 4u, gs);
            md_pws[e] = make_rand_dq2_weight(rng, H, E_ffn, 4u, gs);
            mg_f32[e] = simulate_dq2_to_f32(mg_pws[e]);
            mu_f32[e] = simulate_dq2_to_f32(mu_pws[e]);
            md_f32[e] = simulate_dq2_to_f32(md_pws[e]);
        }
        MoeSlicedWeightLayout sl_g, sl_u, sl_d;
        ASSERT_TRUE(plan_moe_sliced_weight_layout(E_ffn, H, n_exp, 4u, gs, 0, sl_g));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(E_ffn, H, n_exp, 4u, gs, 0, sl_u));
        ASSERT_TRUE(plan_moe_sliced_weight_layout(H, E_ffn, n_exp, 4u, gs, 0, sl_d));
        std::vector<uint8_t> sl_g_bytes, sl_u_bytes, sl_d_bytes;
        pack_moe_sliced_weight(mg_pws, sl_g, sl_g_bytes);
        pack_moe_sliced_weight(mu_pws, sl_u, sl_u_bytes);
        pack_moe_sliced_weight(md_pws, sl_d, sl_d_bytes);

        auto router_w_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(n_exp) * H, -0.5f, 0.5f));
        auto router_w_f32 = bf16_to_f32_vec(router_w_bf);
        auto down_scale = make_rand_f32(rng, n_exp, 0.25f, 2.25f);
        std::vector<uint32_t> iota_u32(n_exp);
        std::iota(iota_u32.begin(), iota_u32.end(), 0u);

        uint64_t wcur = 0;
        auto alloc_w = [&](uint64_t b) { uint64_t a = wcur; wcur = align_up(wcur + b, 4096ULL); return a; };
        const uint64_t off_sl_g = alloc_w(sl_g_bytes.size());
        const uint64_t off_sl_u = alloc_w(sl_u_bytes.size());
        const uint64_t off_sl_d = alloc_w(sl_d_bytes.size());
        sl_g.w0_base += off_sl_g; if (sl_g.p1_kb) sl_g.w1_base += off_sl_g; sl_g.q_base += off_sl_g;
        sl_u.w0_base += off_sl_u; if (sl_u.p1_kb) sl_u.w1_base += off_sl_u; sl_u.q_base += off_sl_u;
        sl_d.w0_base += off_sl_d; if (sl_d.p1_kb) sl_d.w1_base += off_sl_d; sl_d.q_base += off_sl_d;

        uint64_t auxcur = 0;
        auto alloc_aux = [&](uint64_t b) { uint64_t a = auxcur; auxcur = align_up(auxcur + b, 4096ULL); return a; };
        const uint64_t off_rw = alloc_aux(router_w_bf.size() * 2ULL);
        const uint64_t off_iota = alloc_aux(iota_u32.size() * 4ULL);
        const uint64_t off_dscale = alloc_aux(down_scale.size() * 4ULL);

        // 1. On-chip Decode M=2 (emit_moe_routed_rows with separate router_in & moe_in, GeluTanh, down_exps_scale)
        {
            const uint32_t M = 2u;
            auto rin_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(M) * H, -0.7f, 0.7f));
            auto min_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(M) * H, -0.7f, 0.7f));
            auto rin_ref = bf16_to_f32_vec(rin_bf);
            auto min_ref = bf16_to_f32_vec(min_bf);

            uint64_t acur = 0;
            auto alloc_a = [&](uint64_t b) { uint64_t a = acur; acur = align_up(acur + b, 4096ULL); return a; };
            const uint64_t off_rin = alloc_a(static_cast<uint64_t>(M) * H * 2ULL);
            const uint64_t off_min = alloc_a(static_cast<uint64_t>(M) * H * 2ULL);
            const uint64_t off_out = alloc_a(static_cast<uint64_t>(M) * H * 2ULL);
            const uint64_t off_sw = alloc_a(static_cast<uint64_t>(top_k) * E_ffn * 2ULL);
            const uint64_t off_scores = alloc_a(static_cast<uint64_t>(M) * n_exp * 4ULL);
            const uint64_t off_idx = alloc_a(static_cast<uint64_t>(M) * top_k * kEuBytes);
            const uint64_t off_wt = alloc_a(static_cast<uint64_t>(M) * top_k * kEuBytes);

            MoeRouterTopKConfig rtk;
            rtk.M = M;
            rtk.hidden_size = H;
            rtk.n_experts = n_exp;
            rtk.top_k = top_k;
            rtk.gating_func = MoeGatingFunc::Softmax;
            rtk.normalize_weights = true;
            rtk.has_down_exps_scale = true;
            rtk.tag_input = 4u;
            rtk.offset_input = off_rin;
            rtk.tag_weight = 30u;
            rtk.offset_weight = off_rw;
            rtk.tag_aux = 30u;
            rtk.offset_iota_u32 = off_iota;
            rtk.offset_down_exps_scale = off_dscale;
            rtk.tag_scratch = 4u;
            rtk.offset_router_scores = off_scores;
            rtk.offset_top_idx_eu = off_idx;
            rtk.offset_top_w_eu = off_wt;
            rtk.emit_end_barrier = true;

            MoeFfnOnChipDecodeConfig omc;
            omc.hidden_size = H;
            omc.ffn_exp_size = E_ffn;
            omc.n_experts = n_exp;
            omc.top_k = top_k;
            omc.group_size = gs;
            omc.gate_bits = 4u; omc.up_bits = 4u; omc.down_bits = 4u;
            omc.tag_weights = 9u;
            omc.gate_sliced = sl_g; omc.up_sliced = sl_u; omc.down_sliced = sl_d;
            omc.tag_routing = 4u;
            omc.offset_top_idx_eu = off_idx;
            omc.offset_top_w_eu = off_wt;
            omc.tag_act = 4u;
            omc.offset_norm_x = off_min;
            omc.offset_hidden = off_out;
            omc.offset_out = off_out;
            omc.offset_moe_swiglu = off_sw;
            omc.fuse_residual_add = false;
            omc.glu_act = GluAct::GeluTanh;
            omc.emit_start_barrier = false;
            omc.emit_end_barrier = true;

            MultiCoreCmdBuffer cmd(CoreTopology{0, ncores});
            uint16_t msg = 0x18;
            cmd.emit_all_cores_barrier(msg++);
            emit_moe_routed_rows(cmd, rtk, omc, msg);
            cmd.finalize();

            IsaEmulator emu;
            emu.alloc_region(4u, static_cast<size_t>(acur));
            emu.alloc_region(9u, static_cast<size_t>(wcur));
            emu.alloc_region(30u, static_cast<size_t>(auxcur));
            emu.write_region(4u, off_rin, rin_bf.data(), rin_bf.size() * 2u);
            emu.write_region(4u, off_min, min_bf.data(), min_bf.size() * 2u);
            emu.write_region(9u, off_sl_g, sl_g_bytes.data(), sl_g_bytes.size());
            emu.write_region(9u, off_sl_u, sl_u_bytes.data(), sl_u_bytes.size());
            emu.write_region(9u, off_sl_d, sl_d_bytes.data(), sl_d_bytes.size());
            emu.write_region(30u, off_rw, router_w_bf.data(), router_w_bf.size() * 2u);
            emu.write_region(30u, off_iota, iota_u32.data(), iota_u32.size() * 4u);
            emu.write_region(30u, off_dscale, down_scale.data(), down_scale.size() * 4u);

            run_emu_checked(emu, cmd, "moe_geglu_dscale_decode");

            std::vector<uint16_t> out_bf(static_cast<size_t>(M) * H);
            emu.read_region(4u, off_out, out_bf.data(), out_bf.size() * 2u);
            auto got = bf16_to_f32_vec(out_bf);

            std::vector<float> ref(static_cast<size_t>(M) * H, 0.0f);
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<float> rx(rin_ref.begin() + m * H, rin_ref.begin() + (m + 1u) * H);
                std::vector<float> mx(min_ref.begin() + m * H, min_ref.begin() + (m + 1u) * H);
                auto rlog = matvec_nt(rx, router_w_f32.data(), n_exp, H);
                float rmax = *std::max_element(rlog.begin(), rlog.end());
                std::vector<float> probs(n_exp);
                float sm = 0.0f;
                for (uint32_t e = 0; e < n_exp; ++e) { probs[e] = std::exp(rlog[e] - rmax); sm += probs[e]; }
                for (uint32_t e = 0; e < n_exp; ++e) probs[e] /= sm;
                std::vector<uint32_t> ord(n_exp);
                std::iota(ord.begin(), ord.end(), 0u);
                std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
                float wsum = 0.0f;
                for (uint32_t k = 0; k < top_k; ++k) wsum += probs[ord[k]];
                for (uint32_t k = 0; k < top_k; ++k) {
                    const uint32_t eid = ord[k];
                    const float wt = (probs[eid] / std::max(wsum, rtk.clamp_min)) * down_scale[eid];
                    auto mg = matvec_nt(mx, mg_f32[eid].data(), E_ffn, H);
                    auto mu = matvec_nt(mx, mu_f32[eid].data(), E_ffn, H);
                    std::vector<float> ma(E_ffn);
                    for (uint32_t j = 0; j < E_ffn; ++j) ma[j] = eval_glu_act(mg[j], GluAct::GeluTanh) * mu[j];
                    auto md = matvec_nt(ma, md_f32[eid].data(), H, E_ffn);
                    for (uint32_t h = 0; h < H; ++h) ref[static_cast<size_t>(m) * H + h] += wt * md[h];
                }
            }
            assert_accuracy_ok(ref, got, 0.998, "moe_geglu_dscale_decode");
        }

        // 2. Bucketed Prefill M=4 (moe_route_tokens + emit_moe_ffn_prefill_4core with GeluTanh + down_exps_scale)
        {
            const uint32_t M = 4u;
            auto min_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(M) * H, -0.7f, 0.7f));
            auto min_ref = bf16_to_f32_vec(min_bf);
            auto scores = make_rand_f32(rng, static_cast<size_t>(M) * n_exp, -1.5f, 1.5f);

            MoeRoutingParams rp;
            rp.n_experts = n_exp;
            rp.top_k = top_k;
            rp.gating_func = MoeGatingFunc::Softmax;
            rp.normalize_weights = true;
            MoeRouteResult route = moe_route_tokens(scores.data(), M, rp, false, nullptr, 2048u, down_scale.data());

            MoeScratchLayout ms = plan_moe_scratch_layout(M, H, E_ffn, top_k, 0u, false);
            uint64_t acur = 0;
            auto alloc_a = [&](uint64_t b) { uint64_t a = acur; acur = align_up(acur + b, 4096ULL); return a; };
            const uint64_t off_min = alloc_a(static_cast<uint64_t>(M) * H * 2ULL);
            const uint64_t off_out = alloc_a(static_cast<uint64_t>(M) * H * 2ULL);
            const uint64_t off_ms = alloc_a(ms.total_bytes);

            MoeFfnPrefillConfig pc;
            pc.M = M;
            pc.hidden_size = H;
            pc.ffn_exp_size = E_ffn;
            pc.group_size = gs;
            pc.gate_bits = 4u; pc.up_bits = 4u; pc.down_bits = 4u;
            pc.tag_weights = 9u;
            pc.gate_sliced = sl_g; pc.up_sliced = sl_u; pc.down_sliced = sl_d;
            pc.tag_act = 4u;
            pc.offset_norm_x = off_min;
            pc.offset_hidden = off_out;
            pc.offset_packed_in = off_ms + ms.packed_in;
            pc.offset_packed_swiglu = off_ms + ms.packed_swiglu;
            pc.offset_packed_out = off_ms + ms.packed_out;
            pc.fuse_residual_add = false;
            pc.glu_act = GluAct::GeluTanh;
            pc.emit_start_barrier = false;
            pc.emit_end_barrier = true;

            MultiCoreCmdBuffer cmd(CoreTopology{0, ncores});
            emit_moe_ffn_prefill_4core(cmd, pc, route);
            cmd.finalize();

            IsaEmulator emu;
            emu.alloc_region(4u, static_cast<size_t>(acur));
            emu.alloc_region(9u, static_cast<size_t>(wcur));
            emu.write_region(4u, off_min, min_bf.data(), min_bf.size() * 2u);
            emu.write_region(9u, off_sl_g, sl_g_bytes.data(), sl_g_bytes.size());
            emu.write_region(9u, off_sl_u, sl_u_bytes.data(), sl_u_bytes.size());
            emu.write_region(9u, off_sl_d, sl_d_bytes.data(), sl_d_bytes.size());

            run_emu_checked(emu, cmd, "moe_geglu_dscale_prefill");

            std::vector<uint16_t> out_bf(static_cast<size_t>(M) * H);
            emu.read_region(4u, off_out, out_bf.data(), out_bf.size() * 2u);
            auto got = bf16_to_f32_vec(out_bf);

            std::vector<float> ref(static_cast<size_t>(M) * H, 0.0f);
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<float> mx(min_ref.begin() + m * H, min_ref.begin() + (m + 1u) * H);
                for (uint32_t k = 0; k < top_k; ++k) {
                    const uint32_t eid = route.expert_ids[static_cast<size_t>(m) * top_k + k];
                    const float wt = route.expert_weights[static_cast<size_t>(m) * top_k + k];
                    auto mg = matvec_nt(mx, mg_f32[eid].data(), E_ffn, H);
                    auto mu = matvec_nt(mx, mu_f32[eid].data(), E_ffn, H);
                    std::vector<float> ma(E_ffn);
                    for (uint32_t j = 0; j < E_ffn; ++j) ma[j] = eval_glu_act(mg[j], GluAct::GeluTanh) * mu[j];
                    auto md = matvec_nt(ma, md_f32[eid].data(), H, E_ffn);
                    for (uint32_t h = 0; h < H; ++h) ref[static_cast<size_t>(m) * H + h] += wt * md[h];
                }
            }
            assert_accuracy_ok(ref, got, 0.998, "moe_geglu_dscale_prefill");
        }
    }
}

TEST_CASE(g3_rmsnorm_double_buffered_weight_scale_and_unweighted_1_2_4core) {
    // Regression test for emit_rmsnorm_4core double-buffered 16-lane path (max_m >= 8):
    // must honor weight_scale != 1.0f, has_weight=false, and out_row_stride_elems across 1/2/4 cores.
    const uint32_t H = 256u;
    const float eps = 1e-6f;
    for (uint32_t nc : {1u, 2u, 4u}) {
        const uint32_t M = 8u * nc; // Ensures max_m == 8 (triggers double-buffered 16-lane path)
        for (bool has_w : {true, false}) {
            const float wscale = has_w ? (1.0f / std::sqrt(static_cast<float>(H))) : 0.375f;
            uint32_t seed = 7700u + nc * 17u + (has_w ? 1u : 2u);
            auto next_f = [&](float lo, float hi) {
                seed = seed * 1664525u + 1013904223u;
                return lo + (hi - lo) * (static_cast<float>(seed & 0xFFFFu) / 65535.0f);
            };
            std::vector<float> x_f32(static_cast<size_t>(M) * H), g_f32(H);
            for (float& v : x_f32) v = next_f(-1.5f, 1.5f);
            for (float& v : g_f32) v = next_f(0.5f, 1.5f);
            auto x_bf = f32_to_bf16_vec(x_f32);
            auto x_ref = bf16_to_f32_vec(x_bf);

            const uint64_t off_in = 0u;
            const uint64_t off_out = ((static_cast<uint64_t>(x_bf.size()) * 2u + 512u + 63u) & ~63ULL);
            const uint64_t off_w = 0u;

            RmsNormConfig rn;
            rn.M = M;
            rn.hidden = H;
            rn.eps = eps;
            rn.has_weight = has_w;
            rn.weight_scale = wscale;
            rn.tag_input = 4u;
            rn.offset_input = off_in;
            rn.tag_weight = 9u;
            rn.offset_weight = off_w;
            rn.tag_output = 4u;
            rn.offset_output = off_out;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = 0x18;

            MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
            emit_rmsnorm_4core(cmd, rn);
            cmd.finalize();

            IsaEmulator emu;
            emu.alloc_region(4u, static_cast<size_t>(off_out + x_bf.size() * 2u + 4096u));
            emu.alloc_region(9u, static_cast<size_t>(H * 4u + 4096u));
            emu.write_region(4u, off_in, x_bf.data(), x_bf.size() * 2u);
            if (has_w) emu.write_region(9u, off_w, g_f32.data(), g_f32.size() * 4u);

            run_emu_checked(emu, cmd, "rmsnorm_db_weight_scale");

            std::vector<uint16_t> out_bf(static_cast<size_t>(M) * H);
            emu.read_region(4u, off_out, out_bf.data(), out_bf.size() * 2u);
            auto got = bf16_to_f32_vec(out_bf);

            std::vector<float> ref(static_cast<size_t>(M) * H);
            for (uint32_t m = 0; m < M; ++m) {
                double ss = 0.0;
                for (uint32_t h = 0; h < H; ++h) {
                    double v = x_ref[static_cast<size_t>(m) * H + h];
                    ss += v * v;
                }
                const double inv = 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(eps));
                for (uint32_t h = 0; h < H; ++h) {
                    const double gw = has_w ? (static_cast<double>(g_f32[h]) * wscale) : static_cast<double>(wscale);
                    ref[static_cast<size_t>(m) * H + h] =
                        static_cast<float>(x_ref[static_cast<size_t>(m) * H + h] * inv * gw);
                }
            }
            assert_accuracy_ok(ref, got, 0.9999, "rmsnorm_db_weight_scale");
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
                                                      bool distinct_mask_l1, bool with_down_scale,
                                                      MatchedLlmGraph& out_m) {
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
            ggml_tensor* m_wd_s = with_down_scale ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E) : nullptr;
            ggml_tensor* r_in = ggml_mul(ctx, ggml_scale(ctx, ggml_rms_norm(ctx, cur, 1e-6f), 1.0f / std::sqrt(float(H))), r_scale);
            ggml_tensor* probs = ggml_soft_max(ctx, ggml_mul_mat(ctx, r_w, r_in));
            ggml_tensor* sel = ggml_view_2d(ctx, ggml_argsort(ctx, probs, GGML_SORT_ORDER_DESC), K, M, E * 4, 0);
            ggml_tensor* wts = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, E, M), sel);
            wts = ggml_div(ctx, wts, ggml_sum_rows(ctx, ggml_reshape_2d(ctx, wts, K, M)));
            ggml_tensor* mn = make_rmsn(ctx, cur, m_pnw, 1e-6f);
            ggml_tensor* mn3 = ggml_reshape_3d(ctx, mn, H, 1, M);
            ggml_tensor* me_act = ggml_geglu_split(ctx, ggml_mul_mat_id(ctx, m_wg, mn3, sel), ggml_mul_mat_id(ctx, m_wu, mn3, sel));
            ggml_tensor* me = nullptr;
#ifdef CV84X6_GGML_HAS_MUL_MAT_ID_EXT
            me = with_down_scale
                ? ggml_mul_mat_id_ext(ctx, m_wd, me_act, sel, m_wd_s, nullptr)
                : ggml_mul_mat_id(ctx, m_wd, me_act, sel);
#else
            (void)m_wd_s;
            (void)with_down_scale;
            me = ggml_mul_mat_id(ctx, m_wd, me_act, sel);
#endif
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

    MatchedLlmGraph m_base, m_eps, m_fb, m_fs, m_nd, m_mask, m_dscale;
    build_and_match_dual_rope_parallel_moe(1e-6f, 1000000.0f, 1.0f, 64, true, false, m_base);
    ASSERT_TRUE(m_base.has_embd_norm);
    ASSERT_TRUE(m_base.has_parallel_dense_moe);
    ASSERT_EQ(m_base.layers.size(), 2u);
    ASSERT_TRUE(m_base.layers[0].is_parallel_dense_moe);
    ASSERT_TRUE(m_base.layers[0].parallel_moe.moe.router_pre_norm_w != nullptr);
    ASSERT_TRUE(m_base.layers[0].parallel_moe.moe.down_exps_scale == nullptr);
    ASSERT_EQ(static_cast<int>(m_base.layers[0].parallel_moe.dense_glu_act), static_cast<int>(GluAct::GeluTanh));

    build_and_match_dual_rope_parallel_moe(1e-5f, 1000000.0f, 1.0f, 64, true, false, m_eps);
    build_and_match_dual_rope_parallel_moe(1e-6f, 500000.0f, 1.0f, 64, true, false, m_fb);
    build_and_match_dual_rope_parallel_moe(1e-6f, 1000000.0f, 0.5f, 64, true, false, m_fs);
    build_and_match_dual_rope_parallel_moe(1e-6f, 1000000.0f, 1.0f, 32, true, false, m_nd);
    build_and_match_dual_rope_parallel_moe(1e-6f, 1000000.0f, 1.0f, 64, false, false, m_mask);
#ifdef CV84X6_GGML_HAS_MUL_MAT_ID_EXT
    build_and_match_dual_rope_parallel_moe(1e-6f, 1000000.0f, 1.0f, 64, true, true, m_dscale);
    ASSERT_TRUE(m_dscale.layers[0].parallel_moe.moe.down_exps_scale != nullptr);
#else
    (void)m_dscale;
#endif

    ASSERT_TRUE(m_base.structural_hash != m_eps.structural_hash);
    ASSERT_TRUE(m_base.structural_hash != m_fb.structural_hash);
    ASSERT_TRUE(m_base.structural_hash != m_fs.structural_hash);
    ASSERT_TRUE(m_base.structural_hash != m_nd.structural_hash);
    ASSERT_TRUE(m_base.structural_hash != m_mask.structural_hash);
#ifdef CV84X6_GGML_HAS_MUL_MAT_ID_EXT
    ASSERT_TRUE(m_base.structural_hash != m_dscale.structural_hash);
#endif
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

TEST_CASE(ggml_matcher_shortconv_plus_moe_and_crop_before_last_ffn) {
    auto build_and_match = [](uint32_t l_cache, bool with_bias, bool with_crop, MatchedLlmGraph& out_m) {
        ScopedGgmlCtx sc;
        ggml_context* ctx = sc.ctx;
        const int64_t H = 256, F = 512, E = 8, K = 2, ef = 256;
        const int64_t n_seqs = 2, n_tps = 2, M = n_seqs * n_tps, n_out = with_crop ? 2 : M;
        const int64_t nh = 4, nkv = 2, hd = 64, V = 512, max_seq = 64;
        const int64_t d_conv = static_cast<int64_t>(l_cache - 1u);

        ggml_tensor* tok_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, V);
        ggml_tensor* tok_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        ggml_tensor* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        ggml_tensor* kq_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, max_seq, M);
        ggml_tensor* out_ids = with_crop ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_out) : nullptr;
        ggml_tensor* s_copy = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 0);

        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_tensor* cur = ggml_get_rows(ctx, tok_w, tok_ids);

        auto add_shortconv = [&](ggml_tensor* x_in, uint32_t rs_head, int32_t rs_zero) -> ggml_tensor* {
            ggml_tensor* win = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, 3 * H);
            ggml_tensor* cw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, l_cache, H);
            ggml_tensor* wout = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, H);
            ggml_tensor* r_l = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv * H, 4);

            if (rs_zero >= 0) {
                ggml_tensor* zview = ggml_view_1d(ctx, r_l, d_conv * H, static_cast<size_t>(rs_zero) * r_l->nb[1]);
                ggml_build_forward_expand(gf, ggml_fill(ctx, zview, 0.0f));
            }
            ggml_tensor* bcx = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, win, x_in), 3 * H, n_tps, n_seqs);
            ggml_tensor* b = ggml_view_3d(ctx, bcx, H, n_tps, n_seqs, bcx->nb[1], bcx->nb[2], 0);
            ggml_tensor* c = ggml_view_3d(ctx, bcx, H, n_tps, n_seqs, bcx->nb[1], bcx->nb[2], H * sizeof(float));
            ggml_tensor* x = ggml_view_3d(ctx, bcx, H, n_tps, n_seqs, bcx->nb[1], bcx->nb[2], 2 * H * sizeof(float));
            ggml_tensor* bx = ggml_transpose(ctx, ggml_mul(ctx, b, x));
            ggml_tensor* rs_gr = ggml_get_rows(ctx, r_l, s_copy);
            ggml_build_forward_expand(gf, rs_gr);
            ggml_tensor* conv_rs = ggml_view_2d(ctx, r_l, d_conv * H, n_seqs, r_l->nb[1],
                                                static_cast<size_t>(rs_head) * r_l->nb[1]);
            ggml_tensor* conv_s = ggml_reshape_3d(ctx, conv_rs, d_conv, H, n_seqs);
            bx = ggml_concat(ctx, conv_s, bx, 0);
            ggml_tensor* new_s = ggml_view_3d(ctx, bx, d_conv, H, n_seqs, bx->nb[1], bx->nb[2], n_tps * bx->nb[0]);
            ggml_tensor* dst_s = ggml_view_2d(ctx, r_l, d_conv * H, n_seqs, r_l->nb[1],
                                              static_cast<size_t>(rs_head) * r_l->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_cont(ctx, new_s), dst_s));
            ggml_tensor* cout = ggml_ssm_conv(ctx, bx, cw);
            ggml_tensor* y = ggml_reshape_2d(ctx, ggml_mul(ctx, c, cout), H, M);
            return ggml_mul_mat(ctx, wout, y);
        };

        auto add_moe = [&](ggml_tensor* fn_in) -> ggml_tensor* {
            const int64_t rows = fn_in->ne[1];
            ggml_tensor* ginp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, E);
            ggml_tensor* gexp = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, H, ef, E);
            ggml_tensor* uexp = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, H, ef, E);
            ggml_tensor* dexp = ggml_new_tensor_3d(ctx, GGML_TYPE_Q6_K, ef, H, E);
            ggml_tensor* logits = ggml_mul_mat(ctx, ginp, fn_in);
            ggml_tensor* probs = ggml_sigmoid(ctx, logits);
            ggml_tensor* sel_p = probs;
            if (with_bias) {
                ggml_tensor* epb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
                sel_p = ggml_add(ctx, probs, epb);
            }
            ggml_tensor* sel = ggml_view_2d(ctx, ggml_argsort(ctx, sel_p, GGML_SORT_ORDER_DESC),
                                            K, rows, E * sizeof(int32_t), 0);
            ggml_tensor* w = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, E, rows), sel);
            w = ggml_div(ctx, w, ggml_clamp(ctx, ggml_sum_rows(ctx, w), 6.103515625e-5f, INFINITY));
            ggml_tensor* u = ggml_mul_mat_id(ctx, uexp, ggml_reshape_3d(ctx, fn_in, H, 1, rows), sel);
            ggml_tensor* g = ggml_mul_mat_id(ctx, gexp, ggml_reshape_3d(ctx, fn_in, H, 1, rows), sel);
            ggml_tensor* d = ggml_mul_mat_id(ctx, dexp, ggml_swiglu_split(ctx, g, u), sel);
            d = ggml_mul(ctx, d, ggml_reshape_3d(ctx, w, 1, K, rows));
            ggml_tensor* sum = ggml_view_2d(ctx, d, H, rows, d->nb[2], 0);
            for (int64_t k = 1; k < K; ++k) {
                sum = ggml_add(ctx, sum, ggml_view_2d(ctx, d, H, rows, d->nb[2], static_cast<size_t>(k) * d->nb[1]));
            }
            return sum;
        };

        // Layer 0: shortconv + Dense SwiGLU
        {
            ggml_tensor* anw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* fnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, F);
            ggml_tensor* wu = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, F);
            ggml_tensor* wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, F, H);
            cur = ggml_add(ctx, cur, add_shortconv(make_rmsn(ctx, cur, anw, 1e-5f), 1u, 0));
            ggml_tensor* fn = make_rmsn(ctx, cur, fnw, 1e-5f);
            cur = ggml_add(ctx, cur, ggml_mul_mat(ctx, wd, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, fn), ggml_mul_mat(ctx, wu, fn))));
        }

        // Layer 1: GQA Full Attention (head_dim=64) + Sparse MoE (SIGMOID + exp_probs_b)
        {
            ggml_tensor* anw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, nh * hd);
            ggml_tensor* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, H, nkv * hd);
            ggml_tensor* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, nkv * hd);
            ggml_tensor* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, nh * hd, H);
            ggml_tensor* qnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hd);
            ggml_tensor* knw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hd);
            ggml_tensor* k_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nkv * hd, max_seq);
            ggml_tensor* v_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nkv * hd, max_seq);
            ggml_tensor* fnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

            ggml_tensor* an = make_rmsn(ctx, cur, anw, 1e-5f);
            ggml_tensor* q = ggml_rope_ext(ctx, make_rmsn(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, an), hd, nh, M), qnw, 1e-5f),
                                           pos_ids, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, 10000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* k = ggml_rope_ext(ctx, make_rmsn(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, an), hd, nkv, M), knw, 1e-5f),
                                           pos_ids, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, 10000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* v = ggml_mul_mat(ctx, wv, an);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, ggml_reshape_2d(ctx, k, nkv * hd, M), k_idxs));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, v, k_idxs));
            ggml_tensor* kv_k = ggml_permute(ctx, ggml_reshape_3d(ctx, k_cache, hd, nkv, max_seq), 0, 2, 1, 3);
            ggml_tensor* kv_v = ggml_permute(ctx, ggml_reshape_3d(ctx, v_cache, hd, nkv, max_seq), 0, 2, 1, 3);
            ggml_tensor* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), kv_k, kv_v, kq_mask, 1.0f / std::sqrt(float(hd)), 0.0f, 0.0f);
            cur = ggml_add(ctx, cur, ggml_mul_mat(ctx, wo, ggml_reshape_2d(ctx, fa, nh * hd, M)));
            cur = ggml_add(ctx, cur, add_moe(make_rmsn(ctx, cur, fnw, 1e-5f)));
        }

        // Layer 2: shortconv + Sparse MoE
        {
            ggml_tensor* anw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* fnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            cur = ggml_add(ctx, cur, add_shortconv(make_rmsn(ctx, cur, anw, 1e-5f), 1u, 0));
            cur = ggml_add(ctx, cur, add_moe(make_rmsn(ctx, cur, fnw, 1e-5f)));
        }

        // Layer 3 (last): shortconv + optional crop_before_last_ffn + Sparse MoE
        {
            ggml_tensor* anw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* fnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor* prev_cur = cur;
            ggml_tensor* sc_out = add_shortconv(make_rmsn(ctx, cur, anw, 1e-5f), 1u, 0);
            if (with_crop) {
                sc_out = ggml_get_rows(ctx, sc_out, out_ids);
                prev_cur = ggml_get_rows(ctx, prev_cur, out_ids);
            }
            cur = ggml_add(ctx, prev_cur, sc_out);
            cur = ggml_add(ctx, cur, add_moe(make_rmsn(ctx, cur, fnw, 1e-5f)));
        }

        ggml_tensor* onw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor* lm_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, H, V);
        cur = ggml_mul_mat(ctx, lm_w, make_rmsn(ctx, cur, onw, 1e-5f));
        ggml_build_forward_expand(gf, cur);

        ASSERT_TRUE(match_transformer_llm_graph(gf, out_m));
    };

    MatchedLlmGraph m_full, m_crop, m_k4;
    build_and_match(3u, true, false, m_full);
    build_and_match(3u, true, true, m_crop);
    build_and_match(4u, true, false, m_k4);

    ASSERT_EQ(m_full.layers.size(), 4u);
    ASSERT_TRUE(m_full.has_shortconv);
    ASSERT_TRUE(m_full.has_moe);
    ASSERT_TRUE(!m_full.crop_before_last_ffn);
    ASSERT_TRUE(m_full.layers[0].is_shortconv && !m_full.layers[0].is_moe);
    ASSERT_TRUE(!m_full.layers[1].is_shortconv && m_full.layers[1].is_moe);
    ASSERT_EQ(m_full.layers[1].head_dim, 64u);
    ASSERT_EQ(static_cast<uint32_t>(m_full.layers[1].moe.gating_func),
              static_cast<uint32_t>(MoeGatingFunc::Sigmoid));
    ASSERT_TRUE(m_full.layers[1].moe.exp_probs_b != nullptr);
    ASSERT_TRUE(m_full.layers[1].moe.normalize_weights);
    ASSERT_TRUE(m_full.layers[2].is_shortconv && m_full.layers[2].is_moe);
    ASSERT_EQ(m_full.layers[2].shortconv_n_seqs, 2u);
    ASSERT_EQ(m_full.layers[2].shortconv_rs_head, 1u);
    ASSERT_EQ(m_full.layers[2].shortconv_rs_zero, 0);
    ASSERT_TRUE(m_full.layers[3].is_shortconv && m_full.layers[3].is_moe);

    ASSERT_TRUE(m_crop.has_shortconv && m_crop.has_moe && m_crop.crop_before_last_ffn);
    ASSERT_EQ(m_crop.M, 4u);
    ASSERT_EQ(m_crop.n_outputs, 2u);
    ASSERT_TRUE(m_crop.inp_out_ids != nullptr);
    // Changing shortconv_kernel must change structural_hash (zero cache collision)
    ASSERT_TRUE(m_full.structural_hash != m_k4.structural_hash);
}

#endif // CV84X6_HAS_GGML_PLAN

TEST_CASE(g3_transformer_layer_shortconv_and_sub256_kv_write) {
    // Part A: TransformerLayerConfig with is_shortconv=true across 1/2/4-core, multi-stream (n_seqs=2),
    // verifying emit_transformer_attn_and_resnorm_4core against exact FP32 CPU reference under poisoned DDR!
    for (uint32_t nc : {1u, 2u, 4u}) {
        DetRng rng(0x5C0A0000ULL + nc);
        const uint32_t H = 128, K = 3, d_conv = K - 1u, n_seqs = 2, n_tps = 2, M = n_seqs * n_tps;
        const uint32_t slot_stride = align_up(d_conv * H * 4u, 256u);

        NeuronLayout nl = plan_neuron_layout(M, H, 256u, 4u, 2u, 64u, false, 0, 0, 0, false, false, 0, 0,
                                             /*allocate_shortconv=*/true);
        RopeMaskLayout rl = plan_rope_mask_layout(M, 64u, 64u);

        std::vector<float> x_f(M * H), anw(H), fnw(H), win_f(3 * H * H), wout_f(H * H);
        std::vector<float> cw_f(K * H), st_init(n_seqs * d_conv * H);
        for (auto& v : x_f) v = rng.uniform_f32(-1.0f, 1.0f);
        for (auto& v : anw) v = rng.uniform_f32(0.7f, 1.3f);
        for (auto& v : fnw) v = rng.uniform_f32(0.7f, 1.3f);
        for (auto& v : win_f) v = rng.uniform_f32(-0.15f, 0.15f);
        for (auto& v : wout_f) v = rng.uniform_f32(-0.15f, 0.15f);
        for (auto& v : cw_f) v = rng.uniform_f32(-0.5f, 0.5f);
        for (auto& v : st_init) v = rng.uniform_f32(-0.5f, 0.5f);

        std::vector<uint16_t> x_bf(M * H), win_bf(3 * H * H), wout_bf(H * H);
        for (size_t i = 0; i < x_f.size(); ++i) x_bf[i] = f32_to_bf16(x_f[i]);
        for (size_t i = 0; i < win_f.size(); ++i) win_bf[i] = f32_to_bf16(win_f[i]);
        for (size_t i = 0; i < wout_f.size(); ++i) wout_bf[i] = f32_to_bf16(wout_f[i]);

        // CPU FP32 reference
        std::vector<float> norm0(M * H);
        for (uint32_t m = 0; m < M; ++m) {
            float ss = 0.0f;
            for (uint32_t j = 0; j < H; ++j) ss += x_f[m * H + j] * x_f[m * H + j];
            const float inv = 1.0f / std::sqrt(ss / float(H) + 1e-5f);
            for (uint32_t j = 0; j < H; ++j) norm0[m * H + j] = x_f[m * H + j] * inv * anw[j];
        }
        std::vector<float> bcx_ref(M * 3 * H, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < 3 * H; ++n) {
                float s = 0.0f;
                for (uint32_t k = 0; k < H; ++k) s += norm0[m * H + k] * win_f[n * H + k];
                bcx_ref[m * 3 * H + n] = s;
            }
        }
        std::vector<float> sc_out_ref(M * H, 0.0f);
        std::vector<float> st_ref = st_init;
        cpu_ref_gated_shortconv(bcx_ref.data(), cw_f.data(), st_ref.data(),
                                H, K, n_seqs, n_tps, true, sc_out_ref.data());
        std::vector<float> hid_ref(M * H, 0.0f), norm1_ref(M * H, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < H; ++n) {
                float s = 0.0f;
                for (uint32_t k = 0; k < H; ++k) s += sc_out_ref[m * H + k] * wout_f[n * H + k];
                hid_ref[m * H + n] = x_f[m * H + n] + s;
            }
            float ss = 0.0f;
            for (uint32_t j = 0; j < H; ++j) ss += hid_ref[m * H + j] * hid_ref[m * H + j];
            const float inv = 1.0f / std::sqrt(ss / float(H) + 1e-5f);
            for (uint32_t j = 0; j < H; ++j) norm1_ref[m * H + j] = hid_ref[m * H + j] * inv * fnw[j];
        }

        // Pack Tag 9 (weights), Tag 13 (aux conv_w), Tag 14 (state)
        const uint64_t off_anw = 0;
        const uint64_t off_fnw = align_up(H * 4u, 256u);
        const uint64_t off_win = align_up(off_fnw + H * 4u, 256u);
        const uint64_t off_wout = align_up(off_win + win_bf.size() * 2u, 256u);
        const size_t w_bytes = align_up(off_wout + wout_bf.size() * 2u, 4096u);

        TransformerLayerConfig tcfg;
        tcfg.M = M;
        tcfg.hidden_size = H;
        tcfg.rms_eps = 1e-5f;
        tcfg.is_shortconv = true;
        tcfg.shortconv_has_state = true;
        tcfg.shortconv_kernel = K;
        tcfg.shortconv_n_seqs = n_seqs;
        tcfg.shortconv_conv_w_tag = 13u;
        tcfg.shortconv_state_layer_offset = 0;
        tcfg.shortconv_state_slot_stride = slot_stride;
        tcfg.quant.is_shortconv = true;
        tcfg.quant.sc_in_bits = 16u;
        tcfg.quant.sc_out_bits = 16u;
        tcfg.neuron = nl;
        tcfg.rope_mask = rl;
        tcfg.weights.attn_norm_w = off_anw;
        tcfg.weights.ffn_norm_w = off_fnw;
        tcfg.weights.sc_in_w = off_win;
        tcfg.weights.sc_out_w = off_wout;
        tcfg.weights.sc_conv_w = 0;

        MultiCoreCmdBuffer cmd(nc, 0);
        uint16_t msg = 0x18;
        emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
        cmd.finalize();

        IsaEmulator emu;
        emu.alloc_region(kTagActNeuron, static_cast<size_t>(nl.total_bytes));
        std::vector<uint8_t> poison_act(static_cast<size_t>(nl.total_bytes), 0x7Fu);
        emu.write_region(kTagActNeuron, 0u, poison_act.data(), poison_act.size());
        emu.write_region(kTagActNeuron, nl.hidden, x_bf.data(), x_bf.size() * 2u);

        emu.alloc_region(kTagLayerWeights, w_bytes);
        emu.write_region(kTagLayerWeights, off_anw, anw.data(), anw.size() * 4u);
        emu.write_region(kTagLayerWeights, off_fnw, fnw.data(), fnw.size() * 4u);
        emu.write_region(kTagLayerWeights, off_win, win_bf.data(), win_bf.size() * 2u);
        emu.write_region(kTagLayerWeights, off_wout, wout_bf.data(), wout_bf.size() * 2u);

        emu.alloc_region(13u, align_up(cw_f.size() * 4u, 4096u));
        emu.write_region(13u, 0u, cw_f.data(), cw_f.size() * 4u);

        emu.alloc_region(kTagGdnConvState, static_cast<size_t>(n_seqs) * slot_stride);
        for (uint32_t s = 0; s < n_seqs; ++s) {
            emu.write_region(kTagGdnConvState, static_cast<uint64_t>(s) * slot_stride,
                             st_init.data() + s * d_conv * H, d_conv * H * 4u);
        }

        run_emu_checked(emu, cmd, "transformer_layer_shortconv_multistream");

        std::vector<uint16_t> h_bf(M * H), n_bf(M * H);
        emu.read_region(kTagActNeuron, nl.hidden, h_bf.data(), h_bf.size() * 2u);
        emu.read_region(kTagActNeuron, nl.norm, n_bf.data(), n_bf.size() * 2u);
        std::vector<float> got_hid(M * H), got_norm(M * H), got_st(n_seqs * d_conv * H);
        for (size_t i = 0; i < M * H; ++i) {
            got_hid[i] = bf16_to_f32(h_bf[i]);
            got_norm[i] = bf16_to_f32(n_bf[i]);
        }
        for (uint32_t s = 0; s < n_seqs; ++s) {
            emu.read_region(kTagGdnConvState, static_cast<uint64_t>(s) * slot_stride,
                            got_st.data() + s * d_conv * H, d_conv * H * 4u);
        }
        assert_accuracy_ok(hid_ref, got_hid, 0.999, "layer_shortconv_hidden");
        assert_accuracy_ok(norm1_ref, got_norm, 0.999, "layer_shortconv_norm");
        assert_accuracy_ok(st_ref, got_st, 0.9995, "layer_shortconv_state");
    }

    // Part B: head_dim=64 odd-cell kv_write_sub256_offs={0, 128} multi-stream CB decode G2/G3 check!
    {
        DetRng rng(0x640DD256ULL);
        const uint32_t M = 2, n_streams = 2, nh = 4, nkv = 2, D = 64, max_seq = 64, kv_bucket = 64;
        const uint64_t kv_stream_bytes = static_cast<uint64_t>(nkv) * max_seq * D * 2ULL;

        GqaAttentionConfig ga;
        ga.M = M;
        ga.kv_bucket = kv_bucket;
        ga.max_seq = max_seq;
        ga.n_heads = nh;
        ga.n_kv_heads = nkv;
        ga.head_dim = D;
        ga.rotary_dim = D;
        ga.has_rope = false;
        ga.has_qk_norm = false;
        ga.attn_scale = 1.0f / std::sqrt(float(D));
        ga.n_streams = n_streams;
        ga.per_stream_kv_read = true;
        ga.per_token_kv_write = true;
        ga.kv_read_tags[0] = 5u; ga.kv_read_tags[1] = 6u;
        ga.kv_write_tags[0] = 22u; ga.kv_write_tags[1] = 23u;
        // Stream 0 writes even cell 2 (256B aligned -> sub=0); Stream 1 writes odd cell 1 (128B -> sub=128)
        ga.kv_write_sub256_offs[0] = 0u;
        ga.kv_write_sub256_offs[1] = 128u;
        ga.tag_q = ga.tag_k = ga.tag_v = ga.tag_out = kTagActNeuron;
        ga.offset_q = 0;
        ga.offset_k = 4096;
        ga.offset_v = 8192;
        ga.offset_out = 12288;
        ga.tag_rope_mask = kTagRopeMask;
        ga.offset_attn_mask = 0;
        ga.kv_ready_msg_id = 0x18;
        ga.barrier_msg_id = 0x19;

        MultiCoreCmdBuffer cmd(4, 0);
        emit_gqa_attention_4core(cmd, ga);
        cmd.finalize();

        IsaEmulator emu;
        emu.alloc_region(kTagActNeuron, 16384u);
        std::vector<uint16_t> q_bf(M * nh * D), k_bf(M * nkv * D), v_bf(M * nkv * D);
        for (auto& x : q_bf) x = f32_to_bf16(rng.uniform_f32(-0.5f, 0.5f));
        for (auto& x : k_bf) x = f32_to_bf16(rng.uniform_f32(-0.5f, 0.5f));
        for (auto& x : v_bf) x = f32_to_bf16(rng.uniform_f32(-0.5f, 0.5f));
        emu.write_region(kTagActNeuron, ga.offset_q, q_bf.data(), q_bf.size() * 2u);
        emu.write_region(kTagActNeuron, ga.offset_k, k_bf.data(), k_bf.size() * 2u);
        emu.write_region(kTagActNeuron, ga.offset_v, v_bf.data(), v_bf.size() * 2u);

        const size_t rm_bytes = align_up(M * kv_bucket * 4u, 4096u);
        emu.alloc_region(kTagRopeMask, rm_bytes);
        std::vector<float> mask(M * kv_bucket, -1e9f);
        mask[0 * kv_bucket + 2] = 0.0f;
        mask[1 * kv_bucket + 1] = 0.0f;
        emu.write_region(kTagRopeMask, 0u, mask.data(), mask.size() * 4u);

        emu.alloc_region(5u, static_cast<size_t>(kv_stream_bytes * 2u));
        emu.alloc_region(6u, static_cast<size_t>(kv_stream_bytes * 2u));
        emu.alloc_region(22u, static_cast<size_t>(kv_stream_bytes * 2u));
        emu.alloc_region(23u, static_cast<size_t>(kv_stream_bytes * 2u));
        for (uint32_t kh = 0; kh < nkv; ++kh) {
            const uint64_t h_off = static_cast<uint64_t>(kh) * max_seq * D * 2ULL;
            emu.write_region(5u, h_off + 2ULL * D * 2ULL, v_bf.data() + (0 * nkv + kh) * D, D * 2u);
            emu.write_region(6u, h_off + 1ULL * D * 2ULL, v_bf.data() + (1 * nkv + kh) * D, D * 2u);
        }

        run_emu_checked(emu, cmd, "gqa_head64_sub256_kv_write");

        // Verify exact KV write landed at offset 0 on Tag 22 (even cell) and offset +128B on Tag 23 (odd cell)!
        std::vector<uint16_t> w0_got(D), w1_got(D);
        for (uint32_t kh = 0; kh < nkv; ++kh) {
            const uint64_t h_off = static_cast<uint64_t>(kh) * max_seq * D * 2ULL;
            emu.read_region(22u, h_off + 0ULL, w0_got.data(), D * 2u);
            emu.read_region(23u, h_off + 128ULL, w1_got.data(), D * 2u);
            const uint16_t* k0_exp = k_bf.data() + (0 * nkv + kh) * D;
            const uint16_t* k1_exp = k_bf.data() + (1 * nkv + kh) * D;
            for (uint32_t d = 0; d < D; ++d) {
                ASSERT_EQ(w0_got[d], k0_exp[d]);
                ASSERT_EQ(w1_got[d], k1_exp[d]);
            }
        }
    }
}

TEST_CASE(bidir_attention_per_head_rel_pos_bias_1_2_4_cores) {
    DetRng rng(0xB1D175AAULL);
    const uint32_t S = 24, H = 6, D = 64;
    uint32_t kv_bucket = 0, b_kv = 0;
    plan_bidir_attention_scratch(S, D, kv_bucket, b_kv);
    (void)b_kv;

    std::vector<uint16_t> q_bf(S * H * D), k_bf(S * H * D), v_bf(S * H * D);
    for (auto& x : q_bf) x = f32_to_bf16(rng.uniform_f32(-0.5f, 0.5f));
    for (auto& x : k_bf) x = f32_to_bf16(rng.uniform_f32(-0.5f, 0.5f));
    for (auto& x : v_bf) x = f32_to_bf16(rng.uniform_f32(-0.5f, 0.5f));

    std::vector<float> mask(static_cast<size_t>(H) * S * kv_bucket, -1e9f);
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t i = 0; i < S; ++i) {
            for (uint32_t j = 0; j < S; ++j) {
                const float b = 0.3f * std::cos(0.4f * static_cast<float>(int(j) - int(i)) + 0.5f * float(h));
                mask[(static_cast<size_t>(h) * S + i) * kv_bucket + j] = (j >= S - 2u) ? -1e9f : b;
            }
        }
    }

    // Exact FP32 reference
    std::vector<float> ref(static_cast<size_t>(S) * H * D, 0.0f);
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t i = 0; i < S; ++i) {
            std::vector<float> sc(S, 0.0f);
            float m = -1e30f;
            for (uint32_t j = 0; j < S; ++j) {
                double acc = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    acc += static_cast<double>(bf16_to_f32(q_bf[(i * H + h) * D + d])) *
                           static_cast<double>(bf16_to_f32(k_bf[(j * H + h) * D + d]));
                }
                sc[j] = static_cast<float>(acc) + mask[(static_cast<size_t>(h) * S + i) * kv_bucket + j];
                m = std::max(m, sc[j]);
            }
            double sum = 0.0;
            for (uint32_t j = 0; j < S; ++j) { sc[j] = std::exp(sc[j] - m); sum += sc[j]; }
            for (uint32_t d = 0; d < D; ++d) {
                double o = 0.0;
                for (uint32_t j = 0; j < S; ++j) {
                    o += (sc[j] / sum) * static_cast<double>(bf16_to_f32(v_bf[(j * H + h) * D + d]));
                }
                ref[(i * H + h) * D + d] = static_cast<float>(o);
            }
        }
    }

    const uint64_t q_bytes = align_up(static_cast<uint64_t>(S) * H * D * 2ULL, 4096ULL);
    const uint64_t kv_scr_bytes = align_up(static_cast<uint64_t>(H) * kv_bucket * D * 2ULL, 4096ULL);
    const uint64_t off_q = 0, off_k = q_bytes, off_v = 2u * q_bytes;
    const uint64_t off_k_scr = 3u * q_bytes, off_v_scr = off_k_scr + kv_scr_bytes;
    const uint64_t off_out = off_v_scr + kv_scr_bytes;
    const uint64_t head_stride = static_cast<uint64_t>(S) * kv_bucket * sizeof(float);

    for (uint32_t nc : {1u, 2u, 4u}) {
        BidirAttentionConfig ba;
        ba.S = S; ba.n_heads = H; ba.n_kv_heads = H; ba.head_dim = D;
        ba.attn_scale = 1.0f;
        ba.qkv_planar = true;
        ba.apply_rope = false;
        ba.tag_act = kTagActNeuron;
        ba.offset_q = off_q; ba.offset_k = off_k; ba.offset_v = off_v;
        ba.offset_k_scratch = off_k_scr; ba.offset_v_scratch = off_v_scr;
        ba.offset_out = off_out;
        ba.tag_rope_mask = kTagRopeMask;
        ba.offset_attn_mask = 0;
        ba.attn_mask_head_stride = head_stride;

        MultiCoreCmdBuffer cmd(nc, 0);
        emit_bidir_attention_4core(cmd, ba);
        cmd.finalize();

        IsaEmulator emu;
        emu.alloc_region(kTagActNeuron, static_cast<size_t>(off_out + q_bytes));
        emu.alloc_region(kTagRopeMask, align_up(mask.size() * sizeof(float), 4096u));
        emu.write_region(kTagActNeuron, off_q, q_bf.data(), q_bf.size() * 2u);
        emu.write_region(kTagActNeuron, off_k, k_bf.data(), k_bf.size() * 2u);
        emu.write_region(kTagActNeuron, off_v, v_bf.data(), v_bf.size() * 2u);
        emu.write_region(kTagRopeMask, 0, mask.data(), mask.size() * sizeof(float));

        run_emu_checked(emu, cmd, ("bidir_attn_t5_rel_bias_" + std::to_string(nc) + "c").c_str());

        std::vector<uint16_t> got_bf(S * H * D);
        emu.read_region(kTagActNeuron, off_out, got_bf.data(), got_bf.size() * 2u);
        std::vector<float> got(got_bf.size());
        for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(got_bf[i]);
        double dot = 0.0, nr = 0.0, ng = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            dot += static_cast<double>(ref[i]) * got[i];
            nr += static_cast<double>(ref[i]) * ref[i];
            ng += static_cast<double>(got[i]) * got[i];
        }
        const double cos = dot / std::sqrt(nr * ng + 1e-30);
        ASSERT_TRUE(cos > 0.9998);
    }
}

TEST_CASE(gated_shortconv_l7_multi_stream_124_core) {
    DetRng rng(2026122901ULL);
    const uint32_t H = 256;
    const uint32_t K = 7; // L_cache=7, d_conv=6
    const uint32_t d_conv = K - 1u;

    struct Case { uint32_t n_seqs; uint32_t n_tok; };
    const Case cases[] = {{1u, 1u}, {1u, 9u}, {4u, 1u}, {4u, 5u}};

    for (const auto& cs : cases) {
        const uint32_t M = cs.n_seqs * cs.n_tok;
        const auto bcx_f = make_rand_f32(rng, static_cast<size_t>(M) * 3u * H, -0.7f, 0.7f);
        const auto bcx_bf = f32_to_bf16_vec(bcx_f);
        const auto bcx_q = bf16_to_f32_vec(bcx_bf);
        const auto cw = make_rand_f32(rng, static_cast<size_t>(K) * H, -0.5f, 0.5f);
        const auto st_init = make_rand_f32(rng, static_cast<size_t>(cs.n_seqs) * d_conv * H, -0.6f, 0.6f);

        std::vector<float> ref_state = st_init;
        std::vector<float> ref_out(static_cast<size_t>(M) * H, 0.0f);
        cpu_ref_gated_shortconv(bcx_q.data(), cw.data(), ref_state.data(),
                                H, K, cs.n_seqs, cs.n_tok, true, ref_out.data());

        const uint64_t bcx_b = align_up(static_cast<uint64_t>(M) * 3u * H * 2ULL, 4096ULL);
        const uint64_t out_b = align_up(static_cast<uint64_t>(M) * H * 2ULL, 4096ULL);
        const uint64_t slot_stride = align_up(static_cast<uint64_t>(d_conv) * H * 4ULL, 256ULL);
        const uint64_t state_b = align_up(static_cast<uint64_t>(cs.n_seqs) * slot_stride, 4096ULL);

        for (uint32_t nc : {1u, 2u, 4u}) {
            GatedShortConvConfig sc;
            sc.hidden = H;
            sc.conv_kernel = K;
            sc.n_seqs = cs.n_seqs;
            sc.n_seq_tokens = cs.n_tok;
            sc.has_state = true;
            sc.tag_act = kTagActNeuron;
            sc.offset_bcx = 0;
            sc.offset_out = bcx_b;
            sc.tag_weights = 16u;
            sc.offset_conv_w = 0;
            sc.conv_w_role = PatchRole::None;
            sc.tag_conv_state = kTagGdnConvState;
            sc.offset_conv_state = 0;
            sc.conv_state_slot_stride = slot_stride;
            sc.conv_state_role = PatchRole::None;

            MultiCoreCmdBuffer cmd(nc, 0);
            emit_gated_shortconv_4core(cmd, sc);
            cmd.finalize();

            IsaEmulator emu;
            emu.alloc_region(kTagActNeuron, static_cast<size_t>(bcx_b + out_b));
            emu.alloc_region(16u, align_up(cw.size() * 4u, 4096u));
            emu.alloc_region(kTagGdnConvState, static_cast<size_t>(state_b));
            emu.write_region(kTagActNeuron, 0, bcx_bf.data(), bcx_bf.size() * 2u);
            emu.write_region(16u, 0, cw.data(), cw.size() * 4u);
            for (uint32_t s = 0; s < cs.n_seqs; ++s) {
                emu.write_region(kTagGdnConvState, static_cast<uint64_t>(s) * slot_stride,
                                 st_init.data() + static_cast<size_t>(s) * d_conv * H,
                                 static_cast<size_t>(d_conv) * H * 4u);
            }

            run_emu_checked(emu, cmd, ("shortconv_l7_s" + std::to_string(cs.n_seqs) + "_t" +
                                       std::to_string(cs.n_tok) + "_" + std::to_string(nc) + "c").c_str());

            std::vector<uint16_t> got_bf(static_cast<size_t>(M) * H);
            emu.read_region(kTagActNeuron, bcx_b, got_bf.data(), got_bf.size() * 2u);
            const auto got = bf16_to_f32_vec(got_bf);
            double dot = 0.0, nr = 0.0, ng = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                ASSERT_TRUE(std::isfinite(got[i]));
                dot += static_cast<double>(ref_out[i]) * got[i];
                nr += static_cast<double>(ref_out[i]) * ref_out[i];
                ng += static_cast<double>(got[i]) * got[i];
            }
            ASSERT_TRUE(dot / std::sqrt(nr * ng + 1e-30) > 0.9998);

            for (uint32_t s = 0; s < cs.n_seqs; ++s) {
                std::vector<float> got_st(static_cast<size_t>(d_conv) * H);
                emu.read_region(kTagGdnConvState, static_cast<uint64_t>(s) * slot_stride,
                                got_st.data(), got_st.size() * 4u);
                const float* exp_st = ref_state.data() + static_cast<size_t>(s) * d_conv * H;
                for (size_t i = 0; i < got_st.size(); ++i) {
                    ASSERT_NEAR(got_st[i], exp_st[i], 1e-4f);
                }
            }
        }
    }
}

TEST_CASE(gated_conv2d_dw_124_core) {
    DetRng rng(2026122902ULL);
    struct Case { uint32_t gh; uint32_t gw; uint32_t H; uint32_t kh; uint32_t kw; bool spatial; };
    const Case cases[] = {
        {8u, 8u, 128u, 3u, 3u, true},
        {5u, 10u, 256u, 3u, 3u, true},
        {4u, 6u, 128u, 1u, 1u, false},
    };

    for (const auto& cs : cases) {
        const uint32_t S = cs.gh * cs.gw;
        const auto proj_f = make_rand_f32(rng, static_cast<size_t>(S) * 3u * cs.H, -0.8f, 0.8f);
        const auto proj_bf = f32_to_bf16_vec(proj_f);
        const auto proj_q = bf16_to_f32_vec(proj_bf);
        const auto cw = make_rand_f32(rng, static_cast<size_t>(cs.kh) * cs.kw * cs.H, -0.5f, 0.5f);

        std::vector<float> ref(static_cast<size_t>(S) * cs.H, 0.0f);
        cpu_ref_gated_conv2d_dw(proj_q.data(), cs.spatial ? cw.data() : nullptr,
                                cs.gh, cs.gw, cs.H, cs.kh, cs.kw, cs.spatial, ref.data());

        const uint64_t in_b = align_up(static_cast<uint64_t>(S) * 3u * cs.H * 2ULL, 4096ULL);
        const uint64_t out_b = align_up(static_cast<uint64_t>(S) * cs.H * 2ULL, 4096ULL);

        for (uint32_t nc : {1u, 2u, 4u}) {
            GatedConv2dDwConfig cfg;
            cfg.grid_h = cs.gh;
            cfg.grid_w = cs.gw;
            cfg.hidden = cs.H;
            cfg.kh = cs.kh;
            cfg.kw = cs.kw;
            cfg.has_spatial_conv = cs.spatial;
            cfg.tag_act = kTagActNeuron;
            cfg.offset_proj = 0;
            cfg.offset_out = in_b;
            cfg.tag_weights = 18u;
            cfg.offset_conv_w = 0;

            MultiCoreCmdBuffer cmd(nc, 0);
            emit_gated_conv2d_dw_4core(cmd, cfg);
            cmd.finalize();

            IsaEmulator emu;
            emu.alloc_region(kTagActNeuron, static_cast<size_t>(in_b + out_b));
            emu.alloc_region(18u, align_up(std::max<size_t>(4096u, cw.size() * 4u), 4096u));
            emu.write_region(kTagActNeuron, 0, proj_bf.data(), proj_bf.size() * 2u);
            if (cs.spatial) emu.write_region(18u, 0, cw.data(), cw.size() * 4u);

            run_emu_checked(emu, cmd, ("gated_conv2d_dw_" + std::to_string(cs.gh) + "x" +
                                       std::to_string(cs.gw) + "_" + std::to_string(nc) + "c").c_str());

            std::vector<uint16_t> got_bf(static_cast<size_t>(S) * cs.H);
            emu.read_region(kTagActNeuron, in_b, got_bf.data(), got_bf.size() * 2u);
            const auto got = bf16_to_f32_vec(got_bf);
            double dot = 0.0, nr = 0.0, ng = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                ASSERT_TRUE(std::isfinite(got[i]));
                dot += static_cast<double>(ref[i]) * got[i];
                nr += static_cast<double>(ref[i]) * ref[i];
                ng += static_cast<double>(got[i]) * got[i];
            }
            ASSERT_TRUE(dot / std::sqrt(nr * ng + 1e-30) > 0.9998);
        }
    }
}

TEST_CASE(vit_spatial_interleave_2x2_124_core) {
    DetRng rng(2026122903ULL);
    const uint32_t gh = 6, gw = 8, H = 64;
    const uint32_t S = gh * gw;
    const auto in_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(S) * H, -2.0f, 2.0f));

    std::vector<uint16_t> ref_bf(in_bf.size(), 0);
    for (uint32_t by = 0; by < gh / 2u; ++by) {
        for (uint32_t bx = 0; bx < gw / 2u; ++bx) {
            const uint32_t dst_blk = by * (gw / 2u) + bx;
            for (uint32_t dy = 0; dy < 2u; ++dy) {
                for (uint32_t dx = 0; dx < 2u; ++dx) {
                    const uint32_t src_tok = (2u * by + dy) * gw + (2u * bx + dx);
                    const uint32_t dst_tok = dst_blk * 4u + dy * 2u + dx;
                    std::memcpy(ref_bf.data() + static_cast<size_t>(dst_tok) * H,
                                in_bf.data() + static_cast<size_t>(src_tok) * H,
                                H * sizeof(uint16_t));
                }
            }
        }
    }

    const uint64_t bytes = align_up(static_cast<uint64_t>(S) * H * 2ULL, 4096ULL);
    for (uint32_t nc : {1u, 2u, 4u}) {
        VitSpatialInterleave2x2Config il;
        il.grid_h = gh;
        il.grid_w = gw;
        il.hidden = H;
        il.tag_input = kTagActNeuron;
        il.offset_input = 0;
        il.tag_output = kTagActNeuron;
        il.offset_output = bytes;

        MultiCoreCmdBuffer cmd(nc, 0);
        emit_vit_spatial_interleave_2x2_4core(cmd, il);
        cmd.finalize();

        IsaEmulator emu;
        emu.alloc_region(kTagActNeuron, static_cast<size_t>(2u * bytes));
        emu.write_region(kTagActNeuron, 0, in_bf.data(), in_bf.size() * 2u);
        run_emu_checked(emu, cmd, ("vit_interleave_2x2_" + std::to_string(nc) + "c").c_str());

        std::vector<uint16_t> got_bf(in_bf.size());
        emu.read_region(kTagActNeuron, bytes, got_bf.data(), got_bf.size() * 2u);
        ASSERT_TRUE(got_bf == ref_bf);
    }
}

TEST_CASE(vision_attention_gqa_qk_norm_124_core) {
    DetRng rng(2026122904ULL);
    const uint32_t S = 19; // Non-multiple of 16 -> exercises tail zero-pad & tail mask
    const uint32_t n_heads = 16, n_kv_heads = 8, D = 64;
    const uint32_t H = n_heads * D;
    const uint32_t H_kv = n_kv_heads * D;
    const float eps = 1e-6f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    const auto q_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(S) * H, -0.8f, 0.8f));
    const auto k_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(S) * H_kv, -0.8f, 0.8f));
    const auto v_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(S) * H_kv, -0.8f, 0.8f));
    const auto qnw = make_rand_f32(rng, D, 0.5f, 1.5f);
    const auto knw = make_rand_f32(rng, D, 0.5f, 1.5f);
    const auto q_f = bf16_to_f32_vec(q_bf);
    const auto k_f = bf16_to_f32_vec(k_bf);
    const auto v_f = bf16_to_f32_vec(v_bf);

    auto rms_norm_heads = [&](const std::vector<float>& src, const std::vector<float>& w, uint32_t nh) {
        std::vector<float> dst(src.size());
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t h = 0; h < nh; ++h) {
                const float* r = src.data() + (static_cast<size_t>(s) * nh + h) * D;
                float ms = 0.0f;
                for (uint32_t d = 0; d < D; ++d) ms += r[d] * r[d];
                const float inv = 1.0f / std::sqrt(ms / static_cast<float>(D) + eps);
                float* o = dst.data() + (static_cast<size_t>(s) * nh + h) * D;
                for (uint32_t d = 0; d < D; ++d) o[d] = r[d] * inv * w[d];
            }
        }
        return dst;
    };
    const auto qn = rms_norm_heads(q_f, qnw, n_heads);
    const auto kn = rms_norm_heads(k_f, knw, n_kv_heads);

    std::vector<float> ref(static_cast<size_t>(S) * H, 0.0f);
    cpu_ref_bidir_attention(qn.data(), kn.data(), v_f.data(), nullptr,
                            S, S, n_heads, n_kv_heads, D, scale, ref.data());

    uint32_t s_pad = 0, b_kv = 0;
    plan_vision_attention_scratch(S, D, s_pad, b_kv);
    std::vector<float> tmask(b_kv, 0.0f);
    const uint32_t valid_tail = S % b_kv;
    for (uint32_t i = 0; i < b_kv; ++i) {
        tmask[i] = (valid_tail == 0 || i < valid_tail) ? 0.0f : -1e9f;
    }

    const uint64_t q_b = align_up(static_cast<uint64_t>(S) * H * 2ULL, 4096ULL);
    const uint64_t kv_in_b = align_up(static_cast<uint64_t>(S) * H_kv * 2ULL, 4096ULL);
    const uint64_t kv_scr_b = align_up(static_cast<uint64_t>(n_heads) * s_pad * D * 2ULL, 4096ULL);
    const uint64_t off_k = q_b;
    const uint64_t off_v = off_k + kv_in_b;
    const uint64_t off_krot = off_v + kv_in_b;
    const uint64_t off_vpad = off_krot + kv_scr_b;
    const uint64_t off_out = off_vpad + kv_scr_b;
    const uint64_t w_stride = align_up(D * 4ULL, 256ULL);

    for (uint32_t nc : {1u, 2u, 4u}) {
        VisionAttentionConfig va;
        va.S = S;
        va.S_kv = S;
        va.n_heads = n_heads;
        va.n_kv_heads = n_kv_heads;
        va.head_dim = D;
        va.apply_rope = false;
        va.qkv_planar = true;
        va.attn_scale = scale;
        va.has_qk_norm = true;
        va.rms_eps = eps;
        va.tag_act = kTagActNeuron;
        va.offset_qkv = 0;
        va.offset_k_in = off_k;
        va.offset_v_in = off_v;
        va.offset_k_rot = off_krot;
        va.offset_v_pad = off_vpad;
        va.offset_out = off_out;
        va.tag_qk_norm_w = kTagLayerWeights;
        va.offset_q_norm_w = 0;
        va.offset_k_norm_w = w_stride;
        va.tag_rope_mask = kTagRopeMask;
        va.offset_tail_mask = 0;

        MultiCoreCmdBuffer cmd(nc, 0);
        emit_vision_attention_4core(cmd, va);
        cmd.finalize();

        IsaEmulator emu;
        emu.alloc_region(kTagActNeuron, static_cast<size_t>(off_out + q_b));
        emu.alloc_region(kTagLayerWeights, static_cast<size_t>(align_up(2u * w_stride, 4096ULL)));
        emu.alloc_region(kTagRopeMask, align_up(tmask.size() * 4u, 4096u));
        emu.write_region(kTagActNeuron, 0, q_bf.data(), q_bf.size() * 2u);
        emu.write_region(kTagActNeuron, off_k, k_bf.data(), k_bf.size() * 2u);
        emu.write_region(kTagActNeuron, off_v, v_bf.data(), v_bf.size() * 2u);
        emu.write_region(kTagLayerWeights, 0, qnw.data(), qnw.size() * 4u);
        emu.write_region(kTagLayerWeights, w_stride, knw.data(), knw.size() * 4u);
        emu.write_region(kTagRopeMask, 0, tmask.data(), tmask.size() * 4u);

        run_emu_checked(emu, cmd, ("vision_attn_gqa_qknorm_" + std::to_string(nc) + "c").c_str());

        std::vector<uint16_t> got_bf(static_cast<size_t>(S) * H);
        emu.read_region(kTagActNeuron, off_out, got_bf.data(), got_bf.size() * 2u);
        const auto got = bf16_to_f32_vec(got_bf);
        double dot = 0.0, nr = 0.0, ng = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            ASSERT_TRUE(std::isfinite(got[i]));
            dot += static_cast<double>(ref[i]) * got[i];
            nr += static_cast<double>(ref[i]) * ref[i];
            ng += static_cast<double>(got[i]) * got[i];
        }
        ASSERT_TRUE(dot / std::sqrt(nr * ng + 1e-30) > 0.9995);
    }
}

TEST_CASE(g3_local_mix_lerp_value_residual_scaled_residuals_and_relusqr) {
    DetRng rng(0x5C01BEEFULL);

    // 1. Channel-wise local_mix lerp (1/2/4 cores, bit-identical across core counts)
    for (uint32_t M : {1u, 19u}) {
        const uint32_t H = 256u;
        const auto ya_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(M) * H, -1.2f, 1.2f));
        const auto yc_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(M) * H, -1.2f, 1.2f));
        const auto mw = make_rand_f32(rng, H, -0.5f, 1.5f);
        const auto ya_f = bf16_to_f32_vec(ya_bf);
        const auto yc_f = bf16_to_f32_vec(yc_bf);
        std::vector<float> ref(static_cast<size_t>(M) * H, 0.0f);
        cpu_ref_local_mix_lerp(ya_f.data(), yc_f.data(), mw.data(), M, H, ref.data());

        std::vector<uint16_t> baseline_bf;
        for (uint32_t nc : {1u, 2u, 4u}) {
            LocalMixLerpConfig cfg;
            cfg.M = M;
            cfg.hidden = H;
            cfg.tag_act = 4u;
            cfg.offset_y_attn = 0ULL;
            cfg.offset_y_conv = align_up(static_cast<uint64_t>(M) * H * 2ULL, 4096ULL);
            cfg.offset_out = cfg.offset_y_attn; // Test in-place aliasing
            cfg.tag_weights = 9u;
            cfg.offset_mix_w = 0ULL;

            MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
            cmd.emit_all_cores_barrier(0x18);
            emit_local_mix_lerp_4core(cmd, cfg);
            cmd.finalize();

            IsaEmulator emu;
            emu.alloc_region(4u, static_cast<size_t>(cfg.offset_y_conv + align_up(static_cast<uint64_t>(M) * H * 2ULL, 4096ULL)));
            emu.alloc_region(9u, 4096u);
            emu.write_region(4u, cfg.offset_y_attn, ya_bf.data(), ya_bf.size() * 2u);
            emu.write_region(4u, cfg.offset_y_conv, yc_bf.data(), yc_bf.size() * 2u);
            emu.write_region(9u, 0ULL, mw.data(), mw.size() * 4u);
            run_emu_checked(emu, cmd, "local_mix_lerp");

            std::vector<uint16_t> got_bf(static_cast<size_t>(M) * H);
            emu.read_region(4u, cfg.offset_out, got_bf.data(), got_bf.size() * 2u);
            assert_accuracy_ok(ref, bf16_to_f32_vec(got_bf), 0.9995, "local_mix_lerp");
            if (baseline_bf.empty()) {
                baseline_bf = got_bf;
            } else {
                ASSERT_TRUE(baseline_bf == got_bf);
            }
        }
    }

    // 2. Gated cross-layer Value Residual (both n_kv=12 local and n_kv=4 global, 1/2/4 cores, bit-identical)
    for (uint32_t n_kv : {12u, 4u}) {
        for (uint32_t M : {1u, 19u}) {
            const uint32_t n_kv_0 = 12u;
            const uint32_t D = 64u;
            const uint32_t z_dim = n_kv * (1u + n_kv_0);
            const uint32_t z_stride = static_cast<uint32_t>(align_up(z_dim, 64u));
            const float z_scale = 1.0f / std::sqrt(768.0f);
            const float gate_scale = 2.0f;

            const auto v_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(M) * n_kv * D, -1.0f, 1.0f));
            const auto v0_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(M) * n_kv_0 * D, -1.0f, 1.0f));
            const auto z_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(M) * z_stride, -12.0f, 12.0f));
            const auto lam = make_rand_f32(rng, static_cast<size_t>(n_kv) * n_kv_0, -0.5f, 0.5f);

            const auto v_f = bf16_to_f32_vec(v_bf);
            const auto v0_f = bf16_to_f32_vec(v0_bf);
            const auto z_f = bf16_to_f32_vec(z_bf);
            std::vector<float> ref(static_cast<size_t>(M) * n_kv * D, 0.0f);
            cpu_ref_value_residual(v_f.data(), v0_f.data(), z_f.data(), lam.data(),
                                   M, n_kv, n_kv_0, D, z_stride, z_scale, gate_scale, ref.data());

            std::vector<uint16_t> baseline_bf;
            for (uint32_t nc : {1u, 2u, 4u}) {
                ValueResidualConfig cfg;
                cfg.M = M;
                cfg.n_kv = n_kv;
                cfg.n_kv_0 = n_kv_0;
                cfg.head_dim = D;
                cfg.z_stride = z_stride;
                cfg.z_scale = z_scale;
                cfg.gate_scale = gate_scale;
                cfg.tag_act = 4u;
                cfg.offset_v_in = 0ULL;
                cfg.offset_v0 = align_up(v_bf.size() * 2ULL, 4096ULL);
                cfg.offset_z = cfg.offset_v0 + align_up(v0_bf.size() * 2ULL, 4096ULL);
                cfg.offset_v_out = cfg.offset_v_in; // Test in-place aliasing
                cfg.tag_lambda = 9u;
                cfg.offset_lambda = 0ULL;

                MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
                cmd.emit_all_cores_barrier(0x18);
                emit_value_residual_4core(cmd, cfg);
                cmd.finalize();

                IsaEmulator emu;
                emu.alloc_region(4u, static_cast<size_t>(cfg.offset_z + align_up(z_bf.size() * 2ULL, 4096ULL)));
                emu.alloc_region(9u, 4096u);
                emu.write_region(4u, cfg.offset_v_in, v_bf.data(), v_bf.size() * 2u);
                emu.write_region(4u, cfg.offset_v0, v0_bf.data(), v0_bf.size() * 2u);
                emu.write_region(4u, cfg.offset_z, z_bf.data(), z_bf.size() * 2u);
                emu.write_region(9u, 0ULL, lam.data(), lam.size() * 4u);
                run_emu_checked(emu, cmd, "value_residual");

                std::vector<uint16_t> got_bf(v_bf.size());
                emu.read_region(4u, cfg.offset_v_out, got_bf.data(), got_bf.size() * 2u);
                assert_accuracy_ok(ref, bf16_to_f32_vec(got_bf), 0.999, "value_residual");
                if (baseline_bf.empty()) {
                    baseline_bf = got_bf;
                } else {
                    ASSERT_TRUE(baseline_bf == got_bf);
                }
            }
        }
    }

    // 3. Scaled ResidualAdd & Scaled ResidualRmsNorm (1/2/4 cores)
    for (uint32_t M : {1u, 17u}) {
        const uint32_t H = 256u;
        const float sa = std::sqrt(3.0f / 4.0f);
        const float sb = std::sqrt(1.0f / 4.0f);
        const auto a_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(M) * H, -1.5f, 1.5f));
        const auto b_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(M) * H, -1.5f, 1.5f));
        const auto nw = make_rand_f32(rng, H, 0.5f, 1.5f);
        const auto a_f = bf16_to_f32_vec(a_bf);
        const auto b_f = bf16_to_f32_vec(b_bf);

        std::vector<float> ref_sum(static_cast<size_t>(M) * H);
        std::vector<float> ref_norm(static_cast<size_t>(M) * H);
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<float> row(H);
            for (uint32_t h = 0; h < H; ++h) {
                row[h] = sa * a_f[static_cast<size_t>(m) * H + h] + sb * b_f[static_cast<size_t>(m) * H + h];
                ref_sum[static_cast<size_t>(m) * H + h] = row[h];
            }
            const auto rn = rmsnorm_1d(row, nw.data(), 1e-6f);
            std::memcpy(ref_norm.data() + static_cast<size_t>(m) * H, rn.data(), H * sizeof(float));
        }

        for (uint32_t nc : {1u, 2u, 4u}) {
            ResidualRmsNormConfig rr;
            rr.M = M;
            rr.hidden = H;
            rr.eps = 1e-6f;
            rr.scale_a = sa;
            rr.scale_b = sb;
            rr.tag_a = 4u;
            rr.tag_b = 4u;
            rr.tag_weight = 9u;
            rr.tag_hidden_out = 4u;
            rr.tag_norm_out = 4u;
            rr.offset_a = 0ULL;
            rr.offset_b = align_up(a_bf.size() * 2ULL, 4096ULL);
            rr.offset_hidden_out = rr.offset_b + align_up(b_bf.size() * 2ULL, 4096ULL);
            rr.offset_norm_out = rr.offset_hidden_out + align_up(a_bf.size() * 2ULL, 4096ULL);
            rr.offset_weight = 0ULL;

            ResidualAddConfig ra;
            ra.M = M;
            ra.hidden = H;
            ra.scale_a = sa;
            ra.scale_b = sb;
            ra.tag_a = 4u;
            ra.tag_b = 4u;
            ra.tag_output = 4u;
            ra.offset_a = rr.offset_a;
            ra.offset_b = rr.offset_b;
            ra.offset_output = rr.offset_norm_out + align_up(a_bf.size() * 2ULL, 4096ULL);
            ra.barrier_msg_id = 0x1A;

            MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
            cmd.emit_all_cores_barrier(0x18);
            emit_residual_rmsnorm_4core(cmd, rr);
            emit_residual_add_4core(cmd, ra);
            cmd.finalize();

            IsaEmulator emu;
            emu.alloc_region(4u, static_cast<size_t>(ra.offset_output + align_up(a_bf.size() * 2ULL, 4096ULL)));
            emu.alloc_region(9u, 4096u);
            emu.write_region(4u, rr.offset_a, a_bf.data(), a_bf.size() * 2u);
            emu.write_region(4u, rr.offset_b, b_bf.data(), b_bf.size() * 2u);
            emu.write_region(9u, 0ULL, nw.data(), nw.size() * 4u);
            run_emu_checked(emu, cmd, "scaled_residuals");

            std::vector<uint16_t> h_bf(a_bf.size()), n_bf(a_bf.size()), r_bf(a_bf.size());
            emu.read_region(4u, rr.offset_hidden_out, h_bf.data(), h_bf.size() * 2u);
            emu.read_region(4u, rr.offset_norm_out, n_bf.data(), n_bf.size() * 2u);
            emu.read_region(4u, ra.offset_output, r_bf.data(), r_bf.size() * 2u);
            assert_accuracy_ok(ref_sum, bf16_to_f32_vec(h_bf), 0.9995, "scaled_res_rmsnorm_sum");
            assert_accuracy_ok(ref_norm, bf16_to_f32_vec(n_bf), 0.9995, "scaled_res_rmsnorm_norm");
            assert_accuracy_ok(ref_sum, bf16_to_f32_vec(r_bf), 0.9995, "scaled_res_add");
        }
    }

    // 4. Fused DQ2 Gated ReLU^2 FFN (GluAct::ReluSqr, 1/2/4 cores)
    for (uint32_t M : {1u, 9u}) {
        const uint32_t K = 128u, N = 128u;
        const auto x_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(M) * K, -0.8f, 0.8f));
        const auto x_f = bf16_to_f32_vec(x_bf);
        const auto gw = make_rand_dq2_weight(rng, N, K, 8u, 32u, kSymZpQ8_0);
        const auto uw = make_rand_dq2_weight(rng, N, K, 8u, 32u, kSymZpQ8_0);
        auto dequant_w8_sym = [](const Dq2PackedWeight& pw) {
            std::vector<float> out(static_cast<size_t>(pw.N) * pw.K);
            const uint32_t ng = pw.K / pw.group_size;
            const float zp = bf16_to_f32(pw.sym_zp_bf16);
            for (uint32_t n = 0; n < pw.N; ++n) {
                for (uint32_t k = 0; k < pw.K; ++k) {
                    const float sc = bf16_to_f32(pw.scale_bf16[static_cast<size_t>(n) * ng + k / pw.group_size]);
                    out[static_cast<size_t>(n) * pw.K + k] =
                        (static_cast<float>(pw.weights[static_cast<size_t>(n) * pw.K + k]) - zp) * sc;
                }
            }
            return out;
        };
        const auto gw_f = dequant_w8_sym(gw);
        const auto uw_f = dequant_w8_sym(uw);

        std::vector<float> ref(static_cast<size_t>(M) * N);
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<float> xm(x_f.begin() + static_cast<ptrdiff_t>(m * K),
                                  x_f.begin() + static_cast<ptrdiff_t>((m + 1u) * K));
            const auto gv = matvec_nt(xm, gw_f.data(), N, K);
            const auto uv = matvec_nt(xm, uw_f.data(), N, K);
            for (uint32_t n = 0; n < N; ++n) {
                ref[static_cast<size_t>(m) * N + n] = eval_glu_act(gv[n], GluAct::ReluSqr) * uv[n];
            }
        }

        for (uint32_t nc : {1u, 2u, 4u}) {
            Dq2FusedSwiGluConfig fg;
            fg.M = M;
            fg.K = K;
            fg.N = N;
            fg.group_size = 32u;
            fg.gate_bits = 8u;
            fg.up_bits = 8u;
            fg.gate_sym_zp_bf16 = kSymZpQ8_0;
            fg.up_sym_zp_bf16 = kSymZpQ8_0;
            fg.act = GluAct::ReluSqr;
            fg.tag_input = 4u;
            fg.tag_output = 4u;
            fg.tag_weight = 9u;
            fg.tag_scale_zp = 9u;
            fg.offset_input = 0ULL;
            fg.offset_output = align_up(x_bf.size() * 2ULL, 4096ULL);
            fg.offset_gate_w = 0ULL;
            fg.offset_gate_q = align_up(gw.weights.size(), 256ULL);
            fg.offset_up_w = align_up(fg.offset_gate_q + gw.scale_bf16.size() * 2ULL, 256ULL);
            fg.offset_up_q = align_up(fg.offset_up_w + uw.weights.size(), 256ULL);

            MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
            cmd.emit_all_cores_barrier(0x18);
            emit_dq2_fused_swiglu_4core(cmd, fg);
            cmd.finalize();

            IsaEmulator emu;
            emu.alloc_region(4u, static_cast<size_t>(fg.offset_output + align_up(static_cast<uint64_t>(M) * N * 2ULL, 4096ULL)));
            emu.alloc_region(9u, static_cast<size_t>(align_up(fg.offset_up_q + uw.scale_bf16.size() * 2ULL, 4096ULL)));
            emu.write_region(4u, fg.offset_input, x_bf.data(), x_bf.size() * 2u);
            upload_dq2_weight(emu, 9u, fg.offset_gate_w, 9u, fg.offset_gate_q, gw);
            upload_dq2_weight(emu, 9u, fg.offset_up_w, 9u, fg.offset_up_q, uw);
            run_emu_checked(emu, cmd, "dq2_fused_relusqr");

            std::vector<uint16_t> y_bf(static_cast<size_t>(M) * N);
            emu.read_region(4u, fg.offset_output, y_bf.data(), y_bf.size() * 2u);
            assert_accuracy_ok(ref, bf16_to_f32_vec(y_bf), 0.999, "dq2_fused_relusqr");
        }
    }
}

TEST_CASE(bidir_attn_streaming_kv_prefix_and_gate_124_core) {
    DetRng rng(2027010101ULL);
    struct Case {
        const char* name;
        uint32_t S, kv_prefix, H_q, H_kv, D, gate_stride;
        bool has_gate;
    };
    const Case cases[] = {
        {"codec_swa_s6_p29", 6u, 29u, 8u, 2u, 64u, 64u, true},
        {"depth_bidir_s12_p0", 12u, 0u, 32u, 8u, 32u, 64u, true},
        {"enc_swa_s40_p31", 40u, 31u, 8u, 4u, 96u, 0u, false},
    };

    for (const auto& cs : cases) {
        const uint32_t S = cs.S;
        const uint32_t P = cs.kv_prefix;
        const uint32_t S_kv = P + S;
        const uint32_t H_q = cs.H_q;
        const uint32_t H_kv = cs.H_kv;
        const uint32_t D = cs.D;
        const uint32_t gqa = H_q / H_kv;
        const uint32_t q_dim = H_q * D;
        const uint32_t kv_dim = H_kv * D;
        uint32_t kv_bucket = 0, b_kv = 0;
        plan_bidir_attention_scratch(S_kv, D, kv_bucket, b_kv);

        const auto q_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(S) * q_dim, -0.7f, 0.7f));
        const auto k_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(S) * kv_dim, -0.7f, 0.7f));
        const auto v_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(S) * kv_dim, -0.7f, 0.7f));
        const auto kp_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(P) * kv_dim, -0.7f, 0.7f));
        const auto vp_bf = f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(P) * kv_dim, -0.7f, 0.7f));
        const auto q_nw = make_rand_f32(rng, D, 0.7f, 1.3f);
        const auto k_nw = make_rand_f32(rng, D, 0.7f, 1.3f);
        const uint32_t g_str = cs.has_gate ? cs.gate_stride : 0u;
        const auto gate_bf = cs.has_gate
                                 ? f32_to_bf16_vec(make_rand_f32(rng, static_cast<size_t>(S) * g_str, -2.5f, 2.5f))
                                 : std::vector<uint16_t>{};

        const uint32_t half_d = D / 2u;
        std::vector<float> cos_b(static_cast<size_t>(S) * half_d), sin_b(static_cast<size_t>(S) * half_d);
        for (uint32_t t = 0; t < S; ++t) {
            for (uint32_t j = 0; j < half_d; ++j) {
                const float ang = static_cast<float>(t + 5u) / std::pow(10000.0f, 2.0f * j / static_cast<float>(D));
                cos_b[static_cast<size_t>(t) * half_d + j] = std::cos(ang);
                sin_b[static_cast<size_t>(t) * half_d + j] = std::sin(ang);
            }
        }
        std::vector<float> mask(static_cast<size_t>(S) * kv_bucket, -1e9f);
        for (uint32_t q = 0; q < S; ++q) {
            for (uint32_t k = 0; k < S_kv; ++k) {
                // Causal SWA when P > 0, full bidirectional when P == 0
                if (P == 0u || (k <= P + q && (P + q - k) <= P)) {
                    mask[static_cast<size_t>(q) * kv_bucket + k] = 0.0f;
                }
            }
        }

        // Exact FP32 CPU reference
        const float eps = 1e-5f;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        auto rms_neox = [&](const uint16_t* row_bf, const std::vector<float>& nw, uint32_t t) {
            std::vector<float> x(D);
            double s2 = 0.0;
            for (uint32_t d = 0; d < D; ++d) { x[d] = bf16_to_f32(row_bf[d]); s2 += x[d] * x[d]; }
            const float inv = 1.0f / std::sqrt(static_cast<float>(s2 / D) + eps);
            for (uint32_t d = 0; d < D; ++d) x[d] = x[d] * inv * nw[d];
            std::vector<float> r(D);
            for (uint32_t j = 0; j < half_d; ++j) {
                const float c = cos_b[static_cast<size_t>(t) * half_d + j];
                const float s = sin_b[static_cast<size_t>(t) * half_d + j];
                r[j] = x[j] * c - x[j + half_d] * s;
                r[j + half_d] = x[j] * s + x[j + half_d] * c;
            }
            return r;
        };
        std::vector<float> k_all(static_cast<size_t>(S_kv) * kv_dim);
        std::vector<float> v_all(static_cast<size_t>(S_kv) * kv_dim);
        for (uint32_t p = 0; p < P; ++p) {
            for (uint32_t i = 0; i < kv_dim; ++i) {
                k_all[static_cast<size_t>(p) * kv_dim + i] = bf16_to_f32(kp_bf[static_cast<size_t>(p) * kv_dim + i]);
                v_all[static_cast<size_t>(p) * kv_dim + i] = bf16_to_f32(vp_bf[static_cast<size_t>(p) * kv_dim + i]);
            }
        }
        for (uint32_t t = 0; t < S; ++t) {
            for (uint32_t kh = 0; kh < H_kv; ++kh) {
                auto kr = rms_neox(k_bf.data() + static_cast<size_t>(t) * kv_dim + kh * D, k_nw, t);
                for (uint32_t d = 0; d < D; ++d) {
                    k_all[static_cast<size_t>(P + t) * kv_dim + kh * D + d] = kr[d];
                    v_all[static_cast<size_t>(P + t) * kv_dim + kh * D + d] =
                        bf16_to_f32(v_bf[static_cast<size_t>(t) * kv_dim + kh * D + d]);
                }
            }
        }
        std::vector<float> ref_out(static_cast<size_t>(S) * q_dim, 0.0f);
        for (uint32_t qh = 0; qh < H_q; ++qh) {
            const uint32_t kh = qh / gqa;
            for (uint32_t t = 0; t < S; ++t) {
                auto qr = rms_neox(q_bf.data() + static_cast<size_t>(t) * q_dim + qh * D, q_nw, t);
                std::vector<float> sc(S_kv);
                float mx = -1e30f;
                for (uint32_t k = 0; k < S_kv; ++k) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        dot += static_cast<double>(qr[d]) * k_all[static_cast<size_t>(k) * kv_dim + kh * D + d];
                    }
                    sc[k] = static_cast<float>(dot) * scale + mask[static_cast<size_t>(t) * kv_bucket + k];
                    mx = std::max(mx, sc[k]);
                }
                double sum = 0.0;
                for (uint32_t k = 0; k < S_kv; ++k) { sc[k] = std::exp(sc[k] - mx); sum += sc[k]; }
                float g_mul = 1.0f;
                if (cs.has_gate) {
                    const float gv = bf16_to_f32(gate_bf[static_cast<size_t>(t) * g_str + qh]);
                    g_mul = 1.0f / (1.0f + std::exp(-gv));
                }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < S_kv; ++k) {
                        acc += (sc[k] / sum) * v_all[static_cast<size_t>(k) * kv_dim + kh * D + d];
                    }
                    ref_out[static_cast<size_t>(t) * q_dim + qh * D + d] = static_cast<float>(acc) * g_mul;
                }
            }
        }

        const uint64_t q_b = align_up(static_cast<uint64_t>(S) * q_dim * 2ULL, 4096ULL);
        const uint64_t kv_b = align_up(static_cast<uint64_t>(S) * kv_dim * 2ULL, 4096ULL);
        const uint64_t scr_b = align_up(static_cast<uint64_t>(H_kv) * kv_bucket * D * 2ULL, 4096ULL);
        const uint64_t gate_b = cs.has_gate ? align_up(static_cast<uint64_t>(S) * g_str * 2ULL, 4096ULL) : 4096ULL;
        const uint64_t st_b = align_up(std::max<uint64_t>(4096ULL, static_cast<uint64_t>(P) * kv_dim * 2ULL), 4096ULL);

        const uint64_t off_q = 0, off_k = q_b, off_v = off_k + kv_b, off_gate = off_v + kv_b;
        const uint64_t off_k_scr = off_gate + gate_b, off_v_scr = off_k_scr + scr_b;
        const uint64_t off_out = off_v_scr + scr_b;
        const uint64_t off_cos = 0, off_sin = align_up(cos_b.size() * 4ULL, 4096ULL);
        const uint64_t off_mask = off_sin + align_up(sin_b.size() * 4ULL, 4096ULL);
        const uint64_t off_qnw = 0, off_knw = align_up(D * 4ULL, 256ULL);

        for (uint32_t nc : {1u, 2u, 4u}) {
            BidirAttentionConfig ba;
            ba.S = S; ba.n_heads = H_q; ba.n_kv_heads = H_kv; ba.head_dim = D; ba.rotary_dim = D;
            ba.attn_scale = scale;
            ba.qkv_planar = true;
            ba.apply_rope = true;
            ba.rope_interleaved = false;
            ba.qk_norm = BidirNormKind::RmsNorm;
            ba.qk_norm_eps = eps;
            ba.tag_act = kTagActNeuron;
            ba.offset_q = off_q; ba.offset_k = off_k; ba.offset_v = off_v;
            ba.offset_k_scratch = off_k_scr; ba.offset_v_scratch = off_v_scr;
            ba.offset_out = off_out;
            ba.tag_qk_norm_w = kTagLayerWeights;
            ba.offset_q_norm_w = off_qnw; ba.offset_k_norm_w = off_knw;
            ba.tag_rope_mask = kTagRopeMask;
            ba.offset_rope_cos = off_cos; ba.offset_rope_sin = off_sin; ba.offset_attn_mask = off_mask;
            ba.kv_prefix = P;
            ba.write_kv_state_out = (P > 0u);
            ba.tag_kv_state = 14u;
            ba.offset_k_state_in = 0ULL; ba.offset_v_state_in = st_b;
            ba.offset_k_state_out = 0ULL; ba.offset_v_state_out = st_b;
            ba.has_attn_gate = cs.has_gate;
            ba.offset_attn_gate = off_gate;
            ba.attn_gate_stride = g_str;

            MultiCoreCmdBuffer cmd(nc, 0);
            emit_bidir_attention_4core(cmd, ba);
            cmd.finalize();

            IsaEmulator emu;
            emu.alloc_region(kTagActNeuron, static_cast<size_t>(off_out + q_b));
            emu.alloc_region(kTagLayerWeights, 4096u);
            emu.alloc_region(kTagRopeMask, static_cast<size_t>(off_mask + align_up(mask.size() * 4ULL, 4096ULL)));
            if (P > 0u) emu.alloc_region(14u, static_cast<size_t>(2u * st_b));
            emu.write_region(kTagActNeuron, off_q, q_bf.data(), q_bf.size() * 2u);
            emu.write_region(kTagActNeuron, off_k, k_bf.data(), k_bf.size() * 2u);
            emu.write_region(kTagActNeuron, off_v, v_bf.data(), v_bf.size() * 2u);
            if (cs.has_gate) emu.write_region(kTagActNeuron, off_gate, gate_bf.data(), gate_bf.size() * 2u);
            emu.write_region(kTagLayerWeights, off_qnw, q_nw.data(), q_nw.size() * 4u);
            emu.write_region(kTagLayerWeights, off_knw, k_nw.data(), k_nw.size() * 4u);
            emu.write_region(kTagRopeMask, off_cos, cos_b.data(), cos_b.size() * 4u);
            emu.write_region(kTagRopeMask, off_sin, sin_b.data(), sin_b.size() * 4u);
            emu.write_region(kTagRopeMask, off_mask, mask.data(), mask.size() * 4u);
            if (P > 0u) {
                emu.write_region(14u, 0ULL, kp_bf.data(), kp_bf.size() * 2u);
                emu.write_region(14u, st_b, vp_bf.data(), vp_bf.size() * 2u);
            }

            run_emu_checked(emu, cmd, (std::string(cs.name) + "_" + std::to_string(nc) + "c").c_str());

            std::vector<uint16_t> got_bf(static_cast<size_t>(S) * q_dim);
            emu.read_region(kTagActNeuron, off_out, got_bf.data(), got_bf.size() * 2u);
            assert_accuracy_ok(ref_out, bf16_to_f32_vec(got_bf), 0.9995, cs.name);

            if (P > 0u) {
                std::vector<uint16_t> got_k(static_cast<size_t>(P) * kv_dim);
                std::vector<uint16_t> got_v(static_cast<size_t>(P) * kv_dim);
                emu.read_region(14u, 0ULL, got_k.data(), got_k.size() * 2u);
                emu.read_region(14u, st_b, got_v.data(), got_v.size() * 2u);
                std::vector<float> ref_k(k_all.begin() + static_cast<ptrdiff_t>(S * kv_dim), k_all.end());
                std::vector<float> ref_v(v_all.begin() + static_cast<ptrdiff_t>(S * kv_dim), v_all.end());
                assert_accuracy_ok(ref_k, bf16_to_f32_vec(got_k), 0.9995, "k_state_out");
                assert_accuracy_ok(ref_v, bf16_to_f32_vec(got_v), 0.9995, "v_state_out");
            }
        }
    }
}

int main() {
    return test_fw::run_all("test_jit_bidir_shortconv");
}
