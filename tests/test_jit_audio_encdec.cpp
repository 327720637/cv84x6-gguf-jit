#include "test_framework.hpp"

#include "cv84x6/isa.hpp"
#include "cv84x6/jit_audio_encdec.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/types.hpp"
#include "isa_emulator.hpp"
#include "isa_verifier.hpp"

#ifdef CV84X6_HAS_GGML_PLAN
#include "cv84x6/ggml_graph_plan.hpp"
#include "ggml.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

using namespace cv84x6;

namespace {

std::vector<float> rand_vec(size_t n, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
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

void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

uint16_t f32_to_f16_simple(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

// Synthetic Q5_0 raw blocks [N, K]
std::vector<uint8_t> make_synthetic_q5_0(uint32_t N, uint32_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ddist(0.01f, 0.25f);
    std::uniform_int_distribution<int> qdist(0, 31);
    const size_t nb = (static_cast<size_t>(N) * K) / 32u;
    std::vector<uint8_t> raw(nb * 22u, 0u);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* blk = raw.data() + b * 22u;
        write_u16_le(blk, f32_to_f16_simple(ddist(rng)));
        uint32_t qh = 0;
        uint8_t* qs = blk + 6;
        for (int j = 0; j < 16; ++j) {
            const uint32_t q0 = static_cast<uint32_t>(qdist(rng));
            const uint32_t q1 = static_cast<uint32_t>(qdist(rng));
            qs[j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
            if (q0 & 0x10u) qh |= (1u << j);
            if (q1 & 0x10u) qh |= (1u << (j + 16));
        }
        write_u32_le(blk + 2, qh);
    }
    return raw;
}

} // namespace

// ============================================================================
// 1. G2 + G3 Verification of 1/2/4-Core 1D Convolution (stride=1 & stride=2)
// ============================================================================

TEST_CASE(conv1d_stride1_stride2_g2_g3_multicore) {
    struct Topology {
        uint32_t num_cores;
        uint32_t core_start;
    };
    const Topology topos[] = {{1, 0}, {2, 0}, {2, 2}, {4, 0}};

    for (const auto& tp : topos) {
        const uint32_t L0 = 40;
        const uint32_t C0 = 80;
        const uint32_t C1 = 64;
        const uint32_t C2 = 64;
        const uint32_t K_w = 3;

        auto x0_f32 = rand_vec(L0 * C0, 101);
        auto w1_f32 = rand_vec(K_w * C1 * C0, 102, -0.3f, 0.3f);
        auto b1_f32 = rand_vec(C1, 103, -0.2f, 0.2f);
        auto w2_f32 = rand_vec(K_w * C2 * C1, 104, -0.3f, 0.3f);
        auto b2_f32 = rand_vec(C2, 105, -0.2f, 0.2f);

        auto ref1 = cpu_ref_conv1d(x0_f32.data(), L0, C0, w1_f32.data(), C1,
                                   K_w, 1, 1, 1, b1_f32.data(), MatMulPostAct::GeluTanh);
        auto ref2 = cpu_ref_conv1d(ref1.data(), L0, C1, w2_f32.data(), C2,
                                   K_w, 2, 1, 1, b2_f32.data(), MatMulPostAct::GeluTanh);

        uint32_t l1_out = 0, pr1 = 0, l0_pad = 0;
        plan_conv1d_input_padding(L0, K_w, 1, 1, 1, l1_out, pr1, l0_pad);
        ASSERT_EQ(l1_out, L0);
        uint32_t l2_out = 0, pr2 = 0, l1_pad = 0;
        plan_conv1d_input_padding(l1_out, K_w, 2, 1, 1, l2_out, pr2, l1_pad);
        ASSERT_EQ(l2_out, L0 / 2u);

        const uint64_t off_x0 = 0;
        const uint64_t off_x1 = align_up(l0_pad * C0 * 2u, 4096u);
        const uint64_t off_y2 = off_x1 + align_up(l1_pad * C1 * 2u, 4096u);
        const uint64_t act_total = off_y2 + align_up(l2_out * C2 * 2u, 4096u);

        const uint64_t off_w1 = 0;
        const uint64_t off_w2 = align_up(K_w * C1 * C0 * 2u, 256u);
        const uint64_t w_total = off_w2 + align_up(K_w * C2 * C1 * 2u, 256u);

        const uint64_t off_b1 = 0;
        const uint64_t off_b2 = align_up(C1 * 4u, 256u);
        const uint64_t b_total = off_b2 + align_up(C2 * 4u, 256u);

        MultiCoreCmdBuffer cmd(tp.num_cores, tp.core_start);
        cmd.emit_all_cores_barrier(0x18);

        Conv1dConfig c1;
        c1.L_in = L0;
        c1.C_in = C0;
        c1.C_out = C1;
        c1.kernel_size = K_w;
        c1.stride = 1;
        c1.padding = 1;
        c1.tag_input = 4;
        c1.offset_input = off_x0;
        c1.tag_output = 4;
        c1.offset_output = off_x1;
        c1.out_row_offset = 1; // Write directly into Conv2's padded buffer!
        c1.tag_weight = 17;
        c1.offset_weight = off_w1;
        c1.has_bias = true;
        c1.tag_bias = 9;
        c1.offset_bias = off_b1;
        c1.post_act = MatMulPostAct::GeluTanh;
        c1.auto_zero_pad_rows = true;
        emit_conv1d_4core(cmd, c1);
        cmd.emit_all_cores_barrier(0x18);

        Conv1dConfig c2;
        c2.L_in = l1_out;
        c2.C_in = C1;
        c2.C_out = C2;
        c2.kernel_size = K_w;
        c2.stride = 2;
        c2.padding = 1;
        c2.tag_input = 4;
        c2.offset_input = off_x1;
        c2.tag_output = 4;
        c2.offset_output = off_y2;
        c2.tag_weight = 17;
        c2.offset_weight = off_w2;
        c2.has_bias = true;
        c2.tag_bias = 9;
        c2.offset_bias = off_b2;
        c2.post_act = MatMulPostAct::GeluTanh;
        c2.auto_zero_pad_rows = true;
        emit_conv1d_4core(cmd, c2);
        cmd.emit_all_cores_barrier(0x18);
        cmd.finalize();

        // G2 static ISA audit
        auto vrep = verify_cmd_buffer(cmd);
        ASSERT_TRUE(vrep.ok);

        // G3 functional emulation with NaN poison!
        IsaEmulator emu;
        emu.alloc_region(4, act_total, true, /*poison_nan=*/true);
        emu.alloc_region(9, b_total, false, /*poison_nan=*/true);
        emu.alloc_region(17, w_total, false, /*poison_nan=*/true);

        auto x0_bf = to_bf16(x0_f32);
        auto w1_bf = to_bf16(w1_f32);
        auto w2_bf = to_bf16(w2_f32);
        emu.write_region(4, off_x0 + 1u * C0 * 2u, x0_bf.data(), x0_bf.size() * 2u);
        emu.write_region(17, off_w1, w1_bf.data(), w1_bf.size() * 2u);
        emu.write_region(17, off_w2, w2_bf.data(), w2_bf.size() * 2u);
        emu.write_region(9, off_b1, b1_f32.data(), b1_f32.size() * 4u);
        emu.write_region(9, off_b2, b2_f32.data(), b2_f32.size() * 4u);

        auto eres = emu.execute(cmd, /*poison_lmem=*/true);
        ASSERT_TRUE(eres.ok);

        std::vector<uint16_t> got_bf(l2_out * C2);
        emu.read_region(4, off_y2, got_bf.data(), got_bf.size() * 2u);
        auto got_f32 = from_bf16(got_bf);
        const double cos = cosine_sim(got_f32, ref2);
        ASSERT_TRUE(cos >= 0.999);
    }
}

// ============================================================================
// 2. G2 + G3 Verification of 2D Transpose (+ optional Add)
// ============================================================================

TEST_CASE(transpose_2d_add_g2_g3) {
    const uint32_t R = 37;
    const uint32_t C = 64;
    auto in_f32 = rand_vec(R * C, 201);
    auto add_f32 = rand_vec(C * R, 202);
    std::vector<float> ref(C * R);
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t r = 0; r < R; ++r) {
            ref[c * R + r] = in_f32[r * C + c] + add_f32[c * R + r];
        }
    }

    MultiCoreCmdBuffer cmd(4, 0);
    Transpose2dBf16Config tc;
    tc.rows = R;
    tc.cols = C;
    tc.tag_input = 4;
    tc.offset_input = 0;
    tc.tag_output = 4;
    tc.offset_output = align_up(R * C * 2u, 4096u);
    tc.tag_add = 9;
    tc.offset_add = 0;
    tc.has_add = true;
    emit_transpose_2d_4core(cmd, tc);
    cmd.finalize();

    ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

    IsaEmulator emu;
    emu.alloc_region(4, tc.offset_output + align_up(C * R * 2u, 4096u), true, true);
    emu.alloc_region(9, align_up(C * R * 2u, 4096u), false, true);
    auto in_bf = to_bf16(in_f32);
    auto add_bf = to_bf16(add_f32);
    emu.write_region(4, 0, in_bf.data(), in_bf.size() * 2u);
    emu.write_region(9, 0, add_bf.data(), add_bf.size() * 2u);

    auto eres = emu.execute(cmd, true);
    ASSERT_TRUE(eres.ok);

    std::vector<uint16_t> out_bf(C * R);
    emu.read_region(4, tc.offset_output, out_bf.data(), out_bf.size() * 2u);
    ASSERT_TRUE(cosine_sim(from_bf16(out_bf), ref) >= 0.9999);
}

// ============================================================================
// 3. G2 + G3 Verification of Bidirectional Encoder Attention (n_heads = 6!)
// ============================================================================

TEST_CASE(bidirectional_audio_attn_6heads_g2_g3) {
    // n_heads = 6 (non-multiple of 4!) with tail padding S = 70 -> S_pad = 128!
    const uint32_t S = 70;
    const uint32_t n_heads = 6;
    const uint32_t D = 64;
    const uint32_t H = n_heads * D;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    auto q_f32 = rand_vec(S * H, 301, -0.5f, 0.5f);
    auto k_f32 = rand_vec(S * H, 302, -0.5f, 0.5f);
    auto v_f32 = rand_vec(S * H, 303, -0.5f, 0.5f);
    auto ref = cpu_ref_audio_attn(q_f32.data(), k_f32.data(), v_f32.data(),
                                  S, S, n_heads, D, scale);

    uint32_t S_pad = 0, B_kv = 0;
    plan_audio_attn_scratch(S, D, S_pad, B_kv);
    ASSERT_TRUE(S_pad >= S);

    const uint32_t cores_list[] = {1, 2, 4};
    for (uint32_t nc : cores_list) {
        const uint64_t off_q = 0;
        const uint64_t off_k = align_up(S * H * 2u, 4096u);
        const uint64_t off_v = off_k + align_up(S * H * 2u, 4096u);
        const uint64_t off_khm = off_v + align_up(S * H * 2u, 4096u);
        const uint64_t off_vhm = off_khm + align_up(n_heads * S_pad * D * 2u, 4096u);
        const uint64_t off_out = off_vhm + align_up(n_heads * S_pad * D * 2u, 4096u);
        const uint64_t act_total = off_out + align_up(S * H * 2u, 4096u);

        MultiCoreCmdBuffer cmd(nc, 0);
        AudioAttentionConfig ac;
        ac.S_q = S;
        ac.S_kv = S;
        ac.n_heads = n_heads;
        ac.head_dim = D;
        ac.attn_scale = scale;
        ac.kv_already_head_major = false;
        ac.tag_act = 4;
        ac.offset_q = off_q;
        ac.offset_k_in = off_k;
        ac.offset_v_in = off_v;
        ac.offset_out = off_out;
        ac.tag_kv_k = 4;
        ac.tag_kv_v = 4;
        ac.offset_kv_k = off_khm;
        ac.offset_kv_v = off_vhm;
        ac.tag_mask = 10;
        ac.offset_mask = 0;
        emit_audio_attn_4core(cmd, ac);
        cmd.finalize();

        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, act_total, true, true);
        emu.alloc_region(10, align_up(B_kv * 4u, 4096u), false, true);

        std::vector<float> tmask(B_kv, 0.0f);
        if (S_pad > S) {
            const uint32_t valid_tail = S - (S_pad - B_kv);
            for (uint32_t j = valid_tail; j < B_kv; ++j) tmask[j] = -1e9f;
        }
        auto q_bf = to_bf16(q_f32), k_bf = to_bf16(k_f32), v_bf = to_bf16(v_f32);
        emu.write_region(4, off_q, q_bf.data(), q_bf.size() * 2u);
        emu.write_region(4, off_k, k_bf.data(), k_bf.size() * 2u);
        emu.write_region(4, off_v, v_bf.data(), v_bf.size() * 2u);
        emu.write_region(10, 0, tmask.data(), tmask.size() * 4u);

        auto eres = emu.execute(cmd, true);
        ASSERT_TRUE(eres.ok);

        std::vector<uint16_t> out_bf(S * H);
        emu.read_region(4, off_out, out_bf.data(), out_bf.size() * 2u);
        ASSERT_TRUE(cosine_sim(from_bf16(out_bf), ref) >= 0.999);
    }
}

// ============================================================================
// 4. G2 + G3 Verification of Persistent Cross-KV Pack + Cross-Attention Reuse
// ============================================================================

TEST_CASE(cross_kv_pack_and_cross_attn_reuse_g2_g3) {
    const uint32_t S_enc = 70;
    const uint32_t S_q = 4;
    const uint32_t n_heads = 6;
    const uint32_t D = 64;
    const uint32_t H = n_heads * D;
    const float k_scale = std::pow(static_cast<float>(D), -0.25f);
    const float q_scale_cross = k_scale; // Whisper: K pre-scaled by D^-0.25, attn_scale = D^-0.25

    auto q_f32 = rand_vec(S_q * H, 401, -0.5f, 0.5f);
    auto k_f32 = rand_vec(S_enc * H, 402, -0.5f, 0.5f);
    auto v_f32 = rand_vec(S_enc * H, 403, -0.5f, 0.5f);
    auto ref = cpu_ref_audio_attn(q_f32.data(), k_f32.data(), v_f32.data(),
                                  S_q, S_enc, n_heads, D, q_scale_cross, nullptr, 1.0f, k_scale);

    uint32_t S_pad = 0, B_kv = 0;
    plan_audio_attn_scratch(S_enc, D, S_pad, B_kv);

    // Step 1: Pack Cross-KV once into persistent Tags 5 & 6
    MultiCoreCmdBuffer cmd_pack(4, 0);
    CrossKvPackConfig pk;
    pk.S_kv = S_enc;
    pk.n_heads = n_heads;
    pk.head_dim = D;
    pk.k_scale = k_scale;
    pk.tag_in = 4;
    pk.offset_k_in = 0;
    pk.offset_v_in = align_up(S_enc * H * 2u, 4096u);
    pk.tag_kv_k = 5;
    pk.tag_kv_v = 6;
    emit_cross_kv_pack_4core(cmd_pack, pk);
    cmd_pack.finalize();
    ASSERT_TRUE(verify_cmd_buffer(cmd_pack).ok);

    // Step 2: Decoder Cross-Attention reuses persistent Tags 5 & 6 with zero KV copy!
    MultiCoreCmdBuffer cmd_dec(4, 0);
    AudioAttentionConfig ac;
    ac.S_q = S_q;
    ac.S_kv = S_enc;
    ac.kv_stride_seq = S_pad;
    ac.n_heads = n_heads;
    ac.head_dim = D;
    ac.attn_scale = q_scale_cross;
    ac.kv_already_head_major = true;
    ac.write_kv_to_cache = false;
    ac.tag_act = 4;
    ac.offset_q = 0;
    ac.offset_out = align_up(S_q * H * 2u, 4096u);
    ac.tag_kv_k = 5;
    ac.tag_kv_v = 6;
    ac.tag_mask = 10;
    ac.offset_mask = 0;
    emit_audio_attn_4core(cmd_dec, ac);
    cmd_dec.finalize();
    ASSERT_TRUE(verify_cmd_buffer(cmd_dec).ok);

    IsaEmulator emu;
    const size_t act_sz = std::max<size_t>(pk.offset_v_in + align_up(S_enc * H * 2u, 4096u),
                                           ac.offset_out + align_up(S_q * H * 2u, 4096u));
    const size_t kv_sz = align_up(n_heads * S_pad * D * 2u, 4096u);
    emu.alloc_region(4, act_sz, true, true);
    emu.alloc_region(5, kv_sz, true, true);
    emu.alloc_region(6, kv_sz, true, true);
    emu.alloc_region(10, align_up(B_kv * 4u, 4096u), false, true);

    auto k_bf = to_bf16(k_f32), v_bf = to_bf16(v_f32);
    emu.write_region(4, pk.offset_k_in, k_bf.data(), k_bf.size() * 2u);
    emu.write_region(4, pk.offset_v_in, v_bf.data(), v_bf.size() * 2u);
    ASSERT_TRUE(emu.execute(cmd_pack, true).ok);

    // Now run decoder step reusing Tags 5 & 6!
    auto q_bf = to_bf16(q_f32);
    emu.write_region(4, ac.offset_q, q_bf.data(), q_bf.size() * 2u);
    std::vector<float> tmask(B_kv, 0.0f);
    if (S_pad > S_enc) {
        const uint32_t valid_tail = S_enc - (S_pad - B_kv);
        for (uint32_t j = valid_tail; j < B_kv; ++j) tmask[j] = -1e9f;
    }
    emu.write_region(10, 0, tmask.data(), tmask.size() * 4u);
    ASSERT_TRUE(emu.execute(cmd_dec, true).ok);

    std::vector<uint16_t> out_bf(S_q * H);
    emu.read_region(4, ac.offset_out, out_bf.data(), out_bf.size() * 2u);
    ASSERT_TRUE(cosine_sim(from_bf16(out_bf), ref) >= 0.999);
}

// ============================================================================
// 5. G2 + G3 Verification of Masked Self-Attention + Odd kv_head Tag Shift
// ============================================================================

TEST_CASE(decoder_masked_self_attn_odd_kv_head_g2_g3) {
    const uint32_t n_heads = 6;
    const uint32_t D = 64;
    const uint32_t H = n_heads * D;
    const uint32_t kv_stride = 64;
    const uint32_t S_pad = 64;
    const float qk_scale = std::pow(static_cast<float>(D), -0.25f);

    // Step 0: write 3 prompt tokens at kv_head = 0; Step 1: write 1 token at ODD kv_head = 3 (+128B rem!)
    auto q_all = rand_vec(4 * H, 501, -0.5f, 0.5f);
    auto k_all = rand_vec(4 * H, 502, -0.5f, 0.5f);
    auto v_all = rand_vec(4 * H, 503, -0.5f, 0.5f);

    std::vector<float> mask_step1(4, 0.0f); // Attend to all 4 tokens [0..3]
    auto ref_step1 = cpu_ref_audio_attn(q_all.data() + 3 * H, k_all.data(), v_all.data(),
                                        1, 4, n_heads, D, 1.0f, mask_step1.data(), qk_scale, qk_scale);

    const uint64_t off_q = 0;
    const uint64_t off_k = align_up(4 * H * 2u, 4096u);
    const uint64_t off_v = off_k + align_up(4 * H * 2u, 4096u);
    const uint64_t off_out = off_v + align_up(4 * H * 2u, 4096u);
    const size_t act_sz = off_out + align_up(4 * H * 2u, 4096u);
    const size_t kv_sz = align_up(n_heads * kv_stride * D * 2u, 4096u);

    auto build_step = [&](uint32_t M, uint32_t kv_head) {
        const uint64_t bo = static_cast<uint64_t>(kv_head) * D * 2ULL;
        const uint32_t rem = static_cast<uint32_t>(bo & 255ULL);
        MultiCoreCmdBuffer cmd(4, 0);
        AudioAttentionConfig ac;
        ac.S_q = M;
        ac.S_kv = S_pad;
        ac.kv_stride_seq = kv_stride;
        ac.n_heads = n_heads;
        ac.head_dim = D;
        ac.attn_scale = 1.0f;
        ac.q_scale = qk_scale;
        ac.k_scale = qk_scale;
        ac.kv_already_head_major = true;
        ac.write_kv_to_cache = true;
        ac.has_attn_mask = true;
        ac.tag_act = 4;
        ac.offset_q = off_q;
        ac.offset_k_in = off_k;
        ac.offset_v_in = off_v;
        ac.offset_out = off_out;
        ac.tag_kv_k = 5;
        ac.tag_kv_v = 6;
        ac.tag_kv_k_write = 7;
        ac.tag_kv_v_write = 8;
        ac.kv_write_rem_bytes = rem;
        ac.tag_mask = 10;
        ac.offset_mask = 0;
        emit_audio_attn_4core(cmd, ac);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);
        return cmd;
    };

    auto cmd0 = build_step(3, 0);
    auto cmd1 = build_step(1, 3); // Odd kv_head = 3 -> byte_off = 384 -> aligned = 256, rem = 128!

    IsaEmulator emu;
    emu.alloc_region(4, act_sz, true, true);
    uint8_t* kptr = emu.alloc_region(5, kv_sz, true, false); // Zero-initialized persistent KV
    uint8_t* vptr = emu.alloc_region(6, kv_sz, true, false);
    std::memset(kptr, 0, kv_sz);
    std::memset(vptr, 0, kv_sz);
    emu.alloc_region(10, align_up(4 * S_pad * 4u, 4096u), false, true);

    // Run step 0 (kv_head = 0, M = 3)
    emu.bind_alias_region(7, 5, 0, kv_sz, true);
    emu.bind_alias_region(8, 6, 0, kv_sz, true);
    auto q0 = to_bf16(std::vector<float>(q_all.begin(), q_all.begin() + 3 * H));
    auto k0 = to_bf16(std::vector<float>(k_all.begin(), k_all.begin() + 3 * H));
    auto v0 = to_bf16(std::vector<float>(v_all.begin(), v_all.begin() + 3 * H));
    emu.write_region(4, off_q, q0.data(), q0.size() * 2u);
    emu.write_region(4, off_k, k0.data(), k0.size() * 2u);
    emu.write_region(4, off_v, v0.data(), v0.size() * 2u);
    std::vector<float> m0(3 * S_pad, -1e9f);
    for (uint32_t r = 0; r < 3; ++r) {
        for (uint32_t c = 0; c <= r; ++c) m0[r * S_pad + c] = 0.0f;
    }
    emu.write_region(10, 0, m0.data(), m0.size() * 4u);
    ASSERT_TRUE(emu.execute(cmd0, true).ok);

    // Run step 1 (odd kv_head = 3, M = 1, aligned shift = 256, rem = 128)
    const uint64_t shift1 = (3ULL * D * 2ULL) & ~255ULL;
    ASSERT_EQ(shift1, 256ULL);
    emu.bind_alias_region(7, 5, shift1, kv_sz - shift1, true);
    emu.bind_alias_region(8, 6, shift1, kv_sz - shift1, true);
    auto q1 = to_bf16(std::vector<float>(q_all.begin() + 3 * H, q_all.end()));
    auto k1 = to_bf16(std::vector<float>(k_all.begin() + 3 * H, k_all.end()));
    auto v1 = to_bf16(std::vector<float>(v_all.begin() + 3 * H, v_all.end()));
    emu.write_region(4, off_q, q1.data(), q1.size() * 2u);
    emu.write_region(4, off_k, k1.data(), k1.size() * 2u);
    emu.write_region(4, off_v, v1.data(), v1.size() * 2u);
    std::vector<float> m1(S_pad, -1e9f);
    for (uint32_t c = 0; c < 4; ++c) m1[c] = 0.0f;
    emu.write_region(10, 0, m1.data(), m1.size() * 4u);
    ASSERT_TRUE(emu.execute(cmd1, true).ok);

    std::vector<uint16_t> out1_bf(H);
    emu.read_region(4, off_out, out1_bf.data(), out1_bf.size() * 2u);
    ASSERT_TRUE(cosine_sim(from_bf16(out1_bf), ref_step1) >= 0.999);
}

// ============================================================================
// 6. Lossless Q5_0 Repack (W5-g32 & W8-g32) + G3 DQ2 MatMul & GELU Verification
// ============================================================================

TEST_CASE(q5_0_repack_and_dq2_matmul_g3) {
    // Case A: K=256 (W5-g32 split-plane, with non-multiple-of-16 N=53 -> N_pad=64)
    // Case B: K=384 (W8-g32 compact 2B sym scale, N=64)
    struct Case { uint32_t M, N, N_pad, K, exp_bits; };
    const Case cases[] = {{3, 53, 64, 256, 5}, {2, 64, 64, 384, 8}};

    for (const auto& cs : cases) {
        auto raw = make_synthetic_q5_0(cs.N, cs.K, 600 + cs.K);
        auto w_ref = dequantize_q5_0_to_f32(raw.data(), static_cast<size_t>(cs.N) * cs.K);
        auto pk = repack_q5_0_to_dq2(raw.data(), cs.N, cs.K, true, true, cs.N_pad);
        ASSERT_EQ(pk.weight_bits, cs.exp_bits);
        ASSERT_EQ(pk.N, cs.N_pad);
        ASSERT_EQ(pk.K, cs.K);

        auto x_f32 = rand_vec(cs.M * cs.K, 650 + cs.K, -0.5f, 0.5f);
        std::vector<float> y_ref(cs.M * cs.N, 0.0f);
        for (uint32_t m = 0; m < cs.M; ++m) {
            for (uint32_t n = 0; n < cs.N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < cs.K; ++k) {
                    acc += static_cast<double>(x_f32[m * cs.K + k]) *
                           static_cast<double>(w_ref[n * cs.K + k]);
                }
                y_ref[m * cs.N + n] = static_cast<float>(acc);
            }
        }

        MultiCoreCmdBuffer cmd(4, 0);
        Dq2MatMulConfig mm;
        mm.M = cs.M;
        mm.K = cs.K;
        mm.N = cs.N_pad;
        mm.group_size = pk.group_size;
        mm.weight_bits = pk.weight_bits;
        mm.weight_signed = false;
        mm.sym_zp_bf16 = pk.sym_zp_bf16;
        mm.tag_input = 4;
        mm.tag_output = 5;
        mm.tag_scale_zp = 6;
        mm.tag_weight = 7;
        mm.offset_weight_hi = (pk.weight_bits == 5u) ? pk.plane1_byte_offset() : 0ULL;
        emit_dq2_matmul_4core(cmd, mm);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, align_up(cs.M * cs.K * 2u, 4096u), false, true);
        emu.alloc_region(5, align_up(cs.M * cs.N_pad * 2u, 4096u), true, true);
        const size_t q_bytes = pk.has_sym_scale_2b()
                                   ? pk.scale_bf16.size() * sizeof(uint16_t)
                                   : pk.scale_zp.size() * sizeof(uint32_t);
        emu.alloc_region(6, align_up(q_bytes, 4096u), false, true);
        emu.alloc_region(7, align_up(pk.weights.size(), 4096u), false, true);

        auto x_bf = to_bf16(x_f32);
        emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
        if (pk.has_sym_scale_2b()) {
            emu.write_region(6, 0, pk.scale_bf16.data(), q_bytes);
        } else {
            emu.write_region(6, 0, pk.scale_zp.data(), q_bytes);
        }
        emu.write_region(7, 0, pk.weights.data(), pk.weights.size());

        ASSERT_TRUE(emu.execute(cmd, true).ok);

        std::vector<uint16_t> out_bf(cs.M * cs.N_pad);
        emu.read_region(5, 0, out_bf.data(), out_bf.size() * 2u);
        std::vector<float> got(cs.M * cs.N);
        for (uint32_t m = 0; m < cs.M; ++m) {
            for (uint32_t n = 0; n < cs.N; ++n) {
                got[m * cs.N + n] = bf16_to_f32(out_bf[m * cs.N_pad + n]);
            }
        }
        ASSERT_TRUE(cosine_sim(got, y_ref) >= 0.999);
    }
}

TEST_CASE(gelu_4core_g2_g3) {
    const uint32_t M = 17, N = 128;
    auto in_f32 = rand_vec(M * N, 701, -3.0f, 3.0f);
    std::vector<float> ref(M * N);
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    for (size_t i = 0; i < ref.size(); ++i) {
        float x = in_f32[i];
        ref[i] = 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
    }

    MultiCoreCmdBuffer cmd(4, 0);
    GeluConfig gc;
    gc.M = M;
    gc.N = N;
    gc.gelu_erf = false;
    gc.tag_input = 4;
    gc.tag_output = 4;
    emit_gelu_4core(cmd, gc);
    cmd.finalize();
    ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

    IsaEmulator emu;
    emu.alloc_region(4, align_up(M * N * 2u, 4096u), true, true);
    auto in_bf = to_bf16(in_f32);
    emu.write_region(4, 0, in_bf.data(), in_bf.size() * 2u);
    ASSERT_TRUE(emu.execute(cmd, true).ok);

    std::vector<uint16_t> out_bf(M * N);
    emu.read_region(4, 0, out_bf.data(), out_bf.size() * 2u);
    ASSERT_TRUE(cosine_sim(from_bf16(out_bf), ref) >= 0.9999);
}

// ============================================================================
// 7. Pure-DAG GGML Graph Matcher Unit Tests (FA=true & FA=false)
// ============================================================================

#ifdef CV84X6_HAS_GGML_PLAN

TEST_CASE(dag_matcher_conv1d_encoder_cross_decoder) {
    const size_t mem_sz = 16u * 1024u * 1024u;
    std::vector<uint8_t> mem(mem_sz);

    // 7a. Conv1D Stem (2 stages: stride=1 + stride=2)
    {
        ggml_init_params p{mem_sz, mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_tensor* mel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 80);
        ggml_tensor* w1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 3, 80, 384);
        ggml_tensor* b1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 384);
        ggml_tensor* w2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 3, 384, 384);
        ggml_tensor* b2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 384);

        ggml_tensor* cur = ggml_conv_1d_ph(ctx, w1, mel, 1, 1);
        cur = ggml_add(ctx, cur, b1);
        cur = ggml_gelu(ctx, cur);
        cur = ggml_conv_1d_ph(ctx, w2, cur, 2, 1);
        cur = ggml_add(ctx, cur, b2);
        cur = ggml_gelu(ctx, cur);
        ggml_build_forward_expand(gf, cur);

        MatchedConv1dStemGraph m;
        ASSERT_TRUE(match_conv1d_stem_graph(gf, m));
        ASSERT_EQ(m.stages.size(), 2u);
        ASSERT_EQ(m.stages[0].stride, 1u);
        ASSERT_EQ(m.stages[1].stride, 2u);
        ASSERT_EQ(m.stages[0].in_channels, 80u);
        ASSERT_EQ(m.stages[1].out_channels, 384u);
        ASSERT_EQ(m.stages[1].out_len, 32u);
        ggml_free(ctx);
    }

    // 7b. Bidirectional Audio Encoder (both flash_attn=true and flash_attn=false)
    for (bool use_fa : {true, false}) {
        ggml_init_params p{mem_sz, mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);

        const int S = 32, H = 384, n_head = 6, hd = 64;
        ggml_tensor* embd_conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, H);
        ggml_tensor* e_pe = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, S);
        ggml_tensor* kv_pad_k = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, S * H);
        ggml_tensor* kv_pad_v = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, S * H);

        ggml_tensor* cur = ggml_add(ctx, e_pe, ggml_cont(ctx, ggml_transpose(ctx, embd_conv)));
        ggml_tensor* inpL = cur;
        for (int il = 0; il < 2; ++il) {
            auto* ln1w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ln1b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* qw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_0, H, H);
            auto* qb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* kw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_0, H, H);
            auto* vw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_0, H, H);
            auto* vb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ow = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_0, H, H);
            auto* ob = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ln2w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ln2b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* fc1w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_0, H, 4 * H);
            auto* fc1b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H);
            auto* fc2w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_0, 4 * H, H);
            auto* fc2b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

            cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, inpL, 1e-5f), ln1w), ln1b);
            auto* Qcur = ggml_add(ctx, ggml_mul_mat(ctx, qw, cur), qb);
            auto* Kcur = ggml_mul_mat(ctx, kw, cur);
            auto* Vcur = ggml_add(ctx, ggml_mul_mat(ctx, vw, cur), vb);
            auto* Q = ggml_permute(ctx, ggml_reshape_3d(ctx, Qcur, hd, n_head, S), 0, 2, 1, 3);
            if (use_fa) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx, Kcur, ggml_view_1d(ctx, kv_pad_k, S * H, 0)));
                ggml_build_forward_expand(gf, ggml_cpy(ctx, Vcur, ggml_view_1d(ctx, kv_pad_v, S * H, 0)));
                auto* K = ggml_view_3d(ctx, kv_pad_k, hd, S, n_head, 2 * H, 2 * hd, 0);
                auto* V = ggml_view_3d(ctx, kv_pad_v, hd, S, n_head, 2 * H, 2 * hd, 0);
                cur = ggml_reshape_2d(ctx, ggml_flash_attn_ext(ctx, Q, K, V, nullptr, 0.125f, 0.0f, 0.0f), H, S);
            } else {
                auto* K = ggml_permute(ctx, ggml_cast(ctx, ggml_reshape_3d(ctx, Kcur, hd, n_head, S), GGML_TYPE_F16), 0, 2, 1, 3);
                auto* KQ = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, K, Q), nullptr, 0.125f, 0.0f);
                auto* V = ggml_cast(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, Vcur, hd, n_head, S), 1, 2, 0, 3), GGML_TYPE_F16);
                cur = ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, V, KQ), 0, 2, 1, 3), H, S);
            }
            cur = ggml_add(ctx, ggml_mul_mat(ctx, ow, cur), ob);
            auto* inpFF = ggml_add(ctx, cur, inpL);
            cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, inpFF, 1e-5f), ln2w), ln2b);
            cur = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, fc1w, cur), fc1b));
            cur = ggml_add(ctx, ggml_mul_mat(ctx, fc2w, cur), fc2b);
            inpL = ggml_add(ctx, cur, inpFF);
        }
        auto* flnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* flnb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, inpL, 1e-5f), flnw), flnb);
        ggml_build_forward_expand(gf, cur);

        MatchedAudioEncoderGraph m;
        ASSERT_TRUE(match_audio_encoder_graph(gf, m));
        ASSERT_EQ(m.layers.size(), 2u);
        ASSERT_EQ(m.S, 32u);
        ASSERT_EQ(m.hidden_size, 384u);
        ASSERT_EQ(m.n_heads, 6u);
        ASSERT_EQ(m.head_dim, 64u);
        ASSERT_EQ(m.uses_flash_attn, use_fa);
        ASSERT_TRUE(m.input_transposed);
        ASSERT_TRUE(m.pos_embd == e_pe);
        ggml_free(ctx);
    }

    // 7c. Cross-KV Precompute & Autoregressive Decoder (both FA=true and FA=false)
    for (bool use_fa : {true, false}) {
        ggml_init_params p{mem_sz, mem.data(), true};
        ggml_context* ctx = ggml_init(p);

        const int S_enc = 32, S_enc_pad = 256, H = 384, n_head = 6, hd = 64;
        const int n_ctx = 64, n_vocab = 51865, n_layers = 2, M = 3, n_kv = 5, kv_head = 2;
        const float KQscale = std::pow(static_cast<float>(hd), -0.25f);

        auto* enc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, S_enc);
        auto* kv_ck = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_layers * H * (use_fa ? S_enc_pad : S_enc));
        auto* kv_cv = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_layers * H * (use_fa ? S_enc_pad : S_enc));

        ggml_cgraph* gf_cross = ggml_new_graph(ctx);
        for (int il = 0; il < n_layers; ++il) {
            auto* ckw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
            auto* cvw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
            auto* cvb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* kc = ggml_scale(ctx, ggml_mul_mat(ctx, ckw, enc), KQscale);
            auto* vc = ggml_add(ctx, ggml_mul_mat(ctx, cvw, enc), cvb);
            ggml_tensor* kdst = nullptr;
            ggml_tensor* vdst = nullptr;
            if (use_fa) {
                kdst = ggml_view_1d(ctx, kv_ck, H * S_enc, 2 * H * il * S_enc_pad);
                vdst = ggml_view_1d(ctx, kv_cv, H * S_enc, 2 * H * il * S_enc_pad);
            } else {
                vc = ggml_transpose(ctx, ggml_reshape_2d(ctx, vc, H, S_enc));
                kdst = ggml_view_1d(ctx, kv_ck, H * S_enc, 2 * H * il * S_enc);
                vdst = ggml_view_2d(ctx, kv_cv, S_enc, H, S_enc * 2, il * S_enc * H * 2);
            }
            ggml_build_forward_expand(gf_cross, ggml_cpy(ctx, kc, kdst));
            ggml_build_forward_expand(gf_cross, ggml_cpy(ctx, vc, vdst));
        }

        MatchedCrossKvGraph mc;
        ASSERT_TRUE(match_cross_kv_graph(gf_cross, mc));
        ASSERT_EQ(mc.layers.size(), 2u);
        ASSERT_EQ(mc.S_enc, 32u);
        ASSERT_EQ(mc.hidden_size, 384u);
        ASSERT_EQ(mc.is_flash_attn_layout, use_fa);

        // Decoder graph
        ggml_cgraph* gf_dec = ggml_new_graph_custom(ctx, 4096, false);
        auto* d_te = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, n_vocab);
        auto* d_pe = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, n_ctx);
        auto* embd = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        auto* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        auto* mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_kv, M, 1);
        auto* mask_f16 = ggml_cast(ctx, mask, GGML_TYPE_F16);
        auto* kv_sk = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_layers * H * n_ctx);
        auto* kv_sv = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_layers * H * n_ctx);

        auto* inpL = ggml_add(ctx, ggml_get_rows(ctx, d_te, embd), ggml_get_rows(ctx, d_pe, pos));
        for (int il = 0; il < n_layers; ++il) {
            auto* ln1w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ln1b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* sqw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* sqb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* skw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* svw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* svb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* sow = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* sob = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

            auto* cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, inpL, 1e-5f), ln1w), ln1b);
            auto* Qcur = ggml_scale(ctx, ggml_add(ctx, ggml_mul_mat(ctx, sqw, cur), sqb), KQscale);
            auto* Kcur = ggml_scale(ctx, ggml_mul_mat(ctx, skw, cur), KQscale);
            auto* Vcur = ggml_add(ctx, ggml_mul_mat(ctx, svw, cur), svb);
            ggml_tensor *kdst = nullptr, *vdst = nullptr;
            if (use_fa) {
                kdst = ggml_view_1d(ctx, kv_sk, M * H, 2 * H * (il * n_ctx + kv_head));
                vdst = ggml_view_1d(ctx, kv_sv, M * H, 2 * H * (il * n_ctx + kv_head));
            } else {
                Vcur = ggml_transpose(ctx, ggml_reshape_2d(ctx, Vcur, H, M));
                kdst = ggml_view_1d(ctx, kv_sk, M * H, 2 * H * (il * n_ctx + kv_head));
                vdst = ggml_view_2d(ctx, kv_sv, M, H, n_ctx * 2, il * n_ctx * H * 2 + kv_head * 2);
            }
            ggml_build_forward_expand(gf_dec, ggml_cpy(ctx, Kcur, kdst));
            ggml_build_forward_expand(gf_dec, ggml_cpy(ctx, Vcur, vdst));

            auto* Q = ggml_permute(ctx, ggml_reshape_3d(ctx, Qcur, hd, n_head, M), 0, 2, 1, 3);
            auto* K = ggml_view_3d(ctx, kv_sk, hd, n_kv, n_head, 2 * H, 2 * hd, 2 * H * n_ctx * il);
            if (use_fa) {
                auto* V = ggml_view_3d(ctx, kv_sv, hd, n_kv, n_head, 2 * H, 2 * hd, 2 * H * n_ctx * il);
                cur = ggml_reshape_2d(ctx, ggml_flash_attn_ext(ctx, Q, K, V, mask_f16, 1.0f, 0.0f, 0.0f), H, M);
            } else {
                auto* KQ = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, K, Q), mask, 1.0f, 0.0f);
                auto* V = ggml_view_3d(ctx, kv_sv, n_kv, hd, n_head, n_ctx * 2, n_ctx * 2 * hd, n_ctx * 2 * H * il);
                cur = ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, V, KQ), 0, 2, 1, 3), H, M);
            }
            cur = ggml_add(ctx, ggml_mul_mat(ctx, sow, cur), sob);
            auto* inpCA = ggml_add(ctx, cur, inpL);

            auto* ln2w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ln2b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* cqw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* cqb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* cow = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* cob = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, inpCA, 1e-5f), ln2w), ln2b);
            auto* CQ = ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, cqw, cur), cqb), hd, n_head, M), 0, 2, 1, 3);
            if (use_fa) {
                auto* CK = ggml_view_3d(ctx, kv_ck, hd, S_enc, n_head, 2 * H, 2 * hd, 2 * H * S_enc_pad * il);
                auto* CV = ggml_view_3d(ctx, kv_cv, hd, S_enc, n_head, 2 * H, 2 * hd, 2 * H * S_enc_pad * il);
                cur = ggml_reshape_2d(ctx, ggml_flash_attn_ext(ctx, CQ, CK, CV, nullptr, KQscale, 0.0f, 0.0f), H, M);
            } else {
                auto* CK = ggml_view_3d(ctx, kv_ck, hd, S_enc, n_head, 2 * H, 2 * hd, 2 * H * S_enc * il);
                auto* CV = ggml_view_3d(ctx, kv_cv, S_enc, hd, n_head, S_enc * 2, S_enc * 2 * hd, S_enc * 2 * H * il);
                auto* KQ = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, CK, CQ), nullptr, KQscale, 0.0f);
                cur = ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, CV, KQ), 0, 2, 1, 3), H, M);
            }
            cur = ggml_add(ctx, ggml_mul_mat(ctx, cow, cur), cob);
            auto* inpFF = ggml_add(ctx, cur, inpCA);

            auto* ln3w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ln3b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* fc1w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, 4 * H);
            auto* fc1b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H);
            auto* fc2w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4 * H, H);
            auto* fc2b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, inpFF, 1e-5f), ln3w), ln3b);
            cur = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, fc1w, cur), fc1b));
            cur = ggml_add(ctx, ggml_mul_mat(ctx, fc2w, cur), fc2b);
            inpL = ggml_add(ctx, cur, inpFF);
        }

        auto* dlnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* dlnb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, inpL, 1e-5f), dlnw), dlnb);
        auto* logits = ggml_mul_mat(ctx, d_te, cur);
        ggml_build_forward_expand(gf_dec, logits);

        MatchedEncDecDecoderGraph md;
        ASSERT_TRUE(match_encdec_decoder_graph(gf_dec, md));
        ASSERT_EQ(md.layers.size(), 2u);
        ASSERT_EQ(md.n_tokens, 3u);
        ASSERT_EQ(md.n_kv, 5u);
        ASSERT_EQ(md.kv_head, 2u);
        ASSERT_EQ(md.n_ctx, 64u);
        ASSERT_EQ(md.n_audio_ctx, 32u);
        ASSERT_EQ(md.vocab_size, 51865u);
        ASSERT_EQ(md.uses_flash_attn, use_fa);
        ggml_free(ctx);
    }
}

TEST_CASE(dag_matcher_conformer_encoder_and_rope_encdec_decoder) {
    const size_t mem_sz = 32u * 1024u * 1024u;
    std::vector<uint8_t> mem(mem_sz);

    // Conformer Encoder (5-stage Conv2D/DW stem + 2 layers: FFN1 + QK-Norm/NeoX-RoPE Attn + DWConv k=9 + FFN2)
    for (bool use_fa : {true, false}) {
        ggml_init_params p{mem_sz, mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);

        const int T_raw = 64, F_mel = 128, C_stem = 64, H = 256, FFN = 512, n_head = 4, d_head = 64, out_dim = 192;
        const int dw_k = 9, dw_pad = 4;
        const float eps = 2.44140625e-10f;

        auto* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_raw, F_mel);
        auto* cur = ggml_cont(ctx, ggml_transpose(ctx, inp));
        auto* w0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, 1, C_stem);
        auto* b0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, C_stem, 1);
        cur = ggml_silu(ctx, ggml_add(ctx, ggml_conv_2d(ctx, w0, cur, 2, 2, 1, 1, 1, 1), b0));
        for (int s = 0; s < 2; ++s) {
            auto* wdw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, 1, C_stem);
            auto* bdw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, C_stem, 1);
            auto* wpw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, C_stem, C_stem);
            auto* bpw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, C_stem, 1);
            cur = ggml_add(ctx, ggml_conv_2d_dw_direct(ctx, wdw, cur, 2, 2, 1, 1, 1, 1), bdw);
            cur = ggml_silu(ctx, ggml_add(ctx, ggml_conv_2d(ctx, wpw, cur, 1, 1, 0, 0, 1, 1), bpw));
        }
        cur = ggml_cont(ctx, ggml_permute(ctx, cur, 0, 2, 1, 3));
        cur = ggml_reshape_2d(ctx, cur, cur->ne[0] * cur->ne[1], cur->ne[2]);
        auto* pre_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, cur->ne[0], H);
        auto* pre_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        cur = ggml_add(ctx, ggml_mul_mat(ctx, pre_w, cur), pre_b);

        const int64_t n_pos = cur->ne[1];
        auto* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pos);

        auto build_ffn_half = [&](ggml_tensor* x_in) {
            auto* nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* uw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, FFN);
            auto* ub = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, FFN);
            auto* gw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, FFN);
            auto* gb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, FFN);
            auto* dw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, FFN, H);
            auto* db = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* xn = ggml_mul(ctx, ggml_rms_norm(ctx, x_in, eps), nw);
            auto* u = ggml_add(ctx, ggml_mul_mat(ctx, uw, xn), ub);
            auto* g = ggml_add(ctx, ggml_mul_mat(ctx, gw, xn), gb);
            auto* m = ggml_swiglu_split(ctx, g, u);
            auto* d = ggml_add(ctx, ggml_mul_mat(ctx, dw, m), db);
            return ggml_add(ctx, x_in, ggml_scale(ctx, d, 0.5f));
        };

        for (int il = 0; il < 2; ++il) {
            cur = build_ffn_half(cur);

            auto* ln1w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* qw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
            auto* kw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
            auto* vw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
            auto* ow = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
            auto* ob = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* qnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_head);
            auto* knw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_head);
            auto* x = ggml_mul(ctx, ggml_rms_norm(ctx, cur, eps), ln1w);
            auto* q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, qw, x), d_head, n_head, n_pos);
            auto* k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, kw, x), d_head, n_head, n_pos);
            auto* v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, vw, x), d_head, n_head, n_pos);
            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, eps), qnw);
            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, eps), knw);
            q = ggml_rope_ext(ctx, q, pos, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, k, pos, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            auto* qp = ggml_permute(ctx, q, 0, 2, 1, 3);
            ggml_tensor* ao = nullptr;
            if (use_fa) {
                auto* kp = ggml_permute(ctx, ggml_cast(ctx, k, GGML_TYPE_F16), 0, 2, 1, 3);
                auto* vp = ggml_permute(ctx, ggml_cast(ctx, v, GGML_TYPE_F16), 0, 2, 1, 3);
                ao = ggml_reshape_2d(ctx, ggml_flash_attn_ext(ctx, qp, kp, vp, nullptr, 1.0f / std::sqrt((float)d_head), 0.0f, 0.0f), H, n_pos);
            } else {
                auto* kp = ggml_permute(ctx, k, 0, 2, 1, 3);
                auto* vp = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
                auto* kq = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, kp, qp), nullptr, 1.0f / std::sqrt((float)d_head), 0.0f);
                ao = ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, vp, kq), 0, 2, 1, 3), H, n_pos);
            }
            cur = ggml_add(ctx, cur, ggml_add(ctx, ggml_mul_mat(ctx, ow, ao), ob));

            auto* cnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* pw1w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, 2 * H);
            auto* pw1b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * H);
            auto* dww = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dw_k, H);
            auto* dwb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* bnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* bnb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* pw2w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
            auto* pw2b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* cx = ggml_mul(ctx, ggml_rms_norm(ctx, cur, eps), cnw);
            cx = ggml_add(ctx, ggml_mul_mat(ctx, pw1w, cx), pw1b);
            auto* val = ggml_view_2d(ctx, cx, H, cx->ne[1], cx->nb[1], 0);
            auto* gate = ggml_view_2d(ctx, cx, H, cx->ne[1], cx->nb[1], H * cx->nb[0]);
            cx = ggml_mul(ctx, val, ggml_sigmoid(ctx, gate));
            cx = ggml_cont(ctx, ggml_transpose(ctx, cx));
            cx = ggml_pad_ext(ctx, cx, dw_pad, dw_pad, 0, 0, 0, 0, 0, 0);
            cx = ggml_ssm_conv(ctx, cx, dww);
            cx = ggml_add(ctx, cx, dwb);
            cx = ggml_add(ctx, ggml_mul(ctx, cx, bnw), bnb);
            cx = ggml_silu(ctx, cx);
            cx = ggml_add(ctx, ggml_mul_mat(ctx, pw2w, cx), pw2b);
            cur = ggml_add(ctx, cur, cx);

            cur = build_ffn_half(cur);
        }
        auto* post_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* fc_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, out_dim);
        cur = ggml_mul(ctx, ggml_rms_norm(ctx, cur, eps), post_w);
        cur = ggml_mul_mat(ctx, fc_w, cur);
        ggml_build_forward_expand(gf, cur);

        MatchedConformerEncoderGraph mc;
        ASSERT_TRUE(match_conformer_encoder_graph(gf, mc));
        ASSERT_EQ(mc.stem_stages.size(), 5u);
        ASSERT_TRUE(!mc.stem_stages[0].is_depthwise);
        ASSERT_TRUE(mc.stem_stages[1].is_depthwise);
        ASSERT_TRUE(mc.stem_stages[3].is_depthwise);
        ASSERT_EQ(mc.layers.size(), 2u);
        ASSERT_EQ(mc.S, static_cast<uint32_t>(n_pos));
        ASSERT_EQ(mc.hidden_size, static_cast<uint32_t>(H));
        ASSERT_EQ(mc.n_heads, static_cast<uint32_t>(n_head));
        ASSERT_EQ(mc.head_dim, static_cast<uint32_t>(d_head));
        ASSERT_EQ(mc.out_dim, static_cast<uint32_t>(out_dim));
        ASSERT_EQ(mc.layers[0].conv_kernel_size, 9u);
        ASSERT_EQ(mc.uses_flash_attn, use_fa);
        ggml_free(ctx);
    }

    // RMSNorm + RoPE + QK-Norm GQA Self-Attn + Inline QK-Norm Cross-Attn + SwiGLU FFN Decoder
    for (bool use_fa : {true, false}) {
        for (bool use_out_ids : {false, true}) {
            ggml_init_params p{mem_sz, mem.data(), true};
            ggml_context* ctx = ggml_init(p);
            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);

            const int H = 256, FFN = 512, n_head = 4, n_head_kv = 2, d_head = 64;
            const int n_vocab = 1024, max_seq = 128, n_kv = 64, n_enc = 16;
            const int M = use_out_ids ? 4 : 1;
            const float eps = 2.44140625e-10f;
            const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d_head));

            auto* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, n_vocab);
            auto* tok_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
            auto* embd_enc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, n_enc);
            auto* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
            auto* k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
            auto* self_mask = ggml_new_tensor_4d(ctx, use_fa ? GGML_TYPE_F16 : GGML_TYPE_F32, n_kv, M, 1, 1);
            auto* cross_mask = ggml_new_tensor_4d(ctx, use_fa ? GGML_TYPE_F16 : GGML_TYPE_F32, n_enc, M, 1, 1);
            auto* out_ids = use_out_ids ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1) : nullptr;

            auto* inpL = ggml_get_rows(ctx, tok_embd, tok_ids);
            for (int il = 0; il < 2; ++il) {
                auto* k_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_head_kv * d_head, max_seq);
                auto* v_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_head_kv * d_head, max_seq);
                auto* anw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
                auto* wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
                auto* wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, n_head_kv * d_head);
                auto* wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, n_head_kv * d_head);
                auto* wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
                auto* qnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_head);
                auto* knw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_head);

                auto* cur = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, eps), anw);
                auto* Q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wq, cur), d_head, n_head, M);
                auto* K = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wk, cur), d_head, n_head_kv, M);
                auto* V = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wv, cur), d_head, n_head_kv, M);
                Q = ggml_rope_ext(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, Q, eps), qnw),
                                  inp_pos, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                K = ggml_rope_ext(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, K, eps), knw),
                                  inp_pos, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, ggml_reshape_2d(ctx, K, n_head_kv * d_head, M), k_idxs));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, ggml_reshape_2d(ctx, V, n_head_kv * d_head, M), k_idxs));

                auto* qp = ggml_permute(ctx, Q, 0, 2, 1, 3);
                auto* kv_k = ggml_view_3d(ctx, k_cache, d_head, n_kv, n_head_kv, k_cache->nb[1], d_head * 2, 0);
                auto* kv_v = ggml_view_3d(ctx, v_cache, d_head, n_kv, n_head_kv, v_cache->nb[1], d_head * 2, 0);
                if (use_fa) {
                    cur = ggml_reshape_2d(ctx, ggml_flash_attn_ext(ctx, qp, kv_k, kv_v, self_mask, kq_scale, 0.0f, 0.0f), H, M);
                } else {
                    auto* kq = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, kv_k, qp), self_mask, kq_scale, 0.0f);
                    auto* vt = ggml_cont(ctx, ggml_transpose(ctx, kv_v));
                    cur = ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, vt, kq), 0, 2, 1, 3), H, M);
                }
                auto* inpCA = ggml_add(ctx, ggml_mul_mat(ctx, wo, cur), inpL);

                auto* canw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
                auto* cwq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
                auto* cwk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
                auto* cwv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
                auto* cwo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, H);
                auto* cqnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_head);
                auto* cknw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_head);
                cur = ggml_mul(ctx, ggml_rms_norm(ctx, inpCA, eps), canw);
                auto* CQ = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, cwq, cur), d_head, n_head, M), eps), cqnw);
                auto* CK = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, cwk, embd_enc), d_head, n_head, n_enc), eps), cknw);
                auto* CV = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, cwv, embd_enc), d_head, n_head, n_enc);
                auto* cqp = ggml_permute(ctx, CQ, 0, 2, 1, 3);
                if (use_fa) {
                    auto* ckp = ggml_permute(ctx, ggml_cast(ctx, CK, GGML_TYPE_F16), 0, 2, 1, 3);
                    auto* cvp = ggml_permute(ctx, ggml_cast(ctx, CV, GGML_TYPE_F16), 0, 2, 1, 3);
                    cur = ggml_reshape_2d(ctx, ggml_flash_attn_ext(ctx, cqp, ckp, cvp, cross_mask, kq_scale, 0.0f, 0.0f), H, M);
                } else {
                    auto* ckp = ggml_permute(ctx, CK, 0, 2, 1, 3);
                    auto* cvp = ggml_cont(ctx, ggml_permute(ctx, CV, 1, 2, 0, 3));
                    auto* ckq = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, ckp, cqp), cross_mask, kq_scale, 0.0f);
                    cur = ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, cvp, ckq), 0, 2, 1, 3), H, M);
                }
                cur = ggml_mul_mat(ctx, cwo, cur);
                if (il == 1 && out_ids) {
                    cur = ggml_get_rows(ctx, cur, out_ids);
                    inpCA = ggml_get_rows(ctx, inpCA, out_ids);
                }
                auto* ffn_inp = ggml_add(ctx, cur, inpCA);

                auto* fnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
                auto* fgw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, FFN);
                auto* fuw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, FFN);
                auto* fdw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, FFN, H);
                cur = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_inp, eps), fnw);
                cur = ggml_mul_mat(ctx, fdw, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, fgw, cur), ggml_mul_mat(ctx, fuw, cur)));
                inpL = ggml_add(ctx, cur, ffn_inp);
            }
            auto* onw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* rn = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, eps), onw);
            auto* logits = ggml_mul_mat(ctx, tok_embd, rn);
            ggml_build_forward_expand(gf, logits);

            MatchedRopeEncDecDecoderGraph md;
            ASSERT_TRUE(match_rope_encdec_decoder_graph(gf, md));
            ASSERT_EQ(md.layers.size(), 2u);
            ASSERT_EQ(md.M, static_cast<uint32_t>(M));
            ASSERT_EQ(md.n_outputs, use_out_ids ? 1u : static_cast<uint32_t>(M));
            ASSERT_EQ(md.n_enc, static_cast<uint32_t>(n_enc));
            ASSERT_EQ(md.n_heads, static_cast<uint32_t>(n_head));
            ASSERT_EQ(md.n_kv_heads, static_cast<uint32_t>(n_head_kv));
            ASSERT_EQ(md.n_cross_heads, static_cast<uint32_t>(n_head));
            ASSERT_EQ(md.head_dim, static_cast<uint32_t>(d_head));
            ASSERT_EQ(md.vocab_size, static_cast<uint32_t>(n_vocab));
            ASSERT_EQ(md.uses_flash_attn, use_fa);
            ASSERT_TRUE(md.embd_enc == embd_enc);
            ASSERT_TRUE(md.tok_embd_w == tok_embd);
            ASSERT_TRUE(md.layers[0].self_q_norm_w != nullptr);
            ASSERT_TRUE(md.layers[0].cross_q_norm_w != nullptr);
            ggml_free(ctx);
        }
    }

    // Negative counterexamples: must reject graphs missing Conformer conv / cross-attn
    {
        ggml_init_params p{mem_sz, mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 1024, false);
        auto* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 8);
        auto* w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 64, 64);
        auto* y = ggml_mul_mat(ctx, w, x);
        ggml_build_forward_expand(gf, y);
        MatchedConformerEncoderGraph mc;
        MatchedRopeEncDecDecoderGraph md;
        MatchedStftMelGraph ms;
        ASSERT_TRUE(!match_conformer_encoder_graph(gf, mc));
        ASSERT_TRUE(!match_rope_encdec_decoder_graph(gf, md));
        ASSERT_TRUE(!match_stft_mel_graph(gf, ms));
        ggml_free(ctx);
    }

    // STFT-Mel pure-topology DAG matcher
    {
        ggml_init_params p{mem_sz, mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 1024, false);
        const int frame_size = 64, hop = 32, n_frames = 16, n_fft = 33, n_mel = 16;
        auto* inp_samples = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (n_frames - 1) * hop + frame_size);
        auto* inp_dft = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, frame_size, 2 * n_fft);
        auto* inp_filters = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_fft, n_mel);
        auto* cur = ggml_cont(ctx, ggml_view_2d(ctx, inp_samples, frame_size, n_frames, hop * sizeof(float), 0));
        cur = ggml_mul_mat(ctx, inp_dft, cur);
        cur = ggml_sqr(ctx, cur);
        cur = ggml_add(ctx,
                       ggml_view_2d(ctx, cur, n_fft, n_frames, cur->nb[1], 0),
                       ggml_view_2d(ctx, cur, n_fft, n_frames, cur->nb[1], n_fft * sizeof(float)));
        cur = ggml_mul_mat(ctx, cur, inp_filters);
        cur = ggml_scale_bias(ctx, cur, 1.0f, 1e-5f);
        ggml_build_forward_expand(gf, cur);
        MatchedStftMelGraph ms;
        ASSERT_TRUE(match_stft_mel_graph(gf, ms));
        ASSERT_EQ(ms.frame_size, static_cast<uint32_t>(frame_size));
        ASSERT_EQ(ms.n_frames, static_cast<uint32_t>(n_frames));
        ASSERT_EQ(ms.hop_length, static_cast<uint32_t>(hop));
        ASSERT_EQ(ms.n_fft_bins, static_cast<uint32_t>(n_fft));
        ASSERT_EQ(ms.n_mel, static_cast<uint32_t>(n_mel));
        ASSERT_NEAR(ms.scale, 1.0f, 1e-6f);
        ASSERT_NEAR(ms.bias, 1e-5f, 1e-9f);
        ggml_free(ctx);
    }
}

#endif // CV84X6_HAS_GGML_PLAN

TEST_CASE(conformer_primitives_1_2_4core_g2_g3_poison) {
    // 1. NHWC Depthwise Conv2D (3x3, stride=2, pad=1, C=64, bias + SiLU/None) across 1/2/4 cores
    for (uint32_t nc : {1u, 2u, 4u}) {
        const uint32_t IH = 19, IW = 32, C = 64, KH = 3, KW = 3;
        auto x_f32 = rand_vec(IH * IW * C, 801 + nc, -1.5f, 1.5f);
        auto w_raw = rand_vec(C * KH * KW, 811 + nc, -0.5f, 0.5f);
        auto w_packed = pack_conv2d_dw_weight_to_f32(w_raw.data(), KW, KH, C);
        auto b_f32 = rand_vec(C, 821 + nc, -0.2f, 0.2f);
        auto y_ref = cpu_ref_conv2d_dw(x_f32.data(), IH, IW, C, w_packed.data(), KH, KW,
                                       2, 2, 1, 1, 1, 1, b_f32.data(), AudioConvAct::Silu);

        Conv2dDwConfig cfg;
        cfg.IH = IH; cfg.IW = IW; cfg.C = C; cfg.KH = KH; cfg.KW = KW;
        cfg.stride_h = 2; cfg.stride_w = 2; cfg.pad_h = 1; cfg.pad_w = 1;
        cfg.has_bias = true; cfg.post_act = AudioConvAct::Silu;
        cfg.tag_in = 4; cfg.tag_out = 5; cfg.tag_scratch = 6; cfg.tag_weight = 9; cfg.tag_bias = 10;
        const auto sp = plan_conv2d_dw_scratch(cfg);

        MultiCoreCmdBuffer cmd(nc, 0);
        emit_conv2d_dw_4core(cmd, cfg);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, align_up(x_f32.size() * 2u, 4096u), true, true);
        emu.alloc_region(5, align_up(y_ref.size() * 2u, 4096u), true, true);
        emu.alloc_region(6, static_cast<size_t>(sp.scratch_bytes), true, true);
        emu.alloc_region(9, align_up(w_packed.size() * 4u, 4096u), true, true);
        emu.alloc_region(10, align_up(b_f32.size() * 4u, 4096u), true, true);
        auto x_bf = to_bf16(x_f32);
        emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
        emu.write_region(9, 0, w_packed.data(), w_packed.size() * 4u);
        emu.write_region(10, 0, b_f32.data(), b_f32.size() * 4u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);

        std::vector<uint16_t> out_bf(y_ref.size());
        emu.read_region(5, 0, out_bf.data(), out_bf.size() * 2u);
        ASSERT_TRUE(cosine_sim(from_bf16(out_bf), y_ref) >= 0.9998);
    }

    // 2. Conformer Depthwise Conv1D Module Core (Split-GLU(sigmoid) + k=9 DWConv1D + bias + Affine + SiLU)
    for (uint32_t nc : {1u, 2u, 4u}) {
        const uint32_t S = 37, C = 128, K = 9, pad = 4;
        auto x_f32 = rand_vec(S * 2u * C, 901 + nc, -2.0f, 2.0f);
        auto w_ck = rand_vec(C * K, 911 + nc, -0.4f, 0.4f);
        auto w_tm = pack_dw_conv1d_weight_kc_to_time_major(w_ck.data(), K, C);
        auto dw_b = rand_vec(C, 921 + nc, -0.2f, 0.2f);
        auto nw = rand_vec(C, 931 + nc, 0.5f, 1.5f);
        auto nb = rand_vec(C, 941 + nc, -0.3f, 0.3f);
        auto y_ref = cpu_ref_conformer_dw_conv(x_f32.data(), S, C, w_tm.data(), K, pad, pad, true,
                                               dw_b.data(), nw.data(), nb.data(), AudioConvAct::Silu);

        ConformerDwConvConfig cfg;
        cfg.S = S; cfg.C = C; cfg.kernel_size = K; cfg.pad_left = pad; cfg.pad_right = pad;
        cfg.fused_glu_sigmoid = true; cfg.has_dw_bias = true; cfg.has_affine = true;
        cfg.post_act = AudioConvAct::Silu;
        cfg.tag_in = 4; cfg.tag_out = 5; cfg.tag_scratch = 6; cfg.tag_dw_w = 9; cfg.tag_params = 10;
        cfg.offset_dw_b = 0;
        cfg.offset_norm_w = align_up(C * 4u, 256u);
        cfg.offset_norm_b = align_up(cfg.offset_norm_w + C * 4u, 256u);
        const uint64_t sc_bytes = plan_conformer_dw_conv_scratch(cfg);

        MultiCoreCmdBuffer cmd(nc, 0);
        emit_conformer_dw_conv_4core(cmd, cfg);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, align_up(x_f32.size() * 2u, 4096u), true, true);
        emu.alloc_region(5, align_up(y_ref.size() * 2u, 4096u), true, true);
        emu.alloc_region(6, static_cast<size_t>(sc_bytes), true, true);
        emu.alloc_region(9, align_up(w_tm.size() * 4u, 4096u), true, true);
        emu.alloc_region(10, align_up(cfg.offset_norm_b + C * 4u, 4096u), true, true);
        auto x_bf = to_bf16(x_f32);
        emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
        emu.write_region(9, 0, w_tm.data(), w_tm.size() * 4u);
        emu.write_region(10, cfg.offset_dw_b, dw_b.data(), C * 4u);
        emu.write_region(10, cfg.offset_norm_w, nw.data(), C * 4u);
        emu.write_region(10, cfg.offset_norm_b, nb.data(), C * 4u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);

        std::vector<uint16_t> out_bf(y_ref.size());
        emu.read_region(5, 0, out_bf.data(), out_bf.size() * 2u);
        ASSERT_TRUE(cosine_sim(from_bf16(out_bf), y_ref) >= 0.9998);
    }

    // 3. Scaled Residual Add (in-place a + 0.5*b) + Permute [C,H,W] -> [H,C,W]
    for (uint32_t nc : {1u, 2u, 4u}) {
        const uint32_t M = 23, N = 128;
        auto a = rand_vec(M * N, 1001 + nc, -2.0f, 2.0f);
        auto b = rand_vec(M * N, 1011 + nc, -2.0f, 2.0f);
        std::vector<float> ref(M * N);
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = a[i] + 0.5f * b[i];

        ScaledResidualAddConfig rc;
        rc.M = M; rc.N = N; rc.scale_a = 1.0f; rc.scale_b = 0.5f;
        rc.tag_a = 4; rc.tag_b = 5; rc.tag_out = 4;
        MultiCoreCmdBuffer cmd(nc, 0);
        emit_scaled_residual_add_4core(cmd, rc);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, align_up(M * N * 2u, 4096u), true, true);
        emu.alloc_region(5, align_up(M * N * 2u, 4096u), true, true);
        auto abf = to_bf16(a); auto bbf = to_bf16(b);
        emu.write_region(4, 0, abf.data(), abf.size() * 2u);
        emu.write_region(5, 0, bbf.data(), bbf.size() * 2u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);

        std::vector<uint16_t> out_bf(M * N);
        emu.read_region(4, 0, out_bf.data(), out_bf.size() * 2u);
        ASSERT_TRUE(cosine_sim(from_bf16(out_bf), ref) >= 0.9999);
    }

    for (uint32_t nc : {1u, 2u, 4u}) {
        const uint32_t C = 32, H = 19, W = 16;
        auto in = rand_vec(C * H * W, 1101 + nc, -3.0f, 3.0f);
        auto in_bf = to_bf16(in);
        std::vector<uint16_t> ref_bf(C * H * W);
        for (uint32_t c = 0; c < C; ++c)
            for (uint32_t h = 0; h < H; ++h)
                for (uint32_t w = 0; w < W; ++w)
                    ref_bf[(h * C + c) * W + w] = in_bf[(c * H + h) * W + w];

        PermuteChwToHcwConfig pc;
        pc.C = C; pc.H = H; pc.W = W; pc.tag_in = 4; pc.tag_out = 5;
        MultiCoreCmdBuffer cmd(nc, 0);
        emit_permute_chw_to_hcw_4core(cmd, pc);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, align_up(in_bf.size() * 2u, 4096u), true, true);
        emu.alloc_region(5, align_up(ref_bf.size() * 2u, 4096u), true, true);
        emu.write_region(4, 0, in_bf.data(), in_bf.size() * 2u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);

        std::vector<uint16_t> out_bf(ref_bf.size());
        emu.read_region(5, 0, out_bf.data(), out_bf.size() * 2u);
        ASSERT_TRUE(out_bf == ref_bf);
    }

    // 5. Exact-FP32 STFT Power & Magnitude Spectrum + Mel Filterbank across 1/2/4 cores with NaN poisoning
    for (bool use_mag : {false, true}) {
        for (uint32_t nc : {1u, 2u, 4u}) {
            const uint32_t n_frames = 71, f_pad = 64, n_fft_pad = 128, n_mel_pad = 64;
            auto frames = rand_vec(n_frames * f_pad, 901 + nc + (use_mag ? 100 : 0), -0.5f, 0.5f);
            // Force first frame to exact silence (0.0f) to verify NaN-free sqrt(0)
            std::fill(frames.begin(), frames.begin() + f_pad, 0.0f);
            auto w_re = rand_vec(n_fft_pad * f_pad, 911 + nc, -0.2f, 0.2f);
            auto w_im = rand_vec(n_fft_pad * f_pad, 921 + nc, -0.2f, 0.2f);
            auto w_mel = rand_vec(n_mel_pad * n_fft_pad, 931 + nc, 0.0f, 0.1f);
            auto y_ref = cpu_ref_stft_mel_f32(frames.data(), n_frames, f_pad,
                                              w_re.data(), w_im.data(), n_fft_pad,
                                              w_mel.data(), n_mel_pad, 1.0f, 1e-5f, use_mag);

            StftMelF32Config sc;
            sc.n_frames = n_frames;
            sc.frame_size_pad = f_pad;
            sc.n_fft_pad = n_fft_pad;
            sc.n_mel_pad = n_mel_pad;
            sc.scale = 1.0f;
            sc.bias = 1e-5f;
            sc.use_magnitude = use_mag;
            sc.tag_in = 4;
            sc.tag_w = 9;
            sc.tag_out = 5;
            sc.offset_w_re = 0;
            sc.offset_w_im = align_up(static_cast<uint64_t>(n_fft_pad) * f_pad * 4ULL, 4096ULL);
            sc.offset_w_mel = sc.offset_w_im * 2ULL;

            MultiCoreCmdBuffer cmd(nc, 0);
            emit_stft_mel_f32_4core(cmd, sc);
            cmd.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            IsaEmulator emu;
            emu.alloc_region(4, align_up(frames.size() * 4u, 4096u), true, true);
            emu.alloc_region(5, align_up(y_ref.size() * 4u, 4096u), true, true);
            emu.alloc_region(9, align_up(sc.offset_w_mel + w_mel.size() * 4u, 4096u), true, true);
            emu.write_region(4, 0, frames.data(), frames.size() * 4u);
            emu.write_region(9, sc.offset_w_re, w_re.data(), w_re.size() * 4u);
            emu.write_region(9, sc.offset_w_im, w_im.data(), w_im.size() * 4u);
            emu.write_region(9, sc.offset_w_mel, w_mel.data(), w_mel.size() * 4u);
            ASSERT_TRUE(emu.execute(cmd, true).ok);

            std::vector<float> y_got(y_ref.size(), 0.0f);
            emu.read_region(5, 0, y_got.data(), y_got.size() * 4u);
            float max_diff = 0.0f;
            for (size_t i = 0; i < y_ref.size(); ++i) {
                ASSERT_TRUE(std::isfinite(y_got[i]));
                max_diff = std::max(max_diff, std::abs(y_got[i] - y_ref[i]));
            }
            ASSERT_TRUE(max_diff < 1e-4f);
        }
    }

    // 5b. Magnitude STFT-Mel + Clamp graph matcher regression
    {
        std::vector<uint8_t> mem(2 * 1024 * 1024, 0);
        ggml_init_params p{mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        const int frame_size = 320, hop = 160, n_frames = 32, n_fft = 161, n_mel = 128;
        auto* samples = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (n_frames - 1) * hop + frame_size);
        auto* dft = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, frame_size, 2 * n_fft);
        auto* filters = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_fft, n_mel);
        auto* cur = ggml_cont(ctx, ggml_view_2d(ctx, samples, frame_size, n_frames, hop * sizeof(float), 0));
        cur = ggml_sqr(ctx, ggml_mul_mat(ctx, dft, cur));
        cur = ggml_add(ctx,
                       ggml_view_2d(ctx, cur, n_fft, n_frames, cur->nb[1], 0),
                       ggml_view_2d(ctx, cur, n_fft, n_frames, cur->nb[1], n_fft * sizeof(float)));
        cur = ggml_sqrt(ctx, cur);
        cur = ggml_clamp(ctx, ggml_mul_mat(ctx, cur, filters), 1e-5f, 1e30f);
        ggml_build_forward_expand(gf, cur);

        MatchedStftMelGraph sm;
        ASSERT_TRUE(match_stft_mel_graph(gf, sm));
        ASSERT_TRUE(sm.use_magnitude);
        ASSERT_TRUE(sm.has_clamp);
        ASSERT_EQ(sm.frame_size, static_cast<uint32_t>(frame_size));
        ASSERT_EQ(sm.n_fft_bins, static_cast<uint32_t>(n_fft));
        ASSERT_EQ(sm.n_mel, static_cast<uint32_t>(n_mel));
        ggml_free(ctx);
    }
}

TEST_CASE(streaming_conformer_primitives_g2_g3_and_graph_matcher) {
    // 1. Chunked Local RPE Self-Attention with streaming KV state & softcap=50 across 1/2/4 cores (NaN-poisoned)
    for (uint32_t nc : {1u, 2u, 4u}) {
        const uint32_t S_pos = 29u, n_heads = 4u, D = 64u, H = n_heads * D;
        const uint32_t C = 12u, P = 12u, S_ctx = C + P, R = P + 1u;
        const uint32_t B = (S_pos + C - 1u) / C;
        const float q_scale = (1.0f / std::sqrt(static_cast<float>(D))) / std::log(2.0f);
        const float k_scale = std::log(1.0f + std::exp(1.0f)) / std::log(2.0f);
        const float softcap = 50.0f;

        auto q_f = rand_vec(S_pos * H, 2001 + nc, -0.7f, 0.7f);
        auto k_f = rand_vec(S_pos * H, 2002 + nc, -0.7f, 0.7f);
        auto v_f = rand_vec(S_pos * H, 2003 + nc, -0.7f, 0.7f);
        auto pr_f = rand_vec(R * H, 2004 + nc, -0.5f, 0.5f);
        auto sk_in = rand_vec(P * H, 2005 + nc, -0.5f, 0.5f);
        auto sv_in = rand_vec(P * H, 2006 + nc, -0.5f, 0.5f);
        auto qds = rand_vec(D, 2007 + nc, 0.6f, 1.4f);
        auto kds = rand_vec(D, 2008 + nc, 0.6f, 1.4f);
        std::vector<float> kq_mask(B * C * S_ctx, 0.0f);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t r = 0; r < C; ++r) {
                for (uint32_t s = 0; s < S_ctx; ++s) {
                    const bool valid_k = (b * C + s) < (P + S_pos);
                    const bool causal = (s <= r + P);
                    kq_mask[(b * C + r) * S_ctx + s] = (valid_k && causal) ? 0.0f : -1e9f;
                }
            }
        }

        auto q_bf = to_bf16(q_f), k_bf = to_bf16(k_f), v_bf = to_bf16(v_f);
        auto pr_bf = to_bf16(pr_f), ski_bf = to_bf16(sk_in), svi_bf = to_bf16(sv_in);
        std::vector<float> ref_sk_out, ref_sv_out;
        auto ref_out = cpu_ref_chunked_local_rpe_attn(
            from_bf16(q_bf).data(), from_bf16(k_bf).data(), from_bf16(v_bf).data(),
            from_bf16(pr_bf).data(), kq_mask.data(),
            from_bf16(ski_bf).data(), from_bf16(svi_bf).data(),
            qds.data(), kds.data(),
            S_pos, n_heads, D, C, P, q_scale, k_scale, softcap,
            &ref_sk_out, &ref_sv_out);

        const uint64_t kv_hm_b = plan_chunked_local_rpe_attn_kv_bytes(S_pos, n_heads, D, C, P);
        uint64_t cur = 0;
        auto alloc_b = [&](uint64_t nb) { uint64_t o = cur; cur += align_up(nb, 4096ULL); return o; };
        const uint64_t off_q = alloc_b(q_bf.size() * 2u);
        const uint64_t off_k = alloc_b(k_bf.size() * 2u);
        const uint64_t off_v = alloc_b(v_bf.size() * 2u);
        const uint64_t off_pr = alloc_b(pr_bf.size() * 2u);
        const uint64_t off_k_hm = alloc_b(kv_hm_b);
        const uint64_t off_v_hm = alloc_b(kv_hm_b);
        const uint64_t off_out = alloc_b(S_pos * H * 2u);
        const uint64_t off_ski = alloc_b(P * H * 2u);
        const uint64_t off_svi = alloc_b(P * H * 2u);
        const uint64_t off_sko = alloc_b(P * H * 2u);
        const uint64_t off_svo = alloc_b(P * H * 2u);
        const uint64_t off_kds = align_up(D * 4ULL, 256ULL);

        ChunkedLocalRpeAttnConfig ac;
        ac.S_pos = S_pos; ac.n_heads = n_heads; ac.head_dim = D;
        ac.chunk_size = C; ac.max_past = P;
        ac.q_scale = q_scale; ac.k_scale = k_scale; ac.softcap = softcap;
        ac.has_q_dim_scale = true; ac.has_k_dim_scale = true;
        ac.has_rpe = true; ac.has_kv_state = true;
        ac.tag_act = 4; ac.offset_q = off_q; ac.offset_k = off_k; ac.offset_v = off_v;
        ac.offset_p_rel = off_pr; ac.offset_k_hm = off_k_hm; ac.offset_v_hm = off_v_hm;
        ac.offset_out = off_out; ac.offset_state_in_k = off_ski; ac.offset_state_in_v = off_svi;
        ac.offset_state_out_k = off_sko; ac.offset_state_out_v = off_svo;
        ac.tag_weights = 9; ac.offset_q_dim_scale = 0; ac.offset_k_dim_scale = off_kds;
        ac.tag_dynamic = 10; ac.offset_kq_mask = 0;

        MultiCoreCmdBuffer cmd(nc, 0);
        emit_chunked_local_rpe_attn_4core(cmd, ac);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, cur, true, true);
        emu.alloc_region(9, off_kds + 4096u, false, true);
        emu.alloc_region(10, align_up(kq_mask.size() * 4u, 4096u), false, true);
        emu.write_region(4, off_q, q_bf.data(), q_bf.size() * 2u);
        emu.write_region(4, off_k, k_bf.data(), k_bf.size() * 2u);
        emu.write_region(4, off_v, v_bf.data(), v_bf.size() * 2u);
        emu.write_region(4, off_pr, pr_bf.data(), pr_bf.size() * 2u);
        emu.write_region(4, off_ski, ski_bf.data(), ski_bf.size() * 2u);
        emu.write_region(4, off_svi, svi_bf.data(), svi_bf.size() * 2u);
        emu.write_region(9, 0, qds.data(), qds.size() * 4u);
        emu.write_region(9, off_kds, kds.data(), kds.size() * 4u);
        emu.write_region(10, 0, kq_mask.data(), kq_mask.size() * 4u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);

        std::vector<uint16_t> got_o(S_pos * H), got_sk(P * H), got_sv(P * H);
        emu.read_region(4, off_out, got_o.data(), got_o.size() * 2u);
        emu.read_region(4, off_sko, got_sk.data(), got_sk.size() * 2u);
        emu.read_region(4, off_svo, got_sv.data(), got_sv.size() * 2u);
        ASSERT_TRUE(cosine_sim(from_bf16(got_o), ref_out) >= 0.9995);
        ASSERT_TRUE(cosine_sim(from_bf16(got_sk), ref_sk_out) >= 0.9999);
        ASSERT_TRUE(cosine_sim(from_bf16(got_sv), ref_sv_out) >= 0.9999);
    }

    // 2. Causal Streaming Conformer DWConv1D (has_left_state + write_left_state) across 1/2/4 cores
    for (uint32_t nc : {1u, 2u, 4u}) {
        const uint32_t S = 29u, C = 64u, K = 5u, d_conv = K - 1u;
        auto x_f = rand_vec(S * 2u * C, 2101 + nc, -1.5f, 1.5f);
        auto st_in = rand_vec(d_conv * C, 2102 + nc, -1.0f, 1.0f);
        auto dw_w = rand_vec(K * C, 2103 + nc, -0.5f, 0.5f);
        auto x_bf = to_bf16(x_f), st_bf = to_bf16(st_in);

        // Reference: SplitGLU -> concat(st_in, glu) -> causal DWConv1D -> SiLU
        auto xf = from_bf16(x_bf);
        auto sf = from_bf16(st_bf);
        std::vector<float> buf((d_conv + S) * C, 0.0f);
        std::memcpy(buf.data(), sf.data(), d_conv * C * sizeof(float));
        for (uint32_t t = 0; t < S; ++t) {
            for (uint32_t c = 0; c < C; ++c) {
                float val = xf[t * 2u * C + c];
                float gate = xf[t * 2u * C + C + c];
                buf[(d_conv + t) * C + c] = val / (1.0f + std::exp(-gate));
            }
        }
        std::vector<float> ref_st_out(buf.begin() + S * C, buf.end());
        std::vector<float> ref_y(S * C, 0.0f);
        for (uint32_t t = 0; t < S; ++t) {
            for (uint32_t c = 0; c < C; ++c) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; ++k) acc += buf[(t + k) * C + c] * dw_w[k * C + c];
                ref_y[t * C + c] = acc / (1.0f + std::exp(-acc));
            }
        }

        const uint64_t sc_b = align_up(static_cast<uint64_t>(d_conv + S) * C * 2u, 4096ULL);
        const uint64_t off_in = 0ULL;
        const uint64_t off_out = align_up(x_bf.size() * 2u, 4096ULL);
        const uint64_t off_sc = off_out + align_up(S * C * 2u, 4096ULL);
        const uint64_t off_sti = off_sc + sc_b;
        const uint64_t off_sto = off_sti + align_up(d_conv * C * 2u, 4096ULL);
        const uint64_t total_act = off_sto + align_up(d_conv * C * 2u, 4096ULL);

        ConformerDwConvConfig cdc;
        cdc.S = S; cdc.C = C; cdc.kernel_size = K; cdc.pad_left = d_conv; cdc.pad_right = 0u;
        cdc.fused_glu_sigmoid = true; cdc.has_dw_bias = false; cdc.has_affine = false;
        cdc.post_act = AudioConvAct::Silu;
        cdc.has_left_state = true; cdc.write_left_state = true;
        cdc.tag_in = 4; cdc.tag_out = 4; cdc.tag_scratch = 4;
        cdc.tag_state_in = 4; cdc.tag_state_out = 4; cdc.tag_dw_w = 9;
        cdc.offset_in = off_in; cdc.offset_out = off_out; cdc.offset_scratch = off_sc;
        cdc.offset_state_in = off_sti; cdc.offset_state_out = off_sto; cdc.offset_dw_w = 0;

        MultiCoreCmdBuffer cmd(nc, 0);
        emit_conformer_dw_conv_4core(cmd, cdc);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator emu;
        emu.alloc_region(4, total_act, true, true);
        emu.alloc_region(9, align_up(dw_w.size() * 4u, 4096u), false, true);
        emu.write_region(4, off_in, x_bf.data(), x_bf.size() * 2u);
        emu.write_region(4, off_sti, st_bf.data(), st_bf.size() * 2u);
        emu.write_region(9, 0, dw_w.data(), dw_w.size() * 4u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);

        std::vector<uint16_t> got_y(S * C), got_st(d_conv * C);
        emu.read_region(4, off_out, got_y.data(), got_y.size() * 2u);
        emu.read_region(4, off_sto, got_st.data(), got_st.size() * 2u);
        ASSERT_TRUE(cosine_sim(from_bf16(got_y), ref_y) >= 0.9995);
        ASSERT_TRUE(cosine_sim(from_bf16(got_st), ref_st_out) >= 0.9999);
    }

    // 3. Pure-DAG Streaming Conformer graph matcher (BF16 & Q8_0, clamped linears, all state_out_*)
    const size_t mem_sz = 128u * 1024u * 1024u;
    std::vector<uint8_t> mem(mem_sz);
    for (ggml_type wtp : {GGML_TYPE_BF16, GGML_TYPE_Q8_0}) {
        ggml_init_params p{mem_sz, mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);

        const int T_raw = 48, n_mel = 64, C0 = 32, C1 = 16;
        const int H = 256, FFN = 512, n_head = 4, d_head = 64, out_mid = 192, out_dim = 256;
        const int C_blk = 12, P_blk = 12, S_ctx = C_blk + P_blk, R_blk = P_blk + 1;
        const float eps = 1e-6f;

        auto build_mm = [&](ggml_tensor* w, ggml_tensor* x) {
            auto* c = ggml_clamp(ctx, x, -4.0f, 4.0f);
            auto* y = ggml_mul_mat(ctx, w, c);
            return ggml_clamp(ctx, y, -8.0f, 8.0f);
        };

        auto* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_raw, n_mel);
        auto* st_in_pos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
        auto* st_in_s0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_mel, 1);
        auto* st_in_s1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (n_mel - 1) / 2 + 1, C0);

        std::vector<ggml_tensor*> state_outs;
        auto* cur = ggml_cont(ctx, ggml_transpose(ctx, inp));
        {
            const int chs[2] = {C0, C1};
            ggml_tensor* sins[2] = {st_in_s0, st_in_s1};
            for (int i = 0; i < 2; ++i) {
                auto* left = ggml_reshape_3d(ctx, sins[i], cur->ne[0], 1, cur->ne[2]);
                cur = ggml_concat(ctx, left, cur, 1);
                auto* last = ggml_view_3d(ctx, cur, cur->ne[0], 1, cur->ne[2], cur->nb[1], cur->nb[2], (cur->ne[1] - 1) * cur->nb[1]);
                state_outs.push_back(ggml_reshape_2d(ctx, ggml_cont(ctx, last), cur->ne[0], cur->ne[2]));
                cur = ggml_pad_ext(ctx, cur, 0, 0, 0, 1, 0, 0, 0, 0);
                auto* cw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, cur->ne[2], chs[i]);
                auto* nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, chs[i]);
                cur = ggml_conv_2d(ctx, cw, cur, 2, 2, 1, 0, 1, 1);
                cur = ggml_cont(ctx, ggml_permute(ctx, cur, 1, 2, 0, 3));
                cur = ggml_mul(ctx, ggml_norm(ctx, cur, eps), nw);
                cur = ggml_cont(ctx, ggml_permute(ctx, cur, 2, 0, 1, 3));
                cur = ggml_relu(ctx, cur);
            }
            cur = ggml_cont(ctx, ggml_permute(ctx, cur, 1, 2, 0, 3));
            cur = ggml_reshape_2d(ctx, cur, cur->ne[0] * cur->ne[1], cur->ne[2]);
            auto* proj_w = ggml_new_tensor_2d(ctx, wtp, cur->ne[0], H);
            cur = build_mm(proj_w, cur);
        }
        const int64_t n_pos = cur->ne[1];
        const int64_t B_blk = (n_pos + C_blk - 1) / C_blk;
        const int64_t Np = B_blk * C_blk;
        const int64_t pad_seq = Np - n_pos;
        state_outs.push_back(ggml_scale_bias(ctx, st_in_pos, 1.0f, (float)n_pos));
        auto* pos_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, R_blk);
        auto* kq_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S_ctx, C_blk, B_blk);

        auto build_half_ffn = [&](ggml_tensor* x_in) {
            auto* nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* uw = ggml_new_tensor_2d(ctx, wtp, H, FFN);
            auto* dw = ggml_new_tensor_2d(ctx, wtp, FFN, H);
            auto* pnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* h = ggml_mul(ctx, ggml_rms_norm(ctx, x_in, eps), nw);
            h = build_mm(dw, ggml_silu(ctx, build_mm(uw, h)));
            h = ggml_mul(ctx, ggml_rms_norm(ctx, h, eps), pnw);
            return ggml_add(ctx, x_in, ggml_scale(ctx, h, 0.5f));
        };

        for (int il = 0; il < 2; ++il) {
            cur = build_half_ffn(cur);
            auto* anw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* qw = ggml_new_tensor_2d(ctx, wtp, H, H);
            auto* kw = ggml_new_tensor_2d(ctx, wtp, H, H);
            auto* vw = ggml_new_tensor_2d(ctx, wtp, H, H);
            auto* ow = ggml_new_tensor_2d(ctx, wtp, H, H);
            auto* apnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* qdsw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_head);
            auto* relw = ggml_new_tensor_2d(ctx, wtp, H, H);
            auto* sink = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, P_blk);
            auto* sinv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, P_blk);

            auto* x = ggml_mul(ctx, ggml_rms_norm(ctx, cur, eps), anw);
            auto* Q = ggml_reshape_3d(ctx, build_mm(qw, x), d_head, n_head, n_pos);
            auto* K = ggml_reshape_3d(ctx, build_mm(kw, x), d_head, n_head, n_pos);
            auto* V = ggml_reshape_3d(ctx, build_mm(vw, x), d_head, n_head, n_pos);
            Q = ggml_mul(ctx, ggml_scale(ctx, Q, 0.18f), ggml_reshape_3d(ctx, qdsw, d_head, 1, 1));
            K = ggml_scale(ctx, K, 1.89f);
            Q = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, ggml_pad(ctx, Q, 0, 0, pad_seq, 0), d_head, n_head, C_blk, B_blk), 0, 3, 1, 2));
            auto mk_kv = [&](ggml_tensor* t, ggml_tensor* sin) {
                t = ggml_concat(ctx, ggml_reshape_3d(ctx, sin, d_head, n_head, P_blk), t, 2);
                auto* tail = ggml_view_3d(ctx, t, d_head, n_head, P_blk, t->nb[1], t->nb[2], n_pos * t->nb[2]);
                state_outs.push_back(ggml_reshape_2d(ctx, ggml_cont(ctx, tail), H, P_blk));
                t = ggml_pad_ext(ctx, t, 0, 0, 0, 0, 0, S_ctx * B_blk - P_blk - n_pos, 0, 0);
                return ggml_cont(ctx, ggml_view_4d(ctx, t, d_head, n_head, S_ctx, B_blk, t->nb[1], t->nb[2], C_blk * t->nb[2], 0));
            };
            auto* Kblk = ggml_cont(ctx, ggml_permute(ctx, mk_kv(K, sink), 0, 3, 1, 2));
            auto* Vblk = ggml_cont(ctx, ggml_permute(ctx, mk_kv(V, sinv), 1, 3, 0, 2));
            auto* ac = ggml_mul_mat(ctx, Kblk, Q);
            auto* rp = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, relw, pos_emb), d_head, n_head, R_blk), 0, 2, 1, 3));
            auto* bd = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, rp, ggml_reshape_3d(ctx, Q, d_head, C_blk * B_blk, n_head)), R_blk, C_blk, B_blk, n_head);
            bd = ggml_pad(ctx, bd, S_ctx + 1 - R_blk, 0, 0, 0);
            bd = ggml_reshape_3d(ctx, bd, (S_ctx + 1) * C_blk, B_blk, n_head);
            bd = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_view_3d(ctx, bd, C_blk * S_ctx, B_blk, n_head, bd->nb[1], bd->nb[2], 0)), S_ctx, C_blk, B_blk, n_head);
            auto* sc = ggml_add(ctx, ac, bd);
            sc = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, sc, 1.0f / 50.0f)), 50.0f);
            sc = ggml_add(ctx, sc, kq_mask);
            auto* ao = ggml_cont_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, Vblk, ggml_soft_max(ctx, sc)), 0, 2, 3, 1)), H, C_blk * B_blk);
            if (pad_seq > 0) ao = ggml_cont(ctx, ggml_view_2d(ctx, ao, H, n_pos, ao->nb[1], 0));
            ao = ggml_mul(ctx, ggml_rms_norm(ctx, build_mm(ow, ao), eps), apnw);
            cur = ggml_add(ctx, cur, ao);

            // Conv module
            auto* cnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* pw1 = ggml_new_tensor_2d(ctx, wtp, H, 2 * H);
            auto* dww = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 5, H);
            auto* crnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* pw2 = ggml_new_tensor_2d(ctx, wtp, H, H);
            auto* sinc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, H);
            auto* cx = build_mm(pw1, ggml_mul(ctx, ggml_rms_norm(ctx, cur, eps), cnw));
            auto* gate = ggml_sigmoid(ctx, ggml_cont(ctx, ggml_view_2d(ctx, cx, H, n_pos, cx->nb[1], H * cx->nb[0])));
            cx = ggml_cont(ctx, ggml_transpose(ctx, ggml_mul(ctx, ggml_view_2d(ctx, cx, H, n_pos, cx->nb[1], 0), gate)));
            cx = ggml_concat(ctx, sinc, cx, 0);
            state_outs.push_back(ggml_cont(ctx, ggml_view_2d(ctx, cx, 4, H, cx->nb[1], n_pos * cx->nb[0])));
            cx = ggml_ssm_conv(ctx, cx, dww);
            cx = ggml_silu(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, cx, eps), crnw));
            cur = ggml_add(ctx, cur, build_mm(pw2, cx));

            cur = build_half_ffn(cur);
            auto* ln2w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            cur = ggml_mul(ctx, ggml_rms_norm(ctx, cur, eps), ln2w);
        }
        auto* aop_w = ggml_new_tensor_2d(ctx, wtp, H, out_mid);
        auto* aop_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_mid);
        auto* mip_w = ggml_new_tensor_2d(ctx, wtp, out_mid, out_dim);
        cur = ggml_add(ctx, build_mm(aop_w, cur), aop_b);
        cur = build_mm(mip_w, ggml_rms_norm(ctx, cur, eps));
        for (auto* so : state_outs) ggml_build_forward_expand(gf, so);
        ggml_build_forward_expand(gf, cur);

        MatchedStreamingConformerGraph sc;
        ASSERT_TRUE(match_streaming_conformer_graph(gf, sc));
        ASSERT_EQ(sc.stem_stages.size(), 2u);
        ASSERT_TRUE(sc.stem_stages[0].state_in == st_in_s0 && sc.stem_stages[0].state_out != nullptr);
        ASSERT_TRUE(sc.stem_stages[1].state_in == st_in_s1 && sc.stem_stages[1].state_out != nullptr);
        ASSERT_TRUE(sc.state_in_pos == st_in_pos && sc.state_out_pos != nullptr);
        ASSERT_EQ(sc.layers.size(), 2u);
        ASSERT_EQ(sc.S, static_cast<uint32_t>(n_pos));
        ASSERT_EQ(sc.hidden_size, static_cast<uint32_t>(H));
        ASSERT_EQ(sc.chunk_size, static_cast<uint32_t>(C_blk));
        ASSERT_EQ(sc.max_past, static_cast<uint32_t>(P_blk));
        ASSERT_EQ(sc.out_dim, static_cast<uint32_t>(out_dim));
        ASSERT_TRUE(sc.layers[0].state_out_k != nullptr && sc.layers[0].state_out_v != nullptr &&
                    sc.layers[0].state_out_conv != nullptr);
        ASSERT_TRUE(sc.layers[0].q_clamp.has_in && sc.layers[0].q_clamp.has_out);
        ggml_free(ctx);
    }

    // 4. Pure-DAG Split-2D-Pos + D=72 Split-2D-RoPE + AvgPool2D-Proj ViT graph matcher (BF16 & Q8_0)
    for (ggml_type wtp : {GGML_TYPE_BF16, GGML_TYPE_Q8_0}) {
        ggml_init_params p{mem_sz, mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);

        const int P = 16, gw = 6, gh = 6, n_patches = gw * gh;
        const int n_head = 8, d_head = 72, H = n_head * d_head, FFN = 1152, out_dim = 512;
        const float eps = 1e-6f;
        auto* raw = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, gw * P, gh * P, 3);
        auto* pw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, P, P, 3, H);
        auto* pos_emb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 16, 2);
        auto* pos_x = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_patches);
        auto* pos_y = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_patches);

        auto* inp = ggml_conv_2d(ctx, pw, ggml_scale_bias(ctx, raw, 2.0f, -1.0f), P, P, 0, 0, 1, 1);
        inp = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_3d(ctx, inp, n_patches, H, 1)));
        const size_t nb1 = ggml_row_size(pos_emb->type, H);
        auto* tbl_x = ggml_view_2d(ctx, pos_emb, H, 16, nb1, 0);
        auto* tbl_y = ggml_view_2d(ctx, pos_emb, H, 16, nb1, 16 * nb1);
        auto* cur = ggml_add(ctx, ggml_add(ctx, inp, ggml_get_rows(ctx, tbl_x, pos_x)), ggml_get_rows(ctx, tbl_y, pos_y));

        for (int il = 0; il < 2; ++il) {
            auto* ln1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* qw = ggml_new_tensor_2d(ctx, wtp, H, H);
            auto* kw = ggml_new_tensor_2d(ctx, wtp, H, H);
            auto* vw = ggml_new_tensor_2d(ctx, wtp, H, H);
            auto* ow = ggml_new_tensor_2d(ctx, wtp, H, H);
            auto* qnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_head);
            auto* knw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_head);
            auto* apn = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* x = ggml_mul(ctx, ggml_rms_norm(ctx, cur, eps), ln1);
            auto* Q = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, qw, x), d_head, n_head, n_patches), eps), qnw);
            auto* K = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, kw, x), d_head, n_head, n_patches), eps), knw);
            auto* V = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, vw, x), d_head, n_head, n_patches), eps);
            Q = ggml_rope_set_offset(ggml_rope_ext(ctx, ggml_rope_ext(ctx, Q, pos_x, nullptr, d_head / 2, GGML_ROPE_TYPE_NEOX, 0, 100.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f), pos_y, nullptr, d_head / 2, GGML_ROPE_TYPE_NEOX, 0, 100.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f), d_head / 2);
            K = ggml_rope_set_offset(ggml_rope_ext(ctx, ggml_rope_ext(ctx, K, pos_x, nullptr, d_head / 2, GGML_ROPE_TYPE_NEOX, 0, 100.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f), pos_y, nullptr, d_head / 2, GGML_ROPE_TYPE_NEOX, 0, 100.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f), d_head / 2);
            auto* ao = ggml_reshape_2d(ctx, ggml_flash_attn_ext(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3), ggml_permute(ctx, K, 0, 2, 1, 3), ggml_permute(ctx, V, 0, 2, 1, 3), nullptr, 1.0f, 0.0f, 0.0f), H, n_patches);
            cur = ggml_add(ctx, cur, ggml_mul(ctx, ggml_rms_norm(ctx, ggml_mul_mat(ctx, ow, ao), eps), apn));

            auto* ln2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* gw_t = ggml_new_tensor_2d(ctx, wtp, H, FFN);
            auto* uw_t = ggml_new_tensor_2d(ctx, wtp, H, FFN);
            auto* dw_t = ggml_new_tensor_2d(ctx, wtp, FFN, H);
            auto* fpn = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* fx = ggml_mul(ctx, ggml_rms_norm(ctx, cur, eps), ln2);
            auto* fm = ggml_mul(ctx, ggml_gelu(ctx, ggml_mul_mat(ctx, gw_t, fx)), ggml_mul_mat(ctx, uw_t, fx));
            cur = ggml_add(ctx, cur, ggml_mul(ctx, ggml_rms_norm(ctx, ggml_mul_mat(ctx, dw_t, fm), eps), fpn));
        }

        // Pool2D (k=3) + scale(sqrt(H)) + (x - std_bias) * std_scale + weightless RMSNorm + mm_proj
        auto* sb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* ss = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* mpw = ggml_new_tensor_2d(ctx, wtp, H, out_dim);
        cur = ggml_cont_4d(ctx, ggml_transpose(ctx, cur), gw, gh, H, 1);
        cur = ggml_pool_2d(ctx, cur, GGML_OP_POOL_AVG, 3, 3, 3, 3, 0, 0);
        cur = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, (gw / 3) * (gh / 3), H, 1)));
        cur = ggml_scale(ctx, cur, std::sqrt(static_cast<float>(H)));
        cur = ggml_mul(ctx, ggml_sub(ctx, cur, sb), ss);
        cur = ggml_mul_mat(ctx, mpw, ggml_rms_norm(ctx, cur, eps));
        ggml_build_forward_expand(gf, cur);

        MatchedVitGraph vit;
        ASSERT_TRUE(match_vision_vit_graph(gf, vit));
        ASSERT_TRUE(vit.has_patch_embed && vit.pos_embd_split_2d);
        ASSERT_NEAR(vit.patch_in_scale, 2.0f, 1e-6f);
        ASSERT_NEAR(vit.patch_in_bias, -1.0f, 1e-6f);
        ASSERT_TRUE(vit.has_pool_proj && vit.pool_kernel == 3u && vit.std_bias == sb && vit.std_scale == ss);
        ASSERT_EQ(vit.layers.size(), 2u);
        ASSERT_EQ(vit.layers[0].head_dim, 72u);
        ASSERT_TRUE(vit.layers[0].rope_split_2d);
        ASSERT_EQ(vit.projection_dim, static_cast<uint32_t>(out_dim));

        std::vector<VisionGraphSegment> segs;
        ASSERT_TRUE(plan_vision_graph_segments(gf, segs));
        ASSERT_EQ(segs.size(), 1u);
        ggml_free(ctx);
    }
}

// ============================================================================
// Audio.cpp Wave 1B Primitives: G2 + G3 + 1/2/4-Core Bit-Exact + NaN Poison
// ============================================================================

TEST_CASE(relpos_self_attn_g2_g3_multicore) {
    struct Topo { uint32_t nc; uint32_t cs; };
    const Topo topos[] = {{1, 0}, {2, 0}, {4, 0}};
    const uint32_t S = 20, n_heads = 4, head_dim = 64, H = n_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    auto q_f = rand_vec(S * H, 701, -0.5f, 0.5f);
    auto k_f = rand_vec(S * H, 702, -0.5f, 0.5f);
    auto v_f = rand_vec(S * H, 703, -0.5f, 0.5f);
    auto p_f = rand_vec((2u * S - 1u) * H, 704, -0.4f, 0.4f);
    auto u_f = rand_vec(H, 705, -0.3f, 0.3f);
    auto vb_f = rand_vec(H, 706, -0.3f, 0.3f);

    auto q_bf = to_bf16(q_f), k_bf = to_bf16(k_f), v_bf = to_bf16(v_f), p_bf = to_bf16(p_f);
    auto ref = cpu_ref_relpos_self_attn(
        from_bf16(q_bf).data(), from_bf16(k_bf).data(), from_bf16(v_bf).data(),
        from_bf16(p_bf).data(), u_f.data(), vb_f.data(), nullptr, S, n_heads, head_dim, scale);

    const auto sp = plan_relpos_self_attn_scratch(S, n_heads, head_dim);
    std::vector<uint16_t> baseline_bf;
    for (const auto& tp : topos) {
        const uint64_t off_q = 0;
        const uint64_t off_k = align_up(S * H * 2ULL, 4096ULL);
        const uint64_t off_v = off_k + align_up(S * H * 2ULL, 4096ULL);
        const uint64_t off_p = off_v + align_up(S * H * 2ULL, 4096ULL);
        const uint64_t off_khm = off_p + align_up((2u * S - 1u) * H * 2ULL, 4096ULL);
        const uint64_t off_vhm = off_khm + align_up(sp.kv_bytes, 4096ULL);
        const uint64_t off_phm = off_vhm + align_up(sp.kv_bytes, 4096ULL);
        const uint64_t off_out = off_phm + align_up(sp.p_bytes, 4096ULL);
        const uint64_t act_tot = off_out + align_up(S * H * 2ULL, 4096ULL);
        const uint64_t off_u = 0, off_vb = align_up(H * 4ULL, 256ULL);
        const uint64_t w_tot = off_vb + align_up(H * 4ULL, 256ULL);
        const uint64_t dyn_tot = align_up(std::max<uint64_t>(sp.s_pad, sp.b_kv) * 4ULL, 4096ULL);

        MultiCoreCmdBuffer cmd(tp.nc, tp.cs);
        cmd.emit_all_cores_barrier(0x18u);
        RelPosSelfAttnConfig cfg;
        cfg.S = S; cfg.n_heads = n_heads; cfg.head_dim = head_dim; cfg.attn_scale = scale;
        cfg.has_pos_bias = true; cfg.has_key_mask = false;
        cfg.tag_act = 4; cfg.tag_p_rel = 4; cfg.tag_weights = 9; cfg.tag_dynamic = 10;
        cfg.offset_q = off_q; cfg.offset_k = off_k; cfg.offset_v = off_v; cfg.offset_p_rel = off_p;
        cfg.offset_k_hm = off_khm; cfg.offset_v_hm = off_vhm; cfg.offset_p_hm = off_phm;
        cfg.offset_out = off_out; cfg.offset_pos_bias_u = off_u; cfg.offset_pos_bias_v = off_vb;
        cfg.offset_key_mask = 0; cfg.emit_end_barrier = true; cfg.barrier_msg_id = 0x19u;
        emit_relpos_self_attn_4core(cmd, cfg);
        cmd.finalize();

        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);
        IsaEmulator emu;
        emu.alloc_region(4, act_tot, true, true);
        emu.alloc_region(9, w_tot, false, true);
        emu.alloc_region(10, dyn_tot, false, true);
        emu.write_region(4, off_q, q_bf.data(), q_bf.size() * 2u);
        emu.write_region(4, off_k, k_bf.data(), k_bf.size() * 2u);
        emu.write_region(4, off_v, v_bf.data(), v_bf.size() * 2u);
        emu.write_region(4, off_p, p_bf.data(), p_bf.size() * 2u);
        emu.write_region(9, off_u, u_f.data(), u_f.size() * 4u);
        emu.write_region(9, off_vb, vb_f.data(), vb_f.size() * 4u);
        std::vector<float> tail_m(sp.b_kv, 0.0f);
        const uint32_t valid_tail = S % sp.b_kv;
        if (valid_tail > 0u) {
            for (uint32_t j = valid_tail; j < sp.b_kv; ++j) tail_m[j] = -1e9f;
        }
        emu.write_region(10, 0, tail_m.data(), tail_m.size() * 4u);

        ASSERT_TRUE(emu.execute(cmd, true).ok);
        std::vector<uint16_t> got_bf(S * H);
        emu.read_region(4, off_out, got_bf.data(), got_bf.size() * 2u);
        ASSERT_TRUE(cosine_sim(from_bf16(got_bf), ref) >= 0.999);
        if (baseline_bf.empty()) baseline_bf = got_bf;
        else ASSERT_TRUE(got_bf == baseline_bf);
    }
}

TEST_CASE(row_scale_mask_and_batched_transpose_g2_g3_multicore) {
    struct Topo { uint32_t nc; uint32_t cs; };
    const Topo topos[] = {{1, 0}, {2, 0}, {4, 0}};
    const uint32_t rows = 19, cols = 64;
    auto in_f = rand_vec(rows * cols, 711);
    auto mask_f = rand_vec(rows, 712, 0.0f, 1.0f);
    auto in_bf = to_bf16(in_f);
    std::vector<float> ref_m(rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            ref_m[r * cols + c] = bf16_to_f32(in_bf[r * cols + c]) * mask_f[r];
        }
    }
    const uint32_t B = 6, R = 5, C = 13;
    auto bt_in = to_bf16(rand_vec(B * R * C, 713));
    std::vector<uint16_t> ref_bt(B * C * R);
    for (uint32_t b = 0; b < B; ++b)
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t c = 0; c < C; ++c)
                ref_bt[(b * C + c) * R + r] = bt_in[(b * R + r) * C + c];

    std::vector<uint16_t> base_m, base_bt;
    for (const auto& tp : topos) {
        const uint64_t off_m = 0;
        const uint64_t off_bt_in = align_up(rows * cols * 2ULL, 4096ULL);
        const uint64_t off_bt_out = off_bt_in + align_up(B * R * C * 2ULL, 4096ULL);
        const uint64_t act_tot = off_bt_out + align_up(B * C * R * 2ULL, 4096ULL);

        MultiCoreCmdBuffer cmd(tp.nc, tp.cs);
        cmd.emit_all_cores_barrier(0x18u);
        RowScaleMaskConfig rc;
        rc.rows = rows; rc.cols = cols; rc.tag_in = 4; rc.tag_out = 4; rc.tag_mask = 10;
        rc.offset_in = off_m; rc.offset_out = off_m; rc.offset_mask = 0;
        rc.emit_end_barrier = true; rc.barrier_msg_id = 0x19u;
        emit_row_scale_mask_4core(cmd, rc);

        BatchedTranspose2dBf16Config bc;
        bc.batch = B; bc.rows = R; bc.cols = C; bc.tag_in = 4; bc.tag_out = 4;
        bc.offset_in = off_bt_in; bc.offset_out = off_bt_out;
        bc.emit_end_barrier = true; bc.barrier_msg_id = 0x1Au;
        emit_batched_transpose_2d_4core(cmd, bc);
        cmd.finalize();

        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);
        IsaEmulator emu;
        emu.alloc_region(4, act_tot, true, true);
        emu.alloc_region(10, 4096u, false, true);
        emu.write_region(4, off_m, in_bf.data(), in_bf.size() * 2u);
        emu.write_region(4, off_bt_in, bt_in.data(), bt_in.size() * 2u);
        emu.write_region(10, 0, mask_f.data(), mask_f.size() * 4u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);

        std::vector<uint16_t> got_m(rows * cols), got_bt(B * C * R);
        emu.read_region(4, off_m, got_m.data(), got_m.size() * 2u);
        emu.read_region(4, off_bt_out, got_bt.data(), got_bt.size() * 2u);
        ASSERT_TRUE(cosine_sim(from_bf16(got_m), ref_m) >= 0.9999);
        ASSERT_TRUE(got_bt == ref_bt);
        if (base_m.empty()) { base_m = got_m; base_bt = got_bt; }
        else { ASSERT_TRUE(got_m == base_m); ASSERT_TRUE(got_bt == base_bt); }
    }
}

TEST_CASE(channel_affine_wavenet_attnres_g2_g3_multicore) {
    struct Topo { uint32_t nc; uint32_t cs; };
    const Topo topos[] = {{1, 0}, {2, 0}, {4, 0}};
    const uint32_t M = 10, N = 64;
    auto x_bf = to_bf16(rand_vec(M * N, 721));
    auto sc_f = rand_vec(N, 722, 0.5f, 1.5f);
    auto bi_f = rand_vec(N, 723, -0.5f, 0.5f);
    std::vector<float> ref_ca(M * N);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t n = 0; n < N; ++n)
            ref_ca[m * N + n] = bf16_to_f32(x_bf[m * N + n]) * sc_f[n] + bi_f[n];

    auto wn_bf = to_bf16(rand_vec(M * 2u * N, 724));
    auto wn_g = rand_vec(2u * N, 725, -0.5f, 0.5f);
    std::vector<float> ref_wn(M * N);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t c = 0; c < N; ++c) {
            const float a = bf16_to_f32(wn_bf[m * 2u * N + c]) + wn_g[c];
            const float b = bf16_to_f32(wn_bf[m * 2u * N + N + c]) + wn_g[N + c];
            ref_wn[m * N + c] = std::tanh(a) * (1.0f / (1.0f + std::exp(-b)));
        }
    }

    const uint32_t AM = 3, AH = 64, NS = 5, NQ = 11, QI = 4;
    const uint64_t sc_stride = align_up(AM * NQ * 2ULL, 256ULL);
    const uint64_t src_stride = align_up(AM * AH * 2ULL, 256ULL);
    std::vector<std::vector<uint16_t>> ar_scores(NS), ar_sources(NS);
    for (uint32_t s = 0; s < NS; ++s) {
        ar_scores[s] = to_bf16(rand_vec(AM * NQ, 730 + s, -1.5f, 1.5f));
        ar_sources[s] = to_bf16(rand_vec(AM * AH, 740 + s, -1.0f, 1.0f));
    }
    std::vector<float> ref_ar(AM * AH, 0.0f);
    for (uint32_t m = 0; m < AM; ++m) {
        float mx = -1e30f;
        std::vector<float> w(NS);
        for (uint32_t s = 0; s < NS; ++s) { w[s] = bf16_to_f32(ar_scores[s][m * NQ + QI]); mx = std::max(mx, w[s]); }
        float sum = 0.0f;
        for (uint32_t s = 0; s < NS; ++s) { w[s] = std::exp(w[s] - mx); sum += w[s]; }
        for (uint32_t s = 0; s < NS; ++s) w[s] /= sum;
        for (uint32_t h = 0; h < AH; ++h)
            for (uint32_t s = 0; s < NS; ++s)
                ref_ar[m * AH + h] += w[s] * bf16_to_f32(ar_sources[s][m * AH + h]);
    }

    std::vector<uint16_t> b_ca, b_wn, b_ar;
    for (const auto& tp : topos) {
        const uint64_t off_ca = 0;
        const uint64_t off_wn_in = align_up(M * N * 2ULL, 4096ULL);
        const uint64_t off_wn_out = off_wn_in + align_up(M * 2u * N * 2ULL, 4096ULL);
        const uint64_t off_ar_sc = off_wn_out + align_up(M * N * 2ULL, 4096ULL);
        const uint64_t off_ar_src = off_ar_sc + align_up(NS * sc_stride, 4096ULL);
        const uint64_t off_ar_out = off_ar_src + align_up(NS * src_stride, 4096ULL);
        const uint64_t act_tot = off_ar_out + align_up(AM * AH * 2ULL, 4096ULL);
        const uint64_t off_sc = 0, off_bi = align_up(N * 4ULL, 256ULL), off_wng = off_bi + align_up(N * 4ULL, 256ULL);
        const uint64_t p_tot = off_wng + align_up(2u * N * 4ULL, 256ULL);

        MultiCoreCmdBuffer cmd(tp.nc, tp.cs);
        cmd.emit_all_cores_barrier(0x18u);
        ChannelAffineConfig ca;
        ca.M = M; ca.N = N; ca.has_scale = true; ca.has_bias = true;
        ca.tag_in = 4; ca.tag_out = 4; ca.tag_params = 10;
        ca.offset_in = off_ca; ca.offset_out = off_ca; ca.offset_scale = off_sc; ca.offset_bias = off_bi;
        ca.emit_end_barrier = true; ca.barrier_msg_id = 0x19u;
        emit_channel_affine_4core(cmd, ca);

        WaveNetGatedActConfig wn;
        wn.M = M; wn.C = N; wn.has_cond_bias = true;
        wn.tag_in = 4; wn.tag_out = 4; wn.tag_cond = 10;
        wn.offset_in = off_wn_in; wn.offset_out = off_wn_out; wn.offset_cond = off_wng;
        wn.emit_end_barrier = true; wn.barrier_msg_id = 0x1Au;
        emit_wavenet_gated_act_4core(cmd, wn);

        AttnResMixConfig ar;
        ar.M = AM; ar.H = AH; ar.n_sources = NS; ar.n_queries = NQ; ar.query_idx = QI;
        ar.tag_act = 4; ar.offset_scores_base = off_ar_sc; ar.scores_src_stride = sc_stride;
        ar.offset_sources_base = off_ar_src; ar.sources_src_stride = src_stride; ar.offset_out = off_ar_out;
        ar.emit_end_barrier = true; ar.barrier_msg_id = 0x1Bu;
        emit_attnres_mix_4core(cmd, ar);
        cmd.finalize();

        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);
        IsaEmulator emu;
        emu.alloc_region(4, act_tot, true, true);
        emu.alloc_region(10, p_tot, false, true);
        emu.write_region(4, off_ca, x_bf.data(), x_bf.size() * 2u);
        emu.write_region(4, off_wn_in, wn_bf.data(), wn_bf.size() * 2u);
        for (uint32_t s = 0; s < NS; ++s) {
            emu.write_region(4, off_ar_sc + s * sc_stride, ar_scores[s].data(), ar_scores[s].size() * 2u);
            emu.write_region(4, off_ar_src + s * src_stride, ar_sources[s].data(), ar_sources[s].size() * 2u);
        }
        emu.write_region(10, off_sc, sc_f.data(), sc_f.size() * 4u);
        emu.write_region(10, off_bi, bi_f.data(), bi_f.size() * 4u);
        emu.write_region(10, off_wng, wn_g.data(), wn_g.size() * 4u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);

        std::vector<uint16_t> g_ca(M * N), g_wn(M * N), g_ar(AM * AH);
        emu.read_region(4, off_ca, g_ca.data(), g_ca.size() * 2u);
        emu.read_region(4, off_wn_out, g_wn.data(), g_wn.size() * 2u);
        emu.read_region(4, off_ar_out, g_ar.data(), g_ar.size() * 2u);
        ASSERT_TRUE(cosine_sim(from_bf16(g_ca), ref_ca) >= 0.9999);
        ASSERT_TRUE(cosine_sim(from_bf16(g_wn), ref_wn) >= 0.999);
        ASSERT_TRUE(cosine_sim(from_bf16(g_ar), ref_ar) >= 0.999);
        if (b_ca.empty()) { b_ca = g_ca; b_wn = g_wn; b_ar = g_ar; }
        else { ASSERT_TRUE(g_ca == b_ca); ASSERT_TRUE(g_wn == b_wn); ASSERT_TRUE(g_ar == b_ar); }
    }
}

TEST_CASE(lstm_seq_bf16_g2_g3_multicore) {
    struct Topo { uint32_t nc; uint32_t cs; };
    const Topo topos[] = {{1, 0}, {2, 0}, {4, 0}};
    const uint32_t T = 7, H = 64;
    auto px_bf = to_bf16(rand_vec(T * 4u * H, 751, -0.5f, 0.5f));
    auto whh_bf = to_bf16(rand_vec(4u * H * H, 752, -0.15f, 0.15f));
    auto h0_bf = to_bf16(rand_vec(H, 753, -0.3f, 0.3f));
    auto c0_bf = to_bf16(rand_vec(H, 754, -0.3f, 0.3f));
    std::vector<float> mask = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f};

    for (bool reverse : {false, true}) {
        // CPU reference
        std::vector<float> h = from_bf16(h0_bf), c = from_bf16(c0_bf);
        auto px_f = from_bf16(px_bf), whh_f = from_bf16(whh_bf);
        std::vector<float> ref_seq(T * H, 0.0f);
        auto sig = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
        for (uint32_t step = 0; step < T; ++step) {
            const uint32_t t = reverse ? (T - 1u - step) : step;
            std::vector<float> nh(H), nc(H);
            for (uint32_t j = 0; j < H; ++j) {
                float g[4] = {0, 0, 0, 0};
                for (uint32_t k = 0; k < 4u; ++k) {
                    float acc = px_f[t * 4u * H + k * H + j];
                    for (uint32_t i = 0; i < H; ++i) acc += h[i] * whh_f[(k * H + j) * H + i];
                    g[k] = acc;
                }
                const float ig = sig(g[0]), fg = sig(g[1]), cg = std::tanh(g[2]), og = sig(g[3]);
                float cv = fg * c[j] + ig * cg;
                float hv = og * std::tanh(cv);
                const float m = mask[t];
                nh[j] = m * hv + (1.0f - m) * h[j];
                nc[j] = m * cv + (1.0f - m) * c[j];
            }
            h = nh; c = nc;
            for (uint32_t j = 0; j < H; ++j) ref_seq[t * H + j] = h[j];
        }

        std::vector<uint16_t> base_seq, base_h, base_c;
        for (const auto& tp : topos) {
            const uint64_t off_px = 0;
            const uint64_t off_h = align_up(T * 4u * H * 2ULL, 4096ULL);
            const uint64_t off_c = off_h + 4096ULL;
            const uint64_t off_out = off_c + 4096ULL;
            const uint64_t act_tot = off_out + align_up(T * H * 2ULL, 4096ULL);
            const uint64_t w_tot = align_up(4u * H * H * 2ULL, 4096ULL);

            MultiCoreCmdBuffer cmd(tp.nc, tp.cs);
            cmd.emit_all_cores_barrier(0x18u);
            LstmSeqBf16Config lc;
            lc.T = T; lc.H = H; lc.reverse = reverse;
            lc.has_valid_mask = true; lc.preserve_inactive_state = true;
            lc.tag_act = 4; lc.tag_weight = 9; lc.tag_mask = 10;
            lc.offset_proj_x = off_px; lc.offset_w_hh = 0;
            lc.offset_h_state = off_h; lc.offset_c_state = off_c;
            lc.offset_out_seq = off_out; lc.offset_valid_mask = 0;
            lc.emit_end_barrier = true; lc.barrier_msg_id = 0x19u;
            emit_lstm_seq_bf16_4core(cmd, lc);
            cmd.finalize();

            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);
            IsaEmulator emu;
            emu.alloc_region(4, act_tot, true, true);
            emu.alloc_region(9, w_tot, false, true);
            emu.alloc_region(10, 4096u, false, true);
            emu.write_region(4, off_px, px_bf.data(), px_bf.size() * 2u);
            emu.write_region(4, off_h, h0_bf.data(), h0_bf.size() * 2u);
            emu.write_region(4, off_c, c0_bf.data(), c0_bf.size() * 2u);
            emu.write_region(9, 0, whh_bf.data(), whh_bf.size() * 2u);
            emu.write_region(10, 0, mask.data(), mask.size() * 4u);
            ASSERT_TRUE(emu.execute(cmd, true).ok);

            std::vector<uint16_t> g_seq(T * H), g_h(H), g_c(H);
            emu.read_region(4, off_out, g_seq.data(), g_seq.size() * 2u);
            emu.read_region(4, off_h, g_h.data(), g_h.size() * 2u);
            emu.read_region(4, off_c, g_c.data(), g_c.size() * 2u);
            ASSERT_TRUE(cosine_sim(from_bf16(g_seq), ref_seq) >= 0.999);
            ASSERT_TRUE(cosine_sim(from_bf16(g_h), h) >= 0.999);
            ASSERT_TRUE(cosine_sim(from_bf16(g_c), c) >= 0.999);
            if (base_seq.empty()) { base_seq = g_seq; base_h = g_h; base_c = g_c; }
            else { ASSERT_TRUE(g_seq == base_seq); ASSERT_TRUE(g_h == base_h); ASSERT_TRUE(g_c == base_c); }
        }
    }
}

TEST_CASE(instance_norm_1d_and_leaky_relu_g2_g3_multicore) {
    struct Topo { uint32_t nc; uint32_t cs; };
    const Topo topos[] = {{1, 0}, {2, 0}, {4, 0}};
    const uint32_t C = 24, T = 48;
    const float eps = 1e-5f, slope = 0.1f;
    auto x_bf = to_bf16(rand_vec(C * T, 761, -2.0f, 2.0f));
    auto gamma = rand_vec(C, 762, 0.5f, 1.5f);
    auto beta = rand_vec(C, 763, -0.5f, 0.5f);

    std::vector<float> ref_in(C * T), ref_lr(C * T);
    for (uint32_t c = 0; c < C; ++c) {
        double mean = 0.0;
        for (uint32_t t = 0; t < T; ++t) mean += bf16_to_f32(x_bf[c * T + t]);
        mean /= T;
        double var = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            const double d = bf16_to_f32(x_bf[c * T + t]) - mean;
            var += d * d;
        }
        var /= T;
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var) + eps);
        for (uint32_t t = 0; t < T; ++t) {
            const float xv = bf16_to_f32(x_bf[c * T + t]);
            ref_in[c * T + t] = (xv - static_cast<float>(mean)) * inv_std * gamma[c] + beta[c];
            ref_lr[c * T + t] = (xv >= 0.0f) ? xv : (xv * slope);
        }
    }

    std::vector<uint16_t> b_in, b_lr;
    for (const auto& tp : topos) {
        const uint64_t off_in = 0;
        const uint64_t off_in_out = align_up(C * T * 2ULL, 4096ULL);
        const uint64_t off_lr_out = off_in_out + align_up(C * T * 2ULL, 4096ULL);
        const uint64_t act_tot = off_lr_out + align_up(C * T * 2ULL, 4096ULL);
        const uint64_t off_g = 0, off_b = align_up(C * 4ULL, 256ULL);
        const uint64_t p_tot = off_b + align_up(C * 4ULL, 256ULL);

        MultiCoreCmdBuffer cmd(tp.nc, tp.cs);
        cmd.emit_all_cores_barrier(0x18u);
        InstanceNorm1dAffineConfig ic;
        ic.C = C; ic.T = T; ic.eps = eps; ic.has_mask = false;
        ic.tag_in = 4; ic.tag_out = 4; ic.tag_params = 10;
        ic.offset_in = off_in; ic.offset_out = off_in_out;
        ic.offset_gamma = off_g; ic.offset_beta = off_b;
        ic.emit_end_barrier = true; ic.barrier_msg_id = 0x19u;
        emit_instance_norm_1d_4core(cmd, ic);

        LeakyReluConfig lrc;
        lrc.M = C; lrc.N = T; lrc.negative_slope = slope;
        lrc.tag_in = 4; lrc.tag_out = 4;
        lrc.offset_in = off_in; lrc.offset_out = off_lr_out;
        lrc.emit_end_barrier = true; lrc.barrier_msg_id = 0x1Au;
        emit_leaky_relu_4core(cmd, lrc);
        cmd.finalize();

        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);
        IsaEmulator emu;
        emu.alloc_region(4, act_tot, true, true);
        emu.alloc_region(10, p_tot, false, true);
        emu.write_region(4, off_in, x_bf.data(), x_bf.size() * 2u);
        emu.write_region(10, off_g, gamma.data(), gamma.size() * 4u);
        emu.write_region(10, off_b, beta.data(), beta.size() * 4u);
        ASSERT_TRUE(emu.execute(cmd, true).ok);

        std::vector<uint16_t> g_in(C * T), g_lr(C * T);
        emu.read_region(4, off_in_out, g_in.data(), g_in.size() * 2u);
        emu.read_region(4, off_lr_out, g_lr.data(), g_lr.size() * 2u);
        ASSERT_TRUE(cosine_sim(from_bf16(g_in), ref_in) >= 0.999);
        ASSERT_TRUE(cosine_sim(from_bf16(g_lr), ref_lr) >= 0.9999);
        if (b_in.empty()) { b_in = g_in; b_lr = g_lr; }
        else { ASSERT_TRUE(g_in == b_in); ASSERT_TRUE(g_lr == b_lr); }
    }
}

int main() {
    return test_fw::run_all("test_jit_audio_encdec");
}
