#include "cv84x6/cpu_ref.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_diffusion_2d.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/types.hpp"

#include "isa_emulator.hpp"
#include "isa_verifier.hpp"
#include "test_framework.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

std::vector<float> make_rand_f32(DetRng& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.uniform_f32(lo, hi);
    return v;
}

std::vector<uint16_t> f32_to_bf16_v(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i]);
    return out;
}

std::vector<float> bf16_to_f32_v(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
    return out;
}

void assert_acc(const std::vector<float>& ref, const std::vector<float>& got,
                double min_cos, const char* label) {
    ASSERT_EQ(ref.size(), got.size());
    AccuracyStats st = compute_accuracy(ref, got);
    if (st.nan_count != 0 || st.inf_count != 0 || st.cosine < min_cos) {
        std::printf("  [ACC-FAIL] %s: cos=%.6f max_abs=%.6f mean_abs=%.6f nan=%u inf=%u\n",
                    label, st.cosine, st.max_abs_err, st.mean_abs_err, st.nan_count, st.inf_count);
    }
    ASSERT_EQ(st.nan_count, 0u);
    ASSERT_EQ(st.inf_count, 0u);
    ASSERT_TRUE(st.cosine >= min_cos);
}

void verify_and_run(MultiCoreCmdBuffer& cmd, IsaEmulator& emu, const char* label) {
    cmd.finalize();
    auto vrep = verify_cmd_buffer(cmd);
    if (!vrep.ok) {
        std::printf("  [G2-FAIL] %s: %s\n", label, vrep.summary().c_str());
    }
    ASSERT_TRUE(vrep.ok);

    // Hardware MsgSync alternation invariant: consecutive barriers on any core MUST NOT reuse
    // the exact same msg_id (prevents 2-core counter race / mbox timeout on real CV84X6 silicon).
    if (cmd.num_cores() > 1u) {
        const auto& g = cmd.core(0).gdma_bytes();
        size_t off = 0;
        int32_t prev_send_msg_id = -1;
        while (off + 16u <= g.size()) {
            const uint8_t cmd_short = (g[off] >> 3) & 1u;
            const uint8_t cmd_type = g[off + 4] & 0x1Fu;
            const uint8_t sp_func = (g[off + 4] >> 5) & 0x7u;
            const size_t sz = (cmd_type == 6u) ? DmaSysDesc::kSize : (cmd_short ? 16u : DmaTensorDesc::kSize);
            if (cmd_type == 6u && sp_func == static_cast<uint8_t>(DmaSysSpFunc::SendMsg)) {
                const int32_t mid = static_cast<int32_t>(g[off + 12]) |
                                    (static_cast<int32_t>(g[off + 13] & 1u) << 8);
                if (prev_send_msg_id == mid) {
                    std::printf("  [BARRIER-RACE-FAIL] %s: consecutive MsgSync reused msg_id=%d\n", label, mid);
                }
                ASSERT_TRUE(prev_send_msg_id != mid);
                prev_send_msg_id = mid;
            }
            if (sz == 0 || off + sz > g.size()) break;
            off += sz;
        }
    }

    auto eres = emu.execute(cmd, /*poison_lmem=*/true);
    if (!eres.ok) {
        std::printf("  [G3-FAIL] %s: %s\n", label, eres.error.c_str());
    }
    ASSERT_TRUE(eres.ok);
}

} // namespace

// ============================================================================
// P2-A: AdaLN-Zero (LayerNorm & RMSNorm, broadcast & per-token, 1/2/4-core)
// ============================================================================

TEST_CASE(p2a_adaln_zero_layernorm_and_rmsnorm_multicore) {
    DetRng rng(20261221ULL);
    const std::pair<uint32_t, uint32_t> topos[] = {{1, 0}, {2, 0}, {2, 2}, {4, 0}};

    for (auto [nc, cs] : topos) {
        // Case 1: Flux/SD3.5 LayerNorm + broadcast [1, H] scale & shift
        {
            const uint32_t M = 19, H = 128;
            auto x = make_rand_f32(rng, M * H, -2.0f, 2.0f);
            auto sc = make_rand_f32(rng, H, -0.5f, 0.5f);
            auto sh = make_rand_f32(rng, H, -0.5f, 0.5f);
            auto x_bf = f32_to_bf16_v(x);

            AdaLnZeroConfig cfg;
            cfg.M = M; cfg.hidden = H; cfg.eps = 1e-6f;
            cfg.norm_kind = DiffusionNormKind::LayerNorm;
            cfg.has_weight = false; cfg.has_bias = false;
            cfg.has_scale = true; cfg.has_shift = true;
            cfg.per_token_mod = false; cfg.mod_is_fp32 = true;
            cfg.tag_input = 4; cfg.tag_output = 4; cfg.tag_mod = 10;
            cfg.offset_input = 0;
            cfg.offset_output = align_up(M * H * 2u, 256u);
            cfg.offset_scale = 0;
            cfg.offset_shift = align_up(H * 4u, 256u);

            MultiCoreCmdBuffer cmd(nc, cs);
            emit_adaln_zero_4core(cmd, cfg);

            IsaEmulator emu;
            emu.alloc_region(4, cfg.offset_output + M * H * 2u + 256u, true, true);
            emu.alloc_region(10, cfg.offset_shift + H * 4u + 256u, false, true);
            emu.write_region(4, cfg.offset_input, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(10, cfg.offset_scale, sc.data(), sc.size() * 4u);
            emu.write_region(10, cfg.offset_shift, sh.data(), sh.size() * 4u);
            verify_and_run(cmd, emu, "adaln_ln_bcast");

            std::vector<uint16_t> got_bf(M * H);
            emu.read_region(4, cfg.offset_output, got_bf.data(), got_bf.size() * 2u);
            auto ref = cpu_ref_adaln_zero(bf16_to_f32_v(x_bf), nullptr, nullptr,
                                          sc.data(), sh.data(), M, H,
                                          DiffusionNormKind::LayerNorm, cfg.eps, false);
            assert_acc(ref, bf16_to_f32_v(got_bf), 0.9995, "adaln_ln_bcast");
        }

        // Case 2: Z-Image RMSNorm + affine weight + scale-only per-token BF16 modulation
        {
            const uint32_t M = 17, H = 96;
            auto x = make_rand_f32(rng, M * H, -1.5f, 1.5f);
            auto w = make_rand_f32(rng, H, 0.5f, 1.5f);
            auto sc = make_rand_f32(rng, M * H, -0.3f, 0.3f);
            auto x_bf = f32_to_bf16_v(x);
            auto sc_bf = f32_to_bf16_v(sc);

            AdaLnZeroConfig cfg;
            cfg.M = M; cfg.hidden = H; cfg.eps = 1e-5f;
            cfg.norm_kind = DiffusionNormKind::RmsNorm;
            cfg.has_weight = true; cfg.has_bias = false;
            cfg.has_scale = true; cfg.has_shift = false;
            cfg.per_token_mod = true; cfg.mod_is_fp32 = false;
            cfg.tag_input = 4; cfg.tag_weight = 9; cfg.tag_mod = 10; cfg.tag_output = 4;
            cfg.offset_input = 0;
            cfg.offset_output = align_up(M * H * 2u, 256u);
            cfg.offset_weight = 0;
            cfg.offset_scale = 0;

            MultiCoreCmdBuffer cmd(nc, cs);
            emit_adaln_zero_4core(cmd, cfg);

            IsaEmulator emu;
            emu.alloc_region(4, cfg.offset_output + M * H * 2u + 256u, true, true);
            emu.alloc_region(9, H * 4u + 256u, false, true);
            emu.alloc_region(10, M * H * 2u + 256u, false, true);
            emu.write_region(4, cfg.offset_input, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(9, cfg.offset_weight, w.data(), w.size() * 4u);
            emu.write_region(10, cfg.offset_scale, sc_bf.data(), sc_bf.size() * 2u);
            verify_and_run(cmd, emu, "adaln_rms_pertok");

            std::vector<uint16_t> got_bf(M * H);
            emu.read_region(4, cfg.offset_output, got_bf.data(), got_bf.size() * 2u);
            auto ref = cpu_ref_adaln_zero(bf16_to_f32_v(x_bf), w.data(), nullptr,
                                          bf16_to_f32_v(sc_bf).data(), nullptr, M, H,
                                          DiffusionNormKind::RmsNorm, cfg.eps, true);
            assert_acc(ref, bf16_to_f32_v(got_bf), 0.9995, "adaln_rms_pertok");
        }
    }
}

// ============================================================================
// P2-A: Gated Residual Add (Flux linear gate & Z-Image tanh gate)
// ============================================================================

TEST_CASE(p2a_gated_residual_flux_and_tanh) {
    DetRng rng(20261222ULL);
    for (int mode = 0; mode < 2; ++mode) {
        const bool apply_tanh = (mode == 1);
        const uint32_t M = 23, H = 128;
        auto res = make_rand_f32(rng, M * H, -1.0f, 1.0f);
        auto x   = make_rand_f32(rng, M * H, -1.0f, 1.0f);
        auto g   = make_rand_f32(rng, H, -1.5f, 1.5f);
        auto res_bf = f32_to_bf16_v(res);
        auto x_bf   = f32_to_bf16_v(x);

        GatedResidualConfig cfg;
        cfg.M = M; cfg.hidden = H;
        cfg.apply_tanh = apply_tanh;
        cfg.per_token_gate = false;
        cfg.gate_is_fp32 = true;
        cfg.tag_residual = 4; cfg.tag_x = 4; cfg.tag_gate = 10; cfg.tag_output = 4;
        cfg.offset_residual = 0;
        cfg.offset_x = align_up(M * H * 2u, 256u);
        cfg.offset_output = cfg.offset_residual; // in-place residual update!
        cfg.offset_gate = 0;

        MultiCoreCmdBuffer cmd(4, 0);
        emit_gated_residual_4core(cmd, cfg);

        IsaEmulator emu;
        emu.alloc_region(4, cfg.offset_x + M * H * 2u + 256u, true, true);
        emu.alloc_region(10, H * 4u + 256u, false, true);
        emu.write_region(4, cfg.offset_residual, res_bf.data(), res_bf.size() * 2u);
        emu.write_region(4, cfg.offset_x, x_bf.data(), x_bf.size() * 2u);
        emu.write_region(10, cfg.offset_gate, g.data(), g.size() * 4u);
        verify_and_run(cmd, emu, apply_tanh ? "gated_res_tanh" : "gated_res_linear");

        std::vector<uint16_t> got_bf(M * H);
        emu.read_region(4, cfg.offset_output, got_bf.data(), got_bf.size() * 2u);
        auto ref = cpu_ref_gated_residual(bf16_to_f32_v(res_bf), bf16_to_f32_v(x_bf),
                                          g.data(), M, H, apply_tanh, false);
        assert_acc(ref, bf16_to_f32_v(got_bf), 0.9995, apply_tanh ? "gated_res_tanh" : "gated_res_linear");
    }
}

// ============================================================================
// P2-A: 2D / 3D Multi-Axis RoPE (Interleaved & NeoX Half-Split, Partial rot_dim)
// ============================================================================

TEST_CASE(p2a_multiaxis_rope_interleaved_and_neox) {
    DetRng rng(20261223ULL);
    const uint32_t S = 25, n_heads = 6, D = 64, rot_dim = 48;
    const std::vector<uint32_t> axes = {16, 16, 16}; // 3D RoPE (T, H, W)
    std::vector<float> pos_ids(S * 3u);
    for (uint32_t s = 0; s < S; ++s) {
        pos_ids[s * 3 + 0] = static_cast<float>(s / 12);
        pos_ids[s * 3 + 1] = static_cast<float>((s % 12) / 4);
        pos_ids[s * 3 + 2] = static_cast<float>(s % 4);
    }
    std::vector<float> cos_t, sin_t;
    build_multiaxis_rope_cos_sin(axes, pos_ids.data(), S, 10000.0f, cos_t, sin_t);
    ASSERT_EQ(cos_t.size(), static_cast<size_t>(S) * (rot_dim / 2u));

    // Also verify extract_sd_pe_cos_sin round-trip
    std::vector<float> pe(static_cast<size_t>(S) * (rot_dim / 2u) * 4u);
    for (size_t i = 0; i < cos_t.size(); ++i) {
        pe[i * 4 + 0] = cos_t[i];
        pe[i * 4 + 1] = -sin_t[i];
        pe[i * 4 + 2] = sin_t[i];
        pe[i * 4 + 3] = cos_t[i];
    }
    std::vector<float> ex_c, ex_s;
    extract_sd_pe_cos_sin(pe.data(), S, rot_dim / 2u, ex_c, ex_s);
    ASSERT_EQ(ex_c.size(), cos_t.size());
    for (size_t i = 0; i < cos_t.size(); ++i) {
        ASSERT_TRUE(std::abs(ex_c[i] - cos_t[i]) < 1e-6f);
        ASSERT_TRUE(std::abs(ex_s[i] - sin_t[i]) < 1e-6f);
    }

    for (bool interleaved : {true, false}) {
        auto x = make_rand_f32(rng, S * n_heads * D, -1.5f, 1.5f);
        auto x_bf = f32_to_bf16_v(x);

        MultiAxisRopeConfig cfg;
        cfg.S = S; cfg.n_heads = n_heads; cfg.head_dim = D; cfg.rot_dim = rot_dim;
        cfg.interleaved = interleaved;
        cfg.tag_act = 4; cfg.tag_rope = 10;
        cfg.offset_in = 0;
        cfg.offset_out = align_up(static_cast<uint32_t>(x_bf.size() * 2u), 256u);
        cfg.offset_cos = 0;
        cfg.offset_sin = align_up(static_cast<uint32_t>(cos_t.size() * 4u), 256u);

        MultiCoreCmdBuffer cmd(4, 0);
        emit_multiaxis_rope_4core(cmd, cfg);

        IsaEmulator emu;
        emu.alloc_region(4, cfg.offset_out + x_bf.size() * 2u + 256u, true, true);
        emu.alloc_region(10, cfg.offset_sin + sin_t.size() * 4u + 256u, false, true);
        emu.write_region(4, cfg.offset_in, x_bf.data(), x_bf.size() * 2u);
        emu.write_region(10, cfg.offset_cos, cos_t.data(), cos_t.size() * 4u);
        emu.write_region(10, cfg.offset_sin, sin_t.data(), sin_t.size() * 4u);
        verify_and_run(cmd, emu, interleaved ? "rope3d_interleaved" : "rope3d_neox");

        std::vector<uint16_t> got_bf(x_bf.size());
        emu.read_region(4, cfg.offset_out, got_bf.data(), got_bf.size() * 2u);
        auto ref = cpu_ref_multiaxis_rope(bf16_to_f32_v(x_bf), cos_t, sin_t,
                                          S, n_heads, D, rot_dim, interleaved);
        assert_acc(ref, bf16_to_f32_v(got_bf), 0.9995, interleaved ? "rope3d_interleaved" : "rope3d_neox");
    }
}

// ============================================================================
// P2-A & P2-B: Joint/Cross Bidirectional Attention (uneven 30-head DiT,
//              1-head VAE AttnBlock, UNet Cross-Attention with S_q != S_kv)
// ============================================================================

TEST_CASE(p2a_joint_attention_dit_cross_and_vae1head) {
    DetRng rng(20261224ULL);

    struct AttnCase {
        const char* name;
        uint32_t S_q, S_kv, n_heads, n_kv_heads, D;
        bool qk_norm, rope, interleaved, mask;
        uint32_t num_cores, core_start;
    };
    const AttnCase cases[] = {
        {"dit_30head_qk_rope_4c", 37, 37, 30, 30, 64, true, true, true, false, 4, 0},
        {"unet_cross_attn_8h_4c", 49, 29, 8, 8, 64, false, false, false, true, 4, 0},
        {"vae_1head_d128_4c",     41, 41, 1, 1, 128, false, false, false, false, 4, 0},
        {"dit_gqa_6h_2kv_2c",     33, 33, 6, 2, 64, true, true, false, false, 2, 2},
    };

    for (const auto& tc : cases) {
        auto q = make_rand_f32(rng, tc.S_q * tc.n_heads * tc.D, -0.8f, 0.8f);
        auto k = make_rand_f32(rng, tc.S_kv * tc.n_kv_heads * tc.D, -0.8f, 0.8f);
        auto v = make_rand_f32(rng, tc.S_kv * tc.n_kv_heads * tc.D, -0.8f, 0.8f);
        auto q_bf = f32_to_bf16_v(q);
        auto k_bf = f32_to_bf16_v(k);
        auto v_bf = f32_to_bf16_v(v);

        auto qnw = make_rand_f32(rng, tc.D, 0.7f, 1.3f);
        auto knw = make_rand_f32(rng, tc.D, 0.7f, 1.3f);

        std::vector<float> cos_t, sin_t;
        if (tc.rope) {
            std::vector<uint32_t> axes = {tc.D / 2u, tc.D / 2u};
            std::vector<float> pos(std::max(tc.S_q, tc.S_kv) * 2u);
            for (size_t s = 0; s < std::max(tc.S_q, tc.S_kv); ++s) {
                pos[s * 2 + 0] = static_cast<float>(s / 8);
                pos[s * 2 + 1] = static_cast<float>(s % 8);
            }
            build_multiaxis_rope_cos_sin(axes, pos.data(), std::max(tc.S_q, tc.S_kv), 10000.0f, cos_t, sin_t);
        }

        auto sp = plan_joint_attention_scratch(tc.S_q, tc.S_kv, tc.n_kv_heads, tc.D, tc.mask);
        std::vector<float> tmask(sp.b_kv, 0.0f);
        if (sp.s_kv_pad > tc.S_kv) {
            const uint32_t valid_in_last = tc.S_kv - (sp.s_kv_pad - sp.b_kv);
            for (uint32_t i = valid_in_last; i < sp.b_kv; ++i) tmask[i] = -1e9f;
        }
        std::vector<float> amask_pad, amask_ref;
        if (tc.mask) {
            amask_pad.assign(static_cast<size_t>(tc.S_q) * sp.s_kv_pad, 0.0f);
            amask_ref.assign(static_cast<size_t>(tc.S_q) * tc.S_kv, 0.0f);
            for (uint32_t sq = 0; sq < tc.S_q; ++sq) {
                for (uint32_t sk = 0; sk < tc.S_kv; ++sk) {
                    float mv = (sk >= tc.S_kv - 5u) ? -1e4f : 0.0f;
                    amask_pad[sq * sp.s_kv_pad + sk] = mv;
                    amask_ref[sq * tc.S_kv + sk] = mv;
                }
            }
        }

        JointAttentionConfig cfg;
        cfg.S_q = tc.S_q; cfg.S_kv = tc.S_kv;
        cfg.n_heads = tc.n_heads; cfg.n_kv_heads = tc.n_kv_heads;
        cfg.head_dim = tc.D; cfg.rot_dim = tc.D;
        cfg.has_qk_norm = tc.qk_norm;
        cfg.apply_rope = tc.rope;
        cfg.rope_interleaved = tc.interleaved;
        cfg.has_attn_mask = tc.mask;

        uint64_t off = 0;
        cfg.offset_q = off; off += align_up_sz(q_bf.size() * 2u, 256u);
        cfg.offset_k = off; off += align_up_sz(k_bf.size() * 2u, 256u);
        cfg.offset_v = off; off += align_up_sz(v_bf.size() * 2u, 256u);
        cfg.offset_k_scratch = off; off += sp.k_scratch_bytes;
        cfg.offset_v_scratch = off; off += sp.v_scratch_bytes;
        cfg.offset_out = off; off += align_up_sz(q_bf.size() * 2u, 256u);

        uint64_t woff = 0;
        cfg.offset_q_norm_w = woff; woff += align_up_sz(tc.D * 4u, 256u);
        cfg.offset_k_norm_w = woff; woff += align_up_sz(tc.D * 4u, 256u);

        uint64_t doff = 0;
        cfg.offset_q_cos = doff; doff += align_up_sz(cos_t.size() * 4u + 256u, 256u);
        cfg.offset_q_sin = doff; doff += align_up_sz(sin_t.size() * 4u + 256u, 256u);
        cfg.offset_tail_mask = doff; doff += sp.tail_mask_bytes;
        cfg.offset_attn_mask = doff; doff += sp.attn_mask_bytes + 256u;

        MultiCoreCmdBuffer cmd(tc.num_cores, tc.core_start);
        emit_joint_attention_4core(cmd, cfg);

        IsaEmulator emu;
        emu.alloc_region(4, off + 256u, true, true);
        emu.alloc_region(9, woff + 256u, false, true);
        emu.alloc_region(10, doff + 256u, false, true);
        emu.write_region(4, cfg.offset_q, q_bf.data(), q_bf.size() * 2u);
        emu.write_region(4, cfg.offset_k, k_bf.data(), k_bf.size() * 2u);
        emu.write_region(4, cfg.offset_v, v_bf.data(), v_bf.size() * 2u);
        emu.write_region(9, cfg.offset_q_norm_w, qnw.data(), qnw.size() * 4u);
        emu.write_region(9, cfg.offset_k_norm_w, knw.data(), knw.size() * 4u);
        if (!cos_t.empty()) {
            emu.write_region(10, cfg.offset_q_cos, cos_t.data(), cos_t.size() * 4u);
            emu.write_region(10, cfg.offset_q_sin, sin_t.data(), sin_t.size() * 4u);
        }
        emu.write_region(10, cfg.offset_tail_mask, tmask.data(), tmask.size() * 4u);
        if (tc.mask) {
            emu.write_region(10, cfg.offset_attn_mask, amask_pad.data(), amask_pad.size() * 4u);
        }
        verify_and_run(cmd, emu, tc.name);

        std::vector<uint16_t> got_bf(q_bf.size());
        emu.read_region(4, cfg.offset_out, got_bf.data(), got_bf.size() * 2u);
        auto ref = cpu_ref_joint_attention(bf16_to_f32_v(q_bf), bf16_to_f32_v(k_bf), bf16_to_f32_v(v_bf),
                                           tc.S_q, tc.S_kv, tc.n_heads, tc.n_kv_heads, tc.D, 0.0f,
                                           tc.qk_norm ? qnw.data() : nullptr,
                                           tc.qk_norm ? knw.data() : nullptr,
                                           cfg.qk_norm_eps,
                                           tc.rope ? cos_t.data() : nullptr,
                                           tc.rope ? sin_t.data() : nullptr,
                                           nullptr, nullptr, tc.D, tc.interleaved,
                                           tc.mask ? amask_ref.data() : nullptr);
        assert_acc(ref, bf16_to_f32_v(got_bf), 0.999, tc.name);
    }
}

// ============================================================================
// P2-B: GroupNorm 2D + Affine + Fused SiLU / GELU (1/2/4-core, odd HW)
// ============================================================================

TEST_CASE(p2b_groupnorm_2d_with_silu_and_gelu) {
    DetRng rng(20261225ULL);
    const DiffusionActKind acts[] = {DiffusionActKind::None, DiffusionActKind::Silu, DiffusionActKind::GeluTanh};

    for (auto act : acts) {
        const uint32_t N = 1, C = 32, H = 13, W = 15, G = 8;
        auto x = make_rand_f32(rng, N * C * H * W, -2.0f, 2.0f);
        auto w = make_rand_f32(rng, C, 0.5f, 1.5f);
        auto b = make_rand_f32(rng, C, -0.5f, 0.5f);
        auto x_bf = f32_to_bf16_v(x);

        GroupNorm2dConfig cfg;
        cfg.N = N; cfg.C = C; cfg.H = H; cfg.W = W;
        cfg.num_groups = G; cfg.eps = 1e-6f;
        cfg.has_affine = true; cfg.post_act = act;
        cfg.offset_input = 0;
        cfg.offset_output = align_up_sz(x_bf.size() * 2u, 256u);
        cfg.offset_weight = 0;
        cfg.offset_bias = align_up_sz(C * 4u, 256u);

        MultiCoreCmdBuffer cmd(4, 0);
        emit_groupnorm_2d_4core(cmd, cfg);

        IsaEmulator emu;
        emu.alloc_region(4, cfg.offset_output + x_bf.size() * 2u + 256u, true, true);
        emu.alloc_region(9, cfg.offset_bias + C * 4u + 256u, false, true);
        emu.write_region(4, cfg.offset_input, x_bf.data(), x_bf.size() * 2u);
        emu.write_region(9, cfg.offset_weight, w.data(), w.size() * 4u);
        emu.write_region(9, cfg.offset_bias, b.data(), b.size() * 4u);
        verify_and_run(cmd, emu, "groupnorm_2d");

        std::vector<uint16_t> got_bf(x_bf.size());
        emu.read_region(4, cfg.offset_output, got_bf.data(), got_bf.size() * 2u);
        auto ref = cpu_ref_groupnorm_2d(bf16_to_f32_v(x_bf), w.data(), b.data(),
                                        N, C, H, W, G, cfg.eps, act);
        assert_acc(ref, bf16_to_f32_v(got_bf), 0.999, "groupnorm_2d");
    }
}

// ============================================================================
// P2-B: Generic 4-Core 2D Convolution (1x1, 3x3 stride 1/2, asymmetric pad,
//       non-aligned IC=4/OC=3, tiled IM2COL, quantized Q4_0 Conv2D!)
// ============================================================================

TEST_CASE(p2b_conv2d_bf16_cases_and_asymmetric_pad) {
    DetRng rng(20261226ULL);

    struct ConvCase {
        const char* name;
        uint32_t IH, IW, IC, OC, KH, KW, sh, sw, pt, pb, pl, pr, max_pix;
        bool bias, res;
        DiffusionActKind act;
        uint32_t nc, cs;
    };
    const ConvCase cases[] = {
        {"conv1x1_s1_4c",       16, 16, 32, 48, 1, 1, 1, 1, 0, 0, 0, 0, 4096, true,  false, DiffusionActKind::None, 4, 0},
        {"conv3x3_s1_p1_res",   14, 18, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 96,   true,  true,  DiffusionActKind::None, 4, 0},
        {"conv3x3_s2_asym_pad", 16, 16, 16, 32, 3, 3, 2, 2, 0, 1, 0, 1, 64,   true,  false, DiffusionActKind::Silu, 4, 0},
        {"conv3x3_vae_ic4_oc3", 12, 14,  4,  3, 3, 3, 1, 1, 1, 1, 1, 1, 64,   true,  false, DiffusionActKind::None, 2, 2},
        {"conv3x3_2c01_unet",   16, 16,  4, 32, 3, 3, 1, 1, 1, 1, 1, 1, 64,   true,  false, DiffusionActKind::None, 2, 0},
    };

    for (const auto& tc : cases) {
        Conv2dConfig cfg;
        cfg.N = 1; cfg.IH = tc.IH; cfg.IW = tc.IW; cfg.IC = tc.IC; cfg.OC = tc.OC;
        cfg.KH = tc.KH; cfg.KW = tc.KW;
        cfg.stride_h = tc.sh; cfg.stride_w = tc.sw;
        cfg.pad_top = tc.pt; cfg.pad_bottom = tc.pb;
        cfg.pad_left = tc.pl; cfg.pad_right = tc.pr;
        cfg.max_tile_pixels = tc.max_pix;
        cfg.input_is_nchw = true; cfg.output_is_nchw = true;
        cfg.has_bias = tc.bias; cfg.fuse_residual = tc.res; cfg.post_act = tc.act;

        auto sp = plan_conv2d_scratch(cfg);
        auto x = make_rand_f32(rng, tc.IC * tc.IH * tc.IW, -1.0f, 1.0f);
        auto w = make_rand_f32(rng, tc.OC * tc.IC * tc.KH * tc.KW, -0.5f, 0.5f);
        auto b = make_rand_f32(rng, tc.OC, -0.2f, 0.2f);
        auto r = make_rand_f32(rng, tc.OC * sp.OH * sp.OW, -1.0f, 1.0f);
        auto x_bf = f32_to_bf16_v(x);
        auto r_bf = f32_to_bf16_v(r);

        std::vector<uint16_t> w_repacked;
        repack_conv2d_weight_f32_to_bf16(w.data(), tc.KW, tc.KH, tc.IC, tc.OC, sp.k_pad, sp.oc_pad, w_repacked);
        std::vector<float> b_pad(sp.oc_pad, 0.0f);
        std::copy(b.begin(), b.end(), b_pad.begin());

        uint64_t off = 0;
        cfg.offset_in = off; off += align_up_sz(x_bf.size() * 2u, 256u);
        cfg.offset_out = off; off += align_up_sz(r_bf.size() * 2u, 256u);
        cfg.offset_residual = off; off += align_up_sz(r_bf.size() * 2u, 256u);
        cfg.offset_nhwc_in = off; off += sp.nhwc_in_bytes;
        cfg.offset_im2col = off; off += sp.im2col_bytes;
        cfg.offset_nhwc_out = off; off += sp.nhwc_out_bytes;

        cfg.offset_weight = 0;
        cfg.offset_bias = align_up_sz(w_repacked.size() * 2u, 256u);

        MultiCoreCmdBuffer cmd(tc.nc, tc.cs);
        emit_conv2d_4core(cmd, cfg);

        IsaEmulator emu;
        emu.alloc_region(4, off + 4096u, true, true);
        emu.alloc_region(9, cfg.offset_bias + b_pad.size() * 4u + 256u, false, true);
        emu.write_region(4, cfg.offset_in, x_bf.data(), x_bf.size() * 2u);
        if (tc.res) emu.write_region(4, cfg.offset_residual, r_bf.data(), r_bf.size() * 2u);
        emu.write_region(9, cfg.offset_weight, w_repacked.data(), w_repacked.size() * 2u);
        emu.write_region(9, cfg.offset_bias, b_pad.data(), b_pad.size() * 4u);
        verify_and_run(cmd, emu, tc.name);

        std::vector<uint16_t> got_bf(r_bf.size());
        emu.read_region(4, cfg.offset_out, got_bf.data(), got_bf.size() * 2u);
        auto ref = cpu_ref_conv2d_nchw(bf16_to_f32_v(x_bf), w,
                                       tc.bias ? b.data() : nullptr,
                                       1, tc.IC, tc.IH, tc.IW, tc.OC, tc.KH, tc.KW,
                                       tc.sh, tc.sw, tc.pt, tc.pb, tc.pl, tc.pr, 1, 1,
                                       tc.res ? bf16_to_f32_v(r_bf).data() : nullptr, tc.act);
        assert_acc(ref, bf16_to_f32_v(got_bf), 0.999, tc.name);
    }
}

TEST_CASE(p2b_conv2d_quantized_dq2_w4_sym_4core) {
    DetRng rng(20261227ULL);
    Conv2dConfig cfg;
    cfg.N = 1; cfg.IH = 12; cfg.IW = 12; cfg.IC = 32; cfg.OC = 64;
    cfg.KH = 3; cfg.KW = 3; cfg.stride_h = 1; cfg.stride_w = 1;
    cfg.pad_top = 1; cfg.pad_bottom = 1; cfg.pad_left = 1; cfg.pad_right = 1;
    cfg.input_is_nchw = true; cfg.output_is_nchw = true;
    cfg.is_quantized = true; cfg.weight_bits = 4; cfg.group_size = 32;
    cfg.sym_zp_bf16 = kSymZpQ4_0;
    cfg.has_bias = true;

    auto sp = plan_conv2d_scratch(cfg);
    ASSERT_EQ(sp.k_pad, 288u); // 3*3*32 = 288 (exact multiple of 32!)

    // Build synthetic W4 symmetric DQ2 weight [OC, K_pad] and dequantize to F32 for reference
    Dq2PackedWeight pw;
    pw.N = sp.oc_pad; pw.K = sp.k_pad; pw.group_size = 32; pw.weight_bits = 4;
    pw.weight_signed = false; pw.sym_zp_bf16 = kSymZpQ4_0;
    pw.weights.resize(static_cast<size_t>(pw.N) * (pw.K / 2u));
    for (auto& byte : pw.weights) byte = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    pw.scale_bf16.resize(static_cast<size_t>(pw.N) * (pw.K / 32u));
    for (auto& sc : pw.scale_bf16) sc = f32_to_bf16(rng.uniform_f32(0.01f, 0.05f));

    auto w_tap_f32 = simulate_dq2_to_f32(pw);
    // Un-repack tap-major [OC, KH*KW*IC] back to GGML [OC, IC, KH, KW] for CPU conv2d reference
    std::vector<float> w_ggml(static_cast<size_t>(cfg.OC) * cfg.IC * cfg.KH * cfg.KW, 0.0f);
    for (uint32_t oc = 0; oc < cfg.OC; ++oc) {
        for (uint32_t ky = 0; ky < cfg.KH; ++ky) {
            for (uint32_t kx = 0; kx < cfg.KW; ++kx) {
                for (uint32_t ic = 0; ic < cfg.IC; ++ic) {
                    const size_t dst = (((static_cast<size_t>(oc) * cfg.IC + ic) * cfg.KH + ky) * cfg.KW + kx);
                    w_ggml[dst] = w_tap_f32[static_cast<size_t>(oc) * sp.k_pad + (ky * cfg.KW + kx) * cfg.IC + ic];
                }
            }
        }
    }

    auto x = make_rand_f32(rng, cfg.IC * cfg.IH * cfg.IW, -1.0f, 1.0f);
    auto b = make_rand_f32(rng, cfg.OC, -0.3f, 0.3f);
    auto x_bf = f32_to_bf16_v(x);

    uint64_t off = 0;
    cfg.offset_in = off; off += align_up_sz(x_bf.size() * 2u, 256u);
    cfg.offset_out = off; off += align_up_sz(cfg.OC * sp.OH * sp.OW * 2u, 256u);
    cfg.offset_nhwc_in = off; off += sp.nhwc_in_bytes;
    cfg.offset_im2col = off; off += sp.im2col_bytes;
    cfg.offset_nhwc_out = off; off += sp.nhwc_out_bytes;

    uint64_t woff = 0;
    cfg.offset_weight = woff; woff += align_up_sz(pw.weights.size(), 256u);
    cfg.offset_scale_zp = woff; woff += align_up_sz(pw.scale_bf16.size() * 2u, 256u);
    cfg.offset_bias = woff; woff += align_up_sz(b.size() * 4u, 256u);

    MultiCoreCmdBuffer cmd(4, 0);
    emit_conv2d_4core(cmd, cfg);

    IsaEmulator emu;
    emu.alloc_region(4, off + 4096u, true, true);
    emu.alloc_region(9, woff + 4096u, false, true);
    emu.write_region(4, cfg.offset_in, x_bf.data(), x_bf.size() * 2u);
    emu.write_region(9, cfg.offset_weight, pw.weights.data(), pw.weights.size());
    emu.write_region(9, cfg.offset_scale_zp, pw.scale_bf16.data(), pw.scale_bf16.size() * 2u);
    emu.write_region(9, cfg.offset_bias, b.data(), b.size() * 4u);
    verify_and_run(cmd, emu, "conv2d_dq2_w4");

    std::vector<uint16_t> got_bf(cfg.OC * sp.OH * sp.OW);
    emu.read_region(4, cfg.offset_out, got_bf.data(), got_bf.size() * 2u);
    auto ref = cpu_ref_conv2d_nchw(bf16_to_f32_v(x_bf), w_ggml, b.data(),
                                   1, cfg.IC, cfg.IH, cfg.IW, cfg.OC, cfg.KH, cfg.KW,
                                   1, 1, 1, 1, 1, 1);
    assert_acc(ref, bf16_to_f32_v(got_bf), 0.999, "conv2d_dq2_w4");
}

// ============================================================================
// P2-B: 2D Upsample (2x Nearest, arbitrary Nearest, Bilinear align/half-pixel)
// ============================================================================

TEST_CASE(p2b_upsample_2d_nearest_and_bilinear) {
    DetRng rng(20261228ULL);

    // 1. 2x Nearest (VAE / UNet standard)
    {
        const uint32_t C = 16, IH = 8, IW = 10, OH = 16, OW = 20;
        auto x = make_rand_f32(rng, C * IH * IW, -2.0f, 2.0f);
        auto x_bf = f32_to_bf16_v(x);

        Upsample2dConfig cfg;
        cfg.N = 1; cfg.C = C; cfg.IH = IH; cfg.IW = IW; cfg.OH = OH; cfg.OW = OW;
        cfg.mode = UpsampleMode2d::Nearest;
        cfg.offset_in = 0;
        cfg.offset_out = align_up_sz(x_bf.size() * 2u, 256u);

        MultiCoreCmdBuffer cmd(4, 0);
        emit_upsample_2d_4core(cmd, cfg);

        IsaEmulator emu;
        emu.alloc_region(4, cfg.offset_out + C * OH * OW * 2u + 256u, true, true);
        emu.write_region(4, cfg.offset_in, x_bf.data(), x_bf.size() * 2u);
        verify_and_run(cmd, emu, "upsample_2x_nearest");

        std::vector<uint16_t> got_bf(C * OH * OW);
        emu.read_region(4, cfg.offset_out, got_bf.data(), got_bf.size() * 2u);
        auto ref = cpu_ref_upsample_2d_nchw(bf16_to_f32_v(x_bf), 1, C, IH, IW, OH, OW, UpsampleMode2d::Nearest);
        assert_acc(ref, bf16_to_f32_v(got_bf), 0.999999, "upsample_2x_nearest");
    }

    // 2. Bilinear (half-pixel & align_corners)
    for (bool align_c : {false, true}) {
        const uint32_t C = 8, IH = 9, IW = 11, OH = 18, OW = 22;
        auto x = make_rand_f32(rng, C * IH * IW, -2.0f, 2.0f);
        auto x_bf = f32_to_bf16_v(x);
        std::vector<uint16_t> bh, bw;
        fill_upsample_2d_bilinear_weights(IH, IW, OH, OW, align_c, bh, bw);

        Upsample2dConfig cfg;
        cfg.N = 1; cfg.C = C; cfg.IH = IH; cfg.IW = IW; cfg.OH = OH; cfg.OW = OW;
        cfg.mode = UpsampleMode2d::Bilinear;
        cfg.align_corners = align_c;
        cfg.offset_in = 0;
        cfg.offset_scratch = align_up_sz(x_bf.size() * 2u, 256u);
        cfg.offset_out = cfg.offset_scratch + align_up_sz(C * OH * IW * 2u, 256u);
        cfg.offset_bh = 0;
        cfg.offset_bw = align_up_sz(bh.size() * 2u, 256u);

        MultiCoreCmdBuffer cmd(4, 0);
        emit_upsample_2d_4core(cmd, cfg);

        IsaEmulator emu;
        emu.alloc_region(4, cfg.offset_out + C * OH * OW * 2u + 256u, true, true);
        emu.alloc_region(10, cfg.offset_bw + bw.size() * 2u + 256u, false, true);
        emu.write_region(4, cfg.offset_in, x_bf.data(), x_bf.size() * 2u);
        emu.write_region(10, cfg.offset_bh, bh.data(), bh.size() * 2u);
        emu.write_region(10, cfg.offset_bw, bw.data(), bw.size() * 2u);
        verify_and_run(cmd, emu, align_c ? "upsample_bilinear_ac" : "upsample_bilinear_hp");

        std::vector<uint16_t> got_bf(C * OH * OW);
        emu.read_region(4, cfg.offset_out, got_bf.data(), got_bf.size() * 2u);
        auto ref = cpu_ref_upsample_2d_nchw(bf16_to_f32_v(x_bf), 1, C, IH, IW, OH, OW,
                                            UpsampleMode2d::Bilinear, align_c);
        assert_acc(ref, bf16_to_f32_v(got_bf), 0.9995, align_c ? "upsample_bilinear_ac" : "upsample_bilinear_hp");
    }
}

// ============================================================================
// P2-B: Full Fused 4-Core 2D ResNet Block (GN1+SiLU->Conv1+temb->GN2+SiLU->Conv2+Shortcut)
// ============================================================================

TEST_CASE(p2b_fused_resnet_block_2d_with_temb_and_shortcut) {
    DetRng rng(20261229ULL);
    const uint32_t N = 1, H = 8, W = 8, IC = 16, OC = 32, G = 8;

    auto x = make_rand_f32(rng, IC * H * W, -1.0f, 1.0f);
    auto x_bf = f32_to_bf16_v(x);
    auto n1_w = make_rand_f32(rng, IC, 0.7f, 1.3f);
    auto n1_b = make_rand_f32(rng, IC, -0.2f, 0.2f);
    auto n2_w = make_rand_f32(rng, OC, 0.7f, 1.3f);
    auto n2_b = make_rand_f32(rng, OC, -0.2f, 0.2f);
    auto c1_w = make_rand_f32(rng, OC * IC * 9u, -0.3f, 0.3f);
    auto c1_b = make_rand_f32(rng, OC, -0.1f, 0.1f);
    auto c2_w = make_rand_f32(rng, OC * OC * 9u, -0.3f, 0.3f);
    auto c2_b = make_rand_f32(rng, OC, -0.1f, 0.1f);
    auto sc_w = make_rand_f32(rng, OC * IC, -0.3f, 0.3f);
    auto sc_b = make_rand_f32(rng, OC, -0.1f, 0.1f);
    auto temb = make_rand_f32(rng, OC, -0.4f, 0.4f);

    ResNetBlock2dConfig cfg;
    cfg.N = N; cfg.H = H; cfg.W = W; cfg.IC = IC; cfg.OC = OC;
    cfg.num_groups = G; cfg.eps = 1e-6f;
    cfg.has_temb = true; cfg.has_shortcut = true;

    cfg.conv1.N = N; cfg.conv1.IH = H; cfg.conv1.IW = W; cfg.conv1.IC = IC; cfg.conv1.OC = OC;
    cfg.conv1.KH = 3; cfg.conv1.KW = 3; cfg.conv1.pad_top = cfg.conv1.pad_bottom = cfg.conv1.pad_left = cfg.conv1.pad_right = 1;
    cfg.conv1.has_bias = true;
    cfg.conv2.N = N; cfg.conv2.IH = H; cfg.conv2.IW = W; cfg.conv2.IC = OC; cfg.conv2.OC = OC;
    cfg.conv2.KH = 3; cfg.conv2.KW = 3; cfg.conv2.pad_top = cfg.conv2.pad_bottom = cfg.conv2.pad_left = cfg.conv2.pad_right = 1;
    cfg.conv2.has_bias = true;
    cfg.shortcut.N = N; cfg.shortcut.IH = H; cfg.shortcut.IW = W; cfg.shortcut.IC = IC; cfg.shortcut.OC = OC;
    cfg.shortcut.KH = 1; cfg.shortcut.KW = 1; cfg.shortcut.pad_top = cfg.shortcut.pad_bottom = cfg.shortcut.pad_left = cfg.shortcut.pad_right = 0;
    cfg.shortcut.has_bias = true;

    auto sp1 = plan_conv2d_scratch(cfg.conv1);
    auto sp2 = plan_conv2d_scratch(cfg.conv2);
    auto sps = plan_conv2d_scratch(cfg.shortcut);

    std::vector<uint16_t> c1_wr, c2_wr, sc_wr;
    repack_conv2d_weight_f32_to_bf16(c1_w.data(), 3, 3, IC, OC, sp1.k_pad, sp1.oc_pad, c1_wr);
    repack_conv2d_weight_f32_to_bf16(c2_w.data(), 3, 3, OC, OC, sp2.k_pad, sp2.oc_pad, c2_wr);
    repack_conv2d_weight_f32_to_bf16(sc_w.data(), 1, 1, IC, OC, sps.k_pad, sps.oc_pad, sc_wr);

    // Pack activation layout
    uint64_t aoff = 0;
    cfg.offset_in   = aoff; aoff += align_up_sz(IC * H * W * 2u, 256u);
    cfg.offset_h1   = aoff; aoff += align_up_sz(IC * H * W * 2u, 256u);
    cfg.offset_h2   = aoff; aoff += align_up_sz(OC * H * W * 2u, 256u);
    cfg.offset_h3   = aoff; aoff += align_up_sz(OC * H * W * 2u, 256u);
    cfg.offset_skip = aoff; aoff += align_up_sz(OC * H * W * 2u, 256u);
    cfg.offset_out  = aoff; aoff += align_up_sz(OC * H * W * 2u, 256u);
    const uint64_t scratch_base = aoff;
    const uint64_t nhwc_in_sz = std::max({sp1.nhwc_in_bytes, sp2.nhwc_in_bytes, sps.nhwc_in_bytes});
    const uint64_t im2col_sz  = std::max({sp1.im2col_bytes, sp2.im2col_bytes, sps.im2col_bytes});
    const uint64_t nhwc_out_sz = std::max({sp1.nhwc_out_bytes, sp2.nhwc_out_bytes, sps.nhwc_out_bytes});
    for (auto* cc : {&cfg.conv1, &cfg.conv2, &cfg.shortcut}) {
        cc->offset_nhwc_in = scratch_base;
        cc->offset_im2col = scratch_base + nhwc_in_sz;
        cc->offset_nhwc_out = scratch_base + nhwc_in_sz + im2col_sz;
    }
    aoff = scratch_base + nhwc_in_sz + im2col_sz + nhwc_out_sz + 4096u;

    // Pack weights layout
    uint64_t woff = 0;
    cfg.norm1.offset_weight = woff; woff += align_up_sz(IC * 4u, 256u);
    cfg.norm1.offset_bias   = woff; woff += align_up_sz(IC * 4u, 256u);
    cfg.norm2.offset_weight = woff; woff += align_up_sz(OC * 4u, 256u);
    cfg.norm2.offset_bias   = woff; woff += align_up_sz(OC * 4u, 256u);
    cfg.conv1.offset_weight = woff; woff += align_up_sz(c1_wr.size() * 2u, 256u);
    cfg.conv1.offset_bias   = woff; woff += align_up_sz(OC * 4u, 256u);
    cfg.conv2.offset_weight = woff; woff += align_up_sz(c2_wr.size() * 2u, 256u);
    cfg.conv2.offset_bias   = woff; woff += align_up_sz(OC * 4u, 256u);
    cfg.shortcut.offset_weight = woff; woff += align_up_sz(sc_wr.size() * 2u, 256u);
    cfg.shortcut.offset_bias   = woff; woff += align_up_sz(OC * 4u, 256u);
    cfg.offset_temb = 0;

    MultiCoreCmdBuffer cmd(4, 0);
    emit_resnet_block_2d_4core(cmd, cfg);

    IsaEmulator emu;
    emu.alloc_region(4, aoff, true, true);
    emu.alloc_region(9, woff + 256u, false, true);
    emu.alloc_region(10, OC * 4u + 256u, false, true);
    emu.write_region(4, cfg.offset_in, x_bf.data(), x_bf.size() * 2u);
    emu.write_region(9, cfg.norm1.offset_weight, n1_w.data(), n1_w.size() * 4u);
    emu.write_region(9, cfg.norm1.offset_bias, n1_b.data(), n1_b.size() * 4u);
    emu.write_region(9, cfg.norm2.offset_weight, n2_w.data(), n2_w.size() * 4u);
    emu.write_region(9, cfg.norm2.offset_bias, n2_b.data(), n2_b.size() * 4u);
    emu.write_region(9, cfg.conv1.offset_weight, c1_wr.data(), c1_wr.size() * 2u);
    emu.write_region(9, cfg.conv1.offset_bias, c1_b.data(), c1_b.size() * 4u);
    emu.write_region(9, cfg.conv2.offset_weight, c2_wr.data(), c2_wr.size() * 2u);
    emu.write_region(9, cfg.conv2.offset_bias, c2_b.data(), c2_b.size() * 4u);
    emu.write_region(9, cfg.shortcut.offset_weight, sc_wr.data(), sc_wr.size() * 2u);
    emu.write_region(9, cfg.shortcut.offset_bias, sc_b.data(), sc_b.size() * 4u);
    emu.write_region(10, cfg.offset_temb, temb.data(), temb.size() * 4u);
    verify_and_run(cmd, emu, "fused_resnet_block_2d");

    std::vector<uint16_t> got_bf(OC * H * W);
    emu.read_region(4, cfg.offset_out, got_bf.data(), got_bf.size() * 2u);

    // FP32 CPU reference
    auto xf = bf16_to_f32_v(x_bf);
    auto h1 = cpu_ref_groupnorm_2d(xf, n1_w.data(), n1_b.data(), N, IC, H, W, G, cfg.eps, DiffusionActKind::Silu);
    auto h2 = cpu_ref_conv2d_nchw(h1, c1_w, c1_b.data(), N, IC, H, W, OC, 3, 3, 1, 1, 1, 1, 1, 1);
    for (uint32_t c = 0; c < OC; ++c) {
        for (uint32_t i = 0; i < H * W; ++i) h2[c * H * W + i] += temb[c];
    }
    auto h3 = cpu_ref_groupnorm_2d(h2, n2_w.data(), n2_b.data(), N, OC, H, W, G, cfg.eps, DiffusionActKind::Silu);
    auto skip = cpu_ref_conv2d_nchw(xf, sc_w, sc_b.data(), N, IC, H, W, OC, 1, 1, 1, 1, 0, 0, 0, 0);
    auto ref = cpu_ref_conv2d_nchw(h3, c2_w, c2_b.data(), N, OC, H, W, OC, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, skip.data());
    assert_acc(ref, bf16_to_f32_v(got_bf), 0.9985, "fused_resnet_block_2d");
}

TEST_CASE(elemwise_bin_and_scale_4core) {
    DetRng rng(0xE1E0B101ULL);
    const uint32_t M = 37, N = 96;
    auto a_bf = f32_to_bf16_v(make_rand_f32(rng, M * N, -2.0f, 2.0f));
    auto b_bf = f32_to_bf16_v(make_rand_f32(rng, M * N, -1.5f, 1.5f));
    auto b_row = make_rand_f32(rng, N, 0.2f, 2.0f);

    // 1. Same-shape BF16 Add
    {
        ElemwiseBin2dConfig cfg;
        cfg.M = M; cfg.N = N; cfg.op = DiffusionBinOp::Add;
        cfg.b_broadcast_row = false; cfg.b_is_fp32 = false;
        cfg.tag_a = 4; cfg.tag_b = 5; cfg.tag_out = 6;
        MultiCoreCmdBuffer cmd(4, 0);
        emit_elemwise_bin_4core(cmd, cfg);
        IsaEmulator emu;
        emu.alloc_region(4, M * N * 2u + 256u, true, true);
        emu.alloc_region(5, M * N * 2u + 256u, true, true);
        emu.alloc_region(6, M * N * 2u + 256u, true, true);
        emu.write_region(4, 0, a_bf.data(), a_bf.size() * 2u);
        emu.write_region(5, 0, b_bf.data(), b_bf.size() * 2u);
        verify_and_run(cmd, emu, "elemwise_add_4core");
        std::vector<uint16_t> got(M * N);
        emu.read_region(6, 0, got.data(), got.size() * 2u);
        auto af = bf16_to_f32_v(a_bf), bf = bf16_to_f32_v(b_bf);
        std::vector<float> ref(M * N);
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = af[i] + bf[i];
        assert_acc(ref, bf16_to_f32_v(got), 0.9995, "elemwise_add_4core");
    }

    // 2. Broadcast-row F32 Mul
    {
        ElemwiseBin2dConfig cfg;
        cfg.M = M; cfg.N = N; cfg.op = DiffusionBinOp::Mul;
        cfg.b_broadcast_row = true; cfg.b_is_fp32 = true;
        cfg.tag_a = 4; cfg.tag_b = 9; cfg.tag_out = 6;
        MultiCoreCmdBuffer cmd(4, 0);
        emit_elemwise_bin_4core(cmd, cfg);
        IsaEmulator emu;
        emu.alloc_region(4, M * N * 2u + 256u, true, true);
        emu.alloc_region(9, N * 4u + 256u, false, true);
        emu.alloc_region(6, M * N * 2u + 256u, true, true);
        emu.write_region(4, 0, a_bf.data(), a_bf.size() * 2u);
        emu.write_region(9, 0, b_row.data(), b_row.size() * 4u);
        verify_and_run(cmd, emu, "elemwise_mul_bcast_f32");
        std::vector<uint16_t> got(M * N);
        emu.read_region(6, 0, got.data(), got.size() * 2u);
        auto af = bf16_to_f32_v(a_bf);
        std::vector<float> ref(M * N);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t n = 0; n < N; ++n) ref[m * N + n] = af[m * N + n] * b_row[n];
        assert_acc(ref, bf16_to_f32_v(got), 0.9995, "elemwise_mul_bcast_f32");
    }

    // 3. Scale + bias
    {
        Scale2dConfig cfg;
        cfg.rows = M; cfg.cols = N; cfg.scale = -0.375f; cfg.bias = 0.25f;
        cfg.tag_in = 4; cfg.tag_out = 6;
        MultiCoreCmdBuffer cmd(4, 0);
        emit_scale_4core(cmd, cfg);
        IsaEmulator emu;
        emu.alloc_region(4, M * N * 2u + 256u, true, true);
        emu.alloc_region(6, M * N * 2u + 256u, true, true);
        emu.write_region(4, 0, a_bf.data(), a_bf.size() * 2u);
        verify_and_run(cmd, emu, "scale_bias_4core");
        std::vector<uint16_t> got(M * N);
        emu.read_region(6, 0, got.data(), got.size() * 2u);
        auto af = bf16_to_f32_v(a_bf);
        std::vector<float> ref(M * N);
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = af[i] * cfg.scale + cfg.bias;
        assert_acc(ref, bf16_to_f32_v(got), 0.9995, "scale_bias_4core");
    }
}

TEST_CASE(transpose_hsd_and_concat_dim2_4core) {
    DetRng rng(0x70A45C02ULL);
    // 1. Transpose [B=2, H=6, S=13, D=40] <-> [B=2, S=13, H=6, D=40]
    const uint32_t B = 2, H = 6, S = 13, D = 40;
    const size_t total = static_cast<size_t>(B) * H * S * D;
    auto in_bf = f32_to_bf16_v(make_rand_f32(rng, total, -3.0f, 3.0f));
    for (bool fwd : {true, false}) {
        TransposeHsdConfig cfg;
        cfg.B = B; cfg.H = H; cfg.S = S; cfg.D = D; cfg.hsd_to_shd = fwd;
        cfg.tag_in = 4; cfg.tag_out = 5;
        MultiCoreCmdBuffer cmd(4, 0);
        emit_transpose_hsd_4core(cmd, cfg);
        IsaEmulator emu;
        emu.alloc_region(4, total * 2u + 256u, true, true);
        emu.alloc_region(5, total * 2u + 256u, true, true);
        emu.write_region(4, 0, in_bf.data(), total * 2u);
        verify_and_run(cmd, emu, fwd ? "transpose_hsd_to_shd" : "transpose_shd_to_hsd");
        std::vector<uint16_t> got(total);
        emu.read_region(5, 0, got.data(), total * 2u);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t h = 0; h < H; ++h) {
                for (uint32_t s = 0; s < S; ++s) {
                    for (uint32_t d = 0; d < D; ++d) {
                        const size_t hsd_i = (((b * H + h) * S + s) * D + d);
                        const size_t shd_i = (((b * S + s) * H + h) * D + d);
                        if (fwd) ASSERT_EQ(got[shd_i], in_bf[hsd_i]);
                        else ASSERT_EQ(got[hsd_i], in_bf[shd_i]);
                    }
                }
            }
        }
    }

    // 2. Concat dim2: [N=2, C1=16, H=7, W=9] + [N=2, C2=24, H=7, W=9]
    const uint32_t N = 2, C1 = 16, C2 = 24, CH = 7, CW = 9;
    auto a_bf = f32_to_bf16_v(make_rand_f32(rng, N * C1 * CH * CW, -2.0f, 2.0f));
    auto b_bf = f32_to_bf16_v(make_rand_f32(rng, N * C2 * CH * CW, -2.0f, 2.0f));
    ConcatDim2Config cc;
    cc.N = N; cc.C1 = C1; cc.C2 = C2; cc.H = CH; cc.W = CW;
    cc.tag_a = 4; cc.tag_b = 5; cc.tag_out = 6;
    MultiCoreCmdBuffer cmd(4, 0);
    emit_concat_dim2_4core(cmd, cc);
    IsaEmulator emu;
    emu.alloc_region(4, a_bf.size() * 2u + 256u, true, true);
    emu.alloc_region(5, b_bf.size() * 2u + 256u, true, true);
    emu.alloc_region(6, N * (C1 + C2) * CH * CW * 2u + 256u, true, true);
    emu.write_region(4, 0, a_bf.data(), a_bf.size() * 2u);
    emu.write_region(5, 0, b_bf.data(), b_bf.size() * 2u);
    verify_and_run(cmd, emu, "concat_dim2_4core");
    std::vector<uint16_t> got(N * (C1 + C2) * CH * CW);
    emu.read_region(6, 0, got.data(), got.size() * 2u);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t ch = 0; ch < C1 + C2; ++ch) {
            for (uint32_t p = 0; p < CH * CW; ++p) {
                const uint16_t exp_v = (ch < C1)
                                           ? a_bf[(n * C1 + ch) * CH * CW + p]
                                           : b_bf[(n * C2 + (ch - C1)) * CH * CW + p];
                ASSERT_EQ(got[(n * (C1 + C2) + ch) * CH * CW + p], exp_v);
            }
        }
    }
}

TEST_CASE(conv2d_spatial_m_sharded_4core) {
    // High-res small-OC Conv2D triggers spatial M-sharding (OH*OW >= 4*OC_pad) with multi-tile OH
    // including a partial last tile (OH=18, tile_oh=8 -> tiles 8, 8, 2).
    DetRng rng(0xC02D5001ULL);
    const uint32_t N = 1, IC = 16, OC = 16, IH = 18, IW = 16;
    Conv2dConfig cfg;
    cfg.N = N; cfg.IC = IC; cfg.IH = IH; cfg.IW = IW;
    cfg.OC = OC; cfg.KH = 3; cfg.KW = 3;
    cfg.stride_h = 1; cfg.stride_w = 1;
    cfg.pad_top = cfg.pad_bottom = cfg.pad_left = cfg.pad_right = 1;
    cfg.max_tile_pixels = 128; // Forces tile_oh = 8 -> tiles (8, 8, 2)
    cfg.has_bias = true;
    cfg.tag_in = 4; cfg.tag_out = 4; cfg.tag_scratch = 4;
    cfg.tag_weight = 9; cfg.tag_bias = 10;

    auto sp = plan_conv2d_scratch(cfg);
    ASSERT_EQ(sp.OH, IH);
    ASSERT_EQ(sp.OW, IW);
    ASSERT_EQ(sp.tile_oh, 8u);

    auto x_bf = f32_to_bf16_v(make_rand_f32(rng, N * IC * IH * IW, -1.0f, 1.0f));
    auto w_f32 = make_rand_f32(rng, 3 * 3 * IC * OC, -0.3f, 0.3f);
    auto b_f32 = make_rand_f32(rng, OC, -0.2f, 0.2f);
    std::vector<uint16_t> w_pack;
    repack_conv2d_weight_f32_to_bf16(w_f32.data(), 3, 3, IC, OC, sp.k_pad, sp.oc_pad, w_pack);

    uint64_t off = 0;
    cfg.offset_in = off; off += align_up_sz(x_bf.size() * 2u, 256u);
    cfg.offset_out = off; off += align_up_sz(N * OC * sp.OH * sp.OW * 2u, 256u);
    cfg.offset_nhwc_in = off; off += sp.nhwc_in_bytes;
    cfg.offset_im2col = off; off += sp.im2col_bytes;
    cfg.offset_nhwc_out = off; off += sp.nhwc_out_bytes;

    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer cmd(nc, 0);
        emit_conv2d_4core(cmd, cfg);
        IsaEmulator emu;
        emu.alloc_region(4, off + 4096u, true, true);
        emu.alloc_region(9, w_pack.size() * 2u + 256u, false, true);
        emu.alloc_region(10, OC * 4u + 256u, false, true);
        emu.write_region(4, cfg.offset_in, x_bf.data(), x_bf.size() * 2u);
        emu.write_region(9, 0, w_pack.data(), w_pack.size() * 2u);
        emu.write_region(10, 0, b_f32.data(), b_f32.size() * 4u);
        verify_and_run(cmd, emu, ("conv2d_m_shard_" + std::to_string(nc) + "c").c_str());

        std::vector<uint16_t> got(N * OC * sp.OH * sp.OW);
        emu.read_region(4, cfg.offset_out, got.data(), got.size() * 2u);
        auto ref = cpu_ref_conv2d_nchw(bf16_to_f32_v(x_bf), w_f32, b_f32.data(),
                                       N, IC, IH, IW, OC, 3, 3, 1, 1, 1, 1, 1, 1);
        assert_acc(ref, bf16_to_f32_v(got), 0.999, "conv2d_m_shard");
    }
}

TEST_CASE(joint_attention_partial_neox_rope_unweighted_qknorm_interleaved_qkv) {
    DetRng rng(0x4E0F4801ULL);
    // 1. Head-interleaved QKV [S, H, 3*D] + unweighted QK-RMSNorm + partial NeoX RoPE (D=64, R=48 -> half=24, 96B)
    {
        const uint32_t S = 19, H = 6, D = 64, R = 48, half_R = R / 2u;
        auto q_bf = f32_to_bf16_v(make_rand_f32(rng, S * H * D, -1.2f, 1.2f));
        auto k_bf = f32_to_bf16_v(make_rand_f32(rng, S * H * D, -1.2f, 1.2f));
        auto v_bf = f32_to_bf16_v(make_rand_f32(rng, S * H * D, -1.2f, 1.2f));
        // Pack into head-interleaved [S, H, 3, D]
        std::vector<uint16_t> qkv_bf(static_cast<size_t>(S) * H * 3u * D, 0u);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t h = 0; h < H; ++h) {
                const size_t src_off = (static_cast<size_t>(s) * H + h) * D;
                const size_t dst_base = (static_cast<size_t>(s) * H * 3u + h * 3u) * D;
                std::memcpy(qkv_bf.data() + dst_base + 0 * D, q_bf.data() + src_off, D * sizeof(uint16_t));
                std::memcpy(qkv_bf.data() + dst_base + 1 * D, k_bf.data() + src_off, D * sizeof(uint16_t));
                std::memcpy(qkv_bf.data() + dst_base + 2 * D, v_bf.data() + src_off, D * sizeof(uint16_t));
            }
        }
        std::vector<float> cos_v(S * half_R), sin_v(S * half_R);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t p = 0; p < half_R; ++p) {
                const float ang = static_cast<float>(s + 1) * 0.05f * static_cast<float>(p + 1);
                cos_v[s * half_R + p] = std::cos(ang);
                sin_v[s * half_R + p] = std::sin(ang);
            }
        }
        auto sp = plan_joint_attention_scratch(S, S, H, D, false);
        std::vector<float> tmask(sp.b_kv, 0.0f);
        const uint32_t valid = ((S % sp.b_kv) == 0u) ? sp.b_kv : (S % sp.b_kv);
        for (uint32_t c = valid; c < sp.b_kv; ++c) tmask[c] = -1e9f;

        auto ref = cpu_ref_joint_attention(bf16_to_f32_v(q_bf), bf16_to_f32_v(k_bf), bf16_to_f32_v(v_bf),
                                           S, S, H, H, D, 0.0f, nullptr, nullptr, 1e-5f,
                                           cos_v.data(), sin_v.data(), cos_v.data(), sin_v.data(),
                                           R, /*rope_interleaved=*/false, nullptr, /*unweighted_qk_norm=*/true);

        for (uint32_t nc : {1u, 2u, 4u}) {
            JointAttentionConfig cfg;
            cfg.S_q = S; cfg.S_kv = S; cfg.n_heads = H; cfg.n_kv_heads = H;
            cfg.head_dim = D; cfg.rot_dim = R;
            cfg.has_qk_norm = true; cfg.has_qk_norm_weight = false; cfg.qk_norm_eps = 1e-5f;
            cfg.apply_rope = true; cfg.rope_interleaved = false;
            cfg.q_row_stride = H * 3u * D; cfg.k_row_stride = H * 3u * D; cfg.v_row_stride = H * 3u * D;
            cfg.q_head_stride = 3u * D; cfg.k_head_stride = 3u * D; cfg.v_head_stride = 3u * D;
            cfg.out_row_stride = H * D;
            cfg.tag_act = 4; cfg.tag_q = 5; cfg.tag_k = 5; cfg.tag_v = 5; cfg.tag_out = 6;
            cfg.offset_q = 0; cfg.offset_k = D * 2ULL; cfg.offset_v = 2ULL * D * 2ULL;
            cfg.offset_k_scratch = 0; cfg.offset_v_scratch = sp.k_scratch_bytes;
            cfg.offset_out = 0;
            cfg.tag_dynamic = 10;
            cfg.offset_q_cos = 0;
            cfg.offset_q_sin = align_up_sz(cos_v.size() * 4u, 256u);
            cfg.offset_tail_mask = cfg.offset_q_sin + align_up_sz(sin_v.size() * 4u, 256u);

            MultiCoreCmdBuffer cmd(nc, 0);
            emit_joint_attention_4core(cmd, cfg);

            IsaEmulator emu;
            emu.alloc_region(4, sp.k_scratch_bytes + sp.v_scratch_bytes + 4096u, true, true);
            emu.alloc_region(5, qkv_bf.size() * 2u + 256u, false, true);
            emu.alloc_region(6, S * H * D * 2u + 256u, true, true);
            emu.alloc_region(10, cfg.offset_tail_mask + align_up_sz(tmask.size() * 4u, 256u) + 256u, false, true);
            emu.write_region(5, 0, qkv_bf.data(), qkv_bf.size() * 2u);
            emu.write_region(10, cfg.offset_q_cos, cos_v.data(), cos_v.size() * 4u);
            emu.write_region(10, cfg.offset_q_sin, sin_v.data(), sin_v.size() * 4u);
            emu.write_region(10, cfg.offset_tail_mask, tmask.data(), tmask.size() * 4u);
            verify_and_run(cmd, emu, ("attn_partial_neox48_unweighted_" + std::to_string(nc) + "c").c_str());

            std::vector<uint16_t> got(S * H * D);
            emu.read_region(6, 0, got.data(), got.size() * 2u);
            assert_acc(ref, bf16_to_f32_v(got), 0.999, "attn_partial_neox48_unweighted");
        }
    }

    // 2. Partial NeoX RoPE with D=128, R=96 + weighted QK-Norm
    {
        const uint32_t S = 13, H = 4, D = 128, R = 96, half_R = R / 2u;
        auto q_bf = f32_to_bf16_v(make_rand_f32(rng, S * H * D, -1.0f, 1.0f));
        auto k_bf = f32_to_bf16_v(make_rand_f32(rng, S * H * D, -1.0f, 1.0f));
        auto v_bf = f32_to_bf16_v(make_rand_f32(rng, S * H * D, -1.0f, 1.0f));
        auto qnw = make_rand_f32(rng, D, 0.5f, 1.5f);
        auto knw = make_rand_f32(rng, D, 0.5f, 1.5f);
        std::vector<float> cos_v(S * half_R), sin_v(S * half_R);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t p = 0; p < half_R; ++p) {
                const float ang = static_cast<float>(s + 1) * 0.03f * static_cast<float>(p + 1);
                cos_v[s * half_R + p] = std::cos(ang);
                sin_v[s * half_R + p] = std::sin(ang);
            }
        }
        auto sp = plan_joint_attention_scratch(S, S, H, D, false);
        std::vector<float> tmask(sp.b_kv, 0.0f);
        for (uint32_t c = S; c < sp.b_kv; ++c) tmask[c] = -1e9f;

        JointAttentionConfig cfg;
        cfg.S_q = S; cfg.S_kv = S; cfg.n_heads = H; cfg.n_kv_heads = H;
        cfg.head_dim = D; cfg.rot_dim = R;
        cfg.has_qk_norm = true; cfg.has_qk_norm_weight = true; cfg.qk_norm_eps = 1e-6f;
        cfg.apply_rope = true; cfg.rope_interleaved = false;
        cfg.tag_act = 4; cfg.tag_q = 5; cfg.tag_k = 6; cfg.tag_v = 7; cfg.tag_out = 8;
        cfg.offset_k_scratch = 0; cfg.offset_v_scratch = sp.k_scratch_bytes;
        cfg.tag_weights = 9; cfg.offset_q_norm_w = 0; cfg.offset_k_norm_w = align_up_sz(D * 4u, 256u);
        cfg.tag_dynamic = 10;
        cfg.offset_q_cos = 0;
        cfg.offset_q_sin = align_up_sz(cos_v.size() * 4u, 256u);
        cfg.offset_tail_mask = cfg.offset_q_sin + align_up_sz(sin_v.size() * 4u, 256u);

        MultiCoreCmdBuffer cmd(4, 0);
        emit_joint_attention_4core(cmd, cfg);

        IsaEmulator emu;
        emu.alloc_region(4, sp.k_scratch_bytes + sp.v_scratch_bytes + 4096u, true, true);
        emu.alloc_region(5, q_bf.size() * 2u + 256u, false, true);
        emu.alloc_region(6, k_bf.size() * 2u + 256u, false, true);
        emu.alloc_region(7, v_bf.size() * 2u + 256u, false, true);
        emu.alloc_region(8, S * H * D * 2u + 256u, true, true);
        emu.alloc_region(9, cfg.offset_k_norm_w + align_up_sz(D * 4u, 256u) + 256u, false, true);
        emu.alloc_region(10, cfg.offset_tail_mask + align_up_sz(tmask.size() * 4u, 256u) + 256u, false, true);
        emu.write_region(5, 0, q_bf.data(), q_bf.size() * 2u);
        emu.write_region(6, 0, k_bf.data(), k_bf.size() * 2u);
        emu.write_region(7, 0, v_bf.data(), v_bf.size() * 2u);
        emu.write_region(9, cfg.offset_q_norm_w, qnw.data(), qnw.size() * 4u);
        emu.write_region(9, cfg.offset_k_norm_w, knw.data(), knw.size() * 4u);
        emu.write_region(10, cfg.offset_q_cos, cos_v.data(), cos_v.size() * 4u);
        emu.write_region(10, cfg.offset_q_sin, sin_v.data(), sin_v.size() * 4u);
        emu.write_region(10, cfg.offset_tail_mask, tmask.data(), tmask.size() * 4u);
        verify_and_run(cmd, emu, "attn_partial_neox96_weighted_4c");

        std::vector<uint16_t> got(S * H * D);
        emu.read_region(8, 0, got.data(), got.size() * 2u);
        auto ref = cpu_ref_joint_attention(bf16_to_f32_v(q_bf), bf16_to_f32_v(k_bf), bf16_to_f32_v(v_bf),
                                           S, S, H, H, D, 0.0f, qnw.data(), knw.data(), 1e-6f,
                                           cos_v.data(), sin_v.data(), cos_v.data(), sin_v.data(),
                                           R, /*rope_interleaved=*/false);
        assert_acc(ref, bf16_to_f32_v(got), 0.999, "attn_partial_neox96_weighted_4c");
    }
}

TEST_CASE(concat_dim0_and_adaln_separate_shift_tag) {
    DetRng rng(0xCA70ADA1ULL);
    // 1. Concat dim0: [rows=25, W1=48] + [rows=25, W2=80] -> [25, 128]
    const uint32_t rows = 25, W1 = 48, W2 = 80;
    auto a_bf = f32_to_bf16_v(make_rand_f32(rng, rows * W1, -2.0f, 2.0f));
    auto b_bf = f32_to_bf16_v(make_rand_f32(rng, rows * W2, -2.0f, 2.0f));
    for (uint32_t nc : {1u, 2u, 4u}) {
        ConcatDim0Config cc;
        cc.rows = rows; cc.W1 = W1; cc.W2 = W2;
        cc.tag_a = 4; cc.tag_b = 5; cc.tag_out = 6;
        MultiCoreCmdBuffer cmd(nc, 0);
        emit_concat_dim0_4core(cmd, cc);
        IsaEmulator emu;
        emu.alloc_region(4, a_bf.size() * 2u + 256u, false, true);
        emu.alloc_region(5, b_bf.size() * 2u + 256u, false, true);
        emu.alloc_region(6, rows * (W1 + W2) * 2u + 256u, true, true);
        emu.write_region(4, 0, a_bf.data(), a_bf.size() * 2u);
        emu.write_region(5, 0, b_bf.data(), b_bf.size() * 2u);
        verify_and_run(cmd, emu, ("concat_dim0_" + std::to_string(nc) + "c").c_str());
        std::vector<uint16_t> got(rows * (W1 + W2));
        emu.read_region(6, 0, got.data(), got.size() * 2u);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < W1; ++c) ASSERT_EQ(got[r * (W1 + W2) + c], a_bf[r * W1 + c]);
            for (uint32_t c = 0; c < W2; ++c) ASSERT_EQ(got[r * (W1 + W2) + W1 + c], b_bf[r * W2 + c]);
        }
    }

    // 2. AdaLN-Zero with separate resident BF16 scale (tag=6) and shift (tag=7)
    const uint32_t M = 19, H = 96;
    auto x_bf = f32_to_bf16_v(make_rand_f32(rng, M * H, -1.5f, 1.5f));
    auto sc_bf = f32_to_bf16_v(make_rand_f32(rng, H, -0.5f, 0.5f));
    auto sh_bf = f32_to_bf16_v(make_rand_f32(rng, H, -0.5f, 0.5f));
    AdaLnZeroConfig ac;
    ac.M = M; ac.hidden = H; ac.eps = 1e-6f;
    ac.norm_kind = DiffusionNormKind::LayerNorm;
    ac.has_weight = false; ac.has_bias = false;
    ac.has_scale = true; ac.has_shift = true;
    ac.per_token_mod = false; ac.mod_is_fp32 = false;
    ac.tag_input = 4; ac.tag_mod = 6; ac.tag_shift = 7; ac.tag_output = 8;
    MultiCoreCmdBuffer cmd(4, 0);
    emit_adaln_zero_4core(cmd, ac);
    IsaEmulator emu;
    emu.alloc_region(4, x_bf.size() * 2u + 256u, false, true);
    emu.alloc_region(6, sc_bf.size() * 2u + 256u, false, true);
    emu.alloc_region(7, sh_bf.size() * 2u + 256u, false, true);
    emu.alloc_region(8, x_bf.size() * 2u + 256u, true, true);
    emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
    emu.write_region(6, 0, sc_bf.data(), sc_bf.size() * 2u);
    emu.write_region(7, 0, sh_bf.data(), sh_bf.size() * 2u);
    verify_and_run(cmd, emu, "adaln_separate_shift_tag_4c");
    std::vector<uint16_t> got(M * H);
    emu.read_region(8, 0, got.data(), got.size() * 2u);
    auto sc_f = bf16_to_f32_v(sc_bf);
    auto sh_f = bf16_to_f32_v(sh_bf);
    auto ref = cpu_ref_adaln_zero(bf16_to_f32_v(x_bf), nullptr, nullptr, sc_f.data(), sh_f.data(),
                                  M, H, DiffusionNormKind::LayerNorm, 1e-6f, false);
    assert_acc(ref, bf16_to_f32_v(got), 0.999, "adaln_separate_shift_tag_4c");
}

TEST_CASE(audio_1d_conv_convtranspose_snake_activation_g2_g3) {
    DetRng rng(0xA0D101D5ULL);

    // 1. Conv1D: dilated AMP block (K=11, dil=5, pad=25, IC=16, OC=16, L=89) & conv_post (IC=8, OC=1, K=7, clamp)
    {
        struct Case { uint32_t IC, OC, K, L, s, pl, pr, dil; bool bias, clamp; };
        const Case cases[] = {
            {16, 16, 11, 89, 1, 25, 25, 5, true, false},
            {8,  1,  7,  73, 1, 3,  3,  1, false, true},
            {32, 48, 1,  45, 1, 0,  0,  1, true, false},
        };
        for (const auto& tc : cases) {
            auto x_f = make_rand_f32(rng, tc.IC * tc.L, -1.5f, 1.5f);
            auto x_bf = f32_to_bf16_v(x_f);
            auto w_f = make_rand_f32(rng, tc.OC * tc.IC * tc.K, -0.3f, 0.3f);
            auto b_f = make_rand_f32(rng, tc.OC, -0.2f, 0.2f);
            AudioConv1dConfig cfg;
            cfg.N = 1; cfg.IC = tc.IC; cfg.L_in = tc.L; cfg.OC = tc.OC; cfg.K = tc.K;
            cfg.stride = tc.s; cfg.pad_left = tc.pl; cfg.pad_right = tc.pr; cfg.dil = tc.dil;
            cfg.has_bias = tc.bias; cfg.clamp_output = tc.clamp;
            auto sp = plan_audio_conv1d_scratch(cfg);
            cfg.offset_nlc_in = 0;
            cfg.offset_im2col = sp.nlc_in_bytes;
            cfg.offset_nlc_out = sp.nlc_in_bytes + sp.im2col_bytes;

            std::vector<uint16_t> w_bf;
            repack_conv2d_weight_f32_to_bf16(w_f.data(), tc.K, 1, tc.IC, tc.OC, sp.k_pad, sp.oc_pad, w_bf);
            std::vector<float> b_pad(sp.oc_pad, 0.0f);
            if (tc.bias) std::copy(b_f.begin(), b_f.end(), b_pad.begin());
            auto ref = cpu_ref_conv1d_ncl(bf16_to_f32_v(x_bf), w_f, tc.bias ? b_f.data() : nullptr,
                                          1, tc.IC, tc.L, tc.OC, tc.K, tc.s, tc.pl, tc.pr, tc.dil,
                                          tc.clamp, -1.0f, 1.0f);

            for (uint32_t nc : {1u, 2u, 4u}) {
                MultiCoreCmdBuffer cmd(nc, 0);
                emit_audio_conv1d_4core(cmd, cfg);
                IsaEmulator emu;
                emu.alloc_region(cfg.tag_in, x_bf.size() * 2u + 256u, false, true);
                emu.alloc_region(cfg.tag_out, tc.OC * sp.L_out * 2u + 256u, true, true);
                emu.alloc_region(cfg.tag_scratch, sp.total_scratch_bytes + 4096u, true, true);
                emu.alloc_region(cfg.tag_weight, w_bf.size() * 2u + 256u, false, true);
                emu.alloc_region(cfg.tag_bias, b_pad.size() * 4u + 256u, false, true);
                emu.write_region(cfg.tag_in, 0, x_bf.data(), x_bf.size() * 2u);
                emu.write_region(cfg.tag_weight, 0, w_bf.data(), w_bf.size() * 2u);
                emu.write_region(cfg.tag_bias, 0, b_pad.data(), b_pad.size() * 4u);
                verify_and_run(cmd, emu, ("conv1d_" + std::to_string(tc.K) + "_" + std::to_string(nc) + "c").c_str());
                std::vector<uint16_t> got(tc.OC * sp.L_out);
                emu.read_region(cfg.tag_out, 0, got.data(), got.size() * 2u);
                assert_acc(ref, bf16_to_f32_v(got), 0.999, "conv1d");
            }
        }
    }

    // 2. ConvTranspose1D: s=5, K=9, crop=2 & s=2, K=4, crop=1 (with fused bias)
    {
        struct Case { uint32_t IC, OC, K, s, crop, L; };
        const Case cases[] = {
            {32, 16, 9, 5, 2, 23},
            {16, 8,  4, 2, 1, 37},
        };
        for (const auto& tc : cases) {
            auto x_bf = f32_to_bf16_v(make_rand_f32(rng, tc.IC * tc.L, -1.2f, 1.2f));
            auto w_f = make_rand_f32(rng, tc.IC * tc.OC * tc.K, -0.3f, 0.3f);
            auto b_f = make_rand_f32(rng, tc.OC, -0.25f, 0.25f);
            ConvTranspose1dConfig cfg;
            cfg.N = 1; cfg.IC = tc.IC; cfg.L_in = tc.L; cfg.OC = tc.OC;
            cfg.K = tc.K; cfg.stride = tc.s; cfg.crop_left = tc.crop; cfg.crop_right = tc.crop;
            cfg.has_bias = true;
            auto sp = plan_conv_transpose_1d_scratch(cfg);
            cfg.offset_nlc_in = 0;
            cfg.offset_poly_in = sp.nlc_in_bytes;
            cfg.offset_poly_out = sp.nlc_in_bytes + sp.poly_in_bytes;

            std::vector<uint16_t> w_bf;
            repack_conv_transpose_1d_weight_f32_to_bf16(w_f.data(), tc.K, tc.OC, tc.IC, tc.s,
                                                        sp.k_pad, sp.oc_total_pad, w_bf);
            std::vector<float> b_poly(sp.oc_total_pad, 0.0f);
            for (uint32_t co = 0; co < tc.OC; ++co) {
                for (uint32_t r = 0; r < tc.s; ++r) b_poly[co * tc.s + r] = b_f[co];
            }
            auto ref = cpu_ref_conv_transpose_1d_ncl(bf16_to_f32_v(x_bf), w_f, b_f.data(),
                                                     1, tc.IC, tc.L, tc.OC, tc.K, tc.s, tc.crop, tc.crop);

            for (uint32_t nc : {1u, 2u, 4u}) {
                MultiCoreCmdBuffer cmd(nc, 0);
                emit_conv_transpose_1d_4core(cmd, cfg);
                IsaEmulator emu;
                emu.alloc_region(cfg.tag_in, x_bf.size() * 2u + 256u, false, true);
                emu.alloc_region(cfg.tag_out, tc.OC * sp.L_out * 2u + 256u, true, true);
                emu.alloc_region(cfg.tag_scratch, sp.total_scratch_bytes + 4096u, true, true);
                emu.alloc_region(cfg.tag_weight, w_bf.size() * 2u + 256u, false, true);
                emu.alloc_region(cfg.tag_bias, b_poly.size() * 4u + 256u, false, true);
                emu.write_region(cfg.tag_in, 0, x_bf.data(), x_bf.size() * 2u);
                emu.write_region(cfg.tag_weight, 0, w_bf.data(), w_bf.size() * 2u);
                emu.write_region(cfg.tag_bias, 0, b_poly.data(), b_poly.size() * 4u);
                verify_and_run(cmd, emu, ("conv_t1d_s" + std::to_string(tc.s) + "_" + std::to_string(nc) + "c").c_str());
                std::vector<uint16_t> got(tc.OC * sp.L_out);
                emu.read_region(cfg.tag_out, 0, got.data(), got.size() * 2u);
                assert_acc(ref, bf16_to_f32_v(got), 0.999, "conv_transpose_1d");
            }
        }
    }

    // 3. Snake1D (including large |x*alpha| > 100 for Cody-Waite range reduction)
    for (auto [C, L] : std::vector<std::pair<uint32_t, uint32_t>>{{8u, 311u}, {48u, 67u}}) {
        auto x_bf = f32_to_bf16_v(make_rand_f32(rng, C * L, -25.0f, 25.0f));
        auto al = make_rand_f32(rng, C, 0.2f, 8.0f);
        auto ib = make_rand_f32(rng, C, 0.1f, 3.0f);
        auto ref = cpu_ref_snake_1d_ncl(bf16_to_f32_v(x_bf), al.data(), ib.data(), 1, C, L);
        const uint64_t ib_off = align_up_sz(C * 4u, 256u);
        for (uint32_t nc : {1u, 2u, 4u}) {
            Snake1dConfig cfg;
            cfg.N = 1; cfg.C = C; cfg.L = L;
            cfg.offset_alpha = 0; cfg.offset_inv_beta = ib_off;
            MultiCoreCmdBuffer cmd(nc, 0);
            emit_snake_1d_4core(cmd, cfg);
            IsaEmulator emu;
            emu.alloc_region(cfg.tag_in, x_bf.size() * 2u + 256u, false, true);
            emu.alloc_region(cfg.tag_out, x_bf.size() * 2u + 256u, true, true);
            emu.alloc_region(cfg.tag_aux, ib_off + align_up_sz(C * 4u, 256u) + 256u, false, true);
            emu.write_region(cfg.tag_in, 0, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(cfg.tag_aux, 0, al.data(), al.size() * 4u);
            emu.write_region(cfg.tag_aux, ib_off, ib.data(), ib.size() * 4u);
            verify_and_run(cmd, emu, ("snake1d_c" + std::to_string(C) + "_" + std::to_string(nc) + "c").c_str());
            std::vector<uint16_t> got(C * L);
            emu.read_region(cfg.tag_out, 0, got.data(), got.size() * 2u);
            assert_acc(ref, bf16_to_f32_v(got), 0.9999, "snake1d");
        }
    }

    // 4. Fused Anti-Aliased Activation1D (L-sharded C=8, C-sharded C=48, and tiny boundary L=3)
    const float up_f[12] = {-0.015f, -0.022f, 0.031f, 0.075f, -0.042f, 0.461f,
                            0.461f, -0.042f, 0.075f, 0.031f, -0.022f, -0.015f};
    const float dn_f[12] = {-0.012f, -0.019f, 0.028f, 0.068f, -0.035f, 0.470f,
                            0.470f, -0.035f, 0.068f, 0.028f, -0.019f, -0.012f};
    std::vector<float> f24;
    pack_activation_1d_filters_f32(up_f, dn_f, f24);
    for (auto [C, L] : std::vector<std::pair<uint32_t, uint32_t>>{{8u, 311u}, {48u, 73u}, {4u, 3u}}) {
        auto x_bf = f32_to_bf16_v(make_rand_f32(rng, C * L, -4.0f, 4.0f));
        auto al = make_rand_f32(rng, C, 0.3f, 5.0f);
        auto ib = make_rand_f32(rng, C, 0.2f, 2.5f);
        auto ref = cpu_ref_activation_1d_ncl(bf16_to_f32_v(x_bf), al.data(), ib.data(), up_f, dn_f, 1, C, L);
        const uint64_t ib_off = align_up_sz(C * 4u, 256u);
        const uint64_t fl_off = ib_off + align_up_sz(C * 4u, 256u);
        for (uint32_t nc : {1u, 2u, 4u}) {
            Activation1dConfig cfg;
            cfg.N = 1; cfg.C = C; cfg.L = L;
            cfg.offset_alpha = 0; cfg.offset_inv_beta = ib_off; cfg.offset_filters = fl_off;
            MultiCoreCmdBuffer cmd(nc, 0);
            emit_activation_1d_4core(cmd, cfg);
            IsaEmulator emu;
            emu.alloc_region(cfg.tag_in, x_bf.size() * 2u + 256u, false, true);
            emu.alloc_region(cfg.tag_out, x_bf.size() * 2u + 256u, true, true);
            emu.alloc_region(cfg.tag_aux, fl_off + 256u, false, true);
            emu.write_region(cfg.tag_in, 0, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(cfg.tag_aux, 0, al.data(), al.size() * 4u);
            emu.write_region(cfg.tag_aux, ib_off, ib.data(), ib.size() * 4u);
            emu.write_region(cfg.tag_aux, fl_off, f24.data(), f24.size() * 4u);
            verify_and_run(cmd, emu, ("act1d_c" + std::to_string(C) + "_l" + std::to_string(L) + "_" + std::to_string(nc) + "c").c_str());
            std::vector<uint16_t> got(C * L);
            emu.read_region(cfg.tag_out, 0, got.data(), got.size() * 2u);
            assert_acc(ref, bf16_to_f32_v(got), 0.9999, "activation_1d");
        }
    }
}

TEST_CASE(joint_attention_per_head_rel_pos_bias_1_2_4_cores) {
    DetRng rng(0x75B1A52DULL);
    for (auto [H, D, Sq, Skv] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>>{
             {6u, 64u, 20u, 28u}, {8u, 64u, 32u, 32u}}) {
        const float scale = 1.0f; // T5 unscaled attention (k * sqrt(D) folded into scale=1.0)
        auto q_bf = f32_to_bf16_v(make_rand_f32(rng, Sq * H * D, -0.5f, 0.5f));
        auto k_bf = f32_to_bf16_v(make_rand_f32(rng, Skv * H * D, -0.5f, 0.5f));
        auto v_bf = f32_to_bf16_v(make_rand_f32(rng, Skv * H * D, -0.5f, 0.5f));
        auto q_f = bf16_to_f32_v(q_bf), k_f = bf16_to_f32_v(k_bf), v_f = bf16_to_f32_v(v_bf);

        const auto sp = plan_joint_attention_scratch(Sq, Skv, H, D, /*has_attn_mask=*/true);
        const uint32_t tail_valid = ((Skv % sp.b_kv) == 0u) ? sp.b_kv : (Skv % sp.b_kv);
        std::vector<float> tmask(sp.b_kv, 0.0f);
        for (uint32_t c = tail_valid; c < sp.b_kv; ++c) tmask[c] = -1e9f;

        // Distinct per-head T5 relative position bias [H, Sq, s_kv_pad] + padding mask on last 3 keys
        std::vector<float> rel_bias(static_cast<size_t>(H) * Sq * sp.s_kv_pad, -1e9f);
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t iq = 0; iq < Sq; ++iq) {
                for (uint32_t ik = 0; ik < Skv; ++ik) {
                    const float pad = (ik + 3u >= Skv) ? -1e9f : 0.0f;
                    const int dist = static_cast<int>(ik) - static_cast<int>(iq);
                    const float b = 0.25f * std::sin(0.3f * static_cast<float>(dist) + 0.7f * static_cast<float>(h));
                    rel_bias[(static_cast<size_t>(h) * Sq + iq) * sp.s_kv_pad + ik] = (pad < -1e8f) ? -1e9f : b;
                }
            }
        }

        // Exact FP32 CPU reference with per-head additive bias
        std::vector<float> ref(static_cast<size_t>(Sq) * H * D, 0.0f);
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t iq = 0; iq < Sq; ++iq) {
                std::vector<float> scores(Skv, 0.0f);
                float max_s = -1e30f;
                for (uint32_t ik = 0; ik < Skv; ++ik) {
                    double acc = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        acc += static_cast<double>(q_f[(iq * H + h) * D + d]) *
                               static_cast<double>(k_f[(ik * H + h) * D + d]);
                    }
                    scores[ik] = static_cast<float>(acc) * scale +
                                 rel_bias[(static_cast<size_t>(h) * Sq + iq) * sp.s_kv_pad + ik];
                    max_s = std::max(max_s, scores[ik]);
                }
                double sum_e = 0.0;
                for (uint32_t ik = 0; ik < Skv; ++ik) {
                    scores[ik] = std::exp(scores[ik] - max_s);
                    sum_e += scores[ik];
                }
                for (uint32_t d = 0; d < D; ++d) {
                    double o = 0.0;
                    for (uint32_t ik = 0; ik < Skv; ++ik) {
                        o += (scores[ik] / sum_e) * static_cast<double>(v_f[(ik * H + h) * D + d]);
                    }
                    ref[(iq * H + h) * D + d] = static_cast<float>(o);
                }
            }
        }

        const uint64_t head_mask_stride = static_cast<uint64_t>(Sq) * sp.s_kv_pad * sizeof(float);
        const uint64_t tmask_sz = align_up_sz(sp.b_kv * sizeof(float), 256u);
        const uint64_t amask_sz = align_up_sz(static_cast<size_t>(H) * head_mask_stride, 256u);

        for (uint32_t nc : {1u, 2u, 4u}) {
            JointAttentionConfig cfg;
            cfg.S_q = Sq; cfg.S_kv = Skv; cfg.n_heads = H; cfg.n_kv_heads = H; cfg.head_dim = D;
            cfg.attn_scale = scale;
            cfg.has_attn_mask = true;
            cfg.tag_act = 4; cfg.tag_q = 5; cfg.tag_k = 6; cfg.tag_v = 7; cfg.tag_out = 8;
            cfg.offset_k_scratch = 0;
            cfg.offset_v_scratch = sp.k_scratch_bytes;
            cfg.tag_dynamic = 10;
            cfg.offset_tail_mask = 0;
            cfg.offset_attn_mask = tmask_sz;
            cfg.attn_mask_head_stride = head_mask_stride;

            MultiCoreCmdBuffer cmd(nc, 0);
            emit_joint_attention_4core(cmd, cfg);
            IsaEmulator emu;
            emu.alloc_region(cfg.tag_act, sp.k_scratch_bytes + sp.v_scratch_bytes + 4096u, true, true);
            emu.alloc_region(cfg.tag_q, q_bf.size() * 2u + 256u, false, true);
            emu.alloc_region(cfg.tag_k, k_bf.size() * 2u + 256u, false, true);
            emu.alloc_region(cfg.tag_v, v_bf.size() * 2u + 256u, false, true);
            emu.alloc_region(cfg.tag_out, q_bf.size() * 2u + 256u, true, true);
            emu.alloc_region(cfg.tag_dynamic, tmask_sz + amask_sz + 256u, false, true);
            emu.write_region(cfg.tag_q, 0, q_bf.data(), q_bf.size() * 2u);
            emu.write_region(cfg.tag_k, 0, k_bf.data(), k_bf.size() * 2u);
            emu.write_region(cfg.tag_v, 0, v_bf.data(), v_bf.size() * 2u);
            emu.write_region(cfg.tag_dynamic, 0, tmask.data(), tmask.size() * sizeof(float));
            emu.write_region(cfg.tag_dynamic, tmask_sz, rel_bias.data(), rel_bias.size() * sizeof(float));

            verify_and_run(cmd, emu, ("joint_attn_t5_rel_bias_h" + std::to_string(H) + "_" + std::to_string(nc) + "c").c_str());
            std::vector<uint16_t> got(Sq * H * D);
            emu.read_region(cfg.tag_out, 0, got.data(), got.size() * 2u);
            assert_acc(ref, bf16_to_f32_v(got), 0.9998, "joint_attn_per_head_rel_bias");
        }
    }
}

TEST_CASE(elemwise_col_scalar_sigmoid_and_direct_rope_1_2_4_cores) {
    DetRng rng(0x17A25001u);

    // 1. Per-row column-broadcast Mul with fused 2*sigmoid(B) (per-head attention gating)
    {
        const uint32_t M = 96;  // S=3, H=32
        const uint32_t N = 128; // D=128
        auto a_f = make_rand_f32(rng, M * N, -1.5f, 1.5f);
        auto b_f = make_rand_f32(rng, M, -2.0f, 2.0f);
        auto a_bf = f32_to_bf16_v(a_f);
        auto b_bf = f32_to_bf16_v(b_f);
        auto a_q = bf16_to_f32_v(a_bf);
        auto b_q = bf16_to_f32_v(b_bf);

        std::vector<float> ref(M * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            const float g = 2.0f / (1.0f + std::exp(-b_q[m]));
            for (uint32_t n = 0; n < N; ++n) {
                ref[m * N + n] = a_q[m * N + n] * g;
            }
        }

        for (uint32_t nc : {1u, 2u, 4u}) {
            ElemwiseBin2dConfig cfg;
            cfg.M = M; cfg.N = N;
            cfg.op = DiffusionBinOp::Mul;
            cfg.b_broadcast_col = true;
            cfg.b_is_fp32 = false;
            cfg.b_apply_sigmoid = true;
            cfg.b_post_scale = 2.0f;
            cfg.tag_a = 4; cfg.tag_b = 5; cfg.tag_out = 6;

            MultiCoreCmdBuffer cmd(nc, 0);
            emit_elemwise_bin_4core(cmd, cfg);
            IsaEmulator emu;
            emu.alloc_region(cfg.tag_a, a_bf.size() * 2u + 256u, false, true);
            emu.alloc_region(cfg.tag_b, b_bf.size() * 2u + 256u, false, true);
            emu.alloc_region(cfg.tag_out, a_bf.size() * 2u + 256u, true, true);
            emu.write_region(cfg.tag_a, 0, a_bf.data(), a_bf.size() * 2u);
            emu.write_region(cfg.tag_b, 0, b_bf.data(), b_bf.size() * 2u);

            verify_and_run(cmd, emu, ("elemwise_col_sigmoid_mul_" + std::to_string(nc) + "c").c_str());
            std::vector<uint16_t> got(M * N);
            emu.read_region(cfg.tag_out, 0, got.data(), got.size() * 2u);
            assert_acc(ref, bf16_to_f32_v(got), 0.9999, "elemwise_col_sigmoid_mul");
        }
    }

    // 2. Scalar-broadcast FP32 Mul (layer_scalar) + Sigmoid Scale2D
    {
        const uint32_t M = 37, N = 256;
        auto a_f = make_rand_f32(rng, M * N, -2.0f, 2.0f);
        auto a_bf = f32_to_bf16_v(a_f);
        auto a_q = bf16_to_f32_v(a_bf);
        const float scalar = 0.375f;

        std::vector<float> ref_mul(M * N, 0.0f);
        std::vector<float> ref_sig(M * N, 0.0f);
        for (size_t i = 0; i < M * N; ++i) {
            ref_mul[i] = a_q[i] * scalar;
            ref_sig[i] = (1.0f / (1.0f + std::exp(-a_q[i]))) * 2.0f;
        }

        for (uint32_t nc : {1u, 2u, 4u}) {
            ElemwiseBin2dConfig cfg;
            cfg.M = M; cfg.N = N;
            cfg.op = DiffusionBinOp::Mul;
            cfg.b_broadcast_scalar = true;
            cfg.b_is_fp32 = true;
            cfg.tag_a = 4; cfg.tag_b = 5; cfg.tag_out = 6;
            MultiCoreCmdBuffer cmd(nc, 0);
            emit_elemwise_bin_4core(cmd, cfg);
            IsaEmulator emu;
            emu.alloc_region(cfg.tag_a, a_bf.size() * 2u + 256u, false, true);
            emu.alloc_region(cfg.tag_b, 256u, false, true);
            emu.alloc_region(cfg.tag_out, a_bf.size() * 2u + 256u, true, true);
            emu.write_region(cfg.tag_a, 0, a_bf.data(), a_bf.size() * 2u);
            emu.write_region(cfg.tag_b, 0, &scalar, sizeof(float));
            verify_and_run(cmd, emu, ("elemwise_scalar_fp32_mul_" + std::to_string(nc) + "c").c_str());
            std::vector<uint16_t> got(M * N);
            emu.read_region(cfg.tag_out, 0, got.data(), got.size() * 2u);
            assert_acc(ref_mul, bf16_to_f32_v(got), 0.9999, "elemwise_scalar_fp32_mul");

            Scale2dConfig sc;
            sc.rows = M; sc.cols = N; sc.scale = 2.0f; sc.bias = 0.0f; sc.apply_sigmoid = true;
            sc.tag_in = 4; sc.tag_out = 6;
            MultiCoreCmdBuffer cmd2(nc, 0);
            emit_scale_4core(cmd2, sc);
            IsaEmulator emu2;
            emu2.alloc_region(sc.tag_in, a_bf.size() * 2u + 256u, false, true);
            emu2.alloc_region(sc.tag_out, a_bf.size() * 2u + 256u, true, true);
            emu2.write_region(sc.tag_in, 0, a_bf.data(), a_bf.size() * 2u);
            verify_and_run(cmd2, emu2, ("scale_sigmoid_" + std::to_string(nc) + "c").c_str());
            emu2.read_region(sc.tag_out, 0, got.data(), got.size() * 2u);
            assert_acc(ref_sig, bf16_to_f32_v(got), 0.9999, "scale_sigmoid");
        }
    }

    // 3. Direct tag_out != tag_act single-head NeoX MultiAxisRope (zero-transpose per-head path)
    {
        const uint32_t S = 128, H = 1, D = 128, half = D / 2u;
        auto x_f = make_rand_f32(rng, S * H * D, -1.0f, 1.0f);
        auto x_bf = f32_to_bf16_v(x_f);
        auto x_q = bf16_to_f32_v(x_bf);
        std::vector<float> cos_v(S * half), sin_v(S * half);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t p = 0; p < half; ++p) {
                const float ang = 0.05f * static_cast<float>(s) * (1.0f + 0.1f * static_cast<float>(p));
                cos_v[s * half + p] = std::cos(ang);
                sin_v[s * half + p] = std::sin(ang);
            }
        }
        std::vector<float> ref(S * D, 0.0f);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t p = 0; p < half; ++p) {
                const float x0 = x_q[s * D + p];
                const float x1 = x_q[s * D + half + p];
                const float c = cos_v[s * half + p];
                const float sn = sin_v[s * half + p];
                ref[s * D + p] = x0 * c - x1 * sn;
                ref[s * D + half + p] = x0 * sn + x1 * c;
            }
        }
        const uint64_t cs_stride = align_up_sz(cos_v.size() * sizeof(float), 256u);
        for (uint32_t nc : {1u, 2u, 4u}) {
            MultiAxisRopeConfig rc;
            rc.S = S; rc.n_heads = H; rc.head_dim = D; rc.rot_dim = D;
            rc.interleaved = false;
            rc.tag_act = 4; rc.tag_out = 6; rc.tag_rope = 10;
            rc.offset_in = 0; rc.offset_out = 0;
            rc.offset_cos = 0; rc.offset_sin = cs_stride;
            MultiCoreCmdBuffer cmd(nc, 0);
            emit_multiaxis_rope_4core(cmd, rc);
            IsaEmulator emu;
            emu.alloc_region(rc.tag_act, x_bf.size() * 2u + 256u, false, true);
            emu.alloc_region(rc.tag_out, x_bf.size() * 2u + 256u, true, true);
            emu.alloc_region(rc.tag_rope, cs_stride * 2u + 256u, false, true);
            emu.write_region(rc.tag_act, 0, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(rc.tag_rope, 0, cos_v.data(), cos_v.size() * sizeof(float));
            emu.write_region(rc.tag_rope, cs_stride, sin_v.data(), sin_v.size() * sizeof(float));
            verify_and_run(cmd, emu, ("direct_neox_rope_h1_" + std::to_string(nc) + "c").c_str());
            std::vector<uint16_t> got(S * D);
            emu.read_region(rc.tag_out, 0, got.data(), got.size() * 2u);
            assert_acc(ref, bf16_to_f32_v(got), 0.9999, "direct_neox_rope_h1");
        }
    }
}

TEST_CASE(direct_conv3x3_strided_copy_sub_and_strided_mod_4core) {
    DetRng rng(0x2B00C01DULL);

    // 1. Direct 3x3 stride=1 pad=1 BF16 Conv2D across 1/2/4 cores (including OC=3 tail + fuse_residual)
    for (uint32_t OC : {3u, 32u}) {
        const uint32_t N = 1, IC = 32, IH = 32, IW = 32;
        const bool with_res = (OC == 32u);
        Conv2dConfig cfg;
        cfg.N = N; cfg.IC = IC; cfg.IH = IH; cfg.IW = IW;
        cfg.OC = OC; cfg.KH = 3; cfg.KW = 3;
        cfg.stride_h = 1; cfg.stride_w = 1;
        cfg.pad_top = cfg.pad_bottom = cfg.pad_left = cfg.pad_right = 1;
        cfg.has_bias = true;
        cfg.fuse_residual = with_res;
        cfg.tag_in = 4; cfg.tag_out = 4; cfg.tag_scratch = 4;
        cfg.tag_residual = 4; cfg.tag_weight = 9; cfg.tag_bias = 10;

        auto sp = plan_conv2d_scratch(cfg);
        ASSERT_TRUE(sp.use_direct_3x3);
        auto x_f = make_rand_f32(rng, N * IC * IH * IW, -1.0f, 1.0f);
        auto x_bf = f32_to_bf16_v(x_f);
        auto w_f = make_rand_f32(rng, 9u * IC * OC, -0.25f, 0.25f);
        auto b_f = make_rand_f32(rng, OC, -0.15f, 0.15f);
        auto r_f = with_res ? make_rand_f32(rng, N * OC * IH * IW, -0.5f, 0.5f) : std::vector<float>{};
        auto r_bf = with_res ? f32_to_bf16_v(r_f) : std::vector<uint16_t>{};

        std::vector<uint16_t> w_pack;
        repack_conv2d_weight_f32_to_bf16(w_f.data(), 3, 3, IC, OC, sp.k_pad, sp.oc_pad, w_pack);
        std::vector<float> b_pad(sp.oc_pad, 0.0f);
        std::memcpy(b_pad.data(), b_f.data(), OC * sizeof(float));

        uint64_t off = 0;
        cfg.offset_in = off; off += align_up_sz(x_bf.size() * 2u, 256u);
        cfg.offset_out = off; off += align_up_sz(N * OC * IH * IW * 2u, 256u);
        if (with_res) { cfg.offset_residual = off; off += align_up_sz(r_bf.size() * 2u, 256u); }
        cfg.offset_nhwc_in = off; off += sp.nhwc_in_bytes;
        cfg.offset_im2col = off; off += sp.im2col_bytes;
        cfg.offset_nhwc_out = off; off += sp.nhwc_out_bytes;

        auto ref = cpu_ref_conv2d_nchw(bf16_to_f32_v(x_bf), w_f, b_f.data(),
                                       N, IC, IH, IW, OC, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1,
                                       with_res ? bf16_to_f32_v(r_bf).data() : nullptr,
                                       DiffusionActKind::None);
        for (uint32_t nc : {1u, 2u, 4u}) {
            MultiCoreCmdBuffer cmd(nc, 0);
            emit_conv2d_4core(cmd, cfg);
            IsaEmulator emu;
            emu.alloc_region(4, off + 4096u, true, true);
            emu.alloc_region(9, w_pack.size() * 2u + 256u, false, true);
            emu.alloc_region(10, b_pad.size() * 4u + 256u, false, true);
            emu.write_region(4, cfg.offset_in, x_bf.data(), x_bf.size() * 2u);
            if (with_res) emu.write_region(4, cfg.offset_residual, r_bf.data(), r_bf.size() * 2u);
            emu.write_region(9, 0, w_pack.data(), w_pack.size() * 2u);
            emu.write_region(10, 0, b_pad.data(), b_pad.size() * 4u);
            verify_and_run(cmd, emu, ("direct_3x3_oc" + std::to_string(OC) + "_" + std::to_string(nc) + "c").c_str());
            std::vector<uint16_t> got(N * OC * IH * IW);
            emu.read_region(4, cfg.offset_out, got.data(), got.size() * 2u);
            assert_acc(ref, bf16_to_f32_v(got), 0.999, "direct_3x3_conv2d");
        }
    }

    // 2. DiffusionBinOp::Sub + StridedCopy2D + strided ConcatDim0 across 1/2/4 cores
    {
        const uint32_t rows = 20, W1 = 6, W2 = 26, stride = 32;
        auto base_bf = f32_to_bf16_v(make_rand_f32(rng, rows * stride, -2.0f, 2.0f));
        auto a_bf = f32_to_bf16_v(make_rand_f32(rng, rows * W1, -2.0f, 2.0f));
        auto sub_b_bf = f32_to_bf16_v(make_rand_f32(rng, rows * W1, -2.0f, 2.0f));
        auto af = bf16_to_f32_v(a_bf), bf = bf16_to_f32_v(sub_b_bf);
        std::vector<float> sub_ref(rows * W1);
        for (size_t i = 0; i < sub_ref.size(); ++i) sub_ref[i] = af[i] - bf[i];

        for (uint32_t nc : {1u, 2u, 4u}) {
            // Sub
            ElemwiseBin2dConfig ec;
            ec.M = rows; ec.N = W1; ec.op = DiffusionBinOp::Sub;
            ec.tag_a = 4; ec.tag_b = 5; ec.tag_out = 6;
            MultiCoreCmdBuffer cmd_s(nc, 0);
            emit_elemwise_bin_4core(cmd_s, ec);
            IsaEmulator emu_s;
            emu_s.alloc_region(4, a_bf.size() * 2u + 256u, false, true);
            emu_s.alloc_region(5, sub_b_bf.size() * 2u + 256u, false, true);
            emu_s.alloc_region(6, a_bf.size() * 2u + 256u, true, true);
            emu_s.write_region(4, 0, a_bf.data(), a_bf.size() * 2u);
            emu_s.write_region(5, 0, sub_b_bf.data(), sub_b_bf.size() * 2u);
            verify_and_run(cmd_s, emu_s, ("elemwise_sub_" + std::to_string(nc) + "c").c_str());
            std::vector<uint16_t> sub_got(rows * W1);
            emu_s.read_region(6, 0, sub_got.data(), sub_got.size() * 2u);
            assert_acc(sub_ref, bf16_to_f32_v(sub_got), 0.9999, "elemwise_sub");

            // StridedCopy2D (col_off = 6, cols = 26, stride = 32)
            StridedCopy2dConfig sc;
            sc.rows = rows; sc.cols = W2; sc.src_row_stride = stride;
            sc.tag_in = 4; sc.offset_in = W1 * 2u;
            sc.tag_out = 6; sc.offset_out = 0;
            MultiCoreCmdBuffer cmd_c(nc, 0);
            emit_strided_copy_2d_4core(cmd_c, sc);
            IsaEmulator emu_c;
            emu_c.alloc_region(4, base_bf.size() * 2u + 256u, false, true);
            emu_c.alloc_region(6, rows * W2 * 2u + 256u, true, true);
            emu_c.write_region(4, 0, base_bf.data(), base_bf.size() * 2u);
            verify_and_run(cmd_c, emu_c, ("strided_copy_2d_" + std::to_string(nc) + "c").c_str());
            std::vector<uint16_t> sc_got(rows * W2);
            emu_c.read_region(6, 0, sc_got.data(), sc_got.size() * 2u);
            for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t c = 0; c < W2; ++c)
                    ASSERT_EQ(sc_got[r * W2 + c], base_bf[r * stride + W1 + c]);

            // Strided ConcatDim0 ([rows, 6] + strided [rows, 26] from stride 32 -> [rows, 32])
            ConcatDim0Config cc;
            cc.rows = rows; cc.W1 = W1; cc.W2 = W2;
            cc.src_stride_a = 0; cc.src_stride_b = stride;
            cc.tag_a = 4; cc.offset_a = 0;
            cc.tag_b = 5; cc.offset_b = W1 * 2u;
            cc.tag_out = 6; cc.offset_out = 0;
            MultiCoreCmdBuffer cmd_k(nc, 0);
            emit_concat_dim0_4core(cmd_k, cc);
            IsaEmulator emu_k;
            emu_k.alloc_region(4, a_bf.size() * 2u + 256u, false, true);
            emu_k.alloc_region(5, base_bf.size() * 2u + 256u, false, true);
            emu_k.alloc_region(6, rows * (W1 + W2) * 2u + 256u, true, true);
            emu_k.write_region(4, 0, a_bf.data(), a_bf.size() * 2u);
            emu_k.write_region(5, 0, base_bf.data(), base_bf.size() * 2u);
            verify_and_run(cmd_k, emu_k, ("strided_concat_dim0_" + std::to_string(nc) + "c").c_str());
            std::vector<uint16_t> cat_got(rows * (W1 + W2));
            emu_k.read_region(6, 0, cat_got.data(), cat_got.size() * 2u);
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t c = 0; c < W1; ++c) ASSERT_EQ(cat_got[r * (W1 + W2) + c], a_bf[r * W1 + c]);
                for (uint32_t c = 0; c < W2; ++c) ASSERT_EQ(cat_got[r * (W1 + W2) + W1 + c], base_bf[r * stride + W1 + c]);
            }
        }
    }

    // 3. Strided per-token AdaLnZero + GatedResidual (coeff=6 packed modulation slab) across 1/2/4 cores
    {
        const uint32_t M = 19, H = 64, coeff = 6, mod_stride = coeff * H;
        auto x_bf = f32_to_bf16_v(make_rand_f32(rng, M * H, -1.5f, 1.5f));
        auto res_bf = f32_to_bf16_v(make_rand_f32(rng, M * H, -1.5f, 1.5f));
        auto mod_bf = f32_to_bf16_v(make_rand_f32(rng, M * mod_stride, -0.4f, 0.4f));
        auto x_q = bf16_to_f32_v(x_bf), res_q = bf16_to_f32_v(res_bf), mod_q = bf16_to_f32_v(mod_bf);
        std::vector<float> sc_flat(M * H), sh_flat(M * H), gt_flat(M * H);
        for (uint32_t m = 0; m < M; ++m) {
            std::memcpy(sh_flat.data() + m * H, mod_q.data() + m * mod_stride + 0u * H, H * sizeof(float));
            std::memcpy(sc_flat.data() + m * H, mod_q.data() + m * mod_stride + 1u * H, H * sizeof(float));
            std::memcpy(gt_flat.data() + m * H, mod_q.data() + m * mod_stride + 2u * H, H * sizeof(float));
        }
        auto ad_ref = cpu_ref_adaln_zero(x_q, nullptr, nullptr, sc_flat.data(), sh_flat.data(),
                                         M, H, DiffusionNormKind::RmsNorm, 1e-6f, /*per_token=*/true);
        std::vector<float> gr_ref(M * H);
        for (size_t i = 0; i < gr_ref.size(); ++i) gr_ref[i] = res_q[i] + x_q[i] * gt_flat[i];

        for (uint32_t nc : {1u, 2u, 4u}) {
            AdaLnZeroConfig ac;
            ac.M = M; ac.hidden = H; ac.eps = 1e-6f;
            ac.norm_kind = DiffusionNormKind::RmsNorm;
            ac.has_weight = false; ac.has_bias = false;
            ac.has_scale = true; ac.has_shift = true;
            ac.per_token_mod = true; ac.mod_is_fp32 = false;
            ac.mod_row_stride = mod_stride;
            ac.tag_input = 4; ac.offset_input = 0;
            ac.tag_mod = 5; ac.offset_scale = 1u * H * 2u;
            ac.tag_shift = 5; ac.offset_shift = 0u * H * 2u;
            ac.tag_output = 6; ac.offset_output = 0;
            MultiCoreCmdBuffer cmd_a(nc, 0);
            emit_adaln_zero_4core(cmd_a, ac);
            IsaEmulator emu_a;
            emu_a.alloc_region(4, x_bf.size() * 2u + 256u, false, true);
            emu_a.alloc_region(5, mod_bf.size() * 2u + 256u, false, true);
            emu_a.alloc_region(6, x_bf.size() * 2u + 256u, true, true);
            emu_a.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
            emu_a.write_region(5, 0, mod_bf.data(), mod_bf.size() * 2u);
            verify_and_run(cmd_a, emu_a, ("strided_adaln_" + std::to_string(nc) + "c").c_str());
            std::vector<uint16_t> ad_got(M * H);
            emu_a.read_region(6, 0, ad_got.data(), ad_got.size() * 2u);
            assert_acc(ad_ref, bf16_to_f32_v(ad_got), 0.9995, "strided_adaln");

            GatedResidualConfig gc;
            gc.M = M; gc.hidden = H; gc.apply_tanh = false;
            gc.per_token_gate = true; gc.gate_is_fp32 = false;
            gc.gate_row_stride = mod_stride;
            gc.tag_residual = 4; gc.offset_residual = 0;
            gc.tag_x = 5; gc.offset_x = 0;
            gc.tag_gate = 6; gc.offset_gate = 2u * H * 2u;
            gc.tag_output = 7; gc.offset_output = 0;
            MultiCoreCmdBuffer cmd_g(nc, 0);
            emit_gated_residual_4core(cmd_g, gc);
            IsaEmulator emu_g;
            emu_g.alloc_region(4, res_bf.size() * 2u + 256u, false, true);
            emu_g.alloc_region(5, x_bf.size() * 2u + 256u, false, true);
            emu_g.alloc_region(6, mod_bf.size() * 2u + 256u, false, true);
            emu_g.alloc_region(7, x_bf.size() * 2u + 256u, true, true);
            emu_g.write_region(4, 0, res_bf.data(), res_bf.size() * 2u);
            emu_g.write_region(5, 0, x_bf.data(), x_bf.size() * 2u);
            emu_g.write_region(6, 0, mod_bf.data(), mod_bf.size() * 2u);
            verify_and_run(cmd_g, emu_g, ("strided_gated_res_" + std::to_string(nc) + "c").c_str());
            std::vector<uint16_t> gr_got(M * H);
            emu_g.read_region(7, 0, gr_got.data(), gr_got.size() * 2u);
            assert_acc(gr_ref, bf16_to_f32_v(gr_got), 0.9995, "strided_gated_res");
        }
    }
}

TEST_CASE(dual_mask_adaln_gated_res_and_ddr_zero_rect) {
    DetRng rng(0xD0A10992ULL);

    // 1. emit_ddr_zero_rect_4core: zero tail columns [K..k_pad) inside NaN-poisoned DDR rows (1/2/4 cores)
    {
        const uint32_t rows = 53, cols = 64, tail = 12, stride = cols + tail;
        std::vector<uint16_t> init_buf(rows * stride, 0x7FC0u); // BF16 NaN poison everywhere
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                init_buf[r * stride + c] = f32_to_bf16(static_cast<float>((r * 7u + c) % 19u) - 9.0f);
            }
        }
        for (uint32_t nc : {1u, 2u, 4u}) {
            DdrZeroRectConfig zc;
            zc.rows = rows; zc.cols = tail; zc.dst_row_stride = stride;
            zc.fmt = DmaFormat::Bf16;
            zc.tag_out = 4; zc.offset_out = static_cast<uint64_t>(cols) * 2ULL;
            MultiCoreCmdBuffer cmd(nc, 0);
            emit_ddr_zero_rect_4core(cmd, zc);
            IsaEmulator emu;
            emu.alloc_region(4, init_buf.size() * 2u + 256u, true, true);
            emu.write_region(4, 0, init_buf.data(), init_buf.size() * 2u);
            verify_and_run(cmd, emu, ("ddr_zero_rect_" + std::to_string(nc) + "c").c_str());
            std::vector<uint16_t> got(rows * stride);
            emu.read_region(4, 0, got.data(), got.size() * 2u);
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t c = 0; c < cols; ++c) {
                    ASSERT_EQ(got[r * stride + c], init_buf[r * stride + c]);
                }
                for (uint32_t c = cols; c < stride; ++c) {
                    ASSERT_EQ(got[r * stride + c], static_cast<uint16_t>(0u));
                }
            }
        }
    }

    // 2. emit_adaln_zero_4core with dual_mask_mod=true (LayerNorm & RMSNorm, FP32 & BF16 mod, 1/2/4 cores)
    {
        const uint32_t M = 53, H = 128;
        auto x_bf = f32_to_bf16_v(make_rand_f32(rng, M * H, -1.5f, 1.5f));
        auto sc0_f = make_rand_f32(rng, H, -0.5f, 0.5f);
        auto sc1_f = make_rand_f32(rng, H, -0.5f, 0.5f);
        auto sh0_f = make_rand_f32(rng, H, -0.4f, 0.4f);
        auto sh1_f = make_rand_f32(rng, H, -0.4f, 0.4f);
        auto sc0_bf = f32_to_bf16_v(sc0_f), sc1_bf = f32_to_bf16_v(sc1_f);
        auto sh0_bf = f32_to_bf16_v(sh0_f), sh1_bf = f32_to_bf16_v(sh1_f);
        std::vector<float> mask(M, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            mask[m] = (m < 20u) ? 0.0f : ((m < 40u) ? 1.0f : 0.35f);
        }

        for (bool mod_fp32 : {true, false}) {
            for (DiffusionNormKind nk : {DiffusionNormKind::LayerNorm, DiffusionNormKind::RmsNorm}) {
                auto sc0_q = mod_fp32 ? sc0_f : bf16_to_f32_v(sc0_bf);
                auto sc1_q = mod_fp32 ? sc1_f : bf16_to_f32_v(sc1_bf);
                auto sh0_q = mod_fp32 ? sh0_f : bf16_to_f32_v(sh0_bf);
                auto sh1_q = mod_fp32 ? sh1_f : bf16_to_f32_v(sh1_bf);
                std::vector<float> sc_blend(M * H), sh_blend(M * H);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t h = 0; h < H; ++h) {
                        sc_blend[m * H + h] = sc0_q[h] + mask[m] * (sc1_q[h] - sc0_q[h]);
                        sh_blend[m * H + h] = sh0_q[h] + mask[m] * (sh1_q[h] - sh0_q[h]);
                    }
                }
                auto ref = cpu_ref_adaln_zero(bf16_to_f32_v(x_bf), nullptr, nullptr,
                                              sc_blend.data(), sh_blend.data(),
                                              M, H, nk, 1e-6f, /*per_token_mod=*/true);

                for (uint32_t nc : {1u, 2u, 4u}) {
                    const uint64_t mod_vec_bytes = align_up_sz(H * (mod_fp32 ? 4u : 2u), 256u);
                    AdaLnZeroConfig ac;
                    ac.M = M; ac.hidden = H; ac.eps = 1e-6f;
                    ac.norm_kind = nk;
                    ac.has_weight = false; ac.has_bias = false;
                    ac.has_scale = true; ac.has_shift = true;
                    ac.per_token_mod = false;
                    ac.dual_mask_mod = true;
                    ac.mod_is_fp32 = mod_fp32;
                    ac.tag_input = 4; ac.offset_input = 0;
                    ac.tag_mod = 5; ac.offset_scale = 0; ac.offset_scale1 = mod_vec_bytes;
                    ac.tag_shift = 6; ac.offset_shift = 0; ac.offset_shift1 = mod_vec_bytes;
                    ac.tag_mask = 7; ac.offset_mask = 0;
                    ac.tag_output = 8; ac.offset_output = 0;
                    MultiCoreCmdBuffer cmd(nc, 0);
                    emit_adaln_zero_4core(cmd, ac);
                    IsaEmulator emu;
                    emu.alloc_region(4, x_bf.size() * 2u + 256u, false, true);
                    emu.alloc_region(5, 2u * mod_vec_bytes + 256u, false, true);
                    emu.alloc_region(6, 2u * mod_vec_bytes + 256u, false, true);
                    emu.alloc_region(7, M * 4u + 256u, false, true);
                    emu.alloc_region(8, x_bf.size() * 2u + 256u, true, true);
                    emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2u);
                    if (mod_fp32) {
                        emu.write_region(5, 0, sc0_f.data(), H * 4u);
                        emu.write_region(5, mod_vec_bytes, sc1_f.data(), H * 4u);
                        emu.write_region(6, 0, sh0_f.data(), H * 4u);
                        emu.write_region(6, mod_vec_bytes, sh1_f.data(), H * 4u);
                    } else {
                        emu.write_region(5, 0, sc0_bf.data(), H * 2u);
                        emu.write_region(5, mod_vec_bytes, sc1_bf.data(), H * 2u);
                        emu.write_region(6, 0, sh0_bf.data(), H * 2u);
                        emu.write_region(6, mod_vec_bytes, sh1_bf.data(), H * 2u);
                    }
                    emu.write_region(7, 0, mask.data(), M * 4u);
                    verify_and_run(cmd, emu, ("dual_mask_adaln_" + std::to_string(nc) + "c").c_str());
                    std::vector<uint16_t> got(M * H);
                    emu.read_region(8, 0, got.data(), got.size() * 2u);
                    assert_acc(ref, bf16_to_f32_v(got), 0.9995, "dual_mask_adaln");
                }
            }
        }
    }

    // 3. emit_gated_residual_4core with dual_mask_gate=true (linear & tanh, FP32 & BF16 gate, 1/2/4 cores)
    {
        const uint32_t M = 53, H = 128;
        auto res_bf = f32_to_bf16_v(make_rand_f32(rng, M * H, -1.5f, 1.5f));
        auto x_bf = f32_to_bf16_v(make_rand_f32(rng, M * H, -1.2f, 1.2f));
        auto g0_f = make_rand_f32(rng, H, -0.8f, 0.8f);
        auto g1_f = make_rand_f32(rng, H, -0.8f, 0.8f);
        auto g0_bf = f32_to_bf16_v(g0_f), g1_bf = f32_to_bf16_v(g1_f);
        std::vector<float> mask(M, 0.0f);
        for (uint32_t m = 0; m < M; ++m) mask[m] = (m % 3u == 0u) ? 0.0f : ((m % 3u == 1u) ? 1.0f : 0.6f);

        for (bool gate_fp32 : {true, false}) {
            for (bool use_tanh : {false, true}) {
                auto g0_q = gate_fp32 ? g0_f : bf16_to_f32_v(g0_bf);
                auto g1_q = gate_fp32 ? g1_f : bf16_to_f32_v(g1_bf);
                std::vector<float> g_blend(M * H);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t h = 0; h < H; ++h) {
                        g_blend[m * H + h] = g0_q[h] + mask[m] * (g1_q[h] - g0_q[h]);
                    }
                }
                auto ref = cpu_ref_gated_residual(bf16_to_f32_v(res_bf), bf16_to_f32_v(x_bf),
                                                  g_blend.data(), M, H, use_tanh, /*per_token_gate=*/true);
                for (uint32_t nc : {1u, 2u, 4u}) {
                    const uint64_t g_vec_bytes = align_up_sz(H * (gate_fp32 ? 4u : 2u), 256u);
                    GatedResidualConfig gc;
                    gc.M = M; gc.hidden = H;
                    gc.apply_tanh = use_tanh;
                    gc.per_token_gate = false;
                    gc.dual_mask_gate = true;
                    gc.gate_is_fp32 = gate_fp32;
                    gc.tag_residual = 4; gc.offset_residual = 0;
                    gc.tag_x = 5; gc.offset_x = 0;
                    gc.tag_gate = 6; gc.offset_gate = 0; gc.offset_gate1 = g_vec_bytes;
                    gc.tag_mask = 7; gc.offset_mask = 0;
                    gc.tag_output = 8; gc.offset_output = 0;
                    MultiCoreCmdBuffer cmd(nc, 0);
                    emit_gated_residual_4core(cmd, gc);
                    IsaEmulator emu;
                    emu.alloc_region(4, res_bf.size() * 2u + 256u, false, true);
                    emu.alloc_region(5, x_bf.size() * 2u + 256u, false, true);
                    emu.alloc_region(6, 2u * g_vec_bytes + 256u, false, true);
                    emu.alloc_region(7, M * 4u + 256u, false, true);
                    emu.alloc_region(8, x_bf.size() * 2u + 256u, true, true);
                    emu.write_region(4, 0, res_bf.data(), res_bf.size() * 2u);
                    emu.write_region(5, 0, x_bf.data(), x_bf.size() * 2u);
                    if (gate_fp32) {
                        emu.write_region(6, 0, g0_f.data(), H * 4u);
                        emu.write_region(6, g_vec_bytes, g1_f.data(), H * 4u);
                    } else {
                        emu.write_region(6, 0, g0_bf.data(), H * 2u);
                        emu.write_region(6, g_vec_bytes, g1_bf.data(), H * 2u);
                    }
                    emu.write_region(7, 0, mask.data(), M * 4u);
                    verify_and_run(cmd, emu, ("dual_mask_gres_" + std::to_string(nc) + "c").c_str());
                    std::vector<uint16_t> got(M * H);
                    emu.read_region(8, 0, got.data(), got.size() * 2u);
                    assert_acc(ref, bf16_to_f32_v(got), 0.9995, "dual_mask_gres");
                }
            }
        }
    }
}

int main() {
    return test_fw::run_all("test_jit_diffusion_2d");
}
