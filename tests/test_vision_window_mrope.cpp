#include "cv84x6/isa.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/jit_vision_ops.hpp"
#ifdef CV84X6_HAS_GGML_PLAN
#include "cv84x6/ggml_graph_plan.hpp"
#include <ggml.h>
#endif
#include "isa_emulator.hpp"
#include "isa_verifier.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace cv84x6;

namespace {

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<uint16_t> to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i]);
    return out;
}

std::vector<float> from_bf16(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
    return out;
}

struct Metrics {
    double cos = 0.0;
    float max_abs = 0.0f;
    bool all_finite = true;
};

Metrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size()) {
        std::cerr << "[FAIL] vector size mismatch: " << got.size() << " vs " << ref.size() << "\n";
        std::exit(1);
    }
    double dot = 0.0, na = 0.0, nb = 0.0;
    Metrics m;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) m.all_finite = false;
        dot += static_cast<double>(got[i]) * ref[i];
        na += static_cast<double>(got[i]) * got[i];
        nb += static_cast<double>(ref[i]) * ref[i];
        m.max_abs = std::max(m.max_abs, std::fabs(got[i] - ref[i]));
    }
    m.cos = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : (m.max_abs == 0.0f ? 1.0 : 0.0);
    return m;
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

std::vector<float> ref_window_attention(const std::vector<float>& q,
                                        const std::vector<float>& k,
                                        const std::vector<float>& v,
                                        uint32_t S, uint32_t W,
                                        uint32_t n_heads, uint32_t D,
                                        float scale) {
    const uint32_t H = n_heads * D;
    std::vector<float> out(static_cast<size_t>(S) * H, 0.0f);
    std::vector<double> scores(W);
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (uint32_t w0 = 0; w0 < S; w0 += W) {
            for (uint32_t r = 0; r < W; ++r) {
                const uint32_t qi = w0 + r;
                double max_s = -1e30;
                for (uint32_t c = 0; c < W; ++c) {
                    const uint32_t ki = w0 + c;
                    double acc = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        acc += static_cast<double>(q[static_cast<size_t>(qi) * H + h * D + d]) *
                               static_cast<double>(k[static_cast<size_t>(ki) * H + h * D + d]);
                    }
                    scores[c] = acc * static_cast<double>(scale);
                    if (scores[c] > max_s) max_s = scores[c];
                }
                double sum_e = 0.0;
                for (uint32_t c = 0; c < W; ++c) {
                    scores[c] = std::exp(scores[c] - max_s);
                    sum_e += scores[c];
                }
                const double inv = 1.0 / sum_e;
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < W; ++c) {
                        const uint32_t vi = w0 + c;
                        acc += (scores[c] * inv) * static_cast<double>(v[static_cast<size_t>(vi) * H + h * D + d]);
                    }
                    out[static_cast<size_t>(qi) * H + h * D + d] = static_cast<float>(acc);
                }
            }
        }
    }
    return out;
}

void test_window_attention_case(const char* name, uint32_t S, uint32_t W,
                                uint32_t n_heads, uint32_t D) {
    const uint32_t H = n_heads * D;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::mt19937 rng(0x57494E00u ^ (S * 31u + W * 7u + n_heads * 13u + D));
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    const size_t n_elems = static_cast<size_t>(S) * H;
    std::vector<float> q_f32(n_elems), k_f32(n_elems), v_f32(n_elems);
    for (size_t i = 0; i < n_elems; ++i) {
        q_f32[i] = dist(rng);
        k_f32[i] = dist(rng);
        v_f32[i] = dist(rng);
    }
    auto q_bf16 = to_bf16(q_f32);
    auto k_bf16 = to_bf16(k_f32);
    auto v_bf16 = to_bf16(v_f32);
    auto ref = ref_window_attention(from_bf16(q_bf16), from_bf16(k_bf16), from_bf16(v_bf16),
                                    S, W, n_heads, D, scale);

    const uint32_t B_w = plan_vision_window_attention_tile(S, W, D);
    require(B_w >= W && B_w <= 64u && (B_w % W) == 0, "invalid B_w tile size");
    std::vector<float> mask_f32(static_cast<size_t>(B_w) * B_w);
    fill_vision_window_mask(B_w, W, mask_f32.data());

    const uint64_t stride_bytes = ((static_cast<uint64_t>(n_elems) * sizeof(uint16_t)) + 4095ULL) & ~4095ULL;
    const uint64_t off_q = 0;
    const uint64_t off_k = stride_bytes;
    const uint64_t off_v = 2u * stride_bytes;
    const uint64_t off_out = 3u * stride_bytes;
    const uint64_t act_total = 4u * stride_bytes;

    std::vector<uint16_t> out_4core;
    for (uint32_t nc : {4u, 2u, 1u}) {
        CoreTopology topo{0, nc};
        MultiCoreCmdBuffer cmd(topo);
        cmd.emit_all_cores_barrier(0x18);

        VisionWindowAttentionConfig cfg;
        cfg.S = S;
        cfg.window_size = W;
        cfg.n_heads = n_heads;
        cfg.head_dim = D;
        cfg.attn_scale = scale;
        cfg.tag_act = 4;
        cfg.offset_q = off_q;
        cfg.offset_k = off_k;
        cfg.offset_v = off_v;
        cfg.offset_out = off_out;
        cfg.tag_mask = 10;
        cfg.offset_window_mask = 0;
        cfg.emit_end_barrier = true;
        cfg.barrier_msg_id = 0x1A;
        const uint32_t peak_lmem = emit_vision_window_attention_4core(cmd, cfg);
        require(peak_lmem > 0 && peak_lmem <= kLaneSize, "peak LMEM exceeds hardware budget");
        cmd.finalize();

        auto vres = verify_cmd_buffer(cmd);
        if (!vres.ok) {
            std::cerr << "[FAIL] " << name << " (" << nc << "c) G2 verify failed: "
                      << (vres.errors.empty() ? "unknown" : vres.errors.front()) << "\n";
            std::exit(1);
        }

        IsaEmulator emu;
        emu.alloc_region(4, static_cast<size_t>(act_total), /*writable=*/true, /*poison_nan=*/true);
        const size_t mask_bytes = (mask_f32.size() * sizeof(float) + 4095u) & ~size_t(4095u);
        emu.alloc_region(10, mask_bytes, /*writable=*/false, /*poison_nan=*/true);
        emu.write_region(4, off_q, q_bf16.data(), n_elems * sizeof(uint16_t));
        emu.write_region(4, off_k, k_bf16.data(), n_elems * sizeof(uint16_t));
        emu.write_region(4, off_v, v_bf16.data(), n_elems * sizeof(uint16_t));
        emu.write_region(10, 0, mask_f32.data(), mask_f32.size() * sizeof(float));

        auto eres = emu.execute(cmd, /*poison_lmem=*/true);
        if (!eres.ok) {
            std::cerr << "[FAIL] " << name << " (" << nc << "c) G3 emu failed: " << eres.error << "\n";
            std::exit(1);
        }

        std::vector<uint16_t> got_bf16(n_elems);
        emu.read_region(4, off_out, got_bf16.data(), n_elems * sizeof(uint16_t));
        auto m = compare_f32(from_bf16(got_bf16), ref);
        if (!m.all_finite || m.cos < 0.9995 || m.max_abs > 0.05f) {
            std::cerr << "[FAIL] " << name << " (" << nc << "c): finite=" << m.all_finite
                      << " cos=" << m.cos << " max_abs=" << m.max_abs << "\n";
            std::exit(1);
        }
        if (nc == 4u) {
            out_4core = got_bf16;
            std::cout << "[PASS] " << name << " (B_w=" << B_w << ", peak_lmem=" << peak_lmem
                      << "): cos=" << m.cos << " max_abs=" << m.max_abs << "\n";
        } else {
            require(got_bf16 == out_4core, "1/2/4-core window attention output mismatch");
        }
    }
    std::cout << "[PASS] " << name << " 1/2/4-core byte-exact parity\n";
}

#ifdef CV84X6_HAS_GGML_PLAN

// Helper: build a synthetic SigLIP-like ViT block inside a GGML graph
ggml_tensor* build_synthetic_vit_block(ggml_context* ctx, ggml_tensor* cur,
                                       int64_t H, int64_t ffn, int64_t n_heads, int64_t S,
                                       bool use_fa) {
    const int64_t D = H / n_heads;
    auto* ln1_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    auto* ln1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    auto* ln1 = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, 1e-6f), ln1_w), ln1_b);

    auto* qw = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H);
    auto* qb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    auto* kw = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H);
    auto* kb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    auto* vw = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H);
    auto* vb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    auto* ow = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H);
    auto* ob = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

    auto* q = ggml_add(ctx, ggml_mul_mat(ctx, qw, ln1), qb);
    auto* k = ggml_add(ctx, ggml_mul_mat(ctx, kw, ln1), kb);
    auto* v = ggml_add(ctx, ggml_mul_mat(ctx, vw, ln1), vb);

    q = ggml_permute(ctx, ggml_reshape_3d(ctx, q, D, n_heads, S), 0, 2, 1, 3);
    k = ggml_permute(ctx, ggml_reshape_3d(ctx, k, D, n_heads, S), 0, 2, 1, 3);

    ggml_tensor* attn = nullptr;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(D));
    if (use_fa) {
        v = ggml_permute(ctx, ggml_reshape_3d(ctx, v, D, n_heads, S), 0, 2, 1, 3);
        auto* k16 = ggml_cast(ctx, k, GGML_TYPE_F16);
        auto* v16 = ggml_cast(ctx, v, GGML_TYPE_F16);
        attn = ggml_flash_attn_ext(ctx, q, k16, v16, nullptr, kq_scale, 0.0f, 0.0f);
        attn = ggml_reshape_2d(ctx, attn, H, S);
    } else {
        v = ggml_permute(ctx, ggml_reshape_3d(ctx, v, D, n_heads, S), 1, 2, 0, 3);
        auto* kq = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), nullptr, kq_scale, 0.0f);
        attn = ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, v, kq), 0, 2, 1, 3));
        attn = ggml_reshape_2d(ctx, attn, H, S);
    }
    auto* o = ggml_add(ctx, ggml_mul_mat(ctx, ow, attn), ob);
    cur = ggml_add(ctx, cur, o);

    auto* ln2_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    auto* ln2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    auto* ln2 = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, 1e-6f), ln2_w), ln2_b);

    auto* fc1_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, ffn);
    auto* fc1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ffn);
    auto* fc2_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, ffn, H);
    auto* fc2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

    auto* h = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, fc1_w, ln2), fc1_b));
    auto* ffn_out = ggml_add(ctx, ggml_mul_mat(ctx, fc2_w, h), fc2_b);
    return ggml_add(ctx, cur, ffn_out);
}

void test_plan_dual_stage_16x_and_4x_vision_graphs() {
    constexpr int64_t P = 14;
    constexpr int64_t GW = 8;
    constexpr int64_t GH = 8;
    constexpr int64_t S = GW * GH;     // 64 patches
    constexpr int64_t S4 = S / 4;      // 16 tokens after mid-stack 2x2 downsample
    constexpr int64_t S16 = S / 16;    // 4 tokens after final 2x2 downsample
    constexpr int64_t H = 256;
    constexpr int64_t n_heads = 4;
    constexpr int64_t D = H / n_heads;
    constexpr int64_t ffn = 512;
    constexpr int64_t proj_dim = 320;

    // --- Part A: 16x dual-stage topology (PatchEmbed + 2L ViT + WindowAttn + 2x2 ResMLP + 2L ViT + PostLN + 2x2 GELU_ERF MLP + suffix) ---
    {
        std::vector<uint8_t> mem(32u * 1024u * 1024u);
        ggml_init_params params = {mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(params);
        require(ctx != nullptr, "ggml_init failed");

        auto* raw_img = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, GW * P, GH * P, 3);
        auto* patch_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, P, P, 3, H);
        auto* patch_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* pos_tbl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 1024);
        auto* pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);

        auto* conv = ggml_conv_2d(ctx, patch_w, raw_img, P, P, 0, 0, 1, 1);
        conv = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, conv, S, H)));
        conv = ggml_add(ctx, conv, patch_b);
        auto* cur = ggml_add(ctx, conv, ggml_get_rows(ctx, pos_tbl, pos_ids));

        // Stage 1: 2 ViT layers
        cur = build_synthetic_vit_block(ctx, cur, H, ffn, n_heads, S, /*use_fa=*/true);
        cur = build_synthetic_vit_block(ctx, cur, H, ffn, n_heads, S, /*use_fa=*/true);

        // Mid-stack window self-attention (LN -> GET_ROWS(win) -> Q/K/V -> FA(mask) -> O -> GET_ROWS(inv) -> +res)
        auto* m_ln_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* m_ln_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* m_win_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        auto* m_inv_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        auto* m_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, S, S);
        auto* m_ln = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, 1e-6f), m_ln_w), m_ln_b);
        auto* m_re = ggml_get_rows(ctx, m_ln, m_win_idx);

        auto* mqw = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H);
        auto* mqb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* mkw = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H);
        auto* mkb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* mvw = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H);
        auto* mvb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* mow = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, H);
        auto* mob = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

        auto* mq = ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, mqw, m_re), mqb), D, n_heads, S), 0, 2, 1, 3);
        auto* mk = ggml_cast(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, mkw, m_re), mkb), D, n_heads, S), 0, 2, 1, 3), GGML_TYPE_F16);
        auto* mv = ggml_cast(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, mvw, m_re), mvb), D, n_heads, S), 0, 2, 1, 3), GGML_TYPE_F16);
        auto* ma = ggml_flash_attn_ext(ctx, mq, mk, mv, m_mask, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
        auto* mo = ggml_add(ctx, ggml_mul_mat(ctx, mow, ggml_reshape_2d(ctx, ma, H, S)), mob);
        cur = ggml_add(ctx, cur, ggml_get_rows(ctx, mo, m_inv_idx));

        // Mid-stack 2x2 gather-concat + mean residual MLP
        auto* i0 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S4);
        auto* i1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S4);
        auto* i2 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S4);
        auto* i3 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S4);
        auto* p0 = ggml_get_rows(ctx, cur, i0);
        auto* p1 = ggml_get_rows(ctx, cur, i1);
        auto* p2 = ggml_get_rows(ctx, cur, i2);
        auto* p3 = ggml_get_rows(ctx, cur, i3);
        auto* cat = ggml_concat(ctx, ggml_concat(ctx, ggml_concat(ctx, p0, p1, 0), p2, 0), p3, 0);
        auto* res = ggml_scale(ctx, ggml_add(ctx, ggml_add(ctx, ggml_add(ctx, p0, p1), p2), p3), 0.25f);
        auto* dln_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H);
        auto* dln_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H);
        auto* dln = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cat, 1e-6f), dln_w), dln_b);
        auto* dfc1_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 4 * H, 2 * ffn);
        auto* dfc1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * ffn);
        auto* dfc2_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 2 * ffn, H);
        auto* dfc2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* dmlp = ggml_add(ctx, ggml_mul_mat(ctx, dfc2_w, ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, dfc1_w, dln), dfc1_b))), dfc2_b);
        cur = ggml_add(ctx, dmlp, res);

        // Stage 2: 2 ViT layers at S/4 + post_ln
        cur = build_synthetic_vit_block(ctx, cur, H, ffn, n_heads, S4, /*use_fa=*/true);
        cur = build_synthetic_vit_block(ctx, cur, H, ffn, n_heads, S4, /*use_fa=*/true);
        auto* pln_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* pln_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, 1e-6f), pln_w), pln_b);

        // Final 2x2 gather-concat GELU_ERF DownsampleMLP
        auto* f0 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S16);
        auto* f1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S16);
        auto* f2 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S16);
        auto* f3 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S16);
        auto* fp0 = ggml_get_rows(ctx, cur, f0);
        auto* fp1 = ggml_get_rows(ctx, cur, f1);
        auto* fp2 = ggml_get_rows(ctx, cur, f2);
        auto* fp3 = ggml_get_rows(ctx, cur, f3);
        auto* fcat = ggml_concat(ctx, ggml_concat(ctx, ggml_concat(ctx, fp0, fp1, 0), fp2, 0), fp3, 0);
        auto* fln_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H);
        auto* fln_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H);
        auto* fln = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, fcat, 1e-6f), fln_w), fln_b);
        auto* ffc1_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 4 * H, 4 * H);
        auto* ffc1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H);
        auto* ffc2_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 4 * H, proj_dim);
        auto* ffc2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, proj_dim);
        auto* fout = ggml_add(ctx, ggml_mul_mat(ctx, ffc2_w, ggml_gelu_erf(ctx, ggml_add(ctx, ggml_mul_mat(ctx, ffc1_w, fln), ffc1_b))), ffc2_b);

        // Trailing separator token concat (1 row)
        auto* sep = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, proj_dim, 1);
        auto* final_out = ggml_concat(ctx, fout, sep, 1);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_build_forward_expand(gf, final_out);

        std::vector<VisionGraphSegment> segs;
        require(plan_vision_graph_segments(gf, segs), "16x dual-stage vision graph failed to plan");
        require(segs.size() == 5u, "16x dual-stage vision graph must produce exactly 5 segments");

        // Segment 0: PatchEmbed + 2L ViT
        require(segs[0].kind == VisionGraphSegment::Kind::VitStack, "seg[0] must be VitStack");
        require(segs[0].vit.has_patch_embed && segs[0].vit.patch_size == 14u, "seg[0] patch_size=14");
        require(segs[0].vit.pos_embd_get_rows && segs[0].vit.pos_embd_ids == pos_ids, "seg[0] 1D GET_ROWS pos");
        require(segs[0].vit.layers.size() == 2u && segs[0].vit.n_patches == S, "seg[0] 2L S=64");

        // Segment 1: Windowed self-attention
        require(segs[1].kind == VisionGraphSegment::Kind::VisionResampler, "seg[1] must be VisionResampler");
        require(segs[1].resampler.pre_ln_w == m_ln_w, "seg[1] pre_ln_w");
        require(segs[1].resampler.gather_in_idx == m_win_idx, "seg[1] gather_in_idx");
        require(segs[1].resampler.attn_mask == m_mask, "seg[1] attn_mask");
        require(segs[1].resampler.gather_out_idx == m_inv_idx, "seg[1] gather_out_idx");
        require(segs[1].resampler.residual_tensor != nullptr, "seg[1] residual_tensor");

        // Segment 2: 2x2 gather-concat residual MLP
        require(segs[2].kind == VisionGraphSegment::Kind::VisionMlp, "seg[2] must be VisionMlp");
        require(segs[2].mlp.has_gather_concat && segs[2].mlp.has_mean_residual, "seg[2] gather+mean_res");
        require(std::fabs(segs[2].mlp.mean_res_scale - 0.25f) < 1e-6f, "seg[2] mean_res_scale=0.25");
        require(!segs[2].mlp.gelu_erf && segs[2].mlp.M == S4, "seg[2] GELU_TANH M=S/4");

        // Segment 3: 2L ViT + post_ln
        require(segs[3].kind == VisionGraphSegment::Kind::VitStack, "seg[3] must be VitStack");
        require(segs[3].vit.layers.size() == 2u && segs[3].vit.has_post_ln && segs[3].vit.n_patches == S4, "seg[3] 2L+post_ln");

        // Segment 4: Final 2x2 gather-concat GELU_ERF MLP
        require(segs[4].kind == VisionGraphSegment::Kind::VisionMlp, "seg[4] must be VisionMlp");
        require(segs[4].mlp.has_gather_concat && !segs[4].mlp.has_mean_residual, "seg[4] gather no mean_res");
        require(segs[4].mlp.gelu_erf && segs[4].mlp.M == S16 && segs[4].mlp.out_dim == proj_dim, "seg[4] GELU_ERF M=S/16");

        // Verify total owned nodes == n_nodes - 1 (only trailing separator CONCAT unowned)
        size_t total_owned = 0;
        for (const auto& s : segs) total_owned += s.owned_nodes.size();
        const int n_nodes = ggml_graph_n_nodes(gf);
        require(total_owned == static_cast<size_t>(n_nodes - 1), "only 1 trailing concat node should remain unowned");
        ggml_free(ctx);
        std::cout << "[PASS] plan_vision_graph_segments 16x dual-stage topology (" << n_nodes
                  << " nodes -> 5 segments, 1 suffix op)\n";
    }

    // --- Part B: 4x single-stage topology (PatchEmbed + 3L ViT + PostLN + 2x2 GELU_ERF MLP + suffix) ---
    {
        std::vector<uint8_t> mem(32u * 1024u * 1024u);
        ggml_init_params params = {mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(params);
        require(ctx != nullptr, "ggml_init failed");

        auto* raw_img = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, GW * P, GH * P, 3);
        auto* patch_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, P, P, 3, H);
        auto* patch_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* pos_tbl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 1024);
        auto* pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);

        auto* conv = ggml_conv_2d(ctx, patch_w, raw_img, P, P, 0, 0, 1, 1);
        conv = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, conv, S, H)));
        conv = ggml_add(ctx, conv, patch_b);
        auto* cur = ggml_add(ctx, conv, ggml_get_rows(ctx, pos_tbl, pos_ids));

        for (int l = 0; l < 3; ++l) {
            cur = build_synthetic_vit_block(ctx, cur, H, ffn, n_heads, S, /*use_fa=*/true);
        }
        auto* pln_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* pln_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, 1e-6f), pln_w), pln_b);

        auto* f0 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S4);
        auto* f1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S4);
        auto* f2 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S4);
        auto* f3 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S4);
        auto* fcat = ggml_concat(ctx,
            ggml_concat(ctx,
                ggml_concat(ctx, ggml_get_rows(ctx, cur, f0), ggml_get_rows(ctx, cur, f1), 0),
                ggml_get_rows(ctx, cur, f2), 0),
            ggml_get_rows(ctx, cur, f3), 0);
        auto* fln_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H);
        auto* fln_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H);
        auto* fln = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, fcat, 1e-6f), fln_w), fln_b);
        auto* ffc1_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 4 * H, 4 * H);
        auto* ffc1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H);
        auto* ffc2_w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 4 * H, proj_dim);
        auto* ffc2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, proj_dim);
        auto* fout = ggml_add(ctx, ggml_mul_mat(ctx, ffc2_w, ggml_gelu_erf(ctx, ggml_add(ctx, ggml_mul_mat(ctx, ffc1_w, fln), ffc1_b))), ffc2_b);

        auto* sep = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, proj_dim, 1);
        auto* final_out = ggml_concat(ctx, fout, sep, 1);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_build_forward_expand(gf, final_out);

        std::vector<VisionGraphSegment> segs;
        require(plan_vision_graph_segments(gf, segs), "4x vision graph failed to plan");
        require(segs.size() == 2u, "4x vision graph must produce exactly 2 segments");
        require(segs[0].kind == VisionGraphSegment::Kind::VitStack && segs[0].vit.layers.size() == 3u &&
                segs[0].vit.has_patch_embed && segs[0].vit.has_post_ln, "4x seg[0] 3L+patch+post_ln");
        require(segs[1].kind == VisionGraphSegment::Kind::VisionMlp &&
                segs[1].mlp.has_gather_concat && segs[1].mlp.gelu_erf && segs[1].mlp.M == S4, "4x seg[1] gather+GELU_ERF");
        size_t total_owned = segs[0].owned_nodes.size() + segs[1].owned_nodes.size();
        const int n_nodes = ggml_graph_n_nodes(gf);
        require(total_owned == static_cast<size_t>(n_nodes - 1), "4x only 1 trailing concat unowned");
        ggml_free(ctx);
        std::cout << "[PASS] plan_vision_graph_segments 4x full-stack topology (" << n_nodes
                  << " nodes -> 2 segments, 1 suffix op)\n";
    }

    // --- Part C: Grouped packed dual-stage 16x topology (CONCAT grouped ViT + batched window attn) ---
    {
        std::vector<uint8_t> mem(32u * 1024u * 1024u);
        ggml_init_params params = {mem.size(), mem.data(), true};
        ggml_context* ctx = ggml_init(params);
        require(ctx != nullptr, "ggml_init failed");

        const int64_t c0_in = 80, c1_in = 64, c2_in = 64;
        const int64_t S_in = c0_in + c1_in + c2_in; // 208
        const int64_t c0_ds = 20, c1_ds = 16, c2_ds = 16;
        const int64_t S_ds = c0_ds + c1_ds + c2_ds; // 52
        const int64_t S_out = 5 + 4 + 4;            // 13
        const int64_t D = H / n_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));

        auto build_grouped_block = [&](ggml_tensor* inp, const std::vector<int64_t>& lens, int64_t total) {
            auto* ln1_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ln1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, inp, 1e-6f), ln1_w), ln1_b);
            auto* qw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* qb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* kw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* kb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* vw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* vb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ow = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* ob = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* Q3 = ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, qw, cur), qb), D, n_heads, total);
            auto* K3 = ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, kw, cur), kb), D, n_heads, total);
            auto* V3 = ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, vw, cur), vb), D, n_heads, total);

            std::vector<ggml_tensor*> outs;
            int64_t off = 0;
            for (size_t i = 0; i < lens.size();) {
                const int64_t L = lens[i];
                size_t j = i + 1;
                while (j < lens.size() && lens[j] == L) ++j;
                const int64_t Bg = static_cast<int64_t>(j - i);
                const int64_t toks = L * Bg;
                auto slice4 = [&](ggml_tensor* t) {
                    if (off == 0 && toks == total) {
                        return ggml_reshape_4d(ctx, t, D, n_heads, L, Bg);
                    }
                    auto* v = ggml_view_3d(ctx, t, D, n_heads, toks, t->nb[1], t->nb[2],
                                           static_cast<size_t>(off) * t->nb[2]);
                    return ggml_reshape_4d(ctx, v, D, n_heads, L, Bg);
                };
                auto* q = ggml_permute(ctx, slice4(Q3), 0, 2, 1, 3);
                auto* k = ggml_cast(ctx, ggml_permute(ctx, slice4(K3), 0, 2, 1, 3), GGML_TYPE_F16);
                auto* v = ggml_cast(ctx, ggml_permute(ctx, slice4(V3), 0, 2, 1, 3), GGML_TYPE_F16);
                auto* fa = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
                outs.push_back(ggml_reshape_2d(ctx, fa, H, toks));
                off += toks;
                i = j;
            }
            ggml_tensor* attn = outs[0];
            for (size_t k = 1; k < outs.size(); ++k) attn = ggml_concat(ctx, attn, outs[k], 1);
            cur = ggml_add(ctx, ggml_mul_mat(ctx, ow, attn), ob);
            auto* res1 = ggml_add(ctx, cur, inp);

            auto* ln2_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ln2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, res1, 1e-6f), ln2_w), ln2_b);
            auto* fc1_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, ffn);
            auto* fc1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ffn);
            auto* fc2_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ffn, H);
            auto* fc2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            cur = ggml_add(ctx, ggml_mul_mat(ctx, fc2_w, ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, fc1_w, cur), fc1_b))), fc2_b);
            return ggml_add(ctx, res1, cur);
        };

        auto* raw_img = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S_in * P, P, 3);
        auto* patch_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, P, P, 3, H);
        auto* patch_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* pos_tbl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 1024);
        auto* pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S_in);
        auto* conv = ggml_conv_2d(ctx, patch_w, raw_img, P, P, 0, 0, 1, 1);
        conv = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, conv, S_in, H)));
        conv = ggml_add(ctx, conv, patch_b);
        auto* cur = ggml_add(ctx, conv, ggml_get_rows(ctx, pos_tbl, pos_ids));

        // Stage 1: 2 grouped layers with heterogeneous [80, 64, 64]
        cur = build_grouped_block(cur, {c0_in, c1_in, c2_in}, S_in);
        cur = build_grouped_block(cur, {c0_in, c1_in, c2_in}, S_in);

        // Stage 2: Batched window self-attention (W=4, Bg=S_in/4, no explicit mask)
        {
            auto* res = cur;
            auto* ln_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ln_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* w_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S_in);
            auto* iw_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S_in);
            auto* wn = ggml_get_rows(ctx, ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, 1e-6f), ln_w), ln_b), w_idx);
            auto* qw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* qb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* kw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* kb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* vw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* vb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* ow = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
            auto* ob = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            auto* q4 = ggml_reshape_4d(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, qw, wn), qb), D, n_heads, S_in), D, n_heads, 4, S_in / 4);
            auto* k4 = ggml_reshape_4d(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, kw, wn), kb), D, n_heads, S_in), D, n_heads, 4, S_in / 4);
            auto* v4 = ggml_reshape_4d(ctx, ggml_reshape_3d(ctx, ggml_add(ctx, ggml_mul_mat(ctx, vw, wn), vb), D, n_heads, S_in), D, n_heads, 4, S_in / 4);
            auto* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q4, 0, 2, 1, 3),
                                           ggml_cast(ctx, ggml_permute(ctx, k4, 0, 2, 1, 3), GGML_TYPE_F16),
                                           ggml_cast(ctx, ggml_permute(ctx, v4, 0, 2, 1, 3), GGML_TYPE_F16),
                                           nullptr, scale, 0.0f, 0.0f);
            auto* o = ggml_add(ctx, ggml_mul_mat(ctx, ow, ggml_reshape_2d(ctx, fa, H, S_in)), ob);
            cur = ggml_add(ctx, ggml_get_rows(ctx, o, iw_idx), res);
        }

        // Stage 3: 2x2 downsample + residual MLP
        auto* i0 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S_ds);
        auto* i1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S_ds);
        auto* i2 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S_ds);
        auto* i3 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S_ds);
        auto* p0 = ggml_get_rows(ctx, cur, i0);
        auto* p1 = ggml_get_rows(ctx, cur, i1);
        auto* p2 = ggml_get_rows(ctx, cur, i2);
        auto* p3 = ggml_get_rows(ctx, cur, i3);
        auto* cat = ggml_concat(ctx, ggml_concat(ctx, ggml_concat(ctx, p0, p1, 0), p2, 0), p3, 0);
        auto* mean_r = ggml_scale(ctx, ggml_add(ctx, ggml_add(ctx, ggml_add(ctx, p0, p1), p2), p3), 0.25f);
        auto* dln = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cat, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H)),
                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H));
        auto* dmlp = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2 * ffn, H),
                              ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4 * H, 2 * ffn), dln),
                                                      ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * ffn)))),
                              ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));
        cur = ggml_add(ctx, dmlp, mean_r);

        // Stage 4: 2 grouped layers with heterogeneous [20, 16, 16] + post_ln
        cur = build_grouped_block(cur, {c0_ds, c1_ds, c2_ds}, S_ds);
        cur = build_grouped_block(cur, {c0_ds, c1_ds, c2_ds}, S_ds);
        cur = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, cur, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H)),
                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H));

        // Stage 5: Final 2x2 downsample MLP
        auto* f0 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S_out);
        auto* f1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S_out);
        auto* f2 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S_out);
        auto* f3 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S_out);
        auto* fcat = ggml_concat(ctx, ggml_concat(ctx, ggml_concat(ctx,
            ggml_get_rows(ctx, cur, f0), ggml_get_rows(ctx, cur, f1), 0),
            ggml_get_rows(ctx, cur, f2), 0), ggml_get_rows(ctx, cur, f3), 0);
        auto* fln = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, fcat, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H)),
                             ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H));
        auto* fout = ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4 * H, proj_dim),
                              ggml_gelu_erf(ctx, ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4 * H, 4 * H), fln),
                                                          ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * H)))),
                              ggml_new_tensor_1d(ctx, GGML_TYPE_F32, proj_dim));

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_build_forward_expand(gf, fout);

        std::vector<VisionGraphSegment> segs;
        require(plan_vision_graph_segments(gf, segs), "grouped packed 16x graph failed to plan");
        require(segs.size() == 5u, "grouped packed 16x graph must produce 5 segments");
        require(segs[0].kind == VisionGraphSegment::Kind::VitStack && segs[0].vit.has_patch_embed, "seg[0] VitStack");
        require(segs[0].vit.layers[0].attn_chunk_lens == std::vector<uint32_t>({80, 64, 64}), "seg[0] chunk_lens");
        require(segs[1].kind == VisionGraphSegment::Kind::VisionResampler &&
                segs[1].resampler.window_size == 4u && segs[1].resampler.attn_mask == nullptr &&
                segs[1].resampler.num_queries == static_cast<uint32_t>(S_in), "seg[1] batched window W=4");
        require(segs[2].kind == VisionGraphSegment::Kind::VisionMlp, "seg[2] VisionMlp");
        require(segs[3].kind == VisionGraphSegment::Kind::VitStack && segs[3].vit.has_post_ln, "seg[3] VitStack");
        require(segs[3].vit.layers[0].attn_chunk_lens == std::vector<uint32_t>({20, 16, 16}), "seg[3] chunk_lens");
        require(segs[4].kind == VisionGraphSegment::Kind::VisionMlp, "seg[4] VisionMlp");

        size_t total_owned = 0;
        for (const auto& s : segs) total_owned += s.owned_nodes.size();
        const int n_nodes = ggml_graph_n_nodes(gf);
        require(total_owned == static_cast<size_t>(n_nodes), "100% of grouped packed nodes must be owned");

        // Also verify uniform multi-chunk Bg=3 single 4D FLASH_ATTN_EXT populates chunk_lens (no cross-chunk leak)
        auto* u_inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 192);
        auto* u_out = build_grouped_block(build_grouped_block(u_inp, {64, 64, 64}, 192), {64, 64, 64}, 192);
        ggml_cgraph* ugf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_build_forward_expand(ugf, u_out);
        MatchedVitGraph uvit;
        require(match_vision_vit_graph(ugf, uvit), "uniform Bg=3 grouped ViT failed to match");
        require(uvit.layers.size() == 2u &&
                uvit.layers[0].attn_chunk_lens == std::vector<uint32_t>({64, 64, 64}) &&
                uvit.layers[1].attn_chunk_lens == std::vector<uint32_t>({64, 64, 64}),
                "uniform Bg=3 must emit chunk_lens={64,64,64}");

        ggml_free(ctx);
        std::cout << "[PASS] plan_vision_graph_segments grouped packed 16x topology (" << n_nodes
                  << " nodes -> 5 segments, 0 fallback ops) + uniform Bg=3 chunk_lens check\n";
    }
}

void test_zyxt_4axis_mrope_parity() {
    // Verify 4-axis canvas M-RoPE (sections=[11, 11, 10, 0], n_dims=64, head_dim=256, freq_base=1e7)
    // in both IMROPE (interleaved) and MROPE (contiguous) modes, with permuted zyxt positions:
    //   slot 0 = z (frame/time axis, repeated 0 across spatial tokens)
    //   slot 1 = y (row coordinate)
    //   slot 2 = x (col coordinate)
    //   slot 3 = t (KV cache sequence position)
    constexpr uint32_t M = 12;
    constexpr uint32_t head_dim = 256;
    constexpr int32_t n_dims = 64;
    constexpr uint32_t half_d = n_dims / 2;

    std::vector<int32_t> pos(4u * M, 0);
    // Tokens 0..3: text tokens (t = 0..3, z=y=x=t)
    for (uint32_t m = 0; m < 4; ++m) {
        pos[0u * M + m] = static_cast<int32_t>(m);
        pos[1u * M + m] = static_cast<int32_t>(m);
        pos[2u * M + m] = static_cast<int32_t>(m);
        pos[3u * M + m] = static_cast<int32_t>(m);
    }
    // Tokens 4..11: 2x4 spatial canvas tokens at z=0, y=0..1, x=0..3, kv_t=4..11
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t m = 4u + i;
        pos[0u * M + m] = 0;                             // z (repeated!)
        pos[1u * M + m] = static_cast<int32_t>(i / 4u);  // y
        pos[2u * M + m] = static_cast<int32_t>(i % 4u);  // x
        pos[3u * M + m] = static_cast<int32_t>(m);       // t (KV pos)
    }

    for (int32_t mode : {static_cast<int32_t>(GGML_ROPE_TYPE_IMROPE),
                         static_cast<int32_t>(GGML_ROPE_TYPE_MROPE)}) {
        RopeOpSpec spec;
        spec.n_dims = n_dims;
        spec.mode = mode;
        spec.n_ctx_orig = 262144;
        spec.freq_base = 1e7f;
        spec.freq_scale = 1.0f;
        spec.ext_factor = 0.0f;
        spec.attn_factor = 1.0f;
        spec.beta_fast = 32.0f;
        spec.beta_slow = 1.0f;
        spec.sections[0] = 11;
        spec.sections[1] = 11;
        spec.sections[2] = 10;
        spec.sections[3] = 0;

        RopeFreqTable table;
        build_rope_freq_table(spec, nullptr, head_dim, table);
        require(table.valid && table.out_pairs == half_d, "RopeFreqTable valid & out_pairs=32");

        std::vector<float> cos_fast(static_cast<size_t>(M) * half_d);
        std::vector<float> sin_fast(static_cast<size_t>(M) * half_d);
        std::vector<float> cos_slow(static_cast<size_t>(M) * half_d);
        std::vector<float> sin_slow(static_cast<size_t>(M) * half_d);
        compute_ggml_rope_cos_sin_fast(table, pos.data(), M, cos_fast.data(), sin_fast.data());
        compute_ggml_rope_cos_sin(spec, pos.data(), nullptr, M, head_dim, cos_slow.data(), sin_slow.data());

        // Exact FP64 reference matching GGML ggml_mrope_cache_init
        const int sect_dims = spec.sections[0] + spec.sections[1] + spec.sections[2] + spec.sections[3];
        float max_err = 0.0f;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t p = 0; p < half_d; ++p) {
                const int i = static_cast<int>(p);
                int axis = 0;
                if (mode == GGML_ROPE_TYPE_IMROPE) {
                    const int i_mod = i % sect_dims;
                    if (i_mod % 3 == 1 && i_mod < 3 * spec.sections[1]) axis = 1;
                    else if (i_mod % 3 == 2 && i_mod < 3 * spec.sections[2]) axis = 2;
                    else axis = 0;
                } else {
                    const int i_mod = i % sect_dims;
                    if (i_mod < spec.sections[0]) axis = 0;
                    else if (i_mod < spec.sections[0] + spec.sections[1]) axis = 1;
                    else if (i_mod < spec.sections[0] + spec.sections[1] + spec.sections[2]) axis = 2;
                    else axis = 3;
                }
                const double theta = static_cast<double>(pos[static_cast<size_t>(axis) * M + m]) *
                                     std::pow(static_cast<double>(spec.freq_base),
                                              -2.0 * static_cast<double>(p) / static_cast<double>(n_dims));
                const float ref_c = static_cast<float>(std::cos(theta));
                const float ref_s = static_cast<float>(std::sin(theta));
                const size_t idx = static_cast<size_t>(m) * half_d + p;
                max_err = std::max(max_err, std::fabs(cos_fast[idx] - ref_c));
                max_err = std::max(max_err, std::fabs(sin_fast[idx] - ref_s));
                max_err = std::max(max_err, std::fabs(cos_slow[idx] - ref_c));
                max_err = std::max(max_err, std::fabs(sin_slow[idx] - ref_s));
            }
        }
        require(max_err < 1e-5f, "zyxt 4-axis M-RoPE cos/sin mismatch");
        std::cout << "[PASS] 4-axis zyxt M-RoPE parity (mode=" << mode << "): max_err=" << max_err << "\n";
    }
}

#endif // CV84X6_HAS_GGML_PLAN

} // namespace

std::vector<float> ref_global_vision_attention(const std::vector<float>& qkv,
                                               const std::vector<float>& cos_v,
                                               const std::vector<float>& sin_v,
                                               const std::vector<float>* qnw,
                                               const std::vector<float>* knw,
                                               uint32_t S, uint32_t n_heads, uint32_t D,
                                               bool apply_rope, float scale, float eps) {
    const uint32_t H = n_heads * D;
    const uint32_t half_d = D / 2u;
    std::vector<float> q(static_cast<size_t>(S) * H);
    std::vector<float> k(static_cast<size_t>(S) * H);
    std::vector<float> v(static_cast<size_t>(S) * H);
    auto apply_norm_and_rope = [&](std::vector<float>& dst, const std::vector<float>* nw, uint32_t col_off) {
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t h = 0; h < n_heads; ++h) {
                std::vector<double> tmp(D);
                for (uint32_t d = 0; d < D; ++d) {
                    tmp[d] = static_cast<double>(qkv[static_cast<size_t>(s) * (3u * H) + col_off + h * D + d]);
                }
                if (nw) {
                    double ms = 0.0;
                    for (uint32_t d = 0; d < D; ++d) ms += tmp[d] * tmp[d];
                    const double inv = 1.0 / std::sqrt(ms / static_cast<double>(D) + static_cast<double>(eps));
                    for (uint32_t d = 0; d < D; ++d) tmp[d] *= inv * static_cast<double>((*nw)[d]);
                }
                if (apply_rope) {
                    std::vector<double> rot(D);
                    for (uint32_t d = 0; d < half_d; ++d) {
                        const double c = static_cast<double>(cos_v[static_cast<size_t>(s) * half_d + d]);
                        const double sn = static_cast<double>(sin_v[static_cast<size_t>(s) * half_d + d]);
                        rot[d] = tmp[d] * c - tmp[d + half_d] * sn;
                        rot[d + half_d] = tmp[d + half_d] * c + tmp[d] * sn;
                    }
                    tmp.swap(rot);
                }
                for (uint32_t d = 0; d < D; ++d) {
                    dst[static_cast<size_t>(s) * H + h * D + d] = static_cast<float>(tmp[d]);
                }
            }
        }
    };
    apply_norm_and_rope(q, qnw, 0u);
    apply_norm_and_rope(k, knw, H);
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t c = 0; c < H; ++c) {
            v[static_cast<size_t>(s) * H + c] = qkv[static_cast<size_t>(s) * (3u * H) + 2u * H + c];
        }
    }
    return ref_window_attention(q, k, v, S, S, n_heads, D, scale);
}

void test_large_tile_vision_attention_g2_g3() {
    struct Case {
        const char* name;
        uint32_t S;
        uint32_t n_heads;
        uint32_t D;
        bool apply_rope;
        bool has_qk_norm;
    };
    const std::vector<Case> cases = {
        {"vis_attn_S300_D64_rope_tail", 300, 4, 64, true, false},
        {"vis_attn_S780_D64_Bq768_tail", 780, 4, 64, true, false},
        {"vis_attn_S270_D64_sep_qknorm_tags", 270, 4, 64, true, true},
        {"vis_attn_S140_D72_split_half_rope", 140, 4, 72, true, false},
    };
    for (const auto& tc : cases) {
        const uint32_t S = tc.S;
        const uint32_t H = tc.n_heads * tc.D;
        const uint32_t half_d = tc.D / 2u;
        const float scale = 1.0f / std::sqrt(static_cast<float>(tc.D));
        uint32_t s_pad = 0, b_kv = 0;
        plan_vision_attention_scratch(S, tc.D, s_pad, b_kv);

        std::mt19937 rng(0x56415454u ^ (S * 17u + tc.D * 3u));
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> qkv_f32(static_cast<size_t>(S) * 3u * H);
        for (float& x : qkv_f32) x = dist(rng);
        auto qkv_bf16 = to_bf16(qkv_f32);

        std::vector<float> cos_v(static_cast<size_t>(S) * half_d);
        std::vector<float> sin_v(static_cast<size_t>(S) * half_d);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t d = 0; d < half_d; ++d) {
                const float th = static_cast<float>(s) * 0.03f / static_cast<float>(d + 1u);
                cos_v[static_cast<size_t>(s) * half_d + d] = std::cos(th);
                sin_v[static_cast<size_t>(s) * half_d + d] = std::sin(th);
            }
        }
        std::vector<float> tmask(b_kv, 0.0f);
        const uint32_t rem = S % b_kv;
        if (rem != 0u) {
            for (uint32_t k = rem; k < b_kv; ++k) tmask[k] = -1e9f;
        }
        std::vector<float> qnw(tc.D, 1.0f), knw(tc.D, 1.0f);
        if (tc.has_qk_norm) {
            for (uint32_t d = 0; d < tc.D; ++d) {
                qnw[d] = 0.85f + 0.005f * static_cast<float>(d);
                knw[d] = 1.15f - 0.004f * static_cast<float>(d);
            }
        }

        auto ref = ref_global_vision_attention(
            from_bf16(qkv_bf16), cos_v, sin_v,
            tc.has_qk_norm ? &qnw : nullptr, tc.has_qk_norm ? &knw : nullptr,
            S, tc.n_heads, tc.D, tc.apply_rope, scale, 1e-6f);

        auto align4k = [](uint64_t b) { return (b + 4095ULL) & ~4095ULL; };
        uint64_t cur = 0;
        const uint64_t off_qkv = cur; cur += align4k(static_cast<uint64_t>(S) * 3u * H * 2ULL);
        const uint64_t off_k_rot = cur; cur += align4k(static_cast<uint64_t>(tc.n_heads) * s_pad * tc.D * 2ULL);
        const uint64_t off_v_pad = cur; cur += align4k(static_cast<uint64_t>(tc.n_heads) * s_pad * tc.D * 2ULL);
        const uint64_t off_out = cur; cur += align4k(static_cast<uint64_t>(S) * H * 2ULL);
        const uint64_t act_total = cur;

        uint64_t dcur = 0;
        const uint64_t off_cos = dcur; dcur += ((static_cast<uint64_t>(S) * half_d * 4ULL) + 255ULL) & ~255ULL;
        const uint64_t off_sin = dcur; dcur += ((static_cast<uint64_t>(S) * half_d * 4ULL) + 255ULL) & ~255ULL;
        const uint64_t off_tmask = dcur; dcur += ((static_cast<uint64_t>(b_kv) * 4ULL) + 255ULL) & ~255ULL;
        const uint64_t dyn_total = align4k(dcur);

        std::vector<uint16_t> out_4c;
        for (uint32_t nc : {4u, 2u, 1u}) {
            CoreTopology topo{0, nc};
            MultiCoreCmdBuffer cmd(topo);
            cmd.emit_all_cores_barrier(0x18);
            VisionAttentionConfig va;
            va.S = S;
            va.S_kv = S;
            va.n_heads = tc.n_heads;
            va.head_dim = tc.D;
            va.apply_rope = tc.apply_rope;
            va.attn_scale = scale;
            va.has_qk_norm = tc.has_qk_norm;
            va.rms_eps = 1e-6f;
            va.tag_act = 4;
            va.offset_qkv = off_qkv;
            va.offset_k_rot = off_k_rot;
            va.offset_v_pad = off_v_pad;
            va.offset_out = off_out;
            va.tag_rope_mask = 10;
            va.offset_rope_cos = off_cos;
            va.offset_rope_sin = off_sin;
            va.offset_tail_mask = off_tmask;
            if (tc.has_qk_norm) {
                va.tag_qk_norm_w = 14;
                va.tag_k_norm_w = 15;
                va.offset_q_norm_w = 64;
                va.offset_k_norm_w = 128;
            }
            va.emit_end_barrier = true;
            va.barrier_msg_id = 0x19;
            const uint32_t peak = emit_vision_attention_4core(cmd, va);
            require(peak > 0 && peak <= kLaneSize, "vision attention peak LMEM exceeds budget");
            cmd.finalize();

            auto vres = verify_cmd_buffer(cmd);
            if (!vres.ok) {
                std::cerr << "[FAIL] " << tc.name << " (" << nc << "c) G2 verify failed: "
                          << (vres.errors.empty() ? "unknown" : vres.errors.front()) << "\n";
                std::exit(1);
            }

            IsaEmulator emu;
            emu.alloc_region(4, static_cast<size_t>(act_total), true, /*poison_nan=*/true);
            emu.alloc_region(10, static_cast<size_t>(dyn_total), false, /*poison_nan=*/true);
            emu.write_region(4, off_qkv, qkv_bf16.data(), qkv_bf16.size() * sizeof(uint16_t));
            emu.write_region(10, off_cos, cos_v.data(), cos_v.size() * sizeof(float));
            emu.write_region(10, off_sin, sin_v.data(), sin_v.size() * sizeof(float));
            emu.write_region(10, off_tmask, tmask.data(), tmask.size() * sizeof(float));
            if (tc.has_qk_norm) {
                emu.alloc_region(14, 4096, false, /*poison_nan=*/true);
                emu.alloc_region(15, 4096, false, /*poison_nan=*/true);
                emu.write_region(14, 64, qnw.data(), qnw.size() * sizeof(float));
                emu.write_region(15, 128, knw.data(), knw.size() * sizeof(float));
            }
            auto eres = emu.execute(cmd, /*poison_lmem=*/true);
            if (!eres.ok) {
                std::cerr << "[FAIL] " << tc.name << " (" << nc << "c) G3 emu failed: " << eres.error << "\n";
                std::exit(1);
            }
            std::vector<uint16_t> got_bf16(static_cast<size_t>(S) * H);
            emu.read_region(4, off_out, got_bf16.data(), got_bf16.size() * sizeof(uint16_t));
            auto m = compare_f32(from_bf16(got_bf16), ref);
            if (!m.all_finite || m.cos < 0.9999 || m.max_abs > 0.02f) {
                std::cerr << "[FAIL] " << tc.name << " (" << nc << "c): finite=" << m.all_finite
                          << " cos=" << m.cos << " max_abs=" << m.max_abs << "\n";
                std::exit(1);
            }
            if (nc == 4u) {
                out_4c = got_bf16;
                std::cout << "[PASS] " << tc.name << " (peak_lmem=" << peak
                          << "): cos=" << m.cos << " max_abs=" << m.max_abs << "\n";
            } else {
                require(got_bf16 == out_4c, "1/2/4-core vision attention output mismatch");
            }
        }
    }
}

void test_chunked_block_diag_vision_attention_g2_g3() {
    struct Case {
        const char* name;
        std::vector<uint32_t> chunks;
        uint32_t n_heads;
        uint32_t n_kv_heads;
        uint32_t D;
        bool apply_rope;
        bool has_qk_norm;
    };
    const std::vector<Case> cases = {
        {"chunked_vis_attn_66_64_64_D64_nope", {66, 64, 64}, 4, 4, 64, false, false},
        {"chunked_vis_attn_136_128_128_D72_rope", {136, 128, 128}, 4, 4, 72, true, false},
        {"chunked_vis_attn_64x3_D64_gqa_qknorm", {64, 64, 64}, 8, 4, 64, true, true},
    };

    for (const auto& tc : cases) {
        uint32_t S = 0;
        for (uint32_t cl : tc.chunks) S += cl;
        const uint32_t H = tc.n_heads * tc.D;
        const uint32_t H_kv = tc.n_kv_heads * tc.D;
        const uint32_t gqa_ratio = tc.n_heads / tc.n_kv_heads;
        const uint32_t half_d = tc.D / 2u;
        const float scale = 1.0f / std::sqrt(static_cast<float>(tc.D));

        uint32_t max_pad = 0, b_kv = 0;
        std::vector<uint32_t> ut;
        plan_vision_attention_chunked_scratch(S, tc.chunks, tc.D, max_pad, b_kv, ut);

        std::mt19937 rng(0x43484B31u ^ (S * 31u + tc.D));
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> q_f32(static_cast<size_t>(S) * H);
        std::vector<float> k_f32(static_cast<size_t>(S) * H_kv);
        std::vector<float> v_f32(static_cast<size_t>(S) * H_kv);
        for (float& x : q_f32) x = dist(rng);
        for (float& x : k_f32) x = dist(rng);
        for (float& x : v_f32) x = dist(rng);
        auto q_bf16 = to_bf16(q_f32);
        auto k_bf16 = to_bf16(k_f32);
        auto v_bf16 = to_bf16(v_f32);

        std::vector<float> cos_v(static_cast<size_t>(S) * half_d);
        std::vector<float> sin_v(static_cast<size_t>(S) * half_d);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t d = 0; d < half_d; ++d) {
                const float th = static_cast<float>(s) * 0.025f / static_cast<float>(d + 1u);
                cos_v[static_cast<size_t>(s) * half_d + d] = std::cos(th);
                sin_v[static_cast<size_t>(s) * half_d + d] = std::sin(th);
            }
        }
        std::vector<float> qnw(tc.D, 1.0f), knw(tc.D, 1.0f);
        if (tc.has_qk_norm) {
            for (uint32_t d = 0; d < tc.D; ++d) {
                qnw[d] = 0.9f + 0.004f * static_cast<float>(d);
                knw[d] = 1.1f - 0.003f * static_cast<float>(d);
            }
        }

        // Exact block-diagonal CPU reference (each chunk attends strictly to itself)
        auto compute_chunked_ref = [&](const std::vector<float>& qv,
                                       const std::vector<float>& kv,
                                       const std::vector<float>& vv) {
            std::vector<float> out(static_cast<size_t>(S) * H, 0.0f);
            auto prep = [&](const std::vector<float>& in, uint32_t nh, const std::vector<float>* nw) {
                std::vector<float> r(in.size());
                for (uint32_t s = 0; s < S; ++s) {
                    for (uint32_t h = 0; h < nh; ++h) {
                        std::vector<double> tmp(tc.D);
                        for (uint32_t d = 0; d < tc.D; ++d) {
                            tmp[d] = static_cast<double>(in[static_cast<size_t>(s) * (nh * tc.D) + h * tc.D + d]);
                        }
                        if (nw) {
                            double ms = 0.0;
                            for (uint32_t d = 0; d < tc.D; ++d) ms += tmp[d] * tmp[d];
                            const double inv = 1.0 / std::sqrt(ms / static_cast<double>(tc.D) + 1e-6);
                            for (uint32_t d = 0; d < tc.D; ++d) tmp[d] *= inv * static_cast<double>((*nw)[d]);
                        }
                        if (tc.apply_rope) {
                            std::vector<double> rot(tc.D);
                            for (uint32_t d = 0; d < half_d; ++d) {
                                const double c = static_cast<double>(cos_v[static_cast<size_t>(s) * half_d + d]);
                                const double sn = static_cast<double>(sin_v[static_cast<size_t>(s) * half_d + d]);
                                rot[d] = tmp[d] * c - tmp[d + half_d] * sn;
                                rot[d + half_d] = tmp[d + half_d] * c + tmp[d] * sn;
                            }
                            tmp.swap(rot);
                        }
                        for (uint32_t d = 0; d < tc.D; ++d) {
                            r[static_cast<size_t>(s) * (nh * tc.D) + h * tc.D + d] = static_cast<float>(tmp[d]);
                        }
                    }
                }
                return r;
            };
            auto qp = prep(qv, tc.n_heads, tc.has_qk_norm ? &qnw : nullptr);
            auto kp = prep(kv, tc.n_kv_heads, tc.has_qk_norm ? &knw : nullptr);
            uint32_t off = 0;
            for (uint32_t L : tc.chunks) {
                for (uint32_t h = 0; h < tc.n_heads; ++h) {
                    const uint32_t kvh = h / gqa_ratio;
                    for (uint32_t qi = 0; qi < L; ++qi) {
                        std::vector<double> scores(L);
                        double mx = -1e30;
                        for (uint32_t ki = 0; ki < L; ++ki) {
                            double dot = 0.0;
                            for (uint32_t d = 0; d < tc.D; ++d) {
                                dot += static_cast<double>(qp[static_cast<size_t>(off + qi) * H + h * tc.D + d]) *
                                       static_cast<double>(kp[static_cast<size_t>(off + ki) * H_kv + kvh * tc.D + d]);
                            }
                            scores[ki] = dot * static_cast<double>(scale);
                            if (scores[ki] > mx) mx = scores[ki];
                        }
                        double denom = 0.0;
                        for (uint32_t ki = 0; ki < L; ++ki) {
                            scores[ki] = std::exp(scores[ki] - mx);
                            denom += scores[ki];
                        }
                        for (uint32_t d = 0; d < tc.D; ++d) {
                            double acc = 0.0;
                            for (uint32_t ki = 0; ki < L; ++ki) {
                                acc += (scores[ki] / denom) *
                                       static_cast<double>(vv[static_cast<size_t>(off + ki) * H_kv + kvh * tc.D + d]);
                            }
                            out[static_cast<size_t>(off + qi) * H + h * tc.D + d] = static_cast<float>(acc);
                        }
                    }
                }
                off += L;
            }
            return out;
        };

        auto ref = compute_chunked_ref(from_bf16(q_bf16), from_bf16(k_bf16), from_bf16(v_bf16));

        auto align4k = [](uint64_t b) { return (b + 4095ULL) & ~4095ULL; };
        uint64_t cur = 0;
        const uint64_t off_q = cur; cur += align4k(static_cast<uint64_t>(S) * H * 2ULL);
        const uint64_t off_k = cur; cur += align4k(static_cast<uint64_t>(S) * H_kv * 2ULL);
        const uint64_t off_v = cur; cur += align4k(static_cast<uint64_t>(S) * H_kv * 2ULL);
        const uint64_t off_k_rot = cur; cur += align4k(static_cast<uint64_t>(tc.n_heads) * max_pad * tc.D * 2ULL);
        const uint64_t off_v_pad = cur; cur += align4k(static_cast<uint64_t>(tc.n_heads) * max_pad * tc.D * 2ULL);
        const uint64_t off_out = cur; cur += align4k(static_cast<uint64_t>(S) * H * 2ULL);
        const uint64_t act_total = cur;

        const uint64_t tmask_slot_bytes = align_up(static_cast<uint64_t>(b_kv) * 4ULL, 256ULL);
        uint64_t dcur = 0;
        const uint64_t off_cos = dcur; dcur += ((static_cast<uint64_t>(S) * half_d * 4ULL) + 255ULL) & ~255ULL;
        const uint64_t off_sin = dcur; dcur += ((static_cast<uint64_t>(S) * half_d * 4ULL) + 255ULL) & ~255ULL;
        const uint64_t off_tmask = dcur;
        dcur += std::max<size_t>(1u, ut.size()) * tmask_slot_bytes;
        const uint64_t dyn_total = align4k(dcur);

        auto run_emu = [&](uint32_t nc, const std::vector<uint16_t>& kb, const std::vector<uint16_t>& vb,
                           uint32_t& out_peak) {
            CoreTopology topo{0, nc};
            MultiCoreCmdBuffer cmd(topo);
            cmd.emit_all_cores_barrier(0x18);
            VisionAttentionConfig va;
            va.S = S;
            va.S_kv = S;
            va.n_heads = tc.n_heads;
            va.n_kv_heads = tc.n_kv_heads;
            va.head_dim = tc.D;
            va.apply_rope = tc.apply_rope;
            va.qkv_planar = true;
            va.attn_scale = scale;
            va.has_qk_norm = tc.has_qk_norm;
            va.rms_eps = 1e-6f;
            va.tag_act = 4;
            va.offset_qkv = off_q;
            va.offset_k_in = off_k;
            va.offset_v_in = off_v;
            va.offset_k_rot = off_k_rot;
            va.offset_v_pad = off_v_pad;
            va.offset_out = off_out;
            va.tag_rope_mask = 10;
            va.offset_rope_cos = off_cos;
            va.offset_rope_sin = off_sin;
            va.offset_tail_mask = off_tmask;
            va.chunk_lens = tc.chunks;
            if (tc.has_qk_norm) {
                va.tag_qk_norm_w = 14;
                va.tag_k_norm_w = 15;
                va.offset_q_norm_w = 64;
                va.offset_k_norm_w = 128;
            }
            va.emit_end_barrier = true;
            va.barrier_msg_id = 0x19;
            out_peak = emit_vision_attention_4core(cmd, va);
            require(out_peak > 0 && out_peak <= kLaneSize, "chunked vision attention peak LMEM exceeds budget");
            cmd.finalize();

            auto vres = verify_cmd_buffer(cmd);
            require(vres.ok, (std::string(tc.name) + " G2 verify failed").c_str());

            IsaEmulator emu;
            emu.alloc_region(4, static_cast<size_t>(act_total), true, /*poison_nan=*/true);
            emu.alloc_region(10, static_cast<size_t>(dyn_total), false, /*poison_nan=*/true);
            emu.write_region(4, off_q, q_bf16.data(), q_bf16.size() * sizeof(uint16_t));
            emu.write_region(4, off_k, kb.data(), kb.size() * sizeof(uint16_t));
            emu.write_region(4, off_v, vb.data(), vb.size() * sizeof(uint16_t));
            emu.write_region(10, off_cos, cos_v.data(), cos_v.size() * sizeof(float));
            emu.write_region(10, off_sin, sin_v.data(), sin_v.size() * sizeof(float));
            for (size_t u = 0; u < ut.size(); ++u) {
                std::vector<float> tm(b_kv, 0.0f);
                for (uint32_t k = ut[u]; k < b_kv; ++k) tm[k] = -1e9f;
                emu.write_region(10, off_tmask + u * tmask_slot_bytes, tm.data(), tm.size() * sizeof(float));
            }
            if (tc.has_qk_norm) {
                emu.alloc_region(14, 4096, false, /*poison_nan=*/true);
                emu.alloc_region(15, 4096, false, /*poison_nan=*/true);
                emu.write_region(14, 64, qnw.data(), qnw.size() * sizeof(float));
                emu.write_region(15, 128, knw.data(), knw.size() * sizeof(float));
            }
            auto eres = emu.execute(cmd, /*poison_lmem=*/true);
            require(eres.ok, (std::string(tc.name) + " G3 emu failed: " + eres.error).c_str());
            std::vector<uint16_t> got_bf16(static_cast<size_t>(S) * H);
            emu.read_region(4, off_out, got_bf16.data(), got_bf16.size() * sizeof(uint16_t));
            return got_bf16;
        };

        std::vector<uint16_t> out_4c;
        uint32_t peak_4c = 0;
        for (uint32_t nc : {4u, 2u, 1u}) {
            uint32_t peak = 0;
            auto got = run_emu(nc, k_bf16, v_bf16, peak);
            auto m = compare_f32(from_bf16(got), ref);
            require(m.all_finite && m.cos >= 0.9999 && m.max_abs <= 0.02f,
                    (std::string(tc.name) + " accuracy mismatch").c_str());
            if (nc == 4u) {
                out_4c = got;
                peak_4c = peak;
            } else {
                require(got == out_4c, (std::string(tc.name) + " 1/2/4-core parity mismatch").c_str());
            }
        }

        // Negative cross-chunk isolation check: perturb chunk 1 K/V massively and verify chunks 0 & 2 are bit-exact
        auto k_pert = k_f32;
        auto v_pert = v_f32;
        const uint32_t c0 = tc.chunks[0];
        const uint32_t c1 = tc.chunks[1];
        for (uint32_t r = c0; r < c0 + c1; ++r) {
            for (uint32_t d = 0; d < H_kv; ++d) {
                k_pert[static_cast<size_t>(r) * H_kv + d] = (d % 2 == 0) ? 25.0f : -25.0f;
                v_pert[static_cast<size_t>(r) * H_kv + d] = (r % 2 == 0) ? 40.0f : -40.0f;
            }
        }
        uint32_t p_dummy = 0;
        auto got_pert = run_emu(4u, to_bf16(k_pert), to_bf16(v_pert), p_dummy);
        for (uint32_t r = 0; r < c0; ++r) {
            for (uint32_t d = 0; d < H; ++d) {
                const size_t idx = static_cast<size_t>(r) * H + d;
                require(got_pert[idx] == out_4c[idx], "cross-chunk leak into chunk 0!");
            }
        }
        for (uint32_t r = c0 + c1; r < S; ++r) {
            for (uint32_t d = 0; d < H; ++d) {
                const size_t idx = static_cast<size_t>(r) * H + d;
                require(got_pert[idx] == out_4c[idx], "cross-chunk leak into chunk 2!");
            }
        }
        std::cout << "[PASS] " << tc.name << " (peak_lmem=" << peak_4c
                  << ", unique_tails=" << ut.size() << "): 1/2/4-core bit-exact & 0 cross-chunk leak\n";
    }
}

int main() {
    test_window_attention_case("win_attn_S16_W4_H16_D72", 16, 4, 16, 72);
    test_window_attention_case("win_attn_S128_W4_H16_D72", 128, 4, 16, 72);
    test_window_attention_case("win_attn_S72_W4_H8_D64_tail", 72, 4, 8, 64);
    test_window_attention_case("win_attn_S24_W8_H8_D64", 24, 8, 8, 64);
    test_window_attention_case("win_attn_S16_W1_H4_D64", 16, 1, 4, 64);
    test_large_tile_vision_attention_g2_g3();
    test_chunked_block_diag_vision_attention_g2_g3();
#ifdef CV84X6_HAS_GGML_PLAN
    test_plan_dual_stage_16x_and_4x_vision_graphs();
    test_zyxt_4axis_mrope_parity();
#endif
    std::cout << "ALL VISION WINDOW & 4-AXIS M-ROPE TESTS PASSED\n";
    return 0;
}
