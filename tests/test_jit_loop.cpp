#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_loop.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_moe.hpp"
#ifdef CV84X6_HAS_GGML_PLAN
#include "cv84x6/ggml_graph_plan.hpp"
#include <ggml.h>
#endif
#include "isa_emulator.hpp"
#include "isa_verifier.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cv84x6;

namespace {

// Exact FP32 -> BF16 (round to nearest even)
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

std::vector<uint16_t> to_bf16_vec(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i]);
    return out;
}

std::vector<float> from_bf16_vec(const std::vector<uint16_t>& v) {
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
    if (got.size() != ref.size()) throw std::runtime_error("size mismatch");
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

void check_pass(const char* name, const Metrics& m, double min_cos, float max_abs) {
    if (!m.all_finite || m.cos < min_cos || m.max_abs > max_abs) {
        std::cerr << "[FAIL] " << name << ": finite=" << m.all_finite
                  << " cos=" << m.cos << " (min " << min_cos << ")"
                  << " max_abs=" << m.max_abs << " (max " << max_abs << ")\n";
        std::exit(1);
    }
    std::cout << "[PASS] " << name << ": cos=" << m.cos << " max_abs=" << m.max_abs << "\n";
}

// Reference E2M1 table (values * 2 as signed int, matching ggml_nvfp4)
constexpr int8_t kE2M1x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// Reference UE4M3 -> float (exact GGML ue4m3_to_fp32)
float ref_ue4m3(uint8_t x) {
    if (x == 0 || x == 0x7Fu || x == 0xFFu) return 0.0f;
    int exp = (x >> 3) & 0xFu;
    int man = x & 0x7u;
    if (exp == 0) return std::ldexp(static_cast<float>(man), -9);
    return std::ldexp(static_cast<float>(8 + man), exp - 10);
}

// Build synthetic GGML_TYPE_NVFP4 buffer [rows, cols] (cols % 64 == 0) + exact FP32 reference matrix
void make_synthetic_nvfp4(uint32_t rows, uint32_t cols, std::mt19937& rng,
                          std::vector<uint8_t>& raw_nvfp4, std::vector<float>& ref_w) {
    const uint32_t nb = cols / 64u;
    raw_nvfp4.assign(static_cast<size_t>(rows) * nb * 36u, 0);
    ref_w.assign(static_cast<size_t>(rows) * cols, 0.0f);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    // UE4M3 bytes in realistic weight-scale range [0x18..0x34] (~0.02..0.375)
    std::uniform_int_distribution<int> exp_dist(0x18, 0x34);

    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t* blk = raw_nvfp4.data() + (static_cast<size_t>(r) * nb + b) * 36u;
            uint8_t d[4];
            for (int sb = 0; sb < 4; ++sb) {
                d[sb] = static_cast<uint8_t>(exp_dist(rng));
                blk[sb] = d[sb];
            }
            for (int sb = 0; sb < 4; ++sb) {
                const float sc = ref_ue4m3(d[sb]) * 0.5f;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = static_cast<uint8_t>(nib_dist(rng));
                    const uint8_t hi = static_cast<uint8_t>(nib_dist(rng));
                    blk[4 + sb * 8 + j] = static_cast<uint8_t>(lo | (hi << 4));
                    ref_w[static_cast<size_t>(r) * cols + b * 64u + sb * 16u + j] =
                        static_cast<float>(kE2M1x2[lo]) * sc;
                    ref_w[static_cast<size_t>(r) * cols + b * 64u + sb * 16u + 8 + j] =
                        static_cast<float>(kE2M1x2[hi]) * sc;
                }
            }
        }
    }
}

void verify_and_exec(MultiCoreCmdBuffer& cmd, IsaEmulator& emu, const char* label) {
    cmd.finalize();
    auto rep = verify_cmd_buffer(cmd);
    if (!rep.ok) {
        std::cerr << "[FAIL] G2 verify " << label << ": " << rep.summary() << "\n";
        std::exit(1);
    }
    auto er = emu.execute(cmd, /*poison_lmem=*/true);
    if (!er.ok) {
        std::cerr << "[FAIL] G3 emu " << label << ": " << er.error << "\n";
        std::exit(1);
    }
}

// ============================================================================
// 1. Lossless NVFP4 (T40) Repack + Dq2MatMul across 1/2/4 cores
// ============================================================================
void test_nvfp4_repack_and_matmul() {
    std::mt19937 rng(42);
    const uint32_t M = 3, K = 128, N = 64;
    std::vector<uint8_t> raw;
    std::vector<float> ref_w;
    make_synthetic_nvfp4(N, K, rng, raw, ref_w);

    Dq2PackedWeight rw = repack_nvfp4_to_dq2_w4_g16(raw.data(), N, K);
    if (rw.weight_bits != 4 || rw.group_size != 16 || rw.sym_zp_bf16 != kSymZpMxfp4) {
        std::cerr << "[FAIL] NVFP4 Dq2PackedWeight metadata mismatch\n";
        std::exit(1);
    }

    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> x_f(M * K);
    for (auto& v : x_f) v = dist(rng);
    auto x_bf = to_bf16_vec(x_f);
    auto x_q = from_bf16_vec(x_bf);

    std::vector<float> ref_y(M * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(x_q[m * K + k]) * ref_w[n * K + k];
            ref_y[m * N + n] = static_cast<float>(acc);
        }
    }

    std::vector<uint16_t> first_out;
    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
        Dq2MatMulConfig cfg;
        cfg.M = M; cfg.K = K; cfg.N = N;
        cfg.group_size = rw.group_size;
        cfg.weight_bits = rw.weight_bits;
        cfg.sym_zp_bf16 = rw.sym_zp_bf16;
        cfg.tag_input = 4; cfg.offset_input = 0;
        cfg.tag_weight = 1; cfg.offset_weight = 0;
        cfg.tag_scale_zp = 2; cfg.offset_scale_zp = 0;
        cfg.tag_output = 4; cfg.offset_output = 4096;
        emit_dq2_matmul_4core(cmd, cfg);

        IsaEmulator emu;
        emu.alloc_region(1, rw.weights.size(), false, true);
        emu.write_region(1, 0, rw.weights.data(), rw.weights.size());
        emu.alloc_region(2, rw.scale_bf16.size() * 2, false, true);
        emu.write_region(2, 0, rw.scale_bf16.data(), rw.scale_bf16.size() * 2);
        emu.alloc_region(4, 16384, true, true);
        emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2);

        std::string lbl = "NVFP4_MatMul_" + std::to_string(nc) + "core";
        verify_and_exec(cmd, emu, lbl.c_str());

        std::vector<uint16_t> out_bf(M * N);
        emu.read_region(4, 4096, out_bf.data(), out_bf.size() * 2);
        auto got = from_bf16_vec(out_bf);
        check_pass(lbl.c_str(), compare_f32(got, ref_y), 0.9999, 0.25f);
        if (first_out.empty()) first_out = out_bf;
        else if (first_out != out_bf) {
            std::cerr << "[FAIL] " << lbl << ": core-count output mismatch!\n";
            std::exit(1);
        }
    }
}

// ============================================================================
// 2. Per-Head L2 Clip (+ scale + tau) & Unweighted RMSNorm across 1/2/4 cores
// ============================================================================
void test_l2_clip_and_rmsnorm() {
    std::mt19937 rng(101);
    const uint32_t M = 3, H = 8, D = 32;
    const float thresh = 5.0f;
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::uniform_real_distribution<float> sdist(0.5f, 1.5f);

    std::vector<float> x_f(M * H * D), sc_f(H * D), tau_f(M);
    for (auto& v : x_f) v = dist(rng);
    for (auto& v : sc_f) v = sdist(rng);
    for (auto& v : tau_f) v = sdist(rng);
    auto x_bf = to_bf16_vec(x_f);
    auto x_q = from_bf16_vec(x_bf);

    // Reference L2 clip
    std::vector<float> ref_clip(M * H * D);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t h = 0; h < H; ++h) {
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                float v = x_q[(m * H + h) * D + d] * sc_f[h * D + d];
                ss += static_cast<double>(v) * v;
            }
            float norm = std::sqrt(static_cast<float>(ss));
            float fac = (thresh / std::max(norm, thresh)) * tau_f[m];
            for (uint32_t d = 0; d < D; ++d) {
                ref_clip[(m * H + h) * D + d] = x_q[(m * H + h) * D + d] * sc_f[h * D + d] * fac;
            }
        }
    }

    // Reference unweighted per-head RMSNorm
    std::vector<float> ref_rms(M * H * D);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t h = 0; h < H; ++h) {
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                float v = x_q[(m * H + h) * D + d];
                ss += static_cast<double>(v) * v;
            }
            float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + 1e-6f);
            for (uint32_t d = 0; d < D; ++d) ref_rms[(m * H + h) * D + d] = x_q[(m * H + h) * D + d] * inv;
        }
    }

    std::vector<uint16_t> first_clip, first_rms;
    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
        L2ClipConfig c1;
        c1.M = M; c1.n_heads = H; c1.head_dim = D;
        c1.threshold = thresh; c1.has_scale = true; c1.has_tau = true;
        c1.tag_act = 4; c1.offset_in = 0; c1.offset_out = 4096;
        c1.tag_aux = 13; c1.offset_scale = 0;
        c1.tag_dyn = 10; c1.offset_tau = 0;
        c1.barrier_msg_id = 0x18;
        emit_l2_clip_4core(cmd, c1);

        L2ClipConfig c2;
        c2.M = M; c2.n_heads = H; c2.head_dim = D;
        c2.is_rms_norm = true; c2.rms_eps = 1e-6f;
        c2.tag_act = 4; c2.offset_in = 0; c2.offset_out = 8192;
        c2.barrier_msg_id = 0x19;
        emit_l2_clip_4core(cmd, c2);

        IsaEmulator emu;
        emu.alloc_region(4, 16384, true, true);
        emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2);
        emu.alloc_region(13, 4096, false, true);
        emu.write_region(13, 0, sc_f.data(), sc_f.size() * 4);
        emu.alloc_region(10, 1024, false, true);
        emu.write_region(10, 0, tau_f.data(), tau_f.size() * 4);

        std::string lbl = "L2Clip_RMS_" + std::to_string(nc) + "core";
        verify_and_exec(cmd, emu, lbl.c_str());

        std::vector<uint16_t> o1(M * H * D), o2(M * H * D);
        emu.read_region(4, 4096, o1.data(), o1.size() * 2);
        emu.read_region(4, 8192, o2.data(), o2.size() * 2);
        check_pass((lbl + "_clip").c_str(), compare_f32(from_bf16_vec(o1), ref_clip), 0.9999, 0.05f);
        check_pass((lbl + "_rms").c_str(), compare_f32(from_bf16_vec(o2), ref_rms), 0.9999, 0.05f);
        if (first_clip.empty()) { first_clip = o1; first_rms = o2; }
        else if (first_clip != o1 || first_rms != o2) {
            std::cerr << "[FAIL] " << lbl << ": core-count mismatch!\n";
            std::exit(1);
        }
    }
}

// ============================================================================
// 3. DepthMix (attn_res S=1, S=4 Q=1, and loop.msg_query S=3 Q=4)
// ============================================================================
void test_depth_mix() {
    std::mt19937 rng(202);
    const uint32_t M = 3, H = 64, S = 3, Q = 4;
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<std::vector<float>> states(S, std::vector<float>(M * H));
    std::vector<std::vector<uint16_t>> states_bf(S);
    std::vector<std::vector<float>> normed(S, std::vector<float>(M * H));
    for (uint32_t s = 0; s < S; ++s) {
        for (auto& v : states[s]) v = dist(rng);
        states_bf[s] = to_bf16_vec(states[s]);
        auto sq = from_bf16_vec(states_bf[s]);
        for (uint32_t m = 0; m < M; ++m) {
            double ss = 0.0;
            for (uint32_t d = 0; d < H; ++d) ss += static_cast<double>(sq[m * H + d]) * sq[m * H + d];
            float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + 1e-6f);
            for (uint32_t d = 0; d < H; ++d) normed[s][m * H + d] = sq[m * H + d] * inv;
        }
    }
    std::vector<float> queries(Q * H);
    for (auto& v : queries) v = dist(rng);
    const float sc = 1.0f / std::sqrt(static_cast<float>(H));

    // Reference multi-query mix (S=3, Q=4)
    std::vector<std::vector<float>> ref_out(Q, std::vector<float>(M * H, 0.0f));
    for (uint32_t q = 0; q < Q; ++q) {
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<float> logits(S);
            float mx = -1e30f;
            for (uint32_t s = 0; s < S; ++s) {
                double dot = 0.0;
                for (uint32_t d = 0; d < H; ++d) dot += static_cast<double>(normed[s][m * H + d]) * queries[q * H + d];
                logits[s] = static_cast<float>(dot) * sc;
                mx = std::max(mx, logits[s]);
            }
            float sum = 0.0f;
            for (uint32_t s = 0; s < S; ++s) { logits[s] = std::exp(logits[s] - mx); sum += logits[s]; }
            for (uint32_t s = 0; s < S; ++s) {
                float p = logits[s] / sum;
                for (uint32_t d = 0; d < H; ++d) ref_out[q][m * H + d] += p * normed[s][m * H + d];
            }
        }
    }

    std::vector<uint16_t> first_q0;
    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
        // Multi-query S=3, Q=4 + save_norm_state_idx=1
        DepthMixConfig cfg;
        cfg.M = M; cfg.hidden = H; cfg.n_states = S; cfg.n_queries = Q;
        cfg.tag_act = 4; cfg.tag_aux = 13; cfg.offset_query = 0;
        for (uint32_t s = 0; s < S; ++s) cfg.state_offsets[s] = s * 1024ULL;
        for (uint32_t q = 0; q < Q; ++q) cfg.out_offsets[q] = (4ULL + q) * 1024ULL;
        cfg.save_norm_state_idx = 1;
        cfg.save_norm_out_offset = 10ULL * 1024ULL;
        cfg.barrier_msg_id = 0x18;
        emit_depth_mix_4core(cmd, cfg);

        // Single-state S=1, Q=1 using pre-saved normed state
        DepthMixConfig cfg1;
        cfg1.M = M; cfg1.hidden = H; cfg1.n_states = 1; cfg1.n_queries = 1;
        cfg1.tag_act = 4; cfg1.tag_aux = 13; cfg1.offset_query = 0;
        cfg1.state_offsets[0] = 10ULL * 1024ULL;
        cfg1.state_is_normed[0] = true;
        cfg1.out_offsets[0] = 11ULL * 1024ULL;
        cfg1.barrier_msg_id = 0x19;
        emit_depth_mix_4core(cmd, cfg1);

        IsaEmulator emu;
        emu.alloc_region(4, 16384, true, true);
        for (uint32_t s = 0; s < S; ++s) {
            emu.write_region(4, s * 1024ULL, states_bf[s].data(), states_bf[s].size() * 2);
        }
        emu.alloc_region(13, 4096, false, true);
        emu.write_region(13, 0, queries.data(), queries.size() * 4);

        std::string lbl = "DepthMix_" + std::to_string(nc) + "core";
        verify_and_exec(cmd, emu, lbl.c_str());

        for (uint32_t q = 0; q < Q; ++q) {
            std::vector<uint16_t> out_bf(M * H);
            emu.read_region(4, (4ULL + q) * 1024ULL, out_bf.data(), out_bf.size() * 2);
            check_pass((lbl + "_q" + std::to_string(q)).c_str(),
                       compare_f32(from_bf16_vec(out_bf), ref_out[q]), 0.9999, 0.03f);
            if (q == 0) {
                if (first_q0.empty()) first_q0 = out_bf;
                else if (first_q0 != out_bf) {
                    std::cerr << "[FAIL] " << lbl << ": core-count mismatch!\n";
                    std::exit(1);
                }
            }
        }
        std::vector<uint16_t> s1_bf(M * H);
        emu.read_region(4, 11ULL * 1024ULL, s1_bf.data(), s1_bf.size() * 2);
        check_pass((lbl + "_S1").c_str(), compare_f32(from_bf16_vec(s1_bf), normed[1]), 0.9999, 0.03f);
    }
}

// ============================================================================
// 4. LoopControlBlend across 1/2/4 cores
// ============================================================================
void test_loop_control_blend() {
    std::mt19937 rng(303);
    const uint32_t M = 5, H = 128;
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    auto gen = [&]() { std::vector<float> v(M * H); for (auto& x : v) x = dist(rng); return v; };
    auto cur_bf = to_bf16_vec(gen()), msg_bf = to_bf16_vec(gen());
    auto g_bf = to_bf16_vec(gen()), f_bf = to_bf16_vec(gen());
    auto cur_q = from_bf16_vec(cur_bf), msg_q = from_bf16_vec(msg_bf);
    auto g_q = from_bf16_vec(g_bf), f_q = from_bf16_vec(f_bf);

    std::vector<float> ref(M * H);
    for (size_t i = 0; i < M * H; ++i) {
        ref[i] = (1.0f - std::tanh(f_q[i])) * cur_q[i] + std::tanh(g_q[i]) * msg_q[i];
    }

    std::vector<uint16_t> first_out;
    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
        LoopControlBlendConfig cfg;
        cfg.M = M; cfg.hidden = H;
        cfg.tag_act = 4;
        cfg.offset_cur = 0; cfg.offset_msg = 2048;
        cfg.offset_gain_pre = 4096; cfg.offset_forget_pre = 6144;
        cfg.offset_out = 8192;
        emit_loop_control_blend_4core(cmd, cfg);

        IsaEmulator emu;
        emu.alloc_region(4, 16384, true, true);
        emu.write_region(4, 0, cur_bf.data(), cur_bf.size() * 2);
        emu.write_region(4, 2048, msg_bf.data(), msg_bf.size() * 2);
        emu.write_region(4, 4096, g_bf.data(), g_bf.size() * 2);
        emu.write_region(4, 6144, f_bf.data(), f_bf.size() * 2);

        std::string lbl = "LoopCtrlBlend_" + std::to_string(nc) + "core";
        verify_and_exec(cmd, emu, lbl.c_str());

        std::vector<uint16_t> out_bf(M * H);
        emu.read_region(4, 8192, out_bf.data(), out_bf.size() * 2);
        check_pass(lbl.c_str(), compare_f32(from_bf16_vec(out_bf), ref), 0.9999, 0.06f);
        if (first_out.empty()) first_out = out_bf;
        else if (first_out != out_bf) {
            std::cerr << "[FAIL] " << lbl << ": core-count mismatch!\n";
            std::exit(1);
        }
    }
}

// ============================================================================
// 5. Residual Causal ShortConv (static + dynamic per-head taps + state carry)
// ============================================================================
void test_residual_shortconv() {
    std::mt19937 rng(404);
    const uint32_t C = 128, K = 4, d_conv = 3, n_heads = 4, M1 = 3, M2 = 2;
    const uint32_t M_tot = M1 + M2;
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> x_all(M_tot * C), w_conv(K * C), dyn_all(M_tot * n_heads * K), init_st(d_conv * C);
    for (auto& v : x_all) v = dist(rng);
    for (auto& v : w_conv) v = dist(rng) * 0.5f;
    for (auto& v : dyn_all) v = dist(rng) * 0.5f;
    for (auto& v : init_st) v = dist(rng);

    auto x_bf = to_bf16_vec(x_all), dyn_bf = to_bf16_vec(dyn_all);
    auto x_q = from_bf16_vec(x_bf), dyn_q = from_bf16_vec(dyn_bf);

    // Exact CPU reference over M_tot tokens with dynamic taps
    std::vector<float> win((d_conv + M_tot) * C);
    std::copy(init_st.begin(), init_st.end(), win.begin());
    std::copy(x_q.begin(), x_q.end(), win.begin() + d_conv * C);
    const float sc_dyn = 1.0f / std::sqrt(static_cast<float>(2u * K + 1u));
    const uint32_t head_ch = C / n_heads;
    std::vector<float> ref_y(M_tot * C, 0.0f);
    for (uint32_t t = 0; t < M_tot; ++t) {
        for (uint32_t ch = 0; ch < C; ++ch) {
            const uint32_t h = ch / head_ch;
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += win[(t + k) * C + ch] * w_conv[k * C + ch];
            for (uint32_t lag = 0; lag < K; ++lag) {
                acc += win[(t + (K - 1u - lag)) * C + ch] * dyn_q[(t * n_heads + h) * K + lag];
            }
            ref_y[t * C + ch] = (win[(t + d_conv) * C + ch] + acc) * sc_dyn;
        }
    }
    std::vector<float> ref_final_st(win.begin() + M_tot * C, win.end());

    std::vector<uint16_t> first_out;
    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
        // Run chunk 1 (M1=3) then chunk 2 (M2=2) sharing persistent conv state in tag 14
        ResidualShortConvConfig c1;
        c1.channels = C; c1.conv_kernel = K; c1.n_seqs = 1; c1.n_seq_tokens = M1;
        c1.has_state = true; c1.has_dynamic = true; c1.n_dyn_heads = n_heads;
        c1.tag_act = 4; c1.offset_in = 0; c1.offset_dynamic = 4096; c1.offset_out = 8192;
        c1.tag_aux = 13; c1.offset_conv_w = 0;
        c1.tag_conv_state = 14; c1.offset_conv_state = 0; c1.conv_state_slot_stride = d_conv * C * 4;
        c1.barrier_msg_id = 0x18;
        emit_residual_shortconv_4core(cmd, c1);

        ResidualShortConvConfig c2 = c1;
        c2.n_seq_tokens = M2;
        c2.offset_in = M1 * C * 2;
        c2.offset_dynamic = 4096 + M1 * n_heads * K * 2;
        c2.offset_out = 8192 + M1 * C * 2;
        c2.barrier_msg_id = 0x19;
        emit_residual_shortconv_4core(cmd, c2);

        IsaEmulator emu;
        emu.alloc_region(4, 16384, true, true);
        emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2);
        emu.write_region(4, 4096, dyn_bf.data(), dyn_bf.size() * 2);
        emu.alloc_region(13, 4096, false, true);
        emu.write_region(13, 0, w_conv.data(), w_conv.size() * 4);
        emu.alloc_region(14, 4096, true, true);
        emu.write_region(14, 0, init_st.data(), init_st.size() * 4);

        std::string lbl = "ShortConvDyn_" + std::to_string(nc) + "core";
        verify_and_exec(cmd, emu, lbl.c_str());

        std::vector<uint16_t> out_bf(M_tot * C);
        emu.read_region(4, 8192, out_bf.data(), out_bf.size() * 2);
        std::vector<float> got_st(d_conv * C);
        emu.read_region(14, 0, got_st.data(), got_st.size() * 4);

        check_pass((lbl + "_y").c_str(), compare_f32(from_bf16_vec(out_bf), ref_y), 0.9999, 0.04f);
        check_pass((lbl + "_state").c_str(), compare_f32(got_st, ref_final_st), 0.99999, 0.01f);
        if (first_out.empty()) first_out = out_bf;
        else if (first_out != out_bf) {
            std::cerr << "[FAIL] " << lbl << ": core-count mismatch!\n";
            std::exit(1);
        }
    }
}

void test_residual_shortconv_dyn_stride_and_precheck() {
    // 1. Negative validation: invalid dyn_stride and invalid core/head divisibility must throw
    //    std::invalid_argument BEFORE emitting any BDC or GDMA descriptors.
    {
        auto expect_reject = [](uint32_t nc, const ResidualShortConvConfig& bad, const char* label) {
            std::string pre_err;
            if (validate_residual_shortconv_config(bad, nc, &pre_err) || pre_err.empty()) {
                std::cerr << "[FAIL] " << label << ": validate_residual_shortconv_config did not reject\n";
                std::exit(1);
            }
            // Simulate pre-populated KV/conv state and verify zero bytes are modified on rejection
            const std::vector<uint8_t> sentinel_state(4096u, 0xA5u);
            IsaEmulator emu;
            emu.alloc_region(14u, sentinel_state.size(), true, true);
            emu.write_region(14u, 0u, sentinel_state.data(), sentinel_state.size());

            MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
            bool threw = false;
            try {
                emit_residual_shortconv_4core(cmd, bad);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) {
                std::cerr << "[FAIL] " << label << ": expected std::invalid_argument\n";
                std::exit(1);
            }
            for (uint32_t c = 0; c < nc; ++c) {
                if (cmd.core(c).bdc_cmd_count() != 0 || cmd.core(c).gdma_cmd_count() != 0) {
                    std::cerr << "[FAIL] " << label << ": emitted commands before rejecting!\n";
                    std::exit(1);
                }
            }
            std::vector<uint8_t> after_state(sentinel_state.size(), 0u);
            emu.read_region(14u, 0u, after_state.data(), after_state.size());
            if (after_state != sentinel_state) {
                std::cerr << "[FAIL] " << label << ": state bytes modified after pre-check rejection!\n";
                std::exit(1);
            }
            std::cout << "[PASS] " << label << "\n";
        };

        // 2 dynamic heads on 4 cores (non-divisible core layout)
        ResidualShortConvConfig bad_cores;
        bad_cores.channels = 256;
        bad_cores.conv_kernel = 4;
        bad_cores.n_seqs = 1;
        bad_cores.n_seq_tokens = 4;
        bad_cores.has_dynamic = true;
        bad_cores.n_dyn_heads = 2;
        bad_cores.dyn_stride = 16;
        expect_reject(4u, bad_cores, "ShortConv_Reject_2DynHeads_4Core");

        // dyn_stride explicitly non-zero but smaller than n_dyn_heads * K
        ResidualShortConvConfig bad_stride = bad_cores;
        bad_stride.dyn_stride = 7; // < 2 * 4 = 8
        expect_reject(2u, bad_stride, "ShortConv_Reject_SmallDynStride");

        // Per-head channels not multiple of 16
        ResidualShortConvConfig bad_hch = bad_cores;
        bad_hch.channels = 64;
        bad_hch.n_dyn_heads = 8;
        bad_hch.dyn_stride = 32;
        expect_reject(4u, bad_hch, "ShortConv_Reject_UnalignedHeadCh");
    }

    // 2. Positive padded dyn_stride regression: widths 8 (2x4), 12 (4x3), 16 (4x4) with
    //    multi-sequence multi-token inputs (n_seqs=2, n_seq_tokens=4 -> M=8), poisoned padding
    //    columns, GDMA descriptor decoding assertions, and exact CPU reference comparison.
    struct StrideCase {
        const char* name;
        uint32_t C;
        uint32_t n_heads;
        uint32_t K;
        uint32_t dyn_stride;
        std::vector<uint32_t> cores;
    };
    const std::vector<StrideCase> cases = {
        {"Width8_2x4_Stride16",  128u, 2u, 4u, 16u, {1u, 2u}},
        {"Width12_4x3_Stride16", 256u, 4u, 3u, 16u, {1u, 2u, 4u}},
        {"Width16_4x4_Stride16", 256u, 4u, 4u, 16u, {1u, 2u, 4u}},
        {"Width8_2x4_Compact0",  128u, 2u, 4u,  0u, {1u, 2u}},
    };

    std::mt19937 rng(4042);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    for (const auto& tc : cases) {
        const uint32_t n_seqs = 2u;
        const uint32_t n_toks = 4u;
        const uint32_t M = n_seqs * n_toks;
        const uint32_t C = tc.C;
        const uint32_t K = tc.K;
        const uint32_t d_conv = K - 1u;
        const uint32_t dyn_w = tc.n_heads * K;
        const uint32_t eff_stride = (tc.dyn_stride != 0u) ? tc.dyn_stride : dyn_w;

        std::vector<float> x_all(M * C), w_conv(K * C), init_st(n_seqs * d_conv * C);
        std::vector<float> dyn_padded(M * eff_stride, 0.0f);
        for (auto& v : x_all) v = dist(rng);
        for (auto& v : w_conv) v = dist(rng) * 0.4f;
        for (auto& v : init_st) v = dist(rng) * 0.5f;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t j = 0; j < dyn_w; ++j) {
                dyn_padded[m * eff_stride + j] = dist(rng) * 0.4f;
            }
            // Poison padded tail columns so any compact-stride misread immediately fails!
            for (uint32_t j = dyn_w; j < eff_stride; ++j) {
                dyn_padded[m * eff_stride + j] = (j & 1u) ? -777.0f : 999.0f;
            }
        }

        auto x_bf = to_bf16_vec(x_all);
        auto dyn_bf = to_bf16_vec(dyn_padded);
        auto x_q = from_bf16_vec(x_bf);
        auto dyn_q = from_bf16_vec(dyn_bf);

        const float sc_dyn = 1.0f / std::sqrt(static_cast<float>(2u * K + 1u));
        const uint32_t head_ch = C / tc.n_heads;
        std::vector<float> ref_y(M * C, 0.0f);
        std::vector<float> ref_final_st(n_seqs * d_conv * C, 0.0f);
        for (uint32_t s = 0; s < n_seqs; ++s) {
            std::vector<float> win((d_conv + n_toks) * C);
            std::copy(init_st.begin() + s * d_conv * C,
                      init_st.begin() + (s + 1u) * d_conv * C, win.begin());
            std::copy(x_q.begin() + s * n_toks * C,
                      x_q.begin() + (s + 1u) * n_toks * C, win.begin() + d_conv * C);
            for (uint32_t t = 0; t < n_toks; ++t) {
                const uint32_t m_abs = s * n_toks + t;
                for (uint32_t ch = 0; ch < C; ++ch) {
                    const uint32_t h = ch / head_ch;
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) acc += win[(t + k) * C + ch] * w_conv[k * C + ch];
                    for (uint32_t lag = 0; lag < K; ++lag) {
                        acc += win[(t + (K - 1u - lag)) * C + ch] *
                               dyn_q[m_abs * eff_stride + h * K + lag];
                    }
                    ref_y[m_abs * C + ch] = (win[(t + d_conv) * C + ch] + acc) * sc_dyn;
                }
            }
            std::copy(win.begin() + n_toks * C, win.end(),
                      ref_final_st.begin() + s * d_conv * C);
        }

        const uint64_t off_in = 0;
        const uint64_t off_dyn = align_up_sz(x_bf.size() * 2u, 256u);
        const uint64_t off_out = align_up_sz(off_dyn + dyn_bf.size() * 2u, 256u);
        const uint64_t act_total = align_up_sz(off_out + M * C * 2u, 256u);
        const uint64_t state_slot_stride = static_cast<uint64_t>(d_conv) * C * 4ULL;

        std::vector<uint16_t> first_out;
        for (uint32_t nc : tc.cores) {
            MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
            ResidualShortConvConfig cc;
            cc.channels = C;
            cc.conv_kernel = K;
            cc.n_seqs = n_seqs;
            cc.n_seq_tokens = n_toks;
            cc.has_state = true;
            cc.has_dynamic = true;
            cc.n_dyn_heads = tc.n_heads;
            cc.dyn_stride = tc.dyn_stride;
            cc.tag_act = 4;
            cc.offset_in = off_in;
            cc.offset_dynamic = off_dyn;
            cc.offset_out = off_out;
            cc.tag_aux = 13;
            cc.offset_conv_w = 0;
            cc.tag_conv_state = 14;
            cc.offset_conv_state = 0;
            cc.conv_state_slot_stride = state_slot_stride;
            cc.barrier_msg_id = 0x18;
            emit_residual_shortconv_4core(cmd, cc);

            IsaEmulator emu;
            emu.alloc_region(4, act_total + 4096u, true, true);
            emu.write_region(4, off_in, x_bf.data(), x_bf.size() * 2u);
            emu.write_region(4, off_dyn, dyn_bf.data(), dyn_bf.size() * 2u);
            emu.alloc_region(13, align_up_sz(w_conv.size() * 4u, 256u), false, true);
            emu.write_region(13, 0, w_conv.data(), w_conv.size() * 4u);
            emu.alloc_region(14, align_up_sz(init_st.size() * 4u, 256u), true, true);
            emu.write_region(14, 0, init_st.data(), init_st.size() * 4u);

            std::string lbl = std::string("ShortConvDynStride_") + tc.name + "_" + std::to_string(nc) + "c";
            verify_and_exec(cmd, emu, lbl.c_str());

            // Decode GDMA streams on every core and verify exact dynamic-tap source offsets
            const uint32_t heads_per_core = tc.n_heads / nc;
            for (uint32_t core = 0; core < nc; ++core) {
                std::vector<DecodedGdma> gcmds;
                std::string derr;
                if (!decode_gdma_stream(cmd.core(core).gdma_data(), cmd.core(core).gdma_size(), gcmds, &derr)) {
                    std::cerr << "[FAIL] " << lbl << " decode core " << core << ": " << derr << "\n";
                    std::exit(1);
                }
                std::vector<uint64_t> dyn_src_offs;
                for (const auto& gd : gcmds) {
                    if (gd.kind != GdmaKind::Tensor) continue;
                    const auto& d = gd.tensor;
                    if (extract_tag(d.src_addr) == cc.tag_act &&
                        extract_tag(d.dst_addr) == kTagLocalMem &&
                        d.src_csize == 1u && d.src_wsize == K) {
                        const uint64_t off = extract_offset(d.src_addr);
                        if (off >= off_dyn && off < off_out) {
                            const uint32_t nsz = std::max<uint32_t>(1u, d.src_nsize);
                            const uint64_t nstr = d.stride_enable ? static_cast<uint64_t>(d.src_nstride) : static_cast<uint64_t>(K);
                            for (uint32_t ni = 0; ni < nsz; ++ni) {
                                dyn_src_offs.push_back(off + ni * nstr * 2ULL);
                            }
                        }
                    }
                }
                std::vector<uint64_t> expected_offs;
                expected_offs.reserve(heads_per_core * M);
                for (uint32_t hs = 0; hs < heads_per_core; ++hs) {
                    const uint32_t head_abs = core * heads_per_core + hs;
                    for (uint32_t s = 0; s < n_seqs; ++s) {
                        for (uint32_t t = 0; t < n_toks; ++t) {
                            const uint32_t m_abs = s * n_toks + t;
                            expected_offs.push_back(
                                off_dyn + (static_cast<uint64_t>(m_abs) * eff_stride +
                                           static_cast<uint64_t>(head_abs) * K) * 2ULL);
                        }
                    }
                }
                if (dyn_src_offs != expected_offs) {
                    std::cerr << "[FAIL] " << lbl << " core " << core
                              << ": decoded dyn_tap GDMA offsets mismatch! got=" << dyn_src_offs.size()
                              << " expected=" << expected_offs.size() << "\n";
                    if (!dyn_src_offs.empty() && !expected_offs.empty()) {
                        for (size_t i = 0; i < std::min(dyn_src_offs.size(), expected_offs.size()); ++i) {
                            if (dyn_src_offs[i] != expected_offs[i]) {
                                std::cerr << "  first diff at idx=" << i
                                          << " got=" << dyn_src_offs[i]
                                          << " expected=" << expected_offs[i] << "\n";
                                break;
                            }
                        }
                    }
                    std::exit(1);
                }
            }

            std::vector<uint16_t> out_bf(M * C);
            emu.read_region(4, off_out, out_bf.data(), out_bf.size() * 2u);
            std::vector<float> got_st(n_seqs * d_conv * C);
            emu.read_region(14, 0, got_st.data(), got_st.size() * 4u);

            check_pass((lbl + "_y").c_str(), compare_f32(from_bf16_vec(out_bf), ref_y), 0.9999, 0.04f);
            check_pass((lbl + "_state").c_str(), compare_f32(got_st, ref_final_st), 0.99999, 0.01f);
            if (first_out.empty()) first_out = out_bf;
            else if (first_out != out_bf) {
                std::cerr << "[FAIL] " << lbl << ": core-count mismatch!\n";
                std::exit(1);
            }
        }
    }
}

// ============================================================================
// 6. NoPE GQA RelBias FlashAttention + Zero Sink + Sigmoid Gate (multi-block)
// ============================================================================
void test_rel_bias_fa() {
    std::mt19937 rng(505);
    const uint32_t M = 3, Hq = 8, Hkv = 4, D = 32, R = 16;
    const uint32_t kv_bucket = 128, max_seq = 128, rel_bins = 129;
    const uint32_t past = 70; // spans across 2 B_kv=64 blocks!
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    auto gen = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = dist(rng); return v; };
    auto q_bf = to_bf16_vec(gen(M * Hq * D));
    auto k_bf = to_bf16_vec(gen(M * Hkv * D));
    auto v_bf = to_bf16_vec(gen(M * Hkv * D));
    auto r_bf = to_bf16_vec(gen(M * Hq * R));
    auto sink_bf = to_bf16_vec(gen(M * Hq));
    auto gate_bf = to_bf16_vec(gen(M * Hq * D));
    auto rb_tbl_bf = to_bf16_vec(gen(rel_bins * R));
    // Zero out the sentinel last bin
    for (uint32_t r = 0; r < R; ++r) rb_tbl_bf[(rel_bins - 1) * R + r] = 0;

    // Pre-populated KV cache [Hkv, max_seq, D]
    auto kv_k_bf = to_bf16_vec(gen(Hkv * max_seq * D));
    auto kv_v_bf = to_bf16_vec(gen(Hkv * max_seq * D));

    // Causal mask & relative bias indices [M, kv_bucket]
    std::vector<float> mask(M * kv_bucket, -1e9f);
    std::vector<uint32_t> bias_idxs(M * kv_bucket, rel_bins - 1);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t q_pos = past + m;
        for (uint32_t p = 0; p <= q_pos; ++p) {
            mask[m * kv_bucket + p] = 0.0f;
            bias_idxs[m * kv_bucket + p] = std::min<uint32_t>(q_pos - p, rel_bins - 2);
        }
    }

    // Build expected KV after write
    auto kv_k_ref = kv_k_bf;
    auto kv_v_ref = kv_v_bf;
    for (uint32_t kh = 0; kh < Hkv; ++kh) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t d = 0; d < D; ++d) {
                kv_k_ref[(kh * max_seq + past + m) * D + d] = k_bf[(m * Hkv + kh) * D + d];
                kv_v_ref[(kh * max_seq + past + m) * D + d] = v_bf[(m * Hkv + kh) * D + d];
            }
        }
    }

    auto q_f = from_bf16_vec(q_bf), r_f = from_bf16_vec(r_bf), sink_f = from_bf16_vec(sink_bf);
    auto gate_f = from_bf16_vec(gate_bf), rb_f = from_bf16_vec(rb_tbl_bf);
    auto kv_kf = from_bf16_vec(kv_k_ref), kv_vf = from_bf16_vec(kv_v_ref);
    const float sc = 1.0f / std::sqrt(static_cast<float>(D));
    const uint32_t gqa = Hq / Hkv;

    std::vector<float> ref_out(M * Hq * D, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t qh = 0; qh < Hq; ++qh) {
            const uint32_t kh = qh / gqa;
            std::vector<float> logits(kv_bucket);
            float mx = 0.0f; // zero sink logit = 0.0f!
            for (uint32_t p = 0; p < kv_bucket; ++p) {
                double qk = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    qk += static_cast<double>(q_f[(m * Hq + qh) * D + d]) * kv_kf[(kh * max_seq + p) * D + d];
                }
                double rb = 0.0;
                const uint32_t bidx = bias_idxs[m * kv_bucket + p];
                for (uint32_t r = 0; r < R; ++r) {
                    rb += static_cast<double>(r_f[(m * Hq + qh) * R + r]) * rb_f[bidx * R + r];
                }
                logits[p] = static_cast<float>(qk) * sc + mask[m * kv_bucket + p] +
                            static_cast<float>(rb) - sink_f[m * Hq + qh];
                mx = std::max(mx, logits[p]);
            }
            double sum = std::exp(0.0 - mx); // zero sink exp(0 - mx)
            std::vector<float> probs(kv_bucket);
            for (uint32_t p = 0; p < kv_bucket; ++p) {
                probs[p] = std::exp(logits[p] - mx);
                sum += probs[p];
            }
            for (uint32_t d = 0; d < D; ++d) {
                double o = 0.0;
                for (uint32_t p = 0; p < kv_bucket; ++p) {
                    o += (probs[p] / sum) * kv_vf[(kh * max_seq + p) * D + d];
                }
                float g = gate_f[(m * Hq + qh) * D + d];
                float sig = 1.0f / (1.0f + std::exp(-g));
                ref_out[(m * Hq + qh) * D + d] = static_cast<float>(o) * sig;
            }
        }
    }

    for (bool hoist : {false, true}) {
        std::vector<uint16_t> first_out;
        for (uint32_t nc : {1u, 2u, 4u}) {
            MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
            RelBiasFaConfig cfg;
            cfg.M = M; cfg.n_streams = 1;
            cfg.kv_bucket = kv_bucket; cfg.max_seq = max_seq;
            cfg.n_heads = Hq; cfg.n_kv_heads = Hkv; cfg.head_dim = D;
            cfg.n_rel = R; cfg.rel_bins = rel_bins;
            cfg.has_zero_sink = true; cfg.has_output_gate = true;
            cfg.write_kv_cache = true;
            cfg.kv_write_runs.push_back(KvWriteRun{0, M, past});
            cfg.tag_act = 4;
            cfg.offset_q = 0;
            cfg.offset_k = 4096;
            cfg.offset_v = 8192;
            cfg.offset_r = 12288;
            cfg.offset_sink_proj = 16384;
            cfg.offset_attn_gate = 20480;
            cfg.offset_out = 24576;
            if (hoist) {
                cfg.offset_rel_tbl_scratch = 32768;
                cfg.rel_tbl_core_stride_b = 4096;
            }
            cfg.tag_aux = 13; cfg.offset_rel_bias_bf16 = 0;
            cfg.tag_kv_k_read = 5; cfg.tag_kv_v_read = 6;
            cfg.tag_kv_k_write = 5; cfg.tag_kv_v_write = 6;
            cfg.tag_dyn = 10; cfg.offset_attn_mask = 0; cfg.offset_bias_idxs = 4096;
            emit_rel_bias_fa_4core(cmd, cfg);

            IsaEmulator emu;
            emu.alloc_region(4, 65536, true, true);
            emu.write_region(4, 0, q_bf.data(), q_bf.size() * 2);
            emu.write_region(4, 4096, k_bf.data(), k_bf.size() * 2);
            emu.write_region(4, 8192, v_bf.data(), v_bf.size() * 2);
            emu.write_region(4, 12288, r_bf.data(), r_bf.size() * 2);
            emu.write_region(4, 16384, sink_bf.data(), sink_bf.size() * 2);
            emu.write_region(4, 20480, gate_bf.data(), gate_bf.size() * 2);
            emu.alloc_region(13, 8192, false, true);
            emu.write_region(13, 0, rb_tbl_bf.data(), rb_tbl_bf.size() * 2);
            emu.alloc_region(5, kv_k_bf.size() * 2, true, true);
            emu.write_region(5, 0, kv_k_bf.data(), kv_k_bf.size() * 2);
            emu.alloc_region(6, kv_v_bf.size() * 2, true, true);
            emu.write_region(6, 0, kv_v_bf.data(), kv_v_bf.size() * 2);
            emu.alloc_region(10, 8192, false, true);
            emu.write_region(10, 0, mask.data(), mask.size() * 4);
            emu.write_region(10, 4096, bias_idxs.data(), bias_idxs.size() * 4);

            std::string lbl = std::string(hoist ? "RelBiasFA_Hoist_" : "RelBiasFA_") + std::to_string(nc) + "core";
            verify_and_exec(cmd, emu, lbl.c_str());

            std::vector<uint16_t> out_bf(M * Hq * D);
            emu.read_region(4, 24576, out_bf.data(), out_bf.size() * 2);
            check_pass(lbl.c_str(), compare_f32(from_bf16_vec(out_bf), ref_out), 0.9995, 0.03f);
            if (first_out.empty()) first_out = out_bf;
            else if (first_out != out_bf) {
                std::cerr << "[FAIL] " << lbl << ": core-count mismatch!\n";
                std::exit(1);
            }
        }
    }

    // Multi-stream non-unified KV cache test (n_streams=2, n_kv_streams=2, stream-isolated write & read)
    {
        const uint32_t NS = 2, n_tps = 2, M2 = NS * n_tps;
        const uint32_t ms2 = 128, kb2 = 128;
        const uint64_t stream_b = static_cast<uint64_t>(Hkv) * ms2 * D * 2ULL;
        auto q2 = to_bf16_vec(gen(M2 * Hq * D));
        auto k2 = to_bf16_vec(gen(M2 * Hkv * D));
        auto v2 = to_bf16_vec(gen(M2 * Hkv * D));
        auto r2 = to_bf16_vec(gen(M2 * Hq * R));
        auto sk2 = to_bf16_vec(gen(M2 * Hq));
        auto g2 = to_bf16_vec(gen(M2 * Hq * D));
        auto kv_k2 = to_bf16_vec(gen(NS * Hkv * ms2 * D));
        auto kv_v2 = to_bf16_vec(gen(NS * Hkv * ms2 * D));

        const uint32_t past_s[2] = {10u, 70u};
        std::vector<float> mask2(M2 * kb2, -1e9f);
        std::vector<uint32_t> bidx2(M2 * kb2, rel_bins - 1);
        auto kv_k2_ref = kv_k2;
        auto kv_v2_ref = kv_v2;
        for (uint32_t s = 0; s < NS; ++s) {
            for (uint32_t t = 0; t < n_tps; ++t) {
                const uint32_t m = s * n_tps + t;
                const uint32_t q_pos = past_s[s] + t;
                for (uint32_t p = 0; p <= q_pos; ++p) {
                    mask2[m * kb2 + p] = 0.0f;
                    bidx2[m * kb2 + p] = std::min<uint32_t>(q_pos - p, rel_bins - 2);
                }
                for (uint32_t kh = 0; kh < Hkv; ++kh) {
                    for (uint32_t d = 0; d < D; ++d) {
                        const size_t idx = ((s * Hkv + kh) * ms2 + q_pos) * D + d;
                        kv_k2_ref[idx] = k2[(m * Hkv + kh) * D + d];
                        kv_v2_ref[idx] = v2[(m * Hkv + kh) * D + d];
                    }
                }
            }
        }
        auto q2f = from_bf16_vec(q2), r2f = from_bf16_vec(r2), sk2f = from_bf16_vec(sk2);
        auto g2f = from_bf16_vec(g2), kk2f = from_bf16_vec(kv_k2_ref), kv2f = from_bf16_vec(kv_v2_ref);
        std::vector<float> ref2(M2 * Hq * D, 0.0f);
        for (uint32_t s = 0; s < NS; ++s) {
            for (uint32_t t = 0; t < n_tps; ++t) {
                const uint32_t m = s * n_tps + t;
                for (uint32_t qh = 0; qh < Hq; ++qh) {
                    const uint32_t kh = qh / gqa;
                    std::vector<float> logits(kb2);
                    float mx = 0.0f;
                    for (uint32_t p = 0; p < kb2; ++p) {
                        double qk = 0.0;
                        for (uint32_t d = 0; d < D; ++d) {
                            qk += static_cast<double>(q2f[(m * Hq + qh) * D + d]) *
                                  kk2f[((s * Hkv + kh) * ms2 + p) * D + d];
                        }
                        double rb = 0.0;
                        const uint32_t bi = bidx2[m * kb2 + p];
                        for (uint32_t r = 0; r < R; ++r) {
                            rb += static_cast<double>(r2f[(m * Hq + qh) * R + r]) * rb_f[bi * R + r];
                        }
                        logits[p] = static_cast<float>(qk) * sc + mask2[m * kb2 + p] +
                                    static_cast<float>(rb) - sk2f[m * Hq + qh];
                        mx = std::max(mx, logits[p]);
                    }
                    double sum = std::exp(0.0 - mx);
                    std::vector<float> probs(kb2);
                    for (uint32_t p = 0; p < kb2; ++p) { probs[p] = std::exp(logits[p] - mx); sum += probs[p]; }
                    for (uint32_t d = 0; d < D; ++d) {
                        double o = 0.0;
                        for (uint32_t p = 0; p < kb2; ++p) {
                            o += (probs[p] / sum) * kv2f[((s * Hkv + kh) * ms2 + p) * D + d];
                        }
                        float g = g2f[(m * Hq + qh) * D + d];
                        ref2[(m * Hq + qh) * D + d] = static_cast<float>(o) / (1.0f + std::exp(-g));
                    }
                }
            }
        }

        std::vector<uint16_t> ms_first;
        for (uint32_t nc : {1u, 2u, 4u}) {
            MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
            RelBiasFaConfig cfg;
            cfg.M = M2; cfg.n_streams = NS;
            cfg.kv_bucket = kb2; cfg.max_seq = ms2;
            cfg.n_heads = Hq; cfg.n_kv_heads = Hkv; cfg.head_dim = D;
            cfg.n_rel = R; cfg.rel_bins = rel_bins;
            cfg.has_zero_sink = true; cfg.has_output_gate = true;
            cfg.write_kv_cache = true;
            cfg.kv_write_runs.push_back(KvWriteRun{0, n_tps, past_s[0]});
            cfg.kv_write_runs.push_back(KvWriteRun{n_tps, n_tps, ms2 + past_s[1]});
            cfg.kv_stream_stride_b = stream_b;
            cfg.kv_read_base_off = 0;
            cfg.kv_read_stream_stride_b = stream_b;
            cfg.tag_act = 4;
            cfg.offset_q = 0;
            cfg.offset_k = 4096;
            cfg.offset_v = 8192;
            cfg.offset_r = 12288;
            cfg.offset_sink_proj = 16384;
            cfg.offset_attn_gate = 20480;
            cfg.offset_out = 24576;
            cfg.offset_rel_tbl_scratch = 32768;
            cfg.rel_tbl_core_stride_b = 4096;
            cfg.tag_aux = 13; cfg.offset_rel_bias_bf16 = 0;
            cfg.tag_kv_k_read = 5; cfg.tag_kv_v_read = 6;
            cfg.tag_kv_k_write = 5; cfg.tag_kv_v_write = 6;
            cfg.tag_dyn = 10; cfg.offset_attn_mask = 0; cfg.offset_bias_idxs = 4096;
            emit_rel_bias_fa_4core(cmd, cfg);

            IsaEmulator emu;
            emu.alloc_region(4, 65536, true, true);
            emu.write_region(4, 0, q2.data(), q2.size() * 2);
            emu.write_region(4, 4096, k2.data(), k2.size() * 2);
            emu.write_region(4, 8192, v2.data(), v2.size() * 2);
            emu.write_region(4, 12288, r2.data(), r2.size() * 2);
            emu.write_region(4, 16384, sk2.data(), sk2.size() * 2);
            emu.write_region(4, 20480, g2.data(), g2.size() * 2);
            emu.alloc_region(13, 8192, false, true);
            emu.write_region(13, 0, rb_tbl_bf.data(), rb_tbl_bf.size() * 2);
            emu.alloc_region(5, kv_k2.size() * 2, true, true);
            emu.write_region(5, 0, kv_k2.data(), kv_k2.size() * 2);
            emu.alloc_region(6, kv_v2.size() * 2, true, true);
            emu.write_region(6, 0, kv_v2.data(), kv_v2.size() * 2);
            emu.alloc_region(10, 8192, false, true);
            emu.write_region(10, 0, mask2.data(), mask2.size() * 4);
            emu.write_region(10, 4096, bidx2.data(), bidx2.size() * 4);

            std::string lbl = "RelBiasFA_MultiStream_" + std::to_string(nc) + "core";
            verify_and_exec(cmd, emu, lbl.c_str());

            std::vector<uint16_t> out_bf(M2 * Hq * D);
            emu.read_region(4, 24576, out_bf.data(), out_bf.size() * 2);
            check_pass(lbl.c_str(), compare_f32(from_bf16_vec(out_bf), ref2), 0.9995, 0.03f);
            if (ms_first.empty()) ms_first = out_bf;
            else if (ms_first != out_bf) {
                std::cerr << "[FAIL] " << lbl << ": core-count mismatch!\n";
                std::exit(1);
            }
        }
    }
}

// ============================================================================
// 7. SiTU Sparse MoE (NVFP4 sliced weights + gate_up_scale + down_scale)
//    Both 1-Launch Decode (M=1) and Bucketed Prefill (M=4) across 1/2/4 cores
// ============================================================================
void test_situ_moe_nvfp4() {
    std::mt19937 rng(606);
    const uint32_t H = 64, N_exp = 64, E = 8, top_k = 2, M = 4;
    const float situ_beta = 4.0f, situ_linear_beta = 25.0f;
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::uniform_real_distribution<float> sc_dist(0.7f, 1.4f);

    // Pack E experts of merged gate_up [2*N_exp, H] and down [H, N_exp] in NVFP4 sliced layout
    MoeSlicedWeightLayout gu_sl{}, dn_sl{};
    if (!plan_moe_sliced_weight_layout(2 * N_exp, H, E, 4, 16, kSymZpMxfp4, gu_sl, /*lane_major=*/false) ||
        !plan_moe_sliced_weight_layout(H, N_exp, E, 4, 16, kSymZpMxfp4, dn_sl, /*lane_major=*/false)) {
        std::cerr << "[FAIL] plan_moe_sliced_weight_layout failed for NVFP4\n";
        std::exit(1);
    }

    std::vector<uint8_t> gu_buf(gu_sl.total_bytes, 0), dn_buf(dn_sl.total_bytes, 0);
    std::vector<std::vector<float>> gu_ref(E), dn_ref(E);
    std::vector<float> gu_scale(E), dn_scale(E);

    for (uint32_t e = 0; e < E; ++e) {
        gu_scale[e] = sc_dist(rng);
        dn_scale[e] = sc_dist(rng);
        std::vector<uint8_t> raw_gu, raw_dn;
        make_synthetic_nvfp4(2 * N_exp, H, rng, raw_gu, gu_ref[e]);
        make_synthetic_nvfp4(H, N_exp, rng, raw_dn, dn_ref[e]);
        auto rw_gu = repack_nvfp4_to_dq2_w4_g16(raw_gu.data(), 2 * N_exp, H);
        auto rw_dn = repack_nvfp4_to_dq2_w4_g16(raw_dn.data(), H, N_exp);

        // Copy slices into gu_buf / dn_buf
        for (uint32_t s = 0; s < gu_sl.n_slices; ++s) {
            const uint32_t r0 = s * gu_sl.slice_n;
            const uint32_t rn = std::min(gu_sl.slice_n, 2 * N_exp - r0);
            const uint32_t p0 = H / 2u;
            const uint32_t ng = H / 16u;
            std::memcpy(gu_buf.data() + gu_sl.w0_base + s * gu_sl.w0_slice_stride + e * gu_sl.w0_exp_stride,
                        rw_gu.weights.data() + static_cast<size_t>(r0) * p0,
                        static_cast<size_t>(rn) * p0);
            std::memcpy(gu_buf.data() + gu_sl.q_base + s * gu_sl.q_slice_stride + e * gu_sl.q_exp_stride,
                        rw_gu.scale_bf16.data() + static_cast<size_t>(r0) * ng,
                        static_cast<size_t>(rn) * ng * 2u);
        }
        for (uint32_t s = 0; s < dn_sl.n_slices; ++s) {
            const uint32_t r0 = s * dn_sl.slice_n;
            const uint32_t rn = std::min(dn_sl.slice_n, H - r0);
            const uint32_t p0 = N_exp / 2u;
            const uint32_t ng = N_exp / 16u;
            std::memcpy(dn_buf.data() + dn_sl.w0_base + s * dn_sl.w0_slice_stride + e * dn_sl.w0_exp_stride,
                        rw_dn.weights.data() + static_cast<size_t>(r0) * p0,
                        static_cast<size_t>(rn) * p0);
            std::memcpy(dn_buf.data() + dn_sl.q_base + s * dn_sl.q_slice_stride + e * dn_sl.q_exp_stride,
                        rw_dn.scale_bf16.data() + static_cast<size_t>(r0) * ng,
                        static_cast<size_t>(rn) * ng * 2u);
        }
    }

    std::vector<float> x_f(M * H);
    for (auto& v : x_f) v = dist(rng);
    auto x_bf = to_bf16_vec(x_f);
    auto x_q = from_bf16_vec(x_bf);

    std::vector<uint32_t> top_ids = {1, 5, 2, 5, 1, 7, 0, 2};
    std::vector<float> top_ws = {0.6f, 0.4f, 0.3f, 0.7f, 0.55f, 0.45f, 0.8f, 0.2f};

    auto ref_situ = [&](float g, float u) {
        float act = situ_beta * std::tanh(g / situ_beta) * (1.0f / (1.0f + std::exp(-g)));
        float lin = situ_linear_beta * std::tanh(u / situ_linear_beta);
        return act * lin;
    };

    std::vector<float> ref_y(M * H, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t e = top_ids[m * top_k + k];
            const float w = top_ws[m * top_k + k];
            std::vector<float> act(N_exp, 0.0f);
            for (uint32_t n = 0; n < N_exp; ++n) {
                double g = 0.0, u = 0.0;
                for (uint32_t h = 0; h < H; ++h) {
                    g += static_cast<double>(x_q[m * H + h]) * gu_ref[e][n * H + h];
                    u += static_cast<double>(x_q[m * H + h]) * gu_ref[e][(N_exp + n) * H + h];
                }
                act[n] = ref_situ(static_cast<float>(g) * gu_scale[e], static_cast<float>(u) * gu_scale[e]);
            }
            for (uint32_t h = 0; h < H; ++h) {
                double o = 0.0;
                for (uint32_t n = 0; n < N_exp; ++n) o += static_cast<double>(act[n]) * dn_ref[e][h * N_exp + n];
                ref_y[m * H + h] += static_cast<float>(o) * dn_scale[e] * w;
            }
        }
    }

    // 7a: 1-launch Decode for m=0
    std::vector<float> ref_m0(ref_y.begin(), ref_y.begin() + H);
    std::vector<uint16_t> first_dec;
    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
        SituMoeDecodeConfig cfg;
        cfg.hidden_size = H; cfg.ffn_exp_size = N_exp; cfg.n_experts = E; cfg.top_k = top_k;
        cfg.gate_up_bits = 4; cfg.gate_up_group_size = 16; cfg.gate_up_sym_zp = kSymZpMxfp4;
        cfg.gate_up_sliced = gu_sl;
        cfg.down_bits = 4; cfg.down_group_size = 16; cfg.down_sym_zp = kSymZpMxfp4;
        cfg.down_sliced = dn_sl;
        cfg.situ_beta = situ_beta; cfg.situ_linear_beta = situ_linear_beta;
        cfg.has_gate_up_scale = true; cfg.offset_gate_up_scale = 0;
        cfg.has_down_scale = true; cfg.offset_down_scale = 256;
        cfg.tag_gate_up_weights = 1; cfg.tag_down_weights = 2; cfg.tag_aux = 13;
        cfg.tag_act = 4;
        cfg.offset_norm_x = 0; cfg.offset_out = 1024;
        cfg.offset_moe_act = 2048;
        cfg.offset_top_idx_eu = 4096; cfg.offset_top_w_eu = 5120;
        uint16_t msg = 0x18;
        emit_situ_moe_decode_4core(cmd, cfg, msg);

        IsaEmulator emu;
        emu.alloc_region(1, gu_buf.size(), false, true);
        emu.write_region(1, 0, gu_buf.data(), gu_buf.size());
        emu.alloc_region(2, dn_buf.size(), false, true);
        emu.write_region(2, 0, dn_buf.data(), dn_buf.size());
        emu.alloc_region(13, 1024, false, true);
        emu.write_region(13, 0, gu_scale.data(), gu_scale.size() * 4);
        emu.write_region(13, 256, dn_scale.data(), dn_scale.size() * 4);
        emu.alloc_region(4, 8192, true, true);
        emu.write_region(4, 0, x_bf.data(), H * 2);
        std::vector<uint32_t> idx_eu(top_k * 8, 0);
        std::vector<float> w_eu(top_k * 8, 0.0f);
        for (uint32_t k = 0; k < top_k; ++k) {
            idx_eu[k * 8] = top_ids[k];
            w_eu[k * 8] = top_ws[k];
        }
        emu.write_region(4, 4096, idx_eu.data(), idx_eu.size() * 4);
        emu.write_region(4, 5120, w_eu.data(), w_eu.size() * 4);

        std::string lbl = "SituMoeDecode_NVFP4_" + std::to_string(nc) + "core";
        verify_and_exec(cmd, emu, lbl.c_str());

        std::vector<uint16_t> out_bf(H);
        emu.read_region(4, 1024, out_bf.data(), out_bf.size() * 2);
        check_pass(lbl.c_str(), compare_f32(from_bf16_vec(out_bf), ref_m0), 0.9999, 1.0f);
        if (first_dec.empty()) first_dec = out_bf;
        else if (first_dec != out_bf) {
            std::cerr << "[FAIL] " << lbl << ": core-count mismatch!\n";
            std::exit(1);
        }
    }

    // 7b: Bucketed Prefill for all M=4 tokens
    MoeRouteResult route;
    route.M = M;
    route.top_k = top_k;
    route.expert_ids = top_ids;
    route.expert_weights = top_ws;
    route.scatter_pos.resize(M * top_k);
    for (uint32_t e = 0; e < E; ++e) {
        uint32_t start = static_cast<uint32_t>(route.gather_tok.size());
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < top_k; ++k) {
                if (top_ids[m * top_k + k] == e) {
                    route.scatter_pos[m * top_k + k] = static_cast<uint32_t>(route.gather_tok.size());
                    route.gather_tok.push_back(m);
                }
            }
        }
        uint32_t cnt = static_cast<uint32_t>(route.gather_tok.size()) - start;
        if (cnt > 0) route.buckets.push_back(MoeExpertBucket{e, start, cnt});
    }

    std::vector<uint16_t> first_pre;
    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
        SituMoePrefillConfig cfg;
        cfg.M = M; cfg.hidden_size = H; cfg.ffn_exp_size = N_exp; cfg.n_experts = E; cfg.top_k = top_k;
        cfg.gate_up_bits = 4; cfg.gate_up_group_size = 16; cfg.gate_up_sym_zp = kSymZpMxfp4;
        cfg.gate_up_sliced = gu_sl;
        cfg.down_bits = 4; cfg.down_group_size = 16; cfg.down_sym_zp = kSymZpMxfp4;
        cfg.down_sliced = dn_sl;
        cfg.situ_beta = situ_beta; cfg.situ_linear_beta = situ_linear_beta;
        cfg.gate_up_scale_host = gu_scale.data();
        cfg.down_scale_host = dn_scale.data();
        cfg.tag_gate_up_weights = 1; cfg.tag_down_weights = 2;
        cfg.tag_act = 4;
        cfg.offset_norm_x = 0;
        cfg.offset_packed_in = 2048;
        cfg.offset_packed_act = 6144;
        cfg.offset_packed_out = 10240;
        cfg.offset_out = 14336;
        cfg.offset_gather_tok = 16384;
        cfg.tag_dyn = 10; cfg.offset_routing_w = 0;
        uint16_t msg = 0x18;
        emit_situ_moe_prefill_4core(cmd, cfg, route, msg);

        IsaEmulator emu;
        emu.alloc_region(1, gu_buf.size(), false, true);
        emu.write_region(1, 0, gu_buf.data(), gu_buf.size());
        emu.alloc_region(2, dn_buf.size(), false, true);
        emu.write_region(2, 0, dn_buf.data(), dn_buf.size());
        emu.alloc_region(4, 20480, true, true);
        emu.write_region(4, 0, x_bf.data(), x_bf.size() * 2);
        emu.write_region(4, 16384, route.gather_tok.data(), route.gather_tok.size() * 4);
        emu.alloc_region(10, 1024, false, true);
        emu.write_region(10, 0, top_ws.data(), top_ws.size() * 4);

        std::string lbl = "SituMoePrefill_NVFP4_" + std::to_string(nc) + "core";
        verify_and_exec(cmd, emu, lbl.c_str());

        std::vector<uint16_t> out_bf(M * H);
        emu.read_region(4, 14336, out_bf.data(), out_bf.size() * 2);
        check_pass(lbl.c_str(), compare_f32(from_bf16_vec(out_bf), ref_y), 0.9999, 1.5f);
        if (first_pre.empty()) first_pre = out_bf;
        else if (first_pre != out_bf) {
            std::cerr << "[FAIL] " << lbl << ": core-count mismatch!\n";
            std::exit(1);
        }
    }
}

#ifdef CV84X6_HAS_GGML_PLAN
void test_match_loop_transformer_graph() {
    auto run_case = [](int64_t M, bool with_tok_norm, bool nonzero_sink) {
        ggml_init_params gp = { 64u * 1024u * 1024u, nullptr, true };
        ggml_context* ctx = ggml_init(gp);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);

        const int64_t H = 256, Hq = 8, Hkv = 4, D = 128, R = 16, ext = 64, l_cache = 4;
        const int64_t E = 16, top_k = 4, ef = 256, rank = 32, vocab_p = 512, vocab_u = 500;
        const int n_phys = 6, block_size = 2, start = 2, end = 4, n_passes = 2;
        const int n_slots_kv = n_phys + (n_passes - 1) * (end - start);
        const bool is_swa[6] = {true, false, true, false, true, false};

        auto* tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, vocab_p);
        auto* tok_ids  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        auto* tok_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* out_w    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, vocab_p);
        auto* out_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* out_rq   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        auto* inp_pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
        auto* out_ids  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);

        // Log-scale tau
        auto* tau = ggml_scale_bias(ctx, ggml_cpy(ctx, inp_pos, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, M)), 1.0f, 1.0f);
        tau = ggml_log(ctx, ggml_clamp(ctx, ggml_scale(ctx, tau, 1.0f / 4.0f), 1.0f, INFINITY));
        tau = ggml_reshape_3d(ctx, ggml_scale_bias(ctx, tau, 0.1f, 1.0f), 1, 1, M);

        auto* k_idxs   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, M);
        auto* kq_mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, M);
        auto* bias_idx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 64, M);
        auto* zero_s   = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Hq), nonzero_sink ? 1.0f : 0.0f);

        struct PhysL {
            ggml_tensor *wq, *wk, *wv, *wo, *wgate, *q_clip, *sink_p, *rel, *rel_b, *rel_c;
            ggml_tensor *k_conv, *v_conv, *ap_conv, *fp_conv, *k_dyn, *v_dyn;
            ggml_tensor *anorm, *qn, *kn, *vn, *ares_q, *fres_q, *fnorm;
            ggml_tensor *gate_inp, *exp_b, *gu_exps, *gu_sc, *dn_exps, *dn_sc;
            ggml_tensor *msg_q, *cd[4], *cg[4], *cf[4];
        };
        std::vector<PhysL> pl(n_phys);
        for (int i = 0; i < n_phys; ++i) {
            auto& l = pl[i];
            l.wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, Hq * D);
            l.wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, Hkv * D);
            l.wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, Hkv * D);
            l.wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, Hq * D, H);
            l.wgate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, Hq * D);
            l.q_clip = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, Hq);
            l.sink_p = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, Hq);
            l.rel = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, H, R * Hq);
            l.rel_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, ext);
            l.rel_c = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, Hq);
            l.k_conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, l_cache, Hkv * D);
            l.v_conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, l_cache, Hkv * D);
            l.ap_conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, l_cache, H);
            l.fp_conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, l_cache, H);
            l.anorm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            l.qn = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            l.kn = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            l.vn = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            l.k_dyn = is_swa[i] ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, l_cache * Hkv);
            l.v_dyn = is_swa[i] ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, l_cache * Hkv);
            l.ares_q = (i > 0) ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, is_swa[i] ? 1 : 3) : nullptr;
            l.fres_q = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            l.fnorm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            l.gate_inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, E);
            l.exp_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
            l.gu_exps = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, H, 2 * ef, E);
            l.gu_sc = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
            l.dn_exps = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, ef, H, E);
            l.dn_sc = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
            l.msg_q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 4);
            for (int c = 0; c < 4; ++c) {
                l.cd[c] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * H, rank);
                l.cg[c] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, H);
                l.cf[c] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, H);
            }
        }
        std::vector<ggml_tensor*> k_caches(n_slots_kv), v_caches(n_slots_kv), r_states(n_slots_kv);
        const int64_t sconv_ch = 2 * Hkv * D + 2 * H;
        for (int il = 0; il < n_slots_kv; ++il) {
            k_caches[il] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, 64, Hkv);
            v_caches[il] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, 64, Hkv);
            r_states[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (l_cache - 1) * sconv_ch, 1);
        }

        auto mix_stack = [&](auto& self, const std::vector<ggml_tensor*>& list) -> ggml_tensor* {
            auto* res = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, list.back(), H, 1, M), 1e-6f);
            if (list.size() > 1) {
                res = ggml_concat(ctx, res, self(self, std::vector<ggml_tensor*>(list.begin(), list.end() - 1)), 1);
            }
            return res;
        };
        auto mix = [&](const std::vector<ggml_tensor*>& blks, ggml_tensor* cur, ggml_tensor* q) {
            auto* st = mix_stack(mix_stack, {cur});
            if (!blks.empty()) st = ggml_concat(ctx, mix_stack(mix_stack, blks), st, 1);
            auto* qs = (M == 1) ? q : ggml_repeat(ctx, q, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, q->ne[1], M));
            auto* sc = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, st, qs), nullptr, 1.0f / std::sqrt(float(H)), 0.0f);
            return ggml_mul_mat(ctx, sc, ggml_cont(ctx, ggml_transpose(ctx, st)));
        };
        auto clip = [&](ggml_tensor* x, ggml_tensor* sc, float th) {
            if (sc) x = ggml_mul(ctx, x, sc);
            return ggml_scale(ctx, ggml_l2_norm(ctx, x, th), th);
        };
        auto conv = [&](ggml_tensor* x, ggml_tensor* w, ggml_tensor* dyn, ggml_tensor* st, int64_t ch_off) {
            auto* hist = ggml_reshape_3d(ctx, st, l_cache - 1, sconv_ch, 1);
            auto* past = ggml_view_3d(ctx, hist, l_cache - 1, x->ne[0], 1, hist->nb[1], hist->nb[2], ch_off * hist->nb[1]);
            auto* xc = ggml_concat(ctx, past, ggml_transpose(ctx, ggml_reshape_3d(ctx, x, x->ne[0], M, 1)), 0);
            auto* out = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, xc, w), x->ne[0], M);
            if (dyn) {
                auto* d3 = ggml_reshape_3d(ctx, dyn, l_cache, Hkv, M);
                for (int64_t lag = 0; lag < l_cache; ++lag) {
                    auto* tap = ggml_view_3d(ctx, d3, 1, Hkv, M, d3->nb[1], d3->nb[2], lag * d3->nb[0]);
                    auto* win = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_transpose(ctx,
                        ggml_view_3d(ctx, xc, M, x->ne[0], 1, xc->nb[1], xc->nb[2], (l_cache - 1 - lag) * xc->nb[0]))),
                        D, Hkv, M);
                    out = ggml_add(ctx, out, ggml_reshape_2d(ctx, ggml_mul(ctx, win, tap), x->ne[0], M));
                }
            }
            return ggml_scale(ctx, ggml_add(ctx, x, out), 1.0f / std::sqrt(float((dyn ? 2 : 1) * l_cache + 1)));
        };
        auto ctrl = [&](ggml_tensor* x, ggml_tensor* msg, const PhysL& l, int ci) {
            auto* g = ggml_concat(ctx, ggml_reshape_3d(ctx, x, H, 1, M), ggml_reshape_3d(ctx, msg, H, 1, M), 1);
            g = ggml_mul_mat(ctx, l.cd[ci], ggml_reshape_2d(ctx, ggml_rms_norm(ctx, g, 1e-6f), 2 * H, M));
            auto* gn = ggml_tanh(ctx, ggml_mul_mat(ctx, l.cg[ci], g));
            auto* fg = ggml_tanh(ctx, ggml_mul_mat(ctx, l.cf[ci], g));
            return ggml_add(ctx, ggml_sub(ctx, x, ggml_mul(ctx, fg, x)), ggml_mul(ctx, gn, msg));
        };

        auto build_layer = [&](int il, int ip, ggml_tensor* cur, std::vector<ggml_tensor*>& blks, ggml_tensor* msgs) {
            const auto& l = pl[ip];
            auto* inpSA = cur;
            ggml_tensor* inps[3] = {cur, cur, cur};
            if (l.ares_q) {
                auto* mx = mix(blks, cur, l.ares_q);
                for (int j = 0; j < 3; ++j) {
                    inps[j] = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_view_3d(ctx, mx, 1, H, M, mx->nb[1], mx->nb[2], (is_swa[ip] ? 0 : j) * mx->nb[0])), H, M);
                }
            }
            auto get_msg = [&](int ci) {
                return ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_view_3d(ctx, msgs, 1, H, M, msgs->nb[1], msgs->nb[2], ci * msgs->nb[0])), H, M);
            };
            if (msgs) {
                for (int j = 0; j < 3; ++j) inps[j] = ctrl(inps[j], get_msg(j), l, j);
            }
            if (is_swa[ip] && msgs) {
                for (int j = 0; j < 3; ++j) inps[j] = ggml_mul(ctx, ggml_rms_norm(ctx, inps[j], 1e-6f), l.anorm);
            } else if (is_swa[ip]) {
                inps[0] = ggml_mul(ctx, ggml_rms_norm(ctx, inps[0], 1e-6f), l.anorm);
                inps[1] = inps[2] = inps[0];
            } else {
                inps[0] = ggml_mul(ctx, ggml_rms_norm(ctx, inps[0], 1e-6f), l.qn);
                inps[1] = ggml_mul(ctx, ggml_rms_norm(ctx, inps[1], 1e-6f), l.kn);
                inps[2] = ggml_mul(ctx, ggml_rms_norm(ctx, inps[2], 1e-6f), l.vn);
            }
            auto* Q = clip(ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.wq, inps[0]), D, Hq, M), l.q_clip, 22.627f);
            auto* K = clip(ggml_reshape_3d(ctx, conv(ggml_mul_mat(ctx, l.wk, inps[1]), l.k_conv, l.k_dyn ? ggml_mul_mat(ctx, l.k_dyn, inps[1]) : nullptr, r_states[il], 0), D, Hkv, M), nullptr, 22.627f);
            auto* V = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, conv(ggml_mul_mat(ctx, l.wv, inps[2]), l.v_conv, l.v_dyn ? ggml_mul_mat(ctx, l.v_dyn, inps[2]) : nullptr, r_states[il], Hkv * D), D, Hkv, M), 1e-6f);
            auto* Rv = clip(ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.rel, inps[0]), R, Hq, M), l.rel_c, 8.0f);
            if (!is_swa[ip]) { Q = ggml_mul(ctx, Q, tau); Rv = ggml_mul(ctx, Rv, tau); }
            auto* sk = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.sink_p, inps[0]), 1, Hq, M);
            auto* bias = ggml_sub(ctx, ggml_mul_mat(ctx, ggml_pad(ctx, l.rel_b, 0, 1, 0, 0), Rv), sk);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_caches[il], ggml_permute(ctx, K, 0, 2, 1, 3), k_idxs));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_caches[il], ggml_permute(ctx, V, 0, 2, 1, 3), k_idxs));
            auto* fa = ggml_flash_attn_ext(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3), k_caches[il], v_caches[il], kq_mask, 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
            ggml_flash_attn_ext_set_sinks(fa, zero_s);
            fa->src[6] = bias;
            fa->src[7] = bias_idx;
            auto* ao = ggml_mul(ctx, ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, fa, 0, 2, 1, 3)), Hq * D, M),
                                ggml_sigmoid(ctx, ggml_mul_mat(ctx, l.wgate, inps[0])));
            cur = conv(ggml_mul_mat(ctx, l.wo, ao), l.ap_conv, nullptr, r_states[il], 2 * Hkv * D);
            if (ip % block_size == 0) blks.push_back(inpSA);
            else cur = ggml_add(ctx, inpSA, cur);
            auto* ffn_inp = cur;
            cur = ggml_reshape_2d(ctx, mix(blks, cur, l.fres_q), H, M);
            if (msgs) cur = ctrl(cur, get_msg(3), l, 3);
            cur = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), l.fnorm);
            auto* probs = ggml_sigmoid(ctx, ggml_mul_mat(ctx, l.gate_inp, cur));
            auto* sel = ggml_view_2d(ctx, ggml_argsort(ctx, ggml_add(ctx, probs, l.exp_b), GGML_SORT_ORDER_DESC), top_k, M, E * 4, 0);
            auto* ws = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, E, M), sel);
            ws = ggml_reshape_2d(ctx, ws, top_k, M);
            ws = ggml_scale(ctx, ggml_reshape_3d(ctx, ggml_div(ctx, ws, ggml_scale_bias(ctx, ggml_sum_rows(ctx, ws), 1.0f, 1e-20f)), 1, top_k, M), 8.0f);
            auto* gu = ggml_mul_mat_id_ext(ctx, l.gu_exps, ggml_reshape_3d(ctx, cur, H, 1, M), sel, l.gu_sc, nullptr);
            auto* gv = ggml_view_3d(ctx, gu, ef, top_k, M, gu->nb[1], gu->nb[2], 0);
            auto* uv = ggml_view_3d(ctx, gu, ef, top_k, M, gu->nb[1], gu->nb[2], ef * gu->nb[0]);
            auto* act = ggml_mul(ctx, ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, gv, 0.25f)), 4.0f), ggml_sigmoid(ctx, gv));
            auto* lin = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, uv, 0.04f)), 25.0f);
            auto* dn = ggml_mul_mat_id_ext(ctx, l.dn_exps, ggml_mul(ctx, act, lin), sel, l.dn_sc, nullptr);
            auto* wm = ggml_mul(ctx, dn, ws);
            auto* acc = ggml_view_2d(ctx, wm, H, M, wm->nb[2], 0);
            for (int64_t k = 1; k < top_k; ++k) {
                acc = ggml_add(ctx, acc, ggml_view_2d(ctx, wm, H, M, wm->nb[2], k * wm->nb[1]));
            }
            cur = ggml_add(ctx, ffn_inp, conv(acc, l.fp_conv, nullptr, r_states[il], 2 * Hkv * D + H));
            return cur;
        };

        ggml_tensor* cur = with_tok_norm
            ? ggml_mul(ctx, ggml_rms_norm(ctx, ggml_get_rows(ctx, tok_embd, tok_ids), 1e-6f), tok_norm)
            : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, M);
        std::vector<ggml_tensor*> blocks;
        for (int il = 0; il < start; ++il) cur = build_layer(il, il, cur, blocks, nullptr);
        auto* prelude = cur;
        auto prelude_blocks = blocks;
        for (int pass = 0; pass < n_passes; ++pass) {
            std::vector<ggml_tensor*> bank;
            ggml_tensor* bank_out = nullptr;
            if (pass > 0) {
                bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
                bank_out = cur;
                cur = prelude;
                blocks = prelude_blocks;
            }
            for (int ip = start; ip < end; ++ip) {
                int il = (pass == 0) ? ip : (n_phys + (pass - 1) * (end - start) + (ip - start));
                cur = build_layer(il, ip, cur, blocks, pass > 0 ? mix(bank, bank_out, pl[ip].msg_q) : nullptr);
            }
        }
        for (int il = end; il < n_phys; ++il) cur = build_layer(il, il, cur, blocks, nullptr);
        cur = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_2d(ctx, mix(blocks, cur, out_rq), H, M), 1e-6f), out_norm);
        cur = ggml_get_rows(ctx, cur, out_ids);
        cur = ggml_mul_mat(ctx, out_w, cur);
        cur = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, cur, 1.0f / 30.0f)), 30.0f);
        cur = ggml_cont(ctx, ggml_view_2d(ctx, cur, vocab_u, M, cur->nb[1], 0));
        ggml_build_forward_expand(gf, cur);

        MatchedLoopGraph plan;
        const bool ok = match_loop_transformer_graph(gf, plan);
        if (nonzero_sink) {
            if (ok) {
                std::cerr << "[FAIL] MatchLoopGraph negative nonzero-sink case unexpectedly matched!\n";
                std::exit(1);
            }
            std::cout << "[PASS] MatchLoopGraph_RejectNonZeroSink\n";
            ggml_free(ctx);
            return;
        }
        if (!ok || plan.visits.size() != 8u || plan.M != static_cast<uint32_t>(M) ||
            plan.hidden_size != H || plan.vocab_padded != vocab_p || plan.vocab_unpadded != vocab_u ||
            std::fabs(plan.logit_softcap - 30.0f) > 1e-4f ||
            (plan.tok_norm_w != nullptr) != with_tok_norm) {
            std::cerr << "[FAIL] MatchLoopGraph M=" << M << " tok_norm=" << with_tok_norm
                      << " ok=" << ok << " visits=" << plan.visits.size() << "\n";
            std::exit(1);
        }
        // Verify shared physical weights across passes 0 (v2,v3) and 1 (v4,v5)
        if (plan.visits[4].wq != plan.visits[2].wq || plan.visits[5].wq != plan.visits[3].wq ||
            !plan.visits[4].loop_msg_mix.active || !plan.visits[5].loop_msg_mix.active ||
            plan.visits[2].loop_msg_mix.active || plan.visits[6].loop_msg_mix.active) {
            std::cerr << "[FAIL] MatchLoopGraph weight-sharing / loop_msg flags mismatch!\n";
            std::exit(1);
        }
        // Simulate slot allocation liveness: tag every producer with its unique visit ID (-1..7)
        // and verify NO live slot is ever clobbered before its last consumer!
        std::vector<int> slot_val(plan.n_slots, -999);
        slot_val[0] = -1; // init_hidden
        const int expected_inp[8] = {-1, 0, 1, 2, 1, 4, 5, 6};
        for (size_t vi = 0; vi < plan.visits.size(); ++vi) {
            const auto& v = plan.visits[vi];
            if (slot_val[v.inp_slot] != expected_inp[vi]) {
                std::cerr << "[FAIL] MatchLoopGraph slot clobber at v" << vi
                          << ": got producer " << slot_val[v.inp_slot]
                          << " expected " << expected_inp[vi] << "\n";
                std::exit(1);
            }
            if (v.out_slot == v.inp_slot) {
                std::cerr << "[FAIL] MatchLoopGraph out_slot == inp_slot at v" << vi << "\n";
                std::exit(1);
            }
            slot_val[v.out_slot] = static_cast<int>(vi);
        }
        // Output res mix must see 4 DISTINCT live producers: {-1, 1, 5, 7}
        std::vector<int> out_prods;
        for (int32_t s : plan.output_res_mix.state_slots) out_prods.push_back(slot_val[s]);
        std::sort(out_prods.begin(), out_prods.end());
        const std::vector<int> want_out = {-1, 1, 5, 7};
        if (out_prods != want_out) {
            std::cerr << "[FAIL] MatchLoopGraph output_res_mix producers mismatch!\n";
            std::exit(1);
        }
        std::cout << "[PASS] MatchLoopGraph_M" << M
                  << (with_tok_norm ? "_TokNorm" : "_RawEmbd")
                  << " visits=" << plan.visits.size() << " n_slots=" << plan.n_slots << "\n";
        ggml_free(ctx);
    };

    run_case(1, true, false);
    run_case(4, true, false);
    run_case(4, false, false);
    run_case(1, true, true);
}
#endif

// ============================================================================
// 8. Regression Tests for Wave 1A Roofline Optimizations (G2 ISA + G3 Poison):
//    - RelBiasFA reversed table + AllMasked/AllZeroMask/AllZeroBin/Contiguous2D/
//      GeneralGather + wide B_q=64 GQA-shared + n_tps=1 GQA-packed + per_token KV write
//    - SituMoeDecode & SituMoeCbUnion with block_major 16-lane gather + Ar::Copy unpermute
//      + padded U_cap slots + folded down_scale across 1/2/4 cores
//    - DepthMix save_norm_state_idx + state_is_normed reuse across 1/2/4 cores
// ============================================================================
void test_rel_bias_fa_reversed_plan_and_gqa_pack() {
    std::mt19937 rng(808);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    auto gen = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = dist(rng); return v; };

    // 8a. Wide B_q=64 GQA-shared (Hq=12, Hkv=4 -> gqa=3) with reversed rel_bias table
    //     and 4 KV blocks exercising Contiguous2D (rev_dq=1), AllZeroBin, GeneralGather, and AllMasked!
    {
        const uint32_t M = 64, Hq = 12, Hkv = 4, D = 32, R = 16;
        const uint32_t kv_bucket = 256, max_seq = 256, extent = 96, rel_bins = extent + 1u;
        const uint32_t past = 128; // q_pos in [128..191]: blk0(0..63)=AllZeroBin/Contig, blk1(64..127)=Contig2D, blk2(128..191)=GeneralGather, blk3(192..255)=AllMasked!

        auto q_bf = to_bf16_vec(gen(M * Hq * D));
        auto k_bf = to_bf16_vec(gen(M * Hkv * D));
        auto v_bf = to_bf16_vec(gen(M * Hkv * D));
        auto r_bf = to_bf16_vec(gen(M * Hq * R));
        auto sink_bf = to_bf16_vec(gen(M * Hq));
        auto gate_bf = to_bf16_vec(gen(M * Hq * D));
        auto rb_orig = gen(extent * R);
        // Reversed table: row 0 = 0 (sentinel), row (extent - b) = bin b
        std::vector<uint16_t> rb_rev_bf(rel_bins * R, 0u);
        for (uint32_t b = 0; b < extent; ++b) {
            auto row_bf = to_bf16_vec(std::vector<float>(rb_orig.begin() + b * R, rb_orig.begin() + (b + 1u) * R));
            std::copy(row_bf.begin(), row_bf.end(), rb_rev_bf.begin() + (extent - b) * R);
        }

        auto kv_k_bf = to_bf16_vec(gen(Hkv * max_seq * D));
        auto kv_v_bf = to_bf16_vec(gen(Hkv * max_seq * D));
        std::vector<float> mask(M * kv_bucket, -1e9f);
        std::vector<uint32_t> rev_bidx(M * kv_bucket, 0u);
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t q_pos = past + m;
            for (uint32_t p = 0; p <= q_pos; ++p) {
                mask[m * kv_bucket + p] = 0.0f;
                const uint32_t dist_qk = q_pos - p;
                if (dist_qk < extent) {
                    rev_bidx[m * kv_bucket + p] = extent - dist_qk;
                } else {
                    rev_bidx[m * kv_bucket + p] = 0u; // beyond extent -> zero bin
                }
            }
        }

        auto kv_k_ref = kv_k_bf, kv_v_ref = kv_v_bf;
        for (uint32_t kh = 0; kh < Hkv; ++kh) {
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t d = 0; d < D; ++d) {
                    kv_k_ref[(kh * max_seq + past + m) * D + d] = k_bf[(m * Hkv + kh) * D + d];
                    kv_v_ref[(kh * max_seq + past + m) * D + d] = v_bf[(m * Hkv + kh) * D + d];
                }
            }
        }

        auto q_f = from_bf16_vec(q_bf), r_f = from_bf16_vec(r_bf), sink_f = from_bf16_vec(sink_bf);
        auto gate_f = from_bf16_vec(gate_bf), rb_f = from_bf16_vec(rb_rev_bf);
        auto kv_kf = from_bf16_vec(kv_k_ref), kv_vf = from_bf16_vec(kv_v_ref);
        const float sc = 1.0f / std::sqrt(static_cast<float>(D));
        const uint32_t gqa = Hq / Hkv;

        std::vector<float> ref_out(M * Hq * D, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t qh = 0; qh < Hq; ++qh) {
                const uint32_t kh = qh / gqa;
                std::vector<float> logits(kv_bucket);
                float mx = 0.0f;
                for (uint32_t p = 0; p < kv_bucket; ++p) {
                    double qk = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        qk += static_cast<double>(q_f[(m * Hq + qh) * D + d]) * kv_kf[(kh * max_seq + p) * D + d];
                    }
                    double rb = 0.0;
                    const uint32_t bidx = rev_bidx[m * kv_bucket + p];
                    for (uint32_t r = 0; r < R; ++r) {
                        rb += static_cast<double>(r_f[(m * Hq + qh) * R + r]) * rb_f[bidx * R + r];
                    }
                    logits[p] = static_cast<float>(qk) * sc + mask[m * kv_bucket + p] +
                                static_cast<float>(rb) - sink_f[m * Hq + qh];
                    mx = std::max(mx, logits[p]);
                }
                double sum = std::exp(0.0 - mx);
                std::vector<float> probs(kv_bucket);
                for (uint32_t p = 0; p < kv_bucket; ++p) {
                    probs[p] = std::exp(logits[p] - mx);
                    sum += probs[p];
                }
                for (uint32_t d = 0; d < D; ++d) {
                    double o = 0.0;
                    for (uint32_t p = 0; p < kv_bucket; ++p) {
                        o += (probs[p] / sum) * kv_vf[(kh * max_seq + p) * D + d];
                    }
                    const float g = gate_f[(m * Hq + qh) * D + d];
                    ref_out[(m * Hq + qh) * D + d] = static_cast<float>(o) * (1.0f / (1.0f + std::exp(-g)));
                }
            }
        }

        // Build block plans for B_q = 64 (1 q-tile x 4 kv blocks):
        //   blk 0 (k=0..63, q=128..191): dist >= 65; mixed zero & non-zero -> GeneralGather
        //   blk 1 (k=64..127): q_pos=128..191, dist=1..127 -> let's use extent=192? Or build dynamically!
        // Build exact block plan with same logic as execute.cpp!
        std::vector<RelBiasFaBlockPlan> plans(4);
        for (uint32_t blk = 0; blk < 4u; ++blk) {
            auto& bp = plans[blk];
            bool all_masked = true, all_zero_mask = true, all_zero_bin = true, has_act = false;
            int32_t ref1 = 0, ref0 = 0;
            bool ok1 = true, ok0 = true;
            for (uint32_t q = 0; q < M; ++q) {
                for (uint32_t j = 0; j < 64u; ++j) {
                    float mv = mask[q * kv_bucket + blk * 64u + j];
                    if (mv != 0.0f) all_zero_mask = false;
                    if (mv > -1e8f) {
                        all_masked = false;
                        uint32_t rv = rev_bidx[q * kv_bucket + blk * 64u + j];
                        if (rv != 0u) all_zero_bin = false;
                        int32_t c1 = static_cast<int32_t>(rv) + static_cast<int32_t>(q) - static_cast<int32_t>(j);
                        int32_t c0 = static_cast<int32_t>(rv) - static_cast<int32_t>(j);
                        if (!has_act) { ref1 = c1; ref0 = c0; has_act = true; }
                        else { if (c1 != ref1) ok1 = false; if (c0 != ref0) ok0 = false; }
                    }
                }
            }
            bp.all_masked = all_masked;
            bp.all_zero_mask = all_zero_mask;
            if (!all_masked) {
                if (all_zero_bin) bp.rel_kind = RelBiasBlockKind::AllZeroBin;
                else if (ok1 && ref1 - static_cast<int32_t>(M - 1u) >= 0 && ref1 + 63 <= static_cast<int32_t>(extent)) {
                    bp.rel_kind = RelBiasBlockKind::Contiguous2D;
                    bp.rev_start = static_cast<uint16_t>(ref1);
                    bp.rev_dq = 1u;
                } else if (ok0 && ref0 >= 0 && ref0 + 63 <= static_cast<int32_t>(extent)) {
                    bp.rel_kind = RelBiasBlockKind::Contiguous2D;
                    bp.rev_start = static_cast<uint16_t>(ref0);
                    bp.rev_dq = 0u;
                } else {
                    bp.rel_kind = RelBiasBlockKind::GeneralGather;
                }
            }
        }
        // Verify blk 3 is AllMasked
        if (!plans[3].all_masked) {
            std::cerr << "[FAIL] RelBiasFA_RevPlan: expected blk3 all_masked\n";
            std::exit(1);
        }

        // Also test a pure Contiguous2D + AllZeroBin case (past=256, kv_bucket=256, extent=192):
        // blk0 (0..63): dist in [193..319] >= 192 -> AllZeroBin!
        // blk1 (64..127): dist in [129..255] -> GeneralGather
        // blk2 (128..191): dist in [65..191] -> Contiguous2D (rev_dq=1)!
        std::vector<uint16_t> first_out;
        for (uint32_t nc : {1u, 2u, 4u}) {
            MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
            RelBiasFaConfig cfg;
            cfg.M = M; cfg.n_streams = 1;
            cfg.kv_bucket = kv_bucket; cfg.max_seq = max_seq;
            cfg.n_heads = Hq; cfg.n_kv_heads = Hkv; cfg.head_dim = D;
            cfg.n_rel = R; cfg.rel_bins = rel_bins;
            cfg.rel_bias_reversed = true;
            cfg.write_kv_cache = true;
            cfg.kv_write_runs = {KvWriteRun{0u, M, past}};
            cfg.plan_bq = M;
            cfg.block_plans = plans;
            cfg.tag_act = 4;
            uint64_t off = 0;
            auto alloc_off = [&](size_t b) { uint64_t r = off; off += align_up_sz(b, 256u); return r; };
            cfg.offset_q = alloc_off(q_bf.size() * 2);
            cfg.offset_k = alloc_off(k_bf.size() * 2);
            cfg.offset_v = alloc_off(v_bf.size() * 2);
            cfg.offset_r = alloc_off(r_bf.size() * 2);
            cfg.offset_sink_proj = alloc_off(sink_bf.size() * 2);
            cfg.offset_attn_gate = alloc_off(gate_bf.size() * 2);
            cfg.offset_out = alloc_off(M * Hq * D * 2);
            cfg.rel_tbl_core_stride_b = align_up_sz(static_cast<size_t>(gqa) * M * align_up(rel_bins, 64u) * 4u, 256u);
            cfg.offset_rel_tbl_scratch = alloc_off(static_cast<size_t>(kCoreNum) * cfg.rel_tbl_core_stride_b);
            cfg.tag_aux = 13; cfg.offset_rel_bias_bf16 = 0;
            cfg.tag_kv_k_read = 5; cfg.tag_kv_k_write = 5; cfg.offset_kv_k = 0;
            cfg.tag_kv_v_read = 6; cfg.tag_kv_v_write = 6; cfg.offset_kv_v = 0;
            cfg.tag_dyn = 10;
            cfg.offset_attn_mask = 0;
            cfg.offset_bias_idxs = align_up_sz(mask.size() * 4, 256u);
            emit_rel_bias_fa_4core(cmd, cfg);

            IsaEmulator emu;
            emu.alloc_region(4, off + 4096u, true, true);
            emu.write_region(4, cfg.offset_q, q_bf.data(), q_bf.size() * 2);
            emu.write_region(4, cfg.offset_k, k_bf.data(), k_bf.size() * 2);
            emu.write_region(4, cfg.offset_v, v_bf.data(), v_bf.size() * 2);
            emu.write_region(4, cfg.offset_r, r_bf.data(), r_bf.size() * 2);
            emu.write_region(4, cfg.offset_sink_proj, sink_bf.data(), sink_bf.size() * 2);
            emu.write_region(4, cfg.offset_attn_gate, gate_bf.data(), gate_bf.size() * 2);
            emu.alloc_region(13, align_up_sz(rb_rev_bf.size() * 2, 256u), false, true);
            emu.write_region(13, 0, rb_rev_bf.data(), rb_rev_bf.size() * 2);
            emu.alloc_region(5, align_up_sz(kv_k_bf.size() * 2, 256u), true, true);
            emu.write_region(5, 0, kv_k_bf.data(), kv_k_bf.size() * 2);
            emu.alloc_region(6, align_up_sz(kv_v_bf.size() * 2, 256u), true, true);
            emu.write_region(6, 0, kv_v_bf.data(), kv_v_bf.size() * 2);
            emu.alloc_region(10, align_up_sz(cfg.offset_bias_idxs + rev_bidx.size() * 4, 256u), false, true);
            emu.write_region(10, cfg.offset_attn_mask, mask.data(), mask.size() * 4);
            emu.write_region(10, cfg.offset_bias_idxs, rev_bidx.data(), rev_bidx.size() * 4);

            std::string lbl = "RelBiasFA_RevPlan_Bq64_Gqa3_" + std::to_string(nc) + "core";
            verify_and_exec(cmd, emu, lbl.c_str());

            std::vector<uint16_t> out_bf(M * Hq * D);
            emu.read_region(4, cfg.offset_out, out_bf.data(), out_bf.size() * 2);
            check_pass(lbl.c_str(), compare_f32(from_bf16_vec(out_bf), ref_out), 0.9995, 0.04f);
            if (first_out.empty()) first_out = out_bf;
            else if (first_out != out_bf) {
                std::cerr << "[FAIL] " << lbl << ": core-count mismatch!\n";
                std::exit(1);
            }
        }
    }

    // 8b. Contiguous2D (rev_dq=1) + AllZeroBin + qtile_bin_min/max (zero GeneralGather!)
    {
        const uint32_t M = 32, Hq = 12, Hkv = 4, D = 32, R = 16;
        const uint32_t kv_bucket = 128, max_seq = 128, extent = 128, rel_bins = extent + 1u;
        // blk0 (0..63): AllZeroBin (distance >= 128), blk1 (64..127): Contiguous2D rev_dq=1 (distance in [1..95])
        auto q_bf = to_bf16_vec(gen(M * Hq * D));
        auto r_bf = to_bf16_vec(gen(M * Hq * R));
        auto sink_bf = to_bf16_vec(gen(M * Hq));
        auto gate_bf = to_bf16_vec(gen(M * Hq * D));
        auto rb_orig = gen(extent * R);
        std::vector<uint16_t> rb_rev_bf(rel_bins * R, 0u);
        for (uint32_t b = 0; b < extent; ++b) {
            auto row_bf = to_bf16_vec(std::vector<float>(rb_orig.begin() + b * R, rb_orig.begin() + (b + 1u) * R));
            std::copy(row_bf.begin(), row_bf.end(), rb_rev_bf.begin() + (extent - b) * R);
        }
        auto kv_k_bf = to_bf16_vec(gen(Hkv * max_seq * D));
        auto kv_v_bf = to_bf16_vec(gen(Hkv * max_seq * D));
        std::vector<float> mask(M * kv_bucket, 0.0f);
        std::vector<uint32_t> rev_bidx(M * kv_bucket, 0u);
        for (uint32_t m = 0; m < M; ++m) {
            // blk1 (j in 0..63): rev_bidx = (64 - m + j), strictly in [33..127]!
            for (uint32_t j = 0; j < 64u; ++j) {
                rev_bidx[m * kv_bucket + 64u + j] = 64u - m + j;
            }
        }
        auto q_f = from_bf16_vec(q_bf), r_f = from_bf16_vec(r_bf), sink_f = from_bf16_vec(sink_bf);
        auto gate_f = from_bf16_vec(gate_bf), rb_f = from_bf16_vec(rb_rev_bf);
        auto kv_kf = from_bf16_vec(kv_k_bf), kv_vf = from_bf16_vec(kv_v_bf);
        const float sc = 1.0f / std::sqrt(static_cast<float>(D));
        const uint32_t gqa = Hq / Hkv;

        std::vector<float> ref_out(M * Hq * D, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t qh = 0; qh < Hq; ++qh) {
                const uint32_t kh = qh / gqa;
                std::vector<float> logits(kv_bucket);
                float mx = 0.0f;
                for (uint32_t p = 0; p < kv_bucket; ++p) {
                    double qk = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        qk += static_cast<double>(q_f[(m * Hq + qh) * D + d]) * kv_kf[(kh * max_seq + p) * D + d];
                    }
                    double rb = 0.0;
                    const uint32_t bidx = rev_bidx[m * kv_bucket + p];
                    for (uint32_t r = 0; r < R; ++r) rb += static_cast<double>(r_f[(m * Hq + qh) * R + r]) * rb_f[bidx * R + r];
                    logits[p] = static_cast<float>(qk) * sc + static_cast<float>(rb) - sink_f[m * Hq + qh];
                    mx = std::max(mx, logits[p]);
                }
                double sum = std::exp(0.0 - mx);
                std::vector<float> probs(kv_bucket);
                for (uint32_t p = 0; p < kv_bucket; ++p) { probs[p] = std::exp(logits[p] - mx); sum += probs[p]; }
                for (uint32_t d = 0; d < D; ++d) {
                    double o = 0.0;
                    for (uint32_t p = 0; p < kv_bucket; ++p) o += (probs[p] / sum) * kv_vf[(kh * max_seq + p) * D + d];
                    const float g = gate_f[(m * Hq + qh) * D + d];
                    ref_out[(m * Hq + qh) * D + d] = static_cast<float>(o) * (1.0f / (1.0f + std::exp(-g)));
                }
            }
        }

        std::vector<RelBiasFaBlockPlan> plans(2);
        plans[0] = {false, true, RelBiasBlockKind::AllZeroBin, 0, 0};
        plans[1] = {false, true, RelBiasBlockKind::Contiguous2D, 64, 1};

        std::vector<uint16_t> first_out;
        for (uint32_t nc : {1u, 2u, 4u}) {
            MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
            RelBiasFaConfig cfg;
            cfg.M = M; cfg.n_streams = 1;
            cfg.kv_bucket = kv_bucket; cfg.max_seq = max_seq;
            cfg.n_heads = Hq; cfg.n_kv_heads = Hkv; cfg.head_dim = D;
            cfg.n_rel = R; cfg.rel_bins = rel_bins;
            cfg.rel_bias_reversed = true;
            cfg.write_kv_cache = false;
            cfg.plan_bq = M;
            cfg.block_plans = plans;
            cfg.qtile_bin_min = {33u};
            cfg.qtile_bin_max = {128u};
            cfg.tag_act = 4;
            uint64_t off = 0;
            auto alloc_off = [&](size_t b) { uint64_t r = off; off += align_up_sz(b, 256u); return r; };
            cfg.offset_q = alloc_off(q_bf.size() * 2);
            cfg.offset_r = alloc_off(r_bf.size() * 2);
            cfg.offset_sink_proj = alloc_off(sink_bf.size() * 2);
            cfg.offset_attn_gate = alloc_off(gate_bf.size() * 2);
            cfg.offset_out = alloc_off(M * Hq * D * 2);
            cfg.rel_tbl_core_stride_b = align_up_sz(static_cast<size_t>(gqa) * M * align_up(rel_bins, 64u) * 4u, 256u);
            cfg.offset_rel_tbl_scratch = alloc_off(static_cast<size_t>(kCoreNum) * cfg.rel_tbl_core_stride_b);
            cfg.tag_aux = 13; cfg.offset_rel_bias_bf16 = 0;
            cfg.tag_kv_k_read = 5; cfg.offset_kv_k = 0;
            cfg.tag_kv_v_read = 6; cfg.offset_kv_v = 0;
            cfg.tag_dyn = 10; cfg.offset_attn_mask = 0; cfg.offset_bias_idxs = 0;
            emit_rel_bias_fa_4core(cmd, cfg);

            IsaEmulator emu;
            emu.alloc_region(4, off + 4096u, true, true);
            emu.write_region(4, cfg.offset_q, q_bf.data(), q_bf.size() * 2);
            emu.write_region(4, cfg.offset_r, r_bf.data(), r_bf.size() * 2);
            emu.write_region(4, cfg.offset_sink_proj, sink_bf.data(), sink_bf.size() * 2);
            emu.write_region(4, cfg.offset_attn_gate, gate_bf.data(), gate_bf.size() * 2);
            emu.alloc_region(13, align_up_sz(rb_rev_bf.size() * 2, 256u), false, true);
            emu.write_region(13, 0, rb_rev_bf.data(), rb_rev_bf.size() * 2);
            emu.alloc_region(5, align_up_sz(kv_k_bf.size() * 2, 256u), false, true);
            emu.write_region(5, 0, kv_k_bf.data(), kv_k_bf.size() * 2);
            emu.alloc_region(6, align_up_sz(kv_v_bf.size() * 2, 256u), false, true);
            emu.write_region(6, 0, kv_v_bf.data(), kv_v_bf.size() * 2);
            // Poison tag 10 completely: AllZeroMask + AllZeroBin + Contiguous2D must NOT read tag 10 at all!
            emu.alloc_region(10, 4096u, false, true);

            std::string lbl = "RelBiasFA_Contig2D_AllZeroBin_" + std::to_string(nc) + "core";
            verify_and_exec(cmd, emu, lbl.c_str());

            std::vector<uint16_t> out_bf(M * Hq * D);
            emu.read_region(4, cfg.offset_out, out_bf.data(), out_bf.size() * 2);
            check_pass(lbl.c_str(), compare_f32(from_bf16_vec(out_bf), ref_out), 0.9995, 0.04f);
            if (first_out.empty()) first_out = out_bf;
            else if (first_out != out_bf) {
                std::cerr << "[FAIL] " << lbl << ": core-count mismatch!\n";
                std::exit(1);
            }
        }
    }
}

void test_situ_moe_cb_union_and_block_major() {
    // H=256, N_exp=128 -> slice_n=32 (>= 2*16), p0=128 (%32==0), q_row_b=32 (%32==0):
    // explicitly exercises block_major 16-lane contiguous GDMA_gather + Ar::Copy unpermute
    // in BOTH SituMoeDecode and SituMoeCbUnion (with padded U_cap slots and lane_major=false/true)!
    std::mt19937 rng(909);
    const uint32_t H = 256, N_exp = 128, E = 8, top_k = 2, M = 4;
    const float situ_beta = 4.0f, situ_linear_beta = 25.0f;
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::uniform_real_distribution<float> sc_dist(0.7f, 1.3f);

    for (bool dn_lane_major : {false, true}) {
        MoeSlicedWeightLayout gu_sl{}, dn_sl{};
        if (!plan_moe_sliced_weight_layout(2 * N_exp, H, E, 4, 16, kSymZpMxfp4, gu_sl, /*lane_major=*/false) ||
            !plan_moe_sliced_weight_layout(H, N_exp, E, 4, 16, kSymZpMxfp4, dn_sl, dn_lane_major)) {
            std::cerr << "[FAIL] plan_moe_sliced_weight_layout failed in block_major test\n";
            std::exit(1);
        }

        std::vector<uint8_t> gu_buf(gu_sl.total_bytes, 0), dn_buf(dn_sl.total_bytes, 0);
        std::vector<std::vector<float>> gu_ref(E), dn_ref(E);
        std::vector<float> gu_scale(E), dn_scale(E);

        for (uint32_t e = 0; e < E; ++e) {
            gu_scale[e] = sc_dist(rng);
            dn_scale[e] = sc_dist(rng);
            std::vector<uint8_t> raw_gu, raw_dn;
            make_synthetic_nvfp4(2 * N_exp, H, rng, raw_gu, gu_ref[e]);
            make_synthetic_nvfp4(H, N_exp, rng, raw_dn, dn_ref[e]);
            auto rw_gu = repack_nvfp4_to_dq2_w4_g16(raw_gu.data(), 2 * N_exp, H);
            auto rw_dn = repack_nvfp4_to_dq2_w4_g16(raw_dn.data(), H, N_exp);

            for (uint32_t s = 0; s < gu_sl.n_slices; ++s) {
                const uint32_t r0 = s * gu_sl.slice_n;
                const uint32_t rn = std::min(gu_sl.slice_n, 2 * N_exp - r0);
                const uint32_t p0 = H / 2u, ng = H / 16u;
                std::memcpy(gu_buf.data() + gu_sl.w0_base + s * gu_sl.w0_slice_stride + e * gu_sl.w0_exp_stride,
                            rw_gu.weights.data() + static_cast<size_t>(r0) * p0, static_cast<size_t>(rn) * p0);
                std::memcpy(gu_buf.data() + gu_sl.q_base + s * gu_sl.q_slice_stride + e * gu_sl.q_exp_stride,
                            rw_gu.scale_bf16.data() + static_cast<size_t>(r0) * ng, static_cast<size_t>(rn) * ng * 2u);
            }
            for (uint32_t s = 0; s < dn_sl.n_slices; ++s) {
                const uint32_t r0 = s * dn_sl.slice_n;
                const uint32_t rn = std::min(dn_sl.slice_n, H - r0);
                const uint32_t p0 = N_exp / 2u, ng = N_exp / 16u;
                uint8_t* w_dst = dn_buf.data() + dn_sl.w0_base + s * dn_sl.w0_slice_stride + e * dn_sl.w0_exp_stride;
                uint8_t* q_dst = dn_buf.data() + dn_sl.q_base + s * dn_sl.q_slice_stride + e * dn_sl.q_exp_stride;
                if (dn_sl.lane_major) {
                    const uint32_t rpl = dn_sl.slice_n / kNpuNum;
                    for (uint32_t row = 0; row < rn; ++row) {
                        const uint32_t lane = row % kNpuNum, chunk = row / kNpuNum;
                        std::memcpy(w_dst + (lane * rpl + chunk) * p0,
                                    rw_dn.weights.data() + static_cast<size_t>(r0 + row) * p0, p0);
                        std::memcpy(q_dst + (lane * rpl + chunk) * ng * 2u,
                                    rw_dn.scale_bf16.data() + static_cast<size_t>(r0 + row) * ng, ng * 2u);
                    }
                } else {
                    std::memcpy(w_dst, rw_dn.weights.data() + static_cast<size_t>(r0) * p0, static_cast<size_t>(rn) * p0);
                    std::memcpy(q_dst, rw_dn.scale_bf16.data() + static_cast<size_t>(r0) * ng, static_cast<size_t>(rn) * ng * 2u);
                }
            }
        }

        std::vector<float> x_f(M * H);
        for (auto& v : x_f) v = dist(rng);
        auto x_bf = to_bf16_vec(x_f);
        auto x_q = from_bf16_vec(x_bf);

        std::vector<uint32_t> top_ids = {1, 5, 2, 5, 1, 7, 0, 2};
        std::vector<float> top_ws = {0.6f, 0.4f, 0.3f, 0.7f, 0.55f, 0.45f, 0.8f, 0.2f};
        auto ref_situ = [&](float g, float u) {
            return situ_beta * std::tanh(g / situ_beta) * (1.0f / (1.0f + std::exp(-g))) *
                   situ_linear_beta * std::tanh(u / situ_linear_beta);
        };
        std::vector<float> ref_y(M * H, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < top_k; ++k) {
                const uint32_t e = top_ids[m * top_k + k];
                const float w = top_ws[m * top_k + k];
                std::vector<float> act(N_exp, 0.0f);
                for (uint32_t n = 0; n < N_exp; ++n) {
                    double g = 0.0, u = 0.0;
                    for (uint32_t h = 0; h < H; ++h) {
                        g += static_cast<double>(x_q[m * H + h]) * gu_ref[e][n * H + h];
                        u += static_cast<double>(x_q[m * H + h]) * gu_ref[e][(N_exp + n) * H + h];
                    }
                    act[n] = ref_situ(static_cast<float>(g) * gu_scale[e], static_cast<float>(u) * gu_scale[e]);
                }
                for (uint32_t h = 0; h < H; ++h) {
                    double o = 0.0;
                    for (uint32_t n = 0; n < N_exp; ++n) o += static_cast<double>(act[n]) * dn_ref[e][h * N_exp + n];
                    ref_y[m * H + h] += static_cast<float>(o) * dn_scale[e] * w;
                }
            }
        }

        // Test SituMoeDecode with block_major (m=0)
        if (!dn_lane_major) {
            std::vector<float> ref_m0(ref_y.begin(), ref_y.begin() + H);
            std::vector<uint16_t> first_dec;
            for (uint32_t nc : {1u, 2u, 4u}) {
                MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
                SituMoeDecodeConfig cfg;
                cfg.hidden_size = H; cfg.ffn_exp_size = N_exp; cfg.n_experts = E; cfg.top_k = top_k;
                cfg.gate_up_bits = 4; cfg.gate_up_group_size = 16; cfg.gate_up_sym_zp = kSymZpMxfp4;
                cfg.gate_up_sliced = gu_sl;
                cfg.down_bits = 4; cfg.down_group_size = 16; cfg.down_sym_zp = kSymZpMxfp4;
                cfg.down_sliced = dn_sl;
                cfg.situ_beta = situ_beta; cfg.situ_linear_beta = situ_linear_beta;
                cfg.has_gate_up_scale = true; cfg.offset_gate_up_scale = 0;
                cfg.has_down_scale = true; cfg.offset_down_scale = 256;
                cfg.tag_gate_up_weights = 1; cfg.tag_down_weights = 2; cfg.tag_aux = 13;
                cfg.tag_act = 4;
                cfg.offset_norm_x = 0; cfg.offset_out = 1024;
                cfg.offset_moe_act = 2048; cfg.offset_top_idx_eu = 8192; cfg.offset_top_w_eu = 12288;
                uint16_t msg = 0x18;
                emit_situ_moe_decode_4core(cmd, cfg, msg);

                IsaEmulator emu;
                emu.alloc_region(1, gu_buf.size(), false, true); emu.write_region(1, 0, gu_buf.data(), gu_buf.size());
                emu.alloc_region(2, dn_buf.size(), false, true); emu.write_region(2, 0, dn_buf.data(), dn_buf.size());
                emu.alloc_region(13, 1024, false, true);
                emu.write_region(13, 0, gu_scale.data(), gu_scale.size() * 4);
                emu.write_region(13, 256, dn_scale.data(), dn_scale.size() * 4);
                emu.alloc_region(4, 16384, true, true);
                emu.write_region(4, 0, x_bf.data(), H * 2);
                std::vector<uint32_t> idx_eu(top_k * 8, 0);
                std::vector<float> w_eu(top_k * 8, 0.0f);
                for (uint32_t k = 0; k < top_k; ++k) { idx_eu[k * 8] = top_ids[k]; w_eu[k * 8] = top_ws[k]; }
                emu.write_region(4, 8192, idx_eu.data(), idx_eu.size() * 4);
                emu.write_region(4, 12288, w_eu.data(), w_eu.size() * 4);

                std::string lbl = "SituMoeDecode_BlockMajor_" + std::to_string(nc) + "core";
                verify_and_exec(cmd, emu, lbl.c_str());

                std::vector<uint16_t> out_bf(H);
                emu.read_region(4, 1024, out_bf.data(), H * 2);
                check_pass(lbl.c_str(), compare_f32(from_bf16_vec(out_bf), ref_m0), 0.9995, 1.5f);
                if (first_dec.empty()) first_dec = out_bf;
                else if (first_dec != out_bf) {
                    std::cerr << "[FAIL] " << lbl << ": core-count mismatch!\n";
                    std::exit(1);
                }
            }
        }

        // Test SituMoeCbUnion (M=4, U=5 unique experts {0,1,2,5,7} padded to U_cap=8 with zero-weight slots!)
        const std::vector<uint32_t> uniq = {0, 1, 2, 5, 7};
        const uint32_t U_cap = 8u;
        std::vector<uint32_t> uniq_idx_eu(U_cap * 8u, 0u);
        std::vector<float> route_mat(U_cap * M, 0.0f);
        for (uint32_t u = 0; u < U_cap; ++u) uniq_idx_eu[u * 8u] = (u < uniq.size()) ? uniq[u] : uniq[0];
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < top_k; ++k) {
                uint32_t eid = top_ids[m * top_k + k];
                float w = top_ws[m * top_k + k] * dn_scale[eid];
                auto it = std::lower_bound(uniq.begin(), uniq.end(), eid);
                route_mat[static_cast<size_t>(it - uniq.begin()) * M + m] += w;
            }
        }

        std::vector<uint16_t> first_cb;
        for (uint32_t nc : {1u, 2u, 4u}) {
            MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
            SituMoeCbUnionConfig uc;
            uc.M = M; uc.U_cap = U_cap; uc.hidden_size = H; uc.ffn_exp_size = N_exp; uc.n_experts = E;
            uc.gate_up_bits = 4; uc.gate_up_group_size = 16; uc.gate_up_sym_zp = kSymZpMxfp4;
            uc.gate_up_sliced = gu_sl;
            uc.down_bits = 4; uc.down_group_size = 16; uc.down_sym_zp = kSymZpMxfp4;
            uc.down_sliced = dn_sl;
            uc.situ_beta = situ_beta; uc.situ_linear_beta = situ_linear_beta;
            uc.has_gate_up_scale = true;
            uc.tag_gate_up_weights = 22; uc.tag_down_weights = 23; uc.tag_gate_up_scale = 24;
            uc.offset_gate_up_scale = 0;
            uc.tag_act = 4;
            uc.offset_norm_x = 0;
            uc.offset_out = align_up_sz(M * H * 2u, 256u);
            uc.offset_moe_act = align_up_sz(uc.offset_out + M * H * 2u, 256u);
            uc.tag_dyn = 10;
            uc.offset_uniq_idx_eu = 0;
            uc.offset_route_mat = align_up_sz(uniq_idx_eu.size() * 4u, 256u);
            uint16_t msg = 0x18;
            emit_situ_moe_cb_union_4core(cmd, uc, msg);

            IsaEmulator emu;
            emu.alloc_region(22, gu_buf.size(), false, true); emu.write_region(22, 0, gu_buf.data(), gu_buf.size());
            emu.alloc_region(23, dn_buf.size(), false, true); emu.write_region(23, 0, dn_buf.data(), dn_buf.size());
            emu.alloc_region(24, 1024, false, true); emu.write_region(24, 0, gu_scale.data(), gu_scale.size() * 4);
            emu.alloc_region(4, uc.offset_moe_act + U_cap * M * N_exp * 2u + 4096u, true, true);
            emu.write_region(4, uc.offset_norm_x, x_bf.data(), x_bf.size() * 2u);
            emu.alloc_region(10, uc.offset_route_mat + route_mat.size() * 4u + 1024u, false, true);
            emu.write_region(10, uc.offset_uniq_idx_eu, uniq_idx_eu.data(), uniq_idx_eu.size() * 4u);
            emu.write_region(10, uc.offset_route_mat, route_mat.data(), route_mat.size() * 4u);

            std::string lbl = std::string("SituMoeCbUnion_") + (dn_lane_major ? "LM_" : "RM_") +
                              std::to_string(nc) + "core";
            verify_and_exec(cmd, emu, lbl.c_str());

            std::vector<uint16_t> out_bf(M * H);
            emu.read_region(4, uc.offset_out, out_bf.data(), out_bf.size() * 2u);
            check_pass(lbl.c_str(), compare_f32(from_bf16_vec(out_bf), ref_y), 0.9995, 1.5f);
            if (first_cb.empty()) first_cb = out_bf;
            else if (first_cb != out_bf) {
                std::cerr << "[FAIL] " << lbl << ": core-count mismatch!\n";
                std::exit(1);
            }
        }
    }
}

void test_depth_mix_save_and_reuse_norm() {
    std::mt19937 rng(707);
    const uint32_t M = 6, H = 128, S = 3;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<std::vector<uint16_t>> st_bf(S);
    std::vector<std::vector<float>> st_norm(S);
    for (uint32_t s = 0; s < S; ++s) {
        std::vector<float> tmp(M * H);
        for (auto& v : tmp) v = dist(rng);
        st_bf[s] = to_bf16_vec(tmp);
        auto q = from_bf16_vec(st_bf[s]);
        st_norm[s].resize(M * H);
        for (uint32_t m = 0; m < M; ++m) {
            double ss = 0.0;
            for (uint32_t h = 0; h < H; ++h) ss += static_cast<double>(q[m * H + h]) * q[m * H + h];
            float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + 1e-6f);
            for (uint32_t h = 0; h < H; ++h) st_norm[s][m * H + h] = q[m * H + h] * inv;
        }
    }
    std::vector<float> query(H);
    for (auto& v : query) v = dist(rng);
    const float sc = 1.0f / std::sqrt(static_cast<float>(H));
    std::vector<float> ref(M * H, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<float> scs(S, 0.0f);
        float mx = -1e30f;
        for (uint32_t s = 0; s < S; ++s) {
            double dot = 0.0;
            for (uint32_t h = 0; h < H; ++h) dot += static_cast<double>(st_norm[s][m * H + h]) * query[h];
            scs[s] = static_cast<float>(dot) * sc;
            mx = std::max(mx, scs[s]);
        }
        double sum = 0.0;
        std::vector<float> p(S);
        for (uint32_t s = 0; s < S; ++s) { p[s] = std::exp(scs[s] - mx); sum += p[s]; }
        for (uint32_t h = 0; h < H; ++h) {
            double acc = 0.0;
            for (uint32_t s = 0; s < S; ++s) acc += (p[s] / sum) * st_norm[s][m * H + h];
            ref[m * H + h] = static_cast<float>(acc);
        }
    }

    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer cmd(CoreTopology{0, nc});
        // Call 1: save normalized state[1] -> offset 16384
        DepthMixConfig dm1;
        dm1.M = M; dm1.hidden = H; dm1.n_states = S; dm1.n_queries = 1;
        dm1.tag_act = 4; dm1.tag_aux = 13; dm1.offset_query = 0;
        for (uint32_t s = 0; s < S; ++s) dm1.state_offsets[s] = s * 4096u;
        dm1.out_offsets[0] = 12288u;
        dm1.save_norm_state_idx = 1;
        dm1.save_norm_out_offset = 16384u;
        dm1.barrier_msg_id = 0x18;
        emit_depth_mix_4core(cmd, dm1);

        // Call 2: reuse pre-normalized state[1] from offset 16384 with state_is_normed[1]=true!
        DepthMixConfig dm2 = dm1;
        dm2.save_norm_state_idx = -1;
        dm2.state_offsets[1] = 16384u;
        dm2.state_is_normed[1] = true;
        dm2.out_offsets[0] = 20480u;
        dm2.barrier_msg_id = 0x19;
        emit_depth_mix_4core(cmd, dm2);

        IsaEmulator emu;
        emu.alloc_region(4, 32768u, true, true);
        for (uint32_t s = 0; s < S; ++s) emu.write_region(4, s * 4096u, st_bf[s].data(), st_bf[s].size() * 2u);
        emu.alloc_region(13, 4096u, false, true);
        emu.write_region(13, 0, query.data(), query.size() * 4u);

        std::string lbl = "DepthMix_SaveReuseNorm_" + std::to_string(nc) + "core";
        verify_and_exec(cmd, emu, lbl.c_str());

        std::vector<uint16_t> out2(M * H);
        emu.read_region(4, 20480u, out2.data(), out2.size() * 2u);
        check_pass(lbl.c_str(), compare_f32(from_bf16_vec(out2), ref), 0.9998, 0.02f);
    }
}

} // namespace

int main() {
    test_nvfp4_repack_and_matmul();
    test_l2_clip_and_rmsnorm();
    test_depth_mix();
    test_depth_mix_save_and_reuse_norm();
    test_loop_control_blend();
    test_residual_shortconv();
    test_residual_shortconv_dyn_stride_and_precheck();
    test_rel_bias_fa();
    test_rel_bias_fa_reversed_plan_and_gqa_pack();
    test_situ_moe_nvfp4();
    test_situ_moe_cb_union_and_block_major();
#ifdef CV84X6_HAS_GGML_PLAN
    test_match_loop_transformer_graph();
#endif
    std::cout << "ALL test_jit_loop CHECKS PASSED!\n";
    return 0;
}
