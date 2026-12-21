#include "cv84x6/cpu_ref.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/jit_qwen4_primitives.hpp"
#include "cv84x6/runtime.hpp"
#include "cv84x6/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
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
    uint32_t uniform_u32(uint32_t lo, uint32_t hi) {
        return lo + static_cast<uint32_t>(next_u64() % (hi - lo + 1u));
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

std::vector<float> rand_f32(DetRng& rng, size_t n, float lo = -0.8f, float hi = 0.8f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.uniform_f32(lo, hi);
    return v;
}

Dq2PackedWeight make_rand_dq2(DetRng& rng, uint32_t N, uint32_t K,
                              uint32_t bits, uint32_t gsize, uint16_t sym_zp = 0) {
    Dq2PackedWeight p;
    p.N = N; p.K = K; p.group_size = gsize; p.weight_bits = bits; p.sym_zp_bf16 = sym_zp;
    const uint32_t ng = K / gsize;
    const size_t wbytes = static_cast<size_t>(N) * p.k_bytes();
    p.weights.resize(wbytes);
    for (size_t i = 0; i < wbytes; ++i) p.weights[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    if (sym_zp != 0) {
        p.scale_bf16.resize(static_cast<size_t>(N) * ng);
        for (auto& s : p.scale_bf16) s = f32_to_bf16(rng.uniform_f32(0.005f, 0.04f));
    } else if (bits == 6u) {
        p.scale_zp.resize(static_cast<size_t>(N) * ng);
        for (auto& s : p.scale_zp) {
            uint16_t s0 = f32_to_bf16(rng.uniform_f32(0.005f, 0.035f));
            uint16_t s1 = f32_to_bf16(rng.uniform_f32(0.005f, 0.035f));
            s = (static_cast<uint32_t>(s1) << 16) | s0;
        }
    } else {
        p.scale_zp.resize(static_cast<size_t>(N) * ng);
        const float zp_lo = (bits == 4u) ? 5.0f : ((bits == 5u) ? 10.0f : 115.0f);
        const float zp_hi = (bits == 4u) ? 10.0f : ((bits == 5u) ? 20.0f : 140.0f);
        for (auto& sz : p.scale_zp) {
            sz = pack_dq2_scale_zp(f32_to_bf16(rng.uniform_f32(0.005f, 0.04f)),
                                   f32_to_bf16(rng.uniform_f32(zp_lo, zp_hi)));
        }
    }
    return p;
}

std::vector<float> matmul_nt_f32(const std::vector<float>& x, const std::vector<float>& w,
                                 uint32_t M, uint32_t K, uint32_t N, const float* bias = nullptr) {
    std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc = bias ? static_cast<double>(bias[n]) : 0.0;
            const float* xm = x.data() + static_cast<size_t>(m) * K;
            const float* wn = w.data() + static_cast<size_t>(n) * K;
            for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(xm[k]) * wn[k];
            y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
    return y;
}

void pack_moe_sliced(const std::vector<Dq2PackedWeight>& exps,
                     const MoeSlicedWeightLayout& sl, std::vector<uint8_t>& buf) {
    buf.assign(sl.total_bytes, 0);
    for (uint32_t s = 0; s < sl.n_slices; ++s) {
        const uint32_t n0 = s * sl.slice_n;
        for (uint32_t e = 0; e < sl.n_experts; ++e) {
            const auto& pw = exps[e];
            std::memcpy(buf.data() + sl.w0_base + s * sl.w0_slice_stride + e * sl.w0_exp_stride,
                        pw.weights.data() + static_cast<size_t>(n0) * sl.p0_kb,
                        static_cast<size_t>(sl.slice_n) * sl.p0_kb);
            if (sl.p1_kb > 0) {
                std::memcpy(buf.data() + sl.w1_base + s * sl.w1_slice_stride + e * sl.w1_exp_stride,
                            pw.weights.data() + pw.plane1_byte_offset() + static_cast<size_t>(n0) * sl.p1_kb,
                            static_cast<size_t>(sl.slice_n) * sl.p1_kb);
            }
            const uint64_t qd = sl.q_base + s * sl.q_slice_stride + e * sl.q_exp_stride;
            if (pw.has_sym_scale_2b()) {
                std::memcpy(buf.data() + qd, pw.scale_bf16.data() + static_cast<size_t>(n0) * sl.ng,
                            static_cast<size_t>(sl.slice_n) * sl.ng * sizeof(uint16_t));
            } else {
                std::memcpy(buf.data() + qd, pw.scale_zp.data() + static_cast<size_t>(n0) * sl.ng,
                            static_cast<size_t>(sl.slice_n) * sl.ng * sizeof(uint32_t));
            }
        }
    }
}

void poison_ion(BareRuntime& rt, int mib) {
    if (mib <= 0) return;
    const size_t total = static_cast<size_t>(mib) * 1024ULL * 1024ULL;
    const size_t chunk = 64ULL * 1024ULL * 1024ULL;
    std::vector<uint32_t> pat(chunk / 4u, 0x7FFF7FFFu);
    std::vector<IonBuffer> slabs;
    size_t rem = total;
    while (rem > 0) {
        size_t cur = std::min(rem, chunk);
        IonBuffer b = rt.alloc_ion(cur);
        b.upload(pat.data(), cur, 0);
        slabs.push_back(std::move(b));
        rem -= cur;
    }
    slabs.clear();
}

struct FamilySummary {
    std::string name;
    int passed = 0;
    int failed = 0;
    double min_cos = 1.0;
    float max_abs = 0.0f;
    double elapsed_ms = 0.0;
};

bool check_result(const std::string& label, const std::vector<float>& ref,
                  const std::vector<float>& got, double min_cos, FamilySummary& sum) {
    AccuracyStats st = compute_accuracy(ref, got);
    sum.min_cos = std::min(sum.min_cos, st.cosine);
    sum.max_abs = std::max(sum.max_abs, st.max_abs_err);
    const bool ok = (st.nan_count == 0u && st.inf_count == 0u && st.cosine >= min_cos);
    if (ok) {
        sum.passed++;
    } else {
        sum.failed++;
        std::printf("  [FAIL] %s: cos=%.6f max_abs=%.6f nan=%u inf=%u\n",
                    label.c_str(), st.cosine, st.max_abs_err, st.nan_count, st.inf_count);
    }
    return ok;
}

IonBuffer alloc_poisoned_ion(BareRuntime& rt, size_t bytes) {
    const size_t sz = align_up_sz(std::max<size_t>(bytes, 4096u), 4096u);
    IonBuffer b = rt.alloc_ion(sz);
    std::vector<uint32_t> pat(sz / 4u, 0x7FC07FC0u);
    b.upload(pat.data(), sz, 0);
    return b;
}

void run_family_dq2(BareRuntime& rt, DetRng& rng, int iters, FamilySummary& sum) {
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t bits_pool[] = {4u, 5u, 6u, 8u};
    const uint32_t m_pool[] = {1u, 2u, 4u, 8u, 17u};
    const uint32_t n_pool[] = {37u, 73u, 128u, 131u, 192u, 256u, 384u};

    for (int i = 0; i < iters; ++i) {
        const uint32_t bits = bits_pool[i % 4];
        const uint32_t M = m_pool[rng.uniform_u32(0, 4)];
        const uint32_t K = (rng.next_u64() & 1u) ? 512u : 256u;
        const uint32_t N = n_pool[rng.uniform_u32(0, 6)];
        const uint16_t sym_zp = (bits == 4u && (i & 1)) ? kSymZpQ4_0
                              : (bits == 8u && (i & 1)) ? kSymZpQ8_0 : 0u;

        auto pw = make_rand_dq2(rng, N, K, bits, 32u, sym_zp);
        auto x_bf = f32_to_bf16_vec(rand_f32(rng, M * K, -0.7f, 0.7f));
        auto y_ref = matmul_nt_f32(bf16_to_f32_vec(x_bf), simulate_dq2_to_f32(pw), M, K, N);

        Dq2MatMulConfig cfg;
        cfg.M = M; cfg.K = K; cfg.N = N; cfg.weight_bits = bits; cfg.sym_zp_bf16 = sym_zp;
        auto cmd = jit_dq2_matmul_4core(cfg, nullptr, rt.num_cores(), rt.core_start());
        auto up = rt.upload_cmd_buffer(cmd);

        IonBuffer x_ion = alloc_poisoned_ion(rt, x_bf.size() * 2u);
        IonBuffer y_ion = alloc_poisoned_ion(rt, M * N * 2u);
        IonBuffer q_ion = alloc_poisoned_ion(rt, std::max(pw.scale_zp.size() * 4u, pw.scale_bf16.size() * 2u));
        IonBuffer w_ion = alloc_poisoned_ion(rt, pw.weights.size());
        x_ion.upload(x_bf.data(), x_bf.size() * 2u, 0);
        w_ion.upload(pw.weights.data(), pw.weights.size(), 0);
        if (pw.has_sym_scale_2b()) q_ion.upload(pw.scale_bf16.data(), pw.scale_bf16.size() * 2u, 0);
        else q_ion.upload(pw.scale_zp.data(), pw.scale_zp.size() * 4u, 0);

        MultiFullnetRequest req;
        up.fill_request(req);
        req.inputs = {
            {x_ion.device_addr(), make_tagged_addr(cfg.tag_input, 0), static_cast<uint32_t>(x_ion.size())},
            {q_ion.device_addr(), make_tagged_addr(cfg.tag_scale_zp, 0), static_cast<uint32_t>(q_ion.size())},
            {w_ion.device_addr(), make_tagged_addr(cfg.tag_weight, 0), static_cast<uint32_t>(w_ion.size())},
        };
        req.outputs = {
            {y_ion.device_addr(), make_tagged_addr(cfg.tag_output, 0), static_cast<uint32_t>(y_ion.size())},
        };
        rt.launch_sync(req);

        std::vector<uint16_t> y_got(M * N);
        y_ion.download(y_got.data(), y_got.size() * 2u, 0);
        std::string lbl = "dq2(W" + std::to_string(bits) + ",sym=" + std::to_string(sym_zp ? 1 : 0) +
                          ",M=" + std::to_string(M) + ",K=" + std::to_string(K) + ",N=" + std::to_string(N) +
                          "," + rt.topology().to_string() + ")";
        check_result(lbl, y_ref, bf16_to_f32_vec(y_got), 0.999, sum);
    }
    sum.elapsed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void run_family_bf16_and_glu(BareRuntime& rt, DetRng& rng, int iters, FamilySummary& sum) {
    auto t0 = std::chrono::steady_clock::now();
    const MatMulPostAct pacts[] = {MatMulPostAct::None, MatMulPostAct::GeluTanh, MatMulPostAct::GeluErf};
    const GluAct gacts[] = {GluAct::Silu, GluAct::GeluTanh, GluAct::GeluErf};

    for (int i = 0; i < iters; ++i) {
        const uint32_t M = (i % 3 == 0) ? 1u : ((i % 3 == 1) ? 4u : 8u);
        const uint32_t K = 256u, N = 256u;

        // 1. BF16 MatMul + Bias + PostAct + Residual
        {
            const MatMulPostAct act = pacts[i % 3];
            auto x_bf = f32_to_bf16_vec(rand_f32(rng, M * K, -0.6f, 0.6f));
            auto w_bf = f32_to_bf16_vec(rand_f32(rng, N * K, -0.4f, 0.4f));
            auto b_f = rand_f32(rng, N, -0.2f, 0.2f);
            auto r_bf = f32_to_bf16_vec(rand_f32(rng, M * N, -0.5f, 0.5f));
            auto ref = matmul_nt_f32(bf16_to_f32_vec(x_bf), bf16_to_f32_vec(w_bf), M, K, N, b_f.data());
            auto rf = bf16_to_f32_vec(r_bf);
            for (size_t k = 0; k < ref.size(); ++k) {
                float v = ref[k];
                if (act == MatMulPostAct::GeluTanh) v = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
                else if (act == MatMulPostAct::GeluErf) v = 0.5f * v * (1.0f + std::erf(v * 0.7071067812f));
                ref[k] = v + rf[k];
            }

            Bf16MatMulConfig bc;
            bc.M = M; bc.K = K; bc.N = N; bc.has_bias = true; bc.post_act = act; bc.fuse_residual = true;
            bc.offset_input = 0; bc.offset_output = 0x10000; bc.offset_residual = 0x20000;
            bc.offset_weight = 0; bc.offset_bias = 0x30000; bc.emit_barriers = true;
            MultiCoreCmdBuffer cmd(rt.topology());
            emit_bf16_matmul_4core(cmd, bc);
            cmd.finalize();
            auto up = rt.upload_cmd_buffer(cmd);

            IonBuffer act_ion = alloc_poisoned_ion(rt, 0x40000);
            IonBuffer w_ion = alloc_poisoned_ion(rt, 0x40000);
            act_ion.upload(x_bf.data(), x_bf.size() * 2u, bc.offset_input);
            act_ion.upload(r_bf.data(), r_bf.size() * 2u, bc.offset_residual);
            w_ion.upload(w_bf.data(), w_bf.size() * 2u, bc.offset_weight);
            w_ion.upload(b_f.data(), b_f.size() * 4u, bc.offset_bias);

            MultiFullnetRequest req;
            up.fill_request(req);
            req.inputs = {
                {act_ion.device_addr(), make_tagged_addr(4, 0), static_cast<uint32_t>(act_ion.size())},
                {w_ion.device_addr(), make_tagged_addr(9, 0), static_cast<uint32_t>(w_ion.size())},
            };
            rt.launch_sync(req);
            std::vector<uint16_t> got(M * N);
            act_ion.download(got.data(), got.size() * 2u, bc.offset_output);
            check_result("bf16_postact(" + rt.topology().to_string() + ")", ref, bf16_to_f32_vec(got), 0.999, sum);
        }

        // 2. Fused DQ2 Dual-Proj + SwiGLU / GEGLU + Softcap
        {
            const GluAct act = gacts[i % 3];
            auto x_bf = f32_to_bf16_vec(rand_f32(rng, M * K, -0.5f, 0.5f));
            auto pw_g = make_rand_dq2(rng, N, K, 4u, 32u);
            auto pw_u = make_rand_dq2(rng, N, K, 5u, 32u);
            auto xf = bf16_to_f32_vec(x_bf);
            auto gv = matmul_nt_f32(xf, simulate_dq2_to_f32(pw_g), M, K, N);
            auto uv = matmul_nt_f32(xf, simulate_dq2_to_f32(pw_u), M, K, N);
            std::vector<float> ref(M * N);
            for (size_t k = 0; k < ref.size(); ++k) {
                float a = gv[k];
                if (act == GluAct::Silu) a = a / (1.0f + std::exp(-a));
                else if (act == GluAct::GeluTanh) a = 0.5f * a * (1.0f + std::tanh(0.7978845608f * (a + 0.044715f * a * a * a)));
                else a = 0.5f * a * (1.0f + std::erf(a * 0.7071067812f));
                ref[k] = 3.0f * std::tanh((a * uv[k]) / 3.0f);
            }

            Dq2FusedSwiGluConfig fc;
            fc.M = M; fc.K = K; fc.N = N; fc.gate_bits = 4; fc.up_bits = 5; fc.act = act;
            fc.offset_input = 0; fc.offset_output = 0x10000;
            fc.offset_gate_w = 0; fc.offset_gate_q = 0x20000;
            fc.offset_up_w = 0x40000; fc.offset_up_q = 0x60000;
            fc.emit_barriers = true;

            LogitSoftcapConfig sc;
            sc.M = M; sc.N = N; sc.cap = 3.0f;
            sc.tag_input = 4; sc.tag_output = 4;
            sc.offset_input = 0x10000; sc.offset_output = 0x20000;

            MultiCoreCmdBuffer cmd(rt.topology());
            emit_dq2_fused_swiglu_4core(cmd, fc);
            emit_logit_softcap_4core(cmd, sc);
            cmd.finalize();
            auto up = rt.upload_cmd_buffer(cmd);

            IonBuffer act_ion = alloc_poisoned_ion(rt, 0x30000);
            IonBuffer w_ion = alloc_poisoned_ion(rt, 0x80000);
            act_ion.upload(x_bf.data(), x_bf.size() * 2u, 0);
            w_ion.upload(pw_g.weights.data(), pw_g.weights.size(), fc.offset_gate_w);
            w_ion.upload(pw_g.scale_zp.data(), pw_g.scale_zp.size() * 4u, fc.offset_gate_q);
            w_ion.upload(pw_u.weights.data(), pw_u.weights.size(), fc.offset_up_w);
            w_ion.upload(pw_u.scale_zp.data(), pw_u.scale_zp.size() * 4u, fc.offset_up_q);

            MultiFullnetRequest req;
            up.fill_request(req);
            req.inputs = {
                {act_ion.device_addr(), make_tagged_addr(4, 0), static_cast<uint32_t>(act_ion.size())},
                {w_ion.device_addr(), make_tagged_addr(9, 0), static_cast<uint32_t>(w_ion.size())},
            };
            rt.launch_sync(req);
            std::vector<uint16_t> got(M * N);
            act_ion.download(got.data(), got.size() * 2u, sc.offset_output);
            check_result("fused_glu_softcap(" + rt.topology().to_string() + ")", ref, bf16_to_f32_vec(got), 0.999, sum);
        }
    }
    sum.elapsed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void run_family_gqa_and_gdn_cb(BareRuntime& rt, DetRng& rng, FamilySummary& sum) {
    auto t0 = std::chrono::steady_clock::now();

    // 1. GQA Attention with QK-Norm + V-Norm + Separate Gate + B=4 CB multi-stream isolation
    {
        const uint32_t n_streams = 4, M = n_streams, n_h = 8, n_kv = 4, D = 64, max_seq = 64, kv_b = 64;
        const uint32_t stream_pos[4] = {2, 6, 4, 8};
        auto q_bf = f32_to_bf16_vec(rand_f32(rng, M * n_h * D, -0.5f, 0.5f));
        auto g_bf = f32_to_bf16_vec(rand_f32(rng, M * n_h * D, -1.0f, 1.0f));
        auto k_bf = f32_to_bf16_vec(rand_f32(rng, M * n_kv * D, -0.5f, 0.5f));
        auto v_bf = f32_to_bf16_vec(rand_f32(rng, M * n_kv * D, -0.5f, 0.5f));
        auto qnw = rand_f32(rng, D, 0.7f, 1.3f);
        auto knw = rand_f32(rng, D, 0.7f, 1.3f);

        const size_t kv_stream_elems = static_cast<size_t>(n_kv) * max_seq * D;
        const size_t kv_stream_bytes = align_up_sz(kv_stream_elems * 2u, 4096u);
        std::vector<uint16_t> kc_all(n_streams * (kv_stream_bytes / 2u), 0);
        std::vector<uint16_t> vc_all(n_streams * (kv_stream_bytes / 2u), 0);
        for (uint32_t s = 0; s < n_streams; ++s) {
            for (uint32_t h = 0; h < n_kv; ++h) {
                for (uint32_t p = 0; p < stream_pos[s]; ++p) {
                    for (uint32_t d = 0; d < D; ++d) {
                        kc_all[s * (kv_stream_bytes / 2u) + (h * max_seq + p) * D + d] = f32_to_bf16(rng.uniform_f32(-0.5f, 0.5f));
                        vc_all[s * (kv_stream_bytes / 2u) + (h * max_seq + p) * D + d] = f32_to_bf16(rng.uniform_f32(-0.5f, 0.5f));
                    }
                }
            }
        }

        auto rl = plan_rope_mask_layout(M, D, kv_b);
        std::vector<uint8_t> rope_buf(rl.total_bytes, 0);
        float* cos_p = reinterpret_cast<float*>(rope_buf.data() + rl.cos_off);
        float* sin_p = reinterpret_cast<float*>(rope_buf.data() + rl.sin_off);
        float* mask_p = reinterpret_cast<float*>(rope_buf.data() + rl.mask_off);
        for (uint32_t s = 0; s < n_streams; ++s) {
            for (uint32_t d = 0; d < D / 2u; ++d) {
                float inv_f = std::pow(10000.0f, -2.0f * d / static_cast<float>(D));
                float ang = static_cast<float>(stream_pos[s]) * inv_f;
                cos_p[s * (D / 2u) + d] = std::cos(ang);
                sin_p[s * (D / 2u) + d] = std::sin(ang);
            }
            for (uint32_t p = 0; p < kv_b; ++p) {
                mask_p[s * kv_b + p] = (p <= stream_pos[s]) ? 0.0f : -1e9f;
            }
        }

        // Pure FP32 reference per independent stream (verifies 0 cross-slot leakage!)
        auto qf = bf16_to_f32_vec(q_bf), gf = bf16_to_f32_vec(g_bf);
        auto kf = bf16_to_f32_vec(k_bf), vf = bf16_to_f32_vec(v_bf);
        auto kcf = bf16_to_f32_vec(kc_all), vcf = bf16_to_f32_vec(vc_all);
        auto rms_rope = [&](float* vec, const float* w, const float* cp, const float* sp) {
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(vec[d]) * vec[d];
            float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + 1e-6f);
            for (uint32_t d = 0; d < D; ++d) vec[d] *= inv * (w ? w[d] : 1.0f);
            if (cp && sp) {
                for (uint32_t d = 0; d < D / 2u; ++d) {
                    float a = vec[d], b = vec[d + D / 2u];
                    vec[d] = a * cp[d] - b * sp[d];
                    vec[d + D / 2u] = b * cp[d] + a * sp[d];
                }
            }
        };
        std::vector<float> ref_out(M * n_h * D, 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (uint32_t s = 0; s < n_streams; ++s) {
            const size_t sb = s * (kv_stream_bytes / 2u);
            for (uint32_t h = 0; h < n_h; ++h)
                rms_rope(&qf[(s * n_h + h) * D], qnw.data(), cos_p + s * (D / 2u), sin_p + s * (D / 2u));
            for (uint32_t h = 0; h < n_kv; ++h) {
                float* kp = &kf[(s * n_kv + h) * D];
                float* vp = &vf[(s * n_kv + h) * D];
                rms_rope(kp, knw.data(), cos_p + s * (D / 2u), sin_p + s * (D / 2u));
                rms_rope(vp, nullptr, nullptr, nullptr);
                for (uint32_t d = 0; d < D; ++d) {
                    kcf[sb + (h * max_seq + stream_pos[s]) * D + d] = kp[d];
                    vcf[sb + (h * max_seq + stream_pos[s]) * D + d] = vp[d];
                }
            }
            for (uint32_t h = 0; h < n_h; ++h) {
                const uint32_t hkv = h / (n_h / n_kv);
                std::vector<float> sc(kv_b);
                float mx = -1e30f;
                for (uint32_t p = 0; p < kv_b; ++p) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += qf[(s * n_h + h) * D + d] * kcf[sb + (hkv * max_seq + p) * D + d];
                    sc[p] = static_cast<float>(dot) * scale + mask_p[s * kv_b + p];
                    if (sc[p] > mx) mx = sc[p];
                }
                double sm = 0.0;
                for (uint32_t p = 0; p < kv_b; ++p) { sc[p] = std::exp(sc[p] - mx); sm += sc[p]; }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t p = 0; p < kv_b; ++p) acc += (sc[p] / sm) * vcf[sb + (hkv * max_seq + p) * D + d];
                    float sig = 1.0f / (1.0f + std::exp(-gf[(s * n_h + h) * D + d]));
                    ref_out[(s * n_h + h) * D + d] = static_cast<float>(acc) * sig;
                }
            }
        }

        GqaAttentionConfig ac;
        ac.M = M; ac.kv_bucket = kv_b; ac.max_seq = max_seq;
        ac.n_heads = n_h; ac.n_kv_heads = n_kv; ac.head_dim = D;
        ac.has_qk_norm = true; ac.has_v_norm = true;
        ac.attn_output_gate = true; ac.attn_output_gate_separate = true;
        ac.n_streams = n_streams;
        ac.kv_read_stream_stride = kv_stream_bytes;
        ac.per_token_kv_write = true;
        for (uint32_t s = 0; s < n_streams; ++s) {
            ac.kv_write_tags[s] = static_cast<uint8_t>(11 + s);
        }
        ac.offset_kv_k_read = 0;
        ac.offset_kv_v_read = 0;
        ac.offset_kv_k_write = 0;
        ac.offset_kv_v_write = n_streams * kv_stream_bytes;
        ac.offset_q = 0x0; ac.offset_attn_gate = 0x4000;
        ac.offset_k = 0x8000; ac.offset_v = 0xC000; ac.offset_out = 0x10000;
        ac.offset_q_norm_w = 0; ac.offset_k_norm_w = 0x1000;
        ac.offset_rope_cos = rl.cos_off; ac.offset_rope_sin = rl.sin_off; ac.offset_attn_mask = rl.mask_off;

        MultiCoreCmdBuffer cmd(rt.topology());
        emit_gqa_attention_4core(cmd, ac);
        cmd.finalize();
        auto up = rt.upload_cmd_buffer(cmd);

        IonBuffer act_ion = alloc_poisoned_ion(rt, 0x20000);
        const size_t kv_half_bytes = n_streams * kv_stream_bytes;
        IonBuffer kv_ion = alloc_poisoned_ion(rt, 2u * kv_half_bytes);
        IonBuffer w_ion = alloc_poisoned_ion(rt, 0x4000);
        IonBuffer r_ion = alloc_poisoned_ion(rt, rope_buf.size());
        act_ion.upload(q_bf.data(), q_bf.size() * 2u, ac.offset_q);
        act_ion.upload(g_bf.data(), g_bf.size() * 2u, ac.offset_attn_gate);
        act_ion.upload(k_bf.data(), k_bf.size() * 2u, ac.offset_k);
        act_ion.upload(v_bf.data(), v_bf.size() * 2u, ac.offset_v);
        kv_ion.upload(kc_all.data(), kv_half_bytes, 0);
        kv_ion.upload(vc_all.data(), kv_half_bytes, kv_half_bytes);
        w_ion.upload(qnw.data(), qnw.size() * 4u, ac.offset_q_norm_w);
        w_ion.upload(knw.data(), knw.size() * 4u, ac.offset_k_norm_w);
        r_ion.upload(rope_buf.data(), rope_buf.size(), 0);

        MultiFullnetRequest req;
        up.fill_request(req);
        req.inputs = {
            {act_ion.device_addr(), make_tagged_addr(4, 0), static_cast<uint32_t>(act_ion.size())},
            {kv_ion.device_addr(), make_tagged_addr(5, 0), static_cast<uint32_t>(kv_half_bytes)},
            {kv_ion.device_addr() + kv_half_bytes, make_tagged_addr(6, 0), static_cast<uint32_t>(kv_half_bytes)},
            {w_ion.device_addr(), make_tagged_addr(9, 0), static_cast<uint32_t>(w_ion.size())},
            {r_ion.device_addr(), make_tagged_addr(10, 0), static_cast<uint32_t>(r_ion.size())},
        };
        for (uint32_t s = 0; s < n_streams; ++s) {
            const uint64_t off = static_cast<uint64_t>(s) * kv_stream_bytes + static_cast<uint64_t>(stream_pos[s]) * D * 2u;
            req.inputs.push_back({
                kv_ion.device_addr() + off,
                make_tagged_addr(static_cast<uint8_t>(11 + s), 0),
                static_cast<uint32_t>(kv_ion.size() - off),
            });
        }
        rt.launch_sync(req);
        std::vector<uint16_t> got(M * n_h * D);
        act_ion.download(got.data(), got.size() * 2u, ac.offset_out);
        check_result("gqa_cb_B4(" + rt.topology().to_string() + ")", ref_out, bf16_to_f32_vec(got), 0.999, sum);
    }

    // 2. GDN Multi-Slot CB B=4 (0 cross-slot leakage!)
    {
        const uint32_t nk = 4, nv = 8, D = 128, ck = 4, n_seqs = 4, M = n_seqs;
        const uint32_t key_dim = nk * D, val_dim = nv * D, conv_dim = 2u * key_dim + val_dim;
        auto qkv_bf = f32_to_bf16_vec(rand_f32(rng, M * conv_dim, -0.4f, 0.4f));
        auto z_bf = f32_to_bf16_vec(rand_f32(rng, M * val_dim, -0.7f, 0.7f));
        auto a_bf = f32_to_bf16_vec(rand_f32(rng, M * nv, -0.5f, 0.5f));
        auto b_bf = f32_to_bf16_vec(rand_f32(rng, M * nv, -0.5f, 0.5f));
        auto cw = rand_f32(rng, ck * conv_dim, -0.3f, 0.3f);
        auto na = rand_f32(rng, nv, -0.4f, -0.05f);
        auto dtb = rand_f32(rng, nv, -0.2f, 0.2f);
        auto snw = rand_f32(rng, D, 0.7f, 1.3f);
        auto cs = rand_f32(rng, n_seqs * ck * conv_dim, -0.2f, 0.2f);
        auto rs = rand_f32(rng, n_seqs * nv * D * D, -0.1f, 0.1f);

        auto qkvf = bf16_to_f32_vec(qkv_bf), zf = bf16_to_f32_vec(z_bf);
        auto af = bf16_to_f32_vec(a_bf), bf = bf16_to_f32_vec(b_bf);
        std::vector<float> ref(M * val_dim, 0.0f);
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const float* cs_s = cs.data() + s * ck * conv_dim;
            const float* qm = qkvf.data() + s * conv_dim;
            std::vector<float> qa(conv_dim, 0.0f);
            for (uint32_t c = 0; c < conv_dim; ++c) {
                double acc = 0.0;
                for (uint32_t k = 0; k < ck - 1u; ++k) acc += cs_s[(k + 1u) * conv_dim + c] * cw[k * conv_dim + c];
                acc += qm[c] * cw[(ck - 1u) * conv_dim + c];
                float v = static_cast<float>(acc);
                qa[c] = v / (1.0f + std::exp(-v));
            }
            const float qs = 1.0f / std::sqrt(static_cast<float>(D));
            for (uint32_t kh = 0; kh < nk; ++kh) {
                double qn = 0.0, kn = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    qn += qa[kh * D + d] * qa[kh * D + d];
                    kn += qa[key_dim + kh * D + d] * qa[key_dim + kh * D + d];
                }
                float qi = qs / std::sqrt(static_cast<float>(qn) + 1e-6f);
                float ki = 1.0f / std::sqrt(static_cast<float>(kn) + 1e-6f);
                for (uint32_t d = 0; d < D; ++d) { qa[kh * D + d] *= qi; qa[key_dim + kh * D + d] *= ki; }
            }
            for (uint32_t vh = 0; vh < nv; ++vh) {
                const uint32_t kh = vh % nk;
                float ai = af[s * nv + vh] + dtb[vh];
                float sp = (ai > 0.0f ? ai : 0.0f) + std::log1p(std::exp(-std::fabs(ai)));
                float eg = std::exp(na[vh] * sp);
                float bt = 1.0f / (1.0f + std::exp(-bf[s * nv + vh]));
                std::vector<float> S(rs.begin() + (s * nv + vh) * D * D, rs.begin() + (s * nv + vh + 1u) * D * D);
                const float* qh = qa.data() + kh * D;
                const float* khp = qa.data() + key_dim + kh * D;
                const float* vhp = qa.data() + 2u * key_dim + vh * D;
                std::vector<float> o(D, 0.0f);
                for (uint32_t vi = 0; vi < D; ++vi) {
                    double kvm = 0.0;
                    for (uint32_t ki = 0; ki < D; ++ki) { S[vi * D + ki] *= eg; kvm += S[vi * D + ki] * khp[ki]; }
                    float dl = (vhp[vi] - static_cast<float>(kvm)) * bt;
                    double ov = 0.0;
                    for (uint32_t ki = 0; ki < D; ++ki) { S[vi * D + ki] += dl * khp[ki]; ov += S[vi * D + ki] * qh[ki]; }
                    o[vi] = static_cast<float>(ov);
                }
                double ss = 0.0;
                for (uint32_t d = 0; d < D; ++d) ss += o[d] * o[d];
                float ri = 1.0f / std::sqrt(static_cast<float>(ss / D) + 1e-6f);
                for (uint32_t d = 0; d < D; ++d) {
                    float zv = zf[(s * nv + vh) * D + d];
                    ref[(s * nv + vh) * D + d] = o[d] * ri * snw[d] * (zv / (1.0f + std::exp(-zv)));
                }
            }
        }

        auto nl = plan_neuron_layout(M, 256, 256, 4, 4, 64, false, nk, nv, D);
        GdnCoreConfig gc;
        gc.M = M; gc.n_seqs = n_seqs; gc.num_k_heads = nk; gc.num_v_heads = nv; gc.head_dim = D; gc.conv_kernel = ck;
        gc.offset_qkv = nl.gdn_qkv; gc.offset_z = nl.gdn_z; gc.offset_alpha = nl.gdn_alpha; gc.offset_beta = nl.gdn_beta;
        gc.offset_conv_buf = nl.gdn_conv_buf; gc.offset_qkv_act = nl.gdn_qkv_act; gc.offset_gb_buf = nl.gdn_gb_buf;
        gc.offset_o_buf = nl.gdn_o_buf; gc.offset_out = nl.attn_out;
        gc.offset_conv_w = 0;
        gc.offset_neg_a = align_up_sz(cw.size() * 4u, 256u);
        gc.offset_dt_bias = gc.offset_neg_a + 256u;
        gc.offset_ssm_norm = gc.offset_dt_bias + 256u;
        gc.conv_state_slot_stride = ck * conv_dim * 4u;
        gc.rec_state_slot_stride = nv * D * D * 4u;

        MultiCoreCmdBuffer cmd(rt.topology());
        emit_gdn_core_4core(cmd, gc);
        cmd.finalize();
        auto up = rt.upload_cmd_buffer(cmd);

        IonBuffer act_ion = alloc_poisoned_ion(rt, nl.total_bytes);
        IonBuffer w_ion = alloc_poisoned_ion(rt, gc.offset_ssm_norm + D * 4u);
        IonBuffer cs_ion = alloc_poisoned_ion(rt, cs.size() * 4u);
        IonBuffer rs_ion = alloc_poisoned_ion(rt, rs.size() * 4u);
        act_ion.upload(qkv_bf.data(), qkv_bf.size() * 2u, gc.offset_qkv);
        act_ion.upload(z_bf.data(), z_bf.size() * 2u, gc.offset_z);
        act_ion.upload(a_bf.data(), a_bf.size() * 2u, gc.offset_alpha);
        act_ion.upload(b_bf.data(), b_bf.size() * 2u, gc.offset_beta);
        w_ion.upload(cw.data(), cw.size() * 4u, gc.offset_conv_w);
        w_ion.upload(na.data(), na.size() * 4u, gc.offset_neg_a);
        w_ion.upload(dtb.data(), dtb.size() * 4u, gc.offset_dt_bias);
        w_ion.upload(snw.data(), snw.size() * 4u, gc.offset_ssm_norm);
        cs_ion.upload(cs.data(), cs.size() * 4u, 0);
        rs_ion.upload(rs.data(), rs.size() * 4u, 0);

        MultiFullnetRequest req;
        up.fill_request(req);
        req.inputs = {
            {act_ion.device_addr(), make_tagged_addr(gc.tag_act, 0), static_cast<uint32_t>(act_ion.size())},
            {w_ion.device_addr(), make_tagged_addr(gc.tag_weights, 0), static_cast<uint32_t>(w_ion.size())},
            {cs_ion.device_addr(), make_tagged_addr(gc.tag_conv_state, 0), static_cast<uint32_t>(cs_ion.size())},
            {rs_ion.device_addr(), make_tagged_addr(gc.tag_rec_state, 0), static_cast<uint32_t>(rs_ion.size())},
        };
        rt.launch_sync(req);
        std::vector<uint16_t> got(M * val_dim);
        act_ion.download(got.data(), got.size() * 2u, gc.offset_out);
        check_result("gdn_cb_B4(" + rt.topology().to_string() + ")", ref, bf16_to_f32_vec(got), 0.999, sum);
    }
    sum.elapsed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void run_family_moe_and_primitives(BareRuntime& rt, DetRng& rng, FamilySummary& sum) {
    auto t0 = std::chrono::steady_clock::now();

    // 1. Sparse MoE On-Chip Router + TopK + 1-Launch GDMA_gather (top_k=4, E=16)
    {
        const uint32_t H = 256, FFN_E = 128, E = 16, K_TOP = 4;
        std::vector<Dq2PackedWeight> ge, ue, de;
        for (uint32_t e = 0; e < E; ++e) {
            ge.push_back(make_rand_dq2(rng, FFN_E, H, 4u, 32u));
            ue.push_back(make_rand_dq2(rng, FFN_E, H, 4u, 32u));
            de.push_back(make_rand_dq2(rng, H, FFN_E, 4u, 32u));
        }
        MoeSlicedWeightLayout sl_g, sl_u, sl_d;
        plan_moe_sliced_weight_layout(FFN_E, H, E, 4u, 32u, 0, sl_g);
        plan_moe_sliced_weight_layout(FFN_E, H, E, 4u, 32u, 0, sl_u);
        plan_moe_sliced_weight_layout(H, FFN_E, E, 4u, 32u, 0, sl_d);
        std::vector<uint8_t> bg, bu, bd;
        pack_moe_sliced(ge, sl_g, bg); pack_moe_sliced(ue, sl_u, bu); pack_moe_sliced(de, sl_d, bd);

        const uint64_t og = 0;
        const uint64_t ou = align_up_sz(og + bg.size(), 4096u);
        const uint64_t od = align_up_sz(ou + bu.size(), 4096u);
        const uint64_t orot = align_up_sz(od + bd.size(), 4096u);
        auto sh = [](MoeSlicedWeightLayout l, uint64_t b) { l.w0_base += b; if (l.p1_kb) l.w1_base += b; l.q_base += b; return l; };

        auto wr_bf = f32_to_bf16_vec(rand_f32(rng, E * H, -0.4f, 0.4f));
        auto x_bf = f32_to_bf16_vec(rand_f32(rng, H, -0.5f, 0.5f));
        auto h_bf = f32_to_bf16_vec(rand_f32(rng, H, -0.5f, 0.5f));
        std::vector<uint32_t> iota(E);
        for (uint32_t e = 0; e < E; ++e) iota[e] = e;

        auto xf = bf16_to_f32_vec(x_bf), ref = bf16_to_f32_vec(h_bf);
        auto rlog = matmul_nt_f32(xf, bf16_to_f32_vec(wr_bf), 1u, H, E);
        MoeRoutingParams rp; rp.n_experts = E; rp.top_k = K_TOP; rp.gating_func = MoeGatingFunc::Softmax; rp.normalize_weights = true;
        auto rt_res = moe_route_tokens(rlog.data(), 1u, rp, false);
        for (uint32_t k = 0; k < K_TOP; ++k) {
            uint32_t eid = rt_res.expert_ids[k]; float ew = rt_res.expert_weights[k];
            auto gv = matmul_nt_f32(xf, simulate_dq2_to_f32(ge[eid]), 1u, H, FFN_E);
            auto uv = matmul_nt_f32(xf, simulate_dq2_to_f32(ue[eid]), 1u, H, FFN_E);
            std::vector<float> sw(FFN_E);
            for (uint32_t j = 0; j < FFN_E; ++j) sw[j] = (gv[j] / (1.0f + std::exp(-gv[j]))) * uv[j];
            auto dv = matmul_nt_f32(sw, simulate_dq2_to_f32(de[eid]), 1u, FFN_E, H);
            for (uint32_t j = 0; j < H; ++j) ref[j] += ew * dv[j];
        }

        MultiCoreCmdBuffer cmd(rt.topology());
        uint16_t msg = 0x18;
        MoeRouterTopKConfig rc;
        rc.hidden_size = H; rc.n_experts = E; rc.top_k = K_TOP;
        rc.offset_weight = orot; rc.offset_router_scores = 0x8000; rc.offset_top_idx_eu = 0x9000; rc.offset_top_w_eu = 0xA000;
        emit_moe_router_topk_4core(cmd, rc, msg);
        MoeFfnOnChipDecodeConfig oc;
        oc.hidden_size = H; oc.ffn_exp_size = FFN_E; oc.n_experts = E; oc.top_k = K_TOP;
        oc.gate_bits = 4; oc.up_bits = 4; oc.down_bits = 4;
        oc.gate_sliced = sh(sl_g, og); oc.up_sliced = sh(sl_u, ou); oc.down_sliced = sh(sl_d, od);
        oc.offset_top_idx_eu = rc.offset_top_idx_eu; oc.offset_top_w_eu = rc.offset_top_w_eu;
        oc.offset_norm_x = 0; oc.offset_hidden = 0x1000; oc.offset_moe_swiglu = 0x2000;
        emit_moe_ffn_decode_onchip_4core(cmd, oc, msg);
        cmd.finalize();
        auto up = rt.upload_cmd_buffer(cmd);

        IonBuffer act_ion = alloc_poisoned_ion(rt, 0x20000);
        IonBuffer w_ion = alloc_poisoned_ion(rt, orot + wr_bf.size() * 2u);
        IonBuffer aux_ion = alloc_poisoned_ion(rt, 4096u);
        act_ion.upload(x_bf.data(), x_bf.size() * 2u, 0);
        act_ion.upload(h_bf.data(), h_bf.size() * 2u, oc.offset_hidden);
        w_ion.upload(bg.data(), bg.size(), og);
        w_ion.upload(bu.data(), bu.size(), ou);
        w_ion.upload(bd.data(), bd.size(), od);
        w_ion.upload(wr_bf.data(), wr_bf.size() * 2u, orot);
        aux_ion.upload(iota.data(), iota.size() * 4u, 0);

        MultiFullnetRequest req;
        up.fill_request(req);
        req.inputs = {
            {act_ion.device_addr(), make_tagged_addr(4, 0), static_cast<uint32_t>(act_ion.size())},
            {w_ion.device_addr(), make_tagged_addr(9, 0), static_cast<uint32_t>(w_ion.size())},
            {aux_ion.device_addr(), make_tagged_addr(13, 0), static_cast<uint32_t>(aux_ion.size())},
        };
        rt.launch_sync(req);
        std::vector<uint16_t> got(H);
        act_ion.download(got.data(), got.size() * 2u, oc.offset_hidden);
        check_result("moe_onchip_E16_K4(" + rt.topology().to_string() + ")", ref, bf16_to_f32_vec(got), 0.999, sum);
    }

    // 2. HC + QSA + PLE
    {
        const uint32_t M = 2, H = 128, HC = 2, PE = 128, CK = 4, DIL = 2;
        const uint32_t hist = (CK - 1u) * DIL;
        auto ple_bf = f32_to_bf16_vec(rand_f32(rng, M * PE, -0.5f, 0.5f));
        auto res_bf = f32_to_bf16_vec(rand_f32(rng, M * HC * H, -0.5f, 0.5f));
        auto wk_bf = f32_to_bf16_vec(rand_f32(rng, HC * H * PE, -0.4f, 0.4f));
        auto wv_bf = f32_to_bf16_vec(rand_f32(rng, H * PE, -0.4f, 0.4f));
        auto nk = rand_f32(rng, HC * H, 0.7f, 1.3f);
        auto nq = rand_f32(rng, HC * H, 0.7f, 1.3f);
        auto nc = rand_f32(rng, HC * H, 0.7f, 1.3f);
        auto cw = rand_f32(rng, CK * HC * H, -0.3f, 0.3f);
        auto cs = rand_f32(rng, hist * HC * H, -0.2f, 0.2f);
        auto cs_ref = cs;
        std::vector<float> ref(M * HC * H);
        ple_layer_ref_f32(bf16_to_f32_vec(ple_bf).data(), bf16_to_f32_vec(res_bf).data(),
                          bf16_to_f32_vec(wk_bf).data(), bf16_to_f32_vec(wv_bf).data(),
                          nk.data(), nq.data(), nc.data(), cw.data(), cs_ref.data(),
                          M, 1u, H, HC, PE, CK, DIL, 1e-6f, ref.data());

        PleLayerConfig pl;
        pl.M = M; pl.hidden_size = H; pl.hc_mult = HC; pl.ple_emb_dim = PE;
        pl.conv_kernel = CK; pl.conv_dilation = DIL; pl.kv_weights_are_bf16 = true;
        pl.offset_ple_emb = 0x0; pl.offset_res_hc = 0x4000;
        pl.offset_key = 0x8000; pl.offset_value = 0xC000; pl.offset_conv_buf = 0x10000;
        pl.offset_w_key = 0x0; pl.offset_w_value = 0x20000;
        pl.offset_norm_key = 0x30000; pl.offset_norm_query = 0x32000; pl.offset_norm_conv = 0x34000;

        MultiCoreCmdBuffer cmd(rt.topology());
        emit_ple_layer_4core(cmd, pl);
        cmd.finalize();
        auto up = rt.upload_cmd_buffer(cmd);

        IonBuffer act_ion = alloc_poisoned_ion(rt, 0x30000);
        IonBuffer w_ion = alloc_poisoned_ion(rt, 0x40000);
        IonBuffer cw_ion = alloc_poisoned_ion(rt, cw.size() * 4u);
        IonBuffer cs_ion = alloc_poisoned_ion(rt, cs.size() * 4u);
        act_ion.upload(ple_bf.data(), ple_bf.size() * 2u, pl.offset_ple_emb);
        act_ion.upload(res_bf.data(), res_bf.size() * 2u, pl.offset_res_hc);
        w_ion.upload(wk_bf.data(), wk_bf.size() * 2u, pl.offset_w_key);
        w_ion.upload(wv_bf.data(), wv_bf.size() * 2u, pl.offset_w_value);
        w_ion.upload(nk.data(), nk.size() * 4u, pl.offset_norm_key);
        w_ion.upload(nq.data(), nq.size() * 4u, pl.offset_norm_query);
        w_ion.upload(nc.data(), nc.size() * 4u, pl.offset_norm_conv);
        cw_ion.upload(cw.data(), cw.size() * 4u, 0);
        cs_ion.upload(cs.data(), cs.size() * 4u, 0);

        MultiFullnetRequest req;
        up.fill_request(req);
        req.inputs = {
            {act_ion.device_addr(), make_tagged_addr(pl.tag_act, 0), static_cast<uint32_t>(act_ion.size())},
            {w_ion.device_addr(), make_tagged_addr(pl.tag_weights, 0), static_cast<uint32_t>(w_ion.size())},
            {cw_ion.device_addr(), make_tagged_addr(pl.tag_conv_w, 0), static_cast<uint32_t>(cw_ion.size())},
            {cs_ion.device_addr(), make_tagged_addr(pl.tag_conv_state, 0), static_cast<uint32_t>(cs_ion.size())},
        };
        rt.launch_sync(req);
        std::vector<uint16_t> got(M * HC * H);
        act_ion.download(got.data(), got.size() * 2u, pl.offset_res_hc);
        check_result("ple_dilated_conv(" + rt.topology().to_string() + ")", ref, bf16_to_f32_vec(got), 0.999, sum);
    }
    sum.elapsed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed = 20261222ULL;
    int iters = 12;
    int poison_mib = 1024;
    std::string cores_arg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed" && i + 1 < argc) {
            seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (a == "--iters" && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (a == "--poison-mib" && i + 1 < argc) {
            poison_mib = std::atoi(argv[++i]);
        } else if (a == "--cores" && i + 1 < argc) {
            cores_arg = argv[++i];
        } else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s [--seed N] [--iters K] [--poison-mib M] [--cores SPEC]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    std::vector<CoreTopology> topos;
    if (!cores_arg.empty()) {
        topos.push_back(parse_core_list(cores_arg));
    } else {
        topos = {
            CoreTopology{0, 1, true},
            CoreTopology{3, 1, true},
            CoreTopology{0, 2, true},
            CoreTopology{2, 2, true},
            CoreTopology{0, 4, true},
        };
    }

    auto t_start = std::chrono::steady_clock::now();
    std::printf("=== [G7-A] CV84X6 On-Silicon Deterministic Operator Fuzz ===\n");
    std::printf("  seed=%llu  iters=%d  poison_mib=%d  topologies=%zu\n",
                static_cast<unsigned long long>(seed), iters, poison_mib, topos.size());

    size_t ion_free_start = 0, ion_total = 0;
    {
        BareRuntime probe_rt(0, "/opt/sophon/libsophon-current/lib/tpu_module/libfirmware_core.so",
                             CoreTopology{0, 4, true});
        probe_rt.query_ion_memory(ion_free_start, ion_total);
        if (poison_mib > 0) {
            std::printf("  Poisoning %d MiB ION with 0x7FFF7FFF...\n", poison_mib);
            std::fflush(stdout);
            poison_ion(probe_rt, poison_mib);
        }
    }

    DetRng rng(seed);
    FamilySummary f_dq2{"dq2_matmul_all_bits_tails"};
    FamilySummary f_bf16{"bf16_postact_and_fused_glu"};
    FamilySummary f_cb{"gqa_and_gdn_cb_B4"};
    FamilySummary f_moe{"sparse_moe_gather_and_ple"};

    const int dq2_per_topo = std::max(4, iters);
    const int glu_per_topo = std::max(2, (iters + 1) / 2);

    for (const auto& topo : topos) {
        std::printf("  -> Topology %s ...\n", topo.to_string().c_str());
        std::fflush(stdout);
        BareRuntime rt(0, "/opt/sophon/libsophon-current/lib/tpu_module/libfirmware_core.so", topo);
        run_family_dq2(rt, rng, dq2_per_topo, f_dq2);
        run_family_bf16_and_glu(rt, rng, glu_per_topo, f_bf16);
        run_family_gqa_and_gdn_cb(rt, rng, f_cb);
        run_family_moe_and_primitives(rt, rng, f_moe);
    }

    size_t ion_free_end = 0;
    {
        BareRuntime probe_rt(0, "/opt/sophon/libsophon-current/lib/tpu_module/libfirmware_core.so",
                             CoreTopology{0, 4, true});
        probe_rt.query_ion_memory(ion_free_end, ion_total);
    }
    const int64_t ion_delta = static_cast<int64_t>(ion_free_start) - static_cast<int64_t>(ion_free_end);

    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("\n--- [G7-A] Silicon Fuzz Summary (%.2fs) ---\n", total_s);
    int total_pass = 0, total_fail = 0;
    for (const FamilySummary* f : {&f_dq2, &f_bf16, &f_cb, &f_moe}) {
        std::printf("  %-28s pass=%3d fail=%d min_cos=%.6f max_abs=%.5f time=%.1fms\n",
                    f->name.c_str(), f->passed, f->failed, f->min_cos, f->max_abs, f->elapsed_ms);
        total_pass += f->passed;
        total_fail += f->failed;
    }
    std::printf("  ION free before=%zu B  after=%zu B  leaked_delta=%lld B\n",
                ion_free_start, ion_free_end, static_cast<long long>(ion_delta));

    if (total_fail != 0 || ion_delta > 0) {
        std::printf("=== [G7-A] FAIL (pass=%d fail=%d ion_delta=%lld B) ===\n",
                    total_pass, total_fail, static_cast<long long>(ion_delta));
        return 1;
    }
    std::printf("=== [G7-A] PASS (%d/%d cases, 0 NaN/Inf, 0 ION leak, %.2fs) ===\n",
                total_pass, total_pass, total_s);
    return 0;
}
