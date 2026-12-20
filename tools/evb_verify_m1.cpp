#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace cv84x6;

namespace {

double now_us() {
    using namespace std::chrono;
    return duration_cast<duration<double, std::micro>>(
               steady_clock::now().time_since_epoch())
        .count();
}

struct AccuracyMetrics {
    double cos_sim = 0.0;
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    size_t nans = 0;
    size_t infs = 0;
};

AccuracyMetrics compare_bf16_vs_f32(const std::vector<uint16_t>& npu_bf16,
                                    const std::vector<float>& ref_f32) {
    AccuracyMetrics m;
    double dot = 0.0, na = 0.0, nb = 0.0, se = 0.0;
    for (size_t i = 0; i < ref_f32.size(); ++i) {
        float a = bf16_to_f32(npu_bf16[i]);
        float b = ref_f32[i];
        if (std::isnan(a)) { m.nans++; continue; }
        if (std::isinf(a)) { m.infs++; continue; }
        double da = static_cast<double>(a);
        double db = static_cast<double>(b);
        double diff = da - db;
        m.max_abs = std::max(m.max_abs, std::fabs(diff));
        se += diff * diff;
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    m.cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    m.rel_l2 = std::sqrt(se / (nb + 1e-12));
    return m;
}

// Compute reference Y = X_bf16 @ W_f32^T in FP64 accumulation
std::vector<float> cpu_matmul_ref(const std::vector<uint16_t>& x_bf16,
                                  const std::vector<float>& w_f32,
                                  uint32_t M, uint32_t K, uint32_t N) {
    std::vector<float> x_f32(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < x_f32.size(); ++i) x_f32[i] = bf16_to_f32(x_bf16[i]);

    std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        const float* xr = x_f32.data() + static_cast<size_t>(m) * K;
        float* yr = y.data() + static_cast<size_t>(m) * N;
        for (uint32_t n = 0; n < N; ++n) {
            const float* wr = w_f32.data() + static_cast<size_t>(n) * K;
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
            }
            yr[n] = static_cast<float>(acc);
        }
    }
    return y;
}

std::vector<uint16_t> make_det_input_bf16(uint32_t M, uint32_t K, uint32_t seed = 0) {
    std::vector<uint16_t> x(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < x.size(); ++i) {
        float v = std::sin(static_cast<float>(i + seed * 131u) * 0.0173f + 0.37f) * 0.75f;
        x[i] = f32_to_bf16(v);
    }
    return x;
}

double bench_p50_us(BareRuntime& rt, const std::vector<uint8_t>& payload, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        rt.launch_async(payload);
        rt.sync();
    }
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        double t0 = now_us();
        rt.launch_async(payload);
        rt.sync();
        samples.push_back(now_us() - t0);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

bool verify_gguf_layer(BareRuntime& rt, const GgufFile& gf,
                       const std::string& tensor_name,
                       uint32_t M, uint32_t force_tk = 0) {
    const auto* info = gf.find_tensor(tensor_name);
    if (!info) {
        std::fprintf(stderr, "[ERROR] Tensor not found: %s\n", tensor_name.c_str());
        return false;
    }
    uint32_t N = static_cast<uint32_t>(info->shape[0]);
    uint32_t K = static_cast<uint32_t>(info->shape[1]);

    double t_repack0 = now_us();
    Dq2PackedWeight packed = repack_tensor_to_dq2(*info);
    double repack_ms = (now_us() - t_repack0) / 1000.0;

    Dq2MatMulConfig cfg;
    cfg.M = M;
    cfg.K = K;
    cfg.N = N;
    cfg.group_size = packed.group_size;
    cfg.weight_bits = packed.weight_bits;
    cfg.weight_signed = packed.weight_signed;
    cfg.force_tk = force_tk;

    Dq2MatMulTilingInfo tiling;
    double t_jit0 = now_us();
    MultiCoreCmdBuffer cmd = jit_dq2_matmul_4core(cfg, &tiling, rt.num_cores(), rt.core_start());
    double jit_us = now_us() - t_jit0;

    auto h_x = make_det_input_bf16(M, K, M + N);
    std::vector<uint16_t> h_y(static_cast<size_t>(M) * N, 0);

    IonBuffer d_x = rt.alloc_ion(h_x.size() * 2);
    IonBuffer d_y = rt.alloc_ion(h_y.size() * 2);
    IonBuffer d_q = rt.alloc_ion(packed.scale_zp.size() * 4);
    IonBuffer d_w = rt.alloc_ion(packed.weights.size());
    d_x.upload(h_x.data(), h_x.size() * 2);
    d_y.upload(h_y.data(), h_y.size() * 2);
    d_q.upload(packed.scale_zp.data(), packed.scale_zp.size() * 4);
    d_w.upload(packed.weights.data(), packed.weights.size());

    UploadedCmdBuffer up = rt.upload_cmd_buffer(cmd, 1);

    MultiFullnetRequest req;
    req.inputs = {
        {d_x.device_addr(), make_tagged_addr(cfg.tag_input, 0), static_cast<uint32_t>(h_x.size() * 2)},
        {d_q.device_addr(), make_tagged_addr(cfg.tag_scale_zp, 0), static_cast<uint32_t>(packed.scale_zp.size() * 4)},
        {d_w.device_addr(), make_tagged_addr(cfg.tag_weight, 0), static_cast<uint32_t>(packed.weights.size())},
    };
    req.outputs = {
        {d_y.device_addr(), make_tagged_addr(cfg.tag_output, 0), static_cast<uint32_t>(h_y.size() * 2)},
    };
    up.fill_request(req, 1);

    double t_run0 = now_us();
    rt.launch_sync(req);
    double run_us = now_us() - t_run0;

    d_y.download(h_y.data(), h_y.size() * 2);

    // Compare against PURE FP32 native GGUF dequantization golden
    auto w_ref = dequantize_tensor_to_f32(*info);
    auto y_ref = cpu_matmul_ref(h_x, w_ref, M, K, N);
    auto m_fp32 = compare_bf16_vs_f32(h_y, y_ref);

    // Also compare against exact dq2 CPU simulator
    auto w_sim = simulate_dq2_to_f32(packed);
    auto y_sim = cpu_matmul_ref(h_x, w_sim, M, K, N);
    auto m_sim = compare_bf16_vs_f32(h_y, y_sim);

    bool ok = (m_fp32.cos_sim >= 0.9995) && (m_fp32.nans == 0) && (m_fp32.infs == 0);
    std::printf("  [%s] %-24s | %-4s->W%u-g%-2u | M=%2u K=%4u N=%4u (tm=%2u tk=%4u tn=%3u LMEM=%5.1fKiB) | "
                "JIT=%6.1fus Repack=%5.2fms Run=%6.1fus | vs_GGUF_FP32: cos=%.6f max=%.4f nan=%zu inf=%zu | vs_dq2_sim: cos=%.6f\n",
                ok ? "PASS" : "FAIL", tensor_name.c_str(), ggml_type_name(info->type),
                packed.weight_bits, packed.group_size, M, K, N,
                tiling.tm, tiling.tk, tiling.tn, tiling.peak_lmem_bytes_per_lane / 1024.0,
                jit_us, repack_ms, run_us,
                m_fp32.cos_sim, m_fp32.max_abs, m_fp32.nans, m_fp32.infs, m_sim.cos_sim);
    return ok;
}

bool verify_patch_table_swap(BareRuntime& rt, const GgufFile& gf) {
    const auto* t0 = gf.find_tensor("blk.0.attn_q.weight");
    const auto* t1 = gf.find_tensor("blk.1.attn_q.weight");
    if (!t0 || !t1) return false;

    uint32_t N = static_cast<uint32_t>(t0->shape[0]);
    uint32_t K = static_cast<uint32_t>(t0->shape[1]);
    auto p0 = repack_tensor_to_dq2(*t0);
    auto p1 = repack_tensor_to_dq2(*t1);

    // Put both layers into ONE contiguous weight slab + ONE contiguous scale_zp slab
    size_t w_stride = align_up_sz(p0.weights.size(), 4096u);
    size_t q_stride = align_up_sz(p0.scale_zp.size() * 4, 4096u);
    IonBuffer d_wslab = rt.alloc_ion(2 * w_stride);
    IonBuffer d_qslab = rt.alloc_ion(2 * q_stride);
    d_wslab.upload(p0.weights.data(), p0.weights.size(), 0);
    d_wslab.upload(p1.weights.data(), p1.weights.size(), w_stride);
    d_qslab.upload(p0.scale_zp.data(), p0.scale_zp.size() * 4, 0);
    d_qslab.upload(p1.scale_zp.data(), p1.scale_zp.size() * 4, q_stride);

    bool all_ok = true;
    for (uint32_t M : {1u, 64u}) {
        Dq2MatMulConfig cfg;
        cfg.M = M;
        cfg.K = K;
        cfg.N = N;
        cfg.group_size = 32;
        cfg.weight_bits = 4;

        MultiCoreCmdBuffer cmd = jit_dq2_matmul_4core(cfg, nullptr, rt.num_cores(), rt.core_start());
        UploadedCmdBuffer up = rt.upload_cmd_buffer(cmd, 1);

        auto h_x = make_det_input_bf16(M, K, 77 + M);
        std::vector<uint16_t> h_y0(static_cast<size_t>(M) * N, 0);
        std::vector<uint16_t> h_y1(static_cast<size_t>(M) * N, 0);
        IonBuffer d_x = rt.alloc_ion(h_x.size() * 2);
        IonBuffer d_y = rt.alloc_ion(h_y0.size() * 2);
        d_x.upload(h_x.data(), h_x.size() * 2);

        MultiFullnetRequest req;
        req.inputs = {
            {d_x.device_addr(), make_tagged_addr(4, 0), static_cast<uint32_t>(h_x.size() * 2)},
            {d_qslab.device_addr(), make_tagged_addr(6, 0), static_cast<uint32_t>(2 * q_stride)},
            {d_wslab.device_addr(), make_tagged_addr(7, 0), static_cast<uint32_t>(2 * w_stride)},
        };
        req.outputs = {
            {d_y.device_addr(), make_tagged_addr(5, 0), static_cast<uint32_t>(h_y0.size() * 2)},
        };
        up.fill_request(req, 1);

        // Run Layer 0
        rt.launch_sync(req);
        d_y.download(h_y0.data(), h_y0.size() * 2);

        // Patch in-place to Layer 1 WITHOUT regenerating instructions!
        double tp0 = now_us();
        size_t pw = cmd.patch_addresses(PatchRole::Weight, 7, w_stride);
        size_t pq = cmd.patch_addresses(PatchRole::ScaleZp, 6, q_stride);
        double cpu_patch_us = now_us() - tp0;
        up.update_gdma(cmd);
        double total_swap_us = now_us() - tp0;

        // Run Layer 1
        rt.launch_sync(req);
        d_y.download(h_y1.data(), h_y1.size() * 2);

        auto y0_ref = cpu_matmul_ref(h_x, dequantize_tensor_to_f32(*t0), M, K, N);
        auto y1_ref = cpu_matmul_ref(h_x, dequantize_tensor_to_f32(*t1), M, K, N);
        auto m0 = compare_bf16_vs_f32(h_y0, y0_ref);
        auto m1 = compare_bf16_vs_f32(h_y1, y1_ref);
        // Also ensure layer 0 and layer 1 outputs are genuinely distinct!
        auto m_cross = compare_bf16_vs_f32(h_y1, y0_ref);

        bool ok = (m0.cos_sim >= 0.9995 && m1.cos_sim >= 0.9995 && m_cross.cos_sim < 0.9 &&
                   m0.nans == 0 && m1.nans == 0 && m0.infs == 0 && m1.infs == 0);
        std::printf("  [%s] PatchTable blk.0->blk.1 (M=%2u) | patched=%zuW+%zuQ | cpu_patch=%5.2fus total_swap=%6.1fus | "
                    "L0_cos=%.6f L1_cos=%.6f cross_cos=%.4f\n",
                    ok ? "PASS" : "FAIL", M, pw, pq, cpu_patch_us, total_swap_us,
                    m0.cos_sim, m1.cos_sim, m_cross.cos_sim);
        all_ok &= ok;
    }
    return all_ok;
}

bool bench_large_matrix(BareRuntime& rt, uint32_t M, uint32_t K, uint32_t N,
                        double min_eff_bw_gbs) {
    // Generate deterministic packed W4-g32 weights & BF16 scale/zp
    Dq2PackedWeight packed;
    packed.N = N;
    packed.K = K;
    packed.group_size = 32;
    packed.weight_bits = 4;
    packed.weight_signed = false;
    packed.weights.resize(static_cast<size_t>(N) * (K / 2));
    packed.scale_zp.resize(static_cast<size_t>(N) * (K / 32));

    std::mt19937 rng(2026 + K + N);
    for (size_t i = 0; i < packed.weights.size(); ++i) {
        packed.weights[i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    for (size_t i = 0; i < packed.scale_zp.size(); ++i) {
        float sc = 0.01f + static_cast<float>(rng() % 50) * 0.0005f;
        float zp = 6.5f + static_cast<float>(rng() % 30) * 0.1f;
        packed.scale_zp[i] = pack_dq2_scale_zp(f32_to_bf16(sc), f32_to_bf16(zp));
    }

    Dq2MatMulConfig cfg;
    cfg.M = M;
    cfg.K = K;
    cfg.N = N;
    cfg.group_size = 32;
    cfg.weight_bits = 4;

    Dq2MatMulTilingInfo tiling;
    double t_jit0 = now_us();
    MultiCoreCmdBuffer cmd = jit_dq2_matmul_4core(cfg, &tiling, rt.num_cores(), rt.core_start());
    double jit_us = now_us() - t_jit0;

    auto h_x = make_det_input_bf16(M, K, 42);
    std::vector<uint16_t> h_y(static_cast<size_t>(M) * N, 0);

    IonBuffer d_x = rt.alloc_ion(h_x.size() * 2);
    IonBuffer d_y = rt.alloc_ion(h_y.size() * 2);
    IonBuffer d_q = rt.alloc_ion(packed.scale_zp.size() * 4);
    IonBuffer d_w = rt.alloc_ion(packed.weights.size());
    d_x.upload(h_x.data(), h_x.size() * 2);
    d_y.upload(h_y.data(), h_y.size() * 2);
    d_q.upload(packed.scale_zp.data(), packed.scale_zp.size() * 4);
    d_w.upload(packed.weights.data(), packed.weights.size());

    // Upload 16 repeated groups to measure pure NPU time via (G=8 - G=1)/7 and (G=16 - G=1)/15
    UploadedCmdBuffer up = rt.upload_cmd_buffer(cmd, 16);

    MultiFullnetRequest req1, req8, req16;
    auto setup_req = [&](MultiFullnetRequest& r, int g) {
        r.inputs = {
            {d_x.device_addr(), make_tagged_addr(4, 0), static_cast<uint32_t>(h_x.size() * 2)},
            {d_q.device_addr(), make_tagged_addr(6, 0), static_cast<uint32_t>(packed.scale_zp.size() * 4)},
            {d_w.device_addr(), make_tagged_addr(7, 0), static_cast<uint32_t>(packed.weights.size())},
        };
        r.outputs = {
            {d_y.device_addr(), make_tagged_addr(5, 0), static_cast<uint32_t>(h_y.size() * 2)},
        };
        up.fill_request(r, g);
    };
    setup_req(req1, 1);
    setup_req(req8, 8);
    setup_req(req16, 16);

    auto pay1 = build_multi_fullnet_payload(req1);
    auto pay8 = build_multi_fullnet_payload(req8);
    auto pay16 = build_multi_fullnet_payload(req16);

    // Run once and spot-check accuracy on first 64 output rows (fast on ARM CPU)
    rt.launch_sync(req1);
    d_y.download(h_y.data(), h_y.size() * 2);

    const uint32_t check_n = std::min<uint32_t>(N, 64u);
    Dq2PackedWeight sub = packed;
    sub.N = check_n;
    sub.weights.resize(static_cast<size_t>(check_n) * (K / 2));
    sub.scale_zp.resize(static_cast<size_t>(check_n) * (K / 32));
    auto w_sub = simulate_dq2_to_f32(sub);
    auto y_ref_sub = cpu_matmul_ref(h_x, w_sub, M, K, check_n);
    std::vector<uint16_t> h_y_sub(static_cast<size_t>(M) * check_n);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < check_n; ++n) {
            h_y_sub[m * check_n + n] = h_y[m * N + n];
        }
    }
    auto acc = compare_bf16_vs_f32(h_y_sub, y_ref_sub);

    // Count NaN/Inf across full output tensor
    size_t full_nans = 0, full_infs = 0;
    for (uint16_t v : h_y) {
        float f = bf16_to_f32(v);
        if (std::isnan(f)) full_nans++;
        else if (std::isinf(f)) full_infs++;
    }

    double p50_g1 = bench_p50_us(rt, pay1, 5, 40);
    double p50_g8 = bench_p50_us(rt, pay8, 5, 30);
    double p50_g16 = bench_p50_us(rt, pay16, 3, 20);
    double pure_g8 = (p50_g8 - p50_g1) / 7.0;
    double pure_g16 = (p50_g16 - p50_g1) / 15.0;

    double w_bytes = static_cast<double>(packed.weights.size() + packed.scale_zp.size() * 4);
    double tot_bytes = w_bytes + static_cast<double>(h_x.size() * 2 + h_y.size() * 2);
    double bw_w_g8 = (w_bytes / 1e9) / (pure_g8 / 1e6);
    double bw_w_g16 = (w_bytes / 1e9) / (pure_g16 / 1e6);
    double bw_tot_g16 = (tot_bytes / 1e9) / (pure_g16 / 1e6);

    bool ok = (acc.cos_sim >= 0.9995) && (full_nans == 0) && (full_infs == 0) &&
              (jit_us < 5000.0) &&
              (min_eff_bw_gbs <= 0.0 || std::max(bw_w_g8, bw_w_g16) >= min_eff_bw_gbs);

    std::printf("  [%s] M=%2u K=%5u N=%5u W4-g32 (tn=%3u tk=%4u preloadQ=%d LMEM=%5.1fKiB) | "
                "JIT=%6.1fus | G1=%7.1fus G8_pure=%6.2fus (%5.1f GB/s W) G16_pure=%6.2fus (%5.1f GB/s W, %5.1f GB/s tot) | "
                "cos=%.6f nan=%zu inf=%zu\n",
                ok ? "PASS" : "FAIL", M, K, N, tiling.tn, tiling.tk,
                tiling.preload_all_scale_zp ? 1 : 0, tiling.peak_lmem_bytes_per_lane / 1024.0,
                jit_us, p50_g1, pure_g8, bw_w_g8, pure_g16, bw_w_g16, bw_tot_g16,
                acc.cos_sim, full_nans, full_infs);
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <path/to/Qwen3-0.6B-Q4_K_M.gguf>\n", argv[0]);
        return 2;
    }
    const std::string gguf_path = argv[1];

    std::printf("================================================================\n");
    std::printf("CV84X6 GGUF-JIT Phase 1 (M1) EVB Bare-Metal Verification\n");
    std::printf("  GGUF: %s\n", gguf_path.c_str());
    std::printf("================================================================\n");

    GgufFile gf;
    std::string err;
    double t_open0 = now_us();
    if (!gf.open(gguf_path, &err)) {
        std::fprintf(stderr, "Failed to open GGUF: %s\n", err.c_str());
        return 1;
    }
    double open_ms = (now_us() - t_open0) / 1000.0;
    const auto& cfg = gf.model_config();
    std::printf("[GGUF] Parsed v%u in %.2f ms | arch=%s name=%s layers=%u hidden=%u ffn=%u heads=%u/%u head_dim=%u rope=%.0f eps=%.1e vocab=%u tensors=%llu\n",
                gf.version(), open_ms, cfg.architecture.c_str(), cfg.name.c_str(),
                cfg.n_layers, cfg.hidden_size, cfg.ffn_size, cfg.n_heads, cfg.n_kv_heads,
                cfg.head_dim, cfg.rope_theta, cfg.rms_eps, gf.tokenizer_meta().vocab_size,
                static_cast<unsigned long long>(gf.tensor_count()));

    BareRuntime rt(0);
    std::printf("[Runtime] Bare libbmlib resolved sg_api_multi_fullnet func_id=%d (ZERO libbmrt, ZERO tpu-mlir)\n\n",
                rt.multi_fullnet_func_id());

    bool all_pass = true;

    // 1. Real Qwen3-0.6B-Q4_K_M.gguf layers (both Q4_K and Q6_K) at M=1, M=16, M=32, M=64
    std::printf("--- [1] Real Qwen3-0.6B-Q4_K_M.gguf Layer Accuracy (vs Native GGUF FP32 Golden) ---\n");
    const std::vector<std::pair<std::string, std::vector<uint32_t>>> layer_tests = {
        {"blk.0.attn_q.weight",      {1, 16, 32, 64}}, // Q4_K 2048x1024
        {"blk.0.attn_k.weight",      {1, 64}},         // Q4_K 1024x1024
        {"blk.0.attn_output.weight", {1, 64}},         // Q4_K 1024x2048
        {"blk.0.ffn_gate.weight",    {1, 64}},         // Q4_K 3072x1024
        {"blk.0.attn_v.weight",      {1, 64}},         // Q6_K 1024x1024 (dq2 W8-g32)
        {"blk.0.ffn_down.weight",    {1, 16, 32, 64}}, // Q6_K 1024x3072 (dq2 W8-g32)
    };
    for (const auto& lt : layer_tests) {
        for (uint32_t M : lt.second) {
            all_pass &= verify_gguf_layer(rt, gf, lt.first, M);
        }
    }

    // 2. Multi-K-tile silicon verification (forced tk=512 on K=3072, sMM2 + sAR::Add)
    std::printf("\n--- [2] Multi-K-Tile Accumulation (sMM2 + sAR::Add, force_tk=512) ---\n");
    all_pass &= verify_gguf_layer(rt, gf, "blk.0.ffn_down.weight", 1, 512);
    all_pass &= verify_gguf_layer(rt, gf, "blk.0.ffn_down.weight", 64, 512);

    // 3. PatchTable zero-regeneration layer weight switch
    std::printf("\n--- [3] PatchTable Zero-Regeneration Weight Switch (blk.0 -> blk.1) ---\n");
    all_pass &= verify_patch_table_swap(rt, gf);

    // 4. Large-matrix DDR Bandwidth & JIT latency benchmarks (4096x4096 & 4096x12288)
    std::printf("\n--- [4] Large-Matrix 4-Core dq2 W4-g32 Bandwidth & JIT Timing ---\n");
    all_pass &= bench_large_matrix(rt, 1,  4096,  4096, 90.0);
    all_pass &= bench_large_matrix(rt, 1,  4096, 12288, 90.0);
    all_pass &= bench_large_matrix(rt, 64, 4096,  4096,  0.0);
    all_pass &= bench_large_matrix(rt, 64, 4096, 12288,  0.0);

    std::printf("\n================================================================\n");
    std::printf("OVERALL EVB M1 RESULT: %s\n", all_pass ? "ALL PASS" : "FAILED");
    std::printf("================================================================\n");
    return all_pass ? 0 : 1;
}
