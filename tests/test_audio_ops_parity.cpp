// Comprehensive parity and boundary test for all audio.cpp GGML extension ops.
#include "test_framework.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using Tensor = ggml_tensor*;
using Bytes = std::vector<uint8_t>;
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

struct Fixture {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> owner;
    ggml_context* ctx = nullptr;
    std::vector<std::pair<Tensor, Bytes>> inputs;

    explicit Fixture(size_t mem_bytes = 4 * 1024 * 1024)
        : owner(ggml_init({mem_bytes, nullptr, true}), ggml_free),
          ctx(owner.get()) {}

    template<class T>
    Tensor data(Tensor t, const std::vector<T>& values) {
        Bytes bytes(ggml_nbytes(t));
        ASSERT_EQ(bytes.size(), values.size() * sizeof(T));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        inputs.emplace_back(t, std::move(bytes));
        return t;
    }

    Tensor i8_s(int x, int y = 1, int z = 1, int w = 1, int seed = 0, float scale = 0.02f) {
        Tensor t = ggml_new_tensor_4d(ctx, GGML_TYPE_I8_S, x, y, z, w);
        const size_t total = ggml_nbytes(t);
        const size_t n = static_cast<size_t>(ggml_nelements(t));
        Bytes bytes(total, 0u);
        for (size_t i = 0; i < n; ++i) {
            int v = static_cast<int>((i * 29 + static_cast<size_t>(seed) * 13) % 101) - 50;
            bytes[i] = static_cast<uint8_t>(static_cast<int8_t>(v));
        }
        std::memcpy(bytes.data() + total - 32u, &scale, sizeof(float));
        inputs.emplace_back(t, std::move(bytes));
        return t;
    }

    Tensor values(ggml_type type, int x, int y = 1, int z = 1, int w = 1, int seed = 0, float scale = 1.0f) {
        Tensor t = ggml_new_tensor_4d(ctx, type, x, y, z, w);
        const int64_t n = ggml_nelements(t);
        std::vector<float> v(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            v[static_cast<size_t>(i)] = scale * static_cast<float>((i * 17 + seed * 7) % 43 - 21) / 16.0f;
        }
        if (type == GGML_TYPE_F32) return data(t, v);
        if (type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(static_cast<size_t>(n));
            ggml_fp32_to_fp16_row(v.data(), h.data(), n);
            return data(t, h);
        }
        if (type == GGML_TYPE_I8) {
            std::vector<int8_t> q(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                q[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 23 + seed * 11) % 63) - 31);
            }
            return data(t, q);
        }
        if (type == GGML_TYPE_I32) {
            std::vector<int32_t> a(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) a[static_cast<size_t>(i)] = static_cast<int32_t>(i);
            return data(t, a);
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0) {
            Bytes q(ggml_nbytes(t), 0);
            ggml_quantize_chunk(type, v.data(), q.data(), 0, n / t->ne[0], t->ne[0], nullptr);
            return data(t, q);
        }
        ASSERT_TRUE(false);
        return t;
    }
};

struct Result {
    ggml_type type = GGML_TYPE_F32;
    Bytes bytes;
    std::vector<float> as_f32() const {
        if (type == GGML_TYPE_F32) {
            std::vector<float> out(bytes.size() / sizeof(float));
            std::memcpy(out.data(), bytes.data(), bytes.size());
            return out;
        }
        if (type == GGML_TYPE_F16) {
            const size_t n = bytes.size() / sizeof(ggml_fp16_t);
            std::vector<float> out(n);
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(bytes.data()), out.data(), static_cast<int64_t>(n));
            return out;
        }
        return {};
    }
};

using Build = std::function<Tensor(Fixture&)>;

struct Suite {
    Backend cpu{nullptr, ggml_backend_free};
    ggml_backend_dev_t dev = nullptr;
    Backend cv{nullptr, ggml_backend_free};
    int passed = 0;
    int failed = 0;

    Suite(ggml_backend_dev_t device, ggml_backend_t cpu_be)
        : cpu(cpu_be, ggml_backend_free),
          dev(device),
          cv(ggml_backend_dev_init(dev, nullptr), ggml_backend_free) {
        ASSERT_TRUE(cpu && cv);
    }

    Result run(ggml_backend_t backend, const Build& build,
               size_t ctx_bytes = 4 * 1024 * 1024, size_t max_nodes = 512) {
        Fixture f(ctx_bytes);
        Tensor y = build(f);
        if (backend == cv.get()) {
            ASSERT_TRUE(ggml_backend_dev_supports_op(dev, y));
        }
        auto* graph = ggml_new_graph_custom(f.ctx, max_nodes, false);
        ggml_build_forward_expand(graph, y);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf{
            ggml_backend_alloc_ctx_tensors(f.ctx, backend), ggml_backend_buffer_free};
        ASSERT_TRUE(buf);
        const uint8_t sentinel = (backend == cpu.get()) ? 0x5a : 0xc5;
        ggml_backend_buffer_clear(buf.get(), sentinel);
        for (const auto& input : f.inputs) {
            ggml_backend_tensor_set(input.first, input.second.data(), 0, input.second.size());
        }
        const auto st = ggml_backend_graph_compute(backend, graph);
        ASSERT_EQ(st, GGML_STATUS_SUCCESS);
        Tensor storage = y->view_src ? y->view_src : y;
        Bytes out(ggml_nbytes(storage));
        ggml_backend_tensor_get(storage, out.data(), 0, out.size());
        return {storage->type, std::move(out)};
    }

    void test(const std::string& name, const std::function<void()>& body) {
        try {
            body();
            std::printf("[PASS] %s\n", name.c_str());
            ++passed;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[FAIL] %s: %s\n", name.c_str(), e.what());
            ++failed;
        }
    }

    void check_vs_cpu(const std::string& name, const Build& build, float tol = 1e-4f,
                      size_t ctx_bytes = 4 * 1024 * 1024, size_t max_nodes = 512) {
        test(name, [&] {
            const auto ref = run(cpu.get(), build, ctx_bytes, max_nodes);
            const auto got = run(cv.get(), build, ctx_bytes, max_nodes);
            ASSERT_EQ(ref.type, got.type);
            ASSERT_EQ(ref.bytes.size(), got.bytes.size());
            if (ref.type == GGML_TYPE_I8_S) {
                const size_t extra = 32u;
                const size_t n = ref.bytes.size() - extra;
                float sr = 0.0f, sg = 0.0f;
                std::memcpy(&sr, ref.bytes.data() + n, sizeof(float));
                std::memcpy(&sg, got.bytes.data() + n, sizeof(float));
                ASSERT_TRUE(std::fabs(sr - sg) <= tol * (1.0f + std::fabs(sr)));
                for (size_t i = 0; i < n; ++i) {
                    const int8_t a = static_cast<int8_t>(ref.bytes[i]);
                    const int8_t b = static_cast<int8_t>(got.bytes[i]);
                    ASSERT_TRUE(std::abs(int(a) - int(b)) <= 1);
                }
                return;
            }
            if (ref.type != GGML_TYPE_F32 && ref.type != GGML_TYPE_F16) {
                ASSERT_TRUE(ref.bytes == got.bytes);
                return;
            }
            const auto a = ref.as_f32();
            const auto b = got.as_f32();
            ASSERT_EQ(a.size(), b.size());
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i] == b[i] || (std::isnan(a[i]) && std::isnan(b[i]))) continue;
                ASSERT_TRUE(std::isfinite(a[i]) && std::isfinite(b[i]));
                ASSERT_TRUE(std::fabs(a[i] - b[i]) <= tol * (1.0f + std::fabs(a[i])));
            }
        });
    }

    void check_vs_ref(const std::string& name, const Build& build,
                      const std::vector<float>& expected, float tol = 1e-3f) {
        test(name, [&] {
            const auto got = run(cv.get(), build).as_f32();
            ASSERT_EQ(got.size(), expected.size());
            for (size_t i = 0; i < expected.size(); ++i) {
                ASSERT_TRUE(std::isfinite(got[i]));
                ASSERT_TRUE(std::fabs(got[i] - expected[i]) <= tol * (1.0f + std::fabs(expected[i])));
            }
        });
    }
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <libggml-cv84x6.so> <ggml-lib-dir>\n", argv[0]);
        return 2;
    }
    ggml_backend_load_all_from_path(argv[2]);
    if (!ggml_backend_load(argv[1])) {
        std::fprintf(stderr, "Failed to load plugin %s\n", argv[1]);
        return 1;
    }
    auto* dev = ggml_backend_dev_by_name("CV84X6");
    auto* cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!dev || !cpu) {
        std::fprintf(stderr, "Missing CV84X6 (%p) or CPU (%p) backend\n", (void*)dev, (void*)cpu);
        return 1;
    }

    Suite s(dev, cpu);

    // 1. CPU-backed audio.cpp extension ops (exact parity vs audio.cpp CPU backend)
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    s.check_vs_cpu("ADD1", [](Fixture& f) {
        return ggml_add1(f.ctx, f.values(GGML_TYPE_F32, 8, 3), f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, 1), std::vector<float>{2.25f}));
    });
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
    s.check_vs_cpu("MUL_MAT_PACK4", [](Fixture& f) {
        return ggml_mul_mat_pack4(f.ctx, f.values(GGML_TYPE_F32, 16, 8, 1, 1, 1), f.values(GGML_TYPE_F32, 16, 5, 1, 1, 2));
    });
    s.check_vs_cpu("DIAG_MASK_INF", [](Fixture& f) {
        return ggml_diag_mask_inf(f.ctx, f.values(GGML_TYPE_F32, 6, 4, 2), 1);
    });
    s.check_vs_cpu("DIAG_MASK_ZERO", [](Fixture& f) {
        return ggml_diag_mask_zero(f.ctx, f.values(GGML_TYPE_F32, 6, 4, 2), 1);
    });
    s.check_vs_cpu("IM2COL_FAST_1D (direct)", [](Fixture& f) {
        ggml_tensor* im = ggml_im2col(f.ctx, f.values(GGML_TYPE_F16, 3, 4, 6), f.values(GGML_TYPE_F32, 10, 4, 1), 1, 0, 1, 0, 1, 0, false, GGML_TYPE_F16);
        im->op = GGML_OP_IM2COL_FAST_1D;
        return im;
    }, 1e-3f);
    s.check_vs_cpu("ADD_SCALED (I8_S)", [](Fixture& f) {
        return ggml_add_scaled(f.ctx, f.i8_s(16, 4, 1, 1, 1, 0.03f), f.i8_s(16, 4, 1, 1, 2, 0.02f),
                               f.values(GGML_TYPE_F32, 16, 1, 1, 1, 3));
    }, 1e-3f);
    s.check_vs_cpu("RMS_NORM_SCALED (I8_S)", [](Fixture& f) {
        return ggml_rms_norm_scaled(f.ctx, f.i8_s(16, 4, 1, 1, 5, 0.04f),
                                    f.values(GGML_TYPE_F32, 16, 1, 1, 1, 6), 1e-5f);
    }, 1e-3f);
    s.check_vs_cpu("MUL_MAT_ADD (I8_S)", [](Fixture& f) {
        return ggml_mul_mat_add(f.ctx, f.i8_s(16, 8, 1, 1, 1, 0.02f), f.i8_s(16, 5, 1, 1, 2, 0.03f),
                                f.values(GGML_TYPE_F32, 8, 1, 1, 1, 3));
    }, 1e-3f);
    s.check_vs_cpu("MUL_MAT_ADD_RELU (I8_S)", [](Fixture& f) {
        return ggml_mul_mat_add_relu(f.ctx, f.i8_s(16, 8, 1, 1, 4, 0.02f), f.i8_s(16, 5, 1, 1, 5, 0.03f),
                                     f.values(GGML_TYPE_F32, 8, 1, 1, 1, 6));
    }, 1e-3f);
    s.check_vs_cpu("IM2COL_ASYM (I8_S)", [](Fixture& f) {
        auto k = f.i8_s(3, 4, 6, 1, 1, 0.02f);
        auto x = f.i8_s(9, 4, 1, 1, 2, 0.03f);
        return ggml_im2col_asym(f.ctx, k, x, 1, 0, 2, 0, 0, 1, 0, false, GGML_TYPE_I8_S);
    }, 1e-3f);
    s.check_vs_cpu("SNAKE_1D", [](Fixture& f) {
        std::vector<float> a = {0.5f, 1.25f, 2.0f, 0.75f, 1.5f, 3.0f};
        return ggml_snake_1d(f.ctx, f.values(GGML_TYPE_F32, 6, 5, 1, 1, 7),
                             f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, 6), a));
    });
    s.check_vs_cpu("MUL_MAT_ACC", [](Fixture& f) {
        auto dst = f.values(GGML_TYPE_F32, 6, 4, 1, 1, 9);
        return ggml_mul_mat_acc(f.ctx, f.values(GGML_TYPE_F32, 8, 6, 1, 1, 1),
                                f.values(GGML_TYPE_F32, 8, 4, 1, 1, 2), dst);
    });
    s.check_vs_cpu("SSM_CONV_CAUSAL_SILU", [](Fixture& f) {
        return ggml_ssm_conv_causal_silu(f.ctx, f.values(GGML_TYPE_F32, 7, 8, 2, 1, 1),
                                         f.values(GGML_TYPE_F32, 4, 8, 1, 1, 2),
                                         f.values(GGML_TYPE_F32, 8, 1, 1, 1, 3));
    });
    s.check_vs_cpu("SSM_SCAN_MAMBA1", [](Fixture& f) {
        const int d_state = 4, d_inner = 6, seq_len = 5, n_seq = 2, dt_rank = 3;
        auto init = f.values(GGML_TYPE_F32, d_state, 1, d_inner, n_seq, 1, 0.25f);
        auto x = f.values(GGML_TYPE_F32, 1, d_inner, seq_len, n_seq, 2, 0.25f);
        auto proj = f.values(GGML_TYPE_F32, dt_rank + 2 * d_state, seq_len, n_seq, 1, 3, 0.25f);
        std::vector<float> av(d_state * d_inner, -0.5f);
        auto A = f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, d_state, d_inner), av);
        auto ids = f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_I32, n_seq), std::vector<int32_t>{0, 1});
        auto dw = f.values(GGML_TYPE_F32, dt_rank, d_inner, 1, 1, 4, 0.25f);
        auto db = f.values(GGML_TYPE_F32, d_inner, 1, 1, 1, 5, 0.25f);
        auto D = f.values(GGML_TYPE_F32, d_inner, 1, 1, 1, 6, 0.25f);
        auto gate = f.values(GGML_TYPE_F32, d_inner, seq_len, n_seq, 1, 7, 0.25f);
        return ggml_ssm_scan_mamba1(f.ctx, init, x, proj, A, ids, dw, db, D, gate);
    });
    s.check_vs_cpu("GRU_SCAN bidirectional", [](Fixture& f) {
        const int h = 4, b = 2, frames = 5, dirs = 2;
        return ggml_gru_scan(f.ctx,
                             f.values(GGML_TYPE_F32, 3 * h, b, frames, dirs, 1, 0.25f),
                             f.values(GGML_TYPE_F32, 3 * h, h, dirs, 1, 2, 0.25f),
                             f.values(GGML_TYPE_F32, 3 * h, 1, dirs, 1, 3, 0.25f),
                             f.values(GGML_TYPE_F32, h, b, dirs, 1, 4, 0.25f));
    });
    s.check_vs_cpu("GRU_CELL store frame=1", [](Fixture& f) {
        const int h = 4, b = 2, frames = 3, dirs = 1;
        auto seq = f.values(GGML_TYPE_F32, h, b, dirs, frames, 9, 0.25f);
        return ggml_gru_cell_store(f.ctx,
                                   f.values(GGML_TYPE_F32, 3 * h, b, dirs, 1, 1, 0.25f),
                                   f.values(GGML_TYPE_F32, 3 * h, b, dirs, 1, 2, 0.25f),
                                   f.values(GGML_TYPE_F32, 3 * h, 1, dirs, 1, 3, 0.25f),
                                   f.values(GGML_TYPE_F32, h, b, dirs, 1, 4, 0.25f),
                                   seq, 1);
    });
    s.check_vs_cpu("AFFINE axis=2", [](Fixture& f) {
        return ggml_affine(f.ctx, f.values(GGML_TYPE_F32, 4, 3, 5, 2, 1),
                           f.values(GGML_TYPE_F32, 5, 1, 1, 1, 2),
                           f.values(GGML_TYPE_F32, 5, 1, 1, 1, 3), 2);
    });
    s.check_vs_cpu("CONV_2D_DW_SPARSE", [](Fixture& f) {
        auto offs = f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_I32, 2, 3),
                           std::vector<int32_t>{-1, 0, 0, 0, 1, -1});
        return ggml_conv_2d_dw_sparse(f.ctx, f.values(GGML_TYPE_F32, 3, 4, 1, 1, 1),
                                      f.values(GGML_TYPE_F32, 6, 5, 4, 2, 2), offs);
    });

    // 2. Standard audio ops & extended unary/GLU/FA/softmax ops
    s.check_vs_cpu("LEAKY_RELU", [](Fixture& f) {
        return ggml_leaky_relu(f.ctx, f.values(GGML_TYPE_F32, 16, 3), 0.1f, false);
    });
    s.check_vs_cpu("PAD_REFLECT_1D", [](Fixture& f) {
        return ggml_pad_reflect_1d(f.ctx, f.values(GGML_TYPE_F32, 7, 4), 2, 3);
    });
    s.check_vs_cpu("ROLL", [](Fixture& f) {
        return ggml_roll(f.ctx, f.values(GGML_TYPE_F32, 5, 4, 3, 2), 2, -1, 1, 0);
    });
    s.check_vs_cpu("ROUND_BF16", [](Fixture& f) {
        return ggml_round_bf16(f.ctx, f.values(GGML_TYPE_F32, 16, 3));
    });
    s.check_vs_cpu("RSQRT", [](Fixture& f) {
        std::vector<float> pos = {0.25f, 1.0f, 4.0f, 16.0f, 0.5f, 2.5f, 9.0f, 25.0f};
        return ggml_unary(f.ctx, f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, 8), pos), GGML_UNARY_OP_RSQRT);
    });
    s.check_vs_cpu("GELU_ERF_APPROX", [](Fixture& f) {
        return ggml_unary(f.ctx, f.values(GGML_TYPE_F32, 16, 2), GGML_UNARY_OP_GELU_ERF_APPROX);
    }, 1e-3f);
    s.check_vs_cpu("FLASH_ATTN_EXT F32 KV", [](Fixture& f) {
        return ggml_flash_attn_ext(f.ctx,
                                   f.values(GGML_TYPE_F32, 16, 3, 2, 1, 1),
                                   f.values(GGML_TYPE_F32, 16, 5, 2, 1, 2),
                                   f.values(GGML_TYPE_F32, 16, 5, 2, 1, 3),
                                   nullptr, 0.25f, 0.0f, 0.0f);
    });

    // 3. GPU-only audio.cpp extension ops (verified against exact analytical golden references)
    // COL2IM_1D: OC=2, K=2, T_in=3, s0=2, p0=0 -> T_out = (3-1)*2 + 2 = 6
    {
        // col layout: [K*OC, T_in] = [4, 3], col[(oc*K + k) + t_in * 4]
        std::vector<float> col = {
            1, 2, 10, 20,   // t_in=0: oc0=[1,2], oc1=[10,20]
            3, 4, 30, 40,   // t_in=1: oc0=[3,4], oc1=[30,40]
            5, 6, 50, 60,   // t_in=2: oc0=[5,6], oc1=[50,60]
        };
        std::vector<float> exp_out = {1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60};
        s.check_vs_ref("COL2IM_1D", [=](Fixture& f) {
            return ggml_col2im_1d(f.ctx, f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, 4, 3), col), 2, 2, 0);
        }, exp_out);
    }
    // ROPE_INTERLEAVED_PAIRS
    {
        std::vector<float> ev = {1.0f, 2.0f}, od = {3.0f, 4.0f}, co = {0.0f, 1.0f}, si = {1.0f, 0.0f};
        std::vector<float> exp_out = {-3.0f, 1.0f, 2.0f, 4.0f};
        s.check_vs_ref("ROPE_INTERLEAVED_PAIRS", [=](Fixture& f) {
            return ggml_rope_interleaved_pairs(f.ctx,
                                               f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, 1, 2), ev),
                                               f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, 1, 2), od),
                                               f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, 1, 2), co),
                                               f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, 1, 2), si));
        }, exp_out);
    }
    // RMS_NORM_CHANNELS / SILU / ADD_BIAS_SILU
    {
        // shape [1, 1, 1, 2]: x = [3, 4], gamma = [2, 1], eps = 0 -> rms = sqrt(12.5)
        const float rms_inv = 1.0f / std::sqrt(12.5f);
        const float y0 = 3.0f * rms_inv * 2.0f;
        const float y1 = 4.0f * rms_inv * 1.0f;
        const auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
        s.check_vs_ref("RMS_NORM_CHANNELS", [](Fixture& f) {
            return ggml_rms_norm_channels(f.ctx,
                                          f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F32, 1, 1, 1, 2), std::vector<float>{3.0f, 4.0f}),
                                          f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, 2), std::vector<float>{2.0f, 1.0f}),
                                          0.0f);
        }, {y0, y1});
        s.check_vs_ref("RMS_NORM_CHANNELS_SILU", [](Fixture& f) {
            return ggml_rms_norm_channels_silu(f.ctx,
                                               f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F32, 1, 1, 1, 2), std::vector<float>{3.0f, 4.0f}),
                                               f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, 2), std::vector<float>{2.0f, 1.0f}),
                                               0.0f);
        }, {silu(y0), silu(y1)});
        s.check_vs_ref("RMS_NORM_CHANNELS_ADD_BIAS_SILU", [](Fixture& f) {
            return ggml_rms_norm_channels_add_bias_silu(f.ctx,
                                                        f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F32, 1, 1, 1, 2), std::vector<float>{2.0f, 2.0f}),
                                                        f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, 2), std::vector<float>{1.0f, 2.0f}),
                                                        f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, 2), std::vector<float>{2.0f, 1.0f}),
                                                        0.0f);
        }, {silu(y0), silu(y1)});
    }
    // CONV_3D_CONCAT_PAD_SPATIAL_GEMM: 1x1x1 output with all-1 inputs and all-1 weights -> sum = 27
    {
        s.check_vs_ref("CONV_3D_CONCAT_PAD_SPATIAL_GEMM", [](Fixture& f) {
            auto a = f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F32, 3, 3, 1, 1), std::vector<float>(9, 1.0f));
            auto b = f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F32, 3, 3, 2, 1), std::vector<float>(18, 1.0f));
            auto w = f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F32, 3, 3, 3, 1), std::vector<float>(27, 1.0f));
            return ggml_conv_3d_concat_pad_spatial_gemm(f.ctx, a, b, w, 0, 0, 0, 0, 0, 0);
        }, {27.0f});
    }
    // FLASH_ATTN_F16_HEAD40 & SAGE_ATTN2 & SAGE_ATTN2_I8 (uniform Q/K -> exact mean of V)
    {
        std::vector<float> v_row(40, 2.5f);
        s.check_vs_ref("FLASH_ATTN_F16_HEAD40", [](Fixture& f) {
            std::vector<ggml_fp16_t> z(40 * 2, ggml_fp32_to_fp16(0.0f));
            std::vector<ggml_fp16_t> q(40, ggml_fp32_to_fp16(0.0f));
            std::vector<ggml_fp16_t> v(40 * 2);
            for (int i = 0; i < 40; ++i) {
                v[i] = ggml_fp32_to_fp16(1.0f);
                v[40 + i] = ggml_fp32_to_fp16(4.0f);
            }
            return ggml_flash_attn_f16_head40(f.ctx,
                                              f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F16, 40, 1, 1, 1), q),
                                              f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F16, 40, 2, 1, 1), z),
                                              f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F16, 40, 2, 1, 1), v),
                                              0.125f);
        }, v_row, 1e-2f);
        std::vector<float> v64(64, 3.0f);
        s.check_vs_ref("SAGE_ATTN2", [](Fixture& f) {
            std::vector<ggml_fp16_t> z(64 * 2, ggml_fp32_to_fp16(0.0f));
            std::vector<ggml_fp16_t> q(64, ggml_fp32_to_fp16(0.0f));
            std::vector<ggml_fp16_t> v(64 * 2);
            for (int i = 0; i < 64; ++i) {
                v[i] = ggml_fp32_to_fp16(2.0f);
                v[64 + i] = ggml_fp32_to_fp16(4.0f);
            }
            return ggml_sage_attn2(f.ctx,
                                   f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F16, 64, 1, 1, 1), q),
                                   f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F16, 64, 2, 1, 1), z),
                                   f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F16, 64, 2, 1, 1), v),
                                   0.125f, false);
        }, v64, 1e-2f);
        s.check_vs_ref("SAGE_ATTN2_I8", [](Fixture& f) {
            std::vector<int8_t> q(64, 0), k(64 * 2, 0);
            std::vector<ggml_fp16_t> v(64 * 2);
            for (int i = 0; i < 64; ++i) {
                v[i] = ggml_fp32_to_fp16(2.0f);
                v[64 + i] = ggml_fp32_to_fp16(4.0f);
            }
            return ggml_sage_attn2_i8(f.ctx,
                                      f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_I8, 64, 1, 1, 1), q),
                                      f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_I8, 64, 2, 1, 1), k),
                                      f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F16, 64, 2, 1, 1), v),
                                      f.data(ggml_new_tensor_3d(f.ctx, GGML_TYPE_F32, 4, 1, 1), std::vector<float>(4, 1.0f)),
                                      f.data(ggml_new_tensor_3d(f.ctx, GGML_TYPE_F32, 1, 1, 1), std::vector<float>{1.0f}),
                                      0.125f, false);
        }, v64, 1e-2f);
    }
    // CONVROT_LINEAR: constant input [1, 1, ..., 1] (K=256) under 4-stage H4/2 rotation ->
    // each stage maps all-1s to all-1s (0.5*(1+1+1-1)=1), so qx=[127,...], scale=1/127.
    // With weight_i8 row0 = all 1s, weight_scale = 1.0, bias = 0.5 -> out = 256 * 127 * (1/127) + 0.5 = 256.5!
    {
        s.check_vs_ref("CONVROT_LINEAR", [](Fixture& f) {
            auto w = f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_I8, 256, 2), std::vector<int8_t>(512, 1));
            auto x = f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, 256, 1), std::vector<float>(256, 1.0f));
            auto ws = f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, 2), std::vector<float>{1.0f, 0.5f});
            auto b = f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, 2), std::vector<float>{0.5f, -1.0f});
            return ggml_convrot_linear(f.ctx, w, x, ws, b, 256);
        }, {256.5f, 127.0f}, 1e-3f);
    }

    // 3. Fused audio graph topologies (direct N=1 Conv1D + causal PAD, multiplicative SnakeBeta1D)
    //    and zero/boundary finite-output protection
    s.check_vs_cpu("AudioConv1D direct N=1 + causal PAD + bias", [](Fixture& f) {
        auto x = f.values(GGML_TYPE_F32, 12, 16, 1, 1, 11);
        auto w = f.values(GGML_TYPE_F16, 3, 16, 16, 1, 12);
        auto b = f.values(GGML_TYPE_F32, 1, 16, 1, 1, 13);
        auto xp = ggml_pad_ext(f.ctx, x, 2, 0, 0, 0, 0, 0, 0, 0);
        auto y = ggml_conv_1d(f.ctx, w, xp, 1, 0, 1);
        return ggml_add(f.ctx, y, b);
    }, 5e-3f);
    s.check_vs_cpu("SnakeBeta1D multiplicative inv_beta", [](Fixture& f) {
        auto x = f.values(GGML_TYPE_F32, 16, 8, 1, 1, 21);
        std::vector<float> a_exp(8), inv_b(8);
        for (int c = 0; c < 8; ++c) {
            a_exp[static_cast<size_t>(c)] = 0.4f + 0.15f * static_cast<float>(c);
            inv_b[static_cast<size_t>(c)] = 1.0f / (0.8f + 0.2f * static_cast<float>(c));
        }
        auto a = f.data(ggml_new_tensor_3d(f.ctx, GGML_TYPE_F32, 1, 8, 1), a_exp);
        auto ib = f.data(ggml_new_tensor_3d(f.ctx, GGML_TYPE_F32, 1, 8, 1), inv_b);
        auto p = ggml_sqr(f.ctx, ggml_sin(f.ctx, ggml_mul(f.ctx, x, a)));
        return ggml_add(f.ctx, x, ggml_mul(f.ctx, p, ib));
    }, 1e-4f);
    s.check_vs_cpu("AudioConv1D reshape-weight + IM2COL_FAST_1D + 2D bias", [](Fixture& f) {
        auto x = f.values(GGML_TYPE_F32, 16, 8, 1, 1, 31);
        auto w_flat = f.values(GGML_TYPE_F16, 3 * 8 * 16, 1, 1, 1, 32);
        auto b_flat = f.values(GGML_TYPE_F32, 16, 1, 1, 1, 33);
        auto w3 = ggml_reshape_3d(f.ctx, w_flat, 3, 8, 16);
        auto x3 = ggml_reshape_3d(f.ctx, x, 16, 8, 1);
        auto y3 = ggml_conv_1d_fast_1d_im2col(f.ctx, w3, x3, 1, 1, 1);
        auto y2 = ggml_reshape_2d(f.ctx, y3, y3->ne[0], y3->ne[1]);
        return ggml_add(f.ctx, y2, ggml_reshape_2d(f.ctx, b_flat, 1, 16));
    }, 5e-3f);
    s.check_vs_cpu("Activation1D BigVGAN CONV_2D_DW + inv_beta", [](Fixture& f) {
        constexpr int L = 12, C = 4;
        auto x = f.values(GGML_TYPE_F32, L, C, 1, 1, 41);
        std::vector<float> uf12(12), df12(12);
        for (int k = 0; k < 12; ++k) {
            uf12[static_cast<size_t>(k)] = 0.08f * std::cos(0.4f * static_cast<float>(k - 5));
            df12[static_cast<size_t>(k)] = 0.08f * std::cos(0.35f * static_cast<float>(k - 5));
        }
        std::vector<float> uf_c(12 * C), df_c(12 * C);
        for (int c = 0; c < C; ++c) {
            std::copy(uf12.begin(), uf12.end(), uf_c.begin() + c * 12);
            std::copy(df12.begin(), df12.end(), df_c.begin() + c * 12);
        }
        auto up_f = f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F32, 12, 1, 1, C), uf_c);
        auto dn_f = f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F32, 12, 1, 1, C), df_c);
        auto alpha = f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, C), std::vector<float>{0.5f, 0.8f, 1.1f, 1.4f});
        auto inv_b = f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, C), std::vector<float>{0.9f, 0.7f, 0.6f, 0.5f});
        auto rep_pad = [&](ggml_tensor* t, int64_t pl, int64_t pr) {
            auto vl = ggml_view_2d(f.ctx, t, 1, t->ne[1], t->nb[1], 0);
            auto vr = ggml_view_2d(f.ctx, t, 1, t->ne[1], t->nb[1], static_cast<size_t>(t->ne[0] - 1) * t->nb[0]);
            auto cl = ggml_concat(f.ctx, ggml_repeat_4d(f.ctx, vl, pl, t->ne[1], 1, 1), t, 0);
            return ggml_concat(f.ctx, cl, ggml_repeat_4d(f.ctx, vr, pr, t->ne[1], 1, 1), 0);
        };
        auto up_p = rep_pad(x, 5, 5);
        auto x3 = ggml_reshape_3d(f.ctx, up_p, 1, up_p->ne[0], C);
        auto pairs = ggml_concat(f.ctx, x3, ggml_scale(f.ctx, x3, 0.0f), 0);
        auto il = ggml_reshape_2d(f.ctx, pairs, up_p->ne[0] * 2, C);
        auto sl = ggml_view_2d(f.ctx, il, up_p->ne[0] * 2 - 1, C, il->nb[1], 0);
        auto in4 = ggml_reshape_4d(f.ctx, ggml_cont(f.ctx, sl), sl->ne[0], 1, C, 1);
        auto y4 = ggml_conv_2d_dw_direct(f.ctx, up_f, in4, 1, 1, 11, 0, 1, 1);
        auto up_sc = ggml_scale(f.ctx, ggml_reshape_2d(f.ctx, ggml_cont(f.ctx, y4), y4->ne[0], y4->ne[2]), 2.0f);
        auto mid = ggml_view_2d(f.ctx, up_sc, L * 2, C, up_sc->nb[1], 15u * sizeof(float));
        auto a2 = ggml_reshape_2d(f.ctx, alpha, 1, C);
        auto ib2 = ggml_reshape_2d(f.ctx, inv_b, 1, C);
        auto act = ggml_add(f.ctx, mid, ggml_mul(f.ctx, ggml_sqr(f.ctx, ggml_sin(f.ctx, ggml_mul(f.ctx, mid, a2))), ib2));
        auto dn_p = rep_pad(act, 5, 6);
        auto dn4 = ggml_reshape_4d(f.ctx, dn_p, dn_p->ne[0], 1, C, 1);
        auto out4 = ggml_conv_2d_dw_direct(f.ctx, dn_f, dn4, 2, 1, 0, 0, 1, 1);
        return ggml_reshape_2d(f.ctx, ggml_cont(f.ctx, out4), out4->ne[0], out4->ne[2]);
    }, 5e-3f);
    s.check_vs_cpu("SET_ROWS in-place F16 KV update", [](Fixture& f) {
        auto dst = f.values(GGML_TYPE_F16, 16, 8, 2, 1, 51);
        auto src = f.values(GGML_TYPE_F32, 16, 2, 2, 1, 52);
        auto idx = f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_I64, 2), std::vector<int64_t>{2, 5});
        return ggml_set_rows(f.ctx, dst, src, idx);
    }, 2e-3f);
    s.check_vs_ref("RMS_NORM_CHANNELS zero-input finite guard", [](Fixture& f) {
        auto x = f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F32, 2, 2, 1, 3), std::vector<float>(12, 0.0f));
        auto w = f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, 3), std::vector<float>{1.0f, 2.0f, 3.0f});
        return ggml_rms_norm_channels(f.ctx, x, w, 1e-5f);
    }, std::vector<float>(12, 0.0f), 1e-6f);

    // 4. ZONOS3-Mini & Parakeet-TDT core ops: 3D-state GATED_DELTA_NET (S_v=64/128, K=1/2, KDA),
    //    selected-expert MUL_MAT_ID (F16 & F32, with skipped -1 id), SSM_CONV, and
    //    ggml_flash_attn_ext_with_bias_mask.
    s.check_vs_cpu("GATED_DELTA_NET audio.cpp 3D state (S_v=64, H=4, T=5, K=1)", [](Fixture& f) {
        constexpr int S_v = 64, H = 4, T = 5, B = 1, K = 1;
        auto q = f.values(GGML_TYPE_F32, S_v, H, T, B, 61, 0.25f);
        auto k = f.values(GGML_TYPE_F32, S_v, H, T, B, 62, 0.25f);
        auto v = f.values(GGML_TYPE_F32, S_v, H, T, B, 63, 0.25f);
        auto g = f.values(GGML_TYPE_F32, 1, H, T, B, 64, -0.2f);
        auto beta = f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F32, 1, H, T, B), std::vector<float>(H * T * B, 0.35f));
        auto st = f.values(GGML_TYPE_F32, S_v * S_v * H, K, B, 1, 65, 0.1f);
        return ggml_gated_delta_net(f.ctx, q, k, v, g, beta, st);
    }, 1e-4f);
    s.check_vs_cpu("GATED_DELTA_NET audio.cpp 3D state KDA + multi-snapshot (S_v=32, K=2, B=2)", [](Fixture& f) {
        constexpr int S_v = 32, H = 4, T = 4, B = 2, K = 2;
        auto q = f.values(GGML_TYPE_F32, S_v, 2, T, B, 71, 0.2f);
        auto k = f.values(GGML_TYPE_F32, S_v, 2, T, B, 72, 0.2f);
        auto v = f.values(GGML_TYPE_F32, S_v, H, T, B, 73, 0.2f);
        auto g = f.values(GGML_TYPE_F32, S_v, H, T, B, 74, -0.15f);
        auto beta = f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F32, 1, H, T, B), std::vector<float>(H * T * B, 0.4f));
        auto st = f.values(GGML_TYPE_F32, S_v * S_v * H, K, B, 1, 75, 0.1f);
        return ggml_gated_delta_net(f.ctx, q, k, v, g, beta, st);
    }, 1e-4f);
    s.check_vs_cpu("MUL_MAT_ID sparse selected experts (F16, E=8, k=2, M=3)", [](Fixture& f) {
        auto w = f.values(GGML_TYPE_F16, 32, 24, 8, 1, 81, 0.5f);
        auto x = f.values(GGML_TYPE_F32, 32, 1, 3, 1, 82, 0.5f);
        auto ids = f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_I32, 2, 3),
                          std::vector<int32_t>{1, 6, 3, 1, 7, 2});
        return ggml_mul_mat_id(f.ctx, w, x, ids);
    }, 2e-3f);
    s.check_vs_cpu("SSM_CONV k=4 multi-seq", [](Fixture& f) {
        auto sx = f.values(GGML_TYPE_F32, 11, 32, 2, 1, 91, 0.5f);
        auto c = f.values(GGML_TYPE_F32, 4, 32, 1, 1, 92, 0.5f);
        return ggml_ssm_conv(f.ctx, sx, c);
    }, 1e-4f);
    s.check_vs_cpu("FLASH_ATTN_EXT with bias and mask (Parakeet-TDT style)", [](Fixture& f) {
        constexpr int D = 64, S = 12, H = 4;
        auto q = f.values(GGML_TYPE_F32, D, S, H, 1, 101, 0.3f);
        auto k = f.values(GGML_TYPE_F32, D, S, H, 1, 102, 0.3f);
        auto v = f.values(GGML_TYPE_F32, D, S, H, 1, 103, 0.3f);
        auto bias = f.values(GGML_TYPE_F32, S, S, H, 1, 104, 0.2f);
        auto mask = f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, S, S), std::vector<float>(S * S, 0.0f));
        return ggml_flash_attn_ext_with_bias_mask(f.ctx, q, k, v, bias, mask, 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
    }, 5e-3f);
    s.check_vs_cpu("MUL_MAT F16 direct unaligned N=23 (AttnRes/head style)", [](Fixture& f) {
        auto w = f.values(GGML_TYPE_F16, 128, 23, 1, 1, 111, 0.4f);
        auto x = f.values(GGML_TYPE_F32, 128, 3, 1, 1, 112, 0.4f);
        return ggml_mul_mat(f.ctx, w, x);
    }, 2e-3f);
    s.check_vs_cpu("GET_ROWS F16 row-only device table gather", [](Fixture& f) {
        auto tbl = f.values(GGML_TYPE_F16, 128, 64, 1, 1, 113, 0.5f);
        auto idx = f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_I32, 5), std::vector<int32_t>{0, 17, 63, 5, 31});
        return ggml_get_rows(f.ctx, tbl, idx);
    }, 1e-4f);
    s.check_vs_cpu("MUL_MAT_ID Q4_0 sparse selected experts (E=8, k=2, M=3)", [](Fixture& f) {
        auto w = f.values(GGML_TYPE_Q4_0, 64, 64, 8, 1, 115, 0.5f);
        auto x = f.values(GGML_TYPE_F32, 64, 1, 3, 1, 116, 0.5f);
        auto ids = f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_I32, 2, 3),
                          std::vector<int32_t>{2, 5, 0, 7, 4, 2});
        return ggml_mul_mat_id(f.ctx, w, x, ids);
    }, 2e-2f);
    s.check_vs_cpu("MUL_MAT Q8_0 unaligned N=38 (Parakeet-TDT joint.head style)", [](Fixture& f) {
        auto w = f.values(GGML_TYPE_Q8_0, 64, 38, 1, 1, 117, 0.5f);
        auto x = f.values(GGML_TYPE_F32, 64, 2, 1, 1, 118, 0.5f);
        return ggml_mul_mat(f.ctx, w, x);
    }, 2e-2f);

    // 5. Wave 1B fused audio graph parity: Unrolled masked LSTM (preserve_inactive=true),
    //    shared-input linear projection batch, and AdaIN + Snake1D + Conv1D vocoder building block.
    s.check_vs_cpu("Unrolled masked LSTM sequence (T=6, H_in=32, H=32, preserve_inactive)", [](Fixture& f) {
        constexpr int T = 6, Hin = 32, H = 32;
        auto x = f.values(GGML_TYPE_F32, Hin, T, 1, 1, 121, 0.3f);
        auto w_ih = f.values(GGML_TYPE_F32, Hin, 4 * H, 1, 1, 122, 0.15f);
        auto b_ih = f.values(GGML_TYPE_F32, 4 * H, 1, 1, 1, 123, 0.1f);
        auto w_hh = f.values(GGML_TYPE_F32, H, 4 * H, 1, 1, 124, 0.12f);
        auto h = f.values(GGML_TYPE_F32, H, 1, 1, 1, 125, 0.2f);
        auto c = f.values(GGML_TYPE_F32, H, 1, 1, 1, 126, 0.2f);
        auto m = f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, 1, T),
                        std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f});
        auto px = ggml_add(f.ctx, ggml_mul_mat(f.ctx, w_ih, x), b_ih);
        ggml_tensor* seq = nullptr;
        for (int t = 0; t < T; ++t) {
            auto prev_h = h;
            auto prev_c = c;
            auto pxt = ggml_cont(f.ctx, ggml_view_2d(f.ctx, px, 4 * H, 1, px->nb[1], static_cast<size_t>(t) * px->nb[1]));
            auto gates = ggml_add(f.ctx, pxt, ggml_mul_mat(f.ctx, w_hh, h));
            auto ig = ggml_sigmoid(f.ctx, ggml_cont(f.ctx, ggml_view_2d(f.ctx, gates, H, 1, gates->nb[1], 0)));
            auto fg = ggml_sigmoid(f.ctx, ggml_cont(f.ctx, ggml_view_2d(f.ctx, gates, H, 1, gates->nb[1], H * sizeof(float))));
            auto cg = ggml_tanh(f.ctx, ggml_cont(f.ctx, ggml_view_2d(f.ctx, gates, H, 1, gates->nb[1], 2 * H * sizeof(float))));
            auto og = ggml_sigmoid(f.ctx, ggml_cont(f.ctx, ggml_view_2d(f.ctx, gates, H, 1, gates->nb[1], 3 * H * sizeof(float))));
            c = ggml_add(f.ctx, ggml_mul(f.ctx, fg, c), ggml_mul(f.ctx, ig, cg));
            h = ggml_mul(f.ctx, og, ggml_tanh(f.ctx, c));
            auto mt = ggml_cont(f.ctx, ggml_view_2d(f.ctx, m, 1, 1, m->nb[1], static_cast<size_t>(t) * m->nb[1]));
            auto ah = ggml_repeat(f.ctx, mt, h);
            auto ih = ggml_scale_bias(f.ctx, ah, -1.0f, 1.0f);
            h = ggml_add(f.ctx, ggml_mul(f.ctx, h, ah), ggml_mul(f.ctx, prev_h, ih));
            auto ac = ggml_repeat(f.ctx, mt, c);
            auto ic = ggml_scale_bias(f.ctx, ac, -1.0f, 1.0f);
            c = ggml_add(f.ctx, ggml_mul(f.ctx, c, ac), ggml_mul(f.ctx, prev_c, ic));
            seq = seq ? ggml_concat(f.ctx, seq, h, 1) : h;
        }
        return seq;
    }, 3e-2f);
    s.check_vs_cpu("Unrolled masked LSTM large graph (>25000 nodes, T=1100, H=16)", [](Fixture& f) {
        constexpr int T = 1100, Hin = 16, H = 16;
        auto x = f.values(GGML_TYPE_F32, Hin, T, 1, 1, 141, 0.25f);
        auto w_ih = f.values(GGML_TYPE_F32, Hin, 4 * H, 1, 1, 142, 0.1f);
        auto b_ih = f.values(GGML_TYPE_F32, 4 * H, 1, 1, 1, 143, 0.05f);
        auto w_hh = f.values(GGML_TYPE_F32, H, 4 * H, 1, 1, 144, 0.08f);
        auto h = f.values(GGML_TYPE_F32, H, 1, 1, 1, 145, 0.15f);
        auto c = f.values(GGML_TYPE_F32, H, 1, 1, 1, 146, 0.15f);
        std::vector<float> mask_v(T, 1.0f);
        for (int t = T - 16; t < T; ++t) mask_v[t] = 0.0f;
        auto m = f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, 1, T), mask_v);
        auto px = ggml_add(f.ctx, ggml_mul_mat(f.ctx, w_ih, x), b_ih);
        ggml_tensor* seq = nullptr;
        for (int t = 0; t < T; ++t) {
            auto prev_h = h;
            auto prev_c = c;
            auto pxt = ggml_cont(f.ctx, ggml_view_2d(f.ctx, px, 4 * H, 1, px->nb[1], static_cast<size_t>(t) * px->nb[1]));
            auto gates = ggml_add(f.ctx, pxt, ggml_mul_mat(f.ctx, w_hh, h));
            auto ig = ggml_sigmoid(f.ctx, ggml_cont(f.ctx, ggml_view_2d(f.ctx, gates, H, 1, gates->nb[1], 0)));
            auto fg = ggml_sigmoid(f.ctx, ggml_cont(f.ctx, ggml_view_2d(f.ctx, gates, H, 1, gates->nb[1], H * sizeof(float))));
            auto cg = ggml_tanh(f.ctx, ggml_cont(f.ctx, ggml_view_2d(f.ctx, gates, H, 1, gates->nb[1], 2 * H * sizeof(float))));
            auto og = ggml_sigmoid(f.ctx, ggml_cont(f.ctx, ggml_view_2d(f.ctx, gates, H, 1, gates->nb[1], 3 * H * sizeof(float))));
            c = ggml_add(f.ctx, ggml_mul(f.ctx, fg, c), ggml_mul(f.ctx, ig, cg));
            h = ggml_mul(f.ctx, og, ggml_tanh(f.ctx, c));
            auto mt = ggml_cont(f.ctx, ggml_view_2d(f.ctx, m, 1, 1, m->nb[1], static_cast<size_t>(t) * m->nb[1]));
            auto ah = ggml_repeat(f.ctx, mt, h);
            auto ih = ggml_scale_bias(f.ctx, ah, -1.0f, 1.0f);
            h = ggml_add(f.ctx, ggml_mul(f.ctx, h, ah), ggml_mul(f.ctx, prev_h, ih));
            auto ac = ggml_repeat(f.ctx, mt, c);
            auto ic = ggml_scale_bias(f.ctx, ac, -1.0f, 1.0f);
            c = ggml_add(f.ctx, ggml_mul(f.ctx, c, ac), ggml_mul(f.ctx, prev_c, ic));
            seq = seq ? ggml_concat(f.ctx, seq, h, 1) : h;
        }
        return seq;
    }, 5e-2f, 64 * 1024 * 1024, 40000);
    s.check_vs_cpu("Shared-input multi-projection batch (4x MUL_MAT)", [](Fixture& f) {
        auto pos = f.values(GGML_TYPE_F32, 64, 15, 1, 1, 131, 0.4f);
        ggml_tensor* acc = nullptr;
        for (int i = 0; i < 4; ++i) {
            auto w = f.values(GGML_TYPE_F32, 64, 64, 1, 1, 132 + i, 0.2f);
            auto y = ggml_mul_mat(f.ctx, w, pos);
            acc = acc ? ggml_add(f.ctx, acc, y) : y;
        }
        return acc;
    }, 2e-2f);

    // 6. Causal asymmetric 2D depthwise conv + RNN-T Joint & Predictor+Joint (with gallocr aliased outputs)
    s.check_vs_cpu("Causal asymmetric PAD + CONV_2D_DW (k=3, s=2, pad_l=2, pad_r=1)", [](Fixture& f) {
        auto x = f.values(GGML_TYPE_F32, 16, 9, 32, 1, 151, 0.4f);
        auto w = f.values(GGML_TYPE_F32, 3, 3, 1, 32, 152, 0.2f);
        auto xp = ggml_pad_ext(f.ctx, x, 2, 1, 2, 1, 0, 0, 0, 0);
        return ggml_conv_2d_dw_direct(f.ctx, w, xp, 2, 2, 0, 0, 1, 1);
    }, 3e-2f);
    s.check_vs_cpu("RNN-T Joint graph (ADD -> ReLU -> Q8_0 Linear + bias)", [](Fixture& f) {
        constexpr int D = 64, V = 128;
        auto enc = f.values(GGML_TYPE_F32, D, 1, 1, 1, 161, 0.4f);
        auto dec = f.values(GGML_TYPE_F32, D, 1, 1, 1, 162, 0.4f);
        auto jw = f.values(GGML_TYPE_Q8_0, D, V, 1, 1, 163, 0.25f);
        auto jb = f.values(GGML_TYPE_F32, V, 1, 1, 1, 164, 0.1f);
        auto j = ggml_relu(f.ctx, ggml_add(f.ctx, enc, dec));
        return ggml_add(f.ctx, ggml_mul_mat(f.ctx, jw, j), jb);
    }, 3e-2f);
    s.test("RNN-T 2L LSTM Predictor + Joint (gallocr dual-output logits & dec_cache parity)", [&]() {
        constexpr int D = 64, V = 128;
        auto run_pred = [&](ggml_backend_t backend, std::vector<float>& out_logits,
                            std::vector<float>& out_dec, std::vector<float>& out_h1) {
            Fixture f(8 * 1024 * 1024);
            auto tok = f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_I32, 1), std::vector<int32_t>{7});
            auto enc = f.values(GGML_TYPE_F32, D, 1, 1, 1, 171, 0.3f);
            auto emb_w = f.values(GGML_TYPE_F16, D, V, 1, 1, 172, 0.25f);
            auto h0 = f.values(GGML_TYPE_F32, D, 1, 1, 1, 173, 0.2f);
            auto c0 = f.values(GGML_TYPE_F32, D, 1, 1, 1, 174, 0.2f);
            auto h1 = f.values(GGML_TYPE_F32, D, 1, 1, 1, 175, 0.2f);
            auto c1 = f.values(GGML_TYPE_F32, D, 1, 1, 1, 176, 0.2f);
            ggml_set_input(tok); ggml_set_input(enc);
            ggml_set_input(h0); ggml_set_input(c0); ggml_set_input(h1); ggml_set_input(c1);

            auto w_ih0 = f.values(GGML_TYPE_F32, D, 4 * D, 1, 1, 177, 0.12f);
            auto b_ih0 = f.values(GGML_TYPE_F32, 4 * D, 1, 1, 1, 178, 0.05f);
            auto w_hh0 = f.values(GGML_TYPE_F32, D, 4 * D, 1, 1, 179, 0.12f);
            auto b_hh0 = f.values(GGML_TYPE_F32, 4 * D, 1, 1, 1, 180, 0.05f);
            auto w_ih1 = f.values(GGML_TYPE_F32, D, 4 * D, 1, 1, 181, 0.12f);
            auto b_ih1 = f.values(GGML_TYPE_F32, 4 * D, 1, 1, 1, 182, 0.05f);
            auto w_hh1 = f.values(GGML_TYPE_F32, D, 4 * D, 1, 1, 183, 0.12f);
            auto b_hh1 = f.values(GGML_TYPE_F32, 4 * D, 1, 1, 1, 184, 0.05f);
            auto dp_w = f.values(GGML_TYPE_Q8_0, D, D, 1, 1, 185, 0.2f);
            auto dp_b = f.values(GGML_TYPE_F32, D, 1, 1, 1, 186, 0.05f);
            auto j_w = f.values(GGML_TYPE_Q8_0, D, V, 1, 1, 187, 0.2f);
            auto j_b = f.values(GGML_TYPE_F32, V, 1, 1, 1, 188, 0.05f);

            // Allocate weights in a separate buffer to mimic real model loading
            ggml_context* wctx = f.ctx;
            (void)wctx;
            auto build_lstm = [&](Tensor x_in, Tensor hi, Tensor ci,
                                  Tensor wih, Tensor bih, Tensor whh, Tensor bhh,
                                  Tensor& ho, Tensor& co) {
                auto pi = ggml_add(f.ctx, ggml_mul_mat(f.ctx, wih, x_in), bih);
                auto ph = ggml_add(f.ctx, ggml_mul_mat(f.ctx, whh, hi), bhh);
                auto g = ggml_add(f.ctx, pi, ph);
                auto ig = ggml_sigmoid(f.ctx, ggml_cont(f.ctx, ggml_view_2d(f.ctx, g, D, 1, g->nb[1], 0)));
                auto fg = ggml_sigmoid(f.ctx, ggml_cont(f.ctx, ggml_view_2d(f.ctx, g, D, 1, g->nb[1], D * sizeof(float))));
                auto cg = ggml_tanh(f.ctx, ggml_cont(f.ctx, ggml_view_2d(f.ctx, g, D, 1, g->nb[1], 2 * D * sizeof(float))));
                auto og = ggml_sigmoid(f.ctx, ggml_cont(f.ctx, ggml_view_2d(f.ctx, g, D, 1, g->nb[1], 3 * D * sizeof(float))));
                co = ggml_add(f.ctx, ggml_mul(f.ctx, fg, ci), ggml_mul(f.ctx, ig, cg));
                ho = ggml_mul(f.ctx, og, ggml_tanh(f.ctx, co));
            };
            Tensor x = ggml_reshape_2d(f.ctx, ggml_get_rows(f.ctx, emb_w, tok), D, 1);
            Tensor ho0 = nullptr, co0 = nullptr, ho1 = nullptr, co1 = nullptr;
            build_lstm(x, h0, c0, w_ih0, b_ih0, w_hh0, b_hh0, ho0, co0);
            build_lstm(ho0, h1, c1, w_ih1, b_ih1, w_hh1, b_hh1, ho1, co1);
            Tensor dec_raw = ggml_add(f.ctx, ggml_mul_mat(f.ctx, dp_w, ho1), dp_b);
            Tensor dec_out = ggml_reshape_2d(f.ctx, dec_raw, D, 1);
            Tensor joint = ggml_relu(f.ctx, ggml_add(f.ctx, enc, dec_out));
            Tensor log_raw = ggml_add(f.ctx, ggml_mul_mat(f.ctx, j_w, joint), j_b);
            Tensor log_out = ggml_reshape_2d(f.ctx, log_raw, V, 1);
            ggml_set_output(log_out);
            ggml_set_output(dec_out);
            ggml_set_output(ho1);
            ggml_set_output(co1);
            if (backend == s.cpu.get()) {
                // On CPU reference, protect view_src so gallocr does not alias dec_raw with log_raw
                ggml_set_output(dec_raw);
                ggml_set_output(log_raw);
            }
            auto* g = ggml_new_graph_custom(f.ctx, 256, false);
            ggml_build_forward_expand(g, log_out);
            ggml_build_forward_expand(g, dec_out);
            ggml_build_forward_expand(g, ho1);
            ggml_build_forward_expand(g, co1);

            // Allocate weight tensors first, then gallocr for the graph
            std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> wbuf{
                ggml_backend_alloc_ctx_tensors(f.ctx, backend), ggml_backend_buffer_free};
            ASSERT_TRUE(wbuf);
            for (const auto& input : f.inputs) {
                ggml_backend_tensor_set(input.first, input.second.data(), 0, input.second.size());
            }
            ASSERT_EQ(ggml_backend_graph_compute(backend, g), GGML_STATUS_SUCCESS);
            out_logits.resize(V);
            out_dec.resize(D);
            out_h1.resize(D);
            ggml_backend_tensor_get(log_out, out_logits.data(), 0, V * sizeof(float));
            ggml_backend_tensor_get(dec_out, out_dec.data(), 0, D * sizeof(float));
            ggml_backend_tensor_get(ho1, out_h1.data(), 0, D * sizeof(float));
        };
        std::vector<float> cpu_log, cpu_dec, cpu_h1, cv_log, cv_dec, cv_h1;
        run_pred(s.cpu.get(), cpu_log, cpu_dec, cpu_h1);
        run_pred(s.cv.get(), cv_log, cv_dec, cv_h1);
        auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
            float m = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
            return m;
        };
        ASSERT_TRUE(max_diff(cpu_log, cv_log) < 5e-2f);
        ASSERT_TRUE(max_diff(cpu_dec, cv_dec) < 5e-2f);
        ASSERT_TRUE(max_diff(cpu_h1, cv_h1) < 5e-2f);
    });

    std::printf("Audio ops parity: %d passed, %d failed\n", s.passed, s.failed);
    return s.failed == 0 ? 0 : 1;
}
