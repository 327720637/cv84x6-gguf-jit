// Independent graphs and storage for the upstream CPU and the loaded plugin.
#include "test_framework.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <utility>

namespace {

using Tensor = ggml_tensor*;
using Bytes = std::vector<uint8_t>;
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

struct Fixture {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> owner{
        ggml_init({1024 * 1024, nullptr, true}), ggml_free};
    ggml_context* ctx = owner.get();
    std::vector<std::pair<Tensor, Bytes>> inputs;

    template<class T>
    Tensor data(Tensor t, const std::vector<T>& values) {
        Bytes bytes(ggml_nbytes(t));
        ASSERT_EQ(bytes.size(), values.size() * sizeof(T));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        inputs.emplace_back(t, std::move(bytes));
        return t;
    }

    Tensor f32(const std::vector<float>& values) {
        return data(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, values.size()), values);
    }

    Tensor i32(const std::vector<int32_t>& values, int rows = 1) {
        return data(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, values.size() / rows, rows), values);
    }

    Tensor values(ggml_type type, int x, int y = 1, int z = 1, int w = 1, int seed = 0, float scale = 1.0f) {
        auto* t = ggml_new_tensor_4d(ctx, type, x, y, z, w);
        const auto n = ggml_nelements(t);
        std::vector<float> v(n);
        for (int64_t i = 0; i < n; ++i) v[i] = scale * ((i * 17 + seed * 7) % 43 - 21) / 16.0f;
        if (type == GGML_TYPE_F32) return data(t, v);
        if (type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(n);
            ggml_fp32_to_fp16_row(v.data(), h.data(), n);
            return data(t, h);
        }
        if (type == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> h(n);
            ggml_fp32_to_bf16_row_ref(v.data(), h.data(), n);
            return data(t, h);
        }
        if (type == GGML_TYPE_I32) {
            std::vector<int32_t> a(n);
            for (int64_t i = 0; i < n; ++i) a[i] = INT32_MIN + 197 * i;
            return data(t, a);
        }
        if (type == GGML_TYPE_I64) {
            std::vector<int64_t> a(n);
            for (int64_t i = 0; i < n; ++i) a[i] = (i % 2 ? -1 : 1) * ((INT64_C(1) << 60) + 2 * i + 1);
            return data(t, a);
        }
        if (ggml_blck_size(type) == 1) {
            Bytes raw(ggml_nbytes(t));
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>(17 * i + seed);
            return data(t, raw);
        }
        ASSERT_TRUE(ggml_is_quantized(type));
        Bytes bytes(ggml_nbytes(t));
        std::vector<float> importance(x, 1.0f);
        ASSERT_EQ(ggml_quantize_chunk(type, v.data(), bytes.data(), 0, n / x, x, importance.data()), bytes.size());
        return data(t, bytes);
    }

    Tensor slice(ggml_type type) {
        auto base = values(type, 5, 4, 3, 3);
        return ggml_view_4d(ctx, base, 3, 2, 2, 2, base->nb[1], base->nb[2], base->nb[3], base->nb[0]);
    }
};

using Build = std::function<Tensor(Fixture&)>;
enum class Expect { Success, Unsupported, InvalidInput };
struct Result {
    ggml_type type;
    Bytes bytes;
};

struct Suite {
    Backend cpu{ggml_backend_cpu_init(), ggml_backend_free};
    ggml_backend_dev_t dev;
    Backend cv;
    std::set<std::string> covered;
    int passed = 0;
    int failed = 0;

    explicit Suite(ggml_backend_dev_t device)
        : dev(device), cv(ggml_backend_dev_init(dev, nullptr), ggml_backend_free) {
        ASSERT_TRUE(cpu && cv);
        ggml_backend_cpu_set_n_threads(cpu.get(), 1);
    }

    Result run(ggml_backend_t backend, const Build& build, Expect expect = Expect::Success) {
        Fixture f;
        Tensor op = build(f);
        ASSERT_EQ(ggml_backend_dev_supports_op(dev, op), expect != Expect::Unsupported);
        // Materialize aliases to check the logical order of metadata-only ops.
        Tensor y = op;
        if (op->op == GGML_OP_NONE || op->op == GGML_OP_VIEW || op->op == GGML_OP_RESHAPE ||
            op->op == GGML_OP_TRANSPOSE || op->op == GGML_OP_PERMUTE || op->op == GGML_OP_SLEEP) {
            y = ggml_cont(f.ctx, op);
        }
        auto* graph = ggml_new_graph_custom(f.ctx, 128, false);
        ggml_build_forward_expand(graph, y);
        Tensor storage = y->view_src ? y->view_src : y;
        Tensor mirror = ggml_is_contiguous(storage) ? ggml_dup_tensor(f.ctx, storage) : nullptr;
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf{
            ggml_backend_alloc_ctx_tensors(f.ctx, backend), ggml_backend_buffer_free};
        ASSERT_TRUE(buf);
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        // Different nonzero sentinels catch skipped writes even when the
        // expected value is a negative index, -inf or a NaN. In-place ops
        // retain real input data in their backing allocation, including gaps.
        // Both byte patterns are far from zero as F32, even after tolerance.
        const uint8_t sentinel = backend == cpu.get() ? 0x5a : 0xc5;
        ggml_backend_buffer_clear(buf.get(), sentinel);
        for (const auto& input : f.inputs) {
            ggml_backend_tensor_set(input.first, input.second.data(), 0, input.second.size());
        }
        if (!y->view_src) {
            Bytes poison(ggml_nbytes(y), sentinel);
            ggml_backend_tensor_set(y, poison.data(), 0, poison.size());
        }
        if (mirror) {
            Bytes poison(ggml_nbytes(mirror), 0x6d);
            ggml_backend_tensor_set(mirror, poison.data(), 0, poison.size());
        }
        const auto status = ggml_backend_graph_compute(backend, graph);
        if (expect != Expect::Success) {
            ASSERT_EQ(status, GGML_STATUS_FAILED);
            return {y->type, {}};
        }
        ASSERT_EQ(status, GGML_STATUS_SUCCESS);
        Bytes output(ggml_nbytes(storage));
        ggml_backend_tensor_get(storage, output.data(), 0, output.size());
        // Check both the host read cache and the raw scheduler copy path.
        if (mirror) {
            ggml_backend_tensor_copy(storage, mirror);
            Bytes copied(output.size());
            ggml_backend_tensor_get(mirror, copied.data(), 0, copied.size());
            ASSERT_TRUE(copied == output);
        }
        if (backend == cv.get()) {
            covered.insert(std::string("GGML_OP_") + ggml_op_name(op->op));
            if (op->op == GGML_OP_UNARY) {
                covered.insert(std::string("GGML_UNARY_OP_") + ggml_unary_op_name(ggml_get_unary_op(op)));
            }
            if (op->op == GGML_OP_GLU) {
                covered.insert(std::string("GGML_GLU_OP_") + ggml_glu_op_name(ggml_get_glu_op(op)));
            }
        }
        return {y->type, std::move(output)};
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

    void check(const std::string& name, const Build& build, float tol = 1e-5f) {
        test(name, [&] {
            const auto ref = run(cpu.get(), build);
            const auto got = run(cv.get(), build);
            ASSERT_EQ(ref.type, got.type);
            ASSERT_EQ(ref.bytes.size(), got.bytes.size());
            if (ref.type != GGML_TYPE_F32) {
                ASSERT_TRUE(ref.bytes == got.bytes);
                return;
            }
            for (size_t offset = 0; offset < ref.bytes.size(); offset += sizeof(float)) {
                float a, b;
                std::memcpy(&a, ref.bytes.data() + offset, sizeof(a));
                std::memcpy(&b, got.bytes.data() + offset, sizeof(b));
                if (a == b || (std::isnan(a) && std::isnan(b))) continue;
                if (!(std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol * (1 + std::fabs(a)))) {
                    std::ostringstream msg;
                    msg << "element " << offset / sizeof(float) << " cpu=" << a << " plugin=" << b << " tol=" << tol;
                    throw test_fw::AssertionFailure(msg.str());
                }
            }
        });
    }

    // Direct convolution and unmasked GQA also form complete SD segments.
    // Exercise both the original FP32 node oracle and the device BF16 path
    // with identical inputs and independent backend allocations.
    void check_segment(const std::string& name, ggml_op op, const Build& build) {
#ifdef CV84X6_ENABLE_BMLIB
        constexpr const char* flag = "CV84X6_NO_SD_FUSION";
        const char* prior = std::getenv(flag);
        const bool had_override = prior != nullptr;
        const std::string saved = prior ? prior : "";
        ASSERT_EQ(setenv(flag, "1", 1), 0);
        check(name + " fallback", build);
        ASSERT_EQ(unsetenv(flag), 0);
        test(name + " fused BF16", [&] {
            const auto ref = run(cpu.get(), build);
            const auto got = run(cv.get(), build);
            ASSERT_EQ(ref.type, GGML_TYPE_F32);
            ASSERT_EQ(got.type, ref.type);
            ASSERT_EQ(got.bytes.size(), ref.bytes.size());
            for (size_t offset = 0; offset < ref.bytes.size(); offset += sizeof(float)) {
                float a, b;
                std::memcpy(&a, ref.bytes.data() + offset, sizeof(a));
                std::memcpy(&b, got.bytes.data() + offset, sizeof(b));
                ASSERT_TRUE(std::isfinite(a) && std::isfinite(b));
                ASSERT_EQ(b, ggml_bf16_to_fp32(ggml_fp32_to_bf16(b)));
                if (op == GGML_OP_CONV_2D) {
                    // The fixture inputs are exactly representable in BF16.
                    ASSERT_EQ(b, ggml_bf16_to_fp32(ggml_fp32_to_bf16(a)));
                } else {
                    // Attention rounds intermediate values as well as its output.
                    ASSERT_EQ(op, GGML_OP_FLASH_ATTN_EXT);
                    ASSERT_TRUE(std::fabs(a - b) <= (1.0f + std::fabs(a)) / 256.0f);
                }
            }
        });
        if (had_override) ASSERT_EQ(setenv(flag, saved.c_str(), 1), 0);
#else
        (void)op;
        check(name, build);
#endif
    }

    void reject(const std::string& name, const Build& build, Expect expect = Expect::Unsupported) {
        test(name, [&] { run(cv.get(), build, expect); });
    }
};

void copies(Suite& s) {
    s.check("SQRT([4,9])", [](Fixture& f) { return ggml_sqrt(f.ctx, f.f32({4, 9})); });
    s.check("REPEAT([4,9])", [](Fixture& f) {
        return ggml_repeat_4d(f.ctx, f.f32({4, 9}), 4, 1, 1, 1);
    });
    s.check("CONT i32 slice", [](Fixture& f) {
        auto x = f.i32({1, 2, 3, 4, 5, 6}, 2);
        return ggml_cont(f.ctx, ggml_view_2d(f.ctx, x, 2, 2, x->nb[1], 0));
    });
    s.check("NONE", [](Fixture& f) { return f.f32({4, 9}); });
    s.check("VIEW", [](Fixture& f) { return f.slice(GGML_TYPE_I32); });
    s.check("RESHAPE", [](Fixture& f) { return ggml_reshape_2d(f.ctx, f.f32({4, 9, 1, 7}), 2, 2); });
    s.check("PERMUTE", [](Fixture& f) { return ggml_permute(f.ctx, f.slice(GGML_TYPE_I64), 3, 1, 0, 2); });
    s.check("TRANSPOSE", [](Fixture& f) { return ggml_transpose(f.ctx, f.values(GGML_TYPE_F32, 5, 3)); });
#ifndef CV84X6_ENABLE_BMLIB
    s.check("SLEEP", [](Fixture& f) { return ggml_sleep(f.ctx, f.f32({4, 9}), 1); });
#endif
    for (auto type : {GGML_TYPE_I8, GGML_TYPE_I16, GGML_TYPE_F64, GGML_TYPE_F8_E4M3}) {
        s.check(std::string("CONT raw ") + ggml_type_name(type), [=](Fixture& f) {
            return ggml_cont(f.ctx, ggml_transpose(f.ctx, f.slice(type)));
        });
    }
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_I32, GGML_TYPE_I64}) {
        const std::string t = ggml_type_name(type);
        s.check("CONT transposed slice " + t, [=](Fixture& f) {
            return ggml_cont(f.ctx, ggml_transpose(f.ctx, f.slice(type)));
        });
        s.check("DUP 4D " + t, [=](Fixture& f) { return ggml_dup(f.ctx, f.slice(type)); });
        s.check("CPY 4D into slice " + t, [=](Fixture& f) {
            auto src = ggml_permute(f.ctx, f.slice(type), 1, 0, 3, 2);
            auto dst = ggml_view_4d(f.ctx, f.values(type, 6, 5, 4, 2), 3, 2, 2, 2,
                                    6 * ggml_type_size(type), 30 * ggml_type_size(type),
                                    120 * ggml_type_size(type), 2 * ggml_type_size(type));
            return ggml_cpy(f.ctx, src, dst);
        });
        if (type != GGML_TYPE_I64) {
            s.check("REPEAT 4D " + t, [=](Fixture& f) { return ggml_repeat_4d(f.ctx, f.slice(type), 6, 4, 2, 4); });
        }
    }
    for (auto a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (auto b : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
            if (a == b) continue;
            s.check(std::string("CAST ") + ggml_type_name(a) + " -> " + ggml_type_name(b), [=](Fixture& f) {
                return ggml_cast(f.ctx, f.slice(a), b);
            });
        }
    }
    s.test("integer compute buffer partial writes, view aliases and raw copies", [&] {
        Fixture f;
        auto base = ggml_new_tensor_1d(f.ctx, GGML_TYPE_I64, 32);
        auto view = ggml_view_1d(f.ctx, base, 16, 4 * sizeof(int64_t));
        auto copy = ggml_dup_tensor(f.ctx, base);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf{
            ggml_backend_alloc_ctx_tensors(f.ctx, s.cv.get()), ggml_backend_buffer_free};
        ASSERT_TRUE(buf);
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        ggml_backend_buffer_clear(buf.get(), 0xa5);
        std::vector<int64_t> ref(32, INT64_MAX);
        std::vector<int64_t> got(ref.size());
        const auto bytes = ggml_nbytes(base);
        ggml_backend_tensor_set(base, ref.data(), 0, bytes);
        auto check_copy = [&] {
            ggml_backend_tensor_copy(base, copy);
            for (auto t : {base, copy}) {
                ggml_backend_tensor_get(t, got.data(), 0, bytes);
                ASSERT_TRUE(ref == got);
            }
        };
        check_copy();
        ref[5] = INT64_MIN + 1;
        ggml_backend_tensor_set(view, &ref[5], sizeof(int64_t), sizeof(int64_t));
        check_copy();
        ggml_backend_tensor_set(base, ref.data(), 0, bytes);
        ggml_backend_tensor_memset(view, 0, 0, 2 * sizeof(int64_t));
        ref[4] = ref[5] = 0;
        check_copy();
    });
    s.check("I32 to F32", [](Fixture& f) { return ggml_cast(f.ctx, f.slice(GGML_TYPE_I32), GGML_TYPE_F32); });
    s.check("F32 to I32", [](Fixture& f) { return ggml_cast(f.ctx, f.slice(GGML_TYPE_F32), GGML_TYPE_I32); });
    // The pinned CPU backend does not implement cross-width integer casts.
    s.test("native I32 <-> I64", [&] {
        const std::vector<int32_t> input{INT32_MIN, -1, 0, INT32_MAX};
        auto got = s.run(s.cv.get(), [&](Fixture& f) {
            return ggml_cast(f.ctx, ggml_cast(f.ctx, f.i32(input), GGML_TYPE_I64), GGML_TYPE_I32);
        });
        ASSERT_EQ(got.bytes.size(), input.size() * sizeof(int32_t));
        ASSERT_EQ(std::memcmp(got.bytes.data(), input.data(), got.bytes.size()), 0);
    });
    s.reject("overflowing integer narrowing", [](Fixture& f) {
        return ggml_cast(f.ctx, f.values(GGML_TYPE_I64, 8), GGML_TYPE_I32);
    }, Expect::InvalidInput);
    s.reject("invalid float narrowing", [](Fixture& f) {
        return ggml_cast(f.ctx, f.f32({0, std::numeric_limits<float>::infinity()}), GGML_TYPE_I32);
    }, Expect::InvalidInput);
    s.reject("unknown op code", [](Fixture& f) {
        auto* y = ggml_sqr(f.ctx, f.f32({2, 3}));
        y->op = GGML_OP_COUNT;
        return y;
    });
    s.reject("unimplemented DIAG", [](Fixture& f) { return ggml_diag(f.ctx, f.f32({2, 3})); });
    s.reject("unimplemented UNARY", [](Fixture& f) { return ggml_ceil(f.ctx, f.f32({2.5f, -3.5f})); });
    s.reject("unimplemented GLU", [](Fixture& f) {
        return ggml_reglu_split(f.ctx, f.f32({2, 3}), f.f32({4, 5}));
    });
}

void elementwise(Suite& s) {
    for (auto op : {GGML_UNARY_OP_SILU, GGML_UNARY_OP_SIGMOID, GGML_UNARY_OP_SOFTPLUS, GGML_UNARY_OP_GELU,
                    GGML_UNARY_OP_GELU_ERF, GGML_UNARY_OP_GELU_QUICK, GGML_UNARY_OP_STEP, GGML_UNARY_OP_TANH,
                    GGML_UNARY_OP_ABS, GGML_UNARY_OP_SGN, GGML_UNARY_OP_RELU, GGML_UNARY_OP_ELU,
                    GGML_UNARY_OP_NEG, GGML_UNARY_OP_EXP, GGML_UNARY_OP_FLOOR}) {
        s.check(ggml_unary_op_name(op), [=](Fixture& f) {
            return ggml_unary(f.ctx, f.f32({-30, -2.5f, -0.25f, 0, 0.5f, 3.7f, 24}), op);
        });
    }
    s.check("PAD_REFLECT_1D", [](Fixture& f) {
        return ggml_pad_reflect_1d(f.ctx, f.values(GGML_TYPE_F32, 13, 3, 2, 1, 7), 4, 5);
    });
    s.check("COS", [](Fixture& f) { return ggml_cos(f.ctx, f.values(GGML_TYPE_F32, 13, 2)); });
    s.check("SIN", [](Fixture& f) { return ggml_sin(f.ctx, f.values(GGML_TYPE_F32, 13, 2, 1, 1, 3)); });
    s.check("SQR", [](Fixture& f) { return ggml_sqr(f.ctx, f.values(GGML_TYPE_F32, 13, 2, 1, 1, 5)); });
    s.check("MEAN", [](Fixture& f) { return ggml_mean(f.ctx, f.slice(GGML_TYPE_F32)); });
    for (auto tt : {GGML_TRI_TYPE_UPPER_DIAG, GGML_TRI_TYPE_UPPER, GGML_TRI_TYPE_LOWER_DIAG, GGML_TRI_TYPE_LOWER}) {
        s.check("TRI " + std::to_string(static_cast<int>(tt)), [=](Fixture& f) {
            return ggml_tri(f.ctx, f.values(GGML_TYPE_F32, 5, 5, 2, 2, 2), tt);
        });
    }
    for (auto op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_GEGLU_ERF}) {
        for (bool swapped : {false, true}) {
            s.check(std::string(ggml_glu_op_name(op)) + (swapped ? " packed swapped" : " packed"), [=](Fixture& f) {
                return ggml_glu(f.ctx, f.values(GGML_TYPE_F32, 32, 3), op, swapped);
            });
        }
        s.check(ggml_glu_op_name(op), [=](Fixture& f) {
            return ggml_glu_split(f.ctx, f.values(GGML_TYPE_F32, 16, 3), f.values(GGML_TYPE_F32, 16, 3, 1, 1, 5), op);
        });
    }
    s.check("SWIGLU_OAI", [](Fixture& f) {
        std::vector<float> g_vals(32 * 4), u_vals(32 * 4);
        for (size_t i = 0; i < g_vals.size(); ++i) {
            g_vals[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 1.5f; // spans [-13.5, +13.5]
            u_vals[i] = static_cast<float>(static_cast<int>((i * 7) % 19) - 9) * 1.5f;
        }
        auto g = f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, 32, 4), g_vals);
        auto u = f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, 32, 4), u_vals);
        return ggml_swiglu_oai(f.ctx, g, u, 1.702f, 7.0f);
    });
    s.check("ADD_ID", [](Fixture& f) {
        auto as = f.values(GGML_TYPE_F32, 16, 3, 4);
        auto b = f.values(GGML_TYPE_F32, 16, 8, 1, 1, 3);
        auto ids = f.i32({0, 5, -1,  2, 7, 1,  -1, 3, 6,  4, 0, 2}, 4);
        return ggml_add_id(f.ctx, as, b, ids);
    });
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        s.check(std::string("FILL ") + ggml_type_name(type), [=](Fixture& f) {
            return ggml_fill(f.ctx, f.values(type, 11, 3), -0.375f);
        });
    }
    for (auto fn : {ggml_add, ggml_sub, ggml_mul, ggml_div}) {
        const std::string op = fn == ggml_add ? "ADD" : fn == ggml_sub ? "SUB" : fn == ggml_mul ? "MUL" : "DIV";
        s.check(op + " broadcast", [=](Fixture& f) {
            auto a = f.values(GGML_TYPE_F32, 6, 4, 2, 3);
            auto b = f.values(GGML_TYPE_F32, 3, 2, 1, 1, 2);
            return fn(f.ctx, a, b);
        });
    }
    s.check("ACC sub-slice", [](Fixture& f) {
        auto a = f.values(GGML_TYPE_F32, 8, 6, 2, 1);
        auto b = f.values(GGML_TYPE_F32, 4, 3, 1, 1, 2);
        return ggml_acc(f.ctx, a, b, a->nb[1], a->nb[2], a->nb[3],
                        static_cast<size_t>(a->nb[1] + 2 * sizeof(float)));
    });
    for (int axis : {0, 1}) {
        s.check("CONCAT axis " + std::to_string(axis), [=](Fixture& f) {
            auto a = f.slice(GGML_TYPE_F32);
            auto b = f.values(GGML_TYPE_F32, axis ? 3 : 1, axis ? 1 : 2, 2, 2, 4);
            return ggml_concat(f.ctx, a, b, axis);
        });
    }
    s.check("SCALE + bias", [](Fixture& f) {
        return ggml_scale_bias(f.ctx, f.values(GGML_TYPE_F32, 7, 2), -2.5f, 0.375f);
    });
    s.check("CLAMP", [](Fixture& f) { return ggml_clamp(f.ctx, f.values(GGML_TYPE_F32, 17), -0.5f, 0.25f); });
    s.check("L2_NORM epsilon floor", [](Fixture& f) {
        return ggml_l2_norm(f.ctx, f.f32({0, 0.00001f, 0.0625f}), 0.25f);
    });
    s.check("L2_NORM", [](Fixture& f) { return ggml_l2_norm(f.ctx, f.values(GGML_TYPE_F32, 5, 2), 0.1f); });
    s.check("RMS_NORM", [](Fixture& f) { return ggml_rms_norm(f.ctx, f.slice(GGML_TYPE_F32), 1e-5f); });
    s.check("NORM", [](Fixture& f) { return ggml_norm(f.ctx, f.slice(GGML_TYPE_F32), 1e-5f); });
    s.check("GROUP_NORM", [](Fixture& f) {
        return ggml_group_norm(f.ctx, f.values(GGML_TYPE_F32, 4, 3, 8, 2), 4, 1e-5f);
    });
    s.check("TIMESTEP_EMBEDDING", [](Fixture& f) {
        return ggml_timestep_embedding(f.ctx, f.f32({0.0f, 12.5f, 999.0f}), 32, 10000);
    });
    s.check("ARANGE", [](Fixture& f) { return ggml_arange(f.ctx, -1.5f, 4.5f, 0.75f); });
    s.check("LOG signed", [](Fixture& f) { return ggml_log(f.ctx, f.f32({0, 1, 2, 3, -1})); });
    s.check("CUMSUM", [](Fixture& f) { return ggml_cumsum(f.ctx, f.values(GGML_TYPE_F32, 15)); });
    s.check("SUM", [](Fixture& f) { return ggml_sum(f.ctx, f.values(GGML_TYPE_F32, 15)); });
    s.check("SUM_ROWS", [](Fixture& f) { return ggml_sum_rows(f.ctx, f.slice(GGML_TYPE_F32)); });
    s.check("SOFT_MAX", [](Fixture& f) {
        return ggml_soft_max_ext(f.ctx, f.values(GGML_TYPE_F32, 8, 2), nullptr, 2.5f, 0.0f);
    });
    s.check("SOFT_MAX masked", [](Fixture& f) {
        return ggml_soft_max_ext(f.ctx, f.values(GGML_TYPE_F32, 8, 3, 4, 2),
                                 f.values(GGML_TYPE_F32, 8, 3, 2, 1, 2), 0.25f, 0.0f);
    });
    s.check("SOFT_MAX zero scale", [](Fixture& f) {
        return ggml_soft_max_ext(f.ctx, f.f32({-1, 2, 0, 5}), nullptr, 0.0f, 0.0f);
    });
    s.check("ARGMAX", [](Fixture& f) { return ggml_argmax(f.ctx, f.values(GGML_TYPE_F32, 5, 4)); });
    for (auto order : {GGML_SORT_ORDER_DESC, GGML_SORT_ORDER_ASC}) {
        s.check(order == GGML_SORT_ORDER_DESC ? "ARGSORT desc" : "ARGSORT asc", [=](Fixture& f) {
            return ggml_argsort(f.ctx, f.values(GGML_TYPE_F32, 48, 2), order);
        });
    }
    s.check("TOP_K", [](Fixture& f) { return ggml_top_k(f.ctx, f.values(GGML_TYPE_F32, 21, 4), 6); });
    s.check("TOP_K ties", [](Fixture& f) { return ggml_top_k(f.ctx, f.f32({1, 3, 3, 3, 3, 0, -1}), 3); });
    s.check("PAD asymmetric", [](Fixture& f) {
        return ggml_pad_ext(f.ctx, f.values(GGML_TYPE_F32, 3, 2, 2, 2), 1, 0, 2, 1, 1, 2, 1, 0);
    });
}

void convolution(Suite& s) {
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (const bool cwhn : {false, true}) {
            s.check(std::string("CONV_2D_DW ") + ggml_type_name(type) + (cwhn ? " CWHN" : " WHCN"), [=](Fixture& f) {
                auto x = f.values(GGML_TYPE_F32, 7, 5, 3, 2);
                auto k = f.values(type, 3, 2, 1, 3, 5);
                if (cwhn) {
                    x = ggml_permute(f.ctx, ggml_cont(f.ctx, ggml_permute(f.ctx, x, 1, 2, 0, 3)), 2, 0, 1, 3);
                    k = ggml_permute(f.ctx, ggml_cont(f.ctx, ggml_permute(f.ctx, k, 2, 3, 1, 0)), 3, 2, 0, 1);
                }
                return ggml_conv_2d_dw_direct(f.ctx, k, x, 2, 1, 2, 1, 2, 1);
            });
        }
    }
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        s.check(std::string("IM2COL 2D ") + ggml_type_name(type), [=](Fixture& f) {
            return ggml_im2col(f.ctx, f.values(type, 3, 2, 2, 1), f.values(GGML_TYPE_F32, 7, 5, 2, 2),
                               2, 1, 1, 1, 1, 2, true, type);
        });
        s.check(std::string("IM2COL 1D ") + ggml_type_name(type), [=](Fixture& f) {
            return ggml_im2col(f.ctx, f.values(type, 3, 2, 1), f.values(GGML_TYPE_F32, 7, 2, 3),
                               1, 0, 1, 0, 1, 0, false, type);
        });
        s.check(std::string("IM2COL_3D ") + ggml_type_name(type), [=](Fixture& f) {
            return ggml_im2col_3d(f.ctx, f.values(type, 3, 2, 2, 2 * 3), f.values(GGML_TYPE_F32, 5, 4, 3, 2 * 2),
                                  2, 1, 1, 1, 1, 0, 1, 1, 1, 1, type);
        });
        s.check(std::string("CONV_TRANSPOSE_1D ") + ggml_type_name(type), [=](Fixture& f) {
            return ggml_conv_transpose_1d(f.ctx, f.values(type, 4, 3, 2, 1, 3),
                                          f.values(GGML_TYPE_F32, 5, 2, 1, 1, 7), 2, 0, 1);
        });
    }
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        s.check(std::string("CONV_3D ") + ggml_type_name(type), [=](Fixture& f) {
            auto k = f.values(type, 3, 2, 2, 2 * 3, 5);
            auto x = f.values(GGML_TYPE_F32, 5, 4, 3, 2 * 2, 1);
            return ggml_conv_3d_direct(f.ctx, k, x, 1, 2, 1, 1, 0, 1, 1, 1, 1, 2, 2, 3);
        });
    }
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        s.check_segment(std::string("CONV_2D ") + ggml_type_name(type), GGML_OP_CONV_2D, [=](Fixture& f) {
            auto k = f.values(type, 3, 3, 4, 6, 3);
            auto x = f.values(GGML_TYPE_F32, 7, 5, 4, 2, 1);
            return ggml_conv_2d_direct(f.ctx, k, x, 1, 2, 1, 1, 1, 1);
        });
    }
    for (const uint32_t flag : {0u, uint32_t(GGML_SCALE_FLAG_ALIGN_CORNERS),
                                uint32_t(GGML_SCALE_FLAG_ANTIALIAS),
                                uint32_t(GGML_SCALE_FLAG_ALIGN_CORNERS) | uint32_t(GGML_SCALE_FLAG_ANTIALIAS)}) {
        const std::string tag = std::string("UPSCALE bilinear") +
                                ((flag & uint32_t(GGML_SCALE_FLAG_ALIGN_CORNERS)) ? " align" : "") +
                                ((flag & uint32_t(GGML_SCALE_FLAG_ANTIALIAS)) ? " antialias" : "");
        s.check(tag + " up", [=](Fixture& f) {
            return ggml_interpolate(f.ctx, f.values(GGML_TYPE_F32, 4, 3, 2, 2), 7, 5, 2, 2,
                                    uint32_t(GGML_SCALE_MODE_BILINEAR) | flag);
        });
        if (flag & uint32_t(GGML_SCALE_FLAG_ANTIALIAS)) {
            s.check(tag + " down", [=](Fixture& f) {
                return ggml_interpolate(f.ctx, f.values(GGML_TYPE_F32, 9, 7, 2, 1), 4, 3, 2, 1,
                                        uint32_t(GGML_SCALE_MODE_BILINEAR) | flag);
            });
        }
    }
    s.check("UPSCALE nearest", [](Fixture& f) {
        return ggml_interpolate(f.ctx, f.values(GGML_TYPE_F32, 4, 3, 2, 2), 8, 6, 2, 2,
                                uint32_t(GGML_SCALE_MODE_NEAREST));
    });
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        s.check(std::string("POOL_1D avg ") + ggml_type_name(type), [=](Fixture& f) {
            return ggml_pool_1d(f.ctx, f.values(type, 13, 4, 2, 1, 3), GGML_OP_POOL_AVG, 4, 3, 1);
        });
        s.check(std::string("POOL_1D max ") + ggml_type_name(type), [=](Fixture& f) {
            return ggml_pool_1d(f.ctx, f.values(type, 11, 3, 2, 1, 7), GGML_OP_POOL_MAX, 3, 2, 1);
        });
    }
    s.reject("POOL_1D unsupported bf16", [](Fixture& f) {
        return ggml_pool_1d(f.ctx, f.values(GGML_TYPE_BF16, 12, 2), GGML_OP_POOL_AVG, 3, 2, 0);
    });
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        s.check(std::string("POOL_2D avg ") + ggml_type_name(type), [=](Fixture& f) {
            return ggml_pool_2d(f.ctx, f.values(type, 9, 7, 4, 2, 3), GGML_OP_POOL_AVG, 3, 2, 2, 2, 1.0f, 0.0f);
        });
        s.check(std::string("POOL_2D max ") + ggml_type_name(type), [=](Fixture& f) {
            return ggml_pool_2d(f.ctx, f.values(type, 11, 9, 4, 2, 7), GGML_OP_POOL_MAX, 5, 5, 1, 1, 2.0f, 2.0f);
        });
    }
    s.reject("POOL_2D unsupported bf16", [](Fixture& f) {
        return ggml_pool_2d(f.ctx, f.values(GGML_TYPE_BF16, 8, 8, 2, 1), GGML_OP_POOL_MAX, 3, 3, 1, 1, 1.0f, 1.0f);
    });
    for (int width : {2, 3, 4, 5, 6, 7, 8, 9, 15}) {
        s.check("SSM_CONV width " + std::to_string(width), [=](Fixture& f) {
            return ggml_ssm_conv(f.ctx, f.values(GGML_TYPE_F32, 20, 5, 2), f.values(GGML_TYPE_F32, width, 5));
        });
    }
}

Tensor top_selection(Fixture& f, ggml_type type, int group, bool expanded,
                     const char* id = "ggml_internal_top_k_rows") {
    constexpr int kv = 8, top = 3, streams = 2;
    const int rows = group == 32 ? 33 : 3;
    const int n = rows * streams * 2;
    std::vector<int32_t> ids, extras;
    std::vector<float> scores;
    for (int i = 0; i < n; ++i) {
        ids.insert(ids.end(), {i % 4, i % 2 ? 1 : -1, i % 3 ? 3 : 99});
        extras.insert(extras.end(), {6, i % 2 ? 8 : 7});
        scores.insert(scores.end(), {0.5f, 1, -std::numeric_limits<float>::infinity(),
                                     i % 2 ? 2.0f : std::numeric_limits<float>::quiet_NaN()});
    }
    Tensor args[] = {
        f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_I32, top, rows, 2, streams), ids),
        expanded ? f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F32, 4, rows, 2, streams), scores) : nullptr,
        expanded ? f.i32({0, 2, 1, 4, 3, 5, -1, 5}, 4) : nullptr,
        expanded ? f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_I32, 2, rows, 2, streams), extras) : nullptr,
    };
    if (group == 0) {
        return ggml_top_k_mask(f.ctx, f.values(type, kv, 1, 2, 1), args[0], args[1], args[2], args[3]);
    }
    const int groups = (rows + group - 1) / group;
    const int width = expanded ? std::min(4, top * group) * 2 + group * 2 : std::min(kv, top * group);
    auto y = ggml_custom_4d(f.ctx, type, width + 3, type == GGML_TYPE_I32 ? groups : groups * group,
                            2, streams, args, 4, nullptr, GGML_N_TASKS_MAX, const_cast<char*>(id));
    y->op_params[GGML_INTERNAL_OP_PARAMS] = kv;
    y->op_params[GGML_INTERNAL_OP_PARAMS + 1] = group;
    return y;
}

void selection(Suite& s) {
    s.check("DSV4_HC_PRE", [](Fixture& f) {
        auto a = f.values(GGML_TYPE_F32, 5, 3, 2);
        auto x = ggml_view_3d(f.ctx, a, 3, 2, 2, a->nb[1], a->nb[2], sizeof(float));
        return ggml_dsv4_hc_pre(f.ctx, x, f.values(GGML_TYPE_F32, 2, 2));
    });
    s.check("DSV4_HC_PRE gated", [](Fixture& f) {
        return ggml_dsv4_hc_pre_gated(f.ctx, f.values(GGML_TYPE_F32, 5, 3, 2),
                                      f.values(GGML_TYPE_F32, 5, 3, 2, 1, 7), 0.25f);
    });
    for (const bool mix : {false, true}) {
        s.check(mix ? "DSV4_HC_POST mixed" : "DSV4_HC_POST residual", [=](Fixture& f) {
            return ggml_dsv4_hc_post(f.ctx, f.values(GGML_TYPE_F32, 5, 2), f.values(GGML_TYPE_F32, 5, 3, 2),
                                    f.values(GGML_TYPE_F32, 3, 2, 1, 1, 2),
                                    mix ? f.values(GGML_TYPE_F32, 3, 3, 2, 1, 5) : nullptr);
        });
    }
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0}) {
        s.check(std::string("LIGHTNING_INDEXER ") + ggml_type_name(type), [=](Fixture& f) {
            auto q = f.values(GGML_TYPE_F32, 32, 3, 2, 2);
            auto k = f.values(type, 32, 1, 5, 2, 1);
            return ggml_lightning_indexer(f.ctx, q, k, f.values(GGML_TYPE_F32, 3, 2, 1, 2, 7),
                                          f.values(GGML_TYPE_F16, 5, 2));
        });
    }
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I32}) {
        for (const bool expanded : {false, true}) {
            const std::string label = std::string(ggml_type_name(type)) + (expanded ? " scores/blocks/extra" : " direct");
            if (type != GGML_TYPE_I32) {
                s.check("TOP_K_MASK " + label, [=](Fixture& f) { return top_selection(f, type, 0, expanded); });
            }
            for (int group : {1, 2, 32}) {
                s.check("ggml_internal_top_k_rows group=" + std::to_string(group) + " " + label,
                        [=](Fixture& f) { return top_selection(f, type, group, expanded); });
            }
        }
    }
    s.reject("unknown custom", [](Fixture& f) { return top_selection(f, GGML_TYPE_I32, 1, true, "other"); });
    s.reject("invalid group", [](Fixture& f) { return top_selection(f, GGML_TYPE_I32, 33, true); });
    s.reject("undersized selection", [](Fixture& f) {
        auto y = top_selection(f, GGML_TYPE_F32, 1, true);
        y->ne[0] = 1;
        return y;
    });
    s.reject("unsupported bicubic", [](Fixture& f) {
        return ggml_interpolate(f.ctx, f.values(GGML_TYPE_F32, 4, 6), 2, 3, 1, 1,
                                uint32_t(GGML_SCALE_MODE_BICUBIC));
    });
}

// Make activations exactly representable in the CPU dot kernels' Q8
// intermediates. Vary every block and row to expose stride/broadcast bugs.
Tensor activation(Fixture& f, int width, int rows, int batch = 1) {
    std::vector<float> v(width * rows * batch);
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = (i % 32 == 0 ? 127 : (int(i) * 13 % 117 - 58)) / 128.0f;
    }
    return f.data(ggml_new_tensor_3d(f.ctx, GGML_TYPE_F32, width, rows, batch), v);
}

void matrices(Suite& s) {
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_I32}) {
        s.check(std::string("GET_ROWS slice ") + ggml_type_name(type), [=](Fixture& f) {
            auto table = f.slice(type);
            auto idx = f.data(ggml_new_tensor_3d(f.ctx, GGML_TYPE_I32, 2, 2, 2),
                              std::vector<int32_t>{1, 0, 1, 1, 1, 0, 0, 1});
            return ggml_get_rows(f.ctx, table, idx);
        });
        if (type == GGML_TYPE_I32) continue;
        s.check(std::string("SET_ROWS i64 broadcast ") + ggml_type_name(type), [=](Fixture& f) {
            auto idx = f.data(ggml_new_tensor_1d(f.ctx, GGML_TYPE_I64, 2), std::vector<int64_t>{1, 0});
            return ggml_set_rows(f.ctx, f.slice(type), f.values(GGML_TYPE_F32, 3, 2, 2, 2, 5), idx);
        });
        s.check(std::string("MUL_MAT ") + ggml_type_name(type), [=](Fixture& f) {
            auto w = f.values(type, 32, 16, type == GGML_TYPE_F32 ? 1 : 2);
            return ggml_mul_mat(f.ctx, w, f.values(GGML_TYPE_F32, 32, 3, 4, 2, 3));
        });
    }
    s.check("SET_ROWS i32", [](Fixture& f) {
        return ggml_set_rows(f.ctx, f.values(GGML_TYPE_F32, 5, 4), f.values(GGML_TYPE_F32, 5, 2, 1, 1, 3),
                             f.i32({3, 1}));
    });
    s.reject("SET_ROWS invalid index", [](Fixture& f) {
        return ggml_set_rows(f.ctx, f.values(GGML_TYPE_F32, 5, 4), f.values(GGML_TYPE_F32, 5, 2), f.i32({3, 4}));
    }, Expect::InvalidInput);
    s.reject("GET_ROWS invalid index", [](Fixture& f) {
        return ggml_get_rows(f.ctx, f.values(GGML_TYPE_F32, 5, 4), f.i32({2, -1}));
    }, Expect::InvalidInput);
    s.check("MUL_MAT BF16 output", [](Fixture& f) {
        ggml_set_compute_type(f.ctx, GGML_TYPE_BF16);
        return ggml_mul_mat(f.ctx, f.values(GGML_TYPE_F32, 32, 3), f.values(GGML_TYPE_F32, 32, 2));
    });
    for (bool skip_all : {false, true}) {
        s.check(skip_all ? "MUL_MAT_ID skip all" : "MUL_MAT_ID skipped and repeated experts", [=](Fixture& f) {
            auto storage = f.i32({99, -1, skip_all ? -1 : 0, 99, 99, skip_all ? -1 : 1, skip_all ? -1 : 1, 99}, 2);
            auto ids = ggml_view_2d(f.ctx, storage, 2, 2, storage->nb[1], sizeof(int32_t));
            return ggml_mul_mat_id(f.ctx, f.values(GGML_TYPE_Q8_0, 256, 8, 2), activation(f, 256, 1, 2), ids);
        });
    }
    for (int id : {-2, 2}) {
        s.reject("MUL_MAT_ID invalid expert " + std::to_string(id), [=](Fixture& f) {
            return ggml_mul_mat_id(f.ctx, f.values(GGML_TYPE_Q8_0, 256, 8, 2), activation(f, 256, 1), f.i32({id}));
        }, Expect::InvalidInput);
    }
    s.check("MUL_MAT_ID ext per-expert scale", [](Fixture& f) {
        auto ids = f.i32({2, 3, 0, 1, 0, 2, 1, 3}, 2);
        return ggml_mul_mat_id_ext(f.ctx, f.values(GGML_TYPE_Q4_0, 256, 8, 4), activation(f, 256, 2, 2), ids,
                                   f.values(GGML_TYPE_F32, 4), nullptr);
    });
    s.check("MUL_MAT_ID ext scalar scale", [](Fixture& f) {
        auto ids = f.i32({2, 3, 0, 1, 0, 2, 1, 3}, 2);
        return ggml_mul_mat_id_ext(f.ctx, f.values(GGML_TYPE_Q4_0, 256, 8, 4), activation(f, 256, 2, 2), ids,
                                   f.values(GGML_TYPE_F32, 1), nullptr);
    });
    s.check("MUL_MAT tiny F16", [](Fixture& f) {
        return ggml_mul_mat(f.ctx, f.values(GGML_TYPE_F16, 4, 1, 3), f.values(GGML_TYPE_F32, 4, 5, 3));
    });
    s.check("MUL_MAT unaligned F16", [](Fixture& f) {
        return ggml_mul_mat(f.ctx, f.values(GGML_TYPE_F16, 16, 7), f.values(GGML_TYPE_F32, 16, 5));
    });
    s.check("MUL_MAT scalar BF16", [](Fixture& f) {
        return ggml_mul_mat(f.ctx, f.values(GGML_TYPE_BF16, 16, 1), f.values(GGML_TYPE_F32, 16, 5));
    });
    s.check("MUL_MAT cont transpose", [](Fixture& f) {
        auto w = ggml_cont(f.ctx, ggml_transpose(f.ctx, f.values(GGML_TYPE_F32, 19, 7)));
        return ggml_mul_mat(f.ctx, w, f.values(GGML_TYPE_F32, 7, 3));
    });
    s.check("MUL_MAT 3D F32 activation probe", [](Fixture& f) {
        auto q = ggml_reshape_3d(f.ctx, ggml_cont(f.ctx, ggml_permute(f.ctx, f.values(GGML_TYPE_F32, 16, 4, 12), 0, 2, 1, 3)), 16, 12, 4);
        auto k = ggml_reshape_3d(f.ctx, ggml_cont(f.ctx, ggml_permute(f.ctx, f.values(GGML_TYPE_F32, 16, 4, 12, 1, 5), 0, 2, 1, 3)), 16, 12, 4);
        auto kq = ggml_soft_max_inplace(f.ctx, ggml_scale_inplace(f.ctx, ggml_mul_mat(f.ctx, k, q), 0.25f));
        auto v = ggml_reshape_3d(f.ctx, ggml_cont(f.ctx, ggml_permute(f.ctx, f.values(GGML_TYPE_F32, 16, 4, 12, 1, 9), 1, 2, 0, 3)), 12, 16, 4);
        return ggml_mul_mat(f.ctx, v, kq);
    });
    s.check("MUL_MAT im2col", [](Fixture& f) {
        auto w = f.values(GGML_TYPE_F16, 3, 2, 4);
        auto col = ggml_im2col(f.ctx, w, f.values(GGML_TYPE_F32, 8, 2, 1), 1, 0, 1, 0, 1, 0, false, GGML_TYPE_F16);
        return ggml_mul_mat(f.ctx, ggml_reshape_2d(f.ctx, col, 6, 8), ggml_reshape_2d(f.ctx, w, 6, 4));
    });
    s.check("MUL_MAT im2col_3d", [](Fixture& f) {
        auto w = f.values(GGML_TYPE_F16, 3, 2, 2, 2 * 3, 3);
        auto x = f.values(GGML_TYPE_F32, 5, 4, 3, 2 * 2, 1);
        return ggml_conv_3d(f.ctx, w, x, 2, 1, 1, 1, 1, 0, 1, 1, 1, 1);
    });

    for (auto type : {GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                      GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL,
                      GGML_TYPE_IQ4_XS}) {
        const std::string t = ggml_type_name(type);
        s.check("GET_ROWS " + t, [=](Fixture& f) {
            return ggml_get_rows(f.ctx, f.values(type, 256, 8), f.i32({7, 1, 4, 1}));
        });
        s.check("MUL_MAT " + t, [=](Fixture& f) {
            return ggml_mul_mat(f.ctx, f.values(type, 256, 8), activation(f, 256, 3));
        });
        if (type == GGML_TYPE_Q5_0) continue; // Raw dense weights only.
        s.check("MUL_MAT_ID " + t, [=](Fixture& f) {
            auto ids = f.i32({2, 3, 0, 1, 0, 2, 1, 3}, 2);
            return ggml_mul_mat_id(f.ctx, f.values(type, 256, 8, 4), activation(f, 256, 2, 2), ids);
        });
    }
}

Tensor gdn(Fixture& f, ggml_type type, int gates, bool replay, bool keep, int count = 2, int d = 128) {
    constexpr int h = 2, t = 3, b = 2, pending = 2;
    auto q = f.values(type, d, 1, t, b, 2, 0.125f);
    auto k = f.values(type, d, 1, t, b, 1, 0.125f);
    auto v = f.values(type, d, h, t, b, 5, 0.125f);
    auto g = f.values(GGML_TYPE_F32, gates, h, t, b, 7, 0.125f);
    auto beta = f.values(GGML_TYPE_F32, 1, h, t, b, 8, 0.125f);
    auto state = f.values(GGML_TYPE_F32, d, d, h, b, 3, 0.125f);
    auto pk = replay ? f.values(GGML_TYPE_F32, d, 1, pending, b, 1, 0.125f) : nullptr;
    auto pv = replay ? f.values(GGML_TYPE_F32, d, h, pending, b, 2, 0.125f) : nullptr;
    auto pgb = replay ? f.values(GGML_TYPE_F32, gates, h, 2 * pending, b, 4, 0.125f) : nullptr;
    return ggml_gated_delta_net_ext(f.ctx, q, k, v, g, beta, state, pk, pv, pgb,
                                    replay ? f.i32({0, count}) : nullptr, keep);
}

void attention(Suite& s) {
    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX}) {
        s.check("ROPE offset + factors " + std::to_string(mode), [=](Fixture& f) {
            auto x = f.values(GGML_TYPE_F32, 16, 2, 3, 2);
            auto y = ggml_rope_ext(f.ctx, x, f.i32({0, 4, 23}), f.f32({1, 2, 3, 4}), 8, mode, 128,
                                   10000, 0.5f, 0.25f, 1.0f, 32.0f, 1.0f);
            return ggml_rope_set_offset(y, 4);
        });
    }
    for (int mode : {GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION}) {
        s.check("ROPE multi " + std::to_string(mode), [=](Fixture& f) {
            auto x = f.values(GGML_TYPE_F32, 16, 3, 3);
            auto pos = f.i32({0, 1, 2, 3, 5, 8, 7, 11, 13, 17, 19, 23});
            int sections[4] = {4, 2, 2, 0};
            const bool vision = mode == GGML_ROPE_TYPE_VISION;
            if (vision) {
                sections[1] = 4;
                sections[2] = 0;
            }
            return ggml_rope_multi(f.ctx, x, pos, nullptr, vision ? 8 : 16, sections, mode,
                                   128, 10000.0f, 1.0f, 0, 1.0f, 32.0f, 1.0f);
        });
    }
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_BF16}) {
        const std::string label = std::string("FLASH_ATTN_EXT ") + ggml_type_name(type);
        for (int n : {2, 5}) {
            s.check_segment(label + " GQA n=" + std::to_string(n), GGML_OP_FLASH_ATTN_EXT, [=](Fixture& f) {
                auto q = f.values(GGML_TYPE_F32, 32, n, 4, 2);
                auto k = f.values(type, 32, 7, 2, 2, 7);
                auto v = f.values(type, 32, 7, 2, 2, 8);
                return ggml_flash_attn_ext(f.ctx, q, k, v, nullptr, 0.125f, 0.0f, 0.0f);
            });
        }
        s.check(label + " zero scale + mask", [=](Fixture& f) {
            auto q = f.values(GGML_TYPE_F32, 32, 2, 4, 2);
            auto k = f.values(type, 32, 8, 2, 2, 1);
            auto v = f.values(type, 16, 8, 2, 2, 2);
            return ggml_flash_attn_ext(f.ctx, q, k, v, f.values(GGML_TYPE_F16, 8, 2), 0.0f, 0.0f, 0.0f);
        });
        s.check(label + " indexed rows", [=](Fixture& f) {
            auto q = f.values(GGML_TYPE_F32, 32, 2, 4, 2);
            auto k = f.values(type, 32, 8, 2, 1, 4);
            auto v = f.values(type, 16, 8, 2, 1, 5);
            auto rows = f.i32({1, 4, 5, -1, 7, 2, 0, -1}, 2);
            std::vector<ggml_fp16_t> mask(16);
            for (int i = 3; i < 16; i += 4) mask[i] = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
            auto m = f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F16, 4, 2, 1, 2), mask);
            return ggml_flash_attn_ext_rows(f.ctx, q, k, v, m, rows, 0.25f, 0.0f, 0.0f);
        });
        s.check(label + " sinks + indexed bias", [=](Fixture& f) {
            auto q = f.values(GGML_TYPE_F32, 32, 2, 4, 2);
            auto k = f.values(type, 32, 6, 2, 2, 3);
            auto v = f.values(type, 32, 6, 2, 2, 6);
            std::vector<ggml_fp16_t> mask(6 * 2 * 2, ggml_fp32_to_fp16(0.0f));
            mask[5] = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
            auto m = f.data(ggml_new_tensor_4d(f.ctx, GGML_TYPE_F16, 6, 2, 1, 2), mask);
            auto sinks = f.f32({-0.5f, 0.0f, 0.25f, 1.5f});
            auto bias = f.values(GGML_TYPE_F32, 5, 4, 4, 1, 9);
            auto bidxs = f.i32({0, 1, 2, 3, 4, 4, 4, 3, 2, 1, 0, 2,
                                1, 0, 4, 2, 3, 1, 2, 4, 1, 0, 3, 2}, 4);
            auto out = ggml_flash_attn_ext(f.ctx, q, k, v, m, 0.1767767f, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_sinks(out, sinks);
            ggml_flash_attn_ext_set_bias(out, bias, bidxs);
            return out;
        });
    }
    s.check("MUL_MAT BF16 unaligned 2D [32,24]", [](Fixture& f) {
        auto w = f.values(GGML_TYPE_BF16, 32, 24, 1, 1, 2);
        auto x = f.values(GGML_TYPE_F32, 32, 3, 1, 1, 5);
        return ggml_mul_mat(f.ctx, w, x);
    });
    for (int m : {1, 16, 64}) {
        const std::string ms = std::to_string(m);
        s.check("MUL_MAT BF16 unaligned 2D [17,29] M=" + ms, [=](Fixture& f) {
            auto w = f.values(GGML_TYPE_BF16, 17, 29, 1, 1, 3, 0.25f);
            auto x = f.values(GGML_TYPE_F32, 17, m, 1, 1, 7, 0.25f);
            return ggml_mul_mat(f.ctx, w, x);
        });
        s.check("MUL_MAT BF16 unaligned 2D [30,50] M=" + ms, [=](Fixture& f) {
            auto w = f.values(GGML_TYPE_BF16, 30, 50, 1, 1, 5, 0.25f);
            auto x = f.values(GGML_TYPE_F32, 30, m, 1, 1, 11, 0.25f);
            return ggml_mul_mat(f.ctx, w, x);
        });
        s.check("MUL_MAT BF16 unaligned 2D [50,64] M=" + ms, [=](Fixture& f) {
            auto w = f.values(GGML_TYPE_BF16, 50, 64, 1, 1, 13, 0.25f);
            auto x = f.values(GGML_TYPE_F32, 50, m, 1, 1, 17, 0.25f);
            return ggml_mul_mat(f.ctx, w, x);
        });
    }
    s.check("MUL_MAT BF16 unaligned 2D [3420,1280] M=1", [](Fixture& f) {
        auto w = f.values(GGML_TYPE_BF16, 3420, 1280, 1, 1, 19, 0.0625f);
        auto x = f.values(GGML_TYPE_F32, 3420, 1, 1, 1, 23, 0.0625f);
        return ggml_mul_mat(f.ctx, w, x);
    }, 1e-2f);
    s.test("MUL_MAT BF16 unaligned_2d negative guards", [&] {
        Fixture f;
        ASSERT_TRUE(!ggml_backend_dev_supports_op(
            s.dev, ggml_mul_mat(f.ctx, f.values(GGML_TYPE_BF16, 15, 32), f.values(GGML_TYPE_F32, 15, 4))));
        auto non_leaf = ggml_add(f.ctx, f.values(GGML_TYPE_BF16, 30, 32, 1, 1, 1),
                                 f.values(GGML_TYPE_BF16, 30, 32, 1, 1, 2));
        ASSERT_TRUE(!ggml_backend_dev_supports_op(
            s.dev, ggml_mul_mat(f.ctx, non_leaf, f.values(GGML_TYPE_F32, 30, 4))));
        ASSERT_TRUE(!ggml_backend_dev_supports_op(
            s.dev, ggml_mul_mat(f.ctx, f.values(GGML_TYPE_BF16, 30, 32, 2), f.values(GGML_TYPE_F32, 30, 4, 2))));
        auto base = f.values(GGML_TYPE_BF16, 32, 32);
        auto non_contig = ggml_view_2d(f.ctx, base, 30, 32, base->nb[1], 0);
        ASSERT_TRUE(!ggml_is_contiguous(non_contig));
        ASSERT_TRUE(!ggml_backend_dev_supports_op(
            s.dev, ggml_mul_mat(f.ctx, non_contig, f.values(GGML_TYPE_F32, 30, 4))));
    });
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int gates : {1, 128}) {
            const std::string name = std::string("GATED_DELTA_NET D=128 ") + ggml_type_name(type) + " g=" + std::to_string(gates);
            s.check(name, [=](Fixture& f) { return gdn(f, type, gates, false, false); });
            s.check(name + " replay", [=](Fixture& f) { return gdn(f, type, gates, true, false); });
            s.check(name + " keep", [=](Fixture& f) { return gdn(f, type, gates, true, true); });
        }
        for (int gates : {1, 256}) {
            const std::string name = std::string("GATED_DELTA_NET D=256 ") + ggml_type_name(type) + " g=" + std::to_string(gates);
            s.reject(name, [=](Fixture& f) { return gdn(f, type, gates, false, false, 2, 256); });
            s.reject(name + " replay", [=](Fixture& f) { return gdn(f, type, gates, true, false, 2, 256); });
            s.reject(name + " keep", [=](Fixture& f) { return gdn(f, type, gates, true, true, 2, 256); });
        }
    }
    s.reject("GDN replay past capacity", [](Fixture& f) {
        return gdn(f, GGML_TYPE_F32, 1, true, false, 3);
    }, Expect::InvalidInput);

    // P0-2 fast fallback kernels: large multi-threaded / NEON / boundary-dim / in-place parity
    s.check("SCALE + bias large & inplace", [](Fixture& f) {
        auto x = f.values(GGML_TYPE_F32, 37, 1024, 1, 1, 3);
        return ggml_scale_bias(f.ctx, ggml_scale_inplace(f.ctx, x, 0.0625f), -2.5f, 0.375f);
    });
    s.check("ADD/MUL broadcast large", [](Fixture& f) {
        auto a = f.values(GGML_TYPE_F32, 64, 32, 24, 2, 2);
        auto b_chan = f.values(GGML_TYPE_F32, 1, 1, 24, 1, 5);
        auto b_row = f.values(GGML_TYPE_F32, 64, 1, 24, 1, 7);
        return ggml_mul(f.ctx, ggml_add(f.ctx, a, b_chan), b_row);
    });
    s.check("REPEAT 4D large & F32->F16 permuted CPY", [](Fixture& f) {
        auto s0 = f.values(GGML_TYPE_F32, 1, 64, 32, 16, 4);
        auto r = ggml_repeat(f.ctx, s0, ggml_new_tensor_4d(f.ctx, GGML_TYPE_F32, 2, 64, 32, 16));
        auto p = ggml_permute(f.ctx, r, 0, 2, 1, 3);
        return ggml_cpy(f.ctx, p, ggml_new_tensor_4d(f.ctx, GGML_TYPE_F16, 2, 32, 64, 16));
    });
    s.check("RMS_NORM & NORM non-multiple-of-4 large", [](Fixture& f) {
        auto x = f.values(GGML_TYPE_F32, 37, 600, 1, 1, 11);
        return ggml_norm(f.ctx, ggml_rms_norm(f.ctx, x, 1e-6f), 1e-5f);
    });
    s.check("GLU SWIGLU & GEGLU extreme bounds", [](Fixture& f) {
        std::vector<float> vals(64 * 512);
        for (size_t i = 0; i < vals.size(); ++i) {
            const int m = static_cast<int>(i % 13);
            if (m == 0) vals[i] = -100.0f;
            else if (m == 1) vals[i] = -10.5f;
            else if (m == 2) vals[i] = 10.5f;
            else if (m == 3) vals[i] = 100.0f;
            else vals[i] = static_cast<float>(m - 6) * 0.75f;
        }
        auto g = f.data(ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, 64, 512), vals);
        auto u = f.values(GGML_TYPE_F32, 64, 512, 1, 1, 6);
        auto sw = ggml_swiglu_split(f.ctx, g, u);
        auto ge = ggml_geglu_split(f.ctx, g, u);
        return ggml_add(f.ctx, sw, ge);
    });
    s.check("SOFT_MAX large multi-row", [](Fixture& f) {
        return ggml_soft_max_ext(f.ctx, f.values(GGML_TYPE_F32, 128, 256, 2), nullptr, 0.125f, 0.0f);
    });
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || !ggml_backend_load(argv[1])) return 1;
    auto dev = ggml_backend_dev_by_name("CV84X6");
    if (!dev) return 1;
    Suite s(dev);
    copies(s);
    elementwise(s);
    convolution(s);
    selection(s);
    matrices(s);
    attention(s);
    ggml_quantize_free();
    for (int i = 2; i < argc; ++i) {
        if (!s.covered.count(argv[i])) {
            std::fprintf(stderr, "[FAIL] no numerical case for %s\n", argv[i]);
            ++s.failed;
        }
    }
    std::printf("Parity: %d passed, %d failed, %zu op and sub-op codes\n", s.passed, s.failed, s.covered.size());
    return s.failed == 0 ? 0 : 1;
}
