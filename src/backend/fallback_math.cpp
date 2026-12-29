#include "fallback_ops.hpp"
#include "fallback_view.hpp"
#include "capabilities.hpp"
#include "common.hpp"
#include "cv84x6/types.hpp"
#include "tensor.hpp"
#include "workers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace cv84x6::backend {

namespace {

// Exact 65536-entry F16 LUT for GGML CPU GELU/GEGLU (0 ULP vs scalar fallback_gelu).
const std::array<float, 65536>& gelu_f16_lut() {
    static const std::array<float, 65536> table = [] {
        std::array<float, 65536> t{};
        for (uint32_t h = 0; h < 65536u; ++h) {
            const float v = f16_to_f32(static_cast<uint16_t>(h));
            if (v <= -10.0f) {
                t[h] = 0.0f;
            } else if (v >= 10.0f) {
                t[h] = v;
            } else {
                const float arg = 0.7978845608028654f * v * (1.0f + 0.044715f * v * v);
                t[h] = f16_to_f32(f32_to_f16(0.5f * v * (1.0f + std::tanh(arg))));
            }
        }
        return t;
    }();
    return table;
}

inline float fallback_gelu(float x) {
    if (x <= -10.0f) return 0.0f;
    if (x >= 10.0f) return x;
    return gelu_f16_lut()[f32_to_f16(x)];
}

#if defined(__aarch64__)
// Accurate range-reduced degree-5 minimax exp(x) on AArch64 NEON (< 3e-7 rel error).
inline float32x4_t exp_f32_neon(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-87.33654475f);
    const float32x4_t hi = vdupq_n_f32(88.37626266f);
    const uint32x4_t under = vcltq_f32(x, lo);
    const float32x4_t xc = vminq_f32(vmaxq_f32(x, lo), hi);
    const float32x4_t k = vrndaq_f32(vmulq_n_f32(xc, 1.4426950408889634f));
    float32x4_t r = vfmsq_n_f32(xc, k, 0.693359375f);
    r = vfmsq_n_f32(r, k, -2.12194440e-4f);
    float32x4_t p = vdupq_n_f32(0.0013888889f);
    p = vfmaq_f32(vdupq_n_f32(0.008333334f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.041666668f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.16666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t ki = vaddq_s32(vcvtnq_s32_f32(k), vdupq_n_s32(127));
    const float32x4_t pow2k = vreinterpretq_f32_s32(vshlq_n_s32(ki, 23));
    return vbslq_f32(under, vdupq_n_f32(0.0f), vmulq_f32(p, pow2k));
}

inline float32x4_t silu_f32_neon(float32x4_t v) {
    const float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), exp_f32_neon(vnegq_f32(v)));
    return vdivq_f32(v, denom);
}
#endif

// Bind contiguous F32 input directly when possible; otherwise materialize once.
struct F32ReadBinding {
    DirectTensorView view;
    std::vector<float> owned;
    const float* ptr = nullptr;

    void bind(const ggml_tensor* t, bool allow_direct = true) {
        if (allow_direct && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
            DirectTensorView::try_bind(t, /*for_write=*/false, view)) {
            view.prepare_read();
            ptr = reinterpret_cast<const float*>(view.ptr);
        } else {
            owned = fetch_tensor_as_f32_flat(t);
            ptr = owned.data();
        }
    }
};

// Bind contiguous F32 output directly when safe against aliasing.
struct F32WriteBinding {
    const ggml_tensor* tensor = nullptr;
    DirectTensorView view;
    std::vector<float> owned;
    float* ptr = nullptr;
    bool direct = false;

    void bind(const ggml_tensor* dst, size_t n, bool allow_direct) {
        tensor = dst;
        if (allow_direct && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
            DirectTensorView::try_bind(dst, /*for_write=*/true, view)) {
            view.prepare_write();
            ptr = reinterpret_cast<float*>(view.ptr);
            direct = true;
        } else {
            owned.resize(n);
            ptr = owned.data();
            direct = false;
        }
    }

    void commit() const {
        if (direct) {
            view.commit_write();
        } else {
            store_f32_to_tensor(tensor, owned);
        }
    }
};

bool direct_write_safe_1(const ggml_tensor* src, const ggml_tensor* dst,
                         const DirectTensorView& sv, const DirectTensorView& dv) {
    if (!sv.valid() || !DirectTensorView::overlaps(sv, dv)) return true;
    return DirectTensorView::identical_layout(src, dst);
}

template <int OpKind> // 0=ADD, 1=SUB, 2=MUL, 3=DIV
inline void apply_binary_vec_vec(const float* a, const float* b, float* dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 16u <= n; i += 16u) {
        float32x4_t a0 = vld1q_f32(a + i), b0 = vld1q_f32(b + i);
        float32x4_t a1 = vld1q_f32(a + i + 4u), b1 = vld1q_f32(b + i + 4u);
        float32x4_t a2 = vld1q_f32(a + i + 8u), b2 = vld1q_f32(b + i + 8u);
        float32x4_t a3 = vld1q_f32(a + i + 12u), b3 = vld1q_f32(b + i + 12u);
        if constexpr (OpKind == 0) {
            vst1q_f32(dst + i, vaddq_f32(a0, b0));
            vst1q_f32(dst + i + 4u, vaddq_f32(a1, b1));
            vst1q_f32(dst + i + 8u, vaddq_f32(a2, b2));
            vst1q_f32(dst + i + 12u, vaddq_f32(a3, b3));
        } else if constexpr (OpKind == 1) {
            vst1q_f32(dst + i, vsubq_f32(a0, b0));
            vst1q_f32(dst + i + 4u, vsubq_f32(a1, b1));
            vst1q_f32(dst + i + 8u, vsubq_f32(a2, b2));
            vst1q_f32(dst + i + 12u, vsubq_f32(a3, b3));
        } else if constexpr (OpKind == 2) {
            vst1q_f32(dst + i, vmulq_f32(a0, b0));
            vst1q_f32(dst + i + 4u, vmulq_f32(a1, b1));
            vst1q_f32(dst + i + 8u, vmulq_f32(a2, b2));
            vst1q_f32(dst + i + 12u, vmulq_f32(a3, b3));
        } else {
            vst1q_f32(dst + i, vdivq_f32(a0, b0));
            vst1q_f32(dst + i + 4u, vdivq_f32(a1, b1));
            vst1q_f32(dst + i + 8u, vdivq_f32(a2, b2));
            vst1q_f32(dst + i + 12u, vdivq_f32(a3, b3));
        }
    }
    for (; i + 4u <= n; i += 4u) {
        float32x4_t av = vld1q_f32(a + i), bv = vld1q_f32(b + i);
        if constexpr (OpKind == 0) vst1q_f32(dst + i, vaddq_f32(av, bv));
        else if constexpr (OpKind == 1) vst1q_f32(dst + i, vsubq_f32(av, bv));
        else if constexpr (OpKind == 2) vst1q_f32(dst + i, vmulq_f32(av, bv));
        else vst1q_f32(dst + i, vdivq_f32(av, bv));
    }
#endif
    for (; i < n; ++i) {
        if constexpr (OpKind == 0) dst[i] = a[i] + b[i];
        else if constexpr (OpKind == 1) dst[i] = a[i] - b[i];
        else if constexpr (OpKind == 2) dst[i] = a[i] * b[i];
        else dst[i] = a[i] / b[i];
    }
}

template <int OpKind>
inline void apply_binary_vec_scalar(const float* a, float bs, float* dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    const float32x4_t bv = vdupq_n_f32(bs);
    for (; i + 16u <= n; i += 16u) {
        float32x4_t a0 = vld1q_f32(a + i);
        float32x4_t a1 = vld1q_f32(a + i + 4u);
        float32x4_t a2 = vld1q_f32(a + i + 8u);
        float32x4_t a3 = vld1q_f32(a + i + 12u);
        if constexpr (OpKind == 0) {
            vst1q_f32(dst + i, vaddq_f32(a0, bv));
            vst1q_f32(dst + i + 4u, vaddq_f32(a1, bv));
            vst1q_f32(dst + i + 8u, vaddq_f32(a2, bv));
            vst1q_f32(dst + i + 12u, vaddq_f32(a3, bv));
        } else if constexpr (OpKind == 1) {
            vst1q_f32(dst + i, vsubq_f32(a0, bv));
            vst1q_f32(dst + i + 4u, vsubq_f32(a1, bv));
            vst1q_f32(dst + i + 8u, vsubq_f32(a2, bv));
            vst1q_f32(dst + i + 12u, vsubq_f32(a3, bv));
        } else if constexpr (OpKind == 2) {
            vst1q_f32(dst + i, vmulq_f32(a0, bv));
            vst1q_f32(dst + i + 4u, vmulq_f32(a1, bv));
            vst1q_f32(dst + i + 8u, vmulq_f32(a2, bv));
            vst1q_f32(dst + i + 12u, vmulq_f32(a3, bv));
        } else {
            vst1q_f32(dst + i, vdivq_f32(a0, bv));
            vst1q_f32(dst + i + 4u, vdivq_f32(a1, bv));
            vst1q_f32(dst + i + 8u, vdivq_f32(a2, bv));
            vst1q_f32(dst + i + 12u, vdivq_f32(a3, bv));
        }
    }
    for (; i + 4u <= n; i += 4u) {
        float32x4_t av = vld1q_f32(a + i);
        if constexpr (OpKind == 0) vst1q_f32(dst + i, vaddq_f32(av, bv));
        else if constexpr (OpKind == 1) vst1q_f32(dst + i, vsubq_f32(av, bv));
        else if constexpr (OpKind == 2) vst1q_f32(dst + i, vmulq_f32(av, bv));
        else vst1q_f32(dst + i, vdivq_f32(av, bv));
    }
#endif
    for (; i < n; ++i) {
        if constexpr (OpKind == 0) dst[i] = a[i] + bs;
        else if constexpr (OpKind == 1) dst[i] = a[i] - bs;
        else if constexpr (OpKind == 2) dst[i] = a[i] * bs;
        else dst[i] = a[i] / bs;
    }
}

template <int OpKind>
ggml_status run_binary_op(const ggml_tensor* node) {
    const ggml_tensor* ta = node->src[0];
    const ggml_tensor* tb = node->src[1];
    const size_t ne0 = static_cast<size_t>(node->ne[0]);
    const size_t ne1 = static_cast<size_t>(node->ne[1]);
    const size_t ne2 = static_cast<size_t>(node->ne[2]);
    const size_t ne3 = static_cast<size_t>(node->ne[3]);
    const size_t b0 = static_cast<size_t>(tb->ne[0]);
    const size_t b1 = static_cast<size_t>(tb->ne[1]);
    const size_t b2 = static_cast<size_t>(tb->ne[2]);
    const size_t b3 = static_cast<size_t>(tb->ne[3]);
    const size_t total = ne0 * ne1 * ne2 * ne3;
    if (total == 0u) return GGML_STATUS_SUCCESS;

    F32ReadBinding a_bind, b_bind;
    a_bind.bind(ta);
    b_bind.bind(tb);

    DirectTensorView probe_dst;
    bool can_direct_dst = node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                          DirectTensorView::try_bind(node, /*for_write=*/true, probe_dst);
    if (can_direct_dst) {
        if (!direct_write_safe_1(ta, node, a_bind.view, probe_dst) ||
            !direct_write_safe_1(tb, node, b_bind.view, probe_dst)) {
            can_direct_dst = false;
        }
    }
    F32WriteBinding out_bind;
    out_bind.bind(node, total, can_direct_dst);

    const float* ap = a_bind.ptr;
    const float* bp = b_bind.ptr;
    float* dp = out_bind.ptr;

    const bool same_shape = (b0 == ne0 && b1 == ne1 && b2 == ne2 && b3 == ne3);
    if (same_shape) {
        auto run_chunk = [&](size_t first, size_t last) {
            apply_binary_vec_vec<OpKind>(ap + first, bp + first, dp + first, last - first);
        };
        if (total >= 32768u) {
            g_thread_pool().parallel_for(total, 8192u, run_chunk, detail::WorkerPool::host_workers());
        } else {
            run_chunk(0u, total);
        }
    } else if (b0 == 1u && b1 == 1u && b2 == 1u && b3 == 1u) {
        const float bs = bp[0];
        auto run_chunk = [&](size_t first, size_t last) {
            apply_binary_vec_scalar<OpKind>(ap + first, bs, dp + first, last - first);
        };
        if (total >= 32768u) {
            g_thread_pool().parallel_for(total, 8192u, run_chunk, detail::WorkerPool::host_workers());
        } else {
            run_chunk(0u, total);
        }
    } else {
        const size_t total_rows = ne3 * ne2 * ne1;
        const size_t b_stride1 = (b1 == 1u) ? 0u : b0;
        const size_t b_stride2 = (b2 == 1u) ? 0u : (b1 * b0);
        const size_t b_stride3 = (b3 == 1u) ? 0u : (b2 * b1 * b0);
        auto run_rows = [&](size_t r_begin, size_t r_end) {
            size_t i1 = r_begin % ne1;
            size_t tmp = r_begin / ne1;
            size_t i2 = tmp % ne2;
            size_t i3 = tmp / ne2;
            size_t bi1 = i1 % b1, bi2 = i2 % b2, bi3 = i3 % b3;
            for (size_t r = r_begin; r < r_end; ++r) {
                const float* ar = ap + r * ne0;
                float* dr = dp + r * ne0;
                const float* br = bp + bi3 * b_stride3 + bi2 * b_stride2 + bi1 * b_stride1;
                if (b0 == ne0) {
                    apply_binary_vec_vec<OpKind>(ar, br, dr, ne0);
                } else if (b0 == 1u) {
                    apply_binary_vec_scalar<OpKind>(ar, br[0], dr, ne0);
                } else {
                    for (size_t off = 0; off < ne0; off += b0) {
                        const size_t chunk = std::min(b0, ne0 - off);
                        apply_binary_vec_vec<OpKind>(ar + off, br, dr + off, chunk);
                    }
                }
                if (++bi1 == b1) bi1 = 0;
                if (++i1 == ne1) {
                    i1 = 0;
                    bi1 = 0;
                    if (++bi2 == b2) bi2 = 0;
                    if (++i2 == ne2) {
                        i2 = 0;
                        bi2 = 0;
                        ++i3;
                        if (++bi3 == b3) bi3 = 0;
                    }
                }
            }
        };
        if (total >= 32768u && total_rows > 1u) {
            const size_t grain = std::max<size_t>(1u, 8192u / std::max<size_t>(1u, ne0));
            g_thread_pool().parallel_for(total_rows, grain, run_rows, detail::WorkerPool::host_workers());
        } else {
            run_rows(0u, total_rows);
        }
    }

    out_bind.commit();
    return GGML_STATUS_SUCCESS;
}

} // namespace

ggml_status binary_fallback(const ggml_tensor* node) {
    if (node->op == GGML_OP_ADD) return run_binary_op<0>(node);
    if (node->op == GGML_OP_SUB) return run_binary_op<1>(node);
    return run_binary_op<2>(node);
}

ggml_status divide_fallback(const ggml_tensor* node) {
    return run_binary_op<3>(node);
}

ggml_status scale_fallback(const ggml_tensor* node) {
    const ggml_tensor* src = node->src[0];
    const size_t total = static_cast<size_t>(ggml_nelements(node));
    if (total == 0u) return GGML_STATUS_SUCCESS;
    const float s = op_param_f32(node, 0);
    const float b = op_param_f32(node, 1);

    F32ReadBinding x_bind;
    x_bind.bind(src);
    DirectTensorView probe_dst;
    bool can_direct_dst = node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                          DirectTensorView::try_bind(node, /*for_write=*/true, probe_dst) &&
                          direct_write_safe_1(src, node, x_bind.view, probe_dst);
    F32WriteBinding out_bind;
    out_bind.bind(node, total, can_direct_dst);

    const float* xp = x_bind.ptr;
    float* yp = out_bind.ptr;
    auto run_chunk = [&](size_t first, size_t last) {
        size_t i = first;
#if defined(__aarch64__)
        const float32x4_t vs = vdupq_n_f32(s);
        if (b == 0.0f) {
            for (; i + 16u <= last; i += 16u) {
                vst1q_f32(yp + i, vmulq_f32(vld1q_f32(xp + i), vs));
                vst1q_f32(yp + i + 4u, vmulq_f32(vld1q_f32(xp + i + 4u), vs));
                vst1q_f32(yp + i + 8u, vmulq_f32(vld1q_f32(xp + i + 8u), vs));
                vst1q_f32(yp + i + 12u, vmulq_f32(vld1q_f32(xp + i + 12u), vs));
            }
            for (; i + 4u <= last; i += 4u) {
                vst1q_f32(yp + i, vmulq_f32(vld1q_f32(xp + i), vs));
            }
        } else {
            const float32x4_t vb = vdupq_n_f32(b);
            for (; i + 16u <= last; i += 16u) {
                vst1q_f32(yp + i, vaddq_f32(vmulq_f32(vld1q_f32(xp + i), vs), vb));
                vst1q_f32(yp + i + 4u, vaddq_f32(vmulq_f32(vld1q_f32(xp + i + 4u), vs), vb));
                vst1q_f32(yp + i + 8u, vaddq_f32(vmulq_f32(vld1q_f32(xp + i + 8u), vs), vb));
                vst1q_f32(yp + i + 12u, vaddq_f32(vmulq_f32(vld1q_f32(xp + i + 12u), vs), vb));
            }
            for (; i + 4u <= last; i += 4u) {
                vst1q_f32(yp + i, vaddq_f32(vmulq_f32(vld1q_f32(xp + i), vs), vb));
            }
        }
#endif
        for (; i < last; ++i) yp[i] = xp[i] * s + b;
    };
    if (total >= 32768u) {
        g_thread_pool().parallel_for(total, 8192u, run_chunk, detail::WorkerPool::host_workers());
    } else {
        run_chunk(0u, total);
    }

    out_bind.commit();
    return GGML_STATUS_SUCCESS;
}

ggml_status norm_fallback(const ggml_tensor* node) {
    const ggml_tensor* src = node->src[0];
    const float eps = op_param_f32(node, 0);
    const size_t D = static_cast<size_t>(node->ne[0]);
    const size_t total = static_cast<size_t>(ggml_nelements(node));
    if (total == 0u || D == 0u) return GGML_STATUS_SUCCESS;
    const size_t rows = total / D;
    const bool is_ln = (node->op == GGML_OP_NORM);

    F32ReadBinding x_bind;
    x_bind.bind(src);
    DirectTensorView probe_dst;
    bool can_direct_dst = node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                          DirectTensorView::try_bind(node, /*for_write=*/true, probe_dst) &&
                          direct_write_safe_1(src, node, x_bind.view, probe_dst);
    F32WriteBinding out_bind;
    out_bind.bind(node, total, can_direct_dst);

    const float* xp = x_bind.ptr;
    float* yp = out_bind.ptr;
    auto run_rows = [&](size_t r_begin, size_t r_end) {
        for (size_t r = r_begin; r < r_end; ++r) {
            const float* xr = xp + r * D;
            float* yr = yp + r * D;
            double mean = 0.0;
            if (is_ln) {
                size_t i = 0;
#if defined(__aarch64__)
                float64x2_t m0 = vdupq_n_f64(0.0);
                float64x2_t m1 = vdupq_n_f64(0.0);
                for (; i + 4u <= D; i += 4u) {
                    float32x4_t v = vld1q_f32(xr + i);
                    m0 = vaddq_f64(m0, vcvt_f64_f32(vget_low_f32(v)));
                    m1 = vaddq_f64(m1, vcvt_high_f64_f32(v));
                }
                mean = vaddvq_f64(vaddq_f64(m0, m1));
#endif
                for (; i < D; ++i) mean += static_cast<double>(xr[i]);
                mean /= static_cast<double>(D);
            }
            double sum2 = 0.0;
            {
                size_t i = 0;
#if defined(__aarch64__)
                float64x2_t s0 = vdupq_n_f64(0.0);
                float64x2_t s1 = vdupq_n_f64(0.0);
                if (is_ln) {
                    const float64x2_t vm = vdupq_n_f64(mean);
                    for (; i + 4u <= D; i += 4u) {
                        float32x4_t v = vld1q_f32(xr + i);
                        float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(v)), vm);
                        float64x2_t d1 = vsubq_f64(vcvt_high_f64_f32(v), vm);
                        s0 = vfmaq_f64(s0, d0, d0);
                        s1 = vfmaq_f64(s1, d1, d1);
                    }
                } else {
                    for (; i + 4u <= D; i += 4u) {
                        float32x4_t v = vld1q_f32(xr + i);
                        float64x2_t d0 = vcvt_f64_f32(vget_low_f32(v));
                        float64x2_t d1 = vcvt_high_f64_f32(v);
                        s0 = vfmaq_f64(s0, d0, d0);
                        s1 = vfmaq_f64(s1, d1, d1);
                    }
                }
                sum2 = vaddvq_f64(vaddq_f64(s0, s1));
#endif
                for (; i < D; ++i) {
                    const double d = static_cast<double>(xr[i]) - mean;
                    sum2 += d * d;
                }
            }
            const double inv_d = 1.0 / std::sqrt(sum2 / static_cast<double>(D) + static_cast<double>(eps));
            const float inv = static_cast<float>(inv_d);
            size_t i = 0;
#if defined(__aarch64__)
            if (is_ln) {
                const float32x4_t vm = vdupq_n_f32(static_cast<float>(mean));
                const float32x4_t vi = vdupq_n_f32(inv);
                for (; i + 8u <= D; i += 8u) {
                    vst1q_f32(yr + i, vmulq_f32(vsubq_f32(vld1q_f32(xr + i), vm), vi));
                    vst1q_f32(yr + i + 4u, vmulq_f32(vsubq_f32(vld1q_f32(xr + i + 4u), vm), vi));
                }
                for (; i + 4u <= D; i += 4u) {
                    vst1q_f32(yr + i, vmulq_f32(vsubq_f32(vld1q_f32(xr + i), vm), vi));
                }
            } else {
                const float32x4_t vi = vdupq_n_f32(inv);
                for (; i + 8u <= D; i += 8u) {
                    vst1q_f32(yr + i, vmulq_f32(vld1q_f32(xr + i), vi));
                    vst1q_f32(yr + i + 4u, vmulq_f32(vld1q_f32(xr + i + 4u), vi));
                }
                for (; i + 4u <= D; i += 4u) {
                    vst1q_f32(yr + i, vmulq_f32(vld1q_f32(xr + i), vi));
                }
            }
#endif
            for (; i < D; ++i) {
                yr[i] = is_ln ? static_cast<float>((static_cast<double>(xr[i]) - mean) * inv_d)
                              : (xr[i] * inv);
            }
        }
    };
    if (total >= 16384u && rows > 1u) {
        const size_t grain = std::max<size_t>(1u, 4096u / std::max<size_t>(1u, D));
        g_thread_pool().parallel_for(rows, grain, run_rows, detail::WorkerPool::host_workers());
    } else {
        run_rows(0u, rows);
    }

    out_bind.commit();
    return GGML_STATUS_SUCCESS;
}

ggml_status l2_norm_fallback(const ggml_tensor* node) {
    auto x = fetch_tensor_as_f32_flat(node->src[0]);
    const float eps = op_param_f32(node, 0);
    const size_t D = static_cast<size_t>(node->ne[0]);
    const size_t rows = x.size() / D;
    std::vector<float> out(x.size());
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x.data() + r * D;
        float* yr = out.data() + r * D;
        double sum2 = 0.0;
        for (size_t i = 0; i < D; ++i) sum2 += static_cast<double>(xr[i]) * xr[i];
        const float inv = 1.0f / std::fmax(std::sqrt(static_cast<float>(sum2)), eps);
        for (size_t i = 0; i < D; ++i) yr[i] = static_cast<float>(xr[i] * inv);
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status unary_fallback(const ggml_tensor* node) {
    const ggml_tensor* src = node->src[0];
    const auto uop = ggml_get_unary_op(node);
    switch (uop) {
        case GGML_UNARY_OP_SILU:
        case GGML_UNARY_OP_SIGMOID:
        case GGML_UNARY_OP_SOFTPLUS:
        case GGML_UNARY_OP_GELU:
        case GGML_UNARY_OP_GELU_ERF:
        case GGML_UNARY_OP_STEP:
        case GGML_UNARY_OP_TANH:
        case GGML_UNARY_OP_RELU:
        case GGML_UNARY_OP_ELU:
        case GGML_UNARY_OP_ABS:
        case GGML_UNARY_OP_SGN:
        case GGML_UNARY_OP_NEG:
        case GGML_UNARY_OP_EXP:
        case GGML_UNARY_OP_FLOOR:
            break;
        default:
            return unsupported_fallback(node);
    }
    const size_t total = static_cast<size_t>(ggml_nelements(node));
    if (total == 0u) return GGML_STATUS_SUCCESS;

    F32ReadBinding x_bind;
    x_bind.bind(src);
    DirectTensorView probe_dst;
    bool can_direct_dst = node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                          DirectTensorView::try_bind(node, /*for_write=*/true, probe_dst) &&
                          direct_write_safe_1(src, node, x_bind.view, probe_dst);
    F32WriteBinding out_bind;
    out_bind.bind(node, total, can_direct_dst);

    const float* xp = x_bind.ptr;
    float* yp = out_bind.ptr;
    auto run_chunk = [&](size_t first, size_t last) {
        size_t i = first;
#if defined(__aarch64__)
        if (uop == GGML_UNARY_OP_SILU) {
            for (; i + 4u <= last; i += 4u) {
                vst1q_f32(yp + i, silu_f32_neon(vld1q_f32(xp + i)));
            }
        }
#endif
        for (; i < last; ++i) {
            const float v = xp[i];
            switch (uop) {
                case GGML_UNARY_OP_SILU:
                    yp[i] = v / (1.0f + std::exp(-v));
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    yp[i] = 1.0f / (1.0f + std::exp(-v));
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    yp[i] = (v > 20.0f) ? v : std::log1p(std::exp(v));
                    break;
                case GGML_UNARY_OP_GELU:
                    yp[i] = fallback_gelu(v);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    yp[i] = 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f));
                    break;
                case GGML_UNARY_OP_STEP:
                    yp[i] = (v > 0.0f) ? 1.0f : 0.0f;
                    break;
                case GGML_UNARY_OP_TANH:
                    yp[i] = std::tanh(v);
                    break;
                case GGML_UNARY_OP_RELU:
                    yp[i] = (v > 0.0f) ? v : 0.0f;
                    break;
                case GGML_UNARY_OP_ELU:
                    yp[i] = (v > 0.0f) ? v : std::expm1(v);
                    break;
                case GGML_UNARY_OP_ABS:
                    yp[i] = std::fabs(v);
                    break;
                case GGML_UNARY_OP_SGN:
                    yp[i] = (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);
                    break;
                case GGML_UNARY_OP_NEG:
                    yp[i] = -v;
                    break;
                case GGML_UNARY_OP_EXP:
                    yp[i] = std::exp(v);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    yp[i] = std::floor(v);
                    break;
                default:
                    break;
            }
        }
    };
    if (total >= 16384u) {
        g_thread_pool().parallel_for(total, 4096u, run_chunk, detail::WorkerPool::host_workers());
    } else {
        run_chunk(0u, total);
    }

    out_bind.commit();
    return GGML_STATUS_SUCCESS;
}

ggml_status glu_fallback(const ggml_tensor* node) {
    const auto gop = ggml_get_glu_op(node);
    const int32_t swapped = op_param_i32(node, 1);
    if (!node->src[0] || (gop != GGML_GLU_OP_GEGLU && gop != GGML_GLU_OP_GEGLU_ERF &&
                          gop != GGML_GLU_OP_SWIGLU && gop != GGML_GLU_OP_SWIGLU_OAI)) {
        return unsupported_fallback(node);
    }
    const float oai_alpha = (gop == GGML_GLU_OP_SWIGLU_OAI) ? op_param_f32(node, 2) : 1.702f;
    const float oai_limit = (gop == GGML_GLU_OP_SWIGLU_OAI) ? op_param_f32(node, 3) : 7.0f;
    const size_t total = static_cast<size_t>(ggml_nelements(node));
    if (total == 0u) return GGML_STATUS_SUCCESS;

    const auto& lut = gelu_f16_lut();
    auto compute_span = [&](const float* g, const float* u, float* dst, size_t n) {
        size_t i = 0;
        if (gop == GGML_GLU_OP_SWIGLU) {
#if defined(__aarch64__)
            for (; i + 8u <= n; i += 8u) {
                float32x4_t a0 = silu_f32_neon(vld1q_f32(g + i));
                float32x4_t a1 = silu_f32_neon(vld1q_f32(g + i + 4u));
                vst1q_f32(dst + i, vmulq_f32(a0, vld1q_f32(u + i)));
                vst1q_f32(dst + i + 4u, vmulq_f32(a1, vld1q_f32(u + i + 4u)));
            }
            for (; i + 4u <= n; i += 4u) {
                vst1q_f32(dst + i, vmulq_f32(silu_f32_neon(vld1q_f32(g + i)), vld1q_f32(u + i)));
            }
#endif
            for (; i < n; ++i) {
                const float v = g[i];
                dst[i] = (v / (1.0f + std::exp(-v))) * u[i];
            }
        } else if (gop == GGML_GLU_OP_SWIGLU_OAI) {
            for (; i < n; ++i) {
                const float x = std::min(g[i], oai_limit);
                const float y = std::clamp(u[i], -oai_limit, oai_limit);
                const float out_glu = x / (1.0f + std::exp(oai_alpha * (-x)));
                dst[i] = out_glu * (y + 1.0f);
            }
        } else if (gop == GGML_GLU_OP_GEGLU) {
#if defined(__aarch64__)
            for (; i + 4u <= n; i += 4u) {
                const float32x4_t gv = vld1q_f32(g + i);
                const uint16x4_t idx = vreinterpret_u16_f16(vcvt_f16_f32(gv));
                uint16_t h[4];
                vst1_u16(h, idx);
                float act[4];
                for (int k = 0; k < 4; ++k) {
                    const float x = g[i + static_cast<size_t>(k)];
                    act[k] = (x <= -10.0f) ? 0.0f : ((x >= 10.0f) ? x : lut[h[k]]);
                }
                vst1q_f32(dst + i, vmulq_f32(vld1q_f32(act), vld1q_f32(u + i)));
            }
#endif
            for (; i < n; ++i) {
                const float x = g[i];
                const float a = (x <= -10.0f) ? 0.0f : ((x >= 10.0f) ? x : lut[f32_to_f16(x)]);
                dst[i] = a * u[i];
            }
        } else {
            for (; i < n; ++i) {
                const float v = g[i];
                dst[i] = (0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f))) * u[i];
            }
        }
    };

    if (node->src[1] != nullptr) {
        const ggml_tensor* tg = swapped ? node->src[1] : node->src[0];
        const ggml_tensor* tu = swapped ? node->src[0] : node->src[1];
        F32ReadBinding g_bind, u_bind;
        g_bind.bind(tg);
        u_bind.bind(tu);
        DirectTensorView probe_dst;
        bool can_direct_dst = node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                              DirectTensorView::try_bind(node, /*for_write=*/true, probe_dst) &&
                              direct_write_safe_1(tg, node, g_bind.view, probe_dst) &&
                              direct_write_safe_1(tu, node, u_bind.view, probe_dst);
        F32WriteBinding out_bind;
        out_bind.bind(node, total, can_direct_dst);
        auto run_chunk = [&](size_t first, size_t last) {
            compute_span(g_bind.ptr + first, u_bind.ptr + first, out_bind.ptr + first, last - first);
        };
        if (total >= 16384u) {
            g_thread_pool().parallel_for(total, 4096u, run_chunk, detail::WorkerPool::host_workers());
        } else {
            run_chunk(0u, total);
        }
        out_bind.commit();
    } else {
        const ggml_tensor* ta = node->src[0];
        F32ReadBinding a_bind;
        a_bind.bind(ta);
        DirectTensorView probe_dst;
        bool can_direct_dst = node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                              DirectTensorView::try_bind(node, /*for_write=*/true, probe_dst) &&
                              (!a_bind.view.valid() || !DirectTensorView::overlaps(a_bind.view, probe_dst));
        const size_t nc = static_cast<size_t>(node->ne[0]);
        const size_t src_nc = static_cast<size_t>(ta->ne[0]);
        const size_t nrows = (nc > 0u) ? (total / nc) : 0u;
        F32WriteBinding out_bind;
        out_bind.bind(node, nrows * nc, can_direct_dst);
        auto run_rows = [&](size_t r_begin, size_t r_end) {
            for (size_t r = r_begin; r < r_end; ++r) {
                const float* row = a_bind.ptr + r * src_nc;
                const float* g = swapped ? (row + nc) : row;
                const float* u = swapped ? row : (row + nc);
                compute_span(g, u, out_bind.ptr + r * nc, nc);
            }
        };
        if (total >= 16384u && nrows > 1u) {
            const size_t grain = std::max<size_t>(1u, 4096u / std::max<size_t>(1u, nc));
            g_thread_pool().parallel_for(nrows, grain, run_rows, detail::WorkerPool::host_workers());
        } else {
            run_rows(0u, nrows);
        }
        out_bind.commit();
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status add_id_fallback(const ggml_tensor* node) {
    if (!node || !node->src[0] || !node->src[1] || !node->src[2] ||
        node->type != GGML_TYPE_F32 || node->src[0]->type != GGML_TYPE_F32 ||
        node->src[1]->type != GGML_TYPE_F32 || node->src[2]->type != GGML_TYPE_I32 ||
        node->src[0]->nb[0] != sizeof(float) || node->src[1]->nb[0] != sizeof(float) ||
        node->nb[0] != sizeof(float) || !ggml_are_same_shape(node, node->src[0]) ||
        node->src[1]->ne[0] != node->ne[0] ||
        node->src[2]->ne[0] != node->ne[1] || node->src[2]->ne[1] != node->ne[2]) {
        return unsupported_fallback(node);
    }
    const size_t ne0 = static_cast<size_t>(node->ne[0]);
    const size_t ne1 = static_cast<size_t>(node->ne[1]);
    const size_t ne2 = static_cast<size_t>(node->ne[2]);
    const size_t ne3 = static_cast<size_t>(node->ne[3]);
    const int64_t ne11 = node->src[1]->ne[1];
    const size_t total = ne0 * ne1 * ne2 * ne3;
    if (total == 0u) return GGML_STATUS_SUCCESS;

    const auto src0 = fetch_tensor_as_f32_flat(node->src[0]);
    const auto src1 = fetch_tensor_as_f32_flat(node->src[1]);
    const auto ids = fetch_tensor_i64_flat(node->src[2]);
    std::vector<float> out(total);
    const size_t nr = ne1 * ne2 * ne3;
    for (size_t ir = 0; ir < nr; ++ir) {
        const size_t i3 = ir / (ne2 * ne1);
        const size_t i2 = (ir - i3 * ne2 * ne1) / ne1;
        const size_t i1 = ir - i3 * ne2 * ne1 - i2 * ne1;
        const int64_t id = ids[i2 * ne1 + i1];
        const float* s0 = src0.data() + ir * ne0;
        float* d = out.data() + ir * ne0;
        if (id == -1) {
            std::memcpy(d, s0, ne0 * sizeof(float));
            continue;
        }
        if (id < 0 || id >= ne11) {
            return GGML_STATUS_FAILED;
        }
        const float* s1 = src1.data() + static_cast<size_t>(id) * ne0;
        for (size_t k = 0; k < ne0; ++k) {
            d[k] = s0[k] + s1[k];
        }
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status softmax_fallback(const ggml_tensor* node) {
    const ggml_tensor* src = node->src[0];
    const ggml_tensor* m_t = node->src[1];
    const float scale = op_param_f32(node, 0);
    const size_t ne0 = static_cast<size_t>(node->ne[0]);
    const size_t ne1 = static_cast<size_t>(node->ne[1]);
    const size_t ne2 = static_cast<size_t>(node->ne[2]);
    const size_t ne3 = static_cast<size_t>(node->ne[3]);
    const size_t total = ne0 * ne1 * ne2 * ne3;
    if (total == 0u || ne0 == 0u) return GGML_STATUS_SUCCESS;
    const size_t total_rows = ne3 * ne2 * ne1;

    F32ReadBinding x_bind;
    x_bind.bind(src);
    std::vector<float> mask;
    if (m_t) mask = fetch_tensor_as_f32_flat(m_t);

    DirectTensorView probe_dst;
    bool can_direct_dst = node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                          DirectTensorView::try_bind(node, /*for_write=*/true, probe_dst) &&
                          direct_write_safe_1(src, node, x_bind.view, probe_dst);
    F32WriteBinding out_bind;
    out_bind.bind(node, total, can_direct_dst);

    const size_t m_ne0 = m_t ? static_cast<size_t>(m_t->ne[0]) : 1u;
    const size_t m_ne1 = m_t ? static_cast<size_t>(m_t->ne[1]) : 1u;
    const size_t m_ne2 = m_t ? static_cast<size_t>(m_t->ne[2]) : 1u;
    const size_t m_ne3 = m_t ? static_cast<size_t>(m_t->ne[3]) : 1u;
    const float* xp = x_bind.ptr;
    float* yp = out_bind.ptr;

    auto run_rows = [&](size_t r_begin, size_t r_end) {
        size_t i1 = r_begin % ne1;
        size_t tmp = r_begin / ne1;
        size_t i2 = tmp % ne2;
        size_t i3 = tmp / ne2;
        for (size_t r = r_begin; r < r_end; ++r) {
            const float* xr = xp + r * ne0;
            float* yr = yp + r * ne0;
            const float* mr = nullptr;
            if (!mask.empty()) {
                const size_t m3 = i3 % m_ne3;
                const size_t m2 = i2 % m_ne2;
                const size_t m1 = i1 % m_ne1;
                mr = mask.data() + ((m3 * m_ne2 + m2) * m_ne1 + m1) * m_ne0;
            }
            float max_v = -std::numeric_limits<float>::infinity();
            if (!mr) {
                size_t c = 0;
#if defined(__aarch64__)
                const float32x4_t vs = vdupq_n_f32(scale);
                float32x4_t vmax = vdupq_n_f32(max_v);
                for (; c + 4u <= ne0; c += 4u) {
                    float32x4_t v = vmulq_f32(vld1q_f32(xr + c), vs);
                    vst1q_f32(yr + c, v);
                    vmax = vmaxq_f32(vmax, v);
                }
                max_v = std::max(max_v, vmaxvq_f32(vmax));
#endif
                for (; c < ne0; ++c) {
                    const float v = xr[c] * scale;
                    yr[c] = v;
                    if (v > max_v) max_v = v;
                }
            } else {
                for (size_t c = 0; c < ne0; ++c) {
                    const float v = xr[c] * scale + mr[c % m_ne0];
                    yr[c] = v;
                    if (v > max_v) max_v = v;
                }
            }

            double sum = 0.0;
            size_t c = 0;
#if defined(__aarch64__)
            if (std::isfinite(max_v)) {
                const float32x4_t vmax = vdupq_n_f32(max_v);
                float64x2_t s0 = vdupq_n_f64(0.0);
                float64x2_t s1 = vdupq_n_f64(0.0);
                for (; c + 4u <= ne0; c += 4u) {
                    const float32x4_t yv = vld1q_f32(yr + c);
                    const uint32x4_t fin = vcltq_f32(vabsq_f32(yv), vdupq_n_f32(std::numeric_limits<float>::infinity()));
                    const float32x4_t ev = vbslq_f32(fin, exp_f32_neon(vsubq_f32(yv, vmax)), vdupq_n_f32(0.0f));
                    vst1q_f32(yr + c, ev);
                    s0 = vaddq_f64(s0, vcvt_f64_f32(vget_low_f32(ev)));
                    s1 = vaddq_f64(s1, vcvt_high_f64_f32(ev));
                }
                sum = vaddvq_f64(vaddq_f64(s0, s1));
            }
#endif
            for (; c < ne0; ++c) {
                const float e = std::isfinite(yr[c]) ? std::exp(yr[c] - max_v) : 0.0f;
                yr[c] = e;
                sum += static_cast<double>(e);
            }
            if (sum > 0.0) {
                const float inv = static_cast<float>(1.0 / sum);
                size_t k = 0;
#if defined(__aarch64__)
                const float32x4_t vi = vdupq_n_f32(inv);
                for (; k + 4u <= ne0; k += 4u) {
                    vst1q_f32(yr + k, vmulq_f32(vld1q_f32(yr + k), vi));
                }
#endif
                for (; k < ne0; ++k) yr[k] *= inv;
            }
            if (++i1 == ne1) {
                i1 = 0;
                if (++i2 == ne2) {
                    i2 = 0;
                    ++i3;
                }
            }
        }
    };
    if (total >= 16384u && total_rows > 1u) {
        const size_t grain = std::max<size_t>(1u, 4096u / std::max<size_t>(1u, ne0));
        g_thread_pool().parallel_for(total_rows, grain, run_rows, detail::WorkerPool::host_workers());
    } else {
        run_rows(0u, total_rows);
    }

    out_bind.commit();
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
