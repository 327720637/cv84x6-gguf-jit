#include "attention_plan.hpp"
#include "bounded_cache.hpp"
#include "parallel.hpp"
#include "bf16_neon.hpp"
#include "embedding_rows.hpp"
#include "lookup_warmup.hpp"
#include "qsa_pool.hpp"
#include "static_program.hpp"
#include "layer_bindings.hpp"
#include "half_pair.hpp"
#include "moe_program.hpp"
#include "expert_gather.hpp"
#include "recurrent_move.hpp"
#include "sampling_prefix.hpp"
#include "cv84x6/ggml_backend.hpp"
#include "cv84x6/ggml_graph_plan.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_audio_encdec.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/jit_mtp.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/jit_qwen4_primitives.hpp"
#include "cv84x6/jit_diffusion_2d.hpp"
#include "cv84x6/types.hpp"
#include "cv84x6/vision.hpp"

#ifdef CV84X6_ENABLE_BMLIB
#include "cv84x6/runtime.hpp"
#endif

#include "ggml-backend-impl.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <future>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <immintrin.h>
#endif
#include "backend/buffer.hpp"
#include "backend/context.hpp"
#include "backend/conversion.hpp"
#include "backend/sampling.hpp"
#include "backend/tensor.hpp"
#include "backend/workers.hpp"
#include "backend/sd.hpp"

namespace cv84x6::backend {

#if defined(__x86_64__) && !defined(CV84X6_ENABLE_BMLIB) && (defined(__GNUC__) || defined(__clang__))
bool host_has_avx2_fma() noexcept {
    static const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return supported;
}

__attribute__((target("avx2,fma")))
float fa_dot_avx2(const float* __restrict__ a, const float* __restrict__ b, size_t n) noexcept {
    __m256 v0 = _mm256_setzero_ps();
    __m256 v1 = _mm256_setzero_ps();
    size_t d = 0;
    for (; d + 16 <= n; d += 16) {
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), v0);
        v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), v1);
    }
    v0 = _mm256_add_ps(v0, v1);
    for (; d + 8 <= n; d += 8) {
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), v0);
    }
    const __m128 hi = _mm256_extractf128_ps(v0, 1);
    const __m128 lo = _mm256_castps256_ps128(v0);
    const __m128 s4 = _mm_add_ps(lo, hi);
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, s4);
    float acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; d < n; ++d) acc += a[d] * b[d];
    return acc;
}

__attribute__((target("avx2,fma")))
void fa_axpy_avx2(float* __restrict__ dst_v, const float* __restrict__ vr, float p, size_t n) noexcept {
    const __m256 vp = _mm256_set1_ps(p);
    size_t d = 0;
    for (; d + 8 <= n; d += 8) {
        _mm256_storeu_ps(dst_v + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(vr + d), _mm256_loadu_ps(dst_v + d)));
    }
    for (; d < n; ++d) dst_v[d] += p * vr[d];
}

__attribute__((target("avx2,fma")))
inline float fa_hsum256_avx2(const __m256 v) noexcept {
    const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    alignas(16) float t[4];
    _mm_store_ps(t, s);
    return (t[0] + t[1]) + (t[2] + t[3]);
}

__attribute__((target("avx2,fma")))
void fa_q4_scores_avx2(const float* __restrict__ q0, const float* __restrict__ q1,
                       const float* __restrict__ q2, const float* __restrict__ q3,
                       const float* __restrict__ kb, size_t D, size_t n_cols, float scale,
                       float* __restrict__ s0, float* __restrict__ s1,
                       float* __restrict__ s2, float* __restrict__ s3,
                       float max_s[4]) noexcept {
    for (size_t ic = 0; ic < n_cols; ++ic) {
        const float* __restrict__ kr = kb + ic * D;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        size_t d = 0;
        for (; d + 8 <= D; d += 8) {
            const __m256 vk = _mm256_loadu_ps(kr + d);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), vk, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), vk, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), vk, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), vk, a3);
        }
        float r0 = fa_hsum256_avx2(a0);
        float r1 = fa_hsum256_avx2(a1);
        float r2 = fa_hsum256_avx2(a2);
        float r3 = fa_hsum256_avx2(a3);
        for (; d < D; ++d) {
            const float kv = kr[d];
            r0 += q0[d] * kv;
            r1 += q1[d] * kv;
            r2 += q2[d] * kv;
            r3 += q3[d] * kv;
        }
        r0 *= scale; r1 *= scale; r2 *= scale; r3 *= scale;
        s0[ic] = r0; if (r0 > max_s[0]) max_s[0] = r0;
        s1[ic] = r1; if (r1 > max_s[1]) max_s[1] = r1;
        s2[ic] = r2; if (r2 > max_s[2]) max_s[2] = r2;
        s3[ic] = r3; if (r3 > max_s[3]) max_s[3] = r3;
    }
}

__attribute__((target("avx2,fma")))
void fa_q4_pv_avx2(const float* __restrict__ s0, const float* __restrict__ s1,
                   const float* __restrict__ s2, const float* __restrict__ s3,
                   const float inv_sum[4], const float* __restrict__ vb,
                   size_t D_v, size_t n_cols,
                   float* __restrict__ d0, float* __restrict__ d1,
                   float* __restrict__ d2, float* __restrict__ d3) noexcept {
    for (size_t ic = 0; ic < n_cols; ++ic) {
        const float p0 = s0[ic] * inv_sum[0];
        const float p1 = s1[ic] * inv_sum[1];
        const float p2 = s2[ic] * inv_sum[2];
        const float p3 = s3[ic] * inv_sum[3];
        if (p0 == 0.0f && p1 == 0.0f && p2 == 0.0f && p3 == 0.0f) continue;
        const float* __restrict__ vr = vb + ic * D_v;
        const __m256 vp0 = _mm256_set1_ps(p0);
        const __m256 vp1 = _mm256_set1_ps(p1);
        const __m256 vp2 = _mm256_set1_ps(p2);
        const __m256 vp3 = _mm256_set1_ps(p3);
        size_t d = 0;
        for (; d + 8 <= D_v; d += 8) {
            const __m256 vv = _mm256_loadu_ps(vr + d);
            _mm256_storeu_ps(d0 + d, _mm256_fmadd_ps(vp0, vv, _mm256_loadu_ps(d0 + d)));
            _mm256_storeu_ps(d1 + d, _mm256_fmadd_ps(vp1, vv, _mm256_loadu_ps(d1 + d)));
            _mm256_storeu_ps(d2 + d, _mm256_fmadd_ps(vp2, vv, _mm256_loadu_ps(d2 + d)));
            _mm256_storeu_ps(d3 + d, _mm256_fmadd_ps(vp3, vv, _mm256_loadu_ps(d3 + d)));
        }
        for (; d < D_v; ++d) {
            const float vv = vr[d];
            d0[d] += p0 * vv;
            d1[d] += p1 * vv;
            d2[d] += p2 * vv;
            d3[d] += p3 * vv;
        }
    }
}
#endif

const char* safe_op_name(ggml_op op) {
    return static_cast<unsigned>(op) < GGML_OP_COUNT ? ggml_op_name(op) : "UNKNOWN";
}

ggml_status unsupported_fallback(const ggml_tensor* node) {
    const char* op = safe_op_name(node->op);
    const char* type = static_cast<unsigned>(node->type) < GGML_TYPE_COUNT ? ggml_type_name(node->type) : "UNKNOWN";
    std::fprintf(stderr, "[cv84x6-ggml] unsupported fallback op=%s dtype=%s shape=[%lld,%lld,%lld,%lld]\n",
                 op, type, static_cast<long long>(node->ne[0]), static_cast<long long>(node->ne[1]),
                 static_cast<long long>(node->ne[2]), static_cast<long long>(node->ne[3]));
    return GGML_STATUS_FAILED;
}

bool fallback_float(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

bool supports_copy(const ggml_tensor* dst) {
    const auto* src = dst->src[0];
    if (!src || ggml_nelements(src) != ggml_nelements(dst)) return false;
    const auto a = src->type, b = dst->type;
    // Scalar copies preserve the bits of every dtype. Repacked quantized
    // weights need a separate block layout and cannot use byte strides.
    if (a == b) return ggml_blck_size(a) == 1;
    return (fallback_float(a) && fallback_float(b)) ||
           ((a == GGML_TYPE_I32 || a == GGML_TYPE_I64) && (b == GGML_TYPE_I32 || b == GGML_TYPE_I64)) ||
           (a == GGML_TYPE_F32 && b == GGML_TYPE_I32) || (a == GGML_TYPE_I32 && b == GGML_TYPE_F32);
}

bool supports_repeat(const ggml_tensor* dst) {
    const auto* src = dst->src[0];
    return src && src->type == dst->type && (fallback_float(dst->type) || dst->type == GGML_TYPE_I32) &&
           ggml_can_repeat(src, dst);
}

// Resolve a logical flat index independently for both layouts. A repeat
// wraps each coordinate of the output, while a copy may change the shape.
size_t element_offset(const ggml_tensor* t, const ggml_tensor* shape, size_t index) {
    size_t off = t->view_offs;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        off += (index % shape->ne[d] % t->ne[d]) * t->nb[d];
        index /= shape->ne[d];
    }
    return off;
}

ggml_status copy_or_repeat(const ggml_tensor* dst) {
    const bool repeat = dst->op == GGML_OP_REPEAT;
    if (!(repeat ? supports_repeat(dst) : supports_copy(dst))) return unsupported_fallback(dst);
    const auto* src = dst->src[0];
    if (ggml_is_empty(dst)) return GGML_STATUS_SUCCESS;
    if (src->type == dst->type && ggml_is_contiguous(src) && ggml_is_contiguous(dst) &&
        ggml_nbytes(src) == ggml_nbytes(dst)) {
        std::vector<uint8_t> buf(ggml_nbytes(src));
        if (!read_tensor_to_host(src, buf.data(), buf.size())) return GGML_STATUS_FAILED;
        write_tensor_from_host(dst, buf.data(), buf.size());
        return GGML_STATUS_SUCCESS;
    }

    // Snapshot first so overlapping aliases cannot clobber the remaining
    // input or the holes in a strided destination.
    const auto input = fetch_tensor_bytes(src);
    const auto* base = dst->view_src ? dst->view_src : dst;
    auto output = dst->view_src || !ggml_is_contiguous(dst) ? fetch_tensor_bytes(base)
                                                            : std::vector<uint8_t>(ggml_nbytes(dst));
    const auto count = static_cast<size_t>(ggml_nelements(dst));
    const auto width = ggml_type_size(src->type);
    for (size_t i = 0; i < count; ++i) {
        const auto* in = input.data() + element_offset(src, repeat ? dst : src, i);
        auto* out = output.data() + element_offset(dst, dst, i);
        if (src->type == dst->type) {
            std::memcpy(out, in, width);
        } else if (src->type == GGML_TYPE_I32) {
            int32_t x;
            std::memcpy(&x, in, sizeof(x));
            if (dst->type == GGML_TYPE_I64) {
                const int64_t y = x;
                std::memcpy(out, &y, sizeof(y));
            } else {
                write_elem_from_f32(out, dst->type, 0, static_cast<float>(x));
            }
        } else if (dst->type == GGML_TYPE_I32) {
            int64_t x;
            if (src->type == GGML_TYPE_I64) {
                std::memcpy(&x, in, sizeof(x));
            } else {
                const float v = read_elem_as_f32(in, src->type, 0);
                if (!std::isfinite(v) || v < -0x1p31f || v >= 0x1p31f) return GGML_STATUS_FAILED;
                x = static_cast<int64_t>(v);
            }
            if (x < INT32_MIN || x > INT32_MAX) return GGML_STATUS_FAILED;
            const int32_t y = static_cast<int32_t>(x);
            std::memcpy(out, &y, sizeof(y));
        } else {
            write_elem_from_f32(out, dst->type, 0, read_elem_as_f32(in, src->type, 0));
        }
    }
    write_tensor_from_host(base, output.data(), output.size());
    return GGML_STATUS_SUCCESS;
}

bool shape_is(const ggml_tensor* t, int64_t x, int64_t y, int64_t z = 1, int64_t w = 1) {
    return t && t->ne[0] == x && t->ne[1] == y && t->ne[2] == z && t->ne[3] == w;
}

bool supports_depthwise(const ggml_tensor* dst) {
    const auto* k = dst->src[0];
    const auto* x = dst->src[1];
    return k && x && fallback_float(k->type) && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           k->ne[2] == 1 && k->ne[3] == x->ne[2] && dst->ne[2] == x->ne[2] && dst->ne[3] == x->ne[3] &&
           op_param_i32(dst, 0) > 0 && op_param_i32(dst, 1) > 0 &&
           op_param_i32(dst, 4) > 0 && op_param_i32(dst, 5) > 0;
}

ggml_status depthwise_fallback(const ggml_tensor* dst) {
    if (!supports_depthwise(dst)) return unsupported_fallback(dst);
    const auto kernel = fetch_tensor_as_f32_flat(dst->src[0]);
    const auto image = fetch_tensor_as_f32_flat(dst->src[1]);
    const auto* k = dst->src[0]->ne;
    const auto* x = dst->src[1]->ne;
    const auto* p = dst->op_params;
    std::vector<float> out(ggml_nelements(dst));
    size_t idx = 0;
    for (int64_t b = 0; b < x[3]; ++b) {
        for (int64_t c = 0; c < x[2]; ++c) {
            for (int64_t oy = 0; oy < dst->ne[1]; ++oy) {
                for (int64_t ox = 0; ox < dst->ne[0]; ++ox) {
                    float acc = 0.0f;
                    for (int64_t ky = 0; ky < k[1]; ++ky) {
                        const int64_t iy = oy * p[1] - p[3] + ky * p[5];
                        if (iy < 0 || iy >= x[1]) continue;
                        for (int64_t kx = 0; kx < k[0]; ++kx) {
                            const int64_t ix = ox * p[0] - p[2] + kx * p[4];
                            if (ix < 0 || ix >= x[0]) continue;
                            acc += image[ix + x[0] * (iy + x[1] * (c + x[2] * b))] *
                                   kernel[kx + k[0] * (ky + k[1] * c)];
                        }
                    }
                    out[idx++] = acc;
                }
            }
        }
    }
    store_f32_to_tensor(dst, out);
    return GGML_STATUS_SUCCESS;
}

bool supports_hc(const ggml_tensor* dst) {
    const auto* x = dst->src[0];
    const auto* w = dst->src[1];
    if (!x || !w || dst->type != GGML_TYPE_F32 || x->type != dst->type || w->type != dst->type ||
        x->ne[3] != 1) return false;
    if (dst->op == GGML_OP_DSV4_HC_PRE) {
        const bool gated = op_param_i32(dst, 1) != 0;
        return shape_is(dst, x->ne[0], x->ne[2]) &&
               (gated ? ggml_are_same_shape(x, w) : shape_is(w, x->ne[1], x->ne[2]));
    }
    const auto* post = dst->src[2];
    const auto* comb = dst->src[3];
    const int64_t h = w->ne[1], t = x->ne[1];
    return x->ne[2] == 1 && shape_is(w, x->ne[0], h, t) && ggml_are_same_shape(dst, w) &&
           shape_is(post, h, t) && post->type == dst->type &&
           (!comb || (comb->type == dst->type && shape_is(comb, h, h, t)));
}

ggml_status hc_fallback(const ggml_tensor* dst) {
    if (!supports_hc(dst)) return unsupported_fallback(dst);
    const auto x = fetch_tensor_as_f32_flat(dst->src[0]);
    const int64_t dim = dst->ne[0];
    std::vector<float> out(ggml_nelements(dst));
    if (dst->op == GGML_OP_DSV4_HC_PRE) {
        const auto weights = fetch_tensor_as_f32_flat(dst->src[1]);
        const bool gated = op_param_i32(dst, 1) != 0;
        const float scale = op_param_f32(dst, 0);
        const int64_t heads = dst->src[0]->ne[1];
        for (int64_t t = 0; t < dst->ne[1]; ++t) {
            for (int64_t d = 0; d < dim; ++d) {
                float sum = 0;
                for (int64_t h = 0; h < heads; ++h) {
                    const int64_t row = t * heads + h;
                    const int64_t i = row * dim + d;
                    const float w = gated ? 1.0f / (1.0f + std::exp(-weights[i])) : weights[row];
                    sum += x[i] * w;
                }
                out[t * dim + d] = scale * sum;
            }
        }
    } else {
        const auto residual = fetch_tensor_as_f32_flat(dst->src[1]);
        const auto post = fetch_tensor_as_f32_flat(dst->src[2]);
        const auto mix = dst->src[3] ? fetch_tensor_as_f32_flat(dst->src[3]) : std::vector<float>{};
        const int64_t heads = dst->ne[1];
        for (int64_t t = 0; t < dst->ne[2]; ++t) {
            for (int64_t h = 0; h < heads; ++h) {
                const int64_t row = t * heads + h;
                for (int64_t d = 0; d < dim; ++d) {
                    float sum = x[t * dim + d] * post[row];
                    if (mix.empty()) {
                        sum += residual[row * dim + d];
                    } else {
                        for (int64_t i = 0; i < heads; ++i) {
                            const int64_t src = t * heads + i;
                            sum += residual[src * dim + d] * mix[src * heads + h];
                        }
                    }
                    out[row * dim + d] = sum;
                }
            }
        }
    }
    store_f32_to_tensor(dst, out);
    return GGML_STATUS_SUCCESS;
}

bool readable_quant(const ggml_tensor* t) {
    GgmlType gt{};
    if (t->nb[0] != ggml_type_size(t->type)) return false;
    if (t->type == GGML_TYPE_Q5_0) return true;
    if (!map_ggml_quant_type(t->type, gt)) return false;
    const auto* base = t->view_src ? t->view_src : t;
    return !t->view_src || !base->buffer || base->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
           ggml_backend_buffer_is_host(base->buffer);
}

bool supports_indexer(const ggml_tensor* dst) {
    const auto* q = dst->src[0];
    const auto* k = dst->src[1];
    const auto* w = dst->src[2];
    const auto* m = dst->src[3];
    return q && k && w && m && dst->type == GGML_TYPE_F32 && q->type == GGML_TYPE_F32 &&
           w->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F16 && (fallback_float(k->type) || readable_quant(k)) &&
           shape_is(k, q->ne[0], 1, k->ne[2], q->ne[3]) && shape_is(w, q->ne[1], q->ne[2], 1, q->ne[3]) &&
           m->ne[3] > 0 && q->ne[3] % m->ne[3] == 0 && shape_is(m, k->ne[2], q->ne[2], 1, m->ne[3]) &&
           shape_is(dst, k->ne[2], q->ne[2], 1, q->ne[3]);
}

ggml_status indexer_fallback(const ggml_tensor* dst) {
    if (!supports_indexer(dst)) return unsupported_fallback(dst);
    const auto q = fetch_tensor_as_f32_flat(dst->src[0]);
    const auto k = fetch_tensor_as_f32_flat(dst->src[1]);
    const auto w = fetch_tensor_as_f32_flat(dst->src[2]);
    const auto m = fetch_tensor_as_f32_flat(dst->src[3]);
    const int64_t dim = dst->src[0]->ne[0], heads = dst->src[0]->ne[1];
    const int64_t keys = dst->ne[0], tokens = dst->ne[1];
    std::vector<float> out(ggml_nelements(dst));
    for (int64_t b = 0; b < dst->ne[3]; ++b) {
        for (int64_t t = 0; t < tokens; ++t) {
            for (int64_t n = 0; n < keys; ++n) {
                float score = 0.0f;
                for (int64_t h = 0; h < heads; ++h) {
                    const int64_t row = (b * tokens + t) * heads + h;
                    float dot = 0.0f;
                    for (int64_t d = 0; d < dim; ++d) {
                        dot += q[row * dim + d] * k[(b * keys + n) * dim + d];
                    }
                    score += std::max(dot, 0.0f) * w[row];
                }
                const int64_t mb = b % dst->src[3]->ne[3];
                out[(b * tokens + t) * keys + n] = score + m[(mb * tokens + t) * keys + n];
            }
        }
    }
    store_f32_to_tensor(dst, out);
    return GGML_STATUS_SUCCESS;
}

// TOP_K_MASK and the internal list/mask operation share selection rules.
// Only the latter packs rows into groups and reserves slots for padding.
struct TopSelection {
    const ggml_tensor *mask, *top, *score, *blocks, *extra;
    int64_t cells, group, width, picks, extras;

    explicit TopSelection(const ggml_tensor* dst) {
        const int start = dst->op == GGML_OP_TOP_K_MASK ? 1 : 0;
        mask = start ? dst->src[0] : nullptr;
        top = dst->src[start];
        score = dst->src[start + 1];
        blocks = dst->src[start + 2];
        extra = dst->src[start + 3];
#ifndef GGML_INTERNAL_OP_PARAMS
        static constexpr int kInternalOpParams = 8;
#else
        static constexpr int kInternalOpParams = GGML_INTERNAL_OP_PARAMS;
#endif
        cells = mask ? mask->ne[0] : op_param_i32(dst, kInternalOpParams);
        group = mask ? 1 : op_param_i32(dst, kInternalOpParams + 1);
        width = blocks ? blocks->ne[0] : 1;
        picks = blocks ? blocks->ne[1] : score ? score->ne[0] : cells;
        extras = extra ? extra->ne[0] : 0;
    }

    bool valid(const ggml_tensor* dst) const {
        if (!top || top->type != GGML_TYPE_I32 || cells <= 0 || group < 1 || group > 32 ||
            width <= 0 || picks <= 0 || !ggml_is_contiguous(dst)) return false;
        const auto* n = top->ne;
        if (score && (score->type != GGML_TYPE_F32 || !shape_is(score, picks, n[1], n[2], n[3]))) return false;
        if (blocks && (blocks->type != GGML_TYPE_I32 || !shape_is(blocks, width, picks))) return false;
        if (extra && (extra->type != GGML_TYPE_I32 || !shape_is(extra, extras, n[1], n[2], n[3]))) return false;
        const bool float_mask = dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16;
        if (dst->op == GGML_OP_TOP_K_MASK) {
            return mask && float_mask && mask->type == dst->type && !ggml_is_empty(mask) &&
                   shape_is(dst, cells, n[1], n[2], n[3]) && ggml_can_repeat(mask, dst);
        }
        // The public descriptor resolves internal IDs without duplicating
        // the private ggml_custom_op_params ABI or invoking user functions.
        if (std::strcmp(ggml_op_desc(dst), "ggml_internal_top_k_rows") != 0) return false;
        const int64_t groups = (n[1] + group - 1) / group;
        const int64_t count = group == 1 ? n[0] : std::min(picks, group * n[0]);
        return (float_mask || dst->type == GGML_TYPE_I32) && dst->ne[0] / group >= extras &&
               (dst->ne[0] - group * extras) / width >= count &&
               shape_is(dst, dst->ne[0], float_mask ? groups * group : groups, n[2], n[3]);
    }
};

ggml_status selection_fallback(const ggml_tensor* dst) {
    const TopSelection sel(dst);
    if (!sel.valid(dst)) return unsupported_fallback(dst);
    const auto ids = fetch_tensor_i64_flat(sel.top);
    const auto scores = sel.score ? fetch_tensor_as_f32_flat(sel.score) : std::vector<float>{};
    const auto blocks = sel.blocks ? fetch_tensor_i64_flat(sel.blocks) : std::vector<int64_t>{};
    const auto extra = sel.extra ? fetch_tensor_i64_flat(sel.extra) : std::vector<int64_t>{};
    const auto mask = sel.mask ? fetch_tensor_as_f32_flat(sel.mask) : std::vector<float>{};
    const int64_t n_top = sel.top->ne[0], rows = sel.top->ne[1], group = sel.group;
    const int64_t groups = (rows + group - 1) / group;
    const bool list = dst->type == GGML_TYPE_I32;
    const float hidden = -std::numeric_limits<float>::infinity();
    std::vector<float> out(list ? 0 : ggml_nelements(dst), hidden);
    std::vector<int32_t> cells(list ? ggml_nelements(dst) : 0, -1);

    // Sort the small set of picks, independent of the full KV cache length.
    std::vector<std::pair<int64_t, uint32_t>> picks;
    for (int64_t plane = 0; plane < dst->ne[2] * dst->ne[3]; ++plane) {
        for (int64_t g = 0; g < groups; ++g) {
            const int64_t first = plane * rows + g * group;
            const int64_t valid = std::min(group, rows - g * group);
            picks.clear();
            for (int64_t j = 0; j < valid; ++j) {
                for (int64_t i = 0; i < n_top; ++i) {
                    const auto p = ids[(first + j) * n_top + i];
                    const bool live = p >= 0 && p < sel.picks &&
                                      (!sel.score || scores[(first + j) * sel.picks + p] > hidden);
                    // Ungrouped lists preserve slots even for duplicate or dead picks.
                    if (live || group == 1) picks.emplace_back(p, live ? 1u << j : 0u);
                }
            }
            if (!sel.mask) std::sort(picks.begin(), picks.end());
            const int64_t row = plane * groups + g;
            int64_t slot = 0;
            auto emit = [&](int64_t c, uint32_t visible) {
                if (c >= 0 && c < sel.cells && visible) {
                    if (sel.mask) {
                        const auto* m = sel.mask->ne;
                        const int64_t i2 = plane % dst->ne[2], i3 = plane / dst->ne[2];
                        const int64_t mr = g % m[1] + m[1] * (i2 % m[2] + m[2] * (i3 % m[3]));
                        out[row * sel.cells + c] = mask[mr * sel.cells + c];
                    } else if (list) {
                        cells[row * dst->ne[0] + slot] = static_cast<int32_t>(c);
                    } else {
                        for (int64_t j = 0; j < valid; ++j) {
                            if (visible & (1u << j)) out[(row * group + j) * dst->ne[0] + slot] = 0.0f;
                        }
                    }
                }
                ++slot;
            };
            for (size_t i = 0; i < picks.size();) {
                auto [p, visible] = picks[i++];
                while (group > 1 && i < picks.size() && picks[i].first == p) {
                    visible |= picks[i++].second;
                }
                for (int64_t k = 0; k < sel.width; ++k) {
                    emit(visible && sel.blocks ? blocks[p * sel.width + k] : p, visible);
                }
            }
            for (int64_t j = 0; j < valid; ++j) {
                for (int64_t i = 0; i < sel.extras; ++i) {
                    emit(extra[(first + j) * sel.extras + i], 1u << j);
                }
            }
        }
    }
    if (list) write_tensor_from_host(dst, cells.data(), cells.size() * sizeof(int32_t));
    else store_f32_to_tensor(dst, out);
    return GGML_STATUS_SUCCESS;
}

// CPU GELU and GEGLU both round the argument and the table entry to F16.
float fallback_gelu(float x) {
    if (x <= -10.0f) return 0.0f;
    if (x >= 10.0f) return x;
    const float v = f16_to_f32(f32_to_f16(x));
    const float t = 0.7978845608028654f * v * (1.0f + 0.044715f * v * v);
    return f16_to_f32(f32_to_f16(0.5f * v * (1.0f + std::tanh(t))));
}

bool supports_bilinear(const ggml_tensor* dst) {
    const auto* x = dst->src[0];
    const int32_t mode = op_param_i32(dst, 0);
    return x && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           dst->ne[2] == x->ne[2] && dst->ne[3] == x->ne[3] &&
           (mode & ~int32_t(GGML_SCALE_FLAG_ALIGN_CORNERS)) == GGML_SCALE_MODE_BILINEAR;
}

bool supports_rope(const ggml_tensor* dst) {
    const auto* x = dst->src[0];
    const auto* pos = dst->src[1];
    const auto* freq = dst->src[2];
    const int32_t mode = op_param_i32(dst, 2);
    const int32_t off = op_param_i32(dst, 15);
    const int64_t rot = mode == GGML_ROPE_TYPE_VISION ? dst->ne[0] : op_param_i32(dst, 1);
    const bool multi = mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE || mode == GGML_ROPE_TYPE_VISION;
    return x && pos && x->type == GGML_TYPE_F32 && dst->type == x->type && pos->type == GGML_TYPE_I32 &&
           (multi || mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX) &&
           ggml_nelements(pos) >= (multi ? 4 : 1) * x->ne[2] && off >= 0 && off % 2 == 0 &&
           rot > 0 && rot % 2 == 0 && rot <= x->ne[0] - off &&
           (!freq || (freq->type == GGML_TYPE_F32 && ggml_nelements(freq) >= rot / 2));
}

bool supports_attention(const ggml_tensor* dst) {
    const auto* q = dst->src[0];
    const auto* k = dst->src[1];
    const auto* v = dst->src[2];
    const auto* mask = dst->src[3];
    const auto* rows = dst->src[5];
    if (!q || !k || !v || dst->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 ||
        (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_BF16) ||
        (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_BF16)) return false;
    if (dst->src[4] || dst->src[6] || dst->src[7] ||
        op_param_f32(dst, 1) != 0.0f || op_param_f32(dst, 2) != 0.0f) return false;
    const int64_t batches = q->ne[3], cols = rows ? rows->ne[0] : k->ne[1];
    if (rows && (!mask || rows->type != GGML_TYPE_I32 || !shape_is(rows, cols, batches))) return false;
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] < cols || mask->ne[1] < q->ne[1] ||
                 ggml_is_empty(mask) || q->ne[2] % mask->ne[2] || batches % mask->ne[3])) return false;
    return batches > 0 && k->ne[0] == q->ne[0] && k->ne[2] > 0 && q->ne[2] % k->ne[2] == 0 &&
           k->ne[3] == (rows ? 1 : batches) && shape_is(v, v->ne[0], k->ne[1], k->ne[2], k->ne[3]) &&
           shape_is(dst, v->ne[0], q->ne[2], q->ne[1], batches);
}

bool supports_gdn(const ggml_tensor* dst) {
    for (int i = 0; i < 6; ++i) if (!dst->src[i]) return false;
    const auto* q = dst->src[0];
    const auto* k = dst->src[1];
    const auto* v = dst->src[2];
    const auto* g = dst->src[3];
    const int64_t d = v->ne[0], h = v->ne[1], t = v->ne[2], b = v->ne[3];
    const int64_t slots = op_param_i32(dst, 0), pending = op_param_i32(dst, 1);
    if (d != 128 || slots < 1 || pending < 0 || dst->type != GGML_TYPE_F32 ||
        (v->type != GGML_TYPE_F32 && v->type != GGML_TYPE_BF16) ||
        !shape_is(dst, d * h, (t + slots * d) * b)) return false;
    for (const auto* x : {q, k}) {
        if (x->type != v->type || x->ne[0] != d || x->ne[1] < 1 || h % x->ne[1] || x->ne[2] != t ||
            x->ne[3] < 1 || b % x->ne[3]) return false;
    }
    for (int i = 3; i < 6; ++i) if (dst->src[i]->type != GGML_TYPE_F32) return false;
    if ((g->ne[0] != 1 && g->ne[0] != d) || !shape_is(g, g->ne[0], h, t, b) ||
        !shape_is(dst->src[4], 1, h, t, b) || !shape_is(dst->src[5], d, d, h, b)) return false;
    if (!dst->src[6]) return pending == 0 && !dst->src[7] && !dst->src[8] && !dst->src[9];
    for (int i = 6; i <= 8; ++i) if (!dst->src[i] || dst->src[i]->type != GGML_TYPE_F32) return false;
    return slots == 1 && shape_is(dst->src[6], d, k->ne[1], pending, b) &&
           shape_is(dst->src[7], d, h, pending, b) && shape_is(dst->src[8], g->ne[0], h, 2 * pending, b) &&
           dst->src[9] && dst->src[9]->type == GGML_TYPE_I32 && ggml_nelements(dst->src[9]) == b;
}

namespace sd_exec {
bool try_execute_sd_single_op_fallback(const ggml_tensor* node, enum ggml_status& out_status);
}

ggml_status execute_single_op_fallback(const ggml_tensor* node) {
    if (!node) return GGML_STATUS_FAILED;
    {
        ggml_status sd_st = GGML_STATUS_SUCCESS;
        if (sd_exec::try_execute_sd_single_op_fallback(node, sd_st)) return sd_st;
    }
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return GGML_STATUS_SUCCESS;

        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_REPEAT:
            return copy_or_repeat(node);

        case GGML_OP_CONV_2D_DW:
            return depthwise_fallback(node);
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            return hc_fallback(node);
        case GGML_OP_LIGHTNING_INDEXER:
            return indexer_fallback(node);
        case GGML_OP_TOP_K_MASK:
        case GGML_OP_CUSTOM:
            return selection_fallback(node);

        case GGML_OP_SQRT:
        case GGML_OP_LOG: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            std::vector<float> out(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                out[i] = node->op == GGML_OP_SQRT ? std::sqrt(x[i]) : std::log(x[i]);
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL: {
            auto a = fetch_tensor_as_f32_flat(node->src[0]);
            auto b = fetch_tensor_as_f32_flat(node->src[1]);
            const int64_t ne0 = node->ne[0], ne1 = node->ne[1], ne2 = node->ne[2], ne3 = node->ne[3];
            const int64_t b0 = node->src[1]->ne[0], b1 = node->src[1]->ne[1],
                          b2 = node->src[1]->ne[2], b3 = node->src[1]->ne[3];
            std::vector<float> out(static_cast<size_t>(ne0 * ne1 * ne2 * ne3));
            size_t idx = 0;
            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                for (int64_t i2 = 0; i2 < ne2; ++i2) {
                    for (int64_t i1 = 0; i1 < ne1; ++i1) {
                        for (int64_t i0 = 0; i0 < ne0; ++i0) {
                            size_t bi = static_cast<size_t>((((i3 % b3) * b2 + (i2 % b2)) * b1 + (i1 % b1)) * b0 + (i0 % b0));
                            if (node->op == GGML_OP_ADD) out[idx] = a[idx] + b[bi];
                            else if (node->op == GGML_OP_SUB) out[idx] = a[idx] - b[bi];
                            else out[idx] = a[idx] * b[bi];
                            ++idx;
                        }
                    }
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const float eps = op_param_f32(node, 0);
            const size_t D = static_cast<size_t>(node->ne[0]);
            const size_t rows = x.size() / D;
            std::vector<float> out(x.size());
            const bool is_ln = (node->op == GGML_OP_NORM);
            for (size_t r = 0; r < rows; ++r) {
                const float* xr = x.data() + r * D;
                float* yr = out.data() + r * D;
                double mean = 0.0;
                if (is_ln) {
                    for (size_t i = 0; i < D; ++i) mean += xr[i];
                    mean /= static_cast<double>(D);
                }
                double sum2 = 0.0;
                for (size_t i = 0; i < D; ++i) {
                    double d = static_cast<double>(xr[i]) - mean;
                    sum2 += d * d;
                }
                double inv = 1.0 / std::sqrt(sum2 / static_cast<double>(D) + static_cast<double>(eps));
                for (size_t i = 0; i < D; ++i) {
                    yr[i] = static_cast<float>((static_cast<double>(xr[i]) - mean) * inv);
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_L2_NORM: {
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

        case GGML_OP_UNARY: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            auto uop = ggml_get_unary_op(node);
            std::vector<float> out(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                float v = x[i];
                switch (uop) {
                    case GGML_UNARY_OP_SILU:
                        out[i] = v / (1.0f + std::exp(-v));
                        break;
                    case GGML_UNARY_OP_SIGMOID:
                        out[i] = 1.0f / (1.0f + std::exp(-v));
                        break;
                    case GGML_UNARY_OP_SOFTPLUS:
                        out[i] = (v > 20.0f) ? v : std::log1p(std::exp(v));
                        break;
                    case GGML_UNARY_OP_GELU:
                        out[i] = fallback_gelu(v);
                        break;
                    case GGML_UNARY_OP_GELU_ERF:
                        out[i] = 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f));
                        break;
                    case GGML_UNARY_OP_STEP:
                        out[i] = (v > 0.0f) ? 1.0f : 0.0f;
                        break;
                    case GGML_UNARY_OP_TANH:
                        out[i] = std::tanh(v);
                        break;
                    case GGML_UNARY_OP_RELU:
                        out[i] = (v > 0.0f) ? v : 0.0f;
                        break;
                    case GGML_UNARY_OP_ABS:
                        out[i] = std::fabs(v);
                        break;
                    case GGML_UNARY_OP_SGN:
                        out[i] = (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);
                        break;
                    default:
                        return unsupported_fallback(node);
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_GLU: {
            const auto gop = ggml_get_glu_op(node);
            int32_t swapped = op_param_i32(node, 1);
            if (!node->src[0] || (gop != GGML_GLU_OP_GEGLU && gop != GGML_GLU_OP_GEGLU_ERF &&
                                  gop != GGML_GLU_OP_SWIGLU)) return unsupported_fallback(node);
            auto apply_glu_act = [&](float v) -> float {
                if (gop == GGML_GLU_OP_GEGLU) {
                    return fallback_gelu(v);
                } else if (gop == GGML_GLU_OP_GEGLU_ERF) {
                    return 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f));
                } else {
                    return v / (1.0f + std::exp(-v));
                }
            };
            if (node->src[1] != nullptr) {
                auto a = fetch_tensor_as_f32_flat(node->src[0]);
                auto b = fetch_tensor_as_f32_flat(node->src[1]);
                const auto& g = swapped ? b : a;
                const auto& u = swapped ? a : b;
                std::vector<float> out(g.size());
                for (size_t i = 0; i < g.size(); ++i) {
                    out[i] = apply_glu_act(g[i]) * u[i];
                }
                store_f32_to_tensor(node, out);
            } else {
                auto a = fetch_tensor_as_f32_flat(node->src[0]);
                const size_t nc = static_cast<size_t>(node->ne[0]);
                const size_t src_nc = static_cast<size_t>(node->src[0]->ne[0]);
                const size_t nrows = (src_nc > 0) ? (a.size() / src_nc) : 0u;
                std::vector<float> out(nrows * nc);
                for (size_t r = 0; r < nrows; ++r) {
                    const float* row = a.data() + r * src_nc;
                    const float* g = swapped ? (row + nc) : row;
                    const float* u = swapped ? row : (row + nc);
                    float* dst = out.data() + r * nc;
                    for (size_t i = 0; i < nc; ++i) {
                        dst[i] = apply_glu_act(g[i]) * u[i];
                    }
                }
                store_f32_to_tensor(node, out);
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_SCALE: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const float s = op_param_f32(node, 0);
            const float b = op_param_f32(node, 1);
            std::vector<float> out(x.size());
            for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * s + b;
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_FILL: {
            const float val = op_param_f32(node, 0);
            const size_t ne = static_cast<size_t>(ggml_nelements(node));
            std::vector<float> out(ne, val);
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_PAD: {
            auto src = fetch_tensor_as_f32_flat(node->src[0]);
            const int64_t s0 = node->src[0]->ne[0], s1 = node->src[0]->ne[1];
            const int64_t s2 = node->src[0]->ne[2], s3 = node->src[0]->ne[3];
            const int64_t d0 = node->ne[0], d1 = node->ne[1], d2 = node->ne[2], d3 = node->ne[3];
            const int32_t lp0 = op_param_i32(node, 0);
            const int32_t lp1 = op_param_i32(node, 2);
            const int32_t lp2 = op_param_i32(node, 4);
            const int32_t lp3 = op_param_i32(node, 6);
            std::vector<float> out(static_cast<size_t>(d0 * d1 * d2 * d3), 0.0f);
            for (int64_t i3 = 0; i3 < s3; ++i3) {
                const int64_t o3 = i3 + lp3;
                if (o3 < 0 || o3 >= d3) continue;
                for (int64_t i2 = 0; i2 < s2; ++i2) {
                    const int64_t o2 = i2 + lp2;
                    if (o2 < 0 || o2 >= d2) continue;
                    for (int64_t i1 = 0; i1 < s1; ++i1) {
                        const int64_t o1 = i1 + lp1;
                        if (o1 < 0 || o1 >= d1) continue;
                        for (int64_t i0 = 0; i0 < s0; ++i0) {
                            const int64_t o0 = i0 + lp0;
                            if (o0 < 0 || o0 >= d0) continue;
                            out[static_cast<size_t>(((o3 * d2 + o2) * d1 + o1) * d0 + o0)] =
                                src[static_cast<size_t>(((i3 * s2 + i2) * s1 + i1) * s0 + i0)];
                        }
                    }
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_ARGMAX: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const size_t cols = static_cast<size_t>(node->src[0]->ne[0]);
            const size_t rows = (cols > 0) ? (x.size() / cols) : 0;
            std::vector<int32_t> out(rows, 0);
            for (size_t r = 0; r < rows; ++r) {
                const float* xr = x.data() + r * cols;
                int32_t best = 0;
                float best_v = -std::numeric_limits<float>::infinity();
                for (size_t c = 0; c < cols; ++c) {
                    if (xr[c] > best_v) {
                        best_v = xr[c];
                        best = static_cast<int32_t>(c);
                    }
                }
                out[r] = best;
            }
            write_tensor_from_host(node, out.data(), out.size() * sizeof(int32_t), /*keep_shadow=*/true);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_TOP_K: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const size_t cols = static_cast<size_t>(node->src[0]->ne[0]);
            const size_t k = static_cast<size_t>(node->ne[0]);
            const size_t rows = (cols > 0) ? (x.size() / cols) : 0;
            std::vector<int32_t> out(rows * k, 0);
            std::vector<int32_t> idxs(cols);
            for (size_t r = 0; r < rows; ++r) {
                const float* xr = x.data() + r * cols;
                for (size_t c = 0; c < cols; ++c) idxs[c] = static_cast<int32_t>(c);
                const size_t kk = std::min(k, cols);
                std::partial_sort(idxs.begin(), idxs.begin() + static_cast<ptrdiff_t>(kk), idxs.end(),
                                  [xr](int32_t a, int32_t b) { return xr[a] > xr[b]; });
                // TOP_K is unordered. Mirror the upstream CPU permutation so
                // that downstream gathers also agree element by element.
                if (kk > 1) std::swap(idxs[0], idxs[1]);
                for (size_t j = 0; j < kk; ++j) out[r * k + j] = idxs[j];
            }
            write_tensor_from_host(node, out.data(), out.size() * sizeof(int32_t), /*keep_shadow=*/true);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_CONCAT: {
            auto a = fetch_tensor_as_f32_flat(node->src[0]);
            auto b = fetch_tensor_as_f32_flat(node->src[1]);
            const int32_t dim = op_param_i32(node, 0);
            const int64_t a0 = node->src[0]->ne[0], a1 = node->src[0]->ne[1],
                          a2 = node->src[0]->ne[2];
            const int64_t b0 = node->src[1]->ne[0], b1 = node->src[1]->ne[1];
            const int64_t d0 = node->ne[0], d1 = node->ne[1], d2 = node->ne[2], d3 = node->ne[3];
            std::vector<float> out(static_cast<size_t>(d0 * d1 * d2 * d3), 0.0f);
            for (int64_t i3 = 0; i3 < d3; ++i3) {
                for (int64_t i2 = 0; i2 < d2; ++i2) {
                    for (int64_t i1 = 0; i1 < d1; ++i1) {
                        for (int64_t i0 = 0; i0 < d0; ++i0) {
                            const size_t oi = static_cast<size_t>(((i3 * d2 + i2) * d1 + i1) * d0 + i0);
                            if (dim == 0) {
                                if (i0 < a0) {
                                    out[oi] = a[static_cast<size_t>(((i3 * a2 + i2) * a1 + i1) * a0 + i0)];
                                } else {
                                    out[oi] = b[static_cast<size_t>(((i3 * a2 + i2) * b1 + i1) * b0 + (i0 - a0))];
                                }
                            } else if (dim == 1) {
                                if (i1 < a1) {
                                    out[oi] = a[static_cast<size_t>(((i3 * a2 + i2) * a1 + i1) * a0 + i0)];
                                } else {
                                    out[oi] = b[static_cast<size_t>(((i3 * a2 + i2) * b1 + (i1 - a1)) * b0 + i0)];
                                }
                            }
                        }
                    }
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_ARGSORT: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const size_t cols = static_cast<size_t>(node->src[0]->ne[0]);
            const size_t rows = (cols > 0) ? (x.size() / cols) : 0;
            const bool desc = (op_param_i32(node, 0) == static_cast<int32_t>(GGML_SORT_ORDER_DESC));
            std::vector<int32_t> out(rows * cols, 0);
            for (size_t r = 0; r < rows; ++r) {
                const float* xr = x.data() + r * cols;
                int32_t* orow = out.data() + r * cols;
                for (size_t c = 0; c < cols; ++c) orow[c] = static_cast<int32_t>(c);
                std::sort(orow, orow + cols, [xr, desc](int32_t a, int32_t b) {
                    return desc ? (xr[a] > xr[b]) : (xr[a] < xr[b]);
                });
            }
            write_tensor_from_host(node, out.data(), out.size() * sizeof(int32_t), /*keep_shadow=*/true);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_SOFT_MAX: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            std::vector<float> mask;
            const ggml_tensor* m_t = node->src[1];
            if (m_t) mask = fetch_tensor_as_f32_flat(m_t);
            const float scale = op_param_f32(node, 0);
            const size_t ne0 = static_cast<size_t>(node->ne[0]);
            const size_t ne1 = static_cast<size_t>(node->ne[1]);
            const size_t ne2 = static_cast<size_t>(node->ne[2]);
            const size_t ne3 = static_cast<size_t>(node->ne[3]);
            const size_t m_ne0 = m_t ? static_cast<size_t>(m_t->ne[0]) : 1u;
            const size_t m_ne1 = m_t ? static_cast<size_t>(m_t->ne[1]) : 1u;
            const size_t m_ne2 = m_t ? static_cast<size_t>(m_t->ne[2]) : 1u;
            const size_t m_ne3 = m_t ? static_cast<size_t>(m_t->ne[3]) : 1u;
            std::vector<float> out(x.size(), 0.0f);
            for (size_t i3 = 0; i3 < ne3; ++i3) {
                const size_t m3 = i3 % m_ne3;
                for (size_t i2 = 0; i2 < ne2; ++i2) {
                    const size_t m2 = i2 % m_ne2;
                    for (size_t i1 = 0; i1 < ne1; ++i1) {
                        const size_t r = (i3 * ne2 + i2) * ne1 + i1;
                        const float* xr = x.data() + r * ne0;
                        float* yr = out.data() + r * ne0;
                        const float* mr = nullptr;
                        if (!mask.empty()) {
                            const size_t m1 = i1 % m_ne1;
                            const size_t mr_idx = (m3 * m_ne2 + m2) * m_ne1 + m1;
                            mr = mask.data() + mr_idx * m_ne0;
                        }
                        float max_v = -std::numeric_limits<float>::infinity();
                        for (size_t c = 0; c < ne0; ++c) {
                            float v = xr[c] * scale + (mr ? mr[c % m_ne0] : 0.0f);
                            yr[c] = v;
                            if (v > max_v) max_v = v;
                        }
                        double sum = 0.0;
                        for (size_t c = 0; c < ne0; ++c) {
                            float e = std::isfinite(yr[c]) ? std::exp(yr[c] - max_v) : 0.0f;
                            yr[c] = e;
                            sum += e;
                        }
                        if (sum > 0.0) {
                            float inv = static_cast<float>(1.0 / sum);
                            for (size_t c = 0; c < ne0; ++c) yr[c] *= inv;
                        }
                    }
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_CUMSUM: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const size_t cols = static_cast<size_t>(node->ne[0]);
            const size_t rows = (cols > 0) ? (x.size() / cols) : 0;
            std::vector<float> out(x.size(), 0.0f);
            for (size_t r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (size_t c = 0; c < cols; ++c) {
                    acc += static_cast<double>(x[r * cols + c]);
                    out[r * cols + c] = static_cast<float>(acc);
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_SUM: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            double s = 0.0;
            for (float v : x) s += static_cast<double>(v);
            std::vector<float> out(1, static_cast<float>(s));
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_CLAMP: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const float lo = op_param_f32(node, 0);
            const float hi = op_param_f32(node, 1);
            std::vector<float> out(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                out[i] = std::max(lo, std::min(hi, x[i]));
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_ROPE: {
            if (!supports_rope(node)) return unsupported_fallback(node);
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const int64_t ne0 = node->ne[0];
            const int64_t ne1 = node->ne[1];
            const int64_t ne2 = node->ne[2];
            const int64_t ne3 = node->ne[3];
            const int32_t n_dims = op_param_i32(node, 1);
            const int32_t mode = op_param_i32(node, 2);
            const int32_t n_offs = op_param_i32(node, 15);
            const uint32_t M = static_cast<uint32_t>(ne2);
            const bool is_multi_pos = (mode & (GGML_ROPE_TYPE_MROPE | GGML_ROPE_TYPE_VISION)) != 0;
            const size_t pos_n = is_multi_pos ? (4u * M) : M;
            auto pos_i64 = fetch_tensor_i64_flat(node->src[1]);
            if (pos_i64.size() < pos_n) {
                return GGML_STATUS_FAILED;
            }
            std::vector<int32_t> pos(pos_n, 0);
            for (size_t i = 0; i < pos_n; ++i) pos[i] = static_cast<int32_t>(pos_i64[i]);
            std::vector<float> freq_factors;
            const float* ff_ptr = nullptr;
            if (node->src[2] != nullptr) {
                freq_factors = fetch_tensor_as_f32_flat(node->src[2]);
                ff_ptr = freq_factors.data();
            }
            RopeOpSpec spec{};
            spec.n_dims = n_dims;
            spec.mode = mode;
            spec.no_trunc = op_param_i32(node, 3);
            spec.n_ctx_orig = op_param_i32(node, 4);
            spec.freq_base = op_param_f32(node, 5);
            spec.freq_scale = op_param_f32(node, 6);
            spec.ext_factor = op_param_f32(node, 7);
            spec.attn_factor = op_param_f32(node, 8);
            spec.beta_fast = op_param_f32(node, 9);
            spec.beta_slow = op_param_f32(node, 10);
            for (int k = 0; k < 4; ++k) spec.sections[k] = op_param_i32(node, 11 + k);
            const uint32_t rot_dim = (mode == GGML_ROPE_TYPE_VISION)
                                         ? static_cast<uint32_t>(ne0)
                                         : ((n_dims > 0) ? static_cast<uint32_t>(n_dims) : static_cast<uint32_t>(ne0));
            const uint32_t half_r = rot_dim / 2u;
            std::vector<float> cos_v(static_cast<size_t>(M) * half_r, 1.0f);
            std::vector<float> sin_v(static_cast<size_t>(M) * half_r, 0.0f);
            compute_ggml_rope_cos_sin(spec, pos.data(), ff_ptr, M, rot_dim, cos_v.data(), sin_v.data());
            const bool is_neox = (mode & (GGML_ROPE_TYPE_NEOX | GGML_ROPE_TYPE_MROPE | GGML_ROPE_TYPE_VISION)) != 0;
            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                for (int64_t i2 = 0; i2 < ne2; ++i2) {
                    const float* cr = cos_v.data() + static_cast<size_t>(i2) * half_r;
                    const float* sr = sin_v.data() + static_cast<size_t>(i2) * half_r;
                    for (int64_t i1 = 0; i1 < ne1; ++i1) {
                        const size_t base = static_cast<size_t>(((i3 * ne2 + i2) * ne1 + i1) * ne0);
                        if (is_neox) {
                            for (uint32_t p = 0; p < half_r; ++p) {
                                const size_t a = base + static_cast<size_t>(n_offs) + p;
                                const size_t b = base + static_cast<size_t>(n_offs) + half_r + p;
                                const float x0 = x[a];
                                const float x1 = x[b];
                                x[a] = x0 * cr[p] - x1 * sr[p];
                                x[b] = x0 * sr[p] + x1 * cr[p];
                            }
                        } else {
                            for (uint32_t p = 0; p < half_r; ++p) {
                                const size_t a = base + static_cast<size_t>(n_offs) + 2u * p;
                                const size_t b = a + 1u;
                                const float x0 = x[a];
                                const float x1 = x[b];
                                x[a] = x0 * cr[p] - x1 * sr[p];
                                x[b] = x0 * sr[p] + x1 * cr[p];
                            }
                        }
                    }
                }
            }
            store_f32_to_tensor(node, x);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_SET_ROWS: {
            // node = set_rows(src=src[0], row_idxs=src[1], dst=src[2])
            auto vals = fetch_tensor_as_f32_flat(node->src[0]);
            auto dst = fetch_tensor_as_f32_flat(node->src[2]);
            auto idxs = fetch_tensor_i64_flat(node->src[1]);
            const size_t D = static_cast<size_t>(node->src[0]->ne[0]);
            const size_t ne01 = static_cast<size_t>(node->src[0]->ne[1]);
            const size_t ne02 = static_cast<size_t>(node->src[0]->ne[2]);
            const size_t ne03 = static_cast<size_t>(node->src[0]->ne[3]);
            const size_t ne10 = static_cast<size_t>(node->src[1]->ne[0]);
            const size_t ne11 = static_cast<size_t>(node->src[1]->ne[1]);
            const size_t ne12 = static_cast<size_t>(node->src[1]->ne[2]);
            const size_t dst_ne1 = static_cast<size_t>(node->src[2]->ne[1]);
            const size_t dst_ne2 = static_cast<size_t>(node->src[2]->ne[2]);
            for (size_t i3 = 0; i3 < ne03; ++i3) {
                const size_t i12 = (ne12 > 0) ? (i3 % ne12) : 0;
                for (size_t i2 = 0; i2 < ne02; ++i2) {
                    const size_t i11 = (ne11 > 0) ? (i2 % ne11) : 0;
                    for (size_t i = 0; i < ne01; ++i) {
                        const size_t idx_pos = (i12 * ne11 + i11) * ne10 + i;
                        if (idx_pos >= idxs.size()) return GGML_STATUS_FAILED;
                        const int64_t ri = idxs[idx_pos];
                        if (ri < 0 || static_cast<size_t>(ri) >= dst_ne1) return GGML_STATUS_FAILED;
                        const size_t dst_row = (i3 * dst_ne2 + i2) * dst_ne1 + static_cast<size_t>(ri);
                        const size_t src_row = (i3 * ne02 + i2) * ne01 + i;
                        std::memcpy(dst.data() + dst_row * D, vals.data() + src_row * D, D * sizeof(float));
                    }
                }
            }
            store_f32_to_tensor(node->src[2], dst);
            if (node != node->src[2] && node->view_src == nullptr) {
                store_f32_to_tensor(node, dst);
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_GET_ROWS: {
            auto idxs_i64 = fetch_tensor_i64_flat(node->src[1]);
            std::vector<int32_t> idxs(idxs_i64.size());
            for (size_t i = 0; i < idxs_i64.size(); ++i) idxs[i] = static_cast<int32_t>(idxs_i64[i]);
            const size_t D = static_cast<size_t>(node->ne[0]);
            const ggml_tensor* src_t = node->src[0];
            const size_t n_idx = static_cast<size_t>(node->src[1]->ne[0]);
            const size_t ne1_src = static_cast<size_t>(src_t->ne[1]);
            for (int32_t ri : idxs) {
                if (ri < 0 || static_cast<size_t>(ri) >= ne1_src) return GGML_STATUS_FAILED;
            }
            const size_t ne2_src = static_cast<size_t>(src_t->ne[2]);
            const size_t ne3_src = static_cast<size_t>(src_t->ne[3]);
            const size_t ne2_out = static_cast<size_t>(node->ne[2]);
            const size_t ne3_out = static_cast<size_t>(node->ne[3]);
            const size_t ne1_idx = static_cast<size_t>(node->src[1]->ne[1]);
            const size_t ne2_idx = static_cast<size_t>(node->src[1]->ne[2]);
            if (src_t->type == GGML_TYPE_I32) {
                auto raw = fetch_tensor_bytes(src_t);
                const uint8_t* src_base = raw.data() + (src_t->view_src ? src_t->view_offs : 0u);
                std::vector<int32_t> out(static_cast<size_t>(ggml_nelements(node)), 0);
                for (size_t i3 = 0; i3 < ne3_out; ++i3) {
                    const size_t s3 = i3 % ne3_src;
                    const size_t b3 = i3 % ne2_idx;
                    for (size_t i2 = 0; i2 < ne2_out; ++i2) {
                        const size_t s2 = i2 % ne2_src;
                        const size_t b2 = i2 % ne1_idx;
                        for (size_t k = 0; k < n_idx; ++k) {
                            int32_t ri = idxs[(b3 * ne1_idx + b2) * n_idx + k];
                            size_t dst_row = ((i3 * ne2_out + i2) * n_idx + k);
                            if (ri >= 0 && static_cast<size_t>(ri) < ne1_src) {
                                const uint8_t* rp = src_base + s3 * src_t->nb[3] + s2 * src_t->nb[2] +
                                                    static_cast<size_t>(ri) * src_t->nb[1];
                                if (src_t->nb[0] == sizeof(int32_t)) {
                                    std::memcpy(out.data() + dst_row * D, rp, D * sizeof(int32_t));
                                } else {
                                    for (size_t c = 0; c < D; ++c) {
                                        std::memcpy(&out[dst_row * D + c], rp + c * src_t->nb[0], sizeof(int32_t));
                                    }
                                }
                            }
                        }
                    }
                }
                write_tensor_from_host(node, out.data(), out.size() * sizeof(int32_t), /*keep_shadow=*/true);
                return GGML_STATUS_SUCCESS;
            }
            // Fast 2D row-only read for quantized / F16 / BF16 / F32 host tables (never dequantize full 248K vocab!)
            const bool is_host = (src_t->buffer == nullptr || ggml_backend_buffer_is_host(src_t->buffer));
            GgmlType gt{};
            const bool is_q = map_ggml_quant_type(src_t->type, gt);
            if (ne2_out == 1 && ne3_out == 1 && is_host && src_t->data != nullptr &&
                src_t->nb[0] == ggml_type_size(src_t->type) &&
                (src_t->type == GGML_TYPE_F32 || src_t->type == GGML_TYPE_F16 ||
                 src_t->type == GGML_TYPE_BF16 || is_q)) {
                const uint8_t* base_p = static_cast<const uint8_t*>(src_t->data);
                const size_t row_stride = static_cast<size_t>(src_t->nb[1]);
                std::vector<float> out(idxs.size() * D, 0.0f);
                for (size_t r = 0; r < idxs.size(); ++r) {
                    int32_t ri = idxs[r];
                    if (ri < 0 || static_cast<size_t>(ri) >= ne1_src) continue;
                    const uint8_t* rp = base_p + static_cast<size_t>(ri) * row_stride;
                    float* dst_r = out.data() + r * D;
                    if (src_t->type == GGML_TYPE_F32) {
                        std::memcpy(dst_r, rp, D * sizeof(float));
                    } else if (src_t->type == GGML_TYPE_F16 || src_t->type == GGML_TYPE_BF16) {
                        for (size_t c = 0; c < D; ++c) dst_r[c] = read_elem_as_f32(rp, src_t->type, c);
                    } else {
                        auto dq = dequantize_raw_to_f32(rp, D, gt);
                        std::memcpy(dst_r, dq.data(), D * sizeof(float));
                    }
                }
                store_f32_to_tensor(node, out);
                return GGML_STATUS_SUCCESS;
            }
            // Row-only gather when output rows <= source rows (avoids dequantizing huge tables
            // while avoiding repeated dequant when a tiny table is indexed millions of times)
            const ggml_tensor* base_t = src_t->view_src ? src_t->view_src : src_t;
            const bool fewer_out_rows = (ne3_out * ne2_out * n_idx) <= (ne3_src * ne2_src * ne1_src);
            bool use_raw_rows = fewer_out_rows && (src_t->nb[0] == ggml_type_size(src_t->type)) &&
                                (src_t->type == GGML_TYPE_F32 || src_t->type == GGML_TYPE_F16 ||
                                 src_t->type == GGML_TYPE_BF16 || is_q);
#ifdef CV84X6_ENABLE_BMLIB
            if (use_raw_rows && is_q && base_t->buffer && !ggml_backend_buffer_is_host(base_t->buffer)) {
                if (auto* bctx_s = find_buffer(base_t->buffer)) {
                    std::lock_guard<std::mutex> lk(bctx_s->mu);
                    if (bctx_s->repacked_map.find(bctx_s->offset_of(base_t)) != bctx_s->repacked_map.end()) {
                        use_raw_rows = false;
                    }
                }
            }
#else
            (void)base_t;
#endif
            if (use_raw_rows) {
                const size_t total_out_rows = ne3_out * ne2_out * n_idx;
                std::vector<uint8_t> raw_owned;
                const uint8_t* base_p = nullptr;
#ifndef CV84X6_ENABLE_BMLIB
                if (src_t->data != nullptr) {
                    bool has_shadow = false;
                    if (base_t->buffer && !ggml_backend_buffer_is_host(base_t->buffer)) {
                        if (auto* bctx_s = find_buffer(base_t->buffer)) {
                            std::lock_guard<std::mutex> lk(bctx_s->mu);
                            has_shadow = (bctx_s->host_shadows.find(bctx_s->offset_of(base_t)) !=
                                          bctx_s->host_shadows.end());
                        }
                    }
                    if (!has_shadow) {
                        base_p = static_cast<const uint8_t*>(src_t->data);
                    }
                }
#endif
                if (!base_p) {
                    raw_owned = fetch_tensor_bytes(src_t);
                    base_p = raw_owned.data() + (src_t->view_src ? src_t->view_offs : 0u);
                }
                float* direct_dst = nullptr;
#ifndef CV84X6_ENABLE_BMLIB
                BufferContext* dst_bctx =
                    (node->buffer && !ggml_backend_buffer_is_host(node->buffer)) ? find_buffer(node->buffer) : nullptr;
                if (node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && node->data != nullptr &&
                    (dst_bctx != nullptr || node->buffer == nullptr || ggml_backend_buffer_is_host(node->buffer))) {
                    direct_dst = static_cast<float*>(node->data);
                    if (dst_bctx) {
                        std::lock_guard<std::mutex> lk(dst_bctx->mu);
                        dst_bctx->host_shadows.erase(dst_bctx->offset_of(node));
                    }
                }
#endif
                std::vector<float> out_buf;
                float* out_ptr = direct_dst;
                if (!out_ptr) {
                    out_buf.resize(total_out_rows * D, 0.0f);
                    out_ptr = out_buf.data();
                }
                auto gather_raw = [&](size_t r_begin, size_t r_end) {
                    for (size_t dst_row = r_begin; dst_row < r_end; ++dst_row) {
                        const size_t k = dst_row % n_idx;
                        const size_t t23 = dst_row / n_idx;
                        const size_t i2 = t23 % ne2_out;
                        const size_t i3 = t23 / ne2_out;
                        const size_t s3 = i3 % ne3_src;
                        const size_t b3 = i3 % ne2_idx;
                        const size_t s2 = i2 % ne2_src;
                        const size_t b2 = i2 % ne1_idx;
                        const int32_t ri = idxs[(b3 * ne1_idx + b2) * n_idx + k];
                        float* dst_r = out_ptr + dst_row * D;
                        if (ri < 0 || static_cast<size_t>(ri) >= ne1_src) {
                            std::memset(dst_r, 0, D * sizeof(float));
                            continue;
                        }
                        const uint8_t* rp = base_p + s3 * src_t->nb[3] + s2 * src_t->nb[2] +
                                            static_cast<size_t>(ri) * src_t->nb[1];
                        if (src_t->type == GGML_TYPE_F32) {
                            std::memcpy(dst_r, rp, D * sizeof(float));
                        } else if (src_t->type == GGML_TYPE_F16 || src_t->type == GGML_TYPE_BF16) {
                            for (size_t c = 0; c < D; ++c) dst_r[c] = read_elem_as_f32(rp, src_t->type, c);
                        } else {
                            auto dq = dequantize_raw_to_f32(rp, D, gt);
                            std::memcpy(dst_r, dq.data(), D * sizeof(float));
                        }
                    }
                };
                if (total_out_rows >= 4096u) {
#ifdef CV84X6_ENABLE_BMLIB
                    g_thread_pool().parallel_for(total_out_rows, 512u, gather_raw);
#else
                    g_thread_pool().parallel_for(total_out_rows, 512u, gather_raw,
                                                 detail::WorkerPool::host_workers());
#endif
                } else {
                    gather_raw(0u, total_out_rows);
                }
                if (!direct_dst) {
                    store_f32_to_tensor(node, out_buf);
                }
                return GGML_STATUS_SUCCESS;
            }
            auto src = fetch_tensor_as_f32_flat(src_t);
            const size_t total_out_rows = ne3_out * ne2_out * n_idx;
            float* direct_dst = nullptr;
#ifndef CV84X6_ENABLE_BMLIB
            BufferContext* dst_bctx =
                (node->buffer && !ggml_backend_buffer_is_host(node->buffer)) ? find_buffer(node->buffer) : nullptr;
            if (node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && node->data != nullptr &&
                (dst_bctx != nullptr || node->buffer == nullptr || ggml_backend_buffer_is_host(node->buffer))) {
                direct_dst = static_cast<float*>(node->data);
                if (dst_bctx) {
                    std::lock_guard<std::mutex> lk(dst_bctx->mu);
                    dst_bctx->host_shadows.erase(dst_bctx->offset_of(node));
                }
            }
#endif
            std::vector<float> out_buf;
            float* out_ptr = direct_dst;
            if (!out_ptr) {
                out_buf.resize(total_out_rows * D);
                out_ptr = out_buf.data();
            }
            auto gather_rows = [&](size_t r_begin, size_t r_end) {
                for (size_t dst_row = r_begin; dst_row < r_end; ++dst_row) {
                    const size_t k = dst_row % n_idx;
                    const size_t t23 = dst_row / n_idx;
                    const size_t i2 = t23 % ne2_out;
                    const size_t i3 = t23 / ne2_out;
                    const size_t s3 = i3 % ne3_src;
                    const size_t b3 = i3 % ne2_idx;
                    const size_t s2 = i2 % ne2_src;
                    const size_t b2 = i2 % ne1_idx;
                    const int32_t ri = idxs[(b3 * ne1_idx + b2) * n_idx + k];
                    float* dst_p = out_ptr + dst_row * D;
                    if (ri >= 0 && static_cast<size_t>(ri) < ne1_src) {
                        const size_t src_row = (s3 * ne2_src + s2) * ne1_src + static_cast<size_t>(ri);
                        std::memcpy(dst_p, src.data() + src_row * D, D * sizeof(float));
                    } else {
                        std::memset(dst_p, 0, D * sizeof(float));
                    }
                }
            };
            if (total_out_rows >= 65536u) {
                g_thread_pool().parallel_for(total_out_rows, 16384u, gather_rows,
                                             detail::WorkerPool::host_workers());
            } else {
                gather_rows(0u, total_out_rows);
            }
            if (!direct_dst) {
                store_f32_to_tensor(node, out_buf);
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_IM2COL: {
            // Exact fallback for 1D & batched 2D conv probes (s0, s1, p0, p1, d0, d1, is_2d)
            auto img = fetch_tensor_as_f32_flat(node->src[1]);
            const int32_t s0 = op_param_i32(node, 0);
            const int32_t s1 = op_param_i32(node, 1);
            const int32_t p0 = op_param_i32(node, 2);
            const int32_t p1 = op_param_i32(node, 3);
            const int32_t d0 = op_param_i32(node, 4);
            const int32_t d1 = op_param_i32(node, 5);
            const bool is_2d = op_param_i32(node, 6) == 1;
            const int64_t N = is_2d ? node->src[1]->ne[3] : node->src[1]->ne[2];
            const int64_t IC = is_2d ? node->src[1]->ne[2] : node->src[1]->ne[1];
            const int64_t IH = is_2d ? node->src[1]->ne[1] : 1;
            const int64_t IW = node->src[1]->ne[0];
            const int64_t KH = is_2d ? node->src[0]->ne[1] : 1;
            const int64_t KW = node->src[0]->ne[0];
            const int64_t OH = is_2d ? node->ne[2] : 1;
            const int64_t OW = node->ne[1];
            const int64_t CH = IC * KH * KW;
            std::vector<float> out(static_cast<size_t>(N * OH * OW * CH), 0.0f);
            for (int64_t in = 0; in < N; ++in) {
                for (int64_t oy = 0; oy < OH; ++oy) {
                    for (int64_t ox = 0; ox < OW; ++ox) {
                        float* dst = out.data() + static_cast<size_t>(((in * OH + oy) * OW + ox) * CH);
                        size_t idx = 0;
                        for (int64_t ic = 0; ic < IC; ++ic) {
                            const float* src_ic = img.data() + static_cast<size_t>((in * IC + ic) * IH * IW);
                            for (int64_t ky = 0; ky < KH; ++ky) {
                                const int64_t iy = is_2d ? (oy * s1 + ky * d1 - p1) : 0;
                                for (int64_t kx = 0; kx < KW; ++kx) {
                                    const int64_t ix = ox * s0 + kx * d0 - p0;
                                    dst[idx++] = (iy >= 0 && iy < IH && ix >= 0 && ix < IW)
                                                     ? src_ic[static_cast<size_t>(iy * IW + ix)]
                                                     : 0.0f;
                                }
                            }
                        }
                    }
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_UPSCALE: {
            if (!supports_bilinear(node)) return unsupported_fallback(node);
            auto src = fetch_tensor_as_f32_flat(node->src[0]);
            const int32_t mode = op_param_i32(node, 0);
            const bool align_corners = (mode & static_cast<int32_t>(GGML_SCALE_FLAG_ALIGN_CORNERS)) != 0;
            const int64_t sw = node->src[0]->ne[0];
            const int64_t sh = node->src[0]->ne[1];
            const int64_t C = node->ne[2] * node->ne[3];
            const int64_t dw = node->ne[0];
            const int64_t dh = node->ne[1];
            std::vector<float> out(static_cast<size_t>(C * dh * dw), 0.0f);
            const float sx = align_corners
                                 ? ((dw > 1) ? static_cast<float>(sw - 1) / static_cast<float>(dw - 1) : 0.0f)
                                 : (static_cast<float>(sw) / static_cast<float>(dw));
            const float sy = align_corners
                                 ? ((dh > 1) ? static_cast<float>(sh - 1) / static_cast<float>(dh - 1) : 0.0f)
                                 : (static_cast<float>(sh) / static_cast<float>(dh));
            for (int64_t c = 0; c < C; ++c) {
                const float* sc = src.data() + static_cast<size_t>(c * sh * sw);
                float* dc = out.data() + static_cast<size_t>(c * dh * dw);
                for (int64_t y = 0; y < dh; ++y) {
                    float fy = align_corners ? (y * sy) : ((y + 0.5f) * sy - 0.5f);
                    fy = std::max(0.0f, std::min(fy, static_cast<float>(sh - 1)));
                    int64_t y0 = static_cast<int64_t>(std::floor(fy));
                    int64_t y1 = std::min(y0 + 1, sh - 1);
                    float wy = fy - static_cast<float>(y0);
                    for (int64_t x = 0; x < dw; ++x) {
                        float fx = align_corners ? (x * sx) : ((x + 0.5f) * sx - 0.5f);
                        fx = std::max(0.0f, std::min(fx, static_cast<float>(sw - 1)));
                        int64_t x0 = static_cast<int64_t>(std::floor(fx));
                        int64_t x1 = std::min(x0 + 1, sw - 1);
                        float wx = fx - static_cast<float>(x0);
                        float v00 = sc[y0 * sw + x0], v01 = sc[y0 * sw + x1];
                        float v10 = sc[y1 * sw + x0], v11 = sc[y1 * sw + x1];
                        dc[y * dw + x] = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) +
                                         wy * ((1.0f - wx) * v10 + wx * v11);
                    }
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_DIV: {
            auto a = fetch_tensor_as_f32_flat(node->src[0]);
            auto b = fetch_tensor_as_f32_flat(node->src[1]);
            const int64_t ne0 = node->ne[0], ne1 = node->ne[1], ne2 = node->ne[2], ne3 = node->ne[3];
            const int64_t b0 = node->src[1]->ne[0], b1 = node->src[1]->ne[1],
                          b2 = node->src[1]->ne[2], b3 = node->src[1]->ne[3];
            std::vector<float> out(static_cast<size_t>(ne0 * ne1 * ne2 * ne3));
            size_t idx = 0;
            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                for (int64_t i2 = 0; i2 < ne2; ++i2) {
                    for (int64_t i1 = 0; i1 < ne1; ++i1) {
                        for (int64_t i0 = 0; i0 < ne0; ++i0) {
                            size_t bi = static_cast<size_t>((((i3 % b3) * b2 + (i2 % b2)) * b1 + (i1 % b1)) * b0 + (i0 % b0));
                            out[idx] = a[idx] / b[bi];
                            ++idx;
                        }
                    }
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_SUM_ROWS: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const size_t cols = static_cast<size_t>(node->src[0]->ne[0]);
            const size_t rows = (cols > 0) ? (x.size() / cols) : 0;
            std::vector<float> out(rows, 0.0f);
            for (size_t r = 0; r < rows; ++r) {
                double s = 0.0;
                for (size_t c = 0; c < cols; ++c) s += static_cast<double>(x[r * cols + c]);
                out[r] = static_cast<float>(s);
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_MUL_MAT: {
            auto w = fetch_tensor_as_f32_flat(node->src[0]);
            auto x = fetch_tensor_as_f32_flat(node->src[1]);
            const size_t K = static_cast<size_t>(node->src[0]->ne[0]);
            const size_t N = static_cast<size_t>(node->src[0]->ne[1]);
            const size_t W2 = static_cast<size_t>(node->src[0]->ne[2]);
            const size_t W3 = static_cast<size_t>(node->src[0]->ne[3]);
            const size_t M = static_cast<size_t>(node->src[1]->ne[1]);
            const size_t X2 = static_cast<size_t>(node->src[1]->ne[2]);
            const size_t X3 = static_cast<size_t>(node->src[1]->ne[3]);
            const size_t total_rows = X3 * X2 * M;
            std::vector<float> out(total_rows * N, 0.0f);
            auto run_rows = [&](size_t r_begin, size_t r_end) {
                for (size_t row = r_begin; row < r_end; ++row) {
                    const size_t m = row % M;
                    const size_t b = row / M;
                    const size_t i2 = b % X2;
                    const size_t i3 = b / X2;
                    const size_t r2 = (W2 > 0) ? std::max<size_t>(1, X2 / W2) : 1;
                    const size_t r3 = (W3 > 0) ? std::max<size_t>(1, X3 / W3) : 1;
                    const size_t w_i2 = (W2 > 0) ? (i2 / r2) : 0;
                    const size_t w_i3 = (W3 > 0) ? (i3 / r3) : 0;
                    const float* xm = x.data() + ((i3 * X2 + i2) * M + m) * K;
                    const float* wb = w.data() + (w_i3 * W2 + w_i2) * N * K;
                    float* ym = out.data() + row * N;
                    for (size_t n = 0; n < N; ++n) {
                        const float* __restrict__ wn = wb + n * K;
                        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                        size_t k = 0;
#if defined(__aarch64__)
                        float32x4_t v0 = vdupq_n_f32(0.0f);
                        float32x4_t v1 = vdupq_n_f32(0.0f);
                        for (; k + 8 <= K; k += 8) {
                            v0 = vfmaq_f32(v0, vld1q_f32(xm + k), vld1q_f32(wn + k));
                            v1 = vfmaq_f32(v1, vld1q_f32(xm + k + 4), vld1q_f32(wn + k + 4));
                        }
                        acc0 = vaddvq_f32(vaddq_f32(v0, v1));
#elif defined(__SSE2__)
                        __m128 v0 = _mm_setzero_ps();
                        __m128 v1 = _mm_setzero_ps();
                        for (; k + 8 <= K; k += 8) {
                            v0 = _mm_add_ps(v0, _mm_mul_ps(_mm_loadu_ps(xm + k), _mm_loadu_ps(wn + k)));
                            v1 = _mm_add_ps(v1, _mm_mul_ps(_mm_loadu_ps(xm + k + 4), _mm_loadu_ps(wn + k + 4)));
                        }
                        v0 = _mm_add_ps(v0, v1);
                        for (; k + 4 <= K; k += 4) {
                            v0 = _mm_add_ps(v0, _mm_mul_ps(_mm_loadu_ps(xm + k), _mm_loadu_ps(wn + k)));
                        }
                        alignas(16) float tmp[4];
                        _mm_store_ps(tmp, v0);
                        acc0 = tmp[0];
                        acc1 = tmp[1];
                        acc2 = tmp[2];
                        acc3 = tmp[3];
#else
                        for (; k + 4 <= K; k += 4) {
                            acc0 += xm[k] * wn[k];
                            acc1 += xm[k + 1] * wn[k + 1];
                            acc2 += xm[k + 2] * wn[k + 2];
                            acc3 += xm[k + 3] * wn[k + 3];
                        }
#endif
                        float acc = (acc0 + acc1) + (acc2 + acc3);
                        for (; k < K; ++k) acc += xm[k] * wn[k];
                        ym[n] = acc;
                    }
                }
            };
#ifdef CV84X6_ENABLE_BMLIB
            g_thread_pool().parallel_for(total_rows, 4u, run_rows);
#else
            g_thread_pool().parallel_for(total_rows, 4u, run_rows, detail::WorkerPool::host_workers());
#endif
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_FLASH_ATTN_EXT: {
            if (!supports_attention(node)) return unsupported_fallback(node);
            // Exact FlashAttention fallback: Q [D, n_q, n_hq, B], K [D, n_kv, n_hkv, B_k],
            // V [D_v, n_kv, n_hkv, B_v], optional mask [m0, n_q_mask, m2, m3],
            // optional kv_rows [n_cols, kr1] -> [D_v, n_hq, n_q, B].
            // Skips masked keys (mask <= -1e8f) before dot product so block-diagonal window attention is O(S*W).
            auto q = fetch_tensor_as_f32_flat(node->src[0]);
            auto k = fetch_tensor_as_f32_flat(node->src[1]);
            auto v = fetch_tensor_as_f32_flat(node->src[2]);
            std::vector<float> mask;
            const bool has_mask = (node->src[3] != nullptr);
            if (has_mask) mask = fetch_tensor_as_f32_flat(node->src[3]);
            std::vector<int64_t> kv_rows;
            const bool has_kv_rows = (node->src[5] != nullptr);
            if (has_kv_rows) kv_rows = fetch_tensor_i64_flat(node->src[5]);
            const size_t D = static_cast<size_t>(node->src[0]->ne[0]);
            const size_t n_q = static_cast<size_t>(node->src[0]->ne[1]);
            const size_t n_hq = static_cast<size_t>(node->src[0]->ne[2]);
            const size_t B = static_cast<size_t>(node->src[0]->ne[3]);
            const size_t n_kv = static_cast<size_t>(node->src[1]->ne[1]);
            const size_t n_hkv = static_cast<size_t>(node->src[1]->ne[2]);
            const size_t B_k = static_cast<size_t>(node->src[1]->ne[3]);
            const size_t B_v = static_cast<size_t>(node->src[2]->ne[3]);
            const size_t D_v = static_cast<size_t>(node->src[2]->ne[0]);
            const size_t gqa = std::max<size_t>(1, n_hq / std::max<size_t>(1, n_hkv));
            const size_t rk3 = std::max<size_t>(1, B / std::max<size_t>(1, B_k));
            const size_t rv3 = std::max<size_t>(1, B / std::max<size_t>(1, B_v));
            const float scale = op_param_f32(node, 0);
            const size_t n_cols = has_kv_rows ? static_cast<size_t>(node->src[5]->ne[0]) : n_kv;
            const size_t kr1 = has_kv_rows ? static_cast<size_t>(std::max<int64_t>(1, node->src[5]->ne[1])) : 1;
            const size_t m0 = has_mask ? static_cast<size_t>(node->src[3]->ne[0]) : n_cols;
            const size_t m1 = has_mask ? static_cast<size_t>(node->src[3]->ne[1]) : 1;
            const size_t m2 = has_mask ? static_cast<size_t>(node->src[3]->ne[2]) : 1;
            const size_t m3 = has_mask ? static_cast<size_t>(node->src[3]->ne[3]) : 1;

            auto dot_f32 = [](const float* __restrict__ a, const float* __restrict__ b, size_t n) -> float {
#if defined(__x86_64__) && !defined(CV84X6_ENABLE_BMLIB) && (defined(__GNUC__) || defined(__clang__))
                if (host_has_avx2_fma()) return fa_dot_avx2(a, b, n);
#endif
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                size_t d = 0;
#if defined(__aarch64__)
                float32x4_t vd = vdupq_n_f32(0.0f);
                for (; d + 4 <= n; d += 4) {
                    vd = vfmaq_f32(vd, vld1q_f32(a + d), vld1q_f32(b + d));
                }
                d0 = vaddvq_f32(vd);
#elif defined(__SSE2__)
                __m128 vd0 = _mm_setzero_ps();
                __m128 vd1 = _mm_setzero_ps();
                for (; d + 8 <= n; d += 8) {
                    vd0 = _mm_add_ps(vd0, _mm_mul_ps(_mm_loadu_ps(a + d), _mm_loadu_ps(b + d)));
                    vd1 = _mm_add_ps(vd1, _mm_mul_ps(_mm_loadu_ps(a + d + 4), _mm_loadu_ps(b + d + 4)));
                }
                vd0 = _mm_add_ps(vd0, vd1);
                for (; d + 4 <= n; d += 4) {
                    vd0 = _mm_add_ps(vd0, _mm_mul_ps(_mm_loadu_ps(a + d), _mm_loadu_ps(b + d)));
                }
                alignas(16) float tmp[4];
                _mm_store_ps(tmp, vd0);
                d0 = tmp[0];
                d1 = tmp[1];
                d2 = tmp[2];
                d3 = tmp[3];
#else
                for (; d + 4 <= n; d += 4) {
                    d0 += a[d] * b[d];
                    d1 += a[d + 1] * b[d + 1];
                    d2 += a[d + 2] * b[d + 2];
                    d3 += a[d + 3] * b[d + 3];
                }
#endif
                float dot = (d0 + d1) + (d2 + d3);
                for (; d < n; ++d) dot += a[d] * b[d];
                return dot;
            };
            auto axpy_f32 = [](float* __restrict__ dst_v, const float* __restrict__ vr, float p, size_t n) {
#if defined(__x86_64__) && !defined(CV84X6_ENABLE_BMLIB) && (defined(__GNUC__) || defined(__clang__))
                if (host_has_avx2_fma()) {
                    fa_axpy_avx2(dst_v, vr, p, n);
                    return;
                }
#endif
                size_t d = 0;
#if defined(__SSE2__)
                const __m128 vp = _mm_set1_ps(p);
                for (; d + 4 <= n; d += 4) {
                    _mm_storeu_ps(dst_v + d, _mm_add_ps(_mm_loadu_ps(dst_v + d),
                                                        _mm_mul_ps(vp, _mm_loadu_ps(vr + d))));
                }
#endif
                for (; d < n; ++d) dst_v[d] += p * vr[d];
            };
            std::vector<float> out(B * n_q * n_hq * D_v, 0.0f);
            if (!has_mask && !has_kv_rows && n_q >= 4u) {
                const size_t q_blocks = (n_q + 3u) / 4u;
                const size_t total_blocks = B * n_hq * q_blocks;
                auto run_blocks = [&](size_t w_begin, size_t w_end) {
                    std::vector<float> scores(4u * n_cols);
                    for (size_t wi = w_begin; wi < w_end; ++wi) {
                        const size_t qb_idx = wi % q_blocks;
                        const size_t bh = wi / q_blocks;
                        const size_t b = bh / n_hq;
                        const size_t hq = bh % n_hq;
                        const size_t hkv = hq / gqa;
                        const size_t bk = b / rk3;
                        const size_t bv = b / rv3;
                        const size_t iq0 = qb_idx * 4u;
                        const size_t q_cnt = std::min<size_t>(4u, n_q - iq0);
                        const float* __restrict__ kb = k.data() + (bk * n_hkv + hkv) * n_kv * D;
                        const float* __restrict__ vb = v.data() + (bv * n_hkv + hkv) * n_kv * D_v;
                        const float* qptrs[4] = {};
                        float* dptrs[4] = {};
                        float max_s[4];
                        for (size_t qi = 0; qi < q_cnt; ++qi) {
                            qptrs[qi] = q.data() + ((b * n_hq + hq) * n_q + (iq0 + qi)) * D;
                            dptrs[qi] = out.data() + ((b * n_q + (iq0 + qi)) * n_hq + hq) * D_v;
                            max_s[qi] = -std::numeric_limits<float>::infinity();
                        }
                        if (q_cnt == 4u) {
                            const float* __restrict__ q0 = qptrs[0];
                            const float* __restrict__ q1 = qptrs[1];
                            const float* __restrict__ q2 = qptrs[2];
                            const float* __restrict__ q3 = qptrs[3];
                            float* __restrict__ s0 = scores.data();
                            float* __restrict__ s1 = scores.data() + n_cols;
                            float* __restrict__ s2 = scores.data() + 2u * n_cols;
                            float* __restrict__ s3 = scores.data() + 3u * n_cols;
#if defined(__x86_64__) && !defined(CV84X6_ENABLE_BMLIB) && (defined(__GNUC__) || defined(__clang__))
                            if (host_has_avx2_fma()) {
                                fa_q4_scores_avx2(q0, q1, q2, q3, kb, D, n_cols, scale, s0, s1, s2, s3, max_s);
                            } else
#endif
                            for (size_t ic = 0; ic < n_cols; ++ic) {
                                const float* __restrict__ kr = kb + ic * D;
                                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                                size_t d = 0;
#if defined(__SSE2__)
                                __m128 a0 = _mm_setzero_ps();
                                __m128 a1 = _mm_setzero_ps();
                                __m128 a2 = _mm_setzero_ps();
                                __m128 a3 = _mm_setzero_ps();
                                for (; d + 4 <= D; d += 4) {
                                    const __m128 vk = _mm_loadu_ps(kr + d);
                                    a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_loadu_ps(q0 + d), vk));
                                    a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_loadu_ps(q1 + d), vk));
                                    a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_loadu_ps(q2 + d), vk));
                                    a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_loadu_ps(q3 + d), vk));
                                }
                                alignas(16) float t0[4], t1[4], t2[4], t3[4];
                                _mm_store_ps(t0, a0);
                                _mm_store_ps(t1, a1);
                                _mm_store_ps(t2, a2);
                                _mm_store_ps(t3, a3);
                                r0 = (t0[0] + t0[1]) + (t0[2] + t0[3]);
                                r1 = (t1[0] + t1[1]) + (t1[2] + t1[3]);
                                r2 = (t2[0] + t2[1]) + (t2[2] + t2[3]);
                                r3 = (t3[0] + t3[1]) + (t3[2] + t3[3]);
#endif
                                for (; d < D; ++d) {
                                    const float kv = kr[d];
                                    r0 += q0[d] * kv;
                                    r1 += q1[d] * kv;
                                    r2 += q2[d] * kv;
                                    r3 += q3[d] * kv;
                                }
                                r0 *= scale; r1 *= scale; r2 *= scale; r3 *= scale;
                                s0[ic] = r0; if (r0 > max_s[0]) max_s[0] = r0;
                                s1[ic] = r1; if (r1 > max_s[1]) max_s[1] = r1;
                                s2[ic] = r2; if (r2 > max_s[2]) max_s[2] = r2;
                                s3[ic] = r3; if (r3 > max_s[3]) max_s[3] = r3;
                            }
                            float inv_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            for (size_t qi = 0; qi < 4u; ++qi) {
                                if (!std::isfinite(max_s[qi])) continue;
                                float* __restrict__ sq = scores.data() + qi * n_cols;
                                double sum_exp = 0.0;
                                for (size_t ic = 0; ic < n_cols; ++ic) {
                                    const float w_e = std::exp(sq[ic] - max_s[qi]);
                                    sq[ic] = w_e;
                                    sum_exp += static_cast<double>(w_e);
                                }
                                inv_sum[qi] = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
                            }
                            float* __restrict__ d0 = dptrs[0];
                            float* __restrict__ d1 = dptrs[1];
                            float* __restrict__ d2 = dptrs[2];
                            float* __restrict__ d3 = dptrs[3];
#if defined(__x86_64__) && !defined(CV84X6_ENABLE_BMLIB) && (defined(__GNUC__) || defined(__clang__))
                            if (host_has_avx2_fma()) {
                                fa_q4_pv_avx2(s0, s1, s2, s3, inv_sum, vb, D_v, n_cols, d0, d1, d2, d3);
                            } else
#endif
                            for (size_t ic = 0; ic < n_cols; ++ic) {
                                const float p0 = s0[ic] * inv_sum[0];
                                const float p1 = s1[ic] * inv_sum[1];
                                const float p2 = s2[ic] * inv_sum[2];
                                const float p3 = s3[ic] * inv_sum[3];
                                if (p0 == 0.0f && p1 == 0.0f && p2 == 0.0f && p3 == 0.0f) continue;
                                const float* __restrict__ vr = vb + ic * D_v;
                                size_t d = 0;
#if defined(__SSE2__)
                                const __m128 vp0 = _mm_set1_ps(p0);
                                const __m128 vp1 = _mm_set1_ps(p1);
                                const __m128 vp2 = _mm_set1_ps(p2);
                                const __m128 vp3 = _mm_set1_ps(p3);
                                for (; d + 4 <= D_v; d += 4) {
                                    const __m128 vv = _mm_loadu_ps(vr + d);
                                    _mm_storeu_ps(d0 + d, _mm_add_ps(_mm_loadu_ps(d0 + d), _mm_mul_ps(vp0, vv)));
                                    _mm_storeu_ps(d1 + d, _mm_add_ps(_mm_loadu_ps(d1 + d), _mm_mul_ps(vp1, vv)));
                                    _mm_storeu_ps(d2 + d, _mm_add_ps(_mm_loadu_ps(d2 + d), _mm_mul_ps(vp2, vv)));
                                    _mm_storeu_ps(d3 + d, _mm_add_ps(_mm_loadu_ps(d3 + d), _mm_mul_ps(vp3, vv)));
                                }
#endif
                                for (; d < D_v; ++d) {
                                    const float vv = vr[d];
                                    d0[d] += p0 * vv;
                                    d1[d] += p1 * vv;
                                    d2[d] += p2 * vv;
                                    d3[d] += p3 * vv;
                                }
                            }
                        } else {
                            for (size_t qi = 0; qi < q_cnt; ++qi) {
                                float* __restrict__ sq = scores.data();
                                float ms = -std::numeric_limits<float>::infinity();
                                for (size_t ic = 0; ic < n_cols; ++ic) {
                                    const float s = dot_f32(qptrs[qi], kb + ic * D, D) * scale;
                                    sq[ic] = s;
                                    if (s > ms) ms = s;
                                }
                                if (!std::isfinite(ms)) continue;
                                double sum_exp = 0.0;
                                for (size_t ic = 0; ic < n_cols; ++ic) {
                                    const float w_e = std::exp(sq[ic] - ms);
                                    sq[ic] = w_e;
                                    sum_exp += static_cast<double>(w_e);
                                }
                                const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
                                for (size_t ic = 0; ic < n_cols; ++ic) {
                                    const float p = sq[ic] * inv_sum;
                                    if (p == 0.0f) continue;
                                    axpy_f32(dptrs[qi], vb + ic * D_v, p, D_v);
                                }
                            }
                        }
                    }
                };
#ifdef CV84X6_ENABLE_BMLIB
                g_thread_pool().parallel_for(total_blocks, 1u, run_blocks);
#else
                g_thread_pool().parallel_for(total_blocks, (total_blocks >= 32u) ? 4u : 1u, run_blocks,
                                             detail::WorkerPool::host_workers());
#endif
                store_f32_to_tensor(node, out);
                return GGML_STATUS_SUCCESS;
            }
            const size_t total_work = B * n_hq * n_q;
            auto run_work = [&](size_t w_begin, size_t w_end) {
                std::vector<float> scores(n_cols);
                std::vector<size_t> active_ks;
                active_ks.reserve(n_cols);
                for (size_t wi = w_begin; wi < w_end; ++wi) {
                    const size_t iq = wi % n_q;
                    const size_t bh = wi / n_q;
                    const size_t b = bh / n_hq;
                    const size_t hq = bh % n_hq;
                    const size_t hkv = hq / gqa;
                    const size_t bk = b / rk3;
                    const size_t bv = b / rv3;
                    const float* __restrict__ qr = q.data() + ((b * n_hq + hq) * n_q + iq) * D;
                    const float* __restrict__ kb = k.data() + (bk * n_hkv + hkv) * n_kv * D;
                    const float* __restrict__ vb = v.data() + (bv * n_hkv + hkv) * n_kv * D_v;
                    const float* __restrict__ mr = has_mask
                                                       ? (mask.data() + (((b % m3) * m2 + (hq % m2)) * m1 + (iq % m1)) * m0)
                                                       : nullptr;
                    const int64_t* krows = has_kv_rows
                                               ? (kv_rows.data() + (b % kr1) * n_cols)
                                               : nullptr;
                    float* __restrict__ dst = out.data() + ((b * n_q + iq) * n_hq + hq) * D_v;

                    if (!has_mask && !has_kv_rows) {
                        float max_s = -std::numeric_limits<float>::infinity();
                        for (size_t ic = 0; ic < n_cols; ++ic) {
                            const float s = dot_f32(qr, kb + ic * D, D) * scale;
                            scores[ic] = s;
                            if (s > max_s) max_s = s;
                        }
                        if (!std::isfinite(max_s)) continue;
                        double sum_exp = 0.0;
                        for (size_t ic = 0; ic < n_cols; ++ic) {
                            const float w_e = std::exp(scores[ic] - max_s);
                            scores[ic] = w_e;
                            sum_exp += static_cast<double>(w_e);
                        }
                        const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
                        for (size_t ic = 0; ic < n_cols; ++ic) {
                            const float p = scores[ic] * inv_sum;
                            if (p == 0.0f) continue;
                            axpy_f32(dst, vb + ic * D_v, p, D_v);
                        }
                        continue;
                    }

                    float max_s = -std::numeric_limits<float>::infinity();
                    active_ks.clear();
                    for (size_t ic = 0; ic < n_cols; ++ic) {
                        const float mv = (mr && ic < m0) ? mr[ic] : 0.0f;
                        if (mr && (mv <= -1e8f || (std::isinf(mv) && mv < 0.0f))) continue;
                        const int64_t ik_i64 = krows ? krows[ic] : static_cast<int64_t>(ic);
                        if (ik_i64 < 0 || static_cast<size_t>(ik_i64) >= n_kv) continue;
                        const size_t ik = static_cast<size_t>(ik_i64);
                        const float s = dot_f32(qr, kb + ik * D, D) * scale + mv;
                        scores[active_ks.size()] = s;
                        active_ks.push_back(ik);
                        if (s > max_s) max_s = s;
                    }
                    if (active_ks.empty() || !std::isfinite(max_s)) continue;
                    double sum_exp = 0.0;
                    for (size_t j = 0; j < active_ks.size(); ++j) {
                        const float w_e = std::exp(scores[j] - max_s);
                        scores[j] = w_e;
                        sum_exp += static_cast<double>(w_e);
                    }
                    const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
                    for (size_t j = 0; j < active_ks.size(); ++j) {
                        const float p = scores[j] * inv_sum;
                        if (p == 0.0f) continue;
                        axpy_f32(dst, vb + active_ks[j] * D_v, p, D_v);
                    }
                }
            };
#ifdef CV84X6_ENABLE_BMLIB
            g_thread_pool().parallel_for(total_work, 1u, run_work);
#else
            g_thread_pool().parallel_for(total_work, (total_work >= 64u) ? 8u : 1u, run_work,
                                         detail::WorkerPool::host_workers());
#endif
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_SSM_CONV: {
            auto s0 = fetch_tensor_as_f32_flat(node->src[0]);
            auto w1 = fetch_tensor_as_f32_flat(node->src[1]);
            const int64_t nc = node->src[1]->ne[0];
            const int64_t ncs = node->src[0]->ne[0];
            const int64_t nr = node->src[0]->ne[1];
            const int64_t n_t = node->ne[1];
            const int64_t n_s = node->ne[2];
            std::vector<float> out(static_cast<size_t>(nr * n_t * n_s), 0.0f);
            for (int64_t i3 = 0; i3 < n_s; ++i3) {
                for (int64_t i2 = 0; i2 < n_t; ++i2) {
                    for (int64_t i1 = 0; i1 < nr; ++i1) {
                        float sumf = 0.0f;
                        const float* s_row = s0.data() + static_cast<size_t>((i3 * nr + i1) * ncs + i2);
                        const float* c_row = w1.data() + static_cast<size_t>(i1 * nc);
                        for (int64_t i0 = 0; i0 < nc; ++i0) {
                            sumf += s_row[i0] * c_row[i0];
                        }
                        out[static_cast<size_t>((i3 * n_t + i2) * nr + i1)] = sumf;
                    }
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_GATED_DELTA_NET: {
            if (!supports_gdn(node)) return unsupported_fallback(node);
            const ggml_tensor* src_q = node->src[0];
            const ggml_tensor* src_k = node->src[1];
            const ggml_tensor* src_v = node->src[2];
            const ggml_tensor* src_g = node->src[3];
            const ggml_tensor* src_beta = node->src[4];
            const ggml_tensor* src_state = node->src[5];
            const ggml_tensor* src_pk = node->src[6];
            const ggml_tensor* src_pv = node->src[7];
            const ggml_tensor* src_pgb = node->src[8];
            const ggml_tensor* src_n_rep = node->src[9];

            auto q_v = fetch_tensor_as_f32_flat(src_q);
            auto k_v = fetch_tensor_as_f32_flat(src_k);
            auto v_v = fetch_tensor_as_f32_flat(src_v);
            auto g_v = fetch_tensor_as_f32_flat(src_g);
            auto b_v = fetch_tensor_as_f32_flat(src_beta);
            auto st_v = fetch_tensor_as_f32_flat(src_state);

            const int64_t S_v = src_v->ne[0];
            const int64_t H = src_v->ne[1];
            const int64_t n_tokens = src_v->ne[2];
            const int64_t n_seqs = src_v->ne[3];
            const int64_t neq1 = src_q->ne[1];
            const int64_t nek1 = src_k->ne[1];
            const int64_t rq3 = std::max<int64_t>(1, n_seqs / std::max<int64_t>(1, src_q->ne[3]));
            const int64_t rk3 = std::max<int64_t>(1, n_seqs / std::max<int64_t>(1, src_k->ne[3]));
            const int64_t g_dim = src_g->ne[0];
            const bool kda = (g_dim == S_v);
            const int64_t K = std::max<int64_t>(1, op_param_i32(node, 0));
            const int64_t n_pend = src_pk ? op_param_i32(node, 1) : 0;
            const bool keep = src_pk != nullptr && op_param_i32(node, 2) != 0;

            std::vector<float> pk_v, pv_v, pgb_v;
            std::vector<int64_t> n_rep_v;
            if (src_pk && src_pv && src_pgb && src_n_rep) {
                pk_v = fetch_tensor_as_f32_flat(src_pk);
                pv_v = fetch_tensor_as_f32_flat(src_pv);
                pgb_v = fetch_tensor_as_f32_flat(src_pgb);
                n_rep_v = fetch_tensor_i64_flat(src_n_rep);
                for (int64_t count : n_rep_v) {
                    if (count < 0 || count > n_pend) return GGML_STATUS_FAILED;
                }
            }

            const size_t attn_elems = static_cast<size_t>(S_v * H * n_tokens * n_seqs);
            const size_t state_per_snap = static_cast<size_t>(S_v * S_v * H * n_seqs);
            const size_t total_out = static_cast<size_t>(ggml_nelements(node));
            std::vector<float> out(total_out, 0.0f);
            float* attn_out = out.data();
            float* state_out = out.data() + attn_elems;
            const float scale = 1.0f / std::sqrt(static_cast<float>(S_v));

            const size_t total_hs = static_cast<size_t>(n_seqs * H);
            auto run_hs = [&](size_t hs_begin, size_t hs_end) {
                std::vector<float> s_work(static_cast<size_t>(S_v * S_v));
                std::vector<float> delta(static_cast<size_t>(S_v));
                for (size_t ir = hs_begin; ir < hs_end; ++ir) {
                    const int64_t iv1 = static_cast<int64_t>(ir) % H;
                    const int64_t iv3 = static_cast<int64_t>(ir) / H;
                    const int64_t iq1 = iv1 % neq1;
                    const int64_t ik1 = iv1 % nek1;
                    const int64_t iq3 = iv3 / rq3;
                    const int64_t ik3 = iv3 / rk3;

                    const float* s_in = st_v.data() + static_cast<size_t>((iv3 * H + iv1) * S_v * S_v);
                    std::memcpy(s_work.data(), s_in, static_cast<size_t>(S_v * S_v) * sizeof(float));

                    auto step_state = [&](const float* k_d, const float* v_d, const float* g_d, float beta_val) {
                        if (kda) {
                            for (int64_t i = 0; i < S_v; ++i) delta[static_cast<size_t>(i)] = std::exp(g_d[i]);
                            for (int64_t j = 0; j < S_v; ++j) {
                                float* row = s_work.data() + static_cast<size_t>(j * S_v);
                                for (int64_t i = 0; i < S_v; ++i) row[i] *= delta[static_cast<size_t>(i)];
                            }
                        } else {
                            const float eg = std::exp(g_d[0]);
                            for (float& sv : s_work) sv *= eg;
                        }
                        for (int64_t j = 0; j < S_v; ++j) {
                            const float* row = s_work.data() + static_cast<size_t>(j * S_v);
                            float sum = 0.0f;
                            for (int64_t i = 0; i < S_v; ++i) sum += row[i] * k_d[i];
                            delta[static_cast<size_t>(j)] = (v_d[j] - sum) * beta_val;
                        }
                        for (int64_t j = 0; j < S_v; ++j) {
                            float* row = s_work.data() + static_cast<size_t>(j * S_v);
                            const float dj = delta[static_cast<size_t>(j)];
                            for (int64_t i = 0; i < S_v; ++i) row[i] += dj * k_d[i];
                        }
                    };

                    if (src_pk && !n_rep_v.empty()) {
                        const int64_t n_r = n_rep_v[static_cast<size_t>(iv3)];
                        const int64_t pk_t = src_pk->ne[2];
                        const int64_t pv_t = src_pv->ne[2];
                        const int64_t pgb_t = src_pgb->ne[2];
                        const int64_t pgb_d = src_pgb->ne[0];
                        for (int64_t t = 0; t < n_r; ++t) {
                            const float* kd = pk_v.data() + static_cast<size_t>(((iv3 * pk_t + t) * src_pk->ne[1] + ik1) * S_v);
                            const float* vd = pv_v.data() + static_cast<size_t>(((iv3 * pv_t + t) * H + iv1) * S_v);
                            const float* gd = pgb_v.data() + static_cast<size_t>(((iv3 * pgb_t + t) * H + iv1) * pgb_d);
                            const float bv = pgb_v[static_cast<size_t>(((iv3 * pgb_t + (n_pend + t)) * H + iv1) * pgb_d)];
                            step_state(kd, vd, gd, bv);
                        }
                        if (keep) {
                            std::memcpy(state_out + static_cast<size_t>((iv3 * H + iv1) * S_v * S_v),
                                        s_work.data(), static_cast<size_t>(S_v * S_v) * sizeof(float));
                        }
                    }

                    for (int64_t t = 0; t < n_tokens; ++t) {
                        const float* q_d = q_v.data() + static_cast<size_t>(((iq3 * n_tokens + t) * neq1 + iq1) * S_v);
                        const float* k_d = k_v.data() + static_cast<size_t>(((ik3 * n_tokens + t) * nek1 + ik1) * S_v);
                        const float* v_d = v_v.data() + static_cast<size_t>(((iv3 * n_tokens + t) * H + iv1) * S_v);
                        const float* g_d = g_v.data() + static_cast<size_t>(((iv3 * n_tokens + t) * H + iv1) * g_dim);
                        const float beta_val = b_v[static_cast<size_t>((iv3 * n_tokens + t) * H + iv1)];
                        step_state(k_d, v_d, g_d, beta_val);

                        float* ao = attn_out + static_cast<size_t>(((iv3 * n_tokens + t) * H + iv1) * S_v);
                        for (int64_t j = 0; j < S_v; ++j) {
                            const float* row = s_work.data() + static_cast<size_t>(j * S_v);
                            float sum = 0.0f;
                            for (int64_t i = 0; i < S_v; ++i) sum += row[i] * q_d[i];
                            ao[j] = sum * scale;
                        }
                        if (K > 1) {
                            const int64_t target_slot = n_tokens - 1 - t;
                            if (target_slot >= 0 && target_slot < K) {
                                std::memcpy(state_out + static_cast<size_t>(target_slot) * state_per_snap +
                                                static_cast<size_t>((iv3 * H + iv1) * S_v * S_v),
                                            s_work.data(), static_cast<size_t>(S_v * S_v) * sizeof(float));
                            }
                        }
                    }
                    if (K == 1 && !keep) {
                        std::memcpy(state_out + static_cast<size_t>((iv3 * H + iv1) * S_v * S_v),
                                    s_work.data(), static_cast<size_t>(S_v * S_v) * sizeof(float));
                    }
                }
            };
            g_thread_pool().parallel_for(total_hs, 1u, run_hs);
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_MUL_MAT_ID: {
            auto w = fetch_tensor_as_f32_flat(node->src[0]); // [K, N, E]
            auto x = fetch_tensor_as_f32_flat(node->src[1]); // [K, n_exp_in, M]
            const auto ids = fetch_tensor_i64_flat(node->src[2]);
            const size_t K = static_cast<size_t>(node->src[0]->ne[0]);
            const size_t N = static_cast<size_t>(node->src[0]->ne[1]);
            const size_t E = static_cast<size_t>(node->src[0]->ne[2]);
            const size_t top_k = static_cast<size_t>(node->ne[1]);
            const size_t M = static_cast<size_t>(node->ne[2]);
            const size_t x_ne1 = static_cast<size_t>(node->src[1]->ne[1]);
            std::vector<float> out(M * top_k * N, 0.0f);
            for (size_t m = 0; m < M; ++m) {
                for (size_t s = 0; s < top_k; ++s) {
                    const int64_t eid = ids[m * top_k + s];
                    // GGML reserves -1 for a skipped expert. Its output row stays zero.
                    if (eid == -1) continue;
                    if (eid < 0 || static_cast<size_t>(eid) >= E) return GGML_STATUS_FAILED;
                    const float* we = w.data() + static_cast<size_t>(eid) * N * K;
                    const size_t xs = s % x_ne1;
                    const float* xm = x.data() + (m * x_ne1 + xs) * K;
                    float* ym = out.data() + (m * top_k + s) * N;
                    for (size_t n = 0; n < N; ++n) {
                        const float* wn = we + n * K;
                        double acc = 0.0;
                        for (size_t k = 0; k < K; ++k) acc += static_cast<double>(xm[k]) * wn[k];
                        ym[n] = static_cast<float>(acc);
                    }
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

#if !defined(CV84X6_ENABLE_BMLIB) && GGML_BACKEND_API_VERSION < 4
        case GGML_OP_SLEEP: {
            const int32_t sleep_us = op_param_i32(node, 0);
            if (sleep_us > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
            }
            return GGML_STATUS_SUCCESS;
        }
#endif

        default:
            return unsupported_fallback(node);
    }
}

// Count the work actually completed by the CPU once, regardless of which
// planner selected it. Views and scheduler delays perform no computation.
ggml_status execute_fallback_node(BackendStats& stats, const ggml_tensor* node) {
    // ggml_build_forward_order/select may retain inactive branches whose
    // inputs are uninitialized. Match the CPU scheduler before reading them.
    if (node && !(node->flags & GGML_TENSOR_FLAG_COMPUTE)) return GGML_STATUS_SUCCESS;
#ifdef CV84X6_ENABLE_BMLIB
    if (node && (node->op == GGML_OP_CONT || node->op == GGML_OP_DUP || node->op == GGML_OP_CPY) &&
        supports_copy(node) && cv84x6_buffer_cpy_tensor(node->buffer, node->src[0], const_cast<ggml_tensor*>(node))) {
        return GGML_STATUS_SUCCESS; // Device-to-device copy, no CPU execution.
    }
#endif
    const auto status = execute_single_op_fallback(node);
    if (status == GGML_STATUS_SUCCESS && node && !ggml_is_empty(node) &&
        node->op != GGML_OP_NONE && node->op != GGML_OP_VIEW && node->op != GGML_OP_RESHAPE &&
        node->op != GGML_OP_PERMUTE && node->op != GGML_OP_TRANSPOSE
#if GGML_BACKEND_API_VERSION < 4
        && node->op != GGML_OP_SLEEP
#endif
    ) {
        ++stats.cpu_fallback_ops;
    }
    return status;
}

// ============================================================================
// Super-Fused 4-Core NPU Execution for MatchedLlmGraph & MatchedVitGraph
// ============================================================================

#ifdef CV84X6_ENABLE_BMLIB

static detail::DecodeRows compact_decode_rows(const BackendContext& ctx, uint32_t batch,
                                              uint32_t streams, uint32_t max_seq, uint32_t cols,
                                              bool mapped, uint32_t slices, bool shifted) {
    if (streams != 1 || !cols ||
        (batch == 1 && !shifted && (!mapped || !detail::displaced_slice(ctx.host_kv_rows_buf.data(), cols))) ||
        env_flag("CV84X6_NO_COMPACT_KV")) return {};
    return detail::DecodeRows::make(batch, max_seq, ctx.host_kidxs_buf.data(),
                                    ctx.host_mask_f16.data(), cols,
                                    mapped ? ctx.host_kv_rows_buf.data() : nullptr, slices);
}

uint32_t choose_kv_bucket(uint32_t max_pos_plus_1, uint32_t max_seq, bool is_prefill = false) {
    uint32_t need = std::max<uint32_t>(64u, align_up(max_pos_plus_1, 64u));
    if (is_prefill) {
        // Fine-grained 256-aligned prefill KV buckets eliminate 25-33% wasted masked attention
        // (e.g. chunk at pos 1024..1535 runs at kv=1536 instead of 2048!).
        uint32_t b = (need <= 64u) ? 64u : (need <= 128u) ? 128u : align_up(need, 256u);
        return std::min(b, align_up(max_seq, 64u));
    }
    // Power-of-2 buckets for decode (minimizes JIT bucket churn during token-by-token generation!)
    uint32_t b = 64u;
    while (b < need && b < 4096u) b *= 2u;
    if (b < need) b = align_up(need, 512u);
    return std::min(b, align_up(max_seq, 64u));
}

uint32_t choose_prefill_chunk(const MatchedLlmGraph& g) {
    // Structural chunk selection:
    // - Hybrid GDN graphs (O(M) linear attention + state load/store amortization) prefer 512-token chunks.
    // - Pure Full-Attention graphs (O(M * kv) quadratic attention + LMEM tm=256 fit) run faster at 256-token chunks!
    bool has_gdn = false;
    for (const auto& l : g.layers) {
        if (l.is_gdn) { has_gdn = true; break; }
    }
    const uint32_t cap = has_gdn ? 512u : 256u;
    return std::min<uint32_t>(g.M, cap);
}

// Disjoint hardware tag tables for multi-sequence Continuous Batching (Tags 4..29)
// Fixed tags: 4=ActNeuron, 9=Weights, 10=RopeMask, 12=LogitsOut, 14=GdnConv, 15=GdnRec, 16=GdnConvW
constexpr uint8_t kMultiKvReadTags[GqaAttentionConfig::kMaxTagStreams]  = {5, 6, 7, 8, 11, 13, 17, 18};
constexpr uint8_t kMultiKvWriteTags[GqaAttentionConfig::kMaxTagStreams] = {22, 23, 24, 25, 26, 27, 28, 29};

struct LlmPlanExecConfig {
    uint32_t M = 1;
    uint32_t kv_bucket = 64;
    uint32_t max_seq = 2048;
    bool fuse_head = false;
    uint32_t fa_n_streams = 1;
    bool fa_per_token_kv_write = false;
    bool fa_per_stream_kv_read = false;
    uint32_t index_streams = 0;
    std::vector<KvWriteRun> fa_kv_write_runs;
    bool fa_causal_suffix = false;
    bool share_recurrent_runs = false;
    uint32_t gdn_n_seqs = 1;
    uint64_t gdn_conv_slot_stride = 0;
    uint64_t gdn_rec_slot_stride = 0;
    // Native rs_replay GDN speculative rollback config
    bool gdn_is_replay = false;
    bool gdn_replay_keep = false;
    uint32_t gdn_replay_n_pend = 0;
    uint32_t gdn_replay_n_rep[GqaAttentionConfig::kMaxTagStreams] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t gdn_spk_slot_stride = 0;
    uint64_t gdn_spv_slot_stride = 0;
    uint64_t gdn_spgb_slot_stride = 0;
};

// With several live slots the scheduler may split a short prompt around
// someone else's decode. Select by capacity, not by the number of active
// slots in this particular graph. A late arrival can have a graph of its own.
static bool consistent_short_gdn(const MatchedLlmGraph& g) {
    if (std::getenv("CV84X6_GDN_SERIAL_SHORT")) return env_flag("CV84X6_GDN_SERIAL_SHORT");
    // A pooled embedding has no interleaved decode. Increasing slot
    // capacity must not change a 9..32 token request from WY to recurrent
    // evaluation, which rounds its state after each token.
    if (g.embedding_output) return false;
    for (const auto& l : g.layers) {
        if (l.is_gdn)
            return !l.gdn_is_replay && l.gdn_ssm_states_all && l.gdn_ssm_states_all->ne[1] > 1;
    }
    return false;
}

// Compile and upload an N-layer plan, including the optional output head.
CachedLlmPlan build_llm_plan(BackendContext& ctx,
                             BareRuntime& rt,
                             const MatchedLlmGraph& g,
                             const LlmPlanExecConfig& pcfg,
                             const std::vector<uint64_t>& gdn_conv4_layer_offs,
                             const std::vector<uint64_t>& gdn_conv_w_offs_in_wbuf_or_rel,
                             bool& out_need_gdn_conv_w_ext_tag) {
    out_need_gdn_conv_w_ext_tag = false;
    const uint32_t M = pcfg.M;
    const uint32_t kv_bucket = pcfg.kv_bucket;
    const uint32_t max_seq = pcfg.max_seq;
    const bool fuse_head = pcfg.fuse_head;

    CachedLlmPlan plan;
    // Inspect dimensions across layers
    uint32_t max_ffn = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0;
    uint32_t gdn_nk = 0, gdn_nv = 0, gdn_hd = 0;
    bool any_attn_gate = false;
    bool any_sep_attn_gate = false;
    for (const auto& l : g.layers) {
        max_ffn = std::max(max_ffn, l.ffn_size);
        if (l.is_gdn) {
            gdn_nk = l.gdn_num_k_heads;
            gdn_nv = l.gdn_num_v_heads;
            gdn_hd = l.gdn_head_dim;
        } else {
            n_heads = l.n_heads;
            n_kv_heads = l.n_kv_heads;
            head_dim = l.head_dim;
            any_attn_gate |= l.attn_output_gate;
            any_sep_attn_gate |= (l.attn_output_gate && l.attn_gate_w != nullptr);
        }
    }

    // Fused SwiGLU dequantizes gate/up in local memory. Native BF16
    // projections need separate output tensors for the pointwise stage.
    const bool fused_swiglu = ctx.opt_fused_swiglu &&
            std::all_of(g.layers.begin(), g.layers.end(), [](const auto& l) {
                return l.w_gate && l.w_up && ggml_is_quantized(l.w_gate->type) &&
                       ggml_is_quantized(l.w_up->type);
            });
    const bool alloc_gate_up = !fused_swiglu;
    NeuronLayout nlayout = plan_neuron_layout(M, g.hidden_size, max_ffn,
                                              n_heads ? n_heads : 16u,
                                              n_kv_heads ? n_kv_heads : 4u,
                                              head_dim ? head_dim : 128u,
                                              any_attn_gate,
                                              gdn_nk, gdn_nv, gdn_hd,
                                              alloc_gate_up,
                                              any_sep_attn_gate);
    uint32_t rotary_dim = head_dim ? head_dim : 128u;
    for (const auto& l : g.layers) {
        if (!l.is_gdn && l.rope.n_dims > 0) {
            rotary_dim = static_cast<uint32_t>(l.rope.n_dims);
            break;
        }
    }
    RopeMaskLayout rlayout = plan_rope_mask_layout(M, rotary_dim, kv_bucket, pcfg.fa_causal_suffix, pcfg.index_streams);

    // Compile each distinct shape once. A later pass binds tensor addresses
    // while copying the per-core streams straight into their final allocation.
    auto& cache = M == pcfg.gdn_n_seqs ? ctx.recurrent_decode : ctx.recurrent_prefill;
    const bool long_chunk = pcfg.share_recurrent_runs && M >= 256 && !fuse_head && pcfg.gdn_n_seqs == 1 &&
                            !pcfg.fa_per_token_kv_write && !pcfg.fa_per_stream_kv_read &&
                            pcfg.fa_n_streams == 1 && pcfg.fa_kv_write_runs.empty();
    const bool per_layer = long_chunk && !env_flag("CV84X6_NO_DENSE_LAYER_REBASE");
    const bool split_fa = per_layer && !env_flag("CV84X6_NO_FA_PARTS");
    const bool split_ffn = split_fa && !env_flag("CV84X6_NO_FFN_PARTS");
    RecurrentTemplates::Key owner{g.structural_hash, M, pcfg.gdn_n_seqs,
        pcfg.gdn_conv_slot_stride, pcfg.gdn_rec_slot_stride, nlayout.total_bytes,
        nlayout.attn_out, nlayout.gdn_qkv, pcfg.gdn_is_replay, pcfg.gdn_replay_keep, pcfg.gdn_replay_n_pend,
        pcfg.gdn_spk_slot_stride, pcfg.gdn_spv_slot_stride, pcfg.gdn_spgb_slot_stride};
    std::copy_n(pcfg.gdn_replay_n_rep, GqaAttentionConfig::kMaxTagStreams, owner.begin() + 14);
    const bool use_cache = (gdn_nk || split_fa) && (!pcfg.gdn_is_replay || (long_chunk && !env_flag("CV84X6_NO_REPLAY_CACHE")));
    std::vector<std::shared_ptr<DenseLayerTemplate>> pending;
    std::vector<std::shared_ptr<const DenseLayerTemplate>> recurrent;
    auto get_template = [&](const TransformerLayerConfig& cfg, LayerPart part,
                            bool invariant) -> const MultiCoreCmdBuffer* {
        if (invariant && use_cache && owner == cache.owner) {
            for (const auto& t : cache.layers) {
                if (t->matches(cfg, part)) {
                    if (std::find(recurrent.begin(), recurrent.end(), t) == recurrent.end())
                        recurrent.push_back(t);
                    return &t->code;
                }
            }
        }
        for (const auto& t : pending) {
            if (t->matches(cfg, part)) return &t->code;
        }
        auto t = std::make_shared<DenseLayerTemplate>();
        t->cfg = cfg;
        t->part = part;
        pending.push_back(t);
        if (invariant && use_cache) recurrent.push_back(t);
        return &t->code;
    };
    std::vector<detail::LayerBindings> bindings;
    std::vector<bool> invariant;
    std::vector<const MultiCoreCmdBuffer*> cmd_ptrs;
    const size_t max_parts = g.layers.size() * (split_ffn ? 4u : split_fa ? 3u : 1u);
    bindings.reserve(max_parts);
    invariant.reserve(max_parts);
    cmd_ptrs.reserve(max_parts + (fuse_head ? 1u : 0u));

    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    BufferContext* kv_buf = nullptr;
    BufferContext* rec_buf = nullptr;
    for (const auto& l : g.layers) {
        if (!l.is_gdn && !kv_buf) kv_buf = find_buffer(l.k_cache->buffer);
        if (l.is_gdn && !rec_buf) rec_buf = find_buffer(l.gdn_ssm_states_all->buffer);
    }

    size_t gdn_idx = 0;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        detail::LayerBindings layer;
        LayerQuantSpec qs;
        qs.is_gdn = l.is_gdn;
        LayerWeightOffsets woff;
        woff.attn_norm_w = wbuf0->offset_of(l.attn_norm_w);
        woff.ffn_norm_w = wbuf0->offset_of(l.ffn_norm_w);

        BufferContext* tmp_b = nullptr;
        RepackedTensorInfo mi;
        auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq, uint32_t& bits,
                          uint16_t& sym_zp, LayerPatchSlot slot) {
            if (t && t->buffer == g.layers.front().attn_norm_w->buffer &&
                (t->type == GGML_TYPE_BF16 ||
                 (t->type == GGML_TYPE_F16 && g.has_output_norm && !g.has_lm_head))) {
                ow = wbuf0->offset_of(t);
                if (t->type == GGML_TYPE_F16) {
                    auto& parts = plan.half_projections;
                    const uint64_t dest = parts.empty() ? 0 : parts.back().end();
                    parts.push_back({ow, dest, uint32_t(t->ne[1]), uint32_t(t->ne[0])});
                    ow = dest;
                    qs.half_pair_slots |= uint64_t(1) << slot;
                }
                oq = 0;
                bits = 16u;
                sym_zp = 0;
                return;
            }
            if (!resolve_weight_meta(t, tmp_b, mi)) {
                throw std::runtime_error("cv84x6-ggml: missing repacked weight meta");
            }
            ow = mi.w_offset;
            oq = mi.q_offset;
            bits = mi.weight_bits;
            sym_zp = mi.sym_zp_bf16;
            qs.group_size = mi.group_size;
        };

        bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp, kSlotGateProj);
        bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp, kSlotUpProj);
        bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp, kSlotDownProj);

        TransformerLayerConfig tcfg;
        tcfg.M = M;
        tcfg.kv_bucket = kv_bucket;
        tcfg.max_seq = max_seq;
        tcfg.hidden_size = g.hidden_size;
        tcfg.ffn_size = l.ffn_size;
        tcfg.n_heads = n_heads ? n_heads : 16u;
        tcfg.n_kv_heads = n_kv_heads ? n_kv_heads : 4u;
        tcfg.head_dim = head_dim ? head_dim : 128u;
        tcfg.rotary_dim = rotary_dim;
        tcfg.rms_eps = l.attn_norm_eps;
        tcfg.is_gdn = l.is_gdn;
        tcfg.gdn_chunkwise_wy = true;
        tcfg.gdn_serial_short = l.is_gdn && consistent_short_gdn(g);
        tcfg.gdn_num_k_heads = l.gdn_num_k_heads;
        tcfg.gdn_num_v_heads = l.gdn_num_v_heads;
        tcfg.gdn_head_dim = l.gdn_head_dim;
        tcfg.gdn_conv_kernel = l.gdn_conv_kernel;
        tcfg.fa_n_streams = pcfg.fa_n_streams;
        tcfg.fa_per_token_kv_write = pcfg.fa_per_token_kv_write;
        tcfg.fa_per_stream_kv_read = pcfg.fa_per_stream_kv_read;
        for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            tcfg.fa_kv_read_tags[s] = pcfg.fa_per_stream_kv_read ? kMultiKvReadTags[s] : kTagKvKRead;
            tcfg.fa_kv_write_tags[s] = pcfg.fa_per_token_kv_write ? kMultiKvWriteTags[s] : kTagKvKWrite;
        }
        tcfg.fa_kv_write_runs = pcfg.fa_kv_write_runs;
        tcfg.fa_causal_suffix = pcfg.fa_causal_suffix;
        tcfg.gdn_n_seqs = pcfg.gdn_n_seqs;
        tcfg.gdn_conv_slot_stride = pcfg.gdn_conv_slot_stride;
        tcfg.gdn_rec_slot_stride = pcfg.gdn_rec_slot_stride;
        tcfg.gdn_rec_state_bf16 = !env_flag("CV84X6_GDN_FP32_STATE");
        tcfg.gdn_is_replay = pcfg.gdn_is_replay;
        tcfg.gdn_replay_keep = pcfg.gdn_replay_keep;
        tcfg.gdn_replay_n_pend = pcfg.gdn_replay_n_pend;
        for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            tcfg.gdn_replay_n_rep[s] = pcfg.gdn_replay_n_rep[s];
        }
        tcfg.gdn_spk_slot_stride = pcfg.gdn_spk_slot_stride;
        tcfg.gdn_spv_slot_stride = pcfg.gdn_spv_slot_stride;
        tcfg.gdn_spgb_slot_stride = pcfg.gdn_spgb_slot_stride;
        tcfg.use_multi_proj = ctx.opt_multi_proj;
        tcfg.use_fused_swiglu = fused_swiglu;
        tcfg.use_fused_res_norm = ctx.opt_fused_res_norm;
        tcfg.use_k_outer_resident_y = ctx.opt_k_outer;
        tcfg.ffn_glu_act = l.ffn_glu_act;
        tcfg.has_attn_post_norm = (l.attn_post_norm_w != nullptr);
        tcfg.has_ffn_post_norm = (l.ffn_post_norm_w != nullptr);
        tcfg.has_out_scale = (l.out_scale != nullptr);
        if (l.attn_post_norm_w) woff.attn_post_norm_w = wbuf0->offset_of(l.attn_post_norm_w);
        if (l.ffn_post_norm_w) woff.ffn_post_norm_w = wbuf0->offset_of(l.ffn_post_norm_w);
        if (l.out_scale) woff.out_scale = wbuf0->offset_of(l.out_scale);
        const bool any_post_ffn_op = std::any_of(g.layers.begin(), g.layers.end(), [](const auto& xl) {
            return xl.ffn_post_norm_w != nullptr || xl.out_scale != nullptr || xl.has_gated_ple;
        });
        const bool do_interlayer = ctx.opt_interlayer_fusion && ctx.opt_fused_res_norm && !any_post_ffn_op;
        const bool fuse_head_active = fuse_head && g.has_output_norm && g.has_lm_head;
        const bool is_last_layer = (i + 1u == g.layers.size());
        tcfg.skip_start_barrier = do_interlayer && (i > 0u);
        tcfg.fuse_input_res_norm = do_interlayer && (i > 0u);
        tcfg.skip_end_residual = do_interlayer && (!is_last_layer || fuse_head_active);
        tcfg.neuron = nlayout;
        tcfg.rope_mask = rlayout;

        if (l.is_gdn) {
            bind_q(l.gdn_wqkv, woff.qkv_w, woff.qkv_q, qs.qkv_bits, qs.qkv_sym_zp, kSlotGdnQkvProj);
            bind_q(l.gdn_wz, woff.z_w, woff.z_q, qs.z_bits, qs.z_sym_zp, kSlotGdnZProj);
            bind_q(l.gdn_walpha, woff.alpha_w, woff.alpha_q, qs.alpha_bits, qs.alpha_sym_zp, kSlotGdnAlphaProj);
            bind_q(l.gdn_wbeta, woff.beta_w, woff.beta_q, qs.beta_bits, qs.beta_sym_zp, kSlotGdnBetaProj);
            bind_q(l.gdn_wout, woff.ssm_out_w, woff.ssm_out_q, qs.ssm_out_bits, qs.ssm_out_sym_zp, kSlotGdnOutProj);
            woff.neg_a = wbuf0->offset_of(l.gdn_ssm_a);
            woff.dt_bias = wbuf0->offset_of(l.gdn_dt_bias);
            woff.ssm_norm_w = wbuf0->offset_of(l.gdn_ssm_norm);

            uint64_t conv_w_dev = ensure_gdn_conv_w_transposed_addr(wbuf0, l.gdn_conv_w, rt);
            (void)conv_w_dev;
            woff.conv_w = 0;

            tcfg.quant = qs;
            uint64_t conv_st_off = pcfg.gdn_is_replay ? rec_buf->offset_of(l.gdn_conv_states_all)
                                                      : gdn_conv4_layer_offs[gdn_idx];
            uint64_t rec_st_off = rec_buf->offset_of(l.gdn_ssm_states_all);
            layer = detail::LayerBindings::recurrent(woff, conv_st_off, rec_st_off);
            if (pcfg.gdn_is_replay) {
                layer.set(PatchRole::Custom, kTagGdnSpk,
                                rec_buf->offset_of(l.gdn_spk), kSlotGdnSpk);
                layer.set(PatchRole::Custom, kTagGdnSpv,
                                rec_buf->offset_of(l.gdn_spv), kSlotGdnSpv);
                layer.set(PatchRole::Custom, kTagGdnSpgb,
                                rec_buf->offset_of(l.gdn_spgb), kSlotGdnSpgb);
            }
            layer.set(PatchRole::Weight, /*tag=*/16u,
                            gdn_conv_w_offs_in_wbuf_or_rel[gdn_idx], kSlotGdnConvW);
            out_need_gdn_conv_w_ext_tag = true;
            ++gdn_idx;
        } else {
            bind_q(l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp, kSlotQProj);
            if (l.attn_output_gate && l.attn_gate_w != nullptr) {
                bind_q(l.attn_gate_w, woff.attn_gate_w, woff.attn_gate_q,
                       qs.attn_gate_bits, qs.attn_gate_sym_zp, kSlotAttnGateProj);
                if (l.attn_gate_b) woff.attn_gate_b = wbuf0->offset_of(l.attn_gate_b);
            }
            bind_q(l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.k_sym_zp, kSlotKProj);
            if (!l.k_eq_v) {
                bind_q(l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.v_sym_zp, kSlotVProj);
            }
            bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp, kSlotOProj);
            if (l.q_norm_w) woff.q_norm_w = wbuf0->offset_of(l.q_norm_w);
            if (l.k_norm_w) woff.k_norm_w = wbuf0->offset_of(l.k_norm_w);
            if (l.wq_b) woff.q_b = wbuf0->offset_of(l.wq_b);
            if (l.wk_b) woff.k_b = wbuf0->offset_of(l.wk_b);
            if (l.wv_b) woff.v_b = wbuf0->offset_of(l.wv_b);
            if (l.wo_b) woff.o_b = wbuf0->offset_of(l.wo_b);

            tcfg.has_qk_norm = (l.q_norm_w != nullptr);
            tcfg.has_full_qk_norm = l.has_full_qk_norm;
            tcfg.has_v_norm = l.has_v_norm;
            tcfg.v_norm_eps = l.v_norm_eps;
            tcfg.k_eq_v = l.k_eq_v;
            tcfg.attn_output_gate = l.attn_output_gate;
            tcfg.attn_output_gate_separate = (l.attn_output_gate && l.attn_gate_w != nullptr);
            tcfg.has_attn_gate_bias = (l.attn_gate_b != nullptr);
            tcfg.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
            tcfg.attn_scale = l.attn_scale;
            tcfg.has_q_bias = (l.wq_b != nullptr);
            tcfg.has_k_bias = (l.wk_b != nullptr);
            tcfg.has_v_bias = (l.wv_b != nullptr);
            tcfg.has_o_bias = (l.wo_b != nullptr);
            tcfg.quant = qs;

            uint64_t kv_k_off = kv_buf->offset_of(l.k_cache);
            uint64_t kv_v_off = kv_buf->offset_of(l.v_cache);
            layer = detail::LayerBindings::attention(woff, kv_k_off, kv_v_off);
        }

        if (qs.half_pair_slots)
            layer.use_weight_tag(qs.half_pair_slots, kTagLogitsOut);
        auto append = [&](LayerPart part) {
            const bool fixed = l.is_gdn || (part != LayerPart::Whole && part != LayerPart::Attention);
            cmd_ptrs.push_back(get_template(tcfg, part, fixed));
            bindings.push_back(layer);
            invariant.push_back(fixed);
        };
        if (split_fa && !l.is_gdn) {
            append(LayerPart::Qkv);
            append(LayerPart::Attention);
            append(split_ffn ? LayerPart::OutputNorm : LayerPart::Output);
        } else {
            append(split_ffn ? LayerPart::Recurrent : LayerPart::Whole);
        }
        if (split_ffn) append(LayerPart::Ffn);
    }

    g_thread_pool().parallel_for(pending.size(), 1, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            auto& t = *pending[i];
            t.code = detail::jit_layer_part_4core(t.cfg, t.part, rt.num_cores(), rt.core_start());
            if (per_layer || t.cfg.is_gdn) t.used = detail::LayerBindings::usage(t.code);
        }
    });

    MultiCoreCmdBuffer head_cmd(rt.topology());
    if (fuse_head && g.has_output_norm && g.has_lm_head) {
        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
            throw std::runtime_error("cv84x6-ggml: missing lm_head repacked meta");
        }
        OutputHeadConfig hc;
        hc.M = M;
        hc.hidden_size = g.hidden_size;
        hc.vocab_size = g.vocab_size;
        hc.lm_head_bits = hmeta.weight_bits;
        hc.group_size = hmeta.group_size;
        hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
        hc.rms_eps = g.output_norm_eps;
        hc.has_output_bias = (g.lm_head_b != nullptr);
        hc.tag_input = kTagActNeuron;
        hc.offset_input = nlayout.hidden;
        hc.tag_norm_tmp = kTagActNeuron;
        hc.offset_norm_tmp = nlayout.norm;
        const bool any_post_ffn_op_h = std::any_of(g.layers.begin(), g.layers.end(), [](const auto& xl) {
            return xl.ffn_post_norm_w != nullptr || xl.out_scale != nullptr || xl.has_gated_ple;
        });
        if (ctx.opt_interlayer_fusion && ctx.opt_fused_res_norm && !any_post_ffn_op_h) {
            hc.skip_start_barrier = true;
            hc.fuse_input_res_norm = true;
            hc.offset_res_b = nlayout.proj_tmp;
        }
        hc.tag_head_weights = kTagLayerWeights;
        hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
        hc.offset_lm_head_w = hmeta.w_offset;
        hc.offset_lm_head_q = hmeta.q_offset;
        if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
        hc.tag_logits = kTagLogitsOut;
        hc.offset_logits = 0;
        hc.logit_softcap = g.logit_softcap;
        head_cmd = jit_output_head_4core(hc, rt.num_cores(), rt.core_start());
        cmd_ptrs.push_back(&head_cmd);
    }

    auto upload = [&](const auto& groups, size_t offset) {
        return detail::StaticProgram::upload_groups(
            rt, groups, ctx.opt_mmap_ion, g_thread_pool(),
            [&](size_t i, const CoreCmdStream& core, uint8_t* gdma) {
                if (offset + i < bindings.size()) bindings[offset + i].apply(core, gdma);
            });
    };
    std::vector<RecurrentRun> next;
    if (per_layer) {
        // Reuse a single immutable image only when every live displacement
        // agrees, including norms, scale planes, KV and pending replay state.
        std::vector<RecurrentRun> attention;
        size_t unique = 0, bytes = 0;
        for (size_t i = 0; i < cmd_ptrs.size(); ++i) {
            const auto* code = cmd_ptrs[i];
            auto bind_relative = [&](const auto& layers) {
                for (const auto& t : layers) {
                    if (&t->code != code) continue;
                    plan.layer_bases.push_back(bindings[i].rebase(t->used));
                    return true;
                }
                return false;
            };
            if (!bind_relative(pending) && !bind_relative(recurrent))
                throw std::logic_error("unbound prefill template");
            const auto match = [&](const auto& r) {
                return r.code.size() == 1 && r.code[0] == code && r.bindings[0] == bindings[i];
            };
            auto& current = invariant[i] ? next : attention;
            const auto hit = std::find_if(current.begin(), current.end(), match);
            if (hit != current.end()) {
                plan.runs.push_back(hit->image);
                continue;
            }
            RecurrentRun run{{code}, {bindings[i]}, nullptr};
            if (invariant[i] && owner == cache.owner) {
                const auto prev = std::find_if(cache.runs.begin(), cache.runs.end(), match);
                if (prev != cache.runs.end()) run.image = prev->image;
            }
            if (!run.image) {
                run.image = std::make_shared<detail::StaticProgram>(upload(run.code, i));
                ++unique;
                bytes += run.image->storage.size();
            }
            plan.runs.push_back(run.image);
            current.push_back(std::move(run));
        }
        if (ctx.profile) {
            std::fprintf(stderr, "[cv84x6-dense-plan] M=%u kv=%u new=%zu reused=%zu bytes=%zu\n",
                         M, kv_bucket, unique, cmd_ptrs.size() - unique, bytes);
        }
    } else if (use_cache && pcfg.share_recurrent_runs && !fuse_head && M >= 256 &&
        pcfg.gdn_n_seqs == 1 && !env_flag("CV84X6_NO_GDN_RUN_CACHE")) {
        // Previous templates live until comparison and upload have succeeded.
        for (size_t first = 0, end; first < g.layers.size(); first = end) {
            const bool is_gdn = g.layers[first].is_gdn;
            end = first + 1;
            while (end < g.layers.size() && g.layers[end].is_gdn == is_gdn) ++end;
            std::vector<const MultiCoreCmdBuffer*> groups(cmd_ptrs.begin() + first, cmd_ptrs.begin() + end);
            if (!is_gdn) {
                plan.runs.push_back(std::make_shared<detail::StaticProgram>(upload(groups, first)));
                continue;
            }
            RecurrentRun run;
            run.code = std::move(groups);
            run.bindings.assign(bindings.begin() + first, bindings.begin() + end);
            if (owner == cache.owner && next.size() < cache.runs.size()) {
                const auto& prev = cache.runs[next.size()];
                if (prev.code == run.code && prev.bindings == run.bindings) run.image = prev.image;
            }
            if (!run.image) run.image = std::make_shared<detail::StaticProgram>(upload(run.code, first));
            plan.runs.push_back(run.image);
            next.push_back(std::move(run));
        }
    } else {
        plan.cmd = upload(cmd_ptrs, 0);
    }
    if (use_cache) {
        cache.runs = std::move(next);
        cache.layers = std::move(recurrent);
        cache.owner = owner;
    }
    plan.neuron_layout = nlayout;
    plan.rope_layout = rlayout;
    plan.chunk_M = M;
    plan.kv_bucket = kv_bucket;
    plan.includes_head = fuse_head && g.has_output_norm && g.has_lm_head;
    plan.n_groups = static_cast<uint32_t>(cmd_ptrs.size());
    return plan;
}

// ============================================================================
// Super-Fused 4-Core Sparse MoE Execution (Decode Layer-Shifted Tag-Shift +
// Prefill Bucketed Sparse MUL_MAT_ID)
// ============================================================================

struct ResolvedMoeWeights {
    uint64_t gate_w = 0, gate_q = 0, stride_gate = 0;
    uint64_t up_w = 0, up_q = 0, stride_up = 0;
    uint64_t down_w = 0, down_q = 0, stride_down = 0;
    uint32_t gate_bits = 4, up_bits = 4, down_bits = 4, group_size = 32;
    uint16_t gate_sym_zp = 0, up_sym_zp = 0, down_sym_zp = 0;
    MoeSlicedWeightLayout gate_sliced;
    MoeSlicedWeightLayout up_sliced;
    MoeSlicedWeightLayout down_sliced;
    bool has_shared = false, has_shared_gate = false;
    uint64_t sh_gate_w = 0, sh_gate_q = 0;
    uint64_t sh_up_w = 0, sh_up_q = 0;
    uint64_t sh_down_w = 0, sh_down_q = 0;
    uint64_t sh_gate_inp = 0;
    bool sh_gate_bf16 = false;
    uint32_t sh_gate_bits = 8, sh_up_bits = 8, sh_down_bits = 8;
    uint16_t sh_gate_sym_zp = 0, sh_up_sym_zp = 0, sh_down_sym_zp = 0;
};

bool resolve_moe_layer_weights(const MatchedLlmLayer& l,
                               BufferContext* wbuf0,
                               ResolvedMoeWeights& out) {
    out = ResolvedMoeWeights{};
    // All projections are addressed relative to one weight tag. Resolve
    // their offsets under one lock without copying the packed metadata.
    std::lock_guard<std::mutex> lock(wbuf0->mu);
    auto lookup = [&](const ggml_tensor* t) -> const RepackedTensorInfo* {
        if (!t || t->buffer != l.attn_norm_w->buffer) return nullptr;
        auto it = wbuf0->repacked_map.find(wbuf0->offset_of(t));
        return it == wbuf0->repacked_map.end() ? nullptr : &it->second;
    };
    const auto* dm = lookup(l.moe.down_exps_w);
    if (!dm) return false;
    out.down_w = dm->w_offset;
    out.down_q = dm->q_offset;
    out.stride_down = dm->expert_stride;
    out.down_bits = dm->weight_bits;
    out.down_sym_zp = dm->sym_zp_bf16;
    out.down_sliced = dm->moe_sliced;
    out.group_size = dm->group_size;

    if (l.moe.gate_up_exps_w != nullptr) {
        const auto* gum = lookup(l.moe.gate_up_exps_w);
        if (!gum || gum->group_size != dm->group_size) return false;
        if (gum->weight_bits == 5u || gum->weight_bits == 6u) return false; // split-plane merged unsupported
        const uint32_t p0 = (gum->weight_bits == 8u) ? gum->K : (gum->K / 2u);
        const uint32_t ng = gum->K / gum->group_size;
        const uint64_t q_eb = (gum->sym_zp_bf16 != 0) ? 2ULL : 4ULL;
        out.gate_w = gum->w_offset;
        out.gate_q = gum->q_offset;
        out.stride_gate = gum->expert_stride;
        out.up_w = gum->w_offset + static_cast<uint64_t>(l.moe.ffn_exp_size) * p0;
        out.up_q = gum->q_offset + static_cast<uint64_t>(l.moe.ffn_exp_size) * ng * q_eb;
        out.stride_up = gum->expert_stride;
        out.gate_bits = gum->weight_bits;
        out.up_bits = gum->weight_bits;
        out.gate_sym_zp = gum->sym_zp_bf16;
        out.up_sym_zp = gum->sym_zp_bf16;
        if (gum->moe_sliced.enabled() && (gum->moe_sliced.n_slices % 2u) == 0 &&
            ((gum->moe_sliced.n_slices / 2u) % kCoreNum) == 0) {
            const uint32_t half_s = gum->moe_sliced.n_slices / 2u;
            out.gate_sliced = gum->moe_sliced;
            out.gate_sliced.n_slices = half_s;
            out.up_sliced = gum->moe_sliced;
            out.up_sliced.n_slices = half_s;
            out.up_sliced.w0_base += static_cast<uint64_t>(half_s) * gum->moe_sliced.w0_slice_stride;
            if (gum->moe_sliced.p1_kb > 0) {
                out.up_sliced.w1_base += static_cast<uint64_t>(half_s) * gum->moe_sliced.w1_slice_stride;
            }
            out.up_sliced.q_base += static_cast<uint64_t>(half_s) * gum->moe_sliced.q_slice_stride;
        }
    } else {
        const auto* gm = lookup(l.moe.gate_exps_w);
        const auto* um = lookup(l.moe.up_exps_w);
        if (!gm || gm->group_size != dm->group_size || !um || um->group_size != dm->group_size) return false;
        out.gate_w = gm->w_offset;
        out.gate_q = gm->q_offset;
        out.stride_gate = gm->expert_stride;
        out.gate_bits = gm->weight_bits;
        out.gate_sym_zp = gm->sym_zp_bf16;
        out.gate_sliced = gm->moe_sliced;
        out.up_w = um->w_offset;
        out.up_q = um->q_offset;
        out.stride_up = um->expert_stride;
        out.up_bits = um->weight_bits;
        out.up_sym_zp = um->sym_zp_bf16;
        out.up_sliced = um->moe_sliced;
    }

    if (l.moe.has_shared_expert) {
        const auto* sgm = lookup(l.moe.shexp_gate_w);
        const auto* sum = lookup(l.moe.shexp_up_w);
        const auto* sdm = lookup(l.moe.shexp_down_w);
        if (!sgm || !sum || !sdm || sgm->group_size != dm->group_size ||
            sum->group_size != dm->group_size || sdm->group_size != dm->group_size) return false;
        out.has_shared = true;
        out.sh_gate_w = sgm->w_offset;
        out.sh_gate_q = sgm->q_offset;
        out.sh_gate_bits = sgm->weight_bits;
        out.sh_gate_sym_zp = sgm->sym_zp_bf16;
        out.sh_up_w = sum->w_offset;
        out.sh_up_q = sum->q_offset;
        out.sh_up_bits = sum->weight_bits;
        out.sh_up_sym_zp = sum->sym_zp_bf16;
        out.sh_down_w = sdm->w_offset;
        out.sh_down_q = sdm->q_offset;
        out.sh_down_bits = sdm->weight_bits;
        out.sh_down_sym_zp = sdm->sym_zp_bf16;
        if (l.moe.shexp_gate_inp_w != nullptr) {
            if (l.moe.shexp_gate_inp_w->buffer != l.attn_norm_w->buffer) return false;
            out.has_shared_gate = true;
            out.sh_gate_bf16 = l.moe.shexp_gate_inp_w->type == GGML_TYPE_BF16;
            out.sh_gate_inp = wbuf0->offset_of(l.moe.shexp_gate_inp_w);
        }
    }
    return true;
}

// Pack all layers' transposed GDN conv_w + BF16-converted F32/F16/BF16 alpha/beta/router weights
// into ONE contiguous ION buffer (Tag 13) cached once per model!
const MoeAuxPack& ensure_moe_aux_pack(BufferContext* wbuf0,
                                      BareRuntime& rt,
                                      const MatchedLlmGraph& g) {
    const uint64_t key = 0x4D4F454100000000ULL ^ g.structural_hash;
    {
        std::lock_guard<std::mutex> lk(wbuf0->mu);
        auto it = wbuf0->moe_aux_packs.find(key);
        if (it != wbuf0->moe_aux_packs.end()) {
            return it->second;
        }
    }

    auto is_float_w = [](const ggml_tensor* t) {
        return t && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16);
    };

    std::vector<MoeAuxLayerOffsets> lay_offs(g.layers.size());
    size_t total_bytes = 0;
    auto reserve = [&](size_t bytes) -> uint64_t {
        uint64_t off = total_bytes;
        total_bytes += align_up_sz(bytes, 4096u);
        return off;
    };

    uint32_t max_experts = 0;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        auto& o = lay_offs[i];
        if (l.is_gdn) {
            const uint32_t conv_dim = static_cast<uint32_t>(l.gdn_conv_w->ne[1]);
            o.gdn_conv_w_off = reserve(4ULL * conv_dim * sizeof(float));
            if (l.gdn_wbeta_alpha == nullptr) {
                if (is_float_w(l.gdn_walpha)) {
                    o.gdn_alpha_is_bf16 = true;
                    o.gdn_alpha_bf16_off = reserve(static_cast<size_t>(l.gdn_walpha->ne[0]) *
                                                   static_cast<size_t>(l.gdn_walpha->ne[1]) * sizeof(uint16_t));
                }
                if (is_float_w(l.gdn_wbeta)) {
                    o.gdn_beta_is_bf16 = true;
                    o.gdn_beta_bf16_off = reserve(static_cast<size_t>(l.gdn_wbeta->ne[0]) *
                                                  static_cast<size_t>(l.gdn_wbeta->ne[1]) * sizeof(uint16_t));
                }
            }
        }
        if (l.ple.active && l.ple.ple_conv1d != nullptr) {
            const size_t hc_dim = static_cast<size_t>(g.hc_mult) * g.hidden_size;
            o.ple_conv_w_off = reserve(static_cast<size_t>(l.ple.conv_kernel) * hc_dim * sizeof(float));
        }
        if (l.is_moe) {
            max_experts = std::max(max_experts, l.moe.n_experts);
            if (is_float_w(l.moe.gate_inp_w)) {
                o.router_is_bf16 = true;
                o.router_w_bf16_off = reserve(static_cast<size_t>(l.moe.gate_inp_w->ne[0]) *
                                              static_cast<size_t>(l.moe.gate_inp_w->ne[1]) * sizeof(uint16_t));
            }
            if (l.moe.exp_probs_b != nullptr) {
                o.has_exp_probs_b = true;
                o.exp_probs_b_off = reserve(static_cast<size_t>(l.moe.n_experts) * sizeof(float));
            }
        }
    }
    const uint64_t iota_off = (max_experts > 0) ? reserve(static_cast<size_t>(max_experts) * sizeof(uint32_t)) : 0ULL;

    IonBuffer aux_ion = rt.alloc_ion(std::max<size_t>(total_bytes, 4096u));
    if (max_experts > 0) {
        std::vector<uint32_t> iota(max_experts);
        for (uint32_t e = 0; e < max_experts; ++e) iota[e] = e;
        aux_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), static_cast<size_t>(iota_off));
    }
    std::vector<uint16_t> bf_tmp;
    auto upload_float_as_bf16 = [&](const ggml_tensor* t, uint64_t dst_off) {
        auto f32 = fetch_tensor_as_f32_flat(t);
        bf_tmp.resize(f32.size());
        f32_to_bf16_vec(f32.data(), bf_tmp.data(), f32.size());
        aux_ion.upload(bf_tmp.data(), bf_tmp.size() * sizeof(uint16_t), static_cast<size_t>(dst_off));
    };

    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        auto& o = lay_offs[i];
        if (l.is_gdn) {
            const uint32_t conv_dim = static_cast<uint32_t>(l.gdn_conv_w->ne[1]);
            std::vector<float> raw(4ULL * conv_dim);
            std::vector<float> tmaj(4ULL * conv_dim);
            wbuf0->read_raw(wbuf0->offset_of(l.gdn_conv_w), raw.data(), raw.size() * sizeof(float));
            for (uint32_t c = 0; c < conv_dim; ++c) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    tmaj[static_cast<size_t>(k) * conv_dim + c] = raw[static_cast<size_t>(c) * 4u + k];
                }
            }
            aux_ion.upload(tmaj.data(), tmaj.size() * sizeof(float), static_cast<size_t>(o.gdn_conv_w_off));
            if (o.gdn_alpha_is_bf16) upload_float_as_bf16(l.gdn_walpha, o.gdn_alpha_bf16_off);
            if (o.gdn_beta_is_bf16) upload_float_as_bf16(l.gdn_wbeta, o.gdn_beta_bf16_off);
        }
        if (l.ple.active && l.ple.ple_conv1d != nullptr) {
            const uint32_t K = l.ple.conv_kernel;
            const size_t hc_dim = static_cast<size_t>(g.hc_mult) * g.hidden_size;
            auto raw = fetch_tensor_as_f32_flat(l.ple.ple_conv1d);
            std::vector<float> tmaj(static_cast<size_t>(K) * hc_dim, 0.0f);
            for (size_t c = 0; c < hc_dim; ++c) {
                for (uint32_t k = 0; k < K; ++k) {
                    const size_t src_idx = c * K + k;
                    if (src_idx < raw.size()) {
                        tmaj[static_cast<size_t>(k) * hc_dim + c] = raw[src_idx];
                    }
                }
            }
            aux_ion.upload(tmaj.data(), tmaj.size() * sizeof(float), static_cast<size_t>(o.ple_conv_w_off));
        }
        if (l.is_moe) {
            if (o.router_is_bf16) upload_float_as_bf16(l.moe.gate_inp_w, o.router_w_bf16_off);
            if (l.moe.exp_probs_b != nullptr) {
                o.exp_probs_b_host = fetch_tensor_as_f32_flat(l.moe.exp_probs_b);
                if (o.exp_probs_b_host.size() < l.moe.n_experts ||
                    !std::all_of(o.exp_probs_b_host.begin(), o.exp_probs_b_host.end(),
                                 [](float v) { return std::isfinite(v); })) {
                    throw std::domain_error("invalid MoE router bias");
                }
                if (o.has_exp_probs_b) {
                    aux_ion.upload(o.exp_probs_b_host.data(),
                                   static_cast<size_t>(l.moe.n_experts) * sizeof(float),
                                   static_cast<size_t>(o.exp_probs_b_off));
                }
            }
        }
    }

    MoeAuxPack pack;
    pack.aux_ion = std::move(aux_ion);
    pack.iota_u32_off = iota_off;
    pack.max_experts = max_experts;
    pack.layers = std::move(lay_offs);
    std::lock_guard<std::mutex> lk(wbuf0->mu);
    auto [it, ins] = wbuf0->moe_aux_packs.try_emplace(key, std::move(pack));
    return it->second;
}

// Keep the KV rows distinct from router (11), aux (13) and GDN (14,15) even in a single launch.
constexpr uint8_t kMoeMultiKvReadTags[GqaAttentionConfig::kMaxTagStreams]  = {5, 6, 7, 8, 16, 17, 18, 19};
constexpr uint8_t kMoeMultiKvWriteTags[GqaAttentionConfig::kMaxTagStreams] = {22, 23, 24, 25, 26, 27, 28, 29};

MoeDecodeMode parse_moe_decode_mode() {
    const char* v = std::getenv("CV84X6_MOE_DECODE_MODE");
    if (!v || v[0] == '\0') return MoeDecodeMode::ZeroBubble;
    if (std::strcmp(v, "ep") == 0 || std::strcmp(v, "expert_parallel") == 0) {
        return MoeDecodeMode::ExpertParallel;
    }
    if (std::strcmp(v, "legacy") == 0) {
        return MoeDecodeMode::Legacy;
    }
    return MoeDecodeMode::ZeroBubble;
}

// One permutation describes the gather into expert-major order, the
// inverse permutation and the FP32 weights are token-major per output term.
void upload_moe_routes(BackendContext& ctx, const MoeRouteResult& route, uint64_t base,
                       const MoeScratchLayout& layout, MoeFfnPrefillConfig& pc) {
    const uint32_t M = route.M, K = route.top_k;
    const size_t bytes = static_cast<size_t>(M) * K * sizeof(float);
    const bool mapped = ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped();
    const bool gather = mapped && M >= 8u && !env_flag("CV84X6_MOE_NO_INDEX_GATHER");
    const bool scatter = mapped && M >= 8u && !env_flag("CV84X6_MOE_NO_INDEX_SCATTER");
    auto* mem = mapped ? static_cast<uint8_t*>(ctx.neuron_ion.map()) + base : nullptr;
    std::vector<float> host;
    if (!mapped) host.resize(static_cast<size_t>(M) * K);
    auto* weights = mapped ? reinterpret_cast<float*>(mem + layout.routing_w_t) : host.data();
    auto* rows = scatter ? reinterpret_cast<uint32_t*>(mem + layout.scatter_t) : nullptr;
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t m = 0; m < M; ++m) {
            const size_t out = static_cast<size_t>(k) * M + m;
            const size_t in = static_cast<size_t>(m) * K + k;
            weights[out] = route.expert_weights[in];
            if (rows) rows[out] = route.scatter_pos[in];
        }
    }
    pc.offset_routing_w_t = base + layout.routing_w_t;
    if (gather) {
        std::memcpy(mem + layout.gather_tok, route.gather_tok.data(), bytes);
        pc.offset_gather_tok = base + layout.gather_tok;
        pc.direct_gather = M >= 64 && pc.hidden_size <= UINT16_MAX && pc.hidden_size % (kEuBytes / 2) == 0 &&
                           !env_flag("CV84X6_MOE_NO_DIRECT_INPUT");
    }
    if (scatter) pc.offset_scatter_t = base + layout.scatter_t;
    if (mapped) {
        const size_t last = scatter ? layout.scatter_t : (gather ? layout.gather_tok : layout.routing_w_t);
        ctx.neuron_ion.flush(pc.offset_routing_w_t, last - layout.routing_w_t + bytes);
    } else {
        ctx.neuron_ion.upload(host.data(), bytes, pc.offset_routing_w_t);
    }
}

// Shared experts use the same weight planes and scratch addresses for
// batched decode, ordinary prefill and HC/QSA graphs.
MoeFfnPrefillConfig shared_expert_config(const MatchedLlmGraph& g, size_t i,
                                         const ResolvedMoeWeights& mw, uint32_t rows,
                                         const NeuronLayout& nlayout,
                                         const MoeScratchLayout& mscratch) {
    const uint64_t moe_base = nlayout.total_bytes;
    const auto& l = g.layers[i];
    MoeFfnPrefillConfig sc;
    sc.M = rows;
    sc.hidden_size = g.hidden_size;
    sc.ffn_exp_size = l.moe.ffn_exp_size;
    sc.group_size = mw.group_size;
    sc.tag_weights = kTagLayerWeights;
    sc.has_shared_expert = true;
    sc.has_shared_gate = mw.has_shared_gate;
    sc.ffn_shexp_size = l.moe.ffn_shexp_size;
    sc.shexp_gate_bits = mw.sh_gate_bits;
    sc.shexp_up_bits = mw.sh_up_bits;
    sc.shexp_down_bits = mw.sh_down_bits;
    sc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
    sc.shexp_up_sym_zp = mw.sh_up_sym_zp;
    sc.shexp_down_sym_zp = mw.sh_down_sym_zp;
    sc.offset_shexp_gate_w = mw.sh_gate_w;
    sc.offset_shexp_gate_q = mw.sh_gate_q;
    sc.offset_shexp_up_w = mw.sh_up_w;
    sc.offset_shexp_up_q = mw.sh_up_q;
    sc.offset_shexp_down_w = mw.sh_down_w;
    sc.offset_shexp_down_q = mw.sh_down_q;
    sc.offset_shexp_gate_inp = mw.sh_gate_inp;
    sc.shared_gate_bf16 = mw.sh_gate_bf16;
    sc.tag_act = kTagActNeuron;
    sc.offset_norm_x = nlayout.norm;
    sc.offset_shexp_swiglu = moe_base + mscratch.shexp_swiglu;
    sc.offset_shexp_out = moe_base + mscratch.shexp_out;
    sc.offset_shexp_gate_f = moe_base + mscratch.shexp_gate_f;
    sc.emit_start_barrier = false;
    sc.emit_end_barrier = true;
    return sc;
}

struct MoeAttnCbParams {
    // A verify batch can have M KV writes but just one recurrent sequence.
    std::array<uint32_t, GqaAttentionConfig::kMaxTagStreams> accepted{};
    bool keep = false;
    uint64_t replay_key = 0;
    uint32_t index_streams = 0;
    uint32_t fa_n_streams = 1;
    bool fa_per_stream_kv_read = false;
    bool fa_per_token_kv_write = false;
    std::vector<KvWriteRun> fa_kv_write_runs;
    bool fa_causal_suffix = false;
    uint32_t gdn_n_seqs = 1;
    uint64_t gdn_conv_slot_stride = 0;
    uint64_t gdn_rec_slot_stride = 0;
    bool skip_start_barrier = false;
};

// Helper: populate TransformerLayerConfig for a MoE layer's Attention + ResNorm stage
void fill_moe_attn_layer_cfg(const BackendContext& ctx,
                             const MatchedLlmGraph& g,
                             size_t i,
                             uint32_t M,
                             uint32_t kv_bucket,
                             uint32_t max_seq,
                             uint32_t n_heads,
                             uint32_t n_kv_heads,
                             uint32_t head_dim,
                             uint32_t rotary_dim,
                             const NeuronLayout& nlayout,
                             const RopeMaskLayout& rlayout,
                             BufferContext* wbuf0,
                             BufferContext* kv_buf,
                             BufferContext* rec_buf,
                             const MoeAuxPack& aux,
                             uint64_t gdn_conv4_layer_off,
                             const MoeAttnCbParams& cb,
                             TransformerLayerConfig& tcfg) {
    const auto& l = g.layers[i];
    const auto& ao = aux.layers[i];
    LayerQuantSpec qs;
    qs.is_gdn = l.is_gdn;
    LayerWeightOffsets woff;
    woff.attn_norm_w = wbuf0->offset_of(l.attn_norm_w);
    woff.ffn_norm_w = wbuf0->offset_of(l.ffn_norm_w);

    BufferContext* tmp_b = nullptr;
    RepackedTensorInfo mi;
    auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq, uint32_t& bits, uint16_t& sym_zp) {
        if (t && t->type == GGML_TYPE_BF16) {
            ow = wbuf0->offset_of(t);
            oq = 0;
            bits = 16u;
            sym_zp = 0;
            return;
        }
        if (!resolve_weight_meta(t, tmp_b, mi)) {
            throw std::runtime_error("cv84x6-ggml-moe: missing repacked weight meta");
        }
        ow = mi.w_offset;
        oq = mi.q_offset;
        bits = mi.weight_bits;
        sym_zp = mi.sym_zp_bf16;
        qs.group_size = mi.group_size;
    };

    tcfg = TransformerLayerConfig{};
    tcfg.M = M;
    tcfg.kv_bucket = kv_bucket;
    tcfg.max_seq = max_seq;
    tcfg.hidden_size = g.hidden_size;
    tcfg.ffn_size = l.ffn_size;
    tcfg.n_heads = n_heads ? n_heads : 16u;
    tcfg.n_kv_heads = n_kv_heads ? n_kv_heads : 4u;
    tcfg.head_dim = head_dim ? head_dim : 128u;
    tcfg.rotary_dim = rotary_dim;
    tcfg.rms_eps = l.attn_norm_eps;
    tcfg.is_gdn = l.is_gdn;
    tcfg.gdn_chunkwise_wy = true;
    tcfg.gdn_serial_short = l.is_gdn && consistent_short_gdn(g);
    tcfg.gdn_num_k_heads = l.gdn_num_k_heads;
    tcfg.gdn_num_v_heads = l.gdn_num_v_heads;
    tcfg.gdn_head_dim = l.gdn_head_dim;
    tcfg.gdn_conv_kernel = l.gdn_conv_kernel;
    tcfg.gdn_alpha_is_bf16 = ao.gdn_alpha_is_bf16;
    tcfg.gdn_beta_is_bf16 = ao.gdn_beta_is_bf16;
    tcfg.gdn_aux_bf16_tag = 13u;
    tcfg.gdn_n_seqs = cb.gdn_n_seqs;
    tcfg.gdn_conv_slot_stride = cb.gdn_conv_slot_stride;
    tcfg.gdn_rec_slot_stride = cb.gdn_rec_slot_stride;
    tcfg.gdn_rec_state_bf16 = !env_flag("CV84X6_GDN_FP32_STATE");
    tcfg.fa_n_streams = cb.fa_n_streams;
    tcfg.fa_per_stream_kv_read = cb.fa_per_stream_kv_read;
    tcfg.fa_per_token_kv_write = cb.fa_per_token_kv_write;
    tcfg.fa_kv_write_runs = cb.fa_kv_write_runs;
    tcfg.fa_causal_suffix = cb.fa_causal_suffix;
    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
        tcfg.fa_kv_read_tags[s] = cb.fa_per_stream_kv_read ? kMoeMultiKvReadTags[s] : kTagKvKRead;
        tcfg.fa_kv_write_tags[s] = cb.fa_per_token_kv_write ? kMoeMultiKvWriteTags[s] : kTagKvKWrite;
    }
    tcfg.skip_start_barrier = cb.skip_start_barrier;
    tcfg.use_multi_proj = ctx.opt_multi_proj;
    tcfg.use_fused_swiglu = ctx.opt_fused_swiglu;
    tcfg.use_fused_res_norm = ctx.opt_fused_res_norm;
    tcfg.use_k_outer_resident_y = ctx.opt_k_outer;
    tcfg.neuron = nlayout;
    tcfg.rope_mask = rlayout;

    if (l.is_gdn) {
        bind_q(l.gdn_wqkv, woff.qkv_w, woff.qkv_q, qs.qkv_bits, qs.qkv_sym_zp);
        bind_q(l.gdn_wz, woff.z_w, woff.z_q, qs.z_bits, qs.z_sym_zp);
        if (ao.gdn_alpha_is_bf16) {
            woff.alpha_w = ao.gdn_alpha_bf16_off;
        } else {
            bind_q(l.gdn_walpha, woff.alpha_w, woff.alpha_q, qs.alpha_bits, qs.alpha_sym_zp);
        }
        if (ao.gdn_beta_is_bf16) {
            woff.beta_w = ao.gdn_beta_bf16_off;
        } else {
            bind_q(l.gdn_wbeta, woff.beta_w, woff.beta_q, qs.beta_bits, qs.beta_sym_zp);
        }
        bind_q(l.gdn_wout, woff.ssm_out_w, woff.ssm_out_q, qs.ssm_out_bits, qs.ssm_out_sym_zp);
        woff.conv_w = 0; // Patched to Tag 13 + ao.gdn_conv_w_off after finalize (or direct when gdn_conv_w_tag=13)!
        woff.neg_a = wbuf0->offset_of(l.gdn_ssm_a);
        woff.dt_bias = wbuf0->offset_of(l.gdn_dt_bias);
        woff.ssm_norm_w = wbuf0->offset_of(l.gdn_ssm_norm);
        tcfg.gdn_conv_layer_offset = gdn_conv4_layer_off;
        tcfg.gdn_rec_layer_offset = rec_buf->offset_of(l.gdn_ssm_states_all);
        if (l.gdn_is_replay) {
            tcfg.gdn_is_replay = true;
            tcfg.gdn_replay_keep = cb.keep;
            tcfg.gdn_replay_n_pend = l.gdn_replay_n_pend;
            std::copy(cb.accepted.begin(), cb.accepted.end(), tcfg.gdn_replay_n_rep);
            tcfg.gdn_spk_slot_stride = l.gdn_spk->nb[1];
            tcfg.gdn_spv_slot_stride = l.gdn_spv->nb[1];
            tcfg.gdn_spgb_slot_stride = l.gdn_spgb->nb[1];
            tcfg.gdn_spk_layer_offset = rec_buf->offset_of(l.gdn_spk);
            tcfg.gdn_spv_layer_offset = rec_buf->offset_of(l.gdn_spv);
            tcfg.gdn_spgb_layer_offset = rec_buf->offset_of(l.gdn_spgb);
        }
    } else {
        bind_q(l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp);
        if (l.attn_output_gate && l.attn_gate_w != nullptr) {
            bind_q(l.attn_gate_w, woff.attn_gate_w, woff.attn_gate_q,
                   qs.attn_gate_bits, qs.attn_gate_sym_zp);
            if (l.attn_gate_b) woff.attn_gate_b = wbuf0->offset_of(l.attn_gate_b);
        }
        bind_q(l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.k_sym_zp);
        bind_q(l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.v_sym_zp);
        bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp);
        if (l.q_norm_w) woff.q_norm_w = wbuf0->offset_of(l.q_norm_w);
        if (l.k_norm_w) woff.k_norm_w = wbuf0->offset_of(l.k_norm_w);
        if (l.wq_b) woff.q_b = wbuf0->offset_of(l.wq_b);
        if (l.wk_b) woff.k_b = wbuf0->offset_of(l.wk_b);
        if (l.wv_b) woff.v_b = wbuf0->offset_of(l.wv_b);
        if (l.wo_b) woff.o_b = wbuf0->offset_of(l.wo_b);
        tcfg.has_qk_norm = (l.q_norm_w != nullptr);
        tcfg.has_full_qk_norm = l.has_full_qk_norm;
        tcfg.attn_output_gate = l.attn_output_gate;
        tcfg.attn_output_gate_separate = (l.attn_output_gate && l.attn_gate_w != nullptr);
        tcfg.has_attn_gate_bias = (l.attn_gate_b != nullptr);
        tcfg.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
        tcfg.attn_scale = l.attn_scale;
        tcfg.has_q_bias = (l.wq_b != nullptr);
        tcfg.has_k_bias = (l.wk_b != nullptr);
        tcfg.has_v_bias = (l.wv_b != nullptr);
        tcfg.has_o_bias = (l.wo_b != nullptr);
        tcfg.kv_k_layer_offset = kv_buf->offset_of(l.k_cache);
        tcfg.kv_v_layer_offset = kv_buf->offset_of(l.v_cache);
    }
    if (!l.is_moe) {
        bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp);
        bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp);
        bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp);
    }
    tcfg.quant = qs;
    tcfg.weights = woff;
}

MoeRouterConfig moe_router_config(const MatchedLlmGraph& g, size_t i, uint32_t M,
                                    const NeuronLayout& nlayout, const MoeAuxPack& aux) {
    const auto& l = g.layers[i];
    const auto& ao = aux.layers[i];
    MoeRouterConfig rc;
    rc.M = M;
    rc.hidden_size = g.hidden_size;
    rc.n_experts = l.moe.n_experts;
    rc.gating_func = l.moe.gating_func;
    rc.apply_gating_on_npu = (l.moe.gating_func == MoeGatingFunc::Softmax ||
                              l.moe.gating_func == MoeGatingFunc::Sigmoid);
    rc.tag_input = kTagActNeuron;
    rc.offset_input = nlayout.norm;
    rc.tag_output = 11u; // kTagRouterOut
    rc.offset_output = 0;
    if (ao.router_is_bf16) {
        rc.weight_is_quantized = false;
        rc.tag_weight = 13u;
        rc.offset_weight = ao.router_w_bf16_off;
    } else {
        BufferContext* tb = nullptr;
        RepackedTensorInfo rm;
        if (!resolve_weight_meta(l.moe.gate_inp_w, tb, rm)) {
            throw std::runtime_error("cv84x6-ggml-moe: missing router weight meta");
        }
        rc.weight_is_quantized = true;
        rc.weight_bits = rm.weight_bits;
        rc.group_size = rm.group_size;
        rc.sym_zp_bf16 = rm.sym_zp_bf16;
        rc.tag_weight = kTagLayerWeights;
        rc.tag_scale_zp = kTagLayerWeights;
        rc.offset_weight = rm.w_offset;
        rc.offset_scale_zp = rm.q_offset;
    }
    rc.emit_end_barrier = true;
    return rc;
}

MoeRouterTopKConfig make_router_topk(const MatchedLlmGraph& g, const MoeAuxPack& aux,
                                     size_t i, const NeuronLayout& nlayout) {
    const auto& moe = g.layers[i].moe;
    const auto src = moe_router_config(g, i, 1, nlayout, aux);
    MoeRouterTopKConfig r;
    r.hidden_size = src.hidden_size;
    r.n_experts = src.n_experts;
    r.top_k = moe.top_k;
    r.gating_func = src.gating_func;
    r.normalize_weights = moe.normalize_weights;
    r.norm_eps = moe.norm_eps;
    r.clamp_min = moe.clamp_min;
    r.weights_scale = moe.weights_scale;
    r.has_exp_probs_bias = aux.layers[i].has_exp_probs_b;
    r.compensated_norm = r.normalize_weights && !r.has_exp_probs_bias &&
        r.gating_func == MoeGatingFunc::Softmax && r.norm_eps == 0.0f &&
        r.clamp_min * r.n_experts <= 0.5f && consistent_short_gdn(g);
    r.tag_input = src.tag_input;
    r.offset_input = src.offset_input;
    r.weight_is_quantized = src.weight_is_quantized;
    r.weight_bits = src.weight_bits;
    r.group_size = src.group_size;
    r.sym_zp_bf16 = src.sym_zp_bf16;
    r.tag_weight = src.tag_weight;
    r.tag_scale_zp = src.tag_scale_zp;
    r.offset_weight = src.offset_weight;
    r.offset_scale_zp = src.offset_scale_zp;
    r.tag_aux = 13u;
    r.offset_iota_u32 = aux.iota_u32_off;
    r.offset_exp_probs_bias = aux.layers[i].exp_probs_b_off;
    return r;
}

MoeFfnOnChipDecodeConfig make_gather_ffn(const MatchedLlmGraph& g, size_t i,
                                         const ResolvedMoeWeights& mw, const NeuronLayout& nlayout,
                                         const MoeScratchLayout& mscratch, const MoeRouterTopKConfig& rtk,
                                         uint32_t p2_tn, bool fuse_residual) {
    const auto& l = g.layers[i];
    const uint64_t moe_base = nlayout.total_bytes;
    MoeFfnOnChipDecodeConfig omc;
    omc.hidden_size = g.hidden_size;
    omc.ffn_exp_size = l.moe.ffn_exp_size;
    omc.n_experts = l.moe.n_experts;
    omc.top_k = l.moe.top_k;
    omc.group_size = mw.group_size;
    omc.gate_bits = mw.gate_bits;
    omc.up_bits = mw.up_bits;
    omc.down_bits = mw.down_bits;
    omc.gate_sym_zp = mw.gate_sym_zp;
    omc.up_sym_zp = mw.up_sym_zp;
    omc.down_sym_zp = mw.down_sym_zp;
    omc.tag_weights = kTagLayerWeights;
    omc.gate_sliced = mw.gate_sliced;
    omc.up_sliced = mw.up_sliced;
    omc.down_sliced = mw.down_sliced;
    omc.tag_routing = kTagActNeuron;
    omc.has_shared_expert = mw.has_shared;
    omc.has_shared_gate = mw.has_shared_gate;
    omc.ffn_shexp_size = l.moe.ffn_shexp_size;
    omc.shexp_gate_bits = mw.sh_gate_bits;
    omc.shexp_up_bits = mw.sh_up_bits;
    omc.shexp_down_bits = mw.sh_down_bits;
    omc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
    omc.shexp_up_sym_zp = mw.sh_up_sym_zp;
    omc.shexp_down_sym_zp = mw.sh_down_sym_zp;
    omc.tag_shexp_weights = kTagLayerWeights;
    omc.offset_shexp_gate_w = mw.sh_gate_w;
    omc.offset_shexp_gate_q = mw.sh_gate_q;
    omc.offset_shexp_up_w = mw.sh_up_w;
    omc.offset_shexp_up_q = mw.sh_up_q;
    omc.offset_shexp_down_w = mw.sh_down_w;
    omc.offset_shexp_down_q = mw.sh_down_q;
    omc.offset_shexp_gate_inp = mw.sh_gate_inp;
    omc.shared_gate_bf16 = mw.sh_gate_bf16;
    omc.tag_act = kTagActNeuron;
    omc.offset_moe_swiglu = moe_base + mscratch.packed_swiglu;
    omc.offset_shexp_swiglu = moe_base + mscratch.shexp_swiglu;
    omc.fuse_residual_add = fuse_residual;
    omc.max_phase2_tn = p2_tn;
    omc.emit_start_barrier = false;
    omc.emit_end_barrier = true;
    omc.offset_top_idx_eu = rtk.offset_top_idx_eu;
    omc.offset_top_w_eu = rtk.offset_top_w_eu;
    omc.offset_norm_x = nlayout.norm;
    omc.offset_hidden = nlayout.hidden;
    return omc;
}

void check_route_guard(const MatchedLlmGraph& g, const float* guard,
                       size_t score_bytes, size_t guard_stride) {
    const auto finite = [](float v) { return std::isfinite(v); };
    for (const auto& layer : g.layers) {
        if (layer.is_moe) {
            const float* weights = guard + score_bytes / sizeof(float);
            if (!std::all_of(guard, guard + g.M * layer.moe.n_experts, finite) ||
                !std::all_of(weights, weights + g.M * layer.moe.top_k * (kEuBytes / sizeof(float)), finite)) {
                throw std::domain_error("non-finite on-chip MoE route");
            }
        }
        guard += guard_stride / sizeof(float);
    }
}

void emit_moe_layer_router_step(MultiCoreCmdBuffer& cmd,
                                const MatchedLlmGraph& g,
                                size_t i,
                                uint32_t M,
                                const NeuronLayout& nlayout,
                                const MoeAuxPack& aux,
                                uint16_t& msg) {
    MoeRouterConfig rc = moe_router_config(g, i, M, nlayout, aux);
    rc.barrier_msg_id = msg;
    msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
    emit_moe_router_4core(cmd, rc);
}

// Apply the same recurrent permutation to S, convolution history, optional
// replay tensors and the embedding convolution. The normal decode path with
// rows already in place allocates nothing and submits nothing.
static bool sync_recurrent_states(BackendContext& ctx, BareRuntime& rt, BufferContext& buf,
                                  const MatchedLlmGraph& g, const MatchedLlmLayer& first,
                                  uint32_t rows, uint64_t conv_pitch, bool replay,
                                  uint64_t ple_pitch = 0) {
    uint32_t count = 0;
    if (!first.gdn_rs_in_place && first.gdn_s_copy) {
        if (first.gdn_s_copy->ne[0] < 0 || first.gdn_s_copy->ne[0] > rows) return false;
        count = static_cast<uint32_t>(first.gdn_s_copy->ne[0]);
        ctx.host_scopy_buf.resize(count);
        if (count && !read_tensor_to_host(first.gdn_s_copy, ctx.host_scopy_buf.data(),
                                          size_t(count) * sizeof(int32_t))) return false;
    }
    if (!count && first.gdn_rs_zero < 0) {
        // Synthetic graphs without build_rs may start from cell zero.
        // A physical cell number never licenses clearing other live slots.
        if (!replay && !first.gdn_s_copy && rows == 1 && ctx.host_kidxs_buf[0] == 0) {
            buf.gdn_conv4_shadow.zero();
            if (ple_pitch) buf.ple_conv_shadow.zero();
        }
        return true;
    }
    const detail::RecurrentMove move(rows, first.gdn_rs_zero, first.gdn_rs_head,
                                    ctx.host_scopy_buf.data(), count);
    if (move.writes.empty()) return true;
    MultiCoreCmdBuffer cmd(rt.topology());
    cmd.emit_all_cores_barrier(0x18);
    const bool packed = !env_flag("CV84X6_GDN_FP32_STATE");
    auto tensor = [&](const ggml_tensor* t, bool half = false) {
        const uint64_t pitch = t->nb[1];
        move.emit(cmd, 4, buf.offset_of(t), buf.ion.size(), pitch, half ? pitch / 2 : pitch);
    };
    uint64_t conv_offset = 0;
    for (const auto& layer : g.layers) {
        if (!layer.is_gdn) continue;
        tensor(layer.gdn_ssm_states_all, packed);
        if (replay) {
            tensor(layer.gdn_conv_states_all);
            tensor(layer.gdn_spk);
            tensor(layer.gdn_spv);
            tensor(layer.gdn_spgb);
        } else {
            move.emit(cmd, 5, conv_offset, buf.gdn_conv4_shadow.size(), conv_pitch, conv_pitch);
            conv_offset += rows * conv_pitch;
        }
    }
    if (ple_pitch) move.emit(cmd, 6, 0, buf.ple_conv_shadow.size(), ple_pitch, ple_pitch);
    cmd.emit_all_cores_barrier(0x19);
    cmd.finalize();
    const auto program = detail::StaticProgram::upload(rt, cmd, ctx.opt_mmap_ion);
    MultiFullnetRequest req;
    req.inputs.push_back({buf.ion.device_addr(), make_tagged_addr(4, 0), 0});
    if (!replay) req.inputs.push_back({buf.gdn_conv4_shadow.device_addr(), make_tagged_addr(5, 0), 0});
    if (ple_pitch) req.inputs.push_back({buf.ple_conv_shadow.device_addr(), make_tagged_addr(6, 0), 0});
    program.fill_request(req);
    rt.launch_sync(req);
    ctx.stats.multi_fullnet_launches++;
    return true;
}

// Dense and routed blocks must own the same recurrent history, including
// partially accepted speculative steps. Addresses are rebound per graph.
// Layer offsets below are in recurrent-layer order, excluding FA layers.
struct RecurrentBatch {
    std::vector<uint64_t> gdn_conv4_layer_offs;
    uint64_t gdn_conv4_base = 0;
    uint32_t gdn_n_seqs = 1;
    uint32_t gdn_rs_head = 0;
    uint64_t gdn_conv4_slot_bytes = 0;
    uint64_t gdn_rec_slot_bytes = 0;
    bool gdn_is_replay = false;
    bool gdn_replay_keep = false;
    uint32_t gdn_replay_n_pend = 0;
    uint32_t gdn_replay_n_rep[GqaAttentionConfig::kMaxTagStreams] = {};
    uint64_t gdn_spk_slot_bytes = 0;
    uint64_t gdn_spv_slot_bytes = 0;
    uint64_t gdn_spgb_slot_bytes = 0;

    bool prepare(BackendContext& ctx, BareRuntime* rt, BufferContext* rec_buf,
                 const MatchedLlmGraph& g, const MatchedLlmLayer* first_gdn,
                 size_t n_gdn_layers, uint32_t gdn_conv_dim) {
        if (!n_gdn_layers) return true;
        if (!first_gdn || !rec_buf) return false;
        gdn_is_replay = first_gdn->gdn_is_replay;
        gdn_replay_keep = gdn_is_replay && first_gdn->gdn_replay_keep;
        gdn_replay_n_pend = gdn_is_replay ? first_gdn->gdn_replay_n_pend : 0u;
        gdn_n_seqs = first_gdn->gdn_n_seqs;
        gdn_rs_head = first_gdn->gdn_rs_head;
        const uint32_t gdn_n_rows = static_cast<uint32_t>(std::max<int64_t>(1, first_gdn->gdn_ssm_states_all->ne[1]));
        gdn_rec_slot_bytes = static_cast<uint64_t>(first_gdn->gdn_ssm_states_all->nb[1]);
        if (!gdn_n_seqs || gdn_n_seqs > gdn_n_rows || gdn_rs_head > gdn_n_rows - gdn_n_seqs) return false;

        if (gdn_is_replay) {
            if (!first_gdn->gdn_spk || !first_gdn->gdn_spv || !first_gdn->gdn_spgb || !first_gdn->gdn_rep_n) {
                return false;
            }
            if (gdn_n_seqs > GqaAttentionConfig::kMaxTagStreams) return false;
            ctx.host_rep_n_buf.resize(gdn_n_seqs);
            if (!read_tensor_to_host(first_gdn->gdn_rep_n, ctx.host_rep_n_buf.data(),
                                     gdn_n_seqs * sizeof(int32_t))) {
                return false;
            }
            for (uint32_t s = 0; s < gdn_n_seqs; ++s) {
                if (ctx.host_rep_n_buf[s] < 0 ||
                    static_cast<uint32_t>(ctx.host_rep_n_buf[s]) > gdn_replay_n_pend) {
                    return false;
                }
                gdn_replay_n_rep[s] = static_cast<uint32_t>(ctx.host_rep_n_buf[s]);
            }
            gdn_conv4_slot_bytes = static_cast<uint64_t>(first_gdn->gdn_conv_states_all->nb[1]);
            gdn_spk_slot_bytes = static_cast<uint64_t>(first_gdn->gdn_spk->nb[1]);
            gdn_spv_slot_bytes = static_cast<uint64_t>(first_gdn->gdn_spv->nb[1]);
            gdn_spgb_slot_bytes = static_cast<uint64_t>(first_gdn->gdn_spgb->nb[1]);
            gdn_conv4_base = rec_buf->base_addr;
            {
                std::lock_guard<std::mutex> lk(rec_buf->mu);
                if (ctx.opt_mmap_ion && !rec_buf->ion.is_mapped()) {
                    rec_buf->ion.map();
                }
                for (const auto& l : g.layers) {
                    if (!l.is_gdn) continue;
                    if (!l.gdn_is_replay || l.gdn_replay_keep != gdn_replay_keep ||
                        l.gdn_replay_n_pend != gdn_replay_n_pend || l.gdn_n_seqs != gdn_n_seqs ||
                        !l.gdn_spk || !l.gdn_spv || !l.gdn_spgb ||
                        l.gdn_spk->nb[1] != gdn_spk_slot_bytes || l.gdn_spv->nb[1] != gdn_spv_slot_bytes ||
                        l.gdn_spgb->nb[1] != gdn_spgb_slot_bytes) return false;
                    gdn_conv4_layer_offs.push_back(rec_buf->offset_of(l.gdn_conv_states_all));
                    if (!env_flag("CV84X6_GDN_FP32_STATE")) {
                        const uint64_t s_boff = rec_buf->offset_of(l.gdn_ssm_states_all);
                        if (rec_buf->gdn_rec_layouts.find(s_boff) == rec_buf->gdn_rec_layouts.end()) {
                            GdnRecTensorLayout grl;
                            grl.base_off = s_boff;
                            grl.r_row_bytes = gdn_rec_slot_bytes;
                            grl.end_off = s_boff + static_cast<uint64_t>(gdn_n_rows) * gdn_rec_slot_bytes;
                            grl.n_rows = gdn_n_rows;
                            rec_buf->gdn_rec_layouts[s_boff] = grl;
                        }
                    }
                }
            }
        } else {
            gdn_conv4_slot_bytes = align_up_sz(4ULL * gdn_conv_dim * sizeof(float), 4096u);
            const size_t per_layer_conv4 = static_cast<size_t>(gdn_n_rows) * gdn_conv4_slot_bytes;
            const size_t total_conv4 = n_gdn_layers * per_layer_conv4;

            std::lock_guard<std::mutex> lk(rec_buf->mu);
            if (ctx.opt_mmap_ion && !rec_buf->ion.is_mapped()) {
                rec_buf->ion.map();
            }
            if (!rec_buf->gdn_conv4_shadow.valid() || rec_buf->gdn_conv4_shadow.size() < total_conv4) {
                rec_buf->gdn_conv4_shadow = rt->alloc_ion(total_conv4);
                if (ctx.opt_mmap_ion) rec_buf->gdn_conv4_shadow.map();
                rec_buf->gdn_conv4_shadow.zero();
            } else if (ctx.opt_mmap_ion && !rec_buf->gdn_conv4_shadow.is_mapped()) {
                rec_buf->gdn_conv4_shadow.map();
            }
            gdn_conv4_base = rec_buf->gdn_conv4_shadow.device_addr();
            size_t gi = 0;
            for (const auto& l : g.layers) {
                if (l.is_gdn) {
                    uint64_t off = gi * per_layer_conv4;
                    gdn_conv4_layer_offs.push_back(off);
                    const uint64_t r_boff = rec_buf->offset_of(l.gdn_conv_states_all);
                    rec_buf->gdn_conv4_offsets[r_boff] = off;
                    if (rec_buf->gdn_conv_layouts.find(r_boff) == rec_buf->gdn_conv_layouts.end()) {
                        GdnConvTensorLayout gcl;
                        gcl.base_off = r_boff;
                        gcl.r_row_bytes = static_cast<uint64_t>(l.gdn_conv_states_all->nb[1]);
                        gcl.end_off = r_boff + static_cast<uint64_t>(gdn_n_rows) * gcl.r_row_bytes;
                        gcl.shadow_base_off = off;
                        gcl.shadow_slot_bytes = gdn_conv4_slot_bytes;
                        gcl.conv_dim = gdn_conv_dim;
                        gcl.n_rows = gdn_n_rows;
                        rec_buf->gdn_conv_layouts[r_boff] = gcl;
                    }
                    if (!env_flag("CV84X6_GDN_FP32_STATE")) {
                        const uint64_t s_boff = rec_buf->offset_of(l.gdn_ssm_states_all);
                        if (rec_buf->gdn_rec_layouts.find(s_boff) == rec_buf->gdn_rec_layouts.end()) {
                            GdnRecTensorLayout grl;
                            grl.base_off = s_boff;
                            grl.r_row_bytes = gdn_rec_slot_bytes;
                            grl.end_off = s_boff + static_cast<uint64_t>(gdn_n_rows) * gdn_rec_slot_bytes;
                            grl.n_rows = gdn_n_rows;
                            rec_buf->gdn_rec_layouts[s_boff] = grl;
                        }
                    }
                    ++gi;
                }
            }
        }

        if (!sync_recurrent_states(ctx, *rt, *rec_buf, g, *first_gdn, gdn_n_rows,
                                   gdn_conv4_slot_bytes, gdn_is_replay)) return false;
        return true;
    }

    void bind_pending(MultiFullnetRequest& req) const {
        if (!gdn_is_replay) return;
        auto bind = [&](uint8_t tag, uint64_t stride) {
            req.inputs.push_back({gdn_conv4_base + gdn_rs_head * stride, make_tagged_addr(tag, 0), 0});
        };
        bind(kTagGdnSpk, gdn_spk_slot_bytes);
        bind(kTagGdnSpv, gdn_spv_slot_bytes);
        bind(kTagGdnSpgb, gdn_spgb_slot_bytes);
    }
};

// The normalized target state is consumed by the draft even when the
// caller requests only a subset of logits. Scatter before cropping rows.
struct NextTokenRows {
    BackendContext& ctx;
    const MatchedLlmGraph& g;
    BufferContext* wbuf0;

    void attach_pending_logits(const ggml_tensor* lt, PendingLogitsEntry&& e) {
        if (!lt || !lt->buffer) return;
        auto* lb = find_buffer(lt->buffer);
        if (!lb) return;
        const uint64_t loff = lb->offset_of(lt);
        e.backend_ctx = &ctx;
        e.gen = ctx.pending_logits_gen;
        std::lock_guard<std::mutex> lk(lb->mu);
        lb->host_shadows.erase(loff);
        lb->pending_logits[loff] = std::move(e);
    }

    // Helper: scatter FP32 normed hidden rows [n_rows, hidden_size] to h_nextn_dev and/or h_nextn_tensor
    void scatter_h_nextn_f32(const float* norm_f32, uint32_t n_rows) {
        if (n_rows == 0) return;
        const size_t row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(float);
        if (g.h_nextn_dev != nullptr && g.h_nextn_dev_idxs != nullptr) {
            ctx.host_h_idxs_buf.resize(n_rows);
            if (ggml_nelements(g.h_nextn_dev_idxs) != n_rows ||
                !read_tensor_to_host(g.h_nextn_dev_idxs, ctx.host_h_idxs_buf.data(), n_rows * sizeof(int64_t))) {
                throw std::runtime_error("invalid target hidden row indices");
            }
            {
                auto* hbuf = g.h_nextn_dev->buffer ? find_buffer(g.h_nextn_dev->buffer) : nullptr;
                const uint64_t max_rows = static_cast<uint64_t>(g.h_nextn_dev->ne[1]);
                if (hbuf) {
                    const uint64_t base_off = hbuf->offset_of(g.h_nextn_dev);
                    const uint64_t stride_b = static_cast<uint64_t>(g.h_nextn_dev->nb[1]);
                    uint8_t* hmap = ctx.opt_mmap_ion ? static_cast<uint8_t*>(hbuf->ion.map()) : nullptr;
                    if (hmap) {
                        for (uint32_t r = 0; r < n_rows; ++r) {
                            const int64_t dst_r = ctx.host_h_idxs_buf[r];
                            if (dst_r < 0 || static_cast<uint64_t>(dst_r) >= max_rows) continue;
                            const uint64_t doff = base_off + static_cast<uint64_t>(dst_r) * stride_b;
                            std::memcpy(hmap + doff, norm_f32 + static_cast<size_t>(r) * g.hidden_size, row_bytes);
                            hbuf->ion.flush(doff, row_bytes);
                        }
                    } else {
                        for (uint32_t r = 0; r < n_rows; ++r) {
                            const int64_t dst_r = ctx.host_h_idxs_buf[r];
                            if (dst_r < 0 || static_cast<uint64_t>(dst_r) >= max_rows) continue;
                            const uint64_t doff = base_off + static_cast<uint64_t>(dst_r) * stride_b;
                            hbuf->write_raw(doff, norm_f32 + static_cast<size_t>(r) * g.hidden_size, row_bytes);
                        }
                    }
                    std::lock_guard<std::mutex> lk(hbuf->mu);
                    hbuf->host_shadows.erase(base_off);
                } else if (g.h_nextn_dev->data != nullptr) {
                    auto* dst_base = static_cast<uint8_t*>(g.h_nextn_dev->data);
                    const uint64_t stride_b = static_cast<uint64_t>(g.h_nextn_dev->nb[1]);
                    for (uint32_t r = 0; r < n_rows; ++r) {
                        const int64_t dst_r = ctx.host_h_idxs_buf[r];
                        if (dst_r < 0 || static_cast<uint64_t>(dst_r) >= max_rows) continue;
                        std::memcpy(dst_base + static_cast<uint64_t>(dst_r) * stride_b,
                                    norm_f32 + static_cast<size_t>(r) * g.hidden_size, row_bytes);
                    }
                } else {
                    throw std::runtime_error("missing target hidden row destination");
                }
            }
        }
        if (g.h_nextn_tensor != nullptr && g.h_nextn_dev == nullptr &&
            static_cast<uint32_t>(g.h_nextn_tensor->ne[1]) == n_rows) {
            write_tensor_from_host(g.h_nextn_tensor, norm_f32, n_rows * row_bytes, /*keep_shadow=*/true);
        }
    }

    void materialize_h_nextn_from_ion_norm(const NeuronLayout& nl, uint32_t n_rows) {
        if (g.h_nextn_dev == nullptr && g.h_nextn_tensor == nullptr) return;
        const size_t n_elems = static_cast<size_t>(n_rows) * g.hidden_size;
        ctx.host_f32_hnextn.resize(n_elems);
        const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (m_neu) {
            ctx.neuron_ion.invalidate(nl.norm, n_elems * sizeof(uint16_t));
            bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(m_neu + nl.norm),
                            ctx.host_f32_hnextn.data(), n_elems);
        } else {
            ctx.host_bf16_out.resize(n_elems);
            ctx.neuron_ion.download(ctx.host_bf16_out.data(), n_elems * sizeof(uint16_t), nl.norm);
            bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_hnextn.data(), n_elems);
        }
        scatter_h_nextn_f32(ctx.host_f32_hnextn.data(), n_rows);
    }

    void materialize_h_nextn_from_hidden_bf16(const uint16_t* hidden_bf16, uint32_t n_rows) {
        if (g.h_nextn_dev == nullptr && g.h_nextn_tensor == nullptr) return;
        if (!g.has_output_norm || !g.output_norm_w) return;
        const uint32_t H = g.hidden_size;
        std::vector<float> gamma(H);
        wbuf0->read_raw(wbuf0->offset_of(g.output_norm_w), gamma.data(), H * sizeof(float));
        ctx.host_f32_hnextn.resize(static_cast<size_t>(n_rows) * H);
        auto run_rows = [&](size_t rb, size_t re) {
            for (size_t r = rb; r < re; ++r) {
                const uint16_t* src_r = hidden_bf16 + r * H;
                float* dst_r = ctx.host_f32_hnextn.data() + r * H;
                bf16_to_f32_range(src_r, dst_r, H);
                double sum2 = 0.0;
                for (uint32_t k = 0; k < H; ++k) {
                    const double v = static_cast<double>(dst_r[k]);
                    sum2 += v * v;
                }
                const float inv = 1.0f / std::sqrt(static_cast<float>(sum2 / H) + g.output_norm_eps);
                for (uint32_t k = 0; k < H; ++k) {
                    dst_r[k] = bf16_to_f32(f32_to_bf16(dst_r[k] * inv * gamma[k]));
                }
            }
        };
        if (n_rows >= 8u) {
            g_thread_pool().parallel_for(n_rows, 4u, run_rows);
        } else {
            run_rows(0u, n_rows);
        }
        scatter_h_nextn_f32(ctx.host_f32_hnextn.data(), n_rows);
    }

    void publish(const NeuronLayout& layout) {
        // Materialize h_nextn_dev eagerly ONLY when MTP dev buffer is active; otherwise attach zero-cost lazy hook!
        if (g.h_nextn_dev != nullptr) {
            materialize_h_nextn_from_ion_norm(layout, g.M);
        } else if (g.h_nextn_tensor != nullptr && g.h_nextn_tensor->buffer != nullptr) {
            PendingLogitsEntry hpe;
            hpe.kind = PendingLogitsKind::ReadyNormIon;
            hpe.n_outputs = g.M;
            hpe.hidden_size = g.hidden_size;
            hpe.vocab_size = g.hidden_size;
            hpe.norm_ion_off = layout.norm;
            hpe.structural_hash = g.structural_hash;
            attach_pending_logits(g.h_nextn_tensor, std::move(hpe));
        }
    }

    void prefill(bool need_h_nextn_all) {
        if (need_h_nextn_all) {
            materialize_h_nextn_from_hidden_bf16(ctx.pending_hidden_bf16.data(), g.M);
            if (g.inp_out_ids != nullptr && (g.has_output_norm || g.has_lm_head)) {
                std::vector<uint16_t> gathered(static_cast<size_t>(g.n_outputs) * g.hidden_size, 0);
                const size_t row_b = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
                for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                    const int32_t tok = ctx.host_outids_buf[oi];
                    if (tok >= 0 && static_cast<uint32_t>(tok) < g.M) {
                        std::memcpy(gathered.data() + static_cast<size_t>(oi) * g.hidden_size,
                                    ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok) * g.hidden_size,
                                    row_b);
                    }
                }
                ctx.pending_hidden_bf16 = std::move(gathered);
            }
        }
        if (g.has_output_norm && !g.has_lm_head && !need_h_nextn_all && g.n_outputs) {
            materialize_h_nextn_from_hidden_bf16(ctx.pending_hidden_bf16.data(), g.n_outputs);
        }
    }
};

ggml_status execute_matched_moe_llm_graph(BackendContext& ctx,
                                               const MatchedLlmGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;

    // Verify single-buffer weights and support arbitrary mixed Dense + Sparse MoE schedules
    bool any_dense = false;
    bool any_dense_needs_gate_up = false;
    uint32_t max_dense_ffn = 0;
    size_t first_moe_idx = g.layers.size();
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        if (l.attn_norm_w->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
        if (l.is_moe) {
            if (l.moe.down_exps_w->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
            if (first_moe_idx == g.layers.size()) first_moe_idx = i;
        } else {
            if (!l.w_gate || !l.w_up || !l.w_down ||
                l.w_gate->buffer != g.layers[0].attn_norm_w->buffer ||
                l.w_up->buffer != g.layers[0].attn_norm_w->buffer ||
                l.w_down->buffer != g.layers[0].attn_norm_w->buffer) {
                return GGML_STATUS_FAILED;
            }
            any_dense = true;
            max_dense_ffn = std::max(max_dense_ffn, l.ffn_size);
            if (!ctx.opt_fused_swiglu || (l.ffn_size % 64u) != 0 ||
                !ggml_is_quantized(l.w_gate->type) || !ggml_is_quantized(l.w_up->type)) {
                any_dense_needs_gate_up = true;
            }
        }
    }
    if (first_moe_idx == g.layers.size()) return GGML_STATUS_FAILED;
    if (g.has_lm_head && g.lm_head_w->buffer != g.layers[0].attn_norm_w->buffer) {
        return GGML_STATUS_FAILED;
    }

    BufferContext* kv_buf = nullptr;
    BufferContext* rec_buf = nullptr;
    const MatchedLlmLayer* first_fa = nullptr;
    const MatchedLlmLayer* first_gdn = nullptr;
    size_t n_gdn_layers = 0;
    uint32_t gdn_conv_dim = 0;
    uint32_t max_ffn_exp = 0, max_ffn_shexp = 0, max_top_k = 0, max_experts = 0;
    uint32_t n_heads = 0, n_kv_heads = 0, head_dim = 0, rotary_dim = 0;
    uint32_t gdn_nk = 0, gdn_nv = 0, gdn_hd = 0;
    bool any_attn_gate = false;
    bool any_sep_attn_gate = false;
    bool all_fast_tag_shift = !any_dense;
    bool all_moe_sliced = true;

    std::vector<ResolvedMoeWeights> moe_w(g.layers.size());
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        if (l.is_moe) {
            if (!resolve_moe_layer_weights(l, wbuf0, moe_w[i])) return GGML_STATUS_FAILED;
            max_ffn_exp = std::max(max_ffn_exp, l.moe.ffn_exp_size);
            max_ffn_shexp = std::max(max_ffn_shexp, l.moe.ffn_shexp_size);
            max_top_k = std::max(max_top_k, l.moe.top_k);
            max_experts = std::max(max_experts, l.moe.n_experts);
            if (l.moe.top_k > 8u || moe_w[i].stride_gate != moe_w[i].stride_up) {
                all_fast_tag_shift = false;
            }
            if (moe_w[i].gate_sliced.enabled() || moe_w[i].up_sliced.enabled() || moe_w[i].down_sliced.enabled()) {
                all_fast_tag_shift = false; // A strided tag cannot address even one sliced projection.
            }
            if (!moe_w[i].gate_sliced.enabled() || !moe_w[i].up_sliced.enabled() || !moe_w[i].down_sliced.enabled()) {
                all_moe_sliced = false;
            }
        }
        if (l.is_gdn) {
            ++n_gdn_layers;
            if (!first_gdn) first_gdn = &l;
            if (!rec_buf) rec_buf = find_buffer(l.gdn_ssm_states_all->buffer);
            gdn_conv_dim = static_cast<uint32_t>(l.gdn_conv_w->ne[1]);
            gdn_nk = l.gdn_num_k_heads;
            gdn_nv = l.gdn_num_v_heads;
            gdn_hd = l.gdn_head_dim;
        } else {
            if (!first_fa) first_fa = &l;
            if (!kv_buf) kv_buf = find_buffer(l.k_cache->buffer);
            n_heads = l.n_heads;
            n_kv_heads = l.n_kv_heads;
            head_dim = l.head_dim;
            any_attn_gate |= l.attn_output_gate;
            any_sep_attn_gate |= (l.attn_output_gate && l.attn_gate_w != nullptr);
            if (rotary_dim == 0) {
                rotary_dim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;
            }
        }
    }
    const uint32_t plan_ffn_size = std::max(max_ffn_exp, max_dense_ffn);
    if (!first_fa || !kv_buf) return GGML_STATUS_FAILED;
    if (n_gdn_layers > 0 && (!rec_buf || !first_gdn)) return GGML_STATUS_FAILED;

    const uint32_t max_seq = static_cast<uint32_t>(first_fa->k_cache->ne[1]);
    const uint32_t n_kv_streams = static_cast<uint32_t>(std::max<int64_t>(1, first_fa->k_cache->ne[2]));
    const uint64_t kv_stream_bytes =
        static_cast<uint64_t>(first_fa->n_kv_heads) * max_seq * first_fa->head_dim * 2ULL;

    // Register head-major KV cache layouts once so llama-server --cache-ram prompt-cache save/restore works!
    {
        std::lock_guard<std::mutex> lk(kv_buf->mu);
        if (kv_buf->kv_layouts.empty()) {
            const uint64_t total_kv_tensor_bytes = static_cast<uint64_t>(n_kv_streams) * kv_stream_bytes;
            for (const auto& l : g.layers) {
                if (l.is_gdn) continue;
                for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                    if (!kt) continue;
                    const uint64_t boff = kv_buf->offset_of(kt);
                    KvTensorLayout kvl;
                    kvl.base_off = boff;
                    kvl.end_off = boff + total_kv_tensor_bytes;
                    kvl.n_kv_heads = l.n_kv_heads;
                    kvl.max_seq = max_seq;
                    kvl.head_dim = l.head_dim;
                    kvl.n_streams = n_kv_streams;
                    kv_buf->kv_layouts[boff] = kvl;
                }
            }
        }
    }

    // Read k_idxs [M] I64 (supports multi-stream, unified-KV, and non-contiguous mixed batches!)
    ctx.host_kidxs_buf.resize(g.M);
    if (!read_tensor_to_host(first_fa->k_idxs, ctx.host_kidxs_buf.data(), g.M * sizeof(int64_t))) {
        return GGML_STATUS_FAILED;
    }
    for (uint32_t m = 0; m < g.M; ++m) {
        if (ctx.host_kidxs_buf[m] < 0 ||
            static_cast<uint64_t>(ctx.host_kidxs_buf[m]) >= static_cast<uint64_t>(max_seq) * n_kv_streams) {
            return GGML_STATUS_FAILED;
        }
    }

    const bool mrope_used = (first_fa->rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * g.M) : g.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(first_fa->rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return GGML_STATUS_FAILED;
    }
    const float* freq_factors_ptr = nullptr;
    if (first_fa->rope.freq_factors != nullptr) {
        size_t ff_n = static_cast<size_t>(ggml_nelements(first_fa->rope.freq_factors));
        ctx.host_freq_factors.resize(ff_n);
        if (!read_tensor_to_host(first_fa->rope.freq_factors, ctx.host_freq_factors.data(),
                                 ff_n * sizeof(float))) {
            return GGML_STATUS_FAILED;
        }
        freq_factors_ptr = ctx.host_freq_factors.data();
    }

    // Read kq_mask (and optional kv_rows) from llama.cpp for exact multi-seq / CB masking!
    const bool has_kq_mask = (first_fa->kq_mask != nullptr);
    const bool has_kv_rows = (first_fa->kv_rows != nullptr);
    uint32_t mask_cols = 0;
    uint32_t kv_rows_slices = 1;
    if (has_kq_mask) {
        mask_cols = static_cast<uint32_t>(first_fa->kq_mask->ne[0]);
        const size_t mask_elems = static_cast<size_t>(mask_cols) * g.M;
        ctx.host_mask_f16.resize(mask_elems);
        if (!read_tensor_to_host(first_fa->kq_mask, ctx.host_mask_f16.data(),
                                 mask_elems * sizeof(uint16_t))) {
            return GGML_STATUS_FAILED;
        }
    }
    if (has_kv_rows) {
        kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, first_fa->kv_rows->ne[1]));
        if (first_fa->kv_rows->ne[0] != mask_cols || g.M % kv_rows_slices) return GGML_STATUS_FAILED;
        const size_t r_elems = static_cast<size_t>(first_fa->kv_rows->ne[0]) * kv_rows_slices;
        ctx.host_kv_rows_buf.resize(r_elems);
        if (!read_tensor_to_host(first_fa->kv_rows, ctx.host_kv_rows_buf.data(),
                                 r_elems * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
    }
    const bool shifted = n_kv_streams == 1u && !env_flag("CV84X6_NO_KV_CHRONO") &&
        kv_buf->remember_positions(max_seq, ctx.host_kidxs_buf, ctx.host_pos_buf);

    const detail::AttentionMask mask_view(ctx.host_kidxs_buf.data(),
                                          has_kq_mask ? ctx.host_mask_f16.data() : nullptr,
                                          has_kv_rows ? ctx.host_kv_rows_buf.data() : nullptr,
                                          max_seq, mask_cols, g.M, kv_rows_slices);
    auto compute_max_active_kv_for_tokens = [&](const std::vector<uint32_t>& tokens) {
        return mask_view.last(tokens.size(), [&](size_t i) { return tokens[i]; });
    };
    auto fill_mask_rows_for_tokens = [&](const std::vector<uint32_t>& tokens, uint32_t bucket, float* out) {
        for (size_t i = 0; i < tokens.size(); ++i) mask_view.fill(tokens[i], bucket, out + i * bucket);
    };

    auto ensure_ion = [&](IonBuffer& buf, size_t need) {
        if (!buf.valid() || buf.size() < need) {
            buf = rt->alloc_ion(need);
            if (ctx.opt_mmap_ion) buf.map();
            buf.zero();
            rt->sync_all();
            if (&buf == &ctx.neuron_ion) ctx.gdn_wy_ion_addr = 0;
            if (&buf == &ctx.rope_mask_ion) ctx.last_mask_kv_bucket = 0;
        } else if (ctx.opt_mmap_ion && !buf.is_mapped()) {
            buf.map();
        }
    };

    // Prepare unified Aux ION pack (Tag 13: transposed GDN conv_w + BF16 alpha/beta/router)
    const MoeAuxPack& aux = ensure_moe_aux_pack(wbuf0, *rt, g);
    const uint64_t aux_base = aux.aux_ion.device_addr();

    RecurrentBatch state;
    if (!state.prepare(ctx, rt, rec_buf, g, first_gdn, n_gdn_layers, gdn_conv_dim)) {
        return GGML_STATUS_FAILED;
    }
    const auto gdn_n_seqs = state.gdn_n_seqs;
    const auto gdn_rs_head = state.gdn_rs_head;
    const auto gdn_conv4_base = state.gdn_conv4_base;
    const auto gdn_conv4_slot_bytes = state.gdn_conv4_slot_bytes;
    const auto gdn_rec_slot_bytes = state.gdn_rec_slot_bytes;
    std::vector<uint64_t> gdn_conv4_layer_offs(g.layers.size(), 0);
    for (size_t i = 0, gi = 0; i < g.layers.size(); ++i) {
        if (g.layers[i].is_gdn) gdn_conv4_layer_offs[i] = state.gdn_conv4_layer_offs[gi++];
    }
    const uint64_t gdn_conv4_run_base = gdn_conv4_base + static_cast<uint64_t>(gdn_rs_head) * gdn_conv4_slot_bytes;
    const uint64_t gdn_rec_run_base =
        (rec_buf ? rec_buf->base_addr : 0ULL) + static_cast<uint64_t>(gdn_rs_head) * gdn_rec_slot_bytes;

    // Fused direct-to-BF16 GET_ROWS on tok_embd (zero F32 intermediate!)
    GgmlType embd_gt{};
    const bool use_fused_get_rows =
        ctx.opt_fused_get_rows && g.has_fused_get_rows &&
        g.tok_embd_weight != nullptr && g.tok_embd_ids != nullptr &&
        (g.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_weight->buffer)) &&
        g.tok_embd_weight->data != nullptr &&
        ggml_is_contiguous(g.tok_embd_weight) &&
        map_ggml_embd_type(g.tok_embd_weight->type, embd_gt);

    const int32_t* tok_ids_ptr = nullptr;
    if (use_fused_get_rows) {
        if ((g.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_ids->buffer)) &&
            g.tok_embd_ids->data != nullptr) {
            tok_ids_ptr = static_cast<const int32_t*>(g.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(g.M);
            if (!read_tensor_to_host(g.tok_embd_ids, ctx.host_tok_ids_buf.data(), g.M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            tok_ids_ptr = ctx.host_tok_ids_buf.data();
        }
        ctx.stats.fused_get_rows_hits++;
    } else {
        const size_t inp_elems = static_cast<size_t>(g.M) * g.hidden_size;
        ctx.host_bf16_in.resize(inp_elems);
        if ((g.input_embd->buffer == nullptr || ggml_backend_buffer_is_host(g.input_embd->buffer)) &&
            g.input_embd->data != nullptr) {
            f32_to_bf16_vec(static_cast<const float*>(g.input_embd->data), ctx.host_bf16_in.data(), inp_elems);
        } else {
            ctx.host_f32_in.resize(inp_elems);
            if (!read_tensor_to_host(g.input_embd, ctx.host_f32_in.data(), inp_elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), inp_elems);
        }
    }

    ctx.host_outids_buf.clear();
    bool outids_identity = (g.n_outputs == g.M);
    if (g.inp_out_ids != nullptr && g.n_outputs != 0) {
        ctx.host_outids_buf.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_out_ids, ctx.host_outids_buf.data(), g.n_outputs * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        if (outids_identity) {
            for (uint32_t i = 0; i < g.n_outputs; ++i) {
                if (ctx.host_outids_buf[i] != static_cast<int32_t>(i)) {
                    outids_identity = false;
                    break;
                }
            }
        }
    }

    // Stream decomposition for FA
    const uint32_t graph_fa_streams = (n_kv_streams > 1u) ? first_fa->fa_n_streams : 1u;
    const uint32_t graph_fa_tps = g.M / std::max<uint32_t>(1u, graph_fa_streams);
    if (graph_fa_streams * graph_fa_tps != g.M) return GGML_STATUS_FAILED;

    const uint32_t half_R = rotary_dim / 2u;
    if (ctx.opt_incr_rope) {
        if (!ctx.llm_rope_table.matches(first_fa->rope, first_fa->head_dim, freq_factors_ptr)) {
            build_rope_freq_table(first_fa->rope, freq_factors_ptr, first_fa->head_dim, ctx.llm_rope_table);
        }
    }

    if (ctx.pending_head_unconsumed) {
        ctx.stats.lazy_head_skipped++;
        ctx.pending_head_unconsumed = false;
    }
    ctx.pending_logits_gen++;

    NextTokenRows nextn{ctx, g, wbuf0};
    auto run_moe_sampling_tail = [&](uint32_t n_rows_avail) {
        if (!g.sampling_tail.valid || g.sampling_tail.sampled_token == nullptr || n_rows_avail == 0) return;
        const uint32_t r = std::min<uint32_t>(
            static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), n_rows_avail - 1u);
        const size_t row_off_elems = static_cast<size_t>(r) * g.vocab_size;
        const size_t row_bytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
        const uint16_t* mapped_logits =
            ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
        if (mapped_logits) {
            ctx.logits_ion.invalidate(row_off_elems * sizeof(uint16_t), row_bytes);
            execute_bf16_sampling_chain(ctx, g, mapped_logits + row_off_elems, g.vocab_size);
        } else {
            ctx.host_bf16_out.resize(g.vocab_size);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), row_bytes, row_off_elems * sizeof(uint16_t));
            execute_bf16_sampling_chain(ctx, g, ctx.host_bf16_out.data(), g.vocab_size);
        }
    };

    auto finish_moe_greedy_argmax_rows = [&](uint32_t n_rows_avail, uint32_t vocab) {
        if (g.sampled_rows.empty() || n_rows_avail == 0 || vocab == 0) return;
        const size_t n_targets = g.sampled_rows.size();
        const size_t total_bf16_bytes = static_cast<size_t>(n_rows_avail) * vocab * sizeof(uint16_t);
        const uint16_t* logits_base = nullptr;
        const uint16_t* mapped = ctx.opt_mmap_ion
                                     ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                     : nullptr;
        if (mapped != nullptr) {
            ctx.logits_ion.invalidate(0, total_bf16_bytes);
            logits_base = mapped;
        } else {
            ctx.host_bf16_out.resize(static_cast<size_t>(n_rows_avail) * vocab);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), total_bf16_bytes, 0);
            logits_base = ctx.host_bf16_out.data();
        }

        std::vector<uint32_t> best_idx(n_targets, 0);
        std::vector<float> best_logit(n_targets, 0.0f);
        auto run_range = [&](size_t t_begin, size_t t_end) {
            for (size_t t = t_begin; t < t_end; ++t) {
                const uint32_t r = std::min(g.sampled_rows[t].row_idx, n_rows_avail - 1u);
                const uint16_t* row_ptr = logits_base + static_cast<size_t>(r) * vocab;
                uint32_t best = argmax_bf16_neon(row_ptr, vocab);
                best_idx[t] = best;
                best_logit[t] = (best < vocab) ? bf16_to_f32(row_ptr[best]) : 0.0f;
            }
        };
        if (n_targets >= 2u) {
            g_thread_pool().parallel_for(n_targets, 1u, run_range);
        } else {
            run_range(0u, n_targets);
        }

        for (size_t t = 0; t < n_targets; ++t) {
            const auto& sr = g.sampled_rows[t];
            uint32_t best = best_idx[t];
            int32_t tok = static_cast<int32_t>(best);
            float max_logit = best_logit[t];
            if (sr.is_temp0_greedy) {
                if (sr.candidates != nullptr) {
                    write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), /*keep_shadow=*/true);
                }
                if (sr.logits_tensor != nullptr) {
                    write_tensor_from_host(sr.logits_tensor, &max_logit, sizeof(float), /*keep_shadow=*/true);
                }
            } else if (sr.candidates != nullptr) {
                size_t nc = static_cast<size_t>(ggml_nelements(sr.candidates));
                std::vector<int32_t> cands(nc, 0);
                if (read_tensor_to_host(sr.candidates, cands.data(), nc * sizeof(int32_t)) &&
                    best < nc) {
                    tok = cands[best];
                }
            }
            if (sr.token_tensor != nullptr) {
                write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), /*keep_shadow=*/true);
            }
            ctx.stats.backend_argmax_hits++;
        }
    };

    const size_t n_layers = g.layers.size();
    std::vector<float> host_router_scores;

    // Helper: assemble & upload (zero-copy direct-to-mapped-ION when opt_mmap_ion!) a MoE wave into slot `buf_slot`
    auto assemble_and_make_moe_req = [&](int buf_slot,
                                         const MoeFfnPrefillConfig& pc,
                                         const MoeRouteResult& route,
                                         MultiCoreCmdBuffer& cmd_tmp,
                                         MultiFullnetRequest& out_req,
                                         double& out_jit_ms,
                                         double& out_up_ms,
                                         size_t& out_bdc_b,
                                         size_t& out_gdma_b,
                                         bool do_prof,
                                         const MultiCoreCmdBuffer* tail = nullptr) {
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        const double t0 = do_prof ? now_ms() : 0.0;
        const bool use_direct_mmap = ctx.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD");
        const uint32_t nc = rt->num_cores();
        auto& bdc_pool = ctx.moe_prefill_bdc[buf_slot];
        auto& gdma_pool = ctx.moe_prefill_gdma[buf_slot];

        out_req = MultiFullnetRequest{};
        out_req.num_cores = nc;
        out_req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        out_req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});

        if (use_direct_mmap) {
            std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
            estimate_moe_ffn_prefill_bytes(pc, route, bdc_cap, gdma_cap, nc);
            for (uint32_t c = 0; c < nc; ++c) {
                ensure_ion(bdc_pool[c], std::max<size_t>(bdc_cap[c], 65536u) + (tail ? tail->core(c).bdc_size() : 0));
                ensure_ion(gdma_pool[c], std::max<size_t>(gdma_cap[c], 65536u) + (tail ? tail->core(c).gdma_size() : 0));
                uint8_t* bp = static_cast<uint8_t*>(bdc_pool[c].map());
                uint8_t* gp = static_cast<uint8_t*>(gdma_pool[c].map());
                cmd_tmp.core(c).bind_external_buffers(
                    bp, bdc_pool[c].size() - (tail ? tail->core(c).bdc_size() : 0),
                    gp, gdma_pool[c].size() - (tail ? tail->core(c).gdma_size() : 0));
            }
            emit_moe_ffn_prefill_4core(
                cmd_tmp, pc, route, /*finalize_in_workers=*/true,
                [&](uint32_t c, size_t b_sz, size_t g_sz) {
                    // The CB attention stage uses the same activation/weight tags.
                    // Append it as an independent command group before flushing,
                    // preserving all intra-group dependencies and end barriers.
                    if (tail) {
                        const auto& next = tail->core(c);
                        std::memcpy(static_cast<uint8_t*>(bdc_pool[c].map()) + b_sz,
                                    next.bdc_data(), next.bdc_size());
                        std::memcpy(static_cast<uint8_t*>(gdma_pool[c].map()) + g_sz,
                                    next.gdma_data(), next.gdma_size());
                        b_sz += next.bdc_size();
                        g_sz += next.gdma_size();
                    }
                    bdc_pool[c].flush(0, b_sz);
                    gdma_pool[c].flush(0, g_sz);
                });
            for (uint32_t c = 0; c < nc; ++c) {
                const size_t b_sz = cmd_tmp.core(c).bdc_size();
                const size_t g_sz = cmd_tmp.core(c).gdma_size();
                out_bdc_b += b_sz;
                out_gdma_b += g_sz;
                out_req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
                out_req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
                out_req.cmd_groups[c].push_back(CmdGroupDesc{
                    static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                    static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                    static_cast<uint32_t>(b_sz),
                    static_cast<uint32_t>(g_sz),
                });
                if (tail) {
                    const auto& next = tail->core(c);
                    out_req.cmd_groups[c].push_back(CmdGroupDesc{
                        static_cast<int32_t>(next.bdc_cmd_count()), static_cast<int32_t>(next.gdma_cmd_count()),
                        static_cast<uint32_t>(next.bdc_size()), static_cast<uint32_t>(next.gdma_size())});
                    out_bdc_b += next.bdc_size();
                    out_gdma_b += next.gdma_size();
                }
                cmd_tmp.core(c).unbind_external_buffers();
            }
            if (do_prof) out_jit_ms += now_ms() - t0;
        } else {
            for (uint32_t c = 0; c < nc; ++c) cmd_tmp.core(c).unbind_external_buffers();
            cmd_tmp.reset();
            emit_moe_ffn_prefill_4core(cmd_tmp, pc, route, /*finalize_in_workers=*/true);
            const double t1 = do_prof ? now_ms() : 0.0;
            if (do_prof) out_jit_ms += t1 - t0;
            for (uint32_t c = 0; c < nc; ++c) {
                const size_t b_sz = cmd_tmp.core(c).bdc_size();
                const size_t g_sz = cmd_tmp.core(c).gdma_size();
                out_bdc_b += b_sz;
                out_gdma_b += g_sz;
                ensure_ion(bdc_pool[c], std::max<size_t>(b_sz, 65536u));
                ensure_ion(gdma_pool[c], std::max<size_t>(g_sz, 65536u));
                bdc_pool[c].upload(cmd_tmp.core(c).bdc_data(), b_sz, 0);
                gdma_pool[c].upload(cmd_tmp.core(c).gdma_data(), g_sz, 0);
                out_req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
                out_req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
                out_req.cmd_groups[c].push_back(CmdGroupDesc{
                    static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                    static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                    static_cast<uint32_t>(b_sz),
                    static_cast<uint32_t>(g_sz),
                });
            }
            if (do_prof) out_up_ms += now_ms() - t1;
        }
    };

    // ========================================================================
    // The pending history is applied once at the start of a request,
    // then retained only by its final chunk. Separate-stream read tag 19
    // aliases the K replay tag at B=8, so use layer-local prefill there.
    auto make_cb = [&](bool first = true, bool last = true) {
        MoeAttnCbParams params;
        if (state.gdn_is_replay) {
            params.keep = state.gdn_replay_keep && last;
            if (first) std::copy_n(state.gdn_replay_n_rep, gdn_n_seqs, params.accepted.begin());
            params.replay_key = detail::recurrent_plan_key(gdn_n_seqs, 0, state.gdn_replay_n_pend,
                                                           params.keep, params.accepted.data());
        }
        return params;
    };
    const bool verify = state.gdn_is_replay && gdn_n_seqs == 1 && n_kv_streams == 1 &&
                        g.M >= 2 && g.M <= GqaAttentionConfig::kMaxTagStreams &&
                        g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && outids_identity;
    const bool eligible_moe_cb_decode = !state.gdn_is_replay &&
        (g.M >= 2u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (n_kv_streams == 1u || graph_fa_tps == 1u) &&
        (n_gdn_layers == 0 || gdn_n_seqs == g.M) &&
        g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && outids_identity;

    // FAST PATH 1A: 1-Launch On-Chip Iterative Top-K + GDMA_gather MoE Decode.
    //   - Chains ALL N layers (Attn/GDN + RouterTopK + OnChip GDMA_gather MoE) + OutputHead
    //     into ONE SINGLE MULTI_FULLNET launch (eliminates 40x launch wall & Host route!)
    //   - 100% compatible with 1/2/4-core & CV84X6_CORE_LIST; set CV84X6_MOE_HOST_ROUTE=1 to disable.
    // ========================================================================
    // At high occupancy grouping equal experts wins over repeated reads.
    // Use the one-launch route only for sparse small batches by default.
    const bool cb_gather = verify || (eligible_moe_cb_decode && !env_flag("CV84X6_MOE_CB_HOST_TOPK") &&
        !env_flag("CV84X6_MOE_NO_CB_GATHER") && (env_flag("CV84X6_MOE_CB_GATHER") ||
        (g.M <= 4 && std::all_of(g.layers.begin(), g.layers.end(), [&](const auto& l) {
            return !l.is_moe || uint64_t(g.M) * l.moe.top_k * 2 < l.moe.n_experts;
        }))));
    if (((g.M == 1u && g.has_output_norm && g.has_lm_head && g.n_outputs == 1u) || cb_gather) &&
        all_moe_sliced && !env_flag("CV84X6_MOE_HOST_ROUTE")) {
        // Keep each layer's raw scores and selected weights until the single
        // sync. A shared scratch row would only let us validate the last layer.
        const size_t score_bytes = align_up_sz(g.M * max_experts * sizeof(float), 64u);
        const size_t guard_stride = score_bytes + align_up_sz(g.M * max_top_k * kEuBytes, 64u);
        const size_t guard_bytes = n_layers * guard_stride;
        std::vector<uint32_t> tokens(g.M);
        for (uint32_t row = 0; row < g.M; ++row) tokens[row] = row;
        const bool per_stream_read = cb_gather && n_kv_streams > 1u;
        auto compact = compact_decode_rows(ctx, g.M, n_kv_streams, max_seq, mask_cols,
                                           has_kv_rows, kv_rows_slices, shifted);
        if (shifted) kv_buf->order_rows(compact);
        const uint32_t need = compact.longest ? compact.longest : compute_max_active_kv_for_tokens(tokens) + 1u;
        const uint32_t kv_bucket = choose_kv_bucket(need, max_seq);
        const uint32_t p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));
        const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");

        uint64_t plan_key = g.structural_hash ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(g.M) << 32) ^
                            (static_cast<uint64_t>(per_stream_read) << 38) ^
                            (static_cast<uint64_t>(p2_tn) << 44) ^
                            (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 57) ^
                            0x4D4F4547ULL ^ make_cb().replay_key; // "MOEG"
        plan_key ^= (static_cast<uint64_t>(compact.rows != 0) << 60);

        CachedMoeOnChipPlan* plan = nullptr;
        auto it = ctx.moe_onchip_plans.find(plan_key);
        if (it != ctx.moe_onchip_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.moe_onchip_plans.size() >= BackendContext::kMaxDecodePlans &&
                !ctx.moe_onchip_lru.empty()) {
                uint64_t ev = ctx.moe_onchip_lru.front();
                ctx.moe_onchip_lru.pop_front();
                ctx.moe_onchip_plans.erase(ev);
            }

            NeuronLayout nlayout = plan_neuron_layout(
                g.M, g.hidden_size, plan_ffn_size,
                n_heads ? n_heads : 16u, n_kv_heads ? n_kv_heads : 4u, head_dim ? head_dim : 128u,
                any_attn_gate, gdn_nk, gdn_nv, gdn_hd, /*allocate_gate_up=*/any_dense_needs_gate_up,
                any_sep_attn_gate);
            MoeScratchLayout mscratch = plan_moe_scratch_layout(
                g.M, g.hidden_size, max_ffn_exp, max_top_k, max_ffn_shexp);
            RopeMaskLayout rlayout = plan_rope_mask_layout(g.M, rotary_dim, kv_bucket, false, compact.rows);
            const uint64_t moe_base = nlayout.total_bytes;

            // Workers emit contiguous layer groups. The residual barrier
            // at each layer boundary makes the groups independent at JIT
            // time. The firmware consumes them in order in one submission.
            const size_t parts = std::min<size_t>(4, n_layers);
            std::vector<MultiCoreCmdBuffer> fragments;
            fragments.reserve(parts);
            for (size_t i = 0; i < parts; ++i) fragments.emplace_back(rt->topology());

            auto emit_layer = [&](MultiCoreCmdBuffer& cmd, uint16_t& msg, size_t i) {
                auto cb0 = make_cb();
                cb0.fa_n_streams = g.M;
                cb0.fa_per_stream_kv_read = per_stream_read;
                cb0.fa_per_token_kv_write = cb_gather;
                cb0.gdn_n_seqs = gdn_n_seqs;
                cb0.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
                cb0.gdn_rec_slot_stride = gdn_rec_slot_bytes;
                const auto& l = g.layers[i];
                const auto& ao = aux.layers[i];
                const auto& mw = moe_w[i];

                // 1. Attention (FA or GDN) + ResidualAdd1 + Post-Attn RMSNorm
                cb0.skip_start_barrier = (i > 0u);
                TransformerLayerConfig tcfg;
                fill_moe_attn_layer_cfg(ctx, g, i, g.M, kv_bucket, max_seq,
                                        n_heads, n_kv_heads, head_dim, rotary_dim,
                                        nlayout, rlayout, wbuf0, kv_buf, rec_buf,
                                        aux, gdn_conv4_layer_offs[i], cb0, tcfg);
                if (l.is_gdn) {
                    tcfg.gdn_conv_w_tag = 13u;
                    tcfg.weights.conv_w = ao.gdn_conv_w_off;
                }
                emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);

                if (!l.is_moe) {
                    emit_transformer_ffn_4core(cmd, tcfg, msg);
                    return;
                }

                // 2. On-Chip Router + Gating + Exact Iterative Top-K + Renorm -> scratch
                auto rtk = make_router_topk(g, aux, i, nlayout);
                rtk.M = g.M;
                rtk.tag_scratch = kTagActNeuron;
                rtk.offset_router_scores = moe_base + mscratch.total_bytes + i * guard_stride;
                // No packed input is needed for GDMA gather. Reuse its
                // [M,K,H] BF16 storage for [M,K,8] u32 index vectors.
                rtk.offset_top_idx_eu = moe_base + mscratch.packed_in;
                rtk.offset_top_w_eu = rtk.offset_router_scores + score_bytes;
                rtk.emit_end_barrier = true;
                auto omc = make_gather_ffn(g, i, mw, nlayout, mscratch, rtk, p2_tn, true);
                emit_moe_routed_rows(cmd, rtk, omc, msg);
            };

            auto emit_head = [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
                BufferContext* hb = nullptr;
                RepackedTensorInfo hmeta;
                if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                    throw std::runtime_error("cv84x6-ggml-moe: missing lm_head repacked meta");
                }
                OutputHeadConfig hc;
                hc.M = g.M;
                hc.hidden_size = g.hidden_size;
                hc.vocab_size = g.vocab_size;
                hc.lm_head_bits = hmeta.weight_bits;
                hc.group_size = hmeta.group_size;
                hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                hc.rms_eps = g.output_norm_eps;
                hc.has_output_bias = (g.lm_head_b != nullptr);
                hc.skip_start_barrier = true;
                hc.tag_input = kTagActNeuron;
                hc.offset_input = nlayout.hidden;
                hc.tag_norm_tmp = kTagActNeuron;
                hc.offset_norm_tmp = nlayout.norm;
                hc.tag_head_weights = kTagLayerWeights;
                hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                hc.offset_lm_head_w = hmeta.w_offset;
                hc.offset_lm_head_q = hmeta.q_offset;
                if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                hc.tag_logits = kTagLogitsOut;
                hc.offset_logits = 0;
                emit_output_head_4core(cmd, hc, msg);
            };
            g_thread_pool().parallel_for(parts, 1, [&](size_t begin, size_t end) {
                for (size_t part = begin; part < end; ++part) {
                    auto& cmd = fragments[part];
                    uint16_t msg = 0x18;
                    for (size_t i = n_layers * part / parts; i < n_layers * (part + 1) / parts; ++i)
                        emit_layer(cmd, msg, i);
                    if (part + 1 == parts) emit_head(cmd, msg);
                    cmd.finalize();
                }
            });
            std::vector<const MultiCoreCmdBuffer*> groups;
            for (const auto& cmd : fragments) groups.push_back(&cmd);

            CachedMoeOnChipPlan built;
            built.neuron_layout = nlayout;
            built.moe_scratch = mscratch;
            built.rope_layout = rlayout;
            built.kv_bucket = kv_bucket;
            built.max_experts = max_experts;
            // Unrolled expert gathers grow with batch size. Bound completed
            // images by bytes as well as count, retaining at least the active
            // plan. No previous submission is in flight here.
            constexpr size_t budget = 512u * 1024u * 1024u;
            size_t total = detail::StaticProgramLayout(groups).bytes;
            for (const auto& entry : ctx.moe_onchip_plans) total += entry.second.cmd.storage.size();
            while (total > budget && !ctx.moe_onchip_lru.empty()) {
                auto evict = ctx.moe_onchip_plans.find(ctx.moe_onchip_lru.front());
                ctx.moe_onchip_lru.pop_front();
                if (evict != ctx.moe_onchip_plans.end()) {
                    total -= evict->second.cmd.storage.size();
                    ctx.moe_onchip_plans.erase(evict);
                }
            }
            built.cmd = detail::StaticProgram::upload_groups(
                *rt, groups, ctx.opt_mmap_ion, g_thread_pool(),
                [](size_t, const CoreCmdStream&, uint8_t*) {});

            auto ins = ctx.moe_onchip_plans.emplace(plan_key, std::move(built));
            ctx.moe_onchip_lru.push_back(plan_key);
            plan = &ins.first->second;
        }

        const size_t need_neuron = static_cast<size_t>(plan->neuron_layout.total_bytes + plan->moe_scratch.total_bytes);
        ensure_ion(ctx.neuron_ion, need_neuron + guard_bytes);
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        ensure_ion(ctx.logits_ion, static_cast<size_t>(g.vocab_size) * g.M * sizeof(uint16_t));

        // Write BF16 hidden state directly into mapped neuron_ion
        const size_t tok_bytes = static_cast<size_t>(g.hidden_size) * g.M * sizeof(uint16_t);
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, dst_bf16);
            } else {
                std::memcpy(dst_bf16, ctx.host_bf16_in.data(), tok_bytes);
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, tok_bytes);
        } else {
            if (use_fused_get_rows) {
                ctx.host_bf16_in.resize(g.hidden_size * g.M);
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
            }
            ctx.neuron_ion.upload(ctx.host_bf16_in.data(), tok_bytes, plan->neuron_layout.hidden);
        }

        // Fill RoPE cos/sin + causal mask directly in mapped rope_mask_ion
        const uint32_t local_c0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % max_seq);
        const uint64_t kv_epoch = kv_buf->clear_epoch.load(std::memory_order_relaxed);
        const bool simple_causal_m1 = g.M == 1u && !compact.rows && n_kv_streams == 1u &&
            mask_view.simple_decode(local_c0, ctx.host_pos_buf[0]);
        uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (mapped_rope) {
            auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          g.M, first_fa->head_dim, cos_p, sin_p);
            }
            if (simple_causal_m1) {
                const bool can_incr_mask =
                    ctx.opt_incr_rope &&
                    ctx.last_mask_ion_addr == ctx.rope_mask_ion.device_addr() &&
                    ctx.last_mask_kv_epoch == kv_epoch &&
                    ctx.last_mask_kv_bucket == kv_bucket &&
                    local_c0 == ctx.last_mask_pos + 1u &&
                    local_c0 < kv_bucket;
                if (can_incr_mask) {
                    mask_p[local_c0] = 0.0f;
                    ctx.rope_mask_ion.flush(plan->rope_layout.cos_off, static_cast<size_t>(half_R) * sizeof(float));
                    ctx.rope_mask_ion.flush(plan->rope_layout.sin_off, static_cast<size_t>(half_R) * sizeof(float));
                    ctx.rope_mask_ion.flush(plan->rope_layout.mask_off + static_cast<size_t>(local_c0) * sizeof(float),
                                            sizeof(float));
                } else {
                    for (uint32_t k = 0; k < kv_bucket; ++k) {
                        mask_p[k] = (k <= local_c0) ? 0.0f : -1e9f;
                    }
                    ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
                }
                ctx.last_mask_ion_addr = ctx.rope_mask_ion.device_addr();
                ctx.last_mask_kv_epoch = kv_epoch;
                ctx.last_mask_kv_bucket = kv_bucket;
                ctx.last_mask_pos = local_c0;
            } else {
                if (compact.rows) {
                    compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                        mapped_rope + plan->rope_layout.kv_rows_off));
                } else {
                    fill_mask_rows_for_tokens(tokens, kv_bucket, mask_p);
                }
                ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
                ctx.last_mask_kv_bucket = 0;
            }
        } else {
            ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
            auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          g.M, first_fa->head_dim, cos_p, sin_p);
            }
            if (compact.rows) {
                compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                    ctx.host_rope_buf.data() + plan->rope_layout.kv_rows_off));
            } else {
                fill_mask_rows_for_tokens(tokens, kv_bucket, mask_p);
            }
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
            ctx.last_mask_kv_bucket = 0;
        }

        const uint64_t addrs_hash =
            ctx.neuron_ion.device_addr() ^ (ctx.rope_mask_ion.device_addr() * 0x9e3779b97f4a7c15ULL) ^
            (ctx.logits_ion.device_addr() << 13) ^ (kv_buf->base_addr << 3) ^
            (gdn_conv4_run_base << 5) ^ (gdn_rec_run_base << 11) ^
            (wbuf0->base_addr << 17) ^ aux_base;
        if (plan->payload_addrs_hash != addrs_hash || plan->payload_tpl.empty()) {
            MultiFullnetRequest req;
            req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
            plan->payload_kv_r_idx = static_cast<int32_t>(req.inputs.size());
            if (per_stream_read) {
                for (uint32_t row = 0; row < g.M; ++row)
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kMoeMultiKvReadTags[row], 0), 0});
            } else {
                req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
            }
            plan->payload_kv_w_idx = static_cast<int32_t>(req.inputs.size());
            if (cb_gather) {
                for (uint32_t row = 0; row < g.M; ++row)
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kMoeMultiKvWriteTags[row], 0), 0});
            } else {
                req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
                req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
            }
            if (n_gdn_layers > 0) {
                req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                state.bind_pending(req);
            }
            req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            plan->cmd.fill_request(req);
            plan->payload_tpl = build_multi_fullnet_payload(req);
            plan->payload_per_core_sz = plan->payload_tpl.size() / rt->num_cores();
            plan->payload_addrs_hash = addrs_hash;
        }

        const uint32_t pl_nc = rt->num_cores();
        auto patch_u64 = [&](int32_t idx, uint64_t val) {
            const size_t rel = 4u + static_cast<size_t>(idx) * 20u;
            for (uint32_t c = 0; c < pl_nc; ++c) {
                std::memcpy(plan->payload_tpl.data() + static_cast<size_t>(c) * plan->payload_per_core_sz + rel,
                            &val, sizeof(val));
            }
        };
        for (uint32_t row = 0; row < g.M; ++row) {
            const uint64_t stream = ctx.host_kidxs_buf[row] / max_seq;
            const uint64_t cell = ctx.host_kidxs_buf[row] % max_seq;
            const uint64_t read = kv_buf->base_addr + stream * kv_stream_bytes;
            const uint64_t write = read + cell * first_fa->head_dim * 2ULL;
            if (!cb_gather) {
                patch_u64(plan->payload_kv_r_idx, read);
                patch_u64(plan->payload_kv_r_idx + 1, read);
                patch_u64(plan->payload_kv_w_idx, write);
                patch_u64(plan->payload_kv_w_idx + 1, write);
            } else {
                if (per_stream_read) patch_u64(plan->payload_kv_r_idx + row, read);
                patch_u64(plan->payload_kv_w_idx + row, write);
            }
        }

        const bool do_prof = env_flag("CV84X6_MOE_PROFILE");
        const bool do_wf = env_flag("CV84X6_MOE_WATERFALL");
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        const double t0 = (do_prof || do_wf) ? now_ms() : 0.0;
        rt->launch_async(plan->payload_tpl);
        rt->sync();
        ctx.stats.multi_fullnet_launches++;
        const double total_ms = (do_prof || do_wf) ? (now_ms() - t0) : 0.0;

        const float* guard;
        if (mapped_neuron) {
            ctx.neuron_ion.invalidate(need_neuron, guard_bytes);
            guard = reinterpret_cast<const float*>(mapped_neuron + need_neuron);
        } else {
            host_router_scores.resize(guard_bytes / sizeof(float));
            ctx.neuron_ion.download(host_router_scores.data(), guard_bytes, need_neuron);
            guard = host_router_scores.data();
        }
        check_route_guard(g, guard, score_bytes, guard_stride);

        if (do_prof || do_wf) {
            std::fprintf(stderr,
                         "[cv84x6-moe-prof] decode M=%u ONCHIP-1LAUNCH p2tn=%u bf16_gdn=%d sym2b=%d: "
                         "1-launch total=%.3fms (%.2f tok/s)\n",
                         g.M, p2_tn, gdn_fp32 ? 0 : 1, env_flag("CV84X6_DISABLE_SYM_SCALE_2B") ? 0 : 1,
                         total_ms, (total_ms > 0.0) ? (g.M * 1000.0 / total_ms) : 0.0);
        }

        // One-shot isolated microsecond silicon waterfall probe when CV84X6_MOE_WATERFALL=2
        if (!state.gdn_is_replay && g.M == 1 && env_int("CV84X6_MOE_WATERFALL", 0) >= 2 && !ctx.probed_onchip && local_c0 >= 8u) {
            const uint64_t kv_read_base = kv_buf->base_addr + (ctx.host_kidxs_buf[0] / max_seq) * kv_stream_bytes;
            const uint64_t kv_write_base = kv_read_base + uint64_t(local_c0) * first_fa->head_dim * 2ULL;
            ctx.probed_onchip = true;
            auto bench_cmd = [&](const MultiCoreCmdBuffer& cbuf, const MultiFullnetRequest& base_req, int reps) -> double {
                detail::StaticProgram up = detail::StaticProgram::upload(*rt, cbuf, ctx.opt_mmap_ion);
                MultiFullnetRequest rq = base_req;
                up.fill_request(rq);
                rt->launch_sync(rq);
                auto ts0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) rt->launch_sync(rq);
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
                return us / reps;
            };
            MultiFullnetRequest brq;
            brq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            brq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            brq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            brq.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
            brq.inputs.push_back({kv_read_base, make_tagged_addr(kTagKvKRead, 0), 0});
            brq.inputs.push_back({kv_read_base, make_tagged_addr(kTagKvVRead, 0), 0});
            brq.inputs.push_back({kv_write_base, make_tagged_addr(kTagKvKWrite, 0), 0});
            brq.inputs.push_back({kv_write_base, make_tagged_addr(kTagKvVWrite, 0), 0});
            if (n_gdn_layers > 0) {
                brq.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                brq.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            }
            // A probe reruns lm_head with synthetic activations. Keep the
            // pending graph result intact until GGML materializes its logits.
            auto probe_logits = rt->alloc_ion(ctx.logits_ion.size());
            brq.outputs.push_back({probe_logits.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});

            const uint64_t moe_base = plan->neuron_layout.total_bytes;
            double launch_ovh_us = 0.0, rtk_us = 0.0, moe_full_us = 0.0, moe_routed_us = 0.0, head_us = 0.0;
            {
                MultiCoreCmdBuffer noop(rt->topology());
                noop.emit_all_cores_barrier(0x18);
                noop.finalize();
                launch_ovh_us = bench_cmd(noop, brq, 20);
            }
            {
                const auto& l = g.layers[first_moe_idx];
                const auto& ao = aux.layers[first_moe_idx];
                MultiCoreCmdBuffer rc(rt->topology());
                uint16_t m = 0x18;
                MoeRouterTopKConfig rtk;
                rtk.hidden_size = g.hidden_size; rtk.n_experts = l.moe.n_experts; rtk.top_k = l.moe.top_k;
                rtk.gating_func = l.moe.gating_func; rtk.normalize_weights = l.moe.normalize_weights;
                rtk.norm_eps = l.moe.norm_eps; rtk.clamp_min = l.moe.clamp_min; rtk.weights_scale = l.moe.weights_scale;
                rtk.has_exp_probs_bias = ao.has_exp_probs_b;
                rtk.tag_input = kTagActNeuron; rtk.offset_input = plan->neuron_layout.norm;
                if (ao.router_is_bf16) {
                    rtk.weight_is_quantized = false; rtk.tag_weight = 13u; rtk.offset_weight = ao.router_w_bf16_off;
                } else {
                    BufferContext* tb = nullptr; RepackedTensorInfo rm;
                    resolve_weight_meta(l.moe.gate_inp_w, tb, rm);
                    rtk.weight_is_quantized = true; rtk.weight_bits = rm.weight_bits;
                    rtk.group_size = rm.group_size; rtk.sym_zp_bf16 = rm.sym_zp_bf16;
                    rtk.tag_weight = kTagLayerWeights; rtk.tag_scale_zp = kTagLayerWeights;
                    rtk.offset_weight = rm.w_offset; rtk.offset_scale_zp = rm.q_offset;
                }
                rtk.tag_aux = 13u; rtk.offset_iota_u32 = aux.iota_u32_off; rtk.offset_exp_probs_bias = ao.exp_probs_b_off;
                rtk.tag_scratch = kTagActNeuron;
                rtk.offset_router_scores = moe_base + plan->moe_scratch.router_scores;
                rtk.offset_top_idx_eu = moe_base + plan->moe_scratch.top_idx_eu;
                rtk.offset_top_w_eu = moe_base + plan->moe_scratch.top_w_eu;
                emit_moe_router_topk_4core(rc, rtk, m);
                rc.finalize();
                rtk_us = bench_cmd(rc, brq, 10);
            }
            {
                const auto& l = g.layers[first_moe_idx];
                const auto& mw = moe_w[first_moe_idx];
                auto make_omc = [&](bool with_sh) {
                    MoeFfnOnChipDecodeConfig omc;
                    omc.hidden_size = g.hidden_size; omc.ffn_exp_size = l.moe.ffn_exp_size;
                    omc.n_experts = l.moe.n_experts; omc.top_k = l.moe.top_k;
                    omc.group_size = mw.group_size;
                    omc.gate_bits = mw.gate_bits; omc.up_bits = mw.up_bits; omc.down_bits = mw.down_bits;
                    omc.gate_sym_zp = mw.gate_sym_zp; omc.up_sym_zp = mw.up_sym_zp; omc.down_sym_zp = mw.down_sym_zp;
                    omc.tag_weights = kTagLayerWeights;
                    omc.gate_sliced = mw.gate_sliced; omc.up_sliced = mw.up_sliced; omc.down_sliced = mw.down_sliced;
                    omc.tag_routing = kTagActNeuron;
                    omc.offset_top_idx_eu = moe_base + plan->moe_scratch.top_idx_eu;
                    omc.offset_top_w_eu = moe_base + plan->moe_scratch.top_w_eu;
                    omc.has_shared_expert = with_sh && mw.has_shared;
                    omc.has_shared_gate = with_sh && mw.has_shared_gate;
                    omc.ffn_shexp_size = l.moe.ffn_shexp_size;
                    omc.shexp_gate_bits = mw.sh_gate_bits; omc.shexp_up_bits = mw.sh_up_bits; omc.shexp_down_bits = mw.sh_down_bits;
                    omc.shexp_gate_sym_zp = mw.sh_gate_sym_zp; omc.shexp_up_sym_zp = mw.sh_up_sym_zp; omc.shexp_down_sym_zp = mw.sh_down_sym_zp;
                    omc.tag_shexp_weights = kTagLayerWeights;
                    omc.offset_shexp_gate_w = mw.sh_gate_w; omc.offset_shexp_gate_q = mw.sh_gate_q;
                    omc.offset_shexp_up_w = mw.sh_up_w;     omc.offset_shexp_up_q = mw.sh_up_q;
                    omc.offset_shexp_down_w = mw.sh_down_w; omc.offset_shexp_down_q = mw.sh_down_q;
                    omc.offset_shexp_gate_inp = mw.sh_gate_inp;
                    omc.shared_gate_bf16 = mw.sh_gate_bf16;
                    omc.tag_act = kTagActNeuron;
                    omc.offset_norm_x = plan->neuron_layout.norm;
                    omc.offset_hidden = plan->neuron_layout.proj_tmp;
                    omc.offset_moe_swiglu = moe_base + plan->moe_scratch.packed_swiglu;
                    omc.offset_shexp_swiglu = moe_base + plan->moe_scratch.shexp_swiglu;
                    omc.fuse_residual_add = true; omc.max_phase2_tn = p2_tn;
                    return omc;
                };
                MultiCoreCmdBuffer c_full(rt->topology()), c_routed(rt->topology());
                uint16_t m1 = 0x18, m2 = 0x18;
                emit_moe_ffn_decode_onchip_4core(c_full, make_omc(true), m1); c_full.finalize();
                emit_moe_ffn_decode_onchip_4core(c_routed, make_omc(false), m2); c_routed.finalize();
                moe_full_us = bench_cmd(c_full, brq, 10);
                moe_routed_us = bench_cmd(c_routed, brq, 10);
            }
            {
                BufferContext* hb = nullptr; RepackedTensorInfo hmeta;
                if (resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                    OutputHeadConfig hc;
                    hc.M = 1u; hc.hidden_size = g.hidden_size; hc.vocab_size = g.vocab_size;
                    hc.lm_head_bits = hmeta.weight_bits; hc.group_size = hmeta.group_size;
                    hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                    hc.rms_eps = g.output_norm_eps; hc.has_output_bias = (g.lm_head_b != nullptr);
                    hc.tag_input = kTagActNeuron; hc.offset_input = plan->neuron_layout.proj_tmp;
                    hc.tag_norm_tmp = kTagActNeuron; hc.offset_norm_tmp = plan->neuron_layout.norm;
                    hc.tag_head_weights = kTagLayerWeights;
                    hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                    hc.offset_lm_head_w = hmeta.w_offset; hc.offset_lm_head_q = hmeta.q_offset;
                    if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                    hc.tag_logits = kTagLogitsOut; hc.offset_logits = 0;
                    MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                    head_us = bench_cmd(hcmd, brq, 5);
                }
            }
            const double pure_rtk_us = std::max(0.0, rtk_us - launch_ovh_us);
            const double pure_moe_r_us = std::max(0.0, moe_routed_us - launch_ovh_us);
            const double pure_shexp_us = std::max(0.0, moe_full_us - moe_routed_us);
            const double pure_head_us = std::max(0.0, head_us - launch_ovh_us);
            const double attn_est_ms = std::max(0.0, total_ms - (launch_ovh_us + pure_head_us +
                                                                 n_layers * (pure_rtk_us + pure_moe_r_us + pure_shexp_us)) / 1000.0);
            std::fprintf(stderr,
                         "[cv84x6-moe-waterfall] M=1 ONCHIP-1LAUNCH p2tn=%u sym2b=%d: "
                         "total=%.2fms | attn+gdn_est=%.2fms | router+topk=%.1fus(x%zu=%.2fms) | "
                         "moe_gather_routed=%.1fus(x%zu=%.2fms) | shexp=%.1fus(x%zu=%.2fms) | "
                         "lm_head=%.1fus | launch_ovh=%.1fus(x1=%.2fms)\n",
                         p2_tn, env_flag("CV84X6_DISABLE_SYM_SCALE_2B") ? 0 : 1, total_ms,
                         attn_est_ms,
                         pure_rtk_us, n_layers, pure_rtk_us * n_layers / 1000.0,
                         pure_moe_r_us, n_layers, pure_moe_r_us * n_layers / 1000.0,
                         pure_shexp_us, n_layers, pure_shexp_us * n_layers / 1000.0,
                         pure_head_us, launch_ovh_us, launch_ovh_us / 1000.0);
        }

        if (state.gdn_is_replay || g.h_nextn_dev) nextn.publish(plan->neuron_layout);
        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::ReadyIon;
        pe.n_outputs = g.M;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        nextn.attach_pending_logits(g.logits_tensor, std::move(pe));

        if (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) {
            run_moe_sampling_tail(g.M);
        } else if (!g.sampled_rows.empty()) {
            finish_moe_greedy_argmax_rows(g.M, g.vocab_size);
        }

        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ========================================================================
    // FAST PATH 1B: Decode (M == 1) Legacy Host-Route Tag-Shifted Sparse MoE!
    //   (Fallback when CV84X6_MOE_HOST_ROUTE=1 or 3D weights are not N-sliced)
    // ========================================================================
    if (!state.gdn_is_replay && g.M == 1u && g.has_output_norm && g.has_lm_head &&
        g.n_outputs == 1u && all_fast_tag_shift && !all_moe_sliced) {
        const std::vector<uint32_t> tok0 = {0u};
        const uint32_t max_active_col = compute_max_active_kv_for_tokens(tok0);
        const uint32_t kv_bucket = choose_kv_bucket(max_active_col + 1u, max_seq);
        const MoeDecodeMode dec_mode = parse_moe_decode_mode();
        const uint32_t p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));
        const bool single_grp = !env_flag("CV84X6_MOE_NO_SINGLE_GRP");
        const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
        const bool eu_pad_rw = (dec_mode != MoeDecodeMode::Legacy);

        uint64_t plan_key = g.structural_hash ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(dec_mode) << 40) ^
                            (static_cast<uint64_t>(p2_tn) << 44) ^
                            (static_cast<uint64_t>(single_grp ? 1u : 0u) << 56) ^
                            (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 57) ^
                            0x4D4F4544ULL;

        CachedMoeDecodePlan* plan = nullptr;
        auto it = ctx.moe_decode_plans.find(plan_key);
        if (it != ctx.moe_decode_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.moe_decode_plans.size() >= BackendContext::kMaxDecodePlans &&
                !ctx.moe_decode_lru.empty()) {
                uint64_t ev = ctx.moe_decode_lru.front();
                ctx.moe_decode_lru.pop_front();
                ctx.moe_decode_plans.erase(ev);
            }

            NeuronLayout nlayout = plan_neuron_layout(
                1u, g.hidden_size, plan_ffn_size,
                n_heads ? n_heads : 16u, n_kv_heads ? n_kv_heads : 4u, head_dim ? head_dim : 128u,
                any_attn_gate, gdn_nk, gdn_nv, gdn_hd, /*allocate_gate_up=*/any_dense_needs_gate_up,
                any_sep_attn_gate);
            MoeScratchLayout mscratch = plan_moe_scratch_layout(
                1u, g.hidden_size, max_ffn_exp, max_top_k, max_ffn_shexp);
            RopeMaskLayout rlayout = plan_rope_mask_layout(1u, rotary_dim, kv_bucket);
            const uint64_t moe_base = nlayout.total_bytes;
            const uint64_t routing_w_off = rlayout.total_bytes;

            CachedMoeDecodePlan built;
            built.neuron_layout = nlayout;
            built.moe_scratch = mscratch;
            built.rope_layout = rlayout;
            built.routing_w_off = routing_w_off;
            built.kv_bucket = kv_bucket;
            built.max_experts = max_experts;
            built.use_fast_tag_shift = true;
            built.routing_w_eu_padded = eu_pad_rw;
            built.decode_mode = dec_mode;
            built.launch_cmds.resize(n_layers + 1u);
            built.gu_tags.resize(n_layers + 1u);
            built.down_tags.resize(n_layers + 1u);

            MoeAttnCbParams cb0;
            cb0.gdn_n_seqs = 1u;
            cb0.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
            cb0.gdn_rec_slot_stride = gdn_rec_slot_bytes;
            cb0.skip_start_barrier = false;

            // Launch 0: Attn_0 + ResNorm_0 + Router_0
            {
                MultiCoreCmdBuffer cmd(rt->topology());
                uint16_t msg = 0x18;
                TransformerLayerConfig tcfg;
                fill_moe_attn_layer_cfg(ctx, g, 0, 1u, kv_bucket, max_seq,
                                        n_heads, n_kv_heads, head_dim, rotary_dim,
                                        nlayout, rlayout, wbuf0, kv_buf, rec_buf,
                                        aux, gdn_conv4_layer_offs[0], cb0, tcfg);
                emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                emit_moe_layer_router_step(cmd, g, 0, 1u, nlayout, aux, msg);
                cmd.finalize();
                if (g.layers[0].is_gdn) {
                    cmd.patch_addresses(PatchRole::Weight, 13u, aux.layers[0].gdn_conv_w_off, kSlotGdnConvW);
                }
                built.launch_cmds[0] = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
            }

            // Launches 1 .. n_layers-1: MoE_FFN_{step-1} + Attn_{step} + ResNorm_{step} + Router_{step}
            //   Merged into ONE SINGLE cmd_group when single_grp == true!
            // Launch n_layers: MoE_FFN_{n_layers-1} + OutputNorm + LM_Head
            for (size_t step = 1; step <= n_layers; ++step) {
                const size_t prev_l = step - 1u;
                const bool has_next_attn = (step < n_layers);
                const bool next_is_gdn = has_next_attn && g.layers[step].is_gdn;

                std::array<uint8_t, 8> gu_t = {16, 17, 18, 19, 20, 21, 22, 23};
                std::array<uint8_t, 8> dn_t = next_is_gdn
                                                  ? std::array<uint8_t, 8>{24, 25, 26, 27, 28, 29, 5, 6}
                                                  : std::array<uint8_t, 8>{24, 25, 26, 27, 28, 29, 14, 15};
                built.gu_tags[step] = gu_t;
                built.down_tags[step] = dn_t;

                const auto& pl = g.layers[prev_l];
                const auto& mw = moe_w[prev_l];
                MoeFfnDecodeConfig mc;
                mc.hidden_size = g.hidden_size;
                mc.ffn_exp_size = pl.moe.ffn_exp_size;
                mc.group_size = mw.group_size;
                mc.gate_bits = mw.gate_bits;
                mc.up_bits = mw.up_bits;
                mc.down_bits = mw.down_bits;
                mc.gate_sym_zp = mw.gate_sym_zp;
                mc.up_sym_zp = mw.up_sym_zp;
                mc.down_sym_zp = mw.down_sym_zp;
                mc.slots.resize(pl.moe.top_k);
                for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                    auto& sl = mc.slots[s];
                    sl.tag_gate_w = gu_t[s];
                    sl.tag_gate_q = gu_t[s];
                    sl.tag_up_w = gu_t[s];
                    sl.tag_up_q = gu_t[s];
                    sl.tag_down_w = dn_t[s];
                    sl.tag_down_q = dn_t[s];
                    sl.offset_gate_w = mw.gate_w;
                    sl.offset_gate_q = mw.gate_q;
                    sl.offset_up_w = mw.up_w;
                    sl.offset_up_q = mw.up_q;
                    sl.offset_down_w = mw.down_w;
                    sl.offset_down_q = mw.down_q;
                }
                mc.tag_routing_w = kTagRopeMask;
                mc.offset_routing_w = routing_w_off;
                mc.routing_w_eu_padded = eu_pad_rw;
                mc.has_shared_expert = mw.has_shared;
                mc.has_shared_gate = mw.has_shared_gate;
                mc.ffn_shexp_size = pl.moe.ffn_shexp_size;
                mc.shexp_gate_bits = mw.sh_gate_bits;
                mc.shexp_up_bits = mw.sh_up_bits;
                mc.shexp_down_bits = mw.sh_down_bits;
                mc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
                mc.shexp_up_sym_zp = mw.sh_up_sym_zp;
                mc.shexp_down_sym_zp = mw.sh_down_sym_zp;
                mc.tag_shexp_weights = kTagLayerWeights;
                mc.offset_shexp_gate_w = mw.sh_gate_w;
                mc.offset_shexp_gate_q = mw.sh_gate_q;
                mc.offset_shexp_up_w = mw.sh_up_w;
                mc.offset_shexp_up_q = mw.sh_up_q;
                mc.offset_shexp_down_w = mw.sh_down_w;
                mc.offset_shexp_down_q = mw.sh_down_q;
                mc.offset_shexp_gate_inp = mw.sh_gate_inp;
                mc.shared_gate_bf16 = mw.sh_gate_bf16;
                mc.tag_act = kTagActNeuron;
                mc.offset_norm_x = nlayout.norm;
                mc.offset_hidden = nlayout.hidden;
                mc.offset_moe_swiglu = moe_base + mscratch.packed_swiglu;
                mc.offset_shexp_swiglu = moe_base + mscratch.shexp_swiglu;
                mc.offset_ep_partial = moe_base + mscratch.ep_partial;
                mc.fuse_residual_add = true;
                mc.decode_mode = dec_mode;
                mc.max_phase2_tn = p2_tn;
                mc.emit_start_barrier = !single_grp;
                mc.emit_end_barrier = true;
                mc.base_msg_id = 0x18;

                if (has_next_attn && single_grp) {
                    // Single cmd_group super-fusion: MoE_FFN_{step-1} + Attn_{step} + Router_{step}!
                    MultiCoreCmdBuffer merged(rt->topology());
                    emit_moe_ffn_decode_4core(merged, mc);
                    uint16_t msg = 0x20;
                    MoeAttnCbParams cbn = cb0;
                    cbn.skip_start_barrier = true;
                    TransformerLayerConfig tcfg;
                    fill_moe_attn_layer_cfg(ctx, g, step, 1u, kv_bucket, max_seq,
                                            n_heads, n_kv_heads, head_dim, rotary_dim,
                                            nlayout, rlayout, wbuf0, kv_buf, rec_buf,
                                            aux, gdn_conv4_layer_offs[step], cbn, tcfg);
                    emit_transformer_attn_and_resnorm_4core(merged, tcfg, msg);
                    emit_moe_layer_router_step(merged, g, step, 1u, nlayout, aux, msg);
                    merged.finalize();
                    if (g.layers[step].is_gdn) {
                        merged.patch_addresses(PatchRole::Weight, 13u, aux.layers[step].gdn_conv_w_off, kSlotGdnConvW);
                    }
                    built.launch_cmds[step] = detail::StaticProgram::upload(*rt, merged, ctx.opt_mmap_ion);
                } else {
                    MultiCoreCmdBuffer moe_cmd(rt->topology());
                    emit_moe_ffn_decode_4core(moe_cmd, mc);
                    moe_cmd.finalize();

                    MultiCoreCmdBuffer tail_cmd(rt->topology());
                    if (has_next_attn) {
                        uint16_t msg = 0x18;
                        TransformerLayerConfig tcfg;
                        fill_moe_attn_layer_cfg(ctx, g, step, 1u, kv_bucket, max_seq,
                                                n_heads, n_kv_heads, head_dim, rotary_dim,
                                                nlayout, rlayout, wbuf0, kv_buf, rec_buf,
                                                aux, gdn_conv4_layer_offs[step], cb0, tcfg);
                        emit_transformer_attn_and_resnorm_4core(tail_cmd, tcfg, msg);
                        emit_moe_layer_router_step(tail_cmd, g, step, 1u, nlayout, aux, msg);
                        tail_cmd.finalize();
                        if (g.layers[step].is_gdn) {
                            tail_cmd.patch_addresses(PatchRole::Weight, 13u, aux.layers[step].gdn_conv_w_off, kSlotGdnConvW);
                        }
                    } else {
                        BufferContext* hb = nullptr;
                        RepackedTensorInfo hmeta;
                        if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                            throw std::runtime_error("cv84x6-ggml-moe: missing lm_head repacked meta");
                        }
                        OutputHeadConfig hc;
                        hc.M = 1u;
                        hc.hidden_size = g.hidden_size;
                        hc.vocab_size = g.vocab_size;
                        hc.lm_head_bits = hmeta.weight_bits;
                        hc.group_size = hmeta.group_size;
                        hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                        hc.rms_eps = g.output_norm_eps;
                        hc.has_output_bias = (g.lm_head_b != nullptr);
                        hc.skip_start_barrier = single_grp;
                        hc.tag_input = kTagActNeuron;
                        hc.offset_input = nlayout.hidden;
                        hc.tag_norm_tmp = kTagActNeuron;
                        hc.offset_norm_tmp = nlayout.norm;
                        hc.tag_head_weights = kTagLayerWeights;
                        hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                        hc.offset_lm_head_w = hmeta.w_offset;
                        hc.offset_lm_head_q = hmeta.q_offset;
                        if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                        hc.tag_logits = kTagLogitsOut;
                        hc.offset_logits = 0;
                        tail_cmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                    }
                    std::vector<const MultiCoreCmdBuffer*> grp_ptrs = {&moe_cmd, &tail_cmd};
                    built.launch_cmds[step] = detail::StaticProgram::upload(*rt, grp_ptrs, ctx.opt_mmap_ion);
                }
            }

            auto ins = ctx.moe_decode_plans.emplace(plan_key, std::move(built));
            ctx.moe_decode_lru.push_back(plan_key);
            plan = &ins.first->second;
        }

        const size_t need_neuron = static_cast<size_t>(plan->neuron_layout.total_bytes + plan->moe_scratch.total_bytes);
        const size_t rw_bytes = plan->routing_w_eu_padded
                                    ? align_up_sz(static_cast<size_t>(max_top_k) * kEuBytes, 256u)
                                    : align_up_sz(static_cast<size_t>(max_top_k) * sizeof(float), 256u);
        const size_t need_rope = static_cast<size_t>(plan->routing_w_off + rw_bytes);
        ensure_ion(ctx.neuron_ion, need_neuron);
        ensure_ion(ctx.rope_mask_ion, need_rope);
        ensure_ion(ctx.router_ion, static_cast<size_t>(plan->max_experts) * sizeof(float));
        ensure_ion(ctx.logits_ion, static_cast<size_t>(g.vocab_size) * sizeof(uint16_t));

        // Write single-token BF16 hidden state directly into mapped neuron_ion (zero S2D ioctl!)
        const size_t tok_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, 1u,
                                          g.hidden_size, g.tok_embd_scale, dst_bf16);
            } else {
                std::memcpy(dst_bf16, ctx.host_bf16_in.data(), tok_bytes);
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, tok_bytes);
        } else {
            if (use_fused_get_rows) {
                ctx.host_bf16_in.resize(g.hidden_size);
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, 1u,
                                          g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
            }
            ctx.neuron_ion.upload(ctx.host_bf16_in.data(), tok_bytes, plan->neuron_layout.hidden);
        }

        // Fill RoPE cos/sin + causal mask directly in mapped rope_mask_ion (with 4B incremental update!)
        const uint32_t strm0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] / max_seq);
        const uint32_t local_c0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % max_seq);
        const uint64_t kv_epoch = kv_buf->clear_epoch.load(std::memory_order_relaxed);
        const bool simple_causal_m1 = n_kv_streams == 1u &&
            mask_view.simple_decode(local_c0, ctx.host_pos_buf[0]);
        uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (mapped_rope) {
            auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), 1u, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          1u, first_fa->head_dim, cos_p, sin_p);
            }
            if (simple_causal_m1) {
                const bool can_incr_mask =
                    ctx.opt_incr_rope &&
                    ctx.last_mask_ion_addr == ctx.rope_mask_ion.device_addr() &&
                    ctx.last_mask_kv_epoch == kv_epoch &&
                    ctx.last_mask_kv_bucket == kv_bucket &&
                    local_c0 == ctx.last_mask_pos + 1u &&
                    local_c0 < kv_bucket;
                if (can_incr_mask) {
                    mask_p[local_c0] = 0.0f;
                    ctx.rope_mask_ion.flush(plan->rope_layout.cos_off, static_cast<size_t>(half_R) * sizeof(float));
                    ctx.rope_mask_ion.flush(plan->rope_layout.sin_off, static_cast<size_t>(half_R) * sizeof(float));
                    ctx.rope_mask_ion.flush(plan->rope_layout.mask_off + static_cast<size_t>(local_c0) * sizeof(float),
                                            sizeof(float));
                } else {
                    for (uint32_t k = 0; k < kv_bucket; ++k) {
                        mask_p[k] = (k <= local_c0) ? 0.0f : -1e9f;
                    }
                    ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
                }
                ctx.last_mask_ion_addr = ctx.rope_mask_ion.device_addr();
                ctx.last_mask_kv_epoch = kv_epoch;
                ctx.last_mask_kv_bucket = kv_bucket;
                ctx.last_mask_pos = local_c0;
            } else {
                fill_mask_rows_for_tokens(tok0, kv_bucket, mask_p);
                ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
                ctx.last_mask_kv_bucket = 0;
            }
        } else {
            ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
            auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), 1u, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          1u, first_fa->head_dim, cos_p, sin_p);
            }
            fill_mask_rows_for_tokens(tok0, kv_bucket, mask_p);
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
            ctx.last_mask_kv_bucket = 0;
        }

        const uint64_t kv_read_base = kv_buf->base_addr + static_cast<uint64_t>(strm0) * kv_stream_bytes;
        const uint64_t kv_write_base = kv_read_base + static_cast<uint64_t>(local_c0) * first_fa->head_dim * 2ULL;

        // Build/refresh prebuilt zero-alloc MULTI_FULLNET payload templates when base ION addrs change
        const uint64_t addrs_hash =
            ctx.neuron_ion.device_addr() ^ (ctx.rope_mask_ion.device_addr() * 0x9e3779b97f4a7c15ULL) ^
            (ctx.router_ion.device_addr() << 7) ^ (ctx.logits_ion.device_addr() << 13) ^
            (kv_buf->base_addr << 3) ^ (gdn_conv4_run_base << 5) ^ (gdn_rec_run_base << 11) ^
            (wbuf0->base_addr << 17) ^ aux_base;
        if (plan->payload_addrs_hash != addrs_hash || plan->payload_tpls.size() != n_layers + 1u) {
            plan->payload_tpls.resize(n_layers + 1u);
            plan->payload_per_core_sz.resize(n_layers + 1u);
            plan->payload_kv_r_idx.assign(n_layers + 1u, -1);
            plan->payload_kv_w_idx.assign(n_layers + 1u, -1);
            plan->payload_exp_idx.assign(n_layers + 1u, -1);
            for (size_t step = 0; step <= n_layers; ++step) {
                MultiFullnetRequest req;
                req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
                if (step > 0) {
                    const auto& pl = g.layers[step - 1u];
                    plan->payload_exp_idx[step] = static_cast<int32_t>(req.inputs.size());
                    for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(plan->gu_tags[step][s], 0), 0});
                        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(plan->down_tags[step][s], 0), 0});
                    }
                }
                if (step < n_layers) {
                    if (g.layers[step].is_gdn) {
                        req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                        req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    } else {
                        plan->payload_kv_r_idx[step] = static_cast<int32_t>(req.inputs.size());
                        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                        plan->payload_kv_w_idx[step] = static_cast<int32_t>(req.inputs.size());
                        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
                    }
                    req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                } else {
                    req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                }
                plan->launch_cmds[step].fill_request(req);
                plan->payload_tpls[step] = build_multi_fullnet_payload(req);
                plan->payload_per_core_sz[step] = plan->payload_tpls[step].size() / rt->num_cores();
            }
            plan->payload_addrs_hash = addrs_hash;
        }

        const uint32_t pl_nc = rt->num_cores();
        auto patch_payload_input_u64 = [pl_nc](std::vector<uint8_t>& pl_buf, size_t per_core_sz,
                                               int32_t inp_idx, uint64_t val) {
            const size_t rel = 4u + static_cast<size_t>(inp_idx) * 20u;
            for (uint32_t c = 0; c < pl_nc; ++c) {
                std::memcpy(pl_buf.data() + static_cast<size_t>(c) * per_core_sz + rel, &val, sizeof(val));
            }
        };

        const bool do_prof = env_flag("CV84X6_MOE_PROFILE");
        const bool do_wf = env_flag("CV84X6_MOE_WATERFALL");
        double t_launch0_ms = 0.0, t_route_ms = 0.0, t_steps_ms = 0.0;
        double t_d2s_ms = 0.0, t_topk_ms = 0.0, t_s2d_ms = 0.0, t_gdn_steps_ms = 0.0, t_fa_steps_ms = 0.0, t_head_step_ms = 0.0;
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };

        // Launch 0: Attn_0 + ResNorm_0 + Router_0
        {
            const double t0 = (do_prof || do_wf) ? now_ms() : 0.0;
            auto& p0 = plan->payload_tpls[0];
            if (plan->payload_kv_r_idx[0] >= 0) {
                patch_payload_input_u64(p0, plan->payload_per_core_sz[0], plan->payload_kv_r_idx[0], kv_read_base);
                patch_payload_input_u64(p0, plan->payload_per_core_sz[0], plan->payload_kv_r_idx[0] + 1, kv_read_base);
                patch_payload_input_u64(p0, plan->payload_per_core_sz[0], plan->payload_kv_w_idx[0], kv_write_base);
                patch_payload_input_u64(p0, plan->payload_per_core_sz[0], plan->payload_kv_w_idx[0] + 1, kv_write_base);
            }
            rt->launch_async(p0);
            rt->sync();
            ctx.stats.multi_fullnet_launches++;
            if (do_prof || do_wf) t_launch0_ms += now_ms() - t0;
        }

        // Launches 1 .. n_layers (Zero-alloc prebuilt payload super-fusion!)
        const float* mapped_router =
            ctx.opt_mmap_ion ? static_cast<const float*>(ctx.router_ion.map()) : nullptr;
        std::array<float, 64> rw_eu_tmp{};

        for (size_t step = 1; step <= n_layers; ++step) {
            const double tr0 = (do_prof || do_wf) ? now_ms() : 0.0;
            const size_t prev_l = step - 1u;
            const auto& pl = g.layers[prev_l];
            const auto& mw = moe_w[prev_l];
            const uint32_t E = pl.moe.n_experts;

            const float* scores_ptr = nullptr;
            if (mapped_router) {
                ctx.router_ion.invalidate(0, static_cast<size_t>(E) * sizeof(float));
                scores_ptr = mapped_router;
            } else {
                host_router_scores.resize(E);
                ctx.router_ion.download(host_router_scores.data(), static_cast<size_t>(E) * sizeof(float), 0);
                scores_ptr = host_router_scores.data();
            }
            const double tr_d2s = do_wf ? now_ms() : 0.0;
            if (do_wf) t_d2s_ms += tr_d2s - tr0;

            MoeRoutingParams rp;
            rp.n_experts = E;
            rp.top_k = pl.moe.top_k;
            rp.gating_func = pl.moe.gating_func;
            rp.normalize_weights = pl.moe.normalize_weights;
            rp.norm_eps = pl.moe.norm_eps;
            rp.clamp_min = pl.moe.clamp_min;
            rp.weights_scale = pl.moe.weights_scale;
            const bool npu_gated = (rp.gating_func == MoeGatingFunc::Softmax ||
                                    rp.gating_func == MoeGatingFunc::Sigmoid);
            const float* bias_ptr = aux.layers[prev_l].exp_probs_b_host.empty()
                                        ? nullptr
                                        : aux.layers[prev_l].exp_probs_b_host.data();
            MoeRouteResult route = moe_route_tokens(scores_ptr, 1u, rp,
                                                    /*scores_are_probs=*/npu_gated, bias_ptr);
            const double tr_topk = do_wf ? now_ms() : 0.0;
            if (do_wf) t_topk_ms += tr_topk - tr_d2s;

            if (plan->routing_w_eu_padded) {
                const size_t n_f32 = static_cast<size_t>(pl.moe.top_k) * 8u;
                float* dst_rw = mapped_rope
                                    ? reinterpret_cast<float*>(mapped_rope + plan->routing_w_off)
                                    : rw_eu_tmp.data();
                for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                    const float wv = route.expert_weights[s];
                    for (uint32_t lane = 0; lane < 8u; ++lane) dst_rw[s * 8u + lane] = wv;
                }
                if (mapped_rope) {
                    ctx.rope_mask_ion.flush(plan->routing_w_off, n_f32 * sizeof(float));
                } else {
                    ctx.rope_mask_ion.upload(rw_eu_tmp.data(), n_f32 * sizeof(float),
                                             static_cast<size_t>(plan->routing_w_off));
                }
            } else {
                ctx.rope_mask_ion.upload(route.expert_weights.data(),
                                         static_cast<size_t>(pl.moe.top_k) * sizeof(float),
                                         static_cast<size_t>(plan->routing_w_off));
            }

            auto& pstep = plan->payload_tpls[step];
            const size_t pcsz = plan->payload_per_core_sz[step];
            const int32_t exp_i0 = plan->payload_exp_idx[step];
            for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                const uint64_t eid = route.expert_ids[s];
                patch_payload_input_u64(pstep, pcsz, exp_i0 + static_cast<int32_t>(2u * s),
                                        wbuf0->base_addr + eid * mw.stride_gate);
                patch_payload_input_u64(pstep, pcsz, exp_i0 + static_cast<int32_t>(2u * s + 1u),
                                        wbuf0->base_addr + eid * mw.stride_down);
            }
            if (plan->payload_kv_r_idx[step] >= 0) {
                patch_payload_input_u64(pstep, pcsz, plan->payload_kv_r_idx[step], kv_read_base);
                patch_payload_input_u64(pstep, pcsz, plan->payload_kv_r_idx[step] + 1, kv_read_base);
                patch_payload_input_u64(pstep, pcsz, plan->payload_kv_w_idx[step], kv_write_base);
                patch_payload_input_u64(pstep, pcsz, plan->payload_kv_w_idx[step] + 1, kv_write_base);
            }
            const double tr1 = (do_prof || do_wf) ? now_ms() : 0.0;
            if (do_prof || do_wf) {
                t_route_ms += tr1 - tr0;
                if (do_wf) t_s2d_ms += tr1 - tr_topk;
            }

            rt->launch_async(pstep);
            rt->sync();
            ctx.stats.multi_fullnet_launches++;
            if (do_prof || do_wf) {
                const double dt = now_ms() - tr1;
                t_steps_ms += dt;
                if (do_wf) {
                    if (step == n_layers) t_head_step_ms += dt;
                    else if (g.layers[step].is_gdn) t_gdn_steps_ms += dt;
                    else t_fa_steps_ms += dt;
                }
            }
        }
        if (do_prof || do_wf) {
            std::fprintf(stderr,
                         "[cv84x6-moe-prof] decode M=1 mode=%d p2tn=%u bf16_gdn=%d sgrp=%d: "
                         "launch0=%.3fms route=%.3fms(d2s=%.3f,topk=%.3f,s2d+patch=%.3f) "
                         "steps=%.3fms(gdn+moe=%.3f,fa+moe=%.3f,head+moe=%.3f) total=%.3fms\n",
                         static_cast<int>(dec_mode), p2_tn, gdn_fp32 ? 0 : 1, single_grp ? 1 : 0,
                         t_launch0_ms, t_route_ms, t_d2s_ms, t_topk_ms, t_s2d_ms,
                         t_steps_ms, t_gdn_steps_ms, t_fa_steps_ms, t_head_step_ms,
                         t_launch0_ms + t_route_ms + t_steps_ms);
        }

        // One-shot isolated microsecond silicon waterfall probe when CV84X6_MOE_WATERFALL=2
        // (times isolated GDN, FA, Router, MoE-Routed-P1, MoE-Routed-P2, SharedExp, LM-Head safely
        //  on dummy scratch outputs without disturbing real KV/GDN state!)
        if (env_int("CV84X6_MOE_WATERFALL", 0) >= 2 && !ctx.probed_host && local_c0 >= 8u) {
            ctx.probed_host = true;
            auto bench_cmd = [&](const MultiCoreCmdBuffer& cbuf, const MultiFullnetRequest& base_req, int reps) -> double {
                detail::StaticProgram up = detail::StaticProgram::upload(*rt, cbuf, ctx.opt_mmap_ion);
                MultiFullnetRequest rq = base_req;
                up.fill_request(rq);
                rt->launch_sync(rq); // warmup
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) rt->launch_sync(rq);
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                return us / reps;
            };
            MultiFullnetRequest base_rq;
            base_rq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            base_rq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            base_rq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            base_rq.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
            base_rq.inputs.push_back({kv_read_base, make_tagged_addr(kTagKvKRead, 0), 0});
            base_rq.inputs.push_back({kv_read_base, make_tagged_addr(kTagKvVRead, 0), 0});
            base_rq.inputs.push_back({kv_write_base, make_tagged_addr(kTagKvKWrite, 0), 0});
            base_rq.inputs.push_back({kv_write_base, make_tagged_addr(kTagKvVWrite, 0), 0});
            if (n_gdn_layers > 0) {
                base_rq.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                base_rq.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            }
            base_rq.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
            // A probe reruns lm_head with synthetic activations. Keep the
            // pending graph result intact until GGML materializes its logits.
            auto probe_logits = rt->alloc_ion(ctx.logits_ion.size());
            base_rq.outputs.push_back({probe_logits.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});

            // 1. Router only
            double router_us = 0.0;
            {
                MultiCoreCmdBuffer rc(rt->topology());
                uint16_t m = 0x18;
                emit_moe_layer_router_step(rc, g, 0, 1u, plan->neuron_layout, aux, m);
                rc.finalize();
                router_us = bench_cmd(rc, base_rq, 10);
            }
            // 2. Full MoE FFN (routed + shared) vs Routed-only vs Shared-only
            double moe_full_us = 0.0, moe_routed_us = 0.0, moe_shexp_us = 0.0;
            {
                const auto& pl = g.layers[0];
                const auto& mw = moe_w[0];
                MultiFullnetRequest mrq;
                mrq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                mrq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                mrq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                std::array<uint8_t, 8> gu_t = {16, 17, 18, 19, 20, 21, 22, 23};
                std::array<uint8_t, 8> dn_t = {24, 25, 26, 27, 28, 29, 14, 15};
                for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                    mrq.inputs.push_back({wbuf0->base_addr + static_cast<uint64_t>(s) * mw.stride_gate,
                                          make_tagged_addr(gu_t[s], 0), 0});
                    mrq.inputs.push_back({wbuf0->base_addr + static_cast<uint64_t>(s) * mw.stride_down,
                                          make_tagged_addr(dn_t[s], 0), 0});
                }
                auto make_mc = [&](bool with_sh) {
                    MoeFfnDecodeConfig mc;
                    mc.hidden_size = g.hidden_size;
                    mc.ffn_exp_size = pl.moe.ffn_exp_size;
                    mc.group_size = mw.group_size;
                    mc.gate_bits = mw.gate_bits;
                    mc.up_bits = mw.up_bits;
                    mc.down_bits = mw.down_bits;
                    mc.gate_sym_zp = mw.gate_sym_zp;
                    mc.up_sym_zp = mw.up_sym_zp;
                    mc.down_sym_zp = mw.down_sym_zp;
                    mc.slots.resize(pl.moe.top_k);
                    for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                        mc.slots[s].tag_gate_w = gu_t[s]; mc.slots[s].tag_gate_q = gu_t[s];
                        mc.slots[s].tag_up_w = gu_t[s];   mc.slots[s].tag_up_q = gu_t[s];
                        mc.slots[s].tag_down_w = dn_t[s]; mc.slots[s].tag_down_q = dn_t[s];
                        mc.slots[s].offset_gate_w = mw.gate_w; mc.slots[s].offset_gate_q = mw.gate_q;
                        mc.slots[s].offset_up_w = mw.up_w;     mc.slots[s].offset_up_q = mw.up_q;
                        mc.slots[s].offset_down_w = mw.down_w; mc.slots[s].offset_down_q = mw.down_q;
                    }
                    mc.tag_routing_w = kTagRopeMask;
                    mc.offset_routing_w = plan->routing_w_off;
                    mc.routing_w_eu_padded = plan->routing_w_eu_padded;
                    mc.has_shared_expert = with_sh && mw.has_shared;
                    mc.has_shared_gate = with_sh && mw.has_shared_gate;
                    mc.ffn_shexp_size = pl.moe.ffn_shexp_size;
                    mc.shexp_gate_bits = mw.sh_gate_bits; mc.shexp_up_bits = mw.sh_up_bits; mc.shexp_down_bits = mw.sh_down_bits;
                    mc.shexp_gate_sym_zp = mw.sh_gate_sym_zp; mc.shexp_up_sym_zp = mw.sh_up_sym_zp; mc.shexp_down_sym_zp = mw.sh_down_sym_zp;
                    mc.tag_shexp_weights = kTagLayerWeights;
                    mc.offset_shexp_gate_w = mw.sh_gate_w; mc.offset_shexp_gate_q = mw.sh_gate_q;
                    mc.offset_shexp_up_w = mw.sh_up_w;     mc.offset_shexp_up_q = mw.sh_up_q;
                    mc.offset_shexp_down_w = mw.sh_down_w; mc.offset_shexp_down_q = mw.sh_down_q;
                    mc.offset_shexp_gate_inp = mw.sh_gate_inp;
                    mc.shared_gate_bf16 = mw.sh_gate_bf16;
                    mc.tag_act = kTagActNeuron;
                    mc.offset_norm_x = plan->neuron_layout.norm;
                    mc.offset_hidden = plan->neuron_layout.proj_tmp; // scratch, doesn't touch real hidden!
                    mc.offset_moe_swiglu = plan->neuron_layout.total_bytes + plan->moe_scratch.packed_swiglu;
                    mc.offset_shexp_swiglu = plan->neuron_layout.total_bytes + plan->moe_scratch.shexp_swiglu;
                    mc.offset_ep_partial = plan->neuron_layout.total_bytes + plan->moe_scratch.ep_partial;
                    mc.fuse_residual_add = true;
                    mc.decode_mode = dec_mode;
                    mc.max_phase2_tn = p2_tn;
                    mc.emit_start_barrier = false;
                    mc.emit_end_barrier = true;
                    return mc;
                };
                MultiCoreCmdBuffer c_full(rt->topology()), c_routed(rt->topology());
                emit_moe_ffn_decode_4core(c_full, make_mc(true));   c_full.finalize();
                emit_moe_ffn_decode_4core(c_routed, make_mc(false)); c_routed.finalize();
                moe_full_us = bench_cmd(c_full, mrq, 10);
                moe_routed_us = bench_cmd(c_routed, mrq, 10);
                moe_shexp_us = std::max(0.0, moe_full_us - moe_routed_us);
            }
            // 3. OutputHead (OutputNorm + lm_head)
            double head_us = 0.0;
            {
                BufferContext* hb = nullptr;
                RepackedTensorInfo hmeta;
                if (resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                    OutputHeadConfig hc;
                    hc.M = 1u; hc.hidden_size = g.hidden_size; hc.vocab_size = g.vocab_size;
                    hc.lm_head_bits = hmeta.weight_bits; hc.group_size = hmeta.group_size;
                    hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                    hc.rms_eps = g.output_norm_eps; hc.has_output_bias = (g.lm_head_b != nullptr);
                    hc.tag_input = kTagActNeuron; hc.offset_input = plan->neuron_layout.proj_tmp;
                    hc.tag_norm_tmp = kTagActNeuron; hc.offset_norm_tmp = plan->neuron_layout.norm;
                    hc.tag_head_weights = kTagLayerWeights;
                    hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                    hc.offset_lm_head_w = hmeta.w_offset; hc.offset_lm_head_q = hmeta.q_offset;
                    if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                    hc.tag_logits = kTagLogitsOut; hc.offset_logits = 0;
                    MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                    head_us = bench_cmd(hcmd, base_rq, 5);
                }
            }
            // 4. Pure launch overhead (empty 1-barrier cmd)
            double launch_ovh_us = 0.0;
            {
                MultiCoreCmdBuffer noop(rt->topology());
                noop.emit_all_cores_barrier(0x18);
                noop.finalize();
                launch_ovh_us = bench_cmd(noop, base_rq, 20);
            }
            const size_t n_fa_layers = n_layers - n_gdn_layers;
            const double pure_router_us = std::max(0.0, router_us - launch_ovh_us);
            const double pure_moe_routed_us = std::max(0.0, moe_routed_us - launch_ovh_us);
            const double pure_moe_full_us = std::max(0.0, moe_full_us - launch_ovh_us);
            const double pure_head_us = std::max(0.0, head_us - launch_ovh_us);
            const size_t gdn_steps = (n_gdn_layers > 0 && g.layers[0].is_gdn) ? (n_gdn_layers - 1u) : n_gdn_layers;
            const size_t fa_steps = (n_fa_layers > 0 && !g.layers[0].is_gdn) ? (n_fa_layers - 1u) : n_fa_layers;
            const double per_gdn_attn_us =
                (gdn_steps > 0u) ? ((t_gdn_steps_ms * 1000.0) / gdn_steps - launch_ovh_us - pure_moe_full_us - pure_router_us) : 0.0;
            const double per_fa_attn_us =
                (fa_steps > 0u) ? ((t_fa_steps_ms * 1000.0) / fa_steps - launch_ovh_us - pure_moe_full_us - pure_router_us) : 0.0;
            std::fprintf(stderr,
                         "[cv84x6-moe-waterfall] M=1 mode=%d p2tn=%u bf16_gdn=%d: "
                         "per_layer_pure: gdn_attn=%.1fus(x%zu=%.2fms) fa_attn=%.1fus(x%zu=%.2fms) "
                         "router=%.1fus(x%zu=%.2fms) moe_routed=%.1fus(x%zu=%.2fms) "
                         "shexp=%.1fus(x%zu=%.2fms) lm_head=%.1fus host_route=%.2fms launch_ovh=%.1fus(x%zu=%.2fms)\n",
                         static_cast<int>(dec_mode), p2_tn, gdn_fp32 ? 0 : 1,
                         per_gdn_attn_us, n_gdn_layers, per_gdn_attn_us * n_gdn_layers / 1000.0,
                         per_fa_attn_us, n_fa_layers, per_fa_attn_us * n_fa_layers / 1000.0,
                         pure_router_us, n_layers, pure_router_us * n_layers / 1000.0,
                         pure_moe_routed_us, n_layers, pure_moe_routed_us * n_layers / 1000.0,
                         moe_shexp_us, n_layers, moe_shexp_us * n_layers / 1000.0,
                         pure_head_us, t_route_ms,
                         launch_ovh_us, n_layers + 1u, launch_ovh_us * (n_layers + 1u) / 1000.0);
        }

        if (state.gdn_is_replay || g.h_nextn_dev) nextn.publish(plan->neuron_layout);
        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::ReadyIon;
        pe.n_outputs = 1u;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        nextn.attach_pending_logits(g.logits_tensor, std::move(pe));

        if (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) {
            run_moe_sampling_tail(1u);
        } else if (!g.sampled_rows.empty()) {
            finish_moe_greedy_argmax_rows(1u, g.vocab_size);
        }

        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ========================================================================
    // FAST PATH 2: Continuous Batching Batched Decode (B = 2..8)!
    //   - Deduplicated expert-union bucketing: shared experts read ONCE for m in {2..8} tokens!
    //   - Full B x weight reuse on GDN/FA/SharedExp/Router/lm_head!
    //   - Static pre-uploaded SharedExp launched async while ARM 4 cores route & build routed MoE!
    //   - 16 collision-free KV tags + Multi-slot BF16 GDN + Multi-row --backend-sampling!
    // ========================================================================
    if (eligible_moe_cb_decode) {
        std::vector<uint32_t> all_toks(g.M);
        for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
        auto compact = compact_decode_rows(ctx, g.M, n_kv_streams, max_seq, mask_cols,
                                           has_kv_rows, kv_rows_slices, shifted);
        if (shifted) kv_buf->order_rows(compact);
        const uint32_t need = compact.longest ? compact.longest : compute_max_active_kv_for_tokens(all_toks) + 1u;
        const uint32_t kv_bucket = choose_kv_bucket(need, max_seq);
        const bool per_stream_read = (n_kv_streams > 1u);
        const bool per_token_write = true;
        const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
        // In CB decode (B<=8), static pre-uploaded SharedExp launched async right after Router
        // overlaps NPU SharedExp execution with ARM route + Wave-0 JIT (measured -4.5ms/step on Qwen3.6 B=8)!
        const bool static_shexp = !env_flag("CV84X6_MOE_CB_NO_STATIC_SHEXP");
        // At larger B the extra command-copy traffic can cost more than the
        // submission it replaces. Preserve FIFO overlap for those batches.
        const bool device_topk = all_moe_sliced && !env_flag("CV84X6_MOE_HOST_ROUTE") &&
                                 !env_flag("CV84X6_MOE_CB_HOST_TOPK");
        const size_t id_base = align_up_sz(static_cast<size_t>(g.M) * max_experts * sizeof(float), 64u);
        const size_t weight_base = id_base + static_cast<size_t>(g.M) * max_top_k * kEuBytes;
        const size_t route_bytes = device_topk ? weight_base + (weight_base - id_base) : id_base;
        const bool pair_cb = g.M <= 4u && ctx.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD") &&
                             !env_flag("CV84X6_MOE_NO_CB_PAIR");

        uint64_t plan_key = g.structural_hash ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(g.M) << 32) ^
                            (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48) ^
                            (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 50) ^
                            (static_cast<uint64_t>(static_shexp ? 1u : 0u) << 51) ^
                            (static_cast<uint64_t>(pair_cb) << 52) ^
                            (static_cast<uint64_t>(device_topk) << 53) ^
                            0x4D4F4543ULL;
        plan_key ^= (static_cast<uint64_t>(compact.rows != 0) << 60);

        CachedMoePrefillAttnPlan* plan = nullptr;
        auto it = ctx.moe_prefill_plans.find(plan_key);
        if (it != ctx.moe_prefill_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.moe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans &&
                !ctx.moe_prefill_lru.empty()) {
                uint64_t ev = ctx.moe_prefill_lru.front();
                ctx.moe_prefill_lru.pop_front();
                ctx.moe_prefill_plans.erase(ev);
            }

            NeuronLayout nlayout = plan_neuron_layout(
                g.M, g.hidden_size, plan_ffn_size,
                n_heads ? n_heads : 16u, n_kv_heads ? n_kv_heads : 4u, head_dim ? head_dim : 128u,
                any_attn_gate, gdn_nk, gdn_nv, gdn_hd, /*allocate_gate_up=*/any_dense_needs_gate_up,
                any_sep_attn_gate);
            MoeScratchLayout mscratch = plan_moe_scratch_layout(
                g.M, g.hidden_size, max_ffn_exp, max_top_k, max_ffn_shexp);
            RopeMaskLayout rlayout = plan_rope_mask_layout(g.M, rotary_dim, kv_bucket, false, compact.rows);

            CachedMoePrefillAttnPlan built;
            built.neuron_layout = nlayout;
            built.moe_scratch = mscratch;
            built.rope_layout = rlayout;
            built.chunk_M = g.M;
            built.kv_bucket = kv_bucket;
            built.max_experts = max_experts;
            built.fa_n_streams = g.M;
            built.fa_per_stream_kv_read = per_stream_read;
            built.fa_per_token_kv_write = per_token_write;
            built.has_head = true;
            built.attn_router_cmds.resize(n_layers);
            built.shexp_cmds.resize(n_layers);
            built.cb_tails.resize(n_layers);

            MoeAttnCbParams cb;
            cb.fa_n_streams = g.M;
            cb.fa_per_stream_kv_read = per_stream_read;
            cb.fa_per_token_kv_write = per_token_write;
            cb.gdn_n_seqs = (n_gdn_layers > 0) ? gdn_n_seqs : 1u;
            cb.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
            cb.gdn_rec_slot_stride = gdn_rec_slot_bytes;

            for (size_t i = 0; i < n_layers; ++i) {
                MultiCoreCmdBuffer cmd(rt->topology());
                uint16_t msg = 0x18;
                TransformerLayerConfig tcfg;
                fill_moe_attn_layer_cfg(ctx, g, i, g.M, kv_bucket, max_seq,
                                        n_heads, n_kv_heads, head_dim, rotary_dim,
                                        nlayout, rlayout, wbuf0, kv_buf, rec_buf,
                                        aux, gdn_conv4_layer_offs[i], cb, tcfg);
                emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                if (!g.layers[i].is_moe) {
                    emit_transformer_ffn_4core(cmd, tcfg, msg);
                } else if (device_topk) {
                    auto rtk = make_router_topk(g, aux, i, nlayout);
                    rtk.M = g.M;
                    rtk.tag_scratch = 11u;
                    rtk.offset_top_idx_eu = id_base;
                    rtk.offset_top_w_eu = weight_base;
                    emit_moe_router_topk_4core(cmd, rtk, msg);
                } else {
                    emit_moe_layer_router_step(cmd, g, i, g.M, nlayout, aux, msg);
                }
                cmd.finalize();
                if (g.layers[i].is_gdn) {
                    cmd.patch_addresses(PatchRole::Weight, 13u, aux.layers[i].gdn_conv_w_off, kSlotGdnConvW);
                }
                if (pair_cb && i > 0u && g.layers[i - 1u].is_moe) {
                    built.cb_tails[i] = std::move(cmd);
                } else {
                    built.attn_router_cmds[i] = detail::StaticProgram::share(*rt, cmd, ctx.opt_mmap_ion);
                }

                if (g.layers[i].is_moe && static_shexp && moe_w[i].has_shared) {
                    const auto sc = shared_expert_config(g, i, moe_w[i], g.M, nlayout, mscratch);
                    MultiCoreCmdBuffer shc(rt->topology());
                    emit_moe_shared_expert_prefill_4core(shc, sc);
                    shc.finalize();
                    built.shexp_cmds[i] = detail::StaticProgram::share(*rt, shc, ctx.opt_mmap_ion);
                }
            }

            BufferContext* hb = nullptr;
            RepackedTensorInfo hmeta;
            if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                return GGML_STATUS_FAILED;
            }
            OutputHeadConfig hc;
            hc.M = g.M;
            hc.hidden_size = g.hidden_size;
            hc.vocab_size = g.vocab_size;
            hc.lm_head_bits = hmeta.weight_bits;
            hc.group_size = hmeta.group_size;
            hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
            hc.rms_eps = g.output_norm_eps;
            hc.has_output_bias = (g.lm_head_b != nullptr);
            hc.tag_input = kTagActNeuron;
            hc.offset_input = nlayout.hidden;
            hc.tag_norm_tmp = kTagActNeuron;
            hc.offset_norm_tmp = nlayout.norm;
            hc.tag_head_weights = kTagLayerWeights;
            hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
            hc.offset_lm_head_w = hmeta.w_offset;
            hc.offset_lm_head_q = hmeta.q_offset;
            if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
            hc.tag_logits = kTagLogitsOut;
            hc.offset_logits = 0;
            MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
            built.head_cmd = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);

            auto ins = ctx.moe_prefill_plans.emplace(plan_key, std::move(built));
            ctx.moe_prefill_lru.push_back(plan_key);
            plan = &ins.first->second;
        }

        const uint64_t moe_base = plan->neuron_layout.total_bytes;
        ensure_ion(ctx.neuron_ion, static_cast<size_t>(moe_base + plan->moe_scratch.total_bytes));
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        ensure_ion(ctx.router_ion, route_bytes);
        ensure_ion(ctx.logits_ion, static_cast<size_t>(g.M) * g.vocab_size * sizeof(uint16_t));
        ctx.last_mask_kv_bucket = 0;

        // Write [B, hidden] BF16 hidden states directly into mapped neuron_ion
        const size_t tok_bytes = static_cast<size_t>(g.M) * g.hidden_size * sizeof(uint16_t);
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, dst_bf16);
            } else {
                std::memcpy(dst_bf16, ctx.host_bf16_in.data(), tok_bytes);
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, tok_bytes);
        } else {
            if (use_fused_get_rows) {
                ctx.host_bf16_in.resize(static_cast<size_t>(g.M) * g.hidden_size);
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
            }
            ctx.neuron_ion.upload(ctx.host_bf16_in.data(), tok_bytes, plan->neuron_layout.hidden);
        }

        // Fill RoPE + multi-seq attention mask into mapped rope_mask_ion
        uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (mapped_rope) {
            auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          g.M, first_fa->head_dim, cos_p, sin_p);
            }
            if (compact.rows) {
                compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                    mapped_rope + plan->rope_layout.kv_rows_off));
            } else {
                fill_mask_rows_for_tokens(all_toks, kv_bucket, mask_p);
            }
            ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
        } else {
            ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
            auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
            compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                      g.M, first_fa->head_dim, cos_p, sin_p);
            if (compact.rows) {
                compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                    ctx.host_rope_buf.data() + plan->rope_layout.kv_rows_off));
            } else {
                fill_mask_rows_for_tokens(all_toks, kv_bucket, mask_p);
            }
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
        }

        auto make_cb_attn_req = [&](size_t li) {
            MultiFullnetRequest req;
            req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
            if (g.layers[li].is_gdn) {
                req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            } else {
                if (per_stream_read) {
                    for (uint32_t s = 0; s < g.M; ++s) {
                        uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / max_seq);
                        req.inputs.push_back({kv_buf->base_addr + static_cast<uint64_t>(strm) * kv_stream_bytes,
                                              make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                    }
                } else {
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                }
                for (uint32_t s = 0; s < g.M; ++s) {
                    uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / max_seq);
                    uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[s] % max_seq);
                    uint64_t w_shift = static_cast<uint64_t>(strm) * kv_stream_bytes +
                                       static_cast<uint64_t>(local_c) * first_fa->head_dim * 2ULL;
                    req.inputs.push_back({kv_buf->base_addr + w_shift,
                                          make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                }
            }
            req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
            if (plan->attn_router_cmds[li]) plan->attn_router_cmds[li]->fill_request(req);
            return req;
        };

        const bool do_prof = env_flag("CV84X6_MOE_PROFILE");
        const bool vec_s4 = !env_flag("CV84X6_MOE_NO_VEC_SCATTER");
        const bool cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZEROBUBBLE");
        double tp_jit = 0.0, tp_up = 0.0, tp_npu = 0.0;
        size_t tot_buckets = 0, tot_bdc_b = 0, tot_gdma_b = 0;
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };

        // Launch Layer 0 Attn + Router
        {
            const double t0 = do_prof ? now_ms() : 0.0;
            rt->launch_sync(make_cb_attn_req(0));
            ctx.stats.multi_fullnet_launches++;
            if (do_prof) tp_npu += now_ms() - t0;
        }

        const float* mapped_router =
            ctx.opt_mmap_ion ? static_cast<const float*>(ctx.router_ion.map()) : nullptr;
        MultiCoreCmdBuffer moe_cmd(rt->topology());

        for (size_t i = 0; i < n_layers; ++i) {
            const auto& l = g.layers[i];
            if (!l.is_moe) {
                const double tn0 = do_prof ? now_ms() : 0.0;
                if (i + 1u < n_layers) {
                    rt->launch_sync(make_cb_attn_req(i + 1u));
                    ctx.stats.multi_fullnet_launches++;
                } else {
                    MultiFullnetRequest hreq;
                    hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                    plan->head_cmd.fill_request(hreq);
                    rt->launch_sync(hreq);
                    ctx.stats.multi_fullnet_launches++;
                }
                if (do_prof) tp_npu += now_ms() - tn0;
                continue;
            }
            const auto& mw = moe_w[i];
            const uint32_t E = l.moe.n_experts;

            // Overlap: launch static SharedExp_i on NPU IMMEDIATELY while CPU routes & builds routed buckets!
            const bool launched_static_sh = static_shexp && mw.has_shared && plan->shexp_cmds[i];
            if (launched_static_sh) {
                MultiFullnetRequest sreq;
                sreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                sreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                plan->shexp_cmds[i]->fill_request(sreq);
                rt->launch_async(sreq);
                ctx.stats.multi_fullnet_launches++;
            }

            const double tr0 = do_prof ? now_ms() : 0.0;
            const float* scores_ptr = nullptr;
            const size_t sc_cnt = route_bytes / sizeof(float);
            if (mapped_router) {
                ctx.router_ion.invalidate(0, sc_cnt * sizeof(float));
                scores_ptr = mapped_router;
            } else {
                host_router_scores.resize(sc_cnt);
                ctx.router_ion.download(host_router_scores.data(), sc_cnt * sizeof(float), 0);
                scores_ptr = host_router_scores.data();
            }

            MoeRouteResult route;
            if (device_topk) {
                if (!std::all_of(scores_ptr, scores_ptr + static_cast<size_t>(g.M) * E,
                                 [](float v) { return std::isfinite(v); })) {
                    throw std::domain_error("non-finite batched MoE route");
                }
                const auto* data = reinterpret_cast<const uint8_t*>(scores_ptr);
                route = moe_bucket_topk(data + id_base, data + weight_base, g.M, E, l.moe.top_k, 16u);
            } else {
                MoeRoutingParams rp;
                rp.n_experts = E;
                rp.top_k = l.moe.top_k;
                rp.gating_func = l.moe.gating_func;
                rp.normalize_weights = l.moe.normalize_weights;
                rp.norm_eps = l.moe.norm_eps;
                rp.clamp_min = l.moe.clamp_min;
                rp.weights_scale = l.moe.weights_scale;
                const bool npu_gated = (rp.gating_func == MoeGatingFunc::Softmax ||
                                        rp.gating_func == MoeGatingFunc::Sigmoid);
                const float* bias_ptr = aux.layers[i].exp_probs_b_host.empty()
                                            ? nullptr
                                            : aux.layers[i].exp_probs_b_host.data();
                route = moe_route_tokens(scores_ptr, g.M, rp,
                                                        /*scores_are_probs=*/npu_gated, bias_ptr,
                                                        /*max_bucket_tm=*/16u);
            }
            tot_buckets += route.buckets.size();
            if (do_prof) tp_jit += now_ms() - tr0;

            MoeFfnPrefillConfig pc;
            pc.M = g.M;
            pc.hidden_size = g.hidden_size;
            pc.ffn_exp_size = l.moe.ffn_exp_size;
            pc.group_size = mw.group_size;
            pc.gate_bits = mw.gate_bits;
            pc.up_bits = mw.up_bits;
            pc.down_bits = mw.down_bits;
            pc.gate_sym_zp = mw.gate_sym_zp;
            pc.up_sym_zp = mw.up_sym_zp;
            pc.down_sym_zp = mw.down_sym_zp;
            pc.tag_weights = kTagLayerWeights;
            pc.base_gate_w = mw.gate_w;
            pc.base_gate_q = mw.gate_q;
            pc.stride_gate = mw.stride_gate;
            pc.base_up_w = mw.up_w;
            pc.base_up_q = mw.up_q;
            pc.stride_up = mw.stride_up;
            pc.base_down_w = mw.down_w;
            pc.base_down_q = mw.down_q;
            pc.stride_down = mw.stride_down;
            pc.gate_sliced = mw.gate_sliced;
            pc.up_sliced = mw.up_sliced;
            pc.down_sliced = mw.down_sliced;
            pc.has_shared_expert = mw.has_shared;
            pc.has_shared_gate = mw.has_shared_gate;
            pc.ffn_shexp_size = l.moe.ffn_shexp_size;
            pc.shexp_gate_bits = mw.sh_gate_bits;
            pc.shexp_up_bits = mw.sh_up_bits;
            pc.shexp_down_bits = mw.sh_down_bits;
            pc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
            pc.shexp_up_sym_zp = mw.sh_up_sym_zp;
            pc.shexp_down_sym_zp = mw.sh_down_sym_zp;
            pc.offset_shexp_gate_w = mw.sh_gate_w;
            pc.offset_shexp_gate_q = mw.sh_gate_q;
            pc.offset_shexp_up_w = mw.sh_up_w;
            pc.offset_shexp_up_q = mw.sh_up_q;
            pc.offset_shexp_down_w = mw.sh_down_w;
            pc.offset_shexp_down_q = mw.sh_down_q;
            pc.offset_shexp_gate_inp = mw.sh_gate_inp;
            pc.shared_gate_bf16 = mw.sh_gate_bf16;
            pc.tag_act = kTagActNeuron;
            pc.offset_norm_x = plan->neuron_layout.norm;
            pc.offset_hidden = plan->neuron_layout.hidden;
            pc.offset_packed_in = moe_base + plan->moe_scratch.packed_in;
            pc.offset_packed_swiglu = moe_base + plan->moe_scratch.packed_swiglu;
            pc.offset_packed_out = moe_base + plan->moe_scratch.packed_out;
            pc.offset_shexp_swiglu = moe_base + plan->moe_scratch.shexp_swiglu;
            pc.offset_shexp_out = moe_base + plan->moe_scratch.shexp_out;
            pc.offset_shexp_gate_f = moe_base + plan->moe_scratch.shexp_gate_f;
            pc.emit_stage1_gather = true;
            pc.emit_shared_expert = !launched_static_sh;
            pc.emit_stage4_scatter = true;
            pc.vectorize_scatter_64lane = vec_s4;
            pc.cross_bucket_zero_bubble = cb_zb;
            pc.fuse_residual_add = true;
            pc.emit_start_barrier = false;
            pc.emit_end_barrier = true;
            pc.base_msg_id = 0x18;

            // Static shared expert work can overlap host routing in either mode.
            // Pair with the next attention group, leaving the large head resident.
            const auto* tail = (pair_cb && i + 1u < n_layers && !plan->attn_router_cmds[i + 1u])
                                   ? &plan->cb_tails[i + 1u]
                                   : nullptr;
            MultiFullnetRequest mreq;
            assemble_and_make_moe_req(static_cast<int>(i & 1u), pc, route, moe_cmd, mreq,
                                      tp_jit, tp_up, tot_bdc_b, tot_gdma_b, do_prof, tail);

            const double tn0 = do_prof ? now_ms() : 0.0;
            if (tail) {
                auto bindings = make_cb_attn_req(i + 1u);
                mreq.inputs = std::move(bindings.inputs);
                mreq.outputs = std::move(bindings.outputs);
                rt->launch_sync(mreq);
                ctx.stats.multi_fullnet_launches++;
            } else if (i + 1u < n_layers) {
                rt->launch_async(mreq);
                rt->launch_sync(make_cb_attn_req(i + 1u));
                ctx.stats.multi_fullnet_launches += 2;
            } else {
                rt->launch_async(mreq);
                MultiFullnetRequest hreq;
                hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                plan->head_cmd.fill_request(hreq);
                rt->launch_sync(hreq);
                ctx.stats.multi_fullnet_launches += 2;
            }
            if (do_prof) tp_npu += now_ms() - tn0;
        }
        if (do_prof) {
            std::fprintf(stderr,
                         "[cv84x6-moe-prof] cb_decode B=%u: jit+route=%.2fms upload=%.2fms npu=%.2fms "
                         "total=%.2fms avg_uniq_exp=%.1f/layer bdc=%.1fMB gdma=%.1fMB\n",
                         g.M, tp_jit, tp_up, tp_npu, tp_jit + tp_up + tp_npu,
                         static_cast<double>(tot_buckets) / static_cast<double>(n_layers),
                         tot_bdc_b / 1e6, tot_gdma_b / 1e6);
        }

        if (state.gdn_is_replay || g.h_nextn_dev) nextn.publish(plan->neuron_layout);
        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::ReadyIon;
        pe.n_outputs = g.M;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        nextn.attach_pending_logits(g.logits_tensor, std::move(pe));

        if (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) {
            run_moe_sampling_tail(g.M);
        } else if (!g.sampled_rows.empty()) {
            finish_moe_greedy_argmax_rows(g.M, g.vocab_size);
        }

        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ========================================================================
    // PREFILL / MULTI-STREAM PREFILL / MIXED PREFILL+DECODE PATH:
    //   - Zero-copy direct-to-mapped-ION 4-core parallel command assembly + flush!
    //   - Static SharedExp async launch + 2-Wave CPU/NPU pipelining!
    //   - 64-lane vectorized double-buffered Stage 4 Scatter-Reduce + 16-lane Gather!
    //   - Supports single-stream, equal multi-stream (llama-perplexity n_seq=4!), & mixed batches!
    // ========================================================================
    ctx.last_mask_kv_bucket = 0;
    const bool need_h_nextn_all = g.h_nextn_dev || (state.gdn_is_replay && g.h_nextn_tensor);
    const bool want_all_outputs = !g.inp_out_ids || need_h_nextn_all;
    if (g.has_output_norm || g.has_lm_head) {
        const size_t rows = want_all_outputs ? g.M : g.n_outputs;
        ctx.pending_hidden_bf16.assign(rows * g.hidden_size, 0);
    }

    const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
    const bool static_shexp = !env_flag("CV84X6_MOE_NO_STATIC_SHEXP");
    const bool wave_split_en = !env_flag("CV84X6_MOE_NO_WAVE_SPLIT");
    const size_t wave_div = static_cast<size_t>(std::clamp(env_int("CV84X6_MOE_WAVE_DIV", 4), 2, 16));
    const bool vec_s4 = !env_flag("CV84X6_MOE_NO_VEC_SCATTER");
    const bool cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZEROBUBBLE");

    // Check equal multi-stream contiguous layout (e.g. llama-perplexity default n_seq=4!)
    bool is_equal_multistream = (n_kv_streams > 1u && graph_fa_streams <= GqaAttentionConfig::kMaxTagStreams);
    if (is_equal_multistream) {
        for (uint32_t s = 0; s < graph_fa_streams; ++s) {
            const int64_t k0 = ctx.host_kidxs_buf[s * graph_fa_tps];
            const uint32_t strm0 = static_cast<uint32_t>(k0 / max_seq);
            for (uint32_t ii = 1; ii < graph_fa_tps; ++ii) {
                const int64_t ki = ctx.host_kidxs_buf[s * graph_fa_tps + ii];
                if (ki != k0 + static_cast<int64_t>(ii) || static_cast<uint32_t>(ki / max_seq) != strm0) {
                    is_equal_multistream = false;
                    break;
                }
            }
            if (!is_equal_multistream) break;
        }
    }

    // Check single-stream contiguous layout
    bool is_single_contiguous = n_kv_streams == 1u &&
        (!has_kv_rows || (!shifted && !detail::displaced_slice(ctx.host_kv_rows_buf.data(), mask_cols)) ||
         env_flag("CV84X6_NO_COMPACT_KV"));
    if (is_single_contiguous) {
        const int64_t k0 = ctx.host_kidxs_buf[0];
        for (uint32_t m = 1; m < g.M; ++m) {
            if (ctx.host_kidxs_buf[m] != k0 + static_cast<int64_t>(m)) {
                is_single_contiguous = false;
                break;
            }
        }
    }

    auto build_prefill_attn_plan = [&](uint32_t cur_M, uint32_t kv_bucket,
                                       const MoeAttnCbParams& cb) -> CachedMoePrefillAttnPlan {
        NeuronLayout nlayout = plan_neuron_layout(
            cur_M, g.hidden_size, plan_ffn_size,
            n_heads ? n_heads : 16u, n_kv_heads ? n_kv_heads : 4u, head_dim ? head_dim : 128u,
            any_attn_gate, gdn_nk, gdn_nv, gdn_hd, /*allocate_gate_up=*/any_dense_needs_gate_up,
            any_sep_attn_gate);
        MoeScratchLayout mscratch = plan_moe_scratch_layout(
            cur_M, g.hidden_size, max_ffn_exp, max_top_k, max_ffn_shexp, /*reuse_input_rows=*/true);
        RopeMaskLayout rlayout = plan_rope_mask_layout(cur_M, rotary_dim, kv_bucket, cb.fa_causal_suffix, cb.index_streams);

        CachedMoePrefillAttnPlan p;
        p.neuron_layout = nlayout;
        p.moe_scratch = mscratch;
        p.rope_layout = rlayout;
        p.chunk_M = cur_M;
        p.kv_bucket = kv_bucket;
        p.max_experts = max_experts;
        p.fa_n_streams = cb.fa_n_streams;
        p.fa_per_stream_kv_read = cb.fa_per_stream_kv_read;
        p.fa_per_token_kv_write = cb.fa_per_token_kv_write;
        p.attn_router_cmds.resize(n_layers);
        p.shexp_cmds.resize(n_layers);
        p.attn_bases.resize(n_layers);
        p.shared_bases.resize(n_layers);

        // This layout describes the bytes written by a program. Compute it
        // also for layers borrowed from a previous KV window, which skip JIT.
        p.prefill_selection.resize(n_layers);
        if (cur_M >= 64 && g.hidden_size >= 1024 && !env_flag("CV84X6_MOE_NO_SELECT_ROWS")) {
            for (size_t i = 0; i < n_layers; ++i) {
                if (!g.layers[i].is_moe) continue;
                const auto& moe = g.layers[i].moe;
                if ((moe.gating_func == MoeGatingFunc::Softmax || moe.gating_func == MoeGatingFunc::Sigmoid) &&
                    aux.layers[i].exp_probs_b_host.empty() && moe.top_k && moe.top_k <= 16 &&
                    moe.n_experts >= 64 && moe.n_experts <= 1024) {
                    p.prefill_selection[i] = moe.top_k;
                    p.prefill_iota_offset = align_up_sz(size_t(cur_M) * max_experts * 4, 64);
                }
            }
        }

        // Recurrent layers and shared experts have no dependency on the KV
        // window. Share their immutable programs with a live, compatible plan.
        // No separate cache holds ION after the last referencing plan expires.
        p.prefill_owner = {g.structural_hash, cur_M, cb.gdn_n_seqs,
            cb.gdn_conv_slot_stride, cb.gdn_rec_slot_stride, gdn_fp32, static_shexp,
            cb.skip_start_barrier, nlayout.total_bytes, mscratch.total_bytes,
            aux.aux_ion.device_addr(), gdn_conv4_base, cb.replay_key};
        for (const auto& kv : ctx.moe_prefill_plans) {
            const auto& other = kv.second;
            if (other.prefill_owner != p.prefill_owner || other.attn_router_cmds.size() != n_layers ||
                other.prefill_selection != p.prefill_selection || other.prefill_iota_offset != p.prefill_iota_offset)
                continue;
            for (size_t i = 0; i < n_layers; ++i) {
                if (g.layers[i].is_gdn) {
                    p.attn_router_cmds[i] = other.attn_router_cmds[i];
                    p.attn_bases[i] = other.attn_bases[i];
                }
            }
            p.shexp_cmds = other.shexp_cmds;
            p.shared_bases = other.shared_bases;
            break;
        }
        // An attention/router or shared-expert submission has independent
        // address tags. Compile and upload once per distinct relative layout.
        // A layer with even one different offset gets its own program.
        const bool rebase = !env_flag("CV84X6_MOE_NO_REBASE");
        using Key = detail::MoeProgramKey;
        using Program = CachedMoePrefillAttnPlan::Program;
        struct Attn {
            TransformerLayerConfig t;
            MoeRouterConfig r;
            uint64_t conv;
        };
        std::vector<Attn> attn(n_layers);
        std::vector<MoeFfnPrefillConfig> shared(n_layers);
        auto compile = [&](std::vector<Program>& programs, auto prepare, auto emit) {
            std::vector<Key> keys;
            std::vector<size_t> unique, owner(n_layers, n_layers);
            for (size_t i = 0; i < n_layers; ++i) {
                if (programs[i]) continue;
                Key key;
                if (!prepare(i, key)) continue;
                const auto it = rebase ? std::find(keys.begin(), keys.end(), key) : keys.end();
                if (it == keys.end()) {
                    keys.push_back(std::move(key));
                    unique.push_back(i);
                } else {
                    owner[i] = unique[it - keys.begin()];
                }
            }
            // Bound host memory in the heterogeneous case. bmlib uploads
            // stay serialized on the submitting thread.
            size_t bytes = 0;
            for (size_t base = 0; base < unique.size(); base += kCoreNum) {
                const size_t count = std::min<size_t>(kCoreNum, unique.size() - base);
                std::array<MultiCoreCmdBuffer, kCoreNum> cmds;
                g_thread_pool().parallel_for(count, 1, [&](size_t begin, size_t end) {
                    for (size_t j = begin; j < end; ++j) {
                        cmds[j] = MultiCoreCmdBuffer(rt->topology());
                        emit(unique[base + j], cmds[j]);
                    }
                });
                for (size_t j = 0; j < count; ++j) {
                    auto& prog = programs[unique[base + j]];
                    prog = detail::StaticProgram::share(*rt, cmds[j], ctx.opt_mmap_ion);
                    bytes += prog->storage.size();
                }
            }
            size_t reused = 0;
            for (size_t i = 0; i < n_layers; ++i) {
                if (owner[i] == n_layers) continue;
                programs[i] = programs[owner[i]];
                ++reused;
            }
            if (env_flag("CV84X6_MOE_PROFILE") && !unique.empty()) {
                std::fprintf(stderr, "[cv84x6-moe-plan] %s M=%u kv=%u unique=%zu reused=%zu bytes=%zu\n",
                             &programs == &p.shexp_cmds ? "shared" : "attn", cur_M, kv_bucket,
                             unique.size(), reused, bytes);
            }
        };
        compile(p.attn_router_cmds, [&](size_t i, Key& key) {
            auto& x = attn[i];
            fill_moe_attn_layer_cfg(ctx, g, i, cur_M, kv_bucket, max_seq,
                                    n_heads, n_kv_heads, head_dim, rotary_dim,
                                    nlayout, rlayout, wbuf0, kv_buf, rec_buf,
                                    aux, gdn_conv4_layer_offs[i], cb, x.t);
            if (!g.layers[i].is_moe) {
                x.conv = aux.layers[i].gdn_conv_w_off;
                if (rebase) {
                    key.fields = {UINT64_MAX, static_cast<uint64_t>(i)};
                }
                return true;
            }
            x.r = moe_router_config(g, i, cur_M, nlayout, aux);
            x.r.select_k = p.prefill_selection[i];
            x.r.offset_iota_u32 = p.prefill_iota_offset;
            x.conv = aux.layers[i].gdn_conv_w_off;
            if (rebase) key = Key::attention(x.t, x.r, x.conv, p.attn_bases[i]);
            return true;
        }, [&](size_t i, MultiCoreCmdBuffer& cmd) {
            auto& x = attn[i];
            uint16_t msg = 0x18;
            emit_transformer_attn_and_resnorm_4core(cmd, x.t, msg);
            if (!g.layers[i].is_moe) {
                emit_transformer_ffn_4core(cmd, x.t, msg);
            } else {
                x.r.barrier_msg_id = msg;
                emit_moe_router_4core(cmd, x.r);
            }
            cmd.finalize();
            if (x.t.is_gdn) cmd.patch_addresses(PatchRole::Weight, 13u, x.conv, kSlotGdnConvW);
        });
        if (static_shexp) {
            compile(p.shexp_cmds, [&](size_t i, Key& key) {
                if (!g.layers[i].is_moe || !moe_w[i].has_shared) return false;
                shared[i] = shared_expert_config(g, i, moe_w[i], cur_M, nlayout, mscratch);
                if (rebase) key = Key::shared(shared[i], p.shared_bases[i]);
                return true;
            }, [&](size_t i, MultiCoreCmdBuffer& cmd) {
                emit_moe_shared_expert_prefill_4core(cmd, shared[i]);
                cmd.finalize();
            });
        }
        return p;
    };

    // Execute one prefill chunk of tokens `tok_list` (length cur_M) with a given plan and attn_req builder
    auto run_moe_prefill_chunk = [&](const std::vector<uint32_t>& tok_list,
                                     CachedMoePrefillAttnPlan* plan,
                                     const std::function<MultiFullnetRequest(size_t)>& make_attn_req,
                                     const detail::PrefillRows* packed = nullptr) {
        const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
        const uint32_t kv_bucket = plan->kv_bucket;
        const uint64_t moe_base = plan->neuron_layout.total_bytes;
        ensure_ion(ctx.neuron_ion, static_cast<size_t>(moe_base + plan->moe_scratch.total_bytes));
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        if (plan->prefill_iota_offset) {
            std::vector<uint32_t> iota(plan->max_experts);
            for (uint32_t e = 0; e < iota.size(); ++e) iota[e] = e;
            ensure_ion(ctx.router_ion, plan->prefill_iota_offset + iota.size() * sizeof(uint32_t));
            ctx.router_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), plan->prefill_iota_offset);
        } else {
            ensure_ion(ctx.router_ion, static_cast<size_t>(cur_M) * plan->max_experts * sizeof(float));
        }

        if (n_gdn_layers > 0) {
            if (ctx.cached_gdn_wy_bytes.empty()) {
                fill_gdn_wy_constants(ctx.cached_gdn_wy_bytes, kGdnWyChunkSize);
            }
            if (ctx.gdn_wy_ion_addr != ctx.neuron_ion.device_addr() ||
                ctx.gdn_wy_offset != plan->neuron_layout.gdn_wy_const) {
                ctx.neuron_ion.upload(ctx.cached_gdn_wy_bytes.data(), ctx.cached_gdn_wy_bytes.size(),
                                      plan->neuron_layout.gdn_wy_const);
                ctx.gdn_wy_ion_addr = ctx.neuron_ion.device_addr();
                ctx.gdn_wy_offset = plan->neuron_layout.gdn_wy_const;
            }
        }

        // Upload chunk BF16 hidden states directly into mapped neuron_ion
        const size_t chunk_bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
        bool contiguous_toks = true;
        for (uint32_t i = 1; i < cur_M; ++i) {
            if (tok_list[i] != tok_list[0] + i) { contiguous_toks = false; break; }
        }
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                if (contiguous_toks) {
                    dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr + tok_list[0],
                                              cur_M, g.hidden_size, g.tok_embd_scale, dst);
                } else {
                    std::vector<int32_t> gids(cur_M);
                    for (uint32_t i = 0; i < cur_M; ++i) gids[i] = tok_ids_ptr[tok_list[i]];
                    dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, gids.data(),
                                              cur_M, g.hidden_size, g.tok_embd_scale, dst);
                }
            } else if (contiguous_toks) {
                std::memcpy(dst, ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[0]) * g.hidden_size,
                            chunk_bytes);
            } else {
                for (uint32_t i = 0; i < cur_M; ++i) {
                    std::memcpy(dst + static_cast<size_t>(i) * g.hidden_size,
                                ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                                static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
                }
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, chunk_bytes);
        } else {
            std::vector<uint16_t> tmp_in(static_cast<size_t>(cur_M) * g.hidden_size);
            if (use_fused_get_rows) {
                std::vector<int32_t> gids(cur_M);
                for (uint32_t i = 0; i < cur_M; ++i) gids[i] = tok_ids_ptr[tok_list[i]];
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, gids.data(),
                                          cur_M, g.hidden_size, g.tok_embd_scale, tmp_in.data());
            } else {
                for (uint32_t i = 0; i < cur_M; ++i) {
                    std::memcpy(tmp_in.data() + static_cast<size_t>(i) * g.hidden_size,
                                ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                                static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
                }
            }
            ctx.neuron_ion.upload(tmp_in.data(), chunk_bytes, plan->neuron_layout.hidden);
        }

        // Fill RoPE + exact attention mask for `tok_list` directly into mapped rope_mask_ion
        std::vector<int32_t> chunk_pos;
        const int32_t* chunk_pos_ptr = nullptr;
        if (!mrope_used && contiguous_toks) {
            chunk_pos_ptr = ctx.host_pos_buf.data() + tok_list[0];
        } else if (!mrope_used) {
            chunk_pos.resize(cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) chunk_pos[i] = ctx.host_pos_buf[tok_list[i]];
            chunk_pos_ptr = chunk_pos.data();
        } else {
            chunk_pos.resize(4u * cur_M);
            for (uint32_t axis = 0; axis < 4u; ++axis) {
                for (uint32_t i = 0; i < cur_M; ++i) {
                    chunk_pos[axis * cur_M + i] = ctx.host_pos_buf[axis * g.M + tok_list[i]];
                }
            }
            chunk_pos_ptr = chunk_pos.data();
        }
        uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (mapped_rope) {
            auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, chunk_pos_ptr, cur_M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, chunk_pos_ptr, freq_factors_ptr,
                                          cur_M, first_fa->head_dim, cos_p, sin_p);
            }
            if (packed) {
                packed->fill(tok_list, ctx.host_mask_f16.data(), mask_p, kv_bucket,
                             reinterpret_cast<uint32_t*>(mapped_rope + plan->rope_layout.kv_rows_off));
            } else if (plan->rope_layout.diagonal_mask) detail::fill_diagonal_mask(mask_p);
            else fill_mask_rows_for_tokens(tok_list, kv_bucket, mask_p);
            ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
        } else {
            ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
            auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
            compute_ggml_rope_cos_sin(first_fa->rope, chunk_pos_ptr, freq_factors_ptr,
                                      cur_M, first_fa->head_dim, cos_p, sin_p);
            if (packed) {
                packed->fill(tok_list, ctx.host_mask_f16.data(), mask_p, kv_bucket,
                             reinterpret_cast<uint32_t*>(ctx.host_rope_buf.data() + plan->rope_layout.kv_rows_off));
            } else if (plan->rope_layout.diagonal_mask) detail::fill_diagonal_mask(mask_p);
            else fill_mask_rows_for_tokens(tok_list, kv_bucket, mask_p);
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
        }

        const bool do_prof = env_flag("CV84X6_MOE_PROFILE");
        double tp_attn0 = 0.0, tp_route = 0.0, tp_jit_w0 = 0.0, tp_jit_w1 = 0.0, tp_upload = 0.0, tp_npu = 0.0;
        size_t tot_buckets = 0, tot_bdc_bytes = 0, tot_gdma_bytes = 0;
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };

        // Launch Layer 0 Attention + Router
        {
            const double t0 = do_prof ? now_ms() : 0.0;
            rt->launch_sync(make_attn_req(0));
            ctx.stats.multi_fullnet_launches++;
            if (do_prof) tp_attn0 += now_ms() - t0;
        }

        const float* mapped_router =
            ctx.opt_mmap_ion ? static_cast<const float*>(ctx.router_ion.map()) : nullptr;
        MultiCoreCmdBuffer moe_cmd(rt->topology());

        for (size_t i = 0; i < n_layers; ++i) {
            const auto& l = g.layers[i];
            if (!l.is_moe) {
                if (i + 1u < n_layers) {
                    const double tn0 = do_prof ? now_ms() : 0.0;
                    rt->launch_sync(make_attn_req(i + 1u));
                    ctx.stats.multi_fullnet_launches++;
                    if (do_prof) tp_npu += now_ms() - tn0;
                }
                continue;
            }
            const auto& mw = moe_w[i];
            const uint32_t E = l.moe.n_experts;

            // 1. Launch static SharedExp_i on NPU IMMEDIATELY (overlaps with CPU routing + Wave 0 assembly!)
            const bool launched_static_sh = static_shexp && mw.has_shared && plan->shexp_cmds[i];
            if (launched_static_sh) {
                MultiFullnetRequest sreq;
                sreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                sreq.inputs.push_back({wbuf0->base_addr + plan->shared_bases[i], make_tagged_addr(kTagLayerWeights, 0), 0});
                plan->shexp_cmds[i]->fill_request(sreq);
                rt->launch_async(sreq);
                ctx.stats.multi_fullnet_launches++;
            }

            // 2. Host Top-K routing + bucketing
            const double tr0 = do_prof ? now_ms() : 0.0;
            const float* scores_ptr = nullptr;
            const uint32_t select_k = plan->prefill_selection[i];
            const size_t sc_cnt = static_cast<size_t>(cur_M) * (select_k ? 2 * select_k + 1 : E);
            if (mapped_router) {
                ctx.router_ion.invalidate(0, sc_cnt * sizeof(float));
                scores_ptr = mapped_router;
            } else {
                host_router_scores.resize(sc_cnt);
                ctx.router_ion.download(host_router_scores.data(), sc_cnt * sizeof(float), 0);
                scores_ptr = host_router_scores.data();
            }

            MoeRoutingParams rp;
            rp.n_experts = E;
            rp.top_k = l.moe.top_k;
            rp.gating_func = l.moe.gating_func;
            rp.normalize_weights = l.moe.normalize_weights;
            rp.norm_eps = l.moe.norm_eps;
            rp.clamp_min = l.moe.clamp_min;
            rp.weights_scale = l.moe.weights_scale;
            const bool npu_gated = (rp.gating_func == MoeGatingFunc::Softmax ||
                                    rp.gating_func == MoeGatingFunc::Sigmoid);
            const float* bias_ptr = aux.layers[i].exp_probs_b_host.empty()
                                        ? nullptr
                                        : aux.layers[i].exp_probs_b_host.data();
            MoeRouteResult route = select_k
                ? moe_route_selected(scores_ptr, cur_M, rp, 2048u)
                : moe_route_tokens(scores_ptr, cur_M, rp, npu_gated, bias_ptr, 2048u);
            tot_buckets += route.buckets.size();
            if (do_prof) tp_route += now_ms() - tr0;

            MoeFfnPrefillConfig pc;
            pc.M = cur_M;
            pc.hidden_size = g.hidden_size;
            pc.ffn_exp_size = l.moe.ffn_exp_size;
            pc.group_size = mw.group_size;
            pc.gate_bits = mw.gate_bits;
            pc.up_bits = mw.up_bits;
            pc.down_bits = mw.down_bits;
            pc.gate_sym_zp = mw.gate_sym_zp;
            pc.up_sym_zp = mw.up_sym_zp;
            pc.down_sym_zp = mw.down_sym_zp;
            pc.tag_weights = kTagLayerWeights;
            pc.base_gate_w = mw.gate_w;
            pc.base_gate_q = mw.gate_q;
            pc.stride_gate = mw.stride_gate;
            pc.base_up_w = mw.up_w;
            pc.base_up_q = mw.up_q;
            pc.stride_up = mw.stride_up;
            pc.base_down_w = mw.down_w;
            pc.base_down_q = mw.down_q;
            pc.stride_down = mw.stride_down;
            pc.gate_sliced = mw.gate_sliced;
            pc.up_sliced = mw.up_sliced;
            pc.down_sliced = mw.down_sliced;
            pc.has_shared_expert = mw.has_shared;
            pc.has_shared_gate = mw.has_shared_gate;
            pc.ffn_shexp_size = l.moe.ffn_shexp_size;
            pc.shexp_gate_bits = mw.sh_gate_bits;
            pc.shexp_up_bits = mw.sh_up_bits;
            pc.shexp_down_bits = mw.sh_down_bits;
            pc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
            pc.shexp_up_sym_zp = mw.sh_up_sym_zp;
            pc.shexp_down_sym_zp = mw.sh_down_sym_zp;
            pc.offset_shexp_gate_w = mw.sh_gate_w;
            pc.offset_shexp_gate_q = mw.sh_gate_q;
            pc.offset_shexp_up_w = mw.sh_up_w;
            pc.offset_shexp_up_q = mw.sh_up_q;
            pc.offset_shexp_down_w = mw.sh_down_w;
            pc.offset_shexp_down_q = mw.sh_down_q;
            pc.offset_shexp_gate_inp = mw.sh_gate_inp;
            pc.shared_gate_bf16 = mw.sh_gate_bf16;
            pc.tag_act = kTagActNeuron;
            pc.offset_norm_x = plan->neuron_layout.norm;
            pc.offset_hidden = plan->neuron_layout.hidden;
            pc.offset_packed_in = moe_base + plan->moe_scratch.packed_in;
            pc.offset_packed_swiglu = moe_base + plan->moe_scratch.packed_swiglu;
            pc.offset_packed_out = moe_base + plan->moe_scratch.packed_out;
            pc.offset_shexp_swiglu = moe_base + plan->moe_scratch.shexp_swiglu;
            pc.offset_shexp_out = moe_base + plan->moe_scratch.shexp_out;
            pc.offset_shexp_gate_f = moe_base + plan->moe_scratch.shexp_gate_f;
            if (vec_s4 && cur_M >= 8u && !env_flag("CV84X6_MOE_NO_BATCH_SCATTER")) {
                upload_moe_routes(ctx, route, moe_base, plan->moe_scratch, pc);
            }
            pc.emit_shared_expert = !launched_static_sh;
            pc.vectorize_scatter_64lane = vec_s4;
            pc.cross_bucket_zero_bubble = cb_zb;
            pc.fuse_residual_add = true;
            pc.emit_start_barrier = false;
            pc.emit_end_barrier = true;
            pc.base_msg_id = 0x18;

            // 3. Wave-split CPU/NPU async overlap when >= 16 buckets:
            //    Wave 0 (slot 0): Gather + first 1/4 buckets by default -> launch_async IMMEDIATELY!
            //    Wave 1 (slot 1): remaining buckets + 64-lane Batched Scatter-Reduce built WHILE NPU runs Wave 0!
            //    Next layer Attn_{i+1}+Router_{i+1} is queued directly onto TPU coprocessor FIFO ring behind Wave 1!
            const bool do_wave_split = wave_split_en && (route.buckets.size() >= 16u);
            if (do_wave_split) {
                const uint32_t split_idx = static_cast<uint32_t>(
                    std::max<size_t>(2u, route.buckets.size() / wave_div));
                MoeFfnPrefillConfig w0 = pc;
                w0.bucket_begin = 0u;
                w0.bucket_end = split_idx;
                w0.emit_stage1_gather = true;
                w0.emit_stage4_scatter = false;

                MultiFullnetRequest req0;
                assemble_and_make_moe_req(0, w0, route, moe_cmd, req0,
                                          tp_jit_w0, tp_upload, tot_bdc_bytes, tot_gdma_bytes, do_prof);
                rt->launch_async(req0);
                ctx.stats.multi_fullnet_launches++;

                MoeFfnPrefillConfig w1 = pc;
                w1.bucket_begin = split_idx;
                w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
                w1.emit_stage1_gather = false;
                w1.emit_shared_expert = false;
                w1.emit_stage4_scatter = true;

                MultiFullnetRequest req1;
                assemble_and_make_moe_req(1, w1, route, moe_cmd, req1,
                                          tp_jit_w1, tp_upload, tot_bdc_bytes, tot_gdma_bytes, do_prof);
                const double tn0 = do_prof ? now_ms() : 0.0;
                if (i + 1u < n_layers) {
                    rt->launch_async(req1);
                    rt->launch_sync(make_attn_req(i + 1u));
                    ctx.stats.multi_fullnet_launches += 2;
                } else {
                    rt->launch_sync(req1);
                    ctx.stats.multi_fullnet_launches++;
                }
                if (do_prof) tp_npu += now_ms() - tn0;
            } else {
                MultiFullnetRequest mreq;
                assemble_and_make_moe_req(static_cast<int>(i & 1u), pc, route, moe_cmd, mreq,
                                          tp_jit_w0, tp_upload, tot_bdc_bytes, tot_gdma_bytes, do_prof);
                const double tn0 = do_prof ? now_ms() : 0.0;
                if (i + 1u < n_layers) {
                    rt->launch_async(mreq);
                    rt->launch_sync(make_attn_req(i + 1u));
                    ctx.stats.multi_fullnet_launches += 2;
                } else {
                    rt->launch_sync(mreq);
                    ctx.stats.multi_fullnet_launches++;
                }
                if (do_prof) tp_npu += now_ms() - tn0;
            }
        }
        if (do_prof) {
            std::fprintf(stderr,
                         "[cv84x6-moe-prof] prefill M=%u wave=%d mmap=%d vecs4=%d cbzb=%d sh=%d: "
                         "attn0=%.2fms route=%.2fms jit_w0=%.2fms jit_w1=%.2fms up=%.2fms npu_wait=%.2fms "
                         "total=%.2fms buckets=%zu bdc=%.1fMB gdma=%.1fMB\n",
                         cur_M, wave_split_en ? 1 : 0, (ctx.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD")) ? 1 : 0,
                         vec_s4 ? 1 : 0, cb_zb ? 1 : 0, static_shexp ? 1 : 0,
                         tp_attn0, tp_route, tp_jit_w0, tp_jit_w1, tp_upload, tp_npu,
                         tp_attn0 + tp_route + tp_jit_w0 + tp_jit_w1 + tp_upload + tp_npu,
                         tot_buckets, tot_bdc_bytes / 1e6, tot_gdma_bytes / 1e6);
        }

        // Collect output hidden states for this chunk
        if (g.has_output_norm || g.has_lm_head) {
            if (want_all_outputs) {
                if (contiguous_toks) {
                    ctx.neuron_ion.download(
                        ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok_list[0]) * g.hidden_size,
                        static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t),
                        plan->neuron_layout.hidden);
                } else {
                    std::vector<uint16_t> tmp_h(static_cast<size_t>(cur_M) * g.hidden_size);
                    ctx.neuron_ion.download(tmp_h.data(), tmp_h.size() * sizeof(uint16_t),
                                            plan->neuron_layout.hidden);
                    for (uint32_t i = 0; i < cur_M; ++i) {
                        std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                                    tmp_h.data() + static_cast<size_t>(i) * g.hidden_size,
                                    static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
                    }
                }
            } else {
                for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                    const int32_t tok = ctx.host_outids_buf[oi];
                    for (uint32_t i = 0; i < cur_M; ++i) {
                        if (static_cast<int32_t>(tok_list[i]) == tok) {
                            ctx.neuron_ion.download(
                                ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                                g.hidden_size * sizeof(uint16_t),
                                plan->neuron_layout.hidden +
                                    static_cast<size_t>(i) * g.hidden_size * sizeof(uint16_t));
                            break;
                        }
                    }
                }
            }
        }
    };

    if (is_equal_multistream && (n_gdn_layers == 0 || gdn_n_seqs == graph_fa_streams)) {
        // Equal Multi-Stream Prefill (e.g. llama-perplexity default n_seq=4!)
        const uint32_t max_tps_chunk = std::max<uint32_t>(1u, 1024u / graph_fa_streams);
        for (uint32_t t0 = 0; t0 < graph_fa_tps; t0 += max_tps_chunk) {
            const uint32_t cur_tps = std::min(max_tps_chunk, graph_fa_tps - t0);
            const uint32_t cur_M = graph_fa_streams * cur_tps;
            std::vector<uint32_t> tok_list(cur_M);
            for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                    tok_list[s * cur_tps + ii] = s * graph_fa_tps + t0 + ii;
                }
            }
            const uint32_t max_col = compute_max_active_kv_for_tokens(tok_list);
            const uint32_t kv_bucket = choose_kv_bucket(max_col + 1u, max_seq);
            const uint64_t plan_key = g.structural_hash ^
                                      (static_cast<uint64_t>(cur_M) << 32) ^
                                      (static_cast<uint64_t>(graph_fa_streams) << 44) ^
                                      (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                      (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 56) ^
                                      0x4D4F454DULL ^ make_cb(t0 == 0, t0 + cur_tps == graph_fa_tps).replay_key;
            CachedMoePrefillAttnPlan* plan = nullptr;
            auto it = ctx.moe_prefill_plans.find(plan_key);
            if (it != ctx.moe_prefill_plans.end()) {
                plan = &it->second;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                if (ctx.moe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans &&
                    !ctx.moe_prefill_lru.empty()) {
                    uint64_t ev = ctx.moe_prefill_lru.front();
                    ctx.moe_prefill_lru.pop_front();
                    ctx.moe_prefill_plans.erase(ev);
                }
                auto cb = make_cb(t0 == 0, t0 + cur_tps == graph_fa_tps);
                cb.fa_n_streams = graph_fa_streams;
                cb.fa_per_stream_kv_read = true;
                cb.fa_per_token_kv_write = true;
                cb.gdn_n_seqs = (n_gdn_layers > 0) ? gdn_n_seqs : 1u;
                cb.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
                cb.gdn_rec_slot_stride = gdn_rec_slot_bytes;
                auto ins = ctx.moe_prefill_plans.emplace(plan_key, build_prefill_attn_plan(cur_M, kv_bucket, cb));
                ctx.moe_prefill_lru.push_back(plan_key);
                plan = &ins.first->second;
            }
            auto make_ms_req = [&](size_t li) {
                MultiFullnetRequest req;
                req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
                if (g.layers[li].is_gdn) {
                    req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    state.bind_pending(req);
                } else {
                    for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                        const int64_t k_first = ctx.host_kidxs_buf[tok_list[s * cur_tps]];
                        const uint32_t strm = static_cast<uint32_t>(k_first / max_seq);
                        const uint32_t local_c = static_cast<uint32_t>(k_first % max_seq);
                        const uint64_t r_base = kv_buf->base_addr + static_cast<uint64_t>(strm) * kv_stream_bytes;
                        const uint64_t w_base = r_base + static_cast<uint64_t>(local_c) * first_fa->head_dim * 2ULL;
                        req.inputs.push_back({r_base, make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                        req.inputs.push_back({w_base, make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                    }
                }
                req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                plan->bind_prefill(li, req);
                return req;
            };
            run_moe_prefill_chunk(tok_list, plan, make_ms_req);
        }
    } else if (is_single_contiguous && kv_rows_slices == 1u && (n_gdn_layers == 0 || gdn_n_seqs == 1u)) {
        // Single-Stream Contiguous Prefill (pp64 / pp256 / pp512 / pp1024 / pp2048!)
        const uint32_t chunk_cap = std::min<uint32_t>(g.M, 2048u);
        const uint32_t start_pos = static_cast<uint32_t>(ctx.host_kidxs_buf[0]);
        for (uint32_t c0 = 0; c0 < g.M; c0 += chunk_cap) {
            const uint32_t cur_M = std::min(chunk_cap, g.M - c0);
            const uint32_t cur_kv_start = start_pos + c0;
            std::vector<uint32_t> tok_list(cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) tok_list[i] = c0 + i;
            const uint32_t max_col = compute_max_active_kv_for_tokens(tok_list);
            const uint32_t kv_bucket = choose_kv_bucket(max_col + 1u, max_seq, cur_M >= 256u && !has_kv_rows);
            const bool causal = !has_kv_rows && detail::causal_suffix(cur_M, cur_kv_start, kv_bucket,
                has_kq_mask ? ctx.host_mask_f16.data() + static_cast<size_t>(c0) * mask_cols : nullptr, mask_cols);
            const uint64_t plan_key = g.structural_hash ^
                                      (static_cast<uint64_t>(cur_M) << 32) ^
                                      (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                      (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 56) ^
                                      (static_cast<uint64_t>(static_shexp ? 1u : 0u) << 57) ^
                                      (static_cast<uint64_t>(causal) << 58) ^
                                      0x4D4F4550ULL ^ make_cb(c0 == 0, c0 + cur_M == g.M).replay_key;

            CachedMoePrefillAttnPlan* plan = nullptr;
            auto cb = make_cb(c0 == 0, c0 + cur_M == g.M);
            cb.fa_causal_suffix = causal;
            cb.gdn_n_seqs = 1u;
            cb.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
            cb.gdn_rec_slot_stride = gdn_rec_slot_bytes;
            if (cur_M == chunk_cap) {
                auto it = ctx.moe_prefill_plans.find(plan_key);
                if (it != ctx.moe_prefill_plans.end()) {
                    plan = &it->second;
                    ctx.stats.plan_cache_hits++;
                } else {
                    ctx.stats.plan_cache_misses++;
                    if (ctx.moe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans &&
                        !ctx.moe_prefill_lru.empty()) {
                        uint64_t ev = ctx.moe_prefill_lru.front();
                        ctx.moe_prefill_lru.pop_front();
                        ctx.moe_prefill_plans.erase(ev);
                    }
                    auto ins = ctx.moe_prefill_plans.emplace(plan_key, build_prefill_attn_plan(cur_M, kv_bucket, cb));
                    ctx.moe_prefill_lru.push_back(plan_key);
                    plan = &ins.first->second;
                }
            } else {
                if (ctx.tail_moe_prefill_key == plan_key && !ctx.tail_moe_prefill_plan.attn_router_cmds.empty()) {
                    plan = &ctx.tail_moe_prefill_plan;
                    ctx.stats.plan_cache_hits++;
                } else {
                    ctx.stats.plan_cache_misses++;
                    ctx.tail_moe_prefill_plan = build_prefill_attn_plan(cur_M, kv_bucket, cb);
                    ctx.tail_moe_prefill_key = plan_key;
                    plan = &ctx.tail_moe_prefill_plan;
                }
            }

            const uint64_t kv_write_shift = static_cast<uint64_t>(cur_kv_start) * first_fa->head_dim * 2ULL;
            auto make_attn_req = [&](size_t li) {
                MultiFullnetRequest req;
                req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
                if (g.layers[li].is_gdn) {
                    req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    state.bind_pending(req);
                } else {
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
                }
                req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                plan->bind_prefill(li, req);
                return req;
            };
            run_moe_prefill_chunk(tok_list, plan, make_attn_req);
        }
    } else if (n_kv_streams == 1u) {
        // A shared KV address space does not imply a single recurrent state.
        // Slice along time, keeping the same GDN slots in each chunk.
        // Explicit write runs stay physical even with compacted KV reads.
        const uint32_t nseq = n_gdn_layers ? gdn_n_seqs : kv_rows_slices;
        if (!nseq || g.M % nseq != 0u) return GGML_STATUS_FAILED;
        const uint32_t tps = g.M / nseq;
        const uint32_t step = nseq == 1u ? tps : std::max(1u, 1024u / nseq);
        for (uint32_t t = 0; t < tps; t += step) {
            const uint32_t count = std::min(tps - t, step);
            const uint32_t cur_M = nseq * count;
            std::vector<uint32_t> tok_list(cur_M);
            for (uint32_t seq = 0; seq < nseq; ++seq) {
                for (uint32_t i = 0; i < count; ++i) {
                    tok_list[seq * count + i] = seq * tps + t + i;
                }
            }
            auto packed = has_kv_rows && kv_rows_slices == nseq &&
                          !env_flag("CV84X6_NO_COMPACT_KV")
                ? detail::PrefillRows::make(nseq, g.M, max_seq, tok_list,
                                            ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(), mask_cols)
                : detail::PrefillRows{};
            if (shifted) kv_buf->order_rows(packed.view, &packed.columns);
            const uint32_t need = packed.view.rows ? packed.view.longest
                                                   : compute_max_active_kv_for_tokens(tok_list) + 1u;
            const uint32_t kv_bucket = choose_kv_bucket(need, max_seq);
            const auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                return ctx.host_kidxs_buf[tok_list[i]];
            });
            auto cb = make_cb(t == 0, t + count == tps);
            cb.index_streams = packed.view.rows;
            cb.fa_n_streams = std::max(1u, cb.index_streams);
            cb.fa_kv_write_runs = runs;
            cb.gdn_n_seqs = n_gdn_layers ? nseq : 1u;
            cb.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
            cb.gdn_rec_slot_stride = gdn_rec_slot_bytes;
            CachedMoePrefillAttnPlan tmp_plan = build_prefill_attn_plan(cur_M, kv_bucket, cb);
            auto make_mixed_req = [&](size_t li) {
                MultiFullnetRequest req;
                req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
                if (g.layers[li].is_gdn) {
                    req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    state.bind_pending(req);
                } else {
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
                    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
                }
                req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                tmp_plan.bind_prefill(li, req);
                return req;
            };
            run_moe_prefill_chunk(tok_list, &tmp_plan, make_mixed_req, packed.view.rows ? &packed : nullptr);
        }
    } else {
        return GGML_STATUS_FAILED;
    }

    nextn.prefill(need_h_nextn_all);

    // Lazy Output Head (supports single-row stochastic & multi-row --backend-sampling!)
    if (g.has_output_norm && g.has_lm_head && g.n_outputs > 0) {
        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) return GGML_STATUS_FAILED;

        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::DeferredHead;
        pe.n_outputs = g.n_outputs;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        pe.wbuf_handle = g.layers[0].attn_norm_w->buffer;
        pe.output_norm_w_off = wbuf0->offset_of(g.output_norm_w);
        pe.output_norm_eps = g.output_norm_eps;
        pe.lm_head_w_off = hmeta.w_offset;
        pe.lm_head_q_off = hmeta.q_offset;
        pe.lm_head_bits = hmeta.weight_bits;
        pe.lm_head_gs = hmeta.group_size;
        pe.lm_head_sym_zp = hmeta.sym_zp_bf16;
        pe.has_output_bias = (g.lm_head_b != nullptr);
        if (g.lm_head_b) pe.output_b_off = wbuf0->offset_of(g.lm_head_b);
        pe.logit_softcap = g.logit_softcap;

        const bool need_immediate_head =
            (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) ||
            !g.sampled_rows.empty();
        if (need_immediate_head) {
            const uint32_t n_out = g.n_outputs;
            const size_t in_bytes = align_up_sz(static_cast<size_t>(n_out) * g.hidden_size * sizeof(uint16_t), 4096u);
            ensure_ion(ctx.neuron_ion, in_bytes * 2u);
            ensure_ion(ctx.logits_ion, static_cast<size_t>(n_out) * g.vocab_size * sizeof(uint16_t));
            const uint64_t h_hash = g.structural_hash ^ (static_cast<uint64_t>(n_out) << 32) ^ 0x48454144ULL;
            if (ctx.head_plan.M != n_out || ctx.head_plan.weight_hash != h_hash) {
                OutputHeadConfig hc;
                hc.M = n_out;
                hc.hidden_size = g.hidden_size;
                hc.vocab_size = g.vocab_size;
                hc.lm_head_bits = hmeta.weight_bits;
                hc.group_size = hmeta.group_size;
                hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                hc.rms_eps = g.output_norm_eps;
                hc.has_output_bias = (g.lm_head_b != nullptr);
                hc.tag_input = kTagActNeuron;
                hc.offset_input = 0;
                hc.tag_norm_tmp = kTagActNeuron;
                hc.offset_norm_tmp = in_bytes;
                hc.tag_head_weights = kTagLayerWeights;
                hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                hc.offset_lm_head_w = hmeta.w_offset;
                hc.offset_lm_head_q = hmeta.q_offset;
                if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                hc.tag_logits = kTagLogitsOut;
                hc.offset_logits = 0;
                hc.logit_softcap = g.logit_softcap;
                auto hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                ctx.head_plan.cmd = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);
                ctx.head_plan.M = n_out;
                ctx.head_plan.hidden_size = g.hidden_size;
                ctx.head_plan.vocab_size = g.vocab_size;
                ctx.head_plan.weight_hash = h_hash;
            }
            ctx.neuron_ion.upload(ctx.pending_hidden_bf16.data(),
                                  static_cast<size_t>(n_out) * g.hidden_size * sizeof(uint16_t), 0);
            MultiFullnetRequest hreq;
            hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            ctx.head_plan.cmd.fill_request(hreq);
            rt->launch_sync(hreq);
            ctx.stats.multi_fullnet_launches++;
            if (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) {
                run_moe_sampling_tail(n_out);
            } else {
                finish_moe_greedy_argmax_rows(n_out, g.vocab_size);
            }
            pe.kind = PendingLogitsKind::ReadyIon;
            nextn.attach_pending_logits(g.logits_tensor, std::move(pe));
        } else {
            ctx.pending_head_unconsumed = true;
            nextn.attach_pending_logits(g.logits_tensor, std::move(pe));
        }
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

#include "ggml_backend_qwen4_exec.inl"
#include "ggml_backend_multidomain_exec.inl"
#include "ggml_backend_whisper_exec.inl"
#include "ggml_backend_bidir_exec.inl"

ggml_status execute_matched_llm_graph(BackendContext& ctx,
                                           const MatchedLlmGraph& g) {
    if (g.has_hc) {
        return execute_matched_qwen4_llm_graph(ctx, g);
    }
    if (g.has_moe) {
        return execute_matched_moe_llm_graph(ctx, g);
    }
    if (is_shortconv_or_embdnorm_llm(g)) {
        return execute_matched_shortconv_llm_graph(ctx, g);
    }
    if (is_multidomain_llm(g)) {
        return execute_matched_multidomain_llm_graph(ctx, g);
    }
    const bool prof = ctx.profile;
    const bool is_dec_fast = (g.M == 1u && g.has_output_norm && g.has_lm_head && g.n_outputs == 1u);
    auto tp0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;

    // Verify all weights reside in the same weight buffer (standard llama.cpp single-GPU allocation)
    for (const auto& l : g.layers) {
        if (l.attn_norm_w->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
        if (l.w_down->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
    }
    if (g.has_lm_head && g.lm_head_w->buffer != g.layers[0].attn_norm_w->buffer) {
        return GGML_STATUS_FAILED;
    }

    // Find KV buffer, recurrent buffer, and first FA/GDN layers for metadata
    BufferContext* kv_buf = nullptr;
    BufferContext* rec_buf = nullptr;
    const MatchedLlmLayer* first_fa = nullptr;
    const MatchedLlmLayer* first_gdn = nullptr;
    size_t n_gdn_layers = 0;
    uint32_t gdn_conv_dim = 0;
    for (const auto& l : g.layers) {
        if (l.is_gdn) {
            ++n_gdn_layers;
            if (!first_gdn) first_gdn = &l;
            if (!rec_buf) rec_buf = find_buffer(l.gdn_ssm_states_all->buffer);
            gdn_conv_dim = static_cast<uint32_t>(l.gdn_conv_w->ne[1]);
        } else {
            if (!first_fa) first_fa = &l;
            if (!kv_buf) kv_buf = find_buffer(l.k_cache->buffer);
        }
    }
    if (!first_fa || !kv_buf) return GGML_STATUS_FAILED;
    if (n_gdn_layers > 0 && (!rec_buf || !first_gdn)) return GGML_STATUS_FAILED;

    const uint32_t max_seq = static_cast<uint32_t>(first_fa->k_cache->ne[1]);
    const uint32_t n_kv_streams = static_cast<uint32_t>(std::max<int64_t>(1, first_fa->k_cache->ne[2]));
    const uint64_t kv_stream_bytes =
        static_cast<uint64_t>(first_fa->n_kv_heads) * max_seq * first_fa->head_dim * 2ULL;

    // Register head-major KV cache layouts once so llama-server --cache-ram state save/restore
    // transparently translates between llama.cpp cell-major and CV84X6 head-major layout!
    {
        std::lock_guard<std::mutex> lk(kv_buf->mu);
        if (kv_buf->kv_layouts.empty()) {
            const uint64_t total_kv_tensor_bytes = static_cast<uint64_t>(n_kv_streams) * kv_stream_bytes;
            for (const auto& l : g.layers) {
                if (l.is_gdn) continue;
                for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                    if (!kt) continue;
                    const uint64_t boff = kv_buf->offset_of(kt);
                    KvTensorLayout kvl;
                    kvl.base_off = boff;
                    kvl.end_off = boff + total_kv_tensor_bytes;
                    kvl.n_kv_heads = l.n_kv_heads;
                    kvl.max_seq = max_seq;
                    kvl.head_dim = l.head_dim;
                    kvl.n_streams = n_kv_streams;
                    kv_buf->kv_layouts[boff] = kvl;
                }
            }
        }
    }

    // Read k_idxs [M] I64 to get exact physical KV write locations!
    ctx.host_kidxs_buf.resize(g.M);
    if (!read_tensor_to_host(first_fa->k_idxs, ctx.host_kidxs_buf.data(), g.M * sizeof(int64_t))) {
        return GGML_STATUS_FAILED;
    }
    for (uint32_t m = 0; m < g.M; ++m) {
        if (ctx.host_kidxs_buf[m] < 0 ||
            static_cast<uint64_t>(ctx.host_kidxs_buf[m]) >= static_cast<uint64_t>(max_seq) * n_kv_streams) {
            return GGML_STATUS_FAILED;
        }
    }

    // Read RoPE positions (M or 4*M for M-RoPE)
    const bool mrope_used = (first_fa->rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * g.M) : g.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(first_fa->rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return GGML_STATUS_FAILED;
    }

    // Optional freq_factors (Llama 3.1/3.2 rope_freqs.weight)
    const float* freq_factors_ptr = nullptr;
    if (first_fa->rope.freq_factors != nullptr) {
        size_t ff_n = static_cast<size_t>(ggml_nelements(first_fa->rope.freq_factors));
        ctx.host_freq_factors.resize(ff_n);
        if (!read_tensor_to_host(first_fa->rope.freq_factors, ctx.host_freq_factors.data(),
                                 ff_n * sizeof(float))) {
            return GGML_STATUS_FAILED;
        }
        freq_factors_ptr = ctx.host_freq_factors.data();
    }

    // Read kq_mask (and optional kv_rows) from llama.cpp once for exact multi-seq masking!
    const bool has_kq_mask = (first_fa->kq_mask != nullptr);
    const bool has_kv_rows = (first_fa->kv_rows != nullptr);
    uint32_t mask_cols = 0;
    uint32_t kv_rows_slices = 1;
    if (has_kq_mask) {
        mask_cols = static_cast<uint32_t>(first_fa->kq_mask->ne[0]);
        const size_t mask_elems = static_cast<size_t>(mask_cols) * g.M;
        ctx.host_mask_f16.resize(mask_elems);
        if (!read_tensor_to_host(first_fa->kq_mask, ctx.host_mask_f16.data(),
                                 mask_elems * sizeof(uint16_t))) {
            return GGML_STATUS_FAILED;
        }
    }
    if (has_kv_rows) {
        kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, first_fa->kv_rows->ne[1]));
        if (first_fa->kv_rows->ne[0] != mask_cols || g.M % kv_rows_slices) return GGML_STATUS_FAILED;
        const size_t r_elems = static_cast<size_t>(first_fa->kv_rows->ne[0]) * kv_rows_slices;
        ctx.host_kv_rows_buf.resize(r_elems);
        if (!read_tensor_to_host(first_fa->kv_rows, ctx.host_kv_rows_buf.data(),
                                 r_elems * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
    }
    const bool shifted = n_kv_streams == 1u && !env_flag("CV84X6_NO_KV_CHRONO") &&
        kv_buf->remember_positions(max_seq, ctx.host_kidxs_buf, ctx.host_pos_buf);

    // Helper: compute active max KV cell and fill exact F32 attention mask [row_count, kv_bucket]
    const detail::AttentionMask mask_view(ctx.host_kidxs_buf.data(),
                                          has_kq_mask ? ctx.host_mask_f16.data() : nullptr,
                                          has_kv_rows ? ctx.host_kv_rows_buf.data() : nullptr,
                                          max_seq, mask_cols, g.M, kv_rows_slices);
    auto compute_max_active_kv_for_tokens = [&](const std::vector<uint32_t>& tokens) {
        return mask_view.last(tokens.size(), [&](size_t i) { return tokens[i]; });
    };
    auto fill_mask_rows_for_tokens = [&](const std::vector<uint32_t>& tokens, uint32_t bucket, float* out) {
        for (size_t i = 0; i < tokens.size(); ++i) mask_view.fill(tokens[i], bucket, out + i * bucket);
    };

    // Ensure neuron / rope / logits scratch ION buffers are large enough (mmap + zero-initialized for NaN-poison safety)
    auto ensure_ion = [&](IonBuffer& buf, size_t need) {
        if (!buf.valid() || buf.size() < need) {
            buf = rt->alloc_ion(need);
            if (ctx.opt_mmap_ion) buf.map();
            buf.zero();
            rt->sync_all();
            if (&buf == &ctx.neuron_ion) {
                ctx.gdn_wy_ion_addr = 0;
            }
            if (&buf == &ctx.rope_mask_ion) {
                ctx.last_mask_kv_bucket = 0;
            }
        } else if (ctx.opt_mmap_ion && !buf.is_mapped()) {
            buf.map();
        }
    };

    RecurrentBatch state;
    if (!state.prepare(ctx, rt, rec_buf, g, first_gdn, n_gdn_layers, gdn_conv_dim)) {
        return GGML_STATUS_FAILED;
    }
    const auto& gdn_conv4_layer_offs = state.gdn_conv4_layer_offs;
    const auto& gdn_conv4_base = state.gdn_conv4_base;
    const auto& gdn_n_seqs = state.gdn_n_seqs;
    const auto& gdn_rs_head = state.gdn_rs_head;
    const auto& gdn_conv4_slot_bytes = state.gdn_conv4_slot_bytes;
    const auto& gdn_rec_slot_bytes = state.gdn_rec_slot_bytes;
    const auto& gdn_is_replay = state.gdn_is_replay;
    const auto& gdn_replay_keep = state.gdn_replay_keep;
    const auto& gdn_replay_n_pend = state.gdn_replay_n_pend;
    const auto& gdn_replay_n_rep = state.gdn_replay_n_rep;
    const auto& gdn_spk_slot_bytes = state.gdn_spk_slot_bytes;
    const auto& gdn_spv_slot_bytes = state.gdn_spv_slot_bytes;
    const auto& gdn_spgb_slot_bytes = state.gdn_spgb_slot_bytes;
    std::vector<uint64_t> gdn_conv_w_offs;
    uint64_t gdn_conv_w_base = 0;
    if (n_gdn_layers > 0) {
        // Pack all GDN transposed conv_w [4, conv_dim] into one contiguous ION buffer (Tag 16)
        const uint64_t pack_key = 0xCAFEBABE00000000ULL ^ g.structural_hash;
        {
            std::lock_guard<std::mutex> lk(wbuf0->mu);
            const size_t per_w = align_up_sz(4ULL * gdn_conv_dim * sizeof(float), 4096u);
            auto it = wbuf0->transposed_conv_w.find(pack_key);
            if (it == wbuf0->transposed_conv_w.end()) {
                IonBuffer packed_ib = rt->alloc_ion(n_gdn_layers * per_w);
                std::vector<float> raw(4ULL * gdn_conv_dim);
                std::vector<float> tmaj(4ULL * gdn_conv_dim);
                size_t gi = 0;
                for (const auto& l : g.layers) {
                    if (!l.is_gdn) continue;
                    wbuf0->read_raw(wbuf0->offset_of(l.gdn_conv_w), raw.data(), raw.size() * sizeof(float));
                    for (uint32_t c = 0; c < gdn_conv_dim; ++c) {
                        for (uint32_t k = 0; k < 4u; ++k) {
                            tmaj[static_cast<size_t>(k) * gdn_conv_dim + c] = raw[static_cast<size_t>(c) * 4u + k];
                        }
                    }
                    packed_ib.upload(tmaj.data(), tmaj.size() * sizeof(float), gi * per_w);
                    ++gi;
                }
                gdn_conv_w_base = packed_ib.device_addr();
                wbuf0->transposed_conv_w.emplace(pack_key, std::move(packed_ib));
            } else {
                gdn_conv_w_base = it->second.device_addr();
            }
            for (size_t gi = 0; gi < n_gdn_layers; ++gi) {
                gdn_conv_w_offs.push_back(gi * per_w);
            }
        }
    }

    if (prof) {
        double dt = us_since(tp0);
        if (is_dec_fast) ctx.prof.dec_meta_us += dt;
        else ctx.prof.pp_meta_us += dt;
        tp0 = std::chrono::steady_clock::now();
    }

    // Decide whether to execute fused direct-to-BF16 GET_ROWS on tok_embd (zero F32 intermediate!)
    GgmlType embd_gt{};
    const bool use_fused_get_rows =
        ctx.opt_fused_get_rows && g.has_fused_get_rows &&
        g.tok_embd_weight != nullptr && g.tok_embd_ids != nullptr &&
        (g.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_weight->buffer)) &&
        g.tok_embd_weight->data != nullptr &&
        ggml_is_contiguous(g.tok_embd_weight) &&
        map_ggml_embd_type(g.tok_embd_weight->type, embd_gt);

    const int32_t* tok_ids_ptr = nullptr;
    if (use_fused_get_rows) {
        if ((g.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_ids->buffer)) &&
            g.tok_embd_ids->data != nullptr) {
            tok_ids_ptr = static_cast<const int32_t*>(g.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(g.M);
            if (!read_tensor_to_host(g.tok_embd_ids, ctx.host_tok_ids_buf.data(), g.M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            tok_ids_ptr = ctx.host_tok_ids_buf.data();
        }
        ctx.stats.fused_get_rows_hits++;
    } else {
        // Fallback path: read F32 input_embd [M, hidden_size] and convert to BF16
        const size_t inp_elems = static_cast<size_t>(g.M) * g.hidden_size;
        ctx.host_bf16_in.resize(inp_elems);
        if ((g.input_embd->buffer == nullptr || ggml_backend_buffer_is_host(g.input_embd->buffer)) &&
            g.input_embd->data != nullptr) {
            f32_to_bf16_vec(static_cast<const float*>(g.input_embd->data), ctx.host_bf16_in.data(), inp_elems);
        } else {
            ctx.host_f32_in.resize(inp_elems);
            if (!read_tensor_to_host(g.input_embd, ctx.host_f32_in.data(), inp_elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), inp_elems);
        }
    }

    if (prof) {
        double dt = us_since(tp0);
        if (is_dec_fast) ctx.prof.dec_embd_us += dt;
        else ctx.prof.pp_embd_us += dt;
    }

    // Optional inp_out_ids
    ctx.host_outids_buf.clear();
    bool outids_identity = (g.n_outputs == g.M);
    if (g.inp_out_ids != nullptr && g.n_outputs != 0) {
        ctx.host_outids_buf.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_out_ids, ctx.host_outids_buf.data(), g.n_outputs * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        if (outids_identity) {
            for (uint32_t i = 0; i < g.n_outputs; ++i) {
                if (ctx.host_outids_buf[i] != static_cast<int32_t>(i)) {
                    outids_identity = false;
                    break;
                }
            }
        }
    }

    // Determine effective stream decomposition for FA
    const uint32_t graph_fa_streams = (n_kv_streams > 1u) ? first_fa->fa_n_streams : 1u;
    const uint32_t graph_fa_tps = g.M / std::max<uint32_t>(1u, graph_fa_streams);
    if (graph_fa_streams * graph_fa_tps != g.M) return GGML_STATUS_FAILED;

    const uint64_t gdn_conv4_run_base = gdn_conv4_base + static_cast<uint64_t>(gdn_rs_head) * gdn_conv4_slot_bytes;
    const uint64_t gdn_rec_run_base =
        (rec_buf ? rec_buf->base_addr : 0ULL) + static_cast<uint64_t>(gdn_rs_head) * gdn_rec_slot_bytes;
    const uint64_t gdn_spk_run_base =
        (gdn_is_replay && rec_buf) ? (rec_buf->base_addr + static_cast<uint64_t>(gdn_rs_head) * gdn_spk_slot_bytes) : 0ULL;
    const uint64_t gdn_spv_run_base =
        (gdn_is_replay && rec_buf) ? (rec_buf->base_addr + static_cast<uint64_t>(gdn_rs_head) * gdn_spv_slot_bytes) : 0ULL;
    const uint64_t gdn_spgb_run_base =
        (gdn_is_replay && rec_buf) ? (rec_buf->base_addr + static_cast<uint64_t>(gdn_rs_head) * gdn_spgb_slot_bytes) : 0ULL;

    // Ensure cached RoPE inverse frequency table is built once per model config
    const uint32_t rotary_dim_fa = (first_fa->rope.n_dims > 0)
                                       ? static_cast<uint32_t>(first_fa->rope.n_dims)
                                       : first_fa->head_dim;
    const uint32_t half_R = rotary_dim_fa / 2u;
    if (ctx.opt_incr_rope) {
        if (!ctx.llm_rope_table.matches(first_fa->rope, first_fa->head_dim, freq_factors_ptr)) {
            build_rope_freq_table(first_fa->rope, freq_factors_ptr, first_fa->head_dim, ctx.llm_rope_table);
        }
    }

    // Invalidate any prior unconsumed lazy logits from this backend context
    if (ctx.pending_head_unconsumed) {
        ctx.stats.lazy_head_skipped++;
        ctx.pending_head_unconsumed = false;
    }
    ctx.pending_logits_gen++;

    NextTokenRows nextn{ctx, g, wbuf0};
    auto run_sampling_if_needed = [&](const uint16_t* bf16_logits_ptr) {
        if (!g.sampling_tail.valid || !g.sampling_tail.sampled_token) return;
        if (!ctx.opt_stoch_sampling) {
            // Ablation mode: only handle legacy pure greedy
            const bool is_greedy =
                (g.sampling_tail.stages.size() == 1 &&
                 g.sampling_tail.stages[0].kind == SamplingStage::Kind::Greedy) ||
                g.sampled_is_temp0_greedy;
            if (!is_greedy) return;
        }
        execute_bf16_sampling_chain(ctx, g, bf16_logits_ptr, g.vocab_size);
    };

    auto finish_backend_greedy_argmax_rows = [&](uint32_t n_rows_avail, uint32_t vocab) {
        if (g.sampled_rows.empty() || n_rows_avail == 0 || vocab == 0) return;
        const size_t n_targets = g.sampled_rows.size();
        const size_t total_bf16_bytes = static_cast<size_t>(n_rows_avail) * vocab * sizeof(uint16_t);
        const uint16_t* logits_base = nullptr;
        const uint16_t* mapped = ctx.opt_mmap_ion
                                     ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                     : nullptr;
        if (mapped != nullptr) {
            ctx.logits_ion.invalidate(0, total_bf16_bytes);
            logits_base = mapped;
        } else {
            ctx.host_bf16_out.resize(static_cast<size_t>(n_rows_avail) * vocab);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), total_bf16_bytes, 0);
            logits_base = ctx.host_bf16_out.data();
        }

        std::vector<uint32_t> best_idx(n_targets, 0);
        std::vector<float> best_logit(n_targets, 0.0f);
        auto run_range = [&](size_t t_begin, size_t t_end) {
            for (size_t t = t_begin; t < t_end; ++t) {
                const uint32_t r = std::min(g.sampled_rows[t].row_idx, n_rows_avail - 1u);
                const uint16_t* row_ptr = logits_base + static_cast<size_t>(r) * vocab;
                uint32_t best = argmax_bf16_neon(row_ptr, vocab);
                best_idx[t] = best;
                best_logit[t] = (best < vocab) ? bf16_to_f32(row_ptr[best]) : 0.0f;
            }
        };

        if (n_targets >= 2u) {
            g_thread_pool().parallel_for(n_targets, 1u, run_range);
        } else {
            run_range(0u, n_targets);
        }

        for (size_t t = 0; t < n_targets; ++t) {
            const auto& sr = g.sampled_rows[t];
            uint32_t best = best_idx[t];
            int32_t tok = static_cast<int32_t>(best);
            float max_logit = best_logit[t];
            if (sr.is_temp0_greedy) {
                if (sr.candidates != nullptr) {
                    write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), /*keep_shadow=*/true);
                }
                if (sr.logits_tensor != nullptr) {
                    write_tensor_from_host(sr.logits_tensor, &max_logit, sizeof(float), /*keep_shadow=*/true);
                }
            } else if (sr.candidates != nullptr) {
                size_t nc = static_cast<size_t>(ggml_nelements(sr.candidates));
                std::vector<int32_t> cands(nc, 0);
                if (read_tensor_to_host(sr.candidates, cands.data(), nc * sizeof(int32_t)) &&
                    best < nc) {
                    tok = cands[best];
                }
            }
            if (sr.token_tensor != nullptr) {
                write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), /*keep_shadow=*/true);
            }
            ctx.stats.backend_argmax_hits++;
        }
    };

    // ------------------------------------------------------------------------
    // FAST BATCHED DECODE & MTP K+1 VERIFY PATH (M = 1..8):
    //   1 SINGLE MULTI_FULLNET LAUNCH for ALL N layers + output_norm + lm_head!
    //   Zero GDMA patching, zero CMD re-upload, 100% Plan Cache HIT via tag relocation!
    //   Covers:
    //     - Single-stream decode (M=1, with mapped ION + fused GET_ROWS + 4B incremental mask + BF16 sampling)
    //     - Single-seq MTP K+1 speculative verification (M=2..8, gdn_n_seqs=1, rs_replay native in-LMEM rollback!)
    //     - Multi-stream decode (kv_unified=false, B=2..8, n_tps=1)
    //     - Unified-KV batched decode (kv_unified=true, B=2..8, arbitrary k_idxs)
    // ------------------------------------------------------------------------
    const bool is_single_seq_verify =
        (g.M >= 2u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (n_kv_streams == 1u) &&
        (n_gdn_layers == 0 || (gdn_n_seqs == 1u && first_gdn->gdn_n_seq_tokens == g.M));
    const bool eligible_batched_decode =
        (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (((n_kv_streams == 1u || graph_fa_tps == 1u) && (n_gdn_layers == 0 || gdn_n_seqs == g.M)) ||
         is_single_seq_verify) &&
        g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && outids_identity;

    if (eligible_batched_decode) {
        auto tp_vtot = (prof && is_single_seq_verify) ? std::chrono::steady_clock::now()
                                                      : std::chrono::steady_clock::time_point{};
        auto tp_plan = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::vector<uint32_t> all_toks(g.M);
        for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
        auto compact = compact_decode_rows(ctx, g.M, n_kv_streams, max_seq, mask_cols,
                                           has_kv_rows, kv_rows_slices, shifted);
        if (shifted) kv_buf->order_rows(compact);
        const uint32_t need = compact.longest ? compact.longest : compute_max_active_kv_for_tokens(all_toks) + 1u;
        const uint32_t kv_bucket = choose_kv_bucket(need, max_seq);

        const bool use_multi_tags = (g.M > 1u);
        const bool per_stream_read = (n_kv_streams > 1u);
        const bool per_token_write = use_multi_tags;

        uint64_t plan_key = g.structural_hash;
        plan_key ^= static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL;
        plan_key ^= (static_cast<uint64_t>(g.M) << 32);
        plan_key ^= (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48);
        plan_key ^= (static_cast<uint64_t>(per_token_write ? 1u : 0u) << 49);
        plan_key ^= detail::recurrent_plan_key(gdn_n_seqs, compact.rows, gdn_replay_n_pend,
                                              gdn_replay_keep, gdn_replay_n_rep);

        CachedLlmPlan* plan = nullptr;
        auto it = ctx.decode_plans.find(plan_key);
        if (it != ctx.decode_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.decode_plans.size() >= BackendContext::kMaxDecodePlans && !ctx.decode_lru.empty()) {
                uint64_t evict = ctx.decode_lru.front();
                ctx.decode_lru.pop_front();
                ctx.decode_plans.erase(evict);
            }
            LlmPlanExecConfig pcfg;
            pcfg.M = g.M;
            pcfg.kv_bucket = kv_bucket;
            pcfg.max_seq = max_seq;
            pcfg.fuse_head = true;
            pcfg.index_streams = compact.rows;
            pcfg.fa_n_streams = g.M;
            pcfg.fa_per_token_kv_write = per_token_write;
            pcfg.fa_per_stream_kv_read = per_stream_read;
            pcfg.gdn_n_seqs = (n_gdn_layers > 0) ? gdn_n_seqs : 1u;
            pcfg.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
            pcfg.gdn_rec_slot_stride = gdn_rec_slot_bytes;
            pcfg.gdn_is_replay = gdn_is_replay;
            pcfg.gdn_replay_keep = gdn_replay_keep;
            pcfg.gdn_replay_n_pend = gdn_replay_n_pend;
            for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                pcfg.gdn_replay_n_rep[s] = gdn_replay_n_rep[s];
            }
            pcfg.gdn_spk_slot_stride = gdn_spk_slot_bytes;
            pcfg.gdn_spv_slot_stride = gdn_spv_slot_bytes;
            pcfg.gdn_spgb_slot_stride = gdn_spgb_slot_bytes;

            bool need_ext = false;
            CachedLlmPlan built = build_llm_plan(
                ctx, *rt, g, pcfg, gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
            auto ins = ctx.decode_plans.emplace(plan_key, std::move(built));
            ctx.decode_lru.push_back(plan_key);
            plan = &ins.first->second;
        }
        if (prof && is_dec_fast) ctx.prof.dec_plan_us += us_since(tp_plan);

        auto tp_up = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        ensure_ion(ctx.logits_ion, static_cast<size_t>(g.M) * g.vocab_size * sizeof(uint16_t));

        // Write BF16 hidden states [B, hidden_size] directly into mapped neuron_ion (zero S2D ioctl!)
        const size_t tok_bytes = static_cast<size_t>(g.M) * g.hidden_size * sizeof(uint16_t);
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, dst_bf16);
            } else {
                std::memcpy(dst_bf16, ctx.host_bf16_in.data(), tok_bytes);
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, tok_bytes);
        } else {
            if (use_fused_get_rows) {
                ctx.host_bf16_in.resize(static_cast<size_t>(g.M) * g.hidden_size);
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
            }
            ctx.neuron_ion.upload(ctx.host_bf16_in.data(), tok_bytes, plan->neuron_layout.hidden);
        }
        if (prof && is_dec_fast) {
            ctx.prof.dec_embd_us += us_since(tp_up);
            tp_up = std::chrono::steady_clock::now();
        }

        // Fill RoPE cos/sin [B, half_R] + attention mask [B, kv_bucket] directly in mapped rope_mask_ion!
        const uint64_t kv_epoch = kv_buf->clear_epoch.load(std::memory_order_relaxed);
        const uint32_t k0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % max_seq);
        const bool simple_causal_m1 = g.M == 1u && !compact.rows && n_kv_streams == 1u &&
            mask_view.simple_decode(k0, ctx.host_pos_buf[0]);
        uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (mapped_rope) {
            auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          g.M, first_fa->head_dim, cos_p, sin_p);
            }
            if (simple_causal_m1) {
                const bool can_incr_mask =
                    ctx.opt_incr_rope &&
                    ctx.last_mask_ion_addr == ctx.rope_mask_ion.device_addr() &&
                    ctx.last_mask_kv_epoch == kv_epoch &&
                    ctx.last_mask_kv_bucket == kv_bucket &&
                    k0 == ctx.last_mask_pos + 1u &&
                    k0 < kv_bucket;
                if (can_incr_mask) {
                    mask_p[k0] = 0.0f;
                    ctx.rope_mask_ion.flush(plan->rope_layout.cos_off, static_cast<size_t>(half_R) * sizeof(float));
                    ctx.rope_mask_ion.flush(plan->rope_layout.sin_off, static_cast<size_t>(half_R) * sizeof(float));
                    ctx.rope_mask_ion.flush(plan->rope_layout.mask_off + static_cast<size_t>(k0) * sizeof(float),
                                            sizeof(float));
                } else {
                    for (uint32_t k = 0; k < kv_bucket; ++k) {
                        mask_p[k] = (k <= k0) ? 0.0f : -1e9f;
                    }
                    ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
                }
                ctx.last_mask_ion_addr = ctx.rope_mask_ion.device_addr();
                ctx.last_mask_kv_epoch = kv_epoch;
                ctx.last_mask_kv_bucket = kv_bucket;
                ctx.last_mask_pos = k0;
            } else {
                if (compact.rows) {
                    compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                        mapped_rope + plan->rope_layout.kv_rows_off));
                } else {
                    fill_mask_rows_for_tokens(all_toks, kv_bucket, mask_p);
                }
                ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
                ctx.last_mask_kv_bucket = 0;
            }
        } else {
            ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
            auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          g.M, first_fa->head_dim, cos_p, sin_p);
            }
            if (compact.rows) {
                compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                    ctx.host_rope_buf.data() + plan->rope_layout.kv_rows_off));
            } else {
                fill_mask_rows_for_tokens(all_toks, kv_bucket, mask_p);
            }
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
            ctx.last_mask_kv_bucket = 0;
        }
        if (prof && is_dec_fast) ctx.prof.dec_rope_us += us_since(tp_up);

        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        if (per_stream_read) {
            for (uint32_t s = 0; s < g.M; ++s) {
                uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / max_seq);
                req.inputs.push_back({kv_buf->base_addr + static_cast<uint64_t>(strm) * kv_stream_bytes,
                                      make_tagged_addr(kMultiKvReadTags[s], 0), 0});
            }
        } else {
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
        }
        if (per_token_write) {
            for (uint32_t s = 0; s < g.M; ++s) {
                uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / max_seq);
                uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[s] % max_seq);
                uint64_t w_shift = static_cast<uint64_t>(strm) * kv_stream_bytes +
                                   static_cast<uint64_t>(local_c) * first_fa->head_dim * 2ULL;
                req.inputs.push_back({kv_buf->base_addr + w_shift,
                                      make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
            }
        } else {
            uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[0] / max_seq);
            uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % max_seq);
            uint64_t w_shift = static_cast<uint64_t>(strm) * kv_stream_bytes +
                               static_cast<uint64_t>(local_c) * first_fa->head_dim * 2ULL;
            req.inputs.push_back({kv_buf->base_addr + w_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
            req.inputs.push_back({kv_buf->base_addr + w_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
        }
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        if (n_gdn_layers > 0) {
            req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            req.inputs.push_back({gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
            if (gdn_is_replay) {
                req.inputs.push_back({gdn_spk_run_base, make_tagged_addr(kTagGdnSpk, 0), 0});
                req.inputs.push_back({gdn_spv_run_base, make_tagged_addr(kTagGdnSpv, 0), 0});
                req.inputs.push_back({gdn_spgb_run_base, make_tagged_addr(kTagGdnSpgb, 0), 0});
            }
        }
        req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        plan->cmd.fill_request(req);

        auto tp_npu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
        if (prof) {
            const double npu_dt = us_since(tp_npu);
            if (is_single_seq_verify) {
                ctx.prof.verify_npu_us += npu_dt;
                if (gdn_is_replay && gdn_replay_n_rep[0] < 6u) {
                    ctx.prof.verify_nrep_calls[gdn_replay_n_rep[0]]++;
                    ctx.prof.verify_nrep_npu_us[gdn_replay_n_rep[0]] += npu_dt;
                }
            } else if (is_dec_fast) {
                ctx.prof.dec_npu_us += npu_dt;
            }
        }

        auto tp_post = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        nextn.publish(plan->neuron_layout);

        // Attach zero-copy ReadyIon hook on logits_tensor (BF16->FP32 directly into caller dst on get_tensor!)
        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::ReadyIon;
        pe.n_outputs = g.M;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        nextn.attach_pending_logits(g.logits_tensor, std::move(pe));

        // If upstream --backend-sampling is active:
        //   - Single-row (at logits_row) full-stack (greedy OR stochastic top_k/top_p/min_p/temp/dist): run_sampling_if_needed
        //   - Multi-row (B=1..8) greedy argmax: parallel NEON BF16 argmax directly on mapped logits!
        if (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) {
            const uint32_t r = std::min<uint32_t>(
                static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), g.M - 1u);
            const size_t row_off_elems = static_cast<size_t>(r) * g.vocab_size;
            const size_t row_bytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
            const uint16_t* mapped_logits = ctx.opt_mmap_ion
                                                ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                                : nullptr;
            if (mapped_logits) {
                ctx.logits_ion.invalidate(row_off_elems * sizeof(uint16_t), row_bytes);
                run_sampling_if_needed(mapped_logits + row_off_elems);
            } else {
                ctx.host_bf16_out.resize(g.vocab_size);
                ctx.logits_ion.download(ctx.host_bf16_out.data(), row_bytes, row_off_elems * sizeof(uint16_t));
                run_sampling_if_needed(ctx.host_bf16_out.data());
            }
        } else if (!g.sampled_rows.empty()) {
            finish_backend_greedy_argmax_rows(g.M, g.vocab_size);
        }
        if (prof) {
            if (is_single_seq_verify) {
                ctx.prof.verify_total_us += us_since(tp_vtot);
                ctx.prof.verify_calls++;
                ctx.prof.verify_tokens += g.M;
            } else if (is_dec_fast) {
                ctx.prof.dec_post_us += us_since(tp_post);
                ctx.prof.dec_calls++;
            }
        }

        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ------------------------------------------------------------------------
    // GENERAL PREFILL / MULTI-STREAM PREFILL / MIXED PREFILL+DECODE PATH:
    //   Supports:
    //     1. Single-stream prefill (contiguous k_idxs, structural chunk 256/512 + 256-aligned bucket)
    //     2. Equal multi-stream prefill (n_kv_streams > 1, 1..8 streams, e.g. llama-perplexity default 4x128)
    //     3. Unified-KV + Multi-Seq GDN prefill (M > 512)
    //     4. Arbitrary mixed Prefill+Decode / non-contiguous k_idxs (kv_write_runs)
    // ------------------------------------------------------------------------
    // Prefill overwrites rope_mask_ion with multi-row mask -> invalidate decode incremental mask cache!
    ctx.last_mask_kv_bucket = 0;

    const bool need_h_nextn_all = (g.h_nextn_dev != nullptr);
    const bool want_all_outputs = (g.inp_out_ids == nullptr) || need_h_nextn_all;
    if (g.has_output_norm || g.has_lm_head) {
        const uint32_t collect_rows = want_all_outputs ? g.M : g.n_outputs;
        ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);
    }

    // Check if equal multi-stream contiguous layout applies (n_kv_streams > 1 && graph_fa_streams <= 8)
    bool is_equal_multistream = (n_kv_streams > 1u && graph_fa_streams <= GqaAttentionConfig::kMaxTagStreams);
    if (is_equal_multistream) {
        for (uint32_t s = 0; s < graph_fa_streams; ++s) {
            const int64_t k0 = ctx.host_kidxs_buf[s * graph_fa_tps];
            const uint32_t strm0 = static_cast<uint32_t>(k0 / max_seq);
            for (uint32_t ii = 1; ii < graph_fa_tps; ++ii) {
                const int64_t ki = ctx.host_kidxs_buf[s * graph_fa_tps + ii];
                if (ki != k0 + static_cast<int64_t>(ii) || static_cast<uint32_t>(ki / max_seq) != strm0) {
                    is_equal_multistream = false;
                    break;
                }
            }
            if (!is_equal_multistream) break;
        }
    }

    // Shared prefill helpers (cached GDN WY constants, mapped ION + fused GET_ROWS, 4-thread RoPE & Mask)
    auto upload_gdn_wy_if_needed = [&](const CachedLlmPlan* plan) {
        if (n_gdn_layers == 0) return;
        if (ctx.cached_gdn_wy_bytes.empty()) {
            fill_gdn_wy_constants(ctx.cached_gdn_wy_bytes, kGdnWyChunkSize);
        }
        if (ctx.gdn_wy_ion_addr != ctx.neuron_ion.device_addr() ||
            ctx.gdn_wy_offset != plan->neuron_layout.gdn_wy_const) {
            ctx.neuron_ion.upload(ctx.cached_gdn_wy_bytes.data(), ctx.cached_gdn_wy_bytes.size(),
                                  plan->neuron_layout.gdn_wy_const);
            ctx.gdn_wy_ion_addr = ctx.neuron_ion.device_addr();
            ctx.gdn_wy_offset = plan->neuron_layout.gdn_wy_const;
        }
    };

    auto write_chunk_hidden_contiguous = [&](const CachedLlmPlan* plan, uint32_t c0, uint32_t cur_M) {
        const size_t chunk_bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr + c0, cur_M,
                                          g.hidden_size, g.tok_embd_scale, dst_bf16);
            } else {
                std::memcpy(dst_bf16, ctx.host_bf16_in.data() + static_cast<size_t>(c0) * g.hidden_size,
                            chunk_bytes);
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, chunk_bytes);
        } else {
            if (use_fused_get_rows) {
                ctx.host_bf16_in.resize(static_cast<size_t>(cur_M) * g.hidden_size);
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr + c0, cur_M,
                                          g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
                ctx.neuron_ion.upload(ctx.host_bf16_in.data(), chunk_bytes, plan->neuron_layout.hidden);
            } else {
                ctx.neuron_ion.upload(ctx.host_bf16_in.data() + static_cast<size_t>(c0) * g.hidden_size,
                                      chunk_bytes, plan->neuron_layout.hidden);
            }
        }
    };

    auto write_chunk_hidden_gathered = [&](const CachedLlmPlan* plan, const std::vector<uint32_t>& tok_list) {
        const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
        const size_t chunk_bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
        std::vector<int32_t> gathered_ids;
        if (use_fused_get_rows) {
            gathered_ids.resize(cur_M);
            for (uint32_t idx = 0; idx < cur_M; ++idx) gathered_ids[idx] = tok_ids_ptr[tok_list[idx]];
        }
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, gathered_ids.data(), cur_M,
                                          g.hidden_size, g.tok_embd_scale, dst_bf16);
            } else {
                for (uint32_t idx = 0; idx < cur_M; ++idx) {
                    std::memcpy(dst_bf16 + static_cast<size_t>(idx) * g.hidden_size,
                                ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[idx]) * g.hidden_size,
                                g.hidden_size * sizeof(uint16_t));
                }
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, chunk_bytes);
        } else {
            std::vector<uint16_t> chunk_bf16_in(static_cast<size_t>(cur_M) * g.hidden_size);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, gathered_ids.data(), cur_M,
                                          g.hidden_size, g.tok_embd_scale, chunk_bf16_in.data());
            } else {
                for (uint32_t idx = 0; idx < cur_M; ++idx) {
                    std::memcpy(chunk_bf16_in.data() + static_cast<size_t>(idx) * g.hidden_size,
                                ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[idx]) * g.hidden_size,
                                g.hidden_size * sizeof(uint16_t));
                }
            }
            ctx.neuron_ion.upload(chunk_bf16_in.data(), chunk_bytes, plan->neuron_layout.hidden);
        }
    };

    auto write_chunk_rope_and_mask = [&](const CachedLlmPlan* plan,
                                         const int32_t* chunk_pos_ptr,
                                         const std::vector<uint32_t>& tok_list,
                                         uint32_t cur_M,
                                         uint32_t kv_bucket,
                                         const detail::PrefillRows* packed = nullptr) {
        auto fill_into = [&](uint8_t* base_buf) {
            auto* cos_p = reinterpret_cast<float*>(base_buf + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(base_buf + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(base_buf + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                if (cur_M >= 64u) {
                    const uint32_t out_pairs = ctx.llm_rope_table.out_pairs;
                    g_thread_pool().parallel_for(cur_M, 32u, [&](size_t mb, size_t me) {
                        const uint32_t sub_M = static_cast<uint32_t>(me - mb);
                        if (!mrope_used) {
                            compute_ggml_rope_cos_sin_fast(
                                ctx.llm_rope_table, chunk_pos_ptr + mb, sub_M,
                                cos_p + mb * out_pairs, sin_p + mb * out_pairs);
                        } else {
                            std::vector<int32_t> sub_pos(4u * sub_M);
                            for (uint32_t ax = 0; ax < 4u; ++ax) {
                                std::memcpy(sub_pos.data() + ax * sub_M,
                                            chunk_pos_ptr + ax * cur_M + mb,
                                            sub_M * sizeof(int32_t));
                            }
                            compute_ggml_rope_cos_sin_fast(
                                ctx.llm_rope_table, sub_pos.data(), sub_M,
                                cos_p + mb * out_pairs, sin_p + mb * out_pairs);
                        }
                    });
                } else {
                    compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, chunk_pos_ptr, cur_M, cos_p, sin_p);
                }
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, chunk_pos_ptr, freq_factors_ptr,
                                          cur_M, first_fa->head_dim, cos_p, sin_p);
            }
            if (packed && packed->view.rows) {
                packed->fill(tok_list, ctx.host_mask_f16.data(), mask_p, kv_bucket,
                             reinterpret_cast<uint32_t*>(base_buf + plan->rope_layout.kv_rows_off));
            } else if (plan->rope_layout.diagonal_mask) {
                detail::fill_diagonal_mask(mask_p);
            } else if (cur_M >= 64u && kv_bucket >= 256u) {
                g_thread_pool().parallel_for(cur_M, 32u, [&](size_t mb, size_t me) {
                    for (size_t i = mb; i < me; ++i)
                        mask_view.fill(tok_list[i], kv_bucket, mask_p + i * kv_bucket);
                });
            } else {
                fill_mask_rows_for_tokens(tok_list, kv_bucket, mask_p);
            }
        };

        uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (mapped_rope) {
            fill_into(mapped_rope);
            ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
        } else {
            ctx.host_rope_buf.resize(plan->rope_layout.total_bytes);
            fill_into(ctx.host_rope_buf.data());
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
        }
    };

    auto collect_chunk_hidden = [&](const CachedLlmPlan* plan,
                                    const std::vector<uint32_t>& tok_list,
                                    bool contiguous,
                                    uint32_t c0,
                                    uint32_t cur_M) {
        if (!(g.has_output_norm || g.has_lm_head)) return;
        const size_t row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
        const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (contiguous && want_all_outputs) {
            const size_t nbytes = static_cast<size_t>(cur_M) * row_bytes;
            if (m_neu) {
                ctx.neuron_ion.invalidate(plan->neuron_layout.hidden, nbytes);
                std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(c0) * g.hidden_size,
                            m_neu + plan->neuron_layout.hidden, nbytes);
            } else {
                ctx.neuron_ion.download(
                    ctx.pending_hidden_bf16.data() + static_cast<size_t>(c0) * g.hidden_size,
                    nbytes, plan->neuron_layout.hidden);
            }
        } else if (contiguous) {
            for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                int32_t tok = ctx.host_outids_buf[oi];
                if (tok >= static_cast<int32_t>(c0) && tok < static_cast<int32_t>(c0 + cur_M)) {
                    uint32_t local_idx = static_cast<uint32_t>(tok) - c0;
                    const size_t src_off = plan->neuron_layout.hidden + static_cast<size_t>(local_idx) * row_bytes;
                    if (m_neu) {
                        ctx.neuron_ion.invalidate(src_off, row_bytes);
                        std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                                    m_neu + src_off, row_bytes);
                    } else {
                        ctx.neuron_ion.download(
                            ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                            row_bytes, src_off);
                    }
                }
            }
        } else {
            const size_t nbytes = static_cast<size_t>(cur_M) * row_bytes;
            std::vector<uint16_t> chunk_bf16_out;
            const uint16_t* src_rows = nullptr;
            if (m_neu) {
                ctx.neuron_ion.invalidate(plan->neuron_layout.hidden, nbytes);
                src_rows = reinterpret_cast<const uint16_t*>(m_neu + plan->neuron_layout.hidden);
            } else {
                chunk_bf16_out.resize(static_cast<size_t>(cur_M) * g.hidden_size);
                ctx.neuron_ion.download(chunk_bf16_out.data(), nbytes, plan->neuron_layout.hidden);
                src_rows = chunk_bf16_out.data();
            }
            if (want_all_outputs) {
                for (uint32_t idx = 0; idx < cur_M; ++idx) {
                    std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok_list[idx]) * g.hidden_size,
                                src_rows + static_cast<size_t>(idx) * g.hidden_size, row_bytes);
                }
            } else {
                for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                    int32_t target_tok = ctx.host_outids_buf[oi];
                    for (uint32_t idx = 0; idx < cur_M; ++idx) {
                        if (static_cast<int32_t>(tok_list[idx]) == target_tok) {
                            std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                                        src_rows + static_cast<size_t>(idx) * g.hidden_size, row_bytes);
                            break;
                        }
                    }
                }
            }
        }
    };

    // Helper: materialize optional h_nextn_dev (all M rows), gather inp_out_ids if needed,
    // and defer Output Head (output_norm + lm_head) until llama.cpp actually reads logits_tensor!
    auto run_output_head = [&]() -> ggml_status {
        nextn.prefill(need_h_nextn_all);
        if (!g.has_output_norm || !g.has_lm_head || !g.n_outputs) return GGML_STATUS_SUCCESS;
        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) return GGML_STATUS_FAILED;

        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::DeferredHead;
        pe.n_outputs = g.n_outputs;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        pe.wbuf_handle = g.layers[0].attn_norm_w->buffer;
        pe.output_norm_w_off = wbuf0->offset_of(g.output_norm_w);
        pe.output_norm_eps = g.output_norm_eps;
        pe.lm_head_w_off = hmeta.w_offset;
        pe.lm_head_q_off = hmeta.q_offset;
        pe.lm_head_bits = hmeta.weight_bits;
        pe.lm_head_gs = hmeta.group_size;
        pe.lm_head_sym_zp = hmeta.sym_zp_bf16;
        pe.has_output_bias = (g.lm_head_b != nullptr);
        if (g.lm_head_b) pe.output_b_off = wbuf0->offset_of(g.lm_head_b);
        pe.logit_softcap = g.logit_softcap;

        const bool want_single_tail =
            (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr && g.n_outputs >= 1u && g.n_outputs <= 256u);
        const bool want_multi_rows =
            (!want_single_tail && !g.sampled_rows.empty() && g.n_outputs >= 1u && g.n_outputs <= 256u);
        if (want_single_tail || want_multi_rows) {
            // Prefill with --backend-sampling (single-row full-stack OR multi-row greedy!):
            // run head + BF16 sampler directly!
            const uint32_t cur_o = g.n_outputs;
            const size_t in_bytes = align_up_sz(static_cast<size_t>(cur_o) * g.hidden_size * sizeof(uint16_t), 4096u);
            ensure_ion(ctx.neuron_ion, in_bytes * 2u);
            ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_o) * g.vocab_size * sizeof(uint16_t));
            const uint64_t h_hash = g.structural_hash ^ 0x48454144ULL;
            if (ctx.head_plan.M != cur_o || ctx.head_plan.weight_hash != h_hash) {
                OutputHeadConfig hc;
                hc.M = cur_o;
                hc.hidden_size = g.hidden_size;
                hc.vocab_size = g.vocab_size;
                hc.lm_head_bits = hmeta.weight_bits;
                hc.group_size = hmeta.group_size;
                hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                hc.rms_eps = g.output_norm_eps;
                hc.has_output_bias = (g.lm_head_b != nullptr);
                hc.tag_input = kTagActNeuron;
                hc.offset_input = 0;
                hc.tag_norm_tmp = kTagActNeuron;
                hc.offset_norm_tmp = in_bytes;
                hc.tag_head_weights = kTagLayerWeights;
                hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                hc.offset_lm_head_w = hmeta.w_offset;
                hc.offset_lm_head_q = hmeta.q_offset;
                if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                hc.tag_logits = kTagLogitsOut;
                hc.offset_logits = 0;
                hc.logit_softcap = g.logit_softcap;
                auto hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                ctx.head_plan.cmd = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);
                ctx.head_plan.M = cur_o;
                ctx.head_plan.hidden_size = g.hidden_size;
                ctx.head_plan.vocab_size = g.vocab_size;
                ctx.head_plan.weight_hash = h_hash;
            }
            ctx.neuron_ion.upload(ctx.pending_hidden_bf16.data(),
                                  static_cast<size_t>(cur_o) * g.hidden_size * sizeof(uint16_t), 0);
            MultiFullnetRequest hreq;
            hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            ctx.head_plan.cmd.fill_request(hreq);
            rt->launch_sync(hreq);
            ctx.stats.multi_fullnet_launches++;
            if (want_single_tail) {
                const uint32_t r = std::min<uint32_t>(
                    static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), cur_o - 1u);
                const size_t row_off_elems = static_cast<size_t>(r) * g.vocab_size;
                const size_t row_bytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
                const uint16_t* mapped_logits = ctx.opt_mmap_ion
                                                    ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                                    : nullptr;
                if (mapped_logits) {
                    ctx.logits_ion.invalidate(row_off_elems * sizeof(uint16_t), row_bytes);
                    run_sampling_if_needed(mapped_logits + row_off_elems);
                } else {
                    ctx.host_bf16_out.resize(g.vocab_size);
                    ctx.logits_ion.download(ctx.host_bf16_out.data(), row_bytes, row_off_elems * sizeof(uint16_t));
                    run_sampling_if_needed(ctx.host_bf16_out.data());
                }
            } else {
                finish_backend_greedy_argmax_rows(cur_o, g.vocab_size);
            }
            pe.kind = PendingLogitsKind::ReadyIon;
            nextn.attach_pending_logits(g.logits_tensor, std::move(pe));
        } else {
            ctx.pending_head_unconsumed = true;
            nextn.attach_pending_logits(g.logits_tensor, std::move(pe));
        }
        return GGML_STATUS_SUCCESS;
    };

    if (is_equal_multistream) {
        // Equal multi-stream prefill (e.g., llama-perplexity default 4x128 or batched-bench 4x128)
        const uint32_t max_tps_chunk = detail::prefill_time_cap(graph_fa_streams, n_gdn_layers > 0, max_seq);
        const uint32_t chunk_tps_cap = std::min(graph_fa_tps, max_tps_chunk);
        const bool per_stream_tags = (graph_fa_streams > 1u);

        std::vector<int32_t> chunk_pos;

        for (uint32_t t0 = 0; t0 < graph_fa_tps; t0 += chunk_tps_cap) {
            auto tp_pplan = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const uint32_t cur_tps = std::min(chunk_tps_cap, graph_fa_tps - t0);
            const uint32_t cur_M = graph_fa_streams * cur_tps;

            std::vector<uint32_t> tok_list;
            tok_list.reserve(cur_M);
            for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                    tok_list.push_back(s * graph_fa_tps + t0 + ii);
                }
            }

            const uint32_t max_active_col = compute_max_active_kv_for_tokens(tok_list);
            const uint32_t kv_bucket = choose_kv_bucket(max_active_col + 1u, max_seq);

            const bool chunk_rep_first = (t0 == 0u);
            const bool chunk_rep_last = (t0 + cur_tps >= graph_fa_tps);
            const uint64_t chunk_rep_key = detail::recurrent_plan_key(
                gdn_n_seqs, 0, gdn_replay_n_pend, gdn_replay_keep && chunk_rep_last,
                chunk_rep_first ? gdn_replay_n_rep : nullptr);
            uint64_t plan_key = g.structural_hash ^
                                (static_cast<uint64_t>(cur_M) << 32) ^
                                (static_cast<uint64_t>(graph_fa_streams) << 44) ^
                                (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                (static_cast<uint64_t>(per_stream_tags ? 3ULL : 1ULL) << 56) ^
                                chunk_rep_key;

            CachedLlmPlan* plan = nullptr;
            auto lookup_or_build = [&](bool use_lru) -> CachedLlmPlan* {
                if (use_lru) {
                    auto it = ctx.prefill_plans.find(plan_key);
                    if (it != ctx.prefill_plans.end()) {
                        ctx.stats.plan_cache_hits++;
                        return &it->second;
                    }
                    ctx.stats.plan_cache_misses++;
                    if (ctx.prefill_plans.size() >= BackendContext::kMaxPrefillPlans && !ctx.prefill_lru.empty()) {
                        uint64_t evict = ctx.prefill_lru.front();
                        ctx.prefill_lru.pop_front();
                        ctx.prefill_plans.erase(evict);
                    }
                } else if (ctx.tail_prefill_key == plan_key && ctx.tail_prefill_plan.n_groups > 0) {
                    ctx.stats.plan_cache_hits++;
                    return &ctx.tail_prefill_plan;
                } else {
                    ctx.stats.plan_cache_misses++;
                }

                LlmPlanExecConfig pcfg;
                pcfg.M = cur_M;
                pcfg.kv_bucket = kv_bucket;
                pcfg.max_seq = max_seq;
                pcfg.fuse_head = false;
                pcfg.fa_n_streams = graph_fa_streams;
                pcfg.fa_per_token_kv_write = per_stream_tags;
                pcfg.fa_per_stream_kv_read = true;
                pcfg.gdn_n_seqs = (n_gdn_layers > 0) ? graph_fa_streams : 1u;
                pcfg.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
                pcfg.gdn_rec_slot_stride = gdn_rec_slot_bytes;
                pcfg.gdn_is_replay = gdn_is_replay;
                pcfg.gdn_replay_keep = gdn_replay_keep && chunk_rep_last;
                pcfg.gdn_replay_n_pend = gdn_replay_n_pend;
                if (chunk_rep_first) {
                    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                        pcfg.gdn_replay_n_rep[s] = gdn_replay_n_rep[s];
                    }
                }
                pcfg.gdn_spk_slot_stride = gdn_spk_slot_bytes;
                pcfg.gdn_spv_slot_stride = gdn_spv_slot_bytes;
                pcfg.gdn_spgb_slot_stride = gdn_spgb_slot_bytes;

                bool need_ext = false;
                CachedLlmPlan built = build_llm_plan(
                    ctx, *rt, g, pcfg, gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
                if (use_lru) {
                    auto ins = ctx.prefill_plans.emplace(plan_key, std::move(built));
                    ctx.prefill_lru.push_back(plan_key);
                    return &ins.first->second;
                }
                ctx.tail_prefill_plan = std::move(built);
                ctx.tail_prefill_key = plan_key;
                return &ctx.tail_prefill_plan;
            };
            plan = lookup_or_build(cur_tps == chunk_tps_cap);
            if (prof) ctx.prof.pp_plan_us += us_since(tp_pplan);

            auto tp_prope = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
            ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
            upload_gdn_wy_if_needed(plan);
            write_chunk_hidden_gathered(plan, tok_list);

            chunk_pos.resize(mrope_used ? (4u * cur_M) : cur_M);
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                uint32_t m = tok_list[idx];
                if (!mrope_used) {
                    chunk_pos[idx] = ctx.host_pos_buf[m];
                } else {
                    for (uint32_t ax = 0; ax < 4u; ++ax) {
                        chunk_pos[ax * cur_M + idx] = ctx.host_pos_buf[ax * g.M + m];
                    }
                }
            }
            write_chunk_rope_and_mask(plan, chunk_pos.data(), tok_list, cur_M, kv_bucket);
            if (prof) ctx.prof.pp_rope_us += us_since(tp_prope);

            MultiFullnetRequest req;
            req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                uint32_t tok0 = s * graph_fa_tps + t0;
                uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[tok0] / max_seq);
                uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[tok0] % max_seq);
                uint64_t r_base = kv_buf->base_addr + static_cast<uint64_t>(strm) * kv_stream_bytes;
                uint64_t w_base = r_base + static_cast<uint64_t>(local_c) * first_fa->head_dim * 2ULL;
                req.inputs.push_back({r_base, make_tagged_addr(kMultiKvReadTags[s], 0), 0});
                if (per_stream_tags) {
                    req.inputs.push_back({w_base, make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
                } else {
                    req.inputs.push_back({w_base, make_tagged_addr(kTagKvKWrite, 0), 0});
                    req.inputs.push_back({w_base, make_tagged_addr(kTagKvVWrite, 0), 0});
                }
            }
            req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            if (n_gdn_layers > 0) {
                req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                req.inputs.push_back({gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
                if (gdn_is_replay) {
                    req.inputs.push_back({gdn_spk_run_base, make_tagged_addr(kTagGdnSpk, 0), 0});
                    req.inputs.push_back({gdn_spv_run_base, make_tagged_addr(kTagGdnSpv, 0), 0});
                    req.inputs.push_back({gdn_spgb_run_base, make_tagged_addr(kTagGdnSpgb, 0), 0});
                }
            }
            auto tp_pnpu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ctx.stats.multi_fullnet_launches += plan->launch_prefill(*rt, req, *wbuf0);
            if (prof) ctx.prof.pp_npu_us += us_since(tp_pnpu);

            auto tp_ppost = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            collect_chunk_hidden(plan, tok_list, /*contiguous=*/false, 0u, cur_M);
            if (prof) ctx.prof.pp_post_us += us_since(tp_ppost);
        }

        auto st = run_output_head();
        if (st != GGML_STATUS_SUCCESS) return st;
        if (prof) ctx.prof.pp_calls++;
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // Unified-KV (n_kv_streams == 1) single-stream prefill OR arbitrary mixed Prefill+Decode!
    if (n_kv_streams != 1u) {
        return GGML_STATUS_FAILED; // Fallback only if > 8 streams with non-contiguous multi-stream KV
    }

    // The physical write runs are independent of the columns read by
    // each logical stream. Keep their source order and omit only columns
    // that the entire stream masks out, as in the MoE prefill path.
    auto packed_prefill = [&](const std::vector<uint32_t>& tokens) {
        if (!has_kv_rows || (n_gdn_layers && kv_rows_slices != gdn_n_seqs) ||
            (kv_rows_slices == 1 && !shifted && !detail::displaced_slice(ctx.host_kv_rows_buf.data(), mask_cols)) ||
            env_flag("CV84X6_NO_COMPACT_KV")) return detail::PrefillRows{};
        auto packed = detail::PrefillRows::make(kv_rows_slices, g.M, max_seq, tokens,
                                               ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(), mask_cols);
        if (shifted) kv_buf->order_rows(packed.view, &packed.columns);
        return packed;
    };
    // Slice a multi-sequence prompt in time, even without recurrent
    // layers. Cutting a [streams, time] pack at a flat 256-token boundary
    // drops the KV slice mapping and can change the projection K reduction.
    const auto chunk_streams = detail::prefill_streams(n_gdn_layers ? gdn_n_seqs : 0u, kv_rows_slices);
    const auto chunk_tps_cap = detail::prefill_time_cap(chunk_streams, n_gdn_layers > 0, max_seq);
    if (chunk_streams > 1u && g.M / chunk_streams > chunk_tps_cap) {
        const uint32_t tps = g.M / chunk_streams;
        std::vector<int32_t> chunk_pos;

        for (uint32_t t0 = 0; t0 < tps; t0 += chunk_tps_cap) {
            auto tp_pplan = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const uint32_t cur_tps = std::min(chunk_tps_cap, tps - t0);
            const uint32_t cur_M = chunk_streams * cur_tps;
            std::vector<uint32_t> tok_list;
            tok_list.reserve(cur_M);
            for (uint32_t s = 0; s < chunk_streams; ++s) {
                for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                    tok_list.push_back(s * tps + t0 + ii);
                }
            }
            const auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                return ctx.host_kidxs_buf[tok_list[i]];
            });
            const auto packed = packed_prefill(tok_list);
            const uint32_t need = packed.view.rows ? packed.view.longest : compute_max_active_kv_for_tokens(tok_list) + 1u;
            const uint32_t kv_bucket = choose_kv_bucket(need, max_seq);

            LlmPlanExecConfig pcfg;
            pcfg.M = cur_M;
            pcfg.kv_bucket = kv_bucket;
            pcfg.max_seq = max_seq;
            pcfg.fuse_head = false;
            pcfg.fa_kv_write_runs = runs;
            pcfg.index_streams = packed.view.rows;
            pcfg.fa_n_streams = std::max(1u, pcfg.index_streams);
            pcfg.gdn_n_seqs = gdn_n_seqs;
            pcfg.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
            pcfg.gdn_rec_slot_stride = gdn_rec_slot_bytes;
            pcfg.gdn_is_replay = gdn_is_replay;
            pcfg.gdn_replay_keep = gdn_replay_keep && (t0 + cur_tps >= tps);
            pcfg.gdn_replay_n_pend = gdn_replay_n_pend;
            if (t0 == 0u) {
                for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                    pcfg.gdn_replay_n_rep[s] = gdn_replay_n_rep[s];
                }
            }
            pcfg.gdn_spk_slot_stride = gdn_spk_slot_bytes;
            pcfg.gdn_spv_slot_stride = gdn_spv_slot_bytes;
            pcfg.gdn_spgb_slot_stride = gdn_spgb_slot_bytes;
            bool need_ext = false;
            ctx.tail_prefill_plan = build_llm_plan(
                ctx, *rt, g, pcfg, gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
            ctx.tail_prefill_key = 0;
            CachedLlmPlan* plan = &ctx.tail_prefill_plan;
            if (prof) ctx.prof.pp_plan_us += us_since(tp_pplan);

            auto tp_prope = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
            ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
            upload_gdn_wy_if_needed(plan);
            write_chunk_hidden_gathered(plan, tok_list);

            chunk_pos.resize(mrope_used ? (4u * cur_M) : cur_M);
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                uint32_t m = tok_list[idx];
                if (!mrope_used) {
                    chunk_pos[idx] = ctx.host_pos_buf[m];
                } else {
                    for (uint32_t ax = 0; ax < 4u; ++ax) {
                        chunk_pos[ax * cur_M + idx] = ctx.host_pos_buf[ax * g.M + m];
                    }
                }
            }
            write_chunk_rope_and_mask(plan, chunk_pos.data(), tok_list, cur_M, kv_bucket, &packed);
            if (prof) ctx.prof.pp_rope_us += us_since(tp_prope);

            MultiFullnetRequest req;
            req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
            req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            if (n_gdn_layers) {
                req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                req.inputs.push_back({gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
                if (gdn_is_replay) {
                    req.inputs.push_back({gdn_spk_run_base, make_tagged_addr(kTagGdnSpk, 0), 0});
                    req.inputs.push_back({gdn_spv_run_base, make_tagged_addr(kTagGdnSpv, 0), 0});
                    req.inputs.push_back({gdn_spgb_run_base, make_tagged_addr(kTagGdnSpgb, 0), 0});
                }
            }
            auto tp_pnpu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ctx.stats.multi_fullnet_launches += plan->launch_prefill(*rt, req, *wbuf0);
            if (prof) ctx.prof.pp_npu_us += us_since(tp_pnpu);

            auto tp_ppost = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            collect_chunk_hidden(plan, tok_list, /*contiguous=*/false, 0u, cur_M);
            if (prof) ctx.prof.pp_post_us += us_since(tp_ppost);
        }

        auto st = run_output_head();
        if (st != GGML_STATUS_SUCCESS) return st;
        if (prof) ctx.prof.pp_calls++;
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // Check if k_idxs is one contiguous run (standard fast prefill) or multiple runs (mixed Prefill+Decode)
    const uint32_t chunk_cap = chunk_streams > 1u ? g.M : choose_prefill_chunk(g);
    std::vector<detail::PrefillGroup> mixed;
    if (!n_gdn_layers && has_kv_rows && kv_rows_slices == 1 && !env_flag("CV84X6_NO_COMPACT_KV")) {
        mixed = detail::independent_prefill(g.M, g.n_outputs, ctx.host_kidxs_buf.data(),
                                           ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(),
                                           mask_cols, max_seq);
    }
    for (uint32_t c0 = 0, group = 0; c0 < g.M; ++group) {
        auto tp_pplan = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const uint32_t cur_M = mixed.empty() ? std::min(chunk_cap, g.M - c0) : mixed[group].rows;
        std::vector<uint32_t> tok_list(cur_M);
        for (uint32_t i = 0; i < cur_M; ++i) tok_list[i] = c0 + i;

        // Decompose this chunk's k_idxs into contiguous runs
        const auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
            return ctx.host_kidxs_buf[c0 + i];
        });

        const bool single_contiguous = (runs.size() == 1u);
        auto packed = mixed.empty() ? packed_prefill(tok_list) :
            detail::PrefillRows::make(mixed[group].streams, g.M, max_seq, tok_list,
                                      ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(),
                                      mask_cols, /*shared_map=*/true);
        if (!mixed.empty() && shifted) kv_buf->order_rows(packed.view, &packed.columns);
        const uint32_t need = packed.view.rows ? packed.view.longest : compute_max_active_kv_for_tokens(tok_list) + 1u;
        const bool use_256_prefill_bucket = single_contiguous && !has_kv_rows && gdn_n_seqs == 1u;
        const uint32_t kv_bucket = choose_kv_bucket(need, max_seq, use_256_prefill_bucket);

        const bool causal = use_256_prefill_bucket &&
                            (!gdn_is_replay || (has_kq_mask && cur_M >= 256 && !env_flag("CV84X6_NO_REPLAY_CACHE"))) &&
                            detail::causal_suffix(cur_M, runs.front().cell_offset, kv_bucket,
                                has_kq_mask ? ctx.host_mask_f16.data() + static_cast<size_t>(c0) * mask_cols : nullptr,
                                mask_cols);
        const bool chunk_rep_first = (c0 == 0u);
        const bool chunk_rep_last = (c0 + cur_M >= g.M);
        // Eight single-token streams and a single eight-token stream can
        // have the same M, KV span and physical write run. Their recurrent
        // state programs have different slot counts.
        const uint32_t chunk_seqs = n_gdn_layers && cur_M == g.M ? gdn_n_seqs : 1u;
        auto bind_streams = [&](LlmPlanExecConfig& pcfg) {
            pcfg.gdn_n_seqs = chunk_seqs;
            pcfg.index_streams = packed.view.rows;
            pcfg.fa_n_streams = std::max(1u, pcfg.index_streams);
            if (!single_contiguous) {
                pcfg.fa_kv_write_runs = runs;
            } else if (pcfg.fa_n_streams > 1) {
                // The contiguous base has already been shifted to the
                // first cell. One run spans all the query streams.
                pcfg.fa_kv_write_runs = {{0, cur_M, 0}};
            }
        };
        uint64_t plan_key = g.structural_hash ^
                            (static_cast<uint64_t>(cur_M) << 32) ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(causal) << 58) ^
                            detail::recurrent_plan_key(chunk_seqs, packed.view.rows, gdn_replay_n_pend,
                                                       gdn_replay_keep && chunk_rep_last,
                                                       chunk_rep_first ? gdn_replay_n_rep : nullptr);
        if (!single_contiguous) {
            plan_key ^= 0x52554E53ULL;
            for (const auto& r : runs) {
                // Run order matters when a slot is reclaimed or the
                // circular cache wraps during a mixed chunk.
                plan_key = (plan_key ^ (uint64_t(r.tok_start) << 32) ^ r.tok_len) * 0x94d049bb133111ebULL;
                plan_key = (plan_key ^ r.cell_offset) * 0xbf58476d1ce4e5b9ULL;
            }
        }

        CachedLlmPlan* plan = nullptr;
        if (single_contiguous && cur_M == chunk_cap) {
            auto it = ctx.prefill_plans.find(plan_key);
            if (it != ctx.prefill_plans.end()) {
                plan = &it->second;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                if (ctx.prefill_plans.size() >= BackendContext::kMaxPrefillPlans && !ctx.prefill_lru.empty()) {
                    uint64_t evict = ctx.prefill_lru.front();
                    ctx.prefill_lru.pop_front();
                    ctx.prefill_plans.erase(evict);
                }
                LlmPlanExecConfig pcfg;
                pcfg.share_recurrent_runs = true;
                pcfg.M = cur_M;
                pcfg.kv_bucket = kv_bucket;
                pcfg.max_seq = max_seq;
                pcfg.fuse_head = false;
                pcfg.fa_causal_suffix = causal;
                bind_streams(pcfg);
                pcfg.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
                pcfg.gdn_rec_slot_stride = gdn_rec_slot_bytes;
                pcfg.gdn_is_replay = gdn_is_replay;
                pcfg.gdn_replay_keep = gdn_replay_keep && chunk_rep_last;
                pcfg.gdn_replay_n_pend = gdn_replay_n_pend;
                if (chunk_rep_first) {
                    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                        pcfg.gdn_replay_n_rep[s] = gdn_replay_n_rep[s];
                    }
                }
                pcfg.gdn_spk_slot_stride = gdn_spk_slot_bytes;
                pcfg.gdn_spv_slot_stride = gdn_spv_slot_bytes;
                pcfg.gdn_spgb_slot_stride = gdn_spgb_slot_bytes;
                bool need_ext = false;
                CachedLlmPlan built = build_llm_plan(
                    ctx, *rt, g, pcfg, gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
                auto ins = ctx.prefill_plans.emplace(plan_key, std::move(built));
                ctx.prefill_lru.push_back(plan_key);
                plan = &ins.first->second;
            }
        } else {
            if (ctx.tail_prefill_key == plan_key && ctx.tail_prefill_plan.n_groups > 0) {
                plan = &ctx.tail_prefill_plan;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                LlmPlanExecConfig pcfg;
                pcfg.M = cur_M;
                pcfg.kv_bucket = kv_bucket;
                pcfg.max_seq = max_seq;
                pcfg.fuse_head = false;
                pcfg.fa_causal_suffix = causal;
                bind_streams(pcfg);
                pcfg.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
                pcfg.gdn_rec_slot_stride = gdn_rec_slot_bytes;
                pcfg.gdn_is_replay = gdn_is_replay;
                pcfg.gdn_replay_keep = gdn_replay_keep && chunk_rep_last;
                pcfg.gdn_replay_n_pend = gdn_replay_n_pend;
                if (chunk_rep_first) {
                    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                        pcfg.gdn_replay_n_rep[s] = gdn_replay_n_rep[s];
                    }
                }
                pcfg.gdn_spk_slot_stride = gdn_spk_slot_bytes;
                pcfg.gdn_spv_slot_stride = gdn_spv_slot_bytes;
                pcfg.gdn_spgb_slot_stride = gdn_spgb_slot_bytes;
                bool need_ext = false;
                ctx.tail_prefill_plan = build_llm_plan(
                    ctx, *rt, g, pcfg, gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
                ctx.tail_prefill_key = plan_key;
                plan = &ctx.tail_prefill_plan;
            }
        }
        if (prof) ctx.prof.pp_plan_us += us_since(tp_pplan);

        auto tp_prope = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        upload_gdn_wy_if_needed(plan);
        write_chunk_hidden_contiguous(plan, c0, cur_M);

        std::vector<int32_t> chunk_pos;
        const int32_t* chunk_pos_ptr = nullptr;
        if (!mrope_used) {
            chunk_pos_ptr = ctx.host_pos_buf.data() + c0;
        } else {
            chunk_pos.resize(4u * cur_M);
            for (uint32_t axis = 0; axis < 4u; ++axis) {
                std::memcpy(chunk_pos.data() + axis * cur_M,
                            ctx.host_pos_buf.data() + axis * g.M + c0,
                            cur_M * sizeof(int32_t));
            }
            chunk_pos_ptr = chunk_pos.data();
        }
        write_chunk_rope_and_mask(plan, chunk_pos_ptr, tok_list, cur_M, kv_bucket, &packed);
        if (prof) ctx.prof.pp_rope_us += us_since(tp_prope);

        const uint64_t kv_write_shift =
            single_contiguous ? (runs[0].cell_offset * first_fa->head_dim * 2ULL) : 0ULL;
        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
        req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
        req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        if (n_gdn_layers > 0) {
            req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            req.inputs.push_back({gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
            if (gdn_is_replay) {
                req.inputs.push_back({gdn_spk_run_base, make_tagged_addr(kTagGdnSpk, 0), 0});
                req.inputs.push_back({gdn_spv_run_base, make_tagged_addr(kTagGdnSpv, 0), 0});
                req.inputs.push_back({gdn_spgb_run_base, make_tagged_addr(kTagGdnSpgb, 0), 0});
            }
        }
        auto tp_pnpu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ctx.stats.multi_fullnet_launches += plan->launch_prefill(*rt, req, *wbuf0);
        if (prof) ctx.prof.pp_npu_us += us_since(tp_pnpu);

        auto tp_ppost = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        collect_chunk_hidden(plan, tok_list, /*contiguous=*/true, c0, cur_M);
        if (prof) ctx.prof.pp_post_us += us_since(tp_ppost);
        c0 += cur_M;
    }

    auto st = run_output_head();
    if (st != GGML_STATUS_SUCCESS) return st;
    (void)half_R;
    if (prof) ctx.prof.pp_calls++;
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

ggml_status execute_matched_vit_graph(BackendContext& ctx,
                                           const MatchedVitGraph& g) {
    const bool prof = ctx.profile;
    auto tp_vplan = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    auto layer_first_w = [](const MatchedVitLayer& l) -> const ggml_tensor* {
        return l.separate_qkv ? l.q_w : l.qkv_w;
    };
    const ggml_tensor* ref_w = layer_first_w(g.layers[0]);
    if (!ref_w) return GGML_STATUS_FAILED;
    BufferContext* wbuf = find_buffer(ref_w->buffer);
    if (!wbuf) return GGML_STATUS_FAILED;
    for (const auto& l : g.layers) {
        const ggml_tensor* fw = layer_first_w(l);
        if (!fw || fw->buffer != ref_w->buffer) return GGML_STATUS_FAILED;
    }

    const uint32_t S = g.n_patches;
    const uint32_t H = g.hidden_size;
    const uint32_t D = g.layers[0].head_dim;
    const uint32_t n_heads = g.layers[0].n_heads;
    const uint32_t ffn = g.layers[0].ffn_size;
    const uint32_t out_tokens = g.has_merger ? (S / g.merge_factor) : S;
    const uint32_t out_dim = g.has_merger ? g.projection_dim : H;
    const uint32_t patch_k = g.has_patch_embed ? (3u * g.patch_size * g.patch_size) : 0u;

    if (g.has_patch_embed && g.patch_bias != nullptr) {
        if (g.patch_bias->buffer != ref_w->buffer ||
            g.patch_bias->type != GGML_TYPE_F32) {
            return GGML_STATUS_FAILED;
        }
    }

    // Pre-pack fused BF16 patch conv weights [H, 3*P*P] on ION (Tag 16) once per model
    // NOTE: fetch_tensor_as_f32_flat() calls read_tensor_to_host() which locks wbuf->mu;
    // NEVER hold wbuf->mu across fetch_tensor_as_f32_flat() to avoid self-deadlock.
    uint64_t patch_w_dev_addr = 0;
    if (g.has_patch_embed) {
        const uint64_t pw_key = reinterpret_cast<uintptr_t>(g.patch_embd_0->data) ^
                                (g.patch_embd_1 ? (reinterpret_cast<uintptr_t>(g.patch_embd_1->data) * 0x9e3779b97f4a7c15ULL) : 0ULL);
        bool found = false;
        {
            std::lock_guard<std::mutex> lk(wbuf->mu);
            auto it = wbuf->vit_patch_weights.find(pw_key);
            if (it != wbuf->vit_patch_weights.end()) {
                patch_w_dev_addr = it->second.device_addr();
                found = true;
            }
        }
        if (!found) {
            const size_t n_elems = static_cast<size_t>(H) * patch_k;
            auto w0_f32 = fetch_tensor_as_f32_flat(g.patch_embd_0);
            std::vector<float> w_sum = std::move(w0_f32);
            if (g.patch_embd_1 != nullptr) {
                auto w1_f32 = fetch_tensor_as_f32_flat(g.patch_embd_1);
                for (size_t i = 0; i < n_elems && i < w1_f32.size(); ++i) {
                    w_sum[i] += w1_f32[i];
                }
            }
            std::vector<uint16_t> w_bf16(n_elems);
            f32_to_bf16_vec(w_sum.data(), w_bf16.data(), n_elems);
            IonBuffer pib = rt->alloc_ion(n_elems * sizeof(uint16_t));
            pib.upload(w_bf16.data(), n_elems * sizeof(uint16_t), 0);
            std::lock_guard<std::mutex> lk(wbuf->mu);
            auto [it, inserted] = wbuf->vit_patch_weights.try_emplace(pw_key, std::move(pib));
            patch_w_dev_addr = it->second.device_addr();
        }
    }

    // Only the command plan depends on S. Reuse the converted F16 weights
    // (tag 17) across all resolutions of this model, including fresh views.
    std::vector<HalfProjection> vit_parts;
    std::unordered_map<uint64_t, size_t> vit_indices;
    auto add_projection = [&](const ggml_tensor* t) {
        if (!t || t->buffer != ref_w->buffer ||
            !ggml_is_matrix(t) || !ggml_is_contiguous(t) || ggml_is_empty(t)) return false;
        if (t->type != GGML_TYPE_F16) return t->type == GGML_TYPE_BF16;
        const uint64_t src = wbuf->offset_of(t);
        if (t->ne[0] > UINT32_MAX || t->ne[1] > UINT32_MAX) return false;
        const uint64_t dest = vit_parts.empty() ? 0 : align_up_sz(vit_parts.back().end(false), 256u);
        const auto [it, inserted] = vit_indices.emplace(src, vit_parts.size());
        if (inserted)
            vit_parts.push_back({src, dest, uint32_t(t->ne[1]), uint32_t(t->ne[0])});
        else {
            const auto& prior = vit_parts[it->second];
            if (prior.width != t->ne[0] || prior.rows != t->ne[1]) return false;
        }
        return true;
    };
    for (const auto& l : g.layers) {
        if (l.separate_qkv) {
            if (!add_projection(l.q_w) || !add_projection(l.k_w) || !add_projection(l.v_w))
                return GGML_STATUS_FAILED;
        } else {
            if (!add_projection(l.qkv_w)) return GGML_STATUS_FAILED;
        }
        if (l.is_glu_ffn && !add_projection(l.ffn_gate_w)) return GGML_STATUS_FAILED;
        if (!add_projection(l.o_w) || !add_projection(l.fc1_w) || !add_projection(l.fc2_w))
            return GGML_STATUS_FAILED;
    }
    if (g.has_merger && (!add_projection(g.mm0_w) || !add_projection(g.mm1_w)))
        return GGML_STATUS_FAILED;
    std::shared_ptr<IonBuffer> vit_pack;
    if (!vit_parts.empty())
        vit_pack = wbuf->pack_half(*rt, vit_parts, false, ctx.opt_mmap_ion);
    auto vit_w_tag = [](const ggml_tensor* t) -> uint8_t {
        return t->type == GGML_TYPE_F16 ? 17u : kTagLayerWeights;
    };
    auto vit_w_off = [&](const ggml_tensor* t) -> uint64_t {
        const uint64_t src = wbuf->offset_of(t);
        return t->type == GGML_TYPE_F16 ? vit_parts[vit_indices.at(src)].dest : src;
    };

    const uint64_t vit_key = g.structural_hash ^ (static_cast<uint64_t>(S) * 0x9e3779b97f4a7c15ULL);
    CachedVitPlan* vplan = nullptr;
    auto vit_it = ctx.vit_plans.find(vit_key);
    if (vit_it == ctx.vit_plans.end()) {
        ctx.stats.plan_cache_misses++;
        if (ctx.vit_plans.size() >= BackendContext::kMaxVitPlans && !ctx.vit_lru.empty()) {
            uint64_t ev = ctx.vit_lru.front();
            ctx.vit_lru.pop_front();
            ctx.vit_plans.erase(ev);
        }
        uint32_t s_pad = 0, b_kv = 0;
        plan_vision_attention_scratch(S, D, s_pad, b_kv);

        uint64_t cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = cur;
            cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
            return off;
        };
        bool any_clamp_or_post = false;
        bool any_glu_ffn = false;
        for (const auto& l : g.layers) {
            if (l.is_glu_ffn) any_glu_ffn = true;
            if (l.attn_post_norm_w || l.ffn_post_norm_w ||
                l.q_clamp.any() || l.k_clamp.any() || l.v_clamp.any() ||
                l.o_clamp.any() || l.gate_clamp.any() || l.up_clamp.any() || l.down_clamp.any()) {
                any_clamp_or_post = true;
            }
        }
        const uint64_t off_patch_in = g.has_patch_embed ? alloc_bf16(static_cast<uint64_t>(S) * patch_k) : 0ULL;
        const uint64_t off_pos_res = (g.has_patch_embed && g.pos_embd) ? alloc_bf16(static_cast<uint64_t>(S) * H) : 0ULL;
        const uint64_t off_hidden = alloc_bf16(static_cast<uint64_t>(S) * H);
        const uint64_t off_norm = alloc_bf16(static_cast<uint64_t>(S) * H);
        const uint64_t off_clamp_tmp = any_clamp_or_post ? alloc_bf16(static_cast<uint64_t>(S) * H) : 0ULL;
        const uint64_t off_qkv = alloc_bf16(static_cast<uint64_t>(S) * 3u * H);
        const uint64_t off_k_rot = alloc_bf16(static_cast<uint64_t>(n_heads) * s_pad * D);
        const uint64_t off_v_pad = alloc_bf16(static_cast<uint64_t>(n_heads) * s_pad * D);
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(S) * H);
        const uint64_t off_ffn_h = alloc_bf16(static_cast<uint64_t>(S) * ffn);
        const uint64_t off_ffn_up = any_glu_ffn ? alloc_bf16(static_cast<uint64_t>(S) * ffn) : 0ULL;
        const uint64_t off_merge_h = g.has_merger
                                         ? alloc_bf16(static_cast<uint64_t>(out_tokens) * static_cast<uint32_t>(g.mm0_w->ne[1]))
                                         : 0ULL;
        const uint64_t act_total = cur;

        uint64_t dcur = 0;
        auto alloc_f32 = [&](uint64_t elems) {
            uint64_t off = dcur;
            dcur += align_up_sz(static_cast<size_t>(elems * 4ULL), 256u);
            return off;
        };
        const uint64_t off_cos = alloc_f32(static_cast<uint64_t>(S) * (D / 2u));
        const uint64_t off_sin = alloc_f32(static_cast<uint64_t>(S) * (D / 2u));
        const uint64_t off_tmask = alloc_f32(b_kv);
        const uint64_t dyn_total = align_up_sz(static_cast<size_t>(dcur), 4096u);

        // Emit optional Patch-Embed + all ViT blocks (1-template + PatchTable!) + optional post_ln & merger
        std::vector<MultiCoreCmdBuffer> cmds;
        cmds.reserve(g.layers.size() + (g.has_patch_embed ? 2u : 1u));

        if (g.has_patch_embed) {
            MultiCoreCmdBuffer prolog(rt->topology());
            prolog.emit_all_cores_barrier(0x18);
            Bf16MatMulConfig pm;
            pm.M = S;
            pm.K = patch_k;
            pm.N = H;
            pm.tag_input = kTagActNeuron;
            pm.offset_input = off_patch_in;
            pm.tag_output = kTagActNeuron;
            pm.offset_output = off_hidden;
            pm.tag_weight = 16u;
            pm.offset_weight = 0;
            pm.has_bias = (g.patch_bias != nullptr);
            pm.tag_bias = kTagLayerWeights;
            pm.offset_bias = g.patch_bias ? wbuf->offset_of(g.patch_bias) : 0ULL;
            pm.fuse_residual = (g.pos_embd != nullptr);
            pm.tag_residual = kTagActNeuron;
            pm.offset_residual = off_pos_res;
            pm.emit_barriers = false;
            emit_bf16_matmul_4core(prolog, pm);
            prolog.emit_all_cores_barrier(0x19);
            prolog.finalize();
            cmds.push_back(std::move(prolog));
        }

        constexpr uint32_t kVitSlotLn1W = 1u;
        constexpr uint32_t kVitSlotLn1B = 2u;
        constexpr uint32_t kVitSlotQkvW = 3u;
        constexpr uint32_t kVitSlotQkvB = 4u;
        constexpr uint32_t kVitSlotOW   = 5u;
        constexpr uint32_t kVitSlotOB   = 6u;
        constexpr uint32_t kVitSlotLn2W = 7u;
        constexpr uint32_t kVitSlotLn2B = 8u;
        constexpr uint32_t kVitSlotFc1W = 9u;
        constexpr uint32_t kVitSlotFc1B = 10u;
        constexpr uint32_t kVitSlotFc2W = 11u;
        constexpr uint32_t kVitSlotFc2B = 12u;
        constexpr uint32_t kVitSlotQW   = 13u;
        constexpr uint32_t kVitSlotQB   = 14u;
        constexpr uint32_t kVitSlotKW   = 15u;
        constexpr uint32_t kVitSlotKB   = 16u;
        constexpr uint32_t kVitSlotVW   = 17u;
        constexpr uint32_t kVitSlotVB   = 18u;

        struct VitTemplateKey {
            uint32_t ffn_size = 0;
            float ln1_eps = 1e-6f;
            float ln2_eps = 1e-6f;
            float attn_scale = 0.0f;
            bool has_rope = true;
            bool separate_qkv = false;
            bool has_ln1_b = false;
            bool has_qkv_b = false;
            bool has_q_b = false;
            bool has_k_b = false;
            bool has_v_b = false;
            bool has_o_b = false;
            bool has_ln2_b = false;
            bool has_fc1_b = false;
            bool has_fc2_b = false;
            bool fc1_gelu_erf = false;
            uint8_t qkv_tag = 0;
            uint8_t q_tag = 0;
            uint8_t k_tag = 0;
            uint8_t v_tag = 0;
            uint8_t o_tag = 0;
            uint8_t fc1_tag = 0;
            uint8_t fc2_tag = 0;
            bool operator==(const VitTemplateKey& o) const {
                return ffn_size == o.ffn_size && ln1_eps == o.ln1_eps && ln2_eps == o.ln2_eps &&
                       attn_scale == o.attn_scale && has_rope == o.has_rope &&
                       separate_qkv == o.separate_qkv && has_ln1_b == o.has_ln1_b &&
                       has_qkv_b == o.has_qkv_b && has_q_b == o.has_q_b &&
                       has_k_b == o.has_k_b && has_v_b == o.has_v_b &&
                       has_o_b == o.has_o_b && has_ln2_b == o.has_ln2_b &&
                       has_fc1_b == o.has_fc1_b && has_fc2_b == o.has_fc2_b &&
                       fc1_gelu_erf == o.fc1_gelu_erf && qkv_tag == o.qkv_tag &&
                       q_tag == o.q_tag && k_tag == o.k_tag && v_tag == o.v_tag &&
                       o_tag == o.o_tag && fc1_tag == o.fc1_tag && fc2_tag == o.fc2_tag;
            }
        };
        std::vector<std::pair<VitTemplateKey, MultiCoreCmdBuffer>> vit_templates;

        auto build_vit_block_cmd = [&](const MatchedVitLayer& l, bool as_template, bool emit_start_barrier) -> MultiCoreCmdBuffer {
            MultiCoreCmdBuffer cmd(rt->topology());
            uint16_t msg = 0x18;
            auto next_msg = [&]() -> uint16_t {
                uint16_t m = msg;
                msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
                return m;
            };
            if (emit_start_barrier) {
                cmd.emit_all_cores_barrier(next_msg());
            }

            // 1. Pre-Attention Norm (LayerNorm or RMSNorm): hidden -> norm
            if (l.is_rmsnorm) {
                RmsNormConfig rn;
                rn.M = S;
                rn.hidden = H;
                rn.eps = l.ln1_eps;
                rn.tag_input = kTagActNeuron;
                rn.offset_input = off_hidden;
                rn.tag_weight = kTagLayerWeights;
                rn.offset_weight = as_template ? 0ULL : wbuf->offset_of(l.ln1_w);
                rn.tag_output = kTagActNeuron;
                rn.offset_output = off_norm;
                rn.weight_role = as_template ? PatchRole::Weight : PatchRole::None;
                rn.patch_slot_id = kVitSlotLn1W;
                rn.emit_end_barrier = true;
                rn.barrier_msg_id = next_msg();
                emit_rmsnorm_4core(cmd, rn);
            } else {
                LayerNormConfig ln;
                ln.M = S;
                ln.hidden = H;
                ln.eps = l.ln1_eps;
                ln.has_bias = (l.ln1_b != nullptr);
                ln.tag_input = kTagActNeuron;
                ln.offset_input = off_hidden;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = as_template ? 0ULL : wbuf->offset_of(l.ln1_w);
                ln.tag_bias = kTagLayerWeights;
                ln.offset_bias = (as_template || !l.ln1_b) ? 0ULL : wbuf->offset_of(l.ln1_b);
                ln.tag_output = kTagActNeuron;
                ln.offset_output = off_norm;
                ln.weight_role = as_template ? PatchRole::Weight : PatchRole::None;
                ln.bias_role = as_template ? PatchRole::Bias : PatchRole::None;
                ln.patch_slot_id = kVitSlotLn1W;
                ln.bias_slot_id = kVitSlotLn1B;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = next_msg();
                emit_layernorm_4core(cmd, ln);
            }

            auto emit_in_clamp = [&](uint64_t src_off, uint64_t dst_off, uint32_t dim, const MatchedVitClamp& cl) -> uint64_t {
                if (!cl.has_in) return src_off;
                ClampConfig cc;
                cc.M = S;
                cc.N = dim;
                cc.min_val = cl.in_min;
                cc.max_val = cl.in_max;
                cc.tag_input = kTagActNeuron;
                cc.offset_input = src_off;
                cc.tag_output = kTagActNeuron;
                cc.offset_output = dst_off;
                cc.emit_end_barrier = true;
                cc.barrier_msg_id = next_msg();
                emit_clamp_4core(cmd, cc);
                return dst_off;
            };

            // 2. QKV BF16 MatMul + optional Clamp/Bias: norm -> qkv (fused [S, 3H] or planar [3, S, H])
            if (l.separate_qkv) {
                const uint64_t plane_bytes = static_cast<uint64_t>(S) * H * 2ULL;
                const ggml_tensor* ws[3] = {l.q_w, l.k_w, l.v_w};
                const ggml_tensor* bs[3] = {l.q_b, l.k_b, l.v_b};
                const MatchedVitClamp cs[3] = {l.q_clamp, l.k_clamp, l.v_clamp};
                const uint32_t wslots[3] = {kVitSlotQW, kVitSlotKW, kVitSlotVW};
                const uint32_t bslots[3] = {kVitSlotQB, kVitSlotKB, kVitSlotVB};
                for (int p = 0; p < 3; ++p) {
                    uint64_t in_off = emit_in_clamp(off_norm, off_clamp_tmp, H, cs[p]);
                    Bf16MatMulConfig mm;
                    mm.M = S;
                    mm.K = H;
                    mm.N = H;
                    mm.tag_input = kTagActNeuron;
                    mm.offset_input = in_off;
                    mm.tag_output = kTagActNeuron;
                    mm.offset_output = off_qkv + static_cast<uint64_t>(p) * plane_bytes;
                    mm.tag_weight = vit_w_tag(ws[p]);
                    mm.offset_weight = as_template ? 0ULL : vit_w_off(ws[p]);
                    mm.has_bias = (bs[p] != nullptr);
                    mm.tag_bias = kTagLayerWeights;
                    mm.offset_bias = (as_template || !bs[p]) ? 0ULL : wbuf->offset_of(bs[p]);
                    mm.has_out_clamp = cs[p].has_out;
                    mm.out_clamp_min = cs[p].out_min;
                    mm.out_clamp_max = cs[p].out_max;
                    mm.patch_slot_id = wslots[p];
                    mm.bias_slot_id = bslots[p];
                    mm.emit_barriers = false;
                    emit_bf16_matmul_4core(cmd, mm);
                    if (cs[p].has_in && p < 2) {
                        cmd.emit_all_cores_barrier(next_msg());
                    }
                }
                cmd.emit_all_cores_barrier(next_msg());
            } else {
                uint64_t in_off = emit_in_clamp(off_norm, off_clamp_tmp, H, l.q_clamp);
                Bf16MatMulConfig mm;
                mm.M = S;
                mm.K = H;
                mm.N = 3u * H;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = in_off;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = off_qkv;
                mm.tag_weight = vit_w_tag(l.qkv_w);
                mm.offset_weight = as_template ? 0ULL : vit_w_off(l.qkv_w);
                mm.has_bias = (l.qkv_b != nullptr);
                mm.tag_bias = kTagLayerWeights;
                mm.offset_bias = (as_template || !l.qkv_b) ? 0ULL : wbuf->offset_of(l.qkv_b);
                mm.has_out_clamp = l.q_clamp.has_out;
                mm.out_clamp_min = l.q_clamp.out_min;
                mm.out_clamp_max = l.q_clamp.out_max;
                mm.patch_slot_id = kVitSlotQkvW;
                mm.bias_slot_id = kVitSlotQkvB;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
            }

            // 3. Optional Q/K/V-Norm + 2D Vision RoPE + Bidirectional FlashAttention: qkv -> attn_out
            {
                VisionAttentionConfig va;
                va.S = S;
                va.S_kv = S;
                va.n_heads = n_heads;
                va.head_dim = D;
                va.apply_rope = l.has_rope;
                va.rope_split_2d = l.rope_split_2d;
                va.qkv_planar = l.separate_qkv;
                va.attn_scale = l.attn_scale;
                va.has_qk_norm = (l.q_norm_w != nullptr && l.k_norm_w != nullptr);
                va.has_v_norm = l.has_v_norm;
                va.rms_eps = l.q_norm_w ? l.q_norm_eps : l.v_norm_eps;
                va.tag_qk_norm_w = kTagLayerWeights;
                va.offset_q_norm_w = (as_template || !l.q_norm_w) ? 0ULL : wbuf->offset_of(l.q_norm_w);
                va.offset_k_norm_w = (as_template || !l.k_norm_w) ? 0ULL : wbuf->offset_of(l.k_norm_w);
                va.tag_act = kTagActNeuron;
                va.offset_qkv = off_qkv;
                va.offset_k_rot = off_k_rot;
                va.offset_v_pad = off_v_pad;
                va.offset_out = off_attn_out;
                va.tag_rope_mask = kTagRopeMask;
                va.offset_rope_cos = off_cos;
                va.offset_rope_sin = off_sin;
                va.offset_tail_mask = off_tmask;
                va.emit_end_barrier = true;
                va.barrier_msg_id = next_msg();
                emit_vision_attention_4core(cmd, va);
            }

            // 4. O-proj BF16 MatMul + optional Clamp/PostNorm + Residual Add -> hidden
            {
                uint64_t o_in_off = emit_in_clamp(off_attn_out, off_clamp_tmp, H, l.o_clamp);
                const bool post_attn = (l.attn_post_norm_w != nullptr);
                Bf16MatMulConfig mm;
                mm.M = S;
                mm.K = H;
                mm.N = H;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = o_in_off;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = post_attn ? off_norm : off_hidden;
                mm.tag_weight = vit_w_tag(l.o_w);
                mm.offset_weight = as_template ? 0ULL : vit_w_off(l.o_w);
                mm.has_bias = (l.o_b != nullptr);
                mm.tag_bias = kTagLayerWeights;
                mm.offset_bias = (as_template || !l.o_b) ? 0ULL : wbuf->offset_of(l.o_b);
                mm.has_out_clamp = l.o_clamp.has_out;
                mm.out_clamp_min = l.o_clamp.out_min;
                mm.out_clamp_max = l.o_clamp.out_max;
                mm.fuse_residual = !post_attn;
                mm.tag_residual = kTagActNeuron;
                mm.offset_residual = off_hidden;
                mm.patch_slot_id = kVitSlotOW;
                mm.bias_slot_id = kVitSlotOB;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
                if (post_attn) {
                    RmsNormConfig pn;
                    pn.M = S;
                    pn.hidden = H;
                    pn.eps = l.attn_post_norm_eps;
                    pn.tag_input = kTagActNeuron;
                    pn.offset_input = off_norm;
                    pn.tag_weight = kTagLayerWeights;
                    pn.offset_weight = wbuf->offset_of(l.attn_post_norm_w);
                    pn.tag_output = kTagActNeuron;
                    pn.offset_output = off_clamp_tmp;
                    pn.weight_role = PatchRole::None;
                    pn.emit_end_barrier = true;
                    pn.barrier_msg_id = next_msg();
                    emit_rmsnorm_4core(cmd, pn);

                    ResidualAddConfig ra;
                    ra.M = S;
                    ra.hidden = H;
                    ra.tag_a = kTagActNeuron;
                    ra.offset_a = off_hidden;
                    ra.tag_b = kTagActNeuron;
                    ra.offset_b = off_clamp_tmp;
                    ra.tag_output = kTagActNeuron;
                    ra.offset_output = off_hidden;
                    ra.emit_end_barrier = true;
                    ra.barrier_msg_id = next_msg();
                    emit_residual_add_4core(cmd, ra);
                }
            }

            // 5. Pre-FFN Norm (LayerNorm or RMSNorm): hidden -> norm
            if (l.is_rmsnorm) {
                RmsNormConfig rn;
                rn.M = S;
                rn.hidden = H;
                rn.eps = l.ln2_eps;
                rn.tag_input = kTagActNeuron;
                rn.offset_input = off_hidden;
                rn.tag_weight = kTagLayerWeights;
                rn.offset_weight = as_template ? 0ULL : wbuf->offset_of(l.ln2_w);
                rn.tag_output = kTagActNeuron;
                rn.offset_output = off_norm;
                rn.weight_role = as_template ? PatchRole::Weight : PatchRole::None;
                rn.patch_slot_id = kVitSlotLn2W;
                rn.emit_end_barrier = true;
                rn.barrier_msg_id = next_msg();
                emit_rmsnorm_4core(cmd, rn);
            } else {
                LayerNormConfig ln;
                ln.M = S;
                ln.hidden = H;
                ln.eps = l.ln2_eps;
                ln.has_bias = (l.ln2_b != nullptr);
                ln.tag_input = kTagActNeuron;
                ln.offset_input = off_hidden;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = as_template ? 0ULL : wbuf->offset_of(l.ln2_w);
                ln.tag_bias = kTagLayerWeights;
                ln.offset_bias = (as_template || !l.ln2_b) ? 0ULL : wbuf->offset_of(l.ln2_b);
                ln.tag_output = kTagActNeuron;
                ln.offset_output = off_norm;
                ln.weight_role = as_template ? PatchRole::Weight : PatchRole::None;
                ln.bias_role = as_template ? PatchRole::Bias : PatchRole::None;
                ln.patch_slot_id = kVitSlotLn2W;
                ln.bias_slot_id = kVitSlotLn2B;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = next_msg();
                emit_layernorm_4core(cmd, ln);
            }

            // 6. FFN Expansion (2-layer MLP or Gated GLU): norm -> ffn_h
            if (l.is_glu_ffn) {
                uint64_t g_in = emit_in_clamp(off_norm, off_clamp_tmp, H, l.gate_clamp);
                Bf16MatMulConfig mg;
                mg.M = S;
                mg.K = H;
                mg.N = l.ffn_size;
                mg.tag_input = kTagActNeuron;
                mg.offset_input = g_in;
                mg.tag_output = kTagActNeuron;
                mg.offset_output = off_ffn_h;
                mg.tag_weight = vit_w_tag(l.ffn_gate_w);
                mg.offset_weight = vit_w_off(l.ffn_gate_w);
                mg.has_bias = (l.ffn_gate_b != nullptr);
                mg.tag_bias = kTagLayerWeights;
                mg.offset_bias = l.ffn_gate_b ? wbuf->offset_of(l.ffn_gate_b) : 0ULL;
                mg.has_out_clamp = l.gate_clamp.has_out;
                mg.out_clamp_min = l.gate_clamp.out_min;
                mg.out_clamp_max = l.gate_clamp.out_max;
                mg.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mg);
                if (l.up_clamp.has_in) cmd.emit_all_cores_barrier(next_msg());

                uint64_t u_in = emit_in_clamp(off_norm, off_clamp_tmp, H, l.up_clamp);
                Bf16MatMulConfig mu;
                mu.M = S;
                mu.K = H;
                mu.N = l.ffn_size;
                mu.tag_input = kTagActNeuron;
                mu.offset_input = u_in;
                mu.tag_output = kTagActNeuron;
                mu.offset_output = off_ffn_up;
                mu.tag_weight = vit_w_tag(l.fc1_w);
                mu.offset_weight = vit_w_off(l.fc1_w);
                mu.has_bias = (l.fc1_b != nullptr);
                mu.tag_bias = kTagLayerWeights;
                mu.offset_bias = l.fc1_b ? wbuf->offset_of(l.fc1_b) : 0ULL;
                mu.has_out_clamp = l.up_clamp.has_out;
                mu.out_clamp_min = l.up_clamp.out_min;
                mu.out_clamp_max = l.up_clamp.out_max;
                mu.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mu);
                cmd.emit_all_cores_barrier(next_msg());

                SwiGluConfig sg;
                sg.M = S;
                sg.ffn_size = l.ffn_size;
                sg.act = l.ffn_glu_act;
                sg.tag_gate = kTagActNeuron;
                sg.offset_gate = off_ffn_h;
                sg.tag_up = kTagActNeuron;
                sg.offset_up = off_ffn_up;
                sg.tag_output = kTagActNeuron;
                sg.offset_output = off_ffn_h;
                sg.emit_end_barrier = true;
                sg.barrier_msg_id = next_msg();
                emit_swiglu_4core(cmd, sg);
            } else {
                uint64_t u_in = emit_in_clamp(off_norm, off_clamp_tmp, H, l.up_clamp);
                Bf16MatMulConfig mm;
                mm.M = S;
                mm.K = H;
                mm.N = l.ffn_size;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = u_in;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = off_ffn_h;
                mm.tag_weight = vit_w_tag(l.fc1_w);
                mm.offset_weight = as_template ? 0ULL : vit_w_off(l.fc1_w);
                mm.has_bias = (l.fc1_b != nullptr);
                mm.tag_bias = kTagLayerWeights;
                mm.offset_bias = (as_template || !l.fc1_b) ? 0ULL : wbuf->offset_of(l.fc1_b);
                mm.post_act = l.fc1_gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh;
                mm.has_out_clamp = l.up_clamp.has_out;
                mm.out_clamp_min = l.up_clamp.out_min;
                mm.out_clamp_max = l.up_clamp.out_max;
                mm.patch_slot_id = kVitSlotFc1W;
                mm.bias_slot_id = kVitSlotFc1B;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
            }

            // 7. FC2/Down BF16 MatMul + optional Clamp/PostNorm + Residual Add -> hidden
            {
                uint64_t d_in = l.down_clamp.has_in
                                    ? emit_in_clamp(off_ffn_h, l.is_glu_ffn ? off_ffn_up : off_ffn_h, l.ffn_size, l.down_clamp)
                                    : off_ffn_h;
                const bool post_ffn = (l.ffn_post_norm_w != nullptr);
                Bf16MatMulConfig mm;
                mm.M = S;
                mm.K = l.ffn_size;
                mm.N = H;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = d_in;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = post_ffn ? off_norm : off_hidden;
                mm.tag_weight = vit_w_tag(l.fc2_w);
                mm.offset_weight = as_template ? 0ULL : vit_w_off(l.fc2_w);
                mm.has_bias = (l.fc2_b != nullptr);
                mm.tag_bias = kTagLayerWeights;
                mm.offset_bias = (as_template || !l.fc2_b) ? 0ULL : wbuf->offset_of(l.fc2_b);
                mm.has_out_clamp = l.down_clamp.has_out;
                mm.out_clamp_min = l.down_clamp.out_min;
                mm.out_clamp_max = l.down_clamp.out_max;
                mm.fuse_residual = !post_ffn;
                mm.tag_residual = kTagActNeuron;
                mm.offset_residual = off_hidden;
                mm.patch_slot_id = kVitSlotFc2W;
                mm.bias_slot_id = kVitSlotFc2B;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
                if (post_ffn) {
                    RmsNormConfig pn;
                    pn.M = S;
                    pn.hidden = H;
                    pn.eps = l.ffn_post_norm_eps;
                    pn.tag_input = kTagActNeuron;
                    pn.offset_input = off_norm;
                    pn.tag_weight = kTagLayerWeights;
                    pn.offset_weight = wbuf->offset_of(l.ffn_post_norm_w);
                    pn.tag_output = kTagActNeuron;
                    pn.offset_output = off_clamp_tmp;
                    pn.weight_role = PatchRole::None;
                    pn.emit_end_barrier = true;
                    pn.barrier_msg_id = next_msg();
                    emit_rmsnorm_4core(cmd, pn);

                    ResidualAddConfig ra;
                    ra.M = S;
                    ra.hidden = H;
                    ra.tag_a = kTagActNeuron;
                    ra.offset_a = off_hidden;
                    ra.tag_b = kTagActNeuron;
                    ra.offset_b = off_clamp_tmp;
                    ra.tag_output = kTagActNeuron;
                    ra.offset_output = off_hidden;
                    ra.emit_end_barrier = true;
                    ra.barrier_msg_id = next_msg();
                    emit_residual_add_4core(cmd, ra);
                }
            }

            cmd.finalize();
            return cmd;
        };

        for (size_t i = 0; i < g.layers.size(); ++i) {
            const auto& l = g.layers[i];
            const bool need_start = (!g.has_patch_embed && i == 0u);
            const bool custom_block = l.is_rmsnorm || l.is_glu_ffn || l.q_norm_w != nullptr ||
                                      l.has_v_norm || l.rope_split_2d ||
                                      l.attn_post_norm_w != nullptr || l.ffn_post_norm_w != nullptr ||
                                      l.q_clamp.any() || l.k_clamp.any() || l.v_clamp.any() ||
                                      l.o_clamp.any() || l.gate_clamp.any() || l.up_clamp.any() ||
                                      l.down_clamp.any();
            if (!ctx.opt_vit_template || custom_block) {
                cmds.push_back(build_vit_block_cmd(l, /*as_template=*/false, need_start));
                continue;
            }
            VitTemplateKey tk;
            tk.ffn_size = l.ffn_size;
            tk.ln1_eps = l.ln1_eps;
            tk.ln2_eps = l.ln2_eps;
            tk.attn_scale = l.attn_scale;
            tk.has_rope = l.has_rope;
            tk.separate_qkv = l.separate_qkv;
            tk.has_ln1_b = (l.ln1_b != nullptr);
            tk.has_qkv_b = (l.qkv_b != nullptr);
            tk.has_q_b = (l.q_b != nullptr);
            tk.has_k_b = (l.k_b != nullptr);
            tk.has_v_b = (l.v_b != nullptr);
            tk.has_o_b = (l.o_b != nullptr);
            tk.has_ln2_b = (l.ln2_b != nullptr);
            tk.has_fc1_b = (l.fc1_b != nullptr);
            tk.has_fc2_b = (l.fc2_b != nullptr);
            tk.fc1_gelu_erf = l.fc1_gelu_erf;
            tk.qkv_tag = l.qkv_w ? vit_w_tag(l.qkv_w) : 0u;
            tk.q_tag = l.q_w ? vit_w_tag(l.q_w) : 0u;
            tk.k_tag = l.k_w ? vit_w_tag(l.k_w) : 0u;
            tk.v_tag = l.v_w ? vit_w_tag(l.v_w) : 0u;
            tk.o_tag = vit_w_tag(l.o_w);
            tk.fc1_tag = vit_w_tag(l.fc1_w);
            tk.fc2_tag = vit_w_tag(l.fc2_w);

            if (need_start) {
                cmds.push_back(build_vit_block_cmd(l, /*as_template=*/false, /*emit_start_barrier=*/true));
                continue;
            }
            const MultiCoreCmdBuffer* tmpl = nullptr;
            for (const auto& kv : vit_templates) {
                if (kv.first == tk) {
                    tmpl = &kv.second;
                    break;
                }
            }
            if (!tmpl) {
                vit_templates.emplace_back(tk, build_vit_block_cmd(l, /*as_template=*/true, /*emit_start_barrier=*/false));
                tmpl = &vit_templates.back().second;
            }
            MultiCoreCmdBuffer cmd = *tmpl;
            cmd.patch_addresses(PatchRole::Weight, kTagLayerWeights, wbuf->offset_of(l.ln1_w), kVitSlotLn1W);
            if (l.ln1_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.ln1_b), kVitSlotLn1B);
            if (l.separate_qkv) {
                cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.q_w), vit_w_off(l.q_w), kVitSlotQW);
                if (l.q_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.q_b), kVitSlotQB);
                cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.k_w), vit_w_off(l.k_w), kVitSlotKW);
                if (l.k_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.k_b), kVitSlotKB);
                cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.v_w), vit_w_off(l.v_w), kVitSlotVW);
                if (l.v_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.v_b), kVitSlotVB);
            } else {
                cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.qkv_w), vit_w_off(l.qkv_w), kVitSlotQkvW);
                if (l.qkv_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.qkv_b), kVitSlotQkvB);
            }
            cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.o_w), vit_w_off(l.o_w), kVitSlotOW);
            if (l.o_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.o_b), kVitSlotOB);
            cmd.patch_addresses(PatchRole::Weight, kTagLayerWeights, wbuf->offset_of(l.ln2_w), kVitSlotLn2W);
            if (l.ln2_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.ln2_b), kVitSlotLn2B);
            cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.fc1_w), vit_w_off(l.fc1_w), kVitSlotFc1W);
            if (l.fc1_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.fc1_b), kVitSlotFc1B);
            cmd.patch_addresses(PatchRole::Weight, vit_w_tag(l.fc2_w), vit_w_off(l.fc2_w), kVitSlotFc2W);
            if (l.fc2_b) cmd.patch_addresses(PatchRole::Bias, kTagLayerWeights, wbuf->offset_of(l.fc2_b), kVitSlotFc2B);
            cmds.push_back(std::move(cmd));
        }

        // Optional Post-LN + 2x2 Spatial Merger group (previous ViT block ended with all-cores barrier)
        if (g.has_post_ln || g.has_merger) {
            MultiCoreCmdBuffer tail(rt->topology());
            uint64_t cur_off = off_hidden;
            if (g.has_post_ln) {
                LayerNormConfig ln;
                ln.M = S;
                ln.hidden = H;
                ln.eps = g.post_ln_eps;
                ln.has_bias = (g.post_ln_b != nullptr);
                ln.tag_input = kTagActNeuron;
                ln.offset_input = off_hidden;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = wbuf->offset_of(g.post_ln_w);
                ln.tag_bias = kTagLayerWeights;
                ln.offset_bias = g.post_ln_b ? wbuf->offset_of(g.post_ln_b) : 0ULL;
                ln.tag_output = kTagActNeuron;
                ln.offset_output = off_norm;
                ln.weight_role = PatchRole::None;
                ln.bias_role = PatchRole::None;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = 0x19;
                emit_layernorm_4core(tail, ln);
                cur_off = off_norm;
            }
            if (g.has_merger) {
                const uint32_t merge_in_dim = H * g.merge_factor;
                const uint32_t merge_mid_dim = static_cast<uint32_t>(g.mm0_w->ne[1]);
                Bf16MatMulConfig m0;
                m0.M = out_tokens;
                m0.K = merge_in_dim;
                m0.N = merge_mid_dim;
                m0.tag_input = kTagActNeuron;
                m0.offset_input = cur_off;
                m0.tag_output = kTagActNeuron;
                m0.offset_output = off_merge_h;
                m0.tag_weight = vit_w_tag(g.mm0_w);
                m0.offset_weight = vit_w_off(g.mm0_w);
                m0.has_bias = (g.mm0_b != nullptr);
                m0.tag_bias = kTagLayerWeights;
                m0.offset_bias = g.mm0_b ? wbuf->offset_of(g.mm0_b) : 0ULL;
                m0.post_act = g.mm0_gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh;
                m0.emit_barriers = false;
                emit_bf16_matmul_4core(tail, m0);
                tail.emit_all_cores_barrier(0x1A);

                Bf16MatMulConfig m1;
                m1.M = out_tokens;
                m1.K = merge_mid_dim;
                m1.N = g.projection_dim;
                m1.tag_input = kTagActNeuron;
                m1.offset_input = off_merge_h;
                m1.tag_output = kTagLogitsOut;
                m1.offset_output = 0;
                m1.tag_weight = vit_w_tag(g.mm1_w);
                m1.offset_weight = vit_w_off(g.mm1_w);
                m1.has_bias = (g.mm1_b != nullptr);
                m1.tag_bias = kTagLayerWeights;
                m1.offset_bias = g.mm1_b ? wbuf->offset_of(g.mm1_b) : 0ULL;
                m1.emit_barriers = false;
                emit_bf16_matmul_4core(tail, m1);
                tail.emit_all_cores_barrier(0x1B);
            }
            tail.finalize();
            cmds.push_back(std::move(tail));
        }

        std::vector<const MultiCoreCmdBuffer*> ptrs;
        ptrs.reserve(cmds.size());
        for (const auto& c : cmds) ptrs.push_back(&c);

        CachedVitPlan built;
        built.structural_hash = g.structural_hash;
        built.n_patches = S;
        built.hidden_size = H;
        built.s_pad = s_pad;
        built.b_kv = b_kv;
        built.has_patch_embed = g.has_patch_embed;
        built.patch_k = patch_k;
        built.act_patch_in_off = off_patch_in;
        built.act_pos_res_off = off_pos_res;
        built.act_hidden_off = off_hidden;
        built.act_out_off = g.has_post_ln ? off_norm : off_hidden;
        built.dyn_cos_off = off_cos;
        built.dyn_sin_off = off_sin;
        built.dyn_tmask_off = off_tmask;
        built.act_ion = rt->alloc_ion(act_total);
        built.dyn_ion = rt->alloc_ion(dyn_total);
        built.out_ion = rt->alloc_ion(static_cast<size_t>(out_tokens) * out_dim * sizeof(uint16_t));
        if (ctx.opt_mmap_ion) {
            built.act_ion.map();
            built.dyn_ion.map();
            built.out_ion.map();
        }
        built.cmd = detail::StaticProgram::upload(*rt, ptrs, ctx.opt_mmap_ion);
        built.n_groups = static_cast<uint32_t>(ptrs.size());
        auto ins = ctx.vit_plans.emplace(vit_key, std::move(built));
        ctx.vit_lru.push_back(vit_key);
        vplan = &ins.first->second;
    } else {
        vplan = &vit_it->second;
        ctx.stats.plan_cache_hits++;
    }
    if (prof) ctx.prof.vit_plan_us += us_since(tp_vplan);
    auto tp_vpre = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    uint8_t* act_mapped = ctx.opt_mmap_ion ? static_cast<uint8_t*>(vplan->act_ion.map()) : nullptr;
    uint8_t* dyn_mapped = ctx.opt_mmap_ion ? static_cast<uint8_t*>(vplan->dyn_ion.map()) : nullptr;

    if (g.has_patch_embed) {
        // 1. Extract patches directly from raw_image [img_w, img_h, 3] F32 into BF16 [S, 3*P*P] (4-thread NEON!)
        const uint32_t P = g.patch_size;
        const uint32_t img_w = g.grid_w * P;
        const uint32_t img_h = g.grid_h * P;
        const size_t raw_elems = static_cast<size_t>(3u) * img_h * img_w;
        const float* raw_p = nullptr;
        if ((g.raw_image->buffer == nullptr || ggml_backend_buffer_is_host(g.raw_image->buffer)) &&
            g.raw_image->data != nullptr) {
            raw_p = static_cast<const float*>(g.raw_image->data);
        } else {
            ctx.host_f32_in.resize(raw_elems);
            if (!read_tensor_to_host(g.raw_image, ctx.host_f32_in.data(), raw_elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            raw_p = ctx.host_f32_in.data();
        }
        const size_t patch_elems = static_cast<size_t>(S) * patch_k;
        uint16_t* dst_p = nullptr;
        if (act_mapped) {
            dst_p = reinterpret_cast<uint16_t*>(act_mapped + vplan->act_patch_in_off);
        } else {
            ctx.host_bf16_in.resize(patch_elems);
            dst_p = ctx.host_bf16_in.data();
        }
        g_thread_pool().parallel_for(S, 16u, [&](size_t s_begin, size_t s_end) {
            for (size_t s = s_begin; s < s_end; ++s) {
                uint32_t gy = 0, gx = 0;
                if (g.patch_spatial_merge_2x2) {
                    uint32_t blk = static_cast<uint32_t>(s) >> 2;
                    uint32_t sub = static_cast<uint32_t>(s) & 3u;
                    uint32_t by = blk / (g.grid_w / 2u);
                    uint32_t bx = blk % (g.grid_w / 2u);
                    gy = by * 2u + (sub >> 1);
                    gx = bx * 2u + (sub & 1u);
                } else {
                    gy = static_cast<uint32_t>(s) / g.grid_w;
                    gx = static_cast<uint32_t>(s) % g.grid_w;
                }
                uint16_t* row = dst_p + s * patch_k;
                size_t k_idx = 0;
                for (uint32_t c = 0; c < 3u; ++c) {
                    const float* ch_plane = raw_p + static_cast<size_t>(c) * img_h * img_w;
                    for (uint32_t py = 0; py < P; ++py) {
                        const float* src_row = ch_plane + static_cast<size_t>(gy * P + py) * img_w + gx * P;
                        f32_to_bf16_range(src_row, row + k_idx, P);
                        k_idx += P;
                    }
                }
            }
        });
        if (act_mapped) {
            vplan->act_ion.flush(vplan->act_patch_in_off, patch_elems * sizeof(uint16_t));
        } else {
            vplan->act_ion.upload(dst_p, patch_elems * sizeof(uint16_t), vplan->act_patch_in_off);
        }

        // 2. Bilinear interpolate learned position embeddings into BF16 [S, H] (4-thread NEON, cached source!)
        // NOTE: unlock wbuf->mu before fetch_tensor_as_f32_flat() to avoid self-deadlock.
        if (g.pos_embd != nullptr) {
            const uint64_t pe_key = reinterpret_cast<uintptr_t>(g.pos_embd->data);
            const std::vector<float>* pe_src = nullptr;
            {
                std::lock_guard<std::mutex> lk(wbuf->mu);
                auto it = wbuf->vit_pos_embd_host.find(pe_key);
                if (it != wbuf->vit_pos_embd_host.end()) {
                    pe_src = &it->second;
                }
            }
            if (!pe_src) {
                auto loaded = fetch_tensor_as_f32_flat(g.pos_embd);
                std::lock_guard<std::mutex> lk(wbuf->mu);
                auto [it, inserted] = wbuf->vit_pos_embd_host.try_emplace(pe_key, std::move(loaded));
                pe_src = &it->second;
            }
            const uint32_t n_side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(g.pos_embd->ne[1]))));
            const size_t pos_elems = static_cast<size_t>(S) * H;
            uint16_t* pos_dst = nullptr;
            if (act_mapped) {
                pos_dst = reinterpret_cast<uint16_t*>(act_mapped + vplan->act_pos_res_off);
            } else {
                ctx.host_bf16_pos.resize(pos_elems);
                pos_dst = ctx.host_bf16_pos.data();
            }
            const float* pe_data = pe_src->data();
            const bool ac = g.pos_embd_align_corners;
            const float sx = ac
                                 ? ((g.grid_w > 1) ? static_cast<float>(n_side - 1) / static_cast<float>(g.grid_w - 1) : 0.0f)
                                 : (static_cast<float>(n_side) / static_cast<float>(g.grid_w));
            const float sy = ac
                                 ? ((g.grid_h > 1) ? static_cast<float>(n_side - 1) / static_cast<float>(g.grid_h - 1) : 0.0f)
                                 : (static_cast<float>(n_side) / static_cast<float>(g.grid_h));
            g_thread_pool().parallel_for(S, 16u, [&](size_t s_begin, size_t s_end) {
                std::vector<float> tmp_row(H);
                for (size_t s = s_begin; s < s_end; ++s) {
                    uint32_t gy = 0, gx = 0;
                    if (g.patch_spatial_merge_2x2) {
                        uint32_t blk = static_cast<uint32_t>(s) >> 2;
                        uint32_t sub = static_cast<uint32_t>(s) & 3u;
                        uint32_t by = blk / (g.grid_w / 2u);
                        uint32_t bx = blk % (g.grid_w / 2u);
                        gy = by * 2u + (sub >> 1);
                        gx = bx * 2u + (sub & 1u);
                    } else {
                        gy = static_cast<uint32_t>(s) / g.grid_w;
                        gx = static_cast<uint32_t>(s) % g.grid_w;
                    }
                    uint16_t* out_row = pos_dst + s * H;
                    if (g.grid_w == n_side && g.grid_h == n_side) {
                        const float* r = pe_data + static_cast<size_t>(gy * n_side + gx) * H;
                        f32_to_bf16_range(r, out_row, H);
                    } else {
                        float fy = ac ? (gy * sy) : ((gy + 0.5f) * sy - 0.5f);
                        float fx = ac ? (gx * sx) : ((gx + 0.5f) * sx - 0.5f);
                        fy = std::max(0.0f, std::min(fy, static_cast<float>(n_side - 1)));
                        fx = std::max(0.0f, std::min(fx, static_cast<float>(n_side - 1)));
                        uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
                        uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
                        uint32_t y1 = std::min(y0 + 1u, n_side - 1u);
                        uint32_t x1 = std::min(x0 + 1u, n_side - 1u);
                        float wy = fy - static_cast<float>(y0);
                        float wx = fx - static_cast<float>(x0);
                        float w00 = (1.0f - wy) * (1.0f - wx);
                        float w01 = (1.0f - wy) * wx;
                        float w10 = wy * (1.0f - wx);
                        float w11 = wy * wx;
                        const float* p00 = pe_data + static_cast<size_t>(y0 * n_side + x0) * H;
                        const float* p01 = pe_data + static_cast<size_t>(y0 * n_side + x1) * H;
                        const float* p10 = pe_data + static_cast<size_t>(y1 * n_side + x0) * H;
                        const float* p11 = pe_data + static_cast<size_t>(y1 * n_side + x1) * H;
                        uint32_t h = 0;
#if defined(__aarch64__)
                        const float32x4_t vw00 = vdupq_n_f32(w00);
                        const float32x4_t vw01 = vdupq_n_f32(w01);
                        const float32x4_t vw10 = vdupq_n_f32(w10);
                        const float32x4_t vw11 = vdupq_n_f32(w11);
                        for (; h + 4 <= H; h += 4) {
                            float32x4_t acc = vmulq_f32(vld1q_f32(p00 + h), vw00);
                            acc = vmlaq_f32(acc, vld1q_f32(p01 + h), vw01);
                            acc = vmlaq_f32(acc, vld1q_f32(p10 + h), vw10);
                            acc = vmlaq_f32(acc, vld1q_f32(p11 + h), vw11);
                            vst1q_f32(tmp_row.data() + h, acc);
                        }
#endif
                        for (; h < H; ++h) {
                            tmp_row[h] = w00 * p00[h] + w01 * p01[h] + w10 * p10[h] + w11 * p11[h];
                        }
                        f32_to_bf16_range(tmp_row.data(), out_row, H);
                    }
                }
            });
            if (act_mapped) {
                vplan->act_ion.flush(vplan->act_pos_res_off, pos_elems * sizeof(uint16_t));
            } else {
                vplan->act_ion.upload(pos_dst, pos_elems * sizeof(uint16_t), vplan->act_pos_res_off);
            }
        }
    } else {
        // Read pre-embedded input patches F32 -> BF16 and upload
        const size_t in_elems = static_cast<size_t>(S) * H;
        ctx.host_f32_in.resize(in_elems);
        if (!read_tensor_to_host(g.input_patches, ctx.host_f32_in.data(), in_elems * sizeof(float))) {
            return GGML_STATUS_FAILED;
        }
        if (act_mapped) {
            f32_to_bf16_vec(ctx.host_f32_in.data(),
                            reinterpret_cast<uint16_t*>(act_mapped + vplan->act_hidden_off), in_elems);
            vplan->act_ion.flush(vplan->act_hidden_off, in_elems * sizeof(uint16_t));
        } else {
            ctx.host_bf16_in.resize(in_elems);
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), in_elems);
            vplan->act_ion.upload(ctx.host_bf16_in.data(), in_elems * sizeof(uint16_t),
                                  vplan->act_hidden_off);
        }
    }

    // Compute optional 2D Vision RoPE cos/sin + tail mask
    const bool any_rope = g.layers[0].has_rope;
    const bool split_2d_rope = g.layers[0].rope_split_2d;
    std::vector<int32_t> pos_y_buf;
    if (any_rope) {
        if (split_2d_rope) {
            ctx.host_pos_buf.resize(S);
            pos_y_buf.resize(S);
            if (!read_tensor_to_host(g.layers[0].rope.pos, ctx.host_pos_buf.data(), S * sizeof(int32_t)) ||
                !read_tensor_to_host(g.layers[0].rope_pos_y, pos_y_buf.data(), S * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            if (!ctx.vit_rope_table.matches(g.layers[0].rope, D / 2u, nullptr)) {
                build_rope_freq_table(g.layers[0].rope, nullptr, D / 2u, ctx.vit_rope_table);
            }
        } else {
            ctx.host_pos_buf.resize(4u * S);
            if (!read_tensor_to_host(g.layers[0].rope.pos, ctx.host_pos_buf.data(), 4u * S * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            if (!ctx.vit_rope_table.matches(g.layers[0].rope, D, nullptr)) {
                build_rope_freq_table(g.layers[0].rope, nullptr, D, ctx.vit_rope_table);
            }
        }
    }
    auto fill_vit_dyn = [&](uint8_t* base_buf) {
        if (any_rope) {
            auto* cos_p = reinterpret_cast<float*>(base_buf + vplan->dyn_cos_off);
            auto* sin_p = reinterpret_cast<float*>(base_buf + vplan->dyn_sin_off);
            if (split_2d_rope) {
                const uint32_t q = D / 4u;
                const uint32_t half_d = D / 2u;
                std::vector<float> cx(static_cast<size_t>(S) * q), sx(static_cast<size_t>(S) * q);
                std::vector<float> cy(static_cast<size_t>(S) * q), sy(static_cast<size_t>(S) * q);
                compute_ggml_rope_cos_sin_fast(ctx.vit_rope_table, ctx.host_pos_buf.data(), S, cx.data(), sx.data());
                compute_ggml_rope_cos_sin_fast(ctx.vit_rope_table, pos_y_buf.data(), S, cy.data(), sy.data());
                for (uint32_t s = 0; s < S; ++s) {
                    std::memcpy(cos_p + static_cast<size_t>(s) * half_d, cx.data() + static_cast<size_t>(s) * q, q * sizeof(float));
                    std::memcpy(cos_p + static_cast<size_t>(s) * half_d + q, cy.data() + static_cast<size_t>(s) * q, q * sizeof(float));
                    std::memcpy(sin_p + static_cast<size_t>(s) * half_d, sx.data() + static_cast<size_t>(s) * q, q * sizeof(float));
                    std::memcpy(sin_p + static_cast<size_t>(s) * half_d + q, sy.data() + static_cast<size_t>(s) * q, q * sizeof(float));
                }
            } else {
                compute_ggml_rope_cos_sin_fast(ctx.vit_rope_table, ctx.host_pos_buf.data(), S, cos_p, sin_p);
            }
        }
        auto* tmask_p = reinterpret_cast<float*>(base_buf + vplan->dyn_tmask_off);
        const uint32_t valid_tail = S % vplan->b_kv;
        for (uint32_t k = 0; k < vplan->b_kv; ++k) {
            tmask_p[k] = (valid_tail == 0 || k < valid_tail) ? 0.0f : -1e9f;
        }
    };
    if (dyn_mapped) {
        fill_vit_dyn(dyn_mapped);
        vplan->dyn_ion.flush(0, vplan->dyn_ion.size());
    } else {
        ctx.host_rope_buf.assign(vplan->dyn_ion.size(), 0);
        fill_vit_dyn(ctx.host_rope_buf.data());
        vplan->dyn_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
    }
    if (prof) ctx.prof.vit_pre_us += us_since(tp_vpre);

    // Launch ONE single MULTI_FULLNET for Patch-Embed + all 24 ViT blocks + post_ln + merger!
    MultiFullnetRequest req;
    req.inputs.push_back({vplan->act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({vplan->dyn_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    if (g.has_patch_embed) {
        req.inputs.push_back({patch_w_dev_addr, make_tagged_addr(16u, 0), 0});
    }
    if (vit_pack) {
        req.inputs.push_back({vit_pack->device_addr(), make_tagged_addr(17u, 0), 0});
    }
    req.outputs.push_back({vplan->out_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    vplan->cmd.fill_request(req);

    auto tp_vnpu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;
    if (prof) ctx.prof.vit_npu_us += us_since(tp_vnpu);

    auto tp_vpost = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const size_t out_elems = static_cast<size_t>(out_tokens) * out_dim;
    ctx.host_f32_out.resize(out_elems);
    if (g.has_merger) {
        const uint16_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(vplan->out_ion.map()) : nullptr;
        if (m_out) {
            vplan->out_ion.invalidate(0, out_elems * sizeof(uint16_t));
            bf16_to_f32_vec(m_out, ctx.host_f32_out.data(), out_elems);
        } else {
            ctx.host_bf16_out.resize(out_elems);
            vplan->out_ion.download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t), 0);
            bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), out_elems);
        }
    } else {
        if (act_mapped) {
            vplan->act_ion.invalidate(vplan->act_out_off, out_elems * sizeof(uint16_t));
            bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(act_mapped + vplan->act_out_off),
                            ctx.host_f32_out.data(), out_elems);
        } else {
            ctx.host_bf16_out.resize(out_elems);
            vplan->act_ion.download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t),
                                    vplan->act_out_off);
            bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), out_elems);
        }
    }
    write_tensor_from_host(g.output_tensor, ctx.host_f32_out.data(),
                           out_elems * sizeof(float), /*keep_shadow=*/true);
    if (prof) {
        ctx.prof.vit_post_us += us_since(tp_vpost);
        ctx.prof.vit_calls++;
    }

    ctx.stats.vit_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

ggml_status execute_matched_vision_mlp(BackendContext& ctx,
                                            const MatchedVisionMlp& m) {
    if (!m.fc1_w || !m.fc2_w || !m.input_tensor || !m.output_tensor) return GGML_STATUS_FAILED;
    if (m.M == 0 || (m.in_dim % 16u) != 0 || (m.hidden_dim % 16u) != 0 || (m.out_dim % 16u) != 0) {
        return GGML_STATUS_FAILED;
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    BufferContext* wbuf = find_buffer(m.fc1_w->buffer);
    if (!wbuf || m.fc2_w->buffer != m.fc1_w->buffer) return GGML_STATUS_FAILED;
    if (m.ln_w && m.ln_w->buffer != m.fc1_w->buffer) return GGML_STATUS_FAILED;
    if (m.ln_b && m.ln_b->buffer != m.fc1_w->buffer) return GGML_STATUS_FAILED;
    if (m.fc1_b && m.fc1_b->buffer != m.fc1_w->buffer) return GGML_STATUS_FAILED;
    if (m.fc2_b && m.fc2_b->buffer != m.fc1_w->buffer) return GGML_STATUS_FAILED;

    std::vector<HalfProjection> parts;
    std::unordered_map<uint64_t, size_t> part_idx;
    auto add_proj = [&](const ggml_tensor* t) -> bool {
        if (!t || t->buffer != m.fc1_w->buffer || !ggml_is_matrix(t) || !ggml_is_contiguous(t) || ggml_is_empty(t)) {
            return false;
        }
        if (t->type != GGML_TYPE_F16) return t->type == GGML_TYPE_BF16;
        const uint64_t src = wbuf->offset_of(t);
        const uint64_t dest = parts.empty() ? 0ULL : align_up_sz(parts.back().end(false), 256u);
        const auto [it, inserted] = part_idx.emplace(src, parts.size());
        if (inserted) parts.push_back({src, dest, uint32_t(t->ne[1]), uint32_t(t->ne[0])});
        return true;
    };
    if (!add_proj(m.fc1_w) || !add_proj(m.fc2_w)) return GGML_STATUS_FAILED;
    std::shared_ptr<IonBuffer> half_pack;
    if (!parts.empty()) half_pack = wbuf->pack_half(*rt, parts, false, ctx.opt_mmap_ion);
    auto w_tag = [](const ggml_tensor* t) -> uint8_t { return t->type == GGML_TYPE_F16 ? 17u : kTagLayerWeights; };
    auto w_off = [&](const ggml_tensor* t) -> uint64_t {
        const uint64_t src = wbuf->offset_of(t);
        return t->type == GGML_TYPE_F16 ? parts[part_idx.at(src)].dest : src;
    };

    const uint64_t key = m.structural_hash ^ (static_cast<uint64_t>(m.M) * 0x9e3779b97f4a7c15ULL) ^ 0x564d4c50ULL;
    CachedVisionAuxPlan* plan = nullptr;
    auto it = ctx.vision_aux_plans.find(key);
    if (it == ctx.vision_aux_plans.end()) {
        ctx.stats.plan_cache_misses++;
        if (ctx.vision_aux_plans.size() >= BackendContext::kMaxVisionAuxPlans && !ctx.vision_aux_lru.empty()) {
            ctx.vision_aux_plans.erase(ctx.vision_aux_lru.front());
            ctx.vision_aux_lru.pop_front();
        }
        uint64_t cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = cur;
            cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
            return off;
        };
        const uint64_t off_in = alloc_bf16(static_cast<uint64_t>(m.M) * m.in_dim);
        const uint64_t off_norm = m.ln_w ? alloc_bf16(static_cast<uint64_t>(m.M) * m.in_dim) : off_in;
        const uint64_t off_fc1 = alloc_bf16(static_cast<uint64_t>(m.M) * m.hidden_dim);
        const uint64_t off_res = m.residual_tensor ? alloc_bf16(static_cast<uint64_t>(m.M) * m.out_dim) : 0ULL;

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18);
        if (m.ln_w) {
            LayerNormConfig ln;
            ln.M = m.M;
            ln.hidden = m.in_dim;
            ln.eps = m.ln_eps;
            ln.has_bias = (m.ln_b != nullptr);
            ln.tag_input = kTagActNeuron;
            ln.offset_input = off_in;
            ln.tag_weight = kTagLayerWeights;
            ln.offset_weight = wbuf->offset_of(m.ln_w);
            ln.tag_bias = kTagLayerWeights;
            ln.offset_bias = m.ln_b ? wbuf->offset_of(m.ln_b) : 0ULL;
            ln.tag_output = kTagActNeuron;
            ln.offset_output = off_norm;
            ln.weight_role = PatchRole::None;
            ln.bias_role = PatchRole::None;
            ln.emit_end_barrier = true;
            ln.barrier_msg_id = 0x19;
            emit_layernorm_4core(cmd, ln);
        }
        {
            Bf16MatMulConfig mm;
            mm.M = m.M;
            mm.K = m.in_dim;
            mm.N = m.hidden_dim;
            mm.tag_input = kTagActNeuron;
            mm.offset_input = off_norm;
            mm.tag_output = kTagActNeuron;
            mm.offset_output = off_fc1;
            mm.tag_weight = w_tag(m.fc1_w);
            mm.offset_weight = w_off(m.fc1_w);
            mm.has_bias = (m.fc1_b != nullptr);
            mm.tag_bias = kTagLayerWeights;
            mm.offset_bias = m.fc1_b ? wbuf->offset_of(m.fc1_b) : 0ULL;
            mm.post_act = m.gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1A);
        }
        {
            Bf16MatMulConfig mm;
            mm.M = m.M;
            mm.K = m.hidden_dim;
            mm.N = m.out_dim;
            mm.tag_input = kTagActNeuron;
            mm.offset_input = off_fc1;
            mm.tag_output = kTagLogitsOut;
            mm.offset_output = 0ULL;
            mm.tag_weight = w_tag(m.fc2_w);
            mm.offset_weight = w_off(m.fc2_w);
            mm.has_bias = (m.fc2_b != nullptr);
            mm.tag_bias = kTagLayerWeights;
            mm.offset_bias = m.fc2_b ? wbuf->offset_of(m.fc2_b) : 0ULL;
            mm.fuse_residual = (m.residual_tensor != nullptr);
            mm.tag_residual = kTagActNeuron;
            mm.offset_residual = off_res;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x1B);
        }
        cmd.finalize();

        CachedVisionAuxPlan built;
        built.off_in0 = off_in;
        built.off_in1 = off_res;
        built.act_ion = rt->alloc_ion(cur);
        built.out_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(m.M) * m.out_dim * sizeof(uint16_t), 4096u));
        if (ctx.opt_mmap_ion) {
            built.act_ion.map();
            built.out_ion.map();
        }
        built.cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        auto ins = ctx.vision_aux_plans.emplace(key, std::move(built));
        ctx.vision_aux_lru.push_back(key);
        plan = &ins.first->second;
    } else {
        plan = &it->second;
        ctx.stats.plan_cache_hits++;
    }

    auto upload_f32_as_bf16 = [&](const ggml_tensor* src_t, size_t elems, uint64_t ion_off) -> bool {
        ctx.host_f32_in.resize(elems);
        if (!read_tensor_to_host(src_t, ctx.host_f32_in.data(), elems * sizeof(float))) return false;
        uint8_t* mapped = ctx.opt_mmap_ion ? static_cast<uint8_t*>(plan->act_ion.map()) : nullptr;
        if (mapped) {
            f32_to_bf16_vec(ctx.host_f32_in.data(), reinterpret_cast<uint16_t*>(mapped + ion_off), elems);
            plan->act_ion.flush(ion_off, elems * sizeof(uint16_t));
        } else {
            ctx.host_bf16_in.resize(elems);
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), elems);
            plan->act_ion.upload(ctx.host_bf16_in.data(), elems * sizeof(uint16_t), ion_off);
        }
        return true;
    };
    if (!upload_f32_as_bf16(m.input_tensor, static_cast<size_t>(m.M) * m.in_dim, plan->off_in0)) {
        return GGML_STATUS_FAILED;
    }
    if (m.residual_tensor &&
        !upload_f32_as_bf16(m.residual_tensor, static_cast<size_t>(m.M) * m.out_dim, plan->off_in1)) {
        return GGML_STATUS_FAILED;
    }

    MultiFullnetRequest req;
    req.inputs.push_back({plan->act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    if (half_pack) req.inputs.push_back({half_pack->device_addr(), make_tagged_addr(17u, 0), 0});
    req.outputs.push_back({plan->out_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    plan->cmd.fill_request(req);

    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    const size_t out_elems = static_cast<size_t>(m.M) * m.out_dim;
    ctx.host_f32_out.resize(out_elems);
    const uint16_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(plan->out_ion.map()) : nullptr;
    if (m_out) {
        plan->out_ion.invalidate(0, out_elems * sizeof(uint16_t));
        bf16_to_f32_vec(m_out, ctx.host_f32_out.data(), out_elems);
    } else {
        ctx.host_bf16_out.resize(out_elems);
        plan->out_ion.download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t), 0);
        bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), out_elems);
    }
    write_tensor_from_host(m.output_tensor, ctx.host_f32_out.data(), out_elems * sizeof(float), /*keep_shadow=*/true);
    ctx.stats.vit_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

ggml_status execute_matched_vision_resampler(BackendContext& ctx,
                                                  const MatchedVisionResampler& r) {
    if (!r.q_in || !r.k_in || !r.v_in || !r.q_w || !r.k_w || !r.v_w || !r.o_w || !r.output_tensor) {
        return GGML_STATUS_FAILED;
    }
    const uint32_t q_in_dim = static_cast<uint32_t>(r.q_in->ne[0]);
    const uint32_t k_in_dim = static_cast<uint32_t>(r.k_in->ne[0]);
    const uint32_t v_in_dim = static_cast<uint32_t>(r.v_in->ne[0]);
    if (r.num_queries == 0 || r.num_kv == 0 || r.n_heads == 0 || r.head_dim == 0 ||
        (q_in_dim % 16u) != 0 || (k_in_dim % 16u) != 0 || (v_in_dim % 16u) != 0 ||
        (r.embed_dim % 16u) != 0 || (r.out_dim % 16u) != 0) {
        return GGML_STATUS_FAILED;
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    BufferContext* wbuf = find_buffer(r.q_w->buffer);
    if (!wbuf || r.k_w->buffer != r.q_w->buffer || r.v_w->buffer != r.q_w->buffer ||
        r.o_w->buffer != r.q_w->buffer) {
        return GGML_STATUS_FAILED;
    }
    if ((r.post_ln_w && r.post_ln_w->buffer != r.q_w->buffer) ||
        (r.post_ln_b && r.post_ln_b->buffer != r.q_w->buffer) ||
        (r.proj_w && r.proj_w->buffer != r.q_w->buffer) ||
        (r.proj_b && r.proj_b->buffer != r.q_w->buffer)) {
        return GGML_STATUS_FAILED;
    }

    std::vector<HalfProjection> parts;
    std::unordered_map<uint64_t, size_t> part_idx;
    auto add_proj = [&](const ggml_tensor* t) -> bool {
        if (!t || t->buffer != r.q_w->buffer || !ggml_is_matrix(t) || !ggml_is_contiguous(t) || ggml_is_empty(t)) {
            return false;
        }
        if (t->type != GGML_TYPE_F16) return t->type == GGML_TYPE_BF16;
        const uint64_t src = wbuf->offset_of(t);
        const uint64_t dest = parts.empty() ? 0ULL : align_up_sz(parts.back().end(false), 256u);
        const auto [it, inserted] = part_idx.emplace(src, parts.size());
        if (inserted) parts.push_back({src, dest, uint32_t(t->ne[1]), uint32_t(t->ne[0])});
        return true;
    };
    if (!add_proj(r.q_w) || !add_proj(r.k_w) || !add_proj(r.v_w) || !add_proj(r.o_w)) return GGML_STATUS_FAILED;
    if (r.proj_w && !add_proj(r.proj_w)) return GGML_STATUS_FAILED;
    std::shared_ptr<IonBuffer> half_pack;
    if (!parts.empty()) half_pack = wbuf->pack_half(*rt, parts, false, ctx.opt_mmap_ion);
    auto w_tag = [](const ggml_tensor* t) -> uint8_t { return t->type == GGML_TYPE_F16 ? 17u : kTagLayerWeights; };
    auto w_off = [&](const ggml_tensor* t) -> uint64_t {
        const uint64_t src = wbuf->offset_of(t);
        return t->type == GGML_TYPE_F16 ? parts[part_idx.at(src)].dest : src;
    };

    const uint64_t key = r.structural_hash ^ ((static_cast<uint64_t>(r.num_queries) << 20) | r.num_kv) ^ 0x5652534dULL;
    CachedVisionAuxPlan* plan = nullptr;
    auto it = ctx.vision_aux_plans.find(key);
    if (it == ctx.vision_aux_plans.end()) {
        ctx.stats.plan_cache_misses++;
        if (ctx.vision_aux_plans.size() >= BackendContext::kMaxVisionAuxPlans && !ctx.vision_aux_lru.empty()) {
            ctx.vision_aux_plans.erase(ctx.vision_aux_lru.front());
            ctx.vision_aux_lru.pop_front();
        }
        uint32_t s_kv_pad = 0, b_kv = 0;
        plan_vision_attention_scratch(r.num_kv, r.head_dim, s_kv_pad, b_kv);
        uint64_t cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = cur;
            cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
            return off;
        };
        const uint64_t off_q_in = alloc_bf16(static_cast<uint64_t>(r.num_queries) * q_in_dim);
        const uint64_t off_k_in = alloc_bf16(static_cast<uint64_t>(r.num_kv) * k_in_dim);
        const uint64_t off_v_in = alloc_bf16(static_cast<uint64_t>(r.num_kv) * v_in_dim);
        const uint64_t off_q = alloc_bf16(static_cast<uint64_t>(r.num_queries) * r.embed_dim);
        const uint64_t off_k = alloc_bf16(static_cast<uint64_t>(r.num_kv) * r.embed_dim);
        const uint64_t off_v = alloc_bf16(static_cast<uint64_t>(r.num_kv) * r.embed_dim);
        const uint64_t off_k_pad = alloc_bf16(static_cast<uint64_t>(r.n_heads) * s_kv_pad * r.head_dim);
        const uint64_t off_v_pad = alloc_bf16(static_cast<uint64_t>(r.n_heads) * s_kv_pad * r.head_dim);
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(r.num_queries) * r.embed_dim);
        const uint64_t off_o_out = (r.post_ln_w || r.proj_w)
                                       ? alloc_bf16(static_cast<uint64_t>(r.num_queries) * r.embed_dim)
                                       : 0ULL;
        const uint64_t off_ln_out = (r.post_ln_w && r.proj_w)
                                        ? alloc_bf16(static_cast<uint64_t>(r.num_queries) * r.embed_dim)
                                        : 0ULL;

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18);
        auto emit_proj = [&](uint32_t M, uint32_t K, uint32_t N, uint64_t in_off,
                             uint8_t out_tag, uint64_t out_off,
                             const ggml_tensor* w, const ggml_tensor* b) {
            Bf16MatMulConfig mm;
            mm.M = M;
            mm.K = K;
            mm.N = N;
            mm.tag_input = kTagActNeuron;
            mm.offset_input = in_off;
            mm.tag_output = out_tag;
            mm.offset_output = out_off;
            mm.tag_weight = w_tag(w);
            mm.offset_weight = w_off(w);
            mm.has_bias = (b != nullptr);
            mm.tag_bias = kTagLayerWeights;
            mm.offset_bias = b ? wbuf->offset_of(b) : 0ULL;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
        };
        emit_proj(r.num_queries, q_in_dim, r.embed_dim, off_q_in, kTagActNeuron, off_q, r.q_w, r.q_b);
        emit_proj(r.num_kv, k_in_dim, r.embed_dim, off_k_in, kTagActNeuron, off_k, r.k_w, r.k_b);
        emit_proj(r.num_kv, v_in_dim, r.embed_dim, off_v_in, kTagActNeuron, off_v, r.v_w, r.v_b);
        cmd.emit_all_cores_barrier(0x19);

        {
            VisionAttentionConfig va;
            va.S = r.num_queries;
            va.S_kv = r.num_kv;
            va.n_heads = r.n_heads;
            va.head_dim = r.head_dim;
            va.apply_rope = false;
            va.qkv_planar = true;
            va.attn_scale = r.attn_scale;
            va.tag_act = kTagActNeuron;
            va.offset_qkv = off_q;
            va.offset_k_in = off_k;
            va.offset_v_in = off_v;
            va.offset_k_rot = off_k_pad;
            va.offset_v_pad = off_v_pad;
            va.offset_out = off_attn_out;
            va.tag_rope_mask = kTagRopeMask;
            va.offset_tail_mask = 0ULL;
            va.emit_end_barrier = true;
            va.barrier_msg_id = 0x1A;
            emit_vision_attention_4core(cmd, va);
        }

        const bool o_is_final = (!r.post_ln_w && !r.proj_w);
        emit_proj(r.num_queries, r.embed_dim, r.embed_dim, off_attn_out,
                  o_is_final ? kTagLogitsOut : kTagActNeuron,
                  o_is_final ? 0ULL : off_o_out, r.o_w, r.o_b);
        cmd.emit_all_cores_barrier(0x1B);

        uint64_t next_in = off_o_out;
        if (r.post_ln_w) {
            const bool ln_is_final = !r.proj_w;
            LayerNormConfig ln;
            ln.M = r.num_queries;
            ln.hidden = r.embed_dim;
            ln.eps = r.post_ln_eps;
            ln.has_bias = (r.post_ln_b != nullptr);
            ln.tag_input = kTagActNeuron;
            ln.offset_input = off_o_out;
            ln.tag_weight = kTagLayerWeights;
            ln.offset_weight = wbuf->offset_of(r.post_ln_w);
            ln.tag_bias = kTagLayerWeights;
            ln.offset_bias = r.post_ln_b ? wbuf->offset_of(r.post_ln_b) : 0ULL;
            ln.tag_output = ln_is_final ? kTagLogitsOut : kTagActNeuron;
            ln.offset_output = ln_is_final ? 0ULL : off_ln_out;
            ln.weight_role = PatchRole::None;
            ln.bias_role = PatchRole::None;
            ln.emit_end_barrier = true;
            ln.barrier_msg_id = 0x1C;
            emit_layernorm_4core(cmd, ln);
            next_in = off_ln_out;
        }
        if (r.proj_w) {
            emit_proj(r.num_queries, r.embed_dim, r.out_dim, next_in, kTagLogitsOut, 0ULL, r.proj_w, r.proj_b);
            cmd.emit_all_cores_barrier(0x1D);
        }
        cmd.finalize();

        CachedVisionAuxPlan built;
        built.off_in0 = off_q_in;
        built.off_in1 = off_k_in;
        built.off_in2 = off_v_in;
        built.dyn_tmask_off = 0ULL;
        built.b_kv = b_kv;
        built.act_ion = rt->alloc_ion(cur);
        built.dyn_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(b_kv) * sizeof(float), 4096u));
        built.out_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(r.num_queries) * r.out_dim * sizeof(uint16_t), 4096u));
        if (ctx.opt_mmap_ion) {
            built.act_ion.map();
            built.dyn_ion.map();
            built.out_ion.map();
        }
        built.cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        auto ins = ctx.vision_aux_plans.emplace(key, std::move(built));
        ctx.vision_aux_lru.push_back(key);
        plan = &ins.first->second;
    } else {
        plan = &it->second;
        ctx.stats.plan_cache_hits++;
    }

    auto upload_f32_as_bf16 = [&](const ggml_tensor* src_t, size_t elems, uint64_t ion_off) -> bool {
        ctx.host_f32_in.resize(elems);
        if (!read_tensor_to_host(src_t, ctx.host_f32_in.data(), elems * sizeof(float))) return false;
        uint8_t* mapped = ctx.opt_mmap_ion ? static_cast<uint8_t*>(plan->act_ion.map()) : nullptr;
        if (mapped) {
            f32_to_bf16_vec(ctx.host_f32_in.data(), reinterpret_cast<uint16_t*>(mapped + ion_off), elems);
            plan->act_ion.flush(ion_off, elems * sizeof(uint16_t));
        } else {
            ctx.host_bf16_in.resize(elems);
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), elems);
            plan->act_ion.upload(ctx.host_bf16_in.data(), elems * sizeof(uint16_t), ion_off);
        }
        return true;
    };
    if (!upload_f32_as_bf16(r.q_in, static_cast<size_t>(r.num_queries) * q_in_dim, plan->off_in0) ||
        !upload_f32_as_bf16(r.k_in, static_cast<size_t>(r.num_kv) * k_in_dim, plan->off_in1) ||
        !upload_f32_as_bf16(r.v_in, static_cast<size_t>(r.num_kv) * v_in_dim, plan->off_in2)) {
        return GGML_STATUS_FAILED;
    }
    {
        const uint32_t valid_tail = r.num_kv % plan->b_kv;
        uint8_t* dyn_m = ctx.opt_mmap_ion ? static_cast<uint8_t*>(plan->dyn_ion.map()) : nullptr;
        if (dyn_m) {
            auto* tm = reinterpret_cast<float*>(dyn_m + plan->dyn_tmask_off);
            for (uint32_t k = 0; k < plan->b_kv; ++k) tm[k] = (valid_tail == 0 || k < valid_tail) ? 0.0f : -1e9f;
            plan->dyn_ion.flush(0, plan->b_kv * sizeof(float));
        } else {
            std::vector<float> tm(plan->b_kv);
            for (uint32_t k = 0; k < plan->b_kv; ++k) tm[k] = (valid_tail == 0 || k < valid_tail) ? 0.0f : -1e9f;
            plan->dyn_ion.upload(tm.data(), tm.size() * sizeof(float), 0);
        }
    }

    MultiFullnetRequest req;
    req.inputs.push_back({plan->act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({plan->dyn_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    if (half_pack) req.inputs.push_back({half_pack->device_addr(), make_tagged_addr(17u, 0), 0});
    req.outputs.push_back({plan->out_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    plan->cmd.fill_request(req);

    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    const size_t out_elems = static_cast<size_t>(r.num_queries) * r.out_dim;
    ctx.host_f32_out.resize(out_elems);
    const uint16_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(plan->out_ion.map()) : nullptr;
    if (m_out) {
        plan->out_ion.invalidate(0, out_elems * sizeof(uint16_t));
        bf16_to_f32_vec(m_out, ctx.host_f32_out.data(), out_elems);
    } else {
        ctx.host_bf16_out.resize(out_elems);
        plan->out_ion.download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t), 0);
        bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), out_elems);
    }
    write_tensor_from_host(r.output_tensor, ctx.host_f32_out.data(), out_elems * sizeof(float), /*keep_shadow=*/true);
    ctx.stats.vit_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

bool try_execute_bf16_matmul_npu(BackendContext& ctx, const ggml_tensor* node) {
    if (!node || node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1]) return false;
    const ggml_tensor* w = node->src[0];
    const ggml_tensor* x = node->src[1];
    if (!ggml_is_matrix(w) || !ggml_is_contiguous(w) || ggml_is_empty(w)) return false;
    if (x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 || node->type != GGML_TYPE_F32) return false;
    if (w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F16) return false;
    if (!w->buffer || w->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    const uint32_t K = static_cast<uint32_t>(w->ne[0]);
    const uint32_t N = static_cast<uint32_t>(w->ne[1]);
    const uint32_t M = static_cast<uint32_t>(x->ne[1]);
    if (M < 4u || K < 16u || (K % 16u) != 0 || N < 16u) return false;
    BufferContext* wbuf = find_buffer(w->buffer);
    if (!wbuf) return false;
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return false;

    std::shared_ptr<IonBuffer> half_pack;
    uint8_t w_tag = kTagLayerWeights;
    uint64_t w_off = wbuf->offset_of(w);
    if (w->type == GGML_TYPE_F16) {
        std::vector<HalfProjection> parts = {{w_off, 0ULL, N, K}};
        half_pack = wbuf->pack_half(*rt, parts, false, ctx.opt_mmap_ion);
        w_tag = 17u;
        w_off = 0ULL;
    }

    const uint64_t key = reinterpret_cast<uintptr_t>(w->data) ^
                         (static_cast<uint64_t>(M) * 0x9e3779b97f4a7c15ULL) ^
                         (static_cast<uint64_t>(N) << 16) ^ K ^ 0x4d4d3443ULL;
    CachedVisionAuxPlan* plan = nullptr;
    auto it = ctx.vision_aux_plans.find(key);
    if (it == ctx.vision_aux_plans.end()) {
        if (ctx.vision_aux_plans.size() >= BackendContext::kMaxVisionAuxPlans && !ctx.vision_aux_lru.empty()) {
            ctx.vision_aux_plans.erase(ctx.vision_aux_lru.front());
            ctx.vision_aux_lru.pop_front();
        }
        MultiCoreCmdBuffer cmd(rt->topology());
        Bf16MatMulConfig mm;
        mm.M = M;
        mm.K = K;
        mm.N = N;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = 0ULL;
        mm.tag_output = kTagLogitsOut;
        mm.offset_output = 0ULL;
        mm.tag_weight = w_tag;
        mm.offset_weight = w_off;
        mm.emit_barriers = true;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.finalize();

        CachedVisionAuxPlan built;
        built.act_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(M) * K * sizeof(uint16_t), 4096u));
        built.out_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(M) * N * sizeof(uint16_t), 4096u));
        if (ctx.opt_mmap_ion) {
            built.act_ion.map();
            built.out_ion.map();
        }
        built.cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        auto ins = ctx.vision_aux_plans.emplace(key, std::move(built));
        ctx.vision_aux_lru.push_back(key);
        plan = &ins.first->second;
    } else {
        plan = &it->second;
    }

    const size_t in_elems = static_cast<size_t>(M) * K;
    ctx.host_f32_in.resize(in_elems);
    if (!read_tensor_to_host(x, ctx.host_f32_in.data(), in_elems * sizeof(float))) return false;
    uint8_t* mapped = ctx.opt_mmap_ion ? static_cast<uint8_t*>(plan->act_ion.map()) : nullptr;
    if (mapped) {
        f32_to_bf16_vec(ctx.host_f32_in.data(), reinterpret_cast<uint16_t*>(mapped), in_elems);
        plan->act_ion.flush(0, in_elems * sizeof(uint16_t));
    } else {
        ctx.host_bf16_in.resize(in_elems);
        f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), in_elems);
        plan->act_ion.upload(ctx.host_bf16_in.data(), in_elems * sizeof(uint16_t), 0);
    }

    MultiFullnetRequest req;
    req.inputs.push_back({plan->act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    if (half_pack) req.inputs.push_back({half_pack->device_addr(), make_tagged_addr(17u, 0), 0});
    req.outputs.push_back({plan->out_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    plan->cmd.fill_request(req);

    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    const size_t out_elems = static_cast<size_t>(M) * N;
    ctx.host_f32_out.resize(out_elems);
    const uint16_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(plan->out_ion.map()) : nullptr;
    if (m_out) {
        plan->out_ion.invalidate(0, out_elems * sizeof(uint16_t));
        bf16_to_f32_vec(m_out, ctx.host_f32_out.data(), out_elems);
    } else {
        ctx.host_bf16_out.resize(out_elems);
        plan->out_ion.download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t), 0);
        bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), out_elems);
    }
    write_tensor_from_host(node, ctx.host_f32_out.data(), out_elems * sizeof(float), /*keep_shadow=*/true);
    return true;
}

// ============================================================================
// 4-Core NPU Single-Launch MTP Executor (LLM_GRAPH_TYPE_DECODER_MTP)
// ============================================================================

ggml_status execute_matched_mtp_graph(BackendContext& ctx,
                                           const MatchedMtpGraph& m) {
    if (m.layers.empty()) return GGML_STATUS_FAILED;
    if (!m.has_enorm_hnorm || m.post_proj_w != nullptr || m.layers.size() > 1u || m.layers[0].kv_shared) {
        return execute_matched_assistant_mtp_graph(ctx, m);
    }
    if (m.layers.size() != 1u || m.layers[0].is_gdn) {
        return GGML_STATUS_FAILED;
    }
    const bool prof = ctx.profile;
    auto tp_tot0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    const auto& l = m.layers[0];
    BufferContext* wbuf0 = find_buffer(m.enorm_w->buffer);
    BufferContext* kv_buf = find_buffer(l.k_cache->buffer);
    if (!wbuf0 || !kv_buf) return GGML_STATUS_FAILED;

    if (m.hnorm_w->buffer != m.enorm_w->buffer ||
        m.eh_proj_w->buffer != m.enorm_w->buffer ||
        l.attn_norm_w->buffer != m.enorm_w->buffer ||
        (l.is_moe ? l.moe.down_exps_w : l.w_down)->buffer != m.enorm_w->buffer) {
        return GGML_STATUS_FAILED;
    }

    BufferContext* head_wbuf = find_buffer(m.shared_head_norm_w->buffer);
    if (!head_wbuf) return GGML_STATUS_FAILED;
    if (m.has_lm_head && m.lm_head_w->buffer != m.shared_head_norm_w->buffer) {
        return GGML_STATUS_FAILED;
    }

    // Treat the speculative head as a separate one-layer graph. Its
    // weights, including the router, may reside outside the target buffer.
    MatchedLlmGraph draft;
    ResolvedMoeWeights experts;
    const MoeAuxPack* aux = nullptr;
    if (l.is_moe) {
        if (!resolve_moe_layer_weights(l, wbuf0, experts) || !experts.gate_sliced.enabled() ||
            !experts.up_sliced.enabled() || !experts.down_sliced.enabled()) return GGML_STATUS_FAILED;
        draft.layers = m.layers;
        draft.hidden_size = m.hidden_size;
        draft.has_moe = true;
        draft.structural_hash = m.structural_hash;
        aux = &ensure_moe_aux_pack(wbuf0, *rt, draft);
    }

    // Resolve eh_proj weight format (quantized dq2 OR dense BF16)
    bool eh_is_bf16 = false;
    RepackedTensorInfo eh_meta;
    uint64_t eh_w_off = 0, eh_q_off = 0;
    if (m.eh_proj_w->type == GGML_TYPE_BF16) {
        eh_is_bf16 = true;
        eh_w_off = wbuf0->offset_of(m.eh_proj_w);
    } else {
        BufferContext* tmp_b = nullptr;
        if (!resolve_weight_meta(m.eh_proj_w, tmp_b, eh_meta)) return GGML_STATUS_FAILED;
        eh_w_off = eh_meta.w_offset;
        eh_q_off = eh_meta.q_offset;
    }

    // Resolve optional lm_head weight format (quantized dq2 OR dense BF16)
    bool lm_is_bf16 = false;
    RepackedTensorInfo lm_meta;
    uint64_t lm_w_off = 0, lm_q_off = 0;
    if (m.has_lm_head) {
        if (m.lm_head_w->type == GGML_TYPE_BF16) {
            lm_is_bf16 = true;
            lm_w_off = head_wbuf->offset_of(m.lm_head_w);
        } else {
            BufferContext* tmp_b = nullptr;
            if (!resolve_weight_meta(m.lm_head_w, tmp_b, lm_meta)) return GGML_STATUS_FAILED;
            lm_w_off = lm_meta.w_offset;
            lm_q_off = lm_meta.q_offset;
        }
    }

    const uint32_t max_seq = static_cast<uint32_t>(l.k_cache->ne[1]);
    const uint32_t n_kv_streams = static_cast<uint32_t>(std::max<int64_t>(1, l.k_cache->ne[2]));
    const uint64_t kv_stream_bytes =
        static_cast<uint64_t>(l.n_kv_heads) * max_seq * l.head_dim * 2ULL;
    if (n_kv_streams != 1u) {
        return GGML_STATUS_FAILED;
    }

    // Register head-major KV cache layout for MTP KV save/restore transparency
    {
        std::lock_guard<std::mutex> lk(kv_buf->mu);
        if (kv_buf->kv_layouts.empty()) {
            const uint64_t total_kv_bytes = static_cast<uint64_t>(n_kv_streams) * kv_stream_bytes;
            for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                if (!kt) continue;
                const uint64_t boff = kv_buf->offset_of(kt);
                KvTensorLayout kvl;
                kvl.base_off = boff;
                kvl.end_off = boff + total_kv_bytes;
                kvl.n_kv_heads = l.n_kv_heads;
                kvl.max_seq = max_seq;
                kvl.head_dim = l.head_dim;
                kvl.n_streams = n_kv_streams;
                kv_buf->kv_layouts[boff] = kvl;
            }
        }
    }

    // Read k_idxs [M] I64
    ctx.host_kidxs_buf.resize(m.M);
    if (!read_tensor_to_host(l.k_idxs, ctx.host_kidxs_buf.data(), m.M * sizeof(int64_t))) {
        return GGML_STATUS_FAILED;
    }
    for (uint32_t i = 0; i < m.M; ++i) {
        if (ctx.host_kidxs_buf[i] < 0 ||
            static_cast<uint64_t>(ctx.host_kidxs_buf[i]) >= static_cast<uint64_t>(max_seq)) {
            return GGML_STATUS_FAILED;
        }
    }

    // Read RoPE positions + optional freq_factors
    const bool mrope_used = (l.rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * m.M) : m.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(l.rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return GGML_STATUS_FAILED;
    }
    const float* freq_factors_ptr = nullptr;
    if (l.rope.freq_factors != nullptr) {
        const size_t ff_n = static_cast<size_t>(ggml_nelements(l.rope.freq_factors));
        ctx.host_freq_factors.resize(ff_n);
        if (!read_tensor_to_host(l.rope.freq_factors, ctx.host_freq_factors.data(), ff_n * sizeof(float))) {
            return GGML_STATUS_FAILED;
        }
        freq_factors_ptr = ctx.host_freq_factors.data();
    }
    if (ctx.opt_incr_rope) {
        if (!ctx.mtp_rope_table.matches(l.rope, l.head_dim, freq_factors_ptr)) {
            build_rope_freq_table(l.rope, freq_factors_ptr, l.head_dim, ctx.mtp_rope_table);
        }
    }

    // Read kq_mask + optional kv_rows
    const bool has_kq_mask = (l.kq_mask != nullptr);
    const bool has_kv_rows = (l.kv_rows != nullptr);
    uint32_t mask_cols = 0;
    uint32_t kv_rows_slices = 1;
    if (has_kq_mask) {
        mask_cols = static_cast<uint32_t>(l.kq_mask->ne[0]);
        const size_t mask_elems = static_cast<size_t>(mask_cols) * m.M;
        ctx.host_mask_f16.resize(mask_elems);
        if (!read_tensor_to_host(l.kq_mask, ctx.host_mask_f16.data(), mask_elems * sizeof(uint16_t))) {
            return GGML_STATUS_FAILED;
        }
    }
    if (has_kv_rows) {
        kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, l.kv_rows->ne[1]));
        if (!has_kq_mask || l.kv_rows->ne[0] != mask_cols || m.M % kv_rows_slices) return GGML_STATUS_FAILED;
        const size_t r_elems = static_cast<size_t>(l.kv_rows->ne[0]) * kv_rows_slices;
        ctx.host_kv_rows_buf.resize(r_elems);
        if (!read_tensor_to_host(l.kv_rows, ctx.host_kv_rows_buf.data(), r_elems * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
    }

    // Read optional inp_out_ids
    ctx.host_outids_buf.clear();
    bool outids_identity = (m.n_outputs == m.M);
    if (m.inp_out_ids != nullptr && m.n_outputs != 0) {
        ctx.host_outids_buf.resize(m.n_outputs);
        if (!read_tensor_to_host(m.inp_out_ids, ctx.host_outids_buf.data(), m.n_outputs * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        if (outids_identity) {
            for (uint32_t i = 0; i < m.n_outputs; ++i) {
                if (ctx.host_outids_buf[i] != static_cast<int32_t>(i)) {
                    outids_identity = false;
                    break;
                }
            }
        }
    }

    // Read optional d2t vocab mapping (cached once per tensor)
    const int32_t* d2t_ptr = nullptr;
    if (m.has_d2t && m.d2t_tensor != nullptr) {
        const size_t dv = m.draft_vocab_size;
        if (m.d2t_tensor->buffer == nullptr || ggml_backend_buffer_is_host(m.d2t_tensor->buffer)) {
            if (m.d2t_tensor->type == GGML_TYPE_I32) {
                d2t_ptr = static_cast<const int32_t*>(m.d2t_tensor->data);
            } else {
                std::vector<int64_t> tmp(dv);
                std::memcpy(tmp.data(), m.d2t_tensor->data, dv * sizeof(int64_t));
                ctx.host_h_rows_buf.resize(dv);
                for (size_t i = 0; i < dv; ++i) ctx.host_h_rows_buf[i] = static_cast<int32_t>(tmp[i]);
                d2t_ptr = ctx.host_h_rows_buf.data();
            }
        } else {
            auto* dbuf = find_buffer(m.d2t_tensor->buffer);
            if (!dbuf) return GGML_STATUS_FAILED;
            const uint64_t doff = dbuf->offset_of(m.d2t_tensor);
            std::lock_guard<std::mutex> lk(dbuf->mu);
            auto it = dbuf->d2t_host_cache.find(doff);
            if (it == dbuf->d2t_host_cache.end()) {
                std::vector<int32_t> vec(dv, 0);
                if (m.d2t_tensor->type == GGML_TYPE_I32) {
                    dbuf->read_raw(doff, vec.data(), dv * sizeof(int32_t));
                } else {
                    std::vector<int64_t> tmp(dv, 0);
                    dbuf->read_raw(doff, tmp.data(), dv * sizeof(int64_t));
                    for (size_t i = 0; i < dv; ++i) vec[i] = static_cast<int32_t>(tmp[i]);
                }
                it = dbuf->d2t_host_cache.emplace(doff, std::move(vec)).first;
            }
            d2t_ptr = it->second.data();
        }
    }

    // Prepare e_in [M, H] (direct-to-BF16 fused GET_ROWS when host tok_embd, else F32->BF16)
    GgmlType embd_gt{};
    const bool use_fused_e_get_rows =
        ctx.opt_fused_get_rows && m.has_fused_e_get_rows &&
        m.tok_embd_weight != nullptr && m.tok_embd_ids != nullptr &&
        (m.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(m.tok_embd_weight->buffer)) &&
        m.tok_embd_weight->data != nullptr &&
        ggml_is_contiguous(m.tok_embd_weight) &&
        map_ggml_embd_type(m.tok_embd_weight->type, embd_gt);
    const int32_t* tok_ids_ptr = nullptr;
    if (use_fused_e_get_rows) {
        if ((m.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(m.tok_embd_ids->buffer)) &&
            m.tok_embd_ids->data != nullptr) {
            tok_ids_ptr = static_cast<const int32_t*>(m.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(m.M);
            if (!read_tensor_to_host(m.tok_embd_ids, ctx.host_tok_ids_buf.data(), m.M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            tok_ids_ptr = ctx.host_tok_ids_buf.data();
        }
        ctx.stats.fused_get_rows_hits++;
    } else {
        const size_t elems = static_cast<size_t>(m.M) * m.hidden_size;
        ctx.host_bf16_in.resize(elems);
        if (m.has_fused_e_get_rows && m.tok_embd_weight != nullptr && m.tok_embd_ids != nullptr) {
            // Device-side tok_embd fallback: fetch ids & rows via host F32
            ctx.host_tok_ids_buf.resize(m.M);
            if (!read_tensor_to_host(m.tok_embd_ids, ctx.host_tok_ids_buf.data(), m.M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            auto* eb = find_buffer(m.tok_embd_weight->buffer);
            if (!eb || !map_ggml_embd_type(m.tok_embd_weight->type, embd_gt)) return GGML_STATUS_FAILED;
            const size_t row_nb = static_cast<size_t>(m.tok_embd_weight->nb[1]);
            const uint64_t e_boff = eb->offset_of(m.tok_embd_weight);
            std::vector<uint8_t> row_raw(row_nb);
            for (uint32_t r = 0; r < m.M; ++r) {
                int32_t tid = ctx.host_tok_ids_buf[r];
                uint16_t* dst_r = ctx.host_bf16_in.data() + static_cast<size_t>(r) * m.hidden_size;
                if (tid < 0 || static_cast<int64_t>(tid) >= m.tok_embd_weight->ne[1]) {
                    std::memset(dst_r, 0, m.hidden_size * sizeof(uint16_t));
                    continue;
                }
                eb->read_raw(e_boff + static_cast<uint64_t>(tid) * row_nb, row_raw.data(), row_nb);
                dequantize_raw_to_bf16(row_raw.data(), m.hidden_size, embd_gt, dst_r, m.tok_embd_scale);
            }
        } else {
            ctx.host_f32_in.resize(elems);
            if (!read_tensor_to_host(m.e_input, ctx.host_f32_in.data(), elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), elems);
        }
    }

    // Prepare h_in [M, H] BF16 (device-resident h_nextn_src gather OR Host mtp_h_input!)
    {
        const size_t elems = static_cast<size_t>(m.M) * m.hidden_size;
        ctx.host_bf16_h_in.resize(elems);
        if (m.has_dev_h_get_rows && m.h_nextn_src != nullptr && m.h_rows_ids != nullptr) {
            ctx.host_h_rows_buf.resize(m.M);
            if (!read_tensor_to_host(m.h_rows_ids, ctx.host_h_rows_buf.data(), m.M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            const uint64_t max_rows = static_cast<uint64_t>(m.h_nextn_src->ne[1]);
            const uint64_t row_stride_b = static_cast<uint64_t>(m.h_nextn_src->nb[1]);
            const size_t row_f32_bytes = static_cast<size_t>(m.hidden_size) * sizeof(float);
            auto* hbuf = (m.h_nextn_src->buffer && !ggml_backend_buffer_is_host(m.h_nextn_src->buffer))
                             ? find_buffer(m.h_nextn_src->buffer)
                             : nullptr;
            if (hbuf) {
                const uint64_t base_off = hbuf->offset_of(m.h_nextn_src);
                const uint8_t* hmap = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(hbuf->ion.map()) : nullptr;
                if (hmap) {
                    for (uint32_t r = 0; r < m.M; ++r) {
                        const int32_t sr = ctx.host_h_rows_buf[r];
                        uint16_t* dst_r = ctx.host_bf16_h_in.data() + static_cast<size_t>(r) * m.hidden_size;
                        if (sr < 0 || static_cast<uint64_t>(sr) >= max_rows) {
                            std::memset(dst_r, 0, m.hidden_size * sizeof(uint16_t));
                            continue;
                        }
                        const uint64_t soff = base_off + static_cast<uint64_t>(sr) * row_stride_b;
                        hbuf->ion.invalidate(soff, row_f32_bytes);
                        f32_to_bf16_range(reinterpret_cast<const float*>(hmap + soff), dst_r, m.hidden_size);
                    }
                } else {
                    ctx.host_f32_in.resize(m.hidden_size);
                    for (uint32_t r = 0; r < m.M; ++r) {
                        const int32_t sr = ctx.host_h_rows_buf[r];
                        uint16_t* dst_r = ctx.host_bf16_h_in.data() + static_cast<size_t>(r) * m.hidden_size;
                        if (sr < 0 || static_cast<uint64_t>(sr) >= max_rows) {
                            std::memset(dst_r, 0, m.hidden_size * sizeof(uint16_t));
                            continue;
                        }
                        hbuf->read_raw(base_off + static_cast<uint64_t>(sr) * row_stride_b,
                                       ctx.host_f32_in.data(), row_f32_bytes);
                        f32_to_bf16_range(ctx.host_f32_in.data(), dst_r, m.hidden_size);
                    }
                }
            } else if (m.h_nextn_src->data != nullptr) {
                const auto* base_p = static_cast<const uint8_t*>(m.h_nextn_src->data);
                for (uint32_t r = 0; r < m.M; ++r) {
                    const int32_t sr = ctx.host_h_rows_buf[r];
                    uint16_t* dst_r = ctx.host_bf16_h_in.data() + static_cast<size_t>(r) * m.hidden_size;
                    if (sr < 0 || static_cast<uint64_t>(sr) >= max_rows) {
                        std::memset(dst_r, 0, m.hidden_size * sizeof(uint16_t));
                        continue;
                    }
                    f32_to_bf16_range(reinterpret_cast<const float*>(base_p + static_cast<uint64_t>(sr) * row_stride_b),
                                      dst_r, m.hidden_size);
                }
            } else {
                return GGML_STATUS_FAILED;
            }
        } else {
            ctx.host_f32_in.resize(elems);
            if (!read_tensor_to_host(m.h_input, ctx.host_f32_in.data(), elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_h_in.data(), elems);
        }
    }

    // Ensure scratch ION buffers
    auto ensure_ion = [&](IonBuffer& buf, size_t need) {
        if (!buf.valid() || buf.size() < need) {
            buf = rt->alloc_ion(need);
            if (ctx.opt_mmap_ion) buf.map();
            buf.zero();
            rt->sync_all();
            if (&buf == &ctx.neuron_ion) ctx.gdn_wy_ion_addr = 0;
            if (&buf == &ctx.rope_mask_ion) ctx.last_mask_kv_bucket = 0;
        } else if (ctx.opt_mmap_ion && !buf.is_mapped()) {
            buf.map();
        }
    };

    const detail::AttentionMask mask_view(ctx.host_kidxs_buf.data(),
                                          has_kq_mask ? ctx.host_mask_f16.data() : nullptr,
                                          has_kv_rows ? ctx.host_kv_rows_buf.data() : nullptr,
                                          max_seq, mask_cols, m.M, kv_rows_slices);
    auto compute_max_active_kv = [&](uint32_t start, uint32_t count) {
        return mask_view.last(count, [&](uint32_t i) { return start + i; });
    };
    auto fill_mask_rows = [&](uint32_t start, uint32_t count, uint32_t bucket, float* out) {
        for (uint32_t i = 0; i < count; ++i) mask_view.fill(start + i, bucket, out + size_t(i) * bucket);
    };

    // Build helper for a single-launch MTP plan
    auto build_mtp_plan = [&](uint32_t cur_M, uint32_t kv_bucket, bool fuse_lm_head,
                              const std::vector<KvWriteRun>& runs) -> CachedMtpPlan {
        MtpNeuronLayout mnl = plan_mtp_neuron_layout(
            cur_M, m.hidden_size, l.ffn_size, l.n_heads, l.n_kv_heads, l.head_dim, l.attn_output_gate);
        const uint32_t rotary_dim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;
        RopeMaskLayout rlayout = plan_rope_mask_layout(cur_M, rotary_dim, kv_bucket);

        MtpGraphConfig gcfg;
        gcfg.prologue.M = cur_M;
        gcfg.prologue.hidden_size = m.hidden_size;
        gcfg.prologue.enorm_eps = m.enorm_eps;
        gcfg.prologue.hnorm_eps = m.hnorm_eps;
        gcfg.prologue.eh_is_bf16 = eh_is_bf16;
        gcfg.prologue.eh_bits = eh_meta.weight_bits;
        gcfg.prologue.eh_group_size = eh_meta.group_size;
        gcfg.prologue.eh_sym_zp = eh_meta.sym_zp_bf16;
        gcfg.prologue.has_eh_bias = (m.eh_proj_b != nullptr);
        gcfg.prologue.tag_act = kTagActNeuron;
        gcfg.prologue.offset_e_in = mnl.e_in;
        gcfg.prologue.offset_h_in = mnl.h_in;
        gcfg.prologue.offset_eh_concat = mnl.eh_concat;
        gcfg.prologue.offset_hidden_out = mnl.layer_neuron.hidden;
        gcfg.prologue.tag_weights = kTagLayerWeights;
        gcfg.prologue.offset_enorm_w = wbuf0->offset_of(m.enorm_w);
        gcfg.prologue.offset_hnorm_w = wbuf0->offset_of(m.hnorm_w);
        gcfg.prologue.offset_eh_w = eh_w_off;
        gcfg.prologue.offset_eh_q = eh_q_off;
        if (m.eh_proj_b) gcfg.prologue.offset_eh_b = wbuf0->offset_of(m.eh_proj_b);

        LayerQuantSpec qs;
        LayerWeightOffsets woff;
        woff.attn_norm_w = wbuf0->offset_of(l.attn_norm_w);
        woff.ffn_norm_w = wbuf0->offset_of(l.ffn_norm_w);
        auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq, uint32_t& bits, uint16_t& sym_zp) {
            BufferContext* tb = nullptr;
            RepackedTensorInfo mi;
            if (!resolve_weight_meta(t, tb, mi)) {
                throw std::runtime_error("cv84x6-ggml-mtp: missing repacked weight meta");
            }
            ow = mi.w_offset;
            oq = mi.q_offset;
            bits = mi.weight_bits;
            sym_zp = mi.sym_zp_bf16;
            qs.group_size = mi.group_size;
        };
        bind_q(l.wq, woff.q_w, woff.q_q, qs.q_bits, qs.q_sym_zp);
        bind_q(l.wk, woff.k_w, woff.k_q, qs.k_bits, qs.k_sym_zp);
        bind_q(l.wv, woff.v_w, woff.v_q, qs.v_bits, qs.v_sym_zp);
        bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits, qs.o_sym_zp);
        if (l.is_moe) {
            // The two embedding inputs and the concat workspace are dead
            // after the prologue barrier. Reuse these bytes for expert work.
            draft.M = cur_M;
            const auto& nl = mnl.layer_neuron;
            auto scratch = plan_moe_scratch_layout(cur_M, m.hidden_size, l.moe.ffn_exp_size,
                                                   l.moe.top_k, l.moe.ffn_shexp_size);
            gcfg.is_moe = true;
            auto& router = gcfg.router;
            router = make_router_topk(draft, *aux, 0, nl);
            router.M = cur_M;
            router.tag_scratch = kTagActNeuron;
            router.offset_router_scores = nl.total_bytes + scratch.total_bytes;
            router.offset_top_idx_eu = nl.total_bytes + scratch.packed_in;
            router.offset_top_w_eu = router.offset_router_scores +
                align_up_sz(size_t(cur_M) * l.moe.n_experts * sizeof(float), 64);
            router.emit_end_barrier = true;
            mnl.total_bytes = std::max<uint64_t>(mnl.total_bytes,
                router.offset_top_w_eu + align_up_sz(size_t(cur_M) * l.moe.top_k * kEuBytes, 64));
            gcfg.experts = make_gather_ffn(draft, 0, experts, nl, scratch, router, 512, true);
        } else {
            bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits, qs.gate_sym_zp);
            bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits, qs.up_sym_zp);
            bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits, qs.down_sym_zp);
        }
        if (l.q_norm_w) woff.q_norm_w = wbuf0->offset_of(l.q_norm_w);
        if (l.k_norm_w) woff.k_norm_w = wbuf0->offset_of(l.k_norm_w);
        if (l.wq_b) woff.q_b = wbuf0->offset_of(l.wq_b);
        if (l.wk_b) woff.k_b = wbuf0->offset_of(l.wk_b);
        if (l.wv_b) woff.v_b = wbuf0->offset_of(l.wv_b);
        if (l.wo_b) woff.o_b = wbuf0->offset_of(l.wo_b);

        auto& lc = gcfg.layer;
        lc.M = cur_M;
        lc.kv_bucket = kv_bucket;
        lc.max_seq = max_seq;
        lc.hidden_size = m.hidden_size;
        lc.ffn_size = l.ffn_size;
        lc.n_heads = l.n_heads;
        lc.n_kv_heads = l.n_kv_heads;
        lc.head_dim = l.head_dim;
        lc.rotary_dim = rotary_dim;
        lc.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
        lc.attn_scale = l.attn_scale;
        lc.rms_eps = l.attn_norm_eps;
        lc.has_qk_norm = (l.q_norm_w != nullptr);
        lc.has_full_qk_norm = l.has_full_qk_norm;
        lc.has_q_bias = (l.wq_b != nullptr);
        lc.has_k_bias = (l.wk_b != nullptr);
        lc.has_v_bias = (l.wv_b != nullptr);
        lc.has_o_bias = (l.wo_b != nullptr);
        lc.attn_output_gate = l.attn_output_gate;
        lc.fa_kv_write_runs = runs;
        lc.use_multi_proj = ctx.opt_multi_proj;
        lc.use_fused_swiglu = ctx.opt_fused_swiglu;
        lc.use_fused_res_norm = ctx.opt_fused_res_norm;
        lc.use_k_outer_resident_y = ctx.opt_k_outer;
        lc.quant = qs;
        lc.neuron = mnl.layer_neuron;
        lc.rope_mask = rlayout;
        lc.weights = woff;
        lc.kv_k_layer_offset = kv_buf->offset_of(l.k_cache);
        lc.kv_v_layer_offset = kv_buf->offset_of(l.v_cache);

        gcfg.shared_head_norm_eps = m.shared_head_norm_eps;
        gcfg.tag_head_weights = kTagHeadWeights;
        gcfg.offset_shared_head_norm_w = head_wbuf->offset_of(m.shared_head_norm_w);

        gcfg.fuse_lm_head = fuse_lm_head && m.has_lm_head;
        if (gcfg.fuse_lm_head) {
            gcfg.lm_head_vocab = m.draft_vocab_size;
            gcfg.lm_head_is_bf16 = lm_is_bf16;
            gcfg.lm_head_bits = lm_meta.weight_bits;
            gcfg.lm_head_group_size = lm_meta.group_size;
            gcfg.lm_head_sym_zp = lm_meta.sym_zp_bf16;
            gcfg.has_lm_head_bias = (m.lm_head_b != nullptr);
            gcfg.offset_lm_head_w = lm_w_off;
            gcfg.offset_lm_head_q = lm_q_off;
            if (m.lm_head_b) gcfg.offset_lm_head_b = head_wbuf->offset_of(m.lm_head_b);
            gcfg.tag_logits = kTagLogitsOut;
            gcfg.offset_logits = 0;
        }

        MultiCoreCmdBuffer cmd = jit_mtp_graph_4core(gcfg, rt->num_cores(), rt->core_start());
        CachedMtpPlan plan;
        plan.cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        plan.neuron_layout = mnl;
        plan.rope_layout = rlayout;
        plan.chunk_M = cur_M;
        plan.kv_bucket = kv_bucket;
        plan.includes_lm_head = gcfg.fuse_lm_head;
        if (l.is_moe) {
            plan.score_offset = gcfg.router.offset_router_scores;
            plan.score_bytes = gcfg.router.offset_top_w_eu - plan.score_offset;
            plan.guard_bytes = mnl.total_bytes - plan.score_offset;
        }
        return plan;
    };

    // Invalidate prior pending logits
    if (ctx.pending_head_unconsumed) {
        ctx.stats.lazy_head_skipped++;
        ctx.pending_head_unconsumed = false;
    }
    ctx.pending_logits_gen++;
    ctx.last_mask_kv_bucket = 0;

    // Collect full-sequence h_nextn BF16 rows across chunks (for M=1, directly from neuron_ion!)
    // Limit the unrolled expert command size while amortizing large input projections.
    const uint32_t routed_rows = env_flag("CV84X6_MTP_SMALL_CHUNK") ? 8u : 32u;
    const uint32_t chunk_cap = std::min(m.M, l.is_moe ? routed_rows : 256u);
    const bool single_launch_draft = (m.M <= 8u && m.has_lm_head && outids_identity);
    std::vector<uint16_t> collected_norm_bf16;
    if (!single_launch_draft) {
        collected_norm_bf16.assign(static_cast<size_t>(m.M) * m.hidden_size, 0);
    }

    bool fused_lm_ran = false;
    double mtp_npu_us_acc = 0.0;
    MtpNeuronLayout last_nl{};

    for (uint32_t c0 = 0; c0 < m.M; c0 += chunk_cap) {
        const uint32_t cur_M = std::min(chunk_cap, m.M - c0);
        const auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
            return ctx.host_kidxs_buf[c0 + i];
        });
        const bool single_contiguous = (runs.size() == 1u);
        const uint32_t max_active_col = compute_max_active_kv(c0, cur_M);
        const uint32_t kv_bucket = choose_kv_bucket(max_active_col + 1u, max_seq, cur_M > 16u && !l.is_moe);
        const bool fuse_lm_here = (c0 == 0u && cur_M == m.M && single_launch_draft);

        uint64_t plan_key = m.structural_hash ^
                            (static_cast<uint64_t>(cur_M) << 32) ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(fuse_lm_here ? 1u : 0u) << 48);
        if (!single_contiguous) {
            plan_key ^= 0x52554E53ULL;
            for (const auto& r : runs) {
                // Run order matters when a slot is reclaimed or the
                // circular cache wraps during a mixed chunk.
                plan_key = (plan_key ^ (uint64_t(r.tok_start) << 32) ^ r.tok_len) * 0x94d049bb133111ebULL;
                plan_key = (plan_key ^ r.cell_offset) * 0xbf58476d1ce4e5b9ULL;
            }
        }

        CachedMtpPlan* plan = nullptr;
        if (single_contiguous && (cur_M == 1u || cur_M == chunk_cap)) {
            auto it = ctx.mtp_plans.find(plan_key);
            if (it != ctx.mtp_plans.end()) {
                plan = &it->second;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                if (ctx.mtp_plans.size() >= BackendContext::kMaxMtpPlans && !ctx.mtp_lru.empty()) {
                    uint64_t ev = ctx.mtp_lru.front();
                    ctx.mtp_lru.pop_front();
                    ctx.mtp_plans.erase(ev);
                }
                std::vector<KvWriteRun> empty_runs;
                auto ins = ctx.mtp_plans.emplace(
                    plan_key, build_mtp_plan(cur_M, kv_bucket, fuse_lm_here, empty_runs));
                ctx.mtp_lru.push_back(plan_key);
                plan = &ins.first->second;
            }
        } else {
            if (ctx.tail_mtp_key == plan_key && plan_key != 0 && ctx.tail_mtp_plan.chunk_M == cur_M) {
                plan = &ctx.tail_mtp_plan;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                std::vector<KvWriteRun> pass_runs = single_contiguous ? std::vector<KvWriteRun>{} : runs;
                ctx.tail_mtp_plan = build_mtp_plan(cur_M, kv_bucket, fuse_lm_here, pass_runs);
                ctx.tail_mtp_key = plan_key;
                plan = &ctx.tail_mtp_plan;
            }
        }
        last_nl = plan->neuron_layout;

        ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        if (plan->includes_lm_head) {
            ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_M) * m.draft_vocab_size * sizeof(uint16_t));
        }

        // Upload e_in & h_in into mapped neuron_ion
        const size_t chunk_bytes = static_cast<size_t>(cur_M) * m.hidden_size * sizeof(uint16_t);
        uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (m_neu) {
            auto* dst_e = reinterpret_cast<uint16_t*>(m_neu + plan->neuron_layout.e_in);
            if (use_fused_e_get_rows) {
                dequant_embd_rows_to_bf16(m.tok_embd_weight, embd_gt, tok_ids_ptr + c0, cur_M,
                                          m.hidden_size, m.tok_embd_scale, dst_e);
            } else {
                std::memcpy(dst_e, ctx.host_bf16_in.data() + static_cast<size_t>(c0) * m.hidden_size, chunk_bytes);
            }
            ctx.neuron_ion.flush(plan->neuron_layout.e_in, chunk_bytes);

            std::memcpy(m_neu + plan->neuron_layout.h_in,
                        ctx.host_bf16_h_in.data() + static_cast<size_t>(c0) * m.hidden_size, chunk_bytes);
            ctx.neuron_ion.flush(plan->neuron_layout.h_in, chunk_bytes);
        } else {
            if (use_fused_e_get_rows) {
                ctx.host_bf16_in.resize(static_cast<size_t>(cur_M) * m.hidden_size);
                dequant_embd_rows_to_bf16(m.tok_embd_weight, embd_gt, tok_ids_ptr + c0, cur_M,
                                          m.hidden_size, m.tok_embd_scale, ctx.host_bf16_in.data());
                ctx.neuron_ion.upload(ctx.host_bf16_in.data(), chunk_bytes, plan->neuron_layout.e_in);
            } else {
                ctx.neuron_ion.upload(ctx.host_bf16_in.data() + static_cast<size_t>(c0) * m.hidden_size,
                                      chunk_bytes, plan->neuron_layout.e_in);
            }
            ctx.neuron_ion.upload(ctx.host_bf16_h_in.data() + static_cast<size_t>(c0) * m.hidden_size,
                                  chunk_bytes, plan->neuron_layout.h_in);
        }

        // Fill RoPE + Attention mask
        std::vector<int32_t> chunk_pos;
        const int32_t* chunk_pos_ptr = nullptr;
        if (!mrope_used) {
            chunk_pos_ptr = ctx.host_pos_buf.data() + c0;
        } else {
            chunk_pos.resize(4u * cur_M);
            for (uint32_t ax = 0; ax < 4u; ++ax) {
                std::memcpy(chunk_pos.data() + ax * cur_M,
                            ctx.host_pos_buf.data() + ax * m.M + c0, cur_M * sizeof(int32_t));
            }
            chunk_pos_ptr = chunk_pos.data();
        }
        auto fill_rope_mask = [&](uint8_t* base_p) {
            auto* cos_p = reinterpret_cast<float*>(base_p + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(base_p + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(base_p + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.mtp_rope_table, chunk_pos_ptr, cur_M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(l.rope, chunk_pos_ptr, freq_factors_ptr, cur_M, l.head_dim, cos_p, sin_p);
            }
            fill_mask_rows(c0, cur_M, kv_bucket, mask_p);
        };
        uint8_t* m_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (m_rope) {
            fill_rope_mask(m_rope);
            ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
        } else {
            ctx.host_rope_buf.resize(plan->rope_layout.total_bytes);
            fill_rope_mask(ctx.host_rope_buf.data());
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
        }

        // Launch 1 SINGLE 4-core MULTI_FULLNET for the entire MTP step!
        const uint64_t kv_write_shift =
            single_contiguous ? (runs[0].cell_offset * l.head_dim * 2ULL) : 0ULL;
        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
        req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
        req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        req.inputs.push_back({head_wbuf->base_addr, make_tagged_addr(kTagHeadWeights, 0), 0});
        if (aux) {
            req.inputs.push_back({aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
        }
        if (plan->includes_lm_head) {
            req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            fused_lm_ran = true;
        }
        plan->cmd.fill_request(req);

        auto tp_npu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
        if (prof) mtp_npu_us_acc += us_since(tp_npu);
        if (l.is_moe) {
            draft.M = cur_M;
            if (m_neu) {
                ctx.neuron_ion.invalidate(plan->score_offset, plan->guard_bytes);
                check_route_guard(draft, reinterpret_cast<const float*>(m_neu + plan->score_offset),
                                  plan->score_bytes, plan->guard_bytes);
            } else {
                std::vector<float> guard(plan->guard_bytes / sizeof(float));
                ctx.neuron_ion.download(guard.data(), plan->guard_bytes, plan->score_offset);
                check_route_guard(draft, guard.data(), plan->score_bytes, plan->guard_bytes);
            }
        }

        if (!single_launch_draft) {
            const uint8_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
            if (m_out) {
                ctx.neuron_ion.invalidate(plan->neuron_layout.layer_neuron.norm, chunk_bytes);
                std::memcpy(collected_norm_bf16.data() + static_cast<size_t>(c0) * m.hidden_size,
                            m_out + plan->neuron_layout.layer_neuron.norm, chunk_bytes);
            } else {
                ctx.neuron_ion.download(collected_norm_bf16.data() + static_cast<size_t>(c0) * m.hidden_size,
                                        chunk_bytes, plan->neuron_layout.layer_neuron.norm);
            }
        }
    }

    // Materialize h_nextn_tensor (and optional h_nextn_dev) for autoregressive multi-step MTP!
    if (m.h_nextn_tensor != nullptr || m.h_nextn_dev != nullptr) {
        const size_t n_elems = static_cast<size_t>(m.M) * m.hidden_size;
        ctx.host_f32_hnextn.resize(n_elems);
        if (single_launch_draft) {
            const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
            if (m_neu) {
                ctx.neuron_ion.invalidate(last_nl.layer_neuron.norm, n_elems * sizeof(uint16_t));
                bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(m_neu + last_nl.layer_neuron.norm),
                                ctx.host_f32_hnextn.data(), n_elems);
            } else {
                ctx.host_bf16_out.resize(n_elems);
                ctx.neuron_ion.download(ctx.host_bf16_out.data(), n_elems * sizeof(uint16_t),
                                        last_nl.layer_neuron.norm);
                bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_hnextn.data(), n_elems);
            }
        } else {
            bf16_to_f32_vec(collected_norm_bf16.data(), ctx.host_f32_hnextn.data(), n_elems);
        }
        if (m.h_nextn_tensor != nullptr) {
            write_tensor_from_host(m.h_nextn_tensor, ctx.host_f32_hnextn.data(),
                                   n_elems * sizeof(float), /*keep_shadow=*/true);
        }
        if (m.h_nextn_dev != nullptr && m.h_nextn_dev_idxs != nullptr) {
            ctx.host_h_idxs_buf.resize(m.M);
            if (read_tensor_to_host(m.h_nextn_dev_idxs, ctx.host_h_idxs_buf.data(), m.M * sizeof(int64_t))) {
                auto* hbuf = m.h_nextn_dev->buffer ? find_buffer(m.h_nextn_dev->buffer) : nullptr;
                const uint64_t max_rows = static_cast<uint64_t>(m.h_nextn_dev->ne[1]);
                const uint64_t stride_b = static_cast<uint64_t>(m.h_nextn_dev->nb[1]);
                const size_t row_b = static_cast<size_t>(m.hidden_size) * sizeof(float);
                if (hbuf) {
                    const uint64_t boff = hbuf->offset_of(m.h_nextn_dev);
                    uint8_t* hmap = ctx.opt_mmap_ion ? static_cast<uint8_t*>(hbuf->ion.map()) : nullptr;
                    for (uint32_t r = 0; r < m.M; ++r) {
                        const int64_t dst_r = ctx.host_h_idxs_buf[r];
                        if (dst_r < 0 || static_cast<uint64_t>(dst_r) >= max_rows) continue;
                        const uint64_t doff = boff + static_cast<uint64_t>(dst_r) * stride_b;
                        if (hmap) {
                            std::memcpy(hmap + doff, ctx.host_f32_hnextn.data() + static_cast<size_t>(r) * m.hidden_size, row_b);
                            hbuf->ion.flush(doff, row_b);
                        } else {
                            hbuf->write_raw(doff, ctx.host_f32_hnextn.data() + static_cast<size_t>(r) * m.hidden_size, row_b);
                        }
                    }
                    std::lock_guard<std::mutex> lk(hbuf->mu);
                    hbuf->host_shadows.erase(boff);
                }
            }
        }
    }

    // If lm_head wasn't fused (e.g. catch-up prefill M > 8 with n_outputs == 1), run tiny lm_head on selected rows!
    if (m.has_lm_head && !fused_lm_ran && m.n_outputs > 0) {
        const uint32_t cur_o = m.n_outputs;
        const size_t in_bytes = static_cast<size_t>(cur_o) * m.hidden_size * sizeof(uint16_t);
        ensure_ion(ctx.neuron_ion, align_up_sz(in_bytes, 4096u));
        ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_o) * m.draft_vocab_size * sizeof(uint16_t));

        std::vector<uint16_t> sel_norm(static_cast<size_t>(cur_o) * m.hidden_size, 0);
        for (uint32_t oi = 0; oi < cur_o; ++oi) {
            const int32_t tok = m.inp_out_ids ? ctx.host_outids_buf[oi] : static_cast<int32_t>(oi);
            if (tok >= 0 && static_cast<uint32_t>(tok) < m.M) {
                std::memcpy(sel_norm.data() + static_cast<size_t>(oi) * m.hidden_size,
                            collected_norm_bf16.data() + static_cast<size_t>(tok) * m.hidden_size,
                            m.hidden_size * sizeof(uint16_t));
            }
        }
        ctx.neuron_ion.upload(sel_norm.data(), in_bytes, 0);

        const uint64_t mh_hash = m.structural_hash ^ 0x4D545048ULL ^ (static_cast<uint64_t>(cur_o) << 32);
        if (ctx.mtp_head_plan.M != cur_o || ctx.mtp_head_plan.weight_hash != mh_hash) {
            MultiCoreCmdBuffer hcmd(rt->num_cores(), rt->core_start());
            if (lm_is_bf16) {
                Bf16MatMulConfig bm;
                bm.M = cur_o;
                bm.K = m.hidden_size;
                bm.N = m.draft_vocab_size;
                bm.tag_input = kTagActNeuron;
                bm.offset_input = 0;
                bm.tag_output = kTagLogitsOut;
                bm.offset_output = 0;
                bm.tag_weight = kTagHeadWeights;
                bm.offset_weight = lm_w_off;
                bm.has_bias = (m.lm_head_b != nullptr);
                bm.tag_bias = kTagHeadWeights;
                if (m.lm_head_b) bm.offset_bias = head_wbuf->offset_of(m.lm_head_b);
                bm.emit_barriers = true;
                emit_bf16_matmul_4core(hcmd, bm);
            } else {
                Dq2MatMulConfig lm;
                lm.M = cur_o;
                lm.K = m.hidden_size;
                lm.N = m.draft_vocab_size;
                lm.group_size = lm_meta.group_size;
                lm.weight_bits = lm_meta.weight_bits;
                lm.sym_zp_bf16 = lm_meta.sym_zp_bf16;
                lm.tag_input = kTagActNeuron;
                lm.offset_input = 0;
                lm.tag_output = kTagLogitsOut;
                lm.offset_output = 0;
                lm.tag_weight = kTagHeadWeights;
                lm.offset_weight = lm_w_off;
                lm.tag_scale_zp = kTagHeadWeights;
                lm.offset_scale_zp = lm_q_off;
                lm.emit_barriers = true;
                emit_dq2_matmul_4core(hcmd, lm);
                if (m.lm_head_b) {
                    BiasAddConfig ba;
                    ba.M = cur_o;
                    ba.N = m.draft_vocab_size;
                    ba.tag_input = kTagLogitsOut;
                    ba.offset_input = 0;
                    ba.tag_bias = kTagHeadWeights;
                    ba.offset_bias = head_wbuf->offset_of(m.lm_head_b);
                    ba.tag_output = kTagLogitsOut;
                    ba.offset_output = 0;
                    ba.bias_role = PatchRole::None;
                    ba.emit_end_barrier = true;
                    emit_bias_add_4core(hcmd, ba);
                }
            }
            hcmd.finalize();
            ctx.mtp_head_plan.cmd = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);
            ctx.mtp_head_plan.M = cur_o;
            ctx.mtp_head_plan.hidden_size = m.hidden_size;
            ctx.mtp_head_plan.vocab_size = m.draft_vocab_size;
            ctx.mtp_head_plan.weight_hash = mh_hash;
        }

        MultiFullnetRequest hreq;
        hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        hreq.inputs.push_back({head_wbuf->base_addr, make_tagged_addr(kTagHeadWeights, 0), 0});
        hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        ctx.mtp_head_plan.cmd.fill_request(hreq);
        rt->launch_sync(hreq);
        ctx.stats.multi_fullnet_launches++;
        fused_lm_ran = true;
    }

    // Materialize logits / d2t / TopK backend sampling / Greedy backend sampling!
    if (m.has_lm_head && fused_lm_ran && m.n_outputs > 0) {
        const size_t draft_elems = static_cast<size_t>(m.n_outputs) * m.draft_vocab_size;
        const uint16_t* logits_bf16 = nullptr;
        const uint16_t* mapped_l = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(ctx.logits_ion.map()) : nullptr;
        if (mapped_l) {
            ctx.logits_ion.invalidate(0, draft_elems * sizeof(uint16_t));
            logits_bf16 = mapped_l;
        } else {
            ctx.host_bf16_out.resize(draft_elems);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), draft_elems * sizeof(uint16_t), 0);
            logits_bf16 = ctx.host_bf16_out.data();
        }

        if (!m.has_d2t && m.logits_tensor != nullptr && m.logits_tensor->buffer != nullptr) {
            if (auto* lb = find_buffer(m.logits_tensor->buffer)) {
                PendingLogitsEntry pe;
                pe.kind = PendingLogitsKind::ReadyIon;
                pe.backend_ctx = &ctx;
                pe.gen = ctx.pending_logits_gen;
                pe.n_outputs = m.n_outputs;
                pe.hidden_size = m.hidden_size;
                pe.vocab_size = m.draft_vocab_size;
                pe.structural_hash = m.structural_hash;
                const uint64_t loff = lb->offset_of(m.logits_tensor);
                std::lock_guard<std::mutex> lk(lb->mu);
                lb->host_shadows.erase(loff);
                lb->pending_logits[loff] = std::move(pe);
            }
        } else if (m.has_d2t && d2t_ptr != nullptr && m.logits_tensor != nullptr &&
                   m.topk_rows.empty() && m.sampled_rows.empty()) {
            const size_t full_elems = static_cast<size_t>(m.n_outputs) * m.full_vocab_size;
            ctx.host_f32_out.resize(full_elems);
            apply_d2t_scatter_bf16_to_f32(logits_bf16, d2t_ptr, m.n_outputs,
                                          m.draft_vocab_size, m.full_vocab_size,
                                          ctx.host_f32_out.data());
            write_tensor_from_host(m.logits_tensor, ctx.host_f32_out.data(),
                                   full_elems * sizeof(float), /*keep_shadow=*/true);
        }

        // TopK-only backend sampling (used by llama.cpp common_speculative_impl_draft_mtp!)
        if (!m.topk_rows.empty()) {
            std::vector<SampleCand> cands;
            std::vector<int32_t> cand_ids;
            std::vector<float> cand_logits;
            for (const auto& tk : m.topk_rows) {
                const uint32_t r = std::min(tk.row_idx, m.n_outputs - 1u);
                const uint16_t* row_p = logits_bf16 + static_cast<size_t>(r) * m.draft_vocab_size;
                const size_t k = static_cast<size_t>(std::max<int32_t>(1, tk.k));
                bf16_topk_neon(row_p, m.draft_vocab_size, k, cands);
                cand_ids.resize(cands.size());
                cand_logits.resize(cands.size());
                for (size_t i = 0; i < cands.size(); ++i) {
                    cand_ids[i] = cands[i].id;
                    cand_logits[i] = cands[i].logit;
                }
                if (m.has_d2t && d2t_ptr != nullptr) {
                    map_d2t_token_ids(cand_ids.data(), cand_ids.size(), d2t_ptr, m.draft_vocab_size);
                }
                if (tk.candidates_tensor != nullptr) {
                    write_tensor_from_host(tk.candidates_tensor, cand_ids.data(),
                                           cand_ids.size() * sizeof(int32_t), /*keep_shadow=*/true);
                }
                if (tk.logits_tensor != nullptr) {
                    write_tensor_from_host(tk.logits_tensor, cand_logits.data(),
                                           cand_logits.size() * sizeof(float), /*keep_shadow=*/true);
                }
                ctx.stats.backend_stoch_hits++;
            }
        }

        // Standalone greedy ARGMAX backend sampling (if attached)
        if (!m.sampled_rows.empty()) {
            for (const auto& sr : m.sampled_rows) {
                const uint32_t r = std::min(sr.row_idx, m.n_outputs - 1u);
                const uint16_t* row_p = logits_bf16 + static_cast<size_t>(r) * m.draft_vocab_size;
                uint32_t best = argmax_bf16_neon(row_p, m.draft_vocab_size);
                int32_t tok = static_cast<int32_t>(best);
                if (m.has_d2t && d2t_ptr != nullptr) {
                    map_d2t_token_ids(&tok, 1u, d2t_ptr, m.draft_vocab_size);
                }
                float max_l = (best < m.draft_vocab_size) ? bf16_to_f32(row_p[best]) : 0.0f;
                if (sr.is_temp0_greedy) {
                    if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
                    if (sr.logits_tensor) write_tensor_from_host(sr.logits_tensor, &max_l, sizeof(float), true);
                }
                if (sr.token_tensor) write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
                ctx.stats.backend_argmax_hits++;
            }
        }
    }

    if (prof) {
        const double tot_dt = us_since(tp_tot0);
        ctx.prof.mtp_calls++;
        if (m.M == 1u) {
            ctx.prof.mtp_draft_calls++;
            ctx.prof.mtp_draft_npu_us += mtp_npu_us_acc;
            ctx.prof.mtp_draft_total_us += tot_dt;
        } else {
            ctx.prof.mtp_catchup_total_us += tot_dt;
        }
    }
    ctx.stats.mtp_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

#endif // CV84X6_ENABLE_BMLIB

// O(1) cgraph structural match cache (eliminates per-token ~1,000-node reverse DAG traversal)
inline size_t cgraph_total_view_offset(const ggml_tensor* t) {
    size_t off = 0;
    int guard = 0;
    while (t != nullptr && guard++ < 8) {
        off += t->view_offs;
        t = t->view_src;
    }
    return off;
}

const CachedCgraphLlmEntry* lookup_cgraph_llm_cache(BackendContext& ctx,
                                                    ggml_cgraph* cgraph,
                                                    int n_nodes) {
    for (const auto& e : ctx.cgraph_llm_cache) {
        if (e.cgraph != cgraph || e.n_nodes != n_nodes) continue;
        bool ok = true;
        for (size_t p = 0; p < e.n_probes; ++p) {
            const ggml_tensor* t = ggml_graph_node(cgraph, e.probe_idx[p]);
            const size_t t_voff = cgraph_total_view_offset(t);
            const size_t s0_voff = (t && t->src[0]) ? cgraph_total_view_offset(t->src[0]) : 0;
            const size_t s1_voff = (t && t->src[1]) ? cgraph_total_view_offset(t->src[1]) : 0;
            const size_t s5_voff = (t && t->src[5]) ? cgraph_total_view_offset(t->src[5]) : 0;
            const int64_t s1_ne0 = (t && t->src[1]) ? t->src[1]->ne[0] : -1;
            const int32_t p1 = t ? op_param_i32(t, 1) : 0;
            const int32_t p2 = t ? op_param_i32(t, 2) : 0;
            if (t != e.probe_ptr[p] || t->data != e.probe_data[p] ||
                t->src[0] != e.probe_src0_ptr[p] || t->src[1] != e.probe_src1_ptr[p] ||
                t->op != e.probe_op[p] ||
                t->ne[0] != e.probe_ne0[p] || t->ne[1] != e.probe_ne1[p] ||
                t->ne[2] != e.probe_ne2[p] || t->ne[3] != e.probe_ne3[p] ||
                t_voff != e.probe_view_offs[p] ||
                s0_voff != e.probe_src0_view_offs[p] ||
                s1_voff != e.probe_src1_view_offs[p] ||
                s5_voff != e.probe_src5_view_offs[p] ||
                s1_ne0 != e.probe_src1_ne0[p] ||
                p1 != e.probe_op_param1[p] ||
                p2 != e.probe_op_param2[p]) {
                ok = false;
                break;
            }
        }
        if (ok) {
            ctx.stats.cgraph_cache_hits++;
            return &e;
        }
    }
    return nullptr;
}

const CachedCgraphLlmEntry& insert_cgraph_llm_cache(BackendContext& ctx,
                                                    ggml_cgraph* cgraph,
                                                    int n_nodes,
                                                    int prefix_end,
                                                    MatchedLlmGraph&& matched) {
    CachedCgraphLlmEntry e;
    e.cgraph = cgraph;
    e.n_nodes = n_nodes;
    e.prefix_end = prefix_end;
    e.matched = std::move(matched);
    auto add_probe = [&](int idx) {
        if (idx < 0 || idx >= n_nodes || e.n_probes >= CachedCgraphLlmEntry::kMaxProbes) return;
        for (size_t k = 0; k < e.n_probes; ++k) {
            if (e.probe_idx[k] == idx) return;
        }
        const ggml_tensor* t = ggml_graph_node(cgraph, idx);
        e.probe_idx[e.n_probes] = idx;
        e.probe_ptr[e.n_probes] = t;
        e.probe_data[e.n_probes] = t->data;
        e.probe_src0_ptr[e.n_probes] = t->src[0];
        e.probe_src1_ptr[e.n_probes] = t->src[1];
        e.probe_op[e.n_probes] = t->op;
        e.probe_ne0[e.n_probes] = t->ne[0];
        e.probe_ne1[e.n_probes] = t->ne[1];
        e.probe_ne2[e.n_probes] = t->ne[2];
        e.probe_ne3[e.n_probes] = t->ne[3];
        e.probe_view_offs[e.n_probes] = cgraph_total_view_offset(t);
        e.probe_src0_view_offs[e.n_probes] = t->src[0] ? cgraph_total_view_offset(t->src[0]) : 0;
        e.probe_src1_view_offs[e.n_probes] = t->src[1] ? cgraph_total_view_offset(t->src[1]) : 0;
        e.probe_src5_view_offs[e.n_probes] = t->src[5] ? cgraph_total_view_offset(t->src[5]) : 0;
        e.probe_src1_ne0[e.n_probes] = t->src[1] ? t->src[1]->ne[0] : -1;
        e.probe_op_param1[e.n_probes] = op_param_i32(t, 1);
        e.probe_op_param2[e.n_probes] = op_param_i32(t, 2);
        e.n_probes++;
    };
    add_probe(0);
    if (prefix_end > 0) add_probe(prefix_end - 1);
    add_probe(n_nodes - 1);
    add_probe(e.matched.h_nextn_write_idx);
    if (e.matched.last_node_idx >= 0) add_probe(e.matched.last_node_idx);
    // Probe first FA, GDN, SSM_CONV, FILL, state CPY, and non-embedding GET_ROWS nodes so
    // rs_head/rs_zero/rs_in_place/n_streams changes NEVER alias across slots!
    bool got_fa = false, got_gdn = false, got_conv = false, got_fill = false, got_cpy = false, got_rs_gr = false;
    for (int i = 0; i < n_nodes && !(got_fa && got_gdn && got_conv && got_fill && got_cpy && got_rs_gr); ++i) {
        const ggml_tensor* t = ggml_graph_node(cgraph, i);
        if (!got_fa && t->op == GGML_OP_FLASH_ATTN_EXT) { add_probe(i); got_fa = true; }
        else if (!got_gdn && t->op == GGML_OP_GATED_DELTA_NET) { add_probe(i); got_gdn = true; }
        else if (!got_conv && t->op == GGML_OP_SSM_CONV) { add_probe(i); got_conv = true; }
        else if (!got_fill && t->op == GGML_OP_FILL) { add_probe(i); got_fill = true; }
        else if (!got_cpy && t->op == GGML_OP_CPY) { add_probe(i); got_cpy = true; }
        else if (!got_rs_gr && t->op == GGML_OP_GET_ROWS &&
                 t->src[0] != e.matched.tok_embd_weight &&
                 t->src[0] != e.matched.ple_table_w &&
                 t->src[0] != e.matched.gated_ple_tok_embd_w) {
            add_probe(i);
            got_rs_gr = true;
        }
    }
    // Probe all trailing sampling nodes (both single-row sampling_tail and multi-row sampled_rows)
    if (e.matched.sampling_tail.valid || !e.matched.sampled_rows.empty()) {
        for (int i = n_nodes - 1; i >= 0 && e.n_probes < CachedCgraphLlmEntry::kMaxProbes; --i) {
            const ggml_tensor* t = ggml_graph_node(cgraph, i);
            if (t == e.matched.logits_tensor) break;
            if (t->op == GGML_OP_ARGMAX || t->op == GGML_OP_VIEW || t->op == GGML_OP_GET_ROWS) {
                add_probe(i);
            }
        }
    }
    // Evenly sample interior nodes across the graph for O(1) structural guard
    for (int s = 1; s <= 8; ++s) {
        add_probe((n_nodes * s) / 9);
    }
    if (ctx.cgraph_llm_cache.size() >= BackendContext::kMaxCgraphCache) {
        ctx.cgraph_llm_cache.erase(ctx.cgraph_llm_cache.begin());
    }
    ctx.cgraph_llm_cache.push_back(std::move(e));
    return ctx.cgraph_llm_cache.back();
}

const CachedCgraphMtpEntry* lookup_cgraph_mtp_cache(BackendContext& ctx,
                                                    ggml_cgraph* cgraph,
                                                    int n_nodes) {
    for (const auto& e : ctx.cgraph_mtp_cache) {
        if (e.cgraph != cgraph || e.n_nodes != n_nodes) continue;
        bool ok = true;
        for (size_t p = 0; p < e.n_probes; ++p) {
            const ggml_tensor* t = ggml_graph_node(cgraph, e.probe_idx[p]);
            if (t != e.probe_ptr[p] || t->op != e.probe_op[p] ||
                t->ne[0] != e.probe_ne0[p] || t->ne[1] != e.probe_ne1[p] ||
                cgraph_total_view_offset(t) != e.probe_view_offs[p]) {
                ok = false;
                break;
            }
        }
        if (ok) {
            ctx.stats.cgraph_cache_hits++;
            return &e;
        }
    }
    return nullptr;
}

const CachedCgraphMtpEntry& insert_cgraph_mtp_cache(BackendContext& ctx,
                                                    ggml_cgraph* cgraph,
                                                    int n_nodes,
                                                    int prefix_end,
                                                    MatchedMtpGraph&& matched) {
    CachedCgraphMtpEntry e;
    e.cgraph = cgraph;
    e.n_nodes = n_nodes;
    e.prefix_end = prefix_end;
    e.matched = std::move(matched);
    auto add_probe = [&](int idx) {
        if (idx < 0 || idx >= n_nodes || e.n_probes >= CachedCgraphMtpEntry::kMaxProbes) return;
        for (size_t k = 0; k < e.n_probes; ++k) {
            if (e.probe_idx[k] == idx) return;
        }
        const ggml_tensor* t = ggml_graph_node(cgraph, idx);
        e.probe_idx[e.n_probes] = idx;
        e.probe_ptr[e.n_probes] = t;
        e.probe_op[e.n_probes] = t->op;
        e.probe_ne0[e.n_probes] = t->ne[0];
        e.probe_ne1[e.n_probes] = t->ne[1];
        e.probe_view_offs[e.n_probes] = cgraph_total_view_offset(t);
        e.n_probes++;
    };
    add_probe(0);
    add_probe(n_nodes - 1);
    if (e.matched.last_node_idx >= 0) add_probe(e.matched.last_node_idx);
    for (int i = 0; i < n_nodes && e.n_probes < CachedCgraphMtpEntry::kMaxProbes; ++i) {
        const ggml_tensor* t = ggml_graph_node(cgraph, i);
        if (t->op == GGML_OP_CONCAT || t->op == GGML_OP_FLASH_ATTN_EXT ||
            t->op == GGML_OP_TOP_K || t->op == GGML_OP_SET_ROWS) {
            add_probe(i);
        }
    }
    for (int s = 1; s <= 6; ++s) {
        add_probe((n_nodes * s) / 7);
    }
    if (ctx.cgraph_mtp_cache.size() >= BackendContext::kMaxCgraphCache) {
        ctx.cgraph_mtp_cache.erase(ctx.cgraph_mtp_cache.begin());
    }
    ctx.cgraph_mtp_cache.push_back(std::move(e));
    return ctx.cgraph_mtp_cache.back();
}

// ============================================================================
// ggml_backend_i implementation
// ============================================================================

#ifdef CV84X6_ENABLE_BMLIB
struct HostSamplerRows {
    struct Selected {
        std::vector<int32_t> ids;
        std::vector<float> values;
    };
    detail::SamplingPrefix plan;
    std::vector<Selected> selected;

    // Only read the mapped device result when its owner, generation and
    // shape still match. A deferred output head uses the ordinary reader.
    static const uint16_t* mapped_logits(BackendContext& ctx, const ggml_tensor* logits) {
        if (!ctx.opt_mmap_ion || !logits->buffer || ggml_is_empty(logits) ||
            env_flag("CV84X6_NO_BIAS_SHORTLIST")) return nullptr;
        auto* buf = find_buffer(logits->buffer);
        if (!buf) return nullptr;
        const uint64_t off = buf->offset_of(logits);
        {
            std::lock_guard<std::mutex> lock(buf->mu);
            const auto it = buf->pending_logits.find(off);
            if (it == buf->pending_logits.end()) return nullptr;
            const auto& entry = it->second;
            if (entry.backend_ctx != &ctx || entry.gen != ctx.pending_logits_gen ||
                entry.kind != PendingLogitsKind::ReadyIon || entry.n_outputs != logits->ne[1] ||
                entry.vocab_size != logits->ne[0]) return nullptr;
        }
        auto* base = static_cast<const uint16_t*>(ctx.logits_ion.map());
        if (base) ctx.logits_ion.invalidate(0, ggml_nelements(logits) * sizeof(uint16_t));
        return base;
    }

    bool prepare(BackendContext& ctx, ggml_cgraph* graph, int first, const ggml_tensor* logits) {
        plan = detail::SamplingPrefix::match(graph, first, logits);
        if (plan.rows.empty()) return false;
        const size_t width = logits->ne[0];
        const bool sparse = std::all_of(plan.rows.begin(), plan.rows.end(), [](const auto& row) {
            return ggml_nelements(row.ids) <= 64;
        });
        const auto* mapped = sparse ? mapped_logits(ctx, logits) : nullptr;
        std::vector<float> source, scores;
        if (!mapped && !ggml_is_empty(logits)) {
            source.resize(ggml_nelements(logits));
            if (!read_tensor_to_host(logits, source.data(), source.size() * sizeof(float))) return false;
        }
        std::vector<int32_t> order;
        std::vector<SampleCand> best;
        selected.reserve(plan.rows.size());
        for (const auto& row : plan.rows) {
            const size_t count = ggml_nelements(row.ids);
            const size_t k = row.top->ne[0];
            std::vector<float> bias(count);
            std::vector<int32_t> ids(count);
            if (!read_tensor_to_host(row.bias, bias.data(), count * sizeof(float)) ||
                !read_tensor_to_host(row.ids, ids.data(), count * sizeof(int32_t))) return false;
            const bool pad = row.index == static_cast<size_t>(logits->ne[1]);
            auto& out = selected.emplace_back();
            if (mapped || (sparse && pad)) {
                const size_t prefix = std::min(width, k + count);
                const auto* src = pad ? nullptr : mapped + row.index * width;
                order.resize(prefix);
                if (src) {
                    if (!bf16_topk_neon<true>(src, width, prefix, best)) return false;
                    for (size_t i = 0; i < prefix; ++i) order[i] = best[i].id;
                } else {
                    std::iota(order.begin(), order.end(), 0);
                }
                auto read = [src](int32_t id) { return src ? bf16_to_f32(src[id]) : 0.0f; };
                if (!detail::SamplingPrefix::merge(width, k, order, bias.data(), ids.data(),
                                                   count, read, out.ids, out.values)) return false;
                if (src) ++ctx.stats.bias_mapped_rows;
            } else {
                const float* src = pad ? nullptr : source.data() + row.index * width;
                if (!detail::SamplingPrefix::select(src, width, k, bias.data(), ids.data(),
                                                    count, order, out.values, scores)) return false;
                out.ids.assign(order.begin(), order.end());
            }
        }
        return true;
    }
};
#endif

#include "ggml_backend_sd_exec.inl"

const char* cv84x6_backend_get_name(ggml_backend_t backend) {
    (void)backend;
    return "CV84X6";
}

void cv84x6_backend_free(ggml_backend_t backend) {
    auto* ctx = static_cast<BackendContext*>(backend->context);
    sd_exec::release_state(ctx, ctx->print_stats);
    delete ctx;
    delete backend;
}

void cv84x6_backend_synchronize(ggml_backend_t backend) {
    (void)backend;
}

ggml_status cv84x6_backend_graph_compute(ggml_backend_t backend, ggml_cgraph* cgraph) try {
    auto* ctx = static_cast<BackendContext*>(backend->context);
    ctx->stats.graph_calls++;

    const int n_nodes = cgraph ? ggml_graph_n_nodes(cgraph) : 0;
    if (n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

#ifdef CV84X6_ENABLE_BMLIB
    // Both caches validate their probes. Skip the full MTP DAG search on
    // repeated ordinary decode graphs, preserving MTP priority on misses.
    const CachedCgraphMtpEntry* mcached = lookup_cgraph_mtp_cache(*ctx, cgraph, n_nodes);
    const CachedCgraphLlmEntry* cached = mcached ? nullptr : lookup_cgraph_llm_cache(*ctx, cgraph, n_nodes);

    // 0a. Fast-reject Enc-Dec Decoder / Cross-KV / 1D Conv Stem before heavy O(N^2) Vision segment scans.
    // All three topologies are structurally disjoint from LLM, MTP, and 2D ViT graphs, and reject non-matches in <1 us.
    if (!mcached && !cached) {
        MatchedEncDecDecoderGraph dec;
        if (match_encdec_decoder_graph(cgraph, dec)) {
            try {
                auto st = execute_matched_encdec_decoder(*ctx, dec);
                if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused enc-dec decoder error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
        MatchedCrossKvGraph cross;
        if (match_cross_kv_graph(cgraph, cross)) {
            try {
                auto st = execute_matched_cross_kv(*ctx, cross);
                if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused cross-kv error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
        MatchedConv1dStemGraph conv;
        if (match_conv1d_stem_graph(cgraph, conv)) {
            try {
                auto st = execute_matched_conv1d_stem(*ctx, conv);
                if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused conv1d stem error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }

    // 0. Try Pure-DAG MTP (LLM_GRAPH_TYPE_DECODER_MTP) Single-Launch 4-Core Super-Fusion FIRST!
    {
        if (!mcached && !cached) {
            MatchedMtpGraph mtp;
            if (match_mtp_graph(cgraph, mtp)) {
                int prefix_end = 0;
                if (!mtp.has_fused_e_get_rows && mtp.e_input && mtp.e_input->op != GGML_OP_NONE) {
                    for (int i = 0; i < n_nodes; ++i) {
                        if (ggml_graph_node(cgraph, i) == mtp.e_input) {
                            prefix_end = std::max(prefix_end, i + 1);
                            break;
                        }
                    }
                }
                if (!mtp.has_dev_h_get_rows && mtp.h_input && mtp.h_input->op != GGML_OP_NONE) {
                    for (int i = 0; i < n_nodes; ++i) {
                        if (ggml_graph_node(cgraph, i) == mtp.h_input) {
                            prefix_end = std::max(prefix_end, i + 1);
                            break;
                        }
                    }
                }
                mcached = &insert_cgraph_mtp_cache(*ctx, cgraph, n_nodes, prefix_end, std::move(mtp));
            }
        }
        if (mcached) {
            const auto& mtp = mcached->matched;
            for (int i = 0; i < mcached->prefix_end; ++i) {
                auto st = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            if (ctx->debug && ctx->stats.mtp_fused_calls == 0) {
                std::fprintf(stderr,
                             "[cv84x6-ggml] FUSED MTP graph: layers=%zu hidden=%u M=%u n_out=%u "
                             "draft_vocab=%u full_vocab=%u d2t=%d dev_h=%d topk=%zu tail_fallback=%d\n",
                             mtp.layers.size(), mtp.hidden_size, mtp.M, mtp.n_outputs,
                             mtp.draft_vocab_size, mtp.full_vocab_size,
                             mtp.has_d2t ? 1 : 0, mtp.has_dev_h_get_rows ? 1 : 0,
                             mtp.topk_rows.size(), (mtp.last_node_idx < n_nodes - 1) ? 1 : 0);
            }
            try {
                auto st = execute_matched_mtp_graph(*ctx, mtp);
                if (st == GGML_STATUS_SUCCESS) {
                    for (int i = mtp.last_node_idx + 1; i < n_nodes; ++i) {
                        if (i == mtp.h_nextn_write_idx) continue;
                        auto tst = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                        if (tst != GGML_STATUS_SUCCESS) return tst;
                    }
                    return GGML_STATUS_SUCCESS;
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused MTP execution error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }

    // 1. Try generic Transformer / Hybrid-GDN LLM Graph-Level Super-Fusion (O(1) cached match!)
    {
        auto tp_m = ctx->profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!cached) {
            MatchedLlmGraph llm;
            if (match_transformer_llm_graph(cgraph, llm)) {
                int prefix_end = 0;
                const bool skip_get_rows =
                    ctx->opt_fused_get_rows && llm.has_fused_get_rows &&
                    llm.tok_embd_weight != nullptr &&
                    (llm.tok_embd_weight->buffer == nullptr ||
                     ggml_backend_buffer_is_host(llm.tok_embd_weight->buffer)) &&
                    llm.tok_embd_weight->data != nullptr &&
                    ggml_is_contiguous(llm.tok_embd_weight);
                const ggml_tensor* stop_target = llm.input_embd;
                if (skip_get_rows) {
                    // Stop prefix BEFORE the GET_ROWS(tok_embd, inp_tokens) node!
                    const ggml_tensor* cur_e = llm.input_embd;
                    while (cur_e && (cur_e->op == GGML_OP_VIEW || cur_e->op == GGML_OP_RESHAPE ||
                                     cur_e->op == GGML_OP_SCALE ||
                                     (llm.has_embd_norm && cur_e->op == GGML_OP_RMS_NORM))) {
                        cur_e = cur_e->src[0];
                    }
                    stop_target = cur_e ? cur_e : llm.input_embd;
                }
                for (int i = 0; i < n_nodes; ++i) {
                    if (ggml_graph_node(cgraph, i) == stop_target) {
                        prefix_end = skip_get_rows ? i : (i + 1);
                        break;
                    }
                }
                if (llm.has_hc && skip_get_rows &&
                    (!llm.has_ple || (llm.ple_table_w && llm.ple_table_w->data != nullptr))) {
                    prefix_end = 0;
                }
                cached = &insert_cgraph_llm_cache(*ctx, cgraph, n_nodes, prefix_end, std::move(llm));
            }
        }
        if (cached) {
            const auto& llm = cached->matched;
            for (int i = 0; i < cached->prefix_end; ++i) {
                auto st = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            if (ctx->profile && llm.M == 1u) {
                ctx->prof.dec_match_us += us_since(tp_m);
            }
            if (ctx->debug && ctx->stats.llm_fused_calls == 0) {
                std::fprintf(stderr,
                             "[cv84x6-ggml] FUSED LLM graph: layers=%zu hidden=%u M=%u n_out=%u vocab=%u "
                             "fused_get_rows=%d sample_stages=%zu tail_fallback=%d\n",
                             llm.layers.size(), llm.hidden_size, llm.M, llm.n_outputs, llm.vocab_size,
                             llm.has_fused_get_rows ? 1 : 0, llm.sampling_tail.stages.size(),
                             (llm.last_node_idx < n_nodes - 1) ? 1 : 0);
            }
            try {
                auto st = execute_matched_llm_graph(*ctx, llm);
                if (st == GGML_STATUS_SUCCESS) {
                    int tail_start = llm.last_node_idx + 1;
                    // If stochastic BF16 sampling is disabled via ablation flag, execute tail ops via fallback!
                    if (llm.sampling_tail.valid && !ctx->opt_stoch_sampling) {
                        const bool is_greedy =
                            (llm.sampling_tail.stages.size() == 1 &&
                             llm.sampling_tail.stages[0].kind == SamplingStage::Kind::Greedy) ||
                            llm.sampled_is_temp0_greedy;
                        if (!is_greedy && llm.logits_tensor != nullptr) {
                            for (int i = 0; i < n_nodes; ++i) {
                                if (ggml_graph_node(cgraph, i) == llm.logits_tensor) {
                                    tail_start = i + 1;
                                    break;
                                }
                            }
                        }
                    }
                    // Materialize only the selected ids/scores, at their
                    // original point of use. The allocator may recycle
                    // the same addresses for successive sequences.
                    HostSamplerRows samples;
                    const bool folded = tail_start < n_nodes && !env_flag("CV84X6_NO_BIAS_TOPK") &&
                        samples.prepare(*ctx, cgraph, tail_start, llm.logits_tensor);
                    if (folded) ctx->stats.bias_topk_rows += samples.selected.size();
                    size_t row = 0;
                    for (int i = tail_start + int(folded); i < n_nodes; ++i) {
                        if (folded && row < samples.plan.rows.size() && i == samples.plan.rows[row].first) {
                            const auto& spec = samples.plan.rows[row];
                            const auto& data = samples.selected[row++];
                            write_tensor_from_host(spec.top, data.ids.data(), data.ids.size() * sizeof(int32_t), true);
                            store_f32_to_tensor(spec.values, data.values);
                            i += 10;
                            continue;
                        }
                        // A sampler can leave part of the tail on the host. The
                        // target already scattered the normalized rows. Replaying
                        // this SET_ROWS from a virtual reshape overwrites them.
                        if (i == llm.h_nextn_write_idx && !llm.has_hc && !llm.has_ple) continue;
                        auto tst = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                        if (tst != GGML_STATUS_SUCCESS) return tst;
                    }
                    return GGML_STATUS_SUCCESS;
                }
                if (ctx->debug && st != GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr, "[cv84x6-ggml] execute_matched_llm_graph returned %d (M=%u n_out=%u prune_M=%u)\n",
                                 static_cast<int>(st), llm.M, llm.n_outputs, llm.post_prune_M);
                }
            } catch (const std::exception& e) {
                // Routing or JIT can fail while a shared expert is in flight.
                // Drain it before ggml may reuse the buffers on the error path.
                if (ctx->dev_ctx->rt) {
                    try {
                        ctx->dev_ctx->rt->sync();
                    } catch (const std::exception& sync_error) {
                        std::fprintf(stderr, "[cv84x6-ggml] drain failed: %s\n", sync_error.what());
                    }
                }
                std::fprintf(stderr, "[cv84x6-ggml] fused LLM execution error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }

    // 1b. Try generic Bidirectional Encoder Graph-Level Super-Fusion (BERT / RoBERTa / Nomic / ModernBERT / Jina / Rerankers)
    {
        MatchedBidirEncoderGraph bidir;
        if (match_bidir_encoder_graph(cgraph, bidir)) {
            int prefix_end = 0;
            if (!bidir.has_fused_prologue && bidir.input_tensor) {
                for (int i = 0; i < n_nodes; ++i) {
                    if (ggml_graph_node(cgraph, i) == bidir.input_tensor) {
                        prefix_end = i + 1;
                        break;
                    }
                }
            }
            for (int i = 0; i < prefix_end; ++i) {
                auto st = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            if (ctx->debug && ctx->stats.llm_fused_calls == 0) {
                std::fprintf(stderr,
                             "[cv84x6-ggml] FUSED Bidir Encoder graph: layers=%zu hidden=%u S=%u pool=%d l2=%d\n",
                             bidir.layers.size(), bidir.hidden_size, bidir.S,
                             static_cast<int>(bidir.pool_kind), bidir.has_l2_norm ? 1 : 0);
            }
            try {
                auto st = execute_matched_bidir_encoder_graph(*ctx, bidir);
                if (st == GGML_STATUS_SUCCESS) {
                    for (int i = bidir.last_node_idx + 1; i < n_nodes; ++i) {
                        auto tst = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                        if (tst != GGML_STATUS_SUCCESS) return tst;
                    }
                    return GGML_STATUS_SUCCESS;
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused Bidir Encoder execution error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }

    // 2. Try generic Pre-LayerNorm BF16 ViT + Patch-Embed + Merger Graph-Level Super-Fusion
    {
        MatchedVitGraph vit;
        if (match_vision_vit_graph(cgraph, vit)) {
            int prefix_end = 0;
            if (!vit.has_patch_embed) {
                for (int i = 0; i < n_nodes; ++i) {
                    if (ggml_graph_node(cgraph, i) == vit.input_patches) {
                        prefix_end = i + 1;
                        break;
                    }
                }
            }
            for (int i = 0; i < prefix_end; ++i) {
                auto st = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            if (ctx->debug && ctx->stats.vit_fused_calls == 0) {
                std::fprintf(stderr,
                             "[cv84x6-ggml] FUSED ViT graph: blocks=%zu hidden=%u patches=%u patch_embed=%d merger=%d\n",
                             vit.layers.size(), vit.hidden_size, vit.n_patches,
                             vit.has_patch_embed ? 1 : 0, vit.has_merger ? 1 : 0);
            }
            try {
                auto st = execute_matched_vit_graph(*ctx, vit);
                if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused ViT execution error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }

    // 2b. Try generic Multi-Stage Vision Segment Planner (non-RoPE / multi-stage ViT + VisionMlp + Cross-Attention Resampler)
    {
        std::vector<VisionGraphSegment> v_segs;
        if (plan_vision_graph_segments(cgraph, v_segs)) {
            if (ctx->debug && ctx->stats.vit_fused_calls == 0) {
                std::fprintf(stderr, "[cv84x6-ggml] FUSED Vision segments: count=%zu n_nodes=%d\n",
                             v_segs.size(), n_nodes);
            }
            std::vector<int> owner(static_cast<size_t>(n_nodes), -1);
            for (size_t s = 0; s < v_segs.size(); ++s) {
                for (int idx : v_segs[s].owned_nodes) {
                    if (idx >= 0 && idx < n_nodes) owner[static_cast<size_t>(idx)] = static_cast<int>(s);
                }
            }
            for (int i = 0; i < n_nodes; ++i) {
                const int seg_id = owner[static_cast<size_t>(i)];
                if (seg_id >= 0) {
                    const auto& seg = v_segs[static_cast<size_t>(seg_id)];
                    if (i != seg.last_node_idx) continue;
                    ggml_status sst = GGML_STATUS_FAILED;
                    try {
                        if (seg.kind == VisionGraphSegment::Kind::VitStack) {
                            sst = execute_matched_vit_graph(*ctx, seg.vit);
                        } else if (seg.kind == VisionGraphSegment::Kind::VisionMlp) {
                            sst = execute_matched_vision_mlp(*ctx, seg.mlp);
                        } else if (seg.kind == VisionGraphSegment::Kind::VisionResampler) {
                            sst = execute_matched_vision_resampler(*ctx, seg.resampler);
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[cv84x6-ggml] vision segment %d error: %s\n", seg_id, e.what());
                        sst = GGML_STATUS_FAILED;
                    }
                    if (sst != GGML_STATUS_SUCCESS) {
                        for (int oi : seg.owned_nodes) {
                            const ggml_tensor* onode = ggml_graph_node(cgraph, oi);
                            if (try_execute_bf16_matmul_npu(*ctx, onode)) continue;
                            auto fst = execute_fallback_node(ctx->stats, onode);
                            if (fst != GGML_STATUS_SUCCESS) return fst;
                        }
                    }
                } else {
                    const ggml_tensor* node = ggml_graph_node(cgraph, i);
                    if (try_execute_bf16_matmul_npu(*ctx, node)) continue;
                    auto st = execute_fallback_node(ctx->stats, node);
                    if (st != GGML_STATUS_SUCCESS) return st;
                }
            }
            return GGML_STATUS_SUCCESS;
        }
    }

    // 2c. Try generic Bidirectional Audio Transformer Encoder (checked after ViT / Vision segments)
    {
        MatchedAudioEncoderGraph enc;
        if (match_audio_encoder_graph(cgraph, enc)) {
            try {
                auto st = execute_matched_audio_encoder(*ctx, enc);
                if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused audio encoder error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }

    // 2d. Try Pure-Topological Diffusion / 2D Vision Segment Planner (DiT, UNet, VAE)
    {
        ggml_status sd_st = GGML_STATUS_SUCCESS;
        if (sd_exec::try_execute_diffusion_2d_graph(*ctx, cgraph, sd_st)) {
            return sd_st;
        }
    }
#else
    // Host mock mode: still exercise the MTP, LLM & ViT pattern matchers & O(1) cgraph cache in unit tests!
    bool host_matched = false;
    {
        const CachedCgraphMtpEntry* mcached = lookup_cgraph_mtp_cache(*ctx, cgraph, n_nodes);
        if (mcached) {
            host_matched = true;
        } else {
            MatchedMtpGraph mtp;
            if (match_mtp_graph(cgraph, mtp)) {
                insert_cgraph_mtp_cache(*ctx, cgraph, n_nodes, 0, std::move(mtp));
                host_matched = true;
            } else {
                const CachedCgraphLlmEntry* cached = lookup_cgraph_llm_cache(*ctx, cgraph, n_nodes);
                if (cached) {
                    host_matched = true;
                } else {
                    MatchedLlmGraph llm;
                    if (match_transformer_llm_graph(cgraph, llm)) {
                        insert_cgraph_llm_cache(*ctx, cgraph, n_nodes, 0, std::move(llm));
                        host_matched = true;
                    } else {
                        MatchedBidirEncoderGraph bidir;
                        if (match_bidir_encoder_graph(cgraph, bidir)) {
                            host_matched = true;
                        } else {
                            MatchedVitGraph vit;
                            if (match_vision_vit_graph(cgraph, vit)) {
                                host_matched = true;
                            } else {
                                MatchedConv1dStemGraph conv;
                                MatchedAudioEncoderGraph enc;
                                MatchedCrossKvGraph cross;
                                MatchedEncDecDecoderGraph dec;
                                if (match_conv1d_stem_graph(cgraph, conv) ||
                                    match_audio_encoder_graph(cgraph, enc) ||
                                    match_cross_kv_graph(cgraph, cross) ||
                                    match_encdec_decoder_graph(cgraph, dec)) {
                                    host_matched = true;
                                } else {
                                    std::vector<VisionGraphSegment> v_segs;
                                    if (plan_vision_graph_segments(cgraph, v_segs)) {
                                        host_matched = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (host_matched) {
        ctx->stats.host_mock_matched++;
        for (int i = 0; i < n_nodes; ++i) {
            auto st = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
        return GGML_STATUS_SUCCESS;
    }
    {
        ggml_status sd_st = GGML_STATUS_SUCCESS;
        if (sd_exec::try_execute_diffusion_2d_graph(*ctx, cgraph, sd_st)) {
            return sd_st;
        }
    }
#endif

    // 3. Clean general-purpose op-by-op fallback for auxiliary / probe / non-fused subgraphs
    ctx->stats.fallback_graph_calls++;
    if (ctx->debug && ctx->stats.fallback_graph_calls <= 5) {
        std::fprintf(stderr, "[cv84x6-ggml] fallback graph compute: n_nodes=%d last_op=%s\n",
                     n_nodes, safe_op_name(ggml_graph_node(cgraph, n_nodes - 1)->op));
        if (ctx->stats.fallback_graph_calls <= 2 && env_flag("CV84X6_GGML_DEBUG_NODES")) {
            for (int i = 0; i < std::min(n_nodes, 12); ++i) {
                const auto* nd = ggml_graph_node(cgraph, i);
                std::fprintf(stderr, "  [head %d] op=%s name=%s ne=[%lld,%lld,%lld,%lld] type=%s s0=%s s1=%s\n",
                             i, safe_op_name(nd->op), nd->name,
                             (long long)nd->ne[0], (long long)nd->ne[1], (long long)nd->ne[2], (long long)nd->ne[3],
                             ggml_type_name(nd->type),
                             nd->src[0] ? safe_op_name(nd->src[0]->op) : "-",
                             nd->src[1] ? safe_op_name(nd->src[1]->op) : "-");
            }
            for (int i = std::max(12, n_nodes - 20); i < n_nodes; ++i) {
                const auto* nd = ggml_graph_node(cgraph, i);
                std::fprintf(stderr, "  [tail %d] op=%s name=%s ne=[%lld,%lld,%lld,%lld] type=%s s0=%s s1=%s\n",
                             i, safe_op_name(nd->op), nd->name,
                             (long long)nd->ne[0], (long long)nd->ne[1], (long long)nd->ne[2], (long long)nd->ne[3],
                             ggml_type_name(nd->type),
                             nd->src[0] ? safe_op_name(nd->src[0]->op) : "-",
                             nd->src[1] ? safe_op_name(nd->src[1]->op) : "-");
            }
        }
    }
    for (int i = 0; i < n_nodes; ++i) {
        auto st = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
} catch (const std::exception& e) {
    std::fprintf(stderr, "[cv84x6-ggml] graph execution failed: %s\n", e.what());
    return GGML_STATUS_FAILED;
}

struct Cv84x6Event {
    std::atomic<uint64_t> seq{0};
};

ggml_backend_event_t cv84x6_dev_event_new(ggml_backend_dev_t dev) try {
    auto* ev = new ggml_backend_event{
        /* .device  = */ dev,
        /* .context = */ new Cv84x6Event{},
    };
    return ev;
} catch (const std::bad_alloc&) {
    return nullptr;
}

void cv84x6_dev_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    (void)dev;
    if (!event) return;
    delete static_cast<Cv84x6Event*>(event->context);
    delete event;
}

void cv84x6_dev_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    (void)event;
#ifdef CV84X6_ENABLE_BMLIB
    if (dev && dev->context) {
        auto* dev_ctx = static_cast<DeviceContext*>(dev->context);
        if (BareRuntime* rt = dev_ctx->ensure_runtime()) {
            rt->sync_all();
        }
    }
#else
    (void)dev;
#endif
}

void cv84x6_backend_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    if (event && event->context) {
        static_cast<Cv84x6Event*>(event->context)->seq.fetch_add(1u, std::memory_order_release);
    }
#ifdef CV84X6_ENABLE_BMLIB
    if (backend && backend->context) {
        auto* bctx = static_cast<BackendContext*>(backend->context);
        if (bctx->dev_ctx) {
            if (BareRuntime* rt = bctx->dev_ctx->ensure_runtime()) {
                rt->sync_all();
            }
        }
    }
#else
    (void)backend;
#endif
}

void cv84x6_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    if (event && event->context) {
        (void)static_cast<Cv84x6Event*>(event->context)->seq.load(std::memory_order_acquire);
    }
#ifdef CV84X6_ENABLE_BMLIB
    if (backend && backend->context) {
        auto* bctx = static_cast<BackendContext*>(backend->context);
        if (bctx->dev_ctx) {
            if (BareRuntime* rt = bctx->dev_ctx->ensure_runtime()) {
                rt->sync_all();
            }
        }
    }
#else
    (void)backend;
#endif
}

const ggml_backend_i g_cv84x6_backend_i = {
    /* .get_name            = */ cv84x6_backend_get_name,
    /* .free                = */ cv84x6_backend_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ cv84x6_backend_synchronize,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ cv84x6_backend_graph_compute,
    /* .event_record        = */ cv84x6_backend_event_record,
    /* .event_wait          = */ cv84x6_backend_event_wait,
    /* .graph_optimize      = */ nullptr,
#if GGML_BACKEND_API_VERSION >= 4
    /* .event_query         = */ nullptr,
    /* .ordered_execution   = */ false,
    /* .device_event_wait   = */ false,
#endif
};

// ============================================================================
// ggml_backend_device_i implementation
// ============================================================================

const char* cv84x6_dev_get_name(ggml_backend_dev_t dev) {
    (void)dev;
    return "CV84X6";
}

const char* cv84x6_dev_get_description(ggml_backend_dev_t dev) {
    auto* dev_ctx = static_cast<DeviceContext*>(dev->context);
    return dev_ctx->description();
}

void cv84x6_dev_get_memory(ggml_backend_dev_t dev, size_t* free_bytes, size_t* total_bytes) {
    auto* dev_ctx = static_cast<DeviceContext*>(dev->context);
#ifdef CV84X6_ENABLE_BMLIB
    BareRuntime* rt = dev_ctx->ensure_runtime();
    if (rt && rt->query_ion_memory(*free_bytes, *total_bytes)) {
        return;
    }
    *total_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t used = dev_ctx->active_ion_bytes.load();
    *free_bytes = (*total_bytes > used) ? (*total_bytes - used) : 0ULL;
#else
    (void)dev_ctx;
    *total_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    *free_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
#endif
}

enum ggml_backend_dev_type cv84x6_dev_get_type(ggml_backend_dev_t dev) {
    (void)dev;
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

void cv84x6_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    props->name = cv84x6_dev_get_name(dev);
    props->description = cv84x6_dev_get_description(dev);
    props->type = cv84x6_dev_get_type(dev);
    props->device_id = nullptr;
    cv84x6_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.async = false;
    props->caps.host_buffer = false;
    props->caps.buffer_from_host_ptr = false;
    props->caps.events = true;
    props->caps.mmap_support = true;
#if GGML_BACKEND_API_VERSION < 4
    props->caps.fast_async_host_input = false;
#endif
}

ggml_backend_buffer_type_t cv84x6_dev_get_buffer_type(ggml_backend_dev_t dev);

ggml_backend_t cv84x6_dev_init_backend(ggml_backend_dev_t dev, const char* params) try {
    (void)params;
    auto* dev_ctx = static_cast<DeviceContext*>(dev->context);
#ifdef CV84X6_ENABLE_BMLIB
    if (!dev_ctx->ensure_runtime()) {
        return nullptr;
    }
#endif
    static const ggml_guid kCv84x6Guid = {
        0x43, 0x56, 0x38, 0x34, 0x58, 0x36, 0x4A, 0x49,
        0x54, 0x42, 0x41, 0x43, 0x4B, 0x45, 0x4E, 0x44
    };

    auto bctx = std::make_unique<BackendContext>(*dev_ctx);

    auto* backend = new ggml_backend{
        /* .guid    = */ const_cast<ggml_guid_t>(&kCv84x6Guid),
        /* .iface   = */ g_cv84x6_backend_i,
        /* .device  = */ dev,
        /* .context = */ bctx.release(),
    };
    return backend;
} catch (const std::exception& e) {
    std::fprintf(stderr, "[cv84x6-ggml] backend initialization failed: %s\n", e.what());
    return nullptr;
}

bool cv84x6_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (buft == cv84x6_dev_get_buffer_type(dev)) return true;
    if (!env_flag("CV84X6_NO_HOST_BUFT") && buft != nullptr && ggml_backend_buft_is_host(buft)) {
        return true;
    }
    return false;
}

bool cv84x6_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor* op) {
    (void)dev;
    if (!op) return false;

    auto is_host_buf = [](const ggml_tensor* t) -> bool {
        if (!t) return false;
        const ggml_tensor* b = t->view_src ? t->view_src : t;
        return b->buffer != nullptr && ggml_backend_buffer_is_host(b->buffer);
    };
    auto has_host_weight_src = [&]() -> bool {
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const ggml_tensor* s = op->src[i];
            if (!s) continue;
            const ggml_tensor* b = s->view_src ? s->view_src : s;
            if (b->buffer != nullptr &&
                b->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                ggml_backend_buffer_is_host(b->buffer)) {
                return true;
            }
        }
        return false;
    };

    // Preserve -ngl 0 and partial CPU offload: never hijack ops whose weights live in CPU host buffers
    // (EXCEPT GET_ROWS for fused zero-copy token_embd lookup, ROPE for tiny host rope_freqs,
    //  and ADD of a 1D F32 host type-embedding vector onto a device activation).
    auto is_tiny_host_1d_add = [&]() -> bool {
        if (op->op != GGML_OP_ADD || !op->src[0] || !op->src[1]) return false;
        auto is_1d_host_w = [](const ggml_tensor* t) -> bool {
            const ggml_tensor* b = t->view_src ? t->view_src : t;
            return b->buffer != nullptr &&
                   b->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                   ggml_backend_buffer_is_host(b->buffer) &&
                   t->type == GGML_TYPE_F32 && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
        };
        auto is_host_w = [](const ggml_tensor* t) -> bool {
            const ggml_tensor* b = t->view_src ? t->view_src : t;
            return b->buffer != nullptr &&
                   b->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                   ggml_backend_buffer_is_host(b->buffer);
        };
        return (is_1d_host_w(op->src[1]) && !is_host_w(op->src[0])) ||
               (is_1d_host_w(op->src[0]) && !is_host_w(op->src[1]));
    };
    if (op->op != GGML_OP_GET_ROWS && op->op != GGML_OP_ROPE && !is_tiny_host_1d_add() && has_host_weight_src()) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
#if !defined(CV84X6_ENABLE_BMLIB) && GGML_BACKEND_API_VERSION < 4
        case GGML_OP_SLEEP:
#endif
            return true;

        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CPY:
            return supports_copy(op);

        case GGML_OP_FILL:
            return fallback_float(op->type);

        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;

        case GGML_OP_SCALE:
        case GGML_OP_CLAMP:
        case GGML_OP_SUM_ROWS:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_SOFT_MAX:
            // Unmasked softmax (MoE router & sampling) or F32-masked softmax (non-FA encoder-decoder)
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   (op->src[1] == nullptr || op->src[1]->type == GGML_TYPE_F32) &&
                   op->src[2] == nullptr &&
                   op_param_f32(op, 1) == 0.0f;

        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            return op->type == GGML_TYPE_I32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_MUL_MAT: {
            if (!op->src[0] || !op->src[1]) return false;
            if (op->src[2] != nullptr || op->src[3] != nullptr) return false; // No ext scales
            // Accept ggml_conv_1d / ggml_conv_2d's mul_mat(reshape(IM2COL), reshape(conv_w))
            if ((op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                (op->src[0]->op == GGML_OP_IM2COL ||
                 (op->src[0]->op == GGML_OP_RESHAPE && op->src[0]->src[0] &&
                  op->src[0]->src[0]->op == GGML_OP_IM2COL)) &&
                (op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32 ||
                 op->src[1]->type == GGML_TYPE_BF16)) {
                return true;
            }
            if (op->src[1]->type != GGML_TYPE_F32) return false;
            if (op->src[0]->type == GGML_TYPE_BF16) {
                const auto* w = op->src[0];
                const bool scalar_gate = w->op == GGML_OP_NONE && w->ne[1] == 1 &&
                                         w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w);
                return (w->ne[0] % 16) == 0 && (scalar_gate || (w->ne[1] % 16) == 0);
            }
            if (op->src[0]->type == GGML_TYPE_F32 && op->src[0]->op == GGML_OP_NONE &&
                op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1 &&
                ((op->src[0]->ne[0] % 16) == 0 || op->src[0]->ne[1] <= 16)) {
                return true; // Router / shared-expert gate / F32 ssm_alpha & ssm_beta / tiny classifier heads / SD F32 linear weights
            }
            // Accept F32 mean-pooling contraction: mul_mat(cont(transpose(embd)), inp_mean)
            if (op->src[0]->type == GGML_TYPE_F32 &&
                (op->src[0]->op == GGML_OP_CONT || op->src[0]->op == GGML_OP_TRANSPOSE) &&
                op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1) {
                return true;
            }
            if (op->src[0]->type == GGML_TYPE_F16 && op->src[0]->op == GGML_OP_NONE &&
                op->src[0]->ne[0] <= 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[3] == 1) {
                return true; // Tiny F16 depthwise conv1d kernels (e.g. PLE conv1d [K, 1, hc_dim])
            }
            if (op->src[0]->type == GGML_TYPE_F16 && op->src[0]->op == GGML_OP_NONE) {
                const bool aligned_nd = (op->src[0]->ne[0] % 16) == 0 && (op->src[0]->ne[1] % 16) == 0;
                const bool unaligned_2d = (op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1 &&
                                           (op->src[0]->ne[0] % 16) == 0 && op->src[0]->ne[1] > 0);
                return aligned_nd || unaligned_2d;
            }
            if (op->src[0]->type == GGML_TYPE_Q5_0 && op->src[0]->op == GGML_OP_NONE &&
                op->src[0]->view_src == nullptr && ggml_is_contiguous(op->src[0]) &&
                op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1) {
                return (op->src[0]->ne[0] % 32) == 0 && op->src[0]->ne[1] > 0;
            }
            return op->src[0]->view_src == nullptr && ggml_is_contiguous(op->src[0]) &&
                   is_repackable_weight(op->src[0]) && op->src[0]->ne[2] == 1;
        }

        case GGML_OP_MUL_MAT_ID: {
            if (!op->src[0] || !op->src[1] || !op->src[2]) return false;
            if (op->src[3] != nullptr || op->src[4] != nullptr) return false; // No ext scales
            if (op->src[1]->type != GGML_TYPE_F32 || op->src[2]->type != GGML_TYPE_I32) return false;
            return op->src[0]->view_src == nullptr && ggml_is_contiguous(op->src[0]) &&
                   is_repackable_weight(op->src[0]) && op->src[0]->ne[2] >= 2;
        }

        case GGML_OP_IM2COL:
            return op->src[0] && op->src[1] &&
                   (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32;

        case GGML_OP_GROUP_NORM:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_CONV_2D:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[1] &&
                   (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16 ||
                    op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32;

        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_ARANGE:
            return op->type == GGML_TYPE_F32;

        case GGML_OP_UPSCALE: {
            const int32_t sm = op_param_i32(op, 0) & 0xFF;
            if (sm == static_cast<int32_t>(GGML_SCALE_MODE_NEAREST)) {
                return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;
            }
            return supports_bilinear(op);
        }

        case GGML_OP_ARGMAX:
            return op->type == GGML_TYPE_I32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_CUMSUM:
        case GGML_OP_SUM:
        case GGML_OP_LOG:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   ggml_nrows(op->src[0]) == 1;

        case GGML_OP_PAD:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   op_param_i32(op, 8) == 0; // zero-padding only (not circular)

        case GGML_OP_ROPE:
            return supports_rope(op);

        case GGML_OP_FLASH_ATTN_EXT:
            return !is_host_buf(op->src[1]) && !is_host_buf(op->src[2]) && supports_attention(op);

        case GGML_OP_SET_ROWS: {
            if (!op->src[0] || !op->src[1] || !op->src[2]) return false;
            if (is_host_buf(op->src[2])) return false; // Never hijack -ngl 0 host KV cache!
            if (op->src[0]->type != GGML_TYPE_F32) return false;
            if (op->src[1]->type == GGML_TYPE_I64) {
                return op->src[2]->type == GGML_TYPE_F16 || op->src[2]->type == GGML_TYPE_BF16 ||
                       op->src[2]->type == GGML_TYPE_F32;
            }
            // TopP backend sampler uses SET_ROWS with I32 index on a compute F32 mask tensor
            return op->src[1]->type == GGML_TYPE_I32 && op->src[2]->type == GGML_TYPE_F32 &&
                   op->src[2]->buffer == nullptr;
        }

        case GGML_OP_GET_ROWS: {
            if (!op->src[0] || !op->src[1] || op->src[1]->type != GGML_TYPE_I32) return false;
            if (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_I32) {
                return true;
            }
            if (env_flag("CV84X6_NO_FUSED_GET_ROWS")) return false;
            // Support direct-to-BF16 fused token_embd / per_layer_token_embd lookup on host tables!
            return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16 ||
                   readable_quant(op->src[0]);
        }

        case GGML_OP_REPEAT:
            return supports_repeat(op);

        case GGML_OP_SQRT:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            return supports_hc(op);

        case GGML_OP_LIGHTNING_INDEXER:
            return supports_indexer(op);

        case GGML_OP_TOP_K_MASK:
        case GGML_OP_CUSTOM:
            return TopSelection(op).valid(op);

        case GGML_OP_CONV_2D_DW:
            return supports_depthwise(op);

        case GGML_OP_GLU: {
            const auto gop = ggml_get_glu_op(op);
            return (gop == GGML_GLU_OP_SWIGLU || gop == GGML_GLU_OP_GEGLU || gop == GGML_GLU_OP_GEGLU_ERF) &&
                   op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   (op->src[1] == nullptr || op->src[1]->type == GGML_TYPE_F32);
        }

        case GGML_OP_UNARY: {
            if (!op->src[0] || op->src[0]->type != GGML_TYPE_F32) return false;
            auto uop = ggml_get_unary_op(op);
            return uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_SIGMOID ||
                   uop == GGML_UNARY_OP_SOFTPLUS || uop == GGML_UNARY_OP_GELU ||
                   uop == GGML_UNARY_OP_GELU_ERF || uop == GGML_UNARY_OP_GELU_QUICK ||
                   uop == GGML_UNARY_OP_STEP || uop == GGML_UNARY_OP_TANH || uop == GGML_UNARY_OP_RELU ||
                   uop == GGML_UNARY_OP_ABS || uop == GGML_UNARY_OP_SGN;
        }

        case GGML_OP_SSM_CONV:
            if (is_host_buf(op->src[0])) return false;
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[1]->ne[0] >= 2 && op->src[1]->ne[0] <= 8;

        case GGML_OP_GATED_DELTA_NET:
            return !is_host_buf(op->src[5]) && supports_gdn(op);

        case GGML_OP_CONCAT:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op_param_i32(op, 0) >= 0 && op_param_i32(op, 0) <= 3;

        default:
            if (env_flag("CV84X6_GGML_DEBUG")) {
                std::fprintf(stderr, "[cv84x6-ggml] supports_op=false op=%s type=%s src0=%s(%s) src1=%s(%s)\n",
                             safe_op_name(op->op), ggml_type_name(op->type),
                             op->src[0] ? op->src[0]->name : "null",
                             op->src[0] ? ggml_type_name(op->src[0]->type) : "-",
                             op->src[1] ? op->src[1]->name : "null",
                             op->src[1] ? ggml_type_name(op->src[1]->type) : "-");
            }
            return false;
    }
}

bool cv84x6_dev_offload_op(ggml_backend_dev_t dev, const ggml_tensor* op) {
    if (!op) return false;
    auto* dev_ctx = static_cast<DeviceContext*>(dev->context);
    auto on_dev = [](const ggml_tensor* t) {
        if (!t) return false;
        const ggml_tensor* b = t->view_src ? t->view_src : t;
        return b->buffer != nullptr && !ggml_backend_buffer_is_host(b->buffer);
    };
    if (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID ||
        op->op == GGML_OP_CONV_2D_DW || op->op == GGML_OP_CONV_2D || op->op == GGML_OP_IM2COL) {
        if (on_dev(op->src[0])) return true;
        if (op->op == GGML_OP_MUL_MAT && op->src[0] &&
            (op->src[0]->op == GGML_OP_IM2COL ||
             (op->src[0]->op == GGML_OP_RESHAPE && op->src[0]->src[0] &&
              op->src[0]->src[0]->op == GGML_OP_IM2COL))) {
            return on_dev(op->src[1]);
        }
        return false;
    }
    if (op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_GATED_DELTA_NET ||
        op->op == GGML_OP_GROUP_NORM || op->op == GGML_OP_UPSCALE) {
        return on_dev(op->src[0]) || on_dev(op->src[1]);
    }
    if (op->op == GGML_OP_GET_ROWS && !env_flag("CV84X6_NO_FUSED_GET_ROWS") &&
        dev_ctx && dev_ctx->active_ion_bytes.load() > 0 &&
        op->src[0] && op->src[0]->buffer &&
        op->src[0]->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(op->src[0]->buffer)) {
        return true;
    }
    return false;
}

// ============================================================================
// Static Backend Registration Singletons (API v3)
// ============================================================================

DeviceContext& g_dev_ctx() {
    static DeviceContext ctx;
    return ctx;
}

ggml_backend_device& g_dev_obj();

ggml_backend_buffer_type& g_buft_obj() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ cv84x6_buft_get_name,
            /* .alloc_buffer     = */ cv84x6_buft_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ cv84x6_buft_get_alignment,
            /* .get_max_size     = */ cv84x6_buft_get_max_size,
            /* .get_alloc_size   = */ cv84x6_buft_get_alloc_size,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ cv84x6_buft_is_host,
        },
        /* .device  = */ &g_dev_obj(),
        /* .context = */ &g_dev_ctx(),
    };
    return buft;
}

ggml_backend_buffer_type_t cv84x6_dev_get_buffer_type(ggml_backend_dev_t dev) {
    (void)dev;
    return &g_buft_obj();
}

const char* cv84x6_reg_get_name(ggml_backend_reg_t reg) {
    (void)reg;
    return "CV84X6";
}

size_t cv84x6_reg_get_device_count(ggml_backend_reg_t reg) {
    (void)reg;
    return 1;
}

ggml_backend_dev_t cv84x6_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    (void)reg;
    return (index == 0) ? &g_dev_obj() : nullptr;
}

ggml_backend_reg& g_reg_obj() {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface = */ {
            /* .get_name         = */ cv84x6_reg_get_name,
            /* .get_device_count = */ cv84x6_reg_get_device_count,
            /* .get_device       = */ cv84x6_reg_get_device,
            /* .get_proc_address = */ nullptr,
        },
        /* .context = */ &g_dev_ctx(),
    };
    return reg;
}

ggml_backend_device& g_dev_obj() {
    static ggml_backend_device dev = {
        /* .iface = */ {
            /* .get_name             = */ cv84x6_dev_get_name,
            /* .get_description      = */ cv84x6_dev_get_description,
            /* .get_memory           = */ cv84x6_dev_get_memory,
            /* .get_type             = */ cv84x6_dev_get_type,
            /* .get_props            = */ cv84x6_dev_get_props,
            /* .init_backend         = */ cv84x6_dev_init_backend,
            /* .get_buffer_type      = */ cv84x6_dev_get_buffer_type,
            /* .get_host_buffer_type = */ nullptr,
            /* .buffer_from_host_ptr = */ nullptr,
            /* .supports_op          = */ cv84x6_dev_supports_op,
            /* .supports_buft        = */ cv84x6_dev_supports_buft,
            /* .offload_op           = */ cv84x6_dev_offload_op,
            /* .event_new            = */ cv84x6_dev_event_new,
            /* .event_free           = */ cv84x6_dev_event_free,
            /* .event_synchronize    = */ cv84x6_dev_event_synchronize,
        },
        /* .reg     = */ &g_reg_obj(),
        /* .context = */ &g_dev_ctx(),
    };
    return dev;
}

int cv84x6_backend_score() {
#ifdef CV84X6_ENABLE_BMLIB
    return g_dev_ctx().ensure_runtime() ? 100 : 0;
#else
    return 100;
#endif
}

} // namespace cv84x6::backend

extern "C" {

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cv84x6_reg(void) {
    return &cv84x6::backend::g_reg_obj();
}

} // extern "C"

GGML_BACKEND_DL_IMPL(ggml_backend_cv84x6_reg)
GGML_BACKEND_DL_SCORE_IMPL(cv84x6::backend::cv84x6_backend_score)
