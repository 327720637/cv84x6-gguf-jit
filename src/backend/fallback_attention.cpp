#include "fallback_ops.hpp"
#include "buffer.hpp"
#include "capabilities.hpp"
#include "common.hpp"
#include "tensor.hpp"
#include "workers.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <immintrin.h>
#endif

namespace cv84x6::backend {

namespace {

#if defined(__x86_64__) && !defined(CV84X6_ENABLE_BMLIB) && (defined(__GNUC__) || defined(__clang__))
bool host_has_avx2_fma() noexcept {
    static const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return supported;
}

__attribute__((target("avx2,fma"))) float fa_dot_avx2(const float* __restrict__ a, const float* __restrict__ b,
                                                      size_t n) noexcept {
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

__attribute__((target("avx2,fma"))) void fa_axpy_avx2(float* __restrict__ dst_v, const float* __restrict__ vr,
                                                      float p, size_t n) noexcept {
    const __m256 vp = _mm256_set1_ps(p);
    size_t d = 0;
    for (; d + 8 <= n; d += 8) {
        _mm256_storeu_ps(dst_v + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(vr + d), _mm256_loadu_ps(dst_v + d)));
    }
    for (; d < n; ++d) dst_v[d] += p * vr[d];
}

__attribute__((target("avx2,fma"))) inline float fa_hsum256_avx2(const __m256 v) noexcept {
    const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    alignas(16) float t[4];
    _mm_store_ps(t, s);
    return (t[0] + t[1]) + (t[2] + t[3]);
}

__attribute__((target("avx2,fma"))) void
fa_q4_scores_avx2(const float* __restrict__ q0, const float* __restrict__ q1, const float* __restrict__ q2,
                  const float* __restrict__ q3, const float* __restrict__ kb, size_t D, size_t n_cols, float scale,
                  float* __restrict__ s0, float* __restrict__ s1, float* __restrict__ s2, float* __restrict__ s3,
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

__attribute__((target("avx2,fma"))) void fa_q4_pv_avx2(const float* __restrict__ s0, const float* __restrict__ s1,
                                                       const float* __restrict__ s2, const float* __restrict__ s3,
                                                       const float inv_sum[4], const float* __restrict__ vb,
                                                       size_t D_v, size_t n_cols, float* __restrict__ d0,
                                                       float* __restrict__ d1, float* __restrict__ d2,
                                                       float* __restrict__ d3) noexcept {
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

} // namespace

ggml_status flash_attention_fallback(const ggml_tensor* node) {
    if (!supports_attention_fallback_shape(node)) return unsupported_fallback(node);
    if (ggml_is_empty(node)) return GGML_STATUS_SUCCESS;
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
    std::vector<float> sinks;
    const bool has_sinks = (node->src[4] != nullptr);
    if (has_sinks) sinks = fetch_tensor_as_f32_flat(node->src[4]);
    std::vector<int64_t> kv_rows;
    const bool has_kv_rows = (node->src[5] != nullptr);
    if (has_kv_rows) kv_rows = fetch_tensor_i64_flat(node->src[5]);
    std::vector<float> bias;
    std::vector<int64_t> bias_idxs;
    const bool has_bias = (node->src[6] != nullptr && node->src[7] != nullptr);
    if (has_bias) {
        bias = fetch_tensor_as_f32_flat(node->src[6]);
        bias_idxs = fetch_tensor_i64_flat(node->src[7]);
    }
    const size_t n_bins = has_bias ? static_cast<size_t>(node->src[6]->ne[0]) : 0u;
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
    const float raw_scale = op_param_f32(node, 0);
    const float max_bias = op_param_f32(node, 1);
    const float logit_softcap = op_param_f32(node, 2);
    const bool has_softcap = (logit_softcap != 0.0f);
    const bool has_alibi = (max_bias != 0.0f);
    const float scale = has_softcap ? (raw_scale / logit_softcap) : raw_scale;
    const uint32_t n_head_log2 =
        1u << static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max<size_t>(1u, n_hq)))));
    const float alibi_m0 = has_alibi ? std::pow(2.0f, -max_bias / static_cast<float>(n_head_log2)) : 1.0f;
    const float alibi_m1 = has_alibi ? std::pow(2.0f, -(max_bias * 0.5f) / static_cast<float>(n_head_log2)) : 1.0f;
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
    if (!has_mask && !has_kv_rows && !has_sinks && !has_bias && !has_softcap && !has_alibi && n_q >= 4u) {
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
            const size_t flat_q = b * n_q + iq;
            const float* __restrict__ brow = has_bias ? (bias.data() + (flat_q * n_hq + hq) * n_bins) : nullptr;
            const int64_t* __restrict__ bbins = has_bias ? (bias_idxs.data() + flat_q * n_cols) : nullptr;
            float* __restrict__ dst = out.data() + ((b * n_q + iq) * n_hq + hq) * D_v;

            if (!has_mask && !has_kv_rows && !has_sinks && !has_bias && !has_softcap && !has_alibi) {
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

            const float slope = (max_bias > 0.0f)
                                    ? (hq < n_head_log2
                                           ? std::pow(alibi_m0, static_cast<float>(hq + 1u))
                                           : std::pow(alibi_m1, static_cast<float>(2u * (hq - n_head_log2) + 1u)))
                                    : 1.0f;
            float max_s = -std::numeric_limits<float>::infinity();
            active_ks.clear();
            for (size_t ic = 0; ic < n_cols; ++ic) {
                float mv = (mr && ic < m0) ? mr[ic] : 0.0f;
                if (brow) {
                    const int64_t bin = bbins[ic];
                    if (bin < 0 || static_cast<size_t>(bin) >= n_bins) continue;
                    mv += brow[static_cast<size_t>(bin)];
                }
                mv *= slope;
                if (mr && (mv <= -1e8f || (std::isinf(mv) && mv < 0.0f))) continue;
                if (!mr && std::isinf(mv) && mv < 0.0f) continue;
                const int64_t ik_i64 = krows ? krows[ic] : static_cast<int64_t>(ic);
                if (ik_i64 < 0 || static_cast<size_t>(ik_i64) >= n_kv) continue;
                const size_t ik = static_cast<size_t>(ik_i64);
                float s = dot_f32(qr, kb + ik * D, D) * scale;
                if (has_softcap) {
                    s = logit_softcap * std::tanh(s);
                }
                s += mv;
                scores[active_ks.size()] = s;
                active_ks.push_back(ik);
                if (s > max_s) max_s = s;
            }
            if (active_ks.empty() || !std::isfinite(max_s)) continue;
            if (has_sinks && sinks[hq] > max_s) max_s = sinks[hq];
            double sum_exp = has_sinks ? std::exp(static_cast<double>(sinks[hq] - max_s)) : 0.0;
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

} // namespace cv84x6::backend
