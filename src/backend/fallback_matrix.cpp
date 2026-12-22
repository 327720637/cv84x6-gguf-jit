#include "cv84x6/jit_audio_encdec.hpp"
#include "fallback_ops.hpp"
#include "buffer.hpp"
#include "capabilities.hpp"
#include "common.hpp"
#include "tensor.hpp"
#include "workers.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <immintrin.h>
#endif

namespace cv84x6::backend {

ggml_status get_rows_fallback(const ggml_tensor* node) {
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

ggml_status matmul_fallback(const ggml_tensor* node) {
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

ggml_status matmul_id_fallback(const ggml_tensor* node) {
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

} // namespace cv84x6::backend
