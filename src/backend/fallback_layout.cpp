#include "fallback_ops.hpp"
#include "fallback_view.hpp"
#include "capabilities.hpp"
#include "common.hpp"
#include "bf16_neon.hpp"
#include "tensor.hpp"
#include "buffer.hpp"
#include "workers.hpp"
#include "cv84x6/ggml_graph_plan.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cmath>
#include <limits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace cv84x6::backend {

namespace {

inline bool convert_scalar_elem(const uint8_t* in, ggml_type src_type,
                                uint8_t* out, ggml_type dst_type, size_t width) {
    if (src_type == dst_type) {
        std::memcpy(out, in, width);
        return true;
    }
    if (src_type == GGML_TYPE_I32) {
        int32_t x;
        std::memcpy(&x, in, sizeof(x));
        if (dst_type == GGML_TYPE_I64) {
            const int64_t y = x;
            std::memcpy(out, &y, sizeof(y));
        } else {
            write_elem_from_f32(out, dst_type, 0, static_cast<float>(x));
        }
        return true;
    }
    if (dst_type == GGML_TYPE_I32) {
        int64_t x;
        if (src_type == GGML_TYPE_I64) {
            std::memcpy(&x, in, sizeof(x));
        } else {
            const float v = read_elem_as_f32(in, src_type, 0);
            if (!std::isfinite(v) || v < -0x1p31f || v >= 0x1p31f) return false;
            x = static_cast<int64_t>(v);
        }
        if (x < INT32_MIN || x > INT32_MAX) return false;
        const int32_t y = static_cast<int32_t>(x);
        std::memcpy(out, &y, sizeof(y));
        return true;
    }
    write_elem_from_f32(out, dst_type, 0, read_elem_as_f32(in, src_type, 0));
    return true;
}

inline void convert_f32_to_f16_contig(const float* src, uint16_t* dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + i + 4u));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
    }
    for (; i + 4u <= n; i += 4u) {
        float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + i));
        vst1_u16(dst + i, vreinterpret_u16_f16(h0));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_f16(src[i]);
}

inline void convert_f16_to_f32_contig(const uint16_t* src, float* dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4u, vcvt_f32_f16(vget_high_f16(h)));
    }
    for (; i + 4u <= n; i += 4u) {
        float16x4_t h = vreinterpret_f16_u16(vld1_u16(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(h));
    }
#endif
    for (; i < n; ++i) dst[i] = f16_to_f32(src[i]);
}

inline void convert_f32_to_bf16_contig(const float* src, uint16_t* dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        uint16x4_t b0 = detail::round_bf16(vld1q_f32(src + i));
        uint16x4_t b1 = detail::round_bf16(vld1q_f32(src + i + 4u));
        vst1q_u16(dst + i, vcombine_u16(b0, b1));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1_u16(dst + i, detail::round_bf16(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
}

inline void convert_bf16_to_f32_contig(const uint16_t* src, float* dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        uint16x8_t v = vld1q_u16(src + i);
        uint32x4_t lo = vshlq_n_u32(vmovl_u16(vget_low_u16(v)), 16);
        uint32x4_t hi = vshlq_n_u32(vmovl_u16(vget_high_u16(v)), 16);
        vst1q_f32(dst + i, vreinterpretq_f32_u32(lo));
        vst1q_f32(dst + i + 4u, vreinterpretq_f32_u32(hi));
    }
    for (; i + 4u <= n; i += 4u) {
        uint32x4_t lo = vshlq_n_u32(vmovl_u16(vld1_u16(src + i)), 16);
        vst1q_f32(dst + i, vreinterpretq_f32_u32(lo));
    }
#endif
    for (; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

inline bool copy_row_same_shape(const uint8_t* s_row, size_t s_nb0, ggml_type src_type,
                                uint8_t* d_row, size_t d_nb0, ggml_type dst_type,
                                size_t d0, size_t src_w, size_t dst_w) {
    const bool s_contig = (s_nb0 == src_w);
    const bool d_contig = (d_nb0 == dst_w);
    if (src_type == dst_type) {
        if (s_contig && d_contig) {
            std::memcpy(d_row, s_row, d0 * src_w);
            return true;
        }
        if (src_w == 4u) {
            if (d_contig) {
                uint32_t* dp = reinterpret_cast<uint32_t*>(d_row);
                for (size_t i = 0; i < d0; ++i) {
                    uint32_t v;
                    std::memcpy(&v, s_row + i * s_nb0, 4u);
                    dp[i] = v;
                }
            } else if (s_contig) {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(s_row);
                for (size_t i = 0; i < d0; ++i) {
                    std::memcpy(d_row + i * d_nb0, &sp[i], 4u);
                }
            } else {
                const uint8_t* sp = s_row;
                uint8_t* dp = d_row;
                for (size_t i = 0; i < d0; ++i, sp += s_nb0, dp += d_nb0) {
                    std::memcpy(dp, sp, 4u);
                }
            }
            return true;
        }
        if (src_w == 2u) {
            if (d_contig) {
                uint16_t* dp = reinterpret_cast<uint16_t*>(d_row);
                for (size_t i = 0; i < d0; ++i) {
                    uint16_t v;
                    std::memcpy(&v, s_row + i * s_nb0, 2u);
                    dp[i] = v;
                }
            } else {
                const uint8_t* sp = s_row;
                uint8_t* dp = d_row;
                for (size_t i = 0; i < d0; ++i, sp += s_nb0, dp += d_nb0) {
                    std::memcpy(dp, sp, 2u);
                }
            }
            return true;
        }
        const uint8_t* sp = s_row;
        uint8_t* dp = d_row;
        for (size_t i = 0; i < d0; ++i, sp += s_nb0, dp += d_nb0) {
            std::memcpy(dp, sp, src_w);
        }
        return true;
    }

    if (src_type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
        if (s_contig && d_contig) {
            convert_f32_to_f16_contig(reinterpret_cast<const float*>(s_row),
                                      reinterpret_cast<uint16_t*>(d_row), d0);
            return true;
        }
        if (d_contig) {
            uint16_t* dp = reinterpret_cast<uint16_t*>(d_row);
            size_t i = 0;
#if defined(__aarch64__)
            for (; i + 4u <= d0; i += 4u) {
                float tmp[4];
                std::memcpy(&tmp[0], s_row + (i + 0u) * s_nb0, 4u);
                std::memcpy(&tmp[1], s_row + (i + 1u) * s_nb0, 4u);
                std::memcpy(&tmp[2], s_row + (i + 2u) * s_nb0, 4u);
                std::memcpy(&tmp[3], s_row + (i + 3u) * s_nb0, 4u);
                vst1_u16(dp + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(tmp))));
            }
#endif
            for (; i < d0; ++i) {
                float v;
                std::memcpy(&v, s_row + i * s_nb0, 4u);
                dp[i] = f32_to_f16(v);
            }
            return true;
        }
    } else if (src_type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F32 && s_contig && d_contig) {
        convert_f16_to_f32_contig(reinterpret_cast<const uint16_t*>(s_row),
                                  reinterpret_cast<float*>(d_row), d0);
        return true;
    } else if (src_type == GGML_TYPE_F32 && dst_type == GGML_TYPE_BF16 && s_contig && d_contig) {
        convert_f32_to_bf16_contig(reinterpret_cast<const float*>(s_row),
                                   reinterpret_cast<uint16_t*>(d_row), d0);
        return true;
    } else if (src_type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32 && s_contig && d_contig) {
        convert_bf16_to_f32_contig(reinterpret_cast<const uint16_t*>(s_row),
                                   reinterpret_cast<float*>(d_row), d0);
        return true;
    }

    const uint8_t* sp = s_row;
    uint8_t* dp = d_row;
    for (size_t i = 0; i < d0; ++i, sp += s_nb0, dp += d_nb0) {
        if (!convert_scalar_elem(sp, src_type, dp, dst_type, src_w)) return false;
    }
    return true;
}

inline void repeat_row(const uint8_t* s_row, size_t s0, size_t s_nb0,
                       uint8_t* d_row, size_t d0, size_t d_nb0, size_t width) {
    const bool s_contig = (s_nb0 == width);
    const bool d_contig = (d_nb0 == width);
    if (s0 == 1u && d_contig) {
        if (width == 4u) {
            uint32_t v;
            std::memcpy(&v, s_row, 4u);
            uint32_t* dp = reinterpret_cast<uint32_t*>(d_row);
            size_t i = 0;
#if defined(__aarch64__)
            uint32x4_t vv = vdupq_n_u32(v);
            for (; i + 4u <= d0; i += 4u) vst1q_u32(dp + i, vv);
#endif
            for (; i < d0; ++i) dp[i] = v;
            return;
        }
        if (width == 2u) {
            uint16_t v;
            std::memcpy(&v, s_row, 2u);
            uint16_t* dp = reinterpret_cast<uint16_t*>(d_row);
            size_t i = 0;
#if defined(__aarch64__)
            uint16x8_t vv = vdupq_n_u16(v);
            for (; i + 8u <= d0; i += 8u) vst1q_u16(dp + i, vv);
#endif
            for (; i < d0; ++i) dp[i] = v;
            return;
        }
    }
    if (s_contig && d_contig) {
        const size_t chunk = s0 * width;
        for (size_t off = 0; off < d0; off += s0) {
            std::memcpy(d_row + off * width, s_row, chunk);
        }
        return;
    }
    uint8_t* dp = d_row;
    for (size_t off = 0; off < d0; off += s0) {
        const uint8_t* sp = s_row;
        for (size_t i = 0; i < s0; ++i, sp += s_nb0, dp += d_nb0) {
            std::memcpy(dp, sp, width);
        }
    }
}

} // namespace

ggml_status copy_or_repeat(const ggml_tensor* dst) {
    const bool repeat = dst->op == GGML_OP_REPEAT;
    if (!(repeat ? supports_repeat(dst) : supports_copy(dst))) return unsupported_fallback(dst);
    const auto* src = dst->src[0];
    if (ggml_is_empty(dst)) return GGML_STATUS_SUCCESS;

    const size_t src_w = ggml_type_size(src->type);
    const size_t dst_w = ggml_type_size(dst->type);
    const size_t count = static_cast<size_t>(ggml_nelements(dst));

    DirectTensorView src_view, dst_view;
    const bool direct_src = DirectTensorView::try_bind(src, /*for_write=*/false, src_view);
    const bool direct_dst = DirectTensorView::try_bind(dst, /*for_write=*/true, dst_view);
    const bool overlap = direct_src && direct_dst && DirectTensorView::overlaps(src_view, dst_view);

    // Fast path: identical contiguous byte copy (zero heap allocation when non-overlapping).
    if (src->type == dst->type && ggml_is_contiguous(src) && ggml_is_contiguous(dst) &&
        ggml_nbytes(src) == ggml_nbytes(dst)) {
        const size_t nbytes = ggml_nbytes(src);
        if (direct_src && direct_dst) {
            src_view.prepare_read();
            if (!overlap) dst_view.prepare_write();
            if (overlap) {
                std::memmove(dst_view.ptr, src_view.ptr, nbytes);
            } else if (nbytes >= 262144u) {
                g_thread_pool().parallel_for(
                    nbytes, 65536u,
                    [&](size_t b, size_t e) { std::memcpy(dst_view.ptr + b, src_view.ptr + b, e - b); },
                    detail::WorkerPool::host_workers());
            } else {
                std::memcpy(dst_view.ptr, src_view.ptr, nbytes);
            }
            dst_view.commit_write();
            return GGML_STATUS_SUCCESS;
        }
        std::vector<uint8_t> buf(nbytes);
        if (!read_tensor_to_host(src, buf.data(), buf.size())) return GGML_STATUS_FAILED;
        write_tensor_from_host(dst, buf.data(), buf.size());
        return GGML_STATUS_SUCCESS;
    }

    // Acquire input/output byte pointers. Snapshot src when aliased with dst or
    // when direct mapped access is unavailable.
    std::vector<uint8_t> snap_in;
    const uint8_t* in_ptr = nullptr;
    if (direct_src && !overlap) {
        src_view.prepare_read();
        in_ptr = src_view.ptr;
    } else if (direct_src && overlap) {
        src_view.prepare_read();
        const size_t span = static_cast<size_t>(src_view.span_hi - src_view.span_lo);
        snap_in.resize(span);
        std::memcpy(snap_in.data(), src_view.ptr, span);
        in_ptr = snap_in.data();
    } else {
        snap_in = fetch_tensor_bytes(src);
        in_ptr = snap_in.data() + (src->view_src ? src->view_offs : 0u);
    }

    const auto* base = dst->view_src ? dst->view_src : dst;
    std::vector<uint8_t> tmp_out;
    uint8_t* out_ptr = nullptr;
    if (direct_dst) {
        dst_view.prepare_write();
        out_ptr = dst_view.ptr;
    } else {
        tmp_out = dst->view_src || !ggml_is_contiguous(dst)
                      ? fetch_tensor_bytes(base)
                      : std::vector<uint8_t>(ggml_nbytes(dst));
        out_ptr = tmp_out.data() + (dst->view_src ? dst->view_offs : 0u);
    }

    const bool same_shape = (src->ne[0] == dst->ne[0] && src->ne[1] == dst->ne[1] &&
                             src->ne[2] == dst->ne[2] && src->ne[3] == dst->ne[3]);
    const size_t d0 = static_cast<size_t>(dst->ne[0]);
    const size_t d1 = static_cast<size_t>(dst->ne[1]);
    const size_t d2 = static_cast<size_t>(dst->ne[2]);
    const size_t d3 = static_cast<size_t>(dst->ne[3]);
    const size_t total_rows = d3 * d2 * d1;
    std::atomic<bool> failed{false};

    if (repeat) {
        const size_t s0 = static_cast<size_t>(src->ne[0]);
        const size_t s1 = static_cast<size_t>(src->ne[1]);
        const size_t s2 = static_cast<size_t>(src->ne[2]);
        const size_t s3 = static_cast<size_t>(src->ne[3]);
        auto run_rows = [&](size_t r_begin, size_t r_end) {
            size_t i1 = r_begin % d1;
            size_t tmp = r_begin / d1;
            size_t i2 = tmp % d2;
            size_t i3 = tmp / d2;
            size_t si1 = i1 % s1, si2 = i2 % s2, si3 = i3 % s3;
            for (size_t r = r_begin; r < r_end; ++r) {
                const uint8_t* sr = in_ptr + si3 * src->nb[3] + si2 * src->nb[2] + si1 * src->nb[1];
                uint8_t* dr = out_ptr + i3 * dst->nb[3] + i2 * dst->nb[2] + i1 * dst->nb[1];
                repeat_row(sr, s0, src->nb[0], dr, d0, dst->nb[0], src_w);
                if (++si1 == s1) si1 = 0;
                if (++i1 == d1) {
                    i1 = 0;
                    si1 = 0;
                    if (++si2 == s2) si2 = 0;
                    if (++i2 == d2) {
                        i2 = 0;
                        si2 = 0;
                        ++i3;
                        if (++si3 == s3) si3 = 0;
                    }
                }
            }
        };
        if (count >= 16384u && total_rows > 1u) {
            const size_t grain = std::max<size_t>(1u, 4096u / std::max<size_t>(1u, d0));
            g_thread_pool().parallel_for(total_rows, grain, run_rows, detail::WorkerPool::host_workers());
        } else {
            run_rows(0u, total_rows);
        }
    } else if (same_shape) {
        // Contiguous 1D fast path for pure dtype conversion (e.g. F32 <-> F16 / BF16).
        if (ggml_is_contiguous(src) && ggml_is_contiguous(dst)) {
            auto run_chunk = [&](size_t b, size_t e) {
                if (failed.load(std::memory_order_relaxed)) return;
                if (!copy_row_same_shape(in_ptr + b * src_w, src_w, src->type,
                                         out_ptr + b * dst_w, dst_w, dst->type,
                                         e - b, src_w, dst_w)) {
                    failed.store(true, std::memory_order_relaxed);
                }
            };
            if (count >= 16384u) {
                g_thread_pool().parallel_for(count, 4096u, run_chunk, detail::WorkerPool::host_workers());
            } else {
                run_chunk(0u, count);
            }
        } else {
            auto run_rows = [&](size_t r_begin, size_t r_end) {
                size_t i1 = r_begin % d1;
                size_t tmp = r_begin / d1;
                size_t i2 = tmp % d2;
                size_t i3 = tmp / d2;
                for (size_t r = r_begin; r < r_end; ++r) {
                    if (failed.load(std::memory_order_relaxed)) return;
                    const uint8_t* sr = in_ptr + i3 * src->nb[3] + i2 * src->nb[2] + i1 * src->nb[1];
                    uint8_t* dr = out_ptr + i3 * dst->nb[3] + i2 * dst->nb[2] + i1 * dst->nb[1];
                    if (!copy_row_same_shape(sr, src->nb[0], src->type,
                                             dr, dst->nb[0], dst->type,
                                             d0, src_w, dst_w)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    if (++i1 == d1) {
                        i1 = 0;
                        if (++i2 == d2) {
                            i2 = 0;
                            ++i3;
                        }
                    }
                }
            };
            if (count >= 16384u && total_rows > 1u) {
                const size_t grain = std::max<size_t>(1u, 4096u / std::max<size_t>(1u, d0));
                g_thread_pool().parallel_for(total_rows, grain, run_rows, detail::WorkerPool::host_workers());
            } else {
                run_rows(0u, total_rows);
            }
        }
    } else {
        // Cross-shape CPY/CONT: two independent 4D odometers (zero div/mod).
        const size_t s0 = static_cast<size_t>(src->ne[0]);
        const size_t s1 = static_cast<size_t>(src->ne[1]);
        const size_t s2 = static_cast<size_t>(src->ne[2]);
        size_t si0 = 0, si1 = 0, si2 = 0, si3 = 0;
        size_t di0 = 0, di1 = 0, di2 = 0, di3 = 0;
        for (size_t i = 0; i < count; ++i) {
            const uint8_t* sp = in_ptr + si3 * src->nb[3] + si2 * src->nb[2] +
                                si1 * src->nb[1] + si0 * src->nb[0];
            uint8_t* dp = out_ptr + di3 * dst->nb[3] + di2 * dst->nb[2] +
                          di1 * dst->nb[1] + di0 * dst->nb[0];
            if (!convert_scalar_elem(sp, src->type, dp, dst->type, src_w)) {
                failed.store(true, std::memory_order_relaxed);
                break;
            }
            if (++si0 == s0) {
                si0 = 0;
                if (++si1 == s1) {
                    si1 = 0;
                    if (++si2 == s2) { si2 = 0; ++si3; }
                }
            }
            if (++di0 == d0) {
                di0 = 0;
                if (++di1 == d1) {
                    di1 = 0;
                    if (++di2 == d2) { di2 = 0; ++di3; }
                }
            }
        }
    }

    if (failed.load(std::memory_order_relaxed)) return GGML_STATUS_FAILED;
    if (direct_dst) {
        dst_view.commit_write();
    } else {
        write_tensor_from_host(base, tmp_out.data(), tmp_out.size());
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status depthwise_fallback(const ggml_tensor* dst) {
    if (!supports_depthwise(dst)) return unsupported_fallback(dst);
    const ggml_tensor* tk = dst->src[0];
    const ggml_tensor* tx = dst->src[1];
    DirectTensorView kv, xv, dv;
    const bool dk = tk->type == GGML_TYPE_F32 && ggml_is_contiguous(tk) &&
                    DirectTensorView::try_bind(tk, false, kv);
    const bool dx = tx->type == GGML_TYPE_F32 && ggml_is_contiguous(tx) &&
                    DirectTensorView::try_bind(tx, false, xv);
    const bool dd = dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
                    DirectTensorView::try_bind(dst, true, dv) &&
                    (!dk || !DirectTensorView::overlaps(kv, dv)) &&
                    (!dx || !DirectTensorView::overlaps(xv, dv));
    std::vector<float> k_own, x_own, out_own;
    const float* kp = nullptr;
    const float* xp = nullptr;
    if (dk) { kv.prepare_read(); kp = reinterpret_cast<const float*>(kv.ptr); }
    else { k_own = fetch_tensor_as_f32_flat(tk); kp = k_own.data(); }
    if (dx) { xv.prepare_read(); xp = reinterpret_cast<const float*>(xv.ptr); }
    else { x_own = fetch_tensor_as_f32_flat(tx); xp = x_own.data(); }

    const auto* k = tk->ne;
    const auto* x = tx->ne;
    const auto* p = dst->op_params;
    const int64_t ow_n = dst->ne[0], oh_n = dst->ne[1], C = x[2], B = x[3];
    float* out_p = nullptr;
    if (dd) { dv.prepare_write(); out_p = reinterpret_cast<float*>(dv.ptr); }
    else { out_own.assign(static_cast<size_t>(ggml_nelements(dst)), 0.0f); out_p = out_own.data(); }

    const size_t total_bc = static_cast<size_t>(B * C);
    const bool fast_1d = (k[1] == 1 && oh_n == 1 && x[1] == 1 && p[0] == 1 && p[2] == 0 && p[4] == 1);
    auto run_bc = [&](size_t bc_begin, size_t bc_end) {
        for (size_t bc = bc_begin; bc < bc_end; ++bc) {
            const int64_t c = static_cast<int64_t>(bc) % C;
            const float* kb = kp + static_cast<size_t>(c * k[1] * k[0]);
            const float* xb = xp + bc * static_cast<size_t>(x[1] * x[0]);
            float* ob = out_p + bc * static_cast<size_t>(oh_n * ow_n);
            if (fast_1d) {
                const int64_t kw = k[0];
                int64_t ox = 0;
#if defined(__aarch64__)
                for (; ox + 4 <= ow_n; ox += 4) {
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (int64_t kx = 0; kx < kw; ++kx) {
                        acc = vfmaq_f32(acc, vld1q_f32(xb + ox + kx), vdupq_n_f32(kb[kx]));
                    }
                    vst1q_f32(ob + ox, acc);
                }
#endif
                for (; ox < ow_n; ++ox) {
                    float acc = 0.0f;
                    for (int64_t kx = 0; kx < kw; ++kx) acc += xb[ox + kx] * kb[kx];
                    ob[ox] = acc;
                }
            } else {
                for (int64_t oy = 0; oy < oh_n; ++oy) {
                    float* orow = ob + static_cast<size_t>(oy * ow_n);
                    for (int64_t ox = 0; ox < ow_n; ++ox) {
                        float acc = 0.0f;
                        for (int64_t ky = 0; ky < k[1]; ++ky) {
                            const int64_t iy = oy * p[1] - p[3] + ky * p[5];
                            if (iy < 0 || iy >= x[1]) continue;
                            const float* xrow = xb + static_cast<size_t>(iy * x[0]);
                            const float* krow = kb + static_cast<size_t>(ky * k[0]);
                            for (int64_t kx = 0; kx < k[0]; ++kx) {
                                const int64_t ix = ox * p[0] - p[2] + kx * p[4];
                                if (ix < 0 || ix >= x[0]) continue;
                                acc += xrow[ix] * krow[kx];
                            }
                        }
                        orow[ox] = acc;
                    }
                }
            }
        }
    };
    if (total_bc >= 4u && static_cast<size_t>(ggml_nelements(dst)) >= 4096u) {
        g_thread_pool().parallel_for(total_bc, 4u, run_bc, detail::WorkerPool::host_workers());
    } else {
        run_bc(0u, total_bc);
    }
    if (dd) dv.commit_write();
    else store_f32_to_tensor(dst, out_own);
    return GGML_STATUS_SUCCESS;
}

ggml_status pad_fallback(const ggml_tensor* node) {
    const ggml_tensor* ts = node->src[0];
    DirectTensorView sv, dv;
    const bool ds = ts->type == GGML_TYPE_F32 && ggml_is_contiguous(ts) &&
                    DirectTensorView::try_bind(ts, false, sv);
    const bool dd = node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                    DirectTensorView::try_bind(node, true, dv) &&
                    (!ds || !DirectTensorView::overlaps(sv, dv));
    std::vector<float> s_own, out_own;
    const float* sp = nullptr;
    if (ds) { sv.prepare_read(); sp = reinterpret_cast<const float*>(sv.ptr); }
    else { s_own = fetch_tensor_as_f32_flat(ts); sp = s_own.data(); }

    const int64_t s0 = ts->ne[0], s1 = ts->ne[1], s2 = ts->ne[2], s3 = ts->ne[3];
    const int64_t d0 = node->ne[0], d1 = node->ne[1], d2 = node->ne[2], d3 = node->ne[3];
    const int32_t lp0 = op_param_i32(node, 0);
    const int32_t lp1 = op_param_i32(node, 2);
    const int32_t lp2 = op_param_i32(node, 4);
    const int32_t lp3 = op_param_i32(node, 6);
    const size_t total = static_cast<size_t>(d0 * d1 * d2 * d3);
    float* out_p = nullptr;
    if (dd) { dv.prepare_write(); out_p = reinterpret_cast<float*>(dv.ptr); std::memset(out_p, 0, total * sizeof(float)); }
    else { out_own.assign(total, 0.0f); out_p = out_own.data(); }

    const int64_t i0_lo = std::max<int64_t>(0, -static_cast<int64_t>(lp0));
    const int64_t i0_hi = std::min<int64_t>(s0, d0 - static_cast<int64_t>(lp0));
    if (i0_hi > i0_lo) {
        const size_t copy_elems = static_cast<size_t>(i0_hi - i0_lo);
        for (int64_t i3 = 0; i3 < s3; ++i3) {
            const int64_t o3 = i3 + lp3;
            if (o3 < 0 || o3 >= d3) continue;
            for (int64_t i2 = 0; i2 < s2; ++i2) {
                const int64_t o2 = i2 + lp2;
                if (o2 < 0 || o2 >= d2) continue;
                for (int64_t i1 = 0; i1 < s1; ++i1) {
                    const int64_t o1 = i1 + lp1;
                    if (o1 < 0 || o1 >= d1) continue;
                    const float* srow = sp + static_cast<size_t>(((i3 * s2 + i2) * s1 + i1) * s0 + i0_lo);
                    float* drow = out_p + static_cast<size_t>(((o3 * d2 + o2) * d1 + o1) * d0 + (i0_lo + lp0));
                    std::memcpy(drow, srow, copy_elems * sizeof(float));
                }
            }
        }
    }
    if (dd) dv.commit_write();
    else store_f32_to_tensor(node, out_own);
    return GGML_STATUS_SUCCESS;
}

ggml_status concat_fallback(const ggml_tensor* node) {
    const ggml_tensor* ta = node->src[0];
    const ggml_tensor* tb = node->src[1];
    const int32_t dim = op_param_i32(node, 0);
    const size_t a0 = static_cast<size_t>(ta->ne[0]), a1 = static_cast<size_t>(ta->ne[1]),
                 a2 = static_cast<size_t>(ta->ne[2]);
    const size_t b0 = static_cast<size_t>(tb->ne[0]), b1 = static_cast<size_t>(tb->ne[1]),
                 b2 = static_cast<size_t>(tb->ne[2]);
    const size_t d0 = static_cast<size_t>(node->ne[0]), d1 = static_cast<size_t>(node->ne[1]),
                 d2 = static_cast<size_t>(node->ne[2]), d3 = static_cast<size_t>(node->ne[3]);
    const size_t total = d0 * d1 * d2 * d3;
    if (total == 0u) return GGML_STATUS_SUCCESS;

    DirectTensorView va, vb, vd;
    const bool direct_a = ta->type == GGML_TYPE_F32 && ggml_is_contiguous(ta) &&
                          DirectTensorView::try_bind(ta, false, va);
    const bool direct_b = tb->type == GGML_TYPE_F32 && ggml_is_contiguous(tb) &&
                          DirectTensorView::try_bind(tb, false, vb);
    const bool direct_d = node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                          DirectTensorView::try_bind(node, true, vd) &&
                          (!direct_a || !DirectTensorView::overlaps(va, vd)) &&
                          (!direct_b || !DirectTensorView::overlaps(vb, vd));

    std::vector<float> a_buf, b_buf, out_buf;
    const float* ap = nullptr;
    const float* bp = nullptr;
    float* dp = nullptr;
    if (direct_a) { va.prepare_read(); ap = reinterpret_cast<const float*>(va.ptr); }
    else { a_buf = fetch_tensor_as_f32_flat(ta); ap = a_buf.data(); }
    if (direct_b) { vb.prepare_read(); bp = reinterpret_cast<const float*>(vb.ptr); }
    else { b_buf = fetch_tensor_as_f32_flat(tb); bp = b_buf.data(); }
    if (direct_d) { vd.prepare_write(); dp = reinterpret_cast<float*>(vd.ptr); }
    else { out_buf.resize(total, 0.0f); dp = out_buf.data(); }

    const size_t rows = d3 * d2 * d1;
    auto run_rows = [&](size_t r_begin, size_t r_end) {
        size_t i1 = r_begin % d1;
        size_t tmp = r_begin / d1;
        size_t i2 = tmp % d2;
        size_t i3 = tmp / d2;
        for (size_t r = r_begin; r < r_end; ++r) {
            float* dst_row = dp + r * d0;
            if (dim == 0) {
                std::memcpy(dst_row, ap + ((i3 * a2 + i2) * a1 + i1) * a0, a0 * sizeof(float));
                std::memcpy(dst_row + a0, bp + ((i3 * b2 + i2) * b1 + i1) * b0, b0 * sizeof(float));
            } else if (dim == 1) {
                if (i1 < a1) {
                    std::memcpy(dst_row, ap + ((i3 * a2 + i2) * a1 + i1) * a0, d0 * sizeof(float));
                } else {
                    std::memcpy(dst_row, bp + ((i3 * b2 + i2) * b1 + (i1 - a1)) * b0, d0 * sizeof(float));
                }
            } else if (dim == 2) {
                if (i2 < a2) {
                    std::memcpy(dst_row, ap + ((i3 * a2 + i2) * a1 + i1) * a0, d0 * sizeof(float));
                } else {
                    std::memcpy(dst_row, bp + ((i3 * b2 + (i2 - a2)) * b1 + i1) * b0, d0 * sizeof(float));
                }
            } else if (dim == 3) {
                const size_t a3 = static_cast<size_t>(ta->ne[3]);
                if (i3 < a3) {
                    std::memcpy(dst_row, ap + ((i3 * a2 + i2) * a1 + i1) * a0, d0 * sizeof(float));
                } else {
                    std::memcpy(dst_row, bp + (((i3 - a3) * b2 + i2) * b1 + i1) * b0, d0 * sizeof(float));
                }
            }
            if (++i1 == d1) {
                i1 = 0;
                if (++i2 == d2) {
                    i2 = 0;
                    ++i3;
                }
            }
        }
    };
    if (total >= 32768u && rows > 1u) {
        const size_t grain = std::max<size_t>(1u, 8192u / std::max<size_t>(1u, d0));
        g_thread_pool().parallel_for(rows, grain, run_rows, detail::WorkerPool::host_workers());
    } else {
        run_rows(0u, rows);
    }

    if (direct_d) {
        vd.commit_write();
    } else {
        store_f32_to_tensor(node, out_buf);
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status rope_fallback(const ggml_tensor* node) {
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

ggml_status set_rows_fallback(const ggml_tensor* node) {
    // node = set_rows(src=src[0], row_idxs=src[1], dst=src[2])
    const ggml_tensor* src_t = node->src[0];
    const ggml_tensor* idx_t = node->src[1];
    const ggml_tensor* dst_t = node->src[2];
    const size_t D = static_cast<size_t>(src_t->ne[0]);
    const size_t ne01 = static_cast<size_t>(src_t->ne[1]);
    const size_t ne02 = static_cast<size_t>(src_t->ne[2]);
    const size_t ne03 = static_cast<size_t>(src_t->ne[3]);
    const size_t ne10 = static_cast<size_t>(idx_t->ne[0]);
    const size_t ne11 = static_cast<size_t>(idx_t->ne[1]);
    const size_t ne12 = static_cast<size_t>(idx_t->ne[2]);
    const size_t dst_ne1 = static_cast<size_t>(dst_t->ne[1]);
    const size_t dst_ne2 = static_cast<size_t>(dst_t->ne[2]);

    // Fast in-place row-wise update via DirectTensorView: avoids copying the entire
    // KV cache (several MB) in and out on every single-token decode step.
    const bool in_place_node = (node == dst_t || node->view_src == dst_t || node->data == dst_t->data);
    const ggml_type dt = dst_t->type;
    const bool fast_dtype = (dt == GGML_TYPE_F32 || dt == GGML_TYPE_F16 || dt == GGML_TYPE_BF16);
    DirectTensorView dst_view;
    if (in_place_node && fast_dtype && dst_t->nb[0] == ggml_type_size(dt) &&
        DirectTensorView::try_bind(dst_t, /*for_write=*/true, dst_view)) {
        auto vals = fetch_tensor_as_f32_flat(src_t);
        auto idxs = fetch_tensor_i64_flat(idx_t);
        const size_t row_bytes = D * ggml_type_size(dt);
        for (size_t i3 = 0; i3 < ne03; ++i3) {
            const size_t i12 = (ne12 > 0) ? (i3 % ne12) : 0;
            for (size_t i2 = 0; i2 < ne02; ++i2) {
                const size_t i11 = (ne11 > 0) ? (i2 % ne11) : 0;
                for (size_t i = 0; i < ne01; ++i) {
                    const size_t idx_pos = (i12 * ne11 + i11) * ne10 + i;
                    if (idx_pos >= idxs.size()) return GGML_STATUS_FAILED;
                    const int64_t ri = idxs[idx_pos];
                    if (ri < 0 || static_cast<size_t>(ri) >= dst_ne1) return GGML_STATUS_FAILED;
                    const size_t rel = i3 * dst_t->nb[3] + i2 * dst_t->nb[2] + static_cast<size_t>(ri) * dst_t->nb[1];
                    const size_t src_row = (i3 * ne02 + i2) * ne01 + i;
                    const float* sp = vals.data() + src_row * D;
                    uint8_t* dp = dst_view.ptr + rel;
#ifdef CV84X6_ENABLE_BMLIB
                    if (dst_view.bctx && row_bytes > 0u) {
                        const uint64_t abs_off = dst_view.span_lo + rel;
                        if ((abs_off & 63ULL) != 0ULL || (row_bytes & 63u) != 0u) {
                            dst_view.bctx->ion.invalidate(static_cast<size_t>(abs_off), row_bytes);
                        }
                    }
#endif
                    if (dt == GGML_TYPE_F32) {
                        std::memcpy(dp, sp, row_bytes);
                    } else if (dt == GGML_TYPE_F16) {
                        convert_f32_to_f16_contig(sp, reinterpret_cast<uint16_t*>(dp), D);
                    } else {
                        convert_f32_to_bf16_contig(sp, reinterpret_cast<uint16_t*>(dp), D);
                    }
#ifdef CV84X6_ENABLE_BMLIB
                    if (dst_view.bctx && row_bytes > 0u) {
                        dst_view.bctx->ion.flush(static_cast<size_t>(dst_view.span_lo + rel), row_bytes);
                    }
#endif
                    if (dst_view.bctx && row_bytes > 0u) {
                        std::lock_guard<std::mutex> lk(dst_view.bctx->mu);
                        dst_view.bctx->invalidate_writes(dst_view.span_lo + rel, row_bytes);
                    }
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    auto vals = fetch_tensor_as_f32_flat(src_t);
    auto dst = fetch_tensor_as_f32_flat(dst_t);
    auto idxs = fetch_tensor_i64_flat(idx_t);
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
    store_f32_to_tensor(dst_t, dst);
    if (node != dst_t && node->view_src == nullptr) {
        store_f32_to_tensor(node, dst);
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status im2col_fallback(const ggml_tensor* node) {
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
    const size_t total_patches = static_cast<size_t>(N * OH * OW);
    std::vector<float> out(total_patches * static_cast<size_t>(CH), 0.0f);
    auto run_patches = [&](size_t p_begin, size_t p_end) {
        for (size_t p = p_begin; p < p_end; ++p) {
            const int64_t ox = static_cast<int64_t>(p % static_cast<size_t>(OW));
            const size_t t1 = p / static_cast<size_t>(OW);
            const int64_t oy = static_cast<int64_t>(t1 % static_cast<size_t>(OH));
            const int64_t in = static_cast<int64_t>(t1 / static_cast<size_t>(OH));
            float* dst = out.data() + p * static_cast<size_t>(CH);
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
    };
    if (total_patches >= 64u) {
        g_thread_pool().parallel_for(total_patches, 16u, run_patches, detail::WorkerPool::host_workers());
    } else {
        run_patches(0u, total_patches);
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status im2col_3d_fallback(const ggml_tensor* node) {
    auto img = fetch_tensor_as_f32_flat(node->src[1]);
    const int32_t s0 = op_param_i32(node, 0);
    const int32_t s1 = op_param_i32(node, 1);
    const int32_t s2 = op_param_i32(node, 2);
    const int32_t p0 = op_param_i32(node, 3);
    const int32_t p1 = op_param_i32(node, 4);
    const int32_t p2 = op_param_i32(node, 5);
    const int32_t d0 = op_param_i32(node, 6);
    const int32_t d1 = op_param_i32(node, 7);
    const int32_t d2 = op_param_i32(node, 8);
    const int64_t IC = op_param_i32(node, 9);
    if (IC <= 0) return unsupported_fallback(node);
    const int64_t N = node->src[1]->ne[3] / IC;
    const int64_t ID = node->src[1]->ne[2];
    const int64_t IH = node->src[1]->ne[1];
    const int64_t IW = node->src[1]->ne[0];
    const int64_t KD = node->src[0]->ne[2];
    const int64_t KH = node->src[0]->ne[1];
    const int64_t KW = node->src[0]->ne[0];
    const int64_t OD = (N > 0) ? (node->ne[3] / N) : 0;
    const int64_t OH = node->ne[2];
    const int64_t OW = node->ne[1];
    const int64_t CH = IC * KD * KH * KW;
    const size_t total_patches = static_cast<size_t>(N * OD * OH * OW);
    std::vector<float> out(total_patches * static_cast<size_t>(CH), 0.0f);
    auto run_patches = [&](size_t p_begin, size_t p_end) {
        for (size_t p = p_begin; p < p_end; ++p) {
            const int64_t ox = static_cast<int64_t>(p % static_cast<size_t>(OW));
            const size_t t1 = p / static_cast<size_t>(OW);
            const int64_t oy = static_cast<int64_t>(t1 % static_cast<size_t>(OH));
            const size_t t2 = t1 / static_cast<size_t>(OH);
            const int64_t oz = static_cast<int64_t>(t2 % static_cast<size_t>(OD));
            const int64_t in = static_cast<int64_t>(t2 / static_cast<size_t>(OD));
            float* dst = out.data() + p * static_cast<size_t>(CH);
            size_t idx = 0;
            for (int64_t ic = 0; ic < IC; ++ic) {
                const float* src_ic = img.data() + static_cast<size_t>((in * IC + ic) * ID * IH * IW);
                for (int64_t kz = 0; kz < KD; ++kz) {
                    const int64_t iz = oz * s2 + kz * d2 - p2;
                    for (int64_t ky = 0; ky < KH; ++ky) {
                        const int64_t iy = oy * s1 + ky * d1 - p1;
                        for (int64_t kx = 0; kx < KW; ++kx) {
                            const int64_t ix = ox * s0 + kx * d0 - p0;
                            dst[idx++] = (iz >= 0 && iz < ID && iy >= 0 && iy < IH && ix >= 0 && ix < IW)
                                             ? src_ic[static_cast<size_t>((iz * IH + iy) * IW + ix)]
                                             : 0.0f;
                        }
                    }
                }
            }
        }
    };
    if (total_patches >= 64u) {
        g_thread_pool().parallel_for(total_patches, 16u, run_patches, detail::WorkerPool::host_workers());
    } else {
        run_patches(0u, total_patches);
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status conv_3d_fallback(const ggml_tensor* node) {
    auto kernel = fetch_tensor_as_f32_flat(node->src[0]);
    auto img = fetch_tensor_as_f32_flat(node->src[1]);
    const int32_t s0 = op_param_i32(node, 0);
    const int32_t s1 = op_param_i32(node, 1);
    const int32_t s2 = op_param_i32(node, 2);
    const int32_t p0 = op_param_i32(node, 3);
    const int32_t p1 = op_param_i32(node, 4);
    const int32_t p2 = op_param_i32(node, 5);
    const int32_t d0 = op_param_i32(node, 6);
    const int32_t d1 = op_param_i32(node, 7);
    const int32_t d2 = op_param_i32(node, 8);
    const int64_t IC = op_param_i32(node, 9);
    const int64_t N = op_param_i32(node, 10);
    const int64_t OC = op_param_i32(node, 11);
    const int64_t IW = node->src[1]->ne[0], IH = node->src[1]->ne[1], ID = node->src[1]->ne[2];
    const int64_t KW = node->src[0]->ne[0], KH = node->src[0]->ne[1], KD = node->src[0]->ne[2];
    const int64_t OW = node->ne[0], OH = node->ne[1], OD = node->ne[2];
    std::vector<float> out(static_cast<size_t>(N * OC * OD * OH * OW), 0.0f);
    const size_t total_oc = static_cast<size_t>(N * OC);
    auto run_oc = [&](size_t b_begin, size_t b_end) {
        for (size_t bi = b_begin; bi < b_end; ++bi) {
            const int64_t in = static_cast<int64_t>(bi / static_cast<size_t>(OC));
            const int64_t oc = static_cast<int64_t>(bi % static_cast<size_t>(OC));
            float* dst_vol = out.data() + bi * static_cast<size_t>(OD * OH * OW);
            const float* k_oc = kernel.data() + static_cast<size_t>(oc * IC * KD * KH * KW);
            for (int64_t oz = 0; oz < OD; ++oz) {
                for (int64_t oy = 0; oy < OH; ++oy) {
                    for (int64_t ox = 0; ox < OW; ++ox) {
                        double acc = 0.0;
                        for (int64_t ic = 0; ic < IC; ++ic) {
                            const float* src_ic = img.data() + static_cast<size_t>((in * IC + ic) * ID * IH * IW);
                            const float* k_ic = k_oc + static_cast<size_t>(ic * KD * KH * KW);
                            for (int64_t kz = 0; kz < KD; ++kz) {
                                const int64_t iz = oz * s2 + kz * d2 - p2;
                                if (iz < 0 || iz >= ID) continue;
                                for (int64_t ky = 0; ky < KH; ++ky) {
                                    const int64_t iy = oy * s1 + ky * d1 - p1;
                                    if (iy < 0 || iy >= IH) continue;
                                    for (int64_t kx = 0; kx < KW; ++kx) {
                                        const int64_t ix = ox * s0 + kx * d0 - p0;
                                        if (ix < 0 || ix >= IW) continue;
                                        acc += static_cast<double>(src_ic[static_cast<size_t>((iz * IH + iy) * IW + ix)]) *
                                               static_cast<double>(k_ic[static_cast<size_t>((kz * KH + ky) * KW + kx)]);
                                    }
                                }
                            }
                        }
                        dst_vol[static_cast<size_t>((oz * OH + oy) * OW + ox)] = static_cast<float>(acc);
                    }
                }
            }
        }
    };
    if (total_oc >= 2u && (OD * OH * OW * IC * KD * KH * KW) >= 4096) {
        g_thread_pool().parallel_for(total_oc, 1u, run_oc, detail::WorkerPool::host_workers());
    } else {
        run_oc(0u, total_oc);
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status conv_transpose_1d_fallback(const ggml_tensor* node) {
    auto kernel = fetch_tensor_as_f32_flat(node->src[0]); // [K, Cout, Cin]
    auto src = fetch_tensor_as_f32_flat(node->src[1]);    // [Lin, Cin]
    const int64_t K = node->src[0]->ne[0];
    const int64_t Cout = node->src[0]->ne[1];
    const int64_t Cin = node->src[0]->ne[2];
    const int64_t Lin = node->src[1]->ne[0];
    const int64_t Lout = node->ne[0];
    const int32_t s0 = op_param_i32(node, 0);
    std::vector<float> out(static_cast<size_t>(Cout * Lout), 0.0f);
    auto run_cout = [&](size_t c_begin, size_t c_end) {
        for (size_t co = c_begin; co < c_end; ++co) {
            float* dst_row = out.data() + co * static_cast<size_t>(Lout);
            for (int64_t ci = 0; ci < Cin; ++ci) {
                const float* src_row = src.data() + static_cast<size_t>(ci * Lin);
                const float* k_row = kernel.data() + static_cast<size_t>((ci * Cout + static_cast<int64_t>(co)) * K);
                for (int64_t t = 0; t < Lin; ++t) {
                    const float sv = src_row[t];
                    const int64_t base = t * s0;
                    for (int64_t k = 0; k < K; ++k) {
                        dst_row[base + k] += sv * k_row[k];
                    }
                }
            }
        }
    };
    if (Cout >= 4 && (Lin * Cin * K) >= 4096) {
        g_thread_pool().parallel_for(static_cast<size_t>(Cout), 2u, run_cout, detail::WorkerPool::host_workers());
    } else {
        run_cout(0u, static_cast<size_t>(Cout));
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status pool_1d_fallback(const ggml_tensor* node) {
    if (!node || !node->src[0] || node->type != GGML_TYPE_F32) return unsupported_fallback(node);
    const ggml_tensor* src_t = node->src[0];
    if (src_t->type != GGML_TYPE_F32 && src_t->type != GGML_TYPE_F16) return unsupported_fallback(node);
    const int32_t pop = op_param_i32(node, 0);
    const int32_t k0 = op_param_i32(node, 1);
    const int32_t s0 = op_param_i32(node, 2);
    const int32_t p0 = op_param_i32(node, 3);
    if ((pop != static_cast<int32_t>(GGML_OP_POOL_AVG) &&
         pop != static_cast<int32_t>(GGML_OP_POOL_MAX)) ||
        k0 <= 0 || s0 <= 0 || p0 < 0) {
        return unsupported_fallback(node);
    }

    const auto src = fetch_tensor_as_f32_flat(src_t);
    const int64_t iw = src_t->ne[0];
    const int64_t ow = node->ne[0];
    const int64_t nr = ggml_nrows(src_t);
    std::vector<float> out(static_cast<size_t>(nr * ow), 0.0f);
    const bool is_avg = (pop == static_cast<int32_t>(GGML_OP_POOL_AVG));

    for (int64_t ir = 0; ir < nr; ++ir) {
        const float* srow = src.data() + static_cast<size_t>(ir * iw);
        float* drow = out.data() + static_cast<size_t>(ir * ow);
        for (int64_t x = 0; x < ow; ++x) {
            float res = is_avg ? 0.0f : -std::numeric_limits<float>::max();
            int count = 0;
            const int64_t base = x * s0 - p0;
            for (int32_t ki = 0; ki < k0; ++ki) {
                const int64_t j = base + ki;
                if (j < 0 || j >= iw) continue;
                const float v = srow[j];
                if (is_avg) res += v;
                else res = std::max(v, res);
                ++count;
            }
            if (is_avg) {
                res = (count > 0) ? (res / static_cast<float>(count)) : 0.0f;
            }
            drow[x] = res;
        }
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status pool_2d_fallback(const ggml_tensor* node) {
    if (!node || !node->src[0] || node->type != GGML_TYPE_F32) return unsupported_fallback(node);
    const ggml_tensor* src_t = node->src[0];
    if (src_t->type != GGML_TYPE_F32 && src_t->type != GGML_TYPE_F16) return unsupported_fallback(node);
    const int32_t pop = op_param_i32(node, 0);
    const int32_t k0 = op_param_i32(node, 1);
    const int32_t k1 = op_param_i32(node, 2);
    const int32_t s0 = op_param_i32(node, 3);
    const int32_t s1 = op_param_i32(node, 4);
    const int32_t p0 = op_param_i32(node, 5);
    const int32_t p1 = op_param_i32(node, 6);
    if ((pop != static_cast<int32_t>(GGML_OP_POOL_AVG) &&
         pop != static_cast<int32_t>(GGML_OP_POOL_MAX)) ||
        k0 <= 0 || k1 <= 0 || s0 <= 0 || s1 <= 0 || p0 < 0 || p1 < 0) {
        return unsupported_fallback(node);
    }

    const auto src = fetch_tensor_as_f32_flat(src_t);
    const int64_t iw = src_t->ne[0];
    const int64_t ih = src_t->ne[1];
    const int64_t ow = node->ne[0];
    const int64_t oh = node->ne[1];
    const int64_t planes = node->ne[2] * node->ne[3];
    const size_t in_plane = static_cast<size_t>(ih * iw);
    const size_t out_plane = static_cast<size_t>(oh * ow);
    std::vector<float> out(static_cast<size_t>(planes) * out_plane, 0.0f);
    const bool is_avg = (pop == static_cast<int32_t>(GGML_OP_POOL_AVG));
    const float inv_ka = 1.0f / static_cast<float>(k0 * k1);

    auto run_planes = [&](size_t pb, size_t pe) {
        for (size_t pl = pb; pl < pe; ++pl) {
            const float* sp = src.data() + pl * in_plane;
            float* dp = out.data() + pl * out_plane;
            for (int64_t oy = 0; oy < oh; ++oy) {
                const int64_t iy0 = oy * s1 - p1;
                const int64_t ky_lo = std::max<int64_t>(0, -iy0);
                const int64_t ky_hi = std::min<int64_t>(k1, ih - iy0);
                float* drow = dp + static_cast<size_t>(oy * ow);
                for (int64_t ox = 0; ox < ow; ++ox) {
                    const int64_t ix0 = ox * s0 - p0;
                    const int64_t kx_lo = std::max<int64_t>(0, -ix0);
                    const int64_t kx_hi = std::min<int64_t>(k0, iw - ix0);
                    float res = is_avg ? 0.0f : -std::numeric_limits<float>::max();
                    for (int64_t ky = ky_lo; ky < ky_hi; ++ky) {
                        const float* srow = sp + static_cast<size_t>((iy0 + ky) * iw);
                        for (int64_t kx = kx_lo; kx < kx_hi; ++kx) {
                            const float v = srow[ix0 + kx];
                            if (is_avg) res += v * inv_ka;
                            else res = std::max(res, v);
                        }
                    }
                    drow[ox] = res;
                }
            }
        }
    };
    if (planes >= 8 && static_cast<size_t>(planes) * out_plane * static_cast<size_t>(k0 * k1) >= 65536u) {
        g_thread_pool().parallel_for(static_cast<size_t>(planes), 4u, run_planes, detail::WorkerPool::host_workers());
    } else {
        run_planes(0u, static_cast<size_t>(planes));
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status upscale_fallback(const ggml_tensor* node) {
    if (!supports_bilinear(node)) return unsupported_fallback(node);
    auto src = fetch_tensor_as_f32_flat(node->src[0]);
    const int32_t mode = op_param_i32(node, 0);
    const bool align_corners = (mode & static_cast<int32_t>(GGML_SCALE_FLAG_ALIGN_CORNERS)) != 0;
    const bool antialias = (mode & static_cast<int32_t>(GGML_SCALE_FLAG_ANTIALIAS)) != 0;
    const int64_t sw = node->src[0]->ne[0];
    const int64_t sh = node->src[0]->ne[1];
    const int64_t C = node->ne[2] * node->ne[3];
    const int64_t dw = node->ne[0];
    const int64_t dh = node->ne[1];
    std::vector<float> out(static_cast<size_t>(C * dh * dw), 0.0f);
    if (antialias) {
        const float pixel_offset = align_corners ? 0.0f : 0.5f;
        const float sf0 = (align_corners && dw > 1 && sw > 1)
                              ? (static_cast<float>(dw - 1) / static_cast<float>(sw - 1))
                              : (static_cast<float>(dw) / static_cast<float>(sw));
        const float sf1 = (align_corners && dh > 1 && sh > 1)
                              ? (static_cast<float>(dh - 1) / static_cast<float>(sh - 1))
                              : (static_cast<float>(dh) / static_cast<float>(sh));
        const float support0 = std::max(1.0f, 1.0f / sf0);
        const float invscale0 = 1.0f / support0;
        const float support1 = std::max(1.0f, 1.0f / sf1);
        const float invscale1 = 1.0f / support1;
        auto triangle_filter = [](float v) -> float {
            return std::max(1.0f - std::fabs(v), 0.0f);
        };
        for (int64_t c = 0; c < C; ++c) {
            const float* sc = src.data() + static_cast<size_t>(c * sh * sw);
            float* dc = out.data() + static_cast<size_t>(c * dh * dw);
            for (int64_t y = 0; y < dh; ++y) {
                const float fy = (static_cast<float>(y) + pixel_offset) / sf1;
                const int64_t y_min = std::max<int64_t>(static_cast<int64_t>(fy - support1 + pixel_offset), 0);
                const int64_t y_max = std::min<int64_t>(static_cast<int64_t>(fy + support1 + pixel_offset), sh);
                for (int64_t x = 0; x < dw; ++x) {
                    const float fx = (static_cast<float>(x) + pixel_offset) / sf0;
                    const int64_t x_min = std::max<int64_t>(static_cast<int64_t>(fx - support0 + pixel_offset), 0);
                    const int64_t x_max = std::min<int64_t>(static_cast<int64_t>(fx + support0 + pixel_offset), sw);
                    float val = 0.0f;
                    float total_weight = 0.0f;
                    for (int64_t sy_i = y_min; sy_i < y_max; ++sy_i) {
                        const float wy = triangle_filter((static_cast<float>(sy_i) - fy + pixel_offset) * invscale1);
                        for (int64_t sx_i = x_min; sx_i < x_max; ++sx_i) {
                            const float wx = triangle_filter((static_cast<float>(sx_i) - fx + pixel_offset) * invscale0);
                            const float w = wx * wy;
                            if (w <= 0.0f) continue;
                            val += sc[sy_i * sw + sx_i] * w;
                            total_weight += w;
                        }
                    }
                    if (total_weight > 0.0f) val /= total_weight;
                    dc[y * dw + x] = val;
                }
            }
        }
        store_f32_to_tensor(node, out);
        return GGML_STATUS_SUCCESS;
    }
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

ggml_status acc_fallback(const ggml_tensor* node) {
    const ggml_tensor* src0 = node->src[0];
    const ggml_tensor* src1 = node->src[1];
    if (!src0 || !src1 || node->type != GGML_TYPE_F32 ||
        src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(src0, node) || !ggml_is_contiguous(node) ||
        !ggml_is_contiguous(src0) || src1->nb[0] != sizeof(float)) {
        return unsupported_fallback(node);
    }
    const size_t nb1 = static_cast<size_t>(static_cast<uint32_t>(op_param_i32(node, 0)));
    const size_t nb2 = static_cast<size_t>(static_cast<uint32_t>(op_param_i32(node, 1)));
    const size_t nb3 = static_cast<size_t>(static_cast<uint32_t>(op_param_i32(node, 2)));
    const size_t offset = static_cast<size_t>(static_cast<uint32_t>(op_param_i32(node, 3)));

    std::vector<float> out = fetch_tensor_as_f32_flat(src0);
    const std::vector<float> s1 = fetch_tensor_as_f32_flat(src1);
    const size_t total_bytes = out.size() * sizeof(float);
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    if (ne10 > 0 && ne11 > 0 && ne12 > 0 && ne13 > 0) {
        if ((offset % sizeof(float)) != 0 || (nb1 % sizeof(float)) != 0 ||
            (nb2 % sizeof(float)) != 0 || (nb3 % sizeof(float)) != 0) {
            return GGML_STATUS_FAILED;
        }
        const size_t max_off = offset +
                               static_cast<size_t>(ne10 - 1) * sizeof(float) +
                               static_cast<size_t>(ne11 - 1) * nb1 +
                               static_cast<size_t>(ne12 - 1) * nb2 +
                               static_cast<size_t>(ne13 - 1) * nb3;
        if (max_off + sizeof(float) > total_bytes) {
            return GGML_STATUS_FAILED;
        }
        char* out_bytes = reinterpret_cast<char*>(out.data());
        for (int64_t i3 = 0; i3 < ne13; ++i3) {
            for (int64_t i2 = 0; i2 < ne12; ++i2) {
                for (int64_t i1 = 0; i1 < ne11; ++i1) {
                    float* dst_row = reinterpret_cast<float*>(
                        out_bytes + offset + static_cast<size_t>(i3) * nb3 +
                        static_cast<size_t>(i2) * nb2 + static_cast<size_t>(i1) * nb1);
                    const float* s1_row = s1.data() + ((i3 * ne12 + i2) * ne11 + i1) * ne10;
                    for (int64_t i0 = 0; i0 < ne10; ++i0) {
                        dst_row[i0] += s1_row[i0];
                    }
                }
            }
        }
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
