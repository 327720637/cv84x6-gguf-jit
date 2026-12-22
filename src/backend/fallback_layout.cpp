#include "fallback_ops.hpp"
#include "capabilities.hpp"
#include "common.hpp"
#include "tensor.hpp"
#include "buffer.hpp"
#include "cv84x6/ggml_graph_plan.hpp"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <limits>

namespace cv84x6::backend {

namespace {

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

} // namespace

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

ggml_status pad_fallback(const ggml_tensor* node) {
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

ggml_status concat_fallback(const ggml_tensor* node) {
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

ggml_status upscale_fallback(const ggml_tensor* node) {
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

} // namespace cv84x6::backend
