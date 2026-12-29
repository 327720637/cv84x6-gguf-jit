#include "sd.hpp"
#include "buffer.hpp"
#include "common.hpp"
#include "conversion.hpp"
#include "tensor.hpp"
#include "cv84x6/jit_diffusion_2d.hpp"

#include <algorithm>
#include <cstring>
#include <cmath>

namespace cv84x6::backend::sd_exec {

// ============================================================================
// Exact CPU Single-Op Fallback for SD/2D Ops
// ============================================================================

bool try_execute_sd_single_op_fallback(const ggml_tensor* node, ggml_status& out_status) {
    if (!node) return false;
    switch (node->op) {
        case GGML_OP_GROUP_NORM: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const uint32_t W = static_cast<uint32_t>(node->ne[0]);
            const uint32_t H = static_cast<uint32_t>(node->ne[1]);
            const uint32_t C = static_cast<uint32_t>(node->ne[2]);
            const uint32_t N = static_cast<uint32_t>(node->ne[3]);
            const uint32_t G = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(node, 0)));
            float eps = op_param_f32(node, 1);
            if (eps <= 0.0f) eps = 1e-6f;
            auto y = cpu_ref_groupnorm_2d(x, nullptr, nullptr, N, C, H, W, G, eps, DiffusionActKind::None);
            store_f32_to_tensor(node, y);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_CONV_2D: {
            auto w = fetch_tensor_as_f32_flat(node->src[0]);
            auto x = fetch_tensor_as_f32_flat(node->src[1]);
            const uint32_t KW = static_cast<uint32_t>(node->src[0]->ne[0]);
            const uint32_t KH = static_cast<uint32_t>(node->src[0]->ne[1]);
            const uint32_t IC = static_cast<uint32_t>(node->src[0]->ne[2]);
            const uint32_t OC = static_cast<uint32_t>(node->src[0]->ne[3]);
            const uint32_t IW = static_cast<uint32_t>(node->src[1]->ne[0]);
            const uint32_t IH = static_cast<uint32_t>(node->src[1]->ne[1]);
            const uint32_t N = static_cast<uint32_t>(node->src[1]->ne[3]);
            const uint32_t sw = static_cast<uint32_t>(op_param_i32(node, 0));
            const uint32_t sh = static_cast<uint32_t>(op_param_i32(node, 1));
            const uint32_t pw = static_cast<uint32_t>(op_param_i32(node, 2));
            const uint32_t ph = static_cast<uint32_t>(op_param_i32(node, 3));
            const uint32_t dw = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(node, 4)));
            const uint32_t dh = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(node, 5)));
            auto y = cpu_ref_conv2d_nchw(x, w, nullptr, N, IC, IH, IW, OC, KH, KW,
                                         sh, sw, ph, ph, pw, pw, dh, dw, nullptr, DiffusionActKind::None);
            store_f32_to_tensor(node, y);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_UPSCALE: {
            const int32_t mode = op_param_i32(node, 0) & 0xFF;
            if (mode != static_cast<int32_t>(GGML_SCALE_MODE_NEAREST)) {
                return false; // Bilinear is handled by execute_single_op_fallback
            }
            auto src = fetch_tensor_as_f32_flat(node->src[0]);
            const uint32_t IW = static_cast<uint32_t>(node->src[0]->ne[0]);
            const uint32_t IH = static_cast<uint32_t>(node->src[0]->ne[1]);
            const uint32_t C = static_cast<uint32_t>(node->ne[2]);
            const uint32_t N = static_cast<uint32_t>(node->ne[3]);
            const uint32_t OW = static_cast<uint32_t>(node->ne[0]);
            const uint32_t OH = static_cast<uint32_t>(node->ne[1]);
            auto y = cpu_ref_upsample_2d_nchw(src, N, C, IH, IW, OH, OW, UpsampleMode2d::Nearest, false);
            store_f32_to_tensor(node, y);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_TIMESTEP_EMBEDDING: {
            auto ts = fetch_tensor_as_f32_flat(node->src[0]);
            const int32_t dim = op_param_i32(node, 0);
            const int32_t max_period = op_param_i32(node, 1);
            const int32_t half = dim / 2;
            const size_t n_ts = static_cast<size_t>(node->src[0]->ne[0]);
            std::vector<float> out(n_ts * static_cast<size_t>(dim), 0.0f);
            const float neg_log_mp = -std::log(static_cast<float>(max_period));
            for (size_t i = 0; i < n_ts; ++i) {
                const float tval = ts[i];
                float* dst = out.data() + i * static_cast<size_t>(dim);
                for (int32_t j = 0; j < half; ++j) {
                    const float freq = std::exp(neg_log_mp * static_cast<float>(j) / static_cast<float>(half));
                    const float arg = tval * freq;
                    dst[j] = std::cos(arg);
                    dst[j + half] = std::sin(arg);
                }
            }
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_ARANGE: {
            const float start = op_param_f32(node, 0);
            const float step = op_param_f32(node, 2);
            const size_t n = static_cast<size_t>(ggml_nelements(node));
            std::vector<float> out(n);
            for (size_t i = 0; i < n; ++i) {
                out[i] = start + static_cast<float>(i) * step;
            }
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_LEAKY_RELU: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const float neg_slope = op_param_f32(node, 0);
            std::vector<float> out(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                out[i] = (x[i] >= 0.0f) ? x[i] : (neg_slope * x[i]);
            }
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_UNARY: {
            const auto uop = ggml_get_unary_op(node);
            if (uop == GGML_UNARY_OP_GELU_QUICK) {
                auto x = fetch_tensor_as_f32_flat(node->src[0]);
                std::vector<float> out(x.size());
                for (size_t i = 0; i < x.size(); ++i) {
                    out[i] = x[i] / (1.0f + std::exp(-1.702f * x[i]));
                }
                store_f32_to_tensor(node, out);
                out_status = GGML_STATUS_SUCCESS;
                return true;
            }
            if (uop == GGML_UNARY_OP_ELU) {
                auto x = fetch_tensor_as_f32_flat(node->src[0]);
                std::vector<float> out(x.size());
                for (size_t i = 0; i < x.size(); ++i) {
                    out[i] = (x[i] >= 0.0f) ? x[i] : std::expm1(x[i]);
                }
                store_f32_to_tensor(node, out);
                out_status = GGML_STATUS_SUCCESS;
                return true;
            }
            return false;
        }

        case GGML_OP_CONCAT: {
            const int32_t dim = op_param_i32(node, 0);
            if (dim != 2 && dim != 3) return false;
            auto a = fetch_tensor_as_f32_flat(node->src[0]);
            auto b = fetch_tensor_as_f32_flat(node->src[1]);
            const int64_t a0 = node->src[0]->ne[0], a1 = node->src[0]->ne[1],
                          a2 = node->src[0]->ne[2], a3 = node->src[0]->ne[3];
            const int64_t b0 = node->src[1]->ne[0], b1 = node->src[1]->ne[1],
                          b2 = node->src[1]->ne[2];
            const int64_t d0 = node->ne[0], d1 = node->ne[1], d2 = node->ne[2], d3 = node->ne[3];
            std::vector<float> out(static_cast<size_t>(d0 * d1 * d2 * d3), 0.0f);
            for (int64_t i3 = 0; i3 < d3; ++i3) {
                for (int64_t i2 = 0; i2 < d2; ++i2) {
                    for (int64_t i1 = 0; i1 < d1; ++i1) {
                        for (int64_t i0 = 0; i0 < d0; ++i0) {
                            const size_t oi = static_cast<size_t>(((i3 * d2 + i2) * d1 + i1) * d0 + i0);
                            if (dim == 2) {
                                if (i2 < a2) {
                                    out[oi] = a[static_cast<size_t>(((i3 * a2 + i2) * a1 + i1) * a0 + i0)];
                                } else {
                                    out[oi] = b[static_cast<size_t>(((i3 * b2 + (i2 - a2)) * b1 + i1) * b0 + i0)];
                                }
                            } else {
                                if (i3 < a3) {
                                    out[oi] = a[static_cast<size_t>(((i3 * a2 + i2) * a1 + i1) * a0 + i0)];
                                } else {
                                    out[oi] = b[static_cast<size_t>((((i3 - a3) * b2 + i2) * b1 + i1) * b0 + i0)];
                                }
                            }
                        }
                    }
                }
            }
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_REPEAT: {
            const ggml_tensor* s = node->src[0];
            if (!s) return false;
            const int64_t s0 = s->ne[0], s1 = s->ne[1], s2 = s->ne[2], s3 = s->ne[3];
            const int64_t d0 = node->ne[0], d1 = node->ne[1], d2 = node->ne[2], d3 = node->ne[3];
            if (s0 <= 0 || s1 <= 0 || s2 <= 0 || s3 <= 0) return false;
            const size_t total = static_cast<size_t>(d0 * d1 * d2 * d3);
            if (node->type == GGML_TYPE_I32 && s->type == GGML_TYPE_I32) {
                auto raw = fetch_tensor_bytes(s);
                const uint8_t* ptr = raw.data() + (s->view_src ? s->view_offs : 0u);
                std::vector<int32_t> out(total, 0);
                size_t idx = 0;
                for (int64_t i3 = 0; i3 < d3; ++i3) {
                    const int64_t a3 = i3 % s3;
                    for (int64_t i2 = 0; i2 < d2; ++i2) {
                        const int64_t a2 = i2 % s2;
                        for (int64_t i1 = 0; i1 < d1; ++i1) {
                            const int64_t a1 = i1 % s1;
                            for (int64_t i0 = 0; i0 < d0; ++i0) {
                                const int64_t a0 = i0 % s0;
                                int32_t v = 0;
                                std::memcpy(&v, ptr + a3 * s->nb[3] + a2 * s->nb[2] + a1 * s->nb[1] + a0 * s->nb[0],
                                            sizeof(int32_t));
                                out[idx++] = v;
                            }
                        }
                    }
                }
                write_tensor_from_host(node, out.data(), total * sizeof(int32_t));
                out_status = GGML_STATUS_SUCCESS;
                return true;
            }
            auto src = fetch_tensor_as_f32_flat(s);
            std::vector<float> out(total, 0.0f);
            if (s0 == 1 && s1 == d1 && s2 == d2 && s3 == d3) {
                const size_t rows = static_cast<size_t>(d1 * d2 * d3);
                for (size_t r = 0; r < rows; ++r) {
                    const float v = src[r];
                    float* dst_r = out.data() + r * static_cast<size_t>(d0);
                    for (int64_t i0 = 0; i0 < d0; ++i0) dst_r[i0] = v;
                }
            } else {
                size_t idx = 0;
                for (int64_t i3 = 0; i3 < d3; ++i3) {
                    const int64_t a3 = i3 % s3;
                    for (int64_t i2 = 0; i2 < d2; ++i2) {
                        const int64_t a2 = i2 % s2;
                        for (int64_t i1 = 0; i1 < d1; ++i1) {
                            const int64_t a1 = i1 % s1;
                            const size_t base = static_cast<size_t>(((a3 * s2 + a2) * s1 + a1) * s0);
                            for (int64_t i0 = 0; i0 < d0; ++i0) {
                                out[idx++] = src[base + static_cast<size_t>(i0 % s0)];
                            }
                        }
                    }
                }
            }
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_SQRT: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            std::vector<float> out(x.size());
            for (size_t i = 0; i < x.size(); ++i) out[i] = std::sqrt(x[i]);
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

#ifdef CV84X6_ENABLE_BMLIB
        case GGML_OP_GET_ROWS: {
            // Fast row-only ION lookup for device-resident embedding tables (both DQ2 quantized
            // and unpacked F32/F16/BF16, including 2D views) so we never download the entire table!
            const ggml_tensor* src_t = node->src[0];
            if (!src_t || !node->src[1] || node->src[1]->type != GGML_TYPE_I32 ||
                node->type != GGML_TYPE_F32 || node->ne[2] != 1 || node->ne[3] != 1 ||
                src_t->ne[2] != 1 || src_t->ne[3] != 1 ||
                !src_t->buffer || ggml_backend_buffer_is_host(src_t->buffer)) {
                return false;
            }
            auto* bctx = find_buffer(src_t->buffer);
            if (!bctx || !bctx->ion.valid()) return false;

            if (!is_repackable_weight(src_t)) {
                const bool ok_type = (src_t->type == GGML_TYPE_F32 ||
                                      src_t->type == GGML_TYPE_F16 ||
                                      src_t->type == GGML_TYPE_BF16);
                const size_t elem_sz = ggml_type_size(src_t->type);
                const size_t K = static_cast<size_t>(src_t->ne[0]);
                const int64_t n_rows = src_t->ne[1];
                if (!ok_type || K == 0 || n_rows <= 0 || src_t->nb[0] != elem_sz ||
                    src_t->nb[1] < K * elem_sz) {
                    return false;
                }
                const size_t n_idx = static_cast<size_t>(ggml_nelements(node->src[1]));
                std::vector<int32_t> idxs(n_idx, 0);
                if (!read_tensor_to_host(node->src[1], idxs.data(), n_idx * sizeof(int32_t))) return false;
                const uint64_t base_off = bctx->offset_of(src_t);
                const size_t row_bytes = K * elem_sz;
                const size_t row_stride = src_t->nb[1];
                std::vector<float> out(n_idx * K, 0.0f);
                const uint64_t table_bytes = static_cast<uint64_t>(n_rows - 1) * row_stride + row_bytes;
                const bool bulk_download =
                    (n_idx > 4u && table_bytes <= 16ULL * 1024ULL * 1024ULL &&
                     static_cast<uint64_t>(n_idx) * row_bytes * 2ULL >= static_cast<uint64_t>(n_rows) * row_bytes);
                auto decode_row = [&](const uint8_t* src_p, float* dst_row) {
                    if (src_t->type == GGML_TYPE_F32) {
                        std::memcpy(dst_row, src_p, row_bytes);
                    } else if (src_t->type == GGML_TYPE_F16) {
                        const auto* sp = reinterpret_cast<const uint16_t*>(src_p);
                        for (size_t c = 0; c < K; ++c) dst_row[c] = f16_to_f32(sp[c]);
                    } else {
                        const auto* sp = reinterpret_cast<const uint16_t*>(src_p);
                        for (size_t c = 0; c < K; ++c) dst_row[c] = bf16_to_f32(sp[c]);
                    }
                };
                if (bulk_download) {
                    std::vector<uint8_t> tbl(static_cast<size_t>(table_bytes));
                    bctx->ion.download(tbl.data(), tbl.size(), static_cast<size_t>(base_off));
                    for (size_t r = 0; r < n_idx; ++r) {
                        const int32_t ri = idxs[r];
                        if (ri < 0 || static_cast<int64_t>(ri) >= n_rows) continue;
                        decode_row(tbl.data() + static_cast<size_t>(ri) * row_stride, out.data() + r * K);
                    }
                } else {
                    std::vector<uint8_t> raw(row_bytes);
                    for (size_t r = 0; r < n_idx; ++r) {
                        const int32_t ri = idxs[r];
                        if (ri < 0 || static_cast<int64_t>(ri) >= n_rows) continue;
                        const size_t off = static_cast<size_t>(base_off) + static_cast<size_t>(ri) * row_stride;
                        float* dst_row = out.data() + r * K;
                        if (src_t->type == GGML_TYPE_F32) {
                            bctx->ion.download(dst_row, row_bytes, off);
                        } else {
                            bctx->ion.download(raw.data(), row_bytes, off);
                            decode_row(raw.data(), dst_row);
                        }
                    }
                }
                store_f32_to_tensor(node, out);
                out_status = GGML_STATUS_SUCCESS;
                return true;
            }
            RepackedTensorInfo rmeta;
            {
                std::lock_guard<std::mutex> lk(bctx->mu);
                auto it = bctx->repacked_map.find(bctx->offset_of(src_t));
                if (it == bctx->repacked_map.end() || it->second.moe_sliced.enabled() || it->second.E != 1u) {
                    return false;
                }
                rmeta = it->second;
            }
            const size_t n_idx = static_cast<size_t>(ggml_nelements(node->src[1]));
            std::vector<int32_t> idxs(n_idx, 0);
            if (!read_tensor_to_host(node->src[1], idxs.data(), n_idx * sizeof(int32_t))) return false;
            const uint32_t K = rmeta.K;
            const uint32_t row_p0 = (rmeta.weight_bits == 8u) ? K : (K / 2u);
            const uint32_t row_p1 = (rmeta.weight_bits == 5u) ? (K / 8u)
                                                               : ((rmeta.weight_bits == 6u) ? (K / 4u) : 0u);
            const uint64_t p1_base = rmeta.w_offset + static_cast<uint64_t>(rmeta.N) * row_p0;
            const uint32_t q_cnt = K / rmeta.group_size;
            Dq2PackedWeight row_hp;
            row_hp.N = 1u;
            row_hp.K = K;
            row_hp.group_size = rmeta.group_size;
            row_hp.weight_bits = rmeta.weight_bits;
            row_hp.weight_signed = false;
            row_hp.sym_zp_bf16 = rmeta.sym_zp_bf16;
            row_hp.weights.resize(static_cast<size_t>(row_p0) + row_p1);
            const bool sym_2b = row_hp.has_sym_scale_2b();
            if (sym_2b) row_hp.scale_bf16.resize(q_cnt);
            else row_hp.scale_zp.resize(q_cnt);
            const uint64_t q_row_bytes = static_cast<uint64_t>(q_cnt) * (sym_2b ? sizeof(uint16_t) : sizeof(uint32_t));
            std::vector<float> out(n_idx * static_cast<size_t>(K), 0.0f);
            for (size_t r = 0; r < n_idx; ++r) {
                const int32_t ri = idxs[r];
                if (ri < 0 || static_cast<uint32_t>(ri) >= rmeta.N) continue;
                bctx->ion.download(row_hp.weights.data(), row_p0,
                                   static_cast<size_t>(rmeta.w_offset + static_cast<uint64_t>(ri) * row_p0));
                if (row_p1 > 0u) {
                    bctx->ion.download(row_hp.weights.data() + row_p0, row_p1,
                                       static_cast<size_t>(p1_base + static_cast<uint64_t>(ri) * row_p1));
                }
                if (sym_2b) {
                    bctx->ion.download(row_hp.scale_bf16.data(), q_row_bytes,
                                       static_cast<size_t>(rmeta.q_offset + static_cast<uint64_t>(ri) * q_row_bytes));
                } else {
                    bctx->ion.download(row_hp.scale_zp.data(), q_row_bytes,
                                       static_cast<size_t>(rmeta.q_offset + static_cast<uint64_t>(ri) * q_row_bytes));
                }
                auto dq = simulate_dq2_to_f32(row_hp);
                std::memcpy(out.data() + r * static_cast<size_t>(K), dq.data(), static_cast<size_t>(K) * sizeof(float));
            }
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }
#endif

        default:
            return false;
    }
}

} // namespace cv84x6::backend::sd_exec
