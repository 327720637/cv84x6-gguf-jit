#include "fallback.hpp"
#include "cv84x6/ggml_graph_plan.hpp"
#include "sd.hpp"
#include "stats.hpp"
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
#include <thread>

namespace cv84x6::backend {

ggml_status unsupported_fallback(const ggml_tensor* node) {
    const char* op = safe_op_name(node->op);
    const char* type = static_cast<unsigned>(node->type) < GGML_TYPE_COUNT ? ggml_type_name(node->type) : "UNKNOWN";
    std::fprintf(stderr, "[cv84x6-ggml] unsupported fallback op=%s dtype=%s shape=[%lld,%lld,%lld,%lld]\n",
                 op, type, static_cast<long long>(node->ne[0]), static_cast<long long>(node->ne[1]),
                 static_cast<long long>(node->ne[2]), static_cast<long long>(node->ne[3]));
    return GGML_STATUS_FAILED;
}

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

        case GGML_OP_GET_ROWS:
            return get_rows_fallback(node);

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

        case GGML_OP_MUL_MAT:
            return matmul_fallback(node);

        case GGML_OP_FLASH_ATTN_EXT:
            return flash_attention_fallback(node);

        case GGML_OP_SSM_CONV:
            return ssm_conv_fallback(node);

        case GGML_OP_GATED_DELTA_NET:
            return gdn_fallback(node);

        case GGML_OP_MUL_MAT_ID:
            return matmul_id_fallback(node);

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

} // namespace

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

} // namespace cv84x6::backend
