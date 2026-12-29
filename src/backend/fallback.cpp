#include "fallback.hpp"
#include "audio_ops.hpp"
#include "cv84x6/ggml_graph_plan.hpp"
#include "sd.hpp"
#include "stats.hpp"
#include "fallback_ops.hpp"
#include "buffer.hpp"
#include "capabilities.hpp"
#include "common.hpp"
#include "tensor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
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

#ifdef CV84X6_GGML_HAS_DSV4_HC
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
#endif

#ifdef CV84X6_GGML_HAS_LIGHTNING_INDEXER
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
#endif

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

ggml_status execute_single_op_fallback(const ggml_tensor* node) {
    if (!node) return GGML_STATUS_FAILED;
    {
        ggml_status audio_st = GGML_STATUS_SUCCESS;
        if (try_execute_audio_single_op_fallback(node, audio_st)) return audio_st;
    }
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
#ifdef CV84X6_GGML_HAS_DSV4_HC
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            return hc_fallback(node);
#endif
#ifdef CV84X6_GGML_HAS_LIGHTNING_INDEXER
        case GGML_OP_LIGHTNING_INDEXER:
            return indexer_fallback(node);
#endif
#ifdef CV84X6_GGML_HAS_TOP_K_MASK
        case GGML_OP_TOP_K_MASK:
#endif
        case GGML_OP_CUSTOM:
            return selection_fallback(node);

        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_COS:
        case GGML_OP_SIN:
        case GGML_OP_SQR: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            std::vector<float> out(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                if (node->op == GGML_OP_SQRT) out[i] = std::sqrt(x[i]);
                else if (node->op == GGML_OP_LOG) out[i] = std::log(x[i]);
                else if (node->op == GGML_OP_COS) out[i] = std::cos(x[i]);
                else if (node->op == GGML_OP_SIN) out[i] = std::sin(x[i]);
                else out[i] = x[i] * x[i];
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_TRI: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const int32_t ttype = op_param_i32(node, 0);
            const int64_t ne0 = node->ne[0];
            const int64_t ne1 = node->ne[1];
            const int64_t planes = node->ne[2] * node->ne[3];
            std::vector<float> out(x.size(), 0.0f);
            for (int64_t p = 0; p < planes; ++p) {
                for (int64_t r = 0; r < ne1; ++r) {
                    const size_t row_off = static_cast<size_t>((p * ne1 + r) * ne0);
                    for (int64_t c = 0; c < ne0; ++c) {
                        bool keep = false;
                        if (ttype == static_cast<int32_t>(GGML_TRI_TYPE_LOWER)) keep = (c < r);
                        else if (ttype == static_cast<int32_t>(GGML_TRI_TYPE_LOWER_DIAG)) keep = (c <= r);
                        else if (ttype == static_cast<int32_t>(GGML_TRI_TYPE_UPPER)) keep = (c > r);
                        else if (ttype == static_cast<int32_t>(GGML_TRI_TYPE_UPPER_DIAG)) keep = (c >= r);
                        else return unsupported_fallback(node);
                        out[row_off + static_cast<size_t>(c)] = keep ? x[row_off + static_cast<size_t>(c)] : 0.0f;
                    }
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
            return binary_fallback(node);

        case GGML_OP_ACC:
            return acc_fallback(node);

        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
            return norm_fallback(node);

        case GGML_OP_L2_NORM:
            return l2_norm_fallback(node);

        case GGML_OP_UNARY:
            return unary_fallback(node);

        case GGML_OP_GLU:
            return glu_fallback(node);

        case GGML_OP_SCALE:
            return scale_fallback(node);

        case GGML_OP_FILL: {
            const float val = op_param_f32(node, 0);
            const size_t ne = static_cast<size_t>(ggml_nelements(node));
            std::vector<float> out(ne, val);
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_PAD:
            return pad_fallback(node);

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

        case GGML_OP_CONCAT:
            return concat_fallback(node);

        case GGML_OP_PAD_REFLECT_1D: {
            const ggml_tensor* s = node->src[0];
            const int32_t p0 = op_param_i32(node, 0);
            const int32_t p1 = op_param_i32(node, 1);
            const int64_t s0 = s->ne[0], d0 = node->ne[0];
            if (s0 <= 1 || p0 < 0 || p1 < 0 || d0 != s0 + p0 + p1) return GGML_STATUS_FAILED;
            auto x = fetch_tensor_as_f32_flat(s);
            const int64_t rows = ggml_nrows(s);
            std::vector<float> out(static_cast<size_t>(rows * d0), 0.0f);
            for (int64_t r = 0; r < rows; ++r) {
                const float* sr = x.data() + static_cast<size_t>(r * s0);
                float* dr = out.data() + static_cast<size_t>(r * d0);
                for (int64_t i = 0; i < d0; ++i) {
                    int64_t idx = i - p0;
                    while (idx < 0 || idx >= s0) {
                        if (idx < 0) idx = -idx;
                        if (idx >= s0) idx = 2 * (s0 - 1) - idx;
                    }
                    dr[static_cast<size_t>(i)] = sr[static_cast<size_t>(idx)];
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

        case GGML_OP_SOFT_MAX:
            return softmax_fallback(node);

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

        case GGML_OP_ROPE:
            return rope_fallback(node);

        case GGML_OP_SET_ROWS:
            return set_rows_fallback(node);

        case GGML_OP_GET_ROWS:
            return get_rows_fallback(node);

        case GGML_OP_IM2COL:
            return im2col_fallback(node);

        case GGML_OP_IM2COL_3D:
            return im2col_3d_fallback(node);

        case GGML_OP_CONV_3D:
            return conv_3d_fallback(node);

        case GGML_OP_CONV_TRANSPOSE_1D:
            return conv_transpose_1d_fallback(node);

        case GGML_OP_POOL_1D:
            return pool_1d_fallback(node);

        case GGML_OP_POOL_2D:
            return pool_2d_fallback(node);

        case GGML_OP_UPSCALE:
            return upscale_fallback(node);

        case GGML_OP_DIV:
            return divide_fallback(node);

        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const size_t cols = static_cast<size_t>(node->src[0]->ne[0]);
            const size_t rows = (cols > 0) ? (x.size() / cols) : 0;
            const double inv = (node->op == GGML_OP_MEAN && cols > 0) ? (1.0 / static_cast<double>(cols)) : 1.0;
            std::vector<float> out(rows, 0.0f);
            for (size_t r = 0; r < rows; ++r) {
                double s = 0.0;
                for (size_t c = 0; c < cols; ++c) s += static_cast<double>(x[r * cols + c]);
                out[r] = static_cast<float>(s * inv);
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

        case GGML_OP_ADD_ID:
            return add_id_fallback(node);

#if !defined(CV84X6_ENABLE_BMLIB) && GGML_BACKEND_API_VERSION == 3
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
#if GGML_BACKEND_API_VERSION == 3
        && node->op != GGML_OP_SLEEP
#endif
    ) {
        ++stats.cpu_fallback_ops;
    }
    return status;
}

} // namespace cv84x6::backend
