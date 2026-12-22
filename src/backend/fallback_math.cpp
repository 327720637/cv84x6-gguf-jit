#include "fallback_ops.hpp"
#include "capabilities.hpp"
#include "common.hpp"
#include "cv84x6/types.hpp"
#include "tensor.hpp"

#include <cmath>
#include <limits>

namespace cv84x6::backend {

namespace {

// CPU GELU and GEGLU both round the argument and the table entry to F16.
float fallback_gelu(float x) {
    if (x <= -10.0f) return 0.0f;
    if (x >= 10.0f) return x;
    const float v = f16_to_f32(f32_to_f16(x));
    const float t = 0.7978845608028654f * v * (1.0f + 0.044715f * v * v);
    return f16_to_f32(f32_to_f16(0.5f * v * (1.0f + std::tanh(t))));
}

} // namespace

ggml_status binary_fallback(const ggml_tensor* node) {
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

ggml_status norm_fallback(const ggml_tensor* node) {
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

ggml_status glu_fallback(const ggml_tensor* node) {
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

ggml_status divide_fallback(const ggml_tensor* node) {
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

ggml_status softmax_fallback(const ggml_tensor* node) {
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

} // namespace cv84x6::backend
