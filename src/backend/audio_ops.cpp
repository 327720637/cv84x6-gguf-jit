#include "audio_ops.hpp"
#include "buffer.hpp"
#include "capabilities.hpp"
#include "common.hpp"
#include "cv84x6/types.hpp"
#include "fallback_ops.hpp"
#include "fallback_view.hpp"
#include "tensor.hpp"
#include "weights.hpp"
#include "workers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace cv84x6::backend {

bool try_supports_batched_3d_leaf_matmul(const ggml_tensor* op, bool& out_supported) {
    if (!op || op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32) return false;
    if (!op->src[0] || !op->src[1] || op->src[2] != nullptr || op->src[3] != nullptr) return false;
    const auto* w = op->src[0];
    const auto* x = op->src[1];
    if (w->op != GGML_OP_NONE || w->view_src != nullptr || !ggml_is_contiguous(w)) return false;
    if (w->ne[2] < 2 || w->ne[3] != 1) return false;
    if (x->type != GGML_TYPE_F32 || x->ne[1] != 1 || x->ne[3] != 1 || x->ne[0] != w->ne[0]) return false;
    if (x->ne[2] < w->ne[2] || (x->ne[2] % w->ne[2]) != 0) return false;
    const bool ok_dense = ((w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32) &&
                           w->ne[0] > 0 && w->ne[1] > 0);
    const bool ok_q = is_repackable_weight(w);
    if (ok_dense || ok_q) {
        out_supported = true;
        return true;
    }
    return false;
}

bool is_reshaped_3d_quant_get_rows(const ggml_tensor* op) {
    if (!op || op->op != GGML_OP_GET_ROWS || op->type != GGML_TYPE_F32) return false;
    if (!op->src[0] || !op->src[1] || op->src[1]->type != GGML_TYPE_I32) return false;
    const auto* src0 = op->src[0];
    const auto* idx = op->src[1];
    if (src0->view_src == nullptr || src0->view_offs != 0 || !ggml_is_contiguous(src0)) return false;
    if (src0->ne[2] < 2 || src0->ne[3] != 1) return false;
    const auto* base = src0->view_src;
    if (base->view_src != nullptr || !ggml_is_contiguous(base)) return false;
    if (base->ne[0] != src0->ne[0] || base->ne[1] != src0->ne[1] * src0->ne[2] ||
        base->ne[2] != 1 || base->ne[3] != 1) {
        return false;
    }
    if (!is_repackable_weight(base)) return false;
    if (idx->ne[2] != 1 || idx->ne[3] != 1 || idx->ne[1] != src0->ne[2]) return false;
    return true;
}

bool try_supports_reshaped_3d_quant_get_rows(const ggml_tensor* op, bool& out_supported) {
    if (!is_reshaped_3d_quant_get_rows(op)) return false;
    out_supported = true;
    return true;
}

ggml_status exec_reshaped_3d_quant_get_rows(const ggml_tensor* node) {
    const auto* src0 = node->src[0];
    const auto* base = src0->view_src;
    const auto* idx = node->src[1];
    const int64_t H = src0->ne[0];
    const int64_t V = src0->ne[1];
    const int64_t C = src0->ne[2];
    const int64_t R = idx->ne[0];
    auto tbl = fetch_tensor_as_f32_flat(base);
    auto ids = fetch_tensor_i64_flat(idx);
    if (tbl.size() < static_cast<size_t>(H * V * C) || ids.size() < static_cast<size_t>(R * C)) {
        return GGML_STATUS_FAILED;
    }
    std::vector<float> out(static_cast<size_t>(H * R * C), 0.0f);
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t r = 0; r < R; ++r) {
            const int64_t row_i = ids[static_cast<size_t>(c * R + r)];
            if (row_i < 0 || row_i >= V) return GGML_STATUS_FAILED;
            const float* src_row = tbl.data() + static_cast<size_t>((c * V + row_i) * H);
            float* dst_row = out.data() + static_cast<size_t>((c * R + r) * H);
            std::memcpy(dst_row, src_row, static_cast<size_t>(H) * sizeof(float));
        }
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

#ifdef CV84X6_GGML_HAS_AUDIO_EXT_OPS

namespace {

constexpr size_t kI8SExtraBytes = 32; // GGML_TYPE_I8_S appends 4B F32 scale padded to 32B

bool read_i8_s_tensor(const ggml_tensor* t, std::vector<int8_t>& payload, float& scale) {
    if (!t || t->type != GGML_TYPE_I8_S || !ggml_is_contiguous(t)) return false;
    const size_t total = ggml_nbytes(t);
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    if (total < n + kI8SExtraBytes) return false;
    auto raw = fetch_tensor_bytes(t);
    const size_t off = t->view_src ? t->view_offs : 0u;
    if (off + total > raw.size()) return false;
    payload.resize(n);
    std::memcpy(payload.data(), raw.data() + off, n);
    // In-band scale lives on the underlying storage for views at base_nbytes - kI8SExtraBytes.
    const ggml_tensor* base = t->view_src ? t->view_src : t;
    const size_t base_nbytes = ggml_nbytes(base);
    if (base_nbytes < kI8SExtraBytes || base_nbytes > raw.size()) return false;
    std::memcpy(&scale, raw.data() + base_nbytes - kI8SExtraBytes, sizeof(float));
    return true;
}

void write_i8_s_tensor(const ggml_tensor* dst, const std::vector<int8_t>& payload, float scale) {
    const size_t total = ggml_nbytes(dst);
    std::vector<uint8_t> buf(total, 0u);
    const size_t copy_n = std::min(payload.size(), total >= kI8SExtraBytes ? (total - kI8SExtraBytes) : 0u);
    if (copy_n > 0) std::memcpy(buf.data(), payload.data(), copy_n);
    if (total >= kI8SExtraBytes) {
        std::memcpy(buf.data() + total - kI8SExtraBytes, &scale, sizeof(float));
    }
    write_tensor_from_host(dst, buf.data(), buf.size(), /*keep_shadow=*/true);
}

void quantize_f32_to_i8_s(const std::vector<float>& vals, bool relu, std::vector<int8_t>& out, float& out_scale) {
    float amax = 0.0f;
    for (float v : vals) {
        const float av = std::fabs(v);
        if (av > amax) amax = av;
    }
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    const float lo = relu ? 0.0f : -127.0f;
    out.resize(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        float v = vals[i] * id;
        if (v < lo) v = lo;
        else if (v > 127.0f) v = 127.0f;
        out[i] = static_cast<int8_t>(std::rint(v));
    }
    out_scale = (amax != 0.0f) ? (amax / 127.0f) : 0.0f;
}

inline float h4_row_dot(int d, float x0, float x1, float x2, float x3) {
    switch (d) {
        case 0:  return  x0 + x1 + x2 - x3;
        case 1:  return  x0 + x1 - x2 + x3;
        case 2:  return  x0 - x1 + x2 + x3;
        default: return -x0 + x1 + x2 + x3;
    }
}

ggml_status exec_add1(const ggml_tensor* node) {
    auto a = fetch_tensor_as_f32_flat(node->src[0]);
    auto b = fetch_tensor_as_f32_flat(node->src[1]);
    if (b.empty()) return GGML_STATUS_FAILED;
    const float s = b[0];
    for (float& v : a) v += s;
    store_f32_to_tensor(node, a);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_diag_mask(const ggml_tensor* node, bool use_inf) {
    auto x = fetch_tensor_as_f32_flat(node->src[0]);
    const int32_t n_past = op_param_i32(node, 0);
    const int64_t ne0 = node->ne[0], ne1 = node->ne[1], ne2 = node->ne[2], ne3 = node->ne[3];
    const float fill = use_inf ? -std::numeric_limits<float>::infinity() : 0.0f;
    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                const size_t row = static_cast<size_t>(((i3 * ne2 + i2) * ne1 + i1) * ne0);
                const int64_t start = std::max<int64_t>(0, static_cast<int64_t>(n_past) + i1 + 1);
                for (int64_t i0 = start; i0 < ne0; ++i0) {
                    x[row + static_cast<size_t>(i0)] = fill;
                }
            }
        }
    }
    store_f32_to_tensor(node, x);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_col2im_1d(const ggml_tensor* node) {
    const ggml_tensor* src0 = node->src[0];
    if (!src0) return GGML_STATUS_FAILED;
    const int32_t s0 = op_param_i32(node, 0);
    const int32_t OC = op_param_i32(node, 1);
    const int32_t p0 = op_param_i32(node, 2);
    if (s0 <= 0 || OC <= 0) return GGML_STATUS_FAILED;
    const int64_t K_OC = src0->ne[0];
    const int64_t T_in = src0->ne[1];
    if (K_OC % OC != 0) return GGML_STATUS_FAILED;
    const int64_t K = K_OC / OC;
    const int64_t T_out = node->ne[0];
    const int64_t N = std::max<int64_t>(1, src0->ne[2] * src0->ne[3]);

    auto col = fetch_tensor_as_f32_flat(src0);
    std::vector<float> out(static_cast<size_t>(ggml_nelements(node)), 0.0f);
    for (int64_t b = 0; b < N; ++b) {
        const float* cb = col.data() + static_cast<size_t>(b * T_in * K_OC);
        float* ob = out.data() + static_cast<size_t>(b * OC * T_out);
        g_thread_pool().parallel_for(static_cast<size_t>(OC), 4u, [&](size_t oc_b, size_t oc_e) {
            for (size_t oc = oc_b; oc < oc_e; ++oc) {
                float* dst_row = ob + oc * static_cast<size_t>(T_out);
                for (int64_t t_out = 0; t_out < T_out; ++t_out) {
                    const int64_t t_abs = t_out + p0;
                    int64_t t_in_min = (t_abs - K + s0) / s0;
                    if (t_in_min < 0) t_in_min = 0;
                    int64_t t_in_max = t_abs / s0;
                    if (t_in_max >= T_in) t_in_max = T_in - 1;
                    float sum = 0.0f;
                    for (int64_t t_in = t_in_min; t_in <= t_in_max; ++t_in) {
                        const int64_t k = t_abs - t_in * s0;
                        if (k >= 0 && k < K) {
                            sum += cb[static_cast<size_t>((static_cast<int64_t>(oc) * K + k) + t_in * K_OC)];
                        }
                    }
                    dst_row[static_cast<size_t>(t_out)] = sum;
                }
            }
        });
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_sdpa_f32(const ggml_tensor* node,
                          const std::vector<float>& q,
                          const std::vector<float>& k,
                          const std::vector<float>& v,
                          const ggml_tensor* mask_t,
                          float scale,
                          bool causal) {
    const ggml_tensor* qt = node->src[0];
    const ggml_tensor* kt = node->src[1];
    const ggml_tensor* vt = node->src[2];
    const int64_t D = qt->ne[0];
    const int64_t Dv = vt->ne[0];
    const int64_t Sq = qt->ne[1];
    const int64_t Sk = kt->ne[1];
    const int64_t Hq = qt->ne[2];
    const int64_t Hk = kt->ne[2];
    const int64_t B = qt->ne[3];
    if (D <= 0 || Dv <= 0 || Sq <= 0 || Sk <= 0 || Hq <= 0 || Hk <= 0 || B <= 0 || (Hq % Hk) != 0) {
        return GGML_STATUS_FAILED;
    }
    std::vector<float> mask;
    int64_t m0 = 0, m1 = 0, m2 = 1, m3 = 1;
    if (mask_t) {
        mask = fetch_tensor_as_f32_flat(mask_t);
        m0 = mask_t->ne[0]; m1 = mask_t->ne[1]; m2 = mask_t->ne[2]; m3 = mask_t->ne[3];
    }
    const int64_t group = Hq / Hk;
    std::vector<float> out(static_cast<size_t>(Dv * Hq * Sq * B), 0.0f);
    const size_t total_heads = static_cast<size_t>(B * Hq);
    g_thread_pool().parallel_for(total_heads, 1u, [&](size_t hb, size_t he) {
        std::vector<float> scores(static_cast<size_t>(Sk));
        for (size_t idx = hb; idx < he; ++idx) {
            const int64_t b = static_cast<int64_t>(idx) / Hq;
            const int64_t hq = static_cast<int64_t>(idx) % Hq;
            const int64_t hk = hq / group;
            const float* qb = q.data() + static_cast<size_t>(((b * Hq + hq) * Sq) * D);
            const float* kb = k.data() + static_cast<size_t>(((b * Hk + hk) * Sk) * D);
            const float* vb = v.data() + static_cast<size_t>(((b * Hk + hk) * Sk) * Dv);
            for (int64_t iq = 0; iq < Sq; ++iq) {
                const float* qr = qb + static_cast<size_t>(iq * D);
                const float* mrow = nullptr;
                if (!mask.empty()) {
                    const int64_t mb = b % m3, mh = hq % m2, mq = iq % m1;
                    mrow = mask.data() + static_cast<size_t>(((mb * m2 + mh) * m1 + mq) * m0);
                }
                float max_s = -std::numeric_limits<float>::infinity();
                const int64_t k_lim = causal ? std::min<int64_t>(Sk, iq + 1 + (Sk - Sq)) : Sk;
                for (int64_t ik = 0; ik < Sk; ++ik) {
                    if (causal && ik >= k_lim) {
                        scores[static_cast<size_t>(ik)] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                    float mv = 0.0f;
                    if (mrow) {
                        mv = mrow[static_cast<size_t>(ik)];
                        if (mv <= -1e8f) {
                            scores[static_cast<size_t>(ik)] = -std::numeric_limits<float>::infinity();
                            continue;
                        }
                    }
                    const float* kr = kb + static_cast<size_t>(ik * D);
                    float dot = 0.0f;
                    int64_t d = 0;
#if defined(__aarch64__)
                    float32x4_t vd0 = vdupq_n_f32(0.0f), vd1 = vdupq_n_f32(0.0f);
                    for (; d + 8 <= D; d += 8) {
                        vd0 = vfmaq_f32(vd0, vld1q_f32(qr + d), vld1q_f32(kr + d));
                        vd1 = vfmaq_f32(vd1, vld1q_f32(qr + d + 4), vld1q_f32(kr + d + 4));
                    }
                    dot = vaddvq_f32(vaddq_f32(vd0, vd1));
#endif
                    for (; d < D; ++d) dot += qr[d] * kr[d];
                    const float s = dot * scale + mv;
                    scores[static_cast<size_t>(ik)] = s;
                    if (s > max_s) max_s = s;
                }
                float sum = 0.0f;
                for (int64_t ik = 0; ik < Sk; ++ik) {
                    const float sv = scores[static_cast<size_t>(ik)];
                    const float w = (sv == -std::numeric_limits<float>::infinity() ||
                                     max_s == -std::numeric_limits<float>::infinity())
                                        ? 0.0f
                                        : std::exp(sv - max_s);
                    scores[static_cast<size_t>(ik)] = w;
                    sum += w;
                }
                const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                float* dst_r = out.data() + static_cast<size_t>((((b * Sq + iq) * Hq) + hq) * Dv);
                std::fill_n(dst_r, static_cast<size_t>(Dv), 0.0f);
                for (int64_t ik = 0; ik < Sk; ++ik) {
                    const float p = scores[static_cast<size_t>(ik)] * inv;
                    if (p == 0.0f) continue;
                    const float* vr = vb + static_cast<size_t>(ik * Dv);
                    int64_t d = 0;
#if defined(__aarch64__)
                    const float32x4_t vp = vdupq_n_f32(p);
                    for (; d + 8 <= Dv; d += 8) {
                        vst1q_f32(dst_r + d, vfmaq_f32(vld1q_f32(dst_r + d), vp, vld1q_f32(vr + d)));
                        vst1q_f32(dst_r + d + 4, vfmaq_f32(vld1q_f32(dst_r + d + 4), vp, vld1q_f32(vr + d + 4)));
                    }
                    for (; d + 4 <= Dv; d += 4) {
                        vst1q_f32(dst_r + d, vfmaq_f32(vld1q_f32(dst_r + d), vp, vld1q_f32(vr + d)));
                    }
#endif
                    for (; d < Dv; ++d) dst_r[d] += p * vr[d];
                }
            }
        }
    });
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_sage_attn2(const ggml_tensor* node) {
    const float scale = op_param_f32(node, 0);
    const bool causal = op_param_i32(node, 1) != 0;
    auto q = fetch_tensor_as_f32_flat(node->src[0]);
    auto k = fetch_tensor_as_f32_flat(node->src[1]);
    auto v = fetch_tensor_as_f32_flat(node->src[2]);
    return exec_sdpa_f32(node, q, k, v, nullptr, scale, causal);
}

ggml_status exec_sage_attn2_i8(const ggml_tensor* node) {
    const ggml_tensor* qt = node->src[0];
    const ggml_tensor* kt = node->src[1];
    const ggml_tensor* vt = node->src[2];
    const ggml_tensor* qs_t = node->src[3];
    const ggml_tensor* ks_t = node->src[4];
    if (!qt || !kt || !vt || !qs_t || !ks_t) return GGML_STATUS_FAILED;
    const float scale = op_param_f32(node, 0);
    const bool causal = op_param_i32(node, 1) != 0;

    auto q_raw = fetch_tensor_bytes(qt);
    auto k_raw = fetch_tensor_bytes(kt);
    const int8_t* qp = reinterpret_cast<const int8_t*>(q_raw.data() + (qt->view_src ? qt->view_offs : 0u));
    const int8_t* kp = reinterpret_cast<const int8_t*>(k_raw.data() + (kt->view_src ? kt->view_offs : 0u));
    auto q_scale = fetch_tensor_as_f32_flat(qs_t);
    auto k_scale = fetch_tensor_as_f32_flat(ks_t);
    auto v = fetch_tensor_as_f32_flat(vt);

    const int64_t D = qt->ne[0], Sq = qt->ne[1], Hq = qt->ne[2], B = qt->ne[3];
    const int64_t Sk = kt->ne[1], Hk = kt->ne[2];
    const int64_t qs0 = qs_t->ne[0], ks0 = ks_t->ne[0];

    std::vector<float> q(static_cast<size_t>(D * Sq * Hq * B));
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < Hq; ++h) {
            for (int64_t iq = 0; iq < Sq; ++iq) {
                const int64_t blk = iq / 32;
                const float sc = q_scale[static_cast<size_t>(((b * Hq + h) * qs0) + blk)];
                const size_t base = static_cast<size_t>(((b * Hq + h) * Sq + iq) * D);
                for (int64_t d = 0; d < D; ++d) q[base + static_cast<size_t>(d)] = static_cast<float>(qp[base + static_cast<size_t>(d)]) * sc;
            }
        }
    }
    std::vector<float> k(static_cast<size_t>(D * Sk * Hk * B));
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < Hk; ++h) {
            for (int64_t ik = 0; ik < Sk; ++ik) {
                const int64_t blk = ik / 64;
                const float sc = k_scale[static_cast<size_t>(((b * Hk + h) * ks0) + blk)];
                const size_t base = static_cast<size_t>(((b * Hk + h) * Sk + ik) * D);
                for (int64_t d = 0; d < D; ++d) k[base + static_cast<size_t>(d)] = static_cast<float>(kp[base + static_cast<size_t>(d)]) * sc;
            }
        }
    }
    return exec_sdpa_f32(node, q, k, v, nullptr, scale, causal);
}

ggml_status exec_flash_attn_f16_head40(const ggml_tensor* node) {
    const float scale = op_param_f32(node, 0);
    auto q = fetch_tensor_as_f32_flat(node->src[0]);
    auto k = fetch_tensor_as_f32_flat(node->src[1]);
    auto v = fetch_tensor_as_f32_flat(node->src[2]);
    return exec_sdpa_f32(node, q, k, v, nullptr, scale, /*causal=*/false);
}

ggml_status exec_convrot_linear(const ggml_tensor* node) {
    const ggml_tensor* w_i8 = node->src[0];
    const ggml_tensor* x_t = node->src[1];
    const ggml_tensor* w_sc = node->src[2];
    const ggml_tensor* bias_t = node->src[3];
    const int32_t group_size = op_param_i32(node, 0);
    if (!w_i8 || !x_t || !w_sc || group_size != 256) return GGML_STATUS_FAILED;

    const int64_t K = w_i8->ne[0];
    const int64_t N = w_i8->ne[1];
    const int64_t tokens = x_t->ne[1] * x_t->ne[2] * x_t->ne[3];
    if (K <= 0 || N <= 0 || tokens <= 0 || (K % group_size) != 0) return GGML_STATUS_FAILED;

    auto w_raw = fetch_tensor_bytes(w_i8);
    const int8_t* wp = reinterpret_cast<const int8_t*>(w_raw.data() + (w_i8->view_src ? w_i8->view_offs : 0u));
    auto x = fetch_tensor_as_f32_flat(x_t);
    auto ws = fetch_tensor_as_f32_flat(w_sc);
    std::vector<float> bias;
    if (bias_t) bias = fetch_tensor_as_f32_flat(bias_t);

    std::vector<int8_t> qx(static_cast<size_t>(tokens * K));
    std::vector<float> x_scale(static_cast<size_t>(tokens));
    const int64_t n_groups = K / group_size;

    g_thread_pool().parallel_for(static_cast<size_t>(tokens), 1u, [&](size_t tb, size_t te) {
        std::vector<float> row(static_cast<size_t>(K));
        std::vector<float> buf0(static_cast<size_t>(group_size));
        std::vector<float> buf1(static_cast<size_t>(group_size));
        for (size_t tok = tb; tok < te; ++tok) {
            std::memcpy(row.data(), x.data() + tok * static_cast<size_t>(K), static_cast<size_t>(K) * sizeof(float));
            for (int64_t g = 0; g < n_groups; ++g) {
                float* src = row.data() + static_cast<size_t>(g * group_size);
                float* dst = buf0.data();
                for (int stage = 0; stage < 4; ++stage) {
                    const int stride = (stage == 0) ? 1 : (stage == 1 ? 4 : (stage == 2 ? 16 : 64));
                    for (int lane = 0; lane < 256; ++lane) {
                        const int d = (lane / stride) & 3;
                        const int base = lane - d * stride;
                        dst[lane] = 0.5f * h4_row_dot(d, src[base], src[base + stride],
                                                      src[base + 2 * stride], src[base + 3 * stride]);
                    }
                    if (stage == 0) {
                        src = buf0.data();
                        dst = buf1.data();
                    } else if (stage == 1) {
                        src = buf1.data();
                        dst = buf0.data();
                    } else if (stage == 2) {
                        src = buf0.data();
                        dst = row.data() + static_cast<size_t>(g * group_size);
                    }
                }
            }
            float max_abs = 0.0f;
            for (int64_t c = 0; c < K; ++c) max_abs = std::max(max_abs, std::fabs(row[static_cast<size_t>(c)]));
            const float sc = std::max(max_abs / 127.0f, 1.0e-8f);
            x_scale[tok] = sc;
            int8_t* qr = qx.data() + tok * static_cast<size_t>(K);
            for (int64_t c = 0; c < K; ++c) {
                const long qv = std::lrint(row[static_cast<size_t>(c)] / sc);
                qr[static_cast<size_t>(c)] = static_cast<int8_t>(std::max<long>(-128, std::min<long>(127, qv)));
            }
        }
    });

    std::vector<float> out(static_cast<size_t>(tokens * N), 0.0f);
    g_thread_pool().parallel_for(static_cast<size_t>(N), 8u, [&](size_t nb, size_t ne) {
        for (size_t row = nb; row < ne; ++row) {
            const int8_t* wr = wp + row * static_cast<size_t>(K);
            const float wscale = ws[row];
            const float bval = bias.empty() ? 0.0f : bias[row];
            for (int64_t tok = 0; tok < tokens; ++tok) {
                const int8_t* qr = qx.data() + static_cast<size_t>(tok * K);
                int32_t acc = 0;
                for (int64_t c = 0; c < K; ++c) acc += static_cast<int32_t>(wr[c]) * static_cast<int32_t>(qr[c]);
                out[static_cast<size_t>(tok) * static_cast<size_t>(N) + row] =
                    static_cast<float>(acc) * wscale * x_scale[static_cast<size_t>(tok)] + bval;
            }
        }
    });
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_add_scaled(const ggml_tensor* node) {
    std::vector<int8_t> a, b;
    float a_d = 0.0f, b_d = 0.0f;
    if (!read_i8_s_tensor(node->src[0], a, a_d) || !read_i8_s_tensor(node->src[1], b, b_d)) {
        return GGML_STATUS_FAILED;
    }
    auto gamma = fetch_tensor_as_f32_flat(node->src[2]);
    const size_t ne0 = static_cast<size_t>(node->src[0]->ne[0]);
    if (ne0 == 0 || gamma.size() < ne0 || a.size() != b.size()) return GGML_STATUS_FAILED;
    std::vector<float> stage(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        stage[i] = static_cast<float>(a[i]) * a_d * gamma[i % ne0] + static_cast<float>(b[i]) * b_d;
    }
    std::vector<int8_t> out_q;
    float out_d = 0.0f;
    quantize_f32_to_i8_s(stage, /*relu=*/false, out_q, out_d);
    write_i8_s_tensor(node, out_q, out_d);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_rms_norm_scaled(const ggml_tensor* node) {
    std::vector<int8_t> x;
    float x_d = 0.0f;
    if (!read_i8_s_tensor(node->src[0], x, x_d)) return GGML_STATUS_FAILED;
    auto gamma = fetch_tensor_as_f32_flat(node->src[1]);
    const float eps = op_param_f32(node, 0);
    const size_t ne0 = static_cast<size_t>(node->src[0]->ne[0]);
    if (ne0 == 0 || gamma.size() < ne0) return GGML_STATUS_FAILED;
    const size_t nr = x.size() / ne0;
    std::vector<float> stage(x.size(), 0.0f);
    const double eps_q = (x_d != 0.0f) ? (static_cast<double>(eps) / (static_cast<double>(x_d) * static_cast<double>(x_d))) : 0.0;
    for (size_t ir = 0; ir < nr; ++ir) {
        const int8_t* xr = x.data() + ir * ne0;
        float* sr = stage.data() + ir * ne0;
        if (x_d == 0.0f) continue;
        int64_t sum_sq = 0;
        for (size_t i = 0; i < ne0; ++i) sum_sq += static_cast<int32_t>(xr[i]) * static_cast<int32_t>(xr[i]);
        const float rms_inv = 1.0f / std::sqrt(static_cast<float>(static_cast<double>(sum_sq) / static_cast<double>(ne0) + eps_q));
        for (size_t i = 0; i < ne0; ++i) sr[i] = static_cast<float>(xr[i]) * rms_inv * gamma[i];
    }
    std::vector<int8_t> out_q;
    float out_d = 0.0f;
    quantize_f32_to_i8_s(stage, /*relu=*/false, out_q, out_d);
    write_i8_s_tensor(node, out_q, out_d);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_mul_mat_add(const ggml_tensor* node, bool relu) {
    const ggml_tensor* src0 = node->src[0];
    const ggml_tensor* src1 = node->src[1];
    const ggml_tensor* src2 = node->src[2];
    std::vector<int8_t> w, x;
    float w_d = 0.0f, x_d = 0.0f;
    if (!read_i8_s_tensor(src0, w, w_d) || !read_i8_s_tensor(src1, x, x_d)) return GGML_STATUS_FAILED;
    auto bias = fetch_tensor_as_f32_flat(src2);
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2], ne11 = src1->ne[1];
    const bool depthwise = (ne01 == 1 && ne02 > 1);
    const int64_t OC = depthwise ? ne02 : ne01;
    const float combined_d = w_d * x_d;
    std::vector<float> stage(static_cast<size_t>(ne11 * OC), 0.0f);

    if (depthwise) {
        g_thread_pool().parallel_for(static_cast<size_t>(ne02), 4u, [&](size_t cb, size_t ce) {
            for (size_t ch = cb; ch < ce; ++ch) {
                const int8_t* wch = w.data() + ch * static_cast<size_t>(ne00);
                const float bv = bias[ch];
                for (int64_t col = 0; col < ne11; ++col) {
                    const int8_t* xc = x.data() + (ch * static_cast<size_t>(ne11) + static_cast<size_t>(col)) * static_cast<size_t>(ne00);
                    int32_t acc = 0;
                    for (int64_t k = 0; k < ne00; ++k) acc += static_cast<int32_t>(wch[k]) * static_cast<int32_t>(xc[k]);
                    stage[ch * static_cast<size_t>(ne11) + static_cast<size_t>(col)] = static_cast<float>(acc) * combined_d + bv;
                }
            }
        });
    } else {
        g_thread_pool().parallel_for(static_cast<size_t>(ne11), 4u, [&](size_t cb, size_t ce) {
            for (size_t col = cb; col < ce; ++col) {
                const int8_t* xc = x.data() + col * static_cast<size_t>(ne00);
                for (int64_t oc = 0; oc < ne01; ++oc) {
                    const int8_t* wr = w.data() + static_cast<size_t>(oc * ne00);
                    int32_t acc = 0;
                    for (int64_t k = 0; k < ne00; ++k) acc += static_cast<int32_t>(wr[k]) * static_cast<int32_t>(xc[k]);
                    stage[col * static_cast<size_t>(ne01) + static_cast<size_t>(oc)] =
                        static_cast<float>(acc) * combined_d + bias[static_cast<size_t>(oc)];
                }
            }
        });
    }
    std::vector<int8_t> out_q;
    float out_d = 0.0f;
    quantize_f32_to_i8_s(stage, relu, out_q, out_d);
    write_i8_s_tensor(node, out_q, out_d);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_im2col_asym(const ggml_tensor* node) {
    const ggml_tensor* src0 = node->src[0];
    const ggml_tensor* src1 = node->src[1];
    const int32_t s0 = op_param_i32(node, 0);
    const int32_t lp0 = op_param_i32(node, 2);
    const int32_t d0 = op_param_i32(node, 4);
    const bool is_2d = op_param_i32(node, 6) == 1;
    if (is_2d || s0 <= 0 || d0 <= 0) return GGML_STATUS_FAILED;

    const int64_t KW = src0->ne[0], IC = src0->ne[1];
    const int64_t IW = src1->ne[0], N = src1->ne[2];
    const int64_t OW = node->ne[1];

    if (src1->type == GGML_TYPE_I8_S && node->type == GGML_TYPE_I8_S) {
        std::vector<int8_t> x;
        float x_d = 0.0f;
        if (!read_i8_s_tensor(src1, x, x_d)) return GGML_STATUS_FAILED;
        std::vector<int8_t> out(static_cast<size_t>(N * OW * IC * KW), 0);
        for (int64_t in = 0; in < N; ++in) {
            for (int64_t iow = 0; iow < OW; ++iow) {
                int8_t* dst_col = out.data() + static_cast<size_t>((in * OW + iow) * (IC * KW));
                for (int64_t iic = 0; iic < IC; ++iic) {
                    const int8_t* sc = x.data() + static_cast<size_t>((in * IC + iic) * IW);
                    for (int64_t ikw = 0; ikw < KW; ++ikw) {
                        const int64_t iiw = iow * s0 + ikw * d0 - lp0;
                        dst_col[static_cast<size_t>(iic * KW + ikw)] = (iiw < 0 || iiw >= IW) ? 0 : sc[static_cast<size_t>(iiw)];
                    }
                }
            }
        }
        write_i8_s_tensor(node, out, x_d);
        return GGML_STATUS_SUCCESS;
    }

    auto x = fetch_tensor_as_f32_flat(src1);
    std::vector<float> out(static_cast<size_t>(N * OW * IC * KW), 0.0f);
    for (int64_t in = 0; in < N; ++in) {
        for (int64_t iow = 0; iow < OW; ++iow) {
            float* dst_col = out.data() + static_cast<size_t>((in * OW + iow) * (IC * KW));
            for (int64_t iic = 0; iic < IC; ++iic) {
                const float* sc = x.data() + static_cast<size_t>((in * IC + iic) * IW);
                for (int64_t ikw = 0; ikw < KW; ++ikw) {
                    const int64_t iiw = iow * s0 + ikw * d0 - lp0;
                    dst_col[static_cast<size_t>(iic * KW + ikw)] = (iiw < 0 || iiw >= IW) ? 0.0f : sc[static_cast<size_t>(iiw)];
                }
            }
        }
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_conv3d_concat_pad_spatial_gemm(const ggml_tensor* node) {
    const ggml_tensor* a_t = node->src[0];
    const ggml_tensor* b_t = node->src[1];
    const ggml_tensor* w_t = node->src[2];
    if (!a_t || !b_t || !w_t || w_t->ne[0] != 3 || w_t->ne[1] != 3 || w_t->ne[2] != 3) {
        return GGML_STATUS_FAILED;
    }
    const int32_t lp0 = op_param_i32(node, 0);
    const int32_t lp1 = op_param_i32(node, 2);
    const int32_t lp2 = op_param_i32(node, 4);

    const int64_t W = a_t->ne[0], H = a_t->ne[1], AT = a_t->ne[2], IC = a_t->ne[3];
    const int64_t BT = b_t->ne[2];
    const int64_t OW = node->ne[0], OH = node->ne[1], OD = node->ne[2], OC = node->ne[3];
    if (w_t->ne[3] != IC * OC) return GGML_STATUS_FAILED;

    auto a = fetch_tensor_as_f32_flat(a_t);
    auto b = fetch_tensor_as_f32_flat(b_t);
    auto w = fetch_tensor_as_f32_flat(w_t);
    std::vector<float> out(static_cast<size_t>(OW * OH * OD * OC), 0.0f);

    const auto sample_concat = [&](int64_t ic, int64_t id, int64_t ih, int64_t iw) -> float {
        if (iw < 0 || iw >= W || ih < 0 || ih >= H || id < 0 || id >= AT + BT) return 0.0f;
        if (id < AT) {
            return a[static_cast<size_t>(((ic * AT + id) * H + ih) * W + iw)];
        }
        return b[static_cast<size_t>(((ic * BT + (id - AT)) * H + ih) * W + iw)];
    };

    g_thread_pool().parallel_for(static_cast<size_t>(OC), 1u, [&](size_t ocb, size_t oce) {
        for (size_t oc = ocb; oc < oce; ++oc) {
            for (int64_t od = 0; od < OD; ++od) {
                for (int64_t oh = 0; oh < OH; ++oh) {
                    for (int64_t ow = 0; ow < OW; ++ow) {
                        double acc = 0.0;
                        for (int64_t ic = 0; ic < IC; ++ic) {
                            const float* wbase = w.data() + static_cast<size_t>((static_cast<int64_t>(oc) * IC + ic) * 27);
                            for (int64_t kd = 0; kd < 3; ++kd) {
                                const int64_t id = od + kd - lp2;
                                if (id < 0 || id >= AT + BT) continue;
                                for (int64_t kh = 0; kh < 3; ++kh) {
                                    const int64_t ih = oh + kh - lp1;
                                    if (ih < 0 || ih >= H) continue;
                                    for (int64_t kw = 0; kw < 3; ++kw) {
                                        const int64_t iw = ow + kw - lp0;
                                        if (iw < 0 || iw >= W) continue;
                                        const float wv = wbase[static_cast<size_t>(kw + kh * 3 + kd * 9)];
                                        acc += static_cast<double>(sample_concat(ic, id, ih, iw)) * static_cast<double>(wv);
                                    }
                                }
                            }
                        }
                        out[static_cast<size_t>((((static_cast<int64_t>(oc) * OD + od) * OH + oh) * OW) + ow)] =
                            static_cast<float>(acc);
                    }
                }
            }
        }
    });
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_rms_norm_channels(const ggml_tensor* node, bool apply_silu, bool add_bias) {
    const ggml_tensor* x_t = node->src[0];
    const ggml_tensor* bias_t = add_bias ? node->src[1] : nullptr;
    const ggml_tensor* gamma_t = add_bias ? node->src[2] : node->src[1];
    if (!x_t || !gamma_t || (add_bias && !bias_t)) return GGML_STATUS_FAILED;

    const float eps = op_param_f32(node, 0);
    const int64_t ne0 = x_t->ne[0], ne1 = x_t->ne[1], ne2 = x_t->ne[2], C = x_t->ne[3];
    const int64_t rows = ne0 * ne1 * ne2;
    if (rows <= 0 || C <= 0) return GGML_STATUS_FAILED;

    auto x = fetch_tensor_as_f32_flat(x_t);
    auto gamma = fetch_tensor_as_f32_flat(gamma_t);
    std::vector<float> bias;
    if (add_bias) bias = fetch_tensor_as_f32_flat(bias_t);
    std::vector<float> out(x.size(), 0.0f);

    g_thread_pool().parallel_for(static_cast<size_t>(rows), 64u, [&](size_t rb, size_t re) {
        for (size_t r = rb; r < re; ++r) {
            double sum_sq = 0.0;
            for (int64_t c = 0; c < C; ++c) {
                const float v = x[static_cast<size_t>(c) * static_cast<size_t>(rows) + r];
                const float shifted = add_bias ? (v + bias[static_cast<size_t>(c)]) : v;
                sum_sq += static_cast<double>(shifted) * static_cast<double>(shifted);
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(C)) + eps);
            for (int64_t c = 0; c < C; ++c) {
                const size_t idx = static_cast<size_t>(c) * static_cast<size_t>(rows) + r;
                const float shifted = add_bias ? (x[idx] + bias[static_cast<size_t>(c)]) : x[idx];
                float y = shifted * inv * gamma[static_cast<size_t>(c)];
                if (apply_silu) y = y / (1.0f + std::exp(-y));
                out[idx] = y;
            }
        }
    });
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_rope_interleaved_pairs(const ggml_tensor* node) {
    const ggml_tensor* even_t = node->src[0];
    const ggml_tensor* odd_t = node->src[1];
    const ggml_tensor* cos_t = node->src[2];
    const ggml_tensor* sin_t = node->src[3];
    if (!even_t || !odd_t || !cos_t || !sin_t || node->ne[0] != 2) return GGML_STATUS_FAILED;
    auto ev = fetch_tensor_as_f32_flat(even_t);
    auto od = fetch_tensor_as_f32_flat(odd_t);
    auto co = fetch_tensor_as_f32_flat(cos_t);
    auto si = fetch_tensor_as_f32_flat(sin_t);
    const size_t n = ev.size();
    if (od.size() != n || co.size() != n || si.size() != n) return GGML_STATUS_FAILED;
    std::vector<float> out(n * 2u);
    for (size_t i = 0; i < n; ++i) {
        const float x0 = ev[i], x1 = od[i], c = co[i], s = si[i];
        out[2u * i + 0u] = x0 * c - x1 * s;
        out[2u * i + 1u] = x1 * c + x0 * s;
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_mul_mat_acc(const ggml_tensor* node) {
    const ggml_tensor* a_t = node->src[0];
    const ggml_tensor* b_t = node->src[1];
    if (!a_t || !b_t) return GGML_STATUS_FAILED;
    const int64_t K = a_t->ne[0], M = a_t->ne[1], N = b_t->ne[1];
    if (b_t->ne[0] != K || node->ne[0] != M || node->ne[1] != N) return GGML_STATUS_FAILED;
    auto a = fetch_tensor_as_f32_flat(a_t);
    auto b = fetch_tensor_as_f32_flat(b_t);
    auto c = fetch_tensor_as_f32_flat(node);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t m = 0; m < M; ++m) {
            float sum = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                sum += a[static_cast<size_t>(m * K + k)] * b[static_cast<size_t>(n * K + k)];
            }
            c[static_cast<size_t>(n * M + m)] += sum;
        }
    }
    store_f32_to_tensor(node, c);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_snake_1d(const ggml_tensor* node) {
    const ggml_tensor* x_t = node->src[0];
    const ggml_tensor* a_t = node->src[1];
    if (!x_t || !a_t || a_t->ne[0] != x_t->ne[0]) return GGML_STATUS_FAILED;
    auto x = fetch_tensor_as_f32_flat(x_t);
    auto a = fetch_tensor_as_f32_flat(a_t);
    const size_t nc = static_cast<size_t>(x_t->ne[0]);
    const size_t nt = (nc > 0) ? (x.size() / nc) : 0u;
    std::vector<float> y(x.size());
    g_thread_pool().parallel_for(nt, 16u, [&](size_t tb, size_t te) {
        for (size_t t = tb; t < te; ++t) {
            const float* xr = x.data() + t * nc;
            float* yr = y.data() + t * nc;
            for (size_t c = 0; c < nc; ++c) {
                const float av = a[c];
                const float xv = xr[c];
                const float s = std::sin(xv * av);
                yr[c] = xv + (s * s) / av;
            }
        }
    });
    store_f32_to_tensor(node, y);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_ssm_conv_causal_silu(const ggml_tensor* node) {
    const ggml_tensor* x_t = node->src[0];
    const ggml_tensor* w_t = node->src[1];
    const ggml_tensor* b_t = node->src[2];
    if (!x_t || !w_t || !b_t) return GGML_STATUS_FAILED;
    const int64_t taps = w_t->ne[0], channels = x_t->ne[1], tokens = x_t->ne[0], seqs = x_t->ne[2];
    auto x = fetch_tensor_as_f32_flat(x_t);
    auto w = fetch_tensor_as_f32_flat(w_t);
    auto bias = fetch_tensor_as_f32_flat(b_t);
    std::vector<float> out(static_cast<size_t>(channels * tokens * seqs), 0.0f);

    g_thread_pool().parallel_for(static_cast<size_t>(seqs * channels), 16u, [&](size_t ib, size_t ie) {
        for (size_t idx = ib; idx < ie; ++idx) {
            const int64_t seq = static_cast<int64_t>(idx) / channels;
            const int64_t ch = static_cast<int64_t>(idx) % channels;
            const float* x_ch = x.data() + static_cast<size_t>((seq * channels + ch) * tokens);
            const float* w_ch = w.data() + static_cast<size_t>(ch * taps);
            const float bv = bias[static_cast<size_t>(ch)];
            for (int64_t t = 0; t < tokens; ++t) {
                float v = bv;
                for (int64_t k = std::max<int64_t>(0, taps - 1 - t); k < taps; ++k) {
                    v = std::fma(x_ch[static_cast<size_t>(t + k - taps + 1)], w_ch[static_cast<size_t>(k)], v);
                }
                const float silu = v / (1.0f + std::exp(-v));
                out[static_cast<size_t>((seq * tokens + t) * channels + ch)] = silu;
            }
        }
    });
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_ssm_scan_mamba1(const ggml_tensor* node) {
    for (int i = 0; i < 9; ++i) if (!node->src[i]) return GGML_STATUS_FAILED;
    const ggml_tensor* init_t = node->src[0];
    const ggml_tensor* x_t = node->src[1];
    const ggml_tensor* proj_t = node->src[2];
    const ggml_tensor* a_t = node->src[3];
    const ggml_tensor* ids_t = node->src[4];
    const ggml_tensor* dw_t = node->src[5];
    const ggml_tensor* db_t = node->src[6];
    const ggml_tensor* d_t = node->src[7];
    const ggml_tensor* gate_t = node->src[8];

    const int64_t size = init_t->ne[0];
    const int64_t channels = x_t->ne[1];
    const int64_t tokens = x_t->ne[2];
    const int64_t seqs = x_t->ne[3];
    const int64_t rank = dw_t->ne[0];
    const int64_t decay_stride = a_t->ne[0];

    auto init = fetch_tensor_as_f32_flat(init_t);
    auto x = fetch_tensor_as_f32_flat(x_t);
    auto proj = fetch_tensor_as_f32_flat(proj_t);
    auto A = fetch_tensor_as_f32_flat(a_t);
    auto ids = fetch_tensor_i64_flat(ids_t);
    auto dw = fetch_tensor_as_f32_flat(dw_t);
    auto db = fetch_tensor_as_f32_flat(db_t);
    auto D = fetch_tensor_as_f32_flat(d_t);
    auto gate = fetch_tensor_as_f32_flat(gate_t);

    const int64_t proj_stride = proj_t->ne[0];
    const int64_t init_ne1 = init_t->ne[1];
    const int64_t init_ne2 = init_t->ne[2];
    const int64_t x_ne0 = x_t->ne[0];
    std::vector<float> out(static_cast<size_t>(ggml_nelements(node)), 0.0f);
    float* final_state = out.data() + static_cast<size_t>(channels * tokens * seqs);

    g_thread_pool().parallel_for(static_cast<size_t>(seqs * channels), 8u, [&](size_t ib, size_t ie) {
        std::vector<float> state(static_cast<size_t>(size));
        for (size_t idx = ib; idx < ie; ++idx) {
            const int64_t seq = static_cast<int64_t>(idx) / channels;
            const int64_t ch = static_cast<int64_t>(idx) % channels;
            const int64_t sid = ids[static_cast<size_t>(seq)];
            if (sid < 0 || sid >= init_t->ne[3]) continue;
            const size_t init_off = static_cast<size_t>(((sid * init_ne2 + ch) * init_ne1) * size);
            for (int64_t n = 0; n < size; ++n) state[static_cast<size_t>(n)] = init[init_off + static_cast<size_t>(n)];
            const float dt_b = db[static_cast<size_t>(ch)];
            const float skip = D[static_cast<size_t>(ch)];
            const float* dw_c = dw.data() + static_cast<size_t>(ch * rank);

            for (int64_t t = 0; t < tokens; ++t) {
                const float* p = proj.data() + static_cast<size_t>((seq * tokens + t) * proj_stride);
                const float sample = x[static_cast<size_t>(((seq * tokens + t) * channels + ch) * x_ne0)];
                const float z = gate[static_cast<size_t>((seq * tokens + t) * channels + ch)];
                float delta = dt_b;
                for (int64_t k = 0; k < rank; ++k) delta = std::fma(dw_c[static_cast<size_t>(k)], p[static_cast<size_t>(k)], delta);
                const float soft_dt = (delta <= 20.0f) ? std::log(1.0f + std::exp(delta)) : delta;
                const float inj = sample * soft_dt;
                float sum = 0.0f;
                for (int64_t n = 0; n < size; ++n) {
                    const float dec = A[static_cast<size_t>(ch * decay_stride + (decay_stride == 1 ? 0 : n))];
                    const float fac = std::exp(soft_dt * dec);
                    const float bv = p[static_cast<size_t>(rank + n)];
                    const float cv = p[static_cast<size_t>(rank + size + n)];
                    state[static_cast<size_t>(n)] = std::fma(state[static_cast<size_t>(n)], fac, bv * inj);
                    sum = std::fma(state[static_cast<size_t>(n)], cv, sum);
                }
                const float z_silu = z / (1.0f + std::exp(-z));
                out[static_cast<size_t>((seq * tokens + t) * channels + ch)] = z_silu * (sum + sample * skip);
            }
            for (int64_t n = 0; n < size; ++n) {
                final_state[static_cast<size_t>((seq * channels + ch) * size + n)] = state[static_cast<size_t>(n)];
            }
        }
    });
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_gru_scan(const ggml_tensor* node) {
    for (int i = 0; i < 4; ++i) if (!node->src[i]) return GGML_STATUS_FAILED;
    auto x = fetch_tensor_as_f32_flat(node->src[0]);
    auto wf = fetch_tensor_as_f32_flat(node->src[1]);
    auto bias = fetch_tensor_as_f32_flat(node->src[2]);
    auto initial = fetch_tensor_as_f32_flat(node->src[3]);
    const int64_t h = node->ne[0], batches = node->ne[1], frames = node->ne[2], dirs = node->ne[3];
    std::vector<float> out(static_cast<size_t>(h * batches * frames * dirs), 0.0f);

    g_thread_pool().parallel_for(static_cast<size_t>(batches * dirs), 1u, [&](size_t sb, size_t se) {
        for (size_t seq = sb; seq < se; ++seq) {
            const int64_t d = static_cast<int64_t>(seq) / batches;
            const int64_t b = static_cast<int64_t>(seq) % batches;
            for (int64_t step = 0; step < frames; ++step) {
                const int64_t t = (d == 1) ? (frames - 1 - step) : step;
                const float* prev = step
                    ? (out.data() + static_cast<size_t>(((d * frames + (d == 1 ? t + 1 : t - 1)) * batches + b) * h))
                    : (initial.data() + seq * static_cast<size_t>(h));
                const float* gates = x.data() + static_cast<size_t>(((d * frames + t) * batches + b) * 3 * h);
                float* next = out.data() + static_cast<size_t>(((d * frames + t) * batches + b) * h);
                for (int64_t j = 0; j < h; ++j) {
                    float r = 0.0f, z = 0.0f, n = 0.0f;
                    for (int64_t c = 0; c < h; ++c) {
                        const size_t wi = static_cast<size_t>((d * h + c) * 3 * h + j);
                        const float v = prev[static_cast<size_t>(c)];
                        r += v * wf[wi];
                        z += v * wf[wi + static_cast<size_t>(h)];
                        n += v * wf[wi + static_cast<size_t>(2 * h)];
                    }
                    r = 1.0f / (1.0f + std::exp(-(gates[static_cast<size_t>(j)] + (r + bias[static_cast<size_t>(d * 3 * h + j)]))));
                    z = 1.0f / (1.0f + std::exp(-(gates[static_cast<size_t>(j + h)] + (z + bias[static_cast<size_t>(d * 3 * h + j + h)]))));
                    n = std::tanh(gates[static_cast<size_t>(j + 2 * h)] + r * (n + bias[static_cast<size_t>(d * 3 * h + j + 2 * h)]));
                    next[static_cast<size_t>(j)] = n + z * (prev[static_cast<size_t>(j)] - n);
                }
            }
        }
    });
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_gru_cell(const ggml_tensor* node) {
    for (int i = 0; i < 4; ++i) if (!node->src[i]) return GGML_STATUS_FAILED;
    const ggml_tensor* prev_t = node->src[3];
    const int64_t h = prev_t->ne[0], batches = prev_t->ne[1];
    const int64_t count = ggml_nelements(prev_t);
    int64_t frame = 0;
    std::memcpy(&frame, node->op_params, sizeof(frame));
    if (frame < 0 || (frame + 1) * count > ggml_nelements(node)) return GGML_STATUS_FAILED;

    auto x = fetch_tensor_as_f32_flat(node->src[0]);
    auto rec = fetch_tensor_as_f32_flat(node->src[1]);
    auto bias = fetch_tensor_as_f32_flat(node->src[2]);
    auto prev = fetch_tensor_as_f32_flat(prev_t);
    auto out = fetch_tensor_as_f32_flat(node);

    const int64_t x0 = node->src[0]->ne[0], x1 = node->src[0]->ne[1];
    const int64_t r0 = node->src[1]->ne[0], r1 = node->src[1]->ne[1];
    const int64_t b0 = node->src[2]->ne[0], b1 = node->src[2]->ne[1];

    float* dst_frame = out.data() + static_cast<size_t>(frame * count);
    for (int64_t i = 0; i < count; ++i) {
        const int64_t j = i % h;
        const int64_t b = (i / h) % batches;
        const int64_t d = i / (h * batches);
        const float* a = x.data() + static_cast<size_t>((d * x1 + b) * x0 + j);
        const float* q = rec.data() + static_cast<size_t>((d * r1 + b) * r0 + j);
        const float* v = bias.data() + static_cast<size_t>((d * b1) * b0 + j);
        const float p = prev[static_cast<size_t>(i)];
        const float r = 1.0f / (1.0f + std::exp(-(a[0] + (q[0] + v[0]))));
        const float z = 1.0f / (1.0f + std::exp(-(a[h] + (q[h] + v[h]))));
        const float n = std::tanh(a[2 * h] + r * (q[2 * h] + v[2 * h]));
        dst_frame[static_cast<size_t>(i)] = n + z * (p - n);
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_affine(const ggml_tensor* node) {
    const int32_t axis = op_param_i32(node, 0);
    if (axis < 0 || axis >= 4 || !node->src[0] || !node->src[1] || !node->src[2]) return GGML_STATUS_FAILED;
    int64_t stride = 1;
    for (int d = 0; d < axis; ++d) stride *= node->ne[d];
    const int64_t channels = node->ne[axis];
    if (stride <= 0 || channels <= 0) return GGML_STATUS_FAILED;
    auto x = fetch_tensor_as_f32_flat(node->src[0]);
    auto scale = fetch_tensor_as_f32_flat(node->src[1]);
    auto bias = fetch_tensor_as_f32_flat(node->src[2]);
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const size_t c = (i / static_cast<size_t>(stride)) % static_cast<size_t>(channels);
        out[i] = x[i] * scale[c] + bias[c];
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_conv_2d_dw_sparse(const ggml_tensor* node) {
    const ggml_tensor* w_t = node->src[0];
    const ggml_tensor* x_t = node->src[1];
    const ggml_tensor* off_t = node->src[2];
    if (!w_t || !x_t || !off_t) return GGML_STATUS_FAILED;
    const int64_t width = node->ne[0], height = node->ne[1], channels = node->ne[2];
    const int64_t taps = w_t->ne[0];
    auto w = fetch_tensor_as_f32_flat(w_t);
    auto x = fetch_tensor_as_f32_flat(x_t);
    auto offsets = fetch_tensor_i64_flat(off_t);
    const size_t count = static_cast<size_t>(ggml_nelements(node));
    std::vector<float> out(count, 0.0f);
    g_thread_pool().parallel_for(count, 256u, [&](size_t ib, size_t ie) {
        for (size_t i = ib; i < ie; ++i) {
            const int64_t ii = static_cast<int64_t>(i);
            const int64_t ix = ii % width;
            const int64_t iy = (ii / width) % height;
            const int64_t plane = ii / (width * height);
            const int64_t ch = plane % channels;
            double sum = 0.0;
            for (int64_t k = 0; k < taps; ++k) {
                const int64_t sx = ix + offsets[static_cast<size_t>(2 * k)];
                const int64_t sy = iy + offsets[static_cast<size_t>(2 * k + 1)];
                if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                    sum += static_cast<double>(x[static_cast<size_t>((plane * height + sy) * width + sx)]) *
                           static_cast<double>(w[static_cast<size_t>(ch * taps + k)]);
                }
            }
            out[i] = static_cast<float>(sum);
        }
    });
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_leaky_relu(const ggml_tensor* node) {
    const float slope = op_param_f32(node, 0);
    auto x = fetch_tensor_as_f32_flat(node->src[0]);
    for (float& v : x) v = (v > 0.0f) ? v : (v * slope);
    store_f32_to_tensor(node, x);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_pad_reflect_1d(const ggml_tensor* node) {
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

ggml_status exec_roll(const ggml_tensor* node) {
    const ggml_tensor* s = node->src[0];
    const int64_t sh[4] = {
        op_param_i32(node, 0), op_param_i32(node, 1), op_param_i32(node, 2), op_param_i32(node, 3)
    };
    const int64_t ne0 = node->ne[0], ne1 = node->ne[1], ne2 = node->ne[2], ne3 = node->ne[3];
    auto x = fetch_tensor_as_f32_flat(s);
    std::vector<float> out(x.size(), 0.0f);
    auto wrap = [](int64_t i, int64_t shift, int64_t n) {
        int64_t r = (i - shift) % n;
        return r < 0 ? (r + n) : r;
    };
    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        const int64_t s3 = wrap(i3, sh[3], ne3);
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            const int64_t s2 = wrap(i2, sh[2], ne2);
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                const int64_t s1 = wrap(i1, sh[1], ne1);
                const size_t dst_row = static_cast<size_t>(((i3 * ne2 + i2) * ne1 + i1) * ne0);
                const size_t src_row = static_cast<size_t>(((s3 * ne2 + s2) * ne1 + s1) * ne0);
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    out[dst_row + static_cast<size_t>(i0)] = x[src_row + static_cast<size_t>(wrap(i0, sh[0], ne0))];
                }
            }
        }
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_conv_transpose_2d(const ggml_tensor* node) {
    const ggml_tensor* k = node->src[0];
    const ggml_tensor* x_t = node->src[1];
    const int32_t stride = op_param_i32(node, 0);
    if (!k || !x_t || stride <= 0) return GGML_STATUS_FAILED;
    const int64_t KW = k->ne[0], KH = k->ne[1], OC = k->ne[2], IC = k->ne[3];
    const int64_t IW = x_t->ne[0], IH = x_t->ne[1], N = x_t->ne[3];
    const int64_t OW = node->ne[0], OH = node->ne[1];
    auto w = fetch_tensor_as_f32_flat(k);
    auto x = fetch_tensor_as_f32_flat(x_t);
    std::vector<float> out(static_cast<size_t>(N * OC * OH * OW), 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t ic = 0; ic < IC; ++ic) {
            for (int64_t ih = 0; ih < IH; ++ih) {
                for (int64_t iw = 0; iw < IW; ++iw) {
                    const float xv = x[static_cast<size_t>(((n * IC + ic) * IH + ih) * IW + iw)];
                    for (int64_t oc = 0; oc < OC; ++oc) {
                        for (int64_t kh = 0; kh < KH; ++kh) {
                            const int64_t oh = ih * stride + kh;
                            if (oh < 0 || oh >= OH) continue;
                            for (int64_t kw = 0; kw < KW; ++kw) {
                                const int64_t ow = iw * stride + kw;
                                if (ow < 0 || ow >= OW) continue;
                                const float wv = w[static_cast<size_t>(((ic * OC + oc) * KH + kh) * KW + kw)];
                                out[static_cast<size_t>(((n * OC + oc) * OH + oh) * OW + ow)] += xv * wv;
                            }
                        }
                    }
                }
            }
        }
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_pool_2d(const ggml_tensor* node) {
    const ggml_tensor* s = node->src[0];
    const int32_t pop = op_param_i32(node, 0);
    const int32_t k0 = op_param_i32(node, 1), k1 = op_param_i32(node, 2);
    const int32_t s0 = op_param_i32(node, 3), s1 = op_param_i32(node, 4);
    const float p0 = op_param_f32(node, 5), p1 = op_param_f32(node, 6);
    const int32_t ip0 = static_cast<int32_t>(p0), ip1 = static_cast<int32_t>(p1);
    const int64_t IW = s->ne[0], IH = s->ne[1], C = s->ne[2], N = s->ne[3];
    const int64_t OW = node->ne[0], OH = node->ne[1];
    auto x = fetch_tensor_as_f32_flat(s);
    std::vector<float> out(static_cast<size_t>(N * C * OH * OW), 0.0f);
    const bool is_max = (pop == static_cast<int32_t>(GGML_OP_POOL_MAX));
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t oh = 0; oh < OH; ++oh) {
                for (int64_t ow = 0; ow < OW; ++ow) {
                    float acc = is_max ? -std::numeric_limits<float>::infinity() : 0.0f;
                    const float denom = static_cast<float>(k0 * k1);
                    for (int32_t kh = 0; kh < k1; ++kh) {
                        const int64_t ih = oh * s1 + kh - ip1;
                        if (ih < 0 || ih >= IH) continue;
                        for (int32_t kw = 0; kw < k0; ++kw) {
                            const int64_t iw = ow * s0 + kw - ip0;
                            if (iw < 0 || iw >= IW) continue;
                            const float v = x[static_cast<size_t>(((n * C + c) * IH + ih) * IW + iw)];
                            if (is_max) acc = std::max(acc, v);
                            else acc += v;
                        }
                    }
                    out[static_cast<size_t>(((n * C + c) * OH + oh) * OW + ow)] = is_max ? acc : (acc / denom);
                }
            }
        }
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_set_op(const ggml_tensor* node) {
    const ggml_tensor* a_t = node->src[0];
    const ggml_tensor* b_t = node->src[1];
    const size_t nb1 = static_cast<size_t>(op_param_i32(node, 0));
    const size_t nb2 = static_cast<size_t>(op_param_i32(node, 1));
    const size_t nb3 = static_cast<size_t>(op_param_i32(node, 2));
    const size_t offset = static_cast<size_t>(op_param_i32(node, 3));
    const int32_t inplace = op_param_i32(node, 4);
    (void)inplace;

    const size_t esz = ggml_type_size(node->type);
    if (ggml_blck_size(node->type) != 1 || a_t->type != node->type || b_t->type != node->type) {
        return GGML_STATUS_FAILED;
    }
    auto a_raw = fetch_tensor_bytes(a_t);
    auto b_raw = fetch_tensor_bytes(b_t);
    const size_t a_off = a_t->view_src ? a_t->view_offs : 0u;
    const size_t b_off = b_t->view_src ? b_t->view_offs : 0u;
    std::vector<uint8_t> out(a_raw.begin() + static_cast<ptrdiff_t>(a_off),
                             a_raw.begin() + static_cast<ptrdiff_t>(a_off + ggml_nbytes(node)));
    for (int64_t i3 = 0; i3 < b_t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < b_t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < b_t->ne[1]; ++i1) {
                const size_t dpos = offset + static_cast<size_t>(i3) * nb3 +
                                    static_cast<size_t>(i2) * nb2 + static_cast<size_t>(i1) * nb1;
                const size_t spos = b_off + static_cast<size_t>(i3) * b_t->nb[3] +
                                    static_cast<size_t>(i2) * b_t->nb[2] + static_cast<size_t>(i1) * b_t->nb[1];
                const size_t row_bytes = static_cast<size_t>(b_t->ne[0]) * esz;
                if (dpos + row_bytes > out.size() || spos + row_bytes > b_raw.size()) return GGML_STATUS_FAILED;
                std::memcpy(out.data() + dpos, b_raw.data() + spos, row_bytes);
            }
        }
    }
    write_tensor_from_host(node, out.data(), out.size(), /*keep_shadow=*/true);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_add_id(const ggml_tensor* node) {
    auto a = fetch_tensor_as_f32_flat(node->src[0]);
    auto b = fetch_tensor_as_f32_flat(node->src[1]);
    auto ids = fetch_tensor_i64_flat(node->src[2]);
    const int64_t ne0 = node->ne[0], ne1 = node->ne[1], ne2 = node->ne[2];
    const int64_t b1 = node->src[1]->ne[1];
    std::vector<float> out(a.size());
    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            const int64_t id = ids[static_cast<size_t>(i2 * ne1 + i1)];
            if (id < 0 || id >= b1) return GGML_STATUS_FAILED;
            const size_t aoff = static_cast<size_t>((i2 * ne1 + i1) * ne0);
            const size_t boff = static_cast<size_t>(id * ne0);
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                out[aoff + static_cast<size_t>(i0)] = a[aoff + static_cast<size_t>(i0)] + b[boff + static_cast<size_t>(i0)];
            }
        }
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_out_prod(const ggml_tensor* node) {
    auto a = fetch_tensor_as_f32_flat(node->src[0]);
    auto b = fetch_tensor_as_f32_flat(node->src[1]);
    const int64_t M = node->src[0]->ne[0], K = node->src[0]->ne[1], N = node->src[1]->ne[0];
    const int64_t ne2 = node->ne[2], ne3 = node->ne[3];
    const int64_t a2 = node->src[0]->ne[2], a3 = node->src[0]->ne[3];
    const int64_t b2 = node->src[1]->ne[2], b3 = node->src[1]->ne[3];
    std::vector<float> out(static_cast<size_t>(M * N * ne2 * ne3), 0.0f);
    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            const float* ap = a.data() + static_cast<size_t>(((i3 % a3) * a2 + (i2 % a2)) * K * M);
            const float* bp = b.data() + static_cast<size_t>(((i3 % b3) * b2 + (i2 % b2)) * K * N);
            float* cp = out.data() + static_cast<size_t>((i3 * ne2 + i2) * N * M);
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t m = 0; m < M; ++m) {
                    float s = 0.0f;
                    for (int64_t k = 0; k < K; ++k) s += ap[static_cast<size_t>(k * M + m)] * bp[static_cast<size_t>(k * N + n)];
                    cp[static_cast<size_t>(n * M + m)] = s;
                }
            }
        }
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_diag(const ggml_tensor* node) {
    auto a = fetch_tensor_as_f32_flat(node->src[0]);
    const int64_t N = node->ne[0], planes = node->ne[2] * node->ne[3];
    std::vector<float> out(static_cast<size_t>(planes * N * N), 0.0f);
    for (int64_t p = 0; p < planes; ++p) {
        for (int64_t i = 0; i < N; ++i) {
            out[static_cast<size_t>((p * N + i) * N + i)] = a[static_cast<size_t>(p * N + i)];
        }
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_i8_s_copy_or_cast(const ggml_tensor* node) {
    const ggml_tensor* s = node->src[0];
    if (s->type == GGML_TYPE_I8_S && node->type == GGML_TYPE_I8_S) {
        std::vector<int8_t> q;
        float sc = 0.0f;
        if (!read_i8_s_tensor(s, q, sc)) return GGML_STATUS_FAILED;
        write_i8_s_tensor(node, q, sc);
        return GGML_STATUS_SUCCESS;
    }
    if (s->type == GGML_TYPE_I8_S && fallback_float(node->type)) {
        std::vector<int8_t> q;
        float sc = 0.0f;
        if (!read_i8_s_tensor(s, q, sc)) return GGML_STATUS_FAILED;
        std::vector<float> out(q.size());
        for (size_t i = 0; i < q.size(); ++i) out[i] = static_cast<float>(q[i]) * sc;
        store_f32_to_tensor(node, out);
        return GGML_STATUS_SUCCESS;
    }
    if (fallback_float(s->type) && node->type == GGML_TYPE_I8_S) {
        auto vals = fetch_tensor_as_f32_flat(s);
        std::vector<int8_t> q;
        float sc = 0.0f;
        quantize_f32_to_i8_s(vals, /*relu=*/false, q, sc);
        write_i8_s_tensor(node, q, sc);
        return GGML_STATUS_SUCCESS;
    }
    return GGML_STATUS_FAILED;
}

ggml_status exec_audio_unary(const ggml_tensor* node) {
    const auto uop = ggml_get_unary_op(node);
    auto x = fetch_tensor_as_f32_flat(node->src[0]);
    std::vector<float> out(x.size());
    switch (uop) {
        case GGML_UNARY_OP_ROUND_BF16:
            for (size_t i = 0; i < x.size(); ++i) out[i] = bf16_to_f32(f32_to_bf16(x[i]));
            break;
        case GGML_UNARY_OP_RSQRT:
            for (size_t i = 0; i < x.size(); ++i) out[i] = 1.0f / std::sqrt(x[i]);
            break;
        case GGML_UNARY_OP_GELU_ERF_APPROX:
            for (size_t i = 0; i < x.size(); ++i) {
                out[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * 0.70710678118654752440f));
            }
            break;
        case GGML_UNARY_OP_ROUND:
            for (size_t i = 0; i < x.size(); ++i) out[i] = std::round(x[i]);
            break;
        case GGML_UNARY_OP_FLOOR:
            for (size_t i = 0; i < x.size(); ++i) out[i] = std::floor(x[i]);
            break;
        case GGML_UNARY_OP_CEIL:
            for (size_t i = 0; i < x.size(); ++i) out[i] = std::ceil(x[i]);
            break;
        case GGML_UNARY_OP_TRUNC:
            for (size_t i = 0; i < x.size(); ++i) out[i] = std::trunc(x[i]);
            break;
        case GGML_UNARY_OP_HARDSWISH:
            for (size_t i = 0; i < x.size(); ++i) {
                const float hs = std::min(1.0f, std::max(0.0f, (x[i] + 3.0f) / 6.0f));
                out[i] = x[i] * hs;
            }
            break;
        case GGML_UNARY_OP_HARDSIGMOID:
            for (size_t i = 0; i < x.size(); ++i) {
                out[i] = std::min(1.0f, std::max(0.0f, (x[i] + 3.0f) / 6.0f));
            }
            break;
        case GGML_UNARY_OP_EXPM1:
            for (size_t i = 0; i < x.size(); ++i) out[i] = std::expm1(x[i]);
            break;
        default:
            return GGML_STATUS_FAILED;
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_reglu(const ggml_tensor* node) {
    const bool swapped = op_param_i32(node, 1) != 0;
    const int64_t nc = node->ne[0];
    const int64_t nr = ggml_nrows(node);
    std::vector<float> out(static_cast<size_t>(nc * nr));
    if (node->src[1]) {
        auto g = fetch_tensor_as_f32_flat(swapped ? node->src[1] : node->src[0]);
        auto u = fetch_tensor_as_f32_flat(swapped ? node->src[0] : node->src[1]);
        for (size_t i = 0; i < out.size(); ++i) out[i] = std::max(0.0f, g[i]) * u[i];
    } else {
        auto x = fetch_tensor_as_f32_flat(node->src[0]);
        for (int64_t r = 0; r < nr; ++r) {
            const float* row = x.data() + static_cast<size_t>(r * 2 * nc);
            const float* g = swapped ? (row + nc) : row;
            const float* u = swapped ? row : (row + nc);
            float* dst = out.data() + static_cast<size_t>(r * nc);
            for (int64_t c = 0; c < nc; ++c) dst[static_cast<size_t>(c)] = std::max(0.0f, g[static_cast<size_t>(c)]) * u[static_cast<size_t>(c)];
        }
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

ggml_status exec_softmax_extended(const ggml_tensor* node) {
    auto x = fetch_tensor_as_f32_flat(node->src[0]);
    const ggml_tensor* mask_t = node->src[1];
    std::vector<float> mask;
    if (mask_t) mask = fetch_tensor_as_f32_flat(mask_t);
    const float scale = op_param_f32(node, 0);
    const float max_bias = op_param_f32(node, 1);
    const int64_t ne0 = node->ne[0], ne1 = node->ne[1], ne2 = node->ne[2], ne3 = node->ne[3];
    const uint32_t n_head_log2 = 1u << static_cast<uint32_t>(std::floor(std::log2(std::max<int64_t>(1, ne2))));
    const float m0 = std::pow(2.0f, -max_bias / static_cast<float>(n_head_log2));
    const float m1 = std::pow(2.0f, -(max_bias * 0.5f) / static_cast<float>(n_head_log2));

    std::vector<float> out(x.size(), 0.0f);
    const size_t total_rows = static_cast<size_t>(ne3 * ne2 * ne1);
    auto run_rows = [&](size_t r_begin, size_t r_end) {
        for (size_t r = r_begin; r < r_end; ++r) {
            const int64_t i1 = static_cast<int64_t>(r) % ne1;
            const int64_t t23 = static_cast<int64_t>(r) / ne1;
            const int64_t i2 = t23 % ne2;
            const int64_t i3 = t23 / ne2;
            const float slope = (max_bias > 0.0f)
                ? (static_cast<uint32_t>(i2) < n_head_log2
                       ? std::pow(m0, static_cast<float>(i2 + 1))
                       : std::pow(m1, static_cast<float>(2 * (i2 - static_cast<int64_t>(n_head_log2)) + 1)))
                : 1.0f;
            const size_t row = r * static_cast<size_t>(ne0);
            const float* mrow = nullptr;
            if (mask_t) {
                const int64_t m3 = i3 % mask_t->ne[3];
                const int64_t m2 = i2 % mask_t->ne[2];
                const int64_t m1i = i1 % mask_t->ne[1];
                mrow = mask.data() + static_cast<size_t>(((m3 * mask_t->ne[2] + m2) * mask_t->ne[1] + m1i) * mask_t->ne[0]);
            }
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                float v = x[row + static_cast<size_t>(i0)] * scale;
                if (mrow) v += slope * mrow[static_cast<size_t>(i0)];
                out[row + static_cast<size_t>(i0)] = v;
                if (v > mx) mx = v;
            }
            double sum = 0.0;
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                const float v = out[row + static_cast<size_t>(i0)];
                const float w = (v == -std::numeric_limits<float>::infinity() ||
                                 mx == -std::numeric_limits<float>::infinity())
                                    ? 0.0f
                                    : std::exp(v - mx);
                out[row + static_cast<size_t>(i0)] = w;
                sum += static_cast<double>(w);
            }
            const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
            for (int64_t i0 = 0; i0 < ne0; ++i0) out[row + static_cast<size_t>(i0)] *= inv;
        }
    };
    if (total_rows >= 4u && total_rows * static_cast<size_t>(ne0) >= 4096u) {
        g_thread_pool().parallel_for(total_rows, 2u, run_rows, detail::WorkerPool::host_workers());
    } else {
        run_rows(0u, total_rows);
    }
    store_f32_to_tensor(node, out);
    return GGML_STATUS_SUCCESS;
}

bool is_audio_gdn_3d_state(const ggml_tensor* op) {
    if (!op || op->op != GGML_OP_GATED_DELTA_NET || op->type != GGML_TYPE_F32) return false;
    for (int i = 0; i < 6; ++i) {
        if (!op->src[i] || op->src[i]->type != GGML_TYPE_F32) return false;
    }
    if (op->src[6] || op->src[7] || op->src[8] || op->src[9]) return false;
    const ggml_tensor* q = op->src[0];
    const ggml_tensor* k = op->src[1];
    const ggml_tensor* v = op->src[2];
    const ggml_tensor* g = op->src[3];
    const ggml_tensor* beta = op->src[4];
    const ggml_tensor* state = op->src[5];
    const int64_t S_v = v->ne[0];
    const int64_t H = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs = v->ne[3];
    if (S_v <= 0 || H <= 0 || n_tokens <= 0 || n_seqs <= 0) return false;
    // audio.cpp encodes GDN state as 3D [S_v*S_v*H, K, n_seqs, 1] (vs llama.cpp 4D [d, d, h, b]).
    if (state->ne[0] != S_v * S_v * H || state->ne[1] < 1 || state->ne[2] != n_seqs || state->ne[3] != 1) {
        return false;
    }
    const int64_t K = state->ne[1];
    if (op->ne[0] != S_v * H || op->ne[1] != (n_tokens + K * S_v) * n_seqs ||
        op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    for (const ggml_tensor* x : {q, k}) {
        if (x->ne[0] != S_v || x->ne[1] < 1 || (H % x->ne[1]) != 0 ||
            x->ne[2] != n_tokens || x->ne[3] < 1 || (n_seqs % x->ne[3]) != 0) {
            return false;
        }
    }
    if ((g->ne[0] != 1 && g->ne[0] != S_v) || g->ne[1] != H || g->ne[2] != n_tokens || g->ne[3] != n_seqs) {
        return false;
    }
    if (beta->ne[0] != 1 || beta->ne[1] != H || beta->ne[2] != n_tokens || beta->ne[3] != n_seqs) {
        return false;
    }
    return true;
}

ggml_status exec_audio_gated_delta_net(const ggml_tensor* node) {
    if (!is_audio_gdn_3d_state(node)) return GGML_STATUS_FAILED;
    const ggml_tensor* src_q = node->src[0];
    const ggml_tensor* src_k = node->src[1];
    const ggml_tensor* src_v = node->src[2];
    const ggml_tensor* src_g = node->src[3];
    const ggml_tensor* src_beta = node->src[4];
    const ggml_tensor* src_state = node->src[5];

    const int64_t S_v = src_v->ne[0];
    const int64_t H = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs = src_v->ne[3];
    const int64_t neq1 = src_q->ne[1];
    const int64_t nek1 = src_k->ne[1];
    const int64_t rq3 = n_seqs / src_q->ne[3];
    const int64_t rk3 = n_seqs / src_k->ne[3];
    const int64_t g_dim = src_g->ne[0];
    const bool kda = (g_dim == S_v);
    const int64_t K = src_state->ne[1];

    // Prefer DirectTensorView for contiguous inputs/output to eliminate per-step heap allocations.
    DirectTensorView qv, kv, vv, gv, bv, sv, dv;
    const bool dq = ggml_is_contiguous(src_q) && DirectTensorView::try_bind(src_q, false, qv);
    const bool dk = ggml_is_contiguous(src_k) && DirectTensorView::try_bind(src_k, false, kv);
    const bool dv_in = ggml_is_contiguous(src_v) && DirectTensorView::try_bind(src_v, false, vv);
    const bool dg = ggml_is_contiguous(src_g) && DirectTensorView::try_bind(src_g, false, gv);
    const bool db = ggml_is_contiguous(src_beta) && DirectTensorView::try_bind(src_beta, false, bv);
    const bool ds = ggml_is_contiguous(src_state) && DirectTensorView::try_bind(src_state, false, sv);
    const bool dd = ggml_is_contiguous(node) && DirectTensorView::try_bind(node, true, dv) &&
                    (!dq || !DirectTensorView::overlaps(qv, dv)) &&
                    (!dk || !DirectTensorView::overlaps(kv, dv)) &&
                    (!dv_in || !DirectTensorView::overlaps(vv, dv)) &&
                    (!dg || !DirectTensorView::overlaps(gv, dv)) &&
                    (!db || !DirectTensorView::overlaps(bv, dv)) &&
                    (!ds || !DirectTensorView::overlaps(sv, dv));

    std::vector<float> q_own, k_own, v_own, g_own, b_own, s_own, out_own;
    const float* qp = nullptr;
    const float* kp = nullptr;
    const float* vp = nullptr;
    const float* gp = nullptr;
    const float* bp = nullptr;
    const float* sp = nullptr;
    if (dq) { qv.prepare_read(); qp = reinterpret_cast<const float*>(qv.ptr); }
    else { q_own = fetch_tensor_as_f32_flat(src_q); qp = q_own.data(); }
    if (dk) { kv.prepare_read(); kp = reinterpret_cast<const float*>(kv.ptr); }
    else { k_own = fetch_tensor_as_f32_flat(src_k); kp = k_own.data(); }
    if (dv_in) { vv.prepare_read(); vp = reinterpret_cast<const float*>(vv.ptr); }
    else { v_own = fetch_tensor_as_f32_flat(src_v); vp = v_own.data(); }
    if (dg) { gv.prepare_read(); gp = reinterpret_cast<const float*>(gv.ptr); }
    else { g_own = fetch_tensor_as_f32_flat(src_g); gp = g_own.data(); }
    if (db) { bv.prepare_read(); bp = reinterpret_cast<const float*>(bv.ptr); }
    else { b_own = fetch_tensor_as_f32_flat(src_beta); bp = b_own.data(); }
    if (ds) { sv.prepare_read(); sp = reinterpret_cast<const float*>(sv.ptr); }
    else { s_own = fetch_tensor_as_f32_flat(src_state); sp = s_own.data(); }

    const size_t total_out = static_cast<size_t>(ggml_nelements(node));
    float* out_p = nullptr;
    if (dd) { dv.prepare_write(); out_p = reinterpret_cast<float*>(dv.ptr); }
    else { out_own.assign(total_out, 0.0f); out_p = out_own.data(); }

    const size_t attn_elems = static_cast<size_t>(S_v * H * n_tokens * n_seqs);
    const size_t state_per_snap = static_cast<size_t>(S_v * S_v * H * n_seqs);
    const size_t state_seq_stride = static_cast<size_t>(S_v * S_v * H * K);
    float* attn_out_base = out_p;
    float* state_out_base = out_p + attn_elems;
    const int64_t shift = n_tokens - K;
    const float scale = 1.0f / std::sqrt(static_cast<float>(S_v));

    const size_t total_hs = static_cast<size_t>(n_seqs * H);
    auto run_hs = [&](size_t hs_begin, size_t hs_end) {
        std::vector<float> s_work(K > 1 ? static_cast<size_t>(S_v * S_v) : 0u);
        std::vector<float> delta(static_cast<size_t>(S_v));
        for (size_t ir = hs_begin; ir < hs_end; ++ir) {
            const int64_t iv1 = static_cast<int64_t>(ir) % H;
            const int64_t iv3 = static_cast<int64_t>(ir) / H;
            const int64_t iq1 = iv1 % neq1;
            const int64_t ik1 = iv1 % nek1;
            const int64_t iq3 = iv3 / rq3;
            const int64_t ik3 = iv3 / rk3;

            float* s_out = (K > 1)
                ? s_work.data()
                : state_out_base + static_cast<size_t>((iv3 * H + iv1) * S_v * S_v);
            const float* s_in = sp + static_cast<size_t>(iv3) * state_seq_stride +
                                static_cast<size_t>(iv1 * S_v * S_v);
            std::memcpy(s_out, s_in, static_cast<size_t>(S_v * S_v) * sizeof(float));

            for (int64_t t = 0; t < n_tokens; ++t) {
                const float* q_d = qp + static_cast<size_t>(((iq3 * n_tokens + t) * neq1 + iq1) * S_v);
                const float* k_d = kp + static_cast<size_t>(((ik3 * n_tokens + t) * nek1 + ik1) * S_v);
                const float* v_d = vp + static_cast<size_t>(((iv3 * n_tokens + t) * H + iv1) * S_v);
                const float* g_d = gp + static_cast<size_t>(((iv3 * n_tokens + t) * H + iv1) * g_dim);
                const float beta_val = bp[static_cast<size_t>((iv3 * n_tokens + t) * H + iv1)];

                if (kda) {
                    for (int64_t i = 0; i < S_v; ++i) delta[static_cast<size_t>(i)] = std::exp(g_d[i]);
                    for (int64_t j = 0; j < S_v; ++j) {
                        float* row = s_out + static_cast<size_t>(j * S_v);
                        int64_t i = 0;
#if defined(__aarch64__)
                        for (; i + 4 <= S_v; i += 4) {
                            vst1q_f32(row + i, vmulq_f32(vld1q_f32(row + i), vld1q_f32(delta.data() + i)));
                        }
#endif
                        for (; i < S_v; ++i) row[i] *= delta[static_cast<size_t>(i)];
                    }
                } else {
                    const float eg = std::exp(g_d[0]);
                    const int64_t nn = S_v * S_v;
                    int64_t idx = 0;
#if defined(__aarch64__)
                    const float32x4_t veg = vdupq_n_f32(eg);
                    for (; idx + 4 <= nn; idx += 4) {
                        vst1q_f32(s_out + idx, vmulq_f32(vld1q_f32(s_out + idx), veg));
                    }
#endif
                    for (; idx < nn; ++idx) s_out[idx] *= eg;
                }

                // Fused per-row dot(S[j], k) -> delta[j], rank-1 update S[j] += delta[j]*k,
                // and dot(S[j], q) * scale -> attn_out[j] (keeps each row of S hot in L1).
                float* ao = attn_out_base + static_cast<size_t>(((iv3 * n_tokens + t) * H + iv1) * S_v);
                for (int64_t j = 0; j < S_v; ++j) {
                    float* row = s_out + static_cast<size_t>(j * S_v);
                    float dot_k = 0.0f;
                    int64_t i = 0;
#if defined(__aarch64__)
                    float32x4_t sk0 = vdupq_n_f32(0.0f), sk1 = vdupq_n_f32(0.0f);
                    for (; i + 8 <= S_v; i += 8) {
                        sk0 = vfmaq_f32(sk0, vld1q_f32(row + i), vld1q_f32(k_d + i));
                        sk1 = vfmaq_f32(sk1, vld1q_f32(row + i + 4), vld1q_f32(k_d + i + 4));
                    }
                    dot_k = vaddvq_f32(vaddq_f32(sk0, sk1));
#endif
                    for (; i < S_v; ++i) dot_k += row[i] * k_d[i];
                    const float dj = (v_d[j] - dot_k) * beta_val;
                    float dot_q = 0.0f;
                    i = 0;
#if defined(__aarch64__)
                    const float32x4_t vdj = vdupq_n_f32(dj);
                    float32x4_t sq0 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
                    for (; i + 8 <= S_v; i += 8) {
                        const float32x4_t r0 = vfmaq_f32(vld1q_f32(row + i), vld1q_f32(k_d + i), vdj);
                        const float32x4_t r1 = vfmaq_f32(vld1q_f32(row + i + 4), vld1q_f32(k_d + i + 4), vdj);
                        vst1q_f32(row + i, r0);
                        vst1q_f32(row + i + 4, r1);
                        sq0 = vfmaq_f32(sq0, r0, vld1q_f32(q_d + i));
                        sq1 = vfmaq_f32(sq1, r1, vld1q_f32(q_d + i + 4));
                    }
                    dot_q = vaddvq_f32(vaddq_f32(sq0, sq1));
#endif
                    for (; i < S_v; ++i) {
                        const float rv = row[i] + dj * k_d[i];
                        row[i] = rv;
                        dot_q += rv * q_d[i];
                    }
                    ao[j] = dot_q * scale;
                }

                if (K > 1) {
                    const int64_t target_slot = t - shift;
                    if (target_slot >= 0 && target_slot < K) {
                        std::memcpy(state_out_base + static_cast<size_t>(target_slot) * state_per_snap +
                                        static_cast<size_t>((iv3 * H + iv1) * S_v * S_v),
                                    s_out, static_cast<size_t>(S_v * S_v) * sizeof(float));
                    }
                }
            }
        }
    };
    g_thread_pool().parallel_for(total_hs, 1u, run_hs);
    if (dd) dv.commit_write();
    else store_f32_to_tensor(node, out_own);
    return GGML_STATUS_SUCCESS;
}

} // namespace

bool try_supports_audio_op(const ggml_tensor* op, bool& out_supported) {
    if (!op) return false;
    if (try_supports_batched_3d_leaf_matmul(op, out_supported) ||
        try_supports_reshaped_3d_quant_get_rows(op, out_supported)) {
        return true;
    }
    switch (op->op) {
        case GGML_OP_ADD1:
            out_supported = op->src[0] && op->src[1] && fallback_float(op->type) &&
                            fallback_float(op->src[0]->type) && fallback_float(op->src[1]->type) &&
                            ggml_is_scalar(op->src[1]);
            return true;

        case GGML_OP_MUL_MAT_PACK4:
        case GGML_OP_MUL_MAT: {
            if (!op->src[0] || !op->src[1]) {
                out_supported = false;
                return true;
            }
            if (op->src[2] != nullptr || op->src[3] != nullptr) return false;
            const bool a_ok = fallback_float(op->src[0]->type) || readable_quant(op->src[0]);
            const bool b_ok = fallback_float(op->src[1]->type);
            const bool d_ok = fallback_float(op->type);
            if (a_ok && b_ok && d_ok && op->src[0]->ne[0] == op->src[1]->ne[0]) {
                out_supported = true;
                return true;
            }
            return false;
        }

        case GGML_OP_DIAG_MASK_INF:
        case GGML_OP_DIAG_MASK_ZERO:
            out_supported = op->src[0] && fallback_float(op->type) && fallback_float(op->src[0]->type);
            return true;

        case GGML_OP_IM2COL_FAST_1D:
            out_supported = op->src[0] && op->src[1] &&
                            (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                            op->src[1]->type == GGML_TYPE_F32;
            return true;

        case GGML_OP_COL2IM_1D:
            out_supported = op->src[0] && fallback_float(op->type) && fallback_float(op->src[0]->type) &&
                            op_param_i32(op, 0) > 0 && op_param_i32(op, 1) > 0 &&
                            (op->src[0]->ne[0] % op_param_i32(op, 1)) == 0;
            return true;

        case GGML_OP_SAGE_ATTN2:
            out_supported = op->src[0] && op->src[1] && op->src[2] &&
                            fallback_float(op->type) && fallback_float(op->src[0]->type) &&
                            fallback_float(op->src[1]->type) && fallback_float(op->src[2]->type) &&
                            op->src[0]->ne[0] == op->src[1]->ne[0] &&
                            op->src[1]->ne[1] == op->src[2]->ne[1] &&
                            op->src[1]->ne[2] > 0 && (op->src[0]->ne[2] % op->src[1]->ne[2]) == 0;
            return true;

        case GGML_OP_SAGE_ATTN2_I8:
            out_supported = op->src[0] && op->src[1] && op->src[2] && op->src[3] && op->src[4] &&
                            op->src[0]->type == GGML_TYPE_I8 && op->src[1]->type == GGML_TYPE_I8 &&
                            fallback_float(op->src[2]->type) &&
                            op->src[3]->type == GGML_TYPE_F32 && op->src[4]->type == GGML_TYPE_F32 &&
                            fallback_float(op->type);
            return true;

        case GGML_OP_CONVROT_LINEAR:
            out_supported = op->src[0] && op->src[1] && op->src[2] &&
                            op->src[0]->type == GGML_TYPE_I8 && op->src[1]->type == GGML_TYPE_F32 &&
                            op->src[2]->type == GGML_TYPE_F32 &&
                            (!op->src[3] || op->src[3]->type == GGML_TYPE_F32) &&
                            op->type == GGML_TYPE_F32 && op_param_i32(op, 0) == 256 &&
                            (op->src[0]->ne[0] % 256) == 0;
            return true;

        case GGML_OP_ADD_SCALED:
            out_supported = op->src[0] && op->src[1] && op->src[2] &&
                            op->type == GGML_TYPE_I8_S && op->src[0]->type == GGML_TYPE_I8_S &&
                            op->src[1]->type == GGML_TYPE_I8_S && op->src[2]->type == GGML_TYPE_F32 &&
                            ggml_are_same_shape(op->src[0], op->src[1]) &&
                            ggml_are_same_shape(op->src[0], op);
            return true;

        case GGML_OP_RMS_NORM_SCALED:
            out_supported = op->src[0] && op->src[1] &&
                            op->type == GGML_TYPE_I8_S && op->src[0]->type == GGML_TYPE_I8_S &&
                            op->src[1]->type == GGML_TYPE_F32 && ggml_are_same_shape(op->src[0], op);
            return true;

        case GGML_OP_MUL_MAT_ADD:
        case GGML_OP_MUL_MAT_ADD_RELU:
            out_supported = op->src[0] && op->src[1] && op->src[2] &&
                            op->type == GGML_TYPE_I8_S && op->src[0]->type == GGML_TYPE_I8_S &&
                            op->src[1]->type == GGML_TYPE_I8_S && op->src[2]->type == GGML_TYPE_F32;
            return true;

        case GGML_OP_IM2COL_ASYM:
            out_supported = op->src[0] && op->src[1] && op_param_i32(op, 6) == 0 &&
                            op_param_i32(op, 0) > 0 && op_param_i32(op, 4) > 0 &&
                            ((op->src[1]->type == GGML_TYPE_I8_S && op->type == GGML_TYPE_I8_S) ||
                             (fallback_float(op->src[1]->type) && fallback_float(op->type)));
            return true;

        case GGML_OP_CONV_3D_CONCAT_PAD_SPATIAL_GEMM:
            out_supported = op->src[0] && op->src[1] && op->src[2] &&
                            fallback_float(op->src[0]->type) && fallback_float(op->src[1]->type) &&
                            op->src[2]->type == GGML_TYPE_F32 && fallback_float(op->type) &&
                            op->src[2]->ne[0] == 3 && op->src[2]->ne[1] == 3 && op->src[2]->ne[2] == 3;
            return true;

        case GGML_OP_RMS_NORM_CHANNELS:
        case GGML_OP_RMS_NORM_CHANNELS_SILU:
            out_supported = op->src[0] && op->src[1] &&
                            fallback_float(op->src[0]->type) && op->src[1]->type == GGML_TYPE_F32 &&
                            fallback_float(op->type) && op->src[1]->ne[0] == op->src[0]->ne[3];
            return true;

        case GGML_OP_RMS_NORM_CHANNELS_ADD_BIAS_SILU:
            out_supported = op->src[0] && op->src[1] && op->src[2] &&
                            fallback_float(op->src[0]->type) && op->src[1]->type == GGML_TYPE_F32 &&
                            op->src[2]->type == GGML_TYPE_F32 && fallback_float(op->type) &&
                            op->src[1]->ne[0] == op->src[0]->ne[3] && op->src[2]->ne[0] == op->src[0]->ne[3];
            return true;

        case GGML_OP_ROPE_INTERLEAVED_PAIRS:
            out_supported = op->src[0] && op->src[1] && op->src[2] && op->src[3] &&
                            fallback_float(op->type) && fallback_float(op->src[0]->type) &&
                            fallback_float(op->src[1]->type) &&
                            op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_F32 &&
                            op->ne[0] == 2;
            return true;

        case GGML_OP_MUL_MAT_ACC:
            out_supported = op->src[0] && op->src[1] &&
                            op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                            op->src[1]->type == GGML_TYPE_F32 &&
                            op->src[0]->ne[0] == op->src[1]->ne[0] &&
                            op->ne[0] == op->src[0]->ne[1] && op->ne[1] == op->src[1]->ne[1];
            return true;

        case GGML_OP_SNAKE_1D:
            out_supported = op->src[0] && op->src[1] &&
                            op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                            op->src[1]->type == GGML_TYPE_F32 && op->src[1]->ne[0] == op->src[0]->ne[0];
            return true;

        case GGML_OP_FLASH_ATTN_F16_HEAD40:
            out_supported = op->src[0] && op->src[1] && op->src[2] &&
                            fallback_float(op->type) && fallback_float(op->src[0]->type) &&
                            fallback_float(op->src[1]->type) && fallback_float(op->src[2]->type) &&
                            op->src[0]->ne[0] == 40;
            return true;

        case GGML_OP_SSM_CONV_CAUSAL_SILU:
            out_supported = op->src[0] && op->src[1] && op->src[2] &&
                            op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                            op->src[1]->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_F32;
            return true;

        case GGML_OP_SSM_SCAN_MAMBA1: {
            bool ok = (op->type == GGML_TYPE_F32);
            for (int i = 0; i < 9 && ok; ++i) {
                if (!op->src[i]) ok = false;
                else if (i == 4) ok = (op->src[i]->type == GGML_TYPE_I32);
                else ok = (op->src[i]->type == GGML_TYPE_F32);
            }
            out_supported = ok;
            return true;
        }

        case GGML_OP_GRU_SCAN:
        case GGML_OP_GRU_CELL:
            out_supported = op->src[0] && op->src[1] && op->src[2] && op->src[3] &&
                            op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                            op->src[1]->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_F32 &&
                            op->src[3]->type == GGML_TYPE_F32;
            return true;

        case GGML_OP_AFFINE:
            out_supported = op->src[0] && op->src[1] && op->src[2] &&
                            op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                            op->src[1]->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_F32 &&
                            op_param_i32(op, 0) >= 0 && op_param_i32(op, 0) < 4;
            return true;

        case GGML_OP_CONV_2D_DW_SPARSE:
            out_supported = op->src[0] && op->src[1] && op->src[2] &&
                            op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                            op->src[1]->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_I32;
            return true;

        case GGML_OP_LEAKY_RELU:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ROLL:
        case GGML_OP_DIAG:
            out_supported = op->src[0] && fallback_float(op->type) && fallback_float(op->src[0]->type);
            return true;

        case GGML_OP_CONV_TRANSPOSE_2D:
            out_supported = op->src[0] && op->src[1] && op->type == GGML_TYPE_F32 &&
                            fallback_float(op->src[0]->type) && op->src[1]->type == GGML_TYPE_F32 &&
                            op_param_i32(op, 0) > 0;
            return true;

        case GGML_OP_POOL_2D:
            out_supported = op->src[0] && op->type == GGML_TYPE_F32 && fallback_float(op->src[0]->type) &&
                            op_param_i32(op, 1) > 0 && op_param_i32(op, 2) > 0 &&
                            op_param_i32(op, 3) > 0 && op_param_i32(op, 4) > 0;
            return true;

        case GGML_OP_SET:
            out_supported = op->src[0] && op->src[1] && ggml_blck_size(op->type) == 1 &&
                            op->src[0]->type == op->type && op->src[1]->type == op->type;
            return true;

        case GGML_OP_ADD_ID:
            out_supported = op->src[0] && op->src[1] && op->src[2] &&
                            op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                            op->src[1]->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_I32;
            return true;

        case GGML_OP_OUT_PROD:
            out_supported = op->src[0] && op->src[1] && op->type == GGML_TYPE_F32 &&
                            op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
            return true;

        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CPY:
            if (op->src[0] && (op->src[0]->type == GGML_TYPE_I8_S || op->type == GGML_TYPE_I8_S)) {
                out_supported = (op->src[0]->type == GGML_TYPE_I8_S && op->type == GGML_TYPE_I8_S) ||
                                (op->src[0]->type == GGML_TYPE_I8_S && fallback_float(op->type)) ||
                                (fallback_float(op->src[0]->type) && op->type == GGML_TYPE_I8_S);
                return true;
            }
            return false;

        case GGML_OP_UNARY: {
            if (!op->src[0] || op->src[0]->type != GGML_TYPE_F32) return false;
            const auto uop = ggml_get_unary_op(op);
            if (uop == GGML_UNARY_OP_ROUND_BF16 || uop == GGML_UNARY_OP_RSQRT ||
                uop == GGML_UNARY_OP_GELU_ERF_APPROX || uop == GGML_UNARY_OP_ROUND ||
                uop == GGML_UNARY_OP_FLOOR || uop == GGML_UNARY_OP_CEIL ||
                uop == GGML_UNARY_OP_TRUNC || uop == GGML_UNARY_OP_HARDSWISH ||
                uop == GGML_UNARY_OP_HARDSIGMOID || uop == GGML_UNARY_OP_EXPM1) {
                out_supported = true;
                return true;
            }
            return false;
        }

        case GGML_OP_GLU:
            if (ggml_get_glu_op(op) == GGML_GLU_OP_REGLU && op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                (op->src[1] == nullptr || op->src[1]->type == GGML_TYPE_F32)) {
                out_supported = true;
                return true;
            }
            return false;

        case GGML_OP_FLASH_ATTN_EXT: {
            const auto* q = op->src[0];
            const auto* k = op->src[1];
            const auto* v = op->src[2];
            const auto* mask = op->src[3];
            if (q && k && v && fallback_float(op->type) && fallback_float(q->type) &&
                fallback_float(k->type) && fallback_float(v->type) &&
                (!mask || fallback_float(mask->type)) &&
                op->src[4] == nullptr && op->src[5] == nullptr &&
                op->src[6] == nullptr && op->src[7] == nullptr) {
                out_supported = true;
                return true;
            }
            return false;
        }

        case GGML_OP_SOFT_MAX:
            if (op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                (op->src[1] == nullptr || fallback_float(op->src[1]->type)) &&
                op->src[2] == nullptr) {
                out_supported = true;
                return true;
            }
            return false;

        case GGML_OP_GATED_DELTA_NET:
            if (is_audio_gdn_3d_state(op)) {
                out_supported = true;
                return true;
            }
            return false;

        case GGML_OP_MUL_MAT_ID:
            if (op->src[0] && op->src[1] && op->src[2] && op->src[4] == nullptr &&
                op->src[1]->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_I32 &&
                op->type == GGML_TYPE_F32 && op->src[0]->view_src == nullptr &&
                ggml_is_contiguous(op->src[0]) && op->src[0]->ne[2] >= 2 &&
                (fallback_float(op->src[0]->type) || readable_quant(op->src[0]))) {
                out_supported = true;
                return true;
            }
            return false;

        default:
            return false;
    }
}

bool try_execute_audio_single_op_fallback(const ggml_tensor* node, ggml_status& out_status) {
    if (!node) return false;
    switch (node->op) {
        case GGML_OP_ADD1:
            out_status = exec_add1(node);
            return true;
        case GGML_OP_MUL_MAT_PACK4:
            out_status = matmul_fallback(node);
            return true;
        case GGML_OP_DIAG_MASK_INF:
            out_status = exec_diag_mask(node, true);
            return true;
        case GGML_OP_DIAG_MASK_ZERO:
            out_status = exec_diag_mask(node, false);
            return true;
        case GGML_OP_IM2COL_FAST_1D:
            out_status = im2col_fallback(node);
            return true;
        case GGML_OP_COL2IM_1D:
            out_status = exec_col2im_1d(node);
            return true;
        case GGML_OP_SAGE_ATTN2:
            out_status = exec_sage_attn2(node);
            return true;
        case GGML_OP_SAGE_ATTN2_I8:
            out_status = exec_sage_attn2_i8(node);
            return true;
        case GGML_OP_CONVROT_LINEAR:
            out_status = exec_convrot_linear(node);
            return true;
        case GGML_OP_ADD_SCALED:
            out_status = exec_add_scaled(node);
            return true;
        case GGML_OP_RMS_NORM_SCALED:
            out_status = exec_rms_norm_scaled(node);
            return true;
        case GGML_OP_MUL_MAT_ADD:
            out_status = exec_mul_mat_add(node, /*relu=*/false);
            return true;
        case GGML_OP_MUL_MAT_ADD_RELU:
            out_status = exec_mul_mat_add(node, /*relu=*/true);
            return true;
        case GGML_OP_IM2COL_ASYM:
            out_status = exec_im2col_asym(node);
            return true;
        case GGML_OP_CONV_3D_CONCAT_PAD_SPATIAL_GEMM:
            out_status = exec_conv3d_concat_pad_spatial_gemm(node);
            return true;
        case GGML_OP_RMS_NORM_CHANNELS:
            out_status = exec_rms_norm_channels(node, /*apply_silu=*/false, /*add_bias=*/false);
            return true;
        case GGML_OP_RMS_NORM_CHANNELS_SILU:
            out_status = exec_rms_norm_channels(node, /*apply_silu=*/true, /*add_bias=*/false);
            return true;
        case GGML_OP_RMS_NORM_CHANNELS_ADD_BIAS_SILU:
            out_status = exec_rms_norm_channels(node, /*apply_silu=*/true, /*add_bias=*/true);
            return true;
        case GGML_OP_ROPE_INTERLEAVED_PAIRS:
            out_status = exec_rope_interleaved_pairs(node);
            return true;
        case GGML_OP_MUL_MAT_ACC:
            out_status = exec_mul_mat_acc(node);
            return true;
        case GGML_OP_SNAKE_1D:
            out_status = exec_snake_1d(node);
            return true;
        case GGML_OP_FLASH_ATTN_F16_HEAD40:
            out_status = exec_flash_attn_f16_head40(node);
            return true;
        case GGML_OP_SSM_CONV_CAUSAL_SILU:
            out_status = exec_ssm_conv_causal_silu(node);
            return true;
        case GGML_OP_SSM_SCAN_MAMBA1:
            out_status = exec_ssm_scan_mamba1(node);
            return true;
        case GGML_OP_GRU_SCAN:
            out_status = exec_gru_scan(node);
            return true;
        case GGML_OP_GRU_CELL:
            out_status = exec_gru_cell(node);
            return true;
        case GGML_OP_AFFINE:
            out_status = exec_affine(node);
            return true;
        case GGML_OP_CONV_2D_DW_SPARSE:
            out_status = exec_conv_2d_dw_sparse(node);
            return true;
        case GGML_OP_LEAKY_RELU:
            out_status = exec_leaky_relu(node);
            return true;
        case GGML_OP_PAD_REFLECT_1D:
            out_status = exec_pad_reflect_1d(node);
            return true;
        case GGML_OP_ROLL:
            out_status = exec_roll(node);
            return true;
        case GGML_OP_CONV_TRANSPOSE_2D:
            out_status = exec_conv_transpose_2d(node);
            return true;
        case GGML_OP_POOL_2D:
            out_status = exec_pool_2d(node);
            return true;
        case GGML_OP_SET:
            out_status = exec_set_op(node);
            return true;
        case GGML_OP_ADD_ID:
            out_status = exec_add_id(node);
            return true;
        case GGML_OP_OUT_PROD:
            out_status = exec_out_prod(node);
            return true;
        case GGML_OP_DIAG:
            out_status = exec_diag(node);
            return true;

        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CPY:
            if (node->src[0] && (node->src[0]->type == GGML_TYPE_I8_S || node->type == GGML_TYPE_I8_S)) {
                out_status = exec_i8_s_copy_or_cast(node);
                return true;
            }
            return false;

        case GGML_OP_UNARY: {
            const auto uop = ggml_get_unary_op(node);
            if (uop == GGML_UNARY_OP_ROUND_BF16 || uop == GGML_UNARY_OP_RSQRT ||
                uop == GGML_UNARY_OP_GELU_ERF_APPROX || uop == GGML_UNARY_OP_ROUND ||
                uop == GGML_UNARY_OP_FLOOR || uop == GGML_UNARY_OP_CEIL ||
                uop == GGML_UNARY_OP_TRUNC || uop == GGML_UNARY_OP_HARDSWISH ||
                uop == GGML_UNARY_OP_HARDSIGMOID || uop == GGML_UNARY_OP_EXPM1) {
                out_status = exec_audio_unary(node);
                return true;
            }
            return false;
        }

        case GGML_OP_GLU:
            if (ggml_get_glu_op(node) == GGML_GLU_OP_REGLU) {
                out_status = exec_reglu(node);
                return true;
            }
            return false;

        case GGML_OP_FLASH_ATTN_EXT: {
            // Handle F32 K/V or F32 mask (used by audio.cpp default KV cache).
            const bool needs_ext =
                (node->src[1] && node->src[1]->type == GGML_TYPE_F32) ||
                (node->src[2] && node->src[2]->type == GGML_TYPE_F32) ||
                (node->src[3] && node->src[3]->type == GGML_TYPE_F32) ||
                (node->src[0] && node->src[0]->type != GGML_TYPE_F32) ||
                node->type != GGML_TYPE_F32;
            if (needs_ext) {
                const float scale = op_param_f32(node, 0);
                auto q = fetch_tensor_as_f32_flat(node->src[0]);
                auto k = fetch_tensor_as_f32_flat(node->src[1]);
                auto v = fetch_tensor_as_f32_flat(node->src[2]);
                out_status = exec_sdpa_f32(node, q, k, v, node->src[3], scale, /*causal=*/false);
                return true;
            }
            return false;
        }

        case GGML_OP_SOFT_MAX: {
            const bool needs_ext =
                (node->src[1] && node->src[1]->type != GGML_TYPE_F32) ||
                op_param_f32(node, 1) != 0.0f;
            if (needs_ext) {
                out_status = exec_softmax_extended(node);
                return true;
            }
            return false;
        }

        case GGML_OP_GATED_DELTA_NET:
            if (is_audio_gdn_3d_state(node)) {
                out_status = exec_audio_gated_delta_net(node);
                return true;
            }
            return false;

        case GGML_OP_GET_ROWS:
            if (is_reshaped_3d_quant_get_rows(node)) {
                out_status = exec_reshaped_3d_quant_get_rows(node);
                return true;
            }
            return false;

        default:
            return false;
    }
}

#else

bool try_supports_audio_op(const ggml_tensor* op, bool& out_supported) {
    return try_supports_batched_3d_leaf_matmul(op, out_supported) ||
           try_supports_reshaped_3d_quant_get_rows(op, out_supported);
}

bool try_execute_audio_single_op_fallback(const ggml_tensor* node, ggml_status& out_status) {
    if (is_reshaped_3d_quant_get_rows(node)) {
        out_status = exec_reshaped_3d_quant_get_rows(node);
        return true;
    }
    return false;
}

#endif

} // namespace cv84x6::backend
