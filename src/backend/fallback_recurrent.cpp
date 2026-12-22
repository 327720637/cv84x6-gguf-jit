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

namespace cv84x6::backend {

ggml_status ssm_conv_fallback(const ggml_tensor* node) {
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

ggml_status gdn_fallback(const ggml_tensor* node) {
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

} // namespace cv84x6::backend
