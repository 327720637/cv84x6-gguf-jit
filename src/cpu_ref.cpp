#include "cv84x6/cpu_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

namespace cv84x6 {

namespace {

void rmsnorm_f32(const float* x, const float* w, float* y, uint32_t M, uint32_t D, float eps) {
    for (uint32_t m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float* yr = y + static_cast<size_t>(m) * D;
        double ss = 0.0;
        for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(xr[d]) * xr[d];
        float inv = static_cast<float>(1.0 / std::sqrt(ss / D + static_cast<double>(eps)));
        for (uint32_t d = 0; d < D; ++d) yr[d] = xr[d] * inv * w[d];
    }
}

void matmul_nt_f32(const float* X, const float* W, float* Y,
                   uint32_t M, uint32_t K, uint32_t N, int num_threads) {
    if (num_threads <= 0) {
        num_threads = static_cast<int>(std::thread::hardware_concurrency());
        if (num_threads <= 0) num_threads = 4;
    }
    if (N < 256 || num_threads == 1) {
        for (uint32_t m = 0; m < M; ++m) {
            const float* xm = X + static_cast<size_t>(m) * K;
            float* ym = Y + static_cast<size_t>(m) * N;
            for (uint32_t n = 0; n < N; ++n) {
                const float* wn = W + static_cast<size_t>(n) * K;
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; ++k) acc += xm[k] * wn[k];
                ym[n] = acc;
            }
        }
        return;
    }

    int nt = std::min<int>(num_threads, static_cast<int>(N / 64));
    if (nt < 1) nt = 1;
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nt));
    uint32_t chunk = div_up(N, static_cast<uint32_t>(nt));
    for (int t = 0; t < nt; ++t) {
        uint32_t n0 = static_cast<uint32_t>(t) * chunk;
        uint32_t n1 = std::min(N, n0 + chunk);
        if (n0 >= n1) continue;
        threads.emplace_back([=]() {
            for (uint32_t m = 0; m < M; ++m) {
                const float* xm = X + static_cast<size_t>(m) * K;
                float* ym = Y + static_cast<size_t>(m) * N;
                for (uint32_t n = n0; n < n1; ++n) {
                    const float* wn = W + static_cast<size_t>(n) * K;
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) acc += xm[k] * wn[k];
                    ym[n] = acc;
                }
            }
        });
    }
    for (auto& th : threads) th.join();
}

void apply_neox_rope_f32(float* vec, uint32_t rotary_dim, uint32_t pos, float rope_theta) {
    uint32_t half = rotary_dim / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        double freq = 1.0 / std::pow(static_cast<double>(rope_theta),
                                     static_cast<double>(2u * i) / static_cast<double>(rotary_dim));
        double ang = static_cast<double>(pos) * freq;
        float c = static_cast<float>(std::cos(ang));
        float s = static_cast<float>(std::sin(ang));
        float x0 = vec[i];
        float x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

std::vector<float> get_tensor_f32(const GgufFile& gguf, const std::string& name) {
    const auto* t = gguf.find_tensor(name);
    if (!t) throw std::runtime_error("Missing tensor in GGUF: " + name);
    return dequantize_tensor_to_f32(*t);
}

std::vector<float> get_ffn_norm_f32(const GgufFile& gguf, const std::string& pfx) {
    if (const auto* t = gguf.find_tensor(pfx + "ffn_norm.weight")) {
        return dequantize_tensor_to_f32(*t);
    }
    return get_tensor_f32(gguf, pfx + "post_attention_norm.weight");
}

std::vector<float> run_gdn_layer_impl(const GgufFile& gguf, uint32_t layer_idx,
                                      const std::vector<float>& hidden_in,
                                      uint32_t M, CpuRefKvCache& kv_cache, int num_threads) {
    const auto& cfg = gguf.model_config();
    const uint32_t H = cfg.hidden_size;
    const uint32_t F = cfg.ffn_size;
    const uint32_t n_k = cfg.ssm_group_count;
    const uint32_t n_v = cfg.ssm_time_step_rank;
    const uint32_t D = cfg.ssm_state_size;
    const uint32_t conv_k = cfg.ssm_conv_kernel;
    const uint32_t key_dim = n_k * D;
    const uint32_t val_dim = n_v * D;
    const uint32_t conv_dim = 2u * key_dim + val_dim;
    const std::string pfx = "blk." + std::to_string(layer_idx) + ".";

    if (kv_cache.gdn_conv.size() <= layer_idx) {
        kv_cache.gdn_conv.resize(std::max<size_t>(cfg.n_layers, layer_idx + 1));
        kv_cache.gdn_rec.resize(std::max<size_t>(cfg.n_layers, layer_idx + 1));
    }
    if (kv_cache.gdn_conv[layer_idx].empty()) {
        kv_cache.gdn_conv[layer_idx].assign(static_cast<size_t>(conv_k) * conv_dim, 0.0f);
    }
    if (kv_cache.gdn_rec[layer_idx].empty()) {
        kv_cache.gdn_rec[layer_idx].assign(static_cast<size_t>(n_v) * D * D, 0.0f);
    }
    auto& conv_state = kv_cache.gdn_conv[layer_idx];
    auto& rec_state = kv_cache.gdn_rec[layer_idx];

    // 1. Input RMSNorm
    auto attn_norm_w = get_tensor_f32(gguf, pfx + "attn_norm.weight");
    std::vector<float> norm(static_cast<size_t>(M) * H);
    rmsnorm_f32(hidden_in.data(), attn_norm_w.data(), norm.data(), M, H, cfg.rms_eps);

    // 2. GDN input projections: qkv, z, alpha, beta
    auto w_qkv = get_tensor_f32(gguf, pfx + "attn_qkv.weight");
    auto w_z = get_tensor_f32(gguf, pfx + "attn_gate.weight");
    auto w_a = get_tensor_f32(gguf, pfx + "ssm_alpha.weight");
    auto w_b = get_tensor_f32(gguf, pfx + "ssm_beta.weight");

    std::vector<float> qkv(static_cast<size_t>(M) * conv_dim);
    std::vector<float> z(static_cast<size_t>(M) * val_dim);
    std::vector<float> alpha(static_cast<size_t>(M) * n_v);
    std::vector<float> beta_in(static_cast<size_t>(M) * n_v);
    matmul_nt_f32(norm.data(), w_qkv.data(), qkv.data(), M, H, conv_dim, num_threads);
    matmul_nt_f32(norm.data(), w_z.data(), z.data(), M, H, val_dim, num_threads);
    matmul_nt_f32(norm.data(), w_a.data(), alpha.data(), M, H, n_v, num_threads);
    matmul_nt_f32(norm.data(), w_b.data(), beta_in.data(), M, H, n_v, num_threads);

    // 3. Causal depthwise Conv1d (k=4) + SiLU + update conv_state
    // GGUF ssm_conv1d.weight has dims [4, 8192] -> row-major shape [8192, 4]
    auto conv_w_raw = get_tensor_f32(gguf, pfx + "ssm_conv1d.weight");
    std::vector<float> qkv_act(static_cast<size_t>(M) * conv_dim, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        // Shift conv_state[0..2] <- conv_state[1..3], conv_state[3] <- qkv[m]
        for (uint32_t r = 0; r + 1 < conv_k; ++r) {
            std::memcpy(conv_state.data() + static_cast<size_t>(r) * conv_dim,
                        conv_state.data() + static_cast<size_t>(r + 1) * conv_dim,
                        conv_dim * sizeof(float));
        }
        std::memcpy(conv_state.data() + static_cast<size_t>(conv_k - 1) * conv_dim,
                    qkv.data() + static_cast<size_t>(m) * conv_dim,
                    conv_dim * sizeof(float));
        float* dst = qkv_act.data() + static_cast<size_t>(m) * conv_dim;
        for (uint32_t ch = 0; ch < conv_dim; ++ch) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < conv_k; ++k) {
                acc += conv_state[static_cast<size_t>(k) * conv_dim + ch] *
                       conv_w_raw[static_cast<size_t>(ch) * conv_k + k];
            }
            dst[ch] = acc / (1.0f + std::exp(-acc)); // SiLU
        }
    }

    // 4. L2-Norm Q (with 1/sqrt(D)) & K, compute exp(g) and beta, run Gated Delta Rule
    auto ssm_a = get_tensor_f32(gguf, pfx + "ssm_a"); // GGUF stores -exp(A_log) directly
    auto dt_bias = get_tensor_f32(gguf, pfx + "ssm_dt.bias");
    auto ssm_norm_w = get_tensor_f32(gguf, pfx + "ssm_norm.weight");
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::vector<float> gdn_out(static_cast<size_t>(M) * val_dim, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        float* q_ptr = qkv_act.data() + static_cast<size_t>(m) * conv_dim;
        float* k_ptr = q_ptr + key_dim;
        float* v_ptr = k_ptr + key_dim;

        // L2-Norm Q (scaled by 1/sqrt(D)) & K
        for (uint32_t kh = 0; kh < n_k; ++kh) {
            float* qh = q_ptr + kh * D;
            float* khp = k_ptr + kh * D;
            double sq = 0.0, sk = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                sq += static_cast<double>(qh[d]) * qh[d];
                sk += static_cast<double>(khp[d]) * khp[d];
            }
            float iq = static_cast<float>(1.0 / std::sqrt(sq + 1e-6)) * q_scale;
            float ik = static_cast<float>(1.0 / std::sqrt(sk + 1e-6));
            for (uint32_t d = 0; d < D; ++d) {
                qh[d] *= iq;
                khp[d] *= ik;
            }
        }

        // Gated Delta Rule per value head (32 heads; GGUF permutes V-heads [16,2]->[2,16], so kh = vh % n_k)
        for (uint32_t vh = 0; vh < n_v; ++vh) {
            uint32_t kh = vh % n_k;
            const float* qh = q_ptr + kh * D;
            const float* khp = k_ptr + kh * D;
            const float* vhp = v_ptr + vh * D;
            float* S_T = rec_state.data() + static_cast<size_t>(vh) * D * D; // [v, k]

            float a_val = alpha[static_cast<size_t>(m) * n_v + vh] + dt_bias[vh];
            float sp = (a_val > 20.0f) ? a_val : std::log1p(std::exp(a_val));
            float exp_g = std::exp(ssm_a[vh] * sp);
            float b_val = beta_in[static_cast<size_t>(m) * n_v + vh];
            float beta = 1.0f / (1.0f + std::exp(-b_val));

            float* oh = gdn_out.data() + static_cast<size_t>(m) * val_dim + vh * D;
            for (uint32_t v_i = 0; v_i < D; ++v_i) {
                float* s_row = S_T + static_cast<size_t>(v_i) * D;
                double kv_mem = 0.0;
                for (uint32_t k_i = 0; k_i < D; ++k_i) {
                    s_row[k_i] *= exp_g;
                    kv_mem += static_cast<double>(s_row[k_i]) * khp[k_i];
                }
                float delta = (vhp[v_i] - static_cast<float>(kv_mem)) * beta;
                double out_acc = 0.0;
                for (uint32_t k_i = 0; k_i < D; ++k_i) {
                    s_row[k_i] += delta * khp[k_i];
                    out_acc += static_cast<double>(s_row[k_i]) * qh[k_i];
                }
                oh[v_i] = static_cast<float>(out_acc);
            }

            // RMSNormGated(oh, z_h) = rmsnorm(oh, ssm_norm_w) * silu(z_h)
            rmsnorm_f32(oh, ssm_norm_w.data(), oh, 1, D, cfg.rms_eps);
            const float* zh = z.data() + static_cast<size_t>(m) * val_dim + vh * D;
            for (uint32_t d = 0; d < D; ++d) {
                float zv = zh[d];
                oh[d] *= (zv / (1.0f + std::exp(-zv)));
            }
        }
    }

    // 5. Out-proj + Residual Add
    auto w_out = get_tensor_f32(gguf, pfx + "ssm_out.weight");
    std::vector<float> o_proj(static_cast<size_t>(M) * H);
    matmul_nt_f32(gdn_out.data(), w_out.data(), o_proj.data(), M, val_dim, H, num_threads);

    std::vector<float> hidden(hidden_in);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += o_proj[i];

    // 6. Post-Attention RMSNorm + SwiGLU MLP + Residual Add
    auto ffn_norm_w = get_ffn_norm_f32(gguf, pfx);
    rmsnorm_f32(hidden.data(), ffn_norm_w.data(), norm.data(), M, H, cfg.rms_eps);

    auto wg = get_tensor_f32(gguf, pfx + "ffn_gate.weight");
    auto wu = get_tensor_f32(gguf, pfx + "ffn_up.weight");
    auto wd = get_tensor_f32(gguf, pfx + "ffn_down.weight");
    std::vector<float> gate(static_cast<size_t>(M) * F);
    std::vector<float> up(static_cast<size_t>(M) * F);
    matmul_nt_f32(norm.data(), wg.data(), gate.data(), M, H, F, num_threads);
    matmul_nt_f32(norm.data(), wu.data(), up.data(), M, H, F, num_threads);
    for (size_t i = 0; i < gate.size(); ++i) {
        float g = gate[i];
        gate[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
    std::vector<float> down(static_cast<size_t>(M) * H);
    matmul_nt_f32(gate.data(), wd.data(), down.data(), M, F, H, num_threads);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += down[i];

    return hidden;
}

std::vector<float> run_layer_impl(const GgufFile& gguf, uint32_t layer_idx,
                                  const std::vector<float>& hidden_in,
                                  uint32_t M, uint32_t start_pos,
                                  CpuRefKvCache& kv_cache, int num_threads) {
    const auto& cfg = gguf.model_config();
    if (cfg.is_gdn_layer(layer_idx)) {
        return run_gdn_layer_impl(gguf, layer_idx, hidden_in, M, kv_cache, num_threads);
    }

    const uint32_t H = cfg.hidden_size;
    const uint32_t F = cfg.ffn_size;
    const uint32_t n_q = cfg.n_heads;
    const uint32_t n_kv = cfg.n_kv_heads;
    const uint32_t D = cfg.head_dim;
    const uint32_t R = cfg.effective_rotary_dim();
    const uint32_t gqa = n_q / n_kv;
    const uint32_t q_dim = n_q * D;
    const uint32_t kv_dim = n_kv * D;
    const std::string pfx = "blk." + std::to_string(layer_idx) + ".";

    // 1. Attention RMSNorm
    auto attn_norm_w = get_tensor_f32(gguf, pfx + "attn_norm.weight");
    std::vector<float> norm(static_cast<size_t>(M) * H);
    rmsnorm_f32(hidden_in.data(), attn_norm_w.data(), norm.data(), M, H, cfg.rms_eps);

    // 2. Q (possibly 2x interleaved [Q, Gate]), K, V projections
    const auto* wq_t = gguf.find_tensor(pfx + "attn_q.weight");
    if (!wq_t) throw std::runtime_error("Missing tensor in GGUF: " + pfx + "attn_q.weight");
    const bool has_attn_gate = (wq_t->shape[0] == static_cast<uint64_t>(q_dim) * 2ULL);
    const uint32_t q_proj_dim = has_attn_gate ? (q_dim * 2u) : q_dim;

    auto wq = dequantize_tensor_to_f32(*wq_t);
    auto wk = get_tensor_f32(gguf, pfx + "attn_k.weight");
    auto wv = get_tensor_f32(gguf, pfx + "attn_v.weight");
    std::vector<float> Q_raw(static_cast<size_t>(M) * q_proj_dim);
    std::vector<float> K(static_cast<size_t>(M) * kv_dim);
    std::vector<float> V(static_cast<size_t>(M) * kv_dim);
    matmul_nt_f32(norm.data(), wq.data(), Q_raw.data(), M, H, q_proj_dim, num_threads);
    matmul_nt_f32(norm.data(), wk.data(), K.data(), M, H, kv_dim, num_threads);
    matmul_nt_f32(norm.data(), wv.data(), V.data(), M, H, kv_dim, num_threads);

    std::vector<float> Q(static_cast<size_t>(M) * q_dim);
    std::vector<float> attn_gate;
    if (has_attn_gate) {
        attn_gate.resize(static_cast<size_t>(M) * q_dim);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < n_q; ++h) {
                const float* src = Q_raw.data() + static_cast<size_t>(m) * q_proj_dim + h * (2u * D);
                std::memcpy(Q.data() + static_cast<size_t>(m) * q_dim + h * D, src, D * sizeof(float));
                std::memcpy(attn_gate.data() + static_cast<size_t>(m) * q_dim + h * D, src + D, D * sizeof(float));
            }
        }
    } else {
        Q = std::move(Q_raw);
    }

    // 3. QK-Norm + (Partial) NEOX RoPE + KV Cache write
    const auto* qn_t = gguf.find_tensor(pfx + "attn_q_norm.weight");
    const auto* kn_t = gguf.find_tensor(pfx + "attn_k_norm.weight");
    std::vector<float> qn_w, kn_w;
    if (qn_t && kn_t) {
        qn_w = dequantize_tensor_to_f32(*qn_t);
        kn_w = dequantize_tensor_to_f32(*kn_t);
    }

    for (uint32_t m = 0; m < M; ++m) {
        uint32_t pos = start_pos + m;
        for (uint32_t h = 0; h < n_q; ++h) {
            float* qh = Q.data() + static_cast<size_t>(m) * q_dim + h * D;
            if (!qn_w.empty()) rmsnorm_f32(qh, qn_w.data(), qh, 1, D, cfg.rms_eps);
            apply_neox_rope_f32(qh, R, pos, cfg.rope_theta);
        }
        for (uint32_t h = 0; h < n_kv; ++h) {
            float* kh = K.data() + static_cast<size_t>(m) * kv_dim + h * D;
            float* vh = V.data() + static_cast<size_t>(m) * kv_dim + h * D;
            if (!kn_w.empty()) rmsnorm_f32(kh, kn_w.data(), kh, 1, D, cfg.rms_eps);
            apply_neox_rope_f32(kh, R, pos, cfg.rope_theta);

            size_t dst_off = (static_cast<size_t>(h) * kv_cache.max_seq + pos) * D;
            std::memcpy(kv_cache.k[layer_idx].data() + dst_off, kh, D * sizeof(float));
            std::memcpy(kv_cache.v[layer_idx].data() + dst_off, vh, D * sizeof(float));
        }
    }

    // 4. Causal GQA Attention
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> attn_out(static_cast<size_t>(M) * q_dim, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t cur_len = start_pos + m + 1;
        std::vector<float> scores(cur_len);
        for (uint32_t h = 0; h < n_q; ++h) {
            uint32_t h_kv = h / gqa;
            const float* qh = Q.data() + static_cast<size_t>(m) * q_dim + h * D;
            const float* k_base = kv_cache.k[layer_idx].data() +
                                  static_cast<size_t>(h_kv) * kv_cache.max_seq * D;
            const float* v_base = kv_cache.v[layer_idx].data() +
                                  static_cast<size_t>(h_kv) * kv_cache.max_seq * D;

            float max_s = -1e30f;
            for (uint32_t t = 0; t < cur_len; ++t) {
                const float* kt = k_base + static_cast<size_t>(t) * D;
                float dot = 0.0f;
                for (uint32_t d = 0; d < D; ++d) dot += qh[d] * kt[d];
                scores[t] = dot * scale;
                if (scores[t] > max_s) max_s = scores[t];
            }
            float sum_e = 0.0f;
            for (uint32_t t = 0; t < cur_len; ++t) {
                scores[t] = std::exp(scores[t] - max_s);
                sum_e += scores[t];
            }
            float inv_s = 1.0f / sum_e;
            float* oh = attn_out.data() + static_cast<size_t>(m) * q_dim + h * D;
            for (uint32_t t = 0; t < cur_len; ++t) {
                float p = scores[t] * inv_s;
                const float* vt = v_base + static_cast<size_t>(t) * D;
                for (uint32_t d = 0; d < D; ++d) oh[d] += p * vt[d];
            }
        }
    }

    // 4b. Optional Qwen3.5 Attention Output Gate: attn_out *= sigmoid(gate)
    if (has_attn_gate) {
        for (size_t i = 0; i < attn_out.size(); ++i) {
            attn_out[i] *= (1.0f / (1.0f + std::exp(-attn_gate[i])));
        }
    }

    // 5. O-proj + Residual Add
    auto wo = get_tensor_f32(gguf, pfx + "attn_output.weight");
    std::vector<float> o_proj(static_cast<size_t>(M) * H);
    matmul_nt_f32(attn_out.data(), wo.data(), o_proj.data(), M, q_dim, H, num_threads);

    std::vector<float> hidden(hidden_in);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += o_proj[i];

    // 6. Post-Attention RMSNorm
    auto ffn_norm_w = get_ffn_norm_f32(gguf, pfx);
    rmsnorm_f32(hidden.data(), ffn_norm_w.data(), norm.data(), M, H, cfg.rms_eps);

    // 7. Gate / Up + SwiGLU + Down + Residual Add
    auto wg = get_tensor_f32(gguf, pfx + "ffn_gate.weight");
    auto wu = get_tensor_f32(gguf, pfx + "ffn_up.weight");
    auto wd = get_tensor_f32(gguf, pfx + "ffn_down.weight");
    std::vector<float> gate(static_cast<size_t>(M) * F);
    std::vector<float> up(static_cast<size_t>(M) * F);
    matmul_nt_f32(norm.data(), wg.data(), gate.data(), M, H, F, num_threads);
    matmul_nt_f32(norm.data(), wu.data(), up.data(), M, H, F, num_threads);
    for (size_t i = 0; i < gate.size(); ++i) {
        float g = gate[i];
        float silu = g / (1.0f + std::exp(-g));
        gate[i] = silu * up[i];
    }
    std::vector<float> down(static_cast<size_t>(M) * H);
    matmul_nt_f32(gate.data(), wd.data(), down.data(), M, F, H, num_threads);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += down[i];

    return hidden;
}

} // namespace

void CpuRefKvCache::init(uint32_t nl, uint32_t nkv, uint32_t ms, uint32_t hd) {
    n_layers = nl;
    n_kv_heads = nkv;
    max_seq = ms;
    head_dim = hd;
    k.assign(nl, std::vector<float>(static_cast<size_t>(nkv) * ms * hd, 0.0f));
    v.assign(nl, std::vector<float>(static_cast<size_t>(nkv) * ms * hd, 0.0f));
}

void CpuRefKvCache::clear() {
    for (auto& buf : k) std::fill(buf.begin(), buf.end(), 0.0f);
    for (auto& buf : v) std::fill(buf.begin(), buf.end(), 0.0f);
    for (auto& buf : gdn_conv) std::fill(buf.begin(), buf.end(), 0.0f);
    for (auto& buf : gdn_rec) std::fill(buf.begin(), buf.end(), 0.0f);
}

std::vector<float> cpu_ref_layer_forward(const GgufFile& gguf, uint32_t layer_idx,
                                         const std::vector<float>& hidden_in,
                                         uint32_t M, uint32_t start_pos,
                                         CpuRefKvCache& kv_cache) {
    return run_layer_impl(gguf, layer_idx, hidden_in, M, start_pos, kv_cache, 0);
}

std::vector<float> cpu_ref_embed_token(const GgufFile& gguf, uint32_t token_id) {
    const auto* emb = gguf.find_tensor("token_embd.weight");
    if (!emb || emb->shape.size() != 2) {
        throw std::runtime_error("Missing or invalid token_embd.weight");
    }
    uint64_t vocab = emb->shape[0];
    uint64_t H = emb->shape[1];
    if (token_id >= vocab) {
        throw std::out_of_range("token_id out of vocab range");
    }
    size_t bs = 0, ts = 0;
    ggml_type_block_info(emb->type, bs, ts);
    size_t row_bytes = (static_cast<size_t>(H) / bs) * ts;
    return dequantize_raw_to_f32(emb->data + static_cast<size_t>(token_id) * row_bytes,
                                 static_cast<size_t>(H), emb->type);
}

std::vector<float> cpu_ref_model_forward(const GgufFile& gguf,
                                         const std::vector<uint32_t>& token_ids,
                                         uint32_t start_pos,
                                         CpuRefKvCache& kv_cache,
                                         int num_threads) {
    const auto& cfg = gguf.model_config();
    const uint32_t M = static_cast<uint32_t>(token_ids.size());
    const uint32_t H = cfg.hidden_size;

    std::vector<float> hidden(static_cast<size_t>(M) * H);
    for (uint32_t m = 0; m < M; ++m) {
        auto row = cpu_ref_embed_token(gguf, token_ids[m]);
        std::memcpy(hidden.data() + static_cast<size_t>(m) * H, row.data(), H * sizeof(float));
    }

    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        hidden = run_layer_impl(gguf, l, hidden, M, start_pos, kv_cache, num_threads);
    }

    // Final output_norm + lm_head on the last token
    auto out_norm_w = get_tensor_f32(gguf, "output_norm.weight");
    std::vector<float> last_norm(H);
    rmsnorm_f32(hidden.data() + static_cast<size_t>(M - 1) * H,
                out_norm_w.data(), last_norm.data(), 1, H, cfg.rms_eps);

    const auto* lm_t = gguf.find_tensor("output.weight");
    if (!lm_t) lm_t = gguf.find_tensor("token_embd.weight");
    if (!lm_t) throw std::runtime_error("Missing output.weight and token_embd.weight");

    uint32_t vocab = static_cast<uint32_t>(lm_t->shape[0]);
    // Stream-dequantize rows in chunks to avoid huge RAM peak while remaining fast!
    if (num_threads <= 0) {
        num_threads = static_cast<int>(std::thread::hardware_concurrency());
        if (num_threads <= 0) num_threads = 4;
    }
    size_t bs = 0, ts = 0;
    ggml_type_block_info(lm_t->type, bs, ts);
    const size_t row_bytes = (static_cast<size_t>(H) / bs) * ts;

    std::vector<float> logits(vocab, 0.0f);
    std::vector<std::thread> threads;
    uint32_t chunk = div_up(vocab, static_cast<uint32_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        uint32_t r0 = static_cast<uint32_t>(t) * chunk;
        uint32_t r1 = std::min(vocab, r0 + chunk);
        if (r0 >= r1) continue;
        threads.emplace_back([&, r0, r1]() {
            for (uint32_t r = r0; r < r1; ++r) {
                auto row = dequantize_raw_to_f32(lm_t->data + static_cast<size_t>(r) * row_bytes,
                                                 H, lm_t->type);
                float acc = 0.0f;
                for (uint32_t d = 0; d < H; ++d) acc += last_norm[d] * row[d];
                logits[r] = acc;
            }
        });
    }
    for (auto& th : threads) th.join();
    return logits;
}

AccuracyStats compute_accuracy(const std::vector<float>& ref, const std::vector<float>& got) {
    if (ref.size() != got.size() || ref.empty()) {
        throw std::invalid_argument("compute_accuracy: size mismatch or empty");
    }
    AccuracyStats s;
    double dot = 0.0, n_ref = 0.0, n_got = 0.0, sum_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float g = got[i];
        if (std::isnan(g)) { s.nan_count++; continue; }
        if (std::isinf(g)) { s.inf_count++; continue; }
        float r = ref[i];
        dot += static_cast<double>(r) * g;
        n_ref += static_cast<double>(r) * r;
        n_got += static_cast<double>(g) * g;
        float e = std::fabs(r - g);
        if (e > s.max_abs_err) s.max_abs_err = e;
        sum_err += e;
    }
    s.mean_abs_err = static_cast<float>(sum_err / static_cast<double>(ref.size()));
    s.cosine = (n_ref > 0.0 && n_got > 0.0) ? (dot / std::sqrt(n_ref * n_got)) : 0.0;
    return s;
}

} // namespace cv84x6
