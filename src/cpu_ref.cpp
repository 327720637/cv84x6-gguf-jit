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

void apply_neox_rope_f32(float* vec, uint32_t head_dim, uint32_t pos, float rope_theta) {
    uint32_t half = head_dim / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        double freq = 1.0 / std::pow(static_cast<double>(rope_theta),
                                     static_cast<double>(2u * i) / static_cast<double>(head_dim));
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

std::vector<float> run_layer_impl(const GgufFile& gguf, uint32_t layer_idx,
                                  const std::vector<float>& hidden_in,
                                  uint32_t M, uint32_t start_pos,
                                  CpuRefKvCache& kv_cache, int num_threads) {
    const auto& cfg = gguf.model_config();
    const uint32_t H = cfg.hidden_size;
    const uint32_t F = cfg.ffn_size;
    const uint32_t n_q = cfg.n_heads;
    const uint32_t n_kv = cfg.n_kv_heads;
    const uint32_t D = cfg.head_dim;
    const uint32_t gqa = n_q / n_kv;
    const uint32_t q_dim = n_q * D;
    const uint32_t kv_dim = n_kv * D;
    const std::string pfx = "blk." + std::to_string(layer_idx) + ".";

    // 1. Attention RMSNorm
    auto attn_norm_w = get_tensor_f32(gguf, pfx + "attn_norm.weight");
    std::vector<float> norm(static_cast<size_t>(M) * H);
    rmsnorm_f32(hidden_in.data(), attn_norm_w.data(), norm.data(), M, H, cfg.rms_eps);

    // 2. Q, K, V projections
    auto wq = get_tensor_f32(gguf, pfx + "attn_q.weight");
    auto wk = get_tensor_f32(gguf, pfx + "attn_k.weight");
    auto wv = get_tensor_f32(gguf, pfx + "attn_v.weight");
    std::vector<float> Q(static_cast<size_t>(M) * q_dim);
    std::vector<float> K(static_cast<size_t>(M) * kv_dim);
    std::vector<float> V(static_cast<size_t>(M) * kv_dim);
    matmul_nt_f32(norm.data(), wq.data(), Q.data(), M, H, q_dim, num_threads);
    matmul_nt_f32(norm.data(), wk.data(), K.data(), M, H, kv_dim, num_threads);
    matmul_nt_f32(norm.data(), wv.data(), V.data(), M, H, kv_dim, num_threads);

    // 3. QK-Norm + NEOX RoPE + KV Cache write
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
            apply_neox_rope_f32(qh, D, pos, cfg.rope_theta);
        }
        for (uint32_t h = 0; h < n_kv; ++h) {
            float* kh = K.data() + static_cast<size_t>(m) * kv_dim + h * D;
            float* vh = V.data() + static_cast<size_t>(m) * kv_dim + h * D;
            if (!kn_w.empty()) rmsnorm_f32(kh, kn_w.data(), kh, 1, D, cfg.rms_eps);
            apply_neox_rope_f32(kh, D, pos, cfg.rope_theta);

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

    // 5. O-proj + Residual Add
    auto wo = get_tensor_f32(gguf, pfx + "attn_output.weight");
    std::vector<float> o_proj(static_cast<size_t>(M) * H);
    matmul_nt_f32(attn_out.data(), wo.data(), o_proj.data(), M, q_dim, H, num_threads);

    std::vector<float> hidden(hidden_in);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += o_proj[i];

    // 6. Post-Attention RMSNorm
    auto ffn_norm_w = get_tensor_f32(gguf, pfx + "ffn_norm.weight");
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
