#include "sampling.hpp"
#include "buffer.hpp"
#include "context.hpp"
#include "bf16_neon.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cv84x6::backend {

namespace {

// Order-preserving signed int16 key for bit-exact BF16 comparisons (-0.0 == +0.0, NaN -> INT16_MIN)
inline int16_t bf16_order_key(uint16_t b) {
    if ((b & 0x7FFFu) > 0x7F80u) return std::numeric_limits<int16_t>::min();
    if (b == 0x8000u) return 0;
    uint16_t k = (b & 0x8000u) ? static_cast<uint16_t>(b ^ 0x7FFFu) : b;
    return static_cast<int16_t>(k);
}

} // namespace

// Bit-exact BF16 argmax matching FP32 order (handles -0.0 == +0.0 and NaN) without FP32 conversion!
uint32_t argmax_bf16_neon(const uint16_t* logits_bf16, size_t vocab_size) {
    if (vocab_size == 0) return 0;
#if defined(__aarch64__)
    int16x8_t vmax = vdupq_n_s16(std::numeric_limits<int16_t>::min());
    const uint16x8_t mask_mag = vdupq_n_u16(0x7FFFu);
    const uint16x8_t inf_mag = vdupq_n_u16(0x7F80u);
    const uint16x8_t neg_zero = vdupq_n_u16(0x8000u);
    const uint16x8_t zero_u = vdupq_n_u16(0u);
    const int16x8_t zero_s = vdupq_n_s16(0);

    size_t i = 0;
    for (; i + 8 <= vocab_size; i += 8) {
        uint16x8_t v = vld1q_u16(logits_bf16 + i);
        uint16x8_t is_nz = vceqq_u16(v, neg_zero);
        v = vbslq_u16(is_nz, zero_u, v);
        uint16x8_t mag = vandq_u16(v, mask_mag);
        uint16x8_t is_nan = vcgtq_u16(mag, inf_mag);
        uint16x8_t is_neg = vcltq_s16(vreinterpretq_s16_u16(v), zero_s);
        uint16x8_t ku = veorq_u16(v, vandq_u16(is_neg, mask_mag));
        int16x8_t ks = vreinterpretq_s16_u16(vbslq_u16(is_nan, neg_zero, ku));
        vmax = vmaxq_s16(vmax, ks);
    }
    int16_t best_k = vmaxvq_s16(vmax);
    for (; i < vocab_size; ++i) {
        int16_t k = bf16_order_key(logits_bf16[i]);
        if (k > best_k) best_k = k;
    }
    const int16x8_t vbest = vdupq_n_s16(best_k);
    size_t j = 0;
    for (; j + 8 <= vocab_size; j += 8) {
        uint16x8_t v = vld1q_u16(logits_bf16 + j);
        uint16x8_t is_nz = vceqq_u16(v, neg_zero);
        v = vbslq_u16(is_nz, zero_u, v);
        uint16x8_t mag = vandq_u16(v, mask_mag);
        uint16x8_t is_nan = vcgtq_u16(mag, inf_mag);
        uint16x8_t is_neg = vcltq_s16(vreinterpretq_s16_u16(v), zero_s);
        uint16x8_t ku = veorq_u16(v, vandq_u16(is_neg, mask_mag));
        int16x8_t ks = vreinterpretq_s16_u16(vbslq_u16(is_nan, neg_zero, ku));
        uint16x8_t eq = vceqq_s16(ks, vbest);
        if (vmaxvq_u16(eq) != 0) {
            for (size_t lane = 0; lane < 8; ++lane) {
                if (bf16_order_key(logits_bf16[j + lane]) == best_k) {
                    return static_cast<uint32_t>(j + lane);
                }
            }
        }
    }
    for (; j < vocab_size; ++j) {
        if (bf16_order_key(logits_bf16[j]) == best_k) return static_cast<uint32_t>(j);
    }
    return 0;
#else
    uint32_t best_id = 0;
    int16_t best_k = bf16_order_key(logits_bf16[0]);
    for (size_t i = 1; i < vocab_size; ++i) {
        int16_t k = bf16_order_key(logits_bf16[i]);
        if (k > best_k) {
            best_k = k;
            best_id = static_cast<uint32_t>(i);
        }
    }
    return best_id;
#endif
}

template<bool RejectNaN>
bool bf16_topk_neon(const uint16_t* logits_bf16, size_t vocab_size, size_t k,
                    std::vector<SampleCand>& out) {
    out.clear();
    if (vocab_size == 0 || k == 0) return false;
    k = std::min(k, vocab_size);

    struct HeapItem {
        int16_t key;
        int32_t id;
    };
    // Min-heap where top() is the WORST kept candidate: smaller key, or equal key with LARGER id
    auto heap_better = [](const HeapItem& a, const HeapItem& b) -> bool {
        return (a.key != b.key) ? (a.key > b.key) : (a.id < b.id);
    };
    std::vector<HeapItem> heap;
    heap.reserve(k);

    auto push_cand = [&](int16_t key, int32_t id) {
        if (heap.size() < k) {
            heap.push_back({key, id});
            if (heap.size() == k) {
                std::make_heap(heap.begin(), heap.end(), heap_better);
            }
            return;
        }
        const HeapItem cand{key, id};
        if (heap_better(cand, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), heap_better);
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end(), heap_better);
        }
    };

    size_t i = 0;
    for (; i < k; ++i) {
        if (RejectNaN && (logits_bf16[i] & 0x7fffu) > 0x7f80u) return false;
        push_cand(bf16_order_key(logits_bf16[i]), static_cast<int32_t>(i));
    }

#if defined(__aarch64__)
    const uint16x8_t mask_mag = vdupq_n_u16(0x7FFFu);
    const uint16x8_t inf_mag = vdupq_n_u16(0x7F80u);
    const uint16x8_t neg_zero = vdupq_n_u16(0x8000u);
    const uint16x8_t zero_u = vdupq_n_u16(0u);
    const int16x8_t zero_s = vdupq_n_s16(0);

    int16_t thresh = heap.front().key;
    int16x8_t vthresh = vdupq_n_s16(thresh);
    for (; i + 8 <= vocab_size; i += 8) {
        uint16x8_t v = vld1q_u16(logits_bf16 + i);
        uint16x8_t is_nz = vceqq_u16(v, neg_zero);
        v = vbslq_u16(is_nz, zero_u, v);
        uint16x8_t mag = vandq_u16(v, mask_mag);
        uint16x8_t is_nan = vcgtq_u16(mag, inf_mag);
        if (RejectNaN && vmaxvq_u16(is_nan)) return false;
        uint16x8_t is_neg = vcltq_s16(vreinterpretq_s16_u16(v), zero_s);
        uint16x8_t ku = veorq_u16(v, vandq_u16(is_neg, mask_mag));
        int16x8_t ks = vreinterpretq_s16_u16(vbslq_u16(is_nan, neg_zero, ku));
        // Since future ids are strictly larger than all ids in heap, only key > thresh can replace!
        uint16x8_t gt = vcgtq_s16(ks, vthresh);
        if (vmaxvq_u16(gt) != 0) {
            for (size_t lane = 0; lane < 8; ++lane) {
                int16_t key = bf16_order_key(logits_bf16[i + lane]);
                if (key > thresh) {
                    push_cand(key, static_cast<int32_t>(i + lane));
                    thresh = heap.front().key;
                    vthresh = vdupq_n_s16(thresh);
                }
            }
        }
    }
#endif
    for (; i < vocab_size; ++i) {
        if (RejectNaN && (logits_bf16[i] & 0x7fffu) > 0x7f80u) return false;
        int16_t key = bf16_order_key(logits_bf16[i]);
        if (key > heap.front().key) {
            push_cand(key, static_cast<int32_t>(i));
        }
    }

    std::sort(heap.begin(), heap.end(), heap_better);
    out.resize(heap.size());
    for (size_t j = 0; j < heap.size(); ++j) {
        out[j] = {heap[j].id, bf16_to_f32(logits_bf16[heap[j].id])};
    }
    return true;
}

template bool bf16_topk_neon<false>(const uint16_t*, size_t, size_t, std::vector<SampleCand>&);
template bool bf16_topk_neon<true>(const uint16_t*, size_t, size_t, std::vector<SampleCand>&);

namespace {

// Fast NEON BF16 threshold filter (extracts all elements strictly greater than cutoff_f32)
void bf16_filter_gt_neon(const uint16_t* logits_bf16, size_t vocab_size, float cutoff_f32,
                         std::vector<SampleCand>& out) {
    out.clear();
    if (vocab_size == 0) return;
    // Floor BF16 order key for conservative NEON prefilter, then exact float > cutoff check
    int16_t pre_key = bf16_order_key(f32_to_bf16(cutoff_f32));
    if (pre_key > std::numeric_limits<int16_t>::min()) pre_key = static_cast<int16_t>(pre_key - 1);

    size_t i = 0;
#if defined(__aarch64__)
    const uint16x8_t mask_mag = vdupq_n_u16(0x7FFFu);
    const uint16x8_t inf_mag = vdupq_n_u16(0x7F80u);
    const uint16x8_t neg_zero = vdupq_n_u16(0x8000u);
    const uint16x8_t zero_u = vdupq_n_u16(0u);
    const int16x8_t zero_s = vdupq_n_s16(0);
    const int16x8_t vpre = vdupq_n_s16(pre_key);

    for (; i + 8 <= vocab_size; i += 8) {
        uint16x8_t v = vld1q_u16(logits_bf16 + i);
        uint16x8_t is_nz = vceqq_u16(v, neg_zero);
        v = vbslq_u16(is_nz, zero_u, v);
        uint16x8_t mag = vandq_u16(v, mask_mag);
        uint16x8_t is_nan = vcgtq_u16(mag, inf_mag);
        uint16x8_t is_neg = vcltq_s16(vreinterpretq_s16_u16(v), zero_s);
        uint16x8_t ku = veorq_u16(v, vandq_u16(is_neg, mask_mag));
        int16x8_t ks = vreinterpretq_s16_u16(vbslq_u16(is_nan, neg_zero, ku));
        uint16x8_t ge = vcgeq_s16(ks, vpre);
        if (vmaxvq_u16(ge) != 0) {
            for (size_t lane = 0; lane < 8; ++lane) {
                float val = bf16_to_f32(logits_bf16[i + lane]);
                if (val > cutoff_f32) {
                    out.push_back({static_cast<int32_t>(i + lane), val});
                }
            }
        }
    }
#endif
    for (; i < vocab_size; ++i) {
        float val = bf16_to_f32(logits_bf16[i]);
        if (val > cutoff_f32) {
            out.push_back({static_cast<int32_t>(i), val});
        }
    }
}

} // namespace

// Fast NEON BF16 backend sampling chain (Greedy + Stochastic: TopK / MinP / TopP / Temp / Dist in ANY order)
void execute_bf16_sampling_chain(BackendContext& ctx,
                                 const MatchedLlmGraph& g,
                                 const uint16_t* bf16_logits,
                                 uint32_t vocab_size) {
    const auto& tail = g.sampling_tail;
    if (!tail.valid || !tail.sampled_token) return;

    // Pure Greedy / TempZeroGreedy ultra-fast path: single NEON BF16 scan!
    const bool is_pure_greedy =
        (tail.stages.size() == 1 && tail.stages[0].kind == SamplingStage::Kind::Greedy) ||
        (tail.stages.size() == 2 &&
         tail.stages[0].kind == SamplingStage::Kind::TempZeroGreedy &&
         tail.stages[1].kind == SamplingStage::Kind::Greedy);
    if (is_pure_greedy) {
        uint32_t best = argmax_bf16_neon(bf16_logits, vocab_size);
        int32_t tok = static_cast<int32_t>(best);
        float max_logit = (best < vocab_size) ? bf16_to_f32(bf16_logits[best]) : 0.0f;
        if (tail.stages[0].kind == SamplingStage::Kind::TempZeroGreedy) {
            if (tail.sampled_candidates != nullptr) {
                write_tensor_from_host(tail.sampled_candidates, &tok, sizeof(int32_t), /*keep_shadow=*/true);
            }
            if (tail.sampled_logits != nullptr && tail.sampled_logits != g.logits_tensor) {
                write_tensor_from_host(tail.sampled_logits, &max_logit, sizeof(float), /*keep_shadow=*/true);
            }
        } else if (tail.sampled_candidates != nullptr) {
            size_t nc = static_cast<size_t>(ggml_nelements(tail.sampled_candidates));
            std::vector<int32_t> cands(nc, 0);
            if (read_tensor_to_host(tail.sampled_candidates, cands.data(), nc * sizeof(int32_t)) &&
                best < nc) {
                tok = cands[best];
            }
        }
        write_tensor_from_host(tail.sampled_token, &tok, sizeof(int32_t), /*keep_shadow=*/true);
        ctx.stats.backend_argmax_hits++;
        return;
    }

    // Stochastic / multi-stage sampling chain: prune full vocab directly in BF16 via NEON whenever possible!
    std::vector<SampleCand> cands;
    size_t stage_idx = 0;

    // Fast BF16 entry: TopK first, or MinP first, or Temp -> TopK/MinP!
    if (!tail.stages.empty() && tail.stages[0].kind == SamplingStage::Kind::TopK) {
        size_t k = static_cast<size_t>(std::max<int32_t>(1, tail.stages[0].k));
        bf16_topk_neon(bf16_logits, vocab_size, k, cands);
        stage_idx = 1;
    } else if (!tail.stages.empty() && tail.stages[0].kind == SamplingStage::Kind::MinP) {
        uint32_t best = argmax_bf16_neon(bf16_logits, vocab_size);
        float max_l = (best < vocab_size) ? bf16_to_f32(bf16_logits[best]) : 0.0f;
        float cutoff = max_l + tail.stages[0].param;
        bf16_filter_gt_neon(bf16_logits, vocab_size, cutoff, cands);
        if (cands.empty() && vocab_size > 0) {
            cands.push_back({static_cast<int32_t>(best), max_l});
        }
        stage_idx = 1;
    } else if (tail.stages.size() >= 2 &&
               tail.stages[0].kind == SamplingStage::Kind::Temp &&
               tail.stages[0].param > 0.0f &&
               tail.stages[1].kind == SamplingStage::Kind::TopK) {
        const float inv_t = tail.stages[0].param;
        size_t k = static_cast<size_t>(std::max<int32_t>(1, tail.stages[1].k));
        bf16_topk_neon(bf16_logits, vocab_size, k, cands);
        for (auto& c : cands) c.logit *= inv_t;
        stage_idx = 2;
    } else if (tail.stages.size() >= 2 &&
               tail.stages[0].kind == SamplingStage::Kind::Temp &&
               tail.stages[0].param > 0.0f &&
               tail.stages[1].kind == SamplingStage::Kind::MinP) {
        const float inv_t = tail.stages[0].param;
        uint32_t best = argmax_bf16_neon(bf16_logits, vocab_size);
        float max_l = (best < vocab_size) ? bf16_to_f32(bf16_logits[best]) : 0.0f;
        // x * inv_t > max_l * inv_t + log_p  <=>  x > max_l + log_p / inv_t
        float cutoff_raw = max_l + tail.stages[1].param / inv_t;
        bf16_filter_gt_neon(bf16_logits, vocab_size, cutoff_raw, cands);
        if (cands.empty() && vocab_size > 0) {
            cands.push_back({static_cast<int32_t>(best), max_l});
        }
        for (auto& c : cands) c.logit *= inv_t;
        stage_idx = 2;
    } else {
        // Generic fallback for full-vocab first stage (e.g. TopP or Dist directly on full vocab)
        cands.resize(vocab_size);
        for (uint32_t i = 0; i < vocab_size; ++i) {
            cands[i] = {static_cast<int32_t>(i), bf16_to_f32(bf16_logits[i])};
        }
    }

    auto compute_softmax = [](const std::vector<SampleCand>& cs, std::vector<float>& probs) {
        const size_t n = cs.size();
        probs.assign(n, 0.0f);
        if (n == 0) return;
        float max_v = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < n; ++i) {
            if (cs[i].logit > max_v) max_v = cs[i].logit;
        }
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            float e = std::isfinite(cs[i].logit) ? std::exp(cs[i].logit - max_v) : 0.0f;
            probs[i] = e;
            sum += e;
        }
        if (sum > 0.0) {
            float inv = static_cast<float>(1.0 / sum);
            for (size_t i = 0; i < n; ++i) probs[i] *= inv;
        }
    };

    std::vector<float> final_probs;
    int32_t sampled_tok = cands.empty() ? 0 : cands[0].id;

    for (; stage_idx < tail.stages.size(); ++stage_idx) {
        const auto& st = tail.stages[stage_idx];
        switch (st.kind) {
            case SamplingStage::Kind::TopK: {
                const size_t k = std::min<size_t>(cands.size(), static_cast<size_t>(std::max<int32_t>(1, st.k)));
                std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(k), cands.end(),
                                  [](const SampleCand& a, const SampleCand& b) {
                                      if (a.logit != b.logit) return a.logit > b.logit;
                                      return a.id < b.id;
                                  });
                cands.resize(k);
                break;
            }
            case SamplingStage::Kind::Temp: {
                const float inv_t = st.param;
                for (auto& c : cands) {
                    if (std::isfinite(c.logit)) c.logit *= inv_t;
                }
                break;
            }
            case SamplingStage::Kind::TempZeroGreedy: {
                if (!cands.empty()) {
                    size_t best_i = 0;
                    for (size_t i = 1; i < cands.size(); ++i) {
                        if (cands[i].logit > cands[best_i].logit) best_i = i;
                    }
                    cands = {cands[best_i]};
                }
                break;
            }
            case SamplingStage::Kind::MinP: {
                if (!cands.empty()) {
                    float max_v = -std::numeric_limits<float>::infinity();
                    for (const auto& c : cands) {
                        if (c.logit > max_v) max_v = c.logit;
                    }
                    const float thresh = max_v + st.param;
                    for (auto& c : cands) {
                        if (!(c.logit - thresh > 0.0f)) {
                            c.logit = -std::numeric_limits<float>::infinity();
                        }
                    }
                }
                break;
            }
            case SamplingStage::Kind::TopP: {
                if (!cands.empty()) {
                    std::stable_sort(cands.begin(), cands.end(),
                                     [](const SampleCand& a, const SampleCand& b) {
                                         return a.logit > b.logit;
                                     });
                    std::vector<float> probs;
                    compute_softmax(cands, probs);
                    float cdf = 0.0f;
                    size_t n_before = 0;
                    for (size_t i = 0; i < probs.size(); ++i) {
                        cdf += probs[i];
                        if ((st.param - cdf) > 0.0f) {
                            ++n_before;
                        }
                    }
                    const size_t keep_last = std::min<size_t>(n_before, cands.size() - 1u);
                    for (size_t i = keep_last + 1u; i < cands.size(); ++i) {
                        cands[i].logit = -std::numeric_limits<float>::infinity();
                    }
                }
                break;
            }
            case SamplingStage::Kind::Greedy: {
                if (!cands.empty()) {
                    size_t best_i = 0;
                    for (size_t i = 1; i < cands.size(); ++i) {
                        if (cands[i].logit > cands[best_i].logit) best_i = i;
                    }
                    sampled_tok = cands[best_i].id;
                }
                break;
            }
            case SamplingStage::Kind::Dist: {
                if (!cands.empty()) {
                    float u = 0.0f;
                    if (st.inp_uniform != nullptr) {
                        read_tensor_to_host(st.inp_uniform, &u, sizeof(float));
                    }
                    compute_softmax(cands, final_probs);
                    // Exact match to llama_sampler_dist_backend_apply:
                    // cumsum -> diff = cumsum - u -> mask = step(diff) -> idxf = clamp(sum(mask), 1, n) -> idx = n - idxf
                    double cs = 0.0;
                    size_t count_gt = 0;
                    for (size_t i = 0; i < final_probs.size(); ++i) {
                        cs += static_cast<double>(final_probs[i]);
                        if (static_cast<float>(cs) - u > 0.0f) {
                            ++count_gt;
                        }
                    }
                    const size_t n = cands.size();
                    const size_t clamped = std::max<size_t>(1u, std::min<size_t>(n, count_gt));
                    const size_t chosen = n - clamped;
                    sampled_tok = cands[chosen].id;
                }
                break;
            }
        }
    }

    write_tensor_from_host(tail.sampled_token, &sampled_tok, sizeof(int32_t), /*keep_shadow=*/true);

    // Populate optional sampled_candidates / sampled_logits / sampled_probs if llama.cpp reads them
    if (tail.sampled_candidates != nullptr) {
        const size_t ne = static_cast<size_t>(ggml_nelements(tail.sampled_candidates));
        if (ne == cands.size()) {
            std::vector<int32_t> ids(ne);
            for (size_t i = 0; i < ne; ++i) ids[i] = cands[i].id;
            write_tensor_from_host(tail.sampled_candidates, ids.data(), ne * sizeof(int32_t), /*keep_shadow=*/true);
        }
    }
    if (tail.sampled_logits != nullptr && tail.sampled_logits != g.logits_tensor) {
        const size_t ne = static_cast<size_t>(ggml_nelements(tail.sampled_logits));
        if (ne == cands.size()) {
            std::vector<float> ls(ne);
            for (size_t i = 0; i < ne; ++i) ls[i] = cands[i].logit;
            write_tensor_from_host(tail.sampled_logits, ls.data(), ne * sizeof(float), /*keep_shadow=*/true);
        } else if (ne == vocab_size) {
            std::vector<float> ls(vocab_size, -std::numeric_limits<float>::infinity());
            for (const auto& c : cands) {
                if (c.id >= 0 && static_cast<uint32_t>(c.id) < vocab_size) ls[c.id] = c.logit;
            }
            write_tensor_from_host(tail.sampled_logits, ls.data(), ne * sizeof(float), /*keep_shadow=*/true);
        }
    }
    if (tail.sampled_probs != nullptr && !final_probs.empty()) {
        const size_t ne = static_cast<size_t>(ggml_nelements(tail.sampled_probs));
        if (ne == final_probs.size()) {
            write_tensor_from_host(tail.sampled_probs, final_probs.data(), ne * sizeof(float), /*keep_shadow=*/true);
        } else if (ne == vocab_size) {
            std::vector<float> ps(vocab_size, 0.0f);
            for (size_t i = 0; i < cands.size(); ++i) {
                if (cands[i].id >= 0 && static_cast<uint32_t>(cands[i].id) < vocab_size) {
                    ps[cands[i].id] = final_probs[i];
                }
            }
            write_tensor_from_host(tail.sampled_probs, ps.data(), ne * sizeof(float), /*keep_shadow=*/true);
        }
    }
    ctx.stats.backend_stoch_hits++;
}

} // namespace cv84x6::backend
