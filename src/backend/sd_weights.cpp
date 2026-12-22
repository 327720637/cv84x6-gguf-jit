#include "sd_state.hpp"
#include "conversion.hpp"
#include "tensor.hpp"
#include "workers.hpp"
#include "half_pair.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend::sd_exec {

SdRuntimeState::CachedWeight SdRuntimeState::find_cached_weight(uint64_t key) {
    std::lock_guard<std::mutex> lock(weight_mutex);
    auto it = weight_cache.find(key);
    return it == weight_cache.end() ? CachedWeight{} : it->second;
}

void SdRuntimeState::evict_weights_for_buffer(ggml_backend_buffer_t buf) {
    std::lock_guard<std::mutex> lock(weight_mutex);
    if (!buf || weight_cache.empty()) return;
    for (auto it = weight_cache.begin(); it != weight_cache.end(); ) {
        if (it->second.owner_buf == buf) {
            weight_cache_bytes = (weight_cache_bytes >= it->second.bytes)
                                     ? (weight_cache_bytes - it->second.bytes)
                                     : 0ULL;
            it = weight_cache.erase(it);
        } else {
            ++it;
        }
    }
    weight_lru.erase(
        std::remove_if(weight_lru.begin(), weight_lru.end(),
                       [&](uint64_t k) { return weight_cache.find(k) == weight_cache.end(); }),
        weight_lru.end());
}

void SdRuntimeState::evict_weights_for_budget(uint64_t incoming_bytes) {
    while ((!weight_lru.empty()) &&
           (weight_cache.size() >= kMaxSdWeightEntries ||
            weight_cache_bytes + incoming_bytes > kMaxSdWeightBytes)) {
        const uint64_t victim = weight_lru.front();
        weight_lru.pop_front();
        auto vit = weight_cache.find(victim);
        if (vit != weight_cache.end()) {
            weight_cache_bytes = (weight_cache_bytes >= vit->second.bytes)
                                     ? (weight_cache_bytes - vit->second.bytes)
                                     : 0ULL;
            weight_cache.erase(vit);
        }
    }
}

void SdRuntimeState::insert_cached_weight(uint64_t key, std::shared_ptr<IonBuffer> ion,
                                          ggml_backend_buffer_t owner_buf, uint32_t oc_pad, uint32_t k_pad,
                                          uint64_t bytes) {
    std::lock_guard<std::mutex> lock(weight_mutex);
    evict_weights_for_budget(bytes);
    weight_cache.emplace(key, CachedWeight{std::move(ion), owner_buf, oc_pad, k_pad, bytes});
    weight_lru.push_back(key);
    weight_cache_bytes += bytes;
}

std::shared_ptr<IonBuffer> SdRuntimeState::upload_weight(BareRuntime& rt, uint64_t key, const ggml_tensor* w,
                                                         uint32_t rows, uint32_t cols, bool mmap,
                                                         const std::vector<uint16_t>& packed) {
    const size_t payload = packed.size() * sizeof(uint16_t);
    const size_t bytes = align_up_sz(payload, 4096u);
    auto buf = std::make_shared<IonBuffer>(rt.alloc_ion(bytes));
    if (void* p = mmap ? buf->map() : nullptr) {
        std::memcpy(p, packed.data(), payload);
        buf->flush(0, payload);
    } else {
        buf->upload(packed.data(), payload, 0);
    }
    insert_cached_weight(key, buf, w->buffer, rows, cols, bytes);
    return buf;
}

std::shared_ptr<IonBuffer> SdRuntimeState::get_or_pack_conv_weight(BareRuntime& rt, const ggml_tensor* w,
                                                                   uint32_t IC, uint32_t OC, uint32_t KH,
                                                                   uint32_t KW, bool mmap, uint32_t& out_oc_pad,
                                                                   uint32_t& out_k_pad) {
    const uint64_t k = reinterpret_cast<uintptr_t>(w->data) ^
                       (reinterpret_cast<uintptr_t>(w->buffer) * 0x9e3779b97f4a7c15ULL) ^
                       (static_cast<uint64_t>(OC) << 32) ^
                       (static_cast<uint64_t>(IC) << 16) ^
                       (static_cast<uint64_t>(KH) << 8) ^ KW ^ 0xC02D2D01ULL;
    if (auto hit = find_cached_weight(k); hit.ion) {
        stats.weight_cache_hits++;
        out_oc_pad = hit.oc_pad;
        out_k_pad = hit.k_pad;
        return hit.ion;
    }
    stats.weight_cache_misses++;
    const uint32_t k_raw = KH * KW * IC;
    out_k_pad = align_up_u32(k_raw, 16u);
    out_oc_pad = align_up_u32(OC, 16u);
    std::vector<uint16_t> packed(static_cast<size_t>(out_oc_pad) * out_k_pad, 0u);
    if (w->type == GGML_TYPE_F16 && ggml_is_contiguous(w)) {
        auto raw = fetch_tensor_bytes(w);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data() + (w->view_src ? w->view_offs : 0u));
        g_thread_pool().parallel_for(OC, 4u, [&](size_t oc_b, size_t oc_e) {
            for (size_t oc = oc_b; oc < oc_e; ++oc) {
                uint16_t* dst_row = packed.data() + oc * out_k_pad;
                for (uint32_t ic = 0; ic < IC; ++ic) {
                    for (uint32_t ky = 0; ky < KH; ++ky) {
                        for (uint32_t kx = 0; kx < KW; ++kx) {
                            const size_t sidx = (((oc * IC + ic) * KH + ky) * KW + kx);
                            const size_t didx = (static_cast<size_t>(ky) * KW + kx) * IC + ic;
                            dst_row[didx] = f32_to_bf16(f16_to_f32(src[sidx]));
                        }
                    }
                }
            }
        });
    } else {
        auto w_f32 = fetch_tensor_as_f32_flat(w);
        repack_conv2d_weight_f32_to_bf16(w_f32.data(), KW, KH, IC, OC, out_k_pad, out_oc_pad, packed);
    }
    return upload_weight(rt, k, w, out_oc_pad, out_k_pad, mmap, packed);
}

std::shared_ptr<IonBuffer> SdRuntimeState::get_or_pack_linear_bf16(BareRuntime& rt, const ggml_tensor* w,
                                                                   uint32_t N, uint32_t K, bool mmap,
                                                                   uint32_t& out_n_pad, uint32_t& out_k_pad) {
    const uint64_t k = reinterpret_cast<uintptr_t>(w->data) ^
                       (reinterpret_cast<uintptr_t>(w->buffer) * 0x9e3779b97f4a7c15ULL) ^
                       (static_cast<uint64_t>(N) << 32) ^
                       (static_cast<uint64_t>(K) << 8) ^
                       static_cast<uint64_t>(w->type) ^ 0xBF161234ULL;
    if (auto hit = find_cached_weight(k); hit.ion) {
        stats.weight_cache_hits++;
        out_n_pad = hit.oc_pad;
        out_k_pad = hit.k_pad;
        return hit.ion;
    }
    stats.weight_cache_misses++;
    out_n_pad = align_up_u32(N, 16u);
    out_k_pad = align_up_u32(K, 16u);
    std::vector<uint16_t> packed(static_cast<size_t>(out_n_pad) * out_k_pad, 0u);
    if (w->type == GGML_TYPE_F16 && ggml_is_contiguous(w)) {
        auto raw = fetch_tensor_bytes(w);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data() + (w->view_src ? w->view_offs : 0u));
        g_thread_pool().parallel_for(N, 16u, [&](size_t n_b, size_t n_e) {
            for (size_t n = n_b; n < n_e; ++n) {
                detail::round_half_weights(src + n * K, packed.data() + n * out_k_pad, K);
            }
        });
    } else {
        auto w_f32 = fetch_tensor_as_f32_flat(w);
        g_thread_pool().parallel_for(N, 16u, [&](size_t n_b, size_t n_e) {
            for (size_t n = n_b; n < n_e; ++n) {
                f32_to_bf16_vec(w_f32.data() + n * K, packed.data() + n * out_k_pad, K);
            }
        });
    }
    return upload_weight(rt, k, w, out_n_pad, out_k_pad, mmap, packed);
}

} // namespace cv84x6::backend::sd_exec
