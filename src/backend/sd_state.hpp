#pragma once

#include "sd.hpp"
#include "sd_plan.hpp"
#ifdef CV84X6_ENABLE_BMLIB
#include "buffer.hpp"
#include "context.hpp"
#include "conversion.hpp"
#include "tensor.hpp"
#include "workers.hpp"
#include "half_pair.hpp"
#endif

#include <algorithm>
#include <cstring>
#include <memory>
#include <unordered_map>

namespace cv84x6::backend::sd_exec {

#ifdef CV84X6_ENABLE_BMLIB
constexpr uint8_t kTagSdAct = kTagActNeuron;     // Reusable activation/scratch ION
constexpr uint8_t kTagSdAux = 18u;               // Reusable aux constants/bias/mask ION
constexpr uint8_t kTagSdWeight = 19u;            // Repacked Conv2D / dense BF16 weight ION
constexpr size_t kMaxSdPrograms = 1024;
constexpr size_t kMaxSdWeightEntries = 2048;
constexpr uint64_t kMaxSdWeightBytes = 4ULL << 30; // 4 GiB cap (fits cleanly in 12 GiB ION)

inline uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
    return ((v + a - 1u) / a) * a;
}
#endif

struct SdStats {
    uint64_t graphs_matched = 0;
    uint64_t npu_resnet_calls = 0;
    uint64_t npu_conv2d_calls = 0;
    uint64_t npu_groupnorm_calls = 0;
    uint64_t npu_upsample_calls = 0;
    uint64_t npu_adaln_calls = 0;
    uint64_t npu_gated_res_calls = 0;
    uint64_t npu_attn_calls = 0;
    uint64_t npu_linear_dq2_calls = 0;
    uint64_t npu_linear_bf16_calls = 0;
    uint64_t cpu_fallback_ops = 0;
    uint64_t plan_cache_hits = 0;
    uint64_t plan_cache_misses = 0;
    uint64_t weight_cache_hits = 0;
    uint64_t weight_cache_misses = 0;
};

struct SdRuntimeState {
    SdStats stats;
#ifdef CV84X6_ENABLE_BMLIB
    std::unordered_map<uint64_t, detail::StaticProgram> prog_cache;
    std::deque<uint64_t> prog_lru;
    IonBuffer act_ion;
    IonBuffer aux_ion;

    struct CachedWeight {
        std::shared_ptr<IonBuffer> ion;
        ggml_backend_buffer_t owner_buf = nullptr;
        uint32_t oc_pad = 0;
        uint32_t k_pad = 0;
        uint64_t bytes = 0;
    };
    std::unordered_map<uint64_t, CachedWeight> weight_cache;
    std::deque<uint64_t> weight_lru;
    uint64_t weight_cache_bytes = 0;

    void evict_weights_for_buffer(ggml_backend_buffer_t buf) {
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

    void evict_weights_for_budget(uint64_t incoming_bytes) {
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

    void insert_cached_weight(uint64_t key, std::shared_ptr<IonBuffer> ion,
                              ggml_backend_buffer_t owner_buf,
                              uint32_t oc_pad, uint32_t k_pad, uint64_t bytes) {
        evict_weights_for_budget(bytes);
        weight_cache.emplace(key, CachedWeight{std::move(ion), owner_buf, oc_pad, k_pad, bytes});
        weight_lru.push_back(key);
        weight_cache_bytes += bytes;
    }

    IonBuffer& ensure_act_ion(BareRuntime& rt, size_t need_bytes, bool mmap) {
        const size_t aligned = align_up_sz(std::max<size_t>(need_bytes, 4096u), 4096u);
        if (!act_ion.valid() || act_ion.size() < aligned) {
            act_ion = rt.alloc_ion(aligned);
            if (mmap) act_ion.map();
        }
        return act_ion;
    }

    IonBuffer& ensure_aux_ion(BareRuntime& rt, size_t need_bytes, bool mmap) {
        const size_t aligned = align_up_sz(std::max<size_t>(need_bytes, 4096u), 4096u);
        if (!aux_ion.valid() || aux_ion.size() < aligned) {
            aux_ion = rt.alloc_ion(aligned);
            if (mmap) aux_ion.map();
        }
        return aux_ion;
    }

    detail::StaticProgram& get_or_build_program(BareRuntime& rt, uint64_t key, bool mmap,
                                                const std::function<void(MultiCoreCmdBuffer&)>& emit_fn) {
        auto it = prog_cache.find(key);
        if (it != prog_cache.end()) {
            stats.plan_cache_hits++;
            return it->second;
        }
        stats.plan_cache_misses++;
        if (prog_cache.size() >= kMaxSdPrograms && !prog_lru.empty()) {
            prog_cache.erase(prog_lru.front());
            prog_lru.pop_front();
        }
        MultiCoreCmdBuffer cmd(rt.topology());
        emit_fn(cmd);
        cmd.finalize();
        auto ins = prog_cache.emplace(key, detail::StaticProgram::upload(rt, cmd, mmap));
        prog_lru.push_back(key);
        return ins.first->second;
    }

    std::shared_ptr<IonBuffer> get_or_pack_conv_weight(BareRuntime& rt, const ggml_tensor* w,
                                                       uint32_t IC, uint32_t OC, uint32_t KH, uint32_t KW,
                                                       bool mmap, uint32_t& out_oc_pad, uint32_t& out_k_pad) {
        const uint64_t k = reinterpret_cast<uintptr_t>(w->data) ^
                           (reinterpret_cast<uintptr_t>(w->buffer) * 0x9e3779b97f4a7c15ULL) ^
                           (static_cast<uint64_t>(OC) << 32) ^
                           (static_cast<uint64_t>(IC) << 16) ^
                           (static_cast<uint64_t>(KH) << 8) ^ KW ^ 0xC02D2D01ULL;
        auto it = weight_cache.find(k);
        if (it != weight_cache.end()) {
            stats.weight_cache_hits++;
            out_oc_pad = it->second.oc_pad;
            out_k_pad = it->second.k_pad;
            return it->second.ion;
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
        const size_t bytes = align_up_sz(packed.size() * sizeof(uint16_t), 4096u);
        auto buf = std::make_shared<IonBuffer>(rt.alloc_ion(bytes));
        if (mmap) {
            void* p = buf->map();
            if (p) {
                std::memcpy(p, packed.data(), packed.size() * sizeof(uint16_t));
                buf->flush(0, packed.size() * sizeof(uint16_t));
            } else {
                buf->upload(packed.data(), packed.size() * sizeof(uint16_t), 0);
            }
        } else {
            buf->upload(packed.data(), packed.size() * sizeof(uint16_t), 0);
        }
        insert_cached_weight(k, buf, w->buffer, out_oc_pad, out_k_pad, bytes);
        return buf;
    }

    std::shared_ptr<IonBuffer> get_or_pack_linear_bf16(BareRuntime& rt, const ggml_tensor* w,
                                                       uint32_t N, uint32_t K, bool mmap,
                                                       uint32_t& out_n_pad, uint32_t& out_k_pad) {
        const uint64_t k = reinterpret_cast<uintptr_t>(w->data) ^
                           (reinterpret_cast<uintptr_t>(w->buffer) * 0x9e3779b97f4a7c15ULL) ^
                           (static_cast<uint64_t>(N) << 32) ^
                           (static_cast<uint64_t>(K) << 8) ^
                           static_cast<uint64_t>(w->type) ^ 0xBF161234ULL;
        auto it = weight_cache.find(k);
        if (it != weight_cache.end()) {
            stats.weight_cache_hits++;
            out_n_pad = it->second.oc_pad;
            out_k_pad = it->second.k_pad;
            return it->second.ion;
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
        const size_t bytes = align_up_sz(packed.size() * sizeof(uint16_t), 4096u);
        auto buf = std::make_shared<IonBuffer>(rt.alloc_ion(bytes));
        if (mmap) {
            void* p = buf->map();
            if (p) {
                std::memcpy(p, packed.data(), packed.size() * sizeof(uint16_t));
                buf->flush(0, packed.size() * sizeof(uint16_t));
            } else {
                buf->upload(packed.data(), packed.size() * sizeof(uint16_t), 0);
            }
        } else {
            buf->upload(packed.data(), packed.size() * sizeof(uint16_t), 0);
        }
        insert_cached_weight(k, buf, w->buffer, out_n_pad, out_k_pad, bytes);
        return buf;
    }
#endif
};

#ifdef CV84X6_ENABLE_BMLIB
bool execute_sd_segment_npu(BackendContext& ctx, SdRuntimeState& st,
                                   const SdGraphSegment& seg);
#endif

} // namespace cv84x6::backend::sd_exec
