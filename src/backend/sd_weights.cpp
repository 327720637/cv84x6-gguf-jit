#include "sd_state.hpp"
#include "sd_npu.hpp"
#include "conversion.hpp"
#include "tensor.hpp"
#include "workers.hpp"
#include "half_pair.hpp"
#include "cv84x6/jit_diffusion_2d.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace cv84x6::backend::sd_exec {

#ifdef CV84X6_ENABLE_BMLIB

namespace {

constexpr size_t kInitialStaticF32Bytes = 16ULL << 20; // 16 MiB persistent static F32 arena
constexpr size_t kInitialPeIonBytes     = 32ULL << 20; // 32 MiB persistent PE cos/sin ring

const ggml_tensor* root_base_tensor(const ggml_tensor* t) noexcept {
    while (t && t->view_src) t = t->view_src;
    return t;
}

uint64_t total_view_offset(const ggml_tensor* t) noexcept {
    uint64_t off = 0;
    while (t && t->view_src) {
        off += t->view_offs;
        t = t->view_src;
    }
    return off;
}

// Return a direct read-only host pointer to a contiguous tensor's raw bytes when safely mapped
// (host buffer or mapped ION without host shadow). Returns nullptr if fallback fetch is required.
const uint8_t* try_map_contiguous_ro(const ggml_tensor* t, size_t need_bytes, bool mmap) {
    if (!t || !ggml_is_contiguous(t)) return nullptr;
    const ggml_tensor* base = root_base_tensor(t);
    if (!base) return nullptr;
    const uint64_t voff = total_view_offset(t);
    if (!base->buffer || ggml_backend_buffer_is_host(base->buffer)) {
        return t->data ? static_cast<const uint8_t*>(t->data) : nullptr;
    }
    if (!mmap) return nullptr;
    auto* bctx = find_buffer(base->buffer);
    if (!bctx || !bctx->ion.valid()) return nullptr;
    const uint64_t base_off = bctx->offset_of(base);
    {
        std::lock_guard<std::mutex> lk(bctx->mu);
        if (bctx->host_shadows.find(base_off) != bctx->host_shadows.end()) return nullptr;
    }
    const uint64_t full_off = base_off + voff;
    if (full_off + need_bytes > bctx->ion.size()) return nullptr;
    const uint8_t* sp = static_cast<const uint8_t*>(bctx->ion.map());
    if (!sp) return nullptr;
    bctx->ion.invalidate(static_cast<size_t>(full_off), need_bytes);
    return sp + full_off;
}

uint64_t tensor_static_key(const ggml_tensor* t) noexcept {
    if (!t) return 0ULL;
    const ggml_tensor* base = root_base_tensor(t);
    ggml_backend_buffer_t buf = base ? base->buffer : nullptr;
    uint64_t k = reinterpret_cast<uintptr_t>(t->data);
    k = hash_mix(k, reinterpret_cast<uintptr_t>(buf));
    k = hash_mix(k, sd_buffer_version_key(buf));
    k = hash_mix(k, total_view_offset(t));
    k = hash_mix(k, static_cast<uint64_t>(t->type) | (static_cast<uint64_t>(t->op) << 16));
    for (int d = 0; d < 4; ++d) {
        k = hash_mix(k, static_cast<uint64_t>(t->ne[d]));
        k = hash_mix(k, static_cast<uint64_t>(t->nb[d]));
    }
    return k;
}

uint64_t sample_f32_fingerprint(const float* p, size_t n) noexcept {
    uint64_t h = 0x5EEDBEEF12345678ULL ^ static_cast<uint64_t>(n);
    if (n == 0) return h;
    constexpr size_t kSamples = 12u;
    for (size_t i = 0; i < kSamples; ++i) {
        const size_t idx = (i * (n - 1u)) / (kSamples - 1u);
        uint32_t bits = 0;
        std::memcpy(&bits, p + idx, sizeof(bits));
        h = hash_mix(h, (static_cast<uint64_t>(idx) << 32) | bits);
    }
    return h;
}

} // namespace

SdRuntimeState::CachedWeight SdRuntimeState::find_cached_weight(uint64_t key) {
    std::lock_guard<std::mutex> lock(weight_mutex);
    auto it = weight_cache.find(key);
    return it == weight_cache.end() ? CachedWeight{} : it->second;
}

void SdRuntimeState::evict_weights_for_buffer(ggml_backend_buffer_t buf) {
    {
        std::lock_guard<std::mutex> gp_lock(graph_plan_mutex);
        graph_plan_cache.clear();
    }
    std::lock_guard<std::mutex> lock(weight_mutex);
    if (!buf) return;
    if (!weight_cache.empty()) {
        for (auto it = weight_cache.begin(); it != weight_cache.end(); ) {
            if (it->second.has_owner(buf)) {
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
    if (!dq2_weight_cache.empty()) {
        for (auto it = dq2_weight_cache.begin(); it != dq2_weight_cache.end(); ) {
            if (it->second.owner_buf == buf) {
                weight_cache_bytes = (weight_cache_bytes >= it->second.bytes)
                                         ? (weight_cache_bytes - it->second.bytes)
                                         : 0ULL;
                it = dq2_weight_cache.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (!kv_mirror_cache.empty()) {
        for (auto it = kv_mirror_cache.begin(); it != kv_mirror_cache.end(); ) {
            if (it->second.owner_buf == buf) {
                it = kv_mirror_cache.erase(it);
            } else {
                ++it;
            }
        }
    }
    weight_arenas.erase(buf);

    if (std::find(static_f32_owners.begin(), static_f32_owners.end(), buf) != static_f32_owners.end()) {
        static_f32_cache.clear();
        static_f32_owners.clear();
        static_f32_cursor = 0;
    }
    persistent_pe_cache.erase(
        std::remove_if(persistent_pe_cache.begin(), persistent_pe_cache.end(),
                       [&](const PersistentPeEntry& e) { return e.buf == buf; }),
        persistent_pe_cache.end());
}

void SdRuntimeState::evict_weights_for_budget(uint64_t incoming_bytes, uint64_t max_budget_bytes) {
    while ((!weight_lru.empty()) &&
           (weight_cache.size() >= kMaxSdWeightEntries ||
            weight_cache_bytes + incoming_bytes > max_budget_bytes)) {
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

void SdRuntimeState::insert_cached_weight(uint64_t key, std::shared_ptr<IonBuffer> ion, uint64_t arena_off,
                                          ggml_backend_buffer_t owner_buf, uint32_t oc_pad, uint32_t k_pad,
                                          uint64_t bytes, uint64_t max_budget_bytes,
                                          std::vector<ggml_backend_buffer_t> extra_owners) {
    std::lock_guard<std::mutex> lock(weight_mutex);
    evict_weights_for_budget(bytes, max_budget_bytes);
    auto existing = weight_cache.find(key);
    if (existing != weight_cache.end()) {
        weight_cache_bytes = (weight_cache_bytes >= existing->second.bytes)
                                 ? (weight_cache_bytes - existing->second.bytes)
                                 : 0ULL;
        existing->second = CachedWeight{std::move(ion), arena_off, owner_buf, oc_pad, k_pad, bytes,
                                        std::move(extra_owners)};
    } else {
        weight_cache.emplace(key, CachedWeight{std::move(ion), arena_off, owner_buf, oc_pad, k_pad, bytes,
                                               std::move(extra_owners)});
        weight_lru.push_back(key);
    }
    weight_cache_bytes += bytes;
}

std::shared_ptr<IonBuffer> SdRuntimeState::alloc_transient_weight(BareRuntime& rt, size_t payload_bytes, bool mmap) {
    const size_t alloc_sz = align_up_sz(std::max<size_t>(payload_bytes, 256u), 4096u);
    auto ion = std::make_shared<IonBuffer>(rt.alloc_ion(alloc_sz));
    if (mmap) ion->map();
    std::lock_guard<std::mutex> lock(weight_mutex);
    transient_weights.push_back(ion);
    return ion;
}

bool SdRuntimeState::has_transient_weights() {
    std::lock_guard<std::mutex> lock(weight_mutex);
    return !transient_weights.empty();
}

void SdRuntimeState::clear_transient_weights() {
    std::lock_guard<std::mutex> lock(weight_mutex);
    transient_weights.clear();
}

std::pair<std::shared_ptr<IonBuffer>, uint64_t> SdRuntimeState::alloc_weight_slice(
    BareRuntime& rt, ggml_backend_buffer_t owner_buf, size_t bytes, bool mmap, uint64_t max_budget_bytes) {
    const size_t aligned = align_up_sz(std::max<size_t>(bytes, 256u), 256u);
    std::lock_guard<std::mutex> lock(weight_mutex);
    evict_weights_for_budget(aligned, max_budget_bytes);

    auto& arenas = weight_arenas[owner_buf];
    if (!arenas.empty()) {
        auto& back = arenas.back();
        if (back.cursor + aligned <= back.capacity) {
            const uint64_t off = back.cursor;
            back.cursor += aligned;
            return {back.ion, off};
        }
    }
    // Grow arena chunks geometrically (32 MiB -> 64 -> 128 -> 256 -> 512 MiB) so small models
    // stay lightweight while large ViT VAEs pack all layers into 1-4 contiguous weight arenas!
    size_t chunk_sz = (32ULL << 20) << std::min<size_t>(arenas.size(), 4u);
    uint64_t free_b = 0, total_b = 0;
    if (rt.query_ion_memory(free_b, total_b) && free_b > 0) {
        const size_t safe_cap = static_cast<size_t>(free_b / 4u);
        if (safe_cap > 0 && chunk_sz > safe_cap) chunk_sz = safe_cap;
    }
    const size_t alloc_sz = align_up_sz(std::max(aligned, chunk_sz), 4096u);
    auto ion = std::make_shared<IonBuffer>(rt.alloc_ion(alloc_sz));
    if (mmap) ion->map();
    arenas.push_back(WeightArena{ion, aligned, alloc_sz});
    return {ion, 0ULL};
}

SdRuntimeState::CachedWeight SdRuntimeState::get_or_pack_conv_weight(BareRuntime& rt, const ggml_tensor* w,
                                                                     uint32_t IC, uint32_t OC, uint32_t KH,
                                                                     uint32_t KW, bool mmap, uint32_t& out_oc_pad,
                                                                     uint32_t& out_k_pad) {
    const ggml_tensor* w_base = root_base_tensor(w);
    ggml_backend_buffer_t w_buf = w_base ? w_base->buffer : w->buffer;
    const bool cacheable = is_static_weight_tensor(w);
    uint64_t k = 0;
    if (cacheable) {
        k = hash_mix(tensor_static_key(w),
                     (static_cast<uint64_t>(OC) << 32) ^
                     (static_cast<uint64_t>(IC) << 16) ^
                     (static_cast<uint64_t>(KH) << 8) ^ KW ^ 0xC02D2D01ULL);
        if (auto hit = find_cached_weight(k); hit.ion) {
            stats.weight_cache_hits++;
            out_oc_pad = hit.oc_pad;
            out_k_pad = hit.k_pad;
            return hit;
        }
    }
    stats.weight_cache_misses++;
    const auto t0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const uint32_t k_raw = KH * KW * IC;
    out_k_pad = align_up_u32(k_raw, 16u);
    out_oc_pad = align_up_u32(OC, 16u);

    uint64_t free_b = 0, total_b = 0;
    uint64_t max_budget = kMaxSdWeightBytes;
    if (rt.query_ion_memory(free_b, total_b) && total_b >= (24ULL << 30)) max_budget = 8ULL << 30;

    const size_t elems = static_cast<size_t>(out_oc_pad) * out_k_pad;
    const size_t payload = elems * sizeof(uint16_t);
    std::shared_ptr<IonBuffer> ion;
    uint64_t arena_off = 0ULL;
    if (cacheable) {
        std::tie(ion, arena_off) = alloc_weight_slice(rt, w_buf, payload, mmap, max_budget);
    } else {
        ion = alloc_transient_weight(rt, payload, mmap);
    }
    uint16_t* mapped_dst = (mmap && ion->map())
                               ? reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(ion->map()) + arena_off)
                               : nullptr;
    std::vector<uint16_t> tmp_packed;
    uint16_t* dst = mapped_dst;
    if (!dst) {
        tmp_packed.assign(elems, 0u);
        dst = tmp_packed.data();
    } else if (out_oc_pad > OC || out_k_pad > k_raw) {
        std::memset(dst, 0, payload);
    }

    if (w->type == GGML_TYPE_F16 && ggml_is_contiguous(w)) {
        const size_t src_bytes = static_cast<size_t>(OC) * k_raw * sizeof(uint16_t);
        const uint8_t* ro = try_map_contiguous_ro(w, src_bytes, mmap);
        std::vector<uint8_t> raw_owned;
        const uint16_t* src = nullptr;
        if (ro) {
            src = reinterpret_cast<const uint16_t*>(ro);
        } else {
            raw_owned = fetch_tensor_bytes(w);
            src = reinterpret_cast<const uint16_t*>(raw_owned.data() + total_view_offset(w));
        }
        g_thread_pool().parallel_for(OC, 4u, [&](size_t oc_b, size_t oc_e) {
            for (size_t oc = oc_b; oc < oc_e; ++oc) {
                uint16_t* dst_row = dst + oc * out_k_pad;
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
    } else if (w->type == GGML_TYPE_BF16 && ggml_is_contiguous(w)) {
        const size_t src_bytes = static_cast<size_t>(OC) * k_raw * sizeof(uint16_t);
        const uint8_t* ro = try_map_contiguous_ro(w, src_bytes, mmap);
        std::vector<uint8_t> raw_owned;
        const uint16_t* src = nullptr;
        if (ro) {
            src = reinterpret_cast<const uint16_t*>(ro);
        } else {
            raw_owned = fetch_tensor_bytes(w);
            src = reinterpret_cast<const uint16_t*>(raw_owned.data() + total_view_offset(w));
        }
        g_thread_pool().parallel_for(OC, 4u, [&](size_t oc_b, size_t oc_e) {
            for (size_t oc = oc_b; oc < oc_e; ++oc) {
                uint16_t* dst_row = dst + oc * out_k_pad;
                for (uint32_t ic = 0; ic < IC; ++ic) {
                    for (uint32_t ky = 0; ky < KH; ++ky) {
                        for (uint32_t kx = 0; kx < KW; ++kx) {
                            const size_t sidx = (((oc * IC + ic) * KH + ky) * KW + kx);
                            const size_t didx = (static_cast<size_t>(ky) * KW + kx) * IC + ic;
                            dst_row[didx] = src[sidx];
                        }
                    }
                }
            }
        });
    } else if (w->type == GGML_TYPE_F32 && ggml_is_contiguous(w)) {
        const size_t src_bytes = static_cast<size_t>(OC) * k_raw * sizeof(float);
        const uint8_t* ro = try_map_contiguous_ro(w, src_bytes, mmap);
        std::vector<uint8_t> raw_owned;
        const float* src = nullptr;
        if (ro) {
            src = reinterpret_cast<const float*>(ro);
        } else {
            raw_owned = fetch_tensor_bytes(w);
            src = reinterpret_cast<const float*>(raw_owned.data() + total_view_offset(w));
        }
        g_thread_pool().parallel_for(OC, 4u, [&](size_t oc_b, size_t oc_e) {
            for (size_t oc = oc_b; oc < oc_e; ++oc) {
                uint16_t* dst_row = dst + oc * out_k_pad;
                for (uint32_t ic = 0; ic < IC; ++ic) {
                    for (uint32_t ky = 0; ky < KH; ++ky) {
                        for (uint32_t kx = 0; kx < KW; ++kx) {
                            const size_t sidx = (((oc * IC + ic) * KH + ky) * KW + kx);
                            const size_t didx = (static_cast<size_t>(ky) * KW + kx) * IC + ic;
                            dst_row[didx] = f32_to_bf16(src[sidx]);
                        }
                    }
                }
            }
        });
    } else {
        auto w_f32 = fetch_tensor_as_f32_flat(w);
        std::vector<uint16_t> packed;
        repack_conv2d_weight_f32_to_bf16(w_f32.data(), KW, KH, IC, OC, out_k_pad, out_oc_pad, packed);
        std::memcpy(dst, packed.data(), payload);
    }

    if (mapped_dst) {
        ion->flush(static_cast<size_t>(arena_off), payload);
    } else {
        ion->upload(tmp_packed.data(), payload, static_cast<size_t>(arena_off));
    }
    const size_t aligned = align_up_sz(payload, 256u);
    if (cacheable) {
        insert_cached_weight(k, ion, arena_off, w_buf, out_oc_pad, out_k_pad, aligned, max_budget);
    }
    if (profile_enabled) {
        prof.weight_pack_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    return CachedWeight{std::move(ion), arena_off, w_buf, out_oc_pad, out_k_pad, aligned, {}};
}

SdRuntimeState::CachedWeight
SdRuntimeState::get_or_pack_conv3d_weight(BareRuntime& rt, const ggml_tensor* w, uint32_t IC,
                                          uint32_t OC, uint32_t KD, uint32_t KH, uint32_t KW,
                                          bool mmap, uint32_t& out_oc_pad, uint32_t& out_k_pad) {
    const ggml_tensor* w_base = root_base_tensor(w);
    ggml_backend_buffer_t w_buf = w_base ? w_base->buffer : w->buffer;
    const bool cacheable = is_static_weight_tensor(w);
    uint64_t k = 0;
    if (cacheable) {
        k = hash_mix(tensor_static_key(w),
                     (static_cast<uint64_t>(OC) << 32) | (static_cast<uint64_t>(IC) << 16) |
                     (static_cast<uint64_t>(KD) << 8) | (KH << 4) | KW);
        k = hash_mix(k, 0xC03D3D01ULL);
        if (auto hit = find_cached_weight(k); hit.ion) {
            stats.weight_cache_hits++;
            out_oc_pad = hit.oc_pad;
            out_k_pad = hit.k_pad;
            return hit;
        }
    }
    stats.weight_cache_misses++;
    const auto t0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const uint32_t k_raw = KH * KW * IC;
    out_k_pad = align_up_u32(k_raw, 16u);
    out_oc_pad = align_up_u32(OC, 16u);

    uint64_t free_b = 0, total_b = 0;
    uint64_t max_budget = kMaxSdWeightBytes;
    if (rt.query_ion_memory(free_b, total_b) && total_b >= (24ULL << 30)) max_budget = 8ULL << 30;

    // Pack KD independent 256B-aligned 2D conv weight slices [OC_pad, K_pad] BF16.
    const size_t slice_bytes = align_up_sz(static_cast<size_t>(out_oc_pad) * out_k_pad * sizeof(uint16_t), 256u);
    const size_t slice_elems = slice_bytes / sizeof(uint16_t);
    const size_t total_bytes = static_cast<size_t>(KD) * slice_bytes;
    std::shared_ptr<IonBuffer> ion;
    uint64_t arena_off = 0ULL;
    if (cacheable) {
        std::tie(ion, arena_off) = alloc_weight_slice(rt, w_buf, total_bytes, mmap, max_budget);
    } else {
        ion = alloc_transient_weight(rt, total_bytes, mmap);
    }
    uint16_t* mapped_dst = (mmap && ion->map())
                               ? reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(ion->map()) + arena_off)
                               : nullptr;
    std::vector<uint16_t> tmp_packed;
    uint16_t* dst = mapped_dst;
    if (!dst) {
        tmp_packed.assign(static_cast<size_t>(KD) * slice_elems, 0u);
        dst = tmp_packed.data();
    } else {
        std::memset(dst, 0, total_bytes);
    }

    auto pack_loop = [&](auto read_bf16_at) {
        g_thread_pool().parallel_for(OC, 4u, [&](size_t oc_b, size_t oc_e) {
            for (size_t oc = oc_b; oc < oc_e; ++oc) {
                for (uint32_t ic = 0; ic < IC; ++ic) {
                    for (uint32_t kd = 0; kd < KD; ++kd) {
                        uint16_t* dst_row = dst + static_cast<size_t>(kd) * slice_elems + oc * out_k_pad;
                        for (uint32_t ky = 0; ky < KH; ++ky) {
                            for (uint32_t kx = 0; kx < KW; ++kx) {
                                const size_t sidx = ((((oc * IC + ic) * KD + kd) * KH + ky) * KW + kx);
                                const size_t didx = (static_cast<size_t>(ky) * KW + kx) * IC + ic;
                                dst_row[didx] = read_bf16_at(sidx);
                            }
                        }
                    }
                }
            }
        });
    };

    const size_t total_src_elems = static_cast<size_t>(OC) * IC * KD * KH * KW;
    if (w->type == GGML_TYPE_F16 && ggml_is_contiguous(w)) {
        const size_t src_bytes = total_src_elems * sizeof(uint16_t);
        const uint8_t* ro = try_map_contiguous_ro(w, src_bytes, mmap);
        std::vector<uint8_t> raw_owned;
        const uint16_t* src = ro ? reinterpret_cast<const uint16_t*>(ro) : nullptr;
        if (!src) {
            raw_owned = fetch_tensor_bytes(w);
            src = reinterpret_cast<const uint16_t*>(raw_owned.data() + total_view_offset(w));
        }
        pack_loop([&](size_t sidx) { return f32_to_bf16(f16_to_f32(src[sidx])); });
    } else if (w->type == GGML_TYPE_BF16 && ggml_is_contiguous(w)) {
        const size_t src_bytes = total_src_elems * sizeof(uint16_t);
        const uint8_t* ro = try_map_contiguous_ro(w, src_bytes, mmap);
        std::vector<uint8_t> raw_owned;
        const uint16_t* src = ro ? reinterpret_cast<const uint16_t*>(ro) : nullptr;
        if (!src) {
            raw_owned = fetch_tensor_bytes(w);
            src = reinterpret_cast<const uint16_t*>(raw_owned.data() + total_view_offset(w));
        }
        pack_loop([&](size_t sidx) { return src[sidx]; });
    } else {
        auto w_f32 = fetch_tensor_as_f32_flat(w);
        pack_loop([&](size_t sidx) { return f32_to_bf16(w_f32[sidx]); });
    }

    if (mapped_dst) {
        ion->flush(static_cast<size_t>(arena_off), total_bytes);
    } else {
        ion->upload(tmp_packed.data(), total_bytes, static_cast<size_t>(arena_off));
    }
    const size_t aligned = align_up_sz(total_bytes, 256u);
    if (cacheable) {
        insert_cached_weight(k, ion, arena_off, w_buf, out_oc_pad, out_k_pad, aligned, max_budget);
    }
    if (profile_enabled) {
        prof.weight_pack_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    return CachedWeight{std::move(ion), arena_off, w_buf, out_oc_pad, out_k_pad, aligned, {}};
}

SdRuntimeState::CachedWeight
SdRuntimeState::get_or_pack_conv_transpose_1d_weight(BareRuntime& rt, const ggml_tensor* w,
                                                     uint32_t K, uint32_t OC, uint32_t IC,
                                                     uint32_t stride, bool mmap,
                                                     uint32_t& out_oc_total_pad, uint32_t& out_k_pad,
                                                     bool ic_koc_layout) {
    const uint32_t M_sub = (K + stride - 1u) / stride;
    out_oc_total_pad = align_up_u32(OC * stride, 16u);
    out_k_pad = align_up_u32(M_sub * IC, 16u);
    const ggml_tensor* w_base = root_base_tensor(w);
    ggml_backend_buffer_t w_buf = w_base ? w_base->buffer : w->buffer;
    const bool cacheable = is_static_weight_tensor(w);
    uint64_t k = 0;
    if (cacheable) {
        k = hash_mix(tensor_static_key(w), ic_koc_layout ? 0xC71D0002ULL : 0xC71D0001ULL);
        k = hash_mix(k, (static_cast<uint64_t>(OC) << 32) | (static_cast<uint64_t>(IC) << 16) | (K << 4) | stride);
        if (auto cw = find_cached_weight(k); cw.ion) {
            stats.weight_cache_hits++;
            return cw;
        }
    }
    stats.weight_cache_misses++;
    const auto t0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const size_t elems = static_cast<size_t>(out_oc_total_pad) * out_k_pad;
    const size_t payload = elems * sizeof(uint16_t);
    std::shared_ptr<IonBuffer> ion;
    uint64_t arena_off = 0ULL;
    if (cacheable) {
        std::tie(ion, arena_off) = alloc_weight_slice(rt, w_buf, payload, mmap, kMaxSdWeightBytes);
    } else {
        ion = alloc_transient_weight(rt, payload, mmap);
    }
    uint16_t* mapped_dst = (mmap && ion->map())
                               ? reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(ion->map()) + arena_off)
                               : nullptr;
    std::vector<uint16_t> tmp_packed;
    uint16_t* dst = mapped_dst;
    if (!dst) {
        tmp_packed.assign(elems, 0u);
        dst = tmp_packed.data();
    } else {
        std::memset(dst, 0, payload);
    }

    if (w->type == GGML_TYPE_F32 && ggml_is_contiguous(w)) {
        const size_t src_bytes = static_cast<size_t>(IC) * OC * K * sizeof(float);
        const uint8_t* ro = try_map_contiguous_ro(w, src_bytes, mmap);
        std::vector<uint8_t> raw_owned;
        const float* src = nullptr;
        if (ro) {
            src = reinterpret_cast<const float*>(ro);
        } else {
            raw_owned = fetch_tensor_bytes(w);
            src = reinterpret_cast<const float*>(raw_owned.data() + total_view_offset(w));
        }
        g_thread_pool().parallel_for(OC, 4u, [&](size_t co_b, size_t co_e) {
            for (size_t co = co_b; co < co_e; ++co) {
                for (uint32_t r = 0; r < stride; ++r) {
                    uint16_t* dst_row = dst + (co * stride + r) * out_k_pad;
                    for (uint32_t m = 0; m < M_sub; ++m) {
                        const uint32_t k_idx = r + m * stride;
                        if (k_idx >= K) continue;
                        for (uint32_t ci = 0; ci < IC; ++ci) {
                            const size_t src_i = ic_koc_layout
                                                     ? ((co * K + k_idx) * IC + ci)
                                                     : ((static_cast<size_t>(ci) * OC + co) * K + k_idx);
                            dst_row[m * IC + ci] = f32_to_bf16(src[src_i]);
                        }
                    }
                }
            }
        });
    } else {
        auto w_f32 = fetch_tensor_as_f32_flat(w);
        if (ic_koc_layout) {
            for (size_t co = 0; co < OC; ++co) {
                for (uint32_t r = 0; r < stride; ++r) {
                    uint16_t* dst_row = dst + (co * stride + r) * out_k_pad;
                    for (uint32_t m = 0; m < M_sub; ++m) {
                        const uint32_t k_idx = r + m * stride;
                        if (k_idx >= K) continue;
                        for (uint32_t ci = 0; ci < IC; ++ci) {
                            dst_row[m * IC + ci] = f32_to_bf16(w_f32[(co * K + k_idx) * IC + ci]);
                        }
                    }
                }
            }
        } else {
            std::vector<uint16_t> w_bf16;
            repack_conv_transpose_1d_weight_f32_to_bf16(w_f32.data(), K, OC, IC, stride,
                                                        out_k_pad, out_oc_total_pad, w_bf16);
            std::memcpy(dst, w_bf16.data(), payload);
        }
    }

    if (mapped_dst) {
        ion->flush(static_cast<size_t>(arena_off), payload);
    } else {
        ion->upload(tmp_packed.data(), payload, static_cast<size_t>(arena_off));
    }
    const size_t aligned = align_up_sz(payload, 256u);
    if (cacheable) {
        insert_cached_weight(k, ion, arena_off, w_buf, out_oc_total_pad, out_k_pad, aligned);
    }
    if (profile_enabled) {
        prof.weight_pack_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    return CachedWeight{std::move(ion), arena_off, w_buf, out_oc_total_pad, out_k_pad, aligned, {}};
}

SdRuntimeState::CachedWeight SdRuntimeState::get_or_pack_linear_bf16(BareRuntime& rt, const ggml_tensor* w,
                                                                     uint32_t N, uint32_t K, bool mmap,
                                                                     uint32_t& out_n_pad, uint32_t& out_k_pad) {
    const ggml_tensor* w_base = root_base_tensor(w);
    ggml_backend_buffer_t w_buf = (w_base && w_base->buffer) ? w_base->buffer : w->buffer;
    const bool cacheable = is_static_weight_tensor(w);
    uint64_t k = 0;
    if (cacheable) {
        k = hash_mix(tensor_static_key(w),
                     (static_cast<uint64_t>(N) << 32) ^
                     (static_cast<uint64_t>(K) << 8) ^
                     static_cast<uint64_t>(w->type) ^ 0xBF161234ULL);
        if (auto hit = find_cached_weight(k); hit.ion) {
            stats.weight_cache_hits++;
            out_n_pad = hit.oc_pad;
            out_k_pad = hit.k_pad;
            return hit;
        }
    }
    stats.weight_cache_misses++;
    const auto t0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    out_n_pad = align_up_u32(N, 16u);
    out_k_pad = align_up_u32(K, 16u);

    uint64_t free_b = 0, total_b = 0;
    uint64_t max_budget = kMaxSdWeightBytes;
    if (rt.query_ion_memory(free_b, total_b) && total_b >= (24ULL << 30)) max_budget = 8ULL << 30;

    const size_t elems = static_cast<size_t>(out_n_pad) * out_k_pad;
    const size_t payload = elems * sizeof(uint16_t);
    std::shared_ptr<IonBuffer> ion;
    uint64_t arena_off = 0ULL;
    if (cacheable) {
        std::tie(ion, arena_off) = alloc_weight_slice(rt, w_buf, payload, mmap, max_budget);
    } else {
        ion = alloc_transient_weight(rt, payload, mmap);
    }
    uint16_t* mapped_dst = (mmap && ion->map())
                               ? reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(ion->map()) + arena_off)
                               : nullptr;
    std::vector<uint16_t> tmp_packed;
    uint16_t* dst = mapped_dst;
    if (!dst) {
        tmp_packed.assign(elems, 0u);
        dst = tmp_packed.data();
    }

    if (w->type == GGML_TYPE_F16 && ggml_is_contiguous(w)) {
        const size_t src_bytes = static_cast<size_t>(N) * K * sizeof(uint16_t);
        const uint8_t* ro = try_map_contiguous_ro(w, src_bytes, mmap);
        std::vector<uint8_t> raw_owned;
        const uint16_t* src = nullptr;
        if (ro) {
            src = reinterpret_cast<const uint16_t*>(ro);
        } else {
            raw_owned = fetch_tensor_bytes(w);
            src = reinterpret_cast<const uint16_t*>(raw_owned.data() + total_view_offset(w));
        }
        const uint32_t k_pad_tail = out_k_pad - K;
        g_thread_pool().parallel_for(N, 16u, [&](size_t n_b, size_t n_e) {
            for (size_t n = n_b; n < n_e; ++n) {
                uint16_t* dr = dst + n * out_k_pad;
                detail::round_half_weights(src + n * K, dr, K);
                if (k_pad_tail > 0) std::memset(dr + K, 0, k_pad_tail * sizeof(uint16_t));
            }
        });
        if (out_n_pad > N) {
            std::memset(dst + static_cast<size_t>(N) * out_k_pad, 0,
                        static_cast<size_t>(out_n_pad - N) * out_k_pad * sizeof(uint16_t));
        }
    } else if (w->type == GGML_TYPE_BF16 && ggml_is_contiguous(w)) {
        const size_t src_bytes = static_cast<size_t>(N) * K * sizeof(uint16_t);
        const uint8_t* ro = try_map_contiguous_ro(w, src_bytes, mmap);
        std::vector<uint8_t> raw_owned;
        const uint16_t* src = nullptr;
        if (ro) {
            src = reinterpret_cast<const uint16_t*>(ro);
        } else {
            raw_owned = fetch_tensor_bytes(w);
            src = reinterpret_cast<const uint16_t*>(raw_owned.data() + total_view_offset(w));
        }
        const uint32_t k_pad_tail = out_k_pad - K;
        g_thread_pool().parallel_for(N, 16u, [&](size_t n_b, size_t n_e) {
            for (size_t n = n_b; n < n_e; ++n) {
                uint16_t* dr = dst + n * out_k_pad;
                std::memcpy(dr, src + n * K, static_cast<size_t>(K) * sizeof(uint16_t));
                if (k_pad_tail > 0) std::memset(dr + K, 0, k_pad_tail * sizeof(uint16_t));
            }
        });
        if (out_n_pad > N) {
            std::memset(dst + static_cast<size_t>(N) * out_k_pad, 0,
                        static_cast<size_t>(out_n_pad - N) * out_k_pad * sizeof(uint16_t));
        }
    } else if (w->type == GGML_TYPE_F32 && ggml_is_contiguous(w)) {
        const size_t src_bytes = static_cast<size_t>(N) * K * sizeof(float);
        const uint8_t* ro = try_map_contiguous_ro(w, src_bytes, mmap);
        std::vector<float> f32_owned;
        const float* src = nullptr;
        if (ro) {
            src = reinterpret_cast<const float*>(ro);
        } else {
            f32_owned = fetch_tensor_as_f32_flat(w);
            src = f32_owned.data();
        }
        const uint32_t k_pad_tail = out_k_pad - K;
        g_thread_pool().parallel_for(N, 16u, [&](size_t n_b, size_t n_e) {
            for (size_t n = n_b; n < n_e; ++n) {
                uint16_t* dr = dst + n * out_k_pad;
                f32_to_bf16_vec(src + n * K, dr, K);
                if (k_pad_tail > 0) std::memset(dr + K, 0, k_pad_tail * sizeof(uint16_t));
            }
        });
        if (out_n_pad > N) {
            std::memset(dst + static_cast<size_t>(N) * out_k_pad, 0,
                        static_cast<size_t>(out_n_pad - N) * out_k_pad * sizeof(uint16_t));
        }
    } else {
        auto w_f32 = fetch_tensor_as_f32_flat(w);
        const uint32_t k_pad_tail = out_k_pad - K;
        g_thread_pool().parallel_for(N, 16u, [&](size_t n_b, size_t n_e) {
            for (size_t n = n_b; n < n_e; ++n) {
                uint16_t* dr = dst + n * out_k_pad;
                f32_to_bf16_vec(w_f32.data() + n * K, dr, K);
                if (k_pad_tail > 0) std::memset(dr + K, 0, k_pad_tail * sizeof(uint16_t));
            }
        });
        if (out_n_pad > N) {
            std::memset(dst + static_cast<size_t>(N) * out_k_pad, 0,
                        static_cast<size_t>(out_n_pad - N) * out_k_pad * sizeof(uint16_t));
        }
    }

    if (mapped_dst) {
        ion->flush(static_cast<size_t>(arena_off), payload);
    } else {
        ion->upload(tmp_packed.data(), payload, static_cast<size_t>(arena_off));
    }
    const size_t aligned = align_up_sz(payload, 256u);
    if (cacheable) {
        insert_cached_weight(k, ion, arena_off, w_buf, out_n_pad, out_k_pad, aligned, max_budget);
    }
    if (profile_enabled) {
        prof.weight_pack_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    return CachedWeight{std::move(ion), arena_off, w_buf, out_n_pad, out_k_pad, aligned, {}};
}

SdRuntimeState::LinearBf16Binding SdRuntimeState::bind_or_pack_linear_bf16(
    BareRuntime& rt, const ggml_tensor* w, uint32_t N, uint32_t K, bool mmap) {
    LinearBf16Binding b;
    const ggml_tensor* w_base = w;
    while (w_base && w_base->view_src) w_base = w_base->view_src;
    ggml_backend_buffer_t w_buf = (w_base && w_base->buffer) ? w_base->buffer : (w ? w->buffer : nullptr);
    if (w && w->type == GGML_TYPE_BF16 && ggml_is_contiguous(w) &&
        (K % 16u) == 0 && (N % 16u) == 0 &&
        w_buf && !ggml_backend_buffer_is_host(w_buf)) {
        if (auto* wb = find_buffer(w_buf); wb && wb->ion.valid()) {
            const uint64_t w_off = wb->offset_of(w);
            bool has_shadow = false;
            {
                std::lock_guard<std::mutex> lk(wb->mu);
                has_shadow = (wb->host_shadows.find(w_off) != wb->host_shadows.end());
            }
            if (!has_shadow) {
                const uint64_t raw_addr = wb->base_addr + w_off;
                b.base_addr = raw_addr & ~255ULL;
                b.rem_bytes = raw_addr & 255ULL;
                b.n_pad = N;
                b.k_pad = K;
                return b;
            }
        }
    }
    auto cw = get_or_pack_linear_bf16(rt, w, N, K, mmap, b.n_pad, b.k_pad);
    b.owned = std::move(cw.ion);
    if (b.owned) {
        b.base_addr = b.owned->device_addr() + cw.arena_off;
        b.rem_bytes = 0ULL;
    }
    return b;
}

SdRuntimeState::LinearDq2Binding SdRuntimeState::bind_or_pack_linear_dq2(
    BareRuntime& rt, const ggml_tensor* w, bool mmap) {
    LinearDq2Binding b;
    if (!w || !w->buffer || !is_repackable_weight(w) || w->ne[2] != 1 || w->ne[3] != 1 ||
        !ggml_is_contiguous(w)) {
        return b;
    }
    const uint32_t K = static_cast<uint32_t>(w->ne[0]);
    const uint32_t N = static_cast<uint32_t>(w->ne[1]);
    if (K == 0 || N == 0) return b;

    if (auto* wbuf = find_buffer(w->buffer)) {
        std::lock_guard<std::mutex> lk(wbuf->mu);
        auto it = wbuf->repacked_map.find(wbuf->offset_of(w));
        if (it != wbuf->repacked_map.end()) {
            const auto& rm = it->second;
            if ((K % rm.group_size) != 0) return b;
            if ((rm.weight_bits == 5u || rm.weight_bits == 6u) && (K % 256u) != 0) return b;
            b.w_base = wbuf->base_addr + (rm.w_offset & ~255ULL);
            b.w_rem = rm.w_offset & 255ULL;
            b.q_base = wbuf->base_addr + (rm.q_offset & ~255ULL);
            b.q_rem = rm.q_offset & 255ULL;
            b.weight_bits = rm.weight_bits;
            b.group_size = rm.group_size;
            b.sym_zp_bf16 = rm.sym_zp_bf16;
            return b;
        }
    }

    // Lazy lossless DQ2 repack for USAGE_ANY quantized weight buffers (e.g. audio.cpp / whisper.cpp).
    if (!is_static_weight_tensor(w)) return b;
    GgmlType gt{};
    if (!map_ggml_quant_type(w->type, gt)) return b;

    const ggml_tensor* w_base = root_base_tensor(w);
    ggml_backend_buffer_t w_buf = w_base ? w_base->buffer : w->buffer;
    const uint64_t key = hash_mix(tensor_static_key(w),
                                  (static_cast<uint64_t>(N) << 32) | K | 0xD0200001ULL);
    {
        std::lock_guard<std::mutex> lock(weight_mutex);
        auto it = dq2_weight_cache.find(key);
        if (it != dq2_weight_cache.end() && it->second.ion) {
            stats.weight_cache_hits++;
            const auto& e = it->second;
            b.owned = e.ion;
            b.w_base = e.ion->device_addr() + e.w_arena_off;
            b.w_rem = 0ULL;
            b.q_base = e.ion->device_addr() + e.q_arena_off;
            b.q_rem = 0ULL;
            b.weight_bits = e.weight_bits;
            b.group_size = e.group_size;
            b.sym_zp_bf16 = e.sym_zp_bf16;
            return b;
        }
    }

    stats.weight_cache_misses++;
    const auto t0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const size_t raw_bytes = ggml_nbytes(w);
    const uint8_t* ro = try_map_contiguous_ro(w, raw_bytes, mmap);
    std::vector<uint8_t> raw_owned;
    const uint8_t* raw_ptr = ro;
    if (!raw_ptr) {
        raw_owned = fetch_tensor_bytes(w);
        const size_t voff = static_cast<size_t>(total_view_offset(w));
        if (voff + raw_bytes > raw_owned.size()) return b;
        raw_ptr = raw_owned.data() + voff;
    }

    GgufTensorInfo info;
    info.name = w->name;
    info.ndim = 2;
    info.gguf_dims = {K, N};
    info.shape = {N, K};
    info.type = gt;
    info.nbytes = raw_bytes;
    info.data = raw_ptr;
    RepackOptions ropts;
    ropts.compact_sym_scale = true;
    Dq2PackedWeight packed = repack_tensor_to_dq2_parallel(info, static_cast<int>(detail::WorkerPool::host_workers()), ropts);
    if ((K % packed.group_size) != 0) return b;
    if ((packed.weight_bits == 5u || packed.weight_bits == 6u) && (K % 256u) != 0) return b;

    const size_t w_sz = packed.weights.size();
    const size_t q_sz = packed.has_sym_scale_2b()
                            ? (packed.scale_bf16.size() * sizeof(uint16_t))
                            : (packed.scale_zp.size() * sizeof(uint32_t));
    const size_t w_aligned = align_up_sz(w_sz, 256u);
    const size_t total_payload = w_aligned + align_up_sz(q_sz, 256u);

    uint64_t free_b = 0, total_b = 0;
    uint64_t max_budget = kMaxSdWeightBytes;
    if (rt.query_ion_memory(free_b, total_b) && total_b >= (24ULL << 30)) max_budget = 8ULL << 30;

    auto [ion, arena_off] = alloc_weight_slice(rt, w_buf, total_payload, mmap, max_budget);
    const uint64_t w_off = arena_off;
    const uint64_t q_off = arena_off + w_aligned;
    uint8_t* mapped = (mmap && ion->map()) ? static_cast<uint8_t*>(ion->map()) : nullptr;
    if (mapped) {
        std::memcpy(mapped + w_off, packed.weights.data(), w_sz);
        if (packed.has_sym_scale_2b()) {
            std::memcpy(mapped + q_off, packed.scale_bf16.data(), q_sz);
        } else {
            std::memcpy(mapped + q_off, packed.scale_zp.data(), q_sz);
        }
        ion->flush(static_cast<size_t>(arena_off), total_payload);
    } else {
        ion->upload(packed.weights.data(), w_sz, static_cast<size_t>(w_off));
        if (packed.has_sym_scale_2b()) {
            ion->upload(packed.scale_bf16.data(), q_sz, static_cast<size_t>(q_off));
        } else {
            ion->upload(packed.scale_zp.data(), q_sz, static_cast<size_t>(q_off));
        }
    }

    {
        std::lock_guard<std::mutex> lock(weight_mutex);
        dq2_weight_cache.emplace(key, CachedDq2Weight{
            ion, w_off, q_off, w_buf, packed.weight_bits, packed.group_size, packed.sym_zp_bf16, total_payload
        });
        weight_cache_bytes += total_payload;
    }
    if (profile_enabled) {
        prof.weight_pack_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }

    b.owned = std::move(ion);
    b.w_base = b.owned->device_addr() + w_off;
    b.w_rem = 0ULL;
    b.q_base = b.owned->device_addr() + q_off;
    b.q_rem = 0ULL;
    b.weight_bits = packed.weight_bits;
    b.group_size = packed.group_size;
    b.sym_zp_bf16 = packed.sym_zp_bf16;
    return b;
}

uint64_t SdRuntimeState::alloc_static_f32(BareRuntime& rt, size_t bytes, bool mmap) {
    const size_t aligned = align_up_sz(std::max<size_t>(bytes, 256u), 256u);
    if (!static_f32_ion.valid() || static_f32_cursor + aligned > static_f32_ion.size()) {
        rt.sync_if_inflight();
        const size_t cur_sz = static_f32_ion.valid() ? static_f32_ion.size() : 0u;
        const size_t want = std::max<size_t>({kInitialStaticF32Bytes, cur_sz * 2u,
                                              static_cast<size_t>(static_f32_cursor) + aligned + (4ULL << 20)});
        IonBuffer next = rt.alloc_ion(align_up_sz(want, 4096u));
        if (mmap) next.map();
        if (static_f32_ion.valid() && static_f32_cursor > 0) {
            next.copy_from(static_f32_ion, 0, 0, static_cast<size_t>(static_f32_cursor));
        }
        static_f32_ion = std::move(next);
    }
    const uint64_t off = static_f32_cursor;
    static_f32_cursor += aligned;
    return off;
}

void SdRuntimeState::register_static_f32_owner(ggml_backend_buffer_t buf) {
    if (!buf) return;
    if (std::find(static_f32_owners.begin(), static_f32_owners.end(), buf) == static_f32_owners.end()) {
        static_f32_owners.push_back(buf);
    }
}

bool SdRuntimeState::get_or_stage_static_f32_slab(BareRuntime& rt, uint64_t domain_key,
                                                  const std::vector<const ggml_tensor*>& tensors,
                                                  const std::function<std::vector<float>()>& build_fn,
                                                  bool mmap, uint64_t& out_dev_addr) {
    std::vector<ggml_backend_buffer_t> owners;
    owners.reserve(tensors.size());
    uint64_t key = domain_key;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const ggml_tensor* t = tensors[i];
        if (!t) {
            key = hash_mix(key, 0xA5A5A5A500000000ULL | static_cast<uint64_t>(i));
            continue;
        }
        if (!is_static_weight_tensor(t)) return false;
        const ggml_tensor* base = root_base_tensor(t);
        ggml_backend_buffer_t buf = base ? base->buffer : nullptr;
        if (!buf) return false;
        if (std::find(owners.begin(), owners.end(), buf) == owners.end()) {
            owners.push_back(buf);
        }
        key = hash_mix(key, tensor_static_key(t));
    }
    std::lock_guard<std::mutex> lock(weight_mutex);
    auto it = static_f32_cache.find(key);
    if (it != static_f32_cache.end()) {
        out_dev_addr = static_f32_ion.device_addr() + it->second;
        return true;
    }
    auto v = build_fn();
    if (v.empty()) return false;
    const uint64_t off = alloc_static_f32(rt, v.size() * sizeof(float), mmap);
    upload_f32_to_ion(static_f32_ion, off, v.data(), v.size(), mmap);
    static_f32_cache.emplace(key, off);
    for (ggml_backend_buffer_t ob : owners) {
        register_static_f32_owner(ob);
    }
    out_dev_addr = static_f32_ion.device_addr() + off;
    return true;
}

bool SdRuntimeState::get_or_stage_static_f32_vec(BareRuntime& rt, uint64_t key,
                                                ggml_backend_buffer_t owner_buf,
                                                const std::function<std::vector<float>()>& build_fn,
                                                bool mmap, uint64_t& out_dev_addr) {
    if (!owner_buf ||
        (owner_buf->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
         !(owner_buf->usage == GGML_BACKEND_BUFFER_USAGE_ANY && !ggml_backend_buffer_is_host(owner_buf)))) {
        return false;
    }
    key = hash_mix(key, sd_buffer_version_key(owner_buf));
    std::lock_guard<std::mutex> lock(weight_mutex);
    auto it = static_f32_cache.find(key);
    if (it != static_f32_cache.end()) {
        out_dev_addr = static_f32_ion.device_addr() + it->second;
        return true;
    }
    auto v = build_fn();
    if (v.empty()) return false;
    const uint64_t off = alloc_static_f32(rt, v.size() * sizeof(float), mmap);
    upload_f32_to_ion(static_f32_ion, off, v.data(), v.size(), mmap);
    static_f32_cache.emplace(key, off);
    register_static_f32_owner(owner_buf);
    out_dev_addr = static_f32_ion.device_addr() + off;
    return true;
}

bool SdRuntimeState::get_or_stage_static_f32(BareRuntime& rt, const ggml_tensor* t, size_t pad_elems,
                                             bool mmap, uint64_t& out_dev_addr) {
    if (!is_static_weight_tensor(t)) return false;
    const uint64_t key = hash_mix(tensor_static_key(t), (static_cast<uint64_t>(pad_elems) << 8) | 0x57A1ULL);
    std::lock_guard<std::mutex> lock(weight_mutex);
    auto it = static_f32_cache.find(key);
    if (it != static_f32_cache.end()) {
        out_dev_addr = static_f32_ion.device_addr() + it->second;
        return true;
    }
    auto v = fetch_tensor_as_f32_flat(t);
    if (pad_elems > v.size()) v.resize(pad_elems, 0.0f);
    const size_t n = pad_elems ? pad_elems : v.size();
    const uint64_t off = alloc_static_f32(rt, n * sizeof(float), mmap);
    upload_f32_to_ion(static_f32_ion, off, v.data(), n, mmap);
    static_f32_cache.emplace(key, off);
    register_static_f32_owner(root_base_tensor(t)->buffer);
    out_dev_addr = static_f32_ion.device_addr() + off;
    return true;
}

bool SdRuntimeState::get_or_stage_static_f32_pair(BareRuntime& rt, const ggml_tensor* t1, const ggml_tensor* t2,
                                                  size_t n1, size_t n2, float def1, float def2, bool mmap,
                                                  uint64_t& out_dev_addr, uint64_t& out_rel_off2) {
    if ((t1 && !is_static_weight_tensor(t1)) || (t2 && !is_static_weight_tensor(t2))) return false;
    uint32_t d1b = 0, d2b = 0;
    std::memcpy(&d1b, &def1, 4);
    std::memcpy(&d2b, &def2, 4);
    uint64_t key = hash_mix(tensor_static_key(t1), tensor_static_key(t2));
    key = hash_mix(key, (static_cast<uint64_t>(n1) << 32) | n2);
    key = hash_mix(key, ((static_cast<uint64_t>(d1b) << 32) | d2b) ^ 0x57A2ULL);
    out_rel_off2 = align_up_sz(n1 * sizeof(float), 256u);

    std::lock_guard<std::mutex> lock(weight_mutex);
    auto it = static_f32_cache.find(key);
    if (it != static_f32_cache.end()) {
        out_dev_addr = static_f32_ion.device_addr() + it->second;
        return true;
    }
    const size_t total = static_cast<size_t>(out_rel_off2) + align_up_sz(n2 * sizeof(float), 256u);
    const uint64_t off = alloc_static_f32(rt, total, mmap);
    auto v1 = t1 ? fetch_tensor_as_f32_flat(t1) : std::vector<float>(n1, def1);
    auto v2 = t2 ? fetch_tensor_as_f32_flat(t2) : std::vector<float>(n2, def2);
    if (v1.size() < n1) v1.resize(n1, def1);
    if (v2.size() < n2) v2.resize(n2, def2);
    stage_f32_to_ion(static_f32_ion, off, v1.data(), n1, mmap);
    stage_f32_to_ion(static_f32_ion, off + out_rel_off2, v2.data(), n2, mmap);
    if (mmap && static_f32_ion.is_mapped()) static_f32_ion.flush(static_cast<size_t>(off), total);
    static_f32_cache.emplace(key, off);
    if (t1) register_static_f32_owner(root_base_tensor(t1)->buffer);
    if (t2) register_static_f32_owner(root_base_tensor(t2)->buffer);
    out_dev_addr = static_f32_ion.device_addr() + off;
    return true;
}

bool SdRuntimeState::get_or_stage_static_f32_triple(BareRuntime& rt, const ggml_tensor* t1, const ggml_tensor* t2,
                                                    const ggml_tensor* t3, size_t n1, size_t n2, size_t n3, bool mmap,
                                                    uint64_t& out_dev_addr, uint64_t& out_rel_off2,
                                                    uint64_t& out_rel_off3) {
    if ((t1 && !is_static_weight_tensor(t1)) || (t2 && !is_static_weight_tensor(t2)) ||
        (t3 && !is_static_weight_tensor(t3))) {
        return false;
    }
    uint64_t key = hash_mix(tensor_static_key(t1), tensor_static_key(t2));
    key = hash_mix(key, tensor_static_key(t3));
    key = hash_mix(key, (static_cast<uint64_t>(n1) << 40) | (static_cast<uint64_t>(n2) << 20) | n3);
    key = hash_mix(key, 0x57A3ULL);
    out_rel_off2 = n1 ? align_up_sz(n1 * sizeof(float), 256u) : 0ULL;
    out_rel_off3 = out_rel_off2 + (n2 ? align_up_sz(n2 * sizeof(float), 256u) : 0ULL);

    std::lock_guard<std::mutex> lock(weight_mutex);
    auto it = static_f32_cache.find(key);
    if (it != static_f32_cache.end()) {
        out_dev_addr = static_f32_ion.device_addr() + it->second;
        return true;
    }
    const size_t total = static_cast<size_t>(out_rel_off3) + (n3 ? align_up_sz(n3 * sizeof(float), 256u) : 0u);
    if (total == 0) {
        out_dev_addr = 0;
        return true;
    }
    const uint64_t off = alloc_static_f32(rt, total, mmap);
    if (t1 && n1) {
        auto v = fetch_tensor_as_f32_flat(t1);
        if (v.size() < n1) v.resize(n1, 0.0f);
        stage_f32_to_ion(static_f32_ion, off, v.data(), n1, mmap);
        register_static_f32_owner(root_base_tensor(t1)->buffer);
    }
    if (t2 && n2) {
        auto v = fetch_tensor_as_f32_flat(t2);
        if (v.size() < n2) v.resize(n2, 0.0f);
        stage_f32_to_ion(static_f32_ion, off + out_rel_off2, v.data(), n2, mmap);
        register_static_f32_owner(root_base_tensor(t2)->buffer);
    }
    if (t3 && n3) {
        auto v = fetch_tensor_as_f32_flat(t3);
        if (v.size() < n3) v.resize(n3, 0.0f);
        stage_f32_to_ion(static_f32_ion, off + out_rel_off3, v.data(), n3, mmap);
        register_static_f32_owner(root_base_tensor(t3)->buffer);
    }
    if (mmap && static_f32_ion.is_mapped()) static_f32_ion.flush(static_cast<size_t>(off), total);
    static_f32_cache.emplace(key, off);
    out_dev_addr = static_f32_ion.device_addr() + off;
    return true;
}

uint64_t SdRuntimeState::get_or_stage_tail_mask(BareRuntime& rt, uint32_t b_kv, uint32_t tail_valid, bool mmap) {
    const uint64_t key = 0x7A11000000000000ULL | (static_cast<uint64_t>(b_kv) << 16) | tail_valid;
    std::lock_guard<std::mutex> lock(weight_mutex);
    auto it = static_f32_cache.find(key);
    if (it != static_f32_cache.end()) {
        return static_f32_ion.device_addr() + it->second;
    }
    std::vector<float> mask(b_kv, 0.0f);
    for (uint32_t c = tail_valid; c < b_kv; ++c) mask[c] = -1e9f;
    const uint64_t off = alloc_static_f32(rt, mask.size() * sizeof(float), mmap);
    upload_f32_to_ion(static_f32_ion, off, mask.data(), mask.size(), mmap);
    static_f32_cache.emplace(key, off);
    return static_f32_ion.device_addr() + off;
}

bool SdRuntimeState::get_or_stage_pe_persistent(BareRuntime& rt, const ggml_tensor* pe_leaf, uint32_t tok_off,
                                                uint32_t S, uint32_t half_d, bool mmap, uint64_t& out_cos_dev_addr) {
    if (!pe_leaf || S == 0 || half_d == 0) return false;
    const size_t tok_floats = static_cast<size_t>(4u) * half_d;
    const size_t start = static_cast<size_t>(tok_off) * tok_floats;
    const size_t need = static_cast<size_t>(S) * tok_floats;
    const size_t total_elems = static_cast<size_t>(ggml_nelements(pe_leaf));
    if (start + need > total_elems) return false;

    const ggml_tensor* base = root_base_tensor(pe_leaf);
    ggml_backend_buffer_t buf = base ? base->buffer : nullptr;
    uint64_t src_off = total_view_offset(pe_leaf);
    if (buf && !ggml_backend_buffer_is_host(buf)) {
        if (auto* bctx = find_buffer(buf)) src_off += bctx->offset_of(base);
    } else {
        src_off = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pe_leaf->data));
    }

    // Fast direct read-only fingerprint of the active PE slice (avoids full vector copy on cache hit!)
    std::vector<float> pe_owned;
    const float* pe_ptr = nullptr;
    if (pe_leaf->type == GGML_TYPE_F32 && ggml_is_contiguous(pe_leaf)) {
        const uint8_t* ro = try_map_contiguous_ro(pe_leaf, (start + need) * sizeof(float), mmap);
        if (ro) pe_ptr = reinterpret_cast<const float*>(ro) + start;
    }
    if (!pe_ptr) {
        pe_owned = fetch_tensor_as_f32_flat(pe_leaf);
        if (start + need > pe_owned.size()) return false;
        pe_ptr = pe_owned.data() + start;
    }

    const uint64_t fp = sample_f32_fingerprint(pe_ptr, need);
    {
        std::lock_guard<std::mutex> lock(weight_mutex);
        for (const auto& e : persistent_pe_cache) {
            if (e.buf == buf && e.src_off == src_off && e.tok_off == tok_off &&
                e.S == S && e.half_d == half_d && e.fingerprint == fp) {
                out_cos_dev_addr = pe_ion.device_addr() + e.pe_ion_off;
                return true;
            }
        }
    }

    const auto t0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // Sanity-check rotation matrix symmetry [[cos, -sin], [sin, cos]] on sample entry
    if (std::fabs(pe_ptr[0] - pe_ptr[3]) > 1e-3f || std::fabs(pe_ptr[1] + pe_ptr[2]) > 1e-3f) return false;

    std::vector<float> cos_v, sin_v;
    extract_sd_pe_cos_sin(pe_ptr, S, half_d, cos_v, sin_v);
    const size_t table_bytes = align_up_sz(cos_v.size() * sizeof(float), 256u);
    const size_t need_bytes = table_bytes * 2u;

    std::lock_guard<std::mutex> lock(weight_mutex);
    if (!pe_ion.valid() || pe_ion_cursor + need_bytes > pe_ion.size()) {
        rt.sync_if_inflight();
        if (!pe_ion.valid() || need_bytes > pe_ion.size()) {
            const size_t alloc_sz = align_up_sz(std::max(kInitialPeIonBytes, need_bytes * 2u), 4096u);
            pe_ion = rt.alloc_ion(alloc_sz);
            if (mmap) pe_ion.map();
        }
        pe_ion_cursor = 0;
        persistent_pe_cache.clear();
    }
    const uint64_t off = pe_ion_cursor;
    pe_ion_cursor += need_bytes;
    stage_f32_to_ion(pe_ion, off, cos_v.data(), cos_v.size(), mmap);
    stage_f32_to_ion(pe_ion, off + table_bytes, sin_v.data(), sin_v.size(), mmap);
    if (mmap && pe_ion.is_mapped()) pe_ion.flush(static_cast<size_t>(off), need_bytes);

    persistent_pe_cache.push_back(PersistentPeEntry{buf, src_off, tok_off, S, half_d, fp, off});
    if (profile_enabled) {
        prof.pe_stage_calls++;
        prof.pe_stage_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    out_cos_dev_addr = pe_ion.device_addr() + off;
    return true;
}

void SdRuntimeState::pack_linear_bf16_into(const ggml_tensor* w, uint32_t N, uint32_t K, bool mmap, uint16_t* dst) {
    const size_t total = static_cast<size_t>(N) * K;
    if (w->type == GGML_TYPE_BF16 && ggml_is_contiguous(w)) {
        if (const uint8_t* ro = try_map_contiguous_ro(w, total * sizeof(uint16_t), mmap)) {
            std::memcpy(dst, ro, total * sizeof(uint16_t));
            return;
        }
        auto raw = fetch_tensor_bytes(w);
        std::memcpy(dst, raw.data() + total_view_offset(w), total * sizeof(uint16_t));
        return;
    }
    if (w->type == GGML_TYPE_F16 && ggml_is_contiguous(w)) {
        const uint8_t* ro = try_map_contiguous_ro(w, total * sizeof(uint16_t), mmap);
        std::vector<uint8_t> raw_owned;
        const uint16_t* src = nullptr;
        if (ro) {
            src = reinterpret_cast<const uint16_t*>(ro);
        } else {
            raw_owned = fetch_tensor_bytes(w);
            src = reinterpret_cast<const uint16_t*>(raw_owned.data() + total_view_offset(w));
        }
        g_thread_pool().parallel_for(N, 32u, [&](size_t r0, size_t r1) {
            const size_t off = r0 * K;
            detail::round_half_weights(src + off, dst + off, (r1 - r0) * K);
        });
        return;
    }
    if (w->type == GGML_TYPE_F32 && ggml_is_contiguous(w)) {
        const uint8_t* ro = try_map_contiguous_ro(w, total * sizeof(float), mmap);
        std::vector<uint8_t> raw_owned;
        const float* src = nullptr;
        if (ro) {
            src = reinterpret_cast<const float*>(ro);
        } else {
            raw_owned = fetch_tensor_bytes(w);
            src = reinterpret_cast<const float*>(raw_owned.data() + total_view_offset(w));
        }
        f32_to_bf16_vec(src, dst, total);
        return;
    }
    auto f32 = fetch_tensor_as_f32_flat(w);
    f32_to_bf16_vec(f32.data(), dst, std::min(f32.size(), total));
}

void SdRuntimeState::pack_conv1d_bf16_into(const ggml_tensor* w, uint32_t IC, uint32_t OC, uint32_t K,
                                           bool mmap, uint16_t* dst) {
    const uint32_t k_raw = K * IC;
    const uint32_t k_pad = align_up_u32(k_raw, 16u);
    const uint32_t oc_pad = align_up_u32(OC, 16u);
    if (oc_pad > OC || k_pad > k_raw) {
        std::memset(dst, 0, static_cast<size_t>(oc_pad) * k_pad * sizeof(uint16_t));
    }
    auto f32 = fetch_tensor_as_f32_flat(w);
    (void)mmap;
    g_thread_pool().parallel_for(OC, 4u, [&](size_t oc_b, size_t oc_e) {
        for (size_t oc = oc_b; oc < oc_e; ++oc) {
            uint16_t* dst_row = dst + oc * k_pad;
            for (uint32_t ic = 0; ic < IC; ++ic) {
                for (uint32_t kx = 0; kx < K; ++kx) {
                    const size_t sidx = (oc * IC + ic) * K + kx;
                    const size_t didx = static_cast<size_t>(kx) * IC + ic;
                    dst_row[didx] = f32_to_bf16(f32[sidx]);
                }
            }
        }
    });
}

SdRuntimeState::CachedWeight SdRuntimeState::get_or_pack_bf16_slab(
    BareRuntime& rt, uint64_t domain_key, const std::vector<const ggml_tensor*>& weight_tensors,
    size_t total_bytes, bool mmap, const std::function<void(uint16_t*)>& fill_fn) {
    bool cacheable = !weight_tensors.empty();
    bool has_any_tensor = false;
    std::vector<ggml_backend_buffer_t> owners;
    owners.reserve(weight_tensors.size());
    uint64_t key = hash_mix(domain_key, static_cast<uint64_t>(total_bytes));
    for (size_t i = 0; i < weight_tensors.size(); ++i) {
        const ggml_tensor* wt = weight_tensors[i];
        if (!wt) {
            key = hash_mix(key, 0x5A5A5A5A00000000ULL | static_cast<uint64_t>(i));
            continue;
        }
        has_any_tensor = true;
        if (!is_static_weight_tensor(wt)) {
            cacheable = false;
            continue;
        }
        const ggml_tensor* wb = root_base_tensor(wt);
        ggml_backend_buffer_t buf = wb ? wb->buffer : nullptr;
        if (!buf) {
            cacheable = false;
            continue;
        }
        if (std::find(owners.begin(), owners.end(), buf) == owners.end()) {
            owners.push_back(buf);
        }
        key = hash_mix(key, tensor_static_key(wt));
    }
    if (!has_any_tensor || owners.empty()) cacheable = false;

    if (cacheable) {
        if (auto hit = find_cached_weight(key); hit.ion && hit.bytes >= total_bytes) {
            stats.weight_cache_hits++;
            return hit;
        }
    }
    stats.weight_cache_misses++;
    const auto t0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    uint64_t free_b = 0, total_b = 0;
    uint64_t max_budget = kMaxSdWeightBytes;
    if (rt.query_ion_memory(free_b, total_b) && total_b >= (24ULL << 30)) max_budget = 8ULL << 30;
    std::shared_ptr<IonBuffer> ion;
    uint64_t arena_off = 0ULL;
    ggml_backend_buffer_t primary_owner = cacheable ? owners[0] : nullptr;
    std::vector<ggml_backend_buffer_t> extra_owners;
    uint64_t tracked_bytes = static_cast<uint64_t>(total_bytes);
    if (cacheable) {
        if (owners.size() == 1u) {
            std::tie(ion, arena_off) = alloc_weight_slice(rt, primary_owner, total_bytes, mmap, max_budget);
        } else {
            // Multi-owner slab: back with a dedicated ION allocation so eviction from any
            // contributing buffer releases ION immediately without stranding slices in another
            // buffer's bump arena.
            const size_t alloc_sz = align_up_sz(std::max<size_t>(total_bytes, 256u), 4096u);
            {
                std::lock_guard<std::mutex> lock(weight_mutex);
                evict_weights_for_budget(alloc_sz, max_budget);
            }
            ion = std::make_shared<IonBuffer>(rt.alloc_ion(alloc_sz));
            if (mmap) ion->map();
            arena_off = 0ULL;
            tracked_bytes = static_cast<uint64_t>(alloc_sz);
            extra_owners.assign(owners.begin() + 1, owners.end());
        }
    } else {
        ion = alloc_transient_weight(rt, total_bytes, mmap);
    }
    uint16_t* mapped_dst = (mmap && ion->map())
                               ? reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(ion->map()) + arena_off)
                               : nullptr;
    if (mapped_dst) {
        fill_fn(mapped_dst);
        ion->flush(static_cast<size_t>(arena_off), total_bytes);
    } else {
        std::vector<uint16_t> tmp(total_bytes / sizeof(uint16_t), 0u);
        fill_fn(tmp.data());
        ion->upload(tmp.data(), total_bytes, arena_off);
    }
    if (profile_enabled) {
        prof.weight_pack_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    if (cacheable) {
        insert_cached_weight(key, ion, arena_off, primary_owner, 0u, 0u, tracked_bytes, max_budget, extra_owners);
    }
    return CachedWeight{ion, arena_off, primary_owner, 0u, 0u, tracked_bytes, std::move(extra_owners)};
}

std::shared_ptr<IonBuffer> SdRuntimeState::get_or_alloc_kv_mirror(BareRuntime& rt, const ggml_tensor* base_t,
                                                                  size_t bytes, bool mmap, bool& out_created) {
    out_created = false;
    if (!base_t || !base_t->buffer || bytes == 0) return nullptr;
    const uint64_t key = reinterpret_cast<uintptr_t>(base_t->data) ^
                         (reinterpret_cast<uintptr_t>(base_t->buffer) * 0x9e3779b97f4a7c15ULL);
    const size_t alloc_bytes = align_up_sz(bytes, 4096u);
    std::lock_guard<std::mutex> lock(weight_mutex);
    auto it = kv_mirror_cache.find(key);
    if (it != kv_mirror_cache.end() && it->second.ion && it->second.bytes >= alloc_bytes) {
        return it->second.ion;
    }
    auto ion = std::make_shared<IonBuffer>();
    *ion = rt.alloc_ion(alloc_bytes);
    if (!ion->valid()) return nullptr;
    if (mmap) (void)ion->map();
    out_created = true;
    kv_mirror_cache[key] = KvMirrorEntry{base_t->buffer, ion, alloc_bytes};
    return ion;
}

#endif // CV84X6_ENABLE_BMLIB

} // namespace cv84x6::backend::sd_exec
