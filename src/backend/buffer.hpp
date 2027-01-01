#pragma once

#include "logits.hpp"
#include "weights.hpp"
#ifdef CV84X6_ENABLE_BMLIB
#include "weight_pack_cache.hpp"
#endif
#include "attention_plan.hpp"
#include "ggml-backend-impl.h"

#include <cstring>
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace cv84x6::backend {

struct DeviceContext;
struct MultiBufferState;
struct LinearHcAuxPack;
struct LinearHcSharedPlanCache;
struct LoopAuxPack;
struct LoopSharedPlanCache;

struct HostShadowEntry {
    std::vector<uint8_t> bytes;
    bool valid_for_get = false; // If true, get_tensor reads directly from host shadow
};

struct KvTensorLayout {
    uint64_t base_off = 0;
    uint64_t end_off = 0;
    uint32_t n_kv_heads = 0;
    uint32_t max_seq = 0;
    uint32_t head_dim = 0;
    uint32_t n_streams = 1;
};

struct GdnConvTensorLayout {
    uint64_t base_off = 0;
    uint64_t end_off = 0;
    uint64_t shadow_base_off = 0;
    uint64_t r_row_bytes = 0;
    uint64_t shadow_slot_bytes = 0;
    uint32_t conv_dim = 0;
    uint32_t n_rows = 0;
};

struct GdnRecTensorLayout {
    uint64_t base_off = 0;
    uint64_t end_off = 0;
    uint64_t r_row_bytes = 0; // F32 slot stride in llama.cpp ssm_states_all (BF16 occupies first half)
    uint32_t n_rows = 0;
};

// GGML owns the buffer. All offsets, repacked weights, mappings and KV
// positions refer to this allocation, independent of any one graph.
struct BufferContext {
    static uint64_t next_buffer_id() noexcept {
        static std::atomic<uint64_t> g_next_id{1u};
        return g_next_id.fetch_add(1u, std::memory_order_relaxed);
    }

    DeviceContext* dev_ctx = nullptr;
    size_t size = 0;
    uint64_t base_addr = 0;
    uint64_t buffer_id = next_buffer_id();
    std::atomic<uint64_t> write_epoch{0};
    std::atomic<uint64_t> clear_epoch{0};
    std::unique_ptr<MultiBufferState> multi; // Non-null for virtual multi-chip sharded buffers

#ifdef CV84X6_ENABLE_BMLIB
    IonBuffer ion;
    // GGML registers the tensor set before uploading weights. A fused layer
    // currently has one group_size, so commit the scale change as a unit.
    struct ScaleGroup {
        std::vector<uint64_t> offsets;
        size_t eligible = 0;
    };
    std::unordered_map<std::string, ScaleGroup> scale_groups;
    bool needs_expert_stride = false;
#else
    std::vector<uint8_t> host_mem;
    size_t host_align_pad = 0;
#endif

    std::mutex mu;
    // Keyed by byte offset inside this buffer
    std::unordered_map<uint64_t, RepackedTensorInfo> repacked_map;
    // Partial staging for chunked set_tensor on repacked weights (if ever used)
    struct Staging {
        std::vector<uint8_t> bytes;
        std::vector<std::pair<size_t, size_t>> ranges;
    };
    std::unordered_map<uint64_t, Staging> partial_staging;
    // Read cache for small compute inputs/outputs. Raw storage is write-through.
    std::unordered_map<uint64_t, HostShadowEntry> host_shadows;
    // Registered KV cache head-major layouts for transparent llama-server prompt-cache state save/restore
    std::unordered_map<uint64_t, KvTensorLayout> kv_layouts;
    // Positions belong to the physical cache, not to a particular graph,
    // slot or backend instance. State imported via GGML has no such map.
    detail::KvPositions kv_positions;
    bool remember_positions(uint32_t capacity, const std::vector<int64_t>& writes,
                            const std::vector<int32_t>& positions) {
        std::lock_guard<std::mutex> lk(mu);
        return kv_positions.update(capacity, writes, positions);
    }
    void order_rows(detail::DecodeRows& view, std::vector<uint32_t>* columns = nullptr) {
        if (!view.rows) return;
        std::lock_guard<std::mutex> lk(mu);
        view.chronological(kv_positions.at, columns);
    }
    // Registered GDN conv_states_all (r_l) layouts for transparent 4-row shadow state save/restore
    std::unordered_map<uint64_t, GdnConvTensorLayout> gdn_conv_layouts;
    // Registered PLE conv_states_all (p_l) layouts for shadow zeroing on memory clear/reset
    std::unordered_map<uint64_t, GdnConvTensorLayout> ple_conv_layouts;
    // Registered GDN ssm_states_all layouts for transparent BF16 <-> F32 prompt-cache save/restore
    std::unordered_map<uint64_t, GdnRecTensorLayout> gdn_rec_layouts;
#ifdef CV84X6_ENABLE_BMLIB
    // Lazy logits hooks (defers prefill lm_head & direct-to-caller BF16->F32 decode download!)
    std::unordered_map<uint64_t, PendingLogitsEntry> pending_logits;
    // Transposed time-major [4, conv_dim] F32 shadow for GDN conv1d weights
    std::unordered_map<uint64_t, IonBuffer> transposed_conv_w;
    // Pre-packed BF16 ViT patch conv weights [H, P*P*3] on ION (Tag 16)
    std::unordered_map<uint64_t, IonBuffer> vit_patch_weights;
    // Cached host F32 copy of ViT position embeddings [H, N*N] (zero per-image D2S!)
    std::unordered_map<uint64_t, std::vector<float>> vit_pos_embd_host;
    // Cached BF16-converted weights (e.g. F16 MTP eh_proj/lm_head) on ION
    std::unordered_map<uint64_t, IonBuffer> bf16_converted_weights;
    // Weight layout is independent of the input grid and of graph tensor
    // descriptors. The shared handle keeps an in-flight launch valid if the
    // next graph replaces the one-entry per-buffer cache.
    std::vector<HalfProjection> half_layout;
    std::shared_ptr<IonBuffer> half_terms;
    bool half_paired = false;
    std::shared_ptr<IonBuffer> pack_half(BareRuntime& rt, const std::vector<HalfProjection>& parts, bool pair,
                                         bool mmap);
    // Cached host I32 d2t draft-to-target vocab mapping
    std::unordered_map<uint64_t, std::vector<int32_t>> d2t_host_cache;
    // Shadow 4-row [4, conv_dim] F32 conv state buffer (llama.cpp allocates 3 rows)
    IonBuffer gdn_conv4_shadow;
    IonBuffer ple_conv_shadow;
    std::unordered_map<uint64_t, uint64_t> gdn_conv4_offsets;
    // Unified MoE + GDN auxiliary ION pack (Tag 13: transposed conv_w, BF16 alpha/beta/router)
    std::unordered_map<uint64_t, MoeAuxPack> moe_aux_packs;
    WeightPackCache<LinearHcAuxPack, LinearHcSharedPlanCache> linear_hc_packs{mu};
    WeightPackCache<LoopAuxPack, LoopSharedPlanCache> loop_packs{mu};
    std::shared_ptr<void> audio_npu_state;
#endif

    // Caller holds mu. Views may start *inside* a cached tensor, and GGML
    // reuses the same allocation for tensors with different extents.
    void invalidate_writes(uint64_t off, size_t len) {
        write_epoch.fetch_add(1, std::memory_order_release);
        for (auto it = host_shadows.begin(); it != host_shadows.end();) {
            if (it->first < off + len && it->first + it->second.bytes.size() > off) {
                it = host_shadows.erase(it);
            } else {
                ++it;
            }
        }
#ifdef CV84X6_ENABLE_BMLIB
        for (auto it = pending_logits.begin(); it != pending_logits.end();) {
            const auto& e = it->second;
            const auto bytes = uint64_t(e.n_outputs) * e.vocab_size * sizeof(float);
            if (it->first < off + len && it->first + bytes > off) {
                it = pending_logits.erase(it);
            } else {
                ++it;
            }
        }
#endif
    }

    void record_write(uint64_t off, const void* src, size_t len, bool keep_shadow) {
        std::lock_guard<std::mutex> lk(mu);
        invalidate_writes(off, len);
        if (keep_shadow) {
            auto& entry = host_shadows[off];
            entry.bytes.resize(len);
            std::memcpy(entry.bytes.data(), src, len);
            entry.valid_for_get = true;
        }
    }

    ~BufferContext();

    uint64_t offset_of(const ggml_tensor* t) const {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(t->data)) - base_addr;
    }

    void write_raw(uint64_t off, const void* src, size_t nbytes) {
        if (nbytes == 0) return;
        write_epoch.fetch_add(1, std::memory_order_release);
#ifdef CV84X6_ENABLE_BMLIB
        ion.upload(src, nbytes, static_cast<size_t>(off));
#else
        std::memcpy(host_mem.data() + host_align_pad + off, src, nbytes);
#endif
    }

    void read_raw(uint64_t off, void* dst, size_t nbytes) const {
        if (nbytes == 0) return;
#ifdef CV84X6_ENABLE_BMLIB
        ion.download(dst, nbytes, static_cast<size_t>(off));
#else
        std::memcpy(dst, host_mem.data() + host_align_pad + off, nbytes);
#endif
    }
};

// Registry lookups borrow a live GGML buffer. The caller keeps its
// ggml_backend_buffer_t alive while using the result.
BufferContext* find_buffer(ggml_backend_buffer_t buffer);
void register_internal_buffer(ggml_backend_buffer_t buffer, BufferContext* ctx);
void unregister_internal_buffer(ggml_backend_buffer_t buffer);
#ifdef CV84X6_ENABLE_BMLIB
void clear_pending_for_backend(BackendContext* owner);
#endif

bool read_tensor_to_host(const ggml_tensor* t, void* dst, size_t nbytes);
void write_tensor_from_host(const ggml_tensor* t, const void* src, size_t nbytes, bool keep_shadow = false);
bool cv84x6_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor* src, ggml_tensor* dst);

const char* cv84x6_buft_get_name(ggml_backend_buffer_type_t buft);
ggml_backend_buffer_t cv84x6_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);
size_t cv84x6_buft_get_alignment(ggml_backend_buffer_type_t buft);
size_t cv84x6_buft_get_max_size(ggml_backend_buffer_type_t buft);
size_t cv84x6_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor* tensor);
bool cv84x6_buft_is_host(ggml_backend_buffer_type_t buft);

} // namespace cv84x6::backend
