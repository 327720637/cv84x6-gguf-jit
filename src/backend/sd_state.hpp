#pragma once

#include "sd.hpp"
#include "sd_plan.hpp"
#ifdef CV84X6_ENABLE_BMLIB
#include "context.hpp"
#endif

#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace cv84x6::backend::sd_exec {

#ifdef CV84X6_ENABLE_BMLIB
// Independent 256B-aligned hardware Tags for address-independent StaticProgram reuse
// across all layers/steps with zero-copy resident BF16 activations and async pipelining.
constexpr uint8_t kTagSdIn      = 4u;  // Primary resident BF16 input (or Q)
constexpr uint8_t kTagSdIn2     = 5u;  // Secondary resident BF16 input (residual / K / elem_b / concat_b)
constexpr uint8_t kTagSdIn3     = 6u;  // Tertiary resident BF16 input (V / gate / scale)
constexpr uint8_t kTagSdIn4     = 7u;  // Quaternary resident BF16 input (shift / residual in fused ops)
constexpr uint8_t kTagSdOut     = 8u;  // Resident BF16 output
constexpr uint8_t kTagSdAct     = kTagSdIn; // Legacy alias for single-buffer scratch
constexpr uint8_t kTagSdScratch = 17u; // Reusable temporary scratch ION (im2col, nhwc, kv_scratch, mid_act)
constexpr uint8_t kTagSdAux     = 18u; // Per-graph bump-allocated aux constants/bias/norm/cos/sin ION
constexpr uint8_t kTagSdWeight  = 19u; // Primary weight ION base
constexpr uint8_t kTagSdScale   = 20u; // Primary runtime-relocated DQ2 scale/zp ION base
constexpr uint8_t kTagSdWeight2 = 21u; // Secondary weight ION base (W_up in FusedDualLinearGlu)
constexpr uint8_t kTagSdScale2  = 22u; // Secondary DQ2 scale/zp ION base (Q_up in FusedDualLinearGlu)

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
    uint64_t npu_rope_calls = 0;
    uint64_t npu_norm_calls = 0;
    uint64_t npu_glu_calls = 0;
    uint64_t npu_layout_calls = 0;
    uint64_t npu_elemwise_calls = 0;
    uint64_t npu_concat_calls = 0;
    uint64_t npu_fused_block_calls = 0;
    uint64_t resident_hits = 0;
    uint64_t resident_uploads = 0;
    uint64_t resident_downloads = 0;
    uint64_t resident_aliases = 0;
    uint64_t cpu_fallback_ops = 0;
    uint64_t plan_cache_hits = 0;
    uint64_t plan_cache_misses = 0;
    uint64_t weight_cache_hits = 0;
    uint64_t weight_cache_misses = 0;
};

#ifdef CV84X6_ENABLE_BMLIB
class ResidentBf16Pool;
#endif

struct SdRuntimeState {
    SdStats stats;
#ifdef CV84X6_ENABLE_BMLIB
    std::unordered_map<uint64_t, detail::StaticProgram> prog_cache;
    std::deque<uint64_t> prog_lru;
    IonBuffer act_ion;      // Reusable scratch ION (im2col / nhwc / kv_scratch / fused mid)
    IonBuffer aux_ion;      // Per-graph bump-allocated aux constants ION
    IonBuffer resident_ion; // Cross-segment device-resident BF16 activation pool ION

    struct CachedWeight {
        std::shared_ptr<IonBuffer> ion;
        ggml_backend_buffer_t owner_buf = nullptr;
        uint32_t oc_pad = 0;
        uint32_t k_pad = 0;
        uint64_t bytes = 0;
    };

    struct LinearBf16Binding {
        std::shared_ptr<IonBuffer> owned;
        uint64_t base_addr = 0;
        uint64_t rem_bytes = 0;
        uint32_t n_pad = 0;
        uint32_t k_pad = 0;
        bool valid() const noexcept { return base_addr != 0; }
    };

    // Buffer destruction may invalidate a different backend's cached weights.
    // Lookups retain the allocation through submission, even after eviction.
    CachedWeight find_cached_weight(uint64_t key);
    void evict_weights_for_buffer(ggml_backend_buffer_t buf);
    void insert_cached_weight(uint64_t key, std::shared_ptr<IonBuffer> ion, ggml_backend_buffer_t owner_buf,
                              uint32_t oc_pad, uint32_t k_pad, uint64_t bytes,
                              uint64_t max_budget_bytes = kMaxSdWeightBytes);
    std::shared_ptr<IonBuffer> get_or_pack_conv_weight(BareRuntime& rt, const ggml_tensor* w, uint32_t IC,
                                                       uint32_t OC, uint32_t KH, uint32_t KW, bool mmap,
                                                       uint32_t& out_oc_pad, uint32_t& out_k_pad);
    std::shared_ptr<IonBuffer> get_or_pack_linear_bf16(BareRuntime& rt, const ggml_tensor* w, uint32_t N,
                                                       uint32_t K, bool mmap, uint32_t& out_n_pad,
                                                       uint32_t& out_k_pad);
    LinearBf16Binding bind_or_pack_linear_bf16(BareRuntime& rt, const ggml_tensor* w, uint32_t N,
                                               uint32_t K, bool mmap);

    IonBuffer& ensure_act_ion(BareRuntime& rt, size_t need_bytes, bool mmap);
    IonBuffer& ensure_aux_ion(BareRuntime& rt, size_t need_bytes, bool mmap);
    IonBuffer& ensure_resident_ion_preserve(BareRuntime& rt, size_t need_bytes, size_t live_bytes, bool mmap);
    detail::StaticProgram& get_or_build_program(BareRuntime& rt, uint64_t key, bool mmap,
                                                const std::function<void(MultiCoreCmdBuffer&)>& emit_fn);

private:
    std::mutex weight_mutex;
    std::unordered_map<uint64_t, CachedWeight> weight_cache;
    std::deque<uint64_t> weight_lru;
    uint64_t weight_cache_bytes = 0;

    void evict_weights_for_budget(uint64_t incoming_bytes, uint64_t max_budget_bytes);
    std::shared_ptr<IonBuffer> upload_weight(BareRuntime& rt, uint64_t key, const ggml_tensor* w, uint32_t rows,
                                             uint32_t cols, bool mmap, const std::vector<uint16_t>& packed);
#endif
};

#ifdef CV84X6_ENABLE_BMLIB
bool execute_sd_segment_npu(BackendContext& ctx, SdRuntimeState& st, ResidentBf16Pool& pool,
                            const SdGraphSegment& seg);
#endif

} // namespace cv84x6::backend::sd_exec
