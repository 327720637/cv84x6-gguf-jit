#pragma once

#include "sd.hpp"
#include "sd_plan.hpp"
#ifdef CV84X6_ENABLE_BMLIB
#include "buffer.hpp"
#include "context.hpp"
#endif

#include <array>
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
constexpr uint8_t kTagSdWeight2 = 21u; // Secondary weight ION base (W_up / W_fc2)
constexpr uint8_t kTagSdScale2  = 22u; // Secondary DQ2 scale/zp ION base
constexpr uint8_t kTagSdWeight3 = 23u; // Tertiary weight ION base (W_out in BatchedMlpBlock)
constexpr uint8_t kTagSdScale3  = 24u; // Tertiary DQ2 scale/zp ION base

constexpr size_t kMaxSdPrograms = 4096;
constexpr size_t kMaxSdWeightEntries = 4096;
constexpr uint64_t kMaxSdWeightBytes = 6ULL << 30; // 6 GiB cap (fits cleanly in 12-30 GiB ION)

inline uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
    return ((v + a - 1u) / a) * a;
}

inline bool is_trackable_static_weight_buffer(ggml_backend_buffer_t buf) noexcept {
    if (!buf || ggml_backend_buffer_is_host(buf)) return false;
    if (buf->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        buf->usage != GGML_BACKEND_BUFFER_USAGE_ANY) {
        return false;
    }
    return find_buffer(buf) != nullptr;
}

inline bool is_static_weight_tensor(const ggml_tensor* t) noexcept {
    if (!t) return false;
    const ggml_tensor* cur = t;
    while (cur) {
        if (cur->op != GGML_OP_NONE &&
            cur->op != GGML_OP_VIEW &&
            cur->op != GGML_OP_RESHAPE &&
            cur->op != GGML_OP_PERMUTE &&
            cur->op != GGML_OP_TRANSPOSE) {
            return false;
        }
        if (!cur->view_src) break;
        cur = cur->view_src;
    }
    return cur && cur->op == GGML_OP_NONE && is_trackable_static_weight_buffer(cur->buffer);
}

inline uint64_t sd_buffer_version_key(ggml_backend_buffer_t buf) noexcept {
    if (!buf || ggml_backend_buffer_is_host(buf)) return 0ULL;
    if (auto* bctx = find_buffer(buf)) {
        uint64_t x = bctx->buffer_id ^
                     ((bctx->write_epoch.load(std::memory_order_acquire) + 0x9e3779b97f4a7c15ULL) * 0xbf58476d1ce4e5b9ULL);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    return 0ULL;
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

struct SdProfile {
    static constexpr size_t kNumKinds = 40;
    uint64_t plan_ns = 0;
    uint64_t liveness_ns = 0;
    uint64_t finalize_ns = 0;
    uint64_t weight_pack_ns = 0;
    uint64_t prog_compile_ns = 0;
    uint64_t prog_evicts = 0;
    uint64_t aux_alloc_calls = 0;
    uint64_t aux_wrap_syncs = 0;
    uint64_t scratch_grow_syncs = 0;
    uint64_t res_grow_syncs = 0;
    uint64_t cpu_fb_syncs = 0;
    uint64_t materialize_syncs = 0;
    uint64_t materialize_ns = 0;
    uint64_t upload_ns = 0;
    uint64_t cpu_fb_ns = 0;
    uint64_t pe_stage_calls = 0;
    uint64_t pe_stage_ns = 0;
    std::array<uint64_t, kNumKinds> seg_calls{};
    std::array<uint64_t, kNumKinds> seg_ns{};
    std::unordered_map<int, uint64_t> cpu_fb_op_calls;
    std::unordered_map<int, uint64_t> cpu_fb_op_ns;
};

#ifdef CV84X6_ENABLE_BMLIB
class ResidentBf16Pool;
#endif

struct SdRuntimeState {
    SdStats stats;
    SdProfile prof;
    bool profile_enabled = false;
#ifdef CV84X6_ENABLE_BMLIB
    struct CachedGraphPlan {
        struct NodeSig {
            static constexpr size_t kOpParamsWords = GGML_MAX_OP_PARAMS / sizeof(int32_t);
            const ggml_tensor* ptr = nullptr;
            int32_t op = 0;
            int32_t type = 0;
            int32_t flags = 0;
            int64_t ne[4] = {0, 0, 0, 0};
            size_t nb[4] = {0, 0, 0, 0};
            const ggml_tensor* src[GGML_MAX_SRC] = {};
            const ggml_tensor* view_src = nullptr;
            size_t view_offs = 0;
            ggml_backend_buffer_t buffer = nullptr;
            void* data = nullptr;
            int32_t op_params[kOpParamsWords] = {};
            bool operator==(const NodeSig& o) const noexcept {
                if (ptr != o.ptr || op != o.op || type != o.type || flags != o.flags ||
                    view_src != o.view_src || view_offs != o.view_offs ||
                    buffer != o.buffer || data != o.data) {
                    return false;
                }
                for (int d = 0; d < 4; ++d) {
                    if (ne[d] != o.ne[d] || nb[d] != o.nb[d]) return false;
                }
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (src[s] != o.src[s]) return false;
                }
                return std::memcmp(op_params, o.op_params, sizeof(op_params)) == 0;
            }
        };
        struct LeafScalarSig {
            const ggml_tensor* ptr = nullptr;
            uint32_t bits = 0;
            bool operator==(const LeafScalarSig& o) const noexcept {
                return ptr == o.ptr && bits == o.bits;
            }
        };
        uint64_t sig_hash = 0;
        std::vector<NodeSig> sigs;
        std::vector<LeafScalarSig> leaf_scalars;
        bool matched = false;
        std::vector<SdGraphSegment> segs;
        std::vector<int> owner;
        bool has_liveness = false;
        std::unordered_map<const ggml_tensor*, int> last_use;
        std::unordered_map<const ggml_tensor*, uint8_t> is_sink;
        size_t init_res_bytes = 0;
    };

    std::mutex graph_plan_mutex;
    std::deque<std::shared_ptr<CachedGraphPlan>> graph_plan_cache;

    std::unordered_map<uint64_t, detail::StaticProgram> prog_cache;
    std::deque<uint64_t> prog_lru;
    IonBuffer act_ion;      // Reusable scratch ION (im2col / nhwc / kv_scratch / fused mid)
    IonBuffer aux_ion;      // Per-graph bump-allocated dynamic aux constants ION
    IonBuffer resident_ion; // Cross-segment device-resident BF16 activation pool ION
    IonBuffer static_f32_ion; // Persistent static F32 weights/norms/biases/masks ION arena
    IonBuffer pe_ion;         // Persistent cross-graph PE cos/sin F32 ION ring

    struct CachedWeight {
        std::shared_ptr<IonBuffer> ion;
        uint64_t arena_off = 0;
        ggml_backend_buffer_t owner_buf = nullptr;
        uint32_t oc_pad = 0;
        uint32_t k_pad = 0;
        uint64_t bytes = 0;
        std::vector<ggml_backend_buffer_t> extra_owners;
        bool has_owner(ggml_backend_buffer_t buf) const noexcept {
            if (!buf) return false;
            if (owner_buf == buf) return true;
            for (ggml_backend_buffer_t ob : extra_owners) {
                if (ob == buf) return true;
            }
            return false;
        }
        uint64_t device_addr() const noexcept { return ion ? (ion->device_addr() + arena_off) : 0ULL; }
    };

    struct LinearBf16Binding {
        std::shared_ptr<IonBuffer> owned;
        uint64_t base_addr = 0;
        uint64_t rem_bytes = 0;
        uint32_t n_pad = 0;
        uint32_t k_pad = 0;
        bool valid() const noexcept { return base_addr != 0; }
    };

    struct LinearDq2Binding {
        std::shared_ptr<IonBuffer> owned;
        uint64_t w_base = 0;
        uint64_t w_rem = 0;
        uint64_t q_base = 0;
        uint64_t q_rem = 0;
        uint32_t weight_bits = 0;
        uint32_t group_size = 0;
        uint16_t sym_zp_bf16 = 0;
        bool valid() const noexcept { return w_base != 0 && q_base != 0; }
    };

    // Buffer destruction may invalidate a different backend's cached weights.
    // Lookups retain the allocation through submission, even after eviction.
    CachedWeight find_cached_weight(uint64_t key);
    void evict_weights_for_buffer(ggml_backend_buffer_t buf);
    void insert_cached_weight(uint64_t key, std::shared_ptr<IonBuffer> ion, uint64_t arena_off,
                              ggml_backend_buffer_t owner_buf, uint32_t oc_pad, uint32_t k_pad,
                              uint64_t bytes, uint64_t max_budget_bytes = kMaxSdWeightBytes,
                              std::vector<ggml_backend_buffer_t> extra_owners = {});
    // Allocate a non-cached transient weight ION buffer kept alive until the next NPU sync
    // (used for computed / COMPUTE-buffer / mutable weights that must never reuse stale packs).
    std::shared_ptr<IonBuffer> alloc_transient_weight(BareRuntime& rt, size_t payload_bytes, bool mmap);
    bool has_transient_weights();
    void clear_transient_weights();
    CachedWeight get_or_pack_conv_weight(BareRuntime& rt, const ggml_tensor* w, uint32_t IC,
                                         uint32_t OC, uint32_t KH, uint32_t KW, bool mmap,
                                         uint32_t& out_oc_pad, uint32_t& out_k_pad);
    CachedWeight get_or_pack_conv3d_weight(BareRuntime& rt, const ggml_tensor* w, uint32_t IC,
                                           uint32_t OC, uint32_t KD, uint32_t KH, uint32_t KW,
                                           bool mmap, uint32_t& out_oc_pad, uint32_t& out_k_pad);
    CachedWeight get_or_pack_conv_transpose_1d_weight(BareRuntime& rt, const ggml_tensor* w,
                                                      uint32_t K, uint32_t OC, uint32_t IC,
                                                      uint32_t stride, bool mmap,
                                                      uint32_t& out_oc_total_pad, uint32_t& out_k_pad,
                                                      bool ic_koc_layout = false);
    CachedWeight get_or_pack_linear_bf16(BareRuntime& rt, const ggml_tensor* w, uint32_t N,
                                         uint32_t K, bool mmap, uint32_t& out_n_pad,
                                         uint32_t& out_k_pad);
    LinearBf16Binding bind_or_pack_linear_bf16(BareRuntime& rt, const ggml_tensor* w, uint32_t N,
                                               uint32_t K, bool mmap);
    LinearDq2Binding bind_or_pack_linear_dq2(BareRuntime& rt, const ggml_tensor* w, bool mmap);
    CachedWeight get_or_pack_bf16_slab(BareRuntime& rt, uint64_t domain_key,
                                       const std::vector<const ggml_tensor*>& weight_tensors,
                                       size_t total_bytes, bool mmap,
                                       const std::function<void(uint16_t*)>& fill_fn);
    static void pack_linear_bf16_into(const ggml_tensor* w, uint32_t N, uint32_t K, bool mmap, uint16_t* dst);
    static void pack_conv1d_bf16_into(const ggml_tensor* w, uint32_t IC, uint32_t OC, uint32_t K,
                                      bool mmap, uint16_t* dst);

    // Persistent static F32 aux cache (eliminates per-step/per-tile fetch + flush ioctls).
    bool get_or_stage_static_f32_slab(BareRuntime& rt, uint64_t domain_key,
                                      const std::vector<const ggml_tensor*>& tensors,
                                      const std::function<std::vector<float>()>& build_fn,
                                      bool mmap, uint64_t& out_dev_addr);
    bool get_or_stage_static_f32_vec(BareRuntime& rt, uint64_t key, ggml_backend_buffer_t owner_buf,
                                     const std::function<std::vector<float>()>& build_fn,
                                     bool mmap, uint64_t& out_dev_addr);
    bool get_or_stage_static_f32(BareRuntime& rt, const ggml_tensor* t, size_t pad_elems, bool mmap,
                                 uint64_t& out_dev_addr);
    bool get_or_stage_static_f32_pair(BareRuntime& rt, const ggml_tensor* t1, const ggml_tensor* t2,
                                      size_t n1, size_t n2, float def1, float def2, bool mmap,
                                      uint64_t& out_dev_addr, uint64_t& out_rel_off2);
    bool get_or_stage_static_f32_triple(BareRuntime& rt, const ggml_tensor* t1, const ggml_tensor* t2,
                                        const ggml_tensor* t3, size_t n1, size_t n2, size_t n3, bool mmap,
                                        uint64_t& out_dev_addr, uint64_t& out_rel_off2, uint64_t& out_rel_off3);
    uint64_t get_or_stage_tail_mask(BareRuntime& rt, uint32_t b_kv, uint32_t tail_valid, bool mmap);
    bool get_or_stage_pe_persistent(BareRuntime& rt, const ggml_tensor* pe_leaf, uint32_t tok_off,
                                    uint32_t S, uint32_t half_d, bool mmap, uint64_t& out_cos_dev_addr);
    std::shared_ptr<IonBuffer> get_or_alloc_kv_mirror(BareRuntime& rt, const ggml_tensor* base_t,
                                                      size_t bytes, bool mmap, bool& out_created);

    IonBuffer& ensure_act_ion(BareRuntime& rt, size_t need_bytes, bool mmap);
    IonBuffer& ensure_aux_ion(BareRuntime& rt, size_t need_bytes, bool mmap);
    IonBuffer& ensure_resident_ion_preserve(BareRuntime& rt, size_t need_bytes, size_t live_bytes, bool mmap);
    detail::StaticProgram& get_or_build_program(BareRuntime& rt, uint64_t key, bool mmap,
                                                const std::function<void(MultiCoreCmdBuffer&)>& emit_fn);

private:
    struct WeightArena {
        std::shared_ptr<IonBuffer> ion;
        uint64_t cursor = 0;
        uint64_t capacity = 0;
    };
    struct PersistentPeEntry {
        ggml_backend_buffer_t buf = nullptr;
        uint64_t src_off = 0;
        uint32_t tok_off = 0;
        uint32_t S = 0;
        uint32_t half_d = 0;
        uint64_t fingerprint = 0;
        uint64_t pe_ion_off = 0;
    };

    struct CachedDq2Weight {
        std::shared_ptr<IonBuffer> ion;
        uint64_t w_arena_off = 0;
        uint64_t q_arena_off = 0;
        ggml_backend_buffer_t owner_buf = nullptr;
        uint32_t weight_bits = 0;
        uint32_t group_size = 0;
        uint16_t sym_zp_bf16 = 0;
        uint64_t bytes = 0;
    };

    struct KvMirrorEntry {
        ggml_backend_buffer_t owner_buf = nullptr;
        std::shared_ptr<IonBuffer> ion;
        size_t bytes = 0;
    };

    std::mutex weight_mutex;
    std::unordered_map<uint64_t, CachedWeight> weight_cache;
    std::unordered_map<uint64_t, CachedDq2Weight> dq2_weight_cache;
    std::unordered_map<uint64_t, KvMirrorEntry> kv_mirror_cache;
    std::deque<uint64_t> weight_lru;
    std::unordered_map<ggml_backend_buffer_t, std::vector<WeightArena>> weight_arenas;
    std::vector<std::shared_ptr<IonBuffer>> transient_weights;
    uint64_t weight_cache_bytes = 0;

    std::unordered_map<uint64_t, uint64_t> static_f32_cache;
    std::vector<ggml_backend_buffer_t> static_f32_owners;
    uint64_t static_f32_cursor = 0;

    std::vector<PersistentPeEntry> persistent_pe_cache;
    uint64_t pe_ion_cursor = 0;

    void evict_weights_for_budget(uint64_t incoming_bytes, uint64_t max_budget_bytes);
    uint64_t alloc_static_f32(BareRuntime& rt, size_t bytes, bool mmap);
    void register_static_f32_owner(ggml_backend_buffer_t buf);
    std::pair<std::shared_ptr<IonBuffer>, uint64_t> alloc_weight_slice(
        BareRuntime& rt, ggml_backend_buffer_t owner_buf, size_t bytes, bool mmap, uint64_t max_budget_bytes);
#endif
};

#ifdef CV84X6_ENABLE_BMLIB
bool execute_sd_segment_npu(BackendContext& ctx, SdRuntimeState& st, ResidentBf16Pool& pool,
                            const SdGraphSegment& seg);
#endif

} // namespace cv84x6::backend::sd_exec
