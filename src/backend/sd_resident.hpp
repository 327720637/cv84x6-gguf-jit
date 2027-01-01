#pragma once

#include "sd_state.hpp"
#include "buffer.hpp"
#include "tensor.hpp"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace cv84x6::backend::sd_exec {

#ifdef CV84X6_ENABLE_BMLIB

// Graph-execution-scoped manager for cross-segment device-resident BF16 activations,
// bump-allocated aux constants, PE cos/sin cache, and async launch synchronization.
// Ownership: lives on the stack of one try_execute_diffusion_2d_graph() call and borrows
// SdRuntimeState's reusable resident_ion / aux_ion / act_ion buffers.
class ResidentBf16Pool {
public:
    ResidentBf16Pool(BareRuntime& rt, SdRuntimeState& st, ggml_cgraph* cgraph,
                     const std::vector<int>& owner, const std::vector<SdGraphSegment>& segs, bool mmap,
                     SdRuntimeState::CachedGraphPlan* cached_plan = nullptr);
    ~ResidentBf16Pool() = default;

    ResidentBf16Pool(const ResidentBf16Pool&) = delete;
    ResidentBf16Pool& operator=(const ResidentBf16Pool&) = delete;

    // Advance current node index (enables safe liveness-based slot reclamation)
    void set_node_index(int idx) noexcept { cur_node_idx_ = idx; }

    // Zero-cost alias propagation for contiguous RESHAPE / VIEW nodes whose source is resident
    bool try_propagate_alias(const ggml_tensor* node);

    // Ensure tensor `t` is available in resident_ion as BF16 and return its byte offset.
    // On hit: 0 CPU reads, 0 F32->BF16 conversion, 0 cache flush.
    // On miss: uploads once into resident_ion and caches it.
    bool ensure_input_bf16(const ggml_tensor* t, uint64_t& out_bf16_off, size_t& out_elems);

    // Query if tensor `t` is currently resident in resident_ion (without uploading).
    bool lookup_resident_bf16(const ggml_tensor* t, uint64_t& out_bf16_off, size_t& out_elems) const;

    // Allocate a 256B-aligned output slot in resident_ion for `out` and mark it dirty_ggml=true.
    uint64_t alloc_output_bf16(const ggml_tensor* out, size_t elems);

    // Allocate one contiguous 256B-aligned slot in resident_ion for multiple batched outputs
    // written contiguously by a single BatchedLinear2D / BatchedMlpBlock launch.
    uint64_t alloc_batched_outputs_bf16(const std::vector<const ggml_tensor*>& outs,
                                        const std::vector<size_t>& elems_per_out);

    // Bump-allocate a 256B-aligned slice inside aux_ion (syncs & resets only if capacity exceeded).
    uint64_t alloc_aux(size_t bytes);

    // Cache extracted PE cos/sin [S, D/2] F32 persistently across graphs/layers/tiles!
    bool get_or_stage_pe_cos_sin(const ggml_tensor* pe_leaf, uint32_t tok_off, uint32_t S, uint32_t half_d,
                                 uint64_t& out_cos_dev_addr);

    // Stage a small F32 auxiliary tensor (e.g. per-token blend mask) once per graph into aux_ion.
    bool get_or_stage_f32_aux(const ggml_tensor* t, size_t n_elems, uint64_t& out_dev_addr);

    // Must be called BEFORE reading a tensor on host CPU (materializes any overlapping dirty entry).
    void prepare_cpu_read(const ggml_tensor* t);

    // Must be called BEFORE reading a tensor directly from its CV84X6 ION buffer on NPU.
    void prepare_device_ion_read(const ggml_tensor* t);

    // Must be called AFTER NPU writes directly into an external CV84X6 ION buffer (e.g. CPY).
    void on_direct_device_write(const ggml_tensor* dst_base, uint64_t byte_off, uint64_t byte_len);

    // Must be called BEFORE executing any CPU fallback node:
    // syncs in-flight NPU work and materializes any dirty resident input read by `node`.
    void before_cpu_fallback(const ggml_tensor* node);

    // Must be called AFTER executing a CPU fallback node:
    // invalidates any resident entry whose GGML buffer range overlaps `node`.
    void after_cpu_fallback(const ggml_tensor* node);

    // Sync in-flight NPU work and materialize all dirty graph outputs (sinks + OUTPUT-flagged + last node).
    void finalize_graph();

    // Sync in-flight NPU work immediately (e.g. before fallback or reallocation).
    void sync_npu();

    IonBuffer& resident_ion() noexcept { return st_.resident_ion; }
    IonBuffer& aux_ion() noexcept { return st_.aux_ion; }
    IonBuffer& scratch_ion(size_t need_bytes);
    bool use_mmap() const noexcept { return mmap_; }

private:
    struct GgmlRange {
        ggml_backend_buffer_t buf = nullptr;
        uint64_t off = 0;
        uint64_t bytes = 0;
        bool valid() const noexcept { return buf != nullptr && bytes > 0; }
    };

    struct ResidentEntry {
        const ggml_tensor* tensor = nullptr;
        GgmlRange range;
        uint64_t bf16_off = 0;
        size_t slot_bytes = 0;
        size_t elems = 0;
        int last_use_idx = -1;
        bool dirty_ggml = false;
        bool is_alias = false;
        bool is_sink = false;
    };

    struct FreeBlock {
        uint64_t off = 0;
        size_t bytes = 0;
        int ready_after_idx = -1; // May only be recycled once cur_node_idx_ > ready_after_idx
    };

    struct PeCacheKey {
        const ggml_tensor* leaf = nullptr;
        uint32_t tok_off = 0;
        uint32_t S = 0;
        uint32_t half_d = 0;
        bool operator==(const PeCacheKey& o) const noexcept {
            return leaf == o.leaf && tok_off == o.tok_off && S == o.S && half_d == o.half_d;
        }
    };
    struct PeCacheEntry {
        PeCacheKey key;
        uint64_t cos_off = 0;
        uint64_t sin_off = 0;
    };

    static GgmlRange ggml_range_of(const ggml_tensor* t);
    static bool ranges_overlap(const GgmlRange& a, const GgmlRange& b) noexcept;

    void compute_liveness(const std::vector<int>& owner, const std::vector<SdGraphSegment>& segs);
    uint64_t alloc_resident_slot(size_t bytes, bool allow_recycle);
    void reclaim_dead_slots();
    void materialize_entry(ResidentEntry& e);
    void materialize_overlapping_dirty(const GgmlRange& r);
    void invalidate_overlapping(const GgmlRange& r, const ggml_tensor* keep_tensor,
                                const ggml_tensor* force_erase_tensor);

    BareRuntime& rt_;
    SdRuntimeState& st_;
    ggml_cgraph* cgraph_ = nullptr;
    bool mmap_ = true;
    int cur_node_idx_ = 0;
    int last_reclaim_idx_ = -1;
    bool has_aliased_slots_ = false;

    std::unordered_map<const ggml_tensor*, int> last_use_;
    std::unordered_map<const ggml_tensor*, uint8_t> is_sink_;
    std::unordered_map<const ggml_tensor*, ResidentEntry> by_tensor_;
    std::unordered_map<const ggml_tensor*, uint64_t> aux_f32_cache_;
    std::vector<FreeBlock> free_blocks_;
    std::vector<GgmlRange> direct_device_dirty_;
    uint64_t resident_cursor_ = 0;
    uint64_t inflight_tail_hi_ = 0;
    uint64_t aux_cursor_ = 0;
};

#endif // CV84X6_ENABLE_BMLIB

} // namespace cv84x6::backend::sd_exec
