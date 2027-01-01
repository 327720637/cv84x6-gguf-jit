#pragma once

#include "cv84x6/runtime.hpp"
#include "ggml-backend.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace cv84x6::backend {

struct BufferContext;
struct DeviceContext;

// Pure tensor-name parsing helpers (zero model-name hardcoding; standard GGUF / GGML names only).
std::optional<uint32_t> parse_blk_layer_index(const char* name);
std::optional<uint32_t> parse_cache_layer_index(const char* name);
bool is_nextn_tensor_name(const char* name);
bool k_divisible_for_row_split(ggml_type type, int64_t K, uint32_t n_ranks);
bool k_divisible_for_sub_block_row_split(ggml_type type, int64_t K, uint32_t n_ranks);
uint32_t choose_ffn_tp_split_align(int64_t split_dim,
                                   uint32_t n_ranks,
                                   bool down_uses_sub_block_k_slice);

struct GqaShardDecision {
    bool valid = false;
    uint32_t kv_group_rep = 1; // 1 = KvHeadSplit; >1 = group-replicated (== n_ranks means fully Replicated)
    std::string reason;
};

// Validate whether global (n_heads, n_kv_heads) can be uniformly sharded across n_ranks
// while preserving exact global Q -> KV head mapping on every rank.
GqaShardDecision validate_tp_gqa_sharding(uint32_t n_heads, uint32_t n_kv_heads, uint32_t n_ranks);

// Generic aligned 1D/column partitioning across `n_slices` ranks (zero vocab/model hardcoding).
// When full_n >= n_slices * align and full_n % align == 0, splits full_n / align blocks evenly
// with remainder blocks distributed to the first `rem` slices. Degenerates to exact equal split
// whenever full_n % (n_slices * align) == 0.
inline bool is_aligned_shardable(int64_t full_n, uint32_t n_slices, uint32_t align = 16u) noexcept {
    return n_slices > 1u && align >= 1u &&
           full_n >= static_cast<int64_t>(n_slices) * static_cast<int64_t>(align) &&
           (full_n % static_cast<int64_t>(align)) == 0;
}

inline uint32_t aligned_shard_len(uint32_t full_n, uint32_t n_slices, uint32_t slice_idx,
                                  uint32_t align = 16u) noexcept {
    if (n_slices <= 1u) return (slice_idx == 0u) ? full_n : 0u;
    if (slice_idx >= n_slices) return 0u;
    const uint32_t a = std::max<uint32_t>(1u, align);
    const uint32_t total_blocks = full_n / a;
    const uint32_t base = total_blocks / n_slices;
    const uint32_t rem = total_blocks % n_slices;
    return (base + (slice_idx < rem ? 1u : 0u)) * a;
}

inline uint32_t aligned_shard_offset(uint32_t full_n, uint32_t n_slices, uint32_t slice_idx,
                                     uint32_t align = 16u) noexcept {
    if (n_slices <= 1u) return 0u;
    const uint32_t s = std::min(slice_idx, n_slices);
    const uint32_t a = std::max<uint32_t>(1u, align);
    const uint32_t total_blocks = full_n / a;
    const uint32_t base = total_blocks / n_slices;
    const uint32_t rem = total_blocks % n_slices;
    return (s * base + std::min(s, rem)) * a;
}

enum class TensorShardKind : uint8_t {
    Replicated = 0,        // Identical full copy on every rank (norms, routers, biases)
    StageOwned = 1,        // Owned exclusively by one pipeline stage rank (PP mode)
    ColSplit = 2,          // Split output rows ne[1] evenly across N ranks (Q/K/V, Gate/Up, LM head)
    RowSplit = 3,          // Split input K ne[0] evenly across N ranks on block boundary (O, Down, ssm_out)
    GdnQkvSplit = 4,       // Split fused GDN [Q(k_dim), K(k_dim), V(v_dim)] per head across N ranks
    GdnConvSplit = 5,      // Split GDN conv1d weight [K, 2*k_dim + v_dim] matching GdnQkvSplit
    GdnHead1dSplit = 6,    // Split 1D per-v-head vector [v_heads] across N ranks (ssm_a, ssm_dt.bias)
    KvHeadSplit = 7,       // Split KV cache tensor [n_kv_heads * head_dim, max_seq, n_streams] across N ranks
    GdnStateSplit = 8,     // Split GDN conv/ssm state tensor along head/channel axis across N ranks
    GdnQkvZSplit = 9,      // Split merged GDN [Q(k_dim), K(k_dim), V(v_dim), Z(v_dim)] across N ranks
    GdnBetaAlphaSplit = 10,// Split merged GDN [beta(v_heads), alpha(v_heads)] across N ranks
    GateUpExpsSplit = 11,  // Split merged MoE [gate(ffn_exp), up(ffn_exp)] per expert across N ranks
};

// Pure TP tensor classification rule (host unit-testable without hardware).
TensorShardKind classify_tp_weight_tensor(const char* name,
                                          ggml_type type,
                                          const int64_t ne[4],
                                          uint32_t n_ranks,
                                          bool ffn_only,
                                          bool has_separate_output_weight);

TensorShardKind classify_tp_cache_tensor(const char* name,
                                         const int64_t ne[4],
                                         uint32_t n_ranks,
                                         bool ffn_only);

struct ShardedMemsetRange {
    size_t offset = 0;
    size_t size = 0;
};

// Compute the per-rank byte range [offset, offset + size) for a virtual tensor
// memset over [virt_offset, virt_offset + virt_size). Slice-sharded tensors
// scale both offset and size by n_slices so partial-sequence clears never
// spill into adjacent sequence slots.
inline ShardedMemsetRange compute_sharded_memset_range(TensorShardKind kind,
                                                       size_t n_slices,
                                                       size_t rank_alloc_size,
                                                       size_t virt_offset,
                                                       size_t virt_size) noexcept {
    if (rank_alloc_size == 0 || virt_size == 0) {
        return {0u, 0u};
    }
    if (kind == TensorShardKind::StageOwned || kind == TensorShardKind::Replicated || n_slices <= 1u) {
        if (virt_offset >= rank_alloc_size) return {0u, 0u};
        return {virt_offset, std::min(virt_size, rank_alloc_size - virt_offset)};
    }
    const size_t r_off = virt_offset / n_slices;
    if (r_off >= rank_alloc_size) return {0u, 0u};
    const size_t end_virt = (virt_size > std::numeric_limits<size_t>::max() - virt_offset)
                                ? std::numeric_limits<size_t>::max()
                                : (virt_offset + virt_size);
    const size_t r_end = (end_virt >= std::numeric_limits<size_t>::max() - (n_slices - 1u))
                             ? rank_alloc_size
                             : std::min(rank_alloc_size, (end_virt + n_slices - 1u) / n_slices);
    if (r_end <= r_off) return {r_off, 0u};
    return {r_off, r_end - r_off};
}

// Extract a contiguous K-block slice [k_start .. k_start + k_len) from each row of a 2D GGML
// quantized or dense tensor (requires k_start and k_len aligned to ggml block_size).
void extract_row_k_slice(const uint8_t* src,
                         ggml_type type,
                         uint32_t K_full,
                         uint32_t N_rows,
                         uint32_t k_start,
                         uint32_t k_len,
                         std::vector<uint8_t>& dst);

struct MultiTensorRecord {
    uint64_t virt_off = 0;
    std::string name;
    ggml_type type = GGML_TYPE_F32;
    int64_t ne[4] = {1, 1, 1, 1};
    size_t nb[4] = {0, 0, 0, 0};
    size_t orig_nbytes = 0;
    std::optional<uint32_t> layer_idx;
    bool is_nextn = false;
};

struct MultiTensorPlacement {
    MultiTensorRecord rec;
    TensorShardKind kind = TensorShardKind::Replicated;
    uint32_t owner_rank = 0; // Valid when kind == StageOwned
    uint32_t gdn_k_dim = 0;  // Valid for GdnQkvSplit / GdnConvSplit
    uint32_t gdn_v_dim = 0;
    uint32_t gdn_ratio = 1;  // >1 for GDN V-head tensors (vh = rep * num_k_heads + kh)
    uint32_t kv_group_rep = 1; // >1 when n_kv_heads < n_ranks (rank r owns KV slice r / kv_group_rep)
    uint32_t split_align = 1;  // 16 for 16-aligned uneven vocab ColSplit/GdnHead1dSplit, else 1
    std::vector<uint64_t> rank_off;      // Byte offset inside rank_bufs[r] (UINT64_MAX if absent)
    std::vector<size_t> rank_alloc_size; // Allocated bytes inside rank_bufs[r]
    std::vector<ggml_tensor> rank_views; // Synthetic ggml_tensor descriptors bound to rank_bufs[r]
};

// Attached to a virtual multi-chip BufferContext (for WEIGHTS and KV/Recurrent ANY buffers).
// Owns one real BufferContext (with its own physical IonBuffer) per physical rank device.
struct MultiBufferState {
    DeviceContext* vdev = nullptr;
    ggml_backend_buffer_usage usage = GGML_BACKEND_BUFFER_USAGE_ANY;
    MultiChipMode mode = MultiChipMode::None;
    bool tp_ffn_only = false;
    bool finalized = false;

    std::mutex mu;
    std::vector<MultiTensorRecord> registered;
    std::unordered_map<uint64_t, MultiTensorPlacement> placements;
    std::vector<std::unique_ptr<BufferContext>> rank_bufs;
    std::vector<ggml_backend_buffer> rank_ggml_bufs; // Lightweight wrappers for find_buffer()
    std::vector<size_t> stage_layer_begin;
    std::vector<size_t> stage_layer_end;

    MultiBufferState(DeviceContext* dev, ggml_backend_buffer_usage u, MultiChipMode m, bool ffn_only);
    ~MultiBufferState();

    void register_tensor(const ggml_tensor* t, uint64_t virt_off);
    void finalize_layout();

    bool set_tensor(const ggml_tensor* t, uint64_t virt_off, const void* data, size_t offset, size_t size);
    bool get_tensor(const ggml_tensor* t, uint64_t virt_off, void* data, size_t offset, size_t size);
    void memset_tensor(const ggml_tensor* t, uint64_t virt_off, uint8_t value, size_t offset, size_t size);
    void clear(uint8_t value);
    void reset();

    const MultiTensorPlacement* find_placement(uint64_t virt_off) const;
    const MultiTensorPlacement* find_placement_containing(uint64_t virt_off, uint64_t& rel_base_off) const;
    const ggml_tensor* rank_tensor(const ggml_tensor* orig, uint64_t virt_off, size_t rank) const;
    BufferContext* rank_buffer(size_t rank) const;
};

} // namespace cv84x6::backend
