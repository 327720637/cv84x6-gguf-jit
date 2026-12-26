#pragma once

#include "context.hpp"

#include <array>

namespace cv84x6::backend {

inline uint64_t bidir_hash_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

struct BidirWeightSlot {
    ggml_backend_buffer_t handle = nullptr;
    BufferContext* buf = nullptr;
    uint8_t tag = kTagLayerWeights;
};

struct BidirRequest {
    BackendContext& ctx;
    const MatchedBidirEncoderGraph& g;
    BareRuntime* rt;
    const uint32_t S = g.S;
    const uint32_t H = g.hidden_size;
    const uint32_t num_cores = rt->num_cores();
    const uint32_t core_start = rt->core_start();

    static constexpr std::array<uint8_t, 20> kWeightTags = {
        kTagLayerWeights, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u, 19u,
        20u, 21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u,
    };
    std::vector<BidirWeightSlot> weight_bufs{};
    uint64_t weight_layout_hash = 0;

    struct BidirRopeDomain {
        RopeOpSpec spec;
        uint32_t head_dim = 0;
        uint32_t rotary_dim = 0;
    };
    std::vector<const ggml_tensor*> mask_domains{};
    std::vector<uint32_t> mask_domain_heads{};
    std::vector<uint32_t> layer_mask_dom{};
    std::vector<BidirRopeDomain> rope_domains{};
    std::vector<int32_t> layer_rope_dom{};
    uint32_t max_q_dim = H, max_kv_dim = H, max_ffn = 0, max_hd = 64u, max_n_kv = 1u;
    bool any_split_glu = false;
    uint32_t kv_bucket = 0;

    bool collect_weight_buffers();
    bool resolve_weight_buffer(const ggml_tensor* t, BufferContext*& out_buf, uint32_t& out_idx) const;
    void discover_domains();
    bool stage_input(const CachedBidirPlan& plan);
    ggml_status run(const CachedBidirPlan& plan);
    ggml_status pool(const CachedBidirPlan& plan);
    const CachedBidirPlan* lookup_plan();
};

} // namespace cv84x6::backend
