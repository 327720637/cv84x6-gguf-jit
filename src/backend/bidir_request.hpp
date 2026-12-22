#pragma once

#include "context.hpp"

namespace cv84x6::backend {

struct BidirRequest {
    BackendContext& ctx;
    const MatchedBidirEncoderGraph& g;
    BareRuntime* rt;
    BufferContext* wbuf0;
    const uint32_t S = g.S;
    const uint32_t H = g.hidden_size;
    const uint32_t num_cores = rt->num_cores();
    const uint32_t core_start = rt->core_start();

    struct BidirRopeDomain {
        RopeOpSpec spec;
        uint32_t head_dim = 0;
        uint32_t rotary_dim = 0;
    };
    std::vector<const ggml_tensor*> mask_domains{};
    std::vector<uint32_t> layer_mask_dom{};
    std::vector<BidirRopeDomain> rope_domains{};
    std::vector<int32_t> layer_rope_dom{};
    uint32_t max_q_dim = H, max_kv_dim = H, max_ffn = 0, max_hd = 64u, max_n_kv = 1u;
    bool any_split_glu = false;
    uint32_t kv_bucket = 0;

    void discover_domains();
    bool stage_input(const CachedBidirPlan& plan);
    ggml_status run(const CachedBidirPlan& plan);
    ggml_status pool(const CachedBidirPlan& plan);
    const CachedBidirPlan* lookup_plan();
};

} // namespace cv84x6::backend
