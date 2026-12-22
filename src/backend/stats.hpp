#pragma once

#include <cstdint>

namespace cv84x6::backend {

struct BackendStats {
#ifdef CV84X6_ENABLE_BMLIB
    static constexpr const char* mode = "npu";
#else
    static constexpr const char* mode = "host_mock";
#endif
    uint64_t host_mock_matched = 0; // matched graphs, not launches or segments
    uint64_t cpu_fallback_ops = 0;  // includes prefix, tail and failed segments
    uint64_t graph_calls = 0;
    uint64_t llm_fused_calls = 0;
    uint64_t mtp_fused_calls = 0;
    uint64_t vit_fused_calls = 0;
    uint64_t fallback_graph_calls = 0;
    uint64_t plan_cache_hits = 0;
    uint64_t plan_cache_misses = 0;
    uint64_t multi_fullnet_launches = 0;
    uint64_t cgraph_cache_hits = 0;
    uint64_t lazy_head_skipped = 0;
    uint64_t lazy_head_materialized = 0;
    uint64_t backend_argmax_hits = 0;
    uint64_t backend_stoch_hits = 0;
    uint64_t fused_get_rows_hits = 0;
    uint64_t bias_topk_rows = 0;
    uint64_t bias_mapped_rows = 0;
};

struct ProfileAccum {
    uint64_t dec_calls = 0;
    double dec_match_us = 0.0;
    double dec_meta_us = 0.0;
    double dec_embd_us = 0.0;
    double dec_rope_us = 0.0;
    double dec_plan_us = 0.0;
    double dec_npu_us = 0.0;
    double dec_post_us = 0.0;
    double dec_get_us = 0.0;
    uint64_t dec_get_calls = 0;

    uint64_t verify_calls = 0;
    uint64_t verify_tokens = 0;
    double verify_npu_us = 0.0;
    double verify_total_us = 0.0;
    uint64_t verify_nrep_calls[6] = {0, 0, 0, 0, 0, 0};
    double verify_nrep_npu_us[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    uint64_t mtp_calls = 0;
    uint64_t mtp_draft_calls = 0;
    double mtp_draft_npu_us = 0.0;
    double mtp_draft_total_us = 0.0;
    double mtp_catchup_total_us = 0.0;

    uint64_t pp_calls = 0;
    double pp_meta_us = 0.0;
    double pp_embd_us = 0.0;
    double pp_rope_us = 0.0;
    double pp_plan_us = 0.0;
    double pp_npu_us = 0.0;
    double pp_post_us = 0.0;
    double pp_head_us = 0.0;

    uint64_t vit_calls = 0;
    double vit_plan_us = 0.0;
    double vit_pre_us = 0.0;
    double vit_npu_us = 0.0;
    double vit_post_us = 0.0;

    uint64_t set_compute_calls = 0;
    double set_compute_us = 0.0;
    uint64_t set_compute_bytes = 0;
};

} // namespace cv84x6::backend
