#pragma once

#include "context.hpp"

namespace cv84x6::backend {

// Disjoint hardware tag tables for multi-sequence Continuous Batching (Tags 4..29)
// Fixed tags: 4=ActNeuron, 9=Weights, 10=RopeMask, 12=LogitsOut, 14=GdnConv, 15=GdnRec, 16=GdnConvW
inline constexpr uint8_t kMultiKvReadTags[GqaAttentionConfig::kMaxTagStreams]  = {5, 6, 7, 8, 11, 13, 17, 18};
inline constexpr uint8_t kMultiKvWriteTags[GqaAttentionConfig::kMaxTagStreams] = {22, 23, 24, 25, 26, 27, 28, 29};

struct LlmPlanExecConfig {
    uint32_t M = 1;
    uint32_t kv_bucket = 64;
    uint32_t max_seq = 2048;
    bool fuse_head = false;
    uint32_t fa_n_streams = 1;
    bool fa_per_token_kv_write = false;
    bool fa_per_stream_kv_read = false;
    uint32_t fa_kv_write_sub256_offs[GqaAttentionConfig::kMaxTagStreams] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t index_streams = 0;
    std::vector<KvWriteRun> fa_kv_write_runs;
    bool fa_causal_suffix = false;
    bool share_recurrent_runs = false;
    bool state_only_last = false; // final pipeline stage with no requested rows in this chunk
    uint32_t gdn_n_seqs = 1;
    uint64_t gdn_conv_slot_stride = 0;
    uint64_t gdn_rec_slot_stride = 0;
    // Native rs_replay GDN speculative rollback config
    bool gdn_is_replay = false;
    bool gdn_replay_keep = false;
    uint32_t gdn_replay_n_pend = 0;
    uint32_t gdn_replay_n_rep[GqaAttentionConfig::kMaxTagStreams] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t gdn_spk_slot_stride = 0;
    uint64_t gdn_spv_slot_stride = 0;
    uint64_t gdn_spgb_slot_stride = 0;
};

CachedLlmPlan build_llm_plan(BackendContext& ctx, BareRuntime& rt, const MatchedLlmGraph& g,
                             const LlmPlanExecConfig& pcfg, const std::vector<uint64_t>& gdn_conv4_layer_offs,
                             const std::vector<uint64_t>& gdn_conv_w_offs_in_wbuf_or_rel,
                             bool& out_need_gdn_conv_w_ext_tag);

} // namespace cv84x6::backend
