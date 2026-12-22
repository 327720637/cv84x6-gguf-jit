#pragma once

#include "mtp_inputs.hpp"

namespace cv84x6::backend {

struct AssistKvDomain {
    BufferContext* kv_buf = nullptr;
    uint32_t max_seq = 0;
    uint32_t n_kv_streams = 1;
    uint32_t head_dim = 0;
    uint32_t n_kv_heads = 0;
    uint32_t rotary_dim = 0;
    RopeOpSpec rope{};
    const MatchedLlmLayer* ref_layer = nullptr;
    uint8_t tag_k_read = kTagKvKRead;
    uint8_t tag_v_read = kTagKvVRead;
    std::vector<float> freq_factors;
    RopeFreqTable rope_table;
    bool has_mask = false;
    uint32_t mask_cols = 0;
    std::vector<uint16_t> mask_f16;
    bool has_kv_rows = false;
    uint32_t kv_rows_slices = 1;
    std::vector<int32_t> kv_rows;
};

struct AssistantRequest {
    BackendContext& ctx;
    const MatchedMtpGraph& m;
    BareRuntime* rt;
    BufferContext* wbuf0 = nullptr;
    BufferContext* head_wbuf = nullptr;
    const uint32_t H_draft = m.hidden_size;
    const uint32_t H_in = m.backbone_hidden_size > 0 ? m.backbone_hidden_size : m.hidden_size;
    std::vector<AssistKvDomain> domains{};
    std::vector<uint32_t> layer_domain{};
    uint32_t max_ffn = 0, max_n_heads = 0, max_n_kv_heads = 0;
    uint32_t max_head_dim = 0, max_q_dim = 0;
    bool mrope_used = false;
    bool eh_is_bf16 = false, post_is_bf16 = false, lm_is_bf16 = false;
    RepackedTensorInfo eh_meta{}, post_meta{}, lm_meta{};
    uint64_t eh_w_off = 0, eh_q_off = 0;
    uint64_t post_w_off = 0, post_q_off = 0;
    uint64_t lm_w_off = 0, lm_q_off = 0;

    MtpInputs input{};
    bool single_launch = false;
    std::vector<uint16_t> collected_norm_bf16{};
    bool fused_lm_ran = false;
    bool fused_post_ran = false;
    MtpNeuronLayout last_nl{};
    uint64_t last_post_off = 0;
    const uint32_t cur_o = m.n_outputs;

    bool prepare();
    uint32_t dom_max_active_kv(const AssistKvDomain& dom, uint32_t c0, uint32_t cur_M);
    void dom_fill_mask(const AssistKvDomain& dom, uint32_t c0, uint32_t cur_M, uint32_t bucket, float* dst);
    void execute_chunks();
    CachedMtpPlan build_assist_plan(uint32_t cur_M, const std::vector<uint32_t>& dom_buckets, bool fuse_post_proj,
                                    bool fuse_lm_head);
    void execute_head();
    void publish_hidden();
    void publish_logits();
};

} // namespace cv84x6::backend
