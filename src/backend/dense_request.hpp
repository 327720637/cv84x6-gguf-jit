#pragma once

#include "dense_plan.hpp"
#include "llm_batch.hpp"
#include "next_token.hpp"
#include "sequence.hpp"

namespace cv84x6::backend {

// Per-compute staging. All uploaded programs stay in the backend's
// typed caches. Resolve KV and recurrent addresses again on every call.
struct DenseRequest {
    BackendContext& ctx;
    const MatchedLlmGraph& g;
    BareRuntime* rt;
    BufferContext* wbuf0;
    bool prof;
    bool is_dec_fast;
    LlmBatch batch{};
    RecurrentBatch state{};
    NextTokenRows nextn{ctx, g, wbuf0};
    std::vector<uint64_t> gdn_conv_w_offs{};
    uint64_t gdn_conv_w_base = 0;
    const bool need_h_nextn_all = g.h_nextn_dev != nullptr;
    const bool want_all_outputs = g.inp_out_ids == nullptr || need_h_nextn_all;

    ggml_status run(std::chrono::steady_clock::time_point start);
    void pack_conv_weights();
    void bind_recurrent(MultiFullnetRequest& req) const;
    ggml_status decode(bool is_single_seq_verify);
    ggml_status prefill();
    bool state_only_chunk(const std::vector<uint32_t>& tokens) const;
    ggml_status prefill_equal_streams();
    ggml_status prefill_shared_kv();
    void write_chunk_hidden_contiguous(const CachedLlmPlan* plan, uint32_t c0, uint32_t cur_M);
    void write_chunk_hidden_gathered(const CachedLlmPlan* plan, const std::vector<uint32_t>& tok_list);
    void write_deepstack_rows(const CachedLlmPlan* plan, const std::vector<uint32_t>* tok_list,
                              uint32_t c0, uint32_t cur_M);
    void write_chunk_rope_and_mask(const CachedLlmPlan* plan, const int32_t* chunk_pos_ptr,
                                   const std::vector<uint32_t>& tok_list, uint32_t cur_M, uint32_t kv_bucket,
                                   const detail::PrefillRows* packed = nullptr);
    void collect_chunk_hidden(const CachedLlmPlan* plan, const std::vector<uint32_t>& tok_list, bool contiguous,
                              uint32_t c0, uint32_t cur_M);
};

} // namespace cv84x6::backend
