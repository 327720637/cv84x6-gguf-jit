#pragma once

#include "llm_batch.hpp"
#include "next_token.hpp"
#include "moe/weights.hpp"

namespace cv84x6::backend {

struct KvDomain {
    BufferContext* kv_buf = nullptr;
    const ggml_tensor* k_cache_buf_owner = nullptr;
    uint32_t max_seq = 0;
    uint32_t n_kv_streams = 1;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t rotary_dim = 0;
    bool has_rope = true;
    uint64_t kv_stream_bytes = 0;
    RopeOpSpec rope;
    RopeFreqTable rope_table;
    std::vector<float> freq_factors;
    bool has_owner = false;
    const MatchedLlmLayer* owner_layer = nullptr;
    const MatchedLlmLayer* shared_layer = nullptr;
    std::vector<int64_t> k_idxs;
    bool has_full_mask = false;
    uint32_t full_mask_cols = 0;
    std::vector<uint16_t> full_mask_f16;
    bool has_full_kv_rows = false;
    uint32_t full_kv_rows_slices = 1;
    std::vector<int32_t> full_kv_rows;
    bool has_pruned_mask = false;
    uint32_t pruned_mask_cols = 0;
    std::vector<uint16_t> pruned_mask_f16;
    bool has_pruned_kv_rows = false;
    uint32_t pruned_kv_rows_slices = 1;
    std::vector<int32_t> pruned_kv_rows;
    std::vector<int64_t> pruned_k_idxs;
};

struct MultiDomainPlanReq {
    size_t layer_begin = 0;
    size_t layer_end = 0;
    uint32_t cur_M = 1;
    uint32_t fa_n_streams = 1;
    bool per_token_write = false;
    bool per_stream_read = false;
    bool use_stride_read = false;
    bool include_embd_norm = false;
    bool include_ple_prologue = false;
    bool ple_prologue_from_norm = false;
    uint32_t ple_n_layers = 0; // 0 = all g.layers.size()
    bool include_head = false;
    std::vector<uint32_t> dom_kv_buckets;
    std::vector<bool> dom_causal;
    std::vector<std::vector<KvWriteRun>> dom_write_runs;
    // Optional Attention-only sub-chunking for a non-causal unified sliding-window domain:
    // runs Qkv once at cur_M, Attention in (cur_M / swa_sub_M) sub-chunks, and Output+FFN once at cur_M!
    int swa_sub_domain = -1;
    uint32_t swa_sub_M = 0;
    uint64_t swa_k0 = 0;
    std::vector<uint32_t> swa_sub_r_shifts;
    std::vector<uint32_t> swa_sub_bkts;
    std::vector<bool> swa_sub_causal;
};

struct MultiDomainRequest {
    BackendContext& ctx;
    const MatchedLlmGraph& g;
    BareRuntime* rt;
    BufferContext* wbuf0;
    NextTokenRows nextn{ctx, g, wbuf0};
    LlmEmbeddings input{};

    std::vector<KvDomain> domains{};
    std::vector<uint32_t> layer_domain{};
    uint32_t max_ffn = 0, max_n_heads = 0, max_n_kv_heads = 0, max_head_dim = 0;
    uint32_t max_ffn_exp = 0, max_top_k = 0, max_experts = 0;
    bool any_attn_gate = false, any_sep_attn_gate = false, any_fused_qkv = false;
    bool all_pmoe_sliced = true;
    std::vector<ResolvedMoeWeights> pmoe_w{};
    const MoeAuxPack* pmoe_aux = nullptr;
    bool mrope_used = false;
    std::vector<int32_t> prune_ids_host{}, prune_keep_host{};
    bool prune_is_identity = (g.prune_ids == nullptr);
    const uint32_t post_prune_M = (g.prune_ids != nullptr) ? g.post_prune_M : g.M;
    bool keep_is_identity = (g.inp_prune_keep == nullptr);
    bool outids_identity = (g.inp_out_ids == nullptr) || (g.n_outputs == g.M);
    bool all_unified_kv = true;
    uint32_t graph_fa_streams = 1u;

    std::unordered_map<const ggml_tensor*, uint64_t> aux_bf16_offs{};
    uint64_t aux_bf16_base = 0;
    GgmlType ple_embd_gt{};
    std::vector<int32_t> ple_tok_ids_host{};
    bool ple_tok_broadcast_1 = false;
    const uint32_t ple_total_dim = g.has_gated_ple
                                       ? (static_cast<uint32_t>(g.layers.size()) * g.gated_ple_dim)
                                       : 0u;

    // A pruned prompt has a full prefix and an optional read-only KV suffix.
    bool prefill_use_stride_read = false;
    bool do_2seg_prune = false;
    bool slice_prefix_ple = false;
    bool want_all_outputs = false;
    size_t seg1_end = 0;
    const bool need_h_nextn_all = g.h_nextn_dev != nullptr;
    std::vector<uint16_t> pruned_hidden_bf16{}, pruned_ple_inp_bf16{};

    static constexpr uint8_t kDomReadTags[2] = {5u, 6u};
    static constexpr uint8_t kDomSingleWriteTags[2] = {7u, 8u};
    static constexpr uint8_t kDomUnifiedWriteTags[2][8] = {
        {22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u},
        {7u,  8u,  13u, 14u, 15u, 17u, 18u, 19u},
    };
    static constexpr uint8_t kDomMsReadTags[2][4] = {
        {5u, 19u, 20u, 21u},
        {6u, 26u, 27u, 28u},
    };
    static constexpr uint8_t kDomMsWriteTags[2][4] = {
        {22u, 23u, 24u, 25u},
        {7u,  8u,  13u, 14u},
    };
    static constexpr uint8_t kTagPmoeRouter = 11u;
    static constexpr uint8_t kTagPmoeAux = 16u;

    bool discover();
    bool prepare_masks();
    bool stage_inputs();
    void upload_ple_tok_rows(const NeuronLayout& nl, const std::vector<uint32_t>& tok_list,
                             uint32_t ple_layers = 0, IonBuffer* neu_override = nullptr);
    void upload_hidden_rows(const NeuronLayout& nl, const std::vector<uint32_t>& tok_list,
                            uint64_t dst_off_override = UINT64_MAX, IonBuffer* neu_override = nullptr);
    void fill_domains_rope_mask(const std::vector<RopeMaskLayout>& dom_layouts, uint64_t total_rope_bytes,
                                const int32_t* pos_ptr, const std::vector<uint32_t>& tok_list, uint32_t cur_M,
                                const std::vector<uint32_t>& dom_buckets, bool use_pruned_masks,
                                const std::vector<uint32_t>* dom_r_shifts = nullptr,
                                int swa_sub_domain = -1, uint32_t swa_sub_M = 0,
                                const std::vector<uint32_t>* swa_sub_bkts = nullptr,
                                const std::vector<uint32_t>* swa_sub_r_shifts = nullptr,
                                IonBuffer* rope_override = nullptr);
    void fill_all_domains_rope_mask(const CachedLlmPlan& plan, const int32_t* pos_ptr,
                                    const std::vector<uint32_t>& tok_list, uint32_t cur_M,
                                    const std::vector<uint32_t>& dom_buckets, bool use_pruned_masks,
                                    const std::vector<uint32_t>* dom_r_shifts = nullptr,
                                    int swa_sub_domain = -1, uint32_t swa_sub_M = 0,
                                    const std::vector<uint32_t>* swa_sub_bkts = nullptr,
                                    const std::vector<uint32_t>* swa_sub_r_shifts = nullptr,
                                    IonBuffer* rope_override = nullptr);
    std::vector<uint32_t> compute_dom_buckets(const std::vector<uint32_t>& tok_list, bool use_pruned_masks,
                                              bool use_256_align);
    bool resolve_head_w(uint64_t& w_off, uint64_t& q_off, uint32_t& bits, uint32_t& gs, uint16_t& sym_zp);
    CachedLlmPlan build_md_plan(const MultiDomainPlanReq& mreq);
    CachedLlmPlan* lookup_or_build_md_prefill(uint64_t plan_key, const MultiDomainPlanReq& mreq, bool use_lru);
    ggml_status run();
    ggml_status run_parallel_moe();
    ggml_status pmoe_decode(bool decode_streams_identity);
    ggml_status pmoe_union_decode(bool decode_streams_identity);
    ggml_status pmoe_prefill();
    void run_pmoe_prefill_chunk(const std::vector<uint32_t>& tok_list, uint32_t c0, uint32_t cur_tps,
                                uint32_t chunk_cap, bool allow_lru,
                                std::vector<float>& host_router_scores, MultiCoreCmdBuffer& moe_cmd,
                                uint32_t stream_begin = 0u, uint32_t chunk_streams = 0u);
    ggml_status decode(bool decode_streams_identity);
    ggml_status prefill();
    void prefill_prefix();
    void prefill_suffix();
    void run_sampling_if_needed(const uint16_t* bf16_logits_ptr);
    void finish_greedy_rows(uint32_t n_rows_avail, uint32_t vocab);
    ggml_status output();
};

} // namespace cv84x6::backend
