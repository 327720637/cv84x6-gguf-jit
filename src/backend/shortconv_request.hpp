#pragma once

#include "context.hpp"

#include <array>

namespace cv84x6::backend {

struct ScKvDomain {
    BufferContext* kv_buf = nullptr;
    uint32_t max_seq = 0;
    uint32_t n_kv_streams = 1;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t rotary_dim = 0;
    uint64_t kv_stream_bytes = 0;
    RopeOpSpec rope;
    RopeFreqTable rope_table;
    std::vector<float> freq_factors;
    const ggml_tensor* kq_mask = nullptr;
    const MatchedLlmLayer* first_layer = nullptr;
    std::vector<int64_t> k_idxs;
    std::vector<uint16_t> mask_f16;
    uint32_t mask_cols = 0;
};

struct ShortConvPlanParams {
    uint32_t cur_M = 1;
    uint32_t sc_n_seqs = 1;
    bool batched_decode = false;
    const std::vector<uint32_t>& dom_kv_buckets;
    bool fuse_head_here = false;
    uint32_t head_M = 0;
    uint32_t head_row_start = 0;
    const std::vector<std::vector<KvWriteRun>>& dom_runs;
    const std::vector<std::array<uint16_t, GqaAttentionConfig::kMaxTagStreams>>& dom_sub256_offs;
};

struct ShortConvRequest {
    BackendContext& ctx;
    const MatchedLlmGraph& g;
    BareRuntime* rt;
    BufferContext* wbuf0;
    const uint32_t H = g.hidden_size;
    const uint32_t num_cores = rt->num_cores();
    const uint32_t core_start = rt->core_start();
    const ggml_backend_buffer_t wbuf0_hdl = g.layers[0].attn_norm_w->buffer;

    std::vector<ScKvDomain> domains{};
    std::vector<int32_t> layer_dom{};
    BufferContext* rec_buf = nullptr;
    const MatchedLlmLayer* first_sc = nullptr;
    uint32_t max_ffn = 0, max_q_dim = H, max_kv_dim = H, max_gate_dim = 0;
    bool any_attn_gate = false;
    bool any_parallel_shortconv = false;
    bool any_value_res = false;
    uint32_t max_vres_z_padded = 0;
    uint32_t v0_n_kv = 0;
    uint32_t v0_head_dim = 0;
    bool all_unified_kv = true;
    uint64_t sc_w_base = 0;
    std::vector<uint64_t> sc_w_layer_offs{};
    std::vector<uint64_t> vres_z_layer_offs{};
    std::vector<uint32_t> vres_z_padded_dims{};
    uint32_t sc_n_seqs = 1, sc_rs_head = 0;

    std::vector<int32_t> pos_host{}, out_ids_host{};
    std::vector<uint16_t> full_inp_bf16{}, all_hidden_bf16{};
    bool apply_embd_norm_on_npu = false;
    BufferContext* head_buf = wbuf0;
    uint64_t lm_head_f32_base = 0;
    RepackedTensorInfo lm_meta{};
    bool lm_head_bf16 = false;
    bool head_fused_directly = false;
    uint64_t last_norm_ion_off = 0;

    // Fixed tag map for this executor (all tags strictly in [4..29], pairwise disjoint):
    //   4 = ActNeuron, 9 = wbuf0, 10 = RopeMask, 11 = head_buf (lm_head), 12 = LogitsOut,
    //   14 = shortconv rec_buf, 16 = shortconv conv_w pack,
    //   5/6 = domain 0/1 KV read,
    //   M=1 decode write: 7/8 = domain 0/1 KV write (256B-aligned shift + sub256 offset),
    //   B=2..8 batched unified decode write:
    //     domain 0: {22,23,24,25,26,27,28,29}
    //     domain 1: {7,8,13,15,17,18,19,20}
    static constexpr uint8_t kDomKvReadTag[2] = {5u, 6u};
    static constexpr uint8_t kDomKvWriteTag[2] = {7u, 8u};
    static constexpr uint8_t kDomUnifiedWriteTags[2][GqaAttentionConfig::kMaxTagStreams] = {
        {22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u},
        {7u,  8u,  13u, 15u, 17u, 18u, 19u, 20u},
    };

    bool discover_domains();
    bool prepare_states();
    bool stage_inputs();
    ggml_status run();
    ggml_status output();
    ggml_status run_chunk(uint32_t tok_start, uint32_t cur_M, uint32_t sc_slot_idx, bool fuse_head_here,
                          uint32_t head_M, uint32_t head_row_start);
    ggml_status run_batched_decode(bool fuse_head_here, uint32_t head_M, uint32_t head_row_start);
    const CachedShortConvLlmPlan* lookup_plan(uint64_t pkey, const ShortConvPlanParams& params);
};

} // namespace cv84x6::backend
