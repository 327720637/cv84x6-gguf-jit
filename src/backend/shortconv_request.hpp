#pragma once

#include "context.hpp"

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
    const ggml_tensor* kq_mask = nullptr;
    const MatchedLlmLayer* first_layer = nullptr;
    std::vector<int64_t> k_idxs;
    std::vector<uint16_t> mask_f16;
    uint32_t mask_cols = 0;
};

struct ShortConvPlanParams {
    uint32_t cur_M, chunk_kv_bucket;
    bool fuse_head_here;
    uint32_t head_M, head_row_start;
    const std::vector<std::vector<KvWriteRun>>& dom_runs;
    const std::vector<uint64_t>& dom_m1_sub256_off;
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
    uint32_t max_ffn = 0, max_q_dim = H, max_kv_dim = H;
    uint64_t sc_w_base = 0;
    std::vector<uint64_t> sc_w_layer_offs{};
    uint32_t sc_n_seqs = 1, sc_rs_head = 0;

    std::vector<int32_t> pos_host{}, out_ids_host{};
    std::vector<uint16_t> full_inp_bf16{}, all_hidden_bf16{};
    BufferContext* head_buf = wbuf0;
    RepackedTensorInfo lm_meta{};
    bool head_fused_directly = false;

    // Fixed tag map for this executor:
    //   4 = ActNeuron, 9 = wbuf0, 10 = RopeMask, 11 = head_buf (lm_head), 12 = LogitsOut,
    //   14 = shortconv rec_buf, 16 = shortconv conv_w pack,
    //   5/6 = domain 0 KV read/write (tag 6 shifted by cell*D*2 for zero-recompile M=1 decode!),
    //   7/8 = domain 1 KV read/write
    static constexpr uint8_t kDomKvReadTag[2] = {5u, 7u};
    static constexpr uint8_t kDomKvWriteTag[2] = {6u, 8u};

    bool discover_domains();
    bool prepare_states();
    bool stage_inputs();
    ggml_status run();
    ggml_status output();
    ggml_status run_chunk(uint32_t tok_start, uint32_t cur_M, uint32_t sc_slot_idx, bool fuse_head_here,
                          uint32_t head_M, uint32_t head_row_start);
    const CachedShortConvLlmPlan* lookup_plan(uint64_t pkey, const ShortConvPlanParams& params);
};

} // namespace cv84x6::backend
