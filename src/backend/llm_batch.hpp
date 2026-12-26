#pragma once

#include "context.hpp"
#include "attention_mask.hpp"

#include <optional>

namespace cv84x6::backend {

struct LlmEmbeddings {
    GgmlType embd_gt{};
    bool use_fused_get_rows = false;
    const int32_t* tok_ids_ptr = nullptr;
    std::vector<std::vector<uint16_t>> deepstack_bf16;

    bool prepare(BackendContext& ctx, const MatchedLlmGraph& g);
};

// Request-local views into the matched graph, its buffers, and the backend's
// host staging vectors. Do not cache these views or resize the staging vectors
// while a decoder is using them. Row indices always refer to the original batch.
struct LlmBatch {
    BufferContext* kv_buf = nullptr;
    BufferContext* rec_buf = nullptr;
    const MatchedLlmLayer* first_fa = nullptr;
    const MatchedLlmLayer* first_gdn = nullptr;
    const MatchedLlmLayer* first_shortconv = nullptr;
    size_t n_gdn_layers = 0;
    size_t n_shortconv_layers = 0;
    uint32_t gdn_conv_dim = 0;
    uint32_t max_seq = 0, n_kv_streams = 0;
    uint64_t kv_stream_bytes = 0;

    bool mrope_used = false;
    const float* freq_factors_ptr = nullptr;
    uint32_t half_R = 0;
    bool has_kq_mask = false, has_kv_rows = false;
    uint32_t mask_cols = 0, kv_rows_slices = 1;
    bool shifted = false;

    LlmEmbeddings input{};
    bool outids_identity = false;
    uint32_t graph_fa_streams = 0, graph_fa_tps = 0;

    void observe(const MatchedLlmLayer& l);
    bool prepare_attention(BackendContext& ctx, const MatchedLlmGraph& g);
    void mirror_attention_from(BackendContext& dst_ctx, const BackendContext& src_ctx,
                               const LlmBatch& src, const MatchedLlmGraph& g);
    void mirror_attention_owned(BackendContext& dst_ctx, const LlmBatch& src,
                                const MatchedLlmGraph& g);
    bool prepare_outputs(BackendContext& ctx, const MatchedLlmGraph& g);
    void prepare_rope(BackendContext& ctx, uint32_t rotary_dim);

    const detail::AttentionMask& mask() const { return *mask_view; }
    uint32_t last_active_kv(const std::vector<uint32_t>& tokens) const;
    void fill_mask(const std::vector<uint32_t>& tokens, uint32_t bucket, float* out) const;
    void upload_wy(BackendContext& ctx, const NeuronLayout& layout) const;
    bool equal_streams(const BackendContext& ctx) const;

private:
    std::optional<detail::AttentionMask> mask_view;
};

} // namespace cv84x6::backend
