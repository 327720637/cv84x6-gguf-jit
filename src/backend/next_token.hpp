#pragma once

#include "context.hpp"

namespace cv84x6::backend {

// The normalized target state is consumed by the draft even when the
// caller requests only a subset of logits. Scatter before cropping rows.
struct NextTokenRows {
    BackendContext& ctx;
    const MatchedLlmGraph& g;
    BufferContext* wbuf0;
    void attach_pending_logits(const ggml_tensor* lt, PendingLogitsEntry&& e);
    void scatter_h_nextn_f32(const float* norm_f32, uint32_t n_rows);
    void materialize_h_nextn_from_ion_norm(const NeuronLayout& nl, uint32_t n_rows);
    void materialize_h_nextn_from_hidden_bf16(const uint16_t* hidden_bf16, uint32_t n_rows);
    void publish(const NeuronLayout& layout);
    void prefill(bool need_h_nextn_all);
};

} // namespace cv84x6::backend
