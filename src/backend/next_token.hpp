#pragma once

#include "context.hpp"

namespace cv84x6::backend {

// The normalized target state is consumed by the draft even when the
// caller requests only a subset of logits. Scatter before cropping rows.
struct NextTokenRows {
    BackendContext& ctx;
    const MatchedLlmGraph& g;
    BufferContext* wbuf0;
    enum class HeadPolicy { Dense, MoE };
    void ready(HeadPolicy policy);
    ggml_status finish_prefill(BareRuntime& rt, HeadPolicy policy);
    OutputHeadConfig head_config(const RepackedTensorInfo& meta, uint32_t rows, uint64_t hidden,
                                 uint64_t norm) const;
    MultiFullnetRequest head_request(const detail::StaticProgram& program) const;
    void sample(uint32_t n_rows_avail, HeadPolicy policy);
    void greedy(uint32_t n_rows_avail, uint32_t vocab);
    void attach_pending_logits(const ggml_tensor* lt, PendingLogitsEntry&& e);
    void scatter_h_nextn_f32(const float* norm_f32, uint32_t n_rows);
    void materialize_h_nextn_from_ion_norm(const NeuronLayout& nl, uint32_t n_rows);
    void materialize_h_nextn_from_hidden_bf16(const uint16_t* hidden_bf16, uint32_t n_rows);
    void publish(const NeuronLayout& layout);
    void prefill(bool need_h_nextn_all);
    void write_stage_hidden_from_ion(const NeuronLayout& nl, uint32_t n_rows);
    void write_stage_hidden_from_bf16(const uint16_t* hidden_bf16, uint32_t n_rows);
};

} // namespace cv84x6::backend
