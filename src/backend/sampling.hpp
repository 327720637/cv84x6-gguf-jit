#pragma once

#include "cv84x6/ggml_graph_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cv84x6::backend {

struct BackendContext;

// Fast NEON BF16 Top-K scan (extracts top-K candidates in descending order, tie-break by smaller id)
struct SampleCand {
    int32_t id = 0;
    float logit = 0.0f;
};

uint32_t argmax_bf16_neon(const uint16_t* logits_bf16, size_t vocab_size);
template<bool RejectNaN = false>
bool bf16_topk_neon(const uint16_t* logits_bf16, size_t vocab_size, size_t k,
                    std::vector<SampleCand>& out);
void execute_bf16_sampling_chain(BackendContext& ctx,
                                 const MatchedLlmGraph& g,
                                 const uint16_t* bf16_logits,
                                 uint32_t vocab_size);

} // namespace cv84x6::backend
