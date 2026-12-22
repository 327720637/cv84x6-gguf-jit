#pragma once

#include "cv84x6/ggml_graph_plan.hpp"

namespace cv84x6::backend {

struct BackendContext;

bool is_shortconv_or_embdnorm_llm(const MatchedLlmGraph& g);
ggml_status execute_matched_bidir_encoder_graph(BackendContext& ctx,
                                                            const MatchedBidirEncoderGraph& g);
ggml_status execute_matched_shortconv_llm_graph(BackendContext& ctx,
                                                            const MatchedLlmGraph& g);

} // namespace cv84x6::backend
