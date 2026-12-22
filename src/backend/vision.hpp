#pragma once

#include "cv84x6/ggml_graph_plan.hpp"

namespace cv84x6::backend {

struct BackendContext;

ggml_status execute_matched_vit_graph(BackendContext& ctx,
                                           const MatchedVitGraph& g);
ggml_status execute_matched_vision_mlp(BackendContext& ctx,
                                            const MatchedVisionMlp& m);
ggml_status execute_matched_vision_resampler(BackendContext& ctx,
                                                  const MatchedVisionResampler& r);
bool try_execute_bf16_matmul_npu(BackendContext& ctx, const ggml_tensor* node);

} // namespace cv84x6::backend
