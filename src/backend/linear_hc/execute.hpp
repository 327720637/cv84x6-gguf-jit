#pragma once

#include "backend/context.hpp"
#include "cv84x6/ggml_graph_plan.hpp"

namespace cv84x6::backend {

// Unified 1/2/4-core NPU executor for linear multi-stream Hyper-Connection LLM graphs
// (multi-buffer TPU+VPP weight binding, GDP recurrent attention, NoPE MQA + Direct
// Lightning Indexer, attention-only layers, soft-capped ReLU^2 dense & Latent Shortcut MoE).
ggml_status execute_matched_linear_hc_llm_graph(BackendContext& ctx, const MatchedLlmGraph& g);

} // namespace cv84x6::backend
