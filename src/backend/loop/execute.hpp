#pragma once

#include "backend/context.hpp"
#include "cv84x6/ggml_graph_plan.hpp"

namespace cv84x6::backend {

// Unified 1/2/4-core NPU executor for pure-topology Loop Transformer graphs
// (depth-attention residuals, cross-pass low-rank controllers, residual causal
// shortconv with optional dynamic per-head taps, NoPE indexed relative-bias
// FlashAttention with zero sink + sigmoid output gate, and SiTU Sparse MoE).
ggml_status execute_matched_loop_graph(BackendContext& ctx, const MatchedLoopGraph& g);

} // namespace cv84x6::backend
