#pragma once

#include "context.hpp"
#include "cv84x6/ggml_graph_plan.hpp"

namespace cv84x6::backend {

struct TdnnBackendState;

ggml_status execute_matched_conv_tdnn_pool(BackendContext& ctx, const MatchedConvTdnnPoolGraph& g);

} // namespace cv84x6::backend
