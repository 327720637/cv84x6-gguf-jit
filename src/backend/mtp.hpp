#pragma once

#include "cv84x6/jit_mtp.hpp"

namespace cv84x6::backend {

struct BackendContext;

ggml_status execute_matched_mtp_graph(BackendContext& ctx,
                                           const MatchedMtpGraph& m);

ggml_status execute_matched_assistant_mtp_graph(BackendContext& ctx,
                                                     const MatchedMtpGraph& m);

} // namespace cv84x6::backend
