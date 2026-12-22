#pragma once

#include "context.hpp"

namespace cv84x6::backend {

const CachedCgraphLlmEntry* lookup_cgraph_llm_cache(BackendContext& ctx,
                                                    ggml_cgraph* cgraph,
                                                    int n_nodes);
const CachedCgraphLlmEntry& insert_cgraph_llm_cache(BackendContext& ctx,
                                                    ggml_cgraph* cgraph,
                                                    int n_nodes,
                                                    int prefix_end,
                                                    MatchedLlmGraph&& matched);
const CachedCgraphMtpEntry* lookup_cgraph_mtp_cache(BackendContext& ctx,
                                                    ggml_cgraph* cgraph,
                                                    int n_nodes);
const CachedCgraphMtpEntry& insert_cgraph_mtp_cache(BackendContext& ctx,
                                                    ggml_cgraph* cgraph,
                                                    int n_nodes,
                                                    int prefix_end,
                                                    MatchedMtpGraph&& matched);

} // namespace cv84x6::backend
