#pragma once

#include "cv84x6/ggml_graph_plan.hpp"

namespace cv84x6::backend {

struct BackendContext;
struct ConformerBackendState;

ggml_status execute_matched_stft_mel(BackendContext& ctx, const MatchedStftMelGraph& g);
ggml_status execute_matched_conformer_encoder(BackendContext& ctx, const MatchedConformerEncoderGraph& g);
ggml_status execute_matched_streaming_conformer(BackendContext& ctx, const MatchedStreamingConformerGraph& g);
ggml_status execute_matched_rope_encdec_decoder(BackendContext& ctx, const MatchedRopeEncDecDecoderGraph& g);

} // namespace cv84x6::backend
