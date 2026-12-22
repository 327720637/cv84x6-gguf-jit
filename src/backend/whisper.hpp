#pragma once

#include "cv84x6/ggml_graph_plan.hpp"
#include "cv84x6/jit_audio_encdec.hpp"

namespace cv84x6::backend {

struct BackendContext;

ggml_status execute_matched_conv1d_stem(BackendContext& ctx,
                                             const MatchedConv1dStemGraph& g);
ggml_status execute_matched_audio_encoder(BackendContext& ctx,
                                               const MatchedAudioEncoderGraph& g);
ggml_status execute_matched_cross_kv(BackendContext& ctx,
                                          const MatchedCrossKvGraph& g);
ggml_status execute_matched_encdec_decoder(BackendContext& ctx,
                                                const MatchedEncDecDecoderGraph& g);

} // namespace cv84x6::backend
