#pragma once

#include "cv84x6/ggml_graph_plan.hpp"

namespace cv84x6::backend {

struct BackendContext;
struct ConformerBackendState;

ggml_status execute_matched_stft_mel(BackendContext& ctx, const MatchedStftMelGraph& g);
ggml_status execute_matched_conformer_encoder(BackendContext& ctx, const MatchedConformerEncoderGraph& g);
ggml_status execute_matched_streaming_conformer(BackendContext& ctx, const MatchedStreamingConformerGraph& g);
ggml_status execute_matched_rope_encdec_decoder(BackendContext& ctx, const MatchedRopeEncDecDecoderGraph& g);

// Pure-topology RelPos FastConformer encoder & shared-input projection batch
// (audio.cpp Conformer / Parakeet-TDT / NeMo-style encoders).
bool try_execute_relpos_conformer_encoder(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status);
bool try_execute_shared_input_linear_batch(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status);

} // namespace cv84x6::backend
