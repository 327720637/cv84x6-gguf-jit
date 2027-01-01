#pragma once

#include "ggml.h"
#include "ggml-backend.h"

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB
struct BackendContext;
struct ConformerBackendState;

void register_conformer_state(ConformerBackendState* state);
void unregister_conformer_state(ConformerBackendState* state);

// Invalidate and reclaim cached audio model slabs/programs bound to a buffer
// that is being freed or overwritten.
void audio_npu_on_buffer_freed(ggml_backend_buffer_t buffer);

// Pure-topology whole-graph & mega-fused audio graph dispatcher.
// Invoked from GraphDispatch::try_audio_encoder() before falling back to sd_exec.
// Fast-rejects non-audio graphs (< 5 us). Returns true if the graph was handled
// (setting out_status), false to let downstream matchers / sd_exec proceed.
bool try_execute_audio_fused_graph(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status);

// Pure-topology 1/2/4-core NPU execution for quantized GGML_OP_MUL_MAT_ID on
// device-resident repacked MoE expert banks (both moe_sliced and legacy layouts).
// Returns true if executed on NPU, false to fall back to CPU cleanly.
bool try_execute_mul_mat_id_npu(const ggml_tensor* node);

// Pure-topology 1/2/4-core NPU execution for 2D quantized or float GGML_OP_MUL_MAT
// that bypassed fused graph segments (e.g. non-16-aligned N_out or bias).
// Returns true if executed on NPU, false to fall back to CPU cleanly.
bool try_execute_quant_linear_npu(const ggml_tensor* node);
bool try_execute_float_linear_npu(const ggml_tensor* node);
#endif

} // namespace cv84x6::backend
