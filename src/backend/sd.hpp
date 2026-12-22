#pragma once

#include "ggml-backend.h"

namespace cv84x6::backend {

struct BackendContext;

namespace sd_exec {
struct SdRuntimeState;
void on_buffer_freed(ggml_backend_buffer_t buffer);
void release_state(BackendContext& ctx);
bool try_execute_sd_single_op_fallback(const ggml_tensor* node, ggml_status& out_status);
bool try_execute_diffusion_2d_graph(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status);
} // namespace sd_exec

} // namespace cv84x6::backend
