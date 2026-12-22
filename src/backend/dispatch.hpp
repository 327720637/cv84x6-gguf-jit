#pragma once

#include "ggml-backend.h"

namespace cv84x6::backend {

ggml_status cv84x6_backend_graph_compute(ggml_backend_t backend, ggml_cgraph* cgraph);

} // namespace cv84x6::backend
