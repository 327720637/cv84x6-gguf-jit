#pragma once

#include "ggml.h"

namespace cv84x6::backend {

struct BackendStats;

ggml_status execute_fallback_node(BackendStats& stats, const ggml_tensor* node);

} // namespace cv84x6::backend
