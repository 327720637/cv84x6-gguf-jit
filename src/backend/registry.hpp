#pragma once

#include "ggml-backend.h"

namespace cv84x6::backend {

ggml_backend_reg& g_reg_obj();
int cv84x6_backend_score();

} // namespace cv84x6::backend
