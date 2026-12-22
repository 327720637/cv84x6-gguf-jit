#pragma once

#include "ggml-backend.h"

namespace cv84x6::backend::sd_exec {

void on_buffer_freed(ggml_backend_buffer_t buffer);

} // namespace cv84x6::backend::sd_exec
