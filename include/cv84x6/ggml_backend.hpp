#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// Standard GGML Backend API v3 entry points for libggml-cv84x6.so
// Loaded automatically by unmodified upstream llama.cpp (v1.2.0+) via:
//   GGML_BACKEND_PATH=/path/to/libggml-cv84x6.so
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cv84x6_reg(void);

#ifdef __cplusplus
}
#endif
