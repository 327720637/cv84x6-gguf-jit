#include "cv84x6/ggml_backend.hpp"
#include "backend/registry.hpp"
#include "ggml-backend-impl.h"

extern "C" {

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cv84x6_reg(void) {
    return &cv84x6::backend::g_reg_obj();
}

} // extern "C"

GGML_BACKEND_DL_IMPL(ggml_backend_cv84x6_reg)
GGML_BACKEND_DL_SCORE_IMPL(cv84x6::backend::cv84x6_backend_score)
