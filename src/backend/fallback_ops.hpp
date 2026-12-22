#pragma once

#include "ggml.h"

namespace cv84x6::backend {

ggml_status unsupported_fallback(const ggml_tensor* node);

ggml_status flash_attention_fallback(const ggml_tensor* node);
ggml_status get_rows_fallback(const ggml_tensor* node);
ggml_status matmul_fallback(const ggml_tensor* node);
ggml_status matmul_id_fallback(const ggml_tensor* node);
ggml_status gdn_fallback(const ggml_tensor* node);
ggml_status ssm_conv_fallback(const ggml_tensor* node);

} // namespace cv84x6::backend
