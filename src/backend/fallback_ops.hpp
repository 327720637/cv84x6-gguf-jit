#pragma once

#include "ggml.h"

namespace cv84x6::backend {

ggml_status unsupported_fallback(const ggml_tensor* node);

ggml_status copy_or_repeat(const ggml_tensor* dst);
ggml_status depthwise_fallback(const ggml_tensor* dst);
ggml_status binary_fallback(const ggml_tensor* node);
ggml_status add_id_fallback(const ggml_tensor* node);
ggml_status acc_fallback(const ggml_tensor* node);
ggml_status norm_fallback(const ggml_tensor* node);
ggml_status l2_norm_fallback(const ggml_tensor* node);
ggml_status unary_fallback(const ggml_tensor* node);
ggml_status glu_fallback(const ggml_tensor* node);
ggml_status scale_fallback(const ggml_tensor* node);
ggml_status divide_fallback(const ggml_tensor* node);
ggml_status softmax_fallback(const ggml_tensor* node);
ggml_status pad_fallback(const ggml_tensor* node);
ggml_status concat_fallback(const ggml_tensor* node);
ggml_status rope_fallback(const ggml_tensor* node);
ggml_status set_rows_fallback(const ggml_tensor* node);
ggml_status im2col_fallback(const ggml_tensor* node);
ggml_status im2col_3d_fallback(const ggml_tensor* node);
ggml_status conv_3d_fallback(const ggml_tensor* node);
ggml_status conv_transpose_1d_fallback(const ggml_tensor* node);
ggml_status pool_1d_fallback(const ggml_tensor* node);
ggml_status pool_2d_fallback(const ggml_tensor* node);
ggml_status upscale_fallback(const ggml_tensor* node);

ggml_status flash_attention_fallback(const ggml_tensor* node);
ggml_status get_rows_fallback(const ggml_tensor* node);
ggml_status matmul_fallback(const ggml_tensor* node);
ggml_status matmul_id_fallback(const ggml_tensor* node);
ggml_status gdn_fallback(const ggml_tensor* node);
ggml_status ssm_conv_fallback(const ggml_tensor* node);

} // namespace cv84x6::backend
