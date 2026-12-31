#pragma once

#include "ggml-backend.h"

namespace cv84x6::backend {

bool cv84x6_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor* op);
bool cv84x6_dev_offload_op(ggml_backend_dev_t dev, const ggml_tensor* op);

// Shared with CPU execution so unsupported layouts fail closed.

const char* safe_op_name(ggml_op op);
bool fallback_float(ggml_type type);
bool supports_copy(const ggml_tensor* dst);
bool supports_repeat(const ggml_tensor* dst);
bool supports_depthwise(const ggml_tensor* dst);
bool supports_hc(const ggml_tensor* dst);
bool readable_quant(const ggml_tensor* t);
bool supports_indexer(const ggml_tensor* dst);
bool supports_bilinear(const ggml_tensor* dst);
bool supports_rope(const ggml_tensor* dst);
bool supports_attention_fallback_shape(const ggml_tensor* dst);
bool supports_attention(const ggml_tensor* dst);
bool supports_gdn(const ggml_tensor* dst);

// TOP_K_MASK and the internal list/mask operation share selection rules.
// Only the latter packs rows into groups and reserves slots for padding.
struct TopSelection {
    const ggml_tensor *mask, *top, *score, *blocks, *extra;
    int64_t cells, group, width, picks, extras;

    explicit TopSelection(const ggml_tensor* dst);
    bool valid(const ggml_tensor* dst) const;
};

} // namespace cv84x6::backend
