// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "sharding.hpp"
#include "backend/buffer.hpp"

namespace cv84x6::backend {

inline const ggml_tensor* remap_tensor_for_rank(const ggml_tensor* t, size_t rank) {
    if (!t || !t->buffer) return t;
    BufferContext* bc = find_buffer(t->buffer);
    if (!bc || !bc->multi) return t;
    return bc->multi->rank_tensor(t, bc->offset_of(t), rank);
}

// The row store can receive its first write from the target. In this case
// no tensor upload or cache clear has triggered placement yet.
inline const ggml_tensor* nextn_store_on_rank_zero(const ggml_tensor* t) {
    if (!t || !t->buffer) return t;
    auto* bc = find_buffer(t->buffer);
    if (!bc || !bc->multi) return t;
    bc->multi->finalize_layout();
    const auto* physical = bc->multi->rank_tensor(t, bc->offset_of(t), 0);
    if (physical == t) throw std::runtime_error("unplaced next-token row store");
    return physical;
}

} // namespace cv84x6::backend
