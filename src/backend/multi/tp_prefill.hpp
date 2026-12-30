// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cv84x6/ggml_graph_plan.hpp"
#include "ggml.h"

#include <cstddef>

namespace cv84x6::backend {

// The peer must issue the same CDMA rounds, including the short tail.
// Uneven K or different quantization can change the N tile on one rank.
inline bool tp_same_projection_tiles(const MatchedLlmGraph& a, const MatchedLlmGraph& b) {
    if (a.hidden_size != b.hidden_size || a.layers.size() != b.layers.size()) return false;
    auto same_weight = [](const ggml_tensor* left, const ggml_tensor* right) {
        return left && right && left->type == right->type &&
               left->ne[0] == right->ne[0] && left->ne[1] == right->ne[1];
    };
    for (size_t i = 0; i < a.layers.size(); ++i) {
        const auto& x = a.layers[i];
        const auto& y = b.layers[i];
        if (x.ffn_post_norm_w || y.ffn_post_norm_w || x.out_scale || y.out_scale ||
            x.has_gated_ple || y.has_gated_ple || x.is_gdn != y.is_gdn ||
            x.ffn_size != y.ffn_size || !same_weight(x.w_down, y.w_down))
            return false;
        if (x.is_gdn) {
            if (x.gdn_num_v_heads != y.gdn_num_v_heads || x.gdn_head_dim != y.gdn_head_dim ||
                !same_weight(x.gdn_wout, y.gdn_wout)) return false;
        } else if (x.n_heads != y.n_heads || x.head_dim != y.head_dim ||
                   bool(x.wo_b) != bool(y.wo_b) || !same_weight(x.wo, y.wo)) {
            return false;
        }
    }
    return true;
}

} // namespace cv84x6::backend
