// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace cv84x6::backend {

using PrefillOutputRows = std::vector<std::pair<uint32_t, uint32_t>>;

// Contiguous chunks and slices of equal streams both list tokens in order.
// Selected output IDs can be repeated or permuted. Preserve the destination
// index of each one, or stop on the first hit if only testing for live rows.
inline bool prefill_output_rows(const std::vector<uint32_t>& tokens,
                                const std::vector<int32_t>& selected,
                                PrefillOutputRows* rows = nullptr) {
    if (rows) rows->clear();
    for (uint32_t i = 0; i < selected.size(); ++i) {
        const auto token = static_cast<uint32_t>(selected[i]);
        const auto it = std::lower_bound(tokens.begin(), tokens.end(), token);
        if (it != tokens.end() && *it == token) {
            if (!rows) return true;
            rows->emplace_back(static_cast<uint32_t>(it - tokens.begin()), i);
        }
    }
    return rows && !rows->empty();
}

} // namespace cv84x6::backend
