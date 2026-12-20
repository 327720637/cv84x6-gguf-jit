#pragma once

#include "cv84x6/types.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace cv84x6::detail {

// Only +0 and FP16 -infinity are interchangeable with a generated bias.
// Keep negative zero, finite additives and other bit patterns on the
// original conversion path. The two OR reductions vectorize on AArch64.
inline bool causal_row(const uint16_t* mask, uint32_t visible, uint32_t cols) {
    if (visible > cols) return false;
    uint32_t mismatch = 0;
    for (uint32_t i = 0; i < visible; ++i) mismatch |= mask[i];
    for (uint32_t i = visible; i < cols; ++i) mismatch |= mask[i] ^ 0xfc00u;
    return mismatch == 0;
}

// Non-owning view over one validated GGML batch. Row indices refer to
// the original tokens even when a worker handles a subset of the batch.
class AttentionMask {
    const int64_t* writes;
    const uint16_t* mask;
    const int32_t* map;
    uint32_t capacity, stride, cols, rows_per_slice;

    uint32_t local(uint32_t token) const { return uint32_t(writes[token] % capacity); }
    const int32_t* slice(uint32_t token) const {
        return map + size_t(token / rows_per_slice) * stride;
    }
    static float bias(uint16_t h) {
        // Every finite half is strictly greater than -1e9.
        return (h & 0x7c00u) == 0x7c00u ? -1e9f : f16_to_f32(h);
    }

public:
    AttentionMask(const int64_t* cells, const uint16_t* values, const int32_t* indices,
                  uint32_t max_seq, uint32_t width, uint32_t tokens, uint32_t slices)
        : writes(cells), mask(values), map(indices), capacity(max_seq),
          stride(width), cols(width), rows_per_slice(tokens / slices) {
        // A padded identity map is common in shared KV. Validate it once,
        // then avoid M full scatter passes and M redundant visibility scans.
        if (map && slices == 1) {
            uint32_t n = 0;
            while (n < width && uint32_t(map[n]) == n) ++n;
            uint32_t j = n;
            while (j < width && map[j] == -1) ++j;
            if (j == width) {
                cols = n;
                map = nullptr;
            }
        }
    }

    bool simple_decode(uint32_t cell, int32_t pos) const {
        return !mask || (!map && cell == uint32_t(pos) && cell < cols &&
                         causal_row(mask, cell + 1, cols));
    }

    template<class TokenAt>
    uint32_t last(size_t count, TokenAt token_at) const {
        uint32_t end = 0;
        for (size_t i = 0; i < count; ++i) end = std::max(end, local(token_at(i)));
        if (!mask || (!map && end + 1 >= cols)) return end;
        for (size_t i = 0; i < count; ++i) {
            const auto token = token_at(i);
            const auto* row = mask + size_t(token) * stride;
            if (map) {
                const auto* cells = slice(token);
                for (uint32_t j = 0; j < cols; ++j) {
                    if (cells[j] >= 0 && uint32_t(cells[j]) > end && f16_to_f32(row[j]) > -1e4f)
                        end = uint32_t(cells[j]);
                }
            } else {
                for (uint32_t j = cols; j > end + 1; --j) {
                    if (f16_to_f32(row[j - 1]) > -1e4f) {
                        end = j - 1;
                        break;
                    }
                }
            }
        }
        return std::min(end, capacity - 1);
    }

    void fill(uint32_t token, uint32_t bucket, float* dst) const {
        const auto* row = mask ? mask + size_t(token) * stride : nullptr;
        if (row && map) {
            std::fill_n(dst, bucket, -1e9f);
            const auto* cells = slice(token);
            for (uint32_t j = 0; j < cols; ++j) {
                if (cells[j] >= 0 && uint32_t(cells[j]) < bucket) dst[cells[j]] = bias(row[j]);
            }
            return;
        }
        const uint32_t n = row ? std::min(cols, bucket) : bucket;
        // Detect the two common layouts (bidirectional and causal) using
        // a boundary hint. Always verify the full row before replacing it.
        const uint32_t end = row && n && row[n - 1] == 0 ? n : std::min(n, local(token) + 1u);
        if (!row || causal_row(row, end, n)) {
            std::fill_n(dst, end, 0.f);
            std::fill(dst + end, dst + bucket, -1e9f);
        } else {
            for (uint32_t j = 0; j < n; ++j) dst[j] = bias(row[j]);
            std::fill(dst + n, dst + bucket, -1e9f);
        }
    }
};

} // namespace cv84x6::detail
