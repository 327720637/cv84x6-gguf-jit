#pragma once

#include "cv84x6/gguf.hpp"
#include "parallel.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace cv84x6::detail {

// Materialize only requested rows. Each worker remembers the destination
// of a recent row in its own range. Compare full signed IDs on hits, so
// collisions only cause a fresh lookup. The table dies with this batch.
inline void gather_embedding_rows(WorkerPool& pool, const uint8_t* table,
                                  uint64_t rows, size_t stride, GgmlType type,
                                  const int32_t* ids, uint32_t count, uint32_t width,
                                  float scale, uint16_t* dst, bool reuse = true) {
    size_t elems, bytes;
    ggml_type_block_info(type, elems, bytes);
    if (!table || !ids || !dst || !width || width % elems || stride < width / elems * bytes)
        throw std::invalid_argument("invalid row lookup");
    const auto range = [&](size_t begin, size_t end) {
        const size_t row_bytes = size_t(width) * sizeof(uint16_t);
        constexpr unsigned bits = 10;
        std::array<uint32_t, 1u << bits> recent;
        const bool cache = reuse && count >= 96;
        if (cache) recent.fill(UINT32_MAX);
        for (size_t i = begin; i < end; ++i) {
            const int32_t id = ids[i];
            auto* out = dst + i * width;
            if (id < 0 || uint64_t(id) >= rows) {
                std::memset(out, 0, row_bytes);
                continue;
            }
            if (cache) {
                auto& prev = recent[(uint32_t(id) * 0x9e3779b9u) >> (32 - bits)];
                if (prev != UINT32_MAX && ids[prev] == id) {
                    std::memcpy(out, dst + size_t(prev) * width, row_bytes);
                    continue;
                }
                prev = uint32_t(i);
            }
            dequantize_raw_to_bf16(table + size_t(id) * stride, width, type, out, scale);
        }
    };
    if (count < 32) range(0, count);
    else pool.parallel_for(count, 16u, range);
}

} // namespace cv84x6::detail
