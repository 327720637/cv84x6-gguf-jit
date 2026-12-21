#pragma once

#include "cv84x6/gguf.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace cv84x6::detail {

// Materialize only requested rows. For huge disk-backed tables (e.g. mmap'd
// out-of-RAM per-layer tables), sort valid row IDs ascending and fan out across
// host CPU workers so page faults issue in sequential storage order with full
// queue depth, deduplicating repeated IDs across the whole batch.
inline void gather_embedding_rows(WorkerPool& pool, const uint8_t* table,
                                  uint64_t rows, size_t stride, GgmlType type,
                                  const int32_t* ids, uint32_t count, uint32_t width,
                                  float scale, uint16_t* dst, bool reuse = true,
                                  size_t sort_threshold_bytes = (64ull << 20)) {
    size_t elems, bytes;
    ggml_type_block_info(type, elems, bytes);
    if (!table || !ids || !dst || !width || width % elems || stride < width / elems * bytes)
        throw std::invalid_argument("invalid row lookup");
    if (!count) return;

    const size_t row_bytes = size_t(width) * sizeof(uint16_t);
    const bool large_table = rows > 0 && stride > 0 &&
        (sort_threshold_bytes == 0 || rows >= (sort_threshold_bytes + stride - 1u) / stride);

    if (large_table && count >= 2u) {
        struct Entry {
            int32_t id;
            uint32_t pos;
        };
        std::vector<Entry> valid;
        valid.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            const int32_t id = ids[i];
            if (id < 0 || uint64_t(id) >= rows) {
                std::memset(dst + size_t(i) * width, 0, row_bytes);
            } else {
                valid.push_back({id, i});
            }
        }
        if (valid.empty()) return;
        std::sort(valid.begin(), valid.end(), [](const Entry& a, const Entry& b) {
            return a.id < b.id;
        });

        if (reuse) {
            std::vector<uint32_t> run_starts;
            run_starts.reserve(valid.size() + 1u);
            run_starts.push_back(0u);
            for (uint32_t i = 1; i < valid.size(); ++i) {
                if (valid[i].id != valid[i - 1u].id) run_starts.push_back(i);
            }
            const size_t n_unique = run_starts.size();
            run_starts.push_back(static_cast<uint32_t>(valid.size()));
            auto work = [&](size_t ub, size_t ue) {
                for (size_t u = ub; u < ue; ++u) {
                    const uint32_t s = run_starts[u];
                    const uint32_t e = run_starts[u + 1u];
                    const int32_t id = valid[s].id;
                    auto* leader = dst + size_t(valid[s].pos) * width;
                    dequantize_raw_to_bf16(table + size_t(id) * stride, width, type, leader, scale);
                    for (uint32_t k = s + 1u; k < e; ++k) {
                        std::memcpy(dst + size_t(valid[k].pos) * width, leader, row_bytes);
                    }
                }
            };
            pool.parallel_for(n_unique, 1u, work, WorkerPool::host_workers());
        } else {
            auto work = [&](size_t b, size_t e) {
                for (size_t k = b; k < e; ++k) {
                    const auto& ent = valid[k];
                    dequantize_raw_to_bf16(table + size_t(ent.id) * stride, width, type,
                                           dst + size_t(ent.pos) * width, scale);
                }
            };
            pool.parallel_for(valid.size(), 1u, work, WorkerPool::host_workers());
        }
        return;
    }

    const auto range = [&](size_t begin, size_t end) {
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
    else pool.parallel_for(count, 16u, range, WorkerPool::host_workers());
}

} // namespace cv84x6::detail
