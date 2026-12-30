#pragma once

#include "cv84x6/jit_qwen4_primitives.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <cstdint>
#include <utility>
#include <vector>

namespace cv84x6::detail {

// KV writeback finishes before selection. Each group now reads the same
// archive and writes disjoint query rows. Reorder whole groups to reuse a
// plan, never cells within a group. A partly filled last group stays intact.
struct QsaBatch {
    uint32_t first;
    uint32_t count;
    uint32_t width;
    bool indexed;
};

// Upper bound on per-row attention mask columns needed by sparse QSA prefill.
// When dense QSA prefill is disabled (kv_bucket > dense_cap) and every group's
// worst-case aligned union is strictly below the 3/4 gather threshold,
// sparse_attention is guaranteed to take the indexed-gather path where total
// queued or per-batch mask elements never exceed M * group_cap.
inline uint32_t qsa_sparse_mask_span(uint32_t M, uint32_t kv_bucket,
                                     uint32_t qsa_top_k, uint32_t qsa_kpool) {
    const uint32_t dense_cap = (M >= 64u) ? 16384u : 4096u;
    if (M == 0u || kv_bucket <= dense_cap || kv_bucket <= 4096u || qsa_kpool < 2u || qsa_top_k == 0u) {
        return kv_bucket;
    }
    const uint32_t n_group = (M <= 8u) ? 1u : 8u;
    const uint32_t eff_group = std::min(M, n_group);
    const uint64_t top_k_pools = static_cast<uint64_t>(qsa_top_k / qsa_kpool);
    const uint64_t per_tok = top_k_pools * qsa_kpool + (qsa_kpool - 1u);
    const uint64_t raw_cap = static_cast<uint64_t>(eff_group) * per_tok;
    const uint64_t group_cap = ((std::max<uint64_t>(64u, raw_cap) + 63u) / 64u) * 64u;
    const uint64_t gather_thresh = (static_cast<uint64_t>(kv_bucket) * 3u) / 4u;
    if (group_cap < gather_thresh) {
        return static_cast<uint32_t>(group_cap);
    }
    return kv_bucket;
}

inline std::vector<QsaBatch> batch_qsa_groups(std::vector<QsaGroupSelection>& groups,
                                               uint32_t full_width, bool combine) {
    auto width = [=](const QsaGroupSelection& g) {
        return g.n_sel_aligned < (full_width * 3u) / 4u ? g.n_sel_aligned : full_width;
    };
    if (combine) {
        std::sort(groups.begin(), groups.end(), [&](const auto& a, const auto& b) {
            if (width(a) != width(b)) return width(a) < width(b);
            if (a.tok_count != b.tok_count) return a.tok_count < b.tok_count;
            return a.tok_begin < b.tok_begin;
        });
    }
    std::vector<QsaBatch> batches;
    for (uint32_t i = 0; i < groups.size();) {
        const auto w = width(groups[i]);
        uint32_t count = 1;
        while (combine && count < 4 && i + count < groups.size() &&
               width(groups[i + count]) == w && groups[i + count].tok_count == groups[i].tok_count) {
            ++count;
        }
        // Restrict the cache to three variants for a given shape.
        if (count == 3) count = 2;
        batches.push_back({i, count, w, w != full_width});
        i += count;
    }
    return batches;
}

// The same pool cell can appear more than once, including in the padded
// tail. Require every referenced row to be independent of the pending write.
inline bool qsa_pool_settled(const std::vector<int32_t>& cells, const std::vector<int64_t>& writes) {
    if (writes.size() > 8u) return false;
    return std::none_of(writes.begin(), writes.end(), [&](int64_t cell) {
        return std::find(cells.begin(), cells.end(), cell) != cells.end();
    });
}

struct PoolUpdate {
    size_t begin;
    size_t end;
};

// Device row p stores the pooled key for cells[p], followed by zero padding.
// A repeated cell id does not imply a hit if its pooled value was rewritten.
// Include all aliases, including dummy cells, and coalesce into one upload.
inline PoolUpdate qsa_pool_update(const std::vector<int32_t>& previous,
                                  const std::vector<int32_t>& cells,
                                  const std::vector<int64_t>& rewritten,
                                  size_t padded_rows) {
    // On shrink also clear the visible padding. A large rewrite is cheaper
    // to stream than to probe once per changed id and row.
    if (previous.empty() || previous.size() > cells.size() || rewritten.size() > 8u) {
        return {0, padded_rows};
    }
    auto unchanged = [&](size_t i) {
        return previous[i] == cells[i] &&
               std::find(rewritten.begin(), rewritten.end(), cells[i]) == rewritten.end();
    };
    size_t first = 0;
    while (first < previous.size() && unchanged(first)) ++first;
    size_t last = cells.size();
    if (last == previous.size()) {
        while (last > first && unchanged(last - 1)) --last;
    }
    // Growth can expose old contents above the previous padded length.
    return {first, previous.size() == cells.size() ? last : padded_rows};
}

// Both dense and packed masks must choose exactly the same cells, including
// the tie at the last visible pool. Each worker owns its rank scratch.
template <class Include>
inline void select_qsa_row(const float* scores_f32, const int32_t* pool_idxs, const int32_t* tail_idxs,
                           size_t m, uint32_t n_pool, uint32_t kpool, uint32_t top_k_pools,
                           std::vector<uint64_t>& order, Include include) {
    const uint32_t n_tail = kpool - 1u;
    if (top_k_pools) {
        const float* row = scores_f32 + size_t(m) * n_pool;
        // Order by descending score then ascending pool ID. Normalize
        // signed zero and omit masked rows before partitioning: they
        // always rank below every valid score. Keep all mantissa bits.
        uint32_t valid = 0;
        for (uint32_t j = 0; j < n_pool; ++j) {
            const float score = row[j];
            if (score < -1e6f) continue;
            uint32_t bits = 0;
            std::memcpy(&bits, row + j, sizeof(bits));
            if ((bits & 0x7F800000u) == 0x7F800000u) throw std::domain_error("invalid QSA score");
            if (bits == 0x80000000u) bits = 0u;
            const uint32_t rank = (bits & 0x80000000u) ? bits : (~bits ^ 0x80000000u);
            order[valid++] = (uint64_t(rank) << 32) | j;
        }
        const uint32_t count = std::min(valid, top_k_pools);
        if (count < valid)
            std::nth_element(order.begin(), order.begin() + count, order.begin() + valid);
        for (uint32_t k = 0; k < count; ++k) {
            const auto* cells = pool_idxs + size_t(uint32_t(order[k])) * kpool;
            for (uint32_t j = 0; j < kpool; ++j) include(cells[j]);
        }
    }
    if (tail_idxs) {
        const int32_t* trow = tail_idxs + size_t(m) * n_tail;
        for (uint32_t j = 0; j < n_tail; ++j) include(trow[j]);
    }
}

// A dense FA plan consumes physical columns. No union, run list or
// intermediate compact mask is needed to write the selected columns.
inline void qsa_dense_mask(WorkerPool& workers, const float* scores, const int32_t* pool,
                           const int32_t* tail, uint32_t rows, uint32_t pools, uint32_t kpool,
                           uint32_t top_k, uint32_t capacity, uint32_t width, float* mask) {
    if (!mask || !width || kpool < 2u || (pools && (!scores || !pool)))
        throw std::invalid_argument("invalid dense pool mask");
    const uint32_t limit = std::min(capacity, width);
    const uint32_t count = std::min(pools, top_k / kpool);
    workers.parallel_for(rows, 8u, [&](size_t first, size_t end) {
        std::vector<uint64_t> order(pools);
        for (size_t m = first; m < end; ++m) {
            float* row = mask + m * width;
            std::fill_n(row, width, -1e9f);
            select_qsa_row(scores, pool, tail, m, pools, kpool, count, order, [&](int32_t id) {
                if (id >= 0 && uint32_t(id) < limit) row[id] = 0.0f;
            });
        }
    }, WorkerPool::host_workers());
}

// Fast zero-alloc single-row QSA top-K selection for M=1 decode (direct_archive).
// Produces the exact sorted, deduplicated physical cell list matching qsa_select_top_k_groups.
inline void select_qsa_single_row(const float* scores, const int32_t* pool, const int32_t* tail,
                                  uint32_t pools, uint32_t kpool, uint32_t top_k, uint32_t capacity,
                                  std::vector<uint64_t>& order, std::vector<uint32_t>& out_cells) {
    if (kpool < 2u || (pools && (!scores || !pool))) {
        throw std::invalid_argument("invalid single-row QSA selection");
    }
    const uint32_t top_k_pools = std::min<uint32_t>(pools, top_k / kpool);
    if (order.size() < pools) order.resize(pools);
    out_cells.clear();
    out_cells.reserve(static_cast<size_t>(top_k_pools) * kpool + (kpool - 1u));
    select_qsa_row(scores, pool, tail, 0u, pools, kpool, top_k_pools, order, [&](int32_t id) {
        if (id >= 0 && static_cast<uint32_t>(id) < capacity) {
            out_cells.push_back(static_cast<uint32_t>(id));
        }
    });
    std::sort(out_cells.begin(), out_cells.end());
    out_cells.erase(std::unique(out_cells.begin(), out_cells.end()), out_cells.end());
}

inline void expand_qsa_mask(const QsaGroupSelection& group, uint32_t width, float* mask) {
    for (uint32_t t = 0; t < group.tok_count; ++t) {
        float* row = mask + size_t(t) * width;
        const auto* src = group.local_mask.data() + size_t(t) * group.n_sel_aligned;
        std::fill_n(row, width, -1e9f);
        for (const auto& run : group.runs) {
            if (run.cell_start >= width) break;
            const uint32_t len = std::min(run.cell_len, width - run.cell_start);
            std::copy_n(src + run.dst_offset, len, row + run.cell_start);
        }
    }
}

// Split only between groups. Keep the same top-K, ties, sorted cells and
// membership mask as the serial implementation, including the partial tail.
inline std::vector<QsaGroupSelection> select_qsa_groups(
    WorkerPool& workers, const float* scores, const int32_t* pool, const int32_t* tail,
    uint32_t rows, uint32_t pools, uint32_t kpool, uint32_t top_k,
    uint32_t capacity, uint32_t group_size) {
    if (!group_size || rows / group_size < 4u || !pools || !scores || !tail || kpool < 2u) {
        return qsa_select_top_k_groups(scores, pool, tail, rows, pools, kpool, top_k, capacity, group_size);
    }
    const size_t count = 1 + (rows - 1u) / group_size;
    std::vector<QsaGroupSelection> result(count);
    workers.parallel_for(count, 2u, [&](size_t begin, size_t end) {
        const size_t first = begin * group_size;
        const size_t last = std::min<size_t>(rows, end * group_size);
        auto part = qsa_select_top_k_groups(scores + first * pools, pool, tail + first * (kpool - 1u),
            static_cast<uint32_t>(last - first), pools, kpool, top_k, capacity, group_size);
        for (auto& gs : part) {
            gs.tok_begin += static_cast<uint32_t>(first);
            result[begin++] = std::move(gs);
        }
    }, WorkerPool::host_workers());
    return result;
}

} // namespace cv84x6::detail
