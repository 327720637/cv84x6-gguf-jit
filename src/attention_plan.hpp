#pragma once

#include "cv84x6/jit_ops.hpp"
#include "attention_mask.hpp"

#include <algorithm>
#include <stdexcept>

namespace cv84x6::detail {

// The input indices are absolute cells in the unified cache. Runs index the
// local token pack, including when a mixed batch visits cells out of order.
template<class CellAt>
std::vector<KvWriteRun> kv_write_runs(uint32_t rows, CellAt cell_at) {
    std::vector<KvWriteRun> runs;
    for (uint32_t first = 0; first < rows;) {
        const auto cell = static_cast<uint64_t>(cell_at(first));
        uint32_t end = first + 1;
        while (end < rows && static_cast<uint64_t>(cell_at(end)) == cell + (end - first)) ++end;
        runs.push_back({first, end - first, cell});
        first = end;
    }
    return runs;
}

// Each upstream slice is sorted in increasing physical cell order with a
// trailing -1 pad. An isolated late arrival may still have gaps or an offset.
inline bool displaced_slice(const int32_t* map, uint32_t stride) {
    if (!map || !stride) return false;
    if (map[0] != 0) return map[0] > 0;
    const auto* end = std::partition_point(map, map + stride, [](int32_t cell) { return cell >= 0; });
    return end[-1] != end - map - 1;
}

// Even a contiguous physical prefix can be a permutation after the last
// hole is filled. Count non-identity writes as they occur, so normal decode
// does not need a second scan of the whole context on every token.
struct KvPositions {
    std::vector<int32_t> at;
    size_t shifted = 0;

    void clear() {
        at.clear();
        shifted = 0;
    }

    bool update(uint32_t capacity, const std::vector<int64_t>& writes,
                const std::vector<int32_t>& positions) {
        if (at.size() != capacity) {
            at.assign(capacity, -1);
            shifted = 0;
        }
        // k_idxs and the position tensor were validated against one KV
        // stream by the caller. Only consume the temporal axis of M-RoPE.
        for (size_t i = 0; i < writes.size(); ++i) {
            const int64_t cell = writes[i];
            auto& prev = at[cell];
            if (prev >= 0 && prev != cell) --shifted;
            prev = positions[i];
            if (prev >= 0 && prev != cell) ++shifted;
        }
        return shifted != 0;
    }
};

// A gather writes one local row to each lane before advancing its row
// offset. Use the very same permutation for archive and per-stream views.
inline void stripe_kv_rows(const uint32_t* cells, uint32_t n, uint32_t bucket,
                           uint32_t pad, uint32_t* indices) {
    if (n > bucket || bucket % kNpuNum || (n && !cells) || !indices)
        throw std::invalid_argument("invalid KV gather rows");
    for (uint32_t lane = 0; lane < kNpuNum; ++lane) {
        auto* dst = indices + lane * (bucket / kNpuNum);
        for (uint32_t j = lane; j < bucket; j += kNpuNum)
            *dst++ = j < n ? cells[j] : pad;
    }
}

// A shared physical cache interleaves unrelated streams. Build a per-stream
// view once per batch and use it at all attention layers. Keep the original
// path for additive masks, shared writes (verify) or an invalid mapping.
struct DecodeRows {
    std::vector<uint32_t> cells;
    uint32_t offsets[GqaAttentionConfig::kMaxTagStreams + 1]{};
    uint32_t rows = 0;
    uint32_t longest = 0;

    // A new request can fill holes *before* an earlier physical prefix.
    // Attention is mathematically permutation invariant, but the BF16 dot
    // products and reductions are not. Restore serial order only for a
    // complete permutation of [0,n). Unknown/restored or repeated positions
    // (e.g. image patches) keep the order supplied by the graph. Never
    // change membership or the physical addresses used for writes.
    void chronological(const std::vector<int32_t>& positions, std::vector<uint32_t>* columns = nullptr) {
        if (positions.empty() || (columns && columns->size() != cells.size())) return;
        std::vector<uint32_t> index, scratch;
        for (uint32_t s = 0; s < rows; ++s) {
            const uint32_t begin = offsets[s], n = offsets[s + 1] - begin;
            if (n < 2 || cells[begin + n - 1] >= positions.size()) continue;
            uint32_t i = 0;
            while (i < n && uint32_t(positions[cells[begin + i]]) == i) ++i;
            if (i == n) continue;
            index.assign(n, UINT32_MAX);
            for (i = 0; i < n; ++i) {
                const auto pos = uint32_t(positions[cells[begin + i]]);
                if (pos >= n || index[pos] != UINT32_MAX) break;
                index[pos] = i;
            }
            if (i != n) continue;
            auto reorder = [&](std::vector<uint32_t>& v) {
                scratch.resize(n);
                for (uint32_t j = 0; j < n; ++j) scratch[j] = v[begin + index[j]];
                std::copy_n(scratch.begin(), n, v.begin() + begin);
            };
            reorder(cells);
            if (columns) reorder(*columns);
        }
    }

    static DecodeRows make(uint32_t batch, uint32_t max_seq, const int64_t* writes,
                           const uint16_t* mask, uint32_t stride,
                           const int32_t* map = nullptr, uint32_t slices = 1) {
        if (!batch || batch > GqaAttentionConfig::kMaxTagStreams ||
            !writes || !mask || !stride || stride > max_seq || !slices || batch % slices ||
            stride > UINT32_MAX / batch) return {};
        DecodeRows plan;
        for (uint32_t r = 0; r < batch; ++r, mask += stride) {
            const int32_t* slice = map ? map + size_t(r / (batch / slices)) * stride : nullptr;
            for (uint32_t j = 0; j < stride; ++j) {
                if (slice && slice[j] == -1) continue;
                if (mask[j] == 0xfc00u) continue;
                if (mask[j] != 0) return {};
                const uint32_t cell = slice ? static_cast<uint32_t>(slice[j]) : j;
                if (cell >= max_seq ||
                    (plan.cells.size() > plan.offsets[r] && cell <= plan.cells.back())) return {};
                plan.cells.push_back(cell);
            }
            for (uint32_t s = 0; s < batch; ++s) {
                if (writes[s] < 0 || uint64_t(writes[s]) >= max_seq ||
                    std::binary_search(plan.cells.begin() + plan.offsets[r], plan.cells.end(),
                                       uint32_t(writes[s])) != (s == r)) return {};
            }
            plan.offsets[r + 1] = uint32_t(plan.cells.size());
            plan.longest = std::max(plan.longest, plan.offsets[r + 1] - plan.offsets[r]);
        }
        plan.rows = batch;
        return plan;
    }

    void fill_indices(uint32_t i, uint32_t bucket, uint32_t* indices) const {
        const auto n = offsets[i + 1] - offsets[i];
        // Local rows are striped across the lanes. Transpose the
        // indices once per step rather than splitting every layer's DMA.
        const uint32_t* src = cells.data() + offsets[i];
        stripe_kv_rows(src, n, bucket, src[0], indices); // avoid poisoned padding
    }

    void fill(float* mask, uint32_t bucket, uint32_t* indices) const {
        for (uint32_t i = 0; i < rows; ++i, mask += bucket, indices += bucket) {
            fill_indices(i, bucket, indices);
            const auto n = offsets[i + 1] - offsets[i];
            std::fill_n(mask, n, 0.f);
            std::fill(mask + n, mask + bucket, -1e9f);
        }
    }
};

// Recurrent slots fix the scheduling width even without a compact KV map.
// For plain attention the validated equal-length KV slices supply it.
inline uint32_t prefill_streams(uint32_t recurrent, uint32_t slices) {
    if (recurrent) return recurrent;
    return slices && slices <= GqaAttentionConfig::kMaxTagStreams ? slices : 1u;
}

// Plain FA uses a 256-row serial panel. Keeping that width per stream
// preserves K tiling at e.g. 4x128 -> 5x128, and saves a second launch.
// Limit explicit masks to 128 MiB for wider packs. For long contexts or
// recurrent state keep the original aggregate scratch bound of 512 rows.
inline uint32_t prefill_time_cap(uint32_t streams, bool recurrent, uint32_t columns) {
    if (!recurrent && streams && streams <= GqaAttentionConfig::kMaxTagStreams &&
        uint64_t(columns) * streams * 256u * sizeof(float) <= (128u << 20))
        return 256;
    return std::max(1u, 512u / std::max(streams, 1u));
}

struct PrefillGroup {
    uint32_t rows, streams;
};

// The scheduler can send several decoding rows and fresh prompts in a
// single KV slice. Split only after proving all writes are independent
// across sequences. Historical prefixes, including shared ones, are
// read through the original row mask. Never infer membership from RoPE.
inline std::vector<PrefillGroup> independent_prefill(
        uint32_t rows, uint32_t outputs, const int64_t* writes, const int32_t* map,
        const uint16_t* mask, uint32_t stride, uint32_t max_seq) {
    if (!writes || !mask || !map || !stride || stride > max_seq ||
        rows <= outputs || rows > 256 || outputs < 2 ||
        outputs > GqaAttentionConfig::kMaxTagStreams) return {};
    uint32_t cols[256];
    uint32_t valid = 0;
    while (valid < stride && map[valid] != -1) {
        if (uint32_t(map[valid]) >= max_seq || (valid && map[valid] <= map[valid - 1])) return {};
        ++valid;
    }
    for (uint32_t j = valid; j < stride; ++j)
        if (map[j] != -1) return {};
    for (uint32_t i = 0; i < rows; ++i) {
        const auto* p = std::lower_bound(map, map + valid, writes[i]);
        if (p == map + valid || *p != writes[i]) return {};
        cols[i] = uint32_t(p - map);
    }
    std::vector<PrefillGroup> groups;
    uint32_t start = 0, count = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        const auto* row = mask + size_t(i) * stride;
        if (i && row[cols[i - 1]] == 0xfc00u) start = i;
        for (uint32_t j = 0; j < rows; ++j) {
            if (row[cols[j]] != (j >= start && j <= i ? 0u : 0xfc00u)) return {};
        }
        if (i + 1 < rows && !row[stride + cols[i]]) continue;
        if (++count > outputs) return {};
        const uint32_t length = i + 1 - start;
        if (groups.empty() || groups.back().rows / groups.back().streams != length)
            groups.push_back({length, 1});
        else {
            groups.back().rows += length;
            ++groups.back().streams;
        }
    }
    if (count != outputs) return {};
    return groups;
}

// Preserve each logical slice's column order. Ignore only padding or
// columns invisible to every query of the current chunk.
struct PrefillRows {
    DecodeRows view;
    std::vector<uint32_t> columns;
    uint32_t stride = 0;

    static PrefillRows make(uint32_t streams, uint32_t full_rows, uint32_t max_seq,
                            const std::vector<uint32_t>& tokens, const int32_t* map,
                            const uint16_t* mask, uint32_t stride, bool shared_map = false) {
        if (!streams || streams > GqaAttentionConfig::kMaxTagStreams ||
            !stride || stride > max_seq || stride > UINT32_MAX / streams ||
            !map || !mask || !full_rows || (!shared_map && full_rows % streams) ||
            tokens.empty() || tokens.size() % streams) return {};
        PrefillRows p;
        const size_t n = tokens.size() / streams;
        const uint32_t tps = full_rows / streams;
        std::vector<uint16_t> flags;
        for (uint32_t s = 0; s < streams; ++s, map += shared_map ? 0 : stride) {
            for (size_t i = s * n; i < (s + 1) * n; ++i)
                if (tokens[i] >= full_rows || (!shared_map && tokens[i] / tps != s)) return {};
            // Reduce a long mask in row order. Column-wise scans touch one
            // half per cache line and thrash the TLB at large KV strides.
            // Bit 0 is the union of visible columns. Bit 1 rejects additive
            // biases, but only after discarding padding in this stream.
            const bool scan_rows = n >= 8 && stride >= 64;
            if (scan_rows) {
                flags.assign(stride, 0);
                for (size_t i = s * n; i < (s + 1) * n; ++i) {
                    const auto* row = mask + size_t(tokens[i]) * stride;
                    for (uint32_t j = 0; j < stride; ++j)
                        flags[j] |= row[j] == 0 ? 1u : row[j] == 0xfc00u ? 0u : 2u;
                }
            }
            int32_t previous = -1;
            for (uint32_t j = 0; j < stride; ++j) {
                if (map[j] == -1) continue;
                if (uint32_t(map[j]) >= max_seq || map[j] <= previous) return {};
                previous = map[j];
                bool visible;
                if (scan_rows) {
                    if (flags[j] & 2u) return {};
                    visible = flags[j] != 0;
                } else {
                    visible = false;
                    for (size_t i = s * n; i < (s + 1) * n; ++i) {
                        const auto v = mask[size_t(tokens[i]) * stride + j];
                        if (!v) visible = true;
                        else if (v != 0xfc00u) return {};
                    }
                }
                if (visible) {
                    p.columns.push_back(j);
                    p.view.cells.push_back(uint32_t(map[j]));
                }
            }
            const uint32_t count = uint32_t(p.columns.size()) - p.view.offsets[s];
            if (!count) return {};
            p.view.offsets[s + 1] = uint32_t(p.columns.size());
            p.view.longest = std::max(count, p.view.longest);
        }
        p.stride = stride;
        p.view.rows = streams;
        return p;
    }

    void fill(const std::vector<uint32_t>& tokens, const uint16_t* mask, float* out,
              uint32_t bucket, uint32_t* indices) const {
        const size_t n = tokens.size() / view.rows;
        for (uint32_t s = 0; s < view.rows; ++s, indices += bucket) {
            view.fill_indices(s, bucket, indices);
            const auto first = view.offsets[s], last = view.offsets[s + 1];
            // Physical KV holes do not necessarily imply column holes.
            // Check the entire range after chronological reordering.
            bool sequential = n >= 8 && last - first >= 64;
            for (uint32_t j = first; sequential && j < last; ++j)
                sequential = columns[j] == j - first;
            for (size_t i = s * n; i < (s + 1) * n; ++i, out += bucket) {
                const auto* row = mask + size_t(tokens[i]) * stride;
                if (sequential) {
                    for (uint32_t j = 0; j < last - first; ++j)
                        out[j] = row[j] ? -1e9f : 0.f;
                } else {
                    for (uint32_t j = first; j < last; ++j)
                        out[j - first] = row[columns[j]] ? -1e9f : 0.f;
                }
                std::fill(out + last - first, out + bucket, -1e9f);
            }
        }
    }
};

// This specialization is for an exact, contiguous causal suffix ending
// at the bucket boundary. Prefix sharing, image spans and nonzero attention
// biases must keep their supplied masks. nullptr denotes the implicit mask.
inline bool causal_suffix(uint32_t rows, uint64_t cell, uint32_t bucket,
                          const uint16_t* mask, uint32_t stride) {
    if (rows <= 1 || rows > bucket || cell != bucket - rows) return false;
    if (!mask) return true;
    if (stride < bucket) return false;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t end = bucket - rows + r + 1;
        if (!causal_row(mask, end, bucket)) return false;
        mask += stride;
    }
    return true;
}

// Match fill_mask_rows_for_tokens' FP16 -inf to FP32 conversion.
inline void fill_diagonal_mask(float* out) {
    constexpr auto tile = GqaAttentionConfig::kMaskTile;
    for (uint32_t r = 0; r < tile; ++r, out += tile) {
        std::fill_n(out, r + 1u, 0.0f);
        std::fill(out + r + 1u, out + tile, -1e9f);
    }
}

} // namespace cv84x6::detail
