#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <unordered_set>
#include <vector>

namespace cv84x6::detail {

// Bind a sparse logit bias and its following TOP_K + GET_ROWS. Only the
// selected ids and values may escape. Leave probability filters, RNG and
// the final token selection in the original graph, in execution order.
struct SamplingPrefix {
    struct Row {
        int first;
        size_t index;
        const ggml_tensor* bias;
        const ggml_tensor* ids;
        const ggml_tensor* top;
        const ggml_tensor* values;
    };
    std::vector<Row> rows;

    static SamplingPrefix match(ggml_cgraph* graph, int first, const ggml_tensor* logits) {
        const int end = ggml_graph_n_nodes(graph);
        if (first < 0 || end - first < 12 || !logits || logits->type != GGML_TYPE_F32 ||
            logits->ne[0] < 64 || logits->ne[0] > INT32_MAX || logits->ne[1] > 8 ||
            !ggml_is_matrix(logits) || !ggml_is_contiguous(logits)) return {};
        const auto* pad = ggml_graph_node(graph, first);
        const auto width = logits->ne[0];
        if (pad->op != GGML_OP_PAD || pad->src[0] != logits || pad->ne[0] != width ||
            pad->ne[1] != logits->ne[1] + 1 || !ggml_is_matrix(pad) ||
            !ggml_is_contiguous(pad) || (pad->flags & GGML_TENSOR_FLAG_OUTPUT)) return {};
        for (int i : {0, 2, 4, 6}) if (pad->op_params[i]) return {};

        SamplingPrefix plan;
        std::unordered_set<const ggml_tensor*> internal{pad};
        for (int i = first + 1; i < end; ++i) {
            auto* t = ggml_graph_node(graph, i);
            if (t->op != GGML_OP_VIEW || t->src[0] != pad) {
                for (auto* src : t->src) if (src && internal.count(src)) return {};
                continue;
            }
            if (end - i < 11 || plan.rows.size() == 8) return {};
            const ggml_tensor* n[11];
            for (int j = 0; j < 11; ++j) {
                n[j] = ggml_graph_node(graph, i + j);
                if (!ggml_is_contiguous(n[j])) return {};
                if (j == 7 || j == 8 || j == 10) continue;
                if (n[j]->flags & GGML_TENSOR_FLAG_OUTPUT) return {};
                internal.insert(n[j]);
            }
            if (t->ne[0] != width || ggml_nrows(t) != 1 || t->view_offs % pad->nb[1] ||
                t->view_offs / pad->nb[1] >= static_cast<size_t>(pad->ne[1])) return {};
            auto op = [&](int j, enum ggml_op kind, int src) {
                return n[j]->op == kind && n[j]->src[0] == n[src];
            };
            // fill(0) -> reshape -> scatter(bias) -> reshape -> add
            if (!op(1, GGML_OP_FILL, 0) || n[1]->op_params[0] != 0 || n[1]->view_src ||
                !op(2, GGML_OP_RESHAPE, 1) || n[2]->ne[0] != 1 || n[2]->ne[1] != width ||
                n[3]->op != GGML_OP_SET_ROWS || n[3]->src[2] != n[2] ||
                !op(4, GGML_OP_RESHAPE, 3) || !op(5, GGML_OP_ADD, 0) || n[5]->src[1] != n[4] ||
                n[5]->view_src || !ggml_are_same_shape(n[4], t) ||
                !op(6, GGML_OP_RESHAPE, 5) || n[6]->ne[0] != width || ggml_nrows(n[6]) != 1 ||
                !op(7, GGML_OP_TOP_K, 6) || !op(8, GGML_OP_RESHAPE, 7) ||
                !op(9, GGML_OP_RESHAPE, 6) || n[9]->ne[0] != 1 || n[9]->ne[1] != width ||
                !op(10, GGML_OP_GET_ROWS, 9) || n[10]->src[1] != n[7] ||
                n[7]->ne[0] < 1 || n[7]->ne[0] > width || n[7]->ne[0] > 128 ||
                ggml_nelements(n[10]) != n[7]->ne[0]) return {};
            const auto* bias = n[3]->src[0];
            const auto* ids = n[3]->src[1];
            if (!bias || !ids || bias->op != GGML_OP_NONE || ids->op != GGML_OP_NONE ||
                bias->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
                !ggml_is_contiguous(bias) || !ggml_is_contiguous(ids) ||
                ggml_nelements(bias) != ggml_nelements(ids) || ggml_nelements(ids) == 0 ||
                ggml_nelements(ids) > width) return {};
            plan.rows.push_back({i, t->view_offs / pad->nb[1], bias, ids, n[7], n[10]});
            i += 10;
        }
        return plan;
    }

    // At most B entries can leave the first K+B after B sparse edits.
    // Merge the edited entries (even those outside the prefix), then rank
    // in FP32. A duplicate SET_ROWS id receives only its final value.
    template<class Read>
    static bool merge(size_t width, size_t k, const std::vector<int32_t>& best,
                      const float* bias, const int32_t* ids, size_t count, Read read,
                      std::vector<int32_t>& order, std::vector<float>& values) {
        if (!k || k > width || count > 64 || width > INT32_MAX ||
            best.size() != std::min(width, k + count)) return false;
        struct Entry { int32_t id; float score; };
        std::vector<Entry> candidates;
        candidates.reserve(best.size() + count);
        auto contains = [&](int32_t id) {
            return std::any_of(candidates.begin(), candidates.end(),
                               [id](const Entry& a) { return a.id == id; });
        };
        for (size_t i = count; i-- > 0;) {
            const int32_t id = ids[i];
            if (id < 0 || static_cast<size_t>(id) >= width) return false;
            if (contains(id)) continue;
            float score = read(id) + bias[i];
            if (std::isnan(score)) return false;
            candidates.push_back({id, score});
        }
        for (int32_t id : best) {
            if (id < 0 || static_cast<size_t>(id) >= width) return false;
            if (contains(id)) continue;
            float score = read(id) + 0.0f;
            if (std::isnan(score)) return false;
            candidates.push_back({id, score});
        }
        if (candidates.size() < k) return false;
        std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end(),
                          [](const Entry& a, const Entry& b) {
                              return a.score == b.score ? a.id < b.id : a.score > b.score;
                          });
        order.resize(k);
        values.resize(k);
        for (size_t i = 0; i < k; ++i) {
            order[i] = candidates[i].id;
            values[i] = candidates[i].score;
        }
        return true;
    }

    // Multiple biases for an id follow SET_ROWS semantics: last write wins.
    // A padded slot is an all-zero logit row. Resolve equal scores by the
    // same lowest source index used by the ordinary CPU TOP_K fallback.
    static bool select(const float* logits, size_t width, size_t k,
                       const float* bias, const int32_t* ids, size_t n_bias,
                       std::vector<int32_t>& order, std::vector<float>& values,
                       std::vector<float>& scores) {
        if (!k || k > width || width > INT32_MAX) return false;
        scores.assign(width, 0.0f);
        for (size_t i = 0; i < n_bias; ++i) {
            if (ids[i] < 0 || static_cast<size_t>(ids[i]) >= width) return false;
            scores[ids[i]] = bias[i];
        }
        for (size_t i = 0; i < width; ++i) scores[i] = (logits ? logits[i] : 0.0f) + scores[i];
        for (float f : scores) if (std::isnan(f)) return false;
        if (k == 1) {
            order.assign(1, static_cast<int32_t>(std::max_element(scores.begin(), scores.end()) - scores.begin()));
        } else {
            order.resize(width);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
                return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
            });
            order.resize(k);
        }
        values.resize(k);
        for (size_t i = 0; i < k; ++i) values[i] = scores[order[i]];
        return true;
    }
};

} // namespace cv84x6::detail
