#pragma once

#include "sd_plan.hpp"
#include "common.hpp"
#include "weights.hpp"
#include "ggml-backend.h"

#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cv84x6::backend::sd_exec {

inline bool is_static_weight_buf(ggml_backend_buffer_t buf) noexcept {
    if (!buf) return false;
    const enum ggml_backend_buffer_usage usage = ggml_backend_buffer_get_usage(buf);
    return usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
           (usage == GGML_BACKEND_BUFFER_USAGE_ANY && !ggml_backend_buffer_is_host(buf));
}

inline const ggml_tensor* peel_reshape_view(const ggml_tensor* t) {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->src[0]) {
        t = t->src[0];
    }
    return t;
}

inline bool is_1d_channel_broadcast(const ggml_tensor* t, int64_t C) {
    if (!t) return false;
    const ggml_tensor* base = peel_reshape_view(t);
    if (!base) return false;
    if (ggml_nelements(t) != C) return false;
    return (t->ne[0] == 1 && t->ne[1] == 1 && t->ne[2] == C && t->ne[3] == 1) ||
           (t->ne[0] == C && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1);
}

inline bool is_temb_channel_broadcast(const ggml_tensor* t, int64_t C, int64_t N) {
    if (is_1d_channel_broadcast(t, C)) return true;
    if (!t || N <= 1 || !peel_reshape_view(t)) return false;
    return t->ne[0] == 1 && t->ne[1] == 1 && t->ne[2] == C && t->ne[3] == N &&
           ggml_nelements(t) == C * N;
}

struct PeRopeMatch {
    const ggml_tensor* input = nullptr;  // [D, S, H, 1] head-major OR [D, H, S, 1] token-major when input_is_token_major
    const ggml_tensor* pe_leaf = nullptr;// [2, 2, rot_dim/2, S_pe] F32 (leaf or computed tensor)
    uint32_t pe_tok_offset = 0;
    uint32_t D = 0;
    uint32_t rot_dim = 0;                // Rotary dim (<= D, even)
    uint32_t S = 0;
    uint32_t H = 0;
    bool interleaved = true;
    bool input_is_token_major = false;   // True for partial-RoPE wrapper (already unwrapped to pre-permute [D, H, S, 1])
    std::vector<int> owned;              // Exclusive nodes belonging to this RoPE subgraph
};

struct MaskedModPairMatch {
    const ggml_tensor* v0 = nullptr;       // [H] F32 branch-0 modulation vector (mask == 0)
    const ggml_tensor* v1 = nullptr;       // [H] F32 branch-1 modulation vector (mask == 1)
    const ggml_tensor* mask_1d = nullptr;  // [M] F32 per-token blend mask
    const ggml_tensor* rep_idx = nullptr;  // Shared REPEAT_4D([H, S, N, 1]) of mask_1d
    int rep_node_idx = -1;
    int rsh_node_idx = -1;
    std::vector<int> owned;                // Exclusive 5 nodes: ADD, SUB, REPEAT(v0), MUL(idx,v0), MUL(idx,v1)
};

struct SegmentPlanner {
    ggml_cgraph* cgraph;
    int n_nodes;
    int n_weight_mm = 0;
    std::unordered_map<const ggml_tensor*, int> idx_of;
    std::unordered_map<const ggml_tensor*, int> uses;
    std::unordered_map<const ggml_tensor*, std::vector<int>> consumers;
    std::vector<uint8_t> claimed;
    std::vector<SdGraphSegment> raw_segs;
    std::vector<std::pair<int, int>> masked_mod_repeats; // (rep_node_idx, optional rsh_node_idx)
    struct NodeBufInfo {
        const void* buf = nullptr;
        uint64_t lo = 0;
        uint64_t hi = 0;
        bool is_weight = false;
    };
    std::vector<NodeBufInfo> node_buf;
    std::vector<int> write_nodes;

    SegmentPlanner(ggml_cgraph* graph, int count) : cgraph(graph), n_nodes(count) {}

    bool index_graph();
    int node_index(const ggml_tensor* t) const;
    int use_count(const ggml_tensor* t) const {
        auto it = uses.find(t);
        return (it == uses.end()) ? 0 : it->second;
    }
    bool is_unclaimed_node(const ggml_tensor* t, int& out_idx) const;
    int find_single_consumer(const ggml_tensor* t, int start_idx) const;
    void try_attach_unary_act(const ggml_tensor*& cur, int& cur_idx, std::vector<int>& owned,
                              DiffusionActKind& act) const;
    bool has_deferral_hazard(const std::vector<int>& owned,
                             const ggml_tensor* const* resident_safe = nullptr,
                             size_t n_resident_safe = 0) const;
    bool claim(SdGraphSegment& seg, std::vector<int>& owned);

    // Core structural matchers (sd_plan.cpp)
    void match_activation_or_snake_1d(int i, const ggml_tensor* n);
    void match_conv_transpose_1d(int i, const ggml_tensor* n);
    void match_expanded_conv_transpose_1d(int i, const ggml_tensor* n);
    void match_conv(int i, const ggml_tensor* n);
    void match_conv1x1_nhwc(int i, const ggml_tensor* n);
    void match_conv3d(int i, const ggml_tensor* n);
    void match_group_norm(int i, const ggml_tensor* n);
    void match_upscale(int i, const ggml_tensor* n);
    void match_adaln(int i, const ggml_tensor* n);
    void match_gated_residual(int i, const ggml_tensor* n);
    bool try_match_masked_mod_pair(const ggml_tensor* t, uint32_t H, uint32_t M,
                                   MaskedModPairMatch& out) const;
    void match_linear(int i, const ggml_tensor* n);

    // P1 lightweight NPU matchers (sd_plan.cpp)
    void match_norm(int i, const ggml_tensor* n);
    void match_glu(int i, const ggml_tensor* n);
    void match_layout_transform(int i, const ggml_tensor* n);
    void match_concat(int i, const ggml_tensor* n);
    void match_direct_copy_4d(int i, const ggml_tensor* n);
    void match_elementwise(int i, const ggml_tensor* n);

    // P1 fused attention, 2D/3D PE RoPE & block-level merging (sd_plan_fusion.cpp)
    bool try_match_pe_rope(const ggml_tensor* reshape_out, PeRopeMatch& out,
                           bool allow_absorb_tok_major = true) const;
    void match_attention_fused(int i, const ggml_tensor* n);
    void match_relpos_attention_fused(int i, const ggml_tensor* n);
    void match_manual_attention_fused(int i, const ggml_tensor* n);
    void match_standalone_rope(int i, const ggml_tensor* n);
    void match_gated_head_mul(int i, const ggml_tensor* n);
    bool merge_all(std::vector<SdGraphSegment>& out);
    bool plan(std::vector<SdGraphSegment>& out);
};

} // namespace cv84x6::backend::sd_exec
