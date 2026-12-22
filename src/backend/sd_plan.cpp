#include "sd_plan_internal.hpp"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>

namespace cv84x6::backend::sd_exec {

bool SegmentPlanner::index_graph() {
    idx_of.reserve(static_cast<size_t>(n_nodes) * 2u);
    uses.reserve(static_cast<size_t>(n_nodes) * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        idx_of[n] = i;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] && n->src[s] != n) uses[n->src[s]]++;
        }
    }
    uses[ggml_graph_node(cgraph, n_nodes - 1)]++;

    bool has_sd_op = false;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        if (n->op == GGML_OP_GROUP_NORM || n->op == GGML_OP_CONV_2D || n->op == GGML_OP_IM2COL ||
            n->op == GGML_OP_UPSCALE || n->op == GGML_OP_TIMESTEP_EMBEDDING ||
            n->op == GGML_OP_FLASH_ATTN_EXT ||
            ((n->op == GGML_OP_NORM || n->op == GGML_OP_RMS_NORM) && ggml_nrows(n) >= 4)) {
            has_sd_op = true;
            break;
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[1] &&
            n->src[0]->buffer && n->src[0]->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            has_sd_op = true;
            break;
        }
    }
    return has_sd_op;
}

int SegmentPlanner::node_index(const ggml_tensor* t) const {
    if (!t) return -1;
    auto it = idx_of.find(t);
    return (it == idx_of.end()) ? -1 : it->second;
}

bool SegmentPlanner::is_unclaimed_node(const ggml_tensor* t, int& out_idx) const {
    out_idx = node_index(t);
    return out_idx >= 0 && !claimed[static_cast<size_t>(out_idx)];
}

int SegmentPlanner::find_single_consumer(const ggml_tensor* t, int start_idx) const {
    auto uit = uses.find(t);
    if (uit == uses.end() || uit->second != 1) return -1;
    for (int j = start_idx + 1; j < n_nodes; ++j) {
        if (claimed[static_cast<size_t>(j)]) continue;
        const ggml_tensor* cand = ggml_graph_node(cgraph, j);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (cand->src[s] == t) return j;
        }
    }
    return -1;
}

void SegmentPlanner::try_attach_unary_act(const ggml_tensor*& cur, int& cur_idx, std::vector<int>& owned,
                                          DiffusionActKind& act) const {
    int next_idx = find_single_consumer(cur, cur_idx);
    if (next_idx < 0) return;
    const ggml_tensor* nxt = ggml_graph_node(cgraph, next_idx);
    if (nxt->op == GGML_OP_UNARY && nxt->src[0] == cur && nxt->type == GGML_TYPE_F32) {
        auto uop = ggml_get_unary_op(nxt);
        if (uop == GGML_UNARY_OP_SILU) {
            act = DiffusionActKind::Silu;
            cur = nxt;
            cur_idx = next_idx;
            owned.push_back(next_idx);
        } else if (uop == GGML_UNARY_OP_GELU) {
            act = DiffusionActKind::GeluTanh;
            cur = nxt;
            cur_idx = next_idx;
            owned.push_back(next_idx);
        }
    }
}

void SegmentPlanner::claim(SdGraphSegment& seg, std::vector<int>& owned) {
    std::sort(owned.begin(), owned.end());
    owned.erase(std::unique(owned.begin(), owned.end()), owned.end());
    seg.owned_nodes = std::move(owned);
    seg.last_node_idx = seg.owned_nodes.back();
    for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
    raw_segs.push_back(std::move(seg));
}

void SegmentPlanner::match_conv(int i, const ggml_tensor* n) {
    if (!n->src[0] || !n->src[1] || n->src[1]->type != GGML_TYPE_F32) return;
    const ggml_tensor* w = n->src[0];
    const ggml_tensor* x = n->src[1];
    const ggml_tensor* cur = n;
    int cur_idx = i;
    std::vector<int> owned{i};
    if (n->op == GGML_OP_IM2COL) {
        if (op_param_i32(n, 6) == 0) {
            // 1D convolution expansion: IM2COL(1D) -> RESHAPE_2D -> MUL_MAT(im2col_2d, w_2d)
            // -> RESHAPE_3D(OL, N, OC) -> PERMUTE(0, 2, 1, 3) -> CONT [+ ADD(bias [1, OC, 1, 1])]
            // Keep IM2COL on multi-threaded CPU (handles arbitrary dilation/stride/pad) and run GEMM+transpose on NPU.
            if (w->ne[1] != x->ne[1] || w->ne[3] != 1 || x->ne[2] < 1) return;
            const uint32_t K = static_cast<uint32_t>(n->ne[0]);
            const uint32_t OL = static_cast<uint32_t>(n->ne[1]);
            const uint32_t N = static_cast<uint32_t>(n->ne[2]);
            const uint32_t OC = static_cast<uint32_t>(w->ne[2]);
            if (K < 16u || (K % 16u) != 0 || OC < 16u || (OC % 16u) != 0 || OL == 0 || N == 0) return;
            if (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F32) return;
            const int r_i2c_idx = find_single_consumer(n, i);
            if (r_i2c_idx < 0 || ggml_graph_node(cgraph, r_i2c_idx)->op != GGML_OP_RESHAPE) return;
            const ggml_tensor* r_i2c = ggml_graph_node(cgraph, r_i2c_idx);
            const int mm_idx = find_single_consumer(r_i2c, r_i2c_idx);
            if (mm_idx < 0) return;
            const ggml_tensor* mm = ggml_graph_node(cgraph, mm_idx);
            if (mm->op != GGML_OP_MUL_MAT || mm->src[0] != r_i2c || peel_reshape_view(mm->src[1]) != w) return;
            const int r3_idx = find_single_consumer(mm, mm_idx);
            if (r3_idx < 0 || ggml_graph_node(cgraph, r3_idx)->op != GGML_OP_RESHAPE) return;
            const ggml_tensor* r3 = ggml_graph_node(cgraph, r3_idx);
            const int perm_idx = find_single_consumer(r3, r3_idx);
            if (perm_idx < 0) return;
            const ggml_tensor* perm = ggml_graph_node(cgraph, perm_idx);
            if (perm->op != GGML_OP_PERMUTE ||
                op_param_i32(perm, 0) != 0 || op_param_i32(perm, 1) != 2 ||
                op_param_i32(perm, 2) != 1 || op_param_i32(perm, 3) != 3) {
                return;
            }
            const int cont_idx = find_single_consumer(perm, perm_idx);
            if (cont_idx < 0 || ggml_graph_node(cgraph, cont_idx)->op != GGML_OP_CONT) return;
            std::vector<int> owned1d{r_i2c_idx, mm_idx, r3_idx, perm_idx, cont_idx};
            auto wit = idx_of.find(mm->src[1]);
            if (wit != idx_of.end() && mm->src[1]->op == GGML_OP_RESHAPE &&
                uses[mm->src[1]] == 1 && !claimed[static_cast<size_t>(wit->second)]) {
                owned1d.push_back(wit->second);
            }
            const ggml_tensor* c_cur = ggml_graph_node(cgraph, cont_idx);
            int c_cur_idx = cont_idx;
            const ggml_tensor* c_bias = nullptr;
            const int badd_idx = find_single_consumer(c_cur, c_cur_idx);
            if (badd_idx >= 0) {
                const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
                if (badd->op == GGML_OP_ADD && badd->src[0] == c_cur && badd->src[1] &&
                    badd->src[1]->type == GGML_TYPE_F32 &&
                    badd->src[1]->ne[0] == 1 && badd->src[1]->ne[1] == static_cast<int64_t>(OC) &&
                    badd->src[1]->ne[2] == 1 && badd->src[1]->ne[3] == 1) {
                    c_bias = peel_reshape_view(badd->src[1]);
                    auto bit = idx_of.find(badd->src[1]);
                    if (bit != idx_of.end() && badd->src[1]->op == GGML_OP_RESHAPE &&
                        uses[badd->src[1]] == 1 && !claimed[static_cast<size_t>(bit->second)]) {
                        owned1d.push_back(bit->second);
                    }
                    owned1d.push_back(badd_idx);
                    c_cur = badd;
                }
            }
            SdGraphSegment seg;
            seg.kind = SdGraphSegment::Kind::Conv1DGemm;
            seg.input = n; // IM2COL output [K, OL, N, 1]
            seg.output = c_cur;
            seg.weight = w;
            seg.bias = c_bias;
            seg.lt_n = N;
            seg.lt_c = OC;
            seg.lt_h = 1u;
            seg.lt_w = OL;
            claim(seg, owned1d);
            return;
        }
        if (w->ne[2] != x->ne[2] || x->ne[3] < 1) return;
        const int r_i2c_idx = find_single_consumer(n, i);
        if (r_i2c_idx < 0 || ggml_graph_node(cgraph, r_i2c_idx)->op != GGML_OP_RESHAPE) return;
        const ggml_tensor* r_i2c = ggml_graph_node(cgraph, r_i2c_idx);
        const int mm_idx = find_single_consumer(r_i2c, r_i2c_idx);
        if (mm_idx < 0) return;
        const ggml_tensor* mm = ggml_graph_node(cgraph, mm_idx);
        if (mm->op != GGML_OP_MUL_MAT || mm->src[0] != r_i2c || peel_reshape_view(mm->src[1]) != w) return;
        const int r4_idx = find_single_consumer(mm, mm_idx);
        if (r4_idx < 0 || ggml_graph_node(cgraph, r4_idx)->op != GGML_OP_RESHAPE) return;
        const int perm_idx = find_single_consumer(ggml_graph_node(cgraph, r4_idx), r4_idx);
        if (perm_idx < 0 || ggml_graph_node(cgraph, perm_idx)->op != GGML_OP_PERMUTE) return;
        const int cont_idx = find_single_consumer(ggml_graph_node(cgraph, perm_idx), perm_idx);
        if (cont_idx < 0 || ggml_graph_node(cgraph, cont_idx)->op != GGML_OP_CONT) return;
        owned.push_back(r_i2c_idx);
        auto wit = idx_of.find(mm->src[1]);
        if (wit != idx_of.end() && mm->src[1]->op == GGML_OP_RESHAPE &&
            uses[mm->src[1]] == 1 && !claimed[static_cast<size_t>(wit->second)]) {
            owned.push_back(wit->second);
        }
        owned.push_back(mm_idx);
        owned.push_back(r4_idx);
        owned.push_back(perm_idx);
        owned.push_back(cont_idx);
        cur = ggml_graph_node(cgraph, cont_idx);
        cur_idx = cont_idx;
    }
    const ggml_tensor* bias = nullptr;
    int badd_idx = find_single_consumer(cur, cur_idx);
    if (badd_idx >= 0) {
        const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
        if (badd->op == GGML_OP_ADD && badd->src[0] == cur &&
            is_1d_channel_broadcast(badd->src[1], w->ne[3])) {
            bias = peel_reshape_view(badd->src[1]);
            auto bit = idx_of.find(badd->src[1]);
            if (bit != idx_of.end() && badd->src[1]->op == GGML_OP_RESHAPE &&
                uses[badd->src[1]] == 1 && !claimed[static_cast<size_t>(bit->second)]) {
                owned.push_back(bit->second);
            }
            owned.push_back(badd_idx);
            cur = badd;
            cur_idx = badd_idx;
        }
    }
    DiffusionActKind act = DiffusionActKind::None;
    try_attach_unary_act(cur, cur_idx, owned, act);

    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::FusedConv2D;
    seg.input = x;
    seg.output = cur;
    seg.weight = w;
    seg.bias = bias;
    seg.act = act;
    seg.sw = static_cast<uint32_t>(op_param_i32(n, 0));
    seg.sh = static_cast<uint32_t>(op_param_i32(n, 1));
    seg.pw = static_cast<uint32_t>(op_param_i32(n, 2));
    seg.ph = static_cast<uint32_t>(op_param_i32(n, 3));
    seg.dw = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 4)));
    seg.dh = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 5)));
    claim(seg, owned);
}

void SegmentPlanner::match_group_norm(int i, const ggml_tensor* n) {
    if (n->op == GGML_OP_GROUP_NORM && n->src[0] && n->type == GGML_TYPE_F32 &&
        n->ne[2] >= 16 && (n->ne[2] % 16) == 0) {
        std::vector<int> owned = {i};
        const ggml_tensor* cur = n;
        int cur_idx = i;
        const ggml_tensor* gn_w = nullptr;
        const ggml_tensor* gn_b = nullptr;
        const int64_t C = n->ne[2];

        int m_idx = find_single_consumer(cur, cur_idx);
        if (m_idx >= 0) {
            const ggml_tensor* mn = ggml_graph_node(cgraph, m_idx);
            if (mn->op == GGML_OP_MUL && mn->src[0] == cur && is_1d_channel_broadcast(mn->src[1], C)) {
                gn_w = peel_reshape_view(mn->src[1]);
                auto wit = idx_of.find(mn->src[1]);
                if (wit != idx_of.end() && mn->src[1]->op == GGML_OP_RESHAPE &&
                    uses[mn->src[1]] == 1 && !claimed[static_cast<size_t>(wit->second)]) {
                    owned.push_back(wit->second);
                }
                owned.push_back(m_idx);
                cur = mn;
                cur_idx = m_idx;
            }
        }
        int a_idx = find_single_consumer(cur, cur_idx);
        if (a_idx >= 0) {
            const ggml_tensor* an = ggml_graph_node(cgraph, a_idx);
            if (an->op == GGML_OP_ADD && an->src[0] == cur && is_1d_channel_broadcast(an->src[1], C)) {
                gn_b = peel_reshape_view(an->src[1]);
                auto bit = idx_of.find(an->src[1]);
                if (bit != idx_of.end() && an->src[1]->op == GGML_OP_RESHAPE &&
                    uses[an->src[1]] == 1 && !claimed[static_cast<size_t>(bit->second)]) {
                    owned.push_back(bit->second);
                }
                owned.push_back(a_idx);
                cur = an;
                cur_idx = a_idx;
            }
        }
        DiffusionActKind act = DiffusionActKind::None;
        try_attach_unary_act(cur, cur_idx, owned, act);

        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::FusedGroupNorm2D;
        seg.input = n->src[0];
        seg.output = cur;
        seg.num_groups = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 0)));
        seg.eps = op_param_f32(n, 1);
        if (seg.eps <= 0.0f) seg.eps = 1e-6f;
        seg.gn_gamma = gn_w;
        seg.gn_beta = gn_b;
        seg.act = act;
        claim(seg, owned);
    }
}

void SegmentPlanner::match_upscale(int i, const ggml_tensor* n) {
    if (n->op == GGML_OP_UPSCALE && n->src[0] && n->type == GGML_TYPE_F32 &&
        n->ne[2] >= 16 && (n->ne[0] * n->ne[1]) >= 16) {
        const int32_t raw_mode = op_param_i32(n, 0);
        const int32_t m = raw_mode & 0xFF;
        if (m == static_cast<int32_t>(GGML_SCALE_MODE_NEAREST) ||
            m == static_cast<int32_t>(GGML_SCALE_MODE_BILINEAR)) {
            SdGraphSegment seg;
            seg.kind = SdGraphSegment::Kind::Upsample2D;
            seg.input = n->src[0];
            seg.output = n;
            seg.up_mode = (m == static_cast<int32_t>(GGML_SCALE_MODE_NEAREST))
                              ? UpsampleMode2d::Nearest
                              : UpsampleMode2d::Bilinear;
            seg.up_align_corners = (raw_mode & static_cast<int32_t>(GGML_SCALE_FLAG_ALIGN_CORNERS)) != 0;
            std::vector<int> owned{i};
            claim(seg, owned);
        }
    }
}

void SegmentPlanner::match_adaln(int i, const ggml_tensor* n) {
    if ((n->op == GGML_OP_NORM || n->op == GGML_OP_RMS_NORM) && n->src[0] &&
        n->type == GGML_TYPE_F32 && (n->ne[0] % 16) == 0 && ggml_nrows(n) >= 4) {
        std::vector<int> owned = {i};
        const ggml_tensor* cur = n;
        int cur_idx = i;
        const ggml_tensor* nw = nullptr;
        const ggml_tensor* nb = nullptr;

        int next_idx = find_single_consumer(cur, cur_idx);
        if (next_idx >= 0) {
            const ggml_tensor* cand = ggml_graph_node(cgraph, next_idx);
            if (cand->op == GGML_OP_MUL && cand->src[0] == cur &&
                cand->src[1] && cand->src[1]->ne[0] == n->ne[0] && ggml_nrows(cand->src[1]) == 1 &&
                cand->src[1]->op == GGML_OP_NONE) {
                nw = cand->src[1];
                owned.push_back(next_idx);
                cur = cand;
                cur_idx = next_idx;
                int nb_idx = find_single_consumer(cur, cur_idx);
                if (nb_idx >= 0) {
                    const ggml_tensor* nbn = ggml_graph_node(cgraph, nb_idx);
                    if (nbn->op == GGML_OP_ADD && nbn->src[0] == cur &&
                        nbn->src[1] && nbn->src[1]->ne[0] == n->ne[0] && ggml_nrows(nbn->src[1]) == 1 &&
                        nbn->src[1]->op == GGML_OP_NONE) {
                        nb = nbn->src[1];
                        owned.push_back(nb_idx);
                        cur = nbn;
                        cur_idx = nb_idx;
                    }
                }
            }
        }
        auto uit = uses.find(cur);
        if (uit != uses.end() && uit->second == 2) {
            int mul_idx = -1, add_idx = -1;
            for (int j = cur_idx + 1; j < n_nodes; ++j) {
                if (claimed[static_cast<size_t>(j)]) continue;
                const ggml_tensor* c = ggml_graph_node(cgraph, j);
                if (c->op == GGML_OP_MUL && (c->src[0] == cur || c->src[1] == cur)) {
                    mul_idx = j;
                } else if (c->op == GGML_OP_ADD && mul_idx >= 0 &&
                           ((c->src[0] == cur && c->src[1] == ggml_graph_node(cgraph, mul_idx)) ||
                            (c->src[1] == cur && c->src[0] == ggml_graph_node(cgraph, mul_idx)))) {
                    add_idx = j;
                    break;
                }
            }
            if (mul_idx >= 0 && add_idx >= 0 && uses[ggml_graph_node(cgraph, mul_idx)] == 1) {
                const ggml_tensor* mn = ggml_graph_node(cgraph, mul_idx);
                const ggml_tensor* scale_t = (mn->src[0] == cur) ? mn->src[1] : mn->src[0];
                if (scale_t && scale_t->ne[0] == n->ne[0] &&
                    (ggml_nrows(scale_t) == 1 || ggml_nrows(scale_t) == ggml_nrows(n))) {
                    owned.push_back(mul_idx);
                    owned.push_back(add_idx);
                    const ggml_tensor* mod_out = ggml_graph_node(cgraph, add_idx);
                    int mod_idx = add_idx;
                    const ggml_tensor* shift_t = nullptr;
                    int sh_idx = find_single_consumer(mod_out, mod_idx);
                    if (sh_idx >= 0) {
                        const ggml_tensor* shn = ggml_graph_node(cgraph, sh_idx);
                        if (shn->op == GGML_OP_ADD && (shn->src[0] == mod_out || shn->src[1] == mod_out)) {
                            const ggml_tensor* cand_sh = (shn->src[0] == mod_out) ? shn->src[1] : shn->src[0];
                            if (cand_sh && cand_sh->ne[0] == n->ne[0] &&
                                ggml_nrows(cand_sh) == ggml_nrows(scale_t)) {
                                shift_t = cand_sh;
                                owned.push_back(sh_idx);
                                mod_out = shn;
                                mod_idx = sh_idx;
                            }
                        }
                    }
                    // Also absorb trivial single-consumer VIEW->CONT->RESHAPE on 1D scale/shift slices
                    auto absorb_1d_slice = [&](const ggml_tensor*& t) {
                        int tidx = -1;
                        std::vector<int> chain;
                        const ggml_tensor* p = t;
                        while (p && is_unclaimed_node(p, tidx) && uses[p] == 1 &&
                               (p->op == GGML_OP_RESHAPE || p->op == GGML_OP_CONT) &&
                               p->src[0] && ggml_is_contiguous(p->src[0]) && p->src[0]->type == GGML_TYPE_F32 &&
                               ggml_nelements(p->src[0]) == ggml_nelements(t)) {
                            chain.push_back(tidx);
                            p = p->src[0];
                        }
                        if (!chain.empty()) {
                            for (int ci : chain) owned.push_back(ci);
                            t = p;
                        }
                    };
                    absorb_1d_slice(scale_t);
                    if (shift_t) absorb_1d_slice(shift_t);

                    SdGraphSegment seg;
                    seg.kind = SdGraphSegment::Kind::AdaLNZero;
                    seg.input = n->src[0];
                    seg.output = mod_out;
                    seg.adaln_rms = (n->op == GGML_OP_RMS_NORM);
                    seg.eps = op_param_f32(n, 0);
                    if (seg.eps <= 0.0f) seg.eps = 1e-6f;
                    seg.adaln_norm_w = nw;
                    seg.adaln_norm_b = nb;
                    seg.adaln_scale = scale_t;
                    seg.adaln_shift = shift_t;
                    claim(seg, owned);
                }
            }
        }
    }
}

void SegmentPlanner::match_gated_residual(int i, const ggml_tensor* n) {
    if (n->op == GGML_OP_MUL && n->src[0] && n->src[1] && n->type == GGML_TYPE_F32 &&
        (n->ne[0] % 16) == 0 && ggml_nrows(n) >= 4) {
        const ggml_tensor* x_t = n->src[0];
        const ggml_tensor* g_t = n->src[1];
        if (g_t->ne[0] == n->ne[0] &&
            (ggml_nrows(g_t) == 1 || ggml_nrows(g_t) == ggml_nrows(n))) {
            int add_idx = find_single_consumer(n, i);
            if (add_idx >= 0) {
                const ggml_tensor* an = ggml_graph_node(cgraph, add_idx);
                if (an->op == GGML_OP_ADD && (an->src[0] == n || an->src[1] == n)) {
                    const ggml_tensor* res_t = (an->src[0] == n) ? an->src[1] : an->src[0];
                    if (res_t && res_t->ne[0] == n->ne[0] && ggml_nrows(res_t) == ggml_nrows(n)) {
                        std::vector<int> owned = {i, add_idx};
                        bool use_tanh = false;
                        const ggml_tensor* raw_gate = g_t;
                        int gidx = -1;
                        if (is_unclaimed_node(g_t, gidx) &&
                            g_t->op == GGML_OP_UNARY && ggml_get_unary_op(g_t) == GGML_UNARY_OP_TANH &&
                            uses[g_t] == 1 && g_t->src[0]) {
                            use_tanh = true;
                            raw_gate = g_t->src[0];
                            owned.push_back(gidx);
                        }
                        // Absorb contiguous CONT/RESHAPE on 1D gate slice
                        int tidx = -1;
                        while (raw_gate && is_unclaimed_node(raw_gate, tidx) && uses[raw_gate] == 1 &&
                               (raw_gate->op == GGML_OP_CONT || raw_gate->op == GGML_OP_RESHAPE) &&
                               raw_gate->src[0] && ggml_is_contiguous(raw_gate->src[0]) &&
                               raw_gate->src[0]->type == GGML_TYPE_F32 &&
                               ggml_nelements(raw_gate->src[0]) == ggml_nelements(raw_gate)) {
                            owned.push_back(tidx);
                            raw_gate = raw_gate->src[0];
                        }
                        SdGraphSegment seg;
                        seg.kind = SdGraphSegment::Kind::GatedResidual;
                        seg.input = x_t;
                        seg.output = an;
                        seg.gres_residual = res_t;
                        seg.gres_gate = raw_gate;
                        seg.gres_tanh = use_tanh;
                        claim(seg, owned);
                    }
                }
            }
        }
    }
}

void SegmentPlanner::match_linear(int i, const ggml_tensor* n) {
    if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[1] &&
        n->type == GGML_TYPE_F32 && n->src[1]->type == GGML_TYPE_F32 &&
        n->src[0]->ne[2] == 1 && n->src[0]->ne[3] == 1 &&
        n->src[0]->buffer && n->src[0]->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        const uint32_t K = static_cast<uint32_t>(n->src[0]->ne[0]);
        const uint32_t N_out = static_cast<uint32_t>(n->src[0]->ne[1]);
        const uint32_t M = static_cast<uint32_t>(ggml_nrows(n->src[1]));
        const bool is_dq2 = is_repackable_weight(n->src[0]);
        const bool is_dense = (n->src[0]->type == GGML_TYPE_BF16 ||
                               n->src[0]->type == GGML_TYPE_F16 ||
                               n->src[0]->type == GGML_TYPE_F32) &&
                              (K % 16u) == 0 && K >= 16u;
        if ((is_dq2 || is_dense) && (M >= 4u || (static_cast<uint64_t>(N_out) * K >= 262144ULL))) {
            std::vector<int> owned = {i};
            const ggml_tensor* inp = n->src[1];
            const ggml_tensor* cur = n;
            const ggml_tensor* bias = nullptr;

            // Absorb reciprocal anti-FP16-overflow SCALE(s) -> MUL_MAT(no bias) -> SCALE(1/s)
            // On BF16/FP32 NPU (dynamic range +/-3.4e38), (s*X)@W*(1/s) == X@W identically!
            int pre_idx = -1;
            int post_idx = find_single_consumer(cur, i);
            if (is_unclaimed_node(inp, pre_idx) && inp->op == GGML_OP_SCALE && inp->src[0] &&
                inp->src[0]->type == GGML_TYPE_F32 && uses[inp] == 1 &&
                op_param_f32(inp, 1) == 0.0f && post_idx >= 0) {
                const ggml_tensor* post_n = ggml_graph_node(cgraph, post_idx);
                if (post_n->op == GGML_OP_SCALE && post_n->src[0] == cur &&
                    op_param_f32(post_n, 1) == 0.0f) {
                    const float s_in = op_param_f32(inp, 0);
                    const float s_out = op_param_f32(post_n, 0);
                    if (s_in > 0.0f && s_out > 0.0f && std::fabs(s_in * s_out - 1.0f) < 1e-4f) {
                        owned.push_back(pre_idx);
                        owned.push_back(post_idx);
                        inp = inp->src[0];
                        cur = post_n;
                        post_idx = -1;
                    }
                }
            }

            if (cur == n) {
                int badd_idx = find_single_consumer(cur, i);
                if (badd_idx >= 0) {
                    const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
                    if (badd->op == GGML_OP_ADD && badd->src[0] == cur &&
                        badd->src[1] && badd->src[1]->ne[0] == N_out &&
                        ggml_nrows(badd->src[1]) == 1 && badd->src[1]->type == GGML_TYPE_F32) {
                        bias = badd->src[1];
                        owned.push_back(badd_idx);
                        cur = badd;
                    }
                }
            }
            SdGraphSegment seg;
            seg.kind = SdGraphSegment::Kind::Linear2D;
            seg.input = inp;
            seg.output = cur;
            seg.weight = n->src[0];
            seg.bias = bias;
            claim(seg, owned);
        }
    }
}

void SegmentPlanner::match_norm(int i, const ggml_tensor* n) {
    if ((n->op != GGML_OP_NORM && n->op != GGML_OP_RMS_NORM) || !n->src[0] ||
        n->type != GGML_TYPE_F32 || n->src[0]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(n->src[0]) || (n->ne[0] % 16) != 0 || ggml_nrows(n) < 2) {
        return;
    }
    const bool is_rms = (n->op == GGML_OP_RMS_NORM);
    std::vector<int> owned{i};
    const ggml_tensor* cur = n;
    int cur_idx = i;
    const ggml_tensor* nw = nullptr;
    const ggml_tensor* nb = nullptr;

    int m_idx = find_single_consumer(cur, cur_idx);
    if (m_idx >= 0) {
        const ggml_tensor* mn = ggml_graph_node(cgraph, m_idx);
        if (mn->op == GGML_OP_MUL && mn->src[0] == cur && mn->src[1] &&
            mn->src[1]->ne[0] == n->ne[0] && ggml_nrows(mn->src[1]) == 1 &&
            mn->src[1]->type == GGML_TYPE_F32) {
            nw = mn->src[1];
            owned.push_back(m_idx);
            cur = mn;
            cur_idx = m_idx;
            if (!is_rms) {
                int a_idx = find_single_consumer(cur, cur_idx);
                if (a_idx >= 0) {
                    const ggml_tensor* an = ggml_graph_node(cgraph, a_idx);
                    if (an->op == GGML_OP_ADD && an->src[0] == cur && an->src[1] &&
                        an->src[1]->ne[0] == n->ne[0] && ggml_nrows(an->src[1]) == 1 &&
                        an->src[1]->type == GGML_TYPE_F32) {
                        nb = an->src[1];
                        owned.push_back(a_idx);
                        cur = an;
                        cur_idx = a_idx;
                    }
                }
            }
        }
    }
    // LayerNorm emitter requires weight (if unweighted LayerNorm, use AdaLNZero with no scale/shift or skip)
    if (!is_rms && !nw) return;

    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::Norm2D;
    seg.input = n->src[0];
    seg.output = cur;
    seg.norm_rms = is_rms;
    seg.eps = op_param_f32(n, 0);
    if (seg.eps <= 0.0f) seg.eps = 1e-6f;
    seg.norm_w = nw;
    seg.norm_b = nb;
    claim(seg, owned);
}

void SegmentPlanner::match_glu(int i, const ggml_tensor* n) {
    if (n->op != GGML_OP_GLU || !n->src[0] || n->type != GGML_TYPE_F32 ||
        n->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(n->src[0])) {
        return;
    }
    const auto gop = ggml_get_glu_op(n);
    GluAct act = GluAct::Silu;
    if (gop == GGML_GLU_OP_SWIGLU) {
        act = GluAct::Silu;
    } else if (gop == GGML_GLU_OP_GEGLU) {
        act = GluAct::GeluTanh;
    } else if (gop == GGML_GLU_OP_GEGLU_ERF) {
        act = GluAct::GeluErf;
    } else {
        return;
    }
    const uint32_t ffn = static_cast<uint32_t>(n->ne[0]);
    if (ffn == 0 || (ffn % 64u) != 0 || ggml_nrows(n) < 1) return;
    const bool swapped = (op_param_i32(n, 1) != 0);
    const ggml_tensor* up_in = n->src[1];
    if (up_in && (up_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(up_in) ||
                  !ggml_are_same_shape(n->src[0], up_in))) {
        return;
    }
    if (!up_in && n->src[0]->ne[0] != static_cast<int64_t>(2u * ffn)) return;

    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::Glu2D;
    seg.input = n->src[0];
    seg.glu_up_input = up_in;
    seg.output = n;
    seg.glu_act = act;
    seg.glu_swapped = swapped;
    std::vector<int> owned{i};
    claim(seg, owned);
}

void SegmentPlanner::match_layout_transform(int i, const ggml_tensor* n) {
    if (n->op != GGML_OP_PERMUTE || !n->src[0] || n->src[0]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(n->src[0])) {
        return;
    }
    const int cont_idx = find_single_consumer(n, i);
    if (cont_idx < 0) return;
    const ggml_tensor* cont = ggml_graph_node(cgraph, cont_idx);
    if (cont->op != GGML_OP_CONT || cont->src[0] != n || cont->type != GGML_TYPE_F32) return;

    const int32_t p0 = op_param_i32(n, 0);
    const int32_t p1 = op_param_i32(n, 1);
    const int32_t p2 = op_param_i32(n, 2);
    const int32_t p3 = op_param_i32(n, 3);
    const ggml_tensor* src = n->src[0];

    bool nchw_to_nhwc = false;
    uint32_t N = 1, C = 0, H = 1, W = 1;
    if (p0 == 1 && p1 == 2 && p2 == 0 && p3 == 3 && src->ne[2] >= 16 && (src->ne[0] * src->ne[1]) >= 16) {
        // NCHW [W, H, C, N] -> NHWC [C, W, H, N]
        nchw_to_nhwc = true;
        W = static_cast<uint32_t>(src->ne[0]);
        H = static_cast<uint32_t>(src->ne[1]);
        C = static_cast<uint32_t>(src->ne[2]);
        N = static_cast<uint32_t>(src->ne[3]);
    } else if (p0 == 1 && p1 == 0 && p2 == 2 && p3 == 3 && src->ne[3] == 1 &&
               src->ne[0] >= 16 && src->ne[1] >= 16) {
        // NHWC [C, HW, N, 1] -> NCHW [HW, C, N, 1]
        nchw_to_nhwc = false;
        C = static_cast<uint32_t>(src->ne[0]);
        H = 1u;
        W = static_cast<uint32_t>(src->ne[1]);
        N = static_cast<uint32_t>(src->ne[2]);
    } else {
        return;
    }

    std::vector<int> owned{i, cont_idx};
    const ggml_tensor* cur = cont;
    int r_idx = find_single_consumer(cont, cont_idx);
    if (r_idx >= 0) {
        const ggml_tensor* rn = ggml_graph_node(cgraph, r_idx);
        if (rn->op == GGML_OP_RESHAPE && rn->src[0] == cont && ggml_nelements(rn) == ggml_nelements(cont)) {
            owned.push_back(r_idx);
            cur = rn;
        }
    }

    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::LayoutTransform2D;
    seg.input = src;
    seg.output = cur;
    seg.lt_n = N;
    seg.lt_c = C;
    seg.lt_h = H;
    seg.lt_w = W;
    seg.lt_nchw_to_nhwc = nchw_to_nhwc;
    claim(seg, owned);
}

void SegmentPlanner::match_concat(int i, const ggml_tensor* n) {
    if (n->op != GGML_OP_CONCAT || !n->src[0] || !n->src[1] ||
        n->type != GGML_TYPE_F32 || n->src[0]->type != GGML_TYPE_F32 || n->src[1]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(n->src[0]) || !ggml_is_contiguous(n->src[1]) ||
        ggml_nelements(n) < 256) {
        return;
    }
    const int32_t dim = op_param_i32(n, 0);
    const ggml_tensor* a = n->src[0];
    const ggml_tensor* b = n->src[1];
    if (dim == 0) {
        if (a->ne[1] != b->ne[1] || a->ne[2] != b->ne[2] || a->ne[3] != b->ne[3] ||
            a->ne[0] < 16 || b->ne[0] < 16 || a->ne[0] > 65535 || b->ne[0] > 65535) {
            return;
        }
    } else if (dim == 1) {
        if (a->ne[0] != b->ne[0] || a->ne[2] != b->ne[2] || a->ne[3] != b->ne[3] ||
            a->ne[0] > 65535) {
            return;
        }
    } else if (dim == 2) {
        if (a->ne[0] != b->ne[0] || a->ne[1] != b->ne[1] || a->ne[3] != b->ne[3] ||
            a->ne[0] > 65535) {
            return;
        }
    } else {
        return;
    }
    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::Concat2D;
    seg.input = a;
    seg.concat_b = b;
    seg.concat_dim = dim;
    seg.output = n;
    std::vector<int> owned{i};
    claim(seg, owned);
}

void SegmentPlanner::match_elementwise(int i, const ggml_tensor* n) {
    if (n->type != GGML_TYPE_F32 || ggml_nelements(n) < 1024) return;
    if ((n->op == GGML_OP_ADD || n->op == GGML_OP_MUL) && n->src[0] && n->src[1] &&
        n->src[0]->type == GGML_TYPE_F32 && n->src[1]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(n->src[0]) && ggml_is_contiguous(n->src[1])) {
        const ggml_tensor* a = n->src[0];
        const ggml_tensor* b = n->src[1];
        const bool same_shape = ggml_are_same_shape(a, b);
        const bool b_row_bcast = (!same_shape && b->ne[0] == a->ne[0] && ggml_nrows(b) == 1 && ggml_nrows(a) >= 2);
        if (!same_shape && !b_row_bcast) return;
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::Elementwise2D;
        seg.elem_kind = (n->op == GGML_OP_ADD) ? SdGraphSegment::ElemKind::Add : SdGraphSegment::ElemKind::Mul;
        seg.input = a;
        seg.elem_b = b;
        seg.output = n;
        std::vector<int> owned{i};
        claim(seg, owned);
        return;
    }
    if (n->op == GGML_OP_SCALE && n->src[0] && n->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(n->src[0])) {
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::Elementwise2D;
        seg.elem_kind = SdGraphSegment::ElemKind::Scale;
        seg.input = n->src[0];
        seg.output = n;
        seg.elem_scale = op_param_f32(n, 0);
        seg.elem_bias = op_param_f32(n, 1);
        std::vector<int> owned{i};
        claim(seg, owned);
        return;
    }
    if (n->op == GGML_OP_UNARY && n->src[0] && n->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(n->src[0]) && (n->ne[0] % 16) == 0) {
        const auto uop = ggml_get_unary_op(n);
        UnaryActKind uk = UnaryActKind::Silu;
        if (uop == GGML_UNARY_OP_SILU) uk = UnaryActKind::Silu;
        else if (uop == GGML_UNARY_OP_GELU) uk = UnaryActKind::GeluTanh;
        else if (uop == GGML_UNARY_OP_GELU_ERF) uk = UnaryActKind::GeluErf;
        else if (uop == GGML_UNARY_OP_TANH) uk = UnaryActKind::Tanh;
        else return;
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::Elementwise2D;
        seg.elem_kind = SdGraphSegment::ElemKind::Unary;
        seg.elem_unary = uk;
        seg.input = n->src[0];
        seg.output = n;
        std::vector<int> owned{i};
        claim(seg, owned);
    }
}

bool SegmentPlanner::plan(std::vector<SdGraphSegment>& out) {
    if (!index_graph()) return false;
    claimed.resize(static_cast<size_t>(n_nodes), 0u);

    // Pass 1a: High-priority fused JointAttention (claims QK-Norm, 3D PE RoPE, anti-overflow SCALE,
    // and direct token-major PERMUTE/CONT/CPY wrappers before lower-level matchers see them).
    for (int i = 0; i < n_nodes; ++i) {
        if (claimed[static_cast<size_t>(i)]) continue;
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        if (n->op == GGML_OP_FLASH_ATTN_EXT) match_attention_fused(i, n);
    }

    // Pass 1b: Core 2D/DiT structural primitives
    for (int i = 0; i < n_nodes; ++i) {
        if (claimed[static_cast<size_t>(i)]) continue;
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        switch (n->op) {
            case GGML_OP_IM2COL:
            case GGML_OP_CONV_2D:    match_conv(i, n); break;
            case GGML_OP_GROUP_NORM: match_group_norm(i, n); break;
            case GGML_OP_UPSCALE:    match_upscale(i, n); break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:   match_adaln(i, n); break;
            case GGML_OP_MUL:        match_gated_residual(i, n); break;
            case GGML_OP_MUL_MAT:    match_linear(i, n); break;
            default: break;
        }
    }

    // Pass 1c: Standalone lightweight NPU primitives (MultiAxisRope, Norm, GLU, Layout, Concat, Elemwise)
    for (int i = 0; i < n_nodes; ++i) {
        if (claimed[static_cast<size_t>(i)]) continue;
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        switch (n->op) {
            case GGML_OP_RESHAPE:    match_standalone_rope(i, n); break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:   match_norm(i, n); break;
            case GGML_OP_GLU:        match_glu(i, n); break;
            case GGML_OP_PERMUTE:    match_layout_transform(i, n); break;
            case GGML_OP_CONCAT:
                match_standalone_rope(i, n);
                if (!claimed[static_cast<size_t>(i)]) match_concat(i, n);
                break;
            case GGML_OP_ADD:
            case GGML_OP_MUL:
            case GGML_OP_SCALE:
            case GGML_OP_UNARY:      match_elementwise(i, n); break;
            default: break;
        }
    }

    return !raw_segs.empty() && merge_all(out);
}

bool plan_diffusion_2d_segments(ggml_cgraph* cgraph, std::vector<SdGraphSegment>& out) {
    out.clear();
    if (!cgraph) return false;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    if (n_nodes <= 0) return false;
    return SegmentPlanner(cgraph, n_nodes).plan(out);
}

} // namespace cv84x6::backend::sd_exec
