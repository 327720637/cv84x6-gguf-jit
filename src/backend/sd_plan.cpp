#include "sd_plan.hpp"
#include "common.hpp"
#include "weights.hpp"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace cv84x6::backend::sd_exec {

namespace {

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

} // namespace

bool plan_diffusion_2d_segments(ggml_cgraph* cgraph, std::vector<SdGraphSegment>& out) {
    out.clear();
    if (!cgraph) return false;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    if (n_nodes <= 0) return false;

    std::unordered_map<const ggml_tensor*, int> idx_of;
    std::unordered_map<const ggml_tensor*, int> uses;
    idx_of.reserve(static_cast<size_t>(n_nodes) * 2u);
    uses.reserve(static_cast<size_t>(n_nodes) * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        idx_of[n] = i;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s]) uses[n->src[s]]++;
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
    if (!has_sd_op) return false;

    std::vector<uint8_t> claimed(static_cast<size_t>(n_nodes), 0u);

    auto find_single_consumer = [&](const ggml_tensor* t, int start_idx) -> int {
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
    };

    auto try_attach_unary_act = [&](const ggml_tensor*& cur, int& cur_idx,
                                    std::vector<int>& owned, DiffusionActKind& act) {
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
    };

    std::vector<SdGraphSegment> raw_segs;

    for (int i = 0; i < n_nodes; ++i) {
        if (claimed[static_cast<size_t>(i)]) continue;
        const ggml_tensor* n = ggml_graph_node(cgraph, i);

        // 1a. FusedConv2D: ggml_conv_2d (IM2COL -> RESHAPE -> MUL_MAT -> RESHAPE -> PERMUTE -> CONT [+ bias] [+ act])
        if (n->op == GGML_OP_IM2COL && n->src[0] && n->src[1] && n->src[1]->type == GGML_TYPE_F32) {
            const ggml_tensor* w = n->src[0];
            const ggml_tensor* x = n->src[1];
            if (op_param_i32(n, 6) != 0 && w->ne[2] == x->ne[2] && x->ne[3] >= 1) {
                int r_i2c_idx = find_single_consumer(n, i);
                if (r_i2c_idx >= 0 && ggml_graph_node(cgraph, r_i2c_idx)->op == GGML_OP_RESHAPE) {
                    const ggml_tensor* r_i2c = ggml_graph_node(cgraph, r_i2c_idx);
                    int mm_idx = find_single_consumer(r_i2c, r_i2c_idx);
                    if (mm_idx >= 0) {
                        const ggml_tensor* mm = ggml_graph_node(cgraph, mm_idx);
                        if (mm->op == GGML_OP_MUL_MAT && mm->src[0] == r_i2c &&
                            peel_reshape_view(mm->src[1]) == w) {
                            int r4_idx = find_single_consumer(mm, mm_idx);
                            if (r4_idx >= 0 && ggml_graph_node(cgraph, r4_idx)->op == GGML_OP_RESHAPE) {
                                int perm_idx = find_single_consumer(ggml_graph_node(cgraph, r4_idx), r4_idx);
                                if (perm_idx >= 0 && ggml_graph_node(cgraph, perm_idx)->op == GGML_OP_PERMUTE) {
                                    int cont_idx = find_single_consumer(ggml_graph_node(cgraph, perm_idx), perm_idx);
                                    if (cont_idx >= 0 && ggml_graph_node(cgraph, cont_idx)->op == GGML_OP_CONT) {
                                        std::vector<int> owned = {i, r_i2c_idx};
                                        auto wit = idx_of.find(mm->src[1]);
                                        if (wit != idx_of.end() && mm->src[1]->op == GGML_OP_RESHAPE &&
                                            uses[mm->src[1]] == 1 && !claimed[static_cast<size_t>(wit->second)]) {
                                            owned.push_back(wit->second);
                                        }
                                        owned.push_back(mm_idx);
                                        owned.push_back(r4_idx);
                                        owned.push_back(perm_idx);
                                        owned.push_back(cont_idx);
                                        const ggml_tensor* cur = ggml_graph_node(cgraph, cont_idx);
                                        int cur_idx = cont_idx;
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
                                        std::sort(owned.begin(), owned.end());
                                        seg.owned_nodes = std::move(owned);
                                        seg.last_node_idx = seg.owned_nodes.back();
                                        for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
                                        raw_segs.push_back(std::move(seg));
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 1b. FusedConv2D: direct GGML_OP_CONV_2D [+ bias] [+ act]
        if (n->op == GGML_OP_CONV_2D && n->src[0] && n->src[1] && n->src[1]->type == GGML_TYPE_F32) {
            std::vector<int> owned = {i};
            const ggml_tensor* cur = n;
            int cur_idx = i;
            const ggml_tensor* bias = nullptr;
            int badd_idx = find_single_consumer(cur, cur_idx);
            if (badd_idx >= 0) {
                const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
                if (badd->op == GGML_OP_ADD && badd->src[0] == cur &&
                    is_1d_channel_broadcast(badd->src[1], n->src[0]->ne[3])) {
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
            seg.input = n->src[1];
            seg.output = cur;
            seg.weight = n->src[0];
            seg.bias = bias;
            seg.act = act;
            seg.sw = static_cast<uint32_t>(op_param_i32(n, 0));
            seg.sh = static_cast<uint32_t>(op_param_i32(n, 1));
            seg.pw = static_cast<uint32_t>(op_param_i32(n, 2));
            seg.ph = static_cast<uint32_t>(op_param_i32(n, 3));
            seg.dw = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 4)));
            seg.dh = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 5)));
            std::sort(owned.begin(), owned.end());
            seg.owned_nodes = std::move(owned);
            seg.last_node_idx = seg.owned_nodes.back();
            for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
            raw_segs.push_back(std::move(seg));
            continue;
        }

        // 2. FusedGroupNorm2D: GROUP_NORM [+ MUL(w)] [+ ADD(b)] [+ SILU/GELU]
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
            std::sort(owned.begin(), owned.end());
            seg.owned_nodes = std::move(owned);
            seg.last_node_idx = seg.owned_nodes.back();
            for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
            raw_segs.push_back(std::move(seg));
            continue;
        }

        // 3. Upsample2D: GGML_OP_UPSCALE (Nearest or Bilinear)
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
                seg.owned_nodes = {i};
                seg.last_node_idx = i;
                claimed[static_cast<size_t>(i)] = 1u;
                raw_segs.push_back(std::move(seg));
                continue;
            }
        }

        // 4. AdaLNZero: (NORM/RMS_NORM) [+ affine] -> MUL(scale) -> ADD(norm) [+ ADD(shift)]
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
                        std::sort(owned.begin(), owned.end());
                        seg.owned_nodes = std::move(owned);
                        seg.last_node_idx = seg.owned_nodes.back();
                        for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
                        raw_segs.push_back(std::move(seg));
                        continue;
                    }
                }
            }
        }

        // 5. GatedResidual: ADD(residual, MUL(x, gate)) or ADD(residual, MUL(x, TANH(gate)))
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
                            auto git = idx_of.find(g_t);
                            if (git != idx_of.end() && !claimed[static_cast<size_t>(git->second)] &&
                                g_t->op == GGML_OP_UNARY && ggml_get_unary_op(g_t) == GGML_UNARY_OP_TANH &&
                                uses[g_t] == 1 && g_t->src[0]) {
                                use_tanh = true;
                                raw_gate = g_t->src[0];
                                owned.push_back(git->second);
                            }
                            SdGraphSegment seg;
                            seg.kind = SdGraphSegment::Kind::GatedResidual;
                            seg.input = x_t;
                            seg.output = an;
                            seg.gres_residual = res_t;
                            seg.gres_gate = raw_gate;
                            seg.gres_tanh = use_tanh;
                            std::sort(owned.begin(), owned.end());
                            seg.owned_nodes = std::move(owned);
                            seg.last_node_idx = seg.owned_nodes.back();
                            for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
                            raw_segs.push_back(std::move(seg));
                            continue;
                        }
                    }
                }
            }
        }

        // 6. JointAttention: GGML_OP_FLASH_ATTN_EXT(Q, K, V, [mask])
        if (n->op == GGML_OP_FLASH_ATTN_EXT && n->src[0] && n->src[1] && n->src[2] &&
            n->src[4] == nullptr && n->src[5] == nullptr &&
            n->src[0]->ne[0] == n->src[1]->ne[0] && n->src[0]->ne[0] == n->src[2]->ne[0] &&
            n->src[0]->ne[0] <= 512 && (n->src[0]->ne[0] % 8) == 0 &&
            n->src[0]->ne[1] >= 1 && n->src[1]->ne[1] >= 1 && n->src[0]->ne[2] >= 1) {
            SdGraphSegment seg;
            seg.kind = SdGraphSegment::Kind::JointAttention;
            seg.output = n;
            seg.attn_q = n->src[0];
            seg.attn_k = n->src[1];
            seg.attn_v = n->src[2];
            seg.attn_mask = n->src[3];
            seg.attn_scale = op_param_f32(n, 0);
            if (seg.attn_scale == 0.0f) {
                seg.attn_scale = 1.0f / std::sqrt(static_cast<float>(n->src[0]->ne[0]));
            }
            seg.owned_nodes = {i};
            seg.last_node_idx = i;
            claimed[static_cast<size_t>(i)] = 1u;
            raw_segs.push_back(std::move(seg));
            continue;
        }

        // 7. Linear2D: Quantized DQ2 or Dense BF16/F16/F32 MUL_MAT [+ optional ADD bias]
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
                const ggml_tensor* cur = n;
                const ggml_tensor* bias = nullptr;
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
                SdGraphSegment seg;
                seg.kind = SdGraphSegment::Kind::Linear2D;
                seg.input = n->src[1];
                seg.output = cur;
                seg.weight = n->src[0];
                seg.bias = bias;
                seg.owned_nodes = std::move(owned);
                seg.last_node_idx = seg.owned_nodes.back();
                for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
                raw_segs.push_back(std::move(seg));
                continue;
            }
        }
    }

    if (raw_segs.empty()) return false;

    // Pass 2: Upgrade consecutive GN1(+SiLU) -> Conv1(3x3) [+ temb] -> GN2(+SiLU) -> Conv2(3x3) [+ skip/1x1_shortcut]
    // into a single FusedResNet2D launch!
    std::unordered_map<const ggml_tensor*, size_t> seg_by_out;
    for (size_t s = 0; s < raw_segs.size(); ++s) {
        seg_by_out[raw_segs[s].output] = s;
    }
    std::vector<uint8_t> merged(raw_segs.size(), 0u);
    for (size_t s2 = 0; s2 < raw_segs.size(); ++s2) {
        if (merged[s2] || raw_segs[s2].kind != SdGraphSegment::Kind::FusedConv2D) continue;
        const auto& c2 = raw_segs[s2];
        if (c2.act != DiffusionActKind::None || c2.sh != 1 || c2.sw != 1 || c2.ph != 1 || c2.pw != 1 ||
            c2.dh != 1 || c2.dw != 1 || c2.weight->ne[0] != 3 || c2.weight->ne[1] != 3 ||
            c2.input->ne[3] != 1) continue;

        auto it_gn2 = seg_by_out.find(c2.input);
        if (it_gn2 == seg_by_out.end() || merged[it_gn2->second]) continue;
        const size_t s_gn2 = it_gn2->second;
        const auto& gn2 = raw_segs[s_gn2];
        if (gn2.kind != SdGraphSegment::Kind::FusedGroupNorm2D || gn2.act != DiffusionActKind::Silu ||
            uses[gn2.output] != 1) continue;

        const ggml_tensor* c1_out = gn2.input;
        const ggml_tensor* temb_t = nullptr;
        int temb_add_idx = -1;
        if (gn2.input->op == GGML_OP_ADD && uses[gn2.input] == 1) {
            auto ait = idx_of.find(gn2.input);
            if (ait != idx_of.end() && !claimed[static_cast<size_t>(ait->second)]) {
                const ggml_tensor* a0 = gn2.input->src[0];
                const ggml_tensor* a1 = gn2.input->src[1];
                if (seg_by_out.count(a0) && is_1d_channel_broadcast(a1, c2.weight->ne[3])) {
                    c1_out = a0;
                    temb_t = peel_reshape_view(a1);
                    temb_add_idx = ait->second;
                } else if (seg_by_out.count(a1) && is_1d_channel_broadcast(a0, c2.weight->ne[3])) {
                    c1_out = a1;
                    temb_t = peel_reshape_view(a0);
                    temb_add_idx = ait->second;
                }
            }
        }

        auto it_c1 = seg_by_out.find(c1_out);
        if (it_c1 == seg_by_out.end() || merged[it_c1->second]) continue;
        const size_t s_c1 = it_c1->second;
        const auto& c1 = raw_segs[s_c1];
        if (c1.kind != SdGraphSegment::Kind::FusedConv2D || c1.act != DiffusionActKind::None ||
            c1.sh != 1 || c1.sw != 1 || c1.ph != 1 || c1.pw != 1 || c1.dh != 1 || c1.dw != 1 ||
            c1.weight->ne[0] != 3 || c1.weight->ne[1] != 3 || uses[c1.output] != 1) continue;

        auto it_gn1 = seg_by_out.find(c1.input);
        if (it_gn1 == seg_by_out.end() || merged[it_gn1->second]) continue;
        const size_t s_gn1 = it_gn1->second;
        const auto& gn1 = raw_segs[s_gn1];
        if (gn1.kind != SdGraphSegment::Kind::FusedGroupNorm2D || gn1.act != DiffusionActKind::Silu ||
            uses[gn1.output] != 1) continue;

        const uint32_t IC = static_cast<uint32_t>(gn1.input->ne[2]);
        const uint32_t OC = static_cast<uint32_t>(c2.weight->ne[3]);
        if ((IC % 16u) != 0 || (OC % 16u) != 0) continue;

        int res_add_idx = find_single_consumer(c2.output, c2.last_node_idx);
        if (res_add_idx < 0 || claimed[static_cast<size_t>(res_add_idx)]) continue;
        const ggml_tensor* res_add = ggml_graph_node(cgraph, res_add_idx);
        if (res_add->op != GGML_OP_ADD) continue;
        const ggml_tensor* skip_in = (res_add->src[0] == c2.output) ? res_add->src[1] : res_add->src[0];

        const ggml_tensor* sc_w = nullptr;
        const ggml_tensor* sc_b = nullptr;
        size_t s_sc = raw_segs.size();
        if (skip_in == gn1.input) {
            if (IC != OC) continue;
        } else {
            auto it_sc = seg_by_out.find(skip_in);
            if (it_sc == seg_by_out.end() || merged[it_sc->second]) continue;
            const auto& sc = raw_segs[it_sc->second];
            if (sc.kind != SdGraphSegment::Kind::FusedConv2D || sc.input != gn1.input ||
                sc.act != DiffusionActKind::None || sc.weight->ne[0] != 1 || sc.weight->ne[1] != 1 ||
                sc.sh != 1 || sc.sw != 1 || sc.ph != 0 || sc.pw != 0 || uses[sc.output] != 1) {
                continue;
            }
            s_sc = it_sc->second;
            sc_w = sc.weight;
            sc_b = sc.bias;
        }

        SdGraphSegment rn;
        rn.kind = SdGraphSegment::Kind::FusedResNet2D;
        rn.input = gn1.input;
        rn.output = res_add;
        rn.rn_gn1_w = gn1.gn_gamma;
        rn.rn_gn1_b = gn1.gn_beta;
        rn.rn_gn1_groups = gn1.num_groups;
        rn.rn_gn1_eps = gn1.eps;
        rn.rn_c1_w = c1.weight;
        rn.rn_c1_b = c1.bias;
        rn.rn_temb = temb_t;
        rn.rn_gn2_w = gn2.gn_gamma;
        rn.rn_gn2_b = gn2.gn_beta;
        rn.rn_gn2_groups = gn2.num_groups;
        rn.rn_gn2_eps = gn2.eps;
        rn.rn_c2_w = c2.weight;
        rn.rn_c2_b = c2.bias;
        rn.rn_sc_w = sc_w;
        rn.rn_sc_b = sc_b;

        auto append_owned = [&](const std::vector<int>& v) {
            rn.owned_nodes.insert(rn.owned_nodes.end(), v.begin(), v.end());
        };
        append_owned(gn1.owned_nodes);
        append_owned(c1.owned_nodes);
        if (temb_add_idx >= 0) rn.owned_nodes.push_back(temb_add_idx);
        append_owned(gn2.owned_nodes);
        append_owned(c2.owned_nodes);
        if (s_sc < raw_segs.size()) append_owned(raw_segs[s_sc].owned_nodes);
        rn.owned_nodes.push_back(res_add_idx);
        std::sort(rn.owned_nodes.begin(), rn.owned_nodes.end());
        rn.last_node_idx = rn.owned_nodes.back();

        merged[s_gn1] = merged[s_c1] = merged[s_gn2] = merged[s2] = 1u;
        if (s_sc < raw_segs.size()) merged[s_sc] = 1u;
        out.push_back(std::move(rn));
    }

    for (size_t s = 0; s < raw_segs.size(); ++s) {
        if (!merged[s]) out.push_back(std::move(raw_segs[s]));
    }
    return !out.empty();
}

} // namespace cv84x6::backend::sd_exec
