#include "sd_plan_internal.hpp"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <mutex>

namespace cv84x6::backend::sd_exec {

bool SegmentPlanner::index_graph() {
    idx_of.reserve(static_cast<size_t>(n_nodes) * 2u);
    uses.reserve(static_cast<size_t>(n_nodes) * 2u);
    consumers.reserve(static_cast<size_t>(n_nodes) * 2u);
    node_buf.resize(static_cast<size_t>(n_nodes));
    write_nodes.reserve(static_cast<size_t>(n_nodes));
    auto root_base = [](const ggml_tensor* t) noexcept -> const ggml_tensor* {
        int guard = 0;
        while (t && t->view_src && guard++ < 8) t = t->view_src;
        return t;
    };
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        idx_of[n] = i;
        // Treat every explicit GGML_TENSOR_FLAG_OUTPUT node as an extra external consumer
        // so neither claim() nor secondary fusion passes can swallow it without writeback.
        if ((n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            uses[n]++;
        }
        if (n->data) {
            const ggml_tensor* nb = root_base(n);
            auto& info = node_buf[static_cast<size_t>(i)];
            info.buf = nb ? nb->buffer : nullptr;
            info.lo = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(n->data));
            info.hi = info.lo + static_cast<uint64_t>(ggml_nbytes(n));
            info.is_weight = (!nb || !nb->buffer ||
                              nb->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            if (n->op != GGML_OP_NONE && n->op != GGML_OP_VIEW && n->op != GGML_OP_RESHAPE &&
                n->op != GGML_OP_PERMUTE && n->op != GGML_OP_TRANSPOSE && info.hi > info.lo) {
                write_nodes.push_back(i);
            }
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] && n->src[s] != n) {
                uses[n->src[s]]++;
                auto& cv = consumers[n->src[s]];
                if (cv.empty() || cv.back() != i) cv.push_back(i);
            }
        }
    }
    const ggml_tensor* last_node = ggml_graph_node(cgraph, n_nodes - 1);
    if ((last_node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
        uses[last_node]++;
    }

    bool has_sd_op = false;
    n_weight_mm = 0;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        if ((n->op == GGML_OP_MUL_MAT
#ifdef CV84X6_GGML_HAS_AUDIO_EXT_OPS
             || n->op == GGML_OP_MUL_MAT_PACK4
#endif
             ) && n->src[0] && n->src[1]) {
            const ggml_tensor* wl = peel_reshape_view(n->src[0]);
            const ggml_tensor* wr = wl ? root_view_tensor(wl) : nullptr;
            if (wl && wl->op == GGML_OP_NONE && wr && is_static_weight_buf(wr->buffer)) {
                ++n_weight_mm;
                has_sd_op = true;
            }
        }
        if (has_sd_op) continue;
        if (n->op == GGML_OP_GROUP_NORM || n->op == GGML_OP_CONV_2D || n->op == GGML_OP_IM2COL ||
#ifdef CV84X6_GGML_HAS_AUDIO_EXT_OPS
            n->op == GGML_OP_IM2COL_FAST_1D ||
#endif
            n->op == GGML_OP_IM2COL_3D || n->op == GGML_OP_CONV_TRANSPOSE_1D || n->op == GGML_OP_SIN ||
            n->op == GGML_OP_UPSCALE || n->op == GGML_OP_TIMESTEP_EMBEDDING ||
            n->op == GGML_OP_FLASH_ATTN_EXT || n->op == GGML_OP_SOFT_MAX ||
            ((n->op == GGML_OP_NORM || n->op == GGML_OP_RMS_NORM) && ggml_nrows(n) >= 4 && n->ne[0] >= 64)) {
            has_sd_op = true;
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
    auto cit = consumers.find(t);
    if (cit == consumers.end() || cit->second.empty()) return -1;
    const int j = cit->second.front();
    if (j <= start_idx || claimed[static_cast<size_t>(j)]) return -1;
    return j;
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

bool SegmentPlanner::has_deferral_hazard(
    const std::vector<int>& owned,
    const ggml_tensor* const* resident_safe,
    size_t n_resident_safe) const {
    if (owned.size() < 2u) return false;
    const int first = owned.front();
    const int last = owned.back();
    if (first >= last || last - first + 1 == static_cast<int>(owned.size())) return false;

    auto is_owned = [&](int idx) noexcept -> bool {
        return std::binary_search(owned.begin(), owned.end(), idx);
    };
    auto is_res_safe = [&](const ggml_tensor* t) noexcept -> bool {
        for (size_t r = 0; r < n_resident_safe; ++r) {
            if (resident_safe[r] == t) return true;
        }
        return false;
    };
    auto root_base = [](const ggml_tensor* t) noexcept -> const ggml_tensor* {
        int guard = 0;
        while (t && t->view_src && guard++ < 8) t = t->view_src;
        return t;
    };

    auto it_begin = std::upper_bound(write_nodes.begin(), write_nodes.end(), first);
    if (it_begin == write_nodes.end() || *it_begin >= last) return false;

    // Deferring node j < last until `last` is unsafe if any intervening writer k in (j, last)
    // overwrites the GGML buffer memory of an external activation input consumed by node j,
    // UNLESS that input is held in ResidentBf16Pool (keyed by ggml_tensor* pointer, immune to
    // ggml_gallocr GGML-buffer reuse) and read exclusively on NPU.
    for (int j : owned) {
        if (j >= last) continue;
        const ggml_tensor* nj = ggml_graph_node(cgraph, j);
        if (!nj) continue;
        auto it_k = std::upper_bound(it_begin, write_nodes.end(), j);
        if (it_k == write_nodes.end() || *it_k >= last) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor* src = nj->src[s];
            if (!src || !src->data) continue;
            const int src_idx = node_index(src);
            if (src_idx >= 0 && is_owned(src_idx)) continue;
            if (n_resident_safe > 0 && is_res_safe(src)) continue;
            const void* sbuf = nullptr;
            uint64_t slo = 0, shi = 0;
            if (src_idx >= 0) {
                const auto& si = node_buf[static_cast<size_t>(src_idx)];
                if (si.is_weight || si.hi <= si.lo) continue;
                sbuf = si.buf; slo = si.lo; shi = si.hi;
            } else {
                const ggml_tensor* sbase = root_base(src);
                if (!sbase || !sbase->buffer ||
                    sbase->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                    continue;
                }
                sbuf = sbase->buffer;
                slo = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src->data));
                shi = slo + static_cast<uint64_t>(ggml_nbytes(src));
                if (shi <= slo) continue;
            }
            for (auto it = it_k; it != write_nodes.end() && *it < last; ++it) {
                const int k = *it;
                if (is_owned(k)) continue;
                const auto& ki = node_buf[static_cast<size_t>(k)];
                if (ki.buf != sbuf) continue;
                if (slo < ki.hi && ki.lo < shi) {
                    return true;
                }
            }
        }
    }
    return false;
}

static bool try_parse_4d_strided_view(const ggml_tensor* t, SdGraphSegment::Strided4dViewSpec& out);

bool SegmentPlanner::claim(SdGraphSegment& seg, std::vector<int>& owned) {
    std::sort(owned.begin(), owned.end());
    owned.erase(std::unique(owned.begin(), owned.end()), owned.end());
    // Reject any fusion claim that would swallow an explicit GGML_TENSOR_FLAG_OUTPUT
    // intermediate node without materializing it.
    for (int oi : owned) {
        const ggml_tensor* on = ggml_graph_node(cgraph, oi);
        if (on && on != seg.output && (on->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
    }
    // Allow external NPU-read F32 computed activations to defer exact resident-producer
    // verification until merge_all() (after Pass 1a+1b+1c have claimed all producers).
    const ggml_tensor* opt_res[20];
    size_t n_opt_res = 0;
    auto maybe_add = [&](const ggml_tensor* t) {
        if (t && t->op != GGML_OP_NONE && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
            n_opt_res < 20u) {
            opt_res[n_opt_res++] = t;
        }
    };
    maybe_add(seg.input);
    maybe_add(seg.attn_q);
    maybe_add(seg.attn_k);
    maybe_add(seg.attn_v);
    maybe_add(seg.attn_p_rel);
    maybe_add(seg.elem_b);
    maybe_add(seg.concat_b);
    maybe_add(seg.glu_up_input);
    maybe_add(seg.lin_residual);
    maybe_add(seg.gres_residual);
    maybe_add(seg.adaln_scale);
    maybe_add(seg.adaln_scale1);
    maybe_add(seg.adaln_shift);
    maybe_add(seg.adaln_shift1);
    maybe_add(seg.adaln_mask_rep);
    maybe_add(seg.gres_gate);
    maybe_add(seg.gres_gate1);
    maybe_add(seg.gres_mask_rep);
    if (has_deferral_hazard(owned, opt_res, n_opt_res)) return false;
    seg.owned_nodes = std::move(owned);
    seg.last_node_idx = seg.owned_nodes.back();
    for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
    raw_segs.push_back(std::move(seg));
    return true;
}

void SegmentPlanner::match_conv_transpose_1d(int i, const ggml_tensor* n) {
    if (n->op != GGML_OP_CONV_TRANSPOSE_1D || !n->src[0] || !n->src[1] ||
        n->type != GGML_TYPE_F32 || n->src[1]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(n->src[1])) {
        return;
    }
    const ggml_tensor* w = n->src[0];
    const ggml_tensor* x = n->src[1];
    if (w->op != GGML_OP_NONE || !is_static_weight_buf(w->buffer)) return;
    if (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16) return;
    if (x->ne[2] != 1 || x->ne[3] != 1 || w->ne[3] != 1 || w->ne[2] != x->ne[1]) return;
    const int32_t stride = op_param_i32(n, 0);
    const int32_t pad = op_param_i32(n, 1);
    const int32_t dil = op_param_i32(n, 2);
    if (stride < 1 || stride > 16 || pad != 0 || dil != 1) return;

    const uint32_t OC = static_cast<uint32_t>(w->ne[1]);
    const ggml_tensor* cur = n;
    int cur_idx = i;
    std::vector<int> owned{i};
    uint32_t crop_left = 0, crop_right = 0;

    // Absorb optional CONT / RESHAPE_2D([L_full, OC]) wrappers before slice/bias
    auto absorb_cont_or_same_reshape = [&](const ggml_tensor*& c, int& ci, std::vector<int>& own) {
        for (int step = 0; step < 3; ++step) {
            const int ni = find_single_consumer(c, ci);
            if (ni < 0) break;
            const ggml_tensor* cand = ggml_graph_node(cgraph, ni);
            if ((cand->op == GGML_OP_CONT || cand->op == GGML_OP_RESHAPE) &&
                cand->src[0] == c && cand->type == GGML_TYPE_F32 &&
                cand->ne[0] == c->ne[0] && cand->ne[1] == c->ne[1] &&
                cand->ne[2] == 1 && cand->ne[3] == 1) {
                own.push_back(ni);
                c = cand;
                ci = ni;
            } else {
                break;
            }
        }
    };
    absorb_cont_or_same_reshape(cur, cur_idx, owned);

    // Optional symmetric/asymmetric slice along dim 0: VIEW(cur, off=crop_left*4) [-> CONT]
    const int sl_v_idx = find_single_consumer(cur, cur_idx);
    if (sl_v_idx >= 0) {
        const ggml_tensor* v = ggml_graph_node(cgraph, sl_v_idx);
        if (v->op == GGML_OP_VIEW && v->src[0] == cur && v->type == GGML_TYPE_F32 &&
            v->ne[1] == cur->ne[1] && v->ne[2] == 1 && v->ne[3] == 1 && v->ne[0] < cur->ne[0]) {
            size_t rel_bytes = 0;
            std::memcpy(&rel_bytes, v->op_params, sizeof(rel_bytes));
            if ((rel_bytes % sizeof(float)) == 0) {
                const uint32_t cl = static_cast<uint32_t>(rel_bytes / sizeof(float));
                if (cl + static_cast<uint32_t>(v->ne[0]) <= static_cast<uint32_t>(cur->ne[0])) {
                    const uint32_t cr = static_cast<uint32_t>(cur->ne[0]) - cl - static_cast<uint32_t>(v->ne[0]);
                    const int c_idx = find_single_consumer(v, sl_v_idx);
                    if (c_idx >= 0 && ggml_graph_node(cgraph, c_idx)->op == GGML_OP_CONT) {
                        crop_left = cl;
                        crop_right = cr;
                        owned.push_back(sl_v_idx);
                        owned.push_back(c_idx);
                        cur = ggml_graph_node(cgraph, c_idx);
                        cur_idx = c_idx;
                    } else {
                        crop_left = cl;
                        crop_right = cr;
                        owned.push_back(sl_v_idx);
                        cur = v;
                        cur_idx = sl_v_idx;
                    }
                }
            }
        }
    }

    // Optional + ADD(cur, bias [1, OC, 1, 1] or REPEAT([CONT(]RESHAPE(bias, 1, OC)[)], cur))
    const ggml_tensor* bias = nullptr;
    const int badd_idx = find_single_consumer(cur, cur_idx);
    if (badd_idx >= 0) {
        const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
        if (badd->op == GGML_OP_ADD && (badd->src[0] == cur || badd->src[1] == cur)) {
            const ggml_tensor* b_arg = (badd->src[0] == cur) ? badd->src[1] : badd->src[0];
            if (b_arg && b_arg->type == GGML_TYPE_F32 && b_arg->ne[1] == static_cast<int64_t>(OC) &&
                b_arg->ne[2] == 1 && b_arg->ne[3] == 1) {
                std::vector<int> b_owned;
                const ggml_tensor* bp = b_arg;
                if (bp->op == GGML_OP_REPEAT && bp->src[0] && bp->ne[0] == cur->ne[0]) {
                    int ridx = -1;
                    if (is_unclaimed_node(bp, ridx) && use_count(bp) == 1) b_owned.push_back(ridx);
                    bp = bp->src[0];
                }
                if (bp && bp->ne[0] == 1 && bp->ne[1] == static_cast<int64_t>(OC) &&
                    bp->ne[2] == 1 && bp->ne[3] == 1) {
                    const ggml_tensor* b_logical = bp;
                    for (int depth = 0; depth < 3 && b_logical; ++depth) {
                        int pidx = -1;
                        if (b_logical->op == GGML_OP_CONT && b_logical->src[0] &&
                            ggml_is_contiguous(b_logical->src[0]) &&
                            b_logical->type == b_logical->src[0]->type &&
                            ggml_nelements(b_logical) == ggml_nelements(b_logical->src[0])) {
                            if (is_unclaimed_node(b_logical, pidx) && use_count(b_logical) == 1) {
                                b_owned.push_back(pidx);
                            }
                            b_logical = b_logical->src[0];
                            continue;
                        }
                        const ggml_tensor* next = peel_identity_reshape(b_logical);
                        if (next != b_logical) {
                            const ggml_tensor* step = b_logical;
                            while (step && step != next) {
                                if (is_unclaimed_node(step, pidx) && use_count(step) == 1 &&
                                    step->op == GGML_OP_RESHAPE) {
                                    b_owned.push_back(pidx);
                                }
                                step = step->src[0];
                            }
                            b_logical = next;
                            continue;
                        }
                        break;
                    }
                    if (is_static_f32_param_view(b_logical, static_cast<int64_t>(OC))) {
                        bias = b_logical;
                        owned.insert(owned.end(), b_owned.begin(), b_owned.end());
                        owned.push_back(badd_idx);
                        cur = badd;
                        cur_idx = badd_idx;
                        absorb_cont_or_same_reshape(cur, cur_idx, owned);
                    }
                }
            }
        }
    }

    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::ConvTranspose1D;
    seg.input = x;
    seg.output = cur;
    seg.weight = w;
    seg.bias = bias;
    seg.ct1d_stride = static_cast<uint32_t>(stride);
    seg.ct1d_crop_left = crop_left;
    seg.ct1d_crop_right = crop_right;
    claim(seg, owned);
}

void SegmentPlanner::match_expanded_conv_transpose_1d(int i, const ggml_tensor* n) {
    // Pure-topological expanded 1D transposed convolution (matmul + K strided ACCs):
    //   x ([L_in, IC]) -> [RESHAPE] -> TRANSPOSE -> CONT -> MUL_MAT(W [IC, OC*K], xt)
    //   -> RESHAPE([K, OC, L_in]) -> PERMUTE(2,0,1,3) -> CONT ([OC, L_in, K])
    //   -> K x (VIEW([OC, L_in]) + ACC into REPEAT(0.0, [OC, L_full]))
    //   -> TRANSPOSE -> CONT ([L_full, OC]) [+ optional VIEW slice] [+ optional ADD(bias)]
    if (n->op != GGML_OP_MUL_MAT || !n->src[0] || !n->src[1] ||
        n->type != GGML_TYPE_F32 || n->ne[2] != 1 || n->ne[3] != 1) {
        return;
    }
    const ggml_tensor* w = n->src[0];
    const ggml_tensor* xt = n->src[1];
    if (w->op != GGML_OP_NONE || !is_static_weight_buf(w->buffer)) return;
    if (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16) return;
    if (w->ne[2] != 1 || w->ne[3] != 1 || xt->type != GGML_TYPE_F32 || xt->ne[2] != 1 || xt->ne[3] != 1) return;

    const uint32_t IC = static_cast<uint32_t>(w->ne[0]);
    const uint32_t OC_K = static_cast<uint32_t>(w->ne[1]);
    const uint32_t L_in = static_cast<uint32_t>(xt->ne[1]);
    if (IC == 0 || OC_K == 0 || L_in == 0 || xt->ne[0] != static_cast<int64_t>(IC)) return;

    // 1. Trace input: x_in ([L_in, IC]) -> [RESHAPE] -> TRANSPOSE -> CONT -> xt
    int xt_ci = -1, tr_in_i = -1;
    if (!is_unclaimed_node(xt, xt_ci) || xt->op != GGML_OP_CONT || use_count(xt) != 1 || !xt->src[0]) return;
    const ggml_tensor* tr_in = xt->src[0];
    if (!is_unclaimed_node(tr_in, tr_in_i) || tr_in->op != GGML_OP_TRANSPOSE || use_count(tr_in) != 1 || !tr_in->src[0]) return;
    std::vector<int> owned{xt_ci, tr_in_i, i};
    const ggml_tensor* x_in = tr_in->src[0];
    int xr_i = -1;
    if (x_in->op == GGML_OP_RESHAPE && x_in->src[0] && is_unclaimed_node(x_in, xr_i) && use_count(x_in) == 1 &&
        x_in->src[0]->ne[0] == static_cast<int64_t>(L_in) && x_in->src[0]->ne[1] == static_cast<int64_t>(IC) &&
        x_in->src[0]->ne[2] == 1 && x_in->src[0]->ne[3] == 1) {
        owned.push_back(xr_i);
        x_in = x_in->src[0];
    }
    if (!x_in || x_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(x_in) ||
        x_in->ne[0] != static_cast<int64_t>(L_in) || x_in->ne[1] != static_cast<int64_t>(IC) ||
        x_in->ne[2] != 1 || x_in->ne[3] != 1) {
        return;
    }

    // 2. Forward: MUL_MAT -> RESHAPE([K, OC, L_in]) -> PERMUTE(2,0,1,3) -> CONT([OC, L_in, K])
    const int r3_i = find_single_consumer(n, i);
    if (r3_i < 0) return;
    const ggml_tensor* r3 = ggml_graph_node(cgraph, r3_i);
    if (r3->op != GGML_OP_RESHAPE || r3->ne[3] != 1 || r3->ne[2] != static_cast<int64_t>(L_in)) return;
    const uint32_t K = static_cast<uint32_t>(r3->ne[0]);
    const uint32_t OC = static_cast<uint32_t>(r3->ne[1]);
    if (K < 2u || K > 64u || OC == 0 || K * OC != OC_K) return;

    const int pm_i = find_single_consumer(r3, r3_i);
    if (pm_i < 0) return;
    const ggml_tensor* pm = ggml_graph_node(cgraph, pm_i);
    if (pm->op != GGML_OP_PERMUTE ||
        op_param_i32(pm, 0) != 2 || op_param_i32(pm, 1) != 0 ||
        op_param_i32(pm, 2) != 1 || op_param_i32(pm, 3) != 3) {
        return;
    }
    const int ct_i = find_single_consumer(pm, pm_i);
    if (ct_i < 0) return;
    const ggml_tensor* ct = ggml_graph_node(cgraph, ct_i);
    if (ct->op != GGML_OP_CONT || use_count(ct) != static_cast<int>(K) ||
        ct->ne[0] != static_cast<int64_t>(OC) || ct->ne[1] != static_cast<int64_t>(L_in) ||
        ct->ne[2] != static_cast<int64_t>(K) || ct->ne[3] != 1) {
        return;
    }
    owned.push_back(r3_i);
    owned.push_back(pm_i);
    owned.push_back(ct_i);

    // 3. Match K x (VIEW([OC, L_in], off=kk*OC*L_in*4) -> ACC(prev, view, stride*OC*4, ..., kk*OC*4))
    auto cit = consumers.find(ct);
    if (cit == consumers.end() || cit->second.size() != static_cast<size_t>(K)) return;

    std::vector<int> view_by_k(K, -1);
    std::vector<int> acc_by_k(K, -1);
    const size_t slice_bytes = static_cast<size_t>(OC) * L_in * sizeof(float);
    for (int vi : cit->second) {
        if (claimed[static_cast<size_t>(vi)]) return;
        const ggml_tensor* v = ggml_graph_node(cgraph, vi);
        if (v->op != GGML_OP_VIEW || use_count(v) != 1 ||
            v->ne[0] != static_cast<int64_t>(OC) || v->ne[1] != static_cast<int64_t>(L_in) ||
            v->ne[2] != 1 || v->ne[3] != 1 || v->nb[1] != static_cast<size_t>(OC) * sizeof(float)) {
            return;
        }
        size_t rel_off = 0;
        std::memcpy(&rel_off, v->op_params, sizeof(rel_off));
        if ((rel_off % slice_bytes) != 0) return;
        const uint32_t kk = static_cast<uint32_t>(rel_off / slice_bytes);
        if (kk >= K || view_by_k[kk] >= 0) return;
        const int ai = find_single_consumer(v, vi);
        if (ai < 0) return;
        const ggml_tensor* acc = ggml_graph_node(cgraph, ai);
        if (acc->op != GGML_OP_ACC || acc->src[1] != v || !acc->src[0]) return;
        view_by_k[kk] = vi;
        acc_by_k[kk] = ai;
    }

    uint32_t stride = 0;
    uint32_t L_full = 0;
    const ggml_tensor* prev_acc = nullptr;
    for (uint32_t kk = 0; kk < K; ++kk) {
        if (view_by_k[kk] < 0 || acc_by_k[kk] < 0) return;
        const ggml_tensor* acc = ggml_graph_node(cgraph, acc_by_k[kk]);
        if (kk == 0) {
            const ggml_tensor* zrep = acc->src[0];
            if (zrep->op != GGML_OP_REPEAT || !zrep->src[0] || ggml_nelements(zrep->src[0]) != 1 ||
                zrep->src[0]->op != GGML_OP_NONE || !zrep->src[0]->data ||
                zrep->src[0]->type != GGML_TYPE_F32 ||
                zrep->ne[0] != static_cast<int64_t>(OC) || zrep->ne[2] != 1 || zrep->ne[3] != 1) {
                return;
            }
            float zv = 1.0f;
            if (zrep->src[0]->buffer) {
                ggml_backend_tensor_get(zrep->src[0], &zv, 0, sizeof(float));
            } else {
                std::memcpy(&zv, zrep->src[0]->data, sizeof(float));
            }
            if (zv != 0.0f) return;
            L_full = static_cast<uint32_t>(zrep->ne[1]);
            int zrep_i = -1;
            if (is_unclaimed_node(zrep, zrep_i) && use_count(zrep) == 1) owned.push_back(zrep_i);
        } else {
            if (acc->src[0] != prev_acc) return;
        }
        if (kk + 1u < K && use_count(acc) != 1) return;
        const uint32_t nb1 = static_cast<uint32_t>(op_param_i32(acc, 0));
        const uint32_t acc_off = static_cast<uint32_t>(op_param_i32(acc, 3));
        const uint32_t row_bytes = OC * static_cast<uint32_t>(sizeof(float));
        if ((nb1 % row_bytes) != 0 || acc_off != kk * row_bytes) return;
        const uint32_t st_k = nb1 / row_bytes;
        if (st_k < 1u || st_k > 16u) return;
        if (kk == 0) stride = st_k;
        else if (st_k != stride) return;
        if (acc->ne[0] != static_cast<int64_t>(OC) || acc->ne[1] != static_cast<int64_t>(L_full) ||
            acc->ne[2] != 1 || acc->ne[3] != 1) {
            return;
        }
        owned.push_back(view_by_k[kk]);
        owned.push_back(acc_by_k[kk]);
        prev_acc = acc;
    }
    if (stride == 0 || L_full != (L_in - 1u) * stride + K) return;

    // 4. Final ACC -> TRANSPOSE([L_full, OC]) -> CONT([L_full, OC])
    const int last_acc_i = acc_by_k[K - 1u];
    const int tr_out_i = find_single_consumer(prev_acc, last_acc_i);
    if (tr_out_i < 0) return;
    const ggml_tensor* tr_out = ggml_graph_node(cgraph, tr_out_i);
    if (tr_out->op != GGML_OP_TRANSPOSE || tr_out->ne[0] != static_cast<int64_t>(L_full) ||
        tr_out->ne[1] != static_cast<int64_t>(OC) || tr_out->ne[2] != 1 || tr_out->ne[3] != 1) {
        return;
    }
    const int ct_out_i = find_single_consumer(tr_out, tr_out_i);
    if (ct_out_i < 0) return;
    const ggml_tensor* ct_out = ggml_graph_node(cgraph, ct_out_i);
    if (ct_out->op != GGML_OP_CONT) return;
    owned.push_back(tr_out_i);
    owned.push_back(ct_out_i);

    const ggml_tensor* cur = ct_out;
    int cur_idx = ct_out_i;
    uint32_t crop_left = 0, crop_right = 0;

    // 5. Optional symmetric/asymmetric slice along dim 0: VIEW(cur, off=crop_left*4) -> CONT
    const int sl_v_idx = find_single_consumer(cur, cur_idx);
    if (sl_v_idx >= 0) {
        const ggml_tensor* v = ggml_graph_node(cgraph, sl_v_idx);
        if (v->op == GGML_OP_VIEW && v->src[0] == cur && v->type == GGML_TYPE_F32 &&
            v->ne[1] == cur->ne[1] && v->ne[2] == 1 && v->ne[3] == 1 && v->ne[0] < cur->ne[0]) {
            size_t rel_bytes = 0;
            std::memcpy(&rel_bytes, v->op_params, sizeof(rel_bytes));
            if ((rel_bytes % sizeof(float)) == 0) {
                const uint32_t cl = static_cast<uint32_t>(rel_bytes / sizeof(float));
                if (cl + static_cast<uint32_t>(v->ne[0]) <= static_cast<uint32_t>(cur->ne[0])) {
                    const uint32_t cr = static_cast<uint32_t>(cur->ne[0]) - cl - static_cast<uint32_t>(v->ne[0]);
                    const int c_idx = find_single_consumer(v, sl_v_idx);
                    if (c_idx >= 0 && ggml_graph_node(cgraph, c_idx)->op == GGML_OP_CONT) {
                        crop_left = cl;
                        crop_right = cr;
                        owned.push_back(sl_v_idx);
                        owned.push_back(c_idx);
                        cur = ggml_graph_node(cgraph, c_idx);
                        cur_idx = c_idx;
                    }
                }
            }
        }
    }

    // 6. Optional + ADD(cur, bias [1, OC, 1, 1])
    const ggml_tensor* bias = nullptr;
    const int badd_idx = find_single_consumer(cur, cur_idx);
    if (badd_idx >= 0) {
        const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
        if (badd->op == GGML_OP_ADD && (badd->src[0] == cur || badd->src[1] == cur)) {
            const ggml_tensor* b_arg = (badd->src[0] == cur) ? badd->src[1] : badd->src[0];
            if (b_arg && b_arg->type == GGML_TYPE_F32 && b_arg->ne[1] == static_cast<int64_t>(OC) &&
                b_arg->ne[2] == 1 && b_arg->ne[3] == 1) {
                std::vector<int> b_owned;
                const ggml_tensor* bp = b_arg;
                if (bp->op == GGML_OP_REPEAT && bp->src[0] && bp->ne[0] == cur->ne[0]) {
                    int ridx = -1;
                    if (is_unclaimed_node(bp, ridx) && use_count(bp) == 1) b_owned.push_back(ridx);
                    bp = bp->src[0];
                }
                if (bp && bp->ne[0] == 1 && bp->ne[1] == static_cast<int64_t>(OC) &&
                    bp->ne[2] == 1 && bp->ne[3] == 1) {
                    const ggml_tensor* b_logical = bp;
                    for (int depth = 0; depth < 3 && b_logical; ++depth) {
                        int pidx = -1;
                        if (b_logical->op == GGML_OP_CONT && b_logical->src[0] &&
                            ggml_is_contiguous(b_logical->src[0]) &&
                            b_logical->type == b_logical->src[0]->type &&
                            ggml_nelements(b_logical) == ggml_nelements(b_logical->src[0])) {
                            if (is_unclaimed_node(b_logical, pidx) && use_count(b_logical) == 1) {
                                b_owned.push_back(pidx);
                            }
                            b_logical = b_logical->src[0];
                            continue;
                        }
                        const ggml_tensor* next = peel_identity_reshape(b_logical);
                        if (next != b_logical) {
                            const ggml_tensor* step = b_logical;
                            while (step && step != next) {
                                if (is_unclaimed_node(step, pidx) && use_count(step) == 1 &&
                                    step->op == GGML_OP_RESHAPE) {
                                    b_owned.push_back(pidx);
                                }
                                step = step->src[0];
                            }
                            b_logical = next;
                            continue;
                        }
                        break;
                    }
                    if (is_static_f32_param_view(b_logical, static_cast<int64_t>(OC))) {
                        bias = b_logical;
                        owned.insert(owned.end(), b_owned.begin(), b_owned.end());
                        owned.push_back(badd_idx);
                        cur = badd;
                        cur_idx = badd_idx;
                    }
                }
            }
        }
    }

    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::ConvTranspose1D;
    seg.input = x_in;
    seg.output = cur;
    seg.weight = w;
    seg.bias = bias;
    seg.ct1d_stride = stride;
    seg.ct1d_crop_left = crop_left;
    seg.ct1d_crop_right = crop_right;
    seg.ct1d_weight_ic_koc = true;
    seg.ct1d_kernel = K;
    seg.ct1d_oc = OC;
    claim(seg, owned);
}

void SegmentPlanner::match_activation_or_snake_1d(int i, const ggml_tensor* sin_n) {
    if (sin_n->op != GGML_OP_SIN || !sin_n->src[0] || sin_n->type != GGML_TYPE_F32) return;
    if (sin_n->ne[2] < 1 || sin_n->ne[3] != 1 || sin_n->ne[0] < 1 || sin_n->ne[1] < 1) return;
    const int64_t C = sin_n->ne[1];
    const int64_t L_mid = sin_n->ne[0];

    auto is_static_w = [](const ggml_tensor* t) noexcept {
        return t && t->op == GGML_OP_NONE && is_static_weight_buf(t->buffer);
    };

    // 1. Match Snake core anchored at sin(x_mid * alpha_bcast)
    int mul_xa_idx = -1;
    const ggml_tensor* mul_xa = sin_n->src[0];
    if (!is_unclaimed_node(mul_xa, mul_xa_idx) || mul_xa->op != GGML_OP_MUL ||
        use_count(mul_xa) != 1 || !mul_xa->src[0] || !mul_xa->src[1]) {
        return;
    }
    const ggml_tensor* x_mid = nullptr;
    const ggml_tensor* a_bcast = nullptr;
    bool a_is_repeated = false;
    if (mul_xa->src[0]->ne[0] == L_mid && mul_xa->src[0]->ne[1] == C &&
        mul_xa->src[1]->ne[0] == 1 && mul_xa->src[1]->ne[1] == C) {
        x_mid = mul_xa->src[0];
        a_bcast = mul_xa->src[1];
    } else if (mul_xa->src[1]->ne[0] == L_mid && mul_xa->src[1]->ne[1] == C &&
               mul_xa->src[0]->ne[0] == 1 && mul_xa->src[0]->ne[1] == C) {
        x_mid = mul_xa->src[1];
        a_bcast = mul_xa->src[0];
    } else if (mul_xa->src[0]->ne[0] == L_mid && mul_xa->src[0]->ne[1] == C &&
               mul_xa->src[1]->op == GGML_OP_REPEAT && mul_xa->src[1]->src[0] &&
               mul_xa->src[1]->src[0]->ne[0] == 1 && mul_xa->src[1]->src[0]->ne[1] == C) {
        x_mid = mul_xa->src[0];
        a_bcast = mul_xa->src[1];
        a_is_repeated = true;
    } else if (mul_xa->src[1]->ne[0] == L_mid && mul_xa->src[1]->ne[1] == C &&
               mul_xa->src[0]->op == GGML_OP_REPEAT && mul_xa->src[0]->src[0] &&
               mul_xa->src[0]->src[0]->ne[0] == 1 && mul_xa->src[0]->src[0]->ne[1] == C) {
        x_mid = mul_xa->src[1];
        a_bcast = mul_xa->src[0];
        a_is_repeated = true;
    } else {
        return;
    }

    std::vector<int> snake_owned{mul_xa_idx, i};
    const ggml_tensor* alpha_leaf = nullptr;
    bool exp_params = false;
    std::vector<int> a_rep_owned;
    int a_shared_reshape_idx = -1;
    {
        const ggml_tensor* p = a_bcast;
        int pidx = -1;
        if (a_is_repeated && p->op == GGML_OP_REPEAT && p->src[0]) {
            if (is_unclaimed_node(p, pidx) && use_count(p) <= 2) a_rep_owned.push_back(pidx);
            p = p->src[0];
        }
        if (is_unclaimed_node(p, pidx) && p->op == GGML_OP_RESHAPE && p->src[0] &&
            (use_count(p) == 1 || (!a_is_repeated && p == a_bcast && use_count(p) == 2))) {
            if (use_count(p) == 1) (a_is_repeated ? a_rep_owned : snake_owned).push_back(pidx);
            else a_shared_reshape_idx = pidx;
            p = p->src[0];
        }
        if (is_unclaimed_node(p, pidx) && p->op == GGML_OP_UNARY &&
            ggml_get_unary_op(p) == GGML_UNARY_OP_EXP && use_count(p) == 1 && p->src[0]) {
            (a_is_repeated ? a_rep_owned : snake_owned).push_back(pidx);
            p = p->src[0];
            exp_params = true;
        }
        if (!is_static_w(p) || ggml_nelements(p) != C) return;
        alpha_leaf = p;
    }

    // sin_n -> sq = MUL(sin_n, sin_n) (uses[sin_n]==2, consumers[sin_n].size()==1) or SQR(sin_n)
    auto cit_sin = consumers.find(sin_n);
    if (cit_sin == consumers.end() || cit_sin->second.size() != 1u) return;
    const int sq_idx = cit_sin->second.front();
    if (sq_idx <= i || claimed[static_cast<size_t>(sq_idx)]) return;
    const ggml_tensor* sq = ggml_graph_node(cgraph, sq_idx);
    const bool is_sq = (sq->op == GGML_OP_MUL && sq->src[0] == sin_n && sq->src[1] == sin_n) ||
                       (sq->op == GGML_OP_SQR && sq->src[0] == sin_n);
    if (!is_sq) return;
    snake_owned.push_back(sq_idx);

    const int div_idx = find_single_consumer(sq, sq_idx);
    if (div_idx < 0) return;
    const ggml_tensor* div_n = ggml_graph_node(cgraph, div_idx);
    bool inv_beta_mul = false;
    float eps_val = 1e-9f;
    const ggml_tensor* beta_leaf = nullptr;

    if (div_n->op == GGML_OP_DIV && div_n->src[0] == sq && div_n->src[1]) {
        snake_owned.push_back(div_idx);
        int den_idx = -1;
        const ggml_tensor* den = div_n->src[1];
        if (is_unclaimed_node(den, den_idx) && den->op == GGML_OP_SCALE && use_count(den) == 1 &&
            den->src[0] == a_bcast && op_param_f32(den, 0) == 1.0f && !exp_params) {
            // Direct ggml_scale_bias(alpha_bcast, 1.0f, eps) denominator
            snake_owned.push_back(den_idx);
            eps_val = op_param_f32(den, 1);
            beta_leaf = alpha_leaf;
            if (a_shared_reshape_idx >= 0) snake_owned.push_back(a_shared_reshape_idx);
            if (a_is_repeated && use_count(a_bcast) == 2) {
                snake_owned.insert(snake_owned.end(), a_rep_owned.begin(), a_rep_owned.end());
            }
        } else {
            // Denom = ADD(beta_bcast, eps_t)
            if (!is_unclaimed_node(den, den_idx) || den->op != GGML_OP_ADD || use_count(den) != 1 ||
                !den->src[0] || !den->src[1]) {
                return;
            }
            snake_owned.push_back(den_idx);
            const ggml_tensor* b_bcast = nullptr;
            const ggml_tensor* eps_t = nullptr;
            if (den->src[0]->ne[0] == 1 && den->src[0]->ne[1] == C && ggml_nelements(den->src[1]) == 1) {
                b_bcast = den->src[0];
                eps_t = den->src[1];
            } else if (den->src[1]->ne[0] == 1 && den->src[1]->ne[1] == C && ggml_nelements(den->src[0]) == 1) {
                b_bcast = den->src[1];
                eps_t = den->src[0];
            } else {
                return;
            }
            {
                int eidx = -1;
                if (is_unclaimed_node(eps_t, eidx) && eps_t->op == GGML_OP_SCALE && use_count(eps_t) == 1) {
                    eps_val = op_param_f32(eps_t, 0);
                    snake_owned.push_back(eidx);
                    // Also claim single-use scalar constant-fill ancestors (ggml_ext_ones = REPEAT/SCALE)
                    const ggml_tensor* ep = eps_t->src[0];
                    for (int depth = 0; depth < 4 && ep; ++depth) {
                        int ep_i = -1;
                        if (!is_unclaimed_node(ep, ep_i) || use_count(ep) != 1 || ggml_nelements(ep) != 1) break;
                        if (ep->op == GGML_OP_REPEAT || ep->op == GGML_OP_SCALE ||
                            ep->op == GGML_OP_RESHAPE || ep->op == GGML_OP_CONT) {
                            snake_owned.push_back(ep_i);
                            ep = ep->src[0];
                        } else {
                            break;
                        }
                    }
                }
            }
            const ggml_tensor* p = b_bcast;
            int pidx = -1;
            if (exp_params) {
                if (is_unclaimed_node(p, pidx) && p->op == GGML_OP_RESHAPE && use_count(p) == 1 && p->src[0]) {
                    snake_owned.push_back(pidx);
                    p = p->src[0];
                }
                if (is_unclaimed_node(p, pidx) && p->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(p) == GGML_UNARY_OP_EXP && use_count(p) == 1 && p->src[0]) {
                    snake_owned.push_back(pidx);
                    p = p->src[0];
                } else {
                    return;
                }
                if (!is_static_w(p) || ggml_nelements(p) != C) return;
                beta_leaf = p;
            } else {
                if (p != alpha_leaf) return;
                beta_leaf = alpha_leaf;
            }
        }
    } else if (div_n->op == GGML_OP_MUL && !exp_params &&
               ((div_n->src[0] == sq && div_n->src[1]) || (div_n->src[1] == sq && div_n->src[0]))) {
        // Multiplicative pre-inverted SnakeBeta: x + sqr(sin(x * alpha_exp)) * inv_beta_exp
        const ggml_tensor* ib = (div_n->src[0] == sq) ? div_n->src[1] : div_n->src[0];
        if (!ib || ib->ne[0] != 1 || ib->ne[1] != C || ggml_nelements(ib) != C) return;
        const ggml_tensor* p = ib;
        int pidx = -1;
        if (is_unclaimed_node(p, pidx) && p->op == GGML_OP_RESHAPE && use_count(p) == 1 && p->src[0]) {
            snake_owned.push_back(pidx);
            p = p->src[0];
        }
        if (!is_static_w(p) || ggml_nelements(p) != C) return;
        snake_owned.push_back(div_idx);
        beta_leaf = p;
        inv_beta_mul = true;
    } else {
        return;
    }

    const int add_idx = find_single_consumer(div_n, div_idx);
    if (add_idx < 0) return;
    const ggml_tensor* snake_out = ggml_graph_node(cgraph, add_idx);
    if (snake_out->op != GGML_OP_ADD ||
        !((snake_out->src[0] == x_mid && snake_out->src[1] == div_n) ||
          (snake_out->src[1] == x_mid && snake_out->src[0] == div_n))) {
        return;
    }
    snake_owned.push_back(add_idx);

    // 2. Try to expand into full Fused Anti-Aliased Activation1D (up2x K=12 + SnakeBeta1D + down2x K=12)
    auto try_match_activation_1d = [&]() -> bool {
        if (!exp_params || (L_mid % 2) != 0 || L_mid < 2) return false;
        const int64_t L_orig = L_mid / 2;
        if (use_count(x_mid) != 2) return false; // exclusively consumed by mul_xa & snake_out

        std::vector<int> act_owned = snake_owned;
        auto push_unclaimed = [&](const ggml_tensor* t, int& out_idx) -> bool {
            if (!is_unclaimed_node(t, out_idx)) return false;
            act_owned.push_back(out_idx);
            return true;
        };

        // --- Upward trace from x_mid: slice(15,-15) <- reshape <- scale(2) <- [slice] <- conv1d(rev_up[12], x_flat, s=1, p=11) ---
        int xm_c_idx = -1, xm_v_idx = -1;
        const ggml_tensor* xm_v = x_mid;
        if (is_unclaimed_node(x_mid, xm_c_idx) && x_mid->op == GGML_OP_CONT && x_mid->src[0]) {
            act_owned.push_back(xm_c_idx);
            xm_v = x_mid->src[0];
        }
        if (!push_unclaimed(xm_v, xm_v_idx) || xm_v->op != GGML_OP_VIEW || !xm_v->src[0]) return false;
        size_t sl_off = 0;
        std::memcpy(&sl_off, xm_v->op_params, sizeof(sl_off));
        if (sl_off != 15u * sizeof(float)) return false;
        const ggml_tensor* up_4d = xm_v->src[0];
        if (up_4d->ne[0] != L_mid + 30 || up_4d->ne[1] != C || use_count(up_4d) != 1) return false;

        int up4_idx = -1, upsc_idx = -1;
        if (!push_unclaimed(up_4d, up4_idx) || up_4d->op != GGML_OP_RESHAPE || !up_4d->src[0]) return false;
        const ggml_tensor* up_sc = up_4d->src[0];
        if (!push_unclaimed(up_sc, upsc_idx) || up_sc->op != GGML_OP_SCALE || !up_sc->src[0] ||
            use_count(up_sc) != 1 || std::fabs(op_param_f32(up_sc, 0) - 2.0f) > 1e-4f) {
            return false;
        }

        // Optional slice(0, out_time) after ggml_conv_1d
        const ggml_tensor* up_conv = up_sc->src[0];
        {
            int c_i = -1, v_i = -1;
            const ggml_tensor* cand = up_conv;
            if (is_unclaimed_node(cand, c_i) && cand->op == GGML_OP_CONT && use_count(cand) == 1 &&
                cand->src[0] && cand->src[0]->op == GGML_OP_VIEW &&
                is_unclaimed_node(cand->src[0], v_i) && use_count(cand->src[0]) == 1 &&
                cand->src[0]->src[0] && cand->src[0]->src[0]->op == GGML_OP_CONT) {
                size_t zoff = 0;
                std::memcpy(&zoff, cand->src[0]->op_params, sizeof(zoff));
                if (zoff == 0) {
                    act_owned.push_back(c_i);
                    act_owned.push_back(v_i);
                    up_conv = cand->src[0]->src[0];
                }
            }
        }
        // Unwind ggml_conv_1d: CONT <- PERMUTE <- RESHAPE <- MUL_MAT(RESHAPE(IM2COL(rev_f, x_flat)), RESHAPE(rev_f))
        int uc_idx = -1, up_idx = -1, ur3_idx = -1, umm_idx = -1, uri_idx = -1, uim_idx = -1;
        if (!push_unclaimed(up_conv, uc_idx) || up_conv->op != GGML_OP_CONT || use_count(up_conv) != 1) return false;
        const ggml_tensor* up_perm = up_conv->src[0];
        if (!push_unclaimed(up_perm, up_idx) || up_perm->op != GGML_OP_PERMUTE || use_count(up_perm) != 1) return false;
        const ggml_tensor* up_r3 = up_perm->src[0];
        if (!push_unclaimed(up_r3, ur3_idx) || up_r3->op != GGML_OP_RESHAPE || use_count(up_r3) != 1) return false;
        const ggml_tensor* up_mm = up_r3->src[0];
        if (!push_unclaimed(up_mm, umm_idx) || up_mm->op != GGML_OP_MUL_MAT || use_count(up_mm) != 1) return false;
        const ggml_tensor* up_ri = up_mm->src[0];
        if (!push_unclaimed(up_ri, uri_idx) || up_ri->op != GGML_OP_RESHAPE || use_count(up_ri) != 1) return false;
        const ggml_tensor* up_im = up_ri->src[0];
        if (!push_unclaimed(up_im, uim_idx) || up_im->op != GGML_OP_IM2COL || use_count(up_im) != 1) return false;
        if (op_param_i32(up_im, 0) != 1 || op_param_i32(up_im, 2) != 11 ||
            op_param_i32(up_im, 4) != 1 || op_param_i32(up_im, 6) != 0) {
            return false;
        }
        // Claim optional RESHAPE on rev_filter inside MUL_MAT
        int urw_idx = -1;
        if (is_unclaimed_node(up_mm->src[1], urw_idx) && up_mm->src[1]->op == GGML_OP_RESHAPE &&
            use_count(up_mm->src[1]) == 1) {
            act_owned.push_back(urw_idx);
        }

        // Trace rev_filter (chain of 11 CONCATs of 12 slices of up_filter[12])
        const ggml_tensor* rev_f = up_im->src[0];
        if (!rev_f || rev_f->ne[0] != 12 || rev_f->ne[1] != 1 || rev_f->ne[2] != 1) return false;
        const ggml_tensor* up_filter = nullptr;
        {
            std::vector<const ggml_tensor*> stack{rev_f};
            std::vector<int> rev_nodes;
            while (!stack.empty()) {
                const ggml_tensor* t = stack.back();
                stack.pop_back();
                if (!t) return false;
                if (is_static_w(t)) {
                    if (t->ne[0] != 12 || ggml_nelements(t) != 12) return false;
                    if (!up_filter) up_filter = t;
                    else if (up_filter != t) return false;
                    continue;
                }
                int tidx = -1;
                if (!is_unclaimed_node(t, tidx)) return false;
                if (t->op == GGML_OP_CONCAT || t->op == GGML_OP_CONT || t->op == GGML_OP_VIEW) {
                    rev_nodes.push_back(tidx);
                    if (t->src[0]) stack.push_back(t->src[0]);
                    if (t->op == GGML_OP_CONCAT && t->src[1]) stack.push_back(t->src[1]);
                } else {
                    return false;
                }
            }
            if (!up_filter) return false;
            for (int rn : rev_nodes) act_owned.push_back(rn);
        }

        // Trace x_flat: RESHAPE(CONCAT(x_r3, SCALE(x_r3, 0.0f), dim=0)) <- RESHAPE(x_pad_up)
        int xf_idx = -1, xfc_idx = -1, xfz_idx = -1, xr3_idx = -1;
        const ggml_tensor* x_flat = up_im->src[1];
        if (!push_unclaimed(x_flat, xf_idx) || x_flat->op != GGML_OP_RESHAPE || use_count(x_flat) != 1) return false;
        const ggml_tensor* xf_cat = x_flat->src[0];
        if (!push_unclaimed(xf_cat, xfc_idx) || xf_cat->op != GGML_OP_CONCAT ||
            op_param_i32(xf_cat, 0) != 0 || use_count(xf_cat) != 1) {
            return false;
        }
        const ggml_tensor* x_r3 = xf_cat->src[0];
        const ggml_tensor* x_zero = xf_cat->src[1];
        if (!push_unclaimed(x_zero, xfz_idx) || x_zero->op != GGML_OP_SCALE || x_zero->src[0] != x_r3 ||
            op_param_f32(x_zero, 0) != 0.0f || use_count(x_zero) != 1) {
            return false;
        }
        if (!push_unclaimed(x_r3, xr3_idx) || x_r3->op != GGML_OP_RESHAPE || use_count(x_r3) != 2) return false;

        // Trace replicate_pad_1d(x_in, 5, 5): CONCAT(CONCAT(rep_l, x_in), rep_r)
        const ggml_tensor* x_pad_up = x_r3->src[0];
        int xpr_idx = -1, xpl_idx = -1, r1_idx = -1, r2_idx = -1;
        if (!push_unclaimed(x_pad_up, xpr_idx) || x_pad_up->op != GGML_OP_CONCAT ||
            op_param_i32(x_pad_up, 0) != 0 || use_count(x_pad_up) != 1) {
            return false;
        }
        const ggml_tensor* c_left = x_pad_up->src[0];
        const ggml_tensor* rep_r = x_pad_up->src[1];
        if (!push_unclaimed(rep_r, r2_idx) || rep_r->op != GGML_OP_REPEAT || rep_r->ne[0] != 5 ||
            use_count(rep_r) != 1) {
            return false;
        }
        if (!push_unclaimed(c_left, xpl_idx) || c_left->op != GGML_OP_CONCAT ||
            op_param_i32(c_left, 0) != 0) {
            return false;
        }
        const ggml_tensor* rep_l = c_left->src[0];
        const ggml_tensor* x_in = c_left->src[1];
        if (!x_in || x_in->ne[0] != L_orig || x_in->ne[1] != C || x_in->ne[2] != 1 || x_in->ne[3] != 1 ||
            !ggml_is_contiguous(x_in)) {
            return false;
        }
        if (!push_unclaimed(rep_l, r1_idx) || rep_l->op != GGML_OP_REPEAT || rep_l->ne[0] != 5 ||
            use_count(rep_l) != 1) {
            return false;
        }
        // Claim internal VIEW/CONT slices feeding rep_l & rep_r
        auto claim_slice_chain = [&](const ggml_tensor* rep_src, const ggml_tensor* expected_base,
                                     size_t expected_off_elems) -> bool {
            const ggml_tensor* cur = rep_src;
            int idx = -1;
            if (is_unclaimed_node(cur, idx) && cur->op == GGML_OP_CONT && use_count(cur) == 1 && cur->src[0]) {
                act_owned.push_back(idx);
                cur = cur->src[0];
            }
            if (cur == expected_base && expected_base->ne[0] == 1) return true;
            if (!is_unclaimed_node(cur, idx) || cur->op != GGML_OP_VIEW || cur->src[0] != expected_base ||
                cur->ne[0] != 1 || use_count(cur) != 1) {
                return false;
            }
            size_t offb = 0;
            std::memcpy(&offb, cur->op_params, sizeof(offb));
            if (offb != expected_off_elems * sizeof(float)) return false;
            act_owned.push_back(idx);
            return true;
        };
        if (!claim_slice_chain(rep_l->src[0], x_in, 0u)) return false;
        if (!claim_slice_chain(rep_r->src[0], c_left, static_cast<size_t>(L_orig + 5 - 1))) return false;

        // --- Downward trace from snake_out: replicate_pad_1d(5, 6) -> depthwise_conv1d(down_filter[12], s=2, p=0) ---
        // snake_out has 2 consumers: slice(0..1) -> rep_l_dn AND c_l_dn = CONCAT(rep_l_dn, snake_out)
        auto cit_so = consumers.find(snake_out);
        if (cit_so == consumers.end()) return false;
        const ggml_tensor* c_l_dn = nullptr;
        int c_l_dn_idx = -1;
        for (int cj : cit_so->second) {
            if (cj <= add_idx || claimed[static_cast<size_t>(cj)]) continue;
            const ggml_tensor* cn = ggml_graph_node(cgraph, cj);
            if (cn->op == GGML_OP_CONCAT && op_param_i32(cn, 0) == 0 && cn->src[1] == snake_out &&
                cn->src[0] && cn->src[0]->op == GGML_OP_REPEAT && cn->src[0]->ne[0] == 5) {
                c_l_dn = cn;
                c_l_dn_idx = cj;
                break;
            }
        }
        if (!c_l_dn) return false;
        act_owned.push_back(c_l_dn_idx);
        int rl_dn_idx = -1;
        if (!push_unclaimed(c_l_dn->src[0], rl_dn_idx) || use_count(c_l_dn->src[0]) != 1) return false;
        if (!claim_slice_chain(c_l_dn->src[0]->src[0], snake_out, 0u)) return false;

        // c_l_dn -> c_r_dn = CONCAT(c_l_dn, rep_r_dn[6])
        auto cit_cl = consumers.find(c_l_dn);
        if (cit_cl == consumers.end()) return false;
        const ggml_tensor* c_r_dn = nullptr;
        int c_r_dn_idx = -1;
        for (int cj : cit_cl->second) {
            if (cj <= c_l_dn_idx || claimed[static_cast<size_t>(cj)]) continue;
            const ggml_tensor* cn = ggml_graph_node(cgraph, cj);
            if (cn->op == GGML_OP_CONCAT && op_param_i32(cn, 0) == 0 && cn->src[0] == c_l_dn &&
                cn->src[1] && cn->src[1]->op == GGML_OP_REPEAT && cn->src[1]->ne[0] == 6) {
                c_r_dn = cn;
                c_r_dn_idx = cj;
                break;
            }
        }
        if (!c_r_dn) return false;
        act_owned.push_back(c_r_dn_idx);
        int rr_dn_idx = -1;
        if (!push_unclaimed(c_r_dn->src[1], rr_dn_idx) || use_count(c_r_dn->src[1]) != 1) return false;
        if (!claim_slice_chain(c_r_dn->src[1]->src[0], c_l_dn, static_cast<size_t>(L_mid + 5 - 1))) return false;

        // depthwise_conv1d: RESHAPE(c_r_dn) -> IM2COL(tiled_f, new_b, s=2, p=0, d=1, is_2d=0) -> MUL_MAT -> RESHAPE -> [RESHAPE]
        const int drb_idx = find_single_consumer(c_r_dn, c_r_dn_idx);
        if (drb_idx < 0) return false;
        const ggml_tensor* d_rb = ggml_graph_node(cgraph, drb_idx);
        if (d_rb->op != GGML_OP_RESHAPE) return false;
        act_owned.push_back(drb_idx);

        const int dim_idx = find_single_consumer(d_rb, drb_idx);
        if (dim_idx < 0) return false;
        const ggml_tensor* d_im = ggml_graph_node(cgraph, dim_idx);
        if (d_im->op != GGML_OP_IM2COL || d_im->src[1] != d_rb || !d_im->src[0] ||
            op_param_i32(d_im, 0) != 2 || op_param_i32(d_im, 2) != 0 ||
            op_param_i32(d_im, 4) != 1 || op_param_i32(d_im, 6) != 0) {
            return false;
        }
        act_owned.push_back(dim_idx);

        const ggml_tensor* tiled_f = d_im->src[0];
        if (tiled_f->ne[0] != 12 || tiled_f->ne[1] != 1 || tiled_f->ne[2] != C) return false;
        const ggml_tensor* down_filter = nullptr;
        {
            const ggml_tensor* p = tiled_f;
            int pidx = -1;
            if (is_unclaimed_node(p, pidx) && p->op == GGML_OP_REPEAT && p->src[0]) {
                act_owned.push_back(pidx);
                p = p->src[0];
            } else {
                return false;
            }
            if (is_unclaimed_node(p, pidx) && p->op == GGML_OP_RESHAPE && use_count(p) == 1 && p->src[0]) {
                act_owned.push_back(pidx);
                p = p->src[0];
            }
            if (!is_static_w(p) || p->ne[0] != 12 || ggml_nelements(p) != 12) return false;
            down_filter = p;
        }

        const int dmm_idx = find_single_consumer(d_im, dim_idx);
        if (dmm_idx < 0) return false;
        const ggml_tensor* d_mm = ggml_graph_node(cgraph, dmm_idx);
        if (d_mm->op != GGML_OP_MUL_MAT || d_mm->src[0] != d_im || d_mm->src[1] != tiled_f) return false;
        act_owned.push_back(dmm_idx);

        const int dr3_idx = find_single_consumer(d_mm, dmm_idx);
        if (dr3_idx < 0) return false;
        const ggml_tensor* d_cur = ggml_graph_node(cgraph, dr3_idx);
        int d_cur_idx = dr3_idx;
        if (d_cur->op != GGML_OP_RESHAPE) return false;
        act_owned.push_back(dr3_idx);

        const int dr4_idx = find_single_consumer(d_cur, d_cur_idx);
        if (dr4_idx >= 0) {
            const ggml_tensor* d_r4 = ggml_graph_node(cgraph, dr4_idx);
            if (d_r4->op == GGML_OP_RESHAPE && d_r4->ne[0] == L_orig && d_r4->ne[1] == C &&
                d_r4->ne[2] == 1 && d_r4->ne[3] == 1) {
                act_owned.push_back(dr4_idx);
                d_cur = d_r4;
            }
        }
        if (d_cur->ne[0] != L_orig || d_cur->ne[1] != C) return false;

        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::Activation1D;
        seg.input = x_in;
        seg.output = d_cur;
        seg.snake_alpha = alpha_leaf;
        seg.snake_beta = beta_leaf;
        seg.snake_exp_params = true;
        seg.snake_eps = eps_val;
        seg.act1d_up_filter = up_filter;
        seg.act1d_down_filter = down_filter;
        claim(seg, act_owned);
        return true;
    };

    // 2b. BigVGAN Activation1D using CONV_2D_DW(K=12) + pre-inverted SnakeBeta1D
    auto try_match_bigvgan_activation_1d = [&]() -> bool {
        if (!inv_beta_mul || exp_params || (L_mid % 2) != 0 || L_mid < 2) return false;
        const int64_t L_orig = L_mid / 2;
        if (use_count(x_mid) != 2) return false;

        std::vector<int> act_owned = snake_owned;
        auto push_unclaimed = [&](const ggml_tensor* t, int& out_idx) -> bool {
            if (!is_unclaimed_node(t, out_idx)) return false;
            act_owned.push_back(out_idx);
            return true;
        };
        auto skip_opt_cont = [&](const ggml_tensor* t) -> const ggml_tensor* {
            int cidx = -1;
            if (is_unclaimed_node(t, cidx) && t->op == GGML_OP_CONT && use_count(t) == 1 && t->src[0]) {
                act_owned.push_back(cidx);
                return t->src[0];
            }
            return t;
        };
        auto check_dw_filter = [&](const ggml_tensor* f, const ggml_tensor*& out_leaf) -> bool {
            if (!f) return false;
            const ggml_tensor* p = f;
            int pidx = -1;
            if (is_unclaimed_node(p, pidx) && p->op == GGML_OP_RESHAPE && use_count(p) == 1 && p->src[0]) {
                act_owned.push_back(pidx);
                p = p->src[0];
            }
            if (!is_static_w(p) || p->type != GGML_TYPE_F32 ||
                f->ne[0] != 12 || f->ne[1] != 1 || f->ne[2] != 1 || f->ne[3] != C) {
                return false;
            }
            out_leaf = p;
            return true;
        };

        // Upward from x_mid: slice_frames(15, 2*L) <- scale(2.0) <- reshape_2d <- [cont] <- conv_2d_dw(up_filter, in4, 1,1,11,0,1,1)
        int xm_v_idx = -1;
        const ggml_tensor* xm_v = skip_opt_cont(x_mid);
        if (!push_unclaimed(xm_v, xm_v_idx) || xm_v->op != GGML_OP_VIEW || !xm_v->src[0]) return false;
        size_t sl_off = 0;
        std::memcpy(&sl_off, xm_v->op_params, sizeof(sl_off));
        if (sl_off != 15u * sizeof(float)) return false;

        int upsc_idx = -1, upr2_idx = -1, updw_idx = -1, upin4_idx = -1, upsl_idx = -1, upil_idx = -1;
        int upcat_idx = -1, upz_idx = -1, upx3_idx = -1;
        const ggml_tensor* up_sc = xm_v->src[0];
        if (!push_unclaimed(up_sc, upsc_idx) || up_sc->op != GGML_OP_SCALE || !up_sc->src[0] ||
            use_count(up_sc) != 1 || std::fabs(op_param_f32(up_sc, 0) - 2.0f) > 1e-4f ||
            up_sc->ne[0] != L_mid + 30 || up_sc->ne[1] != C) {
            return false;
        }
        const ggml_tensor* up_r2 = up_sc->src[0];
        if (!push_unclaimed(up_r2, upr2_idx) || up_r2->op != GGML_OP_RESHAPE ||
            use_count(up_r2) != 1 || !up_r2->src[0]) {
            return false;
        }
        const ggml_tensor* up_dw = skip_opt_cont(up_r2->src[0]);
        if (!push_unclaimed(up_dw, updw_idx) || up_dw->op != GGML_OP_CONV_2D_DW ||
            use_count(up_dw) != 1 || !up_dw->src[0] || !up_dw->src[1]) {
            return false;
        }
        if (op_param_i32(up_dw, 0) != 1 || op_param_i32(up_dw, 1) != 1 ||
            op_param_i32(up_dw, 2) != 11 || op_param_i32(up_dw, 3) != 0 ||
            op_param_i32(up_dw, 4) != 1 || op_param_i32(up_dw, 5) != 1) {
            return false;
        }
        const ggml_tensor* up_filter = nullptr;
        if (!check_dw_filter(up_dw->src[0], up_filter)) return false;

        const ggml_tensor* up_in4 = up_dw->src[1];
        if (!push_unclaimed(up_in4, upin4_idx) || up_in4->op != GGML_OP_RESHAPE ||
            use_count(up_in4) != 1 || !up_in4->src[0]) {
            return false;
        }
        const ggml_tensor* up_sl = skip_opt_cont(up_in4->src[0]);
        if (!push_unclaimed(up_sl, upsl_idx) || up_sl->op != GGML_OP_VIEW ||
            use_count(up_sl) != 1 || !up_sl->src[0] || up_sl->ne[0] != 2 * (L_orig + 10) - 1) {
            return false;
        }
        size_t sl0_off = 0;
        std::memcpy(&sl0_off, up_sl->op_params, sizeof(sl0_off));
        if (sl0_off != 0u) return false;

        const ggml_tensor* up_il = up_sl->src[0];
        if (!push_unclaimed(up_il, upil_idx) || up_il->op != GGML_OP_RESHAPE ||
            use_count(up_il) != 1 || !up_il->src[0] || up_il->ne[0] != 2 * (L_orig + 10)) {
            return false;
        }
        const ggml_tensor* up_cat = up_il->src[0];
        if (!push_unclaimed(up_cat, upcat_idx) || up_cat->op != GGML_OP_CONCAT ||
            op_param_i32(up_cat, 0) != 0 || use_count(up_cat) != 1 ||
            !up_cat->src[0] || !up_cat->src[1]) {
            return false;
        }
        const ggml_tensor* up_x3 = up_cat->src[0];
        const ggml_tensor* up_z = up_cat->src[1];
        if (!push_unclaimed(up_z, upz_idx) || up_z->op != GGML_OP_SCALE || up_z->src[0] != up_x3 ||
            op_param_f32(up_z, 0) != 0.0f || use_count(up_z) != 1) {
            return false;
        }
        if (!push_unclaimed(up_x3, upx3_idx) || up_x3->op != GGML_OP_RESHAPE ||
            use_count(up_x3) != 2 || !up_x3->src[0] ||
            up_x3->ne[0] != 1 || up_x3->ne[1] != L_orig + 10 || up_x3->ne[2] != C) {
            return false;
        }
        const ggml_tensor* up_pad = skip_opt_cont(up_x3->src[0]);

        // Unwind replicate_pad(x_in, 5, 5): CONCAT(CONCAT(REPEAT(VIEW(x,0,1),5), x), REPEAT(VIEW(x,L-1,1),5))
        int up_pr_idx = -1, up_pl_idx = -1, rl_idx = -1, rr_idx = -1;
        if (!push_unclaimed(up_pad, up_pr_idx) || up_pad->op != GGML_OP_CONCAT ||
            op_param_i32(up_pad, 0) != 0 || use_count(up_pad) != 1 ||
            !up_pad->src[0] || !up_pad->src[1]) {
            return false;
        }
        const ggml_tensor* c_left = up_pad->src[0];
        const ggml_tensor* rep_r = up_pad->src[1];
        if (!push_unclaimed(c_left, up_pl_idx) || c_left->op != GGML_OP_CONCAT ||
            op_param_i32(c_left, 0) != 0 || use_count(c_left) != 1 ||
            !c_left->src[0] || !c_left->src[1]) {
            return false;
        }
        const ggml_tensor* rep_l = c_left->src[0];
        const ggml_tensor* x_in = c_left->src[1];
        if (!x_in || x_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(x_in) ||
            x_in->ne[0] != L_orig || x_in->ne[1] != C || x_in->ne[2] != 1 || x_in->ne[3] != 1) {
            return false;
        }
        if (!push_unclaimed(rep_l, rl_idx) || rep_l->op != GGML_OP_REPEAT || rep_l->ne[0] != 5 ||
            use_count(rep_l) != 1 || !rep_l->src[0]) {
            return false;
        }
        if (!push_unclaimed(rep_r, rr_idx) || rep_r->op != GGML_OP_REPEAT || rep_r->ne[0] != 5 ||
            use_count(rep_r) != 1 || !rep_r->src[0]) {
            return false;
        }
        auto claim_slice1 = [&](const ggml_tensor* v, const ggml_tensor* exp_base, size_t exp_off) -> bool {
            int idx = -1;
            if (!is_unclaimed_node(v, idx) || v->op != GGML_OP_VIEW || v->src[0] != exp_base ||
                v->ne[0] != 1 || use_count(v) != 1) {
                return false;
            }
            size_t offb = 0;
            std::memcpy(&offb, v->op_params, sizeof(offb));
            if (offb != exp_off * sizeof(float)) return false;
            act_owned.push_back(idx);
            return true;
        };
        if (!claim_slice1(rep_l->src[0], x_in, 0u)) return false;
        if (!claim_slice1(rep_r->src[0], x_in, static_cast<size_t>(L_orig - 1))) return false;

        // Downward from snake_out: replicate_pad(snake_out, 5, 6) -> [cont] -> reshape_4d -> conv_2d_dw(down_filter, s=2, p=0) -> [cont] -> reshape_2d
        auto cit_so = consumers.find(snake_out);
        if (cit_so == consumers.end()) return false;
        const ggml_tensor* c_l_dn = nullptr;
        int c_l_dn_idx = -1;
        for (int cj : cit_so->second) {
            if (cj <= add_idx || claimed[static_cast<size_t>(cj)]) continue;
            const ggml_tensor* cn = ggml_graph_node(cgraph, cj);
            if (cn->op == GGML_OP_CONCAT && op_param_i32(cn, 0) == 0 && cn->src[1] == snake_out &&
                cn->src[0] && cn->src[0]->op == GGML_OP_REPEAT && cn->src[0]->ne[0] == 5) {
                c_l_dn = cn;
                c_l_dn_idx = cj;
                break;
            }
        }
        if (!c_l_dn) return false;
        act_owned.push_back(c_l_dn_idx);
        int rl_dn_idx = -1;
        if (!push_unclaimed(c_l_dn->src[0], rl_dn_idx) || use_count(c_l_dn->src[0]) != 1) return false;
        if (!claim_slice1(c_l_dn->src[0]->src[0], snake_out, 0u)) return false;

        const int c_r_dn_idx = find_single_consumer(c_l_dn, c_l_dn_idx);
        if (c_r_dn_idx < 0) return false;
        const ggml_tensor* c_r_dn = ggml_graph_node(cgraph, c_r_dn_idx);
        if (c_r_dn->op != GGML_OP_CONCAT || op_param_i32(c_r_dn, 0) != 0 ||
            c_r_dn->src[0] != c_l_dn || !c_r_dn->src[1] ||
            c_r_dn->src[1]->op != GGML_OP_REPEAT || c_r_dn->src[1]->ne[0] != 6) {
            return false;
        }
        act_owned.push_back(c_r_dn_idx);
        int rr_dn_idx = -1;
        if (!push_unclaimed(c_r_dn->src[1], rr_dn_idx) || use_count(c_r_dn->src[1]) != 1) return false;
        if (!claim_slice1(c_r_dn->src[1]->src[0], snake_out, static_cast<size_t>(L_mid - 1))) return false;

        const ggml_tensor* d_cur = c_r_dn;
        int d_cur_idx = c_r_dn_idx;
        int next_idx = find_single_consumer(d_cur, d_cur_idx);
        if (next_idx < 0) return false;
        const ggml_tensor* next_n = ggml_graph_node(cgraph, next_idx);
        if (next_n->op == GGML_OP_CONT) {
            act_owned.push_back(next_idx);
            d_cur = next_n;
            d_cur_idx = next_idx;
            next_idx = find_single_consumer(d_cur, d_cur_idx);
            if (next_idx < 0) return false;
            next_n = ggml_graph_node(cgraph, next_idx);
        }
        if (next_n->op != GGML_OP_RESHAPE || next_n->ne[0] != L_mid + 11 ||
            next_n->ne[1] != 1 || next_n->ne[2] != C || next_n->ne[3] != 1) {
            return false;
        }
        act_owned.push_back(next_idx);
        d_cur = next_n;
        d_cur_idx = next_idx;

        const int d_dw_idx = find_single_consumer(d_cur, d_cur_idx);
        if (d_dw_idx < 0) return false;
        const ggml_tensor* d_dw = ggml_graph_node(cgraph, d_dw_idx);
        if (d_dw->op != GGML_OP_CONV_2D_DW || d_dw->src[1] != d_cur || !d_dw->src[0] ||
            op_param_i32(d_dw, 0) != 2 || op_param_i32(d_dw, 1) != 1 ||
            op_param_i32(d_dw, 2) != 0 || op_param_i32(d_dw, 3) != 0 ||
            op_param_i32(d_dw, 4) != 1 || op_param_i32(d_dw, 5) != 1) {
            return false;
        }
        const ggml_tensor* down_filter = nullptr;
        if (!check_dw_filter(d_dw->src[0], down_filter)) return false;
        act_owned.push_back(d_dw_idx);
        d_cur = d_dw;
        d_cur_idx = d_dw_idx;

        next_idx = find_single_consumer(d_cur, d_cur_idx);
        if (next_idx < 0) return false;
        next_n = ggml_graph_node(cgraph, next_idx);
        if (next_n->op == GGML_OP_CONT) {
            act_owned.push_back(next_idx);
            d_cur = next_n;
            d_cur_idx = next_idx;
            next_idx = find_single_consumer(d_cur, d_cur_idx);
            if (next_idx < 0) return false;
            next_n = ggml_graph_node(cgraph, next_idx);
        }
        if (next_n->op != GGML_OP_RESHAPE || next_n->ne[0] != L_orig || next_n->ne[1] != C ||
            next_n->ne[2] != 1 || next_n->ne[3] != 1) {
            return false;
        }
        act_owned.push_back(next_idx);
        d_cur = next_n;

        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::Activation1D;
        seg.input = x_in;
        seg.output = d_cur;
        seg.snake_alpha = alpha_leaf;
        seg.snake_beta = beta_leaf;
        seg.snake_exp_params = false;
        seg.snake_inv_beta = true;
        seg.snake_eps = eps_val;
        seg.act1d_up_filter = up_filter;
        seg.act1d_down_filter = down_filter;
        seg.act1d_up_filter_reversed = true;
        claim(seg, act_owned);
        return true;
    };

    if (sin_n->ne[2] == 1 && (try_match_activation_1d() || try_match_bigvgan_activation_1d())) return;

    // Fallback: standalone Snake1D / SnakeBeta1D on NPU (supports contiguous & 4D strided views)
    SdGraphSegment::Strided4dViewSpec snake_s4;
    const ggml_tensor* snake_in = x_mid;
    if (!ggml_is_contiguous(snake_in)) {
        if (!try_parse_4d_strided_view(snake_in, snake_s4)) return;
        snake_in = snake_s4.base;
    }
    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::Snake1D;
    seg.input = snake_in;
    seg.output = snake_out;
    seg.copy_src_4d = snake_s4;
    seg.snake_alpha = alpha_leaf;
    seg.snake_beta = beta_leaf;
    seg.snake_exp_params = exp_params;
    seg.snake_inv_beta = inv_beta_mul;
    seg.snake_eps = eps_val;
    claim(seg, snake_owned);
}

void SegmentPlanner::match_conv(int i, const ggml_tensor* n) {
    if (!n->src[0] || !n->src[1] || n->src[1]->type != GGML_TYPE_F32) return;
    const ggml_tensor* w = n->src[0];
    const ggml_tensor* x = n->src[1];
    const ggml_tensor* cur = n;
    int cur_idx = i;
    std::vector<int> owned{i};
    const bool is_im2col = (n->op == GGML_OP_IM2COL)
#ifdef CV84X6_GGML_HAS_AUDIO_EXT_OPS
                           || (n->op == GGML_OP_IM2COL_FAST_1D)
#endif
        ;
    if (is_im2col) {
        if (op_param_i32(n, 6) == 0) {
            // 1D convolution expansion: IM2COL(1D) -> RESHAPE_2D -> MUL_MAT(im2col_2d, w_2d)
            // -> RESHAPE_3D(OL, N, OC) -> PERMUTE(0, 2, 1, 3) -> CONT [+ ADD(bias)] [+ CLAMP]
            if (w->ne[1] != x->ne[1] || w->ne[3] != 1 || x->ne[2] < 1) return;
            const uint32_t K = static_cast<uint32_t>(w->ne[0]);
            const uint32_t IC = static_cast<uint32_t>(w->ne[1]);
            const uint32_t OC = static_cast<uint32_t>(w->ne[2]);
            const uint32_t OL = static_cast<uint32_t>(n->ne[1]);
            const uint32_t N = static_cast<uint32_t>(n->ne[2]);
            if (K == 0 || IC == 0 || OC == 0 || OL == 0 || N == 0) return;
            if (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F32) return;
            const ggml_tensor* w_root = peel_reshape_view(w);
            const ggml_tensor* w_storage_root = w_root ? root_view_tensor(w_root) : nullptr;
            const bool is_static_w = (w_root && w_root->op == GGML_OP_NONE &&
                                      w_storage_root && is_static_weight_buf(w_storage_root->buffer) &&
                                      ggml_is_contiguous(w));
            const int r_i2c_idx = find_single_consumer(n, i);
            if (r_i2c_idx < 0) return;
            // Pure-topological helper: peel a single-use zero-constant tensor chain
            // (e.g. REPEAT(SCALE(CONT(VIEW(x, 0, 1)), 0.0f), [pad, C, N])) used for 1D zero-padding.
            auto try_peel_zero_chain = [&](const ggml_tensor* z, std::vector<int>& z_owned) -> bool {
                std::vector<int> local;
                const ggml_tensor* cur_z = z;
                for (int d = 0; d < 4 && cur_z; ++d) {
                    int zi = -1;
                    if (!is_unclaimed_node(cur_z, zi) || use_count(cur_z) != 1) return false;
                    if (cur_z->op == GGML_OP_REPEAT || cur_z->op == GGML_OP_CONT || cur_z->op == GGML_OP_RESHAPE) {
                        local.push_back(zi);
                        cur_z = cur_z->src[0];
                        continue;
                    }
                    if (cur_z->op == GGML_OP_SCALE && cur_z->src[0] &&
                        op_param_f32(cur_z, 0) == 0.0f && op_param_f32(cur_z, 1) == 0.0f) {
                        local.push_back(zi);
                        const ggml_tensor* s_in = cur_z->src[0];
                        // Collect dead single-use CONT/VIEW/RESHAPE feeding SCALE(0.0) so they never hit CPU fallback
                        for (int k = 0; k < 3 && s_in; ++k) {
                            int si = -1;
                            if (is_unclaimed_node(s_in, si) && use_count(s_in) == 1 &&
                                (s_in->op == GGML_OP_CONT || s_in->op == GGML_OP_VIEW || s_in->op == GGML_OP_RESHAPE)) {
                                local.push_back(si);
                                s_in = s_in->src[0];
                            } else {
                                break;
                            }
                        }
                        z_owned.insert(z_owned.end(), local.begin(), local.end());
                        return true;
                    }
                    return false;
                }
                return false;
            };
            auto peel_zero_pad_concats = [&](const ggml_tensor*& px, uint32_t& pl, uint32_t& pr,
                                             bool& has_asym, std::vector<int>& dst_owned,
                                             SdGraphSegment::Strided4dViewSpec& out_s4) {
                // Optional single-use CONT around pad_time output
                int c0_idx = -1;
                const ggml_tensor* cand = px;
                std::vector<int> pre_owned;
                if (is_unclaimed_node(cand, c0_idx) && cand->op == GGML_OP_CONT &&
                    use_count(cand) == 1 && cand->src[0] && cand->src[0]->op == GGML_OP_CONCAT) {
                    pre_owned.push_back(c0_idx);
                    cand = cand->src[0];
                }
                bool peeled_any = false;
                for (int step = 0; step < 2; ++step) {
                    int cat_idx = -1;
                    if (!is_unclaimed_node(cand, cat_idx) || cand->op != GGML_OP_CONCAT ||
                        use_count(cand) != 1 || op_param_i32(cand, 0) != 0 ||
                        !cand->src[0] || !cand->src[1] ||
                        cand->src[0]->type != GGML_TYPE_F32 || cand->src[1]->type != GGML_TYPE_F32) {
                        break;
                    }
                    std::vector<int> z_owned;
                    if (try_peel_zero_chain(cand->src[0], z_owned)) {
                        pl += static_cast<uint32_t>(cand->src[0]->ne[0]);
                        has_asym = true;
                        pre_owned.push_back(cat_idx);
                        pre_owned.insert(pre_owned.end(), z_owned.begin(), z_owned.end());
                        cand = cand->src[1];
                        peeled_any = true;
                        continue;
                    }
                    z_owned.clear();
                    if (try_peel_zero_chain(cand->src[1], z_owned)) {
                        pr += static_cast<uint32_t>(cand->src[1]->ne[0]);
                        has_asym = true;
                        pre_owned.push_back(cat_idx);
                        pre_owned.insert(pre_owned.end(), z_owned.begin(), z_owned.end());
                        cand = cand->src[0];
                        peeled_any = true;
                        continue;
                    }
                    break;
                }
                if (peeled_any) {
                    if (ggml_is_contiguous(cand)) {
                        dst_owned.insert(dst_owned.end(), pre_owned.begin(), pre_owned.end());
                        px = cand;
                    } else {
                        SdGraphSegment::Strided4dViewSpec s4;
                        if (try_parse_4d_strided_view(cand, s4) && s4.ne[3] == 1u) {
                            dst_owned.insert(dst_owned.end(), pre_owned.begin(), pre_owned.end());
                            px = s4.base;
                            out_s4 = s4;
                        }
                    }
                } else {
                    // Even without zero-pad CONCAT, peel single-use CONT(strided 3D VIEW) into AudioConv1D
                    int ci = -1;
                    if (is_unclaimed_node(px, ci) && px->op == GGML_OP_CONT && use_count(px) == 1 &&
                        px->src[0] && px->src[0]->type == GGML_TYPE_F32 && !ggml_is_contiguous(px->src[0])) {
                        SdGraphSegment::Strided4dViewSpec s4;
                        if (try_parse_4d_strided_view(px->src[0], s4) && s4.ne[3] == 1u) {
                            dst_owned.push_back(ci);
                            px = s4.base;
                            out_s4 = s4;
                        }
                    }
                }
            };
            // Expanded broadcast-dot 1D conv form:
            //   IM2COL(w, x) -> REPEAT_4D([K*IC, OL, OC, 1]) -> MUL(expanded, RESHAPE_4D(w, K*IC, 1, OC, 1))
            //   -> SUM_ROWS([1, OL, OC, 1]) -> RESHAPE_3D([OL, OC, 1]) [+ ADD(bias)]
            if (is_static_w && N == 1u && ggml_is_contiguous(x) &&
                ggml_graph_node(cgraph, r_i2c_idx)->op == GGML_OP_REPEAT) {
                const ggml_tensor* rep = ggml_graph_node(cgraph, r_i2c_idx);
                if (rep->ne[0] == static_cast<int64_t>(K * IC) && rep->ne[1] == static_cast<int64_t>(OL) &&
                    rep->ne[2] == static_cast<int64_t>(OC) && rep->ne[3] == 1) {
                    const int mul_idx = find_single_consumer(rep, r_i2c_idx);
                    const ggml_tensor* mul_n = (mul_idx >= 0) ? ggml_graph_node(cgraph, mul_idx) : nullptr;
                    if (mul_n && mul_n->op == GGML_OP_MUL && (mul_n->src[0] == rep || mul_n->src[1] == rep)) {
                        const ggml_tensor* w4 = (mul_n->src[0] == rep) ? mul_n->src[1] : mul_n->src[0];
                        if (w4 && peel_reshape_view(w4) == w_root && same_tensor_slice(w4, w) &&
                            w4->ne[0] == static_cast<int64_t>(K * IC) && w4->ne[1] == 1 &&
                            w4->ne[2] == static_cast<int64_t>(OC) && w4->ne[3] == 1) {
                            const int sr_idx = find_single_consumer(mul_n, mul_idx);
                            const ggml_tensor* sr_n = (sr_idx >= 0) ? ggml_graph_node(cgraph, sr_idx) : nullptr;
                            if (sr_n && sr_n->op == GGML_OP_SUM_ROWS && sr_n->src[0] == mul_n) {
                                const int out_r_idx = find_single_consumer(sr_n, sr_idx);
                                const ggml_tensor* out_r = (out_r_idx >= 0) ? ggml_graph_node(cgraph, out_r_idx) : nullptr;
                                if (out_r && out_r->op == GGML_OP_RESHAPE && out_r->src[0] == sr_n &&
                                    out_r->ne[0] == static_cast<int64_t>(OL) && out_r->ne[1] == static_cast<int64_t>(OC) &&
                                    out_r->ne[2] == 1 && out_r->ne[3] == 1) {
                                    std::vector<int> owned1d{i, r_i2c_idx, mul_idx, sr_idx, out_r_idx};
                                    int w4_idx = -1;
                                    if (is_unclaimed_node(w4, w4_idx) && uses[w4] == 1) owned1d.push_back(w4_idx);
                                    const ggml_tensor* c_cur = out_r;
                                    int c_cur_idx = out_r_idx;
                                    const ggml_tensor* c_bias = nullptr;
                                    const int badd_idx = find_single_consumer(c_cur, c_cur_idx);
                                    if (badd_idx >= 0) {
                                        const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
                                        if (badd->op == GGML_OP_ADD && (badd->src[0] == c_cur || badd->src[1] == c_cur)) {
                                            const ggml_tensor* bo = (badd->src[0] == c_cur) ? badd->src[1] : badd->src[0];
                                            if (bo && bo->type == GGML_TYPE_F32 && bo->ne[0] == 1 &&
                                                bo->ne[1] == static_cast<int64_t>(OC) && bo->ne[2] == 1 && bo->ne[3] == 1) {
                                                std::vector<int> b_owned;
                                                const ggml_tensor* b_logical = bo;
                                                for (int d = 0; d < 3 && b_logical; ++d) {
                                                    int pidx = -1;
                                                    if (b_logical->op == GGML_OP_CONT && b_logical->src[0] &&
                                                        ggml_is_contiguous(b_logical->src[0]) &&
                                                        b_logical->type == b_logical->src[0]->type &&
                                                        ggml_nelements(b_logical) == ggml_nelements(b_logical->src[0])) {
                                                        if (is_unclaimed_node(b_logical, pidx) && uses[b_logical] == 1) {
                                                            b_owned.push_back(pidx);
                                                        }
                                                        b_logical = b_logical->src[0];
                                                        continue;
                                                    }
                                                    const ggml_tensor* next = peel_identity_reshape(b_logical);
                                                    if (next != b_logical) {
                                                        const ggml_tensor* step = b_logical;
                                                        while (step && step != next) {
                                                            if (is_unclaimed_node(step, pidx) && uses[step] == 1 &&
                                                                step->op == GGML_OP_RESHAPE) {
                                                                b_owned.push_back(pidx);
                                                            }
                                                            step = step->src[0];
                                                        }
                                                        b_logical = next;
                                                        continue;
                                                    }
                                                    break;
                                                }
                                                if (is_static_f32_param_view(b_logical, static_cast<int64_t>(OC))) {
                                                    c_bias = b_logical;
                                                    owned1d.insert(owned1d.end(), b_owned.begin(), b_owned.end());
                                                    owned1d.push_back(badd_idx);
                                                    c_cur = badd;
                                                }
                                            }
                                        }
                                    }
                                    const ggml_tensor* f0_x = x;
                                    uint32_t f0_pl = static_cast<uint32_t>(std::max<int32_t>(0, op_param_i32(n, 2)));
                                    uint32_t f0_pr = f0_pl;
                                    bool f0_asym = false;
                                    SdGraphSegment::Strided4dViewSpec f0_s4;
                                    if (f0_pl == 0) {
                                        peel_zero_pad_concats(f0_x, f0_pl, f0_pr, f0_asym, owned1d, f0_s4);
                                    }
                                    SdGraphSegment seg;
                                    seg.kind = SdGraphSegment::Kind::AudioConv1D;
                                    seg.input = f0_x;
                                    seg.copy_src_4d = f0_s4;
                                    seg.output = c_cur;
                                    seg.weight = w;
                                    seg.bias = c_bias;
                                    seg.sw = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 0)));
                                    seg.pw = f0_pl;
                                    seg.conv1d_has_pad_right = f0_asym;
                                    seg.conv1d_pad_right = f0_pr;
                                    seg.dw = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 4)));
                                    claim(seg, owned1d);
                                    return;
                                }
                            }
                        }
                    }
                }
            }
            if (ggml_graph_node(cgraph, r_i2c_idx)->op != GGML_OP_RESHAPE) return;
            const ggml_tensor* r_i2c = ggml_graph_node(cgraph, r_i2c_idx);
            std::vector<int> pre_mm_owned{r_i2c_idx};
            int i2c_feed_idx = r_i2c_idx;
            const ggml_tensor* i2c_feed = r_i2c;
            {
                const int maybe_c = find_single_consumer(i2c_feed, i2c_feed_idx);
                if (maybe_c >= 0 && ggml_graph_node(cgraph, maybe_c)->op == GGML_OP_CONT) {
                    pre_mm_owned.push_back(maybe_c);
                    i2c_feed_idx = maybe_c;
                    i2c_feed = ggml_graph_node(cgraph, maybe_c);
                }
            }
            const int mm_idx = find_single_consumer(i2c_feed, i2c_feed_idx);
            if (mm_idx < 0) return;
            const ggml_tensor* mm = ggml_graph_node(cgraph, mm_idx);
            auto peel_rvc = [](const ggml_tensor* t) -> const ggml_tensor* {
                for (int d = 0; d < 4 && t; ++d) {
                    if ((t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_CONT) &&
                        t->src[0]) {
                        t = t->src[0];
                    } else {
                        break;
                    }
                }
                return t;
            };
            const bool mm_is_ncl = (mm->op == GGML_OP_MUL_MAT && mm->src[0] == i2c_feed && peel_rvc(mm->src[1]) == w_root);
            const bool mm_is_nlc = (mm->op == GGML_OP_MUL_MAT && mm->src[1] == i2c_feed && peel_rvc(mm->src[0]) == w_root);
            if (!mm_is_ncl && !mm_is_nlc) return;
            const int r3_idx = find_single_consumer(mm, mm_idx);
            if (r3_idx < 0 || ggml_graph_node(cgraph, r3_idx)->op != GGML_OP_RESHAPE) return;
            const ggml_tensor* r3 = ggml_graph_node(cgraph, r3_idx);
            std::vector<int> owned1d = pre_mm_owned;
            const ggml_tensor* c_cur = nullptr;
            int c_cur_idx = -1;
            bool matched_perm_cont = false;
            bool output_is_nlc = false;
            if (mm_is_nlc) {
                // Direct NLC form: MUL_MAT(w_2d, col_2d) -> RESHAPE_3D(OC, OL, N) [+ CONT]
                if (!is_static_w || r3->ne[0] != static_cast<int64_t>(OC) ||
                    r3->ne[1] != static_cast<int64_t>(OL) ||
                    r3->ne[2] != static_cast<int64_t>(N) || r3->ne[3] != 1) {
                    return;
                }
                owned1d.insert(owned1d.end(), {mm_idx, r3_idx});
                c_cur = r3;
                c_cur_idx = r3_idx;
                output_is_nlc = true;
                const int maybe_rc = find_single_consumer(c_cur, c_cur_idx);
                if (maybe_rc >= 0 && ggml_graph_node(cgraph, maybe_rc)->op == GGML_OP_CONT) {
                    owned1d.push_back(maybe_rc);
                    c_cur = ggml_graph_node(cgraph, maybe_rc);
                    c_cur_idx = maybe_rc;
                }
                // If immediately transposed back to NCL [OL, OC, N] (PERMUTE(1,0,2,3) [+ CONT]),
                // absorb it so AudioConv1D outputs NCL directly (zero extra transpose + enables NCL bias fusion!).
                const int maybe_perm = find_single_consumer(c_cur, c_cur_idx);
                if (maybe_perm >= 0) {
                    const ggml_tensor* perm = ggml_graph_node(cgraph, maybe_perm);
                    if (perm->op == GGML_OP_PERMUTE &&
                        op_param_i32(perm, 0) == 1 && op_param_i32(perm, 1) == 0 &&
                        op_param_i32(perm, 2) == 2 && op_param_i32(perm, 3) == 3 &&
                        perm->ne[0] == static_cast<int64_t>(OL) &&
                        perm->ne[1] == static_cast<int64_t>(OC) &&
                        perm->ne[2] == static_cast<int64_t>(N) && perm->ne[3] == 1) {
                        const int maybe_pc = find_single_consumer(perm, maybe_perm);
                        if (maybe_pc >= 0 && ggml_graph_node(cgraph, maybe_pc)->op == GGML_OP_CONT) {
                            owned1d.push_back(maybe_perm);
                            owned1d.push_back(maybe_pc);
                            c_cur = ggml_graph_node(cgraph, maybe_pc);
                            c_cur_idx = maybe_pc;
                            output_is_nlc = false;
                            matched_perm_cont = true;
                        } else if (ggml_is_contiguous(perm)) {
                            owned1d.push_back(maybe_perm);
                            c_cur = perm;
                            c_cur_idx = maybe_perm;
                            output_is_nlc = false;
                            matched_perm_cont = true;
                        }
                    }
                }
            } else {
                const int perm_idx = find_single_consumer(r3, r3_idx);
                if (perm_idx >= 0) {
                    const ggml_tensor* perm = ggml_graph_node(cgraph, perm_idx);
                    if (perm->op == GGML_OP_PERMUTE &&
                        op_param_i32(perm, 0) == 0 && op_param_i32(perm, 1) == 2 &&
                        op_param_i32(perm, 2) == 1 && op_param_i32(perm, 3) == 3) {
                        const int cont_idx = find_single_consumer(perm, perm_idx);
                        if (cont_idx >= 0 && ggml_graph_node(cgraph, cont_idx)->op == GGML_OP_CONT) {
                            owned1d.insert(owned1d.end(), {mm_idx, r3_idx, perm_idx, cont_idx});
                            c_cur = ggml_graph_node(cgraph, cont_idx);
                            c_cur_idx = cont_idx;
                            matched_perm_cont = true;
                        }
                    }
                }
                if (!matched_perm_cont) {
                    // Direct N==1 ggml_conv_1d form (no redundant PERMUTE -> CONT):
                    // RESHAPE_3D(mm, OL, OC, 1) [-> CONT] is already NCL [OL, OC, 1].
                    if (N != 1u || r3->ne[0] != static_cast<int64_t>(OL) ||
                        r3->ne[1] != static_cast<int64_t>(OC) || r3->ne[2] != 1 || r3->ne[3] != 1) {
                        return;
                    }
                    owned1d.insert(owned1d.end(), {mm_idx, r3_idx});
                    c_cur = r3;
                    c_cur_idx = r3_idx;
                    const int maybe_rc = find_single_consumer(c_cur, c_cur_idx);
                    if (maybe_rc >= 0 && ggml_graph_node(cgraph, maybe_rc)->op == GGML_OP_CONT) {
                        owned1d.push_back(maybe_rc);
                        c_cur = ggml_graph_node(cgraph, maybe_rc);
                        c_cur_idx = maybe_rc;
                    }
                }
            }
            const ggml_tensor* conv_x = x;
            uint32_t pad_l = static_cast<uint32_t>(std::max<int32_t>(0, op_param_i32(n, 2)));
            uint32_t pad_r = pad_l;
            bool has_asym_pad = false;
            bool input_is_nlc = false;
            SdGraphSegment::Strided4dViewSpec conv_s4;
            if (is_static_w && ggml_is_contiguous(conv_x)) {
                owned1d.push_back(i); // Claim IM2COL itself -> full 4-core NPU AudioConv1D!
                // Absorb single-use preceding 1D zero-PAD (e.g. causal left pad) when IM2COL pad==0.
                int pad_idx = -1;
                if (pad_l == 0 && is_unclaimed_node(conv_x, pad_idx) && conv_x->op == GGML_OP_PAD &&
                    use_count(conv_x) == 1 && conv_x->src[0] && conv_x->src[0]->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(conv_x->src[0])) {
                    const int32_t lp0 = op_param_i32(conv_x, 0);
                    const int32_t rp0 = op_param_i32(conv_x, 1);
                    const int32_t lp1 = op_param_i32(conv_x, 2);
                    const int32_t rp1 = op_param_i32(conv_x, 3);
                    const int32_t lp2 = op_param_i32(conv_x, 4);
                    const int32_t rp2 = op_param_i32(conv_x, 5);
                    const int32_t lp3 = op_param_i32(conv_x, 6);
                    const int32_t rp3 = op_param_i32(conv_x, 7);
                    const int32_t circular = op_param_i32(conv_x, 8);
                    if (circular == 0 && lp0 >= 0 && rp0 >= 0 &&
                        lp1 == 0 && rp1 == 0 && lp2 == 0 && rp2 == 0 && lp3 == 0 && rp3 == 0) {
                        pad_l = static_cast<uint32_t>(lp0);
                        pad_r = static_cast<uint32_t>(rp0);
                        has_asym_pad = true;
                        owned1d.push_back(pad_idx);
                        conv_x = conv_x->src[0];
                    }
                } else if (pad_l == 0) {
                    // Absorb single-use preceding zero-pad CONCAT(zeros, x, dim=0) / CONCAT(x, zeros, dim=0)
                    // and optional strided 3D VIEW input (time_suffix).
                    peel_zero_pad_concats(conv_x, pad_l, pad_r, has_asym_pad, owned1d, conv_s4);
                }
                // Absorb single-use NLC->NCL transpose CONT(PERMUTE(x_nlc, 1, 0, 2, 3)) feeding 1D conv
                int pc_idx = -1, pp_idx = -1;
                if (!conv_s4.valid && is_unclaimed_node(conv_x, pc_idx) && conv_x->op == GGML_OP_CONT &&
                    use_count(conv_x) == 1 && conv_x->src[0] &&
                    is_unclaimed_node(conv_x->src[0], pp_idx) && conv_x->src[0]->op == GGML_OP_PERMUTE &&
                    use_count(conv_x->src[0]) == 1 &&
                    op_param_i32(conv_x->src[0], 0) == 1 && op_param_i32(conv_x->src[0], 1) == 0 &&
                    op_param_i32(conv_x->src[0], 2) == 2 && op_param_i32(conv_x->src[0], 3) == 3 &&
                    conv_x->src[0]->src[0] && conv_x->src[0]->src[0]->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(conv_x->src[0]->src[0])) {
                    owned1d.push_back(pc_idx);
                    owned1d.push_back(pp_idx);
                    conv_x = conv_x->src[0]->src[0];
                    input_is_nlc = true;
                }
            } else {
                const uint32_t K_im = static_cast<uint32_t>(n->ne[0]);
                if (K_im < 16u || (K_im % 16u) != 0 || OC < 16u || (OC % 16u) != 0) return;
            }
            {
                const ggml_tensor* wp = mm_is_nlc ? mm->src[0] : mm->src[1];
                for (int d = 0; d < 3 && wp && wp != w_root; ++d) {
                    auto wit = idx_of.find(wp);
                    if (wit != idx_of.end() &&
                        (wp->op == GGML_OP_RESHAPE || wp->op == GGML_OP_CONT) &&
                        uses[wp] == 1 && !claimed[static_cast<size_t>(wit->second)]) {
                        owned1d.push_back(wit->second);
                        wp = wp->src[0];
                    } else {
                        break;
                    }
                }
            }
            if (w != w_root) {
                int wr_idx = -1;
                if (is_unclaimed_node(w, wr_idx) && w->op == GGML_OP_RESHAPE && uses[w] <= 2) {
                    // Only claim w reshape if all its uses are inside owned1d (im2col + mm)
                    bool all_owned = true;
                    if (auto cit_w = consumers.find(w); cit_w != consumers.end()) {
                        for (int cj : cit_w->second) {
                            if (std::find(owned1d.begin(), owned1d.end(), cj) == owned1d.end()) {
                                all_owned = false;
                                break;
                            }
                        }
                    }
                    if (all_owned) owned1d.push_back(wr_idx);
                }
            }
            // Optional single-consumer 2D reshape [OL, OC, 1] -> [OL, OC] before bias add (e.g. BigVGAN)
            if (!matched_perm_cont && !output_is_nlc) {
                const int r2_idx = find_single_consumer(c_cur, c_cur_idx);
                if (r2_idx >= 0) {
                    const ggml_tensor* r2 = ggml_graph_node(cgraph, r2_idx);
                    if (r2->op == GGML_OP_RESHAPE &&
                        r2->ne[0] == static_cast<int64_t>(OL) &&
                        r2->ne[1] == static_cast<int64_t>(OC) &&
                        r2->ne[2] == 1 && r2->ne[3] == 1) {
                        owned1d.push_back(r2_idx);
                        c_cur = r2;
                        c_cur_idx = r2_idx;
                    }
                }
            }
            const ggml_tensor* c_bias = nullptr;
            const int badd_idx = find_single_consumer(c_cur, c_cur_idx);
            if (badd_idx >= 0) {
                const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
                if (badd->op == GGML_OP_ADD && (badd->src[0] == c_cur || badd->src[1] == c_cur)) {
                    const ggml_tensor* b_other = (badd->src[0] == c_cur) ? badd->src[1] : badd->src[0];
                    const bool shape_ok = output_is_nlc
                                              ? (b_other && b_other->type == GGML_TYPE_F32 &&
                                                 b_other->ne[0] == static_cast<int64_t>(OC) &&
                                                 b_other->ne[1] == 1 && b_other->ne[2] == 1 && b_other->ne[3] == 1)
                                              : (b_other && b_other->type == GGML_TYPE_F32 &&
                                                 b_other->ne[1] == static_cast<int64_t>(OC) &&
                                                 b_other->ne[2] == 1 && b_other->ne[3] == 1);
                    if (shape_ok) {
                        std::vector<int> b_owned;
                        const ggml_tensor* bp = b_other;
                        if (!output_is_nlc && bp->op == GGML_OP_REPEAT && bp->src[0] && bp->ne[0] == c_cur->ne[0]) {
                            int ridx = -1;
                            if (is_unclaimed_node(bp, ridx) && uses[bp] == 1) b_owned.push_back(ridx);
                            bp = bp->src[0];
                        }
                        const bool pre_peel_ok = output_is_nlc
                                                     ? (bp && bp->ne[0] == static_cast<int64_t>(OC) &&
                                                        bp->ne[1] == 1 && bp->ne[2] == 1 && bp->ne[3] == 1)
                                                     : (bp && bp->ne[0] == 1 && bp->ne[1] == static_cast<int64_t>(OC) &&
                                                        bp->ne[2] == 1 && bp->ne[3] == 1);
                        if (pre_peel_ok) {
                            const ggml_tensor* b_logical = bp;
                            for (int d = 0; d < 3 && b_logical; ++d) {
                                int pidx = -1;
                                if (b_logical->op == GGML_OP_CONT && b_logical->src[0] &&
                                    ggml_is_contiguous(b_logical->src[0]) &&
                                    b_logical->type == b_logical->src[0]->type &&
                                    ggml_nelements(b_logical) == ggml_nelements(b_logical->src[0])) {
                                    if (is_unclaimed_node(b_logical, pidx) && uses[b_logical] == 1) {
                                        b_owned.push_back(pidx);
                                    }
                                    b_logical = b_logical->src[0];
                                    continue;
                                }
                                const ggml_tensor* next = peel_identity_reshape(b_logical);
                                if (next != b_logical) {
                                    const ggml_tensor* step = b_logical;
                                    while (step && step != next) {
                                        if (is_unclaimed_node(step, pidx) && uses[step] == 1 &&
                                            step->op == GGML_OP_RESHAPE) {
                                            b_owned.push_back(pidx);
                                        }
                                        step = step->src[0];
                                    }
                                    b_logical = next;
                                    continue;
                                }
                                break;
                            }
                            if (is_static_f32_param_view(b_logical, static_cast<int64_t>(OC))) {
                                c_bias = b_logical;
                                owned1d.insert(owned1d.end(), b_owned.begin(), b_owned.end());
                                owned1d.push_back(badd_idx);
                                c_cur = badd;
                                c_cur_idx = badd_idx;
                            }
                        }
                    }
                }
            }
            if (is_static_w && ggml_is_contiguous(conv_x)) {
                bool has_clamp = false;
                float cmin = -1.0f, cmax = 1.0f;
                const int cl_idx = find_single_consumer(c_cur, c_cur_idx);
                if (cl_idx >= 0) {
                    const ggml_tensor* cl = ggml_graph_node(cgraph, cl_idx);
                    if (cl->op == GGML_OP_CLAMP && cl->src[0] == c_cur && cl->type == GGML_TYPE_F32) {
                        has_clamp = true;
                        cmin = op_param_f32(cl, 0);
                        cmax = op_param_f32(cl, 1);
                        owned1d.push_back(cl_idx);
                        c_cur = cl;
                    }
                }
                SdGraphSegment seg;
                seg.kind = SdGraphSegment::Kind::AudioConv1D;
                seg.input = conv_x; // Raw NCL [L_in, IC, N, 1] or NLC [IC, L_in, N, 1] (or strided view base)
                seg.copy_src_4d = conv_s4;
                seg.output = c_cur;
                seg.weight = w;
                seg.bias = c_bias;
                seg.sw = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 0)));
                seg.pw = pad_l;
                seg.conv1d_has_pad_right = has_asym_pad;
                seg.conv1d_pad_right = pad_r;
                seg.conv1d_input_nlc = input_is_nlc;
                seg.conv1d_output_nlc = output_is_nlc;
                seg.dw = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 4)));
                seg.conv1d_clamp = has_clamp;
                seg.conv1d_clamp_min = cmin;
                seg.conv1d_clamp_max = cmax;
                claim(seg, owned1d);
            } else {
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
            }
            return;
        }
        const ggml_tensor* w_root = peel_reshape_view(w);
        if (w->ne[2] != x->ne[2] || x->ne[3] < 1) return;
        const int r_i2c_idx = find_single_consumer(n, i);
        if (r_i2c_idx < 0 || ggml_graph_node(cgraph, r_i2c_idx)->op != GGML_OP_RESHAPE) return;
        const ggml_tensor* r_i2c = ggml_graph_node(cgraph, r_i2c_idx);
        const int mm_idx = find_single_consumer(r_i2c, r_i2c_idx);
        if (mm_idx < 0) return;
        const ggml_tensor* mm = ggml_graph_node(cgraph, mm_idx);
        if (mm->op != GGML_OP_MUL_MAT) return;
        const bool standard_order = (mm->src[0] == r_i2c &&
                                     peel_reshape_view(mm->src[1]) == w_root &&
                                     same_tensor_slice(mm->src[1], w));
        const bool weight_first_q8 =
            (!standard_order && mm->src[1] == r_i2c && mm->src[0] &&
             mm->src[0]->type == GGML_TYPE_Q8_0 && mm->src[0]->ne[2] == 1 && mm->src[0]->ne[3] == 1 &&
             mm->src[0]->buffer && mm->src[0]->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
             mm->src[0]->ne[0] == w->ne[0] * w->ne[1] * w->ne[2]);
        if (!standard_order && !weight_first_q8) return;
        const int r4_idx = find_single_consumer(mm, mm_idx);
        if (r4_idx < 0 || ggml_graph_node(cgraph, r4_idx)->op != GGML_OP_RESHAPE) return;
        const int perm_idx = find_single_consumer(ggml_graph_node(cgraph, r4_idx), r4_idx);
        if (perm_idx < 0 || ggml_graph_node(cgraph, perm_idx)->op != GGML_OP_PERMUTE) return;
        const int cont_idx = find_single_consumer(ggml_graph_node(cgraph, perm_idx), perm_idx);
        if (cont_idx < 0 || ggml_graph_node(cgraph, cont_idx)->op != GGML_OP_CONT) return;
        if (weight_first_q8) {
            const ggml_tensor* perm = ggml_graph_node(cgraph, perm_idx);
            if (op_param_i32(perm, 0) != 2 || op_param_i32(perm, 1) != 0 ||
                op_param_i32(perm, 2) != 1 || op_param_i32(perm, 3) != 3) {
                return;
            }
            int stub_idx = -1;
            if (is_unclaimed_node(w, stub_idx) && w->op == GGML_OP_REPEAT && uses[w] == 1) {
                owned.push_back(stub_idx);
            }
        }
        owned.push_back(r_i2c_idx);
        if (standard_order) {
            auto wit = idx_of.find(mm->src[1]);
            if (wit != idx_of.end() && mm->src[1]->op == GGML_OP_RESHAPE &&
                uses[mm->src[1]] == 1 && !claimed[static_cast<size_t>(wit->second)]) {
                owned.push_back(wit->second);
            }
        }
        owned.push_back(mm_idx);
        owned.push_back(r4_idx);
        owned.push_back(perm_idx);
        owned.push_back(cont_idx);
        cur = ggml_graph_node(cgraph, cont_idx);
        cur_idx = cont_idx;
        if (weight_first_q8) {
            const uint32_t q_kw = static_cast<uint32_t>(w->ne[0]);
            const uint32_t q_kh = static_cast<uint32_t>(w->ne[1]);
            const uint32_t q_ic = static_cast<uint32_t>(w->ne[2]);
            const uint32_t q_oc = static_cast<uint32_t>(mm->src[0]->ne[1]);
            const uint32_t q_n = static_cast<uint32_t>(x->ne[3]);
            uint32_t pl = static_cast<uint32_t>(op_param_i32(n, 2));
            uint32_t pr = pl;
            uint32_t pt = static_cast<uint32_t>(op_param_i32(n, 3));
            uint32_t pb = pt;
            int pad_idx = -1;
            if (is_unclaimed_node(x, pad_idx) && x->op == GGML_OP_PAD && uses[x] == 1 &&
                x->src[0] && x->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(x->src[0]) &&
                op_param_i32(x, 8) == 0 &&
                op_param_i32(x, 4) == 0 && op_param_i32(x, 5) == 0 &&
                op_param_i32(x, 6) == 0 && op_param_i32(x, 7) == 0) {
                const int32_t lp0 = op_param_i32(x, 0), rp0 = op_param_i32(x, 1);
                const int32_t lp1 = op_param_i32(x, 2), rp1 = op_param_i32(x, 3);
                if (lp0 >= 0 && rp0 >= 0 && lp1 >= 0 && rp1 >= 0) {
                    owned.push_back(pad_idx);
                    pl += static_cast<uint32_t>(lp0);
                    pr += static_cast<uint32_t>(rp0);
                    pt += static_cast<uint32_t>(lp1);
                    pb += static_cast<uint32_t>(rp1);
                    x = x->src[0];
                }
            }
            const ggml_tensor* bias = nullptr;
            const int badd_idx = find_single_consumer(cur, cur_idx);
            if (badd_idx >= 0) {
                const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
                if (badd->op == GGML_OP_ADD && badd->src[0] == cur &&
                    is_1d_channel_broadcast(badd->src[1], static_cast<int64_t>(q_oc))) {
                    bias = peel_identity_reshape(badd->src[1]);
                    if (badd->src[1] != bias) {
                        auto bit = idx_of.find(badd->src[1]);
                        if (bit != idx_of.end() && badd->src[1]->op == GGML_OP_RESHAPE &&
                            uses[badd->src[1]] == 1 && !claimed[static_cast<size_t>(bit->second)]) {
                            owned.push_back(bit->second);
                        }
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
            seg.weight = mm->src[0];
            seg.bias = bias;
            seg.act = act;
            seg.sw = static_cast<uint32_t>(op_param_i32(n, 0));
            seg.sh = static_cast<uint32_t>(op_param_i32(n, 1));
            seg.pt = pt; seg.pb = pb; seg.pl = pl; seg.pr = pr;
            seg.pw = (pl == pr) ? pl : 0xFFFFu;
            seg.ph = (pt == pb) ? pt : 0xFFFFu;
            seg.conv_ic = q_ic;
            seg.conv_n = q_n;
            seg.lt_h = q_kh;
            seg.lt_w = q_kw;
            seg.lt_c = q_oc;
            seg.dw = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 4)));
            seg.dh = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 5)));
            claim(seg, owned);
            return;
        }
    }

    // Claim optional single-use RESHAPE wrapping a static conv weight (e.g. 5D T=1 -> 4D)
    {
        int wr_idx = -1;
        if (is_unclaimed_node(w, wr_idx) && w->op == GGML_OP_RESHAPE && uses[w] == 1 &&
            w->src[0] && ggml_is_contiguous(w->src[0]) && ggml_nelements(w) == ggml_nelements(w->src[0])) {
            owned.push_back(wr_idx);
        }
    }

    const uint32_t conv_ic = static_cast<uint32_t>(w->ne[2]);
    const uint32_t conv_n = static_cast<uint32_t>(x->ne[3]);

    // Absorb reciprocal anti-FP16-overflow SCALE(s) -> CONV_2D -> SCALE(1/s)
    {
        int pre_s_idx = -1;
        const int post_s_idx = find_single_consumer(cur, cur_idx);
        if (is_unclaimed_node(x, pre_s_idx) && x->op == GGML_OP_SCALE && x->src[0] &&
            x->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(x->src[0]) &&
            uses[x] == 1 && op_param_f32(x, 1) == 0.0f && post_s_idx >= 0) {
            const ggml_tensor* post_s = ggml_graph_node(cgraph, post_s_idx);
            if (post_s->op == GGML_OP_SCALE && post_s->src[0] == cur &&
                op_param_f32(post_s, 1) == 0.0f) {
                const float s_in = op_param_f32(x, 0);
                const float s_out = op_param_f32(post_s, 0);
                if (s_in > 0.0f && s_out > 0.0f && std::fabs(s_in * s_out - 1.0f) < 1e-4f) {
                    owned.push_back(pre_s_idx);
                    owned.push_back(post_s_idx);
                    x = x->src[0];
                    cur = post_s;
                    cur_idx = post_s_idx;
                }
            }
        }
    }

    uint32_t pl = static_cast<uint32_t>(op_param_i32(n, 2));
    uint32_t pr = pl;
    uint32_t pt = static_cast<uint32_t>(op_param_i32(n, 3));
    uint32_t pb = pt;

    // Absorb upstream spatial-only zero GGML_OP_PAD (optionally followed by a [W,H,1,C]->[W,H,C,1] RESHAPE)
    {
        const ggml_tensor* pad_cand = x;
        int rsh_in_idx = -1;
        if (conv_n == 1u && is_unclaimed_node(pad_cand, rsh_in_idx) &&
            pad_cand->op == GGML_OP_RESHAPE && uses[pad_cand] == 1 && pad_cand->src[0] &&
            pad_cand->src[0]->ne[0] == pad_cand->ne[0] && pad_cand->src[0]->ne[1] == pad_cand->ne[1] &&
            pad_cand->src[0]->ne[2] == 1 && pad_cand->src[0]->ne[3] == static_cast<int64_t>(conv_ic)) {
            pad_cand = pad_cand->src[0];
        } else {
            rsh_in_idx = -1;
        }
        int pad_idx = -1;
        if (is_unclaimed_node(pad_cand, pad_idx) && pad_cand->op == GGML_OP_PAD &&
            uses[pad_cand] == 1 && pad_cand->src[0] && pad_cand->src[0]->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(pad_cand->src[0]) && op_param_i32(pad_cand, 8) == 0) {
            const int32_t lp0 = op_param_i32(pad_cand, 0);
            const int32_t rp0 = op_param_i32(pad_cand, 1);
            const int32_t lp1 = op_param_i32(pad_cand, 2);
            const int32_t rp1 = op_param_i32(pad_cand, 3);
            const int32_t lp2 = op_param_i32(pad_cand, 4);
            const int32_t rp2 = op_param_i32(pad_cand, 5);
            const int32_t lp3 = op_param_i32(pad_cand, 6);
            const int32_t rp3 = op_param_i32(pad_cand, 7);
            const ggml_tensor* psrc = pad_cand->src[0];
            if (lp0 >= 0 && rp0 >= 0 && lp1 >= 0 && rp1 >= 0 &&
                lp2 == 0 && rp2 == 0 && lp3 == 0 && rp3 == 0 &&
                pad_cand->ne[0] == psrc->ne[0] + lp0 + rp0 &&
                pad_cand->ne[1] == psrc->ne[1] + lp1 + rp1 &&
                pad_cand->ne[2] == psrc->ne[2] && pad_cand->ne[3] == psrc->ne[3]) {
                if (rsh_in_idx >= 0) owned.push_back(rsh_in_idx);
                owned.push_back(pad_idx);
                pl += static_cast<uint32_t>(lp0);
                pr += static_cast<uint32_t>(rp0);
                pt += static_cast<uint32_t>(lp1);
                pb += static_cast<uint32_t>(rp1);
                x = psrc;
            }
        }
    }

    const ggml_tensor* bias = nullptr;
    int badd_idx = find_single_consumer(cur, cur_idx);
    if (badd_idx >= 0) {
        const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
        if (badd->op == GGML_OP_ADD && badd->src[0] == cur &&
            is_1d_channel_broadcast(badd->src[1], w->ne[3])) {
            bias = peel_identity_reshape(badd->src[1]);
            if (badd->src[1] != bias) {
                auto bit = idx_of.find(badd->src[1]);
                if (bit != idx_of.end() && badd->src[1]->op == GGML_OP_RESHAPE &&
                    uses[badd->src[1]] == 1 && !claimed[static_cast<size_t>(bit->second)]) {
                    owned.push_back(bit->second);
                }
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
    seg.pt = pt;
    seg.pb = pb;
    seg.pl = pl;
    seg.pr = pr;
    seg.pw = (pl == pr) ? pl : 0xFFFFu;
    seg.ph = (pt == pb) ? pt : 0xFFFFu;
    seg.conv_ic = conv_ic;
    seg.conv_n = conv_n;
    seg.dw = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 4)));
    seg.dh = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 5)));
    claim(seg, owned);
}

void SegmentPlanner::match_conv1x1_nhwc(int i, const ggml_tensor* n) {
    // 1x1 Conv2D (NCHW -> NHWC -> RESHAPE_2D -> MUL_MAT(w_q8_0, x2) -> RESHAPE_4D -> NHWC -> NCHW [+ bias] [+ act])
    if (n->op != GGML_OP_PERMUTE || !n->src[0] || n->src[0]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(n->src[0])) {
        return;
    }
    if (op_param_i32(n, 0) != 1 || op_param_i32(n, 1) != 2 ||
        op_param_i32(n, 2) != 0 || op_param_i32(n, 3) != 3) {
        return;
    }
    const ggml_tensor* x = n->src[0];
    if (x->ne[0] < 1 || x->ne[1] < 1 || x->ne[2] < 1 || x->ne[3] < 1) return;
    const int c1_idx = find_single_consumer(n, i);
    if (c1_idx < 0 || ggml_graph_node(cgraph, c1_idx)->op != GGML_OP_CONT) return;
    const ggml_tensor* c1 = ggml_graph_node(cgraph, c1_idx);
    const int r2_idx = find_single_consumer(c1, c1_idx);
    if (r2_idx < 0 || ggml_graph_node(cgraph, r2_idx)->op != GGML_OP_RESHAPE) return;
    const ggml_tensor* r2 = ggml_graph_node(cgraph, r2_idx);
    const int mm_idx = find_single_consumer(r2, r2_idx);
    if (mm_idx < 0) return;
    const ggml_tensor* mm = ggml_graph_node(cgraph, mm_idx);
    if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != r2 || !mm->src[0] ||
        mm->src[0]->type != GGML_TYPE_Q8_0 || mm->src[0]->ne[2] != 1 || mm->src[0]->ne[3] != 1 ||
        !mm->src[0]->buffer || mm->src[0]->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        mm->src[0]->ne[0] != x->ne[2]) {
        return;
    }
    const int r4_idx = find_single_consumer(mm, mm_idx);
    if (r4_idx < 0 || ggml_graph_node(cgraph, r4_idx)->op != GGML_OP_RESHAPE) return;
    const ggml_tensor* r4 = ggml_graph_node(cgraph, r4_idx);
    const int p2_idx = find_single_consumer(r4, r4_idx);
    if (p2_idx < 0) return;
    const ggml_tensor* p2 = ggml_graph_node(cgraph, p2_idx);
    if (p2->op != GGML_OP_PERMUTE ||
        op_param_i32(p2, 0) != 2 || op_param_i32(p2, 1) != 0 ||
        op_param_i32(p2, 2) != 1 || op_param_i32(p2, 3) != 3) {
        return;
    }
    const int c2_idx = find_single_consumer(p2, p2_idx);
    if (c2_idx < 0 || ggml_graph_node(cgraph, c2_idx)->op != GGML_OP_CONT) return;

    std::vector<int> owned{i, c1_idx, r2_idx, mm_idx, r4_idx, p2_idx, c2_idx};
    const ggml_tensor* cur = ggml_graph_node(cgraph, c2_idx);
    int cur_idx = c2_idx;
    const uint32_t q_ic = static_cast<uint32_t>(x->ne[2]);
    const uint32_t q_oc = static_cast<uint32_t>(mm->src[0]->ne[1]);
    const uint32_t q_n = static_cast<uint32_t>(x->ne[3]);

    const ggml_tensor* bias = nullptr;
    const int badd_idx = find_single_consumer(cur, cur_idx);
    if (badd_idx >= 0) {
        const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
        if (badd->op == GGML_OP_ADD && badd->src[0] == cur &&
            is_1d_channel_broadcast(badd->src[1], static_cast<int64_t>(q_oc))) {
            bias = peel_identity_reshape(badd->src[1]);
            if (badd->src[1] != bias) {
                auto bit = idx_of.find(badd->src[1]);
                if (bit != idx_of.end() && badd->src[1]->op == GGML_OP_RESHAPE &&
                    uses[badd->src[1]] == 1 && !claimed[static_cast<size_t>(bit->second)]) {
                    owned.push_back(bit->second);
                }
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
    seg.weight = mm->src[0];
    seg.bias = bias;
    seg.act = act;
    seg.sw = 1u; seg.sh = 1u;
    seg.pt = 0u; seg.pb = 0u; seg.pl = 0u; seg.pr = 0u;
    seg.pw = 0u; seg.ph = 0u;
    seg.conv_ic = q_ic;
    seg.conv_n = q_n;
    seg.lt_h = 1u;
    seg.lt_w = 1u;
    seg.lt_c = q_oc;
    seg.dw = 1u; seg.dh = 1u;
    claim(seg, owned);
}

void SegmentPlanner::match_conv3d(int i, const ggml_tensor* n) {
    // Pure topological matcher for ggml_conv_3d expansion:
    //   IM2COL_3D(w [KW, KH, KD, IC*OC], x [IW, IH, ID, IC*N])
    //   -> RESHAPE_2D -> MUL_MAT(im2col_2d, RESHAPE_2D(w))
    //   -> RESHAPE_4D(OW*OH, OD, N, OC) -> PERMUTE(0, 1, 3, 2) -> CONT
    //   -> RESHAPE_4D(OW, OH, OD, OC*N) [+ ADD(bias [1,1,1,OC])] [+ unary act]
    if (n->op != GGML_OP_IM2COL_3D || !n->src[0] || !n->src[1] || n->src[1]->type != GGML_TYPE_F32) {
        return;
    }
    const ggml_tensor* w = n->src[0];
    const ggml_tensor* x = n->src[1];
    if (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F32) return;
    const int32_t sw = op_param_i32(n, 0);
    const int32_t sh = op_param_i32(n, 1);
    const int32_t sd = op_param_i32(n, 2);
    const int32_t pw = op_param_i32(n, 3);
    const int32_t ph = op_param_i32(n, 4);
    const int32_t pd = op_param_i32(n, 5);
    const int32_t dw = op_param_i32(n, 6);
    const int32_t dh = op_param_i32(n, 7);
    const int32_t dd = op_param_i32(n, 8);
    const int32_t ic = op_param_i32(n, 9);
    if (ic <= 0 || sw <= 0 || sh <= 0 || sd <= 0 || pw < 0 || ph < 0 || pd < 0 ||
        dw != 1 || dh != 1 || dd != 1) {
        return;
    }
    if ((w->ne[3] % ic) != 0 || (x->ne[3] % ic) != 0) return;
    const int64_t oc = w->ne[3] / ic;
    const int64_t batch_n = x->ne[3] / ic;
    if (oc <= 0 || batch_n != 1 || w->ne[2] < 1) return;

    const ggml_tensor* w_root = peel_reshape_view(w);
    const int r_i2c_idx = find_single_consumer(n, i);
    if (r_i2c_idx < 0 || ggml_graph_node(cgraph, r_i2c_idx)->op != GGML_OP_RESHAPE) return;
    const ggml_tensor* r_i2c = ggml_graph_node(cgraph, r_i2c_idx);
    const int mm_idx = find_single_consumer(r_i2c, r_i2c_idx);
    if (mm_idx < 0) return;
    const ggml_tensor* mm = ggml_graph_node(cgraph, mm_idx);
    if (mm->op != GGML_OP_MUL_MAT || mm->src[0] != r_i2c ||
        peel_reshape_view(mm->src[1]) != w_root || !same_tensor_slice(mm->src[1], w)) return;
    const int r4a_idx = find_single_consumer(mm, mm_idx);
    if (r4a_idx < 0 || ggml_graph_node(cgraph, r4a_idx)->op != GGML_OP_RESHAPE) return;
    const ggml_tensor* r4a = ggml_graph_node(cgraph, r4a_idx);
    const int perm_idx = find_single_consumer(r4a, r4a_idx);
    if (perm_idx < 0) return;
    const ggml_tensor* perm = ggml_graph_node(cgraph, perm_idx);
    if (perm->op != GGML_OP_PERMUTE ||
        op_param_i32(perm, 0) != 0 || op_param_i32(perm, 1) != 1 ||
        op_param_i32(perm, 2) != 3 || op_param_i32(perm, 3) != 2) {
        return;
    }
    const int cont_idx = find_single_consumer(perm, perm_idx);
    if (cont_idx < 0 || ggml_graph_node(cgraph, cont_idx)->op != GGML_OP_CONT) return;
    const ggml_tensor* cont = ggml_graph_node(cgraph, cont_idx);
    const int r4b_idx = find_single_consumer(cont, cont_idx);
    if (r4b_idx < 0 || ggml_graph_node(cgraph, r4b_idx)->op != GGML_OP_RESHAPE) return;

    std::vector<int> owned{i, r_i2c_idx, mm_idx, r4a_idx, perm_idx, cont_idx, r4b_idx};
    auto wit = idx_of.find(mm->src[1]);
    if (wit != idx_of.end() && mm->src[1]->op == GGML_OP_RESHAPE &&
        uses[mm->src[1]] == 1 && !claimed[static_cast<size_t>(wit->second)]) {
        owned.push_back(wit->second);
    }

    const ggml_tensor* cur = ggml_graph_node(cgraph, r4b_idx);
    int cur_idx = r4b_idx;

    // Absorb reciprocal anti-FP16-overflow SCALE(s) -> CONV_3D -> SCALE(1/s)
    {
        int pre_s_idx = -1;
        const int post_s_idx = find_single_consumer(cur, cur_idx);
        if (is_unclaimed_node(x, pre_s_idx) && x->op == GGML_OP_SCALE && x->src[0] &&
            x->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(x->src[0]) &&
            uses[x] == 1 && op_param_f32(x, 1) == 0.0f && post_s_idx >= 0) {
            const ggml_tensor* post_s = ggml_graph_node(cgraph, post_s_idx);
            if (post_s->op == GGML_OP_SCALE && post_s->src[0] == cur &&
                op_param_f32(post_s, 1) == 0.0f) {
                const float s_in = op_param_f32(x, 0);
                const float s_out = op_param_f32(post_s, 0);
                if (s_in > 0.0f && s_out > 0.0f && std::fabs(s_in * s_out - 1.0f) < 1e-4f) {
                    owned.push_back(pre_s_idx);
                    owned.push_back(post_s_idx);
                    x = x->src[0];
                    cur = post_s;
                    cur_idx = post_s_idx;
                }
            }
        }
    }

    uint32_t pl = static_cast<uint32_t>(pw);
    uint32_t pr = static_cast<uint32_t>(pw);
    uint32_t pt = static_cast<uint32_t>(ph);
    uint32_t pb = static_cast<uint32_t>(ph);
    uint32_t pd_l = static_cast<uint32_t>(pd);
    uint32_t pd_r = static_cast<uint32_t>(pd);

    // Absorb upstream spatial+temporal zero GGML_OP_PAD (CausalConv3d emits lp0/rp0/lp1/rp1/lp2/rp2)
    {
        int pad_idx = -1;
        if (is_unclaimed_node(x, pad_idx) && x->op == GGML_OP_PAD && uses[x] == 1 &&
            x->src[0] && x->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(x->src[0]) &&
            op_param_i32(x, 8) == 0) {
            const int32_t lp0 = op_param_i32(x, 0);
            const int32_t rp0 = op_param_i32(x, 1);
            const int32_t lp1 = op_param_i32(x, 2);
            const int32_t rp1 = op_param_i32(x, 3);
            const int32_t lp2 = op_param_i32(x, 4);
            const int32_t rp2 = op_param_i32(x, 5);
            const int32_t lp3 = op_param_i32(x, 6);
            const int32_t rp3 = op_param_i32(x, 7);
            const ggml_tensor* psrc = x->src[0];
            if (lp0 >= 0 && rp0 >= 0 && lp1 >= 0 && rp1 >= 0 &&
                lp2 >= 0 && rp2 >= 0 && lp3 == 0 && rp3 == 0 &&
                x->ne[0] == psrc->ne[0] + lp0 + rp0 &&
                x->ne[1] == psrc->ne[1] + lp1 + rp1 &&
                x->ne[2] == psrc->ne[2] + lp2 + rp2 &&
                x->ne[3] == psrc->ne[3]) {
                owned.push_back(pad_idx);
                pl += static_cast<uint32_t>(lp0);
                pr += static_cast<uint32_t>(rp0);
                pt += static_cast<uint32_t>(lp1);
                pb += static_cast<uint32_t>(rp1);
                pd_l += static_cast<uint32_t>(lp2);
                pd_r += static_cast<uint32_t>(rp2);
                x = psrc;
            }
        }
    }

    // Optional bias ADD([1, 1, 1, OC])
    const ggml_tensor* bias = nullptr;
    const int badd_idx = find_single_consumer(cur, cur_idx);
    if (badd_idx >= 0) {
        const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
        if (badd->op == GGML_OP_ADD && badd->src[0] == cur && badd->src[1] &&
            badd->src[1]->ne[0] == 1 && badd->src[1]->ne[1] == 1 &&
            badd->src[1]->ne[2] == 1 && badd->src[1]->ne[3] == oc &&
            is_valid_contiguous_f32_view(badd->src[1], oc)) {
            bias = peel_identity_reshape(badd->src[1]);
            if (badd->src[1] != bias) {
                auto bit = idx_of.find(badd->src[1]);
                if (bit != idx_of.end() && badd->src[1]->op == GGML_OP_RESHAPE &&
                    uses[badd->src[1]] == 1 && !claimed[static_cast<size_t>(bit->second)]) {
                    owned.push_back(bit->second);
                }
            }
            owned.push_back(badd_idx);
            cur = badd;
            cur_idx = badd_idx;
        }
    }

    DiffusionActKind act = DiffusionActKind::None;
    try_attach_unary_act(cur, cur_idx, owned, act);

    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::FusedConv3D;
    seg.input = x;
    seg.output = cur;
    seg.weight = w;
    seg.bias = bias;
    seg.act = act;
    seg.sw = static_cast<uint32_t>(sw);
    seg.sh = static_cast<uint32_t>(sh);
    seg.sd = static_cast<uint32_t>(sd);
    seg.pt = pt;
    seg.pb = pb;
    seg.pl = pl;
    seg.pr = pr;
    seg.pd_l = pd_l;
    seg.pd_r = pd_r;
    seg.dw = 1u;
    seg.dh = 1u;
    seg.dd = 1u;
    seg.conv_ic = static_cast<uint32_t>(ic);
    seg.conv_n = 1u;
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
                gn_w = peel_identity_reshape(mn->src[1]);
                if (mn->src[1] != gn_w) {
                    auto wit = idx_of.find(mn->src[1]);
                    if (wit != idx_of.end() && mn->src[1]->op == GGML_OP_RESHAPE &&
                        uses[mn->src[1]] == 1 && !claimed[static_cast<size_t>(wit->second)]) {
                        owned.push_back(wit->second);
                    }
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
                gn_b = peel_identity_reshape(an->src[1]);
                if (an->src[1] != gn_b) {
                    auto bit = idx_of.find(an->src[1]);
                    if (bit != idx_of.end() && an->src[1]->op == GGML_OP_RESHAPE &&
                        uses[an->src[1]] == 1 && !claimed[static_cast<size_t>(bit->second)]) {
                        owned.push_back(bit->second);
                    }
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
    if (n->op == GGML_OP_REPEAT && n->src[0] && n->type == GGML_TYPE_F32 &&
        n->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(n->src[0]) &&
        n->src[0]->ne[0] == 1 && n->ne[0] >= 2 && n->ne[0] <= 32 &&
        n->src[0]->ne[1] == n->ne[1] && n->src[0]->ne[2] == n->ne[2] && n->src[0]->ne[3] == n->ne[3] &&
        n->ne[1] >= 1 && n->ne[2] >= 1 && n->ne[3] >= 1 &&
        n->ne[1] * n->ne[0] <= 65535 && n->ne[2] * n->ne[3] <= 65535) {
        // Pure-topological 1D nearest-neighbor upsample via REPEAT([1, L, C, N] -> [rate, L, C, N])
        std::vector<int> owned{i};
        const ggml_tensor* in_t = n->src[0];
        int ri = -1;
        if (is_unclaimed_node(in_t, ri) && in_t->op == GGML_OP_RESHAPE && use_count(in_t) == 1 &&
            in_t->src[0] && in_t->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(in_t->src[0]) &&
            ggml_nelements(in_t->src[0]) == ggml_nelements(in_t)) {
            owned.push_back(ri);
            in_t = in_t->src[0];
        }
        const ggml_tensor* out_t = n;
        const int ci = find_single_consumer(n, i);
        if (ci >= 0) {
            const ggml_tensor* cn = ggml_graph_node(cgraph, ci);
            if (cn->op == GGML_OP_RESHAPE && cn->src[0] == n &&
                ggml_nelements(cn) == ggml_nelements(n)) {
                owned.push_back(ci);
                out_t = cn;
            }
        }
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::Upsample2D;
        seg.input = in_t;
        seg.output = out_t;
        seg.up_mode = UpsampleMode2d::Nearest;
        seg.up_1d_rate = static_cast<uint32_t>(n->ne[0]);
        seg.lt_w = static_cast<uint32_t>(n->ne[1]);
        seg.lt_c = static_cast<uint32_t>(n->ne[2]);
        seg.lt_n = static_cast<uint32_t>(n->ne[3]);
        claim(seg, owned);
        return;
    }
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

// Pure-topological matcher for masked dual-branch modulation selector:
//   ADD(SUB(REPEAT(v0, idx), MUL(idx, v0)), MUL(idx, v1))
// where idx = REPEAT_4D([RESHAPE_3D(]mask_1d[)], [H, S, N, 1]),
//       v0, v1 are 1D contiguous [H] F32 vectors, and mask_1d is contiguous [M] F32.
bool SegmentPlanner::try_match_masked_mod_pair(const ggml_tensor* t, uint32_t H, uint32_t M,
                                               MaskedModPairMatch& out) const {
    if (!t || t->op != GGML_OP_ADD || t->type != GGML_TYPE_F32 || !t->src[0] || !t->src[1]) return false;
    if (t->ne[0] != static_cast<int64_t>(H) || static_cast<uint32_t>(ggml_nrows(t)) != M) return false;
    int t_i = -1;
    if (!is_unclaimed_node(t, t_i) || use_count(t) != 1) return false;

    const ggml_tensor* sub0 = nullptr;
    const ggml_tensor* mul1 = nullptr;
    if (t->src[0]->op == GGML_OP_SUB && t->src[1]->op == GGML_OP_MUL) {
        sub0 = t->src[0];
        mul1 = t->src[1];
    } else if (t->src[1]->op == GGML_OP_SUB && t->src[0]->op == GGML_OP_MUL) {
        sub0 = t->src[1];
        mul1 = t->src[0];
    } else {
        return false;
    }
    int sub0_i = -1, mul1_i = -1;
    if (!is_unclaimed_node(sub0, sub0_i) || !is_unclaimed_node(mul1, mul1_i) ||
        use_count(sub0) != 1 || use_count(mul1) != 1 ||
        !sub0->src[0] || !sub0->src[1] || !mul1->src[0] || !mul1->src[1]) {
        return false;
    }

    const ggml_tensor* rep0 = sub0->src[0];
    const ggml_tensor* mul0 = sub0->src[1];
    int rep0_i = -1, mul0_i = -1;
    if (rep0->op != GGML_OP_REPEAT || mul0->op != GGML_OP_MUL ||
        !is_unclaimed_node(rep0, rep0_i) || !is_unclaimed_node(mul0, mul0_i) ||
        use_count(rep0) != 1 || use_count(mul0) != 1 ||
        !rep0->src[0] || !mul0->src[0] || !mul0->src[1]) {
        return false;
    }

    const ggml_tensor* v0 = rep0->src[0];
    if (v0->type != GGML_TYPE_F32 || !ggml_is_contiguous(v0) ||
        v0->ne[0] != static_cast<int64_t>(H) || ggml_nrows(v0) != 1) {
        return false;
    }
    const ggml_tensor* idx_t = nullptr;
    if (mul0->src[0] == v0) idx_t = mul0->src[1];
    else if (mul0->src[1] == v0) idx_t = mul0->src[0];
    else return false;
    if (!idx_t || idx_t->op != GGML_OP_REPEAT || idx_t->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(idx_t, t) || !idx_t->src[0]) {
        return false;
    }

    const ggml_tensor* v1 = nullptr;
    if (mul1->src[0] == idx_t) v1 = mul1->src[1];
    else if (mul1->src[1] == idx_t) v1 = mul1->src[0];
    else return false;
    if (!v1 || v1->type != GGML_TYPE_F32 || !ggml_is_contiguous(v1) ||
        v1->ne[0] != static_cast<int64_t>(H) || ggml_nrows(v1) != 1) {
        return false;
    }

    int idx_i = -1;
    if (!is_unclaimed_node(idx_t, idx_i)) return false;

    const ggml_tensor* rsh = idx_t->src[0];
    if (rsh->type != GGML_TYPE_F32 || rsh->ne[0] != 1 ||
        static_cast<uint32_t>(ggml_nelements(rsh)) != M) {
        return false;
    }
    const ggml_tensor* mask_1d = rsh;
    int rsh_i = -1;
    if (rsh->op == GGML_OP_RESHAPE && rsh->src[0] &&
        rsh->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(rsh->src[0]) &&
        static_cast<uint32_t>(ggml_nelements(rsh->src[0])) == M) {
        int cand_rsh_i = -1;
        if (is_unclaimed_node(rsh, cand_rsh_i) && use_count(rsh) == 1) {
            rsh_i = cand_rsh_i;
        }
        mask_1d = rsh->src[0];
    } else if (!ggml_is_contiguous(mask_1d)) {
        return false;
    }

    out.v0 = v0;
    out.v1 = v1;
    out.mask_1d = mask_1d;
    out.rep_idx = idx_t;
    out.rep_node_idx = idx_i;
    out.rsh_node_idx = rsh_i;
    out.owned = {rep0_i, mul0_i, sub0_i, mul1_i, t_i};
    return true;
}

void SegmentPlanner::match_adaln(int i, const ggml_tensor* n) {
    if ((n->op == GGML_OP_NORM || n->op == GGML_OP_RMS_NORM) && n->src[0] &&
        n->type == GGML_TYPE_F32 && n->src[0]->type == GGML_TYPE_F32 &&
        (n->ne[0] % 16) == 0 && ggml_nrows(n) >= 4) {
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
                cand->src[1]->op == GGML_OP_NONE &&
                is_valid_contiguous_f32_view(cand->src[1], n->ne[0])) {
                nw = cand->src[1];
                owned.push_back(next_idx);
                cur = cand;
                cur_idx = next_idx;
                int nb_idx = find_single_consumer(cur, cur_idx);
                if (nb_idx >= 0) {
                    const ggml_tensor* nbn = ggml_graph_node(cgraph, nb_idx);
                    if (nbn->op == GGML_OP_ADD && nbn->src[0] == cur &&
                        nbn->src[1] && nbn->src[1]->ne[0] == n->ne[0] && ggml_nrows(nbn->src[1]) == 1 &&
                        nbn->src[1]->op == GGML_OP_NONE &&
                        is_valid_contiguous_f32_view(nbn->src[1], n->ne[0])) {
                        nb = nbn->src[1];
                        owned.push_back(nb_idx);
                        cur = nbn;
                        cur_idx = nb_idx;
                    }
                }
            }
        }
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

        // Absorb optional RESHAPE_4D([H, S_f, T, 1]) before per-frame modulation (e.g. Wan2.2 TI2V)
        const int rsh_pre_idx = find_single_consumer(cur, cur_idx);
        if (rsh_pre_idx >= 0) {
            const ggml_tensor* rp = ggml_graph_node(cgraph, rsh_pre_idx);
            if (rp->op == GGML_OP_RESHAPE && rp->src[0] == cur &&
                rp->ne[0] == cur->ne[0] && rp->ne[2] > 1 && rp->ne[3] == 1 &&
                ggml_nelements(rp) == ggml_nelements(cur)) {
                owned.push_back(rsh_pre_idx);
                cur = rp;
                cur_idx = rsh_pre_idx;
            }
        }

        auto emit_adaln = [&](const ggml_tensor* mod_out, int mod_idx,
                              const ggml_tensor* scale_t, const ggml_tensor* shift_t,
                              uint32_t mod_frames) {
            absorb_1d_slice(scale_t);
            if (shift_t) absorb_1d_slice(shift_t);

            if (mod_frames > 1u) {
                const int rsh_post_idx = find_single_consumer(mod_out, mod_idx);
                if (rsh_post_idx >= 0) {
                    const ggml_tensor* rpo = ggml_graph_node(cgraph, rsh_post_idx);
                    if (rpo->op == GGML_OP_RESHAPE && rpo->src[0] == mod_out &&
                        rpo->ne[0] == mod_out->ne[0] && ggml_nelements(rpo) == ggml_nelements(mod_out)) {
                        owned.push_back(rsh_post_idx);
                        mod_out = rpo;
                    }
                }
            }

            uint32_t mod_row_stride = 0;
            uint64_t sc_elem_off = 0, sh_elem_off = 0;
            const ggml_tensor* scale1_t = nullptr;
            const ggml_tensor* shift1_t = nullptr;
            const ggml_tensor* mask_t = nullptr;
            const ggml_tensor* mask_rep_t = nullptr;
            int mask_rep_idx = -1;
            int mask_rsh_idx = -1;
            if (mod_frames == 1u) {
                const uint32_t M_rows = static_cast<uint32_t>(ggml_nrows(n->src[0]));
                const uint32_t H_cols = static_cast<uint32_t>(n->src[0]->ne[0]);
                MaskedModPairMatch sc_mp, sh_mp;
                if (M_rows > 1u && try_match_masked_mod_pair(scale_t, H_cols, M_rows, sc_mp) &&
                    (!shift_t || (try_match_masked_mod_pair(shift_t, H_cols, M_rows, sh_mp) &&
                                  sh_mp.mask_1d == sc_mp.mask_1d &&
                                  sh_mp.rep_idx == sc_mp.rep_idx))) {
                    scale_t = sc_mp.v0;
                    scale1_t = sc_mp.v1;
                    mask_t = sc_mp.mask_1d;
                    mask_rep_t = sc_mp.rep_idx;
                    mask_rep_idx = sc_mp.rep_node_idx;
                    mask_rsh_idx = sc_mp.rsh_node_idx;
                    owned.insert(owned.end(), sc_mp.owned.begin(), sc_mp.owned.end());
                    if (shift_t) {
                        shift_t = sh_mp.v0;
                        shift1_t = sh_mp.v1;
                        owned.insert(owned.end(), sh_mp.owned.begin(), sh_mp.owned.end());
                    }
                }
                auto unwrap_strided_mod = [&](const ggml_tensor* t, const ggml_tensor*& out_base,
                                              uint32_t& out_stride, uint64_t& out_off,
                                              std::vector<int>& extra_owned) -> bool {
                    if (!t || t->type != GGML_TYPE_F32 || ggml_is_contiguous(t)) return false;
                    const ggml_tensor* vw = t;
                    int perm_i = -1;
                    if (t->op == GGML_OP_PERMUTE && t->src[0] &&
                        op_param_i32(t, 0) == 0 && op_param_i32(t, 1) == 2 &&
                        op_param_i32(t, 2) == 1 && op_param_i32(t, 3) == 3 &&
                        t->ne[0] == static_cast<int64_t>(H_cols) &&
                        t->ne[1] == static_cast<int64_t>(M_rows) &&
                        t->ne[2] == 1 && t->ne[3] == 1) {
                        if (is_unclaimed_node(t, perm_i) && use_count(t) == 1) extra_owned.push_back(perm_i);
                        vw = t->src[0];
                    }
                    if (!vw || vw->op != GGML_OP_VIEW || !vw->src[0] || vw->nb[0] != sizeof(float)) return false;
                    size_t row_stride_b = 0;
                    if (vw->ne[0] == static_cast<int64_t>(H_cols) && vw->ne[1] == 1 &&
                        vw->ne[2] == static_cast<int64_t>(M_rows) && vw->ne[3] == 1) {
                        row_stride_b = vw->nb[2];
                    } else if (vw->ne[0] == static_cast<int64_t>(H_cols) &&
                               vw->ne[1] == static_cast<int64_t>(M_rows) &&
                               vw->ne[2] == 1 && vw->ne[3] == 1) {
                        row_stride_b = vw->nb[1];
                    } else {
                        return false;
                    }
                    if ((row_stride_b % sizeof(float)) != 0) return false;
                    const uint32_t st_el = static_cast<uint32_t>(row_stride_b / sizeof(float));
                    if (st_el < H_cols) return false;
                    size_t rel_off_b = 0;
                    std::memcpy(&rel_off_b, vw->op_params, sizeof(rel_off_b));
                    if ((rel_off_b % sizeof(float)) != 0) return false;
                    const uint64_t off_el = static_cast<uint64_t>(rel_off_b / sizeof(float));
                    const ggml_tensor* base = vw->src[0];
                    for (int d = 0; d < 4 && base && base->op == GGML_OP_RESHAPE && base->src[0]; ++d) {
                        base = base->src[0];
                    }
                    if (!base || base->type != GGML_TYPE_F32 || !ggml_is_contiguous(base)) return false;
                    if (off_el + static_cast<uint64_t>(M_rows - 1u) * st_el + H_cols >
                        static_cast<uint64_t>(ggml_nelements(base))) {
                        return false;
                    }
                    int vw_i = -1;
                    if (is_unclaimed_node(vw, vw_i) && use_count(vw) == 1) extra_owned.push_back(vw_i);
                    out_base = base;
                    out_stride = st_el;
                    out_off = off_el;
                    return true;
                };
                const ggml_tensor *sc_base = nullptr, *sh_base = nullptr;
                uint32_t sc_st = 0, sh_st = 0;
                uint64_t sc_off = 0, sh_off = 0;
                std::vector<int> mod_owned;
                if (!mask_t && M_rows > 1u && unwrap_strided_mod(scale_t, sc_base, sc_st, sc_off, mod_owned)) {
                    if (!shift_t) {
                        scale_t = sc_base;
                        mod_row_stride = sc_st;
                        sc_elem_off = sc_off;
                        owned.insert(owned.end(), mod_owned.begin(), mod_owned.end());
                    } else if (unwrap_strided_mod(shift_t, sh_base, sh_st, sh_off, mod_owned) &&
                               sh_st == sc_st) {
                        scale_t = sc_base;
                        shift_t = sh_base;
                        mod_row_stride = sc_st;
                        sc_elem_off = sc_off;
                        sh_elem_off = sh_off;
                        owned.insert(owned.end(), mod_owned.begin(), mod_owned.end());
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
            seg.adaln_scale1 = scale1_t;
            seg.adaln_shift1 = shift1_t;
            seg.adaln_mask = mask_t;
            seg.adaln_mask_rep = mask_rep_t;
            seg.adaln_mod_frames = mod_frames;
            seg.adaln_mod_row_stride = mod_row_stride;
            seg.adaln_scale_elem_off = sc_elem_off;
            seg.adaln_shift_elem_off = sh_elem_off;
            if (claim(seg, owned) && mask_rep_idx >= 0) {
                masked_mod_repeats.push_back({mask_rep_idx, mask_rsh_idx});
            }
        };

        auto is_scale_compat = [&](const ggml_tensor* scale_t, uint32_t& out_frames) -> bool {
            out_frames = 1u;
            if (!scale_t || scale_t->type != GGML_TYPE_F32) return false;
            if (ggml_are_same_shape(scale_t, cur) ||
                (scale_t->ne[0] == n->ne[0] && ggml_nrows(scale_t) == 1)) {
                return true;
            }
            if (cur->ne[2] > 1 && cur->ne[3] == 1 &&
                scale_t->ne[0] == n->ne[0] && scale_t->ne[1] == 1 &&
                scale_t->ne[2] == cur->ne[2] && scale_t->ne[3] == 1) {
                out_frames = static_cast<uint32_t>(cur->ne[2]);
                return true;
            }
            return false;
        };

        auto uit = uses.find(cur);
        if (uit != uses.end() && uit->second == 2) {
            int mul_idx = -1, add_idx = -1;
            auto cit = consumers.find(cur);
            if (cit != consumers.end()) {
                for (int j : cit->second) {
                    if (j <= cur_idx || claimed[static_cast<size_t>(j)]) continue;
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
            }
            if (mul_idx >= 0 && add_idx >= 0 && uses[ggml_graph_node(cgraph, mul_idx)] == 1) {
                const ggml_tensor* mn = ggml_graph_node(cgraph, mul_idx);
                const ggml_tensor* an_mod = ggml_graph_node(cgraph, add_idx);
                const ggml_tensor* scale_t = (mn->src[0] == cur) ? mn->src[1] : mn->src[0];
                uint32_t mod_frames = 1u;
                const bool scale_ok = ggml_are_same_shape(mn, cur) && ggml_are_same_shape(an_mod, cur) &&
                                      is_scale_compat(scale_t, mod_frames);
                if (scale_ok) {
                    owned.push_back(mul_idx);
                    owned.push_back(add_idx);
                    const ggml_tensor* mod_out = an_mod;
                    int mod_idx = add_idx;
                    const ggml_tensor* shift_t = nullptr;
                    int sh_idx = find_single_consumer(mod_out, mod_idx);
                    if (sh_idx >= 0) {
                        const ggml_tensor* shn = ggml_graph_node(cgraph, sh_idx);
                        if (shn->op == GGML_OP_ADD && shn->type == GGML_TYPE_F32 &&
                            ggml_are_same_shape(shn, mod_out) &&
                            (shn->src[0] == mod_out || shn->src[1] == mod_out)) {
                            const ggml_tensor* cand_sh = (shn->src[0] == mod_out) ? shn->src[1] : shn->src[0];
                            if (cand_sh && cand_sh->type == GGML_TYPE_F32 &&
                                ggml_are_same_shape(cand_sh, scale_t)) {
                                shift_t = cand_sh;
                                owned.push_back(sh_idx);
                                mod_out = shn;
                                mod_idx = sh_idx;
                            }
                        }
                    }
                    emit_adaln(mod_out, mod_idx, scale_t, shift_t, mod_frames);
                }
            }
        } else if (uit != uses.end() && uit->second == 1) {
            // Pattern B: MUL(norm(x), SCALE_BIAS(raw_scale, 1.0f, 1.0f)) [+ optional shift]
            // Equivalent to norm(x) * (1 + raw_scale) [+ shift] (AdaLN-Zero / Zero-Centered RMSNorm).
            const int mul_idx = find_single_consumer(cur, cur_idx);
            if (mul_idx >= 0) {
                const ggml_tensor* mn = ggml_graph_node(cgraph, mul_idx);
                if (mn->op == GGML_OP_MUL && mn->type == GGML_TYPE_F32 && ggml_are_same_shape(mn, cur) &&
                    (mn->src[0] == cur || mn->src[1] == cur)) {
                    const ggml_tensor* sb = (mn->src[0] == cur) ? mn->src[1] : mn->src[0];
                    int sb_idx = -1;
                    if (sb && sb->op == GGML_OP_SCALE && is_unclaimed_node(sb, sb_idx) && uses[sb] == 1 &&
                        sb->src[0] && sb->src[0]->type == GGML_TYPE_F32 &&
                        op_param_f32(sb, 0) == 1.0f && op_param_f32(sb, 1) == 1.0f) {
                        const ggml_tensor* scale_t = sb->src[0];
                        uint32_t mod_frames = 1u;
                        if (is_scale_compat(scale_t, mod_frames)) {
                            owned.push_back(sb_idx);
                            owned.push_back(mul_idx);
                            const ggml_tensor* mod_out = mn;
                            int mod_idx = mul_idx;
                            const ggml_tensor* shift_t = nullptr;
                            int sh_idx = find_single_consumer(mod_out, mod_idx);
                            if (sh_idx >= 0) {
                                const ggml_tensor* shn = ggml_graph_node(cgraph, sh_idx);
                                if (shn->op == GGML_OP_ADD && shn->type == GGML_TYPE_F32 &&
                                    ggml_are_same_shape(shn, mod_out) &&
                                    (shn->src[0] == mod_out || shn->src[1] == mod_out)) {
                                    const ggml_tensor* cand_sh = (shn->src[0] == mod_out) ? shn->src[1] : shn->src[0];
                                    if (cand_sh && cand_sh->type == GGML_TYPE_F32 &&
                                        ggml_are_same_shape(cand_sh, scale_t)) {
                                        shift_t = cand_sh;
                                        owned.push_back(sh_idx);
                                        mod_out = shn;
                                        mod_idx = sh_idx;
                                    }
                                }
                            }
                            emit_adaln(mod_out, mod_idx, scale_t, shift_t, mod_frames);
                        }
                    }
                }
            }
        }
    }
}

void SegmentPlanner::match_gated_residual(int i, const ggml_tensor* n) {
    if (n->op == GGML_OP_MUL && n->src[0] && n->src[1] && n->type == GGML_TYPE_F32 &&
        n->src[0]->type == GGML_TYPE_F32 && n->src[1]->type == GGML_TYPE_F32 &&
        (n->ne[0] % 16) == 0 && ggml_nrows(n) >= 4) {
        const ggml_tensor* x_t = n->src[0];
        const ggml_tensor* g_t = n->src[1];
        if (!ggml_are_same_shape(x_t, n)) return;
        uint32_t mod_frames = 1u;
        bool g_ok = ggml_are_same_shape(g_t, n) ||
                    (g_t->ne[0] == n->ne[0] && ggml_nrows(g_t) == 1);
        if (!g_ok && n->ne[2] > 1 && n->ne[3] == 1 &&
            g_t->ne[0] == n->ne[0] && g_t->ne[1] == 1 &&
            g_t->ne[2] == n->ne[2] && g_t->ne[3] == 1) {
            g_ok = true;
            mod_frames = static_cast<uint32_t>(n->ne[2]);
        }
        if (g_ok) {
            std::vector<int> owned = {i};
            const ggml_tensor* mul_out = n;
            int mul_out_idx = i;
            if (mod_frames > 1u) {
                int x_rsh_idx = -1;
                if (is_unclaimed_node(x_t, x_rsh_idx) && x_t->op == GGML_OP_RESHAPE &&
                    uses[x_t] == 1 && x_t->src[0] && x_t->src[0]->type == GGML_TYPE_F32 &&
                    x_t->src[0]->ne[0] == n->ne[0] && ggml_nelements(x_t->src[0]) == ggml_nelements(n)) {
                    owned.push_back(x_rsh_idx);
                    x_t = x_t->src[0];
                }
                const int r3_idx = find_single_consumer(mul_out, mul_out_idx);
                if (r3_idx >= 0) {
                    const ggml_tensor* r3 = ggml_graph_node(cgraph, r3_idx);
                    if (r3->op == GGML_OP_RESHAPE && r3->src[0] == mul_out &&
                        r3->ne[0] == n->ne[0] && ggml_nelements(r3) == ggml_nelements(n)) {
                        owned.push_back(r3_idx);
                        mul_out = r3;
                        mul_out_idx = r3_idx;
                    }
                }
            }
            int add_idx = find_single_consumer(mul_out, mul_out_idx);
            if (add_idx >= 0) {
                const ggml_tensor* an = ggml_graph_node(cgraph, add_idx);
                if (an->op == GGML_OP_ADD && an->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(an, mul_out) && (an->src[0] == mul_out || an->src[1] == mul_out)) {
                    const ggml_tensor* res_t = (an->src[0] == mul_out) ? an->src[1] : an->src[0];
                    if (res_t && res_t->type == GGML_TYPE_F32 && ggml_are_same_shape(res_t, mul_out)) {
                        // Do not mis-claim masked dual-branch modulation selector
                        // ADD(SUB(REPEAT(v0), MUL(idx, v0)), MUL(idx, v1)) as a GatedResidual!
                        if (x_t->op == GGML_OP_REPEAT && x_t->src[0] && x_t->src[0]->ne[0] == 1 &&
                            res_t->op == GGML_OP_SUB && res_t->src[0] && res_t->src[0]->op == GGML_OP_REPEAT &&
                            res_t->src[1] && res_t->src[1]->op == GGML_OP_MUL &&
                            (res_t->src[1]->src[0] == x_t || res_t->src[1]->src[1] == x_t)) {
                            return;
                        }
                        owned.push_back(add_idx);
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
                        // Absorb contiguous CONT/RESHAPE on 1D/per-frame gate slice
                        int tidx = -1;
                        while (raw_gate && is_unclaimed_node(raw_gate, tidx) && uses[raw_gate] == 1 &&
                               (raw_gate->op == GGML_OP_CONT || raw_gate->op == GGML_OP_RESHAPE) &&
                               raw_gate->src[0] && ggml_is_contiguous(raw_gate->src[0]) &&
                               raw_gate->src[0]->type == GGML_TYPE_F32 &&
                               ggml_nelements(raw_gate->src[0]) == ggml_nelements(raw_gate)) {
                            owned.push_back(tidx);
                            raw_gate = raw_gate->src[0];
                        }
                        uint32_t gate_row_stride = 0;
                        uint64_t gate_elem_off = 0;
                        const ggml_tensor* gate1_t = nullptr;
                        const ggml_tensor* mask_t = nullptr;
                        const ggml_tensor* mask_rep_t = nullptr;
                        int mask_rep_idx = -1;
                        int mask_rsh_idx = -1;
                        if (mod_frames == 1u) {
                            const uint32_t M_rows = static_cast<uint32_t>(ggml_nrows(x_t));
                            const uint32_t H_cols = static_cast<uint32_t>(x_t->ne[0]);
                            MaskedModPairMatch g_mp;
                            if (M_rows > 1u && try_match_masked_mod_pair(raw_gate, H_cols, M_rows, g_mp)) {
                                raw_gate = g_mp.v0;
                                gate1_t = g_mp.v1;
                                mask_t = g_mp.mask_1d;
                                mask_rep_t = g_mp.rep_idx;
                                mask_rep_idx = g_mp.rep_node_idx;
                                mask_rsh_idx = g_mp.rsh_node_idx;
                                owned.insert(owned.end(), g_mp.owned.begin(), g_mp.owned.end());
                            }
                        }
                        if (!mask_t && mod_frames == 1u && raw_gate && !ggml_is_contiguous(raw_gate) &&
                            raw_gate->type == GGML_TYPE_F32) {
                            const uint32_t M_rows = static_cast<uint32_t>(ggml_nrows(x_t));
                            const uint32_t H_cols = static_cast<uint32_t>(x_t->ne[0]);
                            const ggml_tensor* vw = raw_gate;
                            std::vector<int> g_owned;
                            int perm_i = -1;
                            if (raw_gate->op == GGML_OP_PERMUTE && raw_gate->src[0] &&
                                op_param_i32(raw_gate, 0) == 0 && op_param_i32(raw_gate, 1) == 2 &&
                                op_param_i32(raw_gate, 2) == 1 && op_param_i32(raw_gate, 3) == 3 &&
                                raw_gate->ne[0] == static_cast<int64_t>(H_cols) &&
                                raw_gate->ne[1] == static_cast<int64_t>(M_rows) &&
                                raw_gate->ne[2] == 1 && raw_gate->ne[3] == 1) {
                                if (is_unclaimed_node(raw_gate, perm_i) && use_count(raw_gate) == 1) {
                                    g_owned.push_back(perm_i);
                                }
                                vw = raw_gate->src[0];
                            }
                            if (M_rows > 1u && vw && vw->op == GGML_OP_VIEW && vw->src[0] &&
                                vw->nb[0] == sizeof(float)) {
                                size_t row_stride_b = 0;
                                if (vw->ne[0] == static_cast<int64_t>(H_cols) && vw->ne[1] == 1 &&
                                    vw->ne[2] == static_cast<int64_t>(M_rows) && vw->ne[3] == 1) {
                                    row_stride_b = vw->nb[2];
                                } else if (vw->ne[0] == static_cast<int64_t>(H_cols) &&
                                           vw->ne[1] == static_cast<int64_t>(M_rows) &&
                                           vw->ne[2] == 1 && vw->ne[3] == 1) {
                                    row_stride_b = vw->nb[1];
                                }
                                size_t rel_off_b = 0;
                                std::memcpy(&rel_off_b, vw->op_params, sizeof(rel_off_b));
                                if (row_stride_b > 0 && (row_stride_b % sizeof(float)) == 0 &&
                                    (rel_off_b % sizeof(float)) == 0) {
                                    const uint32_t st_el = static_cast<uint32_t>(row_stride_b / sizeof(float));
                                    const uint64_t off_el = static_cast<uint64_t>(rel_off_b / sizeof(float));
                                    const ggml_tensor* base = vw->src[0];
                                    for (int d = 0; d < 4 && base && base->op == GGML_OP_RESHAPE && base->src[0]; ++d) {
                                        base = base->src[0];
                                    }
                                    if (st_el >= H_cols && base && base->type == GGML_TYPE_F32 &&
                                        ggml_is_contiguous(base) &&
                                        off_el + static_cast<uint64_t>(M_rows - 1u) * st_el + H_cols <=
                                            static_cast<uint64_t>(ggml_nelements(base))) {
                                        int vw_i = -1;
                                        if (is_unclaimed_node(vw, vw_i) && use_count(vw) == 1) g_owned.push_back(vw_i);
                                        raw_gate = base;
                                        gate_row_stride = st_el;
                                        gate_elem_off = off_el;
                                        owned.insert(owned.end(), g_owned.begin(), g_owned.end());
                                    }
                                }
                            }
                        }
                        SdGraphSegment seg;
                        seg.kind = SdGraphSegment::Kind::GatedResidual;
                        seg.input = x_t;
                        seg.output = an;
                        seg.gres_residual = res_t;
                        seg.gres_gate = raw_gate;
                        seg.gres_gate1 = gate1_t;
                        seg.gres_mask = mask_t;
                        seg.gres_mask_rep = mask_rep_t;
                        seg.gres_tanh = use_tanh;
                        seg.gres_mod_frames = mod_frames;
                        seg.gres_gate_row_stride = gate_row_stride;
                        seg.gres_gate_elem_off = gate_elem_off;
                        if (claim(seg, owned) && mask_rep_idx >= 0) {
                            masked_mod_repeats.push_back({mask_rep_idx, mask_rsh_idx});
                        }
                    }
                }
            }
        }
    }
}

void SegmentPlanner::match_linear(int i, const ggml_tensor* n) {
    if (!(n->flags & GGML_TENSOR_FLAG_COMPUTE)) return;
    const bool is_mm = (n->op == GGML_OP_MUL_MAT)
#ifdef CV84X6_GGML_HAS_AUDIO_EXT_OPS
                       || (n->op == GGML_OP_MUL_MAT_PACK4)
#endif
        ;
    const ggml_tensor* w_leaf = n->src[0] ? peel_reshape_view(n->src[0]) : nullptr;
    const ggml_tensor* w_root = w_leaf ? root_view_tensor(w_leaf) : nullptr;
    uint64_t w_voff = 0;
    const ggml_tensor* w_view_root = n->src[0] ? root_view_tensor(n->src[0], &w_voff) : nullptr;
    const bool w_bounds_ok = w_root && w_view_root == w_root &&
                             ggml_nbytes(n->src[0]) <= ggml_nbytes(w_root) &&
                             w_voff <= static_cast<uint64_t>(ggml_nbytes(w_root) - ggml_nbytes(n->src[0]));
    if (is_mm && n->src[0] && n->src[1] && w_leaf && w_bounds_ok &&
        n->type == GGML_TYPE_F32 && n->src[1]->type == GGML_TYPE_F32 &&
        n->src[0]->ne[2] == 1 && n->src[0]->ne[3] == 1 && ggml_is_contiguous(n->src[0]) &&
        w_leaf->op == GGML_OP_NONE && is_static_weight_buf(w_root->buffer)) {
        const uint32_t K = static_cast<uint32_t>(n->src[0]->ne[0]);
        const uint32_t N_out = static_cast<uint32_t>(n->src[0]->ne[1]);
        const uint32_t M = static_cast<uint32_t>(ggml_nrows(n->src[1]));
        const bool is_dq2 = is_repackable_weight(n->src[0]);
        // Honor explicit GGML_PREC_F32 on standalone F32xF32 matmuls (n_weight_mm < 4), while
        // allowing BF16 TIU (which natively accumulates in FP32) on multi-layer neural networks.
        const bool force_f32_prec =
            n->src[0]->type == GGML_TYPE_F32 && n->src[1]->type == GGML_TYPE_F32 &&
            op_param_i32(n, 0) == static_cast<int32_t>(GGML_PREC_F32) &&
            (n_weight_mm < 4 || env_flag("CV84X6_STRICT_F32_MATMUL"));
        const bool is_dense = !force_f32_prec &&
                              (n->src[0]->type == GGML_TYPE_BF16 ||
                               n->src[0]->type == GGML_TYPE_F16 ||
                               n->src[0]->type == GGML_TYPE_F32) &&
                              K >= 16u && K <= 65500u && N_out <= 65500u;
        if ((is_dq2 || is_dense) && (M >= 4u || (static_cast<uint64_t>(N_out) * K >= 16384ULL))) {
            std::vector<int> owned = {i};
            if (n->src[0] != w_leaf) {
                int wr_idx = -1;
                if (is_unclaimed_node(n->src[0], wr_idx) && n->src[0]->op == GGML_OP_RESHAPE &&
                    uses[n->src[0]] == 1) {
                    owned.push_back(wr_idx);
                }
            }
            const ggml_tensor* inp = n->src[1];
            const ggml_tensor* cur = n;
            int cur_idx = i;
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
                        cur_idx = post_idx;
                        post_idx = -1;
                    }
                }
            }

            // Absorb optional same-inner-dim RESHAPE before bias ADD (e.g. [Cout, T*B] -> [Cout, T, B])
            // Applies both directly after MUL_MAT and after reciprocal SCALE(s)->MUL_MAT->SCALE(1/s).
            {
                int r_idx = find_single_consumer(cur, cur_idx);
                if (r_idx >= 0) {
                    const ggml_tensor* rn = ggml_graph_node(cgraph, r_idx);
                    if (rn->op == GGML_OP_RESHAPE && rn->src[0] == cur &&
                        rn->ne[0] == static_cast<int64_t>(N_out) &&
                        ggml_nelements(rn) == ggml_nelements(cur)) {
                        const int next_b = find_single_consumer(rn, r_idx);
                        if (next_b >= 0 && ggml_graph_node(cgraph, next_b)->op == GGML_OP_ADD) {
                            owned.push_back(r_idx);
                            cur = rn;
                            cur_idx = r_idx;
                        }
                    }
                }
                int badd_idx = find_single_consumer(cur, cur_idx);
                if (badd_idx >= 0) {
                    const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
                    if (badd->op == GGML_OP_ADD && badd->src[0] == cur && badd->src[1] &&
                        badd->src[1]->ne[0] == static_cast<int64_t>(N_out) &&
                        ggml_nrows(badd->src[1]) == 1 &&
                        is_static_f32_param_view(badd->src[1], static_cast<int64_t>(N_out))) {
                        const ggml_tensor* b_view = peel_identity_reshape(badd->src[1]);
                        if (badd->src[1] != b_view) {
                            int br_idx = -1;
                            if (is_unclaimed_node(badd->src[1], br_idx) &&
                                badd->src[1]->op == GGML_OP_RESHAPE && uses[badd->src[1]] == 1) {
                                owned.push_back(br_idx);
                            }
                        }
                        bias = b_view;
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

static bool try_parse_4d_strided_view(const ggml_tensor* t, SdGraphSegment::Strided4dViewSpec& out);

void SegmentPlanner::match_norm(int i, const ggml_tensor* n) {
    // Also match decomposed LayerNorm:
    //   DIV(SUB(x, m0), SQRT(ADD(MEAN(MUL(d, d)), eps))) [+ optional * gamma + beta]
    // where m0 = MEAN(x), d = SUB(x, m1) with m1 = MEAN(x) (or m1 == m0).
    if (n->op == GGML_OP_DIV) {
        if (!n->src[0] || !n->src[1] || n->type != GGML_TYPE_F32 ||
            n->ne[0] < 64 || (n->ne[0] % 16) != 0 || ggml_nrows(n) < 1) {
            return;
        }
        const ggml_tensor* num = n->src[0];
        const ggml_tensor* den = n->src[1];
        int num_i = -1, den_i = -1;
        if (!is_unclaimed_node(num, num_i) || !is_unclaimed_node(den, den_i) ||
            num->op != GGML_OP_SUB || den->op != GGML_OP_SQRT ||
            use_count(num) != 1 || use_count(den) != 1 ||
            !num->src[0] || !num->src[1] || !den->src[0]) {
            return;
        }
        const ggml_tensor* x = num->src[0];
        const ggml_tensor* m0 = num->src[1];
        if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_are_same_shape(x, n)) return;
        int m0_i = -1;
        if (!is_unclaimed_node(m0, m0_i) || m0->op != GGML_OP_MEAN || m0->src[0] != x ||
            m0->ne[0] != 1 || ggml_nrows(m0) != ggml_nrows(x)) {
            return;
        }
        const ggml_tensor* vadd = den->src[0];
        int vadd_i = -1;
        if (!is_unclaimed_node(vadd, vadd_i) || vadd->op != GGML_OP_ADD || use_count(vadd) != 1 ||
            !vadd->src[0] || !vadd->src[1]) {
            return;
        }
        const ggml_tensor* vmean = nullptr;
        const ggml_tensor* eps_t = nullptr;
        if (vadd->src[0]->op == GGML_OP_MEAN && ggml_nelements(vadd->src[1]) == 1) {
            vmean = vadd->src[0]; eps_t = vadd->src[1];
        } else if (vadd->src[1]->op == GGML_OP_MEAN && ggml_nelements(vadd->src[0]) == 1) {
            vmean = vadd->src[1]; eps_t = vadd->src[0];
        } else {
            return;
        }
        if (!is_static_f32_param_view(eps_t, 1)) {
            return;
        }
        const ggml_tensor* eps_leaf = peel_identity_reshape(eps_t);
        float eps = 1e-6f;
        ggml_backend_tensor_get(eps_t, &eps, 0, sizeof(float));
        if (!(eps > 0.0f && eps < 1.0f)) return;

        int vmean_i = -1, sq_i = -1;
        if (!is_unclaimed_node(vmean, vmean_i) || use_count(vmean) != 1 || !vmean->src[0]) return;
        const ggml_tensor* sq = vmean->src[0];
        if (!is_unclaimed_node(sq, sq_i) || sq->op != GGML_OP_MUL || use_count(sq) != 1 ||
            !sq->src[0] || sq->src[0] != sq->src[1]) {
            return;
        }
        const ggml_tensor* d = sq->src[0];
        std::vector<int> owned{i, num_i, den_i, m0_i, vadd_i, vmean_i, sq_i};
        if (d == num) {
            // Reuses same SUB(x, m0) — use_count(num) would have been 3, so handled only if distinct
            return;
        }
        int d_i = -1;
        if (!is_unclaimed_node(d, d_i) || d->op != GGML_OP_SUB || use_count(d) != 2 ||
            d->src[0] != x || !d->src[1]) {
            return;
        }
        owned.push_back(d_i);
        const ggml_tensor* m1 = d->src[1];
        if (m1 != m0) {
            int m1_i = -1;
            if (!is_unclaimed_node(m1, m1_i) || m1->op != GGML_OP_MEAN || m1->src[0] != x ||
                use_count(m1) != 1 || m1->ne[0] != 1 || ggml_nrows(m1) != ggml_nrows(x) ||
                use_count(m0) != 1) {
                return;
            }
            owned.push_back(m1_i);
        } else if (use_count(m0) != 2) {
            return;
        }
        if (eps_t != eps_leaf) {
            int er_i = -1;
            if (is_unclaimed_node(eps_t, er_i) && use_count(eps_t) == 1) owned.push_back(er_i);
        }
        const bool single_row = (ggml_nrows(n) == 1);
        const ggml_tensor* cur = n;
        int cur_idx = i;
        const ggml_tensor* nw = nullptr;
        const ggml_tensor* nb = nullptr;
        int m_idx = find_single_consumer(cur, cur_idx);
        if (m_idx >= 0) {
            const ggml_tensor* mn = ggml_graph_node(cgraph, m_idx);
            if (mn->op == GGML_OP_MUL && mn->src[0] == cur && mn->src[1] &&
                mn->src[1]->ne[0] == n->ne[0] && ggml_nrows(mn->src[1]) == 1 &&
                is_valid_contiguous_f32_view(mn->src[1], n->ne[0]) &&
                (!single_row || mn->src[1]->op == GGML_OP_NONE)) {
                nw = mn->src[1];
                owned.push_back(m_idx);
                cur = mn;
                cur_idx = m_idx;
                int a_idx = find_single_consumer(cur, cur_idx);
                if (a_idx >= 0) {
                    const ggml_tensor* an = ggml_graph_node(cgraph, a_idx);
                    if (an->op == GGML_OP_ADD && an->src[0] == cur && an->src[1] &&
                        an->src[1]->ne[0] == n->ne[0] && ggml_nrows(an->src[1]) == 1 &&
                        is_valid_contiguous_f32_view(an->src[1], n->ne[0]) &&
                        (!single_row || an->src[1]->op == GGML_OP_NONE)) {
                        nb = an->src[1];
                        owned.push_back(a_idx);
                        cur = an;
                    }
                }
            }
        }
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::Norm2D;
        seg.input = x;
        seg.output = cur;
        seg.norm_rms = false;
        seg.eps = eps;
        seg.norm_w = nw;
        seg.norm_b = nb;
        claim(seg, owned);
        return;
    }

    if ((n->op != GGML_OP_NORM && n->op != GGML_OP_RMS_NORM) || !n->src[0] ||
        n->type != GGML_TYPE_F32 || n->src[0]->type != GGML_TYPE_F32 ||
        n->ne[0] < 64 || (n->ne[0] % 16) != 0 || ggml_nrows(n) < 1) {
        return;
    }
    SdGraphSegment::Strided4dViewSpec strided_in;
    const ggml_tensor* norm_inp = n->src[0];
    if (!ggml_is_contiguous(norm_inp)) {
        if (!try_parse_4d_strided_view(norm_inp, strided_in)) return;
        norm_inp = strided_in.base;
    }
    const bool single_row = (ggml_nrows(n) == 1);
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
            is_valid_contiguous_f32_view(mn->src[1], n->ne[0]) &&
            (!single_row || mn->src[1]->op == GGML_OP_NONE)) {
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
                        is_valid_contiguous_f32_view(an->src[1], n->ne[0]) &&
                        (!single_row || an->src[1]->op == GGML_OP_NONE)) {
                        nb = an->src[1];
                        owned.push_back(a_idx);
                        cur = an;
                        cur_idx = a_idx;
                    }
                }
            }
        }
    }
    // Unweighted LayerNorm is executed on NPU via emit_adaln_zero_4core (has_weight=false).
    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::Norm2D;
    seg.input = norm_inp;
    seg.output = cur;
    seg.norm_rms = is_rms;
    seg.eps = op_param_f32(n, 0);
    if (seg.eps <= 0.0f) seg.eps = 1e-6f;
    seg.norm_w = nw;
    seg.norm_b = nb;
    if (strided_in.valid) seg.copy_src_4d = strided_in;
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
    const ggml_tensor* up_in = n->src[1];
    if (ffn == 0 || ggml_nrows(n) < 1) return;
    if (up_in) {
        if (ffn < 16u || ffn > 65500u) return;
    } else {
        if ((ffn % 64u) != 0) return;
    }
    const bool swapped = (op_param_i32(n, 1) != 0);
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

namespace {

// Unwrap pure zero-data-movement metadata views (VIEW/RESHAPE/PERMUTE/TRANSPOSE)
// along logical src[0] edges, stopping at any compute op (including in-place ops
// like GGML_OP_CLAMP whose ggml_new_tensor_impl-flattened view_src skips past the op).
bool unwrap_logical_view_base(const ggml_tensor* t, const ggml_tensor*& out_base,
                              uint64_t& out_byte_offs) {
    const ggml_tensor* base = t;
    uint64_t total_offs = 0;
    int guard = 0;
    while (base && guard++ < 16) {
        if (base->op == GGML_OP_VIEW && base->src[0]) {
            size_t rel_bytes = 0;
            std::memcpy(&rel_bytes, base->op_params, sizeof(rel_bytes));
            total_offs += static_cast<uint64_t>(rel_bytes);
            base = base->src[0];
        } else if ((base->op == GGML_OP_RESHAPE ||
                    base->op == GGML_OP_PERMUTE ||
                    base->op == GGML_OP_TRANSPOSE) && base->src[0]) {
            base = base->src[0];
        } else if (base->op == GGML_OP_NONE && base->view_src) {
            total_offs += static_cast<uint64_t>(base->view_offs);
            base = base->view_src;
        } else {
            break;
        }
    }
    if (!base || base->type != GGML_TYPE_F32 || !ggml_is_contiguous(base)) return false;
    if (base->op == GGML_OP_VIEW || base->op == GGML_OP_RESHAPE ||
        base->op == GGML_OP_PERMUTE || base->op == GGML_OP_TRANSPOSE) {
        return false;
    }
    if (base->op == GGML_OP_NONE && base->view_src != nullptr) return false;
    out_base = base;
    out_byte_offs = total_offs;
    return true;
}

bool try_parse_2d_strided_view(const ggml_tensor* v, const ggml_tensor*& out_base,
                               uint32_t& out_rows, uint32_t& out_cols,
                               uint32_t& out_stride, uint64_t& out_elem_off) {
    if (!v || v->type != GGML_TYPE_F32) return false;
    if (v->op == GGML_OP_PERMUTE && v->src[0] &&
        op_param_i32(v, 0) == 0 && op_param_i32(v, 1) == 2 &&
        op_param_i32(v, 2) == 1 && op_param_i32(v, 3) == 3 &&
        v->ne[2] == 1 && v->ne[3] == 1 &&
        v->src[0]->ne[0] == v->ne[0] && v->src[0]->ne[1] == 1 &&
        v->src[0]->ne[2] == v->ne[1] && v->src[0]->ne[3] == 1) {
        v = v->src[0];
    }
    if (!v || v->op != GGML_OP_VIEW || v->type != GGML_TYPE_F32 || !v->src[0] ||
        v->nb[0] != sizeof(float)) {
        return false;
    }
    uint32_t cols = 0, rows = 0;
    size_t row_stride_b = 0;
    if (v->ne[2] == 1 && v->ne[3] == 1 && v->ne[1] >= 1) {
        cols = static_cast<uint32_t>(v->ne[0]);
        rows = static_cast<uint32_t>(v->ne[1]);
        row_stride_b = v->nb[1];
    } else if (v->ne[1] == 1 && v->ne[3] == 1 && v->ne[2] >= 1) {
        cols = static_cast<uint32_t>(v->ne[0]);
        rows = static_cast<uint32_t>(v->ne[2]);
        row_stride_b = v->nb[2];
    } else {
        return false;
    }
    if (cols == 0 || cols > 65535u || rows == 0 || (row_stride_b % sizeof(float)) != 0) return false;
    const uint32_t stride = static_cast<uint32_t>(row_stride_b / sizeof(float));
    if (stride < cols) return false;
    const ggml_tensor* base = nullptr;
    uint64_t total_offs = 0;
    if (!unwrap_logical_view_base(v, base, total_offs)) return false;
    if ((total_offs % sizeof(float)) != 0) return false;
    const uint64_t elem_off = total_offs / sizeof(float);
    const uint64_t base_elems = static_cast<uint64_t>(ggml_nelements(base));
    if (elem_off + static_cast<uint64_t>(rows - 1u) * stride + cols > base_elems) return false;

    out_base = base;
    out_rows = rows;
    out_cols = cols;
    out_stride = stride;
    out_elem_off = elem_off;
    return true;
}

} // namespace

void SegmentPlanner::match_layout_transform(int i, const ggml_tensor* n) {
    if (n->op == GGML_OP_PAD_REFLECT_1D && n->type == GGML_TYPE_F32 && n->src[0] &&
        n->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(n->src[0])) {
        const ggml_tensor* src = n->src[0];
        const int32_t pl = op_param_i32(n, 0);
        const int32_t pr = op_param_i32(n, 1);
        const int64_t L_in = src->ne[0];
        const int64_t rows = ggml_nrows(src);
        if (pl >= 0 && pr >= 0 && L_in > 0 && rows > 0 &&
            pl < L_in && pr < L_in && L_in + pl + pr <= 65535 &&
            n->ne[0] == L_in + pl + pr) {
            SdGraphSegment seg;
            seg.kind = SdGraphSegment::Kind::LayoutTransform2D;
            seg.lt_pad_reflect = true;
            seg.input = src;
            seg.output = n;
            seg.lt_h = static_cast<uint32_t>(rows);
            seg.lt_w = static_cast<uint32_t>(L_in);
            seg.pl = static_cast<uint32_t>(pl);
            seg.pr = static_cast<uint32_t>(pr);
            std::vector<int> owned{i};
            claim(seg, owned);
        }
        return;
    }
    if (n->op == GGML_OP_POOL_1D && n->type == GGML_TYPE_F32 && n->src[0] &&
        n->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(n->src[0])) {
        const int32_t pool_op = op_param_i32(n, 0);
        const int32_t k0 = op_param_i32(n, 1);
        const int32_t s0 = op_param_i32(n, 2);
        const int32_t p0 = op_param_i32(n, 3);
        const ggml_tensor* src = n->src[0];
        const int64_t L_in = src->ne[0];
        const int64_t C = ggml_nrows(src);
        if (pool_op == static_cast<int32_t>(GGML_OP_POOL_AVG) &&
            p0 == 0 && k0 >= 2 && k0 <= 64 && s0 >= 1 && L_in >= k0 && C >= 1 &&
            L_in <= 65535 && n->ne[0] == (L_in - k0) / s0 + 1) {
            SdGraphSegment seg;
            seg.kind = SdGraphSegment::Kind::LayoutTransform2D;
            seg.lt_avg_pool_1d = true;
            seg.input = src;
            seg.output = n;
            seg.lt_c = static_cast<uint32_t>(C);
            seg.lt_w = static_cast<uint32_t>(L_in);
            seg.lt_h = static_cast<uint32_t>(k0);
            seg.sw = static_cast<uint32_t>(s0);
            std::vector<int> owned{i};
            claim(seg, owned);
        }
        return;
    }
    if (n->op == GGML_OP_CONT && n->type == GGML_TYPE_F32 && n->src[0] &&
        n->src[0]->op == GGML_OP_VIEW && ggml_nelements(n) >= 2048) {
        const ggml_tensor* base = nullptr;
        uint32_t rows = 0, cols = 0, stride = 0;
        uint64_t elem_off = 0;
        if (try_parse_2d_strided_view(n->src[0], base, rows, cols, stride, elem_off)) {
            SdGraphSegment seg;
            seg.kind = SdGraphSegment::Kind::LayoutTransform2D;
            seg.lt_strided_copy = true;
            seg.input = base;
            seg.output = n;
            seg.lt_n = 1u;
            seg.lt_c = stride;
            seg.lt_h = rows;
            seg.lt_w = cols;
            seg.lt_src_elem_off = elem_off;
            std::vector<int> owned{i};
            int vi = -1;
            if (is_unclaimed_node(n->src[0], vi) && use_count(n->src[0]) == 1) owned.push_back(vi);
            claim(seg, owned);
        }
        return;
    }
    const bool is_transpose = (n->op == GGML_OP_TRANSPOSE);
    if ((!is_transpose && n->op != GGML_OP_PERMUTE) || !n->src[0] || n->src[0]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(n->src[0])) {
        return;
    }
    const int cont_idx = find_single_consumer(n, i);
    if (cont_idx < 0) return;
    const ggml_tensor* cont = ggml_graph_node(cgraph, cont_idx);
    bool is_cpy_dst = false;
    if (cont->op == GGML_OP_CONT) {
        if (cont->src[0] != n || cont->type != GGML_TYPE_F32) return;
    } else if (cont->op == GGML_OP_CPY) {
        if (cont->src[0] != n || !cont->src[1] || cont->type != GGML_TYPE_F32 ||
            cont->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont) ||
            !ggml_is_contiguous(cont->src[1]) || !ggml_are_same_shape(n, cont->src[1]) ||
            cont->src[1]->op != GGML_OP_NONE || cont->src[1]->view_src != nullptr ||
            use_count(cont->src[1]) != 1) {
            return;
        }
        is_cpy_dst = true;
    } else {
        return;
    }

    const int32_t p0 = is_transpose ? 1 : op_param_i32(n, 0);
    const int32_t p1 = is_transpose ? 0 : op_param_i32(n, 1);
    const int32_t p2 = is_transpose ? 2 : op_param_i32(n, 2);
    const int32_t p3 = is_transpose ? 3 : op_param_i32(n, 3);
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
    } else if (p0 == 1 && p1 == 2 && p2 == 3 && p3 == 0 &&
               src->ne[3] >= 16 && (src->ne[0] * src->ne[1] * src->ne[2]) >= 16) {
        // 3D video/image NCHW [W, H, T, C] -> NHWC [C, W, H, T]
        nchw_to_nhwc = true;
        W = static_cast<uint32_t>(src->ne[0] * src->ne[1]);
        H = static_cast<uint32_t>(src->ne[2]);
        C = static_cast<uint32_t>(src->ne[3]);
        N = 1u;
    } else if (p0 == 3 && p1 == 0 && p2 == 1 && p3 == 2 &&
               src->ne[0] >= 16 && (src->ne[1] * src->ne[2] * src->ne[3]) >= 16) {
        // 3D video/image NHWC [C, W, H, T] -> NCHW [W, H, T, C]
        nchw_to_nhwc = false;
        C = static_cast<uint32_t>(src->ne[0]);
        W = static_cast<uint32_t>(src->ne[1] * src->ne[2]);
        H = static_cast<uint32_t>(src->ne[3]);
        N = 1u;
    } else if (p0 == 1 && p1 == 0 && p2 == 2 && p3 == 3 && src->ne[3] == 1 &&
               src->ne[0] >= 2 && src->ne[1] >= 2 && ggml_nelements(src) >= 1024) {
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
    seg.lt_cpy_to_dst = is_cpy_dst;
    claim(seg, owned);
}

static bool try_parse_4d_strided_view(const ggml_tensor* t, SdGraphSegment::Strided4dViewSpec& out) {
    out = SdGraphSegment::Strided4dViewSpec{};
    if (!t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) return false;
    for (int d = 0; d < 4; ++d) {
        if (t->ne[d] < 1 || t->ne[d] > 65535) return false;
        if ((t->nb[d] % sizeof(float)) != 0) return false;
        const uint64_t st_el = static_cast<uint64_t>(t->nb[d] / sizeof(float));
        if (st_el > 0xFFFFFFFFULL) return false;
        out.ne[d] = static_cast<uint32_t>(t->ne[d]);
        out.stride[d] = static_cast<uint32_t>(st_el);
    }
    const ggml_tensor* base = nullptr;
    uint64_t total_offs = 0;
    if (!unwrap_logical_view_base(t, base, total_offs)) {
        return false;
    }
    if ((total_offs % sizeof(float)) != 0) return false;
    out.base = base;
    out.elem_off = total_offs / sizeof(float);
    const uint64_t max_idx = out.elem_off +
                             static_cast<uint64_t>(out.ne[0] - 1u) +
                             static_cast<uint64_t>(out.ne[1] - 1u) * out.stride[1] +
                             static_cast<uint64_t>(out.ne[2] - 1u) * out.stride[2] +
                             static_cast<uint64_t>(out.ne[3] - 1u) * out.stride[3];
    if (max_idx >= static_cast<uint64_t>(ggml_nelements(base))) return false;
    out.valid = true;
    return true;
}

void SegmentPlanner::match_concat(int i, const ggml_tensor* n) {
    if (n->op != GGML_OP_CONCAT || !n->src[0] || !n->src[1] ||
        n->type != GGML_TYPE_F32 || n->src[0]->type != GGML_TYPE_F32 || n->src[1]->type != GGML_TYPE_F32 ||
        ggml_nelements(n) < 64) {
        return;
    }
    const int32_t dim = op_param_i32(n, 0);
    if (dim < 0 || dim > 3) return;
    const ggml_tensor* a = n->src[0];
    const ggml_tensor* b = n->src[1];
    uint32_t a_stride = 0, b_stride = 0;
    uint64_t a_off = 0, b_off = 0;
    const uint32_t w1 = static_cast<uint32_t>(a->ne[0]);
    const uint32_t w2 = static_cast<uint32_t>(b->ne[0]);
    const uint32_t rows = static_cast<uint32_t>(ggml_nrows(a));
    bool fast_ok = (ggml_nelements(n) >= 256);
    if (fast_ok && dim == 0) {
        if (a->ne[1] != b->ne[1] || a->ne[2] != b->ne[2] || a->ne[3] != b->ne[3] ||
            a->ne[0] < 1 || b->ne[0] < 1 || a->ne[0] > 65535 || b->ne[0] > 65535) {
            fast_ok = false;
        }
        if (fast_ok && !ggml_is_contiguous(a)) {
            const ggml_tensor* base = nullptr;
            uint32_t vr = 0, vc = 0, vs = 0;
            uint64_t vo = 0;
            if (!try_parse_2d_strided_view(a, base, vr, vc, vs, vo) || vr != rows || vc != w1) fast_ok = false;
            else { a = base; a_stride = vs; a_off = vo; }
        }
        if (fast_ok && !ggml_is_contiguous(b)) {
            const ggml_tensor* base = nullptr;
            uint32_t vr = 0, vc = 0, vs = 0;
            uint64_t vo = 0;
            if (!try_parse_2d_strided_view(b, base, vr, vc, vs, vo) || vr != rows || vc != w2) fast_ok = false;
            else { b = base; b_stride = vs; b_off = vo; }
        }
    } else if (fast_ok && dim == 1) {
        if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
            a->ne[0] != b->ne[0] || a->ne[2] != b->ne[2] || a->ne[3] != b->ne[3] ||
            a->ne[0] > 65535) {
            fast_ok = false;
        }
    } else if (fast_ok && dim == 2) {
        if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
            a->ne[0] != b->ne[0] || a->ne[1] != b->ne[1] || a->ne[3] != b->ne[3] ||
            a->ne[0] > 65535) {
            fast_ok = false;
        }
    } else {
        fast_ok = false;
    }

    if (fast_ok) {
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::Concat2D;
        seg.input = a;
        seg.concat_b = b;
        seg.concat_dim = dim;
        seg.concat_rows = rows;
        seg.concat_w1 = w1;
        seg.concat_w2 = w2;
        seg.concat_a_stride = a_stride;
        seg.concat_a_elem_off = a_off;
        seg.concat_b_stride = b_stride;
        seg.concat_b_elem_off = b_off;
        seg.output = n;
        std::vector<int> owned{i};
        claim(seg, owned);
        return;
    }

    // General 4D strided / permuted CONCAT (dim 0..3) on NPU GDMA (supports resident BF16 & direct ION F32)
    SdGraphSegment::Strided4dViewSpec a4, b4;
    if (n->ne[0] <= 65535 && n->ne[1] <= 65535 && n->ne[2] <= 65535 && n->ne[3] <= 65535 &&
        try_parse_4d_strided_view(n->src[0], a4) && try_parse_4d_strided_view(n->src[1], b4)) {
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::Concat2D;
        seg.input = a4.base;
        seg.concat_b = b4.base;
        seg.concat_dim = dim;
        seg.concat_a_4d = a4;
        seg.concat_b_4d = b4;
        seg.output = n;
        std::vector<int> owned{i};
        claim(seg, owned);
    }
}

void SegmentPlanner::match_direct_copy_4d(int i, const ggml_tensor* n) {
    if (!n || !(n->flags & GGML_TENSOR_FLAG_COMPUTE)) return;
    if (n->op == GGML_OP_REPEAT) {
        if (!n->src[0] || n->type != GGML_TYPE_F32 || n->src[0]->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(n) || !ggml_is_contiguous(n->src[0]) || ggml_nelements(n) < 1024) {
            return;
        }
        const ggml_tensor* src = n->src[0];
        if (src->ne[0] != n->ne[0]) return;
        SdGraphSegment::Strided4dViewSpec s4;
        for (int d = 0; d < 4; ++d) {
            if (n->ne[d] < 1 || n->ne[d] > 65535) return;
            if (src->ne[d] != n->ne[d] && src->ne[d] != 1) return;
            if ((src->nb[d] % sizeof(float)) != 0) return;
            s4.ne[d] = static_cast<uint32_t>(n->ne[d]);
            s4.stride[d] = (d == 0) ? 1u
                         : ((src->ne[d] == 1 && n->ne[d] > 1) ? 0u
                            : static_cast<uint32_t>(src->nb[d] / sizeof(float)));
        }
        const ggml_tensor* base = nullptr;
        uint64_t total_offs = 0;
        if (!unwrap_logical_view_base(src, base, total_offs) || (total_offs % sizeof(float)) != 0) {
            return;
        }
        s4.base = base;
        s4.elem_off = total_offs / sizeof(float);
        s4.valid = true;
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::DirectCopy4D;
        seg.input = s4.base;
        seg.output = n;
        seg.copy_src_4d = s4;
        seg.copy_is_cpy = false;
        std::vector<int> owned{i};
        claim(seg, owned);
        return;
    }
    if (n->op == GGML_OP_CONT) {
        if (!n->src[0] || n->type != GGML_TYPE_F32 || n->src[0]->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(n) || ggml_is_contiguous(n->src[0]) || ggml_nelements(n) < 64) {
            return;
        }
        SdGraphSegment::Strided4dViewSpec s4;
        if (!try_parse_4d_strided_view(n->src[0], s4)) return;
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::DirectCopy4D;
        seg.input = s4.base;
        seg.output = n;
        seg.copy_src_4d = s4;
        seg.copy_is_cpy = false;
        std::vector<int> owned{i};
        claim(seg, owned);
        return;
    }
    if (n->op == GGML_OP_CPY) {
        if (!n->src[0] || !n->src[1] || n->type != GGML_TYPE_F32 ||
            n->src[0]->type != GGML_TYPE_F32 || n->src[1]->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(n->src[0], n->src[1]) || ggml_nelements(n) < 64) {
            return;
        }
        SdGraphSegment::Strided4dViewSpec s4, d4;
        if (!try_parse_4d_strided_view(n->src[0], s4) || !try_parse_4d_strided_view(n->src[1], d4)) return;
        if (!d4.base || d4.base->view_src != nullptr || !d4.base->buffer ||
            ggml_backend_buffer_is_host(d4.base->buffer)) {
            return;
        }
        const ggml_tensor* s4_root = s4.base;
        for (int g = 0; s4_root && s4_root->view_src && g < 16; ++g) s4_root = s4_root->view_src;
        if (s4.base == d4.base || s4_root == d4.base) return; // Avoid in-place overlap hazard
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::DirectCopy4D;
        seg.input = s4.base;
        seg.output = n;
        seg.copy_src_4d = s4;
        seg.copy_dst_4d = d4;
        seg.copy_is_cpy = true;
        std::vector<int> owned{i};
        claim(seg, owned);
    }
}

void SegmentPlanner::match_gated_head_mul(int i, const ggml_tensor* n) {
    if (n->op != GGML_OP_MUL || !n->src[0] || !n->src[1] ||
        n->type != GGML_TYPE_F32 || n->src[0]->type != GGML_TYPE_F32 || n->src[1]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(n->src[0]) || !ggml_is_contiguous(n->src[1])) {
        return;
    }
    const ggml_tensor* a = n->src[0];
    const ggml_tensor* b = n->src[1];
    if (a->ne[0] == 1 && b->ne[0] >= 8) std::swap(a, b);
    else if (ggml_nelements(a) == 1 && ggml_nelements(b) >= 1024) std::swap(a, b);

    const bool col_bcast = (b->ne[0] == 1 && a->ne[0] >= 8 &&
                            b->ne[1] == a->ne[1] && b->ne[2] == a->ne[2] && b->ne[3] == a->ne[3] &&
                            ggml_nrows(a) >= 1 && ggml_nelements(a) >= 256);
    const bool scalar_bcast = (!col_bcast && ggml_nelements(b) == 1 &&
                               ggml_nelements(a) >= 1024 && a->ne[0] >= 8);
    if (!col_bcast && !scalar_bcast) return;

    const uint32_t M = static_cast<uint32_t>(ggml_nrows(a));
    const uint32_t N = static_cast<uint32_t>(a->ne[0]);
    std::vector<int> owned{i};

    // Absorb optional exclusive RESHAPE on A (e.g. [H*D, S, B] -> [D, H, S, B])
    {
        int ai = -1;
        if (is_unclaimed_node(a, ai) && uses[a] == 1 && a->op == GGML_OP_RESHAPE &&
            a->src[0] && a->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(a->src[0]) &&
            ggml_nelements(a->src[0]) == ggml_nelements(a)) {
            owned.push_back(ai);
            a = a->src[0];
        }
    }

    // Absorb optional exclusive RESHAPE <- SCALE(alpha, 0) <- UNARY(SIGMOID) chain on B
    bool b_sigmoid = false;
    float b_scale = 1.0f;
    if (col_bcast) {
        int bi = -1;
        if (is_unclaimed_node(b, bi) && uses[b] == 1 && b->op == GGML_OP_RESHAPE &&
            b->src[0] && b->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(b->src[0]) &&
            ggml_nelements(b->src[0]) == ggml_nelements(b)) {
            owned.push_back(bi);
            b = b->src[0];
        }
        if (is_unclaimed_node(b, bi) && uses[b] == 1 && b->op == GGML_OP_SCALE &&
            b->src[0] && b->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(b->src[0]) &&
            op_param_f32(b, 1) == 0.0f) {
            b_scale = op_param_f32(b, 0);
            owned.push_back(bi);
            b = b->src[0];
        }
        if (is_unclaimed_node(b, bi) && uses[b] == 1 && b->op == GGML_OP_UNARY &&
            ggml_get_unary_op(b) == GGML_UNARY_OP_SIGMOID &&
            b->src[0] && b->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(b->src[0])) {
            b_sigmoid = true;
            owned.push_back(bi);
            b = b->src[0];
        }
    }

    // Absorb optional exclusive trailing RESHAPE on output (e.g. [D, H, S, B] -> [H*D, S, B])
    const ggml_tensor* out_t = n;
    {
        const int ri = find_single_consumer(n, i);
        if (ri >= 0) {
            const ggml_tensor* rn = ggml_graph_node(cgraph, ri);
            if (rn->op == GGML_OP_RESHAPE && rn->src[0] == n &&
                ggml_nelements(rn) == ggml_nelements(n)) {
                owned.push_back(ri);
                out_t = rn;
            }
        }
    }

    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::Elementwise2D;
    seg.elem_kind = SdGraphSegment::ElemKind::Mul;
    seg.input = a;
    seg.elem_b = b;
    seg.output = out_t;
    seg.elem_m = M;
    seg.elem_n = N;
    seg.elem_b_col_bcast = col_bcast;
    seg.elem_b_scalar_bcast = scalar_bcast;
    seg.elem_b_sigmoid = b_sigmoid;
    seg.elem_b_post_scale = b_scale;
    claim(seg, owned);
}

void SegmentPlanner::match_elementwise(int i, const ggml_tensor* n) {
    if (n->type != GGML_TYPE_F32 || ggml_nelements(n) < 1024) return;
    // Pure-topological broadcast ADD over repeated 3D modulation tables:
    //   ADD(REPEAT(table [H, coeff, 1] -> [H, coeff, M]), [REPEAT(]t [H, coeff, M][)])
    //   -> 1-launch NPU Elementwise2D(Add, b_row_bcast=true, M=M, N=H*coeff) so per-token
    //   modulation tables stay 100% resident in resident_ion without CPU REPEAT/ADD round-trips!
    if (n->op == GGML_OP_ADD && n->src[0] && n->src[1] &&
        n->src[0]->type == GGML_TYPE_F32 && n->src[1]->type == GGML_TYPE_F32 &&
        n->ne[2] >= 2 && n->ne[3] == 1 && ggml_are_same_shape(n->src[0], n) &&
        ggml_are_same_shape(n->src[1], n)) {
        const uint32_t M_rep = static_cast<uint32_t>(n->ne[2]);
        const uint64_t N_rep_64 = static_cast<uint64_t>(n->ne[0]) * static_cast<uint64_t>(n->ne[1]);
        if (N_rep_64 >= 16u && N_rep_64 <= 65535u) {
            const uint32_t N_rep = static_cast<uint32_t>(N_rep_64);
            auto try_bcast_pair = [&](const ggml_tensor* rep_s, const ggml_tensor* tok_t) -> bool {
                int rs_i = -1;
                if (!is_unclaimed_node(rep_s, rs_i) || rep_s->op != GGML_OP_REPEAT ||
                    use_count(rep_s) != 1 || !rep_s->src[0] || rep_s->src[0]->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(rep_s->src[0]) ||
                    rep_s->src[0]->ne[0] != n->ne[0] || rep_s->src[0]->ne[1] != n->ne[1] ||
                    rep_s->src[0]->ne[2] != 1 || rep_s->src[0]->ne[3] != 1) {
                    return false;
                }
                std::vector<int> owned{i, rs_i};
                const ggml_tensor* b_in = rep_s->src[0];
                int br_i = -1;
                if (b_in->op == GGML_OP_RESHAPE && b_in->src[0] && is_unclaimed_node(b_in, br_i) &&
                    use_count(b_in) == 1 && b_in->src[0]->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(b_in->src[0]) && ggml_nelements(b_in->src[0]) == static_cast<int64_t>(N_rep)) {
                    owned.push_back(br_i);
                    b_in = b_in->src[0];
                }
                const ggml_tensor* a_in = tok_t;
                int rt_i = -1;
                if (a_in->op == GGML_OP_REPEAT && a_in->src[0] && is_unclaimed_node(a_in, rt_i) &&
                    use_count(a_in) == 1 && ggml_are_same_shape(a_in->src[0], a_in) &&
                    a_in->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(a_in->src[0])) {
                    owned.push_back(rt_i);
                    a_in = a_in->src[0];
                }
                int ar_i = -1;
                if (a_in->op == GGML_OP_RESHAPE && a_in->src[0] && is_unclaimed_node(a_in, ar_i) &&
                    use_count(a_in) == 1 && a_in->src[0]->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(a_in->src[0]) && ggml_nelements(a_in->src[0]) == ggml_nelements(n)) {
                    owned.push_back(ar_i);
                    a_in = a_in->src[0];
                }
                if (!ggml_is_contiguous(a_in) || ggml_nelements(a_in) != ggml_nelements(n)) return false;
                SdGraphSegment seg;
                seg.kind = SdGraphSegment::Kind::Elementwise2D;
                seg.elem_kind = SdGraphSegment::ElemKind::Add;
                seg.input = a_in;
                seg.elem_b = b_in;
                seg.elem_m = M_rep;
                seg.elem_n = N_rep;
                seg.output = n;
                return claim(seg, owned);
            };
            if (try_bcast_pair(n->src[0], n->src[1]) || try_bcast_pair(n->src[1], n->src[0])) {
                return;
            }
        }
    }
    if ((n->op == GGML_OP_ADD || n->op == GGML_OP_MUL || n->op == GGML_OP_SUB) && n->src[0] && n->src[1] &&
        n->src[0]->type == GGML_TYPE_F32 && n->src[1]->type == GGML_TYPE_F32) {
        const ggml_tensor* a = n->src[0];
        const ggml_tensor* b = n->src[1];
        const bool same_shape = ggml_are_same_shape(a, b);
        const bool b_row_bcast = (!same_shape && b->ne[0] == a->ne[0] && ggml_nrows(b) == 1 && ggml_nrows(a) >= 2);
        if (!same_shape && !b_row_bcast) return;
        const uint32_t rows = static_cast<uint32_t>(ggml_nrows(a));
        const uint32_t cols = static_cast<uint32_t>(a->ne[0]);
        uint32_t a_stride = 0, b_stride = 0;
        uint64_t a_off = 0, b_off = 0;
        auto resolve_strided = [&](const ggml_tensor*& op_t, uint32_t& st, uint64_t& off) -> bool {
            if (ggml_is_contiguous(op_t)) return true;
            // Prefer an already-computed earlier CONT(op_t) (zero duplicate copy!)
            if (auto cit = consumers.find(op_t); cit != consumers.end()) {
                for (int ci : cit->second) {
                    if (ci < i) {
                        const ggml_tensor* cn = ggml_graph_node(cgraph, ci);
                        if (cn->op == GGML_OP_CONT && cn->src[0] == op_t &&
                            ggml_are_same_shape(cn, op_t) && ggml_is_contiguous(cn)) {
                            op_t = cn;
                            return true;
                        }
                    }
                }
            }
            if (!same_shape) return false;
            const ggml_tensor* base = nullptr;
            uint32_t vr = 0, vc = 0, vs = 0;
            uint64_t vo = 0;
            if (!try_parse_2d_strided_view(op_t, base, vr, vc, vs, vo) || vr != rows || vc != cols) return false;
            op_t = base;
            st = vs;
            off = vo;
            return true;
        };
        if (!resolve_strided(a, a_stride, a_off) || !resolve_strided(b, b_stride, b_off)) return;
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::Elementwise2D;
        seg.elem_kind = (n->op == GGML_OP_ADD) ? SdGraphSegment::ElemKind::Add
                      : (n->op == GGML_OP_MUL) ? SdGraphSegment::ElemKind::Mul
                                               : SdGraphSegment::ElemKind::Sub;
        seg.input = a;
        seg.elem_b = b;
        seg.elem_m = rows;
        seg.elem_n = cols;
        seg.elem_a_stride = a_stride;
        seg.elem_a_elem_off = a_off;
        seg.elem_b_stride = b_stride;
        seg.elem_b_elem_off = b_off;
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
    if (n->op == GGML_OP_LEAKY_RELU && n->src[0] && n->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(n->src[0])) {
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::Elementwise2D;
        seg.elem_kind = SdGraphSegment::ElemKind::LeakyRelu;
        seg.input = n->src[0];
        seg.output = n;
        seg.elem_scale = op_param_f32(n, 0);
        std::vector<int> owned{i};
        claim(seg, owned);
        return;
    }
    if (n->op == GGML_OP_CLAMP && n->src[0] && n->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(n->src[0])) {
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::Elementwise2D;
        seg.elem_kind = SdGraphSegment::ElemKind::Clamp;
        seg.input = n->src[0];
        seg.output = n;
        seg.elem_clamp_min = op_param_f32(n, 0);
        seg.elem_clamp_max = op_param_f32(n, 1);
        std::vector<int> owned{i};
        claim(seg, owned);
        return;
    }
    if (n->op == GGML_OP_UNARY && n->src[0] && n->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(n->src[0])) {
        const auto uop = ggml_get_unary_op(n);
        if (uop == GGML_UNARY_OP_ELU || uop == GGML_UNARY_OP_EXP ||
            uop == GGML_UNARY_OP_ABS || uop == GGML_UNARY_OP_NEG ||
            uop == GGML_UNARY_OP_RELU) {
            SdGraphSegment seg;
            seg.kind = SdGraphSegment::Kind::Elementwise2D;
            seg.elem_kind = (uop == GGML_UNARY_OP_ELU)  ? SdGraphSegment::ElemKind::Elu
                          : (uop == GGML_UNARY_OP_EXP)  ? SdGraphSegment::ElemKind::Exp
                          : (uop == GGML_UNARY_OP_ABS)  ? SdGraphSegment::ElemKind::Abs
                          : (uop == GGML_UNARY_OP_NEG)  ? SdGraphSegment::ElemKind::Neg
                                                        : SdGraphSegment::ElemKind::Relu;
            seg.input = n->src[0];
            seg.output = n;
            std::vector<int> owned{i};
            claim(seg, owned);
            return;
        }
        if (uop == GGML_UNARY_OP_SIGMOID) {
            std::vector<int> owned{i};
            const ggml_tensor* out_t = n;
            float sc = 1.0f, bi = 0.0f;
            const int si = find_single_consumer(n, i);
            if (si >= 0) {
                const ggml_tensor* sn = ggml_graph_node(cgraph, si);
                if (sn->op == GGML_OP_SCALE && sn->src[0] == n && sn->type == GGML_TYPE_F32) {
                    sc = op_param_f32(sn, 0);
                    bi = op_param_f32(sn, 1);
                    owned.push_back(si);
                    out_t = sn;
                }
            }
            SdGraphSegment seg;
            seg.kind = SdGraphSegment::Kind::Elementwise2D;
            seg.elem_kind = SdGraphSegment::ElemKind::Scale;
            seg.elem_scale_sigmoid = true;
            seg.elem_scale = sc;
            seg.elem_bias = bi;
            seg.input = n->src[0];
            seg.output = out_t;
            claim(seg, owned);
            return;
        }
        UnaryActKind uk = UnaryActKind::Silu;
        if (uop == GGML_UNARY_OP_SILU) uk = UnaryActKind::Silu;
        else if (uop == GGML_UNARY_OP_GELU) uk = UnaryActKind::GeluTanh;
        else if (uop == GGML_UNARY_OP_GELU_ERF) uk = UnaryActKind::GeluErf;
        else if (uop == GGML_UNARY_OP_TANH) uk = UnaryActKind::Tanh;
        else return;
        uint32_t u_m = 0, u_n = 0;
        if ((n->ne[0] % 16) == 0) {
            u_m = static_cast<uint32_t>(ggml_nrows(n));
            u_n = static_cast<uint32_t>(n->ne[0]);
        } else {
            const int64_t total = ggml_nelements(n);
            if (total < 64 || (total % 16) != 0) return;
            uint32_t wv = 16u;
            if ((total % 256) == 0) wv = 256u;
            else if ((total % 128) == 0) wv = 128u;
            else if ((total % 64) == 0) wv = 64u;
            u_n = wv;
            u_m = static_cast<uint32_t>(total / wv);
        }
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::Elementwise2D;
        seg.elem_kind = SdGraphSegment::ElemKind::Unary;
        seg.elem_unary = uk;
        seg.elem_m = u_m;
        seg.elem_n = u_n;
        seg.input = n->src[0];
        seg.output = n;
        std::vector<int> owned{i};
        claim(seg, owned);
    }
}

bool SegmentPlanner::plan(std::vector<SdGraphSegment>& out) {
    if (!index_graph()) return false;
    claimed.resize(static_cast<size_t>(n_nodes), 0u);

    // Pass 1a: High-priority fused JointAttention (FA + manual SDPA/T5) & Anti-Aliased Activation1D/Snake1D
    // (claims QK-Norm, 3D PE RoPE, T5 rel-pos bias, anti-overflow SCALE, and Activation1D internal DW convs/pads
    // before lower-level matchers see them).
    for (int i = 0; i < n_nodes; ++i) {
        if (claimed[static_cast<size_t>(i)]) continue;
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        if (n->op == GGML_OP_FLASH_ATTN_EXT) match_attention_fused(i, n);
        else if (n->op == GGML_OP_SOFT_MAX) {
            match_relpos_attention_fused(i, n);
            if (!claimed[static_cast<size_t>(i)]) match_manual_attention_fused(i, n);
        }
        else if (n->op == GGML_OP_SIN) match_activation_or_snake_1d(i, n);
    }

    // Pass 1a.5: Standalone MultiAxisRope (2D/3D PE RoPE + native GGML_OP_ROPE) MUST run
    // BEFORE Pass 1b so match_gated_residual cannot misclaim single-head NeoX RoPE's
    // ADD(MUL(x_0, sin), MUL(x_1, cos)) as a GatedResidual!
    for (int i = 0; i < n_nodes; ++i) {
        if (claimed[static_cast<size_t>(i)]) continue;
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        if (n->op == GGML_OP_RESHAPE || n->op == GGML_OP_CONCAT || n->op == GGML_OP_ROPE) {
            match_standalone_rope(i, n);
        }
    }

    // Pass 1b: Core 2D/1D/3D/DiT structural primitives
    for (int i = 0; i < n_nodes; ++i) {
        if (claimed[static_cast<size_t>(i)]) continue;
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        switch (n->op) {
            case GGML_OP_IM2COL:
#ifdef CV84X6_GGML_HAS_AUDIO_EXT_OPS
            case GGML_OP_IM2COL_FAST_1D:
#endif
            case GGML_OP_CONV_2D:         match_conv(i, n); break;
            case GGML_OP_PERMUTE:         match_conv1x1_nhwc(i, n); break;
            case GGML_OP_IM2COL_3D:       match_conv3d(i, n); break;
            case GGML_OP_CONV_TRANSPOSE_1D: match_conv_transpose_1d(i, n); break;
            case GGML_OP_GROUP_NORM:      match_group_norm(i, n); break;
            case GGML_OP_UPSCALE:         match_upscale(i, n); break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:        match_adaln(i, n); break;
            case GGML_OP_MUL:             match_gated_residual(i, n); break;
            case GGML_OP_MUL_MAT:
                match_expanded_conv_transpose_1d(i, n);
                if (!claimed[static_cast<size_t>(i)]) match_linear(i, n);
                break;
#ifdef CV84X6_GGML_HAS_AUDIO_EXT_OPS
            case GGML_OP_MUL_MAT_PACK4:
                match_linear(i, n);
                break;
#endif
            default: break;
        }
    }

    // Reserve dead shared REPEAT_4D(RESHAPE_3D(mask_1d)) nodes whose consumers were ALL
    // absorbed by dual-mask AdaLN/GatedResidual segments in Pass 1b (never merely claimed
    // by another op that still reads `rn`), so Pass 1c cannot claim them as Upsample/Copy.
    // merge_all() re-verifies full consumer absorption before attaching them.
    for (const auto& pr : masked_mod_repeats) {
        const int rep_i = pr.first;
        const int rsh_i = pr.second;
        if (rep_i < 0 || rep_i >= n_nodes || claimed[static_cast<size_t>(rep_i)]) continue;
        const ggml_tensor* rn = ggml_graph_node(cgraph, rep_i);
        if (!rn || (rn->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
        auto cit = consumers.find(rn);
        if (cit == consumers.end() || cit->second.empty()) continue;
        std::vector<uint8_t> absorbed_by_rn(static_cast<size_t>(n_nodes), 0u);
        for (const auto& s : raw_segs) {
            if (s.adaln_mask_rep == rn || s.gres_mask_rep == rn) {
                for (int oi : s.owned_nodes) {
                    if (oi >= 0 && oi < n_nodes) absorbed_by_rn[static_cast<size_t>(oi)] = 1u;
                }
            }
        }
        bool all_absorbed = true;
        for (int cj : cit->second) {
            if (cj < 0 || cj >= n_nodes || !absorbed_by_rn[static_cast<size_t>(cj)]) {
                all_absorbed = false;
                break;
            }
        }
        if (all_absorbed) {
            claimed[static_cast<size_t>(rep_i)] = 1u;
            if (rsh_i >= 0 && rsh_i < n_nodes && !claimed[static_cast<size_t>(rsh_i)]) {
                const ggml_tensor* rsh_n = ggml_graph_node(cgraph, rsh_i);
                if (rsh_n && !(rsh_n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    claimed[static_cast<size_t>(rsh_i)] = 1u;
                }
            }
        }
    }

    // Pass 1b.5: Per-row / scalar broadcast MUL (absorbs SIGMOID + SCALE(alpha) head gating
    // before Pass 1c claims SIGMOID/SCALE standalone), and decomposed Mish
    // MUL(x, TANH(LOG(ADD(EXP(x), EXP(SUB(x, x)))))) -> 1-launch NPU Mish.
    for (int i = 0; i < n_nodes; ++i) {
        if (claimed[static_cast<size_t>(i)]) continue;
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        if (n->op == GGML_OP_MUL) {
            // Check decomposed Mish: MUL(x, TANH(LOG(ADD(EXP(x), EXP(SUB(x, x))))))
            if (n->type == GGML_TYPE_F32 && n->src[0] && n->src[1]) {
                auto try_mish = [&](const ggml_tensor* x, const ggml_tensor* th) -> bool {
                    int th_i = -1, lg_i = -1, add_i = -1, e1_i = -1, e2_i = -1, sub_i = -1;
                    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) return false;
                    if (!is_unclaimed_node(th, th_i) || th->op != GGML_OP_UNARY ||
                        ggml_get_unary_op(th) != GGML_UNARY_OP_TANH || use_count(th) != 1 || !th->src[0]) {
                        return false;
                    }
                    // Direct Mish form: MUL(x, TANH(SOFTPLUS(x)))
                    const ggml_tensor* sp = th->src[0];
                    int sp_i = -1;
                    if (is_unclaimed_node(sp, sp_i) && sp->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS &&
                        use_count(sp) == 1 && sp->src[0] == x) {
                        SdGraphSegment seg;
                        seg.kind = SdGraphSegment::Kind::Elementwise2D;
                        seg.elem_kind = SdGraphSegment::ElemKind::Mish;
                        seg.input = x;
                        seg.output = n;
                        std::vector<int> owned{sp_i, th_i, i};
                        claim(seg, owned);
                        return true;
                    }
                    const ggml_tensor* lg = th->src[0];
                    if (!is_unclaimed_node(lg, lg_i) || lg->op != GGML_OP_LOG ||
                        use_count(lg) != 1 || !lg->src[0]) {
                        return false;
                    }
                    const ggml_tensor* ad = lg->src[0];
                    if (!is_unclaimed_node(ad, add_i) || ad->op != GGML_OP_ADD ||
                        use_count(ad) != 1 || !ad->src[0] || !ad->src[1]) {
                        return false;
                    }
                    auto is_exp_of_x = [&](const ggml_tensor* t, int& idx) {
                        return is_unclaimed_node(t, idx) && t->op == GGML_OP_UNARY &&
                               ggml_get_unary_op(t) == GGML_UNARY_OP_EXP && use_count(t) == 1 &&
                               t->src[0] == x;
                    };
                    auto is_exp_of_zero = [&](const ggml_tensor* t, int& e_idx, int& s_idx) {
                        if (!is_unclaimed_node(t, e_idx) || t->op != GGML_OP_UNARY ||
                            ggml_get_unary_op(t) != GGML_UNARY_OP_EXP || use_count(t) != 1 || !t->src[0]) {
                            return false;
                        }
                        const ggml_tensor* sb = t->src[0];
                        return is_unclaimed_node(sb, s_idx) && sb->op == GGML_OP_SUB &&
                               use_count(sb) == 1 && sb->src[0] == x && sb->src[1] == x;
                    };
                    const bool m0 = is_exp_of_x(ad->src[0], e1_i) && is_exp_of_zero(ad->src[1], e2_i, sub_i);
                    const bool m1 = !m0 && is_exp_of_x(ad->src[1], e1_i) && is_exp_of_zero(ad->src[0], e2_i, sub_i);
                    if (!m0 && !m1) return false;
                    SdGraphSegment seg;
                    seg.kind = SdGraphSegment::Kind::Elementwise2D;
                    seg.elem_kind = SdGraphSegment::ElemKind::Mish;
                    seg.input = x;
                    seg.output = n;
                    std::vector<int> owned{sub_i, e2_i, e1_i, add_i, lg_i, th_i, i};
                    claim(seg, owned);
                    return true;
                };
                if (try_mish(n->src[0], n->src[1]) || try_mish(n->src[1], n->src[0])) {
                    continue;
                }
            }
            match_gated_head_mul(i, n);
        }
    }

    // Pass 1c: Standalone lightweight NPU primitives (Norm, GLU, Layout, Concat, Elemwise)
    for (int i = 0; i < n_nodes; ++i) {
        if (claimed[static_cast<size_t>(i)]) continue;
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        switch (n->op) {
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_DIV:        match_norm(i, n); break;
            case GGML_OP_GLU:        match_glu(i, n); break;
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_POOL_1D:
            case GGML_OP_CONT:
                if (n->op == GGML_OP_CONT) match_direct_copy_4d(i, n);
                if (!claimed[static_cast<size_t>(i)]) match_layout_transform(i, n);
                break;
            case GGML_OP_CPY:        match_direct_copy_4d(i, n); break;
            case GGML_OP_CONCAT:     match_concat(i, n); break;
            case GGML_OP_REPEAT:
                match_upscale(i, n);
                if (!claimed[static_cast<size_t>(i)]) match_direct_copy_4d(i, n);
                break;
            case GGML_OP_ADD:
            case GGML_OP_MUL:
            case GGML_OP_SUB:
            case GGML_OP_SCALE:
            case GGML_OP_LEAKY_RELU:
            case GGML_OP_CLAMP:
            case GGML_OP_UNARY:      match_elementwise(i, n); break;
            default: break;
        }
    }

    return !raw_segs.empty() && merge_all(out);
}

namespace {

inline uint64_t plan_hash_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    return h;
}

struct StructNodeSig {
    int32_t op = 0;
    int32_t type = 0;
    int32_t flags = 0;
    int64_t ne[4] = {0, 0, 0, 0};
    size_t nb[4] = {0, 0, 0, 0};
    int32_t src_ref[GGML_MAX_SRC]; // >=0: graph node idx; <=-2: leaf id = -(ref+2); -1: null
    int32_t view_src_ref = -1;
    size_t view_offs = 0;
    int32_t buf_id = -1;           // Normalized buffer group id
    int64_t rel_data_off = 0;      // Relative offset from first-seen address in buf_id
    uint8_t buf_flags = 0;         // bit0: is_static_weight, bit1: is_host, bit2: has_data
    int32_t op_params[16] = {0};

    StructNodeSig() {
        for (int s = 0; s < GGML_MAX_SRC; ++s) src_ref[s] = -1;
    }

    bool operator==(const StructNodeSig& o) const noexcept {
        if (op != o.op || type != o.type || flags != o.flags ||
            view_src_ref != o.view_src_ref || view_offs != o.view_offs ||
            buf_id != o.buf_id || rel_data_off != o.rel_data_off || buf_flags != o.buf_flags) {
            return false;
        }
        for (int d = 0; d < 4; ++d) {
            if (ne[d] != o.ne[d] || nb[d] != o.nb[d]) return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (src_ref[s] != o.src_ref[s]) return false;
        }
        return std::memcmp(op_params, o.op_params, sizeof(op_params)) == 0;
    }
};

struct StructLeafSig {
    int32_t op = 0;
    int32_t type = 0;
    int32_t flags = 0;
    int64_t ne[4] = {0, 0, 0, 0};
    size_t nb[4] = {0, 0, 0, 0};
    int32_t view_src_ref = -1;
    size_t view_offs = 0;
    int32_t buf_id = -1;
    int64_t rel_data_off = 0;
    uint8_t buf_flags = 0;
    uint32_t scalar_f32_bits = 0; // Value for 1-element F32 host/unbuffered constants
    uint8_t has_scalar_f32 = 0;

    bool operator==(const StructLeafSig& o) const noexcept {
        if (op != o.op || type != o.type || flags != o.flags ||
            view_src_ref != o.view_src_ref || view_offs != o.view_offs ||
            buf_id != o.buf_id || rel_data_off != o.rel_data_off || buf_flags != o.buf_flags ||
            has_scalar_f32 != o.has_scalar_f32 || scalar_f32_bits != o.scalar_f32_bits) {
            return false;
        }
        for (int d = 0; d < 4; ++d) {
            if (ne[d] != o.ne[d] || nb[d] != o.nb[d]) return false;
        }
        return true;
    }
};

struct StructuralGraphPlan {
    uint64_t hash = 0;
    std::vector<StructNodeSig> nodes;
    std::vector<StructLeafSig> leaves;
    bool matched = false;
    // Template segments with every ggml_tensor* encoded as an integer ref:
    //   ref >= 0 : graph node index
    //   ref <= -2: leaf ordinal = -(ref + 2)
    //   ref == -1: nullptr
    std::vector<SdGraphSegment> tmpl_segs;
    std::vector<int32_t> ptr_refs; // Flat list of encoded refs visited in deterministic traversal order
};

template <typename Fn>
void visit_segment_tensor_ptrs(SdGraphSegment& seg, Fn&& fn) {
    fn(seg.input);
    fn(seg.output);
    fn(seg.weight);
    fn(seg.bias);
    fn(seg.gn_gamma);
    fn(seg.gn_beta);
    fn(seg.adaln_norm_w);
    fn(seg.adaln_norm_b);
    fn(seg.adaln_scale);
    fn(seg.adaln_shift);
    fn(seg.adaln_scale1);
    fn(seg.adaln_shift1);
    fn(seg.adaln_mask);
    fn(seg.adaln_mask_rep);
    fn(seg.gres_residual);
    fn(seg.gres_gate);
    fn(seg.gres_gate1);
    fn(seg.gres_mask);
    fn(seg.gres_mask_rep);
    fn(seg.attn_q);
    fn(seg.attn_k);
    fn(seg.attn_v);
    fn(seg.attn_mask);
    fn(seg.attn_rel_bias_table);
    fn(seg.attn_rel_bias_buckets);
    fn(seg.attn_p_rel);
    fn(seg.attn_pos_u);
    fn(seg.attn_pos_v);
    fn(seg.attn_kv_k_cache);
    fn(seg.attn_kv_v_cache);
    fn(seg.attn_q_norm_w);
    fn(seg.attn_k_norm_w);
    fn(seg.attn_pe);
    fn(seg.rope_pe);
    fn(seg.rope_cos);
    fn(seg.rope_sin);
    fn(seg.rope_node);
    fn(seg.norm_w);
    fn(seg.norm_b);
    fn(seg.glu_up_input);
    fn(seg.weight0);
    fn(seg.bias0);
    fn(seg.weight2);
    fn(seg.bias2);
    for (auto& bi : seg.batch_items) {
        fn(bi.input);
        fn(bi.output);
        fn(bi.pre_gres_residual);
        fn(bi.pre_gres_gate);
        fn(bi.adaln_norm_w);
        fn(bi.adaln_norm_b);
        fn(bi.adaln_scale);
        fn(bi.adaln_shift);
        fn(bi.post_gres_residual);
        fn(bi.post_gres_gate);
    }
    fn(seg.elem_b);
    fn(seg.concat_b);
    fn(seg.concat_a_4d.base);
    fn(seg.concat_b_4d.base);
    fn(seg.copy_src_4d.base);
    fn(seg.copy_dst_4d.base);
    fn(seg.lin_residual);
    fn(seg.rn_gn1_w);
    fn(seg.rn_gn1_b);
    fn(seg.rn_c1_w);
    fn(seg.rn_c1_b);
    fn(seg.rn_temb);
    fn(seg.rn_gn2_w);
    fn(seg.rn_gn2_b);
    fn(seg.rn_c2_w);
    fn(seg.rn_c2_b);
    fn(seg.rn_sc_w);
    fn(seg.rn_sc_b);
    fn(seg.conv1d_residual);
    fn(seg.conv1d_res_4d.base);
    fn(seg.snake_alpha);
    fn(seg.snake_beta);
    fn(seg.act1d_up_filter);
    fn(seg.act1d_down_filter);
    fn(seg.vit_norm2_w);
    fn(seg.vit_norm2_b);
    fn(seg.vit_fc2_w);
    fn(seg.vit_fc2_b);
    fn(seg.vit_gate1);
    fn(seg.vit_gate2);
    if (seg.cfg_dit) {
        auto& c = *seg.cfg_dit;
        fn(c.cond_in);
        fn(c.ada_w); fn(c.ada_b); fn(c.ada_precomputed);
        fn(c.norm1_w); fn(c.norm1_b);
        fn(c.norm2_w); fn(c.norm2_b);
        fn(c.norm3_w); fn(c.norm3_b);
        fn(c.w_qkv); fn(c.b_qkv);
        fn(c.w_q); fn(c.b_q);
        fn(c.w_k); fn(c.b_k);
        fn(c.w_v); fn(c.b_v);
        fn(c.q_norm_w); fn(c.q_norm_b);
        fn(c.k_norm_w); fn(c.k_norm_b);
        fn(c.w_proj); fn(c.b_proj);
        fn(c.att_k_in.base);
        fn(c.att_v_in.base);
        for (auto& aw : c.att_writes) fn(aw.dst.base);
        fn(c.conv1_w); fn(c.conv1_b);
        fn(c.conv_norm_w); fn(c.conv_norm_b);
        fn(c.conv2_w); fn(c.conv2_b);
        fn(c.cnn_c1_in.base);
        fn(c.cnn_c2_in.base);
        fn(c.cnn_dst.base);
        fn(c.fc1_w); fn(c.fc1_b);
        fn(c.fc2_w); fn(c.fc2_b);
    }
    if (seg.post_ln_enc) {
        auto& p = *seg.post_ln_enc;
        fn(p.w_q); fn(p.b_q);
        fn(p.w_k); fn(p.b_k);
        fn(p.w_v); fn(p.b_v);
        fn(p.w_proj); fn(p.b_proj);
        fn(p.norm1_w); fn(p.norm1_b);
        fn(p.fc1_w); fn(p.fc1_b);
        fn(p.fc2_w); fn(p.fc2_b);
        fn(p.norm2_w); fn(p.norm2_b);
    }
    if (seg.adaln_mlp_stack) {
        auto& a = *seg.adaln_mlp_stack;
        fn(a.cond_in);
        for (auto& l : a.layers) {
            fn(l.ada_w); fn(l.ada_b);
            fn(l.norm_w); fn(l.norm_b);
            fn(l.fc1_w); fn(l.fc1_b);
            fn(l.fc2_w); fn(l.fc2_b);
        }
    }
}

std::mutex g_struct_plan_mu;
std::deque<std::shared_ptr<StructuralGraphPlan>> g_struct_plan_cache;

} // namespace

bool plan_diffusion_2d_segments(ggml_cgraph* cgraph, std::vector<SdGraphSegment>& out) {
    out.clear();
    if (!cgraph) return false;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    if (n_nodes <= 0) return false;

    // For tiny graphs, direct planning is already sub-50us; use structural cache for >= 64 nodes.
    if (n_nodes < 64) {
        return SegmentPlanner(cgraph, n_nodes).plan(out);
    }

    // Build pointer-independent structural signature + leaf table
    std::unordered_map<const ggml_tensor*, int32_t> tensor_ref;
    tensor_ref.reserve(static_cast<size_t>(n_nodes) * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        tensor_ref[ggml_graph_node(cgraph, i)] = static_cast<int32_t>(i);
    }

    std::unordered_map<const void*, int32_t> buf_ids;
    std::vector<uintptr_t> buf_base_addr;
    auto intern_buf = [&](const ggml_tensor* t, int32_t& out_bid, int64_t& out_rel, uint8_t& out_bflags) {
        const ggml_tensor* root = t;
        int g = 0;
        while (root && root->view_src && g++ < 8) root = root->view_src;
        ggml_backend_buffer_t b = root ? root->buffer : nullptr;
        out_bflags = 0u;
        if (b && is_static_weight_buf(b)) out_bflags |= 1u;
        if (b && ggml_backend_buffer_is_host(b)) out_bflags |= 2u;
        if (t->data) out_bflags |= 4u;
        if (!b || !t->data) {
            out_bid = -1;
            out_rel = 0;
            return;
        }
        auto it = buf_ids.find(b);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(t->data);
        if (it == buf_ids.end()) {
            const int32_t id = static_cast<int32_t>(buf_base_addr.size());
            buf_ids[b] = id;
            buf_base_addr.push_back(addr);
            out_bid = id;
            out_rel = 0;
        } else {
            out_bid = it->second;
            out_rel = static_cast<int64_t>(addr) - static_cast<int64_t>(buf_base_addr[static_cast<size_t>(out_bid)]);
        }
    };

    std::vector<const ggml_tensor*> leaf_ptrs;
    std::vector<StructLeafSig> leaf_sigs;
    leaf_ptrs.reserve(256u);
    leaf_sigs.reserve(256u);

    auto intern_tensor = [&](const ggml_tensor* t, auto&& self_ref) -> int32_t {
        if (!t) return -1;
        auto it = tensor_ref.find(t);
        if (it != tensor_ref.end()) return it->second;
        const int32_t lid = static_cast<int32_t>(leaf_ptrs.size());
        const int32_t code = -(lid + 2);
        tensor_ref[t] = code;
        leaf_ptrs.push_back(t);
        leaf_sigs.emplace_back();
        const int32_t vref = (t->view_src && t->view_src != t) ? self_ref(t->view_src, self_ref) : -1;
        StructLeafSig ls;
        ls.op = static_cast<int32_t>(t->op);
        ls.type = static_cast<int32_t>(t->type);
        ls.flags = t->flags;
        for (int d = 0; d < 4; ++d) { ls.ne[d] = t->ne[d]; ls.nb[d] = t->nb[d]; }
        ls.view_src_ref = vref;
        ls.view_offs = t->view_offs;
        intern_buf(t, ls.buf_id, ls.rel_data_off, ls.buf_flags);
        if (t->op == GGML_OP_NONE && t->type == GGML_TYPE_F32 && ggml_nelements(t) == 1 && t->data) {
            float fv = 0.0f;
            if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) {
                ggml_backend_tensor_get(t, &fv, 0, sizeof(float));
            } else {
                std::memcpy(&fv, t->data, sizeof(float));
            }
            std::memcpy(&ls.scalar_f32_bits, &fv, sizeof(uint32_t));
            ls.has_scalar_f32 = 1u;
        }
        leaf_sigs[static_cast<size_t>(lid)] = ls;
        return code;
    };

    std::vector<StructNodeSig> node_sigs(static_cast<size_t>(n_nodes));
    uint64_t h = plan_hash_mix(0x5720C701ULL, static_cast<uint64_t>(n_nodes));
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* nd = ggml_graph_node(cgraph, i);
        auto& ns = node_sigs[static_cast<size_t>(i)];
        ns.op = static_cast<int32_t>(nd->op);
        ns.type = static_cast<int32_t>(nd->type);
        ns.flags = nd->flags;
        for (int d = 0; d < 4; ++d) { ns.ne[d] = nd->ne[d]; ns.nb[d] = nd->nb[d]; }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ns.src_ref[s] = intern_tensor(nd->src[s], intern_tensor);
        }
        ns.view_src_ref = intern_tensor(nd->view_src, intern_tensor);
        ns.view_offs = nd->view_offs;
        intern_buf(nd, ns.buf_id, ns.rel_data_off, ns.buf_flags);
        std::memcpy(ns.op_params, nd->op_params, sizeof(ns.op_params));

        h = plan_hash_mix(h, (static_cast<uint64_t>(static_cast<uint32_t>(ns.op)) << 32) |
                                 (static_cast<uint64_t>(static_cast<uint32_t>(ns.type)) << 16) |
                                 static_cast<uint32_t>(ns.flags & 0xFFFF));
        h = plan_hash_mix(h, static_cast<uint64_t>(ns.ne[0]) ^ (static_cast<uint64_t>(ns.ne[1]) << 17) ^
                                 (static_cast<uint64_t>(ns.ne[2]) << 34) ^ (static_cast<uint64_t>(ns.ne[3]) << 49));
        h = plan_hash_mix(h, static_cast<uint64_t>(static_cast<uint32_t>(ns.src_ref[0])) ^
                                 (static_cast<uint64_t>(static_cast<uint32_t>(ns.src_ref[1])) << 32));
        h = plan_hash_mix(h, static_cast<uint64_t>(ns.rel_data_off) ^ (static_cast<uint64_t>(ns.buf_id) << 48));
        for (size_t w = 0; w + 1u < (GGML_MAX_OP_PARAMS / sizeof(int32_t)); w += 2u) {
            const uint64_t pair = (static_cast<uint64_t>(static_cast<uint32_t>(ns.op_params[w])) << 32) |
                                  static_cast<uint32_t>(ns.op_params[w + 1u]);
            if (pair != 0ULL) h = plan_hash_mix(h, pair ^ (static_cast<uint64_t>(w) << 56));
        }
    }
    h = plan_hash_mix(h, static_cast<uint64_t>(leaf_sigs.size()));
    for (const auto& ls : leaf_sigs) {
        h = plan_hash_mix(h, (static_cast<uint64_t>(ls.buf_flags) << 56) ^
                                 (static_cast<uint64_t>(ls.ne[0]) << 1) ^ (static_cast<uint64_t>(ls.ne[1]) << 19) ^
                                 (static_cast<uint64_t>(ls.scalar_f32_bits) << 33));
    }

    std::shared_ptr<StructuralGraphPlan> hit;
    {
        std::lock_guard<std::mutex> lk(g_struct_plan_mu);
        for (auto it = g_struct_plan_cache.begin(); it != g_struct_plan_cache.end(); ++it) {
            if ((*it)->hash == h && (*it)->nodes == node_sigs && (*it)->leaves == leaf_sigs) {
                hit = *it;
                if (it != g_struct_plan_cache.begin()) {
                    g_struct_plan_cache.erase(it);
                    g_struct_plan_cache.push_front(hit);
                }
                break;
            }
        }
    }

    if (hit) {
        if (!hit->matched) return false;
        out.reserve(hit->tmpl_segs.size());
        size_t ri = 0;
        for (const auto& tseg : hit->tmpl_segs) {
            SdGraphSegment s = tseg;
            if (s.cfg_dit) s.cfg_dit = std::make_shared<SdGraphSegment::CfgDitSpec>(*s.cfg_dit);
            if (s.post_ln_enc) s.post_ln_enc = std::make_shared<SdGraphSegment::PostLnEncSpec>(*s.post_ln_enc);
            if (s.adaln_mlp_stack) {
                s.adaln_mlp_stack = std::make_shared<SdGraphSegment::AdaLnMlpStackSpec>(*s.adaln_mlp_stack);
            }
            visit_segment_tensor_ptrs(s, [&](const ggml_tensor*& p) {
                const int32_t ref = hit->ptr_refs[ri++];
                if (ref == -1) p = nullptr;
                else if (ref >= 0) p = ggml_graph_node(cgraph, ref);
                else p = leaf_ptrs[static_cast<size_t>(-(ref + 2))];
            });
            out.push_back(std::move(s));
        }
        return true;
    }

    const bool ok = SegmentPlanner(cgraph, n_nodes).plan(out);

    // Encode template only if every tensor pointer in `out` resolves cleanly into `tensor_ref`
    auto plan_entry = std::make_shared<StructuralGraphPlan>();
    plan_entry->hash = h;
    plan_entry->nodes = std::move(node_sigs);
    plan_entry->leaves = std::move(leaf_sigs);
    plan_entry->matched = ok;
    bool encodable = true;
    if (ok) {
        plan_entry->tmpl_segs.reserve(out.size());
        for (const auto& seg : out) {
            SdGraphSegment copy = seg;
            if (copy.cfg_dit) copy.cfg_dit = std::make_shared<SdGraphSegment::CfgDitSpec>(*copy.cfg_dit);
            if (copy.post_ln_enc) copy.post_ln_enc = std::make_shared<SdGraphSegment::PostLnEncSpec>(*copy.post_ln_enc);
            if (copy.adaln_mlp_stack) {
                copy.adaln_mlp_stack = std::make_shared<SdGraphSegment::AdaLnMlpStackSpec>(*copy.adaln_mlp_stack);
            }
            visit_segment_tensor_ptrs(copy, [&](const ggml_tensor*& p) {
                if (!p) {
                    plan_entry->ptr_refs.push_back(-1);
                } else {
                    auto it = tensor_ref.find(p);
                    if (it == tensor_ref.end()) {
                        encodable = false;
                        plan_entry->ptr_refs.push_back(-1);
                    } else {
                        plan_entry->ptr_refs.push_back(it->second);
                    }
                }
                p = nullptr;
            });
            if (!encodable) break;
            plan_entry->tmpl_segs.push_back(std::move(copy));
        }
    }
    if (encodable) {
        std::lock_guard<std::mutex> lk(g_struct_plan_mu);
        g_struct_plan_cache.push_front(std::move(plan_entry));
        constexpr size_t kMaxStructuralPlans = 16u;
        while (g_struct_plan_cache.size() > kMaxStructuralPlans) {
            g_struct_plan_cache.pop_back();
        }
    }
    return ok;
}

} // namespace cv84x6::backend::sd_exec
