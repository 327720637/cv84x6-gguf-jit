#include "cv84x6/jit_mtp.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace cv84x6 {

namespace {

inline int32_t op_param_i32(const ggml_tensor* t, int idx) {
    int32_t v = 0;
    std::memcpy(&v, reinterpret_cast<const uint8_t*>(t->op_params) + static_cast<size_t>(idx) * 4u, 4u);
    return v;
}

inline float op_param_f32(const ggml_tensor* t, int idx) {
    float v = 0.0f;
    std::memcpy(&v, reinterpret_cast<const uint8_t*>(t->op_params) + static_cast<size_t>(idx) * 4u, 4u);
    return v;
}

inline void hash_combine(uint64_t& seed, uint64_t v) {
    seed ^= v + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

inline bool is_supported_mtp_weight_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
            return true;
        default:
            return false;
    }
}

const ggml_tensor* unwrap_views(const ggml_tensor* t, bool strip_cont = true) {
    while (t != nullptr) {
        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
            if (!t->src[0]) break;
            t = t->src[0];
        } else if (strip_cont && t->op == GGML_OP_CONT) {
            if (!t->src[0]) break;
            t = t->src[0];
        } else {
            break;
        }
    }
    return t;
}

bool match_linear_mtp(const ggml_tensor* node,
                      const ggml_tensor*& out_w,
                      const ggml_tensor*& out_b,
                      const ggml_tensor*& out_x) {
    out_w = nullptr;
    out_b = nullptr;
    out_x = nullptr;
    if (!node) return false;
    const ggml_tensor* mm = node;
    if (node->op == GGML_OP_ADD && node->src[0] && node->src[1]) {
        const ggml_tensor* a = unwrap_views(node->src[0], false);
        const ggml_tensor* b = unwrap_views(node->src[1], false);
        if (a && a->op == GGML_OP_MUL_MAT && b && b->op == GGML_OP_NONE && b->type == GGML_TYPE_F32) {
            mm = a;
            out_b = b;
        } else if (b && b->op == GGML_OP_MUL_MAT && a && a->op == GGML_OP_NONE && a->type == GGML_TYPE_F32) {
            mm = b;
            out_b = a;
        } else {
            return false;
        }
    }
    if (!mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1]) return false;
    out_w = mm->src[0];
    out_x = mm->src[1];
    return true;
}

bool match_rmsnorm_mul_mtp(const ggml_tensor* node,
                           const ggml_tensor*& out_x,
                           const ggml_tensor*& out_w,
                           float& out_eps) {
    if (!node || node->op != GGML_OP_MUL || !node->src[0] || !node->src[1]) return false;
    const ggml_tensor* rn = nullptr;
    const ggml_tensor* w = nullptr;
    if (node->src[0]->op == GGML_OP_RMS_NORM) {
        rn = node->src[0];
        w = node->src[1];
    } else if (node->src[1]->op == GGML_OP_RMS_NORM) {
        rn = node->src[1];
        w = node->src[0];
    } else {
        return false;
    }
    if (!rn->src[0] || !w || w->type != GGML_TYPE_F32) return false;
    out_x = rn->src[0];
    out_w = w;
    out_eps = op_param_f32(rn, 0);
    return true;
}

bool extract_logits_row_mtp(const ggml_tensor* t,
                            const ggml_tensor* target_logits,
                            uint32_t& out_row) {
    if (!t || !target_logits || t->ne[2] != 1 || t->ne[3] != 1) return false;
    if (t->ne[1] != 1 && t->ne[0] != 1) return false;
    out_row = 0;
    bool got_row = false;
    const ggml_tensor* w = t;
    while (w != nullptr && w != target_logits) {
        if (w->op == GGML_OP_VIEW && w->src[0] != nullptr) {
            const ggml_tensor* base = w->src[0];
            if (!got_row && (base == target_logits || (base->op == GGML_OP_PAD && base->src[0] == target_logits))) {
                const size_t row_stride = static_cast<size_t>(base->nb[1]);
                if (row_stride == 0 || (w->view_offs % row_stride) != 0) return false;
                out_row = static_cast<uint32_t>(w->view_offs / row_stride);
                got_row = true;
            }
            w = base;
        } else if (w->op == GGML_OP_RESHAPE || w->op == GGML_OP_CONT || w->op == GGML_OP_PAD) {
            w = w->src[0];
        } else {
            return false;
        }
    }
    return w == target_logits;
}

// Peel optional d2t scatter:
//   RESHAPE_2D(SET_ROWS(FILL(-INF), RESHAPE_3D(raw_logits), RESHAPE_3D(d2t)))
bool match_d2t_scatter(const ggml_tensor* node,
                       const ggml_tensor*& out_raw_logits,
                       const ggml_tensor*& out_d2t,
                       uint32_t& out_draft_vocab,
                       uint32_t& out_full_vocab) {
    const ggml_tensor* sr = unwrap_views(node, false);
    if (!sr || sr->op != GGML_OP_SET_ROWS || !sr->src[0] || !sr->src[1] || !sr->src[2]) {
        return false;
    }
    const ggml_tensor* fill_n = unwrap_views(sr->src[2], false);
    if (!fill_n || fill_n->op != GGML_OP_FILL) return false;
    const ggml_tensor* raw = unwrap_views(sr->src[0], false);
    const ggml_tensor* d2t = unwrap_views(sr->src[1], false);
    if (!raw || !d2t) return false;
    if (d2t->type != GGML_TYPE_I32 && d2t->type != GGML_TYPE_I64) return false;
    const uint32_t draft_v = static_cast<uint32_t>(d2t->ne[0]);
    const uint32_t full_v = static_cast<uint32_t>(node->ne[0]);
    if (draft_v == 0 || full_v < draft_v || static_cast<uint32_t>(raw->ne[0]) != draft_v) {
        return false;
    }
    out_raw_logits = raw;
    out_d2t = d2t;
    out_draft_vocab = draft_v;
    out_full_vocab = full_v;
    return true;
}

} // namespace

// ============================================================================
// Pure-DAG Structural Matcher for LLM_GRAPH_TYPE_DECODER_MTP
// ============================================================================

bool match_mtp_graph(const ggml_cgraph* cgraph, MatchedMtpGraph& out) {
    out = MatchedMtpGraph{};
    const int n_nodes = cgraph ? ggml_graph_n_nodes(const_cast<ggml_cgraph*>(cgraph)) : 0;
    if (n_nodes < 12) return false;

    // Fast pre-filter: an MTP graph MUST contain CONCAT(dim=0) feeding a linear (eh_proj).
    // Regular LLM/ViT graphs never have this prologue, so non-MTP cgraphs exit in O(N) ns.
    uint32_t prologue_in_h = 0;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
        if (n->op == GGML_OP_CONCAT && op_param_i32(n, 0) == 0 && n->src[0] && n->src[1] &&
            n->src[0]->ne[0] == n->src[1]->ne[0] && n->src[0]->ne[1] == n->src[1]->ne[1]) {
            prologue_in_h = static_cast<uint32_t>(n->src[0]->ne[0]);
            break;
        }
    }
    if (prologue_in_h == 0) return false;

    // Step 1: Locate final logits / post_proj / d2t / shared_head_norm anchor from the tail.
    const ggml_tensor* logits_node = nullptr;
    const ggml_tensor* post_proj_node = nullptr;
    int logits_idx = -1;
    int post_proj_idx = -1;

    // 1a. Check if a d2t scatter sits near the tail (produced from lm_head MUL_MAT)
    for (int i = n_nodes - 1; i >= 0; --i) {
        const ggml_tensor* cand = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
        const ggml_tensor *raw = nullptr, *d2t = nullptr;
        uint32_t dv = 0, fv = 0;
        if (cand->op == GGML_OP_RESHAPE && match_d2t_scatter(cand, raw, d2t, dv, fv)) {
            const ggml_tensor *lw = nullptr, *lb = nullptr, *lx = nullptr;
            if (match_linear_mtp(raw, lw, lb, lx) && is_supported_mtp_weight_type(lw->type)) {
                logits_node = cand;
                logits_idx = i;
                out.has_d2t = true;
                out.d2t_tensor = d2t;
                out.raw_logits_tensor = raw;
                out.draft_vocab_size = dv;
                out.full_vocab_size = fv;
                out.has_lm_head = true;
                out.lm_head_w = lw;
                out.lm_head_b = lb;
                out.logits_tensor = cand;
                out.n_outputs = static_cast<uint32_t>(cand->ne[1]);
                break;
            }
        }
    }

    // 1b. Otherwise look backwards for head linear(s) consuming (optional crop of) shared_head_norm.
    //     Supports both single-head (lm_head only) and dual-head (lm_head + bottleneck post_proj).
    if (!logits_node) {
        struct HeadCand {
            int idx = -1;
            const ggml_tensor* node = nullptr;
            const ggml_tensor* w = nullptr;
            const ggml_tensor* b = nullptr;
            const ggml_tensor* norm_node = nullptr;
            uint32_t out_dim = 0;
        };
        std::vector<HeadCand> head_cands;
        const ggml_tensor* shared_norm_ref = nullptr;
        for (int i = n_nodes - 1; i >= 0; --i) {
            const ggml_tensor* cand = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
            const ggml_tensor *lw = nullptr, *lb = nullptr, *lx = nullptr;
            if (match_linear_mtp(cand, lw, lb, lx) && is_supported_mtp_weight_type(lw->type)) {
                const ggml_tensor* pre_x = unwrap_views(lx, false);
                if (pre_x && pre_x->op == GGML_OP_GET_ROWS && pre_x->src[0] && pre_x->src[1] &&
                    pre_x->src[1]->type == GGML_TYPE_I32) {
                    pre_x = unwrap_views(pre_x->src[0], false);
                }
                const ggml_tensor *rx = nullptr, *rw = nullptr;
                float reps = 0.0f;
                if (match_rmsnorm_mul_mtp(pre_x, rx, rw, reps)) {
                    // Make sure rx is a layer output (ADD or out_scale MUL) rather than e_in/h_in
                    const ggml_tensor* rx_u = unwrap_views(rx, false);
                    if (rx_u && (rx_u->op == GGML_OP_ADD || rx_u->op == GGML_OP_MUL)) {
                        if (shared_norm_ref == nullptr) {
                            shared_norm_ref = pre_x;
                        }
                        if (pre_x == shared_norm_ref) {
                            HeadCand hc;
                            hc.idx = i;
                            hc.node = cand;
                            hc.w = lw;
                            hc.b = lb;
                            hc.norm_node = pre_x;
                            hc.out_dim = static_cast<uint32_t>(lw->ne[1]);
                            head_cands.push_back(hc);
                            if (head_cands.size() >= 2u) break;
                        }
                    }
                }
            }
        }
        if (head_cands.size() == 2u) {
            // Dual-head bottleneck MTP: smaller/backbone-matching linear is post_proj, other is lm_head
            const HeadCand* pp = nullptr;
            const HeadCand* lm = nullptr;
            if (head_cands[0].out_dim == prologue_in_h && head_cands[1].out_dim > prologue_in_h) {
                pp = &head_cands[0];
                lm = &head_cands[1];
            } else if (head_cands[1].out_dim == prologue_in_h && head_cands[0].out_dim > prologue_in_h) {
                pp = &head_cands[1];
                lm = &head_cands[0];
            }
            if (pp && lm) {
                post_proj_node = pp->node;
                post_proj_idx = pp->idx;
                out.post_proj_w = pp->w;
                out.post_proj_b = pp->b;
                logits_node = lm->node;
                logits_idx = lm->idx;
                out.has_lm_head = true;
                out.lm_head_w = lm->w;
                out.lm_head_b = lm->b;
                out.raw_logits_tensor = lm->node;
                out.logits_tensor = lm->node;
                out.draft_vocab_size = lm->out_dim;
                out.full_vocab_size = lm->out_dim;
                out.n_outputs = static_cast<uint32_t>(lm->node->ne[1]);
            }
        } else if (head_cands.size() == 1u) {
            const auto& hc = head_cands[0];
            // Check whether this single head is a bottleneck post_proj (no lm_head expanded) vs lm_head
            const bool is_post_only = (hc.out_dim == prologue_in_h &&
                                       static_cast<uint32_t>(hc.w->ne[0]) != prologue_in_h);
            if (is_post_only) {
                post_proj_node = hc.node;
                post_proj_idx = hc.idx;
                out.post_proj_w = hc.w;
                out.post_proj_b = hc.b;
                out.n_outputs = static_cast<uint32_t>(hc.node->ne[1]);
            } else {
                logits_node = hc.node;
                logits_idx = hc.idx;
                out.has_lm_head = true;
                out.lm_head_w = hc.w;
                out.lm_head_b = hc.b;
                out.raw_logits_tensor = hc.node;
                out.logits_tensor = hc.node;
                out.draft_vocab_size = hc.out_dim;
                out.full_vocab_size = hc.out_dim;
                out.n_outputs = static_cast<uint32_t>(hc.node->ne[1]);
            }
        }
    }

    // Step 2: Walk backwards from lm_head / post_proj (or tail if neither) through optional crop + shared_head_norm.
    const ggml_tensor* cur = nullptr;
    const ggml_tensor* head_anchor = out.has_lm_head ? out.raw_logits_tensor : post_proj_node;
    if (head_anchor) {
        const ggml_tensor *lw = nullptr, *lb = nullptr, *lx = nullptr;
        if (!match_linear_mtp(head_anchor, lw, lb, lx)) return false;
        cur = unwrap_views(lx, false);
        if (cur && cur->op == GGML_OP_GET_ROWS && cur->src[0] && cur->src[1] &&
            cur->src[1]->type == GGML_TYPE_I32) {
            out.inp_out_ids = cur->src[1];
            cur = unwrap_views(cur->src[0], false);
        }
    } else {
        // No lm_head (e.g. embeddings-only MTP catch-up): find the last RMSNorm on a layer output node
        for (int i = n_nodes - 1; i >= 0; --i) {
            const ggml_tensor* cand = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
            const ggml_tensor *rx = nullptr, *rw = nullptr;
            float reps = 0.0f;
            if (match_rmsnorm_mul_mtp(cand, rx, rw, reps)) {
                const ggml_tensor* rx_u = unwrap_views(rx, false);
                if (rx_u && (rx_u->op == GGML_OP_ADD || rx_u->op == GGML_OP_MUL)) {
                    cur = cand;
                    break;
                }
            }
        }
    }

    if (!cur) return false;

    const ggml_tensor* last_layer_out = nullptr;
    {
        const ggml_tensor *rx = nullptr, *rw = nullptr;
        float reps = 1e-6f;
        if (!match_rmsnorm_mul_mtp(cur, rx, rw, reps)) return false;
        out.shared_head_norm_w = rw;
        out.shared_head_norm_eps = reps;
        out.h_nextn_tensor = post_proj_node ? post_proj_node : cur;
        last_layer_out = unwrap_views(rx, false);
    }
    if (!last_layer_out || (last_layer_out->op != GGML_OP_ADD && last_layer_out->op != GGML_OP_MUL)) {
        return false;
    }

    std::unordered_map<const ggml_tensor*, int> node_idx;
    node_idx.reserve(static_cast<size_t>(n_nodes) * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        node_idx[ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i)] = i;
    }

    auto it_last_layer = node_idx.find(last_layer_out);
    if (it_last_layer == node_idx.end()) return false;

    // Step 3: Match the 1+ Transformer layer(s) by invoking the shared pure-DAG LLM matcher
    //         on the prefix slice [0 .. last_layer_idx]!
    MatchedLlmGraph body;
    {
        if (!match_transformer_llm_graph(cgraph, body, it_last_layer->second)) return false;
        if (body.layers.empty() || body.has_hc || body.has_ple || body.has_gated_ple) return false;
        for (const auto& l : body.layers) {
            if (l.is_gdn || (l.is_moe && l.moe.top_k > 8u)) return false;
        }
        out.layers = std::move(body.layers);
        out.crop_before_last_ffn = body.crop_before_last_ffn;
        if (out.inp_out_ids == nullptr && body.inp_out_ids != nullptr) {
            out.inp_out_ids = body.inp_out_ids;
        }
    }

    // Step 4: Match MTP Prologue backwards from body.input_embd:
    //   body.input_embd == eh_proj(CONCAT(enorm?(e_in), hnorm?(h_in), dim=0))
    const ggml_tensor* eh_proj_out = unwrap_views(body.input_embd, false);
    const ggml_tensor* concat_node = nullptr;
    if (!match_linear_mtp(eh_proj_out, out.eh_proj_w, out.eh_proj_b, concat_node)) {
        return false;
    }
    if (!out.eh_proj_w || !is_supported_mtp_weight_type(out.eh_proj_w->type)) {
        return false;
    }
    concat_node = unwrap_views(concat_node, false);
    if (!concat_node || concat_node->op != GGML_OP_CONCAT ||
        op_param_i32(concat_node, 0) != 0 || !concat_node->src[0] || !concat_node->src[1]) {
        return false;
    }

    const ggml_tensor* e_norm_node = unwrap_views(concat_node->src[0], false);
    const ggml_tensor* h_norm_node = unwrap_views(concat_node->src[1], false);
    if (match_rmsnorm_mul_mtp(e_norm_node, out.e_input, out.enorm_w, out.enorm_eps) &&
        match_rmsnorm_mul_mtp(h_norm_node, out.h_input, out.hnorm_w, out.hnorm_eps)) {
        out.has_enorm_hnorm = true;
    } else {
        out.has_enorm_hnorm = false;
        out.enorm_w = nullptr;
        out.hnorm_w = nullptr;
        out.e_input = e_norm_node;
        out.h_input = h_norm_node;
    }

    out.e_input = unwrap_views(out.e_input, false);
    out.h_input = unwrap_views(out.h_input, false);
    if (!out.e_input || !out.h_input ||
        out.e_input->type != GGML_TYPE_F32 || out.h_input->type != GGML_TYPE_F32) {
        return false;
    }

    const uint32_t H_in = static_cast<uint32_t>(out.e_input->ne[0]);
    const uint32_t H_draft = static_cast<uint32_t>(out.eh_proj_w->ne[1]);
    const uint32_t M = static_cast<uint32_t>(out.e_input->ne[1]);
    if (H_in == 0 || (H_in % 64u) != 0 || H_draft == 0 || (H_draft % 64u) != 0 || M == 0) return false;
    if (static_cast<uint32_t>(out.h_input->ne[0]) != H_in ||
        static_cast<uint32_t>(out.h_input->ne[1]) != M) {
        return false;
    }
    if (static_cast<uint32_t>(out.eh_proj_w->ne[0]) != 2u * H_in) {
        return false;
    }
    if (out.has_enorm_hnorm && H_in != H_draft) {
        return false;
    }
    if (out.post_proj_w != nullptr &&
        (static_cast<uint32_t>(out.post_proj_w->ne[0]) != H_draft ||
         static_cast<uint32_t>(out.post_proj_w->ne[1]) != H_in)) {
        return false;
    }

    out.hidden_size = H_draft;
    out.backbone_hidden_size = H_in;
    out.M = M;
    if (!out.has_lm_head && post_proj_node == nullptr) out.n_outputs = M;
    if (out.inp_out_ids && ggml_nelements(out.inp_out_ids) < out.n_outputs) return false;

    // 4a. Check fused GET_ROWS on e_input (tok_embd lookup)
    {
        const ggml_tensor* emb = out.e_input;
        float scale = 1.0f;
        if (emb->op == GGML_OP_SCALE && emb->src[0] && op_param_f32(emb, 1) == 0.0f) {
            scale = op_param_f32(emb, 0);
            emb = unwrap_views(emb->src[0], false);
        }
        if (emb && emb->op == GGML_OP_GET_ROWS && emb->src[0] && emb->src[1] &&
            emb->src[1]->type == GGML_TYPE_I32 &&
            is_supported_mtp_weight_type(emb->src[0]->type)) {
            out.has_fused_e_get_rows = true;
            out.tok_embd_weight = emb->src[0];
            out.tok_embd_ids = emb->src[1];
            out.tok_embd_scale = scale;
        }
    }

    // 4b. Check device-resident GET_ROWS on h_input (h_nextn_dev lookup)
    if (out.h_input->op == GGML_OP_GET_ROWS && out.h_input->src[0] && out.h_input->src[1] &&
        out.h_input->src[0]->type == GGML_TYPE_F32 && out.h_input->src[1]->type == GGML_TYPE_I32) {
        out.has_dev_h_get_rows = true;
        out.h_nextn_src = unwrap_views(out.h_input->src[0], false);
        out.h_rows_ids = out.h_input->src[1];
    }

    // Step 5: Match optional trailing build_h_nextn_dev() SET_ROWS and --backend-sampling tails
    //         (including top_k-only chains emitted by common_speculative_impl_draft_mtp!).
    const int anchor_idx = std::max(logits_idx, (post_proj_idx >= 0) ? post_proj_idx : node_idx[out.h_nextn_tensor]);
    out.last_node_idx = anchor_idx;

    if (out.h_nextn_tensor != nullptr) {
        auto it_hn = node_idx.find(out.h_nextn_tensor);
        if (it_hn != node_idx.end()) {
            for (int i = it_hn->second + 1; i < n_nodes; ++i) {
                const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
                if (n->op == GGML_OP_SET_ROWS && n->src[0] && n->src[1] && n->src[2] &&
                    n->src[1]->type == GGML_TYPE_I64 && n->src[2]->type == GGML_TYPE_F32 &&
                    unwrap_views(n->src[0], true) == out.h_nextn_tensor) {
                    out.h_nextn_write_idx = i;
                    out.h_nextn_dev = unwrap_views(n->src[2], false);
                    out.h_nextn_dev_idxs = n->src[1];
                    break;
                }
            }
        }
    }

    const int tail_start = (logits_idx >= 0 && post_proj_idx >= 0)
                               ? std::min(logits_idx, post_proj_idx)
                               : anchor_idx;
    if (tail_start + 1 < n_nodes) {
        std::unordered_set<const ggml_tensor*> consumed;
        if (logits_node) consumed.insert(logits_node);
        if (post_proj_node) {
            consumed.insert(post_proj_node);
            if (post_proj_node->op == GGML_OP_ADD && post_proj_node->src[0]) {
                consumed.insert(post_proj_node->src[0]);
                if (post_proj_node->src[1]) consumed.insert(post_proj_node->src[1]);
            }
        }
        if (out.h_nextn_dev != nullptr) {
            for (int i = tail_start + 1; i < n_nodes; ++i) {
                const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
                if (n->op == GGML_OP_SET_ROWS && n->src[0] && n->src[1] && n->src[2] &&
                    unwrap_views(n->src[0], true) == out.h_nextn_tensor) {
                    consumed.insert(n);
                }
            }
        }

        if (out.has_lm_head && out.n_outputs > 0 && out.logits_tensor != nullptr) {
            // Pass 1: Match TopK-only chains: GET_ROWS(logits_row, TOP_K(logits_row, k))
            //         (used by llama.cpp common_speculative_impl_draft_mtp!)
            for (int i = tail_start + 1; i < n_nodes; ++i) {
                const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
                if (consumed.count(n)) continue;
                if (n->op == GGML_OP_GET_ROWS && n->type == GGML_TYPE_F32 &&
                    n->src[0] && n->src[1] && n->src[1]->op == GGML_OP_TOP_K &&
                    n->src[1]->src[0]) {
                    const ggml_tensor* tk = n->src[1];
                    uint32_t row0 = 0, row1 = 0;
                    if (extract_logits_row_mtp(n->src[0], out.logits_tensor, row0) &&
                        extract_logits_row_mtp(tk->src[0], out.logits_tensor, row1) &&
                        row0 == row1) {
                        MtpTopKTarget tgt;
                        tgt.row_idx = row0;
                        tgt.k = static_cast<int32_t>(tk->ne[0]);
                        tgt.candidates_tensor = tk;
                        tgt.logits_tensor = n;
                        out.topk_rows.push_back(tgt);
                        consumed.insert(n);
                        consumed.insert(tk);
                    }
                }
            }

            // Pass 2: Match standalone greedy ARGMAX / GET_ROWS(ARGMAX) tails
            for (int i = tail_start + 1; i < n_nodes; ++i) {
                const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
                if (consumed.count(n)) continue;
                if (n->op == GGML_OP_GET_ROWS && n->type == GGML_TYPE_I32 &&
                    n->src[0] && n->src[1] && n->src[1]->op == GGML_OP_ARGMAX) {
                    const ggml_tensor* cand_base = unwrap_views(n->src[0], false);
                    const ggml_tensor* inner_argm = n->src[1];
                    if (cand_base && cand_base->op == GGML_OP_ARGMAX && cand_base->src[0]) {
                        uint32_t row_idx = 0;
                        if (extract_logits_row_mtp(cand_base->src[0], out.logits_tensor, row_idx)) {
                            MatchedLlmGraph::SampledRowTarget tgt;
                            tgt.row_idx = row_idx;
                            tgt.token_tensor = n;
                            tgt.candidates = cand_base;
                            tgt.logits_tensor = unwrap_views(inner_argm->src[0], false);
                            tgt.is_temp0_greedy = true;
                            out.sampled_rows.push_back(tgt);
                            consumed.insert(n);
                            consumed.insert(cand_base);
                            consumed.insert(inner_argm);
                            if (tgt.logits_tensor) consumed.insert(tgt.logits_tensor);
                        }
                    } else if (inner_argm->src[0]) {
                        uint32_t row_idx = 0;
                        if (extract_logits_row_mtp(inner_argm->src[0], out.logits_tensor, row_idx)) {
                            MatchedLlmGraph::SampledRowTarget tgt;
                            tgt.row_idx = row_idx;
                            tgt.token_tensor = n;
                            tgt.candidates = n->src[0];
                            tgt.is_temp0_greedy = false;
                            out.sampled_rows.push_back(tgt);
                            consumed.insert(n);
                            consumed.insert(inner_argm);
                        }
                    }
                }
            }
            for (int i = tail_start + 1; i < n_nodes; ++i) {
                const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
                if (consumed.count(n)) continue;
                if (n->op == GGML_OP_ARGMAX && n->src[0]) {
                    uint32_t row_idx = 0;
                    if (extract_logits_row_mtp(n->src[0], out.logits_tensor, row_idx)) {
                        MatchedLlmGraph::SampledRowTarget tgt;
                        tgt.row_idx = row_idx;
                        tgt.token_tensor = n;
                        tgt.is_temp0_greedy = false;
                        out.sampled_rows.push_back(tgt);
                        consumed.insert(n);
                    }
                }
            }
        }

        // Verify all remaining nodes after tail_start are benign views/reshapes/pads/consumed
        bool all_handled = true;
        for (int i = tail_start + 1; i < n_nodes; ++i) {
            const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
            if (consumed.count(n)) continue;
            if (n->op == GGML_OP_NONE || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE ||
                n->op == GGML_OP_CONT || n->op == GGML_OP_PAD) {
                continue;
            }
            all_handled = false;
            break;
        }
        if (all_handled) {
            out.last_node_idx = n_nodes - 1;
        } else {
            out.topk_rows.clear();
            out.sampled_rows.clear();
            out.has_unhandled_tail = true;
            out.last_node_idx = anchor_idx;
        }
    }

    // Step 6: Compute structural hash for O(1) MTP Plan Cache lookup
    uint64_t h = 0x736f6d6570736575ULL;
    hash_combine(h, static_cast<uint64_t>(out.layers.size()));
    hash_combine(h, out.hidden_size);
    hash_combine(h, out.backbone_hidden_size);
    hash_combine(h, out.has_enorm_hnorm ? 1ULL : 0ULL);
    hash_combine(h, out.enorm_w ? reinterpret_cast<uintptr_t>(out.enorm_w->data) : 0ULL);
    hash_combine(h, out.hnorm_w ? reinterpret_cast<uintptr_t>(out.hnorm_w->data) : 0ULL);
    hash_combine(h, reinterpret_cast<uintptr_t>(out.eh_proj_w->data));
    hash_combine(h, out.eh_proj_b ? reinterpret_cast<uintptr_t>(out.eh_proj_b->data) : 0ULL);
    hash_combine(h, reinterpret_cast<uintptr_t>(out.shared_head_norm_w->data));
    hash_combine(h, out.post_proj_w ? reinterpret_cast<uintptr_t>(out.post_proj_w->data) : 0ULL);
    hash_combine(h, out.post_proj_b ? reinterpret_cast<uintptr_t>(out.post_proj_b->data) : 0ULL);
    hash_combine(h, out.has_lm_head ? reinterpret_cast<uintptr_t>(out.lm_head_w->data) : 0ULL);
    hash_combine(h, (out.has_lm_head && out.lm_head_b) ? reinterpret_cast<uintptr_t>(out.lm_head_b->data) : 0ULL);
    hash_combine(h, out.has_d2t ? reinterpret_cast<uintptr_t>(out.d2t_tensor->data) : 0ULL);
    for (const auto& l : out.layers) {
        hash_combine(h, reinterpret_cast<uintptr_t>(l.attn_norm_w->data));
        hash_combine(h, reinterpret_cast<uintptr_t>(l.wq->data));
        if (l.is_moe) {
            hash_combine(h, body.structural_hash);
        } else {
            hash_combine(h, reinterpret_cast<uintptr_t>(l.w_down->data));
        }
        hash_combine(h, l.k_cache ? reinterpret_cast<uintptr_t>(l.k_cache->data) : 0ULL);
        hash_combine(h, l.v_cache ? reinterpret_cast<uintptr_t>(l.v_cache->data) : 0ULL);
        hash_combine(h, l.kv_shared ? 1ULL : 0ULL);
        hash_combine(h, static_cast<uint64_t>(l.head_dim));
        hash_combine(h, static_cast<uint64_t>(l.ffn_size));
        hash_combine(h, static_cast<uint64_t>(l.ffn_glu_act));
        hash_combine(h, l.attn_post_norm_w ? reinterpret_cast<uintptr_t>(l.attn_post_norm_w->data) : 0ULL);
        hash_combine(h, l.ffn_post_norm_w ? reinterpret_cast<uintptr_t>(l.ffn_post_norm_w->data) : 0ULL);
        hash_combine(h, l.out_scale ? reinterpret_cast<uintptr_t>(l.out_scale->data) : 0ULL);
        hash_combine(h, static_cast<uint64_t>(l.rope.mode));
        hash_combine(h, static_cast<uint64_t>(l.rope.n_dims));
    }
    out.structural_hash = h;
    return true;
}

// ============================================================================
// 4-Core NPU MTP Prologue & Single-Launch Full-Graph JIT
// ============================================================================

MtpNeuronLayout plan_mtp_neuron_layout(uint32_t max_M, uint32_t hidden_size, uint32_t ffn_size,
                                       uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                       bool attn_output_gate) {
    MtpNeuronLayout l;
    l.layer_neuron = plan_neuron_layout(max_M, hidden_size, ffn_size,
                                        n_heads, n_kv_heads, head_dim,
                                        attn_output_gate, 0, 0, 0,
                                        /*allocate_gate_up=*/false);
    uint64_t cur = l.layer_neuron.total_bytes;
    auto alloc_bf16 = [&](uint64_t elems) {
        uint64_t off = cur;
        cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
        return off;
    };
    l.e_in = alloc_bf16(static_cast<uint64_t>(max_M) * hidden_size);
    l.h_in = alloc_bf16(static_cast<uint64_t>(max_M) * hidden_size);
    l.eh_concat = alloc_bf16(static_cast<uint64_t>(max_M) * (2ULL * hidden_size));
    l.total_bytes = cur;
    return l;
}

uint32_t emit_mtp_prologue_4core(MultiCoreCmdBuffer& cmd_buf,
                                 const MtpPrologueConfig& cfg,
                                 uint16_t& msg) {
    const uint32_t in_h = (cfg.in_hidden_size > 0) ? cfg.in_hidden_size : cfg.hidden_size;
    if (cfg.M == 0 || cfg.hidden_size == 0 || (cfg.hidden_size % 64u) != 0 ||
        in_h == 0 || (in_h % 64u) != 0) {
        throw std::invalid_argument("MtpPrologueConfig: M > 0 and hidden sizes must be multiple of 64");
    }

    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };

    if (cfg.emit_start_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }

    uint32_t peak_lmem = 0;

    if (cfg.has_enorm_hnorm) {
        // 1. Fused RMSNorm(e_in) -> eh_concat[:, 0:in_h] (stride 2*in_h, zero separate concat pass!)
        {
            RmsNormConfig rn_e;
            rn_e.M = cfg.M;
            rn_e.hidden = in_h;
            rn_e.eps = cfg.enorm_eps;
            rn_e.tag_input = cfg.tag_act;
            rn_e.offset_input = cfg.offset_e_in;
            rn_e.tag_weight = cfg.tag_weights;
            rn_e.offset_weight = cfg.offset_enorm_w;
            rn_e.tag_output = cfg.tag_act;
            rn_e.offset_output = cfg.offset_eh_concat;
            rn_e.out_row_stride_elems = 2u * in_h;
            rn_e.weight_role = PatchRole::None;
            rn_e.emit_end_barrier = false;
            peak_lmem = std::max(peak_lmem, emit_rmsnorm_4core(cmd_buf, rn_e));
        }

        // 2. Fused RMSNorm(h_in) -> eh_concat[:, in_h:2*in_h] (stride 2*in_h) + 4-core barrier
        {
            RmsNormConfig rn_h;
            rn_h.M = cfg.M;
            rn_h.hidden = in_h;
            rn_h.eps = cfg.hnorm_eps;
            rn_h.tag_input = cfg.tag_act;
            rn_h.offset_input = cfg.offset_h_in;
            rn_h.tag_weight = cfg.tag_weights;
            rn_h.offset_weight = cfg.offset_hnorm_w;
            rn_h.tag_output = cfg.tag_act;
            rn_h.offset_output = cfg.offset_eh_concat + static_cast<uint64_t>(in_h) * 2ULL;
            rn_h.out_row_stride_elems = 2u * in_h;
            rn_h.weight_role = PatchRole::None;
            rn_h.emit_end_barrier = true;
            rn_h.barrier_msg_id = next_msg();
            peak_lmem = std::max(peak_lmem, emit_rmsnorm_4core(cmd_buf, rn_h));
        }
    }

    // 3. eh_proj: [M, 2*in_h] @ [hidden_size, 2*in_h]^T (+ optional bias) -> [M, hidden_size]
    if (cfg.eh_is_bf16) {
        Bf16MatMulConfig bm;
        bm.M = cfg.M;
        bm.K = 2u * in_h;
        bm.N = cfg.hidden_size;
        bm.tag_input = cfg.tag_act;
        bm.offset_input = cfg.offset_eh_concat;
        bm.tag_output = cfg.tag_act;
        bm.offset_output = cfg.offset_hidden_out;
        bm.tag_weight = cfg.tag_weights;
        bm.offset_weight = cfg.offset_eh_w;
        bm.has_bias = cfg.has_eh_bias;
        bm.tag_bias = cfg.tag_weights;
        bm.offset_bias = cfg.offset_eh_b;
        bm.emit_barriers = false;
        peak_lmem = std::max(peak_lmem, emit_bf16_matmul_4core(cmd_buf, bm));
    } else {
        Dq2MatMulConfig mm;
        mm.M = cfg.M;
        mm.K = 2u * in_h;
        mm.N = cfg.hidden_size;
        mm.group_size = cfg.eh_group_size;
        mm.weight_bits = cfg.eh_bits;
        mm.weight_signed = false;
        mm.sym_zp_bf16 = cfg.eh_sym_zp;
        mm.tag_input = cfg.tag_act;
        mm.offset_input = cfg.offset_eh_concat;
        mm.tag_output = cfg.tag_act;
        mm.offset_output = cfg.offset_hidden_out;
        mm.tag_weight = cfg.tag_weights;
        mm.offset_weight = cfg.offset_eh_w;
        mm.tag_scale_zp = cfg.tag_weights;
        mm.offset_scale_zp = cfg.offset_eh_q;
        mm.allow_k_outer_resident_y = true;
        mm.emit_barriers = false;
        auto ti = emit_dq2_matmul_4core(cmd_buf, mm);
        peak_lmem = std::max(peak_lmem, ti.peak_lmem_bytes_per_lane);

        if (cfg.has_eh_bias) {
            cmd_buf.emit_all_cores_barrier(next_msg());
            BiasAddConfig ba;
            ba.M = cfg.M;
            ba.N = cfg.hidden_size;
            ba.tag_input = cfg.tag_act;
            ba.offset_input = cfg.offset_hidden_out;
            ba.tag_bias = cfg.tag_weights;
            ba.offset_bias = cfg.offset_eh_b;
            ba.tag_output = cfg.tag_act;
            ba.offset_output = cfg.offset_hidden_out;
            ba.bias_role = PatchRole::None;
            ba.emit_end_barrier = false;
            peak_lmem = std::max(peak_lmem, emit_bias_add_4core(cmd_buf, ba));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }
    return peak_lmem;
}

MultiCoreCmdBuffer jit_mtp_graph_4core(const MtpGraphConfig& cfg,
                                       uint32_t num_cores,
                                       uint32_t core_start,
                                       std::vector<MultiCoreCmdBuffer>* host_parts) {
    MultiCoreCmdBuffer cmd(num_cores, core_start);
    uint16_t msg = 0x18;
    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };

    uint32_t seq = 0;
    const bool do_c2c_bcast = cfg.c2c_bcast_inputs && !host_parts;
    if (do_c2c_bcast) {
        const uint32_t in_h = cfg.prologue.in_hidden_size ? cfg.prologue.in_hidden_size
                                                          : cfg.prologue.hidden_size;
        const uint32_t row_bytes = cfg.prologue.M * in_h * static_cast<uint32_t>(sizeof(uint16_t));
        if (cfg.prologue.offset_h_in == cfg.prologue.offset_e_in + row_bytes) {
            emit_c2c_broadcast_2chip(cmd, cfg.c2c_rank, cfg.prologue.tag_act,
                                     cfg.prologue.offset_e_in, 2u * row_bytes,
                                     msg, seq, /*skip_start_barrier=*/true);
        } else {
            emit_c2c_broadcast_2chip(cmd, cfg.c2c_rank, cfg.prologue.tag_act,
                                     cfg.prologue.offset_e_in, row_bytes,
                                     msg, seq, /*skip_start_barrier=*/true);
            emit_c2c_broadcast_2chip(cmd, cfg.c2c_rank, cfg.prologue.tag_act,
                                     cfg.prologue.offset_h_in, row_bytes,
                                     msg, seq, /*skip_start_barrier=*/true);
        }
        if (cfg.rope_mask_bytes > 0u) {
            emit_c2c_broadcast_2chip(cmd, cfg.c2c_rank, kTagRopeMask, 0ULL,
                                     cfg.rope_mask_bytes, msg, seq, /*skip_start_barrier=*/true);
        }
    }

    // 1. MTP Prologue -> layer.neuron.hidden
    MtpPrologueConfig pro = cfg.prologue;
    pro.offset_hidden_out = cfg.layer.neuron.hidden;
    pro.emit_start_barrier = !do_c2c_bcast;
    pro.emit_end_barrier = true;
    emit_mtp_prologue_4core(cmd, pro, msg);

    // 2. Core MTP Transformer Layer (Full Attention + SwiGLU FFN)
    TransformerLayerConfig lc = cfg.layer;
    lc.is_gdn = false;
    lc.skip_start_barrier = true;
    lc.fuse_input_res_norm = false;
    lc.skip_end_residual = lc.use_fused_res_norm;

    if ((cfg.reduce_attention || cfg.reduce_ffn) && cfg.is_moe) {
        throw std::invalid_argument("dense projection reduction on routed draft");
    }
    auto reduce = [&] {
        if (host_parts) {
            cmd.finalize();
            host_parts->push_back(std::move(cmd));
            cmd = MultiCoreCmdBuffer(num_cores, core_start);
            msg = 0x18;
            return;
        }
        emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, lc.neuron.proj_tmp, lc.neuron.proj_tmp,
                                     lc.M * lc.hidden_size, msg, seq, /*skip_start_barrier=*/true);
    };
    lc.skip_post_attn_res_norm = cfg.reduce_attention;
    emit_transformer_attn_and_resnorm_4core(cmd, lc, msg);

    if (cfg.reduce_attention || cfg.reduce_ffn) {
        if (cfg.reduce_attention) reduce();
        lc.ffn_starts_with_res_norm = cfg.reduce_attention;
        lc.skip_end_residual = true;
        emit_transformer_ffn_4core(cmd, lc, msg);
        if (cfg.reduce_ffn) reduce();
        lc.skip_end_residual = lc.use_fused_res_norm;
    } else if (cfg.is_moe) {
        // This emitter includes the second residual. Only RMSNorm remains.
        if (cfg.router.M != lc.M || !cfg.experts.fuse_residual_add) {
            throw std::invalid_argument("invalid routed draft layer");
        }
        // Share the prologue, KV writes and attention across catch-up
        // rows. The FFN still uses the same eight-row router and one
        // scratch area. Do not shift scratch or expert weights per row.
        for (uint32_t i = 0; i < lc.M; i += 8) {
            auto r = cfg.router;
            auto e = cfg.experts;
            const uint64_t act = uint64_t(i) * lc.hidden_size * sizeof(uint16_t);
            const uint64_t sel = uint64_t(i) * r.top_k * kEuBytes;
            r.M = std::min<uint32_t>(8, lc.M - i);
            r.offset_input += act;
            r.offset_router_scores += uint64_t(i) * r.n_experts * sizeof(float);
            r.offset_top_idx_eu += sel;
            r.offset_top_w_eu += sel;
            e.offset_norm_x += act;
            e.offset_hidden += act;
            if (e.offset_out != UINT64_MAX) e.offset_out += act;
            emit_moe_routed_rows(cmd, r, e, msg);
        }
    } else {
        // SwiGLU FFN (in-LMEM fused gate+up+SwiGLU when enabled)
        if (lc.use_fused_swiglu) {
            Dq2FusedSwiGluConfig fsg;
            fsg.M = lc.M;
            fsg.K = lc.hidden_size;
            fsg.N = lc.ffn_size;
            fsg.group_size = lc.quant.group_size;
            fsg.gate_bits = lc.quant.gate_bits;
            fsg.up_bits = lc.quant.up_bits;
            fsg.weight_signed = false;
            fsg.gate_sym_zp_bf16 = lc.quant.gate_sym_zp;
            fsg.up_sym_zp_bf16 = lc.quant.up_sym_zp;
            fsg.tag_input = kTagActNeuron;
            fsg.offset_input = lc.neuron.norm;
            fsg.tag_output = kTagActNeuron;
            fsg.offset_output = lc.neuron.swiglu;
            fsg.tag_weight = kTagLayerWeights;
            fsg.tag_scale_zp = kTagLayerWeights;
            fsg.offset_gate_w = lc.weights.gate_w;
            fsg.offset_gate_q = lc.weights.gate_q;
            fsg.offset_up_w = lc.weights.up_w;
            fsg.offset_up_q = lc.weights.up_q;
            fsg.slot_gate = kSlotGateProj;
            fsg.slot_up = kSlotUpProj;
            fsg.emit_barriers = false;
            emit_dq2_fused_swiglu_4core(cmd, fsg);
            cmd.emit_all_cores_barrier(next_msg());
        } else {
            Dq2MatMulConfig mg;
            mg.M = lc.M;
            mg.K = lc.hidden_size;
            mg.N = lc.ffn_size;
            mg.group_size = lc.quant.group_size;
            mg.weight_bits = lc.quant.gate_bits;
            mg.sym_zp_bf16 = lc.quant.gate_sym_zp;
            mg.tag_input = kTagActNeuron;
            mg.offset_input = lc.neuron.norm;
            mg.tag_output = kTagActNeuron;
            mg.offset_output = lc.neuron.gate;
            mg.tag_weight = kTagLayerWeights;
            mg.offset_weight = lc.weights.gate_w;
            mg.tag_scale_zp = kTagLayerWeights;
            mg.offset_scale_zp = lc.weights.gate_q;
            mg.allow_k_outer_resident_y = lc.use_k_outer_resident_y;
            mg.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, mg);

            Dq2MatMulConfig mu = mg;
            mu.weight_bits = lc.quant.up_bits;
            mu.sym_zp_bf16 = lc.quant.up_sym_zp;
            mu.offset_output = lc.neuron.up;
            mu.offset_weight = lc.weights.up_w;
            mu.offset_scale_zp = lc.weights.up_q;
            emit_dq2_matmul_4core(cmd, mu);
            cmd.emit_all_cores_barrier(next_msg());

            SwiGluConfig sg;
            sg.M = lc.M;
            sg.ffn_size = lc.ffn_size;
            sg.tag_gate = kTagActNeuron;
            sg.offset_gate = lc.neuron.gate;
            sg.tag_up = kTagActNeuron;
            sg.offset_up = lc.neuron.up;
            sg.tag_output = kTagActNeuron;
            sg.offset_output = lc.neuron.swiglu;
            sg.emit_end_barrier = true;
            sg.barrier_msg_id = next_msg();
            emit_swiglu_4core(cmd, sg);
        }

        // FFN down_proj: swiglu -> proj_tmp
        {
            Dq2MatMulConfig md;
            md.M = lc.M;
            md.K = lc.ffn_size;
            md.N = lc.hidden_size;
            md.group_size = lc.quant.group_size;
            md.weight_bits = lc.quant.down_bits;
            md.weight_signed = false;
            md.sym_zp_bf16 = lc.quant.down_sym_zp;
            md.tag_input = kTagActNeuron;
            md.offset_input = lc.neuron.swiglu;
            md.tag_output = kTagActNeuron;
            md.offset_output = lc.neuron.proj_tmp;
            md.tag_weight = kTagLayerWeights;
            md.offset_weight = lc.weights.down_w;
            md.tag_scale_zp = kTagLayerWeights;
            md.offset_scale_zp = lc.weights.down_q;
            md.allow_k_outer_resident_y = lc.use_k_outer_resident_y;
            md.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, md);
            cmd.emit_all_cores_barrier(next_msg());
        }
    }

    // 3. Shared Head Norm (fused with ResidualAdd 2 when skip_end_residual!)
    //    Outputs t_h_nextn [M, H] BF16 into lc.neuron.norm!
    if (lc.skip_end_residual && !cfg.is_moe) {
        ResidualRmsNormConfig rrn;
        rrn.M = lc.M;
        rrn.hidden = lc.hidden_size;
        rrn.eps = cfg.shared_head_norm_eps;
        rrn.tag_a = kTagActNeuron;
        rrn.offset_a = lc.neuron.hidden;
        rrn.tag_b = kTagActNeuron;
        rrn.offset_b = lc.neuron.proj_tmp;
        rrn.tag_weight = cfg.tag_head_weights;
        rrn.offset_weight = cfg.offset_shared_head_norm_w;
        rrn.tag_hidden_out = kTagActNeuron;
        rrn.offset_hidden_out = lc.neuron.hidden;
        rrn.tag_norm_out = kTagActNeuron;
        rrn.offset_norm_out = lc.neuron.norm;
        rrn.weight_role = PatchRole::None;
        rrn.emit_end_barrier = true;
        rrn.barrier_msg_id = next_msg();
        emit_residual_rmsnorm_4core(cmd, rrn);
    } else {
        if (!cfg.is_moe) {
            ResidualAddConfig ra;
            ra.M = lc.M;
            ra.hidden = lc.hidden_size;
            ra.tag_a = kTagActNeuron;
            ra.offset_a = lc.neuron.hidden;
            ra.tag_b = kTagActNeuron;
            ra.offset_b = lc.neuron.proj_tmp;
            ra.tag_output = kTagActNeuron;
            ra.offset_output = lc.neuron.hidden;
            ra.emit_end_barrier = true;
            ra.barrier_msg_id = next_msg();
            emit_residual_add_4core(cmd, ra);
        }

        RmsNormConfig rn;
        rn.M = lc.M;
        rn.hidden = lc.hidden_size;
        rn.eps = cfg.shared_head_norm_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = lc.neuron.hidden;
        rn.tag_weight = cfg.tag_head_weights;
        rn.offset_weight = cfg.offset_shared_head_norm_w;
        rn.tag_output = kTagActNeuron;
        rn.offset_output = lc.neuron.norm;
        rn.weight_role = PatchRole::None;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = next_msg();
        emit_rmsnorm_4core(cmd, rn);
    }

    // 4. Optional fused LM Head: lc.neuron.norm [M, H] -> logits [M, lm_head_vocab]
    if (cfg.fuse_lm_head && cfg.lm_head_vocab > 0) {
        if (cfg.lm_head_is_bf16) {
            Bf16MatMulConfig bm;
            bm.M = lc.M;
            bm.K = lc.hidden_size;
            bm.N = cfg.lm_head_vocab;
            bm.tag_input = kTagActNeuron;
            bm.offset_input = lc.neuron.norm;
            bm.tag_output = cfg.tag_logits;
            bm.offset_output = cfg.offset_logits;
            bm.tag_weight = cfg.tag_head_weights;
            bm.offset_weight = cfg.offset_lm_head_w;
            bm.has_bias = cfg.has_lm_head_bias;
            bm.tag_bias = cfg.tag_head_weights;
            bm.offset_bias = cfg.offset_lm_head_b;
            bm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, bm);
        } else {
            Dq2MatMulConfig lm;
            lm.M = lc.M;
            lm.K = lc.hidden_size;
            lm.N = cfg.lm_head_vocab;
            lm.group_size = cfg.lm_head_group_size;
            lm.weight_bits = cfg.lm_head_bits;
            lm.weight_signed = false;
            lm.sym_zp_bf16 = cfg.lm_head_sym_zp;
            lm.tag_input = kTagActNeuron;
            lm.offset_input = lc.neuron.norm;
            lm.tag_output = cfg.tag_logits;
            lm.offset_output = cfg.offset_logits;
            lm.tag_weight = cfg.tag_head_weights;
            lm.offset_weight = cfg.offset_lm_head_w;
            lm.tag_scale_zp = cfg.tag_head_weights;
            lm.offset_scale_zp = cfg.offset_lm_head_q;
            lm.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, lm);

            if (cfg.has_lm_head_bias) {
                cmd.emit_all_cores_barrier(next_msg());
                BiasAddConfig ba;
                ba.M = lc.M;
                ba.N = cfg.lm_head_vocab;
                ba.tag_input = cfg.tag_logits;
                ba.offset_input = cfg.offset_logits;
                ba.tag_bias = cfg.tag_head_weights;
                ba.offset_bias = cfg.offset_lm_head_b;
                ba.tag_output = cfg.tag_logits;
                ba.offset_output = cfg.offset_logits;
                ba.bias_role = PatchRole::None;
                ba.emit_end_barrier = false;
                emit_bias_add_4core(cmd, ba);
            }
        }
        cmd.emit_all_cores_barrier(next_msg());
    }

    cmd.finalize();
    return cmd;
}

// ============================================================================
// Optional d2t Vocab Trim Mapping & CPU Reference Helpers
// ============================================================================

void apply_d2t_scatter_bf16_to_f32(const uint16_t* draft_logits_bf16,
                                   const int32_t* d2t,
                                   uint32_t n_outputs,
                                   uint32_t draft_vocab,
                                   uint32_t full_vocab,
                                   float* out_full_logits_f32) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (uint32_t r = 0; r < n_outputs; ++r) {
        float* dst_row = out_full_logits_f32 + static_cast<size_t>(r) * full_vocab;
        std::fill(dst_row, dst_row + full_vocab, neg_inf);
        const uint16_t* src_row = draft_logits_bf16 + static_cast<size_t>(r) * draft_vocab;
        for (uint32_t i = 0; i < draft_vocab; ++i) {
            const int32_t target_id = d2t[i];
            if (target_id >= 0 && static_cast<uint32_t>(target_id) < full_vocab) {
                dst_row[target_id] = bf16_to_f32(src_row[i]);
            }
        }
    }
}

void map_d2t_token_ids(int32_t* ids, size_t count, const int32_t* d2t, uint32_t draft_vocab) {
    if (!ids || !d2t || draft_vocab == 0) return;
    for (size_t i = 0; i < count; ++i) {
        const int32_t d = ids[i];
        if (d >= 0 && static_cast<uint32_t>(d) < draft_vocab) {
            ids[i] = d2t[d];
        }
    }
}

void cpu_ref_mtp_prologue(const float* e_in, const float* h_in,
                          const float* enorm_w, const float* hnorm_w,
                          const float* eh_proj_w_f32, const float* eh_proj_b_f32,
                          uint32_t M, uint32_t H,
                          float enorm_eps, float hnorm_eps,
                          float* out_hidden) {
    std::vector<float> cat(2u * H, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        const float* er = e_in + static_cast<size_t>(m) * H;
        const float* hr = h_in + static_cast<size_t>(m) * H;

        double sum_e = 0.0;
        double sum_h = 0.0;
        for (uint32_t k = 0; k < H; ++k) {
            sum_e += static_cast<double>(er[k]) * er[k];
            sum_h += static_cast<double>(hr[k]) * hr[k];
        }
        const float inv_e = 1.0f / std::sqrt(static_cast<float>(sum_e / H) + enorm_eps);
        const float inv_h = 1.0f / std::sqrt(static_cast<float>(sum_h / H) + hnorm_eps);
        for (uint32_t k = 0; k < H; ++k) {
            cat[k] = er[k] * inv_e * enorm_w[k];
            cat[H + k] = hr[k] * inv_h * hnorm_w[k];
        }

        float* out_r = out_hidden + static_cast<size_t>(m) * H;
        const size_t K2 = 2u * H;
        for (uint32_t n = 0; n < H; ++n) {
            const float* wr = eh_proj_w_f32 + static_cast<size_t>(n) * K2;
            double acc = eh_proj_b_f32 ? static_cast<double>(eh_proj_b_f32[n]) : 0.0;
            for (size_t k = 0; k < K2; ++k) {
                acc += static_cast<double>(cat[k]) * wr[k];
            }
            out_r[n] = static_cast<float>(acc);
        }
    }
}

} // namespace cv84x6
