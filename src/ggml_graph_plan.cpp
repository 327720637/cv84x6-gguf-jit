#include "cv84x6/ggml_graph_plan.hpp"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace cv84x6 {

namespace {

inline int32_t op_param_i32(const ggml_tensor* t, int idx) {
    return t->op_params[idx];
}

inline float op_param_f32(const ggml_tensor* t, int idx) {
    float v = 0.0f;
    std::memcpy(&v, &t->op_params[idx], sizeof(float));
    return v;
}

// Unwrap transparent view/reshape/permute/transpose/cont wrappers to find semantic producer
const ggml_tensor* strip_views(const ggml_tensor* t, bool strip_cont = true) {
    while (t != nullptr) {
        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
            if (t->src[0] != nullptr) {
                t = t->src[0];
                continue;
            }
            if (t->view_src != nullptr) {
                t = t->view_src;
                continue;
            }
        }
        if (strip_cont && (t->op == GGML_OP_CONT || t->op == GGML_OP_DUP || t->op == GGML_OP_CPY)) {
            if (t->src[0] != nullptr) {
                t = t->src[0];
                continue;
            }
        }
        break;
    }
    return t;
}

const ggml_tensor* unwrap_single_view(const ggml_tensor* t) {
    while (t != nullptr &&
           (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)) {
        t = t->src[0] ? t->src[0] : t->view_src;
    }
    return t;
}

size_t total_view_offset(const ggml_tensor* t) {
    size_t off = 0;
    while (t != nullptr) {
        off += t->view_offs;
        t = t->view_src;
    }
    return off;
}

bool is_leaf_weight(const ggml_tensor* t) {
    if (!t) return false;
    const ggml_tensor* base = strip_views(t, /*strip_cont=*/false);
    return base && base->op == GGML_OP_NONE;
}

bool is_supported_mm_weight_type(ggml_type tp) {
    switch (tp) {
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
            return true;
        default:
            return false;
    }
}

bool is_quantized_mm_weight(const ggml_tensor* w) {
    if (!w) return false;
    switch (w->type) {
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return true;
        default:
            return false;
    }
}

// BF16 row-major [N,K] is already the native layout of the TIU weight
// operand. Binary16 requires two terms and is limited to embeddings.
// MoE expert matrices and vocabulary heads still need DQ2 metadata.
bool is_dense_projection(const ggml_tensor* w, bool native_projection) {
    if (is_quantized_mm_weight(w)) return true;
    return w && (w->type == GGML_TYPE_BF16 ||
           (native_projection && w->type == GGML_TYPE_F16 && w->ne[0] <= 4096)) && ggml_is_matrix(w) &&
           ggml_is_contiguous(w) && w->ne[0] % 16 == 0 && w->ne[1] % 16 == 0;
}

bool is_lm_head_projection(const ggml_tensor* w) {
    if (is_dense_projection(w, true)) return true;
    return w && w->type == GGML_TYPE_F32 && ggml_is_matrix(w) &&
           ggml_is_contiguous(w) && (w->ne[0] % 64) == 0 && w->ne[1] > 0;
}

const ggml_tensor* unwrap_optional_scale(const ggml_tensor* t, float& out_scale) {
    out_scale = 1.0f;
    const ggml_tensor* u = unwrap_single_view(t);
    if (u && u->op == GGML_OP_SCALE && u->src[0] && op_param_f32(u, 1) == 0.0f) {
        const float s = op_param_f32(u, 0);
        if (std::isfinite(s) && s != 0.0f) {
            out_scale = s;
            return u->src[0];
        }
    }
    return t;
}

bool is_attn_gate_projection(const ggml_tensor* w, bool native_projection, bool per_head) {
    if (!per_head) return is_dense_projection(w, native_projection);
    if (is_quantized_mm_weight(w)) return true;
    return w && (w->type == GGML_TYPE_BF16 ||
           (native_projection && w->type == GGML_TYPE_F16 && w->ne[0] <= 4096)) && ggml_is_matrix(w) &&
           ggml_is_contiguous(w) && w->ne[0] % 16 == 0 && w->ne[1] >= 1;
}

bool view_offset_to_producer(const ggml_tensor* t, const ggml_tensor* target, size_t& out_off) {
    size_t off = 0;
    int guard = 0;
    while (t != nullptr && t != target && guard++ < 16) {
        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
            off += t->view_offs;
            t = t->view_src ? t->view_src : t->src[0];
            continue;
        }
        if (t->op == GGML_OP_CONT || t->op == GGML_OP_DUP || t->op == GGML_OP_CPY) {
            t = t->src[0];
            continue;
        }
        return false;
    }
    if (t != target) return false;
    out_off = off;
    return true;
}

void hash_combine(uint64_t& h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
}

// Match MUL(RMS_NORM(x, eps), gamma) or MUL(gamma, RMS_NORM(x, eps))
bool match_rmsnorm_mul(const ggml_tensor* node,
                       const ggml_tensor*& out_x,
                       const ggml_tensor*& out_w,
                       float& out_eps) {
    if (!node || node->op != GGML_OP_MUL) return false;
    const ggml_tensor* a = node->src[0];
    const ggml_tensor* b = node->src[1];
    if (!a || !b) return false;

    const ggml_tensor* rn = nullptr;
    const ggml_tensor* w = nullptr;
    if (a->op == GGML_OP_RMS_NORM && is_leaf_weight(b)) {
        rn = a;
        w = b;
    } else if (b->op == GGML_OP_RMS_NORM && is_leaf_weight(a)) {
        rn = b;
        w = a;
    } else {
        return false;
    }
    if (w->type != GGML_TYPE_F32) return false;
    out_x = rn->src[0];
    out_w = w;
    out_eps = op_param_f32(rn, 0);
    return out_x != nullptr;
}

// Match ADD(MUL(NORM(x, eps), gamma), beta) (LayerNorm with optional beta)
bool match_layernorm_affine(const ggml_tensor* node,
                            const ggml_tensor*& out_x,
                            const ggml_tensor*& out_w,
                            const ggml_tensor*& out_b,
                            float& out_eps) {
    if (!node) return false;
    const ggml_tensor* mul_node = node;
    out_b = nullptr;
    if (node->op == GGML_OP_ADD) {
        if (node->src[0] && node->src[0]->op == GGML_OP_MUL && is_leaf_weight(node->src[1])) {
            mul_node = node->src[0];
            out_b = node->src[1];
        } else if (node->src[1] && node->src[1]->op == GGML_OP_MUL && is_leaf_weight(node->src[0])) {
            mul_node = node->src[1];
            out_b = node->src[0];
        } else {
            return false;
        }
    }
    if (!mul_node || mul_node->op != GGML_OP_MUL) return false;
    const ggml_tensor* ln = nullptr;
    const ggml_tensor* w = nullptr;
    if (mul_node->src[0] && mul_node->src[0]->op == GGML_OP_NORM && is_leaf_weight(mul_node->src[1])) {
        ln = mul_node->src[0];
        w = mul_node->src[1];
    } else if (mul_node->src[1] && mul_node->src[1]->op == GGML_OP_NORM && is_leaf_weight(mul_node->src[0])) {
        ln = mul_node->src[1];
        w = mul_node->src[0];
    } else {
        return false;
    }
    if (w->type != GGML_TYPE_F32) return false;
    if (out_b && out_b->type != GGML_TYPE_F32) return false;
    out_x = ln->src[0];
    out_w = w;
    out_eps = op_param_f32(ln, 0);
    return out_x != nullptr;
}

// Match MUL_MAT(w, x) optionally followed by ADD(..., bias)
bool match_linear(const ggml_tensor* node,
                  const ggml_tensor*& out_w,
                  const ggml_tensor*& out_b,
                  const ggml_tensor*& out_x) {
    if (!node) return false;
    const ggml_tensor* mm = node;
    out_b = nullptr;
    if (node->op == GGML_OP_ADD) {
        if (node->src[0] && node->src[0]->op == GGML_OP_MUL_MAT && is_leaf_weight(node->src[1])) {
            mm = node->src[0];
            out_b = node->src[1];
        } else if (node->src[1] && node->src[1]->op == GGML_OP_MUL_MAT && is_leaf_weight(node->src[0])) {
            mm = node->src[1];
            out_b = node->src[0];
        } else {
            return false;
        }
    }
    if (!mm || mm->op != GGML_OP_MUL_MAT) return false;
    if (!mm->src[0] || !mm->src[1]) return false;
    if (!is_leaf_weight(mm->src[0])) return false;
    if (!is_supported_mm_weight_type(mm->src[0]->type)) return false;
    if (out_b && out_b->type != GGML_TYPE_F32) return false;
    out_w = mm->src[0];
    out_x = mm->src[1];
    return true;
}

void parse_rope_params(const ggml_tensor* rope_node, RopeOpSpec& spec) {
    spec.n_dims = op_param_i32(rope_node, 1);
    spec.mode = op_param_i32(rope_node, 2);
    spec.no_trunc = op_param_i32(rope_node, 3);
    spec.n_ctx_orig = op_param_i32(rope_node, 4);
    spec.freq_base = op_param_f32(rope_node, 5);
    spec.freq_scale = op_param_f32(rope_node, 6);
    spec.ext_factor = op_param_f32(rope_node, 7);
    spec.attn_factor = op_param_f32(rope_node, 8);
    spec.beta_fast = op_param_f32(rope_node, 9);
    spec.beta_slow = op_param_f32(rope_node, 10);
    for (int i = 0; i < 4; ++i) {
        spec.sections[i] = op_param_i32(rope_node, 11 + i);
    }
    spec.pos = rope_node->src[1];
    spec.pos_prune_ids = nullptr;
    const ggml_tensor* pos_u = unwrap_single_view(spec.pos);
    if (pos_u && pos_u->op == GGML_OP_GET_ROWS && pos_u->src[0] && pos_u->src[1] &&
        pos_u->src[1]->type == GGML_TYPE_I32) {
        spec.pos_prune_ids = pos_u->src[1];
        spec.pos = unwrap_single_view(pos_u->src[0]);
    }
    spec.freq_factors = rope_node->src[2];
}

// Follow an optional GET_ROWS(..., out_ids) crop on a tensor
const ggml_tensor* unwrap_optional_crop(const ggml_tensor* t, const ggml_tensor*& out_ids) {
    const ggml_tensor* u = unwrap_single_view(t);
    if (u && u->op == GGML_OP_GET_ROWS && u->src[0] && u->src[1] &&
        u->src[1]->type == GGML_TYPE_I32 && u->src[0]->type == GGML_TYPE_F32) {
        out_ids = u->src[1];
        return u->src[0];
    }
    return t;
}

// The executor gathers whole hidden rows after the last layer. Only move a
// selection across row-wise operations when its input and row order are known.
bool is_f32_matrix(const ggml_tensor* t, int64_t width, int64_t rows) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_matrix(t) && ggml_is_contiguous(t) &&
           t->ne[0] == width && t->ne[1] == rows;
}

bool take_output_rows(const ggml_tensor*& t, const ggml_tensor*& ids, int64_t width, int64_t rows) {
    if (!t || t->op != GGML_OP_GET_ROWS) return true;
    const auto* index = t->src[1];
    if (ids || !index || index->type != GGML_TYPE_I32 || !ggml_is_vector(index) ||
        index->nb[0] != sizeof(int32_t) || !ggml_is_contiguous(index) ||
        !is_f32_matrix(t->src[0], width, rows) || !is_f32_matrix(t, width, index->ne[0])) return false;
    // Preflight reads indices before any graph writes, including the CPU prefix.
    if (index->op == GGML_OP_NONE) {
        if (index->view_src || index->view_offs) return false;
    } else {
        const auto* base = index->src[0];
        if ((index->op != GGML_OP_VIEW && index->op != GGML_OP_RESHAPE) ||
            !base || base->op != GGML_OP_NONE || base != index->view_src || base->type != index->type ||
            index->view_offs % sizeof(int32_t) || index->view_offs > ggml_nbytes(base) ||
            ggml_nbytes(index) > ggml_nbytes(base) - index->view_offs) return false;
    }
    ids = index;
    t = t->src[0];
    return true;
}

// Folding a full contiguous reshape preserves token order. A generic VIEW
// or PERMUTE may instead select a slice or interchange heads and tokens.
const ggml_tensor* unwrap_flatten(const ggml_tensor* t) {
    while (t && t->op == GGML_OP_RESHAPE) {
        const auto* src = t->src[0];
        if (!src || t->view_offs || !ggml_is_contiguous(t) || !ggml_is_contiguous(src) ||
            t->type != src->type || ggml_nelements(t) != ggml_nelements(src)) return nullptr;
        t = src;
    }
    return t;
}

// A shared projection interleaves a query and a gate for every head.
// Both slices must cover the same tokens, including when only one is output.
bool is_query_gate_pair(const ggml_tensor* q, const ggml_tensor* gate,
                        const ggml_tensor* projection, int64_t d, int64_t heads, int64_t rows) {
    if (!is_f32_matrix(projection, 2 * d * heads, rows)) return false;
    auto slice = [&](const ggml_tensor* t, size_t offset) {
        return t && t->op == GGML_OP_VIEW && t->src[0] == projection &&
               t->type == GGML_TYPE_F32 && t->view_offs == offset &&
               t->ne[0] == d && t->ne[1] == heads && t->ne[2] == rows && t->ne[3] == 1 &&
               t->nb[0] == sizeof(float) && t->nb[1] == 2 * d * sizeof(float) &&
               t->nb[2] == projection->nb[1];
    };
    return slice(q, 0) && slice(gate, d * sizeof(float));
}

// Match final logit softcapping: SCALE(TANH(SCALE(x, 1/c)), c)
bool match_logit_softcap(const ggml_tensor* node,
                         const ggml_tensor*& out_x,
                         float& out_cap) {
    const ggml_tensor* sc_out = unwrap_single_view(node);
    if (!sc_out || sc_out->op != GGML_OP_SCALE || !sc_out->src[0] || op_param_f32(sc_out, 1) != 0.0f) {
        return false;
    }
    const float cap = op_param_f32(sc_out, 0);
    if (!(cap > 0.0f) || !std::isfinite(cap)) return false;
    const ggml_tensor* th = unwrap_single_view(sc_out->src[0]);
    if (!th || th->op != GGML_OP_UNARY || ggml_get_unary_op(th) != GGML_UNARY_OP_TANH || !th->src[0]) {
        return false;
    }
    const ggml_tensor* sc_in = unwrap_single_view(th->src[0]);
    if (!sc_in || sc_in->op != GGML_OP_SCALE || !sc_in->src[0] || op_param_f32(sc_in, 1) != 0.0f) {
        return false;
    }
    const float inv_cap = op_param_f32(sc_in, 0);
    if (std::fabs(inv_cap * cap - 1.0f) > 1e-4f) return false;
    out_x = unwrap_single_view(sc_in->src[0]);
    out_cap = cap;
    return out_x != nullptr;
}

bool is_gated_ple_weight(const ggml_tensor* w) {
    if (!w || !is_supported_mm_weight_type(w->type)) return false;
    if (is_quantized_mm_weight(w)) return true;
    return ggml_is_matrix(w) && ggml_is_contiguous(w) && w->ne[0] % 16 == 0 && w->ne[1] % 16 == 0;
}

// Match Gated Per-Layer Residual Input block:
//   ADD(pe_in, RMSNorm(MUL_MAT(w_proj, MUL(ACT(MUL_MAT(w_gate, pe_in)), slice_of(ple_root))), post_norm_w))
bool match_gated_ple_block(const ggml_tensor* cand_ple,
                           const ggml_tensor* cand_pe_in,
                           const ggml_tensor*& out_w_gate,
                           const ggml_tensor*& out_w_proj,
                           const ggml_tensor*& out_post_norm_w,
                           float& out_post_norm_eps,
                           GluAct& out_act,
                           const ggml_tensor*& out_ple_root,
                           uint32_t& out_slice_idx,
                           const ggml_tensor*& out_slice_crop_ids) {
    const ggml_tensor* proj_node = nullptr;
    const ggml_tensor* pn_w = nullptr;
    float pn_eps = 1e-6f;
    if (!match_rmsnorm_mul(unwrap_single_view(cand_ple), proj_node, pn_w, pn_eps)) return false;

    const ggml_tensor *w_proj = nullptr, *b_proj = nullptr, *mul_node = nullptr;
    if (!match_linear(unwrap_single_view(proj_node), w_proj, b_proj, mul_node)) return false;
    if (b_proj != nullptr || !is_gated_ple_weight(w_proj)) return false;

    const ggml_tensor* m = unwrap_single_view(mul_node);
    if (!m || m->op != GGML_OP_MUL || !m->src[0] || !m->src[1]) return false;

    auto try_mul_order = [&](const ggml_tensor* act_cand, const ggml_tensor* inp_cand) -> bool {
        const ggml_tensor* a = unwrap_single_view(act_cand);
        if (!a || a->op != GGML_OP_UNARY || !a->src[0]) return false;
        GluAct gact = GluAct::GeluTanh;
        const auto uop = ggml_get_unary_op(a);
        if (uop == GGML_UNARY_OP_GELU) gact = GluAct::GeluTanh;
        else if (uop == GGML_UNARY_OP_GELU_ERF) gact = GluAct::GeluErf;
        else if (uop == GGML_UNARY_OP_SILU) gact = GluAct::Silu;
        else return false;

        const ggml_tensor *w_gate = nullptr, *b_gate = nullptr, *x_gate = nullptr;
        if (!match_linear(unwrap_single_view(a->src[0]), w_gate, b_gate, x_gate)) return false;
        if (b_gate != nullptr || !is_gated_ple_weight(w_gate)) return false;
        if (unwrap_single_view(x_gate) != unwrap_single_view(cand_pe_in)) return false;
        if (w_gate->ne[1] != w_proj->ne[0]) return false;

        // inp_cand is VIEW_2D(ple_root, slice_idx) optionally wrapped in GET_ROWS(..., crop/prune_ids)
        const ggml_tensor* slice_crop = nullptr;
        const ggml_tensor* slice_v = unwrap_optional_crop(inp_cand, slice_crop);
        if (!slice_v || slice_v->op != GGML_OP_VIEW || !slice_v->src[0]) return false;
        const ggml_tensor* root = slice_v->src[0];
        if (root->nb[2] == 0 || (slice_v->view_offs % root->nb[2]) != 0) return false;
        const uint32_t sidx = static_cast<uint32_t>(slice_v->view_offs / root->nb[2]);
        if (static_cast<int64_t>(sidx) >= root->ne[2]) return false;

        out_w_gate = w_gate;
        out_w_proj = w_proj;
        out_post_norm_w = pn_w;
        out_post_norm_eps = pn_eps;
        out_act = gact;
        out_ple_root = root;
        out_slice_idx = sidx;
        out_slice_crop_ids = slice_crop;
        return true;
    };

    return try_mul_order(m->src[0], m->src[1]) || try_mul_order(m->src[1], m->src[0]);
}

// Match Gated Per-Layer Residual Input prologue:
//   ple_root = PERMUTE(ADD(RMSNorm(RESHAPE(MUL_MAT(w_model_proj, input_embd))) * [SCALE(w_norm, s)],
//                          RESHAPE([SCALE(]GET_ROWS(w_tok_embd, ids)[, tok_s)])))
bool match_gated_ple_prologue(const ggml_tensor* ple_root,
                              const ggml_tensor* input_embd,
                              uint32_t n_layers,
                              uint32_t ple_dim,
                              const ggml_tensor*& out_tok_embd_w,
                              const ggml_tensor*& out_tok_embd_ids,
                              float& out_tok_embd_scale,
                              const ggml_tensor*& out_model_proj_w,
                              const ggml_tensor*& out_proj_norm_w,
                              float& out_proj_norm_eps,
                              float& out_proj_norm_scale) {
    const ggml_tensor* add_n = unwrap_single_view(ple_root);
    if (!add_n || add_n->op != GGML_OP_ADD || !add_n->src[0] || !add_n->src[1]) return false;

    auto try_order = [&](const ggml_tensor* proj_side, const ggml_tensor* tok_side) -> bool {
        // 1. proj_side: MUL(RMS_NORM(RESHAPE(MUL_MAT(w_mp, input_embd))), [SCALE(]w_pn[, s)])
        const ggml_tensor* pmul = unwrap_single_view(proj_side);
        if (!pmul || pmul->op != GGML_OP_MUL || !pmul->src[0] || !pmul->src[1]) return false;
        const ggml_tensor* rn = nullptr;
        const ggml_tensor* wn_node = nullptr;
        if (pmul->src[0]->op == GGML_OP_RMS_NORM) {
            rn = pmul->src[0];
            wn_node = pmul->src[1];
        } else if (pmul->src[1]->op == GGML_OP_RMS_NORM) {
            rn = pmul->src[1];
            wn_node = pmul->src[0];
        } else {
            return false;
        }
        float pn_scale = 1.0f;
        const ggml_tensor* wn_u = unwrap_single_view(wn_node);
        if (wn_u && wn_u->op == GGML_OP_SCALE && wn_u->src[0] && op_param_f32(wn_u, 1) == 0.0f) {
            pn_scale = op_param_f32(wn_u, 0);
            wn_u = unwrap_single_view(wn_u->src[0]);
        }
        if (!wn_u || !is_leaf_weight(wn_u) || wn_u->type != GGML_TYPE_F32 ||
            static_cast<uint32_t>(wn_u->ne[0]) != ple_dim) {
            return false;
        }
        const float pn_eps = op_param_f32(rn, 0);
        const ggml_tensor *w_mp = nullptr, *b_mp = nullptr, *x_mp = nullptr;
        if (!match_linear(unwrap_single_view(rn->src[0]), w_mp, b_mp, x_mp)) return false;
        if (b_mp != nullptr || !is_gated_ple_weight(w_mp)) return false;
        if (unwrap_single_view(x_mp) != unwrap_single_view(input_embd)) return false;
        if (static_cast<uint32_t>(w_mp->ne[1]) != n_layers * ple_dim) return false;

        // 2. tok_side: [SCALE]* RESHAPE([SCALE]* GET_ROWS(w_tok, ids))
        const ggml_tensor* tcur = unwrap_single_view(tok_side);
        float tok_scale = 1.0f;
        while (tcur && tcur->op == GGML_OP_SCALE && tcur->src[0] && op_param_f32(tcur, 1) == 0.0f) {
            tok_scale *= op_param_f32(tcur, 0);
            tcur = unwrap_single_view(tcur->src[0]);
        }
        if (!tcur || tcur->op != GGML_OP_GET_ROWS || !tcur->src[0] || !tcur->src[1] ||
            tcur->src[1]->type != GGML_TYPE_I32 || !is_supported_mm_weight_type(tcur->src[0]->type)) {
            return false;
        }
        if (static_cast<uint32_t>(tcur->src[0]->ne[0]) != n_layers * ple_dim) return false;

        out_tok_embd_w = tcur->src[0];
        out_tok_embd_ids = tcur->src[1];
        out_tok_embd_scale = tok_scale;
        out_model_proj_w = w_mp;
        out_proj_norm_w = wn_u;
        out_proj_norm_eps = pn_eps;
        out_proj_norm_scale = pn_scale;
        return true;
    };

    return try_order(add_n->src[0], add_n->src[1]) || try_order(add_n->src[1], add_n->src[0]);
}

// Match GLU FFN (SwiGLU / GEGLU / GEGLU_ERF) ending at `ffn_out`:
//   down = MUL_MAT(w_down, GLU(gate, up, op)) or MUL_MAT(w_down, MUL(ACT(gate), up))
bool match_glu_ffn(const ggml_tensor* ffn_out,
                   const ggml_tensor* expected_inp,
                   const ggml_tensor*& out_w_up,
                   const ggml_tensor*& out_w_gate,
                   const ggml_tensor*& out_w_down,
                   uint32_t& out_ffn_size,
                   GluAct& out_glu_act,
                   bool native_projection = false) {
    const ggml_tensor* w_down = nullptr;
    const ggml_tensor* b_down = nullptr;
    const ggml_tensor* down_in = nullptr;
    if (!match_linear(ffn_out, w_down, b_down, down_in)) return false;
    if (b_down != nullptr) return false; // FFN down bias not fused yet

    const ggml_tensor* act = unwrap_single_view(down_in);
    if (!act) return false;

    const ggml_tensor* gate_node = nullptr;
    const ggml_tensor* up_node = nullptr;
    out_glu_act = GluAct::Silu;
    if (act->op == GGML_OP_GLU && act->src[0] && act->src[1]) {
        const auto gop = ggml_get_glu_op(act);
        if (gop == GGML_GLU_OP_SWIGLU) out_glu_act = GluAct::Silu;
        else if (gop == GGML_GLU_OP_GEGLU) out_glu_act = GluAct::GeluTanh;
        else if (gop == GGML_GLU_OP_GEGLU_ERF) out_glu_act = GluAct::GeluErf;
        else return false;
        int32_t swapped = op_param_i32(act, 1);
        gate_node = swapped ? act->src[1] : act->src[0];
        up_node = swapped ? act->src[0] : act->src[1];
    } else if (act->op == GGML_OP_MUL && act->src[0] && act->src[1]) {
        auto match_unary_glu = [&](const ggml_tensor* gcand, const ggml_tensor* ucand) -> bool {
            if (!gcand || !gcand->src[0]) return false;
            if (gcand->op == GGML_OP_SQR) {
                const ggml_tensor* inner = unwrap_single_view(gcand->src[0]);
                if (inner && inner->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(inner) == GGML_UNARY_OP_RELU && inner->src[0]) {
                    out_glu_act = GluAct::ReluSqr;
                    gate_node = inner->src[0];
                    up_node = ucand;
                    return true;
                }
                return false;
            }
            if (gcand->op != GGML_OP_UNARY) return false;
            const auto uop = ggml_get_unary_op(gcand);
            if (uop == GGML_UNARY_OP_SILU) out_glu_act = GluAct::Silu;
            else if (uop == GGML_UNARY_OP_GELU) out_glu_act = GluAct::GeluTanh;
            else if (uop == GGML_UNARY_OP_GELU_ERF) out_glu_act = GluAct::GeluErf;
            else return false;
            gate_node = gcand->src[0];
            up_node = ucand;
            return true;
        };
        if (!match_unary_glu(act->src[0], act->src[1]) &&
            !match_unary_glu(act->src[1], act->src[0])) {
            return false;
        }
    } else {
        return false;
    }

    const ggml_tensor *w_gate = nullptr, *b_gate = nullptr, *x_gate = nullptr;
    const ggml_tensor *w_up = nullptr, *b_up = nullptr, *x_up = nullptr;
    if (!match_linear(unwrap_single_view(gate_node), w_gate, b_gate, x_gate)) return false;
    if (!match_linear(unwrap_single_view(up_node), w_up, b_up, x_up)) return false;
    if (b_gate != nullptr || b_up != nullptr) return false;
    if (unwrap_single_view(x_gate) != unwrap_single_view(expected_inp)) return false;
    if (unwrap_single_view(x_up) != unwrap_single_view(expected_inp)) return false;
    if (!is_dense_projection(w_gate, native_projection) || !is_dense_projection(w_up, native_projection) ||
        !is_dense_projection(w_down, native_projection)) {
        return false;
    }
    if (w_gate->ne[1] != w_up->ne[1] || w_down->ne[0] != w_gate->ne[1]) return false;

    out_w_up = w_up;
    out_w_gate = w_gate;
    out_w_down = w_down;
    out_ffn_size = static_cast<uint32_t>(w_gate->ne[1]);
    return true;
}

bool match_swiglu_ffn(const ggml_tensor* ffn_out,
                      const ggml_tensor* expected_inp,
                      const ggml_tensor*& out_w_up,
                      const ggml_tensor*& out_w_gate,
                      const ggml_tensor*& out_w_down,
                      uint32_t& out_ffn_size,
                      bool native_projection = false) {
    GluAct act = GluAct::Silu;
    return match_glu_ffn(ffn_out, expected_inp, out_w_up, out_w_gate, out_w_down,
                         out_ffn_size, act, native_projection) &&
           act == GluAct::Silu;
}

// Helper: trace a leaf of an ADD tree collecting views of a single 3D `experts` tensor
bool collect_moe_expert_views(const ggml_tensor* node,
                              const ggml_tensor*& experts_3d,
                              uint32_t& count) {
    if (!node) return false;
    if (node->op == GGML_OP_ADD && node->src[0] && node->src[1]) {
        return collect_moe_expert_views(node->src[0], experts_3d, count) &&
               collect_moe_expert_views(node->src[1], experts_3d, count);
    }
    const ggml_tensor* u = (node->op == GGML_OP_CONT && node->src[0]) ? node->src[0] : node;
    if (u->op == GGML_OP_VIEW && u->src[0]) {
        const ggml_tensor* base = u->src[0];
        if (!experts_3d) {
            experts_3d = base;
        } else if (experts_3d != base) {
            return false;
        }
        count++;
        return true;
    }
    return false;
}

// Helper: match optional Gated or Ungated Shared Expert FFN consuming `expected_inp`
bool match_shared_expert_branch(const ggml_tensor* node,
                                const ggml_tensor* expected_inp,
                                const ggml_tensor*& out_w_up,
                                const ggml_tensor*& out_w_gate,
                                const ggml_tensor*& out_w_down,
                                const ggml_tensor*& out_w_gate_inp,
                                uint32_t& out_ffn_shexp) {
    out_w_gate_inp = nullptr;
    const ggml_tensor* u = unwrap_single_view(node);
    if (!u) return false;

    // 1. Gated shared expert: MUL(shexp_ffn, SIGMOID(lin)) or MUL(shexp_ffn, DIV(SILU(lin), lin))
    if (u->op == GGML_OP_MUL && u->src[0] && u->src[1]) {
        auto try_gated = [&](const ggml_tensor* ffn_cand, const ggml_tensor* gate_cand) -> bool {
            const ggml_tensor* g = unwrap_single_view(gate_cand);
            const ggml_tensor* gate_lin = nullptr;
            if (g && g->op == GGML_OP_UNARY && ggml_get_unary_op(g) == GGML_UNARY_OP_SIGMOID) {
                gate_lin = g->src[0];
            } else if (g && g->op == GGML_OP_DIV && g->src[0] && g->src[1]) {
                // Qwen1.5/2-MoE style: silu(x) / x == sigmoid(x)
                const ggml_tensor* num = unwrap_single_view(g->src[0]);
                const ggml_tensor* den = unwrap_single_view(g->src[1]);
                if (num && num->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(num) == GGML_UNARY_OP_SILU &&
                    unwrap_single_view(num->src[0]) == den) {
                    gate_lin = den;
                }
            }
            if (!gate_lin) return false;
            const ggml_tensor *wg = nullptr, *bg = nullptr, *xg = nullptr;
            if (!match_linear(unwrap_single_view(gate_lin), wg, bg, xg)) return false;
            if (bg || (wg->type != GGML_TYPE_F32 && wg->type != GGML_TYPE_BF16) ||
                wg->ne[1] != 1 || wg->ne[2] != 1 || wg->ne[3] != 1 ||
                wg->ne[0] != expected_inp->ne[0] || !ggml_is_contiguous(wg)) return false;
            if (unwrap_single_view(xg) != unwrap_single_view(expected_inp)) return false;
            if (!match_swiglu_ffn(unwrap_single_view(ffn_cand), expected_inp,
                                  out_w_up, out_w_gate, out_w_down, out_ffn_shexp)) {
                return false;
            }
            out_w_gate_inp = wg;
            return true;
        };
        if (try_gated(u->src[0], u->src[1]) || try_gated(u->src[1], u->src[0])) {
            return true;
        }
    }

    // 2. Ungated shared expert (DeepSeek-V2/V3 style)
    return match_swiglu_ffn(u, expected_inp, out_w_up, out_w_gate, out_w_down, out_ffn_shexp);
}

// Pure topological matcher for GGML Sparse MoE FFN (+ optional Shared Expert)
// Handles standard Sparse MoE, Hybrid GDN+MoE, and Parallel Dense+MoE dual branches,
// separate or merged gate_up_exps, SwiGLU / GEGLU / GEGLU_ERF, Softmax / Sigmoid / SoftmaxWeight routing,
// optional bias/renorm/scale, and optional independent router RMSNorm+scale input.
bool match_moe_ffn(const ggml_tensor* ffn_out,
                   const ggml_tensor* expected_inp,
                   MatchedMoeFfn& out,
                   const ggml_tensor* router_res_inp = nullptr) {
    out = MatchedMoeFfn{};
    if (!ffn_out || !expected_inp) return false;

    // 1. Check optional Shared Expert ADD at output: ADD(moe_out, shexp_out)
    const ggml_tensor* moe_node = unwrap_single_view(ffn_out);
    if (moe_node && moe_node->op == GGML_OP_ADD && moe_node->src[0] && moe_node->src[1]) {
        const ggml_tensor *su = nullptr, *sg = nullptr, *sd = nullptr, *sgi = nullptr;
        uint32_t sffn = 0;
        if (match_shared_expert_branch(moe_node->src[1], expected_inp, su, sg, sd, sgi, sffn)) {
            out.has_shared_expert = true;
            out.shexp_up_w = su;
            out.shexp_gate_w = sg;
            out.shexp_down_w = sd;
            out.shexp_gate_inp_w = sgi;
            out.ffn_shexp_size = sffn;
            moe_node = unwrap_single_view(moe_node->src[0]);
        } else if (match_shared_expert_branch(moe_node->src[0], expected_inp, su, sg, sd, sgi, sffn)) {
            out.has_shared_expert = true;
            out.shexp_up_w = su;
            out.shexp_gate_w = sg;
            out.shexp_down_w = sd;
            out.shexp_gate_inp_w = sgi;
            out.ffn_shexp_size = sffn;
            moe_node = unwrap_single_view(moe_node->src[1]);
        }
    }

    // 2. Collect expert aggregation ADD tree -> single 3D `experts` tensor [hidden, top_k, M]
    const ggml_tensor* experts_3d = nullptr;
    uint32_t view_cnt = 0;
    if (!collect_moe_expert_views(moe_node, experts_3d, view_cnt) || !experts_3d || view_cnt == 0) {
        return false;
    }
    if (static_cast<uint32_t>(experts_3d->ne[1]) != view_cnt) return false;
    out.top_k = view_cnt;

    // 3. Weighted multiply: experts_3d = MUL([ADD_ID(]down_out[, down_exps_b, sel_ids)], weights)
    if (experts_3d->op != GGML_OP_MUL || !experts_3d->src[0] || !experts_3d->src[1]) return false;
    auto unwrap_down_node = [](const ggml_tensor* cand, const ggml_tensor*& out_mm,
                               const ggml_tensor*& out_bias) -> bool {
        if (!cand) return false;
        if (cand->op == GGML_OP_MUL_MAT_ID) {
            out_mm = cand;
            out_bias = nullptr;
            return true;
        }
        if (cand->op == GGML_OP_ADD_ID && cand->src[0] && cand->src[1] && cand->src[2] &&
            cand->src[0]->op == GGML_OP_MUL_MAT_ID && is_leaf_weight(cand->src[1]) &&
            cand->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(cand->src[1]) &&
            cand->src[2] == cand->src[0]->src[2]) {
            out_mm = cand->src[0];
            out_bias = cand->src[1];
            return true;
        }
        return false;
    };
    const ggml_tensor* down_node = nullptr;
    const ggml_tensor* down_bias = nullptr;
    const ggml_tensor* weights_node = nullptr;
    if (unwrap_down_node(experts_3d->src[0], down_node, down_bias)) {
        weights_node = experts_3d->src[1];
    } else if (unwrap_down_node(experts_3d->src[1], down_node, down_bias)) {
        weights_node = experts_3d->src[0];
    } else {
        return false;
    }

    // 4. Down projection: MUL_MAT_ID(down_exps_w, act, selected_experts[, down_exps_scale])
    if (!down_node->src[0] || !down_node->src[1] || !down_node->src[2] || down_node->src[4] != nullptr) return false;
    const ggml_tensor* down_w = down_node->src[0];
    const ggml_tensor* act = unwrap_single_view(down_node->src[1]);
    const ggml_tensor* sel_ids = down_node->src[2];
    if (!is_leaf_weight(down_w) || !is_quantized_mm_weight(down_w) || down_w->ne[2] < 2) return false;
    if (down_bias != nullptr) {
        if (down_bias->ne[0] != down_w->ne[1] || down_bias->ne[1] != down_w->ne[2] ||
            down_bias->ne[2] != 1 || down_bias->ne[3] != 1) {
            return false;
        }
        out.down_exps_b = down_bias;
    }
    if (down_node->src[3] != nullptr) {
        const ggml_tensor* ds = down_node->src[3];
        if (!is_leaf_weight(ds) || ds->type != GGML_TYPE_F32 ||
            !(ggml_is_scalar(ds) || (ggml_is_vector(ds) && ds->ne[0] == down_w->ne[2]))) {
            return false;
        }
        out.down_exps_scale = ds;
    }
    out.down_exps_w = down_w;
    out.n_experts = static_cast<uint32_t>(down_w->ne[2]);
    if (out.top_k > out.n_experts) return false;

    // 5. GLU activation: SWIGLU / SWIGLU_OAI / GEGLU / GEGLU_ERF (either GGML_OP_GLU or MUL(UNARY(gate), up))
    const ggml_tensor* gate_node = nullptr;
    const ggml_tensor* up_node = nullptr;
    if (act && act->op == GGML_OP_GLU && act->src[0] && act->src[1]) {
        const auto gop = ggml_get_glu_op(act);
        if (gop == GGML_GLU_OP_SWIGLU) {
            out.glu_act = GluAct::Silu;
        } else if (gop == GGML_GLU_OP_SWIGLU_OAI) {
            out.glu_act = GluAct::SwigluOai;
            out.glu_alpha = op_param_f32(act, 2);
            out.glu_limit = op_param_f32(act, 3);
            if (!std::isfinite(out.glu_alpha) || !std::isfinite(out.glu_limit) || out.glu_limit <= 0.0f) {
                return false;
            }
        } else if (gop == GGML_GLU_OP_GEGLU) {
            out.glu_act = GluAct::GeluTanh;
        } else if (gop == GGML_GLU_OP_GEGLU_ERF) {
            out.glu_act = GluAct::GeluErf;
        } else {
            return false;
        }
        int32_t swapped = op_param_i32(act, 1);
        gate_node = swapped ? act->src[1] : act->src[0];
        up_node = swapped ? act->src[0] : act->src[1];
    } else if (act && act->op == GGML_OP_MUL && act->src[0] && act->src[1]) {
        auto match_u = [&](const ggml_tensor* u, GluAct& ga) -> bool {
            if (!u || u->op != GGML_OP_UNARY || !u->src[0]) return false;
            const auto uop = ggml_get_unary_op(u);
            if (uop == GGML_UNARY_OP_SILU) { ga = GluAct::Silu; return true; }
            if (uop == GGML_UNARY_OP_GELU) { ga = GluAct::GeluTanh; return true; }
            if (uop == GGML_UNARY_OP_GELU_ERF) { ga = GluAct::GeluErf; return true; }
            return false;
        };
        if (match_u(act->src[0], out.glu_act)) {
            gate_node = act->src[0]->src[0];
            up_node = act->src[1];
        } else if (match_u(act->src[1], out.glu_act)) {
            gate_node = act->src[1]->src[0];
            up_node = act->src[0];
        } else {
            return false;
        }
    } else {
        return false;
    }

    // 6. Gate & Up projections (either separate MUL_MAT_ID or views of one merged gate_up MUL_MAT_ID,
    //    each with optional GGML_OP_ADD_ID per-expert bias)
    auto unwrap_mm_id_bias = [&](const ggml_tensor* cand, const ggml_tensor*& out_mm,
                                 const ggml_tensor*& out_b) -> bool {
        const ggml_tensor* u = unwrap_single_view(cand);
        if (!u) return false;
        if (u->op == GGML_OP_MUL_MAT_ID) {
            out_mm = u;
            out_b = nullptr;
            return true;
        }
        if (u->op == GGML_OP_ADD_ID && u->src[0] && u->src[1] && u->src[2] &&
            u->src[0]->op == GGML_OP_MUL_MAT_ID && is_leaf_weight(u->src[1]) &&
            u->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(u->src[1]) &&
            u->src[2] == sel_ids) {
            out_mm = u->src[0];
            out_b = u->src[1];
            return true;
        }
        return false;
    };
    const ggml_tensor* g_mm = nullptr;
    const ggml_tensor* u_mm = nullptr;
    const ggml_tensor* g_bias = nullptr;
    const ggml_tensor* u_bias = nullptr;
    if (!unwrap_mm_id_bias(gate_node, g_mm, g_bias) || !unwrap_mm_id_bias(up_node, u_mm, u_bias)) {
        return false;
    }
    if (g_mm->src[3] != nullptr || g_mm->src[4] != nullptr ||
        u_mm->src[3] != nullptr || u_mm->src[4] != nullptr) {
        return false;
    }
    if (g_mm == u_mm) {
        // Merged gate_up_exps [hidden, 2 * ffn_exp, n_experts]
        const ggml_tensor* gu_w = g_mm->src[0];
        if (!is_leaf_weight(gu_w) || !is_quantized_mm_weight(gu_w)) return false;
        if (gu_w->ne[2] != down_w->ne[2] || (gu_w->ne[1] % 2) != 0 || gu_w->ne[1] / 2 != down_w->ne[0]) {
            return false;
        }
        if (strip_views(g_mm->src[1], /*strip_cont=*/true) != unwrap_single_view(expected_inp)) return false;
        if (g_mm->src[2] != sel_ids) return false;
        if (g_bias != u_bias) return false;
        if (g_bias != nullptr) {
            if (g_bias->ne[0] != gu_w->ne[1] || g_bias->ne[1] != gu_w->ne[2] ||
                g_bias->ne[2] != 1 || g_bias->ne[3] != 1) {
                return false;
            }
            out.gate_up_exps_b = g_bias;
        }
        out.gate_up_exps_w = gu_w;
        out.ffn_exp_size = static_cast<uint32_t>(gu_w->ne[1] / 2);
    } else {
        const ggml_tensor* gw = g_mm->src[0];
        const ggml_tensor* uw = u_mm->src[0];
        if (!is_leaf_weight(gw) || !is_leaf_weight(uw) ||
            !is_quantized_mm_weight(gw) || !is_quantized_mm_weight(uw)) {
            return false;
        }
        if (gw->ne[2] != down_w->ne[2] || uw->ne[2] != down_w->ne[2]) return false;
        if (gw->ne[1] != uw->ne[1] || gw->ne[1] != down_w->ne[0]) return false;
        if (strip_views(g_mm->src[1], /*strip_cont=*/true) != unwrap_single_view(expected_inp)) return false;
        if (strip_views(u_mm->src[1], /*strip_cont=*/true) != unwrap_single_view(expected_inp)) return false;
        if (g_mm->src[2] != sel_ids || u_mm->src[2] != sel_ids) return false;
        if (g_bias != nullptr) {
            if (g_bias->ne[0] != gw->ne[1] || g_bias->ne[1] != gw->ne[2] ||
                g_bias->ne[2] != 1 || g_bias->ne[3] != 1) {
                return false;
            }
            out.gate_exps_b = g_bias;
        }
        if (u_bias != nullptr) {
            if (u_bias->ne[0] != uw->ne[1] || u_bias->ne[1] != uw->ne[2] ||
                u_bias->ne[2] != 1 || u_bias->ne[3] != 1) {
                return false;
            }
            out.up_exps_b = u_bias;
        }
        out.gate_exps_w = gw;
        out.up_exps_w = uw;
        out.ffn_exp_size = static_cast<uint32_t>(gw->ne[1]);
    }

    // 7. Trace routing weights backwards: [SCALE] -> [DIV(w, CLAMP/SCALE(SUM_ROWS(w)))] -> [SOFT_MAX] -> GET_ROWS(probs, sel_ids)
    const ggml_tensor* wcur = unwrap_single_view(weights_node);
    if (!wcur) return false;

    if (wcur->op == GGML_OP_SCALE && wcur->src[0]) {
        out.weights_scale = op_param_f32(wcur, 0);
        wcur = unwrap_single_view(wcur->src[0]);
    }
    if (wcur && wcur->op == GGML_OP_DIV && wcur->src[0] && wcur->src[1]) {
        const ggml_tensor* num = unwrap_single_view(wcur->src[0]);
        const ggml_tensor* den = unwrap_single_view(wcur->src[1]);
        const ggml_tensor* sum_node = nullptr;
        if (den && den->op == GGML_OP_CLAMP && den->src[0]) {
            out.clamp_min = op_param_f32(den, 0);
            sum_node = unwrap_single_view(den->src[0]);
        } else if (den && den->op == GGML_OP_SCALE && den->src[0]) {
            out.norm_eps = op_param_f32(den, 1);
            sum_node = unwrap_single_view(den->src[0]);
        } else if (den && den->op == GGML_OP_SUM_ROWS) {
            sum_node = den;
        }
        if (!sum_node || sum_node->op != GGML_OP_SUM_ROWS || unwrap_single_view(sum_node->src[0]) != num) {
            return false;
        }
        out.normalize_weights = true;
        wcur = num;
    }

    bool post_topk_softmax = false;
    if (wcur && wcur->op == GGML_OP_SOFT_MAX && wcur->src[0]) {
        post_topk_softmax = true;
        wcur = unwrap_single_view(wcur->src[0]);
    }

    if (!wcur || wcur->op != GGML_OP_GET_ROWS || !wcur->src[0] || !wcur->src[1]) return false;
    if (wcur->src[1] != sel_ids) return false;

    const ggml_tensor* probs_node = unwrap_single_view(wcur->src[0]);
    if (!probs_node) return false;

    // 8. Verify sel_ids comes from ARGSORT(DESC) or TOP_K on selection_probs
    const ggml_tensor* sel_op = unwrap_single_view(sel_ids);
    const ggml_tensor* sel_probs = nullptr;
    if (sel_op && sel_op->op == GGML_OP_ARGSORT && sel_op->src[0] &&
        op_param_i32(sel_op, 0) == static_cast<int32_t>(GGML_SORT_ORDER_DESC)) {
        sel_probs = unwrap_single_view(sel_op->src[0]);
    } else if (sel_op && sel_op->op == GGML_OP_TOP_K && sel_op->src[0]) {
        sel_probs = unwrap_single_view(sel_op->src[0]);
    } else {
        return false;
    }

    // Optional exp_probs_b: selection_probs = ADD(probs_node, exp_probs_b)
    //                    or ADD(logits_node, exp_probs_b) when bias is in logit space
    bool pending_logit_bias = false;
    const ggml_tensor* logit_bias_base = nullptr;
    if (sel_probs != probs_node) {
        if (sel_probs && sel_probs->op == GGML_OP_ADD && sel_probs->src[0] && sel_probs->src[1]) {
            if (unwrap_single_view(sel_probs->src[0]) == probs_node && is_leaf_weight(sel_probs->src[1])) {
                out.exp_probs_b = sel_probs->src[1];
            } else if (unwrap_single_view(sel_probs->src[1]) == probs_node && is_leaf_weight(sel_probs->src[0])) {
                out.exp_probs_b = sel_probs->src[0];
            } else if (is_leaf_weight(sel_probs->src[1])) {
                out.exp_probs_b = sel_probs->src[1];
                logit_bias_base = unwrap_single_view(sel_probs->src[0]);
                pending_logit_bias = true;
            } else if (is_leaf_weight(sel_probs->src[0])) {
                out.exp_probs_b = sel_probs->src[0];
                logit_bias_base = unwrap_single_view(sel_probs->src[1]);
                pending_logit_bias = true;
            } else {
                return false;
            }
        } else {
            return false;
        }
    }

    // 9. Gating function: SOFT_MAX / SIGMOID / raw logits (for SoftmaxWeight)
    const ggml_tensor* logits_node = nullptr;
    if (post_topk_softmax) {
        out.gating_func = MoeGatingFunc::SoftmaxWeight;
        logits_node = probs_node;
    } else if (probs_node->op == GGML_OP_SOFT_MAX && probs_node->src[0]) {
        out.gating_func = MoeGatingFunc::Softmax;
        logits_node = unwrap_single_view(probs_node->src[0]);
    } else if (probs_node->op == GGML_OP_UNARY &&
               ggml_get_unary_op(probs_node) == GGML_UNARY_OP_SIGMOID &&
               probs_node->src[0]) {
        out.gating_func = MoeGatingFunc::Sigmoid;
        logits_node = unwrap_single_view(probs_node->src[0]);
    } else {
        return false;
    }
    if (pending_logit_bias) {
        if (logit_bias_base != logits_node) return false;
        out.router_bias_on_logits = true;
    }

    // 10. Router linear: MUL_MAT(gate_inp_w, expected_inp OR scaled RMSNorm(router_res_inp)) [+ optional gate_inp_b]
    const ggml_tensor *wg_inp = nullptr, *bg_inp = nullptr, *xg_inp = nullptr;
    if (!match_linear(logits_node, wg_inp, bg_inp, xg_inp)) return false;
    if (bg_inp != nullptr) {
        if (!is_leaf_weight(bg_inp) || bg_inp->type != GGML_TYPE_F32 || !ggml_is_contiguous(bg_inp) ||
            static_cast<uint32_t>(bg_inp->ne[0]) != out.n_experts ||
            bg_inp->ne[1] != 1 || bg_inp->ne[2] != 1 || bg_inp->ne[3] != 1) {
            return false;
        }
        out.gate_inp_b = bg_inp;
    }
    const ggml_tensor* xgu = unwrap_single_view(xg_inp);
    if (xgu != unwrap_single_view(expected_inp)) {
        // Optional independent router pre-norm: MUL([SCALE(]RMS_NORM(router_res_inp, eps)[, s)], w)
        // or SCALE(RMS_NORM(router_res_inp, eps), s) or plain RMS_NORM(router_res_inp, eps)
        bool router_norm_ok = false;
        if (router_res_inp != nullptr && xgu != nullptr) {
            const ggml_tensor* rcur = xgu;
            const ggml_tensor* r_w = nullptr;
            float r_scale = 1.0f;
            if (rcur->op == GGML_OP_MUL && rcur->src[0] && rcur->src[1]) {
                if (is_leaf_weight(rcur->src[1]) && rcur->src[1]->type == GGML_TYPE_F32) {
                    r_w = rcur->src[1];
                    rcur = unwrap_single_view(rcur->src[0]);
                } else if (is_leaf_weight(rcur->src[0]) && rcur->src[0]->type == GGML_TYPE_F32) {
                    r_w = rcur->src[0];
                    rcur = unwrap_single_view(rcur->src[1]);
                }
            }
            if (rcur && rcur->op == GGML_OP_SCALE && rcur->src[0] && op_param_f32(rcur, 1) == 0.0f) {
                r_scale = op_param_f32(rcur, 0);
                rcur = unwrap_single_view(rcur->src[0]);
            }
            if (rcur && rcur->op == GGML_OP_RMS_NORM && rcur->src[0] &&
                unwrap_single_view(rcur->src[0]) == unwrap_single_view(router_res_inp)) {
                out.has_router_pre_norm = true;
                out.router_pre_norm_w = r_w;
                out.router_pre_norm_eps = op_param_f32(rcur, 0);
                out.router_in_scale = r_scale;
                router_norm_ok = true;
            }
        }
        if (!router_norm_ok) return false;
    }
    if (static_cast<uint32_t>(wg_inp->ne[1]) != out.n_experts) return false;
    out.gate_inp_w = wg_inp;

    return true;
}

// Pure topological matcher for Parallel Dense + Sparse MoE Dual-Branch FFN acting on the same residual `cand_res`:
//   [combined_post_norm(] ADD([dense_post_norm(]DenseGLU([dense_pre_norm(]cand_res[)])[)],
//                              [moe_post_norm(]SparseMoE([moe_pre_norm(]cand_res[)], router)[)]) [)]
bool match_parallel_dense_moe_ffn(const ggml_tensor* cand_ffn,
                                  const ggml_tensor* cand_res,
                                  const ggml_cgraph* cgraph,
                                  int lim_idx,
                                  MatchedParallelDenseMoe& out,
                                  bool native_projection = false) {
    out = MatchedParallelDenseMoe{};
    if (!cand_ffn || !cand_res || !cgraph || lim_idx <= 0) return false;

    const ggml_tensor* add_node = unwrap_single_view(cand_ffn);
    {
        const ggml_tensor *cx = nullptr, *cw = nullptr;
        float ceps = 1e-6f;
        if (match_rmsnorm_mul(add_node, cx, cw, ceps)) {
            out.combined_post_norm_w = cw;
            out.combined_post_norm_eps = ceps;
            add_node = unwrap_single_view(cx);
        }
    }
    if (!add_node || add_node->op != GGML_OP_ADD || !add_node->src[0] || !add_node->src[1]) {
        return false;
    }

    // Collect all RMSNorm(cand_res, w) nodes in cgraph before lim_idx
    std::vector<std::tuple<const ggml_tensor*, const ggml_tensor*, float>> res_norms;
    for (int k = lim_idx - 1; k >= 0; --k) {
        const ggml_tensor* nk = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), k);
        const ggml_tensor *rx = nullptr, *rw = nullptr;
        float reps = 1e-6f;
        if (match_rmsnorm_mul(nk, rx, rw, reps) &&
            unwrap_single_view(rx) == unwrap_single_view(cand_res)) {
            res_norms.emplace_back(nk, rw, reps);
        }
    }
    if (res_norms.empty()) return false;

    auto try_pair = [&](const ggml_tensor* dense_cand, const ggml_tensor* moe_cand) -> bool {
        // Unwrap optional post-norm on each branch
        const ggml_tensor* d_core = unwrap_single_view(dense_cand);
        const ggml_tensor* d_pn_w = nullptr;
        float d_pn_eps = 1e-6f;
        {
            const ggml_tensor *px = nullptr, *pw = nullptr;
            float peps = 1e-6f;
            if (match_rmsnorm_mul(d_core, px, pw, peps)) {
                d_core = unwrap_single_view(px);
                d_pn_w = pw;
                d_pn_eps = peps;
            }
        }

        const ggml_tensor* m_core = unwrap_single_view(moe_cand);
        const ggml_tensor* m_pn_w = nullptr;
        float m_pn_eps = 1e-6f;
        {
            const ggml_tensor *px = nullptr, *pw = nullptr;
            float peps = 1e-6f;
            if (match_rmsnorm_mul(m_core, px, pw, peps)) {
                m_core = unwrap_single_view(px);
                m_pn_w = pw;
                m_pn_eps = peps;
            }
        }

        // Match Dense GLU branch against any RMSNorm(cand_res)
        bool dense_ok = false;
        const ggml_tensor *du = nullptr, *dg = nullptr, *dd = nullptr;
        const ggml_tensor* d_pre_w = nullptr;
        float d_pre_eps = 1e-6f;
        GluAct d_act = GluAct::Silu;
        uint32_t d_ffn = 0;
        for (const auto& [rn_node, rn_w, rn_eps] : res_norms) {
            if (match_glu_ffn(d_core, rn_node, du, dg, dd, d_ffn, d_act, native_projection)) {
                dense_ok = true;
                d_pre_w = rn_w;
                d_pre_eps = rn_eps;
                break;
            }
        }
        if (!dense_ok) return false;

        // Match Sparse MoE branch against any RMSNorm(cand_res)
        bool moe_ok = false;
        MatchedMoeFfn moe;
        const ggml_tensor* m_pre_w = nullptr;
        float m_pre_eps = 1e-6f;
        for (const auto& [rn_node, rn_w, rn_eps] : res_norms) {
            if (match_moe_ffn(m_core, rn_node, moe, cand_res)) {
                if (moe.has_shared_expert) continue; // Separate dual branch already matched as dense_cand
                moe_ok = true;
                m_pre_w = rn_w;
                m_pre_eps = rn_eps;
                break;
            }
        }
        if (!moe_ok) return false;

        out.active = true;
        out.dense_pre_norm_w = d_pre_w;
        out.dense_pre_norm_eps = d_pre_eps;
        out.dense_up_w = du;
        out.dense_gate_w = dg;
        out.dense_down_w = dd;
        out.dense_glu_act = d_act;
        out.dense_ffn_size = d_ffn;
        out.dense_post_norm_w = d_pn_w;
        out.dense_post_norm_eps = d_pn_eps;

        out.moe_pre_norm_w = m_pre_w;
        out.moe_pre_norm_eps = m_pre_eps;
        out.moe = moe;
        out.moe_post_norm_w = m_pn_w;
        out.moe_post_norm_eps = m_pn_eps;
        return true;
    };

    return try_pair(add_node->src[0], add_node->src[1]) ||
           try_pair(add_node->src[1], add_node->src[0]);
}

// Helper: unwrap optional GGML_OP_PAD around a node
const ggml_tensor* unwrap_optional_pad(const ggml_tensor* t) {
    t = unwrap_single_view(t);
    while (t && t->op == GGML_OP_PAD && t->src[0]) {
        t = unwrap_single_view(t->src[0]);
    }
    return t;
}

// Match Hyper-Connections pre-mixer (both fused GGML_OP_DSV4_HC_PRE and decomposed mean-of-gated-streams):
//   xn   = MUL(RMS_NORM(res_hc, eps), w_norm)
//   lo   = SILU(SCALE(MUL_MAT(w_down or w_down_inject, xn), 1/hc))
//   gate = MUL_MAT(w_up, lo)
//   out  = DSV4_HC_PRE(xn, gate, 1/hc)  OR  SCALE(ADD(...ADD(view0, view1)...), 1/hc)
bool match_hc_mix(const ggml_tensor* mix_out,
                  const ggml_tensor* inject_node, // nullptr for head_mix
                  MatchedHcMix& out,
                  const ggml_tensor*& out_res_hc) {
    out = MatchedHcMix{};
    const ggml_tensor* n = unwrap_single_view(mix_out);
    if (!n) return false;

    const ggml_tensor* xn_node = nullptr;
    const ggml_tensor* gate_node = nullptr;
    uint32_t hc_mult = 0;

    if (n->op == GGML_OP_DSV4_HC_PRE && n->src[0] && n->src[1] && op_param_i32(n, 1) != 0) {
        xn_node = unwrap_single_view(n->src[0]);
        gate_node = unwrap_single_view(n->src[1]);
        hc_mult = static_cast<uint32_t>(n->src[0]->ne[1]);
    } else if (n->op == GGML_OP_SCALE && n->src[0]) {
        // Decomposed form: SCALE(ADD(ADD(...), slice_{hc-1}), 1/hc) where slices come from MUL(xn, SIGMOID(gate))
        const ggml_tensor* acc = unwrap_single_view(n->src[0]);
        const ggml_tensor* gated = nullptr;
        uint32_t count = 1u;
        while (acc && acc->op == GGML_OP_ADD && acc->src[0] && acc->src[1]) {
            const ggml_tensor* s = strip_views(acc->src[1], /*strip_cont=*/true);
            if (!gated) gated = s;
            else if (gated != s) return false;
            acc = unwrap_single_view(acc->src[0]);
            ++count;
        }
        const ggml_tensor* s0 = strip_views(acc, /*strip_cont=*/true);
        if (!s0 || (gated && gated != s0) || count < 2u) return false;
        gated = s0;
        if (gated->op != GGML_OP_MUL || !gated->src[0] || !gated->src[1]) return false;
        const ggml_tensor* sig = nullptr;
        const ggml_tensor* x_cand = nullptr;
        if (gated->src[0]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(gated->src[0]) == GGML_UNARY_OP_SIGMOID) {
            sig = gated->src[0];
            x_cand = gated->src[1];
        } else if (gated->src[1]->op == GGML_OP_UNARY &&
                   ggml_get_unary_op(gated->src[1]) == GGML_UNARY_OP_SIGMOID) {
            sig = gated->src[1];
            x_cand = gated->src[0];
        } else {
            return false;
        }
        xn_node = unwrap_single_view(x_cand);
        gate_node = unwrap_single_view(sig->src[0]);
        hc_mult = count;
    } else {
        return false;
    }

    if (!xn_node || !gate_node || hc_mult < 2u) return false;

    // 1. Match xn_node = MUL(RMS_NORM(res_hc, eps), w_norm)
    const ggml_tensor* res_hc = nullptr;
    const ggml_tensor* w_norm = nullptr;
    float eps = 1e-6f;
    if (!match_rmsnorm_mul(xn_node, res_hc, w_norm, eps)) return false;
    if (!w_norm || static_cast<uint32_t>(w_norm->ne[1]) != hc_mult) return false;

    // 2. Match gate_node = MUL_MAT(w_up, SILU(lo))
    const ggml_tensor *w_up = nullptr, *b_up = nullptr, *silu_lo = nullptr;
    if (!match_linear(gate_node, w_up, b_up, silu_lo) || b_up != nullptr) return false;
    if (!is_quantized_mm_weight(w_up)) return false;
    silu_lo = unwrap_single_view(silu_lo);
    if (!silu_lo || silu_lo->op != GGML_OP_UNARY ||
        ggml_get_unary_op(silu_lo) != GGML_UNARY_OP_SILU || !silu_lo->src[0]) {
        return false;
    }

    // 3. Match lo = VIEW(SCALE(MUL_MAT(w_down_inject, xn), 1/hc)) OR SCALE(MUL_MAT(w_down, xn), 1/hc)
    const ggml_tensor* lo_scaled = unwrap_single_view(silu_lo->src[0]);
    if (!lo_scaled || lo_scaled->op != GGML_OP_SCALE || !lo_scaled->src[0]) return false;
    const ggml_tensor *w_di = nullptr, *b_di = nullptr, *x_di = nullptr;
    if (!match_linear(lo_scaled->src[0], w_di, b_di, x_di) || b_di != nullptr) return false;
    if (!is_quantized_mm_weight(w_di)) return false;
    if (unwrap_single_view(x_di) != xn_node) return false;

    const uint32_t hc_lr = static_cast<uint32_t>(w_up->ne[0]);
    if (static_cast<uint32_t>(w_di->ne[1]) == hc_lr + hc_mult) {
        out.w_down_inject = w_di;
        if (inject_node) {
            const ggml_tensor* inj_u = unwrap_single_view(inject_node);
            if (inj_u != lo_scaled) return false;
        }
    } else if (static_cast<uint32_t>(w_di->ne[1]) == hc_lr) {
        out.w_down = w_di;
        if (inject_node) {
            const ggml_tensor* inj_sc = unwrap_single_view(inject_node);
            if (!inj_sc || inj_sc->op != GGML_OP_SCALE || !inj_sc->src[0]) return false;
            const ggml_tensor *w_inj = nullptr, *b_inj = nullptr, *x_inj = nullptr;
            if (!match_linear(inj_sc->src[0], w_inj, b_inj, x_inj) || b_inj != nullptr) return false;
            if (!is_quantized_mm_weight(w_inj) || unwrap_single_view(x_inj) != xn_node) return false;
            if (static_cast<uint32_t>(w_inj->ne[1]) != hc_mult) return false;
            out.w_inject = w_inj;
        }
    } else {
        return false;
    }

    out.active = true;
    out.w_norm = w_norm;
    out.w_up = w_up;
    out.rms_eps = eps;
    out.hc_mult = hc_mult;
    out.hc_low_rank = hc_lr;
    out_res_hc = unwrap_single_view(res_hc);
    return true;
}

// Match Hyper-Connections post-combiner (both fused GGML_OP_DSV4_HC_POST and decomposed ADD(res, MUL(REPEAT(blk), w))):
// Returns block_out, residual res_hc, and raw pre-sigmoid inject tensor!
bool match_hc_combine(const ggml_tensor* node,
                      const ggml_tensor*& out_block_out,
                      const ggml_tensor*& out_res_hc,
                      const ggml_tensor*& out_inject) {
    const ggml_tensor* n = unwrap_single_view(node);
    if (!n) return false;

    const ggml_tensor* w_node = nullptr;
    if (n->op == GGML_OP_DSV4_HC_POST && n->src[0] && n->src[1] && n->src[2] && n->src[3] == nullptr) {
        out_block_out = n->src[0];
        out_res_hc = n->src[1];
        w_node = unwrap_single_view(n->src[2]);
    } else if (n->op == GGML_OP_ADD && n->src[0] && n->src[1]) {
        const ggml_tensor* mul_n = nullptr;
        const ggml_tensor* res_n = nullptr;
        if (n->src[1]->op == GGML_OP_MUL) {
            res_n = n->src[0];
            mul_n = n->src[1];
        } else if (n->src[0]->op == GGML_OP_MUL) {
            res_n = n->src[1];
            mul_n = n->src[0];
        } else {
            return false;
        }
        if (!mul_n->src[0] || !mul_n->src[1]) return false;
        const ggml_tensor* rep_n = nullptr;
        if (mul_n->src[0]->op == GGML_OP_REPEAT) {
            rep_n = mul_n->src[0];
            w_node = unwrap_single_view(mul_n->src[1]);
        } else if (mul_n->src[1]->op == GGML_OP_REPEAT) {
            rep_n = mul_n->src[1];
            w_node = unwrap_single_view(mul_n->src[0]);
        } else {
            return false;
        }
        out_block_out = unwrap_single_view(rep_n->src[0]);
        out_res_hc = res_n;
    } else {
        return false;
    }

    // w_node = SCALE(SIGMOID(inject), 2.0)
    if (!w_node || w_node->op != GGML_OP_SCALE || !w_node->src[0]) return false;
    if (std::fabs(op_param_f32(w_node, 0) - 2.0f) > 1e-4f) return false;
    const ggml_tensor* sig = unwrap_single_view(w_node->src[0]);
    if (!sig || sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || !sig->src[0]) {
        return false;
    }
    out_inject = sig->src[0];
    return out_block_out != nullptr && out_res_hc != nullptr && out_inject != nullptr;
}

// Match QSA Compressed Indexer attached to a Full Attention node's sel / sel_rows!
bool match_qsa_indexer(const ggml_tensor* fa_node,
                       const ggml_tensor* norm_inp,
                       const std::unordered_map<const ggml_tensor*, const ggml_tensor*>& cache_set_rows,
                       const std::unordered_map<const ggml_tensor*, const ggml_tensor*>& idx_scatter_rows,
                       MatchedQsaIndexer& out) {
    out = MatchedQsaIndexer{};
    if (!fa_node) return false;

    const ggml_tensor* top_k_node = nullptr;
    const ggml_tensor* score_node = nullptr;
    const ggml_tensor* pool_idxs = nullptr;
    const ggml_tensor* tail_idxs = nullptr;

    // Path A: fused_kv_rows (src[5] = custom "ggml_internal_top_k_rows"(top_k, score, pool_idxs, tail_idxs))
    const ggml_tensor* sr = unwrap_single_view(fa_node->src[5]);
    if (sr && sr->op == GGML_OP_CUSTOM && sr->src[0] && sr->src[1] && sr->src[2] && sr->src[3]) {
        top_k_node = unwrap_single_view(sr->src[0]);
        score_node = unwrap_single_view(sr->src[1]);
        pool_idxs = sr->src[2];
        tail_idxs = sr->src[3];
    }

    // Path B: fused_top_k_mask (src[3] -> GGML_OP_TOP_K_MASK(keep, top_k, score, pool_idxs, tail_idxs))
#if GGML_BACKEND_API_VERSION >= 3
    if (!top_k_node && fa_node->src[3]) {
        const ggml_tensor* m = unwrap_single_view(fa_node->src[3]);
        if (m && m->op == GGML_OP_TOP_K_MASK && m->src[1] && m->src[2] && m->src[3] && m->src[4]) {
            top_k_node = unwrap_single_view(m->src[1]);
            score_node = unwrap_single_view(m->src[2]);
            pool_idxs = m->src[3];
            tail_idxs = m->src[4];
        }
    }
#endif

    if (!top_k_node || top_k_node->op != GGML_OP_TOP_K || !score_node ||
        score_node->op != GGML_OP_LIGHTNING_INDEXER) {
        return false;
    }
    if (!pool_idxs || !tail_idxs) return false;

    // lightning_indexer(q_idx, pooled, weights, pool_mask)
    const ggml_tensor* q_idx = unwrap_single_view(score_node->src[0]);
    const ggml_tensor* pooled = unwrap_single_view(score_node->src[1]);
    const ggml_tensor* pool_mask = score_node->src[3];
    if (!q_idx || !pooled || !pool_mask) return false;

    // 1. Trace q_idx: ROPE -> RMSNorm(index_q_norm) -> MUL_MAT(index_q_proj, norm_inp)
    if (q_idx->op != GGML_OP_ROPE || !q_idx->src[0]) return false;
    parse_rope_params(q_idx, out.rope);
    const ggml_tensor* q_in = nullptr;
    const ggml_tensor* q_nw = nullptr;
    float q_eps = 1e-6f;
    if (!match_rmsnorm_mul(unwrap_single_view(q_idx->src[0]), q_in, q_nw, q_eps)) return false;
    const ggml_tensor *wq = nullptr, *bq = nullptr, *xq = nullptr;
    if (!match_linear(unwrap_single_view(q_in), wq, bq, xq) || bq != nullptr) return false;
    if (unwrap_single_view(xq) != unwrap_single_view(norm_inp)) return false;

    // 2. Trace pooled: GET_ROWS(idx_cache_pooled_view, pool_cells)
    if (pooled->op != GGML_OP_GET_ROWS || !pooled->src[0] || !pooled->src[1]) return false;
    const ggml_tensor* idx_cache = strip_views(pooled->src[0], /*strip_cont=*/false);
    const ggml_tensor* pool_cells = pooled->src[1];
    if (!idx_cache || !pool_cells) return false;

    // 3. Trace raw K write: cache_set_rows[idx_cache] -> SET_ROWS(dst=idx_cache, src=CONCAT(k_raw, pzero), idxs=k_idxs)
    auto it_k = cache_set_rows.find(idx_cache);
    if (it_k == cache_set_rows.end() || !it_k->second || !it_k->second->src[0] || !it_k->second->src[1]) {
        return false;
    }
    const ggml_tensor* set_k = it_k->second;
    const ggml_tensor* concat_k = unwrap_single_view(set_k->src[0]);
    if (!concat_k || concat_k->op != GGML_OP_CONCAT || !concat_k->src[0]) return false;
    const ggml_tensor *wk = nullptr, *bk = nullptr, *xk = nullptr;
    if (!match_linear(unwrap_single_view(concat_k->src[0]), wk, bk, xk) || bk != nullptr) return false;
    if (unwrap_single_view(xk) != unwrap_single_view(norm_inp)) return false;

    // 4. Trace pooled key scatter: idx_scatter_rows[idx_cache] -> SET_ROWS(dst=pooled_view, src=ROPE(RMSNorm(mean)), idxs=new_pool_rep)
    auto it_sc = idx_scatter_rows.find(idx_cache);
    if (it_sc == idx_scatter_rows.end() || !it_sc->second || !it_sc->second->src[0] || !it_sc->second->src[1]) {
        return false;
    }
    const ggml_tensor* sc_node = it_sc->second;
    const ggml_tensor* new_pool_rep = sc_node->src[1];
    const ggml_tensor* p_rope = unwrap_single_view(sc_node->src[0]);
    if (!p_rope || p_rope->op != GGML_OP_ROPE || !p_rope->src[0] || !p_rope->src[1]) return false;
    const ggml_tensor* new_pool_pos = p_rope->src[1];
    const ggml_tensor* kn_in = nullptr;
    const ggml_tensor* k_nw = nullptr;
    float k_eps = 1e-6f;
    if (!match_rmsnorm_mul(unwrap_single_view(p_rope->src[0]), kn_in, k_nw, k_eps)) return false;

    // Trace back through SCALE -> ADD chain -> GET_ROWS(key_gate, new_pool_flat)
    const ggml_tensor* p_sc = unwrap_single_view(kn_in);
    if (!p_sc || p_sc->op != GGML_OP_SCALE || !p_sc->src[0]) return false;
    const ggml_tensor* p_add = unwrap_single_view(p_sc->src[0]);
    while (p_add && p_add->op == GGML_OP_ADD && p_add->src[0]) {
        p_add = unwrap_single_view(p_add->src[0]);
    }
    const ggml_tensor* p_gr = strip_views(p_add, /*strip_cont=*/true);
    if (!p_gr || p_gr->op != GGML_OP_GET_ROWS || !p_gr->src[1]) return false;
    const ggml_tensor* new_pool_idxs = unwrap_single_view(p_gr->src[1]);

    const uint32_t kpool = static_cast<uint32_t>(pool_idxs->ne[0]);
    const uint32_t top_k_pools = static_cast<uint32_t>(top_k_node->ne[0]);
    if (kpool < 2u || top_k_pools == 0) return false;

    out.active = true;
    out.index_q_proj = wq;
    out.index_q_norm = q_nw;
    out.index_k_proj = wk;
    out.index_k_norm = k_nw;
    out.idx_cache = idx_cache;
    out.idx_k_idxs = set_k->src[1];
    out.pool_cells = pool_cells;
    out.pool_idxs = pool_idxs;
    out.pool_mask = pool_mask;
    out.tail_idxs = tail_idxs;
    out.new_pool_idxs = new_pool_idxs;
    out.new_pool_rep = new_pool_rep;
    out.new_pool_pos = new_pool_pos;
    out.idx_n_heads = static_cast<uint32_t>(q_idx->ne[1]);
    out.idx_head_dim = static_cast<uint32_t>(q_idx->ne[0]);
    out.kpool = kpool;
    out.top_k_tokens = top_k_pools * kpool;
    out.qk_norm_eps = q_eps;
    return true;
}

// Match PLE layer: res_out = ADD(hidden, ADD(gated, SILU(conv_out)))
bool match_ple_layer(const ggml_tensor* node,
                     MatchedPleLayer& out,
                     const ggml_tensor*& out_hidden,
                     const ggml_tensor*& out_ple_table,
                     const ggml_tensor*& out_ple_rows,
                     float& out_ple_scale) {
    out = MatchedPleLayer{};
    const ggml_tensor* top_add = unwrap_single_view(node);
    if (!top_add || top_add->op != GGML_OP_ADD || !top_add->src[0] || !top_add->src[1]) return false;

    auto try_ple_order = [&](const ggml_tensor* cand_hidden, const ggml_tensor* cand_inner) -> bool {
        const ggml_tensor* inner = unwrap_single_view(cand_inner);
        if (!inner || inner->op != GGML_OP_ADD || !inner->src[0] || !inner->src[1]) return false;

        const ggml_tensor* conv_silu = nullptr;
        const ggml_tensor* gated_node = nullptr;
        const ggml_tensor* is0 = unwrap_single_view(inner->src[0]);
        const ggml_tensor* is1 = unwrap_single_view(inner->src[1]);
        if (is1 && is1->op == GGML_OP_UNARY && ggml_get_unary_op(is1) == GGML_UNARY_OP_SILU) {
            gated_node = inner->src[0];
            conv_silu = is1;
        } else if (is0 && is0->op == GGML_OP_UNARY && ggml_get_unary_op(is0) == GGML_UNARY_OP_SILU) {
            gated_node = inner->src[1];
            conv_silu = is0;
        } else {
            return false;
        }

        // 1. Trace conv_out: either GGML_OP_CONV_2D_DW(ple_conv1d, padded) OR MUL_MAT(ple_conv1d, IM2COL(..., padded))
        const ggml_tensor* conv_n = strip_views(conv_silu->src[0], /*strip_cont=*/true);
        const ggml_tensor* conv_w = nullptr;
        const ggml_tensor* padded = nullptr;
        uint32_t dil = 0;
        if (conv_n && conv_n->op == GGML_OP_CONV_2D_DW && conv_n->src[0] && conv_n->src[1]) {
            conv_w = unwrap_single_view(conv_n->src[0]);
            padded = unwrap_single_view(conv_n->src[1]);
            dil = static_cast<uint32_t>(op_param_i32(conv_n, 4));
        } else if (conv_n && conv_n->op == GGML_OP_MUL_MAT && conv_n->src[0] && conv_n->src[1]) {
            conv_w = unwrap_single_view(conv_n->src[0]);
            const ggml_tensor* im = unwrap_single_view(conv_n->src[1]);
            if (!im || im->op != GGML_OP_IM2COL || !im->src[1]) return false;
            padded = unwrap_single_view(im->src[1]);
            dil = static_cast<uint32_t>(op_param_i32(im, 4));
        } else {
            return false;
        }
        if (!conv_w || !padded || padded->op != GGML_OP_CONCAT || !padded->src[0] || !padded->src[1] || dil == 0) {
            return false;
        }
        const ggml_tensor* p_state = strip_views(padded->src[0], /*strip_cont=*/true);
        if (p_state && p_state->op == GGML_OP_GET_ROWS) {
            p_state = strip_views(p_state->src[0], /*strip_cont=*/false);
        }
        if (!p_state || p_state->op != GGML_OP_NONE) return false;

        // padded->src[1] = CONT(TRANSPOSE(norm_g)) -> MUL(RMS_NORM(gated), ple_norm_conv)
        const ggml_tensor* ng_in = nullptr;
        const ggml_tensor* w_norm_conv = nullptr;
        float eps_c = 1e-6f;
        if (!match_rmsnorm_mul(strip_views(padded->src[1], /*strip_cont=*/true), ng_in, w_norm_conv, eps_c)) return false;
        if (unwrap_single_view(ng_in) != unwrap_single_view(gated_node)) return false;

        // 2. Trace gated = MUL(REPEAT(MUL_MAT(ple_value, ple_emb)), SIGMOID(MUL(SGN(s), SQRT(...))))
        const ggml_tensor* gm = unwrap_single_view(gated_node);
        if (!gm || gm->op != GGML_OP_MUL || !gm->src[0] || !gm->src[1]) return false;
        const ggml_tensor* v_rep = nullptr;
        const ggml_tensor* g_sig = nullptr;
        if (gm->src[0]->op == GGML_OP_REPEAT && gm->src[1]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(gm->src[1]) == GGML_UNARY_OP_SIGMOID) {
            v_rep = gm->src[0];
            g_sig = gm->src[1];
        } else if (gm->src[1]->op == GGML_OP_REPEAT && gm->src[0]->op == GGML_OP_UNARY &&
                   ggml_get_unary_op(gm->src[0]) == GGML_UNARY_OP_SIGMOID) {
            v_rep = gm->src[1];
            g_sig = gm->src[0];
        } else {
            return false;
        }
        const ggml_tensor *w_val = nullptr, *b_val = nullptr, *emb_val = nullptr;
        if (!match_linear(unwrap_single_view(v_rep->src[0]), w_val, b_val, emb_val) || b_val != nullptr) {
            return false;
        }

        // Trace s from g_sig->src[0] = MUL(SGN(s), SQRT(CLAMP(ABS(s))))
        const ggml_tensor* smul = unwrap_single_view(g_sig->src[0]);
        if (!smul || smul->op != GGML_OP_MUL || !smul->src[0] || !smul->src[1]) return false;
        const ggml_tensor* s_node = nullptr;
        if (smul->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(smul->src[0]) == GGML_UNARY_OP_SGN) {
            s_node = smul->src[0]->src[0];
        } else if (smul->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(smul->src[1]) == GGML_UNARY_OP_SGN) {
            s_node = smul->src[1]->src[0];
        } else {
            return false;
        }
        const ggml_tensor* s_sc = unwrap_single_view(s_node);
        if (!s_sc || s_sc->op != GGML_OP_SCALE || !s_sc->src[0]) return false;
        const ggml_tensor* s_sum = unwrap_single_view(s_sc->src[0]);
        if (!s_sum || s_sum->op != GGML_OP_SUM_ROWS || !s_sum->src[0]) return false;
        const ggml_tensor* kq_mul = unwrap_single_view(s_sum->src[0]);
        if (!kq_mul || kq_mul->op != GGML_OP_MUL || !kq_mul->src[0] || !kq_mul->src[1]) return false;

        // One side is grouped_norm(ple_key(ple_emb), ple_norm_key), the other is grouped_norm(hidden, ple_norm_query)
        const ggml_tensor *k0 = nullptr, *wk0 = nullptr, *k1 = nullptr, *wk1 = nullptr;
        float e0 = 1e-6f, e1 = 1e-6f;
        if (!match_rmsnorm_mul(unwrap_single_view(kq_mul->src[0]), k0, wk0, e0)) return false;
        if (!match_rmsnorm_mul(unwrap_single_view(kq_mul->src[1]), k1, wk1, e1)) return false;

        const ggml_tensor *w_key = nullptr, *b_key = nullptr, *emb_key = nullptr;
        const ggml_tensor *w_norm_key = nullptr, *w_norm_query = nullptr;
        if (unwrap_single_view(k1) == unwrap_single_view(cand_hidden) &&
            match_linear(unwrap_single_view(k0), w_key, b_key, emb_key) && b_key == nullptr) {
            w_norm_key = wk0;
            w_norm_query = wk1;
        } else if (unwrap_single_view(k0) == unwrap_single_view(cand_hidden) &&
                   match_linear(unwrap_single_view(k1), w_key, b_key, emb_key) && b_key == nullptr) {
            w_norm_key = wk1;
            w_norm_query = wk0;
        } else {
            return false;
        }
        if (unwrap_single_view(emb_key) != unwrap_single_view(emb_val)) return false;

        // 3. Trace ple_emb -> optional SCALE -> GET_ROWS(per_layer_tok_embd, ple_rows)
        const ggml_tensor* pe = unwrap_single_view(emb_key);
        float pscale = 1.0f;
        if (pe && pe->op == GGML_OP_SCALE && pe->src[0] && op_param_f32(pe, 1) == 0.0f) {
            pscale = op_param_f32(pe, 0);
            pe = unwrap_single_view(pe->src[0]);
        }
        if (!pe || pe->op != GGML_OP_GET_ROWS || !pe->src[0] || !pe->src[1] ||
            pe->src[1]->type != GGML_TYPE_I32 || !is_supported_mm_weight_type(pe->src[0]->type)) {
            return false;
        }

        out.active = true;
        out.ple_key = w_key;
        out.ple_value = w_val;
        out.ple_norm_key = w_norm_key;
        out.ple_norm_query = w_norm_query;
        out.ple_norm_conv = w_norm_conv;
        out.ple_conv1d = conv_w;
        out.ple_conv_states_all = p_state;
        out.conv_kernel = static_cast<uint32_t>(conv_w->ne[0]);
        out.conv_dilation = dil;
        out.rms_eps = eps_c;
        out_hidden = unwrap_single_view(cand_hidden);
        out_ple_table = pe->src[0];
        out_ple_rows = pe->src[1];
        out_ple_scale = pscale;
        return true;
    };

    return try_ple_order(top_add->src[0], top_add->src[1]) ||
           try_ple_order(top_add->src[1], top_add->src[0]);
}

// Match Direct (non-pooled) per-token Lightning Indexer attached to a Full Attention node:
//   - Always writes K: SET_ROWS(idx_cache, LayerNorm(MUL_MAT(k_proj, norm_inp)), k_idxs)
//   - When n_kv > top_k: FA mask is TOP_K_MASK(raw_mask, TOP_K(LIGHTNING_INDEXER(q_idx, idx_keys, w_idx, mask)))
//                        or decomposed ADD(VIEW(SET_ROWS(VIEW(FILL(raw_mask)), FILL(0), VIEW(top_k))), raw_mask)
bool match_direct_indexer(const ggml_tensor* fa_node,
                          const ggml_tensor* norm_inp,
                          const std::unordered_map<const ggml_tensor*, const ggml_tensor*>& cache_set_rows,
                          MatchedLlmLayer& layer) {
    layer.direct_idx = MatchedDirectIndexer{};
    if (!fa_node || !norm_inp || !layer.k_idxs) return false;

    // 1. Locate this layer's indexer K cache write in cache_set_rows
    const ggml_tensor* idx_cache = nullptr;
    const ggml_tensor *k_proj = nullptr, *k_nw = nullptr, *k_nb = nullptr;
    float k_eps = 1e-6f;
    for (const auto& kv : cache_set_rows) {
        const ggml_tensor* dst_base = kv.first;
        const ggml_tensor* set_n = kv.second;
        if (!dst_base || !set_n || dst_base == layer.k_cache || dst_base == layer.v_cache) continue;
        if (!set_n->src[0] || set_n->src[1] != layer.k_idxs) continue;
        const ggml_tensor *kn_in = nullptr, *w_ln = nullptr, *b_ln = nullptr;
        float eps_ln = 1e-6f;
        if (!match_layernorm_affine(strip_views(set_n->src[0], /*strip_cont=*/false), kn_in, w_ln, b_ln, eps_ln)) continue;
        const ggml_tensor *wk = nullptr, *bk = nullptr, *xk = nullptr;
        if (!match_linear(strip_views(kn_in, /*strip_cont=*/false), wk, bk, xk) || bk != nullptr) continue;
        if (strip_views(xk, /*strip_cont=*/false) != strip_views(norm_inp, /*strip_cont=*/false)) continue;
        idx_cache = dst_base;
        k_proj = wk;
        k_nw = w_ln;
        k_nb = b_ln;
        k_eps = eps_ln;
        break;
    }
    if (!idx_cache || !k_proj || !k_nw) return false;

    layer.direct_idx.active = true;
    layer.direct_idx.k_proj = k_proj;
    layer.direct_idx.k_norm_w = k_nw;
    layer.direct_idx.k_norm_b = k_nb;
    layer.direct_idx.k_norm_eps = k_eps;
    layer.direct_idx.idx_cache = idx_cache;
    layer.direct_idx.idx_k_idxs = layer.k_idxs;
    layer.direct_idx.idx_head_dim = static_cast<uint32_t>(k_proj->ne[1]);

    // 2. Check optional sparse top-k masking on fa_node->src[3] (when n_kv > top_k)
    const ggml_tensor* m = strip_views(fa_node->src[3], /*strip_cont=*/false);
    const ggml_tensor* raw_mask = nullptr;
    const ggml_tensor* top_k_node = nullptr;
#if GGML_BACKEND_API_VERSION >= 3
    if (m && m->op == GGML_OP_TOP_K_MASK && m->src[0] && m->src[1] && m->src[2] == nullptr) {
        raw_mask = m->src[0];
        top_k_node = strip_views(m->src[1], /*strip_cont=*/false);
    }
#endif
    if (!top_k_node && m && m->op == GGML_OP_ADD && m->src[0] && m->src[1]) {
        auto try_unfused = [&](const ggml_tensor* set_side, const ggml_tensor* raw_side) -> bool {
            const ggml_tensor* sr = strip_views(set_side, /*strip_cont=*/false);
            if (!sr || sr->op != GGML_OP_SET_ROWS || !sr->src[0] || !sr->src[1] || !sr->src[2]) return false;
            const ggml_tensor* tk = strip_views(sr->src[1], /*strip_cont=*/false);
            if (!tk || tk->op != GGML_OP_TOP_K) return false;
            const ggml_tensor* fl = strip_views(sr->src[2], /*strip_cont=*/false);
            if (!fl || fl->op != GGML_OP_FILL ||
                strip_views(fl->src[0], /*strip_cont=*/false) != strip_views(raw_side, /*strip_cont=*/false)) {
                return false;
            }
            raw_mask = raw_side;
            top_k_node = tk;
            return true;
        };
        if (!try_unfused(m->src[0], m->src[1])) {
            try_unfused(m->src[1], m->src[0]);
        }
    }

    if (!top_k_node) {
        layer.direct_idx.raw_mask = fa_node->src[3];
        return true;
    }

    if (top_k_node->op != GGML_OP_TOP_K || !top_k_node->src[0]) return false;
    const ggml_tensor* score_node = strip_views(top_k_node->src[0], /*strip_cont=*/false);
    if (!score_node || score_node->op != GGML_OP_LIGHTNING_INDEXER ||
        !score_node->src[0] || !score_node->src[1] || !score_node->src[2]) {
        return false;
    }
    if (strip_views(score_node->src[1], /*strip_cont=*/false) != idx_cache) return false;

    // Trace q_idx: RESHAPE(MUL_MAT(q_proj, LayerNorm(norm_inp, q_norm_w, q_norm_b)))
    const ggml_tensor* q_idx = score_node->src[0];
    const ggml_tensor *wq = nullptr, *bq = nullptr, *xq = nullptr;
    if (!match_linear(strip_views(q_idx, /*strip_cont=*/false), wq, bq, xq) || bq != nullptr) return false;
    const ggml_tensor *qn_in = nullptr, *qn_w = nullptr, *qn_b = nullptr;
    float qn_eps = 1e-6f;
    if (!match_layernorm_affine(strip_views(xq, /*strip_cont=*/false), qn_in, qn_w, qn_b, qn_eps)) return false;
    if (strip_views(qn_in, /*strip_cont=*/false) != strip_views(norm_inp, /*strip_cont=*/false)) return false;

    // Trace weights: RESHAPE([SCALE(]MUL_MAT(w_proj, norm_inp)[, w_scale)])
    const ggml_tensor* w_node = strip_views(score_node->src[2], /*strip_cont=*/false);
    float w_scale = 1.0f;
    if (w_node && w_node->op == GGML_OP_SCALE && w_node->src[0] && op_param_f32(w_node, 1) == 0.0f) {
        w_scale = op_param_f32(w_node, 0);
        w_node = strip_views(w_node->src[0], /*strip_cont=*/false);
    }
    const ggml_tensor *wp = nullptr, *bp = nullptr, *xp = nullptr;
    if (!match_linear(w_node, wp, bp, xp) || bp != nullptr) return false;
    if (strip_views(xp, /*strip_cont=*/false) != strip_views(norm_inp, /*strip_cont=*/false)) return false;

    const uint32_t idx_n_heads = static_cast<uint32_t>(wp->ne[1]);
    if (idx_n_heads == 0 || static_cast<uint32_t>(wq->ne[1]) != idx_n_heads * layer.direct_idx.idx_head_dim) {
        return false;
    }

    layer.direct_idx.sparse_active = true;
    layer.direct_idx.q_norm_w = qn_w;
    layer.direct_idx.q_norm_b = qn_b;
    layer.direct_idx.q_norm_eps = qn_eps;
    layer.direct_idx.q_proj = wq;
    layer.direct_idx.w_proj = wp;
    layer.direct_idx.w_scale = w_scale;
    layer.direct_idx.raw_mask = raw_mask;
    layer.direct_idx.idx_n_heads = idx_n_heads;
    layer.direct_idx.top_k_tokens = static_cast<uint32_t>(top_k_node->ne[0]);
    return true;
}

// Match Full Attention branch ending at `attn_out` (before Residual Add 1)
bool match_full_attention_branch(const ggml_tensor* attn_out,
                                 const ggml_tensor* norm_inp,
                                 const std::unordered_map<const ggml_tensor*, const ggml_tensor*>& cache_set_rows,
                                 const std::unordered_map<const ggml_tensor*, const ggml_tensor*>& idx_scatter_rows,
                                 MatchedLlmLayer& layer,
                                 const ggml_tensor*& out_crop_ids,
                                 bool native_projection = false) {
    // A selection after the output projection is handled at the residual ADD.
    const ggml_tensor *wo = nullptr, *wo_b = nullptr, *pre_o = nullptr;
    if (!match_linear(attn_out, wo, wo_b, pre_o)) return false;
    if (!is_dense_projection(wo, native_projection)) return false;
    layer.wo = wo;
    layer.wo_b = wo_b;

    // Newer graphs gate all tokens, flatten the heads, then select rows
    // immediately before wo. Older graphs select both gate operands first.
    const int64_t rows = norm_inp->ne[1];
    const ggml_tensor* gate_ids = nullptr;
    if (!take_output_rows(pre_o, gate_ids, wo->ne[0], rows)) return false;
    const ggml_tensor* fa_reshaped = gate_ids ? unwrap_flatten(pre_o) : unwrap_single_view(pre_o);
    const ggml_tensor* gate_view_src = nullptr;
    const ggml_tensor* gate_input = nullptr;
    const ggml_tensor* sep_gate_crop_x = nullptr;
    int64_t gate_other_d0 = 0;
    int64_t gate_other_d1 = 0;
    if (fa_reshaped && fa_reshaped->op == GGML_OP_MUL && fa_reshaped->src[0] && fa_reshaped->src[1]) {
        const ggml_tensor* sig = nullptr;
        const ggml_tensor* sig_mul_operand = nullptr;
        const ggml_tensor* other = nullptr;
        const ggml_tensor* s0 = unwrap_single_view(fa_reshaped->src[0]);
        const ggml_tensor* s1 = unwrap_single_view(fa_reshaped->src[1]);
        if (s0 && s0->op == GGML_OP_UNARY &&
            ggml_get_unary_op(s0) == GGML_UNARY_OP_SIGMOID) {
            sig = s0;
            sig_mul_operand = fa_reshaped->src[0];
            other = fa_reshaped->src[1];
        } else if (s1 && s1->op == GGML_OP_UNARY &&
                   ggml_get_unary_op(s1) == GGML_UNARY_OP_SIGMOID) {
            sig = s1;
            sig_mul_operand = fa_reshaped->src[1];
            other = fa_reshaped->src[0];
        }
        if (sig && other) {
            bool is_per_head_gate = false;
            int64_t expected_gate_cols = wo->ne[0];
            if (!ggml_are_same_shape(sig_mul_operand, other)) {
                // Pure-DAG per-head scalar broadcast gate:
                //   other:           [head_dim, n_head, M', 1]
                //   sig_mul_operand: [1,        n_head, M', 1] = reshape(sigmoid([n_head, M']))
                if (other->ne[0] > 1 && other->ne[1] >= 1 && other->ne[3] == 1 &&
                    sig_mul_operand->ne[0] == 1 && sig_mul_operand->ne[1] == other->ne[1] &&
                    sig_mul_operand->ne[2] == other->ne[2] && sig_mul_operand->ne[3] == 1 &&
                    other->ne[0] * other->ne[1] == wo->ne[0] &&
                    ggml_is_contiguous(other) && ggml_is_contiguous(sig_mul_operand) &&
                    unwrap_flatten(sig_mul_operand) == sig &&
                    sig->src[0] != nullptr && ggml_are_same_shape(sig, sig->src[0])) {
                    is_per_head_gate = true;
                    expected_gate_cols = other->ne[1];
                    gate_other_d0 = other->ne[0];
                    gate_other_d1 = other->ne[1];
                } else {
                    return false;
                }
            }
            const ggml_tensor* crop_a = nullptr;
            const ggml_tensor* crop_b = nullptr;
            const ggml_tensor* g_raw = sig->src[0];
            const ggml_tensor* raw = is_per_head_gate ? unwrap_flatten(other) : other;
            if (!raw || !take_output_rows(raw, crop_a, wo->ne[0], rows) ||
                !take_output_rows(g_raw, crop_b, expected_gate_cols, rows)) return false;
            // Separate attention output gate may crop norm_inp BEFORE wqkv_gate projection:
            //   gate = linear(w_gate, GET_ROWS(norm_inp, inp_out_ids))
            if (crop_a && !crop_b && g_raw && g_raw->op != GGML_OP_GET_ROWS) {
                const ggml_tensor *wg = nullptr, *wgb = nullptr, *xg = nullptr;
                if (match_linear(g_raw, wg, wgb, xg) &&
                    is_attn_gate_projection(wg, native_projection, is_per_head_gate) &&
                    wg->ne[1] == expected_gate_cols) {
                    const ggml_tensor* xg_uncropped = xg;
                    if (take_output_rows(xg_uncropped, crop_b, norm_inp->ne[0], rows) &&
                        crop_b == crop_a &&
                        unwrap_single_view(xg_uncropped) == unwrap_single_view(norm_inp)) {
                        sep_gate_crop_x = xg_uncropped;
                    }
                }
            }
            if (crop_a != crop_b || (crop_a && gate_ids)) return false;
            if (crop_a) gate_ids = crop_a;
            if (gate_ids) {
                const bool shape_ok = is_per_head_gate
                    ? (other->ne[0] * other->ne[1] == wo->ne[0] &&
                       sig_mul_operand->ne[0] == 1 && sig_mul_operand->ne[1] == other->ne[1] &&
                       sig_mul_operand->ne[2] == other->ne[2] && sig_mul_operand->ne[3] == 1 &&
                       unwrap_flatten(sig_mul_operand) == sig &&
                       ggml_are_same_shape(sig, sig->src[0]) &&
                       ggml_are_same_shape(fa_reshaped, other))
                    : (ggml_are_same_shape(sig, other) &&
                       ggml_are_same_shape(sig, sig->src[0]) &&
                       ggml_are_same_shape(fa_reshaped, other) &&
                       (sig == fa_reshaped->src[0] || sig == fa_reshaped->src[1]));
                if (out_crop_ids || !g_raw || !shape_ok ||
                    unwrap_flatten(pre_o) != fa_reshaped) return false;
                // The old gate path materializes the interleaved view as a matrix.
                gate_input = g_raw->op == GGML_OP_CONT ? g_raw->src[0] : g_raw;
            }
            layer.attn_output_gate = true;
            layer.attn_output_gate_per_head = is_per_head_gate;
            fa_reshaped = gate_ids ? unwrap_flatten(raw) : unwrap_single_view(raw);
            gate_view_src = strip_views(g_raw, /*strip_cont=*/true);
        }
    }

    // 4. Must reach GGML_OP_FLASH_ATTN_EXT
    if (!fa_reshaped || fa_reshaped->op != GGML_OP_FLASH_ATTN_EXT) return false;
    if (gate_ids && (!layer.attn_output_gate || wo->ne[1] != norm_inp->ne[0] ||
                     !is_f32_matrix(attn_out, wo->ne[1], gate_ids->ne[0]) ||
                     fa_reshaped->type != GGML_TYPE_F32 || !ggml_is_contiguous(fa_reshaped) ||
                     fa_reshaped->ne[0] * fa_reshaped->ne[1] != wo->ne[0] ||
                     fa_reshaped->ne[2] * fa_reshaped->ne[3] != rows)) return false;
    // Support optional per-head learnable sinks (src[4]) and optional kv_rows (src[5]); reject alibi/softcap
    if (fa_reshaped->src[4] != nullptr) {
        const ggml_tensor* sk = unwrap_single_view(fa_reshaped->src[4]);
        if (!sk || !is_leaf_weight(sk) || sk->type != GGML_TYPE_F32 || !ggml_is_contiguous(sk) ||
            sk->ne[1] != 1 || sk->ne[2] != 1 || sk->ne[3] != 1) {
            return false;
        }
        layer.attn_sinks = sk;
    }
    const float fa_scale = op_param_f32(fa_reshaped, 0);
    const float fa_max_bias = op_param_f32(fa_reshaped, 1);
    const float fa_softcap = op_param_f32(fa_reshaped, 2);
    if (fa_max_bias != 0.0f || fa_softcap != 0.0f) return false;

    layer.attn_scale = fa_scale;
    layer.kq_mask = fa_reshaped->src[3];
    layer.kv_rows = fa_reshaped->src[5];
    layer.k_cache_view = fa_reshaped->src[1];
    if (fa_reshaped->src[0]) {
        layer.fa_n_tps = static_cast<uint32_t>(std::max<int64_t>(1, fa_reshaped->src[0]->ne[1]));
        layer.fa_n_streams = static_cast<uint32_t>(std::max<int64_t>(1, fa_reshaped->src[0]->ne[3]));
    }

    // 5. Trace Q: permute -> [optional PAD for QSA row-groups] -> view -> [optional post-RoPE Q-Norm] -> [optional ROPE] -> [optional pre-RoPE Q-Norm] -> [optional QG view] -> MUL_MAT(wq, norm_inp)
    const ggml_tensor* q_cur = unwrap_optional_pad(fa_reshaped->src[0]);
    if (!q_cur) return false;
    // Optional post-RoPE Q-Norm: RMSNorm(ROPE(Q), q_norm_w)
    {
        const ggml_tensor* q_post_in = nullptr;
        const ggml_tensor* q_post_w = nullptr;
        float q_post_eps = 1e-6f;
        if (match_rmsnorm_mul(unwrap_single_view(q_cur), q_post_in, q_post_w, q_post_eps)) {
            const ggml_tensor* q_post_u = unwrap_single_view(q_post_in);
            if (q_post_u && q_post_u->op == GGML_OP_ROPE) {
                layer.q_norm_w = q_post_w;
                layer.qk_norm_eps = q_post_eps;
                layer.qk_norm_post_rope = true;
                q_cur = q_post_u;
            }
        }
    }
    const ggml_tensor* q_pre_rope = nullptr;
    if (q_cur->op == GGML_OP_ROPE) {
        layer.has_rope = true;
        parse_rope_params(q_cur, layer.rope);
        // Reject unsupported RoPE features (non-zero n_offs)
        if (op_param_i32(q_cur, 15) != 0) return false;
        q_pre_rope = q_cur->src[0];
        if (!q_pre_rope) return false;
        layer.head_dim = static_cast<uint32_t>(q_pre_rope->ne[0]);
        layer.n_heads = static_cast<uint32_t>(q_pre_rope->ne[1]);
    } else {
        // NoPE layer: Q flows directly from Q-Norm / Q-proj without GGML_OP_ROPE
        if (!fa_reshaped->src[0]) return false;
        layer.has_rope = false;
        layer.rope = {};
        layer.head_dim = static_cast<uint32_t>(fa_reshaped->src[0]->ne[0]);
        layer.n_heads = static_cast<uint32_t>(fa_reshaped->src[0]->ne[2]);
        q_pre_rope = q_cur;
    }
    if (layer.attn_sinks && static_cast<uint32_t>(layer.attn_sinks->ne[0]) != layer.n_heads) {
        return false;
    }

    // Optional pre-RoPE Q-Norm (mutually exclusive with post-RoPE Q-Norm)
    if (!layer.qk_norm_post_rope) {
        const ggml_tensor* q_norm_in = nullptr;
        const ggml_tensor* q_norm_w = nullptr;
        float q_norm_eps = 1e-6f;
        if (match_rmsnorm_mul(unwrap_single_view(q_pre_rope), q_norm_in, q_norm_w, q_norm_eps)) {
            layer.q_norm_w = q_norm_w;
            layer.qk_norm_eps = q_norm_eps;
            q_pre_rope = q_norm_in;
        }
    }

    const ggml_tensor* q_proj_node = strip_views(q_pre_rope, /*strip_cont=*/true);
    if (layer.attn_output_gate && gate_view_src != q_proj_node) {
        // Support independent attention output gate projection: gate = linear(w_attn_gate, norm_inp)
        const ggml_tensor *wg = nullptr, *wgb = nullptr, *xg = nullptr;
        if (!match_linear(gate_view_src, wg, wgb, xg)) return false;
        if (!is_attn_gate_projection(wg, native_projection, layer.attn_output_gate_per_head)) return false;
        const ggml_tensor* xg_match = sep_gate_crop_x ? sep_gate_crop_x : xg;
        if (unwrap_single_view(xg_match) != unwrap_single_view(norm_inp)) return false;
        const uint32_t expect_gate_out = layer.attn_output_gate_per_head
                                             ? layer.n_heads
                                             : (layer.n_heads * layer.head_dim);
        if (static_cast<uint32_t>(wg->ne[1]) != expect_gate_out) return false;
        if (layer.attn_output_gate_per_head &&
            (static_cast<uint32_t>(gate_other_d0) != layer.head_dim ||
             static_cast<uint32_t>(gate_other_d1) != layer.n_heads)) return false;
        layer.attn_gate_w = wg;
        layer.attn_gate_b = wgb;
    } else if (layer.attn_output_gate_per_head) {
        return false;
    }

    const ggml_tensor *wq = nullptr, *wq_b = nullptr, *x_q = nullptr;
    if (!match_linear(q_proj_node, wq, wq_b, x_q)) return false;
    if (!is_dense_projection(wq, native_projection)) return false;
    if (unwrap_single_view(x_q) != unwrap_single_view(norm_inp)) return false;

    // 6. Trace K_cache & V_cache via cache_set_rows map (supports both KV-owning and KV-shared layers!)
    const ggml_tensor* k_cache_base = strip_views(fa_reshaped->src[1], /*strip_cont=*/false);
    const ggml_tensor* v_cache_base = strip_views(fa_reshaped->src[2], /*strip_cont=*/false);
    if (!k_cache_base || !v_cache_base) return false;
    layer.k_cache = k_cache_base;
    layer.v_cache = v_cache_base;

    auto it_k = cache_set_rows.find(k_cache_base);
    auto it_v = cache_set_rows.find(v_cache_base);

    // Check whether this layer owns its KV SET_ROWS (i.e. K linear consumes THIS layer's norm_inp)
    bool owns_kv = false;
    const ggml_tensor *wk = nullptr, *wk_b = nullptr, *x_k = nullptr;
    const ggml_tensor *wv = nullptr, *wv_b = nullptr, *x_v = nullptr;
    const ggml_tensor* k_proj_node = nullptr;
    const ggml_tensor* k_pre_strip = nullptr;
    if (it_k != cache_set_rows.end() && it_v != cache_set_rows.end()) {
        const ggml_tensor* set_k = it_k->second;
        const ggml_tensor* k_rot = strip_views(set_k->src[0], /*strip_cont=*/true);
        bool k_post_rope = false;
        const ggml_tensor* k_norm_w = nullptr;
        float k_norm_eps = 1e-6f;
        if (k_rot) {
            const ggml_tensor* k_post_in = nullptr;
            const ggml_tensor* k_post_w = nullptr;
            float k_post_eps = 1e-6f;
            if (match_rmsnorm_mul(unwrap_single_view(k_rot), k_post_in, k_post_w, k_post_eps)) {
                const ggml_tensor* k_post_u = unwrap_single_view(k_post_in);
                if (k_post_u && k_post_u->op == GGML_OP_ROPE) {
                    k_post_rope = true;
                    k_norm_w = k_post_w;
                    k_norm_eps = k_post_eps;
                    k_rot = k_post_u;
                }
            }
        }
        const bool k_has_rope = (k_rot && k_rot->op == GGML_OP_ROPE && k_rot->src[0] != nullptr);
        const ggml_tensor* k_pre_rope = k_has_rope ? k_rot->src[0] : k_rot;
        if (k_pre_rope) {
            if (!k_post_rope) {
                const ggml_tensor* k_norm_in = nullptr;
                if (match_rmsnorm_mul(unwrap_single_view(k_pre_rope), k_norm_in, k_norm_w, k_norm_eps)) {
                    k_pre_rope = k_norm_in;
                }
            }
            const ggml_tensor* k_cand = strip_views(k_pre_rope, /*strip_cont=*/true);
            if (match_linear(k_cand, wk, wk_b, x_k) &&
                unwrap_single_view(x_k) == unwrap_single_view(norm_inp)) {
                if (k_has_rope != layer.has_rope) return false;
                if (k_post_rope != layer.qk_norm_post_rope) return false;
                uint32_t k_head_dim = 0;
                uint32_t k_n_kv_heads = 0;
                if (k_has_rope) {
                    k_head_dim = static_cast<uint32_t>(k_rot->src[0]->ne[0]);
                    k_n_kv_heads = static_cast<uint32_t>(k_rot->src[0]->ne[1]);
                } else {
                    if (!fa_reshaped->src[1]) return false;
                    k_head_dim = static_cast<uint32_t>(fa_reshaped->src[1]->ne[0]);
                    k_n_kv_heads = static_cast<uint32_t>(fa_reshaped->src[1]->ne[2]);
                }
                owns_kv = true;
                k_proj_node = k_cand;
                k_pre_strip = k_pre_rope;
                layer.k_idxs = set_k->src[1];
                layer.v_idxs = it_v->second->src[1];
                if (k_head_dim != layer.head_dim) return false;
                layer.n_kv_heads = k_n_kv_heads;
                layer.k_norm_w = k_norm_w;
            }
        }
    }

    if (owns_kv) {
        const ggml_tensor* set_v = it_v->second;
        if ((layer.q_norm_w != nullptr) != (layer.k_norm_w != nullptr)) return false;
        if (layer.q_norm_w != nullptr) {
            const uint32_t qn_dim = static_cast<uint32_t>(layer.q_norm_w->ne[0]);
            const uint32_t kn_dim = static_cast<uint32_t>(layer.k_norm_w->ne[0]);
            if (qn_dim == layer.head_dim && kn_dim == layer.head_dim) {
                layer.has_full_qk_norm = false;
            } else if (!layer.qk_norm_post_rope &&
                       qn_dim == layer.n_heads * layer.head_dim &&
                       kn_dim == layer.n_kv_heads * layer.head_dim &&
                       (!layer.attn_output_gate || layer.attn_gate_w != nullptr)) {
                layer.has_full_qk_norm = true;
            } else {
                return false;
            }
        }

        // Optional unweighted V-RMSNorm: set_v->src[0] -> [view] -> RMS_NORM(v_raw, eps)
        const ggml_tensor* v_pre_strip = set_v->src[0];
        const ggml_tensor* v_src = strip_views(v_pre_strip, /*strip_cont=*/true);
        if (v_src && v_src->op == GGML_OP_RMS_NORM && v_src->src[0]) {
            layer.has_v_norm = true;
            layer.v_norm_eps = op_param_f32(v_src, 0);
            v_pre_strip = v_src->src[0];
            v_src = strip_views(v_pre_strip, /*strip_cont=*/true);
        }

        // Optional gated cross-layer Value Residual:
        //   v = ADD(MUL(v_lin, gate), MUL_MAT(v0_t, mix))
        //   gate = SCALE(SIGMOID(CONT(VIEW(z, n_kv, M, off=0))), gate_scale)
        //   mix  = ADD(RESHAPE(TANH(CONT(VIEW(z, n_kv*n_kv_0, M, off=n_kv*4)))), lambda_w)
        //   z    = [SCALE(]MUL_MAT(z_w, norm_inp)[, z_scale)]
        if (v_src && v_src->op == GGML_OP_ADD && v_src->src[0] && v_src->src[1]) {
            auto try_value_res = [&](const ggml_tensor* cand_mul, const ggml_tensor* cand_mm) -> bool {
                const ggml_tensor* mul_n = unwrap_single_view(cand_mul);
                const ggml_tensor* mm_n = unwrap_single_view(cand_mm);
                if (!mul_n || mul_n->op != GGML_OP_MUL || !mul_n->src[0] || !mul_n->src[1]) return false;
                if (!mm_n || mm_n->op != GGML_OP_MUL_MAT || !mm_n->src[0] || !mm_n->src[1]) return false;

                auto try_gate_mul = [&](const ggml_tensor* cand_v, const ggml_tensor* cand_g,
                                        const ggml_tensor*& out_v_lin, const ggml_tensor*& out_z_from_g,
                                        float& out_g_scale) -> bool {
                    const ggml_tensor* g_cur = unwrap_single_view(cand_g);
                    out_g_scale = 1.0f;
                    if (g_cur && g_cur->op == GGML_OP_SCALE && g_cur->src[0] && op_param_f32(g_cur, 1) == 0.0f) {
                        out_g_scale = op_param_f32(g_cur, 0);
                        g_cur = unwrap_single_view(g_cur->src[0]);
                    }
                    if (!g_cur || g_cur->op != GGML_OP_UNARY ||
                        ggml_get_unary_op(g_cur) != GGML_UNARY_OP_SIGMOID || !g_cur->src[0]) {
                        return false;
                    }
                    const ggml_tensor* gv = g_cur->src[0];
                    if (gv->op == GGML_OP_CONT && gv->src[0]) gv = gv->src[0];
                    if (!gv || gv->ne[0] != static_cast<int64_t>(layer.n_kv_heads)) return false;
                    const ggml_tensor* z_root = strip_views(gv, /*strip_cont=*/false);
                    size_t gv_off = 0;
                    if (!z_root || !view_offset_to_producer(gv, z_root, gv_off) || gv_off != 0) return false;
                    out_v_lin = strip_views(cand_v, /*strip_cont=*/true);
                    out_z_from_g = z_root;
                    return out_v_lin != nullptr;
                };

                const ggml_tensor *v_lin = nullptr, *z_g = nullptr;
                float g_scale = 2.0f;
                if (!try_gate_mul(mul_n->src[0], mul_n->src[1], v_lin, z_g, g_scale) &&
                    !try_gate_mul(mul_n->src[1], mul_n->src[0], v_lin, z_g, g_scale)) {
                    return false;
                }

                // Match mix = ADD(TANH(VIEW(z, off = n_kv * 4)), lambda_w)
                const ggml_tensor* v0_t = mm_n->src[0];
                const ggml_tensor* mix_add = unwrap_single_view(mm_n->src[1]);
                if (!v0_t || !mix_add || mix_add->op != GGML_OP_ADD || !mix_add->src[0] || !mix_add->src[1]) {
                    return false;
                }
                const ggml_tensor* lam_w = nullptr;
                const ggml_tensor* tanh_n = nullptr;
                auto check_mix_pair = [&](const ggml_tensor* a, const ggml_tensor* b) -> bool {
                    const ggml_tensor* ua = unwrap_single_view(a);
                    const ggml_tensor* ub = unwrap_single_view(b);
                    if (!ua || !ub || !is_leaf_weight(ub) || ub->type != GGML_TYPE_F32 ||
                        !ggml_is_contiguous(ub) || ub->ne[2] != 1 || ub->ne[3] != 1) {
                        return false;
                    }
                    if (ua->op != GGML_OP_UNARY || ggml_get_unary_op(ua) != GGML_UNARY_OP_TANH || !ua->src[0]) {
                        return false;
                    }
                    tanh_n = ua;
                    lam_w = ub;
                    return true;
                };
                if (!check_mix_pair(mix_add->src[0], mix_add->src[1]) &&
                    !check_mix_pair(mix_add->src[1], mix_add->src[0])) {
                    return false;
                }
                const uint32_t n_kv_0 = static_cast<uint32_t>(lam_w->ne[0]);
                if (n_kv_0 == 0 || static_cast<uint32_t>(lam_w->ne[1]) != layer.n_kv_heads) return false;

                const ggml_tensor* mv = tanh_n->src[0];
                if (mv->op == GGML_OP_CONT && mv->src[0]) mv = mv->src[0];
                const ggml_tensor* z_m = strip_views(mv, /*strip_cont=*/false);
                size_t mv_off = 0;
                if (!z_m || z_m != z_g || !view_offset_to_producer(mv, z_m, mv_off) ||
                    mv_off != static_cast<size_t>(layer.n_kv_heads) * sizeof(float) ||
                    mv->ne[0] != static_cast<int64_t>(layer.n_kv_heads) * n_kv_0) {
                    return false;
                }

                // Match z = [SCALE(]MUL_MAT(z_w, norm_inp)[, z_scale)]
                float z_scale = 1.0f;
                const ggml_tensor* z_lin = unwrap_optional_scale(z_g, z_scale);
                const ggml_tensor *wz = nullptr, *bz = nullptr, *xz = nullptr;
                if (!match_linear(z_lin, wz, bz, xz) || bz != nullptr || !wz ||
                    (wz->type != GGML_TYPE_F32 && wz->type != GGML_TYPE_BF16 && wz->type != GGML_TYPE_F16) ||
                    !ggml_is_matrix(wz) || !ggml_is_contiguous(wz) ||
                    unwrap_single_view(xz) != unwrap_single_view(norm_inp) ||
                    wz->ne[1] != static_cast<int64_t>(layer.n_kv_heads) * (1 + n_kv_0)) {
                    return false;
                }

                layer.has_value_residual = true;
                layer.value_res_z_w = wz;
                layer.value_res_lambda_w = lam_w;
                layer.value_res_v0_src = v0_t;
                layer.value_res_z_scale = z_scale;
                layer.value_res_gate_scale = g_scale;
                layer.value_res_n_kv_0 = n_kv_0;
                v_src = v_lin;
                return true;
            };
            (void)(try_value_res(v_src->src[0], v_src->src[1]) ||
                   try_value_res(v_src->src[1], v_src->src[0]));
        }

        if (!is_dense_projection(wk, native_projection)) return false;

        // Optional k_eq_v (when wv == nullptr, V reuses K projection output directly!)
        bool is_fused_qkv = false;
        if (v_src == k_proj_node && wq != wk) {
            layer.k_eq_v = true;
            wv = nullptr;
            wv_b = nullptr;
        } else {
            if (!match_linear(v_src, wv, wv_b, x_v)) return false;
            if (!is_dense_projection(wv, native_projection)) return false;
            if (unwrap_single_view(x_v) != unwrap_single_view(norm_inp)) return false;
            layer.v_proj_tensor = v_src;
            // Fused QKV projection: single wqkv [hidden, q_dim + 2*kv_dim] sliced at 0 / q_dim / q_dim+kv_dim
            if (wq == wk && wk == wv) {
                const uint32_t q_dim = layer.n_heads * layer.head_dim;
                const uint32_t kv_dim = layer.n_kv_heads * layer.head_dim;
                if (wq_b != wk_b || wk_b != wv_b) return false;
                if (q_proj_node != k_proj_node || k_proj_node != v_src) return false;
                if (layer.has_full_qk_norm) return false;
                if (layer.attn_output_gate && layer.attn_gate_w == nullptr) return false;
                if (static_cast<uint32_t>(wq->ne[1]) != q_dim + 2u * kv_dim) return false;
                size_t q_off = 0, k_off = 0, v_off = 0;
                const size_t elem_sz = ggml_type_size(q_proj_node->type);
                if (elem_sz == 0 ||
                    !view_offset_to_producer(q_pre_rope, q_proj_node, q_off) ||
                    !view_offset_to_producer(k_pre_strip, q_proj_node, k_off) ||
                    !view_offset_to_producer(v_pre_strip, q_proj_node, v_off)) {
                    return false;
                }
                if (q_off != 0 ||
                    k_off != static_cast<size_t>(q_dim) * elem_sz ||
                    v_off != static_cast<size_t>(q_dim + kv_dim) * elem_sz) {
                    return false;
                }
                is_fused_qkv = true;
            }
        }
        if (is_fused_qkv) {
            layer.wqkv = wq;
            layer.wqkv_b = wq_b;
            layer.wq = nullptr;
            layer.wq_b = nullptr;
            layer.wk = nullptr;
            layer.wk_b = nullptr;
            layer.wv = nullptr;
            layer.wv_b = nullptr;
        } else {
            layer.wq = wq;
            layer.wq_b = wq_b;
            layer.wk = wk;
            layer.wk_b = wk_b;
            layer.wv = wv;
            layer.wv_b = wv_b;
            if (static_cast<uint32_t>(wk->ne[1]) != layer.n_kv_heads * layer.head_dim) return false;
            if (wv && static_cast<uint32_t>(wv->ne[1]) != layer.n_kv_heads * layer.head_dim) return false;
        }
    } else {
        // Cross-layer KV sharing: layer reads existing k_cache/v_cache without own K/V proj or SET_ROWS
        if (!fa_reshaped->src[1] || static_cast<uint32_t>(fa_reshaped->src[1]->ne[0]) != layer.head_dim) {
            return false;
        }
        layer.kv_shared = true;
        layer.n_kv_heads = static_cast<uint32_t>(fa_reshaped->src[1]->ne[2]);
        layer.wq = wq;
        layer.wq_b = wq_b;
        layer.wk = nullptr;
        layer.wv = nullptr;
        layer.k_norm_w = nullptr;
        if (layer.q_norm_w != nullptr) {
            const uint32_t qn_dim = static_cast<uint32_t>(layer.q_norm_w->ne[0]);
            if (qn_dim == layer.head_dim) {
                layer.has_full_qk_norm = false;
            } else if (!layer.qk_norm_post_rope &&
                       qn_dim == layer.n_heads * layer.head_dim &&
                       (!layer.attn_output_gate || layer.attn_gate_w != nullptr)) {
                layer.has_full_qk_norm = true;
            } else {
                return false;
            }
        }
    }

    // Validate dimensions against CV84X6 kernel constraints
    if (layer.head_dim == 0 || (layer.head_dim % 32u) != 0) return false;
    if (layer.n_kv_heads == 0 || layer.n_heads == 0 || (layer.n_heads % layer.n_kv_heads) != 0) return false;
    const uint32_t R = (layer.rope.n_dims > 0) ? static_cast<uint32_t>(layer.rope.n_dims) : layer.head_dim;
    if (R == 0 || R > layer.head_dim || (R % 16u) != 0) return false;
    // Check Q projection output dim matches expected
    if (!layer.wqkv) {
        const uint32_t expect_q_out =
            layer.n_heads * layer.head_dim * ((layer.attn_output_gate && layer.attn_gate_w == nullptr) ? 2u : 1u);
        if (static_cast<uint32_t>(wq->ne[1]) != expect_q_out) return false;
    }
    if (gate_ids) {
        if (wo->ne[0] != int64_t(layer.n_heads) * layer.head_dim ||
            fa_reshaped->ne[0] != layer.head_dim || fa_reshaped->ne[1] != layer.n_heads) return false;
        if (layer.attn_gate_w) {
            const int64_t expect_g_cols = layer.attn_output_gate_per_head
                                              ? static_cast<int64_t>(layer.n_heads)
                                              : wo->ne[0];
            if (unwrap_flatten(gate_input) != gate_view_src ||
                !is_f32_matrix(gate_view_src, expect_g_cols, sep_gate_crop_x ? gate_ids->ne[0] : rows)) return false;
        } else if (!is_query_gate_pair(q_pre_rope, gate_input, q_proj_node, layer.head_dim, layer.n_heads, rows)) {
            return false;
        }
        out_crop_ids = gate_ids;
    }

    // Optional QSA Compressed Indexer or Direct Lightning Indexer
    if (owns_kv) {
        if (!match_qsa_indexer(fa_reshaped, norm_inp, cache_set_rows, idx_scatter_rows, layer.qsa)) {
            match_direct_indexer(fa_reshaped, norm_inp, cache_set_rows, layer);
        }
        const ggml_tensor* mask_u = strip_views(fa_reshaped->src[3], /*strip_cont=*/false);
        bool mask_is_sparse_topk = false;
#if GGML_BACKEND_API_VERSION >= 3
        if (mask_u && mask_u->op == GGML_OP_TOP_K_MASK) mask_is_sparse_topk = true;
#endif
        if (!mask_is_sparse_topk && mask_u && mask_u->op == GGML_OP_ADD && mask_u->src[0] && mask_u->src[1]) {
            auto has_set_rows_topk = [](const ggml_tensor* side) {
                const ggml_tensor* sr = strip_views(side, /*strip_cont=*/false);
                if (!sr || sr->op != GGML_OP_SET_ROWS || !sr->src[1]) return false;
                const ggml_tensor* tk = strip_views(sr->src[1], /*strip_cont=*/false);
                return tk && tk->op == GGML_OP_TOP_K;
            };
            mask_is_sparse_topk = has_set_rows_topk(mask_u->src[0]) || has_set_rows_topk(mask_u->src[1]);
        }
        if (mask_is_sparse_topk && !layer.qsa.active && !layer.direct_idx.sparse_active) {
            return false;
        }
    }

    return true;
}

// Match linear multi-stream Hyper-Connection read linear: MUL_MAT(w_read [S], streams [S, H*M])
bool match_linear_hc_read_mm(const ggml_tensor* node,
                             const ggml_tensor*& out_w_read,
                             const ggml_tensor*& out_streams,
                             uint32_t& out_n_stream) {
    const ggml_tensor *w = nullptr, *b = nullptr, *x = nullptr;
    if (!match_linear(unwrap_single_view(node), w, b, x) || b != nullptr) return false;
    if (!w || w->type != GGML_TYPE_F32 || w->ne[0] < 2 || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (!x || x->ne[0] != w->ne[0] || x->ne[1] < 64) return false;
    out_w_read = w;
    out_streams = x;
    out_n_stream = static_cast<uint32_t>(w->ne[0]);
    return true;
}

// Match linear multi-stream Hyper-Connection read + RMSNorm:
//   MUL(RMS_NORM(RESHAPE(MUL_MAT(w_read [S], streams [S, H*M]), [H, M]), eps), norm_w [H])
bool match_linear_hc_read(const ggml_tensor* node,
                          MatchedLinearHcRead& out,
                          const ggml_tensor*& out_streams) {
    out = MatchedLinearHcRead{};
    const ggml_tensor *rx = nullptr, *rw = nullptr;
    float reps = 1e-6f;
    if (!match_rmsnorm_mul(unwrap_single_view(node), rx, rw, reps)) return false;
    const ggml_tensor *w_read = nullptr, *streams = nullptr;
    uint32_t n_stream = 0;
    if (!match_linear_hc_read_mm(rx, w_read, streams, n_stream)) return false;
    out.active = true;
    out.w_read = w_read;
    out.norm_w = rw;
    out.norm_eps = reps;
    out.n_stream = n_stream;
    out_streams = unwrap_single_view(streams);
    return out_streams != nullptr;
}

// Match linear multi-stream Hyper-Connection write:
//   ADD(MUL_MAT(w_mix [S, S], prev_streams [S, H*M]),
//       MUL_MAT(RESHAPE(w_write [S], [1, S]), RESHAPE(update [H, M], [1, H*M])))
bool match_linear_hc_write(const ggml_tensor* node,
                           MatchedLinearHcWrite& out,
                           const ggml_tensor*& out_prev_streams,
                           const ggml_tensor*& out_update) {
    out = MatchedLinearHcWrite{};
    const ggml_tensor* add_n = unwrap_single_view(node);
    if (!add_n || add_n->op != GGML_OP_ADD || !add_n->src[0] || !add_n->src[1]) return false;

    auto try_order = [&](const ggml_tensor* mix_side, const ggml_tensor* upd_side) -> bool {
        const ggml_tensor *w_mix = nullptr, *b_mix = nullptr, *s_prev = nullptr;
        if (!match_linear(unwrap_single_view(mix_side), w_mix, b_mix, s_prev) || b_mix != nullptr) return false;
        if (!w_mix || w_mix->type != GGML_TYPE_F32 || w_mix->ne[0] < 2 ||
            w_mix->ne[0] != w_mix->ne[1] || w_mix->ne[2] != 1 || w_mix->ne[3] != 1) {
            return false;
        }
        const uint32_t n_stream = static_cast<uint32_t>(w_mix->ne[0]);
        if (!s_prev || static_cast<uint32_t>(s_prev->ne[0]) != n_stream) return false;

        const ggml_tensor *w_upd = nullptr, *b_upd = nullptr, *u_flat = nullptr;
        if (!match_linear(unwrap_single_view(upd_side), w_upd, b_upd, u_flat) || b_upd != nullptr) return false;
        if (!w_upd || w_upd->type != GGML_TYPE_F32 || w_upd->ne[0] != 1 ||
            static_cast<uint32_t>(w_upd->ne[1]) != n_stream) {
            return false;
        }
        const ggml_tensor* w_write_leaf = unwrap_single_view(w_upd);
        if (!w_write_leaf || w_write_leaf->op != GGML_OP_NONE ||
            static_cast<uint32_t>(ggml_nelements(w_write_leaf)) != n_stream) {
            return false;
        }
        const ggml_tensor* upd = unwrap_single_view(u_flat);
        if (!upd || !u_flat || u_flat->ne[0] != 1 || u_flat->ne[1] != s_prev->ne[1]) return false;

        out.active = true;
        out.w_mix = w_mix;
        out.w_write = w_write_leaf;
        out.n_stream = n_stream;
        out_prev_streams = unwrap_single_view(s_prev);
        out_update = upd;
        return true;
    };

    return try_order(add_n->src[0], add_n->src[1]) || try_order(add_n->src[1], add_n->src[0]);
}

// Match non-gated soft-capped ReLU^2 activation:
//   SQR(RELU([SCALE(TANH(SCALE(pre_act, 1/limit)), limit) | pre_act]))
bool match_relu_sqr_act(const ggml_tensor* node,
                        const ggml_tensor*& out_pre_act,
                        float& out_cap_limit) {
    const ggml_tensor* sq = unwrap_single_view(node);
    if (!sq || sq->op != GGML_OP_SQR || !sq->src[0]) return false;
    const ggml_tensor* rl = unwrap_single_view(sq->src[0]);
    if (!rl || rl->op != GGML_OP_UNARY || ggml_get_unary_op(rl) != GGML_UNARY_OP_RELU || !rl->src[0]) {
        return false;
    }
    const ggml_tensor* inner = nullptr;
    float cap = 0.0f;
    if (match_logit_softcap(rl->src[0], inner, cap)) {
        out_pre_act = inner;
        out_cap_limit = cap;
    } else {
        out_pre_act = unwrap_single_view(rl->src[0]);
        out_cap_limit = 0.0f;
    }
    return out_pre_act != nullptr;
}

// Match non-gated ReLU^2 FFN: MUL_MAT(w_down, ReLU_SQR(MUL_MAT(w_up, expected_inp)))
bool match_non_gated_relu_sqr_ffn(const ggml_tensor* ffn_out,
                                  const ggml_tensor* expected_inp,
                                  const ggml_tensor*& out_w_up,
                                  const ggml_tensor*& out_w_down,
                                  uint32_t& out_ffn_size,
                                  float& out_cap_limit) {
    const ggml_tensor *w_down = nullptr, *b_down = nullptr, *down_in = nullptr;
    if (!match_linear(unwrap_single_view(ffn_out), w_down, b_down, down_in) || b_down != nullptr) {
        return false;
    }
    const ggml_tensor* pre_act = nullptr;
    float cap = 0.0f;
    if (!match_relu_sqr_act(down_in, pre_act, cap)) return false;

    const ggml_tensor *w_up = nullptr, *b_up = nullptr, *x_up = nullptr;
    if (!match_linear(pre_act, w_up, b_up, x_up) || b_up != nullptr) return false;
    if (unwrap_single_view(x_up) != unwrap_single_view(expected_inp)) return false;
    if (!is_dense_projection(w_up, false) || !is_dense_projection(w_down, false)) return false;
    if (w_up->ne[1] != w_down->ne[0]) return false;

    out_w_up = w_up;
    out_w_down = w_down;
    out_ffn_size = static_cast<uint32_t>(w_up->ne[1]);
    out_cap_limit = cap;
    return true;
}

// Match Latent Shortcut Sparse MoE FFN with non-gated ReLU^2 routed & shared experts:
//   ADD(NonGatedReLUSqrFFN(ffn_norm_node),
//       MUL_MAT(latent_up, RMSNorm(SparseMoE_ReLUSqr(MUL_MAT(latent_down, shortcut), router(shortcut)), routed_norm)))
bool match_latent_shortcut_moe_ffn(const ggml_tensor* ffn_out,
                                   const ggml_tensor* ffn_norm_node,
                                   MatchedMoeFfn& out,
                                   const ggml_tensor*& out_shortcut_node) {
    out = MatchedMoeFfn{};
    out_shortcut_node = nullptr;
    const ggml_tensor* top_add = unwrap_single_view(ffn_out);
    if (!top_add || top_add->op != GGML_OP_ADD || !top_add->src[0] || !top_add->src[1]) return false;

    auto try_order = [&](const ggml_tensor* shexp_cand, const ggml_tensor* routed_cand) -> bool {
        // 1. Shared expert branch (non-gated ReLU^2 consuming ffn_norm_node)
        const ggml_tensor *su = nullptr, *sd = nullptr;
        uint32_t sffn = 0;
        float scap = 0.0f;
        if (!match_non_gated_relu_sqr_ffn(shexp_cand, ffn_norm_node, su, sd, sffn, scap)) return false;

        // 2. Latent up projection: MUL_MAT(latent_up_w, normed_latent)
        const ggml_tensor *w_lat_up = nullptr, *b_lat_up = nullptr, *normed_lat = nullptr;
        if (!match_linear(unwrap_single_view(routed_cand), w_lat_up, b_lat_up, normed_lat) ||
            b_lat_up != nullptr || !is_dense_projection(w_lat_up, false)) {
            return false;
        }
        const uint32_t latent_dim = static_cast<uint32_t>(w_lat_up->ne[0]);
        if (latent_dim == 0 || (latent_dim % 64u) != 0) return false;

        // 3. Routed RMSNorm: MUL(RMS_NORM(moe_sum, eps), routed_norm_w)
        const ggml_tensor *moe_sum = nullptr, *r_nw = nullptr;
        float r_neps = 1e-5f;
        if (!match_rmsnorm_mul(unwrap_single_view(normed_lat), moe_sum, r_nw, r_neps)) return false;
        if (static_cast<uint32_t>(r_nw->ne[0]) != latent_dim) return false;

        // 4. Expert ADD tree -> experts_3d [latent_dim, top_k, M]
        const ggml_tensor* experts_3d = nullptr;
        uint32_t view_cnt = 0;
        if (!collect_moe_expert_views(unwrap_single_view(moe_sum), experts_3d, view_cnt) ||
            !experts_3d || view_cnt == 0 || static_cast<uint32_t>(experts_3d->ne[1]) != view_cnt) {
            return false;
        }

        // 5. Weighted multiply: experts_3d = MUL(down_node, weights_node)
        if (experts_3d->op != GGML_OP_MUL || !experts_3d->src[0] || !experts_3d->src[1]) return false;
        const ggml_tensor *down_node = nullptr, *weights_node = nullptr;
        if (experts_3d->src[0]->op == GGML_OP_MUL_MAT_ID) {
            down_node = experts_3d->src[0];
            weights_node = experts_3d->src[1];
        } else if (experts_3d->src[1]->op == GGML_OP_MUL_MAT_ID) {
            down_node = experts_3d->src[1];
            weights_node = experts_3d->src[0];
        } else {
            return false;
        }

        // 6. Expert down projection: MUL_MAT_ID(down_exps_w, act, sel_ids)
        if (!down_node->src[0] || !down_node->src[1] || !down_node->src[2]) return false;
        const ggml_tensor* down_w = down_node->src[0];
        const ggml_tensor* sel_ids = down_node->src[2];
        if (!is_leaf_weight(down_w) || !is_quantized_mm_weight(down_w) || down_w->ne[2] < 2) return false;
        if (static_cast<uint32_t>(down_w->ne[1]) != latent_dim) return false;
        const uint32_t n_experts = static_cast<uint32_t>(down_w->ne[2]);
        const uint32_t ffn_exp_size = static_cast<uint32_t>(down_w->ne[0]);
        if (view_cnt > n_experts) return false;

        // 7. Non-gated ReLU^2 activation -> expert up projection: MUL_MAT_ID(up_exps_w, latent_in, sel_ids)
        const ggml_tensor* up_node = nullptr;
        float rcap = 0.0f;
        if (!match_relu_sqr_act(down_node->src[1], up_node, rcap)) return false;
        if (!up_node || up_node->op != GGML_OP_MUL_MAT_ID ||
            !up_node->src[0] || !up_node->src[1] || up_node->src[2] != sel_ids) {
            return false;
        }
        const ggml_tensor* up_w = up_node->src[0];
        if (!is_leaf_weight(up_w) || !is_quantized_mm_weight(up_w)) return false;
        if (static_cast<uint32_t>(up_w->ne[0]) != latent_dim ||
            static_cast<uint32_t>(up_w->ne[1]) != ffn_exp_size ||
            static_cast<uint32_t>(up_w->ne[2]) != n_experts) {
            return false;
        }

        // 8. Latent down projection: MUL_MAT(latent_down_w, shortcut_node)
        const ggml_tensor *w_lat_dn = nullptr, *b_lat_dn = nullptr, *shortcut = nullptr;
        if (!match_linear(strip_views(up_node->src[1], /*strip_cont=*/true), w_lat_dn, b_lat_dn, shortcut) ||
            b_lat_dn != nullptr || !is_dense_projection(w_lat_dn, false)) {
            return false;
        }
        if (static_cast<uint32_t>(w_lat_dn->ne[1]) != latent_dim) return false;

        // 9. Routing weights trace (supports both score-space and logit-space exp_probs_b)
        const ggml_tensor* wcur = unwrap_single_view(weights_node);
        if (!wcur) return false;
        float w_scale = 1.0f;
        bool norm_w = false;
        float norm_eps = 0.0f;
        float clamp_min = 6.103515625e-5f;
        if (wcur->op == GGML_OP_SCALE && wcur->src[0]) {
            w_scale = op_param_f32(wcur, 0);
            wcur = unwrap_single_view(wcur->src[0]);
        }
        if (wcur && wcur->op == GGML_OP_DIV && wcur->src[0] && wcur->src[1]) {
            const ggml_tensor* num = unwrap_single_view(wcur->src[0]);
            const ggml_tensor* den = unwrap_single_view(wcur->src[1]);
            const ggml_tensor* sum_node = nullptr;
            if (den && den->op == GGML_OP_CLAMP && den->src[0]) {
                clamp_min = op_param_f32(den, 0);
                sum_node = unwrap_single_view(den->src[0]);
            } else if (den && den->op == GGML_OP_SCALE && den->src[0]) {
                norm_eps = op_param_f32(den, 1);
                sum_node = unwrap_single_view(den->src[0]);
            } else if (den && den->op == GGML_OP_SUM_ROWS) {
                sum_node = den;
            }
            if (!sum_node || sum_node->op != GGML_OP_SUM_ROWS || unwrap_single_view(sum_node->src[0]) != num) {
                return false;
            }
            norm_w = true;
            wcur = num;
        }
        bool post_topk_softmax = false;
        if (wcur && wcur->op == GGML_OP_SOFT_MAX && wcur->src[0]) {
            post_topk_softmax = true;
            wcur = unwrap_single_view(wcur->src[0]);
        }
        if (!wcur || wcur->op != GGML_OP_GET_ROWS || wcur->src[1] != sel_ids) return false;
        const ggml_tensor* probs_node = unwrap_single_view(wcur->src[0]);
        if (!probs_node) return false;

        const ggml_tensor* sel_op = unwrap_single_view(sel_ids);
        const ggml_tensor* sel_probs = nullptr;
        if (sel_op && sel_op->op == GGML_OP_ARGSORT && sel_op->src[0] &&
            op_param_i32(sel_op, 0) == static_cast<int32_t>(GGML_SORT_ORDER_DESC)) {
            sel_probs = unwrap_single_view(sel_op->src[0]);
        } else if (sel_op && sel_op->op == GGML_OP_TOP_K && sel_op->src[0]) {
            sel_probs = unwrap_single_view(sel_op->src[0]);
        } else {
            return false;
        }

        const ggml_tensor* exp_probs_b = nullptr;
        bool bias_on_logits = false;
        const ggml_tensor* logit_bias_base = nullptr;
        if (sel_probs != probs_node) {
            if (!sel_probs || sel_probs->op != GGML_OP_ADD || !sel_probs->src[0] || !sel_probs->src[1]) {
                return false;
            }
            if (unwrap_single_view(sel_probs->src[0]) == probs_node && is_leaf_weight(sel_probs->src[1])) {
                exp_probs_b = sel_probs->src[1];
            } else if (unwrap_single_view(sel_probs->src[1]) == probs_node && is_leaf_weight(sel_probs->src[0])) {
                exp_probs_b = sel_probs->src[0];
            } else if (is_leaf_weight(sel_probs->src[1])) {
                exp_probs_b = sel_probs->src[1];
                logit_bias_base = unwrap_single_view(sel_probs->src[0]);
                bias_on_logits = true;
            } else if (is_leaf_weight(sel_probs->src[0])) {
                exp_probs_b = sel_probs->src[0];
                logit_bias_base = unwrap_single_view(sel_probs->src[1]);
                bias_on_logits = true;
            } else {
                return false;
            }
        }

        MoeGatingFunc gfunc = MoeGatingFunc::Softmax;
        const ggml_tensor* logits_node = nullptr;
        if (post_topk_softmax) {
            gfunc = MoeGatingFunc::SoftmaxWeight;
            logits_node = probs_node;
        } else if (probs_node->op == GGML_OP_SOFT_MAX && probs_node->src[0]) {
            gfunc = MoeGatingFunc::Softmax;
            logits_node = unwrap_single_view(probs_node->src[0]);
        } else if (probs_node->op == GGML_OP_UNARY &&
                   ggml_get_unary_op(probs_node) == GGML_UNARY_OP_SIGMOID &&
                   probs_node->src[0]) {
            gfunc = MoeGatingFunc::Sigmoid;
            logits_node = unwrap_single_view(probs_node->src[0]);
        } else {
            return false;
        }
        if (bias_on_logits && logit_bias_base != logits_node) return false;

        const ggml_tensor *wg_inp = nullptr, *bg_inp = nullptr, *xg_inp = nullptr;
        if (!match_linear(logits_node, wg_inp, bg_inp, xg_inp) || bg_inp != nullptr) return false;
        if (unwrap_single_view(xg_inp) != unwrap_single_view(shortcut)) return false;
        if (static_cast<uint32_t>(wg_inp->ne[1]) != n_experts) return false;

        out.gate_inp_w = wg_inp;
        out.exp_probs_b = exp_probs_b;
        out.up_exps_w = up_w;
        out.down_exps_w = down_w;
        out.n_experts = n_experts;
        out.top_k = view_cnt;
        out.ffn_exp_size = ffn_exp_size;
        out.gating_func = gfunc;
        out.normalize_weights = norm_w;
        out.router_bias_on_logits = bias_on_logits;
        out.norm_eps = norm_eps;
        out.clamp_min = clamp_min;
        out.weights_scale = w_scale;
        out.latent_down_w = w_lat_dn;
        out.routed_norm_w = r_nw;
        out.routed_norm_eps = r_neps;
        out.latent_up_w = w_lat_up;
        out.latent_dim = latent_dim;
        out.is_non_gated_relu_sqr = true;
        out.relu_cap_limit = rcap;
        out.has_shared_expert = true;
        out.shexp_is_non_gated_relu_sqr = true;
        out.shexp_relu_cap_limit = scap;
        out.shexp_up_w = su;
        out.shexp_down_w = sd;
        out.ffn_shexp_size = sffn;
        out_shortcut_node = unwrap_single_view(shortcut);
        return true;
    };

    return try_order(top_add->src[0], top_add->src[1]) || try_order(top_add->src[1], top_add->src[0]);
}

struct GdnRsNodeMaps {
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> fill_node;
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> get_rows_node;
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> cpy_dst_node;
};

// Match Gated DeltaProduct (GDP, multi-step Householder recurrent attention) branch ending at `attn_out`:
//   wo -> MUL(RESHAPE(RMS_NORM(RESHAPE(MUL(gdn_view, SILU(wg)), [v, h, M]), eps), [h*v, M]), ssm_norm)
//   where GATED_DELTA_NET consumes padded (q, k, v, g, beta, state) from k=4 SSM_CONV(CONCAT(wq, wk, wv)).
bool match_gdp_attention_branch(const ggml_tensor* attn_out,
                                const ggml_tensor* norm_inp,
                                const GdnRsNodeMaps& rs_maps,
                                MatchedLlmLayer& layer) {
    // 1. Output projection: MUL_MAT(wo, post_norm)
    const ggml_tensor *wo = nullptr, *bo = nullptr, *post_norm = nullptr;
    if (!match_linear(unwrap_single_view(attn_out), wo, bo, post_norm) ||
        bo != nullptr || !is_dense_projection(wo, false)) {
        return false;
    }

    // 2. MUL(RESHAPE(RMS_NORM(RESHAPE(gated, [v, h, M]), eps), [h*v, M]), ssm_norm [h*v])
    const ggml_tensor* pn = unwrap_single_view(post_norm);
    if (!pn || pn->op != GGML_OP_MUL || !pn->src[0] || !pn->src[1]) return false;
    const ggml_tensor* rn = nullptr;
    const ggml_tensor* ssm_norm_w = nullptr;
    const ggml_tensor* s0 = unwrap_single_view(pn->src[0]);
    const ggml_tensor* s1 = unwrap_single_view(pn->src[1]);
    if (s0 && s0->op == GGML_OP_RMS_NORM && is_leaf_weight(pn->src[1])) {
        rn = s0;
        ssm_norm_w = pn->src[1];
    } else if (s1 && s1->op == GGML_OP_RMS_NORM && is_leaf_weight(pn->src[0])) {
        rn = s1;
        ssm_norm_w = pn->src[0];
    } else {
        return false;
    }
    if (ssm_norm_w->type != GGML_TYPE_F32 || !rn->src[0]) return false;
    const float norm_eps = op_param_f32(rn, 0);
    const uint32_t v = static_cast<uint32_t>(rn->ne[0]);
    const uint32_t h = static_cast<uint32_t>(rn->ne[1]);
    if (v == 0 || h == 0 || static_cast<uint32_t>(ssm_norm_w->ne[0]) != h * v) return false;
    if (static_cast<uint32_t>(wo->ne[0]) != h * v) return false;

    // 3. Pre-norm gate: MUL(gdn_out_cont, SILU(MUL_MAT(wg, norm_inp)))
    const ggml_tensor* gated = unwrap_single_view(rn->src[0]);
    if (!gated || gated->op != GGML_OP_MUL || !gated->src[0] || !gated->src[1]) return false;
    const ggml_tensor* gate_silu = nullptr;
    const ggml_tensor* gdn_cont = nullptr;
    const ggml_tensor* g0 = unwrap_single_view(gated->src[0]);
    const ggml_tensor* g1 = unwrap_single_view(gated->src[1]);
    if (g0 && g0->op == GGML_OP_UNARY && ggml_get_unary_op(g0) == GGML_UNARY_OP_SILU) {
        gate_silu = g0;
        gdn_cont = gated->src[1];
    } else if (g1 && g1->op == GGML_OP_UNARY && ggml_get_unary_op(g1) == GGML_UNARY_OP_SILU) {
        gate_silu = g1;
        gdn_cont = gated->src[0];
    } else {
        return false;
    }
    const ggml_tensor *wg = nullptr, *bg = nullptr, *xg = nullptr;
    if (!match_linear(strip_views(gate_silu->src[0], /*strip_cont=*/true), wg, bg, xg) ||
        bg != nullptr || !is_dense_projection(wg, false)) {
        return false;
    }
    if (unwrap_single_view(xg) != unwrap_single_view(norm_inp) ||
        static_cast<uint32_t>(wg->ne[1]) != h * v) {
        return false;
    }

    // 4. Trace GATED_DELTA_NET node
    const ggml_tensor* gdn = strip_views(gdn_cont, /*strip_cont=*/true);
    if (!gdn || gdn->op != GGML_OP_GATED_DELTA_NET || op_param_i32(gdn, 1) != 0) return false;
    if (!gdn->src[0] || !gdn->src[1] || !gdn->src[2] || !gdn->src[3] || !gdn->src[4] || !gdn->src[5]) {
        return false;
    }
    const uint32_t d = static_cast<uint32_t>(gdn->src[0]->ne[0]);
    if (d != 128u || static_cast<uint32_t>(gdn->src[0]->ne[1]) != h || v > d) return false;
    const uint32_t t_r = static_cast<uint32_t>(std::max<int64_t>(1, gdn->src[0]->ne[2]));
    const uint32_t n_seqs = static_cast<uint32_t>(std::max<int64_t>(1, gdn->src[0]->ne[3]));

    // Q padding: PAD_EXT(q_l2, lp2 = r - 1)
    const ggml_tensor* q_pad = unwrap_single_view(gdn->src[0]);
    if (!q_pad || q_pad->op != GGML_OP_PAD || !q_pad->src[0]) return false;
    const int32_t lp2 = op_param_i32(q_pad, 4);
    if (lp2 < 1) return false;
    const uint32_t r = static_cast<uint32_t>(lp2 + 1);
    if ((t_r % r) != 0) return false;
    const uint32_t n_seq_tokens = t_r / r;

    // V padding: PAD(v_part, rp0 = d - v)
    const ggml_tensor* v_pad = unwrap_single_view(gdn->src[2]);
    if (!v_pad || v_pad->op != GGML_OP_PAD || !v_pad->src[0]) return false;
    if (static_cast<uint32_t>(op_param_i32(v_pad, 1)) != (d - v)) return false;

    // Q L2-norm: SCALE(RMS_NORM(q_part, l2_eps / d), 1/sqrt(d))
    float l2_eps = 1e-6f;
    const ggml_tensor* q_l2 = unwrap_single_view(q_pad->src[0]);
    if (q_l2 && q_l2->op == GGML_OP_SCALE && q_l2->src[0]) {
        const ggml_tensor* q_rn = unwrap_single_view(q_l2->src[0]);
        if (q_rn && q_rn->op == GGML_OP_RMS_NORM) {
            l2_eps = op_param_f32(q_rn, 0) * static_cast<float>(d);
        }
    }

    // 5. Trace state tensor & multi-slot rs metadata (supports both 4D [d,d,H,B] and 3D [d*d*H,K,B,1])
    const ggml_tensor* s_node = gdn->src[5];
    const bool s_is_3d = (op_param_i32(gdn, 0) == 0 && s_node->ne[0] == static_cast<int64_t>(d) * d * h &&
                          s_node->ne[2] == static_cast<int64_t>(n_seqs) && s_node->ne[3] == 1);
    if (s_is_3d) {
        if (s_node->ne[1] != 1) return false; // Multi-snapshot rollback (K>1) handled by fallback
        if (s_node->op == GGML_OP_PAD && s_node->src[0]) s_node = s_node->src[0];
    }
    const ggml_tensor* s_base = strip_views(s_node, /*strip_cont=*/true);
    if (s_base && s_base->op == GGML_OP_GET_ROWS) {
        s_base = strip_views(s_base->src[0], /*strip_cont=*/false);
    }
    if (!s_base || s_base->op != GGML_OP_NONE) return false;

    uint32_t rs_head = 0;
    int32_t rs_zero = -1;
    bool rs_in_place = true;
    const ggml_tensor* s_copy = nullptr;
    const size_t rec_row_bytes = static_cast<size_t>(s_base->nb[1]);
    if (rec_row_bytes > 0) {
        auto it_cpy = rs_maps.cpy_dst_node.find(s_base);
        if (it_cpy != rs_maps.cpy_dst_node.end() && it_cpy->second->src[1]) {
            rs_head = static_cast<uint32_t>(total_view_offset(it_cpy->second->src[1]) / rec_row_bytes);
        } else if (strip_views(s_node, /*strip_cont=*/false) == s_base) {
            rs_head = static_cast<uint32_t>(total_view_offset(s_node) / rec_row_bytes);
        }
        auto it_fill = rs_maps.fill_node.find(s_base);
        if (it_fill != rs_maps.fill_node.end() && it_fill->second->src[0] &&
            it_fill->second->src[0]->ne[0] > 0) {
            rs_zero = static_cast<int32_t>(total_view_offset(it_fill->second->src[0]) / rec_row_bytes);
        }
        auto it_gr = rs_maps.get_rows_node.find(s_base);
        if (it_gr != rs_maps.get_rows_node.end() && it_gr->second->src[1]) {
            const ggml_tensor* sc = it_gr->second->src[1];
            rs_in_place = (sc->ne[0] == 0);
            s_copy = strip_views(sc, /*strip_cont=*/false);
        }
    }

    // 6. Trace beta: SIGMOID(MUL_MAT(wbeta, norm_inp))
    const ggml_tensor* b_node = unwrap_single_view(gdn->src[4]);
    if (!b_node || b_node->op != GGML_OP_UNARY || ggml_get_unary_op(b_node) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    const ggml_tensor *wbeta = nullptr, *bbeta = nullptr, *xbeta = nullptr;
    if (!match_linear(strip_views(b_node->src[0], /*strip_cont=*/true), wbeta, bbeta, xbeta) ||
        bbeta != nullptr || !is_supported_mm_weight_type(wbeta->type)) {
        return false;
    }
    if (unwrap_single_view(xbeta) != unwrap_single_view(norm_inp) ||
        static_cast<uint32_t>(wbeta->ne[1]) != h * r) {
        return false;
    }

    // 7. Trace g: PAD(..., rp1 = r - 1) -> [optional CLAMP(decay_min, 0)] -> MUL(SOFTPLUS(ADD(MUL_MAT(walpha, x), dt_b)), ssm_a)
    const ggml_tensor* g_pad = unwrap_single_view(gdn->src[3]);
    if (!g_pad || g_pad->op != GGML_OP_PAD || !g_pad->src[0] ||
        static_cast<uint32_t>(op_param_i32(g_pad, 3)) != (r - 1u)) {
        return false;
    }
    const ggml_tensor* g_cur = unwrap_single_view(g_pad->src[0]);
    float decay_min = 0.0f;
    if (g_cur && g_cur->op == GGML_OP_CLAMP && g_cur->src[0]) {
        decay_min = op_param_f32(g_cur, 0);
        g_cur = unwrap_single_view(g_cur->src[0]);
    }
    if (!g_cur || g_cur->op != GGML_OP_MUL || !g_cur->src[0] || !g_cur->src[1]) return false;
    const ggml_tensor *sp = nullptr, *ssm_a = nullptr;
    if (g_cur->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(g_cur->src[0]) == GGML_UNARY_OP_SOFTPLUS &&
        is_leaf_weight(g_cur->src[1])) {
        sp = g_cur->src[0];
        ssm_a = g_cur->src[1];
    } else if (g_cur->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(g_cur->src[1]) == GGML_UNARY_OP_SOFTPLUS &&
               is_leaf_weight(g_cur->src[0])) {
        sp = g_cur->src[1];
        ssm_a = g_cur->src[0];
    } else {
        return false;
    }
    const ggml_tensor* ab = sp->src[0];
    if (!ab || ab->op != GGML_OP_ADD || !ab->src[0] || !ab->src[1]) return false;
    const ggml_tensor *alpha_lin = nullptr, *dt_bias = nullptr;
    if (is_leaf_weight(ab->src[1])) {
        alpha_lin = ab->src[0];
        dt_bias = ab->src[1];
    } else if (is_leaf_weight(ab->src[0])) {
        alpha_lin = ab->src[1];
        dt_bias = ab->src[0];
    } else {
        return false;
    }
    const ggml_tensor *walpha = nullptr, *balpha = nullptr, *xalpha = nullptr;
    if (!match_linear(strip_views(alpha_lin, /*strip_cont=*/true), walpha, balpha, xalpha) ||
        balpha != nullptr || !is_supported_mm_weight_type(walpha->type)) {
        return false;
    }
    if (unwrap_single_view(xalpha) != unwrap_single_view(norm_inp) ||
        static_cast<uint32_t>(walpha->ne[1]) != h) {
        return false;
    }

    // 8. Trace SSM_CONV + SILU + conv_states_all + CONCAT(CONCAT(wq, wk), wv) from v_pad->src[0]
    const ggml_tensor* silu_conv = strip_views(v_pad->src[0], /*strip_cont=*/true);
    if (!silu_conv || silu_conv->op != GGML_OP_UNARY ||
        ggml_get_unary_op(silu_conv) != GGML_UNARY_OP_SILU || !silu_conv->src[0]) {
        return false;
    }
    const ggml_tensor* ssm_conv = unwrap_single_view(silu_conv->src[0]);
    if (!ssm_conv || ssm_conv->op != GGML_OP_SSM_CONV || !ssm_conv->src[0] || !ssm_conv->src[1]) {
        return false;
    }
    const ggml_tensor* conv_w = ssm_conv->src[1];
    const uint32_t conv_k = static_cast<uint32_t>(conv_w->ne[0]);
    const uint32_t channels = h * (d + r * (d + v));
    if (conv_k != 4u || static_cast<uint32_t>(conv_w->ne[1]) != channels) return false;

    const ggml_tensor* conv_in = strip_views(ssm_conv->src[0], /*strip_cont=*/true);
    if (!conv_in || conv_in->op != GGML_OP_CONCAT || !conv_in->src[0] || !conv_in->src[1]) return false;

    const ggml_tensor* cs_base = strip_views(conv_in->src[0], /*strip_cont=*/true);
    if (cs_base && cs_base->op == GGML_OP_GET_ROWS) {
        cs_base = strip_views(cs_base->src[0], /*strip_cont=*/false);
    }
    if (!cs_base || cs_base->op != GGML_OP_NONE) return false;

    const ggml_tensor* cat_qkv = strip_views(conv_in->src[1], /*strip_cont=*/true);
    if (!cat_qkv || cat_qkv->op != GGML_OP_CONCAT || !cat_qkv->src[0] || !cat_qkv->src[1]) return false;
    const ggml_tensor* cat_qk = strip_views(cat_qkv->src[0], /*strip_cont=*/true);
    if (!cat_qk || cat_qk->op != GGML_OP_CONCAT || !cat_qk->src[0] || !cat_qk->src[1]) return false;

    const ggml_tensor *wq = nullptr, *bq = nullptr, *xq = nullptr;
    const ggml_tensor *wk = nullptr, *bk = nullptr, *xk = nullptr;
    const ggml_tensor *wv = nullptr, *bv = nullptr, *xv = nullptr;
    if (!match_linear(strip_views(cat_qk->src[0], /*strip_cont=*/true), wq, bq, xq) || bq != nullptr) return false;
    if (!match_linear(strip_views(cat_qk->src[1], /*strip_cont=*/true), wk, bk, xk) || bk != nullptr) return false;
    if (!match_linear(strip_views(cat_qkv->src[1], /*strip_cont=*/true), wv, bv, xv) || bv != nullptr) return false;
    if (!is_dense_projection(wq, false) || !is_dense_projection(wk, false) || !is_dense_projection(wv, false)) {
        return false;
    }
    if (unwrap_single_view(xq) != unwrap_single_view(norm_inp) ||
        unwrap_single_view(xk) != unwrap_single_view(norm_inp) ||
        unwrap_single_view(xv) != unwrap_single_view(norm_inp)) {
        return false;
    }
    if (static_cast<uint32_t>(wq->ne[1]) != h * d ||
        static_cast<uint32_t>(wk->ne[1]) != h * d * r ||
        static_cast<uint32_t>(wv->ne[1]) != h * v * r) {
        return false;
    }

    layer.is_gdp = true;
    layer.gdp.wq = wq;
    layer.gdp.wk = wk;
    layer.gdp.wv = wv;
    layer.gdp.wg = wg;
    layer.gdp.wo = wo;
    layer.gdp.conv_w = conv_w;
    layer.gdp.walpha = walpha;
    layer.gdp.wbeta = wbeta;
    layer.gdp.ssm_a = ssm_a;
    layer.gdp.dt_bias = dt_bias;
    layer.gdp.ssm_norm = ssm_norm_w;
    layer.gdp.conv_states_all = cs_base;
    layer.gdp.ssm_states_all = s_base;
    layer.gdp.s_copy = s_copy;
    layer.gdp.num_heads = h;
    layer.gdp.state_dim = d;
    layer.gdp.val_dim = v;
    layer.gdp.householder = r;
    layer.gdp.conv_kernel = conv_k;
    layer.gdp.n_seqs = n_seqs;
    layer.gdp.n_seq_tokens = n_seq_tokens;
    layer.gdp.rs_head = rs_head;
    layer.gdp.rs_zero = rs_zero;
    layer.gdp.rs_in_place = rs_in_place;
    layer.gdp.norm_eps = norm_eps;
    layer.gdp.l2_eps = l2_eps;
    layer.gdp.decay_min = decay_min;
    return true;
}

// Match GDN (Gated DeltaNet) Linear Attention branch ending at `attn_out` (before Residual Add 1)
bool match_gdn_attention_branch(const ggml_tensor* attn_out,
                                const ggml_tensor* norm_inp,
                                const GdnRsNodeMaps& rs_maps,
                                MatchedLlmLayer& layer,
                                bool native_projection = false) {
    // 1. ssm_out projection: [RESHAPE_2D(]MUL_MAT(ssm_out, final_output)[)]
    const ggml_tensor *wout = nullptr, *bout = nullptr, *out_in = nullptr;
    if (!match_linear(unwrap_single_view(attn_out), wout, bout, out_in)) return false;
    if (bout != nullptr || !is_dense_projection(wout, native_projection)) return false;
    layer.gdn_wout = wout;

    // 2. Gated RMSNorm over each value head, then flatten for the projection.
    const ggml_tensor* gated_mul = unwrap_flatten(out_in);
    if (!gated_mul || gated_mul->op != GGML_OP_MUL || !gated_mul->src[0] || !gated_mul->src[1]) {
        return false;
    }
    const ggml_tensor* gate_z = nullptr;
    const ggml_tensor* norm_o = nullptr;
    auto is_gdn_z_act = [](const ggml_tensor* t, bool& is_sig) -> bool {
        if (!t || t->op != GGML_OP_UNARY) return false;
        auto uop = ggml_get_unary_op(t);
        if (uop == GGML_UNARY_OP_SILU) { is_sig = false; return true; }
        if (uop == GGML_UNARY_OP_SIGMOID) { is_sig = true; return true; }
        return false;
    };
    bool z_is_sigmoid = false;
    if (is_gdn_z_act(gated_mul->src[0], z_is_sigmoid)) {
        gate_z = gated_mul->src[0];
        norm_o = gated_mul->src[1];
    } else if (is_gdn_z_act(gated_mul->src[1], z_is_sigmoid)) {
        gate_z = gated_mul->src[1];
        norm_o = gated_mul->src[0];
    } else {
        return false;
    }
    layer.gdn_output_gate_sigmoid = z_is_sigmoid;

    const ggml_tensor* gdn_o_view = nullptr;
    const ggml_tensor* ssm_norm_w = nullptr;
    float ssm_norm_eps = 1e-6f;
    if (!ggml_are_same_shape(norm_o, gate_z) ||
        !match_rmsnorm_mul(norm_o, gdn_o_view, ssm_norm_w, ssm_norm_eps)) return false;
    layer.gdn_ssm_norm = ssm_norm_w;
    layer.gdn_norm_eps = ssm_norm_eps;

    // 3. z projection: gate_z->src[0] -> view -> MUL_MAT(wqkv_gate OR merged wqkv_z, norm_inp)
    const ggml_tensor *wz = nullptr, *bz = nullptr, *xz = nullptr;
    const ggml_tensor* z_mm = strip_views(gate_z->src[0], /*strip_cont=*/true);
    if (!match_linear(z_mm, wz, bz, xz)) return false;
    if (bz != nullptr || !is_dense_projection(wz, native_projection)) return false;
    if (unwrap_single_view(xz) != unwrap_single_view(norm_inp)) return false;
    layer.gdn_wz = wz;

    // 4. GATED_DELTA_NET node (both standard n_pend == 0 and native rs_replay n_pend > 0!)
    const ggml_tensor* gdn = unwrap_single_view(gdn_o_view);
    if (!gdn || gdn->op != GGML_OP_GATED_DELTA_NET) return false;
    const int32_t replay_n_pend = op_param_i32(gdn, 1);
    if (replay_n_pend < 0) return false;
    if (replay_n_pend > 0) {
        if (!gdn->src[6] || !gdn->src[7] || !gdn->src[8] || !gdn->src[9]) return false;
        auto unwrap_rs_base = [](const ggml_tensor* t) -> const ggml_tensor* {
            const ggml_tensor* b = strip_views(t, /*strip_cont=*/true);
            if (b && b->op == GGML_OP_GET_ROWS) {
                b = strip_views(b->src[0], /*strip_cont=*/false);
            }
            return (b && b->op == GGML_OP_NONE) ? b : nullptr;
        };
        const ggml_tensor* spk_b = unwrap_rs_base(gdn->src[6]);
        const ggml_tensor* spv_b = unwrap_rs_base(gdn->src[7]);
        const ggml_tensor* spgb_b = unwrap_rs_base(gdn->src[8]);
        const ggml_tensor* rep_n_t = strip_views(gdn->src[9], /*strip_cont=*/false);
        if (!spk_b || !spv_b || !spgb_b || !rep_n_t || rep_n_t->type != GGML_TYPE_I32) {
            return false;
        }
        layer.gdn_is_replay = true;
        layer.gdn_replay_n_pend = static_cast<uint32_t>(replay_n_pend);
        layer.gdn_replay_keep = (op_param_i32(gdn, 2) != 0);
        layer.gdn_spk = spk_b;
        layer.gdn_spv = spv_b;
        layer.gdn_spgb = spgb_b;
        layer.gdn_rep_n = rep_n_t;
    }

    const ggml_tensor* q_l2 = gdn->src[0];
    const ggml_tensor* v_conv = gdn->src[2];
    const ggml_tensor* g_node = unwrap_single_view(gdn->src[3]);
    const ggml_tensor* b_node = unwrap_single_view(gdn->src[4]);
    const ggml_tensor* s_node = gdn->src[5];
    if (!q_l2 || !gdn->src[1] || !v_conv || !g_node || !b_node || !s_node ||
        gdn->src[1]->ne[0] != q_l2->ne[0] || v_conv->ne[0] != q_l2->ne[0] ||
        ssm_norm_w->ne[0] != v_conv->ne[0] || !ggml_are_same_shape(norm_o, v_conv)) return false;

    layer.gdn_head_dim = static_cast<uint32_t>(q_l2->ne[0]);
    layer.gdn_num_k_heads = static_cast<uint32_t>(q_l2->ne[1]);
    layer.gdn_num_v_heads = static_cast<uint32_t>(v_conv->ne[1]);
    layer.gdn_n_seq_tokens = static_cast<uint32_t>(std::max<int64_t>(1, q_l2->ne[2]));
    layer.gdn_n_seqs = static_cast<uint32_t>(std::max<int64_t>(1, q_l2->ne[3]));

    // 5. Trace ssm_states_all and multi-slot rs_head / rs_zero / s_copy / in_place metadata!
    // Supports both legacy 4D state [d, d, H, B] and ggml 0.13.1 3D snapshot state [d*d*H, K, B, 1].
    const ggml_tensor* s_node_raw = s_node;
    const bool s_is_3d = (op_param_i32(gdn, 0) == 0 &&
                          s_node->ne[0] == static_cast<int64_t>(layer.gdn_head_dim) * layer.gdn_head_dim * layer.gdn_num_v_heads &&
                          s_node->ne[2] == static_cast<int64_t>(layer.gdn_n_seqs) && s_node->ne[3] == 1);
    if (s_is_3d) {
        if (s_node->ne[1] != 1) return false; // Multi-snapshot rollback (K>1) handled by fallback
        if (s_node->op == GGML_OP_PAD && s_node->src[0]) s_node_raw = s_node->src[0];
    }
    const ggml_tensor* s_base = strip_views(s_node_raw, /*strip_cont=*/true);
    if (s_base && s_base->op == GGML_OP_GET_ROWS) {
        s_base = strip_views(s_base->src[0], /*strip_cont=*/false);
    }
    if (!s_base || s_base->op != GGML_OP_NONE) return false;
    layer.gdn_ssm_states_all = s_base;

    const size_t rec_row_bytes = static_cast<size_t>(s_base->nb[1]);
    if (rec_row_bytes > 0) {
        auto it_cpy = rs_maps.cpy_dst_node.find(s_base);
        if (it_cpy != rs_maps.cpy_dst_node.end() && it_cpy->second->src[1]) {
            layer.gdn_rs_head = static_cast<uint32_t>(total_view_offset(it_cpy->second->src[1]) / rec_row_bytes);
        } else if (strip_views(s_node_raw, /*strip_cont=*/false) == s_base) {
            layer.gdn_rs_head = static_cast<uint32_t>(total_view_offset(s_node_raw) / rec_row_bytes);
        }

        auto it_fill = rs_maps.fill_node.find(s_base);
        if (it_fill != rs_maps.fill_node.end() && it_fill->second->src[0] &&
            it_fill->second->src[0]->ne[0] > 0) {
            layer.gdn_rs_zero = static_cast<int32_t>(total_view_offset(it_fill->second->src[0]) / rec_row_bytes);
        }

        auto it_gr = rs_maps.get_rows_node.find(s_base);
        if (it_gr != rs_maps.get_rows_node.end() && it_gr->second->src[1]) {
            const ggml_tensor* sc = it_gr->second->src[1];
            layer.gdn_rs_in_place = (sc->ne[0] == 0);
            layer.gdn_s_copy = strip_views(sc, /*strip_cont=*/false);
        }
    }

    // 6. Trace beta: SIGMOID(MUL_MAT(ssm_beta, norm_inp))
    if (b_node->op != GGML_OP_UNARY || ggml_get_unary_op(b_node) != GGML_UNARY_OP_SIGMOID) return false;
    const ggml_tensor *wb = nullptr, *bb = nullptr, *xb = nullptr;
    if (!match_linear(strip_views(b_node->src[0], /*strip_cont=*/true), wb, bb, xb)) return false;
    if (bb != nullptr || !(native_projection ? is_dense_projection(wb, true) : is_supported_mm_weight_type(wb->type))) return false;
    if (unwrap_single_view(xb) != unwrap_single_view(norm_inp)) return false;
    layer.gdn_wbeta = wb;

    // 7. Trace gate: MUL(SOFTPLUS(ADD(MUL_MAT(ssm_alpha, norm_inp), ssm_dt)), ssm_a)
    if (g_node->op != GGML_OP_MUL || !g_node->src[0] || !g_node->src[1]) return false;
    const ggml_tensor* sp = nullptr;
    const ggml_tensor* ssm_a = nullptr;
    if (g_node->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(g_node->src[0]) == GGML_UNARY_OP_SOFTPLUS &&
        is_leaf_weight(g_node->src[1])) {
        sp = g_node->src[0];
        ssm_a = g_node->src[1];
    } else if (g_node->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(g_node->src[1]) == GGML_UNARY_OP_SOFTPLUS &&
               is_leaf_weight(g_node->src[0])) {
        sp = g_node->src[1];
        ssm_a = g_node->src[0];
    } else {
        return false;
    }
    layer.gdn_ssm_a = ssm_a;

    const ggml_tensor* alpha_biased = sp->src[0];
    if (!alpha_biased || alpha_biased->op != GGML_OP_ADD) return false;
    const ggml_tensor* alpha_lin = nullptr;
    const ggml_tensor* dt_bias = nullptr;
    if (is_leaf_weight(alpha_biased->src[1])) {
        alpha_lin = alpha_biased->src[0];
        dt_bias = alpha_biased->src[1];
    } else if (is_leaf_weight(alpha_biased->src[0])) {
        alpha_lin = alpha_biased->src[1];
        dt_bias = alpha_biased->src[0];
    } else {
        return false;
    }
    layer.gdn_dt_bias = dt_bias;

    const ggml_tensor *wa = nullptr, *ba = nullptr, *xa = nullptr;
    if (!match_linear(strip_views(alpha_lin, /*strip_cont=*/true), wa, ba, xa)) return false;
    if (ba != nullptr || !(native_projection ? is_dense_projection(wa, true) : is_supported_mm_weight_type(wa->type))) return false;
    if (unwrap_single_view(xa) != unwrap_single_view(norm_inp)) return false;
    if (wa == wb && static_cast<uint32_t>(wa->ne[1]) == 2u * layer.gdn_num_v_heads) {
        layer.gdn_wbeta_alpha = wa;
        layer.gdn_wbeta = nullptr;
        layer.gdn_walpha = nullptr;
    } else {
        layer.gdn_walpha = wa;
    }

    // 8. Trace SSM_CONV + SILU + qkv_mixed + conv_states_all from v_conv
    const ggml_tensor* silu_conv = strip_views(v_conv, /*strip_cont=*/true);
    if (!silu_conv || silu_conv->op != GGML_OP_UNARY ||
        ggml_get_unary_op(silu_conv) != GGML_UNARY_OP_SILU) {
        return false;
    }
    const ggml_tensor* ssm_conv = silu_conv->src[0];
    if (!ssm_conv || ssm_conv->op != GGML_OP_SSM_CONV || !ssm_conv->src[0] || !ssm_conv->src[1]) {
        return false;
    }
    layer.gdn_conv_w = ssm_conv->src[1];
    layer.gdn_conv_kernel = static_cast<uint32_t>(layer.gdn_conv_w->ne[0]);
    if (layer.gdn_conv_kernel != 4u) return false;

    // ssm_conv->src[0]:
    //   - Standard: CONCAT(conv_states, TRANSPOSE(qkv_mixed), dim=0)
    //   - rs_replay: CONT(TRANSPOSE(CONCAT(GET_ROWS(hist, rep_cols_r), qkv_mixed, dim=1)))
    const ggml_tensor* conv_in = strip_views(ssm_conv->src[0], /*strip_cont=*/true);
    if (!conv_in || conv_in->op != GGML_OP_CONCAT || !conv_in->src[0] || !conv_in->src[1]) {
        return false;
    }
    const ggml_tensor* cs_base = strip_views(conv_in->src[0], /*strip_cont=*/true);
    if (layer.gdn_is_replay && cs_base && cs_base->op == GGML_OP_GET_ROWS && cs_base->src[1]) {
        layer.gdn_rep_cols = strip_views(cs_base->src[1], /*strip_cont=*/false);
        cs_base = strip_views(cs_base->src[0], /*strip_cont=*/true);
    }
    if (cs_base && cs_base->op == GGML_OP_GET_ROWS) {
        cs_base = strip_views(cs_base->src[0], /*strip_cont=*/false);
    }
    if (!cs_base || cs_base->op != GGML_OP_NONE) return false;
    layer.gdn_conv_states_all = cs_base;

    const ggml_tensor *wqkv = nullptr, *bqkv = nullptr, *xqkv = nullptr;
    if (!match_linear(strip_views(conv_in->src[1], /*strip_cont=*/true), wqkv, bqkv, xqkv)) return false;
    if (bqkv != nullptr || !is_dense_projection(wqkv, native_projection)) return false;
    if (unwrap_single_view(xqkv) != unwrap_single_view(norm_inp)) return false;
    const uint32_t conv_dim = layer.gdn_head_dim * layer.gdn_num_k_heads * 2u +
                              layer.gdn_head_dim * layer.gdn_num_v_heads;
    const uint32_t val_dim = layer.gdn_head_dim * layer.gdn_num_v_heads;
    if (wqkv == layer.gdn_wz && static_cast<uint32_t>(wqkv->ne[1]) == conv_dim + val_dim) {
        layer.gdn_wqkv_z = wqkv;
        layer.gdn_wqkv = nullptr;
        layer.gdn_wz = nullptr;
    } else {
        layer.gdn_wqkv = wqkv;
    }

    // Validate CV84X6 GDN kernel constraints
    if (layer.gdn_head_dim != 128u || (layer.gdn_num_v_heads % 4u) != 0 ||
        layer.gdn_num_k_heads == 0 || (layer.gdn_num_v_heads % layer.gdn_num_k_heads) != 0) {
        return false;
    }

    layer.is_gdn = true;
    return true;
}

// Match Gated Causal Short Convolution (shortconv) branch ending at `attn_out` (before Residual Add 1):
//   bcx = linear(in_proj, norm_inp) -> split views (b, c, x)
//   bx = transpose(mul(b, x)) -> concat(conv_state, bx, dim=0) [or pad(bx, d_conv, 0)]
//   conv_out = ssm_conv(bx_cat, conv_w) -> y = mul(c, conv_out) -> linear(out_proj, y)
bool match_shortconv_branch(const ggml_tensor* attn_out,
                            const ggml_tensor* norm_inp,
                            const GdnRsNodeMaps& rs_maps,
                            MatchedLlmLayer& layer,
                            bool native_projection = false) {
    // 2. Output projection: MUL_MAT(out_proj, y)
    const ggml_tensor *wout = nullptr, *bout = nullptr, *y_in = nullptr;
    if (!match_linear(attn_out, wout, bout, y_in)) return false;
    if (bout != nullptr || !is_dense_projection(wout, native_projection)) return false;

    const uint32_t hidden = static_cast<uint32_t>(wout->ne[0]);
    if (hidden == 0 || (hidden % 64u) != 0 || static_cast<uint32_t>(wout->ne[1]) != hidden) return false;

    // 3. Output gating: y = MUL(c, conv_out) (either operand order)
    const ggml_tensor* y_mul = unwrap_single_view(y_in);
    if (!y_mul || y_mul->op != GGML_OP_MUL || !y_mul->src[0] || !y_mul->src[1]) return false;

    const ggml_tensor* conv_out = nullptr;
    const ggml_tensor* c_view = nullptr;
    if (unwrap_single_view(y_mul->src[0])->op == GGML_OP_SSM_CONV) {
        conv_out = unwrap_single_view(y_mul->src[0]);
        c_view = y_mul->src[1];
    } else if (unwrap_single_view(y_mul->src[1])->op == GGML_OP_SSM_CONV) {
        conv_out = unwrap_single_view(y_mul->src[1]);
        c_view = y_mul->src[0];
    } else {
        return false;
    }

    if (!conv_out->src[0] || !conv_out->src[1]) return false;
    const ggml_tensor* conv_w = conv_out->src[1];
    if (!is_leaf_weight(conv_w) || conv_w->type != GGML_TYPE_F32) return false;
    const uint32_t l_cache = static_cast<uint32_t>(conv_w->ne[0]);
    if (l_cache < 2u || l_cache > 8u || static_cast<uint32_t>(conv_w->ne[1]) != hidden) return false;
    const uint32_t d_conv = l_cache - 1u;

    const uint32_t n_seq_tokens = static_cast<uint32_t>(std::max<int64_t>(1, conv_out->ne[1]));
    const uint32_t n_seqs = static_cast<uint32_t>(std::max<int64_t>(1, conv_out->ne[2]));

    // 4. Trace conv_out->src[0]: CONCAT(conv_rs, bx_t, dim=0) OR PAD(bx_t, d_conv, 0)
    const ggml_tensor* conv_in = strip_views(conv_out->src[0], /*strip_cont=*/true);
    const ggml_tensor* bx_mul = nullptr;
    const ggml_tensor* states_base = nullptr;
    uint32_t rs_head = 0;
    int32_t rs_zero = -1;
    bool rs_in_place = true;
    const ggml_tensor* s_copy = nullptr;

    if (conv_in && conv_in->op == GGML_OP_CONCAT && conv_in->src[0] && conv_in->src[1] &&
        op_param_i32(conv_in, 0) == 0) {
        const ggml_tensor* cs_node = conv_in->src[0];
        if (static_cast<uint32_t>(cs_node->ne[0]) != d_conv) return false;

        const ggml_tensor* cs_base = strip_views(cs_node, /*strip_cont=*/true);
        if (cs_base && cs_base->op == GGML_OP_GET_ROWS) {
            cs_base = strip_views(cs_base->src[0], /*strip_cont=*/false);
        }
        if (!cs_base || cs_base->op != GGML_OP_NONE) return false;
        states_base = cs_base;

        const size_t row_bytes = static_cast<size_t>(cs_base->nb[1]);
        if (row_bytes > 0) {
            auto it_cpy = rs_maps.cpy_dst_node.find(cs_base);
            if (it_cpy != rs_maps.cpy_dst_node.end() && it_cpy->second->src[1]) {
                rs_head = static_cast<uint32_t>(total_view_offset(it_cpy->second->src[1]) / row_bytes);
            } else if (strip_views(cs_node, /*strip_cont=*/false) == cs_base) {
                rs_head = static_cast<uint32_t>(total_view_offset(cs_node) / row_bytes);
            }

            auto it_fill = rs_maps.fill_node.find(cs_base);
            if (it_fill != rs_maps.fill_node.end() && it_fill->second->src[0] &&
                it_fill->second->src[0]->ne[0] > 0) {
                rs_zero = static_cast<int32_t>(total_view_offset(it_fill->second->src[0]) / row_bytes);
            }

            auto it_gr = rs_maps.get_rows_node.find(cs_base);
            if (it_gr != rs_maps.get_rows_node.end() && it_gr->second->src[1]) {
                const ggml_tensor* sc = it_gr->second->src[1];
                rs_in_place = (sc->ne[0] == 0);
                s_copy = strip_views(sc, /*strip_cont=*/false);
            }
        }
        bx_mul = strip_views(conv_in->src[1], /*strip_cont=*/true);
    } else if (conv_in && conv_in->op == GGML_OP_PAD && conv_in->src[0] &&
               static_cast<uint32_t>(op_param_i32(conv_in, 0)) == d_conv &&
               op_param_i32(conv_in, 1) == 0) {
        bx_mul = strip_views(conv_in->src[0], /*strip_cont=*/true);
    } else {
        return false;
    }

    // 5. bx_mul = MUL(b, x) where b, c, x are views at offsets 0, H*4, 2*H*4 of bcx = MUL_MAT(in_proj, norm_inp)
    if (!bx_mul || bx_mul->op != GGML_OP_MUL || !bx_mul->src[0] || !bx_mul->src[1]) return false;

    const ggml_tensor* bcx_c = strip_views(c_view, /*strip_cont=*/false);
    const ggml_tensor* bcx_0 = strip_views(bx_mul->src[0], /*strip_cont=*/false);
    const ggml_tensor* bcx_1 = strip_views(bx_mul->src[1], /*strip_cont=*/false);
    if (!bcx_c || bcx_c != bcx_0 || bcx_c != bcx_1) return false;

    const size_t off_c = total_view_offset(c_view);
    const size_t off_0 = total_view_offset(bx_mul->src[0]);
    const size_t off_1 = total_view_offset(bx_mul->src[1]);
    const size_t chunk_bytes = static_cast<size_t>(hidden) * sizeof(float);
    if (off_c != chunk_bytes) return false;
    if (!((off_0 == 0 && off_1 == 2u * chunk_bytes) || (off_1 == 0 && off_0 == 2u * chunk_bytes))) {
        return false;
    }

    const ggml_tensor *win = nullptr, *bin = nullptr, *xin = nullptr;
    if (!match_linear(bcx_c, win, bin, xin)) return false;
    if (bin != nullptr || !is_dense_projection(win, native_projection)) return false;
    if (unwrap_single_view(xin) != unwrap_single_view(norm_inp)) return false;
    if (static_cast<uint32_t>(win->ne[0]) != hidden ||
        static_cast<uint32_t>(win->ne[1]) != 3u * hidden) {
        return false;
    }

    layer.is_shortconv = true;
    layer.shortconv_in_proj = win;
    layer.shortconv_conv_w = conv_w;
    layer.shortconv_out_proj = wout;
    layer.shortconv_states_all = states_base;
    layer.shortconv_s_copy = s_copy;
    layer.shortconv_kernel = l_cache;
    layer.shortconv_n_seqs = n_seqs;
    layer.shortconv_n_seq_tokens = n_seq_tokens;
    layer.shortconv_rs_head = rs_head;
    layer.shortconv_rs_zero = rs_zero;
    layer.shortconv_rs_in_place = rs_in_place;
    return true;
}
// All passes operate on the same graph slice. The maps are request-local
// and must never become part of a cached graph or command image.
struct LlmMatcher {
    const ggml_cgraph* cgraph;
    MatchedLlmGraph& out;
    int max_node_idx, total_nodes, n_nodes;

    // Build maps:
    //   - base_cache_tensor -> SET_ROWS node (view_offs==0: KV cache & idx raw K writes)
    //   - base_cache_tensor -> SET_ROWS node (view_offs>0: QSA idx pooled key scatter)
    //   - base_state_tensor -> FILL / GET_ROWS / CPY nodes (for GDN / PLE multi-slot state sync)
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> cache_set_rows;
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> idx_scatter_rows;
    GdnRsNodeMaps rs_maps;
    // Also track the index of every node in cgraph->nodes
    std::unordered_map<const ggml_tensor*, int> node_idx;

    LlmMatcher(const ggml_cgraph* graph, MatchedLlmGraph& result, int last, int total, int count)
        : cgraph(graph), out(result), max_node_idx(last), total_nodes(total), n_nodes(count) {}

    void index_nodes();
    const ggml_tensor* match_terminal();
    bool match_head(const ggml_tensor*& cur, bool& embedding);
    void match_sampling_rows();
    bool match();
};

} // namespace

bool match_transformer_llm_graph(const ggml_cgraph* cgraph, MatchedLlmGraph& out, int max_node_idx) {
    out = MatchedLlmGraph{};
    const int total_nodes = cgraph ? ggml_graph_n_nodes(const_cast<ggml_cgraph*>(cgraph)) : 0;
    const int n_nodes = (max_node_idx >= 0 && max_node_idx < total_nodes) ? (max_node_idx + 1) : total_nodes;
    if (n_nodes < 16) return false;
    return LlmMatcher(cgraph, out, max_node_idx, total_nodes, n_nodes).match();
}

namespace {

void LlmMatcher::index_nodes() {
    node_idx.reserve(static_cast<size_t>(n_nodes) * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
        node_idx[n] = i;
        if (n->op == GGML_OP_SET_ROWS && n->src[2] != nullptr) {
            const ggml_tensor* dst_base = strip_views(n->src[2], /*strip_cont=*/false);
            if (dst_base) {
                if (total_view_offset(n->src[2]) > 0) {
                    idx_scatter_rows[dst_base] = n;
                } else {
                    cache_set_rows[dst_base] = n;
                }
            }
        } else if (n->op == GGML_OP_FILL && n->src[0] != nullptr) {
            const ggml_tensor* dst_base = strip_views(n->src[0], /*strip_cont=*/false);
            if (dst_base && dst_base->op == GGML_OP_NONE) {
                rs_maps.fill_node[dst_base] = n;
            }
        } else if (n->op == GGML_OP_GET_ROWS && n->src[0] != nullptr && n->src[1] != nullptr) {
            const ggml_tensor* src_base = strip_views(n->src[0], /*strip_cont=*/false);
            if (src_base && src_base->op == GGML_OP_NONE) {
                rs_maps.get_rows_node[src_base] = n;
            }
        } else if (n->op == GGML_OP_CPY && n->src[0] != nullptr && n->src[1] != nullptr &&
                   n->src[1] != n) {
            const ggml_tensor* src_base = strip_views(n->src[0], /*strip_cont=*/false);
            const ggml_tensor* dst_base = strip_views(n->src[1], /*strip_cont=*/false);
            if (dst_base && dst_base->op == GGML_OP_NONE &&
                src_base && (src_base->op == GGML_OP_GATED_DELTA_NET || src_base->op == GGML_OP_CONCAT)) {
                rs_maps.cpy_dst_node[dst_base] = n;
            }
        }
    }
}

const ggml_tensor* LlmMatcher::match_terminal() {
    // Walk backwards from the final node in cgraph!
    // Supports:
    //   1. Plain LLM (no sampling tail): ends at lm_head (or output_norm or last layer)
    //   2. Single-row full-stack --backend-sampling tail (greedy AND stochastic: top_k/top_p/min_p/temp/dist)
    //   3. Multi-row continuous batching (B=1..N) parallel greedy --backend-sampling tails (sampled_rows)
    //   4. Unrecognized tail ops after lm_head (e.g. penalties / logit_bias / multi-row stochastic):
    //      fuses the full LLM body up to logits_tensor (last_node_idx = idx(logits)) so fallback runs the tail safely!
    auto unwrap_view_or_pad = [&](const ggml_tensor* t, int32_t& out_row) -> const ggml_tensor* {
        out_row = 0;
        while (t != nullptr) {
            if (t->op == GGML_OP_VIEW && t->src[0] && t->src[0]->nb[1] > 0 && t->view_offs > 0) {
                out_row = static_cast<int32_t>(t->view_offs / t->src[0]->nb[1]);
            }
            if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
                t = t->src[0] ? t->src[0] : t->view_src;
                continue;
            }
            if (t->op == GGML_OP_PAD) {
                t = t->src[0];
                continue;
            }
            break;
        }
        return t;
    };

    // Helper: match Dist index subgraph:
    //   idx = CAST(SCALE(CLAMP(SUM(STEP(SUB(CUMSUM(SOFT_MAX(x)), inp_uniform))), 1, n), -1, n), I32)
    auto match_dist_idx = [&](const ggml_tensor* idx_node,
                              const ggml_tensor*& out_logits_in,
                              const ggml_tensor*& out_probs,
                              const ggml_tensor*& out_uniform,
                              std::unordered_set<const ggml_tensor*>& visited) -> bool {
        const ggml_tensor* cast_n = unwrap_single_view(idx_node);
        if (!cast_n || cast_n->op != GGML_OP_CPY || cast_n->type != GGML_TYPE_I32 || !cast_n->src[0]) return false;
        const ggml_tensor* sc = unwrap_single_view(cast_n->src[0]);
        if (!sc || sc->op != GGML_OP_SCALE || !sc->src[0]) return false;
        const ggml_tensor* cl = unwrap_single_view(sc->src[0]);
        if (!cl || cl->op != GGML_OP_CLAMP || !cl->src[0]) return false;
        const ggml_tensor* sm = unwrap_single_view(cl->src[0]);
        if (!sm || sm->op != GGML_OP_SUM || !sm->src[0]) return false;
        const ggml_tensor* st = unwrap_single_view(sm->src[0]);
        if (!st || st->op != GGML_OP_UNARY || ggml_get_unary_op(st) != GGML_UNARY_OP_STEP || !st->src[0]) return false;
        const ggml_tensor* sb = unwrap_single_view(st->src[0]);
        if (!sb || sb->op != GGML_OP_SUB || !sb->src[0] || !sb->src[1]) return false;
        const ggml_tensor* cs = unwrap_single_view(sb->src[0]);
        if (!cs || cs->op != GGML_OP_CUMSUM || !cs->src[0]) return false;
        const ggml_tensor* sfx = unwrap_single_view(cs->src[0]);
        if (!sfx || sfx->op != GGML_OP_SOFT_MAX || !sfx->src[0] || sfx->src[1] != nullptr) return false;
        const ggml_tensor* unif = sb->src[1];
        if (!unif || unif->type != GGML_TYPE_F32 || ggml_nelements(unif) != 1) return false;

        visited.insert(cast_n); visited.insert(sc); visited.insert(cl);
        visited.insert(sm); visited.insert(st); visited.insert(sb);
        visited.insert(cs); visited.insert(sfx);
        out_logits_in = sfx->src[0];
        out_probs = sfx;
        out_uniform = unif;
        return true;
    };

    // Helper: try matching one stochastic/greedy sampler stage backwards from `lcur`
    auto try_peel_sampling_stage = [&](const ggml_tensor*& lcur,
                                       const ggml_tensor*& cand_cur,
                                       std::vector<SamplingStage>& rev_stages,
                                       std::unordered_set<const ggml_tensor*>& visited) -> bool {
        const ggml_tensor* n = unwrap_single_view(lcur);
        if (!n) return false;

        // 1. Temp: SCALE(x, inv_temp, bias == 0) — never peel final logit softcap as Temp!
        if (n->op == GGML_OP_SCALE && n->src[0] && op_param_f32(n, 1) == 0.0f) {
            const ggml_tensor* dummy_sc_in = nullptr;
            float dummy_cap = 0.0f;
            if (match_logit_softcap(n, dummy_sc_in, dummy_cap)) {
                return false;
            }
            float inv_t = op_param_f32(n, 0);
            if (inv_t > 0.0f && std::isfinite(inv_t)) {
                visited.insert(n);
                SamplingStage st;
                st.kind = SamplingStage::Kind::Temp;
                st.param = inv_t;
                rev_stages.push_back(st);
                lcur = n->src[0];
                return true;
            }
        }

        // 2. TopK: GET_ROWS(x, TOP_K(x, k))
        if (n->op == GGML_OP_GET_ROWS && n->src[0] && n->src[1] && n->src[1]->op == GGML_OP_TOP_K) {
            const ggml_tensor* tk = n->src[1];
            const ggml_tensor* x0 = unwrap_single_view(n->src[0]);
            const ggml_tensor* x1 = unwrap_single_view(tk->src[0]);
            if (x0 && x0 == x1) {
                // If cand_cur was propagated through top_k, also mark candidate GET_ROWS visited
                if (cand_cur) {
                    const ggml_tensor* cu = unwrap_single_view(cand_cur);
                    if (cu == tk) {
                        cand_cur = nullptr;
                    } else if (cu && cu->op == GGML_OP_GET_ROWS && cu->src[1] == tk) {
                        visited.insert(cu);
                        cand_cur = cu->src[0];
                    }
                }
                visited.insert(n);
                visited.insert(tk);
                SamplingStage st;
                st.kind = SamplingStage::Kind::TopK;
                st.k = static_cast<int32_t>(tk->ne[0]);
                rev_stages.push_back(st);
                lcur = x0;
                return true;
            }
        }

        // 3. TempZeroGreedy: GET_ROWS(x, ARGMAX(x))
        if (n->op == GGML_OP_GET_ROWS && n->src[0] && n->src[1] && n->src[1]->op == GGML_OP_ARGMAX) {
            const ggml_tensor* am = n->src[1];
            const ggml_tensor* x0 = unwrap_single_view(n->src[0]);
            const ggml_tensor* x1 = unwrap_single_view(am->src[0]);
            if (x0 && x0 == x1) {
                if (cand_cur) {
                    const ggml_tensor* cu = unwrap_single_view(cand_cur);
                    if (cu == am) {
                        cand_cur = nullptr;
                    } else if (cu && cu->op == GGML_OP_GET_ROWS && cu->src[1] == am) {
                        visited.insert(cu);
                        cand_cur = cu->src[0];
                    }
                }
                visited.insert(n);
                visited.insert(am);
                SamplingStage st;
                st.kind = SamplingStage::Kind::TempZeroGreedy;
                rev_stages.push_back(st);
                lcur = x0;
                return true;
            }
        }

        // 4. MinP or TopP: ADD(x_or_sorted, LOG(mask))
        if (n->op == GGML_OP_ADD && n->src[0] && n->src[1]) {
            const ggml_tensor* log_n = nullptr;
            const ggml_tensor* val_n = nullptr;
            if (n->src[1]->op == GGML_OP_LOG) {
                log_n = n->src[1]; val_n = n->src[0];
            } else if (n->src[0]->op == GGML_OP_LOG) {
                log_n = n->src[0]; val_n = n->src[1];
            }
            if (log_n && val_n && log_n->src[0]) {
                const ggml_tensor* mask_u = unwrap_single_view(log_n->src[0]);
                // 4a. MinP: mask = STEP(SUB(x, SCALE(GET_ROWS(x, ARGMAX(x)), 1.0, log_p)))
                if (mask_u && mask_u->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(mask_u) == GGML_UNARY_OP_STEP && mask_u->src[0]) {
                    const ggml_tensor* sb = unwrap_single_view(mask_u->src[0]);
                    if (sb && sb->op == GGML_OP_SUB && sb->src[0] && sb->src[1] &&
                        unwrap_single_view(sb->src[0]) == unwrap_single_view(val_n)) {
                        const ggml_tensor* th = unwrap_single_view(sb->src[1]);
                        if (th && th->op == GGML_OP_SCALE && th->src[0] &&
                            std::fabs(op_param_f32(th, 0) - 1.0f) < 1e-6f) {
                            const ggml_tensor* ml = unwrap_single_view(th->src[0]);
                            if (ml && ml->op == GGML_OP_GET_ROWS && ml->src[0] && ml->src[1] &&
                                ml->src[1]->op == GGML_OP_ARGMAX &&
                                unwrap_single_view(ml->src[0]) == unwrap_single_view(val_n) &&
                                unwrap_single_view(ml->src[1]->src[0]) == unwrap_single_view(val_n)) {
                                visited.insert(n); visited.insert(log_n); visited.insert(mask_u);
                                visited.insert(sb); visited.insert(th); visited.insert(ml);
                                visited.insert(ml->src[1]);
                                SamplingStage st;
                                st.kind = SamplingStage::Kind::MinP;
                                st.param = op_param_f32(th, 1); // logf(p)
                                rev_stages.push_back(st);
                                lcur = val_n;
                                return true;
                            }
                        }
                    }
                }
                // 4b. TopP: val_n = GET_ROWS(x, sorted_idx=ARGSORT(x, DESC)),
                //           mask = SET_ROWS(STEP(SCALE(CUMSUM(SOFT_MAX(val_n)), -1, p)), ones, CAST(CLAMP(SUM(STEP))))
                const ggml_tensor* val_u = unwrap_single_view(val_n);
                if (mask_u && mask_u->op == GGML_OP_SET_ROWS && mask_u->src[0] && mask_u->src[1] && mask_u->src[2] &&
                    val_u && val_u->op == GGML_OP_GET_ROWS && val_u->src[0] && val_u->src[1] &&
                    val_u->src[1]->op == GGML_OP_ARGSORT) {
                    const ggml_tensor* sidx = val_u->src[1];
                    const ggml_tensor* x0 = unwrap_single_view(val_u->src[0]);
                    const ggml_tensor* x1 = unwrap_single_view(sidx->src[0]);
                    const ggml_tensor* step_n = unwrap_single_view(mask_u->src[2]);
                    if (x0 && x0 == x1 && step_n && step_n->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(step_n) == GGML_UNARY_OP_STEP && step_n->src[0]) {
                        const ggml_tensor* cdf_sc = unwrap_single_view(step_n->src[0]);
                        if (cdf_sc && cdf_sc->op == GGML_OP_SCALE && cdf_sc->src[0] &&
                            std::fabs(op_param_f32(cdf_sc, 0) + 1.0f) < 1e-6f) {
                            const ggml_tensor* cs = unwrap_single_view(cdf_sc->src[0]);
                            if (cs && cs->op == GGML_OP_CUMSUM && cs->src[0]) {
                                const ggml_tensor* sfx = unwrap_single_view(cs->src[0]);
                                if (sfx && sfx->op == GGML_OP_SOFT_MAX && sfx->src[0] &&
                                    unwrap_single_view(sfx->src[0]) == val_u) {
                                    // Mark all auxiliary nodes of TopP visited (ones, idxf_cast, clamp, sum)
                                    const ggml_tensor* ones_n = unwrap_single_view(mask_u->src[0]);
                                    const ggml_tensor* cast_n = unwrap_single_view(mask_u->src[1]);
                                    if (ones_n) visited.insert(ones_n);
                                    if (cast_n) {
                                        visited.insert(cast_n);
                                        if (cast_n->src[0]) {
                                            const ggml_tensor* cl = unwrap_single_view(cast_n->src[0]);
                                            if (cl) {
                                                visited.insert(cl);
                                                if (cl->src[0]) visited.insert(unwrap_single_view(cl->src[0]));
                                            }
                                        }
                                    }
                                    if (cand_cur) {
                                        const ggml_tensor* cu = unwrap_single_view(cand_cur);
                                        if (cu == sidx) {
                                            cand_cur = nullptr;
                                        } else if (cu && cu->op == GGML_OP_GET_ROWS && cu->src[1] == sidx) {
                                            visited.insert(cu);
                                            cand_cur = cu->src[0];
                                        }
                                    }
                                    visited.insert(n); visited.insert(log_n); visited.insert(mask_u);
                                    visited.insert(step_n); visited.insert(cdf_sc); visited.insert(cs);
                                    visited.insert(sfx); visited.insert(val_u); visited.insert(sidx);
                                    SamplingStage st;
                                    st.kind = SamplingStage::Kind::TopP;
                                    st.param = op_param_f32(cdf_sc, 1); // p
                                    rev_stages.push_back(st);
                                    lcur = x0;
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        return false;
    };

    // Locate candidate terminal node (sampling tail OR lm_head / output_norm / layer)
    const ggml_tensor* cur = nullptr;
    out.last_node_idx = n_nodes - 1;
    if (max_node_idx >= 0 && max_node_idx < total_nodes) {
        // Explicit prefix slice (e.g. from match_mtp_graph): anchor directly at max_node_idx!
        cur = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), max_node_idx);
        out.last_node_idx = max_node_idx;
    }

    // Attempt 1: try matching a complete --backend-sampling tail (greedy or stochastic)
    if (!cur) {
        const ggml_tensor* term = nullptr;
        for (int i = n_nodes - 1; i >= 0; --i) {
            const ggml_tensor* cand = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
            if (cand->op == GGML_OP_ARGMAX ||
                (cand->op == GGML_OP_GET_ROWS && cand->src[1] &&
                 (cand->src[1]->op == GGML_OP_ARGMAX ||
                  (cand->src[1]->op == GGML_OP_CPY && cand->src[1]->type == GGML_TYPE_I32))) ||
                (cand->op == GGML_OP_CPY && cand->type == GGML_TYPE_I32)) {
                term = cand;
                break;
            }
            // Stop searching if we already hit a quantized MUL_MAT (that's lm_head, no sampling tail)
            if (cand->op == GGML_OP_MUL_MAT && cand->src[0] && is_quantized_mm_weight(cand->src[0])) {
                break;
            }
        }

        if (term != nullptr) {
            std::unordered_set<const ggml_tensor*> tail_visited;
            std::vector<SamplingStage> rev_stages;
            const ggml_tensor* lcur = nullptr;
            const ggml_tensor* cand_cur = nullptr;
            const ggml_tensor* probs_out = nullptr;
            const ggml_tensor* logits_out = nullptr;
            const ggml_tensor* cands_out = nullptr;
            bool ok_term = false;

            if (term->op == GGML_OP_ARGMAX && term->src[0]) {
                tail_visited.insert(term);
                lcur = term->src[0];
                logits_out = unwrap_single_view(lcur);
                SamplingStage st;
                st.kind = SamplingStage::Kind::Greedy;
                rev_stages.push_back(st);
                ok_term = true;
            } else if (term->op == GGML_OP_GET_ROWS && term->src[0] && term->src[1] &&
                       term->src[1]->op == GGML_OP_ARGMAX && term->src[1]->src[0]) {
                tail_visited.insert(term);
                tail_visited.insert(term->src[1]);
                cand_cur = term->src[0];
                cands_out = unwrap_single_view(cand_cur);
                lcur = term->src[1]->src[0];
                logits_out = unwrap_single_view(lcur);
                SamplingStage st;
                st.kind = SamplingStage::Kind::Greedy;
                rev_stages.push_back(st);
                ok_term = true;
            } else {
                const ggml_tensor* idx_n = term;
                if (term->op == GGML_OP_GET_ROWS && term->src[0] && term->src[1]) {
                    tail_visited.insert(term);
                    cand_cur = term->src[0];
                    cands_out = unwrap_single_view(cand_cur);
                    idx_n = term->src[1];
                }
                const ggml_tensor *dl = nullptr, *dp = nullptr, *du = nullptr;
                if (match_dist_idx(idx_n, dl, dp, du, tail_visited)) {
                    lcur = dl;
                    probs_out = dp;
                    logits_out = unwrap_single_view(dl);
                    SamplingStage st;
                    st.kind = SamplingStage::Kind::Dist;
                    st.inp_uniform = du;
                    rev_stages.push_back(st);
                    ok_term = true;
                }
            }

            if (ok_term && lcur) {
                while (try_peel_sampling_stage(lcur, cand_cur, rev_stages, tail_visited)) {
                }
                int32_t row = 0;
                const ggml_tensor* base_logits = unwrap_view_or_pad(lcur, row);
                const ggml_tensor* linear_cand = base_logits;
                const ggml_tensor* sc_inner = nullptr;
                float sc_cap = 0.0f;
                if (base_logits && match_logit_softcap(base_logits, sc_inner, sc_cap)) {
                    linear_cand = sc_inner;
                }
                if (linear_cand && linear_cand->op == GGML_OP_SCALE && linear_cand->src[0] &&
                    op_param_f32(linear_cand, 1) == 0.0f) {
                    linear_cand = unwrap_single_view(linear_cand->src[0]);
                }
                const ggml_tensor *lw = nullptr, *lb = nullptr, *lx = nullptr;
                if (base_logits && row == 0 && base_logits->ne[1] == 1 &&
                    match_linear(linear_cand, lw, lb, lx) &&
                    is_lm_head_projection(lw)) {
                    // Verify EVERY non-trivial node after base_logits belongs to this single sampling tail!
                    // (Prevents multi-slot -np N graphs with n_outputs==1 from matching only the last
                    // inactive slot's sampler chain while skipping slot 0..N-2!)
                    auto it_t = node_idx.find(term);
                    auto it_l = node_idx.find(base_logits);
                    bool clean_tail = (it_t != node_idx.end() && it_l != node_idx.end());
                    if (clean_tail) {
                        for (int k = it_l->second + 1; k < n_nodes; ++k) {
                            const ggml_tensor* nk = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), k);
                            if (nk->op == GGML_OP_VIEW || nk->op == GGML_OP_RESHAPE ||
                                nk->op == GGML_OP_PERMUTE || nk->op == GGML_OP_TRANSPOSE ||
                                nk->op == GGML_OP_PAD || nk->op == GGML_OP_NONE ||
                                nk->op == GGML_OP_CONT || nk->op == GGML_OP_CPY) {
                                continue;
                            }
                            if (nk->op == GGML_OP_SET_ROWS && nk->src[0] && nk->src[1] && nk->src[2] &&
                                nk->src[1]->type == GGML_TYPE_I64 && nk->src[2]->type == GGML_TYPE_F32) {
                                continue; // Trailing build_h_nextn_dev() SET_ROWS verified in step 3b
                            }
                            if (tail_visited.find(nk) == tail_visited.end()) {
                                clean_tail = false;
                                break;
                            }
                        }
                    }
                    if (clean_tail) {
                        std::reverse(rev_stages.begin(), rev_stages.end());
                        out.sampling_tail.valid = true;
                        out.sampling_tail.stages = std::move(rev_stages);
                        out.sampling_tail.sampled_token = term;
                        out.sampling_tail.sampled_probs = probs_out;
                        out.sampling_tail.sampled_logits = logits_out;
                        out.sampling_tail.sampled_candidates = cands_out;
                        out.sampling_tail.logits_row = row;

                        // Maintain legacy greedy fields for compatibility with existing callers/tests
                        out.sampled_token_tensor = term;
                        out.sampled_candidates = cands_out;
                        out.sampled_logits_tensor = logits_out;
                        out.sampled_is_temp0_greedy =
                            (out.sampling_tail.stages.size() == 2 &&
                             out.sampling_tail.stages[0].kind == SamplingStage::Kind::TempZeroGreedy &&
                             out.sampling_tail.stages[1].kind == SamplingStage::Kind::Greedy);
                        cur = base_logits;
                        out.last_node_idx = n_nodes - 1;
                    } else {
                        // Unrecognized or multi-row sampling tail: fuse LLM up to base_logits,
                        // let fallback execute nodes [it_l->second + 1 .. n_nodes - 1]!
                        cur = base_logits;
                        out.last_node_idx = (it_l != node_idx.end()) ? it_l->second : (n_nodes - 1);
                    }
                }
            }
        }
    }
    return cur;
}

bool LlmMatcher::match_head(const ggml_tensor*& cur, bool& embedding) {
    // Embedding graphs end at the normalized hidden state or pool its rows.
    // Match this before scanning for a projection: an inner FFN projection
    // also consumes a normalized tensor, but is not the output head.
    if (!cur && n_nodes > 0) {
        const auto* last = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), n_nodes - 1);
        const ggml_tensor* final = last;
        // A ranker may apply a small classification head and softmax *after*
        // pooling. Leave those operations to the normal graph tail. The
        // classifier need not have the alignment of an NPU vocabulary head.
        if (final->op == GGML_OP_SOFT_MAX && final->src[0] && final->src[0]->op == GGML_OP_MUL_MAT &&
            final->src[0]->src[1] && final->src[0]->src[1]->op == GGML_OP_GET_ROWS) {
            final = final->src[0]->src[1];
        }
        if (final->op == GGML_OP_GET_ROWS && final->src[1] && final->src[1]->type == GGML_TYPE_I32)
            final = final->src[0];
        const ggml_tensor *x = nullptr, *w = nullptr;
        float eps = 0.0f;
        if (final && match_rmsnorm_mul(final, x, w, eps) && x && x->op == GGML_OP_ADD &&
            final->type == GGML_TYPE_F32 && ggml_is_matrix(final) && ggml_is_contiguous(final)) {
            auto it = node_idx.find(final);
            if (it != node_idx.end()) {
                cur = final;
                out.last_node_idx = it->second;
                embedding = true;
            }
        }
    }

    // Attempt 2: no matched sampling tail — find the last lm_head / output_norm / layer node!
    if (!cur) {
        // Scan backwards from n_nodes - 1. Stop at a valid quantized lm_head linear (one or more full lanes)
        // whose input is RMSNorm/HC — provided no later layer MUL_MAT/MUL_MAT_ID exists (which would mean
        // this linear is an internal ffn_up/ffn_gate/wq inside an intermediate pipeline-split stage, not lm_head).
        // Sampling ops after lm_head (penalties, logit bias, temp, softmax) never use MUL_MAT, so they never
        // shadow lm_head. Otherwise track the latest output_norm (RMSNorm * w) vs latest residual ADD.
        bool seen_later_layer_mm = false;
        int last_norm_idx = -1;
        const ggml_tensor* last_norm_cand = nullptr;
        int last_add_idx = -1;
        const ggml_tensor* last_add_cand = nullptr;
        for (int i = n_nodes - 1; i >= 0; --i) {
            const ggml_tensor* cand = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
            const ggml_tensor* lin_cand = cand;
            const ggml_tensor* sc_inner = nullptr;
            float sc_cap = 0.0f;
            if (match_logit_softcap(cand, sc_inner, sc_cap)) {
                lin_cand = sc_inner;
            }
            if (lin_cand && lin_cand->op == GGML_OP_SCALE && lin_cand->src[0] &&
                op_param_f32(lin_cand, 1) == 0.0f) {
                lin_cand = unwrap_single_view(lin_cand->src[0]);
            }
            const ggml_tensor *lw = nullptr, *lb = nullptr, *lx = nullptr;
            if (!seen_later_layer_mm &&
                match_linear(lin_cand, lw, lb, lx) && is_lm_head_projection(lw) &&
                lw->ne[1] >= kNpuNum) {
                // Only stop at a linear whose input is RMSNorm, cropped RMSNorm, or HC head mixer (i.e. lm_head!)
                const ggml_tensor* dummy_ids = nullptr;
                const ggml_tensor* pre_x = unwrap_single_view(unwrap_optional_crop(unwrap_single_view(lx), dummy_ids));
                const ggml_tensor *rx = nullptr, *rw = nullptr;
                float reps = 0.0f;
                MatchedHcMix dummy_hc;
                const ggml_tensor* dummy_res = nullptr;
                if (match_rmsnorm_mul(pre_x, rx, rw, reps) ||
                    match_hc_mix(pre_x, nullptr, dummy_hc, dummy_res)) {
                    cur = cand;
                    out.last_node_idx = i;
                    break;
                }
            }
            if ((cand->op == GGML_OP_MUL_MAT || cand->op == GGML_OP_MUL_MAT_ID) &&
                cand->src[0] != nullptr && cand->src[0]->ne[1] >= kNpuNum) {
                seen_later_layer_mm = true;
            }
            if (last_norm_idx < 0) {
                const ggml_tensor *rx = nullptr, *rw = nullptr;
                float reps = 0.0f;
                if (match_rmsnorm_mul(cand, rx, rw, reps)) {
                    last_norm_idx = i;
                    last_norm_cand = cand;
                }
            }
            if (last_add_idx < 0 && !seen_later_layer_mm && cand->op == GGML_OP_ADD &&
                cand->type == GGML_TYPE_F32 && cand->ne[2] == 1 && cand->ne[3] == 1 &&
                cand->ne[0] >= 64 && (cand->ne[0] % 64) == 0 &&
                cand->src[0] != nullptr && cand->src[1] != nullptr &&
                cand->src[0]->ne[0] == cand->ne[0] && cand->src[1]->ne[0] == cand->ne[0]) {
                last_add_idx = i;
                last_add_cand = cand;
            }
        }
        if (!cur) {
            // If the graph ends with a residual ADD after a layer MUL_MAT and after the final RMSNorm,
            // this is an intermediate pipeline-split stage (no output_norm / lm_head). Otherwise prefer
            // output_norm (embedding/reranker without lm_head).
            if (seen_later_layer_mm && last_add_idx > last_norm_idx && last_add_cand != nullptr) {
                cur = last_add_cand;
                out.last_node_idx = last_add_idx;
            } else if (last_norm_cand != nullptr) {
                cur = last_norm_cand;
                out.last_node_idx = last_norm_idx;
            }
        }
        if (!cur) {
            for (int i = n_nodes - 1; i >= 0; --i) {
                const ggml_tensor* cand = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
                if (cand->op == GGML_OP_MUL_MAT || cand->op == GGML_OP_ADD || cand->op == GGML_OP_MUL) {
                    cur = cand;
                    out.last_node_idx = i;
                    break;
                }
            }
        }
    }
    if (!cur) return false;

    // 1. Optional Final Logit Softcapping + Optional Logit Scale + LM Head
    {
        const ggml_tensor* logits_out_node = cur;
        const ggml_tensor* lin_cur = cur;
        const ggml_tensor* sc_inner = nullptr;
        float sc_cap = 0.0f;
        const bool has_sc = match_logit_softcap(cur, sc_inner, sc_cap);
        if (has_sc) {
            lin_cur = sc_inner;
        }
        float l_scale = 1.0f;
        if (lin_cur && lin_cur->op == GGML_OP_SCALE && lin_cur->src[0] && op_param_f32(lin_cur, 1) == 0.0f) {
            l_scale = op_param_f32(lin_cur, 0);
            lin_cur = unwrap_single_view(lin_cur->src[0]);
        }
        const ggml_tensor *w = nullptr, *b = nullptr, *x = nullptr;
        if (match_linear(lin_cur, w, b, x) && is_lm_head_projection(w)) {
            out.has_lm_head = true;
            out.lm_head_w = w;
            out.lm_head_b = b;
            out.logits_tensor = logits_out_node;
            out.logit_scale = l_scale;
            out.logit_softcap = has_sc ? sc_cap : 0.0f;
            out.vocab_size = static_cast<uint32_t>(w->ne[1]);
            out.n_outputs = static_cast<uint32_t>(logits_out_node->ne[1]);
            cur = unwrap_single_view(x);
            if (cur && cur->op == GGML_OP_GET_ROWS && cur != x) return false;
        }
    }
    return true;
}

void LlmMatcher::match_sampling_rows() {
    // 1b. When single-row sampling_tail didn't claim the tail, scan ALL trailing nodes after
    //     logits_tensor to collect every active greedy sampling row (multi-row B=1..N) or flag
    //     any unhandled non-greedy tail for safe post-LLM fallback!
    if (!out.sampling_tail.valid && out.has_lm_head && out.logits_tensor != nullptr) {
        auto extract_logits_row = [&](const ggml_tensor* t, const ggml_tensor* target_logits,
                                      uint32_t& out_row) -> bool {
            if (!t || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1) return false;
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
        };
        auto it_l = node_idx.find(out.logits_tensor);
        if (it_l != node_idx.end() && it_l->second + 1 < n_nodes) {
            const int logits_idx = it_l->second;
            std::unordered_map<const ggml_tensor*, bool> consumed;
            bool all_tail_handled = true;

            // Pass 1: Match compound temp=0 + greedy and GET_ROWS(cands_i32, ARGMAX) tails
            for (int i = logits_idx + 1; i < n_nodes; ++i) {
                const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
                if (n->op == GGML_OP_GET_ROWS && n->type == GGML_TYPE_I32 &&
                    n->src[0] && n->src[1] && n->src[1]->op == GGML_OP_ARGMAX) {
                    const ggml_tensor* cand_base = unwrap_single_view(n->src[0]);
                    const ggml_tensor* inner_argm = n->src[1];
                    if (cand_base && cand_base->op == GGML_OP_ARGMAX && cand_base->src[0]) {
                        uint32_t row_idx = 0;
                        if (extract_logits_row(cand_base->src[0], out.logits_tensor, row_idx)) {
                            MatchedLlmGraph::SampledRowTarget tgt;
                            tgt.row_idx = row_idx;
                            tgt.token_tensor = n;
                            tgt.candidates = cand_base;
                            tgt.logits_tensor = unwrap_single_view(inner_argm->src[0]);
                            tgt.is_temp0_greedy = true;
                            out.sampled_rows.push_back(tgt);
                            consumed[n] = true;
                            consumed[cand_base] = true;
                            consumed[inner_argm] = true;
                            if (tgt.logits_tensor) consumed[tgt.logits_tensor] = true;
                        }
                    } else if (inner_argm->src[0]) {
                        uint32_t row_idx = 0;
                        if (extract_logits_row(inner_argm->src[0], out.logits_tensor, row_idx)) {
                            MatchedLlmGraph::SampledRowTarget tgt;
                            tgt.row_idx = row_idx;
                            tgt.token_tensor = n;
                            tgt.candidates = n->src[0];
                            tgt.is_temp0_greedy = false;
                            out.sampled_rows.push_back(tgt);
                            consumed[n] = true;
                            consumed[inner_argm] = true;
                        }
                    }
                }
            }

            // Pass 2: Match standalone pure greedy ARGMAX nodes not consumed by Pass 1
            for (int i = logits_idx + 1; i < n_nodes; ++i) {
                const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
                if (n->op == GGML_OP_ARGMAX && n->src[0] && !consumed[n]) {
                    uint32_t row_idx = 0;
                    if (extract_logits_row(n->src[0], out.logits_tensor, row_idx)) {
                        MatchedLlmGraph::SampledRowTarget tgt;
                        tgt.row_idx = row_idx;
                        tgt.token_tensor = n;
                        tgt.is_temp0_greedy = false;
                        out.sampled_rows.push_back(tgt);
                        consumed[n] = true;
                    }
                }
            }

            // Sort matched sampling rows by cgraph node order so back() is always the final tail node
            std::sort(out.sampled_rows.begin(), out.sampled_rows.end(),
                      [&](const MatchedLlmGraph::SampledRowTarget& a,
                          const MatchedLlmGraph::SampledRowTarget& b) {
                          return node_idx[a.token_tensor] < node_idx[b.token_tensor];
                      });

            // Pass 3: Verify every trailing node is either a handled sampling node, view/pad/reshape,
            // state CPY, or trailing build_h_nextn_dev() SET_ROWS
            for (int i = logits_idx + 1; i < n_nodes; ++i) {
                const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
                if (consumed[n]) continue;
                if (n->op == GGML_OP_NONE || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE ||
                    n->op == GGML_OP_CONT || n->op == GGML_OP_PAD || n->op == GGML_OP_CPY) {
                    continue;
                }
                if (n->op == GGML_OP_SET_ROWS && n->src[0] && n->src[1] && n->src[2] &&
                    n->src[1]->type == GGML_TYPE_I64 && n->src[2]->type == GGML_TYPE_F32) {
                    continue;
                }
                all_tail_handled = false;
                break;
            }

            if (all_tail_handled && !out.sampled_rows.empty()) {
                const auto& last_row = out.sampled_rows.back();
                out.sampled_token_tensor = last_row.token_tensor;
                out.sampled_candidates = last_row.candidates;
                out.sampled_logits_tensor = last_row.logits_tensor;
                out.sampled_is_temp0_greedy = last_row.is_temp0_greedy;
                out.last_node_idx = n_nodes - 1;
            } else if (!all_tail_handled) {
                out.sampled_rows.clear();
                out.has_unhandled_tail = true;
                out.last_node_idx = logits_idx;
            }
        }
    }
}

bool LlmMatcher::match() {
    index_nodes();
    const ggml_tensor* cur = match_terminal();
    bool embedding = false;
    if (!match_head(cur, embedding)) return false;
    const bool allow_f16_proj =
        embedding || (out.has_lm_head && out.lm_head_w != nullptr && out.lm_head_w->type == GGML_TYPE_F16);
    match_sampling_rows();

    // Keep all normalized rows for NextN when selection occurs at the head.
    const ggml_tensor* pre_norm_crop_node = nullptr;
    if (cur && cur->op == GGML_OP_GET_ROWS &&
        (!cur->src[0] || !take_output_rows(cur, out.inp_out_ids, cur->ne[0], cur->src[0]->ne[1]))) return false;

    // 3. Optional Final Output RMSNorm OR Hyper-Connections Head Mixer
    {
        const ggml_tensor* x = nullptr;
        const ggml_tensor* w = nullptr;
        float eps = 1e-6f;
        MatchedHcMix hc_head;
        const ggml_tensor* res_hc = nullptr;
        if (match_rmsnorm_mul(cur, x, w, eps)) {
            out.has_output_norm = true;
            out.output_norm_w = w;
            out.output_norm_eps = eps;
            out.output_norm_tensor = cur;
            out.h_nextn_tensor = cur;
            if (!out.has_lm_head && out.n_outputs == 0) {
                out.n_outputs = static_cast<uint32_t>(cur->ne[1]);
            }
            cur = unwrap_single_view(x);
            // Optional pre-output_norm row selection (inp_prune_keep after mid-graph prune_shared,
            // or pre-norm inp_out_ids when no mid-graph prune_shared is present).
            pre_norm_crop_node = (cur && cur->op == GGML_OP_GET_ROWS) ? cur : nullptr;
            cur = unwrap_single_view(unwrap_optional_crop(cur, out.inp_prune_keep));
            // Detect linear multi-stream Hyper-Connection head read: MUL_MAT(w_head_read [S], streams [S, H*M])
            const ggml_tensor* head_w_read = nullptr;
            const ggml_tensor* head_streams = nullptr;
            uint32_t head_n_stream = 0;
            if (match_linear_hc_read_mm(cur, head_w_read, head_streams, head_n_stream)) {
                out.has_linear_hc = true;
                out.hc_mult = head_n_stream;
                out.lhc_head_read.active = true;
                out.lhc_head_read.w_read = head_w_read;
                out.lhc_head_read.norm_w = w;
                out.lhc_head_read.norm_eps = eps;
                out.lhc_head_read.n_stream = head_n_stream;
                cur = unwrap_single_view(head_streams);
            }
        } else if (match_hc_mix(cur, nullptr, hc_head, res_hc)) {
            out.has_hc = true;
            out.hc_mult = hc_head.hc_mult;
            out.hc_low_rank = hc_head.hc_low_rank;
            out.hc_head = hc_head;
            out.output_norm_tensor = cur;
            if (!out.has_lm_head && out.n_outputs == 0) {
                out.n_outputs = static_cast<uint32_t>(cur->ne[1]);
            }
            // Optional crop_after_nextn: GET_ROWS(reshape(res_hc, n_embd*hc, M), inp_out_ids)
            cur = unwrap_single_view(unwrap_optional_crop(res_hc, out.inp_out_ids));
        } else {
            // Intermediate pipeline-split stage (no output_norm / lm_head): output is the last layer's residual ADD.
            if (!out.has_lm_head) {
                out.final_hidden_tensor = cur;
            }
        }
    }
    if (out.has_output_norm && out.output_norm_tensor != nullptr) {
        auto it_on = node_idx.find(out.output_norm_tensor);
        if (it_on != node_idx.end()) {
            for (int i = it_on->second + 1; i < n_nodes; ++i) {
                const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
                if (n->op == GGML_OP_SET_ROWS && n->src[0] && n->src[1] && n->src[2] &&
                    n->src[1]->type == GGML_TYPE_I64 && n->src[2]->type == GGML_TYPE_F32 &&
                    strip_views(n->src[0], /*strip_cont=*/true) == out.output_norm_tensor) {
                    if (n->src[0]->ne[0] != out.output_norm_tensor->ne[0] ||
                        n->src[0]->ne[0] != n->src[2]->ne[0] ||
                        ggml_nrows(n->src[0]) != ggml_nrows(out.output_norm_tensor) ||
                        ggml_nelements(n->src[1]) != ggml_nrows(out.output_norm_tensor) ||
                        !ggml_is_contiguous(n->src[1])) return false;
                    out.h_nextn_write_idx = i;
                    out.h_nextn_dev = strip_views(n->src[2], /*strip_cont=*/false);
                    out.h_nextn_dev_idxs = n->src[1];
                    // If only views/reshapes/this SET_ROWS follow out.last_node_idx, absorb them cleanly!
                    if (out.last_node_idx < n_nodes - 1 && !out.has_unhandled_tail) {
                        bool only_hnextn_tail = true;
                        for (int k = out.last_node_idx + 1; k < n_nodes; ++k) {
                            const ggml_tensor* nk = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), k);
                            if (nk == n || nk->op == GGML_OP_NONE || nk->op == GGML_OP_VIEW ||
                                nk->op == GGML_OP_RESHAPE || nk->op == GGML_OP_CONT) {
                                continue;
                            }
                            only_hnextn_tail = false;
                            break;
                        }
                        if (only_hnextn_tail) {
                            out.last_node_idx = n_nodes - 1;
                        }
                    }
                    break;
                }
            }
        }
    }

    // 4. Walk backwards through all Transformer layers (Standard Pre-Norm OR Hyper-Connections)!
    std::vector<MatchedLlmLayer> rev_layers;
    const ggml_tensor* gated_ple_root = nullptr;
    int32_t prune_before_rev_idx = -1;

    if (out.has_linear_hc) {
        while (cur != nullptr) {
            MatchedLinearHcWrite w_last;
            const ggml_tensor* prev_streams = nullptr;
            const ggml_tensor* update_node = nullptr;
            if (!match_linear_hc_write(cur, w_last, prev_streams, update_node)) break;
            if (w_last.n_stream != out.hc_mult) break;

            auto it_cur = node_idx.find(cur);
            if (it_cur == node_idx.end()) break;

            MatchedLlmLayer layer;
            layer.is_linear_hc = true;
            layer.layer_out = cur;

            // 1. Check whether `w_last` is an FFN write (Dense ReLU^2 or Latent Shortcut MoE)
            //    or an attention-only layer (no FFN sub-block).
            bool matched_ffn = false;
            const ggml_tensor* shortcut_node = nullptr;
            const ggml_tensor* attn_write_node = cur;
            MatchedLinearHcWrite w_attn = w_last;
            const ggml_tensor* attn_prev_streams = prev_streams;
            const ggml_tensor* attn_out = update_node;

            for (int k = it_cur->second - 1; k >= 0; --k) {
                const ggml_tensor* nk = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), k);
                MatchedLinearHcRead cand_read;
                const ggml_tensor* read_streams = nullptr;
                if (!match_linear_hc_read(nk, cand_read, read_streams)) continue;
                if (read_streams != prev_streams || cand_read.n_stream != out.hc_mult) continue;

                const ggml_tensor *w_up = nullptr, *w_down = nullptr;
                uint32_t ffn_sz = 0;
                float rcap = 0.0f;
                MatchedMoeFfn moe_ffn;
                const ggml_tensor* sc_node = nullptr;
                if (match_non_gated_relu_sqr_ffn(update_node, nk, w_up, w_down, ffn_sz, rcap)) {
                    layer.has_ffn = true;
                    layer.is_moe = false;
                    layer.ffn_is_non_gated_relu_sqr = true;
                    layer.ffn_relu_cap_limit = rcap;
                    layer.w_up = w_up;
                    layer.w_down = w_down;
                    layer.ffn_size = ffn_sz;
                    layer.lhc_ffn_read = cand_read;
                    layer.lhc_ffn_write = w_last;
                    layer.ffn_norm_w = cand_read.norm_w;
                    layer.ffn_norm_eps = cand_read.norm_eps;
                    matched_ffn = true;
                    break;
                }
                if (match_latent_shortcut_moe_ffn(update_node, nk, moe_ffn, sc_node)) {
                    layer.has_ffn = true;
                    layer.is_moe = true;
                    layer.moe = moe_ffn;
                    layer.ffn_size = moe_ffn.ffn_exp_size;
                    layer.lhc_ffn_read = cand_read;
                    layer.lhc_ffn_write = w_last;
                    layer.ffn_norm_w = cand_read.norm_w;
                    layer.ffn_norm_eps = cand_read.norm_eps;
                    shortcut_node = sc_node;
                    matched_ffn = true;
                    break;
                }
            }

            if (matched_ffn) {
                attn_write_node = prev_streams;
                if (!match_linear_hc_write(attn_write_node, w_attn, attn_prev_streams, attn_out)) break;
                if (w_attn.n_stream != out.hc_mult) break;
                if (shortcut_node != nullptr) {
                    MatchedLinearHcRead moe_read;
                    const ggml_tensor* moe_read_streams = nullptr;
                    if (!match_linear_hc_read(shortcut_node, moe_read, moe_read_streams)) break;
                    if (moe_read.n_stream != out.hc_mult || moe_read_streams != attn_prev_streams) break;
                    layer.lhc_moe_read = moe_read;
                }
            } else {
                layer.has_ffn = false;
                layer.is_moe = false;
                layer.ffn_size = 0;
            }

            // 2. Match attention read & branch (GDP or Full Attention + Direct Indexer)
            auto it_aw = node_idx.find(attn_write_node);
            if (it_aw == node_idx.end()) break;
            bool matched_attn = false;
            for (int k = it_aw->second - 1; k >= 0; --k) {
                const ggml_tensor* nk = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), k);
                MatchedLinearHcRead cand_read;
                const ggml_tensor* read_streams = nullptr;
                if (!match_linear_hc_read(nk, cand_read, read_streams)) continue;
                if (read_streams != attn_prev_streams || cand_read.n_stream != out.hc_mult) continue;

                MatchedLlmLayer tmp = layer;
                const ggml_tensor* dummy_crop = nullptr;
                if (match_gdp_attention_branch(attn_out, nk, rs_maps, tmp) ||
                    match_full_attention_branch(attn_out, nk, cache_set_rows, idx_scatter_rows, tmp, dummy_crop)) {
                    if (dummy_crop) return false;
                    tmp.lhc_attn_read = cand_read;
                    tmp.lhc_attn_write = w_attn;
                    tmp.attn_norm_w = cand_read.norm_w;
                    tmp.attn_norm_eps = cand_read.norm_eps;
                    layer = tmp;
                    matched_attn = true;
                    break;
                }
            }
            if (!matched_attn) return false;

            rev_layers.push_back(layer);
            cur = attn_prev_streams;
        }
        // Unwrap linear HC stream init: REPEAT(RESHAPE(x, [1, H*M]), [S, H*M, 1, 1])
        if (cur && cur->op == GGML_OP_REPEAT && cur->src[0]) {
            cur = unwrap_single_view(cur->src[0]);
        }
    } else if (out.has_hc || (cur != nullptr && cur->op == GGML_OP_DSV4_HC_POST)) {
        out.has_hc = true;
        while (cur != nullptr) {
            const ggml_tensor *ffn_out = nullptr, *ffn_res = nullptr, *ffn_inj = nullptr;
            if (!match_hc_combine(cur, ffn_out, ffn_res, ffn_inj)) break;

            // Find hc_ffn_mix consuming ffn_res before cur
            auto it_cur = node_idx.find(cur);
            if (it_cur == node_idx.end()) break;
            const ggml_tensor* ffn_mix_node = nullptr;
            MatchedHcMix hc_ffn;
            const ggml_tensor* ffn_mix_res = nullptr;
            for (int k = it_cur->second - 1; k >= 0; --k) {
                const ggml_tensor* nk = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), k);
                if (nk->op != GGML_OP_DSV4_HC_PRE && nk->op != GGML_OP_SCALE) continue;
                MatchedHcMix cand_hc;
                const ggml_tensor* cand_res = nullptr;
                if (match_hc_mix(nk, ffn_inj, cand_hc, cand_res) &&
                    unwrap_single_view(cand_res) == unwrap_single_view(ffn_res)) {
                    ffn_mix_node = nk;
                    hc_ffn = cand_hc;
                    ffn_mix_res = cand_res;
                    break;
                }
            }
            if (!ffn_mix_node) break;
            (void)ffn_mix_res;

            MatchedLlmLayer layer;
            layer.is_hc = true;
            layer.layer_out = cur;
            layer.hc_ffn = hc_ffn;
            layer.ffn_norm_w = hc_ffn.w_norm;
            layer.ffn_norm_eps = hc_ffn.rms_eps;

            const ggml_tensor *w_up = nullptr, *w_gate = nullptr, *w_down = nullptr;
            uint32_t ffn_size = 0;
            MatchedMoeFfn moe_ffn;
            if (match_moe_ffn(ffn_out, ffn_mix_node, moe_ffn)) {
                layer.is_moe = true;
                layer.moe = moe_ffn;
                layer.ffn_size = moe_ffn.ffn_exp_size;
            } else if (match_swiglu_ffn(ffn_out, ffn_mix_node, w_up, w_gate, w_down, ffn_size)) {
                layer.is_moe = false;
                layer.w_up = w_up;
                layer.w_gate = w_gate;
                layer.w_down = w_down;
                layer.ffn_size = ffn_size;
            } else {
                break;
            }

            // Now ffn_res must be Attn HcCombine(attn_out, inp_sa, attn_inj)
            const ggml_tensor* res1 = unwrap_single_view(ffn_res);
            const ggml_tensor *attn_out = nullptr, *inp_sa = nullptr, *attn_inj = nullptr;
            if (!match_hc_combine(res1, attn_out, inp_sa, attn_inj)) break;

            // Optional crop_before_nextn on last layer (crops attn_out, attn_inj, and inp_sa)
            const ggml_tensor *crop_sa = nullptr, *crop_inj = nullptr, *crop_attn = nullptr;
            const ggml_tensor* inp_sa_uncropped = unwrap_optional_crop(inp_sa, crop_sa);
            const ggml_tensor* attn_inj_uncropped = unwrap_optional_crop(attn_inj, crop_inj);
            const ggml_tensor* attn_out_uncropped = unwrap_optional_crop(attn_out, crop_attn);
            if (crop_sa || crop_inj || crop_attn) {
                if (!rev_layers.empty()) break;
                out.crop_before_last_ffn = true;
                out.inp_out_ids = crop_sa ? crop_sa : (crop_attn ? crop_attn : crop_inj);
            }

            // Find hc_attn_mix consuming inp_sa_uncropped before res1
            auto it_res1 = node_idx.find(res1);
            if (it_res1 == node_idx.end()) break;
            const ggml_tensor* attn_mix_node = nullptr;
            MatchedHcMix hc_attn;
            for (int k = it_res1->second - 1; k >= 0; --k) {
                const ggml_tensor* nk = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), k);
                if (nk->op != GGML_OP_DSV4_HC_PRE && nk->op != GGML_OP_SCALE) continue;
                MatchedHcMix cand_hc;
                const ggml_tensor* cand_res = nullptr;
                if (match_hc_mix(nk, attn_inj_uncropped, cand_hc, cand_res) &&
                    unwrap_single_view(cand_res) == unwrap_single_view(inp_sa_uncropped)) {
                    attn_mix_node = nk;
                    hc_attn = cand_hc;
                    break;
                }
            }
            if (!attn_mix_node) break;

            layer.hc_attn = hc_attn;
            layer.attn_norm_w = hc_attn.w_norm;
            layer.attn_norm_eps = hc_attn.rms_eps;
            if (out.hc_mult <= 1u) {
                out.hc_mult = hc_attn.hc_mult;
                out.hc_low_rank = hc_attn.hc_low_rank;
            }

            const ggml_tensor* dummy_crop = nullptr;
            if (!match_full_attention_branch(attn_out_uncropped, attn_mix_node,
                                             cache_set_rows, idx_scatter_rows, layer, dummy_crop) &&
                !match_gdn_attention_branch(attn_out_uncropped, attn_mix_node, rs_maps, layer)) {
                break;
            }
            if (dummy_crop) return false;

            // Optional PLE layer immediately preceding this layer's hc_attn_mix!
            const ggml_tensor* prev_out = unwrap_single_view(inp_sa_uncropped);
            MatchedPleLayer ple;
            const ggml_tensor *ple_hidden = nullptr, *ple_tbl = nullptr, *ple_rows = nullptr;
            float ple_scale = 1.0f;
            if (match_ple_layer(prev_out, ple, ple_hidden, ple_tbl, ple_rows, ple_scale)) {
                layer.ple = ple;
                out.has_ple = true;
                out.ple_table_w = ple_tbl;
                out.ple_rows_ids = ple_rows;
                out.ple_table_scale = ple_scale;
                out.ple_head_dim = static_cast<uint32_t>(ple_tbl->ne[0]);
                prev_out = ple_hidden;
            }

            rev_layers.push_back(layer);
            cur = prev_out;
        }
        // Unwrap hc_init: GGML_OP_REPEAT(RESHAPE(inpL, [n_embd, 1, M]), [n_embd, hc, M])
        if (cur && cur->op == GGML_OP_REPEAT && cur->src[0]) {
            cur = unwrap_single_view(cur->src[0]);
        }
    } else
    while (cur != nullptr && (cur->op == GGML_OP_ADD || cur->op == GGML_OP_MUL) && cur->src[0] && cur->src[1]) {
        const ggml_tensor* layer_out_node = cur;

        // 4a. Optional layer-end scalar multiplier: cur = MUL(cur, out_scale_1)
        const ggml_tensor* layer_out_scale = nullptr;
        if (cur->op == GGML_OP_MUL) {
            if (is_leaf_weight(cur->src[1]) && cur->src[1]->type == GGML_TYPE_F32 &&
                ggml_nelements(cur->src[1]) == 1) {
                layer_out_scale = cur->src[1];
                cur = unwrap_single_view(cur->src[0]);
            } else if (is_leaf_weight(cur->src[0]) && cur->src[0]->type == GGML_TYPE_F32 &&
                       ggml_nelements(cur->src[0]) == 1) {
                layer_out_scale = cur->src[0];
                cur = unwrap_single_view(cur->src[1]);
            } else {
                break;
            }
        }
        if (!cur || cur->op != GGML_OP_ADD || !cur->src[0] || !cur->src[1]) {
            cur = layer_out_node;
            break;
        }

        // 4b. Optional Gated Per-Layer Residual Input block: ADD(pe_in, ple_post_norm(ple_proj(...)))
        bool has_gple = false;
        const ggml_tensor *gple_gate_w = nullptr, *gple_proj_w = nullptr, *gple_post_norm_w = nullptr;
        float gple_post_norm_eps = 1e-6f;
        GluAct gple_act = GluAct::GeluTanh;
        const ggml_tensor* gple_root_cand = nullptr;
        uint32_t gple_slice_idx = 0;
        const ggml_tensor* gple_slice_crop_ids = nullptr;
        if (match_gated_ple_block(cur->src[1], cur->src[0], gple_gate_w, gple_proj_w,
                                  gple_post_norm_w, gple_post_norm_eps, gple_act,
                                  gple_root_cand, gple_slice_idx, gple_slice_crop_ids)) {
            has_gple = true;
            cur = unwrap_single_view(cur->src[0]);
        } else if (match_gated_ple_block(cur->src[0], cur->src[1], gple_gate_w, gple_proj_w,
                                         gple_post_norm_w, gple_post_norm_eps, gple_act,
                                         gple_root_cand, gple_slice_idx, gple_slice_crop_ids)) {
            has_gple = true;
            cur = unwrap_single_view(cur->src[1]);
        }
        if (has_gple) {
            if (!gated_ple_root) gated_ple_root = gple_root_cand;
            else if (gated_ple_root != gple_root_cand) { cur = layer_out_node; break; }
            if (!cur || cur->op != GGML_OP_ADD || !cur->src[0] || !cur->src[1]) { cur = layer_out_node; break; }
        }

        // 4c. Optional post-FFN residual injection from a strided view of the wide input embedding:
        //   cur = ADD(l_out, VIEW_2D(inp_embd_root, hidden, M, stride, off > 0))
        // Verified against out.input_embd's root tensor after the layer walk completes.
        const ggml_tensor* deepstack_add_node = nullptr;
        if (cur && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1] &&
            ggml_are_same_shape(cur->src[0], cur->src[1])) {
            auto is_strided_input_view = [](const ggml_tensor* t, const ggml_tensor* other) -> bool {
                if (!t || !other || t->op != GGML_OP_VIEW || t->type != GGML_TYPE_F32 ||
                    !t->view_src || t->view_offs == 0 || (t->view_offs % sizeof(float)) != 0 ||
                    t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != sizeof(float) ||
                    t->nb[1] < static_cast<size_t>(t->ne[0]) * sizeof(float) * 2u) {
                    return false;
                }
                const ggml_tensor* ou = unwrap_single_view(other);
                return ou && ou->op == GGML_OP_ADD && ou->src[0] && ou->src[1];
            };
            if (is_strided_input_view(cur->src[1], cur->src[0])) {
                deepstack_add_node = cur->src[1];
                cur = unwrap_single_view(cur->src[0]);
            } else if (is_strided_input_view(cur->src[0], cur->src[1])) {
                deepstack_add_node = cur->src[0];
                cur = unwrap_single_view(cur->src[1]);
            }
        }

        // Residual Add 2: cur = [ffn_post_norm(]ffn_out[)] + ffn_inp (either operand order!)
        const ggml_tensor* ffn_out = nullptr;
        const ggml_tensor* ffn_inp = nullptr;
        const ggml_tensor* ffn_norm_node = nullptr;
        const ggml_tensor* ffn_norm_w = nullptr;
        float ffn_norm_eps = 1e-6f;
        const ggml_tensor* ffn_post_norm_w = nullptr;
        float ffn_post_norm_eps = 1e-6f;
        float ffn_res_scale = 1.0f;
        float ffn_branch_scale = 1.0f;
        const ggml_tensor *w_up = nullptr, *w_gate = nullptr, *w_down = nullptr;
        GluAct ffn_glu_act = GluAct::Silu;
        uint32_t ffn_size = 0;
        bool is_moe_layer = false;
        bool is_parallel_moe_layer = false;
        MatchedMoeFfn moe_ffn;
        MatchedParallelDenseMoe parallel_moe_ffn;

        auto try_ffn_side = [&](const ggml_tensor* cand_ffn_raw, const ggml_tensor* cand_res_raw) -> bool {
            float br_sc = 1.0f, res_sc = 1.0f;
            const ggml_tensor* cand_ffn = unwrap_optional_scale(cand_ffn_raw, br_sc);
            // Find Post-Attention RMSNorm consuming `cand_res_raw` first (so an unscaled residual
            // whose producer happens to be a SCALE node is never wrongly unwrapped).
            auto it_cur = node_idx.find(cur);
            if (it_cur == node_idx.end()) return false;

            auto find_ffn_norm = [&](const ggml_tensor* target,
                                     const ggml_tensor*& out_rn,
                                     const ggml_tensor*& out_w,
                                     float& out_eps) -> bool {
                for (int k = it_cur->second - 1; k >= 0; --k) {
                    const ggml_tensor* nk = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), k);
                    const ggml_tensor* rx = nullptr;
                    const ggml_tensor* rw = nullptr;
                    float reps = 1e-6f;
                    if (match_rmsnorm_mul(nk, rx, rw, reps) &&
                        unwrap_single_view(rx) == unwrap_single_view(target)) {
                        out_rn = nk;
                        out_w = rw;
                        out_eps = reps;
                        return true;
                    }
                }
                return false;
            };

            const ggml_tensor* cand_res = cand_res_raw;
            const ggml_tensor* rn_node = nullptr;
            const ggml_tensor* rn_w = nullptr;
            float rn_eps = 1e-6f;
            if (!find_ffn_norm(cand_res_raw, rn_node, rn_w, rn_eps)) {
                const ggml_tensor* unscaled_res = unwrap_optional_scale(cand_res_raw, res_sc);
                if (unscaled_res == cand_res_raw || !find_ffn_norm(unscaled_res, rn_node, rn_w, rn_eps)) {
                    return false;
                }
                cand_res = unscaled_res;
            }

            // Optional post-FFN RMSNorm (4-Norm sandwich)
            const ggml_tensor* ffn_core = cand_ffn;
            const ggml_tensor* post_nw = nullptr;
            float post_neps = 1e-6f;
            {
                const ggml_tensor *pn_x = nullptr, *pn_w = nullptr;
                float pn_eps = 1e-6f;
                if (match_rmsnorm_mul(unwrap_single_view(cand_ffn), pn_x, pn_w, pn_eps)) {
                    ffn_core = pn_x;
                    post_nw = pn_w;
                    post_neps = pn_eps;
                }
            }

            // 1. Try standard Dense GLU FFN (SwiGLU / GEGLU / GEGLU_ERF / ReluSqr)
            GluAct gact = GluAct::Silu;
            if (match_glu_ffn(ffn_core, rn_node, w_up, w_gate, w_down, ffn_size, gact, allow_f16_proj)) {
                is_moe_layer = false;
                ffn_glu_act = gact;
                ffn_out = cand_ffn;
                ffn_inp = cand_res;
                ffn_norm_node = rn_node;
                ffn_norm_w = rn_w;
                ffn_norm_eps = rn_eps;
                ffn_post_norm_w = post_nw;
                ffn_post_norm_eps = post_neps;
                ffn_res_scale = res_sc;
                ffn_branch_scale = br_sc;
                return true;
            }
            if (res_sc != 1.0f || br_sc != 1.0f) return false;
            // 2. Try Sparse MoE FFN (+ optional Shared Expert)
            if (!post_nw && match_moe_ffn(cand_ffn, rn_node, moe_ffn)) {
                is_moe_layer = true;
                ffn_out = cand_ffn;
                ffn_inp = cand_res;
                ffn_norm_node = rn_node;
                ffn_norm_w = rn_w;
                ffn_norm_eps = rn_eps;
                return true;
            }
            // 3. Try Parallel Dense + Sparse MoE Dual-Branch FFN (independent pre/post norms / router norm)
            if (match_parallel_dense_moe_ffn(cand_ffn, cand_res, cgraph, it_cur->second,
                                             parallel_moe_ffn, embedding)) {
                is_parallel_moe_layer = true;
                is_moe_layer = false;
                ffn_out = cand_ffn;
                ffn_inp = cand_res;
                ffn_norm_w = parallel_moe_ffn.dense_pre_norm_w;
                ffn_norm_eps = parallel_moe_ffn.dense_pre_norm_eps;
                ffn_post_norm_w = parallel_moe_ffn.combined_post_norm_w;
                ffn_post_norm_eps = parallel_moe_ffn.combined_post_norm_eps;
                return true;
            }
            return false;
        };

        if (!try_ffn_side(cur->src[0], cur->src[1]) && !try_ffn_side(cur->src[1], cur->src[0])) {
            cur = layer_out_node;
            break;
        }
        (void)ffn_norm_node;

        // Now ffn_inp must be Residual Add 1: ffn_inp = [attn_post_norm(]attn_out[)] + inpSA
        const ggml_tensor* res1 = unwrap_single_view(ffn_inp);
        if (!res1 || res1->op != GGML_OP_ADD || !res1->src[0] || !res1->src[1]) {
            cur = layer_out_node;
            break;
        }
        // The fused residuals are elementwise, never GGML broadcast ADDs.
        if (!ggml_are_same_shape(res1->src[0], res1->src[1]) ||
            !ggml_are_same_shape(ffn_out, ffn_inp)) return false;

        MatchedLlmLayer layer;
        layer.layer_out = layer_out_node;
        layer.out_scale = layer_out_scale;
        layer.deepstack_add = deepstack_add_node;
        layer.ffn_norm_w = ffn_norm_w;
        layer.ffn_norm_eps = ffn_norm_eps;
        layer.ffn_post_norm_w = ffn_post_norm_w;
        layer.ffn_post_norm_eps = ffn_post_norm_eps;
        layer.ffn_res_scale = ffn_res_scale;
        layer.ffn_branch_scale = ffn_branch_scale;
        layer.has_gated_ple = has_gple;
        layer.gated_ple_gate_w = gple_gate_w;
        layer.gated_ple_proj_w = gple_proj_w;
        layer.gated_ple_post_norm_w = gple_post_norm_w;
        layer.gated_ple_post_norm_eps = gple_post_norm_eps;
        layer.gated_ple_glu_act = gple_act;
        layer.gated_ple_slice_idx = gple_slice_idx;
        layer.is_moe = is_moe_layer;
        layer.is_parallel_dense_moe = is_parallel_moe_layer;
        if (is_parallel_moe_layer) {
            layer.parallel_moe = parallel_moe_ffn;
            layer.ffn_size = parallel_moe_ffn.dense_ffn_size;
        } else if (is_moe_layer) {
            layer.moe = moe_ffn;
            layer.ffn_size = moe_ffn.ffn_exp_size;
        } else {
            layer.w_up = w_up;
            layer.w_gate = w_gate;
            layer.w_down = w_down;
            layer.ffn_glu_act = ffn_glu_act;
            layer.ffn_size = ffn_size;
        }

        const ggml_tensor* prev_layer_out = nullptr;
        bool matched_attn = false;

        auto try_attn_side = [&](const ggml_tensor* cand_attn_raw, const ggml_tensor* cand_inpSA_raw) -> bool {
            float attn_br_sc = 1.0f, attn_res_sc = 1.0f;
            const ggml_tensor* cand_attn = unwrap_optional_scale(cand_attn_raw, attn_br_sc);
            // Optional post-attention RMSNorm (4-Norm sandwich)
            const ggml_tensor* attn_core = cand_attn;
            const ggml_tensor* attn_post_nw = nullptr;
            float attn_post_neps = 1e-6f;
            {
                const ggml_tensor *pn_x = nullptr, *pn_w = nullptr;
                float pn_eps = 1e-6f;
                if (match_rmsnorm_mul(unwrap_single_view(cand_attn), pn_x, pn_w, pn_eps)) {
                    attn_core = pn_x;
                    attn_post_nw = pn_w;
                    attn_post_neps = pn_eps;
                }
            }

            // Fast lookup: scan nodes before res1 for MUL(RMS_NORM(target_inp), w).
            // Try direct cand_inpSA_raw first (so a scaled embedding like sqrt(H)*GET_ROWS is
            // never wrongly unwrapped as a residual scale), then unwrap optional residual scale,
            // then fall back to unwrapping crop_before_last_ffn!
            auto it_res1 = node_idx.find(res1);
            if (it_res1 == node_idx.end()) return false;
            int lim = it_res1->second;
            auto find_attn_norm = [&](const ggml_tensor* target_in,
                                      const ggml_tensor*& out_node,
                                      const ggml_tensor*& out_w,
                                      float& out_eps, bool exact = false) -> bool {
                for (int k = lim - 1; k >= 0; --k) {
                    const ggml_tensor* nk = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), k);
                    const ggml_tensor* rx = nullptr;
                    const ggml_tensor* rw = nullptr;
                    float reps = 1e-6f;
                    if (match_rmsnorm_mul(nk, rx, rw, reps) &&
                        (exact ? rx == target_in : unwrap_single_view(rx) == unwrap_single_view(target_in))) {
                        out_node = nk;
                        out_w = rw;
                        out_eps = reps;
                        return true;
                    }
                }
                return false;
            };

            const ggml_tensor* attn_norm_node = nullptr;
            const ggml_tensor* attn_norm_w = nullptr;
            float attn_norm_eps = 1e-6f;
            const ggml_tensor* crop_sa = nullptr;
            const ggml_tensor* cand_inpSA = cand_inpSA_raw;
            const ggml_tensor* inp_sa_for_prev = cand_inpSA;
            bool direct_pruned_sa = false;

            if (find_attn_norm(cand_inpSA_raw, attn_norm_node, attn_norm_w, attn_norm_eps)) {
                const ggml_tensor* pids = nullptr;
                const ggml_tensor* unpruned = unwrap_optional_crop(cand_inpSA_raw, pids);
                if (pids != nullptr) {
                    crop_sa = pids;
                    inp_sa_for_prev = unpruned;
                    direct_pruned_sa = true;
                }
            } else {
                const ggml_tensor* unscaled_sa = unwrap_optional_scale(cand_inpSA_raw, attn_res_sc);
                if (unscaled_sa != cand_inpSA_raw &&
                    find_attn_norm(unscaled_sa, attn_norm_node, attn_norm_w, attn_norm_eps)) {
                    cand_inpSA = unscaled_sa;
                    inp_sa_for_prev = unscaled_sa;
                    const ggml_tensor* pids = nullptr;
                    const ggml_tensor* unpruned = unwrap_optional_crop(unscaled_sa, pids);
                    if (pids != nullptr) {
                        crop_sa = pids;
                        inp_sa_for_prev = unpruned;
                        direct_pruned_sa = true;
                    }
                } else {
                    cand_inpSA = unscaled_sa;
                    const ggml_tensor* inp_sa_uncropped = cand_inpSA;
                    if (!cand_inpSA->src[0] ||
                        !take_output_rows(inp_sa_uncropped, crop_sa, res1->ne[0], cand_inpSA->src[0]->ne[1]) ||
                        !crop_sa || !find_attn_norm(inp_sa_uncropped, attn_norm_node, attn_norm_w, attn_norm_eps, true)) {
                        return false;
                    }
                    inp_sa_for_prev = inp_sa_uncropped;
                }
            }

            const ggml_tensor* crop_attn = nullptr;
            const int64_t width = attn_norm_node->ne[0], rows = attn_norm_node->ne[1];
            if (!take_output_rows(attn_core, crop_attn, width, rows)) return false;
            // Pure-DAG: post-attention RMSNorm may precede GET_ROWS(cur, inp_out_ids) on the
            // last layer. RMSNorm is row-wise so GET_ROWS(RMSNorm(x), ids) == RMSNorm(GET_ROWS(x, ids)).
            if (crop_attn != nullptr && attn_post_nw == nullptr) {
                const ggml_tensor *pn_x = nullptr, *pn_w = nullptr;
                float pn_eps = 1e-6f;
                if (match_rmsnorm_mul(unwrap_single_view(attn_core), pn_x, pn_w, pn_eps)) {
                    attn_core = pn_x;
                    attn_post_nw = pn_w;
                    attn_post_neps = pn_eps;
                }
            }
            MatchedLlmLayer tmp = layer;
            tmp.attn_norm_w = attn_norm_w;
            tmp.attn_norm_eps = attn_norm_eps;
            tmp.attn_post_norm_w = attn_post_nw;
            tmp.attn_post_norm_eps = attn_post_neps;
            tmp.attn_res_scale = attn_res_sc;
            tmp.attn_branch_scale = attn_br_sc;

            // Parallel ShortConv + Full Attention with channel-wise lerp:
            //   y = ADD(y_conv, MUL(SUB(y_attn, y_conv), local_mix_w))
            auto try_parallel_shortconv_attn = [&]() -> bool {
                const ggml_tensor* mix_add = unwrap_single_view(attn_core);
                if (!mix_add || mix_add->op != GGML_OP_ADD || !mix_add->src[0] || !mix_add->src[1]) {
                    return false;
                }
                auto try_pair = [&](const ggml_tensor* cand_conv, const ggml_tensor* cand_mul) -> bool {
                    const ggml_tensor* m = unwrap_single_view(cand_mul);
                    if (!m || m->op != GGML_OP_MUL || !m->src[0] || !m->src[1]) return false;
                    const ggml_tensor* sub_n = nullptr;
                    const ggml_tensor* mix_w = nullptr;
                    auto check_m = [&](const ggml_tensor* a, const ggml_tensor* b) -> bool {
                        const ggml_tensor* ua = unwrap_single_view(a);
                        const ggml_tensor* ub = unwrap_single_view(b);
                        if (!ua || ua->op != GGML_OP_SUB || !ua->src[0] || !ua->src[1]) return false;
                        if (!ub || !is_leaf_weight(ub) || ub->type != GGML_TYPE_F32 ||
                            !ggml_is_contiguous(ub) || ub->ne[0] != width ||
                            ub->ne[1] != 1 || ub->ne[2] != 1 || ub->ne[3] != 1) {
                            return false;
                        }
                        if (unwrap_single_view(ua->src[1]) != unwrap_single_view(cand_conv)) return false;
                        sub_n = ua;
                        mix_w = ub;
                        return true;
                    };
                    if (!check_m(m->src[0], m->src[1]) && !check_m(m->src[1], m->src[0])) return false;

                    MatchedLlmLayer sc_tmp = tmp;
                    if (!match_shortconv_branch(cand_conv, attn_norm_node, rs_maps, sc_tmp, embedding)) {
                        return false;
                    }
                    const ggml_tensor* dummy_crop = crop_attn;
                    if (!match_full_attention_branch(sub_n->src[0], attn_norm_node, cache_set_rows,
                                                     idx_scatter_rows, tmp, dummy_crop, allow_f16_proj)) {
                        return false;
                    }
                    tmp.has_parallel_shortconv = true;
                    tmp.local_mix_w = mix_w;
                    tmp.shortconv_in_proj = sc_tmp.shortconv_in_proj;
                    tmp.shortconv_conv_w = sc_tmp.shortconv_conv_w;
                    tmp.shortconv_out_proj = sc_tmp.shortconv_out_proj;
                    tmp.shortconv_states_all = sc_tmp.shortconv_states_all;
                    tmp.shortconv_s_copy = sc_tmp.shortconv_s_copy;
                    tmp.shortconv_kernel = sc_tmp.shortconv_kernel;
                    tmp.shortconv_n_seqs = sc_tmp.shortconv_n_seqs;
                    tmp.shortconv_n_seq_tokens = sc_tmp.shortconv_n_seq_tokens;
                    tmp.shortconv_rs_head = sc_tmp.shortconv_rs_head;
                    tmp.shortconv_rs_zero = sc_tmp.shortconv_rs_zero;
                    tmp.shortconv_rs_in_place = sc_tmp.shortconv_rs_in_place;
                    return true;
                };
                return try_pair(mix_add->src[0], mix_add->src[1]) ||
                       try_pair(mix_add->src[1], mix_add->src[0]);
            };

            if (try_parallel_shortconv_attn() ||
                match_full_attention_branch(attn_core, attn_norm_node, cache_set_rows, idx_scatter_rows, tmp, crop_attn, allow_f16_proj) ||
                match_gdn_attention_branch(attn_core, attn_norm_node, rs_maps, tmp, embedding) ||
                match_shortconv_branch(attn_core, attn_norm_node, rs_maps, tmp, embedding)) {
                if (direct_pruned_sa) {
                    // Mid-graph prune_shared: only valid before KV-shared suffix (all layers at or after must be kv_shared)
                    if (!tmp.kv_shared || out.prune_ids != nullptr || crop_attn) return false;
                    for (const auto& rl : rev_layers) {
                        if (!rl.kv_shared) return false;
                    }
                    out.prune_ids = crop_sa;
                    out.post_prune_M = static_cast<uint32_t>(crop_sa->ne[0]);
                    prune_before_rev_idx = static_cast<int32_t>(rev_layers.size());
                } else if (crop_sa || crop_attn) {
                    // proj(gated[I]) + residual[I] commutes with computing all
                    // rows only when both operands select exactly the same I.
                    const int64_t expected_out =
                        (out.has_lm_head || out.has_output_norm)
                            ? static_cast<int64_t>(out.n_outputs)
                            : (crop_attn ? crop_attn->ne[0] : 0);
                    if (!rev_layers.empty() || out.inp_out_ids || out.inp_prune_keep ||
                        crop_sa != crop_attn || expected_out < 0 ||
                        (has_gple && gple_slice_crop_ids != crop_sa) ||
                        !is_f32_matrix(inp_sa_for_prev, width, rows) ||
                        unwrap_single_view(inp_sa_for_prev) != unwrap_flatten(inp_sa_for_prev) ||
                        !is_f32_matrix(cand_attn, width, expected_out) ||
                        !is_f32_matrix(res1, width, expected_out) ||
                        !is_f32_matrix(layer_out_node, width, expected_out)) return false;
                    out.crop_before_last_ffn = true;
                    out.inp_out_ids = crop_attn;
                    if (!out.has_lm_head && !out.has_output_norm) {
                        out.n_outputs = static_cast<uint32_t>(expected_out);
                    }
                }
                layer = tmp;
                prev_layer_out = inp_sa_for_prev;
                return true;
            }
            return false;
        };

        matched_attn = try_attn_side(res1->src[0], res1->src[1]) ||
                       try_attn_side(res1->src[1], res1->src[0]);
        if (!matched_attn) {
            // A recognized FFN with an unsupported attention branch is not
            // an input boundary. Do not silently fuse just the suffix.
            return false;
        }

        rev_layers.push_back(layer);
        if (prev_layer_out && prev_layer_out->op == GGML_OP_VIEW &&
            prev_layer_out->view_src && prev_layer_out->ne[0] != prev_layer_out->view_src->ne[0]) {
            cur = prev_layer_out;
        } else {
            cur = unwrap_single_view(prev_layer_out);
        }
    }

    if (rev_layers.empty()) return false;
    std::reverse(rev_layers.begin(), rev_layers.end());
    out.layers = std::move(rev_layers);
    out.input_embd = cur;
    if (!out.input_embd || out.input_embd->type != GGML_TYPE_F32) return false;

    // Validate any post-FFN strided input residual injections against out.input_embd's root tensor.
    {
        auto root_view_and_off = [](const ggml_tensor* t, size_t& out_off) -> const ggml_tensor* {
            out_off = 0;
            int guard = 0;
            while (t && t->view_src && guard++ < 16) {
                out_off += t->view_offs;
                t = t->view_src;
            }
            return t;
        };
        size_t inp_off = 0;
        const ggml_tensor* inp_root = root_view_and_off(out.input_embd, inp_off);
        const bool inp_is_right_zero_pad =
            inp_root && inp_root->op == GGML_OP_PAD && inp_root->src[0] &&
            op_param_i32(inp_root, 0) == 0 && op_param_i32(inp_root, 2) == 0 &&
            op_param_i32(inp_root, 4) == 0 && op_param_i32(inp_root, 6) == 0 &&
            op_param_i32(inp_root, 8) == 0 &&
            inp_root->src[0]->ne[0] == out.input_embd->ne[0] &&
            inp_root->src[0]->ne[1] == out.input_embd->ne[1] &&
            inp_off == 0;
        bool all_zero_padded = inp_is_right_zero_pad;
        for (const auto& l : out.layers) {
            if (!l.deepstack_add) continue;
            out.has_deepstack = true;
            size_t ds_off = 0;
            const ggml_tensor* ds_root = root_view_and_off(l.deepstack_add, ds_off);
            const size_t row_bytes = static_cast<size_t>(out.input_embd->ne[0]) * sizeof(float);
            if (!ds_root || ds_root != inp_root ||
                l.deepstack_add->nb[1] != out.input_embd->nb[1] ||
                ds_off + row_bytes > l.deepstack_add->nb[1]) {
                return false;
            }
            if (!inp_is_right_zero_pad || ds_off < row_bytes) {
                all_zero_padded = false;
            }
        }
        out.deepstack_zero_padded = out.has_deepstack && all_zero_padded;
    }

    if (prune_before_rev_idx >= 0) {
        out.prune_before_layer = static_cast<int32_t>(out.layers.size()) - 1 - prune_before_rev_idx;
    }

    // Resolve kv_owner_layer for any KV-shared layer
    for (size_t i = 0; i < out.layers.size(); ++i) {
        auto& l = out.layers[i];
        if (!l.is_gdn && !l.is_gdp && l.kv_shared) {
            for (size_t j = 0; j < i; ++j) {
                const auto& prev = out.layers[j];
                if (!prev.is_gdn && !prev.is_gdp && !prev.kv_shared &&
                    prev.k_cache == l.k_cache && prev.v_cache == l.v_cache) {
                    l.kv_owner_layer = static_cast<int32_t>(j);
                    break;
                }
            }
            // Standalone LLM execution requires every KV-shared layer to resolve to an
            // in-graph owner; external-KV assistant drafts are matched via match_mtp_graph
            // (which passes max_node_idx >= 0).
            if (max_node_idx < 0 && l.kv_owner_layer < 0) return false;
        }
    }

    // Resolve value_res_owner_layer for any layer with cross-layer Value Residual
    for (size_t i = 0; i < out.layers.size(); ++i) {
        auto& l = out.layers[i];
        if (!l.has_value_residual) continue;
        const ggml_tensor* v0_root = strip_views(l.value_res_v0_src, /*strip_cont=*/true);
        for (size_t j = 0; j < i; ++j) {
            const auto& prev = out.layers[j];
            if (!prev.is_gdn && !prev.is_gdp && !prev.is_shortconv &&
                prev.v_proj_tensor != nullptr && prev.v_proj_tensor == v0_root &&
                prev.n_kv_heads == l.value_res_n_kv_0 && prev.head_dim == l.head_dim) {
                l.value_res_owner_layer = static_cast<int32_t>(j);
                out.layers[j].is_value_residual_anchor = true;
                out.has_value_residual = true;
                break;
            }
        }
        if (l.value_res_owner_layer < 0) return false;
    }

    // Match Gated Per-Layer Residual Input prologue if any layer uses gated PLE
    if (gated_ple_root != nullptr) {
        uint32_t ple_dim = 0;
        for (const auto& l : out.layers) {
            if (l.has_gated_ple) {
                ple_dim = static_cast<uint32_t>(l.gated_ple_gate_w->ne[1]);
                break;
            }
        }
        if (ple_dim == 0 || (ple_dim % 64u) != 0) return false;
        if (!match_gated_ple_prologue(gated_ple_root, out.input_embd,
                                      static_cast<uint32_t>(out.layers.size()), ple_dim,
                                      out.gated_ple_tok_embd_w, out.gated_ple_tok_embd_ids,
                                      out.gated_ple_tok_embd_scale, out.gated_ple_model_proj_w,
                                      out.gated_ple_proj_norm_w, out.gated_ple_proj_norm_eps,
                                      out.gated_ple_proj_norm_scale)) {
            return false;
        }
        out.has_gated_ple = true;
        out.gated_ple_dim = ple_dim;
    }

    // Detect fused input GET_ROWS(tok_embd, inp_tokens) [* optional scale] [-> optional weighted/weightless embd_norm]
    if (!out.has_deepstack) {
        const ggml_tensor* emb_node = unwrap_single_view(out.input_embd);
        const ggml_tensor *rn_in = nullptr, *rn_w = nullptr;
        float rn_eps = 1e-6f;
        if (match_rmsnorm_mul(emb_node, rn_in, rn_w, rn_eps)) {
            out.has_embd_norm = true;
            out.embd_norm_w = rn_w;
            out.embd_norm_eps = rn_eps;
            emb_node = unwrap_single_view(rn_in);
        } else if (emb_node && emb_node->op == GGML_OP_RMS_NORM && emb_node->src[0]) {
            out.has_embd_norm = true;
            out.embd_norm_w = nullptr;
            out.embd_norm_eps = op_param_f32(emb_node, 0);
            emb_node = unwrap_single_view(emb_node->src[0]);
        }
        float emb_scale = 1.0f;
        if (emb_node && emb_node->op == GGML_OP_SCALE && emb_node->src[0] &&
            op_param_f32(emb_node, 1) == 0.0f) {
            emb_scale = op_param_f32(emb_node, 0);
            emb_node = unwrap_single_view(emb_node->src[0]);
        }
        if (emb_node && emb_node->op == GGML_OP_GET_ROWS && emb_node->src[0] && emb_node->src[1] &&
            emb_node->src[1]->type == GGML_TYPE_I32 &&
            is_supported_mm_weight_type(emb_node->src[0]->type)) {
            out.has_fused_get_rows = true;
            out.tok_embd_weight = emb_node->src[0];
            out.tok_embd_ids = emb_node->src[1];
            out.tok_embd_scale = emb_scale;
        }
    }

    out.hidden_size = static_cast<uint32_t>(out.input_embd->ne[0]);
    out.M = static_cast<uint32_t>(out.input_embd->ne[1]);
    if (out.hidden_size == 0 || (out.hidden_size % 64u) != 0 || out.M == 0) return false;
    bool crop_before_output_norm = false;
    if (out.inp_prune_keep != nullptr && out.prune_ids == nullptr && out.inp_out_ids == nullptr &&
        !out.has_gated_ple && !out.has_hc && !out.has_linear_hc && pre_norm_crop_node != nullptr) {
        const ggml_tensor* tmp_crop = pre_norm_crop_node;
        const ggml_tensor* promoted_ids = nullptr;
        if (take_output_rows(tmp_crop, promoted_ids, out.hidden_size, out.M) &&
            promoted_ids == out.inp_prune_keep) {
            out.inp_out_ids = promoted_ids;
            out.inp_prune_keep = nullptr;
            crop_before_output_norm = true;
        }
    }
    // A cropped head with no requested rows is common in intermediate
    // ubatches with backend sampling. The full hidden stream still feeds
    // NextN but out_ids has zero bytes. Any dummy sampler sees PAD zeros.
    if (out.has_lm_head && out.n_outputs == 0) {
        out.last_node_idx = node_idx.at(out.logits_tensor);
        out.sampling_tail = {};
        out.sampled_rows.clear();
        out.sampled_token_tensor = nullptr;
        out.has_unhandled_tail = out.last_node_idx < n_nodes - 1;
    } else if (!out.has_lm_head && out.n_outputs == 0 && !out.inp_out_ids) {
        out.n_outputs = out.M;
    }
    if (out.inp_out_ids && ggml_nelements(out.inp_out_ids) < out.n_outputs) return false;
    if (out.inp_out_ids && !out.has_hc) {
        if (out.inp_out_ids->ne[0] != out.n_outputs || out.inp_prune_keep ||
            (out.has_output_norm &&
             !is_f32_matrix(out.output_norm_tensor, out.hidden_size,
                            (out.crop_before_last_ffn || crop_before_output_norm) ? out.n_outputs : out.M))) return false;
    }
    if (out.has_ple && out.ple_rows_ids != nullptr && out.M > 0) {
        out.ple_n_heads = static_cast<uint32_t>(out.ple_rows_ids->ne[0] / out.M);
    }

    // Verify all layers have consistent hidden_size and supported dimensions
    for (const auto& l : out.layers) {
        if ((l.ffn_size % 64u) != 0) return false;
        if (static_cast<uint32_t>(l.attn_norm_w->ne[0]) != out.hidden_size) return false;
        if (l.is_shortconv || l.has_parallel_shortconv) {
            out.has_shortconv = true;
        }
        if (l.attn_res_scale != 1.0f || l.attn_branch_scale != 1.0f ||
            l.ffn_res_scale != 1.0f || l.ffn_branch_scale != 1.0f) {
            out.has_scaled_residual = true;
        }
        if (l.is_parallel_dense_moe) {
            out.has_parallel_dense_moe = true;
            if ((l.parallel_moe.moe.ffn_exp_size % 64u) != 0) return false;
        } else if (l.is_moe) {
            out.has_moe = true;
            if (l.moe.has_shared_expert && (l.moe.ffn_shexp_size % 64u) != 0) return false;
        }
    }

    if (embedding) {
        for (const auto& l : out.layers) {
            if (l.gdn_wqkv_z || l.gdn_wbeta_alpha || l.is_shortconv || l.has_parallel_shortconv ||
                l.is_parallel_dense_moe || l.has_value_residual) return false;
        }
    }
    if (embedding && (out.has_moe || out.has_hc || out.has_linear_hc || !out.has_output_norm ||
                      out.has_lm_head || out.h_nextn_dev)) return false;
    if (!embedding && out.has_lm_head && out.lm_head_w != nullptr && out.lm_head_w->type == GGML_TYPE_F32) {
        if (out.has_moe || out.has_hc || out.has_linear_hc || out.has_parallel_dense_moe ||
            !(out.has_shortconv || out.has_embd_norm || out.has_value_residual || out.has_scaled_residual)) {
            return false;
        }
    }
    if (!embedding && out.has_lm_head && out.lm_head_w != nullptr && out.lm_head_w->type == GGML_TYPE_F16) {
        if (out.has_moe || out.has_hc || out.has_linear_hc || out.has_shortconv ||
            out.has_parallel_dense_moe || !out.has_output_norm) {
            return false;
        }
        for (const auto& l : out.layers) {
            if (l.is_gdn) return false;
        }
    }
    out.embedding_output = embedding;

    // Dense binds separate projections directly. MoE has its own auxiliary
    // pack for floating-point gate weights and must retain that path.
    if (!out.has_moe && !out.has_hc && !out.has_linear_hc) {
        for (const auto& l : out.layers) {
            if (!l.is_gdn) continue;
            const int64_t values = int64_t(l.gdn_head_dim) * l.gdn_num_v_heads;
            const int64_t qkv = values + 2 * int64_t(l.gdn_head_dim) * l.gdn_num_k_heads;
            auto binds = [&](const ggml_tensor* w, int64_t in, int64_t n) {
                return is_dense_projection(w, embedding) && ggml_is_matrix(w) && ggml_is_contiguous(w) &&
                       w->op == GGML_OP_NONE && w->ne[0] == in && w->ne[1] == n;
            };
            if (!binds(l.gdn_walpha, out.hidden_size, l.gdn_num_v_heads) ||
                !binds(l.gdn_wbeta, out.hidden_size, l.gdn_num_v_heads) ||
                !binds(l.gdn_wqkv, out.hidden_size, qkv) || !binds(l.gdn_wz, out.hidden_size, values) ||
                !binds(l.gdn_wout, values, out.hidden_size)) return false;
        }
    }

    // Compute structural hash (topology + weight pointers + dimensions + SWA/RoPE params) for O(1) Plan Cache lookup.
    // Deliberately exclude M / n_outputs / crop_before_last_ffn so prefill plans (which key on
    // cur_M and kv_bucket explicitly) are reused across ubatches with different n_outputs!
    auto f32_hash_bits = [](float v) -> uint64_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        return static_cast<uint64_t>(u);
    };
    uint64_t h = 0x517cc1b727220a95ULL;
    hash_combine(h, static_cast<uint64_t>(out.layers.size()));
    hash_combine(h, out.hidden_size);
    hash_combine(h, (out.has_moe ? 1ULL : 0ULL) | (out.has_hc ? 2ULL : 0ULL) |
                    (out.has_ple ? 4ULL : 0ULL) | (out.embedding_output ? 8ULL : 0ULL) |
                    (out.has_gated_ple ? 16ULL : 0ULL) | (out.prune_ids ? 32ULL : 0ULL) |
                    (out.inp_prune_keep ? 64ULL : 0ULL) | (out.has_shortconv ? 128ULL : 0ULL) |
                    (out.has_parallel_dense_moe ? 256ULL : 0ULL) | (out.has_embd_norm ? 512ULL : 0ULL) |
                    (out.has_linear_hc ? 1024ULL : 0ULL) |
                    (out.has_deepstack ? 2048ULL : 0ULL) |
                    (out.deepstack_zero_padded ? 4096ULL : 0ULL) |
                    (out.has_value_residual ? 8192ULL : 0ULL) |
                    (out.has_scaled_residual ? 16384ULL : 0ULL));
    hash_combine(h, out.has_embd_norm ? f32_hash_bits(out.embd_norm_eps) : 0ULL);
    hash_combine(h, out.embd_norm_w ? reinterpret_cast<uintptr_t>(out.embd_norm_w->data) : 0ULL);
    hash_combine(h, f32_hash_bits(out.logit_scale));
    hash_combine(h, static_cast<uint64_t>(out.gated_ple_dim));
    hash_combine(h, static_cast<uint64_t>(out.prune_before_layer + 1));
    hash_combine(h, f32_hash_bits(out.logit_softcap));
    hash_combine(h, static_cast<uint64_t>(out.hc_mult));
    hash_combine(h, out.has_output_norm ? reinterpret_cast<uintptr_t>(out.output_norm_w->data)
                                        : (out.hc_head.active ? reinterpret_cast<uintptr_t>(out.hc_head.w_norm->data) : 0ULL));
    hash_combine(h, out.has_lm_head ? reinterpret_cast<uintptr_t>(out.lm_head_w->data) : 0ULL);
    hash_combine(h, (out.has_lm_head && out.lm_head_b) ? reinterpret_cast<uintptr_t>(out.lm_head_b->data) : 0ULL);
    const ggml_tensor* first_fa_mask = nullptr;
    for (const auto& l : out.layers) {
        hash_combine(h, (l.is_gdn ? 1ULL : 0ULL) | (l.is_moe ? 2ULL : 0ULL) | (l.has_full_qk_norm ? 4ULL : 0ULL) |
                        (l.is_hc ? 8ULL : 0ULL) | (l.qsa.active ? 16ULL : 0ULL) | (l.ple.active ? 32ULL : 0ULL) |
                        (l.kv_shared ? 64ULL : 0ULL) | (l.k_eq_v ? 128ULL : 0ULL) |
                        (l.has_v_norm ? 256ULL : 0ULL) | (l.attn_post_norm_w ? 512ULL : 0ULL) |
                        (l.ffn_post_norm_w ? 1024ULL : 0ULL) | (l.out_scale ? 2048ULL : 0ULL) |
                        (l.has_gated_ple ? 4096ULL : 0ULL) | (l.is_shortconv ? 8192ULL : 0ULL) |
                        (l.is_parallel_dense_moe ? 16384ULL : 0ULL) | (l.has_rope ? 0ULL : 32768ULL) |
                        (static_cast<uint64_t>(l.ffn_glu_act) << 16) |
                        (l.is_linear_hc ? (1ULL << 20) : 0ULL) | (l.has_ffn ? 0ULL : (1ULL << 21)) |
                        (l.is_gdp ? (1ULL << 22) : 0ULL) | (l.direct_idx.active ? (1ULL << 23) : 0ULL) |
                        (l.direct_idx.sparse_active ? (1ULL << 24) : 0ULL) |
                        (l.ffn_is_non_gated_relu_sqr ? (1ULL << 25) : 0ULL) |
                        (l.deepstack_add ? (1ULL << 26) : 0ULL) |
                        (l.wqkv ? (1ULL << 27) : 0ULL) |
                        (l.attn_output_gate_per_head ? (1ULL << 28) : 0ULL) |
                        (l.qk_norm_post_rope ? (1ULL << 29) : 0ULL) |
                        (l.has_parallel_shortconv ? (1ULL << 30) : 0ULL) |
                        (l.has_value_residual ? (1ULL << 31) : 0ULL) |
                        (l.is_value_residual_anchor ? (1ULL << 32) : 0ULL));
        if (l.attn_res_scale != 1.0f || l.attn_branch_scale != 1.0f ||
            l.ffn_res_scale != 1.0f || l.ffn_branch_scale != 1.0f) {
            hash_combine(h, f32_hash_bits(l.attn_res_scale));
            hash_combine(h, f32_hash_bits(l.attn_branch_scale));
            hash_combine(h, f32_hash_bits(l.ffn_res_scale));
            hash_combine(h, f32_hash_bits(l.ffn_branch_scale));
        }
        if (l.has_parallel_shortconv) {
            hash_combine(h, reinterpret_cast<uintptr_t>(l.shortconv_in_proj->data));
            hash_combine(h, reinterpret_cast<uintptr_t>(l.shortconv_conv_w->data));
            hash_combine(h, reinterpret_cast<uintptr_t>(l.shortconv_out_proj->data));
            hash_combine(h, reinterpret_cast<uintptr_t>(l.local_mix_w->data));
            hash_combine(h, static_cast<uint64_t>(l.shortconv_kernel));
        }
        if (l.has_value_residual) {
            hash_combine(h, reinterpret_cast<uintptr_t>(l.value_res_z_w->data));
            hash_combine(h, reinterpret_cast<uintptr_t>(l.value_res_lambda_w->data));
            hash_combine(h, static_cast<uint64_t>(l.value_res_owner_layer + 1));
            hash_combine(h, f32_hash_bits(l.value_res_z_scale));
            hash_combine(h, f32_hash_bits(l.value_res_gate_scale));
        }
        hash_combine(h, static_cast<uint64_t>(l.head_dim));
        hash_combine(h, static_cast<uint64_t>(l.n_kv_heads));
        hash_combine(h, static_cast<uint64_t>(l.ffn_size));
        hash_combine(h, reinterpret_cast<uintptr_t>(l.attn_norm_w->data));
        if (l.attn_post_norm_w) hash_combine(h, f32_hash_bits(l.attn_post_norm_eps));
        if (l.ffn_post_norm_w) hash_combine(h, f32_hash_bits(l.ffn_post_norm_eps));
        if (l.is_parallel_dense_moe) {
            hash_combine(h, reinterpret_cast<uintptr_t>(l.parallel_moe.dense_down_w->data));
            hash_combine(h, reinterpret_cast<uintptr_t>(l.parallel_moe.moe.down_exps_w->data));
            hash_combine(h, l.parallel_moe.moe.down_exps_scale ? 1ULL : 0ULL);
            if (l.parallel_moe.moe.down_exps_scale) {
                hash_combine(h, static_cast<uint64_t>(l.parallel_moe.moe.down_exps_scale->ne[0]));
                hash_combine(h, reinterpret_cast<uintptr_t>(l.parallel_moe.moe.down_exps_scale->data));
            }
            hash_combine(h, reinterpret_cast<uintptr_t>(l.parallel_moe.moe.gate_inp_w->data));
            hash_combine(h, static_cast<uint64_t>(l.parallel_moe.moe.n_experts));
            hash_combine(h, static_cast<uint64_t>(l.parallel_moe.moe.top_k));
            hash_combine(h, static_cast<uint64_t>(l.parallel_moe.moe.glu_act));
        } else if (l.is_moe) {
            hash_combine(h, reinterpret_cast<uintptr_t>(l.moe.down_exps_w->data));
            hash_combine(h, l.moe.down_exps_scale ? 1ULL : 0ULL);
            if (l.moe.down_exps_scale) {
                hash_combine(h, static_cast<uint64_t>(l.moe.down_exps_scale->ne[0]));
                hash_combine(h, reinterpret_cast<uintptr_t>(l.moe.down_exps_scale->data));
            }
            hash_combine(h, reinterpret_cast<uintptr_t>(l.moe.gate_inp_w->data));
            hash_combine(h, static_cast<uint64_t>(l.moe.n_experts));
            hash_combine(h, static_cast<uint64_t>(l.moe.top_k));
            hash_combine(h, static_cast<uint64_t>(l.moe.glu_act));
            if (l.moe.glu_act == GluAct::SwigluOai) {
                hash_combine(h, f32_hash_bits(l.moe.glu_alpha));
                hash_combine(h, f32_hash_bits(l.moe.glu_limit));
            }
            hash_combine(h, l.moe.gate_inp_b ? 1ULL : 0ULL);
            hash_combine(h, l.moe.gate_inp_b ? reinterpret_cast<uintptr_t>(l.moe.gate_inp_b->data) : 0ULL);
            hash_combine(h, l.moe.gate_exps_b ? 1ULL : 0ULL);
            hash_combine(h, l.moe.gate_exps_b ? reinterpret_cast<uintptr_t>(l.moe.gate_exps_b->data) : 0ULL);
            hash_combine(h, l.moe.up_exps_b ? 1ULL : 0ULL);
            hash_combine(h, l.moe.up_exps_b ? reinterpret_cast<uintptr_t>(l.moe.up_exps_b->data) : 0ULL);
            hash_combine(h, l.moe.gate_up_exps_b ? 1ULL : 0ULL);
            hash_combine(h, l.moe.gate_up_exps_b ? reinterpret_cast<uintptr_t>(l.moe.gate_up_exps_b->data) : 0ULL);
            hash_combine(h, l.moe.down_exps_b ? 1ULL : 0ULL);
            hash_combine(h, l.moe.down_exps_b ? reinterpret_cast<uintptr_t>(l.moe.down_exps_b->data) : 0ULL);
            hash_combine(h, static_cast<uint64_t>(l.moe.latent_dim));
        } else if (l.has_ffn && l.w_down) {
            hash_combine(h, reinterpret_cast<uintptr_t>(l.w_down->data));
        }
        if (l.is_gdn) {
            const ggml_tensor* qkv_ptr = l.gdn_wqkv_z ? l.gdn_wqkv_z : l.gdn_wqkv;
            hash_combine(h, qkv_ptr ? reinterpret_cast<uintptr_t>(qkv_ptr->data) : 0ULL);
            hash_combine(h, reinterpret_cast<uintptr_t>(l.gdn_ssm_states_all->data));
        } else if (l.is_gdp) {
            hash_combine(h, reinterpret_cast<uintptr_t>(l.gdp.wq->data));
            hash_combine(h, reinterpret_cast<uintptr_t>(l.gdp.wo->data));
            hash_combine(h, reinterpret_cast<uintptr_t>(l.gdp.ssm_states_all->data));
            hash_combine(h, static_cast<uint64_t>(l.gdp.num_heads));
            hash_combine(h, static_cast<uint64_t>(l.gdp.householder));
        } else if (l.is_shortconv) {
            hash_combine(h, reinterpret_cast<uintptr_t>(l.shortconv_in_proj->data));
            hash_combine(h, reinterpret_cast<uintptr_t>(l.shortconv_conv_w->data));
            hash_combine(h, reinterpret_cast<uintptr_t>(l.shortconv_out_proj->data));
            hash_combine(h, static_cast<uint64_t>(l.shortconv_kernel));
            hash_combine(h, l.shortconv_states_all ? reinterpret_cast<uintptr_t>(l.shortconv_states_all->data) : 0ULL);
        } else {
            if (!first_fa_mask && l.kq_mask) first_fa_mask = l.kq_mask;
            const ggml_tensor* q_key = l.wqkv ? l.wqkv : l.wq;
            hash_combine(h, q_key ? reinterpret_cast<uintptr_t>(q_key->data) : 0ULL);
            hash_combine(h, l.attn_gate_w ? reinterpret_cast<uintptr_t>(l.attn_gate_w->data) : 0ULL);
            hash_combine(h, l.attn_gate_b ? reinterpret_cast<uintptr_t>(l.attn_gate_b->data) : 0ULL);
            hash_combine(h, l.attn_sinks ? 1ULL : 0ULL);
            hash_combine(h, l.attn_sinks ? reinterpret_cast<uintptr_t>(l.attn_sinks->data) : 0ULL);
            hash_combine(h, reinterpret_cast<uintptr_t>(l.k_cache->data));
            hash_combine(h, static_cast<uint64_t>(l.rope.mode));
            hash_combine(h, static_cast<uint64_t>(l.rope.n_dims));
            hash_combine(h, static_cast<uint64_t>(l.rope.n_ctx_orig));
            hash_combine(h, f32_hash_bits(l.rope.freq_base));
            hash_combine(h, f32_hash_bits(l.rope.freq_scale));
            hash_combine(h, f32_hash_bits(l.rope.ext_factor));
            hash_combine(h, f32_hash_bits(l.rope.attn_factor));
            hash_combine(h, f32_hash_bits(l.rope.beta_fast));
            hash_combine(h, f32_hash_bits(l.rope.beta_slow));
            hash_combine(h, l.rope.freq_factors ? reinterpret_cast<uintptr_t>(l.rope.freq_factors->data) : 0ULL);
            // Distinguish SWA vs Full mask domain without keying on transient buffer address
            hash_combine(h, (l.kq_mask && l.kq_mask != first_fa_mask) ? 0xA5A5ULL : 0x5A5AULL);
        }
    }
    out.structural_hash = h;
    return true;
}

} // namespace

bool match_vision_vit_graph(const ggml_cgraph* cgraph, MatchedVitGraph& out, int max_node_idx) {
    out = MatchedVitGraph{};
    const int n_nodes = cgraph ? ggml_graph_n_nodes(const_cast<ggml_cgraph*>(cgraph)) : 0;
    if (n_nodes < 16) return false;
    if (max_node_idx < 0 || max_node_idx >= n_nodes) max_node_idx = n_nodes - 1;
    if (max_node_idx < 8) return false;

    const ggml_tensor* cur = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), max_node_idx);
    if (!cur) return false;
    out.last_node_idx = max_node_idx;
    out.output_tensor = cur;
    // Allow trailing shape-only view/reshape wrapping the ViT output (e.g. build_vit's 3D reshape)
    cur = unwrap_single_view(cur);
    if (!cur || (cur->op != GGML_OP_ADD && cur->op != GGML_OP_MUL_MAT &&
                 cur->op != GGML_OP_MUL && cur->op != GGML_OP_CLAMP)) {
        return false;
    }

    // 1. Optional 2x2 Spatial Merger OR Spatial AvgPool2D + Affine + RMSNorm + Projection tail
    auto is_vit_w_type = [](ggml_type tp) -> bool {
        return tp != GGML_TYPE_F32 && is_supported_mm_weight_type(tp);
    };
    auto match_vit_linear = [&](const ggml_tensor* node,
                                const ggml_tensor*& out_w,
                                const ggml_tensor*& out_b,
                                const ggml_tensor*& out_x,
                                MatchedVitClamp& out_clamp) -> bool {
        out_clamp = MatchedVitClamp{};
        const ggml_tensor* cur_n = unwrap_single_view(node);
        if (cur_n && cur_n->op == GGML_OP_CLAMP && cur_n->src[0]) {
            out_clamp.has_out = true;
            out_clamp.out_min = op_param_f32(cur_n, 0);
            out_clamp.out_max = op_param_f32(cur_n, 1);
            cur_n = unwrap_single_view(cur_n->src[0]);
        }
        if (!match_linear(cur_n, out_w, out_b, out_x) || !is_vit_w_type(out_w->type)) {
            return false;
        }
        const ggml_tensor* x_u = unwrap_single_view(out_x);
        if (x_u && x_u->op == GGML_OP_CLAMP && x_u->src[0]) {
            out_clamp.has_in = true;
            out_clamp.in_min = op_param_f32(x_u, 0);
            out_clamp.in_max = op_param_f32(x_u, 1);
            out_x = x_u->src[0];
        }
        return true;
    };
    {
        // 1a. Try 2x2 Spatial Merger: mm1(GELU(mm0(reshape([optional 2x2 interleave](post_ln(last_layer))))))
        const ggml_tensor *w1 = nullptr, *b1 = nullptr, *x1 = nullptr;
        if (match_linear(cur, w1, b1, x1) && is_vit_w_type(w1->type)) {
            const ggml_tensor* act = unwrap_single_view(x1);
            bool is_gelu_tanh = (act && act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_GELU);
            bool is_gelu_erf = (act && act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_GELU_ERF);
            if (is_gelu_tanh || is_gelu_erf) {
                const ggml_tensor *w0 = nullptr, *b0 = nullptr, *x0 = nullptr;
                if (match_linear(unwrap_single_view(act->src[0]), w0, b0, x0) && is_vit_w_type(w0->type)) {
                    const ggml_tensor* pre_merge = unwrap_single_view(x0);
                    // Detect optional post-norm 2x2 spatial interleave right before mm_0:
                    //   Form A: cont_3d(H, S, 1) <- permute(0,2,1,3) <- reshape_4d(2*H, gw/2, 2, gh/2) <- cont_4d(2*H, gw/2, gh, 1)
                    //   Form B (pixel_unshuffle): cont_2d(4*H, S/4) <- permute(0,2,1,3)(4*H, gw/2, gh/2)
                    //                             <- cont_3d(4*H, gh/2, gw/2) <- permute(0,2,1,3)(2*H, gh, gw/2)
                    //                             <- reshape_3d(2*H, gw/2, gh) <- reshape_3d(H, gw, gh)
                    bool interleave_2x2 = false;
                    uint32_t il_gw = 0, il_gh = 0;
                    if (pre_merge && pre_merge->op == GGML_OP_CONT && pre_merge->src[0] &&
                        pre_merge->src[0]->op == GGML_OP_PERMUTE && pre_merge->src[0]->src[0]) {
                        const ggml_tensor* perm = pre_merge->src[0];
                        const ggml_tensor* r4 = perm->src[0];
                        if (op_param_i32(perm, 0) == 0 && op_param_i32(perm, 1) == 2 &&
                            op_param_i32(perm, 2) == 1 && op_param_i32(perm, 3) == 3 &&
                            r4->op == GGML_OP_RESHAPE && r4->src[0] &&
                            r4->ne[0] == pre_merge->ne[0] * 2 && r4->ne[2] == 2 &&
                            r4->ne[1] > 0 && r4->ne[3] > 0 &&
                            (r4->ne[1] * 2) * (r4->ne[3] * 2) == pre_merge->ne[1]) {
                            const ggml_tensor* c4 = r4->src[0];
                            if (c4->op == GGML_OP_CONT && c4->src[0] &&
                                c4->ne[0] == r4->ne[0] && c4->ne[1] == r4->ne[1] &&
                                c4->ne[2] == r4->ne[3] * 2 && c4->ne[3] == 1) {
                                const ggml_tensor* pre_il = unwrap_single_view(c4->src[0]);
                                if (pre_il && pre_il->ne[0] == pre_merge->ne[0] &&
                                    pre_il->ne[1] == pre_merge->ne[1]) {
                                    interleave_2x2 = true;
                                    il_gw = static_cast<uint32_t>(r4->ne[1] * 2);
                                    il_gh = static_cast<uint32_t>(r4->ne[3] * 2);
                                    pre_merge = pre_il;
                                }
                            }
                        } else if (op_param_i32(perm, 0) == 0 && op_param_i32(perm, 1) == 2 &&
                                   op_param_i32(perm, 2) == 1 && op_param_i32(perm, 3) == 3 &&
                                   r4->op == GGML_OP_CONT && r4->src[0] &&
                                   perm->ne[0] == pre_merge->ne[0] && perm->ne[1] > 0 && perm->ne[2] > 0 &&
                                   perm->ne[3] == 1 && perm->ne[1] * perm->ne[2] == pre_merge->ne[1] &&
                                   r4->ne[0] == perm->ne[0] && r4->ne[1] == perm->ne[2] &&
                                   r4->ne[2] == perm->ne[1] && r4->ne[3] == 1) {
                            const ggml_tensor* p1 = r4->src[0];
                            if (p1->op == GGML_OP_PERMUTE && p1->src[0] &&
                                op_param_i32(p1, 0) == 0 && op_param_i32(p1, 1) == 2 &&
                                op_param_i32(p1, 2) == 1 && op_param_i32(p1, 3) == 3 &&
                                p1->ne[0] * 2 == r4->ne[0] && p1->ne[1] == r4->ne[1] * 2 &&
                                p1->ne[2] == r4->ne[2] && p1->ne[3] == 1) {
                                const ggml_tensor* r1 = p1->src[0];
                                if (r1->op == GGML_OP_RESHAPE && r1->src[0] &&
                                    r1->ne[0] == p1->ne[0] && r1->ne[1] == p1->ne[2] &&
                                    r1->ne[2] == p1->ne[1] && r1->ne[3] == 1) {
                                    const ggml_tensor* pre_il = unwrap_single_view(r1->src[0]);
                                    if (pre_il && pre_il->ne[0] * 4 == pre_merge->ne[0] &&
                                        pre_il->ne[1] == (perm->ne[1] * 2) * (perm->ne[2] * 2) &&
                                        pre_il->ne[2] == 1 && pre_il->ne[3] == 1) {
                                        interleave_2x2 = true;
                                        il_gw = static_cast<uint32_t>(perm->ne[1] * 2);
                                        il_gh = static_cast<uint32_t>(perm->ne[2] * 2);
                                        pre_merge = pre_il;
                                    }
                                }
                            }
                        }
                    }
                    // Check 2x2 spatial merge: pre_merge has ne[0] * 4 == x0->ne[0]
                    if (pre_merge && x0->ne[0] == pre_merge->ne[0] * 4) {
                        out.has_merger = true;
                        out.merger_interleave_2x2 = interleave_2x2;
                        out.merger_grid_w = il_gw;
                        out.merger_grid_h = il_gh;
                        out.merge_factor = 4;
                        out.mm0_w = w0;
                        out.mm0_b = b0;
                        out.mm0_gelu_erf = is_gelu_erf;
                        out.mm1_w = w1;
                        out.mm1_b = b1;
                        out.projection_dim = static_cast<uint32_t>(w1->ne[1]);
                        cur = pre_merge;
                    }
                }
            }
        }

        // 1b. Try Spatial AvgPool2D + Scale + Optional (x - std_bias) * std_scale + Unweighted RMSNorm + Linear Proj
        if (!out.has_merger) {
            const ggml_tensor *pw = nullptr, *pb = nullptr, *px = nullptr;
            MatchedVitClamp pc;
            if (match_vit_linear(cur, pw, pb, px, pc)) {
                const ggml_tensor* t = unwrap_single_view(px);
                bool has_rn = false;
                float rn_eps = 1e-6f;
                if (t && t->op == GGML_OP_RMS_NORM && t->src[0]) {
                    has_rn = true;
                    rn_eps = op_param_f32(t, 0);
                    t = unwrap_single_view(t->src[0]);
                }
                const ggml_tensor* sb = nullptr;
                const ggml_tensor* ss = nullptr;
                if (t && t->op == GGML_OP_MUL && t->src[0] && t->src[1]) {
                    const ggml_tensor* mul_x = nullptr;
                    if (is_leaf_weight(t->src[1]) && t->src[1]->type == GGML_TYPE_F32 &&
                        t->src[1]->ne[0] == pw->ne[0] && t->src[1]->ne[1] == 1) {
                        ss = t->src[1];
                        mul_x = unwrap_single_view(t->src[0]);
                    } else if (is_leaf_weight(t->src[0]) && t->src[0]->type == GGML_TYPE_F32 &&
                               t->src[0]->ne[0] == pw->ne[0] && t->src[0]->ne[1] == 1) {
                        ss = t->src[0];
                        mul_x = unwrap_single_view(t->src[1]);
                    }
                    if (ss && mul_x && mul_x->op == GGML_OP_SUB && mul_x->src[0] && mul_x->src[1] &&
                        is_leaf_weight(mul_x->src[1]) && mul_x->src[1]->type == GGML_TYPE_F32 &&
                        mul_x->src[1]->ne[0] == pw->ne[0] && mul_x->src[1]->ne[1] == 1) {
                        sb = mul_x->src[1];
                        t = unwrap_single_view(mul_x->src[0]);
                    } else {
                        ss = nullptr;
                    }
                }
                float pscale = 1.0f;
                if (t && t->op == GGML_OP_SCALE && t->src[0] && op_param_f32(t, 1) == 0.0f) {
                    pscale = op_param_f32(t, 0);
                    t = unwrap_single_view(t->src[0]);
                }
                const ggml_tensor* pool = strip_views(t, /*strip_cont=*/true);
                if (pool && pool->op == GGML_OP_POOL_2D && pool->src[0]) {
                    const int32_t pop = op_param_i32(pool, 0);
                    const int32_t k0 = op_param_i32(pool, 1);
                    const int32_t k1 = op_param_i32(pool, 2);
                    const int32_t s0 = op_param_i32(pool, 3);
                    const int32_t s1 = op_param_i32(pool, 4);
                    const int32_t p0 = op_param_i32(pool, 5);
                    const int32_t p1 = op_param_i32(pool, 6);
                    const ggml_tensor* pin = pool->src[0];
                    if (pop == static_cast<int32_t>(GGML_OP_POOL_AVG) &&
                        k0 > 1 && k0 == k1 && s0 == k0 && s1 == k0 && p0 == 0 && p1 == 0 &&
                        pin->ne[0] > 0 && pin->ne[1] > 0 && pin->ne[2] == pw->ne[0] && pin->ne[3] == 1 &&
                        (pin->ne[0] % k0) == 0 && (pin->ne[1] % k0) == 0 &&
                        (pw->ne[1] % 16) == 0) {
                        const ggml_tensor* pre_pool = strip_views(pin, /*strip_cont=*/true);
                        if (pre_pool) {
                            out.has_pool_proj = true;
                            out.pool_grid_w = static_cast<uint32_t>(pin->ne[0]);
                            out.pool_grid_h = static_cast<uint32_t>(pin->ne[1]);
                            out.pool_kernel = static_cast<uint32_t>(k0);
                            out.pool_scale = pscale;
                            out.std_bias = sb;
                            out.std_scale = ss;
                            out.pool_rms_norm = has_rn;
                            out.pool_rms_eps = rn_eps;
                            out.mm_proj_w = pw;
                            out.mm_proj_b = pb;
                            out.mm_proj_clamp = pc;
                            out.projection_dim = static_cast<uint32_t>(pw->ne[1]);
                            cur = pre_pool;
                        }
                    }
                }
            }
        }
    }

    // 2. Optional Post-LayerNorm (supports 1 or 2 consecutive LayerNorms, e.g. vit post_ln + projector input_norm)
    {
        const ggml_tensor *x = nullptr, *w = nullptr, *b = nullptr;
        float eps = 1e-6f;
        if (match_layernorm_affine(cur, x, w, b, eps)) {
            const ggml_tensor* inner_cur = unwrap_single_view(x);
            const ggml_tensor *x2 = nullptr, *w2 = nullptr, *b2 = nullptr;
            float eps2 = 1e-6f;
            if (match_layernorm_affine(inner_cur, x2, w2, b2, eps2)) {
                out.has_post_ln = true;
                out.post_ln_w = w2;
                out.post_ln_b = b2;
                out.post_ln_eps = eps2;
                out.has_post_ln2 = true;
                out.post_ln2_w = w;
                out.post_ln2_b = b;
                out.post_ln2_eps = eps;
                cur = unwrap_single_view(x2);
            } else {
                out.has_post_ln = true;
                out.post_ln_w = w;
                out.post_ln_b = b;
                out.post_ln_eps = eps;
                cur = inner_cur;
            }
        }
    }

    // 3. Walk backwards through ViT blocks!
    auto match_vit_norm = [&](const ggml_tensor* node,
                              const ggml_tensor*& out_x,
                              const ggml_tensor*& out_w,
                              const ggml_tensor*& out_b,
                              float& out_eps,
                              bool& out_is_rms) -> bool {
        out_b = nullptr;
        if (match_layernorm_affine(node, out_x, out_w, out_b, out_eps)) {
            out_is_rms = false;
            return true;
        }
        if (match_rmsnorm_mul(node, out_x, out_w, out_eps)) {
            out_is_rms = true;
            return true;
        }
        return false;
    };

    std::vector<MatchedVitLayer> rev_layers;
    while (cur != nullptr && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        MatchedVitLayer blk;
        blk.layer_out = cur;

        // Residual 2: cur = [ffn_post_norm?](FFN(ln2(ffn_inp))) + ffn_inp
        //   Supports both 2-layer MLP (fc2(GELU(fc1))) and gated GLU (down(GLU(gate, up))).
        const ggml_tensor* ffn_inp = nullptr;
        auto try_vit_ffn = [&](const ggml_tensor* cand_ffn, const ggml_tensor* cand_res) -> bool {
            const ggml_tensor* ffn_core = unwrap_single_view(cand_ffn);
            const ggml_tensor* ffn_pn_w = nullptr;
            float ffn_pn_eps = 1e-6f;
            {
                const ggml_tensor *pnx = nullptr, *pnw = nullptr;
                float pneps = 1e-6f;
                if (match_rmsnorm_mul(ffn_core, pnx, pnw, pneps)) {
                    ffn_core = unwrap_single_view(pnx);
                    ffn_pn_w = pnw;
                    ffn_pn_eps = pneps;
                }
            }
            const ggml_tensor *w2 = nullptr, *b2 = nullptr, *x2 = nullptr;
            MatchedVitClamp down_c;
            if (!match_vit_linear(ffn_core, w2, b2, x2, down_c)) return false;

            const ggml_tensor* act = unwrap_single_view(x2);
            if (!act) return false;

            // Try gated GLU FFN (GGML_OP_GLU or MUL(act(gate), up))
            bool matched_glu = false;
            const ggml_tensor *wg = nullptr, *bg = nullptr, *xg = nullptr;
            const ggml_tensor *wu = nullptr, *bu = nullptr, *xu = nullptr;
            MatchedVitClamp gate_c, up_c;
            GluAct glu_act = GluAct::GeluTanh;
            if (act->op == GGML_OP_GLU && act->src[0] && act->src[1]) {
                const auto gop = ggml_get_glu_op(act);
                if (gop == GGML_GLU_OP_SWIGLU) glu_act = GluAct::Silu;
                else if (gop == GGML_GLU_OP_GEGLU) glu_act = GluAct::GeluTanh;
                else if (gop == GGML_GLU_OP_GEGLU_ERF) glu_act = GluAct::GeluErf;
                else return false;
                if (match_vit_linear(act->src[0], wg, bg, xg, gate_c) &&
                    match_vit_linear(act->src[1], wu, bu, xu, up_c) &&
                    unwrap_single_view(xg) == unwrap_single_view(xu)) {
                    matched_glu = true;
                }
            } else if (act->op == GGML_OP_MUL && act->src[0] && act->src[1]) {
                auto try_mul_glu = [&](const ggml_tensor* a, const ggml_tensor* b) -> bool {
                    const ggml_tensor* au = unwrap_single_view(a);
                    if (!au || au->op != GGML_OP_UNARY || !au->src[0]) return false;
                    const auto uop = ggml_get_unary_op(au);
                    if (uop == GGML_UNARY_OP_SILU) glu_act = GluAct::Silu;
                    else if (uop == GGML_UNARY_OP_GELU) glu_act = GluAct::GeluTanh;
                    else if (uop == GGML_UNARY_OP_GELU_ERF) glu_act = GluAct::GeluErf;
                    else return false;
                    return match_vit_linear(au->src[0], wg, bg, xg, gate_c) &&
                           match_vit_linear(b, wu, bu, xu, up_c) &&
                           unwrap_single_view(xg) == unwrap_single_view(xu);
                };
                matched_glu = try_mul_glu(act->src[0], act->src[1]) || try_mul_glu(act->src[1], act->src[0]);
            }

            if (matched_glu) {
                const ggml_tensor *lx = nullptr, *lw = nullptr, *lb = nullptr;
                float leps = 1e-6f;
                bool l_rms = false;
                if (!match_vit_norm(unwrap_single_view(xg), lx, lw, lb, leps, l_rms)) return false;
                if (unwrap_single_view(lx) != unwrap_single_view(cand_res)) return false;
                blk.is_rmsnorm = l_rms;
                blk.is_glu_ffn = true;
                blk.ffn_glu_act = glu_act;
                blk.ln2_w = lw;
                blk.ln2_b = lb;
                blk.ln2_eps = leps;
                blk.ffn_gate_w = wg;
                blk.ffn_gate_b = bg;
                blk.fc1_w = wu;
                blk.fc1_b = bu;
                blk.ffn_size = static_cast<uint32_t>(wu->ne[1]);
                blk.fc2_w = w2;
                blk.fc2_b = b2;
                blk.ffn_post_norm_w = ffn_pn_w;
                blk.ffn_post_norm_eps = ffn_pn_eps;
                blk.gate_clamp = gate_c;
                blk.up_clamp = up_c;
                blk.down_clamp = down_c;
                ffn_inp = cand_res;
                return true;
            }

            // Standard 2-layer MLP: fc2(GELU(fc1(ln2)))
            bool g_tanh = (act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_GELU);
            bool g_erf = (act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_GELU_ERF);
            if (!g_tanh && !g_erf) return false;
            const ggml_tensor *w1 = nullptr, *b1 = nullptr, *x1 = nullptr;
            MatchedVitClamp up_c2;
            if (!match_vit_linear(unwrap_single_view(act->src[0]), w1, b1, x1, up_c2)) {
                return false;
            }
            const ggml_tensor *lx = nullptr, *lw = nullptr, *lb = nullptr;
            float leps = 1e-6f;
            bool l_rms = false;
            if (!match_vit_norm(unwrap_single_view(x1), lx, lw, lb, leps, l_rms)) return false;
            if (unwrap_single_view(lx) != unwrap_single_view(cand_res)) return false;

            blk.is_rmsnorm = l_rms;
            blk.is_glu_ffn = false;
            blk.ln2_w = lw;
            blk.ln2_b = lb;
            blk.ln2_eps = leps;
            blk.fc1_w = w1;
            blk.fc1_b = b1;
            blk.fc1_gelu_erf = g_erf;
            blk.ffn_size = static_cast<uint32_t>(w1->ne[1]);
            blk.fc2_w = w2;
            blk.fc2_b = b2;
            blk.ffn_post_norm_w = ffn_pn_w;
            blk.ffn_post_norm_eps = ffn_pn_eps;
            blk.up_clamp = up_c2;
            blk.down_clamp = down_c;
            ffn_inp = cand_res;
            return true;
        };
        if (!try_vit_ffn(cur->src[0], cur->src[1]) && !try_vit_ffn(cur->src[1], cur->src[0])) {
            break;
        }

        // Residual 1: ffn_inp = [attn_post_norm?](attn_out) + inpL
        const ggml_tensor* res1 = unwrap_single_view(ffn_inp);
        if (!res1 || res1->op != GGML_OP_ADD || !res1->src[0] || !res1->src[1]) break;

        const ggml_tensor* prev_inpL = nullptr;
        auto try_vit_attn = [&](const ggml_tensor* cand_attn, const ggml_tensor* cand_inpL) -> bool {
            const ggml_tensor* attn_core = unwrap_single_view(cand_attn);
            const ggml_tensor* attn_pn_w = nullptr;
            float attn_pn_eps = 1e-6f;
            {
                const ggml_tensor *pnx = nullptr, *pnw = nullptr;
                float pneps = 1e-6f;
                if (match_rmsnorm_mul(attn_core, pnx, pnw, pneps)) {
                    attn_core = unwrap_single_view(pnx);
                    attn_pn_w = pnw;
                    attn_pn_eps = pneps;
                }
            }
            const ggml_tensor *wo = nullptr, *bo = nullptr, *xo = nullptr;
            MatchedVitClamp o_c;
            if (!match_vit_linear(attn_core, wo, bo, xo, o_c)) return false;

            // Trace attention: single or dim-1 concatenated grouped FLASH_ATTN_EXT / MUL_MAT+SOFT_MAX
            // Supports:
            //   1) Single unmasked global self-attention (batch=1)
            //   2) Single masked 2D [S, S] F16/F32 self-attention (explicit kq_mask)
            //   3) Structural batched/grouped block-diagonal self-attention (batch>1 or CONCAT(dim=1) of slices)
            auto flatten_attn_concat = [](const ggml_tensor* root,
                                          std::vector<const ggml_tensor*>& out_branches) -> bool {
                out_branches.clear();
                std::vector<const ggml_tensor*> stack;
                stack.push_back(root);
                while (!stack.empty()) {
                    const ggml_tensor* t = strip_views(stack.back(), /*strip_cont=*/true);
                    stack.pop_back();
                    if (!t) return false;
                    if (t->op == GGML_OP_CONCAT && t->src[0] && t->src[1]) {
                        if (op_param_i32(t, 0) != 1 || t->ne[2] != 1 || t->ne[3] != 1) return false;
                        if (out_branches.size() + stack.size() > 256u) return false;
                        stack.push_back(t->src[1]);
                        stack.push_back(t->src[0]);
                    } else {
                        out_branches.push_back(t);
                    }
                }
                return !out_branches.empty();
            };
            auto trace_attn_input_offset = [](const ggml_tensor* t,
                                              const ggml_tensor*& out_base,
                                              size_t& out_byte_off) {
                out_byte_off = 0;
                while (t != nullptr) {
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                        t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
                        out_byte_off += t->view_offs;
                        t = t->view_src ? t->view_src : t->src[0];
                        continue;
                    }
                    if (t->op == GGML_OP_CONT || t->op == GGML_OP_DUP || t->op == GGML_OP_CPY) {
                        t = t->src[0];
                        continue;
                    }
                    break;
                }
                out_base = t;
            };
            auto unwrap_mask_tensor = [](const ggml_tensor* m) -> const ggml_tensor* {
                if (!m) return nullptr;
                const ggml_tensor* u = m;
                if (u->op == GGML_OP_CPY && u->src[0] &&
                    (u->src[0]->type == GGML_TYPE_F16 || u->src[0]->type == GGML_TYPE_F32)) {
                    u = u->src[0];
                }
                return unwrap_single_view(u);
            };

            std::vector<const ggml_tensor*> attn_branches;
            if (!flatten_attn_concat(xo, attn_branches)) return false;

            const ggml_tensor* q_raw = nullptr;
            const ggml_tensor* k_raw = nullptr;
            const ggml_tensor* v_src = nullptr;
            const ggml_tensor* q_attn_in = nullptr;
            const ggml_tensor* explicit_mask = nullptr;
            std::vector<uint32_t> chunk_lens;
            size_t q_off0 = 0, k_off0 = 0, v_off0 = 0;
            size_t q_tok_stride = 0, k_tok_stride = 0, v_tok_stride = 0;
            uint32_t tok_cursor = 0;
            int64_t ref_d_head = 0, ref_n_heads = 0, ref_n_kv_heads = 0;
            const bool is_multi_branch = (attn_branches.size() > 1u);

            for (size_t bi = 0; bi < attn_branches.size(); ++bi) {
                const ggml_tensor* attn_node = attn_branches[bi];
                const ggml_tensor* q_in_b = nullptr;
                const ggml_tensor* k_in_b = nullptr;
                const ggml_tensor* v_in_b = nullptr;
                const ggml_tensor* mask_b = nullptr;
                float scale_b = 0.0f;
                bool is_fa = false;

                if (attn_node && attn_node->op == GGML_OP_FLASH_ATTN_EXT) {
                    if (attn_node->src[4] != nullptr || attn_node->src[5] != nullptr) return false;
                    is_fa = true;
                    scale_b = op_param_f32(attn_node, 0);
                    mask_b = attn_node->src[3];
                    q_in_b = attn_node->src[0];
                    k_in_b = attn_node->src[1];
                    v_in_b = attn_node->src[2];
                } else if (attn_node && attn_node->op == GGML_OP_MUL_MAT &&
                           attn_node->src[0] && attn_node->src[1]) {
                    const ggml_tensor* sm = strip_views(attn_node->src[1], /*strip_cont=*/true);
                    if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0]) return false;
                    scale_b = op_param_f32(sm, 0);
                    mask_b = sm->src[1];
                    const ggml_tensor* kq = strip_views(sm->src[0], /*strip_cont=*/true);
                    if (!kq || kq->op != GGML_OP_MUL_MAT || !kq->src[0] || !kq->src[1]) return false;
                    k_in_b = kq->src[0];
                    q_in_b = kq->src[1];
                    v_in_b = attn_node->src[0];
                } else {
                    return false;
                }
                if (!q_in_b || !k_in_b || !v_in_b) return false;

                const int64_t d_h = q_in_b->ne[0];
                const int64_t l_q = q_in_b->ne[1];
                const int64_t n_h = q_in_b->ne[2];
                const int64_t bg = q_in_b->ne[3];
                const int64_t n_kv = k_in_b->ne[2];
                if (d_h <= 0 || l_q <= 0 || n_h <= 0 || bg <= 0 || n_kv <= 0) return false;
                if (k_in_b->ne[0] != d_h || k_in_b->ne[1] != l_q || k_in_b->ne[3] != bg) return false;
                if (v_in_b->ne[3] != bg) return false;
                if (is_fa) {
                    if (v_in_b->ne[0] != d_h || v_in_b->ne[1] != l_q || v_in_b->ne[2] != n_kv) return false;
                } else {
                    if (v_in_b->ne[0] != l_q || v_in_b->ne[1] != d_h || v_in_b->ne[2] != n_kv) return false;
                }

                if (is_multi_branch || bg > 1) {
                    if (mask_b != nullptr) return false;
                } else if (mask_b != nullptr) {
                    const ggml_tensor* um = unwrap_mask_tensor(mask_b);
                    if (!um || (um->type != GGML_TYPE_F16 && um->type != GGML_TYPE_F32) ||
                        !ggml_is_contiguous(um) ||
                        um->ne[0] != l_q || um->ne[1] != l_q || um->ne[2] != 1 || um->ne[3] != 1) {
                        return false;
                    }
                    explicit_mask = um;
                }

                const ggml_tensor *qb = nullptr, *kb = nullptr, *vb = nullptr;
                size_t qo = 0, ko = 0, vo = 0;
                trace_attn_input_offset(q_in_b, qb, qo);
                trace_attn_input_offset(k_in_b, kb, ko);
                trace_attn_input_offset(v_in_b, vb, vo);
                if (!qb || !kb || !vb) return false;

                auto tok_stride_of = [&](const ggml_tensor* base) -> size_t {
                    return (base->ne[0] == d_h && base->ne[2] > 0) ? base->nb[2] : base->nb[1];
                };

                if (bi == 0) {
                    blk.attn_scale = scale_b;
                    q_attn_in = q_in_b;
                    q_raw = qb;
                    k_raw = kb;
                    v_src = vb;
                    q_off0 = qo;
                    k_off0 = ko;
                    v_off0 = vo;
                    q_tok_stride = tok_stride_of(qb);
                    k_tok_stride = tok_stride_of(kb);
                    v_tok_stride = tok_stride_of(vb);
                    ref_d_head = d_h;
                    ref_n_heads = n_h;
                    ref_n_kv_heads = n_kv;
                } else {
                    if (scale_b != blk.attn_scale || d_h != ref_d_head ||
                        n_h != ref_n_heads || n_kv != ref_n_kv_heads) {
                        return false;
                    }
                    if (qb != q_raw || kb != k_raw || vb != v_src) return false;
                    if (qo < q_off0 || ko < k_off0 || vo < v_off0) return false;
                    if (qo - q_off0 != static_cast<size_t>(tok_cursor) * q_tok_stride ||
                        ko - k_off0 != static_cast<size_t>(tok_cursor) * k_tok_stride ||
                        vo - v_off0 != static_cast<size_t>(tok_cursor) * v_tok_stride) {
                        return false;
                    }
                }

                if (is_multi_branch || bg > 1) {
                    for (int64_t g = 0; g < bg; ++g) {
                        chunk_lens.push_back(static_cast<uint32_t>(l_q));
                    }
                }
                tok_cursor += static_cast<uint32_t>(l_q * bg);
            }

            if (is_multi_branch || !chunk_lens.empty()) {
                auto base_tokens = [&](const ggml_tensor* base) -> int64_t {
                    return (base->ne[0] == ref_d_head && base->ne[2] > 0) ? base->ne[2] : base->ne[1];
                };
                if (base_tokens(q_raw) != static_cast<int64_t>(tok_cursor) ||
                    base_tokens(k_raw) != static_cast<int64_t>(tok_cursor) ||
                    base_tokens(v_src) != static_cast<int64_t>(tok_cursor)) {
                    return false;
                }
                if (q_off0 != 0) return false;
            }
            blk.kq_mask = explicit_mask;
            blk.attn_chunk_lens = std::move(chunk_lens);

            // Optional unweighted V-RMSNorm
            if (v_src && v_src->op == GGML_OP_RMS_NORM && v_src->src[0]) {
                blk.has_v_norm = true;
                blk.v_norm_eps = op_param_f32(v_src, 0);
                v_src = strip_views(v_src->src[0], /*strip_cont=*/true);
            }

            const ggml_tensor* q_proj_node = nullptr;
            const ggml_tensor* k_proj_node = nullptr;
            if (q_raw && q_raw->op == GGML_OP_ROPE && k_raw && k_raw->op == GGML_OP_ROPE) {
                blk.has_rope = true;
                const int32_t q_offs = op_param_i32(q_raw, 15);
                const int32_t q_mode = op_param_i32(q_raw, 2);
                const int32_t q_ndims = op_param_i32(q_raw, 1);
                if (q_offs > 0 && q_mode == GGML_ROPE_TYPE_NEOX &&
                    q_raw->src[0] && q_raw->src[0]->op == GGML_OP_ROPE &&
                    k_raw->src[0] && k_raw->src[0]->op == GGML_OP_ROPE &&
                    op_param_i32(q_raw->src[0], 15) == 0 &&
                    op_param_i32(q_raw->src[0], 2) == GGML_ROPE_TYPE_NEOX &&
                    op_param_i32(q_raw->src[0], 1) == q_ndims &&
                    q_offs == q_ndims) {
                    // Split-half 2D NeoX RoPE: pos_x on [0..D/2), pos_y on [D/2..D)
                    const ggml_tensor* q_rx = q_raw->src[0];
                    const ggml_tensor* k_rx = k_raw->src[0];
                    blk.rope_split_2d = true;
                    blk.rope_pos_y = q_raw->src[1];
                    parse_rope_params(q_rx, blk.rope);
                    blk.head_dim = static_cast<uint32_t>(q_rx->src[0]->ne[0]);
                    blk.n_heads = static_cast<uint32_t>(q_rx->src[0]->ne[1]);
                    if (blk.head_dim != static_cast<uint32_t>(q_ndims) * 2u || (blk.head_dim % 8u) != 0) {
                        return false;
                    }
                    q_proj_node = strip_views(q_rx->src[0], /*strip_cont=*/true);
                    k_proj_node = strip_views(k_rx->src[0], /*strip_cont=*/true);
                } else {
                    parse_rope_params(q_raw, blk.rope);
                    if (blk.rope.mode != GGML_ROPE_TYPE_VISION) return false;
                    blk.head_dim = static_cast<uint32_t>(q_raw->src[0]->ne[0]);
                    blk.n_heads = static_cast<uint32_t>(q_raw->src[0]->ne[1]);
                    q_proj_node = strip_views(q_raw->src[0], /*strip_cont=*/true);
                    k_proj_node = strip_views(k_raw->src[0], /*strip_cont=*/true);
                }
            } else if (q_raw && k_raw && q_raw->op != GGML_OP_ROPE && k_raw->op != GGML_OP_ROPE &&
                       q_attn_in != nullptr) {
                // Generic non-RoPE ViT attention (e.g. discrete learned pos embd)
                blk.has_rope = false;
                blk.head_dim = static_cast<uint32_t>(q_attn_in->ne[0]);
                blk.n_heads = static_cast<uint32_t>(q_attn_in->ne[2]);
                q_proj_node = q_raw;
                k_proj_node = k_raw;
            } else {
                return false;
            }

            // Optional per-head Q/K RMSNorm before RoPE
            {
                const ggml_tensor *qnx = nullptr, *qnw = nullptr, *knx = nullptr, *knw = nullptr;
                float qneps = 1e-6f, kneps = 1e-6f;
                if (match_rmsnorm_mul(q_proj_node, qnx, qnw, qneps) &&
                    match_rmsnorm_mul(k_proj_node, knx, knw, kneps) &&
                    static_cast<uint32_t>(qnw->ne[0]) == blk.head_dim &&
                    static_cast<uint32_t>(knw->ne[0]) == blk.head_dim) {
                    blk.q_norm_w = qnw;
                    blk.q_norm_eps = qneps;
                    blk.k_norm_w = knw;
                    blk.k_norm_eps = kneps;
                    q_proj_node = strip_views(qnx, /*strip_cont=*/true);
                    k_proj_node = strip_views(knx, /*strip_cont=*/true);
                }
            }

            const ggml_tensor* ln1_out = nullptr;
            if (q_proj_node == k_proj_node && k_proj_node == v_src) {
                // Fused QKV projection
                const ggml_tensor *wqkv = nullptr, *bqkv = nullptr, *xqkv = nullptr;
                MatchedVitClamp qkv_c;
                if (!match_vit_linear(q_proj_node, wqkv, bqkv, xqkv, qkv_c)) return false;
                blk.separate_qkv = false;
                blk.qkv_w = wqkv;
                blk.qkv_b = bqkv;
                blk.q_clamp = qkv_c;
                blk.n_kv_heads = blk.n_heads;
                ln1_out = unwrap_single_view(xqkv);
            } else {
                // Separate Q, K, V projections sharing the same LN1 output (MHA or GQA)
                const ggml_tensor *wq = nullptr, *bq = nullptr, *xq = nullptr;
                const ggml_tensor *wk = nullptr, *bk = nullptr, *xk = nullptr;
                const ggml_tensor *wv = nullptr, *bv = nullptr, *xv = nullptr;
                MatchedVitClamp qc, kc, vc;
                if (!match_vit_linear(q_proj_node, wq, bq, xq, qc)) return false;
                if (!match_vit_linear(k_proj_node, wk, bk, xk, kc)) return false;
                if (!match_vit_linear(v_src, wv, bv, xv, vc)) return false;
                if (unwrap_single_view(xq) != unwrap_single_view(xk) ||
                    unwrap_single_view(xq) != unwrap_single_view(xv)) {
                    return false;
                }
                const uint32_t expect_q = blk.n_heads * blk.head_dim;
                const uint32_t k_dim = static_cast<uint32_t>(wk->ne[1]);
                const uint32_t v_dim = static_cast<uint32_t>(wv->ne[1]);
                if (static_cast<uint32_t>(wq->ne[1]) != expect_q ||
                    k_dim != v_dim || k_dim == 0 || (k_dim % blk.head_dim) != 0) {
                    return false;
                }
                const uint32_t n_kv = k_dim / blk.head_dim;
                if (n_kv == 0 || (blk.n_heads % n_kv) != 0) return false;
                blk.n_kv_heads = n_kv;
                blk.separate_qkv = true;
                blk.q_w = wq; blk.q_b = bq; blk.q_clamp = qc;
                blk.k_w = wk; blk.k_b = bk; blk.k_clamp = kc;
                blk.v_w = wv; blk.v_b = bv; blk.v_clamp = vc;
                ln1_out = unwrap_single_view(xq);
            }

            const ggml_tensor *l1x = nullptr, *l1w = nullptr, *l1b = nullptr;
            float l1eps = 1e-6f;
            bool l1_rms = false;
            if (!match_vit_norm(ln1_out, l1x, l1w, l1b, l1eps, l1_rms)) return false;
            if (l1_rms != blk.is_rmsnorm) return false;
            if (unwrap_single_view(l1x) != unwrap_single_view(cand_inpL)) return false;

            blk.ln1_w = l1w;
            blk.ln1_b = l1b;
            blk.ln1_eps = l1eps;
            blk.o_w = wo;
            blk.o_b = bo;
            blk.o_clamp = o_c;
            blk.attn_post_norm_w = attn_pn_w;
            blk.attn_post_norm_eps = attn_pn_eps;
            prev_inpL = cand_inpL;
            return true;
        };

        auto try_vit_conv2d = [&](const ggml_tensor* cand_op, const ggml_tensor* cand_inpL) -> bool {
            const ggml_tensor *wout = nullptr, *bout = nullptr, *xout = nullptr;
            MatchedVitClamp oc;
            if (!match_vit_linear(cand_op, wout, bout, xout, oc)) return false;
            if (bout != nullptr || oc.any() || wout->ne[0] != wout->ne[1]) return false;
            const uint32_t hidden = static_cast<uint32_t>(wout->ne[0]);
            if (hidden == 0 || (hidden % 64u) != 0) return false;

            const ggml_tensor* y_mul = unwrap_single_view(xout);
            if (!y_mul || y_mul->op != GGML_OP_MUL || !y_mul->src[0] || !y_mul->src[1]) return false;

            auto try_order = [&](const ggml_tensor* cand_mid, const ggml_tensor* cand_conv) -> bool {
                const ggml_tensor* gated_mul = nullptr;
                const ggml_tensor* spatial_w = nullptr;
                uint32_t gw = 0, gh = 0, kw = 0, kh = 0;

                const ggml_tensor* conv_core = strip_views(cand_conv, /*strip_cont=*/true);
                if (conv_core && conv_core->op == GGML_OP_CONV_2D_DW &&
                    conv_core->src[0] && conv_core->src[1]) {
                    const ggml_tensor* sw = conv_core->src[0];
                    const ggml_tensor* dw_in = conv_core->src[1];
                    if (!is_leaf_weight(sw) ||
                        (sw->type != GGML_TYPE_F32 && sw->type != GGML_TYPE_F16 && sw->type != GGML_TYPE_BF16)) {
                        return false;
                    }
                    const int32_t s0 = op_param_i32(conv_core, 0);
                    const int32_t s1 = op_param_i32(conv_core, 1);
                    const int32_t p0 = op_param_i32(conv_core, 2);
                    const int32_t p1 = op_param_i32(conv_core, 3);
                    const int32_t d0 = op_param_i32(conv_core, 4);
                    const int32_t d1 = op_param_i32(conv_core, 5);
                    if (s0 != 1 || s1 != 1 || d0 != 1 || d1 != 1) return false;
                    if (sw->ne[0] <= 0 || sw->ne[1] <= 0 || (sw->ne[0] & 1) == 0 || (sw->ne[1] & 1) == 0 ||
                        sw->ne[0] > 5 || sw->ne[1] > 5 || sw->ne[2] != 1 ||
                        static_cast<uint32_t>(sw->ne[3]) != hidden) {
                        return false;
                    }
                    if (p0 != sw->ne[0] / 2 || p1 != sw->ne[1] / 2) return false;
                    if (dw_in->ne[0] <= 0 || dw_in->ne[1] <= 0 ||
                        static_cast<uint32_t>(dw_in->ne[2]) != hidden || dw_in->ne[3] != 1) {
                        return false;
                    }
                    // Verify output permute(1,2,0,3) and input permute(2,0,1,3)
                    bool out_perm_ok = false;
                    for (const ggml_tensor* w = cand_conv; w && w != conv_core; w = w->src[0]) {
                        if (w->op == GGML_OP_PERMUTE &&
                            op_param_i32(w, 0) == 1 && op_param_i32(w, 1) == 2 &&
                            op_param_i32(w, 2) == 0 && op_param_i32(w, 3) == 3) {
                            out_perm_ok = true;
                        }
                    }
                    bool in_perm_ok = false;
                    const ggml_tensor* g_walk = dw_in;
                    while (g_walk && (g_walk->op == GGML_OP_CONT || g_walk->op == GGML_OP_PERMUTE ||
                                      g_walk->op == GGML_OP_RESHAPE || g_walk->op == GGML_OP_VIEW)) {
                        if (g_walk->op == GGML_OP_PERMUTE &&
                            op_param_i32(g_walk, 0) == 2 && op_param_i32(g_walk, 1) == 0 &&
                            op_param_i32(g_walk, 2) == 1 && op_param_i32(g_walk, 3) == 3) {
                            in_perm_ok = true;
                        }
                        g_walk = g_walk->src[0];
                    }
                    if (!out_perm_ok || !in_perm_ok) return false;
                    spatial_w = sw;
                    gw = static_cast<uint32_t>(dw_in->ne[0]);
                    gh = static_cast<uint32_t>(dw_in->ne[1]);
                    kw = static_cast<uint32_t>(sw->ne[0]);
                    kh = static_cast<uint32_t>(sw->ne[1]);
                    gated_mul = g_walk;
                } else {
                    gated_mul = unwrap_single_view(cand_conv);
                }

                if (!gated_mul || gated_mul->op != GGML_OP_MUL ||
                    !gated_mul->src[0] || !gated_mul->src[1]) {
                    return false;
                }
                const ggml_tensor* proj_m = strip_views(cand_mid, /*strip_cont=*/false);
                const ggml_tensor* proj_0 = strip_views(gated_mul->src[0], /*strip_cont=*/false);
                const ggml_tensor* proj_1 = strip_views(gated_mul->src[1], /*strip_cont=*/false);
                if (!proj_m || proj_m != proj_0 || proj_m != proj_1) return false;

                const size_t chunk_b = static_cast<size_t>(hidden) * sizeof(float);
                const size_t off_m = total_view_offset(cand_mid);
                const size_t off_0 = total_view_offset(gated_mul->src[0]);
                const size_t off_1 = total_view_offset(gated_mul->src[1]);
                if (off_m != chunk_b) return false;
                if (!((off_0 == 0 && off_1 == 2u * chunk_b) || (off_1 == 0 && off_0 == 2u * chunk_b))) {
                    return false;
                }

                const ggml_tensor *win = nullptr, *bin = nullptr, *xin = nullptr;
                MatchedVitClamp ic;
                if (!match_vit_linear(proj_m, win, bin, xin, ic)) return false;
                if (bin != nullptr || ic.any() ||
                    static_cast<uint32_t>(win->ne[0]) != hidden ||
                    static_cast<uint32_t>(win->ne[1]) != 3u * hidden) {
                    return false;
                }

                const ggml_tensor *l1x = nullptr, *l1w = nullptr, *l1b = nullptr;
                float l1eps = 1e-6f;
                bool l1_rms = false;
                if (!match_vit_norm(unwrap_single_view(xin), l1x, l1w, l1b, l1eps, l1_rms)) return false;
                if (l1_rms != blk.is_rmsnorm) return false;
                if (unwrap_single_view(l1x) != unwrap_single_view(cand_inpL)) return false;

                blk.is_conv2d_layer = true;
                blk.ln1_w = l1w;
                blk.ln1_b = l1b;
                blk.ln1_eps = l1eps;
                blk.conv2d_in_proj_w = win;
                blk.conv2d_spatial_w = spatial_w;
                blk.conv2d_out_proj_w = wout;
                blk.conv2d_grid_w = gw;
                blk.conv2d_grid_h = gh;
                blk.conv2d_kw = kw;
                blk.conv2d_kh = kh;
                prev_inpL = cand_inpL;
                return true;
            };

            return try_order(y_mul->src[0], y_mul->src[1]) || try_order(y_mul->src[1], y_mul->src[0]);
        };

        if (!try_vit_attn(res1->src[0], res1->src[1]) && !try_vit_attn(res1->src[1], res1->src[0]) &&
            !try_vit_conv2d(res1->src[0], res1->src[1]) && !try_vit_conv2d(res1->src[1], res1->src[0])) {
            break;
        }

        rev_layers.push_back(blk);
        cur = unwrap_single_view(prev_inpL);
        // Stop this ViT stack at any multi-branch layer output (e.g. intermediate feature taps
        // consumed by side-branch mergers in addition to the next block's ln1 + residual ADD)
        // so segmented vision planning cleanly splits around branch points without dropping layers.
        if (cur && cur->op == GGML_OP_ADD) {
            int ext_uses = 0;
            for (int u = 0; u < n_nodes; ++u) {
                const ggml_tensor* un = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), u);
                if (!un) continue;
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (un->src[s] == cur) {
                        ++ext_uses;
                        break;
                    }
                }
            }
            if (ext_uses > 2) break;
        }
    }

    if (rev_layers.empty()) return false;
    std::reverse(rev_layers.begin(), rev_layers.end());
    out.layers = std::move(rev_layers);
    out.input_patches = cur;
    if (!out.input_patches || out.input_patches->type != GGML_TYPE_F32) return false;

    out.hidden_size = static_cast<uint32_t>(out.input_patches->ne[0]);
    out.n_patches = static_cast<uint32_t>(out.input_patches->ne[1]);
    if (out.hidden_size == 0 || (out.hidden_size % 64u) != 0 || out.n_patches == 0) return false;
    if (out.has_merger && (out.n_patches % out.merge_factor) != 0) return false;
    if (out.has_pool_proj &&
        (out.pool_grid_w * out.pool_grid_h != out.n_patches ||
         static_cast<uint32_t>(out.mm_proj_w->ne[0]) != out.hidden_size)) {
        return false;
    }

    // Verify all ViT layers match constraints (attention: n_heads % 4 == 0, head_dim % 8 == 0, consistent has_rope;
    // conv2d: spatial grid matches n_patches)
    bool have_attn = false;
    bool first_rope = false;
    uint32_t first_heads = 0, first_dim = 0;
    for (const auto& l : out.layers) {
        if (l.is_conv2d_layer) {
            if (l.conv2d_spatial_w != nullptr && l.conv2d_grid_w * l.conv2d_grid_h != out.n_patches) {
                return false;
            }
            continue;
        }
        if ((l.n_heads % 4u) != 0 || (l.head_dim % 8u) != 0 ||
            l.n_heads * l.head_dim != out.hidden_size ||
            l.n_kv_heads == 0 || (l.n_heads % l.n_kv_heads) != 0) {
            return false;
        }
        if (!l.attn_chunk_lens.empty()) {
            if (l.kq_mask != nullptr) return false;
            uint64_t sum_chunks = 0;
            for (uint32_t cl : l.attn_chunk_lens) {
                if (cl == 0) return false;
                sum_chunks += cl;
            }
            if (sum_chunks != out.n_patches) return false;
        } else if (l.kq_mask != nullptr) {
            if (l.kq_mask->ne[0] != static_cast<int64_t>(out.n_patches) ||
                l.kq_mask->ne[1] != static_cast<int64_t>(out.n_patches)) {
                return false;
            }
        }
        if (!have_attn) {
            have_attn = true;
            first_rope = l.has_rope;
            first_heads = l.n_heads;
            first_dim = l.head_dim;
        } else if (l.has_rope != first_rope || l.n_heads != first_heads || l.head_dim != first_dim) {
            return false;
        }
    }
    if (out.has_merger && out.merger_interleave_2x2 &&
        out.merger_grid_w * out.merger_grid_h != out.n_patches) {
        return false;
    }

    // Optional Patch-Embed (conv2d + optional scale_bias + bias + 2x2 spatial merge) +
    // Bilinear OR Split-2D Lookup Pos-Embd prologue
    {
        auto match_conv2d_patch = [&](const ggml_tensor* node,
                                      const ggml_tensor*& out_w,
                                      const ggml_tensor*& out_img,
                                      float& out_in_scale,
                                      float& out_in_bias,
                                      uint32_t& out_p,
                                      uint32_t& out_gw,
                                      uint32_t& out_gh) -> bool {
            out_in_scale = 1.0f;
            out_in_bias = 0.0f;
            const ggml_tensor* mm = strip_views(node, /*strip_cont=*/true);
            if (!mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1]) return false;
            const ggml_tensor* im2col = strip_views(mm->src[0], /*strip_cont=*/true);
            const ggml_tensor* w = strip_views(mm->src[1], /*strip_cont=*/false);
            if (!im2col || im2col->op != GGML_OP_IM2COL || !w || w->op != GGML_OP_NONE) return false;
            if (!im2col->src[0] || !im2col->src[1]) return false;
            if (strip_views(im2col->src[0], /*strip_cont=*/false) != w) return false;
            const ggml_tensor* img = strip_views(im2col->src[1], /*strip_cont=*/false);
            if (img && img->op == GGML_OP_SCALE && img->src[0]) {
                out_in_scale = op_param_f32(img, 0);
                out_in_bias = op_param_f32(img, 1);
                img = strip_views(img->src[0], /*strip_cont=*/false);
            }
            if (!img || img->type != GGML_TYPE_F32 || img->ne[2] != 3 || img->ne[3] != 1) return false;
            const int32_t s0 = op_param_i32(im2col, 0);
            const int32_t s1 = op_param_i32(im2col, 1);
            const int32_t p0 = op_param_i32(im2col, 2);
            const int32_t p1 = op_param_i32(im2col, 3);
            const int32_t d0 = op_param_i32(im2col, 4);
            const int32_t d1 = op_param_i32(im2col, 5);
            if (s0 <= 0 || s0 != s1 || p0 != 0 || p1 != 0 || d0 != 1 || d1 != 1) return false;
            if (w->ne[0] != s0 || w->ne[1] != s0 || w->ne[2] != 3 ||
                static_cast<uint32_t>(w->ne[3]) != out.hidden_size) {
                return false;
            }
            if ((img->ne[0] % s0) != 0 || (img->ne[1] % s0) != 0) return false;
            out_w = w;
            out_img = img;
            out_p = static_cast<uint32_t>(s0);
            out_gw = static_cast<uint32_t>(img->ne[0] / s0);
            out_gh = static_cast<uint32_t>(img->ne[1] / s0);
            return (out_gw * out_gh == out.n_patches);
        };

        auto match_pos_branch = [&](const ggml_tensor* node,
                                    const ggml_tensor*& out_pos,
                                    bool& out_align_corners,
                                    bool& out_antialias) -> bool {
            const ggml_tensor* n = strip_views(node, /*strip_cont=*/true);
            if (!n) return false;
            out_antialias = false;
            if (n->op == GGML_OP_NONE && static_cast<uint32_t>(n->ne[0]) == out.hidden_size &&
                static_cast<uint32_t>(n->ne[1]) == out.n_patches) {
                out_pos = n;
                out_align_corners = true;
                return true;
            }
            if (n->op == GGML_OP_UPSCALE && n->src[0]) {
                const int32_t mode = op_param_i32(n, 0);
                if ((mode & 0xFF) != static_cast<int32_t>(GGML_SCALE_MODE_BILINEAR)) return false;
                out_align_corners = (mode & static_cast<int32_t>(GGML_SCALE_FLAG_ALIGN_CORNERS)) != 0;
                out_antialias = (mode & static_cast<int32_t>(GGML_SCALE_FLAG_ANTIALIAS)) != 0;
                const ggml_tensor* base = strip_views(n->src[0], /*strip_cont=*/true);
                if (!base || base->op != GGML_OP_NONE ||
                    static_cast<uint32_t>(base->ne[0]) != out.hidden_size) {
                    return false;
                }
                out_pos = base;
                return true;
            }
            return false;
        };

        auto match_patch_branch = [&](const ggml_tensor* node,
                                      const ggml_tensor*& out_img,
                                      float& out_in_scale,
                                      float& out_in_bias,
                                      const ggml_tensor*& out_w0,
                                      const ggml_tensor*& out_w1,
                                      const ggml_tensor*& out_bias,
                                      uint32_t& out_p,
                                      uint32_t& out_gw,
                                      uint32_t& out_gh,
                                      bool& out_merge2x2) -> bool {
            out_w0 = out_w1 = out_bias = out_img = nullptr;
            out_in_scale = 1.0f;
            out_in_bias = 0.0f;
            out_merge2x2 = false;
            const ggml_tensor* cur_p = unwrap_single_view(node);
            if (cur_p && cur_p->op == GGML_OP_ADD && cur_p->src[0] && cur_p->src[1]) {
                if (is_leaf_weight(cur_p->src[1]) && cur_p->src[1]->ne[1] == 1 &&
                    static_cast<uint32_t>(cur_p->src[1]->ne[0]) == out.hidden_size) {
                    out_bias = cur_p->src[1];
                    cur_p = cur_p->src[0];
                } else if (is_leaf_weight(cur_p->src[0]) && cur_p->src[0]->ne[1] == 1 &&
                           static_cast<uint32_t>(cur_p->src[0]->ne[0]) == out.hidden_size) {
                    out_bias = cur_p->src[0];
                    cur_p = cur_p->src[1];
                }
            }
            // Detect 2x2 spatial-merge permute chain (cont_3d -> permute(0,2,1,3) -> reshape -> cont_4d)
            for (const ggml_tensor* walk = cur_p;
                 walk && (walk->op == GGML_OP_CONT || walk->op == GGML_OP_RESHAPE ||
                          walk->op == GGML_OP_VIEW || walk->op == GGML_OP_PERMUTE);
                 walk = walk->src[0]) {
                if (walk->op == GGML_OP_RESHAPE && walk->ne[0] == static_cast<int64_t>(out.hidden_size) * 2 &&
                    walk->ne[2] == 2) {
                    out_merge2x2 = true;
                }
            }
            const ggml_tensor* conv_sum = strip_views(cur_p, /*strip_cont=*/true);
            if (!conv_sum) return false;
            if (conv_sum->op == GGML_OP_ADD && conv_sum->src[0] && conv_sum->src[1]) {
                const ggml_tensor *w0 = nullptr, *img0 = nullptr;
                const ggml_tensor *w1 = nullptr, *img1 = nullptr;
                float sc0 = 1.0f, bi0 = 0.0f, sc1 = 1.0f, bi1 = 0.0f;
                uint32_t p0 = 0, gw0 = 0, gh0 = 0, p1 = 0, gw1 = 0, gh1 = 0;
                if (match_conv2d_patch(conv_sum->src[0], w0, img0, sc0, bi0, p0, gw0, gh0) &&
                    match_conv2d_patch(conv_sum->src[1], w1, img1, sc1, bi1, p1, gw1, gh1) &&
                    img0 == img1 && sc0 == sc1 && bi0 == bi1 && p0 == p1 && gw0 == gw1 && gh0 == gh1) {
                    out_img = img0;
                    out_in_scale = sc0;
                    out_in_bias = bi0;
                    out_w0 = w0;
                    out_w1 = w1;
                    out_p = p0;
                    out_gw = gw0;
                    out_gh = gh0;
                    return true;
                }
            } else {
                const ggml_tensor *w0 = nullptr, *img0 = nullptr;
                float sc0 = 1.0f, bi0 = 0.0f;
                uint32_t p0 = 0, gw0 = 0, gh0 = 0;
                if (match_conv2d_patch(conv_sum, w0, img0, sc0, bi0, p0, gw0, gh0)) {
                    out_img = img0;
                    out_in_scale = sc0;
                    out_in_bias = bi0;
                    out_w0 = w0;
                    out_p = p0;
                    out_gw = gw0;
                    out_gh = gh0;
                    return true;
                }
            }
            return false;
        };

        auto match_pos_get_rows = [&](const ggml_tensor* node,
                                      const ggml_tensor*& out_base,
                                      size_t& out_view_offs,
                                      const ggml_tensor*& out_ids) -> bool {
            const ggml_tensor* gr = unwrap_single_view(node);
            if (!gr || gr->op != GGML_OP_GET_ROWS || !gr->src[0] || !gr->src[1]) return false;
            const ggml_tensor* tbl = gr->src[0];
            const ggml_tensor* ids = gr->src[1];
            if (ids->type != GGML_TYPE_I32 || static_cast<uint32_t>(ids->ne[0]) != out.n_patches) return false;
            if (tbl->op != GGML_OP_VIEW || !tbl->view_src) return false;
            const ggml_tensor* base = tbl->view_src;
            if (base->op != GGML_OP_NONE || static_cast<uint32_t>(base->ne[0]) != out.hidden_size ||
                base->ne[2] != 2) {
                return false;
            }
            out_base = base;
            out_view_offs = tbl->view_offs;
            out_ids = ids;
            return true;
        };

        auto match_pos_get_rows_1d = [&](const ggml_tensor* node,
                                         const ggml_tensor*& out_tbl,
                                         const ggml_tensor*& out_ids) -> bool {
            const ggml_tensor* gr = unwrap_single_view(node);
            if (!gr || gr->op != GGML_OP_GET_ROWS || !gr->src[0] || !gr->src[1]) return false;
            const ggml_tensor* tbl = gr->src[0];
            const ggml_tensor* ids = gr->src[1];
            if (tbl->op != GGML_OP_NONE || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids)) return false;
            if (static_cast<uint32_t>(tbl->ne[0]) != out.hidden_size || tbl->ne[2] != 1 || tbl->ne[3] != 1) {
                return false;
            }
            if (static_cast<uint32_t>(ids->ne[0]) != out.n_patches || ids->ne[1] != 1) return false;
            out_tbl = tbl;
            out_ids = ids;
            return true;
        };

        const ggml_tensor* inp_node = unwrap_single_view(out.input_patches);
        // Optional post-patchifier embedding RMSNorm (e.g. hybrid vision encoder without pos_embd)
        const ggml_tensor* pre_en_w = nullptr;
        float pre_en_eps = 1e-6f;
        const ggml_tensor* patch_root = inp_node;
        {
            const ggml_tensor* enx = nullptr;
            const ggml_tensor* enw = nullptr;
            float eneps = 1e-6f;
            if (match_rmsnorm_mul(inp_node, enx, enw, eneps)) {
                pre_en_w = enw;
                pre_en_eps = eneps;
                patch_root = unwrap_single_view(enx);
            }
        }

        const ggml_tensor *img = nullptr, *w0 = nullptr, *w1 = nullptr, *pb = nullptr, *pe = nullptr;
        float in_sc = 1.0f, in_bi = 0.0f;
        uint32_t p = 0, gw = 0, gh = 0;
        bool m2 = false, ac = true, aa = false;
        bool ok = false;
        bool get_rows_1d_pe = false;
        bool split_2d_pe = false;
        const ggml_tensor *ids_1d = nullptr, *ids_x = nullptr, *ids_y = nullptr;

        if (patch_root && patch_root->op == GGML_OP_ADD && patch_root->src[0] && patch_root->src[1]) {
            if (match_patch_branch(patch_root->src[0], img, in_sc, in_bi, w0, w1, pb, p, gw, gh, m2) &&
                match_pos_branch(patch_root->src[1], pe, ac, aa)) {
                ok = true;
            } else if (match_patch_branch(patch_root->src[1], img, in_sc, in_bi, w0, w1, pb, p, gw, gh, m2) &&
                       match_pos_branch(patch_root->src[0], pe, ac, aa)) {
                ok = true;
            } else if (match_patch_branch(patch_root->src[0], img, in_sc, in_bi, w0, w1, pb, p, gw, gh, m2) &&
                       match_pos_get_rows_1d(patch_root->src[1], pe, ids_1d)) {
                ok = true;
                get_rows_1d_pe = true;
            } else if (match_patch_branch(patch_root->src[1], img, in_sc, in_bi, w0, w1, pb, p, gw, gh, m2) &&
                       match_pos_get_rows_1d(patch_root->src[0], pe, ids_1d)) {
                ok = true;
                get_rows_1d_pe = true;
            } else {
                // Try split-2D lookup pos embd: ADD(ADD(patch, get_rows(tbl_x, pos_x)), get_rows(tbl_y, pos_y))
                auto try_split_2d = [&](const ggml_tensor* inner, const ggml_tensor* outer_gr) -> bool {
                    const ggml_tensor *base_b = nullptr, *ids_b = nullptr;
                    size_t offs_b = 0;
                    if (!match_pos_get_rows(outer_gr, base_b, offs_b, ids_b)) return false;
                    const ggml_tensor* inn = unwrap_single_view(inner);
                    if (!inn || inn->op != GGML_OP_ADD || !inn->src[0] || !inn->src[1]) return false;
                    const ggml_tensor *base_a = nullptr, *ids_a = nullptr;
                    size_t offs_a = 0;
                    const ggml_tensor* patch_cand = nullptr;
                    if (match_pos_get_rows(inn->src[1], base_a, offs_a, ids_a)) {
                        patch_cand = inn->src[0];
                    } else if (match_pos_get_rows(inn->src[0], base_a, offs_a, ids_a)) {
                        patch_cand = inn->src[1];
                    } else {
                        return false;
                    }
                    if (base_a != base_b) return false;
                    const size_t plane_bytes = static_cast<size_t>(base_a->ne[1]) * ggml_row_size(base_a->type, out.hidden_size);
                    if (offs_a == 0 && offs_b == plane_bytes) {
                        ids_x = ids_a;
                        ids_y = ids_b;
                    } else if (offs_b == 0 && offs_a == plane_bytes) {
                        ids_x = ids_b;
                        ids_y = ids_a;
                    } else {
                        return false;
                    }
                    if (!match_patch_branch(patch_cand, img, in_sc, in_bi, w0, w1, pb, p, gw, gh, m2)) {
                        return false;
                    }
                    pe = base_a;
                    split_2d_pe = true;
                    return true;
                };
                if (try_split_2d(patch_root->src[0], patch_root->src[1]) ||
                    try_split_2d(patch_root->src[1], patch_root->src[0])) {
                    ok = true;
                }
            }
        }
        // Fallback: patchifier without learned pos_embd (e.g. 2D RoPE + optional embedding RMSNorm)
        if (!ok && patch_root &&
            match_patch_branch(patch_root, img, in_sc, in_bi, w0, w1, pb, p, gw, gh, m2)) {
            ok = true;
        }
        if (ok && p >= 1u && p <= 64u) {
            out.has_patch_embed = true;
            out.raw_image = img;
            out.patch_in_scale = in_sc;
            out.patch_in_bias = in_bi;
            out.patch_embd_0 = w0;
            out.patch_embd_1 = w1;
            out.patch_bias = pb;
            out.pos_embd = pe;
            out.pos_embd_get_rows = get_rows_1d_pe;
            out.pos_embd_ids = ids_1d;
            out.pos_embd_split_2d = split_2d_pe;
            out.pos_embd_ids_x = ids_x;
            out.pos_embd_ids_y = ids_y;
            out.patch_size = p;
            out.grid_w = gw;
            out.grid_h = gh;
            out.patch_spatial_merge_2x2 = m2;
            out.pos_embd_align_corners = ac;
            out.pos_embd_antialias = aa;
            if (pre_en_w != nullptr) {
                out.has_pre_embd_norm = true;
                out.pre_embd_norm_w = pre_en_w;
                out.pre_embd_norm_eps = pre_en_eps;
            }
            out.input_patches = img;
        }
    }

    uint64_t h = 0x2545f4914f6cdd1dULL;
    // The executable has embedded weight tags and offsets. A different
    // output projection or BF16/F16 mix must not reuse those descriptors.
    auto weight = [&](const ggml_tensor* t) {
        hash_combine(h, t ? uint64_t(t->type) + 1 : 0);
        if (!t) return;
        hash_combine(h, reinterpret_cast<uintptr_t>(t->data));
        hash_combine(h, t->ne[0]);
        hash_combine(h, t->ne[1]);
    };
    auto scalar = [&](float value) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        hash_combine(h, bits);
    };
    hash_combine(h, static_cast<uint64_t>(out.layers.size()));
    hash_combine(h, out.hidden_size);
    hash_combine(h, out.n_patches);
    hash_combine(h, out.has_patch_embed ? 1ULL : 0ULL);
    if (out.has_patch_embed) {
        weight(out.patch_embd_0);
        weight(out.patch_embd_1);
        weight(out.patch_bias);
        weight(out.pos_embd);
        scalar(out.patch_in_scale);
        scalar(out.patch_in_bias);
        hash_combine(h, out.pos_embd_get_rows ? 1ULL : 0ULL);
        hash_combine(h, out.pos_embd_split_2d ? 1ULL : 0ULL);
        hash_combine(h, out.patch_size);
        hash_combine(h, out.patch_spatial_merge_2x2);
        hash_combine(h, out.pos_embd_align_corners);
        hash_combine(h, out.pos_embd_antialias ? 1ULL : 0ULL);
        hash_combine(h, out.grid_w);
        hash_combine(h, out.grid_h);
    }
    hash_combine(h, out.has_pre_embd_norm ? 1ULL : 0ULL);
    weight(out.pre_embd_norm_w);
    scalar(out.pre_embd_norm_eps);
    weight(out.post_ln_w);
    weight(out.post_ln_b);
    scalar(out.post_ln_eps);
    weight(out.post_ln2_w);
    weight(out.post_ln2_b);
    scalar(out.post_ln2_eps);
    weight(out.mm0_w);
    weight(out.mm0_b);
    weight(out.mm1_w);
    weight(out.mm1_b);
    hash_combine(h, out.mm0_gelu_erf);
    hash_combine(h, out.merger_interleave_2x2 ? 1ULL : 0ULL);
    hash_combine(h, out.merger_grid_w);
    hash_combine(h, out.merger_grid_h);
    auto hash_clamp = [&](const MatchedVitClamp& c) {
        hash_combine(h, (c.has_in ? 1ULL : 0ULL) | (c.has_out ? 2ULL : 0ULL));
        if (c.has_in) { scalar(c.in_min); scalar(c.in_max); }
        if (c.has_out) { scalar(c.out_min); scalar(c.out_max); }
    };
    hash_combine(h, out.has_pool_proj ? 1ULL : 0ULL);
    if (out.has_pool_proj) {
        hash_combine(h, out.pool_grid_w);
        hash_combine(h, out.pool_grid_h);
        hash_combine(h, out.pool_kernel);
        scalar(out.pool_scale);
        weight(out.std_bias);
        weight(out.std_scale);
        hash_combine(h, out.pool_rms_norm ? 1ULL : 0ULL);
        scalar(out.pool_rms_eps);
        weight(out.mm_proj_w);
        weight(out.mm_proj_b);
        hash_clamp(out.mm_proj_clamp);
    }
    for (const auto& l : out.layers) {
        for (auto* t : {l.ln1_w, l.ln1_b, l.qkv_w, l.qkv_b, l.q_w, l.q_b, l.k_w, l.k_b, l.v_w, l.v_b,
                        l.q_norm_w, l.k_norm_w, l.o_w, l.o_b, l.attn_post_norm_w,
                        l.conv2d_in_proj_w, l.conv2d_spatial_w, l.conv2d_out_proj_w,
                        l.ln2_w, l.ln2_b, l.ffn_gate_w, l.ffn_gate_b, l.fc1_w, l.fc1_b, l.fc2_w, l.fc2_b,
                        l.ffn_post_norm_w})
            weight(t);
        hash_combine(h, (l.has_rope ? 1ULL : 0ULL) | (l.separate_qkv ? 2ULL : 0ULL) |
                        (l.is_rmsnorm ? 4ULL : 0ULL) | (l.is_glu_ffn ? 8ULL : 0ULL) |
                        (l.has_v_norm ? 16ULL : 0ULL) | (l.rope_split_2d ? 32ULL : 0ULL) |
                        (l.is_conv2d_layer ? 64ULL : 0ULL));
        hash_combine(h, static_cast<uint64_t>(l.ffn_glu_act));
        hash_combine(h, l.n_heads);
        hash_combine(h, l.n_kv_heads);
        hash_combine(h, l.head_dim);
        hash_combine(h, l.conv2d_grid_w);
        hash_combine(h, l.conv2d_grid_h);
        hash_combine(h, (static_cast<uint64_t>(l.conv2d_kh) << 8) | l.conv2d_kw);
        hash_combine(h, l.fc1_gelu_erf);
        scalar(l.ln1_eps);
        scalar(l.ln2_eps);
        scalar(l.attn_scale);
        scalar(l.q_norm_eps);
        scalar(l.k_norm_eps);
        scalar(l.v_norm_eps);
        scalar(l.attn_post_norm_eps);
        scalar(l.ffn_post_norm_eps);
        hash_clamp(l.q_clamp);
        hash_clamp(l.k_clamp);
        hash_clamp(l.v_clamp);
        hash_clamp(l.o_clamp);
        hash_clamp(l.gate_clamp);
        hash_clamp(l.up_clamp);
        hash_clamp(l.down_clamp);
        hash_combine(h, l.kq_mask ? (static_cast<uint64_t>(l.kq_mask->type) + 1ULL) : 0ULL);
        hash_combine(h, static_cast<uint64_t>(l.attn_chunk_lens.size()));
        for (uint32_t cl : l.attn_chunk_lens) {
            hash_combine(h, cl);
        }
    }
    out.structural_hash = h;
    return true;
}

bool plan_vision_graph_segments(const ggml_cgraph* cgraph, std::vector<VisionGraphSegment>& out_segments) {
    out_segments.clear();
    const int n_nodes = cgraph ? ggml_graph_n_nodes(const_cast<ggml_cgraph*>(cgraph)) : 0;
    if (n_nodes < 16) return false;

    auto is_vit_w_type = [](ggml_type tp) -> bool {
        return tp != GGML_TYPE_F32 && is_supported_mm_weight_type(tp);
    };

    // O(N) lightweight pre-screen: diffusion/2D topologies (CONV_2D, GROUP_NORM,
    // TIMESTEP_EMBEDDING) and graphs lacking BF16/F16 linear weights cannot host
    // a ViT stack or cross-attention resampler.
    int vit_linear_count = 0;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
        if (!n) continue;
        if (n->op == GGML_OP_CONV_2D || n->op == GGML_OP_GROUP_NORM ||
            n->op == GGML_OP_TIMESTEP_EMBEDDING) {
            return false;
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && is_vit_w_type(n->src[0]->type)) {
            ++vit_linear_count;
        }
    }
    if (vit_linear_count < 4) return false;

    std::unordered_map<const ggml_tensor*, int> node_idx;
    node_idx.reserve(static_cast<size_t>(n_nodes) * 2u);
    std::vector<std::vector<int>> consumers(static_cast<size_t>(n_nodes));
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
        node_idx[n] = i;
    }
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (!n->src[s]) continue;
            auto it = node_idx.find(n->src[s]);
            if (it != node_idx.end()) consumers[static_cast<size_t>(it->second)].push_back(i);
        }
        if (n->view_src) {
            auto it = node_idx.find(n->view_src);
            if (it != node_idx.end()) consumers[static_cast<size_t>(it->second)].push_back(i);
        }
    }

    // Helper: collect all cgraph nodes strictly between external_stops and root_idx,
    // and verify DAG isolation (no outside node consumes any owned node other than root_idx)
    // and no overlap with already claimed nodes.
    std::vector<uint8_t> claimed(static_cast<size_t>(n_nodes), 0u);
    auto collect_and_verify = [&](int root_idx,
                                  const std::unordered_set<const ggml_tensor*>& stop_set,
                                  std::vector<int>& out_owned) -> bool {
        out_owned.clear();
        const ggml_tensor* root = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), root_idx);
        if (!root || claimed[static_cast<size_t>(root_idx)]) return false;
        std::unordered_set<int> visited;
        std::vector<const ggml_tensor*> stack;
        stack.push_back(root);
        visited.insert(root_idx);

        while (!stack.empty()) {
            const ggml_tensor* t = stack.back();
            stack.pop_back();
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor* src = t->src[s];
                if (!src || stop_set.count(src)) continue;
                auto it = node_idx.find(src);
                if (it == node_idx.end()) continue;
                if (claimed[static_cast<size_t>(it->second)]) return false;
                if (visited.insert(it->second).second) stack.push_back(src);
            }
            if (t->view_src && !stop_set.count(t->view_src)) {
                auto it = node_idx.find(t->view_src);
                if (it != node_idx.end()) {
                    if (claimed[static_cast<size_t>(it->second)]) return false;
                    if (visited.insert(it->second).second) stack.push_back(t->view_src);
                }
            }
        }
        // Check DAG isolation: every consumer of every interior owned node must also be in visited!
        for (int idx : visited) {
            if (idx == root_idx) continue;
            for (int c_idx : consumers[static_cast<size_t>(idx)]) {
                if (!visited.count(c_idx)) return false;
            }
        }
        out_owned.assign(visited.begin(), visited.end());
        std::sort(out_owned.begin(), out_owned.end());
        return !out_owned.empty() && out_owned.back() == root_idx;
    };

    auto hash_tensor = [](uint64_t& h, const ggml_tensor* t) {
        hash_combine(h, t ? uint64_t(t->type) + 1 : 0);
        if (!t) return;
        hash_combine(h, reinterpret_cast<uintptr_t>(t->data));
        hash_combine(h, t->ne[0]);
        hash_combine(h, t->ne[1]);
    };

    // Match generic Vision MLP ending at node idx:
    //   [optional LayerNorm(in)] -> FC1(+b) -> GELU(tanh/erf) -> FC2(+b) [+ optional residual]
    auto try_match_mlp = [&](int idx, MatchedVisionMlp& out_mlp,
                             std::unordered_set<const ggml_tensor*>& stops) -> bool {
        out_mlp = MatchedVisionMlp{};
        stops.clear();
        const ggml_tensor* root = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), idx);
        if (!root || root->type != GGML_TYPE_F32) return false;

        auto match_core = [&](const ggml_tensor* core, const ggml_tensor* res_cand) -> bool {
            const ggml_tensor *w2 = nullptr, *b2 = nullptr, *x2 = nullptr;
            if (!match_linear(core, w2, b2, x2) || !is_vit_w_type(w2->type)) return false;
            const ggml_tensor* act = unwrap_single_view(x2);
            const bool g_tanh = (act && act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_GELU);
            const bool g_erf = (act && act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_GELU_ERF);
            if (!g_tanh && !g_erf) return false;
            const ggml_tensor *w1 = nullptr, *b1 = nullptr, *x1 = nullptr;
            if (!match_linear(unwrap_single_view(act->src[0]), w1, b1, x1) || !is_vit_w_type(w1->type)) {
                return false;
            }
            const ggml_tensor* inp_shaped = x1;
            const ggml_tensor *lx = nullptr, *lw = nullptr, *lb = nullptr;
            float leps = 1e-6f;
            if (match_layernorm_affine(unwrap_single_view(x1), lx, lw, lb, leps)) {
                inp_shaped = lx;
            } else {
                lw = lb = nullptr;
            }
            if (!inp_shaped || inp_shaped->type != GGML_TYPE_F32 || !ggml_is_contiguous(inp_shaped)) {
                return false;
            }
            if (!ggml_is_contiguous(root)) return false;
            if ((lw && lw->type != GGML_TYPE_F32) || (lb && lb->type != GGML_TYPE_F32) ||
                (b1 && b1->type != GGML_TYPE_F32) || (b2 && b2->type != GGML_TYPE_F32)) {
                return false;
            }
            const uint32_t in_dim = static_cast<uint32_t>(w1->ne[0]);
            const uint32_t hid_dim = static_cast<uint32_t>(w1->ne[1]);
            const uint32_t out_dim = static_cast<uint32_t>(w2->ne[1]);
            if (in_dim == 0 || hid_dim == 0 || out_dim == 0 ||
                (in_dim % 16u) != 0 || (hid_dim % 16u) != 0 || (out_dim % 16u) != 0) {
                return false;
            }
            if (static_cast<uint32_t>(inp_shaped->ne[0]) != in_dim) return false;
            const int64_t in_elems = ggml_nelements(inp_shaped);
            if (in_elems <= 0 || (in_elems % static_cast<int64_t>(in_dim)) != 0) return false;
            const uint32_t M = static_cast<uint32_t>(in_elems / static_cast<int64_t>(in_dim));
            if (static_cast<uint32_t>(root->ne[0]) != out_dim ||
                ggml_nelements(root) != static_cast<int64_t>(M) * static_cast<int64_t>(out_dim)) {
                return false;
            }
            // Only unwrap layout-preserving zero-offset RESHAPE/VIEW (never PERMUTE/TRANSPOSE)
            // so the flat [M, in_dim] elements read from inp match inp_shaped identically.
            const ggml_tensor* inp = inp_shaped;
            while (inp != nullptr &&
                   (inp->op == GGML_OP_RESHAPE ||
                    (inp->op == GGML_OP_VIEW && inp->view_offs == 0))) {
                const ggml_tensor* prev = inp->src[0] ? inp->src[0] : inp->view_src;
                if (!prev || prev->type != GGML_TYPE_F32 || !ggml_is_contiguous(prev) ||
                    ggml_nelements(prev) != in_elems) {
                    break;
                }
                inp = prev;
            }
            if (lw && (in_dim % 64u) != 0) return false;
            if (res_cand && (!ggml_is_contiguous(res_cand) ||
                             static_cast<uint32_t>(res_cand->ne[0]) != out_dim ||
                             ggml_nelements(res_cand) != static_cast<int64_t>(M) * static_cast<int64_t>(out_dim) ||
                             res_cand->type != GGML_TYPE_F32)) {
                return false;
            }

            // Optional 4-way 2x2 spatial gather + dim-0 concat prologue:
            //   cat = concat(concat(concat(p0, p1, 0), p2, 0), p3, 0), where p_k = GET_ROWS(base_x, idx_k)
            //   and optional mean residual: res_cand = SCALE(ADD(ADD(ADD(p0, p1), p2), p3), scale)
            bool has_gather_concat = false;
            const ggml_tensor* g_idx[4] = {};
            const ggml_tensor* g_base = nullptr;
            uint32_t g_sub_dim = 0;
            bool has_mean_res = false;
            float mean_scale = 0.25f;
            if ((in_dim % 4u) == 0 && inp && inp->op == GGML_OP_CONCAT && op_param_i32(inp, 0) == 0 &&
                inp->src[0] && inp->src[1]) {
                const ggml_tensor* c2 = inp->src[0];
                const ggml_tensor* p3 = inp->src[1];
                if (c2->op == GGML_OP_CONCAT && op_param_i32(c2, 0) == 0 && c2->src[0] && c2->src[1]) {
                    const ggml_tensor* c1 = c2->src[0];
                    const ggml_tensor* p2 = c2->src[1];
                    if (c1->op == GGML_OP_CONCAT && op_param_i32(c1, 0) == 0 && c1->src[0] && c1->src[1]) {
                        const ggml_tensor* p0 = c1->src[0];
                        const ggml_tensor* p1 = c1->src[1];
                        const ggml_tensor* ps[4] = {p0, p1, p2, p3};
                        const uint32_t sub_d = in_dim / 4u;
                        bool all_gr = (sub_d % 16u) == 0;
                        for (int k = 0; k < 4 && all_gr; ++k) {
                            if (!ps[k] || ps[k]->op != GGML_OP_GET_ROWS || !ps[k]->src[0] || !ps[k]->src[1]) {
                                all_gr = false;
                                break;
                            }
                            if (ps[k]->type != GGML_TYPE_F32 ||
                                static_cast<uint32_t>(ps[k]->ne[0]) != sub_d ||
                                static_cast<uint32_t>(ps[k]->ne[1]) != M ||
                                ps[k]->ne[2] != 1 || ps[k]->ne[3] != 1) {
                                all_gr = false;
                                break;
                            }
                            const ggml_tensor* bx = ps[k]->src[0];
                            const ggml_tensor* ix = ps[k]->src[1];
                            if (bx->type != GGML_TYPE_F32 || !ggml_is_contiguous(bx) ||
                                bx->ne[2] != 1 || bx->ne[3] != 1 ||
                                ix->type != GGML_TYPE_I32 || !ggml_is_contiguous(ix) ||
                                static_cast<uint32_t>(ix->ne[0]) != M || ix->ne[1] != 1) {
                                all_gr = false;
                                break;
                            }
                            if (k == 0) g_base = bx;
                            else if (bx != g_base) all_gr = false;
                            g_idx[k] = ix;
                        }
                        if (all_gr && g_base != nullptr) {
                            has_gather_concat = true;
                            g_sub_dim = sub_d;
                            // Check if res_cand is SCALE(ADD(ADD(ADD(p0,p1),p2),p3), scale)
                            if (res_cand && res_cand->op == GGML_OP_SCALE && res_cand->src[0] &&
                                op_param_f32(res_cand, 1) == 0.0f && out_dim == sub_d) {
                                const float sc = op_param_f32(res_cand, 0);
                                std::vector<const ggml_tensor*> terms;
                                std::vector<const ggml_tensor*> work = {res_cand->src[0]};
                                bool valid_sum = true;
                                while (!work.empty() && valid_sum) {
                                    const ggml_tensor* cur_t = work.back();
                                    work.pop_back();
                                    if (!cur_t) { valid_sum = false; break; }
                                    if (cur_t->op == GGML_OP_ADD && cur_t->src[0] && cur_t->src[1] &&
                                        terms.size() + work.size() < 8u) {
                                        work.push_back(cur_t->src[0]);
                                        work.push_back(cur_t->src[1]);
                                    } else {
                                        terms.push_back(cur_t);
                                    }
                                }
                                if (valid_sum && terms.size() == 4u) {
                                    bool matched_all = true;
                                    for (int k = 0; k < 4; ++k) {
                                        if (std::find(terms.begin(), terms.end(), ps[k]) == terms.end()) {
                                            matched_all = false;
                                            break;
                                        }
                                    }
                                    if (matched_all) {
                                        has_mean_res = true;
                                        mean_scale = sc;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            out_mlp.input_tensor = has_gather_concat ? g_base : inp;
            out_mlp.residual_tensor = has_mean_res ? nullptr : res_cand;
            out_mlp.has_gather_concat = has_gather_concat;
            for (int k = 0; k < 4; ++k) out_mlp.gather_idx[k] = has_gather_concat ? g_idx[k] : nullptr;
            out_mlp.gather_sub_dim = g_sub_dim;
            out_mlp.has_mean_residual = has_mean_res;
            out_mlp.mean_res_scale = mean_scale;
            out_mlp.ln_w = lw;
            out_mlp.ln_b = lb;
            out_mlp.ln_eps = leps;
            out_mlp.fc1_w = w1;
            out_mlp.fc1_b = b1;
            out_mlp.gelu_erf = g_erf;
            out_mlp.fc2_w = w2;
            out_mlp.fc2_b = b2;
            out_mlp.output_tensor = root;
            out_mlp.M = M;
            out_mlp.in_dim = in_dim;
            out_mlp.hidden_dim = hid_dim;
            out_mlp.out_dim = out_dim;
            out_mlp.last_node_idx = idx;

            uint64_t h = 0x564D4C50ULL;
            hash_combine(h, M); hash_combine(h, in_dim); hash_combine(h, hid_dim); hash_combine(h, out_dim);
            hash_combine(h, g_erf ? 1ULL : 0ULL);
            hash_combine(h, (res_cand || has_mean_res) ? 1ULL : 0ULL);
            hash_combine(h, has_gather_concat ? 1ULL : 0ULL);
            hash_combine(h, has_mean_res ? 1ULL : 0ULL);
            hash_tensor(h, lw); hash_tensor(h, lb);
            hash_tensor(h, w1); hash_tensor(h, b1);
            hash_tensor(h, w2); hash_tensor(h, b2);
            out_mlp.structural_hash = h;

            stops.insert(out_mlp.input_tensor);
            if (has_gather_concat) {
                for (int k = 0; k < 4; ++k) stops.insert(g_idx[k]);
            }
            if (out_mlp.residual_tensor) stops.insert(out_mlp.residual_tensor);
            return true;
        };

        if (root->op == GGML_OP_ADD && root->src[0] && root->src[1]) {
            if (match_core(root->src[0], root->src[1]) || match_core(root->src[1], root->src[0])) {
                return true;
            }
        }
        return match_core(root, nullptr);
    };

    // Match generic Cross-Attention Resampler OR Masked Window Self-Attention block ending at node idx:
    //   [optional + residual] <- [optional GET_ROWS(gather_out_idx)] <- [optional proj] <- [optional post_ln]
    //   <- O_proj <- Attn(Q_proj(q_in), K_proj(k_in), V_proj(v_in), [optional attn_mask])
    //   where q_in/k_in/v_in may share [optional GET_ROWS(gather_in_idx)] <- [optional pre_ln]
    auto try_match_resampler = [&](int idx, MatchedVisionResampler& out_r,
                                   std::unordered_set<const ggml_tensor*>& stops) -> bool {
        out_r = MatchedVisionResampler{};
        stops.clear();
        const ggml_tensor* root = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), idx);
        if (!root || root->type != GGML_TYPE_F32) return false;

        auto match_body = [&](const ggml_tensor* body_root, const ggml_tensor* res_cand) -> bool {
            out_r = MatchedVisionResampler{};
            stops.clear();
            const ggml_tensor* cur = unwrap_single_view(body_root);
            if (!cur) return false;

            // Optional trailing row un-reorder: GET_ROWS(o_out, gather_out_idx)
            const ggml_tensor* g_out_idx = nullptr;
            if (cur->op == GGML_OP_GET_ROWS && cur->src[0] && cur->src[1] &&
                cur->src[1]->type == GGML_TYPE_I32 && ggml_is_contiguous(cur->src[1]) &&
                cur->src[1]->ne[1] == 1) {
                g_out_idx = cur->src[1];
                cur = unwrap_single_view(cur->src[0]);
            }

            // Optional final projection: proj(post_ln(attn_out))
            const ggml_tensor *pw = nullptr, *pb = nullptr, *px = nullptr;
            if (!g_out_idx && !res_cand && match_linear(cur, pw, pb, px) && is_vit_w_type(pw->type)) {
                const ggml_tensor* cand_ln = unwrap_single_view(px);
                const ggml_tensor *plx = nullptr, *plw = nullptr, *plb = nullptr;
                float pleps = 1e-6f;
                if (match_layernorm_affine(cand_ln, plx, plw, plb, pleps)) {
                    out_r.proj_w = pw;
                    out_r.proj_b = pb;
                    out_r.post_ln_w = plw;
                    out_r.post_ln_b = plb;
                    out_r.post_ln_eps = pleps;
                    cur = unwrap_single_view(plx);
                }
            }

            // O-proj: linear(o_w, attn) + o_b
            const ggml_tensor *wo = nullptr, *bo = nullptr, *xo = nullptr;
            if (!match_linear(cur, wo, bo, xo) || !is_vit_w_type(wo->type)) return false;

            auto flatten_res_concat = [](const ggml_tensor* root,
                                         std::vector<const ggml_tensor*>& out_branches) -> bool {
                out_branches.clear();
                std::vector<const ggml_tensor*> stack;
                stack.push_back(root);
                while (!stack.empty()) {
                    const ggml_tensor* t = strip_views(stack.back(), /*strip_cont=*/true);
                    stack.pop_back();
                    if (!t) return false;
                    if (t->op == GGML_OP_CONCAT && t->src[0] && t->src[1]) {
                        if (op_param_i32(t, 0) != 1 || t->ne[2] != 1 || t->ne[3] != 1) return false;
                        if (out_branches.size() + stack.size() > 256u) return false;
                        stack.push_back(t->src[1]);
                        stack.push_back(t->src[0]);
                    } else {
                        out_branches.push_back(t);
                    }
                }
                return !out_branches.empty();
            };
            auto trace_res_input_offset = [](const ggml_tensor* t,
                                             const ggml_tensor*& out_base,
                                             size_t& out_byte_off) {
                out_byte_off = 0;
                while (t != nullptr) {
                    if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                        t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
                        out_byte_off += t->view_offs;
                        t = t->view_src ? t->view_src : t->src[0];
                        continue;
                    }
                    if (t->op == GGML_OP_CONT || t->op == GGML_OP_DUP || t->op == GGML_OP_CPY) {
                        t = t->src[0];
                        continue;
                    }
                    break;
                }
                out_base = t;
            };
            auto unwrap_res_mask = [](const ggml_tensor* m) -> const ggml_tensor* {
                if (!m) return nullptr;
                const ggml_tensor* u = m;
                if (u->op == GGML_OP_CPY && u->src[0] &&
                    (u->src[0]->type == GGML_TYPE_F16 || u->src[0]->type == GGML_TYPE_F32)) {
                    u = u->src[0];
                }
                return unwrap_single_view(u);
            };

            std::vector<const ggml_tensor*> res_branches;
            if (!flatten_res_concat(xo, res_branches)) return false;

            const ggml_tensor *q_raw = nullptr, *k_raw = nullptr, *v_raw = nullptr;
            const ggml_tensor *q_attn = nullptr, *k_attn = nullptr, *mask_t = nullptr;
            uint32_t d_head = 0, n_q = 0, n_kv = 0, n_heads = 0, structural_win = 0;
            size_t q_off0 = 0, k_off0 = 0, v_off0 = 0;
            size_t q_tok_stride = 0, k_tok_stride = 0, v_tok_stride = 0;
            uint32_t tok_cursor = 0;
            const bool multi_br = (res_branches.size() > 1u);

            for (size_t bi = 0; bi < res_branches.size(); ++bi) {
                const ggml_tensor* attn_node = res_branches[bi];
                const ggml_tensor *q_in_b = nullptr, *k_in_b = nullptr, *v_in_b = nullptr, *m_b = nullptr;
                float scale_b = 0.0f;
                bool is_fa = false;
                if (attn_node && attn_node->op == GGML_OP_FLASH_ATTN_EXT) {
                    if (attn_node->src[4] != nullptr || attn_node->src[5] != nullptr) return false;
                    is_fa = true;
                    m_b = attn_node->src[3];
                    scale_b = op_param_f32(attn_node, 0);
                    q_in_b = attn_node->src[0];
                    k_in_b = attn_node->src[1];
                    v_in_b = attn_node->src[2];
                } else if (attn_node && attn_node->op == GGML_OP_MUL_MAT && attn_node->src[0] && attn_node->src[1]) {
                    const ggml_tensor* sm = strip_views(attn_node->src[1], /*strip_cont=*/true);
                    if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0]) return false;
                    m_b = sm->src[1];
                    scale_b = op_param_f32(sm, 0);
                    const ggml_tensor* kq = strip_views(sm->src[0], /*strip_cont=*/true);
                    if (!kq || kq->op != GGML_OP_MUL_MAT || !kq->src[0] || !kq->src[1]) return false;
                    k_in_b = kq->src[0];
                    q_in_b = kq->src[1];
                    v_in_b = attn_node->src[0];
                } else {
                    return false;
                }
                if (!q_in_b || !k_in_b || !v_in_b) return false;

                const uint32_t dh_b = static_cast<uint32_t>(q_in_b->ne[0]);
                const uint32_t nq_b = static_cast<uint32_t>(q_in_b->ne[1]);
                const uint32_t nh_b = static_cast<uint32_t>(q_in_b->ne[2]);
                const uint32_t bg_b = static_cast<uint32_t>(q_in_b->ne[3]);
                const uint32_t nkv_b = static_cast<uint32_t>(k_in_b->ne[1]);
                if (dh_b == 0 || nq_b == 0 || nh_b == 0 || bg_b == 0 || nkv_b == 0) return false;
                if (k_in_b->ne[0] != static_cast<int64_t>(dh_b) ||
                    k_in_b->ne[2] != static_cast<int64_t>(nh_b) ||
                    k_in_b->ne[3] != static_cast<int64_t>(bg_b) ||
                    v_in_b->ne[3] != static_cast<int64_t>(bg_b)) {
                    return false;
                }
                if (is_fa) {
                    if (v_in_b->ne[0] != static_cast<int64_t>(dh_b) ||
                        v_in_b->ne[1] != static_cast<int64_t>(nkv_b) ||
                        v_in_b->ne[2] != static_cast<int64_t>(nh_b)) {
                        return false;
                    }
                } else {
                    if (v_in_b->ne[0] != static_cast<int64_t>(nkv_b) ||
                        v_in_b->ne[1] != static_cast<int64_t>(dh_b) ||
                        v_in_b->ne[2] != static_cast<int64_t>(nh_b)) {
                        return false;
                    }
                }

                const bool is_batched_win = (multi_br || bg_b > 1u);
                if (is_batched_win) {
                    if (m_b != nullptr || nq_b != nkv_b || nq_b > 64u) return false;
                } else if (m_b != nullptr) {
                    const ggml_tensor* um = unwrap_res_mask(m_b);
                    if (!um || (um->type != GGML_TYPE_F16 && um->type != GGML_TYPE_F32)) return false;
                    mask_t = um;
                }

                const ggml_tensor *qb = nullptr, *kb = nullptr, *vb = nullptr;
                size_t qo = 0, ko = 0, vo = 0;
                trace_res_input_offset(q_in_b, qb, qo);
                trace_res_input_offset(k_in_b, kb, ko);
                trace_res_input_offset(v_in_b, vb, vo);
                if (!qb || !kb || !vb) return false;
                auto tok_stride_of = [&](const ggml_tensor* base) -> size_t {
                    return (base->ne[0] == static_cast<int64_t>(dh_b) && base->ne[2] > 0) ? base->nb[2] : base->nb[1];
                };

                if (bi == 0) {
                    out_r.attn_scale = scale_b;
                    q_attn = q_in_b;
                    k_attn = k_in_b;
                    q_raw = qb;
                    k_raw = kb;
                    v_raw = vb;
                    d_head = dh_b;
                    n_heads = nh_b;
                    q_off0 = qo;
                    k_off0 = ko;
                    v_off0 = vo;
                    q_tok_stride = tok_stride_of(qb);
                    k_tok_stride = tok_stride_of(kb);
                    v_tok_stride = tok_stride_of(vb);
                    if (is_batched_win) {
                        structural_win = nq_b;
                    } else {
                        n_q = nq_b;
                        n_kv = nkv_b;
                    }
                } else {
                    if (scale_b != out_r.attn_scale || dh_b != d_head || nh_b != n_heads ||
                        nq_b != structural_win || nkv_b != structural_win) {
                        return false;
                    }
                    if (qb != q_raw || kb != k_raw || vb != v_raw) return false;
                    if (qo < q_off0 || ko < k_off0 || vo < v_off0) return false;
                    if (qo - q_off0 != static_cast<size_t>(tok_cursor) * q_tok_stride ||
                        ko - k_off0 != static_cast<size_t>(tok_cursor) * k_tok_stride ||
                        vo - v_off0 != static_cast<size_t>(tok_cursor) * v_tok_stride) {
                        return false;
                    }
                }
                tok_cursor += nq_b * bg_b;
            }
            if (structural_win > 0u) {
                if (q_off0 != 0 || k_off0 != 0 || v_off0 != 0) return false;
                auto base_tokens = [&](const ggml_tensor* base) -> int64_t {
                    return (base->ne[0] == static_cast<int64_t>(d_head) && base->ne[2] > 0) ? base->ne[2] : base->ne[1];
                };
                if (base_tokens(q_raw) != static_cast<int64_t>(tok_cursor) ||
                    base_tokens(k_raw) != static_cast<int64_t>(tok_cursor) ||
                    base_tokens(v_raw) != static_cast<int64_t>(tok_cursor)) {
                    return false;
                }
                n_q = tok_cursor;
                n_kv = tok_cursor;
            }
            if (!q_raw || !k_raw || !v_raw || q_raw->op == GGML_OP_ROPE || k_raw->op == GGML_OP_ROPE) return false;
            if (!q_attn || !k_attn) return false;

            const ggml_tensor *wq = nullptr, *bq = nullptr, *xq = nullptr;
            const ggml_tensor *wk = nullptr, *bk = nullptr, *xk = nullptr;
            const ggml_tensor *wv = nullptr, *bv = nullptr, *xv = nullptr;
            if (!match_linear(q_raw, wq, bq, xq) || !is_vit_w_type(wq->type)) return false;
            if (!match_linear(k_raw, wk, bk, xk) || !is_vit_w_type(wk->type)) return false;
            if (!match_linear(v_raw, wv, bv, xv) || !is_vit_w_type(wv->type)) return false;

            const uint32_t embd = n_heads * d_head;
            if (n_q == 0 || n_kv == 0 || embd == 0 || (embd % 64u) != 0 ||
                (n_heads % 4u) != 0 || (d_head % 8u) != 0) {
                return false;
            }
            if (mask_t) {
                // Masked attention in VisionResampler is restricted to square 2D self-attention masks [S, S]
                if (!ggml_is_contiguous(mask_t) || n_q != n_kv || mask_t->ne[0] != n_q || mask_t->ne[1] != n_q ||
                    mask_t->ne[2] != 1 || mask_t->ne[3] != 1) {
                    return false;
                }
            }
            if (g_out_idx && static_cast<uint32_t>(g_out_idx->ne[0]) != n_q) return false;
            if (static_cast<uint32_t>(wq->ne[0]) != embd || static_cast<uint32_t>(wq->ne[1]) != embd ||
                static_cast<uint32_t>(wk->ne[0]) != embd || static_cast<uint32_t>(wk->ne[1]) != embd ||
                static_cast<uint32_t>(wv->ne[0]) != embd || static_cast<uint32_t>(wv->ne[1]) != embd ||
                static_cast<uint32_t>(wo->ne[0]) != embd || static_cast<uint32_t>(wo->ne[1]) != embd) {
                return false;
            }
            const uint32_t out_dim = out_r.proj_w ? static_cast<uint32_t>(out_r.proj_w->ne[1]) : embd;
            if ((out_dim % 16u) != 0) return false;

            const ggml_tensor* q_in_t = unwrap_single_view(xq);
            const ggml_tensor* k_in_t = unwrap_single_view(xk);
            const ggml_tensor* v_in_t = unwrap_single_view(xv);
            const ggml_tensor* g_in_idx = nullptr;
            const ggml_tensor *pre_ln_w = nullptr, *pre_ln_b = nullptr;
            float pre_ln_eps = 1e-6f;
            if (q_in_t == k_in_t && k_in_t == v_in_t && q_in_t != nullptr) {
                const ggml_tensor* shared_in = q_in_t;
                if (shared_in->op == GGML_OP_GET_ROWS && shared_in->src[0] && shared_in->src[1] &&
                    shared_in->src[1]->type == GGML_TYPE_I32 && ggml_is_contiguous(shared_in->src[1]) &&
                    static_cast<uint32_t>(shared_in->src[1]->ne[0]) == n_q && shared_in->src[1]->ne[1] == 1) {
                    g_in_idx = shared_in->src[1];
                    shared_in = unwrap_single_view(shared_in->src[0]);
                }
                const ggml_tensor *lx = nullptr, *lw = nullptr, *lb = nullptr;
                float leps = 1e-6f;
                if (match_layernorm_affine(shared_in, lx, lw, lb, leps) &&
                    lw->type == GGML_TYPE_F32 && (!lb || lb->type == GGML_TYPE_F32)) {
                    pre_ln_w = lw;
                    pre_ln_b = lb;
                    pre_ln_eps = leps;
                    shared_in = unwrap_single_view(lx);
                }
                if (!shared_in || shared_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(shared_in)) {
                    return false;
                }
                q_in_t = k_in_t = v_in_t = shared_in;
            } else if (mask_t != nullptr || structural_win > 0u || g_out_idx != nullptr || res_cand != nullptr) {
                return false;
            }

            if (res_cand && (!ggml_is_contiguous(res_cand) || res_cand->type != GGML_TYPE_F32 ||
                             static_cast<uint32_t>(res_cand->ne[0]) != out_dim ||
                             ggml_nelements(res_cand) != static_cast<int64_t>(n_q) * static_cast<int64_t>(out_dim))) {
                return false;
            }

            out_r.q_in = q_in_t;
            out_r.k_in = k_in_t;
            out_r.v_in = v_in_t;
            out_r.pre_ln_w = pre_ln_w;
            out_r.pre_ln_b = pre_ln_b;
            out_r.pre_ln_eps = pre_ln_eps;
            out_r.gather_in_idx = g_in_idx;
            out_r.gather_out_idx = g_out_idx;
            out_r.attn_mask = mask_t;
            out_r.residual_tensor = res_cand;
            out_r.q_w = wq; out_r.q_b = bq;
            out_r.k_w = wk; out_r.k_b = bk;
            out_r.v_w = wv; out_r.v_b = bv;
            out_r.o_w = wo; out_r.o_b = bo;
            out_r.output_tensor = root;
            out_r.num_queries = n_q;
            out_r.num_kv = n_kv;
            out_r.embed_dim = embd;
            out_r.out_dim = out_dim;
            out_r.n_heads = n_heads;
            out_r.head_dim = d_head;
            out_r.window_size = structural_win;
            out_r.last_node_idx = idx;

            uint64_t h = 0x5652534DULL;
            hash_combine(h, n_q); hash_combine(h, n_kv); hash_combine(h, embd); hash_combine(h, out_dim);
            hash_combine(h, n_heads); hash_combine(h, d_head); hash_combine(h, structural_win);
            hash_combine(h, (mask_t ? 1ULL : 0ULL) | (g_in_idx ? 2ULL : 0ULL) |
                            (g_out_idx ? 4ULL : 0ULL) | (res_cand ? 8ULL : 0ULL));
            hash_tensor(h, pre_ln_w); hash_tensor(h, pre_ln_b);
            hash_tensor(h, wq); hash_tensor(h, bq);
            hash_tensor(h, wk); hash_tensor(h, bk);
            hash_tensor(h, wv); hash_tensor(h, bv);
            hash_tensor(h, wo); hash_tensor(h, bo);
            hash_tensor(h, out_r.post_ln_w); hash_tensor(h, out_r.post_ln_b);
            hash_tensor(h, out_r.proj_w); hash_tensor(h, out_r.proj_b);
            out_r.structural_hash = h;

            stops.insert(out_r.q_in);
            stops.insert(out_r.k_in);
            stops.insert(out_r.v_in);
            if (mask_t) stops.insert(mask_t);
            if (g_in_idx) stops.insert(g_in_idx);
            if (g_out_idx) stops.insert(g_out_idx);
            if (res_cand) stops.insert(res_cand);
            return true;
        };

        if (root->op == GGML_OP_ADD && root->src[0] && root->src[1]) {
            if (match_body(root->src[0], root->src[1]) || match_body(root->src[1], root->src[0])) {
                return true;
            }
        }
        return match_body(root, nullptr);
    };

    // Pass 1: Scan backwards for all maximal non-overlapping ViT stacks (>= 2 layers)
    size_t vit_count = 0;
    for (int idx = n_nodes - 1; idx >= 8; --idx) {
        if (claimed[static_cast<size_t>(idx)]) continue;
        MatchedVitGraph vit;
        if (!match_vision_vit_graph(cgraph, vit, idx)) continue;
        if (vit.layers.size() < 2u) continue;

        std::unordered_set<const ggml_tensor*> stops;
        stops.insert(vit.input_patches);
        if (vit.layers[0].has_rope && vit.layers[0].rope.pos) {
            stops.insert(vit.layers[0].rope.pos);
        }
        if (vit.layers[0].rope_split_2d && vit.layers[0].rope_pos_y) {
            stops.insert(vit.layers[0].rope_pos_y);
        }
        if (vit.pos_embd_get_rows && vit.pos_embd_ids) {
            stops.insert(vit.pos_embd_ids);
        }
        if (vit.pos_embd_split_2d) {
            if (vit.pos_embd_ids_x) stops.insert(vit.pos_embd_ids_x);
            if (vit.pos_embd_ids_y) stops.insert(vit.pos_embd_ids_y);
        }
        for (const auto& vl : vit.layers) {
            if (vl.kq_mask) stops.insert(vl.kq_mask);
        }
        std::vector<int> owned;
        if (!collect_and_verify(idx, stops, owned)) continue;

        vit.first_node_idx = owned.front();
        vit.last_node_idx = idx;
        for (int oi : owned) claimed[static_cast<size_t>(oi)] = 1u;

        VisionGraphSegment seg;
        seg.kind = VisionGraphSegment::Kind::VitStack;
        seg.first_node_idx = owned.front();
        seg.last_node_idx = idx;
        seg.owned_nodes = std::move(owned);
        seg.vit = std::move(vit);
        out_segments.push_back(std::move(seg));
        ++vit_count;
    }

    // Pass 2: Scan backwards for Cross-Attention Resamplers & Vision MLPs outside ViT stacks
    size_t resampler_count = 0;
    for (int idx = n_nodes - 1; idx >= 0; --idx) {
        if (claimed[static_cast<size_t>(idx)]) continue;

        MatchedVisionResampler res;
        std::unordered_set<const ggml_tensor*> stops;
        if (try_match_resampler(idx, res, stops)) {
            std::vector<int> owned;
            if (collect_and_verify(idx, stops, owned)) {
                res.first_node_idx = owned.front();
                res.last_node_idx = idx;
                for (int oi : owned) claimed[static_cast<size_t>(oi)] = 1u;
                VisionGraphSegment seg;
                seg.kind = VisionGraphSegment::Kind::VisionResampler;
                seg.first_node_idx = owned.front();
                seg.last_node_idx = idx;
                seg.owned_nodes = std::move(owned);
                seg.resampler = std::move(res);
                out_segments.push_back(std::move(seg));
                ++resampler_count;
                continue;
            }
        }

        if (vit_count == 0) continue; // Only fuse standalone MLPs when part of a ViT vision graph

        MatchedVisionMlp mlp;
        if (try_match_mlp(idx, mlp, stops)) {
            std::vector<int> owned;
            if (collect_and_verify(idx, stops, owned)) {
                mlp.first_node_idx = owned.front();
                mlp.last_node_idx = idx;
                for (int oi : owned) claimed[static_cast<size_t>(oi)] = 1u;
                VisionGraphSegment seg;
                seg.kind = VisionGraphSegment::Kind::VisionMlp;
                seg.first_node_idx = owned.front();
                seg.last_node_idx = idx;
                seg.owned_nodes = std::move(owned);
                seg.mlp = std::move(mlp);
                out_segments.push_back(std::move(seg));
                continue;
            }
        }
    }

    if (vit_count == 0 && resampler_count == 0) {
        out_segments.clear();
        return false;
    }

    std::sort(out_segments.begin(), out_segments.end(),
              [](const VisionGraphSegment& a, const VisionGraphSegment& b) {
                  return a.last_node_idx < b.last_node_idx;
              });
    return true;
}

// ============================================================================
// Exact GGML-compatible RoPE cos/sin generator (matches ggml-cpu/ops.cpp)
// ============================================================================

namespace {

inline float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return static_cast<float>(n_dims) *
           std::log(static_cast<float>(n_ctx_orig) / (n_rot * 2.0f * 3.14159265358979323846f)) /
           (2.0f * std::log(base));
}

inline void yarn_corr_dims(int n_dims, int n_ctx_orig, float freq_base,
                           float beta_fast, float beta_slow, bool truncate,
                           float dims[2]) {
    float start = yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base);
    float end = yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base);
    if (truncate) {
        start = std::floor(start);
        end = std::ceil(end);
    }
    dims[0] = std::max(0.0f, start);
    dims[1] = std::min(static_cast<float>(n_dims - 1), end);
}

inline float yarn_ramp(float low, float high, int i0) {
    float y = (static_cast<float>(i0 / 2) - low) / std::max(0.001f, high - low);
    return 1.0f - std::min(1.0f, std::max(0.0f, y));
}

inline void rope_yarn_eval(float theta_extrap, float freq_scale, const float corr_dims[2],
                           int i0, float ext_factor, float mscale,
                           float& cos_out, float& sin_out) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
    }
    cos_out = std::cos(theta) * mscale;
    sin_out = std::sin(theta) * mscale;
}

} // namespace

bool RopeFreqTable::matches(const RopeOpSpec& s, uint32_t hd, const float* ff) const {
    return valid && n_dims == s.n_dims && mode == s.mode && no_trunc == s.no_trunc &&
           n_ctx_orig == s.n_ctx_orig && freq_base == s.freq_base &&
           freq_scale == s.freq_scale && ext_factor == s.ext_factor &&
           attn_factor == s.attn_factor && beta_fast == s.beta_fast &&
           beta_slow == s.beta_slow && head_dim == hd &&
           freq_factors_ptr == static_cast<const void*>(ff) &&
           sections[0] == s.sections[0] && sections[1] == s.sections[1] &&
           sections[2] == s.sections[2] && sections[3] == s.sections[3];
}

void build_rope_freq_table(const RopeOpSpec& spec, const float* freq_factors,
                           uint32_t head_dim, RopeFreqTable& table) {
    table = RopeFreqTable{};
    table.valid = true;
    table.n_dims = spec.n_dims;
    table.mode = spec.mode;
    table.no_trunc = spec.no_trunc;
    table.n_ctx_orig = spec.n_ctx_orig;
    table.freq_base = spec.freq_base;
    table.freq_scale = spec.freq_scale;
    table.ext_factor = spec.ext_factor;
    table.attn_factor = spec.attn_factor;
    table.beta_fast = spec.beta_fast;
    table.beta_slow = spec.beta_slow;
    for (int i = 0; i < 4; ++i) table.sections[i] = spec.sections[i];
    table.head_dim = head_dim;
    table.freq_factors_ptr = static_cast<const void*>(freq_factors);

    const bool is_vision = (spec.mode == GGML_ROPE_TYPE_VISION);
    const bool is_imrope = (spec.mode == GGML_ROPE_TYPE_IMROPE);
    const bool mrope_used = (spec.mode & GGML_ROPE_TYPE_MROPE) != 0;

    const int n_dims = is_vision ? static_cast<int>(head_dim / 2u)
                                 : ((spec.n_dims > 0) ? spec.n_dims : static_cast<int>(head_dim));
    const uint32_t out_pairs = is_vision ? (head_dim / 2u) : static_cast<uint32_t>(n_dims / 2);
    table.out_pairs = out_pairs;
    table.inv_freq.resize(out_pairs);
    table.mrope_axis.assign(out_pairs, 0u);

    const double theta_scale = std::pow(static_cast<double>(spec.freq_base), -2.0 / static_cast<double>(n_dims));
    float corr_dims[2] = {0.0f, 0.0f};
    if (spec.ext_factor != 0.0f && spec.n_ctx_orig > 0) {
        yarn_corr_dims(n_dims, spec.n_ctx_orig, spec.freq_base,
                       spec.beta_fast, spec.beta_slow, spec.no_trunc == 0, corr_dims);
    }
    table.eff_mscale = spec.attn_factor;
    if (spec.ext_factor != 0.0f) {
        table.eff_mscale *= 1.0f + 0.1f * std::log(1.0f / spec.freq_scale);
    }

    const int sect_dims = spec.sections[0] + spec.sections[1] + spec.sections[2] + spec.sections[3];
    const int sec_w = spec.sections[0] + spec.sections[1];
    const int sec_e = sec_w + spec.sections[2];

    double pow_val[4] = {1.0, 1.0, 1.0, 1.0};
    for (uint32_t i = 0; i < out_pairs; ++i) {
        const float ff = freq_factors ? freq_factors[i] : 1.0f;
        uint8_t axis = 0;
        if (mrope_used) {
            const int sector = (sect_dims > 0) ? (static_cast<int>(i) % sect_dims) : 0;
            if (is_vision) {
                if (sector == 0) pow_val[0] = 1.0;
                else if (sector == spec.sections[0]) pow_val[1] = 1.0;
                else if (sector == sec_w) pow_val[2] = 1.0;
                else if (sector == sec_e) pow_val[3] = 1.0;
            }
            if (is_imrope) {
                if (sector % 3 == 1 && sector < 3 * spec.sections[1]) axis = 1;
                else if (sector % 3 == 2 && sector < 3 * spec.sections[2]) axis = 2;
                else if (sector % 3 == 0 && sector < 3 * spec.sections[0]) axis = 0;
                else axis = 3;
            } else {
                if (sector >= spec.sections[0] && sector < sec_w) axis = 1;
                else if (sector >= sec_w && sector < sec_e) axis = 2;
                else if (sector >= sec_e) axis = 3;
                else axis = 0;
            }
        }
        table.mrope_axis[i] = axis;
        float base_f = static_cast<float>(pow_val[axis]) / ff;
        float eff_f = spec.freq_scale * base_f;
        if (spec.ext_factor != 0.0f) {
            float ramp_mix = yarn_ramp(corr_dims[0], corr_dims[1], static_cast<int>(2u * i)) * spec.ext_factor;
            eff_f = eff_f * (1.0f - ramp_mix) + base_f * ramp_mix;
        }
        table.inv_freq[i] = eff_f;
        for (int a = 0; a < 4; ++a) pow_val[a] *= theta_scale;
    }
}

void compute_ggml_rope_cos_sin_fast(const RopeFreqTable& table,
                                    const int32_t* pos_data,
                                    uint32_t M,
                                    float* out_cos,
                                    float* out_sin) {
    const bool mrope_used = (table.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const uint32_t P = table.out_pairs;
    const float ms = table.eff_mscale;
    const bool unit_ms = (ms == 1.0f);
    const float* invf = table.inv_freq.data();

    if (!mrope_used) {
        for (uint32_t m = 0; m < M; ++m) {
            const float pos = static_cast<float>(pos_data[m]);
            float* c_row = out_cos + static_cast<size_t>(m) * P;
            float* s_row = out_sin + static_cast<size_t>(m) * P;
            if (unit_ms) {
                for (uint32_t i = 0; i < P; ++i) {
                    const float th = pos * invf[i];
                    c_row[i] = std::cos(th);
                    s_row[i] = std::sin(th);
                }
            } else {
                for (uint32_t i = 0; i < P; ++i) {
                    const float th = pos * invf[i];
                    c_row[i] = std::cos(th) * ms;
                    s_row[i] = std::sin(th) * ms;
                }
            }
        }
    } else {
        const uint8_t* axes = table.mrope_axis.data();
        for (uint32_t m = 0; m < M; ++m) {
            const float p4[4] = {
                static_cast<float>(pos_data[m]),
                static_cast<float>(pos_data[m + M]),
                static_cast<float>(pos_data[m + 2u * M]),
                static_cast<float>(pos_data[m + 3u * M]),
            };
            float* c_row = out_cos + static_cast<size_t>(m) * P;
            float* s_row = out_sin + static_cast<size_t>(m) * P;
            if (unit_ms) {
                for (uint32_t i = 0; i < P; ++i) {
                    const float th = p4[axes[i]] * invf[i];
                    c_row[i] = std::cos(th);
                    s_row[i] = std::sin(th);
                }
            } else {
                for (uint32_t i = 0; i < P; ++i) {
                    const float th = p4[axes[i]] * invf[i];
                    c_row[i] = std::cos(th) * ms;
                    s_row[i] = std::sin(th) * ms;
                }
            }
        }
    }
}

void compute_ggml_rope_cos_sin(const RopeOpSpec& spec,
                               const int32_t* pos_data,
                               const float* freq_factors,
                               uint32_t M,
                               uint32_t head_dim,
                               float* out_cos,
                               float* out_sin) {
    const bool is_vision = (spec.mode == GGML_ROPE_TYPE_VISION);
    const bool is_imrope = (spec.mode == GGML_ROPE_TYPE_IMROPE);
    const bool mrope_used = (spec.mode & GGML_ROPE_TYPE_MROPE) != 0;

    const int n_dims = is_vision ? static_cast<int>(head_dim / 2u)
                                 : ((spec.n_dims > 0) ? spec.n_dims : static_cast<int>(head_dim));
    const uint32_t out_pairs = is_vision ? (head_dim / 2u) : static_cast<uint32_t>(n_dims / 2);

    const float theta_scale = std::pow(spec.freq_base, -2.0f / static_cast<float>(n_dims));
    float corr_dims[2] = {0.0f, 0.0f};
    if (spec.ext_factor != 0.0f && spec.n_ctx_orig > 0) {
        yarn_corr_dims(n_dims, spec.n_ctx_orig, spec.freq_base,
                       spec.beta_fast, spec.beta_slow, spec.no_trunc == 0, corr_dims);
    }

    for (uint32_t m = 0; m < M; ++m) {
        float* c_row = out_cos + static_cast<size_t>(m) * out_pairs;
        float* s_row = out_sin + static_cast<size_t>(m) * out_pairs;

        if (!mrope_used) {
            float theta_base = static_cast<float>(pos_data[m]);
            float theta = theta_base;
            for (uint32_t i = 0; i < out_pairs; ++i) {
                float ff = freq_factors ? freq_factors[i] : 1.0f;
                rope_yarn_eval(theta / ff, spec.freq_scale, corr_dims,
                               static_cast<int>(2u * i), spec.ext_factor, spec.attn_factor,
                               c_row[i], s_row[i]);
                theta *= theta_scale;
            }
        } else {
            const float theta_base_t = static_cast<float>(pos_data[m]);
            const float theta_base_h = static_cast<float>(pos_data[m + M]);
            const float theta_base_w = static_cast<float>(pos_data[m + 2u * M]);
            const float theta_base_e = static_cast<float>(pos_data[m + 3u * M]);

            float theta_t = theta_base_t;
            float theta_h = theta_base_h;
            float theta_w = theta_base_w;
            float theta_e = theta_base_e;

            const int sect_dims = spec.sections[0] + spec.sections[1] + spec.sections[2] + spec.sections[3];
            const int sec_w = spec.sections[0] + spec.sections[1];
            const int sec_e = sec_w + spec.sections[2];

            for (uint32_t i = 0; i < out_pairs; ++i) {
                const float ff = freq_factors ? freq_factors[i] : 1.0f;
                const int sector = (sect_dims > 0) ? (static_cast<int>(i) % sect_dims) : 0;

                if (is_vision) {
                    if (sector == 0) theta_t = theta_base_t;
                    else if (sector == spec.sections[0]) theta_h = theta_base_h;
                    else if (sector == sec_w) theta_w = theta_base_w;
                    else if (sector == sec_e) theta_e = theta_base_e;
                }

                float theta = theta_t;
                if (is_imrope) {
                    if (sector % 3 == 1 && sector < 3 * spec.sections[1]) {
                        theta = theta_h;
                    } else if (sector % 3 == 2 && sector < 3 * spec.sections[2]) {
                        theta = theta_w;
                    } else if (sector % 3 == 0 && sector < 3 * spec.sections[0]) {
                        theta = theta_t;
                    } else {
                        theta = theta_e;
                    }
                } else {
                    if (sector >= spec.sections[0] && sector < sec_w) {
                        theta = theta_h;
                    } else if (sector >= sec_w && sector < sec_e) {
                        theta = theta_w;
                    } else if (sector >= sec_e) {
                        theta = theta_e;
                    }
                }

                rope_yarn_eval(theta / ff, spec.freq_scale, corr_dims,
                               static_cast<int>(2u * i), spec.ext_factor, spec.attn_factor,
                               c_row[i], s_row[i]);

                theta_t *= theta_scale;
                theta_h *= theta_scale;
                theta_w *= theta_scale;
                theta_e *= theta_scale;
            }
        }
    }
}

// ============================================================================
// Pure-DAG Audio / Encoder-Decoder & Bidirectional Transformer Encoder Matchers
// Supports 1D Conv Stem, Audio Encoder, Cross-KV, Enc-Dec Decoder, and
// Bidirectional Encoders (Post-Norm / Pre-Norm / 4-Norm Sandwich, non-causal 2D mask,
// LayerNorm / RMSNorm, abs pos_embd / RoPE / dual-RoPE SWA, Plain MLP / GLU / Split-GLU,
// CLS / LAST / MEAN / RANK / L2Norm).
// ============================================================================

namespace {

bool is_audio_encdec_weight_type(ggml_type tp) {
    return is_supported_mm_weight_type(tp) || tp == GGML_TYPE_Q5_0;
}

bool match_linear_audio(const ggml_tensor* node,
                        const ggml_tensor*& out_w,
                        const ggml_tensor*& out_b,
                        const ggml_tensor*& out_x) {
    if (!node) return false;
    const ggml_tensor* mm = node;
    out_b = nullptr;
    if (node->op == GGML_OP_ADD) {
        if (node->src[0] && node->src[0]->op == GGML_OP_MUL_MAT && is_leaf_weight(node->src[1])) {
            mm = node->src[0];
            out_b = node->src[1];
        } else if (node->src[1] && node->src[1]->op == GGML_OP_MUL_MAT && is_leaf_weight(node->src[0])) {
            mm = node->src[1];
            out_b = node->src[0];
        } else {
            return false;
        }
    }
    if (!mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1]) return false;
    if (!is_leaf_weight(mm->src[0])) return false;
    if (!is_audio_encdec_weight_type(mm->src[0]->type)) return false;
    if (out_b && out_b->type != GGML_TYPE_F32) return false;
    out_w = mm->src[0];
    out_x = mm->src[1];
    return true;
}

const ggml_tensor* match_optional_scale(const ggml_tensor* node, float& out_scale) {
    out_scale = 1.0f;
    if (node && node->op == GGML_OP_SCALE && node->src[0]) {
        out_scale = op_param_f32(node, 0);
        return node->src[0];
    }
    return node;
}

bool match_gelu_unary(const ggml_tensor* node, const ggml_tensor*& out_x, bool& out_erf) {
    if (!node || node->op != GGML_OP_UNARY || !node->src[0]) return false;
    const auto uop = ggml_get_unary_op(node);
    if (uop == GGML_UNARY_OP_GELU) {
        out_x = node->src[0];
        out_erf = false;
        return true;
    }
    if (uop == GGML_UNARY_OP_GELU_ERF) {
        out_x = node->src[0];
        out_erf = true;
        return true;
    }
    return false;
}

bool match_any_norm(const ggml_tensor* node,
                    BidirNormKind& out_kind,
                    const ggml_tensor*& out_x,
                    const ggml_tensor*& out_w,
                    const ggml_tensor*& out_b,
                    float& out_eps) {
    out_kind = BidirNormKind::None;
    out_x = nullptr;
    out_w = nullptr;
    out_b = nullptr;
    out_eps = 1e-6f;
    if (!node) return false;
    const ggml_tensor* u = unwrap_single_view(node);
    if (!u) return false;

    if (match_layernorm_affine(u, out_x, out_w, out_b, out_eps)) {
        out_kind = BidirNormKind::LayerNorm;
        return true;
    }
    if (match_rmsnorm_mul(u, out_x, out_w, out_eps)) {
        out_kind = BidirNormKind::RmsNorm;
        return true;
    }
    if (u->op == GGML_OP_RMS_NORM && u->src[0]) {
        out_kind = BidirNormKind::RmsNorm;
        out_x = u->src[0];
        out_w = nullptr;
        out_b = nullptr;
        out_eps = op_param_f32(u, 0);
        return true;
    }
    return false;
}

bool match_conv1d_stage(const ggml_tensor* node,
                        MatchedConv1dStage& st,
                        const ggml_tensor*& out_prev) {
    if (!node) return false;
    st = MatchedConv1dStage{};
    st.stage_out = node;

    const ggml_tensor* cur = node;
    const ggml_tensor* gelu_in = nullptr;
    if (match_gelu_unary(cur, gelu_in, st.gelu_erf)) {
        st.has_gelu = true;
        cur = gelu_in;
    }

    if (cur && cur->op == GGML_OP_ADD) {
        if (cur->src[0] && is_leaf_weight(cur->src[1]) && cur->src[1]->type == GGML_TYPE_F32) {
            st.bias = cur->src[1];
            cur = cur->src[0];
        } else if (cur->src[1] && is_leaf_weight(cur->src[0]) && cur->src[0]->type == GGML_TYPE_F32) {
            st.bias = cur->src[0];
            cur = cur->src[1];
        } else {
            return false;
        }
    }

    // ggml_conv_1d ends with: CONT(PERMUTE(RESHAPE_3D(MUL_MAT(RESHAPE_2D(IM2COL), RESHAPE_2D(w)))))
    const ggml_tensor* mm = strip_views(cur, /*strip_cont=*/true);
    if (!mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1]) return false;

    const ggml_tensor* im2col = strip_views(mm->src[0], /*strip_cont=*/false);
    const ggml_tensor* w_rhs = strip_views(mm->src[1], /*strip_cont=*/false);
    if (!im2col || im2col->op != GGML_OP_IM2COL || !im2col->src[0] || !im2col->src[1]) return false;
    if (op_param_i32(im2col, 6) != 0) return false; // Must be 1D (is_2D == 0)

    const ggml_tensor* w = im2col->src[0];
    if (!is_leaf_weight(w) || w != w_rhs) return false;
    if (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_BF16) {
        return false;
    }
    if (w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[2] <= 0 || w->ne[3] != 1) return false;

    const ggml_tensor* x = im2col->src[1];
    if (!x || x->type != GGML_TYPE_F32 || x->ne[0] <= 0 || x->ne[1] != w->ne[1] || x->ne[2] != 1) {
        return false;
    }

    const int32_t s0 = op_param_i32(im2col, 0);
    const int32_t p0 = op_param_i32(im2col, 2);
    const int32_t d0 = op_param_i32(im2col, 4);
    if (s0 <= 0 || p0 < 0 || d0 <= 0) return false;

    st.weight = w;
    st.kernel_size = static_cast<uint32_t>(w->ne[0]);
    st.in_channels = static_cast<uint32_t>(w->ne[1]);
    st.out_channels = static_cast<uint32_t>(w->ne[2]);
    st.in_len = static_cast<uint32_t>(x->ne[0]);
    st.stride = static_cast<uint32_t>(s0);
    st.padding = static_cast<uint32_t>(p0);
    st.dilation = static_cast<uint32_t>(d0);
    st.out_len = static_cast<uint32_t>(cur->ne[0]);
    if (cur->ne[1] != w->ne[2]) return false;
    if (st.bias && static_cast<uint64_t>(ggml_nelements(st.bias)) != st.out_channels) return false;

    out_prev = x;
    return true;
}

bool is_bidir_weight_supported(const ggml_tensor* w) {
    if (!w || !is_leaf_weight(w)) return false;
    if (is_quantized_mm_weight(w)) return true;
    return (w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32) &&
           ggml_is_matrix(w) && ggml_is_contiguous(w);
}

bool match_bidir_ffn(const ggml_tensor* ffn_node,
                     const ggml_tensor* expected_inp,
                     MatchedBidirLayer& layer) {
    const ggml_tensor *wd = nullptr, *bd = nullptr, *xd = nullptr;
    if (!match_linear(unwrap_single_view(ffn_node), wd, bd, xd)) return false;
    if (!is_bidir_weight_supported(wd)) return false;
    const ggml_tensor* act = unwrap_single_view(xd);
    if (!act) return false;

    // 1. Plain MLP: UNARY(GELU / GELU_ERF / RELU / SILU)(linear(up, up_b, expected_inp))
    if (act->op == GGML_OP_UNARY && act->src[0]) {
        const auto uop = ggml_get_unary_op(act);
        UnaryActKind ukind = UnaryActKind::GeluTanh;
        if (uop == GGML_UNARY_OP_GELU) ukind = UnaryActKind::GeluTanh;
        else if (uop == GGML_UNARY_OP_GELU_ERF) ukind = UnaryActKind::GeluErf;
        else if (uop == GGML_UNARY_OP_SILU) ukind = UnaryActKind::Silu;
        else if (uop == GGML_UNARY_OP_RELU) ukind = UnaryActKind::Relu;
        else return false;

        const ggml_tensor *wu = nullptr, *bu = nullptr, *xu = nullptr;
        if (!match_linear(unwrap_single_view(act->src[0]), wu, bu, xu)) return false;
        if (!is_bidir_weight_supported(wu)) return false;
        if (unwrap_single_view(xu) != unwrap_single_view(expected_inp)) return false;
        if (wu->ne[1] != wd->ne[0]) return false;

        layer.ffn_kind = BidirFfnKind::PlainMlp;
        layer.plain_act = ukind;
        layer.ffn_up_w = wu;
        layer.ffn_up_b = bu;
        layer.ffn_down_w = wd;
        layer.ffn_down_b = bd;
        layer.ffn_size = static_cast<uint32_t>(wu->ne[1]);
        return true;
    }

    // 2. Unary Split-GLU: GGML_OP_GLU(linear(up_2x, up_b, expected_inp), nullptr)
    if (act->op == GGML_OP_GLU && act->src[0] && act->src[1] == nullptr) {
        const auto gop = ggml_get_glu_op(act);
        GluAct ga = GluAct::Silu;
        if (gop == GGML_GLU_OP_SWIGLU) ga = GluAct::Silu;
        else if (gop == GGML_GLU_OP_GEGLU) ga = GluAct::GeluTanh;
        else if (gop == GGML_GLU_OP_GEGLU_ERF) ga = GluAct::GeluErf;
        else return false;

        const ggml_tensor *wu = nullptr, *bu = nullptr, *xu = nullptr;
        if (!match_linear(unwrap_single_view(act->src[0]), wu, bu, xu)) return false;
        if (!is_bidir_weight_supported(wu)) return false;
        if (unwrap_single_view(xu) != unwrap_single_view(expected_inp)) return false;
        if ((wu->ne[1] % 2) != 0 || wu->ne[1] / 2 != wd->ne[0]) return false;

        layer.ffn_kind = BidirFfnKind::SplitGlu;
        layer.glu_act = ga;
        layer.split_glu_swapped = (op_param_i32(act, 1) != 0);
        layer.ffn_up_w = wu;
        layer.ffn_up_b = bu;
        layer.ffn_down_w = wd;
        layer.ffn_down_b = bd;
        layer.ffn_size = static_cast<uint32_t>(wu->ne[1] / 2);
        return true;
    }

    // 3. Separate GLU: GGML_OP_GLU(gate, up) OR MUL(UNARY(gate), up)
    const ggml_tensor* gate_n = nullptr;
    const ggml_tensor* up_n = nullptr;
    GluAct ga = GluAct::Silu;
    if (act->op == GGML_OP_GLU && act->src[0] && act->src[1]) {
        const auto gop = ggml_get_glu_op(act);
        if (gop == GGML_GLU_OP_SWIGLU) ga = GluAct::Silu;
        else if (gop == GGML_GLU_OP_GEGLU) ga = GluAct::GeluTanh;
        else if (gop == GGML_GLU_OP_GEGLU_ERF) ga = GluAct::GeluErf;
        else return false;
        const int32_t swapped = op_param_i32(act, 1);
        gate_n = swapped ? act->src[1] : act->src[0];
        up_n = swapped ? act->src[0] : act->src[1];
    } else if (act->op == GGML_OP_MUL && act->src[0] && act->src[1]) {
        auto match_u = [&](const ggml_tensor* u, GluAct& out_a) -> bool {
            if (!u || u->op != GGML_OP_UNARY || !u->src[0]) return false;
            const auto uop = ggml_get_unary_op(u);
            if (uop == GGML_UNARY_OP_SILU) { out_a = GluAct::Silu; return true; }
            if (uop == GGML_UNARY_OP_GELU) { out_a = GluAct::GeluTanh; return true; }
            if (uop == GGML_UNARY_OP_GELU_ERF) { out_a = GluAct::GeluErf; return true; }
            return false;
        };
        if (match_u(unwrap_single_view(act->src[0]), ga)) {
            gate_n = unwrap_single_view(act->src[0])->src[0];
            up_n = act->src[1];
        } else if (match_u(unwrap_single_view(act->src[1]), ga)) {
            gate_n = unwrap_single_view(act->src[1])->src[0];
            up_n = act->src[0];
        } else {
            return false;
        }
    } else {
        return false;
    }

    const ggml_tensor *wg = nullptr, *bg = nullptr, *xg = nullptr;
    const ggml_tensor *wu = nullptr, *bu = nullptr, *xu = nullptr;
    if (!match_linear(unwrap_single_view(gate_n), wg, bg, xg)) return false;
    if (!match_linear(unwrap_single_view(up_n), wu, bu, xu)) return false;
    if (!is_bidir_weight_supported(wg) || !is_bidir_weight_supported(wu)) return false;
    if (unwrap_single_view(xg) != unwrap_single_view(expected_inp) ||
        unwrap_single_view(xu) != unwrap_single_view(expected_inp)) return false;
    if (wg->ne[1] != wu->ne[1] || wg->ne[1] != wd->ne[0]) return false;

    layer.ffn_kind = BidirFfnKind::Glu;
    layer.glu_act = ga;
    layer.ffn_gate_w = wg;
    layer.ffn_gate_b = bg;
    layer.ffn_up_w = wu;
    layer.ffn_up_b = bu;
    layer.ffn_down_w = wd;
    layer.ffn_down_b = bd;
    layer.ffn_size = static_cast<uint32_t>(wg->ne[1]);
    return true;
}

const ggml_tensor* unwrap_bidir_kv_pad_cast(const ggml_tensor* t) {
    while (t != nullptr) {
        if (t->op == GGML_OP_CPY || t->op == GGML_OP_CONT || t->op == GGML_OP_PAD ||
            t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
            t = t->src[0] ? t->src[0] : t->view_src;
            continue;
        }
        break;
    }
    return t;
}

bool match_bidir_attention(const ggml_tensor* attn_node,
                           const ggml_tensor* expected_inp,
                           MatchedBidirLayer& layer) {
    // 1. Output projection: MUL_MAT(wo, kqv_out) (+ optional wo_b)
    const ggml_tensor *wo = nullptr, *wo_b = nullptr, *pre_o = nullptr;
    if (!match_linear(unwrap_single_view(attn_node), wo, wo_b, pre_o)) return false;
    if (!is_bidir_weight_supported(wo)) return false;
    layer.wo = wo;
    layer.wo_b = wo_b;

    const ggml_tensor* attn_op = strip_views(pre_o, /*strip_cont=*/true);
    if (!attn_op) return false;

    const ggml_tensor* q_src = nullptr;
    const ggml_tensor* k_src = nullptr;
    const ggml_tensor* v_src = nullptr;
    const ggml_tensor* kq_mask = nullptr;
    float attn_scale = 0.0f;

    if (attn_op->op == GGML_OP_FLASH_ATTN_EXT) {
        if (attn_op->src[4] != nullptr || attn_op->src[5] != nullptr) return false;
        const float max_bias = op_param_f32(attn_op, 1);
        const float softcap = op_param_f32(attn_op, 2);
        if (max_bias != 0.0f || softcap != 0.0f) return false;
        attn_scale = op_param_f32(attn_op, 0);
        q_src = attn_op->src[0];
        k_src = attn_op->src[1];
        v_src = attn_op->src[2];
        kq_mask = attn_op->src[3];
    } else if (attn_op->op == GGML_OP_MUL_MAT && attn_op->src[0] && attn_op->src[1]) {
        // Non-FA path: MUL_MAT(v_t, SOFT_MAX(MUL_MAT(k, q), kq_mask, scale))
        v_src = attn_op->src[0];
        const ggml_tensor* sm = unwrap_single_view(attn_op->src[1]);
        if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0]) return false;
        const float max_bias = op_param_f32(sm, 1);
        if (max_bias != 0.0f) return false;
        attn_scale = op_param_f32(sm, 0);
        kq_mask = sm->src[1];
        const ggml_tensor* kq = unwrap_single_view(sm->src[0]);
        if (!kq || kq->op != GGML_OP_MUL_MAT || !kq->src[0] || !kq->src[1]) return false;
        k_src = kq->src[0];
        q_src = kq->src[1];
    } else {
        return false;
    }

    if (!q_src || !k_src || !v_src || !kq_mask) return false;
    // Reject KV-cache graphs (persistent K/V buffers are GGML_OP_NONE leaves, whereas no-cache K/V come from PAD/linear)
    const ggml_tensor* k_unwrapped = unwrap_bidir_kv_pad_cast(k_src);
    const ggml_tensor* v_unwrapped = unwrap_bidir_kv_pad_cast(v_src);
    if (!k_unwrapped || !v_unwrapped ||
        k_unwrapped->op == GGML_OP_NONE || v_unwrapped->op == GGML_OP_NONE) {
        return false;
    }

    // Extract head_dim, n_heads, n_kv_heads from Q/K before permute
    // q_src after permute(0,2,1,3) has shape [head_dim, S, n_heads, 1]
    const uint32_t head_dim = static_cast<uint32_t>(q_src->ne[0]);
    const uint32_t n_heads = static_cast<uint32_t>(q_src->ne[2]);
    const uint32_t n_kv_heads = static_cast<uint32_t>(k_src->ne[2]);
    if (head_dim == 0 || (head_dim % 16u) != 0 || n_heads == 0 || n_kv_heads == 0 ||
        (n_heads % n_kv_heads) != 0) {
        return false;
    }

    // Optional Q scale before FA (e.g. Qcur = ggml_scale(Qcur, f_attention_scale))
    const ggml_tensor* q_cur = unwrap_bidir_kv_pad_cast(q_src);
    if (q_cur && q_cur->op == GGML_OP_SCALE && q_cur->src[0] && op_param_f32(q_cur, 1) == 0.0f) {
        attn_scale *= op_param_f32(q_cur, 0);
        q_cur = unwrap_bidir_kv_pad_cast(q_cur->src[0]);
    }
    const ggml_tensor* k_cur = k_unwrapped;
    const ggml_tensor* v_cur = v_unwrapped;

    // Optional RoPE on Q and K
    if (q_cur && q_cur->op == GGML_OP_ROPE && k_cur && k_cur->op == GGML_OP_ROPE) {
        if (op_param_i32(q_cur, 15) != 0) return false;
        layer.has_rope = true;
        parse_rope_params(q_cur, layer.rope);
        q_cur = unwrap_bidir_kv_pad_cast(q_cur->src[0]);
        k_cur = unwrap_bidir_kv_pad_cast(k_cur->src[0]);
    } else if ((q_cur && q_cur->op == GGML_OP_ROPE) != (k_cur && k_cur->op == GGML_OP_ROPE)) {
        return false;
    }

    // Optional QK-Norm (RMSNorm or LayerNorm)
    {
        BidirNormKind qnk = BidirNormKind::None, knk = BidirNormKind::None;
        const ggml_tensor *qx = nullptr, *qw = nullptr, *qb = nullptr;
        const ggml_tensor *kx = nullptr, *kw = nullptr, *kb = nullptr;
        float qeps = 1e-6f, keps = 1e-6f;
        const bool hq = match_any_norm(q_cur, qnk, qx, qw, qb, qeps);
        const bool hk = match_any_norm(k_cur, knk, kx, kw, kb, keps);
        if (hq != hk) return false;
        if (hq) {
            if (qnk != knk || qw == nullptr || kw == nullptr) return false;
            if (static_cast<uint32_t>(qw->ne[0]) != head_dim ||
                static_cast<uint32_t>(kw->ne[0]) != head_dim) {
                return false; // Only per-head QK-Norm here
            }
            layer.qk_norm_kind = qnk;
            layer.q_norm_w = qw;
            layer.q_norm_b = qb;
            layer.k_norm_w = kw;
            layer.k_norm_b = kb;
            layer.qk_norm_eps = qeps;
            q_cur = unwrap_bidir_kv_pad_cast(qx);
            k_cur = unwrap_bidir_kv_pad_cast(kx);
        }
    }

    // Optional unweighted V-RMSNorm
    if (v_cur && v_cur->op == GGML_OP_RMS_NORM && v_cur->src[0]) {
        layer.has_v_norm = true;
        layer.v_norm_eps = op_param_f32(v_cur, 0);
        v_cur = unwrap_bidir_kv_pad_cast(v_cur->src[0]);
    }

    // Match fused wqkv(+b) OR separate wq/wk/wv(+b)
    const ggml_tensor *wq = nullptr, *wqb = nullptr, *xq = nullptr;
    const ggml_tensor *wk = nullptr, *wkb = nullptr, *xk = nullptr;
    const ggml_tensor *wv = nullptr, *wvb = nullptr, *xv = nullptr;
    if (!match_linear(q_cur, wq, wqb, xq) ||
        !match_linear(k_cur, wk, wkb, xk) ||
        !match_linear(v_cur, wv, wvb, xv)) {
        return false;
    }
    if (!is_bidir_weight_supported(wq) || !is_bidir_weight_supported(wk) || !is_bidir_weight_supported(wv)) {
        return false;
    }
    if (unwrap_single_view(xq) != unwrap_single_view(expected_inp) ||
        unwrap_single_view(xk) != unwrap_single_view(expected_inp) ||
        unwrap_single_view(xv) != unwrap_single_view(expected_inp)) {
        return false;
    }

    const uint32_t q_dim = n_heads * head_dim;
    const uint32_t kv_dim = n_kv_heads * head_dim;
    if (wq == wk && wk == wv) {
        if (static_cast<uint32_t>(wq->ne[1]) != q_dim + 2u * kv_dim) return false;
        layer.wqkv = wq;
        layer.wqkv_b = wqb;
    } else {
        if (static_cast<uint32_t>(wq->ne[1]) != q_dim ||
            static_cast<uint32_t>(wk->ne[1]) != kv_dim ||
            static_cast<uint32_t>(wv->ne[1]) != kv_dim) {
            return false;
        }
        layer.wq = wq; layer.wq_b = wqb;
        layer.wk = wk; layer.wk_b = wkb;
        layer.wv = wv; layer.wv_b = wvb;
    }

    layer.kq_mask = kq_mask;
    layer.attn_scale = attn_scale;
    layer.n_heads = n_heads;
    layer.n_kv_heads = n_kv_heads;
    layer.head_dim = head_dim;
    return true;
}

bool match_unary_op(const ggml_tensor* node, ggml_unary_op expected, const ggml_tensor*& out_x) {
    if (!node || node->op != GGML_OP_UNARY || !node->src[0]) return false;
    if (ggml_get_unary_op(node) != expected) return false;
    out_x = node->src[0];
    return true;
}

bool match_conv2d_raw(const ggml_tensor* node,
                      const ggml_tensor*& out_w,
                      const ggml_tensor*& out_x,
                      uint32_t& out_sw, uint32_t& out_sh,
                      uint32_t& out_pw, uint32_t& out_ph,
                      uint32_t& out_dw, uint32_t& out_dh) {
    if (!node) return false;
    // ggml_conv_2d ends with: CONT(PERMUTE(0,1,3,2, RESHAPE_4D(MUL_MAT(RESHAPE_2D(IM2COL), RESHAPE_2D(w)))))
    const ggml_tensor* mm = strip_views(node, /*strip_cont=*/true);
    if (!mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1]) return false;

    const ggml_tensor* im2col = strip_views(mm->src[0], /*strip_cont=*/false);
    const ggml_tensor* w_rhs = strip_views(mm->src[1], /*strip_cont=*/false);
    if (!im2col || im2col->op != GGML_OP_IM2COL || !im2col->src[0] || !im2col->src[1]) return false;
    if (op_param_i32(im2col, 6) != 1) return false; // Must be 2D (is_2D == 1)

    const ggml_tensor* w = im2col->src[0];
    if (!is_leaf_weight(w) || w != w_rhs) return false;
    if (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_BF16) return false;
    if (w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[2] <= 0 || w->ne[3] <= 0) return false;

    const ggml_tensor* x = im2col->src[1];
    if (!x || x->type != GGML_TYPE_F32 || x->ne[0] <= 0 || x->ne[1] <= 0 ||
        x->ne[2] != w->ne[2] || x->ne[3] <= 0) {
        return false;
    }

    const int32_t s0 = op_param_i32(im2col, 0);
    const int32_t s1 = op_param_i32(im2col, 1);
    const int32_t p0 = op_param_i32(im2col, 2);
    const int32_t p1 = op_param_i32(im2col, 3);
    const int32_t d0 = op_param_i32(im2col, 4);
    const int32_t d1 = op_param_i32(im2col, 5);
    if (s0 <= 0 || s1 <= 0 || p0 < 0 || p1 < 0 || d0 <= 0 || d1 <= 0) return false;

    if (node->ne[2] != w->ne[3] || node->ne[3] != x->ne[3]) return false;

    out_w = w;
    out_x = x;
    out_sw = static_cast<uint32_t>(s0);
    out_sh = static_cast<uint32_t>(s1);
    out_pw = static_cast<uint32_t>(p0);
    out_ph = static_cast<uint32_t>(p1);
    out_dw = static_cast<uint32_t>(d0);
    out_dh = static_cast<uint32_t>(d1);
    return true;
}

bool match_conv2d_stem_stage(const ggml_tensor* node,
                             MatchedConv2dStemStage& st,
                             const ggml_tensor*& out_prev) {
    if (!node) return false;
    st = MatchedConv2dStemStage{};
    const ggml_tensor* cur = node;

    const ggml_tensor* gelu_in = nullptr;
    if (match_gelu_unary(cur, gelu_in, st.gelu_erf)) {
        st.has_gelu = true;
        cur = gelu_in;
    }

    if (cur && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        const ggml_tensor* b0 = strip_views(cur->src[0], /*strip_cont=*/false);
        const ggml_tensor* b1 = strip_views(cur->src[1], /*strip_cont=*/false);
        if (is_leaf_weight(b1) && b1->type == GGML_TYPE_F32) {
            st.bias = b1;
            cur = cur->src[0];
        } else if (is_leaf_weight(b0) && b0->type == GGML_TYPE_F32) {
            st.bias = b0;
            cur = cur->src[1];
        } else {
            return false;
        }
    }

    const ggml_tensor* w = nullptr;
    const ggml_tensor* x = nullptr;
    if (!match_conv2d_raw(cur, w, x, st.stride_w, st.stride_h, st.pad_w, st.pad_h, st.dil_w, st.dil_h)) {
        return false;
    }
    st.weight = w;
    st.kw = static_cast<uint32_t>(w->ne[0]);
    st.kh = static_cast<uint32_t>(w->ne[1]);
    st.in_channels = static_cast<uint32_t>(w->ne[2]);
    st.out_channels = static_cast<uint32_t>(w->ne[3]);
    st.in_w = static_cast<uint32_t>(x->ne[0]);
    st.in_h = static_cast<uint32_t>(x->ne[1]);
    st.out_w = static_cast<uint32_t>(cur->ne[0]);
    st.out_h = static_cast<uint32_t>(cur->ne[1]);
    if (st.bias && static_cast<uint64_t>(ggml_nelements(st.bias)) != st.out_channels) return false;
    out_prev = x;
    return true;
}

// Match frozen BatchNorm (1D [C, T] or 2D [W, H, C, 1]):
//   Affine:     ADD(MUL(x, a), SUB(b, MUL(mean, a))), where a = DIV(w, SQRT(SCALE_BIAS(var, 1.0, eps)))
//   Non-affine: DIV(SUB(x, mean), SQRT(SCALE_BIAS(var, 1.0, eps)))
bool match_frozen_bn(const ggml_tensor* node,
                     MatchedFrozenBn& out_bn,
                     const ggml_tensor*& out_x) {
    out_bn = MatchedFrozenBn{};
    out_x = nullptr;
    if (!node) return false;

    auto match_sd = [](const ggml_tensor* sd, const ggml_tensor*& var_leaf, float& eps) -> bool {
        if (!sd || sd->op != GGML_OP_SQRT || !sd->src[0]) return false;
        const ggml_tensor* sb = sd->src[0];
        if (!sb || sb->op != GGML_OP_SCALE || !sb->src[0]) return false;
        const float s = op_param_f32(sb, 0);
        const float b = op_param_f32(sb, 1);
        if (std::fabs(s - 1.0f) > 1e-6f || !(b > 0.0f && b < 1.0f)) return false;
        const ggml_tensor* v = strip_views(sb->src[0], /*strip_cont=*/false);
        if (!is_leaf_weight(v) || v->type != GGML_TYPE_F32) return false;
        var_leaf = v;
        eps = b;
        return true;
    };

    // Non-affine: DIV(SUB(x, mean), sd)
    if (node->op == GGML_OP_DIV && node->src[0] && node->src[1]) {
        const ggml_tensor* sub = node->src[0];
        if (!sub || sub->op != GGML_OP_SUB || !sub->src[0] || !sub->src[1]) return false;
        const ggml_tensor* mean_leaf = strip_views(sub->src[1], /*strip_cont=*/false);
        const ggml_tensor* var_leaf = nullptr;
        float eps = 1e-5f;
        if (!is_leaf_weight(mean_leaf) || mean_leaf->type != GGML_TYPE_F32) return false;
        if (!match_sd(node->src[1], var_leaf, eps)) return false;
        if (ggml_nelements(mean_leaf) != ggml_nelements(var_leaf)) return false;
        out_bn.mean = mean_leaf;
        out_bn.var = var_leaf;
        out_bn.w = nullptr;
        out_bn.b = nullptr;
        out_bn.eps = eps;
        out_x = sub->src[0];
        return true;
    }

    // Affine: ADD(MUL(x, a), SUB(b, MUL(mean, a)))
    if (node->op == GGML_OP_ADD && node->src[0] && node->src[1]) {
        auto try_affine = [&](const ggml_tensor* mul_xa, const ggml_tensor* shift_n) -> bool {
            if (!mul_xa || mul_xa->op != GGML_OP_MUL || !mul_xa->src[0] || !mul_xa->src[1]) return false;
            if (!shift_n || shift_n->op != GGML_OP_SUB || !shift_n->src[0] || !shift_n->src[1]) return false;
            const ggml_tensor* b_leaf = strip_views(shift_n->src[0], /*strip_cont=*/false);
            if (!is_leaf_weight(b_leaf) || b_leaf->type != GGML_TYPE_F32) return false;
            const ggml_tensor* mul_ma = shift_n->src[1];
            if (!mul_ma || mul_ma->op != GGML_OP_MUL || !mul_ma->src[0] || !mul_ma->src[1]) return false;

            const ggml_tensor* a_node = nullptr;
            const ggml_tensor* x_cand = nullptr;
            if (mul_xa->src[1] == mul_ma->src[1] || mul_xa->src[1] == mul_ma->src[0]) {
                a_node = mul_xa->src[1];
                x_cand = mul_xa->src[0];
            } else if (mul_xa->src[0] == mul_ma->src[1] || mul_xa->src[0] == mul_ma->src[0]) {
                a_node = mul_xa->src[0];
                x_cand = mul_xa->src[1];
            } else {
                return false;
            }
            const ggml_tensor* mean_side = (mul_ma->src[0] == a_node) ? mul_ma->src[1] : mul_ma->src[0];
            const ggml_tensor* mean_leaf = strip_views(mean_side, /*strip_cont=*/false);
            if (!is_leaf_weight(mean_leaf) || mean_leaf->type != GGML_TYPE_F32) return false;

            if (!a_node || a_node->op != GGML_OP_DIV || !a_node->src[0] || !a_node->src[1]) return false;
            const ggml_tensor* w_leaf = strip_views(a_node->src[0], /*strip_cont=*/false);
            if (!is_leaf_weight(w_leaf) || w_leaf->type != GGML_TYPE_F32) return false;
            const ggml_tensor* var_leaf = nullptr;
            float eps = 1e-5f;
            if (!match_sd(a_node->src[1], var_leaf, eps)) return false;

            const int64_t nc = ggml_nelements(w_leaf);
            if (ggml_nelements(b_leaf) != nc || ggml_nelements(mean_leaf) != nc ||
                ggml_nelements(var_leaf) != nc) {
                return false;
            }
            out_bn.mean = mean_leaf;
            out_bn.var = var_leaf;
            out_bn.w = w_leaf;
            out_bn.b = b_leaf;
            out_bn.eps = eps;
            out_x = x_cand;
            return true;
        };
        if (try_affine(node->src[0], node->src[1]) || try_affine(node->src[1], node->src[0])) {
            return true;
        }
    }
    return false;
}

bool match_bn_conv2d_op(const ggml_tensor* node,
                        MatchedBnConv2dOp& op,
                        const ggml_tensor*& out_x) {
    op = MatchedBnConv2dOp{};
    const ggml_tensor* conv_out = nullptr;
    if (!match_frozen_bn(node, op.bn, conv_out)) return false;
    const ggml_tensor* w = nullptr;
    const ggml_tensor* x = nullptr;
    if (!match_conv2d_raw(conv_out, w, x, op.stride_w, op.stride_h, op.pad_w, op.pad_h, op.dil_w, op.dil_h)) {
        return false;
    }
    op.weight = w;
    op.kw = static_cast<uint32_t>(w->ne[0]);
    op.kh = static_cast<uint32_t>(w->ne[1]);
    op.ic = static_cast<uint32_t>(w->ne[2]);
    op.oc = static_cast<uint32_t>(w->ne[3]);
    if (static_cast<uint64_t>(ggml_nelements(op.bn.mean)) != op.oc) return false;
    out_x = x;
    return true;
}

// Match channel-first [C, T] Conv1D wrapper:
//   optional ADD(y, bias) <- CONT(TRANSPOSE(ggml_conv_1d(k, optional PAD_EXT(CONT(TRANSPOSE(x))), s, p, d)))
bool match_channel_conv1d(const ggml_tensor* node,
                          const ggml_tensor*& out_w,
                          const ggml_tensor*& out_b,
                          const ggml_tensor*& out_x,
                          uint32_t& out_stride,
                          uint32_t& out_pad_l,
                          uint32_t& out_pad_r,
                          uint32_t& out_dil) {
    out_w = nullptr;
    out_b = nullptr;
    out_x = nullptr;
    out_stride = 1;
    out_pad_l = 0;
    out_pad_r = 0;
    out_dil = 1;
    if (!node) return false;

    const ggml_tensor* cur = node;
    if (cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        if (is_leaf_weight(cur->src[1]) && cur->src[1]->type == GGML_TYPE_F32) {
            out_b = cur->src[1];
            cur = cur->src[0];
        } else if (is_leaf_weight(cur->src[0]) && cur->src[0]->type == GGML_TYPE_F32) {
            out_b = cur->src[0];
            cur = cur->src[1];
        } else {
            return false;
        }
    }

    // Must be CONT(TRANSPOSE(conv1d_out))
    if (!cur || cur->op != GGML_OP_CONT || !cur->src[0] ||
        cur->src[0]->op != GGML_OP_TRANSPOSE || !cur->src[0]->src[0]) {
        return false;
    }
    const ggml_tensor* conv_out = cur->src[0]->src[0];

    const ggml_tensor* mm = strip_views(conv_out, /*strip_cont=*/true);
    if (!mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1]) return false;
    const ggml_tensor* im2col = strip_views(mm->src[0], /*strip_cont=*/false);
    const ggml_tensor* w_rhs = strip_views(mm->src[1], /*strip_cont=*/false);
    if (!im2col || im2col->op != GGML_OP_IM2COL || !im2col->src[0] || !im2col->src[1]) return false;
    if (op_param_i32(im2col, 6) != 0) return false; // 1D

    const ggml_tensor* w = im2col->src[0];
    if (!is_leaf_weight(w) || w != w_rhs) return false;
    if (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_BF16) return false;
    if (w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[2] <= 0 || w->ne[3] != 1) return false;

    const int32_t s0 = op_param_i32(im2col, 0);
    const int32_t p0 = op_param_i32(im2col, 2);
    const int32_t d0 = op_param_i32(im2col, 4);
    if (s0 <= 0 || p0 < 0 || d0 <= 0) return false;

    const ggml_tensor* xt = im2col->src[1];
    uint32_t pad_l = static_cast<uint32_t>(p0);
    uint32_t pad_r = static_cast<uint32_t>(p0);
    if (xt && xt->op == GGML_OP_PAD && xt->src[0]) {
        const int32_t lp0 = op_param_i32(xt, 0);
        const int32_t rp0 = op_param_i32(xt, 1);
        if (lp0 < 0 || rp0 < 0 || op_param_i32(xt, 2) != 0 || op_param_i32(xt, 3) != 0) return false;
        pad_l += static_cast<uint32_t>(lp0);
        pad_r += static_cast<uint32_t>(rp0);
        xt = xt->src[0];
    }

    // xt must be CONT(TRANSPOSE(x)) where x is [C_in, T]
    if (!xt || xt->op != GGML_OP_CONT || !xt->src[0] ||
        xt->src[0]->op != GGML_OP_TRANSPOSE || !xt->src[0]->src[0]) {
        return false;
    }
    const ggml_tensor* x = xt->src[0]->src[0];
    if (x->ne[0] != w->ne[1]) return false;
    if (out_b && static_cast<uint64_t>(ggml_nelements(out_b)) != static_cast<uint64_t>(w->ne[2])) {
        return false;
    }

    out_w = w;
    out_x = x;
    out_stride = static_cast<uint32_t>(s0);
    out_pad_l = pad_l;
    out_pad_r = pad_r;
    out_dil = static_cast<uint32_t>(d0);
    return true;
}

} // namespace

bool match_conv1d_stem_graph(const ggml_cgraph* cgraph, MatchedConv1dStemGraph& out) {
    out = MatchedConv1dStemGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 5) return false;

    const ggml_tensor* cur = ggml_graph_node(cg, n_nodes - 1);
    if (!cur) return false;
    out.output_tensor = cur;

    std::vector<MatchedConv1dStage> rev_stages;
    while (cur != nullptr && cur->op != GGML_OP_NONE) {
        MatchedConv1dStage st{};
        const ggml_tensor* prev = nullptr;
        if (!match_conv1d_stage(cur, st, prev)) break;
        rev_stages.push_back(st);
        cur = prev;
    }

    if (rev_stages.empty() || !cur || cur->op != GGML_OP_NONE || cur->type != GGML_TYPE_F32) {
        return false;
    }
    std::reverse(rev_stages.begin(), rev_stages.end());
    out.input_tensor = cur;
    out.stages = std::move(rev_stages);

    uint64_t h = 0x434f4e563144ULL;
    hash_combine(h, static_cast<uint64_t>(out.stages.size()));
    for (const auto& s : out.stages) {
        hash_combine(h, reinterpret_cast<uintptr_t>(s.weight));
        hash_combine(h, reinterpret_cast<uintptr_t>(s.bias));
        hash_combine(h, (static_cast<uint64_t>(s.in_len) << 32) | s.out_len);
        hash_combine(h, (static_cast<uint64_t>(s.in_channels) << 32) | s.out_channels);
        hash_combine(h, (static_cast<uint64_t>(s.kernel_size) << 24) |
                        (static_cast<uint64_t>(s.stride) << 16) |
                        (static_cast<uint64_t>(s.padding) << 8) |
                        static_cast<uint64_t>(s.dilation));
        hash_combine(h, (s.has_gelu ? 2ULL : 0ULL) | (s.gelu_erf ? 1ULL : 0ULL));
    }
    out.structural_hash = h;
    return true;
}

bool match_audio_encoder_graph(const ggml_cgraph* cgraph, MatchedAudioEncoderGraph& out) {
    out = MatchedAudioEncoderGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 20) return false;

    // Build node -> index lookup for locating layer-local K/V CPY nodes in flash_attn mode.
    std::unordered_map<const ggml_tensor*, int> node_idx;
    node_idx.reserve(static_cast<size_t>(n_nodes) * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        node_idx[ggml_graph_node(cg, i)] = i;
    }

    const ggml_tensor* cur = ggml_graph_node(cg, n_nodes - 1);
    if (!cur) return false;
    out.output_tensor = cur;

    // Optional trailing 1D average pooling along sequence dim:
    //   CPY/CONT(PERMUTE(POOL_1D(AVG, k, s, p=0, CPY/CONT(PERMUTE(x, 1, 0, 2, 3))), 1, 0, 2, 3))
    {
        auto unwrap_transpose_2d = [](const ggml_tensor* t) -> const ggml_tensor* {
            if (!t) return nullptr;
            if ((t->op == GGML_OP_CPY || t->op == GGML_OP_CONT) && t->src[0]) t = t->src[0];
            if (!t || (t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE) || !t->src[0]) return nullptr;
            if (t->op == GGML_OP_PERMUTE) {
                if (op_param_i32(t, 0) != 1 || op_param_i32(t, 1) != 0 ||
                    op_param_i32(t, 2) != 2 || op_param_i32(t, 3) != 3) {
                    return nullptr;
                }
            }
            return t->src[0];
        };
        const ggml_tensor* pool = unwrap_transpose_2d(cur);
        if (pool && pool->op == GGML_OP_POOL_1D && pool->src[0] &&
            op_param_i32(pool, 0) == static_cast<int32_t>(GGML_OP_POOL_AVG)) {
            const int32_t pk = op_param_i32(pool, 1);
            const int32_t ps = op_param_i32(pool, 2);
            const int32_t pp = op_param_i32(pool, 3);
            const ggml_tensor* pre_x = unwrap_transpose_2d(pool->src[0]);
            if (pk >= 1 && ps >= 1 && pp == 0 && pre_x &&
                pre_x->type == GGML_TYPE_F32 && pre_x->ne[2] == 1 && pre_x->ne[3] == 1 &&
                pre_x->ne[0] == cur->ne[0] && pre_x->ne[1] >= pk) {
                const int64_t expected_out_t = (pre_x->ne[1] - pk) / ps + 1;
                if (expected_out_t > 0 && cur->ne[1] == expected_out_t) {
                    out.avg_pool.valid = true;
                    out.avg_pool.kernel = static_cast<uint32_t>(pk);
                    out.avg_pool.stride = static_cast<uint32_t>(ps);
                    out.avg_pool.out_tokens = static_cast<uint32_t>(expected_out_t);
                    cur = strip_views(pre_x, /*strip_cont=*/false);
                }
            }
        }
    }

    // Optional 2-layer MLP projector tail: linear(fc2) <- gelu/gelu_erf/relu <- linear(fc1)
    {
        const ggml_tensor* fc2_w = nullptr;
        const ggml_tensor* fc2_b = nullptr;
        const ggml_tensor* fc2_in = nullptr;
        if (match_linear_audio(cur, fc2_w, fc2_b, fc2_in)) {
            const ggml_tensor* act_in = nullptr;
            bool mlp_erf = false;
            EncoderMlpAct mlp_act = EncoderMlpAct::GeluTanh;
            bool act_ok = false;
            if (match_gelu_unary(fc2_in, act_in, mlp_erf)) {
                mlp_act = mlp_erf ? EncoderMlpAct::GeluErf : EncoderMlpAct::GeluTanh;
                act_ok = true;
            } else if (fc2_in && fc2_in->op == GGML_OP_UNARY &&
                       ggml_get_unary_op(fc2_in) == GGML_UNARY_OP_RELU && fc2_in->src[0]) {
                act_in = fc2_in->src[0];
                mlp_act = EncoderMlpAct::Relu;
                act_ok = true;
            }
            if (act_ok) {
                const ggml_tensor* fc1_w = nullptr;
                const ggml_tensor* fc1_b = nullptr;
                const ggml_tensor* fc1_in = nullptr;
                if (match_linear_audio(act_in, fc1_w, fc1_b, fc1_in) &&
                    fc1_w->ne[1] == fc2_w->ne[0]) {
                    out.mlp_head.valid = true;
                    out.mlp_head.fc1_w = fc1_w;
                    out.mlp_head.fc1_b = fc1_b;
                    out.mlp_head.gelu_erf = (mlp_act == EncoderMlpAct::GeluErf);
                    out.mlp_head.act = mlp_act;
                    out.mlp_head.mid_size = static_cast<uint32_t>(fc1_w->ne[1]);
                    out.mlp_head.fc2_w = fc2_w;
                    out.mlp_head.fc2_b = fc2_b;
                    out.mlp_head.out_size = static_cast<uint32_t>(fc2_w->ne[1]);
                    cur = strip_views(fc1_in, /*strip_cont=*/false);
                }
            }
        }
    }

    // Optional final LayerNorm
    {
        const ggml_tensor* ln_x = nullptr;
        const ggml_tensor* ln_w = nullptr;
        const ggml_tensor* ln_b = nullptr;
        float ln_eps = 1e-5f;
        if (match_layernorm_affine(cur, ln_x, ln_w, ln_b, ln_eps)) {
            out.final_ln_w = ln_w;
            out.final_ln_b = ln_b;
            out.final_ln_eps = ln_eps;
            cur = ln_x;
        }
    }

    std::vector<MatchedAudioEncoderLayer> rev_layers;
    uint32_t expected_H = 0, expected_S = 0, expected_heads = 0, expected_hd = 0;
    bool expected_fa = true;

    while (cur && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        // Residual 2: ADD(ffn_out, inpFF)
        const ggml_tensor* ffn_cand = nullptr;
        const ggml_tensor* inp_ff = nullptr;
        MatchedAudioEncoderLayer ly{};
        ly.layer_out = cur;

        auto try_ffn = [&](const ggml_tensor* branch, const ggml_tensor* res) -> bool {
            const ggml_tensor* fc2_in = nullptr;
            if (!match_linear_audio(branch, ly.fc2_w, ly.fc2_b, fc2_in)) return false;
            const ggml_tensor* gelu_in = nullptr;
            if (!match_gelu_unary(fc2_in, gelu_in, ly.gelu_erf)) return false;
            const ggml_tensor* fc1_in = nullptr;
            if (!match_linear_audio(gelu_in, ly.fc1_w, ly.fc1_b, fc1_in)) return false;
            const ggml_tensor* ln2_in = nullptr;
            if (!match_layernorm_affine(fc1_in, ln2_in, ly.ln2_w, ly.ln2_b, ly.ln2_eps)) return false;
            if (ln2_in != res) return false;
            ly.ffn_size = static_cast<uint32_t>(ly.fc1_w->ne[1]);
            ffn_cand = branch;
            inp_ff = res;
            return true;
        };

        if (!try_ffn(cur->src[0], cur->src[1]) && !try_ffn(cur->src[1], cur->src[0])) {
            break;
        }

        // Residual 1: inp_ff = ADD(attn_out, inpL)
        if (!inp_ff || inp_ff->op != GGML_OP_ADD || !inp_ff->src[0] || !inp_ff->src[1]) {
            return false;
        }

        const ggml_tensor* inp_l = nullptr;
        uint32_t ly_heads = 0, ly_hd = 0, ly_S = 0;
        bool ly_fa = true;

        auto try_attn = [&](const ggml_tensor* branch, const ggml_tensor* res) -> bool {
            const ggml_tensor* o_in = nullptr;
            if (!match_linear_audio(branch, ly.o_w, ly.o_b, o_in)) return false;

            const ggml_tensor* q_cur = nullptr;
            const ggml_tensor* k_cur = nullptr;
            const ggml_tensor* v_cur = nullptr;

            const ggml_tensor* core = strip_views(o_in, /*strip_cont=*/true);
            if (core && core->op == GGML_OP_FLASH_ATTN_EXT) {
                // Non-causal bidirectional self-attention: mask must be null, no sinks/alibi/softcap
                if (!core->src[0] || !core->src[1] || !core->src[2]) return false;
                if (core->src[3] != nullptr || core->src[4] != nullptr || core->src[5] != nullptr) return false;
                if (op_param_f32(core, 1) != 0.0f || op_param_f32(core, 2) != 0.0f) return false;
                ly_fa = true;
                ly.attn_scale = op_param_f32(core, 0);

                const ggml_tensor* q_perm = core->src[0];
                if (q_perm->ne[0] <= 0 || q_perm->ne[1] <= 0 || q_perm->ne[2] <= 0 || q_perm->ne[3] != 1) {
                    return false;
                }
                ly_hd = static_cast<uint32_t>(q_perm->ne[0]);
                ly_S = static_cast<uint32_t>(q_perm->ne[1]);
                ly_heads = static_cast<uint32_t>(q_perm->ne[2]);

                // Ensure no RoPE on Q
                const ggml_tensor* q_raw = strip_views(q_perm, /*strip_cont=*/false);
                if (!q_raw || q_raw->op == GGML_OP_ROPE) return false;
                q_cur = q_raw;

                // Locate K/V source: either direct cast CPY(Kcur, self) / direct projection,
                // or a preceding CPY(Kcur, view(kv_pad.k)) in persistent scratch mode.
                const ggml_tensor* k_base = strip_views(core->src[1], /*strip_cont=*/false);
                const ggml_tensor* v_base = strip_views(core->src[2], /*strip_cont=*/false);
                if (!k_base || !v_base) return false;
                if (k_base->op == GGML_OP_CPY && k_base->src[0]) {
                    k_cur = strip_views(k_base->src[0], /*strip_cont=*/false);
                } else if (k_base->op == GGML_OP_MUL_MAT || k_base->op == GGML_OP_ADD ||
                           k_base->op == GGML_OP_SCALE) {
                    k_cur = k_base;
                }
                if (v_base->op == GGML_OP_CPY && v_base->src[0]) {
                    v_cur = strip_views(v_base->src[0], /*strip_cont=*/false);
                } else if (v_base->op == GGML_OP_MUL_MAT || v_base->op == GGML_OP_ADD ||
                           v_base->op == GGML_OP_SCALE) {
                    v_cur = v_base;
                }
                if (!k_cur || !v_cur) {
                    auto it_fa = node_idx.find(core);
                    if (it_fa == node_idx.end()) return false;
                    for (int idx = it_fa->second - 1; idx >= 0 && (!k_cur || !v_cur); --idx) {
                        const ggml_tensor* nd = ggml_graph_node(cg, idx);
                        if (!nd || nd->op != GGML_OP_CPY || !nd->src[0] || !nd->src[1]) continue;
                        const ggml_tensor* dst_base = strip_views(nd->src[1], /*strip_cont=*/false);
                        if (!k_cur && dst_base == k_base) k_cur = nd->src[0];
                        if (!v_cur && dst_base == v_base) v_cur = nd->src[0];
                    }
                }
                if (!k_cur || !v_cur) return false;
            } else if (core && core->op == GGML_OP_MUL_MAT && core->src[0] && core->src[1]) {
                // Non-FA path: MUL_MAT(V_cast_perm, SOFT_MAX(MUL_MAT(K_perm_cast, Q_perm), nullptr))
                const ggml_tensor* sm = core->src[1];
                if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0] || sm->src[1] != nullptr) {
                    return false;
                }
                const ggml_tensor* kq = sm->src[0];
                if (!kq || kq->op != GGML_OP_MUL_MAT || !kq->src[0] || !kq->src[1]) return false;
                ly_fa = false;
                ly.attn_scale = op_param_f32(sm, 0);

                const ggml_tensor* q_perm = kq->src[1];
                if (q_perm->ne[0] <= 0 || q_perm->ne[1] <= 0 || q_perm->ne[2] <= 0 || q_perm->ne[3] != 1) {
                    return false;
                }
                ly_hd = static_cast<uint32_t>(q_perm->ne[0]);
                ly_S = static_cast<uint32_t>(q_perm->ne[1]);
                ly_heads = static_cast<uint32_t>(q_perm->ne[2]);

                auto unwrap_cast = [](const ggml_tensor* t) -> const ggml_tensor* {
                    while (t) {
                        t = strip_views(t, /*strip_cont=*/false);
                        if (t && (t->op == GGML_OP_CPY || t->op == GGML_OP_CONT) && t->src[0]) {
                            t = t->src[0];
                            continue;
                        }
                        break;
                    }
                    return t;
                };
                q_cur = unwrap_cast(q_perm);
                k_cur = unwrap_cast(kq->src[0]);
                v_cur = unwrap_cast(core->src[0]);
                if (!q_cur || !k_cur || !v_cur || q_cur->op == GGML_OP_ROPE) return false;
            } else {
                return false;
            }

            q_cur = match_optional_scale(q_cur, ly.q_scale);
            k_cur = match_optional_scale(k_cur, ly.k_scale);

            const ggml_tensor* q_in = nullptr;
            const ggml_tensor* k_in = nullptr;
            const ggml_tensor* v_in = nullptr;
            if (!match_linear_audio(q_cur, ly.q_w, ly.q_b, q_in)) return false;
            if (!match_linear_audio(k_cur, ly.k_w, ly.k_b, k_in)) return false;
            if (!match_linear_audio(v_cur, ly.v_w, ly.v_b, v_in)) return false;
            if (q_in != k_in || q_in != v_in) return false;

            const ggml_tensor* ln1_in = nullptr;
            if (!match_layernorm_affine(q_in, ln1_in, ly.ln1_w, ly.ln1_b, ly.ln1_eps)) return false;
            if (ln1_in != res) return false;
            inp_l = res;
            return true;
        };

        if (!try_attn(inp_ff->src[0], inp_ff->src[1]) && !try_attn(inp_ff->src[1], inp_ff->src[0])) {
            return false;
        }

        const uint32_t ly_H = ly_heads * ly_hd;
        if (ly_H == 0 || (ly_H % 16u) != 0 || (ly_hd % 8u) != 0 ||
            ly.q_w->ne[0] != ly_H || ly.q_w->ne[1] != ly_H ||
            ly.k_w->ne[0] != ly_H || ly.k_w->ne[1] != ly_H ||
            ly.v_w->ne[0] != ly_H || ly.v_w->ne[1] != ly_H ||
            ly.o_w->ne[0] != ly_H || ly.o_w->ne[1] != ly_H) {
            return false;
        }
        if (rev_layers.empty()) {
            expected_H = ly_H;
            expected_S = ly_S;
            expected_heads = ly_heads;
            expected_hd = ly_hd;
            expected_fa = ly_fa;
        } else if (ly_H != expected_H || ly_S != expected_S ||
                   ly_heads != expected_heads || ly_hd != expected_hd ||
                   ly_fa != expected_fa) {
            return false;
        }

        rev_layers.push_back(ly);
        cur = inp_l;
    }

    if (rev_layers.empty() || !cur) return false;
    std::reverse(rev_layers.begin(), rev_layers.end());

    // Validate optional MLP head input width against encoder hidden size
    if (out.mlp_head.valid && static_cast<uint32_t>(out.mlp_head.fc1_w->ne[0]) != expected_H) {
        return false;
    }

    // Helper: match chunked 2D conv stem prologue ending at ADD(conv_out, pos_embd_or_repeat)
    auto try_chunked_conv2d_stem = [&](const ggml_tensor* entry_node) -> bool {
        if (!entry_node || total_view_offset(entry_node) != 0) return false;
        const ggml_tensor* add_node = strip_views(entry_node, /*strip_cont=*/false);
        if (!add_node || add_node->op != GGML_OP_ADD || !add_node->src[0] || !add_node->src[1]) {
            return false;
        }
        auto try_sides = [&](const ggml_tensor* pos_side, const ggml_tensor* conv_side) -> bool {
            // Match pos_embd: either REPEAT(VIEW(pos_leaf), tgt) or VIEW(pos_leaf)
            const ggml_tensor* pe_leaf = nullptr;
            size_t pe_off = 0;
            bool pe_repeated = false;
            uint32_t pe_period = 0;
            if (pos_side->op == GGML_OP_REPEAT && pos_side->src[0]) {
                const ggml_tensor* pe_slice = pos_side->src[0];
                pe_leaf = strip_views(pe_slice, /*strip_cont=*/false);
                if (!is_leaf_weight(pe_leaf) || pe_leaf->type != GGML_TYPE_F32) return false;
                if (pe_slice->ne[0] != expected_H || pe_slice->ne[1] <= 0) return false;
                pe_off = total_view_offset(pe_slice);
                pe_repeated = true;
                pe_period = static_cast<uint32_t>(pe_slice->ne[1]);
            } else {
                pe_leaf = strip_views(pos_side, /*strip_cont=*/false);
                if (!is_leaf_weight(pe_leaf) || pe_leaf->type != GGML_TYPE_F32) return false;
                pe_off = total_view_offset(pos_side);
            }

            // Match conv_out linear: [OH*OC, H]
            const ggml_tensor* proj_w = nullptr;
            const ggml_tensor* proj_b = nullptr;
            const ggml_tensor* proj_in = nullptr;
            if (!match_linear_audio(conv_side, proj_w, proj_b, proj_in)) return false;
            if (proj_w->ne[1] != expected_H) return false;

            // Match RESHAPE_2D(CONT(PERMUTE(conv_last, 2, 0, 1, 3)))
            const ggml_tensor* cont_p = proj_in;
            while (cont_p && cont_p->op == GGML_OP_RESHAPE && cont_p->src[0]) cont_p = cont_p->src[0];
            if (!cont_p || cont_p->op != GGML_OP_CONT || !cont_p->src[0]) return false;
            const ggml_tensor* perm = cont_p->src[0];
            if (!perm || perm->op != GGML_OP_PERMUTE || !perm->src[0]) return false;
            const ggml_tensor* conv_last = perm->src[0];
            // Verify exact permute(2, 0, 1, 3): [OW, OH, OC, N] -> [OH, OC, OW, N]
            if (perm->ne[0] != conv_last->ne[1] || perm->ne[1] != conv_last->ne[2] ||
                perm->ne[2] != conv_last->ne[0] || perm->ne[3] != conv_last->ne[3] ||
                perm->nb[0] != conv_last->nb[1] || perm->nb[1] != conv_last->nb[2] ||
                perm->nb[2] != conv_last->nb[0] || perm->nb[3] != conv_last->nb[3]) {
                return false;
            }
            if (proj_w->ne[0] != conv_last->ne[1] * conv_last->ne[2]) return false;

            // Walk backward through K >= 1 Conv2D stages
            std::vector<MatchedConv2dStemStage> rev_stages;
            const ggml_tensor* sc = conv_last;
            while (sc && sc->op != GGML_OP_NONE) {
                MatchedConv2dStemStage st{};
                const ggml_tensor* prev = nullptr;
                if (!match_conv2d_stem_stage(sc, st, prev)) break;
                rev_stages.push_back(st);
                sc = prev;
            }
            if (rev_stages.empty() || !sc) return false;
            std::reverse(rev_stages.begin(), rev_stages.end());
            if (rev_stages.front().in_channels != 1) return false;

            // Match CONT(VIEW_4D(padded_or_raw, chunk_size, n_mel, 1, n_chunks))
            if (sc->op != GGML_OP_CONT || !sc->src[0]) return false;
            const ggml_tensor* vw = sc->src[0];
            if (!vw || vw->op != GGML_OP_VIEW || !vw->src[0] || total_view_offset(vw) != 0) return false;
            const ggml_tensor* padded = vw->src[0];
            const int64_t chunk_sz = vw->ne[0];
            const int64_t n_mel = vw->ne[1];
            const int64_t n_chunks = vw->ne[3];
            if (chunk_sz <= 0 || n_mel <= 0 || vw->ne[2] != 1 || n_chunks <= 0) return false;
            if (padded->ne[0] != chunk_sz * n_chunks || padded->ne[1] != n_mel) return false;
            if (vw->nb[0] != sizeof(float) ||
                vw->nb[1] != static_cast<size_t>(padded->ne[0]) * sizeof(float) ||
                vw->nb[3] != static_cast<size_t>(chunk_sz) * sizeof(float)) {
                return false;
            }

            const ggml_tensor* raw_inp = padded;
            if (padded->op == GGML_OP_PAD && padded->src[0]) {
                if (op_param_i32(padded, 0) != 0 || op_param_i32(padded, 2) != 0 ||
                    op_param_i32(padded, 3) != 0) {
                    return false;
                }
                raw_inp = padded->src[0];
                if (raw_inp->ne[0] + op_param_i32(padded, 1) != padded->ne[0] ||
                    raw_inp->ne[1] != n_mel) {
                    return false;
                }
            }
            if (!raw_inp || raw_inp->op != GGML_OP_NONE || raw_inp->type != GGML_TYPE_F32) {
                return false;
            }

            const uint32_t tok_per_chunk = rev_stages.back().out_w;
            const uint32_t total_toks = tok_per_chunk * static_cast<uint32_t>(n_chunks);
            if (expected_S == 0 || expected_S > total_toks) return false;
            if (pe_repeated && pe_period != tok_per_chunk) return false;

            out.input_tensor = raw_inp;
            out.input_transposed = false;
            out.pos_embd = pe_leaf;
            out.pos_embd_byte_offset = pe_off;
            out.conv2d_stem.valid = true;
            out.conv2d_stem.raw_frames = static_cast<uint32_t>(raw_inp->ne[0]);
            out.conv2d_stem.n_mel = static_cast<uint32_t>(n_mel);
            out.conv2d_stem.chunk_size = static_cast<uint32_t>(chunk_sz);
            out.conv2d_stem.n_chunks = static_cast<uint32_t>(n_chunks);
            out.conv2d_stem.tokens_per_chunk = tok_per_chunk;
            out.conv2d_stem.stages = std::move(rev_stages);
            out.conv2d_stem.proj_w = proj_w;
            out.conv2d_stem.proj_b = proj_b;
            out.conv2d_stem.pos_repeated_per_chunk = pe_repeated;
            return true;
        };
        return try_sides(add_node->src[0], add_node->src[1]) ||
               try_sides(add_node->src[1], add_node->src[0]);
    };

    // Match prologue: chunked 2D conv stem, ADD(e_pe_view, CONT(TRANSPOSE(embd_conv_view))), or direct input
    if (try_chunked_conv2d_stem(cur)) {
        // matched chunked Conv2D stem prologue
    } else if (cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        auto try_prologue = [&](const ggml_tensor* pe_side, const ggml_tensor* emb_side) -> bool {
            const ggml_tensor* pe_base = strip_views(pe_side, /*strip_cont=*/false);
            if (!is_leaf_weight(pe_base) || pe_base->type != GGML_TYPE_F32) return false;
            const ggml_tensor* e = emb_side;
            bool saw_transpose = false;
            while (e) {
                if (e->op == GGML_OP_TRANSPOSE) {
                    saw_transpose = true;
                    e = e->src[0];
                    continue;
                }
                if (e->op == GGML_OP_CONT || e->op == GGML_OP_VIEW || e->op == GGML_OP_RESHAPE) {
                    e = e->src[0] ? e->src[0] : e->view_src;
                    continue;
                }
                break;
            }
            if (!e) return false;
            if (e->op != GGML_OP_NONE) {
                // Optional inline 1D Conv stem prologue feeding CONT(TRANSPOSE(conv_out)) + pos_embd
                if (!saw_transpose) return false;
                std::vector<MatchedConv1dStage> rev_stages;
                const ggml_tensor* sc = e;
                while (sc && sc->op != GGML_OP_NONE) {
                    MatchedConv1dStage st{};
                    const ggml_tensor* prev = nullptr;
                    if (!match_conv1d_stage(sc, st, prev)) break;
                    rev_stages.push_back(st);
                    sc = prev;
                }
                if (rev_stages.empty() || !sc || sc->op != GGML_OP_NONE || sc->type != GGML_TYPE_F32) {
                    return false;
                }
                if (rev_stages.front().out_len != expected_S ||
                    rev_stages.front().out_channels != expected_H) {
                    return false;
                }
                std::reverse(rev_stages.begin(), rev_stages.end());
                out.pos_embd = pe_base;
                out.pos_embd_byte_offset = total_view_offset(pe_side);
                out.input_tensor = sc;
                out.input_transposed = false;
                out.conv1d_stem = std::move(rev_stages);
                return true;
            }
            if (e->type != GGML_TYPE_F32) return false;
            if (saw_transpose) {
                if (e->ne[0] != expected_S || e->ne[1] != expected_H) return false;
            } else {
                if (e->ne[0] != expected_H || e->ne[1] != expected_S) return false;
            }
            out.pos_embd = pe_base;
            out.pos_embd_byte_offset = total_view_offset(pe_side);
            out.input_tensor = e;
            out.input_transposed = saw_transpose;
            return true;
        };
        if (!try_prologue(cur->src[0], cur->src[1]) && !try_prologue(cur->src[1], cur->src[0])) {
            return false;
        }
    } else if (cur->op == GGML_OP_NONE && cur->type == GGML_TYPE_F32 &&
               cur->ne[0] == expected_H && cur->ne[1] == expected_S) {
        out.input_tensor = cur;
        out.input_transposed = false;
    } else {
        return false;
    }

    out.S = expected_S;
    out.hidden_size = expected_H;
    out.n_heads = expected_heads;
    out.head_dim = expected_hd;
    out.uses_flash_attn = expected_fa;
    out.layers = std::move(rev_layers);

    uint64_t h = 0x41454e434f444552ULL;
    hash_combine(h, (static_cast<uint64_t>(out.S) << 32) | out.hidden_size);
    hash_combine(h, (static_cast<uint64_t>(out.n_heads) << 32) | out.head_dim);
    hash_combine(h, static_cast<uint64_t>(out.layers.size()));
    hash_combine(h, reinterpret_cast<uintptr_t>(out.pos_embd) ^ out.pos_embd_byte_offset);
    hash_combine(h, reinterpret_cast<uintptr_t>(out.final_ln_w));
    if (!out.conv1d_stem.empty()) {
        hash_combine(h, 0xC1D57E4ULL);
        hash_combine(h, static_cast<uint64_t>(out.conv1d_stem.size()));
        for (const auto& s : out.conv1d_stem) {
            hash_combine(h, reinterpret_cast<uintptr_t>(s.weight));
            hash_combine(h, reinterpret_cast<uintptr_t>(s.bias));
            hash_combine(h, (static_cast<uint64_t>(s.in_len) << 32) | s.out_len);
            hash_combine(h, (static_cast<uint64_t>(s.in_channels) << 32) | s.out_channels);
            hash_combine(h, (static_cast<uint64_t>(s.kernel_size) << 24) |
                            (static_cast<uint64_t>(s.stride) << 16) |
                            (static_cast<uint64_t>(s.padding) << 8) |
                            static_cast<uint64_t>(s.dilation));
            hash_combine(h, (s.has_gelu ? 2ULL : 0ULL) | (s.gelu_erf ? 1ULL : 0ULL));
        }
    }
    if (out.conv2d_stem.valid) {
        hash_combine(h, 0xC2D57E4ULL);
        hash_combine(h, (static_cast<uint64_t>(out.conv2d_stem.n_chunks) << 32) |
                        out.conv2d_stem.chunk_size);
        hash_combine(h, (static_cast<uint64_t>(out.conv2d_stem.n_mel) << 32) |
                        out.conv2d_stem.tokens_per_chunk);
        hash_combine(h, reinterpret_cast<uintptr_t>(out.conv2d_stem.proj_w));
        hash_combine(h, out.conv2d_stem.pos_repeated_per_chunk ? 1ULL : 0ULL);
        for (const auto& st : out.conv2d_stem.stages) {
            hash_combine(h, reinterpret_cast<uintptr_t>(st.weight));
            hash_combine(h, (static_cast<uint64_t>(st.in_channels) << 32) | st.out_channels);
        }
    }
    if (out.mlp_head.valid) {
        hash_combine(h, 0x4D4C5048ULL);
        hash_combine(h, reinterpret_cast<uintptr_t>(out.mlp_head.fc1_w));
        hash_combine(h, reinterpret_cast<uintptr_t>(out.mlp_head.fc2_w));
        hash_combine(h, (static_cast<uint64_t>(out.mlp_head.mid_size) << 32) | out.mlp_head.out_size);
        hash_combine(h, static_cast<uint64_t>(out.mlp_head.act));
    }
    if (out.avg_pool.valid) {
        hash_combine(h, 0xA769001ULL);
        hash_combine(h, (static_cast<uint64_t>(out.avg_pool.kernel) << 32) | out.avg_pool.stride);
    }
    for (const auto& ly : out.layers) {
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.q_w));
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.fc1_w));
        hash_combine(h, static_cast<uint64_t>(ly.ffn_size));
    }
    out.structural_hash = h;
    return true;
}

bool match_cross_kv_graph(const ggml_cgraph* cgraph, MatchedCrossKvGraph& out) {
    out = MatchedCrossKvGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 4) return false;

    std::vector<const ggml_tensor*> cpy_nodes;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* nd = ggml_graph_node(cg, i);
        if (!nd) return false;
        if (nd->op == GGML_OP_CPY) {
            cpy_nodes.push_back(nd);
        } else if (nd->op != GGML_OP_MUL_MAT && nd->op != GGML_OP_ADD &&
                   nd->op != GGML_OP_SCALE && nd->op != GGML_OP_VIEW &&
                   nd->op != GGML_OP_RESHAPE && nd->op != GGML_OP_TRANSPOSE) {
            return false; // Contains non-cross-KV ops
        }
    }
    if (cpy_nodes.size() < 2u || (cpy_nodes.size() % 2u) != 0) return false;

    const size_t n_layers = cpy_nodes.size() / 2u;
    out.layers.reserve(n_layers);

    for (size_t il = 0; il < n_layers; ++il) {
        const ggml_tensor* cpy_k = cpy_nodes[2u * il];
        const ggml_tensor* cpy_v = cpy_nodes[2u * il + 1u];
        if (!cpy_k->src[0] || !cpy_k->src[1] || !cpy_v->src[0] || !cpy_v->src[1]) return false;

        const ggml_tensor* k_dst_base = strip_views(cpy_k->src[1], /*strip_cont=*/false);
        const ggml_tensor* v_dst_base = strip_views(cpy_v->src[1], /*strip_cont=*/false);
        if (!k_dst_base || !v_dst_base || k_dst_base == v_dst_base) return false;
        if (k_dst_base->op != GGML_OP_NONE || v_dst_base->op != GGML_OP_NONE) return false;

        MatchedCrossKvLayer ly{};
        ly.k_dst_byte_offset = total_view_offset(cpy_k->src[1]);
        ly.v_dst_byte_offset = total_view_offset(cpy_v->src[1]);

        const ggml_tensor* k_src = match_optional_scale(cpy_k->src[0], ly.k_scale);
        const ggml_tensor* k_in = nullptr;
        if (!match_linear_audio(k_src, ly.k_w, ly.k_b, k_in)) return false;

        const ggml_tensor* v_src = cpy_v->src[0];
        bool v_transposed = false;
        if (v_src->op == GGML_OP_TRANSPOSE) {
            v_transposed = true;
            v_src = strip_views(v_src, /*strip_cont=*/false);
        }
        const ggml_tensor* v_in = nullptr;
        if (!match_linear_audio(v_src, ly.v_w, ly.v_b, v_in)) return false;

        const ggml_tensor* enc_k = strip_views(k_in, /*strip_cont=*/false);
        const ggml_tensor* enc_v = strip_views(v_in, /*strip_cont=*/false);
        if (!enc_k || enc_k != enc_v || enc_k->type != GGML_TYPE_F32) return false;
        if (ly.k_w->ne[0] != ly.k_w->ne[1] || ly.v_w->ne[0] != ly.v_w->ne[1] ||
            ly.k_w->ne[0] != ly.v_w->ne[0] || (ly.k_w->ne[0] % 16) != 0) {
            return false;
        }

        if (il == 0) {
            out.input_enc = enc_k;
            out.kv_cross_k = k_dst_base;
            out.kv_cross_v = v_dst_base;
            out.hidden_size = static_cast<uint32_t>(enc_k->ne[0]);
            out.S_enc = static_cast<uint32_t>(enc_k->ne[1]);
            out.is_flash_attn_layout = !v_transposed;
        } else {
            if (enc_k != out.input_enc || k_dst_base != out.kv_cross_k ||
                v_dst_base != out.kv_cross_v || out.is_flash_attn_layout != !v_transposed ||
                static_cast<uint32_t>(ly.k_w->ne[0]) != out.hidden_size) {
                return false;
            }
        }
        out.layers.push_back(ly);
    }

    uint64_t h = 0x43524f53534b56ULL;
    hash_combine(h, (static_cast<uint64_t>(out.S_enc) << 32) | out.hidden_size);
    hash_combine(h, static_cast<uint64_t>(out.layers.size()));
    hash_combine(h, out.is_flash_attn_layout ? 1ULL : 0ULL);
    for (const auto& ly : out.layers) {
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.k_w));
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.v_w));
    }
    out.structural_hash = h;
    return true;
}

bool match_encdec_decoder_graph(const ggml_cgraph* cgraph, MatchedEncDecDecoderGraph& out) {
    out = MatchedEncDecDecoderGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 30) return false;

    const ggml_tensor* logits = ggml_graph_node(cg, n_nodes - 1);
    const ggml_tensor* ln_f_out = nullptr;
    if (!match_linear_audio(logits, out.lm_head_w, out.lm_head_b, ln_f_out)) return false;
    out.logits_tensor = logits;
    out.vocab_size = static_cast<uint32_t>(out.lm_head_w->ne[1]);

    const ggml_tensor* cur = nullptr;
    if (!match_layernorm_affine(ln_f_out, cur, out.final_ln_w, out.final_ln_b, out.final_ln_eps)) {
        return false;
    }

    // Collect all CPY nodes for matching self-KV writes per layer.
    std::vector<const ggml_tensor*> all_cpys;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* nd = ggml_graph_node(cg, i);
        if (nd && nd->op == GGML_OP_CPY && nd->src[0] && nd->src[1]) {
            all_cpys.push_back(nd);
        }
    }

    auto unwrap_cast = [](const ggml_tensor* t) -> const ggml_tensor* {
        while (t) {
            t = strip_views(t, /*strip_cont=*/false);
            if (t && (t->op == GGML_OP_CPY || t->op == GGML_OP_CONT) && t->src[0]) {
                t = t->src[0];
                continue;
            }
            break;
        }
        return t;
    };

    std::vector<MatchedEncDecDecoderLayer> rev_layers;
    std::vector<size_t> rev_self_k_base_offs;
    std::vector<size_t> rev_self_k_write_offs;

    uint32_t exp_H = 0, exp_heads = 0, exp_hd = 0, exp_tokens = 0, exp_n_kv = 0, exp_audio_ctx = 0;
    bool exp_fa = true;

    while (cur && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        MatchedEncDecDecoderLayer ly{};
        ly.layer_out = cur;

        // 1. FFN sub-block: ADD(FC2(GELU(FC1(LN3(inpFF)))), inpFF)
        const ggml_tensor* inp_ff = nullptr;
        auto try_ffn = [&](const ggml_tensor* branch, const ggml_tensor* res) -> bool {
            const ggml_tensor* fc2_in = nullptr;
            if (!match_linear_audio(branch, ly.fc2_w, ly.fc2_b, fc2_in)) return false;
            const ggml_tensor* gelu_in = nullptr;
            if (!match_gelu_unary(fc2_in, gelu_in, ly.gelu_erf)) return false;
            const ggml_tensor* fc1_in = nullptr;
            if (!match_linear_audio(gelu_in, ly.fc1_w, ly.fc1_b, fc1_in)) return false;
            const ggml_tensor* ln3_in = nullptr;
            if (!match_layernorm_affine(fc1_in, ln3_in, ly.ffn_ln_w, ly.ffn_ln_b, ly.ffn_ln_eps)) {
                return false;
            }
            if (ln3_in != res) return false;
            ly.ffn_size = static_cast<uint32_t>(ly.fc1_w->ne[1]);
            inp_ff = res;
            return true;
        };
        if (!try_ffn(cur->src[0], cur->src[1]) && !try_ffn(cur->src[1], cur->src[0])) {
            break;
        }

        // 2. Cross-Attention sub-block: inp_ff = ADD(CrossOut(CrossAttn(Q, kv_cross_k, kv_cross_v)), inp_ca)
        if (!inp_ff || inp_ff->op != GGML_OP_ADD || !inp_ff->src[0] || !inp_ff->src[1]) return false;
        const ggml_tensor* inp_ca = nullptr;
        const ggml_tensor* cross_k_base = nullptr;
        const ggml_tensor* cross_v_base = nullptr;
        uint32_t ly_audio_ctx = 0, ly_heads = 0, ly_hd = 0, ly_tokens = 0;
        bool ly_fa = true;

        auto try_cross = [&](const ggml_tensor* branch, const ggml_tensor* res) -> bool {
            const ggml_tensor* o_in = nullptr;
            if (!match_linear_audio(branch, ly.cross_o_w, ly.cross_o_b, o_in)) return false;

            const ggml_tensor* q_cur = nullptr;
            const ggml_tensor* k_view = nullptr;
            const ggml_tensor* v_view = nullptr;
            const ggml_tensor* core = strip_views(o_in, /*strip_cont=*/true);

            if (core && core->op == GGML_OP_FLASH_ATTN_EXT) {
                if (!core->src[0] || !core->src[1] || !core->src[2]) return false;
                if (core->src[3] != nullptr || core->src[4] != nullptr || core->src[5] != nullptr) return false;
                ly_fa = true;
                ly.cross_attn_scale = op_param_f32(core, 0);
                const ggml_tensor* q_perm = core->src[0];
                ly_hd = static_cast<uint32_t>(q_perm->ne[0]);
                ly_tokens = static_cast<uint32_t>(q_perm->ne[1]);
                ly_heads = static_cast<uint32_t>(q_perm->ne[2]);
                q_cur = strip_views(q_perm, /*strip_cont=*/false);
                k_view = core->src[1];
                v_view = core->src[2];
                ly_audio_ctx = static_cast<uint32_t>(k_view->ne[1]);
            } else if (core && core->op == GGML_OP_MUL_MAT && core->src[0] && core->src[1]) {
                const ggml_tensor* sm = core->src[1];
                if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0] || sm->src[1] != nullptr) return false;
                const ggml_tensor* kq = sm->src[0];
                if (!kq || kq->op != GGML_OP_MUL_MAT || !kq->src[0] || !kq->src[1]) return false;
                ly_fa = false;
                ly.cross_attn_scale = op_param_f32(sm, 0);
                const ggml_tensor* q_perm = kq->src[1];
                ly_hd = static_cast<uint32_t>(q_perm->ne[0]);
                ly_tokens = static_cast<uint32_t>(q_perm->ne[1]);
                ly_heads = static_cast<uint32_t>(q_perm->ne[2]);
                q_cur = strip_views(q_perm, /*strip_cont=*/false);
                k_view = kq->src[0];
                v_view = core->src[0];
                ly_audio_ctx = static_cast<uint32_t>(k_view->ne[1]);
            } else {
                return false;
            }

            if (!q_cur || !k_view || !v_view) return false;
            cross_k_base = strip_views(k_view, /*strip_cont=*/false);
            cross_v_base = strip_views(v_view, /*strip_cont=*/false);
            if (!cross_k_base || !cross_v_base || cross_k_base == cross_v_base) return false;
            if (cross_k_base->op != GGML_OP_NONE || cross_v_base->op != GGML_OP_NONE) return false;
            ly.cross_k_byte_offset = total_view_offset(k_view);
            ly.cross_v_byte_offset = total_view_offset(v_view);

            const ggml_tensor* q_in = nullptr;
            if (!match_linear_audio(q_cur, ly.cross_q_w, ly.cross_q_b, q_in)) return false;
            const ggml_tensor* ln2_in = nullptr;
            if (!match_layernorm_affine(q_in, ln2_in, ly.cross_ln_w, ly.cross_ln_b, ly.cross_ln_eps)) {
                return false;
            }
            if (ln2_in != res) return false;
            inp_ca = res;
            return true;
        };
        if (!try_cross(inp_ff->src[0], inp_ff->src[1]) && !try_cross(inp_ff->src[1], inp_ff->src[0])) {
            return false;
        }

        // 3. Self-Attention sub-block: inp_ca = ADD(SelfOut(SelfAttn(Q, kv_self, KQ_mask)), inp_l)
        if (!inp_ca || inp_ca->op != GGML_OP_ADD || !inp_ca->src[0] || !inp_ca->src[1]) return false;
        const ggml_tensor* inp_l = nullptr;
        const ggml_tensor* self_k_base = nullptr;
        const ggml_tensor* self_v_base = nullptr;
        const ggml_tensor* layer_mask = nullptr;
        uint32_t ly_n_kv = 0;
        size_t self_k_base_off = 0;
        size_t self_k_write_off = 0;

        auto try_self = [&](const ggml_tensor* branch, const ggml_tensor* res) -> bool {
            const ggml_tensor* o_in = nullptr;
            if (!match_linear_audio(branch, ly.self_o_w, ly.self_o_b, o_in)) return false;

            const ggml_tensor* q_cur = nullptr;
            const ggml_tensor* k_view = nullptr;
            const ggml_tensor* v_view = nullptr;
            const ggml_tensor* core = strip_views(o_in, /*strip_cont=*/true);

            if (core && core->op == GGML_OP_FLASH_ATTN_EXT) {
                if (!ly_fa) return false;
                if (!core->src[0] || !core->src[1] || !core->src[2] || !core->src[3]) return false;
                if (core->src[4] != nullptr || core->src[5] != nullptr) return false;
                ly.self_attn_scale = op_param_f32(core, 0);
                q_cur = strip_views(core->src[0], /*strip_cont=*/false);
                k_view = core->src[1];
                v_view = core->src[2];
                layer_mask = unwrap_cast(core->src[3]);
                ly_n_kv = static_cast<uint32_t>(k_view->ne[1]);
            } else if (core && core->op == GGML_OP_MUL_MAT && core->src[0] && core->src[1]) {
                if (ly_fa) return false;
                const ggml_tensor* sm = core->src[1];
                if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0] || !sm->src[1]) return false;
                const ggml_tensor* kq = sm->src[0];
                if (!kq || kq->op != GGML_OP_MUL_MAT || !kq->src[0] || !kq->src[1]) return false;
                ly.self_attn_scale = op_param_f32(sm, 0);
                q_cur = strip_views(kq->src[1], /*strip_cont=*/false);
                k_view = kq->src[0];
                v_view = core->src[0];
                layer_mask = unwrap_cast(sm->src[1]);
                ly_n_kv = static_cast<uint32_t>(k_view->ne[1]);
            } else {
                return false;
            }

            if (!q_cur || !k_view || !v_view || !layer_mask || layer_mask->type != GGML_TYPE_F32) {
                return false;
            }
            self_k_base = strip_views(k_view, /*strip_cont=*/false);
            self_v_base = strip_views(v_view, /*strip_cont=*/false);
            if (!self_k_base || !self_v_base || self_k_base == self_v_base) return false;
            if (self_k_base == cross_k_base || self_v_base == cross_v_base) return false;

            self_k_base_off = total_view_offset(k_view);
            const size_t self_v_base_off = total_view_offset(v_view);

            q_cur = match_optional_scale(q_cur, ly.self_q_scale);
            const ggml_tensor* q_in = nullptr;
            if (!match_linear_audio(q_cur, ly.self_q_w, ly.self_q_b, q_in)) return false;
            const ggml_tensor* ln1_in = nullptr;
            if (!match_layernorm_affine(q_in, ln1_in, ly.self_ln_w, ly.self_ln_b, ly.self_ln_eps)) {
                return false;
            }
            if (ln1_in != res) return false;

            // Find the exact K/V CPY nodes whose linear source consumes q_in!
            const ggml_tensor* k_cpy = nullptr;
            const ggml_tensor* v_cpy = nullptr;
            for (const ggml_tensor* cpy : all_cpys) {
                const ggml_tensor* dst_base = strip_views(cpy->src[1], /*strip_cont=*/false);
                if (dst_base == self_k_base && !k_cpy) {
                    float ks = 1.0f;
                    const ggml_tensor* k_lin = match_optional_scale(cpy->src[0], ks);
                    const ggml_tensor *kw = nullptr, *kb = nullptr, *kx = nullptr;
                    if (match_linear_audio(k_lin, kw, kb, kx) && kx == q_in) {
                        k_cpy = cpy;
                        ly.self_k_w = kw;
                        ly.self_k_b = kb;
                        ly.self_k_scale = ks;
                        self_k_write_off = total_view_offset(cpy->src[1]);
                    }
                } else if (dst_base == self_v_base && !v_cpy) {
                    const ggml_tensor* v_src = cpy->src[0];
                    if (v_src->op == GGML_OP_TRANSPOSE) {
                        v_src = strip_views(v_src, /*strip_cont=*/false);
                    }
                    const ggml_tensor *vw = nullptr, *vb = nullptr, *vx = nullptr;
                    if (match_linear_audio(v_src, vw, vb, vx) && vx == q_in) {
                        v_cpy = cpy;
                        ly.self_v_w = vw;
                        ly.self_v_b = vb;
                        (void)self_v_base_off;
                    }
                }
            }
            if (!k_cpy || !v_cpy) return false;
            if (self_k_write_off < self_k_base_off) return false;

            inp_l = res;
            return true;
        };
        if (!try_self(inp_ca->src[0], inp_ca->src[1]) && !try_self(inp_ca->src[1], inp_ca->src[0])) {
            return false;
        }

        const uint32_t ly_H = ly_heads * ly_hd;
        if (ly_H == 0 || (ly_H % 16u) != 0 || (ly_hd % 8u) != 0 ||
            ly_tokens == 0 || ly_n_kv == 0 || ly_audio_ctx == 0) {
            return false;
        }
        if (rev_layers.empty()) {
            exp_H = ly_H;
            exp_heads = ly_heads;
            exp_hd = ly_hd;
            exp_tokens = ly_tokens;
            exp_n_kv = ly_n_kv;
            exp_audio_ctx = ly_audio_ctx;
            exp_fa = ly_fa;
            out.kq_mask = layer_mask;
            out.kv_self_k = self_k_base;
            out.kv_self_v = self_v_base;
            out.kv_cross_k = cross_k_base;
            out.kv_cross_v = cross_v_base;
        } else {
            if (ly_H != exp_H || ly_heads != exp_heads || ly_hd != exp_hd ||
                ly_tokens != exp_tokens || ly_n_kv != exp_n_kv ||
                ly_audio_ctx != exp_audio_ctx || ly_fa != exp_fa ||
                layer_mask != out.kq_mask ||
                self_k_base != out.kv_self_k || self_v_base != out.kv_self_v ||
                cross_k_base != out.kv_cross_k || cross_v_base != out.kv_cross_v) {
                return false;
            }
        }

        rev_layers.push_back(ly);
        rev_self_k_base_offs.push_back(self_k_base_off);
        rev_self_k_write_offs.push_back(self_k_write_off);
        cur = inp_l;
    }

    if (rev_layers.empty() || !cur) return false;
    std::reverse(rev_layers.begin(), rev_layers.end());
    std::reverse(rev_self_k_base_offs.begin(), rev_self_k_base_offs.end());
    std::reverse(rev_self_k_write_offs.begin(), rev_self_k_write_offs.end());

    // Prologue: ADD(GET_ROWS(d_te, embd), GET_ROWS(d_pe, pos))
    if (cur->op != GGML_OP_ADD || !cur->src[0] || !cur->src[1]) return false;
    const ggml_tensor* gr0 = cur->src[0];
    const ggml_tensor* gr1 = cur->src[1];
    if (gr0->op != GGML_OP_GET_ROWS || gr1->op != GGML_OP_GET_ROWS) return false;
    if (!gr0->src[0] || !gr0->src[1] || !gr1->src[0] || !gr1->src[1]) return false;
    if (gr0->src[1]->type != GGML_TYPE_I32 || gr1->src[1]->type != GGML_TYPE_I32) return false;

    if (gr1->src[0] == out.lm_head_w) {
        std::swap(gr0, gr1);
    }
    out.tok_embd_w = gr0->src[0];
    out.tok_ids = gr0->src[1];
    out.pos_embd_w = gr1->src[0];
    out.pos_ids = gr1->src[1];

    const size_t elem_sz = ggml_element_size(out.kv_self_k);
    const size_t row_bytes = static_cast<size_t>(exp_H) * elem_sz;
    if (row_bytes == 0) return false;
    const size_t n_layers = rev_layers.size();
    const size_t total_self_elems = static_cast<size_t>(ggml_nelements(out.kv_self_k));
    if (total_self_elems % (n_layers * exp_H) != 0) return false;

    out.n_ctx = static_cast<uint32_t>(total_self_elems / (n_layers * exp_H));
    out.kv_head = static_cast<uint32_t>((rev_self_k_write_offs[0] - rev_self_k_base_offs[0]) / row_bytes);
    if (out.kv_head + exp_tokens > out.n_ctx) return false;

    out.n_tokens = exp_tokens;
    out.n_kv = exp_n_kv;
    out.n_audio_ctx = exp_audio_ctx;
    out.hidden_size = exp_H;
    out.n_heads = exp_heads;
    out.head_dim = exp_hd;
    out.uses_flash_attn = exp_fa;
    out.layers = std::move(rev_layers);

    uint64_t h = 0x454e434445434445ULL;
    hash_combine(h, (static_cast<uint64_t>(out.hidden_size) << 32) | out.vocab_size);
    hash_combine(h, (static_cast<uint64_t>(out.n_heads) << 32) | out.head_dim);
    hash_combine(h, (static_cast<uint64_t>(out.n_audio_ctx) << 32) | out.n_ctx);
    hash_combine(h, static_cast<uint64_t>(out.layers.size()));
    hash_combine(h, reinterpret_cast<uintptr_t>(out.lm_head_w));
    for (const auto& ly : out.layers) {
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.self_q_w));
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.cross_q_w));
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.fc1_w));
    }
    out.structural_hash = h;
    return true;
}

namespace {

bool match_swiglu_ffn_audio(const ggml_tensor* branch,
                            const ggml_tensor* res,
                            bool allow_res_scale,
                            MatchedConformerFfn& ffn) {
    ffn = MatchedConformerFfn{};
    float sc = 1.0f;
    const ggml_tensor* down_node = allow_res_scale ? match_optional_scale(branch, sc) : branch;
    if (!down_node) return false;
    ffn.res_scale = sc;

    const ggml_tensor* glu_node = nullptr;
    if (!match_linear_audio(down_node, ffn.down_w, ffn.down_b, glu_node)) return false;

    const ggml_tensor* gate_out = nullptr;
    const ggml_tensor* up_out = nullptr;
    const ggml_tensor* g = strip_views(glu_node, /*strip_cont=*/false);
    if (g && g->op == GGML_OP_GLU && ggml_get_glu_op(g) == GGML_GLU_OP_SWIGLU &&
        g->src[0] && g->src[1]) {
        gate_out = g->src[0];
        up_out = g->src[1];
    } else if (g && g->op == GGML_OP_MUL && g->src[0] && g->src[1]) {
        const ggml_tensor* s0 = nullptr;
        const ggml_tensor* s1 = nullptr;
        if (match_unary_op(g->src[0], GGML_UNARY_OP_SILU, s0)) {
            gate_out = s0;
            up_out = g->src[1];
        } else if (match_unary_op(g->src[1], GGML_UNARY_OP_SILU, s1)) {
            gate_out = s1;
            up_out = g->src[0];
        } else {
            return false;
        }
    } else {
        return false;
    }

    const ggml_tensor* gate_in = nullptr;
    const ggml_tensor* up_in = nullptr;
    if (!match_linear_audio(gate_out, ffn.gate_w, ffn.gate_b, gate_in)) return false;
    if (!match_linear_audio(up_out, ffn.up_w, ffn.up_b, up_in)) return false;
    if (!gate_in || gate_in != up_in) return false;

    const ggml_tensor* norm_in = nullptr;
    if (!match_rmsnorm_mul(unwrap_single_view(gate_in), norm_in, ffn.norm_w, ffn.norm_eps)) return false;
    if (norm_in != res) return false;

    if (ffn.gate_w->ne[1] != ffn.up_w->ne[1] || ffn.gate_w->ne[1] != ffn.down_w->ne[0] ||
        ffn.gate_w->ne[0] != ffn.up_w->ne[0] || ffn.gate_w->ne[0] != ffn.down_w->ne[1]) {
        return false;
    }
    if ((ffn.gate_w->ne[1] % 16) != 0 || (ffn.gate_w->ne[0] % 16) != 0) return false;
    ffn.ffn_size = static_cast<uint32_t>(ffn.gate_w->ne[1]);
    return true;
}

bool match_conformer_stem_stage(const ggml_tensor* node,
                                MatchedConformerStemStage& st,
                                const ggml_tensor*& out_prev) {
    st = MatchedConformerStemStage{};
    out_prev = nullptr;
    if (!node) return false;
    const ggml_tensor* cur = node;

    const ggml_tensor* act_in = nullptr;
    if (match_unary_op(cur, GGML_UNARY_OP_SILU, act_in)) {
        st.has_silu = true;
        cur = act_in;
    } else if (match_unary_op(cur, GGML_UNARY_OP_RELU, act_in)) {
        st.has_relu = true;
        cur = act_in;
    }

    if (cur && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        const ggml_tensor* b0 = strip_views(cur->src[0], /*strip_cont=*/false);
        const ggml_tensor* b1 = strip_views(cur->src[1], /*strip_cont=*/false);
        if (is_leaf_weight(b1) && b1->type == GGML_TYPE_F32) {
            st.bias = b1;
            cur = cur->src[0];
        } else if (is_leaf_weight(b0) && b0->type == GGML_TYPE_F32) {
            st.bias = b0;
            cur = cur->src[1];
        } else {
            return false;
        }
    }

    if (!cur) return false;
    if (cur->op == GGML_OP_CONV_2D_DW && cur->src[0] && cur->src[1]) {
        const ggml_tensor* w = cur->src[0];
        const ggml_tensor* x = cur->src[1];
        if (!is_leaf_weight(w) || x->type != GGML_TYPE_F32) return false;
        if (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16) return false;
        if (w->ne[2] != 1 || w->ne[3] != x->ne[2] || x->ne[3] != 1) return false;
        const int32_t s0 = op_param_i32(cur, 0);
        const int32_t s1 = op_param_i32(cur, 1);
        const int32_t p0 = op_param_i32(cur, 2);
        const int32_t p1 = op_param_i32(cur, 3);
        const int32_t d0 = op_param_i32(cur, 4);
        const int32_t d1 = op_param_i32(cur, 5);
        if (s0 <= 0 || s1 <= 0 || p0 < 0 || p1 < 0 || d0 <= 0 || d1 <= 0) return false;
        st.is_depthwise = true;
        st.weight = w;
        st.kw = static_cast<uint32_t>(w->ne[0]);
        st.kh = static_cast<uint32_t>(w->ne[1]);
        st.in_channels = static_cast<uint32_t>(x->ne[2]);
        st.out_channels = static_cast<uint32_t>(cur->ne[2]);
        st.in_w = static_cast<uint32_t>(x->ne[0]);
        st.in_h = static_cast<uint32_t>(x->ne[1]);
        st.out_w = static_cast<uint32_t>(cur->ne[0]);
        st.out_h = static_cast<uint32_t>(cur->ne[1]);
        st.stride_w = static_cast<uint32_t>(s0);
        st.stride_h = static_cast<uint32_t>(s1);
        st.pad_w = static_cast<uint32_t>(p0);
        st.pad_h = static_cast<uint32_t>(p1);
        st.dil_w = static_cast<uint32_t>(d0);
        st.dil_h = static_cast<uint32_t>(d1);
        if (st.bias && static_cast<uint64_t>(ggml_nelements(st.bias)) != st.out_channels) return false;
        out_prev = x;
        return true;
    }

    const ggml_tensor* w = nullptr;
    const ggml_tensor* x = nullptr;
    if (!match_conv2d_raw(cur, w, x, st.stride_w, st.stride_h, st.pad_w, st.pad_h, st.dil_w, st.dil_h)) {
        return false;
    }
    if (x->ne[3] != 1) return false;
    st.is_depthwise = false;
    st.weight = w;
    st.kw = static_cast<uint32_t>(w->ne[0]);
    st.kh = static_cast<uint32_t>(w->ne[1]);
    st.in_channels = static_cast<uint32_t>(w->ne[2]);
    st.out_channels = static_cast<uint32_t>(w->ne[3]);
    st.in_w = static_cast<uint32_t>(x->ne[0]);
    st.in_h = static_cast<uint32_t>(x->ne[1]);
    st.out_w = static_cast<uint32_t>(cur->ne[0]);
    st.out_h = static_cast<uint32_t>(cur->ne[1]);
    if (st.bias && static_cast<uint64_t>(ggml_nelements(st.bias)) != st.out_channels) return false;
    out_prev = x;
    return true;
}

const ggml_tensor* unwrap_cast_and_views(const ggml_tensor* t) {
    while (t) {
        t = strip_views(t, /*strip_cont=*/false);
        if (t && (t->op == GGML_OP_CPY || t->op == GGML_OP_CONT) && t->src[0]) {
            t = t->src[0];
            continue;
        }
        break;
    }
    return t;
}

} // namespace

bool match_stft_mel_graph(const ggml_cgraph* cgraph, MatchedStftMelGraph& out) {
    out = MatchedStftMelGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 7 || n_nodes > 16) return false;

    const ggml_tensor* cur = ggml_graph_node(cg, n_nodes - 1);
    if (!cur || cur->type != GGML_TYPE_F32) return false;
    out.output_tensor = cur;

    if (cur->op == GGML_OP_SCALE && cur->src[0]) {
        out.scale = op_param_f32(cur, 0);
        out.bias = op_param_f32(cur, 1);
        cur = cur->src[0];
    } else if (cur->op == GGML_OP_CLAMP && cur->src[0]) {
        out.has_clamp = true;
        out.clamp_min = op_param_f32(cur, 0);
        out.clamp_max = op_param_f32(cur, 1);
        cur = cur->src[0];
    }

    // mel = MUL_MAT(spec [n_fft_bins, n_frames], inp_filters [n_fft_bins, n_mel]) -> [n_frames, n_mel]
    if (!cur || cur->op != GGML_OP_MUL_MAT || !cur->src[0] || !cur->src[1]) return false;
    const ggml_tensor* power = cur->src[0];
    const ggml_tensor* filters = cur->src[1];
    if (filters->op != GGML_OP_NONE || filters->type != GGML_TYPE_F32) return false;
    if (power->type != GGML_TYPE_F32 || power->ne[2] != 1 || power->ne[3] != 1) return false;
    if (power->op == GGML_OP_SQRT && power->src[0]) {
        out.use_magnitude = true;
        power = power->src[0];
    }

    // power = ADD(VIEW(SQR(dft_out), 0), VIEW(SQR(dft_out), n_fft_bins * 4))
    if (power->op != GGML_OP_ADD || !power->src[0] || !power->src[1]) return false;
    const ggml_tensor* v0 = power->src[0];
    const ggml_tensor* v1 = power->src[1];
    if (v0->op != GGML_OP_VIEW || v1->op != GGML_OP_VIEW) return false;
    const ggml_tensor* sqr0 = v0->src[0] ? v0->src[0] : v0->view_src;
    const ggml_tensor* sqr1 = v1->src[0] ? v1->src[0] : v1->view_src;
    if (!sqr0 || sqr0 != sqr1 || sqr0->op != GGML_OP_SQR || !sqr0->src[0]) return false;

    const uint32_t n_fft_bins = static_cast<uint32_t>(power->ne[0]);
    const uint32_t n_frames = static_cast<uint32_t>(power->ne[1]);
    const size_t half_off = static_cast<size_t>(n_fft_bins) * sizeof(float);
    const bool offs_ok = (v0->view_offs == 0 && v1->view_offs == half_off) ||
                         (v1->view_offs == 0 && v0->view_offs == half_off);
    if (!offs_ok || sqr0->ne[0] != static_cast<int64_t>(2u * n_fft_bins) ||
        sqr0->ne[1] != static_cast<int64_t>(n_frames)) {
        return false;
    }

    // dft_out = MUL_MAT(inp_dft [frame_size, 2*n_fft_bins], frames [frame_size, n_frames])
    const ggml_tensor* dft_mm = sqr0->src[0];
    if (!dft_mm || dft_mm->op != GGML_OP_MUL_MAT || !dft_mm->src[0] || !dft_mm->src[1]) return false;
    const ggml_tensor* inp_dft = dft_mm->src[0];
    const ggml_tensor* frames = dft_mm->src[1];
    if (inp_dft->op != GGML_OP_NONE || inp_dft->type != GGML_TYPE_F32) return false;
    if (frames->op == GGML_OP_CONT && frames->src[0]) frames = frames->src[0];
    if (!frames || frames->op != GGML_OP_VIEW) return false;
    const ggml_tensor* samples = frames->src[0] ? frames->src[0] : frames->view_src;
    if (!samples || samples->op != GGML_OP_NONE || samples->type != GGML_TYPE_F32) return false;
    if (frames->nb[0] != sizeof(float) || (frames->nb[1] % sizeof(float)) != 0 || frames->view_offs != 0) {
        return false;
    }

    const uint32_t frame_size = static_cast<uint32_t>(frames->ne[0]);
    const uint32_t hop_length = static_cast<uint32_t>(frames->nb[1] / sizeof(float));
    const uint32_t n_mel = static_cast<uint32_t>(filters->ne[1]);
    if (frame_size == 0 || n_frames == 0 || n_fft_bins == 0 || n_mel == 0 ||
        inp_dft->ne[0] != static_cast<int64_t>(frame_size) ||
        inp_dft->ne[1] != static_cast<int64_t>(2u * n_fft_bins) ||
        filters->ne[0] != static_cast<int64_t>(n_fft_bins) ||
        out.output_tensor->ne[0] != static_cast<int64_t>(n_frames) ||
        out.output_tensor->ne[1] != static_cast<int64_t>(n_mel)) {
        return false;
    }

    out.inp_samples = samples;
    out.frames_view = frames;
    out.inp_dft = inp_dft;
    out.inp_filters = filters;
    out.frame_size = frame_size;
    out.n_frames = n_frames;
    out.hop_length = hop_length;
    out.n_fft_bins = n_fft_bins;
    out.n_mel = n_mel;
    uint64_t h = 0x535446544d454c01ULL;
    hash_combine(h, (static_cast<uint64_t>(n_frames) << 32) | frame_size);
    hash_combine(h, (static_cast<uint64_t>(n_fft_bins) << 32) | n_mel);
    hash_combine(h, static_cast<uint64_t>(hop_length));
    hash_combine(h, static_cast<uint64_t>(out.use_magnitude ? 1u : 0u));
    out.structural_hash = h;
    return true;
}

bool match_conformer_encoder_graph(const ggml_cgraph* cgraph, MatchedConformerEncoderGraph& out) {
    out = MatchedConformerEncoderGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 30) return false;

    const ggml_tensor* cur = ggml_graph_node(cg, n_nodes - 1);
    if (!cur) return false;
    out.output_tensor = cur;

    // 1. Optional trailing linear projection bridge (e.g. mm.a.fc)
    {
        const ggml_tensor *pw = nullptr, *pb = nullptr, *pin = nullptr;
        if (match_linear_audio(cur, pw, pb, pin)) {
            out.out_proj_w = pw;
            out.out_proj_b = pb;
            out.out_dim = static_cast<uint32_t>(pw->ne[1]);
            cur = strip_views(pin, /*strip_cont=*/false);
        }
    }

    // 2. Optional final RMSNorm (post_ln)
    {
        const ggml_tensor *nx = nullptr, *nw = nullptr;
        float neps = 1e-6f;
        if (match_rmsnorm_mul(unwrap_single_view(cur), nx, nw, neps)) {
            out.post_norm_w = nw;
            out.post_norm_eps = neps;
            cur = nx;
        }
    }

    // 3. Peel Macaron Conformer layers in reverse:
    //    FFN2 -> ConvModule -> SelfAttn -> FFN1
    std::vector<MatchedConformerLayer> rev_layers;
    uint32_t exp_H = 0, exp_S = 0, exp_heads = 0, exp_hd = 0;
    bool exp_fa = true;
    const ggml_tensor* exp_pos = nullptr;

    while (cur && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        MatchedConformerLayer ly{};
        ly.layer_out = cur;

        // 3a. FFN 2 (half step)
        const ggml_tensor* pre_ffn2 = nullptr;
        if (match_swiglu_ffn_audio(cur->src[0], cur->src[1], /*allow_res_scale=*/true, ly.ffn2)) {
            pre_ffn2 = cur->src[1];
        } else if (match_swiglu_ffn_audio(cur->src[1], cur->src[0], /*allow_res_scale=*/true, ly.ffn2)) {
            pre_ffn2 = cur->src[0];
        } else {
            break;
        }

        // 3b. Conformer Conv Module
        if (!pre_ffn2 || pre_ffn2->op != GGML_OP_ADD || !pre_ffn2->src[0] || !pre_ffn2->src[1]) return false;
        const ggml_tensor* pre_conv = nullptr;
        auto try_conv = [&](const ggml_tensor* branch, const ggml_tensor* res) -> bool {
            const ggml_tensor* silu_n = nullptr;
            if (!match_linear_audio(branch, ly.conv_pw2_w, ly.conv_pw2_b, silu_n)) return false;
            const ggml_tensor* aff_n = nullptr;
            if (!match_unary_op(silu_n, GGML_UNARY_OP_SILU, aff_n)) return false;

            // Folded BN affine: ADD(MUL(x, conv_norm_w), conv_norm_b)
            if (!aff_n || aff_n->op != GGML_OP_ADD || !aff_n->src[0] || !aff_n->src[1]) return false;
            const ggml_tensor* mul_n = nullptr;
            if (is_leaf_weight(aff_n->src[1]) && aff_n->src[1]->type == GGML_TYPE_F32) {
                ly.conv_bn_b = aff_n->src[1];
                mul_n = aff_n->src[0];
            } else if (is_leaf_weight(aff_n->src[0]) && aff_n->src[0]->type == GGML_TYPE_F32) {
                ly.conv_bn_b = aff_n->src[0];
                mul_n = aff_n->src[1];
            } else {
                return false;
            }
            if (!mul_n || mul_n->op != GGML_OP_MUL || !mul_n->src[0] || !mul_n->src[1]) return false;
            const ggml_tensor* dw_b_add = nullptr;
            if (is_leaf_weight(mul_n->src[1]) && mul_n->src[1]->type == GGML_TYPE_F32) {
                ly.conv_bn_w = mul_n->src[1];
                dw_b_add = mul_n->src[0];
            } else if (is_leaf_weight(mul_n->src[0]) && mul_n->src[0]->type == GGML_TYPE_F32) {
                ly.conv_bn_w = mul_n->src[0];
                dw_b_add = mul_n->src[1];
            } else {
                return false;
            }

            // Optional conv_dw_b: ADD(ssm_conv, conv_dw_b)
            const ggml_tensor* ssm_n = dw_b_add;
            if (dw_b_add && dw_b_add->op == GGML_OP_ADD && dw_b_add->src[0] && dw_b_add->src[1]) {
                if (is_leaf_weight(dw_b_add->src[1]) && dw_b_add->src[1]->type == GGML_TYPE_F32) {
                    ly.conv_dw_b = dw_b_add->src[1];
                    ssm_n = dw_b_add->src[0];
                } else if (is_leaf_weight(dw_b_add->src[0]) && dw_b_add->src[0]->type == GGML_TYPE_F32) {
                    ly.conv_dw_b = dw_b_add->src[0];
                    ssm_n = dw_b_add->src[1];
                }
            }
            if (!ssm_n || ssm_n->op != GGML_OP_SSM_CONV || !ssm_n->src[0] || !ssm_n->src[1]) return false;
            if (!is_leaf_weight(ssm_n->src[1]) || ssm_n->src[1]->type != GGML_TYPE_F32) return false;
            ly.conv_dw_w = ssm_n->src[1];
            ly.conv_kernel_size = static_cast<uint32_t>(ly.conv_dw_w->ne[0]);
            const uint32_t ch = static_cast<uint32_t>(ly.conv_dw_w->ne[1]);
            if (ly.conv_kernel_size < 1u || ch == 0 || (ch % 16u) != 0) return false;
            if (static_cast<uint64_t>(ggml_nelements(ly.conv_bn_w)) != ch ||
                static_cast<uint64_t>(ggml_nelements(ly.conv_bn_b)) != ch) {
                return false;
            }
            if (ly.conv_dw_b && static_cast<uint64_t>(ggml_nelements(ly.conv_dw_b)) != ch) return false;

            const ggml_tensor* pad_n = ssm_n->src[0];
            if (!pad_n || pad_n->op != GGML_OP_PAD || !pad_n->src[0]) return false;
            const int32_t lp0 = op_param_i32(pad_n, 0);
            const int32_t rp0 = op_param_i32(pad_n, 1);
            if (lp0 < 0 || rp0 < 0 || op_param_i32(pad_n, 8) != 0) return false;
            if (static_cast<uint32_t>(lp0 + rp0) != ly.conv_kernel_size - 1u) return false;
            ly.conv_pad_left = static_cast<uint32_t>(lp0);
            ly.conv_pad_right = static_cast<uint32_t>(rp0);

            // CONT(TRANSPOSE(MUL(val_view, SIGMOID([CONT](gate_view)))))
            const ggml_tensor* ct = pad_n->src[0];
            if (!ct || ct->op != GGML_OP_CONT || !ct->src[0] ||
                ct->src[0]->op != GGML_OP_TRANSPOSE || !ct->src[0]->src[0]) {
                return false;
            }
            const ggml_tensor* glu_m = ct->src[0]->src[0];
            if (!glu_m || glu_m->op != GGML_OP_MUL || !glu_m->src[0] || !glu_m->src[1]) return false;

            const ggml_tensor* val_v = nullptr;
            const ggml_tensor* gate_v = nullptr;
            const ggml_tensor* sig_in = nullptr;
            if (match_unary_op(glu_m->src[1], GGML_UNARY_OP_SIGMOID, sig_in)) {
                val_v = glu_m->src[0];
                gate_v = (sig_in->op == GGML_OP_CONT && sig_in->src[0]) ? sig_in->src[0] : sig_in;
            } else if (match_unary_op(glu_m->src[0], GGML_UNARY_OP_SIGMOID, sig_in)) {
                val_v = glu_m->src[1];
                gate_v = (sig_in->op == GGML_OP_CONT && sig_in->src[0]) ? sig_in->src[0] : sig_in;
            } else {
                return false;
            }
            if (!val_v || !gate_v || val_v->op != GGML_OP_VIEW || gate_v->op != GGML_OP_VIEW) return false;
            if (!val_v->src[0] || val_v->src[0] != gate_v->src[0]) return false;
            const ggml_tensor* pw1_out = val_v->src[0];
            if (pw1_out->ne[0] != static_cast<int64_t>(2u * ch) ||
                val_v->ne[0] != static_cast<int64_t>(ch) || gate_v->ne[0] != static_cast<int64_t>(ch)) {
                return false;
            }
            if (val_v->view_offs != 0 || gate_v->view_offs != static_cast<size_t>(ch) * sizeof(float)) {
                return false;
            }

            const ggml_tensor* pw1_in = nullptr;
            if (!match_linear_audio(pw1_out, ly.conv_pw1_w, ly.conv_pw1_b, pw1_in)) return false;
            if (ly.conv_pw1_w->ne[0] != static_cast<int64_t>(ch) ||
                ly.conv_pw1_w->ne[1] != static_cast<int64_t>(2u * ch) ||
                ly.conv_pw2_w->ne[0] != static_cast<int64_t>(ch) ||
                ly.conv_pw2_w->ne[1] != static_cast<int64_t>(ch)) {
                return false;
            }
            const ggml_tensor* norm_in = nullptr;
            if (!match_rmsnorm_mul(unwrap_single_view(pw1_in), norm_in,
                                   ly.conv_norm_pre_w, ly.conv_norm_pre_eps)) {
                return false;
            }
            if (norm_in != res) return false;
            pre_conv = res;
            return true;
        };
        if (!try_conv(pre_ffn2->src[0], pre_ffn2->src[1]) &&
            !try_conv(pre_ffn2->src[1], pre_ffn2->src[0])) {
            return false;
        }

        // 3c. Self-Attention (QK-Norm + RoPE)
        if (!pre_conv || pre_conv->op != GGML_OP_ADD || !pre_conv->src[0] || !pre_conv->src[1]) return false;
        const ggml_tensor* pre_attn = nullptr;
        uint32_t ly_heads = 0, ly_hd = 0, ly_S = 0;
        bool ly_fa = true;
        const ggml_tensor* ly_pos = nullptr;

        auto try_attn = [&](const ggml_tensor* branch, const ggml_tensor* res) -> bool {
            const ggml_tensor* o_in = nullptr;
            if (!match_linear_audio(branch, ly.o_w, ly.o_b, o_in)) return false;
            const ggml_tensor* core = strip_views(o_in, /*strip_cont=*/true);

            const ggml_tensor* q_src = nullptr;
            const ggml_tensor* k_src = nullptr;
            const ggml_tensor* v_src = nullptr;

            if (core && core->op == GGML_OP_FLASH_ATTN_EXT) {
                if (!core->src[0] || !core->src[1] || !core->src[2]) return false;
                if (core->src[3] != nullptr || core->src[4] != nullptr || core->src[5] != nullptr) return false;
                if (op_param_f32(core, 1) != 0.0f || op_param_f32(core, 2) != 0.0f) return false;
                ly_fa = true;
                ly.attn_scale = op_param_f32(core, 0);
                q_src = core->src[0];
                k_src = core->src[1];
                v_src = core->src[2];
                ly_hd = static_cast<uint32_t>(q_src->ne[0]);
                ly_S = static_cast<uint32_t>(q_src->ne[1]);
                ly_heads = static_cast<uint32_t>(q_src->ne[2]);
                if (q_src->ne[3] != 1) return false;
            } else if (core && core->op == GGML_OP_MUL_MAT && core->src[0] && core->src[1]) {
                const ggml_tensor* sm = core->src[1];
                if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0] || sm->src[1] != nullptr) return false;
                const ggml_tensor* kq = sm->src[0];
                if (!kq || kq->op != GGML_OP_MUL_MAT || !kq->src[0] || !kq->src[1]) return false;
                ly_fa = false;
                ly.attn_scale = op_param_f32(sm, 0);
                q_src = kq->src[1];
                k_src = kq->src[0];
                v_src = core->src[0];
                ly_hd = static_cast<uint32_t>(q_src->ne[0]);
                ly_S = static_cast<uint32_t>(q_src->ne[1]);
                ly_heads = static_cast<uint32_t>(q_src->ne[2]);
                if (q_src->ne[3] != 1) return false;
            } else {
                return false;
            }

            const ggml_tensor* q_cur = unwrap_cast_and_views(q_src);
            const ggml_tensor* k_cur = unwrap_cast_and_views(k_src);
            const ggml_tensor* v_cur = unwrap_cast_and_views(v_src);
            if (!q_cur || !k_cur || !v_cur) return false;

            if (q_cur->op == GGML_OP_ROPE) {
                if (k_cur->op != GGML_OP_ROPE || !q_cur->src[0] || !k_cur->src[0]) return false;
                if (q_cur->src[1] != k_cur->src[1] || !q_cur->src[1] || q_cur->src[1]->type != GGML_TYPE_I32) {
                    return false;
                }
                if (op_param_i32(q_cur, 15) != 0 || op_param_i32(k_cur, 15) != 0) return false;
                ly.has_rope = true;
                parse_rope_params(q_cur, ly.rope);
                if (ly.rope.mode != GGML_ROPE_TYPE_NEOX && ly.rope.mode != GGML_ROPE_TYPE_NORMAL) return false;
                ly_pos = q_cur->src[1];
                q_cur = q_cur->src[0];
                k_cur = k_cur->src[0];
            } else {
                if (k_cur->op == GGML_OP_ROPE) return false;
                ly.has_rope = false;
            }

            // Optional per-head QK RMSNorm
            {
                const ggml_tensor *qn_in = nullptr, *qn_w = nullptr;
                float qn_eps = 1e-6f;
                if (match_rmsnorm_mul(unwrap_single_view(q_cur), qn_in, qn_w, qn_eps)) {
                    const ggml_tensor *kn_in = nullptr, *kn_w = nullptr;
                    float kn_eps = 1e-6f;
                    if (!match_rmsnorm_mul(unwrap_single_view(k_cur), kn_in, kn_w, kn_eps)) return false;
                    if (qn_w->ne[0] != static_cast<int64_t>(ly_hd) ||
                        kn_w->ne[0] != static_cast<int64_t>(ly_hd)) {
                        return false;
                    }
                    ly.q_norm_w = qn_w;
                    ly.k_norm_w = kn_w;
                    ly.qk_norm_eps = qn_eps;
                    q_cur = qn_in;
                    k_cur = kn_in;
                }
            }

            const ggml_tensor *q_in = nullptr, *k_in = nullptr, *v_in = nullptr;
            if (!match_linear_audio(strip_views(q_cur, /*strip_cont=*/true), ly.q_w, ly.q_b, q_in)) return false;
            if (!match_linear_audio(strip_views(k_cur, /*strip_cont=*/true), ly.k_w, ly.k_b, k_in)) return false;
            if (!match_linear_audio(strip_views(v_cur, /*strip_cont=*/true), ly.v_w, ly.v_b, v_in)) return false;
            if (!q_in || q_in != k_in || q_in != v_in) return false;

            const ggml_tensor* norm_in = nullptr;
            if (!match_rmsnorm_mul(unwrap_single_view(q_in), norm_in,
                                   ly.attn_norm_w, ly.attn_norm_eps)) {
                return false;
            }
            if (norm_in != res) return false;
            pre_attn = res;
            return true;
        };
        if (!try_attn(pre_conv->src[0], pre_conv->src[1]) &&
            !try_attn(pre_conv->src[1], pre_conv->src[0])) {
            return false;
        }

        // 3d. FFN 1 (half step)
        if (!pre_attn || pre_attn->op != GGML_OP_ADD || !pre_attn->src[0] || !pre_attn->src[1]) return false;
        const ggml_tensor* pre_ffn1 = nullptr;
        if (match_swiglu_ffn_audio(pre_attn->src[0], pre_attn->src[1], /*allow_res_scale=*/true, ly.ffn1)) {
            pre_ffn1 = pre_attn->src[1];
        } else if (match_swiglu_ffn_audio(pre_attn->src[1], pre_attn->src[0], /*allow_res_scale=*/true, ly.ffn1)) {
            pre_ffn1 = pre_attn->src[0];
        } else {
            return false;
        }

        const uint32_t ly_H = ly_heads * ly_hd;
        if (ly_H == 0 || (ly_H % 16u) != 0 || (ly_hd % 8u) != 0 || ly_S == 0) return false;
        if (ly.o_w->ne[0] != static_cast<int64_t>(ly_H) || ly.o_w->ne[1] != static_cast<int64_t>(ly_H) ||
            ly.q_w->ne[0] != static_cast<int64_t>(ly_H) || ly.q_w->ne[1] != static_cast<int64_t>(ly_H) ||
            ly.k_w->ne[0] != static_cast<int64_t>(ly_H) || ly.k_w->ne[1] != static_cast<int64_t>(ly_H) ||
            ly.v_w->ne[0] != static_cast<int64_t>(ly_H) || ly.v_w->ne[1] != static_cast<int64_t>(ly_H)) {
            return false;
        }
        if (rev_layers.empty()) {
            exp_H = ly_H;
            exp_S = ly_S;
            exp_heads = ly_heads;
            exp_hd = ly_hd;
            exp_fa = ly_fa;
            exp_pos = ly_pos;
        } else {
            if (ly_H != exp_H || ly_S != exp_S || ly_heads != exp_heads ||
                ly_hd != exp_hd || ly_fa != exp_fa || ly_pos != exp_pos) {
                return false;
            }
        }
        rev_layers.push_back(ly);
        cur = pre_ffn1;
    }

    if (rev_layers.empty() || !cur) return false;
    std::reverse(rev_layers.begin(), rev_layers.end());

    // 4. Match Conv2D/DW Subsampling Stem:
    //    pre_encode_out -> RESHAPE_2D -> CONT(PERMUTE(0,2,1,3)) -> [Conv2D / Conv2D_DW]+ -> CONT(TRANSPOSE(inp))
    const ggml_tensor* flat = nullptr;
    if (!match_linear_audio(cur, out.pre_enc_out_w, out.pre_enc_out_b, flat)) return false;
    if (out.pre_enc_out_w->ne[1] != static_cast<int64_t>(exp_H)) return false;

    const ggml_tensor* r2d = flat;
    if (!r2d || r2d->op != GGML_OP_RESHAPE || !r2d->src[0]) return false;
    const ggml_tensor* pcont = r2d->src[0];
    if (!pcont || pcont->op != GGML_OP_CONT || !pcont->src[0] ||
        pcont->src[0]->op != GGML_OP_PERMUTE || !pcont->src[0]->src[0]) {
        return false;
    }
    const ggml_tensor* perm = pcont->src[0];
    const ggml_tensor* stem_cur = perm->src[0];
    // Verify permute maps [F', T', C, 1] -> [F', C, T', 1]
    if (stem_cur->ne[3] != 1 || perm->ne[0] != stem_cur->ne[0] ||
        perm->ne[1] != stem_cur->ne[2] || perm->ne[2] != stem_cur->ne[1] ||
        r2d->ne[0] != stem_cur->ne[0] * stem_cur->ne[2] ||
        r2d->ne[1] != static_cast<int64_t>(exp_S)) {
        return false;
    }

    std::vector<MatchedConformerStemStage> rev_stem;
    while (stem_cur && stem_cur->op != GGML_OP_NONE) {
        if (stem_cur->op == GGML_OP_CONT && stem_cur->src[0] &&
            stem_cur->src[0]->op == GGML_OP_TRANSPOSE && stem_cur->src[0]->src[0] &&
            stem_cur->src[0]->src[0]->op == GGML_OP_NONE) {
            break;
        }
        MatchedConformerStemStage st{};
        const ggml_tensor* prev = nullptr;
        if (!match_conformer_stem_stage(stem_cur, st, prev)) return false;
        rev_stem.push_back(st);
        stem_cur = prev;
    }
    if (rev_stem.empty()) return false;
    if (!stem_cur || stem_cur->op != GGML_OP_CONT || !stem_cur->src[0] ||
        stem_cur->src[0]->op != GGML_OP_TRANSPOSE || !stem_cur->src[0]->src[0]) {
        return false;
    }
    const ggml_tensor* raw_inp = stem_cur->src[0]->src[0];
    if (raw_inp->op != GGML_OP_NONE || raw_inp->type != GGML_TYPE_F32 ||
        raw_inp->ne[0] <= 0 || raw_inp->ne[1] <= 0 || raw_inp->ne[2] != 1 || raw_inp->ne[3] != 1) {
        return false;
    }
    std::reverse(rev_stem.begin(), rev_stem.end());
    if (rev_stem[0].in_channels != 1u ||
        rev_stem[0].in_w != static_cast<uint32_t>(raw_inp->ne[1]) ||
        rev_stem[0].in_h != static_cast<uint32_t>(raw_inp->ne[0])) {
        return false;
    }

    out.input_tensor = raw_inp;
    out.pos_tensor = exp_pos;
    out.raw_frames = static_cast<uint32_t>(raw_inp->ne[0]);
    out.n_mel = static_cast<uint32_t>(raw_inp->ne[1]);
    out.stem_stages = std::move(rev_stem);
    out.S = exp_S;
    out.hidden_size = exp_H;
    out.n_heads = exp_heads;
    out.head_dim = exp_hd;
    out.uses_flash_attn = exp_fa;
    out.layers = std::move(rev_layers);
    if (!out.out_proj_w) out.out_dim = exp_H;

    uint64_t h = 0x434f4e464f524dULL;
    hash_combine(h, (static_cast<uint64_t>(out.raw_frames) << 32) | out.n_mel);
    hash_combine(h, (static_cast<uint64_t>(out.S) << 32) | out.hidden_size);
    hash_combine(h, (static_cast<uint64_t>(out.n_heads) << 32) | out.head_dim);
    hash_combine(h, (static_cast<uint64_t>(out.out_dim) << 32) | out.layers.size());
    hash_combine(h, reinterpret_cast<uintptr_t>(out.pre_enc_out_w));
    hash_combine(h, reinterpret_cast<uintptr_t>(out.out_proj_w));
    for (const auto& s : out.stem_stages) {
        hash_combine(h, reinterpret_cast<uintptr_t>(s.weight));
        hash_combine(h, (static_cast<uint64_t>(s.out_h) << 32) | s.out_w);
        hash_combine(h, (static_cast<uint64_t>(s.out_channels) << 16) |
                        (s.is_depthwise ? 4ULL : 0ULL) | (s.has_silu ? 2ULL : 0ULL) | (s.has_relu ? 1ULL : 0ULL));
    }
    for (const auto& ly : out.layers) {
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.q_w));
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.conv_dw_w));
        hash_combine(h, static_cast<uint64_t>(ly.conv_kernel_size));
        hash_combine(h, static_cast<uint64_t>(ly.ffn1.ffn_size));
        hash_combine(h, static_cast<uint64_t>(ly.ffn2.ffn_size));
    }
    out.structural_hash = h;
    return true;
}

bool match_streaming_conformer_graph(const ggml_cgraph* cgraph, MatchedStreamingConformerGraph& out) {
    out = MatchedStreamingConformerGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 40) return false;

    auto match_clamped_linear_audio = [](const ggml_tensor* node,
                                         const ggml_tensor*& out_w,
                                         const ggml_tensor*& out_b,
                                         const ggml_tensor*& out_x,
                                         MatchedVitClamp& out_clamp) -> bool {
        out_clamp = MatchedVitClamp{};
        const ggml_tensor* cur_n = unwrap_single_view(node);
        // Optional bias AFTER out_clamp (e.g. build_mm + bias)
        out_b = nullptr;
        if (cur_n && cur_n->op == GGML_OP_ADD && cur_n->src[0] && cur_n->src[1]) {
            if (is_leaf_weight(cur_n->src[1]) && cur_n->src[1]->type == GGML_TYPE_F32 && cur_n->src[1]->ne[1] == 1) {
                out_b = cur_n->src[1];
                cur_n = unwrap_single_view(cur_n->src[0]);
            } else if (is_leaf_weight(cur_n->src[0]) && cur_n->src[0]->type == GGML_TYPE_F32 && cur_n->src[0]->ne[1] == 1) {
                out_b = cur_n->src[0];
                cur_n = unwrap_single_view(cur_n->src[1]);
            }
        }
        if (cur_n && cur_n->op == GGML_OP_CLAMP && cur_n->src[0]) {
            out_clamp.has_out = true;
            out_clamp.out_min = op_param_f32(cur_n, 0);
            out_clamp.out_max = op_param_f32(cur_n, 1);
            cur_n = unwrap_single_view(cur_n->src[0]);
        }
        const ggml_tensor* inner_b = nullptr;
        if (!match_linear_audio(cur_n, out_w, inner_b, out_x)) return false;
        if (inner_b) {
            if (out_b) return false;
            out_b = inner_b;
        }
        if (out_b && out_b->ne[0] != out_w->ne[1]) return false;
        const ggml_tensor* x_u = unwrap_single_view(out_x);
        if (x_u && x_u->op == GGML_OP_CLAMP && x_u->src[0]) {
            out_clamp.has_in = true;
            out_clamp.in_min = op_param_f32(x_u, 0);
            out_clamp.in_max = op_param_f32(x_u, 1);
            out_x = x_u->src[0];
        }
        return true;
    };

    // Map each GGML_OP_CONCAT tensor -> its streaming state_out node (captured as graph output)
    // and locate any scalar state_out_pos = SCALE_BIAS(state_in_pos, 1.0, n_pos).
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> concat_to_state_out;
    const ggml_tensor* cand_pos_in = nullptr;
    const ggml_tensor* cand_pos_out = nullptr;
    float cand_pos_delta = 0.0f;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* nd = ggml_graph_node(cg, i);
        if (!nd) continue;
        if (nd->op == GGML_OP_SCALE && nd->src[0] && nd->src[0]->op == GGML_OP_NONE &&
            nd->ne[0] == 1 && nd->ne[1] == 1 && nd->ne[2] == 1 && nd->ne[3] == 1 &&
            op_param_f32(nd, 0) == 1.0f && op_param_f32(nd, 1) > 0.0f) {
            cand_pos_in = nd->src[0];
            cand_pos_out = nd;
            cand_pos_delta = op_param_f32(nd, 1);
        }
        // State-out shapes: either RESHAPE_2D(CONT(VIEW(concat))) or CONT(VIEW(concat))
        const ggml_tensor* c = (nd->op == GGML_OP_RESHAPE && nd->src[0]) ? nd->src[0] : nd;
        if (c && c->op == GGML_OP_CONT && c->src[0] && c->src[0]->op == GGML_OP_VIEW &&
            c->src[0]->src[0] && c->src[0]->src[0]->op == GGML_OP_CONCAT) {
            const ggml_tensor* cat = c->src[0]->src[0];
            // Prefer the outermost reshaped node if both CONT and RESHAPE exist
            auto it = concat_to_state_out.find(cat);
            if (it == concat_to_state_out.end() || nd->op == GGML_OP_RESHAPE) {
                concat_to_state_out[cat] = nd;
            }
        }
    }

    const ggml_tensor* cur = ggml_graph_node(cg, n_nodes - 1);
    if (!cur) return false;
    out.output_tensor = cur;

    // 1. Optional Audio Multimodal Embedder tail:
    //    [audio_out_proj(+b)] -> RMSNorm([* mm_soft_emb_norm_w]) -> [mm_input_proj]
    {
        const ggml_tensor *pw = nullptr, *pb = nullptr, *px = nullptr;
        MatchedVitClamp pc;
        if (match_clamped_linear_audio(cur, pw, pb, px, pc)) {
            const ggml_tensor* after_mm = unwrap_single_view(px);
            const ggml_tensor* rn_in = nullptr;
            const ggml_tensor* rn_w = nullptr;
            float rn_eps = 1e-6f;
            bool matched_rn = false;
            if (match_rmsnorm_mul(after_mm, rn_in, rn_w, rn_eps)) {
                matched_rn = true;
            } else if (after_mm && after_mm->op == GGML_OP_RMS_NORM && after_mm->src[0]) {
                rn_in = after_mm->src[0];
                rn_eps = op_param_f32(after_mm, 0);
                matched_rn = true;
            }
            if (matched_rn) {
                out.mm_input_proj_w = pw;
                out.mm_input_proj_b = pb;
                out.mm_input_proj_clamp = pc;
                out.out_dim = static_cast<uint32_t>(pw->ne[1]);
                out.has_final_rms_norm = true;
                out.final_rms_eps = rn_eps;
                out.final_rms_w = rn_w;
                cur = unwrap_single_view(rn_in);

                // Optional audio_out_proj before final RMSNorm
                const ggml_tensor *aw = nullptr, *ab = nullptr, *ax = nullptr;
                MatchedVitClamp ac;
                if (match_clamped_linear_audio(cur, aw, ab, ax, ac)) {
                    out.audio_out_proj_w = aw;
                    out.audio_out_proj_b = ab;
                    out.audio_out_proj_clamp = ac;
                    cur = unwrap_single_view(ax);
                }
            }
        }
    }

    auto match_silu_ffn = [&](const ggml_tensor* branch, const ggml_tensor* res,
                              MatchedStreamConfFfn& ffn) -> bool {
        ffn = MatchedStreamConfFfn{};
        const ggml_tensor* b = unwrap_single_view(branch);
        if (!b) return false;
        if (b->op == GGML_OP_SCALE && b->src[0] && op_param_f32(b, 1) == 0.0f) {
            ffn.res_scale = op_param_f32(b, 0);
            b = unwrap_single_view(b->src[0]);
        }
        {
            const ggml_tensor *pnx = nullptr, *pnw = nullptr;
            float pneps = 1e-6f;
            if (match_rmsnorm_mul(b, pnx, pnw, pneps)) {
                ffn.post_norm_w = pnw;
                ffn.post_norm_eps = pneps;
                b = unwrap_single_view(pnx);
            }
        }
        const ggml_tensor* down_in = nullptr;
        if (!match_clamped_linear_audio(b, ffn.down_w, ffn.down_b, down_in, ffn.down_clamp)) {
            return false;
        }
        const ggml_tensor* silu_in = nullptr;
        if (!match_unary_op(unwrap_single_view(down_in), GGML_UNARY_OP_SILU, silu_in)) return false;
        const ggml_tensor* up_in = nullptr;
        if (!match_clamped_linear_audio(silu_in, ffn.up_w, ffn.up_b, up_in, ffn.up_clamp)) {
            return false;
        }
        if (ffn.up_w->ne[1] != ffn.down_w->ne[0]) return false;
        ffn.ffn_size = static_cast<uint32_t>(ffn.up_w->ne[1]);
        const ggml_tensor* norm_in = nullptr;
        if (!match_rmsnorm_mul(unwrap_single_view(up_in), norm_in, ffn.norm_w, ffn.norm_eps)) {
            return false;
        }
        return unwrap_single_view(norm_in) == unwrap_single_view(res);
    };

    // 2. Peel streaming Macaron Conformer layers in reverse:
    //    [ln_2?] -> FFN2 -> ConvModule -> ChunkedLocalRpeAttn -> FFN1
    std::vector<MatchedStreamConfLayer> rev_layers;
    uint32_t exp_H = 0, exp_S = 0, exp_heads = 0, exp_hd = 0, exp_C = 0, exp_P = 0;
    const ggml_tensor* exp_pos_emb = nullptr;
    const ggml_tensor* exp_kq_mask = nullptr;

    while (cur) {
        MatchedStreamConfLayer ly{};
        ly.layer_out = cur;
        const ggml_tensor* body = unwrap_single_view(cur);

        // Optional layer-end RMSNorm (ln_2)
        {
            const ggml_tensor *lx = nullptr, *lw = nullptr;
            float leps = 1e-6f;
            if (match_rmsnorm_mul(body, lx, lw, leps)) {
                ly.ln2_w = lw;
                ly.ln2_eps = leps;
                body = unwrap_single_view(lx);
            }
        }
        if (!body || body->op != GGML_OP_ADD || !body->src[0] || !body->src[1]) break;

        // 2a. FFN 2
        const ggml_tensor* pre_ffn2 = nullptr;
        if (match_silu_ffn(body->src[0], body->src[1], ly.ffn2)) {
            pre_ffn2 = body->src[1];
        } else if (match_silu_ffn(body->src[1], body->src[0], ly.ffn2)) {
            pre_ffn2 = body->src[0];
        } else {
            break;
        }

        // 2b. Streaming Causal Conv Module
        if (!pre_ffn2 || pre_ffn2->op != GGML_OP_ADD || !pre_ffn2->src[0] || !pre_ffn2->src[1]) return false;
        const ggml_tensor* pre_conv = nullptr;
        auto try_stream_conv = [&](const ggml_tensor* branch, const ggml_tensor* res) -> bool {
            const ggml_tensor* silu_n = nullptr;
            if (!match_clamped_linear_audio(branch, ly.conv_pw2_w, ly.conv_pw2_b, silu_n, ly.conv_pw2_clamp)) {
                return false;
            }
            const ggml_tensor* after_norm = nullptr;
            if (!match_unary_op(unwrap_single_view(silu_n), GGML_UNARY_OP_SILU, after_norm)) return false;

            const ggml_tensor* dw_out = unwrap_single_view(after_norm);
            {
                const ggml_tensor *cnx = nullptr, *cnw = nullptr;
                float cneps = 1e-6f;
                if (match_rmsnorm_mul(dw_out, cnx, cnw, cneps)) {
                    ly.conv_norm_w = cnw;
                    ly.conv_norm_eps = cneps;
                    dw_out = unwrap_single_view(cnx);
                }
            }
            if (dw_out && dw_out->op == GGML_OP_ADD && dw_out->src[0] && dw_out->src[1]) {
                if (is_leaf_weight(dw_out->src[1]) && dw_out->src[1]->type == GGML_TYPE_F32) {
                    ly.conv_dw_b = dw_out->src[1];
                    dw_out = dw_out->src[0];
                } else if (is_leaf_weight(dw_out->src[0]) && dw_out->src[0]->type == GGML_TYPE_F32) {
                    ly.conv_dw_b = dw_out->src[0];
                    dw_out = dw_out->src[1];
                }
            }
            if (!dw_out || dw_out->op != GGML_OP_SSM_CONV || !dw_out->src[0] || !dw_out->src[1]) return false;
            if (!is_leaf_weight(dw_out->src[1]) || dw_out->src[1]->type != GGML_TYPE_F32) return false;
            ly.conv_dw_w = dw_out->src[1];
            ly.conv_kernel_size = static_cast<uint32_t>(ly.conv_dw_w->ne[0]);
            const uint32_t ch = static_cast<uint32_t>(ly.conv_dw_w->ne[1]);
            if (ly.conv_kernel_size < 2u || ch == 0 || (ch % 16u) != 0) return false;

            const ggml_tensor* cat = dw_out->src[0];
            if (!cat || cat->op != GGML_OP_CONCAT || !cat->src[0] || !cat->src[1] || op_param_i32(cat, 0) != 0) {
                return false;
            }
            if (cat->src[0]->op != GGML_OP_NONE || cat->src[0]->ne[0] != static_cast<int64_t>(ly.conv_kernel_size - 1u) ||
                cat->src[0]->ne[1] != static_cast<int64_t>(ch)) {
                return false;
            }
            ly.state_in_conv = cat->src[0];
            auto sit = concat_to_state_out.find(cat);
            if (sit != concat_to_state_out.end()) ly.state_out_conv = sit->second;

            const ggml_tensor* ct = cat->src[1];
            if (!ct || ct->op != GGML_OP_CONT || !ct->src[0] ||
                ct->src[0]->op != GGML_OP_TRANSPOSE || !ct->src[0]->src[0]) {
                return false;
            }
            const ggml_tensor* glu_m = ct->src[0]->src[0];
            if (!glu_m || glu_m->op != GGML_OP_MUL || !glu_m->src[0] || !glu_m->src[1]) return false;
            const ggml_tensor* val_v = nullptr;
            const ggml_tensor* gate_v = nullptr;
            const ggml_tensor* sig_in = nullptr;
            if (match_unary_op(glu_m->src[1], GGML_UNARY_OP_SIGMOID, sig_in)) {
                val_v = glu_m->src[0];
                gate_v = (sig_in->op == GGML_OP_CONT && sig_in->src[0]) ? sig_in->src[0] : sig_in;
            } else if (match_unary_op(glu_m->src[0], GGML_UNARY_OP_SIGMOID, sig_in)) {
                val_v = glu_m->src[1];
                gate_v = (sig_in->op == GGML_OP_CONT && sig_in->src[0]) ? sig_in->src[0] : sig_in;
            } else {
                return false;
            }
            if (!val_v || !gate_v || val_v->op != GGML_OP_VIEW || gate_v->op != GGML_OP_VIEW) return false;
            if (!val_v->src[0] || val_v->src[0] != gate_v->src[0]) return false;
            const ggml_tensor* pw1_out = val_v->src[0];
            if (pw1_out->ne[0] != static_cast<int64_t>(2u * ch) ||
                val_v->view_offs != 0 || gate_v->view_offs != static_cast<size_t>(ch) * sizeof(float)) {
                return false;
            }
            const ggml_tensor* pw1_in = nullptr;
            if (!match_clamped_linear_audio(pw1_out, ly.conv_pw1_w, ly.conv_pw1_b, pw1_in, ly.conv_pw1_clamp)) {
                return false;
            }
            const ggml_tensor* norm_in = nullptr;
            if (!match_rmsnorm_mul(unwrap_single_view(pw1_in), norm_in,
                                   ly.conv_norm_pre_w, ly.conv_norm_pre_eps)) {
                return false;
            }
            if (unwrap_single_view(norm_in) != unwrap_single_view(res)) return false;
            pre_conv = res;
            return true;
        };
        if (!try_stream_conv(pre_ffn2->src[0], pre_ffn2->src[1]) &&
            !try_stream_conv(pre_ffn2->src[1], pre_ffn2->src[0])) {
            return false;
        }

        // 2c. Chunked Local Self-Attention with Blocked RPE + Softcap + Streaming KV State
        if (!pre_conv || pre_conv->op != GGML_OP_ADD || !pre_conv->src[0] || !pre_conv->src[1]) return false;
        const ggml_tensor* pre_attn = nullptr;
        uint32_t ly_heads = 0, ly_hd = 0, ly_S = 0, ly_C = 0, ly_P = 0;
        const ggml_tensor* ly_pos_emb = nullptr;
        const ggml_tensor* ly_kq_mask = nullptr;

        auto try_stream_attn = [&](const ggml_tensor* branch, const ggml_tensor* res) -> bool {
            const ggml_tensor* ab = unwrap_single_view(branch);
            {
                const ggml_tensor *pnx = nullptr, *pnw = nullptr;
                float pneps = 1e-6f;
                if (match_rmsnorm_mul(ab, pnx, pnw, pneps)) {
                    ly.attn_post_norm_w = pnw;
                    ly.attn_post_norm_eps = pneps;
                    ab = unwrap_single_view(pnx);
                }
            }
            const ggml_tensor* o_in = nullptr;
            if (!match_clamped_linear_audio(ab, ly.o_w, ly.o_b, o_in, ly.o_clamp)) return false;
            ly_S = static_cast<uint32_t>(o_in->ne[1]);
            const ggml_tensor* av_mm = strip_views(o_in, /*strip_cont=*/true);
            if (!av_mm || av_mm->op != GGML_OP_MUL_MAT || !av_mm->src[0] || !av_mm->src[1]) return false;

            const ggml_tensor* v_blk = av_mm->src[0];
            const ggml_tensor* sm = av_mm->src[1];
            if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0]) return false;

            const ggml_tensor* masked = sm->src[0];
            if (!masked || masked->op != GGML_OP_ADD || !masked->src[0] || !masked->src[1]) return false;
            const ggml_tensor* scores_cap = nullptr;
            if (masked->src[1]->op == GGML_OP_NONE && masked->src[1]->ne[3] == 1) {
                ly_kq_mask = masked->src[1];
                scores_cap = masked->src[0];
            } else if (masked->src[0]->op == GGML_OP_NONE && masked->src[0]->ne[3] == 1) {
                ly_kq_mask = masked->src[0];
                scores_cap = masked->src[1];
            } else {
                return false;
            }

            // Softcap: scale(tanh(scale(scores, 1/cap)), cap)
            const ggml_tensor* scores_raw = scores_cap;
            if (scores_cap && scores_cap->op == GGML_OP_SCALE && scores_cap->src[0] &&
                op_param_f32(scores_cap, 1) == 0.0f) {
                const float cap = op_param_f32(scores_cap, 0);
                const ggml_tensor* th_in = nullptr;
                if (match_unary_op(scores_cap->src[0], GGML_UNARY_OP_TANH, th_in) &&
                    th_in->op == GGML_OP_SCALE && th_in->src[0]) {
                    ly.softcap = cap;
                    scores_raw = th_in->src[0];
                }
            } else {
                ly.softcap = 0.0f;
            }

            // scores_raw = matrix_ac OR ADD(matrix_ac, matrix_bd_shifted)
            const ggml_tensor* mat_ac = nullptr;
            const ggml_tensor* mat_bd = nullptr;
            if (scores_raw && scores_raw->op == GGML_OP_ADD && scores_raw->src[0] && scores_raw->src[1]) {
                if (scores_raw->src[0]->op == GGML_OP_MUL_MAT) {
                    mat_ac = scores_raw->src[0];
                    mat_bd = scores_raw->src[1];
                } else if (scores_raw->src[1]->op == GGML_OP_MUL_MAT) {
                    mat_ac = scores_raw->src[1];
                    mat_bd = scores_raw->src[0];
                } else {
                    return false;
                }
            } else if (scores_raw && scores_raw->op == GGML_OP_MUL_MAT) {
                mat_ac = scores_raw;
            } else {
                return false;
            }
            if (!mat_ac->src[0] || !mat_ac->src[1]) return false;
            const ggml_tensor* k_blk = mat_ac->src[0]; // [D, S_ctx, B, H]
            const ggml_tensor* q_blk = mat_ac->src[1]; // [D, C, B, H]
            ly_hd = static_cast<uint32_t>(q_blk->ne[0]);
            ly_C = static_cast<uint32_t>(q_blk->ne[1]);
            ly_heads = static_cast<uint32_t>(q_blk->ne[3]);
            const uint32_t S_ctx = static_cast<uint32_t>(k_blk->ne[1]);
            if (S_ctx <= ly_C || ly_C == 0 || ly_hd == 0 || ly_heads == 0) return false;
            ly_P = S_ctx - ly_C;
            const uint32_t R = ly_P + 1u;
            const uint32_t B = static_cast<uint32_t>(q_blk->ne[2]);
            if (ly_kq_mask->ne[0] != static_cast<int64_t>(S_ctx) ||
                ly_kq_mask->ne[1] != static_cast<int64_t>(ly_C) ||
                ly_kq_mask->ne[2] != static_cast<int64_t>(B)) {
                return false;
            }

            // Optional RPE branch
            if (mat_bd) {
                const ggml_tensor* bd_pad = strip_views(mat_bd, /*strip_cont=*/true);
                if (!bd_pad || bd_pad->op != GGML_OP_PAD || !bd_pad->src[0]) return false;
                const ggml_tensor* bd_mm = strip_views(bd_pad->src[0], /*strip_cont=*/true);
                if (!bd_mm || bd_mm->op != GGML_OP_MUL_MAT || !bd_mm->src[0] || !bd_mm->src[1]) return false;
                const ggml_tensor* p_mm = strip_views(bd_mm->src[0], /*strip_cont=*/true);
                if (!p_mm || p_mm->op != GGML_OP_MUL_MAT || !p_mm->src[0] || !p_mm->src[1]) return false;
                if (!is_leaf_weight(p_mm->src[0]) || p_mm->src[1]->op != GGML_OP_NONE) return false;
                if (p_mm->src[1]->ne[1] != static_cast<int64_t>(R)) return false;
                ly.attn_k_rel_w = p_mm->src[0];
                ly_pos_emb = p_mm->src[1];
            }

            // Trace Q: q_blk -> PAD -> optional MUL(per_dim_scale_w) -> SCALE(q_scale) -> q_proj
            const ggml_tensor* q_cur = strip_views(q_blk, /*strip_cont=*/true);
            if (q_cur && q_cur->op == GGML_OP_PAD && q_cur->src[0]) q_cur = strip_views(q_cur->src[0], /*strip_cont=*/true);
            if (q_cur && q_cur->op == GGML_OP_MUL && q_cur->src[0] && q_cur->src[1]) {
                const ggml_tensor* w1 = strip_views(q_cur->src[1], /*strip_cont=*/false);
                const ggml_tensor* w0 = strip_views(q_cur->src[0], /*strip_cont=*/false);
                if (is_leaf_weight(w1) && w1->type == GGML_TYPE_F32 && w1->ne[0] == static_cast<int64_t>(ly_hd)) {
                    ly.per_dim_q_scale_w = w1;
                    q_cur = q_cur->src[0];
                } else if (is_leaf_weight(w0) && w0->type == GGML_TYPE_F32 && w0->ne[0] == static_cast<int64_t>(ly_hd)) {
                    ly.per_dim_q_scale_w = w0;
                    q_cur = q_cur->src[1];
                }
            }
            if (q_cur && q_cur->op == GGML_OP_SCALE && q_cur->src[0] && op_param_f32(q_cur, 1) == 0.0f) {
                ly.q_scale = op_param_f32(q_cur, 0);
                q_cur = q_cur->src[0];
            }
            const ggml_tensor* q_in = nullptr;
            if (!match_clamped_linear_audio(strip_views(q_cur, /*strip_cont=*/true), ly.q_w, ly.q_b, q_in, ly.q_clamp)) {
                return false;
            }

            // Trace K: k_blk -> PAD -> CONCAT(state_in_k, k_scaled, 2) -> optional MUL -> SCALE -> k_proj
            auto unwrap_kv_concat = [&](const ggml_tensor* blk_t,
                                        const ggml_tensor*& out_sin,
                                        const ggml_tensor*& out_sout) -> const ggml_tensor* {
                const ggml_tensor* t = strip_views(blk_t, /*strip_cont=*/true);
                if (t && t->op == GGML_OP_PAD && t->src[0]) t = t->src[0];
                if (!t || t->op != GGML_OP_CONCAT || !t->src[0] || !t->src[1] || op_param_i32(t, 0) != 2) {
                    return nullptr;
                }
                const ggml_tensor* sin = strip_views(t->src[0], /*strip_cont=*/false);
                if (!sin || sin->op != GGML_OP_NONE || sin->ne[1] != static_cast<int64_t>(ly_P)) return nullptr;
                out_sin = sin;
                auto sit = concat_to_state_out.find(t);
                if (sit != concat_to_state_out.end()) out_sout = sit->second;
                return t->src[1];
            };

            const ggml_tensor* k_cur = unwrap_kv_concat(k_blk, ly.state_in_k, ly.state_out_k);
            if (!k_cur) return false;
            if (k_cur->op == GGML_OP_MUL && k_cur->src[0] && k_cur->src[1]) {
                const ggml_tensor* w1 = strip_views(k_cur->src[1], /*strip_cont=*/false);
                const ggml_tensor* w0 = strip_views(k_cur->src[0], /*strip_cont=*/false);
                if (is_leaf_weight(w1) && w1->type == GGML_TYPE_F32 && w1->ne[0] == static_cast<int64_t>(ly_hd)) {
                    ly.per_dim_k_scale_w = w1;
                    k_cur = k_cur->src[0];
                } else if (is_leaf_weight(w0) && w0->type == GGML_TYPE_F32 && w0->ne[0] == static_cast<int64_t>(ly_hd)) {
                    ly.per_dim_k_scale_w = w0;
                    k_cur = k_cur->src[1];
                }
            }
            if (k_cur && k_cur->op == GGML_OP_SCALE && k_cur->src[0] && op_param_f32(k_cur, 1) == 0.0f) {
                ly.k_scale = op_param_f32(k_cur, 0);
                k_cur = k_cur->src[0];
            }
            const ggml_tensor* k_in = nullptr;
            if (!match_clamped_linear_audio(strip_views(k_cur, /*strip_cont=*/true), ly.k_w, ly.k_b, k_in, ly.k_clamp)) {
                return false;
            }

            const ggml_tensor* v_cur = unwrap_kv_concat(v_blk, ly.state_in_v, ly.state_out_v);
            if (!v_cur) return false;
            const ggml_tensor* v_in = nullptr;
            if (!match_clamped_linear_audio(strip_views(v_cur, /*strip_cont=*/true), ly.v_w, ly.v_b, v_in, ly.v_clamp)) {
                return false;
            }
            if (unwrap_single_view(q_in) != unwrap_single_view(k_in) ||
                unwrap_single_view(q_in) != unwrap_single_view(v_in)) {
                return false;
            }

            const ggml_tensor* norm_in = nullptr;
            if (match_rmsnorm_mul(unwrap_single_view(q_in), norm_in, ly.attn_norm_w, ly.attn_norm_eps)) {
                if (unwrap_single_view(norm_in) != unwrap_single_view(res)) return false;
            } else {
                if (unwrap_single_view(q_in) != unwrap_single_view(res)) return false;
                ly.attn_norm_w = nullptr;
            }
            pre_attn = res;
            return true;
        };
        if (!try_stream_attn(pre_conv->src[0], pre_conv->src[1]) &&
            !try_stream_attn(pre_conv->src[1], pre_conv->src[0])) {
            return false;
        }

        // 2d. FFN 1
        if (!pre_attn || pre_attn->op != GGML_OP_ADD || !pre_attn->src[0] || !pre_attn->src[1]) return false;
        const ggml_tensor* pre_ffn1 = nullptr;
        if (match_silu_ffn(pre_attn->src[0], pre_attn->src[1], ly.ffn1)) {
            pre_ffn1 = pre_attn->src[1];
        } else if (match_silu_ffn(pre_attn->src[1], pre_attn->src[0], ly.ffn1)) {
            pre_ffn1 = pre_attn->src[0];
        } else {
            return false;
        }

        const uint32_t ly_H = ly_heads * ly_hd;
        if (ly_H == 0 || (ly_H % 16u) != 0 || (ly_hd % 8u) != 0 || ly_S == 0) return false;
        if (rev_layers.empty()) {
            exp_H = ly_H; exp_S = ly_S; exp_heads = ly_heads; exp_hd = ly_hd;
            exp_C = ly_C; exp_P = ly_P;
            exp_pos_emb = ly_pos_emb;
            exp_kq_mask = ly_kq_mask;
        } else {
            if (ly_H != exp_H || ly_S != exp_S || ly_heads != exp_heads || ly_hd != exp_hd ||
                ly_C != exp_C || ly_P != exp_P || ly_pos_emb != exp_pos_emb || ly_kq_mask != exp_kq_mask) {
                return false;
            }
        }
        rev_layers.push_back(ly);
        cur = pre_ffn1;
    }

    if (rev_layers.empty() || !cur) return false;
    std::reverse(rev_layers.begin(), rev_layers.end());

    // 3. Match 2-Stage Streaming Conv2D Subsampling Stem:
    //    [sscp_inp_proj(+b)] <- RESHAPE_2D <- CONT(PERMUTE(1,2,0,3))
    //      <- repeat [ReLU <- [channel LN?] <- [bias?] <- CONV_2D <- PAD_EXT <- CONCAT(state_in_sscp, prev, 1)]
    //      <- CONT(TRANSPOSE(raw_inp))
    const ggml_tensor* stem_flat = cur;
    {
        const ggml_tensor *pw = nullptr, *pb = nullptr, *px = nullptr;
        MatchedVitClamp pc;
        if (match_clamped_linear_audio(stem_flat, pw, pb, px, pc)) {
            out.sscp_inp_proj_w = pw;
            out.sscp_inp_proj_b = pb;
            out.sscp_inp_proj_clamp = pc;
            stem_flat = px;
        }
    }
    const ggml_tensor* pcont = (stem_flat && stem_flat->op == GGML_OP_RESHAPE && stem_flat->src[0])
                                   ? stem_flat->src[0]
                                   : stem_flat;
    if (!pcont || pcont->op != GGML_OP_CONT || !pcont->src[0] ||
        pcont->src[0]->op != GGML_OP_PERMUTE || !pcont->src[0]->src[0]) {
        return false;
    }
    const ggml_tensor* stem_cur = pcont->src[0]->src[0]; // [F_out, T_out, C_out, 1]
    if (stem_cur->ne[3] != 1 || stem_cur->ne[1] != static_cast<int64_t>(exp_S)) return false;

    std::vector<MatchedStreamConfStemStage> rev_stem;
    while (stem_cur && stem_cur->op != GGML_OP_NONE) {
        if (stem_cur->op == GGML_OP_CONT && stem_cur->src[0] &&
            stem_cur->src[0]->op == GGML_OP_TRANSPOSE && stem_cur->src[0]->src[0] &&
            stem_cur->src[0]->src[0]->op == GGML_OP_NONE) {
            break;
        }
        MatchedStreamConfStemStage st{};
        const ggml_tensor* s = stem_cur;
        // ReLU
        const ggml_tensor* pre_relu = nullptr;
        if (match_unary_op(s, GGML_UNARY_OP_RELU, pre_relu)) {
            st.has_relu = true;
            s = pre_relu;
        } else {
            st.has_relu = false;
        }
        // Optional channel LayerNorm: CONT(PERMUTE(MUL(NORM(CONT(PERMUTE(x))), norm_w)))
        if (s && s->op == GGML_OP_CONT && s->src[0] && s->src[0]->op == GGML_OP_PERMUTE &&
            s->src[0]->src[0] && s->src[0]->src[0]->op == GGML_OP_MUL) {
            const ggml_tensor* m = s->src[0]->src[0];
            if (m->src[0] && m->src[1]) {
                const ggml_tensor* nm = nullptr;
                if (is_leaf_weight(m->src[1]) && m->src[1]->type == GGML_TYPE_F32) {
                    st.norm_w = m->src[1];
                    nm = m->src[0];
                } else if (is_leaf_weight(m->src[0]) && m->src[0]->type == GGML_TYPE_F32) {
                    st.norm_w = m->src[0];
                    nm = m->src[1];
                }
                if (nm && nm->op == GGML_OP_NORM && nm->src[0]) {
                    st.norm_eps = op_param_f32(nm, 0);
                    const ggml_tensor* p1 = nm->src[0];
                    if (p1->op == GGML_OP_CONT && p1->src[0] && p1->src[0]->op == GGML_OP_PERMUTE && p1->src[0]->src[0]) {
                        s = p1->src[0]->src[0];
                    } else {
                        return false;
                    }
                } else {
                    return false;
                }
            }
        }
        // Optional bias
        if (s && s->op == GGML_OP_ADD && s->src[0] && s->src[1]) {
            if (is_leaf_weight(s->src[1]) && s->src[1]->type == GGML_TYPE_F32) {
                st.conv_b = s->src[1];
                s = s->src[0];
            } else if (is_leaf_weight(s->src[0]) && s->src[0]->type == GGML_TYPE_F32) {
                st.conv_b = s->src[0];
                s = s->src[1];
            }
        }
        // Conv2D via shared battle-tested match_conv2d_raw
        const ggml_tensor *cw = nullptr, *cin = nullptr;
        uint32_t sw = 0, sh = 0, pw_c = 0, ph_c = 0, dw = 0, dh = 0;
        if (!match_conv2d_raw(s, cw, cin, sw, sh, pw_c, ph_c, dw, dh)) return false;
        if (dw != 1u || dh != 1u) return false;
        st.out_w = static_cast<uint32_t>(s->ne[0]);
        st.out_h = static_cast<uint32_t>(s->ne[1]);
        st.out_ch = static_cast<uint32_t>(s->ne[2]);
        st.conv_w = cw;
        st.kw = static_cast<uint32_t>(cw->ne[0]);
        st.kh = static_cast<uint32_t>(cw->ne[1]);
        st.in_ch = static_cast<uint32_t>(cw->ne[2]);
        st.stride_w = sw;
        st.stride_h = sh;
        st.pad_left = pw_c;
        st.pad_right = pw_c;
        st.pad_top = ph_c;
        st.pad_bottom = ph_c;
        if (cin && cin->op == GGML_OP_PAD && cin->src[0]) {
            // pad_ext(cur, lp0, rp0, lp1, rp1, ...)
            st.pad_left += static_cast<uint32_t>(op_param_i32(cin, 0));
            st.pad_right += static_cast<uint32_t>(op_param_i32(cin, 1));
            st.pad_top += static_cast<uint32_t>(op_param_i32(cin, 2));
            st.pad_bottom += static_cast<uint32_t>(op_param_i32(cin, 3));
            cin = cin->src[0];
        }
        if (!cin || cin->op != GGML_OP_CONCAT || !cin->src[0] || !cin->src[1] || op_param_i32(cin, 0) != 1) {
            return false;
        }
        const ggml_tensor* s_in = strip_views(cin->src[0], /*strip_cont=*/false);
        if (!s_in || s_in->op != GGML_OP_NONE) return false;
        st.state_in = s_in;
        auto sit = concat_to_state_out.find(cin);
        if (sit != concat_to_state_out.end()) st.state_out = sit->second;
        const ggml_tensor* prev = cin->src[1];
        st.in_w = static_cast<uint32_t>(prev->ne[0]);
        st.in_h = static_cast<uint32_t>(prev->ne[1]);
        rev_stem.push_back(st);
        stem_cur = prev;
    }

    if (rev_stem.empty()) return false;
    if (!stem_cur || stem_cur->op != GGML_OP_CONT || !stem_cur->src[0] ||
        stem_cur->src[0]->op != GGML_OP_TRANSPOSE || !stem_cur->src[0]->src[0]) {
        return false;
    }
    const ggml_tensor* raw_inp = stem_cur->src[0]->src[0];
    if (raw_inp->op != GGML_OP_NONE || raw_inp->type != GGML_TYPE_F32 ||
        raw_inp->ne[0] <= 0 || raw_inp->ne[1] <= 0 || raw_inp->ne[2] != 1 || raw_inp->ne[3] != 1) {
        return false;
    }
    std::reverse(rev_stem.begin(), rev_stem.end());

    out.input_tensor = raw_inp;
    if (cand_pos_in && cand_pos_out &&
        std::fabs(cand_pos_delta - static_cast<float>(exp_S)) < 1e-3f) {
        out.state_in_pos = cand_pos_in;
        out.state_out_pos = cand_pos_out;
    }
    out.pos_emb = exp_pos_emb;
    out.kq_mask = exp_kq_mask;
    out.raw_frames = static_cast<uint32_t>(raw_inp->ne[0]);
    out.n_mel = static_cast<uint32_t>(raw_inp->ne[1]);
    out.stem_stages = std::move(rev_stem);
    out.S = exp_S;
    out.hidden_size = exp_H;
    out.n_heads = exp_heads;
    out.head_dim = exp_hd;
    out.chunk_size = exp_C;
    out.max_past = exp_P;
    out.layers = std::move(rev_layers);
    if (!out.mm_input_proj_w) {
        out.out_dim = out.audio_out_proj_w ? static_cast<uint32_t>(out.audio_out_proj_w->ne[1]) : exp_H;
    }

    uint64_t h = 0x535452434F4E46ULL;
    hash_combine(h, (static_cast<uint64_t>(out.raw_frames) << 32) | out.n_mel);
    hash_combine(h, (static_cast<uint64_t>(out.S) << 32) | out.hidden_size);
    hash_combine(h, (static_cast<uint64_t>(out.n_heads) << 32) | out.head_dim);
    hash_combine(h, (static_cast<uint64_t>(out.chunk_size) << 32) | out.max_past);
    hash_combine(h, (static_cast<uint64_t>(out.out_dim) << 32) | out.layers.size());
    hash_combine(h, reinterpret_cast<uintptr_t>(out.sscp_inp_proj_w));
    hash_combine(h, reinterpret_cast<uintptr_t>(out.audio_out_proj_w));
    hash_combine(h, reinterpret_cast<uintptr_t>(out.mm_input_proj_w));
    for (const auto& s : out.stem_stages) {
        hash_combine(h, reinterpret_cast<uintptr_t>(s.conv_w));
        hash_combine(h, (static_cast<uint64_t>(s.out_h) << 32) | s.out_w);
        hash_combine(h, s.out_ch);
    }
    for (const auto& ly : out.layers) {
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.q_w));
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.conv_dw_w));
        hash_combine(h, static_cast<uint64_t>(ly.conv_kernel_size));
        hash_combine(h, static_cast<uint64_t>(ly.ffn1.ffn_size));
        hash_combine(h, static_cast<uint64_t>(ly.ffn2.ffn_size));
    }
    out.structural_hash = h;
    return true;
}

bool match_rope_encdec_decoder_graph(const ggml_cgraph* cgraph, MatchedRopeEncDecDecoderGraph& out) {
    out = MatchedRopeEncDecDecoderGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 30) return false;

    // Map KV cache base tensors to their SET_ROWS write nodes.
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> cache_set_rows;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* nd = ggml_graph_node(cg, i);
        if (nd && nd->op == GGML_OP_SET_ROWS && nd->src[0] && nd->src[1] && nd->src[2]) {
            const ggml_tensor* base = strip_views(nd->src[2], /*strip_cont=*/false);
            if (base && total_view_offset(nd->src[2]) == 0) {
                cache_set_rows[base] = nd;
            }
        }
    }
    if (cache_set_rows.size() < 2u) return false;

    const ggml_tensor* logits = ggml_graph_node(cg, n_nodes - 1);
    const ggml_tensor* res_norm = nullptr;
    if (!match_linear_audio(logits, out.lm_head_w, out.lm_head_b, res_norm)) return false;
    out.logits_tensor = logits;
    out.result_norm_tensor = res_norm;
    out.vocab_size = static_cast<uint32_t>(out.lm_head_w->ne[1]);
    out.last_node_idx = n_nodes - 1;

    const ggml_tensor* cur = nullptr;
    if (!match_rmsnorm_mul(unwrap_single_view(res_norm), cur, out.output_norm_w, out.output_norm_eps)) {
        return false;
    }

    std::vector<MatchedRopeEncDecLayer> rev_layers;
    uint32_t exp_H = 0, exp_heads = 0, exp_kv_heads = 0, exp_cross_heads = 0, exp_cross_kv_heads = 0;
    uint32_t exp_hd = 0, exp_M = 0, exp_n_enc = 0, exp_n_kv = 0, exp_max_seq = 0;
    bool exp_fa = true;
    const ggml_tensor* exp_enc = nullptr;
    const ggml_tensor* exp_pos = nullptr;

    while (cur && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        MatchedRopeEncDecLayer ly{};
        ly.layer_out = cur;

        // 1. SwiGLU FFN: ADD(ffn_out, ffn_inp)
        MatchedConformerFfn ffn_m{};
        const ggml_tensor* ffn_inp = nullptr;
        if (match_swiglu_ffn_audio(cur->src[0], cur->src[1], /*allow_res_scale=*/false, ffn_m)) {
            ffn_inp = cur->src[1];
        } else if (match_swiglu_ffn_audio(cur->src[1], cur->src[0], /*allow_res_scale=*/false, ffn_m)) {
            ffn_inp = cur->src[0];
        } else {
            break;
        }
        ly.ffn_norm_w = ffn_m.norm_w;
        ly.ffn_norm_eps = ffn_m.norm_eps;
        ly.ffn_gate_w = ffn_m.gate_w;
        ly.ffn_gate_b = ffn_m.gate_b;
        ly.ffn_up_w = ffn_m.up_w;
        ly.ffn_up_b = ffn_m.up_b;
        ly.ffn_down_w = ffn_m.down_w;
        ly.ffn_down_b = ffn_m.down_b;
        ly.ffn_size = ffn_m.ffn_size;

        // 2. Cross-Attention residual (with optional symmetric GET_ROWS(..., inp_out_ids) crop on last layer)
        if (!ffn_inp || ffn_inp->op != GGML_OP_ADD || !ffn_inp->src[0] || !ffn_inp->src[1]) return false;
        const ggml_tensor* ca_lhs = ffn_inp->src[0];
        const ggml_tensor* ca_rhs = ffn_inp->src[1];
        if (rev_layers.empty() &&
            ca_lhs->op == GGML_OP_GET_ROWS && ca_rhs->op == GGML_OP_GET_ROWS &&
            ca_lhs->src[0] && ca_lhs->src[1] && ca_rhs->src[0] && ca_rhs->src[1] &&
            ca_lhs->src[1] == ca_rhs->src[1] && ca_lhs->src[1]->type == GGML_TYPE_I32) {
            out.inp_out_ids = ca_lhs->src[1];
            out.n_outputs = static_cast<uint32_t>(ffn_inp->ne[1]);
            ca_lhs = ca_lhs->src[0];
            ca_rhs = ca_rhs->src[0];
        }

        const ggml_tensor* inp_ca = nullptr;
        const ggml_tensor* ly_enc = nullptr;
        uint32_t ly_cross_heads = 0, ly_cross_kv_heads = 0, ly_cross_hd = 0, ly_M = 0, ly_n_enc = 0;
        bool ly_fa = true;

        auto try_cross = [&](const ggml_tensor* branch, const ggml_tensor* res) -> bool {
            const ggml_tensor* o_in = nullptr;
            if (!match_linear_audio(branch, ly.cross_o_w, ly.cross_o_b, o_in)) return false;
            const ggml_tensor* core = strip_views(o_in, /*strip_cont=*/true);

            const ggml_tensor *q_src = nullptr, *k_src = nullptr, *v_src = nullptr;
            if (core && core->op == GGML_OP_FLASH_ATTN_EXT) {
                if (!core->src[0] || !core->src[1] || !core->src[2]) return false;
                if (core->src[4] != nullptr) return false;
                if (op_param_f32(core, 1) != 0.0f || op_param_f32(core, 2) != 0.0f) return false;
                ly_fa = true;
                ly.cross_attn_scale = op_param_f32(core, 0);
                ly.cross_kq_mask = core->src[3];
                q_src = core->src[0];
                k_src = core->src[1];
                v_src = core->src[2];
                ly_cross_hd = static_cast<uint32_t>(q_src->ne[0]);
                ly_M = static_cast<uint32_t>(q_src->ne[1]);
                ly_cross_heads = static_cast<uint32_t>(q_src->ne[2]);
                ly_n_enc = static_cast<uint32_t>(k_src->ne[1]);
                ly_cross_kv_heads = static_cast<uint32_t>(k_src->ne[2]);
            } else if (core && core->op == GGML_OP_MUL_MAT && core->src[0] && core->src[1]) {
                const ggml_tensor* sm = core->src[1];
                if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0]) return false;
                const ggml_tensor* kq = sm->src[0];
                if (!kq || kq->op != GGML_OP_MUL_MAT || !kq->src[0] || !kq->src[1]) return false;
                ly_fa = false;
                ly.cross_attn_scale = op_param_f32(sm, 0);
                ly.cross_kq_mask = sm->src[1];
                q_src = kq->src[1];
                k_src = kq->src[0];
                v_src = core->src[0];
                ly_cross_hd = static_cast<uint32_t>(q_src->ne[0]);
                ly_M = static_cast<uint32_t>(q_src->ne[1]);
                ly_cross_heads = static_cast<uint32_t>(q_src->ne[2]);
                ly_n_enc = static_cast<uint32_t>(k_src->ne[1]);
                ly_cross_kv_heads = static_cast<uint32_t>(k_src->ne[2]);
            } else {
                return false;
            }

            const ggml_tensor* q_cur = unwrap_cast_and_views(q_src);
            const ggml_tensor* k_cur = unwrap_cast_and_views(k_src);
            const ggml_tensor* v_cur = unwrap_cast_and_views(v_src);
            if (!q_cur || !k_cur || !v_cur) return false;
            if (q_cur->op == GGML_OP_ROPE || k_cur->op == GGML_OP_ROPE) return false;

            // Optional Cross QK-Norm
            {
                const ggml_tensor *qn_in = nullptr, *qn_w = nullptr;
                float qn_eps = 1e-6f;
                if (match_rmsnorm_mul(unwrap_single_view(q_cur), qn_in, qn_w, qn_eps)) {
                    const ggml_tensor *kn_in = nullptr, *kn_w = nullptr;
                    float kn_eps = 1e-6f;
                    if (!match_rmsnorm_mul(unwrap_single_view(k_cur), kn_in, kn_w, kn_eps)) return false;
                    if (qn_w->ne[0] != static_cast<int64_t>(ly_cross_hd) ||
                        kn_w->ne[0] != static_cast<int64_t>(ly_cross_hd)) {
                        return false;
                    }
                    ly.cross_q_norm_w = qn_w;
                    ly.cross_k_norm_w = kn_w;
                    ly.cross_qk_norm_eps = qn_eps;
                    q_cur = qn_in;
                    k_cur = kn_in;
                }
            }

            const ggml_tensor *q_in = nullptr, *k_in = nullptr, *v_in = nullptr;
            if (!match_linear_audio(strip_views(q_cur, /*strip_cont=*/true), ly.cross_q_w, ly.cross_q_b, q_in)) {
                return false;
            }
            if (!match_linear_audio(strip_views(k_cur, /*strip_cont=*/true), ly.cross_k_w, ly.cross_k_b, k_in)) {
                return false;
            }
            if (!match_linear_audio(strip_views(v_cur, /*strip_cont=*/true), ly.cross_v_w, ly.cross_v_b, v_in)) {
                return false;
            }
            if (!k_in || k_in != v_in) return false;
            const ggml_tensor* enc_leaf = strip_views(k_in, /*strip_cont=*/false);
            if (!enc_leaf || enc_leaf->op != GGML_OP_NONE || enc_leaf->type != GGML_TYPE_F32) return false;

            const ggml_tensor* norm_in = nullptr;
            if (!match_rmsnorm_mul(unwrap_single_view(q_in), norm_in, ly.cross_norm_w, ly.cross_norm_eps)) {
                return false;
            }
            if (norm_in != res) return false;
            ly_enc = enc_leaf;
            inp_ca = res;
            return true;
        };
        if (!try_cross(ca_lhs, ca_rhs) && !try_cross(ca_rhs, ca_lhs)) {
            return false;
        }

        // 3. Self-Attention residual: inp_ca = ADD(self_out, inp_l)
        if (!inp_ca || inp_ca->op != GGML_OP_ADD || !inp_ca->src[0] || !inp_ca->src[1]) return false;
        const ggml_tensor* inp_l = nullptr;
        uint32_t ly_heads = 0, ly_kv_heads = 0, ly_hd = 0, ly_n_kv = 0, ly_max_seq = 0;
        const ggml_tensor* ly_pos = nullptr;

        auto try_self = [&](const ggml_tensor* branch, const ggml_tensor* res) -> bool {
            const ggml_tensor* o_in = nullptr;
            if (!match_linear_audio(branch, ly.self_o_w, ly.self_o_b, o_in)) return false;
            const ggml_tensor* core = strip_views(o_in, /*strip_cont=*/true);

            const ggml_tensor *q_src = nullptr, *k_view = nullptr, *v_view = nullptr;
            if (core && core->op == GGML_OP_FLASH_ATTN_EXT) {
                if (!ly_fa) return false;
                if (!core->src[0] || !core->src[1] || !core->src[2] || !core->src[3]) return false;
                if (core->src[4] != nullptr) return false;
                if (op_param_f32(core, 1) != 0.0f || op_param_f32(core, 2) != 0.0f) return false;
                ly.self_attn_scale = op_param_f32(core, 0);
                ly.self_kq_mask = core->src[3];
                q_src = core->src[0];
                k_view = core->src[1];
                v_view = core->src[2];
                ly_hd = static_cast<uint32_t>(q_src->ne[0]);
                ly_heads = static_cast<uint32_t>(q_src->ne[2]);
                ly_n_kv = static_cast<uint32_t>(k_view->ne[1]);
                ly_kv_heads = static_cast<uint32_t>(k_view->ne[2]);
                if (static_cast<uint32_t>(q_src->ne[1]) != ly_M || q_src->ne[3] != 1) return false;
            } else if (core && core->op == GGML_OP_MUL_MAT && core->src[0] && core->src[1]) {
                if (ly_fa) return false;
                const ggml_tensor* sm = core->src[1];
                if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0] || !sm->src[1]) return false;
                const ggml_tensor* kq = sm->src[0];
                if (!kq || kq->op != GGML_OP_MUL_MAT || !kq->src[0] || !kq->src[1]) return false;
                ly.self_attn_scale = op_param_f32(sm, 0);
                ly.self_kq_mask = sm->src[1];
                q_src = kq->src[1];
                k_view = kq->src[0];
                v_view = core->src[0];
                ly_hd = static_cast<uint32_t>(q_src->ne[0]);
                ly_heads = static_cast<uint32_t>(q_src->ne[2]);
                ly_n_kv = static_cast<uint32_t>(k_view->ne[1]);
                ly_kv_heads = static_cast<uint32_t>(k_view->ne[2]);
                if (static_cast<uint32_t>(q_src->ne[1]) != ly_M || q_src->ne[3] != 1) return false;
            } else {
                return false;
            }

            const ggml_tensor* k_base = strip_views(k_view, /*strip_cont=*/true);
            const ggml_tensor* v_base = strip_views(v_view, /*strip_cont=*/true);
            if (!k_base || !v_base || k_base == v_base) return false;
            auto it_k = cache_set_rows.find(k_base);
            auto it_v = cache_set_rows.find(v_base);
            if (it_k == cache_set_rows.end() || it_v == cache_set_rows.end()) return false;

            ly.self_k_cache = k_base;
            ly.self_v_cache = v_base;
            ly.self_k_cache_view = k_view;
            ly.self_k_idxs = it_k->second->src[1];
            ly.self_v_idxs = it_v->second->src[1];
            const size_t kv_dim = static_cast<size_t>(ly_kv_heads) * ly_hd;
            if (kv_dim == 0 || (static_cast<size_t>(ggml_nelements(k_base)) % kv_dim) != 0) return false;
            ly_max_seq = static_cast<uint32_t>(static_cast<size_t>(ggml_nelements(k_base)) / kv_dim);

            const ggml_tensor* q_cur = unwrap_cast_and_views(q_src);
            const ggml_tensor* k_cur = unwrap_single_view(it_k->second->src[0]);
            const ggml_tensor* v_cur = strip_views(it_v->second->src[0], /*strip_cont=*/true);
            if (!q_cur || !k_cur || !v_cur) return false;

            if (q_cur->op == GGML_OP_ROPE) {
                if (k_cur->op != GGML_OP_ROPE || !q_cur->src[0] || !k_cur->src[0]) return false;
                if (q_cur->src[1] != k_cur->src[1] || !q_cur->src[1] || q_cur->src[1]->type != GGML_TYPE_I32) {
                    return false;
                }
                if (op_param_i32(q_cur, 15) != 0 || op_param_i32(k_cur, 15) != 0) return false;
                ly.self_has_rope = true;
                parse_rope_params(q_cur, ly.self_rope);
                if (ly.self_rope.mode != GGML_ROPE_TYPE_NEOX && ly.self_rope.mode != GGML_ROPE_TYPE_NORMAL) {
                    return false;
                }
                ly_pos = q_cur->src[1];
                q_cur = q_cur->src[0];
                k_cur = k_cur->src[0];
            } else {
                if (k_cur->op == GGML_OP_ROPE) return false;
                ly.self_has_rope = false;
            }

            // Optional Self QK-Norm
            {
                const ggml_tensor *qn_in = nullptr, *qn_w = nullptr;
                float qn_eps = 1e-6f;
                if (match_rmsnorm_mul(unwrap_single_view(q_cur), qn_in, qn_w, qn_eps)) {
                    const ggml_tensor *kn_in = nullptr, *kn_w = nullptr;
                    float kn_eps = 1e-6f;
                    if (!match_rmsnorm_mul(unwrap_single_view(k_cur), kn_in, kn_w, kn_eps)) return false;
                    if (qn_w->ne[0] != static_cast<int64_t>(ly_hd) ||
                        kn_w->ne[0] != static_cast<int64_t>(ly_hd)) {
                        return false;
                    }
                    ly.self_q_norm_w = qn_w;
                    ly.self_k_norm_w = kn_w;
                    ly.self_qk_norm_eps = qn_eps;
                    q_cur = qn_in;
                    k_cur = kn_in;
                }
            }

            const ggml_tensor *q_in = nullptr, *k_in = nullptr, *v_in = nullptr;
            if (!match_linear_audio(strip_views(q_cur, /*strip_cont=*/true), ly.self_q_w, ly.self_q_b, q_in)) {
                return false;
            }
            if (!match_linear_audio(strip_views(k_cur, /*strip_cont=*/true), ly.self_k_w, ly.self_k_b, k_in)) {
                return false;
            }
            if (!match_linear_audio(strip_views(v_cur, /*strip_cont=*/true), ly.self_v_w, ly.self_v_b, v_in)) {
                return false;
            }
            if (!q_in || q_in != k_in || q_in != v_in) return false;

            const ggml_tensor* norm_in = nullptr;
            if (!match_rmsnorm_mul(unwrap_single_view(q_in), norm_in, ly.self_norm_w, ly.self_norm_eps)) {
                return false;
            }
            if (norm_in != res) return false;
            inp_l = res;
            return true;
        };
        if (!try_self(inp_ca->src[0], inp_ca->src[1]) &&
            !try_self(inp_ca->src[1], inp_ca->src[0])) {
            return false;
        }

        const uint32_t ly_H = static_cast<uint32_t>(ly.self_o_w->ne[1]);
        if (ly_H == 0 || (ly_H % 16u) != 0 || ly_hd == 0 || (ly_hd % 8u) != 0 ||
            ly_heads == 0 || ly_kv_heads == 0 || (ly_heads % ly_kv_heads) != 0 ||
            ly_cross_heads == 0 || ly_cross_kv_heads == 0 || (ly_cross_heads % ly_cross_kv_heads) != 0 ||
            ly_cross_hd != ly_hd || ly_heads * ly_hd != ly_H || ly_cross_heads * ly_hd != ly_H ||
            ly_M == 0 || ly_n_enc == 0 || ly_n_kv == 0) {
            return false;
        }
        if (rev_layers.empty()) {
            exp_H = ly_H;
            exp_heads = ly_heads;
            exp_kv_heads = ly_kv_heads;
            exp_cross_heads = ly_cross_heads;
            exp_cross_kv_heads = ly_cross_kv_heads;
            exp_hd = ly_hd;
            exp_M = ly_M;
            exp_n_enc = ly_n_enc;
            exp_n_kv = ly_n_kv;
            exp_max_seq = ly_max_seq;
            exp_fa = ly_fa;
            exp_enc = ly_enc;
            exp_pos = ly_pos;
        } else {
            if (ly_H != exp_H || ly_heads != exp_heads || ly_kv_heads != exp_kv_heads ||
                ly_cross_heads != exp_cross_heads || ly_cross_kv_heads != exp_cross_kv_heads ||
                ly_hd != exp_hd || ly_M != exp_M || ly_n_enc != exp_n_enc ||
                ly_n_kv != exp_n_kv || ly_max_seq != exp_max_seq || ly_fa != exp_fa ||
                ly_enc != exp_enc || ly_pos != exp_pos) {
                return false;
            }
        }
        rev_layers.push_back(ly);
        cur = inp_l;
    }

    if (rev_layers.empty() || !cur) return false;
    std::reverse(rev_layers.begin(), rev_layers.end());

    // 4. Prologue: GET_ROWS(tok_embd, tok_ids) or direct F32 leaf embedding
    out.input_embd = cur;
    if (cur->op == GGML_OP_GET_ROWS && cur->src[0] && cur->src[1] && cur->src[1]->type == GGML_TYPE_I32) {
        out.tok_embd_w = cur->src[0];
        out.tok_ids = cur->src[1];
    } else if (cur->op != GGML_OP_NONE || cur->type != GGML_TYPE_F32) {
        return false;
    }

    if (!out.inp_out_ids) out.n_outputs = exp_M;
    out.embd_enc = exp_enc;
    out.inp_pos = exp_pos;
    out.M = exp_M;
    out.n_enc = exp_n_enc;
    out.n_kv = exp_n_kv;
    out.max_seq = exp_max_seq;
    out.hidden_size = exp_H;
    out.n_heads = exp_heads;
    out.n_kv_heads = exp_kv_heads;
    out.n_cross_heads = exp_cross_heads;
    out.n_cross_kv_heads = exp_cross_kv_heads;
    out.head_dim = exp_hd;
    out.uses_flash_attn = exp_fa;
    out.layers = std::move(rev_layers);

    uint64_t h = 0x524f504545444543ULL;
    hash_combine(h, (static_cast<uint64_t>(out.hidden_size) << 32) | out.vocab_size);
    hash_combine(h, (static_cast<uint64_t>(out.n_heads) << 32) | out.n_kv_heads);
    hash_combine(h, (static_cast<uint64_t>(out.n_cross_heads) << 32) | out.n_cross_kv_heads);
    hash_combine(h, (static_cast<uint64_t>(out.head_dim) << 32) | out.max_seq);
    hash_combine(h, (static_cast<uint64_t>(out.n_enc) << 32) | out.layers.size());
    hash_combine(h, reinterpret_cast<uintptr_t>(out.lm_head_w));
    for (const auto& ly : out.layers) {
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.self_q_w));
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.cross_q_w));
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.cross_k_w));
        hash_combine(h, reinterpret_cast<uintptr_t>(ly.ffn_gate_w));
    }
    out.structural_hash = h;
    return true;
}

bool match_bidir_encoder_graph(const ggml_cgraph* cgraph, MatchedBidirEncoderGraph& out) {
    out = MatchedBidirEncoderGraph{};
    const int n_nodes = cgraph ? ggml_graph_n_nodes(const_cast<ggml_cgraph*>(cgraph)) : 0;
    if (n_nodes < 12) return false;

    std::unordered_map<const ggml_tensor*, int> node_idx;
    node_idx.reserve(static_cast<size_t>(n_nodes) * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        node_idx[ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i)] = i;
    }

    const ggml_tensor* cur = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), n_nodes - 1);
    if (!cur) return false;
    out.output_tensor = cur;
    out.last_node_idx = n_nodes - 1;

    // 1. Peel optional trailing L2_NORM
    if (cur->op == GGML_OP_L2_NORM && cur->src[0]) {
        out.has_l2_norm = true;
        out.l2_norm_eps = op_param_f32(cur, 0);
        cur = unwrap_single_view(cur->src[0]);
    }

    // 2. Peel optional Pooling / Classification / Ranking head
    {
        const ggml_tensor* tail = cur;
        bool has_rank_head = false;
        bool has_sm = false;
        const ggml_tensor *cls_out_w = nullptr, *cls_out_b = nullptr;
        const ggml_tensor *cls_w = nullptr, *cls_b = nullptr;
        bool has_cls_act = false;
        UnaryActKind cls_act = UnaryActKind::Tanh;
        BidirNormKind cls_nk = BidirNormKind::None;
        const ggml_tensor *cls_nw = nullptr, *cls_nb = nullptr;
        float cls_neps = 1e-6f;

        if (tail && tail->op == GGML_OP_SOFT_MAX && tail->src[0] && tail->src[1] == nullptr) {
            has_sm = true;
            tail = unwrap_single_view(tail->src[0]);
        }

        // Try matching cls_out -> [cls_norm -> act -> cls] -> pool
        auto is_pool_node = [&](const ggml_tensor* n, BidirPoolKind& pk,
                                const ggml_tensor*& pooled_in,
                                const ggml_tensor*& pids,
                                const ggml_tensor*& pmean) -> bool {
            if (!n) return false;
            const ggml_tensor* u = unwrap_single_view(n);
            if (!u) return false;
            if (u->op == GGML_OP_GET_ROWS && u->src[0] && u->src[1] && u->src[1]->type == GGML_TYPE_I32) {
                pk = BidirPoolKind::ClsOrLast;
                pooled_in = unwrap_single_view(u->src[0]);
                pids = u->src[1];
                pmean = nullptr;
                return true;
            }
            if (u->op == GGML_OP_MUL_MAT && u->src[0] && u->src[1] &&
                u->src[0]->type == GGML_TYPE_F32 && u->src[1]->type == GGML_TYPE_F32 &&
                u->src[1]->op == GGML_OP_NONE) {
                const ggml_tensor* t0 = u->src[0];
                if (t0->op == GGML_OP_CONT && t0->src[0]) t0 = t0->src[0];
                if (t0 && t0->op == GGML_OP_TRANSPOSE && t0->src[0]) {
                    pk = BidirPoolKind::Mean;
                    pooled_in = unwrap_single_view(t0->src[0]);
                    pids = nullptr;
                    pmean = u->src[1];
                    return true;
                }
            }
            return false;
        };

        BidirPoolKind pk = BidirPoolKind::None;
        const ggml_tensor *pooled_in = nullptr, *pids = nullptr, *pmean = nullptr;
        if (!has_sm && is_pool_node(tail, pk, pooled_in, pids, pmean)) {
            out.pool_kind = pk;
            out.pool_ids = pids;
            out.pool_mean_w = pmean;
            out.pool_tensor = tail;
            cur = pooled_in;
        } else {
            // Try peeling classification head down to a pool node
            const ggml_tensor* pcur = tail;
            const ggml_tensor *w1 = nullptr, *b1 = nullptr, *x1 = nullptr;
            if (match_linear(pcur, w1, b1, x1) && is_bidir_weight_supported(w1)) {
                const ggml_tensor* next = unwrap_single_view(x1);
                if (is_pool_node(next, pk, pooled_in, pids, pmean)) {
                    has_rank_head = true;
                    cls_out_w = w1; cls_out_b = b1;
                    out.pool_tensor = next;
                    pcur = pooled_in;
                } else {
                    // Two-layer classification head: cls_out <- [cls_norm] <- act <- cls <- pool
                    const ggml_tensor* mid = next;
                    const ggml_tensor* norm_x = nullptr;
                    if (match_any_norm(mid, cls_nk, norm_x, cls_nw, cls_nb, cls_neps)) {
                        mid = unwrap_single_view(norm_x);
                    }
                    if (mid && mid->op == GGML_OP_UNARY && mid->src[0]) {
                        const auto uop = ggml_get_unary_op(mid);
                        bool act_ok = true;
                        if (uop == GGML_UNARY_OP_TANH) cls_act = UnaryActKind::Tanh;
                        else if (uop == GGML_UNARY_OP_GELU) cls_act = UnaryActKind::GeluTanh;
                        else if (uop == GGML_UNARY_OP_GELU_ERF) cls_act = UnaryActKind::GeluErf;
                        else if (uop == GGML_UNARY_OP_SILU) cls_act = UnaryActKind::Silu;
                        else if (uop == GGML_UNARY_OP_RELU) cls_act = UnaryActKind::Relu;
                        else act_ok = false;
                        if (act_ok) {
                            const ggml_tensor *w0 = nullptr, *b0 = nullptr, *x0 = nullptr;
                            if (match_linear(unwrap_single_view(mid->src[0]), w0, b0, x0) &&
                                is_bidir_weight_supported(w0) &&
                                is_pool_node(unwrap_single_view(x0), pk, pooled_in, pids, pmean)) {
                                has_rank_head = true;
                                cls_out_w = w1; cls_out_b = b1;
                                cls_w = w0; cls_b = b0;
                                has_cls_act = true;
                                out.pool_tensor = unwrap_single_view(x0);
                                pcur = pooled_in;
                            }
                        }
                    }
                }
            }
            if (has_rank_head) {
                out.pool_kind = BidirPoolKind::Rank;
                out.rank_uses_mean = (pk == BidirPoolKind::Mean);
                out.pool_ids = pids;
                out.pool_mean_w = pmean;
                out.cls_w = cls_w;
                out.cls_b = cls_b;
                out.has_cls_act = has_cls_act;
                out.cls_act = cls_act;
                out.cls_norm_kind = cls_nk;
                out.cls_norm_w = cls_nw;
                out.cls_norm_b = cls_nb;
                out.cls_norm_eps = cls_neps;
                out.cls_out_w = cls_out_w;
                out.cls_out_b = cls_out_b;
                out.has_cls_softmax = has_sm;
                cur = pcur;
            } else if (has_sm) {
                return false; // Unexpected trailing softmax without rank head
            }
        }
    }

    if (!cur) return false;
    out.embd_tensor = cur;

    // 3. Optional Final Output Norm (Pre-Norm encoders like ModernBERT / Gemma-Embedding).
    //    Distinguish final output_norm from a Post-Norm layer's layer_out_norm:
    //    - In Post-Norm, `cur = Norm(ADD(ffn_out, ffn_inp))`, so `norm_x` is an ADD!
    //    - In Pre-Norm, `cur = output_norm(last_layer_out)` where `last_layer_out = ADD(ffn_out, ffn_inp)`!
    //    So check if `cur` itself matches a Post-Norm layer first; if not, peel `output_norm`!
    auto try_match_bidir_layer = [&](const ggml_tensor* layer_out_node,
                                     MatchedBidirLayer& layer,
                                     const ggml_tensor*& prev_out) -> bool {
        layer = MatchedBidirLayer{};
        layer.layer_out = layer_out_node;
        const ggml_tensor* u = unwrap_single_view(layer_out_node);
        if (!u) return false;

        // ---- Case A: Post-Norm Layer (BERT / RoBERTa / BGE / Nomic / Jina) ----
        //   layer_out = Norm(ADD(ffn_out, ffn_inp))
        //   ffn_inp   = Norm(ADD(attn_out, inpL))
        {
            BidirNormKind ffn_pnk = BidirNormKind::None;
            const ggml_tensor *fn_x = nullptr, *fn_w = nullptr, *fn_b = nullptr;
            float fn_eps = 1e-6f;
            if (match_any_norm(u, ffn_pnk, fn_x, fn_w, fn_b, fn_eps) && fn_w != nullptr) {
                const ggml_tensor* res2 = unwrap_single_view(fn_x);
                if (res2 && res2->op == GGML_OP_ADD && res2->src[0] && res2->src[1]) {
                    const ggml_tensor* ffn_inp = nullptr;
                    auto try_post_ffn = [&](const ggml_tensor* cf, const ggml_tensor* cr) -> bool {
                        MatchedBidirLayer tmp = layer;
                        if (match_bidir_ffn(cf, cr, tmp)) {
                            layer = tmp;
                            ffn_inp = cr;
                            return true;
                        }
                        return false;
                    };
                    if (try_post_ffn(res2->src[0], res2->src[1]) ||
                        try_post_ffn(res2->src[1], res2->src[0])) {
                        layer.is_post_norm = true;
                        layer.ffn_post_norm_kind = ffn_pnk;
                        layer.ffn_post_norm_w = fn_w;
                        layer.ffn_post_norm_b = fn_b;
                        layer.ffn_post_norm_eps = fn_eps;
                        layer.ffn_post_norm_before_res = false;

                        BidirNormKind attn_pnk = BidirNormKind::None;
                        const ggml_tensor *an_x = nullptr, *an_w = nullptr, *an_b = nullptr;
                        float an_eps = 1e-6f;
                        if (match_any_norm(ffn_inp, attn_pnk, an_x, an_w, an_b, an_eps) && an_w != nullptr) {
                            const ggml_tensor* res1 = unwrap_single_view(an_x);
                            if (res1 && res1->op == GGML_OP_ADD && res1->src[0] && res1->src[1]) {
                                const ggml_tensor* r1_a = res1->src[0];
                                const ggml_tensor* r1_b = res1->src[1];
                                // Unwrap optional last-layer inp_out_ids row-crop applied symmetrically to both branches
                                if (r1_a->op == GGML_OP_GET_ROWS && r1_b->op == GGML_OP_GET_ROWS &&
                                    r1_a->src[0] && r1_b->src[0] && r1_a->src[1] && r1_a->src[1] == r1_b->src[1] &&
                                    r1_a->ne[1] == r1_a->src[0]->ne[1] && r1_b->ne[1] == r1_b->src[0]->ne[1]) {
                                    r1_a = r1_a->src[0];
                                    r1_b = r1_b->src[0];
                                }
                                auto try_post_attn = [&](const ggml_tensor* ca, const ggml_tensor* cinp) -> bool {
                                    MatchedBidirLayer tmp = layer;
                                    if (match_bidir_attention(ca, cinp, tmp)) {
                                        layer = tmp;
                                        prev_out = cinp;
                                        return true;
                                    }
                                    return false;
                                };
                                if (try_post_attn(r1_a, r1_b) || try_post_attn(r1_b, r1_a)) {
                                    layer.attn_post_norm_kind = attn_pnk;
                                    layer.attn_post_norm_w = an_w;
                                    layer.attn_post_norm_b = an_b;
                                    layer.attn_post_norm_eps = an_eps;
                                    layer.attn_post_norm_before_res = false;
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---- Case B: Pre-Norm / 4-Norm Sandwich Layer (ModernBERT / Gemma-Embedding) ----
        //   layer_out = ADD([ffn_post_norm(]ffn_out[)], ffn_inp)
        //   ffn_inp   = ADD([attn_post_norm(]attn_out[)], inpL)
        if (u->op == GGML_OP_ADD && u->src[0] && u->src[1]) {
            auto it_u = node_idx.find(u);
            if (it_u == node_idx.end()) return false;

            auto find_norm_of = [&](int lim, const ggml_tensor* target,
                                    const ggml_tensor*& out_node,
                                    BidirNormKind& nk, const ggml_tensor*& nw,
                                    const ggml_tensor*& nb, float& neps) -> bool {
                for (int k = lim - 1; k >= 0; --k) {
                    const ggml_tensor* kn = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), k);
                    const ggml_tensor* nx = nullptr;
                    if (match_any_norm(kn, nk, nx, nw, nb, neps) && nw != nullptr &&
                        unwrap_single_view(nx) == unwrap_single_view(target)) {
                        out_node = kn;
                        return true;
                    }
                }
                return false;
            };

            const ggml_tensor* ffn_inp = nullptr;
            auto try_pre_ffn = [&](const ggml_tensor* cf, const ggml_tensor* cr) -> bool {
                const ggml_tensor* ffn_core = unwrap_single_view(cf);
                BidirNormKind fpnk = BidirNormKind::None;
                const ggml_tensor *fpnw = nullptr, *fpnb = nullptr, *fpx = nullptr;
                float fpneps = 1e-6f;
                if (match_any_norm(ffn_core, fpnk, fpx, fpnw, fpnb, fpneps) && fpnw != nullptr) {
                    ffn_core = unwrap_single_view(fpx);
                } else {
                    fpnk = BidirNormKind::None; fpnw = nullptr; fpnb = nullptr;
                }

                const ggml_tensor* ffn_pre_n = nullptr;
                BidirNormKind pre_nk = BidirNormKind::None;
                const ggml_tensor *pre_nw = nullptr, *pre_nb = nullptr;
                float pre_neps = 1e-6f;
                if (!find_norm_of(it_u->second, cr, ffn_pre_n, pre_nk, pre_nw, pre_nb, pre_neps)) {
                    return false;
                }

                MatchedBidirLayer tmp = layer;
                if (!match_bidir_ffn(ffn_core, ffn_pre_n, tmp)) return false;
                layer = tmp;
                layer.is_post_norm = false;
                layer.ffn_pre_norm_kind = pre_nk;
                layer.ffn_pre_norm_w = pre_nw;
                layer.ffn_pre_norm_b = pre_nb;
                layer.ffn_pre_norm_eps = pre_neps;
                layer.ffn_post_norm_kind = fpnk;
                layer.ffn_post_norm_w = fpnw;
                layer.ffn_post_norm_b = fpnb;
                layer.ffn_post_norm_eps = fpneps;
                layer.ffn_post_norm_before_res = (fpnw != nullptr);
                ffn_inp = cr;
                return true;
            };

            if (!try_pre_ffn(u->src[0], u->src[1]) && !try_pre_ffn(u->src[1], u->src[0])) {
                return false;
            }

            const ggml_tensor* res1 = unwrap_single_view(ffn_inp);
            if (!res1 || res1->op != GGML_OP_ADD || !res1->src[0] || !res1->src[1]) return false;
            auto it_r1 = node_idx.find(res1);
            if (it_r1 == node_idx.end()) return false;
            const ggml_tensor* r1_a = res1->src[0];
            const ggml_tensor* r1_b = res1->src[1];
            if (r1_a->op == GGML_OP_GET_ROWS && r1_b->op == GGML_OP_GET_ROWS &&
                r1_a->src[0] && r1_b->src[0] && r1_a->src[1] && r1_a->src[1] == r1_b->src[1] &&
                r1_a->ne[1] == r1_a->src[0]->ne[1] && r1_b->ne[1] == r1_b->src[0]->ne[1]) {
                r1_a = r1_a->src[0];
                r1_b = r1_b->src[0];
            }

            auto try_pre_attn = [&](const ggml_tensor* ca, const ggml_tensor* cinp) -> bool {
                const ggml_tensor* attn_core = unwrap_single_view(ca);
                BidirNormKind apnk = BidirNormKind::None;
                const ggml_tensor *apnw = nullptr, *apnb = nullptr, *apx = nullptr;
                float apneps = 1e-6f;
                if (match_any_norm(attn_core, apnk, apx, apnw, apnb, apneps) && apnw != nullptr) {
                    attn_core = unwrap_single_view(apx);
                } else {
                    apnk = BidirNormKind::None; apnw = nullptr; apnb = nullptr;
                }

                // Try with Pre-Attention Norm first, then direct identity input (ModernBERT layer 0)
                const ggml_tensor* attn_pre_n = nullptr;
                BidirNormKind pre_nk = BidirNormKind::None;
                const ggml_tensor *pre_nw = nullptr, *pre_nb = nullptr;
                float pre_neps = 1e-6f;
                if (find_norm_of(it_r1->second, cinp, attn_pre_n, pre_nk, pre_nw, pre_nb, pre_neps)) {
                    MatchedBidirLayer tmp = layer;
                    if (match_bidir_attention(attn_core, attn_pre_n, tmp)) {
                        layer = tmp;
                        layer.attn_pre_norm_kind = pre_nk;
                        layer.attn_pre_norm_w = pre_nw;
                        layer.attn_pre_norm_b = pre_nb;
                        layer.attn_pre_norm_eps = pre_neps;
                        layer.attn_post_norm_kind = apnk;
                        layer.attn_post_norm_w = apnw;
                        layer.attn_post_norm_b = apnb;
                        layer.attn_post_norm_eps = apneps;
                        layer.attn_post_norm_before_res = (apnw != nullptr);
                        prev_out = cinp;
                        return true;
                    }
                }
                MatchedBidirLayer tmp = layer;
                if (match_bidir_attention(attn_core, cinp, tmp)) {
                    layer = tmp;
                    layer.attn_pre_norm_kind = BidirNormKind::None;
                    layer.attn_post_norm_kind = apnk;
                    layer.attn_post_norm_w = apnw;
                    layer.attn_post_norm_b = apnb;
                    layer.attn_post_norm_eps = apneps;
                    layer.attn_post_norm_before_res = (apnw != nullptr);
                    prev_out = cinp;
                    return true;
                }
                return false;
            };

            return try_pre_attn(r1_a, r1_b) || try_pre_attn(r1_b, r1_a);
        }

        return false;
    };

    // Check if `cur` is a Pre-Norm final output_norm (i.e. does NOT match a Post-Norm layer directly)
    {
        MatchedBidirLayer probe_layer;
        const ggml_tensor* probe_prev = nullptr;
        if (!try_match_bidir_layer(cur, probe_layer, probe_prev)) {
            BidirNormKind onk = BidirNormKind::None;
            const ggml_tensor *ox = nullptr, *ow = nullptr, *ob = nullptr;
            float oeps = 1e-6f;
            if (match_any_norm(cur, onk, ox, ow, ob, oeps) && ow != nullptr) {
                out.output_norm_kind = onk;
                out.output_norm_w = ow;
                out.output_norm_b = ob;
                out.output_norm_eps = oeps;
                cur = unwrap_single_view(ox);
            }
        }
    }

    // 4. Walk backwards through all Bidirectional Transformer layers
    std::vector<MatchedBidirLayer> rev_layers;
    while (cur != nullptr) {
        MatchedBidirLayer layer;
        const ggml_tensor* prev_out = nullptr;
        if (!try_match_bidir_layer(cur, layer, prev_out)) break;
        rev_layers.push_back(layer);
        cur = unwrap_single_view(prev_out);
    }

    if (rev_layers.empty()) return false;
    std::reverse(rev_layers.begin(), rev_layers.end());
    out.layers = std::move(rev_layers);
    out.input_tensor = cur;
    if (!out.input_tensor || out.input_tensor->type != GGML_TYPE_F32) return false;

    out.hidden_size = static_cast<uint32_t>(out.input_tensor->ne[0]);
    out.S = static_cast<uint32_t>(out.input_tensor->ne[1]);
    if (out.hidden_size == 0 || (out.hidden_size % 64u) != 0 || out.S == 0) return false;

    for (const auto& l : out.layers) {
        if (l.ffn_size == 0 || (l.ffn_size % 64u) != 0) return false;
        if (l.n_heads == 0 || l.n_kv_heads == 0 || l.head_dim == 0) return false;
    }

    // 5. Trace Input Prologue: [tok_norm] <- [+ pos_embd] <- [+ type_row0] <- [* scale] <- GET_ROWS(tok_embd, ids)
    {
        const ggml_tensor* p = unwrap_single_view(out.input_tensor);
        BidirNormKind tnk = BidirNormKind::None;
        const ggml_tensor *tx = nullptr, *tw = nullptr, *tb = nullptr;
        float teps = 1e-6f;
        if (match_any_norm(p, tnk, tx, tw, tb, teps)) {
            out.tok_norm_kind = tnk;
            out.tok_norm_w = tw;
            out.tok_norm_b = tb;
            out.tok_norm_eps = teps;
            p = unwrap_single_view(tx);
        }

        // Unwrap optional + pos_embd and + type_row0 (in either order)
        for (int pass = 0; pass < 2; ++pass) {
            if (!p || p->op != GGML_OP_ADD || !p->src[0] || !p->src[1]) break;
            auto try_pos = [&](const ggml_tensor* side, const ggml_tensor* other) -> bool {
                const ggml_tensor* s = unwrap_single_view(side);
                if (s && s->op == GGML_OP_GET_ROWS && s->src[0] && s->src[1] &&
                    is_leaf_weight(s->src[0]) && s->src[1]->type == GGML_TYPE_I32 &&
                    !out.pos_embd_w) {
                    // Distinguish pos_embd from tok_embd: if `other` is ADD or GET_ROWS or SCALE, `side` is pos_embd!
                    const ggml_tensor* ou = unwrap_single_view(other);
                    if (ou && (ou->op == GGML_OP_ADD || ou->op == GGML_OP_GET_ROWS || ou->op == GGML_OP_SCALE)) {
                        out.pos_embd_w = s->src[0];
                        out.pos_embd_ids = s->src[1];
                        p = ou;
                        return true;
                    }
                }
                return false;
            };
            auto try_type = [&](const ggml_tensor* side, const ggml_tensor* other) -> bool {
                const ggml_tensor* s = strip_views(side, /*strip_cont=*/false);
                if (s && s->op == GGML_OP_NONE && static_cast<uint32_t>(side->ne[0]) == out.hidden_size &&
                    side->ne[1] == 1 && !out.type_embd_w) {
                    out.type_embd_w = s;
                    p = unwrap_single_view(other);
                    return true;
                }
                return false;
            };
            if (try_type(p->src[1], p->src[0]) || try_type(p->src[0], p->src[1])) continue;
            if (try_pos(p->src[0], p->src[1]) || try_pos(p->src[1], p->src[0])) continue;
            break;
        }

        if (p && p->op == GGML_OP_SCALE && p->src[0] && op_param_f32(p, 1) == 0.0f) {
            out.tok_embd_scale = op_param_f32(p, 0);
            p = unwrap_single_view(p->src[0]);
        }

        if (p && p->op == GGML_OP_GET_ROWS && p->src[0] && p->src[1] &&
            p->src[1]->type == GGML_TYPE_I32 && is_supported_mm_weight_type(p->src[0]->type)) {
            out.tok_embd_w = p->src[0];
            out.tok_embd_ids = p->src[1];
            out.has_fused_prologue = true;
            out.first_node_idx = 0;
        }
    }

    // 6. Compute structural hash (all weights, norms, SWA/RoPE parameters, pooling & head)
    auto f32_hash_bits = [](float v) -> uint64_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        return static_cast<uint64_t>(u);
    };
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    hash_combine(h, static_cast<uint64_t>(out.layers.size()));
    hash_combine(h, out.hidden_size);
    hash_combine(h, static_cast<uint64_t>(out.pool_kind));
    hash_combine(h, (out.has_fused_prologue ? 1ULL : 0ULL) | (out.has_l2_norm ? 2ULL : 0ULL) |
                    (out.rank_uses_mean ? 4ULL : 0ULL) | (out.has_cls_softmax ? 8ULL : 0ULL) |
                    (static_cast<uint64_t>(out.tok_norm_kind) << 4) |
                    (static_cast<uint64_t>(out.output_norm_kind) << 8));
    hash_combine(h, out.tok_norm_w ? reinterpret_cast<uintptr_t>(out.tok_norm_w->data) : 0ULL);
    hash_combine(h, out.output_norm_w ? reinterpret_cast<uintptr_t>(out.output_norm_w->data) : 0ULL);
    hash_combine(h, out.cls_w ? reinterpret_cast<uintptr_t>(out.cls_w->data) : 0ULL);
    hash_combine(h, out.cls_out_w ? reinterpret_cast<uintptr_t>(out.cls_out_w->data) : 0ULL);
    const ggml_tensor* first_mask = out.layers[0].kq_mask;
    for (const auto& l : out.layers) {
        hash_combine(h, (l.is_post_norm ? 1ULL : 0ULL) | (l.has_rope ? 2ULL : 0ULL) |
                        (l.has_v_norm ? 4ULL : 0ULL) | (l.split_glu_swapped ? 8ULL : 0ULL) |
                        (static_cast<uint64_t>(l.ffn_kind) << 4) |
                        (static_cast<uint64_t>(l.plain_act) << 8) |
                        (static_cast<uint64_t>(l.glu_act) << 12) |
                        (static_cast<uint64_t>(l.qk_norm_kind) << 16));
        hash_combine(h, static_cast<uint64_t>(l.n_heads));
        hash_combine(h, static_cast<uint64_t>(l.n_kv_heads));
        hash_combine(h, static_cast<uint64_t>(l.head_dim));
        hash_combine(h, static_cast<uint64_t>(l.ffn_size));
        hash_combine(h, l.wqkv ? reinterpret_cast<uintptr_t>(l.wqkv->data)
                               : reinterpret_cast<uintptr_t>(l.wq->data));
        hash_combine(h, reinterpret_cast<uintptr_t>(l.wo->data));
        hash_combine(h, reinterpret_cast<uintptr_t>(l.ffn_down_w->data));
        if (l.has_rope) {
            hash_combine(h, static_cast<uint64_t>(l.rope.mode));
            hash_combine(h, static_cast<uint64_t>(l.rope.n_dims));
            hash_combine(h, static_cast<uint64_t>(l.rope.no_trunc));
            hash_combine(h, static_cast<uint64_t>(l.rope.n_ctx_orig));
            hash_combine(h, f32_hash_bits(l.rope.freq_base));
            hash_combine(h, f32_hash_bits(l.rope.freq_scale));
            hash_combine(h, f32_hash_bits(l.rope.ext_factor));
            hash_combine(h, f32_hash_bits(l.rope.attn_factor));
            hash_combine(h, f32_hash_bits(l.rope.beta_fast));
            hash_combine(h, f32_hash_bits(l.rope.beta_slow));
            for (int si = 0; si < 4; ++si) {
                hash_combine(h, static_cast<uint64_t>(l.rope.sections[si]));
            }
        }
        hash_combine(h, (l.kq_mask != first_mask) ? 0xC3C3ULL : 0x3C3CULL);
    }
    out.structural_hash = h;
    return true;
}

bool match_conv_tdnn_pool_graph(const ggml_cgraph* cgraph, MatchedConvTdnnPoolGraph& out) {
    out = MatchedConvTdnnPoolGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 50) return false;

    const ggml_tensor* cur = ggml_graph_node(cg, n_nodes - 1);
    if (!cur) return false;
    out.output_tensor = cur;

    // 1. Tail: CONT(RESHAPE_1D(bn1d(dense_bn, MUL_MAT(RESHAPE_2D(dense_w), stats))))
    const ggml_tensor* emb_bn = strip_views(cur, /*strip_cont=*/true);
    const ggml_tensor* emb_mm = nullptr;
    if (!match_frozen_bn(emb_bn, out.dense_bn, emb_mm)) return false;
    if (!emb_mm || emb_mm->op != GGML_OP_MUL_MAT || !emb_mm->src[0] || !emb_mm->src[1]) return false;

    const ggml_tensor* dense_w = strip_views(emb_mm->src[0], /*strip_cont=*/false);
    if (!is_leaf_weight(dense_w)) return false;
    if (dense_w->type != GGML_TYPE_F16 && dense_w->type != GGML_TYPE_F32 && dense_w->type != GGML_TYPE_BF16) {
        return false;
    }
    const int64_t stats_dim = emb_mm->src[0]->ne[0];
    const int64_t out_dim = emb_mm->src[0]->ne[1];
    if (stats_dim <= 0 || (stats_dim % 2) != 0 || out_dim <= 0) return false;
    if (static_cast<int64_t>(ggml_nelements(out.dense_bn.mean)) != out_dim) return false;
    out.dense_w = dense_w;
    out.out_dim = static_cast<uint32_t>(out_dim);
    out.pool_channels = static_cast<uint32_t>(stats_dim / 2);

    // 2. StatsPool: CONCAT(dim=0, CONT(TRANSPOSE(mean)), CONT(TRANSPOSE(sd)))
    const ggml_tensor* stats = emb_mm->src[1];
    if (!stats || stats->op != GGML_OP_CONCAT || op_param_i32(stats, 0) != 0 ||
        !stats->src[0] || !stats->src[1]) {
        return false;
    }
    auto unwrap_ct = [](const ggml_tensor* t) -> const ggml_tensor* {
        if (!t || t->op != GGML_OP_CONT || !t->src[0] ||
            t->src[0]->op != GGML_OP_TRANSPOSE || !t->src[0]->src[0]) {
            return nullptr;
        }
        return t->src[0]->src[0];
    };
    const ggml_tensor* mean_node = unwrap_ct(stats->src[0]);
    const ggml_tensor* sd_node = unwrap_ct(stats->src[1]);
    if (!mean_node || mean_node->op != GGML_OP_MEAN || !mean_node->src[0]) return false;
    const ggml_tensor* xt_pool = mean_node->src[0];
    if (!xt_pool || xt_pool->ne[0] < 2 || xt_pool->ne[1] != out.pool_channels) return false;
    const uint32_t T1 = static_cast<uint32_t>(xt_pool->ne[0]);
    out.T1 = T1;

    // sd = SQRT(RELU(SCALE(SUB(MEAN(MUL(xt, xt)), MUL(mean, mean)), scale_val)))
    if (!sd_node || sd_node->op != GGML_OP_SQRT || !sd_node->src[0]) return false;
    const ggml_tensor* var_relu = nullptr;
    if (!match_unary_op(sd_node->src[0], GGML_UNARY_OP_RELU, var_relu)) return false;
    const ggml_tensor* var_sub = var_relu;
    out.unbiased_std = false;
    if (var_relu->op == GGML_OP_SCALE && var_relu->src[0]) {
        const float sc = op_param_f32(var_relu, 0);
        const float expected_unbiased = static_cast<float>(T1) / static_cast<float>(T1 - 1u);
        if (std::fabs(sc - expected_unbiased) < 1e-4f) {
            out.unbiased_std = true;
        } else if (std::fabs(sc - 1.0f) > 1e-4f) {
            return false;
        }
        var_sub = var_relu->src[0];
    }
    if (!var_sub || var_sub->op != GGML_OP_SUB || !var_sub->src[0] || !var_sub->src[1]) return false;
    const ggml_tensor* m2_node = var_sub->src[0];
    const ggml_tensor* sq_mean = var_sub->src[1];
    if (!m2_node || m2_node->op != GGML_OP_MEAN || !m2_node->src[0] ||
        m2_node->src[0]->op != GGML_OP_MUL ||
        m2_node->src[0]->src[0] != xt_pool || m2_node->src[0]->src[1] != xt_pool) {
        return false;
    }
    if (!sq_mean || sq_mean->op != GGML_OP_MUL ||
        sq_mean->src[0] != mean_node || sq_mean->src[1] != mean_node) {
        return false;
    }

    // xt_pool = CONT(TRANSPOSE(RELU(bn1d(out_bn, x_after_blocks))))
    const ggml_tensor* out_act = unwrap_ct(xt_pool);
    const ggml_tensor* out_bn_node = nullptr;
    if (!match_unary_op(out_act, GGML_UNARY_OP_RELU, out_bn_node)) return false;
    const ggml_tensor* x_blocks = nullptr;
    if (!match_frozen_bn(out_bn_node, out.out_bn, x_blocks)) return false;
    if (static_cast<uint64_t>(ggml_nelements(out.out_bn.mean)) != out.pool_channels) return false;

    // Helper: match one context-gated TDNN layer taking `expected_x_in`
    const ggml_tensor* shared_segfix = nullptr;
    uint32_t shared_seg_len = 0;
    auto match_cam_layer = [&](const ggml_tensor* layer_out,
                               const ggml_tensor* expected_x_in,
                               MatchedContextGatedTdnnLayer& ly) -> bool {
        ly = MatchedContextGatedTdnnLayer{};
        if (!layer_out || layer_out->op != GGML_OP_MUL || !layer_out->src[0] || !layer_out->src[1]) {
            return false;
        }
        auto try_mul = [&](const ggml_tensor* y_side, const ggml_tensor* m_side) -> bool {
            // m = SIGMOID(conv1d(ctx2, RELU(conv1d(ctx1, ADD(seg, gmean)))))
            const ggml_tensor* ctx2_out = nullptr;
            if (!match_unary_op(m_side, GGML_UNARY_OP_SIGMOID, ctx2_out)) return false;
            const ggml_tensor *ctx2_in = nullptr;
            uint32_t s2 = 0, pl2 = 0, pr2 = 0, d2 = 0;
            if (!match_channel_conv1d(ctx2_out, ly.ctx2_w, ly.ctx2_b, ctx2_in, s2, pl2, pr2, d2)) {
                return false;
            }
            if (ly.ctx2_w->ne[0] != 1 || s2 != 1 || pl2 != 0 || pr2 != 0 || d2 != 1) return false;

            const ggml_tensor* ctx1_out = nullptr;
            if (!match_unary_op(ctx2_in, GGML_UNARY_OP_RELU, ctx1_out)) return false;
            const ggml_tensor* ctx_add = nullptr;
            uint32_t s1 = 0, pl1 = 0, pr1 = 0, d1 = 0;
            if (!match_channel_conv1d(ctx1_out, ly.ctx1_w, ly.ctx1_b, ctx_add, s1, pl1, pr1, d1)) {
                return false;
            }
            if (ly.ctx1_w->ne[0] != 1 || s1 != 1 || pl1 != 0 || pr1 != 0 || d1 != 1) return false;
            if (!ctx_add || ctx_add->op != GGML_OP_ADD || !ctx_add->src[0] || !ctx_add->src[1]) {
                return false;
            }

            // Local dilated Conv1D branch: y = conv1d_dil(local_w, nullptr, h, pad, dil)
            const ggml_tensor* h_local = nullptr;
            const ggml_tensor* local_b = nullptr;
            uint32_t sl = 0, pll = 0, prl = 0, dl = 0;
            if (!match_channel_conv1d(y_side, ly.local_w, local_b, h_local, sl, pll, prl, dl)) {
                return false;
            }
            if (local_b != nullptr || sl != 1 || pll != prl) return false;
            const uint32_t expected_pad = (static_cast<uint32_t>(ly.local_w->ne[0]) - 1u) / 2u * dl;
            if (pll != expected_pad) return false;
            ly.local_pad = pll;
            ly.local_dil = dl;

            // Context pooling branches: ADD(seg, gmean) sharing ht = CONT(TRANSPOSE(h_local))
            auto match_ctx_pair = [&](const ggml_tensor* seg_side, const ggml_tensor* gm_side) -> bool {
                const ggml_tensor* gm = unwrap_ct(gm_side);
                if (!gm || gm->op != GGML_OP_MEAN || !gm->src[0]) return false;
                const ggml_tensor* ht = gm->src[0];
                if (unwrap_ct(ht) != h_local) return false;

                // seg = CONT(TRANSPOSE(CONT(VIEW_2D(UPSCALE(MUL(POOL_1D(padded_or_ht), segfix))))))
                const ggml_tensor* exp_v = unwrap_ct(seg_side);
                if (!exp_v) return false;
                const ggml_tensor* ups = strip_views(exp_v, /*strip_cont=*/true);
                if (!ups || ups->op != GGML_OP_UPSCALE || !ups->src[0]) return false;
                if (op_param_i32(ups, 0) != GGML_SCALE_MODE_NEAREST) return false;
                const ggml_tensor* mul_sf = ups->src[0];
                if (!mul_sf || mul_sf->op != GGML_OP_MUL || !mul_sf->src[0] || !mul_sf->src[1]) {
                    return false;
                }
                const ggml_tensor* pool_node = nullptr;
                const ggml_tensor* sf_node = nullptr;
                if (mul_sf->src[0]->op == GGML_OP_POOL_1D) {
                    pool_node = mul_sf->src[0];
                    sf_node = mul_sf->src[1];
                } else if (mul_sf->src[1]->op == GGML_OP_POOL_1D) {
                    pool_node = mul_sf->src[1];
                    sf_node = mul_sf->src[0];
                } else {
                    return false;
                }
                if (op_param_i32(pool_node, 0) != GGML_OP_POOL_AVG || op_param_i32(pool_node, 3) != 0) {
                    return false;
                }
                const int32_t seg_k = op_param_i32(pool_node, 1);
                const int32_t seg_s = op_param_i32(pool_node, 2);
                if (seg_k <= 0 || seg_k != seg_s) return false;
                const ggml_tensor* pool_in = pool_node->src[0];
                if (!pool_in) return false;
                if (pool_in->op == GGML_OP_PAD && pool_in->src[0]) {
                    pool_in = pool_in->src[0];
                }
                if (pool_in != ht) return false;

                if (!sf_node || sf_node->op != GGML_OP_NONE || sf_node->type != GGML_TYPE_F32) {
                    return false;
                }
                const uint32_t S_exp = (T1 + static_cast<uint32_t>(seg_k) - 1u) / static_cast<uint32_t>(seg_k);
                if (sf_node->ne[0] != S_exp) return false;
                if (shared_segfix == nullptr) {
                    shared_segfix = sf_node;
                    shared_seg_len = static_cast<uint32_t>(seg_k);
                } else if (shared_segfix != sf_node || shared_seg_len != static_cast<uint32_t>(seg_k)) {
                    return false;
                }
                ly.seg_len = static_cast<uint32_t>(seg_k);
                return true;
            };
            if (!match_ctx_pair(ctx_add->src[0], ctx_add->src[1]) &&
                !match_ctx_pair(ctx_add->src[1], ctx_add->src[0])) {
                return false;
            }

            // Bottleneck: h = RELU(bn1d(nl2_bn, conv1d(linear1_w, RELU(bn1d(nl1_bn, expected_x_in)))))
            const ggml_tensor* nl2_bn_n = nullptr;
            if (!match_unary_op(h_local, GGML_UNARY_OP_RELU, nl2_bn_n)) return false;
            const ggml_tensor* lin1_out = nullptr;
            if (!match_frozen_bn(nl2_bn_n, ly.nl2_bn, lin1_out)) return false;
            const ggml_tensor* lin1_b = nullptr;
            const ggml_tensor* nl1_relu = nullptr;
            uint32_t sl1 = 0, pll1 = 0, prl1 = 0, dl1 = 0;
            if (!match_channel_conv1d(lin1_out, ly.linear1_w, lin1_b, nl1_relu, sl1, pll1, prl1, dl1)) {
                return false;
            }
            if (lin1_b != nullptr || ly.linear1_w->ne[0] != 1 || sl1 != 1 || pll1 != 0 || prl1 != 0 || dl1 != 1) {
                return false;
            }
            const ggml_tensor* nl1_bn_n = nullptr;
            if (!match_unary_op(nl1_relu, GGML_UNARY_OP_RELU, nl1_bn_n)) return false;
            const ggml_tensor* x_in = nullptr;
            if (!match_frozen_bn(nl1_bn_n, ly.nl1_bn, x_in)) return false;
            if (x_in != expected_x_in) return false;

            ly.in_channels = static_cast<uint32_t>(ly.linear1_w->ne[1]);
            ly.bn_channels = static_cast<uint32_t>(ly.linear1_w->ne[2]);
            ly.ctx_channels = static_cast<uint32_t>(ly.ctx1_w->ne[2]);
            ly.growth_channels = static_cast<uint32_t>(ly.local_w->ne[2]);
            if (ly.local_w->ne[1] != ly.bn_channels || ly.ctx1_w->ne[1] != ly.bn_channels ||
                ly.ctx2_w->ne[1] != ly.ctx_channels || ly.ctx2_w->ne[2] != ly.growth_channels) {
                return false;
            }
            return true;
        };
        return try_mul(layer_out->src[0], layer_out->src[1]) ||
               try_mul(layer_out->src[1], layer_out->src[0]);
    };

    // 3. Walk backward through Dense TDNN blocks: transition + CONCAT chain of context-gated layers
    std::vector<MatchedDenseTdnnBlock> rev_blocks;
    const ggml_tensor* bcur = x_blocks;
    while (bcur) {
        MatchedDenseTdnnBlock blk{};
        const ggml_tensor* tr_b = nullptr;
        const ggml_tensor* tr_relu = nullptr;
        uint32_t tr_s = 0, tr_pl = 0, tr_pr = 0, tr_d = 0;
        if (!match_channel_conv1d(bcur, blk.transit_w, tr_b, tr_relu, tr_s, tr_pl, tr_pr, tr_d)) {
            break;
        }
        if (tr_b != nullptr || blk.transit_w->ne[0] != 1 || tr_s != 1 || tr_pl != 0 || tr_pr != 0 || tr_d != 1) {
            break;
        }
        const ggml_tensor* tr_bn_n = nullptr;
        if (!match_unary_op(tr_relu, GGML_UNARY_OP_RELU, tr_bn_n)) break;
        const ggml_tensor* cat = nullptr;
        if (!match_frozen_bn(tr_bn_n, blk.transit_bn, cat)) break;
        if (!cat || cat->op != GGML_OP_CONCAT || op_param_i32(cat, 0) != 0) break;

        blk.out_channels = static_cast<uint32_t>(blk.transit_w->ne[2]);
        std::vector<MatchedContextGatedTdnnLayer> rev_layers;
        while (cat && cat->op == GGML_OP_CONCAT && op_param_i32(cat, 0) == 0 &&
               cat->src[0] && cat->src[1]) {
            MatchedContextGatedTdnnLayer ly{};
            if (!match_cam_layer(cat->src[1], cat->src[0], ly)) return false;
            rev_layers.push_back(ly);
            cat = cat->src[0];
        }
        if (rev_layers.empty()) return false;
        std::reverse(rev_layers.begin(), rev_layers.end());
        blk.layers = std::move(rev_layers);
        rev_blocks.push_back(std::move(blk));
        bcur = cat;
    }
    if (rev_blocks.empty() || !shared_segfix || shared_seg_len == 0) return false;
    std::reverse(rev_blocks.begin(), rev_blocks.end());
    out.blocks = std::move(rev_blocks);
    out.segfix_tensor = shared_segfix;
    out.seg_len = shared_seg_len;
    out.S = static_cast<uint32_t>(shared_segfix->ne[0]);

    // 4. Initial TDNN: RELU(bn1d(tdnn_bn, conv1d(tdnn_w, x_fcm, stride, pad_l, pad_r)))
    const ggml_tensor* tdnn_bn_n = nullptr;
    if (!match_unary_op(bcur, GGML_UNARY_OP_RELU, tdnn_bn_n)) return false;
    const ggml_tensor* tdnn_conv_out = nullptr;
    if (!match_frozen_bn(tdnn_bn_n, out.tdnn_bn, tdnn_conv_out)) return false;
    const ggml_tensor* tdnn_b = nullptr;
    const ggml_tensor* x_fcm = nullptr;
    uint32_t tdnn_dil = 1;
    if (!match_channel_conv1d(tdnn_conv_out, out.tdnn_w, tdnn_b, x_fcm,
                              out.tdnn_stride, out.tdnn_pad_l, out.tdnn_pad_r, tdnn_dil)) {
        return false;
    }
    if (tdnn_b != nullptr || tdnn_dil != 1) return false;
    out.tdnn_out_c = static_cast<uint32_t>(out.tdnn_w->ne[2]);

    // 5. 2D-BN-ResNet frontend: x_fcm = CONT(TRANSPOSE(RESHAPE_2D(RELU(bn2d(conv2)), T, H*C)))
    const ggml_tensor* fcm_r2d = unwrap_ct(x_fcm);
    if (!fcm_r2d || fcm_r2d->op != GGML_OP_RESHAPE || !fcm_r2d->src[0]) return false;
    const ggml_tensor* fcm_c2_relu = fcm_r2d->src[0];
    if (fcm_c2_relu->ne[0] != fcm_r2d->ne[0] ||
        fcm_c2_relu->ne[1] * fcm_c2_relu->ne[2] != fcm_r2d->ne[1] ||
        fcm_c2_relu->ne[3] != 1) {
        return false;
    }
    out.T = static_cast<uint32_t>(fcm_c2_relu->ne[0]);
    out.fcm_out_h = static_cast<uint32_t>(fcm_c2_relu->ne[1]);
    out.fcm_out_c = static_cast<uint32_t>(fcm_c2_relu->ne[2]);

    const ggml_tensor* fcm_c2_bn = nullptr;
    if (!match_unary_op(fcm_c2_relu, GGML_UNARY_OP_RELU, fcm_c2_bn)) return false;
    const ggml_tensor* rcur = nullptr;
    if (!match_bn_conv2d_op(fcm_c2_bn, out.stem_conv2, rcur)) return false;

    // Walk backward through 2D residual blocks: RELU(ADD(bn2(conv2(RELU(bn1(conv1(x))))), x_or_sc))
    std::vector<MatchedBnRes2dBlock> rev_res;
    while (rcur) {
        const ggml_tensor* add_n = nullptr;
        if (!match_unary_op(rcur, GGML_UNARY_OP_RELU, add_n)) break;
        if (!add_n || add_n->op != GGML_OP_ADD || !add_n->src[0] || !add_n->src[1]) break;

        MatchedBnRes2dBlock rb{};
        const ggml_tensor* prev_x = nullptr;
        auto try_res = [&](const ggml_tensor* main_side, const ggml_tensor* skip_side) -> bool {
            const ggml_tensor* c1_relu = nullptr;
            if (!match_bn_conv2d_op(main_side, rb.conv2, c1_relu)) return false;
            const ggml_tensor* c1_bn = nullptr;
            if (!match_unary_op(c1_relu, GGML_UNARY_OP_RELU, c1_bn)) return false;
            const ggml_tensor* x_in = nullptr;
            if (!match_bn_conv2d_op(c1_bn, rb.conv1, x_in)) return false;

            if (skip_side == x_in) {
                rb.has_shortcut = false;
                prev_x = x_in;
                return true;
            }
            const ggml_tensor* sc_in = nullptr;
            if (match_bn_conv2d_op(skip_side, rb.shortcut, sc_in) && sc_in == x_in) {
                rb.has_shortcut = true;
                prev_x = x_in;
                return true;
            }
            return false;
        };
        if (!try_res(add_n->src[0], add_n->src[1]) && !try_res(add_n->src[1], add_n->src[0])) {
            break;
        }
        rev_res.push_back(rb);
        rcur = prev_x;
    }
    std::reverse(rev_res.begin(), rev_res.end());
    out.res2d_blocks = std::move(rev_res);

    // Stem conv1: RELU(bn2d(conv1(RESHAPE_4D(inp_raw, T, F, 1, 1))))
    const ggml_tensor* c1_bn = nullptr;
    if (!match_unary_op(rcur, GGML_UNARY_OP_RELU, c1_bn)) return false;
    const ggml_tensor* inp_4d = nullptr;
    if (!match_bn_conv2d_op(c1_bn, out.stem_conv1, inp_4d)) return false;
    if (!inp_4d || inp_4d->ne[0] != out.T || inp_4d->ne[2] != 1 || inp_4d->ne[3] != 1) return false;
    out.F = static_cast<uint32_t>(inp_4d->ne[1]);

    const ggml_tensor* inp_raw = strip_views(inp_4d, /*strip_cont=*/false);
    if (!inp_raw || inp_raw->op != GGML_OP_NONE || inp_raw->type != GGML_TYPE_F32) return false;
    if (inp_raw->ne[0] != out.T || inp_raw->ne[1] != out.F) return false;
    out.input_tensor = inp_raw;

    uint64_t h = 0x54444e4e504f4f4cULL;
    hash_combine(h, (static_cast<uint64_t>(out.T) << 32) | out.F);
    hash_combine(h, (static_cast<uint64_t>(out.T1) << 32) | out.S);
    hash_combine(h, (static_cast<uint64_t>(out.seg_len) << 32) | out.out_dim);
    hash_combine(h, reinterpret_cast<uintptr_t>(out.stem_conv1.weight));
    hash_combine(h, reinterpret_cast<uintptr_t>(out.stem_conv2.weight));
    hash_combine(h, reinterpret_cast<uintptr_t>(out.tdnn_w));
    hash_combine(h, reinterpret_cast<uintptr_t>(out.dense_w));
    hash_combine(h, static_cast<uint64_t>(out.res2d_blocks.size()));
    hash_combine(h, static_cast<uint64_t>(out.blocks.size()));
    for (const auto& blk : out.blocks) {
        hash_combine(h, static_cast<uint64_t>(blk.layers.size()));
        hash_combine(h, reinterpret_cast<uintptr_t>(blk.transit_w));
    }
    out.structural_hash = h;
    return true;
}

// ============================================================================
// Pure-DAG Loop Transformer Matcher (Depth-Mix + ShortConv + RelBias FA + SiTU MoE)
// ============================================================================

namespace {

bool match_l2_clip_node(const ggml_tensor* node,
                        const ggml_tensor*& out_x,
                        const ggml_tensor*& out_scale_w,
                        float& out_threshold) {
    out_x = nullptr;
    out_scale_w = nullptr;
    out_threshold = 0.0f;
    const ggml_tensor* sc = unwrap_single_view(node);
    if (!sc || sc->op != GGML_OP_SCALE || !sc->src[0] || op_param_f32(sc, 1) != 0.0f) return false;
    const float thresh = op_param_f32(sc, 0);
    if (!(thresh > 0.0f) || !std::isfinite(thresh)) return false;
    const ggml_tensor* l2 = unwrap_single_view(sc->src[0]);
    if (!l2 || l2->op != GGML_OP_L2_NORM || !l2->src[0]) return false;
    const float eps = op_param_f32(l2, 0);
    if (std::fabs(eps - thresh) > 1e-3f * thresh) return false;
    const ggml_tensor* cur = l2->src[0];
    if (cur->op == GGML_OP_MUL && cur->src[0] && cur->src[1]) {
        if (is_leaf_weight(cur->src[1]) && cur->src[1]->type == GGML_TYPE_F32) {
            out_scale_w = cur->src[1];
            cur = cur->src[0];
        } else if (is_leaf_weight(cur->src[0]) && cur->src[0]->type == GGML_TYPE_F32) {
            out_scale_w = cur->src[0];
            cur = cur->src[1];
        }
    }
    out_x = unwrap_single_view(cur);
    out_threshold = thresh;
    return out_x != nullptr;
}

bool match_log_tau_chain(const ggml_tensor* tau_node,
                         const ggml_tensor*& out_pos,
                         float& out_floor,
                         float& out_alpha) {
    const ggml_tensor* sb2 = unwrap_single_view(tau_node);
    if (!sb2 || sb2->op != GGML_OP_SCALE || !sb2->src[0]) return false;
    const float alpha = op_param_f32(sb2, 0);
    const float bias2 = op_param_f32(sb2, 1);
    if (std::fabs(bias2 - 1.0f) > 1e-5f || alpha < 0.0f || !std::isfinite(alpha)) return false;

    const ggml_tensor* lg = unwrap_single_view(sb2->src[0]);
    if (!lg || lg->op != GGML_OP_LOG || !lg->src[0]) return false;

    const ggml_tensor* cl = unwrap_single_view(lg->src[0]);
    if (!cl || cl->op != GGML_OP_CLAMP || !cl->src[0]) return false;
    if (std::fabs(op_param_f32(cl, 0) - 1.0f) > 1e-5f) return false;

    const ggml_tensor* sc1 = unwrap_single_view(cl->src[0]);
    if (!sc1 || sc1->op != GGML_OP_SCALE || !sc1->src[0] || op_param_f32(sc1, 1) != 0.0f) return false;
    const float inv_floor = op_param_f32(sc1, 0);
    if (!(inv_floor > 0.0f) || !std::isfinite(inv_floor)) return false;

    const ggml_tensor* sb1 = unwrap_single_view(sc1->src[0]);
    if (!sb1 || sb1->op != GGML_OP_SCALE || !sb1->src[0]) return false;
    if (std::fabs(op_param_f32(sb1, 0) - 1.0f) > 1e-5f ||
        std::fabs(op_param_f32(sb1, 1) - 1.0f) > 1e-5f) return false;

    const ggml_tensor* cast_n = unwrap_single_view(sb1->src[0]);
    if (!cast_n || cast_n->op != GGML_OP_CPY || !cast_n->src[0]) return false;
    const ggml_tensor* pos = unwrap_single_view(cast_n->src[0]);
    if (!pos || pos->type != GGML_TYPE_I32) return false;

    out_pos = pos;
    out_floor = 1.0f / inv_floor;
    out_alpha = alpha;
    return true;
}

bool collect_mix_states(const ggml_tensor* states_node,
                        std::vector<const ggml_tensor*>& out_states,
                        float& out_eps) {
    if (!states_node) return false;
    if (states_node->op == GGML_OP_CONCAT && states_node->src[0] && states_node->src[1] &&
        op_param_i32(states_node, 0) == 1) {
        return collect_mix_states(states_node->src[0], out_states, out_eps) &&
               collect_mix_states(states_node->src[1], out_states, out_eps);
    }
    if (states_node->op == GGML_OP_RMS_NORM && states_node->src[0]) {
        const float eps = op_param_f32(states_node, 0);
        if (out_states.empty()) out_eps = eps;
        out_states.push_back(unwrap_single_view(states_node->src[0]));
        return out_states.back() != nullptr;
    }
    return false;
}

bool match_depth_mix_node(const ggml_tensor* mix_node,
                          std::vector<const ggml_tensor*>& out_states,
                          const ggml_tensor*& out_query,
                          float& out_eps,
                          float& out_score_scale) {
    out_states.clear();
    out_query = nullptr;
    out_eps = 1e-6f;
    out_score_scale = 0.0f;
    const ggml_tensor* mm_out = unwrap_single_view(mix_node);
    if (!mm_out || mm_out->op != GGML_OP_MUL_MAT || !mm_out->src[0] || !mm_out->src[1]) return false;

    const ggml_tensor* sm = mm_out->src[0];
    const ggml_tensor* st_tr = mm_out->src[1];
    if (sm->op != GGML_OP_SOFT_MAX || !sm->src[0]) return false;
    out_score_scale = op_param_f32(sm, 0);

    const ggml_tensor* mm_sc = sm->src[0];
    if (mm_sc->op != GGML_OP_MUL_MAT || !mm_sc->src[0] || !mm_sc->src[1]) return false;

    const ggml_tensor* states = mm_sc->src[0];
    if (strip_views(st_tr, /*strip_cont=*/true) != states) return false;

    const ggml_tensor* q_in = mm_sc->src[1];
    if (q_in->op == GGML_OP_REPEAT && q_in->src[0]) {
        q_in = q_in->src[0];
    }
    if (!is_leaf_weight(q_in) || q_in->type != GGML_TYPE_F32) return false;
    out_query = q_in;

    if (!collect_mix_states(states, out_states, out_eps) || out_states.empty()) return false;
    return true;
}

// Match mix slice: either RESHAPE(CONT(VIEW(mix_node, offset = q_idx * nb0))) or RESHAPE(mix_node)
bool unwrap_mix_slice(const ggml_tensor* node,
                      const ggml_tensor*& out_mix_node,
                      uint32_t& out_q_idx) {
    const ggml_tensor* u = unwrap_single_view(node);
    if (!u) return false;
    if (u->op == GGML_OP_CONT && u->src[0] && u->src[0]->op == GGML_OP_VIEW && u->src[0]->src[0]) {
        const ggml_tensor* v = u->src[0];
        const ggml_tensor* src = v->src[0];
        if (src->nb[0] == 0 || (v->view_offs % src->nb[0]) != 0) return false;
        out_mix_node = src;
        out_q_idx = static_cast<uint32_t>(v->view_offs / src->nb[0]);
        return true;
    }
    if (u->op == GGML_OP_MUL_MAT) {
        out_mix_node = u;
        out_q_idx = 0;
        return true;
    }
    return false;
}

// Match low-rank loop controller:
//   ADD(SUB(cur, MUL(TANH(MUL_MAT(forget, gate)), cur)), MUL(TANH(MUL_MAT(gain, gate)), msg))
bool match_loop_control_node(const ggml_tensor* node,
                             const ggml_tensor*& out_cur,
                             const ggml_tensor*& out_msg,
                             MatchedLoopControl& out_ctrl) {
    out_ctrl = MatchedLoopControl{};
    const ggml_tensor* add_n = unwrap_single_view(node);
    if (!add_n || add_n->op != GGML_OP_ADD || !add_n->src[0] || !add_n->src[1]) return false;

    const ggml_tensor* sub_n = add_n->src[0];
    const ggml_tensor* gain_mul = add_n->src[1];
    if (sub_n->op != GGML_OP_SUB && gain_mul->op == GGML_OP_SUB) {
        std::swap(sub_n, gain_mul);
    }
    if (!sub_n || sub_n->op != GGML_OP_SUB || !sub_n->src[0] || !sub_n->src[1]) return false;
    if (!gain_mul || gain_mul->op != GGML_OP_MUL || !gain_mul->src[0] || !gain_mul->src[1]) return false;

    const ggml_tensor* cur = sub_n->src[0];
    const ggml_tensor* fg_mul = sub_n->src[1];
    if (fg_mul->op != GGML_OP_MUL || !fg_mul->src[0] || !fg_mul->src[1]) return false;

    const ggml_tensor* fg_tanh = nullptr;
    if (fg_mul->src[1] == cur) fg_tanh = fg_mul->src[0];
    else if (fg_mul->src[0] == cur) fg_tanh = fg_mul->src[1];
    else return false;

    if (!fg_tanh || fg_tanh->op != GGML_OP_UNARY ||
        ggml_get_unary_op(fg_tanh) != GGML_UNARY_OP_TANH || !fg_tanh->src[0]) return false;

    const ggml_tensor* gn_tanh = nullptr;
    const ggml_tensor* msg = nullptr;
    if (gain_mul->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(gain_mul->src[0]) == GGML_UNARY_OP_TANH) {
        gn_tanh = gain_mul->src[0];
        msg = gain_mul->src[1];
    } else if (gain_mul->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(gain_mul->src[1]) == GGML_UNARY_OP_TANH) {
        gn_tanh = gain_mul->src[1];
        msg = gain_mul->src[0];
    } else {
        return false;
    }

    const ggml_tensor *w_fg = nullptr, *b_fg = nullptr, *gate_fg = nullptr;
    const ggml_tensor *w_gn = nullptr, *b_gn = nullptr, *gate_gn = nullptr;
    if (!match_linear(fg_tanh->src[0], w_fg, b_fg, gate_fg) || b_fg != nullptr) return false;
    if (!match_linear(gn_tanh->src[0], w_gn, b_gn, gate_gn) || b_gn != nullptr) return false;
    if (!gate_fg || gate_fg != gate_gn) return false;

    const ggml_tensor *w_dn = nullptr, *b_dn = nullptr, *gate_in = nullptr;
    if (!match_linear(gate_fg, w_dn, b_dn, gate_in) || b_dn != nullptr) return false;

    const ggml_tensor* rn = unwrap_single_view(gate_in);
    if (!rn || rn->op != GGML_OP_RMS_NORM || !rn->src[0]) return false;
    const ggml_tensor* cat = unwrap_single_view(rn->src[0]);
    if (!cat || cat->op != GGML_OP_CONCAT || !cat->src[0] || !cat->src[1] ||
        op_param_i32(cat, 0) != 1) return false;
    if (unwrap_single_view(cat->src[0]) != unwrap_single_view(cur) ||
        unwrap_single_view(cat->src[1]) != unwrap_single_view(msg)) return false;

    out_cur = cur;
    out_msg = msg;
    out_ctrl.active = true;
    out_ctrl.ctrl_down = w_dn;
    out_ctrl.ctrl_gain = w_gn;
    out_ctrl.ctrl_forget = w_fg;
    out_ctrl.gate_rank = static_cast<uint32_t>(w_dn->ne[1]);
    out_ctrl.rms_eps = op_param_f32(rn, 0);
    return out_ctrl.gate_rank > 0;
}

// Match residual causal shortconv:
//   SCALE(ADD(cur, ssm_conv(CONCAT(VIEW(history), TRANSPOSE(cur)), w) [+ sum_lag dynamic]), out_scale)
bool match_residual_convolve_node(const ggml_tensor* out_node,
                                 const GdnRsNodeMaps& rs_maps,
                                 const ggml_tensor*& out_cur_in,
                                 const ggml_tensor*& out_dyn_in,
                                 MatchedResidualConv& out_conv,
                                 const ggml_tensor*& out_states_base,
                                 const ggml_tensor*& out_s_copy,
                                 uint32_t& out_n_seqs,
                                 uint32_t& out_n_seq_tokens,
                                 uint32_t& out_rs_head,
                                 int32_t& out_rs_zero,
                                 bool& out_rs_in_place) {
    out_conv = MatchedResidualConv{};
    out_cur_in = nullptr;
    out_dyn_in = nullptr;
    const ggml_tensor* sc = unwrap_single_view(out_node);
    if (!sc || sc->op != GGML_OP_SCALE || !sc->src[0] || op_param_f32(sc, 1) != 0.0f) return false;
    out_conv.out_scale = op_param_f32(sc, 0);

    const ggml_tensor* res_add = unwrap_single_view(sc->src[0]);
    if (!res_add || res_add->op != GGML_OP_ADD || !res_add->src[0] || !res_add->src[1]) return false;

    // Identify which branch of ADD(cur, conv_sum) is the conv_sum chain ending in SSM_CONV
    auto unwind_conv_sum = [&](const ggml_tensor* node,
                               const ggml_tensor*& ssm_conv_out,
                               const ggml_tensor*& dyn_mm_out,
                               uint32_t& dyn_lags) -> bool {
        ssm_conv_out = nullptr;
        dyn_mm_out = nullptr;
        dyn_lags = 0;
        const ggml_tensor* cur = unwrap_single_view(node);
        while (cur && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
            const ggml_tensor* term = unwrap_single_view(cur->src[1]);
            if (!term || term->op != GGML_OP_MUL || !term->src[0] || !term->src[1]) return false;
            const ggml_tensor* tap_v = term->src[1];
            const ggml_tensor* tap_base = strip_views(tap_v, /*strip_cont=*/false);
            if (!tap_base || tap_base->op != GGML_OP_MUL_MAT) return false;
            if (dyn_mm_out == nullptr) dyn_mm_out = tap_base;
            else if (dyn_mm_out != tap_base) return false;
            ++dyn_lags;
            cur = unwrap_single_view(cur->src[0]);
        }
        if (cur && cur->op == GGML_OP_SSM_CONV) {
            ssm_conv_out = cur;
            return true;
        }
        return false;
    };

    const ggml_tensor *ssm_conv = nullptr, *dyn_mm = nullptr;
    uint32_t dyn_lags = 0;
    if (unwind_conv_sum(res_add->src[1], ssm_conv, dyn_mm, dyn_lags)) {
        out_cur_in = res_add->src[0];
    } else if (unwind_conv_sum(res_add->src[0], ssm_conv, dyn_mm, dyn_lags)) {
        out_cur_in = res_add->src[1];
    } else {
        return false;
    }

    if (!ssm_conv->src[0] || !ssm_conv->src[1]) return false;
    const ggml_tensor* conv_w = ssm_conv->src[1];
    if (!is_leaf_weight(conv_w) || conv_w->type != GGML_TYPE_F32) return false;
    const uint32_t l_cache = static_cast<uint32_t>(conv_w->ne[0]);
    const uint32_t channels = static_cast<uint32_t>(conv_w->ne[1]);
    if (l_cache < 2u || l_cache > 8u || channels == 0) return false;
    if (dyn_mm != nullptr) {
        if (dyn_lags != l_cache) return false;
        const ggml_tensor *dw = nullptr, *db = nullptr, *dx = nullptr;
        if (!match_linear(dyn_mm, dw, db, dx) || db != nullptr) return false;
        if ((static_cast<uint32_t>(dw->ne[1]) % l_cache) != 0) return false;
        out_conv.dyn_proj_w = dw;
        out_conv.n_dyn_heads = static_cast<uint32_t>(dw->ne[1]) / l_cache;
        out_dyn_in = dx;
    }

    out_conv.conv_w = conv_w;
    out_conv.channels = channels;
    out_conv.conv_kernel = l_cache;

    const ggml_tensor* x_cat = unwrap_single_view(ssm_conv->src[0]);
    if (!x_cat || x_cat->op != GGML_OP_CONCAT || !x_cat->src[0] || !x_cat->src[1] ||
        op_param_i32(x_cat, 0) != 0) return false;
    if (strip_views(x_cat->src[1], /*strip_cont=*/false) != strip_views(out_cur_in, /*strip_cont=*/false)) {
        return false;
    }

    const ggml_tensor* past = x_cat->src[0];
    if (static_cast<uint32_t>(past->ne[0]) != l_cache - 1u) return false;
    out_n_seq_tokens = static_cast<uint32_t>(std::max<int64_t>(1, ssm_conv->ne[1]));
    out_n_seqs = static_cast<uint32_t>(std::max<int64_t>(1, ssm_conv->ne[2]));

    // Extract slice byte offset within one cell from past = VIEW(history, offset = ch_off * history->nb[1])
    out_conv.state_slice_bytes = (past->op == GGML_OP_VIEW) ? past->view_offs : 0u;

    const ggml_tensor* hist = past->src[0] ? past->src[0] : past->view_src;
    const ggml_tensor* cs_base = strip_views(hist, /*strip_cont=*/true);
    if (cs_base && cs_base->op == GGML_OP_GET_ROWS) {
        cs_base = strip_views(cs_base->src[0], /*strip_cont=*/false);
    }
    if (!cs_base || cs_base->op != GGML_OP_NONE) return false;
    out_states_base = cs_base;

    out_rs_head = 0;
    out_rs_zero = -1;
    out_rs_in_place = true;
    out_s_copy = nullptr;
    const size_t row_bytes = static_cast<size_t>(cs_base->nb[1]);
    if (row_bytes > 0) {
        auto it_cpy = rs_maps.cpy_dst_node.find(cs_base);
        if (it_cpy != rs_maps.cpy_dst_node.end() && it_cpy->second->src[1]) {
            out_rs_head = static_cast<uint32_t>(total_view_offset(it_cpy->second->src[1]) / row_bytes);
        } else if (strip_views(hist, /*strip_cont=*/false) == cs_base) {
            out_rs_head = static_cast<uint32_t>(total_view_offset(hist) / row_bytes);
        }
        auto it_fill = rs_maps.fill_node.find(cs_base);
        if (it_fill != rs_maps.fill_node.end() && it_fill->second->src[0] &&
            it_fill->second->src[0]->ne[0] > 0) {
            out_rs_zero = static_cast<int32_t>(total_view_offset(it_fill->second->src[0]) / row_bytes);
        }
        auto it_gr = rs_maps.get_rows_node.find(cs_base);
        if (it_gr != rs_maps.get_rows_node.end() && it_gr->second->src[1]) {
            const ggml_tensor* sc_t = it_gr->second->src[1];
            out_rs_in_place = (sc_t->ne[0] == 0);
            out_s_copy = strip_views(sc_t, /*strip_cont=*/false);
        }
    }
    return true;
}

// Match SiTU Sparse MoE FFN (merged gate_up_exps + optional per-expert .scale + SIGMOID router + exp_probs_b)
bool match_situ_moe_ffn(const ggml_tensor* moe_out,
                        const ggml_tensor* expected_inp,
                        MatchedLoopVisit& v) {
    // 1. Unwind sum over top_k views: ADD(...ADD(VIEW(weighted, 0), VIEW(weighted, 1))..., VIEW(weighted, k-1))
    const ggml_tensor* weighted = nullptr;
    uint32_t n_views = 0;
    const ggml_tensor* cur = unwrap_single_view(moe_out);
    if (cur && cur->op == GGML_OP_CONT && cur->src[0]) cur = cur->src[0];
    while (cur && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        const ggml_tensor* rhs = cur->src[1];
        if (rhs->op != GGML_OP_VIEW || !rhs->src[0]) return false;
        if (!weighted) weighted = rhs->src[0];
        else if (weighted != rhs->src[0]) return false;
        ++n_views;
        cur = cur->src[0];
    }
    if (!cur || cur->op != GGML_OP_VIEW || !cur->src[0]) return false;
    if (!weighted) weighted = cur->src[0];
    else if (weighted != cur->src[0]) return false;
    ++n_views;

    // 2. weighted = MUL(down_mm_id, weights)
    if (weighted->op != GGML_OP_MUL || !weighted->src[0] || !weighted->src[1]) return false;
    const ggml_tensor* down_node = weighted->src[0];
    const ggml_tensor* w_node = weighted->src[1];
    if (down_node->op != GGML_OP_MUL_MAT_ID && w_node->op == GGML_OP_MUL_MAT_ID) {
        std::swap(down_node, w_node);
    }
    if (!down_node || down_node->op != GGML_OP_MUL_MAT_ID ||
        !down_node->src[0] || !down_node->src[1] || !down_node->src[2]) return false;

    const ggml_tensor* down_w = down_node->src[0];
    if (!is_leaf_weight(down_w) || !is_quantized_mm_weight(down_w)) return false;
    v.ffn_down_exps = down_w;
    v.ffn_down_scale = down_node->src[3]; // Optional [n_experts] F32 weight scale
    v.ffn_exp_size = static_cast<uint32_t>(down_w->ne[0]);
    v.n_experts = static_cast<uint32_t>(down_w->ne[2]);
    v.top_k = n_views;
    if (v.top_k == 0 || v.n_experts == 0 || v.ffn_exp_size == 0) return false;

    const ggml_tensor* sel_experts = down_node->src[2];

    // 3. SiTU activation: MUL(MUL(SCALE(TANH(SCALE(gate, 1/beta)), beta), SIGMOID(gate)),
    //                         [SCALE(TANH(SCALE(up, 1/lb)), lb) | up])
    const ggml_tensor* situ_mul = unwrap_single_view(down_node->src[1]);
    if (!situ_mul || situ_mul->op != GGML_OP_MUL || !situ_mul->src[0] || !situ_mul->src[1]) return false;

    const ggml_tensor* act_mul = unwrap_single_view(situ_mul->src[0]);
    const ggml_tensor* up_branch = unwrap_single_view(situ_mul->src[1]);
    if (!act_mul || act_mul->op != GGML_OP_MUL || !act_mul->src[0] || !act_mul->src[1]) return false;

    const ggml_tensor *g_cap_in = nullptr, *g_sig_in = nullptr;
    float situ_beta = 0.0f;
    auto is_sig = [](const ggml_tensor* n, const ggml_tensor*& x) {
        if (n && n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SIGMOID && n->src[0]) {
            x = n->src[0];
            return true;
        }
        return false;
    };
    if (match_logit_softcap(act_mul->src[0], g_cap_in, situ_beta) && is_sig(act_mul->src[1], g_sig_in)) {
        // matched
    } else if (match_logit_softcap(act_mul->src[1], g_cap_in, situ_beta) && is_sig(act_mul->src[0], g_sig_in)) {
        // matched
    } else {
        return false;
    }
    if (unwrap_single_view(g_cap_in) != unwrap_single_view(g_sig_in)) return false;

    const ggml_tensor* up_in = up_branch;
    float situ_lb = 0.0f;
    if (match_logit_softcap(up_branch, up_in, situ_lb)) {
        v.situ_linear_beta = situ_lb;
    } else {
        v.situ_linear_beta = 0.0f;
    }
    v.situ_beta = situ_beta;

    // 4. Merged gate_up_exps: gate_view (offs=0) and up_view (offs=ffn_exp*4) of MUL_MAT_ID
    const ggml_tensor* gu_from_g = strip_views(g_sig_in, /*strip_cont=*/false);
    const ggml_tensor* gu_from_u = strip_views(up_in, /*strip_cont=*/false);
    if (!gu_from_g || gu_from_g != gu_from_u || gu_from_g->op != GGML_OP_MUL_MAT_ID) return false;
    if (!gu_from_g->src[0] || !gu_from_g->src[1] || gu_from_g->src[2] != sel_experts) return false;
    if (!is_leaf_weight(gu_from_g->src[0]) || !is_quantized_mm_weight(gu_from_g->src[0])) return false;
    if (static_cast<uint32_t>(gu_from_g->src[0]->ne[1]) != 2u * v.ffn_exp_size ||
        static_cast<uint32_t>(gu_from_g->src[0]->ne[2]) != v.n_experts) return false;
    if (unwrap_single_view(gu_from_g->src[1]) != unwrap_single_view(expected_inp)) return false;

    v.ffn_gate_up_exps = gu_from_g->src[0];
    v.ffn_gate_up_scale = gu_from_g->src[3]; // Optional [n_experts] F32 weight scale

    // 5. Router weights: optional SCALE(w_scale) -> DIV(w_raw, SCALE_BIAS(SUM_ROWS(w_raw), 1, eps))
    //    -> GET_ROWS(SIGMOID(MUL_MAT(gate_inp, expected_inp)), sel_experts)
    v.expert_weights_scale = 1.0f;
    v.expert_norm_eps = 1e-20f;
    const ggml_tensor* wn = unwrap_single_view(w_node);
    if (wn && wn->op == GGML_OP_SCALE && wn->src[0] && op_param_f32(wn, 1) == 0.0f) {
        v.expert_weights_scale = op_param_f32(wn, 0);
        wn = unwrap_single_view(wn->src[0]);
    }
    if (!wn || wn->op != GGML_OP_DIV || !wn->src[0] || !wn->src[1]) return false;
    const ggml_tensor* w_den = unwrap_single_view(wn->src[1]);
    if (w_den && w_den->op == GGML_OP_SCALE && w_den->src[0]) {
        v.expert_norm_eps = op_param_f32(w_den, 1);
    }
    const ggml_tensor* w_gr = unwrap_single_view(wn->src[0]);
    if (!w_gr || w_gr->op != GGML_OP_GET_ROWS || !w_gr->src[0] || w_gr->src[1] != sel_experts) return false;
    const ggml_tensor* probs = unwrap_single_view(w_gr->src[0]);
    if (!probs || probs->op != GGML_OP_UNARY || ggml_get_unary_op(probs) != GGML_UNARY_OP_SIGMOID ||
        !probs->src[0]) return false;

    const ggml_tensor *r_w = nullptr, *r_b = nullptr, *r_x = nullptr;
    if (!match_linear(probs->src[0], r_w, r_b, r_x) || r_b != nullptr) return false;
    if (unwrap_single_view(r_x) != unwrap_single_view(expected_inp)) return false;
    v.ffn_gate_inp = r_w;

    // Optional exp_probs_b on sel_experts = VIEW(ARGSORT(ADD(probs, exp_probs_b))) or TOP_K(...)
    v.ffn_exp_probs_b = nullptr;
    const ggml_tensor* sel_op = unwrap_single_view(sel_experts);
    if (sel_op && (sel_op->op == GGML_OP_ARGSORT || sel_op->op == GGML_OP_TOP_K) && sel_op->src[0]) {
        const ggml_tensor* sp = unwrap_single_view(sel_op->src[0]);
        if (sp && sp->op == GGML_OP_ADD && sp->src[0] && sp->src[1]) {
            if (is_leaf_weight(sp->src[1]) && sp->src[1]->type == GGML_TYPE_F32) {
                v.ffn_exp_probs_b = sp->src[1];
            } else if (is_leaf_weight(sp->src[0]) && sp->src[0]->type == GGML_TYPE_F32) {
                v.ffn_exp_probs_b = sp->src[0];
            }
        }
    }
    return true;
}

} // namespace

bool match_loop_transformer_graph(const ggml_cgraph* cgraph, MatchedLoopGraph& out, int max_node_idx) {
    out = MatchedLoopGraph{};
    const int total_nodes = cgraph ? ggml_graph_n_nodes(const_cast<ggml_cgraph*>(cgraph)) : 0;
    const int n_nodes = (max_node_idx >= 0 && max_node_idx < total_nodes) ? (max_node_idx + 1) : total_nodes;
    if (n_nodes < 32) return false;

    // 1. Index graph nodes, consumers, KV SET_ROWS, and recurrent state maps
    std::unordered_map<const ggml_tensor*, int> node_idx;
    std::unordered_map<const ggml_tensor*, std::vector<const ggml_tensor*>> consumers;
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> cache_set_rows;
    GdnRsNodeMaps rs_maps;
    std::vector<const ggml_tensor*> rel_fa_nodes;

    node_idx.reserve(static_cast<size_t>(n_nodes) * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
        node_idx[n] = i;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] != nullptr) consumers[n->src[s]].push_back(n);
        }
        if (n->op == GGML_OP_FLASH_ATTN_EXT &&
            n->src[4] != nullptr && n->src[6] != nullptr && n->src[7] != nullptr) {
            rel_fa_nodes.push_back(n);
        } else if (n->op == GGML_OP_SET_ROWS && n->src[2] != nullptr) {
            const ggml_tensor* dst_base = strip_views(n->src[2], /*strip_cont=*/false);
            if (dst_base && total_view_offset(n->src[2]) == 0) {
                cache_set_rows[dst_base] = n;
            }
        } else if (n->op == GGML_OP_FILL && n->src[0] != nullptr) {
            const ggml_tensor* dst_base = strip_views(n->src[0], /*strip_cont=*/false);
            if (dst_base && dst_base->op == GGML_OP_NONE) rs_maps.fill_node[dst_base] = n;
        } else if (n->op == GGML_OP_GET_ROWS && n->src[0] != nullptr && n->src[1] != nullptr) {
            const ggml_tensor* src_base = strip_views(n->src[0], /*strip_cont=*/false);
            if (src_base && src_base->op == GGML_OP_NONE) rs_maps.get_rows_node[src_base] = n;
        } else if (n->op == GGML_OP_CPY && n->src[0] != nullptr && n->src[1] != nullptr && n->src[1] != n) {
            const ggml_tensor* src_base = strip_views(n->src[0], /*strip_cont=*/false);
            const ggml_tensor* dst_base = strip_views(n->src[1], /*strip_cont=*/false);
            if (dst_base && dst_base->op == GGML_OP_NONE && src_base &&
                (src_base->op == GGML_OP_CONCAT || src_base->op == GGML_OP_VIEW)) {
                if (rs_maps.cpy_dst_node.find(dst_base) == rs_maps.cpy_dst_node.end()) {
                    rs_maps.cpy_dst_node[dst_base] = n;
                }
            }
        }
    }

    if (rel_fa_nodes.empty()) return false;

    // 2. Match each visit anchored by its indexed-relative-bias FLASH_ATTN_EXT node
    struct RawVisitMixes {
        const ggml_tensor* inp_tensor = nullptr;
        const ggml_tensor* out_tensor = nullptr;
        std::vector<const ggml_tensor*> loop_msg_states;
        std::vector<const ggml_tensor*> attn_res_states;
        std::vector<const ggml_tensor*> ffn_res_states;
    };
    const size_t n_visits = rel_fa_nodes.size();
    out.visits.resize(n_visits);
    std::vector<RawVisitMixes> raw_mixes(n_visits);

    auto find_single_consumer = [&](const ggml_tensor* t, ggml_op op) -> const ggml_tensor* {
        auto it = consumers.find(t);
        if (it == consumers.end()) return nullptr;
        for (const ggml_tensor* c : it->second) {
            if (c->op == op) return c;
        }
        return nullptr;
    };

    for (size_t vi = 0; vi < n_visits; ++vi) {
        const ggml_tensor* fa = rel_fa_nodes[vi];
        auto& v = out.visits[vi];
        auto& rm = raw_mixes[vi];

        v.attn_scale = op_param_f32(fa, 0);
        if (op_param_f32(fa, 1) != 0.0f || op_param_f32(fa, 2) != 0.0f) return false;
        v.kq_mask = fa->src[3];
        v.kv_rows = fa->src[5];
        v.bias_idxs = fa->src[7];
        v.k_cache_view = fa->src[1];
        if (!fa->src[0] || !fa->src[1] || !fa->src[2] || !v.kq_mask || !v.bias_idxs) return false;

        // Zero sink check (FILL(0.0f))
        const ggml_tensor* sink_fill = unwrap_single_view(fa->src[4]);
        if (!sink_fill || sink_fill->op != GGML_OP_FILL || op_param_f32(sink_fill, 0) != 0.0f) {
            return false;
        }

        v.head_dim = static_cast<uint32_t>(fa->src[0]->ne[0]);
        v.fa_n_tps = static_cast<uint32_t>(std::max<int64_t>(1, fa->src[0]->ne[1]));
        v.n_heads = static_cast<uint32_t>(fa->src[0]->ne[2]);
        v.fa_n_streams = static_cast<uint32_t>(std::max<int64_t>(1, fa->src[0]->ne[3]));
        v.n_kv_heads = static_cast<uint32_t>(fa->src[1]->ne[2]);
        if (v.head_dim == 0 || (v.head_dim % 16u) != 0 || v.n_heads == 0 || v.n_kv_heads == 0 ||
            (v.n_heads % v.n_kv_heads) != 0) return false;

        const uint32_t M_cur = v.fa_n_tps * v.fa_n_streams;
        if (vi == 0) out.M = M_cur;
        else if (out.M != M_cur) return false;

        // 2a. Relative bias: fa->src[6] = SUB(MUL_MAT(PAD(attn_rel_bias, 0, 1, 0, 0), Rcur), RESHAPE(MUL_MAT(sink_proj, inp0)))
        const ggml_tensor* bias_sub = unwrap_single_view(fa->src[6]);
        if (!bias_sub || bias_sub->op != GGML_OP_SUB || !bias_sub->src[0] || !bias_sub->src[1]) return false;
        const ggml_tensor* rb_mm = unwrap_single_view(bias_sub->src[0]);
        if (!rb_mm || rb_mm->op != GGML_OP_MUL_MAT || !rb_mm->src[0] || !rb_mm->src[1]) return false;
        const ggml_tensor* rb_pad = unwrap_single_view(rb_mm->src[0]);
        if (!rb_pad || rb_pad->op != GGML_OP_PAD || !rb_pad->src[0] || !is_leaf_weight(rb_pad->src[0])) return false;
        v.attn_rel_bias = rb_pad->src[0];
        v.n_rel = static_cast<uint32_t>(v.attn_rel_bias->ne[0]);
        v.rel_extent = static_cast<uint32_t>(v.attn_rel_bias->ne[1]);
        if (v.n_rel == 0 || (v.n_rel % 16u) != 0 || v.rel_extent == 0) return false;

        const ggml_tensor *sink_w = nullptr, *sink_b = nullptr, *inp0_normed = nullptr;
        if (!match_linear(unwrap_single_view(bias_sub->src[1]), sink_w, sink_b, inp0_normed) || sink_b != nullptr) {
            return false;
        }
        v.attn_sink_proj = sink_w;

        // 2b. Qcur & Rcur (with optional tau multiplier on full-attention layers)
        const ggml_tensor* q_cur = unwrap_single_view(fa->src[0]);
        const ggml_tensor* r_cur = unwrap_single_view(rb_mm->src[1]);
        if (!q_cur || !r_cur) return false;
        if (q_cur->op == GGML_OP_MUL && q_cur->src[0] && q_cur->src[1]) {
            const ggml_tensor* tau_cand = nullptr;
            const ggml_tensor* q_inner = nullptr;
            const ggml_tensor* pos_t = nullptr;
            float fl = 0.0f, al = 0.0f;
            if (match_log_tau_chain(q_cur->src[1], pos_t, fl, al)) {
                tau_cand = q_cur->src[1];
                q_inner = q_cur->src[0];
            } else if (match_log_tau_chain(q_cur->src[0], pos_t, fl, al)) {
                tau_cand = q_cur->src[0];
                q_inner = q_cur->src[1];
            }
            if (tau_cand) {
                v.has_tau = true;
                q_cur = q_inner;
                if (!out.inp_pos) {
                    out.inp_pos = pos_t;
                    out.log_scale_floor = fl;
                    out.log_scale_alpha = al;
                }
                // Rcur must also multiply by tau
                if (r_cur->op != GGML_OP_MUL || !r_cur->src[0] || !r_cur->src[1]) return false;
                if (r_cur->src[1] == tau_cand) r_cur = r_cur->src[0];
                else if (r_cur->src[0] == tau_cand) r_cur = r_cur->src[1];
                else return false;
            }
        }

        const ggml_tensor *q_mm_node = nullptr, *r_mm_node = nullptr;
        if (!match_l2_clip_node(q_cur, q_mm_node, v.attn_q_clip, v.qk_clip) || !v.attn_q_clip) return false;
        if (!match_l2_clip_node(r_cur, r_mm_node, v.attn_rel_clip, v.rel_clip) || !v.attn_rel_clip) return false;

        const ggml_tensor *wq_b = nullptr, *wq_x = nullptr, *wr_b = nullptr, *wr_x = nullptr;
        if (!match_linear(q_mm_node, v.wq, wq_b, wq_x) || wq_b != nullptr) return false;
        if (!match_linear(r_mm_node, v.attn_rel, wr_b, wr_x) || wr_b != nullptr) return false;
        if (unwrap_single_view(wq_x) != unwrap_single_view(inp0_normed) ||
            unwrap_single_view(wr_x) != unwrap_single_view(inp0_normed)) return false;

        const uint32_t H = static_cast<uint32_t>(v.wq->ne[0]);
        if (H == 0 || (H % 64u) != 0) return false;
        if (vi == 0) out.hidden_size = H;
        else if (out.hidden_size != H) return false;

        // 2c. K & V cache SET_ROWS -> clip/rms -> convolve -> wk/wv
        v.k_cache = strip_views(fa->src[1], /*strip_cont=*/false);
        v.v_cache = strip_views(fa->src[2], /*strip_cont=*/false);
        auto it_k = cache_set_rows.find(v.k_cache);
        auto it_v = cache_set_rows.find(v.v_cache);
        if (it_k == cache_set_rows.end() || it_v == cache_set_rows.end()) return false;
        v.k_idxs = it_k->second->src[1];
        v.v_idxs = it_v->second->src[1];

        const ggml_tensor *k_conv_out = nullptr, *k_clip_w = nullptr;
        float k_thresh = 0.0f;
        if (!match_l2_clip_node(it_k->second->src[0], k_conv_out, k_clip_w, k_thresh) || k_clip_w != nullptr) {
            return false;
        }
        const ggml_tensor* v_rn = unwrap_single_view(it_v->second->src[0]);
        if (!v_rn || v_rn->op != GGML_OP_RMS_NORM || !v_rn->src[0]) return false;
        v.v_norm_eps = op_param_f32(v_rn, 0);
        const ggml_tensor* v_conv_out = unwrap_single_view(v_rn->src[0]);

        const ggml_tensor *k_mm_node = nullptr, *k_dyn_in = nullptr;
        if (!match_residual_convolve_node(k_conv_out, rs_maps, k_mm_node, k_dyn_in, v.k_conv,
                                         v.conv_states_all, v.conv_s_copy,
                                         v.conv_n_seqs, v.conv_n_seq_tokens,
                                         v.conv_rs_head, v.conv_rs_zero, v.conv_rs_in_place)) {
            return false;
        }
        const ggml_tensor *v_mm_node = nullptr, *v_dyn_in = nullptr;
        const ggml_tensor *v_st_base = nullptr, *v_sc = nullptr;
        uint32_t v_ns = 0, v_nt = 0, v_rh = 0;
        int32_t v_rz = -1;
        bool v_rip = true;
        if (!match_residual_convolve_node(v_conv_out, rs_maps, v_mm_node, v_dyn_in, v.v_conv,
                                         v_st_base, v_sc, v_ns, v_nt, v_rh, v_rz, v_rip)) {
            return false;
        }
        if (v_st_base != v.conv_states_all) return false;

        const ggml_tensor *wk_b = nullptr, *inp1_normed = nullptr;
        const ggml_tensor *wv_b = nullptr, *inp2_normed = nullptr;
        if (!match_linear(k_mm_node, v.wk, wk_b, inp1_normed) || wk_b != nullptr) return false;
        if (!match_linear(v_mm_node, v.wv, wv_b, inp2_normed) || wv_b != nullptr) return false;
        if (k_dyn_in && unwrap_single_view(k_dyn_in) != unwrap_single_view(inp1_normed)) return false;
        if (v_dyn_in && unwrap_single_view(v_dyn_in) != unwrap_single_view(inp2_normed)) return false;

        // 2d. Pre-attention norms (3 branches: Q, K, V) + optional loop control + optional attn_res mix
        const ggml_tensor* inp_pre[3] = {nullptr, nullptr, nullptr};
        const ggml_tensor* inp_normed[3] = {inp0_normed, inp1_normed, inp2_normed};
        for (int j = 0; j < 3; ++j) {
            float eps_j = 1e-6f;
            if (!match_rmsnorm_mul(unwrap_single_view(inp_normed[j]), inp_pre[j], v.attn_norm_w[j], eps_j)) {
                return false;
            }
            if (j == 0) v.attn_norm_eps = eps_j;
        }
        v.is_swa = (v.attn_norm_w[0] == v.attn_norm_w[1] && v.attn_norm_w[0] == v.attn_norm_w[2]);

        const ggml_tensor* loop_msg_node = nullptr;
        const ggml_tensor* base_inp[3] = {inp_pre[0], inp_pre[1], inp_pre[2]};
        for (int j = 0; j < 3; ++j) {
            const ggml_tensor *ctrl_cur = nullptr, *ctrl_msg = nullptr;
            MatchedLoopControl mc;
            if (match_loop_control_node(inp_pre[j], ctrl_cur, ctrl_msg, mc)) {
                v.loop_ctrl[j] = mc;
                base_inp[j] = ctrl_cur;
                const ggml_tensor* mn = nullptr;
                uint32_t qidx = 0;
                if (!unwrap_mix_slice(ctrl_msg, mn, qidx) || qidx != static_cast<uint32_t>(j)) return false;
                if (!loop_msg_node) loop_msg_node = mn;
                else if (loop_msg_node != mn) return false;
            }
        }
        if (loop_msg_node) {
            if (!v.loop_ctrl[0].active || !v.loop_ctrl[1].active || !v.loop_ctrl[2].active) return false;
            if (!match_depth_mix_node(loop_msg_node, rm.loop_msg_states, v.loop_msg_mix.query,
                                      v.loop_msg_mix.rms_eps, v.loop_msg_mix.score_scale)) return false;
            v.loop_msg_mix.active = true;
            v.loop_msg_mix.n_queries = static_cast<uint32_t>(v.loop_msg_mix.query->ne[1]);
            if (v.loop_msg_mix.n_queries != 4u) return false;
        }

        // Check whether base_inp[0..2] come from attn_res mix or directly from inpSA (visit 0)
        const ggml_tensor* attn_mix_node = nullptr;
        uint32_t qidx0 = 0;
        if (unwrap_mix_slice(base_inp[0], attn_mix_node, qidx0) && qidx0 == 0u &&
            match_depth_mix_node(attn_mix_node, rm.attn_res_states, v.attn_res_mix.query,
                                 v.attn_res_mix.rms_eps, v.attn_res_mix.score_scale)) {
            v.attn_res_mix.active = true;
            v.attn_res_mix.n_queries = static_cast<uint32_t>(v.attn_res_mix.query->ne[1]);
            for (int j = 1; j < 3; ++j) {
                const ggml_tensor* mj = nullptr;
                uint32_t qj = 0;
                if (!unwrap_mix_slice(base_inp[j], mj, qj) || mj != attn_mix_node ||
                    qj != (v.is_swa ? 0u : static_cast<uint32_t>(j))) return false;
            }
            // Last state in attn_res mix is ALWAYS inpSA!
            rm.inp_tensor = rm.attn_res_states.back();
        } else {
            if (unwrap_single_view(base_inp[0]) != unwrap_single_view(base_inp[1]) ||
                unwrap_single_view(base_inp[0]) != unwrap_single_view(base_inp[2])) return false;
            rm.inp_tensor = unwrap_single_view(base_inp[0]);
        }

        // 2e. Forward from FA: [RESHAPE/CONT] -> MUL(fa_out, SIGMOID(MUL_MAT(wqkv_gate, inp0_normed)))
        //     -> MUL_MAT(wo) -> attn_post_conv -> [optional ADD(inpSA, attn_conv)]
        const ggml_tensor* fa_after = fa;
        while (true) {
            const ggml_tensor* nxt = find_single_consumer(fa_after, GGML_OP_RESHAPE);
            if (!nxt) nxt = find_single_consumer(fa_after, GGML_OP_PERMUTE);
            if (!nxt) nxt = find_single_consumer(fa_after, GGML_OP_CONT);
            if (!nxt) break;
            fa_after = nxt;
        }
        const ggml_tensor* gate_mul = find_single_consumer(fa_after, GGML_OP_MUL);
        if (!gate_mul || !gate_mul->src[0] || !gate_mul->src[1]) return false;
        const ggml_tensor* g_sig = (gate_mul->src[0] == fa_after) ? gate_mul->src[1] : gate_mul->src[0];
        if (!g_sig || g_sig->op != GGML_OP_UNARY || ggml_get_unary_op(g_sig) != GGML_UNARY_OP_SIGMOID ||
            !g_sig->src[0]) return false;
        const ggml_tensor *wg_b = nullptr, *wg_x = nullptr;
        if (!match_linear(g_sig->src[0], v.wqkv_gate, wg_b, wg_x) || wg_b != nullptr ||
            unwrap_single_view(wg_x) != unwrap_single_view(inp0_normed)) return false;

        const ggml_tensor* wo_mm = find_single_consumer(gate_mul, GGML_OP_MUL_MAT);
        if (!wo_mm || !wo_mm->src[0] || !is_leaf_weight(wo_mm->src[0])) return false;
        v.wo = wo_mm->src[0];

        // Find attn_post_conv: consumer of wo_mm that is ADD -> SCALE (matching convolve)
        const ggml_tensor* attn_conv_add = find_single_consumer(wo_mm, GGML_OP_ADD);
        const ggml_tensor* attn_conv_out = attn_conv_add ? find_single_consumer(attn_conv_add, GGML_OP_SCALE) : nullptr;
        if (!attn_conv_out) return false;
        const ggml_tensor *ac_in = nullptr, *ac_dyn = nullptr, *ac_st = nullptr, *ac_sc = nullptr;
        uint32_t ac_ns = 0, ac_nt = 0, ac_rh = 0;
        int32_t ac_rz = -1;
        bool ac_rip = true;
        if (!match_residual_convolve_node(attn_conv_out, rs_maps, ac_in, ac_dyn, v.attn_post_conv,
                                         ac_st, ac_sc, ac_ns, ac_nt, ac_rh, ac_rz, ac_rip)) return false;
        if (ac_in != wo_mm || ac_dyn != nullptr || ac_st != v.conv_states_all) return false;

        // Check for optional post-attention residual ADD(inpSA, attn_conv_out)
        const ggml_tensor* ffn_inp = attn_conv_out;
        v.attn_has_residual = false;
        if (auto it_c = consumers.find(attn_conv_out); it_c != consumers.end()) {
            for (const ggml_tensor* cn : it_c->second) {
                if (cn->op == GGML_OP_ADD &&
                    ((cn->src[0] == rm.inp_tensor && cn->src[1] == attn_conv_out) ||
                     (cn->src[1] == rm.inp_tensor && cn->src[0] == attn_conv_out))) {
                    ffn_inp = cn;
                    v.attn_has_residual = true;
                    break;
                }
            }
        }

        // 2f. Forward from ffn_inp to l_out = ADD(ffn_inp, ffn_post_conv)
        const ggml_tensor* l_out = nullptr;
        const ggml_tensor* ffn_conv_out = nullptr;
        if (auto it_c = consumers.find(ffn_inp); it_c != consumers.end()) {
            for (const ggml_tensor* cn : it_c->second) {
                if (cn->op == GGML_OP_ADD && cn->src[0] && cn->src[1]) {
                    const ggml_tensor* other = (cn->src[0] == ffn_inp) ? cn->src[1] : cn->src[0];
                    if (other->op == GGML_OP_SCALE) {
                        l_out = cn;
                        ffn_conv_out = other;
                        break;
                    }
                }
            }
        }
        if (!l_out || !ffn_conv_out) return false;

        const ggml_tensor *fc_in = nullptr, *fc_dyn = nullptr, *fc_st = nullptr, *fc_sc = nullptr;
        uint32_t fc_ns = 0, fc_nt = 0, fc_rh = 0;
        int32_t fc_rz = -1;
        bool fc_rip = true;
        if (!match_residual_convolve_node(ffn_conv_out, rs_maps, fc_in, fc_dyn, v.ffn_post_conv,
                                         fc_st, fc_sc, fc_ns, fc_nt, fc_rh, fc_rz, fc_rip)) return false;
        if (fc_dyn != nullptr || fc_st != v.conv_states_all) return false;

        // Trace back from fc_in (MoE output) -> ffn_norm -> [optional loop_ctrl[3]] -> ffn_res_mix
        // First find ffn_normed by tracing fc_in -> weighted -> down -> gate_up -> ffn_normed!
        const ggml_tensor* ffn_normed = nullptr;
        {
            // Peek down_node->src[1] -> situ -> gate_up -> src[1]
            const ggml_tensor* c0 = unwrap_single_view(fc_in);
            if (c0 && c0->op == GGML_OP_CONT && c0->src[0]) c0 = c0->src[0];
            while (c0 && c0->op == GGML_OP_ADD && c0->src[0]) c0 = c0->src[0];
            if (!c0 || c0->op != GGML_OP_VIEW || !c0->src[0]) return false;
            const ggml_tensor* wm = c0->src[0];
            if (wm->op != GGML_OP_MUL || !wm->src[0] || !wm->src[1]) return false;
            const ggml_tensor* dn = (wm->src[0]->op == GGML_OP_MUL_MAT_ID) ? wm->src[0] : wm->src[1];
            if (!dn || dn->op != GGML_OP_MUL_MAT_ID || !dn->src[1]) return false;
            const ggml_tensor* smul = unwrap_single_view(dn->src[1]);
            if (!smul || smul->op != GGML_OP_MUL || !smul->src[0]) return false;
            const ggml_tensor* amul = unwrap_single_view(smul->src[0]);
            if (!amul || amul->op != GGML_OP_MUL || !amul->src[1]) return false;
            const ggml_tensor* sig_cand = (amul->src[1]->op == GGML_OP_UNARY &&
                                           ggml_get_unary_op(amul->src[1]) == GGML_UNARY_OP_SIGMOID)
                                              ? amul->src[1]
                                              : amul->src[0];
            if (!sig_cand || !sig_cand->src[0]) return false;
            const ggml_tensor* gu = strip_views(sig_cand->src[0], /*strip_cont=*/false);
            if (!gu || gu->op != GGML_OP_MUL_MAT_ID || !gu->src[1]) return false;
            ffn_normed = unwrap_single_view(gu->src[1]);
        }
        if (!ffn_normed || !match_situ_moe_ffn(fc_in, ffn_normed, v)) return false;

        const ggml_tensor* ffn_pre = nullptr;
        if (!match_rmsnorm_mul(ffn_normed, ffn_pre, v.ffn_norm_w, v.ffn_norm_eps)) return false;

        const ggml_tensor* ffn_mix_in = ffn_pre;
        {
            const ggml_tensor *cc = nullptr, *cm = nullptr;
            MatchedLoopControl mc;
            if (match_loop_control_node(ffn_pre, cc, cm, mc)) {
                if (!loop_msg_node) return false;
                const ggml_tensor* mn = nullptr;
                uint32_t qidx = 0;
                if (!unwrap_mix_slice(cm, mn, qidx) || mn != loop_msg_node || qidx != 3u) return false;
                v.loop_ctrl[3] = mc;
                ffn_mix_in = cc;
            } else if (loop_msg_node) {
                return false;
            }
        }

        const ggml_tensor* ffn_mix_node = nullptr;
        uint32_t ffn_qidx = 0;
        if (!unwrap_mix_slice(ffn_mix_in, ffn_mix_node, ffn_qidx) || ffn_qidx != 0u ||
            !match_depth_mix_node(ffn_mix_node, rm.ffn_res_states, v.ffn_res_mix.query,
                                  v.ffn_res_mix.rms_eps, v.ffn_res_mix.score_scale)) return false;
        v.ffn_res_mix.active = true;
        v.ffn_res_mix.n_queries = static_cast<uint32_t>(v.ffn_res_mix.query->ne[1]);
        if (v.ffn_res_mix.n_queries != 1u || rm.ffn_res_states.back() != ffn_inp) return false;
        // Remove trailing ffn_inp from ffn_res_states (executor supplies ffn_inp explicitly!)
        rm.ffn_res_states.pop_back();

        v.layer_out = l_out;
        rm.out_tensor = l_out;
    }

    // 3. Match input prologue (visit 0 inp_tensor): optional tok_norm -> optional GET_ROWS(tok_embd, ids)
    const ggml_tensor* init_hidden = raw_mixes[0].inp_tensor;
    if (!init_hidden) return false;
    {
        const ggml_tensor* cur_in = init_hidden;
        const ggml_tensor *tn_x = nullptr, *tn_w = nullptr;
        float tn_eps = 1e-6f;
        if (match_rmsnorm_mul(cur_in, tn_x, tn_w, tn_eps)) {
            out.tok_norm_w = tn_w;
            out.tok_norm_eps = tn_eps;
            cur_in = unwrap_single_view(tn_x);
        }
        if (cur_in && cur_in->op == GGML_OP_GET_ROWS && cur_in->src[0] && cur_in->src[1] &&
            is_leaf_weight(cur_in->src[0]) && cur_in->src[1]->type == GGML_TYPE_I32) {
            out.has_fused_get_rows = true;
            out.tok_embd_weight = cur_in->src[0];
            out.tok_embd_ids = cur_in->src[1];
            out.input_embd = cur_in;
        } else {
            out.input_embd = cur_in;
        }
    }

    // 4. Match output head from last visit output (or backwards from last lm_head / vocab crop)
    const ggml_tensor* last_out = raw_mixes.back().out_tensor;
    // Locate output_res_mix -> output_norm -> [optional GET_ROWS(inp_out_ids)] -> lm_head -> [softcap] -> [vocab crop]
    const ggml_tensor* out_mix_node = nullptr;
    std::vector<const ggml_tensor*> out_res_states;
    {
        // Find RMS_NORM consumer of last_out, then trace up to MUL_MAT(scores, CONT(TRANSPOSE(states)))
        const ggml_tensor* rn_last = find_single_consumer(unwrap_single_view(last_out), GGML_OP_RMS_NORM);
        if (!rn_last) {
            // May go through RESHAPE first
            if (auto it = consumers.find(last_out); it != consumers.end()) {
                for (const ggml_tensor* cn : it->second) {
                    if (cn->op == GGML_OP_RESHAPE) {
                        rn_last = find_single_consumer(cn, GGML_OP_RMS_NORM);
                        if (rn_last) break;
                    }
                }
            }
        }
        // Scan forward after last_out for the final depth mix -> output_norm -> lm_head
        const int last_v_idx = node_idx.count(last_out) ? node_idx[last_out] : 0;
        for (int i = last_v_idx + 1; i < n_nodes; ++i) {
            const ggml_tensor* nd = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
            const ggml_tensor *on_x = nullptr, *on_w = nullptr;
            float on_eps = 1e-6f;
            if (match_rmsnorm_mul(nd, on_x, on_w, on_eps)) {
                const ggml_tensor* mx = nullptr;
                uint32_t qidx = 0;
                std::vector<const ggml_tensor*> st;
                const ggml_tensor* q = nullptr;
                float meps = 1e-6f, msc = 0.0f;
                if (unwrap_mix_slice(on_x, mx, qidx) && qidx == 0u &&
                    match_depth_mix_node(mx, st, q, meps, msc) && !st.empty() && st.back() == last_out) {
                    out_mix_node = mx;
                    out_res_states = std::move(st);
                    out.output_res_mix.active = true;
                    out.output_res_mix.query = q;
                    out.output_res_mix.n_queries = static_cast<uint32_t>(q->ne[1]);
                    out.output_res_mix.rms_eps = meps;
                    out.output_res_mix.score_scale = msc;
                    out.output_norm_w = on_w;
                    out.output_norm_eps = on_eps;
                    out.output_norm_tensor = nd;
                    break;
                }
            }
        }
    }
    if (!out_mix_node || !out.output_norm_tensor) return false;

    const ggml_tensor* head_in = out.output_norm_tensor;
    if (const ggml_tensor* gr = find_single_consumer(head_in, GGML_OP_GET_ROWS);
        gr && gr->src[0] == head_in && gr->src[1] && gr->src[1]->type == GGML_TYPE_I32) {
        out.inp_out_ids = gr->src[1];
        out.output_norm_tensor = gr;
        head_in = gr;
        out.n_outputs = static_cast<uint32_t>(gr->ne[1]);
    } else {
        out.n_outputs = out.M;
    }

    const ggml_tensor* lm_mm = find_single_consumer(head_in, GGML_OP_MUL_MAT);
    if (!lm_mm || !lm_mm->src[0] || !is_leaf_weight(lm_mm->src[0]) ||
        !is_supported_mm_weight_type(lm_mm->src[0]->type)) {
        return false;
    }
    out.lm_head_w = lm_mm->src[0];
    out.vocab_padded = static_cast<uint32_t>(out.lm_head_w->ne[1]);
    out.vocab_unpadded = out.vocab_padded;

    const ggml_tensor* logit_cur = lm_mm;
    // Optional final logit softcapping: SCALE(TANH(SCALE(lm_mm, 1/c)), c)
    if (const ggml_tensor* sc1 = find_single_consumer(logit_cur, GGML_OP_SCALE)) {
        if (const ggml_tensor* th = find_single_consumer(sc1, GGML_OP_UNARY);
            th && ggml_get_unary_op(th) == GGML_UNARY_OP_TANH) {
            if (const ggml_tensor* sc2 = find_single_consumer(th, GGML_OP_SCALE)) {
                const ggml_tensor* chk = nullptr;
                float cap = 0.0f;
                if (match_logit_softcap(sc2, chk, cap) && chk == lm_mm) {
                    out.logit_softcap = cap;
                    logit_cur = sc2;
                }
            }
        }
    }
    // Optional unpadded vocab crop: CONT(VIEW(logit_cur, ne0=vocab_unpadded, offset=0))
    if (const ggml_tensor* vw = find_single_consumer(logit_cur, GGML_OP_VIEW);
        vw && vw->view_offs == 0 && vw->ne[0] < out.vocab_padded && vw->ne[1] == out.n_outputs) {
        if (const ggml_tensor* ct = find_single_consumer(vw, GGML_OP_CONT)) {
            out.vocab_unpadded = static_cast<uint32_t>(vw->ne[0]);
            logit_cur = ct;
        }
    }
    out.logits_tensor = logit_cur;
    if (!node_idx.count(logit_cur)) return false;
    out.last_node_idx = node_idx[logit_cur];

    // 5. Pure-DAG Liveness Analysis -> Recycled Physical Slot Allocation (O(live_blocks) memory!)
    // Map every producer tensor (init_hidden + visit[v].out_tensor) -> producer visit index (-1 .. n_visits-1)
    std::unordered_map<const ggml_tensor*, int> producer_of;
    producer_of[init_hidden] = -1;
    for (size_t vi = 0; vi < n_visits; ++vi) {
        producer_of[raw_mixes[vi].out_tensor] = static_cast<int>(vi);
    }

    // Compute last-use visit index for each producer (-1 -> idx 0, visit v -> idx v+1)
    std::vector<int> last_use(n_visits + 1, -2);
    auto record_use = [&](const ggml_tensor* t, int use_visit) -> bool {
        auto it = producer_of.find(t);
        if (it == producer_of.end()) return false;
        const int pid = it->second + 1;
        last_use[pid] = std::max(last_use[pid], use_visit);
        return true;
    };
    for (size_t vi = 0; vi < n_visits; ++vi) {
        const int iv = static_cast<int>(vi);
        if (!record_use(raw_mixes[vi].inp_tensor, iv)) return false;
        for (const ggml_tensor* t : raw_mixes[vi].loop_msg_states) {
            if (!record_use(t, iv)) return false;
        }
        for (const ggml_tensor* t : raw_mixes[vi].attn_res_states) {
            if (!record_use(t, iv)) return false;
        }
        for (const ggml_tensor* t : raw_mixes[vi].ffn_res_states) {
            if (!record_use(t, iv)) return false;
        }
    }
    for (const ggml_tensor* t : out_res_states) {
        if (!record_use(t, static_cast<int>(n_visits))) return false;
    }

    std::vector<int32_t> slot_of(n_visits + 1, -1);
    std::vector<int> slot_owner; // producer index currently occupying each slot, or -1 if free
    auto alloc_slot = [&](int prod_idx) -> int32_t {
        for (size_t s = 0; s < slot_owner.size(); ++s) {
            if (slot_owner[s] < 0) {
                slot_owner[s] = prod_idx;
                return static_cast<int32_t>(s);
            }
        }
        slot_owner.push_back(prod_idx);
        return static_cast<int32_t>(slot_owner.size() - 1u);
    };
    slot_of[0] = alloc_slot(0); // Slot 0 = initial hidden state

    for (size_t vi = 0; vi < n_visits; ++vi) {
        const int iv = static_cast<int>(vi);
        // Free slots whose current owner's last use was strictly BEFORE this visit
        for (size_t s = 0; s < slot_owner.size(); ++s) {
            const int p = slot_owner[s];
            if (p >= 0 && last_use[p] < iv) {
                slot_owner[s] = -1;
            }
        }
        auto resolve = [&](const ggml_tensor* t) -> int32_t {
            return slot_of[producer_of.at(t) + 1];
        };
        auto& v = out.visits[vi];
        v.inp_slot = resolve(raw_mixes[vi].inp_tensor);
        for (const ggml_tensor* t : raw_mixes[vi].loop_msg_states) {
            v.loop_msg_mix.state_slots.push_back(resolve(t));
        }
        for (const ggml_tensor* t : raw_mixes[vi].attn_res_states) {
            v.attn_res_mix.state_slots.push_back(resolve(t));
        }
        for (const ggml_tensor* t : raw_mixes[vi].ffn_res_states) {
            v.ffn_res_mix.state_slots.push_back(resolve(t));
        }
        // Allocate out_slot (guaranteed distinct from all live inputs at iv!)
        slot_of[iv + 1] = alloc_slot(iv + 1);
        v.out_slot = slot_of[iv + 1];
    }
    for (const ggml_tensor* t : out_res_states) {
        out.output_res_mix.state_slots.push_back(slot_of[producer_of.at(t) + 1]);
    }
    out.n_slots = static_cast<uint32_t>(slot_owner.size());

    // 6. Compute structural hash
    uint64_t h = 0x4c4f4f505452414eULL;
    hash_combine(h, (static_cast<uint64_t>(out.hidden_size) << 32) | out.M);
    hash_combine(h, (static_cast<uint64_t>(out.n_outputs) << 32) | out.n_slots);
    hash_combine(h, (static_cast<uint64_t>(out.vocab_padded) << 32) | out.vocab_unpadded);
    hash_combine(h, static_cast<uint64_t>(out.visits.size()));
    hash_combine(h, reinterpret_cast<uintptr_t>(out.tok_norm_w));
    hash_combine(h, reinterpret_cast<uintptr_t>(out.output_norm_w));
    hash_combine(h, reinterpret_cast<uintptr_t>(out.lm_head_w));
    for (const auto& v : out.visits) {
        hash_combine(h, reinterpret_cast<uintptr_t>(v.wq));
        hash_combine(h, reinterpret_cast<uintptr_t>(v.k_cache));
        hash_combine(h, reinterpret_cast<uintptr_t>(v.conv_states_all));
        hash_combine(h, reinterpret_cast<uintptr_t>(v.ffn_gate_up_exps));
        hash_combine(h, (static_cast<uint64_t>(v.inp_slot) << 16) |
                        (static_cast<uint64_t>(v.out_slot) << 8) |
                        (v.is_swa ? 1u : 0u) | (v.has_tau ? 2u : 0u) | (v.attn_has_residual ? 4u : 0u));
        hash_combine(h, static_cast<uint64_t>(v.loop_msg_mix.state_slots.size()));
    }
    out.structural_hash = h;
    return true;
}

} // namespace cv84x6
