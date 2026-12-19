#include "cv84x6/ggml_graph_plan.hpp"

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
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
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
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
            return true;
        default:
            return false;
    }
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

// Match SwiGLU FFN ending at `ffn_out`:
//   down = MUL_MAT(w_down, GLU(gate, up, SWIGLU)) or MUL_MAT(w_down, MUL(SILU(gate), up))
bool match_swiglu_ffn(const ggml_tensor* ffn_out,
                      const ggml_tensor* expected_inp,
                      const ggml_tensor*& out_w_up,
                      const ggml_tensor*& out_w_gate,
                      const ggml_tensor*& out_w_down,
                      uint32_t& out_ffn_size) {
    const ggml_tensor* w_down = nullptr;
    const ggml_tensor* b_down = nullptr;
    const ggml_tensor* down_in = nullptr;
    if (!match_linear(ffn_out, w_down, b_down, down_in)) return false;
    if (b_down != nullptr) return false; // FFN down bias not fused yet

    const ggml_tensor* act = unwrap_single_view(down_in);
    if (!act) return false;

    const ggml_tensor* gate_node = nullptr;
    const ggml_tensor* up_node = nullptr;
    if (act->op == GGML_OP_GLU && ggml_get_glu_op(act) == GGML_GLU_OP_SWIGLU &&
        act->src[0] && act->src[1]) {
        int32_t swapped = op_param_i32(act, 1);
        gate_node = swapped ? act->src[1] : act->src[0];
        up_node = swapped ? act->src[0] : act->src[1];
    } else if (act->op == GGML_OP_MUL && act->src[0] && act->src[1]) {
        if (act->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(act->src[0]) == GGML_UNARY_OP_SILU) {
            gate_node = act->src[0]->src[0];
            up_node = act->src[1];
        } else if (act->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(act->src[1]) == GGML_UNARY_OP_SILU) {
            gate_node = act->src[1]->src[0];
            up_node = act->src[0];
        } else {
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
    if (!is_quantized_mm_weight(w_gate) || !is_quantized_mm_weight(w_up) || !is_quantized_mm_weight(w_down)) {
        return false;
    }
    if (w_gate->ne[1] != w_up->ne[1] || w_down->ne[0] != w_gate->ne[1]) return false;

    out_w_up = w_up;
    out_w_gate = w_gate;
    out_w_down = w_down;
    out_ffn_size = static_cast<uint32_t>(w_gate->ne[1]);
    return true;
}

// Match Full Attention branch ending at `attn_out` (before Residual Add 1)
bool match_full_attention_branch(const ggml_tensor* attn_out,
                                 const ggml_tensor* norm_inp,
                                 const std::unordered_map<const ggml_tensor*, const ggml_tensor*>& cache_set_rows,
                                 MatchedLlmLayer& layer,
                                 const ggml_tensor*& out_crop_ids) {
    // 1. Optional crop at very end (after wo) in llama/qwen2/qwen3 last layer
    const ggml_tensor* cur = unwrap_optional_crop(attn_out, out_crop_ids);

    // 2. O-proj: MUL_MAT(wo, pre_o) (+ optional wo_b)
    const ggml_tensor *wo = nullptr, *wo_b = nullptr, *pre_o = nullptr;
    if (!match_linear(cur, wo, wo_b, pre_o)) return false;
    if (!is_quantized_mm_weight(wo)) return false;
    layer.wo = wo;
    layer.wo_b = wo_b;

    // 3. Optional Qwen3.5 Attention Output Gate: MUL(fa_out, SIGMOID(gate))
    const ggml_tensor* fa_reshaped = unwrap_single_view(pre_o);
    const ggml_tensor* gate_view_src = nullptr;
    if (fa_reshaped && fa_reshaped->op == GGML_OP_MUL && fa_reshaped->src[0] && fa_reshaped->src[1]) {
        const ggml_tensor* sig = nullptr;
        const ggml_tensor* other = nullptr;
        if (fa_reshaped->src[0]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(fa_reshaped->src[0]) == GGML_UNARY_OP_SIGMOID) {
            sig = fa_reshaped->src[0];
            other = fa_reshaped->src[1];
        } else if (fa_reshaped->src[1]->op == GGML_OP_UNARY &&
                   ggml_get_unary_op(fa_reshaped->src[1]) == GGML_UNARY_OP_SIGMOID) {
            sig = fa_reshaped->src[1];
            other = fa_reshaped->src[0];
        }
        if (sig && other) {
            layer.attn_output_gate = true;
            const ggml_tensor* crop_a = nullptr;
            const ggml_tensor* crop_b = nullptr;
            fa_reshaped = unwrap_single_view(unwrap_optional_crop(other, crop_a));
            const ggml_tensor* g_raw = unwrap_optional_crop(sig->src[0], crop_b);
            if (crop_a && !out_crop_ids) out_crop_ids = crop_a;
            gate_view_src = strip_views(g_raw, /*strip_cont=*/true);
        }
    }

    // 4. Must reach GGML_OP_FLASH_ATTN_EXT
    if (!fa_reshaped || fa_reshaped->op != GGML_OP_FLASH_ATTN_EXT) return false;
    // Reject unsupported FA extensions (sinks, alibi bias, softcap); src[5] = optional kv_rows IS supported!
    if (fa_reshaped->src[4] != nullptr) return false;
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

    // 5. Trace Q: permute -> view -> ROPE -> [optional Q-Norm] -> [optional QG view] -> MUL_MAT(wq, norm_inp)
    const ggml_tensor* q_cur = unwrap_single_view(fa_reshaped->src[0]);
    if (!q_cur || q_cur->op != GGML_OP_ROPE) return false;
    parse_rope_params(q_cur, layer.rope);
    // Reject unsupported RoPE features (non-zero n_offs)
    if (op_param_i32(q_cur, 15) != 0) return false;

    const ggml_tensor* q_pre_rope = q_cur->src[0];
    if (!q_pre_rope) return false;
    layer.head_dim = static_cast<uint32_t>(q_pre_rope->ne[0]);
    layer.n_heads = static_cast<uint32_t>(q_pre_rope->ne[1]);

    // Optional Q-Norm
    const ggml_tensor* q_norm_in = nullptr;
    const ggml_tensor* q_norm_w = nullptr;
    float q_norm_eps = 1e-6f;
    if (match_rmsnorm_mul(unwrap_single_view(q_pre_rope), q_norm_in, q_norm_w, q_norm_eps)) {
        layer.q_norm_w = q_norm_w;
        layer.qk_norm_eps = q_norm_eps;
        q_pre_rope = q_norm_in;
    }

    const ggml_tensor* q_proj_node = strip_views(q_pre_rope, /*strip_cont=*/true);
    if (layer.attn_output_gate && gate_view_src != q_proj_node) {
        return false; // Gate must come from the same QG projection!
    }

    const ggml_tensor *wq = nullptr, *wq_b = nullptr, *x_q = nullptr;
    if (!match_linear(q_proj_node, wq, wq_b, x_q)) return false;
    if (!is_quantized_mm_weight(wq)) return false;
    if (unwrap_single_view(x_q) != unwrap_single_view(norm_inp)) return false;

    // 6. Trace K_cache & V_cache via cache_set_rows map
    const ggml_tensor* k_cache_base = strip_views(fa_reshaped->src[1], /*strip_cont=*/false);
    const ggml_tensor* v_cache_base = strip_views(fa_reshaped->src[2], /*strip_cont=*/false);
    if (!k_cache_base || !v_cache_base) return false;
    auto it_k = cache_set_rows.find(k_cache_base);
    auto it_v = cache_set_rows.find(v_cache_base);
    if (it_k == cache_set_rows.end() || it_v == cache_set_rows.end()) return false;

    const ggml_tensor* set_k = it_k->second; // GGML_OP_SET_ROWS(dst=k_cache, src=k_rot, idxs=k_idxs)
    const ggml_tensor* set_v = it_v->second; // GGML_OP_SET_ROWS(dst=v_cache, src=v_cur, idxs=v_idxs)
    layer.k_cache = k_cache_base;
    layer.v_cache = v_cache_base;
    layer.k_idxs = set_k->src[1];
    layer.v_idxs = set_v->src[1];

    // Trace K: set_k->src[0] -> view -> ROPE -> [optional K-Norm] -> MUL_MAT(wk, norm_inp)
    const ggml_tensor* k_rot = unwrap_single_view(set_k->src[0]);
    if (!k_rot || k_rot->op != GGML_OP_ROPE) return false;
    const ggml_tensor* k_pre_rope = k_rot->src[0];
    if (!k_pre_rope) return false;
    if (static_cast<uint32_t>(k_pre_rope->ne[0]) != layer.head_dim) return false;
    layer.n_kv_heads = static_cast<uint32_t>(k_pre_rope->ne[1]);

    const ggml_tensor* k_norm_in = nullptr;
    const ggml_tensor* k_norm_w = nullptr;
    float k_norm_eps = 1e-6f;
    if (match_rmsnorm_mul(unwrap_single_view(k_pre_rope), k_norm_in, k_norm_w, k_norm_eps)) {
        layer.k_norm_w = k_norm_w;
        k_pre_rope = k_norm_in;
    }
    if ((layer.q_norm_w != nullptr) != (layer.k_norm_w != nullptr)) return false;

    const ggml_tensor* k_proj_node = strip_views(k_pre_rope, /*strip_cont=*/true);
    const ggml_tensor* v_proj_node = strip_views(set_v->src[0], /*strip_cont=*/true);

    const ggml_tensor *wk = nullptr, *wk_b = nullptr, *x_k = nullptr;
    const ggml_tensor *wv = nullptr, *wv_b = nullptr, *x_v = nullptr;
    if (!match_linear(k_proj_node, wk, wk_b, x_k)) return false;
    if (!match_linear(v_proj_node, wv, wv_b, x_v)) return false;
    if (!is_quantized_mm_weight(wk) || !is_quantized_mm_weight(wv)) return false;
    if (unwrap_single_view(x_k) != unwrap_single_view(norm_inp)) return false;
    if (unwrap_single_view(x_v) != unwrap_single_view(norm_inp)) return false;

    // Check fused QKV vs separate Q/K/V
    if (wq == wk && wk == wv) {
        // Fused QKV weight (not split yet)
        return false;
    }
    layer.wq = wq;
    layer.wq_b = wq_b;
    layer.wk = wk;
    layer.wk_b = wk_b;
    layer.wv = wv;
    layer.wv_b = wv_b;

    // Validate dimensions against CV84X6 kernel constraints
    if (layer.head_dim == 0 || (layer.head_dim % 32u) != 0) return false;
    if (layer.n_kv_heads == 0 || layer.n_heads == 0 || (layer.n_heads % layer.n_kv_heads) != 0) return false;
    const uint32_t R = (layer.rope.n_dims > 0) ? static_cast<uint32_t>(layer.rope.n_dims) : layer.head_dim;
    if (R == 0 || R > layer.head_dim || (R % 16u) != 0) return false;
    // Check Q projection output dim matches expected
    const uint32_t expect_q_out = layer.n_heads * layer.head_dim * (layer.attn_output_gate ? 2u : 1u);
    if (static_cast<uint32_t>(wq->ne[1]) != expect_q_out) return false;
    if (static_cast<uint32_t>(wk->ne[1]) != layer.n_kv_heads * layer.head_dim) return false;
    if (static_cast<uint32_t>(wv->ne[1]) != layer.n_kv_heads * layer.head_dim) return false;

    return true;
}

struct GdnRsNodeMaps {
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> fill_node;
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> get_rows_node;
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> cpy_dst_node;
};

// Match GDN (Gated DeltaNet) Linear Attention branch ending at `attn_out` (before Residual Add 1)
bool match_gdn_attention_branch(const ggml_tensor* attn_out,
                                const ggml_tensor* norm_inp,
                                const GdnRsNodeMaps& rs_maps,
                                MatchedLlmLayer& layer,
                                const ggml_tensor*& out_crop_ids) {
    const ggml_tensor* cur = unwrap_optional_crop(attn_out, out_crop_ids);

    // 1. ssm_out projection: MUL_MAT(ssm_out, final_output)
    const ggml_tensor *wout = nullptr, *bout = nullptr, *out_in = nullptr;
    if (!match_linear(cur, wout, bout, out_in)) return false;
    if (bout != nullptr || !is_quantized_mm_weight(wout)) return false;
    layer.gdn_wout = wout;

    // 2. Gated RMSNorm: MUL(MUL(RMS_NORM(gdn_out), ssm_norm), SILU(z_2d))
    const ggml_tensor* gated_mul = unwrap_single_view(out_in);
    if (!gated_mul || gated_mul->op != GGML_OP_MUL || !gated_mul->src[0] || !gated_mul->src[1]) {
        return false;
    }
    const ggml_tensor* silu_z = nullptr;
    const ggml_tensor* norm_o = nullptr;
    if (gated_mul->src[0]->op == GGML_OP_UNARY &&
        ggml_get_unary_op(gated_mul->src[0]) == GGML_UNARY_OP_SILU) {
        silu_z = gated_mul->src[0];
        norm_o = gated_mul->src[1];
    } else if (gated_mul->src[1]->op == GGML_OP_UNARY &&
               ggml_get_unary_op(gated_mul->src[1]) == GGML_UNARY_OP_SILU) {
        silu_z = gated_mul->src[1];
        norm_o = gated_mul->src[0];
    } else {
        return false;
    }

    const ggml_tensor* gdn_o_view = nullptr;
    const ggml_tensor* ssm_norm_w = nullptr;
    float ssm_norm_eps = 1e-6f;
    if (!match_rmsnorm_mul(norm_o, gdn_o_view, ssm_norm_w, ssm_norm_eps)) return false;
    layer.gdn_ssm_norm = ssm_norm_w;
    layer.gdn_norm_eps = ssm_norm_eps;

    // 3. z projection: silu_z->src[0] -> view -> MUL_MAT(wqkv_gate, norm_inp)
    const ggml_tensor *wz = nullptr, *bz = nullptr, *xz = nullptr;
    if (!match_linear(strip_views(silu_z->src[0], /*strip_cont=*/true), wz, bz, xz)) return false;
    if (bz != nullptr || !is_quantized_mm_weight(wz)) return false;
    if (unwrap_single_view(xz) != unwrap_single_view(norm_inp)) return false;
    layer.gdn_wz = wz;

    // 4. GATED_DELTA_NET node
    const ggml_tensor* gdn = unwrap_single_view(gdn_o_view);
    if (!gdn || gdn->op != GGML_OP_GATED_DELTA_NET) return false;
    // Only non-replay (n_pend == 0) is supported on NPU
    if (op_param_i32(gdn, 1) != 0) return false;

    const ggml_tensor* q_l2 = gdn->src[0];
    const ggml_tensor* v_conv = gdn->src[2];
    const ggml_tensor* g_node = unwrap_single_view(gdn->src[3]);
    const ggml_tensor* b_node = unwrap_single_view(gdn->src[4]);
    const ggml_tensor* s_node = gdn->src[5];
    if (!q_l2 || !v_conv || !g_node || !b_node || !s_node) return false;

    layer.gdn_head_dim = static_cast<uint32_t>(q_l2->ne[0]);
    layer.gdn_num_k_heads = static_cast<uint32_t>(q_l2->ne[1]);
    layer.gdn_num_v_heads = static_cast<uint32_t>(v_conv->ne[1]);
    layer.gdn_n_seq_tokens = static_cast<uint32_t>(std::max<int64_t>(1, q_l2->ne[2]));
    layer.gdn_n_seqs = static_cast<uint32_t>(std::max<int64_t>(1, q_l2->ne[3]));

    // 5. Trace ssm_states_all and multi-slot rs_head / rs_zero / s_copy / in_place metadata!
    const ggml_tensor* s_base = strip_views(s_node, /*strip_cont=*/true);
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
        } else if (strip_views(s_node, /*strip_cont=*/false) == s_base) {
            layer.gdn_rs_head = static_cast<uint32_t>(total_view_offset(s_node) / rec_row_bytes);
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
    if (bb != nullptr || !is_quantized_mm_weight(wb)) return false;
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
    if (ba != nullptr || !is_quantized_mm_weight(wa)) return false;
    if (unwrap_single_view(xa) != unwrap_single_view(norm_inp)) return false;
    layer.gdn_walpha = wa;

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

    // ssm_conv->src[0] = CONCAT(conv_states, TRANSPOSE(qkv_mixed), dim=0)
    const ggml_tensor* conv_in = strip_views(ssm_conv->src[0], /*strip_cont=*/true);
    if (!conv_in || conv_in->op != GGML_OP_CONCAT || !conv_in->src[0] || !conv_in->src[1]) {
        return false;
    }
    const ggml_tensor* cs_base = strip_views(conv_in->src[0], /*strip_cont=*/true);
    if (cs_base && cs_base->op == GGML_OP_GET_ROWS) {
        cs_base = strip_views(cs_base->src[0], /*strip_cont=*/false);
    }
    if (!cs_base || cs_base->op != GGML_OP_NONE) return false;
    layer.gdn_conv_states_all = cs_base;

    const ggml_tensor *wqkv = nullptr, *bqkv = nullptr, *xqkv = nullptr;
    if (!match_linear(strip_views(conv_in->src[1], /*strip_cont=*/true), wqkv, bqkv, xqkv)) return false;
    if (bqkv != nullptr || !is_quantized_mm_weight(wqkv)) return false;
    if (unwrap_single_view(xqkv) != unwrap_single_view(norm_inp)) return false;
    layer.gdn_wqkv = wqkv;

    // Validate CV84X6 GDN kernel constraints
    if (layer.gdn_head_dim != 128u || (layer.gdn_num_v_heads % 4u) != 0 ||
        layer.gdn_num_k_heads == 0 || (layer.gdn_num_v_heads % layer.gdn_num_k_heads) != 0) {
        return false;
    }

    layer.is_gdn = true;
    return true;
}

} // namespace

bool match_transformer_llm_graph(const ggml_cgraph* cgraph, MatchedLlmGraph& out) {
    out = MatchedLlmGraph{};
    const int n_nodes = cgraph ? ggml_graph_n_nodes(const_cast<ggml_cgraph*>(cgraph)) : 0;
    if (n_nodes < 16) return false;

    // Build maps:
    //   - base_cache_tensor -> SET_ROWS node (for KV cache tracing)
    //   - base_state_tensor -> FILL / GET_ROWS / CPY nodes (for GDN multi-slot state sync)
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> cache_set_rows;
    GdnRsNodeMaps rs_maps;
    // Also track the index of every node in cgraph->nodes
    std::unordered_map<const ggml_tensor*, int> node_idx;
    node_idx.reserve(static_cast<size_t>(n_nodes) * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
        node_idx[n] = i;
        if (n->op == GGML_OP_SET_ROWS && n->src[2] != nullptr) {
            const ggml_tensor* dst_base = strip_views(n->src[2], /*strip_cont=*/false);
            if (dst_base) {
                cache_set_rows[dst_base] = n;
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
                src_base && src_base->op == GGML_OP_GATED_DELTA_NET) {
                rs_maps.cpy_dst_node[dst_base] = n;
            }
        }
    }

    // Walk backwards from the final node in cgraph!
    // Typical ending:
    //   [optional GET_ROWS(candidates, ARGMAX) / ARGMAX (--backend-sampling greedy)] ->
    //   [optional ADD(lm_head, output_b)] -> MUL_MAT(output, norm_or_cropped) ->
    //   [optional GET_ROWS(norm, out_ids)] -> MUL(RMS_NORM(last_layer_out), output_norm) ->
    //   last_layer_out -> ... -> layer_0_inp (input_embd)
    const ggml_tensor* cur = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), n_nodes - 1);
    // Skip trailing side-effect CPY nodes if any (e.g. state copies appended after logits)
    for (int i = n_nodes - 1; i >= 0; --i) {
        const ggml_tensor* cand = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i);
        if (cand->op == GGML_OP_ARGMAX ||
            (cand->op == GGML_OP_GET_ROWS && cand->src[1] && cand->src[1]->op == GGML_OP_ARGMAX) ||
            cand->op == GGML_OP_MUL_MAT || cand->op == GGML_OP_ADD || cand->op == GGML_OP_MUL) {
            cur = cand;
            out.last_node_idx = i;
            break;
        }
    }
    if (!cur) return false;

    // 0. Optional upstream --backend-sampling greedy tail:
    //    (a) pure greedy: ARGMAX(reshape(view(pad(logits)))) or GET_ROWS(candidates, ARGMAX)
    //    (b) temp=0 + greedy chain: GET_ROWS(max_idx=ARGMAX(pad(logits)), ARGMAX(GET_ROWS(logits, max_idx)))
    auto unwrap_view_or_pad = [&](const ggml_tensor* t) -> const ggml_tensor* {
        while (t != nullptr) {
            t = unwrap_single_view(t);
            if (t != nullptr && t->op == GGML_OP_PAD) {
                t = t->src[0];
            } else {
                break;
            }
        }
        return t;
    };
    if (cur->op == GGML_OP_GET_ROWS && cur->src[0] && cur->src[1] && cur->src[1]->op == GGML_OP_ARGMAX) {
        const ggml_tensor* cand_base = unwrap_single_view(cur->src[0]);
        if (cand_base && cand_base->op == GGML_OP_ARGMAX && cand_base->src[0]) {
            // temp=0 + greedy chain
            out.sampled_token_tensor = cur;
            out.sampled_candidates = cand_base;
            out.sampled_logits_tensor = unwrap_single_view(cur->src[1]->src[0]);
            out.sampled_is_temp0_greedy = true;
            cur = unwrap_view_or_pad(cand_base->src[0]);
        } else {
            out.sampled_token_tensor = cur;
            out.sampled_candidates = cur->src[0];
            cur = unwrap_view_or_pad(cur->src[1]->src[0]);
        }
    } else if (cur->op == GGML_OP_ARGMAX && cur->src[0]) {
        out.sampled_token_tensor = cur;
        cur = unwrap_view_or_pad(cur->src[0]);
    }
    if (!cur) return false;

    // 1. Optional LM Head: MUL_MAT(lm_head_w, cur) (+ optional output_b)
    {
        const ggml_tensor *w = nullptr, *b = nullptr, *x = nullptr;
        if (match_linear(cur, w, b, x) && is_quantized_mm_weight(w)) {
            out.has_lm_head = true;
            out.lm_head_w = w;
            out.lm_head_b = b;
            out.logits_tensor = cur;
            out.vocab_size = static_cast<uint32_t>(w->ne[1]);
            out.n_outputs = static_cast<uint32_t>(cur->ne[1]);
            cur = unwrap_single_view(x);
        }
    }

    // 2. Optional post-norm GET_ROWS(norm, inp_out_ids) (Qwen3.5 crops after output_norm)
    cur = unwrap_optional_crop(cur, out.inp_out_ids);

    // 3. Optional Final Output RMSNorm: MUL(RMS_NORM(last_layer_out), output_norm_w)
    {
        const ggml_tensor* x = nullptr;
        const ggml_tensor* w = nullptr;
        float eps = 1e-6f;
        if (match_rmsnorm_mul(cur, x, w, eps)) {
            out.has_output_norm = true;
            out.output_norm_w = w;
            out.output_norm_eps = eps;
            out.output_norm_tensor = cur;
            if (out.n_outputs == 0) {
                out.n_outputs = static_cast<uint32_t>(cur->ne[1]);
            }
            cur = unwrap_single_view(x);
        }
    }

    // 4. Walk backwards through all Transformer layers!
    std::vector<MatchedLlmLayer> rev_layers;
    while (cur != nullptr && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        // Residual Add 2: cur = ffn_out + ffn_inp (either operand order!)
        const ggml_tensor* ffn_out = nullptr;
        const ggml_tensor* ffn_inp = nullptr;
        const ggml_tensor* ffn_norm_node = nullptr;
        const ggml_tensor* ffn_norm_w = nullptr;
        float ffn_norm_eps = 1e-6f;
        const ggml_tensor *w_up = nullptr, *w_gate = nullptr, *w_down = nullptr;
        uint32_t ffn_size = 0;

        auto try_ffn_side = [&](const ggml_tensor* cand_ffn, const ggml_tensor* cand_res) -> bool {
            // cand_ffn must be SwiGLU FFN whose input is ffn_norm(cand_res)
            // Trace down -> act -> gate/up -> ffn_norm_node -> cand_res
            const ggml_tensor *wd = nullptr, *bd = nullptr, *din = nullptr;
            if (!match_linear(cand_ffn, wd, bd, din)) return false;
            const ggml_tensor* act = unwrap_single_view(din);
            if (!act) return false;
            const ggml_tensor* probe_proj = nullptr;
            if (act->op == GGML_OP_GLU && act->src[0]) {
                probe_proj = act->src[0];
            } else if (act->op == GGML_OP_MUL && act->src[1]) {
                probe_proj = (act->src[0]->op == GGML_OP_UNARY) ? act->src[1] : act->src[0];
            } else {
                return false;
            }
            const ggml_tensor *wp = nullptr, *bp = nullptr, *xp = nullptr;
            if (!match_linear(unwrap_single_view(probe_proj), wp, bp, xp)) return false;
            const ggml_tensor* rn_x = nullptr;
            const ggml_tensor* rn_w = nullptr;
            float rn_eps = 1e-6f;
            if (!match_rmsnorm_mul(unwrap_single_view(xp), rn_x, rn_w, rn_eps)) return false;
            if (unwrap_single_view(rn_x) != unwrap_single_view(cand_res)) return false;
            if (!match_swiglu_ffn(cand_ffn, xp, w_up, w_gate, w_down, ffn_size)) return false;

            ffn_out = cand_ffn;
            ffn_inp = cand_res;
            ffn_norm_node = xp;
            ffn_norm_w = rn_w;
            ffn_norm_eps = rn_eps;
            return true;
        };

        if (!try_ffn_side(cur->src[0], cur->src[1]) && !try_ffn_side(cur->src[1], cur->src[0])) {
            break;
        }
        (void)ffn_norm_node;

        // Now ffn_inp must be Residual Add 1: ffn_inp = attn_out + inpSA
        const ggml_tensor* res1 = unwrap_single_view(ffn_inp);
        if (!res1 || res1->op != GGML_OP_ADD || !res1->src[0] || !res1->src[1]) {
            break;
        }

        MatchedLlmLayer layer;
        layer.layer_out = cur;
        layer.ffn_norm_w = ffn_norm_w;
        layer.ffn_norm_eps = ffn_norm_eps;
        layer.w_up = w_up;
        layer.w_gate = w_gate;
        layer.w_down = w_down;
        layer.ffn_size = ffn_size;

        const ggml_tensor* prev_layer_out = nullptr;
        bool matched_attn = false;

        auto try_attn_side = [&](const ggml_tensor* cand_attn, const ggml_tensor* cand_inpSA) -> bool {
            const ggml_tensor* crop_sa = nullptr;
            const ggml_tensor* inp_sa_uncropped = unwrap_optional_crop(cand_inpSA, crop_sa);

            // Find Pre-Attn RMSNorm node consuming inp_sa_uncropped.
            // We find it cleanly by scanning backwards from attn_out's O-proj or by scanning cgraph nodes
            // whose RMS_NORM input is inp_sa_uncropped!
            const ggml_tensor* attn_norm_node = nullptr;
            const ggml_tensor* attn_norm_w = nullptr;
            float attn_norm_eps = 1e-6f;

            // Fast lookup: scan nodes before res1 for MUL(RMS_NORM(inp_sa_uncropped), w)
            auto it_res1 = node_idx.find(res1);
            if (it_res1 == node_idx.end()) return false;
            int lim = it_res1->second;
            for (int k = lim - 1; k >= 0; --k) {
                const ggml_tensor* nk = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), k);
                const ggml_tensor* rx = nullptr;
                const ggml_tensor* rw = nullptr;
                float reps = 1e-6f;
                if (match_rmsnorm_mul(nk, rx, rw, reps) &&
                    unwrap_single_view(rx) == unwrap_single_view(inp_sa_uncropped)) {
                    attn_norm_node = nk;
                    attn_norm_w = rw;
                    attn_norm_eps = reps;
                    break;
                }
            }
            if (!attn_norm_node) return false;

            const ggml_tensor* crop_attn = nullptr;
            MatchedLlmLayer tmp = layer;
            tmp.attn_norm_w = attn_norm_w;
            tmp.attn_norm_eps = attn_norm_eps;

            if (match_full_attention_branch(cand_attn, attn_norm_node, cache_set_rows, tmp, crop_attn) ||
                match_gdn_attention_branch(cand_attn, attn_norm_node, rs_maps, tmp, crop_attn)) {
                if (crop_sa || crop_attn) {
                    if (!rev_layers.empty()) return false; // Crop only allowed on last layer
                    out.crop_before_last_ffn = true;
                    out.inp_out_ids = crop_sa ? crop_sa : crop_attn;
                }
                layer = tmp;
                prev_layer_out = inp_sa_uncropped;
                return true;
            }
            return false;
        };

        matched_attn = try_attn_side(res1->src[0], res1->src[1]) ||
                       try_attn_side(res1->src[1], res1->src[0]);
        if (!matched_attn) {
            break;
        }

        rev_layers.push_back(layer);
        cur = unwrap_single_view(prev_layer_out);
    }

    if (rev_layers.empty()) return false;
    std::reverse(rev_layers.begin(), rev_layers.end());
    out.layers = std::move(rev_layers);
    out.input_embd = cur;
    if (!out.input_embd || out.input_embd->type != GGML_TYPE_F32) return false;

    out.hidden_size = static_cast<uint32_t>(out.input_embd->ne[0]);
    out.M = static_cast<uint32_t>(out.input_embd->ne[1]);
    if (out.hidden_size == 0 || (out.hidden_size % 64u) != 0 || out.M == 0) return false;
    if (out.n_outputs == 0) out.n_outputs = out.M;

    // Verify all layers have consistent hidden_size and supported dimensions
    for (const auto& l : out.layers) {
        if ((l.ffn_size % 64u) != 0) return false;
        if (static_cast<uint32_t>(l.attn_norm_w->ne[0]) != out.hidden_size) return false;
    }

    // Compute structural hash (topology + weight pointers + dimensions) for O(1) Plan Cache lookup.
    // Deliberately exclude M / n_outputs / crop_before_last_ffn so prefill plans (which key on
    // cur_M and kv_bucket explicitly) are reused across ubatches with different n_outputs!
    uint64_t h = 0x517cc1b727220a95ULL;
    hash_combine(h, static_cast<uint64_t>(out.layers.size()));
    hash_combine(h, out.hidden_size);
    hash_combine(h, out.has_output_norm ? reinterpret_cast<uintptr_t>(out.output_norm_w->data) : 0ULL);
    hash_combine(h, out.has_lm_head ? reinterpret_cast<uintptr_t>(out.lm_head_w->data) : 0ULL);
    hash_combine(h, (out.has_lm_head && out.lm_head_b) ? reinterpret_cast<uintptr_t>(out.lm_head_b->data) : 0ULL);
    for (const auto& l : out.layers) {
        hash_combine(h, l.is_gdn ? 1ULL : 0ULL);
        hash_combine(h, reinterpret_cast<uintptr_t>(l.attn_norm_w->data));
        hash_combine(h, reinterpret_cast<uintptr_t>(l.w_down->data));
        if (l.is_gdn) {
            hash_combine(h, reinterpret_cast<uintptr_t>(l.gdn_wqkv->data));
            hash_combine(h, reinterpret_cast<uintptr_t>(l.gdn_ssm_states_all->data));
        } else {
            hash_combine(h, reinterpret_cast<uintptr_t>(l.wq->data));
            hash_combine(h, reinterpret_cast<uintptr_t>(l.k_cache->data));
            hash_combine(h, static_cast<uint64_t>(l.rope.mode));
            hash_combine(h, static_cast<uint64_t>(l.rope.n_dims));
        }
    }
    out.structural_hash = h;
    return true;
}

bool match_vision_vit_graph(const ggml_cgraph* cgraph, MatchedVitGraph& out) {
    out = MatchedVitGraph{};
    const int n_nodes = cgraph ? ggml_graph_n_nodes(const_cast<ggml_cgraph*>(cgraph)) : 0;
    if (n_nodes < 16) return false;

    std::unordered_map<const ggml_tensor*, int> node_idx;
    node_idx.reserve(static_cast<size_t>(n_nodes) * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        node_idx[ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), i)] = i;
    }

    const ggml_tensor* cur = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), n_nodes - 1);
    out.last_node_idx = n_nodes - 1;
    out.output_tensor = cur;

    // 1. Optional 2x2 Spatial Merger at tail: mm1(GELU(mm0(reshape(post_ln(last_layer)))))
    {
        const ggml_tensor *w1 = nullptr, *b1 = nullptr, *x1 = nullptr;
        if (match_linear(cur, w1, b1, x1) && w1->type == GGML_TYPE_BF16) {
            const ggml_tensor* act = unwrap_single_view(x1);
            bool is_gelu_tanh = (act && act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_GELU);
            bool is_gelu_erf = (act && act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_GELU_ERF);
            if (is_gelu_tanh || is_gelu_erf) {
                const ggml_tensor *w0 = nullptr, *b0 = nullptr, *x0 = nullptr;
                if (match_linear(unwrap_single_view(act->src[0]), w0, b0, x0) && w0->type == GGML_TYPE_BF16) {
                    const ggml_tensor* pre_merge = unwrap_single_view(x0);
                    // Check 2x2 spatial merge: pre_merge has ne[0] * 4 == x0->ne[0]
                    if (pre_merge && x0->ne[0] == pre_merge->ne[0] * 4) {
                        out.has_merger = true;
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
    }

    // 2. Optional Post-LayerNorm
    {
        const ggml_tensor *x = nullptr, *w = nullptr, *b = nullptr;
        float eps = 1e-6f;
        if (match_layernorm_affine(cur, x, w, b, eps)) {
            out.has_post_ln = true;
            out.post_ln_w = w;
            out.post_ln_b = b;
            out.post_ln_eps = eps;
            cur = unwrap_single_view(x);
        }
    }

    // 3. Walk backwards through ViT blocks!
    std::vector<MatchedVitLayer> rev_layers;
    while (cur != nullptr && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        MatchedVitLayer blk;
        blk.layer_out = cur;

        // Residual 2: cur = fc2(GELU(fc1(ln2(ffn_inp)))) + ffn_inp
        const ggml_tensor* ffn_inp = nullptr;
        auto try_vit_ffn = [&](const ggml_tensor* cand_ffn, const ggml_tensor* cand_res) -> bool {
            const ggml_tensor *w2 = nullptr, *b2 = nullptr, *x2 = nullptr;
            if (!match_linear(cand_ffn, w2, b2, x2) || w2->type != GGML_TYPE_BF16) return false;
            const ggml_tensor* act = unwrap_single_view(x2);
            bool g_tanh = (act && act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_GELU);
            bool g_erf = (act && act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_GELU_ERF);
            if (!g_tanh && !g_erf) return false;
            const ggml_tensor *w1 = nullptr, *b1 = nullptr, *x1 = nullptr;
            if (!match_linear(unwrap_single_view(act->src[0]), w1, b1, x1) || w1->type != GGML_TYPE_BF16) {
                return false;
            }
            const ggml_tensor *lx = nullptr, *lw = nullptr, *lb = nullptr;
            float leps = 1e-6f;
            if (!match_layernorm_affine(unwrap_single_view(x1), lx, lw, lb, leps)) return false;
            if (unwrap_single_view(lx) != unwrap_single_view(cand_res)) return false;

            blk.ln2_w = lw;
            blk.ln2_b = lb;
            blk.ln2_eps = leps;
            blk.fc1_w = w1;
            blk.fc1_b = b1;
            blk.fc1_gelu_erf = g_erf;
            blk.ffn_size = static_cast<uint32_t>(w1->ne[1]);
            blk.fc2_w = w2;
            blk.fc2_b = b2;
            ffn_inp = cand_res;
            return true;
        };
        if (!try_vit_ffn(cur->src[0], cur->src[1]) && !try_vit_ffn(cur->src[1], cur->src[0])) {
            break;
        }

        // Residual 1: ffn_inp = attn_out + inpL
        const ggml_tensor* res1 = unwrap_single_view(ffn_inp);
        if (!res1 || res1->op != GGML_OP_ADD || !res1->src[0] || !res1->src[1]) break;

        const ggml_tensor* prev_inpL = nullptr;
        auto try_vit_attn = [&](const ggml_tensor* cand_attn, const ggml_tensor* cand_inpL) -> bool {
            const ggml_tensor *wo = nullptr, *bo = nullptr, *xo = nullptr;
            if (!match_linear(cand_attn, wo, bo, xo) || wo->type != GGML_TYPE_BF16) return false;

            // Trace attention: either FLASH_ATTN_EXT or MUL_MAT(v, SOFT_MAX(MUL_MAT(k, q)))
            const ggml_tensor* attn_node = strip_views(xo, /*strip_cont=*/true);
            const ggml_tensor* q_rope = nullptr;
            const ggml_tensor* k_rope = nullptr;
            const ggml_tensor* v_src = nullptr;

            if (attn_node && attn_node->op == GGML_OP_FLASH_ATTN_EXT) {
                if (attn_node->src[3] != nullptr || attn_node->src[4] != nullptr || attn_node->src[5] != nullptr) {
                    return false;
                }
                blk.attn_scale = op_param_f32(attn_node, 0);
                q_rope = strip_views(attn_node->src[0], /*strip_cont=*/true);
                k_rope = strip_views(attn_node->src[1], /*strip_cont=*/true);
                v_src = strip_views(attn_node->src[2], /*strip_cont=*/true);
            } else if (attn_node && attn_node->op == GGML_OP_MUL_MAT && attn_node->src[0] && attn_node->src[1]) {
                // Non-FA path: kqv = MUL_MAT(v_t, SOFT_MAX(MUL_MAT(k, q)))
                const ggml_tensor* sm = strip_views(attn_node->src[1], /*strip_cont=*/true);
                if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0]) return false;
                if (sm->src[1] != nullptr) return false;
                blk.attn_scale = op_param_f32(sm, 0);
                const ggml_tensor* kq = strip_views(sm->src[0], /*strip_cont=*/true);
                if (!kq || kq->op != GGML_OP_MUL_MAT || !kq->src[0] || !kq->src[1]) return false;
                k_rope = strip_views(kq->src[0], /*strip_cont=*/true);
                q_rope = strip_views(kq->src[1], /*strip_cont=*/true);
                v_src = strip_views(attn_node->src[0], /*strip_cont=*/true);
            } else {
                return false;
            }

            if (!q_rope || q_rope->op != GGML_OP_ROPE || !k_rope || k_rope->op != GGML_OP_ROPE) {
                return false;
            }
            parse_rope_params(q_rope, blk.rope);
            if (blk.rope.mode != GGML_ROPE_TYPE_VISION) return false;

            blk.head_dim = static_cast<uint32_t>(q_rope->src[0]->ne[0]);
            blk.n_heads = static_cast<uint32_t>(q_rope->src[0]->ne[1]);

            // Fused QKV projection: q_rope->src[0], k_rope->src[0], v_src all view the same qkv linear!
            const ggml_tensor* qkv_node = strip_views(q_rope->src[0], /*strip_cont=*/true);
            if (strip_views(k_rope->src[0], /*strip_cont=*/true) != qkv_node || v_src != qkv_node) {
                return false;
            }

            const ggml_tensor *wqkv = nullptr, *bqkv = nullptr, *xqkv = nullptr;
            if (!match_linear(qkv_node, wqkv, bqkv, xqkv) || wqkv->type != GGML_TYPE_BF16) return false;

            const ggml_tensor *l1x = nullptr, *l1w = nullptr, *l1b = nullptr;
            float l1eps = 1e-6f;
            if (!match_layernorm_affine(unwrap_single_view(xqkv), l1x, l1w, l1b, l1eps)) return false;
            if (unwrap_single_view(l1x) != unwrap_single_view(cand_inpL)) return false;

            blk.ln1_w = l1w;
            blk.ln1_b = l1b;
            blk.ln1_eps = l1eps;
            blk.qkv_w = wqkv;
            blk.qkv_b = bqkv;
            blk.o_w = wo;
            blk.o_b = bo;
            prev_inpL = cand_inpL;
            return true;
        };

        if (!try_vit_attn(res1->src[0], res1->src[1]) && !try_vit_attn(res1->src[1], res1->src[0])) {
            break;
        }

        rev_layers.push_back(blk);
        cur = unwrap_single_view(prev_inpL);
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

    // Verify all ViT layers match VisionAttention constraints (n_heads % 4 == 0, head_dim % 16 == 0)
    for (const auto& l : out.layers) {
        if ((l.n_heads % 4u) != 0 || (l.head_dim % 16u) != 0 ||
            l.n_heads * l.head_dim != out.hidden_size) {
            return false;
        }
    }

    // Optional Patch-Embed (conv2d + bias + 2x2 spatial merge) + Bilinear Pos-Embd prologue
    {
        auto match_conv2d_patch = [&](const ggml_tensor* node,
                                      const ggml_tensor*& out_w,
                                      const ggml_tensor*& out_img,
                                      uint32_t& out_p,
                                      uint32_t& out_gw,
                                      uint32_t& out_gh) -> bool {
            const ggml_tensor* mm = strip_views(node, /*strip_cont=*/true);
            if (!mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1]) return false;
            const ggml_tensor* im2col = strip_views(mm->src[0], /*strip_cont=*/true);
            const ggml_tensor* w = strip_views(mm->src[1], /*strip_cont=*/false);
            if (!im2col || im2col->op != GGML_OP_IM2COL || !w || w->op != GGML_OP_NONE) return false;
            if (!im2col->src[0] || !im2col->src[1]) return false;
            if (strip_views(im2col->src[0], /*strip_cont=*/false) != w) return false;
            const ggml_tensor* img = strip_views(im2col->src[1], /*strip_cont=*/false);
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
                                    bool& out_align_corners) -> bool {
            const ggml_tensor* n = strip_views(node, /*strip_cont=*/true);
            if (!n) return false;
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
                                      const ggml_tensor*& out_w0,
                                      const ggml_tensor*& out_w1,
                                      const ggml_tensor*& out_bias,
                                      uint32_t& out_p,
                                      uint32_t& out_gw,
                                      uint32_t& out_gh,
                                      bool& out_merge2x2) -> bool {
            out_w0 = out_w1 = out_bias = out_img = nullptr;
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
                uint32_t p0 = 0, gw0 = 0, gh0 = 0, p1 = 0, gw1 = 0, gh1 = 0;
                if (match_conv2d_patch(conv_sum->src[0], w0, img0, p0, gw0, gh0) &&
                    match_conv2d_patch(conv_sum->src[1], w1, img1, p1, gw1, gh1) &&
                    img0 == img1 && p0 == p1 && gw0 == gw1 && gh0 == gh1) {
                    out_img = img0;
                    out_w0 = w0;
                    out_w1 = w1;
                    out_p = p0;
                    out_gw = gw0;
                    out_gh = gh0;
                    return true;
                }
            } else {
                const ggml_tensor *w0 = nullptr, *img0 = nullptr;
                uint32_t p0 = 0, gw0 = 0, gh0 = 0;
                if (match_conv2d_patch(conv_sum, w0, img0, p0, gw0, gh0)) {
                    out_img = img0;
                    out_w0 = w0;
                    out_p = p0;
                    out_gw = gw0;
                    out_gh = gh0;
                    return true;
                }
            }
            return false;
        };

        const ggml_tensor* inp_node = unwrap_single_view(out.input_patches);
        if (inp_node && inp_node->op == GGML_OP_ADD && inp_node->src[0] && inp_node->src[1]) {
            const ggml_tensor *img = nullptr, *w0 = nullptr, *w1 = nullptr, *pb = nullptr, *pe = nullptr;
            uint32_t p = 0, gw = 0, gh = 0;
            bool m2 = false, ac = true;
            bool ok = false;
            if (match_patch_branch(inp_node->src[0], img, w0, w1, pb, p, gw, gh, m2) &&
                match_pos_branch(inp_node->src[1], pe, ac)) {
                ok = true;
            } else if (match_patch_branch(inp_node->src[1], img, w0, w1, pb, p, gw, gh, m2) &&
                       match_pos_branch(inp_node->src[0], pe, ac)) {
                ok = true;
            }
            if (ok && ((p * p * 3u) % 16u == 0)) {
                out.has_patch_embed = true;
                out.raw_image = img;
                out.patch_embd_0 = w0;
                out.patch_embd_1 = w1;
                out.patch_bias = pb;
                out.pos_embd = pe;
                out.patch_size = p;
                out.grid_w = gw;
                out.grid_h = gh;
                out.patch_spatial_merge_2x2 = m2;
                out.pos_embd_align_corners = ac;
                out.input_patches = img;
            }
        }
    }

    uint64_t h = 0x2545f4914f6cdd1dULL;
    hash_combine(h, static_cast<uint64_t>(out.layers.size()));
    hash_combine(h, out.hidden_size);
    hash_combine(h, out.n_patches);
    hash_combine(h, out.has_patch_embed ? 1ULL : 0ULL);
    if (out.has_patch_embed) {
        hash_combine(h, reinterpret_cast<uintptr_t>(out.patch_embd_0->data));
        hash_combine(h, out.patch_embd_1 ? reinterpret_cast<uintptr_t>(out.patch_embd_1->data) : 0ULL);
        hash_combine(h, out.grid_w);
        hash_combine(h, out.grid_h);
    }
    hash_combine(h, out.has_post_ln ? reinterpret_cast<uintptr_t>(out.post_ln_w->data) : 0ULL);
    hash_combine(h, out.has_merger ? reinterpret_cast<uintptr_t>(out.mm0_w->data) : 0ULL);
    hash_combine(h, out.has_merger ? reinterpret_cast<uintptr_t>(out.mm1_w->data) : 0ULL);
    for (const auto& l : out.layers) {
        hash_combine(h, reinterpret_cast<uintptr_t>(l.qkv_w->data));
        hash_combine(h, reinterpret_cast<uintptr_t>(l.fc1_w->data));
    }
    out.structural_hash = h;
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

} // namespace cv84x6
