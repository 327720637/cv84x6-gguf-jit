#include "capabilities.hpp"
#include "audio_ops.hpp"
#include "common.hpp"
#include "device.hpp"
#include "weights.hpp"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdio>

namespace cv84x6::backend {

const char* safe_op_name(ggml_op op) {
    return static_cast<unsigned>(op) < GGML_OP_COUNT ? ggml_op_name(op) : "UNKNOWN";
}

bool fallback_float(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

bool supports_copy(const ggml_tensor* dst) {
    const auto* src = dst->src[0];
    if (!src || ggml_nelements(src) != ggml_nelements(dst)) return false;
    const auto a = src->type, b = dst->type;
    // Scalar copies preserve the bits of every dtype. Repacked quantized
    // weights need a separate block layout and cannot use byte strides.
    if (a == b) return ggml_blck_size(a) == 1;
    return (fallback_float(a) && fallback_float(b)) ||
           ((a == GGML_TYPE_I32 || a == GGML_TYPE_I64) && (b == GGML_TYPE_I32 || b == GGML_TYPE_I64)) ||
           (a == GGML_TYPE_F32 && b == GGML_TYPE_I32) || (a == GGML_TYPE_I32 && b == GGML_TYPE_F32);
}

bool supports_repeat(const ggml_tensor* dst) {
    const auto* src = dst->src[0];
    return src && src->type == dst->type && (fallback_float(dst->type) || dst->type == GGML_TYPE_I32) &&
           ggml_can_repeat(src, dst);
}

namespace {

bool shape_is(const ggml_tensor* t, int64_t x, int64_t y, int64_t z = 1, int64_t w = 1) {
    return t && t->ne[0] == x && t->ne[1] == y && t->ne[2] == z && t->ne[3] == w;
}

} // namespace

bool supports_depthwise(const ggml_tensor* dst) {
    const auto* k = dst->src[0];
    const auto* x = dst->src[1];
    return k && x && fallback_float(k->type) && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           k->ne[2] == 1 && k->ne[3] == x->ne[2] && dst->ne[2] == x->ne[2] && dst->ne[3] == x->ne[3] &&
           op_param_i32(dst, 0) > 0 && op_param_i32(dst, 1) > 0 &&
           op_param_i32(dst, 4) > 0 && op_param_i32(dst, 5) > 0;
}

bool supports_hc(const ggml_tensor* dst) {
#ifdef CV84X6_GGML_HAS_DSV4_HC
    const auto* x = dst->src[0];
    const auto* w = dst->src[1];
    if (!x || !w || dst->type != GGML_TYPE_F32 || x->type != dst->type || w->type != dst->type ||
        x->ne[3] != 1) return false;
    if (dst->op == GGML_OP_DSV4_HC_PRE) {
        const bool gated = op_param_i32(dst, 1) != 0;
        return shape_is(dst, x->ne[0], x->ne[2]) &&
               (gated ? ggml_are_same_shape(x, w) : shape_is(w, x->ne[1], x->ne[2]));
    }
    const auto* post = dst->src[2];
    const auto* comb = dst->src[3];
    const int64_t h = w->ne[1], t = x->ne[1];
    return x->ne[2] == 1 && shape_is(w, x->ne[0], h, t) && ggml_are_same_shape(dst, w) &&
           shape_is(post, h, t) && post->type == dst->type &&
           (!comb || (comb->type == dst->type && shape_is(comb, h, h, t)));
#else
    (void)dst;
    return false;
#endif
}

bool readable_quant(const ggml_tensor* t) {
    GgmlType gt{};
    if (t->nb[0] != ggml_type_size(t->type)) return false;
    if (t->type == GGML_TYPE_Q5_0) return true;
    if (!map_ggml_quant_type(t->type, gt)) return false;
    const auto* base = t->view_src ? t->view_src : t;
    return !t->view_src || !base->buffer || base->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
           ggml_backend_buffer_is_host(base->buffer);
}

bool supports_indexer(const ggml_tensor* dst) {
    const auto* q = dst->src[0];
    const auto* k = dst->src[1];
    const auto* w = dst->src[2];
    const auto* m = dst->src[3];
    return q && k && w && m && dst->type == GGML_TYPE_F32 && q->type == GGML_TYPE_F32 &&
           w->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F16 && (fallback_float(k->type) || readable_quant(k)) &&
           shape_is(k, q->ne[0], 1, k->ne[2], q->ne[3]) && shape_is(w, q->ne[1], q->ne[2], 1, q->ne[3]) &&
           m->ne[3] > 0 && q->ne[3] % m->ne[3] == 0 && shape_is(m, k->ne[2], q->ne[2], 1, m->ne[3]) &&
           shape_is(dst, k->ne[2], q->ne[2], 1, q->ne[3]);
}

TopSelection::TopSelection(const ggml_tensor* dst) {
#ifdef CV84X6_GGML_HAS_TOP_K_MASK
    const int start = dst->op == GGML_OP_TOP_K_MASK ? 1 : 0;
#else
    const int start = 0;
#endif
    mask = start ? dst->src[0] : nullptr;
    top = dst->src[start];
    score = dst->src[start + 1];
    blocks = dst->src[start + 2];
    extra = dst->src[start + 3];
#ifndef GGML_INTERNAL_OP_PARAMS
    static constexpr int kInternalOpParams = 8;
#else
    static constexpr int kInternalOpParams = GGML_INTERNAL_OP_PARAMS;
#endif
    cells = mask ? mask->ne[0] : op_param_i32(dst, kInternalOpParams);
    group = mask ? 1 : op_param_i32(dst, kInternalOpParams + 1);
    width = blocks ? blocks->ne[0] : 1;
    picks = blocks ? blocks->ne[1] : score ? score->ne[0] : cells;
    extras = extra ? extra->ne[0] : 0;
}

bool TopSelection::valid(const ggml_tensor* dst) const {
    if (!top || top->type != GGML_TYPE_I32 || cells <= 0 || group < 1 || group > 32 ||
        width <= 0 || picks <= 0 || !ggml_is_contiguous(dst)) return false;
    const auto* n = top->ne;
    if (score && (score->type != GGML_TYPE_F32 || !shape_is(score, picks, n[1], n[2], n[3]))) return false;
    if (blocks && (blocks->type != GGML_TYPE_I32 || !shape_is(blocks, width, picks))) return false;
    if (extra && (extra->type != GGML_TYPE_I32 || !shape_is(extra, extras, n[1], n[2], n[3]))) return false;
    const bool float_mask = dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16;
#ifdef CV84X6_GGML_HAS_TOP_K_MASK
    if (dst->op == GGML_OP_TOP_K_MASK) {
        return mask && float_mask && mask->type == dst->type && !ggml_is_empty(mask) &&
               shape_is(dst, cells, n[1], n[2], n[3]) && ggml_can_repeat(mask, dst);
    }
#endif
    // The public descriptor resolves internal IDs without duplicating
    // the private ggml_custom_op_params ABI or invoking user functions.
    if (std::strcmp(ggml_op_desc(dst), "ggml_internal_top_k_rows") != 0) return false;
    const int64_t groups = (n[1] + group - 1) / group;
    const int64_t count = group == 1 ? n[0] : std::min(picks, group * n[0]);
    return (float_mask || dst->type == GGML_TYPE_I32) && dst->ne[0] / group >= extras &&
           (dst->ne[0] - group * extras) / width >= count &&
           shape_is(dst, dst->ne[0], float_mask ? groups * group : groups, n[2], n[3]);
}

bool supports_bilinear(const ggml_tensor* dst) {
    const auto* x = dst->src[0];
    const int32_t mode = op_param_i32(dst, 0);
    return x && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           dst->ne[2] == x->ne[2] && dst->ne[3] == x->ne[3] &&
           (mode & ~int32_t(GGML_SCALE_FLAG_ALIGN_CORNERS | GGML_SCALE_FLAG_ANTIALIAS)) == GGML_SCALE_MODE_BILINEAR;
}

bool supports_rope(const ggml_tensor* dst) {
    const auto* x = dst->src[0];
    const auto* pos = dst->src[1];
    const auto* freq = dst->src[2];
    const int32_t mode = op_param_i32(dst, 2);
    const int32_t off = op_param_i32(dst, 15);
    const int64_t rot = mode == GGML_ROPE_TYPE_VISION ? dst->ne[0] : op_param_i32(dst, 1);
    const bool multi = mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE || mode == GGML_ROPE_TYPE_VISION;
    return x && pos && x->type == GGML_TYPE_F32 && dst->type == x->type && pos->type == GGML_TYPE_I32 &&
           (multi || mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX) &&
           ggml_nelements(pos) >= (multi ? 4 : 1) * x->ne[2] && off >= 0 && off % 2 == 0 &&
           rot > 0 && rot % 2 == 0 && rot <= x->ne[0] - off &&
           (!freq || (freq->type == GGML_TYPE_F32 && ggml_nelements(freq) >= rot / 2));
}

bool supports_attention_fallback_shape(const ggml_tensor* dst) {
    const auto* q = dst->src[0];
    const auto* k = dst->src[1];
    const auto* v = dst->src[2];
    const auto* mask = dst->src[3];
    const auto* sinks = dst->src[4];
    const auto* rows = dst->src[5];
    const auto* bias = dst->src[6];
    const auto* bias_idxs = dst->src[7];
    if (!q || !k || !v || dst->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 ||
        (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_BF16) ||
        (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_BF16)) return false;
    if (sinks && (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks) ||
                  !shape_is(sinks, q->ne[2], 1))) return false;
    if ((bias != nullptr) != (bias_idxs != nullptr)) return false;
    const int64_t batches = q->ne[3], cols = rows ? rows->ne[0] : k->ne[1];
    if (rows && (!mask || rows->type != GGML_TYPE_I32 || !shape_is(rows, cols, batches))) return false;
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] < cols || mask->ne[1] < q->ne[1] ||
                 (!ggml_is_empty(q) && ggml_is_empty(mask)) || mask->ne[2] <= 0 || mask->ne[3] <= 0 ||
                 q->ne[2] % mask->ne[2] || batches % mask->ne[3])) return false;
    if (bias) {
        if (!mask || !ggml_is_contiguous(mask) || mask->ne[0] != cols || mask->ne[1] != q->ne[1] ||
            mask->ne[2] != 1 || mask->ne[3] != batches) return false;
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) || bias->ne[0] <= 0 ||
            bias->ne[1] != q->ne[2] || bias->ne[2] != q->ne[1] * batches || bias->ne[3] != 1) return false;
        if (bias_idxs->type != GGML_TYPE_I32 || !ggml_is_contiguous(bias_idxs) || !ggml_is_matrix(bias_idxs) ||
            bias_idxs->ne[0] != cols || bias_idxs->ne[1] != bias->ne[2]) return false;
    }
    return batches > 0 && k->ne[0] == q->ne[0] && k->ne[2] > 0 && q->ne[2] % k->ne[2] == 0 &&
           k->ne[3] == (rows ? 1 : batches) && shape_is(v, v->ne[0], k->ne[1], k->ne[2], k->ne[3]) &&
           shape_is(dst, v->ne[0], q->ne[2], q->ne[1], batches);
}

bool supports_attention(const ggml_tensor* dst) {
    if (op_param_f32(dst, 1) != 0.0f || op_param_f32(dst, 2) != 0.0f) return false;
    return supports_attention_fallback_shape(dst);
}

bool supports_gdn(const ggml_tensor* dst) {
    for (int i = 0; i < 6; ++i) if (!dst->src[i]) return false;
    const auto* q = dst->src[0];
    const auto* k = dst->src[1];
    const auto* v = dst->src[2];
    const auto* g = dst->src[3];
    const auto* beta = dst->src[4];
    const auto* state = dst->src[5];
    const int64_t d = v->ne[0], h = v->ne[1], t = v->ne[2], b = v->ne[3];
    if (d <= 0 || h <= 0 || t <= 0 || b <= 0 || dst->type != GGML_TYPE_F32 ||
        (v->type != GGML_TYPE_F32 && v->type != GGML_TYPE_BF16)) return false;
    for (const auto* x : {q, k}) {
        if (x->type != v->type || x->ne[0] != d || x->ne[1] < 1 || h % x->ne[1] || x->ne[2] != t ||
            x->ne[3] < 1 || b % x->ne[3]) return false;
    }
    for (int i = 3; i < 6; ++i) if (dst->src[i]->type != GGML_TYPE_F32) return false;
    if ((g->ne[0] != 1 && g->ne[0] != d) || !shape_is(g, g->ne[0], h, t, b) ||
        !shape_is(beta, 1, h, t, b)) return false;

    const int64_t slots = op_param_i32(dst, 0), pending = op_param_i32(dst, 1);

    // 3D snapshot state layout (ggml >= 0.13.1): state=[d*d*h, K, b, 1], op_params[0..1]==0.
    if (slots == 0 && pending == 0 && !dst->src[6] && !dst->src[7] && !dst->src[8] && !dst->src[9] &&
        state->ne[0] == d * d * h && state->ne[1] >= 1 && state->ne[2] == b && state->ne[3] == 1) {
        const int64_t K = state->ne[1];
        return shape_is(dst, d * h, (t + K * d) * b);
    }

    // Legacy 4D state layout (llama.cpp v1.2.0 / replay): state=[d, d, h, b], d==128, slots>=1.
    if (d != 128 || slots < 1 || pending < 0 ||
        !shape_is(dst, d * h, (t + slots * d) * b) ||
        !shape_is(state, d, d, h, b)) return false;
    if (!dst->src[6]) return pending == 0 && !dst->src[7] && !dst->src[8] && !dst->src[9];
    for (int i = 6; i <= 8; ++i) if (!dst->src[i] || dst->src[i]->type != GGML_TYPE_F32) return false;
    return slots == 1 && shape_is(dst->src[6], d, k->ne[1], pending, b) &&
           shape_is(dst->src[7], d, h, pending, b) && shape_is(dst->src[8], g->ne[0], h, 2 * pending, b) &&
           dst->src[9] && dst->src[9]->type == GGML_TYPE_I32 && ggml_nelements(dst->src[9]) == b;
}

bool cv84x6_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor* op) {
    (void)dev;
    if (!op) return false;

    auto is_host_buf = [](const ggml_tensor* t) -> bool {
        if (!t) return false;
        const ggml_tensor* b = t->view_src ? t->view_src : t;
        return b->buffer != nullptr && ggml_backend_buffer_is_host(b->buffer);
    };
    auto has_host_weight_src = [&]() -> bool {
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const ggml_tensor* s = op->src[i];
            if (!s) continue;
            const ggml_tensor* b = s->view_src ? s->view_src : s;
            if (b->buffer != nullptr &&
                b->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                ggml_backend_buffer_is_host(b->buffer)) {
                return true;
            }
        }
        return false;
    };

    // Preserve -ngl 0 and partial CPU offload: never hijack ops whose weights live in CPU host buffers
    // (EXCEPT GET_ROWS for fused zero-copy token_embd lookup, ROPE for tiny host rope_freqs,
    //  and ADD of a 1D F32 host type-embedding vector onto a device activation).
    auto is_tiny_host_1d_add = [&]() -> bool {
        if (op->op != GGML_OP_ADD || !op->src[0] || !op->src[1]) return false;
        auto is_1d_host_w = [](const ggml_tensor* t) -> bool {
            const ggml_tensor* b = t->view_src ? t->view_src : t;
            return b->buffer != nullptr &&
                   b->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                   ggml_backend_buffer_is_host(b->buffer) &&
                   t->type == GGML_TYPE_F32 && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
        };
        auto is_host_w = [](const ggml_tensor* t) -> bool {
            const ggml_tensor* b = t->view_src ? t->view_src : t;
            return b->buffer != nullptr &&
                   b->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                   ggml_backend_buffer_is_host(b->buffer);
        };
        return (is_1d_host_w(op->src[1]) && !is_host_w(op->src[0])) ||
               (is_1d_host_w(op->src[0]) && !is_host_w(op->src[1]));
    };
    if (op->op != GGML_OP_GET_ROWS && op->op != GGML_OP_ROPE && !is_tiny_host_1d_add() && has_host_weight_src()) {
        return false;
    }

    bool audio_supported = false;
    if (try_supports_audio_op(op, audio_supported)) {
        return audio_supported;
    }

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
#if !defined(CV84X6_ENABLE_BMLIB) && GGML_BACKEND_API_VERSION == 3
        case GGML_OP_SLEEP:
#endif
            return true;

        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CPY:
            return supports_copy(op);

        case GGML_OP_FILL:
            return fallback_float(op->type);

        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;

        case GGML_OP_SCALE:
        case GGML_OP_CLAMP:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_COS:
        case GGML_OP_SIN:
        case GGML_OP_SQR:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_MEAN:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[0]->ne[0] > 0 && op->ne[0] == 1 &&
                   op->ne[1] == op->src[0]->ne[1] && op->ne[2] == op->src[0]->ne[2] &&
                   op->ne[3] == op->src[0]->ne[3];

        case GGML_OP_TRI: {
            const int32_t ttype = op_param_i32(op, 0);
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(op, op->src[0]) && op->ne[0] == op->ne[1] &&
                   (ttype == static_cast<int32_t>(GGML_TRI_TYPE_UPPER_DIAG) ||
                    ttype == static_cast<int32_t>(GGML_TRI_TYPE_UPPER) ||
                    ttype == static_cast<int32_t>(GGML_TRI_TYPE_LOWER_DIAG) ||
                    ttype == static_cast<int32_t>(GGML_TRI_TYPE_LOWER));
        }

        case GGML_OP_SOFT_MAX:
            // Unmasked softmax (MoE router & sampling) or F32-masked softmax (non-FA encoder-decoder)
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   (op->src[1] == nullptr || op->src[1]->type == GGML_TYPE_F32) &&
                   op->src[2] == nullptr &&
                   op_param_f32(op, 1) == 0.0f;

        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            return op->type == GGML_TYPE_I32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_MUL_MAT: {
            if (!op->src[0] || !op->src[1]) return false;
            if (op->src[2] != nullptr || op->src[3] != nullptr) return false; // No ext scales
            // Accept ggml_conv_1d / ggml_conv_2d / ggml_conv_3d's mul_mat(reshape(IM2COL[_3D]), reshape(conv_w))
            if ((op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                (op->src[0]->op == GGML_OP_IM2COL || op->src[0]->op == GGML_OP_IM2COL_3D ||
                 (op->src[0]->op == GGML_OP_RESHAPE && op->src[0]->src[0] &&
                  (op->src[0]->src[0]->op == GGML_OP_IM2COL ||
                   op->src[0]->src[0]->op == GGML_OP_IM2COL_3D))) &&
                (op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32 ||
                 op->src[1]->type == GGML_TYPE_BF16)) {
                return true;
            }
            if (op->src[1]->type != GGML_TYPE_F32) return false;
            if (op->src[0]->type == GGML_TYPE_BF16) {
                const auto* w = op->src[0];
                const bool aligned_nd = (w->ne[0] % 16) == 0 && (w->ne[1] % 16) == 0;
                const bool unaligned_2d = w->op == GGML_OP_NONE && w->ne[2] == 1 && w->ne[3] == 1 &&
                                          ggml_is_contiguous(w) && (w->ne[0] % 16) == 0 && w->ne[1] > 0;
                return aligned_nd || unaligned_2d;
            }
            if (op->src[0]->type == GGML_TYPE_F32 && op->src[0]->op == GGML_OP_NONE &&
                op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1 &&
                ((op->src[0]->ne[0] % 16) == 0 || op->src[0]->ne[1] <= 16)) {
                return true; // Router / shared-expert gate / F32 ssm_alpha & ssm_beta / tiny classifier heads / SD F32 linear weights
            }
            // Accept F32 mean-pooling contraction and batched 3D/4D F32 activation MUL_MAT
            // (e.g. non-flash attention probe K*Q and V*P, chunked local RPE attention) without relaxing leaf weight guards.
            if (op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                op->src[0]->op != GGML_OP_NONE &&
                op->src[0]->ne[2] >= 1 && op->src[1]->ne[2] >= op->src[0]->ne[2] &&
                (op->src[1]->ne[2] % op->src[0]->ne[2]) == 0 &&
                op->src[0]->ne[3] >= 1 && op->src[1]->ne[3] >= op->src[0]->ne[3] &&
                (op->src[1]->ne[3] % op->src[0]->ne[3]) == 0 &&
                op->src[0]->ne[0] == op->src[1]->ne[0]) {
                if (op->src[0]->ne[3] == 1 && op->src[1]->ne[3] == 1) {
                    return true;
                }
                const ggml_tensor* root = op->src[0];
                while (root && (root->op == GGML_OP_RESHAPE || root->op == GGML_OP_VIEW ||
                                root->op == GGML_OP_PERMUTE || root->op == GGML_OP_TRANSPOSE) &&
                       root->src[0]) {
                    root = root->src[0];
                }
                if (root && root->op != GGML_OP_NONE) {
                    return true;
                }
            }
            // Accept batched 3D non-leaf F16 activation / KV-cache view MUL_MAT (e.g. cached encoder attention K*Q and V*P).
            if (op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F16 &&
                op->src[0]->op != GGML_OP_NONE &&
                op->src[0]->ne[2] >= 2 && op->src[1]->ne[2] >= op->src[0]->ne[2] &&
                (op->src[1]->ne[2] % op->src[0]->ne[2]) == 0 &&
                op->src[0]->ne[3] == 1 && op->src[1]->ne[3] == 1 &&
                op->src[0]->ne[0] == op->src[1]->ne[0]) {
                return true;
            }
            if (op->src[0]->type == GGML_TYPE_F16 && op->src[0]->op == GGML_OP_NONE &&
                op->src[0]->ne[0] <= 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[3] == 1) {
                return true; // Tiny F16 depthwise conv1d kernels (e.g. PLE conv1d [K, 1, hc_dim])
            }
            const auto* w0 = (op->src[0]->op == GGML_OP_RESHAPE && op->src[0]->src[0] &&
                              ggml_is_contiguous(op->src[0]))
                                 ? op->src[0]->src[0]
                                 : op->src[0];
            if (op->src[0]->type == GGML_TYPE_F16 && w0->op == GGML_OP_NONE) {
                const bool aligned_nd = (op->src[0]->ne[0] % 16) == 0 && (op->src[0]->ne[1] % 16) == 0;
                const bool unaligned_2d = (op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1 &&
                                           (op->src[0]->ne[0] % 16) == 0 && op->src[0]->ne[1] > 0);
                return aligned_nd || unaligned_2d;
            }
            if (op->src[0]->type == GGML_TYPE_Q5_0 && op->src[0]->op == GGML_OP_NONE &&
                op->src[0]->view_src == nullptr && ggml_is_contiguous(op->src[0]) &&
                op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1) {
                return (op->src[0]->ne[0] % 32) == 0 && op->src[0]->ne[1] > 0;
            }
            return op->src[0]->view_src == nullptr && ggml_is_contiguous(op->src[0]) &&
                   is_repackable_weight(op->src[0]) && op->src[0]->ne[2] == 1;
        }

        case GGML_OP_MUL_MAT_ID: {
            if (!op->src[0] || !op->src[1] || !op->src[2]) return false;
            if (op->src[4] != nullptr) return false; // No input_scale
            if (op->src[3] != nullptr) {
                const ggml_tensor* s = op->src[3];
                if (s->type != GGML_TYPE_F32 || s->view_src != nullptr || !ggml_is_contiguous(s)) return false;
                if (!(ggml_is_scalar(s) || (ggml_is_vector(s) && s->ne[0] == op->src[0]->ne[2]))) return false;
            }
            if (op->src[1]->type != GGML_TYPE_F32 || op->src[2]->type != GGML_TYPE_I32) return false;
            return op->src[0]->view_src == nullptr && ggml_is_contiguous(op->src[0]) &&
                   is_repackable_weight(op->src[0]) && op->src[0]->ne[2] >= 2;
        }

        case GGML_OP_IM2COL:
            return op->src[0] && op->src[1] &&
                   (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32;

        case GGML_OP_IM2COL_3D: {
            const int32_t ic = op_param_i32(op, 9);
            return op->src[0] && op->src[1] &&
                   (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   ic > 0 && (op->src[0]->ne[3] % ic) == 0 && (op->src[1]->ne[3] % ic) == 0 &&
                   op_param_i32(op, 0) > 0 && op_param_i32(op, 1) > 0 && op_param_i32(op, 2) > 0 &&
                   op_param_i32(op, 6) > 0 && op_param_i32(op, 7) > 0 && op_param_i32(op, 8) > 0;
        }

        case GGML_OP_GROUP_NORM:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_CONV_2D:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[1] &&
                   (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16 ||
                    op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32;

        case GGML_OP_CONV_3D: {
            const int32_t c = op_param_i32(op, 9);
            const int32_t n = op_param_i32(op, 10);
            const int32_t oc = op_param_i32(op, 11);
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[1] &&
                   fallback_float(op->src[0]->type) && op->src[1]->type == GGML_TYPE_F32 &&
                   c > 0 && n > 0 && oc > 0 &&
                   op->src[0]->ne[3] == static_cast<int64_t>(c) * oc &&
                   op->src[1]->ne[3] == static_cast<int64_t>(c) * n &&
                   op->ne[3] == static_cast<int64_t>(oc) * n &&
                   op_param_i32(op, 0) > 0 && op_param_i32(op, 1) > 0 && op_param_i32(op, 2) > 0 &&
                   op_param_i32(op, 6) > 0 && op_param_i32(op, 7) > 0 && op_param_i32(op, 8) > 0;
        }

        case GGML_OP_CONV_TRANSPOSE_1D:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[1] &&
                   (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[0]->ne[3] == 1 && op->src[1]->ne[2] == 1 && op->src[1]->ne[3] == 1 &&
                   op->src[0]->ne[2] == op->src[1]->ne[1] &&
                   op->ne[1] == op->src[0]->ne[1] && op->ne[2] == 1 && op->ne[3] == 1 &&
                   op_param_i32(op, 0) > 0 && op_param_i32(op, 1) == 0 && op_param_i32(op, 2) == 1;

        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_ARANGE:
            return op->type == GGML_TYPE_F32;

        case GGML_OP_UPSCALE: {
            const int32_t sm = op_param_i32(op, 0) & 0xFF;
            if (sm == static_cast<int32_t>(GGML_SCALE_MODE_NEAREST)) {
                return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;
            }
            return supports_bilinear(op);
        }

        case GGML_OP_POOL_1D: {
            const int32_t pop = op_param_i32(op, 0);
            const int32_t k0 = op_param_i32(op, 1);
            const int32_t s0 = op_param_i32(op, 2);
            const int32_t p0 = op_param_i32(op, 3);
            return op->type == GGML_TYPE_F32 && op->src[0] &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (pop == static_cast<int32_t>(GGML_OP_POOL_AVG) ||
                    pop == static_cast<int32_t>(GGML_OP_POOL_MAX)) &&
                   k0 > 0 && s0 > 0 && p0 >= 0;
        }

        case GGML_OP_POOL_2D: {
            const int32_t pop = op_param_i32(op, 0);
            const int32_t k0 = op_param_i32(op, 1);
            const int32_t k1 = op_param_i32(op, 2);
            const int32_t s0 = op_param_i32(op, 3);
            const int32_t s1 = op_param_i32(op, 4);
            const int32_t p0 = op_param_i32(op, 5);
            const int32_t p1 = op_param_i32(op, 6);
            return op->type == GGML_TYPE_F32 && op->src[0] &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (pop == static_cast<int32_t>(GGML_OP_POOL_AVG) ||
                    pop == static_cast<int32_t>(GGML_OP_POOL_MAX)) &&
                   k0 > 0 && k1 > 0 && s0 > 0 && s1 > 0 && p0 >= 0 && p1 >= 0;
        }

        case GGML_OP_ARGMAX:
            return op->type == GGML_TYPE_I32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_CUMSUM:
        case GGML_OP_SUM:
        case GGML_OP_LOG:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   ggml_nrows(op->src[0]) == 1;

        case GGML_OP_PAD:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   op_param_i32(op, 8) == 0; // zero-padding only (not circular)

        case GGML_OP_PAD_REFLECT_1D: {
            const int32_t p0 = op_param_i32(op, 0);
            const int32_t p1 = op_param_i32(op, 1);
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[0]->ne[0] > 1 && p0 >= 0 && p1 >= 0 &&
                   op->ne[0] == op->src[0]->ne[0] + p0 + p1 &&
                   op->ne[1] == op->src[0]->ne[1] && op->ne[2] == op->src[0]->ne[2] &&
                   op->ne[3] == op->src[0]->ne[3];
        }

        case GGML_OP_ROPE:
            return supports_rope(op);

        case GGML_OP_FLASH_ATTN_EXT:
            return !is_host_buf(op->src[1]) && !is_host_buf(op->src[2]) && supports_attention(op);

        case GGML_OP_SET_ROWS: {
            if (!op->src[0] || !op->src[1] || !op->src[2]) return false;
            if (is_host_buf(op->src[2])) return false; // Never hijack -ngl 0 host KV cache!
            if (op->src[0]->type != GGML_TYPE_F32) return false;
            if (op->src[1]->type == GGML_TYPE_I64) {
                return op->src[2]->type == GGML_TYPE_F16 || op->src[2]->type == GGML_TYPE_BF16 ||
                       op->src[2]->type == GGML_TYPE_F32;
            }
            // TopP backend sampler and compute-buffer row updates use SET_ROWS with I32 index on F32 tensors
            return op->src[1]->type == GGML_TYPE_I32 && op->src[2]->type == GGML_TYPE_F32 &&
                   (op->src[2]->buffer == nullptr ||
                    op->src[2]->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        case GGML_OP_GET_ROWS: {
            if (!op->src[0] || !op->src[1] || op->src[1]->type != GGML_TYPE_I32) return false;
            if (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_I32) {
                return true;
            }
            if (env_flag("CV84X6_NO_FUSED_GET_ROWS")) return false;
            // Support direct-to-BF16 fused token_embd / per_layer_token_embd lookup on host tables!
            return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16 ||
                   readable_quant(op->src[0]);
        }

        case GGML_OP_REPEAT:
            return supports_repeat(op);

        case GGML_OP_SQRT:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

#ifdef CV84X6_GGML_HAS_DSV4_HC
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            return supports_hc(op);
#endif

#ifdef CV84X6_GGML_HAS_LIGHTNING_INDEXER
        case GGML_OP_LIGHTNING_INDEXER:
            return supports_indexer(op);
#endif

#ifdef CV84X6_GGML_HAS_TOP_K_MASK
        case GGML_OP_TOP_K_MASK:
#endif
        case GGML_OP_CUSTOM:
            return TopSelection(op).valid(op);

        case GGML_OP_CONV_2D_DW:
            return supports_depthwise(op);

        case GGML_OP_GLU: {
            const auto gop = ggml_get_glu_op(op);
            return (gop == GGML_GLU_OP_SWIGLU || gop == GGML_GLU_OP_SWIGLU_OAI ||
                    gop == GGML_GLU_OP_GEGLU || gop == GGML_GLU_OP_GEGLU_ERF) &&
                   op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   (op->src[1] == nullptr || op->src[1]->type == GGML_TYPE_F32);
        }

        case GGML_OP_ADD_ID:
            return op->src[0] && op->src[1] && op->src[2] &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_I32 &&
                   op->src[0]->nb[0] == sizeof(float) &&
                   op->src[1]->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(float) &&
                   ggml_are_same_shape(op, op->src[0]) &&
                   op->src[1]->ne[0] == op->ne[0] &&
                   op->src[2]->ne[0] == op->ne[1] &&
                   op->src[2]->ne[1] == op->ne[2];

        case GGML_OP_ACC:
            return op->src[0] && op->src[1] &&
                   op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(op->src[0], op) &&
                   ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) &&
                   op->src[1]->nb[0] == sizeof(float);

        case GGML_OP_UNARY: {
            if (!op->src[0] || op->src[0]->type != GGML_TYPE_F32) return false;
            auto uop = ggml_get_unary_op(op);
            return uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_SIGMOID ||
                   uop == GGML_UNARY_OP_SOFTPLUS || uop == GGML_UNARY_OP_GELU ||
                   uop == GGML_UNARY_OP_GELU_ERF || uop == GGML_UNARY_OP_GELU_QUICK ||
                   uop == GGML_UNARY_OP_STEP || uop == GGML_UNARY_OP_TANH || uop == GGML_UNARY_OP_RELU ||
                   uop == GGML_UNARY_OP_ELU || uop == GGML_UNARY_OP_ABS || uop == GGML_UNARY_OP_SGN ||
                   uop == GGML_UNARY_OP_NEG || uop == GGML_UNARY_OP_EXP || uop == GGML_UNARY_OP_FLOOR;
        }

        case GGML_OP_SSM_CONV:
            if (is_host_buf(op->src[0])) return false;
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[1]->ne[0] >= 2 && op->src[1]->ne[0] <= 64;

        case GGML_OP_GATED_DELTA_NET:
            return !is_host_buf(op->src[5]) && supports_gdn(op);

        case GGML_OP_CONCAT:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op_param_i32(op, 0) >= 0 && op_param_i32(op, 0) <= 3;

        default:
            if (env_flag("CV84X6_GGML_DEBUG")) {
                std::fprintf(stderr, "[cv84x6-ggml] supports_op=false op=%s type=%s src0=%s(%s) src1=%s(%s)\n",
                             safe_op_name(op->op), ggml_type_name(op->type),
                             op->src[0] ? op->src[0]->name : "null",
                             op->src[0] ? ggml_type_name(op->src[0]->type) : "-",
                             op->src[1] ? op->src[1]->name : "null",
                             op->src[1] ? ggml_type_name(op->src[1]->type) : "-");
            }
            return false;
    }
}

bool cv84x6_dev_offload_op(ggml_backend_dev_t dev, const ggml_tensor* op) {
    if (!op) return false;
    auto* dev_ctx = static_cast<DeviceContext*>(dev->context);
    auto on_dev = [](const ggml_tensor* t) {
        if (!t) return false;
        const ggml_tensor* b = t->view_src ? t->view_src : t;
        return b->buffer != nullptr && !ggml_backend_buffer_is_host(b->buffer);
    };
    if (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID ||
#ifdef CV84X6_GGML_HAS_AUDIO_EXT_OPS
        op->op == GGML_OP_MUL_MAT_PACK4 || op->op == GGML_OP_IM2COL_FAST_1D ||
        op->op == GGML_OP_COL2IM_1D || op->op == GGML_OP_SNAKE_1D ||
#endif
        op->op == GGML_OP_CONV_2D_DW || op->op == GGML_OP_CONV_2D || op->op == GGML_OP_CONV_3D ||
        op->op == GGML_OP_CONV_TRANSPOSE_1D || op->op == GGML_OP_IM2COL || op->op == GGML_OP_IM2COL_3D) {
        if (on_dev(op->src[0])) return true;
        if (op->op == GGML_OP_MUL_MAT && op->src[0] &&
            (op->src[0]->op == GGML_OP_IM2COL || op->src[0]->op == GGML_OP_IM2COL_3D ||
             (op->src[0]->op == GGML_OP_RESHAPE && op->src[0]->src[0] &&
              (op->src[0]->src[0]->op == GGML_OP_IM2COL ||
               op->src[0]->src[0]->op == GGML_OP_IM2COL_3D)))) {
            return on_dev(op->src[1]);
        }
        return false;
    }
    if (op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_GATED_DELTA_NET ||
        op->op == GGML_OP_GROUP_NORM || op->op == GGML_OP_UPSCALE ||
        op->op == GGML_OP_POOL_1D || op->op == GGML_OP_POOL_2D) {
        return on_dev(op->src[0]) || on_dev(op->src[1]);
    }
    if (op->op == GGML_OP_GET_ROWS && !env_flag("CV84X6_NO_FUSED_GET_ROWS") &&
        dev_ctx && dev_ctx->active_ion_bytes.load() > 0 &&
        op->src[0] && op->src[0]->buffer &&
        op->src[0]->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(op->src[0]->buffer)) {
        return true;
    }
    return false;
}

} // namespace cv84x6::backend
