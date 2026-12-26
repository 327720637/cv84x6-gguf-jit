#include "request.hpp"

#include <algorithm>

namespace cv84x6::backend {

bool MoeLayers::resolve(const BackendContext& ctx, const MatchedLlmGraph& g, BufferContext* wbuf0,
                        LlmBatch& batch) {
    // Verify single-buffer weights and support arbitrary mixed Dense + Sparse MoE schedules
    bool any_dense = false;
    uint32_t max_dense_ffn = 0;
    first_moe_idx = g.layers.size();
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        if (l.attn_norm_w->buffer != g.layers[0].attn_norm_w->buffer) return false;
        if (l.is_shortconv) {
            if (!l.shortconv_in_proj || !l.shortconv_out_proj ||
                l.shortconv_in_proj->buffer != g.layers[0].attn_norm_w->buffer ||
                l.shortconv_out_proj->buffer != g.layers[0].attn_norm_w->buffer) {
                return false;
            }
            any_shortconv = true;
        }
        if (l.is_moe) {
            if (l.moe.down_exps_w->buffer != g.layers[0].attn_norm_w->buffer) return false;
            if (first_moe_idx == g.layers.size()) first_moe_idx = i;
        } else {
            if (!l.w_gate || !l.w_up || !l.w_down ||
                l.w_gate->buffer != g.layers[0].attn_norm_w->buffer ||
                l.w_up->buffer != g.layers[0].attn_norm_w->buffer ||
                l.w_down->buffer != g.layers[0].attn_norm_w->buffer) {
                return false;
            }
            any_dense = true;
            max_dense_ffn = std::max(max_dense_ffn, l.ffn_size);
            if (!ctx.opt_fused_swiglu || (l.ffn_size % 64u) != 0 ||
                !ggml_is_quantized(l.w_gate->type) || !ggml_is_quantized(l.w_up->type)) {
                any_dense_needs_gate_up = true;
            }
        }
    }
    if (first_moe_idx == g.layers.size()) return false;
    if (g.has_lm_head && g.lm_head_w->buffer != g.layers[0].attn_norm_w->buffer) {
        return false;
    }

    all_fast_tag_shift = !any_dense && !any_shortconv;
    moe_w.resize(g.layers.size());
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        if (l.is_moe) {
            if (!resolve_moe_layer_weights(l, wbuf0, moe_w[i])) return false;
            max_ffn_exp = std::max(max_ffn_exp, l.moe.ffn_exp_size);
            max_ffn_shexp = std::max(max_ffn_shexp, l.moe.ffn_shexp_size);
            max_top_k = std::max(max_top_k, l.moe.top_k);
            max_experts = std::max(max_experts, l.moe.n_experts);
            if (l.moe.top_k > 8u || moe_w[i].stride_gate != moe_w[i].stride_up) {
                all_fast_tag_shift = false;
            }
            if (moe_w[i].gate_sliced.enabled() || moe_w[i].up_sliced.enabled() || moe_w[i].down_sliced.enabled()) {
                all_fast_tag_shift = false; // A strided tag cannot address even one sliced projection.
            }
            if (!moe_w[i].gate_sliced.enabled() || !moe_w[i].up_sliced.enabled() || !moe_w[i].down_sliced.enabled()) {
                all_moe_sliced = false;
            }
        }
        batch.observe(l);
        if (l.is_gdn) {
            gdn_nk = l.gdn_num_k_heads;
            gdn_nv = l.gdn_num_v_heads;
            gdn_hd = l.gdn_head_dim;
        } else if (l.is_shortconv) {
            any_shortconv = true;
        } else {
            n_heads = l.n_heads;
            n_kv_heads = l.n_kv_heads;
            head_dim = l.head_dim;
            if (((static_cast<uint64_t>(head_dim) * 2ULL) % 256ULL) != 0ULL) {
                all_fast_tag_shift = false;
            }
            any_attn_gate |= l.attn_output_gate;
            any_sep_attn_gate |= (l.attn_output_gate && l.attn_gate_w != nullptr);
            if (rotary_dim == 0) {
                rotary_dim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;
            }
        }
    }
    if (batch.n_gdn_layers > 0 && batch.n_shortconv_layers > 0) return false;
    plan_ffn_size = std::max(max_ffn_exp, max_dense_ffn);
    return true;
}

NeuronLayout MoeLayers::neuron_layout(uint32_t rows, uint32_t hidden_size) const {
    return plan_neuron_layout(
        rows, hidden_size, plan_ffn_size,
        n_heads ? n_heads : 16u, n_kv_heads ? n_kv_heads : 4u, head_dim ? head_dim : 128u,
        any_attn_gate, gdn_nk, gdn_nv, gdn_hd, /*allocate_gate_up=*/any_dense_needs_gate_up,
        any_sep_attn_gate, /*ple_dim=*/0, /*ple_n_layers=*/0, /*allocate_shortconv=*/any_shortconv);
}

} // namespace cv84x6::backend
