#pragma once

#include "cv84x6/ggml_graph_plan.hpp"

#include <cstdint>
#include <initializer_list>

namespace cv84x6::backend {

// Only the immutable tensors and packing dimensions consumed by build_loop_aux_pack
// belong here. Batch size, output selection, KV and convolution state belong to
// the execution plan. Those plans still use the full graph structural_hash.
inline uint64_t loop_weight_key(const MatchedLoopGraph& g) noexcept {
    uint64_t key = 0;
    auto add = [&](uint64_t v) { key = (key ^ v) * 1099511628211ULL; };
    auto weight = [&](const ggml_tensor* t) {
        // The pack deduplicates by tensor identity and resolves physical storage.
        add(reinterpret_cast<uintptr_t>(t));
        if (t) {
            add(reinterpret_cast<uintptr_t>(t->buffer));
            add(reinterpret_cast<uintptr_t>(t->data));
        }
    };
    add(g.hidden_size);
    add(g.visits.size());
    weight(g.tok_norm_w);
    weight(g.output_norm_w);
    weight(g.output_res_mix.query);
    weight(g.lm_head_w);
    for (const auto& v : g.visits) {
        add(v.n_heads);
        add(v.head_dim);
        add(v.n_rel);
        add(v.rel_extent);
        add(v.n_experts);
        for (auto* w : v.attn_norm_w) weight(w);
        for (auto* w : {v.wq, v.wk, v.wv, v.wo, v.wqkv_gate, v.attn_q_clip, v.attn_sink_proj,
                        v.attn_rel, v.attn_rel_bias, v.attn_rel_clip, v.ffn_norm_w, v.ffn_gate_inp,
                        v.ffn_exp_probs_b, v.ffn_gate_up_exps, v.ffn_gate_up_scale, v.ffn_down_exps,
                        v.ffn_down_scale, v.ffn_res_mix.query}) weight(w);
        for (const auto* mix : {&v.attn_res_mix, &v.loop_msg_mix}) {
            add(mix->active);
            add(mix->n_queries);
            weight(mix->query);
        }
        for (const auto& c : v.loop_ctrl) {
            add(c.gate_rank);
            weight(c.ctrl_down);
            weight(c.ctrl_gain);
            weight(c.ctrl_forget);
        }
        for (const auto* c : {&v.k_conv, &v.v_conv, &v.attn_post_conv, &v.ffn_post_conv}) {
            add(c->conv_kernel);
            add(c->channels);
            add(c->n_dyn_heads);
            weight(c->conv_w);
            weight(c->dyn_proj_w);
        }
    }
    return key;
}

} // namespace cv84x6::backend
