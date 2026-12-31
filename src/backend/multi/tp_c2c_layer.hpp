// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "layer_bindings.hpp"

namespace cv84x6::backend {

// Strip tensor offsets before emission. Per-token KV residues remain in
// the descriptor. The separately packed convolution has its own ION tag.
inline detail::LayerBindings unbind_tp_prefill_layer(TransformerLayerConfig& cfg) {
    using Bindings = detail::LayerBindings;
    auto bindings = cfg.is_gdn
        ? Bindings::recurrent(cfg.weights, cfg.gdn_conv_layer_offset, cfg.gdn_rec_layer_offset)
        : Bindings::attention(cfg.weights, cfg.kv_k_layer_offset, cfg.kv_v_layer_offset);
    if (cfg.is_gdn) {
        bindings.set(PatchRole::Weight, cfg.gdn_conv_w_tag, cfg.weights.conv_w, kSlotGdnConvW);
        if (cfg.gdn_is_replay) {
            bindings.set(PatchRole::Custom, kTagGdnSpk, cfg.gdn_spk_layer_offset, kSlotGdnSpk);
            bindings.set(PatchRole::Custom, kTagGdnSpv, cfg.gdn_spv_layer_offset, kSlotGdnSpv);
            bindings.set(PatchRole::Custom, kTagGdnSpgb, cfg.gdn_spgb_layer_offset, kSlotGdnSpgb);
            cfg.gdn_spk_layer_offset = cfg.gdn_spv_layer_offset = cfg.gdn_spgb_layer_offset = 0;
        }
        cfg.kv_bucket = 0;
        cfg.rope_mask = {};
    }
    cfg.weights = {};
    cfg.kv_k_layer_offset = cfg.kv_v_layer_offset = 0;
    cfg.gdn_conv_layer_offset = cfg.gdn_rec_layer_offset = 0;
    return bindings;
}

inline void append_tp_pair_layer(MultiCoreCmdBuffer& cmd, TransformerLayerConfig cfg,
                                 uint16_t& msg, uint32_t& seq, bool overlap = false) {
    C2cProjection exchange{cfg.neuron.norm, seq};
    auto reduce = [&] {
        if (exchange.emitted) {
            seq = exchange.sequence;
            exchange.emitted = false;
            return;
        }
        // Both projection emitters finish with a four-core barrier.
        emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, cfg.neuron.proj_tmp,
                                     cfg.neuron.proj_tmp, cfg.M * cfg.hidden_size, msg, seq,
                                     /*skip_start_barrier=*/true);
        exchange.sequence = seq;
    };
    cfg.skip_post_attn_res_norm = true;
    emit_transformer_attn_and_resnorm_4core(cmd, cfg, msg, overlap ? &exchange : nullptr);
    reduce();
    cfg.skip_post_attn_res_norm = false;
    cfg.skip_start_barrier = true;
    cfg.ffn_starts_with_res_norm = true;
    cfg.skip_end_residual = true;
    emit_transformer_ffn_4core(cmd, cfg, msg, overlap ? &exchange : nullptr);
    reduce();
}

} // namespace cv84x6::backend
