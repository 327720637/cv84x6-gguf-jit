#include "request.hpp"
#include "execute.hpp"
#include "recurrent_move.hpp"

#include <algorithm>

namespace cv84x6::backend {

ggml_status execute_matched_moe_llm_graph(BackendContext& ctx, const MatchedLlmGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;
    MoeLayers layers;
    LlmBatch batch;
    if (!layers.resolve(ctx, g, wbuf0, batch) || !batch.prepare_attention(ctx, g)) {
        return GGML_STATUS_FAILED;
    }

    // Bind the auxiliary weights and recover recurrent history before
    // staging input. No addresses from this graph are kept in the matcher.
    const MoeAuxPack& aux = ensure_moe_aux_pack(wbuf0, *rt, g);
    RecurrentBatch state;
    if (!state.prepare(ctx, rt, batch.rec_buf, g, batch.first_gdn, batch.n_gdn_layers, batch.gdn_conv_dim)) {
        return GGML_STATUS_FAILED;
    }
    MoeRequest request{ctx, g, rt, wbuf0, layers, batch, state, aux};
    request.gdn_conv4_layer_offs.resize(g.layers.size());
    for (size_t i = 0, gi = 0; i < g.layers.size(); ++i) {
        if (g.layers[i].is_gdn) request.gdn_conv4_layer_offs[i] = state.gdn_conv4_layer_offs[gi++];
    }
    request.gdn_conv4_run_base = state.gdn_conv4_base + uint64_t(state.gdn_rs_head) * state.gdn_conv4_slot_bytes;
    request.gdn_rec_run_base = (batch.rec_buf ? batch.rec_buf->base_addr : 0ULL)
                               + uint64_t(state.gdn_rs_head) * state.gdn_rec_slot_bytes;
    if ((!ctx.use_stage_in_ion && !batch.input.prepare(ctx, g)) || !batch.prepare_outputs(ctx, g)) {
        return GGML_STATUS_FAILED;
    }
    batch.prepare_rope(ctx, layers.rotary_dim);
    ctx.begin_logits_generation();
    return request.run();
}

// The pending history is applied once at the start of a request,
// then retained only by its final chunk. Separate-stream read tag 19
// aliases the K replay tag at B=8, so use layer-local prefill there.
MoeAttnCbParams MoeRequest::make_cb(bool first, bool last) const {
    MoeAttnCbParams params;
    if (state.gdn_is_replay) {
        params.keep = state.gdn_replay_keep && last;
        if (first) std::copy_n(state.gdn_replay_n_rep, state.gdn_n_seqs, params.accepted.begin());
        params.replay_key = detail::recurrent_plan_key(state.gdn_n_seqs, 0, state.gdn_replay_n_pend,
                                                       params.keep, params.accepted.data());
    }
    return params;
}

ggml_status MoeRequest::run() {
    const bool is_stage_output =
        !g.has_output_norm && !g.has_lm_head &&
        (g.final_hidden_tensor != nullptr || ctx.stage_output_keep_in_ion);
    const bool has_full_head = g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && batch.outids_identity;
    const bool verify = state.gdn_is_replay && state.gdn_n_seqs == 1 && batch.n_kv_streams == 1 &&
                        g.M >= 2 && g.M <= GqaAttentionConfig::kMaxTagStreams &&
                        (has_full_head || is_stage_output);
    const bool eligible_moe_cb_decode = !state.gdn_is_replay &&
        (g.M >= 2u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (batch.n_kv_streams == 1u || batch.graph_fa_tps == 1u) &&
        (batch.n_gdn_layers == 0 || state.gdn_n_seqs == g.M) &&
        (has_full_head || is_stage_output);

    // At high occupancy grouping equal experts wins over repeated reads.
    // Use the one-launch route only for sparse small batches by default.
    const bool cb_gather = verify || (eligible_moe_cb_decode && !env_flag("CV84X6_MOE_CB_HOST_TOPK") &&
        !env_flag("CV84X6_MOE_NO_CB_GATHER") && (env_flag("CV84X6_MOE_CB_GATHER") ||
        (g.M <= 4 && std::all_of(g.layers.begin(), g.layers.end(), [&](const auto& l) {
            return !l.is_moe || uint64_t(g.M) * l.moe.top_k * 2 < l.moe.n_experts;
        }))));
    if (((g.M == 1u && ((g.has_output_norm && g.has_lm_head && g.n_outputs == 1u) || is_stage_output)) || cb_gather) &&
        layers.all_moe_sliced && !env_flag("CV84X6_MOE_HOST_ROUTE")) {
        return gather_decode(cb_gather);
    }

    if (!state.gdn_is_replay && g.M == 1u && g.has_output_norm && g.has_lm_head &&
        g.n_outputs == 1u && layers.all_fast_tag_shift && !layers.all_moe_sliced) {
        return host_decode();
    }
    if (eligible_moe_cb_decode) return union_decode();
    return prefill();
}

} // namespace cv84x6::backend
