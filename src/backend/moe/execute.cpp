#include "request.hpp"
#include "execute.hpp"
#include "recurrent_move.hpp"

#include <algorithm>
#include <array>
#include <mutex>

namespace cv84x6::backend {

namespace {

struct SingleMoeMetaCacheEntry {
    uint64_t structural_hash = 0;
    const BufferContext* wbuf0 = nullptr;
    uint64_t wbuf0_base = 0;
    const void* attn_norm0_data = nullptr;
    const void* first_fa_k_buf = nullptr;
    const void* first_gdn_s_buf = nullptr;
    const void* first_sc_s_buf = nullptr;
    size_t n_layers = 0;
    bool opt_fused_swiglu = true;
    MoeLayers layers;
    size_t n_gdn_layers = 0;
    size_t n_shortconv_layers = 0;
    BufferContext* kv_buf = nullptr;
    BufferContext* rec_buf = nullptr;
    uint32_t gdn_conv_dim = 0;
    const MoeAuxPack* aux = nullptr;
    bool has_rec_fast = false;
    uint64_t gdn_conv4_base = 0;
    uint64_t gdn_conv4_slot_bytes = 0;
    uint64_t gdn_rec_slot_bytes = 0;
    uint32_t gdn_n_rows = 0;
    std::vector<uint64_t> gdn_conv4_layer_offs;
    bool has_sc_fast = false;
    uint64_t sc_slot_bytes = 0;
    uint32_t sc_n_rows = 0;
};

std::mutex g_single_moe_cache_mu;
std::array<SingleMoeMetaCacheEntry, 4> g_single_moe_cache;
size_t g_single_moe_cache_next = 0;

} // namespace

ggml_status execute_matched_moe_llm_graph(BackendContext& ctx, const MatchedLlmGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;

    const void* fa_k_buf = nullptr;
    const void* gdn_s_buf = nullptr;
    const void* sc_s_buf = nullptr;
    const MatchedLlmLayer* first_fa = nullptr;
    const MatchedLlmLayer* first_gdn = nullptr;
    const MatchedLlmLayer* first_sc = nullptr;
    for (const auto& l : g.layers) {
        if (!l.is_gdn && !l.is_shortconv && !first_fa) {
            first_fa = &l;
            fa_k_buf = l.k_cache ? l.k_cache->buffer : nullptr;
        }
        if (l.is_gdn && !first_gdn) {
            first_gdn = &l;
            gdn_s_buf = l.gdn_ssm_states_all ? l.gdn_ssm_states_all->buffer : nullptr;
        }
        if (l.is_shortconv && !first_sc) {
            first_sc = &l;
            sc_s_buf = l.shortconv_states_all ? l.shortconv_states_all->buffer : nullptr;
        }
    }

    MoeLayers layers_local;
    const MoeLayers* layers_ptr = nullptr;
    const MoeAuxPack* aux_ptr = nullptr;
    LlmBatch batch;
    bool rec_fast_hit = false;
    bool sc_fast_hit = false;
    RecurrentBatch state;
    std::vector<uint64_t> conv4_layer_offs_fast;

    const bool use_cache = !env_flag("CV84X6_NO_MOE_META_CACHE");
    if (use_cache) {
        std::lock_guard<std::mutex> lk(g_single_moe_cache_mu);
        for (const auto& e : g_single_moe_cache) {
            if (e.wbuf0 == wbuf0 && e.wbuf0_base == wbuf0->base_addr &&
                e.structural_hash == g.structural_hash &&
                e.attn_norm0_data == g.layers[0].attn_norm_w->data &&
                e.first_fa_k_buf == fa_k_buf &&
                e.first_gdn_s_buf == gdn_s_buf &&
                e.first_sc_s_buf == sc_s_buf &&
                e.n_layers == g.layers.size() &&
                e.opt_fused_swiglu == ctx.opt_fused_swiglu &&
                e.aux != nullptr) {
                layers_ptr = &e.layers;
                aux_ptr = e.aux;
                batch.n_gdn_layers = e.n_gdn_layers;
                batch.n_shortconv_layers = e.n_shortconv_layers;
                batch.kv_buf = e.kv_buf;
                batch.rec_buf = e.rec_buf;
                batch.gdn_conv_dim = e.gdn_conv_dim;
                batch.first_fa = first_fa;
                batch.first_gdn = first_gdn;
                batch.first_shortconv = first_sc;
                if (e.has_rec_fast && first_gdn && !first_gdn->gdn_is_replay &&
                    first_gdn->gdn_rs_in_place && first_gdn->gdn_rs_zero < 0 &&
                    !first_gdn->gdn_s_copy && first_gdn->gdn_n_seqs == 1u &&
                    e.rec_buf && e.rec_buf->gdn_conv4_shadow.valid() &&
                    e.rec_buf->gdn_conv4_shadow.device_addr() == e.gdn_conv4_base &&
                    first_gdn->gdn_rs_head < e.gdn_n_rows) {
                    rec_fast_hit = true;
                    state.gdn_n_seqs = 1u;
                    state.gdn_rs_head = first_gdn->gdn_rs_head;
                    state.gdn_conv4_base = e.gdn_conv4_base;
                    state.gdn_conv4_slot_bytes = e.gdn_conv4_slot_bytes;
                    state.gdn_rec_slot_bytes = e.gdn_rec_slot_bytes;
                    conv4_layer_offs_fast = e.gdn_conv4_layer_offs;
                }
                if (e.has_sc_fast && first_sc && first_sc->shortconv_rs_in_place &&
                    first_sc->shortconv_rs_zero < 0 && !first_sc->shortconv_s_copy &&
                    first_sc->shortconv_n_seqs == 1u && first_sc->shortconv_rs_head < e.sc_n_rows) {
                    sc_fast_hit = true;
                    state.sc_n_seqs = 1u;
                    state.sc_rs_head = first_sc->shortconv_rs_head;
                    state.sc_slot_bytes = e.sc_slot_bytes;
                    state.has_shortconv_state = true;
                }
                break;
            }
        }
    }

    if (!layers_ptr) {
        if (!layers_local.resolve(ctx, g, wbuf0, batch)) return GGML_STATUS_FAILED;
        layers_ptr = &layers_local;
    }

    if (!batch.prepare_attention(ctx, g) ||
        !batch.prepare_outputs(ctx, g) || (!ctx.use_stage_in_ion && !batch.input.prepare(ctx, g))) {
        return GGML_STATUS_FAILED;
    }
    // Single-row synthetic start-at-cell-0 zeroing requires full RecurrentBatch::prepare
    if (rec_fast_hit && g.M == 1u && ctx.host_kidxs_buf[0] == 0 &&
        first_gdn && first_gdn->gdn_ssm_states_all->ne[1] == 1) {
        rec_fast_hit = false;
    }
    if (sc_fast_hit && g.M == 1u && ctx.host_kidxs_buf[0] == 0 &&
        first_sc && first_sc->shortconv_states_all && first_sc->shortconv_states_all->ne[1] == 1) {
        sc_fast_hit = false;
    }

    // Recover recurrent history only after the inputs and output rows are ready.
    const MoeAuxPack& aux = aux_ptr ? *aux_ptr : ensure_moe_aux_pack(wbuf0, *rt, g);
    if (!rec_fast_hit) {
        if (!state.prepare(ctx, rt, batch.rec_buf, g, batch.first_gdn, batch.n_gdn_layers, batch.gdn_conv_dim)) {
            return GGML_STATUS_FAILED;
        }
    }
    if (!sc_fast_hit) {
        if (!state.prepare_shortconv(ctx, rt, batch.rec_buf, g, batch.first_shortconv, batch.n_shortconv_layers)) {
            return GGML_STATUS_FAILED;
        }
    }

    const bool need_cache_store = use_cache && (layers_ptr == &layers_local);
    if (need_cache_store) {
        SingleMoeMetaCacheEntry entry;
        entry.structural_hash = g.structural_hash;
        entry.wbuf0 = wbuf0;
        entry.wbuf0_base = wbuf0->base_addr;
        entry.attn_norm0_data = g.layers[0].attn_norm_w->data;
        entry.first_fa_k_buf = fa_k_buf;
        entry.first_gdn_s_buf = gdn_s_buf;
        entry.first_sc_s_buf = sc_s_buf;
        entry.n_layers = g.layers.size();
        entry.opt_fused_swiglu = ctx.opt_fused_swiglu;
        entry.layers = layers_local;
        entry.n_gdn_layers = batch.n_gdn_layers;
        entry.n_shortconv_layers = batch.n_shortconv_layers;
        entry.kv_buf = batch.kv_buf;
        entry.rec_buf = batch.rec_buf;
        entry.gdn_conv_dim = batch.gdn_conv_dim;
        entry.aux = &aux;
        if (batch.n_gdn_layers > 0 && !state.gdn_is_replay && first_gdn) {
            entry.has_rec_fast = true;
            entry.gdn_conv4_base = state.gdn_conv4_base;
            entry.gdn_conv4_slot_bytes = state.gdn_conv4_slot_bytes;
            entry.gdn_rec_slot_bytes = state.gdn_rec_slot_bytes;
            entry.gdn_n_rows = static_cast<uint32_t>(std::max<int64_t>(1, first_gdn->gdn_ssm_states_all->ne[1]));
            entry.gdn_conv4_layer_offs.resize(g.layers.size(), 0);
            for (size_t i = 0, gi = 0; i < g.layers.size(); ++i) {
                if (g.layers[i].is_gdn) entry.gdn_conv4_layer_offs[i] = state.gdn_conv4_layer_offs[gi++];
            }
        }
        if (batch.n_shortconv_layers > 0 && state.has_shortconv_state && first_sc && first_sc->shortconv_states_all) {
            entry.has_sc_fast = true;
            entry.sc_slot_bytes = state.sc_slot_bytes;
            entry.sc_n_rows = static_cast<uint32_t>(std::max<int64_t>(1, first_sc->shortconv_states_all->ne[1]));
        }
        std::lock_guard<std::mutex> lk(g_single_moe_cache_mu);
        const size_t slot = g_single_moe_cache_next++ % g_single_moe_cache.size();
        g_single_moe_cache[slot] = std::move(entry);
        layers_ptr = &g_single_moe_cache[slot].layers;
    }

    MoeRequest request{ctx, g, rt, wbuf0, *layers_ptr, batch, state, aux};
    if (rec_fast_hit) {
        request.gdn_conv4_layer_offs = std::move(conv4_layer_offs_fast);
    } else {
        request.gdn_conv4_layer_offs.resize(g.layers.size());
        for (size_t i = 0, gi = 0; i < g.layers.size(); ++i) {
            if (g.layers[i].is_gdn) request.gdn_conv4_layer_offs[i] = state.gdn_conv4_layer_offs[gi++];
        }
    }
    request.gdn_conv4_run_base = state.gdn_conv4_base + uint64_t(state.gdn_rs_head) * state.gdn_conv4_slot_bytes;
    request.gdn_rec_run_base = (batch.rec_buf ? batch.rec_buf->base_addr : 0ULL)
                               + uint64_t(state.gdn_rs_head) * state.gdn_rec_slot_bytes;
    request.sc_rec_run_base = (batch.rec_buf && state.has_shortconv_state)
                                  ? (batch.rec_buf->base_addr + uint64_t(state.sc_rs_head) * state.sc_slot_bytes)
                                  : 0ULL;
    batch.prepare_rope(ctx, layers_ptr->rotary_dim);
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
        (batch.n_shortconv_layers == 0 || state.sc_n_seqs == g.M) &&
        (has_full_head || is_stage_output);

    // At high occupancy grouping equal experts wins over repeated reads.
    // Use the one-launch route only for sparse small batches by default.
    const bool cb_gather = verify || (eligible_moe_cb_decode && !env_flag("CV84X6_MOE_CB_HOST_TOPK") &&
        !env_flag("CV84X6_MOE_NO_CB_GATHER") && (env_flag("CV84X6_MOE_CB_GATHER") ||
        (g.M <= 4 && std::all_of(g.layers.begin(), g.layers.end(), [&](const auto& l) {
            return !l.is_moe || uint64_t(g.M) * l.moe.top_k * 2 < l.moe.n_experts;
        }))));
    const bool m1_gather = (g.M == 1u) && (
        (g.has_output_norm && g.has_lm_head && g.n_outputs == 1u) ||
        is_stage_output ||
        (!g.h_nextn_dev && !state.gdn_is_replay &&
         (g.n_outputs == 0u ||
          (g.has_output_norm && !g.has_lm_head && g.n_outputs == 1u && batch.outids_identity))));
    if ((m1_gather || cb_gather) &&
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
