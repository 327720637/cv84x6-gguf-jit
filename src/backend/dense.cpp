#include "dense.hpp"
#include "dense_request.hpp"

namespace cv84x6::backend {

ggml_status execute_matched_dense_graph(BackendContext& ctx, const MatchedLlmGraph& g) {
    const bool prof = ctx.profile;
    const bool is_dec_fast = (g.M == 1u && g.has_output_norm && g.has_lm_head && g.n_outputs == 1u);
    auto tp0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;

    // Verify all weights reside in the same weight buffer (standard llama.cpp single-GPU allocation)
    for (const auto& l : g.layers) {
        if (l.attn_norm_w->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
        if (l.w_down->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
    }
    if (g.has_lm_head && g.lm_head_w->buffer != g.layers[0].attn_norm_w->buffer) {
        return GGML_STATUS_FAILED;
    }

    DenseRequest request{ctx, g, rt, wbuf0, prof, is_dec_fast};
    return request.run(tp0);
}

ggml_status DenseRequest::run(std::chrono::steady_clock::time_point tp0) {
    for (const auto& l : g.layers) batch.observe(l);
    if (!batch.prepare_attention(ctx, g) ||
        !state.prepare(ctx, rt, batch.rec_buf, g, batch.first_gdn, batch.n_gdn_layers, batch.gdn_conv_dim)) {
        return GGML_STATUS_FAILED;
    }
    pack_conv_weights();
    if (prof) {
        double dt = us_since(tp0);
        if (is_dec_fast) ctx.prof.dec_meta_us += dt;
        else ctx.prof.pp_meta_us += dt;
        tp0 = std::chrono::steady_clock::now();
    }
    if (!ctx.use_stage_in_ion) {
        if (!batch.input.prepare(ctx, g)) return GGML_STATUS_FAILED;
    }
    if (prof) {
        double dt = us_since(tp0);
        if (is_dec_fast) ctx.prof.dec_embd_us += dt;
        else ctx.prof.pp_embd_us += dt;
    }
    if (!batch.prepare_outputs(ctx, g)) return GGML_STATUS_FAILED;
    const uint32_t rotary_dim_fa = (batch.first_fa->rope.n_dims > 0)
                                       ? static_cast<uint32_t>(batch.first_fa->rope.n_dims)
                                       : batch.first_fa->head_dim;
    batch.prepare_rope(ctx, rotary_dim_fa);
    ctx.begin_logits_generation();

    const bool is_stage_output =
        !g.has_output_norm && !g.has_lm_head &&
        (g.final_hidden_tensor != nullptr || ctx.stage_output_keep_in_ion);
    const bool is_single_seq_verify =
        (g.M >= 2u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (batch.n_kv_streams == 1u) &&
        (batch.n_gdn_layers == 0 || (state.gdn_n_seqs == 1u && batch.first_gdn->gdn_n_seq_tokens == g.M));
    const bool eligible_batched_decode =
        (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (((batch.n_kv_streams == 1u || batch.graph_fa_tps == 1u) && (batch.n_gdn_layers == 0 || state.gdn_n_seqs == g.M)) ||
         is_single_seq_verify) &&
        ((g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && batch.outids_identity) ||
         is_stage_output);
    return eligible_batched_decode ? decode(is_single_seq_verify) : prefill();
}

void DenseRequest::pack_conv_weights() {
    if (batch.n_gdn_layers > 0) {
        // Pack all GDN transposed conv_w [4, conv_dim] into one contiguous ION buffer (Tag 16)
        const uint64_t pack_key = 0xCAFEBABE00000000ULL ^ g.structural_hash;
        {
            std::lock_guard<std::mutex> lk(wbuf0->mu);
            const size_t per_w = align_up_sz(4ULL * batch.gdn_conv_dim * sizeof(float), 4096u);
            auto it = wbuf0->transposed_conv_w.find(pack_key);
            if (it == wbuf0->transposed_conv_w.end()) {
                IonBuffer packed_ib = rt->alloc_ion(batch.n_gdn_layers * per_w);
                std::vector<float> raw(4ULL * batch.gdn_conv_dim);
                std::vector<float> tmaj(4ULL * batch.gdn_conv_dim);
                size_t gi = 0;
                for (const auto& l : g.layers) {
                    if (!l.is_gdn) continue;
                    wbuf0->read_raw(wbuf0->offset_of(l.gdn_conv_w), raw.data(), raw.size() * sizeof(float));
                    for (uint32_t c = 0; c < batch.gdn_conv_dim; ++c) {
                        for (uint32_t k = 0; k < 4u; ++k) {
                            tmaj[static_cast<size_t>(k) * batch.gdn_conv_dim + c] = raw[static_cast<size_t>(c) * 4u + k];
                        }
                    }
                    packed_ib.upload(tmaj.data(), tmaj.size() * sizeof(float), gi * per_w);
                    ++gi;
                }
                gdn_conv_w_base = packed_ib.device_addr();
                wbuf0->transposed_conv_w.emplace(pack_key, std::move(packed_ib));
            } else {
                gdn_conv_w_base = it->second.device_addr();
            }
            for (size_t gi = 0; gi < batch.n_gdn_layers; ++gi) {
                gdn_conv_w_offs.push_back(gi * per_w);
            }
        }
    }
}

void DenseRequest::bind_recurrent(MultiFullnetRequest& req) const {
    if (!batch.n_gdn_layers) return;

    const uint64_t gdn_conv4_run_base = state.gdn_conv4_base + static_cast<uint64_t>(state.gdn_rs_head) * state.gdn_conv4_slot_bytes;
    const uint64_t gdn_rec_run_base =
        (batch.rec_buf ? batch.rec_buf->base_addr : 0ULL) + static_cast<uint64_t>(state.gdn_rs_head) * state.gdn_rec_slot_bytes;
    const uint64_t gdn_spk_run_base =
        (state.gdn_is_replay && batch.rec_buf) ? (batch.rec_buf->base_addr + static_cast<uint64_t>(state.gdn_rs_head) * state.gdn_spk_slot_bytes) : 0ULL;
    const uint64_t gdn_spv_run_base =
        (state.gdn_is_replay && batch.rec_buf) ? (batch.rec_buf->base_addr + static_cast<uint64_t>(state.gdn_rs_head) * state.gdn_spv_slot_bytes) : 0ULL;
    const uint64_t gdn_spgb_run_base =
        (state.gdn_is_replay && batch.rec_buf) ? (batch.rec_buf->base_addr + static_cast<uint64_t>(state.gdn_rs_head) * state.gdn_spgb_slot_bytes) : 0ULL;

    req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
    req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
    req.inputs.push_back({gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
    if (state.gdn_is_replay) {
        req.inputs.push_back({gdn_spk_run_base, make_tagged_addr(kTagGdnSpk, 0), 0});
        req.inputs.push_back({gdn_spv_run_base, make_tagged_addr(kTagGdnSpv, 0), 0});
        req.inputs.push_back({gdn_spgb_run_base, make_tagged_addr(kTagGdnSpgb, 0), 0});
    }
}

} // namespace cv84x6::backend
