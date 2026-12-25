#include "request.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"

#include <cstring>

namespace cv84x6::backend {

ggml_status HcRequest::prefill() {
    if (!use_qsa_sparse) {
        if (scratch.rope.diagonal_mask) {
            constexpr size_t kDiagFloats =
                static_cast<size_t>(GqaAttentionConfig::kMaskTile) * GqaAttentionConfig::kMaskTile;
            const size_t mb = kDiagFloats * sizeof(float);
            ctx.ensure_ion(ctx.rope_mask_ion, static_cast<size_t>(scratch.rope.mask_off + mb));
            if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
                auto* mp = reinterpret_cast<float*>(
                    static_cast<uint8_t*>(ctx.rope_mask_ion.map()) + scratch.rope.mask_off);
                detail::fill_diagonal_mask(mp);
                ctx.rope_mask_ion.flush(static_cast<size_t>(scratch.rope.mask_off), mb);
            } else {
                std::vector<float> dmask(kDiagFloats);
                detail::fill_diagonal_mask(dmask.data());
                ctx.rope_mask_ion.upload(dmask.data(), mb, static_cast<size_t>(scratch.rope.mask_off));
            }
        } else {
            std::vector<float> hmask(static_cast<size_t>(M) * kv_bucket_full);
            build_exact_qsa_dense_mask(0u, M, kv_bucket_full, hmask.data());
            const size_t mb = hmask.size() * sizeof(float);
            ctx.ensure_ion(ctx.rope_mask_ion, static_cast<size_t>(scratch.rope.mask_off + mb));
            if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
                std::memcpy(static_cast<uint8_t*>(ctx.rope_mask_ion.map()) + scratch.rope.mask_off, hmask.data(), mb);
                ctx.rope_mask_ion.flush(static_cast<size_t>(scratch.rope.mask_off), mb);
            } else {
                ctx.rope_mask_ion.upload(hmask.data(), mb, static_cast<size_t>(scratch.rope.mask_off));
            }
        }
    }

    const bool use_direct_mmap_moe = ctx.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD");
    const bool wave_split_en = !env_flag("CV84X6_MOE_NO_WAVE_SPLIT");
    const bool static_shexp_en = !env_flag("CV84X6_MOE_NO_STATIC_SHEXP");
    const bool vec_s4 = (M >= 8u) && !env_flag("CV84X6_MOE_NO_VEC_SCATTER") && !env_flag("CV84X6_MOE_NO_BATCH_SCATTER");
    const bool cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZB");
    const uint32_t wave_div = static_cast<uint32_t>(std::clamp(env_int("CV84X6_MOE_WAVE_DIV", 4), 2, 16));
    HcPrefill opts{use_direct_mmap_moe, wave_split_en, static_shexp_en, vec_s4, cb_zb,
                   MultiCoreCmdBuffer(rt->topology()), env_flag("CV84X6_GDN_FP32_STATE"), wave_div};
    opts.prefill_selection.assign(n_layers, 0u);
    if (M >= 64u && g.hidden_size >= 1024u && !env_flag("CV84X6_MOE_NO_SELECT_ROWS")) {
        for (size_t i = 0; i < n_layers; ++i) {
            const auto& moe = g.layers[i].moe;
            if ((moe.gating_func == MoeGatingFunc::Softmax || moe.gating_func == MoeGatingFunc::Sigmoid) &&
                aux.layers[i].exp_probs_b_host.empty() && moe.top_k && moe.top_k <= 16u &&
                moe.n_experts >= 64u && moe.n_experts <= 1024u) {
                opts.prefill_selection[i] = moe.top_k;
                opts.prefill_iota_off = align_up_sz(static_cast<size_t>(M) * graph.max_experts * 4u, 64u);
            }
        }
    }
    if (opts.prefill_iota_off) {
        std::vector<uint32_t> iota(graph.max_experts);
        for (uint32_t e = 0; e < iota.size(); ++e) iota[e] = e;
        ctx.ensure_ion(ctx.router_ion, opts.prefill_iota_off + iota.size() * sizeof(uint32_t));
        ctx.router_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), opts.prefill_iota_off);
    }
    opts.linear_write = all_same_stream && scratch.fa_kv_write_runs.size() == 1u &&
        scratch.fa_kv_write_runs[0].tok_start == 0u && scratch.fa_kv_write_runs[0].tok_len == M;
    opts.equal_multistream_write = false;
    if (!all_same_stream && history.gdn_n_seqs >= 2u && history.gdn_n_seqs <= GqaAttentionConfig::kMaxTagStreams &&
        (M % history.gdn_n_seqs) == 0u) {
        const uint32_t n_tps = M / history.gdn_n_seqs;
        opts.equal_multistream_write = true;
        for (uint32_t s = 0; s < history.gdn_n_seqs && opts.equal_multistream_write; ++s) {
            const uint64_t cell0 = static_cast<uint64_t>(ctx.host_kidxs_buf[s * n_tps]);
            if ((cell0 % graph.max_seq) + n_tps > graph.max_seq) {
                opts.equal_multistream_write = false;
                break;
            }
            for (uint32_t t = 1u; t < n_tps; ++t) {
                if (static_cast<uint64_t>(ctx.host_kidxs_buf[s * n_tps + t]) != cell0 + t) {
                    opts.equal_multistream_write = false;
                    break;
                }
            }
        }
    }
    const bool can_cache_prefill = (opts.linear_write || opts.equal_multistream_write) && !use_qsa_sparse;
    if (can_cache_prefill) {
        auto* plan = prefill_plan(opts);
        run_cached(opts, plan);
    } else if (!sparse_prefill(opts)) {
        return GGML_STATUS_FAILED;
    }
    return publish_prefill();
}

BackendContext::SparseKey HcRequest::gdn_key(const HcPrefill& opts, size_t i) {
    const uint32_t sk = (i < opts.prefill_selection.size()) ? opts.prefill_selection[i] : 0u;
    return BackendContext::SparseKey{
        g.structural_hash, i, M, history.gdn_n_seqs, history.gdn_conv4_slot_bytes, history.gdn_rec_slot_bytes,
        history.gdn_conv4_layer_offs[i], opts.gdn_fp32_p, scratch.q4_base, sk, opts.prefill_iota_off};
}

BackendContext::SparseKey HcRequest::shexp_key(size_t i) {
    return BackendContext::SparseKey{
        g.structural_hash, i, M, scratch.neuron.norm, scratch.moe_base + scratch.moe.shexp_swiglu,
        scratch.moe_base + scratch.moe.shexp_out, scratch.moe_base + scratch.moe.shexp_gate_f, 0x53484558ULL};
}

uint16_t HcRequest::emit_hc_prefix(MultiCoreCmdBuffer& cmd, size_t i) {
    const auto& l = g.layers[i];
    uint16_t msg = 0x18;
    const bool fuse_prev = (i > 0u && !l.ple.active);
    if (fuse_prev) {
        HcCombineConfig cc;
        cc.M = M;
        cc.hidden_size = g.hidden_size;
        cc.hc_mult = g.hc_mult;
        cc.tag_act = kTagActNeuron;
        cc.offset_res_hc = scratch.q4_base + scratch.hc.hc_res;
        cc.offset_block_out = scratch.neuron.hidden;
        cc.offset_inject = scratch.q4_base + scratch.hc.hc_inj;
        cc.offset_res_out = scratch.q4_base + scratch.hc.hc_res;
        cc.fuse_next_rmsnorm = true;
        cc.next_rms_eps = l.hc_attn.rms_eps;
        cc.tag_next_norm_w = kTagLayerWeights;
        cc.offset_next_norm_w = wbuf0->offset_of(l.hc_attn.w_norm);
        cc.offset_next_xn = scratch.q4_base + scratch.hc.hc_xn;
        cc.emit_end_barrier = true;
        cc.barrier_msg_id = msg++;
        emit_hc_combine_4core(cmd, cc);
    }
    HcMixConfig mc;
    mc.M = M;
    mc.has_inject = true;
    mc.skip_grouped_rmsnorm = fuse_prev;
    mc.tag_act = kTagActNeuron;
    mc.offset_res_hc = scratch.q4_base + scratch.hc.hc_res;
    mc.offset_xn = scratch.q4_base + scratch.hc.hc_xn;
    mc.offset_lo = scratch.q4_base + scratch.hc.hc_lo;
    mc.offset_gate = scratch.q4_base + scratch.hc.hc_gate;
    mc.offset_mixed = scratch.neuron.norm;
    mc.offset_inject = scratch.q4_base + scratch.hc.hc_inj;
    mc.emit_end_barrier = true;
    mc.base_msg_id = msg;
    bind_hc_mix_weights(l.hc_attn, wbuf0, mc);
    emit_hc_mix_4core(cmd, mc);
    msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 6u) & 0x3Fu));

    return msg;
}

void HcRequest::emit_gdn(MultiCoreCmdBuffer& cmd, size_t i, const HcPrefill& opts) {
    const auto& l = g.layers[i];
    uint16_t msg = emit_hc_prefix(cmd, i);
    emit_qwen4_gdn_attn_4core(cmd, l, M, g.hidden_size, scratch.neuron, wbuf0, graph.rec_buf,
                              aux.layers[i], history.gdn_conv4_layer_offs[i],
                              history.gdn_n_seqs, history.gdn_conv4_slot_bytes, history.gdn_rec_slot_bytes, msg);
    const uint32_t sk = (i < opts.prefill_selection.size()) ? opts.prefill_selection[i] : 0u;
    emit_qwen4_post_attn_to_router_4core(cmd, g, i, M, scratch.neuron, scratch.hc, scratch.q4_base,
                                         wbuf0, aux, /*emit_wo=*/false, msg, nullptr, false,
                                         sk, opts.prefill_iota_off);
}

} // namespace cv84x6::backend
