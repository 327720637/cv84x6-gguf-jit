#include "request.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

void HcRequest::run_cached(HcPrefill& opts, CachedMoePrefillAttnPlan* pplan) {
    const uint64_t kv_w_shift_p = opts.linear_write ? (scratch.fa_kv_write_runs[0].cell_offset * graph.head_dim * 2ULL) : 0ULL;
    const uint32_t ms_tps = opts.equal_multistream_write ? (M / history.gdn_n_seqs) : 0u;
    auto make_cached_attn_req = [&](size_t idx) {
        MultiFullnetRequest req;
        req.num_cores = nc;
        const bool is_g = g.layers[idx].is_gdn;
        if (is_g) req = pplan->q4_gdn_cmds[idx]->request;
        else pplan->attn_router_cmds[idx]->fill_request(req);
        if (!is_g && opts.equal_multistream_write) {
            req.inputs = make_base_inputs(false, false, false, true, false);
            for (uint32_t s = 0; s < history.gdn_n_seqs; ++s) {
                const uint64_t cell0 = static_cast<uint64_t>(ctx.host_kidxs_buf[s * ms_tps]);
                const uint64_t s_off = (cell0 / graph.max_seq) * graph.kv_stream_bytes;
                const uint64_t local_c = cell0 % graph.max_seq;
                req.inputs.push_back({graph.kv_buf->base_addr + s_off,
                                      make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                req.inputs.push_back({graph.kv_buf->base_addr + s_off + local_c * graph.head_dim * 2ULL,
                                      make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
            }
        } else {
            req.inputs = make_base_inputs(!is_g, is_g, false, true, false, kv_w_shift_p);
        }
        return req;
    };

    // Kick off HcInit (+ optional PLE if layer 0) + Layer 0 Attn+Router on TPU coprocessor FIFO!
    {
        MultiFullnetRequest hreq;
        hreq.num_cores = nc;
        pplan->q4_hc_init_cmd.fill_request(hreq);
        hreq.inputs = make_base_inputs(false, false, false, false, false);
        rt->launch_async(hreq);
        ctx.stats.multi_fullnet_launches++;
        if (g.layers[0].ple.active && pplan->q4_ple_cmd.storage.valid()) {
            MultiFullnetRequest preq;
            preq.num_cores = nc;
            pplan->q4_ple_cmd.fill_request(preq);
            preq.inputs = make_base_inputs(false, false, true, false, false);
            rt->launch_async(preq);
            ctx.stats.multi_fullnet_launches++;
        }
        rt->launch_sync(make_cached_attn_req(0u));
        ctx.stats.multi_fullnet_launches++;
    }

    std::vector<float> rscores(static_cast<size_t>(M) * graph.max_experts);
    std::vector<uint16_t> k_raw_h;
    for (size_t i = 0; i < n_layers; ++i) {
        const auto& l = g.layers[i];
        const auto& mw = graph.moe_w[i];

        // 1. Launch static SharedExp_i IMMEDIATELY (overlaps NPU SharedExp with Host QSA mirror + CPU routing + Wave 0 JIT!)
        const bool launched_sh = opts.static_shexp_en && mw.has_shared && pplan->shexp_cmds[i];
        if (launched_sh) {
            MultiFullnetRequest sreq;
            sreq.num_cores = nc;
            pplan->shexp_cmds[i]->fill_request(sreq);
            sreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            sreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            rt->launch_async(sreq);
            ctx.stats.multi_fullnet_launches++;
        }

        // Update host QSA mirror right after FA layer i finishes (overlapped with SharedExp_i on NPU!)
        if (!l.is_gdn && l.qsa.active) {
            k_raw_h.resize(static_cast<size_t>(M) * graph.idx_head_dim);
            const size_t kb = k_raw_h.size() * sizeof(uint16_t);
            if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
                ctx.neuron_ion.invalidate(static_cast<size_t>(scratch.q4_base + scratch.hc.qsa_kraw), kb);
                std::memcpy(k_raw_h.data(),
                            static_cast<const uint8_t*>(ctx.neuron_ion.map()) + scratch.q4_base + scratch.hc.qsa_kraw, kb);
            } else {
                ctx.neuron_ion.download(k_raw_h.data(), kb, static_cast<size_t>(scratch.q4_base + scratch.hc.qsa_kraw));
            }
            ctx.qsa_idx_mirrors[l.qsa.idx_cache].last_pool_cells.clear();
            update_qsa_idx_cache_layer(ctx, l, M, graph.max_seq, graph.n_kv_streams,
                                       k_raw_h.data(), graph.host_idx_k_idxs.data(),
                                       graph.host_new_pool_idxs.data(), graph.host_new_pool_rep.data(),
                                       graph.host_new_pool_pos.data(), graph.n_new_pools, ctx.qsa_rope_table);
        }

        // 2. Host Top-K routing + bucketing (fast selected path when on-chip Top-K ran)
        const float* scores_ptr = nullptr;
        const uint32_t select_k = (i < opts.prefill_selection.size()) ? opts.prefill_selection[i] : 0u;
        const size_t sc_cnt = static_cast<size_t>(M) * (select_k ? (2u * select_k + 1u) : l.moe.n_experts);
        const size_t rb = sc_cnt * sizeof(float);
        if (ctx.opt_mmap_ion && ctx.router_ion.is_mapped()) {
            ctx.router_ion.invalidate(0, rb);
            scores_ptr = static_cast<const float*>(ctx.router_ion.map());
        } else {
            rscores.resize(sc_cnt);
            ctx.router_ion.download(rscores.data(), rb, 0);
            scores_ptr = rscores.data();
        }
        MoeRoutingParams rp;
        rp.n_experts = l.moe.n_experts;
        rp.top_k = l.moe.top_k;
        rp.gating_func = l.moe.gating_func;
        rp.normalize_weights = l.moe.normalize_weights;
        rp.norm_eps = l.moe.norm_eps;
        rp.clamp_min = l.moe.clamp_min;
        rp.weights_scale = l.moe.weights_scale;
        const bool probs_on_npu = (rp.gating_func == MoeGatingFunc::Softmax ||
                                   rp.gating_func == MoeGatingFunc::Sigmoid);
        const float* bias_p = aux.layers[i].exp_probs_b_host.empty()
                                  ? nullptr
                                  : aux.layers[i].exp_probs_b_host.data();
        MoeRouteResult route = select_k
                                   ? moe_route_selected(scores_ptr, M, rp, 2048u)
                                   : moe_route_tokens(scores_ptr, M, rp, probs_on_npu, bias_p, 2048u);

        MoeFfnPrefillConfig pc;
        pc.M = M;
        pc.hidden_size = g.hidden_size;
        pc.ffn_exp_size = l.moe.ffn_exp_size;
        pc.group_size = mw.group_size;
        pc.gate_bits = mw.gate_bits;
        pc.gate_sym_zp = mw.gate_sym_zp;
        pc.up_bits = mw.up_bits;
        pc.up_sym_zp = mw.up_sym_zp;
        pc.down_bits = mw.down_bits;
        pc.down_sym_zp = mw.down_sym_zp;
        pc.tag_weights = kTagLayerWeights;
        pc.base_gate_w = mw.gate_w; pc.base_gate_q = mw.gate_q; pc.stride_gate = mw.stride_gate;
        pc.base_up_w   = mw.up_w;   pc.base_up_q   = mw.up_q;   pc.stride_up   = mw.stride_up;
        pc.base_down_w = mw.down_w; pc.base_down_q = mw.down_q; pc.stride_down = mw.stride_down;
        pc.gate_sliced = mw.gate_sliced;
        pc.up_sliced   = mw.up_sliced;
        pc.down_sliced = mw.down_sliced;
        pc.has_shared_expert = mw.has_shared;
        pc.has_shared_gate = mw.has_shared_gate;
        pc.ffn_shexp_size = l.moe.ffn_shexp_size;
        pc.shexp_gate_bits = mw.sh_gate_bits;
        pc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
        pc.shexp_up_bits = mw.sh_up_bits;
        pc.shexp_up_sym_zp = mw.sh_up_sym_zp;
        pc.shexp_down_bits = mw.sh_down_bits;
        pc.shexp_down_sym_zp = mw.sh_down_sym_zp;
        pc.offset_shexp_gate_w = mw.sh_gate_w; pc.offset_shexp_gate_q = mw.sh_gate_q;
        pc.offset_shexp_up_w   = mw.sh_up_w;   pc.offset_shexp_up_q   = mw.sh_up_q;
        pc.offset_shexp_down_w = mw.sh_down_w; pc.offset_shexp_down_q = mw.sh_down_q;
        pc.offset_shexp_gate_inp = mw.sh_gate_inp;
        pc.shared_gate_bf16 = mw.sh_gate_bf16;
        pc.tag_act = kTagActNeuron;
        pc.offset_norm_x = scratch.neuron.norm;
        pc.offset_hidden = scratch.neuron.hidden;
        pc.offset_packed_in = scratch.moe_base + scratch.moe.packed_in;
        pc.offset_packed_swiglu = scratch.moe_base + scratch.moe.packed_swiglu;
        pc.offset_packed_out = scratch.moe_base + scratch.moe.packed_out;
        pc.offset_shexp_swiglu = scratch.moe_base + scratch.moe.shexp_swiglu;
        pc.offset_shexp_out = scratch.moe_base + scratch.moe.shexp_out;
        pc.offset_shexp_gate_f = scratch.moe_base + scratch.moe.shexp_gate_f;
        if (opts.vec_s4) upload_moe_routes(ctx, route, scratch.moe_base, scratch.moe, pc);
        pc.emit_shared_expert = !launched_sh;
        pc.vectorize_scatter_64lane = opts.vec_s4;
        pc.cross_bucket_zero_bubble = opts.cb_zb;
        pc.fuse_residual_add = false;
        pc.emit_start_barrier = false;
        pc.emit_end_barrier = true;
        pc.base_msg_id = 0x18;

        auto queue_next_stage = [&](const MultiFullnetRequest& final_moe_req) {
            rt->launch_async(final_moe_req);
            ctx.stats.multi_fullnet_launches++;
            if (i + 1u < n_layers) {
                if (g.layers[i + 1u].ple.active && pplan->q4_ple_cmd.storage.valid()) {
                    MultiFullnetRequest preq;
                    preq.num_cores = nc;
                    pplan->q4_ple_cmd.fill_request(preq);
                    preq.inputs = make_base_inputs(false, false, true, false, false);
                    rt->launch_async(preq);
                    ctx.stats.multi_fullnet_launches++;
                }
                rt->launch_sync(make_cached_attn_req(i + 1u));
                ctx.stats.multi_fullnet_launches++;
            } else {
                MultiFullnetRequest lreq;
                lreq.num_cores = nc;
                pplan->q4_last_combine_cmd.fill_request(lreq);
                lreq.inputs = make_base_inputs(false, false, false, false, false);
                rt->launch_sync(lreq);
                ctx.stats.multi_fullnet_launches++;
            }
        };

        const bool do_wave_split = opts.wave_split_en && (route.buckets.size() >= 16u);
        if (do_wave_split) {
            const uint32_t split_idx = static_cast<uint32_t>(
                std::max<size_t>(2u, route.buckets.size() / opts.wave_div));
            MoeFfnPrefillConfig w0 = pc;
            w0.bucket_begin = 0u;
            w0.bucket_end = split_idx;
            w0.emit_stage1_gather = true;
            w0.emit_stage4_scatter = false;
            MultiFullnetRequest req0;
            assemble_moe_wave(opts, 0, w0, route, req0);
            rt->launch_async(req0);
            ctx.stats.multi_fullnet_launches++;

            MoeFfnPrefillConfig w1 = pc;
            w1.bucket_begin = split_idx;
            w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
            w1.emit_stage1_gather = false;
            w1.emit_shared_expert = false;
            w1.emit_stage4_scatter = true;
            MultiFullnetRequest req1;
            assemble_moe_wave(opts, 1, w1, route, req1);
            queue_next_stage(req1);
        } else {
            MultiFullnetRequest mreq;
            assemble_moe_wave(opts, static_cast<int>(i & 1u), pc, route, mreq);
            queue_next_stage(mreq);
        }
    }
}

} // namespace cv84x6::backend
