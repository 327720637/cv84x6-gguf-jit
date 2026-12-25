#include "request.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"

#include <algorithm>

namespace cv84x6::backend {

void HcRequest::assemble_moe_wave(HcPrefill& opts, int buf_slot, const MoeFfnPrefillConfig& wpc,
                                  const MoeRouteResult& route, MultiFullnetRequest& out_req) {
    auto& bdc_pool = ctx.moe_prefill_bdc[buf_slot];
    auto& gdma_pool = ctx.moe_prefill_gdma[buf_slot];
    out_req = MultiFullnetRequest{};
    out_req.num_cores = nc;
    out_req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    out_req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    if (opts.use_direct_mmap_moe) {
        std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
        estimate_moe_ffn_prefill_bytes(wpc, route, bdc_cap, gdma_cap, nc);
        for (uint32_t c = 0; c < nc; ++c) {
            ctx.ensure_ion(bdc_pool[c], std::max<size_t>(bdc_cap[c], 65536u));
            ctx.ensure_ion(gdma_pool[c], std::max<size_t>(gdma_cap[c], 65536u));
            opts.moe_cmd.core(c).bind_external_buffers(
                static_cast<uint8_t*>(bdc_pool[c].map()), bdc_pool[c].size(),
                static_cast<uint8_t*>(gdma_pool[c].map()), gdma_pool[c].size());
        }
        emit_moe_ffn_prefill_4core(
            opts.moe_cmd, wpc, route, /*finalize_in_workers=*/true,
            [&](uint32_t c, size_t b_sz, size_t g_sz) {
                bdc_pool[c].flush(0, b_sz);
                gdma_pool[c].flush(0, g_sz);
            });
        for (uint32_t c = 0; c < nc; ++c) {
            const size_t b_sz = opts.moe_cmd.core(c).bdc_size();
            const size_t g_sz = opts.moe_cmd.core(c).gdma_size();
            out_req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
            out_req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
            out_req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(opts.moe_cmd.core(c).bdc_cmd_count()),
                static_cast<int32_t>(opts.moe_cmd.core(c).gdma_cmd_count()),
                static_cast<uint32_t>(b_sz),
                static_cast<uint32_t>(g_sz),
            });
            opts.moe_cmd.core(c).unbind_external_buffers();
        }
    } else {
        for (uint32_t c = 0; c < nc; ++c) opts.moe_cmd.core(c).unbind_external_buffers();
        opts.moe_cmd.reset();
        emit_moe_ffn_prefill_4core(opts.moe_cmd, wpc, route, /*finalize_in_workers=*/true);
        std::array<size_t, kCoreNum> bdc_off{}, gdma_off{};
        size_t total_pack = 0;
        for (uint32_t c = 0; c < nc; ++c) {
            total_pack = align_up_sz(total_pack, 256u);
            bdc_off[c] = total_pack;
            total_pack += opts.moe_cmd.core(c).bdc_size();
            total_pack = align_up_sz(total_pack, 256u);
            gdma_off[c] = total_pack;
            total_pack += opts.moe_cmd.core(c).gdma_size();
        }
        total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
        if (ctx.host_cmd_pack_buf.size() < total_pack) ctx.host_cmd_pack_buf.resize(total_pack);
        uint8_t* dst = ctx.host_cmd_pack_buf.data();
        for (uint32_t c = 0; c < nc; ++c) {
            std::memcpy(dst + bdc_off[c], opts.moe_cmd.core(c).bdc_data(), opts.moe_cmd.core(c).bdc_size());
            std::memcpy(dst + gdma_off[c], opts.moe_cmd.core(c).gdma_data(), opts.moe_cmd.core(c).gdma_size());
        }
        auto& packed_ion = ctx.moe_prefill_cmd_packed[buf_slot];
        ctx.ensure_ion(packed_ion, std::max<size_t>(total_pack, 256ULL * 1024ULL));
        packed_ion.upload(dst, total_pack, 0);
        const uint64_t cmd_base = packed_ion.device_addr();
        for (uint32_t c = 0; c < nc; ++c) {
            out_req.bdc_cmd_addrs[c] = cmd_base + bdc_off[c];
            out_req.gdma_cmd_addrs[c] = cmd_base + gdma_off[c];
            out_req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(opts.moe_cmd.core(c).bdc_cmd_count()),
                static_cast<int32_t>(opts.moe_cmd.core(c).gdma_cmd_count()),
                static_cast<uint32_t>(opts.moe_cmd.core(c).bdc_size()),
                static_cast<uint32_t>(opts.moe_cmd.core(c).gdma_size()),
            });
        }
    }
}

void HcRequest::run_experts(HcPrefill& opts, size_t i, std::vector<float>& rscores_fallback) {
    const auto& l = g.layers[i];
    const auto& mw = graph.moe_w[i];
    // C. Launch Static SharedExp_i ASYNC immediately to overlap with CPU routing + Wave 0 JIT!
    ProgramPtr sh_keepalive;
    const bool launched_sh = opts.static_shexp_en && mw.has_shared;
    if (launched_sh) {
        sh_keepalive = get_cached_aux(shexp_key(i), [&](MultiCoreCmdBuffer& cmd) {
            const auto sc = shared_expert_config(g, i, mw, M, scratch.neuron, scratch.moe);
            emit_moe_shared_expert_prefill_4core(cmd, sc);
        });
        auto sreq = sh_keepalive->request;
        sreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        sreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        rt->launch_async(sreq);
        ctx.stats.multi_fullnet_launches++;
    }

    // Route tokens directly from mapped router_ion (zero copy) & Execute Bucketed Sparse MoE FFN!
    const float* scores_ptr = nullptr;
    const uint32_t select_k = (i < opts.prefill_selection.size()) ? opts.prefill_selection[i] : 0u;
    const size_t sc_cnt = static_cast<size_t>(M) * (select_k ? (2u * select_k + 1u) : l.moe.n_experts);
    {
        const size_t rb = sc_cnt * sizeof(float);
        if (ctx.opt_mmap_ion && ctx.router_ion.is_mapped()) {
            ctx.router_ion.invalidate(0, rb);
            scores_ptr = static_cast<const float*>(ctx.router_ion.map());
        } else {
            rscores_fallback.resize(sc_cnt);
            ctx.router_ion.download(rscores_fallback.data(), rb, 0);
            scores_ptr = rscores_fallback.data();
        }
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

    // Emit Bucketed MoE FFN via 4-thread direct-mapped-ION + 2-Wave Async Overlap + TPU coprocessor FIFO chaining!
    {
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

        // Next stage uses cached static buffers (never touches moe_prefill_bdc[0/1] until its own sync!)
        const bool can_chain_async = (i + 1u == n_layers) || g.layers[i + 1u].is_gdn || opts.linear_write;
        auto dispatch_final_moe = [&](const MultiFullnetRequest& req) {
            if (can_chain_async) rt->launch_async(req);
            else rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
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
            dispatch_final_moe(req1);
        } else {
            MultiFullnetRequest mreq;
            assemble_moe_wave(opts, static_cast<int>(i & 1u), pc, route, mreq);
            dispatch_final_moe(mreq);
        }
    }
}

} // namespace cv84x6::backend
