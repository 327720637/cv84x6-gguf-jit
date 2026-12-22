#include "request.hpp"
#include "expert_gather.hpp"

#include <algorithm>

namespace cv84x6::backend {

// Optional isolated profiling. Warm-ups and repeats are deliberately
// excluded from the request launch counters.

void MoeRequest::profile_gather(CachedMoeOnChipPlan* plan, uint32_t p2_tn, uint32_t local_c0, double total_ms) {
    if (!state.gdn_is_replay && g.M == 1 && env_int("CV84X6_MOE_WATERFALL", 0) >= 2 && !ctx.probed_onchip && local_c0 >= 8u) {
        const uint64_t kv_read_base = batch.kv_buf->base_addr + (ctx.host_kidxs_buf[0] / batch.max_seq) * batch.kv_stream_bytes;
        const uint64_t kv_write_base = kv_read_base + uint64_t(local_c0) * batch.first_fa->head_dim * 2ULL;
        ctx.probed_onchip = true;
        auto bench_cmd = [&](const MultiCoreCmdBuffer& cbuf, const MultiFullnetRequest& base_req, int reps) -> double {
            detail::StaticProgram up = detail::StaticProgram::upload(*rt, cbuf, ctx.opt_mmap_ion);
            MultiFullnetRequest rq = base_req;
            up.fill_request(rq);
            rt->launch_sync(rq);
            auto ts0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) rt->launch_sync(rq);
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
            return us / reps;
        };
        MultiFullnetRequest brq;
        brq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        brq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        brq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        brq.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
        brq.inputs.push_back({kv_read_base, make_tagged_addr(kTagKvKRead, 0), 0});
        brq.inputs.push_back({kv_read_base, make_tagged_addr(kTagKvVRead, 0), 0});
        brq.inputs.push_back({kv_write_base, make_tagged_addr(kTagKvKWrite, 0), 0});
        brq.inputs.push_back({kv_write_base, make_tagged_addr(kTagKvVWrite, 0), 0});
        if (batch.n_gdn_layers > 0) {
            brq.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            brq.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
        }
        // A probe reruns lm_head with synthetic activations. Keep the
        // pending graph result intact until GGML materializes its logits.
        auto probe_logits = rt->alloc_ion(ctx.logits_ion.size());
        brq.outputs.push_back({probe_logits.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});

        const uint64_t moe_base = plan->neuron_layout.total_bytes;
        double launch_ovh_us = 0.0, rtk_us = 0.0, moe_full_us = 0.0, moe_routed_us = 0.0, head_us = 0.0;
        {
            MultiCoreCmdBuffer noop(rt->topology());
            noop.emit_all_cores_barrier(0x18);
            noop.finalize();
            launch_ovh_us = bench_cmd(noop, brq, 20);
        }
        {
            const auto& l = g.layers[layers.first_moe_idx];
            const auto& ao = aux.layers[layers.first_moe_idx];
            MultiCoreCmdBuffer rc(rt->topology());
            uint16_t m = 0x18;
            MoeRouterTopKConfig rtk;
            rtk.hidden_size = g.hidden_size; rtk.n_experts = l.moe.n_experts; rtk.top_k = l.moe.top_k;
            rtk.gating_func = l.moe.gating_func; rtk.normalize_weights = l.moe.normalize_weights;
            rtk.norm_eps = l.moe.norm_eps; rtk.clamp_min = l.moe.clamp_min; rtk.weights_scale = l.moe.weights_scale;
            rtk.has_exp_probs_bias = ao.has_exp_probs_b;
            rtk.tag_input = kTagActNeuron; rtk.offset_input = plan->neuron_layout.norm;
            if (ao.router_is_bf16) {
                rtk.weight_is_quantized = false; rtk.tag_weight = 13u; rtk.offset_weight = ao.router_w_bf16_off;
            } else {
                BufferContext* tb = nullptr; RepackedTensorInfo rm;
                resolve_weight_meta(l.moe.gate_inp_w, tb, rm);
                rtk.weight_is_quantized = true; rtk.weight_bits = rm.weight_bits;
                rtk.group_size = rm.group_size; rtk.sym_zp_bf16 = rm.sym_zp_bf16;
                rtk.tag_weight = kTagLayerWeights; rtk.tag_scale_zp = kTagLayerWeights;
                rtk.offset_weight = rm.w_offset; rtk.offset_scale_zp = rm.q_offset;
            }
            rtk.tag_aux = 13u; rtk.offset_iota_u32 = aux.iota_u32_off; rtk.offset_exp_probs_bias = ao.exp_probs_b_off;
            rtk.tag_scratch = kTagActNeuron;
            rtk.offset_router_scores = moe_base + plan->moe_scratch.router_scores;
            rtk.offset_top_idx_eu = moe_base + plan->moe_scratch.top_idx_eu;
            rtk.offset_top_w_eu = moe_base + plan->moe_scratch.top_w_eu;
            emit_moe_router_topk_4core(rc, rtk, m);
            rc.finalize();
            rtk_us = bench_cmd(rc, brq, 10);
        }
        {
            const auto& l = g.layers[layers.first_moe_idx];
            const auto& mw = layers.moe_w[layers.first_moe_idx];
            auto make_omc = [&](bool with_sh) {
                MoeFfnOnChipDecodeConfig omc;
                omc.hidden_size = g.hidden_size; omc.ffn_exp_size = l.moe.ffn_exp_size;
                omc.n_experts = l.moe.n_experts; omc.top_k = l.moe.top_k;
                omc.group_size = mw.group_size;
                omc.gate_bits = mw.gate_bits; omc.up_bits = mw.up_bits; omc.down_bits = mw.down_bits;
                omc.gate_sym_zp = mw.gate_sym_zp; omc.up_sym_zp = mw.up_sym_zp; omc.down_sym_zp = mw.down_sym_zp;
                omc.tag_weights = kTagLayerWeights;
                omc.gate_sliced = mw.gate_sliced; omc.up_sliced = mw.up_sliced; omc.down_sliced = mw.down_sliced;
                omc.tag_routing = kTagActNeuron;
                omc.offset_top_idx_eu = moe_base + plan->moe_scratch.top_idx_eu;
                omc.offset_top_w_eu = moe_base + plan->moe_scratch.top_w_eu;
                omc.has_shared_expert = with_sh && mw.has_shared;
                omc.has_shared_gate = with_sh && mw.has_shared_gate;
                omc.ffn_shexp_size = l.moe.ffn_shexp_size;
                omc.shexp_gate_bits = mw.sh_gate_bits; omc.shexp_up_bits = mw.sh_up_bits; omc.shexp_down_bits = mw.sh_down_bits;
                omc.shexp_gate_sym_zp = mw.sh_gate_sym_zp; omc.shexp_up_sym_zp = mw.sh_up_sym_zp; omc.shexp_down_sym_zp = mw.sh_down_sym_zp;
                omc.tag_shexp_weights = kTagLayerWeights;
                omc.offset_shexp_gate_w = mw.sh_gate_w; omc.offset_shexp_gate_q = mw.sh_gate_q;
                omc.offset_shexp_up_w = mw.sh_up_w;     omc.offset_shexp_up_q = mw.sh_up_q;
                omc.offset_shexp_down_w = mw.sh_down_w; omc.offset_shexp_down_q = mw.sh_down_q;
                omc.offset_shexp_gate_inp = mw.sh_gate_inp;
                omc.shared_gate_bf16 = mw.sh_gate_bf16;
                omc.tag_act = kTagActNeuron;
                omc.offset_norm_x = plan->neuron_layout.norm;
                omc.offset_hidden = plan->neuron_layout.proj_tmp;
                omc.offset_moe_swiglu = moe_base + plan->moe_scratch.packed_swiglu;
                omc.offset_shexp_swiglu = moe_base + plan->moe_scratch.shexp_swiglu;
                omc.fuse_residual_add = true; omc.max_phase2_tn = p2_tn;
                return omc;
            };
            MultiCoreCmdBuffer c_full(rt->topology()), c_routed(rt->topology());
            uint16_t m1 = 0x18, m2 = 0x18;
            emit_moe_ffn_decode_onchip_4core(c_full, make_omc(true), m1); c_full.finalize();
            emit_moe_ffn_decode_onchip_4core(c_routed, make_omc(false), m2); c_routed.finalize();
            moe_full_us = bench_cmd(c_full, brq, 10);
            moe_routed_us = bench_cmd(c_routed, brq, 10);
        }
        {
            BufferContext* hb = nullptr; RepackedTensorInfo hmeta;
            if (resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                OutputHeadConfig hc;
                hc.M = 1u; hc.hidden_size = g.hidden_size; hc.vocab_size = g.vocab_size;
                hc.lm_head_bits = hmeta.weight_bits; hc.group_size = hmeta.group_size;
                hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                hc.rms_eps = g.output_norm_eps; hc.has_output_bias = (g.lm_head_b != nullptr);
                hc.tag_input = kTagActNeuron; hc.offset_input = plan->neuron_layout.proj_tmp;
                hc.tag_norm_tmp = kTagActNeuron; hc.offset_norm_tmp = plan->neuron_layout.norm;
                hc.tag_head_weights = kTagLayerWeights;
                hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                hc.offset_lm_head_w = hmeta.w_offset; hc.offset_lm_head_q = hmeta.q_offset;
                if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                hc.tag_logits = kTagLogitsOut; hc.offset_logits = 0;
                MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                head_us = bench_cmd(hcmd, brq, 5);
            }
        }
        const double pure_rtk_us = std::max(0.0, rtk_us - launch_ovh_us);
        const double pure_moe_r_us = std::max(0.0, moe_routed_us - launch_ovh_us);
        const double pure_shexp_us = std::max(0.0, moe_full_us - moe_routed_us);
        const double pure_head_us = std::max(0.0, head_us - launch_ovh_us);
        const double attn_est_ms = std::max(0.0, total_ms - (launch_ovh_us + pure_head_us +
                                                             n_layers * (pure_rtk_us + pure_moe_r_us + pure_shexp_us)) / 1000.0);
        std::fprintf(stderr,
                     "[cv84x6-moe-waterfall] M=1 ONCHIP-1LAUNCH p2tn=%u sym2b=%d: "
                     "total=%.2fms | attn+gdn_est=%.2fms | router+topk=%.1fus(x%zu=%.2fms) | "
                     "moe_gather_routed=%.1fus(x%zu=%.2fms) | shexp=%.1fus(x%zu=%.2fms) | "
                     "lm_head=%.1fus | launch_ovh=%.1fus(x1=%.2fms)\n",
                     p2_tn, env_flag("CV84X6_DISABLE_SYM_SCALE_2B") ? 0 : 1, total_ms,
                     attn_est_ms,
                     pure_rtk_us, n_layers, pure_rtk_us * n_layers / 1000.0,
                     pure_moe_r_us, n_layers, pure_moe_r_us * n_layers / 1000.0,
                     pure_shexp_us, n_layers, pure_shexp_us * n_layers / 1000.0,
                     pure_head_us, launch_ovh_us, launch_ovh_us / 1000.0);
    }
}

void MoeRequest::profile_host(CachedMoeDecodePlan* plan, const HostConfig& config, uint32_t local_c0,
                              uint64_t kv_read_base, uint64_t kv_write_base, double t_route_ms,
                              double t_gdn_steps_ms, double t_fa_steps_ms) {
    if (env_int("CV84X6_MOE_WATERFALL", 0) >= 2 && !ctx.probed_host && local_c0 >= 8u) {
        ctx.probed_host = true;
        auto bench_cmd = [&](const MultiCoreCmdBuffer& cbuf, const MultiFullnetRequest& base_req, int reps) -> double {
            detail::StaticProgram up = detail::StaticProgram::upload(*rt, cbuf, ctx.opt_mmap_ion);
            MultiFullnetRequest rq = base_req;
            up.fill_request(rq);
            rt->launch_sync(rq); // warmup
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) rt->launch_sync(rq);
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            return us / reps;
        };
        MultiFullnetRequest base_rq;
        base_rq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        base_rq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        base_rq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        base_rq.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
        base_rq.inputs.push_back({kv_read_base, make_tagged_addr(kTagKvKRead, 0), 0});
        base_rq.inputs.push_back({kv_read_base, make_tagged_addr(kTagKvVRead, 0), 0});
        base_rq.inputs.push_back({kv_write_base, make_tagged_addr(kTagKvKWrite, 0), 0});
        base_rq.inputs.push_back({kv_write_base, make_tagged_addr(kTagKvVWrite, 0), 0});
        if (batch.n_gdn_layers > 0) {
            base_rq.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            base_rq.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
        }
        base_rq.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
        // A probe reruns lm_head with synthetic activations. Keep the
        // pending graph result intact until GGML materializes its logits.
        auto probe_logits = rt->alloc_ion(ctx.logits_ion.size());
        base_rq.outputs.push_back({probe_logits.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});

        // 1. Router only
        double router_us = 0.0;
        {
            MultiCoreCmdBuffer rc(rt->topology());
            uint16_t m = 0x18;
            emit_moe_layer_router_step(rc, g, 0, 1u, plan->neuron_layout, aux, m);
            rc.finalize();
            router_us = bench_cmd(rc, base_rq, 10);
        }
        // 2. Full MoE FFN (routed + shared) vs Routed-only vs Shared-only
        double moe_full_us = 0.0, moe_routed_us = 0.0, moe_shexp_us = 0.0;
        {
            const auto& pl = g.layers[0];
            const auto& mw = layers.moe_w[0];
            MultiFullnetRequest mrq;
            mrq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            mrq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            mrq.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            std::array<uint8_t, 8> gu_t = {16, 17, 18, 19, 20, 21, 22, 23};
            std::array<uint8_t, 8> dn_t = {24, 25, 26, 27, 28, 29, 14, 15};
            for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                mrq.inputs.push_back({wbuf0->base_addr + static_cast<uint64_t>(s) * mw.stride_gate,
                                      make_tagged_addr(gu_t[s], 0), 0});
                mrq.inputs.push_back({wbuf0->base_addr + static_cast<uint64_t>(s) * mw.stride_down,
                                      make_tagged_addr(dn_t[s], 0), 0});
            }
            auto make_mc = [&](bool with_sh) {
                MoeFfnDecodeConfig mc;
                mc.hidden_size = g.hidden_size;
                mc.ffn_exp_size = pl.moe.ffn_exp_size;
                mc.group_size = mw.group_size;
                mc.gate_bits = mw.gate_bits;
                mc.up_bits = mw.up_bits;
                mc.down_bits = mw.down_bits;
                mc.gate_sym_zp = mw.gate_sym_zp;
                mc.up_sym_zp = mw.up_sym_zp;
                mc.down_sym_zp = mw.down_sym_zp;
                mc.slots.resize(pl.moe.top_k);
                for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                    mc.slots[s].tag_gate_w = gu_t[s]; mc.slots[s].tag_gate_q = gu_t[s];
                    mc.slots[s].tag_up_w = gu_t[s];   mc.slots[s].tag_up_q = gu_t[s];
                    mc.slots[s].tag_down_w = dn_t[s]; mc.slots[s].tag_down_q = dn_t[s];
                    mc.slots[s].offset_gate_w = mw.gate_w; mc.slots[s].offset_gate_q = mw.gate_q;
                    mc.slots[s].offset_up_w = mw.up_w;     mc.slots[s].offset_up_q = mw.up_q;
                    mc.slots[s].offset_down_w = mw.down_w; mc.slots[s].offset_down_q = mw.down_q;
                }
                mc.tag_routing_w = kTagRopeMask;
                mc.offset_routing_w = plan->routing_w_off;
                mc.routing_w_eu_padded = plan->routing_w_eu_padded;
                mc.has_shared_expert = with_sh && mw.has_shared;
                mc.has_shared_gate = with_sh && mw.has_shared_gate;
                mc.ffn_shexp_size = pl.moe.ffn_shexp_size;
                mc.shexp_gate_bits = mw.sh_gate_bits; mc.shexp_up_bits = mw.sh_up_bits; mc.shexp_down_bits = mw.sh_down_bits;
                mc.shexp_gate_sym_zp = mw.sh_gate_sym_zp; mc.shexp_up_sym_zp = mw.sh_up_sym_zp; mc.shexp_down_sym_zp = mw.sh_down_sym_zp;
                mc.tag_shexp_weights = kTagLayerWeights;
                mc.offset_shexp_gate_w = mw.sh_gate_w; mc.offset_shexp_gate_q = mw.sh_gate_q;
                mc.offset_shexp_up_w = mw.sh_up_w;     mc.offset_shexp_up_q = mw.sh_up_q;
                mc.offset_shexp_down_w = mw.sh_down_w; mc.offset_shexp_down_q = mw.sh_down_q;
                mc.offset_shexp_gate_inp = mw.sh_gate_inp;
                mc.shared_gate_bf16 = mw.sh_gate_bf16;
                mc.tag_act = kTagActNeuron;
                mc.offset_norm_x = plan->neuron_layout.norm;
                mc.offset_hidden = plan->neuron_layout.proj_tmp; // scratch, doesn't touch real hidden!
                mc.offset_moe_swiglu = plan->neuron_layout.total_bytes + plan->moe_scratch.packed_swiglu;
                mc.offset_shexp_swiglu = plan->neuron_layout.total_bytes + plan->moe_scratch.shexp_swiglu;
                mc.offset_ep_partial = plan->neuron_layout.total_bytes + plan->moe_scratch.ep_partial;
                mc.fuse_residual_add = true;
                mc.decode_mode = config.dec_mode;
                mc.max_phase2_tn = config.p2_tn;
                mc.emit_start_barrier = false;
                mc.emit_end_barrier = true;
                return mc;
            };
            MultiCoreCmdBuffer c_full(rt->topology()), c_routed(rt->topology());
            emit_moe_ffn_decode_4core(c_full, make_mc(true));   c_full.finalize();
            emit_moe_ffn_decode_4core(c_routed, make_mc(false)); c_routed.finalize();
            moe_full_us = bench_cmd(c_full, mrq, 10);
            moe_routed_us = bench_cmd(c_routed, mrq, 10);
            moe_shexp_us = std::max(0.0, moe_full_us - moe_routed_us);
        }
        // 3. OutputHead (OutputNorm + lm_head)
        double head_us = 0.0;
        {
            BufferContext* hb = nullptr;
            RepackedTensorInfo hmeta;
            if (resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                OutputHeadConfig hc;
                hc.M = 1u; hc.hidden_size = g.hidden_size; hc.vocab_size = g.vocab_size;
                hc.lm_head_bits = hmeta.weight_bits; hc.group_size = hmeta.group_size;
                hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                hc.rms_eps = g.output_norm_eps; hc.has_output_bias = (g.lm_head_b != nullptr);
                hc.tag_input = kTagActNeuron; hc.offset_input = plan->neuron_layout.proj_tmp;
                hc.tag_norm_tmp = kTagActNeuron; hc.offset_norm_tmp = plan->neuron_layout.norm;
                hc.tag_head_weights = kTagLayerWeights;
                hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                hc.offset_lm_head_w = hmeta.w_offset; hc.offset_lm_head_q = hmeta.q_offset;
                if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                hc.tag_logits = kTagLogitsOut; hc.offset_logits = 0;
                MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                head_us = bench_cmd(hcmd, base_rq, 5);
            }
        }
        // 4. Pure launch overhead (empty 1-barrier cmd)
        double launch_ovh_us = 0.0;
        {
            MultiCoreCmdBuffer noop(rt->topology());
            noop.emit_all_cores_barrier(0x18);
            noop.finalize();
            launch_ovh_us = bench_cmd(noop, base_rq, 20);
        }
        const size_t n_fa_layers = n_layers - batch.n_gdn_layers;
        const double pure_router_us = std::max(0.0, router_us - launch_ovh_us);
        const double pure_moe_routed_us = std::max(0.0, moe_routed_us - launch_ovh_us);
        const double pure_moe_full_us = std::max(0.0, moe_full_us - launch_ovh_us);
        const double pure_head_us = std::max(0.0, head_us - launch_ovh_us);
        const size_t gdn_steps = (batch.n_gdn_layers > 0 && g.layers[0].is_gdn) ? (batch.n_gdn_layers - 1u) : batch.n_gdn_layers;
        const size_t fa_steps = (n_fa_layers > 0 && !g.layers[0].is_gdn) ? (n_fa_layers - 1u) : n_fa_layers;
        const double per_gdn_attn_us =
            (gdn_steps > 0u) ? ((t_gdn_steps_ms * 1000.0) / gdn_steps - launch_ovh_us - pure_moe_full_us - pure_router_us) : 0.0;
        const double per_fa_attn_us =
            (fa_steps > 0u) ? ((t_fa_steps_ms * 1000.0) / fa_steps - launch_ovh_us - pure_moe_full_us - pure_router_us) : 0.0;
        std::fprintf(stderr,
                     "[cv84x6-moe-waterfall] M=1 mode=%d p2tn=%u bf16_gdn=%d: "
                     "per_layer_pure: gdn_attn=%.1fus(x%zu=%.2fms) fa_attn=%.1fus(x%zu=%.2fms) "
                     "router=%.1fus(x%zu=%.2fms) moe_routed=%.1fus(x%zu=%.2fms) "
                     "shexp=%.1fus(x%zu=%.2fms) lm_head=%.1fus host_route=%.2fms launch_ovh=%.1fus(x%zu=%.2fms)\n",
                     static_cast<int>(config.dec_mode), config.p2_tn, config.gdn_fp32 ? 0 : 1,
                     per_gdn_attn_us, batch.n_gdn_layers, per_gdn_attn_us * batch.n_gdn_layers / 1000.0,
                     per_fa_attn_us, n_fa_layers, per_fa_attn_us * n_fa_layers / 1000.0,
                     pure_router_us, n_layers, pure_router_us * n_layers / 1000.0,
                     pure_moe_routed_us, n_layers, pure_moe_routed_us * n_layers / 1000.0,
                     moe_shexp_us, n_layers, moe_shexp_us * n_layers / 1000.0,
                     pure_head_us, t_route_ms,
                     launch_ovh_us, n_layers + 1u, launch_ovh_us * (n_layers + 1u) / 1000.0);
    }
}

} // namespace cv84x6::backend
