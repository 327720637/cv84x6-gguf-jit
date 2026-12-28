#include "request.hpp"
#include "expert_gather.hpp"

#include <algorithm>

namespace cv84x6::backend {

// Optional isolated profiling. Warm-ups and repeats are deliberately
// excluded from the request launch counters.

void MoeRequest::profile_gather(CachedMoeOnChipPlan* plan, uint32_t p2_tn, uint32_t local_c0, double total_ms) {
    if (!state.gdn_is_replay && g.M == 1 && env_int("CV84X6_MOE_WATERFALL", 0) >= 2 && !ctx.probed_onchip && local_c0 >= 8u) {
        const uint64_t kv_read_base = batch.kv_buf->base_addr + (ctx.host_kidxs_buf[0] / batch.max_seq) * batch.kv_stream_bytes;
        const uint64_t kv_write_base = (kv_read_base + uint64_t(local_c0) * batch.first_fa->head_dim * 2ULL) & ~255ULL;
        ctx.probed_onchip = true;
        auto bench_cmd = [&](const MultiCoreCmdBuffer& cbuf, const MultiFullnetRequest& base_req, int reps) -> double {
            detail::StaticProgram up = detail::StaticProgram::upload(*rt, cbuf, ctx.opt_mmap_ion);
            MultiFullnetRequest rq = base_req;
            up.fill_request(rq);
            rt->launch_sync(rq);
            double best_us = 1e18;
            for (int r = 0; r < reps; ++r) {
                auto ts0 = std::chrono::steady_clock::now();
                rt->launch_sync(rq);
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
                if (us < best_us) best_us = us;
            }
            return best_us;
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
        } else if (batch.n_shortconv_layers > 0 && state.has_shortconv_state) {
            brq.inputs.push_back({sc_rec_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
        }
        // A probe reruns lm_head with synthetic activations. Keep the
        // pending graph result intact until GGML materializes its logits.
        IonBuffer probe_logits;
        if (ctx.logits_ion.size() > 0) {
            probe_logits = rt->alloc_ion(ctx.logits_ion.size());
            brq.outputs.push_back({probe_logits.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        }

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
            if (resolve_head_weight_meta(g.lm_head_w, hb, hmeta)) {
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

        if (env_int("CV84X6_MOE_WATERFALL", 0) >= 3) {
            size_t gdn_i = n_layers, fa_i = n_layers;
            for (size_t i = 0; i < n_layers; ++i) {
                if (g.layers[i].is_gdn && gdn_i == n_layers) gdn_i = i;
                if (!g.layers[i].is_gdn && !g.layers[i].is_shortconv && fa_i == n_layers) fa_i = i;
            }
            auto sub_pure = [&](double raw) { return std::max(0.0, raw - launch_ovh_us); };
            if (gdn_i < n_layers) {
                auto cb0 = make_cb();
                cb0.fa_n_streams = 1u;
                cb0.gdn_n_seqs = state.gdn_n_seqs;
                cb0.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
                cb0.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
                TransformerLayerConfig tcfg;
                fill_moe_attn_layer_cfg(ctx, g, gdn_i, 1u, plan->kv_bucket, batch.max_seq,
                                        layers.n_heads, layers.n_kv_heads, layers.head_dim, layers.rotary_dim,
                                        plan->neuron_layout, plan->rope_layout, wbuf0, batch.kv_buf, batch.rec_buf,
                                        aux, gdn_conv4_layer_offs[gdn_i], cb0, tcfg);
                tcfg.gdn_conv_w_tag = 13u;
                tcfg.weights.conv_w = aux.layers[gdn_i].gdn_conv_w_off;
                tcfg.skip_start_barrier = false;

                auto run_tcfg = [&](auto fn, int reps) {
                    MultiCoreCmdBuffer c(rt->topology());
                    uint16_t m = 0x18;
                    fn(c, m);
                    c.finalize();
                    return sub_pure(bench_cmd(c, brq, reps));
                };
                const double gdn_full = run_tcfg([&](MultiCoreCmdBuffer& c, uint16_t& m) {
                    emit_transformer_attn_and_resnorm_4core(c, tcfg, m);
                }, 10);
                const double gdn_rms = run_tcfg([&](MultiCoreCmdBuffer& c, uint16_t& m) {
                    RmsNormConfig rn;
                    rn.M = 1u; rn.hidden = g.hidden_size; rn.eps = tcfg.rms_eps;
                    rn.tag_input = kTagActNeuron; rn.offset_input = plan->neuron_layout.proj_tmp;
                    rn.tag_weight = kTagLayerWeights; rn.offset_weight = tcfg.weights.attn_norm_w;
                    rn.tag_output = kTagActNeuron; rn.offset_output = plan->neuron_layout.norm;
                    rn.emit_end_barrier = true; rn.barrier_msg_id = m++;
                    emit_rmsnorm_4core(c, rn);
                }, 20);
                const uint32_t gdn_key_dim = tcfg.gdn_num_k_heads * tcfg.gdn_head_dim;
                const uint32_t gdn_val_dim = tcfg.gdn_num_v_heads * tcfg.gdn_head_dim;
                const uint32_t gdn_conv_dim = 2u * gdn_key_dim + gdn_val_dim;
                const double gdn_qkvz = run_tcfg([&](MultiCoreCmdBuffer& c, uint16_t& m) {
                    Dq2MultiMatMulConfig multi;
                    multi.M = 1u; multi.K = g.hidden_size;
                    multi.tag_input = kTagActNeuron; multi.offset_input = plan->neuron_layout.norm;
                    multi.emit_barriers = false;
                    multi.projs = {
                        {gdn_conv_dim, tcfg.quant.group_size, tcfg.quant.qkv_bits, false,
                         kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                         plan->neuron_layout.gdn_qkv, tcfg.weights.qkv_q, tcfg.weights.qkv_w, kSlotGdnQkvProj,
                         false, 9, 0, 0, 0, tcfg.quant.qkv_sym_zp},
                        {gdn_val_dim, tcfg.quant.group_size, tcfg.quant.z_bits, false,
                         kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                         plan->neuron_layout.gdn_z, tcfg.weights.z_q, tcfg.weights.z_w, kSlotGdnZProj,
                         false, 9, 0, 0, 0, tcfg.quant.z_sym_zp},
                    };
                    emit_dq2_multi_matmul_4core(c, multi);
                    c.emit_all_cores_barrier(m++);
                }, 10);
                const double gdn_ab = run_tcfg([&](MultiCoreCmdBuffer& c, uint16_t& m) {
                    if (tcfg.gdn_alpha_is_bf16) {
                        Bf16MatMulConfig mm;
                        mm.M = 1u; mm.K = g.hidden_size; mm.N = tcfg.gdn_num_v_heads;
                        mm.tag_input = kTagActNeuron; mm.offset_input = plan->neuron_layout.norm;
                        mm.tag_output = kTagActNeuron; mm.offset_output = plan->neuron_layout.gdn_alpha;
                        mm.tag_weight = tcfg.gdn_aux_bf16_tag; mm.offset_weight = tcfg.weights.alpha_w;
                        mm.emit_barriers = false;
                        emit_bf16_matmul_4core(c, mm);
                    }
                    if (tcfg.gdn_beta_is_bf16) {
                        Bf16MatMulConfig mm;
                        mm.M = 1u; mm.K = g.hidden_size; mm.N = tcfg.gdn_num_v_heads;
                        mm.tag_input = kTagActNeuron; mm.offset_input = plan->neuron_layout.norm;
                        mm.tag_output = kTagActNeuron; mm.offset_output = plan->neuron_layout.gdn_beta;
                        mm.tag_weight = tcfg.gdn_aux_bf16_tag; mm.offset_weight = tcfg.weights.beta_w;
                        mm.emit_barriers = false;
                        emit_bf16_matmul_4core(c, mm);
                    }
                    c.emit_all_cores_barrier(m++);
                }, 20);
                const double gdn_core = run_tcfg([&](MultiCoreCmdBuffer& c, uint16_t& m) {
                    GdnCoreConfig gdn;
                    gdn.M = 1u; gdn.num_k_heads = tcfg.gdn_num_k_heads; gdn.num_v_heads = tcfg.gdn_num_v_heads;
                    gdn.head_dim = tcfg.gdn_head_dim; gdn.conv_kernel = tcfg.gdn_conv_kernel; gdn.rms_eps = tcfg.rms_eps;
                    gdn.tag_act = kTagActNeuron;
                    gdn.offset_qkv = plan->neuron_layout.gdn_qkv; gdn.offset_z = plan->neuron_layout.gdn_z;
                    gdn.offset_alpha = plan->neuron_layout.gdn_alpha; gdn.offset_beta = plan->neuron_layout.gdn_beta;
                    gdn.offset_conv_buf = plan->neuron_layout.gdn_conv_buf; gdn.offset_qkv_act = plan->neuron_layout.gdn_qkv_act;
                    gdn.offset_gb_buf = plan->neuron_layout.gdn_gb_buf; gdn.offset_o_buf = plan->neuron_layout.gdn_o_buf;
                    gdn.offset_out = plan->neuron_layout.attn_out;
                    gdn.tag_weights = kTagLayerWeights; gdn.tag_conv_w = tcfg.gdn_conv_w_tag;
                    gdn.offset_conv_w = tcfg.weights.conv_w; gdn.offset_neg_a = tcfg.weights.neg_a;
                    gdn.offset_dt_bias = tcfg.weights.dt_bias; gdn.offset_ssm_norm = tcfg.weights.ssm_norm_w;
                    gdn.tag_conv_state = kTagGdnConvState; gdn.tag_rec_state = kTagGdnRecState;
                    gdn.offset_conv_state = tcfg.gdn_conv_layer_offset; gdn.offset_rec_state = tcfg.gdn_rec_layer_offset;
                    gdn.offset_wy_const = plan->neuron_layout.gdn_wy_const;
                    gdn.n_seqs = tcfg.gdn_n_seqs;
                    gdn.conv_state_slot_stride = tcfg.gdn_conv_slot_stride;
                    gdn.rec_state_slot_stride = tcfg.gdn_rec_slot_stride;
                    gdn.rec_state_bf16 = tcfg.gdn_rec_state_bf16;
                    gdn.emit_end_barrier = true; gdn.barrier_msg_id = m++;
                    emit_gdn_core_4core(c, gdn);
                }, 10);
                const double gdn_out = run_tcfg([&](MultiCoreCmdBuffer& c, uint16_t& m) {
                    Dq2MatMulConfig mm;
                    mm.M = 1u; mm.K = gdn_val_dim; mm.N = g.hidden_size;
                    mm.group_size = tcfg.quant.group_size; mm.weight_bits = tcfg.quant.ssm_out_bits;
                    mm.sym_zp_bf16 = tcfg.quant.ssm_out_sym_zp;
                    mm.tag_input = kTagActNeuron; mm.offset_input = plan->neuron_layout.attn_out;
                    mm.tag_output = kTagActNeuron; mm.offset_output = plan->neuron_layout.proj_tmp;
                    mm.tag_weight = kTagLayerWeights; mm.offset_weight = tcfg.weights.ssm_out_w;
                    mm.tag_scale_zp = kTagLayerWeights; mm.offset_scale_zp = tcfg.weights.ssm_out_q;
                    mm.emit_barriers = false;
                    emit_dq2_matmul_4core(c, mm);
                    c.emit_all_cores_barrier(m++);
                }, 10);
                const double gdn_resn = run_tcfg([&](MultiCoreCmdBuffer& c, uint16_t& m) {
                    ResidualRmsNormConfig rrn;
                    rrn.M = 1u; rrn.hidden = g.hidden_size; rrn.eps = g.layers[gdn_i].ffn_norm_eps;
                    rrn.tag_a = kTagActNeuron; rrn.tag_b = kTagActNeuron;
                    rrn.tag_weight = kTagLayerWeights;
                    rrn.tag_hidden_out = kTagActNeuron; rrn.tag_norm_out = kTagActNeuron;
                    rrn.offset_a = plan->neuron_layout.proj_tmp; rrn.offset_b = plan->neuron_layout.proj_tmp;
                    rrn.offset_weight = tcfg.weights.ffn_norm_w;
                    rrn.offset_hidden_out = plan->neuron_layout.proj_tmp; rrn.offset_norm_out = plan->neuron_layout.norm;
                    rrn.emit_end_barrier = true; rrn.barrier_msg_id = m++;
                    emit_residual_rmsnorm_4core(c, rrn);
                }, 20);
                std::fprintf(stderr,
                             "[cv84x6-moe-wf3-gdn] x%zu: full=%.1fus(%.2fms) | rms=%.1fus qkv+z=%.1fus "
                             "a+b=%.1fus gdn_core=%.1fus ssm_out=%.1fus resnorm=%.1fus (sum=%.1fus)\n",
                             batch.n_gdn_layers, gdn_full, gdn_full * batch.n_gdn_layers / 1000.0,
                             gdn_rms, gdn_qkvz, gdn_ab, gdn_core, gdn_out, gdn_resn,
                             gdn_rms + gdn_qkvz + gdn_ab + gdn_core + gdn_out + gdn_resn);
            }
            if (fa_i < n_layers) {
                auto cb0 = make_cb();
                cb0.fa_n_streams = 1u;
                TransformerLayerConfig tcfg;
                fill_moe_attn_layer_cfg(ctx, g, fa_i, 1u, plan->kv_bucket, batch.max_seq,
                                        layers.n_heads, layers.n_kv_heads, layers.head_dim, layers.rotary_dim,
                                        plan->neuron_layout, plan->rope_layout, wbuf0, batch.kv_buf, batch.rec_buf,
                                        aux, gdn_conv4_layer_offs[fa_i], cb0, tcfg);
                tcfg.skip_start_barrier = false;
                auto run_tcfg = [&](auto fn, int reps) {
                    MultiCoreCmdBuffer c(rt->topology());
                    uint16_t m = 0x18;
                    fn(c, m);
                    c.finalize();
                    return sub_pure(bench_cmd(c, brq, reps));
                };
                const size_t n_fa = n_layers - batch.n_gdn_layers;
                const uint32_t q_dim = tcfg.n_heads * tcfg.head_dim;
                const uint32_t q_proj_dim = tcfg.attn_output_gate ? (q_dim * 2u) : q_dim;
                const uint32_t kv_dim = tcfg.n_kv_heads * tcfg.head_dim;
                const double fa_full = run_tcfg([&](MultiCoreCmdBuffer& c, uint16_t& m) {
                    emit_transformer_attn_and_resnorm_4core(c, tcfg, m);
                }, 10);
                const double fa_qkv = run_tcfg([&](MultiCoreCmdBuffer& c, uint16_t& m) {
                    Dq2MultiMatMulConfig multi;
                    multi.M = 1u; multi.K = g.hidden_size;
                    multi.tag_input = kTagActNeuron; multi.offset_input = plan->neuron_layout.norm;
                    multi.emit_barriers = false;
                    multi.projs = {
                        {q_proj_dim, tcfg.quant.group_size, tcfg.quant.q_bits, false,
                         kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                         plan->neuron_layout.q, tcfg.weights.q_q, tcfg.weights.q_w, kSlotQProj,
                         false, 9, 0, 0, 0, tcfg.quant.q_sym_zp},
                        {kv_dim, tcfg.quant.group_size, tcfg.quant.k_bits, false,
                         kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                         plan->neuron_layout.k, tcfg.weights.k_q, tcfg.weights.k_w, kSlotKProj,
                         false, 9, 0, 0, 0, tcfg.quant.k_sym_zp},
                        {kv_dim, tcfg.quant.group_size, tcfg.quant.v_bits, false,
                         kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                         plan->neuron_layout.v, tcfg.weights.v_q, tcfg.weights.v_w, kSlotVProj,
                         false, 9, 0, 0, 0, tcfg.quant.v_sym_zp},
                    };
                    emit_dq2_multi_matmul_4core(c, multi);
                    c.emit_all_cores_barrier(m++);
                }, 10);
                const double fa_gqa = run_tcfg([&](MultiCoreCmdBuffer& c, uint16_t& m) {
                    GqaAttentionConfig ac;
                    ac.M = 1u; ac.kv_bucket = plan->kv_bucket; ac.max_seq = batch.max_seq;
                    ac.n_heads = tcfg.n_heads; ac.n_kv_heads = tcfg.n_kv_heads;
                    ac.head_dim = tcfg.head_dim; ac.rotary_dim = tcfg.rotary_dim;
                    ac.has_qk_norm = tcfg.has_qk_norm; ac.qk_norm_post_rope = tcfg.qk_norm_post_rope;
                    ac.attn_output_gate = tcfg.attn_output_gate;
                    ac.rms_eps = tcfg.rms_eps;
                    ac.tag_q = kTagActNeuron; ac.offset_q = plan->neuron_layout.q;
                    ac.tag_k = kTagActNeuron; ac.offset_k = plan->neuron_layout.k;
                    ac.tag_v = kTagActNeuron; ac.offset_v = plan->neuron_layout.v;
                    ac.tag_out = kTagActNeuron; ac.offset_out = plan->neuron_layout.attn_out;
                    ac.tag_qk_norm_w = kTagLayerWeights;
                    ac.offset_q_norm_w = tcfg.weights.q_norm_w; ac.offset_k_norm_w = tcfg.weights.k_norm_w;
                    ac.tag_rope_mask = kTagRopeMask;
                    ac.offset_rope_cos = plan->rope_layout.cos_off; ac.offset_rope_sin = plan->rope_layout.sin_off;
                    ac.offset_attn_mask = plan->rope_layout.mask_off;
                    ac.tag_kv_k_read = kTagKvKRead; ac.tag_kv_v_read = kTagKvVRead;
                    ac.tag_kv_k_write = kTagKvKWrite; ac.tag_kv_v_write = kTagKvVWrite;
                    ac.offset_kv_k_read = tcfg.kv_k_layer_offset; ac.offset_kv_v_read = tcfg.kv_v_layer_offset;
                    ac.offset_kv_k_write = tcfg.kv_k_layer_offset; ac.offset_kv_v_write = tcfg.kv_v_layer_offset;
                    ac.offset_splitk_scratch = plan->neuron_layout.fa_splitk;
                    ac.kv_ready_msg_id = m++;
                    ac.splitk_ready_msg_id = m++;
                    ac.emit_end_barrier = true; ac.barrier_msg_id = m++;
                    emit_gqa_attention_4core(c, ac);
                }, 10);
                const double fa_out = run_tcfg([&](MultiCoreCmdBuffer& c, uint16_t& m) {
                    Dq2MatMulConfig mm;
                    mm.M = 1u; mm.K = q_dim; mm.N = g.hidden_size;
                    mm.group_size = tcfg.quant.group_size; mm.weight_bits = tcfg.quant.o_bits;
                    mm.sym_zp_bf16 = tcfg.quant.o_sym_zp;
                    mm.tag_input = kTagActNeuron; mm.offset_input = plan->neuron_layout.attn_out;
                    mm.tag_output = kTagActNeuron; mm.offset_output = plan->neuron_layout.proj_tmp;
                    mm.tag_weight = kTagLayerWeights; mm.offset_weight = tcfg.weights.o_w;
                    mm.tag_scale_zp = kTagLayerWeights; mm.offset_scale_zp = tcfg.weights.o_q;
                    mm.emit_barriers = false;
                    emit_dq2_matmul_4core(c, mm);
                    c.emit_all_cores_barrier(m++);
                }, 10);
                std::fprintf(stderr,
                             "[cv84x6-moe-wf3-fa] x%zu kv_bkt=%u: full=%.1fus(%.2fms) | "
                             "qkv=%.1fus fa_gqa=%.1fus o_proj=%.1fus\n",
                             n_fa, plan->kv_bucket, fa_full, fa_full * n_fa / 1000.0,
                             fa_qkv, fa_gqa, fa_out);
            }
        }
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
            if (resolve_head_weight_meta(g.lm_head_w, hb, hmeta)) {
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
