#include "request.hpp"
#include "expert_gather.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

void MoeRequest::run_moe_prefill_chunk(const PrefillConfig& config, const std::vector<uint32_t>& tok_list,
                                       CachedMoePrefillAttnPlan* plan, const AttentionRequest& make_attn_req,
                                       const detail::PrefillRows* packed) {
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    const uint32_t kv_bucket = plan->kv_bucket;
    const uint64_t moe_base = plan->neuron_layout.total_bytes;
    ctx.ensure_ion(ctx.neuron_ion, static_cast<size_t>(moe_base + plan->moe_scratch.total_bytes));
    ctx.ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
    if (plan->prefill_iota_offset) {
        std::vector<uint32_t> iota(plan->max_experts);
        for (uint32_t e = 0; e < iota.size(); ++e) iota[e] = e;
        ctx.ensure_ion(ctx.router_ion, plan->prefill_iota_offset + iota.size() * sizeof(uint32_t));
        ctx.router_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), plan->prefill_iota_offset);
    } else {
        ctx.ensure_ion(ctx.router_ion, static_cast<size_t>(cur_M) * plan->max_experts * sizeof(float));
    }

    batch.upload_wy(ctx, plan->neuron_layout);

    // Upload chunk BF16 hidden states directly into mapped neuron_ion
    const size_t chunk_bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
    bool contiguous_toks = true;
    for (uint32_t i = 1; i < cur_M; ++i) {
        if (tok_list[i] != tok_list[0] + i) { contiguous_toks = false; break; }
    }
    if (ctx.use_stage_in_ion) {
        ctx.neuron_ion.copy_from(ctx.active_stage_in_buf(), plan->neuron_layout.hidden, 0, chunk_bytes);
        rt->sync_all();
        if (ctx.on_stage_in_consumed) ctx.on_stage_in_consumed();
    } else {
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (batch.input.use_fused_get_rows) {
                if (contiguous_toks) {
                    dequant_embd_rows_to_bf16(g.tok_embd_weight, batch.input.embd_gt, batch.input.tok_ids_ptr + tok_list[0],
                                              cur_M, g.hidden_size, g.tok_embd_scale, dst);
                } else {
                    std::vector<int32_t> gids(cur_M);
                    for (uint32_t i = 0; i < cur_M; ++i) gids[i] = batch.input.tok_ids_ptr[tok_list[i]];
                    dequant_embd_rows_to_bf16(g.tok_embd_weight, batch.input.embd_gt, gids.data(),
                                              cur_M, g.hidden_size, g.tok_embd_scale, dst);
                }
            } else if (contiguous_toks) {
                std::memcpy(dst, ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[0]) * g.hidden_size,
                            chunk_bytes);
            } else {
                for (uint32_t i = 0; i < cur_M; ++i) {
                    std::memcpy(dst + static_cast<size_t>(i) * g.hidden_size,
                                ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                                static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
                }
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, chunk_bytes);
        } else {
            std::vector<uint16_t> tmp_in(static_cast<size_t>(cur_M) * g.hidden_size);
            if (batch.input.use_fused_get_rows) {
                std::vector<int32_t> gids(cur_M);
                for (uint32_t i = 0; i < cur_M; ++i) gids[i] = batch.input.tok_ids_ptr[tok_list[i]];
                dequant_embd_rows_to_bf16(g.tok_embd_weight, batch.input.embd_gt, gids.data(),
                                          cur_M, g.hidden_size, g.tok_embd_scale, tmp_in.data());
            } else {
                for (uint32_t i = 0; i < cur_M; ++i) {
                    std::memcpy(tmp_in.data() + static_cast<size_t>(i) * g.hidden_size,
                                ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                                static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
                }
            }
            ctx.neuron_ion.upload(tmp_in.data(), chunk_bytes, plan->neuron_layout.hidden);
        }
    }

    // Fill RoPE + exact attention mask for `tok_list` directly into mapped rope_mask_ion
    std::vector<int32_t> chunk_pos;
    const int32_t* chunk_pos_ptr = nullptr;
    if (!batch.mrope_used && contiguous_toks) {
        chunk_pos_ptr = ctx.host_pos_buf.data() + tok_list[0];
    } else if (!batch.mrope_used) {
        chunk_pos.resize(cur_M);
        for (uint32_t i = 0; i < cur_M; ++i) chunk_pos[i] = ctx.host_pos_buf[tok_list[i]];
        chunk_pos_ptr = chunk_pos.data();
    } else {
        chunk_pos.resize(4u * cur_M);
        for (uint32_t axis = 0; axis < 4u; ++axis) {
            for (uint32_t i = 0; i < cur_M; ++i) {
                chunk_pos[axis * cur_M + i] = ctx.host_pos_buf[axis * g.M + tok_list[i]];
            }
        }
        chunk_pos_ptr = chunk_pos.data();
    }
    uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
    if (mapped_rope) {
        auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
        auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
        auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
        if (ctx.opt_incr_rope) {
            compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, chunk_pos_ptr, cur_M, cos_p, sin_p);
        } else {
            compute_ggml_rope_cos_sin(batch.first_fa->rope, chunk_pos_ptr, batch.freq_factors_ptr,
                                      cur_M, batch.first_fa->head_dim, cos_p, sin_p);
        }
        if (packed) {
            packed->fill(tok_list, ctx.host_mask_f16.data(), mask_p, kv_bucket,
                         reinterpret_cast<uint32_t*>(mapped_rope + plan->rope_layout.kv_rows_off));
        } else if (plan->rope_layout.diagonal_mask) detail::fill_diagonal_mask(mask_p);
        else batch.fill_mask(tok_list, kv_bucket, mask_p);
        ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
    } else {
        ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
        auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
        auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
        auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
        if (ctx.opt_incr_rope) {
            compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, chunk_pos_ptr, cur_M, cos_p, sin_p);
        } else {
            compute_ggml_rope_cos_sin(batch.first_fa->rope, chunk_pos_ptr, batch.freq_factors_ptr,
                                      cur_M, batch.first_fa->head_dim, cos_p, sin_p);
        }
        if (packed) {
            packed->fill(tok_list, ctx.host_mask_f16.data(), mask_p, kv_bucket,
                         reinterpret_cast<uint32_t*>(ctx.host_rope_buf.data() + plan->rope_layout.kv_rows_off));
        } else if (plan->rope_layout.diagonal_mask) detail::fill_diagonal_mask(mask_p);
        else batch.fill_mask(tok_list, kv_bucket, mask_p);
        ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
    }

    run_prefill_layers(config, plan, cur_M, moe_base, make_attn_req);

    // Collect output hidden states for this chunk
    if (ctx.stage_output_keep_in_ion) {
        ctx.stage_out_hidden_off = plan->neuron_layout.hidden;
    } else if (g.has_output_norm || g.has_lm_head || g.final_hidden_tensor != nullptr) {
        if (config.want_all_outputs) {
            if (contiguous_toks) {
                ctx.neuron_ion.download(
                    ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok_list[0]) * g.hidden_size,
                    static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t),
                    plan->neuron_layout.hidden);
            } else {
                std::vector<uint16_t> tmp_h(static_cast<size_t>(cur_M) * g.hidden_size);
                ctx.neuron_ion.download(tmp_h.data(), tmp_h.size() * sizeof(uint16_t),
                                        plan->neuron_layout.hidden);
                for (uint32_t i = 0; i < cur_M; ++i) {
                    std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                                tmp_h.data() + static_cast<size_t>(i) * g.hidden_size,
                                static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
                }
            }
        } else {
            for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                const int32_t tok = ctx.host_outids_buf[oi];
                for (uint32_t i = 0; i < cur_M; ++i) {
                    if (static_cast<int32_t>(tok_list[i]) == tok) {
                        ctx.neuron_ion.download(
                            ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                            g.hidden_size * sizeof(uint16_t),
                            plan->neuron_layout.hidden +
                                static_cast<size_t>(i) * g.hidden_size * sizeof(uint16_t));
                        break;
                    }
                }
            }
        }
    }
}

void MoeRequest::run_prefill_layers(const PrefillConfig& config, CachedMoePrefillAttnPlan* plan, uint32_t cur_M,
                                    uint64_t moe_base, const AttentionRequest& make_attn_req) {
    const bool do_prof = env_flag("CV84X6_MOE_PROFILE");
    const bool do_wf = env_flag("CV84X6_PREFILL_WATERFALL");
    double tp_attn0 = 0.0, tp_route = 0.0, tp_jit_w0 = 0.0, tp_jit_w1 = 0.0, tp_upload = 0.0, tp_npu = 0.0;
    double wf_gdn_ms = 0.0, wf_fa_ms = 0.0, wf_shexp_ms = 0.0, wf_moe_ms = 0.0;
    size_t wf_gdn_cnt = 0, wf_fa_cnt = 0;
    size_t tot_buckets = 0, tot_bdc_bytes = 0, tot_gdma_bytes = 0;

    // Launch Layer 0 Attention + Router
    {
        const double t0 = (do_prof || do_wf) ? now_ms() : 0.0;
        submit(make_attn_req(0));
        const double dt = (do_prof || do_wf) ? (now_ms() - t0) : 0.0;
        if (do_prof) tp_attn0 += dt;
        if (do_wf) {
            if (g.layers[0].is_gdn || g.layers[0].is_shortconv) { wf_gdn_ms += dt; ++wf_gdn_cnt; }
            else { wf_fa_ms += dt; ++wf_fa_cnt; }
        }
    }

    const float* mapped_router =
        ctx.opt_mmap_ion ? static_cast<const float*>(ctx.router_ion.map()) : nullptr;
    MultiCoreCmdBuffer moe_cmd(rt->topology());

    for (size_t i = 0; i < n_layers; ++i) {
        const auto& l = g.layers[i];
        if (!l.is_moe) {
            if (i + 1u < n_layers) {
                const double tn0 = do_prof ? now_ms() : 0.0;
                submit(make_attn_req(i + 1u));
                if (do_prof) tp_npu += now_ms() - tn0;
            }
            continue;
        }
        const auto& mw = layers.moe_w[i];
        const uint32_t E = l.moe.n_experts;

        // 1. Launch static SharedExp_i on NPU IMMEDIATELY (overlaps with CPU routing + Wave 0 assembly!)
        const bool launched_static_sh = config.static_shexp && mw.has_shared && plan->shexp_cmds[i];
        if (launched_static_sh) {
            MultiFullnetRequest sreq;
            sreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            sreq.inputs.push_back({wbuf0->base_addr + plan->shared_bases[i], make_tagged_addr(kTagLayerWeights, 0), 0});
            plan->shexp_cmds[i]->fill_request(sreq);
            if (do_wf) {
                const double ts0 = now_ms();
                submit(sreq);
                wf_shexp_ms += now_ms() - ts0;
            } else {
                enqueue(sreq);
            }
        }

        // 2. Host Top-K routing + bucketing
        const double tr0 = do_prof ? now_ms() : 0.0;
        const float* scores_ptr = nullptr;
        const uint32_t select_k = plan->prefill_selection[i];
        const size_t sc_cnt = static_cast<size_t>(cur_M) * (select_k ? 2 * select_k + 1 : E);
        if (mapped_router) {
            ctx.router_ion.invalidate(0, sc_cnt * sizeof(float));
            scores_ptr = mapped_router;
        } else {
            host_router_scores.resize(sc_cnt);
            ctx.router_ion.download(host_router_scores.data(), sc_cnt * sizeof(float), 0);
            scores_ptr = host_router_scores.data();
        }

        MoeRoutingParams rp;
        rp.n_experts = E;
        rp.top_k = l.moe.top_k;
        rp.gating_func = l.moe.gating_func;
        rp.normalize_weights = l.moe.normalize_weights;
        rp.norm_eps = l.moe.norm_eps;
        rp.clamp_min = l.moe.clamp_min;
        rp.weights_scale = l.moe.weights_scale;
        const bool npu_gated = (rp.gating_func == MoeGatingFunc::Softmax ||
                                rp.gating_func == MoeGatingFunc::Sigmoid);
        const float* bias_ptr = aux.layers[i].exp_probs_b_host.empty()
                                    ? nullptr
                                    : aux.layers[i].exp_probs_b_host.data();
        const float* dscale_ptr = aux.layers[i].down_exps_scale_host.empty()
                                      ? nullptr
                                      : aux.layers[i].down_exps_scale_host.data();
        MoeRouteResult route = select_k
            ? moe_route_selected(scores_ptr, cur_M, rp, 2048u, dscale_ptr)
            : moe_route_tokens(scores_ptr, cur_M, rp, npu_gated, bias_ptr, 2048u, dscale_ptr);
        tot_buckets += route.buckets.size();
        if (do_prof) tp_route += now_ms() - tr0;

        MoeFfnPrefillConfig pc;
        pc.M = cur_M;
        pc.hidden_size = g.hidden_size;
        pc.ffn_exp_size = l.moe.ffn_exp_size;
        pc.group_size = mw.group_size;
        pc.gate_bits = mw.gate_bits;
        pc.up_bits = mw.up_bits;
        pc.down_bits = mw.down_bits;
        pc.gate_sym_zp = mw.gate_sym_zp;
        pc.up_sym_zp = mw.up_sym_zp;
        pc.down_sym_zp = mw.down_sym_zp;
        pc.tag_weights = kTagLayerWeights;
        pc.base_gate_w = mw.gate_w;
        pc.base_gate_q = mw.gate_q;
        pc.stride_gate = mw.stride_gate;
        pc.base_up_w = mw.up_w;
        pc.base_up_q = mw.up_q;
        pc.stride_up = mw.stride_up;
        pc.base_down_w = mw.down_w;
        pc.base_down_q = mw.down_q;
        pc.stride_down = mw.stride_down;
        pc.gate_sliced = mw.gate_sliced;
        pc.up_sliced = mw.up_sliced;
        pc.down_sliced = mw.down_sliced;
        pc.has_shared_expert = mw.has_shared;
        pc.has_shared_gate = mw.has_shared_gate;
        pc.ffn_shexp_size = l.moe.ffn_shexp_size;
        pc.shexp_gate_bits = mw.sh_gate_bits;
        pc.shexp_up_bits = mw.sh_up_bits;
        pc.shexp_down_bits = mw.sh_down_bits;
        pc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
        pc.shexp_up_sym_zp = mw.sh_up_sym_zp;
        pc.shexp_down_sym_zp = mw.sh_down_sym_zp;
        pc.offset_shexp_gate_w = mw.sh_gate_w;
        pc.offset_shexp_gate_q = mw.sh_gate_q;
        pc.offset_shexp_up_w = mw.sh_up_w;
        pc.offset_shexp_up_q = mw.sh_up_q;
        pc.offset_shexp_down_w = mw.sh_down_w;
        pc.offset_shexp_down_q = mw.sh_down_q;
        pc.offset_shexp_gate_inp = mw.sh_gate_inp;
        pc.shared_gate_bf16 = mw.sh_gate_bf16;
        pc.tag_act = kTagActNeuron;
        pc.offset_norm_x = plan->neuron_layout.norm;
        pc.offset_hidden = plan->neuron_layout.hidden;
        pc.offset_packed_in = moe_base + plan->moe_scratch.packed_in;
        pc.offset_packed_swiglu = moe_base + plan->moe_scratch.packed_swiglu;
        pc.offset_packed_out = moe_base + plan->moe_scratch.packed_out;
        pc.offset_shexp_swiglu = moe_base + plan->moe_scratch.shexp_swiglu;
        pc.offset_shexp_out = moe_base + plan->moe_scratch.shexp_out;
        pc.offset_shexp_gate_f = moe_base + plan->moe_scratch.shexp_gate_f;
        if (config.vec_s4 && cur_M >= 8u && !env_flag("CV84X6_MOE_NO_BATCH_SCATTER")) {
            upload_moe_routes(ctx, route, moe_base, plan->moe_scratch, pc);
        }
        pc.emit_shared_expert = !launched_static_sh;
        pc.vectorize_scatter_64lane = config.vec_s4;
        pc.cross_bucket_zero_bubble = config.cb_zb;
        pc.fuse_residual_add = true;
        pc.emit_start_barrier = false;
        pc.emit_end_barrier = true;
        pc.base_msg_id = 0x18;
        pc.glu_act = l.moe.glu_act;
        pc.glu_alpha = l.moe.glu_alpha;
        pc.glu_limit = l.moe.glu_limit;
        if (l.moe.gate_up_exps_b) {
            pc.has_gate_exps_bias = true;
            pc.has_up_exps_bias = true;
            pc.tag_exps_bias = kTagLayerWeights;
            pc.offset_gate_exps_bias = wbuf0->offset_of(l.moe.gate_up_exps_b);
            pc.offset_up_exps_bias = pc.offset_gate_exps_bias + static_cast<uint64_t>(l.moe.ffn_exp_size) * 4ULL;
            pc.gate_exps_bias_stride = static_cast<uint64_t>(l.moe.ffn_exp_size) * 8ULL;
            pc.up_exps_bias_stride = static_cast<uint64_t>(l.moe.ffn_exp_size) * 8ULL;
        } else {
            if (l.moe.gate_exps_b) {
                pc.has_gate_exps_bias = true;
                pc.tag_exps_bias = kTagLayerWeights;
                pc.offset_gate_exps_bias = wbuf0->offset_of(l.moe.gate_exps_b);
            }
            if (l.moe.up_exps_b) {
                pc.has_up_exps_bias = true;
                pc.tag_exps_bias = kTagLayerWeights;
                pc.offset_up_exps_bias = wbuf0->offset_of(l.moe.up_exps_b);
            }
        }
        if (l.moe.down_exps_b) {
            pc.has_down_exps_bias = true;
            pc.tag_exps_bias = kTagLayerWeights;
            pc.offset_down_exps_bias = wbuf0->offset_of(l.moe.down_exps_b);
        }

        // 3. Wave-split CPU/NPU async overlap when >= 16 buckets:
        //    Wave 0 (slot 0): Gather + first 1/4 buckets by default -> launch_async IMMEDIATELY!
        //    Wave 1 (slot 1): remaining buckets + 64-lane Batched Scatter-Reduce built WHILE NPU runs Wave 0!
        //    Next layer Attn_{i+1}+Router_{i+1} is queued directly onto TPU coprocessor FIFO ring behind Wave 1!
        const bool do_wave_split = config.wave_split_en && (route.buckets.size() >= 16u);
        if (do_wave_split) {
            const uint32_t split_idx = static_cast<uint32_t>(
                std::max<size_t>(2u, route.buckets.size() / config.wave_div));
            MoeFfnPrefillConfig w0 = pc;
            w0.bucket_begin = 0u;
            w0.bucket_end = split_idx;
            w0.emit_stage1_gather = true;
            w0.emit_stage4_scatter = false;

            MultiFullnetRequest req0;
            assemble_wave(0, w0, route, moe_cmd, req0,
                                      tp_jit_w0, tp_upload, tot_bdc_bytes, tot_gdma_bytes, do_prof);
            enqueue(req0);

            MoeFfnPrefillConfig w1 = pc;
            w1.bucket_begin = split_idx;
            w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
            w1.emit_stage1_gather = false;
            w1.emit_shared_expert = false;
            w1.emit_stage4_scatter = true;

            MultiFullnetRequest req1;
            assemble_wave(1, w1, route, moe_cmd, req1,
                                      tp_jit_w1, tp_upload, tot_bdc_bytes, tot_gdma_bytes, do_prof);
            const double tn0 = (do_prof || do_wf) ? now_ms() : 0.0;
            if (do_wf) {
                submit(req1);
                wf_moe_ms += now_ms() - tn0;
                if (i + 1u < n_layers) {
                    const double ta0 = now_ms();
                    submit(make_attn_req(i + 1u));
                    const double dta = now_ms() - ta0;
                    if (g.layers[i + 1u].is_gdn || g.layers[i + 1u].is_shortconv) { wf_gdn_ms += dta; ++wf_gdn_cnt; }
                    else { wf_fa_ms += dta; ++wf_fa_cnt; }
                }
            } else if (i + 1u < n_layers) {
                submit_pair(req1, [&] { return make_attn_req(i + 1u); });
            } else {
                submit(req1);
            }
            if (do_prof) tp_npu += now_ms() - tn0;
        } else {
            MultiFullnetRequest mreq;
            assemble_wave(static_cast<int>(i & 1u), pc, route, moe_cmd, mreq,
                                      tp_jit_w0, tp_upload, tot_bdc_bytes, tot_gdma_bytes, do_prof);
            const double tn0 = (do_prof || do_wf) ? now_ms() : 0.0;
            if (do_wf) {
                submit(mreq);
                wf_moe_ms += now_ms() - tn0;
                if (i + 1u < n_layers) {
                    const double ta0 = now_ms();
                    submit(make_attn_req(i + 1u));
                    const double dta = now_ms() - ta0;
                    if (g.layers[i + 1u].is_gdn || g.layers[i + 1u].is_shortconv) { wf_gdn_ms += dta; ++wf_gdn_cnt; }
                    else { wf_fa_ms += dta; ++wf_fa_cnt; }
                }
            } else if (i + 1u < n_layers) {
                submit_pair(mreq, [&] { return make_attn_req(i + 1u); });
            } else {
                submit(mreq);
            }
            if (do_prof) tp_npu += now_ms() - tn0;
        }
    }
    if (do_wf) {
        std::fprintf(stderr,
                     "[cv84x6-prefill-wf] M=%u kv=%u: gdn(%zu)=%.2fms(%.2f/L) fa(%zu)=%.2fms(%.2f/L) "
                     "shexp=%.2fms moe_npu=%.2fms route=%.2fms jit_w0=%.2fms jit_w1=%.2fms buckets=%zu\n",
                     cur_M, plan->kv_bucket, wf_gdn_cnt, wf_gdn_ms,
                     wf_gdn_cnt ? wf_gdn_ms / wf_gdn_cnt : 0.0,
                     wf_fa_cnt, wf_fa_ms,
                     wf_fa_cnt ? wf_fa_ms / wf_fa_cnt : 0.0,
                     wf_shexp_ms, wf_moe_ms, tp_route, tp_jit_w0, tp_jit_w1, tot_buckets);
    }
    if (do_prof) {
        std::fprintf(stderr,
                     "[cv84x6-moe-prof] prefill M=%u wave=%d mmap=%d vecs4=%d cbzb=%d sh=%d: "
                     "attn0=%.2fms route=%.2fms jit_w0=%.2fms jit_w1=%.2fms up=%.2fms npu_wait=%.2fms "
                     "total=%.2fms buckets=%zu bdc=%.1fMB gdma=%.1fMB\n",
                     cur_M, config.wave_split_en ? 1 : 0, (ctx.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD")) ? 1 : 0,
                     config.vec_s4 ? 1 : 0, config.cb_zb ? 1 : 0, config.static_shexp ? 1 : 0,
                     tp_attn0, tp_route, tp_jit_w0, tp_jit_w1, tp_upload, tp_npu,
                     tp_attn0 + tp_route + tp_jit_w0 + tp_jit_w1 + tp_upload + tp_npu,
                     tot_buckets, tot_bdc_bytes / 1e6, tot_gdma_bytes / 1e6);
    }
}

} // namespace cv84x6::backend
