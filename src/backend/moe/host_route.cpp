#include "request.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

// Single-token host routing patches expert tag addresses between launches.

CachedMoeDecodePlan* MoeRequest::host_plan(const HostConfig& config) {
    uint64_t plan_key = g.structural_hash ^
                        (static_cast<uint64_t>(config.kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                        (static_cast<uint64_t>(config.dec_mode) << 40) ^
                        (static_cast<uint64_t>(config.p2_tn) << 44) ^
                        (static_cast<uint64_t>(config.single_grp ? 1u : 0u) << 56) ^
                        (static_cast<uint64_t>(config.gdn_fp32 ? 1u : 0u) << 57) ^
                        0x4D4F4544ULL;

    CachedMoeDecodePlan* plan = nullptr;
    auto it = ctx.moe_decode_plans.find(plan_key);
    if (it != ctx.moe_decode_plans.end()) {
        plan = &it->second;
        ctx.stats.plan_cache_hits++;
    } else {
        ctx.stats.plan_cache_misses++;
        if (ctx.moe_decode_plans.size() >= BackendContext::kMaxDecodePlans &&
            !ctx.moe_decode_lru.empty()) {
            uint64_t ev = ctx.moe_decode_lru.front();
            ctx.moe_decode_lru.pop_front();
            ctx.moe_decode_plans.erase(ev);
        }

        NeuronLayout nlayout = layers.neuron_layout(1u, g.hidden_size);
        MoeScratchLayout mscratch = plan_moe_scratch_layout(
            1u, g.hidden_size, layers.max_ffn_exp, layers.max_top_k, layers.max_ffn_shexp);
        RopeMaskLayout rlayout = plan_rope_mask_layout(1u, layers.rotary_dim, config.kv_bucket);
        const uint64_t moe_base = nlayout.total_bytes;
        const uint64_t routing_w_off = rlayout.total_bytes;

        CachedMoeDecodePlan built;
        built.neuron_layout = nlayout;
        built.moe_scratch = mscratch;
        built.rope_layout = rlayout;
        built.routing_w_off = routing_w_off;
        built.kv_bucket = config.kv_bucket;
        built.max_experts = layers.max_experts;
        built.use_fast_tag_shift = true;
        built.routing_w_eu_padded = config.eu_pad_rw;
        built.decode_mode = config.dec_mode;
        built.launch_cmds.resize(n_layers + 1u);
        built.gu_tags.resize(n_layers + 1u);
        built.down_tags.resize(n_layers + 1u);

        MoeAttnCbParams cb0;
        cb0.gdn_n_seqs = 1u;
        cb0.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
        cb0.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
        cb0.skip_start_barrier = false;

        // Launch 0: Attn_0 + ResNorm_0 + Router_0
        {
            MultiCoreCmdBuffer cmd(rt->topology());
            uint16_t msg = 0x18;
            TransformerLayerConfig tcfg;
            fill_moe_attn_layer_cfg(ctx, g, 0, 1u, config.kv_bucket, batch.max_seq,
                                    layers.n_heads, layers.n_kv_heads, layers.head_dim, layers.rotary_dim,
                                    nlayout, rlayout, wbuf0, batch.kv_buf, batch.rec_buf,
                                    aux, gdn_conv4_layer_offs[0], cb0, tcfg);
            emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
            emit_moe_layer_router_step(cmd, g, 0, 1u, nlayout, aux, msg);
            cmd.finalize();
            if (g.layers[0].is_gdn) {
                cmd.patch_addresses(PatchRole::Weight, 13u, aux.layers[0].gdn_conv_w_off, kSlotGdnConvW);
            }
            built.launch_cmds[0] = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        }

        // Launches 1 .. n_layers-1: MoE_FFN_{step-1} + Attn_{step} + ResNorm_{step} + Router_{step}
        //   Merged into ONE SINGLE cmd_group when single_grp == true!
        // Launch n_layers: MoE_FFN_{n_layers-1} + OutputNorm + LM_Head
        for (size_t step = 1; step <= n_layers; ++step) {
            const size_t prev_l = step - 1u;
            const bool has_next_attn = (step < n_layers);
            const bool next_is_gdn = has_next_attn && g.layers[step].is_gdn;

            std::array<uint8_t, 8> gu_t = {16, 17, 18, 19, 20, 21, 22, 23};
            std::array<uint8_t, 8> dn_t = next_is_gdn
                                              ? std::array<uint8_t, 8>{24, 25, 26, 27, 28, 29, 5, 6}
                                              : std::array<uint8_t, 8>{24, 25, 26, 27, 28, 29, 14, 15};
            built.gu_tags[step] = gu_t;
            built.down_tags[step] = dn_t;

            const auto& pl = g.layers[prev_l];
            const auto& mw = layers.moe_w[prev_l];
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
                auto& sl = mc.slots[s];
                sl.tag_gate_w = gu_t[s];
                sl.tag_gate_q = gu_t[s];
                sl.tag_up_w = gu_t[s];
                sl.tag_up_q = gu_t[s];
                sl.tag_down_w = dn_t[s];
                sl.tag_down_q = dn_t[s];
                sl.offset_gate_w = mw.gate_w;
                sl.offset_gate_q = mw.gate_q;
                sl.offset_up_w = mw.up_w;
                sl.offset_up_q = mw.up_q;
                sl.offset_down_w = mw.down_w;
                sl.offset_down_q = mw.down_q;
            }
            mc.tag_routing_w = kTagRopeMask;
            mc.offset_routing_w = routing_w_off;
            mc.routing_w_eu_padded = config.eu_pad_rw;
            mc.has_shared_expert = mw.has_shared;
            mc.has_shared_gate = mw.has_shared_gate;
            mc.ffn_shexp_size = pl.moe.ffn_shexp_size;
            mc.shexp_gate_bits = mw.sh_gate_bits;
            mc.shexp_up_bits = mw.sh_up_bits;
            mc.shexp_down_bits = mw.sh_down_bits;
            mc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
            mc.shexp_up_sym_zp = mw.sh_up_sym_zp;
            mc.shexp_down_sym_zp = mw.sh_down_sym_zp;
            mc.tag_shexp_weights = kTagLayerWeights;
            mc.offset_shexp_gate_w = mw.sh_gate_w;
            mc.offset_shexp_gate_q = mw.sh_gate_q;
            mc.offset_shexp_up_w = mw.sh_up_w;
            mc.offset_shexp_up_q = mw.sh_up_q;
            mc.offset_shexp_down_w = mw.sh_down_w;
            mc.offset_shexp_down_q = mw.sh_down_q;
            mc.offset_shexp_gate_inp = mw.sh_gate_inp;
            mc.shared_gate_bf16 = mw.sh_gate_bf16;
            mc.tag_act = kTagActNeuron;
            mc.offset_norm_x = nlayout.norm;
            mc.offset_hidden = nlayout.hidden;
            mc.offset_moe_swiglu = moe_base + mscratch.packed_swiglu;
            mc.offset_shexp_swiglu = moe_base + mscratch.shexp_swiglu;
            mc.offset_ep_partial = moe_base + mscratch.ep_partial;
            mc.fuse_residual_add = true;
            mc.decode_mode = config.dec_mode;
            mc.max_phase2_tn = config.p2_tn;
            mc.emit_start_barrier = !config.single_grp;
            mc.emit_end_barrier = true;
            mc.base_msg_id = 0x18;

            if (has_next_attn && config.single_grp) {
                // Single cmd_group super-fusion: MoE_FFN_{step-1} + Attn_{step} + Router_{step}!
                MultiCoreCmdBuffer merged(rt->topology());
                emit_moe_ffn_decode_4core(merged, mc);
                uint16_t msg = 0x20;
                MoeAttnCbParams cbn = cb0;
                cbn.skip_start_barrier = true;
                TransformerLayerConfig tcfg;
                fill_moe_attn_layer_cfg(ctx, g, step, 1u, config.kv_bucket, batch.max_seq,
                                        layers.n_heads, layers.n_kv_heads, layers.head_dim, layers.rotary_dim,
                                        nlayout, rlayout, wbuf0, batch.kv_buf, batch.rec_buf,
                                        aux, gdn_conv4_layer_offs[step], cbn, tcfg);
                emit_transformer_attn_and_resnorm_4core(merged, tcfg, msg);
                emit_moe_layer_router_step(merged, g, step, 1u, nlayout, aux, msg);
                merged.finalize();
                if (g.layers[step].is_gdn) {
                    merged.patch_addresses(PatchRole::Weight, 13u, aux.layers[step].gdn_conv_w_off, kSlotGdnConvW);
                }
                built.launch_cmds[step] = detail::StaticProgram::upload(*rt, merged, ctx.opt_mmap_ion);
            } else {
                MultiCoreCmdBuffer moe_cmd(rt->topology());
                emit_moe_ffn_decode_4core(moe_cmd, mc);
                moe_cmd.finalize();

                MultiCoreCmdBuffer tail_cmd(rt->topology());
                if (has_next_attn) {
                    uint16_t msg = 0x18;
                    TransformerLayerConfig tcfg;
                    fill_moe_attn_layer_cfg(ctx, g, step, 1u, config.kv_bucket, batch.max_seq,
                                            layers.n_heads, layers.n_kv_heads, layers.head_dim, layers.rotary_dim,
                                            nlayout, rlayout, wbuf0, batch.kv_buf, batch.rec_buf,
                                            aux, gdn_conv4_layer_offs[step], cb0, tcfg);
                    emit_transformer_attn_and_resnorm_4core(tail_cmd, tcfg, msg);
                    emit_moe_layer_router_step(tail_cmd, g, step, 1u, nlayout, aux, msg);
                    tail_cmd.finalize();
                    if (g.layers[step].is_gdn) {
                        tail_cmd.patch_addresses(PatchRole::Weight, 13u, aux.layers[step].gdn_conv_w_off, kSlotGdnConvW);
                    }
                } else {
                    BufferContext* hb = nullptr;
                    RepackedTensorInfo hmeta;
                    if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
                        throw std::runtime_error("cv84x6-ggml-moe: missing lm_head repacked meta");
                    }
                    auto hc = nextn.head_config(hmeta, g.M, nlayout.hidden, nlayout.norm);
                    hc.skip_start_barrier = config.single_grp;
                    tail_cmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                }
                std::vector<const MultiCoreCmdBuffer*> grp_ptrs = {&moe_cmd, &tail_cmd};
                built.launch_cmds[step] = detail::StaticProgram::upload(*rt, grp_ptrs, ctx.opt_mmap_ion);
            }
        }

        auto ins = ctx.moe_decode_plans.emplace(plan_key, std::move(built));
        ctx.moe_decode_lru.push_back(plan_key);
        plan = &ins.first->second;
    }
    return plan;
}

ggml_status MoeRequest::host_decode() {
    const std::vector<uint32_t> tok0 = {0u};
    const uint32_t max_active_col = batch.last_active_kv(tok0);
    const uint32_t kv_bucket = choose_kv_bucket(max_active_col + 1u, batch.max_seq);
    const MoeDecodeMode dec_mode = parse_moe_decode_mode();
    const uint32_t p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));
    const bool single_grp = !env_flag("CV84X6_MOE_NO_SINGLE_GRP");
    const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
    const bool eu_pad_rw = (dec_mode != MoeDecodeMode::Legacy);

    const HostConfig config{kv_bucket, p2_tn, dec_mode, single_grp, gdn_fp32, eu_pad_rw};
    auto* plan = host_plan(config);

    const size_t need_neuron = static_cast<size_t>(plan->neuron_layout.total_bytes + plan->moe_scratch.total_bytes);
    const size_t rw_bytes = plan->routing_w_eu_padded
                                ? align_up_sz(static_cast<size_t>(layers.max_top_k) * kEuBytes, 256u)
                                : align_up_sz(static_cast<size_t>(layers.max_top_k) * sizeof(float), 256u);
    const size_t need_rope = static_cast<size_t>(plan->routing_w_off + rw_bytes);
    ctx.ensure_ion(ctx.neuron_ion, need_neuron);
    ctx.ensure_ion(ctx.rope_mask_ion, need_rope);
    ctx.ensure_ion(ctx.router_ion, static_cast<size_t>(plan->max_experts) * sizeof(float));
    ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(g.vocab_size) * sizeof(uint16_t));

    write_decode_input(plan->neuron_layout);

    // Fill RoPE cos/sin + causal mask directly in mapped rope_mask_ion (with 4B incremental update!)
    const uint32_t strm0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] / batch.max_seq);
    const uint32_t local_c0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % batch.max_seq);
    const uint64_t kv_epoch = batch.kv_buf->clear_epoch.load(std::memory_order_relaxed);
    const bool simple_causal_m1 = batch.n_kv_streams == 1u &&
        batch.mask().simple_decode(local_c0, ctx.host_pos_buf[0]);
    uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
    if (mapped_rope) {
        auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
        auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
        auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
        if (ctx.opt_incr_rope) {
            compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), 1u, cos_p, sin_p);
        } else {
            compute_ggml_rope_cos_sin(batch.first_fa->rope, ctx.host_pos_buf.data(), batch.freq_factors_ptr,
                                      1u, batch.first_fa->head_dim, cos_p, sin_p);
        }
        if (simple_causal_m1) {
            const bool can_incr_mask =
                ctx.opt_incr_rope &&
                ctx.last_mask_ion_addr == ctx.rope_mask_ion.device_addr() &&
                ctx.last_mask_kv_epoch == kv_epoch &&
                ctx.last_mask_kv_bucket == kv_bucket &&
                local_c0 == ctx.last_mask_pos + 1u &&
                local_c0 < kv_bucket;
            if (can_incr_mask) {
                mask_p[local_c0] = 0.0f;
                ctx.rope_mask_ion.flush(plan->rope_layout.cos_off, static_cast<size_t>(batch.half_R) * sizeof(float));
                ctx.rope_mask_ion.flush(plan->rope_layout.sin_off, static_cast<size_t>(batch.half_R) * sizeof(float));
                ctx.rope_mask_ion.flush(plan->rope_layout.mask_off + static_cast<size_t>(local_c0) * sizeof(float),
                                        sizeof(float));
            } else {
                for (uint32_t k = 0; k < kv_bucket; ++k) {
                    mask_p[k] = (k <= local_c0) ? 0.0f : -1e9f;
                }
                ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
            }
            ctx.last_mask_ion_addr = ctx.rope_mask_ion.device_addr();
            ctx.last_mask_kv_epoch = kv_epoch;
            ctx.last_mask_kv_bucket = kv_bucket;
            ctx.last_mask_pos = local_c0;
        } else {
            batch.fill_mask(tok0, kv_bucket, mask_p);
            ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
            ctx.last_mask_kv_bucket = 0;
        }
    } else {
        ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
        auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
        auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
        auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
        if (ctx.opt_incr_rope) {
            compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), 1u, cos_p, sin_p);
        } else {
            compute_ggml_rope_cos_sin(batch.first_fa->rope, ctx.host_pos_buf.data(), batch.freq_factors_ptr,
                                      1u, batch.first_fa->head_dim, cos_p, sin_p);
        }
        batch.fill_mask(tok0, kv_bucket, mask_p);
        ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
        ctx.last_mask_kv_bucket = 0;
    }

    const uint64_t kv_read_base = batch.kv_buf->base_addr + static_cast<uint64_t>(strm0) * batch.kv_stream_bytes;
    const uint64_t kv_write_base = kv_read_base + static_cast<uint64_t>(local_c0) * batch.first_fa->head_dim * 2ULL;

    // Build/refresh prebuilt zero-alloc MULTI_FULLNET payload templates when base ION addrs change
    const uint64_t addrs_hash =
        ctx.neuron_ion.device_addr() ^ (ctx.rope_mask_ion.device_addr() * 0x9e3779b97f4a7c15ULL) ^
        (ctx.router_ion.device_addr() << 7) ^ (ctx.logits_ion.device_addr() << 13) ^
        (batch.kv_buf->base_addr << 3) ^ (gdn_conv4_run_base << 5) ^ (gdn_rec_run_base << 11) ^
        (wbuf0->base_addr << 17) ^ aux_base;
    if (plan->payload_addrs_hash != addrs_hash || plan->payload_tpls.size() != n_layers + 1u) {
        plan->payload_tpls.resize(n_layers + 1u);
        plan->payload_per_core_sz.resize(n_layers + 1u);
        plan->payload_kv_r_idx.assign(n_layers + 1u, -1);
        plan->payload_kv_w_idx.assign(n_layers + 1u, -1);
        plan->payload_exp_idx.assign(n_layers + 1u, -1);
        for (size_t step = 0; step <= n_layers; ++step) {
            MultiFullnetRequest req;
            req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
            if (step > 0) {
                const auto& pl = g.layers[step - 1u];
                plan->payload_exp_idx[step] = static_cast<int32_t>(req.inputs.size());
                for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                    req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(plan->gu_tags[step][s], 0), 0});
                    req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(plan->down_tags[step][s], 0), 0});
                }
            }
            if (step < n_layers) {
                if (g.layers[step].is_gdn) {
                    req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                } else {
                    plan->payload_kv_r_idx[step] = static_cast<int32_t>(req.inputs.size());
                    req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                    req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                    plan->payload_kv_w_idx[step] = static_cast<int32_t>(req.inputs.size());
                    req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
                    req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
                }
                req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
            } else {
                req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            }
            plan->launch_cmds[step].fill_request(req);
            plan->payload_tpls[step] = build_multi_fullnet_payload(req);
            plan->payload_per_core_sz[step] = plan->payload_tpls[step].size() / rt->num_cores();
        }
        plan->payload_addrs_hash = addrs_hash;
    }

    const uint32_t pl_nc = rt->num_cores();
    auto patch_payload_input_u64 = [pl_nc](std::vector<uint8_t>& pl_buf, size_t per_core_sz,
                                           int32_t inp_idx, uint64_t val) {
        const size_t rel = 4u + static_cast<size_t>(inp_idx) * 20u;
        for (uint32_t c = 0; c < pl_nc; ++c) {
            std::memcpy(pl_buf.data() + static_cast<size_t>(c) * per_core_sz + rel, &val, sizeof(val));
        }
    };

    const bool do_prof = env_flag("CV84X6_MOE_PROFILE");
    const bool do_wf = env_flag("CV84X6_MOE_WATERFALL");
    double t_launch0_ms = 0.0, t_route_ms = 0.0, t_steps_ms = 0.0;
    double t_d2s_ms = 0.0, t_topk_ms = 0.0, t_s2d_ms = 0.0, t_gdn_steps_ms = 0.0, t_fa_steps_ms = 0.0, t_head_step_ms = 0.0;

    // Launch 0: Attn_0 + ResNorm_0 + Router_0
    {
        const double t0 = (do_prof || do_wf) ? now_ms() : 0.0;
        auto& p0 = plan->payload_tpls[0];
        if (plan->payload_kv_r_idx[0] >= 0) {
            patch_payload_input_u64(p0, plan->payload_per_core_sz[0], plan->payload_kv_r_idx[0], kv_read_base);
            patch_payload_input_u64(p0, plan->payload_per_core_sz[0], plan->payload_kv_r_idx[0] + 1, kv_read_base);
            patch_payload_input_u64(p0, plan->payload_per_core_sz[0], plan->payload_kv_w_idx[0], kv_write_base);
            patch_payload_input_u64(p0, plan->payload_per_core_sz[0], plan->payload_kv_w_idx[0] + 1, kv_write_base);
        }
        submit_payload(p0);
        if (do_prof || do_wf) t_launch0_ms += now_ms() - t0;
    }

    // Launches 1 .. n_layers (Zero-alloc prebuilt payload super-fusion!)
    const float* mapped_router =
        ctx.opt_mmap_ion ? static_cast<const float*>(ctx.router_ion.map()) : nullptr;
    std::array<float, 64> rw_eu_tmp{};

    for (size_t step = 1; step <= n_layers; ++step) {
        const double tr0 = (do_prof || do_wf) ? now_ms() : 0.0;
        const size_t prev_l = step - 1u;
        const auto& pl = g.layers[prev_l];
        const auto& mw = layers.moe_w[prev_l];
        const uint32_t E = pl.moe.n_experts;

        const float* scores_ptr = nullptr;
        if (mapped_router) {
            ctx.router_ion.invalidate(0, static_cast<size_t>(E) * sizeof(float));
            scores_ptr = mapped_router;
        } else {
            host_router_scores.resize(E);
            ctx.router_ion.download(host_router_scores.data(), static_cast<size_t>(E) * sizeof(float), 0);
            scores_ptr = host_router_scores.data();
        }
        const double tr_d2s = do_wf ? now_ms() : 0.0;
        if (do_wf) t_d2s_ms += tr_d2s - tr0;

        MoeRoutingParams rp;
        rp.n_experts = E;
        rp.top_k = pl.moe.top_k;
        rp.gating_func = pl.moe.gating_func;
        rp.normalize_weights = pl.moe.normalize_weights;
        rp.norm_eps = pl.moe.norm_eps;
        rp.clamp_min = pl.moe.clamp_min;
        rp.weights_scale = pl.moe.weights_scale;
        const bool npu_gated = (rp.gating_func == MoeGatingFunc::Softmax ||
                                rp.gating_func == MoeGatingFunc::Sigmoid);
        const float* bias_ptr = aux.layers[prev_l].exp_probs_b_host.empty()
                                    ? nullptr
                                    : aux.layers[prev_l].exp_probs_b_host.data();
        MoeRouteResult route = moe_route_tokens(scores_ptr, 1u, rp,
                                                /*scores_are_probs=*/npu_gated, bias_ptr);
        const double tr_topk = do_wf ? now_ms() : 0.0;
        if (do_wf) t_topk_ms += tr_topk - tr_d2s;

        if (plan->routing_w_eu_padded) {
            const size_t n_f32 = static_cast<size_t>(pl.moe.top_k) * 8u;
            float* dst_rw = mapped_rope
                                ? reinterpret_cast<float*>(mapped_rope + plan->routing_w_off)
                                : rw_eu_tmp.data();
            for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                const float wv = route.expert_weights[s];
                for (uint32_t lane = 0; lane < 8u; ++lane) dst_rw[s * 8u + lane] = wv;
            }
            if (mapped_rope) {
                ctx.rope_mask_ion.flush(plan->routing_w_off, n_f32 * sizeof(float));
            } else {
                ctx.rope_mask_ion.upload(rw_eu_tmp.data(), n_f32 * sizeof(float),
                                         static_cast<size_t>(plan->routing_w_off));
            }
        } else {
            ctx.rope_mask_ion.upload(route.expert_weights.data(),
                                     static_cast<size_t>(pl.moe.top_k) * sizeof(float),
                                     static_cast<size_t>(plan->routing_w_off));
        }

        auto& pstep = plan->payload_tpls[step];
        const size_t pcsz = plan->payload_per_core_sz[step];
        const int32_t exp_i0 = plan->payload_exp_idx[step];
        for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
            const uint64_t eid = route.expert_ids[s];
            patch_payload_input_u64(pstep, pcsz, exp_i0 + static_cast<int32_t>(2u * s),
                                    wbuf0->base_addr + eid * mw.stride_gate);
            patch_payload_input_u64(pstep, pcsz, exp_i0 + static_cast<int32_t>(2u * s + 1u),
                                    wbuf0->base_addr + eid * mw.stride_down);
        }
        if (plan->payload_kv_r_idx[step] >= 0) {
            patch_payload_input_u64(pstep, pcsz, plan->payload_kv_r_idx[step], kv_read_base);
            patch_payload_input_u64(pstep, pcsz, plan->payload_kv_r_idx[step] + 1, kv_read_base);
            patch_payload_input_u64(pstep, pcsz, plan->payload_kv_w_idx[step], kv_write_base);
            patch_payload_input_u64(pstep, pcsz, plan->payload_kv_w_idx[step] + 1, kv_write_base);
        }
        const double tr1 = (do_prof || do_wf) ? now_ms() : 0.0;
        if (do_prof || do_wf) {
            t_route_ms += tr1 - tr0;
            if (do_wf) t_s2d_ms += tr1 - tr_topk;
        }

        submit_payload(pstep);
        if (do_prof || do_wf) {
            const double dt = now_ms() - tr1;
            t_steps_ms += dt;
            if (do_wf) {
                if (step == n_layers) t_head_step_ms += dt;
                else if (g.layers[step].is_gdn) t_gdn_steps_ms += dt;
                else t_fa_steps_ms += dt;
            }
        }
    }
    if (do_prof || do_wf) {
        std::fprintf(stderr,
                     "[cv84x6-moe-prof] decode M=1 mode=%d p2tn=%u bf16_gdn=%d sgrp=%d: "
                     "launch0=%.3fms route=%.3fms(d2s=%.3f,topk=%.3f,s2d+patch=%.3f) "
                     "steps=%.3fms(gdn+moe=%.3f,fa+moe=%.3f,head+moe=%.3f) total=%.3fms\n",
                     static_cast<int>(dec_mode), p2_tn, gdn_fp32 ? 0 : 1, single_grp ? 1 : 0,
                     t_launch0_ms, t_route_ms, t_d2s_ms, t_topk_ms, t_s2d_ms,
                     t_steps_ms, t_gdn_steps_ms, t_fa_steps_ms, t_head_step_ms,
                     t_launch0_ms + t_route_ms + t_steps_ms);
    }

    profile_host(plan, config, local_c0, kv_read_base, kv_write_base, t_route_ms, t_gdn_steps_ms, t_fa_steps_ms);
    return finish_decode(plan->neuron_layout);
}

} // namespace cv84x6::backend
