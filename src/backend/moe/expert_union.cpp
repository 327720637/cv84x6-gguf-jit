#include "request.hpp"
#include "expert_gather.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cv84x6::backend {

// Continuous batches of 2..8 tokens reuse the union of their selected experts.

CachedMoePrefillAttnPlan* MoeRequest::union_plan(const UnionConfig& config, const detail::DecodeRows& compact) {
    uint64_t plan_key = g.structural_hash ^
                        (static_cast<uint64_t>(config.kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                        (static_cast<uint64_t>(g.M) << 32) ^
                        (static_cast<uint64_t>(config.per_stream_read ? 1u : 0u) << 48) ^
                        (static_cast<uint64_t>(config.gdn_fp32 ? 1u : 0u) << 50) ^
                        (static_cast<uint64_t>(config.static_shexp ? 1u : 0u) << 51) ^
                        (static_cast<uint64_t>(config.pair_cb) << 52) ^
                        (static_cast<uint64_t>(config.device_topk) << 53) ^
                        0x4D4F4543ULL;
    plan_key ^= (static_cast<uint64_t>(compact.rows != 0) << 60);
    for (uint32_t r = 0; r < g.M && r < GqaAttentionConfig::kMaxTagStreams; ++r) {
        if (config.kv_w_sub256[r] != 0u) {
            plan_key ^= (static_cast<uint64_t>(config.kv_w_sub256[r]) + (static_cast<uint64_t>(r) << 8)) *
                        0xbf58476d1ce4e5b9ULL;
            plan_key = (plan_key << 13) | (plan_key >> 51);
        }
    }

    CachedMoePrefillAttnPlan* plan = nullptr;
    auto it = ctx.moe_prefill_plans.find(plan_key);
    if (it != ctx.moe_prefill_plans.end()) {
        plan = &it->second;
        ctx.stats.plan_cache_hits++;
    } else {
        ctx.stats.plan_cache_misses++;
        if (ctx.moe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans &&
            !ctx.moe_prefill_lru.empty()) {
            uint64_t ev = ctx.moe_prefill_lru.front();
            ctx.moe_prefill_lru.pop_front();
            ctx.moe_prefill_plans.erase(ev);
        }

        NeuronLayout nlayout = layers.neuron_layout(g.M, g.hidden_size);
        MoeScratchLayout mscratch = plan_moe_scratch_layout(
            g.M, g.hidden_size, layers.max_ffn_exp, layers.max_top_k, layers.max_ffn_shexp);
        RopeMaskLayout rlayout = plan_rope_mask_layout(g.M, layers.rotary_dim, config.kv_bucket, false, compact.rows);

        CachedMoePrefillAttnPlan built;
        built.neuron_layout = nlayout;
        built.moe_scratch = mscratch;
        built.rope_layout = rlayout;
        built.chunk_M = g.M;
        built.kv_bucket = config.kv_bucket;
        built.max_experts = layers.max_experts;
        built.fa_n_streams = g.M;
        built.fa_per_stream_kv_read = config.per_stream_read;
        built.fa_per_token_kv_write = true;
        built.has_head = g.has_output_norm && g.has_lm_head;
        built.attn_router_cmds.resize(n_layers);
        built.shexp_cmds.resize(n_layers);
        built.cb_tails.resize(n_layers);

        MoeAttnCbParams cb;
        cb.fa_n_streams = g.M;
        cb.fa_per_stream_kv_read = config.per_stream_read;
        cb.fa_per_token_kv_write = true;
        cb.fa_kv_write_sub256_offs = config.kv_w_sub256;
        cb.gdn_n_seqs = (batch.n_gdn_layers > 0) ? state.gdn_n_seqs : 1u;
        cb.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
        cb.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
        cb.shortconv_n_seqs = (batch.n_shortconv_layers > 0) ? state.sc_n_seqs : 1u;
        cb.shortconv_slot_stride = state.sc_slot_bytes;

        for (size_t i = 0; i < n_layers; ++i) {
            MultiCoreCmdBuffer cmd(rt->topology());
            uint16_t msg = 0x18;
            TransformerLayerConfig tcfg;
            fill_moe_attn_layer_cfg(ctx, g, i, g.M, config.kv_bucket, batch.max_seq,
                                    layers.n_heads, layers.n_kv_heads, layers.head_dim, layers.rotary_dim,
                                    nlayout, rlayout, wbuf0, batch.kv_buf, batch.rec_buf,
                                    aux, gdn_conv4_layer_offs[i], cb, tcfg);
            emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
            if (!g.layers[i].is_moe) {
                emit_transformer_ffn_4core(cmd, tcfg, msg);
            } else if (config.device_topk) {
                auto rtk = make_router_topk(g, aux, i, nlayout);
                rtk.M = g.M;
                rtk.tag_scratch = 11u;
                rtk.offset_top_idx_eu = config.id_base;
                rtk.offset_top_w_eu = config.weight_base;
                emit_moe_router_topk_4core(cmd, rtk, msg);
            } else {
                emit_moe_layer_router_step(cmd, g, i, g.M, nlayout, aux, msg);
            }
            cmd.finalize();
            if (g.layers[i].is_gdn) {
                cmd.patch_addresses(PatchRole::Weight, 13u, aux.layers[i].gdn_conv_w_off, kSlotGdnConvW);
            }
            if (config.pair_cb && i > 0u && g.layers[i - 1u].is_moe) {
                built.cb_tails[i] = std::move(cmd);
            } else {
                built.attn_router_cmds[i] = detail::StaticProgram::share(*rt, cmd, ctx.opt_mmap_ion);
            }

            if (g.layers[i].is_moe && config.static_shexp && layers.moe_w[i].has_shared) {
                const auto sc = shared_expert_config(g, i, layers.moe_w[i], g.M, nlayout, mscratch);
                MultiCoreCmdBuffer shc(rt->topology());
                emit_moe_shared_expert_prefill_4core(shc, sc);
                shc.finalize();
                built.shexp_cmds[i] = detail::StaticProgram::share(*rt, shc, ctx.opt_mmap_ion);
            }
        }

        if (built.has_head) {
            BufferContext* hb = nullptr;
            RepackedTensorInfo hmeta;
            if (!resolve_head_weight_meta(g.lm_head_w, hb, hmeta)) {
                return nullptr;
            }
            auto hc = nextn.head_config(hmeta, g.M, nlayout.hidden, nlayout.norm);
            MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
            built.head_cmd = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);
        }

        auto ins = ctx.moe_prefill_plans.emplace(plan_key, std::move(built));
        ctx.moe_prefill_lru.push_back(plan_key);
        plan = &ins.first->second;
    }
    return plan;
}

ggml_status MoeRequest::union_decode() {
    std::vector<uint32_t> all_toks(g.M);
    for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
    auto compact = compact_decode_rows(ctx, g.M, batch.n_kv_streams, batch.max_seq, batch.mask_cols,
                                       batch.has_kv_rows, batch.kv_rows_slices, batch.shifted);
    if (batch.shifted) batch.kv_buf->order_rows(compact);
    const uint32_t need = compact.longest ? compact.longest : batch.last_active_kv(all_toks) + 1u;
    const uint32_t kv_bucket = choose_kv_bucket(need, batch.max_seq);
    const bool per_stream_read = (batch.n_kv_streams > 1u);
    const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
    // In CB decode (B<=8), static pre-uploaded SharedExp launched async right after Router
    // overlaps NPU SharedExp execution with ARM route + Wave-0 JIT (measured -4.5ms/step on Qwen3.6 B=8)!
    const bool static_shexp = !env_flag("CV84X6_MOE_CB_NO_STATIC_SHEXP");
    // At larger B the extra command-copy traffic can cost more than the
    // submission it replaces. Preserve FIFO overlap for those batches.
    const bool device_topk = layers.all_moe_sliced && !env_flag("CV84X6_MOE_HOST_ROUTE") &&
                             !env_flag("CV84X6_MOE_CB_HOST_TOPK");
    const size_t id_base = align_up_sz(static_cast<size_t>(g.M) * layers.max_experts * sizeof(float), 64u);
    const size_t weight_base = id_base + static_cast<size_t>(g.M) * layers.max_top_k * kEuBytes;
    const size_t route_bytes = device_topk ? weight_base + (weight_base - id_base) : id_base;
    const bool pair_cb = g.M <= 4u && !env_flag("CV84X6_MOE_NO_CB_PAIR");

    std::array<uint16_t, GqaAttentionConfig::kMaxTagStreams> kv_w_sub256{};
    for (uint32_t s = 0; s < g.M && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
        const uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / batch.max_seq);
        const uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[s] % batch.max_seq);
        const uint64_t raw_w = batch.kv_buf->base_addr + static_cast<uint64_t>(strm) * batch.kv_stream_bytes +
                               static_cast<uint64_t>(local_c) * batch.first_fa->head_dim * 2ULL;
        kv_w_sub256[s] = static_cast<uint16_t>(raw_w & 255ULL);
    }

    const UnionConfig config{kv_bucket, per_stream_read, gdn_fp32, static_shexp, pair_cb, device_topk,
                             id_base, weight_base, kv_w_sub256};
    auto* plan = union_plan(config, compact);
    if (!plan) return GGML_STATUS_FAILED;

    const uint64_t moe_base = plan->neuron_layout.total_bytes;
    ctx.ensure_ion(ctx.neuron_ion, static_cast<size_t>(moe_base + plan->moe_scratch.total_bytes));
    ctx.ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
    ctx.ensure_ion(ctx.router_ion, route_bytes);
    if (plan->has_head) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(g.M) * g.vocab_size * sizeof(uint16_t));
    }
    ctx.last_mask_kv_bucket = 0;

    write_decode_input(plan->neuron_layout);

    // Fill RoPE + multi-seq attention mask into mapped rope_mask_ion
    uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
    if (mapped_rope) {
        auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
        auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
        auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
        if (ctx.opt_incr_rope) {
            compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
        } else {
            compute_ggml_rope_cos_sin(batch.first_fa->rope, ctx.host_pos_buf.data(), batch.freq_factors_ptr,
                                      g.M, batch.first_fa->head_dim, cos_p, sin_p);
        }
        if (compact.rows) {
            compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                mapped_rope + plan->rope_layout.kv_rows_off));
        } else {
            batch.fill_mask(all_toks, kv_bucket, mask_p);
        }
        ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
    } else {
        ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
        auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
        auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
        auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
        if (ctx.opt_incr_rope) {
            compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
        } else {
            compute_ggml_rope_cos_sin(batch.first_fa->rope, ctx.host_pos_buf.data(), batch.freq_factors_ptr,
                                      g.M, batch.first_fa->head_dim, cos_p, sin_p);
        }
        if (compact.rows) {
            compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                ctx.host_rope_buf.data() + plan->rope_layout.kv_rows_off));
        } else {
            batch.fill_mask(all_toks, kv_bucket, mask_p);
        }
        ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
    }

    auto make_cb_attn_req = [&](size_t li) {
        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
        if (g.layers[li].is_gdn) {
            req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
        } else if (g.layers[li].is_shortconv) {
            if (state.has_shortconv_state) {
                req.inputs.push_back({sc_rec_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            }
        } else {
            if (per_stream_read) {
                for (uint32_t s = 0; s < g.M; ++s) {
                    uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / batch.max_seq);
                    req.inputs.push_back({batch.kv_buf->base_addr + static_cast<uint64_t>(strm) * batch.kv_stream_bytes,
                                          make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                }
            } else {
                req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
            }
            for (uint32_t s = 0; s < g.M; ++s) {
                uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / batch.max_seq);
                uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[s] % batch.max_seq);
                uint64_t w_shift = static_cast<uint64_t>(strm) * batch.kv_stream_bytes +
                                   static_cast<uint64_t>(local_c) * batch.first_fa->head_dim * 2ULL;
                req.inputs.push_back({(batch.kv_buf->base_addr + w_shift) & ~255ULL,
                                      make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
            }
        }
        req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
        if (plan->attn_router_cmds[li]) plan->attn_router_cmds[li]->fill_request(req);
        return req;
    };

    const bool do_prof = env_flag("CV84X6_MOE_PROFILE");
    const bool vec_s4 = !env_flag("CV84X6_MOE_NO_VEC_SCATTER");
    const bool cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZEROBUBBLE");
    double tp_jit = 0.0, tp_up = 0.0, tp_npu = 0.0;
    size_t tot_buckets = 0, tot_bdc_b = 0, tot_gdma_b = 0;

    // Launch Layer 0 Attn + Router
    {
        const double t0 = do_prof ? now_ms() : 0.0;
        submit(make_cb_attn_req(0));
        if (do_prof) tp_npu += now_ms() - t0;
    }

    const float* mapped_router =
        ctx.opt_mmap_ion ? static_cast<const float*>(ctx.router_ion.map()) : nullptr;
    MultiCoreCmdBuffer moe_cmd(rt->topology());

    for (size_t i = 0; i < n_layers; ++i) {
        const auto& l = g.layers[i];
        if (!l.is_moe) {
            const double tn0 = do_prof ? now_ms() : 0.0;
            if (i + 1u < n_layers) {
                submit(make_cb_attn_req(i + 1u));
            } else {
                submit(nextn.head_request(plan->head_cmd));
            }
            if (do_prof) tp_npu += now_ms() - tn0;
            continue;
        }
        const auto& mw = layers.moe_w[i];
        const uint32_t E = l.moe.n_experts;

        // Overlap: launch static SharedExp_i on NPU IMMEDIATELY while CPU routes & builds routed buckets!
        const bool launched_static_sh = static_shexp && mw.has_shared && plan->shexp_cmds[i];
        if (launched_static_sh) {
            MultiFullnetRequest sreq;
            sreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            sreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            plan->shexp_cmds[i]->fill_request(sreq);
            enqueue(sreq);
        }

        const double tr0 = do_prof ? now_ms() : 0.0;
        const float* scores_ptr = nullptr;
        const size_t sc_cnt = route_bytes / sizeof(float);
        if (mapped_router) {
            ctx.router_ion.invalidate(0, sc_cnt * sizeof(float));
            scores_ptr = mapped_router;
        } else {
            host_router_scores.resize(sc_cnt);
            ctx.router_ion.download(host_router_scores.data(), sc_cnt * sizeof(float), 0);
            scores_ptr = host_router_scores.data();
        }

        MoeRouteResult route;
        if (device_topk) {
            if (!std::all_of(scores_ptr, scores_ptr + static_cast<size_t>(g.M) * E,
                             [](float v) { return std::isfinite(v); })) {
                throw std::domain_error("non-finite batched MoE route");
            }
            const auto* data = reinterpret_cast<const uint8_t*>(scores_ptr);
            route = moe_bucket_topk(data + id_base, data + weight_base, g.M, E, l.moe.top_k, 16u);
        } else {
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
            route = moe_route_tokens(scores_ptr, g.M, rp,
                                                    /*scores_are_probs=*/npu_gated, bias_ptr,
                                                    /*max_bucket_tm=*/16u);
        }
        tot_buckets += route.buckets.size();
        if (do_prof) tp_jit += now_ms() - tr0;

        MoeFfnPrefillConfig pc;
        pc.M = g.M;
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
        pc.emit_stage1_gather = true;
        pc.emit_shared_expert = !launched_static_sh;
        pc.emit_stage4_scatter = true;
        pc.vectorize_scatter_64lane = vec_s4;
        pc.cross_bucket_zero_bubble = cb_zb;
        pc.fuse_residual_add = true;
        pc.emit_start_barrier = false;
        pc.emit_end_barrier = true;
        pc.base_msg_id = 0x18;

        // Static shared expert work can overlap host routing in either mode.
        // Pair with the next attention group, leaving the large head resident.
        const auto* tail = (pair_cb && i + 1u < n_layers && !plan->attn_router_cmds[i + 1u])
                               ? &plan->cb_tails[i + 1u]
                               : nullptr;
        MultiFullnetRequest mreq;
        assemble_wave(static_cast<int>(i & 1u), pc, route, moe_cmd, mreq,
                                  tp_jit, tp_up, tot_bdc_b, tot_gdma_b, do_prof, tail);

        const double tn0 = do_prof ? now_ms() : 0.0;
        if (tail) {
            auto bindings = make_cb_attn_req(i + 1u);
            mreq.inputs = std::move(bindings.inputs);
            mreq.outputs = std::move(bindings.outputs);
            submit(mreq);
        } else if (i + 1u < n_layers) {
            submit_pair(mreq, [&] { return make_cb_attn_req(i + 1u); });
        } else if (plan->has_head) {
            submit_pair(mreq, [&] { return nextn.head_request(plan->head_cmd); });
        } else {
            submit(mreq);
        }
        if (do_prof) tp_npu += now_ms() - tn0;
    }
    if (do_prof) {
        std::fprintf(stderr,
                     "[cv84x6-moe-prof] cb_decode B=%u: jit+route=%.2fms upload=%.2fms npu=%.2fms "
                     "total=%.2fms avg_uniq_exp=%.1f/layer bdc=%.1fMB gdma=%.1fMB\n",
                     g.M, tp_jit, tp_up, tp_npu, tp_jit + tp_up + tp_npu,
                     static_cast<double>(tot_buckets) / static_cast<double>(n_layers),
                     tot_bdc_b / 1e6, tot_gdma_b / 1e6);
    }

    return finish_decode(plan->neuron_layout);
}

} // namespace cv84x6::backend
