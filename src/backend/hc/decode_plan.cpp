#include "request.hpp"
#include "backend/workers.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"

namespace cv84x6::backend {

CachedMoeDecodePlan* HcRequest::decode_plan(uint64_t plan_key, const HcDecodeConfig& opts) {
    CachedMoeDecodePlan* plan = nullptr;
    auto it = ctx.moe_decode_plans.find(plan_key);
    if (it != ctx.moe_decode_plans.end()) {
        plan = &it->second;
        ctx.stats.plan_cache_hits++;
    } else {
        ctx.stats.plan_cache_misses++;
        constexpr size_t kDecodePlanBudget = 512u * 1024u * 1024u;
        auto plan_bytes = [](const CachedMoeDecodePlan& p) {
            size_t tot = 0;
            for (const auto& s : p.q4_stages) tot += s.storage.size();
            for (const auto& s : p.qsa_post_cmds) tot += s.storage.size();
            return tot;
        };
        size_t total_decode_bytes = 0;
        for (const auto& kv : ctx.moe_decode_plans) total_decode_bytes += plan_bytes(kv.second);
        while ((ctx.moe_decode_plans.size() >= BackendContext::kMaxDecodePlans ||
                total_decode_bytes > kDecodePlanBudget) &&
               !ctx.moe_decode_lru.empty()) {
            uint64_t ev = ctx.moe_decode_lru.front();
            ctx.moe_decode_lru.pop_front();
            auto e_it = ctx.moe_decode_plans.find(ev);
            if (e_it != ctx.moe_decode_plans.end()) {
                total_decode_bytes -= plan_bytes(e_it->second);
                ctx.moe_decode_plans.erase(e_it);
            }
        }

        CachedMoeDecodePlan built;
        built.neuron_layout = scratch.neuron;
        built.moe_scratch = scratch.moe;
        built.rope_layout = scratch.rope;
        built.routing_w_off = scratch.routing_w_off;
        built.kv_bucket = opts.kv_bucket;
        built.max_experts = graph.max_experts;
        built.use_fast_tag_shift = !scratch.gather;
        HcStages parts;
        if (scratch.gather) {
            parts.routes.reserve(n_layers);
            for (size_t i = 0; i < n_layers; ++i) {
                auto r = make_router_topk(g, aux, i, scratch.neuron);
                r.M = M;
                r.index_scale = scratch.views[i].scale;
                r.compensated_norm = true;
                r.tag_scratch = kTagActNeuron;
                r.offset_router_scores = scratch.guard_base + i * scratch.guard_stride;
                r.offset_top_idx_eu = opts.is_batched ? (scratch.moe_base + scratch.moe.packed_in)
                                                 : (scratch.moe_base + scratch.moe.top_idx_eu);
                r.offset_top_w_eu = r.offset_router_scores + scratch.route_score_bytes;
                parts.routes.push_back(r);
            }
        }
        built.routing_w_eu_padded = opts.eu_pad_rw;
        built.decode_mode = opts.dec_mode;
        built.q4_stages.resize(n_layers + 1u);
        built.gu_tags.resize(n_layers + 1u);
        built.down_tags.resize(n_layers + 1u);
        if (use_qsa_sparse) {
            built.qsa_post_cmds.resize(n_layers);
            built.qsa_sparse_kv_bucket = scratch.qsa_sparse_kv_b;
        }

        MultiCoreCmdBuffer first_stage(rt->topology());
        {
            auto& cmd = first_stage;
            uint16_t msg = 0x18;
            if (!ctx.use_stage_in_ion) {
                HcInitConfig ic;
                ic.M = M;
                ic.hidden_size = g.hidden_size;
                ic.hc_mult = g.hc_mult;
                ic.tag_input = kTagActNeuron;
                ic.offset_input = scratch.neuron.hidden;
                ic.tag_output = kTagActNeuron;
                ic.offset_output = scratch.q4_base + scratch.hc.hc_res;
                ic.emit_end_barrier = true;
                ic.barrier_msg_id = msg++;
                emit_hc_init_4core(cmd, ic);
            }
            if (g.layers[0].ple.active) {
                const auto& ple = g.layers[0].ple;
                PleLayerConfig pc;
                pc.M = M;
                pc.hidden_size = g.hidden_size;
                pc.hc_mult = g.hc_mult;
                pc.ple_emb_dim = ple_emb_dim;
                pc.conv_kernel = ple.conv_kernel;
                pc.conv_dilation = ple.conv_dilation;
                pc.rms_eps = ple.rms_eps;
                pc.n_seqs = history.gdn_n_seqs;
                pc.conv_state_slot_stride = history.ple_conv_slot_bytes;
                pc.kv_weights_are_bf16 = (ple.ple_key->type == GGML_TYPE_BF16);
                pc.tag_act = kTagActNeuron;
                pc.offset_ple_emb = scratch.q4_base + scratch.hc.ple_emb;
                pc.offset_res_hc = scratch.q4_base + scratch.hc.hc_res;
                pc.offset_key = scratch.q4_base + scratch.hc.hc_gate;
                pc.offset_value = scratch.neuron.norm;
                pc.offset_conv_buf = scratch.q4_base + scratch.hc.ple_cbuf;
                pc.tag_weights = kTagLayerWeights;
                if (pc.kv_weights_are_bf16) {
                    pc.offset_w_key = wbuf0->offset_of(ple.ple_key);
                    pc.offset_w_value = wbuf0->offset_of(ple.ple_value);
                } else {
                    BufferContext* tb = nullptr;
                    RepackedTensorInfo mk, mv;
                    if (!resolve_weight_meta(ple.ple_key, tb, mk) ||
                        !resolve_weight_meta(ple.ple_value, tb, mv)) {
                        throw std::runtime_error("cv84x6-hc: missing ple_key/ple_value meta");
                    }
                    pc.key_bits = mk.weight_bits;
                    pc.key_sym_zp = mk.sym_zp_bf16;
                    pc.val_bits = mv.weight_bits;
                    pc.val_sym_zp = mv.sym_zp_bf16;
                    pc.group_size = mk.group_size;
                    pc.offset_w_key = mk.w_offset;
                    pc.offset_q_key = mk.q_offset;
                    pc.offset_w_value = mv.w_offset;
                    pc.offset_q_value = mv.q_offset;
                }
                pc.offset_norm_key = wbuf0->offset_of(ple.ple_norm_key);
                pc.offset_norm_query = wbuf0->offset_of(ple.ple_norm_query);
                pc.offset_norm_conv = wbuf0->offset_of(ple.ple_norm_conv);
                pc.tag_conv_w = 13u;
                pc.offset_conv_w = aux.layers[0].ple_conv_w_off;
                pc.tag_conv_state = opts.ple_conv_tag;
                pc.offset_conv_state = 0;
                pc.emit_end_barrier = true;
                pc.base_msg_id = msg;
                emit_ple_layer_4core(cmd, pc);
                msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 4u) & 0x3Fu));
            }
            emit_layer_attn_stage(opts, parts.routes, cmd, 0u, /*skip_attn_norm=*/false, msg);
            cmd.finalize();
            if (!scratch.gather) built.q4_stages[0] = upload_program(cmd);
        }

        // Generate layer programs in parallel. Keep ION allocation and uploads on
        // the caller thread, in layer order. Workers own disjoint command slots.
        parts.stages.reserve(n_layers);
        parts.posts.reserve(n_layers);
        for (size_t i = 0; i < n_layers; ++i) {
            parts.stages.emplace_back(rt->topology());
            parts.posts.emplace_back(rt->topology());
        }
        g_thread_pool().parallel_for(n_layers, 1u, [&](size_t first, size_t last) {
            for (size_t i = first; i < last; ++i) build_step(opts, parts, built, i + 1u);
        }, detail::WorkerPool::host_workers());
        // Sparse post-attention consumes the rows selected at the
        // preceding boundary. Join it to the next group rather than
        // synchronizing after the router.
        std::vector<const MultiCoreCmdBuffer*> span;
        MultiCoreCmdBuffer scoring(rt->topology());
        if (join_scores) {
            emit_score(scoring);
            scoring.finalize();
        }
        if (scratch.gather) span.push_back(&first_stage);
        for (size_t step = 1; step <= n_layers; ++step) {
            const bool post = use_qsa_sparse && step < n_layers &&
                              !g.layers[step].is_gdn && g.layers[step].qsa.active;
            if (!scratch.gather) {
                built.q4_stages[step] = upload_program(parts.stages[step - 1]);
                if (post) built.qsa_post_cmds[step] = upload_program(parts.posts[step]);
                continue;
            }
            span.push_back(&parts.stages[step - 1]);
            if (!boundary(step)) continue;
            if (post && join_scores) span.push_back(&scoring);
            built.q4_stages[step] = detail::StaticProgram::upload_groups(
                *rt, span, ctx.opt_mmap_ion, g_thread_pool(),
                [](size_t, const CoreCmdStream&, uint8_t*) {});
            span.clear();
            if (post) span.push_back(&parts.posts[step]);
        }

        auto ins = ctx.moe_decode_plans.emplace(plan_key, std::move(built));
        ctx.moe_decode_lru.push_back(plan_key);
        plan = &ins.first->second;
    }
    return plan;
}

} // namespace cv84x6::backend
