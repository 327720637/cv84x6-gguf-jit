#include "request.hpp"
#include "backend/workers.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"

#include <stdexcept>

namespace cv84x6::backend {

CachedMoePrefillAttnPlan* HcRequest::prefill_plan(const HcPrefill& opts) {
    const uint64_t pkey = g.structural_hash ^
                          (static_cast<uint64_t>(M) * 0x9e3779b97f4a7c15ULL) ^
                          (static_cast<uint64_t>(kv_bucket_full) * 0x517cc1b727220a95ULL) ^
                          (static_cast<uint64_t>(history.gdn_n_seqs) << 42) ^
                          (static_cast<uint64_t>(scratch.rope.mask_off) << 20) ^
                          (static_cast<uint64_t>(opts.gdn_fp32_p ? 1u : 0u) << 57) ^
                          (static_cast<uint64_t>(opts.static_shexp_en ? 1u : 0u) << 58) ^
                          (static_cast<uint64_t>(opts.equal_multistream_write ? 1u : 0u) << 59) ^
                          (static_cast<uint64_t>(opts.prefill_iota_off != 0 ? 1u : 0u) << 60) ^
                          (static_cast<uint64_t>(scratch.rope.diagonal_mask ? 1u : 0u) << 61) ^
                          (static_cast<uint64_t>(ctx.use_stage_in_ion ? 1u : 0u) << 62) ^
                          0x51573450ULL;
    CachedMoePrefillAttnPlan* pplan = nullptr;
    auto pit = ctx.moe_prefill_plans.find(pkey);
    if (pit != ctx.moe_prefill_plans.end()) {
        pplan = &pit->second;
        ctx.stats.plan_cache_hits++;
    } else {
        ctx.stats.plan_cache_misses++;
        if (ctx.moe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans &&
            !ctx.moe_prefill_lru.empty()) {
            uint64_t ev = ctx.moe_prefill_lru.front();
            ctx.moe_prefill_lru.pop_front();
            ctx.moe_prefill_plans.erase(ev);
        }
        CachedMoePrefillAttnPlan built;
        built.neuron_layout = scratch.neuron;
        built.moe_scratch = scratch.moe;
        built.rope_layout = scratch.rope;
        built.chunk_M = M;
        built.kv_bucket = kv_bucket_full;
        built.max_experts = graph.max_experts;
        built.attn_router_cmds.resize(n_layers);
        built.shexp_cmds.resize(n_layers);

        // 1. HcInit cmd (omitted on PP stage r > 0 where stage_in_ion already holds 4-stream hc_res)
        if (!ctx.use_stage_in_ion) {
            MultiCoreCmdBuffer cmd(rt->topology());
            HcInitConfig ic;
            ic.M = M;
            ic.hidden_size = g.hidden_size;
            ic.hc_mult = g.hc_mult;
            ic.tag_input = kTagActNeuron;
            ic.offset_input = scratch.neuron.hidden;
            ic.tag_output = kTagActNeuron;
            ic.offset_output = scratch.q4_base + scratch.hc.hc_res;
            ic.emit_end_barrier = true;
            ic.barrier_msg_id = 0x18;
            emit_hc_init_4core(cmd, ic);
            cmd.finalize();
            built.q4_hc_init_cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        }
        // 2. Last HcCombine_ffn cmd
        {
            MultiCoreCmdBuffer cmd(rt->topology());
            HcCombineConfig cc;
            cc.M = M;
            cc.hidden_size = g.hidden_size;
            cc.hc_mult = g.hc_mult;
            cc.tag_act = kTagActNeuron;
            cc.offset_res_hc = scratch.q4_base + scratch.hc.hc_res;
            cc.offset_block_out = scratch.neuron.hidden;
            cc.offset_inject = scratch.q4_base + scratch.hc.hc_inj;
            cc.offset_res_out = scratch.q4_base + scratch.hc.hc_res;
            cc.fuse_next_rmsnorm = false;
            cc.emit_end_barrier = true;
            cc.barrier_msg_id = 0x18;
            emit_hc_combine_4core(cmd, cc);
            cmd.finalize();
            built.q4_last_combine_cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        }
        // 3. Optional PLE cmd (with preceding HcCombine_ffn if ple_idx > 0)
        for (size_t i = 0; i < n_layers; ++i) {
            if (!g.layers[i].ple.active) continue;
            const auto& l = g.layers[i];
            MultiCoreCmdBuffer cmd(rt->topology());
            uint16_t pmsg = 0x18;
            if (i > 0u) {
                HcCombineConfig cc;
                cc.M = M;
                cc.hidden_size = g.hidden_size;
                cc.hc_mult = g.hc_mult;
                cc.tag_act = kTagActNeuron;
                cc.offset_res_hc = scratch.q4_base + scratch.hc.hc_res;
                cc.offset_block_out = scratch.neuron.hidden;
                cc.offset_inject = scratch.q4_base + scratch.hc.hc_inj;
                cc.offset_res_out = scratch.q4_base + scratch.hc.hc_res;
                cc.fuse_next_rmsnorm = false;
                cc.emit_end_barrier = true;
                cc.barrier_msg_id = pmsg++;
                emit_hc_combine_4core(cmd, cc);
            }
            PleLayerConfig pc;
            pc.M = M;
            pc.hidden_size = g.hidden_size;
            pc.hc_mult = g.hc_mult;
            pc.ple_emb_dim = ple_emb_dim;
            pc.conv_kernel = l.ple.conv_kernel;
            pc.conv_dilation = l.ple.conv_dilation;
            pc.rms_eps = l.ple.rms_eps;
            pc.n_seqs = history.gdn_n_seqs;
            pc.conv_state_slot_stride = history.ple_conv_slot_bytes;
            pc.kv_weights_are_bf16 = (l.ple.ple_key->type == GGML_TYPE_BF16);
            pc.tag_act = kTagActNeuron;
            pc.offset_ple_emb = scratch.q4_base + scratch.hc.ple_emb;
            pc.offset_res_hc = scratch.q4_base + scratch.hc.hc_res;
            pc.offset_key = scratch.q4_base + scratch.hc.hc_gate;
            pc.offset_value = scratch.neuron.norm;
            pc.offset_conv_buf = scratch.q4_base + scratch.hc.ple_cbuf;
            pc.tag_weights = kTagLayerWeights;
            if (pc.kv_weights_are_bf16) {
                pc.offset_w_key = wbuf0->offset_of(l.ple.ple_key);
                pc.offset_w_value = wbuf0->offset_of(l.ple.ple_value);
            } else {
                BufferContext* tb = nullptr;
                RepackedTensorInfo mk, mv;
                if (!resolve_weight_meta(l.ple.ple_key, tb, mk) ||
                    !resolve_weight_meta(l.ple.ple_value, tb, mv)) {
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
            pc.offset_norm_key = wbuf0->offset_of(l.ple.ple_norm_key);
            pc.offset_norm_query = wbuf0->offset_of(l.ple.ple_norm_query);
            pc.offset_norm_conv = wbuf0->offset_of(l.ple.ple_norm_conv);
            pc.tag_conv_w = 13u;
            pc.offset_conv_w = aux.layers[i].ple_conv_w_off;
            pc.tag_conv_state = kTagGdnConvState;
            pc.offset_conv_state = 0;
            pc.emit_end_barrier = true;
            pc.base_msg_id = pmsg;
            emit_ple_layer_4core(cmd, pc);
            cmd.finalize();
            built.q4_ple_cmd = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
            break;
        }

        // Pin shared programs for the lifetime of this plan, including after LRU eviction.
        built.q4_gdn_cmds.resize(n_layers);
        std::vector<MultiCoreCmdBuffer> attn_bufs;
        std::vector<MultiCoreCmdBuffer> sh_bufs;
        attn_bufs.reserve(n_layers);
        sh_bufs.reserve(n_layers);
        for (size_t i = 0; i < n_layers; ++i) {
            if (g.layers[i].is_gdn) built.q4_gdn_cmds[i] = ctx.sparse_gdn_plans.find(gdn_key(opts, i));
            if (opts.static_shexp_en && graph.moe_w[i].has_shared) {
                built.shexp_cmds[i] = ctx.sparse_shexp_plans.find(shexp_key(i));
            }
            attn_bufs.emplace_back(rt->topology());
            sh_bufs.emplace_back(rt->topology());
        }
        // Contiguous ranges spread periodic FA layers across workers.
        g_thread_pool().parallel_for(n_layers, 1u, [&](size_t first, size_t last) {
            for (size_t i = first; i < last; ++i) {
                const auto& l = g.layers[i];
                const auto& mw = graph.moe_w[i];
                auto& cmd = attn_bufs[i];
                if (l.is_gdn) {
                    if (!built.q4_gdn_cmds[i]) {
                        emit_gdn(cmd, i, opts);
                        cmd.finalize();
                    }
                } else {
                    uint16_t msg = emit_hc_prefix(cmd, i);
                    if (l.qsa.active) {
                        if (l.qsa.index_k_proj->type == GGML_TYPE_BF16) {
                            Bf16MatMulConfig mk;
                            mk.M = M; mk.K = g.hidden_size; mk.N = l.qsa.idx_head_dim;
                            mk.tag_input = kTagActNeuron; mk.offset_input = scratch.neuron.norm;
                            mk.tag_output = kTagActNeuron; mk.offset_output = scratch.q4_base + scratch.hc.qsa_kraw;
                            mk.tag_weight = kTagLayerWeights; mk.offset_weight = wbuf0->offset_of(l.qsa.index_k_proj);
                            mk.emit_barriers = false;
                            emit_bf16_matmul_4core(cmd, mk);
                        } else {
                            BufferContext* tb = nullptr;
                            RepackedTensorInfo mk_m;
                            if (!resolve_weight_meta(l.qsa.index_k_proj, tb, mk_m)) {
                                throw std::runtime_error("cv84x6-hc: missing indexer k_proj meta");
                            }
                            Dq2MatMulConfig mk;
                            mk.M = M; mk.K = g.hidden_size; mk.N = l.qsa.idx_head_dim;
                            mk.group_size = mk_m.group_size; mk.weight_bits = mk_m.weight_bits;
                            mk.sym_zp_bf16 = mk_m.sym_zp_bf16;
                            mk.tag_input = kTagActNeuron; mk.offset_input = scratch.neuron.norm;
                            mk.tag_output = kTagActNeuron; mk.offset_output = scratch.q4_base + scratch.hc.qsa_kraw;
                            mk.tag_weight = kTagLayerWeights; mk.tag_scale_zp = kTagLayerWeights;
                            mk.offset_weight = mk_m.w_offset; mk.offset_scale_zp = mk_m.q_offset;
                            mk.emit_barriers = false;
                            emit_dq2_matmul_4core(cmd, mk);
                        }
                    }
                    emit_qwen4_fa_qkv_proj_4core(cmd, l, M, g.hidden_size, scratch.neuron, msg);
                    GqaAttentionConfig ac;
                    ac.M = M;
                    ac.kv_bucket = kv_bucket_full;
                    ac.max_seq = graph.max_seq;
                    ac.n_heads = l.n_heads;
                    ac.n_kv_heads = l.n_kv_heads;
                    ac.head_dim = l.head_dim;
                    ac.rotary_dim = graph.rotary_dim;
                    ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                    ac.attn_scale = l.attn_scale;
                    ac.has_qk_norm = (l.q_norm_w != nullptr);
                    ac.attn_output_gate = l.attn_output_gate;
                    ac.rms_eps = l.qk_norm_eps;
                    if (opts.equal_multistream_write) {
                        ac.n_streams = history.gdn_n_seqs;
                        ac.per_stream_kv_read = true;
                        ac.per_token_kv_write = true;
                        for (uint32_t s = 0; s < history.gdn_n_seqs; ++s) {
                            ac.kv_read_tags[s] = kMoeMultiKvReadTags[s];
                            ac.kv_write_tags[s] = kMoeMultiKvWriteTags[s];
                        }
                    } else {
                        // Tag-shifted write: kTagKvKWrite/kTagKvVWrite shifted by kv_pos_start * head_dim * 2!
                        ac.kv_write_runs = {KvWriteRun{0u, M, 0u}};
                    }
                    ac.tag_q = kTagActNeuron; ac.offset_q = scratch.neuron.q;
                    ac.tag_k = kTagActNeuron; ac.offset_k = scratch.neuron.k;
                    ac.tag_v = kTagActNeuron; ac.offset_v = scratch.neuron.v;
                    ac.tag_out = kTagActNeuron; ac.offset_out = scratch.neuron.attn_out;
                    ac.tag_qk_norm_w = kTagLayerWeights;
                    if (l.q_norm_w) ac.offset_q_norm_w = wbuf0->offset_of(l.q_norm_w);
                    if (l.k_norm_w) ac.offset_k_norm_w = wbuf0->offset_of(l.k_norm_w);
                    ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = graph.kv_buf->offset_of(l.k_cache);
                    ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = graph.kv_buf->offset_of(l.v_cache);
                    ac.tag_kv_k_write = kTagKvKWrite; ac.offset_kv_k_write = graph.kv_buf->offset_of(l.k_cache);
                    ac.tag_kv_v_write = kTagKvVWrite; ac.offset_kv_v_write = graph.kv_buf->offset_of(l.v_cache);
                    ac.tag_rope_mask = kTagRopeMask;
                    ac.offset_rope_cos = scratch.rope.cos_off;
                    ac.offset_rope_sin = scratch.rope.sin_off;
                    ac.offset_attn_mask = scratch.rope.mask_off;
                    ac.causal_suffix = scratch.rope.diagonal_mask;
                    ac.diagonal_mask = scratch.rope.diagonal_mask;
                    ac.emit_end_barrier = true;
                    if (ac.can_shard_queries(cmd.num_cores())) ac.kv_ready_msg_id = msg++;
                    ac.barrier_msg_id = msg++;
                    emit_gqa_attention_4core(cmd, ac);
                    const uint32_t sk = (i < opts.prefill_selection.size()) ? opts.prefill_selection[i] : 0u;
                    emit_qwen4_post_attn_to_router_4core(cmd, g, i, M, scratch.neuron, scratch.hc, scratch.q4_base,
                                                         wbuf0, aux, /*emit_wo=*/true, msg, nullptr, false,
                                                         sk, opts.prefill_iota_off);
                    cmd.finalize();
                }

                if (opts.static_shexp_en && mw.has_shared && !built.shexp_cmds[i]) {
                    const auto sc = shared_expert_config(g, i, mw, M, scratch.neuron, scratch.moe);
                    emit_moe_shared_expert_prefill_4core(sh_bufs[i], sc);
                    sh_bufs[i].finalize();
                }
            }
        }, detail::WorkerPool::host_workers());
        for (size_t i = 0; i < n_layers; ++i) {
            if (g.layers[i].is_gdn) {
                if (!built.q4_gdn_cmds[i]) {
                    built.q4_gdn_cmds[i] = cache_program(ctx.sparse_gdn_plans, gdn_key(opts, i), attn_bufs[i]);
                }
            } else {
                built.attn_router_cmds[i] = detail::StaticProgram::share(*rt, attn_bufs[i], ctx.opt_mmap_ion);
            }
            if (opts.static_shexp_en && graph.moe_w[i].has_shared && !built.shexp_cmds[i]) {
                built.shexp_cmds[i] = cache_program(ctx.sparse_shexp_plans, shexp_key(i), sh_bufs[i]);
            }
        }
        auto ins = ctx.moe_prefill_plans.emplace(pkey, std::move(built));
        ctx.moe_prefill_lru.push_back(pkey);
        pplan = &ins.first->second;
    }
    return pplan;
}

} // namespace cv84x6::backend
