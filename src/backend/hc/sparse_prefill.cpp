#include "request.hpp"
#include "backend/workers.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"

#include <stdexcept>

namespace cv84x6::backend {

bool HcRequest::sparse_prefill(HcPrefill& opts) {
    // Sparse prefill or scattered multi-sequence KV writes.
    // Cache HcInit, PLE, LastCombine, and SharedExp across chunks and chain on TPU coprocessor FIFO.
    ProgramPtr hc_init_prog;
    if (!ctx.use_stage_in_ion) {
        const BackendContext::SparseKey hc_init_key{
            g.structural_hash, 0x50000000ULL, M, scratch.neuron.hidden, scratch.q4_base + scratch.hc.hc_res};
        hc_init_prog = get_cached_aux(hc_init_key, [&](MultiCoreCmdBuffer& cmd) {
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
        });
        auto req = hc_init_prog->request;
        req.inputs = make_base_inputs(false, false, false, false, false);
        // Safe to chain async when layer 0 uses cached/static commands (not ephemeral pool_slot 0).
        if (g.layers[0].is_gdn || opts.linear_write) {
            rt->launch_async(req);
        } else {
            rt->launch_sync(req);
        }
        ctx.stats.multi_fullnet_launches++;
    }

    prepare_qsa_plans(opts);
    std::vector<float> rscores_fallback;
    for (size_t i = 0; i < n_layers; ++i) {
        const auto& l = g.layers[i];
        // Keep the PLE program alive until the attention submission consumes it.
        auto ple_keepalive = run_ple(opts, i);
        if (l.is_gdn) {
            run_sparse_plan(ctx.sparse_gdn_plans, gdn_key(opts, i), make_base_inputs(false, true, false, true, false),
                            [&](MultiCoreCmdBuffer& cmd) { emit_gdn(cmd, i, opts); });
        } else {
            if (!project_fa(opts, i)) return false;
            if (use_qsa_sparse) sparse_attention(opts, i);
        }
        run_experts(opts, i, rscores_fallback);
    }

    // Complete last layer's HcCombine_ffn (cached in sparse_shexp_plans, syncs the FIFO tail!)
    {
        const BackendContext::SparseKey last_comb_key{
            g.structural_hash, 0x50000002ULL, M, scratch.q4_base + scratch.hc.hc_res, scratch.neuron.hidden, scratch.q4_base + scratch.hc.hc_inj};
        auto lc_prog = get_cached_aux(last_comb_key, [&](MultiCoreCmdBuffer& cmd) {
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
        });
        auto lreq = lc_prog->request;
        lreq.inputs = make_base_inputs(false, false, false, false, false);
        rt->launch_sync(lreq);
        ctx.stats.multi_fullnet_launches++;
    }
    return true;
}

BackendContext::SparseKey HcRequest::make_stage_key(size_t layer_idx, SparseStage phase, uint32_t bucket,
                                                    uint32_t select_k) {
    const auto& sl = g.layers[layer_idx];
    return BackendContext::SparseKey{
        g.structural_hash, layer_idx, M, history.gdn_n_seqs, scratch.q4_base, static_cast<uint64_t>(phase), bucket, graph.max_seq,
        graph.kv_buf->offset_of(sl.k_cache), graph.kv_buf->offset_of(sl.v_cache), scratch.rope.mask_off, select_k};
}

void HcRequest::prepare_qsa_plans(HcPrefill& opts) {
    // Precompile any missing dense QSA Stage::Attention plans across all FA layers in parallel
    // so a new >4K bucket costs ~20ms (8 threads) instead of ~160ms serialized across 10 layers.
    const uint32_t dense_kv_cap = (M >= 64u) ? 16384u : 4096u;
    opts.dense_qsa_prefill =
        use_qsa_sparse && kv_bucket_full <= dense_kv_cap && !env_flag("CV84X6_NO_QSA_DENSE_MASK");
    if (opts.dense_qsa_prefill) {
        std::vector<size_t> missing_fa;
        for (size_t li = 0; li < n_layers; ++li) {
            const uint32_t sk = (li < opts.prefill_selection.size()) ? opts.prefill_selection[li] : 0u;
            if (!g.layers[li].is_gdn &&
                !ctx.sparse_stage_plans.find(make_stage_key(li, SparseStage::Attention, kv_bucket_full, sk))) {
                missing_fa.push_back(li);
            }
        }
        if (missing_fa.size() > 1u) {
            std::vector<MultiCoreCmdBuffer> att_bufs;
            att_bufs.reserve(missing_fa.size());
            for (size_t k = 0; k < missing_fa.size(); ++k) att_bufs.emplace_back(rt->topology());
            g_thread_pool().parallel_for(missing_fa.size(), 1u, [&](size_t pb, size_t pe) {
                for (size_t k = pb; k < pe; ++k) {
                    const size_t li = missing_fa[k];
                    const auto& sl = g.layers[li];
                    auto& cmd = att_bufs[k];
                    uint16_t smsg = 0x18;
                    GqaAttentionConfig ac;
                    ac.M = M;
                    ac.kv_bucket = kv_bucket_full;
                    ac.max_seq = graph.max_seq;
                    ac.n_heads = sl.n_heads;
                    ac.n_kv_heads = sl.n_kv_heads;
                    ac.head_dim = sl.head_dim;
                    ac.rotary_dim = graph.rotary_dim;
                    ac.rope_interleaved = (sl.rope.mode == GGML_ROPE_TYPE_NORMAL);
                    ac.attn_scale = sl.attn_scale;
                    ac.has_qk_norm = (sl.q_norm_w != nullptr);
                    ac.attn_output_gate = sl.attn_output_gate;
                    ac.rms_eps = sl.qk_norm_eps;
                    ac.skip_kv_write = true;
                    ac.tag_q = kTagActNeuron; ac.offset_q = scratch.neuron.q;
                    ac.tag_k = kTagActNeuron; ac.offset_k = scratch.neuron.k;
                    ac.tag_v = kTagActNeuron; ac.offset_v = scratch.neuron.v;
                    ac.tag_out = kTagActNeuron; ac.offset_out = scratch.neuron.attn_out;
                    ac.tag_qk_norm_w = kTagLayerWeights;
                    if (sl.q_norm_w) ac.offset_q_norm_w = wbuf0->offset_of(sl.q_norm_w);
                    if (sl.k_norm_w) ac.offset_k_norm_w = wbuf0->offset_of(sl.k_norm_w);
                    ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = graph.kv_buf->offset_of(sl.k_cache);
                    ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = graph.kv_buf->offset_of(sl.v_cache);
                    ac.tag_rope_mask = kTagRopeMask;
                    ac.offset_rope_cos = scratch.rope.cos_off;
                    ac.offset_rope_sin = scratch.rope.sin_off;
                    ac.offset_attn_mask = scratch.rope.mask_off;
                    ac.emit_end_barrier = true;
                    ac.barrier_msg_id = smsg++;
                    emit_gqa_attention_4core(cmd, ac);
                    const uint32_t sk = (li < opts.prefill_selection.size()) ? opts.prefill_selection[li] : 0u;
                    emit_qwen4_post_attn_to_router_4core(cmd, g, li, M, scratch.neuron, scratch.hc, scratch.q4_base,
                                                         wbuf0, aux, /*emit_wo=*/true, smsg, nullptr, false,
                                                         sk, opts.prefill_iota_off);
                    cmd.finalize();
                }
            }, detail::WorkerPool::host_workers());
            for (size_t k = 0; k < missing_fa.size(); ++k) {
                const size_t li = missing_fa[k];
                const uint32_t sk = (li < opts.prefill_selection.size()) ? opts.prefill_selection[li] : 0u;
                cache_program(ctx.sparse_stage_plans,
                              make_stage_key(li, SparseStage::Attention, kv_bucket_full, sk),
                              att_bufs[k]);
            }
        }
    }
}

ProgramPtr HcRequest::run_ple(const HcPrefill& opts, size_t i) {
    const auto& l = g.layers[i];
    // A. Optional PLE layer (cached in sparse_shexp_plans, launched async before layer i's Attn!)
    ProgramPtr ple_keepalive;
    if (l.ple.active) {
        const BackendContext::SparseKey ple_key{
            g.structural_hash, 0x50000001ULL + i, M, history.gdn_n_seqs, history.ple_conv_slot_bytes,
            scratch.q4_base + scratch.hc.ple_emb, scratch.q4_base + scratch.hc.hc_res, scratch.neuron.norm};
        ple_keepalive = get_cached_aux(ple_key, [&](MultiCoreCmdBuffer& cmd) {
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
        });
        auto preq = ple_keepalive->request;
        preq.inputs = make_base_inputs(false, false, true, false, false);
        if (l.is_gdn || opts.linear_write) {
            rt->launch_async(preq);
        } else {
            rt->launch_sync(preq);
        }
        ctx.stats.multi_fullnet_launches++;
    }
    return ple_keepalive;
}

} // namespace cv84x6::backend
