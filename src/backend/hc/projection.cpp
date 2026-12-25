#include "request.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"

#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

bool HcRequest::project_fa(const HcPrefill& opts, size_t i) {
    const auto& l = g.layers[i];
    // Step B1: bind linear KV writes by address; scattered writes retain
    // their explicit runs and bypass the cache.
    {
        GqaAttentionConfig ac;
        std::vector<TensorBinding> fa_inputs;
        if (all_same_stream) {
            ac.kv_write_runs = opts.linear_write ? std::vector<KvWriteRun>{{0u, M, 0u}} : scratch.fa_kv_write_runs;
            const uint64_t shift = opts.linear_write ? scratch.fa_kv_write_runs[0].cell_offset * graph.head_dim * 2ULL : 0;
            fa_inputs = make_base_inputs(true, false, false, !use_qsa_sparse, false, shift);
        } else {
            // Multi-stream Continuous Batching (B <= 8 equal-length streams, e.g. llama-server -np 4)
            if (history.gdn_n_seqs == 0u || history.gdn_n_seqs > GqaAttentionConfig::kMaxTagStreams ||
                (M % history.gdn_n_seqs) != 0u) {
                return false;
            }
            const uint32_t n_tps = M / history.gdn_n_seqs;
            fa_inputs = make_base_inputs(false, false, false, !use_qsa_sparse, false);
            ac.n_streams = history.gdn_n_seqs;
            ac.per_stream_kv_read = true;
            ac.per_token_kv_write = true;
            for (uint32_t s = 0; s < history.gdn_n_seqs; ++s) {
                const uint64_t cell0 = static_cast<uint64_t>(ctx.host_kidxs_buf[s * n_tps]);
                const uint32_t strm_s = static_cast<uint32_t>(cell0 / graph.max_seq);
                const uint32_t local_c = static_cast<uint32_t>(cell0 % graph.max_seq);
                for (uint32_t t = 1u; t < n_tps; ++t) {
                    if (static_cast<uint64_t>(ctx.host_kidxs_buf[s * n_tps + t]) != cell0 + t) {
                        return false;
                    }
                }
                ac.kv_read_tags[s] = kMoeMultiKvReadTags[s];
                ac.kv_write_tags[s] = kMoeMultiKvWriteTags[s];
                const uint64_t s_off = static_cast<uint64_t>(strm_s) * graph.kv_stream_bytes;
                fa_inputs.push_back({graph.kv_buf->base_addr + s_off,
                                     make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                fa_inputs.push_back({graph.kv_buf->base_addr + s_off + static_cast<uint64_t>(local_c) * l.head_dim * 2ULL,
                                     make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
            }
        }
        auto emit_projection = [&](MultiCoreCmdBuffer& cmd) {
            uint16_t msg = emit_hc_prefix(cmd, i);

            if (l.qsa.active) {
                if (use_qsa_sparse) {
                    QsaIndexerPrepConfig qc;
                    qc.M = M;
                    qc.hidden_size = g.hidden_size;
                    qc.idx_n_heads = l.qsa.idx_n_heads;
                    qc.idx_head_dim = l.qsa.idx_head_dim;
                    qc.rotary_dim = graph.rotary_dim;
                    qc.rope_interleaved = (l.qsa.rope.mode == GGML_ROPE_TYPE_NORMAL);
                    qc.rms_eps = l.qsa.qk_norm_eps;
                    qc.weights_are_bf16 = (l.qsa.index_q_proj->type == GGML_TYPE_BF16 &&
                                           l.qsa.index_k_proj->type == GGML_TYPE_BF16);
                    qc.tag_act = kTagActNeuron;
                    qc.offset_input = scratch.neuron.norm;
                    qc.offset_q_idx = scratch.q4_base + scratch.hc.qsa_qidx;
                    qc.offset_k_raw = scratch.q4_base + scratch.hc.qsa_kraw;
                    qc.tag_weights = kTagLayerWeights;
                    if (qc.weights_are_bf16) {
                        qc.offset_q_proj_w = wbuf0->offset_of(l.qsa.index_q_proj);
                        qc.offset_k_proj_w = wbuf0->offset_of(l.qsa.index_k_proj);
                    } else {
                        BufferContext* tb = nullptr;
                        RepackedTensorInfo mq, mk;
                        if (!resolve_weight_meta(l.qsa.index_q_proj, tb, mq) ||
                            !resolve_weight_meta(l.qsa.index_k_proj, tb, mk)) {
                            throw std::runtime_error("cv84x6-qwen4: missing indexer q/k proj meta");
                        }
                        qc.q_bits = mq.weight_bits;
                        qc.q_sym_zp = mq.sym_zp_bf16;
                        qc.k_bits = mk.weight_bits;
                        qc.k_sym_zp = mk.sym_zp_bf16;
                        qc.group_size = mq.group_size;
                        qc.offset_q_proj_w = mq.w_offset;
                        qc.offset_q_proj_q = mq.q_offset;
                        qc.offset_k_proj_w = mk.w_offset;
                        qc.offset_k_proj_q = mk.q_offset;
                    }
                    qc.offset_q_norm_w = wbuf0->offset_of(l.qsa.index_q_norm);
                    qc.tag_rope = kTagRopeMask;
                    qc.offset_rope_cos = scratch.rope.cos_off;
                    qc.offset_rope_sin = scratch.rope.sin_off;
                    qc.emit_end_barrier = true;
                    qc.base_msg_id = msg;
                    emit_qsa_indexer_prep_4core(cmd, qc);
                    msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 3u) & 0x3Fu));
                } else if (l.qsa.index_k_proj->type == GGML_TYPE_BF16) {
                    Bf16MatMulConfig mk;
                    mk.M = M;
                    mk.K = g.hidden_size;
                    mk.N = l.qsa.idx_head_dim;
                    mk.tag_input = kTagActNeuron;
                    mk.offset_input = scratch.neuron.norm;
                    mk.tag_output = kTagActNeuron;
                    mk.offset_output = scratch.q4_base + scratch.hc.qsa_kraw;
                    mk.tag_weight = kTagLayerWeights;
                    mk.offset_weight = wbuf0->offset_of(l.qsa.index_k_proj);
                    mk.emit_barriers = false;
                    emit_bf16_matmul_4core(cmd, mk);
                } else {
                    BufferContext* tb = nullptr;
                    RepackedTensorInfo mk_m;
                    if (!resolve_weight_meta(l.qsa.index_k_proj, tb, mk_m)) {
                        throw std::runtime_error("cv84x6-qwen4: missing indexer k_proj meta");
                    }
                    Dq2MatMulConfig mk;
                    mk.M = M;
                    mk.K = g.hidden_size;
                    mk.N = l.qsa.idx_head_dim;
                    mk.group_size = mk_m.group_size;
                    mk.weight_bits = mk_m.weight_bits;
                    mk.sym_zp_bf16 = mk_m.sym_zp_bf16;
                    mk.tag_input = kTagActNeuron;
                    mk.offset_input = scratch.neuron.norm;
                    mk.tag_output = kTagActNeuron;
                    mk.offset_output = scratch.q4_base + scratch.hc.qsa_kraw;
                    mk.tag_weight = kTagLayerWeights;
                    mk.tag_scale_zp = kTagLayerWeights;
                    mk.offset_weight = mk_m.w_offset;
                    mk.offset_scale_zp = mk_m.q_offset;
                    mk.emit_barriers = false;
                    emit_dq2_matmul_4core(cmd, mk);
                }
            }

            emit_qwen4_fa_qkv_proj_4core(cmd, l, M, g.hidden_size, scratch.neuron, msg);
            ac.M = M;
            // KV-write-only programs never read the growing archive.
            ac.kv_bucket = use_qsa_sparse ? 64u : kv_bucket_full;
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
            ac.kv_write_only = use_qsa_sparse;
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
            ac.emit_end_barrier = true;
            ac.barrier_msg_id = msg++;

            emit_gqa_attention_4core(cmd, ac);

            if (!use_qsa_sparse) {
                const uint32_t sk = (i < opts.prefill_selection.size()) ? opts.prefill_selection[i] : 0u;
                emit_qwen4_post_attn_to_router_4core(cmd, g, i, M, scratch.neuron, scratch.hc, scratch.q4_base,
                                                     wbuf0, aux, /*emit_wo=*/true, msg, nullptr, false,
                                                     sk, opts.prefill_iota_off);
            }
        };
        if (opts.linear_write) {
            const uint32_t sk = (!use_qsa_sparse && i < opts.prefill_selection.size()) ? opts.prefill_selection[i] : 0u;
            run_sparse_plan(ctx.sparse_stage_plans, make_stage_key(i, SparseStage::Projection, 0, sk), fa_inputs, emit_projection);
        } else {
            MultiCoreCmdBuffer cmd(rt->topology());
            emit_projection(cmd);
            launch_ephemeral_cmd(cmd, fa_inputs, 0);
        }
    }

    // Step B2: Update host QSA idx_cache mirror with k_raw + new_pool_idxs
    if (l.qsa.active) {
        std::vector<uint16_t> k_raw_h(static_cast<size_t>(M) * graph.idx_head_dim);
        const size_t kb = k_raw_h.size() * sizeof(uint16_t);
        if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
            ctx.neuron_ion.invalidate(static_cast<size_t>(scratch.q4_base + scratch.hc.qsa_kraw), kb);
            std::memcpy(k_raw_h.data(), static_cast<const uint8_t*>(ctx.neuron_ion.map()) + scratch.q4_base + scratch.hc.qsa_kraw, kb);
        } else {
            ctx.neuron_ion.download(k_raw_h.data(), kb, static_cast<size_t>(scratch.q4_base + scratch.hc.qsa_kraw));
        }
        ctx.qsa_idx_mirrors[l.qsa.idx_cache].last_pool_cells.clear();
        update_qsa_idx_cache_layer(ctx, l, M, graph.max_seq, graph.n_kv_streams,
                                   k_raw_h.data(), graph.host_idx_k_idxs.data(),
                                   graph.host_new_pool_idxs.data(), graph.host_new_pool_rep.data(),
                                   graph.host_new_pool_pos.data(), graph.n_new_pools, ctx.qsa_rope_table);
    }
    return true;
}

} // namespace cv84x6::backend
