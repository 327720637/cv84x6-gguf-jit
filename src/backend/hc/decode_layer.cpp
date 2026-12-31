#include "request.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"

#include <stdexcept>

namespace cv84x6::backend {

void HcRequest::emit_layer_attn_stage(const HcDecodeConfig& opts, const std::vector<MoeRouterTopKConfig>& routes,
                                      MultiCoreCmdBuffer& cmd, size_t idx, bool skip_attn_norm, uint16_t& msg) {
    const auto& l = g.layers[idx];
    auto next_m = [&]() {
        uint16_t c = msg;
        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
        return c;
    };
    // 1. HcMix_attn -> nlayout.norm, q4.hc_inj
    {
        HcMixConfig mc;
        mc.M = M;
        mc.has_inject = true;
        mc.skip_grouped_rmsnorm = skip_attn_norm;
        mc.tag_act = kTagActNeuron;
        mc.offset_res_hc = scratch.q4_base + scratch.hc.hc_res;
        mc.offset_xn = scratch.q4_base + scratch.hc.hc_xn;
        mc.offset_lo = scratch.q4_base + scratch.hc.hc_lo;
        mc.offset_gate = scratch.q4_base + scratch.hc.hc_gate;
        mc.offset_mixed = scratch.neuron.norm;
        mc.offset_inject = scratch.q4_base + scratch.hc.hc_inj;
        mc.emit_end_barrier = true;
        mc.base_msg_id = next_m();
        bind_hc_mix_weights(l.hc_attn, wbuf0, mc);
        emit_hc_mix_4core(cmd, mc);
        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 6u) & 0x3Fu));
    }
    // 2. Attention (GDN or FA + QSA k_raw)
    if (l.is_gdn) {
        emit_qwen4_gdn_attn_4core(cmd, l, M, g.hidden_size, scratch.neuron, wbuf0, graph.rec_buf,
                                  aux.layers[idx], history.gdn_conv4_layer_offs[idx],
                                  history.gdn_n_seqs, history.gdn_conv4_slot_bytes, history.gdn_rec_slot_bytes, msg);
        const bool defer_router = scratch.gather && !opts.is_batched;
        emit_qwen4_post_attn_to_router_4core(cmd, g, idx, M, scratch.neuron, scratch.hc, scratch.q4_base,
                                             wbuf0, aux, /*emit_wo=*/false, msg,
                                             scratch.gather ? &routes[idx] : nullptr, defer_router);
    } else {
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
                        throw std::runtime_error("cv84x6-hc: missing indexer q/k proj meta");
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
                qc.base_msg_id = next_m();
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
                mk.offset_output = raw_offset(idx);
                mk.tag_weight = kTagLayerWeights;
                mk.offset_weight = wbuf0->offset_of(l.qsa.index_k_proj);
                mk.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mk);
            } else {
                BufferContext* tb = nullptr;
                RepackedTensorInfo mk_m;
                if (!resolve_weight_meta(l.qsa.index_k_proj, tb, mk_m)) {
                    throw std::runtime_error("cv84x6-hc: missing indexer k_proj meta");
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
                mk.offset_output = raw_offset(idx);
                mk.tag_weight = kTagLayerWeights;
                mk.tag_scale_zp = kTagLayerWeights;
                mk.offset_weight = mk_m.w_offset;
                mk.offset_scale_zp = mk_m.q_offset;
                mk.emit_barriers = false;
                emit_dq2_matmul_4core(cmd, mk);
            }
        }
        emit_qwen4_fa_qkv_proj_4core(cmd, l, M, g.hidden_size, scratch.neuron, msg);
        GqaAttentionConfig ac;
        ac.M = M;
        ac.kv_bucket = use_qsa_sparse ? 64u : opts.kv_bucket;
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
        ac.kv_write_only = (use_qsa_sparse && l.qsa.active);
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
        if (opts.is_batched) {
            ac.n_streams = M;
            ac.per_stream_kv_read = true;
            ac.per_token_kv_write = true;
            for (uint32_t s = 0; s < M; ++s) {
                ac.kv_read_tags[s] = kMoeMultiKvReadTags[s];
                ac.kv_write_tags[s] = kMoeMultiKvWriteTags[s];
            }
        }
        ac.tag_rope_mask = kTagRopeMask;
        ac.offset_rope_cos = scratch.rope.cos_off;
        ac.offset_rope_sin = scratch.rope.sin_off;
        ac.offset_attn_mask = scratch.rope.mask_off;
        ac.offset_splitk_scratch = scratch.neuron.fa_splitk;
        const bool use_splitk = ac.can_shard_splitk(cmd.num_cores());
        if (ac.can_shard_queries(cmd.num_cores()) || ac.can_shard_streams(cmd.num_cores()) || use_splitk) {
            ac.kv_ready_msg_id = next_m();
        }
        if (use_splitk) {
            ac.splitk_ready_msg_id = next_m();
        }
        ac.emit_end_barrier = true;
        ac.barrier_msg_id = next_m();
        emit_gqa_attention_4core(cmd, ac);
        if (!(use_qsa_sparse && l.qsa.active)) {
            const bool defer_router = scratch.gather && !opts.is_batched;
            emit_qwen4_post_attn_to_router_4core(cmd, g, idx, M, scratch.neuron, scratch.hc, scratch.q4_base,
                                                 wbuf0, aux, /*emit_wo=*/true, msg,
                                                 scratch.gather ? &routes[idx] : nullptr, defer_router);
        }
    }
}

void HcRequest::build_step(const HcDecodeConfig& opts, HcStages& parts, CachedMoeDecodePlan& built, size_t step) {
    const size_t prev_l = step - 1u;
    const bool has_next = (step < n_layers);
    const bool next_is_gdn = has_next && g.layers[step].is_gdn;
    const bool next_has_ple = has_next && g.layers[step].ple.active;

    auto& merged = parts.stages[prev_l];
    const auto& pl = g.layers[prev_l];
    const auto& mw = graph.moe_w[prev_l];
    uint16_t msg = 0x20;
    if (scratch.gather) {
        if (!opts.is_batched) {
            // HcCombine owns the residual on this path. Fuse Router Top-K with
            // MoE FFN via emit_moe_routed_rows so Cores 1..3 overlap SharedExp
            // Phase 1 with Core 0 Top-K!
            auto ffn = make_gather_ffn(g, prev_l, mw, scratch.neuron, scratch.moe, parts.routes[prev_l], opts.p2_tn, false);
            const auto& proj = scratch.views[prev_l].projections;
            ffn.gate_sliced = proj[0];
            ffn.up_sliced = proj[1];
            ffn.down_sliced = proj[2];
            emit_moe_routed_rows(merged, parts.routes[prev_l], ffn, msg);
        } else {
            // Batched decode (M=2..8): compute SharedExp ONCE across all M rows
            // (single weight read!) with gate applied, then fuse shexp_out[row]
            // into each routed row's DownProj accumulator via fuse_residual_add.
            if (mw.has_shared) {
                auto sc = shared_expert_config(g, prev_l, mw, M, scratch.neuron, scratch.moe);
                sc.apply_shared_gate_to_out = mw.has_shared_gate;
                sc.emit_start_barrier = false;
                sc.emit_end_barrier = true;
                sc.base_msg_id = msg;
                emit_moe_shared_expert_prefill_4core(merged, sc);
                msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 4u) & 0x3Fu));
            }
            auto base_ffn = make_gather_ffn(g, prev_l, mw, scratch.neuron, scratch.moe, parts.routes[prev_l], opts.p2_tn, mw.has_shared);
            const auto& proj = scratch.views[prev_l].projections;
            base_ffn.gate_sliced = proj[0];
            base_ffn.up_sliced = proj[1];
            base_ffn.down_sliced = proj[2];
            base_ffn.has_shared_expert = false;
            base_ffn.has_shared_gate = false;
            for (uint32_t row = 0; row < M; ++row) {
                auto row_ffn = base_ffn;
                const uint64_t act_off = static_cast<uint64_t>(row) * g.hidden_size * sizeof(uint16_t);
                const uint64_t route_off = static_cast<uint64_t>(row) * pl.moe.top_k * kEuBytes;
                row_ffn.offset_top_idx_eu = parts.routes[prev_l].offset_top_idx_eu + route_off;
                row_ffn.offset_top_w_eu = parts.routes[prev_l].offset_top_w_eu + route_off;
                row_ffn.offset_norm_x = scratch.neuron.norm + act_off;
                row_ffn.offset_hidden = mw.has_shared
                                            ? (scratch.moe_base + scratch.moe.shexp_out + act_off)
                                            : (scratch.neuron.hidden + act_off);
                row_ffn.offset_out = scratch.neuron.hidden + act_off;
                emit_moe_ffn_decode_onchip_4core(merged, row_ffn, msg);
            }
        }
    } else {
        std::array<uint8_t, 8> gu_t = {16, 17, 18, 19, 20, 21, 22, 23};
        std::array<uint8_t, 8> dn_t = next_is_gdn
                                          ? std::array<uint8_t, 8>{24, 25, 26, 27, 28, 29, 5, 6}
                                          : std::array<uint8_t, 8>{24, 25, 26, 27, 28, 29, 14, 15};
        built.gu_tags[step] = gu_t;
        built.down_tags[step] = dn_t;

        MoeFfnDecodeConfig mc;
        mc.hidden_size = g.hidden_size;
        mc.ffn_exp_size = pl.moe.ffn_exp_size;
        mc.group_size = mw.group_size;
        mc.gate_bits = mw.gate_bits;
        mc.gate_sym_zp = mw.gate_sym_zp;
        mc.up_bits = mw.up_bits;
        mc.up_sym_zp = mw.up_sym_zp;
        mc.down_bits = mw.down_bits;
        mc.down_sym_zp = mw.down_sym_zp;
        mc.slots.resize(pl.moe.top_k);
        for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
            auto& sl = mc.slots[s];
            sl.tag_gate_w = gu_t[s]; sl.tag_gate_q = gu_t[s];
            sl.tag_up_w   = gu_t[s]; sl.tag_up_q   = gu_t[s];
            sl.tag_down_w = dn_t[s]; sl.tag_down_q = dn_t[s];
            sl.offset_gate_w = mw.gate_w; sl.offset_gate_q = mw.gate_q;
            sl.offset_up_w   = mw.up_w;   sl.offset_up_q   = mw.up_q;
            sl.offset_down_w = mw.down_w; sl.offset_down_q = mw.down_q;
        }
        mc.tag_routing_w = kTagRopeMask;
        mc.offset_routing_w = scratch.routing_w_off;
        mc.routing_w_eu_padded = opts.eu_pad_rw;
        mc.has_shared_expert = mw.has_shared;
        mc.has_shared_gate = mw.has_shared_gate;
        mc.ffn_shexp_size = pl.moe.ffn_shexp_size;
        mc.shexp_gate_bits = mw.sh_gate_bits;
        mc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
        mc.shexp_up_bits = mw.sh_up_bits;
        mc.shexp_up_sym_zp = mw.sh_up_sym_zp;
        mc.shexp_down_bits = mw.sh_down_bits;
        mc.shexp_down_sym_zp = mw.sh_down_sym_zp;
        mc.tag_shexp_weights = kTagLayerWeights;
        mc.offset_shexp_gate_w = mw.sh_gate_w; mc.offset_shexp_gate_q = mw.sh_gate_q;
        mc.offset_shexp_up_w   = mw.sh_up_w;   mc.offset_shexp_up_q   = mw.sh_up_q;
        mc.offset_shexp_down_w = mw.sh_down_w; mc.offset_shexp_down_q = mw.sh_down_q;
        mc.offset_shexp_gate_inp = mw.sh_gate_inp;
        mc.shared_gate_bf16 = mw.sh_gate_bf16;
        mc.tag_act = kTagActNeuron;
        mc.offset_norm_x = scratch.neuron.norm;
        mc.offset_hidden = scratch.neuron.hidden;
        mc.offset_out = scratch.neuron.hidden; // Pure FFN output (no plain residual add — HcCombine does it!)
        mc.offset_moe_swiglu = scratch.moe_base + scratch.moe.packed_swiglu;
        mc.offset_shexp_swiglu = scratch.moe_base + scratch.moe.shexp_swiglu;
        mc.offset_ep_partial = scratch.moe_base + scratch.moe.ep_partial;
        mc.fuse_residual_add = false;
        mc.decode_mode = opts.dec_mode;
        mc.max_phase2_tn = opts.p2_tn;
        mc.emit_start_barrier = false;
        mc.emit_end_barrier = true;
        mc.base_msg_id = 0x18;

        emit_moe_ffn_decode_4core(merged, mc);
    }

    // HcCombine_ffn_{prev_l}: fuse next Grouped RMSNorm unless next_has_ple!
    {
        HcCombineConfig cc;
        cc.M = M;
        cc.hidden_size = g.hidden_size;
        cc.hc_mult = g.hc_mult;
        cc.tag_act = kTagActNeuron;
        cc.offset_res_hc = scratch.q4_base + scratch.hc.hc_res;
        cc.offset_block_out = scratch.neuron.hidden;
        cc.offset_inject = scratch.q4_base + scratch.hc.hc_inj;
        cc.offset_res_out = scratch.q4_base + scratch.hc.hc_res;
        if (!next_has_ple && (has_next || !ctx.stage_output_keep_in_ion)) {
            cc.fuse_next_rmsnorm = true;
            cc.next_rms_eps = has_next ? g.layers[step].hc_attn.rms_eps : g.hc_head.rms_eps;
            cc.tag_next_norm_w = kTagLayerWeights;
            cc.offset_next_norm_w = wbuf0->offset_of(
                has_next ? g.layers[step].hc_attn.w_norm : g.hc_head.w_norm);
            cc.offset_next_xn = scratch.q4_base + scratch.hc.hc_xn;
        }
        cc.emit_end_barrier = true;
        cc.barrier_msg_id = msg++;
        emit_hc_combine_4core(merged, cc);
    }

    if (has_next) {
        if (next_has_ple) {
            const auto& ple = g.layers[step].ple;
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
            pc.offset_conv_w = aux.layers[step].ple_conv_w_off;
            pc.tag_conv_state = opts.ple_conv_tag;
            pc.offset_conv_state = 0;
            pc.emit_end_barrier = true;
            pc.base_msg_id = msg;
            emit_ple_layer_4core(merged, pc);
            msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 4u) & 0x3Fu));
        }
        emit_layer_attn_stage(opts, parts.routes, merged, step, /*skip_attn_norm=*/!next_has_ple, msg);
        merged.finalize();

        // Precompile the indexed gather and attention together.
        if (use_qsa_sparse && !next_is_gdn && g.layers[step].qsa.active) {
            const auto& ql = g.layers[step];
            const uint64_t sp_one = align_up_sz(
                static_cast<size_t>(ql.n_kv_heads) * scratch.qsa_sparse_kv_b * ql.head_dim * 2u, 4096u);
            auto& pcmd = parts.posts[step];
            uint16_t pmsg = 0x18;
            if (!direct_archive) {
                QsaSparseGatherKvConfig gc;
                gc.n_kv_heads = ql.n_kv_heads;
                gc.head_dim = ql.head_dim;
                gc.src_max_seq = graph.max_seq;
                gc.dst_max_seq = scratch.qsa_sparse_kv_b;
                gc.tag_src_k = kTagKvKRead; gc.offset_src_k = graph.kv_buf->offset_of(ql.k_cache);
                gc.tag_src_v = kTagKvVRead; gc.offset_src_v = graph.kv_buf->offset_of(ql.v_cache);
                gc.tag_dst_k = gc.tag_dst_v = opts.sparse_tag;
                gc.offset_dst_v = sp_one;
                gc.emit_end_barrier = true;
                gc.barrier_msg_id = pmsg++;
                emit_qsa_indexed_gather_kv(pcmd, gc, opts.sparse_tag, 2u * sp_one);
            }
            GqaAttentionConfig ac;
            ac.M = 1u;
            ac.kv_bucket = scratch.qsa_sparse_kv_b;
            ac.max_seq = direct_archive ? graph.max_seq : scratch.qsa_sparse_kv_b;
            ac.n_heads = ql.n_heads;
            ac.n_kv_heads = ql.n_kv_heads;
            ac.head_dim = ql.head_dim;
            ac.rotary_dim = graph.rotary_dim;
            ac.rope_interleaved = (ql.rope.mode == GGML_ROPE_TYPE_NORMAL);
            ac.attn_scale = ql.attn_scale;
            ac.has_qk_norm = (ql.q_norm_w != nullptr);
            ac.attn_output_gate = ql.attn_output_gate;
            ac.rms_eps = ql.qk_norm_eps;
            ac.skip_kv_write = true;
            ac.tag_q = kTagActNeuron; ac.offset_q = scratch.neuron.q;
            ac.tag_k = kTagActNeuron; ac.offset_k = scratch.neuron.k;
            ac.tag_v = kTagActNeuron; ac.offset_v = scratch.neuron.v;
            ac.tag_out = kTagActNeuron; ac.offset_out = scratch.neuron.attn_out;
            ac.tag_qk_norm_w = kTagLayerWeights;
            if (ql.q_norm_w) ac.offset_q_norm_w = wbuf0->offset_of(ql.q_norm_w);
            if (ql.k_norm_w) ac.offset_k_norm_w = wbuf0->offset_of(ql.k_norm_w);
            ac.tag_kv_k_read = direct_archive ? kTagKvKRead : opts.sparse_tag;
            ac.tag_kv_v_read = direct_archive ? kTagKvVRead : opts.sparse_tag;
            ac.offset_kv_k_read = direct_archive ? graph.kv_buf->offset_of(ql.k_cache) : 0;
            ac.offset_kv_v_read = direct_archive ? graph.kv_buf->offset_of(ql.v_cache) : sp_one;
            ac.tag_kv_rows = direct_archive ? opts.sparse_tag : 0;
            ac.tag_rope_mask = kTagRopeMask;
            ac.offset_rope_cos = scratch.rope.cos_off;
            ac.offset_rope_sin = scratch.rope.sin_off;
            ac.offset_attn_mask = scratch.rope.mask_off;
            ac.emit_end_barrier = true;
            ac.barrier_msg_id = pmsg++;
            emit_gqa_attention_4core(pcmd, ac);
            const bool defer_router = scratch.gather && !opts.is_batched;
            emit_qwen4_post_attn_to_router_4core(pcmd, g, step, 1u, scratch.neuron, scratch.hc, scratch.q4_base,
                                                 wbuf0, aux, /*emit_wo=*/true, pmsg,
                                                 scratch.gather ? &parts.routes[step] : nullptr, defer_router);
            pcmd.finalize();
        }
    } else if (ctx.stage_output_keep_in_ion) {
        merged.finalize();
    } else {
        // Final HC head mixer (skip_grouped_rmsnorm = true!) + LM Head
        HcMixConfig hmc;
        hmc.M = M;
        hmc.has_inject = false;
        hmc.skip_grouped_rmsnorm = true;
        hmc.tag_act = kTagActNeuron;
        hmc.offset_res_hc = scratch.q4_base + scratch.hc.hc_res;
        hmc.offset_xn = scratch.q4_base + scratch.hc.hc_xn;
        hmc.offset_lo = scratch.q4_base + scratch.hc.hc_lo;
        hmc.offset_gate = scratch.q4_base + scratch.hc.hc_gate;
        hmc.offset_mixed = scratch.neuron.norm;
        hmc.emit_end_barrier = true;
        hmc.base_msg_id = msg;
        bind_hc_mix_weights(g.hc_head, wbuf0, hmc);
        emit_hc_mix_4core(merged, hmc);

        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
            throw std::runtime_error("cv84x6-hc: missing lm_head meta");
        }
        Dq2MatMulConfig lm;
        lm.M = M;
        lm.K = g.hidden_size;
        lm.N = g.vocab_size;
        lm.group_size = hmeta.group_size;
        lm.weight_bits = hmeta.weight_bits;
        lm.sym_zp_bf16 = hmeta.sym_zp_bf16;
        lm.tag_input = kTagActNeuron;
        lm.offset_input = scratch.neuron.norm;
        lm.tag_output = kTagLogitsOut;
        lm.offset_output = 0;
        lm.tag_weight = kTagLayerWeights;
        lm.tag_scale_zp = kTagLayerWeights;
        lm.offset_weight = hmeta.w_offset;
        lm.offset_scale_zp = hmeta.q_offset;
        lm.emit_barriers = true;
        lm.start_msg_id = 0x18;
        lm.end_msg_id = 0x19;
        emit_dq2_matmul_4core(merged, lm);
        merged.finalize();
    }
}

} // namespace cv84x6::backend
