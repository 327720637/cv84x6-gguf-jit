// SPDX-License-Identifier: Apache-2.0
#include "tp_hc_internal.hpp"
#include "cv84x6/jit_c2c.hpp"
#include "qsa_pool.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

namespace {

struct TpHcDecodeParams {
    bool is_batched = false;
    uint32_t p2_tn = 512;
    bool gdn_fp32 = false;
    bool want_c2c_bcast = false;
    bool want_sharded_router = false;
    bool direct_archive = false;
    bool join_scores = false;
    bool settled = false;
    uint32_t qsa_sparse_kv_b = 64;
    uint32_t eff_score_width = 0;
    uint32_t plan_kv_bucket = 64;
    uint8_t ple_conv_tag = 16;
};

void build_tp_hc_decode_rank_plan(TpHcExecContext& exec,
                                  const TpHcDecodeParams& dp,
                                  size_t r,
                                  TpHcRankPlan& pl) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    const auto& rg = exec.rank_g[r];
    auto& sc = *ctx.multi_sub_ctxs[r];
    auto& st = exec.rs[r];
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;
    const uint32_t M = exec.M;

    pl.M = M;
    pl.kv_bucket = dp.plan_kv_bucket;
    pl.qsa_sparse_kv_b = dp.qsa_sparse_kv_b;
    pl.qsa_score_width = dp.eff_score_width;
    pl.vocab_rank = rg.vocab_size;
    pl.ple_conv_tag = dp.ple_conv_tag;
    pl.use_qsa_sparse = exec.use_qsa_sparse;
    pl.direct_archive = dp.direct_archive;
    pl.join_scores = dp.join_scores;
    pl.neuron = plan_neuron_layout(
        M, rg.hidden_size, st.graph.max_ffn_exp,
        st.graph.n_heads ? st.graph.n_heads : 8u,
        st.graph.n_kv_heads ? st.graph.n_kv_heads : 1u,
        st.graph.head_dim ? st.graph.head_dim : 256u,
        st.graph.any_attn_gate, st.graph.gdn_nk, st.graph.gdn_nv, st.graph.gdn_hd, false);
    pl.moe = plan_moe_scratch_layout(
        M, rg.hidden_size, st.graph.max_ffn_exp, st.graph.max_top_k, st.graph.max_ffn_shexp, M >= 8u);
    pl.hc = plan_qwen4_scratch_layout(
        M, rg.hidden_size, rg.hc_mult, rg.hc_low_rank,
        exec.ple_emb_dim, st.graph.ple_hist, st.history.gdn_n_seqs,
        st.graph.idx_n_heads, st.graph.idx_head_dim);
    pl.moe_base = pl.neuron.total_bytes;
    pl.q4_base = pl.moe_base + pl.moe.total_bytes;
    pl.raw_base = align_up_sz(pl.q4_base + pl.hc.total_bytes, 64u);
    pl.raw_stride = align_up_sz(static_cast<size_t>(M) * st.graph.idx_head_dim * 2u, 64u);
    pl.guard_base = pl.raw_base + n_layers * pl.raw_stride;
    pl.route_score_bytes = align_up_sz(static_cast<size_t>(M) * st.graph.max_experts * sizeof(float), 64u);
    const size_t route_w_bytes = align_up_sz(static_cast<size_t>(M) * st.graph.max_top_k * kEuBytes, 64u);
    pl.guard_stride = pl.route_score_bytes + route_w_bytes;
    pl.guard_bytes = pl.guard_stride * n_layers;
    pl.rope = plan_rope_mask_layout(M, st.graph.rotary_dim, std::max<uint32_t>(64u, dp.plan_kv_bucket));
    pl.rope_total_bytes = static_cast<size_t>(pl.rope.total_bytes);
    if (dp.direct_archive) {
        pl.qsa_indices_off = align_up_sz(
            static_cast<size_t>(pl.rope.mask_off) + static_cast<size_t>(M) * dp.qsa_sparse_kv_b * sizeof(float),
            256u);
        pl.rope_total_bytes = align_up_sz(
            static_cast<size_t>(pl.qsa_indices_off) + static_cast<size_t>(dp.qsa_sparse_kv_b) * sizeof(uint32_t),
            256u);
        pl.qsa_bcast_bytes = static_cast<uint32_t>(
            pl.rope_total_bytes - static_cast<size_t>(pl.rope.mask_off));
    } else {
        pl.qsa_bcast_bytes = M * dp.plan_kv_bucket * static_cast<uint32_t>(sizeof(float));
    }

    MultiCoreCmdBuffer cmd(st.rt->topology());
    uint16_t msg = 0x18;
    uint32_t c2c_seq = 0;
    const uint32_t ar_elems = M * rg.hidden_size;
    auto next_m = [&]() {
        uint16_t c = msg;
        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
        return c;
    };

    const size_t ple_b_plan = g.has_ple ? (static_cast<size_t>(M) * exec.ple_emb_dim * sizeof(uint16_t)) : 0u;
    pl.c2c_bcast_inputs = dp.want_c2c_bcast &&
                          pl.rope_total_bytes <= 512u * 1024u &&
                          (pl.rope_total_bytes & 1u) == 0u &&
                          ple_b_plan <= 512u * 1024u;
    pl.c2c_bcast_bf16_only = !pl.c2c_bcast_inputs && dp.want_c2c_bcast &&
                             ple_b_plan <= 512u * 1024u;
    if (pl.c2c_bcast_inputs) {
        emit_c2c_broadcast_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                 group.c2c_status().topology_kind, kTagActNeuron,
                                 pl.neuron.hidden,
                                 M * rg.hidden_size * static_cast<uint32_t>(sizeof(uint16_t)),
                                 msg, c2c_seq, /*skip_start_barrier=*/true);
        if (ple_b_plan > 0) {
            emit_c2c_broadcast_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                     group.c2c_status().topology_kind, kTagActNeuron,
                                     pl.q4_base + pl.hc.ple_emb,
                                     static_cast<uint32_t>(ple_b_plan),
                                     msg, c2c_seq, /*skip_start_barrier=*/true);
        }
        emit_c2c_broadcast_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                 group.c2c_status().topology_kind, kTagRopeMask,
                                 0ULL, static_cast<uint32_t>(pl.rope.total_bytes),
                                 msg, c2c_seq, /*skip_start_barrier=*/true);
    } else if (pl.c2c_bcast_bf16_only) {
        emit_c2c_broadcast_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                 group.c2c_status().topology_kind, kTagActNeuron,
                                 pl.neuron.hidden,
                                 M * rg.hidden_size * static_cast<uint32_t>(sizeof(uint16_t)),
                                 msg, c2c_seq, /*skip_start_barrier=*/true);
        if (ple_b_plan > 0) {
            emit_c2c_broadcast_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                     group.c2c_status().topology_kind, kTagActNeuron,
                                     pl.q4_base + pl.hc.ple_emb,
                                     static_cast<uint32_t>(ple_b_plan),
                                     msg, c2c_seq, /*skip_start_barrier=*/true);
        }
    }

    // HcInit: hidden -> hc_res
    {
        HcInitConfig ic;
        ic.M = M;
        ic.hidden_size = rg.hidden_size;
        ic.hc_mult = rg.hc_mult;
        ic.tag_input = kTagActNeuron;
        ic.offset_input = pl.neuron.hidden;
        ic.tag_output = kTagActNeuron;
        ic.offset_output = pl.q4_base + pl.hc.hc_res;
        ic.emit_end_barrier = true;
        ic.barrier_msg_id = next_m();
        emit_hc_init_4core(cmd, ic);
    }

    for (size_t i = 0; i < n_layers; ++i) {
        const auto& l = rg.layers[i];
        const auto& mw = st.graph.moe_w[i];
        const bool skip_attn_norm = (i > 0u && !l.ple.active);

        if (l.ple.active) {
            emit_ple_layer_tp(cmd, rg, i, M, exec.ple_emb_dim, pl.neuron, pl.hc, pl.q4_base,
                              st.wbuf, *st.aux, st.history, dp.ple_conv_tag, msg);
        }

        // 1. HcMix_attn -> neuron.norm, hc.hc_inj
        {
            HcMixConfig mc;
            mc.M = M;
            mc.has_inject = true;
            mc.skip_grouped_rmsnorm = skip_attn_norm;
            mc.tag_act = kTagActNeuron;
            mc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
            mc.offset_xn = pl.q4_base + pl.hc.hc_xn;
            mc.offset_lo = pl.q4_base + pl.hc.hc_lo;
            mc.offset_gate = pl.q4_base + pl.hc.hc_gate;
            mc.offset_mixed = pl.neuron.norm;
            mc.offset_inject = pl.q4_base + pl.hc.hc_inj;
            mc.emit_end_barrier = true;
            mc.base_msg_id = next_m();
            bind_hc_mix_weights(l.hc_attn, st.wbuf, mc);
            emit_hc_mix_4core(cmd, mc);
            msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 6u) & 0x3Fu));
        }

        // 2. Sharded Attention (GDN or FA + QSA k_raw + wo) -> partial neuron.hidden
        if (l.is_gdn) {
            emit_qwen4_gdn_attn_4core(cmd, l, M, rg.hidden_size, pl.neuron, st.wbuf, st.graph.rec_buf,
                                      st.aux->layers[i], st.history.gdn_conv4_layer_offs[i],
                                      st.history.gdn_n_seqs, st.history.gdn_conv4_slot_bytes,
                                      st.history.gdn_rec_slot_bytes, msg);
        } else {
            const bool split_qsa_here = exec.use_qsa_sparse && l.qsa.active;
            if (l.qsa.active) {
                if (split_qsa_here) {
                    if (r == 0u) {
                        emit_qsa_prep_tp(cmd, l, M, rg.hidden_size, st.graph.rotary_dim,
                                         pl.neuron.norm, pl.q4_base + pl.hc.qsa_qidx,
                                         pl.q4_base + pl.hc.qsa_kraw, pl.rope, st.wbuf, msg);
                    }
                } else if (r == 0u) {
                    const uint64_t raw_off = pl.raw_base + i * pl.raw_stride;
                    if (l.qsa.index_k_proj->type == GGML_TYPE_BF16) {
                        Bf16MatMulConfig mk;
                        mk.M = M; mk.K = rg.hidden_size; mk.N = l.qsa.idx_head_dim;
                        mk.tag_input = kTagActNeuron; mk.offset_input = pl.neuron.norm;
                        mk.tag_output = kTagActNeuron; mk.offset_output = raw_off;
                        mk.tag_weight = kTagLayerWeights;
                        mk.offset_weight = st.wbuf->offset_of(l.qsa.index_k_proj);
                        mk.emit_barriers = false;
                        emit_bf16_matmul_4core(cmd, mk);
                    } else {
                        BufferContext* tb = nullptr;
                        RepackedTensorInfo mk_m;
                        if (!resolve_weight_meta(l.qsa.index_k_proj, tb, mk_m)) {
                            throw std::runtime_error("cv84x6-tp-hc: missing indexer k_proj meta");
                        }
                        Dq2MatMulConfig mk;
                        mk.M = M; mk.K = rg.hidden_size; mk.N = l.qsa.idx_head_dim;
                        mk.group_size = mk_m.group_size; mk.weight_bits = mk_m.weight_bits;
                        mk.sym_zp_bf16 = mk_m.sym_zp_bf16;
                        mk.tag_input = kTagActNeuron; mk.offset_input = pl.neuron.norm;
                        mk.tag_output = kTagActNeuron; mk.offset_output = raw_off;
                        mk.tag_weight = kTagLayerWeights; mk.tag_scale_zp = kTagLayerWeights;
                        mk.offset_weight = mk_m.w_offset; mk.offset_scale_zp = mk_m.q_offset;
                        mk.emit_barriers = false;
                        emit_dq2_matmul_4core(cmd, mk);
                    }
                }
            }
            emit_qwen4_fa_qkv_proj_4core(cmd, l, M, rg.hidden_size, pl.neuron, msg);
            GqaAttentionConfig ac;
            ac.M = M;
            ac.kv_bucket = split_qsa_here ? 64u : exec.kv_bucket;
            ac.max_seq = st.graph.max_seq;
            ac.n_heads = l.n_heads;
            ac.n_kv_heads = l.n_kv_heads;
            ac.head_dim = l.head_dim;
            ac.rotary_dim = st.graph.rotary_dim;
            ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
            ac.attn_scale = l.attn_scale;
            ac.has_qk_norm = (l.q_norm_w != nullptr);
            ac.attn_output_gate = l.attn_output_gate;
            ac.rms_eps = l.qk_norm_eps;
            ac.kv_write_only = split_qsa_here;
            ac.tag_q = kTagActNeuron; ac.offset_q = pl.neuron.q;
            ac.tag_k = kTagActNeuron; ac.offset_k = pl.neuron.k;
            ac.tag_v = kTagActNeuron; ac.offset_v = pl.neuron.v;
            ac.tag_out = kTagActNeuron; ac.offset_out = pl.neuron.attn_out;
            ac.tag_qk_norm_w = kTagLayerWeights;
            if (l.q_norm_w) ac.offset_q_norm_w = st.wbuf->offset_of(l.q_norm_w);
            if (l.k_norm_w) ac.offset_k_norm_w = st.wbuf->offset_of(l.k_norm_w);
            ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = st.graph.kv_buf->offset_of(l.k_cache);
            ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = st.graph.kv_buf->offset_of(l.v_cache);
            ac.tag_kv_k_write = kTagKvKWrite; ac.offset_kv_k_write = st.graph.kv_buf->offset_of(l.k_cache);
            ac.tag_kv_v_write = kTagKvVWrite; ac.offset_kv_v_write = st.graph.kv_buf->offset_of(l.v_cache);
            if (dp.is_batched) {
                ac.n_streams = M;
                ac.per_stream_kv_read = true;
                ac.per_token_kv_write = true;
                for (uint32_t s = 0; s < M; ++s) {
                    ac.kv_read_tags[s] = kMoeMultiKvReadTags[s];
                    ac.kv_write_tags[s] = kMoeMultiKvWriteTags[s];
                }
            }
            ac.tag_rope_mask = kTagRopeMask;
            ac.offset_rope_cos = pl.rope.cos_off;
            ac.offset_rope_sin = pl.rope.sin_off;
            ac.offset_attn_mask = pl.rope.mask_off;
            ac.offset_splitk_scratch = pl.neuron.fa_splitk;
            const bool use_splitk = !split_qsa_here && ac.can_shard_splitk(cmd.num_cores());
            if (!split_qsa_here &&
                (ac.can_shard_queries(cmd.num_cores()) || ac.can_shard_streams(cmd.num_cores()) || use_splitk)) {
                ac.kv_ready_msg_id = next_m();
            }
            if (use_splitk) {
                ac.splitk_ready_msg_id = next_m();
            }
            ac.emit_end_barrier = true;
            ac.barrier_msg_id = next_m();
            emit_gqa_attention_4core(cmd, ac);

            if (split_qsa_here) {
                // End current C2C segment here so Rank 0 can score QSA pools & write exact top-K mask!
                // Build single-group joined variant (appending QSA score directly before finalize)
                // so CDMA programs always stay strictly single-group!
                if (dp.join_scores && r == 0u) {
                    MultiCoreCmdBuffer jcmd = cmd;
                    emit_qsa_score_tp(jcmd, M, dp.eff_score_width, st.graph,
                                      pl.q4_base + pl.hc.qsa_qidx,
                                      kTpQsaPoolTag, kTpQsaMaskTag, kTpQsaScoresTag,
                                      next_m());
                    jcmd.finalize();
                    pl.fused_segs_joined.push_back(
                        detail::StaticProgram::upload(*st.rt, jcmd, sc.opt_mmap_ion));
                }
                cmd.finalize();
                pl.fused_segs.push_back(detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion));
                pl.qsa_seg_layers.push_back(i);
                cmd = MultiCoreCmdBuffer(st.rt->topology());
                msg = 0x18;
                c2c_seq = 0;
                if (pl.c2c_bcast_inputs) {
                    emit_c2c_broadcast_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                             group.c2c_status().topology_kind, kTagRopeMask,
                                             pl.rope.mask_off,
                                             pl.qsa_bcast_bytes,
                                             msg, c2c_seq, /*skip_start_barrier=*/true);
                }
                ac.kv_bucket = dp.plan_kv_bucket;
                ac.kv_write_only = false;
                ac.skip_kv_write = true;
                if (dp.direct_archive) {
                    ac.tag_kv_rows = kTagRopeMask;
                    ac.offset_kv_rows = pl.qsa_indices_off;
                }
                const bool sp_splitk = ac.can_shard_splitk(cmd.num_cores());
                ac.kv_ready_msg_id = 0;
                ac.splitk_ready_msg_id = sp_splitk ? next_m() : 0;
                ac.emit_end_barrier = true;
                ac.barrier_msg_id = next_m();
                emit_gqa_attention_4core(cmd, ac);
            }
            emit_fa_wo_proj(cmd, l, M, rg.hidden_size, pl.neuron, msg);
        }

        // 3. Hardware C2C AllReduce after Attention (exact full attn output on all ranks!)
        if (!exec.ffn_only) {
            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                          group.c2c_status().topology_kind, kTagActNeuron,
                                          pl.neuron.hidden, pl.neuron.hidden,
                                          ar_elems, msg, c2c_seq, /*skip_start_barrier=*/true);
            msg = 0x18;
        }

        // 4. HcCombine_attn + HcMix_ffn + Router Top-K (identical on both ranks!)
        auto route = make_router_topk(rg, *st.aux, i, pl.neuron);
        route.M = M;
        route.index_scale = st.views[i].scale;
        route.compensated_norm = true;
        route.tag_scratch = kTagActNeuron;
        route.offset_router_scores = pl.guard_base + i * pl.guard_stride;
        route.offset_top_idx_eu = dp.is_batched ? (pl.moe_base + pl.moe.packed_in)
                                                : (pl.moe_base + pl.moe.top_idx_eu);
        route.offset_top_w_eu = route.offset_router_scores + pl.route_score_bytes;
        if (dp.want_sharded_router) {
            route.router_shard_count = static_cast<uint32_t>(n_ranks);
            const bool cas_flag =
                (n_ranks == 4u && group.c2c_status().topology_kind == C2cTopologyKind::QuadCascade);
            route.router_shard_rank =
                static_cast<uint32_t>(r) | (cas_flag ? kRouterShardCascadeFlag : 0u);
            route.router_c2c_seq = &c2c_seq;
        }
        const bool defer_router = !dp.is_batched;
        emit_qwen4_post_attn_to_router_4core(cmd, rg, i, M, pl.neuron, pl.hc, pl.q4_base,
                                             st.wbuf, *st.aux, /*emit_wo=*/false, msg, &route,
                                             defer_router);

        // 5. Sharded MoE FFN (fuse_residual_add = false -> partial FFN in neuron.hidden!)
        if (!dp.is_batched) {
            auto ffn = make_gather_ffn(rg, i, mw, pl.neuron, pl.moe, route, dp.p2_tn, false);
            const auto& proj = st.views[i].projections;
            ffn.gate_sliced = proj[0];
            ffn.up_sliced = proj[1];
            ffn.down_sliced = proj[2];
            emit_moe_routed_rows(cmd, route, ffn, msg);
        } else {
            if (mw.has_shared) {
                auto sc_sh = shared_expert_config(rg, i, mw, M, pl.neuron, pl.moe);
                sc_sh.apply_shared_gate_to_out = mw.has_shared_gate;
                sc_sh.emit_start_barrier = false;
                sc_sh.emit_end_barrier = true;
                sc_sh.base_msg_id = msg;
                emit_moe_shared_expert_prefill_4core(cmd, sc_sh);
                msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 4u) & 0x3Fu));
            }
            auto base_ffn = make_gather_ffn(rg, i, mw, pl.neuron, pl.moe, route, dp.p2_tn, mw.has_shared);
            const auto& proj = st.views[i].projections;
            base_ffn.gate_sliced = proj[0];
            base_ffn.up_sliced = proj[1];
            base_ffn.down_sliced = proj[2];
            base_ffn.has_shared_expert = false;
            base_ffn.has_shared_gate = false;
            for (uint32_t row = 0; row < M; ++row) {
                auto row_ffn = base_ffn;
                const uint64_t act_off = static_cast<uint64_t>(row) * rg.hidden_size * sizeof(uint16_t);
                const uint64_t r_off = static_cast<uint64_t>(row) * l.moe.top_k * kEuBytes;
                row_ffn.offset_top_idx_eu = route.offset_top_idx_eu + r_off;
                row_ffn.offset_top_w_eu = route.offset_top_w_eu + r_off;
                row_ffn.offset_norm_x = pl.neuron.norm + act_off;
                row_ffn.offset_hidden = mw.has_shared
                                            ? (pl.moe_base + pl.moe.shexp_out + act_off)
                                            : (pl.neuron.hidden + act_off);
                row_ffn.offset_out = pl.neuron.hidden + act_off;
                emit_moe_ffn_decode_onchip_4core(cmd, row_ffn, msg);
            }
        }

        // 6. Hardware C2C AllReduce after MoE FFN (exact full FFN output on all ranks!)
        emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                      group.c2c_status().topology_kind, kTagActNeuron,
                                      pl.neuron.hidden, pl.neuron.hidden,
                                      ar_elems, msg, c2c_seq, /*skip_start_barrier=*/true);
        msg = 0x18;

        // 7. HcCombine_ffn (fused with next layer's HcMix_attn or HcHead RMSNorm!)
        const bool has_next = (i + 1u < n_layers);
        const bool next_has_ple = has_next && rg.layers[i + 1u].ple.active;
        {
            HcCombineConfig cc;
            cc.M = M;
            cc.hidden_size = rg.hidden_size;
            cc.hc_mult = rg.hc_mult;
            cc.tag_act = kTagActNeuron;
            cc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
            cc.offset_block_out = pl.neuron.hidden;
            cc.offset_inject = pl.q4_base + pl.hc.hc_inj;
            cc.offset_res_out = pl.q4_base + pl.hc.hc_res;
            if (!next_has_ple) {
                cc.fuse_next_rmsnorm = true;
                cc.next_rms_eps = has_next ? rg.layers[i + 1u].hc_attn.rms_eps : rg.hc_head.rms_eps;
                cc.tag_next_norm_w = kTagLayerWeights;
                cc.offset_next_norm_w = st.wbuf->offset_of(
                    has_next ? rg.layers[i + 1u].hc_attn.w_norm : rg.hc_head.w_norm);
                cc.offset_next_xn = pl.q4_base + pl.hc.hc_xn;
            }
            cc.emit_end_barrier = true;
            cc.barrier_msg_id = next_m();
            emit_hc_combine_4core(cmd, cc);
        }
    }

    // 8. Final HcHead + Sharded LM Head -> logits_ion [M, vocab_rank]
    {
        HcMixConfig hmc;
        hmc.M = M;
        hmc.has_inject = false;
        hmc.skip_grouped_rmsnorm = true;
        hmc.tag_act = kTagActNeuron;
        hmc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
        hmc.offset_xn = pl.q4_base + pl.hc.hc_xn;
        hmc.offset_lo = pl.q4_base + pl.hc.hc_lo;
        hmc.offset_gate = pl.q4_base + pl.hc.hc_gate;
        hmc.offset_mixed = pl.neuron.norm;
        hmc.emit_end_barrier = true;
        hmc.base_msg_id = next_m();
        bind_hc_mix_weights(rg.hc_head, st.wbuf, hmc);
        emit_hc_mix_4core(cmd, hmc);

        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(rg.lm_head_w, hb, hmeta)) {
            throw std::runtime_error("cv84x6-tp-hc: missing lm_head meta");
        }
        Dq2MatMulConfig lm;
        lm.M = M;
        lm.K = rg.hidden_size;
        lm.N = rg.vocab_size;
        lm.group_size = hmeta.group_size;
        lm.weight_bits = hmeta.weight_bits;
        lm.sym_zp_bf16 = hmeta.sym_zp_bf16;
        lm.tag_input = kTagActNeuron;
        lm.offset_input = pl.neuron.norm;
        lm.tag_output = kTagLogitsOut;
        lm.offset_output = 0;
        lm.tag_weight = kTagLayerWeights;
        lm.tag_scale_zp = kTagLayerWeights;
        lm.offset_weight = hmeta.w_offset;
        lm.offset_scale_zp = hmeta.q_offset;
        lm.emit_barriers = true;
        lm.start_msg_id = 0x18;
        emit_dq2_matmul_4core(cmd, lm);
    }

    cmd.finalize();
    pl.fused_segs.push_back(detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion));
}

void stage_and_prepare_tp_hc_decode_rank(TpHcExecContext& exec,
                                         const TpHcDecodeParams& dp,
                                         TpHcRankPlan& pl,
                                         size_t r,
                                         const std::vector<float>& hcos,
                                         const std::vector<float>& hsin,
                                         const std::vector<float>& hmask,
                                         size_t in_bytes,
                                         size_t ple_bytes,
                                         size_t cs_bytes,
                                         size_t mask_bytes) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    auto& sc0 = *ctx.multi_sub_ctxs[0];
    auto& sc = *ctx.multi_sub_ctxs[r];
    auto& st = exec.rs[r];
    const uint32_t M = exec.M;

    const size_t need_neu = pl.guard_base + pl.guard_bytes;
    const size_t need_rm = pl.rope_total_bytes;
    const size_t need_log = static_cast<size_t>(M) * pl.vocab_rank * sizeof(uint16_t);
    sc.ensure_ion(sc.neuron_ion, need_neu);
    sc.ensure_ion(sc.rope_mask_ion, need_rm);
    sc.ensure_ion(sc.logits_ion, need_log);
    if (pl.join_scores && r == 0u) {
        sc.ensure_ion(sc.qsa_scores_ion,
                      align_up_sz(static_cast<size_t>(M) * dp.eff_score_width * sizeof(float), 4096u));
    }

    const bool skip_host_inputs = pl.c2c_bcast_inputs && (r > 0u);
    const bool skip_host_bf16 = skip_host_inputs || (pl.c2c_bcast_bf16_only && (r > 0u));
    if (!skip_host_bf16) {
        if (sc.opt_mmap_ion && sc.neuron_ion.is_mapped()) {
            auto* np = static_cast<uint8_t*>(sc.neuron_ion.map());
            std::memcpy(np + pl.neuron.hidden, ctx.host_bf16_in.data(), in_bytes);
            sc.neuron_ion.flush(static_cast<size_t>(pl.neuron.hidden), in_bytes);
            if (ple_bytes > 0) {
                std::memcpy(np + pl.q4_base + pl.hc.ple_emb, exec.host_ple_bf16.data(), ple_bytes);
                sc.neuron_ion.flush(static_cast<size_t>(pl.q4_base + pl.hc.ple_emb), ple_bytes);
            }
        } else {
            sc.neuron_ion.upload(ctx.host_bf16_in.data(), in_bytes, static_cast<size_t>(pl.neuron.hidden));
            if (ple_bytes > 0) {
                sc.neuron_ion.upload(exec.host_ple_bf16.data(), ple_bytes, static_cast<size_t>(pl.q4_base + pl.hc.ple_emb));
            }
        }
    }
    if (!skip_host_inputs) {
        if (sc.opt_mmap_ion && sc.rope_mask_ion.is_mapped()) {
            auto* rp = static_cast<uint8_t*>(sc.rope_mask_ion.map());
            std::memcpy(rp + pl.rope.cos_off, hcos.data(), cs_bytes);
            std::memcpy(rp + pl.rope.sin_off, hsin.data(), cs_bytes);
            if (!exec.use_qsa_sparse) {
                std::memcpy(rp + pl.rope.mask_off, hmask.data(), mask_bytes);
            }
            const size_t lo = std::min({static_cast<size_t>(pl.rope.cos_off),
                                        static_cast<size_t>(pl.rope.sin_off),
                                        exec.use_qsa_sparse ? static_cast<size_t>(pl.rope.cos_off)
                                                            : static_cast<size_t>(pl.rope.mask_off)});
            const size_t hi = std::max({static_cast<size_t>(pl.rope.cos_off) + cs_bytes,
                                        static_cast<size_t>(pl.rope.sin_off) + cs_bytes,
                                        exec.use_qsa_sparse ? (static_cast<size_t>(pl.rope.sin_off) + cs_bytes)
                                                            : (static_cast<size_t>(pl.rope.mask_off) + mask_bytes)});
            sc.rope_mask_ion.flush(lo, hi - lo);
        } else {
            const size_t lo = std::min({static_cast<size_t>(pl.rope.cos_off),
                                        static_cast<size_t>(pl.rope.sin_off),
                                        exec.use_qsa_sparse ? static_cast<size_t>(pl.rope.cos_off)
                                                            : static_cast<size_t>(pl.rope.mask_off)});
            const size_t hi = std::max({static_cast<size_t>(pl.rope.cos_off) + cs_bytes,
                                        static_cast<size_t>(pl.rope.sin_off) + cs_bytes,
                                        exec.use_qsa_sparse ? (static_cast<size_t>(pl.rope.sin_off) + cs_bytes)
                                                            : (static_cast<size_t>(pl.rope.mask_off) + mask_bytes)});
            if (hi - lo <= 65536u) {
                std::vector<uint8_t> merged(hi - lo, 0);
                std::memcpy(merged.data() + (pl.rope.cos_off - lo), hcos.data(), cs_bytes);
                std::memcpy(merged.data() + (pl.rope.sin_off - lo), hsin.data(), cs_bytes);
                if (!exec.use_qsa_sparse) {
                    std::memcpy(merged.data() + (pl.rope.mask_off - lo), hmask.data(), mask_bytes);
                }
                sc.rope_mask_ion.upload(merged.data(), merged.size(), lo);
            } else {
                sc.rope_mask_ion.upload(hcos.data(), cs_bytes, static_cast<size_t>(pl.rope.cos_off));
                sc.rope_mask_ion.upload(hsin.data(), cs_bytes, static_cast<size_t>(pl.rope.sin_off));
                if (!exec.use_qsa_sparse) {
                    sc.rope_mask_ion.upload(hmask.data(), mask_bytes, static_cast<size_t>(pl.rope.mask_off));
                }
            }
        }
    } // !skip_host_inputs

    // Build or reuse PreparedLaunches for every segment
    const uint64_t kv_stream_off = static_cast<uint64_t>(exec.strm0) * st.graph.kv_stream_bytes;
    const uint64_t kv_pos0 = static_cast<uint64_t>(sc0.host_kidxs_buf[0] % st.graph.max_seq);
    const uint64_t kv_w_shift = kv_pos0 * st.graph.head_dim * 2ULL;

    uint64_t ahash = sc.neuron_ion.device_addr() ^
                     (st.wbuf->base_addr * 0x9e3779b97f4a7c15ULL) ^
                     (sc.rope_mask_ion.device_addr() * 0x517cc1b727220a95ULL) ^
                     (st.aux_base * 0x94d049bb133111ebULL) ^
                     (sc.logits_ion.device_addr() * 0xbf58476d1ce4e5b9ULL) ^
                     (st.history.gdn_conv4_run_base * 0x165667b19e3779f9ULL) ^
                     (st.history.gdn_rec_run_base * 0x2545f4914f6cdd1dULL) ^
                     (st.history.ple_conv_run_base * 0x6c62272e07bb0142ULL);
    if (pl.join_scores && r == 0u) {
        ahash ^= (sc.qsa_mask_ion.device_addr() * 0x369dea0f31a53f85ULL) ^
                 (sc.qsa_scores_ion.device_addr() * 0x27bb2ee687b0b0fdULL);
    }

    if (pl.prep_addrs_hash != ahash || pl.seg_preps.size() != pl.fused_segs.size()) {
        pl.seg_preps.clear();
        pl.seg_preps.reserve(pl.fused_segs.size());
        pl.seg_preps_joined.clear();
        pl.seg_pool_slot_idx.assign(pl.fused_segs.size(), -1);
        if (pl.join_scores && r == 0u) {
            pl.seg_preps_joined.resize(pl.fused_segs.size());
        }
        for (size_t s = 0; s < pl.fused_segs.size(); ++s) {
            MultiFullnetRequest req = pl.fused_segs[s].request;
            req.inputs.clear();
            req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            req.inputs.push_back({st.aux_base, make_tagged_addr(13u, 0), 0});
            if (st.graph.n_gdn_layers > 0) {
                req.inputs.push_back({st.history.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({st.history.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            }
            if (g.has_ple) {
                req.inputs.push_back({st.history.ple_conv_run_base, make_tagged_addr(pl.ple_conv_tag, 0), 0});
            }
            req.inputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            if (s == 0u) pl.fused_kv_r_idx = static_cast<int32_t>(req.inputs.size());
            if (!dp.is_batched) {
                req.inputs.push_back({st.graph.kv_buf->base_addr + kv_stream_off, make_tagged_addr(kTagKvKRead, 0), 0});
                req.inputs.push_back({st.graph.kv_buf->base_addr + kv_stream_off, make_tagged_addr(kTagKvVRead, 0), 0});
                if (s == 0u) pl.fused_kv_w_idx = static_cast<int32_t>(req.inputs.size());
                req.inputs.push_back({st.graph.kv_buf->base_addr + kv_stream_off + kv_w_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
                req.inputs.push_back({st.graph.kv_buf->base_addr + kv_stream_off + kv_w_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
                pl.n_kv_r_slots = 2u;
                pl.n_kv_w_slots = 2u;
            } else {
                for (uint32_t st_i = 0; st_i < M; ++st_i) {
                    const uint64_t cell_s = static_cast<uint64_t>(sc0.host_kidxs_buf[st_i]);
                    const uint64_t s_off = (cell_s / st.graph.max_seq) * st.graph.kv_stream_bytes;
                    const uint64_t local_c = cell_s % st.graph.max_seq;
                    req.inputs.push_back({st.graph.kv_buf->base_addr + s_off,
                                          make_tagged_addr(kMoeMultiKvReadTags[st_i], 0), 0});
                    req.inputs.push_back({st.graph.kv_buf->base_addr + s_off + local_c * st.graph.head_dim * 2ULL,
                                          make_tagged_addr(kMoeMultiKvWriteTags[st_i], 0), 0});
                }
                if (s == 0u) pl.fused_kv_w_idx = pl.fused_kv_r_idx;
                pl.n_kv_r_slots = 2u * M;
                pl.n_kv_w_slots = 0u;
            }
            req.sccl = group.sccl_info(r);
            if (pl.join_scores && r == 0u && s < pl.fused_segs_joined.size()) {
                // Single-group joined variant with QSA score + pool/mask/scores tags (verified non-zero!)
                MultiFullnetRequest jreq = pl.fused_segs_joined[s].request;
                jreq.inputs = req.inputs;
                jreq.sccl = req.sccl;
                pl.seg_pool_slot_idx[s] = static_cast<int32_t>(jreq.inputs.size());
                jreq.inputs.push_back({0ULL, make_tagged_addr(kTpQsaPoolTag, 0), 0});
                jreq.inputs.push_back({sc.qsa_mask_ion.device_addr(), make_tagged_addr(kTpQsaMaskTag, 0), 0});
                jreq.inputs.push_back({sc.qsa_scores_ion.device_addr(), make_tagged_addr(kTpQsaScoresTag, 0), 0});
                pl.seg_preps_joined[s] = make_tp_hc_prepared_launch(jreq);
            }
            pl.seg_preps.push_back(make_tp_hc_prepared_launch(req));
        }
        pl.prep_addrs_hash = ahash;
    } else {
        auto patch_kv = [&](PreparedLaunch& sp) {
            if (!dp.is_batched) {
                const uint64_t rb = st.graph.kv_buf->base_addr + kv_stream_off;
                const uint64_t wb = rb + kv_w_shift;
                sp.patch_input_addr(static_cast<size_t>(pl.fused_kv_r_idx + 0), rb);
                sp.patch_input_addr(static_cast<size_t>(pl.fused_kv_r_idx + 1), rb);
                sp.patch_input_addr(static_cast<size_t>(pl.fused_kv_w_idx + 0), wb);
                sp.patch_input_addr(static_cast<size_t>(pl.fused_kv_w_idx + 1), wb);
            } else {
                for (uint32_t st_i = 0; st_i < M; ++st_i) {
                    const uint64_t cell_s = static_cast<uint64_t>(sc0.host_kidxs_buf[st_i]);
                    const uint64_t s_off = (cell_s / st.graph.max_seq) * st.graph.kv_stream_bytes;
                    const uint64_t local_c = cell_s % st.graph.max_seq;
                    const uint64_t rb = st.graph.kv_buf->base_addr + s_off;
                    const uint64_t wb = rb + local_c * st.graph.head_dim * 2ULL;
                    sp.patch_input_addr(static_cast<size_t>(pl.fused_kv_r_idx) + 2u * st_i, rb);
                    sp.patch_input_addr(static_cast<size_t>(pl.fused_kv_r_idx) + 2u * st_i + 1u, wb);
                }
            }
        };
        for (size_t s = 0; s < pl.seg_preps.size(); ++s) {
            patch_kv(pl.seg_preps[s]);
            if (pl.join_scores && r == 0u && s < pl.qsa_seg_layers.size()) {
                patch_kv(pl.seg_preps_joined[s]);
            }
        }
    }
}

} // namespace

ggml_status execute_tp_hc_decode(TpHcExecContext& exec) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    const auto& rank_g = exec.rank_g;
    auto& rs = exec.rs;
    auto& sc0 = *ctx.multi_sub_ctxs[0];
    const auto& gr0 = rs[0].graph;
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;
    const uint32_t M = exec.M;

    TpHcDecodeParams dp;
    dp.is_batched = (M > 1u);
    dp.p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));
    dp.gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
    dp.want_c2c_bcast = (n_ranks == 2u || n_ranks == 4u) && !env_flag("CV84X6_NO_C2C_BCAST");
    dp.want_sharded_router =
        (n_ranks == 2u || n_ranks == 4u) && !dp.is_batched && !env_flag("CV84X6_NO_SHARDED_ROUTER");
    dp.direct_archive = exec.use_qsa_sparse && !dp.is_batched && !env_flag("CV84X6_NO_QSA_DIRECT");
    dp.join_scores = exec.use_qsa_sparse && !dp.is_batched && !env_flag("CV84X6_NO_QSA_JOIN");
    dp.settled = dp.join_scores && detail::qsa_pool_settled(gr0.host_pool_cells, gr0.host_new_pool_rep);
    dp.qsa_sparse_kv_b = dp.direct_archive
                             ? align_up(gr0.qsa_top_k + gr0.qsa_kpool - 1u, 64u)
                             : exec.kv_bucket;
    dp.eff_score_width = dp.join_scores ? align_up(exec.qsa_score_width, 2048u) : exec.qsa_score_width;
    dp.plan_kv_bucket = dp.direct_archive ? dp.qsa_sparse_kv_b : exec.kv_bucket;
    dp.ple_conv_tag = dp.is_batched ? 20u : 16u;

    const uint64_t plan_key = g.structural_hash ^
                              (static_cast<uint64_t>(M) * 0x2545f4914f6cdd1dULL) ^
                              (static_cast<uint64_t>(rs[0].history.gdn_n_seqs) << 36) ^
                              (static_cast<uint64_t>(dp.plan_kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                              (static_cast<uint64_t>(dp.p2_tn) << 44) ^
                              (static_cast<uint64_t>(exec.ffn_only ? 1u : 0u) << 50) ^
                              (static_cast<uint64_t>(dp.want_c2c_bcast ? 1u : 0u) << 52) ^
                              (static_cast<uint64_t>(dp.want_sharded_router ? 1u : 0u) << 53) ^
                              (static_cast<uint64_t>(exec.use_qsa_sparse ? 1u : 0u) << 54) ^
                              (static_cast<uint64_t>(dp.direct_archive ? 1u : 0u) << 55) ^
                              (static_cast<uint64_t>(dp.join_scores ? 1u : 0u) << 56) ^
                              (static_cast<uint64_t>(dp.gdn_fp32 ? 1u : 0u) << 57) ^
                              (static_cast<uint64_t>(dp.join_scores ? dp.eff_score_width : 0u) * 0xb4c2839be125e89bULL) ^
                              (static_cast<uint64_t>(gr0.max_seq) * 0x94d049bb133111ebULL) ^
                              0x54504843ULL;

    auto* plans = exec.tp_hc_cache.c2c_plans.get_or_build(plan_key, ctx.stats, n_ranks, [&](auto& built) {
        group.parallel_run([&](size_t r) {
            build_tp_hc_decode_rank_plan(exec, dp, r, built[r]);
        });
    });

    // Prepare RoPE cos/sin + dense mask (or QSA pool mask) once on Host
    const uint32_t half_R = gr0.rotary_dim / 2u;
    std::vector<float> hcos(static_cast<size_t>(M) * half_R);
    std::vector<float> hsin(static_cast<size_t>(M) * half_R);
    compute_ggml_rope_cos_sin_fast(sc0.llm_rope_table, sc0.host_pos_buf.data(), M, hcos.data(), hsin.data());
    std::vector<float> hmask(static_cast<size_t>(M) * dp.plan_kv_bucket, -1e9f);
    if (exec.use_qsa_sparse) {
        prepare_qsa_pool_mask_rank0(sc0, gr0, M, dp.eff_score_width);
    } else {
        build_qsa_dense_mask(gr0, sc0, exec.qsa_n_kv, M, dp.plan_kv_bucket, hmask.data());
    }

    const size_t in_bytes = static_cast<size_t>(M) * g.hidden_size * sizeof(uint16_t);
    const size_t ple_bytes = exec.host_ple_bf16.size() * sizeof(uint16_t);
    const size_t cs_bytes = hcos.size() * sizeof(float);
    const size_t mask_bytes = hmask.size() * sizeof(float);

    // Stage inputs + prepare segment PreparedLaunches (inline on M==1 to skip worker wakeup!)
    auto stage_rank = [&](size_t r) {
        stage_and_prepare_tp_hc_decode_rank(exec, dp, (*plans)[r], r, hcos, hsin, hmask,
                                            in_bytes, ple_bytes, cs_bytes, mask_bytes);
    };
    if (M == 1u) {
        for (size_t r = 0; r < n_ranks; ++r) stage_rank(r);
    } else {
        group.parallel_run(stage_rank);
    }

    auto& pl0 = (*plans)[0];
    const size_t n_segs = pl0.fused_segs.size();
    std::vector<uint16_t> seg_raw_key;
    std::vector<uint64_t> qsel_order;
    std::vector<uint32_t> qsel_cells;
    std::vector<uint32_t> qsel_indices;
    if (exec.use_qsa_sparse) seg_raw_key.resize(static_cast<size_t>(M) * gr0.idx_head_dim);
    for (size_t s = 0; s < n_segs; ++s) {
        bool joined_s = false;
        if (pl0.join_scores && dp.settled && s < pl0.qsa_seg_layers.size()) {
            const size_t qi = pl0.qsa_seg_layers[s];
            const auto& ql = rank_g[0].layers[qi];
            auto& qst = sc0.qsa_idx_mirrors[ql.qsa.idx_cache];
            const size_t total_cells_dim =
                static_cast<size_t>(gr0.max_seq) * gr0.n_kv_streams * gr0.idx_head_dim;
            if (qst.pooled_k_bf16.size() == total_cells_dim && qst.raw_k_bf16.size() == total_cells_dim) {
                prepare_qsa_pool_keys_rank0(sc0, rs[0].rt, gr0, qst, dp.eff_score_width);
                pl0.seg_preps_joined[s].patch_input_addr(
                    static_cast<size_t>(pl0.seg_pool_slot_idx[s]), qst.kpool_packed_ion.device_addr());
                joined_s = true;
            }
        }
        for (size_t r = 0; r < n_ranks; ++r) {
            const auto& prep = (r == 0u && joined_s) ? pl0.seg_preps_joined[s] : (*plans)[r].seg_preps[s];
            rs[r].rt->launch_async(prep);
            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
        }
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->sync();
        }
        if (exec.use_qsa_sparse && s < pl0.qsa_seg_layers.size()) {
            const size_t qi = pl0.qsa_seg_layers[s];
            const auto& ql = rank_g[0].layers[qi];
            const size_t kb = seg_raw_key.size() * sizeof(uint16_t);
            const size_t roff = static_cast<size_t>(pl0.q4_base + pl0.hc.qsa_kraw);
            if (sc0.opt_mmap_ion && sc0.neuron_ion.is_mapped()) {
                sc0.neuron_ion.invalidate(roff, kb);
                std::memcpy(seg_raw_key.data(), static_cast<const uint8_t*>(sc0.neuron_ion.map()) + roff, kb);
            } else {
                sc0.neuron_ion.download(seg_raw_key.data(), kb, roff);
            }
            update_qsa_idx_cache_layer(sc0, ql, M, gr0.max_seq, gr0.n_kv_streams,
                                       seg_raw_key.data(), gr0.host_idx_k_idxs.data(),
                                       gr0.host_new_pool_idxs.data(), gr0.host_new_pool_rep.data(),
                                       gr0.host_new_pool_pos.data(), gr0.n_new_pools, sc0.qsa_rope_table);

            const bool m0 = sc0.opt_mmap_ion && sc0.rope_mask_ion.is_mapped();
            if (dp.direct_archive) {
                std::vector<float> score_copy;
                const float* scores_ptr = run_qsa_score_rank0(
                    sc0, rs[0].rt, gr0, ql, M, dp.eff_score_width,
                    pl0.q4_base + pl0.hc.qsa_qidx, joined_s, score_copy);
                detail::select_qsa_single_row(
                    scores_ptr, gr0.host_pool_idxs.data(), gr0.host_tail_idxs.data(),
                    gr0.n_pool, gr0.qsa_kpool, gr0.qsa_top_k, exec.qsa_n_kv, qsel_order, qsel_cells);
                if (qsel_cells.size() > dp.qsa_sparse_kv_b) {
                    throw std::logic_error("cv84x6-tp-hc: QSA selection exceeds sparse capacity");
                }
                const size_t n_sel = qsel_cells.size();
                const size_t gmask_bytes = static_cast<size_t>(dp.qsa_sparse_kv_b) * sizeof(float);
                const size_t idx_bytes = static_cast<size_t>(dp.qsa_sparse_kv_b) * sizeof(uint32_t);
                qsel_indices.resize(dp.qsa_sparse_kv_b);
                detail::stripe_kv_rows(qsel_cells.data(), static_cast<uint32_t>(n_sel),
                                       dp.qsa_sparse_kv_b, gr0.max_seq, qsel_indices.data());
                if (m0) {
                    auto* base0 = static_cast<uint8_t*>(sc0.rope_mask_ion.map());
                    auto* mp0 = reinterpret_cast<float*>(base0 + pl0.rope.mask_off);
                    std::fill_n(mp0, n_sel, 0.0f);
                    std::fill_n(mp0 + n_sel, dp.qsa_sparse_kv_b - n_sel, -1e9f);
                    std::memcpy(base0 + pl0.qsa_indices_off, qsel_indices.data(), idx_bytes);
                    sc0.rope_mask_ion.flush(static_cast<size_t>(pl0.rope.mask_off), pl0.qsa_bcast_bytes);
                } else {
                    std::fill_n(hmask.data(), n_sel, 0.0f);
                    std::fill_n(hmask.data() + n_sel, dp.qsa_sparse_kv_b - n_sel, -1e9f);
                    sc0.rope_mask_ion.upload(hmask.data(), gmask_bytes, static_cast<size_t>(pl0.rope.mask_off));
                    sc0.rope_mask_ion.upload(qsel_indices.data(), idx_bytes, static_cast<size_t>(pl0.qsa_indices_off));
                }
                if (!pl0.c2c_bcast_inputs) {
                    const void* src_m = m0 ? (static_cast<const uint8_t*>(sc0.rope_mask_ion.map()) + pl0.rope.mask_off)
                                           : reinterpret_cast<const uint8_t*>(hmask.data());
                    for (size_t r = 1; r < n_ranks; ++r) {
                        auto& scr = *ctx.multi_sub_ctxs[r];
                        const auto& plr = (*plans)[r];
                        scr.rope_mask_ion.upload(src_m, gmask_bytes, static_cast<size_t>(plr.rope.mask_off));
                        scr.rope_mask_ion.upload(qsel_indices.data(), idx_bytes,
                                                 static_cast<size_t>(plr.qsa_indices_off));
                    }
                }
            } else {
                // Dense-mask fallback (CV84X6_NO_QSA_DIRECT=1)
                float* dst0 = m0 ? reinterpret_cast<float*>(
                                       static_cast<uint8_t*>(sc0.rope_mask_ion.map()) + pl0.rope.mask_off)
                                 : hmask.data();
                run_qsa_score_and_mask_rank0(sc0, rs[0].rt, gr0, ql, M, exec.qsa_n_kv, dp.plan_kv_bucket,
                                             dp.eff_score_width, pl0.q4_base + pl0.hc.qsa_qidx, dst0, joined_s);
                if (m0) {
                    sc0.rope_mask_ion.flush(static_cast<size_t>(pl0.rope.mask_off), mask_bytes);
                } else {
                    sc0.rope_mask_ion.upload(hmask.data(), mask_bytes, static_cast<size_t>(pl0.rope.mask_off));
                }
                if (!pl0.c2c_bcast_inputs) {
                    const float* src_m = m0 ? dst0 : hmask.data();
                    for (size_t r = 1; r < n_ranks; ++r) {
                        auto& scr = *ctx.multi_sub_ctxs[r];
                        const auto& plr = (*plans)[r];
                        scr.rope_mask_ion.upload(src_m, mask_bytes, static_cast<size_t>(plr.rope.mask_off));
                    }
                }
            }
        }
    }

    // Verify on-chip router guard + update Host QSA mirrors from Rank 0 (dense path)
    {
        if (sc0.opt_mmap_ion && sc0.neuron_ion.is_mapped()) {
            sc0.neuron_ion.invalidate(pl0.guard_base, pl0.guard_bytes);
            const auto* ptr = static_cast<const uint8_t*>(sc0.neuron_ion.map()) + pl0.guard_base;
            check_route_guard(rank_g[0], reinterpret_cast<const float*>(ptr),
                              pl0.route_score_bytes, pl0.guard_stride);
        } else {
            std::vector<float> tmp(pl0.guard_bytes / sizeof(float));
            sc0.neuron_ion.download(tmp.data(), pl0.guard_bytes, pl0.guard_base);
            check_route_guard(rank_g[0], tmp.data(), pl0.route_score_bytes, pl0.guard_stride);
        }
        if (gr0.n_qsa_layers > 0 && !exec.use_qsa_sparse) {
            std::vector<uint16_t> raw_key(static_cast<size_t>(M) * gr0.idx_head_dim);
            const size_t kb = raw_key.size() * sizeof(uint16_t);
            for (size_t i = 0; i < n_layers; ++i) {
                const auto& ql = rank_g[0].layers[i];
                if (ql.is_gdn || !ql.qsa.active) continue;
                const size_t roff = pl0.raw_base + i * pl0.raw_stride;
                if (sc0.opt_mmap_ion && sc0.neuron_ion.is_mapped()) {
                    sc0.neuron_ion.invalidate(roff, kb);
                    std::memcpy(raw_key.data(), static_cast<const uint8_t*>(sc0.neuron_ion.map()) + roff, kb);
                } else {
                    sc0.neuron_ion.download(raw_key.data(), kb, roff);
                }
                update_qsa_idx_cache_layer(sc0, ql, M, gr0.max_seq, gr0.n_kv_streams,
                                           raw_key.data(), gr0.host_idx_k_idxs.data(),
                                           gr0.host_new_pool_idxs.data(), gr0.host_new_pool_rep.data(),
                                           gr0.host_new_pool_pos.data(), gr0.n_new_pools, sc0.qsa_rope_table);
                sc0.qsa_idx_mirrors[ql.qsa.idx_cache].last_pool_cells.clear();
            }
        }
    }

    publish_tp_sharded_logits(ctx, group, g, M, (*plans)[0].vocab_rank, true);
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

#endif

} // namespace cv84x6::backend
