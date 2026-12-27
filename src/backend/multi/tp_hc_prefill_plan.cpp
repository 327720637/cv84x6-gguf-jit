// SPDX-License-Identifier: Apache-2.0
#include "tp_hc_internal.hpp"
#include "cv84x6/jit_c2c.hpp"

#include <algorithm>
#include <stdexcept>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

void build_tp_hc_prefill_c2c_rank_plan(TpHcExecContext& exec,
                                       const TpHcPrefillPrepared& prep,
                                       size_t r,
                                       bool want_select_rows,
                                       bool want_prefill_c2c_bcast,
                                       bool want_qsa_mask_c2c_bcast,
                                       TpHcPrefillRankPlan& pl) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    auto& sc = *ctx.multi_sub_ctxs[r];
    auto& st = exec.rs[r];
    const auto& rg = exec.rank_g[r];
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;
    const uint32_t M = exec.M;
    const uint32_t kv_bucket = exec.kv_bucket;

    pl.M = M;
    pl.kv_bucket = kv_bucket;
    pl.max_experts = st.graph.max_experts;
    pl.use_qsa_sparse = exec.use_qsa_sparse;
    pl.equal_ms = prep.equal_ms;
    pl.n_streams = st.history.gdn_n_seqs;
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
    pl.rope = plan_rope_mask_layout(M, st.graph.rotary_dim, std::max<uint32_t>(64u, kv_bucket),
                                    prep.fa_causal_suffix);
    pl.c2c_bcast_inputs = want_prefill_c2c_bcast;
    pl.c2c_bcast_qsa_mask = want_qsa_mask_c2c_bcast;
    pl.rope_total_bytes = static_cast<size_t>(pl.rope.total_bytes);
    if (pl.c2c_bcast_qsa_mask) {
        pl.qsa_mask_bf16_off = align_up_sz(pl.rope_total_bytes, 256u);
        pl.rope_total_bytes = align_up_sz(
            pl.qsa_mask_bf16_off + static_cast<size_t>(M) * kv_bucket * sizeof(uint16_t), 4096u);
    }
    pl.prefill_selection.assign(n_layers, 0u);
    if (want_select_rows) {
        for (size_t i = 0; i < n_layers; ++i) {
            const auto& moe = rg.layers[i].moe;
            if ((moe.gating_func == MoeGatingFunc::Softmax || moe.gating_func == MoeGatingFunc::Sigmoid) &&
                st.aux->layers[i].exp_probs_b_host.empty() && moe.top_k && moe.top_k <= 16u &&
                moe.n_experts >= 64u && moe.n_experts <= 1024u) {
                pl.prefill_selection[i] = moe.top_k;
                pl.prefill_iota_off = align_up_sz(static_cast<size_t>(M) * pl.max_experts * 4u, 64u);
            }
        }
    }
    const uint32_t ar_elems = M * rg.hidden_size;

    // 1. Helper: emit optional 1x Rank-0 -> N-rank C2C broadcast of hidden/PLE + HcInit.
    //    Fused directly into Layer 0's first launch (ple_cmd if ple_layer_idx==0, else
    //    attn_cmds[0]/qsa_pre_cmds[0]) to eliminate 1 full SCCL launch + FW barrier per prefill!
    auto emit_prefill_init = [&](MultiCoreCmdBuffer& cmd, uint16_t& imsg, uint32_t& ic2c) {
        if (pl.c2c_bcast_inputs) {
            emit_c2c_broadcast_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                     group.c2c_status().topology_kind,
                                     kTagActNeuron, pl.neuron.hidden,
                                     M * rg.hidden_size * static_cast<uint32_t>(sizeof(uint16_t)),
                                     imsg, ic2c, /*skip_start_barrier=*/true);
            if (g.has_ple && exec.ple_emb_dim > 0u) {
                emit_c2c_broadcast_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                         group.c2c_status().topology_kind,
                                         kTagActNeuron, pl.q4_base + pl.hc.ple_emb,
                                         M * exec.ple_emb_dim * static_cast<uint32_t>(sizeof(uint16_t)),
                                         imsg, ic2c, /*skip_start_barrier=*/true);
            }
        }
        const uint16_t init_bar =
            (imsg >= 0x18u && imsg < kC2cGdmaBarrierBase) ? imsg : uint16_t{0x18u};
        HcInitConfig ic;
        ic.M = M; ic.hidden_size = rg.hidden_size; ic.hc_mult = rg.hc_mult;
        ic.tag_input = kTagActNeuron; ic.offset_input = pl.neuron.hidden;
        ic.tag_output = kTagActNeuron; ic.offset_output = pl.q4_base + pl.hc.hc_res;
        ic.emit_end_barrier = true; ic.barrier_msg_id = init_bar;
        emit_hc_init_4core(cmd, ic);
        // Reset into low safe range without reusing init_bar back-to-back.
        imsg = (init_bar == 0x18u) ? uint16_t{0x19u} : uint16_t{0x18u};
    };

    // 2. Last C2C_AR_ffn + HcCombine_ffn cmd
    {
        MultiCoreCmdBuffer cmd(st.rt->topology());
        uint16_t msg = 0x18;
        uint32_t c2c_seq = 0;
        emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                      group.c2c_status().topology_kind, kTagActNeuron,
                                      pl.neuron.hidden, pl.neuron.hidden,
                                      ar_elems, msg, c2c_seq, /*skip_start_barrier=*/true);
        HcCombineConfig cc;
        cc.M = M; cc.hidden_size = rg.hidden_size; cc.hc_mult = rg.hc_mult;
        cc.tag_act = kTagActNeuron;
        cc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
        cc.offset_block_out = pl.neuron.hidden;
        cc.offset_inject = pl.q4_base + pl.hc.hc_inj;
        cc.offset_res_out = pl.q4_base + pl.hc.hc_res;
        cc.fuse_next_rmsnorm = false;
        cc.emit_end_barrier = true; cc.barrier_msg_id = msg++;
        emit_hc_combine_4core(cmd, cc);
        cmd.finalize();
        pl.last_combine_cmd = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
    }

    // 3. Optional PLE cmd (fuses C2C_AR_ffn_{i-1} + HcCombine_ffn_{i-1} when i > 0!)
    for (size_t i = 0; i < n_layers; ++i) {
        if (!rg.layers[i].ple.active) continue;
        pl.ple_layer_idx = i;
        MultiCoreCmdBuffer cmd(st.rt->topology());
        uint16_t pmsg = 0x18;
        uint32_t c2c_seq = 0;
        if (i == 0u) {
            emit_prefill_init(cmd, pmsg, c2c_seq);
        } else {
            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                          group.c2c_status().topology_kind, kTagActNeuron,
                                          pl.neuron.hidden, pl.neuron.hidden,
                                          ar_elems, pmsg, c2c_seq, /*skip_start_barrier=*/true);
            HcCombineConfig cc;
            cc.M = M; cc.hidden_size = rg.hidden_size; cc.hc_mult = rg.hc_mult;
            cc.tag_act = kTagActNeuron;
            cc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
            cc.offset_block_out = pl.neuron.hidden;
            cc.offset_inject = pl.q4_base + pl.hc.hc_inj;
            cc.offset_res_out = pl.q4_base + pl.hc.hc_res;
            cc.fuse_next_rmsnorm = false;
            cc.emit_end_barrier = true; cc.barrier_msg_id = pmsg++;
            emit_hc_combine_4core(cmd, cc);
        }
        emit_ple_layer_tp(cmd, rg, i, M, exec.ple_emb_dim, pl.neuron, pl.hc, pl.q4_base,
                          st.wbuf, *st.aux, st.history, kTagGdnConvState, pmsg);
        cmd.finalize();
        pl.ple_cmd = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
        break;
    }

    // 4. Per-layer Attn (+ C2C_AR + PostAttn + Router_r0 / SharedExp_r1) + Rank-0 SharedExp cmds
    pl.attn_cmds.resize(n_layers);
    pl.qsa_pre_cmds.resize(n_layers);
    pl.qsa_post_cmds.resize(n_layers);
    pl.shexp_cmds.resize(n_layers);

    auto emit_prefix_c2c_hc = [&](MultiCoreCmdBuffer& cmd, size_t i, uint16_t& msg, uint32_t& c2c_seq) {
        const auto& l = rg.layers[i];
        if (i == 0u && pl.ple_layer_idx != 0u) {
            emit_prefill_init(cmd, msg, c2c_seq);
        }
        const bool fuse_prev = (i > 0u && !l.ple.active);
        if (fuse_prev) {
            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                          group.c2c_status().topology_kind, kTagActNeuron,
                                          pl.neuron.hidden, pl.neuron.hidden,
                                          ar_elems, msg, c2c_seq, /*skip_start_barrier=*/true);
            HcCombineConfig cc;
            cc.M = M; cc.hidden_size = rg.hidden_size; cc.hc_mult = rg.hc_mult;
            cc.tag_act = kTagActNeuron;
            cc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
            cc.offset_block_out = pl.neuron.hidden;
            cc.offset_inject = pl.q4_base + pl.hc.hc_inj;
            cc.offset_res_out = pl.q4_base + pl.hc.hc_res;
            cc.fuse_next_rmsnorm = true;
            cc.next_rms_eps = l.hc_attn.rms_eps;
            cc.tag_next_norm_w = kTagLayerWeights;
            cc.offset_next_norm_w = st.wbuf->offset_of(l.hc_attn.w_norm);
            cc.offset_next_xn = pl.q4_base + pl.hc.hc_xn;
            cc.emit_end_barrier = true;
            cc.barrier_msg_id = msg;
            msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
            emit_hc_combine_4core(cmd, cc);
        }
        HcMixConfig mc;
        mc.M = M; mc.has_inject = true; mc.skip_grouped_rmsnorm = fuse_prev;
        mc.tag_act = kTagActNeuron;
        mc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
        mc.offset_xn = pl.q4_base + pl.hc.hc_xn;
        mc.offset_lo = pl.q4_base + pl.hc.hc_lo;
        mc.offset_gate = pl.q4_base + pl.hc.hc_gate;
        mc.offset_mixed = pl.neuron.norm;
        mc.offset_inject = pl.q4_base + pl.hc.hc_inj;
        mc.emit_end_barrier = true;
        mc.base_msg_id = msg;
        bind_hc_mix_weights(l.hc_attn, st.wbuf, mc);
        emit_hc_mix_4core(cmd, mc);
        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 6u) & 0x3Fu));
    };

    auto emit_post_c2c_router_or_sh = [&](MultiCoreCmdBuffer& cmd, size_t i, uint16_t& msg, uint32_t& c2c_seq) {
        const auto& mw = st.graph.moe_w[i];
        if (!exec.ffn_only) {
            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                          group.c2c_status().topology_kind, kTagActNeuron,
                                          pl.neuron.hidden, pl.neuron.hidden,
                                          ar_elems, msg, c2c_seq, /*skip_start_barrier=*/true);
            msg = 0x18;
        }
        const bool skip_rt = (r > 0u);
        emit_qwen4_post_attn_to_router_4core(cmd, rg, i, M, pl.neuron, pl.hc, pl.q4_base,
                                             st.wbuf, *st.aux, /*emit_wo=*/false, msg,
                                             nullptr, skip_rt, pl.prefill_selection[i], pl.prefill_iota_off);
        if (skip_rt && mw.has_shared) {
            auto scfg = shared_expert_config(rg, i, mw, M, pl.neuron, pl.moe);
            scfg.emit_start_barrier = false;
            scfg.emit_end_barrier = true;
            scfg.base_msg_id = msg;
            emit_moe_shared_expert_prefill_4core(cmd, scfg);
        }
    };

    for (size_t i = 0; i < n_layers; ++i) {
        const auto& l = rg.layers[i];
        const auto& mw = st.graph.moe_w[i];
        if (l.is_gdn) {
            MultiCoreCmdBuffer cmd(st.rt->topology());
            uint16_t msg = 0x18;
            uint32_t c2c_seq = 0;
            emit_prefix_c2c_hc(cmd, i, msg, c2c_seq);
            emit_qwen4_gdn_attn_4core(cmd, l, M, rg.hidden_size, pl.neuron, st.wbuf, st.graph.rec_buf,
                                      st.aux->layers[i], st.history.gdn_conv4_layer_offs[i],
                                      st.history.gdn_n_seqs, st.history.gdn_conv4_slot_bytes,
                                      st.history.gdn_rec_slot_bytes, msg);
            emit_post_c2c_router_or_sh(cmd, i, msg, c2c_seq);
            cmd.finalize();
            pl.attn_cmds[i] = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
        } else if (exec.use_qsa_sparse && l.qsa.active) {
            // Sparse QSA pre-score: [C2C_AR_ffn_{i-1} + HcCombine] + HcMix + [r==0: QsaPrep] + Qkv + KvWrite
            {
                MultiCoreCmdBuffer pcmd(st.rt->topology());
                uint16_t msg = 0x18;
                uint32_t c2c_seq = 0;
                emit_prefix_c2c_hc(pcmd, i, msg, c2c_seq);
                if (r == 0u) {
                    emit_qsa_prep_tp(pcmd, l, M, rg.hidden_size, st.graph.rotary_dim,
                                     pl.neuron.norm, pl.q4_base + pl.hc.qsa_qidx,
                                     pl.q4_base + pl.hc.qsa_kraw, pl.rope, st.wbuf, msg);
                }
                emit_qwen4_fa_qkv_proj_4core(pcmd, l, M, rg.hidden_size, pl.neuron, msg);
                GqaAttentionConfig ac;
                ac.M = M; ac.kv_bucket = 64u; ac.max_seq = st.graph.max_seq;
                ac.n_heads = l.n_heads; ac.n_kv_heads = l.n_kv_heads; ac.head_dim = l.head_dim;
                ac.rotary_dim = st.graph.rotary_dim;
                ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                ac.attn_scale = l.attn_scale;
                ac.has_qk_norm = (l.q_norm_w != nullptr);
                ac.attn_output_gate = l.attn_output_gate;
                ac.rms_eps = l.qk_norm_eps;
                ac.kv_write_only = true;
                ac.kv_write_runs = {KvWriteRun{0u, M, 0u}};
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
                ac.tag_rope_mask = kTagRopeMask;
                ac.offset_rope_cos = pl.rope.cos_off;
                ac.offset_rope_sin = pl.rope.sin_off;
                ac.offset_attn_mask = pl.rope.mask_off;
                ac.emit_end_barrier = true;
                ac.barrier_msg_id = msg;
                emit_gqa_attention_4core(pcmd, ac);
                pcmd.finalize();
                pl.qsa_pre_cmds[i] = detail::StaticProgram::upload(*st.rt, pcmd, sc.opt_mmap_ion);
            }
            // Sparse QSA post-score: Masked GQA + Wo + C2C_AR_attn + PostAttn + Router_r0 / SharedExp_r1
            {
                MultiCoreCmdBuffer acmd(st.rt->topology());
                uint16_t msg = 0x18;
                uint32_t c2c_seq = 0;
                if (pl.c2c_bcast_qsa_mask) {
                    emit_c2c_broadcast_nchip(acmd, n_ranks, static_cast<uint32_t>(r),
                                             group.c2c_status().topology_kind,
                                             kTagRopeMask, pl.qsa_mask_bf16_off,
                                             M * kv_bucket * static_cast<uint32_t>(sizeof(uint16_t)),
                                             msg, c2c_seq, /*skip_start_barrier=*/true);
                    emit_ddr_bf16_to_f32_4core(acmd, kTagRopeMask, pl.qsa_mask_bf16_off,
                                               kTagRopeMask, pl.rope.mask_off,
                                               M * kv_bucket, msg);
                    msg = 0x18;
                }
                GqaAttentionConfig ac;
                ac.M = M; ac.kv_bucket = kv_bucket; ac.max_seq = st.graph.max_seq;
                ac.n_heads = l.n_heads; ac.n_kv_heads = l.n_kv_heads; ac.head_dim = l.head_dim;
                ac.rotary_dim = st.graph.rotary_dim;
                ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                ac.attn_scale = l.attn_scale;
                ac.has_qk_norm = (l.q_norm_w != nullptr);
                ac.attn_output_gate = l.attn_output_gate;
                ac.rms_eps = l.qk_norm_eps;
                ac.skip_kv_write = true;
                ac.tag_q = kTagActNeuron; ac.offset_q = pl.neuron.q;
                ac.tag_k = kTagActNeuron; ac.offset_k = pl.neuron.k;
                ac.tag_v = kTagActNeuron; ac.offset_v = pl.neuron.v;
                ac.tag_out = kTagActNeuron; ac.offset_out = pl.neuron.attn_out;
                ac.tag_qk_norm_w = kTagLayerWeights;
                if (l.q_norm_w) ac.offset_q_norm_w = st.wbuf->offset_of(l.q_norm_w);
                if (l.k_norm_w) ac.offset_k_norm_w = st.wbuf->offset_of(l.k_norm_w);
                ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = st.graph.kv_buf->offset_of(l.k_cache);
                ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = st.graph.kv_buf->offset_of(l.v_cache);
                ac.tag_rope_mask = kTagRopeMask;
                ac.offset_rope_cos = pl.rope.cos_off;
                ac.offset_rope_sin = pl.rope.sin_off;
                ac.offset_attn_mask = pl.rope.mask_off;
                ac.offset_splitk_scratch = pl.neuron.fa_splitk;
                const bool use_splitk = ac.can_shard_splitk(acmd.num_cores());
                if (use_splitk) ac.splitk_ready_msg_id = msg++;
                ac.emit_end_barrier = true;
                ac.barrier_msg_id = msg++;
                emit_gqa_attention_4core(acmd, ac);
                emit_fa_wo_proj(acmd, l, M, rg.hidden_size, pl.neuron, msg);
                emit_post_c2c_router_or_sh(acmd, i, msg, c2c_seq);
                acmd.finalize();
                pl.qsa_post_cmds[i] = detail::StaticProgram::upload(*st.rt, acmd, sc.opt_mmap_ion);
            }
        } else {
            // Dense FA layer
            MultiCoreCmdBuffer cmd(st.rt->topology());
            uint16_t msg = 0x18;
            uint32_t c2c_seq = 0;
            emit_prefix_c2c_hc(cmd, i, msg, c2c_seq);
            if (l.qsa.active && r == 0u) {
                const uint64_t raw_off = pl.q4_base + pl.hc.qsa_kraw;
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
            emit_qwen4_fa_qkv_proj_4core(cmd, l, M, rg.hidden_size, pl.neuron, msg);
            GqaAttentionConfig ac;
            ac.M = M; ac.kv_bucket = kv_bucket; ac.max_seq = st.graph.max_seq;
            ac.n_heads = l.n_heads; ac.n_kv_heads = l.n_kv_heads; ac.head_dim = l.head_dim;
            ac.rotary_dim = st.graph.rotary_dim;
            ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
            ac.attn_scale = l.attn_scale;
            ac.has_qk_norm = (l.q_norm_w != nullptr);
            ac.attn_output_gate = l.attn_output_gate;
            ac.rms_eps = l.qk_norm_eps;
            if (prep.equal_ms) {
                ac.n_streams = st.history.gdn_n_seqs;
                ac.per_stream_kv_read = true;
                ac.per_token_kv_write = true;
                for (uint32_t s = 0; s < st.history.gdn_n_seqs; ++s) {
                    ac.kv_read_tags[s] = kMoeMultiKvReadTags[s];
                    ac.kv_write_tags[s] = kMoeMultiKvWriteTags[s];
                }
            } else {
                ac.kv_write_runs = {KvWriteRun{0u, M, 0u}};
            }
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
            ac.tag_rope_mask = kTagRopeMask;
            ac.offset_rope_cos = pl.rope.cos_off;
            ac.offset_rope_sin = pl.rope.sin_off;
            ac.offset_attn_mask = pl.rope.mask_off;
            ac.causal_suffix = prep.fa_causal_suffix;
            ac.diagonal_mask = pl.rope.diagonal_mask;
            ac.offset_splitk_scratch = pl.neuron.fa_splitk;
            const bool use_splitk = ac.can_shard_splitk(cmd.num_cores());
            if (ac.can_shard_queries(cmd.num_cores()) || ac.can_shard_streams(cmd.num_cores()) || use_splitk) {
                ac.kv_ready_msg_id = msg++;
            }
            if (use_splitk) ac.splitk_ready_msg_id = msg++;
            ac.emit_end_barrier = true;
            ac.barrier_msg_id = msg++;
            emit_gqa_attention_4core(cmd, ac);
            emit_fa_wo_proj(cmd, l, M, rg.hidden_size, pl.neuron, msg);
            emit_post_c2c_router_or_sh(cmd, i, msg, c2c_seq);
            cmd.finalize();
            pl.attn_cmds[i] = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
        }

        if (r == 0u && mw.has_shared) {
            const auto scfg = shared_expert_config(rg, i, mw, M, pl.neuron, pl.moe);
            MultiCoreCmdBuffer shc(st.rt->topology());
            emit_moe_shared_expert_prefill_4core(shc, scfg);
            shc.finalize();
            pl.shexp_cmds[i] = detail::StaticProgram::upload(*st.rt, shc, sc.opt_mmap_ion);
        }
    }
}

#endif

} // namespace cv84x6::backend
