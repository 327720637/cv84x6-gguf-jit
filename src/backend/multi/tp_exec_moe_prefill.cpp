// SPDX-License-Identifier: Apache-2.0
#include "tp_exec_internal.hpp"
#include "backend/conversion.hpp"
#include "backend/workers.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

namespace {

struct TpMoeChunk {
    std::vector<uint32_t> tok_list;
    bool contiguous = false;
    uint32_t c0 = 0;
    bool equal_ms = false;
    bool union_cb = false;
    uint32_t streams = 1;
    uint32_t tps = 0;
};

void build_tp_moe_prefill_rank_plan(TpMoeExecContext& exec,
                                    const TpMoeChunk& ck,
                                    uint32_t cur_M,
                                    uint32_t kv_bucket,
                                    bool per_stream_read,
                                    bool per_token_write,
                                    bool causal_suf,
                                    bool want_select_rows,
                                    bool use_c2c_prefill,
                                    size_t r,
                                    TpMoeRankPlan& pl) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& rg = exec.rank_g[r];
    auto& sc = *ctx.multi_sub_ctxs[r];
    auto& st = exec.rs[r];
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;
    const bool ffn_only = exec.ffn_only;

    pl.M = cur_M;
    pl.kv_bucket = kv_bucket;
    pl.max_experts = st.layers_ptr->max_experts;
    pl.ffn_only = ffn_only;
    pl.gather_mode = false;
    pl.c2c_prefill = use_c2c_prefill;
    pl.vocab_rank = rg.vocab_size;
    pl.neuron_layout = st.layers_ptr->neuron_layout(cur_M, rg.hidden_size);
    pl.moe_scratch = plan_moe_scratch_layout(cur_M, rg.hidden_size, st.layers_ptr->max_ffn_exp,
                                             st.layers_ptr->max_top_k, st.layers_ptr->max_ffn_shexp,
                                             /*reuse_input_rows=*/true);
    pl.rope_layout = plan_rope_mask_layout(cur_M, st.layers_ptr->rotary_dim, kv_bucket, causal_suf, 0);
    pl.prefill_selection.assign(n_layers, 0u);
    if (want_select_rows) {
        for (size_t i = 0; i < n_layers; ++i) {
            if (!rg.layers[i].is_moe) continue;
            const auto& moe = rg.layers[i].moe;
            if ((moe.gating_func == MoeGatingFunc::Softmax || moe.gating_func == MoeGatingFunc::Sigmoid) &&
                st.aux->layers[i].exp_probs_b_host.empty() && moe.top_k && moe.top_k <= 16u &&
                moe.n_experts >= 64u && moe.n_experts <= 1024u) {
                pl.prefill_selection[i] = moe.top_k;
                pl.prefill_iota_offset = align_up_sz(static_cast<size_t>(cur_M) * pl.max_experts * 4u, 64u);
            }
        }
    }
    pl.attn_cmds.resize(n_layers);
    if (!ffn_only && !use_c2c_prefill) pl.moe_cmds.resize(n_layers);
    pl.shexp_cmds.resize(n_layers);

    const uint32_t ar_elems_plan = cur_M * rg.hidden_size;
    auto emit_router_with_select = [&](MultiCoreCmdBuffer& cmd, size_t li, uint16_t& msg) {
        auto rcfg = moe_router_config(rg, li, cur_M, pl.neuron_layout, *st.aux);
        rcfg.select_k = pl.prefill_selection[li];
        rcfg.offset_iota_u32 = pl.prefill_iota_offset;
        rcfg.barrier_msg_id = msg++;
        emit_moe_router_4core(cmd, rcfg);
    };

    for (size_t i = 0; i < n_layers; ++i) {
        MoeAttnCbParams cb;
        cb.fa_n_streams = ck.union_cb ? cur_M : (ck.equal_ms ? ck.streams : 1u);
        cb.fa_per_stream_kv_read = per_stream_read;
        cb.fa_per_token_kv_write = per_token_write;
        cb.fa_causal_suffix = causal_suf;
        cb.gdn_n_seqs = (st.batch.n_gdn_layers > 0)
                            ? (ck.equal_ms ? ck.streams : (ck.union_cb ? st.state.gdn_n_seqs : 1u))
                            : 1u;
        cb.gdn_conv_slot_stride = st.state.gdn_conv4_slot_bytes;
        cb.gdn_rec_slot_stride = st.state.gdn_rec_slot_bytes;
        TransformerLayerConfig tcfg;
        fill_moe_attn_layer_cfg(sc, rg, i, cur_M, kv_bucket, st.batch.max_seq,
                                st.layers_ptr->n_heads, st.layers_ptr->n_kv_heads, st.layers_ptr->head_dim,
                                st.layers_ptr->rotary_dim, pl.neuron_layout, pl.rope_layout,
                                st.wbuf, st.batch.kv_buf, st.batch.rec_buf,
                                *st.aux, (*st.gdn_conv4_layer_offs_ptr)[i], cb, tcfg);
        if (rg.layers[i].is_gdn) {
            tcfg.gdn_conv_w_tag = 13u;
            tcfg.weights.conv_w = st.aux->layers[i].gdn_conv_w_off;
        }
        const bool prev_moe_c2c = use_c2c_prefill && (i > 0u) && rg.layers[i - 1u].is_moe;
        if (use_c2c_prefill) {
            // Fuse C2C_AR_ffn_{i-1} + ResidualRmsNorm(hidden, proj_tmp -> hidden, norm) into Attn_i!
            // Eliminates 39 standalone ffn_ar launches + 39 ResidualAdd passes!
            // On Rank 1 (r == 1): skip unused Router and fuse SharedExp_i directly instead!
            tcfg.skip_post_attn_res_norm = !ffn_only;
            tcfg.fuse_input_res_norm = prev_moe_c2c;
            tcfg.skip_start_barrier = prev_moe_c2c;
            MultiCoreCmdBuffer acmd(st.rt->topology());
            uint16_t msg = 0x18;
            uint32_t c2c_seq = 0;
            if (prev_moe_c2c) {
                emit_c2c_allreduce_bf16_nchip(acmd, n_ranks, static_cast<uint32_t>(r),
                                              group.c2c_status().topology_kind, kTagActNeuron,
                                              pl.neuron_layout.proj_tmp, pl.neuron_layout.proj_tmp,
                                              ar_elems_plan, msg, c2c_seq, /*skip_start_barrier=*/true);
            }
            emit_transformer_attn_and_resnorm_4core(acmd, tcfg, msg);
            if (!ffn_only) {
                emit_c2c_allreduce_bf16_nchip(acmd, n_ranks, static_cast<uint32_t>(r),
                                              group.c2c_status().topology_kind, kTagActNeuron,
                                              pl.neuron_layout.proj_tmp, pl.neuron_layout.proj_tmp,
                                              ar_elems_plan, msg, c2c_seq, /*skip_start_barrier=*/true);
                // C2C_AR ended with a full 8-engine barrier; reset msg to 0x18 so post-AR
                // barriers (ResNorm / Router / SharedExp) never collide with C2C IDs 0x2A..0x2F.
                msg = 0x18;
                ResidualRmsNormConfig rrn;
                rrn.M = cur_M;
                rrn.hidden = rg.hidden_size;
                rrn.eps = rg.layers[i].ffn_norm_eps;
                rrn.tag_a = kTagActNeuron;
                rrn.tag_b = kTagActNeuron;
                rrn.tag_weight = kTagLayerWeights;
                rrn.tag_hidden_out = kTagActNeuron;
                rrn.tag_norm_out = kTagActNeuron;
                rrn.offset_a = pl.neuron_layout.hidden;
                rrn.offset_b = pl.neuron_layout.proj_tmp;
                rrn.offset_weight = st.wbuf->offset_of(rg.layers[i].ffn_norm_w);
                rrn.offset_hidden_out = pl.neuron_layout.hidden;
                rrn.offset_norm_out = pl.neuron_layout.norm;
                rrn.emit_end_barrier = true;
                rrn.barrier_msg_id = msg++;
                emit_residual_rmsnorm_4core(acmd, rrn);
            }
            if (rg.layers[i].is_moe) {
                if (r == 0u) {
                    emit_router_with_select(acmd, i, msg);
                } else if (st.layers_ptr->moe_w[i].has_shared) {
                    auto scfg = shared_expert_config(rg, i, st.layers_ptr->moe_w[i], cur_M,
                                                     pl.neuron_layout, pl.moe_scratch);
                    scfg.emit_start_barrier = false;
                    scfg.emit_end_barrier = true;
                    scfg.base_msg_id = msg;
                    emit_moe_shared_expert_prefill_4core(acmd, scfg);
                }
            }
            acmd.finalize();
            pl.attn_cmds[i] = detail::StaticProgram::upload(*st.rt, acmd, sc.opt_mmap_ion);
        } else if (ffn_only) {
            MultiCoreCmdBuffer cmd(st.rt->topology());
            uint16_t msg = 0x18;
            emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
            if (rg.layers[i].is_moe && r == 0u) emit_router_with_select(cmd, i, msg);
            cmd.finalize();
            pl.attn_cmds[i] = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
        } else {
            tcfg.skip_post_attn_res_norm = true;
            MultiCoreCmdBuffer acmd(st.rt->topology());
            uint16_t msg = 0x18;
            emit_transformer_attn_and_resnorm_4core(acmd, tcfg, msg);
            acmd.finalize();
            pl.attn_cmds[i] = detail::StaticProgram::upload(*st.rt, acmd, sc.opt_mmap_ion);

            MultiCoreCmdBuffer rcmd(st.rt->topology());
            msg = 0x18;
            rcmd.emit_all_cores_barrier(msg++);
            ResidualRmsNormConfig rrn;
            rrn.M = cur_M;
            rrn.hidden = rg.hidden_size;
            rrn.eps = rg.layers[i].ffn_norm_eps;
            rrn.tag_a = kTagActNeuron;
            rrn.tag_b = kTagActNeuron;
            rrn.tag_weight = kTagLayerWeights;
            rrn.tag_hidden_out = kTagActNeuron;
            rrn.tag_norm_out = kTagActNeuron;
            rrn.offset_a = pl.neuron_layout.hidden;
            rrn.offset_b = pl.neuron_layout.proj_tmp;
            rrn.offset_weight = st.wbuf->offset_of(rg.layers[i].ffn_norm_w);
            rrn.offset_hidden_out = pl.neuron_layout.hidden;
            rrn.offset_norm_out = pl.neuron_layout.norm;
            rrn.emit_end_barrier = true;
            rrn.barrier_msg_id = msg++;
            emit_residual_rmsnorm_4core(rcmd, rrn);
            if (rg.layers[i].is_moe && r == 0u) emit_router_with_select(rcmd, i, msg);
            rcmd.finalize();
            pl.moe_cmds[i] = detail::StaticProgram::upload(*st.rt, rcmd, sc.opt_mmap_ion);
        }

        if (rg.layers[i].is_moe && st.layers_ptr->moe_w[i].has_shared && (!use_c2c_prefill || r == 0u)) {
            const auto scfg = shared_expert_config(rg, i, st.layers_ptr->moe_w[i], cur_M,
                                                   pl.neuron_layout, pl.moe_scratch);
            MultiCoreCmdBuffer shc(st.rt->topology());
            emit_moe_shared_expert_prefill_4core(shc, scfg);
            shc.finalize();
            pl.shexp_cmds[i] = detail::StaticProgram::upload(*st.rt, shc, sc.opt_mmap_ion);
        }
    }
    if (use_c2c_prefill) {
        // Standalone C2C_AR + ResidualAdd ONLY used after the final layer (or before a non-MoE layer)!
        MultiCoreCmdBuffer arcmd(st.rt->topology());
        uint16_t amsg = 0x18;
        uint32_t aseq = 0;
        emit_c2c_allreduce_bf16_nchip(arcmd, n_ranks, static_cast<uint32_t>(r),
                                      group.c2c_status().topology_kind, kTagActNeuron,
                                      pl.neuron_layout.proj_tmp, pl.neuron_layout.proj_tmp,
                                      ar_elems_plan, amsg, aseq, /*skip_start_barrier=*/true);
        ResidualAddConfig ra;
        ra.M = cur_M;
        ra.hidden = rg.hidden_size;
        ra.tag_a = kTagActNeuron;
        ra.tag_b = kTagActNeuron;
        ra.tag_output = kTagActNeuron;
        ra.offset_a = pl.neuron_layout.hidden;
        ra.offset_b = pl.neuron_layout.proj_tmp;
        ra.offset_output = pl.neuron_layout.hidden;
        ra.emit_end_barrier = true;
        ra.barrier_msg_id = amsg++;
        emit_residual_add_4core(arcmd, ra);
        arcmd.finalize();
        pl.ffn_ar_cmd = detail::StaticProgram::upload(*st.rt, arcmd, sc.opt_mmap_ion);
    }
}

void run_tp_moe_prefill_waterfall_probe(TpMoeExecContext& exec,
                                        const std::vector<TpMoeRankPlan>& plans,
                                        const TpMoeChunk& ck,
                                        uint32_t cur_M,
                                        uint32_t kv_bucket) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    const auto& rank_g = exec.rank_g;
    auto& rs = exec.rs;
    const size_t n_ranks = exec.n_ranks;
    const auto now_tp_ms = []() {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    auto run_both = [&](const std::vector<detail::StaticProgram>& progs,
                        const std::vector<std::vector<TensorBinding>>& ins,
                        bool use_sccl) -> double {
        const double t0 = now_tp_ms();
        for (size_t r = 0; r < n_ranks; ++r) {
            MultiFullnetRequest req;
            req.inputs = ins[r];
            progs[r].fill_request(req);
            if (use_sccl) req.sccl = group.sccl_info(r);
            rs[r].rt->launch_async(req);
        }
        for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->sync();
        return now_tp_ms() - t0;
    };
    std::vector<std::vector<TensorBinding>> neu_in(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) {
        neu_in[r] = {{ctx.multi_sub_ctxs[r]->neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0}};
    }
    // 1. Pure C2C AllReduce (no ResidualAdd)
    std::vector<detail::StaticProgram> ar_only(n_ranks);
    std::vector<detail::StaticProgram> res_only(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) {
        const auto& pl = plans[r];
        MultiCoreCmdBuffer c1(rs[r].rt->topology());
        uint16_t m1 = 0x18; uint32_t s1 = 0;
        emit_c2c_allreduce_bf16_nchip(c1, n_ranks, static_cast<uint32_t>(r),
                                      group.c2c_status().topology_kind, kTagActNeuron,
                                      pl.neuron_layout.proj_tmp,
                                      pl.neuron_layout.proj_tmp, cur_M * rank_g[r].hidden_size, m1, s1, true);
        c1.finalize();
        ar_only[r] = detail::StaticProgram::upload(*rs[r].rt, c1, ctx.multi_sub_ctxs[r]->opt_mmap_ion);

        MultiCoreCmdBuffer c2(rs[r].rt->topology());
        ResidualAddConfig ra;
        ra.M = cur_M; ra.hidden = rank_g[r].hidden_size;
        ra.tag_a = ra.tag_b = ra.tag_output = kTagActNeuron;
        ra.offset_a = pl.neuron_layout.hidden; ra.offset_b = pl.neuron_layout.proj_tmp;
        ra.offset_output = pl.neuron_layout.hidden;
        ra.emit_end_barrier = true; ra.barrier_msg_id = 0x18;
        emit_residual_add_4core(c2, ra);
        c2.finalize();
        res_only[r] = detail::StaticProgram::upload(*rs[r].rt, c2, ctx.multi_sub_ctxs[r]->opt_mmap_ion);
    }
    // Warmup + measure
    (void)run_both(ar_only, neu_in, true);
    const double t_ar = run_both(ar_only, neu_in, true);
    const double t_resadd = run_both(res_only, neu_in, false);
    // 2. ResNorm + Router (+ select_k) on layer 0
    std::vector<detail::StaticProgram> rr_only(n_ranks), rt_only(n_ranks);
    std::vector<std::vector<TensorBinding>> rr_in(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& pl = plans[r];
        rr_in[r] = {
            {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
            {rs[r].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
            {rs[r].aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0},
            {sc.router_ion.device_addr(), make_tagged_addr(11u, 0), 0},
        };
        MultiCoreCmdBuffer c3(rs[r].rt->topology());
        ResidualRmsNormConfig rrn;
        rrn.M = cur_M; rrn.hidden = rank_g[r].hidden_size; rrn.eps = rank_g[r].layers[0].ffn_norm_eps;
        rrn.tag_a = rrn.tag_b = rrn.tag_hidden_out = rrn.tag_norm_out = kTagActNeuron;
        rrn.tag_weight = kTagLayerWeights;
        rrn.offset_a = pl.neuron_layout.hidden; rrn.offset_b = pl.neuron_layout.proj_tmp;
        rrn.offset_weight = rs[r].wbuf->offset_of(rank_g[r].layers[0].ffn_norm_w);
        rrn.offset_hidden_out = pl.neuron_layout.hidden; rrn.offset_norm_out = pl.neuron_layout.norm;
        rrn.emit_end_barrier = true; rrn.barrier_msg_id = 0x18;
        emit_residual_rmsnorm_4core(c3, rrn);
        c3.finalize();
        rr_only[r] = detail::StaticProgram::upload(*rs[r].rt, c3, sc.opt_mmap_ion);

        MultiCoreCmdBuffer c4(rs[r].rt->topology());
        auto rcfg = moe_router_config(rank_g[r], 0, cur_M, pl.neuron_layout, *rs[r].aux);
        rcfg.select_k = pl.prefill_selection[0];
        rcfg.offset_iota_u32 = pl.prefill_iota_offset;
        rcfg.barrier_msg_id = 0x18;
        emit_moe_router_4core(c4, rcfg);
        c4.finalize();
        rt_only[r] = detail::StaticProgram::upload(*rs[r].rt, c4, sc.opt_mmap_ion);
    }
    const double t_rrn = run_both(rr_only, rr_in, false);
    const double t_router = run_both(rt_only, rr_in, false);
    // 3. SharedExp layer 0 (Rank 0 standalone)
    double t_sh = 0.0;
    if (plans[0].shexp_cmds[0].storage.valid()) {
        const double ts0 = now_tp_ms();
        MultiFullnetRequest sreq;
        sreq.inputs = {
            {ctx.multi_sub_ctxs[0]->neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
            {rs[0].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
        };
        plans[0].shexp_cmds[0].fill_request(sreq);
        rs[0].rt->launch_sync(sreq);
        t_sh = now_tp_ms() - ts0;
    }
    // 4. Layer 0 GDN sub-stage breakdown (qkvz_proj, gdn_core, out_proj) & Layer 0 MoE Stage 4 probe
    double t_gdn_qkvz = 0.0, t_gdn_core = 0.0, t_gdn_out = 0.0;
    if (rank_g[0].layers[0].is_gdn) {
        auto& sc = *ctx.multi_sub_ctxs[0];
        const auto& pl = plans[0];
        const auto& l0 = rank_g[0].layers[0];
        std::vector<TensorBinding> g_in = {
            {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
            {rs[0].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
            {rs[0].aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0},
            {rs[0].state.gdn_conv4_base + static_cast<uint64_t>(rs[0].state.gdn_rs_head) * rs[0].state.gdn_conv4_slot_bytes,
             make_tagged_addr(kTagGdnConvState, 0), 0},
            {rs[0].batch.rec_buf->base_addr + static_cast<uint64_t>(rs[0].state.gdn_rs_head) * rs[0].state.gdn_rec_slot_bytes,
             make_tagged_addr(kTagGdnRecState, 0), 0},
        };
        MoeAttnCbParams cb0;
        cb0.fa_n_streams = 1u;
        cb0.gdn_n_seqs = 1u;
        cb0.gdn_conv_slot_stride = rs[0].state.gdn_conv4_slot_bytes;
        cb0.gdn_rec_slot_stride = rs[0].state.gdn_rec_slot_bytes;
        TransformerLayerConfig tc0;
        fill_moe_attn_layer_cfg(sc, rank_g[0], 0u, cur_M, kv_bucket, rs[0].batch.max_seq,
                                rs[0].layers_ptr->n_heads, rs[0].layers_ptr->n_kv_heads,
                                rs[0].layers_ptr->head_dim, rs[0].layers_ptr->rotary_dim,
                                pl.neuron_layout, pl.rope_layout, rs[0].wbuf, rs[0].batch.kv_buf,
                                rs[0].batch.rec_buf, *rs[0].aux, (*rs[0].gdn_conv4_layer_offs_ptr)[0], cb0, tc0);
        tc0.gdn_conv_w_tag = 13u;
        tc0.weights.conv_w = rs[0].aux->layers[0].gdn_conv_w_off;
        auto time_r0 = [&](MultiCoreCmdBuffer& cbuf) {
            cbuf.finalize();
            auto sp = detail::StaticProgram::upload(*rs[0].rt, cbuf, sc.opt_mmap_ion);
            MultiFullnetRequest req;
            req.inputs = g_in;
            sp.fill_request(req);
            const double t0 = now_tp_ms();
            rs[0].rt->launch_sync(req);
            return now_tp_ms() - t0;
        };
        {
            MultiCoreCmdBuffer cg(rs[0].rt->topology());
            GdnCoreConfig gc;
            gc.M = cur_M; gc.num_k_heads = l0.gdn_num_k_heads; gc.num_v_heads = l0.gdn_num_v_heads;
            gc.head_dim = l0.gdn_head_dim; gc.conv_kernel = l0.gdn_conv_kernel; gc.rms_eps = l0.gdn_norm_eps;
            gc.tag_act = kTagActNeuron; gc.offset_qkv = pl.neuron_layout.gdn_qkv;
            gc.offset_z = pl.neuron_layout.gdn_z; gc.offset_alpha = pl.neuron_layout.gdn_alpha;
            gc.offset_beta = pl.neuron_layout.gdn_beta; gc.offset_conv_buf = pl.neuron_layout.gdn_conv_buf;
            gc.offset_qkv_act = pl.neuron_layout.gdn_qkv_act; gc.offset_gb_buf = pl.neuron_layout.gdn_gb_buf;
            gc.offset_o_buf = pl.neuron_layout.gdn_o_buf; gc.offset_out = pl.neuron_layout.attn_out;
            gc.tag_weights = kTagLayerWeights; gc.tag_conv_w = 13u; gc.offset_conv_w = tc0.weights.conv_w;
            gc.offset_neg_a = tc0.weights.neg_a; gc.offset_dt_bias = tc0.weights.dt_bias;
            gc.offset_ssm_norm = tc0.weights.ssm_norm_w;
            gc.tag_conv_state = kTagGdnConvState; gc.tag_rec_state = kTagGdnRecState;
            gc.offset_conv_state = tc0.gdn_conv_layer_offset; gc.offset_rec_state = tc0.gdn_rec_layer_offset;
            gc.offset_wy_const = pl.neuron_layout.gdn_wy_const; gc.use_chunkwise_wy = true;
            gc.n_seqs = 1u; gc.conv_state_slot_stride = cb0.gdn_conv_slot_stride;
            gc.rec_state_slot_stride = cb0.gdn_rec_slot_stride; gc.rec_state_bf16 = tc0.gdn_rec_state_bf16;
            gc.emit_end_barrier = true; gc.barrier_msg_id = 0x18;
            emit_gdn_core_4core(cg, gc);
            t_gdn_core = time_r0(cg);
        }
        {
            BufferContext* tb_o = nullptr;
            RepackedTensorInfo mi_o;
            if (resolve_weight_meta(l0.gdn_wout, tb_o, mi_o)) {
                MultiCoreCmdBuffer co(rs[0].rt->topology());
                Dq2MatMulConfig mo;
                mo.M = cur_M; mo.K = l0.gdn_num_v_heads * l0.gdn_head_dim; mo.N = rank_g[0].hidden_size;
                mo.group_size = mi_o.group_size; mo.weight_bits = mi_o.weight_bits;
                mo.sym_zp_bf16 = mi_o.sym_zp_bf16;
                mo.tag_input = kTagActNeuron; mo.offset_input = pl.neuron_layout.attn_out;
                mo.tag_output = kTagActNeuron; mo.offset_output = pl.neuron_layout.proj_tmp;
                mo.tag_weight = kTagLayerWeights; mo.tag_scale_zp = kTagLayerWeights;
                mo.offset_weight = mi_o.w_offset; mo.offset_scale_zp = mi_o.q_offset;
                mo.emit_barriers = false;
                emit_dq2_matmul_4core(co, mo);
                co.emit_all_cores_barrier(0x18);
                t_gdn_out = time_r0(co);
            }
        }
        {
            MultiCoreCmdBuffer ca(rs[0].rt->topology());
            uint16_t am = 0x18;
            tc0.skip_post_attn_res_norm = true;
            tc0.fuse_input_res_norm = false;
            emit_transformer_attn_and_resnorm_4core(ca, tc0, am);
            const double t_gdn_all = time_r0(ca);
            t_gdn_qkvz = std::max(0.0, t_gdn_all - t_gdn_core - t_gdn_out);
        }
    }
    // Restore clean hidden state before real execution!
    group.parallel_run([&](size_t r) {
        write_tp_moe_hidden_to_rank(exec, r, plans[r].neuron_layout, ck.tok_list, ck.contiguous, ck.c0);
    });
    std::fprintf(stderr,
                 "[cv84x6-tp-wf] M=%u (ar=%.2fMB): c2c_ar=%.2fms resadd=%.2fms rrn=%.2fms "
                 "router+sel=%.2fms shexp=%.2fms | 80*ar=%.1fms | "
                 "gdn_r0(qkvz+rmsnorm=%.2f core=%.2f out=%.2f sum=%.2fms)\n",
                 cur_M, (cur_M * g.hidden_size * 2.0) / (1024.0 * 1024.0),
                 t_ar, t_resadd, t_rrn, t_router, t_sh, 80.0 * t_ar,
                 t_gdn_qkvz, t_gdn_core, t_gdn_out, t_gdn_qkvz + t_gdn_core + t_gdn_out);
}

} // namespace

// ============================================================================
// MoE TP Path B: Bucketed Union Decode (M = 2..8) & Prefill (M > 8)
// ============================================================================

ggml_status execute_tp_moe_prefill(TpMoeExecContext& exec) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    const auto& rank_g = exec.rank_g;
    auto& cache = exec.cache;
    auto& rs = exec.rs;
    auto& sc0 = *ctx.multi_sub_ctxs[0];
    const auto& b0 = rs[0].batch;
    const auto& st0 = rs[0].state;
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;
    const bool ffn_only = exec.ffn_only;

    for (size_t r = 0; r < n_ranks; ++r) ctx.multi_sub_ctxs[r]->last_mask_kv_bucket = 0;
    const bool want_all = (g.inp_out_ids == nullptr || g.h_nextn_dev != nullptr);
    const uint32_t collect_rows = want_all ? g.M : g.n_outputs;
    ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);

    // Build chunk list (handles B=2..8 union decode, equal multi-stream prefill, and single-stream prefill!)
    std::vector<TpMoeChunk> chunks;
    const bool is_union_cb = !st0.gdn_is_replay &&
                             (g.M >= 2u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
                             (b0.n_kv_streams == 1u || b0.graph_fa_tps == 1u) &&
                             (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == g.M) && exec.has_full_head;
    if (is_union_cb) {
        TpMoeChunk ck;
        ck.contiguous = true;
        ck.c0 = 0;
        ck.union_cb = true;
        ck.tok_list.resize(g.M);
        for (uint32_t m = 0; m < g.M; ++m) ck.tok_list[m] = m;
        chunks.push_back(std::move(ck));
    } else if (b0.equal_streams(sc0) && (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == b0.graph_fa_streams)) {
        const uint32_t streams = b0.graph_fa_streams;
        const uint32_t tps_total = b0.graph_fa_tps;
        const uint32_t tps_cap = std::max<uint32_t>(1u, 1024u / std::max<uint32_t>(1u, streams));
        for (uint32_t t0 = 0; t0 < tps_total; t0 += tps_cap) {
            const uint32_t cur_tps = std::min(tps_cap, tps_total - t0);
            TpMoeChunk ck;
            ck.equal_ms = true;
            ck.streams = streams;
            ck.tps = cur_tps;
            ck.tok_list.reserve(static_cast<size_t>(streams) * cur_tps);
            for (uint32_t s = 0; s < streams; ++s) {
                for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                    ck.tok_list.push_back(s * tps_total + t0 + ii);
                }
            }
            chunks.push_back(std::move(ck));
        }
    } else if (b0.n_kv_streams == 1u) {
        const uint32_t max_cap = static_cast<uint32_t>(
            std::clamp(env_int("CV84X6_TP_PREFILL_CHUNK_CAP", 2048), 64, 4096));
        const uint32_t cap = std::min<uint32_t>(g.M, max_cap);
        for (uint32_t c0 = 0; c0 < g.M; c0 += cap) {
            const uint32_t cur_M = std::min(cap, g.M - c0);
            TpMoeChunk ck;
            ck.contiguous = true;
            ck.c0 = c0;
            ck.tok_list.resize(cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) ck.tok_list[i] = c0 + i;
            chunks.push_back(std::move(ck));
        }
    } else {
        return GGML_STATUS_FAILED;
    }

    const bool use_c2c_prefill = group.c2c_allreduce_ready() && !env_flag("CV84X6_NO_TP_C2C_PREFILL");
    const bool wave_split_en = !env_flag("CV84X6_MOE_NO_WAVE_SPLIT");
    const size_t wave_div = static_cast<size_t>(std::clamp(env_int("CV84X6_MOE_WAVE_DIV", 4), 2, 16));
    const bool do_moe_prof = env_flag("CV84X6_MOE_PROFILE");

    // Execute each MoE chunk in parallel across N ranks with Hardware C2C (or DeviceLink) AllReduce
    for (const auto& ck : chunks) {
        const uint32_t cur_M = static_cast<uint32_t>(ck.tok_list.size());
        const bool per_stream_read = ck.equal_ms || (ck.union_cb && b0.n_kv_streams > 1u);
        const bool per_token_write = ck.equal_ms || ck.union_cb;
        const uint32_t max_col = b0.last_active_kv(ck.tok_list);
        const uint32_t kv_bucket = choose_kv_bucket(max_col + 1u, b0.max_seq, cur_M >= 256u && !b0.has_kv_rows);
        const bool single_contig_kv = ck.contiguous && !ck.equal_ms && !ck.union_cb && !b0.has_kv_rows &&
                                      (cur_M == 1u || [&]() {
                                          const int64_t k0 = sc0.host_kidxs_buf[ck.tok_list[0]];
                                          for (uint32_t ii = 1u; ii < cur_M; ++ii) {
                                              if (sc0.host_kidxs_buf[ck.tok_list[ii]] != k0 + static_cast<int64_t>(ii)) {
                                                  return false;
                                              }
                                          }
                                          return true;
                                      }());
        const bool causal_suf = single_contig_kv &&
                                detail::causal_suffix(
                                    cur_M,
                                    static_cast<uint32_t>(sc0.host_kidxs_buf[ck.tok_list[0]]),
                                    kv_bucket,
                                    b0.has_kq_mask
                                        ? sc0.host_mask_f16.data() + static_cast<size_t>(ck.c0) * b0.mask_cols
                                        : nullptr,
                                    b0.mask_cols);
        const bool want_select_rows = (cur_M >= 64u && g.hidden_size >= 1024u && !env_flag("CV84X6_MOE_NO_SELECT_ROWS"));

        const uint64_t plan_key = g.structural_hash ^
                                  (static_cast<uint64_t>(cur_M) << 32) ^
                                  (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                  (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48) ^
                                  (static_cast<uint64_t>(per_token_write ? 1u : 0u) << 49) ^
                                  (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 50) ^
                                  (static_cast<uint64_t>(use_c2c_prefill ? 1u : 0u) << 51) ^
                                  (static_cast<uint64_t>(ck.streams) << 52) ^
                                  (static_cast<uint64_t>(causal_suf ? 1u : 0u) << 57) ^
                                  (static_cast<uint64_t>(want_select_rows ? 1u : 0u) << 58) ^
                                  0x54504D55ULL;

        auto* plans = cache.moe_plans.get_or_build(plan_key, ctx.stats, n_ranks, [&](auto& built) {
            group.parallel_run([&](size_t r) {
                build_tp_moe_prefill_rank_plan(exec, ck, cur_M, kv_bucket, per_stream_read, per_token_write,
                                               causal_suf, want_select_rows, use_c2c_prefill, r, built[r]);
            });
        });

        const auto stage_t0 = do_moe_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // Upload chunk hidden (dequant ONCE into r=0 mmap ION and DMA to r=1!) + RoPE/mask + GDN WY + iota
        std::vector<int32_t> chunk_pos(b0.mrope_used ? (4u * cur_M) : cur_M);
        for (uint32_t i = 0; i < cur_M; ++i) {
            const uint32_t m = ck.tok_list[i];
            if (!b0.mrope_used) {
                chunk_pos[i] = sc0.host_pos_buf[m];
            } else {
                for (uint32_t ax = 0; ax < 4u; ++ax) chunk_pos[ax * cur_M + i] = sc0.host_pos_buf[ax * g.M + m];
            }
        }
        const bool reuse_r0_embd = (n_ranks >= 2u) && sc0.opt_mmap_ion;
        const bool reuse_host_embd = !reuse_r0_embd && (n_ranks >= 2u) && b0.input.use_fused_get_rows;
        std::vector<uint16_t> shared_embd_host;
        if (reuse_r0_embd) {
            const auto& pl0 = (*plans)[0];
            sc0.ensure_ion(sc0.neuron_ion, static_cast<size_t>(pl0.neuron_layout.total_bytes + pl0.moe_scratch.total_bytes));
            write_tp_moe_hidden_to_rank(exec, 0u, pl0.neuron_layout, ck.tok_list, ck.contiguous, ck.c0);
        } else if (reuse_host_embd) {
            shared_embd_host.resize(static_cast<size_t>(cur_M) * g.hidden_size);
            if (ck.contiguous) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, b0.input.tok_ids_ptr + ck.c0,
                                          cur_M, g.hidden_size, g.tok_embd_scale, shared_embd_host.data());
            } else {
                std::vector<int32_t> gids(cur_M);
                for (uint32_t i = 0; i < cur_M; ++i) gids[i] = b0.input.tok_ids_ptr[ck.tok_list[i]];
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, gids.data(),
                                          cur_M, g.hidden_size, g.tok_embd_scale, shared_embd_host.data());
            }
        }
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& pl = (*plans)[r];
            auto& st = rs[r];
            const size_t need_neu = static_cast<size_t>(pl.neuron_layout.total_bytes + pl.moe_scratch.total_bytes);
            sc.ensure_ion(sc.neuron_ion, need_neu);
            sc.ensure_ion(sc.rope_mask_ion, pl.rope_layout.total_bytes);
            if (r == 0u) {
                if (pl.prefill_iota_offset > 0) {
                    std::vector<uint32_t> iota(pl.max_experts);
                    for (uint32_t e = 0; e < iota.size(); ++e) iota[e] = e;
                    sc.ensure_ion(sc.router_ion, pl.prefill_iota_offset + iota.size() * sizeof(uint32_t));
                    sc.router_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), pl.prefill_iota_offset);
                } else {
                    sc.ensure_ion(sc.router_ion, static_cast<size_t>(cur_M) * pl.max_experts * sizeof(float));
                }
            }
            st.batch.upload_wy(sc, pl.neuron_layout);
            if (reuse_r0_embd) {
                if (r > 0u) {
                    const size_t bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
                    const uint8_t* src0 = static_cast<const uint8_t*>(sc0.neuron_ion.map()) + (*plans)[0].neuron_layout.hidden;
                    sc.neuron_ion.upload(src0, bytes, pl.neuron_layout.hidden);
                }
            } else if (reuse_host_embd) {
                sc.neuron_ion.upload(shared_embd_host.data(), shared_embd_host.size() * sizeof(uint16_t),
                                     pl.neuron_layout.hidden);
            } else {
                write_tp_moe_hidden_to_rank(exec, r, pl.neuron_layout, ck.tok_list, ck.contiguous, ck.c0);
            }
            uint8_t* mapped_rm = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.rope_mask_ion.map()) : nullptr;
            auto fill_rm = [&](uint8_t* base) {
                auto* cos_p = reinterpret_cast<float*>(base + pl.rope_layout.cos_off);
                auto* sin_p = reinterpret_cast<float*>(base + pl.rope_layout.sin_off);
                auto* mask_p = reinterpret_cast<float*>(base + pl.rope_layout.mask_off);
                compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, chunk_pos.data(), cur_M, cos_p, sin_p);
                if (pl.rope_layout.diagonal_mask) detail::fill_diagonal_mask(mask_p);
                else st.batch.fill_mask(ck.tok_list, kv_bucket, mask_p);
            };
            if (mapped_rm) {
                fill_rm(mapped_rm);
                sc.rope_mask_ion.flush(0, pl.rope_layout.total_bytes);
            } else {
                sc.host_rope_buf.assign(pl.rope_layout.total_bytes, 0);
                fill_rm(sc.host_rope_buf.data());
                sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.rope_layout.total_bytes, 0);
            }
        });
        const double tp_stage_ms = do_moe_prof ? (us_since(stage_t0) / 1000.0) : 0.0;
        const double tp_prep_fn_ms = do_moe_prof ? (us_since(exec.fn_t0) / 1000.0 - tp_stage_ms) : 0.0;

        std::vector<IonBuffer*> ar_bufs(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) ar_bufs[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;
        const size_t proj_off = static_cast<size_t>((*plans)[0].neuron_layout.proj_tmp);
        const size_t hid_off = static_cast<size_t>((*plans)[0].neuron_layout.hidden);
        const size_t ar_elems = static_cast<size_t>(cur_M) * g.hidden_size;

        auto make_attn_req = [&](size_t r, size_t li) -> MultiFullnetRequest {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const auto& pl = (*plans)[r];
            MultiFullnetRequest req;
            req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            req.inputs.push_back({st.aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
            if (rank_g[r].layers[li].is_gdn) {
                req.inputs.push_back({st.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({st.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            } else if (ck.equal_ms) {
                for (uint32_t s = 0; s < ck.streams; ++s) {
                    const int64_t kf = sc.host_kidxs_buf[ck.tok_list[s * ck.tps]];
                    const uint32_t strm = static_cast<uint32_t>(kf / st.batch.max_seq);
                    const uint32_t lc = static_cast<uint32_t>(kf % st.batch.max_seq);
                    const uint64_t rb = st.batch.kv_buf->base_addr +
                                        static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes;
                    const uint64_t wb = rb + static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL;
                    req.inputs.push_back({rb, make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                    req.inputs.push_back({wb, make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                }
            } else if (ck.union_cb) {
                if (per_stream_read) {
                    for (uint32_t s = 0; s < cur_M; ++s) {
                        const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[s] / st.batch.max_seq);
                        req.inputs.push_back({st.batch.kv_buf->base_addr +
                                                  static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes,
                                              make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                    }
                } else {
                    req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                    req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                }
                for (uint32_t s = 0; s < cur_M; ++s) {
                    const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[s] / st.batch.max_seq);
                    const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[s] % st.batch.max_seq);
                    const uint64_t ws = static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes +
                                        static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL;
                    req.inputs.push_back({st.batch.kv_buf->base_addr + ws,
                                          make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                }
            } else {
                const uint64_t ws =
                    static_cast<uint64_t>(sc.host_kidxs_buf[ck.tok_list[0]]) * st.batch.first_fa->head_dim * 2ULL;
                req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                req.inputs.push_back({st.batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                req.inputs.push_back({st.batch.kv_buf->base_addr + ws, make_tagged_addr(kTagKvKWrite, 0), 0});
                req.inputs.push_back({st.batch.kv_buf->base_addr + ws, make_tagged_addr(kTagKvVWrite, 0), 0});
            }
            req.outputs.push_back({sc.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
            pl.attn_cmds[li].fill_request(req);
            if (req.cdma_cmd_nums[0] > 0u) req.sccl = group.sccl_info(r);
            return req;
        };

        auto assemble_tp_wave = [&](size_t r, int buf_slot, const MoeFfnPrefillConfig& pc,
                                    const MoeRouteResult& route, MultiCoreCmdBuffer& cmd_tmp,
                                    MultiFullnetRequest& out_req) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const uint32_t nc = st.rt->num_cores();
            const bool use_direct_mmap = sc.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD");
            auto& bdc_pool = sc.moe_prefill_bdc[buf_slot];
            auto& gdma_pool = sc.moe_prefill_gdma[buf_slot];

            out_req = MultiFullnetRequest{};
            out_req.num_cores = nc;
            out_req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            out_req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});

            if (use_direct_mmap) {
                std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
                estimate_moe_ffn_prefill_bytes(pc, route, bdc_cap, gdma_cap, nc);
                for (uint32_t c = 0; c < nc; ++c) {
                    sc.ensure_ion(bdc_pool[c], std::max<size_t>(bdc_cap[c], 65536u));
                    sc.ensure_ion(gdma_pool[c], std::max<size_t>(gdma_cap[c], 65536u));
                    uint8_t* bp = static_cast<uint8_t*>(bdc_pool[c].map());
                    uint8_t* gp = static_cast<uint8_t*>(gdma_pool[c].map());
                    cmd_tmp.core(c).bind_external_buffers(bp, bdc_pool[c].size(), gp, gdma_pool[c].size());
                }
                emit_moe_ffn_prefill_4core(
                    cmd_tmp, pc, route, /*finalize_in_workers=*/true,
                    [&](uint32_t c, size_t b_sz, size_t g_sz) {
                        bdc_pool[c].flush(0, b_sz);
                        gdma_pool[c].flush(0, g_sz);
                    });
                for (uint32_t c = 0; c < nc; ++c) {
                    const size_t b_sz = cmd_tmp.core(c).bdc_size();
                    const size_t g_sz = cmd_tmp.core(c).gdma_size();
                    out_req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
                    out_req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
                    out_req.cmd_groups[c].push_back(CmdGroupDesc{
                        static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                        static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                        static_cast<uint32_t>(b_sz),
                        static_cast<uint32_t>(g_sz),
                    });
                    cmd_tmp.core(c).unbind_external_buffers();
                }
            } else {
                for (uint32_t c = 0; c < nc; ++c) cmd_tmp.core(c).unbind_external_buffers();
                cmd_tmp.reset();
                emit_moe_ffn_prefill_4core(cmd_tmp, pc, route, /*finalize_in_workers=*/true);

                std::array<size_t, kCoreNum> bdc_off{}, gdma_off{};
                size_t total_pack = 0;
                for (uint32_t c = 0; c < nc; ++c) {
                    total_pack = align_up_sz(total_pack, 256u);
                    bdc_off[c] = total_pack;
                    total_pack += cmd_tmp.core(c).bdc_size();
                    total_pack = align_up_sz(total_pack, 256u);
                    gdma_off[c] = total_pack;
                    total_pack += cmd_tmp.core(c).gdma_size();
                }
                total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
                if (sc.host_cmd_pack_buf.size() < total_pack) sc.host_cmd_pack_buf.resize(total_pack);
                uint8_t* dst = sc.host_cmd_pack_buf.data();
                for (uint32_t c = 0; c < nc; ++c) {
                    std::memcpy(dst + bdc_off[c], cmd_tmp.core(c).bdc_data(), cmd_tmp.core(c).bdc_size());
                    std::memcpy(dst + gdma_off[c], cmd_tmp.core(c).gdma_data(), cmd_tmp.core(c).gdma_size());
                }
                auto& packed_ion = sc.moe_prefill_cmd_packed[buf_slot];
                sc.ensure_ion(packed_ion, std::max<size_t>(total_pack, 256ULL * 1024ULL));
                packed_ion.upload(dst, total_pack, 0);
                const uint64_t cmd_base = packed_ion.device_addr();
                for (uint32_t c = 0; c < nc; ++c) {
                    out_req.bdc_cmd_addrs[c] = cmd_base + bdc_off[c];
                    out_req.gdma_cmd_addrs[c] = cmd_base + gdma_off[c];
                    out_req.cmd_groups[c].push_back(CmdGroupDesc{
                        static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count()),
                        static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count()),
                        static_cast<uint32_t>(cmd_tmp.core(c).bdc_size()),
                        static_cast<uint32_t>(cmd_tmp.core(c).gdma_size()),
                    });
                }
            }
        };

        std::vector<MultiCoreCmdBuffer> rank_moe_cmds;
        rank_moe_cmds.reserve(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) rank_moe_cmds.emplace_back(rs[r].rt->topology());

        double tp_attn0_ms = 0.0, tp_route_ms = 0.0, tp_jit_w0_ms = 0.0, tp_jit_w1_ms = 0.0;
        double tp_cp_r1_ms = 0.0, tp_dma_r1_ms = 0.0, tp_sync_ms = 0.0;
        const auto now_tp_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };

        // Optional one-shot microsecond waterfall probe (CV84X6_TP_WATERFALL=1)
        if (use_c2c_prefill && env_flag("CV84X6_TP_WATERFALL")) {
            run_tp_moe_prefill_waterfall_probe(exec, *plans, ck, cur_M, kv_bucket);
        }

        // Helper: check if Rank 0 and Rank 1 have identical MoE weight layouts for layer `li`
        // so we can compile each wave ONCE and share the exact BDC+GDMA bytes across both ranks!
        auto same_moe_layout_2rank = [&](size_t li) -> bool {
            if (!use_c2c_prefill || n_ranks != 2u || env_flag("CV84X6_NO_TP_SHARED_JIT")) return false;
            const auto& pl0 = (*plans)[0];
            const auto& pl1 = (*plans)[1];
            if (pl0.neuron_layout.total_bytes != pl1.neuron_layout.total_bytes ||
                pl0.neuron_layout.norm != pl1.neuron_layout.norm ||
                pl0.neuron_layout.proj_tmp != pl1.neuron_layout.proj_tmp ||
                pl0.moe_scratch.total_bytes != pl1.moe_scratch.total_bytes ||
                pl0.moe_scratch.packed_in != pl1.moe_scratch.packed_in ||
                pl0.moe_scratch.packed_swiglu != pl1.moe_scratch.packed_swiglu ||
                pl0.moe_scratch.packed_out != pl1.moe_scratch.packed_out ||
                pl0.moe_scratch.shexp_out != pl1.moe_scratch.shexp_out ||
                pl0.moe_scratch.shexp_gate_f != pl1.moe_scratch.shexp_gate_f) {
                return false;
            }
            const auto& m0 = rs[0].layers_ptr->moe_w[li];
            const auto& m1 = rs[1].layers_ptr->moe_w[li];
            auto sl_eq = [](const MoeSlicedWeightLayout& a, const MoeSlicedWeightLayout& b) {
                return a.n_slices == b.n_slices && a.slice_n == b.slice_n && a.lane_major == b.lane_major &&
                       a.p0_kb == b.p0_kb && a.p1_kb == b.p1_kb &&
                       a.w0_base == b.w0_base && a.w0_slice_stride == b.w0_slice_stride && a.w0_exp_stride == b.w0_exp_stride &&
                       a.w1_base == b.w1_base && a.w1_slice_stride == b.w1_slice_stride && a.w1_exp_stride == b.w1_exp_stride &&
                       a.q_base == b.q_base && a.q_slice_stride == b.q_slice_stride && a.q_exp_stride == b.q_exp_stride;
            };
            return rank_g[0].layers[li].moe.ffn_exp_size == rank_g[1].layers[li].moe.ffn_exp_size &&
                   m0.group_size == m1.group_size &&
                   m0.gate_bits == m1.gate_bits && m0.up_bits == m1.up_bits && m0.down_bits == m1.down_bits &&
                   m0.gate_sym_zp == m1.gate_sym_zp && m0.up_sym_zp == m1.up_sym_zp && m0.down_sym_zp == m1.down_sym_zp &&
                   m0.gate_w == m1.gate_w && m0.gate_q == m1.gate_q && m0.stride_gate == m1.stride_gate &&
                   m0.up_w == m1.up_w && m0.up_q == m1.up_q && m0.stride_up == m1.stride_up &&
                   m0.down_w == m1.down_w && m0.down_q == m1.down_q && m0.stride_down == m1.stride_down &&
                   m0.has_shared == m1.has_shared && m0.has_shared_gate == m1.has_shared_gate &&
                   sl_eq(m0.gate_sliced, m1.gate_sliced) &&
                   sl_eq(m0.up_sliced, m1.up_sliced) &&
                   sl_eq(m0.down_sliced, m1.down_sliced);
        };

        auto build_moe_pc = [&](size_t r, size_t li, const MoeRouteResult& route, bool upload_routes) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& rg = rank_g[r];
            const auto& pl = (*plans)[r];
            const auto& mw = rs[r].layers_ptr->moe_w[li];
            const uint64_t moe_base = pl.neuron_layout.total_bytes;

            MoeFfnPrefillConfig pc;
            pc.M = cur_M;
            pc.hidden_size = rg.hidden_size;
            pc.ffn_exp_size = rg.layers[li].moe.ffn_exp_size;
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
            pc.ffn_shexp_size = rg.layers[li].moe.ffn_shexp_size;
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
            pc.offset_norm_x = pl.neuron_layout.norm;
            pc.offset_hidden = use_c2c_prefill ? pl.neuron_layout.proj_tmp : pl.neuron_layout.hidden;
            pc.offset_packed_in = moe_base + pl.moe_scratch.packed_in;
            pc.offset_packed_swiglu = moe_base + pl.moe_scratch.packed_swiglu;
            pc.offset_packed_out = moe_base + pl.moe_scratch.packed_out;
            pc.offset_shexp_swiglu = moe_base + pl.moe_scratch.shexp_swiglu;
            pc.offset_shexp_out = moe_base + pl.moe_scratch.shexp_out;
            pc.offset_shexp_gate_f = moe_base + pl.moe_scratch.shexp_gate_f;
            pc.emit_shared_expert = !(mw.has_shared && ((use_c2c_prefill && r > 0u) || pl.shexp_cmds[li].storage.valid()));
            pc.fuse_residual_add = (!use_c2c_prefill && r == 0u);
            pc.vectorize_scatter_64lane = !env_flag("CV84X6_MOE_NO_VEC_SCATTER");
            pc.cross_bucket_zero_bubble = !env_flag("CV84X6_MOE_NO_CB_ZEROBUBBLE");
            if (upload_routes && pc.vectorize_scatter_64lane && cur_M >= 8u && !env_flag("CV84X6_MOE_NO_BATCH_SCATTER")) {
                upload_moe_routes(sc, route, moe_base, pl.moe_scratch, pc);
            }
            return pc;
        };

        std::vector<float> host_scores;
        if (use_c2c_prefill) {
            // Launch Layer 0 Attention (+ C2C_AR_attn + ResNorm + Router_r0 / SharedExp_r1) across both ranks
            const double t0 = do_moe_prof ? now_tp_ms() : 0.0;
            for (size_t r = 0; r < n_ranks; ++r) {
                auto req0 = make_attn_req(r, 0u);
                rs[r].rt->launch_async(req0);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            // Only wait for Rank 0 to finish Router_0; Rank 1 finishes SharedExp_0 in parallel with Host routing!
            rs[0].rt->sync();
            if (do_moe_prof) tp_attn0_ms += now_tp_ms() - t0;
        }

        for (size_t i = 0; i < n_layers; ++i) {
            if (!use_c2c_prefill) {
                // C2C=0 fallback: Attn -> Host AllReduce -> ResNorm+Router
                group.parallel_run([&](size_t r) {
                    auto req = make_attn_req(r, i);
                    rs[r].rt->launch_sync(req);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                });
                if (!ffn_only) {
                    allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
                    group.parallel_run([&](size_t r) {
                        auto& sc = *ctx.multi_sub_ctxs[r];
                        auto& st = rs[r];
                        MultiFullnetRequest rreq;
                        rreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                        rreq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                        rreq.inputs.push_back({st.aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
                        rreq.outputs.push_back({sc.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                        (*plans)[r].moe_cmds[i].fill_request(rreq);
                        st.rt->launch_sync(rreq);
                        sc.stats.multi_fullnet_launches++;
                    });
                }
            }

            if (!g.layers[i].is_moe) {
                if (use_c2c_prefill) {
                    for (size_t rr = 1u; rr < n_ranks; ++rr) rs[rr].rt->sync();
                    if (i + 1u < n_layers) {
                        for (size_t r = 0; r < n_ranks; ++r) {
                            auto nreq = make_attn_req(r, i + 1u);
                            rs[r].rt->launch_async(nreq);
                            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                        }
                        rs[0].rt->sync();
                    }
                }
                continue;
            }

            // 1. Launch static SharedExp_i IMMEDIATELY on Rank 0 (Rank 1 already fused SharedExp_i inside attn_cmds[i]!)
            for (size_t r = 0; r < n_ranks; ++r) {
                if (use_c2c_prefill && r > 0u) continue;
                auto& sc = *ctx.multi_sub_ctxs[r];
                auto& st = rs[r];
                const auto& pl = (*plans)[r];
                const auto& mw = st.layers_ptr->moe_w[i];
                if (mw.has_shared && pl.shexp_cmds[i].storage.valid()) {
                    MultiFullnetRequest sreq;
                    sreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    sreq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    pl.shexp_cmds[i].fill_request(sreq);
                    st.rt->launch_async(sreq);
                    sc.stats.multi_fullnet_launches++;
                }
            }

            // 2. Host routes ONCE from rank 0's router output (guaranteed identical across all ranks)
            const double tr0 = do_moe_prof ? now_tp_ms() : 0.0;
            const auto& l_moe = g.layers[i].moe;
            const uint32_t E = l_moe.n_experts;
            const uint32_t select_k = (*plans)[0].prefill_selection[i];
            const size_t sc_cnt = static_cast<size_t>(cur_M) * (select_k ? (2u * select_k + 1u) : E);
            const size_t sc_bytes = sc_cnt * sizeof(float);
            const float* score_ptr = nullptr;
            const float* m_router = sc0.opt_mmap_ion ? static_cast<const float*>(sc0.router_ion.map()) : nullptr;
            if (m_router) {
                sc0.router_ion.invalidate(0, sc_bytes);
                score_ptr = m_router;
            } else {
                host_scores.resize(sc_cnt);
                sc0.router_ion.download(host_scores.data(), sc_bytes, 0);
                score_ptr = host_scores.data();
            }
            MoeRoutingParams rp;
            rp.n_experts = E;
            rp.top_k = l_moe.top_k;
            rp.gating_func = l_moe.gating_func;
            rp.normalize_weights = l_moe.normalize_weights;
            rp.norm_eps = l_moe.norm_eps;
            rp.clamp_min = l_moe.clamp_min;
            rp.weights_scale = l_moe.weights_scale;
            const bool already_probs =
                (l_moe.gating_func == MoeGatingFunc::Softmax || l_moe.gating_func == MoeGatingFunc::Sigmoid);
            const float* bias_ptr = rs[0].aux->layers[i].has_exp_probs_b
                                        ? rs[0].aux->layers[i].exp_probs_b_host.data()
                                        : nullptr;
            MoeRouteResult route = select_k
                                       ? moe_route_selected(score_ptr, cur_M, rp, 2048u)
                                       : moe_route_tokens(score_ptr, cur_M, rp, already_probs, bias_ptr, 2048u);
            if (do_moe_prof) tp_route_ms += now_tp_ms() - tr0;

            // 3. Execute 3-Wave (or 2-Wave) Split sharded MoE FFN + fused C2C_AR_ffn + next Attn_{i+1}!
            const bool do_wave_split = wave_split_en && (route.buckets.size() >= 16u);
            const bool do_3wave = do_wave_split && (route.buckets.size() >= 24u) && !env_flag("CV84X6_NO_TP_3WAVE");
            const bool shared_jit = same_moe_layout_2rank(i) &&
                                    sc0.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD");
            if (shared_jit) {
                auto pc = build_moe_pc(0u, i, route, /*upload_routes=*/true);
                if (pc.vectorize_scatter_64lane && cur_M >= 8u && !env_flag("CV84X6_MOE_NO_BATCH_SCATTER")) {
                    // Sync Rank 1 before writing its route tables / reusing packed wave slots from layer i-1!
                    rs[1].rt->sync();
                    MoeFfnPrefillConfig pc1_tmp = pc;
                    upload_moe_routes(*ctx.multi_sub_ctxs[1], route,
                                      (*plans)[1].neuron_layout.total_bytes, (*plans)[1].moe_scratch, pc1_tmp);
                } else {
                    rs[1].rt->sync();
                }

                const uint32_t nc = rs[0].rt->num_cores();
                auto& sc1 = *ctx.multi_sub_ctxs[1];
                struct SharedWaveMeta {
                    std::array<size_t, kCoreNum> b_sz{}, g_sz{};
                    std::array<int32_t, kCoreNum> b_cnt{}, g_cnt{};
                };
                auto compile_once_r0 = [&](int slot, const MoeFfnPrefillConfig& wpc,
                                           MultiFullnetRequest& out_r0, SharedWaveMeta& meta) {
                    auto& bdc_pool = sc0.moe_prefill_bdc[slot];
                    auto& gdma_pool = sc0.moe_prefill_gdma[slot];
                    auto& cmd_tmp = rank_moe_cmds[0];
                    std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
                    estimate_moe_ffn_prefill_bytes(wpc, route, bdc_cap, gdma_cap, nc);
                    for (uint32_t c = 0; c < nc; ++c) {
                        sc0.ensure_ion(bdc_pool[c], std::max<size_t>(bdc_cap[c], 65536u));
                        sc0.ensure_ion(gdma_pool[c], std::max<size_t>(gdma_cap[c], 65536u));
                        cmd_tmp.core(c).bind_external_buffers(
                            static_cast<uint8_t*>(bdc_pool[c].map()), bdc_pool[c].size(),
                            static_cast<uint8_t*>(gdma_pool[c].map()), gdma_pool[c].size());
                    }
                    emit_moe_ffn_prefill_4core(
                        cmd_tmp, wpc, route, /*finalize_in_workers=*/true,
                        [&](uint32_t c, size_t b_sz, size_t g_sz) {
                            bdc_pool[c].flush(0, b_sz);
                            gdma_pool[c].flush(0, g_sz);
                        });
                    out_r0 = MultiFullnetRequest{};
                    out_r0.num_cores = nc;
                    out_r0.inputs.push_back({sc0.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    out_r0.inputs.push_back({rs[0].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    for (uint32_t c = 0; c < nc; ++c) {
                        meta.b_sz[c] = cmd_tmp.core(c).bdc_size();
                        meta.g_sz[c] = cmd_tmp.core(c).gdma_size();
                        meta.b_cnt[c] = static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count());
                        meta.g_cnt[c] = static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count());
                        out_r0.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
                        out_r0.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
                        out_r0.cmd_groups[c].push_back(CmdGroupDesc{
                            meta.b_cnt[c], meta.g_cnt[c],
                            static_cast<uint32_t>(meta.b_sz[c]), static_cast<uint32_t>(meta.g_sz[c])});
                        cmd_tmp.core(c).unbind_external_buffers();
                    }
                };
                auto upload_and_build_r1 = [&](int slot, const SharedWaveMeta& meta, bool parallel_pack,
                                               MultiFullnetRequest& out_r1, double* out_cp_ms = nullptr,
                                               double* out_dma_ms = nullptr) {
                    auto& bdc_pool0 = sc0.moe_prefill_bdc[slot];
                    auto& gdma_pool0 = sc0.moe_prefill_gdma[slot];
                    std::array<size_t, kCoreNum> bdc_off{}, gdma_off{};
                    size_t total_pack = 0;
                    for (uint32_t c = 0; c < nc; ++c) {
                        total_pack = align_up_sz(total_pack, 256u);
                        bdc_off[c] = total_pack;
                        total_pack += meta.b_sz[c];
                        total_pack = align_up_sz(total_pack, 256u);
                        gdma_off[c] = total_pack;
                        total_pack += meta.g_sz[c];
                    }
                    total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
                    if (sc1.host_cmd_pack_buf.size() < total_pack) sc1.host_cmd_pack_buf.resize(total_pack);
                    uint8_t* dst = sc1.host_cmd_pack_buf.data();
                    const double tcp0 = out_cp_ms ? now_tp_ms() : 0.0;
                    if (parallel_pack && nc > 1u && total_pack >= 65536u) {
                        g_thread_pool().run_ncore(nc, [&](uint32_t c) {
                            std::memcpy(dst + bdc_off[c], bdc_pool0[c].map(), meta.b_sz[c]);
                            std::memcpy(dst + gdma_off[c], gdma_pool0[c].map(), meta.g_sz[c]);
                        });
                    } else {
                        for (uint32_t c = 0; c < nc; ++c) {
                            std::memcpy(dst + bdc_off[c], bdc_pool0[c].map(), meta.b_sz[c]);
                            std::memcpy(dst + gdma_off[c], gdma_pool0[c].map(), meta.g_sz[c]);
                        }
                    }
                    if (out_cp_ms) *out_cp_ms += now_tp_ms() - tcp0;
                    const double tdma0 = out_dma_ms ? now_tp_ms() : 0.0;
                    auto& packed_ion = sc1.moe_prefill_cmd_packed[slot];
                    sc1.ensure_ion(packed_ion, std::max<size_t>(total_pack, 256ULL * 1024ULL));
                    packed_ion.upload(dst, total_pack, 0);
                    if (out_dma_ms) *out_dma_ms += now_tp_ms() - tdma0;
                    const uint64_t cmd_base = packed_ion.device_addr();
                    out_r1 = MultiFullnetRequest{};
                    out_r1.num_cores = nc;
                    out_r1.inputs.push_back({sc1.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    out_r1.inputs.push_back({rs[1].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    for (uint32_t c = 0; c < nc; ++c) {
                        out_r1.bdc_cmd_addrs[c] = cmd_base + bdc_off[c];
                        out_r1.gdma_cmd_addrs[c] = cmd_base + gdma_off[c];
                        out_r1.cmd_groups[c].push_back(CmdGroupDesc{
                            meta.b_cnt[c], meta.g_cnt[c],
                            static_cast<uint32_t>(meta.b_sz[c]), static_cast<uint32_t>(meta.g_sz[c])});
                    }
                };
                auto push_c2c_tail = [&](size_t r) {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    const auto& pl = (*plans)[r];
                    if (i + 1u < n_layers) {
                        // Next layer attn_cmds[i+1] already fuses C2C_AR_ffn_i + ResidualRmsNorm!
                        auto nreq = make_attn_req(r, i + 1u);
                        rs[r].rt->launch_async(nreq);
                        sc.stats.multi_fullnet_launches++;
                    } else {
                        // Final layer: run standalone C2C_AR_ffn + ResidualAdd into hidden!
                        MultiFullnetRequest ar_req;
                        ar_req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                        pl.ffn_ar_cmd.fill_request(ar_req);
                        ar_req.sccl = group.sccl_info(r);
                        rs[r].rt->launch_async(ar_req);
                        sc.stats.multi_fullnet_launches++;
                    }
                };

                if (do_3wave) {
                    const uint32_t n_bks = static_cast<uint32_t>(route.buckets.size());
                    const uint32_t s1 = std::max<uint32_t>(2u, n_bks / 6u);
                    const uint32_t s2 = std::max<uint32_t>(s1 + 2u, (n_bks * 55u) / 100u);

                    MoeFfnPrefillConfig w0 = pc;
                    w0.bucket_begin = 0u; w0.bucket_end = s1;
                    w0.emit_stage1_gather = true; w0.emit_stage4_scatter = false;

                    MultiFullnetRequest req0_r0;
                    SharedWaveMeta meta0;
                    const double tw0 = do_moe_prof ? now_tp_ms() : 0.0;
                    compile_once_r0(0, w0, req0_r0, meta0);
                    if (do_moe_prof) tp_jit_w0_ms += now_tp_ms() - tw0;
                    rs[0].rt->launch_async(req0_r0);
                    sc0.stats.multi_fullnet_launches++;

                    MoeFfnPrefillConfig w1 = pc;
                    w1.bucket_begin = s1; w1.bucket_end = s2;
                    w1.emit_stage1_gather = false; w1.emit_shared_expert = false; w1.emit_stage4_scatter = false;

                    MultiFullnetRequest req1_r0;
                    SharedWaveMeta meta1;
                    group.parallel_run([&](size_t task_idx) {
                        if (task_idx == 0u) {
                            const double tw1 = do_moe_prof ? now_tp_ms() : 0.0;
                            compile_once_r0(1, w1, req1_r0, meta1);
                            if (do_moe_prof) tp_jit_w1_ms += now_tp_ms() - tw1;
                            rs[0].rt->launch_async(req1_r0);
                            sc0.stats.multi_fullnet_launches++;
                        } else {
                            MultiFullnetRequest req0_r1;
                            upload_and_build_r1(0, meta0, /*parallel_pack=*/false, req0_r1);
                            rs[1].rt->launch_async(req0_r1);
                            sc1.stats.multi_fullnet_launches++;
                        }
                    });

                    MoeFfnPrefillConfig w2 = pc;
                    w2.bucket_begin = s2; w2.bucket_end = n_bks;
                    w2.emit_stage1_gather = false; w2.emit_shared_expert = false; w2.emit_stage4_scatter = true;

                    MultiFullnetRequest req2_r0;
                    SharedWaveMeta meta2;
                    group.parallel_run([&](size_t task_idx) {
                        if (task_idx == 0u) {
                            const double tw2 = do_moe_prof ? now_tp_ms() : 0.0;
                            compile_once_r0(2, w2, req2_r0, meta2);
                            if (do_moe_prof) tp_jit_w1_ms += now_tp_ms() - tw2;
                            rs[0].rt->launch_async(req2_r0);
                            sc0.stats.multi_fullnet_launches++;
                            push_c2c_tail(0u);
                        } else {
                            MultiFullnetRequest req1_r1;
                            upload_and_build_r1(1, meta1, /*parallel_pack=*/false, req1_r1);
                            rs[1].rt->launch_async(req1_r1);
                            sc1.stats.multi_fullnet_launches++;
                        }
                    });

                    MultiFullnetRequest req2_r1;
                    upload_and_build_r1(2, meta2, /*parallel_pack=*/true, req2_r1,
                                        do_moe_prof ? &tp_cp_r1_ms : nullptr,
                                        do_moe_prof ? &tp_dma_r1_ms : nullptr);
                    rs[1].rt->launch_async(req2_r1);
                    sc1.stats.multi_fullnet_launches++;
                    push_c2c_tail(1u);

                    const double ts0 = do_moe_prof ? now_tp_ms() : 0.0;
                    // Sync Rank 0 (Router_{i+1} ready); Rank 1 finishes SharedExp_{i+1} in parallel with Host route!
                    rs[0].rt->sync();
                    if (i + 1u == n_layers) rs[1].rt->sync();
                    if (do_moe_prof) tp_sync_ms += now_tp_ms() - ts0;
                } else if (do_wave_split) {
                    const uint32_t split_idx = static_cast<uint32_t>(
                        std::max<size_t>(2u, route.buckets.size() / wave_div));
                    MoeFfnPrefillConfig w0 = pc;
                    w0.bucket_begin = 0u;
                    w0.bucket_end = split_idx;
                    w0.emit_stage1_gather = true;
                    w0.emit_stage4_scatter = false;

                    MultiFullnetRequest req0_r0;
                    SharedWaveMeta meta0;
                    const double tw0 = do_moe_prof ? now_tp_ms() : 0.0;
                    compile_once_r0(0, w0, req0_r0, meta0);
                    if (do_moe_prof) tp_jit_w0_ms += now_tp_ms() - tw0;
                    rs[0].rt->launch_async(req0_r0);
                    sc0.stats.multi_fullnet_launches++;

                    MoeFfnPrefillConfig w1 = pc;
                    w1.bucket_begin = split_idx;
                    w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
                    w1.emit_stage1_gather = false;
                    w1.emit_shared_expert = false;
                    w1.emit_stage4_scatter = true;

                    MultiFullnetRequest req1_r0;
                    SharedWaveMeta meta1;
                    group.parallel_run([&](size_t task_idx) {
                        if (task_idx == 0u) {
                            const double tw1 = do_moe_prof ? now_tp_ms() : 0.0;
                            compile_once_r0(1, w1, req1_r0, meta1);
                            if (do_moe_prof) tp_jit_w1_ms += now_tp_ms() - tw1;
                            rs[0].rt->launch_async(req1_r0);
                            sc0.stats.multi_fullnet_launches++;
                            push_c2c_tail(0u);
                        } else {
                            MultiFullnetRequest req0_r1;
                            upload_and_build_r1(0, meta0, /*parallel_pack=*/false, req0_r1);
                            rs[1].rt->launch_async(req0_r1);
                            sc1.stats.multi_fullnet_launches++;
                        }
                    });

                    MultiFullnetRequest req1_r1;
                    upload_and_build_r1(1, meta1, /*parallel_pack=*/true, req1_r1,
                                        do_moe_prof ? &tp_cp_r1_ms : nullptr,
                                        do_moe_prof ? &tp_dma_r1_ms : nullptr);
                    rs[1].rt->launch_async(req1_r1);
                    sc1.stats.multi_fullnet_launches++;
                    push_c2c_tail(1u);

                    const double ts0 = do_moe_prof ? now_tp_ms() : 0.0;
                    rs[0].rt->sync();
                    if (i + 1u == n_layers) rs[1].rt->sync();
                    if (do_moe_prof) tp_sync_ms += now_tp_ms() - ts0;
                } else {
                    const int slot = static_cast<int>(i & 1u);
                    MultiFullnetRequest req_r0, req_r1;
                    SharedWaveMeta meta;
                    const double tw0 = do_moe_prof ? now_tp_ms() : 0.0;
                    compile_once_r0(slot, pc, req_r0, meta);
                    if (do_moe_prof) tp_jit_w0_ms += now_tp_ms() - tw0;
                    rs[0].rt->launch_async(req_r0);
                    sc0.stats.multi_fullnet_launches++;
                    push_c2c_tail(0u);

                    upload_and_build_r1(slot, meta, /*parallel_pack=*/true, req_r1,
                                        do_moe_prof ? &tp_cp_r1_ms : nullptr,
                                        do_moe_prof ? &tp_dma_r1_ms : nullptr);
                    rs[1].rt->launch_async(req_r1);
                    sc1.stats.multi_fullnet_launches++;
                    push_c2c_tail(1u);

                    const double ts0 = do_moe_prof ? now_tp_ms() : 0.0;
                    rs[0].rt->sync();
                    if (i + 1u == n_layers) rs[1].rt->sync();
                    if (do_moe_prof) tp_sync_ms += now_tp_ms() - ts0;
                }
            } else {
                const double ts0 = do_moe_prof ? now_tp_ms() : 0.0;
                if (use_c2c_prefill) {
                    for (size_t rr = 1u; rr < n_ranks; ++rr) rs[rr].rt->sync();
                }
                group.parallel_run([&](size_t r) {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    auto& st = rs[r];
                    const auto& pl = (*plans)[r];
                    auto pc = build_moe_pc(r, i, route, /*upload_routes=*/true);

                    if (do_wave_split) {
                        const uint32_t split_idx = static_cast<uint32_t>(
                            std::max<size_t>(2u, route.buckets.size() / wave_div));
                        MoeFfnPrefillConfig w0 = pc;
                        w0.bucket_begin = 0u;
                        w0.bucket_end = split_idx;
                        w0.emit_stage1_gather = true;
                        w0.emit_stage4_scatter = false;

                        MultiFullnetRequest req0;
                        assemble_tp_wave(r, 0, w0, route, rank_moe_cmds[r], req0);
                        st.rt->launch_async(req0);
                        sc.stats.multi_fullnet_launches++;

                        MoeFfnPrefillConfig w1 = pc;
                        w1.bucket_begin = split_idx;
                        w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
                        w1.emit_stage1_gather = false;
                        w1.emit_shared_expert = false;
                        w1.emit_stage4_scatter = true;

                        MultiFullnetRequest req1;
                        assemble_tp_wave(r, 1, w1, route, rank_moe_cmds[r], req1);
                        st.rt->launch_async(req1);
                        sc.stats.multi_fullnet_launches++;
                    } else {
                        MultiFullnetRequest mreq;
                        assemble_tp_wave(r, static_cast<int>(i & 1u), pc, route, rank_moe_cmds[r], mreq);
                        st.rt->launch_async(mreq);
                        sc.stats.multi_fullnet_launches++;
                    }

                    if (use_c2c_prefill) {
                        if (i + 1u < n_layers) {
                            auto nreq = make_attn_req(r, i + 1u);
                            st.rt->launch_async(nreq);
                            sc.stats.multi_fullnet_launches++;
                        } else {
                            MultiFullnetRequest ar_req;
                            ar_req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                            pl.ffn_ar_cmd.fill_request(ar_req);
                            ar_req.sccl = group.sccl_info(r);
                            st.rt->launch_async(ar_req);
                            sc.stats.multi_fullnet_launches++;
                        }
                    }
                    st.rt->sync();
                });
                if (do_moe_prof) tp_sync_ms += now_tp_ms() - ts0;

                // 4. C2C=0 fallback: Host AllReduce hidden across N ranks
                if (!use_c2c_prefill) {
                    allreduce_same_off(ctx.multi_link, ar_bufs, hid_off, ar_elems);
                }
            }
        }
        if (do_moe_prof) {
            std::fprintf(stderr,
                         "[cv84x6-tp-moe-prof] prefill M=%u kv=%u c2c=%d wave=%d sel=%d causal=%d: "
                         "prep=%.2fms stage=%.2fms attn0=%.2fms route=%.2fms jit_w0=%.2fms jit_w1=%.2fms cp_r1=%.2fms dma_r1=%.2fms sync=%.2fms loop=%.2fms\n",
                         cur_M, kv_bucket, use_c2c_prefill ? 1 : 0, wave_split_en ? 1 : 0,
                         (*plans)[0].prefill_selection[0] ? 1 : 0, causal_suf ? 1 : 0,
                         tp_prep_fn_ms, tp_stage_ms,
                         tp_attn0_ms, tp_route_ms, tp_jit_w0_ms, tp_jit_w1_ms, tp_cp_r1_ms, tp_dma_r1_ms, tp_sync_ms,
                         tp_attn0_ms + tp_route_ms + tp_jit_w0_ms + tp_jit_w1_ms + tp_cp_r1_ms + tp_dma_r1_ms + tp_sync_ms);
        }

        // Collect output hidden rows for this chunk from rank 0
        const size_t row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
        const uint8_t* m_neu = sc0.opt_mmap_ion ? static_cast<const uint8_t*>(sc0.neuron_ion.map()) : nullptr;
        if (want_all && ck.contiguous) {
            const size_t nbytes = static_cast<size_t>(cur_M) * row_bytes;
            if (m_neu) {
                sc0.neuron_ion.invalidate(hid_off, nbytes);
                std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(ck.c0) * g.hidden_size,
                            m_neu + hid_off, nbytes);
            } else {
                sc0.neuron_ion.download(
                    ctx.pending_hidden_bf16.data() + static_cast<size_t>(ck.c0) * g.hidden_size,
                    nbytes, hid_off);
            }
        } else if (want_all) {
            std::vector<uint16_t> tmp(static_cast<size_t>(cur_M) * g.hidden_size);
            if (m_neu) {
                sc0.neuron_ion.invalidate(hid_off, static_cast<size_t>(cur_M) * row_bytes);
                std::memcpy(tmp.data(), m_neu + hid_off, static_cast<size_t>(cur_M) * row_bytes);
            } else {
                sc0.neuron_ion.download(tmp.data(), static_cast<size_t>(cur_M) * row_bytes, hid_off);
            }
            for (uint32_t i = 0; i < cur_M; ++i) {
                std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(ck.tok_list[i]) * g.hidden_size,
                            tmp.data() + static_cast<size_t>(i) * g.hidden_size, row_bytes);
            }
        } else {
            for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                const int32_t target = sc0.host_outids_buf[oi];
                for (uint32_t i = 0; i < cur_M; ++i) {
                    if (static_cast<int32_t>(ck.tok_list[i]) == target) {
                        const size_t soff = hid_off + static_cast<size_t>(i) * row_bytes;
                        if (m_neu) {
                            sc0.neuron_ion.invalidate(soff, row_bytes);
                            std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                                        m_neu + soff, row_bytes);
                        } else {
                            sc0.neuron_ion.download(
                                ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                                row_bytes, soff);
                        }
                        break;
                    }
                }
            }
        }
    }

    // Parallel sharded OutputHead across N ranks
    if (g.has_output_norm && g.has_lm_head) {
        std::vector<BufferContext*> rwbufs(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) rwbufs[r] = rs[r].wbuf;
        const uint32_t head_rows = g.n_outputs;
        const uint16_t* head_in = ctx.pending_hidden_bf16.data();
        std::vector<uint16_t> gathered;
        if (want_all && g.inp_out_ids != nullptr && head_rows < g.M) {
            gathered.resize(static_cast<size_t>(head_rows) * g.hidden_size);
            for (uint32_t oi = 0; oi < head_rows; ++oi) {
                const uint32_t tok = static_cast<uint32_t>(sc0.host_outids_buf[oi]);
                std::memcpy(gathered.data() + static_cast<size_t>(oi) * g.hidden_size,
                            ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok) * g.hidden_size,
                            static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
            }
            head_in = gathered.data();
        }
        run_tp_sharded_prefill_head(ctx, group, g, rank_g, rwbufs, head_in, head_rows, /*is_moe_head=*/true);
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

#endif

} // namespace cv84x6::backend
