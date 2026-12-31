// SPDX-License-Identifier: Apache-2.0
#include "tp_exec_internal.hpp"
#include "backend/conversion.hpp"
#include "recurrent_move.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

void write_tp_moe_hidden_to_rank(TpMoeExecContext& exec,
                                 size_t r,
                                 const NeuronLayout& nl,
                                 const std::vector<uint32_t>& tok_list,
                                 bool contiguous,
                                 uint32_t c0) {
    auto& sc0 = *exec.ctx.multi_sub_ctxs[0];
    auto& sc = *exec.ctx.multi_sub_ctxs[r];
    const auto& g = exec.g;
    const auto& b0 = exec.rs[0].batch;
    const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
    const size_t bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
    uint8_t* mapped = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.neuron_ion.map()) : nullptr;
    if (mapped) {
        auto* dst = reinterpret_cast<uint16_t*>(mapped + nl.hidden);
        if (b0.input.use_fused_get_rows) {
            if (contiguous) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, b0.input.tok_ids_ptr + c0,
                                          cur_M, g.hidden_size, g.tok_embd_scale, dst);
            } else {
                std::vector<int32_t> gids(cur_M);
                for (uint32_t i = 0; i < cur_M; ++i) gids[i] = b0.input.tok_ids_ptr[tok_list[i]];
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, gids.data(),
                                          cur_M, g.hidden_size, g.tok_embd_scale, dst);
            }
        } else if (contiguous) {
            std::memcpy(dst, sc0.host_bf16_in.data() + static_cast<size_t>(c0) * g.hidden_size, bytes);
        } else {
            for (uint32_t i = 0; i < cur_M; ++i) {
                std::memcpy(dst + static_cast<size_t>(i) * g.hidden_size,
                            sc0.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                            static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
            }
        }
        sc.neuron_ion.flush(nl.hidden, bytes);
    } else {
        std::vector<uint16_t> tmp(static_cast<size_t>(cur_M) * g.hidden_size);
        if (b0.input.use_fused_get_rows) {
            if (contiguous) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, b0.input.tok_ids_ptr + c0,
                                          cur_M, g.hidden_size, g.tok_embd_scale, tmp.data());
            } else {
                std::vector<int32_t> gids(cur_M);
                for (uint32_t i = 0; i < cur_M; ++i) gids[i] = b0.input.tok_ids_ptr[tok_list[i]];
                dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, gids.data(),
                                          cur_M, g.hidden_size, g.tok_embd_scale, tmp.data());
            }
        } else if (contiguous) {
            std::memcpy(tmp.data(), sc0.host_bf16_in.data() + static_cast<size_t>(c0) * g.hidden_size, bytes);
        } else {
            for (uint32_t i = 0; i < cur_M; ++i) {
                std::memcpy(tmp.data() + static_cast<size_t>(i) * g.hidden_size,
                            sc0.host_bf16_in.data() + static_cast<size_t>(tok_list[i]) * g.hidden_size,
                            static_cast<size_t>(g.hidden_size) * sizeof(uint16_t));
            }
        }
        sc.neuron_ion.upload(tmp.data(), bytes, nl.hidden);
    }
}

namespace {

struct TpMoeDecodeParams {
    uint32_t kv_bucket = 64;
    uint32_t compact_rows = 0;
    bool per_stream_read = false;
    bool per_token_write = false;
    uint32_t p2_tn = 512;
    size_t score_bytes = 0;
    size_t guard_stride = 0;
    bool use_c2c = false;
    bool want_c2c_bcast = false;
    bool want_sharded_router = false;
};

void build_tp_moe_decode_rank_plan(TpMoeExecContext& exec,
                                   const TpMoeDecodeParams& dp,
                                   size_t r,
                                   TpMoeRankPlan& pl) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    const auto& rg = exec.rank_g[r];
    auto& sc = *ctx.multi_sub_ctxs[r];
    auto& st = exec.rs[r];
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;
    const bool ffn_only = exec.ffn_only;

    pl.M = g.M;
    pl.kv_bucket = dp.kv_bucket;
    pl.max_experts = st.layers_ptr->max_experts;
    pl.ffn_only = ffn_only;
    pl.gather_mode = true;
    pl.includes_head = true;
    pl.vocab_rank = rg.vocab_size;
    pl.score_bytes = dp.score_bytes;
    pl.guard_stride = dp.guard_stride;
    pl.neuron_layout = st.layers_ptr->neuron_layout(g.M, rg.hidden_size);
    pl.moe_scratch = plan_moe_scratch_layout(g.M, rg.hidden_size, st.layers_ptr->max_ffn_exp,
                                             st.layers_ptr->max_top_k, st.layers_ptr->max_ffn_shexp);
    pl.rope_layout = plan_rope_mask_layout(g.M, st.layers_ptr->rotary_dim, dp.kv_bucket, false, dp.compact_rows);
    pl.c2c_fused = dp.use_c2c;
    const uint64_t moe_base = pl.neuron_layout.total_bytes;

    auto make_moe_head_cfg = [&]() {
        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(rg.lm_head_w, hb, hmeta)) {
            throw std::runtime_error("cv84x6-tp-moe: missing lm_head meta");
        }
        OutputHeadConfig hc;
        hc.M = g.M;
        hc.hidden_size = rg.hidden_size;
        hc.vocab_size = rg.vocab_size;
        hc.lm_head_bits = hmeta.weight_bits;
        hc.group_size = hmeta.group_size;
        hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
        hc.rms_eps = rg.output_norm_eps;
        hc.has_output_bias = (rg.lm_head_b != nullptr);
        hc.tag_input = kTagActNeuron;
        hc.offset_input = pl.neuron_layout.hidden;
        hc.tag_norm_tmp = kTagActNeuron;
        hc.offset_norm_tmp = pl.neuron_layout.norm;
        hc.tag_head_weights = kTagLayerWeights;
        hc.offset_output_norm_w = st.wbuf->offset_of(rg.output_norm_w);
        hc.offset_lm_head_w = hmeta.w_offset;
        hc.offset_lm_head_q = hmeta.q_offset;
        if (rg.lm_head_b) hc.offset_output_b = st.wbuf->offset_of(rg.lm_head_b);
        hc.tag_logits = kTagLogitsOut;
        hc.offset_logits = 0;
        hc.logit_scale = rg.logit_scale;
        hc.logit_softcap = rg.logit_softcap;
        return hc;
    };

    if (dp.use_c2c) {
        // Single-launch fused all-layers MoE Gather + OutputHead with hardware C2C AllReduce!
        MultiCoreCmdBuffer cmd(st.rt->topology());
        uint16_t msg = 0x18;
        uint32_t c2c_seq = 0;
        const uint32_t ar_elems = g.M * rg.hidden_size;
        pl.c2c_bcast_inputs = dp.want_c2c_bcast &&
                              pl.rope_layout.total_bytes <= 512u * 1024u &&
                              (pl.rope_layout.total_bytes & 1u) == 0u;
        if (pl.c2c_bcast_inputs) {
            emit_c2c_broadcast_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                     group.c2c_status().topology_kind, kTagActNeuron,
                                     pl.neuron_layout.hidden,
                                     g.M * rg.hidden_size * static_cast<uint32_t>(sizeof(uint16_t)),
                                     msg, c2c_seq, /*skip_start_barrier=*/true);
            emit_c2c_broadcast_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                     group.c2c_status().topology_kind, kTagRopeMask,
                                     0ULL, static_cast<uint32_t>(pl.rope_layout.total_bytes),
                                     msg, c2c_seq, /*skip_start_barrier=*/true);
        }

        for (size_t i = 0; i < n_layers; ++i) {
            MoeAttnCbParams cb;
            cb.fa_n_streams = g.M;
            cb.fa_per_stream_kv_read = dp.per_stream_read;
            cb.fa_per_token_kv_write = dp.per_token_write;
            cb.gdn_n_seqs = st.state.gdn_n_seqs;
            cb.gdn_conv_slot_stride = st.state.gdn_conv4_slot_bytes;
            cb.gdn_rec_slot_stride = st.state.gdn_rec_slot_bytes;

            TransformerLayerConfig tcfg;
            fill_moe_attn_layer_cfg(sc, rg, i, g.M, dp.kv_bucket, st.batch.max_seq,
                                    st.layers_ptr->n_heads, st.layers_ptr->n_kv_heads, st.layers_ptr->head_dim,
                                    st.layers_ptr->rotary_dim, pl.neuron_layout, pl.rope_layout,
                                    st.wbuf, st.batch.kv_buf, st.batch.rec_buf,
                                    *st.aux, (*st.gdn_conv4_layer_offs_ptr)[i], cb, tcfg);
            if (rg.layers[i].is_gdn) {
                tcfg.gdn_conv_w_tag = 13u;
                tcfg.weights.conv_w = st.aux->layers[i].gdn_conv_w_off;
            }
            tcfg.skip_start_barrier = (i > 0u) || pl.c2c_bcast_inputs;

            auto emit_moe_body = [&]() {
                auto rtk = make_router_topk(rg, *st.aux, i, pl.neuron_layout);
                rtk.M = g.M;
                rtk.tag_scratch = kTagActNeuron;
                rtk.offset_router_scores = moe_base + pl.moe_scratch.total_bytes;
                rtk.offset_top_idx_eu = moe_base + pl.moe_scratch.packed_in;
                rtk.offset_top_w_eu = rtk.offset_router_scores + dp.score_bytes;
                rtk.emit_end_barrier = true;
                if (dp.want_sharded_router) {
                    rtk.router_shard_count = static_cast<uint32_t>(n_ranks);
                    const bool cas_flag =
                        (n_ranks == 4u &&
                         group.c2c_status().topology_kind == C2cTopologyKind::QuadCascade);
                    rtk.router_shard_rank =
                        static_cast<uint32_t>(r) | (cas_flag ? kRouterShardCascadeFlag : 0u);
                    rtk.router_c2c_seq = &c2c_seq;
                }
                auto omc = make_gather_ffn(rg, i, st.layers_ptr->moe_w[i], pl.neuron_layout,
                                           pl.moe_scratch, rtk, dp.p2_tn, /*fuse_residual=*/(r == 0u));
                emit_moe_routed_rows(cmd, rtk, omc, msg);
            };

            if (ffn_only) {
                emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                emit_moe_body();
                emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                              group.c2c_status().topology_kind, kTagActNeuron,
                                              pl.neuron_layout.hidden,
                                              pl.neuron_layout.hidden,
                                              ar_elems, msg, c2c_seq,
                                              /*skip_start_barrier=*/true);
            } else {
                tcfg.skip_post_attn_res_norm = true;
                emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
                emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                              group.c2c_status().topology_kind, kTagActNeuron,
                                              pl.neuron_layout.proj_tmp,
                                              pl.neuron_layout.proj_tmp,
                                              ar_elems, msg, c2c_seq,
                                              /*skip_start_barrier=*/true);

                ResidualRmsNormConfig rrn;
                rrn.M = g.M;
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
                emit_residual_rmsnorm_4core(cmd, rrn);
                emit_moe_body();
                emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                              group.c2c_status().topology_kind, kTagActNeuron,
                                              pl.neuron_layout.hidden,
                                              pl.neuron_layout.hidden,
                                              ar_elems, msg, c2c_seq,
                                              /*skip_start_barrier=*/true);
            }
        }

        OutputHeadConfig hc = make_moe_head_cfg();
        hc.skip_start_barrier = true;
        emit_output_head_4core(cmd, hc, msg);
        cmd.finalize();
        pl.fused_cmd = TpProgramSlabBuilder::upload_single(
            *st.rt, std::move(cmd), sc.opt_mmap_ion, pl.cmd_slabs);
        return;
    }

    pl.attn_cmds.resize(n_layers);
    if (!ffn_only) pl.moe_cmds.resize(n_layers);
    TpProgramSlabBuilder slab_builder(*st.rt, sc.opt_mmap_ion, pl.cmd_slabs);

    for (size_t i = 0; i < n_layers; ++i) {
        MoeAttnCbParams cb;
        cb.fa_n_streams = g.M;
        cb.fa_per_stream_kv_read = dp.per_stream_read;
        cb.fa_per_token_kv_write = dp.per_token_write;
        cb.gdn_n_seqs = st.state.gdn_n_seqs;
        cb.gdn_conv_slot_stride = st.state.gdn_conv4_slot_bytes;
        cb.gdn_rec_slot_stride = st.state.gdn_rec_slot_bytes;

        TransformerLayerConfig tcfg;
        fill_moe_attn_layer_cfg(sc, rg, i, g.M, dp.kv_bucket, st.batch.max_seq,
                                st.layers_ptr->n_heads, st.layers_ptr->n_kv_heads, st.layers_ptr->head_dim,
                                st.layers_ptr->rotary_dim, pl.neuron_layout, pl.rope_layout,
                                st.wbuf, st.batch.kv_buf, st.batch.rec_buf,
                                *st.aux, (*st.gdn_conv4_layer_offs_ptr)[i], cb, tcfg);
        if (rg.layers[i].is_gdn) {
            tcfg.gdn_conv_w_tag = 13u;
            tcfg.weights.conv_w = st.aux->layers[i].gdn_conv_w_off;
        }

        auto emit_moe_body = [&](MultiCoreCmdBuffer& cmd, uint16_t& msg) {
            if (!rg.layers[i].is_moe) {
                tcfg.ffn_starts_with_res_norm = false;
                tcfg.skip_end_residual = (r > 0u);
                emit_transformer_ffn_4core(cmd, tcfg, msg);
                return;
            }
            auto rtk = make_router_topk(rg, *st.aux, i, pl.neuron_layout);
            rtk.M = g.M;
            rtk.tag_scratch = kTagActNeuron;
            rtk.offset_router_scores = moe_base + pl.moe_scratch.total_bytes;
            rtk.offset_top_idx_eu = moe_base + pl.moe_scratch.packed_in;
            rtk.offset_top_w_eu = rtk.offset_router_scores + dp.score_bytes;
            rtk.emit_end_barrier = true;
            auto omc = make_gather_ffn(rg, i, st.layers_ptr->moe_w[i], pl.neuron_layout,
                                       pl.moe_scratch, rtk, dp.p2_tn, /*fuse_residual=*/(r == 0u));
            emit_moe_routed_rows(cmd, rtk, omc, msg);
        };

        if (ffn_only) {
            // Single launch per layer: Full Attn/GDN + ResNorm + RouterTopK + Sharded MoE FFN!
            MultiCoreCmdBuffer cmd(st.rt->topology());
            uint16_t msg = 0x18;
            emit_transformer_attn_and_resnorm_4core(cmd, tcfg, msg);
            emit_moe_body(cmd, msg);
            cmd.finalize();
            slab_builder.add(std::move(cmd), pl.attn_cmds, i);
        } else {
            // Launch 1: Sharded Attn/GDN -> proj_tmp
            tcfg.skip_post_attn_res_norm = true;
            MultiCoreCmdBuffer acmd(st.rt->topology());
            uint16_t msg = 0x18;
            emit_transformer_attn_and_resnorm_4core(acmd, tcfg, msg);
            acmd.finalize();
            slab_builder.add(std::move(acmd), pl.attn_cmds, i);

            // Launch 2: Fused Post-Attn ResNorm + RouterTopK + Sharded MoE FFN -> hidden
            MultiCoreCmdBuffer mcmd(st.rt->topology());
            msg = 0x18;
            mcmd.emit_all_cores_barrier(msg++);
            ResidualRmsNormConfig rrn;
            rrn.M = g.M;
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
            emit_residual_rmsnorm_4core(mcmd, rrn);
            emit_moe_body(mcmd, msg);
            mcmd.finalize();
            slab_builder.add(std::move(mcmd), pl.moe_cmds, i);
        }
    }

    // Sharded OutputHead (V/N per rank)
    OutputHeadConfig hc = make_moe_head_cfg();
    MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc, st.rt->num_cores(), st.rt->core_start());
    slab_builder.add(std::move(hcmd), pl.head_cmd);
    slab_builder.finish();
}

void run_tp_moe_c2c_probe(TpMoeExecContext& exec,
                          const std::vector<TpMoeRankPlan>& plans,
                          uint32_t p2_tn) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    const auto& rank_g = exec.rank_g;
    auto& rs = exec.rs;
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;

    std::vector<IonBuffer> probe_logits(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) {
        const size_t lsz = ctx.multi_sub_ctxs[r]->logits_ion.size();
        if (lsz > 0) probe_logits[r] = rs[r].rt->alloc_ion(lsz);
    }
    auto bench_c2c = [&](auto build_fn, int reps) -> double {
        std::vector<detail::StaticProgram> progs(n_ranks);
        std::vector<PreparedLaunch> preps(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            MultiCoreCmdBuffer cmd(st.rt->topology());
            uint16_t m = 0x18;
            build_fn(r, cmd, m);
            cmd.finalize();
            progs[r] = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
            MultiFullnetRequest req;
            req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            req.inputs.push_back({st.aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
            if (st.batch.n_gdn_layers > 0) {
                req.inputs.push_back({st.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({st.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            }
            if (st.batch.kv_buf != nullptr) {
                const uint64_t rb = st.batch.kv_buf->base_addr;
                req.inputs.push_back({rb, make_tagged_addr(kTagKvKRead, 0), 0});
                req.inputs.push_back({rb, make_tagged_addr(kTagKvVRead, 0), 0});
                req.inputs.push_back({rb, make_tagged_addr(kTagKvKWrite, 0), 0});
                req.inputs.push_back({rb, make_tagged_addr(kTagKvVWrite, 0), 0});
            }
            if (probe_logits[r].valid()) {
                req.outputs.push_back({probe_logits[r].device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            }
            req.sccl = group.sccl_info(r);
            progs[r].fill_request(req);
            preps[r] = make_tp_prepared_launch(req);
        }
        for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->launch_async(preps[r]);
        for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->sync();
        double best_us = 1e18;
        for (int rep = 0; rep < reps; ++rep) {
            auto ts0 = std::chrono::steady_clock::now();
            for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->launch_async(preps[r]);
            for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->sync();
            double u = us_since(ts0);
            if (u < best_us) best_us = u;
        }
        return best_us;
    };
    const double noop_us = bench_c2c([](size_t, MultiCoreCmdBuffer& cmd, uint16_t& m) {
        cmd.emit_all_cores_barrier(m++);
    }, 20);
    auto pure = [&](double raw) { return std::max(0.0, raw - noop_us); };
    const double ar80_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
        uint32_t seq = 0;
        const uint64_t off = plans[r].neuron_layout.proj_tmp;
        for (int k = 0; k < 80; ++k) {
            emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                          group.c2c_status().topology_kind, kTagActNeuron,
                                          off, off, g.hidden_size, m, seq,
                                          /*skip_start_barrier=*/true);
        }
    }, 10));
    size_t gdn_i = n_layers, fa_i = n_layers, moe_i = n_layers;
    for (size_t i = 0; i < n_layers; ++i) {
        if (g.layers[i].is_gdn && gdn_i == n_layers) gdn_i = i;
        if (!g.layers[i].is_gdn && fa_i == n_layers) fa_i = i;
        if (g.layers[i].is_moe && moe_i == n_layers) moe_i = i;
    }
    auto make_tcfg = [&](size_t r, size_t li) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& rg = rank_g[r];
        auto& st = rs[r];
        const auto& pl = plans[r];
        MoeAttnCbParams cb;
        cb.fa_n_streams = 1u;
        cb.gdn_n_seqs = st.state.gdn_n_seqs;
        cb.gdn_conv_slot_stride = st.state.gdn_conv4_slot_bytes;
        cb.gdn_rec_slot_stride = st.state.gdn_rec_slot_bytes;
        TransformerLayerConfig tcfg;
        fill_moe_attn_layer_cfg(sc, rg, li, 1u, pl.kv_bucket, st.batch.max_seq,
                                st.layers_ptr->n_heads, st.layers_ptr->n_kv_heads, st.layers_ptr->head_dim,
                                st.layers_ptr->rotary_dim, pl.neuron_layout, pl.rope_layout,
                                st.wbuf, st.batch.kv_buf, st.batch.rec_buf,
                                *st.aux, (*st.gdn_conv4_layer_offs_ptr)[li], cb, tcfg);
        if (rg.layers[li].is_gdn) {
            tcfg.gdn_conv_w_tag = 13u;
            tcfg.weights.conv_w = st.aux->layers[li].gdn_conv_w_off;
        }
        tcfg.skip_post_attn_res_norm = true;
        return tcfg;
    };
    double gdn_full_us = 0.0, gdn_qkvz_us = 0.0, gdn_core_us = 0.0, gdn_out_us = 0.0;
    double fa_full_us = 0.0, fa_qkv_us = 0.0, fa_gqa_tp2_us = 0.0, fa_out_us = 0.0;
    double rtk_us = 0.0, moe_r_us = 0.0, moe_sh_us = 0.0, moe_joint_us = 0.0;
    double moe_p1_t_us = 0.0, moe_p2_t_us = 0.0, resn_us = 0.0, head_us = 0.0;
    if (gdn_i < n_layers) {
        gdn_full_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            auto tcfg = make_tcfg(r, gdn_i);
            emit_transformer_attn_and_resnorm_4core(cmd, tcfg, m);
        }, 10));
        gdn_qkvz_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            auto tcfg = make_tcfg(r, gdn_i);
            const auto& pl = plans[r];
            const uint32_t kd = tcfg.gdn_num_k_heads * tcfg.gdn_head_dim;
            const uint32_t vd = tcfg.gdn_num_v_heads * tcfg.gdn_head_dim;
            Dq2MultiMatMulConfig multi;
            multi.M = 1u; multi.K = rank_g[r].hidden_size;
            multi.tag_input = kTagActNeuron; multi.offset_input = pl.neuron_layout.norm;
            multi.emit_barriers = false;
            multi.projs = {
                {2u * kd + vd, tcfg.quant.group_size, tcfg.quant.qkv_bits, false,
                 kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                 pl.neuron_layout.gdn_qkv, tcfg.weights.qkv_q, tcfg.weights.qkv_w, kSlotGdnQkvProj,
                 false, 9, 0, 0, 0, tcfg.quant.qkv_sym_zp},
                {vd, tcfg.quant.group_size, tcfg.quant.z_bits, false,
                 kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                 pl.neuron_layout.gdn_z, tcfg.weights.z_q, tcfg.weights.z_w, kSlotGdnZProj,
                 false, 9, 0, 0, 0, tcfg.quant.z_sym_zp},
            };
            emit_dq2_multi_matmul_4core(cmd, multi);
            cmd.emit_all_cores_barrier(m++);
        }, 10));
        gdn_out_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            auto tcfg = make_tcfg(r, gdn_i);
            const auto& pl = plans[r];
            Dq2MatMulConfig mm;
            mm.M = 1u; mm.K = tcfg.gdn_num_v_heads * tcfg.gdn_head_dim; mm.N = rank_g[r].hidden_size;
            mm.group_size = tcfg.quant.group_size; mm.weight_bits = tcfg.quant.ssm_out_bits;
            mm.sym_zp_bf16 = tcfg.quant.ssm_out_sym_zp;
            mm.tag_input = kTagActNeuron; mm.offset_input = pl.neuron_layout.attn_out;
            mm.tag_output = kTagActNeuron; mm.offset_output = pl.neuron_layout.proj_tmp;
            mm.tag_weight = kTagLayerWeights; mm.offset_weight = tcfg.weights.ssm_out_w;
            mm.tag_scale_zp = kTagLayerWeights; mm.offset_scale_zp = tcfg.weights.ssm_out_q;
            mm.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(m++);
        }, 10));
        gdn_core_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            auto tcfg = make_tcfg(r, gdn_i);
            const auto& pl = plans[r];
            GdnCoreConfig gdn;
            gdn.M = 1u; gdn.num_k_heads = tcfg.gdn_num_k_heads; gdn.num_v_heads = tcfg.gdn_num_v_heads;
            gdn.head_dim = tcfg.gdn_head_dim; gdn.conv_kernel = tcfg.gdn_conv_kernel; gdn.rms_eps = tcfg.rms_eps;
            gdn.tag_act = kTagActNeuron;
            gdn.offset_qkv = pl.neuron_layout.gdn_qkv; gdn.offset_z = pl.neuron_layout.gdn_z;
            gdn.offset_alpha = pl.neuron_layout.gdn_alpha; gdn.offset_beta = pl.neuron_layout.gdn_beta;
            gdn.offset_conv_buf = pl.neuron_layout.gdn_conv_buf; gdn.offset_qkv_act = pl.neuron_layout.gdn_qkv_act;
            gdn.offset_gb_buf = pl.neuron_layout.gdn_gb_buf; gdn.offset_o_buf = pl.neuron_layout.gdn_o_buf;
            gdn.offset_out = pl.neuron_layout.attn_out;
            gdn.tag_weights = kTagLayerWeights; gdn.tag_conv_w = tcfg.gdn_conv_w_tag;
            gdn.offset_conv_w = tcfg.weights.conv_w; gdn.offset_neg_a = tcfg.weights.neg_a;
            gdn.offset_dt_bias = tcfg.weights.dt_bias; gdn.offset_ssm_norm = tcfg.weights.ssm_norm_w;
            gdn.tag_conv_state = kTagGdnConvState; gdn.tag_rec_state = kTagGdnRecState;
            gdn.offset_conv_state = tcfg.gdn_conv_layer_offset; gdn.offset_rec_state = tcfg.gdn_rec_layer_offset;
            gdn.offset_wy_const = pl.neuron_layout.gdn_wy_const;
            gdn.n_seqs = tcfg.gdn_n_seqs;
            gdn.conv_state_slot_stride = tcfg.gdn_conv_slot_stride;
            gdn.rec_state_slot_stride = tcfg.gdn_rec_slot_stride;
            gdn.rec_state_bf16 = tcfg.gdn_rec_state_bf16;
            gdn.emit_end_barrier = true; gdn.barrier_msg_id = m++;
            emit_gdn_core_4core(cmd, gdn);
        }, 10));
    }
    if (fa_i < n_layers) {
        fa_full_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            auto tcfg = make_tcfg(r, fa_i);
            emit_transformer_attn_and_resnorm_4core(cmd, tcfg, m);
        }, 10));
        fa_qkv_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            auto tcfg = make_tcfg(r, fa_i);
            const auto& pl = plans[r];
            const uint32_t qd = tcfg.n_heads * tcfg.head_dim;
            const uint32_t qpd = tcfg.attn_output_gate ? (qd * 2u) : qd;
            const uint32_t kvd = tcfg.n_kv_heads * tcfg.head_dim;
            Dq2MultiMatMulConfig multi;
            multi.M = 1u; multi.K = rank_g[r].hidden_size;
            multi.tag_input = kTagActNeuron; multi.offset_input = pl.neuron_layout.norm;
            multi.emit_barriers = false;
            multi.projs = {
                {qpd, tcfg.quant.group_size, tcfg.quant.q_bits, false,
                 kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                 pl.neuron_layout.q, tcfg.weights.q_q, tcfg.weights.q_w, kSlotQProj,
                 false, 9, 0, 0, 0, tcfg.quant.q_sym_zp},
                {kvd, tcfg.quant.group_size, tcfg.quant.k_bits, false,
                 kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                 pl.neuron_layout.k, tcfg.weights.k_q, tcfg.weights.k_w, kSlotKProj,
                 false, 9, 0, 0, 0, tcfg.quant.k_sym_zp},
                {kvd, tcfg.quant.group_size, tcfg.quant.v_bits, false,
                 kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                 pl.neuron_layout.v, tcfg.weights.v_q, tcfg.weights.v_w, kSlotVProj,
                 false, 9, 0, 0, 0, tcfg.quant.v_sym_zp},
            };
            emit_dq2_multi_matmul_4core(cmd, multi);
            cmd.emit_all_cores_barrier(m++);
        }, 10));
        fa_out_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            auto tcfg = make_tcfg(r, fa_i);
            const auto& pl = plans[r];
            Dq2MatMulConfig mm;
            mm.M = 1u; mm.K = tcfg.n_heads * tcfg.head_dim; mm.N = rank_g[r].hidden_size;
            mm.group_size = tcfg.quant.group_size; mm.weight_bits = tcfg.quant.o_bits;
            mm.sym_zp_bf16 = tcfg.quant.o_sym_zp;
            mm.tag_input = kTagActNeuron; mm.offset_input = pl.neuron_layout.attn_out;
            mm.tag_output = kTagActNeuron; mm.offset_output = pl.neuron_layout.proj_tmp;
            mm.tag_weight = kTagLayerWeights; mm.offset_weight = tcfg.weights.o_w;
            mm.tag_scale_zp = kTagLayerWeights; mm.offset_scale_zp = tcfg.weights.o_q;
            mm.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(m++);
        }, 10));
        fa_gqa_tp2_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            auto tcfg = make_tcfg(r, fa_i);
            const auto& pl = plans[r];
            GqaAttentionConfig ac;
            ac.M = 1u; ac.kv_bucket = pl.kv_bucket; ac.max_seq = rs[r].batch.max_seq;
            ac.n_heads = tcfg.n_heads; ac.n_kv_heads = tcfg.n_kv_heads;
            ac.head_dim = tcfg.head_dim; ac.rotary_dim = tcfg.rotary_dim;
            ac.has_qk_norm = tcfg.has_qk_norm; ac.attn_output_gate = tcfg.attn_output_gate;
            ac.rms_eps = tcfg.rms_eps;
            ac.tag_q = kTagActNeuron; ac.offset_q = pl.neuron_layout.q;
            ac.tag_k = kTagActNeuron; ac.offset_k = pl.neuron_layout.k;
            ac.tag_v = kTagActNeuron; ac.offset_v = pl.neuron_layout.v;
            ac.tag_out = kTagActNeuron; ac.offset_out = pl.neuron_layout.attn_out;
            ac.tag_qk_norm_w = kTagLayerWeights;
            ac.offset_q_norm_w = tcfg.weights.q_norm_w; ac.offset_k_norm_w = tcfg.weights.k_norm_w;
            ac.tag_rope_mask = kTagRopeMask;
            ac.offset_rope_cos = pl.rope_layout.cos_off; ac.offset_rope_sin = pl.rope_layout.sin_off;
            ac.offset_attn_mask = pl.rope_layout.mask_off;
            ac.tag_kv_k_read = kTagKvKRead; ac.tag_kv_v_read = kTagKvVRead;
            ac.tag_kv_k_write = kTagKvKWrite; ac.tag_kv_v_write = kTagKvVWrite;
            ac.offset_kv_k_read = tcfg.kv_k_layer_offset; ac.offset_kv_v_read = tcfg.kv_v_layer_offset;
            ac.offset_kv_k_write = tcfg.kv_k_layer_offset; ac.offset_kv_v_write = tcfg.kv_v_layer_offset;
            ac.offset_splitk_scratch = pl.neuron_layout.fa_splitk;
            ac.kv_ready_msg_id = m++;
            ac.splitk_ready_msg_id = m++;
            ac.emit_end_barrier = true; ac.barrier_msg_id = m++;
            emit_gqa_attention_4core(cmd, ac);
        }, 10));
    }
    if (moe_i < n_layers) {
        resn_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            const auto& pl = plans[r];
            ResidualRmsNormConfig rrn;
            rrn.M = 1u; rrn.hidden = rank_g[r].hidden_size; rrn.eps = rank_g[r].layers[moe_i].ffn_norm_eps;
            rrn.tag_a = kTagActNeuron; rrn.tag_b = kTagActNeuron;
            rrn.tag_weight = kTagLayerWeights;
            rrn.tag_hidden_out = kTagActNeuron; rrn.tag_norm_out = kTagActNeuron;
            rrn.offset_a = pl.neuron_layout.hidden; rrn.offset_b = pl.neuron_layout.proj_tmp;
            rrn.offset_weight = rs[r].wbuf->offset_of(rank_g[r].layers[moe_i].ffn_norm_w);
            rrn.offset_hidden_out = pl.neuron_layout.hidden; rrn.offset_norm_out = pl.neuron_layout.norm;
            rrn.emit_end_barrier = true; rrn.barrier_msg_id = m++;
            emit_residual_rmsnorm_4core(cmd, rrn);
        }, 15));
        rtk_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            const auto& pl = plans[r];
            const uint64_t moe_base = pl.neuron_layout.total_bytes;
            auto rtk = make_router_topk(rank_g[r], *rs[r].aux, moe_i, pl.neuron_layout);
            rtk.M = 1u; rtk.tag_scratch = kTagActNeuron;
            rtk.offset_router_scores = moe_base + pl.moe_scratch.total_bytes;
            rtk.offset_top_idx_eu = moe_base + pl.moe_scratch.packed_in;
            rtk.offset_top_w_eu = rtk.offset_router_scores + pl.score_bytes;
            rtk.emit_end_barrier = true;
            emit_moe_router_topk_4core(cmd, rtk, m);
        }, 10));
        const double moe_full_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            const auto& pl = plans[r];
            const uint64_t moe_base = pl.neuron_layout.total_bytes;
            auto rtk = make_router_topk(rank_g[r], *rs[r].aux, moe_i, pl.neuron_layout);
            rtk.offset_router_scores = moe_base + pl.moe_scratch.total_bytes;
            rtk.offset_top_idx_eu = moe_base + pl.moe_scratch.packed_in;
            rtk.offset_top_w_eu = rtk.offset_router_scores + pl.score_bytes;
            auto omc = make_gather_ffn(rank_g[r], moe_i, rs[r].layers_ptr->moe_w[moe_i],
                                       pl.neuron_layout, pl.moe_scratch, rtk, p2_tn, r == 0u);
            emit_moe_ffn_decode_onchip_4core(cmd, omc, m);
        }, 10));
        moe_r_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            const auto& pl = plans[r];
            const uint64_t moe_base = pl.neuron_layout.total_bytes;
            auto rtk = make_router_topk(rank_g[r], *rs[r].aux, moe_i, pl.neuron_layout);
            rtk.offset_router_scores = moe_base + pl.moe_scratch.total_bytes;
            rtk.offset_top_idx_eu = moe_base + pl.moe_scratch.packed_in;
            rtk.offset_top_w_eu = rtk.offset_router_scores + pl.score_bytes;
            auto omc = make_gather_ffn(rank_g[r], moe_i, rs[r].layers_ptr->moe_w[moe_i],
                                       pl.neuron_layout, pl.moe_scratch, rtk, p2_tn, r == 0u);
            omc.has_shared_expert = false;
            omc.has_shared_gate = false;
            emit_moe_ffn_decode_onchip_4core(cmd, omc, m);
        }, 10));
        moe_sh_us = std::max(0.0, moe_full_us - moe_r_us);
        moe_joint_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            const auto& pl = plans[r];
            const uint64_t moe_base = pl.neuron_layout.total_bytes;
            auto rtk = make_router_topk(rank_g[r], *rs[r].aux, moe_i, pl.neuron_layout);
            rtk.M = 1u; rtk.tag_scratch = kTagActNeuron;
            rtk.offset_router_scores = moe_base + pl.moe_scratch.total_bytes;
            rtk.offset_top_idx_eu = moe_base + pl.moe_scratch.packed_in;
            rtk.offset_top_w_eu = rtk.offset_router_scores + pl.score_bytes;
            rtk.emit_end_barrier = true;
            auto omc = make_gather_ffn(rank_g[r], moe_i, rs[r].layers_ptr->moe_w[moe_i],
                                       pl.neuron_layout, pl.moe_scratch, rtk, p2_tn, r == 0u);
            emit_moe_routed_rows(cmd, rtk, omc, m);
        }, 10));
        moe_p1_t_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            const auto& pl = plans[r];
            const auto& mw = rs[r].layers_ptr->moe_w[moe_i];
            const uint32_t k_exp = rank_g[r].layers[moe_i].moe.top_k;
            const uint32_t e_ffn = rank_g[r].layers[moe_i].moe.ffn_exp_size;
            const uint64_t moe_base = pl.neuron_layout.total_bytes;
            for (uint32_t s = 0; s < k_exp; ++s) {
                Dq2FusedSwiGluConfig fsg;
                fsg.M = 1u; fsg.K = rank_g[r].hidden_size; fsg.N = e_ffn;
                fsg.group_size = mw.group_size; fsg.gate_bits = mw.gate_bits; fsg.up_bits = mw.up_bits;
                fsg.gate_sym_zp_bf16 = mw.gate_sym_zp; fsg.up_sym_zp_bf16 = mw.up_sym_zp;
                fsg.tag_input = kTagActNeuron; fsg.offset_input = pl.neuron_layout.norm;
                fsg.tag_output = kTagActNeuron; fsg.offset_output = moe_base + pl.moe_scratch.packed_swiglu + s * e_ffn * 2ULL;
                fsg.tag_weight = kTagLayerWeights; fsg.tag_scale_zp = kTagLayerWeights;
                fsg.offset_gate_w = mw.gate_sliced.w0_base; fsg.offset_gate_q = mw.gate_sliced.q_base;
                fsg.offset_up_w = mw.up_sliced.w0_base; fsg.offset_up_q = mw.up_sliced.q_base;
                fsg.weight_per_core_sliced = mw.gate_sliced.lane_major || mw.up_sliced.lane_major;
                fsg.gate_w_core_stride = mw.gate_sliced.w0_slice_stride;
                fsg.gate_q_core_stride = mw.gate_sliced.q_slice_stride;
                fsg.up_w_core_stride = mw.up_sliced.w0_slice_stride;
                fsg.up_q_core_stride = mw.up_sliced.q_slice_stride;
                fsg.gate_lane_major_slice_n = mw.gate_sliced.lane_major ? mw.gate_sliced.slice_n : 0u;
                fsg.up_lane_major_slice_n = mw.up_sliced.lane_major ? mw.up_sliced.slice_n : 0u;
                fsg.emit_barriers = false;
                emit_dq2_fused_swiglu_4core(cmd, fsg);
            }
            cmd.emit_all_cores_barrier(m++);
        }, 10));
        moe_p2_t_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
            const auto& pl = plans[r];
            const auto& mw = rs[r].layers_ptr->moe_w[moe_i];
            const uint32_t k_exp = rank_g[r].layers[moe_i].moe.top_k;
            const uint32_t e_ffn = rank_g[r].layers[moe_i].moe.ffn_exp_size;
            const uint64_t moe_base = pl.neuron_layout.total_bytes;
            for (uint32_t s = 0; s < k_exp; ++s) {
                Dq2MatMulConfig mm;
                mm.M = 1u; mm.K = e_ffn; mm.N = rank_g[r].hidden_size;
                mm.group_size = mw.group_size; mm.weight_bits = mw.down_bits; mm.sym_zp_bf16 = mw.down_sym_zp;
                mm.tag_input = kTagActNeuron; mm.offset_input = moe_base + pl.moe_scratch.packed_swiglu + s * e_ffn * 2ULL;
                mm.tag_output = kTagActNeuron; mm.offset_output = pl.neuron_layout.proj_tmp;
                mm.tag_weight = kTagLayerWeights; mm.offset_weight = mw.down_sliced.w0_base;
                mm.tag_scale_zp = kTagLayerWeights; mm.offset_scale_zp = mw.down_sliced.q_base;
                mm.weight_per_core_sliced = mw.down_sliced.lane_major;
                mm.weight_core_stride = mw.down_sliced.w0_slice_stride;
                mm.scale_core_stride = mw.down_sliced.q_slice_stride;
                mm.weight_lane_major_slice_n = mw.down_sliced.lane_major ? mw.down_sliced.slice_n : 0u;
                mm.emit_barriers = false;
                emit_dq2_matmul_4core(cmd, mm);
            }
            cmd.emit_all_cores_barrier(m++);
        }, 10));
    }
    head_us = pure(bench_c2c([&](size_t r, MultiCoreCmdBuffer& cmd, uint16_t& m) {
        const auto& rg = rank_g[r];
        const auto& pl = plans[r];
        BufferContext* hb = nullptr; RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(rg.lm_head_w, hb, hmeta)) return;
        OutputHeadConfig hc;
        hc.M = 1u; hc.hidden_size = rg.hidden_size; hc.vocab_size = rg.vocab_size;
        hc.lm_head_bits = hmeta.weight_bits; hc.group_size = hmeta.group_size;
        hc.lm_head_sym_zp = hmeta.sym_zp_bf16; hc.rms_eps = rg.output_norm_eps;
        hc.has_output_bias = (rg.lm_head_b != nullptr);
        hc.tag_input = kTagActNeuron; hc.offset_input = pl.neuron_layout.hidden;
        hc.tag_norm_tmp = kTagActNeuron; hc.offset_norm_tmp = pl.neuron_layout.norm;
        hc.tag_head_weights = kTagLayerWeights;
        hc.offset_output_norm_w = rs[r].wbuf->offset_of(rg.output_norm_w);
        hc.offset_lm_head_w = hmeta.w_offset; hc.offset_lm_head_q = hmeta.q_offset;
        if (rg.lm_head_b) hc.offset_output_b = rs[r].wbuf->offset_of(rg.lm_head_b);
        hc.tag_logits = kTagLogitsOut; hc.offset_logits = 0;
        emit_output_head_4core(cmd, hc, m);
    }, 8));
    const size_t n_gdn = rs[0].batch.n_gdn_layers;
    const size_t n_fa = n_layers - n_gdn;
    const double sum_ms = (noop_us + ar80_us + head_us +
                           n_gdn * gdn_full_us + n_fa * fa_full_us +
                           n_layers * (resn_us + rtk_us + moe_r_us + moe_sh_us)) / 1000.0;
    std::fprintf(stderr,
                 "[cv84x6-tp-c2c-probe] kv_bkt=%u p2tn=%u | noop=%.1fus | 80xC2C_AR=%.1fus(%.2f/AR) | "
                 "gdn=%.1fus(qkvz=%.1f core=%.1f out=%.1f x%zu=%.2fms) | "
                 "fa=%.1fus(qkv=%.1f gqa=%.1f out=%.1f x%zu=%.2fms) | "
                 "resn=%.1fus rtk=%.1fus moe_r=%.1fus shexp=%.1fus joint=%.1fus(p1t=%.1f p2t=%.1f x%zu=%.2fms) | "
                 "head=%.1fus | sum=%.2fms\n",
                 plans[0].kv_bucket, p2_tn, noop_us, ar80_us, ar80_us / 80.0,
                 gdn_full_us, gdn_qkvz_us, gdn_core_us, gdn_out_us, n_gdn, gdn_full_us * n_gdn / 1000.0,
                 fa_full_us, fa_qkv_us, fa_gqa_tp2_us, fa_out_us, n_fa, fa_full_us * n_fa / 1000.0,
                 resn_us, rtk_us, moe_r_us, moe_sh_us, moe_joint_us, moe_p1_t_us, moe_p2_t_us, n_layers,
                 (resn_us + moe_joint_us) * n_layers / 1000.0,
                 head_us, sum_ms);
}

// ============================================================================
// MoE TP Path A: On-Chip Gather Decode (M = 1..4) — 1 or 2 launches/layer
// ============================================================================

ggml_status execute_tp_moe_decode(TpMoeExecContext& exec) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    const auto& rank_g = exec.rank_g;
    auto& cache = exec.cache;
    auto& rs = exec.rs;
    auto& sc0 = *ctx.multi_sub_ctxs[0];
    const auto& b0 = rs[0].batch;
    const auto& l0 = *rs[0].layers_ptr;
    const size_t n_ranks = exec.n_ranks;
    const size_t n_layers = exec.n_layers;
    const bool ffn_only = exec.ffn_only;
    const bool prof = exec.prof;
    const bool prof2 = exec.prof2;

    std::vector<uint32_t> all_toks(g.M);
    for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
    auto compact = compact_decode_rows(sc0, g.M, b0.n_kv_streams, b0.max_seq, b0.mask_cols,
                                       b0.has_kv_rows, b0.kv_rows_slices, b0.shifted);
    if (b0.shifted) b0.kv_buf->order_rows(compact);
    const uint32_t need = compact.longest ? compact.longest : b0.last_active_kv(all_toks) + 1u;

    TpMoeDecodeParams dp;
    dp.kv_bucket = choose_kv_bucket(need, b0.max_seq);
    dp.compact_rows = compact.rows;
    dp.per_stream_read = (g.M > 1u && b0.n_kv_streams > 1u);
    dp.per_token_write = (g.M > 1u);
    dp.p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));
    dp.score_bytes = align_up_sz(g.M * l0.max_experts * sizeof(float), 64u);
    dp.guard_stride = dp.score_bytes + align_up_sz(g.M * l0.max_top_k * kEuBytes, 64u);
    const bool all_layers_moe = std::all_of(g.layers.begin(), g.layers.end(),
                                            [](const auto& l) { return l.is_moe; });
    dp.use_c2c = group.c2c_allreduce_ready() && all_layers_moe;
    dp.want_c2c_bcast = dp.use_c2c && (n_ranks == 2u || n_ranks == 4u) && !env_flag("CV84X6_NO_C2C_BCAST");
    dp.want_sharded_router = dp.use_c2c && (n_ranks == 2u || n_ranks == 4u) && g.M == 1u &&
                             !env_flag("CV84X6_NO_SHARDED_ROUTER");

    const uint64_t plan_key = g.structural_hash ^
                              (static_cast<uint64_t>(dp.kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                              (static_cast<uint64_t>(g.M) << 32) ^
                              (static_cast<uint64_t>(dp.per_stream_read ? 1u : 0u) << 38) ^
                              (static_cast<uint64_t>(dp.p2_tn) << 44) ^
                              (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 50) ^
                              (static_cast<uint64_t>(dp.use_c2c ? 1u : 0u) << 51) ^
                              (static_cast<uint64_t>(dp.want_c2c_bcast ? 1u : 0u) << 52) ^
                              (static_cast<uint64_t>(dp.want_sharded_router ? 1u : 0u) << 53) ^
                              (static_cast<uint64_t>(compact.rows != 0) << 60) ^
                              0x54504D47ULL;

    auto* plans = cache.moe_plans.get_or_build(plan_key, ctx.stats, n_ranks, [&](auto& built) {
        group.parallel_run([&](size_t r) {
            build_tp_moe_decode_rank_plan(exec, dp, r, built[r]);
        });
    });

    // Upload hidden & RoPE/mask and prepare/patch PreparedLaunches on all ranks.
    // For M == 1 decode, dequantize the single token ONCE and run inline across ranks
    // to avoid worker-thread condvar wakeups (~180us) for ~4 KiB of host staging!
    auto tw_rm0 = prof2 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    bool m1_embd_staged = false;
    if (g.M == 1u && b0.input.use_fused_get_rows) {
        sc0.host_bf16_in.resize(g.hidden_size);
        dequant_embd_rows_to_bf16(g.tok_embd_weight, b0.input.embd_gt, b0.input.tok_ids_ptr,
                                  1u, g.hidden_size, g.tok_embd_scale, sc0.host_bf16_in.data());
        m1_embd_staged = true;
    }
    const bool m1_simple0 = g.M == 1u && !compact.rows && b0.kv_buf != nullptr &&
                            b0.n_kv_streams == 1u &&
                            b0.mask().simple_decode(static_cast<uint32_t>(sc0.host_kidxs_buf[0] % b0.max_seq),
                                                    sc0.host_pos_buf[0]);
    auto stage_rank = [&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        auto& pl = (*plans)[r];
        auto& st = rs[r];
        const size_t need_neu = static_cast<size_t>(pl.neuron_layout.total_bytes + pl.moe_scratch.total_bytes +
                                                    pl.guard_stride);
        sc.ensure_ion(sc.neuron_ion, need_neu);
        sc.ensure_ion(sc.rope_mask_ion, pl.rope_layout.total_bytes);
        sc.ensure_ion(sc.logits_ion, static_cast<size_t>(g.M) * pl.vocab_rank * sizeof(uint16_t));
        const bool skip_host_inputs = pl.c2c_bcast_inputs && (r > 0u);
        if (!skip_host_inputs) {
            if (m1_embd_staged) {
                const size_t bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
                uint8_t* mapped = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.neuron_ion.map()) : nullptr;
                if (mapped) {
                    std::memcpy(mapped + pl.neuron_layout.hidden, sc0.host_bf16_in.data(), bytes);
                    sc.neuron_ion.flush(pl.neuron_layout.hidden, bytes);
                } else {
                    sc.neuron_ion.upload(sc0.host_bf16_in.data(), bytes, pl.neuron_layout.hidden);
                }
            } else {
                write_tp_moe_hidden_to_rank(exec, r, pl.neuron_layout, all_toks, true, 0);
            }

            const uint64_t kv_epoch = st.batch.kv_buf
                                          ? st.batch.kv_buf->clear_epoch.load(std::memory_order_relaxed)
                                          : 0ULL;
            const uint32_t k0 = st.batch.kv_buf
                                    ? static_cast<uint32_t>(sc.host_kidxs_buf[0] % st.batch.max_seq)
                                    : 0u;
            const bool simple_m1 = m1_simple0;
            uint8_t* mapped_rm = sc.opt_mmap_ion ? static_cast<uint8_t*>(sc.rope_mask_ion.map()) : nullptr;
            if (mapped_rm && simple_m1) {
                auto* cos_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.cos_off);
                auto* sin_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.sin_off);
                auto* mask_p = reinterpret_cast<float*>(mapped_rm + pl.rope_layout.mask_off);
                compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, sc.host_pos_buf.data(), 1u, cos_p, sin_p);
                const bool can_incr = sc.opt_incr_rope &&
                                      sc.last_mask_ion_addr == sc.rope_mask_ion.device_addr() &&
                                      sc.last_mask_kv_epoch == kv_epoch &&
                                      sc.last_mask_kv_bucket == dp.kv_bucket &&
                                      k0 == sc.last_mask_pos + 1u && k0 < dp.kv_bucket;
                if (can_incr) {
                    mask_p[k0] = 0.0f;
                    flush_incr_rope_mask(sc.rope_mask_ion, pl.rope_layout, st.batch.half_R, k0);
                } else {
                    for (uint32_t k = 0; k < dp.kv_bucket; ++k) mask_p[k] = (k <= k0) ? 0.0f : -1e9f;
                    sc.rope_mask_ion.flush(0, pl.rope_layout.total_bytes);
                }
                sc.last_mask_ion_addr = sc.rope_mask_ion.device_addr();
                sc.last_mask_kv_epoch = kv_epoch;
                sc.last_mask_kv_bucket = dp.kv_bucket;
                sc.last_mask_pos = k0;
            } else if (!mapped_rm && simple_m1) {
                const bool can_incr = sc.opt_incr_rope &&
                                      sc.last_mask_ion_addr == sc.rope_mask_ion.device_addr() &&
                                      sc.last_mask_kv_epoch == kv_epoch &&
                                      sc.last_mask_kv_bucket == dp.kv_bucket &&
                                      k0 == sc.last_mask_pos + 1u && k0 < dp.kv_bucket &&
                                      sc.host_rope_buf.size() >= pl.rope_layout.total_bytes;
                if (!can_incr) sc.host_rope_buf.assign(pl.rope_layout.total_bytes, 0);
                auto* cos_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.cos_off);
                auto* sin_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.sin_off);
                auto* mask_p = reinterpret_cast<float*>(sc.host_rope_buf.data() + pl.rope_layout.mask_off);
                compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, sc.host_pos_buf.data(), 1u, cos_p, sin_p);
                if (can_incr) {
                    mask_p[k0] = 0.0f;
                    // On PCIe EP (non-mmap), a single contiguous DMA for rope_mask (<= 64 KiB)
                    // avoids 2 separate PCIe ioctl round-trips (~60us saved per token!).
                    if (pl.rope_layout.total_bytes <= 65536u) {
                        sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.rope_layout.total_bytes, 0);
                    } else {
                        const size_t cs_lo = std::min<size_t>(pl.rope_layout.cos_off, pl.rope_layout.sin_off);
                        const size_t cs_hi = std::max<size_t>(pl.rope_layout.cos_off, pl.rope_layout.sin_off) +
                                             static_cast<size_t>(st.batch.half_R) * sizeof(float);
                        sc.rope_mask_ion.upload(sc.host_rope_buf.data() + cs_lo, cs_hi - cs_lo, cs_lo);
                        const size_t m_off = static_cast<size_t>(pl.rope_layout.mask_off) +
                                             static_cast<size_t>(k0) * sizeof(float);
                        sc.rope_mask_ion.upload(sc.host_rope_buf.data() + m_off, sizeof(float), m_off);
                    }
                } else {
                    for (uint32_t k = 0; k < dp.kv_bucket; ++k) mask_p[k] = (k <= k0) ? 0.0f : -1e9f;
                    sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.rope_layout.total_bytes, 0);
                }
                sc.last_mask_ion_addr = sc.rope_mask_ion.device_addr();
                sc.last_mask_kv_epoch = kv_epoch;
                sc.last_mask_kv_bucket = dp.kv_bucket;
                sc.last_mask_pos = k0;
            } else {
                sc.last_mask_kv_bucket = 0;
                auto fill_rm = [&](uint8_t* base) {
                    auto* cos_p = reinterpret_cast<float*>(base + pl.rope_layout.cos_off);
                    auto* sin_p = reinterpret_cast<float*>(base + pl.rope_layout.sin_off);
                    auto* mask_p = reinterpret_cast<float*>(base + pl.rope_layout.mask_off);
                    compute_ggml_rope_cos_sin_fast(sc.llm_rope_table, sc.host_pos_buf.data(), g.M, cos_p, sin_p);
                    if (compact.rows) {
                        compact.fill(mask_p, dp.kv_bucket,
                                     reinterpret_cast<uint32_t*>(base + pl.rope_layout.kv_rows_off));
                    } else {
                        st.batch.fill_mask(all_toks, dp.kv_bucket, mask_p);
                    }
                };
                if (mapped_rm) {
                    fill_rm(mapped_rm);
                    sc.rope_mask_ion.flush(0, pl.rope_layout.total_bytes);
                } else {
                    sc.host_rope_buf.assign(pl.rope_layout.total_bytes, 0);
                    fill_rm(sc.host_rope_buf.data());
                    sc.rope_mask_ion.upload(sc.host_rope_buf.data(), pl.rope_layout.total_bytes, 0);
                }
            }
        } // !skip_host_inputs

        uint64_t kv_r_addrs[GqaAttentionConfig::kMaxTagStreams] = {};
        uint64_t kv_w_addrs[GqaAttentionConfig::kMaxTagStreams] = {};
        const uint32_t n_kv_r = dp.per_stream_read ? g.M : 2u;
        const uint32_t n_kv_w = dp.per_token_write ? g.M : 2u;
        if (st.batch.kv_buf) {
            if (dp.per_stream_read) {
                for (uint32_t s = 0; s < g.M; ++s) {
                    const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[s] / st.batch.max_seq);
                    kv_r_addrs[s] = st.batch.kv_buf->base_addr +
                                    static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes;
                }
            } else {
                kv_r_addrs[0] = st.batch.kv_buf->base_addr;
                kv_r_addrs[1] = st.batch.kv_buf->base_addr;
            }
            if (dp.per_token_write) {
                for (uint32_t s = 0; s < g.M; ++s) {
                    const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[s] / st.batch.max_seq);
                    const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[s] % st.batch.max_seq);
                    kv_w_addrs[s] = st.batch.kv_buf->base_addr +
                                    static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes +
                                    static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL;
                }
            } else {
                const uint32_t strm = static_cast<uint32_t>(sc.host_kidxs_buf[0] / st.batch.max_seq);
                const uint32_t lc = static_cast<uint32_t>(sc.host_kidxs_buf[0] % st.batch.max_seq);
                const uint64_t wa = st.batch.kv_buf->base_addr +
                                    static_cast<uint64_t>(strm) * st.batch.kv_stream_bytes +
                                    static_cast<uint64_t>(lc) * st.batch.first_fa->head_dim * 2ULL;
                kv_w_addrs[0] = wa;
                kv_w_addrs[1] = wa;
            }
        }

        const uint64_t ahash = sc.neuron_ion.device_addr() ^
                               (sc.rope_mask_ion.device_addr() * 0x9e3779b97f4a7c15ULL) ^
                               (st.wbuf->base_addr * 0xbf58476d1ce4e5b9ULL) ^
                               (st.aux->aux_ion.device_addr() * 0x94d049bb133111ebULL) ^
                               (st.gdn_conv4_run_base ^ st.gdn_rec_run_base) ^
                               (sc.logits_ion.device_addr() * 0x517cc1b727220a95ULL);

        if (pl.c2c_fused) {
            if (pl.prep_addrs_hash != ahash || pl.fused_prep.empty()) {
                pl.prep_addrs_hash = ahash;
                pl.fused_kv_r_idx = -1;
                pl.fused_kv_w_idx = -1;
                pl.n_kv_r_slots = n_kv_r;
                pl.n_kv_w_slots = n_kv_w;

                MultiFullnetRequest req;
                req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({st.aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
                if (st.batch.n_gdn_layers > 0) {
                    req.inputs.push_back({st.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({st.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                }
                if (st.batch.kv_buf != nullptr) {
                    pl.fused_kv_r_idx = static_cast<int32_t>(req.inputs.size());
                    if (dp.per_stream_read) {
                        for (uint32_t s = 0; s < g.M; ++s) {
                            req.inputs.push_back({kv_r_addrs[s], make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                        }
                    } else {
                        req.inputs.push_back({kv_r_addrs[0], make_tagged_addr(kTagKvKRead, 0), 0});
                        req.inputs.push_back({kv_r_addrs[1], make_tagged_addr(kTagKvVRead, 0), 0});
                    }
                    pl.fused_kv_w_idx = static_cast<int32_t>(req.inputs.size());
                    if (dp.per_token_write) {
                        for (uint32_t s = 0; s < g.M; ++s) {
                            req.inputs.push_back({kv_w_addrs[s], make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                        }
                    } else {
                        req.inputs.push_back({kv_w_addrs[0], make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({kv_w_addrs[1], make_tagged_addr(kTagKvVWrite, 0), 0});
                    }
                }
                req.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                req.sccl = group.sccl_info(r);
                pl.fused_cmd.fill_request(req);
                pl.fused_prep = make_tp_prepared_launch(req);
            } else {
                if (pl.fused_kv_r_idx >= 0) {
                    for (uint32_t s = 0; s < pl.n_kv_r_slots; ++s) {
                        pl.fused_prep.patch_input_addr(pl.fused_kv_r_idx + static_cast<int32_t>(s), kv_r_addrs[s]);
                    }
                }
                if (pl.fused_kv_w_idx >= 0) {
                    for (uint32_t s = 0; s < pl.n_kv_w_slots; ++s) {
                        pl.fused_prep.patch_input_addr(pl.fused_kv_w_idx + static_cast<int32_t>(s), kv_w_addrs[s]);
                    }
                }
            }
        } else if (pl.prep_addrs_hash != ahash || pl.attn_prep.size() != n_layers) {
            pl.prep_addrs_hash = ahash;
            pl.attn_prep.resize(n_layers);
            pl.attn_kv_r_idx.assign(n_layers, -1);
            pl.attn_kv_w_idx.assign(n_layers, -1);
            pl.n_kv_r_slots = n_kv_r;
            pl.n_kv_w_slots = n_kv_w;
            if (!ffn_only) pl.moe_prep.resize(n_layers);

            for (size_t i = 0; i < n_layers; ++i) {
                MultiFullnetRequest req;
                req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({st.aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
                if (rank_g[r].layers[i].is_gdn) {
                    req.inputs.push_back({st.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({st.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                } else {
                    pl.attn_kv_r_idx[i] = static_cast<int32_t>(req.inputs.size());
                    if (dp.per_stream_read) {
                        for (uint32_t s = 0; s < g.M; ++s) {
                            req.inputs.push_back({kv_r_addrs[s], make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                        }
                    } else {
                        req.inputs.push_back({kv_r_addrs[0], make_tagged_addr(kTagKvKRead, 0), 0});
                        req.inputs.push_back({kv_r_addrs[1], make_tagged_addr(kTagKvVRead, 0), 0});
                    }
                    pl.attn_kv_w_idx[i] = static_cast<int32_t>(req.inputs.size());
                    if (dp.per_token_write) {
                        for (uint32_t s = 0; s < g.M; ++s) {
                            req.inputs.push_back({kv_w_addrs[s], make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                        }
                    } else {
                        req.inputs.push_back({kv_w_addrs[0], make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({kv_w_addrs[1], make_tagged_addr(kTagKvVWrite, 0), 0});
                    }
                }
                pl.attn_cmds[i].fill_request(req);
                pl.attn_prep[i] = make_tp_prepared_launch(req);

                if (!ffn_only) {
                    MultiFullnetRequest mreq;
                    mreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    mreq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    mreq.inputs.push_back({st.aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
                    pl.moe_cmds[i].fill_request(mreq);
                    pl.moe_prep[i] = make_tp_prepared_launch(mreq);
                }
            }
            MultiFullnetRequest hreq;
            hreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            hreq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            hreq.outputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            pl.head_cmd.fill_request(hreq);
            pl.head_prep = make_tp_prepared_launch(hreq);
        } else {
            for (size_t i = 0; i < n_layers; ++i) {
                if (pl.attn_kv_r_idx[i] >= 0) {
                    for (uint32_t s = 0; s < pl.n_kv_r_slots; ++s) {
                        pl.attn_prep[i].patch_input_addr(pl.attn_kv_r_idx[i] + static_cast<int32_t>(s), kv_r_addrs[s]);
                    }
                }
                if (pl.attn_kv_w_idx[i] >= 0) {
                    for (uint32_t s = 0; s < pl.n_kv_w_slots; ++s) {
                        pl.attn_prep[i].patch_input_addr(pl.attn_kv_w_idx[i] + static_cast<int32_t>(s), kv_w_addrs[s]);
                    }
                }
            }
        }
    };
    if (g.M == 1u) {
        for (size_t r = 0; r < n_ranks; ++r) stage_rank(r);
    } else {
        group.parallel_run(stage_rank);
    }
    if (prof2 && g.M == 1u) cache.tp_write_rm_us += us_since(tw_rm0);
    if (prof) cache.prof.dec_prep_us += us_since(exec.tp_prep0);

    if ((*plans)[0].c2c_fused) {
        // Single-launch fused TP=2 MoE Gather Decode with hardware C2C AllReduce!
        auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->launch_async((*plans)[r].fused_prep);
            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
        }
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->sync();
        }
        if (prof) {
            cache.prof.dec_npu_attn_us += us_since(t0);
            t0 = std::chrono::steady_clock::now();
        }
        publish_tp_sharded_logits(ctx, group, g, g.M, (*plans)[0].vocab_rank, /*is_moe_head=*/true);
        if (prof) {
            cache.prof.dec_logits_us += us_since(t0);
            cache.prof.dec_calls++;
            cache.prof.dec_tokens += g.M;
        }
        if (prof2 && g.M == 1u && !cache.c2c_probed && cache.prof.dec_calls >= 5u) {
            cache.c2c_probed = true;
            run_tp_moe_c2c_probe(exec, *plans, dp.p2_tn);
        }
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    std::vector<IonBuffer*> ar_bufs(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) ar_bufs[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;
    const size_t proj_off = static_cast<size_t>((*plans)[0].neuron_layout.proj_tmp);
    const size_t hid_off = static_cast<size_t>((*plans)[0].neuron_layout.hidden);
    const size_t ar_elems = static_cast<size_t>(g.M) * g.hidden_size;

    for (size_t i = 0; i < n_layers; ++i) {
        auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->launch_async((*plans)[r].attn_prep[i]);
            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
        }
        for (size_t r = 0; r < n_ranks; ++r) {
            rs[r].rt->sync();
        }
        if (prof) {
            cache.prof.dec_npu_attn_us += us_since(t0);
            t0 = std::chrono::steady_clock::now();
        }

        if (ffn_only) {
            allreduce_same_off(ctx.multi_link, ar_bufs, hid_off, ar_elems);
            if (prof) cache.prof.dec_ar_ffn_us += us_since(t0);
        } else {
            allreduce_same_off(ctx.multi_link, ar_bufs, proj_off, ar_elems);
            if (prof) {
                cache.prof.dec_ar_attn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }

            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->launch_async((*plans)[r].moe_prep[i]);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->sync();
            }
            if (prof) {
                cache.prof.dec_npu_ffn_us += us_since(t0);
                t0 = std::chrono::steady_clock::now();
            }

            allreduce_same_off(ctx.multi_link, ar_bufs, hid_off, ar_elems);
            if (prof) cache.prof.dec_ar_ffn_us += us_since(t0);
        }
    }

    // Parallel Sharded OutputHead
    auto th0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (size_t r = 0; r < n_ranks; ++r) {
        rs[r].rt->launch_async((*plans)[r].head_prep);
        ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
    }
    for (size_t r = 0; r < n_ranks; ++r) {
        rs[r].rt->sync();
    }
    if (prof) {
        cache.prof.dec_npu_head_us += us_since(th0);
        th0 = std::chrono::steady_clock::now();
    }
    publish_tp_sharded_logits(ctx, group, g, g.M, (*plans)[0].vocab_rank, /*is_moe_head=*/true);
    if (prof) {
        cache.prof.dec_logits_us += us_since(th0);
        cache.prof.dec_calls++;
        cache.prof.dec_tokens += g.M;
    }
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace

// ============================================================================
// MoE TP=N Execution (Decode M=1..8 + Prefill M>8, Full-TP & FFN-only)
//   Rank 0 runs MoE FFN with fuse_residual_add = true  (hidden = x + moe_0)
//   Ranks 1..N-1 run with   fuse_residual_add = false (hidden = moe_r)
//   AllReduce_sum(hidden) produces x + sum_r(moe_r) — zero extra buffer!
// ============================================================================

ggml_status execute_tp_moe(BackendContext& ctx,
                           MultiDeviceGroup& group,
                           const MatchedLlmGraph& g,
                           const std::vector<MatchedLlmGraph>& rank_g,
                           bool ffn_only) {
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    auto& cache = ensure_tp_cache(ctx);
    const bool prof = cache.prof.enabled;
    const bool prof2 = (env_int("CV84X6_TP_PROFILE", 0) >= 2);
    const auto fn_t0 = env_flag("CV84X6_MOE_PROFILE") ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto tp_prep0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    TpMoeExecContext exec{ctx, group, g, rank_g, ffn_only, n_ranks, g.layers.size(),
                          cache, prof, prof2, false, fn_t0, tp_prep0, std::vector<TpMoeRankState>(n_ranks)};
    auto& rs = exec.rs;

    const bool cached_moe = cache.graph_cache.has_moe_resolved &&
                            cache.graph_cache.rank_moe_layers.size() == n_ranks &&
                            cache.graph_cache.rank_g.size() == n_ranks;
    const bool cached_rec_fast = cached_moe && cache.graph_cache.has_rec_fast &&
                                 cache.graph_cache.rank_gdn_conv4_base.size() == n_ranks;
    for (size_t r = 0; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& rg = rank_g[r];
        auto& st = rs[r];
        st.rt = sc.dev_ctx->ensure_runtime();
        if (!st.rt) continue;
        auto ts = prof2 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (cached_moe) {
            st.wbuf = cache.graph_cache.rank_wbuf[r];
            st.layers_ptr = &cache.graph_cache.rank_moe_layers[r];
            st.batch = cache.graph_cache.rank_moe_batch_tpl[r];
            // Rebind pointers into this rank's current rg
            for (const auto& l : rg.layers) {
                if (l.is_gdn) { st.batch.first_gdn = &l; break; }
            }
            for (const auto& l : rg.layers) {
                if (!l.is_gdn) { st.batch.first_fa = &l; break; }
            }
        } else {
            st.wbuf = find_buffer(rg.layers[0].attn_norm_w->buffer);
            if (!st.wbuf) continue;
            if (!st.layers_owned.resolve(sc, rg, st.wbuf, st.batch)) continue;
            st.layers_ptr = &st.layers_owned;
        }
        if (prof2 && g.M == 1u) { cache.tp_resolve_us += us_since(ts); ts = std::chrono::steady_clock::now(); }
        if (r == 0u || !cached_moe) {
            if (!st.batch.prepare_attention(sc, rg)) continue;
        } else {
            st.batch.mirror_attention_from(sc, *ctx.multi_sub_ctxs[0], rs[0].batch, rg);
        }
        if (prof2 && g.M == 1u) { cache.tp_batch_attn_us += us_since(ts); ts = std::chrono::steady_clock::now(); }
        st.aux = cached_moe ? cache.graph_cache.rank_aux[r] : &ensure_moe_aux_pack(st.wbuf, *st.rt, rg);
        if (prof2 && g.M == 1u) { cache.tp_aux_us += us_since(ts); ts = std::chrono::steady_clock::now(); }
        st.ok = true;
    }
    for (size_t r = 0; r < n_ranks; ++r) {
        if (!rs[r].ok) return GGML_STATUS_FAILED;
    }
    // Prepare recurrent state (and optional sync_recurrent_states clear) in parallel across ranks!
    auto prepare_rank_tail = [&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& rg = rank_g[r];
        auto& st = rs[r];
        auto ts = prof2 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const MatchedLlmLayer* fg = st.batch.first_gdn;
        const bool use_rec_fast =
            cached_rec_fast && fg && !fg->gdn_is_replay &&
            fg->gdn_rs_in_place && fg->gdn_rs_zero < 0 && !fg->gdn_s_copy &&
            fg->gdn_n_seqs == 1u && st.batch.rec_buf &&
            st.batch.rec_buf->gdn_conv4_shadow.valid() &&
            st.batch.rec_buf->gdn_conv4_shadow.device_addr() == cache.graph_cache.rank_gdn_conv4_base[r] &&
            fg->gdn_rs_head < cache.graph_cache.rank_gdn_n_rows[r] &&
            !(cache.graph_cache.rank_gdn_n_rows[r] == 1u && sc.host_kidxs_buf[0] == 0);
        if (use_rec_fast) {
            st.state.gdn_n_seqs = 1u;
            st.state.gdn_rs_head = fg->gdn_rs_head;
            st.state.gdn_conv4_base = cache.graph_cache.rank_gdn_conv4_base[r];
            st.state.gdn_conv4_slot_bytes = cache.graph_cache.rank_gdn_conv4_slot_bytes[r];
            st.state.gdn_rec_slot_bytes = cache.graph_cache.rank_gdn_rec_slot_bytes[r];
            st.gdn_conv4_layer_offs_ptr = &cache.graph_cache.rank_gdn_conv4_layer_offs[r];
        } else {
            if (!st.state.prepare(sc, st.rt, st.batch.rec_buf, rg, st.batch.first_gdn,
                                  st.batch.n_gdn_layers, st.batch.gdn_conv_dim)) {
                st.ok = false;
                return;
            }
            st.gdn_conv4_layer_offs_owned.resize(rg.layers.size(), 0);
            for (size_t i = 0, gi = 0; i < rg.layers.size(); ++i) {
                if (rg.layers[i].is_gdn) st.gdn_conv4_layer_offs_owned[i] = st.state.gdn_conv4_layer_offs[gi++];
            }
            st.gdn_conv4_layer_offs_ptr = &st.gdn_conv4_layer_offs_owned;
        }
        if (prof2 && g.M == 1u) { cache.tp_state_us += us_since(ts); ts = std::chrono::steady_clock::now(); }
        st.gdn_conv4_run_base =
            st.state.gdn_conv4_base + static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_conv4_slot_bytes;
        st.gdn_rec_run_base = (st.batch.rec_buf ? st.batch.rec_buf->base_addr : 0ULL) +
                              static_cast<uint64_t>(st.state.gdn_rs_head) * st.state.gdn_rec_slot_bytes;
        if (r == 0u && !st.batch.input.prepare(sc, rg)) { st.ok = false; return; }
        if (!st.batch.prepare_outputs(sc, rg)) { st.ok = false; return; }
        st.batch.prepare_rope(sc, st.layers_ptr->rotary_dim);
        if (prof2 && g.M == 1u) { cache.tp_rope_io_us += us_since(ts); }
    };
    if (g.M == 1u) {
        for (size_t r = 0; r < n_ranks; ++r) prepare_rank_tail(r);
    } else {
        group.parallel_run(prepare_rank_tail);
    }
    for (size_t r = 0; r < n_ranks; ++r) {
        if (!rs[r].ok) return GGML_STATUS_FAILED;
    }
    if (!cached_moe && cache.graph_cache.rank_g.size() == n_ranks) {
        cache.graph_cache.rank_wbuf.resize(n_ranks);
        cache.graph_cache.rank_moe_layers.resize(n_ranks);
        cache.graph_cache.rank_moe_batch_tpl.resize(n_ranks);
        cache.graph_cache.rank_aux.resize(n_ranks);
        bool all_rec_ok = true;
        cache.graph_cache.rank_gdn_conv4_base.assign(n_ranks, 0);
        cache.graph_cache.rank_gdn_conv4_slot_bytes.assign(n_ranks, 0);
        cache.graph_cache.rank_gdn_rec_slot_bytes.assign(n_ranks, 0);
        cache.graph_cache.rank_gdn_n_rows.assign(n_ranks, 0);
        cache.graph_cache.rank_gdn_conv4_layer_offs.resize(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) {
            cache.graph_cache.rank_wbuf[r] = rs[r].wbuf;
            cache.graph_cache.rank_moe_layers[r] = *rs[r].layers_ptr;
            rs[r].layers_ptr = &cache.graph_cache.rank_moe_layers[r];
            LlmBatch b_tpl{};
            b_tpl.n_gdn_layers = rs[r].batch.n_gdn_layers;
            b_tpl.rec_buf = rs[r].batch.rec_buf;
            b_tpl.kv_buf = rs[r].batch.kv_buf;
            b_tpl.gdn_conv_dim = rs[r].batch.gdn_conv_dim;
            cache.graph_cache.rank_moe_batch_tpl[r] = b_tpl;
            cache.graph_cache.rank_aux[r] = rs[r].aux;
            if (rs[r].batch.n_gdn_layers > 0 && !rs[r].state.gdn_is_replay && rs[r].batch.first_gdn) {
                cache.graph_cache.rank_gdn_conv4_base[r] = rs[r].state.gdn_conv4_base;
                cache.graph_cache.rank_gdn_conv4_slot_bytes[r] = rs[r].state.gdn_conv4_slot_bytes;
                cache.graph_cache.rank_gdn_rec_slot_bytes[r] = rs[r].state.gdn_rec_slot_bytes;
                cache.graph_cache.rank_gdn_n_rows[r] =
                    static_cast<uint32_t>(std::max<int64_t>(1, rs[r].batch.first_gdn->gdn_ssm_states_all->ne[1]));
                cache.graph_cache.rank_gdn_conv4_layer_offs[r] = *rs[r].gdn_conv4_layer_offs_ptr;
                rs[r].gdn_conv4_layer_offs_ptr = &cache.graph_cache.rank_gdn_conv4_layer_offs[r];
            } else {
                all_rec_ok = false;
            }
        }
        cache.graph_cache.has_rec_fast = all_rec_ok;
        cache.graph_cache.has_moe_resolved = true;
    }
    ctx.begin_logits_generation();

    const auto& b0 = rs[0].batch;
    const auto& st0 = rs[0].state;
    const auto& l0 = *rs[0].layers_ptr;

    exec.has_full_head = g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && b0.outids_identity;
    const bool eligible_gather =
        l0.all_moe_sliced && !st0.gdn_is_replay && exec.has_full_head &&
        (g.M == 1u || (g.M <= GqaAttentionConfig::kMaxTagStreams &&
                       (b0.n_kv_streams == 1u || b0.graph_fa_tps == 1u) &&
                       (b0.n_gdn_layers == 0 || st0.gdn_n_seqs == g.M)));

    if (eligible_gather) {
        return execute_tp_moe_decode(exec);
    }
    return execute_tp_moe_prefill(exec);
}

#endif

} // namespace cv84x6::backend
