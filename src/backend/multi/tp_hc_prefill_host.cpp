// SPDX-License-Identifier: Apache-2.0
#include "tp_hc_internal.hpp"
#include "backend/sequence.hpp"
#include "recurrent_move.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

// Path B2: C2C=0 / Scattered Fallback (2 Host AllReduces/layer)
ggml_status execute_tp_hc_prefill_host(TpHcExecContext& exec, TpHcPrefillPrepared& prep) {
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
    const uint32_t kv_bucket = exec.kv_bucket;

    std::vector<NeuronLayout> nl(n_ranks);
    std::vector<MoeScratchLayout> ml(n_ranks);
    std::vector<Qwen4ScratchLayout> q4l(n_ranks);
    std::vector<RopeMaskLayout> rml(n_ranks);
    std::vector<uint64_t> moe_base(n_ranks), q4_base(n_ranks);

    // Stage scratch ION, WY constants, inputs, RoPE/mask, and run HcInit on all ranks in parallel
    group.parallel_run([&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        auto& st = rs[r];
        const auto& rg = rank_g[r];
        nl[r] = plan_neuron_layout(
            M, rg.hidden_size, st.graph.max_ffn_exp,
            st.graph.n_heads ? st.graph.n_heads : 8u,
            st.graph.n_kv_heads ? st.graph.n_kv_heads : 1u,
            st.graph.head_dim ? st.graph.head_dim : 256u,
            st.graph.any_attn_gate, st.graph.gdn_nk, st.graph.gdn_nv, st.graph.gdn_hd, false);
        ml[r] = plan_moe_scratch_layout(
            M, rg.hidden_size, st.graph.max_ffn_exp, st.graph.max_top_k, st.graph.max_ffn_shexp, M >= 8u);
        q4l[r] = plan_qwen4_scratch_layout(
            M, rg.hidden_size, rg.hc_mult, rg.hc_low_rank,
            exec.ple_emb_dim, st.graph.ple_hist, st.history.gdn_n_seqs,
            st.graph.idx_n_heads, st.graph.idx_head_dim);
        moe_base[r] = nl[r].total_bytes;
        q4_base[r] = moe_base[r] + ml[r].total_bytes;
        rml[r] = plan_rope_mask_layout(M, st.graph.rotary_dim, std::max<uint32_t>(64u, kv_bucket));

        sc.ensure_ion(sc.neuron_ion, q4_base[r] + q4l[r].total_bytes);
        sc.ensure_ion(sc.rope_mask_ion, static_cast<size_t>(rml[r].total_bytes));
        sc.ensure_ion(sc.router_ion, static_cast<size_t>(M) * st.graph.max_experts * sizeof(float));
        if (rg.has_lm_head && g.n_outputs > 0) {
            sc.ensure_ion(sc.logits_ion, static_cast<size_t>(g.n_outputs) * rg.vocab_size * sizeof(uint16_t));
        }
        if (st.graph.n_gdn_layers > 0 && (M / std::max<uint32_t>(1u, st.history.gdn_n_seqs)) > 8u) {
            detail::stage_gdn_wy_constants(
                sc.cached_gdn_wy_bytes, nl[r].gdn_wy_const,
                [&](const void* src, size_t bytes, uint64_t off) {
                    sc.neuron_ion.upload(src, bytes, static_cast<size_t>(off));
                });
        }
        if (sc.opt_mmap_ion && sc.neuron_ion.is_mapped()) {
            auto* np = static_cast<uint8_t*>(sc.neuron_ion.map());
            std::memcpy(np + nl[r].hidden, ctx.host_bf16_in.data(), prep.in_bytes);
            sc.neuron_ion.flush(static_cast<size_t>(nl[r].hidden), prep.in_bytes);
            if (prep.ple_bytes > 0) {
                std::memcpy(np + q4_base[r] + q4l[r].ple_emb, exec.host_ple_bf16.data(), prep.ple_bytes);
                sc.neuron_ion.flush(static_cast<size_t>(q4_base[r] + q4l[r].ple_emb), prep.ple_bytes);
            }
        } else {
            sc.neuron_ion.upload(ctx.host_bf16_in.data(), prep.in_bytes, static_cast<size_t>(nl[r].hidden));
            if (prep.ple_bytes > 0) {
                sc.neuron_ion.upload(exec.host_ple_bf16.data(), prep.ple_bytes,
                                     static_cast<size_t>(q4_base[r] + q4l[r].ple_emb));
            }
        }
        if (sc.opt_mmap_ion && sc.rope_mask_ion.is_mapped()) {
            auto* rp = static_cast<uint8_t*>(sc.rope_mask_ion.map());
            std::memcpy(rp + rml[r].cos_off, prep.hcos.data(), prep.cs_bytes);
            std::memcpy(rp + rml[r].sin_off, prep.hsin.data(), prep.cs_bytes);
            std::memcpy(rp + rml[r].mask_off, prep.hmask.data(), prep.mask_bytes);
            const size_t lo = std::min({static_cast<size_t>(rml[r].cos_off),
                                        static_cast<size_t>(rml[r].sin_off),
                                        static_cast<size_t>(rml[r].mask_off)});
            const size_t hi = std::max({static_cast<size_t>(rml[r].cos_off) + prep.cs_bytes,
                                        static_cast<size_t>(rml[r].sin_off) + prep.cs_bytes,
                                        static_cast<size_t>(rml[r].mask_off) + prep.mask_bytes});
            sc.rope_mask_ion.flush(lo, hi - lo);
        } else {
            sc.rope_mask_ion.upload(prep.hcos.data(), prep.cs_bytes, static_cast<size_t>(rml[r].cos_off));
            sc.rope_mask_ion.upload(prep.hsin.data(), prep.cs_bytes, static_cast<size_t>(rml[r].sin_off));
            sc.rope_mask_ion.upload(prep.hmask.data(), prep.mask_bytes, static_cast<size_t>(rml[r].mask_off));
        }

        // HcInit
        MultiCoreCmdBuffer init_cmd(st.rt->topology());
        HcInitConfig ic;
        ic.M = M; ic.hidden_size = rg.hidden_size; ic.hc_mult = rg.hc_mult;
        ic.tag_input = kTagActNeuron; ic.offset_input = nl[r].hidden;
        ic.tag_output = kTagActNeuron; ic.offset_output = q4_base[r] + q4l[r].hc_res;
        ic.emit_end_barrier = true; ic.barrier_msg_id = 0x18;
        emit_hc_init_4core(init_cmd, ic);
        std::vector<TensorBinding> in = {
            {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0}};
        emit_ephemeral_tp(sc, st.rt, init_cmd, in, 0);
    });

    std::vector<float> rscores(static_cast<size_t>(M) * gr0.max_experts);
    std::vector<uint16_t> k_raw_h;

    for (size_t i = 0; i < n_layers; ++i) {
        const auto& l0 = rank_g[0].layers[i];

        // A. Optional PLE + HcMix_attn + Sharded Attention (GDN or FA+QSA+wo) -> partial neuron.hidden
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const auto& rg = rank_g[r];
            const auto& l = rg.layers[i];

            if (l.ple.active) {
                MultiCoreCmdBuffer pcmd(st.rt->topology());
                uint16_t pmsg = 0x18;
                emit_ple_layer_tp(pcmd, rg, i, M, exec.ple_emb_dim, nl[r], q4l[r], q4_base[r],
                                  st.wbuf, *st.aux, st.history, kTagGdnConvState, pmsg);
                std::vector<TensorBinding> pin = {
                    {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                    {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                    {st.aux_base, make_tagged_addr(13u, 0), 0},
                    {st.history.ple_conv_run_base, make_tagged_addr(kTagGdnConvState, 0), 0},
                };
                emit_ephemeral_tp(sc, st.rt, pcmd, pin, 0);
            }

            MultiCoreCmdBuffer acmd(st.rt->topology());
            uint16_t amsg = 0x18;
            auto next_m = [&]() {
                uint16_t c = amsg;
                amsg = static_cast<uint16_t>(0x18u + ((amsg - 0x18u + 1u) & 0x3Fu));
                return c;
            };
            {
                HcMixConfig mc;
                mc.M = M; mc.has_inject = true; mc.skip_grouped_rmsnorm = false;
                mc.tag_act = kTagActNeuron;
                mc.offset_res_hc = q4_base[r] + q4l[r].hc_res;
                mc.offset_xn = q4_base[r] + q4l[r].hc_xn;
                mc.offset_lo = q4_base[r] + q4l[r].hc_lo;
                mc.offset_gate = q4_base[r] + q4l[r].hc_gate;
                mc.offset_mixed = nl[r].norm;
                mc.offset_inject = q4_base[r] + q4l[r].hc_inj;
                mc.emit_end_barrier = true;
                mc.base_msg_id = next_m();
                bind_hc_mix_weights(l.hc_attn, st.wbuf, mc);
                emit_hc_mix_4core(acmd, mc);
                amsg = static_cast<uint16_t>(0x18u + ((amsg - 0x18u + 6u) & 0x3Fu));
            }

            std::vector<TensorBinding> ain = {
                {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                {sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0},
                {st.aux_base, make_tagged_addr(13u, 0), 0},
            };
            if (l.is_gdn) {
                emit_qwen4_gdn_attn_4core(acmd, l, M, rg.hidden_size, nl[r], st.wbuf, st.graph.rec_buf,
                                          st.aux->layers[i], st.history.gdn_conv4_layer_offs[i],
                                          st.history.gdn_n_seqs, st.history.gdn_conv4_slot_bytes,
                                          st.history.gdn_rec_slot_bytes, amsg);
                ain.push_back({st.history.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                ain.push_back({st.history.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            } else {
                const bool split_qsa_b = exec.use_qsa_sparse && l.qsa.active;
                if (l.qsa.active && r == 0u) {
                    if (split_qsa_b) {
                        emit_qsa_prep_tp(acmd, l, M, rg.hidden_size, st.graph.rotary_dim,
                                         nl[r].norm, q4_base[r] + q4l[r].qsa_qidx,
                                         q4_base[r] + q4l[r].qsa_kraw, rml[r], st.wbuf, amsg);
                    } else {
                        const uint64_t raw_off = q4_base[r] + q4l[r].qsa_kraw;
                        if (l.qsa.index_k_proj->type == GGML_TYPE_BF16) {
                            Bf16MatMulConfig mk;
                            mk.M = M; mk.K = rg.hidden_size; mk.N = l.qsa.idx_head_dim;
                            mk.tag_input = kTagActNeuron; mk.offset_input = nl[r].norm;
                            mk.tag_output = kTagActNeuron; mk.offset_output = raw_off;
                            mk.tag_weight = kTagLayerWeights;
                            mk.offset_weight = st.wbuf->offset_of(l.qsa.index_k_proj);
                            mk.emit_barriers = false;
                            emit_bf16_matmul_4core(acmd, mk);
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
                            mk.tag_input = kTagActNeuron; mk.offset_input = nl[r].norm;
                            mk.tag_output = kTagActNeuron; mk.offset_output = raw_off;
                            mk.tag_weight = kTagLayerWeights; mk.tag_scale_zp = kTagLayerWeights;
                            mk.offset_weight = mk_m.w_offset; mk.offset_scale_zp = mk_m.q_offset;
                            mk.emit_barriers = false;
                            emit_dq2_matmul_4core(acmd, mk);
                        }
                    }
                }
                emit_qwen4_fa_qkv_proj_4core(acmd, l, M, rg.hidden_size, nl[r], amsg);
                GqaAttentionConfig ac;
                ac.M = M; ac.kv_bucket = split_qsa_b ? 64u : kv_bucket; ac.max_seq = st.graph.max_seq;
                ac.n_heads = l.n_heads; ac.n_kv_heads = l.n_kv_heads; ac.head_dim = l.head_dim;
                ac.rotary_dim = st.graph.rotary_dim;
                ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                ac.attn_scale = l.attn_scale;
                ac.has_qk_norm = (l.q_norm_w != nullptr);
                ac.attn_output_gate = l.attn_output_gate;
                ac.rms_eps = l.qk_norm_eps;
                ac.kv_write_only = split_qsa_b;
                ac.tag_q = kTagActNeuron; ac.offset_q = nl[r].q;
                ac.tag_k = kTagActNeuron; ac.offset_k = nl[r].k;
                ac.tag_v = kTagActNeuron; ac.offset_v = nl[r].v;
                ac.tag_out = kTagActNeuron; ac.offset_out = nl[r].attn_out;
                ac.tag_qk_norm_w = kTagLayerWeights;
                if (l.q_norm_w) ac.offset_q_norm_w = st.wbuf->offset_of(l.q_norm_w);
                if (l.k_norm_w) ac.offset_k_norm_w = st.wbuf->offset_of(l.k_norm_w);
                ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = st.graph.kv_buf->offset_of(l.k_cache);
                ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = st.graph.kv_buf->offset_of(l.v_cache);
                ac.tag_kv_k_write = kTagKvKWrite; ac.offset_kv_k_write = st.graph.kv_buf->offset_of(l.k_cache);
                ac.tag_kv_v_write = kTagKvVWrite; ac.offset_kv_v_write = st.graph.kv_buf->offset_of(l.v_cache);
                ac.tag_rope_mask = kTagRopeMask;
                ac.offset_rope_cos = rml[r].cos_off;
                ac.offset_rope_sin = rml[r].sin_off;
                ac.offset_attn_mask = rml[r].mask_off;
                if (prep.equal_ms) {
                    ac.n_streams = st.history.gdn_n_seqs;
                    ac.per_stream_kv_read = true;
                    ac.per_token_kv_write = true;
                    for (uint32_t s = 0; s < st.history.gdn_n_seqs; ++s) {
                        ac.kv_read_tags[s] = kMoeMultiKvReadTags[s];
                        ac.kv_write_tags[s] = kMoeMultiKvWriteTags[s];
                        const uint64_t c0 = static_cast<uint64_t>(sc0.host_kidxs_buf[s * prep.ms_tps]);
                        const uint64_t s_off = (c0 / st.graph.max_seq) * st.graph.kv_stream_bytes;
                        const uint64_t loc = c0 % st.graph.max_seq;
                        ain.push_back({st.graph.kv_buf->base_addr + s_off,
                                       make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                        ain.push_back({st.graph.kv_buf->base_addr + s_off + loc * st.graph.head_dim * 2ULL,
                                       make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                    }
                } else {
                    if (!prep.linear_write) ac.kv_write_runs = prep.fa_runs;
                    const uint64_t kv_s_off = static_cast<uint64_t>(exec.strm0) * st.graph.kv_stream_bytes;
                    ain.push_back({st.graph.kv_buf->base_addr + kv_s_off, make_tagged_addr(kTagKvKRead, 0), 0});
                    ain.push_back({st.graph.kv_buf->base_addr + kv_s_off, make_tagged_addr(kTagKvVRead, 0), 0});
                    ain.push_back({st.graph.kv_buf->base_addr + kv_s_off + prep.kv_w_shift_p, make_tagged_addr(kTagKvKWrite, 0), 0});
                    ain.push_back({st.graph.kv_buf->base_addr + kv_s_off + prep.kv_w_shift_p, make_tagged_addr(kTagKvVWrite, 0), 0});
                }
                ac.offset_splitk_scratch = nl[r].fa_splitk;
                const bool use_splitk = !split_qsa_b && ac.can_shard_splitk(acmd.num_cores());
                if (!split_qsa_b &&
                    (ac.can_shard_queries(acmd.num_cores()) || ac.can_shard_streams(acmd.num_cores()) || use_splitk)) {
                    ac.kv_ready_msg_id = next_m();
                }
                if (use_splitk) {
                    ac.splitk_ready_msg_id = next_m();
                }
                ac.emit_end_barrier = true;
                ac.barrier_msg_id = next_m();
                emit_gqa_attention_4core(acmd, ac);
                if (!split_qsa_b) {
                    emit_fa_wo_proj(acmd, l, M, rg.hidden_size, nl[r], amsg);
                }
            }
            emit_ephemeral_tp(sc, st.rt, acmd, ain, 0);
        });

        // Update QSA mirror from Rank 0 if FA+QSA (and run sparse QSA scoring + masked FA + Wo if sparse!)
        if (!l0.is_gdn && l0.qsa.active) {
            k_raw_h.resize(static_cast<size_t>(M) * gr0.idx_head_dim);
            const size_t kb = k_raw_h.size() * sizeof(uint16_t);
            const size_t roff = static_cast<size_t>(q4_base[0] + q4l[0].qsa_kraw);
            if (sc0.opt_mmap_ion && sc0.neuron_ion.is_mapped()) {
                sc0.neuron_ion.invalidate(roff, kb);
                std::memcpy(k_raw_h.data(), static_cast<const uint8_t*>(sc0.neuron_ion.map()) + roff, kb);
            } else {
                sc0.neuron_ion.download(k_raw_h.data(), kb, roff);
            }
            sc0.qsa_idx_mirrors[l0.qsa.idx_cache].last_pool_cells.clear();
            update_qsa_idx_cache_layer(sc0, l0, M, gr0.max_seq, gr0.n_kv_streams,
                                       k_raw_h.data(), gr0.host_idx_k_idxs.data(),
                                       gr0.host_new_pool_idxs.data(), gr0.host_new_pool_rep.data(),
                                       gr0.host_new_pool_pos.data(), gr0.n_new_pools, sc0.qsa_rope_table);

            if (exec.use_qsa_sparse) {
                run_qsa_score_and_mask_rank0(sc0, rs[0].rt, gr0, l0, M, exec.qsa_n_kv, kv_bucket,
                                             exec.qsa_score_width, q4_base[0] + q4l[0].qsa_qidx, prep.hmask.data());
                group.parallel_run([&](size_t r) {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    auto& st = rs[r];
                    const auto& rg = rank_g[r];
                    const auto& l = rg.layers[i];
                    if (sc.opt_mmap_ion && sc.rope_mask_ion.is_mapped()) {
                        std::memcpy(static_cast<uint8_t*>(sc.rope_mask_ion.map()) + rml[r].mask_off,
                                    prep.hmask.data(), prep.mask_bytes);
                        sc.rope_mask_ion.flush(static_cast<size_t>(rml[r].mask_off), prep.mask_bytes);
                    } else {
                        sc.rope_mask_ion.upload(prep.hmask.data(), prep.mask_bytes, static_cast<size_t>(rml[r].mask_off));
                    }
                    MultiCoreCmdBuffer fcmd(st.rt->topology());
                    uint16_t fmsg = 0x18;
                    auto next_fm = [&]() {
                        uint16_t c = fmsg;
                        fmsg = static_cast<uint16_t>(0x18u + ((fmsg - 0x18u + 1u) & 0x3Fu));
                        return c;
                    };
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
                    ac.tag_q = kTagActNeuron; ac.offset_q = nl[r].q;
                    ac.tag_k = kTagActNeuron; ac.offset_k = nl[r].k;
                    ac.tag_v = kTagActNeuron; ac.offset_v = nl[r].v;
                    ac.tag_out = kTagActNeuron; ac.offset_out = nl[r].attn_out;
                    ac.tag_qk_norm_w = kTagLayerWeights;
                    if (l.q_norm_w) ac.offset_q_norm_w = st.wbuf->offset_of(l.q_norm_w);
                    if (l.k_norm_w) ac.offset_k_norm_w = st.wbuf->offset_of(l.k_norm_w);
                    ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = st.graph.kv_buf->offset_of(l.k_cache);
                    ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = st.graph.kv_buf->offset_of(l.v_cache);
                    ac.tag_rope_mask = kTagRopeMask;
                    ac.offset_rope_cos = rml[r].cos_off;
                    ac.offset_rope_sin = rml[r].sin_off;
                    ac.offset_attn_mask = rml[r].mask_off;
                    ac.offset_splitk_scratch = nl[r].fa_splitk;
                    const bool use_splitk = ac.can_shard_splitk(fcmd.num_cores());
                    if (use_splitk) ac.splitk_ready_msg_id = next_fm();
                    ac.emit_end_barrier = true;
                    ac.barrier_msg_id = next_fm();
                    emit_gqa_attention_4core(fcmd, ac);
                    emit_fa_wo_proj(fcmd, l, M, rg.hidden_size, nl[r], fmsg);
                    const uint64_t kv_s_off = static_cast<uint64_t>(exec.strm0) * st.graph.kv_stream_bytes;
                    std::vector<TensorBinding> fin = {
                        {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                        {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                        {sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0},
                        {st.graph.kv_buf->base_addr + kv_s_off, make_tagged_addr(kTagKvKRead, 0), 0},
                        {st.graph.kv_buf->base_addr + kv_s_off, make_tagged_addr(kTagKvVRead, 0), 0},
                    };
                    emit_ephemeral_tp(sc, st.rt, fcmd, fin, 0);
                });
            }
        }

        // B. AllReduce Attention output across ranks
        if (!exec.ffn_only) {
            allreduce_hidden_tp(ctx, group, nl[0].hidden, static_cast<size_t>(M) * g.hidden_size);
        }

        // C. HcCombine_attn + HcMix_ffn + Router on all ranks in parallel
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            MultiCoreCmdBuffer rcmd(st.rt->topology());
            uint16_t rmsg = 0x18;
            emit_qwen4_post_attn_to_router_4core(rcmd, rank_g[r], i, M, nl[r], q4l[r], q4_base[r],
                                                 st.wbuf, *st.aux, /*emit_wo=*/false, rmsg, nullptr);
            std::vector<TensorBinding> rin = {
                {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                {st.aux_base, make_tagged_addr(13u, 0), 0},
                {sc.router_ion.device_addr(), make_tagged_addr(11u, 0), 0},
            };
            emit_ephemeral_tp(sc, st.rt, rcmd, rin, 0);
        });

        // D. Route once on Host from Rank 0 router_ion (guaranteed 100% identical buckets across ranks!)
        const float* scores_ptr = nullptr;
        const size_t rb = static_cast<size_t>(M) * l0.moe.n_experts * sizeof(float);
        if (sc0.opt_mmap_ion && sc0.router_ion.is_mapped()) {
            sc0.router_ion.invalidate(0, rb);
            scores_ptr = static_cast<const float*>(sc0.router_ion.map());
        } else {
            sc0.router_ion.download(rscores.data(), rb, 0);
            scores_ptr = rscores.data();
        }
        MoeRoutingParams rp;
        rp.n_experts = l0.moe.n_experts;
        rp.top_k = l0.moe.top_k;
        rp.gating_func = l0.moe.gating_func;
        rp.normalize_weights = l0.moe.normalize_weights;
        rp.norm_eps = l0.moe.norm_eps;
        rp.clamp_min = l0.moe.clamp_min;
        rp.weights_scale = l0.moe.weights_scale;
        const bool probs_on_npu = (rp.gating_func == MoeGatingFunc::Softmax ||
                                   rp.gating_func == MoeGatingFunc::Sigmoid);
        const float* bias_p = rs[0].aux->layers[i].exp_probs_b_host.empty()
                                  ? nullptr
                                  : rs[0].aux->layers[i].exp_probs_b_host.data();
        const MoeRouteResult route = moe_route_tokens(scores_ptr, M, rp, probs_on_npu, bias_p, 2048u);

        // E. Sharded MoE FFN on all ranks in parallel -> partial neuron.hidden
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const auto& rg = rank_g[r];
            const auto& l = rg.layers[i];
            const auto& mw = st.graph.moe_w[i];

            MoeFfnPrefillConfig pc;
            pc.M = M;
            pc.hidden_size = rg.hidden_size;
            pc.ffn_exp_size = l.moe.ffn_exp_size;
            pc.group_size = mw.group_size;
            pc.gate_bits = mw.gate_bits; pc.gate_sym_zp = mw.gate_sym_zp;
            pc.up_bits = mw.up_bits; pc.up_sym_zp = mw.up_sym_zp;
            pc.down_bits = mw.down_bits; pc.down_sym_zp = mw.down_sym_zp;
            pc.tag_weights = kTagLayerWeights;
            pc.base_gate_w = mw.gate_w; pc.base_gate_q = mw.gate_q; pc.stride_gate = mw.stride_gate;
            pc.base_up_w = mw.up_w; pc.base_up_q = mw.up_q; pc.stride_up = mw.stride_up;
            pc.base_down_w = mw.down_w; pc.base_down_q = mw.down_q; pc.stride_down = mw.stride_down;
            pc.gate_sliced = mw.gate_sliced;
            pc.up_sliced = mw.up_sliced;
            pc.down_sliced = mw.down_sliced;
            pc.has_shared_expert = mw.has_shared;
            pc.has_shared_gate = mw.has_shared_gate;
            pc.ffn_shexp_size = l.moe.ffn_shexp_size;
            pc.shexp_gate_bits = mw.sh_gate_bits; pc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
            pc.shexp_up_bits = mw.sh_up_bits; pc.shexp_up_sym_zp = mw.sh_up_sym_zp;
            pc.shexp_down_bits = mw.sh_down_bits; pc.shexp_down_sym_zp = mw.sh_down_sym_zp;
            pc.offset_shexp_gate_w = mw.sh_gate_w; pc.offset_shexp_gate_q = mw.sh_gate_q;
            pc.offset_shexp_up_w = mw.sh_up_w; pc.offset_shexp_up_q = mw.sh_up_q;
            pc.offset_shexp_down_w = mw.sh_down_w; pc.offset_shexp_down_q = mw.sh_down_q;
            pc.offset_shexp_gate_inp = mw.sh_gate_inp;
            pc.shared_gate_bf16 = mw.sh_gate_bf16;
            pc.tag_act = kTagActNeuron;
            pc.offset_norm_x = nl[r].norm;
            pc.offset_hidden = nl[r].hidden;
            pc.offset_packed_in = moe_base[r] + ml[r].packed_in;
            pc.offset_packed_swiglu = moe_base[r] + ml[r].packed_swiglu;
            pc.offset_packed_out = moe_base[r] + ml[r].packed_out;
            pc.offset_shexp_swiglu = moe_base[r] + ml[r].shexp_swiglu;
            pc.offset_shexp_out = moe_base[r] + ml[r].shexp_out;
            pc.offset_shexp_gate_f = moe_base[r] + ml[r].shexp_gate_f;
            if (prep.vec_s4) upload_moe_routes(sc, route, moe_base[r], ml[r], pc);
            pc.emit_shared_expert = mw.has_shared;
            pc.vectorize_scatter_64lane = prep.vec_s4;
            pc.cross_bucket_zero_bubble = prep.cb_zb;
            pc.fuse_residual_add = false;
            pc.emit_start_barrier = false;
            pc.emit_end_barrier = true;
            pc.base_msg_id = 0x18;

            MultiCoreCmdBuffer mcmd(st.rt->topology());
            emit_moe_ffn_prefill_4core(mcmd, pc, route, /*finalize_in_workers=*/true);
            std::vector<TensorBinding> min = {
                {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
            };
            emit_ephemeral_tp(sc, st.rt, mcmd, min, 1);
        });

        // F. AllReduce MoE FFN output across ranks
        allreduce_hidden_tp(ctx, group, nl[0].hidden, static_cast<size_t>(M) * g.hidden_size);

        // G. HcCombine_ffn on all ranks in parallel
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            MultiCoreCmdBuffer ccmd(st.rt->topology());
            HcCombineConfig cc;
            cc.M = M;
            cc.hidden_size = rank_g[r].hidden_size;
            cc.hc_mult = rank_g[r].hc_mult;
            cc.tag_act = kTagActNeuron;
            cc.offset_res_hc = q4_base[r] + q4l[r].hc_res;
            cc.offset_block_out = nl[r].hidden;
            cc.offset_inject = q4_base[r] + q4l[r].hc_inj;
            cc.offset_res_out = q4_base[r] + q4l[r].hc_res;
            cc.fuse_next_rmsnorm = false;
            cc.emit_end_barrier = true;
            cc.barrier_msg_id = 0x18;
            emit_hc_combine_4core(ccmd, cc);
            std::vector<TensorBinding> cin = {
                {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0}};
            emit_ephemeral_tp(sc, st.rt, ccmd, cin, 0);
        });
    }

    // Final HcHead + Sharded LM Head for g.n_outputs rows
    if (g.n_outputs > 0 && g.hc_head.active && g.has_lm_head) {
        const uint32_t n_out = g.n_outputs;
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const auto& rg = rank_g[r];
            if (!exec.outids_identity && g.inp_out_ids != nullptr && !ctx.host_outids_buf.empty() && n_out <= M) {
                const size_t row_bytes = static_cast<size_t>(rg.hc_mult) * rg.hidden_size * sizeof(uint16_t);
                std::vector<uint8_t> cropped(static_cast<size_t>(n_out) * row_bytes);
                const size_t base = static_cast<size_t>(q4_base[r] + q4l[r].hc_res);
                if (sc.opt_mmap_ion && sc.neuron_ion.is_mapped()) {
                    auto* bp = static_cast<uint8_t*>(sc.neuron_ion.map()) + base;
                    for (uint32_t o = 0; o < n_out; ++o) {
                        const size_t sr = static_cast<size_t>(
                            std::clamp<int32_t>(ctx.host_outids_buf[o], 0, static_cast<int32_t>(M) - 1));
                        sc.neuron_ion.invalidate(base + sr * row_bytes, row_bytes);
                        std::memcpy(cropped.data() + static_cast<size_t>(o) * row_bytes,
                                    bp + sr * row_bytes, row_bytes);
                    }
                    std::memcpy(bp, cropped.data(), cropped.size());
                    sc.neuron_ion.flush(base, cropped.size());
                } else {
                    for (uint32_t o = 0; o < n_out; ++o) {
                        const size_t sr = static_cast<size_t>(
                            std::clamp<int32_t>(ctx.host_outids_buf[o], 0, static_cast<int32_t>(M) - 1));
                        sc.neuron_ion.download(cropped.data() + static_cast<size_t>(o) * row_bytes,
                                               row_bytes, base + sr * row_bytes);
                    }
                    sc.neuron_ion.upload(cropped.data(), cropped.size(), base);
                }
            }

            MultiCoreCmdBuffer hcmd(st.rt->topology());
            HcMixConfig hmc;
            hmc.M = n_out;
            hmc.has_inject = false;
            hmc.skip_grouped_rmsnorm = false;
            hmc.tag_act = kTagActNeuron;
            hmc.offset_res_hc = q4_base[r] + q4l[r].hc_res;
            hmc.offset_xn = q4_base[r] + q4l[r].hc_xn;
            hmc.offset_lo = q4_base[r] + q4l[r].hc_lo;
            hmc.offset_gate = q4_base[r] + q4l[r].hc_gate;
            hmc.offset_mixed = nl[r].norm;
            hmc.emit_end_barrier = true;
            hmc.base_msg_id = 0x18;
            bind_hc_mix_weights(rg.hc_head, st.wbuf, hmc);
            emit_hc_mix_4core(hcmd, hmc);

            BufferContext* hb = nullptr;
            RepackedTensorInfo hmeta;
            if (!resolve_weight_meta(rg.lm_head_w, hb, hmeta)) {
                throw std::runtime_error("cv84x6-tp-hc: missing lm_head meta");
            }
            Dq2MatMulConfig lm;
            lm.M = n_out;
            lm.K = rg.hidden_size;
            lm.N = rg.vocab_size;
            lm.group_size = hmeta.group_size;
            lm.weight_bits = hmeta.weight_bits;
            lm.sym_zp_bf16 = hmeta.sym_zp_bf16;
            lm.tag_input = kTagActNeuron;
            lm.offset_input = nl[r].norm;
            lm.tag_output = kTagLogitsOut;
            lm.offset_output = 0;
            lm.tag_weight = kTagLayerWeights;
            lm.tag_scale_zp = kTagLayerWeights;
            lm.offset_weight = hmeta.w_offset;
            lm.offset_scale_zp = hmeta.q_offset;
            lm.emit_barriers = true;
            lm.start_msg_id = 0x20;
            emit_dq2_matmul_4core(hcmd, lm);

            std::vector<TensorBinding> hin = {
                {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                {sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0},
            };
            emit_ephemeral_tp(sc, st.rt, hcmd, hin, 0);
        });
        publish_tp_sharded_logits(ctx, group, g, n_out, rank_g[0].vocab_size, true);
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

#endif

} // namespace cv84x6::backend
