// SPDX-License-Identifier: Apache-2.0
#include "tp_hc_internal.hpp"
#include "backend/conversion.hpp"
#include "backend/sequence.hpp"
#include "backend/workers.hpp"
#include "recurrent_move.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

namespace {

ggml_status execute_tp_hc_prefill_c2c(TpHcExecContext& exec, TpHcPrefillPrepared& prep) {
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

    const bool gdn_fp32_p = env_flag("CV84X6_GDN_FP32_STATE");
    const bool want_select_rows = (M >= 64u && g.hidden_size >= 1024u && !env_flag("CV84X6_MOE_NO_SELECT_ROWS"));
    const bool wave_split_en = !env_flag("CV84X6_MOE_NO_WAVE_SPLIT");
    const size_t wave_div = static_cast<size_t>(std::clamp(env_int("CV84X6_MOE_WAVE_DIV", 4), 2, 16));
    const bool want_prefill_c2c_bcast = !env_flag("CV84X6_NO_C2C_BCAST") && (n_ranks == 2u || n_ranks == 4u);
    const bool want_qsa_mask_c2c_bcast =
        want_prefill_c2c_bcast && exec.use_qsa_sparse && ((static_cast<uint64_t>(M) * kv_bucket) % kNpuNum == 0u);
    const uint64_t pkey = g.structural_hash ^
                          (static_cast<uint64_t>(M) * 0x9e3779b97f4a7c15ULL) ^
                          (static_cast<uint64_t>(kv_bucket) * 0x517cc1b727220a95ULL) ^
                          (static_cast<uint64_t>(rs[0].history.gdn_n_seqs) << 36) ^
                          (static_cast<uint64_t>(gr0.max_seq) * 0x94d049bb133111ebULL) ^
                          (static_cast<uint64_t>(exec.use_qsa_sparse ? 1u : 0u) << 52) ^
                          (static_cast<uint64_t>(prep.equal_ms ? 1u : 0u) << 53) ^
                          (static_cast<uint64_t>(exec.ffn_only ? 1u : 0u) << 54) ^
                          (static_cast<uint64_t>(gdn_fp32_p ? 1u : 0u) << 55) ^
                          (static_cast<uint64_t>(want_select_rows ? 1u : 0u) << 56) ^
                          (static_cast<uint64_t>(prep.fa_causal_suffix ? 1u : 0u) << 57) ^
                          (static_cast<uint64_t>(want_prefill_c2c_bcast ? 1u : 0u) << 58) ^
                          (static_cast<uint64_t>(want_qsa_mask_c2c_bcast ? 1u : 0u) << 59) ^
                          0x54505134ULL;

    auto* plans = exec.tp_hc_cache.prefill_plans.get_or_build(pkey, ctx.stats, n_ranks, [&](auto& built) {
        group.parallel_run([&](size_t r) {
            build_tp_hc_prefill_c2c_rank_plan(exec, prep, r, want_select_rows,
                                              want_prefill_c2c_bcast, want_qsa_mask_c2c_bcast, built[r]);
        });
    });

    const bool do_hc_prof = env_flag("CV84X6_MOE_PROFILE");
    const auto hc_now_ms = []() {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    const double hc_t_stage0 = do_hc_prof ? hc_now_ms() : 0.0;
    const double hc_pre_ms = do_hc_prof ? (hc_t_stage0 - exec.hc_t_entry) : 0.0;

    // Stage ION, WY constants, iota table, embeddings, RoPE/mask on both ranks in parallel
    group.parallel_run([&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        auto& st = rs[r];
        const auto& pl = (*plans)[r];
        sc.ensure_ion(sc.neuron_ion, pl.q4_base + pl.hc.total_bytes);
        sc.ensure_ion(sc.rope_mask_ion, pl.rope_total_bytes);
        if (r == 0u) {
            if (pl.prefill_iota_off) {
                std::vector<uint32_t> iota(pl.max_experts);
                for (uint32_t e = 0; e < iota.size(); ++e) iota[e] = e;
                sc.ensure_ion(sc.router_ion, pl.prefill_iota_off + iota.size() * sizeof(uint32_t));
                sc.router_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), pl.prefill_iota_off);
            } else {
                sc.ensure_ion(sc.router_ion, static_cast<size_t>(M) * pl.max_experts * sizeof(float));
            }
        }
        if (rank_g[r].has_lm_head && g.n_outputs > 0) {
            sc.ensure_ion(sc.logits_ion, static_cast<size_t>(g.n_outputs) * rank_g[r].vocab_size * sizeof(uint16_t));
        }
        if (st.graph.n_gdn_layers > 0 && (M / std::max<uint32_t>(1u, st.history.gdn_n_seqs)) > 8u) {
            detail::stage_gdn_wy_constants(
                sc.cached_gdn_wy_bytes, pl.neuron.gdn_wy_const,
                [&](const void* src, size_t bytes, uint64_t off) {
                    sc.neuron_ion.upload(src, bytes, static_cast<size_t>(off));
                });
        }
        const bool skip_host_bf16 = pl.c2c_bcast_inputs && (r > 0u);
        if (!skip_host_bf16) {
            if (sc.opt_mmap_ion && sc.neuron_ion.is_mapped()) {
                auto* np = static_cast<uint8_t*>(sc.neuron_ion.map());
                std::memcpy(np + pl.neuron.hidden, ctx.host_bf16_in.data(), prep.in_bytes);
                sc.neuron_ion.flush(static_cast<size_t>(pl.neuron.hidden), prep.in_bytes);
                if (prep.ple_bytes > 0) {
                    std::memcpy(np + pl.q4_base + pl.hc.ple_emb, exec.host_ple_bf16.data(), prep.ple_bytes);
                    sc.neuron_ion.flush(static_cast<size_t>(pl.q4_base + pl.hc.ple_emb), prep.ple_bytes);
                }
            } else {
                sc.neuron_ion.upload(ctx.host_bf16_in.data(), prep.in_bytes, static_cast<size_t>(pl.neuron.hidden));
                if (prep.ple_bytes > 0) {
                    sc.neuron_ion.upload(exec.host_ple_bf16.data(), prep.ple_bytes,
                                         static_cast<size_t>(pl.q4_base + pl.hc.ple_emb));
                }
            }
        }
        if (sc.opt_mmap_ion && sc.rope_mask_ion.is_mapped()) {
            auto* rp = static_cast<uint8_t*>(sc.rope_mask_ion.map());
            std::memcpy(rp + pl.rope.cos_off, prep.hcos.data(), prep.cs_bytes);
            std::memcpy(rp + pl.rope.sin_off, prep.hsin.data(), prep.cs_bytes);
            if (!exec.use_qsa_sparse) std::memcpy(rp + pl.rope.mask_off, prep.hmask.data(), prep.mask_bytes);
            const size_t lo = std::min({static_cast<size_t>(pl.rope.cos_off),
                                        static_cast<size_t>(pl.rope.sin_off),
                                        exec.use_qsa_sparse ? static_cast<size_t>(pl.rope.cos_off)
                                                            : static_cast<size_t>(pl.rope.mask_off)});
            const size_t hi = std::max({static_cast<size_t>(pl.rope.cos_off) + prep.cs_bytes,
                                        static_cast<size_t>(pl.rope.sin_off) + prep.cs_bytes,
                                        exec.use_qsa_sparse ? (static_cast<size_t>(pl.rope.sin_off) + prep.cs_bytes)
                                                            : (static_cast<size_t>(pl.rope.mask_off) + prep.mask_bytes)});
            sc.rope_mask_ion.flush(lo, hi - lo);
        } else {
            sc.rope_mask_ion.upload(prep.hcos.data(), prep.cs_bytes, static_cast<size_t>(pl.rope.cos_off));
            sc.rope_mask_ion.upload(prep.hsin.data(), prep.cs_bytes, static_cast<size_t>(pl.rope.sin_off));
            if (!exec.use_qsa_sparse) {
                sc.rope_mask_ion.upload(prep.hmask.data(), prep.mask_bytes, static_cast<size_t>(pl.rope.mask_off));
            }
        }
    });

    auto make_layer_inputs = [&](size_t r, bool with_kv, bool with_gdn, bool with_ple, bool with_router) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        auto& st = rs[r];
        std::vector<TensorBinding> in = {
            {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
            {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
            {sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0},
            {st.aux_base, make_tagged_addr(13u, 0), 0},
        };
        if (with_router && r == 0u) {
            in.push_back({sc.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
        }
        if (with_gdn && st.graph.n_gdn_layers > 0) {
            in.push_back({st.history.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            in.push_back({st.history.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
        }
        if (with_ple && g.has_ple) {
            in.push_back({st.history.ple_conv_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
        }
        if (with_kv) {
            if (prep.equal_ms) {
                for (uint32_t s = 0; s < st.history.gdn_n_seqs; ++s) {
                    const uint64_t c0 = static_cast<uint64_t>(sc0.host_kidxs_buf[s * prep.ms_tps]);
                    const uint64_t s_off = (c0 / st.graph.max_seq) * st.graph.kv_stream_bytes;
                    const uint64_t loc = c0 % st.graph.max_seq;
                    in.push_back({st.graph.kv_buf->base_addr + s_off,
                                  make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                    in.push_back({st.graph.kv_buf->base_addr + s_off + loc * st.graph.head_dim * 2ULL,
                                  make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                }
            } else {
                const uint64_t kv_s_off = static_cast<uint64_t>(exec.strm0) * st.graph.kv_stream_bytes;
                in.push_back({st.graph.kv_buf->base_addr + kv_s_off, make_tagged_addr(kTagKvKRead, 0), 0});
                in.push_back({st.graph.kv_buf->base_addr + kv_s_off, make_tagged_addr(kTagKvVRead, 0), 0});
                in.push_back({st.graph.kv_buf->base_addr + kv_s_off + prep.kv_w_shift_p, make_tagged_addr(kTagKvKWrite, 0), 0});
                in.push_back({st.graph.kv_buf->base_addr + kv_s_off + prep.kv_w_shift_p, make_tagged_addr(kTagKvVWrite, 0), 0});
            }
        }
        return in;
    };

    auto is_sparse_fa = [&](size_t li) {
        return exec.use_qsa_sparse && !rank_g[0].layers[li].is_gdn && rank_g[0].layers[li].qsa.active;
    };

    auto push_next_layer_attn = [&](size_t r, size_t next_i) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& pl = (*plans)[r];
        if (next_i == pl.ple_layer_idx && pl.ple_cmd.storage.valid()) {
            MultiFullnetRequest preq;
            preq.inputs = make_layer_inputs(r, false, false, true, false);
            pl.ple_cmd.fill_request(preq);
            if (next_i > 0u || pl.c2c_bcast_inputs) preq.sccl = group.sccl_info(r);
            rs[r].rt->launch_async(preq);
            sc.stats.multi_fullnet_launches++;
        }
        const bool is_g = rank_g[r].layers[next_i].is_gdn;
        const bool fused_init_here = (next_i == 0u && pl.ple_layer_idx != 0u && pl.c2c_bcast_inputs);
        MultiFullnetRequest req;
        if (is_sparse_fa(next_i)) {
            req.inputs = make_layer_inputs(r, true, false, false, false);
            pl.qsa_pre_cmds[next_i].fill_request(req);
            if ((next_i > 0u && next_i != pl.ple_layer_idx) || fused_init_here) req.sccl = group.sccl_info(r);
        } else {
            req.inputs = make_layer_inputs(r, !is_g, is_g, false, true);
            pl.attn_cmds[next_i].fill_request(req);
            if ((next_i > 0u && next_i != pl.ple_layer_idx) || fused_init_here || !exec.ffn_only) {
                req.sccl = group.sccl_info(r);
            }
        }
        rs[r].rt->launch_async(req);
        sc.stats.multi_fullnet_launches++;
    };

    std::vector<uint16_t> k_raw_h;
    auto finish_sparse_fa_if_needed = [&](size_t li) {
        if (!is_sparse_fa(li)) return;
        // Both ranks ran qsa_pre_cmds[li]; sync both, score QSA on Rank 0, upload mask, launch qsa_post_cmds[li]!
        for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->sync();
        const auto& ql = rank_g[0].layers[li];
        const auto& pl0 = (*plans)[0];
        k_raw_h.resize(static_cast<size_t>(M) * gr0.idx_head_dim);
        const size_t kb = k_raw_h.size() * sizeof(uint16_t);
        const size_t roff = static_cast<size_t>(pl0.q4_base + pl0.hc.qsa_kraw);
        if (sc0.opt_mmap_ion && sc0.neuron_ion.is_mapped()) {
            sc0.neuron_ion.invalidate(roff, kb);
            std::memcpy(k_raw_h.data(), static_cast<const uint8_t*>(sc0.neuron_ion.map()) + roff, kb);
        } else {
            sc0.neuron_ion.download(k_raw_h.data(), kb, roff);
        }
        sc0.qsa_idx_mirrors[ql.qsa.idx_cache].last_pool_cells.clear();
        update_qsa_idx_cache_layer(sc0, ql, M, gr0.max_seq, gr0.n_kv_streams,
                                   k_raw_h.data(), gr0.host_idx_k_idxs.data(),
                                   gr0.host_new_pool_idxs.data(), gr0.host_new_pool_rep.data(),
                                   gr0.host_new_pool_pos.data(), gr0.n_new_pools, sc0.qsa_rope_table);
        const bool m0 = sc0.opt_mmap_ion && sc0.rope_mask_ion.is_mapped();
        if (pl0.c2c_bcast_qsa_mask) {
            // Fast 1x Rank-0 BF16 mask upload (8x less Host PCIe on TP=4: 16 MiB vs 4x32 MiB!),
            // followed by on-chip C2C broadcast + 4-core BF16->FP32 expansion in qsa_post_cmds.
            run_qsa_score_and_mask_rank0(sc0, rs[0].rt, gr0, ql, M, exec.qsa_n_kv, kv_bucket,
                                         exec.qsa_score_width, pl0.q4_base + pl0.hc.qsa_qidx, prep.hmask.data());
            const size_t mask_elems = static_cast<size_t>(M) * kv_bucket;
            const size_t mask_bf16_bytes = mask_elems * sizeof(uint16_t);
            if (m0) {
                auto* dst_b = reinterpret_cast<uint16_t*>(
                    static_cast<uint8_t*>(sc0.rope_mask_ion.map()) + pl0.qsa_mask_bf16_off);
                f32_to_bf16_vec(prep.hmask.data(), dst_b, mask_elems);
                sc0.rope_mask_ion.flush(static_cast<size_t>(pl0.qsa_mask_bf16_off), mask_bf16_bytes);
            } else {
                std::vector<uint16_t> hmask_bf16(mask_elems);
                f32_to_bf16_vec(prep.hmask.data(), hmask_bf16.data(), mask_elems);
                sc0.rope_mask_ion.upload(hmask_bf16.data(), mask_bf16_bytes,
                                         static_cast<size_t>(pl0.qsa_mask_bf16_off));
            }
        } else {
            float* mask_dst0 = m0 ? reinterpret_cast<float*>(
                                        static_cast<uint8_t*>(sc0.rope_mask_ion.map()) + pl0.rope.mask_off)
                                  : prep.hmask.data();
            run_qsa_score_and_mask_rank0(sc0, rs[0].rt, gr0, ql, M, exec.qsa_n_kv, kv_bucket,
                                         exec.qsa_score_width, pl0.q4_base + pl0.hc.qsa_qidx, mask_dst0);
            group.parallel_run([&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                const auto& pl = (*plans)[r];
                if (r == 0u && m0) {
                    sc.rope_mask_ion.flush(static_cast<size_t>(pl.rope.mask_off), prep.mask_bytes);
                } else if (sc.opt_mmap_ion && sc.rope_mask_ion.is_mapped()) {
                    std::memcpy(static_cast<uint8_t*>(sc.rope_mask_ion.map()) + pl.rope.mask_off,
                                mask_dst0, prep.mask_bytes);
                    sc.rope_mask_ion.flush(static_cast<size_t>(pl.rope.mask_off), prep.mask_bytes);
                } else {
                    sc.rope_mask_ion.upload(mask_dst0, prep.mask_bytes, static_cast<size_t>(pl.rope.mask_off));
                }
            });
        }
        for (size_t r = 0; r < n_ranks; ++r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& pl = (*plans)[r];
            MultiFullnetRequest post_req;
            post_req.inputs = make_layer_inputs(r, true, false, false, true);
            pl.qsa_post_cmds[li].fill_request(post_req);
            if (pl.c2c_bcast_qsa_mask || !exec.ffn_only) post_req.sccl = group.sccl_info(r);
            rs[r].rt->launch_async(post_req);
            sc.stats.multi_fullnet_launches++;
        }
        // Wait only for Rank 0 Router; peer ranks finish SharedExp_li in parallel with Host routing!
        rs[0].rt->sync();
    };

    const double hc_stage_ms = do_hc_prof ? (hc_now_ms() - hc_t_stage0) : 0.0;
    double hc_attn0_ms = 0.0, hc_qsa_ms = 0.0, hc_route_ms = 0.0;
    double hc_jit_ms = 0.0, hc_r1_ms = 0.0, hc_sync_ms = 0.0;
    uint32_t hc_shared_cnt = 0u, hc_wave3_cnt = 0u;
    // Kick off fused [C2C input/PLE bcast + HcInit + PLE_0/Layer-0 Attn] across all ranks
    const double hc_ta0 = do_hc_prof ? hc_now_ms() : 0.0;
    for (size_t r = 0; r < n_ranks; ++r) {
        push_next_layer_attn(r, 0u);
    }
    if (is_sparse_fa(0u)) {
        finish_sparse_fa_if_needed(0u);
    } else {
        rs[0].rt->sync();
    }
    if (do_hc_prof) hc_attn0_ms += hc_now_ms() - hc_ta0;

    auto same_hc_moe_layout_all_ranks = [&](size_t li) -> bool {
        if (n_ranks < 2u || env_flag("CV84X6_NO_TP_SHARED_JIT")) return false;
        const auto& pl0 = (*plans)[0];
        const auto& m0 = rs[0].graph.moe_w[li];
        auto sl_eq = [](const MoeSlicedWeightLayout& a, const MoeSlicedWeightLayout& b) {
            return a.n_slices == b.n_slices && a.slice_n == b.slice_n && a.lane_major == b.lane_major &&
                   a.p0_kb == b.p0_kb && a.p1_kb == b.p1_kb &&
                   a.w0_base == b.w0_base && a.w0_slice_stride == b.w0_slice_stride && a.w0_exp_stride == b.w0_exp_stride &&
                   a.w1_base == b.w1_base && a.w1_slice_stride == b.w1_slice_stride && a.w1_exp_stride == b.w1_exp_stride &&
                   a.q_base == b.q_base && a.q_slice_stride == b.q_slice_stride && a.q_exp_stride == b.q_exp_stride;
        };
        for (size_t r = 1u; r < n_ranks; ++r) {
            const auto& plr = (*plans)[r];
            const auto& mr = rs[r].graph.moe_w[li];
            if (pl0.neuron.total_bytes != plr.neuron.total_bytes ||
                pl0.neuron.norm != plr.neuron.norm ||
                pl0.neuron.hidden != plr.neuron.hidden ||
                pl0.moe_base != plr.moe_base ||
                pl0.moe.total_bytes != plr.moe.total_bytes ||
                pl0.moe.packed_in != plr.moe.packed_in ||
                pl0.moe.packed_swiglu != plr.moe.packed_swiglu ||
                pl0.moe.packed_out != plr.moe.packed_out ||
                pl0.moe.shexp_out != plr.moe.shexp_out ||
                pl0.moe.shexp_gate_f != plr.moe.shexp_gate_f) {
                return false;
            }
            if (rank_g[0].layers[li].moe.ffn_exp_size != rank_g[r].layers[li].moe.ffn_exp_size ||
                m0.group_size != mr.group_size ||
                m0.gate_bits != mr.gate_bits || m0.up_bits != mr.up_bits || m0.down_bits != mr.down_bits ||
                m0.gate_sym_zp != mr.gate_sym_zp || m0.up_sym_zp != mr.up_sym_zp || m0.down_sym_zp != mr.down_sym_zp ||
                m0.gate_w != mr.gate_w || m0.gate_q != mr.gate_q || m0.stride_gate != mr.stride_gate ||
                m0.up_w != mr.up_w || m0.up_q != mr.up_q || m0.stride_up != mr.stride_up ||
                m0.down_w != mr.down_w || m0.down_q != mr.down_q || m0.stride_down != mr.stride_down ||
                m0.has_shared != mr.has_shared || m0.has_shared_gate != mr.has_shared_gate ||
                !sl_eq(m0.gate_sliced, mr.gate_sliced) ||
                !sl_eq(m0.up_sliced, mr.up_sliced) ||
                !sl_eq(m0.down_sliced, mr.down_sliced)) {
                return false;
            }
        }
        return true;
    };

    auto build_hc_moe_pc = [&](size_t r, size_t li, const MoeRouteResult& route, bool upload_routes) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        const auto& rg = rank_g[r];
        const auto& pl = (*plans)[r];
        const auto& l = rg.layers[li];
        const auto& mw = rs[r].graph.moe_w[li];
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
        pc.offset_norm_x = pl.neuron.norm;
        pc.offset_hidden = pl.neuron.hidden;
        pc.offset_packed_in = pl.moe_base + pl.moe.packed_in;
        pc.offset_packed_swiglu = pl.moe_base + pl.moe.packed_swiglu;
        pc.offset_packed_out = pl.moe_base + pl.moe.packed_out;
        pc.offset_shexp_swiglu = pl.moe_base + pl.moe.shexp_swiglu;
        pc.offset_shexp_out = pl.moe_base + pl.moe.shexp_out;
        pc.offset_shexp_gate_f = pl.moe_base + pl.moe.shexp_gate_f;
        pc.emit_shared_expert = !(mw.has_shared && (r > 0u || pl.shexp_cmds[li].storage.valid()));
        pc.vectorize_scatter_64lane = prep.vec_s4;
        pc.cross_bucket_zero_bubble = prep.cb_zb;
        pc.fuse_residual_add = false;
        pc.emit_start_barrier = false;
        pc.emit_end_barrier = true;
        pc.base_msg_id = 0x18;
        if (upload_routes && prep.vec_s4) {
            upload_moe_routes(sc, route, pl.moe_base, pl.moe, pc);
        }
        return pc;
    };

    std::vector<MultiCoreCmdBuffer> rank_moe_cmds;
    rank_moe_cmds.reserve(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) rank_moe_cmds.emplace_back(rs[r].rt->topology());
    std::array<std::vector<uint8_t>, 3> shared_wave_pack_bufs;
    std::vector<float> rscores;

    for (size_t i = 0; i < n_layers; ++i) {
        const auto& l0 = rank_g[0].layers[i];
        const auto& pl0 = (*plans)[0];
        const auto& mw0 = rs[0].graph.moe_w[i];

        // 1. Launch static SharedExp_i on Rank 0 IMMEDIATELY (overlaps with QSA mirror + routing + Wave 0 JIT!)
        if (mw0.has_shared && pl0.shexp_cmds[i].storage.valid()) {
            MultiFullnetRequest sreq;
            sreq.inputs.push_back({sc0.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            sreq.inputs.push_back({rs[0].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            pl0.shexp_cmds[i].fill_request(sreq);
            rs[0].rt->launch_async(sreq);
            sc0.stats.multi_fullnet_launches++;
        }

        // 2. Update Host QSA mirror on dense FA layers (overlapped with SharedExp_i on NPU!)
        const double hc_tq0 = do_hc_prof ? hc_now_ms() : 0.0;
        if (!l0.is_gdn && l0.qsa.active && !exec.use_qsa_sparse) {
            k_raw_h.resize(static_cast<size_t>(M) * gr0.idx_head_dim);
            const size_t kb = k_raw_h.size() * sizeof(uint16_t);
            const size_t roff = static_cast<size_t>(pl0.q4_base + pl0.hc.qsa_kraw);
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
        }
        if (do_hc_prof) hc_qsa_ms += hc_now_ms() - hc_tq0;

        // 3. Route once on Host from Rank 0 router output
        const double hc_tr0 = do_hc_prof ? hc_now_ms() : 0.0;
        const uint32_t select_k = pl0.prefill_selection[i];
        const size_t sc_cnt = static_cast<size_t>(M) * (select_k ? (2u * select_k + 1u) : l0.moe.n_experts);
        const size_t rb = sc_cnt * sizeof(float);
        const float* scores_ptr = nullptr;
        if (sc0.opt_mmap_ion && sc0.router_ion.is_mapped()) {
            sc0.router_ion.invalidate(0, rb);
            scores_ptr = static_cast<const float*>(sc0.router_ion.map());
        } else {
            rscores.resize(sc_cnt);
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
        const MoeRouteResult route = select_k
                                         ? moe_route_selected(scores_ptr, M, rp, 2048u)
                                         : moe_route_tokens(scores_ptr, M, rp, probs_on_npu, bias_p, 2048u);
        if (do_hc_prof) hc_route_ms += hc_now_ms() - hc_tr0;

        // 4. Sharded MoE FFN (Single-Compile N-Rank Shared-JIT 3-Wave + zero-contention pack/DMA + TPU FIFO tail!)
        const bool do_wave_split = wave_split_en && (route.buckets.size() >= 16u);
        const bool do_3wave = do_wave_split && (route.buckets.size() >= 24u) && !env_flag("CV84X6_NO_TP_3WAVE");
        const bool r0_mmap_cmd = sc0.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD");
        const bool shared_jit = same_hc_moe_layout_all_ranks(i);
        if (do_hc_prof) {
            if (shared_jit) ++hc_shared_cnt;
            if (do_3wave) ++hc_wave3_cnt;
        }
        const uint32_t nc = rs[0].rt->num_cores();

        auto push_tail_for_rank = [&](size_t r) {
            if (i + 1u < n_layers) {
                push_next_layer_attn(r, i + 1u);
            } else {
                auto& sc = *ctx.multi_sub_ctxs[r];
                const auto& pl = (*plans)[r];
                MultiFullnetRequest lreq;
                lreq.inputs = {{sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0}};
                pl.last_combine_cmd.fill_request(lreq);
                lreq.sccl = group.sccl_info(r);
                rs[r].rt->launch_async(lreq);
                sc.stats.multi_fullnet_launches++;
            }
        };

        if (shared_jit) {
            const double hc_tjit0 = do_hc_prof ? hc_now_ms() : 0.0;
            auto pc = build_hc_moe_pc(0u, i, route, /*upload_routes=*/true);
            auto prep_peer_routes = [&](size_t r) {
                auto& scr = *ctx.multi_sub_ctxs[r];
                // Sync peer rank before writing its route tables / reusing packed wave ION from layer i-1.
                rs[r].rt->sync();
                if (prep.vec_s4) {
                    MoeFfnPrefillConfig pcr_tmp = pc;
                    upload_moe_routes(scr, route, (*plans)[r].moe_base, (*plans)[r].moe, pcr_tmp);
                }
            };

            struct SharedWaveMeta {
                std::array<size_t, kCoreNum> b_sz{}, g_sz{};
                std::array<int32_t, kCoreNum> b_cnt{}, g_cnt{};
                std::array<size_t, kCoreNum> bdc_off{}, gdma_off{};
                size_t total_pack = 0;
                bool packed = false;
            };
            auto compile_once_r0 = [&](int slot, const MoeFfnPrefillConfig& wpc,
                                       MultiFullnetRequest& out_r0, SharedWaveMeta& meta) {
                auto& cmd_tmp = rank_moe_cmds[0];
                if (r0_mmap_cmd) {
                    auto& bdc_pool = sc0.moe_prefill_bdc[slot];
                    auto& gdma_pool = sc0.moe_prefill_gdma[slot];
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
                    meta.packed = false;
                } else {
                    for (uint32_t c = 0; c < nc; ++c) cmd_tmp.core(c).unbind_external_buffers();
                    cmd_tmp.reset();
                    emit_moe_ffn_prefill_4core(cmd_tmp, wpc, route, /*finalize_in_workers=*/true);
                    size_t total_pack = 0;
                    for (uint32_t c = 0; c < nc; ++c) {
                        meta.b_sz[c] = cmd_tmp.core(c).bdc_size();
                        meta.g_sz[c] = cmd_tmp.core(c).gdma_size();
                        meta.b_cnt[c] = static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count());
                        meta.g_cnt[c] = static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count());
                        total_pack = align_up_sz(total_pack, 256u);
                        meta.bdc_off[c] = total_pack;
                        total_pack += meta.b_sz[c];
                        total_pack = align_up_sz(total_pack, 256u);
                        meta.gdma_off[c] = total_pack;
                        total_pack += meta.g_sz[c];
                    }
                    total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
                    meta.total_pack = total_pack;
                    auto& pbuf = shared_wave_pack_bufs[slot];
                    if (pbuf.size() < total_pack) pbuf.resize(total_pack);
                    uint8_t* dst = pbuf.data();
                    for (uint32_t c = 0; c < nc; ++c) {
                        std::memcpy(dst + meta.bdc_off[c], cmd_tmp.core(c).bdc_data(), meta.b_sz[c]);
                        std::memcpy(dst + meta.gdma_off[c], cmd_tmp.core(c).gdma_data(), meta.g_sz[c]);
                    }
                    meta.packed = true;
                    auto& packed_ion = sc0.moe_prefill_cmd_packed[slot];
                    sc0.ensure_ion(packed_ion, std::max<size_t>(total_pack, 256ULL * 1024ULL));
                    packed_ion.upload(dst, total_pack, 0);
                    const uint64_t cmd_base = packed_ion.device_addr();
                    out_r0 = MultiFullnetRequest{};
                    out_r0.num_cores = nc;
                    out_r0.inputs.push_back({sc0.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    out_r0.inputs.push_back({rs[0].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    for (uint32_t c = 0; c < nc; ++c) {
                        out_r0.bdc_cmd_addrs[c] = cmd_base + meta.bdc_off[c];
                        out_r0.gdma_cmd_addrs[c] = cmd_base + meta.gdma_off[c];
                        out_r0.cmd_groups[c].push_back(CmdGroupDesc{
                            meta.b_cnt[c], meta.g_cnt[c],
                            static_cast<uint32_t>(meta.b_sz[c]), static_cast<uint32_t>(meta.g_sz[c])});
                    }
                }
            };
            auto pack_wave_once = [&](int slot, SharedWaveMeta& meta, bool parallel_pack) {
                if (meta.packed) return;
                auto& bdc_pool0 = sc0.moe_prefill_bdc[slot];
                auto& gdma_pool0 = sc0.moe_prefill_gdma[slot];
                size_t total_pack = 0;
                for (uint32_t c = 0; c < nc; ++c) {
                    total_pack = align_up_sz(total_pack, 256u);
                    meta.bdc_off[c] = total_pack;
                    total_pack += meta.b_sz[c];
                    total_pack = align_up_sz(total_pack, 256u);
                    meta.gdma_off[c] = total_pack;
                    total_pack += meta.g_sz[c];
                }
                total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
                meta.total_pack = total_pack;
                auto& pbuf = shared_wave_pack_bufs[slot];
                if (pbuf.size() < total_pack) pbuf.resize(total_pack);
                uint8_t* dst = pbuf.data();
                if (parallel_pack && nc > 1u && total_pack >= 65536u) {
                    g_thread_pool().run_ncore(nc, [&](uint32_t c) {
                        std::memcpy(dst + meta.bdc_off[c], bdc_pool0[c].map(), meta.b_sz[c]);
                        std::memcpy(dst + meta.gdma_off[c], gdma_pool0[c].map(), meta.g_sz[c]);
                    });
                } else {
                    for (uint32_t c = 0; c < nc; ++c) {
                        std::memcpy(dst + meta.bdc_off[c], bdc_pool0[c].map(), meta.b_sz[c]);
                        std::memcpy(dst + meta.gdma_off[c], gdma_pool0[c].map(), meta.g_sz[c]);
                    }
                }
                meta.packed = true;
            };
            auto upload_and_build_peer = [&](size_t r, int slot, const SharedWaveMeta& meta,
                                             MultiFullnetRequest& out_r) {
                auto& scr = *ctx.multi_sub_ctxs[r];
                auto& packed_ion = scr.moe_prefill_cmd_packed[slot];
                scr.ensure_ion(packed_ion, std::max<size_t>(meta.total_pack, 256ULL * 1024ULL));
                packed_ion.upload(shared_wave_pack_bufs[slot].data(), meta.total_pack, 0);
                const uint64_t cmd_base = packed_ion.device_addr();
                out_r = MultiFullnetRequest{};
                out_r.num_cores = nc;
                out_r.inputs.push_back({scr.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                out_r.inputs.push_back({rs[r].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                for (uint32_t c = 0; c < nc; ++c) {
                    out_r.bdc_cmd_addrs[c] = cmd_base + meta.bdc_off[c];
                    out_r.gdma_cmd_addrs[c] = cmd_base + meta.gdma_off[c];
                    out_r.cmd_groups[c].push_back(CmdGroupDesc{
                        meta.b_cnt[c], meta.g_cnt[c],
                        static_cast<uint32_t>(meta.b_sz[c]), static_cast<uint32_t>(meta.g_sz[c])});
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
                compile_once_r0(0, w0, req0_r0, meta0);
                rs[0].rt->launch_async(req0_r0);
                sc0.stats.multi_fullnet_launches++;
                pack_wave_once(0, meta0, /*parallel_pack=*/false);

                MoeFfnPrefillConfig w1 = pc;
                w1.bucket_begin = s1; w1.bucket_end = s2;
                w1.emit_stage1_gather = false; w1.emit_shared_expert = false; w1.emit_stage4_scatter = false;
                MultiFullnetRequest req1_r0;
                SharedWaveMeta meta1;
                group.parallel_run([&](size_t r) {
                    if (r == 0u) {
                        compile_once_r0(1, w1, req1_r0, meta1);
                        rs[0].rt->launch_async(req1_r0);
                        sc0.stats.multi_fullnet_launches++;
                        pack_wave_once(1, meta1, /*parallel_pack=*/false);
                    } else {
                        prep_peer_routes(r);
                        MultiFullnetRequest req0_r;
                        upload_and_build_peer(r, 0, meta0, req0_r);
                        rs[r].rt->launch_async(req0_r);
                        ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                    }
                });

                MoeFfnPrefillConfig w2 = pc;
                w2.bucket_begin = s2; w2.bucket_end = n_bks;
                w2.emit_stage1_gather = false; w2.emit_shared_expert = false; w2.emit_stage4_scatter = true;
                MultiFullnetRequest req2_r0;
                SharedWaveMeta meta2;
                group.parallel_run([&](size_t r) {
                    if (r == 0u) {
                        compile_once_r0(2, w2, req2_r0, meta2);
                        rs[0].rt->launch_async(req2_r0);
                        sc0.stats.multi_fullnet_launches++;
                        push_tail_for_rank(0u);
                        pack_wave_once(2, meta2, /*parallel_pack=*/false);
                    } else {
                        MultiFullnetRequest req1_r;
                        upload_and_build_peer(r, 1, meta1, req1_r);
                        rs[r].rt->launch_async(req1_r);
                        ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                    }
                });

                group.parallel_run([&](size_t r) {
                    if (r == 0u) return;
                    MultiFullnetRequest req2_r;
                    upload_and_build_peer(r, 2, meta2, req2_r);
                    rs[r].rt->launch_async(req2_r);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                    push_tail_for_rank(r);
                });
            } else if (do_wave_split) {
                const uint32_t split_idx = static_cast<uint32_t>(
                    std::max<size_t>(2u, route.buckets.size() / wave_div));
                MoeFfnPrefillConfig w0 = pc;
                w0.bucket_begin = 0u; w0.bucket_end = split_idx;
                w0.emit_stage1_gather = true; w0.emit_stage4_scatter = false;
                MultiFullnetRequest req0_r0;
                SharedWaveMeta meta0;
                compile_once_r0(0, w0, req0_r0, meta0);
                rs[0].rt->launch_async(req0_r0);
                sc0.stats.multi_fullnet_launches++;
                pack_wave_once(0, meta0, /*parallel_pack=*/false);

                MoeFfnPrefillConfig w1 = pc;
                w1.bucket_begin = split_idx; w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
                w1.emit_stage1_gather = false; w1.emit_shared_expert = false; w1.emit_stage4_scatter = true;
                MultiFullnetRequest req1_r0;
                SharedWaveMeta meta1;
                group.parallel_run([&](size_t r) {
                    if (r == 0u) {
                        compile_once_r0(1, w1, req1_r0, meta1);
                        rs[0].rt->launch_async(req1_r0);
                        sc0.stats.multi_fullnet_launches++;
                        push_tail_for_rank(0u);
                        pack_wave_once(1, meta1, /*parallel_pack=*/false);
                    } else {
                        prep_peer_routes(r);
                        MultiFullnetRequest req0_r;
                        upload_and_build_peer(r, 0, meta0, req0_r);
                        rs[r].rt->launch_async(req0_r);
                        ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                    }
                });

                group.parallel_run([&](size_t r) {
                    if (r == 0u) return;
                    MultiFullnetRequest req1_r;
                    upload_and_build_peer(r, 1, meta1, req1_r);
                    rs[r].rt->launch_async(req1_r);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                    push_tail_for_rank(r);
                });
            } else {
                const int slot = static_cast<int>(i & 1u);
                MultiFullnetRequest req_r0;
                SharedWaveMeta meta;
                compile_once_r0(slot, pc, req_r0, meta);
                rs[0].rt->launch_async(req_r0);
                sc0.stats.multi_fullnet_launches++;
                push_tail_for_rank(0u);
                pack_wave_once(slot, meta, /*parallel_pack=*/true);

                group.parallel_run([&](size_t r) {
                    if (r == 0u) return;
                    prep_peer_routes(r);
                    MultiFullnetRequest req_r;
                    upload_and_build_peer(r, slot, meta, req_r);
                    rs[r].rt->launch_async(req_r);
                    ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                    push_tail_for_rank(r);
                });
            }
            if (do_hc_prof) hc_jit_ms += hc_now_ms() - hc_tjit0;

            const double hc_ts0 = do_hc_prof ? hc_now_ms() : 0.0;
            if (i + 1u < n_layers) {
                if (is_sparse_fa(i + 1u)) {
                    finish_sparse_fa_if_needed(i + 1u);
                } else {
                    rs[0].rt->sync();
                }
            } else {
                for (size_t rr = 0u; rr < n_ranks; ++rr) rs[rr].rt->sync();
            }
            if (do_hc_prof) hc_sync_ms += hc_now_ms() - hc_ts0;
        } else {
            const double hc_tj0 = do_hc_prof ? hc_now_ms() : 0.0;
            // Non-shared-JIT C2C path (N != 2 or CV84X6_NO_TP_SHARED_JIT=1)
            for (size_t rr = 1u; rr < n_ranks; ++rr) rs[rr].rt->sync();
            group.parallel_run([&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                auto& st = rs[r];
                auto pc = build_hc_moe_pc(r, i, route, /*upload_routes=*/true);
                MultiCoreCmdBuffer& mcmd = rank_moe_cmds[r];
                for (uint32_t c = 0; c < nc; ++c) mcmd.core(c).unbind_external_buffers();
                mcmd.reset();
                emit_moe_ffn_prefill_4core(mcmd, pc, route, /*finalize_in_workers=*/true);
                std::array<size_t, kCoreNum> bdc_off{}, gdma_off{};
                size_t total_pack = 0;
                for (uint32_t c = 0; c < nc; ++c) {
                    total_pack = align_up_sz(total_pack, 256u);
                    bdc_off[c] = total_pack;
                    total_pack += mcmd.core(c).bdc_size();
                    total_pack = align_up_sz(total_pack, 256u);
                    gdma_off[c] = total_pack;
                    total_pack += mcmd.core(c).gdma_size();
                }
                total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
                if (sc.host_cmd_pack_buf.size() < total_pack) sc.host_cmd_pack_buf.resize(total_pack);
                uint8_t* dst = sc.host_cmd_pack_buf.data();
                for (uint32_t c = 0; c < nc; ++c) {
                    std::memcpy(dst + bdc_off[c], mcmd.core(c).bdc_data(), mcmd.core(c).bdc_size());
                    std::memcpy(dst + gdma_off[c], mcmd.core(c).gdma_data(), mcmd.core(c).gdma_size());
                }
                const int slot = static_cast<int>(i & 1u);
                auto& packed_ion = sc.moe_prefill_cmd_packed[slot];
                sc.ensure_ion(packed_ion, std::max<size_t>(total_pack, 256ULL * 1024ULL));
                packed_ion.upload(dst, total_pack, 0);
                MultiFullnetRequest mreq;
                mreq.num_cores = nc;
                mreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                mreq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                const uint64_t cmd_base = packed_ion.device_addr();
                for (uint32_t c = 0; c < nc; ++c) {
                    mreq.bdc_cmd_addrs[c] = cmd_base + bdc_off[c];
                    mreq.gdma_cmd_addrs[c] = cmd_base + gdma_off[c];
                    mreq.cmd_groups[c].push_back(CmdGroupDesc{
                        static_cast<int32_t>(mcmd.core(c).bdc_cmd_count()),
                        static_cast<int32_t>(mcmd.core(c).gdma_cmd_count()),
                        static_cast<uint32_t>(mcmd.core(c).bdc_size()),
                        static_cast<uint32_t>(mcmd.core(c).gdma_size())});
                }
                st.rt->launch_async(mreq);
                sc.stats.multi_fullnet_launches++;
                push_tail_for_rank(r);
                st.rt->sync();
            });
            if (i + 1u < n_layers && is_sparse_fa(i + 1u)) {
                finish_sparse_fa_if_needed(i + 1u);
            }
            if (do_hc_prof) hc_r1_ms += hc_now_ms() - hc_tj0;
        }
    }

    const double hc_thead0 = do_hc_prof ? hc_now_ms() : 0.0;
    // Final HcHead + Sharded LM Head for g.n_outputs rows
    if (g.n_outputs > 0 && g.hc_head.active && g.has_lm_head) {
        const uint32_t n_out = g.n_outputs;
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const auto& rg = rank_g[r];
            const auto& pl = (*plans)[r];
            if (!exec.outids_identity && g.inp_out_ids != nullptr && !ctx.host_outids_buf.empty() && n_out <= M) {
                const size_t row_bytes = static_cast<size_t>(rg.hc_mult) * rg.hidden_size * sizeof(uint16_t);
                std::vector<uint8_t> cropped(static_cast<size_t>(n_out) * row_bytes);
                const size_t base = static_cast<size_t>(pl.q4_base + pl.hc.hc_res);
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
            hmc.M = n_out; hmc.has_inject = false; hmc.skip_grouped_rmsnorm = false;
            hmc.tag_act = kTagActNeuron;
            hmc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
            hmc.offset_xn = pl.q4_base + pl.hc.hc_xn;
            hmc.offset_lo = pl.q4_base + pl.hc.hc_lo;
            hmc.offset_gate = pl.q4_base + pl.hc.hc_gate;
            hmc.offset_mixed = pl.neuron.norm;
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
            lm.M = n_out; lm.K = rg.hidden_size; lm.N = rg.vocab_size;
            lm.group_size = hmeta.group_size; lm.weight_bits = hmeta.weight_bits;
            lm.sym_zp_bf16 = hmeta.sym_zp_bf16;
            lm.tag_input = kTagActNeuron; lm.offset_input = pl.neuron.norm;
            lm.tag_output = kTagLogitsOut; lm.offset_output = 0;
            lm.tag_weight = kTagLayerWeights; lm.tag_scale_zp = kTagLayerWeights;
            lm.offset_weight = hmeta.w_offset; lm.offset_scale_zp = hmeta.q_offset;
            lm.emit_barriers = true; lm.start_msg_id = 0x20;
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
    if (do_hc_prof) {
        const double hc_head_ms = hc_now_ms() - hc_thead0;
        std::fprintf(stderr,
                     "[cv84x6-tp-hc-prof] M=%u kv=%u sparse=%d csuf=%d sel=%u shared=%u/%zu w3=%u: "
                     "pre=%.2fms stage=%.2fms attn0=%.2fms qsa=%.2fms route=%.2fms jit=%.2fms sync=%.2fms head=%.2fms fallback=%.2fms\n",
                     M, kv_bucket, exec.use_qsa_sparse ? 1 : 0, prep.fa_causal_suffix ? 1 : 0,
                     (*plans)[0].prefill_selection[0],
                     hc_shared_cnt, n_layers, hc_wave3_cnt,
                     hc_pre_ms, hc_stage_ms, hc_attn0_ms, hc_qsa_ms, hc_route_ms,
                     hc_jit_ms, hc_sync_ms, hc_head_ms, hc_r1_ms);
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace

ggml_status execute_tp_hc_prefill(TpHcExecContext& exec) {
    auto& ctx = exec.ctx;
    auto& group = exec.group;
    const auto& g = exec.g;
    auto& rs = exec.rs;
    auto& sc0 = *ctx.multi_sub_ctxs[0];
    const auto& gr0 = rs[0].graph;
    const size_t n_ranks = exec.n_ranks;
    const uint32_t M = exec.M;
    const uint32_t kv_bucket = exec.kv_bucket;

    TpHcPrefillPrepared prep;

    // Build FA KV write runs from sc0.host_kidxs_buf
    for (uint32_t m = 0; m < M;) {
        const uint64_t cell0 = static_cast<uint64_t>(sc0.host_kidxs_buf[m]);
        uint32_t len = 1u;
        while (m + len < M &&
               static_cast<uint64_t>(sc0.host_kidxs_buf[m + len]) == cell0 + len &&
               ((cell0 % gr0.max_seq) + len) < gr0.max_seq) {
            ++len;
        }
        prep.fa_runs.push_back(KvWriteRun{m, len, cell0 % gr0.max_seq});
        m += len;
    }
    prep.linear_write = exec.all_same_stream && prep.fa_runs.size() == 1u &&
                        prep.fa_runs[0].tok_start == 0u && prep.fa_runs[0].tok_len == M;
    prep.equal_ms = false;
    if (!exec.all_same_stream && rs[0].history.gdn_n_seqs >= 2u &&
        rs[0].history.gdn_n_seqs <= GqaAttentionConfig::kMaxTagStreams &&
        (M % rs[0].history.gdn_n_seqs) == 0u) {
        const uint32_t n_tps = M / rs[0].history.gdn_n_seqs;
        prep.equal_ms = true;
        for (uint32_t s = 0; s < rs[0].history.gdn_n_seqs && prep.equal_ms; ++s) {
            const uint64_t c0 = static_cast<uint64_t>(sc0.host_kidxs_buf[s * n_tps]);
            if ((c0 % gr0.max_seq) + n_tps > gr0.max_seq) { prep.equal_ms = false; break; }
            for (uint32_t t = 1u; t < n_tps; ++t) {
                if (static_cast<uint64_t>(sc0.host_kidxs_buf[s * n_tps + t]) != c0 + t) {
                    prep.equal_ms = false; break;
                }
            }
        }
    }
    if (!exec.all_same_stream && !prep.equal_ms) {
        if (ctx.debug) std::fprintf(stderr, "[cv84x6-tp-hc] reject: non-equal multi-stream Path B M=%u\n", M);
        return GGML_STATUS_FAILED;
    }

    prep.use_c2c_prefill = (M > 1u) && (n_ranks == 2u || n_ranks == 4u) && group.c2c_allreduce_ready() &&
                           (prep.linear_write || prep.equal_ms) && (!exec.use_qsa_sparse || kv_bucket <= 16384u) &&
                           !env_flag("CV84X6_NO_TP_C2C_PREFILL");
    prep.fa_causal_suffix =
        prep.use_c2c_prefill && !exec.use_qsa_sparse && prep.linear_write &&
        is_qsa_dense_causal_suffix(gr0, sc0.host_kidxs_buf.data(), exec.qsa_n_kv, M, kv_bucket,
                                   static_cast<uint32_t>(prep.fa_runs[0].cell_offset));

    const uint32_t half_R = gr0.rotary_dim / 2u;
    prep.hcos.resize(static_cast<size_t>(M) * half_R);
    prep.hsin.resize(static_cast<size_t>(M) * half_R);
    compute_ggml_rope_cos_sin_fast(sc0.llm_rope_table, sc0.host_pos_buf.data(), M, prep.hcos.data(), prep.hsin.data());
    if (exec.use_qsa_sparse) {
        prep.hmask.assign(static_cast<size_t>(M) * kv_bucket, -1e9f);
        prepare_qsa_pool_mask_rank0(sc0, gr0, M, exec.qsa_score_width);
    } else if (prep.fa_causal_suffix) {
        constexpr size_t kDiagFloats =
            static_cast<size_t>(GqaAttentionConfig::kMaskTile) * GqaAttentionConfig::kMaskTile;
        prep.hmask.resize(kDiagFloats);
        detail::fill_diagonal_mask(prep.hmask.data());
    } else {
        prep.hmask.assign(static_cast<size_t>(M) * kv_bucket, -1e9f);
        build_qsa_dense_mask(gr0, sc0, exec.qsa_n_kv, M, kv_bucket, prep.hmask.data());
    }

    prep.in_bytes = static_cast<size_t>(M) * g.hidden_size * sizeof(uint16_t);
    prep.ple_bytes = exec.host_ple_bf16.size() * sizeof(uint16_t);
    prep.cs_bytes = prep.hcos.size() * sizeof(float);
    prep.mask_bytes = prep.hmask.size() * sizeof(float);
    prep.kv_w_shift_p = prep.linear_write ? (prep.fa_runs[0].cell_offset * gr0.head_dim * 2ULL) : 0ULL;
    prep.ms_tps = prep.equal_ms ? (M / rs[0].history.gdn_n_seqs) : 0u;
    prep.vec_s4 = (M >= 8u) && !env_flag("CV84X6_MOE_NO_VEC_SCATTER") && !env_flag("CV84X6_MOE_NO_BATCH_SCATTER");
    prep.cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZB");

    if (prep.use_c2c_prefill) {
        return execute_tp_hc_prefill_c2c(exec, prep);
    }

    return execute_tp_hc_prefill_host(exec, prep);
}

#endif

} // namespace cv84x6::backend
