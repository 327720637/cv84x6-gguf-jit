// SPDX-License-Identifier: Apache-2.0
#include "tp_hc_internal.hpp"
#include "backend/conversion.hpp"
#include "backend/sequence.hpp"
#include "backend/tensor.hpp"
#include "backend/workers.hpp"
#include "embedding_rows.hpp"
#include "recurrent_move.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <vector>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

ggml_status execute_tp_hc(BackendContext& ctx,
                          MultiDeviceGroup& group,
                          const MatchedLlmGraph& g,
                          const std::vector<MatchedLlmGraph>& rank_g,
                          bool ffn_only) {
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    const size_t n_layers = g.layers.size();
    const uint32_t M = g.M;
    if (n_ranks < 2u || n_layers == 0 || M == 0) return GGML_STATUS_FAILED;
    const bool hc_prof_top = env_flag("CV84X6_MOE_PROFILE");
    const double hc_t_entry = hc_prof_top
                                  ? std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count()
                                  : 0.0;

    auto& tp_hc_cache = ensure_tp_hc_cache(ctx);
    TpHcExecContext exec{ctx, group, g, rank_g, ffn_only, n_ranks, n_layers, M, hc_t_entry, tp_hc_cache,
                         std::vector<TpHcRankState>(n_ranks), 0u, {}, false, 0u, 0u, true, false, 0u, 64u,
                         false, false, false};
    auto& rs = exec.rs;

    // 1. Resolve weights, auxiliary packs, and host batch metadata across ranks
    bool setup_ok = true;
    for (size_t r = 0; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        rs[r].rt = sc.dev_ctx->ensure_runtime();
        rs[r].wbuf = find_buffer(rank_g[r].layers[0].attn_norm_w->buffer);
        if (!rs[r].rt || !rs[r].wbuf || !rs[r].graph.resolve(rank_g[r], rs[r].wbuf)) {
            setup_ok = false;
            break;
        }
        rs[r].aux = &ensure_moe_aux_pack(rs[r].wbuf, *rs[r].rt, rank_g[r]);
        rs[r].aux_base = rs[r].aux->aux_ion.device_addr();
    }
    if (!setup_ok) {
        if (ctx.debug) std::fprintf(stderr, "[cv84x6-tp-hc] reject: setup_ok=0\n");
        return GGML_STATUS_FAILED;
    }

    auto& sc0 = *ctx.multi_sub_ctxs[0];
    if (!rs[0].graph.stage(sc0, rank_g[0])) {
        if (ctx.debug) std::fprintf(stderr, "[cv84x6-tp-hc] reject: graph.stage failed\n");
        return GGML_STATUS_FAILED;
    }
    for (size_t r = 1; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        sync_host_batch_to_sub_ctx(sc0, sc);
        rs[r].graph.max_seq = rs[0].graph.max_seq;
        rs[r].graph.n_kv_streams = rs[0].graph.n_kv_streams;
        rs[r].graph.kv_stream_bytes =
            static_cast<uint64_t>(rs[r].graph.first_fa->n_kv_heads) * rs[r].graph.max_seq *
            rs[r].graph.first_fa->head_dim * 2ULL;
        rs[r].graph.n_pool = rs[0].graph.n_pool;
        rs[r].graph.n_new_pools = rs[0].graph.n_new_pools;
        rs[r].graph.host_idx_k_idxs = rs[0].graph.host_idx_k_idxs;
        rs[r].graph.host_pool_cells = rs[0].graph.host_pool_cells;
        rs[r].graph.host_pool_idxs = rs[0].graph.host_pool_idxs;
        rs[r].graph.host_pool_mask_f16 = rs[0].graph.host_pool_mask_f16;
        rs[r].graph.host_tail_idxs = rs[0].graph.host_tail_idxs;
        rs[r].graph.host_new_pool_idxs = rs[0].graph.host_new_pool_idxs;
        rs[r].graph.host_new_pool_rep = rs[0].graph.host_new_pool_rep;
        rs[r].graph.host_new_pool_pos = rs[0].graph.host_new_pool_pos;
    }

    // 2. Prepare GDN/PLE recurrent state shadows on every rank in parallel
    std::vector<uint8_t> hist_ok(n_ranks, 1u);
    group.parallel_run([&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        auto& st = rs[r];
        const auto& rg = rank_g[r];
        auto& h = st.history;
        h.gdn_conv4_layer_offs.resize(n_layers, 0ULL);
        if (st.graph.n_gdn_layers > 0) {
            h.gdn_n_seqs = st.graph.first_gdn->gdn_n_seqs;
            h.gdn_rs_head = st.graph.first_gdn->gdn_rs_head;
            const uint32_t gdn_n_rows =
                static_cast<uint32_t>(std::max<int64_t>(1, st.graph.first_gdn->gdn_ssm_states_all->ne[1]));
            h.gdn_rec_slot_bytes = static_cast<uint64_t>(st.graph.first_gdn->gdn_ssm_states_all->nb[1]);
            h.gdn_conv4_slot_bytes = align_up_sz(4ULL * st.graph.gdn_conv_dim * sizeof(float), 4096u);
            const size_t per_layer_conv4 = static_cast<size_t>(gdn_n_rows) * h.gdn_conv4_slot_bytes;
            const size_t total_conv4 = st.graph.n_gdn_layers * per_layer_conv4;
            if (h.gdn_rs_head + h.gdn_n_seqs > gdn_n_rows) {
                hist_ok[r] = 0u;
                return;
            }
            bool shadow_zeroed = false;
            {
                std::lock_guard<std::mutex> lk(st.graph.rec_buf->mu);
                if (sc.opt_mmap_ion && !st.graph.rec_buf->ion.is_mapped()) {
                    st.graph.rec_buf->ion.map();
                }
                if (!st.graph.rec_buf->gdn_conv4_shadow.valid() ||
                    st.graph.rec_buf->gdn_conv4_shadow.size() < total_conv4) {
                    st.graph.rec_buf->gdn_conv4_shadow = st.rt->alloc_ion(total_conv4);
                    if (sc.opt_mmap_ion) st.graph.rec_buf->gdn_conv4_shadow.map();
                    st.graph.rec_buf->gdn_conv4_shadow.zero();
                    shadow_zeroed = true;
                } else if (sc.opt_mmap_ion && !st.graph.rec_buf->gdn_conv4_shadow.is_mapped()) {
                    st.graph.rec_buf->gdn_conv4_shadow.map();
                }
                h.gdn_conv4_base = st.graph.rec_buf->gdn_conv4_shadow.device_addr();
                size_t gi = 0;
                for (size_t i = 0; i < n_layers; ++i) {
                    if (!rg.layers[i].is_gdn) continue;
                    const auto& l = rg.layers[i];
                    const uint64_t off = gi * per_layer_conv4;
                    h.gdn_conv4_layer_offs[i] = off;
                    const uint64_t r_boff = st.graph.rec_buf->offset_of(l.gdn_conv_states_all);
                    st.graph.rec_buf->gdn_conv4_offsets[r_boff] = off;
                    if (st.graph.rec_buf->gdn_conv_layouts.find(r_boff) ==
                        st.graph.rec_buf->gdn_conv_layouts.end()) {
                        GdnConvTensorLayout gcl;
                        gcl.base_off = r_boff;
                        gcl.r_row_bytes = static_cast<uint64_t>(l.gdn_conv_states_all->nb[1]);
                        gcl.end_off = r_boff + static_cast<uint64_t>(gdn_n_rows) * gcl.r_row_bytes;
                        gcl.shadow_base_off = off;
                        gcl.shadow_slot_bytes = h.gdn_conv4_slot_bytes;
                        gcl.conv_dim = st.graph.gdn_conv_dim;
                        gcl.n_rows = gdn_n_rows;
                        st.graph.rec_buf->gdn_conv_layouts[r_boff] = gcl;
                    }
                    if (!env_flag("CV84X6_GDN_FP32_STATE")) {
                        const uint64_t s_boff = st.graph.rec_buf->offset_of(l.gdn_ssm_states_all);
                        if (st.graph.rec_buf->gdn_rec_layouts.find(s_boff) ==
                            st.graph.rec_buf->gdn_rec_layouts.end()) {
                            GdnRecTensorLayout grl;
                            grl.base_off = s_boff;
                            grl.r_row_bytes = h.gdn_rec_slot_bytes;
                            grl.end_off = s_boff + static_cast<uint64_t>(gdn_n_rows) * h.gdn_rec_slot_bytes;
                            grl.n_rows = gdn_n_rows;
                            st.graph.rec_buf->gdn_rec_layouts[s_boff] = grl;
                        }
                    }
                    ++gi;
                }
                if (st.graph.first_ple != nullptr) {
                    h.ple_conv_slot_bytes = align_up_sz(
                        static_cast<size_t>(st.graph.ple_hist) * rg.hc_mult * rg.hidden_size * sizeof(float), 4096u);
                    const size_t total_ple = static_cast<size_t>(gdn_n_rows) * h.ple_conv_slot_bytes;
                    if (!st.graph.rec_buf->ple_conv_shadow.valid() ||
                        st.graph.rec_buf->ple_conv_shadow.size() < total_ple) {
                        st.graph.rec_buf->ple_conv_shadow = st.rt->alloc_ion(total_ple);
                        if (sc.opt_mmap_ion) st.graph.rec_buf->ple_conv_shadow.map();
                        st.graph.rec_buf->ple_conv_shadow.zero();
                        shadow_zeroed = true;
                    }
                    h.ple_conv_base = st.graph.rec_buf->ple_conv_shadow.device_addr();
                    const uint64_t p_boff = st.graph.rec_buf->offset_of(st.graph.first_ple->ple.ple_conv_states_all);
                    if (st.graph.rec_buf->ple_conv_layouts.find(p_boff) ==
                        st.graph.rec_buf->ple_conv_layouts.end()) {
                        GdnConvTensorLayout pcl;
                        pcl.base_off = p_boff;
                        pcl.r_row_bytes = static_cast<uint64_t>(st.graph.first_ple->ple.ple_conv_states_all->nb[1]);
                        pcl.end_off = p_boff + static_cast<uint64_t>(gdn_n_rows) * pcl.r_row_bytes;
                        pcl.shadow_base_off = 0;
                        pcl.shadow_slot_bytes = h.ple_conv_slot_bytes;
                        pcl.conv_dim = rg.hc_mult * rg.hidden_size;
                        pcl.n_rows = gdn_n_rows;
                        st.graph.rec_buf->ple_conv_layouts[p_boff] = pcl;
                    }
                }
            }
            if (shadow_zeroed) {
                st.rt->sync_all();
            }
            if (!sync_recurrent_states(sc, *st.rt, *st.graph.rec_buf, rg, *st.graph.first_gdn, gdn_n_rows,
                                       h.gdn_conv4_slot_bytes, false, h.ple_conv_slot_bytes)) {
                hist_ok[r] = 0u;
                return;
            }
        }
        h.gdn_conv4_run_base = h.gdn_conv4_base + static_cast<uint64_t>(h.gdn_rs_head) * h.gdn_conv4_slot_bytes;
        h.gdn_rec_run_base = (st.graph.rec_buf ? st.graph.rec_buf->base_addr : 0ULL) +
                             static_cast<uint64_t>(h.gdn_rs_head) * h.gdn_rec_slot_bytes;
        h.ple_conv_run_base = h.ple_conv_base + static_cast<uint64_t>(h.gdn_rs_head) * h.ple_conv_slot_bytes;
    });
    for (size_t r = 0; r < hist_ok.size(); ++r) {
        if (!hist_ok[r]) {
            if (ctx.debug) std::fprintf(stderr, "[cv84x6-tp-hc] reject: sync_recurrent_states failed rank=%zu\n", r);
            return GGML_STATUS_FAILED;
        }
    }

    // 3. Stage input token embeddings + PLE embeddings (using ION-resident PLE cache when available!)
    GgmlType embd_gt{};
    const bool use_fused_get_rows =
        ctx.opt_fused_get_rows && g.has_fused_get_rows &&
        g.tok_embd_weight != nullptr && g.tok_embd_ids != nullptr &&
        (g.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_weight->buffer)) &&
        g.tok_embd_weight->data != nullptr && ggml_is_contiguous(g.tok_embd_weight) &&
        map_ggml_embd_type(g.tok_embd_weight->type, embd_gt);

    ctx.host_bf16_in.resize(static_cast<size_t>(M) * g.hidden_size);
    if (use_fused_get_rows) {
        const int32_t* tok_ids_ptr = nullptr;
        if ((g.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_ids->buffer)) &&
            g.tok_embd_ids->data != nullptr) {
            tok_ids_ptr = static_cast<const int32_t*>(g.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(M);
            if (!read_tensor_to_host(g.tok_embd_ids, ctx.host_tok_ids_buf.data(), M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            tok_ids_ptr = ctx.host_tok_ids_buf.data();
        }
        dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, M,
                                  g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
        ctx.stats.fused_get_rows_hits++;
    } else {
        const size_t inp_elems = static_cast<size_t>(M) * g.hidden_size;
        if ((g.input_embd->buffer == nullptr || ggml_backend_buffer_is_host(g.input_embd->buffer)) &&
            g.input_embd->data != nullptr) {
            f32_to_bf16_vec(static_cast<const float*>(g.input_embd->data), ctx.host_bf16_in.data(), inp_elems);
        } else {
            ctx.host_f32_in.resize(inp_elems);
            if (!read_tensor_to_host(g.input_embd, ctx.host_f32_in.data(), inp_elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), inp_elems);
        }
    }

    exec.ple_emb_dim = g.has_ple ? g.ple_n_heads * g.ple_head_dim : 0u;
    if (g.has_ple && g.ple_table_w != nullptr && g.ple_rows_ids != nullptr) {
        GgmlType ple_gt{};
        if (!map_ggml_embd_type(g.ple_table_w->type, ple_gt) || g.ple_table_w->data == nullptr) {
            return GGML_STATUS_FAILED;
        }
        std::vector<int32_t> ple_rows(static_cast<size_t>(M) * g.ple_n_heads);
        if (!read_tensor_to_host(g.ple_rows_ids, ple_rows.data(), ple_rows.size() * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        exec.host_ple_bf16.resize(static_cast<size_t>(M) * exec.ple_emb_dim);
        if (g.ple_table_w->ne[0] != g.ple_head_dim) return GGML_STATUS_FAILED;
        if (tp_hc_cache.ple_ion.ensure_loaded(ctx, g.ple_table_w)) {
            tp_hc_cache.ple_ion.gather_rows(ple_gt, ple_rows.data(), static_cast<uint32_t>(ple_rows.size()),
                                            g.ple_head_dim, g.ple_table_scale, exec.host_ple_bf16.data());
        } else {
            detail::gather_embedding_rows(g_thread_pool(), static_cast<const uint8_t*>(g.ple_table_w->data),
                                          g.ple_table_w->ne[1], g.ple_table_w->nb[1], ple_gt, ple_rows.data(),
                                          static_cast<uint32_t>(ple_rows.size()), g.ple_head_dim,
                                          g.ple_table_scale, exec.host_ple_bf16.data(), !env_flag("CV84X6_NO_ROW_REUSE"));
        }
    }

    ctx.host_outids_buf.clear();
    if (g.inp_out_ids != nullptr && g.n_outputs != 0) {
        ctx.host_outids_buf.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_out_ids, ctx.host_outids_buf.data(), g.n_outputs * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
    }
    exec.outids_identity = (g.n_outputs == M);
    if (exec.outids_identity && !ctx.host_outids_buf.empty()) {
        if (ctx.host_outids_buf.size() != M) {
            exec.outids_identity = false;
        } else {
            for (uint32_t m = 0; m < M; ++m) {
                if (ctx.host_outids_buf[m] != static_cast<int32_t>(m)) {
                    exec.outids_identity = false;
                    break;
                }
            }
        }
    }

    // 4. Visibility & QSA sparse threshold
    const auto& gr0 = rs[0].graph;
    const ggml_tensor* fa_kv_view = gr0.first_fa ? gr0.first_fa->k_cache_view : nullptr;
    exec.qsa_n_kv =
        (fa_kv_view != nullptr && fa_kv_view->ne[1] > 0)
            ? std::min<uint32_t>(static_cast<uint32_t>(fa_kv_view->ne[1]), gr0.max_seq)
            : gr0.max_seq;
    exec.strm0 = static_cast<uint32_t>(static_cast<uint64_t>(sc0.host_kidxs_buf[0]) / gr0.max_seq);
    exec.all_same_stream = true;
    uint32_t max_active_col = 0;
    for (uint32_t m = 0; m < M; ++m) {
        const uint64_t cell = static_cast<uint64_t>(sc0.host_kidxs_buf[m]);
        if (static_cast<uint32_t>(cell / gr0.max_seq) != exec.strm0) exec.all_same_stream = false;
        max_active_col = std::max(max_active_col, static_cast<uint32_t>(cell % gr0.max_seq));
    }
    uint32_t max_visible_pools = 0;
    if (gr0.n_qsa_layers > 0) {
        std::vector<uint8_t> visited(M > 1u ? gr0.n_pool : 0u, 0u);
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t vis = 0;
            const uint16_t* pmrow = gr0.host_pool_mask_f16.data() + static_cast<size_t>(m) * gr0.n_pool;
            for (uint32_t p = 0; p < gr0.n_pool; ++p) {
                if (f16_to_f32(pmrow[p]) > -1e4f) {
                    ++vis;
                    if (!visited.empty()) {
                        if (visited[p]) continue;
                        visited[p] = 1;
                    }
                    for (uint32_t j = 0; j < gr0.qsa_kpool; ++j) {
                        const int32_t c = gr0.host_pool_idxs[static_cast<size_t>(p) * gr0.qsa_kpool + j];
                        if (c >= 0 && static_cast<uint32_t>(c) < exec.qsa_n_kv) {
                            max_active_col = std::max(max_active_col, static_cast<uint32_t>(c));
                        }
                    }
                }
            }
            max_visible_pools = std::max(max_visible_pools, vis);
            const int32_t* trow = gr0.host_tail_idxs.data() + static_cast<size_t>(m) * (gr0.qsa_kpool - 1u);
            for (uint32_t j = 0; j < gr0.qsa_kpool - 1u; ++j) {
                const int32_t c = trow[j];
                if (c >= 0 && static_cast<uint32_t>(c) < exec.qsa_n_kv) {
                    max_active_col = std::max(max_active_col, static_cast<uint32_t>(c));
                }
            }
        }
    }
    const uint32_t top_k_pools = (gr0.qsa_kpool > 0) ? (gr0.qsa_top_k / gr0.qsa_kpool) : 0u;
    exec.use_qsa_sparse = (gr0.n_qsa_layers > 0) && (max_visible_pools > top_k_pools);
    if (exec.use_qsa_sparse && !exec.all_same_stream) {
        if (ctx.debug) {
            std::fprintf(stderr, "[cv84x6-tp-hc] reject: use_qsa_sparse with multi-stream M=%u\n", M);
        }
        return GGML_STATUS_FAILED;
    }
    exec.qsa_score_width = exec.use_qsa_sparse ? align_up(gr0.n_pool, 64u) : 0u;

    exec.kv_bucket = choose_kv_bucket(max_active_col + 1u, gr0.max_seq);
    exec.is_batched_decode =
        M >= 2u && M <= GqaAttentionConfig::kMaxTagStreams &&
        rs[0].history.gdn_n_seqs == M && g.hc_head.active && g.has_lm_head && exec.outids_identity &&
        !env_flag("CV84X6_NO_BATCHED_1LAUNCH");
    exec.is_m1_decode =
        M == 1u && g.hc_head.active && g.has_lm_head && g.n_outputs == 1u && exec.outids_identity;

    // Check hardware gather eligibility across all ranks (supports both lane-major sliced and strided!)
    exec.all_gather_ok = (exec.is_m1_decode || exec.is_batched_decode) && !env_flag("CV84X6_MOE_HOST_ROUTE") &&
                         !env_flag("CV84X6_NO_HC_GATHER") && n_layers <= 64u &&
                         parse_moe_decode_mode() == MoeDecodeMode::ZeroBubble;
    if (exec.all_gather_ok) {
        for (size_t r = 0; r < n_ranks && exec.all_gather_ok; ++r) {
            rs[r].views.resize(n_layers);
            for (size_t i = 0; i < n_layers; ++i) {
                const auto& w = rs[r].graph.moe_w[i];
                const auto& m = rank_g[r].layers[i].moe;
                const uint32_t h = rank_g[r].hidden_size, n = m.ffn_exp_size;
                const bool all_sliced = w.gate_sliced.enabled() && w.up_sliced.enabled() && w.down_sliced.enabled();
                const bool any_sliced = w.gate_sliced.enabled() || w.up_sliced.enabled() || w.down_sliced.enabled();
                if (rs[r].aux->layers[i].has_exp_probs_b || m.gating_func != MoeGatingFunc::Softmax ||
                    m.norm_eps != 0 || m.clamp_min * m.n_experts > 0.5f || (any_sliced && !all_sliced)) {
                    exec.all_gather_ok = false;
                    break;
                }
                if (all_sliced) {
                    rs[r].views[i].scale = 1u;
                    rs[r].views[i].projections = {{w.gate_sliced, w.up_sliced, w.down_sliced}};
                } else if (!detail::ExpertGatherView::plan({{
                               {n, h, w.gate_bits, w.gate_sym_zp, w.gate_w, w.gate_q, w.stride_gate},
                               {n, h, w.up_bits, w.up_sym_zp, w.up_w, w.up_q, w.stride_up},
                               {h, n, w.down_bits, w.down_sym_zp, w.down_w, w.down_q, w.stride_down}}},
                               m.n_experts, w.group_size, rs[r].views[i])) {
                    exec.all_gather_ok = false;
                    break;
                }
            }
            rs[r].gather_ok = exec.all_gather_ok;
        }
    }

    ctx.begin_logits_generation();

    // Path A: Fused C2C=1 Decode (1-Launch dense, or QSA-segmented sparse!)
    if (exec.all_gather_ok && group.c2c_allreduce_ready() && (!exec.use_qsa_sparse || !exec.is_batched_decode)) {
        return execute_tp_hc_decode(exec);
    }

    // Path B: General TP Prefill (M > 1) and C2C=0 Decode
    return execute_tp_hc_prefill(exec);
}

#endif

} // namespace cv84x6::backend
