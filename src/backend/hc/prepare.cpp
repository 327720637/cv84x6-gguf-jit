#include "request.hpp"
#include "backend/conversion.hpp"
#include "backend/sequence.hpp"
#include "backend/workers.hpp"
#include "embedding_rows.hpp"

#include <algorithm>

namespace cv84x6::backend {

bool HcInputs::resolve(const MatchedLlmGraph& g, BufferContext* wbuf0) {
    moe_w.resize(g.layers.size());
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        if (!l.is_hc || !l.is_moe) return false;
        if (l.attn_norm_w->buffer != g.layers[0].attn_norm_w->buffer) return false;
        if (!resolve_moe_layer_weights(l, wbuf0, moe_w[i])) return false;
        max_ffn_exp = std::max(max_ffn_exp, l.moe.ffn_exp_size);
        max_ffn_shexp = std::max(max_ffn_shexp, l.moe.ffn_shexp_size);
        max_top_k = std::max(max_top_k, l.moe.top_k);
        max_experts = std::max(max_experts, l.moe.n_experts);
        if (l.moe.top_k > 8u || moe_w[i].stride_gate != moe_w[i].stride_up) {
            all_fast_tag_shift = false;
        }
        if (l.ple.active) {
            if (!first_ple) first_ple = &l;
            ple_hist = (l.ple.conv_kernel - 1u) * l.ple.conv_dilation;
        }
        if (l.is_gdn) {
            ++n_gdn_layers;
            if (!first_gdn) first_gdn = &l;
            if (!rec_buf) rec_buf = find_buffer(l.gdn_ssm_states_all->buffer);
            gdn_conv_dim = static_cast<uint32_t>(l.gdn_conv_w->ne[1]);
            gdn_nk = l.gdn_num_k_heads;
            gdn_nv = l.gdn_num_v_heads;
            gdn_hd = l.gdn_head_dim;
        } else {
            if (!first_fa) first_fa = &l;
            if (!kv_buf) kv_buf = find_buffer(l.k_cache->buffer);
            n_heads = l.n_heads;
            n_kv_heads = l.n_kv_heads;
            head_dim = l.head_dim;
            any_attn_gate |= l.attn_output_gate;
            if (rotary_dim == 0) {
                rotary_dim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;
            }
            if (l.qsa.active) {
                ++n_qsa_layers;
                idx_n_heads = l.qsa.idx_n_heads;
                idx_head_dim = l.qsa.idx_head_dim;
                qsa_kpool = l.qsa.kpool;
                qsa_top_k = l.qsa.top_k_tokens;
            }
        }
    }
    if (!first_fa || !kv_buf) return false;
    if (n_gdn_layers > 0 && (!rec_buf || !first_gdn)) return false;
    return true;
}

bool HcInputs::stage(BackendContext& ctx, const MatchedLlmGraph& g) {
    max_seq = static_cast<uint32_t>(first_fa->k_cache->ne[1]);
    n_kv_streams = static_cast<uint32_t>(std::max<int64_t>(1, first_fa->k_cache->ne[2]));
    kv_stream_bytes =
        static_cast<uint64_t>(first_fa->n_kv_heads) * max_seq * first_fa->head_dim * 2ULL;

    // Register head-major KV cache layouts once for --cache-ram save/restore
    {
        std::lock_guard<std::mutex> lk(kv_buf->mu);
        if (kv_buf->kv_layouts.empty()) {
            const uint64_t total_kv_tensor_bytes = static_cast<uint64_t>(n_kv_streams) * kv_stream_bytes;
            for (const auto& l : g.layers) {
                if (l.is_gdn) continue;
                for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                    if (!kt) continue;
                    const uint64_t boff = kv_buf->offset_of(kt);
                    KvTensorLayout kvl;
                    kvl.base_off = boff;
                    kvl.end_off = boff + total_kv_tensor_bytes;
                    kvl.n_kv_heads = l.n_kv_heads;
                    kvl.max_seq = max_seq;
                    kvl.head_dim = l.head_dim;
                    kvl.n_streams = n_kv_streams;
                    kv_buf->kv_layouts[boff] = kvl;
                }
            }
        }
    }

    // Read k_idxs [M] I64 & positions
    ctx.host_kidxs_buf.resize(g.M);
    if (!read_tensor_to_host(first_fa->k_idxs, ctx.host_kidxs_buf.data(), g.M * sizeof(int64_t))) {
        return false;
    }
    const bool mrope_used = (first_fa->rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * g.M) : g.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(first_fa->rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return false;
    }
    const float* freq_factors_ptr = nullptr;
    if (first_fa->rope.freq_factors != nullptr) {
        size_t ff_n = static_cast<size_t>(ggml_nelements(first_fa->rope.freq_factors));
        ctx.host_freq_factors.resize(ff_n);
        if (!read_tensor_to_host(first_fa->rope.freq_factors, ctx.host_freq_factors.data(),
                                 ff_n * sizeof(float))) {
            return false;
        }
        freq_factors_ptr = ctx.host_freq_factors.data();
    }

    if (!ctx.llm_rope_table.matches(first_fa->rope, first_fa->head_dim, freq_factors_ptr)) {
        build_rope_freq_table(first_fa->rope, freq_factors_ptr, first_fa->head_dim, ctx.llm_rope_table);
    }
    if (n_qsa_layers > 0 && !ctx.qsa_rope_table.matches(first_fa->qsa.rope, idx_head_dim, freq_factors_ptr)) {
        build_rope_freq_table(first_fa->qsa.rope, freq_factors_ptr, idx_head_dim, ctx.qsa_rope_table);
    }

    // Read shared QSA kpool inputs once for this ubatch!
    if (n_qsa_layers > 0) {
        const auto& qs = first_fa->qsa;
        n_pool = static_cast<uint32_t>(qs.pool_cells->ne[0]);
        n_new_pools = static_cast<uint32_t>(qs.new_pool_rep->ne[0]);
        host_idx_k_idxs.resize(g.M);
        host_pool_cells.resize(n_pool);
        host_pool_idxs.resize(static_cast<size_t>(qsa_kpool) * n_pool);
        host_pool_mask_f16.resize(static_cast<size_t>(n_pool) * g.M);
        host_tail_idxs.resize(static_cast<size_t>(qsa_kpool - 1u) * g.M);
        host_new_pool_idxs.resize(static_cast<size_t>(qsa_kpool) * n_new_pools);
        host_new_pool_rep.resize(n_new_pools);
        host_new_pool_pos.resize(static_cast<size_t>(4u) * n_new_pools);
        if (!read_tensor_to_host(qs.idx_k_idxs, host_idx_k_idxs.data(), host_idx_k_idxs.size() * sizeof(int64_t)) ||
            !read_tensor_to_host(qs.pool_cells, host_pool_cells.data(), host_pool_cells.size() * sizeof(int32_t)) ||
            !read_tensor_to_host(qs.pool_idxs, host_pool_idxs.data(), host_pool_idxs.size() * sizeof(int32_t)) ||
            !read_tensor_to_host(qs.pool_mask, host_pool_mask_f16.data(), host_pool_mask_f16.size() * sizeof(uint16_t)) ||
            !read_tensor_to_host(qs.tail_idxs, host_tail_idxs.data(), host_tail_idxs.size() * sizeof(int32_t))) {
            return false;
        }
        if (n_new_pools > 0u) {
            if (!read_tensor_to_host(qs.new_pool_idxs, host_new_pool_idxs.data(), host_new_pool_idxs.size() * sizeof(int32_t)) ||
                !read_tensor_to_host(qs.new_pool_rep, host_new_pool_rep.data(), host_new_pool_rep.size() * sizeof(int64_t)) ||
                (qs.new_pool_pos != nullptr &&
                 !read_tensor_to_host(qs.new_pool_pos, host_new_pool_pos.data(), host_new_pool_pos.size() * sizeof(int32_t)))) {
                return false;
            }
        }
    }
    return true;
}

bool HcRequest::prepare_history() {
    // Prepare GDN conv4 shadow + PLE conv shadow + atomic multi-slot state sync
    history.gdn_conv4_layer_offs.resize(g.layers.size());
    if (graph.n_gdn_layers > 0) {
        history.gdn_n_seqs = graph.first_gdn->gdn_n_seqs;
        history.gdn_rs_head = graph.first_gdn->gdn_rs_head;
        const uint32_t gdn_n_rows = static_cast<uint32_t>(std::max<int64_t>(1, graph.first_gdn->gdn_ssm_states_all->ne[1]));
        history.gdn_rec_slot_bytes = static_cast<uint64_t>(graph.first_gdn->gdn_ssm_states_all->nb[1]);
        history.gdn_conv4_slot_bytes = align_up_sz(4ULL * graph.gdn_conv_dim * sizeof(float), 4096u);
        const size_t per_layer_conv4 = static_cast<size_t>(gdn_n_rows) * history.gdn_conv4_slot_bytes;
        const size_t total_conv4 = graph.n_gdn_layers * per_layer_conv4;
        if (history.gdn_rs_head + history.gdn_n_seqs > gdn_n_rows) return false;

        {
            std::lock_guard<std::mutex> lk(graph.rec_buf->mu);
            if (ctx.opt_mmap_ion && !graph.rec_buf->ion.is_mapped()) {
                graph.rec_buf->ion.map();
            }
            if (!graph.rec_buf->gdn_conv4_shadow.valid() || graph.rec_buf->gdn_conv4_shadow.size() < total_conv4) {
                graph.rec_buf->gdn_conv4_shadow = rt->alloc_ion(total_conv4);
                if (ctx.opt_mmap_ion) graph.rec_buf->gdn_conv4_shadow.map();
                graph.rec_buf->gdn_conv4_shadow.zero();
            } else if (ctx.opt_mmap_ion && !graph.rec_buf->gdn_conv4_shadow.is_mapped()) {
                graph.rec_buf->gdn_conv4_shadow.map();
            }
            history.gdn_conv4_base = graph.rec_buf->gdn_conv4_shadow.device_addr();
            size_t gi = 0;
            for (size_t i = 0; i < g.layers.size(); ++i) {
                if (!g.layers[i].is_gdn) continue;
                const auto& l = g.layers[i];
                uint64_t off = gi * per_layer_conv4;
                history.gdn_conv4_layer_offs[i] = off;
                const uint64_t r_boff = graph.rec_buf->offset_of(l.gdn_conv_states_all);
                graph.rec_buf->gdn_conv4_offsets[r_boff] = off;
                if (graph.rec_buf->gdn_conv_layouts.find(r_boff) == graph.rec_buf->gdn_conv_layouts.end()) {
                    GdnConvTensorLayout gcl;
                    gcl.base_off = r_boff;
                    gcl.r_row_bytes = static_cast<uint64_t>(l.gdn_conv_states_all->nb[1]);
                    gcl.end_off = r_boff + static_cast<uint64_t>(gdn_n_rows) * gcl.r_row_bytes;
                    gcl.shadow_base_off = off;
                    gcl.shadow_slot_bytes = history.gdn_conv4_slot_bytes;
                    gcl.conv_dim = graph.gdn_conv_dim;
                    gcl.n_rows = gdn_n_rows;
                    graph.rec_buf->gdn_conv_layouts[r_boff] = gcl;
                }
                if (!env_flag("CV84X6_GDN_FP32_STATE")) {
                    const uint64_t s_boff = graph.rec_buf->offset_of(l.gdn_ssm_states_all);
                    if (graph.rec_buf->gdn_rec_layouts.find(s_boff) == graph.rec_buf->gdn_rec_layouts.end()) {
                        GdnRecTensorLayout grl;
                        grl.base_off = s_boff;
                        grl.r_row_bytes = history.gdn_rec_slot_bytes;
                        grl.end_off = s_boff + static_cast<uint64_t>(gdn_n_rows) * history.gdn_rec_slot_bytes;
                        grl.n_rows = gdn_n_rows;
                        graph.rec_buf->gdn_rec_layouts[s_boff] = grl;
                    }
                }
                ++gi;
            }
            if (graph.first_ple != nullptr) {
                history.ple_conv_slot_bytes = align_up_sz(
                    static_cast<size_t>(graph.ple_hist) * g.hc_mult * g.hidden_size * sizeof(float), 4096u);
                const size_t total_ple = static_cast<size_t>(gdn_n_rows) * history.ple_conv_slot_bytes;
                if (!graph.rec_buf->ple_conv_shadow.valid() || graph.rec_buf->ple_conv_shadow.size() < total_ple) {
                    graph.rec_buf->ple_conv_shadow = rt->alloc_ion(total_ple);
                    if (ctx.opt_mmap_ion) graph.rec_buf->ple_conv_shadow.map();
                    graph.rec_buf->ple_conv_shadow.zero();
                }
                history.ple_conv_base = graph.rec_buf->ple_conv_shadow.device_addr();
                const uint64_t p_boff = graph.rec_buf->offset_of(graph.first_ple->ple.ple_conv_states_all);
                if (graph.rec_buf->ple_conv_layouts.find(p_boff) == graph.rec_buf->ple_conv_layouts.end()) {
                    GdnConvTensorLayout pcl;
                    pcl.base_off = p_boff;
                    pcl.r_row_bytes = static_cast<uint64_t>(graph.first_ple->ple.ple_conv_states_all->nb[1]);
                    pcl.end_off = p_boff + static_cast<uint64_t>(gdn_n_rows) * pcl.r_row_bytes;
                    pcl.shadow_base_off = 0;
                    pcl.shadow_slot_bytes = history.ple_conv_slot_bytes;
                    pcl.conv_dim = g.hc_mult * g.hidden_size;
                    pcl.n_rows = gdn_n_rows;
                    graph.rec_buf->ple_conv_layouts[p_boff] = pcl;
                }
            }
        }

        if (!sync_recurrent_states(ctx, *rt, *graph.rec_buf, g, *graph.first_gdn, gdn_n_rows,
                                   history.gdn_conv4_slot_bytes, false, history.ple_conv_slot_bytes)) return false;
    }

    history.gdn_conv4_run_base = history.gdn_conv4_base + static_cast<uint64_t>(history.gdn_rs_head) * history.gdn_conv4_slot_bytes;
    history.gdn_rec_run_base =
        (graph.rec_buf ? graph.rec_buf->base_addr : 0ULL) + static_cast<uint64_t>(history.gdn_rs_head) * history.gdn_rec_slot_bytes;
    history.ple_conv_run_base = history.ple_conv_base + static_cast<uint64_t>(history.gdn_rs_head) * history.ple_conv_slot_bytes;
    return true;
}

bool HcRequest::prepare_embeddings() {
    // 1. Input token embedding lookup (direct-to-BF16 on host tok_embd)
    GgmlType embd_gt{};
    const bool use_fused_get_rows =
        ctx.opt_fused_get_rows && g.has_fused_get_rows &&
        g.tok_embd_weight != nullptr && g.tok_embd_ids != nullptr &&
        (g.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_weight->buffer)) &&
        g.tok_embd_weight->data != nullptr && ggml_is_contiguous(g.tok_embd_weight) &&
        map_ggml_embd_type(g.tok_embd_weight->type, embd_gt);

    ctx.host_bf16_in.resize(static_cast<size_t>(g.M) * g.hidden_size);
    if (use_fused_get_rows) {
        const int32_t* tok_ids_ptr = nullptr;
        if ((g.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_ids->buffer)) &&
            g.tok_embd_ids->data != nullptr) {
            tok_ids_ptr = static_cast<const int32_t*>(g.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(g.M);
            if (!read_tensor_to_host(g.tok_embd_ids, ctx.host_tok_ids_buf.data(), g.M * sizeof(int32_t))) {
                return false;
            }
            tok_ids_ptr = ctx.host_tok_ids_buf.data();
        }
        dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                  g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
        ctx.stats.fused_get_rows_hits++;
    } else {
        const size_t inp_elems = static_cast<size_t>(g.M) * g.hidden_size;
        if ((g.input_embd->buffer == nullptr || ggml_backend_buffer_is_host(g.input_embd->buffer)) &&
            g.input_embd->data != nullptr) {
            f32_to_bf16_vec(static_cast<const float*>(g.input_embd->data), ctx.host_bf16_in.data(), inp_elems);
        } else {
            ctx.host_f32_in.resize(inp_elems);
            if (!read_tensor_to_host(g.input_embd, ctx.host_f32_in.data(), inp_elems * sizeof(float))) {
                return false;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), inp_elems);
        }
    }

    // 2. Host-side TENSOR_READ_LAZY PLE sparse lookup (0 B NPU ION!)
    if (g.has_ple && g.ple_table_w != nullptr && g.ple_rows_ids != nullptr) {
        GgmlType ple_gt{};
        if (!map_ggml_embd_type(g.ple_table_w->type, ple_gt) || g.ple_table_w->data == nullptr) {
            return false;
        }
        std::vector<int32_t> ple_rows(static_cast<size_t>(g.M) * g.ple_n_heads);
        if (!read_tensor_to_host(g.ple_rows_ids, ple_rows.data(), ple_rows.size() * sizeof(int32_t))) {
            return false;
        }
        host_ple_bf16.resize(static_cast<size_t>(g.M) * ple_emb_dim);
        const auto* table = g.ple_table_w;
        if (ple_rows.size() > UINT32_MAX || table->ne[0] != g.ple_head_dim) return false;
        if (ctx.lookup_warmup_bytes && ggml_is_contiguous(table)) {
            const auto start = std::chrono::steady_clock::now();
            const auto issued = ctx.lookup_warmup.prefetch(table->data, ggml_nbytes(table), ctx.lookup_warmup_bytes);
            if (issued && ctx.profile) {
                const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
                std::fprintf(stderr, "[cv84x6-lookup] advised=%zu time_s=%.4f\n", issued, elapsed.count());
            }
        }
        detail::gather_embedding_rows(g_thread_pool(), static_cast<const uint8_t*>(table->data),
                                      table->ne[1], table->nb[1], ple_gt, ple_rows.data(),
                                      uint32_t(ple_rows.size()), g.ple_head_dim, g.ple_table_scale,
                                      host_ple_bf16.data(), !env_flag("CV84X6_NO_ROW_REUSE"));
    }

    // Read inp_out_ids if present
    ctx.host_outids_buf.clear();
    if (g.inp_out_ids != nullptr && g.n_outputs != 0) {
        ctx.host_outids_buf.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_out_ids, ctx.host_outids_buf.data(), g.n_outputs * sizeof(int32_t))) {
            return false;
        }
    }
    return true;
}

bool HcRequest::prepare_visibility() {
    // Determine active KV span, stream topology, & whether QSA sparse selection is triggered (context > top_k)
    // llama_memory_hybrid_idx writes stream-local cells in [0, n_kv) into pool_idxs/tail_idxs
    // and marks padded/absent slots with sentinel == n_kv (k_cache_view->ne[1]).
    qsa_n_kv =
        (graph.first_fa->k_cache_view != nullptr && graph.first_fa->k_cache_view->ne[1] > 0)
            ? std::min<uint32_t>(static_cast<uint32_t>(graph.first_fa->k_cache_view->ne[1]), graph.max_seq)
            : graph.max_seq;
    const uint32_t strm0 = static_cast<uint32_t>(static_cast<uint64_t>(ctx.host_kidxs_buf[0]) / graph.max_seq);
    kv_stream_off0 = static_cast<uint64_t>(strm0) * graph.kv_stream_bytes;
    uint32_t max_active_col = 0;
    for (uint32_t m = 0; m < g.M; ++m) {
        const uint64_t cell = static_cast<uint64_t>(ctx.host_kidxs_buf[m]);
        if (static_cast<uint32_t>(cell / graph.max_seq) != strm0) {
            all_same_stream = false;
        }
        max_active_col = std::max(max_active_col, static_cast<uint32_t>(cell % graph.max_seq));
    }
    uint32_t max_visible_pools = 0;
    if (graph.n_qsa_layers > 0) {
        // Every query sees the same physical rows for a given pool. Count
        // visibility per query but visit each pool's members only once.
        std::vector<uint8_t> visited(g.M > 1u ? graph.n_pool : 0u, 0u);
        for (uint32_t m = 0; m < g.M; ++m) {
            uint32_t vis = 0;
            const uint16_t* pmrow = graph.host_pool_mask_f16.data() + static_cast<size_t>(m) * graph.n_pool;
            for (uint32_t p = 0; p < graph.n_pool; ++p) {
                if (f16_to_f32(pmrow[p]) > -1e4f) {
                    ++vis;
                    if (!visited.empty()) {
                        if (visited[p]) continue;
                        visited[p] = 1;
                    }
                    for (uint32_t j = 0; j < graph.qsa_kpool; ++j) {
                        int32_t c = graph.host_pool_idxs[static_cast<size_t>(p) * graph.qsa_kpool + j];
                        if (c >= 0 && static_cast<uint32_t>(c) < qsa_n_kv) {
                            max_active_col = std::max(max_active_col, static_cast<uint32_t>(c));
                        }
                    }
                }
            }
            max_visible_pools = std::max(max_visible_pools, vis);
            const int32_t* trow = graph.host_tail_idxs.data() + static_cast<size_t>(m) * (graph.qsa_kpool - 1u);
            for (uint32_t j = 0; j < graph.qsa_kpool - 1u; ++j) {
                int32_t c = trow[j];
                if (c >= 0 && static_cast<uint32_t>(c) < qsa_n_kv) {
                    max_active_col = std::max(max_active_col, static_cast<uint32_t>(c));
                }
            }
        }
    }
    const uint32_t top_k_pools = (graph.qsa_kpool > 0) ? (graph.qsa_top_k / graph.qsa_kpool) : 0u;
    use_qsa_sparse = (graph.n_qsa_layers > 0) && (max_visible_pools > top_k_pools);
    if (!all_same_stream && use_qsa_sparse) {
        return false;
    }
    kv_bucket_full = choose_kv_bucket(max_active_col + 1u, graph.max_seq);
    if (g.M >= 64u && use_qsa_sparse && kv_bucket_full > 4096u) {
        kv_bucket_full = std::min(align_up(kv_bucket_full, 2048u), align_up(graph.max_seq, 64u));
    }
    return true;
}

} // namespace cv84x6::backend
