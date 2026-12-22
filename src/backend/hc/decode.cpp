#include "request.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"
#include "qsa_pool.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

void HcRequest::prepare_pool(BackendContext::QsaIdxMirror& st) {
    const uint32_t n_pool_b = score_width;
    const size_t row_bytes = static_cast<size_t>(graph.idx_head_dim) * sizeof(uint16_t);
    const size_t total_cells = static_cast<size_t>(graph.max_seq) * graph.n_kv_streams;

    if (!st.kpool_packed_ion.valid() || st.kpool_packed_cap < n_pool_b) {
        const uint32_t alloc_cap = align_up(std::max<uint32_t>(n_pool_b, n_pool_b * 2u), 256u);
        st.kpool_packed_ion = rt->alloc_ion(static_cast<size_t>(alloc_cap) * row_bytes);
        st.last_pool_cells.clear();
        if (ctx.opt_mmap_ion) st.kpool_packed_ion.map();
        st.kpool_packed_cap = alloc_cap;
    }
    // The padded suffix of pool_cells can change every token. Preserve the
    // stable prefix and write the exact changed span (including padding).
    const auto dirty = detail::qsa_pool_update(st.last_pool_cells, graph.host_pool_cells,
                                               graph.host_new_pool_rep, n_pool_b);
    if (dirty.begin < dirty.end) {
        const size_t offset = dirty.begin * row_bytes;
        const size_t bytes = (dirty.end - dirty.begin) * row_bytes;
        auto& packed = st.kpool_packed_ion;
        const bool mapped = ctx.opt_mmap_ion && packed.is_mapped();
        std::vector<uint16_t> tmp;
        if (!mapped) tmp.resize(bytes / sizeof(uint16_t));
        auto* dst = mapped ? static_cast<uint16_t*>(packed.map()) + dirty.begin * graph.idx_head_dim
                           : tmp.data();
        st.last_pool_cells.clear(); // Any failure forces a complete refresh.
        for (size_t p = dirty.begin; p < dirty.end; ++p, dst += graph.idx_head_dim) {
            const int32_t c = p < graph.n_pool ? graph.host_pool_cells[p] : -1;
            if (c >= 0 && static_cast<size_t>(c) < total_cells) {
                std::memcpy(dst, st.pooled_k_bf16.data() + static_cast<size_t>(c) * graph.idx_head_dim,
                            row_bytes);
            } else {
                std::memset(dst, 0, row_bytes);
            }
        }
        if (mapped) packed.flush(offset, bytes);
        else packed.upload(tmp.data(), bytes, offset);
        st.last_pool_cells = graph.host_pool_cells;
    }
}

ggml_status HcRequest::decode() {
    const bool is_batched = (M > 1u);
    const uint32_t kv_pos0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % graph.max_seq);
    const uint32_t kv_bucket = use_qsa_sparse ? 0u : kv_bucket_full;
    const MoeDecodeMode dec_mode = parse_moe_decode_mode();
    const uint32_t p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));
    const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
    const bool eu_pad_rw = (dec_mode != MoeDecodeMode::Legacy);
    // For M>1 multi-stream CB (!use_qsa_sparse), kMoeMultiKvReadTags uses {5..8, 16..19},
    // so bind PLE conv state on tag 20 (unused when !use_qsa_sparse).
    const uint8_t ple_conv_tag = is_batched ? 20u : (scratch.gather ? 16u : 12u);

    if (!use_qsa_sparse) {
        // Upload dense mask [M, kv_bucket] F32
        std::vector<float> hmask(static_cast<size_t>(M) * kv_bucket);
        build_exact_qsa_dense_mask(0u, M, kv_bucket, hmask.data());
        const size_t mbytes = hmask.size() * sizeof(float);
        if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
            uint8_t* rp = static_cast<uint8_t*>(ctx.rope_mask_ion.map());
            std::memcpy(rp + scratch.rope.mask_off, hmask.data(), mbytes);
            ctx.rope_mask_ion.flush(static_cast<size_t>(scratch.rope.mask_off), mbytes);
        } else {
            ctx.rope_mask_ion.upload(hmask.data(), mbytes, static_cast<size_t>(scratch.rope.mask_off));
        }
    }

    uint64_t plan_key = g.structural_hash ^
                        (static_cast<uint64_t>(M) * 0x2545f4914f6cdd1dULL) ^
                        (static_cast<uint64_t>(history.gdn_n_seqs) << 36) ^
                        (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                        (scratch.routing_w_off * 0x517cc1b727220a95ULL) ^
                        (static_cast<uint64_t>(dec_mode) << 40) ^
                        (static_cast<uint64_t>(p2_tn) << 44) ^
                        (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 57) ^
                        (static_cast<uint64_t>(use_qsa_sparse ? 1u : 0u) << 58) ^
                        (static_cast<uint64_t>(graph.max_seq) * 0x94d049bb133111ebULL) ^
                        (static_cast<uint64_t>(scratch.gather) << 59) ^ (uint64_t(direct_archive) << 60) ^
                        (static_cast<uint64_t>(is_batched ? 1u : 0u) << 61) ^ 0x51573444ULL;

    if (join_scores) plan_key ^= uint64_t(score_width) * 0xb4c2839be125e89bULL;
    const uint8_t sparse_tag = scratch.gather ? 17u : 12u;
    const HcDecodeConfig opts{is_batched, kv_bucket, dec_mode, p2_tn, eu_pad_rw, ple_conv_tag, sparse_tag};
    auto* plan = decode_plan(plan_key, opts);

    // Run the cached stages, rebinding dynamic inputs at each boundary.
    const uint64_t kv_w_shift = static_cast<uint64_t>(kv_pos0) * graph.head_dim * 2ULL;
    std::vector<float> host_router_scores(graph.max_experts, 0.0f);
    std::vector<float> eu_rw(static_cast<size_t>(graph.max_top_k) * 8u, 0.0f);
    std::vector<uint16_t> raw_key(static_cast<size_t>(M) * graph.idx_head_dim);
    std::vector<uint64_t> qsel_order;
    std::vector<uint32_t> qsel_cells;
    bool pending_sparse = false;
    for (size_t step = 0; step <= n_layers; ++step) {
        const bool has_next = step < n_layers;
        const bool next_is_gdn = has_next && g.layers[step].is_gdn;
        const bool next_has_ple = has_next && g.layers[step].ple.active;

        bool joined = false;
        if (scratch.gather) {
            if (scratch.one_launch ? step == 0 : boundary(step)) {
                const size_t end = scratch.one_launch ? n_layers : step;
                auto req = plan->q4_stages[end].request;
                req.inputs = make_base_inputs(!is_batched, true, false, false, end == n_layers, kv_w_shift);
                if (is_batched) {
                    for (uint32_t s = 0; s < M; ++s) {
                        const uint64_t cell_s = static_cast<uint64_t>(ctx.host_kidxs_buf[s]);
                        const uint64_t s_off = (cell_s / graph.max_seq) * graph.kv_stream_bytes;
                        const uint64_t local_c = cell_s % graph.max_seq;
                        req.inputs.push_back({graph.kv_buf->base_addr + s_off,
                                              make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                        req.inputs.push_back({graph.kv_buf->base_addr + s_off + local_c * graph.head_dim * 2ULL,
                                              make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                    }
                }
                if (g.has_ple)
                    req.inputs.push_back({history.ple_conv_run_base, make_tagged_addr(ple_conv_tag, 0), 0});
                if (pending_sparse)
                    req.inputs.push_back({ctx.qsa_sparse_kv_ion.device_addr(), make_tagged_addr(sparse_tag, 0), 0});
                if (join_scores && has_next && g.layers[step].qsa.active) {
                    auto& st = ctx.qsa_idx_mirrors[g.layers[step].qsa.idx_cache];
                    const auto count = size_t(graph.max_seq) * graph.n_kv_streams * graph.idx_head_dim;
                    if (settled && st.pooled_k_bf16.size() == count && st.raw_k_bf16.size() == count) {
                        prepare_pool(st);
                        bind_score(req.inputs, st.kpool_packed_ion);
                        joined = true;
                    } else {
                        // Run the exact same prefix, stopping at the projection
                        // barrier. No scoring while a required key is stale.
                        for (uint32_t c = 0; c < nc; ++c) req.cmd_groups[c].pop_back();
                    }
                }
                rt->launch_sync(req);
                ctx.stats.multi_fullnet_launches++;
                pending_sparse = false;
            }
        } else {
            auto req = plan->q4_stages[step].request;
            req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
            if (has_next) {
                req.inputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                if (next_is_gdn) {
                    req.inputs.push_back({history.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({history.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    if (next_has_ple) {
                        req.inputs.push_back({history.ple_conv_run_base, make_tagged_addr(12u, 0), 0});
                    }
                } else {
                    req.inputs.push_back({graph.kv_buf->base_addr + kv_stream_off0, make_tagged_addr(kTagKvKRead, 0), 0});
                    req.inputs.push_back({graph.kv_buf->base_addr + kv_stream_off0, make_tagged_addr(kTagKvVRead, 0), 0});
                    req.inputs.push_back({graph.kv_buf->base_addr + kv_stream_off0 + kv_w_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
                    req.inputs.push_back({graph.kv_buf->base_addr + kv_stream_off0 + kv_w_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
                }
            } else {
                req.inputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            }

            if (step > 0u) {
                // Route prev_l from router_ion scores
                const size_t prev_l = step - 1u;
                const auto& pl = g.layers[prev_l];
                const auto& mw = graph.moe_w[prev_l];
                const size_t r_bytes = static_cast<size_t>(pl.moe.n_experts) * sizeof(float);
                if (ctx.opt_mmap_ion && ctx.router_ion.is_mapped()) {
                    ctx.router_ion.invalidate(0, r_bytes);
                    std::memcpy(host_router_scores.data(), ctx.router_ion.map(), r_bytes);
                } else {
                    ctx.router_ion.download(host_router_scores.data(), r_bytes, 0);
                }
                MoeRoutingParams rp;
                rp.n_experts = pl.moe.n_experts;
                rp.top_k = pl.moe.top_k;
                rp.gating_func = pl.moe.gating_func;
                rp.normalize_weights = pl.moe.normalize_weights;
                rp.norm_eps = pl.moe.norm_eps;
                rp.clamp_min = pl.moe.clamp_min;
                rp.weights_scale = pl.moe.weights_scale;
                const bool probs_on_npu = (rp.gating_func == MoeGatingFunc::Softmax ||
                                           rp.gating_func == MoeGatingFunc::Sigmoid);
                const float* bias_p = aux.layers[prev_l].exp_probs_b_host.empty()
                                          ? nullptr
                                          : aux.layers[prev_l].exp_probs_b_host.data();
                MoeRouteResult route = moe_route_tokens(host_router_scores.data(), 1u, rp, probs_on_npu, bias_p);

                // Upload routing weights
                if (eu_pad_rw) {
                    for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                        for (uint32_t lane = 0; lane < 8u; ++lane) {
                            eu_rw[s * 8u + lane] = route.expert_weights[s];
                        }
                    }
                    const size_t wb = static_cast<size_t>(pl.moe.top_k) * kEuBytes;
                    if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
                        uint8_t* p = static_cast<uint8_t*>(ctx.rope_mask_ion.map());
                        std::memcpy(p + scratch.routing_w_off, eu_rw.data(), wb);
                        ctx.rope_mask_ion.flush(static_cast<size_t>(scratch.routing_w_off), wb);
                    } else {
                        ctx.rope_mask_ion.upload(eu_rw.data(), wb, static_cast<size_t>(scratch.routing_w_off));
                    }
                } else {
                    const size_t wb = static_cast<size_t>(pl.moe.top_k) * sizeof(float);
                    ctx.rope_mask_ion.upload(route.expert_weights.data(), wb, static_cast<size_t>(scratch.routing_w_off));
                }

                // Bind active expert Tag shifts!
                for (uint32_t s = 0; s < pl.moe.top_k; ++s) {
                    const uint32_t eid = route.expert_ids[s];
                    req.inputs.push_back({wbuf0->base_addr + static_cast<uint64_t>(eid) * mw.stride_gate,
                                          make_tagged_addr(plan->gu_tags[step][s], 0), 0});
                    req.inputs.push_back({wbuf0->base_addr + static_cast<uint64_t>(eid) * mw.stride_down,
                                          make_tagged_addr(plan->down_tags[step][s], 0), 0});
                }
            }
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
        }

        if (has_next && !next_is_gdn && g.layers[step].qsa.active) {
            const auto& ql = g.layers[step];
            uint16_t* k_raw_h = raw_key.data();
            const size_t kb = static_cast<size_t>(M) * graph.idx_head_dim * sizeof(uint16_t);
            if (ctx.opt_mmap_ion && ctx.neuron_ion.is_mapped()) {
                ctx.neuron_ion.invalidate(static_cast<size_t>(raw_offset(step)), kb);
                std::memcpy(k_raw_h, static_cast<const uint8_t*>(ctx.neuron_ion.map()) + raw_offset(step), kb);
            } else {
                ctx.neuron_ion.download(k_raw_h, kb, static_cast<size_t>(raw_offset(step)));
            }
            update_qsa_idx_cache_layer(ctx, ql, M, graph.max_seq, graph.n_kv_streams,
                                       k_raw_h, graph.host_idx_k_idxs.data(),
                                       graph.host_new_pool_idxs.data(), graph.host_new_pool_rep.data(),
                                       graph.host_new_pool_pos.data(), graph.n_new_pools, ctx.qsa_rope_table);

            if (!use_qsa_sparse) ctx.qsa_idx_mirrors[ql.qsa.idx_cache].last_pool_cells.clear();

            // Score the current pool and stage the selected rows for the cached post-attention program.
            if (use_qsa_sparse) {
                auto& st = ctx.qsa_idx_mirrors[ql.qsa.idx_cache];
                if (!joined) prepare_pool(st);
                auto scores_h = score_pool(st.kpool_packed_ion, joined);
                detail::select_qsa_single_row(
                    scores_h, graph.host_pool_idxs.data(), graph.host_tail_idxs.data(),
                    graph.n_pool, graph.qsa_kpool, graph.qsa_top_k, qsa_n_kv, qsel_order, qsel_cells);
                const uint32_t fixed_kv_b = plan->qsa_sparse_kv_bucket;
                if (qsel_cells.size() > fixed_kv_b) {
                    throw std::logic_error("QSA selection exceeds gather capacity");
                }
                const size_t n_sel = qsel_cells.size();
                const size_t gmask_bytes = static_cast<size_t>(fixed_kv_b) * sizeof(float);
                ctx.ensure_ion(ctx.rope_mask_ion, static_cast<size_t>(scratch.rope.mask_off + gmask_bytes));
                if (ctx.opt_mmap_ion && ctx.rope_mask_ion.is_mapped()) {
                    auto* mp = reinterpret_cast<float*>(
                        static_cast<uint8_t*>(ctx.rope_mask_ion.map()) + scratch.rope.mask_off);
                    std::fill_n(mp, n_sel, 0.0f);
                    std::fill_n(mp + n_sel, fixed_kv_b - n_sel, -1e9f);
                    ctx.rope_mask_ion.flush(static_cast<size_t>(scratch.rope.mask_off), gmask_bytes);
                } else {
                    std::vector<float> gmask_pad(fixed_kv_b, -1e9f);
                    std::fill_n(gmask_pad.data(), n_sel, 0.0f);
                    ctx.rope_mask_ion.upload(gmask_pad.data(), gmask_bytes, static_cast<size_t>(scratch.rope.mask_off));
                }

                const size_t sp_one = align_up_sz(
                    static_cast<size_t>(ql.n_kv_heads) * fixed_kv_b * ql.head_dim * 2u, 4096u);
                indices.resize(fixed_kv_b);
                if (direct_archive) {
                    detail::stripe_kv_rows(qsel_cells.data(), static_cast<uint32_t>(n_sel),
                                           fixed_kv_b, graph.max_seq, indices.data());
                    upload_indices(0u);
                } else {
                    std::fill(indices.begin(), indices.end(), graph.max_seq);
                    std::copy(qsel_cells.begin(), qsel_cells.end(), indices.begin());
                    upload_indices(2u * sp_one);
                }
                if (scratch.gather) {
                    pending_sparse = true;
                } else {
                    auto preq = plan->qsa_post_cmds[step].request;
                    preq.inputs = make_base_inputs(true, false, false, true, false);
                    preq.inputs.push_back({ctx.qsa_sparse_kv_ion.device_addr(), make_tagged_addr(12u, 0), 0});
                    rt->launch_sync(preq);
                    ctx.stats.multi_fullnet_launches++;
                }
            }
        }
    }
    return publish_decode(host_router_scores);
}

} // namespace cv84x6::backend
