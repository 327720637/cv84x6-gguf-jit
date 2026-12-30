#include "dense_request.hpp"
#include "dense_prefill_rows.hpp"
#include "recurrent_move.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

bool DenseRequest::state_only_chunk(const std::vector<uint32_t>& tokens) const {
    // Stage handoffs, embeddings and draft catch-up need all hidden rows.
    return g.has_lm_head && !ctx.stage_output_keep_in_ion && !g.final_hidden_tensor &&
           !want_all_outputs && !state.gdn_is_replay && ctx.host_outids_buf.size() == g.n_outputs &&
           !prefill_output_rows(tokens, ctx.host_outids_buf);
}

ggml_status DenseRequest::prefill() {
    // Prefill overwrites rope_mask_ion with multi-row mask -> invalidate decode incremental mask cache!
    ctx.last_mask_kv_bucket = 0;

    if (g.has_output_norm || g.has_lm_head || g.final_hidden_tensor != nullptr) {
        const uint32_t collect_rows = (want_all_outputs || g.final_hidden_tensor != nullptr) ? g.M : g.n_outputs;
        ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);
    }

    const auto status = batch.equal_streams(ctx) ? prefill_equal_streams() : prefill_shared_kv();
    if (status != GGML_STATUS_SUCCESS) return status;
    nextn.prefill(need_h_nextn_all);
    const auto head = nextn.finish_prefill(*rt, NextTokenRows::HeadPolicy::Dense);
    if (head != GGML_STATUS_SUCCESS) return head;
    if (prof) ctx.prof.pp_calls++;
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

ggml_status DenseRequest::prefill_equal_streams() {
    // Equal multi-stream prefill (e.g., llama-perplexity default 4x128 or batched-bench 4x128)
    const uint32_t max_tps_chunk = detail::prefill_time_cap(batch.graph_fa_streams, batch.n_gdn_layers > 0, batch.max_seq);
    const uint32_t chunk_tps_cap = std::min(batch.graph_fa_tps, max_tps_chunk);
    const bool per_stream_tags = (batch.graph_fa_streams > 1u);

    std::vector<int32_t> chunk_pos;

    for (uint32_t t0 = 0; t0 < batch.graph_fa_tps; t0 += chunk_tps_cap) {
        auto tp_pplan = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const uint32_t cur_tps = std::min(chunk_tps_cap, batch.graph_fa_tps - t0);
        const uint32_t cur_M = batch.graph_fa_streams * cur_tps;

        std::vector<uint32_t> tok_list;
        tok_list.reserve(cur_M);
        for (uint32_t s = 0; s < batch.graph_fa_streams; ++s) {
            for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                tok_list.push_back(s * batch.graph_fa_tps + t0 + ii);
            }
        }

        const uint32_t max_active_col = batch.last_active_kv(tok_list);
        const uint32_t kv_bucket = choose_kv_bucket(max_active_col + 1u, batch.max_seq);

        uint32_t kv_w_sub256[GqaAttentionConfig::kMaxTagStreams] = {};
        uint64_t kv_sub256_sig = 0;
        for (uint32_t s = 0; s < batch.graph_fa_streams && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            const uint32_t tok0 = s * batch.graph_fa_tps + t0;
            const uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[tok0] / batch.max_seq);
            const uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[tok0] % batch.max_seq);
            const uint64_t w_shift = static_cast<uint64_t>(strm) * batch.kv_stream_bytes +
                                     static_cast<uint64_t>(local_c) * batch.first_fa->head_dim * 2ULL;
            kv_w_sub256[s] = static_cast<uint32_t>(w_shift & 255ULL);
            kv_sub256_sig |= (static_cast<uint64_t>(kv_w_sub256[s] >> 4) << (s * 4u));
        }

        const bool chunk_rep_first = (t0 == 0u);
        const bool chunk_rep_last = (t0 + cur_tps >= batch.graph_fa_tps);
        const uint64_t chunk_rep_key = detail::recurrent_plan_key(
            state.gdn_n_seqs, 0, state.gdn_replay_n_pend, state.gdn_replay_keep && chunk_rep_last,
            chunk_rep_first ? state.gdn_replay_n_rep : nullptr);
        const bool state_only = state_only_chunk(tok_list);
        uint64_t plan_key = g.structural_hash ^
                            (static_cast<uint64_t>(state_only) << 59) ^
                            (static_cast<uint64_t>(cur_M) << 32) ^
                            (static_cast<uint64_t>(batch.graph_fa_streams) << 44) ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(per_stream_tags ? 3ULL : 1ULL) << 56) ^
                            chunk_rep_key;
        if (kv_sub256_sig != 0) {
            plan_key ^= (kv_sub256_sig * 0xbf58476d1ce4e5b9ULL);
        }

        CachedLlmPlan* plan = nullptr;
        auto lookup_or_build = [&](bool use_lru) -> CachedLlmPlan* {
            if (use_lru) {
                auto it = ctx.prefill_plans.find(plan_key);
                if (it != ctx.prefill_plans.end()) {
                    ctx.stats.plan_cache_hits++;
                    return &it->second;
                }
                ctx.stats.plan_cache_misses++;
                if (ctx.prefill_plans.size() >= BackendContext::kMaxPrefillPlans && !ctx.prefill_lru.empty()) {
                    uint64_t evict = ctx.prefill_lru.front();
                    ctx.prefill_lru.pop_front();
                    ctx.prefill_plans.erase(evict);
                }
            } else if (ctx.tail_prefill_key == plan_key && ctx.tail_prefill_plan.n_groups > 0) {
                ctx.stats.plan_cache_hits++;
                return &ctx.tail_prefill_plan;
            } else {
                ctx.stats.plan_cache_misses++;
            }

            LlmPlanExecConfig pcfg;
            pcfg.M = cur_M;
            pcfg.kv_bucket = kv_bucket;
            pcfg.max_seq = batch.max_seq;
            pcfg.fuse_head = false;
            pcfg.state_only_last = state_only;
            pcfg.fa_n_streams = batch.graph_fa_streams;
            pcfg.fa_per_token_kv_write = per_stream_tags;
            pcfg.fa_per_stream_kv_read = true;
            for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                pcfg.fa_kv_write_sub256_offs[s] = kv_w_sub256[s];
            }
            pcfg.share_recurrent_runs = batch.n_gdn_layers > 0 && !state.gdn_is_replay;
            pcfg.gdn_n_seqs = (batch.n_gdn_layers > 0) ? batch.graph_fa_streams : 1u;
            pcfg.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
            pcfg.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
            pcfg.gdn_is_replay = state.gdn_is_replay;
            pcfg.gdn_replay_keep = state.gdn_replay_keep && chunk_rep_last;
            pcfg.gdn_replay_n_pend = state.gdn_replay_n_pend;
            if (chunk_rep_first) {
                for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                    pcfg.gdn_replay_n_rep[s] = state.gdn_replay_n_rep[s];
                }
            }
            pcfg.gdn_spk_slot_stride = state.gdn_spk_slot_bytes;
            pcfg.gdn_spv_slot_stride = state.gdn_spv_slot_bytes;
            pcfg.gdn_spgb_slot_stride = state.gdn_spgb_slot_bytes;

            bool need_ext = false;
            CachedLlmPlan built = build_llm_plan(
                ctx, *rt, g, pcfg, state.gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
            if (use_lru) {
                auto ins = ctx.prefill_plans.emplace(plan_key, std::move(built));
                ctx.prefill_lru.push_back(plan_key);
                return &ins.first->second;
            }
            ctx.tail_prefill_plan = std::move(built);
            ctx.tail_prefill_key = plan_key;
            return &ctx.tail_prefill_plan;
        };
        plan = lookup_or_build(cur_tps == chunk_tps_cap);
        if (prof) ctx.prof.pp_plan_us += us_since(tp_pplan);

        auto tp_prope = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ctx.ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ctx.ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        batch.upload_wy(ctx, plan->neuron_layout);
        write_chunk_hidden_gathered(plan, tok_list);

        chunk_pos.resize(batch.mrope_used ? (4u * cur_M) : cur_M);
        for (uint32_t idx = 0; idx < cur_M; ++idx) {
            uint32_t m = tok_list[idx];
            if (!batch.mrope_used) {
                chunk_pos[idx] = ctx.host_pos_buf[m];
            } else {
                for (uint32_t ax = 0; ax < 4u; ++ax) {
                    chunk_pos[ax * cur_M + idx] = ctx.host_pos_buf[ax * g.M + m];
                }
            }
        }
        write_chunk_rope_and_mask(plan, chunk_pos.data(), tok_list, cur_M, kv_bucket);
        if (prof) ctx.prof.pp_rope_us += us_since(tp_prope);

        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        for (uint32_t s = 0; s < batch.graph_fa_streams; ++s) {
            uint32_t tok0 = s * batch.graph_fa_tps + t0;
            uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[tok0] / batch.max_seq);
            uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[tok0] % batch.max_seq);
            uint64_t r_base = batch.kv_buf->base_addr + static_cast<uint64_t>(strm) * batch.kv_stream_bytes;
            uint64_t w_base = (r_base + static_cast<uint64_t>(local_c) * batch.first_fa->head_dim * 2ULL) & ~255ULL;
            req.inputs.push_back({r_base, make_tagged_addr(kMultiKvReadTags[s], 0), 0});
            if (per_stream_tags) {
                req.inputs.push_back({w_base, make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
            } else {
                req.inputs.push_back({w_base, make_tagged_addr(kTagKvKWrite, 0), 0});
                req.inputs.push_back({w_base, make_tagged_addr(kTagKvVWrite, 0), 0});
            }
        }
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        bind_recurrent(req);
        auto tp_pnpu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ctx.stats.multi_fullnet_launches += plan->launch_prefill(*rt, req, *wbuf0);
        if (prof) ctx.prof.pp_npu_us += us_since(tp_pnpu);

        auto tp_ppost = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!state_only) collect_chunk_hidden(plan, tok_list, /*contiguous=*/false, 0u, cur_M);
        if (prof) ctx.prof.pp_post_us += us_since(tp_ppost);
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status DenseRequest::prefill_shared_kv() {
    // Unified-KV (n_kv_streams == 1) single-stream prefill OR arbitrary mixed Prefill+Decode!
    if (batch.n_kv_streams != 1u) {
        return GGML_STATUS_FAILED; // Fallback only if > 8 streams with non-contiguous multi-stream KV
    }

    // The physical write runs are independent of the columns read by
    // each logical stream. Keep their source order and omit only columns
    // that the entire stream masks out, as in the MoE prefill path.
    auto packed_prefill = [&](const std::vector<uint32_t>& tokens) {
        if (!batch.has_kv_rows || (batch.n_gdn_layers && batch.kv_rows_slices != state.gdn_n_seqs) ||
            (batch.kv_rows_slices == 1 && !batch.shifted && !detail::displaced_slice(ctx.host_kv_rows_buf.data(), batch.mask_cols)) ||
            env_flag("CV84X6_NO_COMPACT_KV")) return detail::PrefillRows{};
        auto packed = detail::PrefillRows::make(batch.kv_rows_slices, g.M, batch.max_seq, tokens,
                                               ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(), batch.mask_cols);
        if (batch.shifted) batch.kv_buf->order_rows(packed.view, &packed.columns);
        return packed;
    };
    // Slice a multi-sequence prompt in time, even without recurrent
    // layers. Cutting a [streams, time] pack at a flat 256-token boundary
    // drops the KV slice mapping and can change the projection K reduction.
    const auto chunk_streams = detail::prefill_streams(batch.n_gdn_layers ? state.gdn_n_seqs : 0u, batch.kv_rows_slices);
    const auto chunk_tps_cap = detail::prefill_time_cap(chunk_streams, batch.n_gdn_layers > 0, batch.max_seq);
    if (chunk_streams > 1u && g.M / chunk_streams > chunk_tps_cap) {
        const uint32_t tps = g.M / chunk_streams;
        std::vector<int32_t> chunk_pos;

        for (uint32_t t0 = 0; t0 < tps; t0 += chunk_tps_cap) {
            auto tp_pplan = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const uint32_t cur_tps = std::min(chunk_tps_cap, tps - t0);
            const uint32_t cur_M = chunk_streams * cur_tps;
            std::vector<uint32_t> tok_list;
            tok_list.reserve(cur_M);
            for (uint32_t s = 0; s < chunk_streams; ++s) {
                for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                    tok_list.push_back(s * tps + t0 + ii);
                }
            }
            const auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                return ctx.host_kidxs_buf[tok_list[i]];
            });
            const auto packed = packed_prefill(tok_list);
            const uint32_t need = packed.view.rows ? packed.view.longest : batch.last_active_kv(tok_list) + 1u;
            const uint32_t kv_bucket = choose_kv_bucket(need, batch.max_seq);

            LlmPlanExecConfig pcfg;
            pcfg.M = cur_M;
            pcfg.kv_bucket = kv_bucket;
            pcfg.max_seq = batch.max_seq;
            pcfg.fuse_head = false;
            pcfg.state_only_last = state_only_chunk(tok_list);
            pcfg.fa_kv_write_runs = runs;
            pcfg.index_streams = packed.view.rows;
            pcfg.fa_n_streams = std::max(1u, pcfg.index_streams);
            pcfg.gdn_n_seqs = state.gdn_n_seqs;
            pcfg.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
            pcfg.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
            pcfg.gdn_is_replay = state.gdn_is_replay;
            pcfg.gdn_replay_keep = state.gdn_replay_keep && (t0 + cur_tps >= tps);
            pcfg.gdn_replay_n_pend = state.gdn_replay_n_pend;
            if (t0 == 0u) {
                for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                    pcfg.gdn_replay_n_rep[s] = state.gdn_replay_n_rep[s];
                }
            }
            pcfg.gdn_spk_slot_stride = state.gdn_spk_slot_bytes;
            pcfg.gdn_spv_slot_stride = state.gdn_spv_slot_bytes;
            pcfg.gdn_spgb_slot_stride = state.gdn_spgb_slot_bytes;
            bool need_ext = false;
            ctx.tail_prefill_plan = build_llm_plan(
                ctx, *rt, g, pcfg, state.gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
            ctx.tail_prefill_key = 0;
            CachedLlmPlan* plan = &ctx.tail_prefill_plan;
            if (prof) ctx.prof.pp_plan_us += us_since(tp_pplan);

            auto tp_prope = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ctx.ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
            ctx.ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
            batch.upload_wy(ctx, plan->neuron_layout);
            write_chunk_hidden_gathered(plan, tok_list);

            chunk_pos.resize(batch.mrope_used ? (4u * cur_M) : cur_M);
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                uint32_t m = tok_list[idx];
                if (!batch.mrope_used) {
                    chunk_pos[idx] = ctx.host_pos_buf[m];
                } else {
                    for (uint32_t ax = 0; ax < 4u; ++ax) {
                        chunk_pos[ax * cur_M + idx] = ctx.host_pos_buf[ax * g.M + m];
                    }
                }
            }
            write_chunk_rope_and_mask(plan, chunk_pos.data(), tok_list, cur_M, kv_bucket, &packed);
            if (prof) ctx.prof.pp_rope_us += us_since(tp_prope);

            MultiFullnetRequest req;
            req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
            req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
            req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
            req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
            req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            bind_recurrent(req);
            auto tp_pnpu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ctx.stats.multi_fullnet_launches += plan->launch_prefill(*rt, req, *wbuf0);
            if (prof) ctx.prof.pp_npu_us += us_since(tp_pnpu);

            auto tp_ppost = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (!pcfg.state_only_last) collect_chunk_hidden(plan, tok_list, /*contiguous=*/false, 0u, cur_M);
            if (prof) ctx.prof.pp_post_us += us_since(tp_ppost);
        }

        return GGML_STATUS_SUCCESS;
    }

    // Check if k_idxs is one contiguous run (standard fast prefill) or multiple runs (mixed Prefill+Decode)
    const uint32_t chunk_cap = chunk_streams > 1u ? g.M : choose_prefill_chunk(g);
    std::vector<detail::PrefillGroup> mixed;
    if (!batch.n_gdn_layers && batch.has_kv_rows && batch.kv_rows_slices == 1 && !env_flag("CV84X6_NO_COMPACT_KV")) {
        mixed = detail::independent_prefill(g.M, g.n_outputs, ctx.host_kidxs_buf.data(),
                                           ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(),
                                           batch.mask_cols, batch.max_seq);
    }
    for (uint32_t c0 = 0, group = 0; c0 < g.M; ++group) {
        auto tp_pplan = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const uint32_t cur_M = mixed.empty() ? std::min(chunk_cap, g.M - c0) : mixed[group].rows;
        std::vector<uint32_t> tok_list(cur_M);
        for (uint32_t i = 0; i < cur_M; ++i) tok_list[i] = c0 + i;

        // Decompose this chunk's k_idxs into contiguous runs
        const auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
            return ctx.host_kidxs_buf[c0 + i];
        });

        const bool single_contiguous = (runs.size() == 1u);
        auto packed = mixed.empty() ? packed_prefill(tok_list) :
            detail::PrefillRows::make(mixed[group].streams, g.M, batch.max_seq, tok_list,
                                      ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(),
                                      batch.mask_cols, /*shared_map=*/true);
        if (!mixed.empty() && batch.shifted) batch.kv_buf->order_rows(packed.view, &packed.columns);
        const uint32_t need = packed.view.rows ? packed.view.longest : batch.last_active_kv(tok_list) + 1u;
        const bool use_256_prefill_bucket = single_contiguous && !batch.has_kv_rows && state.gdn_n_seqs == 1u;
        const uint32_t kv_bucket = choose_kv_bucket(need, batch.max_seq, use_256_prefill_bucket);

        const bool causal = use_256_prefill_bucket &&
                            (!state.gdn_is_replay || (batch.has_kq_mask && cur_M >= 256 && !env_flag("CV84X6_NO_REPLAY_CACHE"))) &&
                            detail::causal_suffix(cur_M, runs.front().cell_offset, kv_bucket,
                                batch.has_kq_mask ? ctx.host_mask_f16.data() + static_cast<size_t>(c0) * batch.mask_cols : nullptr,
                                batch.mask_cols);
        const bool chunk_rep_first = (c0 == 0u);
        const bool chunk_rep_last = (c0 + cur_M >= g.M);
        // Eight single-token streams and a single eight-token stream can
        // have the same M, KV span and physical write run. Their recurrent
        // state programs have different slot counts.
        const uint32_t chunk_seqs = batch.n_gdn_layers && cur_M == g.M ? state.gdn_n_seqs : 1u;
        const uint64_t kv_write_shift_raw =
            single_contiguous ? (runs[0].cell_offset * batch.first_fa->head_dim * 2ULL) : 0ULL;
        const uint32_t kv_write_sub256 = static_cast<uint32_t>(kv_write_shift_raw & 255ULL);
        const uint32_t kv_write_sub_cells =
            (batch.first_fa->head_dim > 0) ? (kv_write_sub256 / (batch.first_fa->head_dim * 2u)) : 0u;
        const bool state_only = state_only_chunk(tok_list);
        auto bind_streams = [&](LlmPlanExecConfig& pcfg) {
            pcfg.state_only_last = state_only;
            pcfg.gdn_n_seqs = chunk_seqs;
            pcfg.index_streams = packed.view.rows;
            pcfg.fa_n_streams = std::max(1u, pcfg.index_streams);
            if (!single_contiguous) {
                pcfg.fa_kv_write_runs = runs;
            } else if (pcfg.fa_n_streams > 1) {
                // The contiguous base has already been shifted down to a 256B boundary.
                pcfg.fa_kv_write_runs = {{0, cur_M, kv_write_sub_cells}};
            } else {
                pcfg.fa_kv_write_sub256_offs[0] = kv_write_sub256;
            }
        };
        uint64_t plan_key = g.structural_hash ^
                            (static_cast<uint64_t>(state_only) << 59) ^
                            (static_cast<uint64_t>(cur_M) << 32) ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(causal) << 58) ^
                            detail::recurrent_plan_key(chunk_seqs, packed.view.rows, state.gdn_replay_n_pend,
                                                       state.gdn_replay_keep && chunk_rep_last,
                                                       chunk_rep_first ? state.gdn_replay_n_rep : nullptr);
        if (kv_write_sub256 != 0) {
            plan_key ^= (static_cast<uint64_t>(kv_write_sub256) * 0xbf58476d1ce4e5b9ULL);
        }
        if (!single_contiguous) {
            plan_key ^= 0x52554E53ULL;
            for (const auto& r : runs) {
                // Run order matters when a slot is reclaimed or the
                // circular cache wraps during a mixed chunk.
                plan_key = (plan_key ^ (uint64_t(r.tok_start) << 32) ^ r.tok_len) * 0x94d049bb133111ebULL;
                plan_key = (plan_key ^ r.cell_offset) * 0xbf58476d1ce4e5b9ULL;
            }
        }

        CachedLlmPlan* plan = nullptr;
        if (single_contiguous && (cur_M == chunk_cap || cur_M == 1u)) {
            auto it = ctx.prefill_plans.find(plan_key);
            if (it != ctx.prefill_plans.end()) {
                plan = &it->second;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                if (ctx.prefill_plans.size() >= BackendContext::kMaxPrefillPlans && !ctx.prefill_lru.empty()) {
                    uint64_t evict = ctx.prefill_lru.front();
                    ctx.prefill_lru.pop_front();
                    ctx.prefill_plans.erase(evict);
                }
                LlmPlanExecConfig pcfg;
                pcfg.share_recurrent_runs = true;
                pcfg.M = cur_M;
                pcfg.kv_bucket = kv_bucket;
                pcfg.max_seq = batch.max_seq;
                pcfg.fuse_head = false;
                pcfg.fa_causal_suffix = causal;
                bind_streams(pcfg);
                pcfg.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
                pcfg.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
                pcfg.gdn_is_replay = state.gdn_is_replay;
                pcfg.gdn_replay_keep = state.gdn_replay_keep && chunk_rep_last;
                pcfg.gdn_replay_n_pend = state.gdn_replay_n_pend;
                if (chunk_rep_first) {
                    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                        pcfg.gdn_replay_n_rep[s] = state.gdn_replay_n_rep[s];
                    }
                }
                pcfg.gdn_spk_slot_stride = state.gdn_spk_slot_bytes;
                pcfg.gdn_spv_slot_stride = state.gdn_spv_slot_bytes;
                pcfg.gdn_spgb_slot_stride = state.gdn_spgb_slot_bytes;
                bool need_ext = false;
                CachedLlmPlan built = build_llm_plan(
                    ctx, *rt, g, pcfg, state.gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
                auto ins = ctx.prefill_plans.emplace(plan_key, std::move(built));
                ctx.prefill_lru.push_back(plan_key);
                plan = &ins.first->second;
            }
        } else {
            if (ctx.tail_prefill_key == plan_key && ctx.tail_prefill_plan.n_groups > 0) {
                plan = &ctx.tail_prefill_plan;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                LlmPlanExecConfig pcfg;
                pcfg.M = cur_M;
                pcfg.kv_bucket = kv_bucket;
                pcfg.max_seq = batch.max_seq;
                pcfg.fuse_head = false;
                pcfg.fa_causal_suffix = causal;
                bind_streams(pcfg);
                pcfg.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
                pcfg.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
                pcfg.gdn_is_replay = state.gdn_is_replay;
                pcfg.gdn_replay_keep = state.gdn_replay_keep && chunk_rep_last;
                pcfg.gdn_replay_n_pend = state.gdn_replay_n_pend;
                if (chunk_rep_first) {
                    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                        pcfg.gdn_replay_n_rep[s] = state.gdn_replay_n_rep[s];
                    }
                }
                pcfg.gdn_spk_slot_stride = state.gdn_spk_slot_bytes;
                pcfg.gdn_spv_slot_stride = state.gdn_spv_slot_bytes;
                pcfg.gdn_spgb_slot_stride = state.gdn_spgb_slot_bytes;
                bool need_ext = false;
                ctx.tail_prefill_plan = build_llm_plan(
                    ctx, *rt, g, pcfg, state.gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
                ctx.tail_prefill_key = plan_key;
                plan = &ctx.tail_prefill_plan;
            }
        }
        if (prof) ctx.prof.pp_plan_us += us_since(tp_pplan);

        auto tp_prope = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ctx.ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ctx.ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        batch.upload_wy(ctx, plan->neuron_layout);
        write_chunk_hidden_contiguous(plan, c0, cur_M);

        std::vector<int32_t> chunk_pos;
        const int32_t* chunk_pos_ptr = nullptr;
        if (!batch.mrope_used) {
            chunk_pos_ptr = ctx.host_pos_buf.data() + c0;
        } else {
            chunk_pos.resize(4u * cur_M);
            for (uint32_t axis = 0; axis < 4u; ++axis) {
                std::memcpy(chunk_pos.data() + axis * cur_M,
                            ctx.host_pos_buf.data() + axis * g.M + c0,
                            cur_M * sizeof(int32_t));
            }
            chunk_pos_ptr = chunk_pos.data();
        }
        write_chunk_rope_and_mask(plan, chunk_pos_ptr, tok_list, cur_M, kv_bucket, &packed);
        if (prof) ctx.prof.pp_rope_us += us_since(tp_prope);

        const uint64_t kv_write_shift = kv_write_shift_raw & ~255ULL;
        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
        req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
        req.inputs.push_back({batch.kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
        req.inputs.push_back({batch.kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        bind_recurrent(req);
        auto tp_pnpu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ctx.stats.multi_fullnet_launches += plan->launch_prefill(*rt, req, *wbuf0);
        if (prof) ctx.prof.pp_npu_us += us_since(tp_pnpu);

        auto tp_ppost = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!state_only) collect_chunk_hidden(plan, tok_list, /*contiguous=*/true, c0, cur_M);
        if (prof) ctx.prof.pp_post_us += us_since(tp_ppost);
        c0 += cur_M;
    }
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
