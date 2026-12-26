#include "request.hpp"
#include "recurrent_move.hpp"

#include <algorithm>

namespace cv84x6::backend {

ggml_status MoeRequest::prefill() {
    ctx.last_mask_kv_bucket = 0;
    const bool need_h_nextn_all = g.h_nextn_dev || (state.gdn_is_replay && g.h_nextn_tensor);
    const bool want_all_outputs = !g.inp_out_ids || need_h_nextn_all || g.final_hidden_tensor != nullptr;
    if (g.has_output_norm || g.has_lm_head || g.final_hidden_tensor != nullptr) {
        const size_t rows = want_all_outputs ? g.M : g.n_outputs;
        ctx.pending_hidden_bf16.assign(rows * g.hidden_size, 0);
    }

    const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
    const bool static_shexp = !env_flag("CV84X6_MOE_NO_STATIC_SHEXP");
    const bool wave_split_en = !env_flag("CV84X6_MOE_NO_WAVE_SPLIT");
    const size_t wave_div = static_cast<size_t>(std::clamp(env_int("CV84X6_MOE_WAVE_DIV", 4), 2, 16));
    const bool vec_s4 = !env_flag("CV84X6_MOE_NO_VEC_SCATTER");
    const bool cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZEROBUBBLE");

    const PrefillConfig config{want_all_outputs, gdn_fp32, static_shexp, wave_split_en, wave_div, vec_s4, cb_zb};
    const bool is_equal_multistream = batch.equal_streams(ctx);

    // Check single-stream contiguous layout
    bool is_single_contiguous = batch.n_kv_streams == 1u &&
        (!batch.has_kv_rows || (!batch.shifted && !detail::displaced_slice(ctx.host_kv_rows_buf.data(), batch.mask_cols)) ||
         env_flag("CV84X6_NO_COMPACT_KV"));
    if (is_single_contiguous) {
        const int64_t k0 = ctx.host_kidxs_buf[0];
        for (uint32_t m = 1; m < g.M; ++m) {
            if (ctx.host_kidxs_buf[m] != k0 + static_cast<int64_t>(m)) {
                is_single_contiguous = false;
                break;
            }
        }
    }

    if (is_equal_multistream &&
        (batch.n_gdn_layers == 0 || state.gdn_n_seqs == batch.graph_fa_streams) &&
        (batch.n_shortconv_layers == 0 || state.sc_n_seqs == batch.graph_fa_streams)) {
        // Equal Multi-Stream Prefill (e.g. llama-perplexity default n_seq=4!)
        const uint32_t max_tps_chunk = std::max<uint32_t>(1u, 1024u / batch.graph_fa_streams);
        for (uint32_t t0 = 0; t0 < batch.graph_fa_tps; t0 += max_tps_chunk) {
            const uint32_t cur_tps = std::min(max_tps_chunk, batch.graph_fa_tps - t0);
            const uint32_t cur_M = batch.graph_fa_streams * cur_tps;
            std::vector<uint32_t> tok_list(cur_M);
            for (uint32_t s = 0; s < batch.graph_fa_streams; ++s) {
                for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                    tok_list[s * cur_tps + ii] = s * batch.graph_fa_tps + t0 + ii;
                }
            }
            const uint32_t max_col = batch.last_active_kv(tok_list);
            const uint32_t kv_bucket = choose_kv_bucket(max_col + 1u, batch.max_seq);
            std::array<uint16_t, GqaAttentionConfig::kMaxTagStreams> kv_w_sub256{};
            for (uint32_t s = 0; s < batch.graph_fa_streams && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                const int64_t k_first = ctx.host_kidxs_buf[tok_list[s * cur_tps]];
                const uint32_t strm = static_cast<uint32_t>(k_first / batch.max_seq);
                const uint32_t local_c = static_cast<uint32_t>(k_first % batch.max_seq);
                const uint64_t raw_w = batch.kv_buf->base_addr + static_cast<uint64_t>(strm) * batch.kv_stream_bytes +
                                       static_cast<uint64_t>(local_c) * batch.first_fa->head_dim * 2ULL;
                kv_w_sub256[s] = static_cast<uint16_t>(raw_w & 255ULL);
            }
            uint64_t plan_key = g.structural_hash ^
                                (static_cast<uint64_t>(cur_M) << 32) ^
                                (static_cast<uint64_t>(batch.graph_fa_streams) << 44) ^
                                (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 56) ^
                                0x4D4F454DULL ^ make_cb(t0 == 0, t0 + cur_tps == batch.graph_fa_tps).replay_key;
            for (uint32_t s = 0; s < batch.graph_fa_streams && s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                if (kv_w_sub256[s] != 0u) {
                    plan_key ^= (static_cast<uint64_t>(kv_w_sub256[s]) + (static_cast<uint64_t>(s) << 8)) *
                                0xbf58476d1ce4e5b9ULL;
                    plan_key = (plan_key << 13) | (plan_key >> 51);
                }
            }
            CachedMoePrefillAttnPlan* plan = nullptr;
            auto it = ctx.moe_prefill_plans.find(plan_key);
            if (it != ctx.moe_prefill_plans.end()) {
                plan = &it->second;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                if (ctx.moe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans &&
                    !ctx.moe_prefill_lru.empty()) {
                    uint64_t ev = ctx.moe_prefill_lru.front();
                    ctx.moe_prefill_lru.pop_front();
                    ctx.moe_prefill_plans.erase(ev);
                }
                auto cb = make_cb(t0 == 0, t0 + cur_tps == batch.graph_fa_tps);
                cb.fa_n_streams = batch.graph_fa_streams;
                cb.fa_per_stream_kv_read = true;
                cb.fa_per_token_kv_write = true;
                cb.fa_kv_write_sub256_offs = kv_w_sub256;
                cb.gdn_n_seqs = (batch.n_gdn_layers > 0) ? state.gdn_n_seqs : 1u;
                cb.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
                cb.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
                cb.shortconv_n_seqs = (batch.n_shortconv_layers > 0) ? state.sc_n_seqs : 1u;
                cb.shortconv_slot_stride = state.sc_slot_bytes;
                auto ins = ctx.moe_prefill_plans.emplace(plan_key, build_prefill_attn_plan(config, cur_M, kv_bucket, cb));
                ctx.moe_prefill_lru.push_back(plan_key);
                plan = &ins.first->second;
            }
            auto make_ms_req = [&](size_t li) {
                MultiFullnetRequest req;
                req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
                if (g.layers[li].is_gdn) {
                    req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    state.bind_pending(req);
                } else if (g.layers[li].is_shortconv) {
                    if (state.has_shortconv_state) {
                        req.inputs.push_back({sc_rec_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    }
                } else {
                    for (uint32_t s = 0; s < batch.graph_fa_streams; ++s) {
                        const int64_t k_first = ctx.host_kidxs_buf[tok_list[s * cur_tps]];
                        const uint32_t strm = static_cast<uint32_t>(k_first / batch.max_seq);
                        const uint32_t local_c = static_cast<uint32_t>(k_first % batch.max_seq);
                        const uint64_t r_base = batch.kv_buf->base_addr + static_cast<uint64_t>(strm) * batch.kv_stream_bytes;
                        const uint64_t w_base = (r_base + static_cast<uint64_t>(local_c) * batch.first_fa->head_dim * 2ULL) & ~255ULL;
                        req.inputs.push_back({r_base, make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                        req.inputs.push_back({w_base, make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                    }
                }
                req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                plan->bind_prefill(li, req);
                return req;
            };
            run_moe_prefill_chunk(config, tok_list, plan, make_ms_req);
        }
    } else if (is_single_contiguous && batch.kv_rows_slices == 1u &&
               (batch.n_gdn_layers == 0 || state.gdn_n_seqs == 1u) &&
               (batch.n_shortconv_layers == 0 || state.sc_n_seqs == 1u)) {
        // Single-Stream Contiguous Prefill (pp64 / pp256 / pp512 / pp1024 / pp2048!)
        const uint32_t chunk_cap = std::min<uint32_t>(g.M, 2048u);
        const uint32_t start_pos = static_cast<uint32_t>(ctx.host_kidxs_buf[0]);
        for (uint32_t c0 = 0; c0 < g.M; c0 += chunk_cap) {
            const uint32_t cur_M = std::min(chunk_cap, g.M - c0);
            const uint32_t cur_kv_start = start_pos + c0;
            std::vector<uint32_t> tok_list(cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) tok_list[i] = c0 + i;
            const uint32_t max_col = batch.last_active_kv(tok_list);
            const uint32_t kv_bucket = choose_kv_bucket(max_col + 1u, batch.max_seq, cur_M >= 256u && !batch.has_kv_rows);
            const bool causal = !batch.has_kv_rows && detail::causal_suffix(cur_M, cur_kv_start, kv_bucket,
                batch.has_kq_mask ? ctx.host_mask_f16.data() + static_cast<size_t>(c0) * batch.mask_cols : nullptr, batch.mask_cols);
            const uint64_t raw_kv_w = batch.kv_buf->base_addr +
                                      static_cast<uint64_t>(cur_kv_start) * batch.first_fa->head_dim * 2ULL;
            const uint64_t aligned_kv_w = raw_kv_w & ~255ULL;
            const uint16_t kv_w_sub = static_cast<uint16_t>(raw_kv_w & 255ULL);
            uint64_t plan_key = g.structural_hash ^
                                (static_cast<uint64_t>(cur_M) << 32) ^
                                (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 56) ^
                                (static_cast<uint64_t>(static_shexp ? 1u : 0u) << 57) ^
                                (static_cast<uint64_t>(causal) << 58) ^
                                0x4D4F4550ULL ^ make_cb(c0 == 0, c0 + cur_M == g.M).replay_key;
            if (kv_w_sub != 0u) {
                plan_key ^= static_cast<uint64_t>(kv_w_sub) * 0xbf58476d1ce4e5b9ULL;
            }

            CachedMoePrefillAttnPlan* plan = nullptr;
            auto cb = make_cb(c0 == 0, c0 + cur_M == g.M);
            cb.fa_causal_suffix = causal;
            cb.fa_kv_write_sub256_offs[0] = kv_w_sub;
            cb.gdn_n_seqs = 1u;
            cb.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
            cb.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
            cb.shortconv_n_seqs = 1u;
            cb.shortconv_slot_stride = state.sc_slot_bytes;
            if (cur_M == chunk_cap) {
                auto it = ctx.moe_prefill_plans.find(plan_key);
                if (it != ctx.moe_prefill_plans.end()) {
                    plan = &it->second;
                    ctx.stats.plan_cache_hits++;
                } else {
                    ctx.stats.plan_cache_misses++;
                    if (ctx.moe_prefill_plans.size() >= BackendContext::kMaxPrefillPlans &&
                        !ctx.moe_prefill_lru.empty()) {
                        uint64_t ev = ctx.moe_prefill_lru.front();
                        ctx.moe_prefill_lru.pop_front();
                        ctx.moe_prefill_plans.erase(ev);
                    }
                    auto ins = ctx.moe_prefill_plans.emplace(plan_key, build_prefill_attn_plan(config, cur_M, kv_bucket, cb));
                    ctx.moe_prefill_lru.push_back(plan_key);
                    plan = &ins.first->second;
                }
            } else {
                if (ctx.tail_moe_prefill_key == plan_key && !ctx.tail_moe_prefill_plan.attn_router_cmds.empty()) {
                    plan = &ctx.tail_moe_prefill_plan;
                    ctx.stats.plan_cache_hits++;
                } else {
                    ctx.stats.plan_cache_misses++;
                    ctx.tail_moe_prefill_plan = build_prefill_attn_plan(config, cur_M, kv_bucket, cb);
                    ctx.tail_moe_prefill_key = plan_key;
                    plan = &ctx.tail_moe_prefill_plan;
                }
            }

            auto make_attn_req = [&](size_t li) {
                MultiFullnetRequest req;
                req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
                if (g.layers[li].is_gdn) {
                    req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    state.bind_pending(req);
                } else if (g.layers[li].is_shortconv) {
                    if (state.has_shortconv_state) {
                        req.inputs.push_back({sc_rec_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    }
                } else {
                    req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                    req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                    req.inputs.push_back({aligned_kv_w, make_tagged_addr(kTagKvKWrite, 0), 0});
                    req.inputs.push_back({aligned_kv_w, make_tagged_addr(kTagKvVWrite, 0), 0});
                }
                req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                plan->bind_prefill(li, req);
                return req;
            };
            run_moe_prefill_chunk(config, tok_list, plan, make_attn_req);
        }
    } else if (batch.n_kv_streams == 1u) {
        // A shared KV address space does not imply a single recurrent state.
        // Slice along time, keeping the same GDN/shortconv slots in each chunk.
        // Explicit write runs stay physical even with compacted KV reads.
        const uint32_t nseq = batch.n_gdn_layers
                                  ? state.gdn_n_seqs
                                  : (batch.n_shortconv_layers ? state.sc_n_seqs : batch.kv_rows_slices);
        if (!nseq || g.M % nseq != 0u) return GGML_STATUS_FAILED;
        const uint32_t tps = g.M / nseq;
        const uint32_t step = nseq == 1u ? tps : std::max(1u, 1024u / nseq);
        for (uint32_t t = 0; t < tps; t += step) {
            const uint32_t count = std::min(tps - t, step);
            const uint32_t cur_M = nseq * count;
            std::vector<uint32_t> tok_list(cur_M);
            for (uint32_t seq = 0; seq < nseq; ++seq) {
                for (uint32_t i = 0; i < count; ++i) {
                    tok_list[seq * count + i] = seq * tps + t + i;
                }
            }
            auto packed = batch.has_kv_rows && batch.kv_rows_slices == nseq &&
                          !env_flag("CV84X6_NO_COMPACT_KV")
                ? detail::PrefillRows::make(nseq, g.M, batch.max_seq, tok_list,
                                            ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(), batch.mask_cols)
                : detail::PrefillRows{};
            if (batch.shifted) batch.kv_buf->order_rows(packed.view, &packed.columns);
            const uint32_t need = packed.view.rows ? packed.view.longest
                                                   : batch.last_active_kv(tok_list) + 1u;
            const uint32_t kv_bucket = choose_kv_bucket(need, batch.max_seq);
            const auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
                return ctx.host_kidxs_buf[tok_list[i]];
            });
            auto cb = make_cb(t == 0, t + count == tps);
            cb.index_streams = packed.view.rows;
            cb.fa_n_streams = std::max(1u, cb.index_streams);
            cb.fa_kv_write_runs = runs;
            cb.gdn_n_seqs = batch.n_gdn_layers ? nseq : 1u;
            cb.gdn_conv_slot_stride = state.gdn_conv4_slot_bytes;
            cb.gdn_rec_slot_stride = state.gdn_rec_slot_bytes;
            cb.shortconv_n_seqs = batch.n_shortconv_layers ? nseq : 1u;
            cb.shortconv_slot_stride = state.sc_slot_bytes;
            CachedMoePrefillAttnPlan tmp_plan = build_prefill_attn_plan(config, cur_M, kv_bucket, cb);
            auto make_mixed_req = [&](size_t li) {
                MultiFullnetRequest req;
                req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                req.inputs.push_back({aux_base, make_tagged_addr(13u, 0), 0});
                if (g.layers[li].is_gdn) {
                    req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    state.bind_pending(req);
                } else if (g.layers[li].is_shortconv) {
                    if (state.has_shortconv_state) {
                        req.inputs.push_back({sc_rec_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                    }
                } else {
                    req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
                    req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
                    req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
                    req.inputs.push_back({batch.kv_buf->base_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
                }
                req.outputs.push_back({ctx.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                tmp_plan.bind_prefill(li, req);
                return req;
            };
            run_moe_prefill_chunk(config, tok_list, &tmp_plan, make_mixed_req, packed.view.rows ? &packed : nullptr);
        }
    } else {
        return GGML_STATUS_FAILED;
    }

    nextn.prefill(need_h_nextn_all);

    auto status = nextn.finish_prefill(*rt, NextTokenRows::HeadPolicy::MoE);
    if (status == GGML_STATUS_SUCCESS) ctx.stats.llm_fused_calls++;
    return status;
}

} // namespace cv84x6::backend
