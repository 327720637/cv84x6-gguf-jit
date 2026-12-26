#include "pp_internal.hpp"
#include "backend/hc/request.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace cv84x6::backend {

namespace {

// Slice a full-ubatch HcInputs + host buffers down to a single contiguous micro-chunk [c0, c0 + cur_M).
struct HcChunkContext {
    MatchedLlmGraph sub_g;
    HcInputs sub_inputs;
    std::vector<int64_t> kidxs;
    std::vector<int32_t> pos;
    std::vector<uint16_t> bf16_in;
    std::vector<uint16_t> ple_bf16;
    std::vector<int32_t> outids;
};

HcChunkContext slice_hc_chunk(const MatchedLlmGraph& stage_g,
                              const HcInputs& full_in,
                              const std::vector<int64_t>& full_kidxs,
                              const std::vector<int32_t>& full_pos,
                              bool mrope_used,
                              const std::vector<uint16_t>& full_bf16_in,
                              const std::vector<uint16_t>& full_ple_bf16,
                              uint32_t ple_emb_dim,
                              const PpChunkSpec& ck,
                              const QsaPoolChunkSlice* qsa_slice) {
    HcChunkContext out;
    const uint32_t cur_M = static_cast<uint32_t>(ck.tok_list.size());
    out.sub_g = stage_g;
    out.sub_g.M = cur_M;

    out.sub_inputs = full_in;
    out.kidxs.resize(cur_M);
    for (uint32_t i = 0; i < cur_M; ++i) {
        out.kidxs[i] = full_kidxs[ck.tok_list[i]];
    }
    if (!mrope_used) {
        out.pos.resize(cur_M);
        for (uint32_t i = 0; i < cur_M; ++i) out.pos[i] = full_pos[ck.tok_list[i]];
    } else {
        out.pos.resize(static_cast<size_t>(4u) * cur_M);
        for (uint32_t ax = 0; ax < 4u; ++ax) {
            for (uint32_t i = 0; i < cur_M; ++i) {
                out.pos[ax * cur_M + i] = full_pos[ax * stage_g.M + ck.tok_list[i]];
            }
        }
    }
    if (!full_bf16_in.empty()) {
        out.bf16_in.resize(static_cast<size_t>(cur_M) * stage_g.hidden_size);
        for (uint32_t i = 0; i < cur_M; ++i) {
            std::memcpy(out.bf16_in.data() + static_cast<size_t>(i) * stage_g.hidden_size,
                        full_bf16_in.data() + static_cast<size_t>(ck.tok_list[i]) * stage_g.hidden_size,
                        static_cast<size_t>(stage_g.hidden_size) * sizeof(uint16_t));
        }
    }
    if (!full_ple_bf16.empty() && ple_emb_dim > 0u) {
        out.ple_bf16.resize(static_cast<size_t>(cur_M) * ple_emb_dim);
        for (uint32_t i = 0; i < cur_M; ++i) {
            std::memcpy(out.ple_bf16.data() + static_cast<size_t>(i) * ple_emb_dim,
                        full_ple_bf16.data() + static_cast<size_t>(ck.tok_list[i]) * ple_emb_dim,
                        static_cast<size_t>(ple_emb_dim) * sizeof(uint16_t));
        }
    }

    if (full_in.n_qsa_layers > 0u) {
        out.sub_inputs.host_idx_k_idxs.resize(cur_M);
        out.sub_inputs.host_pool_mask_f16.resize(static_cast<size_t>(full_in.n_pool) * cur_M);
        const uint32_t tail_w = (full_in.qsa_kpool > 1u) ? (full_in.qsa_kpool - 1u) : 0u;
        out.sub_inputs.host_tail_idxs.resize(static_cast<size_t>(tail_w) * cur_M);
        for (uint32_t i = 0; i < cur_M; ++i) {
            const uint32_t m = ck.tok_list[i];
            out.sub_inputs.host_idx_k_idxs[i] = full_in.host_idx_k_idxs[m];
            if (full_in.n_pool > 0u) {
                std::memcpy(out.sub_inputs.host_pool_mask_f16.data() + static_cast<size_t>(i) * full_in.n_pool,
                            full_in.host_pool_mask_f16.data() + static_cast<size_t>(m) * full_in.n_pool,
                            static_cast<size_t>(full_in.n_pool) * sizeof(uint16_t));
            }
            if (tail_w > 0u) {
                std::memcpy(out.sub_inputs.host_tail_idxs.data() + static_cast<size_t>(i) * tail_w,
                            full_in.host_tail_idxs.data() + static_cast<size_t>(m) * tail_w,
                            static_cast<size_t>(tail_w) * sizeof(int32_t));
            }
        }
        if (qsa_slice) {
            out.sub_inputs.n_new_pools = qsa_slice->n_new_pools;
            out.sub_inputs.host_new_pool_idxs = qsa_slice->new_pool_idxs;
            out.sub_inputs.host_new_pool_rep = qsa_slice->new_pool_rep;
            out.sub_inputs.host_new_pool_pos = qsa_slice->new_pool_pos;
        }
    }
    return out;
}

void run_hc_stage_chunk_exec(BackendContext& sc,
                             BareRuntime* rt,
                             BufferContext* wbuf_r,
                             const MoeAuxPack& aux,
                             const HcHistory& history,
                             HcChunkContext& ck_ctx,
                             bool is_stage_in,
                             bool keep_out_in_ion,
                             uint16_t* collect_hc_rows_dst,
                             const std::vector<uint32_t>& tok_list,
                             const std::vector<int32_t>& full_outids,
                             uint32_t full_n_outputs) {
    sc.host_kidxs_buf = ck_ctx.kidxs;
    sc.host_pos_buf = ck_ctx.pos;
    if (!is_stage_in) {
        sc.host_bf16_in = ck_ctx.bf16_in;
    }
    sc.use_stage_in_ion = is_stage_in;
    sc.stage_output_keep_in_ion = keep_out_in_ion || (collect_hc_rows_dst != nullptr);

    HcRequest req{sc, ck_ctx.sub_g, rt, wbuf_r, ck_ctx.sub_inputs, aux};
    req.history = history;
    req.host_ple_bf16 = std::move(ck_ctx.ple_bf16);
    if (!req.prepare_visibility()) {
        throw std::runtime_error("cv84x6-pp-hc: prepare_visibility failed");
    }
    req.prepare_scratch();
    req.prepare_scores();
    ggml_status st = req.prefill();
    if (st != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("cv84x6-pp-hc: stage chunk prefill failed");
    }

    if (collect_hc_rows_dst != nullptr && full_n_outputs > 0u) {
        const size_t row_elems = static_cast<size_t>(ck_ctx.sub_g.hc_mult) * ck_ctx.sub_g.hidden_size;
        const size_t row_bytes = row_elems * sizeof(uint16_t);
        const uint64_t hc_base = sc.stage_out_hidden_off;
        const uint8_t* m_neu = (sc.opt_mmap_ion && sc.neuron_ion.is_mapped())
                                   ? static_cast<const uint8_t*>(sc.neuron_ion.map())
                                   : nullptr;
        auto grab_row = [&](uint32_t local_i, uint32_t out_i) {
            const uint64_t off = hc_base + static_cast<uint64_t>(local_i) * row_bytes;
            uint16_t* dst = collect_hc_rows_dst + static_cast<size_t>(out_i) * row_elems;
            if (m_neu) {
                sc.neuron_ion.invalidate(static_cast<size_t>(off), row_bytes);
                std::memcpy(dst, m_neu + off, row_bytes);
            } else {
                sc.neuron_ion.download(dst, row_bytes, static_cast<size_t>(off));
            }
        };
        if (full_outids.empty()) {
            for (uint32_t i = 0; i < tok_list.size(); ++i) {
                if (tok_list[i] < full_n_outputs) grab_row(i, tok_list[i]);
            }
        } else {
            for (uint32_t oi = 0; oi < full_n_outputs && oi < full_outids.size(); ++oi) {
                const int32_t tgt = full_outids[oi];
                for (uint32_t i = 0; i < tok_list.size(); ++i) {
                    if (static_cast<int32_t>(tok_list[i]) == tgt) {
                        grab_row(i, oi);
                        break;
                    }
                }
            }
        }
    }
}

} // namespace

ggml_status execute_multi_pp_hc(BackendContext& ctx,
                                MultiDeviceGroup& group,
                                const MatchedLlmGraph& g,
                                const std::vector<MatchedLlmGraph>& stage_g) {
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    if (n_ranks < 2u || stage_g.size() != n_ranks) return GGML_STATUS_FAILED;

    const bool use_c2c = env_flag("CV84X6_PP_C2C") && n_ranks == 2u && group.c2c_allreduce_ready() &&
                         !ctx.multi_link.force_host_xfer();
    const bool use_split_pool = !env_flag("CV84X6_NO_PP_SPLIT_POOL");
    const bool do_prof = env_flag("CV84X6_PP_PROFILE");

    // ------------------------------------------------------------------------
    // Path 1: Small-batch Decode / Verify (M <= 8) — sequential 4-stream HC handoff
    // ------------------------------------------------------------------------
    if (g.M <= GqaAttentionConfig::kMaxTagStreams) {
        if (ctx.pp_async_state) ctx.drain_pp_async();
        const size_t handoff_bytes =
            static_cast<size_t>(g.M) * g.hc_mult * g.hidden_size * sizeof(uint16_t);
        auto& pipe = ensure_pp_async_pipeline(ctx, group);

        for (size_t r = 0; r < n_ranks; ++r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& sg = stage_g[r];
            BareRuntime* rt = sc.dev_ctx->ensure_runtime();
            if (!rt) return GGML_STATUS_FAILED;
            BufferContext* wbuf_r = find_buffer(sg.layers[0].attn_norm_w->buffer);
            if (!wbuf_r) return GGML_STATUS_FAILED;

            sc.use_stage_in_ion = (r > 0u);
            sc.stage_output_keep_in_ion = (r + 1u < n_ranks);
            sc.stage_in_slot = 0u;
            sc.on_stage_in_consumed = nullptr;

            if (r > 0u) {
                auto& prev = *ctx.multi_sub_ctxs[r - 1u];
                sc.ensure_ion(sc.stage_in_ion, handoff_bytes);
                if (!use_c2c || !pipe.try_c2c_handoff(sc.stage_in_ion, 0,
                                                      prev.neuron_ion, prev.stage_out_hidden_off,
                                                      handoff_bytes)) {
                    ctx.multi_link.copy_d2d(sc.stage_in_ion, 0,
                                            prev.neuron_ion, prev.stage_out_hidden_off,
                                            handoff_bytes);
                }
            }

            HcInputs graph;
            if (!graph.resolve(sg, wbuf_r) || !graph.stage(sc, sg)) {
                sc.use_stage_in_ion = false;
                sc.stage_output_keep_in_ion = false;
                return GGML_STATUS_FAILED;
            }
            const auto& aux = ensure_moe_aux_pack(wbuf_r, *rt, sg);
            HcRequest req{sc, sg, rt, wbuf_r, graph, aux};
            if (!req.prepare_history() || !req.prepare_embeddings() || !req.prepare_visibility()) {
                sc.use_stage_in_ion = false;
                sc.stage_output_keep_in_ion = false;
                return GGML_STATUS_FAILED;
            }
            req.prepare_scratch();
            req.prepare_scores();
            ggml_status st = req.scratch.fast_decode ? req.decode() : req.prefill();
            sc.use_stage_in_ion = false;
            sc.stage_output_keep_in_ion = false;
            if (st != GGML_STATUS_SUCCESS) return st;
        }
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ------------------------------------------------------------------------
    // Path 2: Prefill (M > 8) — Micro-Batched Async Ping-Pong & Inter-Ubatch Async PP=2/4
    // ------------------------------------------------------------------------
    auto& pipe = ensure_pp_async_pipeline(ctx, group);
    pipe.clear_pending_async_logits();
    const size_t final_r = n_ranks - 1u;
    const bool has_outputs = (g.n_outputs > 0u) || g.final_hidden_tensor != nullptr ||
                             g.h_nextn_dev != nullptr || !g.sampled_rows.empty() ||
                             g.sampling_tail.valid;
    const bool async_enabled =
        (n_ranks >= 2u) && ctx.pp_inter_ubatch_allowed &&
        !env_flag("CV84X6_NO_PP_ASYNC") && !env_flag("CV84X6_NO_PP_INTER_UBATCH");
    const bool can_inter_ubatch_zero_out = async_enabled && !has_outputs;
    const bool can_inter_ubatch_async_logits =
        async_enabled && (g.n_outputs > 0u) && (g.logits_tensor != nullptr) &&
        stage_g[final_r].hc_head.active && stage_g[final_r].has_lm_head &&
        (g.final_hidden_tensor == nullptr) && (g.h_nextn_dev == nullptr) &&
        g.sampled_rows.empty() && !g.sampling_tail.valid;
    const bool stage1_already_busy = pipe.has_inflight();
    const bool use_async = (n_ranks >= 2u) && !env_flag("CV84X6_NO_PP_ASYNC");

    // Stage 0 preparation on main thread (NEVER touches sc1 while stage1_thr_ may be running!)
    auto& sc0 = *ctx.multi_sub_ctxs[0];
    BareRuntime* rt0 = sc0.dev_ctx->ensure_runtime();
    if (!rt0) return GGML_STATUS_FAILED;
    BufferContext* wbuf0 = find_buffer(stage_g[0].layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;

    HcInputs in0;
    if (!in0.resolve(stage_g[0], wbuf0) || !in0.stage(sc0, stage_g[0])) return GGML_STATUS_FAILED;
    const auto& aux0 = ensure_moe_aux_pack(wbuf0, *rt0, stage_g[0]);
    HcRequest prep0{sc0, stage_g[0], rt0, wbuf0, in0, aux0};
    sc0.use_stage_in_ion = false;
    sc0.stage_output_keep_in_ion = true;
    if (!prep0.prepare_history() || !prep0.prepare_embeddings() || !prep0.prepare_visibility()) {
        sc0.stage_output_keep_in_ion = false;
        return GGML_STATUS_FAILED;
    }

    // Check if recurrent state move requires synchronous drain (rare slot eviction/replay).
    const bool has_scopy =
        (in0.n_gdn_layers > 0 && !in0.first_gdn->gdn_rs_in_place &&
         in0.first_gdn->gdn_s_copy != nullptr);
    const bool need_sync_rs = (in0.n_gdn_layers > 0 && in0.first_gdn->gdn_is_replay);
    const bool allow_inter_ubatch = can_inter_ubatch_zero_out && !need_sync_rs && prep0.all_same_stream;
    const bool allow_async_logits = can_inter_ubatch_async_logits && !need_sync_rs && prep0.all_same_stream;
    const bool leave_inflight = allow_inter_ubatch || allow_async_logits;

    // Build micro-chunk schedule
    const bool inter_ubatch_chunk =
        allow_inter_ubatch ||
        (stage1_already_busy && use_async && (n_ranks >= 4u ? (g.M <= 2048u) : (g.M <= 1024u)));
    const uint32_t chunk_cap = choose_pp_micro_chunk_policy(
        g.M, /*is_moe=*/true, /*is_hc=*/true,
        inter_ubatch_chunk,
        env_int("CV84X6_PP_CHUNK", 0),
        n_ranks);

    std::vector<PpChunkSpec> chunks;
    if (prep0.all_same_stream) {
        for (uint32_t c0 = 0; c0 < g.M; c0 += chunk_cap) {
            const uint32_t cur_M = std::min(chunk_cap, g.M - c0);
            PpChunkSpec ck;
            ck.contiguous = true;
            ck.c0 = c0;
            ck.is_first = (c0 == 0u);
            ck.is_last = (c0 + cur_M >= g.M);
            ck.tok_list.resize(cur_M);
            for (uint32_t i = 0; i < cur_M; ++i) ck.tok_list[i] = c0 + i;
            chunks.push_back(std::move(ck));
        }
    } else if (prep0.history.gdn_n_seqs >= 2u &&
               prep0.history.gdn_n_seqs <= GqaAttentionConfig::kMaxTagStreams &&
               (g.M % prep0.history.gdn_n_seqs) == 0u) {
        const uint32_t streams = prep0.history.gdn_n_seqs;
        const uint32_t tps_total = g.M / streams;
        const uint32_t tps_cap = std::max<uint32_t>(1u, chunk_cap / streams);
        for (uint32_t t0 = 0; t0 < tps_total; t0 += tps_cap) {
            const uint32_t cur_tps = std::min(tps_cap, tps_total - t0);
            PpChunkSpec ck;
            ck.equal_multistream = true;
            ck.streams = streams;
            ck.tps = cur_tps;
            ck.t0 = t0;
            ck.is_first = (t0 == 0u);
            ck.is_last = (t0 + cur_tps >= tps_total);
            ck.tok_list.reserve(static_cast<size_t>(streams) * cur_tps);
            for (uint32_t s = 0; s < streams; ++s) {
                for (uint32_t i = 0; i < cur_tps; ++i) ck.tok_list.push_back(s * tps_total + t0 + i);
            }
            chunks.push_back(std::move(ck));
        }
    } else {
        // Fallback to single chunk for irregular multi-stream batches
        PpChunkSpec ck;
        ck.contiguous = true;
        ck.c0 = 0;
        ck.is_first = true;
        ck.is_last = true;
        ck.tok_list.resize(g.M);
        for (uint32_t i = 0; i < g.M; ++i) ck.tok_list[i] = i;
        chunks.push_back(std::move(ck));
    }

    // Partition QSA new pools across micro-chunks (100% bit-exact!)
    std::vector<std::vector<uint32_t>> chunk_toks;
    chunk_toks.reserve(chunks.size());
    uint32_t max_ck_M = 0;
    for (const auto& ck : chunks) {
        chunk_toks.push_back(ck.tok_list);
        max_ck_M = std::max(max_ck_M, static_cast<uint32_t>(ck.tok_list.size()));
    }
    const auto qsa_slices =
        (in0.n_qsa_layers > 0u)
            ? partition_qsa_new_pools_for_chunks(
                  chunk_toks, in0.host_idx_k_idxs.data(), g.M, in0.qsa_kpool,
                  in0.host_new_pool_idxs.data(), in0.host_new_pool_rep.data(),
                  in0.host_new_pool_pos.data(), in0.n_new_pools,
                  in0.first_fa->qsa.new_pool_pos != nullptr)
            : std::vector<QsaPoolChunkSlice>(chunks.size());

    const bool mrope_used = (in0.first_fa->rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t max_handoff_bytes =
        static_cast<size_t>(max_ck_M) * g.hc_mult * g.hidden_size * sizeof(uint16_t);

    // Snapshot Stage 0's host vectors (they're overwritten per chunk inside run_hc_stage_chunk_exec!)
    const auto full_kidxs = sc0.host_kidxs_buf;
    const auto full_pos = sc0.host_pos_buf;
    const auto full_bf16_in = sc0.host_bf16_in;
    std::vector<uint16_t> full_ple_bf16 = prep0.host_ple_bf16;
    uint32_t full_ple_emb_dim = prep0.ple_emb_dim;
    if (full_ple_bf16.empty() && g.has_ple) {
        // PLE layer may reside on a later PP stage (e.g., custom CV84X6_PP_SPLIT).
        // Look up the host PLE embedding table once and share across stages that have PLE.
        sc0.use_stage_in_ion = true;
        HcRequest ple_prep{sc0, g, rt0, wbuf0, in0, aux0};
        const bool ple_ok = ple_prep.prepare_embeddings();
        sc0.use_stage_in_ion = false;
        if (!ple_ok) {
            sc0.stage_output_keep_in_ion = false;
            return GGML_STATUS_FAILED;
        }
        full_ple_bf16 = std::move(ple_prep.host_ple_bf16);
        full_ple_emb_dim = ple_prep.ple_emb_dim;
    }
    const auto full_outids = sc0.host_outids_buf;
    const auto full_freq_factors = sc0.host_freq_factors;
    const auto full_llm_rope = sc0.llm_rope_table;
    const auto full_qsa_rope = sc0.qsa_rope_table;

    // ------------------------------------------------------------------------
    // Async N-Stage (N=2, 4, ...) Ping-Pong + Inter-Ubatch Async Pipeline Path
    // ------------------------------------------------------------------------
    if (use_async && !use_c2c) {
        pipe.ensure_handoff_capacity(max_handoff_bytes);

        // Owned packet for Stages 1..N-1 (zero pointers into transient llama.cpp cgraph tensors!).
        // Each `ranks[r]` entry is touched exclusively by rank `r`'s dedicated stage thread.
        struct RankHcState {
            MatchedLlmGraph sg;
            HcInputs in;
            bool history_prepared = false;
            HcHistory history;
            const MoeAuxPack* aux = nullptr;
            BufferContext* wbuf = nullptr;
        };
        struct MultiStageHcPacket {
            size_t n_ranks = 2;
            std::vector<RankHcState> ranks;
            std::vector<int64_t> kidxs;
            std::vector<int32_t> pos;
            std::vector<int32_t> outids;
            std::vector<uint16_t> ple_bf16;
            uint32_t ple_emb_dim = 0;
            std::vector<int32_t> scopy;
            bool has_prestaged_scopy = false;
            std::vector<float> freq_factors;
            RopeFreqTable llm_rope;
            RopeFreqTable qsa_rope;
            bool mrope_used = false;
            std::vector<uint16_t> collected_hc_rows;
            uint32_t full_n_outputs = 0;
            bool need_collect_rows = false;
        };
        auto pkt = std::make_shared<MultiStageHcPacket>();
        pkt->n_ranks = n_ranks;
        pkt->ranks.resize(n_ranks);
        for (size_t r = 1u; r < n_ranks; ++r) {
            auto& rs = pkt->ranks[r];
            rs.sg = stage_g[r];
            rs.wbuf = find_buffer(rs.sg.layers[0].attn_norm_w->buffer);
            if (!rs.wbuf || !rs.in.resolve(rs.sg, rs.wbuf)) {
                sc0.stage_output_keep_in_ion = false;
                return GGML_STATUS_FAILED;
            }
            // Copy staged metadata from in0 (identical QSA/KV batch metadata across stages, zero downstream sc touch!)
            rs.in.max_seq = in0.max_seq;
            rs.in.n_kv_streams = in0.n_kv_streams;
            rs.in.qsa_n_kv_override = in0.qsa_n_kv_override;
            rs.in.kv_stream_bytes =
                static_cast<uint64_t>(rs.in.first_fa->n_kv_heads) * rs.in.max_seq *
                rs.in.first_fa->head_dim * 2ULL;
            rs.in.n_pool = in0.n_pool;
            rs.in.n_new_pools = in0.n_new_pools;
            rs.in.host_idx_k_idxs = in0.host_idx_k_idxs;
            rs.in.host_pool_cells = in0.host_pool_cells;
            rs.in.host_pool_idxs = in0.host_pool_idxs;
            rs.in.host_pool_mask_f16 = in0.host_pool_mask_f16;
            rs.in.host_tail_idxs = in0.host_tail_idxs;
            rs.in.host_new_pool_idxs = in0.host_new_pool_idxs;
            rs.in.host_new_pool_rep = in0.host_new_pool_rep;
            rs.in.host_new_pool_pos = in0.host_new_pool_pos;
            if (leave_inflight) {
                for (auto& l : rs.sg.layers) {
                    l.k_cache_view = nullptr;
                    l.gdn_s_copy = nullptr;
                }
            }
        }
        pkt->kidxs = full_kidxs;
        pkt->pos = full_pos;
        pkt->outids = full_outids;
        if (!full_ple_bf16.empty() && full_ple_emb_dim > 0u) {
            bool any_downstream_ple = false;
            for (size_t r = 1u; r < n_ranks; ++r) {
                any_downstream_ple |= pkt->ranks[r].sg.has_ple;
            }
            if (any_downstream_ple) {
                pkt->ple_bf16 = full_ple_bf16;
                pkt->ple_emb_dim = full_ple_emb_dim;
            }
        }
        if (has_scopy) {
            pkt->scopy = sc0.host_scopy_buf;
            pkt->has_prestaged_scopy = true;
        }
        pkt->freq_factors = full_freq_factors;
        pkt->llm_rope = full_llm_rope;
        pkt->qsa_rope = full_qsa_rope;
        pkt->mrope_used = mrope_used;
        pkt->full_n_outputs = g.n_outputs;
        pkt->need_collect_rows = (g.n_outputs > 0u) && (chunks.size() > 1u || allow_async_logits);
        if (pkt->need_collect_rows) {
            pkt->collected_hc_rows.assign(
                static_cast<size_t>(g.n_outputs) * g.hc_mult * g.hidden_size, 0u);
        }

        // If recurrent sync is needed, drain first so downstream ranks can safely read gdn_s_copy.
        if (need_sync_rs) pipe.drain();

        const auto t_start = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        double s0_ms = 0.0;

        try {
            for (size_t k = 0; k < chunks.size(); ++k) {
                const auto& ck = chunks[k];
                const uint32_t cur_M = static_cast<uint32_t>(ck.tok_list.size());
                const size_t handoff_bytes =
                    static_cast<size_t>(cur_M) * g.hc_mult * g.hidden_size * sizeof(uint16_t);

                // 1. Run Stage 0 on chunk k
                const auto ts0 = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                {
                    MoeWorkerPoolSlotGuard pool_guard(0u, use_split_pool);
                    auto ck0 = slice_hc_chunk(stage_g[0], in0, full_kidxs, full_pos, mrope_used,
                                              full_bf16_in,
                                              stage_g[0].has_ple ? full_ple_bf16 : std::vector<uint16_t>{},
                                              stage_g[0].has_ple ? full_ple_emb_dim : 0u, ck,
                                              (in0.n_qsa_layers > 0u) ? &qsa_slices[k] : nullptr);
                    run_hc_stage_chunk_exec(sc0, rt0, wbuf0, aux0, prep0.history, ck0,
                                            /*is_stage_in=*/false, /*keep_out_in_ion=*/true,
                                            nullptr, ck.tok_list, full_outids, 0u);
                }
                if (do_prof) {
                    s0_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                }

                // 2. Copy Stage 0 output [cur_M, 4*H] -> ping-pong stage_out_ion[slot] (fast same-device D2D)
                const uint32_t slot = pipe.acquire_out_slot();
                IonBuffer& out_buf = (slot == 1u) ? sc0.stage_out_ion_b : sc0.stage_out_ion;
                copy_pp_stage_out_for_hop(out_buf, sc0.neuron_ion,
                                          static_cast<size_t>(sc0.stage_out_hidden_off), handoff_bytes,
                                          ctx.multi_sub_ctxs[1]->dev_ctx->supports_mmap(),
                                          ctx.multi_link.force_host_xfer());
                rt0->sync_all();

                // 3. Enqueue async transfer + Stages 1..N-1 execution for chunk k
                const bool is_last_chunk = (k + 1u == chunks.size());
                const QsaPoolChunkSlice qslice_copy = (in0.n_qsa_layers > 0u) ? qsa_slices[k] : QsaPoolChunkSlice{};
                std::vector<std::function<void()>> stage_fns;
                stage_fns.reserve(n_ranks - 1u);
                for (size_t r = 1u; r < n_ranks; ++r) {
                    const PpChunkSpec ck_copy = ck;
                    const bool is_last_rank = (r + 1u == n_ranks);
                    stage_fns.emplace_back([&, pkt, ck_copy, qslice_copy, r, is_last_rank, is_last_chunk,
                                            allow_async_logits, use_split_pool]() {
                        auto& sc = *ctx.multi_sub_ctxs[r];
                        auto& rs = pkt->ranks[r];
                        BareRuntime* rt = sc.dev_ctx->ensure_runtime();
                        if (!rt) throw std::runtime_error("cv84x6-pp-hc: missing rank runtime");
                        MoeWorkerPoolSlotGuard pool_guard(static_cast<uint32_t>(r & 1u), use_split_pool);

                        if (!rs.history_prepared) {
                            sc.host_kidxs_buf = pkt->kidxs;
                            sc.host_pos_buf = pkt->pos;
                            sc.host_outids_buf = pkt->outids;
                            if (pkt->has_prestaged_scopy) {
                                sc.host_scopy_buf = pkt->scopy;
                                sc.has_prestaged_scopy = true;
                            } else {
                                sc.has_prestaged_scopy = false;
                            }
                            sc.host_freq_factors = pkt->freq_factors;
                            sc.llm_rope_table = pkt->llm_rope;
                            sc.qsa_rope_table = pkt->qsa_rope;
                            // Register KV layouts once on rank r's kv_buf
                            {
                                std::lock_guard<std::mutex> lk(rs.in.kv_buf->mu);
                                if (rs.in.kv_buf->kv_layouts.empty()) {
                                    const uint64_t total_kv_b =
                                        static_cast<uint64_t>(rs.in.n_kv_streams) * rs.in.kv_stream_bytes;
                                    for (const auto& l : rs.sg.layers) {
                                        if (l.is_gdn) continue;
                                        for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                                            if (!kt) continue;
                                            const uint64_t boff = rs.in.kv_buf->offset_of(kt);
                                            KvTensorLayout kvl;
                                            kvl.base_off = boff;
                                            kvl.end_off = boff + total_kv_b;
                                            kvl.n_kv_heads = l.n_kv_heads;
                                            kvl.max_seq = rs.in.max_seq;
                                            kvl.head_dim = l.head_dim;
                                            kvl.n_streams = rs.in.n_kv_streams;
                                            rs.in.kv_buf->kv_layouts[boff] = kvl;
                                        }
                                    }
                                }
                            }
                            rs.aux = &ensure_moe_aux_pack(rs.wbuf, *rt, rs.sg);
                            HcRequest hprep{sc, rs.sg, rt, rs.wbuf, rs.in, *rs.aux};
                            if (!hprep.prepare_history()) {
                                throw std::runtime_error("cv84x6-pp-hc: rank prepare_history failed");
                            }
                            rs.history = hprep.history;
                            rs.history_prepared = true;
                        }

                        struct HcStageFlagGuard {
                            BackendContext& c;
                            explicit HcStageFlagGuard(BackendContext& bc) : c(bc) {}
                            ~HcStageFlagGuard() {
                                c.use_stage_in_ion = false;
                                c.stage_output_keep_in_ion = false;
                            }
                        } flag_guard(sc);

                        auto ckr = slice_hc_chunk(
                            rs.sg, rs.in, pkt->kidxs, pkt->pos, pkt->mrope_used,
                            {},
                            rs.sg.has_ple ? pkt->ple_bf16 : std::vector<uint16_t>{},
                            rs.sg.has_ple ? pkt->ple_emb_dim : 0u,
                            ck_copy,
                            (rs.in.n_qsa_layers > 0u) ? &qslice_copy : nullptr);
                        const bool single_chunk_direct_head =
                            is_last_rank && !pkt->need_collect_rows && is_last_chunk && (pkt->full_n_outputs > 0u);
                        if (single_chunk_direct_head) {
                            sc.host_outids_buf = pkt->outids;
                        }
                        run_hc_stage_chunk_exec(
                            sc, rt, rs.wbuf, *rs.aux, rs.history, ckr,
                            /*is_stage_in=*/true,
                            /*keep_out_in_ion=*/(!is_last_rank || !single_chunk_direct_head),
                            (is_last_rank && pkt->need_collect_rows) ? pkt->collected_hc_rows.data() : nullptr,
                            ck_copy.tok_list, pkt->outids, is_last_rank ? pkt->full_n_outputs : 0u);

                        // Final chunk on final rank with multi-chunk output collection -> run hc_head + lm_head ONCE
                        if (is_last_rank && is_last_chunk && pkt->need_collect_rows &&
                            pkt->full_n_outputs > 0u && !allow_async_logits) {
                            HcRequest head_req{sc, rs.sg, rt, rs.wbuf, rs.in, *rs.aux};
                            head_req.history = rs.history;
                            const uint32_t head_M =
                                std::max(pkt->full_n_outputs, static_cast<uint32_t>(ck_copy.tok_list.size()));
                            head_req.scratch.neuron = plan_neuron_layout(
                                head_M, rs.sg.hidden_size, rs.in.max_ffn_exp,
                                rs.in.n_heads ? rs.in.n_heads : 16u,
                                rs.in.n_kv_heads ? rs.in.n_kv_heads : 2u,
                                rs.in.head_dim ? rs.in.head_dim : 256u,
                                rs.in.any_attn_gate, rs.in.gdn_nk, rs.in.gdn_nv, rs.in.gdn_hd, false);
                            head_req.scratch.moe = plan_moe_scratch_layout(
                                head_M, rs.sg.hidden_size, rs.in.max_ffn_exp, rs.in.max_top_k,
                                rs.in.max_ffn_shexp, true);
                            head_req.scratch.hc = plan_qwen4_scratch_layout(
                                head_M, rs.sg.hidden_size, rs.sg.hc_mult, rs.sg.hc_low_rank,
                                0u, 0u, rs.history.gdn_n_seqs, rs.in.idx_n_heads, rs.in.idx_head_dim);
                            head_req.scratch.moe_base = head_req.scratch.neuron.total_bytes;
                            head_req.scratch.q4_base = head_req.scratch.moe_base + head_req.scratch.moe.total_bytes;
                            ggml_status hst = head_req.publish_prefill_hc_rows(
                                pkt->collected_hc_rows.data(), pkt->full_n_outputs);
                            if (hst != GGML_STATUS_SUCCESS) {
                                throw std::runtime_error("cv84x6-pp-hc: publish_prefill_hc_rows failed");
                            }
                        }
                    });
                }
                pipe.submit_handoff(slot, handoff_bytes, std::move(stage_fns));
            }
        } catch (...) {
            sc0.stage_output_keep_in_ion = false;
            pipe.drain();
            throw;
        }

        sc0.stage_output_keep_in_ion = false;
        if (allow_async_logits) {
            const uint32_t max_rows_for_head = std::max(pkt->full_n_outputs, max_ck_M);
            pipe.set_pending_async_logits(
                g.logits_tensor,
                [&, pkt, final_r, max_rows_for_head, use_split_pool](void* dst, size_t offset, size_t size) {
                    auto& sc = *ctx.multi_sub_ctxs[final_r];
                    auto& rs = pkt->ranks[final_r];
                    BareRuntime* rt = sc.dev_ctx->ensure_runtime();
                    if (!rt || !rs.aux) {
                        throw std::runtime_error("cv84x6-pp-hc: missing final rank state for async logits");
                    }
                    MoeWorkerPoolSlotGuard pool_guard(static_cast<uint32_t>(final_r & 1u), use_split_pool);
                    HcRequest head_req{sc, rs.sg, rt, rs.wbuf, rs.in, *rs.aux};
                    head_req.history = rs.history;
                    head_req.scratch.neuron = plan_neuron_layout(
                        max_rows_for_head, rs.sg.hidden_size, rs.in.max_ffn_exp,
                        rs.in.n_heads ? rs.in.n_heads : 16u,
                        rs.in.n_kv_heads ? rs.in.n_kv_heads : 2u,
                        rs.in.head_dim ? rs.in.head_dim : 256u,
                        rs.in.any_attn_gate, rs.in.gdn_nk, rs.in.gdn_nv, rs.in.gdn_hd, false);
                    head_req.scratch.moe = plan_moe_scratch_layout(
                        max_rows_for_head, rs.sg.hidden_size, rs.in.max_ffn_exp, rs.in.max_top_k,
                        rs.in.max_ffn_shexp, true);
                    head_req.scratch.hc = plan_qwen4_scratch_layout(
                        max_rows_for_head, rs.sg.hidden_size, rs.sg.hc_mult, rs.sg.hc_low_rank,
                        0u, 0u, rs.history.gdn_n_seqs, rs.in.idx_n_heads, rs.in.idx_head_dim);
                    head_req.scratch.moe_base = head_req.scratch.neuron.total_bytes;
                    head_req.scratch.q4_base = head_req.scratch.moe_base + head_req.scratch.moe.total_bytes;
                    if (!head_req.publish_prefill_hc_rows_to_host(
                            pkt->collected_hc_rows.data(), pkt->full_n_outputs, dst, offset, size)) {
                        throw std::runtime_error("cv84x6-pp-hc: publish_prefill_hc_rows_to_host failed");
                    }
                });
        } else if (!allow_inter_ubatch) {
            pipe.drain();
        }
        if (do_prof) {
            const double wall_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
            std::fprintf(stderr,
                         "[cv84x6-pp-prof] hc N=%zu M=%u chunks=%zu inter_async=%d async_logits=%d s0=%.2fms wall=%.2fms "
                         "sN_cum=%.2fms(%llu) xfer_cum=%.2fms(%llu)\n",
                         n_ranks, g.M, chunks.size(), leave_inflight ? 1 : 0, allow_async_logits ? 1 : 0, s0_ms, wall_ms,
                         pipe.stage_us_total() / 1000.0,
                         (unsigned long long)pipe.stage_count(),
                         pipe.xfer_us_total() / 1000.0,
                         (unsigned long long)pipe.xfer_count());
        }
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ------------------------------------------------------------------------
    // Synchronous Lockstep Fallback (CV84X6_NO_PP_ASYNC=1 or CV84X6_PP_C2C=1)
    // ------------------------------------------------------------------------
    if (ctx.pp_async_state) ctx.drain_pp_async();
    std::vector<HcInputs> stage_in(n_ranks);
    std::vector<HcHistory> stage_hist(n_ranks);
    std::vector<const MoeAuxPack*> stage_aux(n_ranks, nullptr);
    std::vector<BufferContext*> stage_wbuf(n_ranks, nullptr);
    stage_in[0] = std::move(in0);
    stage_hist[0] = prep0.history;
    stage_aux[0] = &aux0;
    stage_wbuf[0] = wbuf0;

    for (size_t r = 1; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        BareRuntime* rt = sc.dev_ctx->ensure_runtime();
        if (!rt) return GGML_STATUS_FAILED;
        stage_wbuf[r] = find_buffer(stage_g[r].layers[0].attn_norm_w->buffer);
        if (!stage_wbuf[r] || !stage_in[r].resolve(stage_g[r], stage_wbuf[r]) ||
            !stage_in[r].stage(sc, stage_g[r])) {
            return GGML_STATUS_FAILED;
        }
        stage_aux[r] = &ensure_moe_aux_pack(stage_wbuf[r], *rt, stage_g[r]);
        sc.use_stage_in_ion = true;
        sc.stage_output_keep_in_ion = (r + 1u < n_ranks);
        sc.stage_in_slot = 0u;
        sc.on_stage_in_consumed = nullptr;
        HcRequest req{sc, stage_g[r], rt, stage_wbuf[r], stage_in[r], *stage_aux[r]};
        if (!req.prepare_history() || !req.prepare_embeddings()) return GGML_STATUS_FAILED;
        stage_hist[r] = req.history;
        sc.ensure_ion(sc.stage_in_ion, max_handoff_bytes);
    }

    const bool need_collect = (g.n_outputs > 0u) && (chunks.size() > 1u);
    std::vector<uint16_t> collected_rows(
        need_collect ? (static_cast<size_t>(g.n_outputs) * g.hc_mult * g.hidden_size) : 0u, 0u);

    const size_t K = chunks.size();
    for (size_t step = 0; step < K + n_ranks - 1u; ++step) {
        group.parallel_run([&](size_t r) {
            if (step < r || step - r >= K) return;
            const size_t k = step - r;
            auto& sc = *ctx.multi_sub_ctxs[r];
            MoeWorkerPoolSlotGuard pool_guard(static_cast<uint32_t>(r & 1u), use_split_pool);
            auto ck_ctx = slice_hc_chunk(
                stage_g[r], stage_in[r], full_kidxs, full_pos, mrope_used,
                (r == 0u) ? full_bf16_in : std::vector<uint16_t>{},
                stage_g[r].has_ple ? full_ple_bf16 : std::vector<uint16_t>{},
                stage_g[r].has_ple ? full_ple_emb_dim : 0u,
                chunks[k], (stage_in[r].n_qsa_layers > 0u) ? &qsa_slices[k] : nullptr);
            const bool is_last_rank = (r + 1u == n_ranks);
            const bool direct_head = is_last_rank && !need_collect && (k + 1u == K) && (g.n_outputs > 0u);
            if (direct_head) sc.host_outids_buf = full_outids;
            run_hc_stage_chunk_exec(
                sc, sc.dev_ctx->ensure_runtime(), stage_wbuf[r], *stage_aux[r], stage_hist[r], ck_ctx,
                /*is_stage_in=*/(r > 0u),
                /*keep_out_in_ion=*/(!is_last_rank || !direct_head),
                (is_last_rank && need_collect) ? collected_rows.data() : nullptr,
                chunks[k].tok_list, full_outids, g.n_outputs);
        });
        for (size_t r = n_ranks - 1u; r >= 1u; --r) {
            if (step < (r - 1u) || step - (r - 1u) >= K) continue;
            const auto& ck = chunks[step - (r - 1u)];
            const size_t bytes = ck.tok_list.size() * g.hc_mult * g.hidden_size * sizeof(uint16_t);
            auto& src_sc = *ctx.multi_sub_ctxs[r - 1u];
            auto& dst_sc = *ctx.multi_sub_ctxs[r];
            if (!use_c2c || !pipe.try_c2c_handoff(dst_sc.stage_in_ion, 0,
                                                  src_sc.neuron_ion, src_sc.stage_out_hidden_off,
                                                  bytes)) {
                ctx.multi_link.copy_d2d(dst_sc.stage_in_ion, 0,
                                        src_sc.neuron_ion, src_sc.stage_out_hidden_off,
                                        bytes);
            }
        }
    }

    for (size_t r = 0; r < n_ranks; ++r) {
        ctx.multi_sub_ctxs[r]->use_stage_in_ion = false;
        ctx.multi_sub_ctxs[r]->stage_output_keep_in_ion = false;
    }

    if (need_collect) {
        auto& last_sc = *ctx.multi_sub_ctxs[n_ranks - 1u];
        BareRuntime* rt_last = last_sc.dev_ctx->ensure_runtime();
        HcRequest head_req{last_sc, stage_g[n_ranks - 1u], rt_last, stage_wbuf[n_ranks - 1u],
                           stage_in[n_ranks - 1u], *stage_aux[n_ranks - 1u]};
        head_req.history = stage_hist[n_ranks - 1u];
        const uint32_t head_M = std::max(g.n_outputs, max_ck_M);
        head_req.scratch.neuron = plan_neuron_layout(
            head_M, stage_g[n_ranks - 1u].hidden_size, stage_in[n_ranks - 1u].max_ffn_exp,
            stage_in[n_ranks - 1u].n_heads ? stage_in[n_ranks - 1u].n_heads : 16u,
            stage_in[n_ranks - 1u].n_kv_heads ? stage_in[n_ranks - 1u].n_kv_heads : 2u,
            stage_in[n_ranks - 1u].head_dim ? stage_in[n_ranks - 1u].head_dim : 256u,
            stage_in[n_ranks - 1u].any_attn_gate, stage_in[n_ranks - 1u].gdn_nk,
            stage_in[n_ranks - 1u].gdn_nv, stage_in[n_ranks - 1u].gdn_hd, false);
        head_req.scratch.moe = plan_moe_scratch_layout(
            head_M, stage_g[n_ranks - 1u].hidden_size, stage_in[n_ranks - 1u].max_ffn_exp,
            stage_in[n_ranks - 1u].max_top_k, stage_in[n_ranks - 1u].max_ffn_shexp, true);
        head_req.scratch.hc = plan_qwen4_scratch_layout(
            head_M, stage_g[n_ranks - 1u].hidden_size, stage_g[n_ranks - 1u].hc_mult,
            stage_g[n_ranks - 1u].hc_low_rank, 0u, 0u, stage_hist[n_ranks - 1u].gdn_n_seqs,
            stage_in[n_ranks - 1u].idx_n_heads, stage_in[n_ranks - 1u].idx_head_dim);
        head_req.scratch.moe_base = head_req.scratch.neuron.total_bytes;
        head_req.scratch.q4_base = head_req.scratch.moe_base + head_req.scratch.moe.total_bytes;
        ggml_status hst = head_req.publish_prefill_hc_rows(collected_rows.data(), g.n_outputs);
        if (hst != GGML_STATUS_SUCCESS) return hst;
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
