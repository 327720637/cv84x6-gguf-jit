#include "mtp.hpp"
#include "expert_gather.hpp"
#include "mtp_request.hpp"
#include "multi/tp_exec_internal.hpp"
#include "multi/tp_rank_tensor.hpp"
#include "sequence.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

namespace {

MatchedMtpGraph rank_draft(const MatchedMtpGraph& m, size_t rank) {
    // Use the same views as a target layer, including the physical GQA
    // and intermediate widths. The shared hidden-row store lives on rank 0.
    MatchedLlmGraph graph;
    graph.layers = m.layers;
    graph.structural_hash = m.structural_hash;
    const auto local = remap_matched_graph_for_rank(graph, rank, 0, 1, false, 0x4d5450ULL);
    MatchedMtpGraph part = m;
    part.layers = local.layers;
    part.structural_hash = local.structural_hash;
    auto bind = [](const ggml_tensor*& t, size_t r) {
        t = remap_tensor_for_rank(t, r);
        if (t && t->buffer) {
            auto* buf = find_buffer(t->buffer);
            if (buf && buf->multi) throw std::runtime_error("unplaced draft tensor: " + std::string(t->name));
        }
    };
    bind(part.enorm_w, rank);
    bind(part.hnorm_w, rank);
    bind(part.eh_proj_w, rank);
    bind(part.eh_proj_b, rank);
    bind(part.shared_head_norm_w, rank);
    if (part.tok_embd_weight && part.tok_embd_weight->buffer) {
        auto* eb = find_buffer(part.tok_embd_weight->buffer);
        bool keep_virtual = false;
        if (eb && eb->multi) {
            eb->multi->finalize_layout();
            if (const auto* pl = eb->multi->find_placement(eb->offset_of(part.tok_embd_weight));
                pl && pl->kind == TensorShardKind::ColSplit) {
                keep_virtual = true;
            }
        }
        if (!keep_virtual) bind(part.tok_embd_weight, rank);
    }
    part.h_nextn_src = nextn_store_on_rank_zero(part.h_nextn_src);
    part.h_nextn_dev = nextn_store_on_rank_zero(part.h_nextn_dev);
    bind(part.d2t_tensor, 0);
    if (part.has_lm_head) {
        bind(part.lm_head_w, rank);
        bind(part.lm_head_b, rank);
        part.draft_vocab_size = static_cast<uint32_t>(part.lm_head_w->ne[1]);
    }
    return part;
}

bool split_width(uint32_t full, uint32_t first, uint32_t second) {
    if (first == full && second == full) return false;
    if (!first || !second || first + second != full) throw std::invalid_argument("inconsistent draft shards");
    return true;
}

ggml_status execute_tp_draft(BackendContext& ctx, const MatchedMtpGraph& m) {
    if (ctx.dev_ctx->multi_mode != MultiChipMode::Tp || m.layers[0].is_moe ||
        !ctx.ensure_multi_sub_ctxs() || ctx.multi_sub_ctxs.size() != 2) return GGML_STATUS_FAILED;
    auto* group = ctx.dev_ctx->ensure_multi_group();
    if (!group) return GGML_STATUS_FAILED;
    const bool force_host = force_host_xfer_env();
    ctx.multi_link.set_force_host_xfer(force_host);
    const auto g0 = rank_draft(m, 0);
    const auto g1 = rank_draft(m, 1);
    const auto& l = m.layers[0];
    const auto& a = g0.layers[0];
    const auto& b = g1.layers[0];
    const bool attn = split_width(l.n_heads, a.n_heads, b.n_heads);
    const bool ffn = split_width(l.ffn_size, a.ffn_size, b.ffn_size);
    if (m.has_lm_head && split_width(m.draft_vocab_size, g0.draft_vocab_size, g1.draft_vocab_size)) {
        const uint32_t align = is_aligned_shardable(m.draft_vocab_size, 2) ? 16u : 1u;
        if (m.draft_vocab_size % 2 || aligned_shard_len(m.draft_vocab_size, 2, 0, align) != g0.draft_vocab_size)
            return GGML_STATUS_FAILED;
    }
    if ((attn && l.wo_b) || l.has_gated_ple || l.ffn_post_norm_w || l.out_scale ||
        !a.n_kv_heads || !b.n_kv_heads) return GGML_STATUS_FAILED;

    auto& sc0 = *ctx.multi_sub_ctxs[0];
    auto& sc1 = *ctx.multi_sub_ctxs[1];
    MtpRequest first{sc0, g0, sc0.dev_ctx->ensure_runtime(), ctx.profile};
    MtpRequest second{sc1, g1, sc1.dev_ctx->ensure_runtime(), ctx.profile};
    first.reduce_attention = second.reduce_attention = attn;
    first.reduce_ffn = second.reduce_ffn = ffn;
    if (force_host || !group->c2c_allreduce_ready()) {
        first.host_link = second.host_link = &ctx.multi_link;
    }
    // The mapping indexes the gathered vocabulary, never a local head.
    MtpRequest output{ctx, m, first.rt, ctx.profile};
    if (!first.rt || !second.rt || !output.prepare_d2t(g0.d2t_tensor)) return GGML_STATUS_FAILED;
    // Avoid thread-pool condvar wakeups on tiny M <= 8 draft steps when Rank 1
    // only needs metadata and receives inputs via hardware C2C broadcast.
    if (m.M <= 8u && !first.host_link) {
        if (!first.prepare() || !second.prepare()) return GGML_STATUS_FAILED;
    } else {
        std::array<bool, 2> prep_ok{false, false};
        group->parallel_run([&](size_t rank) {
            prep_ok[rank] = (rank ? second : first).prepare();
        });
        if (!prep_ok[0] || !prep_ok[1]) return GGML_STATUS_FAILED;
    }

    ctx.begin_logits_generation();
    first.execute_chunks(&second, group);
    first.publish_hidden();
    if (m.has_lm_head && m.n_outputs) {
        if (!first.fused_lm_ran || !second.fused_lm_ran) {
            group->parallel_run([&](size_t rank) { (rank ? second : first).execute_head(); });
        }
        if (!first.fused_lm_ran || !second.fused_lm_ran) return GGML_STATUS_FAILED;
        output.fused_lm_ran = true;
        output.publish_logits(group, g0.draft_vocab_size);
    }
    ctx.stats.mtp_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace

ggml_status execute_matched_mtp_graph(BackendContext& ctx, const MatchedMtpGraph& m) {
    if (m.layers.empty()) return GGML_STATUS_FAILED;
    if (!m.has_enorm_hnorm || m.post_proj_w != nullptr || m.layers.size() > 1u || m.layers[0].kv_shared) {
        return execute_matched_assistant_mtp_graph(ctx, m);
    }
    if (m.layers.size() != 1u || m.layers[0].is_gdn) {
        return GGML_STATUS_FAILED;
    }
    if (ctx.dev_ctx->is_multi_virtual) return execute_tp_draft(ctx, m);
    const bool prof = ctx.profile;
    auto tp_tot0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    MtpRequest request{ctx, m, rt, prof};
    if (!request.prepare_d2t(m.d2t_tensor) || !request.prepare()) return GGML_STATUS_FAILED;
    request.execute_chunks();
    request.publish_hidden();
    request.execute_head();
    request.publish_logits();
    if (prof) {
        const double tot_dt = us_since(tp_tot0);
        ctx.prof.mtp_calls++;
        if (m.M == 1u) {
            ctx.prof.mtp_draft_calls++;
            ctx.prof.mtp_draft_npu_us += request.mtp_npu_us_acc;
            ctx.prof.mtp_draft_total_us += tot_dt;
        } else {
            ctx.prof.mtp_catchup_total_us += tot_dt;
        }
    }
    ctx.stats.mtp_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

bool MtpRequest::prepare() {
    wbuf0 = find_buffer(m.enorm_w->buffer);
    kv_buf = find_buffer(l.k_cache->buffer);
    if (!wbuf0 || !kv_buf) return false;

    if (m.hnorm_w->buffer != m.enorm_w->buffer ||
        m.eh_proj_w->buffer != m.enorm_w->buffer ||
        l.attn_norm_w->buffer != m.enorm_w->buffer ||
        (l.is_moe ? l.moe.down_exps_w : l.w_down)->buffer != m.enorm_w->buffer) {
        return false;
    }

    head_wbuf = find_buffer(m.shared_head_norm_w->buffer);
    if (!head_wbuf) return false;
    if (m.has_lm_head && m.lm_head_w->buffer != m.shared_head_norm_w->buffer) {
        return false;
    }

    // Treat the speculative head as a separate one-layer graph. Its
    // weights, including the router, may reside outside the target buffer.
    if (l.is_moe) {
        if (!resolve_moe_layer_weights(l, wbuf0, experts) || !experts.gate_sliced.enabled() ||
            !experts.up_sliced.enabled() || !experts.down_sliced.enabled()) return false;
        draft.layers = m.layers;
        draft.hidden_size = m.hidden_size;
        draft.has_moe = true;
        draft.structural_hash = m.structural_hash;
        aux = &ensure_moe_aux_pack(wbuf0, *rt, draft);
    }

    // Resolve eh_proj weight format (quantized dq2 OR dense BF16)
    if (m.eh_proj_w->type == GGML_TYPE_BF16) {
        eh_is_bf16 = true;
        eh_w_off = wbuf0->offset_of(m.eh_proj_w);
    } else {
        BufferContext* tmp_b = nullptr;
        if (!resolve_weight_meta(m.eh_proj_w, tmp_b, eh_meta)) return false;
        eh_w_off = eh_meta.w_offset;
        eh_q_off = eh_meta.q_offset;
    }

    // Resolve optional lm_head weight format (quantized dq2 OR dense BF16)
    if (m.has_lm_head) {
        if (m.lm_head_w->type == GGML_TYPE_BF16) {
            lm_is_bf16 = true;
            lm_w_off = head_wbuf->offset_of(m.lm_head_w);
        } else {
            BufferContext* tmp_b = nullptr;
            if (!resolve_weight_meta(m.lm_head_w, tmp_b, lm_meta)) return false;
            lm_w_off = lm_meta.w_offset;
            lm_q_off = lm_meta.q_offset;
        }
    }

    max_seq = static_cast<uint32_t>(l.k_cache->ne[1]);
    const uint32_t n_kv_streams = static_cast<uint32_t>(std::max<int64_t>(1, l.k_cache->ne[2]));
    const uint64_t kv_stream_bytes =
        static_cast<uint64_t>(l.n_kv_heads) * max_seq * l.head_dim * 2ULL;
    if (n_kv_streams != 1u) {
        return false;
    }

    // Register head-major KV cache layout for MTP KV save/restore transparency
    {
        std::lock_guard<std::mutex> lk(kv_buf->mu);
        if (kv_buf->kv_layouts.empty()) {
            const uint64_t total_kv_bytes = static_cast<uint64_t>(n_kv_streams) * kv_stream_bytes;
            for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                if (!kt) continue;
                const uint64_t boff = kv_buf->offset_of(kt);
                KvTensorLayout kvl;
                kvl.base_off = boff;
                kvl.end_off = boff + total_kv_bytes;
                kvl.n_kv_heads = l.n_kv_heads;
                kvl.max_seq = max_seq;
                kvl.head_dim = l.head_dim;
                kvl.n_streams = n_kv_streams;
                kv_buf->kv_layouts[boff] = kvl;
            }
        }
    }

    // Read k_idxs [M] I64
    ctx.host_kidxs_buf.resize(m.M);
    if (!read_tensor_to_host(l.k_idxs, ctx.host_kidxs_buf.data(), m.M * sizeof(int64_t))) {
        return false;
    }
    for (uint32_t i = 0; i < m.M; ++i) {
        if (ctx.host_kidxs_buf[i] < 0 ||
            static_cast<uint64_t>(ctx.host_kidxs_buf[i]) >= static_cast<uint64_t>(max_seq)) {
            return false;
        }
    }

    // Read RoPE positions + optional freq_factors
    mrope_used = (l.rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * m.M) : m.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(l.rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return false;
    }
    if (l.rope.freq_factors != nullptr) {
        const size_t ff_n = static_cast<size_t>(ggml_nelements(l.rope.freq_factors));
        ctx.host_freq_factors.resize(ff_n);
        if (!read_tensor_to_host(l.rope.freq_factors, ctx.host_freq_factors.data(), ff_n * sizeof(float))) {
            return false;
        }
        freq_factors_ptr = ctx.host_freq_factors.data();
    }
    if (ctx.opt_incr_rope) {
        if (!ctx.mtp_rope_table.matches(l.rope, l.head_dim, freq_factors_ptr)) {
            build_rope_freq_table(l.rope, freq_factors_ptr, l.head_dim, ctx.mtp_rope_table);
        }
    }

    // Read kq_mask + optional kv_rows
    has_kq_mask = (l.kq_mask != nullptr);
    has_kv_rows = (l.kv_rows != nullptr);
    if (has_kq_mask) {
        mask_cols = static_cast<uint32_t>(l.kq_mask->ne[0]);
        const size_t mask_elems = static_cast<size_t>(mask_cols) * m.M;
        ctx.host_mask_f16.resize(mask_elems);
        if (!read_tensor_to_host(l.kq_mask, ctx.host_mask_f16.data(), mask_elems * sizeof(uint16_t))) {
            return false;
        }
    }
    if (has_kv_rows) {
        kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, l.kv_rows->ne[1]));
        if (!has_kq_mask || l.kv_rows->ne[0] != mask_cols || m.M % kv_rows_slices) return false;
        const size_t r_elems = static_cast<size_t>(l.kv_rows->ne[0]) * kv_rows_slices;
        ctx.host_kv_rows_buf.resize(r_elems);
        if (!read_tensor_to_host(l.kv_rows, ctx.host_kv_rows_buf.data(), r_elems * sizeof(int32_t))) {
            return false;
        }
    }

    // Read optional inp_out_ids
    if (!input.prepare_output_ids(ctx, m)) return false;

    return input.prepare_rows(ctx, m, m.hidden_size);
}

bool MtpRequest::prepare_d2t(const ggml_tensor* ids) {
    if (!m.has_d2t) return true;
    const size_t count = m.draft_vocab_size;
    if (!ids || ids->ne[0] != m.draft_vocab_size || !count ||
        (ids->type != GGML_TYPE_I32 && ids->type != GGML_TYPE_I64)) return false;

    // An I64 host view must survive prepare_rows(), which reuses the
    // context's hidden-row indices while collecting recurrent inputs.
    const bool host = !ids->buffer || ggml_backend_buffer_is_host(ids->buffer);
    if (host && ids->type == GGML_TYPE_I32) {
        d2t_ptr = static_cast<const int32_t*>(ids->data);
        return d2t_ptr != nullptr;
    }
    const auto convert = [&](const std::vector<int64_t>& src, std::vector<int32_t>& dst) {
        dst.resize(count);
        for (size_t i = 0; i < count; ++i) dst[i] = static_cast<int32_t>(src[i]);
    };
    if (host) {
        if (!ids->data) return false;
        std::vector<int64_t> tmp(count);
        std::memcpy(tmp.data(), ids->data, count * sizeof(int64_t));
        convert(tmp, d2t_host);
        d2t_ptr = d2t_host.data();
        return true;
    }
    auto* buf = find_buffer(ids->buffer);
    if (!buf) return false;
    const uint64_t offset = buf->offset_of(ids);
    std::lock_guard<std::mutex> lk(buf->mu);
    auto it = buf->d2t_host_cache.find(offset);
    if (it == buf->d2t_host_cache.end()) {
        std::vector<int32_t> map(count);
        if (ids->type == GGML_TYPE_I32) {
            buf->read_raw(offset, map.data(), count * sizeof(int32_t));
        } else {
            std::vector<int64_t> tmp(count);
            buf->read_raw(offset, tmp.data(), count * sizeof(int64_t));
            convert(tmp, map);
        }
        it = buf->d2t_host_cache.emplace(offset, std::move(map)).first;
    }
    if (it->second.size() != count) return false;
    d2t_ptr = it->second.data();
    return true;
}

uint32_t MtpRequest::begin_chunks() {
    ctx.begin_logits_generation();
    ctx.last_mask_kv_bucket = 0;

    // Collect full-sequence h_nextn BF16 rows across chunks (for M=1, directly from neuron_ion!)
    // Limit the unrolled expert command size while amortizing large input projections.
    const uint32_t routed_rows = env_flag("CV84X6_MTP_SMALL_CHUNK") ? 8u : 32u;
    const uint32_t chunk_cap = std::min(m.M, l.is_moe ? routed_rows : 256u);
    single_launch_draft = (m.M <= 8u && m.has_lm_head && input.outids_identity);
    if (!single_launch_draft) {
        collected_norm_bf16.assign(static_cast<size_t>(m.M) * m.hidden_size, 0);
    }
    return chunk_cap;
}

CachedMtpPlan* MtpRequest::stage_chunk(uint32_t c0, uint32_t chunk_cap) {
    const detail::AttentionMask mask_view(
        ctx.host_kidxs_buf.data(), has_kq_mask ? ctx.host_mask_f16.data() : nullptr,
        has_kv_rows ? ctx.host_kv_rows_buf.data() : nullptr, max_seq, mask_cols, m.M, kv_rows_slices);
    auto compute_max_active_kv = [&](uint32_t start, uint32_t count) {
        return mask_view.last(count, [&](uint32_t i) { return start + i; });
    };
    auto fill_mask_rows = [&](uint32_t start, uint32_t count, uint32_t bucket, float* out) {
        for (uint32_t i = 0; i < count; ++i) mask_view.fill(start + i, bucket, out + size_t(i) * bucket);
    };

    const uint32_t cur_M = std::min(chunk_cap, m.M - c0);
    const auto runs = detail::kv_write_runs(cur_M, [&](uint32_t i) {
        return ctx.host_kidxs_buf[c0 + i];
    });
    const bool single_contiguous = (runs.size() == 1u);
    const uint32_t max_active_col = compute_max_active_kv(c0, cur_M);
    // For single-layer dense speculative draft (cur_M <= 8), step KV buckets in
    // 512-token increments (bounded by max_seq) to avoid 64->128->256->512 cold
    // plan churn across a short generation while reading <= 1 MiB extra KV.
    const uint32_t kv_bucket =
        (cur_M <= 8u && !l.is_moe)
            ? std::min(align_up(std::max<uint32_t>(max_active_col + 1u, 512u), 512u),
                       align_up(max_seq, 64u))
            : choose_kv_bucket(max_active_col + 1u, max_seq, cur_M > 16u && !l.is_moe);
    const bool fuse_lm_here = (c0 == 0u && cur_M == m.M && single_launch_draft);
    const bool want_c2c_bcast = has_sccl && !host_link && !l.is_moe && cur_M <= 8u &&
                                !env_flag("CV84X6_NO_C2C_BCAST");
    const uint64_t raw_kv_write_shift =
        single_contiguous ? (runs[0].cell_offset * l.head_dim * 2ULL) : 0ULL;
    const uint64_t kv_write_shift = raw_kv_write_shift & ~255ULL;
    const uint16_t kv_w_sub256 = static_cast<uint16_t>(raw_kv_write_shift & 255ULL);

    uint64_t plan_key = m.structural_hash ^
                        (static_cast<uint64_t>(cur_M) << 32) ^
                        (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                        (static_cast<uint64_t>(fuse_lm_here ? 1u : 0u) << 48) ^
                        (static_cast<uint64_t>(want_c2c_bcast ? 1u : 0u) << 49);
    if (single_contiguous && kv_w_sub256 != 0u) {
        plan_key ^= (static_cast<uint64_t>(kv_w_sub256) * 0xbf58476d1ce4e5b9ULL);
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

    CachedMtpPlan* plan = nullptr;
    if (host_link) {
        auto* plans = ensure_tp_cache(ctx).draft_plans.get_or_build(plan_key, ctx.stats, 1u, [&](auto& rank) {
            const auto writes = single_contiguous ? std::vector<KvWriteRun>{} : runs;
            rank[0].tail = build_mtp_plan(cur_M, kv_bucket, fuse_lm_here, writes, kv_w_sub256,
                                          &rank[0].before_reduce);
        });
        host_parts = &plans->front().before_reduce;
        plan = &plans->front().tail;
    } else if (single_contiguous && (cur_M == 1u || cur_M == chunk_cap)) {
        auto it = ctx.mtp_plans.find(plan_key);
        if (it != ctx.mtp_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.mtp_plans.size() >= BackendContext::kMaxMtpPlans && !ctx.mtp_lru.empty()) {
                uint64_t ev = ctx.mtp_lru.front();
                ctx.mtp_lru.pop_front();
                ctx.mtp_plans.erase(ev);
            }
            std::vector<KvWriteRun> empty_runs;
            auto ins = ctx.mtp_plans.emplace(
                plan_key, build_mtp_plan(cur_M, kv_bucket, fuse_lm_here, empty_runs, kv_w_sub256));
            ctx.mtp_lru.push_back(plan_key);
            plan = &ins.first->second;
        }
    } else {
        if (ctx.tail_mtp_key == plan_key && plan_key != 0 && ctx.tail_mtp_plan.chunk_M == cur_M) {
            plan = &ctx.tail_mtp_plan;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            std::vector<KvWriteRun> pass_runs = single_contiguous ? std::vector<KvWriteRun>{} : runs;
            ctx.tail_mtp_plan = build_mtp_plan(cur_M, kv_bucket, fuse_lm_here, pass_runs, kv_w_sub256);
            ctx.tail_mtp_key = plan_key;
            plan = &ctx.tail_mtp_plan;
        }
    }
    last_nl = plan->neuron_layout;

    ctx.ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
    ctx.ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
    if (plan->includes_lm_head) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_M) * m.draft_vocab_size * sizeof(uint16_t));
    }

    const bool skip_host_inputs = plan->c2c_bcast_inputs && has_sccl && (sccl_info.rank > 0u);
    if (!skip_host_inputs) {
        // Upload e_in & h_in into mapped neuron_ion
        const size_t chunk_bytes = static_cast<size_t>(cur_M) * m.hidden_size * sizeof(uint16_t);
        uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (m_neu) {
            auto* dst_e = reinterpret_cast<uint16_t*>(m_neu + plan->neuron_layout.e_in);
            if (input.use_fused_e_get_rows) {
                dequant_embd_rows_to_bf16(m.tok_embd_weight, input.embd_gt, input.tok_ids_ptr + c0, cur_M,
                                          m.hidden_size, m.tok_embd_scale, dst_e);
            } else {
                std::memcpy(dst_e, ctx.host_bf16_in.data() + static_cast<size_t>(c0) * m.hidden_size, chunk_bytes);
            }
            std::memcpy(m_neu + plan->neuron_layout.h_in,
                        ctx.host_bf16_h_in.data() + static_cast<size_t>(c0) * m.hidden_size, chunk_bytes);
            const size_t e_off = static_cast<size_t>(plan->neuron_layout.e_in);
            const size_t h_off = static_cast<size_t>(plan->neuron_layout.h_in);
            const size_t lo = std::min(e_off, h_off);
            const size_t hi = std::max(e_off, h_off) + chunk_bytes;
            if (hi - lo <= 2u * chunk_bytes + 4096u) {
                ctx.neuron_ion.flush(lo, hi - lo);
            } else {
                ctx.neuron_ion.flush(e_off, chunk_bytes);
                ctx.neuron_ion.flush(h_off, chunk_bytes);
            }
        } else {
            if (input.use_fused_e_get_rows) {
                ctx.host_bf16_in.resize(static_cast<size_t>(cur_M) * m.hidden_size);
                dequant_embd_rows_to_bf16(m.tok_embd_weight, input.embd_gt, input.tok_ids_ptr + c0, cur_M,
                                          m.hidden_size, m.tok_embd_scale, ctx.host_bf16_in.data());
                ctx.neuron_ion.upload(ctx.host_bf16_in.data(), chunk_bytes, plan->neuron_layout.e_in);
            } else {
                ctx.neuron_ion.upload(ctx.host_bf16_in.data() + static_cast<size_t>(c0) * m.hidden_size,
                                      chunk_bytes, plan->neuron_layout.e_in);
            }
            ctx.neuron_ion.upload(ctx.host_bf16_h_in.data() + static_cast<size_t>(c0) * m.hidden_size,
                                  chunk_bytes, plan->neuron_layout.h_in);
        }

        // Fill RoPE + Attention mask
        std::vector<int32_t> chunk_pos;
        const int32_t* chunk_pos_ptr = nullptr;
        if (!mrope_used) {
            chunk_pos_ptr = ctx.host_pos_buf.data() + c0;
        } else {
            chunk_pos.resize(4u * cur_M);
            for (uint32_t ax = 0; ax < 4u; ++ax) {
                std::memcpy(chunk_pos.data() + ax * cur_M,
                            ctx.host_pos_buf.data() + ax * m.M + c0, cur_M * sizeof(int32_t));
            }
            chunk_pos_ptr = chunk_pos.data();
        }
        auto fill_rope_mask = [&](uint8_t* base_p) {
            auto* cos_p = reinterpret_cast<float*>(base_p + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(base_p + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(base_p + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.mtp_rope_table, chunk_pos_ptr, cur_M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(l.rope, chunk_pos_ptr, freq_factors_ptr, cur_M, l.head_dim, cos_p, sin_p);
            }
            fill_mask_rows(c0, cur_M, kv_bucket, mask_p);
        };
        uint8_t* m_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (m_rope) {
            fill_rope_mask(m_rope);
            ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
        } else {
            ctx.host_rope_buf.resize(plan->rope_layout.total_bytes);
            fill_rope_mask(ctx.host_rope_buf.data());
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
        }
    }

    // Launch 1 SINGLE 4-core MULTI_FULLNET for the entire MTP step!
    // kv_write_shift is already aligned down to 256 B; sub-256 B remainder lives in kv_w_sub256.
    const uint64_t kv_w_addr = kv_buf->base_addr + kv_write_shift;
    if (plan->includes_lm_head) fused_lm_ran = true;

    const bool use_prep = !host_link;
    if (use_prep) {
        const uint64_t ahash = ctx.neuron_ion.device_addr() ^
                               (kv_buf->base_addr * 0x9e3779b97f4a7c15ULL) ^
                               (wbuf0->base_addr * 0xbf58476d1ce4e5b9ULL) ^
                               (ctx.rope_mask_ion.device_addr() * 0x94d049bb133111ebULL) ^
                               (head_wbuf->base_addr * 0x517cc1b727220a95ULL) ^
                               (aux ? aux->aux_ion.device_addr() : 0ULL) ^
                               (plan->includes_lm_head ? ctx.logits_ion.device_addr() : 0ULL) ^
                               (has_sccl ? ((static_cast<uint64_t>(sccl_info.rank) << 8) ^ static_cast<uint64_t>(sccl_info.enabled()) ^ 0x2545f4914f6cdd1dULL) : 0ULL);
        if (plan->prep_addrs_hash != ahash || plan->fused_prep.empty()) {
            plan->prep_addrs_hash = ahash;
            MultiFullnetRequest& req = ctx.launch_req;
            req.reset_keep_capacity();
            req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
            plan->kv_w_input_idx = static_cast<int32_t>(req.inputs.size());
            req.inputs.push_back({kv_w_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
            req.inputs.push_back({kv_w_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
            req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            req.inputs.push_back({head_wbuf->base_addr, make_tagged_addr(kTagHeadWeights, 0), 0});
            if (aux) {
                req.inputs.push_back({aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
            }
            if (plan->includes_lm_head) {
                req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            }
            if (has_sccl) req.sccl = sccl_info;
            plan->cmd.fill_request(req);
            rt->prepare_launch(req, plan->fused_prep);
        } else if (plan->kv_w_input_idx >= 0) {
            plan->fused_prep.patch_input_addr(plan->kv_w_input_idx, kv_w_addr);
            plan->fused_prep.patch_input_addr(plan->kv_w_input_idx + 1, kv_w_addr);
        }
        return plan;
    }

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
    req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
    req.inputs.push_back({kv_w_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
    req.inputs.push_back({kv_w_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
    req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    req.inputs.push_back({head_wbuf->base_addr, make_tagged_addr(kTagHeadWeights, 0), 0});
    if (aux) {
        req.inputs.push_back({aux->aux_ion.device_addr(), make_tagged_addr(13u, 0), 0});
    }
    if (plan->includes_lm_head) {
        req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    }
    plan->cmd.fill_request(req);
    return plan;
}

void MtpRequest::finish_chunk(uint32_t c0, const CachedMtpPlan& plan) {
    ctx.stats.multi_fullnet_launches++;
    const uint32_t cur_M = plan.chunk_M;
    const size_t chunk_bytes = static_cast<size_t>(cur_M) * m.hidden_size * sizeof(uint16_t);
    if (l.is_moe) {
        draft.M = cur_M;
        const auto* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (m_neu) {
            ctx.neuron_ion.invalidate(plan.score_offset, plan.guard_bytes);
            check_route_guard(draft, reinterpret_cast<const float*>(m_neu + plan.score_offset),
                              plan.score_bytes, plan.guard_bytes);
        } else {
            std::vector<float> guard(plan.guard_bytes / sizeof(float));
            ctx.neuron_ion.download(guard.data(), plan.guard_bytes, plan.score_offset);
            check_route_guard(draft, guard.data(), plan.score_bytes, plan.guard_bytes);
        }
    }

    if (!single_launch_draft) {
        const uint8_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (m_out) {
            ctx.neuron_ion.invalidate(plan.neuron_layout.layer_neuron.norm, chunk_bytes);
            std::memcpy(collected_norm_bf16.data() + static_cast<size_t>(c0) * m.hidden_size,
                        m_out + plan.neuron_layout.layer_neuron.norm, chunk_bytes);
        } else {
            ctx.neuron_ion.download(collected_norm_bf16.data() + static_cast<size_t>(c0) * m.hidden_size,
                                    chunk_bytes, plan.neuron_layout.layer_neuron.norm);
        }
    }
}

void MtpRequest::execute_chunks(MtpRequest* peer, MultiDeviceGroup* group) {
    const uint32_t cap = begin_chunks();
    if (peer && (!group || peer->begin_chunks() != cap || m.M != peer->m.M)) {
        throw std::invalid_argument("inconsistent parallel draft chunk sizes");
    }
    if (peer && !host_link) {
        sccl_info = group->sccl_info(0);
        has_sccl = true;
        peer->sccl_info = group->sccl_info(1);
        peer->has_sccl = true;
    }
    for (uint32_t c0 = 0; c0 < m.M; c0 += cap) {
        // Build both requests in parallel before submitting either side of a collective.
        CachedMtpPlan* plan = nullptr;
        CachedMtpPlan* other = nullptr;
        if (peer) {
            if (m.M <= 8u && !host_link) {
                plan = stage_chunk(c0, cap);
                other = peer->stage_chunk(c0, cap);
            } else {
                std::array<CachedMtpPlan*, 2> staged{nullptr, nullptr};
                group->parallel_run([&](size_t rank) {
                    staged[rank] = (rank ? peer : this)->stage_chunk(c0, cap);
                });
                plan = staged[0];
                other = staged[1];
            }
        } else {
            plan = stage_chunk(c0, cap);
        }
        auto start = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (peer) {
            if (host_link) {
                auto launch_pair = [&] {
                    rt->launch_async(ctx.launch_req);
                    peer->rt->launch_async(peer->ctx.launch_req);
                    group->sync_all();
                };
                if (host_parts->size() != peer->host_parts->size()) {
                    throw std::logic_error("inconsistent draft reduction count");
                }
                const std::vector<IonBuffer*> neurons{&ctx.neuron_ion, &peer->ctx.neuron_ion};
                const size_t offsets[]{static_cast<size_t>(plan->neuron_layout.layer_neuron.proj_tmp),
                                       static_cast<size_t>(other->neuron_layout.layer_neuron.proj_tmp)};
                for (size_t i = 0; i < host_parts->size(); ++i) {
                    (*host_parts)[i].fill_request(ctx.launch_req);
                    (*peer->host_parts)[i].fill_request(peer->ctx.launch_req);
                    launch_pair();
                    host_link->allreduce_bf16_sum(neurons.data(), offsets, neurons.size(),
                                                  static_cast<size_t>(plan->chunk_M) * m.hidden_size);
                    ctx.stats.multi_fullnet_launches++;
                    peer->ctx.stats.multi_fullnet_launches++;
                }
                plan->cmd.fill_request(ctx.launch_req);
                other->cmd.fill_request(peer->ctx.launch_req);
                launch_pair();
            } else {
                rt->launch_async(plan->fused_prep);
                peer->rt->launch_async(other->fused_prep);
                group->sync_all();
            }
        } else {
            rt->launch_sync(plan->fused_prep);
        }
        if (prof) mtp_npu_us_acc += us_since(start);
        finish_chunk(c0, *plan);
        if (peer) peer->finish_chunk(c0, *other);
    }
}

} // namespace cv84x6::backend
