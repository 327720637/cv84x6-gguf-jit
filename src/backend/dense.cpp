#include "dense.hpp"
#include "recurrent_move.hpp"
#include "context.hpp"
#include "conversion.hpp"
#include "dense_plan.hpp"
#include "next_token.hpp"
#include "sampling.hpp"
#include "sequence.hpp"
#include "workers.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

ggml_status execute_matched_dense_graph(BackendContext& ctx,
                                           const MatchedLlmGraph& g) {
    const bool prof = ctx.profile;
    const bool is_dec_fast = (g.M == 1u && g.has_output_norm && g.has_lm_head && g.n_outputs == 1u);
    auto tp0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;

    // Verify all weights reside in the same weight buffer (standard llama.cpp single-GPU allocation)
    for (const auto& l : g.layers) {
        if (l.attn_norm_w->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
        if (l.w_down->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
    }
    if (g.has_lm_head && g.lm_head_w->buffer != g.layers[0].attn_norm_w->buffer) {
        return GGML_STATUS_FAILED;
    }

    // Find KV buffer, recurrent buffer, and first FA/GDN layers for metadata
    BufferContext* kv_buf = nullptr;
    BufferContext* rec_buf = nullptr;
    const MatchedLlmLayer* first_fa = nullptr;
    const MatchedLlmLayer* first_gdn = nullptr;
    size_t n_gdn_layers = 0;
    uint32_t gdn_conv_dim = 0;
    for (const auto& l : g.layers) {
        if (l.is_gdn) {
            ++n_gdn_layers;
            if (!first_gdn) first_gdn = &l;
            if (!rec_buf) rec_buf = find_buffer(l.gdn_ssm_states_all->buffer);
            gdn_conv_dim = static_cast<uint32_t>(l.gdn_conv_w->ne[1]);
        } else {
            if (!first_fa) first_fa = &l;
            if (!kv_buf) kv_buf = find_buffer(l.k_cache->buffer);
        }
    }
    if (!first_fa || !kv_buf) return GGML_STATUS_FAILED;
    if (n_gdn_layers > 0 && (!rec_buf || !first_gdn)) return GGML_STATUS_FAILED;

    const uint32_t max_seq = static_cast<uint32_t>(first_fa->k_cache->ne[1]);
    const uint32_t n_kv_streams = static_cast<uint32_t>(std::max<int64_t>(1, first_fa->k_cache->ne[2]));
    const uint64_t kv_stream_bytes =
        static_cast<uint64_t>(first_fa->n_kv_heads) * max_seq * first_fa->head_dim * 2ULL;

    // Register head-major KV cache layouts once so llama-server --cache-ram state save/restore
    // transparently translates between llama.cpp cell-major and CV84X6 head-major layout!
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

    // Read k_idxs [M] I64 to get exact physical KV write locations!
    ctx.host_kidxs_buf.resize(g.M);
    if (!read_tensor_to_host(first_fa->k_idxs, ctx.host_kidxs_buf.data(), g.M * sizeof(int64_t))) {
        return GGML_STATUS_FAILED;
    }
    for (uint32_t m = 0; m < g.M; ++m) {
        if (ctx.host_kidxs_buf[m] < 0 ||
            static_cast<uint64_t>(ctx.host_kidxs_buf[m]) >= static_cast<uint64_t>(max_seq) * n_kv_streams) {
            return GGML_STATUS_FAILED;
        }
    }

    // Read RoPE positions (M or 4*M for M-RoPE)
    const bool mrope_used = (first_fa->rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * g.M) : g.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(first_fa->rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return GGML_STATUS_FAILED;
    }

    // Optional freq_factors (Llama 3.1/3.2 rope_freqs.weight)
    const float* freq_factors_ptr = nullptr;
    if (first_fa->rope.freq_factors != nullptr) {
        size_t ff_n = static_cast<size_t>(ggml_nelements(first_fa->rope.freq_factors));
        ctx.host_freq_factors.resize(ff_n);
        if (!read_tensor_to_host(first_fa->rope.freq_factors, ctx.host_freq_factors.data(),
                                 ff_n * sizeof(float))) {
            return GGML_STATUS_FAILED;
        }
        freq_factors_ptr = ctx.host_freq_factors.data();
    }

    // Read kq_mask (and optional kv_rows) from llama.cpp once for exact multi-seq masking!
    const bool has_kq_mask = (first_fa->kq_mask != nullptr);
    const bool has_kv_rows = (first_fa->kv_rows != nullptr);
    uint32_t mask_cols = 0;
    uint32_t kv_rows_slices = 1;
    if (has_kq_mask) {
        mask_cols = static_cast<uint32_t>(first_fa->kq_mask->ne[0]);
        const size_t mask_elems = static_cast<size_t>(mask_cols) * g.M;
        ctx.host_mask_f16.resize(mask_elems);
        if (!read_tensor_to_host(first_fa->kq_mask, ctx.host_mask_f16.data(),
                                 mask_elems * sizeof(uint16_t))) {
            return GGML_STATUS_FAILED;
        }
    }
    if (has_kv_rows) {
        kv_rows_slices = static_cast<uint32_t>(std::max<int64_t>(1, first_fa->kv_rows->ne[1]));
        if (first_fa->kv_rows->ne[0] != mask_cols || g.M % kv_rows_slices) return GGML_STATUS_FAILED;
        const size_t r_elems = static_cast<size_t>(first_fa->kv_rows->ne[0]) * kv_rows_slices;
        ctx.host_kv_rows_buf.resize(r_elems);
        if (!read_tensor_to_host(first_fa->kv_rows, ctx.host_kv_rows_buf.data(),
                                 r_elems * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
    }
    const bool shifted = n_kv_streams == 1u && !env_flag("CV84X6_NO_KV_CHRONO") &&
        kv_buf->remember_positions(max_seq, ctx.host_kidxs_buf, ctx.host_pos_buf);

    // Helper: compute active max KV cell and fill exact F32 attention mask [row_count, kv_bucket]
    const detail::AttentionMask mask_view(ctx.host_kidxs_buf.data(),
                                          has_kq_mask ? ctx.host_mask_f16.data() : nullptr,
                                          has_kv_rows ? ctx.host_kv_rows_buf.data() : nullptr,
                                          max_seq, mask_cols, g.M, kv_rows_slices);
    auto compute_max_active_kv_for_tokens = [&](const std::vector<uint32_t>& tokens) {
        return mask_view.last(tokens.size(), [&](size_t i) { return tokens[i]; });
    };
    auto fill_mask_rows_for_tokens = [&](const std::vector<uint32_t>& tokens, uint32_t bucket, float* out) {
        for (size_t i = 0; i < tokens.size(); ++i) mask_view.fill(tokens[i], bucket, out + i * bucket);
    };

    // Ensure neuron / rope / logits scratch ION buffers are large enough (mmap + zero-initialized for NaN-poison safety)
    auto ensure_ion = [&](IonBuffer& buf, size_t need) {
        if (!buf.valid() || buf.size() < need) {
            buf = rt->alloc_ion(need);
            if (ctx.opt_mmap_ion) buf.map();
            buf.zero();
            rt->sync_all();
            if (&buf == &ctx.neuron_ion) {
                ctx.gdn_wy_ion_addr = 0;
            }
            if (&buf == &ctx.rope_mask_ion) {
                ctx.last_mask_kv_bucket = 0;
            }
        } else if (ctx.opt_mmap_ion && !buf.is_mapped()) {
            buf.map();
        }
    };

    RecurrentBatch state;
    if (!state.prepare(ctx, rt, rec_buf, g, first_gdn, n_gdn_layers, gdn_conv_dim)) {
        return GGML_STATUS_FAILED;
    }
    const auto& gdn_conv4_layer_offs = state.gdn_conv4_layer_offs;
    const auto& gdn_conv4_base = state.gdn_conv4_base;
    const auto& gdn_n_seqs = state.gdn_n_seqs;
    const auto& gdn_rs_head = state.gdn_rs_head;
    const auto& gdn_conv4_slot_bytes = state.gdn_conv4_slot_bytes;
    const auto& gdn_rec_slot_bytes = state.gdn_rec_slot_bytes;
    const auto& gdn_is_replay = state.gdn_is_replay;
    const auto& gdn_replay_keep = state.gdn_replay_keep;
    const auto& gdn_replay_n_pend = state.gdn_replay_n_pend;
    const auto& gdn_replay_n_rep = state.gdn_replay_n_rep;
    const auto& gdn_spk_slot_bytes = state.gdn_spk_slot_bytes;
    const auto& gdn_spv_slot_bytes = state.gdn_spv_slot_bytes;
    const auto& gdn_spgb_slot_bytes = state.gdn_spgb_slot_bytes;
    std::vector<uint64_t> gdn_conv_w_offs;
    uint64_t gdn_conv_w_base = 0;
    if (n_gdn_layers > 0) {
        // Pack all GDN transposed conv_w [4, conv_dim] into one contiguous ION buffer (Tag 16)
        const uint64_t pack_key = 0xCAFEBABE00000000ULL ^ g.structural_hash;
        {
            std::lock_guard<std::mutex> lk(wbuf0->mu);
            const size_t per_w = align_up_sz(4ULL * gdn_conv_dim * sizeof(float), 4096u);
            auto it = wbuf0->transposed_conv_w.find(pack_key);
            if (it == wbuf0->transposed_conv_w.end()) {
                IonBuffer packed_ib = rt->alloc_ion(n_gdn_layers * per_w);
                std::vector<float> raw(4ULL * gdn_conv_dim);
                std::vector<float> tmaj(4ULL * gdn_conv_dim);
                size_t gi = 0;
                for (const auto& l : g.layers) {
                    if (!l.is_gdn) continue;
                    wbuf0->read_raw(wbuf0->offset_of(l.gdn_conv_w), raw.data(), raw.size() * sizeof(float));
                    for (uint32_t c = 0; c < gdn_conv_dim; ++c) {
                        for (uint32_t k = 0; k < 4u; ++k) {
                            tmaj[static_cast<size_t>(k) * gdn_conv_dim + c] = raw[static_cast<size_t>(c) * 4u + k];
                        }
                    }
                    packed_ib.upload(tmaj.data(), tmaj.size() * sizeof(float), gi * per_w);
                    ++gi;
                }
                gdn_conv_w_base = packed_ib.device_addr();
                wbuf0->transposed_conv_w.emplace(pack_key, std::move(packed_ib));
            } else {
                gdn_conv_w_base = it->second.device_addr();
            }
            for (size_t gi = 0; gi < n_gdn_layers; ++gi) {
                gdn_conv_w_offs.push_back(gi * per_w);
            }
        }
    }

    if (prof) {
        double dt = us_since(tp0);
        if (is_dec_fast) ctx.prof.dec_meta_us += dt;
        else ctx.prof.pp_meta_us += dt;
        tp0 = std::chrono::steady_clock::now();
    }

    // Decide whether to execute fused direct-to-BF16 GET_ROWS on tok_embd (zero F32 intermediate!)
    GgmlType embd_gt{};
    const bool use_fused_get_rows =
        ctx.opt_fused_get_rows && g.has_fused_get_rows &&
        g.tok_embd_weight != nullptr && g.tok_embd_ids != nullptr &&
        (g.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_weight->buffer)) &&
        g.tok_embd_weight->data != nullptr &&
        ggml_is_contiguous(g.tok_embd_weight) &&
        map_ggml_embd_type(g.tok_embd_weight->type, embd_gt);

    const int32_t* tok_ids_ptr = nullptr;
    if (use_fused_get_rows) {
        if ((g.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_ids->buffer)) &&
            g.tok_embd_ids->data != nullptr) {
            tok_ids_ptr = static_cast<const int32_t*>(g.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(g.M);
            if (!read_tensor_to_host(g.tok_embd_ids, ctx.host_tok_ids_buf.data(), g.M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            tok_ids_ptr = ctx.host_tok_ids_buf.data();
        }
        ctx.stats.fused_get_rows_hits++;
    } else {
        // Fallback path: read F32 input_embd [M, hidden_size] and convert to BF16
        const size_t inp_elems = static_cast<size_t>(g.M) * g.hidden_size;
        ctx.host_bf16_in.resize(inp_elems);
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

    if (prof) {
        double dt = us_since(tp0);
        if (is_dec_fast) ctx.prof.dec_embd_us += dt;
        else ctx.prof.pp_embd_us += dt;
    }

    // Optional inp_out_ids
    ctx.host_outids_buf.clear();
    bool outids_identity = (g.n_outputs == g.M);
    if (g.inp_out_ids != nullptr && g.n_outputs != 0) {
        ctx.host_outids_buf.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_out_ids, ctx.host_outids_buf.data(), g.n_outputs * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        if (outids_identity) {
            for (uint32_t i = 0; i < g.n_outputs; ++i) {
                if (ctx.host_outids_buf[i] != static_cast<int32_t>(i)) {
                    outids_identity = false;
                    break;
                }
            }
        }
    }

    // Determine effective stream decomposition for FA
    const uint32_t graph_fa_streams = (n_kv_streams > 1u) ? first_fa->fa_n_streams : 1u;
    const uint32_t graph_fa_tps = g.M / std::max<uint32_t>(1u, graph_fa_streams);
    if (graph_fa_streams * graph_fa_tps != g.M) return GGML_STATUS_FAILED;

    const uint64_t gdn_conv4_run_base = gdn_conv4_base + static_cast<uint64_t>(gdn_rs_head) * gdn_conv4_slot_bytes;
    const uint64_t gdn_rec_run_base =
        (rec_buf ? rec_buf->base_addr : 0ULL) + static_cast<uint64_t>(gdn_rs_head) * gdn_rec_slot_bytes;
    const uint64_t gdn_spk_run_base =
        (gdn_is_replay && rec_buf) ? (rec_buf->base_addr + static_cast<uint64_t>(gdn_rs_head) * gdn_spk_slot_bytes) : 0ULL;
    const uint64_t gdn_spv_run_base =
        (gdn_is_replay && rec_buf) ? (rec_buf->base_addr + static_cast<uint64_t>(gdn_rs_head) * gdn_spv_slot_bytes) : 0ULL;
    const uint64_t gdn_spgb_run_base =
        (gdn_is_replay && rec_buf) ? (rec_buf->base_addr + static_cast<uint64_t>(gdn_rs_head) * gdn_spgb_slot_bytes) : 0ULL;

    // Ensure cached RoPE inverse frequency table is built once per model config
    const uint32_t rotary_dim_fa = (first_fa->rope.n_dims > 0)
                                       ? static_cast<uint32_t>(first_fa->rope.n_dims)
                                       : first_fa->head_dim;
    const uint32_t half_R = rotary_dim_fa / 2u;
    if (ctx.opt_incr_rope) {
        if (!ctx.llm_rope_table.matches(first_fa->rope, first_fa->head_dim, freq_factors_ptr)) {
            build_rope_freq_table(first_fa->rope, freq_factors_ptr, first_fa->head_dim, ctx.llm_rope_table);
        }
    }

    // Invalidate any prior unconsumed lazy logits from this backend context
    if (ctx.pending_head_unconsumed) {
        ctx.stats.lazy_head_skipped++;
        ctx.pending_head_unconsumed = false;
    }
    ctx.pending_logits_gen++;

    NextTokenRows nextn{ctx, g, wbuf0};
    auto run_sampling_if_needed = [&](const uint16_t* bf16_logits_ptr) {
        if (!g.sampling_tail.valid || !g.sampling_tail.sampled_token) return;
        if (!ctx.opt_stoch_sampling) {
            // Ablation mode: only handle legacy pure greedy
            const bool is_greedy =
                (g.sampling_tail.stages.size() == 1 &&
                 g.sampling_tail.stages[0].kind == SamplingStage::Kind::Greedy) ||
                g.sampled_is_temp0_greedy;
            if (!is_greedy) return;
        }
        execute_bf16_sampling_chain(ctx, g, bf16_logits_ptr, g.vocab_size);
    };

    auto finish_backend_greedy_argmax_rows = [&](uint32_t n_rows_avail, uint32_t vocab) {
        if (g.sampled_rows.empty() || n_rows_avail == 0 || vocab == 0) return;
        const size_t n_targets = g.sampled_rows.size();
        const size_t total_bf16_bytes = static_cast<size_t>(n_rows_avail) * vocab * sizeof(uint16_t);
        const uint16_t* logits_base = nullptr;
        const uint16_t* mapped = ctx.opt_mmap_ion
                                     ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                     : nullptr;
        if (mapped != nullptr) {
            ctx.logits_ion.invalidate(0, total_bf16_bytes);
            logits_base = mapped;
        } else {
            ctx.host_bf16_out.resize(static_cast<size_t>(n_rows_avail) * vocab);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), total_bf16_bytes, 0);
            logits_base = ctx.host_bf16_out.data();
        }

        std::vector<uint32_t> best_idx(n_targets, 0);
        std::vector<float> best_logit(n_targets, 0.0f);
        auto run_range = [&](size_t t_begin, size_t t_end) {
            for (size_t t = t_begin; t < t_end; ++t) {
                const uint32_t r = std::min(g.sampled_rows[t].row_idx, n_rows_avail - 1u);
                const uint16_t* row_ptr = logits_base + static_cast<size_t>(r) * vocab;
                uint32_t best = argmax_bf16_neon(row_ptr, vocab);
                best_idx[t] = best;
                best_logit[t] = (best < vocab) ? bf16_to_f32(row_ptr[best]) : 0.0f;
            }
        };

        if (n_targets >= 2u) {
            g_thread_pool().parallel_for(n_targets, 1u, run_range);
        } else {
            run_range(0u, n_targets);
        }

        for (size_t t = 0; t < n_targets; ++t) {
            const auto& sr = g.sampled_rows[t];
            uint32_t best = best_idx[t];
            int32_t tok = static_cast<int32_t>(best);
            float max_logit = best_logit[t];
            if (sr.is_temp0_greedy) {
                if (sr.candidates != nullptr) {
                    write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), /*keep_shadow=*/true);
                }
                if (sr.logits_tensor != nullptr) {
                    write_tensor_from_host(sr.logits_tensor, &max_logit, sizeof(float), /*keep_shadow=*/true);
                }
            } else if (sr.candidates != nullptr) {
                size_t nc = static_cast<size_t>(ggml_nelements(sr.candidates));
                std::vector<int32_t> cands(nc, 0);
                if (read_tensor_to_host(sr.candidates, cands.data(), nc * sizeof(int32_t)) &&
                    best < nc) {
                    tok = cands[best];
                }
            }
            if (sr.token_tensor != nullptr) {
                write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), /*keep_shadow=*/true);
            }
            ctx.stats.backend_argmax_hits++;
        }
    };

    // ------------------------------------------------------------------------
    // FAST BATCHED DECODE & MTP K+1 VERIFY PATH (M = 1..8):
    //   1 SINGLE MULTI_FULLNET LAUNCH for ALL N layers + output_norm + lm_head!
    //   Zero GDMA patching, zero CMD re-upload, 100% Plan Cache HIT via tag relocation!
    //   Covers:
    //     - Single-stream decode (M=1, with mapped ION + fused GET_ROWS + 4B incremental mask + BF16 sampling)
    //     - Single-seq MTP K+1 speculative verification (M=2..8, gdn_n_seqs=1, rs_replay native in-LMEM rollback!)
    //     - Multi-stream decode (kv_unified=false, B=2..8, n_tps=1)
    //     - Unified-KV batched decode (kv_unified=true, B=2..8, arbitrary k_idxs)
    // ------------------------------------------------------------------------
    const bool is_single_seq_verify =
        (g.M >= 2u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (n_kv_streams == 1u) &&
        (n_gdn_layers == 0 || (gdn_n_seqs == 1u && first_gdn->gdn_n_seq_tokens == g.M));
    const bool eligible_batched_decode =
        (g.M >= 1u && g.M <= GqaAttentionConfig::kMaxTagStreams) &&
        (((n_kv_streams == 1u || graph_fa_tps == 1u) && (n_gdn_layers == 0 || gdn_n_seqs == g.M)) ||
         is_single_seq_verify) &&
        g.has_output_norm && g.has_lm_head && g.n_outputs == g.M && outids_identity;

    if (eligible_batched_decode) {
        auto tp_vtot = (prof && is_single_seq_verify) ? std::chrono::steady_clock::now()
                                                      : std::chrono::steady_clock::time_point{};
        auto tp_plan = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::vector<uint32_t> all_toks(g.M);
        for (uint32_t m = 0; m < g.M; ++m) all_toks[m] = m;
        auto compact = compact_decode_rows(ctx, g.M, n_kv_streams, max_seq, mask_cols,
                                           has_kv_rows, kv_rows_slices, shifted);
        if (shifted) kv_buf->order_rows(compact);
        const uint32_t need = compact.longest ? compact.longest : compute_max_active_kv_for_tokens(all_toks) + 1u;
        const uint32_t kv_bucket = choose_kv_bucket(need, max_seq);

        const bool use_multi_tags = (g.M > 1u);
        const bool per_stream_read = (n_kv_streams > 1u);
        const bool per_token_write = use_multi_tags;

        uint64_t plan_key = g.structural_hash;
        plan_key ^= static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL;
        plan_key ^= (static_cast<uint64_t>(g.M) << 32);
        plan_key ^= (static_cast<uint64_t>(per_stream_read ? 1u : 0u) << 48);
        plan_key ^= (static_cast<uint64_t>(per_token_write ? 1u : 0u) << 49);
        plan_key ^= detail::recurrent_plan_key(gdn_n_seqs, compact.rows, gdn_replay_n_pend,
                                              gdn_replay_keep, gdn_replay_n_rep);

        CachedLlmPlan* plan = nullptr;
        auto it = ctx.decode_plans.find(plan_key);
        if (it != ctx.decode_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.decode_plans.size() >= BackendContext::kMaxDecodePlans && !ctx.decode_lru.empty()) {
                uint64_t evict = ctx.decode_lru.front();
                ctx.decode_lru.pop_front();
                ctx.decode_plans.erase(evict);
            }
            LlmPlanExecConfig pcfg;
            pcfg.M = g.M;
            pcfg.kv_bucket = kv_bucket;
            pcfg.max_seq = max_seq;
            pcfg.fuse_head = true;
            pcfg.index_streams = compact.rows;
            pcfg.fa_n_streams = g.M;
            pcfg.fa_per_token_kv_write = per_token_write;
            pcfg.fa_per_stream_kv_read = per_stream_read;
            pcfg.gdn_n_seqs = (n_gdn_layers > 0) ? gdn_n_seqs : 1u;
            pcfg.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
            pcfg.gdn_rec_slot_stride = gdn_rec_slot_bytes;
            pcfg.gdn_is_replay = gdn_is_replay;
            pcfg.gdn_replay_keep = gdn_replay_keep;
            pcfg.gdn_replay_n_pend = gdn_replay_n_pend;
            for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                pcfg.gdn_replay_n_rep[s] = gdn_replay_n_rep[s];
            }
            pcfg.gdn_spk_slot_stride = gdn_spk_slot_bytes;
            pcfg.gdn_spv_slot_stride = gdn_spv_slot_bytes;
            pcfg.gdn_spgb_slot_stride = gdn_spgb_slot_bytes;

            bool need_ext = false;
            CachedLlmPlan built = build_llm_plan(
                ctx, *rt, g, pcfg, gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
            auto ins = ctx.decode_plans.emplace(plan_key, std::move(built));
            ctx.decode_lru.push_back(plan_key);
            plan = &ins.first->second;
        }
        if (prof && is_dec_fast) ctx.prof.dec_plan_us += us_since(tp_plan);

        auto tp_up = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        ensure_ion(ctx.logits_ion, static_cast<size_t>(g.M) * g.vocab_size * sizeof(uint16_t));

        // Write BF16 hidden states [B, hidden_size] directly into mapped neuron_ion (zero S2D ioctl!)
        const size_t tok_bytes = static_cast<size_t>(g.M) * g.hidden_size * sizeof(uint16_t);
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, dst_bf16);
            } else {
                std::memcpy(dst_bf16, ctx.host_bf16_in.data(), tok_bytes);
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, tok_bytes);
        } else {
            if (use_fused_get_rows) {
                ctx.host_bf16_in.resize(static_cast<size_t>(g.M) * g.hidden_size);
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, g.M,
                                          g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
            }
            ctx.neuron_ion.upload(ctx.host_bf16_in.data(), tok_bytes, plan->neuron_layout.hidden);
        }
        if (prof && is_dec_fast) {
            ctx.prof.dec_embd_us += us_since(tp_up);
            tp_up = std::chrono::steady_clock::now();
        }

        // Fill RoPE cos/sin [B, half_R] + attention mask [B, kv_bucket] directly in mapped rope_mask_ion!
        const uint64_t kv_epoch = kv_buf->clear_epoch.load(std::memory_order_relaxed);
        const uint32_t k0 = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % max_seq);
        const bool simple_causal_m1 = g.M == 1u && !compact.rows && n_kv_streams == 1u &&
            mask_view.simple_decode(k0, ctx.host_pos_buf[0]);
        uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (mapped_rope) {
            auto* cos_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(mapped_rope + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          g.M, first_fa->head_dim, cos_p, sin_p);
            }
            if (simple_causal_m1) {
                const bool can_incr_mask =
                    ctx.opt_incr_rope &&
                    ctx.last_mask_ion_addr == ctx.rope_mask_ion.device_addr() &&
                    ctx.last_mask_kv_epoch == kv_epoch &&
                    ctx.last_mask_kv_bucket == kv_bucket &&
                    k0 == ctx.last_mask_pos + 1u &&
                    k0 < kv_bucket;
                if (can_incr_mask) {
                    mask_p[k0] = 0.0f;
                    ctx.rope_mask_ion.flush(plan->rope_layout.cos_off, static_cast<size_t>(half_R) * sizeof(float));
                    ctx.rope_mask_ion.flush(plan->rope_layout.sin_off, static_cast<size_t>(half_R) * sizeof(float));
                    ctx.rope_mask_ion.flush(plan->rope_layout.mask_off + static_cast<size_t>(k0) * sizeof(float),
                                            sizeof(float));
                } else {
                    for (uint32_t k = 0; k < kv_bucket; ++k) {
                        mask_p[k] = (k <= k0) ? 0.0f : -1e9f;
                    }
                    ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
                }
                ctx.last_mask_ion_addr = ctx.rope_mask_ion.device_addr();
                ctx.last_mask_kv_epoch = kv_epoch;
                ctx.last_mask_kv_bucket = kv_bucket;
                ctx.last_mask_pos = k0;
            } else {
                if (compact.rows) {
                    compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                        mapped_rope + plan->rope_layout.kv_rows_off));
                } else {
                    fill_mask_rows_for_tokens(all_toks, kv_bucket, mask_p);
                }
                ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
                ctx.last_mask_kv_bucket = 0;
            }
        } else {
            ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
            auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, ctx.host_pos_buf.data(), g.M, cos_p, sin_p);
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                          g.M, first_fa->head_dim, cos_p, sin_p);
            }
            if (compact.rows) {
                compact.fill(mask_p, kv_bucket, reinterpret_cast<uint32_t*>(
                    ctx.host_rope_buf.data() + plan->rope_layout.kv_rows_off));
            } else {
                fill_mask_rows_for_tokens(all_toks, kv_bucket, mask_p);
            }
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
            ctx.last_mask_kv_bucket = 0;
        }
        if (prof && is_dec_fast) ctx.prof.dec_rope_us += us_since(tp_up);

        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        if (per_stream_read) {
            for (uint32_t s = 0; s < g.M; ++s) {
                uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / max_seq);
                req.inputs.push_back({kv_buf->base_addr + static_cast<uint64_t>(strm) * kv_stream_bytes,
                                      make_tagged_addr(kMultiKvReadTags[s], 0), 0});
            }
        } else {
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
        }
        if (per_token_write) {
            for (uint32_t s = 0; s < g.M; ++s) {
                uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[s] / max_seq);
                uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[s] % max_seq);
                uint64_t w_shift = static_cast<uint64_t>(strm) * kv_stream_bytes +
                                   static_cast<uint64_t>(local_c) * first_fa->head_dim * 2ULL;
                req.inputs.push_back({kv_buf->base_addr + w_shift,
                                      make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
            }
        } else {
            uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[0] / max_seq);
            uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[0] % max_seq);
            uint64_t w_shift = static_cast<uint64_t>(strm) * kv_stream_bytes +
                               static_cast<uint64_t>(local_c) * first_fa->head_dim * 2ULL;
            req.inputs.push_back({kv_buf->base_addr + w_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
            req.inputs.push_back({kv_buf->base_addr + w_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
        }
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        if (n_gdn_layers > 0) {
            req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            req.inputs.push_back({gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
            if (gdn_is_replay) {
                req.inputs.push_back({gdn_spk_run_base, make_tagged_addr(kTagGdnSpk, 0), 0});
                req.inputs.push_back({gdn_spv_run_base, make_tagged_addr(kTagGdnSpv, 0), 0});
                req.inputs.push_back({gdn_spgb_run_base, make_tagged_addr(kTagGdnSpgb, 0), 0});
            }
        }
        req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        plan->cmd.fill_request(req);

        auto tp_npu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
        if (prof) {
            const double npu_dt = us_since(tp_npu);
            if (is_single_seq_verify) {
                ctx.prof.verify_npu_us += npu_dt;
                if (gdn_is_replay && gdn_replay_n_rep[0] < 6u) {
                    ctx.prof.verify_nrep_calls[gdn_replay_n_rep[0]]++;
                    ctx.prof.verify_nrep_npu_us[gdn_replay_n_rep[0]] += npu_dt;
                }
            } else if (is_dec_fast) {
                ctx.prof.dec_npu_us += npu_dt;
            }
        }

        auto tp_post = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        nextn.publish(plan->neuron_layout);

        // Attach zero-copy ReadyIon hook on logits_tensor (BF16->FP32 directly into caller dst on get_tensor!)
        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::ReadyIon;
        pe.n_outputs = g.M;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        nextn.attach_pending_logits(g.logits_tensor, std::move(pe));

        // If upstream --backend-sampling is active:
        //   - Single-row (at logits_row) full-stack (greedy OR stochastic top_k/top_p/min_p/temp/dist): run_sampling_if_needed
        //   - Multi-row (B=1..8) greedy argmax: parallel NEON BF16 argmax directly on mapped logits!
        if (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr) {
            const uint32_t r = std::min<uint32_t>(
                static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), g.M - 1u);
            const size_t row_off_elems = static_cast<size_t>(r) * g.vocab_size;
            const size_t row_bytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
            const uint16_t* mapped_logits = ctx.opt_mmap_ion
                                                ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                                : nullptr;
            if (mapped_logits) {
                ctx.logits_ion.invalidate(row_off_elems * sizeof(uint16_t), row_bytes);
                run_sampling_if_needed(mapped_logits + row_off_elems);
            } else {
                ctx.host_bf16_out.resize(g.vocab_size);
                ctx.logits_ion.download(ctx.host_bf16_out.data(), row_bytes, row_off_elems * sizeof(uint16_t));
                run_sampling_if_needed(ctx.host_bf16_out.data());
            }
        } else if (!g.sampled_rows.empty()) {
            finish_backend_greedy_argmax_rows(g.M, g.vocab_size);
        }
        if (prof) {
            if (is_single_seq_verify) {
                ctx.prof.verify_total_us += us_since(tp_vtot);
                ctx.prof.verify_calls++;
                ctx.prof.verify_tokens += g.M;
            } else if (is_dec_fast) {
                ctx.prof.dec_post_us += us_since(tp_post);
                ctx.prof.dec_calls++;
            }
        }

        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ------------------------------------------------------------------------
    // GENERAL PREFILL / MULTI-STREAM PREFILL / MIXED PREFILL+DECODE PATH:
    //   Supports:
    //     1. Single-stream prefill (contiguous k_idxs, structural chunk 256/512 + 256-aligned bucket)
    //     2. Equal multi-stream prefill (n_kv_streams > 1, 1..8 streams, e.g. llama-perplexity default 4x128)
    //     3. Unified-KV + Multi-Seq GDN prefill (M > 512)
    //     4. Arbitrary mixed Prefill+Decode / non-contiguous k_idxs (kv_write_runs)
    // ------------------------------------------------------------------------
    // Prefill overwrites rope_mask_ion with multi-row mask -> invalidate decode incremental mask cache!
    ctx.last_mask_kv_bucket = 0;

    const bool need_h_nextn_all = (g.h_nextn_dev != nullptr);
    const bool want_all_outputs = (g.inp_out_ids == nullptr) || need_h_nextn_all;
    if (g.has_output_norm || g.has_lm_head) {
        const uint32_t collect_rows = want_all_outputs ? g.M : g.n_outputs;
        ctx.pending_hidden_bf16.assign(static_cast<size_t>(collect_rows) * g.hidden_size, 0);
    }

    // Check if equal multi-stream contiguous layout applies (n_kv_streams > 1 && graph_fa_streams <= 8)
    bool is_equal_multistream = (n_kv_streams > 1u && graph_fa_streams <= GqaAttentionConfig::kMaxTagStreams);
    if (is_equal_multistream) {
        for (uint32_t s = 0; s < graph_fa_streams; ++s) {
            const int64_t k0 = ctx.host_kidxs_buf[s * graph_fa_tps];
            const uint32_t strm0 = static_cast<uint32_t>(k0 / max_seq);
            for (uint32_t ii = 1; ii < graph_fa_tps; ++ii) {
                const int64_t ki = ctx.host_kidxs_buf[s * graph_fa_tps + ii];
                if (ki != k0 + static_cast<int64_t>(ii) || static_cast<uint32_t>(ki / max_seq) != strm0) {
                    is_equal_multistream = false;
                    break;
                }
            }
            if (!is_equal_multistream) break;
        }
    }

    // Shared prefill helpers (cached GDN WY constants, mapped ION + fused GET_ROWS, 4-thread RoPE & Mask)
    auto upload_gdn_wy_if_needed = [&](const CachedLlmPlan* plan) {
        if (n_gdn_layers == 0) return;
        if (ctx.cached_gdn_wy_bytes.empty()) {
            fill_gdn_wy_constants(ctx.cached_gdn_wy_bytes, kGdnWyChunkSize);
        }
        if (ctx.gdn_wy_ion_addr != ctx.neuron_ion.device_addr() ||
            ctx.gdn_wy_offset != plan->neuron_layout.gdn_wy_const) {
            ctx.neuron_ion.upload(ctx.cached_gdn_wy_bytes.data(), ctx.cached_gdn_wy_bytes.size(),
                                  plan->neuron_layout.gdn_wy_const);
            ctx.gdn_wy_ion_addr = ctx.neuron_ion.device_addr();
            ctx.gdn_wy_offset = plan->neuron_layout.gdn_wy_const;
        }
    };

    auto write_chunk_hidden_contiguous = [&](const CachedLlmPlan* plan, uint32_t c0, uint32_t cur_M) {
        const size_t chunk_bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr + c0, cur_M,
                                          g.hidden_size, g.tok_embd_scale, dst_bf16);
            } else {
                std::memcpy(dst_bf16, ctx.host_bf16_in.data() + static_cast<size_t>(c0) * g.hidden_size,
                            chunk_bytes);
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, chunk_bytes);
        } else {
            if (use_fused_get_rows) {
                ctx.host_bf16_in.resize(static_cast<size_t>(cur_M) * g.hidden_size);
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr + c0, cur_M,
                                          g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
                ctx.neuron_ion.upload(ctx.host_bf16_in.data(), chunk_bytes, plan->neuron_layout.hidden);
            } else {
                ctx.neuron_ion.upload(ctx.host_bf16_in.data() + static_cast<size_t>(c0) * g.hidden_size,
                                      chunk_bytes, plan->neuron_layout.hidden);
            }
        }
    };

    auto write_chunk_hidden_gathered = [&](const CachedLlmPlan* plan, const std::vector<uint32_t>& tok_list) {
        const uint32_t cur_M = static_cast<uint32_t>(tok_list.size());
        const size_t chunk_bytes = static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t);
        std::vector<int32_t> gathered_ids;
        if (use_fused_get_rows) {
            gathered_ids.resize(cur_M);
            for (uint32_t idx = 0; idx < cur_M; ++idx) gathered_ids[idx] = tok_ids_ptr[tok_list[idx]];
        }
        uint8_t* mapped_neuron = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (mapped_neuron) {
            auto* dst_bf16 = reinterpret_cast<uint16_t*>(mapped_neuron + plan->neuron_layout.hidden);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, gathered_ids.data(), cur_M,
                                          g.hidden_size, g.tok_embd_scale, dst_bf16);
            } else {
                for (uint32_t idx = 0; idx < cur_M; ++idx) {
                    std::memcpy(dst_bf16 + static_cast<size_t>(idx) * g.hidden_size,
                                ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[idx]) * g.hidden_size,
                                g.hidden_size * sizeof(uint16_t));
                }
            }
            ctx.neuron_ion.flush(plan->neuron_layout.hidden, chunk_bytes);
        } else {
            std::vector<uint16_t> chunk_bf16_in(static_cast<size_t>(cur_M) * g.hidden_size);
            if (use_fused_get_rows) {
                dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, gathered_ids.data(), cur_M,
                                          g.hidden_size, g.tok_embd_scale, chunk_bf16_in.data());
            } else {
                for (uint32_t idx = 0; idx < cur_M; ++idx) {
                    std::memcpy(chunk_bf16_in.data() + static_cast<size_t>(idx) * g.hidden_size,
                                ctx.host_bf16_in.data() + static_cast<size_t>(tok_list[idx]) * g.hidden_size,
                                g.hidden_size * sizeof(uint16_t));
                }
            }
            ctx.neuron_ion.upload(chunk_bf16_in.data(), chunk_bytes, plan->neuron_layout.hidden);
        }
    };

    auto write_chunk_rope_and_mask = [&](const CachedLlmPlan* plan,
                                         const int32_t* chunk_pos_ptr,
                                         const std::vector<uint32_t>& tok_list,
                                         uint32_t cur_M,
                                         uint32_t kv_bucket,
                                         const detail::PrefillRows* packed = nullptr) {
        auto fill_into = [&](uint8_t* base_buf) {
            auto* cos_p = reinterpret_cast<float*>(base_buf + plan->rope_layout.cos_off);
            auto* sin_p = reinterpret_cast<float*>(base_buf + plan->rope_layout.sin_off);
            auto* mask_p = reinterpret_cast<float*>(base_buf + plan->rope_layout.mask_off);
            if (ctx.opt_incr_rope) {
                if (cur_M >= 64u) {
                    const uint32_t out_pairs = ctx.llm_rope_table.out_pairs;
                    g_thread_pool().parallel_for(cur_M, 32u, [&](size_t mb, size_t me) {
                        const uint32_t sub_M = static_cast<uint32_t>(me - mb);
                        if (!mrope_used) {
                            compute_ggml_rope_cos_sin_fast(
                                ctx.llm_rope_table, chunk_pos_ptr + mb, sub_M,
                                cos_p + mb * out_pairs, sin_p + mb * out_pairs);
                        } else {
                            std::vector<int32_t> sub_pos(4u * sub_M);
                            for (uint32_t ax = 0; ax < 4u; ++ax) {
                                std::memcpy(sub_pos.data() + ax * sub_M,
                                            chunk_pos_ptr + ax * cur_M + mb,
                                            sub_M * sizeof(int32_t));
                            }
                            compute_ggml_rope_cos_sin_fast(
                                ctx.llm_rope_table, sub_pos.data(), sub_M,
                                cos_p + mb * out_pairs, sin_p + mb * out_pairs);
                        }
                    });
                } else {
                    compute_ggml_rope_cos_sin_fast(ctx.llm_rope_table, chunk_pos_ptr, cur_M, cos_p, sin_p);
                }
            } else {
                compute_ggml_rope_cos_sin(first_fa->rope, chunk_pos_ptr, freq_factors_ptr,
                                          cur_M, first_fa->head_dim, cos_p, sin_p);
            }
            if (packed && packed->view.rows) {
                packed->fill(tok_list, ctx.host_mask_f16.data(), mask_p, kv_bucket,
                             reinterpret_cast<uint32_t*>(base_buf + plan->rope_layout.kv_rows_off));
            } else if (plan->rope_layout.diagonal_mask) {
                detail::fill_diagonal_mask(mask_p);
            } else if (cur_M >= 64u && kv_bucket >= 256u) {
                g_thread_pool().parallel_for(cur_M, 32u, [&](size_t mb, size_t me) {
                    for (size_t i = mb; i < me; ++i)
                        mask_view.fill(tok_list[i], kv_bucket, mask_p + i * kv_bucket);
                });
            } else {
                fill_mask_rows_for_tokens(tok_list, kv_bucket, mask_p);
            }
        };

        uint8_t* mapped_rope = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        if (mapped_rope) {
            fill_into(mapped_rope);
            ctx.rope_mask_ion.flush(0, plan->rope_layout.total_bytes);
        } else {
            ctx.host_rope_buf.resize(plan->rope_layout.total_bytes);
            fill_into(ctx.host_rope_buf.data());
            ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
        }
    };

    auto collect_chunk_hidden = [&](const CachedLlmPlan* plan,
                                    const std::vector<uint32_t>& tok_list,
                                    bool contiguous,
                                    uint32_t c0,
                                    uint32_t cur_M) {
        if (!(g.has_output_norm || g.has_lm_head)) return;
        const size_t row_bytes = static_cast<size_t>(g.hidden_size) * sizeof(uint16_t);
        const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (contiguous && want_all_outputs) {
            const size_t nbytes = static_cast<size_t>(cur_M) * row_bytes;
            if (m_neu) {
                ctx.neuron_ion.invalidate(plan->neuron_layout.hidden, nbytes);
                std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(c0) * g.hidden_size,
                            m_neu + plan->neuron_layout.hidden, nbytes);
            } else {
                ctx.neuron_ion.download(
                    ctx.pending_hidden_bf16.data() + static_cast<size_t>(c0) * g.hidden_size,
                    nbytes, plan->neuron_layout.hidden);
            }
        } else if (contiguous) {
            for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                int32_t tok = ctx.host_outids_buf[oi];
                if (tok >= static_cast<int32_t>(c0) && tok < static_cast<int32_t>(c0 + cur_M)) {
                    uint32_t local_idx = static_cast<uint32_t>(tok) - c0;
                    const size_t src_off = plan->neuron_layout.hidden + static_cast<size_t>(local_idx) * row_bytes;
                    if (m_neu) {
                        ctx.neuron_ion.invalidate(src_off, row_bytes);
                        std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                                    m_neu + src_off, row_bytes);
                    } else {
                        ctx.neuron_ion.download(
                            ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                            row_bytes, src_off);
                    }
                }
            }
        } else {
            const size_t nbytes = static_cast<size_t>(cur_M) * row_bytes;
            std::vector<uint16_t> chunk_bf16_out;
            const uint16_t* src_rows = nullptr;
            if (m_neu) {
                ctx.neuron_ion.invalidate(plan->neuron_layout.hidden, nbytes);
                src_rows = reinterpret_cast<const uint16_t*>(m_neu + plan->neuron_layout.hidden);
            } else {
                chunk_bf16_out.resize(static_cast<size_t>(cur_M) * g.hidden_size);
                ctx.neuron_ion.download(chunk_bf16_out.data(), nbytes, plan->neuron_layout.hidden);
                src_rows = chunk_bf16_out.data();
            }
            if (want_all_outputs) {
                for (uint32_t idx = 0; idx < cur_M; ++idx) {
                    std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(tok_list[idx]) * g.hidden_size,
                                src_rows + static_cast<size_t>(idx) * g.hidden_size, row_bytes);
                }
            } else {
                for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                    int32_t target_tok = ctx.host_outids_buf[oi];
                    for (uint32_t idx = 0; idx < cur_M; ++idx) {
                        if (static_cast<int32_t>(tok_list[idx]) == target_tok) {
                            std::memcpy(ctx.pending_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                                        src_rows + static_cast<size_t>(idx) * g.hidden_size, row_bytes);
                            break;
                        }
                    }
                }
            }
        }
    };

    // Helper: materialize optional h_nextn_dev (all M rows), gather inp_out_ids if needed,
    // and defer Output Head (output_norm + lm_head) until llama.cpp actually reads logits_tensor!
    auto run_output_head = [&]() -> ggml_status {
        nextn.prefill(need_h_nextn_all);
        if (!g.has_output_norm || !g.has_lm_head || !g.n_outputs) return GGML_STATUS_SUCCESS;
        BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) return GGML_STATUS_FAILED;

        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::DeferredHead;
        pe.n_outputs = g.n_outputs;
        pe.hidden_size = g.hidden_size;
        pe.vocab_size = g.vocab_size;
        pe.structural_hash = g.structural_hash;
        pe.wbuf_handle = g.layers[0].attn_norm_w->buffer;
        pe.output_norm_w_off = wbuf0->offset_of(g.output_norm_w);
        pe.output_norm_eps = g.output_norm_eps;
        pe.lm_head_w_off = hmeta.w_offset;
        pe.lm_head_q_off = hmeta.q_offset;
        pe.lm_head_bits = hmeta.weight_bits;
        pe.lm_head_gs = hmeta.group_size;
        pe.lm_head_sym_zp = hmeta.sym_zp_bf16;
        pe.has_output_bias = (g.lm_head_b != nullptr);
        if (g.lm_head_b) pe.output_b_off = wbuf0->offset_of(g.lm_head_b);
        pe.logit_softcap = g.logit_softcap;

        const bool want_single_tail =
            (g.sampling_tail.valid && g.sampling_tail.sampled_token != nullptr && g.n_outputs >= 1u && g.n_outputs <= 256u);
        const bool want_multi_rows =
            (!want_single_tail && !g.sampled_rows.empty() && g.n_outputs >= 1u && g.n_outputs <= 256u);
        if (want_single_tail || want_multi_rows) {
            // Prefill with --backend-sampling (single-row full-stack OR multi-row greedy!):
            // run head + BF16 sampler directly!
            const uint32_t cur_o = g.n_outputs;
            const size_t in_bytes = align_up_sz(static_cast<size_t>(cur_o) * g.hidden_size * sizeof(uint16_t), 4096u);
            ensure_ion(ctx.neuron_ion, in_bytes * 2u);
            ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_o) * g.vocab_size * sizeof(uint16_t));
            const uint64_t h_hash = g.structural_hash ^ 0x48454144ULL;
            if (ctx.head_plan.M != cur_o || ctx.head_plan.weight_hash != h_hash) {
                OutputHeadConfig hc;
                hc.M = cur_o;
                hc.hidden_size = g.hidden_size;
                hc.vocab_size = g.vocab_size;
                hc.lm_head_bits = hmeta.weight_bits;
                hc.group_size = hmeta.group_size;
                hc.lm_head_sym_zp = hmeta.sym_zp_bf16;
                hc.rms_eps = g.output_norm_eps;
                hc.has_output_bias = (g.lm_head_b != nullptr);
                hc.tag_input = kTagActNeuron;
                hc.offset_input = 0;
                hc.tag_norm_tmp = kTagActNeuron;
                hc.offset_norm_tmp = in_bytes;
                hc.tag_head_weights = kTagLayerWeights;
                hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                hc.offset_lm_head_w = hmeta.w_offset;
                hc.offset_lm_head_q = hmeta.q_offset;
                if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                hc.tag_logits = kTagLogitsOut;
                hc.offset_logits = 0;
                hc.logit_softcap = g.logit_softcap;
                auto hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
                ctx.head_plan.cmd = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);
                ctx.head_plan.M = cur_o;
                ctx.head_plan.hidden_size = g.hidden_size;
                ctx.head_plan.vocab_size = g.vocab_size;
                ctx.head_plan.weight_hash = h_hash;
            }
            ctx.neuron_ion.upload(ctx.pending_hidden_bf16.data(),
                                  static_cast<size_t>(cur_o) * g.hidden_size * sizeof(uint16_t), 0);
            MultiFullnetRequest hreq;
            hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            ctx.head_plan.cmd.fill_request(hreq);
            rt->launch_sync(hreq);
            ctx.stats.multi_fullnet_launches++;
            if (want_single_tail) {
                const uint32_t r = std::min<uint32_t>(
                    static_cast<uint32_t>(std::max<int32_t>(0, g.sampling_tail.logits_row)), cur_o - 1u);
                const size_t row_off_elems = static_cast<size_t>(r) * g.vocab_size;
                const size_t row_bytes = static_cast<size_t>(g.vocab_size) * sizeof(uint16_t);
                const uint16_t* mapped_logits = ctx.opt_mmap_ion
                                                    ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                                    : nullptr;
                if (mapped_logits) {
                    ctx.logits_ion.invalidate(row_off_elems * sizeof(uint16_t), row_bytes);
                    run_sampling_if_needed(mapped_logits + row_off_elems);
                } else {
                    ctx.host_bf16_out.resize(g.vocab_size);
                    ctx.logits_ion.download(ctx.host_bf16_out.data(), row_bytes, row_off_elems * sizeof(uint16_t));
                    run_sampling_if_needed(ctx.host_bf16_out.data());
                }
            } else {
                finish_backend_greedy_argmax_rows(cur_o, g.vocab_size);
            }
            pe.kind = PendingLogitsKind::ReadyIon;
            nextn.attach_pending_logits(g.logits_tensor, std::move(pe));
        } else {
            ctx.pending_head_unconsumed = true;
            nextn.attach_pending_logits(g.logits_tensor, std::move(pe));
        }
        return GGML_STATUS_SUCCESS;
    };

    if (is_equal_multistream) {
        // Equal multi-stream prefill (e.g., llama-perplexity default 4x128 or batched-bench 4x128)
        const uint32_t max_tps_chunk = detail::prefill_time_cap(graph_fa_streams, n_gdn_layers > 0, max_seq);
        const uint32_t chunk_tps_cap = std::min(graph_fa_tps, max_tps_chunk);
        const bool per_stream_tags = (graph_fa_streams > 1u);

        std::vector<int32_t> chunk_pos;

        for (uint32_t t0 = 0; t0 < graph_fa_tps; t0 += chunk_tps_cap) {
            auto tp_pplan = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const uint32_t cur_tps = std::min(chunk_tps_cap, graph_fa_tps - t0);
            const uint32_t cur_M = graph_fa_streams * cur_tps;

            std::vector<uint32_t> tok_list;
            tok_list.reserve(cur_M);
            for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                for (uint32_t ii = 0; ii < cur_tps; ++ii) {
                    tok_list.push_back(s * graph_fa_tps + t0 + ii);
                }
            }

            const uint32_t max_active_col = compute_max_active_kv_for_tokens(tok_list);
            const uint32_t kv_bucket = choose_kv_bucket(max_active_col + 1u, max_seq);

            const bool chunk_rep_first = (t0 == 0u);
            const bool chunk_rep_last = (t0 + cur_tps >= graph_fa_tps);
            const uint64_t chunk_rep_key = detail::recurrent_plan_key(
                gdn_n_seqs, 0, gdn_replay_n_pend, gdn_replay_keep && chunk_rep_last,
                chunk_rep_first ? gdn_replay_n_rep : nullptr);
            uint64_t plan_key = g.structural_hash ^
                                (static_cast<uint64_t>(cur_M) << 32) ^
                                (static_cast<uint64_t>(graph_fa_streams) << 44) ^
                                (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                (static_cast<uint64_t>(per_stream_tags ? 3ULL : 1ULL) << 56) ^
                                chunk_rep_key;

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
                pcfg.max_seq = max_seq;
                pcfg.fuse_head = false;
                pcfg.fa_n_streams = graph_fa_streams;
                pcfg.fa_per_token_kv_write = per_stream_tags;
                pcfg.fa_per_stream_kv_read = true;
                pcfg.gdn_n_seqs = (n_gdn_layers > 0) ? graph_fa_streams : 1u;
                pcfg.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
                pcfg.gdn_rec_slot_stride = gdn_rec_slot_bytes;
                pcfg.gdn_is_replay = gdn_is_replay;
                pcfg.gdn_replay_keep = gdn_replay_keep && chunk_rep_last;
                pcfg.gdn_replay_n_pend = gdn_replay_n_pend;
                if (chunk_rep_first) {
                    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                        pcfg.gdn_replay_n_rep[s] = gdn_replay_n_rep[s];
                    }
                }
                pcfg.gdn_spk_slot_stride = gdn_spk_slot_bytes;
                pcfg.gdn_spv_slot_stride = gdn_spv_slot_bytes;
                pcfg.gdn_spgb_slot_stride = gdn_spgb_slot_bytes;

                bool need_ext = false;
                CachedLlmPlan built = build_llm_plan(
                    ctx, *rt, g, pcfg, gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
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
            ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
            ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
            upload_gdn_wy_if_needed(plan);
            write_chunk_hidden_gathered(plan, tok_list);

            chunk_pos.resize(mrope_used ? (4u * cur_M) : cur_M);
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                uint32_t m = tok_list[idx];
                if (!mrope_used) {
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
            for (uint32_t s = 0; s < graph_fa_streams; ++s) {
                uint32_t tok0 = s * graph_fa_tps + t0;
                uint32_t strm = static_cast<uint32_t>(ctx.host_kidxs_buf[tok0] / max_seq);
                uint32_t local_c = static_cast<uint32_t>(ctx.host_kidxs_buf[tok0] % max_seq);
                uint64_t r_base = kv_buf->base_addr + static_cast<uint64_t>(strm) * kv_stream_bytes;
                uint64_t w_base = r_base + static_cast<uint64_t>(local_c) * first_fa->head_dim * 2ULL;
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
            if (n_gdn_layers > 0) {
                req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                req.inputs.push_back({gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
                if (gdn_is_replay) {
                    req.inputs.push_back({gdn_spk_run_base, make_tagged_addr(kTagGdnSpk, 0), 0});
                    req.inputs.push_back({gdn_spv_run_base, make_tagged_addr(kTagGdnSpv, 0), 0});
                    req.inputs.push_back({gdn_spgb_run_base, make_tagged_addr(kTagGdnSpgb, 0), 0});
                }
            }
            auto tp_pnpu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ctx.stats.multi_fullnet_launches += plan->launch_prefill(*rt, req, *wbuf0);
            if (prof) ctx.prof.pp_npu_us += us_since(tp_pnpu);

            auto tp_ppost = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            collect_chunk_hidden(plan, tok_list, /*contiguous=*/false, 0u, cur_M);
            if (prof) ctx.prof.pp_post_us += us_since(tp_ppost);
        }

        auto st = run_output_head();
        if (st != GGML_STATUS_SUCCESS) return st;
        if (prof) ctx.prof.pp_calls++;
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // Unified-KV (n_kv_streams == 1) single-stream prefill OR arbitrary mixed Prefill+Decode!
    if (n_kv_streams != 1u) {
        return GGML_STATUS_FAILED; // Fallback only if > 8 streams with non-contiguous multi-stream KV
    }

    // The physical write runs are independent of the columns read by
    // each logical stream. Keep their source order and omit only columns
    // that the entire stream masks out, as in the MoE prefill path.
    auto packed_prefill = [&](const std::vector<uint32_t>& tokens) {
        if (!has_kv_rows || (n_gdn_layers && kv_rows_slices != gdn_n_seqs) ||
            (kv_rows_slices == 1 && !shifted && !detail::displaced_slice(ctx.host_kv_rows_buf.data(), mask_cols)) ||
            env_flag("CV84X6_NO_COMPACT_KV")) return detail::PrefillRows{};
        auto packed = detail::PrefillRows::make(kv_rows_slices, g.M, max_seq, tokens,
                                               ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(), mask_cols);
        if (shifted) kv_buf->order_rows(packed.view, &packed.columns);
        return packed;
    };
    // Slice a multi-sequence prompt in time, even without recurrent
    // layers. Cutting a [streams, time] pack at a flat 256-token boundary
    // drops the KV slice mapping and can change the projection K reduction.
    const auto chunk_streams = detail::prefill_streams(n_gdn_layers ? gdn_n_seqs : 0u, kv_rows_slices);
    const auto chunk_tps_cap = detail::prefill_time_cap(chunk_streams, n_gdn_layers > 0, max_seq);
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
            const uint32_t need = packed.view.rows ? packed.view.longest : compute_max_active_kv_for_tokens(tok_list) + 1u;
            const uint32_t kv_bucket = choose_kv_bucket(need, max_seq);

            LlmPlanExecConfig pcfg;
            pcfg.M = cur_M;
            pcfg.kv_bucket = kv_bucket;
            pcfg.max_seq = max_seq;
            pcfg.fuse_head = false;
            pcfg.fa_kv_write_runs = runs;
            pcfg.index_streams = packed.view.rows;
            pcfg.fa_n_streams = std::max(1u, pcfg.index_streams);
            pcfg.gdn_n_seqs = gdn_n_seqs;
            pcfg.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
            pcfg.gdn_rec_slot_stride = gdn_rec_slot_bytes;
            pcfg.gdn_is_replay = gdn_is_replay;
            pcfg.gdn_replay_keep = gdn_replay_keep && (t0 + cur_tps >= tps);
            pcfg.gdn_replay_n_pend = gdn_replay_n_pend;
            if (t0 == 0u) {
                for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                    pcfg.gdn_replay_n_rep[s] = gdn_replay_n_rep[s];
                }
            }
            pcfg.gdn_spk_slot_stride = gdn_spk_slot_bytes;
            pcfg.gdn_spv_slot_stride = gdn_spv_slot_bytes;
            pcfg.gdn_spgb_slot_stride = gdn_spgb_slot_bytes;
            bool need_ext = false;
            ctx.tail_prefill_plan = build_llm_plan(
                ctx, *rt, g, pcfg, gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
            ctx.tail_prefill_key = 0;
            CachedLlmPlan* plan = &ctx.tail_prefill_plan;
            if (prof) ctx.prof.pp_plan_us += us_since(tp_pplan);

            auto tp_prope = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
            ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
            upload_gdn_wy_if_needed(plan);
            write_chunk_hidden_gathered(plan, tok_list);

            chunk_pos.resize(mrope_used ? (4u * cur_M) : cur_M);
            for (uint32_t idx = 0; idx < cur_M; ++idx) {
                uint32_t m = tok_list[idx];
                if (!mrope_used) {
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
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKWrite, 0), 0});
            req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVWrite, 0), 0});
            req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            if (n_gdn_layers) {
                req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                req.inputs.push_back({gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
                if (gdn_is_replay) {
                    req.inputs.push_back({gdn_spk_run_base, make_tagged_addr(kTagGdnSpk, 0), 0});
                    req.inputs.push_back({gdn_spv_run_base, make_tagged_addr(kTagGdnSpv, 0), 0});
                    req.inputs.push_back({gdn_spgb_run_base, make_tagged_addr(kTagGdnSpgb, 0), 0});
                }
            }
            auto tp_pnpu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ctx.stats.multi_fullnet_launches += plan->launch_prefill(*rt, req, *wbuf0);
            if (prof) ctx.prof.pp_npu_us += us_since(tp_pnpu);

            auto tp_ppost = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            collect_chunk_hidden(plan, tok_list, /*contiguous=*/false, 0u, cur_M);
            if (prof) ctx.prof.pp_post_us += us_since(tp_ppost);
        }

        auto st = run_output_head();
        if (st != GGML_STATUS_SUCCESS) return st;
        if (prof) ctx.prof.pp_calls++;
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // Check if k_idxs is one contiguous run (standard fast prefill) or multiple runs (mixed Prefill+Decode)
    const uint32_t chunk_cap = chunk_streams > 1u ? g.M : choose_prefill_chunk(g);
    std::vector<detail::PrefillGroup> mixed;
    if (!n_gdn_layers && has_kv_rows && kv_rows_slices == 1 && !env_flag("CV84X6_NO_COMPACT_KV")) {
        mixed = detail::independent_prefill(g.M, g.n_outputs, ctx.host_kidxs_buf.data(),
                                           ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(),
                                           mask_cols, max_seq);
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
            detail::PrefillRows::make(mixed[group].streams, g.M, max_seq, tok_list,
                                      ctx.host_kv_rows_buf.data(), ctx.host_mask_f16.data(),
                                      mask_cols, /*shared_map=*/true);
        if (!mixed.empty() && shifted) kv_buf->order_rows(packed.view, &packed.columns);
        const uint32_t need = packed.view.rows ? packed.view.longest : compute_max_active_kv_for_tokens(tok_list) + 1u;
        const bool use_256_prefill_bucket = single_contiguous && !has_kv_rows && gdn_n_seqs == 1u;
        const uint32_t kv_bucket = choose_kv_bucket(need, max_seq, use_256_prefill_bucket);

        const bool causal = use_256_prefill_bucket &&
                            (!gdn_is_replay || (has_kq_mask && cur_M >= 256 && !env_flag("CV84X6_NO_REPLAY_CACHE"))) &&
                            detail::causal_suffix(cur_M, runs.front().cell_offset, kv_bucket,
                                has_kq_mask ? ctx.host_mask_f16.data() + static_cast<size_t>(c0) * mask_cols : nullptr,
                                mask_cols);
        const bool chunk_rep_first = (c0 == 0u);
        const bool chunk_rep_last = (c0 + cur_M >= g.M);
        // Eight single-token streams and a single eight-token stream can
        // have the same M, KV span and physical write run. Their recurrent
        // state programs have different slot counts.
        const uint32_t chunk_seqs = n_gdn_layers && cur_M == g.M ? gdn_n_seqs : 1u;
        auto bind_streams = [&](LlmPlanExecConfig& pcfg) {
            pcfg.gdn_n_seqs = chunk_seqs;
            pcfg.index_streams = packed.view.rows;
            pcfg.fa_n_streams = std::max(1u, pcfg.index_streams);
            if (!single_contiguous) {
                pcfg.fa_kv_write_runs = runs;
            } else if (pcfg.fa_n_streams > 1) {
                // The contiguous base has already been shifted to the
                // first cell. One run spans all the query streams.
                pcfg.fa_kv_write_runs = {{0, cur_M, 0}};
            }
        };
        uint64_t plan_key = g.structural_hash ^
                            (static_cast<uint64_t>(cur_M) << 32) ^
                            (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<uint64_t>(causal) << 58) ^
                            detail::recurrent_plan_key(chunk_seqs, packed.view.rows, gdn_replay_n_pend,
                                                       gdn_replay_keep && chunk_rep_last,
                                                       chunk_rep_first ? gdn_replay_n_rep : nullptr);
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
        if (single_contiguous && cur_M == chunk_cap) {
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
                pcfg.max_seq = max_seq;
                pcfg.fuse_head = false;
                pcfg.fa_causal_suffix = causal;
                bind_streams(pcfg);
                pcfg.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
                pcfg.gdn_rec_slot_stride = gdn_rec_slot_bytes;
                pcfg.gdn_is_replay = gdn_is_replay;
                pcfg.gdn_replay_keep = gdn_replay_keep && chunk_rep_last;
                pcfg.gdn_replay_n_pend = gdn_replay_n_pend;
                if (chunk_rep_first) {
                    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                        pcfg.gdn_replay_n_rep[s] = gdn_replay_n_rep[s];
                    }
                }
                pcfg.gdn_spk_slot_stride = gdn_spk_slot_bytes;
                pcfg.gdn_spv_slot_stride = gdn_spv_slot_bytes;
                pcfg.gdn_spgb_slot_stride = gdn_spgb_slot_bytes;
                bool need_ext = false;
                CachedLlmPlan built = build_llm_plan(
                    ctx, *rt, g, pcfg, gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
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
                pcfg.max_seq = max_seq;
                pcfg.fuse_head = false;
                pcfg.fa_causal_suffix = causal;
                bind_streams(pcfg);
                pcfg.gdn_conv_slot_stride = gdn_conv4_slot_bytes;
                pcfg.gdn_rec_slot_stride = gdn_rec_slot_bytes;
                pcfg.gdn_is_replay = gdn_is_replay;
                pcfg.gdn_replay_keep = gdn_replay_keep && chunk_rep_last;
                pcfg.gdn_replay_n_pend = gdn_replay_n_pend;
                if (chunk_rep_first) {
                    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                        pcfg.gdn_replay_n_rep[s] = gdn_replay_n_rep[s];
                    }
                }
                pcfg.gdn_spk_slot_stride = gdn_spk_slot_bytes;
                pcfg.gdn_spv_slot_stride = gdn_spv_slot_bytes;
                pcfg.gdn_spgb_slot_stride = gdn_spgb_slot_bytes;
                bool need_ext = false;
                ctx.tail_prefill_plan = build_llm_plan(
                    ctx, *rt, g, pcfg, gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext);
                ctx.tail_prefill_key = plan_key;
                plan = &ctx.tail_prefill_plan;
            }
        }
        if (prof) ctx.prof.pp_plan_us += us_since(tp_pplan);

        auto tp_prope = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        upload_gdn_wy_if_needed(plan);
        write_chunk_hidden_contiguous(plan, c0, cur_M);

        std::vector<int32_t> chunk_pos;
        const int32_t* chunk_pos_ptr = nullptr;
        if (!mrope_used) {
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

        const uint64_t kv_write_shift =
            single_contiguous ? (runs[0].cell_offset * first_fa->head_dim * 2ULL) : 0ULL;
        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
        req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
        req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        if (n_gdn_layers > 0) {
            req.inputs.push_back({gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            req.inputs.push_back({gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            req.inputs.push_back({gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
            if (gdn_is_replay) {
                req.inputs.push_back({gdn_spk_run_base, make_tagged_addr(kTagGdnSpk, 0), 0});
                req.inputs.push_back({gdn_spv_run_base, make_tagged_addr(kTagGdnSpv, 0), 0});
                req.inputs.push_back({gdn_spgb_run_base, make_tagged_addr(kTagGdnSpgb, 0), 0});
            }
        }
        auto tp_pnpu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ctx.stats.multi_fullnet_launches += plan->launch_prefill(*rt, req, *wbuf0);
        if (prof) ctx.prof.pp_npu_us += us_since(tp_pnpu);

        auto tp_ppost = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        collect_chunk_hidden(plan, tok_list, /*contiguous=*/true, c0, cur_M);
        if (prof) ctx.prof.pp_post_us += us_since(tp_ppost);
        c0 += cur_M;
    }

    auto st = run_output_head();
    if (st != GGML_STATUS_SUCCESS) return st;
    (void)half_R;
    if (prof) ctx.prof.pp_calls++;
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
