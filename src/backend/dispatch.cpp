#include "dispatch.hpp"
#include "buffer.hpp"
#include "context.hpp"
#include "capabilities.hpp"
#include "fallback.hpp"
#include "graph_cache.hpp"
#include "sd.hpp"
#include "tensor.hpp"
#ifdef CV84X6_ENABLE_BMLIB
#include "bidir.hpp"
#include "dense.hpp"
#include "linear_hc/execute.hpp"
#include "loop/execute.hpp"
#include "moe/execute.hpp"
#include "multi/execute.hpp"
#include "mtp.hpp"
#include "multidomain.hpp"
#include "qwen4.hpp"
#include "sampler_rows.hpp"
#include "tdnn_encoder.hpp"
#include "vision.hpp"
#include "whisper.hpp"
#include "conformer.hpp"
#include "audio_npu_ops.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstdio>
#include <optional>
#include <exception>
#include <mutex>
#include <vector>

namespace cv84x6::backend {

namespace {

// A matcher that declines a graph returns nullopt. A completed dispatch,
// including a failed launch or CPU prefix, returns its final GGML status.
using Result = std::optional<ggml_status>;

// Values belong to this request, even on a structural cache hit. Invalid
// indices are a failed request: running the graph to rediscover the error at
// GET_ROWS would already have changed the KV and recurrent state.
bool stage_output_ids(BackendContext& ctx, const MatchedLlmGraph& g) {
    auto& rows = ctx.host_outids_buf;
    if (!g.inp_out_ids || !g.n_outputs) {
        rows.clear();
        return true;
    }
    // Ordinary LLM crops have already passed the matcher or the cache's
    // layout probes. The host mock also exercises the separate HC matcher.
    if (g.has_hc && (g.inp_out_ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(g.inp_out_ids) ||
                     ggml_nelements(g.inp_out_ids) < g.n_outputs)) return false;
    rows.resize(g.n_outputs);
    if (!read_tensor_to_host(g.inp_out_ids, rows.data(), rows.size() * sizeof(int32_t))) return false;
    if (g.M == 1 && g.n_outputs == 1) return rows.front() == 0;
    return std::all_of(rows.begin(), rows.end(), [&](int32_t id) {
        return id >= 0 && static_cast<uint32_t>(id) < g.M;
    });
}

struct GraphDispatch {
    BackendContext& ctx;
    ggml_cgraph* cgraph;
    int n_nodes;

    ggml_status fallback(int first, int end) const;
    ggml_status run() const;
#ifdef CV84X6_ENABLE_BMLIB
    int after(const ggml_tensor* target) const;
    Result try_audio_frontend() const;
    Result try_mtp(const CachedCgraphMtpEntry* mcached) const;
    Result try_loop_llm() const;
    Result try_llm(const CachedCgraphLlmEntry* cached) const;
    Result try_bidir() const;
    Result try_vit() const;
    Result try_vision_segments() const;
    Result try_audio_encoder() const;
    Result try_tdnn_encoder() const;
#else
    bool match_host_graph(const MatchedLlmGraph*& llm) const;
#endif
};

ggml_status GraphDispatch::fallback(int first, int end) const {
    for (int i = first; i < end; ++i) {
        auto st = execute_fallback_node(ctx.stats, ggml_graph_node(cgraph, i));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

#ifdef CV84X6_ENABLE_BMLIB
int GraphDispatch::after(const ggml_tensor* target) const {
    for (int i = 0; i < n_nodes; ++i) {
        if (ggml_graph_node(cgraph, i) == target) return i + 1;
    }
    return 0;
}

// The dense plan uses one weight base. A quantized tensor can be present
// without having been repacked, for example in a compute buffer.
bool can_bind_dense_projections(const MatchedLlmGraph& g) {
    const auto owner = g.layers.front().attn_norm_w->buffer;
    auto* buf = find_buffer(owner);
    if (!buf) return false;
    std::lock_guard<std::mutex> lock(buf->mu);
    const bool allow_f16 = g.embedding_output ||
                           (g.has_output_norm && g.has_lm_head && g.lm_head_w != nullptr &&
                            g.lm_head_w->type == GGML_TYPE_F16);
    auto binds = [&](const ggml_tensor* w) {
        if (!w || w->buffer != owner || !w->data || !ggml_is_matrix(w) || !ggml_is_contiguous(w)) return false;
        if (w->type == GGML_TYPE_BF16 || (w->type == GGML_TYPE_F16 && allow_f16)) return true;
        const auto it = buf->repacked_map.find(buf->offset_of(w));
        if (it == buf->repacked_map.end()) return false;
        const auto& meta = it->second;
        return meta.orig_type == w->type && meta.K == w->ne[0] && meta.N == w->ne[1] && meta.E == 1;
    };
    for (const auto& l : g.layers) {
        if (l.attn_norm_w->buffer != owner || l.ffn_norm_w->buffer != owner ||
            !binds(l.w_gate) || !binds(l.w_up) || !binds(l.w_down)) return false;
        if (l.is_gdn) {
            if (!binds(l.gdn_wqkv) || !binds(l.gdn_wz) || !binds(l.gdn_walpha) ||
                !binds(l.gdn_wbeta) || !binds(l.gdn_wout)) return false;
        } else if ((l.wqkv ? !binds(l.wqkv)
                           : (!binds(l.wq) || !binds(l.wk) || (!l.k_eq_v && !binds(l.wv)))) ||
                   !binds(l.wo) || (l.attn_gate_w && !binds(l.attn_gate_w))) return false;
    }
    return !g.has_lm_head || (binds(g.lm_head_w) &&
                              (ggml_is_quantized(g.lm_head_w->type) ||
                               g.lm_head_w->type == GGML_TYPE_BF16 ||
                               g.lm_head_w->type == GGML_TYPE_F16));
}

using LlmExecutor = decltype(&execute_matched_dense_graph);

LlmExecutor select_llm_executor(const BackendContext& ctx, const MatchedLlmGraph& g) {
    if (ctx.dev_ctx && ctx.dev_ctx->is_multi_virtual) return execute_multi_llm_graph;
    if (g.has_linear_hc) return execute_matched_linear_hc_llm_graph;
    if (g.has_hc) return execute_matched_qwen4_llm_graph;
    if (g.has_moe) {
        if (is_multidomain_moe_llm(g)) {
            return execute_matched_multidomain_llm_graph;
        }
        return execute_matched_moe_llm_graph;
    }
    if (is_shortconv_or_embdnorm_llm(g)) return execute_matched_shortconv_llm_graph;
    if (is_multidomain_llm(g)) return execute_matched_multidomain_llm_graph;
    return execute_matched_dense_graph;
}

bool prepare_llm_rows(BackendContext& ctx, const MatchedLlmGraph& g, LlmExecutor execute) {
    if (execute == execute_multi_llm_graph) {
        if (!ctx.ensure_multi_sub_ctxs()) return false;
        auto& first = *ctx.multi_sub_ctxs.front();
        if (!stage_output_ids(first, g)) return false;
        ctx.host_outids_buf = first.host_outids_buf;
        if (!ctx.pp_async_state) {
            for (size_t i = 1; i < ctx.multi_sub_ctxs.size(); ++i) {
                ctx.multi_sub_ctxs[i]->host_outids_buf = first.host_outids_buf;
            }
        }
        return true;
    }
    // Other executors handle their own index and pruning protocols.
    if (execute != execute_matched_dense_graph && execute != execute_matched_moe_llm_graph &&
        execute != execute_matched_linear_hc_llm_graph) return true;
    return stage_output_ids(ctx, g);
}

Result GraphDispatch::try_audio_frontend() const {
    if (n_nodes >= 1 && n_nodes <= 8) {
        const ggml_tensor* nd = ggml_graph_node(cgraph, n_nodes - 1);
        if (nd && nd->op == GGML_OP_CONT && nd->src[0] && nd->src[0]->op == GGML_OP_NONE &&
            nd->type == GGML_TYPE_F32 && nd->src[0]->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(nd->src[0]) && ggml_are_same_shape(nd, nd->src[0]) &&
            nd->ne[0] >= 64 && (nd->ne[0] % 16) == 0 && nd->ne[2] == 1 && nd->ne[3] == 1) {
            auto data = fetch_tensor_as_f32_flat(nd->src[0]);
            store_f32_to_tensor(nd, data);
            ctx.stats.llm_fused_calls++;
            return GGML_STATUS_SUCCESS;
        }
    }
    MatchedStftMelGraph stft;
    if (match_stft_mel_graph(cgraph, stft)) {
        try {
            auto st = execute_matched_stft_mel(ctx, stft);
            if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] fused stft-mel error: %s\n", e.what());
            return GGML_STATUS_FAILED;
        }
    }
    MatchedRopeEncDecDecoderGraph rdec;
    if (match_rope_encdec_decoder_graph(cgraph, rdec)) {
        try {
            auto st = execute_matched_rope_encdec_decoder(ctx, rdec);
            if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] fused rope enc-dec decoder error: %s\n", e.what());
            return GGML_STATUS_FAILED;
        }
    }
    MatchedEncDecDecoderGraph dec;
    if (match_encdec_decoder_graph(cgraph, dec)) {
        try {
            auto st = execute_matched_encdec_decoder(ctx, dec);
            if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] fused enc-dec decoder error: %s\n", e.what());
            return GGML_STATUS_FAILED;
        }
    }
    MatchedCrossKvGraph cross;
    if (match_cross_kv_graph(cgraph, cross)) {
        try {
            auto st = execute_matched_cross_kv(ctx, cross);
            if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] fused cross-kv error: %s\n", e.what());
            return GGML_STATUS_FAILED;
        }
    }
    MatchedConv1dStemGraph conv;
    if (match_conv1d_stem_graph(cgraph, conv)) {
        try {
            auto st = execute_matched_conv1d_stem(ctx, conv);
            if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] fused conv1d stem error: %s\n", e.what());
            return GGML_STATUS_FAILED;
        }
    }
    return std::nullopt;
}

Result GraphDispatch::try_mtp(const CachedCgraphMtpEntry* mcached) const {
    if (!mcached) {
        MatchedMtpGraph mtp;
        if (match_mtp_graph(cgraph, mtp)) {
            int prefix_end = 0;
            if (!mtp.has_fused_e_get_rows && mtp.e_input && mtp.e_input->op != GGML_OP_NONE) {
                prefix_end = after(mtp.e_input);
            }
            if (!mtp.has_dev_h_get_rows && mtp.h_input && mtp.h_input->op != GGML_OP_NONE) {
                prefix_end = std::max(prefix_end, after(mtp.h_input));
            }
            mcached = &insert_cgraph_mtp_cache(ctx, cgraph, n_nodes, prefix_end, std::move(mtp));
        }
    }
    if (mcached) {
        const auto& mtp = mcached->matched;
        const auto prefix = fallback(0, mcached->prefix_end);
        if (prefix != GGML_STATUS_SUCCESS) return prefix;
        if (ctx.debug && ctx.stats.mtp_fused_calls == 0) {
            std::fprintf(stderr,
                         "[cv84x6-ggml] FUSED MTP graph: layers=%zu hidden=%u M=%u n_out=%u "
                         "draft_vocab=%u full_vocab=%u d2t=%d dev_h=%d topk=%zu tail_fallback=%d\n",
                         mtp.layers.size(), mtp.hidden_size, mtp.M, mtp.n_outputs,
                         mtp.draft_vocab_size, mtp.full_vocab_size,
                         mtp.has_d2t ? 1 : 0, mtp.has_dev_h_get_rows ? 1 : 0,
                         mtp.topk_rows.size(), (mtp.last_node_idx < n_nodes - 1) ? 1 : 0);
        }
        try {
            auto st = execute_matched_mtp_graph(ctx, mtp);
            if (st == GGML_STATUS_SUCCESS) {
                for (int i = mtp.last_node_idx + 1; i < n_nodes; ++i) {
                    if (i == mtp.h_nextn_write_idx) continue;
                    auto tst = execute_fallback_node(ctx.stats, ggml_graph_node(cgraph, i));
                    if (tst != GGML_STATUS_SUCCESS) return tst;
                }
                return GGML_STATUS_SUCCESS;
            }
            // The general fallback cannot read device-sharded weights.
            if (ctx.dev_ctx && ctx.dev_ctx->is_multi_virtual) return st;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] fused MTP execution error: %s\n", e.what());
#ifdef CV84X6_ENABLE_BMLIB
            if (ctx.dev_ctx) {
                if (ctx.dev_ctx->multi_group) {
                    (void)ctx.dev_ctx->multi_group->sync_all_noexcept();
                } else if (ctx.dev_ctx->rt && ctx.dev_ctx->rt->has_inflight()) {
                    try { ctx.dev_ctx->rt->sync_if_inflight(); } catch (...) {}
                }
            }
#endif
            return GGML_STATUS_FAILED;
        }
    }
    return std::nullopt;
}

Result GraphDispatch::try_loop_llm() const {
    MatchedLoopGraph loop_g;
    if (!match_loop_transformer_graph(cgraph, loop_g)) return std::nullopt;
    if (ctx.debug && ctx.stats.llm_fused_calls == 0) {
        std::fprintf(stderr,
                     "[cv84x6-ggml] FUSED Loop Transformer graph: visits=%zu hidden=%u M=%u n_out=%u "
                     "slots=%u vocab=%u/%u fused_get_rows=%d tail_fallback=%d\n",
                     loop_g.visits.size(), loop_g.hidden_size, loop_g.M, loop_g.n_outputs,
                     loop_g.n_slots, loop_g.vocab_unpadded, loop_g.vocab_padded,
                     loop_g.has_fused_get_rows ? 1 : 0, (loop_g.last_node_idx < n_nodes - 1) ? 1 : 0);
    }
    const auto launches = ctx.stats.multi_fullnet_launches;
    try {
        auto st = execute_matched_loop_graph(ctx, loop_g);
        if (st == GGML_STATUS_SUCCESS) {
            return fallback(loop_g.last_node_idx + 1, n_nodes);
        }
        if (ctx.stats.multi_fullnet_launches == launches) {
            ++ctx.stats.fallback_graph_calls;
            return fallback(0, n_nodes);
        }
        ctx.drain_after_error();
        return st;
    } catch (const std::exception& e) {
        ctx.drain_after_error();
        std::fprintf(stderr, "[cv84x6-ggml] fused Loop Transformer execution error: %s\n", e.what());
        return GGML_STATUS_FAILED;
    }
}

Result GraphDispatch::try_llm(const CachedCgraphLlmEntry* cached) const {
    auto tp_m = ctx.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    LlmExecutor execute = nullptr;
    if (!cached) {
        MatchedLlmGraph llm;
        if (!match_transformer_llm_graph(cgraph, llm)) return std::nullopt;
        execute = select_llm_executor(ctx, llm);
        const bool any_post_rope_qkn = std::any_of(
            llm.layers.begin(), llm.layers.end(),
            [](const MatchedLlmLayer& l) { return l.qk_norm_post_rope; });
        if (any_post_rope_qkn &&
            execute != execute_matched_dense_graph &&
            execute != execute_matched_moe_llm_graph) {
            ++ctx.stats.fallback_graph_calls;
            return fallback(0, n_nodes);
        }
        if (!prepare_llm_rows(ctx, llm, execute)) return GGML_STATUS_FAILED;
        // Check actual packing once, before admitting this graph to the cache.
        // A cache hit must not lock or walk the weight map on every token.
        if (execute == execute_matched_dense_graph && !can_bind_dense_projections(llm)) {
            ++ctx.stats.fallback_graph_calls;
            return fallback(0, n_nodes);
        }
        {
            int prefix_end = 0;
            const bool skip_get_rows =
                ctx.opt_fused_get_rows && llm.has_fused_get_rows &&
                llm.tok_embd_weight != nullptr &&
                (llm.tok_embd_weight->buffer == nullptr ||
                 ggml_backend_buffer_is_host(llm.tok_embd_weight->buffer)) &&
                llm.tok_embd_weight->data != nullptr &&
                ggml_is_contiguous(llm.tok_embd_weight);
            const ggml_tensor* stop_target = llm.input_embd;
            if (skip_get_rows) {
                // Stop prefix BEFORE the GET_ROWS(tok_embd, inp_tokens) node!
                const ggml_tensor* cur_e = llm.input_embd;
                while (cur_e) {
                    if (cur_e->op == GGML_OP_VIEW || cur_e->op == GGML_OP_RESHAPE ||
                        cur_e->op == GGML_OP_SCALE ||
                        (llm.has_embd_norm && cur_e->op == GGML_OP_RMS_NORM)) {
                        cur_e = cur_e->src[0];
                    } else if (llm.has_embd_norm && llm.embd_norm_w != nullptr &&
                               cur_e->op == GGML_OP_MUL &&
                               (cur_e->src[0] == llm.embd_norm_w || cur_e->src[1] == llm.embd_norm_w)) {
                        cur_e = (cur_e->src[0] == llm.embd_norm_w) ? cur_e->src[1] : cur_e->src[0];
                    } else {
                        break;
                    }
                }
                stop_target = cur_e ? cur_e : llm.input_embd;
            }
            for (int i = 0; i < n_nodes; ++i) {
                if (ggml_graph_node(cgraph, i) == stop_target) {
                    prefix_end = skip_get_rows ? i : (i + 1);
                    break;
                }
            }
            if ((llm.has_hc || llm.has_linear_hc) && skip_get_rows &&
                (!llm.has_ple || (llm.ple_table_w && llm.ple_table_w->data != nullptr))) {
                prefix_end = 0;
            }
            cached = &insert_cgraph_llm_cache(ctx, cgraph, n_nodes, prefix_end, std::move(llm));
        }
    } else {
        execute = select_llm_executor(ctx, cached->matched);
        if (!prepare_llm_rows(ctx, cached->matched, execute)) return GGML_STATUS_FAILED;
    }
    {
        const auto& llm = cached->matched;
        const auto prefix = fallback(0, cached->prefix_end);
        if (prefix != GGML_STATUS_SUCCESS) return prefix;
        if (ctx.profile && llm.M == 1u) {
            ctx.prof.dec_match_us += us_since(tp_m);
        }
        if (ctx.debug && ctx.stats.llm_fused_calls == 0) {
            std::fprintf(stderr,
                         "[cv84x6-ggml] FUSED LLM graph: layers=%zu hidden=%u M=%u n_out=%u vocab=%u "
                         "fused_get_rows=%d sample_stages=%zu tail_fallback=%d\n",
                         llm.layers.size(), llm.hidden_size, llm.M, llm.n_outputs, llm.vocab_size,
                         llm.has_fused_get_rows ? 1 : 0, llm.sampling_tail.stages.size(),
                         (llm.last_node_idx < n_nodes - 1) ? 1 : 0);
        }
        try {
            const bool log_gc = env_flag("CV84X6_MOE_PROFILE") && llm.M >= 64u;
            const auto gc_t0 = log_gc ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const auto launches = ctx.stats.multi_fullnet_launches;
            ctx.pp_inter_ubatch_allowed = (llm.last_node_idx + 1 >= n_nodes && cached->prefix_end == 0);
            auto st = execute(ctx, llm);
            ctx.pp_inter_ubatch_allowed = false;
            const auto gc_t1 = log_gc ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (st == GGML_STATUS_SUCCESS) {
                int tail_start = llm.last_node_idx + 1;
                // If stochastic BF16 sampling is disabled via ablation flag, execute tail ops via fallback!
                if (llm.sampling_tail.valid && !ctx.opt_stoch_sampling) {
                    const bool is_greedy =
                        (llm.sampling_tail.stages.size() == 1 &&
                         llm.sampling_tail.stages[0].kind == SamplingStage::Kind::Greedy) ||
                        llm.sampled_is_temp0_greedy;
                    if (!is_greedy && llm.logits_tensor != nullptr) {
                        for (int i = 0; i < n_nodes; ++i) {
                            if (ggml_graph_node(cgraph, i) == llm.logits_tensor) {
                                tail_start = i + 1;
                                break;
                            }
                        }
                    }
                }
                // Materialize only the selected ids/scores, at their
                // original point of use. The allocator may recycle
                // the same addresses for successive sequences.
                HostSamplerRows samples;
                const bool folded = tail_start < n_nodes && !env_flag("CV84X6_NO_BIAS_TOPK") &&
                    samples.prepare(ctx, cgraph, tail_start, llm.logits_tensor);
                if (folded) ctx.stats.bias_topk_rows += samples.selected.size();
                size_t row = 0;
                for (int i = tail_start + int(folded); i < n_nodes; ++i) {
                    if (folded && row < samples.plan.rows.size() && i == samples.plan.rows[row].first) {
                        const auto& spec = samples.plan.rows[row];
                        const auto& data = samples.selected[row++];
                        write_tensor_from_host(spec.top, data.ids.data(), data.ids.size() * sizeof(int32_t), true);
                        store_f32_to_tensor(spec.values, data.values);
                        i += 10;
                        continue;
                    }
                    // A sampler can leave part of the tail on the host. The
                    // target already scattered the normalized rows. Replaying
                    // this SET_ROWS from a virtual reshape overwrites them.
                    if (i == llm.h_nextn_write_idx && !llm.has_hc && !llm.has_ple) continue;
                    auto tst = execute_fallback_node(ctx.stats, ggml_graph_node(cgraph, i));
                    if (tst != GGML_STATUS_SUCCESS) return tst;
                }
                if (log_gc) {
                    const double exec_ms = us_since(gc_t0) / 1000.0;
                    const double tail_ms = us_since(gc_t1) / 1000.0;
                    std::fprintf(stderr, "[cv84x6-gc] M=%u n_out=%u prefix=%d tail_nodes=%d exec=%.2fms tail=%.2fms\n",
                                 llm.M, llm.n_outputs, cached->prefix_end, n_nodes - tail_start,
                                 exec_ms - tail_ms, tail_ms);
                }
                return GGML_STATUS_SUCCESS;
            }
            if (ctx.debug && st != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "[cv84x6-ggml] LLM executor returned %d (M=%u n_out=%u prune_M=%u)\n",
                             static_cast<int>(st), llm.M, llm.n_outputs, llm.post_prune_M);
            }
            if (ctx.stats.multi_fullnet_launches != launches) {
                ctx.drain_after_error();
                return st;
            }
            // An executor may decline a binding after a CPU prefix has
            // already run. Resume at the first untouched node exactly once.
            if (cached->prefix_end > 0) {
                ++ctx.stats.fallback_graph_calls;
                return fallback(cached->prefix_end, n_nodes);
            }
        } catch (const std::exception& e) {
            ctx.drain_after_error();
            std::fprintf(stderr, "[cv84x6-ggml] fused LLM execution error: %s\n", e.what());
            return GGML_STATUS_FAILED;
        }
    }
    return std::nullopt;
}

Result GraphDispatch::try_bidir() const {
    MatchedBidirEncoderGraph bidir;
    if (match_bidir_encoder_graph(cgraph, bidir)) {
        int prefix_end = 0;
        if (!bidir.has_fused_prologue && bidir.input_tensor) {
            prefix_end = after(bidir.input_tensor);
        }
        const auto prefix = fallback(0, prefix_end);
        if (prefix != GGML_STATUS_SUCCESS) return prefix;
        if (ctx.debug && ctx.stats.llm_fused_calls == 0) {
            std::fprintf(stderr,
                         "[cv84x6-ggml] FUSED Bidir Encoder graph: layers=%zu hidden=%u S=%u pool=%d l2=%d\n",
                         bidir.layers.size(), bidir.hidden_size, bidir.S,
                         static_cast<int>(bidir.pool_kind), bidir.has_l2_norm ? 1 : 0);
        }
        try {
            auto st = execute_matched_bidir_encoder_graph(ctx, bidir);
            if (st == GGML_STATUS_SUCCESS) {
                return fallback(bidir.last_node_idx + 1, n_nodes);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] fused Bidir Encoder execution error: %s\n", e.what());
            return GGML_STATUS_FAILED;
        }
    }
    return std::nullopt;
}

Result GraphDispatch::try_vit() const {
    MatchedVitGraph vit;
    if (match_vision_vit_graph(cgraph, vit)) {
        int prefix_end = 0;
        if (!vit.has_patch_embed) {
            prefix_end = after(vit.input_patches);
        }
        const auto prefix = fallback(0, prefix_end);
        if (prefix != GGML_STATUS_SUCCESS) return prefix;
        if (ctx.debug && ctx.stats.vit_fused_calls == 0) {
            std::fprintf(stderr,
                         "[cv84x6-ggml] FUSED ViT graph: blocks=%zu hidden=%u patches=%u patch_embed=%d merger=%d\n",
                         vit.layers.size(), vit.hidden_size, vit.n_patches,
                         vit.has_patch_embed ? 1 : 0, vit.has_merger ? 1 : 0);
        }
        try {
            auto st = execute_matched_vit_graph(ctx, vit);
            if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] fused ViT execution error: %s\n", e.what());
            return GGML_STATUS_FAILED;
        }
    }
    return std::nullopt;
}

Result GraphDispatch::try_vision_segments() const {
    std::vector<VisionGraphSegment> v_segs;
    if (plan_vision_graph_segments(cgraph, v_segs)) {
        if (ctx.debug && ctx.stats.vit_fused_calls == 0) {
            std::fprintf(stderr, "[cv84x6-ggml] FUSED Vision segments: count=%zu n_nodes=%d\n",
                         v_segs.size(), n_nodes);
        }
        std::vector<int> owner(static_cast<size_t>(n_nodes), -1);
        for (size_t s = 0; s < v_segs.size(); ++s) {
            for (int idx : v_segs[s].owned_nodes) {
                if (idx >= 0 && idx < n_nodes) owner[static_cast<size_t>(idx)] = static_cast<int>(s);
            }
        }
        for (int i = 0; i < n_nodes; ++i) {
            const int seg_id = owner[static_cast<size_t>(i)];
            if (seg_id >= 0) {
                const auto& seg = v_segs[static_cast<size_t>(seg_id)];
                if (i != seg.last_node_idx) continue;
                ggml_status sst = GGML_STATUS_FAILED;
                try {
                    if (seg.kind == VisionGraphSegment::Kind::VitStack) {
                        sst = execute_matched_vit_graph(ctx, seg.vit);
                    } else if (seg.kind == VisionGraphSegment::Kind::VisionMlp) {
                        sst = execute_matched_vision_mlp(ctx, seg.mlp);
                    } else if (seg.kind == VisionGraphSegment::Kind::VisionResampler) {
                        sst = execute_matched_vision_resampler(ctx, seg.resampler);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[cv84x6-ggml] vision segment %d error: %s\n", seg_id, e.what());
                    sst = GGML_STATUS_FAILED;
                }
                if (sst != GGML_STATUS_SUCCESS) {
                    for (int oi : seg.owned_nodes) {
                        const ggml_tensor* onode = ggml_graph_node(cgraph, oi);
                        if (try_execute_bf16_matmul_npu(ctx, onode)) continue;
                        auto fst = execute_fallback_node(ctx.stats, onode);
                        if (fst != GGML_STATUS_SUCCESS) return fst;
                    }
                }
            } else {
                const ggml_tensor* node = ggml_graph_node(cgraph, i);
                if (try_execute_bf16_matmul_npu(ctx, node)) continue;
                auto st = execute_fallback_node(ctx.stats, node);
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }
    return std::nullopt;
}

Result GraphDispatch::try_audio_encoder() const {
    MatchedAudioEncoderGraph enc;
    if (match_audio_encoder_graph(cgraph, enc)) {
        try {
            auto st = execute_matched_audio_encoder(ctx, enc);
            if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] fused audio encoder error: %s\n", e.what());
            return GGML_STATUS_FAILED;
        }
    }
    MatchedConformerEncoderGraph conf;
    if (match_conformer_encoder_graph(cgraph, conf)) {
        try {
            auto st = execute_matched_conformer_encoder(ctx, conf);
            if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] fused conformer encoder error: %s\n", e.what());
            return GGML_STATUS_FAILED;
        }
    }
    MatchedStreamingConformerGraph sconf;
    if (match_streaming_conformer_graph(cgraph, sconf)) {
        try {
            auto st = execute_matched_streaming_conformer(ctx, sconf);
            if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] fused streaming conformer error: %s\n", e.what());
            return GGML_STATUS_FAILED;
        }
    }
    ggml_status af_st = GGML_STATUS_SUCCESS;
    if (try_execute_audio_fused_graph(ctx, cgraph, af_st)) return af_st;
    return std::nullopt;
}

Result GraphDispatch::try_tdnn_encoder() const {
    MatchedConvTdnnPoolGraph tdnn;
    if (match_conv_tdnn_pool_graph(cgraph, tdnn)) {
        try {
            auto st = execute_matched_conv_tdnn_pool(ctx, tdnn);
            if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] fused tdnn encoder error: %s\n", e.what());
            return GGML_STATUS_FAILED;
        }
    }
    return std::nullopt;
}

#else
bool GraphDispatch::match_host_graph(const MatchedLlmGraph*& matched) const {
    if (lookup_cgraph_mtp_cache(ctx, cgraph, n_nodes)) return true;
    MatchedMtpGraph mtp;
    if (match_mtp_graph(cgraph, mtp)) {
        insert_cgraph_mtp_cache(ctx, cgraph, n_nodes, 0, std::move(mtp));
        return true;
    }
    if (const auto* cached = lookup_cgraph_llm_cache(ctx, cgraph, n_nodes)) {
        matched = &cached->matched;
        return true;
    }
    MatchedLlmGraph llm;
    if (match_transformer_llm_graph(cgraph, llm)) {
        matched = &insert_cgraph_llm_cache(ctx, cgraph, n_nodes, 0, std::move(llm)).matched;
        return true;
    }
    MatchedLoopGraph loop_g;
    if (match_loop_transformer_graph(cgraph, loop_g)) return true;
    MatchedBidirEncoderGraph bidir;
    if (match_bidir_encoder_graph(cgraph, bidir)) return true;
    MatchedConv1dStemGraph conv;
    MatchedAudioEncoderGraph enc;
    MatchedConformerEncoderGraph conf;
    MatchedStreamingConformerGraph sconf;
    MatchedCrossKvGraph cross;
    MatchedEncDecDecoderGraph dec;
    MatchedRopeEncDecDecoderGraph rdec;
    MatchedConvTdnnPoolGraph tdnn;
    if (match_conv1d_stem_graph(cgraph, conv)) return true;
    if (match_audio_encoder_graph(cgraph, enc)) {
        if (ctx.debug) {
            std::fprintf(stderr, "[cv84x6-ggml] matched audio_encoder: S=%u H=%u layers=%zu conv2d_stem=%d mlp_head=%d\n",
                         enc.S, enc.hidden_size, enc.layers.size(),
                         enc.conv2d_stem.valid ? 1 : 0, enc.mlp_head.valid ? 1 : 0);
        }
        return true;
    }
    if (match_conformer_encoder_graph(cgraph, conf)) {
        if (ctx.debug) {
            std::fprintf(stderr, "[cv84x6-ggml] matched conformer_encoder: S=%u H=%u layers=%zu stem=%zu out=%u\n",
                         conf.S, conf.hidden_size, conf.layers.size(), conf.stem_stages.size(), conf.out_dim);
        }
        return true;
    }
    if (match_streaming_conformer_graph(cgraph, sconf)) {
        if (ctx.debug) {
            std::fprintf(stderr, "[cv84x6-ggml] matched streaming_conformer: S=%u H=%u layers=%zu stem=%zu C=%u P=%u out=%u\n",
                         sconf.S, sconf.hidden_size, sconf.layers.size(), sconf.stem_stages.size(),
                         sconf.chunk_size, sconf.max_past, sconf.out_dim);
        }
        return true;
    }
    if (match_cross_kv_graph(cgraph, cross) || match_encdec_decoder_graph(cgraph, dec) ||
        match_rope_encdec_decoder_graph(cgraph, rdec)) return true;
    if (match_conv_tdnn_pool_graph(cgraph, tdnn)) {
        if (ctx.debug) {
            std::fprintf(stderr, "[cv84x6-ggml] matched conv_tdnn_pool: T=%u F=%u T1=%u S=%u res2d=%zu blocks=%zu out_dim=%u\n",
                         tdnn.T, tdnn.F, tdnn.T1, tdnn.S, tdnn.res2d_blocks.size(),
                         tdnn.blocks.size(), tdnn.out_dim);
        }
        return true;
    }
    MatchedVitGraph vit;
    if (match_vision_vit_graph(cgraph, vit)) return true;
    std::vector<VisionGraphSegment> segments;
    return plan_vision_graph_segments(cgraph, segments);
}
#endif

ggml_status GraphDispatch::run() const {
#ifdef CV84X6_ENABLE_BMLIB
    // Both caches validate their probes. Skip the full MTP DAG search on
    // repeated ordinary decode graphs, preserving MTP priority on misses.
    const CachedCgraphMtpEntry* mcached = lookup_cgraph_mtp_cache(ctx, cgraph, n_nodes);
    const CachedCgraphLlmEntry* cached = mcached ? nullptr : lookup_cgraph_llm_cache(ctx, cgraph, n_nodes);
    if (!cached) {
        if (!mcached) {
            if (auto status = try_audio_frontend()) return *status;
        }
    }
    if (!mcached && !cached && lookup_cgraph_sd_cache(ctx, cgraph, n_nodes)) {
        ggml_status sd_status = GGML_STATUS_SUCCESS;
        if (sd_exec::try_execute_diffusion_2d_graph(ctx, cgraph, sd_status)) return sd_status;
    }
    if (!cached) {
        if (auto status = try_mtp(mcached)) return *status;
    }
    if (auto status = try_llm(cached)) return *status;
    if (auto status = try_loop_llm()) return *status;
    if (ctx.pp_async_state) ctx.drain_pp_async();
    if (auto status = try_bidir()) return *status;
    if (auto status = try_audio_encoder()) return *status;
    if (auto status = try_tdnn_encoder()) return *status;
    if (auto status = try_vit()) return *status;
    if (auto status = try_vision_segments()) return *status;
#else
    if (lookup_cgraph_sd_cache(ctx, cgraph, n_nodes)) {
        ggml_status sd_status = GGML_STATUS_SUCCESS;
        if (sd_exec::try_execute_diffusion_2d_graph(ctx, cgraph, sd_status)) return sd_status;
    }
    const MatchedLlmGraph* llm = nullptr;
    if (match_host_graph(llm)) {
        if (llm && !stage_output_ids(ctx, *llm)) return GGML_STATUS_FAILED;
        ++ctx.stats.host_mock_matched;
        return fallback(0, n_nodes);
    }
#endif
    ggml_status sd_status = GGML_STATUS_SUCCESS;
    if (sd_exec::try_execute_diffusion_2d_graph(ctx, cgraph, sd_status)) {
        insert_cgraph_sd_cache(ctx, cgraph, n_nodes);
        return sd_status;
    }

    ctx.stats.fallback_graph_calls++;
    if (ctx.debug && ctx.stats.fallback_graph_calls <= 5) {
        std::fprintf(stderr, "[cv84x6-ggml] fallback graph compute: n_nodes=%d last_op=%s\n",
                     n_nodes, safe_op_name(ggml_graph_node(cgraph, n_nodes - 1)->op));
        if (ctx.stats.fallback_graph_calls <= 2 && env_flag("CV84X6_GGML_DEBUG_NODES")) {
            for (int i = 0; i < std::min(n_nodes, 12); ++i) {
                const auto* nd = ggml_graph_node(cgraph, i);
                std::fprintf(stderr, "  [head %d] op=%s name=%s ne=[%lld,%lld,%lld,%lld] type=%s s0=%s s1=%s\n",
                             i, safe_op_name(nd->op), nd->name,
                             (long long)nd->ne[0], (long long)nd->ne[1], (long long)nd->ne[2], (long long)nd->ne[3],
                             ggml_type_name(nd->type),
                             nd->src[0] ? safe_op_name(nd->src[0]->op) : "-",
                             nd->src[1] ? safe_op_name(nd->src[1]->op) : "-");
            }
            for (int i = std::max(12, n_nodes - 20); i < n_nodes; ++i) {
                const auto* nd = ggml_graph_node(cgraph, i);
                std::fprintf(stderr, "  [tail %d] op=%s name=%s ne=[%lld,%lld,%lld,%lld] type=%s s0=%s s1=%s\n",
                             i, safe_op_name(nd->op), nd->name,
                             (long long)nd->ne[0], (long long)nd->ne[1], (long long)nd->ne[2], (long long)nd->ne[3],
                             ggml_type_name(nd->type),
                             nd->src[0] ? safe_op_name(nd->src[0]->op) : "-",
                             nd->src[1] ? safe_op_name(nd->src[1]->op) : "-");
            }
        }
    }
    return fallback(0, n_nodes);
}

} // namespace

ggml_status cv84x6_backend_graph_compute(ggml_backend_t backend, ggml_cgraph* cgraph) try {
    auto& ctx = *static_cast<BackendContext*>(backend->context);
#ifdef CV84X6_ENABLE_BMLIB
    if (ctx.dev_ctx && ctx.dev_ctx->rt) {
        ctx.dev_ctx->rt->sync_if_inflight();
    }
#endif
    ++ctx.stats.graph_calls;
    const int n_nodes = cgraph ? ggml_graph_n_nodes(cgraph) : 0;
    if (n_nodes == 0) return GGML_STATUS_SUCCESS;
    const uint64_t fb_before = ctx.stats.fallback_graph_calls;
    const uint64_t cpu_fb_before = ctx.stats.cpu_fallback_ops;
    const uint64_t llm_before = ctx.stats.llm_fused_calls;
    const uint64_t vit_before = ctx.stats.vit_fused_calls;
    const ggml_status status = GraphDispatch{ctx, cgraph, n_nodes}.run();
    // Bump write_epoch on every BufferContext written by an executed non-view op
    // so cached weight slabs / lookup tables immediately observe in-graph writes
    // (including in-place ops, view aliases, fallback writes, and device writes).
    std::array<BufferContext*, 8> bumped{};
    size_t n_bumped = 0;
    std::vector<BufferContext*> bumped_overflow;
    auto mark_buf = [&](ggml_backend_buffer_t b) {
        if (!b) return;
        BufferContext* bc = find_buffer(b);
        if (!bc) return;
        for (size_t k = 0; k < n_bumped; ++k) {
            if (bumped[k] == bc) return;
        }
        for (BufferContext* p : bumped_overflow) {
            if (p == bc) return;
        }
        bc->write_epoch.fetch_add(1, std::memory_order_release);
        if (b->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            b->usage == GGML_BACKEND_BUFFER_USAGE_ANY) {
            sd_exec::on_buffer_freed(b);
        }
        if (n_bumped < bumped.size()) {
            bumped[n_bumped++] = bc;
        } else {
            bumped_overflow.push_back(bc);
        }
    };
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* nd = ggml_graph_node(cgraph, i);
        if (!nd) continue;
        switch (nd->op) {
            case GGML_OP_NONE:
            case GGML_OP_VIEW:
            case GGML_OP_RESHAPE:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                continue;
            default:
                break;
        }
        mark_buf(nd->buffer);
        if (nd->view_src) mark_buf(nd->view_src->buffer);
    }
    if (ctx.per_graph_stats) {
        std::fprintf(stderr,
                     "[cv84x6-ggml-turn] graph=%llu llm_fused=%llu vit_fused=%llu "
                     "fallback=%llu cpu_fallback_ops=%llu\n",
                     static_cast<unsigned long long>(ctx.stats.graph_calls),
                     static_cast<unsigned long long>(ctx.stats.llm_fused_calls - llm_before),
                     static_cast<unsigned long long>(ctx.stats.vit_fused_calls - vit_before),
                     static_cast<unsigned long long>(ctx.stats.fallback_graph_calls - fb_before),
                     static_cast<unsigned long long>(ctx.stats.cpu_fallback_ops - cpu_fb_before));
        std::fflush(stderr);
    }
    return status;
} catch (const std::exception& e) {
    std::fprintf(stderr, "[cv84x6-ggml] graph execution failed: %s\n", e.what());
    return GGML_STATUS_FAILED;
}

} // namespace cv84x6::backend
