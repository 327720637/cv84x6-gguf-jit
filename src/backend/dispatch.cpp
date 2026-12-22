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
#include "moe/execute.hpp"
#include "mtp.hpp"
#include "multidomain.hpp"
#include "qwen4.hpp"
#include "sampler_rows.hpp"
#include "vision.hpp"
#include "whisper.hpp"
#endif

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB
namespace {

ggml_status execute_matched_llm_graph(BackendContext& ctx,
                                           const MatchedLlmGraph& g) {
    if (g.has_hc) {
        return execute_matched_qwen4_llm_graph(ctx, g);
    }
    if (g.has_moe) {
        return execute_matched_moe_llm_graph(ctx, g);
    }
    if (is_shortconv_or_embdnorm_llm(g)) {
        return execute_matched_shortconv_llm_graph(ctx, g);
    }
    if (is_multidomain_llm(g)) {
        return execute_matched_multidomain_llm_graph(ctx, g);
    }
    return execute_matched_dense_graph(ctx, g);
}

} // namespace
#endif

ggml_status cv84x6_backend_graph_compute(ggml_backend_t backend, ggml_cgraph* cgraph) try {
    auto* ctx = static_cast<BackendContext*>(backend->context);
    ctx->stats.graph_calls++;

    const int n_nodes = cgraph ? ggml_graph_n_nodes(cgraph) : 0;
    if (n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

#ifdef CV84X6_ENABLE_BMLIB
    // Both caches validate their probes. Skip the full MTP DAG search on
    // repeated ordinary decode graphs, preserving MTP priority on misses.
    const CachedCgraphMtpEntry* mcached = lookup_cgraph_mtp_cache(*ctx, cgraph, n_nodes);
    const CachedCgraphLlmEntry* cached = mcached ? nullptr : lookup_cgraph_llm_cache(*ctx, cgraph, n_nodes);

    // 0a. Fast-reject Enc-Dec Decoder / Cross-KV / 1D Conv Stem before heavy O(N^2) Vision segment scans.
    // All three topologies are structurally disjoint from LLM, MTP, and 2D ViT graphs, and reject non-matches in <1 us.
    if (!mcached && !cached) {
        MatchedEncDecDecoderGraph dec;
        if (match_encdec_decoder_graph(cgraph, dec)) {
            try {
                auto st = execute_matched_encdec_decoder(*ctx, dec);
                if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused enc-dec decoder error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
        MatchedCrossKvGraph cross;
        if (match_cross_kv_graph(cgraph, cross)) {
            try {
                auto st = execute_matched_cross_kv(*ctx, cross);
                if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused cross-kv error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
        MatchedConv1dStemGraph conv;
        if (match_conv1d_stem_graph(cgraph, conv)) {
            try {
                auto st = execute_matched_conv1d_stem(*ctx, conv);
                if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused conv1d stem error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }

    // 0. Try Pure-DAG MTP (LLM_GRAPH_TYPE_DECODER_MTP) Single-Launch 4-Core Super-Fusion FIRST!
    {
        if (!mcached && !cached) {
            MatchedMtpGraph mtp;
            if (match_mtp_graph(cgraph, mtp)) {
                int prefix_end = 0;
                if (!mtp.has_fused_e_get_rows && mtp.e_input && mtp.e_input->op != GGML_OP_NONE) {
                    for (int i = 0; i < n_nodes; ++i) {
                        if (ggml_graph_node(cgraph, i) == mtp.e_input) {
                            prefix_end = std::max(prefix_end, i + 1);
                            break;
                        }
                    }
                }
                if (!mtp.has_dev_h_get_rows && mtp.h_input && mtp.h_input->op != GGML_OP_NONE) {
                    for (int i = 0; i < n_nodes; ++i) {
                        if (ggml_graph_node(cgraph, i) == mtp.h_input) {
                            prefix_end = std::max(prefix_end, i + 1);
                            break;
                        }
                    }
                }
                mcached = &insert_cgraph_mtp_cache(*ctx, cgraph, n_nodes, prefix_end, std::move(mtp));
            }
        }
        if (mcached) {
            const auto& mtp = mcached->matched;
            for (int i = 0; i < mcached->prefix_end; ++i) {
                auto st = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            if (ctx->debug && ctx->stats.mtp_fused_calls == 0) {
                std::fprintf(stderr,
                             "[cv84x6-ggml] FUSED MTP graph: layers=%zu hidden=%u M=%u n_out=%u "
                             "draft_vocab=%u full_vocab=%u d2t=%d dev_h=%d topk=%zu tail_fallback=%d\n",
                             mtp.layers.size(), mtp.hidden_size, mtp.M, mtp.n_outputs,
                             mtp.draft_vocab_size, mtp.full_vocab_size,
                             mtp.has_d2t ? 1 : 0, mtp.has_dev_h_get_rows ? 1 : 0,
                             mtp.topk_rows.size(), (mtp.last_node_idx < n_nodes - 1) ? 1 : 0);
            }
            try {
                auto st = execute_matched_mtp_graph(*ctx, mtp);
                if (st == GGML_STATUS_SUCCESS) {
                    for (int i = mtp.last_node_idx + 1; i < n_nodes; ++i) {
                        if (i == mtp.h_nextn_write_idx) continue;
                        auto tst = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                        if (tst != GGML_STATUS_SUCCESS) return tst;
                    }
                    return GGML_STATUS_SUCCESS;
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused MTP execution error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }

    // 1. Try generic Transformer / Hybrid-GDN LLM Graph-Level Super-Fusion (O(1) cached match!)
    {
        auto tp_m = ctx->profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!cached) {
            MatchedLlmGraph llm;
            if (match_transformer_llm_graph(cgraph, llm)) {
                int prefix_end = 0;
                const bool skip_get_rows =
                    ctx->opt_fused_get_rows && llm.has_fused_get_rows &&
                    llm.tok_embd_weight != nullptr &&
                    (llm.tok_embd_weight->buffer == nullptr ||
                     ggml_backend_buffer_is_host(llm.tok_embd_weight->buffer)) &&
                    llm.tok_embd_weight->data != nullptr &&
                    ggml_is_contiguous(llm.tok_embd_weight);
                const ggml_tensor* stop_target = llm.input_embd;
                if (skip_get_rows) {
                    // Stop prefix BEFORE the GET_ROWS(tok_embd, inp_tokens) node!
                    const ggml_tensor* cur_e = llm.input_embd;
                    while (cur_e && (cur_e->op == GGML_OP_VIEW || cur_e->op == GGML_OP_RESHAPE ||
                                     cur_e->op == GGML_OP_SCALE ||
                                     (llm.has_embd_norm && cur_e->op == GGML_OP_RMS_NORM))) {
                        cur_e = cur_e->src[0];
                    }
                    stop_target = cur_e ? cur_e : llm.input_embd;
                }
                for (int i = 0; i < n_nodes; ++i) {
                    if (ggml_graph_node(cgraph, i) == stop_target) {
                        prefix_end = skip_get_rows ? i : (i + 1);
                        break;
                    }
                }
                if (llm.has_hc && skip_get_rows &&
                    (!llm.has_ple || (llm.ple_table_w && llm.ple_table_w->data != nullptr))) {
                    prefix_end = 0;
                }
                cached = &insert_cgraph_llm_cache(*ctx, cgraph, n_nodes, prefix_end, std::move(llm));
            }
        }
        if (cached) {
            const auto& llm = cached->matched;
            for (int i = 0; i < cached->prefix_end; ++i) {
                auto st = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            if (ctx->profile && llm.M == 1u) {
                ctx->prof.dec_match_us += us_since(tp_m);
            }
            if (ctx->debug && ctx->stats.llm_fused_calls == 0) {
                std::fprintf(stderr,
                             "[cv84x6-ggml] FUSED LLM graph: layers=%zu hidden=%u M=%u n_out=%u vocab=%u "
                             "fused_get_rows=%d sample_stages=%zu tail_fallback=%d\n",
                             llm.layers.size(), llm.hidden_size, llm.M, llm.n_outputs, llm.vocab_size,
                             llm.has_fused_get_rows ? 1 : 0, llm.sampling_tail.stages.size(),
                             (llm.last_node_idx < n_nodes - 1) ? 1 : 0);
            }
            try {
                auto st = execute_matched_llm_graph(*ctx, llm);
                if (st == GGML_STATUS_SUCCESS) {
                    int tail_start = llm.last_node_idx + 1;
                    // If stochastic BF16 sampling is disabled via ablation flag, execute tail ops via fallback!
                    if (llm.sampling_tail.valid && !ctx->opt_stoch_sampling) {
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
                        samples.prepare(*ctx, cgraph, tail_start, llm.logits_tensor);
                    if (folded) ctx->stats.bias_topk_rows += samples.selected.size();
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
                        auto tst = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                        if (tst != GGML_STATUS_SUCCESS) return tst;
                    }
                    return GGML_STATUS_SUCCESS;
                }
                if (ctx->debug && st != GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr, "[cv84x6-ggml] execute_matched_llm_graph returned %d (M=%u n_out=%u prune_M=%u)\n",
                                 static_cast<int>(st), llm.M, llm.n_outputs, llm.post_prune_M);
                }
            } catch (const std::exception& e) {
                // Routing or JIT can fail while a shared expert is in flight.
                // Drain it before ggml may reuse the buffers on the error path.
                if (ctx->dev_ctx->rt) {
                    try {
                        ctx->dev_ctx->rt->sync();
                    } catch (const std::exception& sync_error) {
                        std::fprintf(stderr, "[cv84x6-ggml] drain failed: %s\n", sync_error.what());
                    }
                }
                std::fprintf(stderr, "[cv84x6-ggml] fused LLM execution error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }

    // 1b. Try generic Bidirectional Encoder Graph-Level Super-Fusion (BERT / RoBERTa / Nomic / ModernBERT / Jina / Rerankers)
    {
        MatchedBidirEncoderGraph bidir;
        if (match_bidir_encoder_graph(cgraph, bidir)) {
            int prefix_end = 0;
            if (!bidir.has_fused_prologue && bidir.input_tensor) {
                for (int i = 0; i < n_nodes; ++i) {
                    if (ggml_graph_node(cgraph, i) == bidir.input_tensor) {
                        prefix_end = i + 1;
                        break;
                    }
                }
            }
            for (int i = 0; i < prefix_end; ++i) {
                auto st = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            if (ctx->debug && ctx->stats.llm_fused_calls == 0) {
                std::fprintf(stderr,
                             "[cv84x6-ggml] FUSED Bidir Encoder graph: layers=%zu hidden=%u S=%u pool=%d l2=%d\n",
                             bidir.layers.size(), bidir.hidden_size, bidir.S,
                             static_cast<int>(bidir.pool_kind), bidir.has_l2_norm ? 1 : 0);
            }
            try {
                auto st = execute_matched_bidir_encoder_graph(*ctx, bidir);
                if (st == GGML_STATUS_SUCCESS) {
                    for (int i = bidir.last_node_idx + 1; i < n_nodes; ++i) {
                        auto tst = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                        if (tst != GGML_STATUS_SUCCESS) return tst;
                    }
                    return GGML_STATUS_SUCCESS;
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused Bidir Encoder execution error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }

    // 2. Try generic Pre-LayerNorm BF16 ViT + Patch-Embed + Merger Graph-Level Super-Fusion
    {
        MatchedVitGraph vit;
        if (match_vision_vit_graph(cgraph, vit)) {
            int prefix_end = 0;
            if (!vit.has_patch_embed) {
                for (int i = 0; i < n_nodes; ++i) {
                    if (ggml_graph_node(cgraph, i) == vit.input_patches) {
                        prefix_end = i + 1;
                        break;
                    }
                }
            }
            for (int i = 0; i < prefix_end; ++i) {
                auto st = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            if (ctx->debug && ctx->stats.vit_fused_calls == 0) {
                std::fprintf(stderr,
                             "[cv84x6-ggml] FUSED ViT graph: blocks=%zu hidden=%u patches=%u patch_embed=%d merger=%d\n",
                             vit.layers.size(), vit.hidden_size, vit.n_patches,
                             vit.has_patch_embed ? 1 : 0, vit.has_merger ? 1 : 0);
            }
            try {
                auto st = execute_matched_vit_graph(*ctx, vit);
                if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused ViT execution error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }

    // 2b. Try generic Multi-Stage Vision Segment Planner (non-RoPE / multi-stage ViT + VisionMlp + Cross-Attention Resampler)
    {
        std::vector<VisionGraphSegment> v_segs;
        if (plan_vision_graph_segments(cgraph, v_segs)) {
            if (ctx->debug && ctx->stats.vit_fused_calls == 0) {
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
                            sst = execute_matched_vit_graph(*ctx, seg.vit);
                        } else if (seg.kind == VisionGraphSegment::Kind::VisionMlp) {
                            sst = execute_matched_vision_mlp(*ctx, seg.mlp);
                        } else if (seg.kind == VisionGraphSegment::Kind::VisionResampler) {
                            sst = execute_matched_vision_resampler(*ctx, seg.resampler);
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[cv84x6-ggml] vision segment %d error: %s\n", seg_id, e.what());
                        sst = GGML_STATUS_FAILED;
                    }
                    if (sst != GGML_STATUS_SUCCESS) {
                        for (int oi : seg.owned_nodes) {
                            const ggml_tensor* onode = ggml_graph_node(cgraph, oi);
                            if (try_execute_bf16_matmul_npu(*ctx, onode)) continue;
                            auto fst = execute_fallback_node(ctx->stats, onode);
                            if (fst != GGML_STATUS_SUCCESS) return fst;
                        }
                    }
                } else {
                    const ggml_tensor* node = ggml_graph_node(cgraph, i);
                    if (try_execute_bf16_matmul_npu(*ctx, node)) continue;
                    auto st = execute_fallback_node(ctx->stats, node);
                    if (st != GGML_STATUS_SUCCESS) return st;
                }
            }
            return GGML_STATUS_SUCCESS;
        }
    }

    // 2c. Try generic Bidirectional Audio Transformer Encoder (checked after ViT / Vision segments)
    {
        MatchedAudioEncoderGraph enc;
        if (match_audio_encoder_graph(cgraph, enc)) {
            try {
                auto st = execute_matched_audio_encoder(*ctx, enc);
                if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused audio encoder error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }

    // 2d. Try Pure-Topological Diffusion / 2D Vision Segment Planner (DiT, UNet, VAE)
    {
        ggml_status sd_st = GGML_STATUS_SUCCESS;
        if (sd_exec::try_execute_diffusion_2d_graph(*ctx, cgraph, sd_st)) {
            return sd_st;
        }
    }
#else
    // Host mock mode: still exercise the MTP, LLM & ViT pattern matchers & O(1) cgraph cache in unit tests!
    bool host_matched = false;
    {
        const CachedCgraphMtpEntry* mcached = lookup_cgraph_mtp_cache(*ctx, cgraph, n_nodes);
        if (mcached) {
            host_matched = true;
        } else {
            MatchedMtpGraph mtp;
            if (match_mtp_graph(cgraph, mtp)) {
                insert_cgraph_mtp_cache(*ctx, cgraph, n_nodes, 0, std::move(mtp));
                host_matched = true;
            } else {
                const CachedCgraphLlmEntry* cached = lookup_cgraph_llm_cache(*ctx, cgraph, n_nodes);
                if (cached) {
                    host_matched = true;
                } else {
                    MatchedLlmGraph llm;
                    if (match_transformer_llm_graph(cgraph, llm)) {
                        insert_cgraph_llm_cache(*ctx, cgraph, n_nodes, 0, std::move(llm));
                        host_matched = true;
                    } else {
                        MatchedBidirEncoderGraph bidir;
                        if (match_bidir_encoder_graph(cgraph, bidir)) {
                            host_matched = true;
                        } else {
                            MatchedVitGraph vit;
                            if (match_vision_vit_graph(cgraph, vit)) {
                                host_matched = true;
                            } else {
                                MatchedConv1dStemGraph conv;
                                MatchedAudioEncoderGraph enc;
                                MatchedCrossKvGraph cross;
                                MatchedEncDecDecoderGraph dec;
                                if (match_conv1d_stem_graph(cgraph, conv) ||
                                    match_audio_encoder_graph(cgraph, enc) ||
                                    match_cross_kv_graph(cgraph, cross) ||
                                    match_encdec_decoder_graph(cgraph, dec)) {
                                    host_matched = true;
                                } else {
                                    std::vector<VisionGraphSegment> v_segs;
                                    if (plan_vision_graph_segments(cgraph, v_segs)) {
                                        host_matched = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (host_matched) {
        ctx->stats.host_mock_matched++;
        for (int i = 0; i < n_nodes; ++i) {
            auto st = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
        return GGML_STATUS_SUCCESS;
    }
    {
        ggml_status sd_st = GGML_STATUS_SUCCESS;
        if (sd_exec::try_execute_diffusion_2d_graph(*ctx, cgraph, sd_st)) {
            return sd_st;
        }
    }
#endif

    // 3. Clean general-purpose op-by-op fallback for auxiliary / probe / non-fused subgraphs
    ctx->stats.fallback_graph_calls++;
    if (ctx->debug && ctx->stats.fallback_graph_calls <= 5) {
        std::fprintf(stderr, "[cv84x6-ggml] fallback graph compute: n_nodes=%d last_op=%s\n",
                     n_nodes, safe_op_name(ggml_graph_node(cgraph, n_nodes - 1)->op));
        if (ctx->stats.fallback_graph_calls <= 2 && env_flag("CV84X6_GGML_DEBUG_NODES")) {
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
    for (int i = 0; i < n_nodes; ++i) {
        auto st = execute_fallback_node(ctx->stats, ggml_graph_node(cgraph, i));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
} catch (const std::exception& e) {
    std::fprintf(stderr, "[cv84x6-ggml] graph execution failed: %s\n", e.what());
    return GGML_STATUS_FAILED;
}

} // namespace cv84x6::backend
