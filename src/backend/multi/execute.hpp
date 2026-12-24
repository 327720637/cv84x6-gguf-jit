#pragma once

#include "backend/context.hpp"
#include "cv84x6/ggml_graph_plan.hpp"

#include <cstddef>

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB
// Remap a matched LLM graph (either a pipeline stage slice [layer_begin, layer_end) or a full
// TP-sharded layer list) onto physical rank `rank`'s real BufferContexts and synthetic tensor views.
MatchedLlmGraph remap_matched_graph_for_rank(const MatchedLlmGraph& g,
                                             size_t rank,
                                             size_t layer_begin,
                                             size_t layer_end,
                                             bool include_head,
                                             uint64_t hash_salt);

// Copy shared host batch staging buffers (positions, KV indices, masks, embeddings, rope tables)
// from the virtual parent BackendContext to a physical rank sub-context.
void sync_host_batch_to_sub_ctx(const BackendContext& parent, BackendContext& sub);

// Top-level dispatcher for a virtual multi-chip cooperative device (PP or TP).
ggml_status execute_multi_llm_graph(BackendContext& ctx, const MatchedLlmGraph& g);

// Route B: Weighted Micro-Batched Overlapped Pipeline Parallelism (PP=N).
ggml_status execute_multi_pp_graph(BackendContext& ctx, const MatchedLlmGraph& g);

// Route A: Native Sharded Tensor Parallelism (TP=N) with A/B Prefill AllReduce Overlap.
ggml_status execute_multi_tp_graph(BackendContext& ctx, const MatchedLlmGraph& g);

// Shared TP logits publisher (sharded BF16 logits across multi_sub_ctxs[r]->logits_ion).
void publish_tp_sharded_logits(BackendContext& ctx,
                               MultiDeviceGroup& group,
                               const MatchedLlmGraph& g,
                               uint32_t n_rows,
                               uint32_t vocab_rank,
                               bool is_moe_head);

// Native Sharded Tensor Parallelism for HC + PLE + QSA + GDN/FA + MoE topologies.
ggml_status execute_tp_hc(BackendContext& ctx,
                          MultiDeviceGroup& group,
                          const MatchedLlmGraph& g,
                          const std::vector<MatchedLlmGraph>& rank_g,
                          bool ffn_only);
#endif

} // namespace cv84x6::backend
