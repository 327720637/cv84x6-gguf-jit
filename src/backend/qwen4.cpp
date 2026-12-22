#include "qwen4.hpp"
#include "hc/request.hpp"

namespace cv84x6::backend {

ggml_status execute_matched_qwen4_llm_graph(BackendContext& ctx, const MatchedLlmGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    if (!g.has_hc || !g.has_moe || g.layers.empty()) return GGML_STATUS_FAILED;
    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;
    HcInputs graph;
    if (!graph.resolve(g, wbuf0) || !graph.stage(ctx, g)) return GGML_STATUS_FAILED;
    const auto& aux = ensure_moe_aux_pack(wbuf0, *rt, g);
    HcRequest request{ctx, g, rt, wbuf0, graph, aux};
    if (!request.prepare_history() || !request.prepare_embeddings() || !request.prepare_visibility()) {
        return GGML_STATUS_FAILED;
    }
    request.prepare_scratch();
    request.prepare_scores();
    return request.scratch.fast_decode ? request.decode() : request.prefill();
}

} // namespace cv84x6::backend
