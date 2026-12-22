#include "sd.hpp"
#include "sd_state.hpp"
#include "sd_resident.hpp"
#include "common.hpp"
#include "context.hpp"
#include "fallback.hpp"

#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

namespace cv84x6::backend::sd_exec {

namespace {

// Buffer invalidation must visit all live diffusion contexts. This registry
// borrows the states and is never used to find an executor's own cache.
struct StateRegistry {
    std::mutex mutex;
    std::unordered_set<SdRuntimeState*> live;
};

StateRegistry& registry() {
    static StateRegistry states;
    return states;
}

SdRuntimeState& get_state(BackendContext& ctx) {
    auto& states = registry();
    std::lock_guard<std::mutex> lock(states.mutex);
    if (!ctx.sd_state) {
        auto state = std::make_shared<SdRuntimeState>();
        states.live.insert(state.get());
        ctx.sd_state = std::move(state);
    }
    return *ctx.sd_state;
}

} // namespace

void on_buffer_freed(ggml_backend_buffer_t buf) {
#ifdef CV84X6_ENABLE_BMLIB
    if (!buf) return;
    auto& states = registry();
    std::lock_guard<std::mutex> lock(states.mutex);
    for (auto* state : states.live) state->evict_weights_for_buffer(buf);
#else
    (void)buf;
#endif
}

void release_state(BackendContext& ctx) {
    auto& states = registry();
    std::shared_ptr<SdRuntimeState> doomed;
    {
        std::lock_guard<std::mutex> lock(states.mutex);
        if (!ctx.sd_state) return;
        states.live.erase(ctx.sd_state.get());
        doomed = std::move(ctx.sd_state);
    }
    if (ctx.print_stats && doomed->stats.graphs_matched > 0) {
        const auto& s = doomed->stats;
        std::fprintf(stderr,
                     "[cv84x6-sd] graphs=%llu resnet=%llu conv2d=%llu gn=%llu up=%llu "
                     "adaln=%llu gres=%llu attn=%llu lin_dq2=%llu lin_bf16=%llu "
                     "rope=%llu norm=%llu glu=%llu lt=%llu elem=%llu cat=%llu fused=%llu "
                     "res_hit=%llu res_up=%llu res_dn=%llu res_alias=%llu "
                     "cpu_fb=%llu plan_hit=%llu plan_miss=%llu w_hit=%llu w_miss=%llu\n",
                     static_cast<unsigned long long>(s.graphs_matched),
                     static_cast<unsigned long long>(s.npu_resnet_calls),
                     static_cast<unsigned long long>(s.npu_conv2d_calls),
                     static_cast<unsigned long long>(s.npu_groupnorm_calls),
                     static_cast<unsigned long long>(s.npu_upsample_calls),
                     static_cast<unsigned long long>(s.npu_adaln_calls),
                     static_cast<unsigned long long>(s.npu_gated_res_calls),
                     static_cast<unsigned long long>(s.npu_attn_calls),
                     static_cast<unsigned long long>(s.npu_linear_dq2_calls),
                     static_cast<unsigned long long>(s.npu_linear_bf16_calls),
                     static_cast<unsigned long long>(s.npu_rope_calls),
                     static_cast<unsigned long long>(s.npu_norm_calls),
                     static_cast<unsigned long long>(s.npu_glu_calls),
                     static_cast<unsigned long long>(s.npu_layout_calls),
                     static_cast<unsigned long long>(s.npu_elemwise_calls),
                     static_cast<unsigned long long>(s.npu_concat_calls),
                     static_cast<unsigned long long>(s.npu_fused_block_calls),
                     static_cast<unsigned long long>(s.resident_hits),
                     static_cast<unsigned long long>(s.resident_uploads),
                     static_cast<unsigned long long>(s.resident_downloads),
                     static_cast<unsigned long long>(s.resident_aliases),
                     static_cast<unsigned long long>(s.cpu_fallback_ops),
                     static_cast<unsigned long long>(s.plan_cache_hits),
                     static_cast<unsigned long long>(s.plan_cache_misses),
                     static_cast<unsigned long long>(s.weight_cache_hits),
                     static_cast<unsigned long long>(s.weight_cache_misses));
    }
}

bool try_execute_diffusion_2d_graph(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    if (env_flag("CV84X6_NO_SD_FUSION")) return false;
    std::vector<SdGraphSegment> segs;
    if (!plan_diffusion_2d_segments(cgraph, segs)) return false;

    auto& st = get_state(ctx);
    st.stats.graphs_matched++;

    const int n_nodes = ggml_graph_n_nodes(cgraph);
    if (ctx.debug && st.stats.graphs_matched <= 4) {
        std::fprintf(stderr, "[cv84x6-sd] matched diffusion/2D graph: segments=%zu n_nodes=%d\n",
                     segs.size(), n_nodes);
    }

#ifndef CV84X6_ENABLE_BMLIB
    // On Host builds without BMLib hardware, execute every node in original GGML topological
    // order so ggml_gallocr buffer reuse lifetimes are never violated by segment deferral.
    for (int i = 0; i < n_nodes; ++i) {
        st.stats.cpu_fallback_ops++;
        auto fst = execute_fallback_node(ctx.stats, ggml_graph_node(cgraph, i));
        if (fst != GGML_STATUS_SUCCESS) {
            out_status = fst;
            return true;
        }
    }
    out_status = GGML_STATUS_SUCCESS;
    return true;
#else
    std::vector<int> owner(static_cast<size_t>(n_nodes), -1);
    for (size_t s = 0; s < segs.size(); ++s) {
        for (int idx : segs[s].owned_nodes) {
            if (idx >= 0 && idx < n_nodes) owner[static_cast<size_t>(idx)] = static_cast<int>(s);
        }
    }

    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return false;
    AsyncScopeGuard async_guard(*rt);
    ResidentBf16Pool pool(*rt, st, cgraph, owner, segs, ctx.opt_mmap_ion);

    std::unordered_map<int, uint64_t> fb_by_op;
    for (int i = 0; i < n_nodes; ++i) {
        pool.set_node_index(i);
        const int seg_id = owner[static_cast<size_t>(i)];
        if (seg_id >= 0) {
            const auto& seg = segs[static_cast<size_t>(seg_id)];
            if (i != seg.last_node_idx) continue;
            if (seg.output && !(seg.output->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
            bool ok = false;
            try {
                ok = execute_sd_segment_npu(ctx, st, pool, seg);
            } catch (const std::invalid_argument& e) {
                if (ctx.debug) {
                    std::fprintf(stderr, "[cv84x6-sd] segment kind=%d unsupported geometry fallback (%s)\n",
                                 static_cast<int>(seg.kind), e.what());
                }
                ok = false;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-sd] fatal NPU runtime error on segment kind=%d: %s\n",
                             static_cast<int>(seg.kind), e.what());
                out_status = GGML_STATUS_FAILED;
                return true;
            }
            if (!ok) {
                if (ctx.debug && st.stats.graphs_matched <= 4) {
                    std::fprintf(stderr, "[cv84x6-sd] NPU segment returned false: kind=%d out=%s ne=[%lld,%lld,%lld,%lld]\n",
                                 static_cast<int>(seg.kind),
                                 seg.output ? ggml_op_name(seg.output->op) : "null",
                                 seg.output ? (long long)seg.output->ne[0] : 0LL,
                                 seg.output ? (long long)seg.output->ne[1] : 0LL,
                                 seg.output ? (long long)seg.output->ne[2] : 0LL,
                                 seg.output ? (long long)seg.output->ne[3] : 0LL);
                }
                for (int oi : seg.owned_nodes) {
                    ggml_tensor* node = ggml_graph_node(cgraph, oi);
                    pool.before_cpu_fallback(node);
                    st.stats.cpu_fallback_ops++;
                    if (ctx.debug) fb_by_op[static_cast<int>(node->op)]++;
                    auto fst = execute_fallback_node(ctx.stats, node);
                    pool.after_cpu_fallback(node);
                    if (fst != GGML_STATUS_SUCCESS) {
                        out_status = fst;
                        return true;
                    }
                }
            }
        } else {
            ggml_tensor* node = ggml_graph_node(cgraph, i);
            if (pool.try_propagate_alias(node)) {
                continue;
            }
            pool.before_cpu_fallback(node);
            st.stats.cpu_fallback_ops++;
            if (ctx.debug) fb_by_op[static_cast<int>(node->op)]++;
            auto fst = execute_fallback_node(ctx.stats, node);
            pool.after_cpu_fallback(node);
            if (fst != GGML_STATUS_SUCCESS) {
                out_status = fst;
                return true;
            }
        }
    }
    if (ctx.debug && st.stats.graphs_matched <= 6 && !fb_by_op.empty()) {
        std::fprintf(stderr, "[cv84x6-sd] graph#%llu (n=%d segs=%zu) cpu_fb breakdown:",
                     static_cast<unsigned long long>(st.stats.graphs_matched), n_nodes, segs.size());
        for (const auto& kv : fb_by_op) {
            std::fprintf(stderr, " %s=%llu", ggml_op_name(static_cast<ggml_op>(kv.first)),
                         static_cast<unsigned long long>(kv.second));
        }
        std::fprintf(stderr, "\n");
    }

    pool.finalize_graph();
    async_guard.dismiss();

    out_status = GGML_STATUS_SUCCESS;
    return true;
#endif
}

} // namespace cv84x6::backend::sd_exec
