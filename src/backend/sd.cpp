#include "sd.hpp"
#include "sd_state.hpp"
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
                     static_cast<unsigned long long>(s.cpu_fallback_ops),
                     static_cast<unsigned long long>(s.plan_cache_hits),
                     static_cast<unsigned long long>(s.plan_cache_misses),
                     static_cast<unsigned long long>(s.weight_cache_hits),
                     static_cast<unsigned long long>(s.weight_cache_misses));
    }
}

bool try_execute_diffusion_2d_graph(BackendContext& ctx, ggml_cgraph* cgraph,
                                           enum ggml_status& out_status) {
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

    std::vector<int> owner(static_cast<size_t>(n_nodes), -1);
    for (size_t s = 0; s < segs.size(); ++s) {
        for (int idx : segs[s].owned_nodes) {
            if (idx >= 0 && idx < n_nodes) owner[static_cast<size_t>(idx)] = static_cast<int>(s);
        }
    }

    for (int i = 0; i < n_nodes; ++i) {
        const int seg_id = owner[static_cast<size_t>(i)];
        if (seg_id >= 0) {
            const auto& seg = segs[static_cast<size_t>(seg_id)];
            if (i != seg.last_node_idx) continue;
            if (seg.output && !(seg.output->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
            bool ok = false;
#ifdef CV84X6_ENABLE_BMLIB
            try {
                ok = execute_sd_segment_npu(ctx, st, seg);
            } catch (const std::invalid_argument& e) {
                if (ctx.debug) {
                    std::fprintf(stderr, "[cv84x6-sd] segment kind=%d unsupported geometry fallback (%s)\n",
                                 static_cast<int>(seg.kind), e.what());
                }
                ok = false;
            } catch (const std::exception& e) {
                // Never swallow hardware/runtime launch failures into silent retry loops (which can trip
                // the kernel driver's 16-timeout degraded mailbox latch); fail fast cleanly!
                std::fprintf(stderr, "[cv84x6-sd] fatal NPU runtime error on segment kind=%d: %s\n",
                             static_cast<int>(seg.kind), e.what());
                out_status = GGML_STATUS_FAILED;
                return true;
            }
#endif
            if (!ok) {
                for (int oi : seg.owned_nodes) {
                    st.stats.cpu_fallback_ops++;
                    auto fst = execute_fallback_node(ctx.stats, ggml_graph_node(cgraph, oi));
                    if (fst != GGML_STATUS_SUCCESS) {
                        out_status = fst;
                        return true;
                    }
                }
            }
        } else {
            st.stats.cpu_fallback_ops++;
            auto fst = execute_fallback_node(ctx.stats, ggml_graph_node(cgraph, i));
            if (fst != GGML_STATUS_SUCCESS) {
                out_status = fst;
                return true;
            }
        }
    }

    out_status = GGML_STATUS_SUCCESS;
    return true;
}

} // namespace cv84x6::backend::sd_exec
