#include "sd.hpp"
#include "sd_state.hpp"
#include "sd_resident.hpp"
#ifdef CV84X6_ENABLE_BMLIB
#include "sd_npu.hpp"
#endif
#include "common.hpp"
#include "context.hpp"
#include "fallback.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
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
    if (ctx.profile && doomed->stats.graphs_matched > 0) {
        static const char* kKindNames[] = {
            "FusedConv2D", "Conv1DGemm", "FusedGroupNorm2D", "FusedResNet2D", "Upsample2D",
            "AdaLNZero", "GatedResidual", "JointAttention", "Linear2D", "MultiAxisRope",
            "Norm2D", "Glu2D", "LayoutTransform2D", "Elementwise2D", "Concat2D",
            "FusedDualLinearGlu", "FusedAdaLnDualLinearGlu", "FusedLinearGlu",
            "FusedLinearResidual", "FusedAdaLnLinear", "FusedLinearNormGatedRes",
            "FusedNormLinear", "FusedNormLinearGlu", "FusedLinearGatedRes",
            "FusedAdaLnLinearGlu", "BatchedLinear2D", "BatchedMlpBlock", "FusedViTBlock",
            "FusedCfgDitBlock", "FusedPostLnEncoderBlock", "FusedAdaLnMlpStack", "FusedNormMlpRes", "RelPosSelfAttn",
            "AudioConv1D", "ConvTranspose1D", "Snake1D", "Activation1D", "FusedConv3D", "DirectCopy4D",
        };
        const auto& p = doomed->prof;
        auto ms = [](uint64_t ns) { return static_cast<double>(ns) * 1e-6; };
        std::fprintf(stderr,
                     "[cv84x6-sd-prof] plan=%.2fms liveness=%.2fms finalize=%.2fms "
                     "w_pack=%.2fms prog_comp=%.2fms(evict=%llu) pe_stage=%.2fms(%llu) "
                     "res_up=%.2fms res_dn=%.2fms cpu_fb=%.2fms "
                     "aux_alloc=%llu syncs(aux=%llu scr=%llu res=%llu fb=%llu mat=%llu)\n",
                     ms(p.plan_ns), ms(p.liveness_ns), ms(p.finalize_ns),
                     ms(p.weight_pack_ns), ms(p.prog_compile_ns),
                     static_cast<unsigned long long>(p.prog_evicts),
                     ms(p.pe_stage_ns), static_cast<unsigned long long>(p.pe_stage_calls),
                     ms(p.upload_ns), ms(p.materialize_ns), ms(p.cpu_fb_ns),
                     static_cast<unsigned long long>(p.aux_alloc_calls),
                     static_cast<unsigned long long>(p.aux_wrap_syncs),
                     static_cast<unsigned long long>(p.scratch_grow_syncs),
                     static_cast<unsigned long long>(p.res_grow_syncs),
                     static_cast<unsigned long long>(p.cpu_fb_syncs),
                     static_cast<unsigned long long>(p.materialize_syncs));
        std::fprintf(stderr, "[cv84x6-sd-prof] segs:");
        for (size_t k = 0; k < sizeof(kKindNames) / sizeof(kKindNames[0]); ++k) {
            if (p.seg_calls[k] > 0) {
                std::fprintf(stderr, " %s=%llu(%.2fms)", kKindNames[k],
                             static_cast<unsigned long long>(p.seg_calls[k]), ms(p.seg_ns[k]));
            }
        }
        std::fprintf(stderr, "\n");
        if (!p.cpu_fb_op_calls.empty()) {
            std::fprintf(stderr, "[cv84x6-sd-prof] cpu_fb_ops:");
            for (const auto& kv : p.cpu_fb_op_calls) {
                const uint64_t tns = p.cpu_fb_op_ns.count(kv.first) ? p.cpu_fb_op_ns.at(kv.first) : 0ULL;
                std::fprintf(stderr, " %s=%llu(%.2fms)",
                             ggml_op_name(static_cast<ggml_op>(kv.first)),
                             static_cast<unsigned long long>(kv.second), ms(tns));
            }
            std::fprintf(stderr, "\n");
        }
    }
}

bool try_execute_diffusion_2d_graph(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    if (env_flag("CV84X6_NO_SD_FUSION")) return false;
    const auto t_plan0 = ctx.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto& st = get_state(ctx);
    st.profile_enabled = ctx.profile;

    const int n_nodes = ggml_graph_n_nodes(cgraph);
#ifdef CV84X6_ENABLE_BMLIB
    std::shared_ptr<SdRuntimeState::CachedGraphPlan> cached_plan;
    {
        std::vector<SdRuntimeState::CachedGraphPlan::NodeSig> sigs;
        std::vector<SdRuntimeState::CachedGraphPlan::LeafScalarSig> leaf_scalars;
        sigs.resize(static_cast<size_t>(std::max(0, n_nodes)));
        uint64_t sh = hash_mix(0x69A90001ULL, static_cast<uint64_t>(n_nodes));
        auto record_scalar_leaf = [&](const ggml_tensor* t) {
            if (!t || t->type != GGML_TYPE_F32 || ggml_nelements(t) != 1 ||
                !ggml_is_contiguous(t) || !t->data) {
                return;
            }
            const ggml_tensor* root = t;
            int guard = 0;
            while (root && (root->op == GGML_OP_RESHAPE || root->op == GGML_OP_VIEW) &&
                   root->src[0] && guard++ < 16) {
                root = root->src[0];
            }
            if (!root || root->op != GGML_OP_NONE) return;
            while (root->view_src && guard++ < 16) root = root->view_src;
            if (!root || root->op != GGML_OP_NONE || root->view_src != nullptr) return;
            for (const auto& existing : leaf_scalars) {
                if (existing.ptr == t) return;
            }
            float fv = 0.0f;
            ggml_backend_buffer_t rbuf = t->buffer ? t->buffer : root->buffer;
            if (rbuf && !ggml_backend_buffer_is_host(rbuf)) {
                ggml_backend_tensor_get(t, &fv, 0, sizeof(float));
            } else {
                std::memcpy(&fv, t->data, sizeof(float));
            }
            uint32_t bits = 0;
            std::memcpy(&bits, &fv, sizeof(bits));
            leaf_scalars.push_back({t, bits});
            sh = hash_mix(sh, reinterpret_cast<uintptr_t>(t) ^ (static_cast<uint64_t>(bits) << 1));
        };
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor* nd = ggml_graph_node(cgraph, i);
            auto& s = sigs[static_cast<size_t>(i)];
            s.ptr = nd;
            s.op = static_cast<int32_t>(nd->op);
            s.type = static_cast<int32_t>(nd->type);
            s.flags = nd->flags;
            for (int d = 0; d < 4; ++d) {
                s.ne[d] = nd->ne[d];
                s.nb[d] = nd->nb[d];
            }
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                s.src[k] = nd->src[k];
                if (nd->src[k]) {
                    sh = hash_mix(sh, reinterpret_cast<uintptr_t>(nd->src[k]) ^ static_cast<uint64_t>(k));
                    record_scalar_leaf(nd->src[k]);
                }
            }
            s.view_src = nd->view_src;
            s.view_offs = nd->view_offs;
            s.buffer = nd->buffer;
            s.data = nd->data;
            std::memcpy(s.op_params, nd->op_params, sizeof(s.op_params));
            sh = hash_mix(sh, reinterpret_cast<uintptr_t>(nd));
            sh = hash_mix(sh, (static_cast<uint64_t>(static_cast<uint32_t>(s.op)) << 32) |
                                  static_cast<uint32_t>(s.flags));
            sh = hash_mix(sh, static_cast<uint64_t>(s.ne[0]) ^ (static_cast<uint64_t>(s.ne[1]) << 17) ^
                                  reinterpret_cast<uintptr_t>(s.data));
            for (size_t w = 0; w + 1u < SdRuntimeState::CachedGraphPlan::NodeSig::kOpParamsWords; w += 2u) {
                const uint64_t pair = (static_cast<uint64_t>(static_cast<uint32_t>(s.op_params[w])) << 32) |
                                      static_cast<uint32_t>(s.op_params[w + 1u]);
                if (pair != 0ULL) sh = hash_mix(sh, pair ^ (static_cast<uint64_t>(w) << 56));
            }
        }
        {
            std::lock_guard<std::mutex> lk(st.graph_plan_mutex);
            for (auto it = st.graph_plan_cache.begin(); it != st.graph_plan_cache.end(); ++it) {
                if ((*it)->sig_hash == sh && (*it)->sigs == sigs &&
                    (*it)->leaf_scalars == leaf_scalars) {
                    cached_plan = *it;
                    if (it != st.graph_plan_cache.begin()) {
                        st.graph_plan_cache.erase(it);
                        st.graph_plan_cache.push_front(cached_plan);
                    }
                    break;
                }
            }
        }
        if (!cached_plan) {
            auto plan = std::make_shared<SdRuntimeState::CachedGraphPlan>();
            plan->sig_hash = sh;
            plan->sigs = std::move(sigs);
            plan->leaf_scalars = std::move(leaf_scalars);
            plan->matched = plan_diffusion_2d_segments(cgraph, plan->segs);
            if (plan->matched) {
                plan->owner.assign(static_cast<size_t>(n_nodes), -1);
                for (size_t s = 0; s < plan->segs.size(); ++s) {
                    for (int idx : plan->segs[s].owned_nodes) {
                        if (idx >= 0 && idx < n_nodes) plan->owner[static_cast<size_t>(idx)] = static_cast<int>(s);
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(st.graph_plan_mutex);
                st.graph_plan_cache.push_front(plan);
                constexpr size_t kMaxCachedGraphPlans = 8u;
                while (st.graph_plan_cache.size() > kMaxCachedGraphPlans) {
                    st.graph_plan_cache.pop_back();
                }
            }
            cached_plan = std::move(plan);
        }
    }
    if (!cached_plan->matched) return false;
    const auto& segs = cached_plan->segs;
    const auto& owner = cached_plan->owner;
#else
    std::vector<SdGraphSegment> segs;
    if (!plan_diffusion_2d_segments(cgraph, segs)) return false;
#endif

    if (ctx.profile) {
        st.prof.plan_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_plan0).count());
    }
    st.stats.graphs_matched++;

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
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return false;
    AsyncScopeGuard async_guard(*rt);
    const auto t_live0 = ctx.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    ResidentBf16Pool pool(*rt, st, cgraph, owner, segs, ctx.opt_mmap_ion, cached_plan.get());
    if (ctx.profile) {
        st.prof.liveness_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_live0).count());
    }
    const bool sync_prof = ctx.profile && env_flag("CV84X6_SD_SYNC_PROFILE");

    std::unordered_map<int, uint64_t> fb_by_op;
    for (int i = 0; i < n_nodes; ++i) {
        pool.set_node_index(i);
        const int seg_id = owner[static_cast<size_t>(i)];
        if (seg_id >= 0) {
            const auto& seg = segs[static_cast<size_t>(seg_id)];
            if (i != seg.last_node_idx) continue;
            if (seg.output && !(seg.output->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
            bool ok = false;
            const auto t_seg0 = ctx.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            try {
                ok = execute_sd_segment_npu(ctx, st, pool, seg);
                if (ok && sync_prof) pool.sync_npu();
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
            if (ok && ctx.profile) {
                const size_t kidx = static_cast<size_t>(seg.kind);
                if (kidx < SdProfile::kNumKinds) {
                    st.prof.seg_calls[kidx]++;
                    st.prof.seg_ns[kidx] += static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_seg0).count());
                }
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
                    const auto t_fb0 = ctx.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    pool.before_cpu_fallback(node);
                    st.stats.cpu_fallback_ops++;
                    if (ctx.debug) fb_by_op[static_cast<int>(node->op)]++;
                    auto fst = execute_fallback_node(ctx.stats, node);
                    pool.after_cpu_fallback(node);
                    if (ctx.profile) {
                        const uint64_t dt = static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_fb0).count());
                        st.prof.cpu_fb_ns += dt;
                        st.prof.cpu_fb_op_calls[static_cast<int>(node->op)]++;
                        st.prof.cpu_fb_op_ns[static_cast<int>(node->op)] += dt;
                    }
                    if (fst != GGML_STATUS_SUCCESS) {
                        out_status = fst;
                        return true;
                    }
                }
            }
        } else {
            ggml_tensor* node = ggml_graph_node(cgraph, i);
            if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                continue;
            }
            if (pool.try_propagate_alias(node)) {
                continue;
            }
            // Pure zero-op metadata views never read/write tensor data; never stall the NPU pipeline.
            if (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            const auto t_fb0 = ctx.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            pool.before_cpu_fallback(node);
            st.stats.cpu_fallback_ops++;
            if (ctx.debug) fb_by_op[static_cast<int>(node->op)]++;
            auto fst = execute_fallback_node(ctx.stats, node);
            pool.after_cpu_fallback(node);
            if (ctx.profile) {
                const uint64_t dt = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_fb0).count());
                st.prof.cpu_fb_ns += dt;
                st.prof.cpu_fb_op_calls[static_cast<int>(node->op)]++;
                st.prof.cpu_fb_op_ns[static_cast<int>(node->op)] += dt;
            }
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

    const auto t_fin0 = ctx.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    pool.finalize_graph();
    if (ctx.profile) {
        st.prof.finalize_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_fin0).count());
    }
    async_guard.dismiss();

    out_status = GGML_STATUS_SUCCESS;
    return true;
#endif
}

} // namespace cv84x6::backend::sd_exec
