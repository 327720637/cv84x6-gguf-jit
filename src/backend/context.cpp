#include "context.hpp"
#include "buffer.hpp"
#include "workers.hpp"
#include "sd.hpp"
#ifdef CV84X6_ENABLE_BMLIB
#include "multi/execute.hpp"
#endif

#include <cstdio>

namespace cv84x6::backend {

detail::WorkerPool& g_thread_pool() {
    const int slot = current_worker_pool_slot();
    if (slot == 0) {
        static detail::WorkerPool pp_pool0;
        return pp_pool0;
    }
    if (slot == 1) {
        static detail::WorkerPool pp_pool1;
        return pp_pool1;
    }
    static detail::WorkerPool pool;
    return pool;
}

UploadProfile upload_profile;

BackendContext::BackendContext(DeviceContext& device) : dev_ctx(&device) {
    opt_multi_proj = !env_flag("CV84X6_NO_MULTI_PROJ");
    opt_fused_swiglu = !env_flag("CV84X6_NO_FUSED_SWIGLU");
    opt_fused_res_norm = !env_flag("CV84X6_NO_FUSED_RES_NORM");
    opt_k_outer = !env_flag("CV84X6_NO_K_OUTER");
    opt_fused_get_rows = !env_flag("CV84X6_NO_FUSED_GET_ROWS");
    opt_mmap_ion = !env_flag("CV84X6_NO_MMAP_ION") && device.supports_mmap();
    opt_incr_rope = !env_flag("CV84X6_NO_INCR_ROPE");
    opt_stoch_sampling = !env_flag("CV84X6_NO_STOCH_SAMPLING");
    opt_vit_template = !env_flag("CV84X6_NO_VIT_TEMPLATE");
    opt_interlayer_fusion = !env_flag("CV84X6_NO_INTERLAYER_FUSION");
    debug = env_flag("CV84X6_GGML_DEBUG");
    print_stats = env_flag("CV84X6_GGML_STATS");
    per_graph_stats = env_flag("CV84X6_GGML_PER_GRAPH_STATS");
    profile = env_flag("CV84X6_GGML_PROFILE");
    if (profile) upload_profile.enabled = true;
}

bool BackendContext::ensure_multi_sub_ctxs() {
    if (!dev_ctx || !dev_ctx->is_multi_virtual || dev_ctx->multi_sub_devs.empty()) return false;
    if (multi_sub_ctxs.size() == dev_ctx->multi_sub_devs.size()) return true;
#ifdef CV84X6_ENABLE_BMLIB
    if (!dev_ctx->ensure_multi_group()) return false;
#endif
    multi_sub_ctxs.clear();
    multi_sub_ctxs.reserve(dev_ctx->multi_sub_devs.size());
    for (auto& sub : dev_ctx->multi_sub_devs) {
        auto sc = std::make_unique<BackendContext>(*sub);
        sc->print_stats = false; // Parent virtual BackendContext prints aggregated stats
        multi_sub_ctxs.push_back(std::move(sc));
    }
    return true;
}

#ifdef CV84X6_ENABLE_BMLIB
void BackendContext::begin_logits_generation() {
    if (pending_head_unconsumed) {
        stats.lazy_head_skipped++;
        pending_head_unconsumed = false;
    }
    pending_logits_gen++;
}

void BackendContext::ensure_ion(IonBuffer& buf, size_t need, ScratchPolicy policy) {
    if (!buf.valid() || buf.size() < need) {
        dev_ctx->rt->sync_if_inflight();
        buf = dev_ctx->rt->alloc_ion(need);
        if (opt_mmap_ion) buf.map();
        buf.zero();
        dev_ctx->rt->sync_all();
        if (&buf == &rope_mask_ion) last_mask_kv_bucket = 0;
    } else if (policy != ScratchPolicy::MapOnGrowth && opt_mmap_ion && !buf.is_mapped()) {
        buf.map();
    }
}

void BackendContext::drain_pp_async() {
    drain_multi_pp_async(*this);
}

// A shared expert may still be in flight if routing, assembly or a
// subsequent launch fails. Leave the original exception in charge.
void BackendContext::drain_after_error() noexcept {
    try {
        drain_pp_async();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[cv84x6-ggml] pp async drain failed: %s\n", e.what());
    }
    if (dev_ctx->multi_group) {
        try {
            dev_ctx->multi_group->sync_all();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] multi drain failed: %s\n", e.what());
        }
        return;
    }
    if (!dev_ctx->rt) return;
    try {
        dev_ctx->rt->sync();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[cv84x6-ggml] drain failed: %s\n", e.what());
    }
}
#endif

BackendContext::~BackendContext() {
#ifdef CV84X6_ENABLE_BMLIB
    if (dev_ctx) dev_ctx->unregister_pp_drain_hook(this);
    try {
        drain_pp_async();
    } catch (...) {
    }
    pp_async_state.reset();
#endif
    // Aggregate sub-context execution counters before tearing them down.
    for (const auto& sc : multi_sub_ctxs) {
        if (!sc) continue;
        stats.plan_cache_hits += sc->stats.plan_cache_hits;
        stats.plan_cache_misses += sc->stats.plan_cache_misses;
        stats.multi_fullnet_launches += sc->stats.multi_fullnet_launches;
        stats.lazy_head_skipped += sc->stats.lazy_head_skipped;
        stats.lazy_head_materialized += sc->stats.lazy_head_materialized;
        stats.backend_argmax_hits += sc->stats.backend_argmax_hits;
        stats.backend_stoch_hits += sc->stats.backend_stoch_hits;
        stats.fused_get_rows_hits += sc->stats.fused_get_rows_hits;
    }
    multi_sub_ctxs.clear();
    sd_exec::release_state(*this);

#ifdef CV84X6_ENABLE_BMLIB
    if (pending_head_unconsumed) {
        stats.lazy_head_skipped++;
        pending_head_unconsumed = false;
    }
    clear_pending_for_backend(this);
#endif
    if (print_stats) {
        std::fprintf(stderr,
                     "[cv84x6-ggml-stats] graphs=%llu llm_fused=%llu mtp_fused=%llu vit_fused=%llu "
                     "fallback=%llu mode=%s host_mock_matched=%llu cpu_fallback_ops=%llu "
                     "plan_hits=%llu plan_misses=%llu multi_fullnet=%llu "
                     "cgraph_hits=%llu lazy_head_skip=%llu lazy_head_run=%llu argmax_bf16=%llu "
                     "stoch_bf16=%llu fused_get_rows=%llu bias_topk_rows=%llu bias_mapped_rows=%llu\n",
                     static_cast<unsigned long long>(stats.graph_calls),
                     static_cast<unsigned long long>(stats.llm_fused_calls),
                     static_cast<unsigned long long>(stats.mtp_fused_calls),
                     static_cast<unsigned long long>(stats.vit_fused_calls),
                     static_cast<unsigned long long>(stats.fallback_graph_calls),
                     stats.mode,
                     static_cast<unsigned long long>(stats.host_mock_matched),
                     static_cast<unsigned long long>(stats.cpu_fallback_ops),
                     static_cast<unsigned long long>(stats.plan_cache_hits),
                     static_cast<unsigned long long>(stats.plan_cache_misses),
                     static_cast<unsigned long long>(stats.multi_fullnet_launches),
                     static_cast<unsigned long long>(stats.cgraph_cache_hits),
                     static_cast<unsigned long long>(stats.lazy_head_skipped),
                     static_cast<unsigned long long>(stats.lazy_head_materialized),
                     static_cast<unsigned long long>(stats.backend_argmax_hits),
                     static_cast<unsigned long long>(stats.backend_stoch_hits),
                     static_cast<unsigned long long>(stats.fused_get_rows_hits),
                     static_cast<unsigned long long>(stats.bias_topk_rows),
                     static_cast<unsigned long long>(stats.bias_mapped_rows));
    }
    if (profile && (prof.dec_calls > 0 || prof.verify_calls > 0 || prof.mtp_calls > 0 ||
                    prof.pp_calls > 0 || prof.vit_calls > 0)) {
        const uint64_t sc = upload_profile.calls.exchange(0);
        const double sus = static_cast<double>(upload_profile.ns.exchange(0)) / 1000.0;
        const uint64_t sb = upload_profile.bytes.exchange(0);
        if (prof.dec_calls > 0) {
            double n = static_cast<double>(prof.dec_calls);
            double gn = prof.dec_get_calls ? static_cast<double>(prof.dec_get_calls) : 1.0;
            std::fprintf(stderr,
                         "[cv84x6-prof-dec] calls=%llu | avg_us: match=%.1f meta=%.1f embd=%.1f "
                         "rope=%.1f plan=%.1f npu=%.1f post=%.1f | get_logits=%.1f (n=%llu) | "
                         "set_compute_total=%.1fus (n=%llu, bytes=%llu)\n",
                         static_cast<unsigned long long>(prof.dec_calls),
                         prof.dec_match_us / n, prof.dec_meta_us / n, prof.dec_embd_us / n,
                         prof.dec_rope_us / n, prof.dec_plan_us / n, prof.dec_npu_us / n,
                         prof.dec_post_us / n, prof.dec_get_us / gn,
                         static_cast<unsigned long long>(prof.dec_get_calls),
                         sus, static_cast<unsigned long long>(sc), static_cast<unsigned long long>(sb));
        }
        if (prof.verify_calls > 0) {
            double n = static_cast<double>(prof.verify_calls);
            std::fprintf(stderr,
                         "[cv84x6-prof-verify] calls=%llu avg_M=%.2f | avg_ms: npu=%.2f total=%.2f",
                         static_cast<unsigned long long>(prof.verify_calls),
                         static_cast<double>(prof.verify_tokens) / n,
                         prof.verify_npu_us / (n * 1000.0),
                         prof.verify_total_us / (n * 1000.0));
            for (int r = 0; r < 6; ++r) {
                if (prof.verify_nrep_calls[r] > 0) {
                    std::fprintf(stderr, " | nrep%d=%.2fms(n=%llu)", r,
                                 prof.verify_nrep_npu_us[r] / (static_cast<double>(prof.verify_nrep_calls[r]) * 1000.0),
                                 static_cast<unsigned long long>(prof.verify_nrep_calls[r]));
                }
            }
            std::fprintf(stderr, "\n");
        }
        if (prof.mtp_calls > 0) {
            double dn = prof.mtp_draft_calls ? static_cast<double>(prof.mtp_draft_calls) : 1.0;
            std::fprintf(stderr,
                         "[cv84x6-prof-mtp] calls=%llu draft_m1=%llu | draft_avg_ms: npu=%.2f total=%.2f | "
                         "catchup_total_ms=%.2f\n",
                         static_cast<unsigned long long>(prof.mtp_calls),
                         static_cast<unsigned long long>(prof.mtp_draft_calls),
                         prof.mtp_draft_npu_us / (dn * 1000.0),
                         prof.mtp_draft_total_us / (dn * 1000.0),
                         prof.mtp_catchup_total_us / 1000.0);
        }
        if (prof.pp_calls > 0) {
            double n = static_cast<double>(prof.pp_calls);
            std::fprintf(stderr,
                         "[cv84x6-prof-pp] calls=%llu | avg_us: meta=%.1f embd=%.1f rope=%.1f "
                         "plan=%.1f npu=%.1f post=%.1f head=%.1f | "
                         "set_compute_total=%.1fus (n=%llu, bytes=%llu)\n",
                         static_cast<unsigned long long>(prof.pp_calls),
                         prof.pp_meta_us / n, prof.pp_embd_us / n, prof.pp_rope_us / n,
                         prof.pp_plan_us / n, prof.pp_npu_us / n, prof.pp_post_us / n,
                         prof.pp_head_us / n, sus,
                         static_cast<unsigned long long>(sc), static_cast<unsigned long long>(sb));
        }
        if (prof.vit_calls > 0) {
            std::fprintf(stderr,
                         "[cv84x6-prof-vit] calls=%llu | total_ms: plan=%.2f pre=%.2f npu=%.2f post=%.2f\n",
                         static_cast<unsigned long long>(prof.vit_calls),
                         prof.vit_plan_us / 1000.0, prof.vit_pre_us / 1000.0,
                         prof.vit_npu_us / 1000.0, prof.vit_post_us / 1000.0);
        }
    }
}

} // namespace cv84x6::backend
