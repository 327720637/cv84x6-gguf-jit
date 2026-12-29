#pragma once

#include "cv84x6/runtime.hpp"
#include "../workers.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace cv84x6::backend {

// Reusable BDC/GDMA command slots per core across visits.
// Stable physical addresses bound firmware/simulator stream decode caches.
// Sync launches use `storage_` (exact single-slot layout); async launches use a
// separate `async_storage_` slot so the CPU can emit & flush the next sync
// launch into `storage_` while an earlier async launch executes on NPU.
class LoopCommandBuffer {
public:
    void launch(BareRuntime& rt, const MultiCoreCmdBuffer& cmd,
                const std::vector<TensorBinding>& bindings, bool use_mmap,
                detail::WorkerPool* pool = nullptr) {
        launch_impl(rt, cmd, bindings, use_mmap, /*sync=*/true, pool);
    }

    void launch_async(BareRuntime& rt, const MultiCoreCmdBuffer& cmd,
                      const std::vector<TensorBinding>& bindings, bool use_mmap,
                      detail::WorkerPool* pool = nullptr) {
        launch_impl(rt, cmd, bindings, use_mmap, /*sync=*/false, pool);
    }

private:
    void launch_impl(BareRuntime& rt, const MultiCoreCmdBuffer& cmd,
                     const std::vector<TensorBinding>& bindings, bool use_mmap, bool sync,
                     detail::WorkerPool* pool) {
        MultiFullnetRequest req;
        req.num_cores = cmd.num_cores();
        req.inputs = bindings;
        size_t max_stream = 4096u;
        size_t total_upload_bytes = 0u;
        for (uint32_t c = 0; c < req.num_cores; ++c) {
            const auto& core = cmd.core(c);
            max_stream = std::max({max_stream, core.bdc_size(), core.gdma_size()});
            total_upload_bytes += core.bdc_size() + core.gdma_size();
            if (max_stream > std::numeric_limits<uint32_t>::max()) {
                throw std::overflow_error("loop: command stream exceeds descriptor size");
            }
            req.cmd_groups[c].push_back({
                static_cast<int32_t>(core.bdc_cmd_count()), static_cast<int32_t>(core.gdma_cmd_count()),
                static_cast<uint32_t>(core.bdc_size()), static_cast<uint32_t>(core.gdma_size())});
        }

        // Backends sharing model weights share these writable slots. Protect
        // slot selection, growth, upload, and submission under mu_.
        std::lock_guard<std::mutex> lock(mu_);
        if (!sync && async_inflight_) {
            rt.sync_if_inflight();
            async_inflight_ = false;
        }
        IonBuffer& buf = sync ? storage_ : async_storage_;
        const size_t stride = ensure_capacity(rt, buf, max_stream);

        const uint64_t base = buf.device_addr();
        auto* dst = use_mmap ? static_cast<uint8_t*>(buf.map()) : nullptr;
        auto upload = [&](size_t off, const void* data, size_t bytes) {
            if (!bytes) return;
            if (dst) {
                std::memcpy(dst + off, data, bytes);
                buf.flush(off, align_up_sz(bytes, 64u));
            } else {
                buf.upload(data, bytes, off);
            }
        };
        for (uint32_t c = 0; c < req.num_cores; ++c) {
            const size_t bdc_off = 2u * c * stride;
            const size_t gdma_off = bdc_off + stride;
            req.bdc_cmd_addrs[c] = base + bdc_off;
            req.gdma_cmd_addrs[c] = base + gdma_off;
        }
        // Parallelize per-core memcpy + cache flush across host cores for large dynamic streams.
        if (dst && pool && req.num_cores > 1u && total_upload_bytes >= (128u << 10)) {
            pool->parallel_for(req.num_cores, 1u, [&](size_t cb, size_t ce) {
                for (size_t c = cb; c < ce; ++c) {
                    const auto& core = cmd.core(static_cast<uint32_t>(c));
                    const size_t bdc_off = 2u * c * stride;
                    const size_t gdma_off = bdc_off + stride;
                    upload(bdc_off, core.bdc_data(), core.bdc_size());
                    upload(gdma_off, core.gdma_data(), core.gdma_size());
                }
            });
        } else {
            for (uint32_t c = 0; c < req.num_cores; ++c) {
                const auto& core = cmd.core(c);
                const size_t bdc_off = 2u * c * stride;
                const size_t gdma_off = bdc_off + stride;
                upload(bdc_off, core.bdc_data(), core.bdc_size());
                upload(gdma_off, core.gdma_data(), core.gdma_size());
            }
        }
        if (sync) {
            rt.launch_sync(req);
            async_inflight_ = false;
        } else {
            rt.launch_async(req);
            async_inflight_ = true;
        }
    }

    size_t ensure_capacity(BareRuntime& rt, IonBuffer& buf, size_t bytes) {
        // Derive the stride from the live allocation. Drain any in-flight
        // async launches before replacing ION storage so DMA never reads freed ION.
        constexpr size_t total_streams = 2u * kCoreNum;
        const size_t stride = buf.size() / total_streams;
        if (bytes <= stride) return stride;
        if (async_inflight_) {
            rt.sync_if_inflight();
            async_inflight_ = false;
        }
        size_t next = 1u << 20;
        while (next < bytes) {
            if (next > std::numeric_limits<size_t>::max() / total_streams / 2u) {
                throw std::overflow_error("loop: command ION size overflow");
            }
            next *= 2u;
        }
        buf = rt.alloc_ion(total_streams * next);
        return next;
    }

    std::mutex mu_;
    IonBuffer storage_;
    IonBuffer async_storage_;
    bool async_inflight_ = false;
};

} // namespace cv84x6::backend
