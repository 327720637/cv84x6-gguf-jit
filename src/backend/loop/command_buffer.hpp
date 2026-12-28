#pragma once

#include "cv84x6/runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace cv84x6::backend {

// Reuse one BDC/GDMA slot pair per core across visits. Stable physical
// addresses also bound the firmware and simulator stream decode caches.
class LoopCommandBuffer {
public:
    void launch(BareRuntime& rt, const MultiCoreCmdBuffer& cmd,
                const std::vector<TensorBinding>& bindings, bool use_mmap) {
        MultiFullnetRequest req;
        req.num_cores = cmd.num_cores();
        req.inputs = bindings;
        size_t max_stream = 4096u;
        for (uint32_t c = 0; c < req.num_cores; ++c) {
            const auto& core = cmd.core(c);
            max_stream = std::max({max_stream, core.bdc_size(), core.gdma_size()});
            if (max_stream > std::numeric_limits<uint32_t>::max()) {
                throw std::overflow_error("loop: command stream exceeds descriptor size");
            }
            req.cmd_groups[c].push_back({
                static_cast<int32_t>(core.bdc_cmd_count()), static_cast<int32_t>(core.gdma_cmd_count()),
                static_cast<uint32_t>(core.bdc_size()), static_cast<uint32_t>(core.gdma_size())});
        }

        // Backends sharing model weights share these writable slots. Protect
        // the entire upload through completion, including any ION replacement.
        std::lock_guard<std::mutex> lock(mu_);
        const size_t stride = ensure_capacity(rt, max_stream);
        const uint64_t base = storage_.device_addr();
        auto* dst = use_mmap ? static_cast<uint8_t*>(storage_.map()) : nullptr;
        auto upload = [&](size_t off, const void* data, size_t bytes) {
            if (!bytes) return;
            if (dst) {
                std::memcpy(dst + off, data, bytes);
                storage_.flush(off, align_up_sz(bytes, 64u));
            } else {
                storage_.upload(data, bytes, off);
            }
        };
        for (uint32_t c = 0; c < req.num_cores; ++c) {
            const auto& core = cmd.core(c);
            const size_t bdc_off = 2u * c * stride;
            const size_t gdma_off = bdc_off + stride;
            req.bdc_cmd_addrs[c] = base + bdc_off;
            req.gdma_cmd_addrs[c] = base + gdma_off;
            upload(bdc_off, core.bdc_data(), core.bdc_size());
            upload(gdma_off, core.gdma_data(), core.gdma_size());
        }
        rt.launch_sync(req);
    }

private:
    size_t ensure_capacity(BareRuntime& rt, size_t bytes) {
        // Derive the stride from the live allocation. If growth fails, the
        // old slots still have their original size and remain usable.
        constexpr size_t slots = 2u * kCoreNum;
        const size_t stride = storage_.size() / slots;
        if (bytes <= stride) return stride;
        size_t next = 1u << 20;
        while (next < bytes) {
            if (next > std::numeric_limits<size_t>::max() / slots / 2u) {
                throw std::overflow_error("loop: command ION size overflow");
            }
            next *= 2u;
        }
        storage_ = rt.alloc_ion(slots * next);
        return next;
    }

    std::mutex mu_;
    IonBuffer storage_;
};

} // namespace cv84x6::backend
