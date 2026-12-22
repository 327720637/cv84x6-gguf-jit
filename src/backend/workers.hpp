#pragma once

#include "parallel.hpp"

#include <atomic>
#include <cstdint>

namespace cv84x6::backend {

// Process-wide worker pool and upload counters. Buffers can be filled
// before a graph (and therefore a backend execution context) exists.
detail::WorkerPool& g_thread_pool();

struct UploadProfile {
    std::atomic<bool> enabled{false};
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> ns{0};
    std::atomic<uint64_t> bytes{0};
};

extern UploadProfile upload_profile;

} // namespace cv84x6::backend
