#pragma once

#include "cv84x6/types.hpp"
#ifdef CV84X6_ENABLE_BMLIB
#include "cv84x6/runtime.hpp"
#endif

#include <atomic>
#include <memory>
#include <mutex>
#include <string>

namespace cv84x6::backend {

// One device owns the runtime. GGML buffers and backends borrow this object.
struct DeviceContext {
    std::mutex mu;
    CoreTopology topo;
    bool topo_resolved = false;
    std::string desc_str;
#ifdef CV84X6_ENABLE_BMLIB
    std::unique_ptr<BareRuntime> rt;
    bool rt_init_failed = false;
    bool poison_done = false;
#endif
    std::atomic<size_t> active_ion_bytes{0};

    const CoreTopology& resolve_topology_locked();
    const char* description();
#ifdef CV84X6_ENABLE_BMLIB
    BareRuntime* ensure_runtime();
#endif
};

} // namespace cv84x6::backend
