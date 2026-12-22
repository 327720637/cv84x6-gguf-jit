#pragma once

#include "cv84x6/runtime.hpp"
#include "cv84x6/types.hpp"
#include "ggml-backend.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>

namespace cv84x6::backend {

// One device owns the runtime. GGML buffers and backends borrow this object.
struct DeviceContext {
    std::mutex mu;
    int dev_id = 0;
    DeviceMode mode = DeviceMode::Unknown;
    int domain_bdf = 0;
    std::string name = "CV84X6";
    std::string pci_id_str;
    ggml_backend_buffer_type_t buft = nullptr;
    CoreTopology topo;
    bool topo_resolved = false;
    std::string desc_str;
#ifdef CV84X6_ENABLE_BMLIB
    std::unique_ptr<BareRuntime> rt;
    bool rt_init_failed = false;
    bool poison_done = false;
#endif
    std::atomic<size_t> active_ion_bytes{0};

    bool is_pcie_ep() const noexcept { return mode == DeviceMode::PcieEp; }
    bool supports_mmap() const noexcept { return mode != DeviceMode::PcieEp; }

    const CoreTopology& resolve_topology_locked();
    const char* description();
    bool query_memory(size_t& free_bytes, size_t& total_bytes);
#ifdef CV84X6_ENABLE_BMLIB
    BareRuntime* ensure_runtime();
#endif
};

} // namespace cv84x6::backend
