#pragma once

#include "cv84x6/runtime.hpp"
#include "cv84x6/types.hpp"
#include "ggml-backend.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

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

    // Virtual multi-chip cooperative device state (when CV84X6_MULTI_MODE=pp|tp|auto and N>=2)
    bool is_multi_virtual = false;
    MultiChipMode multi_mode = MultiChipMode::None;
    MultiChipMode resolved_auto_mode = MultiChipMode::None;
    std::vector<int> multi_dev_ids;
    std::vector<DeviceMode> multi_dev_modes;
    std::vector<std::unique_ptr<DeviceContext>> multi_sub_devs;
    std::vector<size_t> pp_stage_counts;
#ifdef CV84X6_ENABLE_BMLIB
    std::unique_ptr<BareRuntime> rt;
    std::unique_ptr<MultiDeviceGroup> multi_group;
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
    MultiDeviceGroup* ensure_multi_group();
#endif
};

} // namespace cv84x6::backend
