#pragma once

#include "cv84x6/runtime.hpp"
#include "cv84x6/types.hpp"
#include "ggml-backend.h"

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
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
    struct TpLayerShardMeta {
        bool is_gdn = false;
        bool attn_sharded = false;
        bool kv_unshardable = false;
        uint32_t kv_group_rep = 1;
        uint32_t global_n_heads = 0;
        uint32_t global_n_kv_heads = 0;
        uint32_t head_dim = 0;
        bool ffn_replicated = false;
        bool moe_replicated = false;
        bool shexp_replicated = false;
    };
    std::unordered_map<uint32_t, uint32_t> tp_kv_group_rep;
    std::unordered_map<uint32_t, TpLayerShardMeta> tp_layer_meta;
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

    // Optional hooks registered by active virtual multi-chip BackendContexts to drain
    // in-flight asynchronous PP Stage 1 jobs before buffer reads/writes/clears.
    std::mutex pp_drain_mu;
    std::vector<std::pair<const void*, std::function<void()>>> pp_drain_hooks;
    using PpSyncLogitsFn = std::function<bool(const ggml_tensor*, void*, size_t, size_t)>;
    std::vector<std::pair<const void*, PpSyncLogitsFn>> pp_sync_logits_hooks;

    void register_pp_drain_hook(const void* owner, std::function<void()> fn) {
        std::lock_guard<std::mutex> lk(pp_drain_mu);
        for (auto& kv : pp_drain_hooks) {
            if (kv.first == owner) {
                kv.second = std::move(fn);
                return;
            }
        }
        pp_drain_hooks.emplace_back(owner, std::move(fn));
    }

    void register_pp_sync_logits_hook(const void* owner, PpSyncLogitsFn fn) {
        std::lock_guard<std::mutex> lk(pp_drain_mu);
        for (auto& kv : pp_sync_logits_hooks) {
            if (kv.first == owner) {
                kv.second = std::move(fn);
                return;
            }
        }
        pp_sync_logits_hooks.emplace_back(owner, std::move(fn));
    }

    void unregister_pp_drain_hook(const void* owner) {
        std::lock_guard<std::mutex> lk(pp_drain_mu);
        for (size_t i = 0; i < pp_drain_hooks.size(); ++i) {
            if (pp_drain_hooks[i].first == owner) {
                pp_drain_hooks.erase(pp_drain_hooks.begin() + static_cast<ptrdiff_t>(i));
                break;
            }
        }
        for (size_t i = 0; i < pp_sync_logits_hooks.size(); ++i) {
            if (pp_sync_logits_hooks[i].first == owner) {
                pp_sync_logits_hooks.erase(pp_sync_logits_hooks.begin() + static_cast<ptrdiff_t>(i));
                break;
            }
        }
    }

    void drain_pp_async() {
        std::vector<std::function<void()>> fns;
        {
            std::lock_guard<std::mutex> lk(pp_drain_mu);
            fns.reserve(pp_drain_hooks.size());
            for (const auto& kv : pp_drain_hooks) {
                if (kv.second) fns.push_back(kv.second);
            }
        }
        for (auto& fn : fns) fn();
    }

    bool try_materialize_pp_sync_logits(const ggml_tensor* tensor, void* dst, size_t offset, size_t size) {
        std::vector<PpSyncLogitsFn> fns;
        {
            std::lock_guard<std::mutex> lk(pp_drain_mu);
            if (pp_sync_logits_hooks.empty()) return false;
            fns.reserve(pp_sync_logits_hooks.size());
            for (const auto& kv : pp_sync_logits_hooks) {
                if (kv.second) fns.push_back(kv.second);
            }
        }
        for (auto& fn : fns) {
            if (fn(tensor, dst, offset, size)) return true;
        }
        return false;
    }
};

} // namespace cv84x6::backend
