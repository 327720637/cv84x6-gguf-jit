#include "device.hpp"
#include "common.hpp"

#include <cstdio>
#include <vector>

namespace cv84x6::backend {

const CoreTopology& DeviceContext::resolve_topology_locked() {
    if (!topo_resolved) {
        try {
            topo = parse_core_list_env();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] FATAL: %s\n", e.what());
            std::fflush(stderr);
            std::exit(1);
        }
        desc_str = "Sophgo CV84X6 " + std::to_string(topo.num_cores) + "-Core NPU";
        if (topo.explicit_binding) {
            desc_str += " " + topo.to_string();
        }
        desc_str += " (GGUF-JIT)";
        topo_resolved = true;
    }
    return topo;
}

const char* DeviceContext::description() {
    std::lock_guard<std::mutex> lk(mu);
    resolve_topology_locked();
    return desc_str.c_str();
}

#ifdef CV84X6_ENABLE_BMLIB
BareRuntime* DeviceContext::ensure_runtime() {
    std::lock_guard<std::mutex> lk(mu);
    if (!rt && !rt_init_failed) {
        const CoreTopology t = resolve_topology_locked();
        try {
            auto candidate = std::make_unique<BareRuntime>(
                0, "/opt/sophon/libsophon-current/lib/tpu_module/libfirmware_core.so", t);
            if (env_flag("CV84X6_GGML_DEBUG")) {
                std::fprintf(stderr,
                             "[cv84x6-ggml] initialized BareRuntime cores=[%s] (start=%u count=%u hw_base_msg_id=%u)\n",
                             t.to_string().c_str(), t.core_start, t.num_cores, t.hw_base_msg_id());
            }
            // Optional NaN poison stress test before any model allocation
            int poison_mib = env_int("CV84X6_POISON_ION_MIB", 0);
            if (poison_mib > 0 && !poison_done) {
                size_t total_bytes = static_cast<size_t>(poison_mib) * 1024ULL * 1024ULL;
                size_t chunk = 64ULL * 1024ULL * 1024ULL;
                std::vector<uint32_t> pattern(chunk / 4u, 0x7FFF7FFFu);
                std::vector<IonBuffer> slabs;
                size_t rem = total_bytes;
                while (rem > 0) {
                    size_t cur = std::min(rem, chunk);
                    IonBuffer slab = candidate->alloc_ion(cur);
                    slab.upload(pattern.data(), cur, 0);
                    slabs.push_back(std::move(slab));
                    rem -= cur;
                }
                slabs.clear(); // Immediately release poisoned ION back to pool
                poison_done = true;
                if (env_flag("CV84X6_GGML_DEBUG")) {
                    std::fprintf(stderr, "[cv84x6-ggml] poisoned and released %d MiB ION with 0x7FFF7FFF\n",
                                 poison_mib);
                }
            }
            rt = std::move(candidate);
        } catch (const std::exception& e) {
            rt_init_failed = true;
            std::fprintf(stderr, "[cv84x6-ggml] BareRuntime init failed: %s\n", e.what());
        }
    }
    return rt.get();
}
#endif

} // namespace cv84x6::backend
