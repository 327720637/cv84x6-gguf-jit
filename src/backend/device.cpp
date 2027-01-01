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
        desc_str = "Sophgo CV84X6 ";
        if (is_multi_virtual && !multi_sub_devs.empty()) {
            const char* mlabel = (multi_mode == MultiChipMode::Pp) ? "PP"
                               : (multi_mode == MultiChipMode::Tp) ? "TP"
                                                                   : "AUTO";
            desc_str += std::to_string(multi_sub_devs.size()) + "x" +
                        std::to_string(topo.num_cores) + "-Core NPU [Multi-Chip " + mlabel + ", devs ";
            for (size_t i = 0; i < multi_dev_ids.size(); ++i) {
                if (i > 0) desc_str += ",";
                desc_str += std::to_string(multi_dev_ids[i]);
            }
            desc_str += "]";
        } else {
            desc_str += std::to_string(topo.num_cores) + "-Core NPU";
            if (topo.explicit_binding) {
                desc_str += " " + topo.to_string();
            }
            if (mode == DeviceMode::PcieEp) {
                desc_str += " [PCIe EP, dev " + std::to_string(dev_id) + "]";
            } else if (mode == DeviceMode::Soc) {
                desc_str += " [SoC, dev " + std::to_string(dev_id) + "]";
            }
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

bool DeviceContext::query_memory(size_t& free_bytes, size_t& total_bytes) {
    if (is_multi_virtual && !multi_sub_devs.empty()) {
        size_t sum_free = 0;
        size_t sum_total = 0;
        for (const auto& sub : multi_sub_devs) {
            size_t sf = 0, st = 0;
            if (!sub->query_memory(sf, st)) return false;
            sum_free += sf;
            sum_total += st;
        }
        free_bytes = sum_free;
        total_bytes = sum_total;
        return true;
    }
#ifdef CV84X6_ENABLE_BMLIB
    std::lock_guard<std::mutex> lk(mu);
    if (rt) {
        return rt->query_ion_memory(free_bytes, total_bytes);
    }
    return query_device_ion_memory(dev_id, free_bytes, total_bytes);
#else
    total_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    free_bytes = total_bytes;
    return true;
#endif
}

#ifdef CV84X6_ENABLE_BMLIB
MultiDeviceGroup* DeviceContext::ensure_multi_group() {
    if (!is_multi_virtual || multi_sub_devs.empty()) return nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (!multi_group && !rt_init_failed) {
        try {
            std::vector<BareRuntime*> rts;
            rts.reserve(multi_sub_devs.size());
            for (auto& sub : multi_sub_devs) {
                BareRuntime* srt = sub->ensure_runtime();
                if (!srt) {
                    rt_init_failed = true;
                    return nullptr;
                }
                rts.push_back(srt);
            }
            multi_group = std::make_unique<MultiDeviceGroup>(std::move(rts), force_host_xfer_env());
        } catch (const std::exception& e) {
            rt_init_failed = true;
            std::fprintf(stderr, "[cv84x6-ggml] MultiDeviceGroup init failed: %s\n", e.what());
        }
    }
    return multi_group.get();
}

BareRuntime* DeviceContext::ensure_runtime() {
    if (is_multi_virtual && !multi_sub_devs.empty()) {
        if (!ensure_multi_group()) return nullptr;
        return multi_sub_devs[0]->ensure_runtime();
    }
    std::lock_guard<std::mutex> lk(mu);
    if (!rt && !rt_init_failed) {
        const CoreTopology t = resolve_topology_locked();
        try {
            auto candidate = std::make_unique<BareRuntime>(
                dev_id, "/opt/sophon/libsophon-current/lib/tpu_module/libfirmware_core.so", t);
            mode = candidate->device_mode();
            domain_bdf = candidate->domain_bdf();
            if (env_flag("CV84X6_GGML_DEBUG")) {
                std::fprintf(stderr,
                             "[cv84x6-ggml] initialized BareRuntime dev=%d mode=%s mmap=%d "
                             "cores=[%s] (start=%u count=%u hw_base_msg_id=%u) heaps=%u heap_mask=0x%x\n",
                             dev_id,
                             mode == DeviceMode::PcieEp ? "PCIe EP" : "SoC",
                             candidate->supports_mmap() ? 1 : 0,
                             t.to_string().c_str(), t.core_start, t.num_cores, t.hw_base_msg_id(),
                             candidate->total_ion_heaps(), candidate->ion_heap_mask());
                std::vector<IonHeapStat> heaps;
                if (candidate->query_ion_heaps(heaps)) {
                    for (const auto& hp : heaps) {
                        std::fprintf(stderr,
                                     "[cv84x6-ggml]   ION heap %u: avail=%.1f MiB / total=%.1f MiB "
                                     "avail_bytes=%llu total_bytes=%llu\n",
                                     hp.heap_id,
                                     static_cast<double>(hp.avail_bytes) / (1024.0 * 1024.0),
                                     static_cast<double>(hp.total_bytes) / (1024.0 * 1024.0),
                                     static_cast<unsigned long long>(hp.avail_bytes),
                                     static_cast<unsigned long long>(hp.total_bytes));
                    }
                }
            }
            // Optional NaN poison stress test before any model allocation (covers all enabled heaps)
            int poison_mib = env_int("CV84X6_POISON_ION_MIB", 0);
            if (poison_mib > 0 && !poison_done) {
                size_t total_bytes = static_cast<size_t>(poison_mib) * 1024ULL * 1024ULL;
                size_t chunk = 64ULL * 1024ULL * 1024ULL;
                std::vector<uint32_t> pattern(chunk / 4u, 0x7FFF7FFFu);
                std::vector<IonHeapStat> heaps;
                if (!candidate->query_ion_heaps(heaps) || heaps.empty()) {
                    heaps.push_back(IonHeapStat{0u, total_bytes, total_bytes});
                }
                for (const auto& hp : heaps) {
                    const uint32_t hmask = 1u << hp.heap_id;
                    const size_t target = std::min(total_bytes, hp.avail_bytes > chunk ? hp.avail_bytes - chunk : 0u);
                    if (target == 0u) continue;
                    std::vector<IonBuffer> slabs;
                    size_t rem = target;
                    while (rem > 0) {
                        size_t cur = std::min(rem, chunk);
                        IonBuffer slab = candidate->alloc_ion_with_mask(cur, hmask);
                        slab.upload(pattern.data(), cur, 0);
                        slabs.push_back(std::move(slab));
                        rem -= cur;
                    }
                    slabs.clear(); // Immediately release poisoned ION back to pool
                    if (env_flag("CV84X6_GGML_DEBUG")) {
                        std::fprintf(stderr,
                                     "[cv84x6-ggml] poisoned and released %.1f MiB ION on dev=%d heap=%u "
                                     "with 0x7FFF7FFF poison_bytes=%llu avail_bytes=%llu\n",
                                     static_cast<double>(target) / (1024.0 * 1024.0), dev_id, hp.heap_id,
                                     static_cast<unsigned long long>(target),
                                     static_cast<unsigned long long>(hp.avail_bytes));
                    }
                }
                poison_done = true;
            }
            rt = std::move(candidate);
        } catch (const std::exception& e) {
            rt_init_failed = true;
            std::fprintf(stderr, "[cv84x6-ggml] BareRuntime init failed on dev=%d: %s\n",
                         dev_id, e.what());
        }
    }
    return rt.get();
}
#endif

} // namespace cv84x6::backend
