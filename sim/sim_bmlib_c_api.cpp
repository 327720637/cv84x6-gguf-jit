// Drop-in Virtual libbmlib.so.0 C ABI Interception Layer (libcv84x6_sim_bmlib.so)
// Exports all 25 libbmlib symbols + tpuRtSetupTopology + tpuRtGetTopologyV2.
// SPDX-License-Identifier: Apache-2.0

#include "bmlib_runtime.h"

#include "cuda/sim_cuda_backend.hpp"
#include "sim_executor.hpp"
#include "sim_isa_decode.hpp"
#include "sim_memory.hpp"
#include "sim_profile.hpp"
#include "sim_timing.hpp"
#include "sim_topology.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <thread>
#include <vector>

#define SIM_EXPORT __attribute__((visibility("default")))

namespace {

using namespace cv84x6;
using namespace cv84x6::sim;

// Internal layout stored inside bm_device_mem_u64_t (32 bytes = uint64_t opaque[4])
struct SimMemU64Layout {
    uint64_t dev_addr;
    uint64_t size;
    uint32_t heap_id;
    uint32_t dev_id;
    uint64_t allocation_id;
};
static_assert(sizeof(SimMemU64Layout) <= sizeof(bm_device_mem_u64_t), "SimMemU64Layout overflow");

// Internal layout stored inside bm_device_mem_t (24 bytes = uint64_t opaque[3])
struct SimMem32Layout {
    uint64_t dev_addr;
    uint32_t size;
    uint32_t magic;
    uint64_t reserved;
};
static_assert(sizeof(SimMem32Layout) <= sizeof(bm_device_mem_t), "SimMem32Layout overflow");

struct VirtualHandle {
    int dev_id = 0;
    std::unordered_set<tpu_kernel_module_t> modules;
    std::atomic<uint32_t> core_mask{0xf};
    // Guarded by queue_mu. A sync on another handle must not consume this error.
    uint64_t failed_at = 0;
    std::string last_error;
};

struct SimLaunchJob {
    MultiFullnetRequest req;
    std::shared_ptr<VirtualHandle> owner;
};

struct VirtualChipState {
    int dev_id = 0;
    VirtualDeviceSpec spec;
    std::unique_ptr<VirtualIonPool> ion;
    SimStreamCache stream_cache;

    // Execution borrows raw ION slices. Never hold this lock while waiting for a peer.
    std::mutex memory_mu;
    std::mutex queue_mu;
    std::condition_variable queue_cv;
    std::condition_variable done_cv;
    std::deque<SimLaunchJob> queue;
    std::vector<uint64_t> deferred_frees;
    bool busy = false;
    bool stop = false;
    uint64_t submitted = 0;
    uint64_t completed = 0;
    std::thread worker;
};

struct ScclRendezvousSlot {
    // A waiter owns its result until it consumes it, even if another group
    // finishes many rounds while this worker is descheduled.
    struct Epoch {
        explicit Epoch(uint32_t count) : dev_ids(count, -1), reqs(count) {}
        std::vector<int> dev_ids;
        std::vector<MultiFullnetRequest> reqs;
        uint32_t arrived = 0;
        bool done = false;
        std::string error;
    };
    std::mutex mu;
    std::condition_variable cv;
    bool stopping = false;
    std::shared_ptr<Epoch> current;

    void finish(std::string error) {
        if (!current) return;
        current->error = std::move(error);
        current->done = true;
        current.reset();
        cv.notify_all();
    }
};

struct SimGlobalRuntime {
    std::mutex reset_mu;
    std::shared_mutex init_mu;
    // The C ABI treats handles and modules as opaque. Never dereference a
    // client token, or reuse an allocator address after release or reset.
    uintptr_t next_token = 1;
    std::mutex handles_mu;
    std::unordered_map<bm_handle_t, std::shared_ptr<VirtualHandle>> handles;
    bool initialized = false;
    bool init_failed = false;
    std::string init_error;

    SimHwProfile profile;
    SimTopologyConfig topo;
    SimExecMode exec_mode = SimExecMode::FullCuda;
    SimCudaMode cuda_mode = SimCudaMode::Auto;
    SimCudaMemMode cuda_mem_mode = SimCudaMemMode::Auto;
    bool poison_enabled = false;

    VirtualC2cIniDir c2c_ini;
    std::unique_ptr<SimCudaBackend> cuda;
    std::unique_ptr<SimTimingEngine> timing;
    std::unique_ptr<SimIsaExecutor> executor;
    std::vector<std::unique_ptr<VirtualChipState>> chips;
    // Independent contiguous chip maps (e.g. two pairs on a quad topology)
    // must never supply ranks to one another.
    std::array<ScclRendezvousSlot, 4> sccl_barriers;

    SimGlobalRuntime() {
        ensure_initialized_locked();
    }

    void emit_exit_report() {
        if (!initialized || !timing) return;
        update_timing_meta();
        const char* h0_env = std::getenv("CV84X6_SIM_HEAP0_MIB");
        const char* h1_env = std::getenv("CV84X6_SIM_HEAP1_MIB");
        const char* mem_stats_env = std::getenv("CV84X6_SIM_MEM_STATS");
        const bool want_mem_stats = (h0_env && h0_env[0] != '\0') ||
                                    (h1_env && h1_env[0] != '\0') ||
                                    (mem_stats_env && mem_stats_env[0] != '\0' && std::strcmp(mem_stats_env, "0") != 0);
        if (want_mem_stats) {
            for (const auto& ch : chips) {
                if (!ch || !ch->ion) continue;
                const uint32_t nh = ch->ion->total_heaps();
                for (uint32_t hid = 0; hid < nh; ++hid) {
                    uint64_t total = 0, avail = 0, used = 0, start = 0;
                    if (ch->ion->query_heap_stat(hid, total, avail, used, start)) {
                        const uint64_t peak = ch->ion->heap_peak_bytes(hid);
                        std::fprintf(stderr,
                                     "[cv84x6-sim] dev %d ION heap %u peak=%.2f MiB / total=%.2f MiB\n",
                                     ch->dev_id, hid,
                                     static_cast<double>(peak) / (1024.0 * 1024.0),
                                     static_cast<double>(total) / (1024.0 * 1024.0));
                    }
                }
            }
        }
        const char* rep_json = std::getenv("CV84X6_SIM_REPORT_JSON");
        const char* rep_flag = std::getenv("CV84X6_SIM_REPORT");
        const bool want_json = (rep_json && rep_json[0] != '\0');
        const bool want_text = (rep_flag && rep_flag[0] != '\0' && std::strcmp(rep_flag, "0") != 0);
        if (!want_json && !want_text) return;

        const SimTimingSummary s = timing->summarize();
        if (want_json) {
            std::ofstream ofs(rep_json);
            if (ofs.is_open()) {
                ofs << SimTimingEngine::to_json(s);
            }
        }
        if (want_text) {
            const std::string lang = (std::strcmp(rep_flag, "en") == 0 || std::strcmp(rep_flag, "EN") == 0)
                                         ? "en"
                                         : "zh";
            std::fputs(SimTimingEngine::format_report(s, lang).c_str(), stderr);
        }
    }

    void update_timing_meta() {
        if (!timing) return;
        uint64_t peak_ion = 0;
        for (const auto& ch : chips) {
            if (ch && ch->ion) peak_ion += ch->ion->total_peak_bytes();
        }
        CudaBackendStats cst = cuda ? cuda->stats() : CudaBackendStats{};
        const char* mm_str = "cpu_fallback";
        if (cst.active) {
            mm_str = (cst.active_mem_mode == SimCudaMemMode::Resident)
                         ? "vram_resident"
                         : "pinned_host_tile_streaming";
        }
        timing->set_runtime_meta(exec_mode, cst.active, cst.gpu_name, mm_str,
                                 cst.kernels_launched, cst.total_kernel_ms, peak_ion);
    }

    void shutdown_locked(bool exiting) {
        for (auto& ch : chips) {
            if (!ch) continue;
            {
                std::lock_guard<std::mutex> lk(ch->queue_mu);
                ch->stop = true;
            }
            ch->queue_cv.notify_all();
            if (ch->worker.joinable()) ch->worker.join();
        }
        if (exiting) {
            try { emit_exit_report(); } // Include the final queued launch.
            catch (const std::exception& e) { std::fprintf(stderr, "[cv84x6-sim] %s\n", e.what()); }
        }
        chips.clear();
        executor.reset();
        timing.reset();
        if (cuda) {
            cuda->shutdown();
            cuda.reset();
        }
        c2c_ini.cleanup();
        initialized = false;
        init_failed = false;
        init_error.clear();
    }

    void worker_loop(VirtualChipState* ch) {
        for (;;) {
            SimLaunchJob job;
            {
                std::unique_lock<std::mutex> lk(ch->queue_mu);
                ch->queue_cv.wait(lk, [&]() { return ch->stop || !ch->queue.empty(); });
                if (ch->stop && ch->queue.empty()) return;
                job = std::move(ch->queue.front());
                ch->queue.pop_front();
                ch->busy = true;
            }

            std::string job_err;
            const bool is_sccl_cdma = job.req.sccl.enabled() && job.req.cdma_cmd_nums[0] > 0u;
            const auto map_start = job.req.sccl.chip_map_start;
            try {
                if (is_sccl_cdma) {
                    execute_sccl_job(ch->dev_id, job.req, job_err);
                } else {
                    std::lock_guard<std::mutex> memory(ch->memory_mu);
                    SimExecResult r = executor->execute_single_chip(ch->dev_id, *ch->ion, ch->stream_cache, job.req);
                    if (!r.ok) job_err = std::move(r.error);
                }
            } catch (const std::exception& e) {
                job_err = e.what();
                if (is_sccl_cdma) {
                    auto& slot = sccl_barriers[map_start];
                    std::lock_guard<std::mutex> lk(slot.mu);
                    slot.finish(job_err);
                }
            }

            {
                std::lock_guard<std::mutex> lk(ch->queue_mu);
                ++ch->completed;
                if (!job_err.empty() && job.owner->last_error.empty()) {
                    job.owner->failed_at = ch->completed;
                    job.owner->last_error = std::move(job_err);
                }
                ch->busy = false;
                if (ch->queue.empty()) {
                    if (!ch->deferred_frees.empty()) {
                        std::lock_guard<std::mutex> memory(ch->memory_mu);
                        for (auto addr : ch->deferred_frees) ch->ion->free(addr);
                        ch->deferred_frees.clear();
                    }
                }
                ch->done_cv.notify_all();
            }
        }
    }

    void execute_sccl_job(int dev_id, MultiFullnetRequest& req, std::string& out_err) {
        const auto& sccl = req.sccl;
        const uint32_t count = sccl.chip_num;
        const uint32_t rank = sccl.rank;
        auto& slot = sccl_barriers[sccl.chip_map_start];
        std::unique_lock<std::mutex> lk(slot.mu);
        if (slot.stopping) {
            out_err = "SCCL runtime stopping";
            return;
        }
        if (!slot.current) slot.current = std::make_shared<ScclRendezvousSlot::Epoch>(count);
        const auto epoch = slot.current;
        if (epoch->reqs.size() != count || epoch->dev_ids[rank] != -1) {
            out_err = "Inconsistent SCCL group or duplicate rank";
            slot.finish(out_err);
            return;
        }
        epoch->dev_ids[rank] = dev_id;
        epoch->reqs[rank] = std::move(req);
        if (++epoch->arrived == count) {
            std::vector<VirtualIonPool*> ions(count);
            std::vector<SimStreamCache*> caches(count);
            std::array<std::unique_lock<std::mutex>, kCoreNum> memory;
            for (uint32_t r = 0; r < count; ++r) {
                auto& chip = *chips[epoch->dev_ids[r]];
                memory[r] = std::unique_lock<std::mutex>(chip.memory_mu);
                ions[r] = chip.ion.get();
                caches[r] = &chip.stream_cache;
            }
            auto result = executor->execute_multi_chip_sccl(epoch->dev_ids, ions, caches, epoch->reqs);
            slot.finish(std::move(result.error));
        } else if (!slot.cv.wait_for(lk, std::chrono::seconds(180), [&] { return epoch->done; })) {
            slot.finish("SCCL rendezvous timed out waiting for peer rank");
        }
        out_err = epoch->error;
    }

    bool ensure_initialized_locked() {
        if (initialized) return !init_failed;
        initialized = true;
        init_failed = false;
        init_error.clear();

        try {
            topo = build_topology_from_env();
            profile = load_default_profile(topo.kind, topo.dual_all_ep);

            const char* em = std::getenv("CV84X6_SIM_EXEC_MODE");
            if (!em || em[0] == '\0') em = std::getenv("CV84X6_SIM_MODE");
            exec_mode = (em && em[0] != '\0') ? parse_exec_mode(em) : SimExecMode::FullCuda;

            const char* cm = std::getenv("CV84X6_SIM_CUDA");
            cuda_mode = (cm && cm[0] != '\0') ? parse_cuda_mode(cm) : SimCudaMode::Auto;
            if (exec_mode == SimExecMode::FullCpu || exec_mode == SimExecMode::TimingOnly) {
                if (!cm || cm[0] == '\0') cuda_mode = SimCudaMode::ForceOff;
            }

            const char* mm = std::getenv("CV84X6_SIM_CUDA_MEM_MODE");
            cuda_mem_mode = (mm && mm[0] != '\0') ? parse_cuda_mem_mode(mm) : SimCudaMemMode::Auto;

            const char* penv = std::getenv("CV84X6_SIM_POISON");
            poison_enabled = (penv && penv[0] != '\0' && std::strcmp(penv, "0") != 0);

            // Auto-generate virtual C2C INI directory when topology has C2C links.
            if (topo.any_c2c_enabled() && !c2c_ini.setup(topo)) {
                throw std::runtime_error("Could not prepare C2C topology files");
            }

            // Compute aggregate virtual ION footprint to guide VRAM Resident vs Streaming selection.
            uint64_t total_virtual_ion = 0;
            for (const auto& d : topo.devices) {
                for (const auto& h : d.heaps) total_virtual_ion += h.total_bytes;
            }

            cuda = std::make_unique<SimCudaBackend>();
            std::string cerr;
            if (!cuda->init(cuda_mode, cuda_mem_mode, total_virtual_ion, &cerr)) {
                init_failed = true;
                init_error = "CV84X6_SIM_CUDA=1 forced CUDA init failed: " + cerr;
                std::fprintf(stderr, "[cv84x6-sim] FATAL: %s\n", init_error.c_str());
                return false;
            }

            timing = std::make_unique<SimTimingEngine>(profile, topo);
            executor = std::make_unique<SimIsaExecutor>(exec_mode, poison_enabled, cuda.get(), timing.get());

            chips.clear();
            chips.reserve(topo.devices.size());
            for (const auto& dspec : topo.devices) {
                auto ch = std::make_unique<VirtualChipState>();
                ch->dev_id = dspec.dev_id;
                ch->spec = dspec;
                ch->ion = std::make_unique<VirtualIonPool>(dspec, poison_enabled);
                VirtualChipState* raw_ch = ch.get();
                ch->worker = std::thread([this, raw_ch]() { worker_loop(raw_ch); });
                chips.push_back(std::move(ch));
            }
            return true;
        } catch (const std::exception& e) {
            init_failed = true;
            init_error = e.what();
            std::fprintf(stderr, "[cv84x6-sim] FATAL init error: %s\n", init_error.c_str());
            return false;
        }
    }

    bool reset_from_env(bool exiting = false) {
        std::lock_guard<std::mutex> serial(reset_mu);
        // Wake partial groups before waiting for readers: a reader may be
        // synchronizing that very group. No worker acquires init_mu.
        for (auto& sccl_barrier : sccl_barriers) {
            std::lock_guard<std::mutex> lk(sccl_barrier.mu);
            sccl_barrier.stopping = true;
            sccl_barrier.finish("SCCL runtime stopping");
        }
        std::unique_lock<std::shared_mutex> lk(init_mu);
        shutdown_locked(exiting);
        {
            std::lock_guard<std::mutex> handles_lk(handles_mu);
            handles.clear();
        }
        if (exiting) {
            initialized = init_failed = true; // Reject late calls from plugin destructors.
            return true;
        }
        for (auto& slot : sccl_barriers) slot.stopping = false;
        return ensure_initialized_locked();
    }
};

SimGlobalRuntime& sim_rt() {
    // The registry must still reject calls after the simulator's exit hook:
    // the order of plugin/device static destructors varies with dlopen order.
    static auto* const rt = new SimGlobalRuntime;
    static struct Shutdown {
        ~Shutdown() { rt->reset_from_env(true); }
    } shutdown;
    return *rt;
}

// Keep the runtime and the handle alive across each entire ABI call.
struct ChipAccess {
    std::shared_lock<std::shared_mutex> lease;
    std::shared_ptr<VirtualHandle> handle;
    VirtualChipState* chip = nullptr;

    explicit ChipAccess(bm_handle_t h) : lease(sim_rt().init_mu) {
        auto& rt = sim_rt();
        std::lock_guard<std::mutex> lk(rt.handles_mu);
        auto it = rt.handles.find(h);
        if (it == rt.handles.end() || rt.init_failed) return;
        handle = it->second;
        chip = rt.chips[handle->dev_id].get();
    }

    explicit operator bool() const { return chip != nullptr; }
    VirtualChipState* operator->() const { return chip; }
    VirtualChipState& operator*() const { return *chip; }
};

SimMemU64Layout unpack_u64(bm_device_mem_u64_t m) {
    SimMemU64Layout l{};
    std::memcpy(&l, &m, sizeof(l));
    return l;
}

// Caller holds memory_mu through the transfer. A numeric address alone
// cannot distinguish another device or a reallocated block on this device.
bool valid_range(const VirtualChipState& ch, const SimMemU64Layout& mem,
                 uint64_t offset = 0, uint64_t size = 0) {
    return mem.dev_id == static_cast<uint32_t>(ch.dev_id) &&
           offset <= mem.size && size <= mem.size - offset &&
           offset <= UINT64_MAX - mem.dev_addr &&
           ch.ion->owns(mem.dev_addr, mem.allocation_id, mem.size);
}

bm_device_mem_u64_t pack_u64(const SimMemU64Layout& l) {
    bm_device_mem_u64_t m{};
    std::memcpy(&m, &l, sizeof(l));
    return m;
}

} // namespace

// ============================================================================
// Exact 25 libbmlib.so.0 C ABI Symbols + 2 tpuRt Topology Symbols
// ============================================================================

extern "C" {

SIM_EXPORT bm_status_t bm_dev_getcount(int* count) {
    auto& rt = sim_rt();
    std::shared_lock<std::shared_mutex> lk(rt.init_mu);
    if (!count) return BM_ERR_FAILURE;
    if (rt.init_failed) {
        *count = 0;
        return BM_ERR_FAILURE;
    }
    *count = static_cast<int>(rt.chips.size());
    return BM_SUCCESS;
}

SIM_EXPORT bm_status_t bm_dev_request(bm_handle_t* handle, int devid) try {
    if (!handle) return BM_ERR_FAILURE;
    *handle = nullptr;
    auto& rt = sim_rt();
    std::shared_lock<std::shared_mutex> lk(rt.init_mu);
    if (rt.init_failed) return BM_ERR_FAILURE;
    if (devid < 0 || static_cast<size_t>(devid) >= rt.chips.size()) {
        return BM_ERR_FAILURE;
    }
    auto vh = std::make_shared<VirtualHandle>();
    vh->dev_id = devid;
    std::lock_guard<std::mutex> handles(rt.handles_mu);
    if (!rt.next_token) return BM_ERR_FAILURE;
    auto key = reinterpret_cast<bm_handle_t>(rt.next_token++);
    rt.handles.emplace(key, std::move(vh));
    *handle = key;
    return BM_SUCCESS;
} catch (const std::bad_alloc&) {
    return BM_ERR_FAILURE;
}

SIM_EXPORT void bm_dev_free(bm_handle_t handle) {
    if (!handle) return;
    auto& rt = sim_rt();
    std::lock_guard<std::mutex> lk(rt.handles_mu);
    rt.handles.erase(handle);
}

SIM_EXPORT bm_status_t bm_get_misc_info(bm_handle_t handle, struct bm_misc_info* pmisc_info) {
    ChipAccess ch(handle);
    if (!ch || !pmisc_info) return BM_ERR_FAILURE;
    std::memset(pmisc_info, 0, sizeof(*pmisc_info));
    pmisc_info->pcie_soc_mode = ch->spec.is_soc ? 1 : 0;
    pmisc_info->chipid = ch->spec.chip_id;
    pmisc_info->tpu_core_num = static_cast<int>(ch->spec.core_count);
    pmisc_info->domain_bdf = ch->spec.domain_bdf;
    pmisc_info->driver_version = 0x020400u;
    pmisc_info->a53_enable = ch->spec.is_soc ? 1 : 0;
    if (!ch->spec.heaps.empty()) {
        pmisc_info->ddr0a_size = static_cast<long long>(ch->spec.heaps[0].total_bytes);
    }
    if (ch->spec.heaps.size() > 1u) {
        pmisc_info->ddr1_size = static_cast<long long>(ch->spec.heaps[1].total_bytes);
    }
    return BM_SUCCESS;
}

SIM_EXPORT bm_status_t bm_malloc_device_byte_u64(
    bm_handle_t handle, bm_device_mem_u64_t* pmem, unsigned long long size) {
    return bm_malloc_device_byte_heap_mask_u64(handle, pmem, 0, size);
}

SIM_EXPORT bm_status_t bm_malloc_device_byte_heap_mask_u64(
    bm_handle_t handle, bm_device_mem_u64_t* pmem, int heap_id_mask, unsigned long long size) try {
    ChipAccess ch(handle);
    if (!ch || !pmem || size == 0ULL) return BM_ERR_FAILURE;
    uint64_t phys = 0;
    uint32_t hid = 0;
    SimMemU64Layout layout{};
    if (!ch->ion->alloc(size, static_cast<uint32_t>(heap_id_mask), phys, hid, &layout.allocation_id)) {
        return BM_ERR_FAILURE;
    }
    layout.dev_addr = phys;
    layout.size = static_cast<uint64_t>(size);
    layout.heap_id = hid;
    layout.dev_id = static_cast<uint32_t>(ch->dev_id);
    *pmem = pack_u64(layout);
    return BM_SUCCESS;
} catch (const std::bad_alloc&) {
    return BM_ERR_FAILURE;
}

SIM_EXPORT void bm_free_device_u64(bm_handle_t handle, bm_device_mem_u64_t mem) try {
    ChipAccess ch(handle);
    if (!ch) return;
    const auto layout = unpack_u64(mem);
    std::lock_guard<std::mutex> queue(ch->queue_mu);
    std::lock_guard<std::mutex> memory(ch->memory_mu);
    if (!valid_range(*ch, layout)) return;
    if (ch->busy || !ch->queue.empty()) {
        ch->deferred_frees.push_back(layout.dev_addr);
        ch->ion->retire(layout.dev_addr);
    } else {
        ch->ion->free(layout.dev_addr);
    }
} catch (const std::bad_alloc&) {
    std::fputs("[cv84x6-sim] ION free failed\n", stderr);
}

SIM_EXPORT bm_status_t bm_memcpy_s2d_partial_offset_u64(
    bm_handle_t handle, bm_device_mem_u64_t dst, void* src,
    unsigned long long size, unsigned long long offset) try {
    ChipAccess ch(handle);
    if (!ch || (!src && size > 0ULL)) return BM_ERR_FAILURE;
    const auto layout = unpack_u64(dst);
    std::lock_guard<std::mutex> memory(ch->memory_mu);
    if (!valid_range(*ch, layout, offset, size)) return BM_ERR_FAILURE;
    bool repeated = false;
    uint64_t alloc_id = 0;
    const bool ok = ch->ion->write(layout.dev_addr + offset, src, size, &repeated, &alloc_id);
    if (ok) {
        auto& rt = sim_rt();
        if (rt.timing) rt.timing->observe_host_transfer(ch->dev_id, SimHostXferKind::S2D, size, repeated, alloc_id);
    }
    return ok ? BM_SUCCESS : BM_ERR_FAILURE;
} catch (const std::bad_alloc&) {
    return BM_ERR_FAILURE;
}

SIM_EXPORT bm_status_t bm_memcpy_d2s_partial_offset_u64(
    bm_handle_t handle, void* dst, bm_device_mem_u64_t src,
    unsigned long long size, unsigned long long offset) try {
    ChipAccess ch(handle);
    if (!ch || (!dst && size > 0ULL)) return BM_ERR_FAILURE;
    const auto layout = unpack_u64(src);
    std::lock_guard<std::mutex> memory(ch->memory_mu);
    if (!valid_range(*ch, layout, offset, size)) return BM_ERR_FAILURE;
    bool repeated = false;
    const bool ok = ch->ion->read(layout.dev_addr + offset, dst, size, &repeated);
    if (ok) {
        auto& rt = sim_rt();
        if (rt.timing) rt.timing->observe_host_transfer(ch->dev_id, SimHostXferKind::D2S, size, repeated);
    }
    return ok ? BM_SUCCESS : BM_ERR_FAILURE;
} catch (const std::bad_alloc&) {
    return BM_ERR_FAILURE;
}

SIM_EXPORT bm_status_t bm_memcpy_d2d_byte_u64(
    bm_handle_t handle, bm_device_mem_u64_t dst, unsigned long long dst_offset,
    bm_device_mem_u64_t src, unsigned long long src_offset, unsigned long long size) try {
    ChipAccess ch(handle);
    if (!ch) return BM_ERR_FAILURE;
    const auto dl = unpack_u64(dst);
    const auto sl = unpack_u64(src);
    std::lock_guard<std::mutex> memory(ch->memory_mu);
    if (!valid_range(*ch, dl, dst_offset, size) || !valid_range(*ch, sl, src_offset, size)) {
        return BM_ERR_FAILURE;
    }
    const bool ok = ch->ion->copy_d2d(dl.dev_addr + dst_offset, sl.dev_addr + src_offset, size);
    if (ok) {
        auto& rt = sim_rt();
        if (rt.timing) rt.timing->observe_device_d2d(ch->dev_id, size);
    }
    return ok ? BM_SUCCESS : BM_ERR_FAILURE;
} catch (const std::bad_alloc&) {
    return BM_ERR_FAILURE;
}

SIM_EXPORT bm_status_t bm_memset_device(bm_handle_t handle, int value, bm_device_mem_t mem) {
    ChipAccess ch(handle);
    if (!ch) return BM_ERR_FAILURE;
    SimMem32Layout l{};
    std::memcpy(&l, &mem, sizeof(l));
    std::lock_guard<std::mutex> memory(ch->memory_mu);
    if (l.magic != 0x53494D33u) return BM_ERR_FAILURE;
    return ch->ion->memset_dev(l.dev_addr, value, l.size) ? BM_SUCCESS : BM_ERR_FAILURE;
}

SIM_EXPORT bm_status_t bm_mem_mmap_device_mem_u64(
    bm_handle_t handle, bm_device_mem_u64_t* dmem, unsigned long long* vmem) try {
    ChipAccess ch(handle);
    if (!ch || !dmem || !vmem) return BM_ERR_FAILURE;
    const auto l = unpack_u64(*dmem);
    std::lock_guard<std::mutex> memory(ch->memory_mu);
    if (!valid_range(*ch, l)) return BM_ERR_FAILURE;
    uint64_t va = 0;
    if (!ch->ion->mmap_addr(l.dev_addr, va)) {
        *vmem = 0;
        return BM_ERR_FAILURE;
    }
    *vmem = static_cast<unsigned long long>(va);
    return BM_SUCCESS;
} catch (const std::bad_alloc&) {
    return BM_ERR_FAILURE;
}

SIM_EXPORT bm_status_t bm_mem_unmap_device_mem_u64(
    bm_handle_t handle, void* vmem, unsigned long long size) {
    ChipAccess ch(handle);
    if (!ch) return BM_ERR_FAILURE;
    return ch->ion->unmap_vaddr(vmem, size) ? BM_SUCCESS : BM_ERR_FAILURE;
}

SIM_EXPORT bm_status_t bm_mem_flush_partial_device_mem_u64(
    bm_handle_t handle, bm_device_mem_u64_t* dmem,
    unsigned long long offset, unsigned long long size) try {
    ChipAccess ch(handle);
    if (!ch || !dmem) return BM_ERR_FAILURE;
    const auto l = unpack_u64(*dmem);
    std::lock_guard<std::mutex> memory(ch->memory_mu);
    if (!valid_range(*ch, l, offset, size)) return BM_ERR_FAILURE;
    bool repeated = false;
    uint64_t alloc_id = 0;
    const bool ok = ch->ion->flush_range(l.dev_addr, offset, size, &repeated, &alloc_id);
    if (ok) {
        auto& rt = sim_rt();
        if (rt.timing) rt.timing->observe_host_transfer(ch->dev_id, SimHostXferKind::Flush, size, repeated, alloc_id);
    }
    return ok ? BM_SUCCESS : BM_ERR_FAILURE;
} catch (const std::bad_alloc&) {
    return BM_ERR_FAILURE;
}

SIM_EXPORT bm_status_t bm_mem_invalidate_partial_device_mem_u64(
    bm_handle_t handle, bm_device_mem_u64_t* dmem,
    unsigned long long offset, unsigned long long size) try {
    ChipAccess ch(handle);
    if (!ch || !dmem) return BM_ERR_FAILURE;
    const auto l = unpack_u64(*dmem);
    std::lock_guard<std::mutex> memory(ch->memory_mu);
    if (!valid_range(*ch, l, offset, size)) return BM_ERR_FAILURE;
    bool repeated = false;
    const bool ok = ch->ion->invalidate_range(l.dev_addr, offset, size, &repeated);
    if (ok) {
        auto& rt = sim_rt();
        if (rt.timing) rt.timing->observe_host_transfer(ch->dev_id, SimHostXferKind::Invalidate, size, repeated);
    }
    return ok ? BM_SUCCESS : BM_ERR_FAILURE;
} catch (const std::bad_alloc&) {
    return BM_ERR_FAILURE;
}

SIM_EXPORT bm_device_mem_t bm_mem_from_device(unsigned long long device_addr, unsigned int len) {
    SimMem32Layout l{};
    l.dev_addr = static_cast<uint64_t>(device_addr);
    l.size = len;
    l.magic = 0x53494D33u;
    bm_device_mem_t out{};
    std::memcpy(&out, &l, sizeof(l));
    return out;
}

SIM_EXPORT unsigned long long bm_mem_get_device_addr_u64(bm_device_mem_u64_t mem) {
    const auto l = unpack_u64(mem);
    return static_cast<unsigned long long>(l.dev_addr);
}

SIM_EXPORT bm_status_t bm_get_gmem_total_heap_num(bm_handle_t handle, unsigned int* heap_num) {
    ChipAccess ch(handle);
    if (!ch || !heap_num) return BM_ERR_FAILURE;
    *heap_num = ch->ion->total_heaps();
    return BM_SUCCESS;
}

SIM_EXPORT bm_status_t bm_get_gmem_heap_stat_byte_by_id(
    bm_handle_t handle, bm_heap_stat_byte_t* pheap_byte, unsigned int heap_id) {
    ChipAccess ch(handle);
    if (!ch || !pheap_byte) return BM_ERR_FAILURE;
    uint64_t total = 0, avail = 0, used = 0, start = 0;
    if (!ch->ion->query_heap_stat(heap_id, total, avail, used, start)) {
        return BM_ERR_FAILURE;
    }
    std::memset(pheap_byte, 0, sizeof(*pheap_byte));
    pheap_byte->heap_meta = static_cast<uint64_t>(heap_id);
    pheap_byte->mem_total = total;
    pheap_byte->mem_avail = avail;
    pheap_byte->reserved[0] = used;
    pheap_byte->reserved[1] = start;
    return BM_SUCCESS;
}

SIM_EXPORT bm_status_t bm_set_core_affinity(bm_handle_t handle, int core_start, int core_num) {
    ChipAccess ch(handle);
    if (!ch) return BM_ERR_FAILURE;
    if (core_start < 0 || !CoreTopology::is_supported_width(static_cast<uint32_t>(core_num)) ||
        core_start > static_cast<int>(ch->spec.core_count) - core_num) {
        return BM_ERR_FAILURE;
    }
    ch.handle->core_mask = ((1u << core_num) - 1u) << core_start;
    return BM_SUCCESS;
}

SIM_EXPORT bm_status_t bm_thread_sync_from_core(bm_handle_t handle, int core_id) {
    ChipAccess ch(handle);
    if (!ch || core_id < 0 || core_id >= static_cast<int>(ch->spec.core_count) ||
        !(ch.handle->core_mask.load() & (1u << core_id))) return BM_ERR_FAILURE;
    std::unique_lock<std::mutex> lk(ch->queue_mu);
    // Snapshot the fence. Another producer can keep submitting after sync begins.
    const uint64_t target = ch->submitted;
    ch->done_cv.wait(lk, [&]() { return ch->completed >= target; });
    if (ch->completed == ch->submitted) sim_rt().timing->notify_device_sync(ch->dev_id);
    if (!ch.handle->last_error.empty() && ch.handle->failed_at <= target) {
        std::fprintf(stderr, "[cv84x6-sim] dev %d execution error: %s\n",
                     ch->dev_id, ch.handle->last_error.c_str());
        ch.handle->last_error.clear();
        return BM_ERR_FAILURE;
    }
    return BM_SUCCESS;
}

SIM_EXPORT tpu_kernel_module_t tpu_kernel_load_module_file_key(
    bm_handle_t handle, const char* filename, const char* key, size_t size) try {
    (void)filename;
    (void)key;
    (void)size;
    ChipAccess ch(handle);
    if (!ch) return nullptr;
    auto& rt = sim_rt();
    std::lock_guard<std::mutex> lk(rt.handles_mu);
    if (!rt.next_token) return nullptr;
    auto token = reinterpret_cast<tpu_kernel_module_t>(rt.next_token++);
    ch.handle->modules.insert(token);
    return token;
} catch (const std::bad_alloc&) {
    return nullptr;
}

SIM_EXPORT bm_status_t tpu_kernel_free_module(bm_handle_t handle, tpu_kernel_module_t module) {
    if (!module) return BM_SUCCESS;
    ChipAccess ch(handle);
    if (!ch) return BM_ERR_FAILURE;
    std::lock_guard<std::mutex> lk(sim_rt().handles_mu);
    return ch.handle->modules.erase(module) ? BM_SUCCESS : BM_ERR_FAILURE;
}

SIM_EXPORT tpu_kernel_function_t tpu_kernel_get_function(
    bm_handle_t handle, tpu_kernel_module_t module, const char* function) {
    ChipAccess ch(handle);
    if (!ch || !module || !function) return -1;
    std::lock_guard<std::mutex> lk(sim_rt().handles_mu);
    if (!ch.handle->modules.count(module)) return -1;
    if (std::strcmp(function, "sg_api_multi_fullnet") == 0) {
        return 1;
    }
    return -1;
}

SIM_EXPORT bm_status_t tpu_kernel_launch_from_multi_cores(
    bm_handle_t handle, tpu_kernel_function_t function, void* args, size_t size,
    int group_num, int block_num) try {
    ChipAccess ch(handle);
    if (!ch || function != 1 || group_num != 1 || !args || !size || block_num <= 0 ||
        block_num > __builtin_popcount(ch.handle->core_mask.load())) return BM_ERR_FAILURE;

    SimLaunchJob job;
    std::string derr;
    if (!deserialize_multi_fullnet_payload(args, size, static_cast<uint32_t>(block_num), job.req, &derr)) {
        std::fprintf(stderr, "[cv84x6-sim] payload deserialize failed: %s\n", derr.c_str());
        return BM_ERR_FAILURE;
    }

    const auto& group = job.req.sccl;
    const auto n = sim_rt().chips.size();
    if (group.enabled() && (group.chip_num > n || group.chip_map_start > n - group.chip_num ||
                            group.chip_map_start + group.rank != static_cast<uint32_t>(ch->dev_id))) {
        return BM_ERR_FAILURE;
    }
    {
        std::lock_guard<std::mutex> lk(ch->queue_mu);
        job.owner = ch.handle;
        ch->queue.push_back(std::move(job));
        ++ch->submitted;
        sim_rt().timing->notify_device_launch(ch->dev_id);
    }
    ch->queue_cv.notify_one();
    return BM_SUCCESS;
} catch (const std::bad_alloc&) {
    return BM_ERR_FAILURE;
}

// ============================================================================
// C2C / Multi-Chip Topology Probe Symbols (resolved via dlsym in src/runtime.cpp)
// ============================================================================

SIM_EXPORT int tpuRtSetupTopology() {
    auto& rt = sim_rt();
    std::shared_lock<std::shared_mutex> lk(rt.init_mu);
    if (rt.init_failed) return -1;
    return 0;
}

SIM_EXPORT int tpuRtGetTopologyV2(SimC2cPortInfoV2Abi** matrix_buf) {
    if (!matrix_buf) return -1;
    auto& rt = sim_rt();
    std::shared_lock<std::shared_mutex> lk(rt.init_mu);
    if (rt.init_failed) return -1;
    auto* dst = reinterpret_cast<SimC2cPortInfoV2Abi*>(matrix_buf);
    if (!rt.topo.c2c_matrix.empty()) {
        std::memcpy(dst, rt.topo.c2c_matrix.data(),
                    rt.topo.c2c_matrix.size() * sizeof(SimC2cPortInfoV2Abi));
    }
    return 0;
}

// ============================================================================
// Simulator Control & Telemetry C API (for tests & report tooling)
// ============================================================================

SIM_EXPORT int cv84x6_sim_reset_from_env() {
    return sim_rt().reset_from_env() ? 0 : -1;
}

SIM_EXPORT int cv84x6_sim_is_cuda_active() {
    auto& rt = sim_rt();
    std::shared_lock<std::shared_mutex> lk(rt.init_mu);
    return (rt.cuda && rt.cuda->is_active()) ? 1 : 0;
}

SIM_EXPORT size_t cv84x6_sim_get_report_json(char* buf, size_t cap) try {
    auto& rt = sim_rt();
    std::shared_lock<std::shared_mutex> lk(rt.init_mu);
    if (!rt.timing) return 0;
    rt.update_timing_meta();
    const std::string js = SimTimingEngine::to_json(rt.timing->summarize());
    if (buf && cap > 0) {
        const size_t n = std::min(cap - 1u, js.size());
        std::memcpy(buf, js.data(), n);
        buf[n] = '\0';
    }
    return js.size();
} catch (const std::bad_alloc&) {
    return 0;
}

SIM_EXPORT double cv84x6_sim_record_interconnect(int src_dev, int dst_dev, uint64_t bytes,
                                                 int is_direct_mmap, int is_allreduce,
                                                 uint32_t concurrent_flows) {
    auto& rt = sim_rt();
    std::shared_lock<std::shared_mutex> lk(rt.init_mu);
    if (!rt.timing) return 0.0;
    return rt.timing->record_interconnect_transfer(
        src_dev, dst_dev, bytes, is_direct_mmap != 0, is_allreduce != 0, concurrent_flows);
}

SIM_EXPORT void cv84x6_sim_register_ion_slice(bm_handle_t handle, uint64_t phys_addr, uint64_t size_bytes) try {
    ChipAccess ch(handle);
    if (!ch) return;
    std::lock_guard<std::mutex> memory(ch->memory_mu);
    if (ch->ion) ch->ion->register_logical_slice(phys_addr, size_bytes);
} catch (...) {
}

SIM_EXPORT void cv84x6_sim_unregister_ion_slice(bm_handle_t handle, uint64_t phys_addr) try {
    ChipAccess ch(handle);
    if (!ch) return;
    std::lock_guard<std::mutex> memory(ch->memory_mu);
    if (ch->ion) ch->ion->unregister_logical_slice(phys_addr);
} catch (...) {
}

} // extern "C"
