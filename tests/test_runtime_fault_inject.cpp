// Link the real runtime against the CI ABI declarations and this executable's
// own fault points. No mock definitions are linked into the plugin.
#include "cv84x6/runtime.hpp"
#include "allocation_fault.hpp"
#include "backend/loop/command_buffer.hpp"
#include "bmlib_runtime.h"
#include "test_framework.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

struct bm_context {
    int dev_id = 0;
};

namespace {

enum class Fault { none, request, affinity, first_alloc, second_alloc, copy, sync, load, lookup, map,
                   launch };

struct Driver {
    Fault fail = Fault::none;
    bm_context context{};
    bool live = false;
    bool module = false;
    int requests = 0;
    int frees = 0;
    unsigned allocations = 0;
    unsigned releases = 0;
    unsigned attempts = 0;
    unsigned errors = 0;
    unsigned sync_calls = 0;
    unsigned launch_calls = 0;
    tpu_kernel_function_t last_launch_fn = 0;
    size_t last_launch_size = 0;
    std::vector<uint8_t> last_launch_bytes;
    bool allow_launch = false;
    bool allow_dma = false;
    bool fail_sync_on_launch_drain = false;
    int dev_count = 1;
    std::array<int, 4> dev_soc_mode = {1, 0, 1, 1};
    std::array<int, 4> dev_bdf = {0, 0x100, 0, 0};
    int last_dev_id = 0;
    unsigned mmap_calls = 0;
    unsigned s2d_calls = 0;
    unsigned d2s_calls = 0;
    unsigned sync_before_unmap_count = 0;
    unsigned sync_before_free_count = 0;
    unsigned heap_mask_alloc_calls = 0;
    std::array<unsigned, 4> heap_alloc_counts{};
    std::array<bool, 4> heap_oom{};
    std::array<bool, 8> buffers{};
    std::array<unsigned char, 4096> page{};
    bool mapped = false;

    // Multi-device mock state (only active when multi_ctx == true)
    bool multi_ctx = false;
    bool allow_flush_inv = false;
    bool allow_memset = false;
    int fail_dma_dev = -1;
    uint32_t fail_sync_dev_mask = 0;
    uint32_t fail_request_dev_mask = 0;
    unsigned max_live_allocs = 0;         // 0 = unlimited; >0 simulates PCIe bmsophon EMFILE fd cap
    size_t max_single_alloc_bytes = 0;    // 0 = unlimited; >0 simulates tight free DDR cap
    unsigned sync_before_memset_count = 0;
    unsigned memset_calls = 0;
    std::array<bm_context, 4> multi_contexts{{{0}, {1}, {2}, {3}}};
    std::array<bool, 4> multi_live{};
    std::array<bool, 4> multi_mod{};
    std::unordered_map<uint64_t, std::vector<uint8_t>> multi_mem;
    std::unordered_map<uint64_t, uint64_t> multi_addr;
    std::unordered_map<uint64_t, bool> multi_mapped;
    uint64_t next_multi_addr = 0x100000000ULL;

    void check(bool ok) { if (!ok) ++errors; }
    void handle(bm_handle_t h) {
        if (multi_ctx) {
            const int id = h ? h->dev_id : -1;
            check(id >= 0 && id < 4 && h == &multi_contexts[static_cast<size_t>(id)] &&
                  multi_live[static_cast<size_t>(id)]);
            return;
        }
        check(h == &context && live);
    }
    void verify() const {
        ASSERT_EQ(errors, 0u);
        ASSERT_EQ(requests, frees);
        ASSERT_EQ(allocations, releases);
        if (multi_ctx) {
            for (size_t i = 0; i < 4; ++i) ASSERT_TRUE(!multi_live[i] && !multi_mod[i]);
            ASSERT_TRUE(multi_mem.empty());
        } else {
            ASSERT_TRUE(!live && !module && !mapped);
        }
    }
} driver;
std::mutex g_multi_mu;

constexpr tpu_kernel_function_t kFnMultiFullnet = 1;

} // namespace

extern "C" {
bm_status_t bm_dev_getcount(int* count) {
    if (!count) return BM_ERR_FAILURE;
    *count = driver.dev_count;
    return BM_SUCCESS;
}

bm_status_t bm_dev_request(bm_handle_t* h, int devid) {
    if (driver.fail == Fault::request) return BM_ERR_FAILURE;
    if (driver.multi_ctx) {
        std::lock_guard<std::mutex> lk(g_multi_mu);
        if (devid < 0 || devid >= 4) return BM_ERR_FAILURE;
        if ((driver.fail_request_dev_mask & (1u << static_cast<unsigned>(devid))) != 0u) {
            return BM_ERR_FAILURE;
        }
        driver.check(!driver.multi_live[static_cast<size_t>(devid)]);
        driver.multi_live[static_cast<size_t>(devid)] = true;
        driver.multi_contexts[static_cast<size_t>(devid)].dev_id = devid;
        ++driver.requests;
        *h = &driver.multi_contexts[static_cast<size_t>(devid)];
        return BM_SUCCESS;
    }
    driver.check(!driver.live);
    driver.live = true;
    driver.last_dev_id = devid;
    ++driver.requests;
    *h = &driver.context;
    return BM_SUCCESS;
}

bm_status_t bm_get_misc_info(bm_handle_t h, struct bm_misc_info* info) {
    driver.handle(h);
    if (!info) return BM_ERR_FAILURE;
    std::memset(info, 0, sizeof(*info));
    const int dev_id = driver.multi_ctx ? h->dev_id : driver.last_dev_id;
    const int idx = (dev_id >= 0 && dev_id < 4) ? dev_id : 0;
    info->pcie_soc_mode = driver.dev_soc_mode[static_cast<size_t>(idx)];
    info->chipid = 0x1694u;
    info->tpu_core_num = 4;
    info->domain_bdf = driver.dev_bdf[static_cast<size_t>(idx)];
    return BM_SUCCESS;
}

void bm_dev_free(bm_handle_t h) {
    driver.handle(h);
    if (driver.multi_ctx) {
        std::lock_guard<std::mutex> lk(g_multi_mu);
        const size_t idx = static_cast<size_t>(h->dev_id);
        driver.check(!driver.multi_mod[idx]);
        driver.multi_live[idx] = false;
        ++driver.frees;
        return;
    }
    driver.check(!driver.module && driver.allocations == driver.releases);
    driver.live = false;
    ++driver.frees;
}

bm_status_t bm_set_core_affinity(bm_handle_t h, int, int) {
    driver.handle(h);
    return driver.fail == Fault::affinity ? BM_ERR_FAILURE : BM_SUCCESS;
}

bm_status_t bm_malloc_device_byte_u64(bm_handle_t h, bm_device_mem_u64_t* mem, unsigned long long size) {
    driver.handle(h);
    if (driver.multi_ctx) {
        std::lock_guard<std::mutex> lk(g_multi_mu);
        ++driver.attempts;
        if (driver.max_live_allocs > 0u && driver.multi_mem.size() >= driver.max_live_allocs) {
            return BM_ERR_FAILURE;
        }
        if (driver.max_single_alloc_bytes > 0u && static_cast<size_t>(size) > driver.max_single_alloc_bytes) {
            return BM_ERR_FAILURE;
        }
        const size_t saved_fault = test_fw::fail_after;
        test_fw::fail_after = 0;
        const unsigned id = ++driver.allocations;
        const size_t sz = static_cast<size_t>(size);
        const uint64_t base = driver.next_multi_addr;
        driver.next_multi_addr += ((sz + 4095u) & ~static_cast<size_t>(4095u));
        driver.multi_mem[id].assign(sz, 0);
        driver.multi_addr[id] = base;
        test_fw::fail_after = saved_fault;
        mem->opaque[0] = id;
        mem->opaque[1] = base;
        return BM_SUCCESS;
    }
    ++driver.attempts;
    if ((driver.fail == Fault::first_alloc && driver.attempts == 1) ||
        (driver.fail == Fault::second_alloc && driver.attempts == 2)) return BM_ERR_FAILURE;
    const unsigned id = ++driver.allocations;
    driver.buffers.at(id) = true;
    mem->opaque[0] = id;
    return BM_SUCCESS;
}

bm_status_t bm_malloc_device_byte_heap_mask_u64(bm_handle_t h, bm_device_mem_u64_t* mem,
                                                int heap_id_mask, unsigned long long size) {
    driver.handle(h);
    {
        std::lock_guard<std::mutex> lk(g_multi_mu);
        ++driver.heap_mask_alloc_calls;
        if (heap_id_mask <= 0) return BM_ERR_FAILURE;
        int chosen = -1;
        for (int hid = 0; hid < 4; ++hid) {
            if ((heap_id_mask & (1 << hid)) != 0 && !driver.heap_oom[static_cast<size_t>(hid)]) {
                chosen = hid;
                break;
            }
        }
        if (chosen < 0) return BM_ERR_FAILURE;
        ++driver.heap_alloc_counts[static_cast<size_t>(chosen)];
    }
    return bm_malloc_device_byte_u64(h, mem, size);
}

void bm_free_device_u64(bm_handle_t h, bm_device_mem_u64_t mem) {
    driver.handle(h);
    if (driver.multi_ctx) {
        std::lock_guard<std::mutex> lk(g_multi_mu);
        driver.check(driver.multi_mem.erase(mem.opaque[0]) == 1u);
        driver.multi_addr.erase(mem.opaque[0]);
        driver.multi_mapped.erase(mem.opaque[0]);
        ++driver.releases;
        return;
    }
    auto& live = driver.buffers.at(mem.opaque[0]);
    driver.check(live && !driver.mapped);
    driver.sync_before_free_count = driver.sync_calls;
    live = false;
    ++driver.releases;
}

bm_status_t bm_memcpy_d2d_byte_u64(bm_handle_t h, bm_device_mem_u64_t dst, unsigned long long dst_off,
                                  bm_device_mem_u64_t src, unsigned long long src_off, unsigned long long size) {
    driver.handle(h);
    if (driver.multi_ctx) {
        std::lock_guard<std::mutex> lk(g_multi_mu);
        auto it_d = driver.multi_mem.find(dst.opaque[0]);
        auto it_s = driver.multi_mem.find(src.opaque[0]);
        driver.check(it_d != driver.multi_mem.end() && it_s != driver.multi_mem.end());
        if (it_d == driver.multi_mem.end() || it_s == driver.multi_mem.end()) return BM_ERR_FAILURE;
        if (dst_off + size > it_d->second.size() || src_off + size > it_s->second.size()) return BM_ERR_FAILURE;
        std::memmove(it_d->second.data() + dst_off, it_s->second.data() + src_off, static_cast<size_t>(size));
        return BM_SUCCESS;
    }
    driver.check(driver.buffers.at(dst.opaque[0]) && driver.buffers.at(src.opaque[0]));
    return driver.fail == Fault::copy ? BM_ERR_FAILURE : BM_SUCCESS;
}

bm_status_t bm_thread_sync_from_core(bm_handle_t h, int) {
    driver.handle(h);
    if (driver.multi_ctx) {
        std::lock_guard<std::mutex> lk(g_multi_mu);
        ++driver.sync_calls;
        if (driver.fail == Fault::sync) return BM_ERR_FAILURE;
        if (h && h->dev_id >= 0 && h->dev_id < 32 &&
            (driver.fail_sync_dev_mask & (1u << static_cast<unsigned>(h->dev_id))) != 0u) {
            return BM_ERR_FAILURE;
        }
        return BM_SUCCESS;
    }
    ++driver.sync_calls;
    return driver.fail == Fault::sync ? BM_ERR_FAILURE : BM_SUCCESS;
}

tpu_kernel_module_t tpu_kernel_load_module_file_key(bm_handle_t h, const char*, const char*, size_t) {
    driver.handle(h);
    if (driver.multi_ctx) {
        std::lock_guard<std::mutex> lk(g_multi_mu);
        const size_t idx = static_cast<size_t>(h->dev_id);
        driver.multi_mod[idx] = true;
        return &driver.multi_mod[idx];
    }
    driver.check(!driver.module && driver.releases == 2);
    if (driver.fail == Fault::load) return nullptr;
    driver.module = true;
    return &driver.module;
}

tpu_kernel_function_t tpu_kernel_get_function(bm_handle_t h, tpu_kernel_module_t module, const char*) {
    driver.handle(h);
    if (driver.multi_ctx) {
        const size_t idx = static_cast<size_t>(h->dev_id);
        driver.check(driver.multi_mod[idx] && module == &driver.multi_mod[idx]);
        return driver.fail == Fault::lookup ? -1 : kFnMultiFullnet;
    }
    driver.check(driver.module && module == &driver.module);
    return driver.fail == Fault::lookup ? -1 : kFnMultiFullnet;
}

bm_status_t tpu_kernel_free_module(bm_handle_t h, tpu_kernel_module_t module) {
    driver.handle(h);
    if (driver.multi_ctx) {
        std::lock_guard<std::mutex> lk(g_multi_mu);
        const size_t idx = static_cast<size_t>(h->dev_id);
        driver.check(driver.multi_mod[idx] && module == &driver.multi_mod[idx]);
        driver.multi_mod[idx] = false;
        return BM_SUCCESS;
    }
    driver.check(driver.module && module == &driver.module && driver.allocations == driver.releases);
    driver.module = false;
    return BM_SUCCESS;
}

bm_status_t bm_mem_mmap_device_mem_u64(bm_handle_t h, bm_device_mem_u64_t* mem, unsigned long long* ptr) {
    driver.handle(h);
    if (driver.multi_ctx) {
        std::lock_guard<std::mutex> lk(g_multi_mu);
        ++driver.mmap_calls;
        if (driver.fail == Fault::map) return BM_ERR_FAILURE;
        auto it = driver.multi_mem.find(mem->opaque[0]);
        if (it == driver.multi_mem.end()) return BM_ERR_FAILURE;
        driver.multi_mapped[mem->opaque[0]] = true;
        *ptr = reinterpret_cast<uintptr_t>(it->second.data());
        return BM_SUCCESS;
    }
    ++driver.mmap_calls;
    driver.check(!driver.mapped);
    if (driver.fail == Fault::map) return BM_ERR_FAILURE;
    driver.mapped = true;
    *ptr = reinterpret_cast<uintptr_t>(driver.page.data());
    return BM_SUCCESS;
}

bm_status_t bm_mem_unmap_device_mem_u64(bm_handle_t h, void* ptr, unsigned long long) {
    driver.handle(h);
    if (driver.multi_ctx) {
        std::lock_guard<std::mutex> lk(g_multi_mu);
        (void)ptr;
        return BM_SUCCESS;
    }
    driver.check(driver.mapped && ptr == driver.page.data());
    driver.sync_before_unmap_count = driver.sync_calls;
    driver.mapped = false;
    return BM_SUCCESS;
}

unsigned long long bm_mem_get_device_addr_u64(bm_device_mem_u64_t m) {
    return m.opaque[1] ? m.opaque[1] : (m.opaque[0] * 4096);
}

// Unused driver operations fail. The mapped transfer tests also rely on
// the flush and invalidate failures below to exercise stack unwinding.
bm_device_mem_t bm_mem_from_device(unsigned long long addr, unsigned int size) {
    bm_device_mem_t m{};
    m.opaque[0] = addr;
    m.opaque[1] = size;
    return m;
}
bm_status_t bm_memset_device(bm_handle_t h, int val, bm_device_mem_t mem) {
    if (driver.multi_ctx && driver.allow_memset) {
        driver.handle(h);
        std::lock_guard<std::mutex> lk(g_multi_mu);
        driver.sync_before_memset_count = driver.sync_calls;
        ++driver.memset_calls;
        const uint64_t addr = mem.opaque[0];
        const size_t len = static_cast<size_t>(mem.opaque[1]);
        for (const auto& kv : driver.multi_addr) {
            const uint64_t id = kv.first;
            const uint64_t base = kv.second;
            auto& buf = driver.multi_mem.at(id);
            if (addr >= base && addr + len <= base + buf.size()) {
                std::memset(buf.data() + (addr - base), val & 0xFF, len);
                return BM_SUCCESS;
            }
        }
        return BM_ERR_FAILURE;
    }
    return BM_ERR_FAILURE;
}
bm_status_t bm_get_gmem_total_heap_num(bm_handle_t h, unsigned* n) {
    driver.handle(h);
    if (!driver.allow_dma || !n) return BM_ERR_FAILURE;
    *n = 2;
    return BM_SUCCESS;
}
bm_status_t bm_get_gmem_heap_stat_byte_by_id(bm_handle_t h, bm_heap_stat_byte_t* st, unsigned id) {
    driver.handle(h);
    if (!driver.allow_dma || !st || id > 1u) return BM_ERR_FAILURE;
    std::memset(st, 0, sizeof(*st));
    st->mem_total = (id == 0u) ? (24ULL << 30) : (4ULL << 30);
    st->mem_avail = st->mem_total - (static_cast<uint64_t>(driver.last_dev_id) << 20);
    return BM_SUCCESS;
}
bm_status_t bm_mem_flush_partial_device_mem_u64(bm_handle_t h, bm_device_mem_u64_t*, unsigned long long,
                                               unsigned long long) {
    if (driver.multi_ctx && driver.allow_flush_inv) {
        driver.handle(h);
        return BM_SUCCESS;
    }
    return BM_ERR_FAILURE;
}
bm_status_t bm_mem_invalidate_partial_device_mem_u64(bm_handle_t h, bm_device_mem_u64_t*, unsigned long long,
                                                    unsigned long long) {
    if (driver.multi_ctx && driver.allow_flush_inv) {
        driver.handle(h);
        return BM_SUCCESS;
    }
    return BM_ERR_FAILURE;
}
bm_status_t bm_memcpy_s2d_partial_offset_u64(bm_handle_t h, bm_device_mem_u64_t dst, void* src,
                                             unsigned long long size, unsigned long long offset) {
    driver.handle(h);
    if (driver.multi_ctx) {
        std::lock_guard<std::mutex> lk(g_multi_mu);
        if (driver.fail_dma_dev == h->dev_id) return BM_ERR_FAILURE;
        auto it = driver.multi_mem.find(dst.opaque[0]);
        if (!src || it == driver.multi_mem.end() || offset + size > it->second.size()) return BM_ERR_FAILURE;
        ++driver.s2d_calls;
        std::memcpy(it->second.data() + offset, src, static_cast<size_t>(size));
        return BM_SUCCESS;
    }
    if (!driver.allow_dma || !src || offset + size > driver.page.size()) return BM_ERR_FAILURE;
    ++driver.s2d_calls;
    std::memcpy(driver.page.data() + offset, src, static_cast<size_t>(size));
    return BM_SUCCESS;
}
bm_status_t bm_memcpy_d2s_partial_offset_u64(bm_handle_t h, void* dst, bm_device_mem_u64_t src,
                                             unsigned long long size, unsigned long long offset) {
    driver.handle(h);
    if (driver.multi_ctx) {
        std::lock_guard<std::mutex> lk(g_multi_mu);
        if (driver.fail_dma_dev == h->dev_id) return BM_ERR_FAILURE;
        auto it = driver.multi_mem.find(src.opaque[0]);
        if (!dst || it == driver.multi_mem.end() || offset + size > it->second.size()) return BM_ERR_FAILURE;
        ++driver.d2s_calls;
        std::memcpy(dst, it->second.data() + offset, static_cast<size_t>(size));
        return BM_SUCCESS;
    }
    if (!driver.allow_dma || !dst || offset + size > driver.page.size()) return BM_ERR_FAILURE;
    ++driver.d2s_calls;
    std::memcpy(dst, driver.page.data() + offset, static_cast<size_t>(size));
    return BM_SUCCESS;
}
bm_status_t tpu_kernel_launch_from_multi_cores(bm_handle_t h, tpu_kernel_function_t fn, void* args, size_t size,
                                              int group_num, int block_num) {
    driver.handle(h);
    if (!driver.allow_launch || driver.fail == Fault::launch) return BM_ERR_FAILURE;
    driver.check(group_num == 1 && (block_num == 1 || block_num == 2 || block_num == 4));
    driver.check(args != nullptr && size > 0 && (size % 4u) == 0);
    ++driver.launch_calls;
    driver.last_launch_fn = fn;
    driver.last_launch_size = size;
    const auto* raw = static_cast<const uint8_t*>(args);
    driver.last_launch_bytes.assign(raw, raw + size);
    return BM_SUCCESS;
}
} // extern "C"

static void inject(Fault fault, unsigned expected_allocations) {
    driver = {};
    driver.fail = fault;
    bool threw = false;
    try {
        cv84x6::BareRuntime runtime;
    } catch (const std::runtime_error&) {
        threw = true;
    }
    ASSERT_TRUE(threw);
    ASSERT_EQ(driver.requests, fault == Fault::request ? 0 : 1);
    ASSERT_EQ(driver.allocations, expected_allocations);
    driver.verify();
}

TEST_CASE(request_failure)      { inject(Fault::request, 0); }
TEST_CASE(affinity_failure)     { inject(Fault::affinity, 0); }
TEST_CASE(first_alloc_failure)  { inject(Fault::first_alloc, 0); }
TEST_CASE(second_alloc_failure) { inject(Fault::second_alloc, 1); }
TEST_CASE(copy_failure)         { inject(Fault::copy, 2); }
TEST_CASE(sync_failure)         { inject(Fault::sync, 2); }
TEST_CASE(load_failure)         { inject(Fault::load, 2); }
TEST_CASE(lookup_failure)       { inject(Fault::lookup, 2); }

TEST_CASE(mapped_buffer_outlives_runtime) {
    driver = {};
    cv84x6::IonBuffer held;
    {
        cv84x6::BareRuntime runtime;
        auto tmp = runtime.alloc_ion(16);
        ASSERT_TRUE(tmp.map());
        held = std::move(tmp);
        ASSERT_TRUE(!tmp.valid());
    }
    ASSERT_TRUE(driver.live && driver.module && driver.mapped);
    held.release();
    held.release();
    driver.verify();
}

TEST_CASE(map_failure) {
    driver = {};
    driver.fail = Fault::map;
    {
        cv84x6::BareRuntime runtime;
        auto buf = runtime.alloc_ion(16);
        ASSERT_TRUE(!buf.map() && !driver.mapped);
    }
    driver.verify();
}

static void fail_mapped_transfer(bool upload) {
    driver = {};
    bool threw = false;
    try {
        cv84x6::BareRuntime runtime;
        auto buf = runtime.alloc_ion(16);
        ASSERT_TRUE(buf.map() == driver.page.data());
        uint32_t value = 42;
        if (upload) buf.upload(&value, sizeof(value));
        else buf.download(&value, sizeof(value));
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find(upload ? "flush" : "invalidate") != std::string::npos;
    }
    ASSERT_TRUE(threw);
    ASSERT_EQ(driver.allocations, 3u);
    driver.verify();
}

TEST_CASE(flush_failure)      { fail_mapped_transfer(true); }
TEST_CASE(invalidate_failure) { fail_mapped_transfer(false); }

TEST_CASE(overflowing_allocation) {
    driver = {};
    bool threw = false;
    try {
        cv84x6::BareRuntime runtime;
        runtime.alloc_ion(std::numeric_limits<size_t>::max());
    } catch (const std::overflow_error&) {
        threw = true;
    }
    ASSERT_TRUE(threw);
    ASSERT_EQ(driver.attempts, 2u); // Warmup only.
    driver.verify();
}

TEST_CASE(normal_unwind) {
    driver = {};
    {
        cv84x6::BareRuntime runtime;
        cv84x6::IonBuffer buffer(runtime.alloc_ion(4096));
        ASSERT_TRUE(buffer.valid());
    }
    driver.verify();
}

TEST_CASE(loop_command_slots_survive_failed_growth_and_retry) {
    for (bool mapped : {false, true}) {
        driver = {};
        driver.multi_ctx = driver.allow_launch = driver.allow_dma = driver.allow_flush_inv = true;
        {
            cv84x6::BareRuntime rt(0, "fw.so", cv84x6::CoreTopology{0, 4});
            cv84x6::backend::LoopCommandBuffer slots;
            cv84x6::MultiCoreCmdBuffer small(rt.topology()), large(rt.topology());
            small.emit_all_cores_barrier(0x18);
            small.finalize();
            // The mock records uploads without interpreting the synthetic stream.
            std::vector<uint8_t> data((1u << 20) + 128u, 0x55);
            large.core(3).emit_raw_gdma_dep(data.data(), data.size());
            large.finalize();

            slots.launch(rt, small, {}, mapped);
            const auto payload = driver.last_launch_bytes;
            const auto allocations = driver.allocations;
            driver.heap_oom.fill(true);
            bool threw = false;
            try {
                slots.launch(rt, large, {}, mapped);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            ASSERT_TRUE(threw);
            ASSERT_EQ(driver.launch_calls, 1u);
            // A small retry must use the original addresses even during OOM.
            slots.launch(rt, small, {}, mapped);
            ASSERT_TRUE(driver.last_launch_bytes == payload);
            ASSERT_EQ(driver.allocations, allocations);

            driver.heap_oom.fill(false);
            slots.launch(rt, large, {}, mapped);
            ASSERT_EQ(driver.launch_calls, 3u);
            ASSERT_EQ(driver.allocations, allocations + 1u);
            ASSERT_EQ(driver.multi_mem.size(), 1u);
            const auto& mem = driver.multi_mem.begin()->second;
            ASSERT_EQ(mem.size(), 16u << 20);
            const auto& last = large.core(3);
            ASSERT_TRUE(std::memcmp(mem.data() + (14u << 20), last.gdma_data(), last.gdma_size()) == 0);
        }
        driver.verify();
    }
}

TEST_CASE(loop_concurrent_visits_share_one_mapped_allocation) {
    driver = {};
    driver.multi_ctx = driver.allow_launch = driver.allow_dma = driver.allow_flush_inv = true;
    {
        cv84x6::BareRuntime rt(0, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::backend::LoopCommandBuffer slots;
        auto visit = [&](uint16_t msg_id) {
            cv84x6::MultiCoreCmdBuffer cmd(rt.topology());
            cmd.emit_all_cores_barrier(msg_id);
            cmd.finalize();
            for (int i = 0; i < 32; ++i) slots.launch(rt, cmd, {}, true);
        };
        auto other = std::async(std::launch::async, visit, 0x18);
        visit(0x19);
        other.get();
        ASSERT_EQ(driver.launch_calls, 64u);
        ASSERT_EQ(driver.mmap_calls, 1u);
        ASSERT_EQ(driver.multi_mem.size(), 1u);
        ASSERT_TRUE(!rt.has_inflight());
    }
    driver.verify();
}

static cv84x6::MultiFullnetRequest make_valid_launch_req(uint32_t num_cores) {
    cv84x6::MultiFullnetRequest req;
    req.num_cores = num_cores;
    req.inputs = {
        {0x1010000000ULL, cv84x6::make_tagged_addr(4, 0), 0},
        {0x1020000000ULL, cv84x6::make_tagged_addr(9, 0), 0},
        {0x1030000000ULL, cv84x6::make_tagged_addr(10, 0), 0},
    };
    req.outputs = {
        {0x1040000000ULL, cv84x6::make_tagged_addr(12, 0), 0},
    };
    for (uint32_t c = 0; c < num_cores; ++c) {
        req.bdc_cmd_addrs[c] = 0x1050000080ULL + c * 0x1000ULL;
        req.gdma_cmd_addrs[c] = 0x1060000080ULL + c * 0x1000ULL;
        req.cmd_groups[c] = {{100 + static_cast<int32_t>(c), 200 + static_cast<int32_t>(c), 4096u, 8192u}};
    }
    return req;
}

static uint64_t rd_u64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

TEST_CASE(prepared_launch_zero_alloc_and_patch) {
    const auto req = make_valid_launch_req(4u);

    // Zero-temp-vector build_multi_fullnet_payload_into matches build_multi_fullnet_payload & reuses capacity
    std::vector<uint8_t> scratch;
    cv84x6::build_multi_fullnet_payload_into(req, scratch);
    const auto legacy = cv84x6::build_multi_fullnet_payload(req);
    ASSERT_EQ(scratch.size(), legacy.size());
    ASSERT_TRUE(std::memcmp(scratch.data(), legacy.data(), scratch.size()) == 0);
    const uint8_t* ptr0 = scratch.data();
    cv84x6::build_multi_fullnet_payload_into(req, scratch);
    ASSERT_EQ(scratch.data(), ptr0);

    // MultiFullnetRequest::reset_keep_capacity preserves vector capacities
    auto reusable = req;
    const size_t cap_in = reusable.inputs.capacity();
    const size_t cap_out = reusable.outputs.capacity();
    reusable.reset_keep_capacity();
    ASSERT_TRUE(reusable.inputs.empty() && reusable.outputs.empty());
    ASSERT_TRUE(reusable.inputs.capacity() >= cap_in);
    ASSERT_TRUE(reusable.outputs.capacity() >= cap_out);

    // PreparedLaunch pre-encodes once and patches per-core input addresses in-place O(1)
    {
        driver = {};
        driver.allow_launch = true;
        cv84x6::BareRuntime rt(0, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::PreparedLaunch pl;
        rt.prepare_launch(req, pl);
        ASSERT_TRUE(!pl.empty());
        ASSERT_EQ(pl.num_cores, 4u);
        ASSERT_EQ(pl.fullnet_payload.size(), legacy.size());
        ASSERT_EQ(pl.fullnet_per_core_sz * 4u, legacy.size());

        ASSERT_TRUE(pl.patch_input_addr(0, 0x1011000100ULL));
        ASSERT_TRUE(pl.patch_input_addr(2, 0x1033000200ULL));
        ASSERT_TRUE(!pl.patch_input_addr(-1, 0x1011000100ULL));
        ASSERT_TRUE(!pl.patch_input_addr(999, 0x1011000100ULL));

        rt.launch_sync(pl);
        ASSERT_EQ(driver.last_launch_fn, kFnMultiFullnet);
        ASSERT_EQ(driver.last_launch_size, legacy.size());
        for (uint32_t c = 0; c < 4u; ++c) {
            const uint8_t* base = driver.last_launch_bytes.data() + c * pl.fullnet_per_core_sz;
            ASSERT_EQ(rd_u64(base + 4u + 0u * 20u), 0x1011000100ULL);
            ASSERT_EQ(rd_u64(base + 4u + 1u * 20u), 0x1020000000ULL);
            ASSERT_EQ(rd_u64(base + 4u + 2u * 20u), 0x1033000200ULL);
        }

        // Verify 1/2/4-core zero-alloc launch_sync(MultiFullnetRequest) path
        rt.launch_sync(req);
        ASSERT_EQ(driver.last_launch_fn, kFnMultiFullnet);
        ASSERT_EQ(driver.last_launch_size, legacy.size());
    }
    driver.verify();
}

TEST_CASE(inflight_waterline_sync_and_ion_release_guard) {
    driver = {};
    driver.allow_launch = true;
    {
        cv84x6::BareRuntime rt(0, "fw.so", cv84x6::CoreTopology{0, 2});
        ASSERT_TRUE(!rt.has_inflight());
        ASSERT_EQ(rt.inflight_count(), 0u);

        const unsigned sync0 = driver.sync_calls;
        rt.sync_if_inflight();
        ASSERT_EQ(driver.sync_calls, sync0); // 0 ioctls when inflight == 0

        auto req = make_valid_launch_req(2u);
        const auto expected_sz = cv84x6::build_multi_fullnet_payload(req).size();
        // Submit kMaxInflight async launches: no implicit drain yet
        for (uint32_t i = 0; i < cv84x6::BareRuntime::kMaxInflight; ++i) {
            rt.launch_async(req);
            ASSERT_EQ(driver.last_launch_fn, kFnMultiFullnet);
            ASSERT_EQ(driver.last_launch_size, expected_sz);
        }
        ASSERT_EQ(rt.inflight_count(), cv84x6::BareRuntime::kMaxInflight);
        ASSERT_EQ(driver.sync_calls, sync0);

        // One more launch hits waterline -> drains before launching
        rt.launch_async(req);
        ASSERT_EQ(driver.sync_calls, sync0 + 1u);
        ASSERT_EQ(rt.inflight_count(), 1u);

        // sync_if_inflight drains once and resets to 0
        rt.sync_if_inflight();
        ASSERT_EQ(driver.sync_calls, sync0 + 2u);
        ASSERT_EQ(rt.inflight_count(), 0u);
        rt.sync_if_inflight();
        ASSERT_EQ(driver.sync_calls, sync0 + 2u);

        // AsyncScopeGuard drains on exception unwind
        try {
            cv84x6::AsyncScopeGuard guard(rt);
            rt.launch_async(req);
            ASSERT_EQ(rt.inflight_count(), 1u);
            throw std::runtime_error("simulated mid-loop error");
        } catch (const std::runtime_error&) {
        }
        ASSERT_EQ(rt.inflight_count(), 0u);
        ASSERT_EQ(driver.sync_calls, sync0 + 3u);

        // IonBuffer::release() drains in-flight work BEFORE unmap + bm_free_device_u64
        auto buf = rt.alloc_ion(4096);
        ASSERT_TRUE(buf.map() == driver.page.data());
        rt.launch_async(req);
        ASSERT_EQ(rt.inflight_count(), 1u);
        const unsigned sync_before_rel = driver.sync_calls;
        buf.release();
        ASSERT_EQ(rt.inflight_count(), 0u);
        ASSERT_EQ(driver.sync_calls, sync_before_rel + 1u);
        ASSERT_EQ(driver.sync_before_unmap_count, sync_before_rel + 1u);
        ASSERT_EQ(driver.sync_before_free_count, sync_before_rel + 1u);
    }
    driver.verify();
}

TEST_CASE(multi_device_enumerate_soc_and_pcie_ep) {
    driver = {};
    driver.dev_count = 2;
    driver.allow_dma = true;
    driver.dev_soc_mode = {1, 0, 1, 1};
    driver.dev_bdf = {0, 0x100, 0, 0};

    const auto devs = cv84x6::enumerate_devices();
    ASSERT_EQ(devs.size(), 2u);
    ASSERT_EQ(devs[0].dev_id, 0);
    ASSERT_TRUE(devs[0].mode == cv84x6::DeviceMode::Soc);
    ASSERT_TRUE(!devs[0].is_pcie_ep());
    ASSERT_TRUE(devs[0].supports_mmap());
    ASSERT_EQ(devs[0].chip_id, 0x1694u);
    ASSERT_EQ(devs[0].heap0_total_bytes, 24ULL << 30);
    ASSERT_EQ(devs[0].total_ion_bytes, 28ULL << 30);
    ASSERT_EQ(devs[0].heaps.size(), 2u);

    ASSERT_EQ(devs[1].dev_id, 1);
    ASSERT_TRUE(devs[1].mode == cv84x6::DeviceMode::PcieEp);
    ASSERT_TRUE(devs[1].is_pcie_ep());
    ASSERT_TRUE(!devs[1].supports_mmap());
    ASSERT_EQ(devs[1].domain_bdf, 0x100);
    ASSERT_EQ(devs[1].heap0_avail_bytes, (24ULL << 30) - (1ULL << 20));
    ASSERT_EQ(devs[1].total_ion_bytes, 28ULL << 30);
    ASSERT_EQ(devs[1].avail_ion_bytes, (28ULL << 30) - (2ULL << 20));
    ASSERT_EQ(driver.allocations, 0u);
    driver.verify();
}

TEST_CASE(pcie_ep_disables_mmap_and_uses_dma) {
    driver = {};
    driver.dev_count = 2;
    driver.allow_dma = true;
    driver.dev_soc_mode = {1, 0, 1, 1};
    {
        cv84x6::BareRuntime rt(1, "fw.so", cv84x6::CoreTopology{0, 4});
        ASSERT_EQ(rt.dev_id(), 1);
        ASSERT_TRUE(rt.is_pcie_ep());
        ASSERT_TRUE(!rt.supports_mmap());

        auto buf = rt.alloc_ion(256);
        ASSERT_TRUE(buf.map() == nullptr);
        ASSERT_EQ(driver.mmap_calls, 0u); // PCIe EP must never call bm_mem_mmap_device_mem_u64

        std::array<uint8_t, 64> src{};
        std::array<uint8_t, 64> dst{};
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i * 3u + 7u);
        buf.upload(src.data(), src.size(), 16);
        buf.download(dst.data(), dst.size(), 16);
        ASSERT_EQ(driver.s2d_calls, 1u);
        ASSERT_EQ(driver.d2s_calls, 1u);
        ASSERT_TRUE(std::memcmp(src.data(), dst.data(), src.size()) == 0);
    }
    driver.verify();
}

TEST_CASE(query_device_ion_memory_lightweight) {
    driver = {};
    driver.dev_count = 2;
    driver.allow_dma = true;
    size_t free_b = 0, total_b = 0;
    ASSERT_TRUE(cv84x6::query_device_ion_memory(1, free_b, total_b));
    ASSERT_EQ(total_b, 28ULL << 30);
    ASSERT_EQ(free_b, (28ULL << 30) - (2ULL << 20));
    ASSERT_EQ(driver.allocations, 0u);
    driver.verify();
}

TEST_CASE(device_id_parsing_and_selection) {
    ASSERT_EQ(cv84x6::parse_device_id("0"), 0);
    ASSERT_EQ(cv84x6::parse_device_id(" 1 "), 1);
    ASSERT_EQ(cv84x6::parse_device_id("12"), 12);

    for (const char* bad : {"", "   ", "-1", "abc", "1,2", "0a", "99999999"}) {
        bool threw = false;
        try {
            (void)cv84x6::parse_device_id(bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        ASSERT_TRUE(threw);
    }

    const auto all2 = cv84x6::select_device_indices(2, std::nullopt);
    ASSERT_EQ(all2.size(), 2u);
    ASSERT_EQ(all2[0], 0);
    ASSERT_EQ(all2[1], 1);

    const auto one1 = cv84x6::select_device_indices(2, 1);
    ASSERT_EQ(one1.size(), 1u);
    ASSERT_EQ(one1[0], 1);

    const auto none0 = cv84x6::select_device_indices(0, std::nullopt);
    ASSERT_TRUE(none0.empty());

    bool oob_threw = false;
    try {
        (void)cv84x6::select_device_indices(2, 2);
    } catch (const std::invalid_argument&) {
        oob_threw = true;
    }
    ASSERT_TRUE(oob_threw);

    bool empty_override_threw = false;
    try {
        (void)cv84x6::select_device_indices(0, 0);
    } catch (const std::invalid_argument&) {
        empty_override_threw = true;
    }
    ASSERT_TRUE(empty_override_threw);
}

TEST_CASE(multi_chip_mode_and_split_helpers) {
    ASSERT_TRUE(cv84x6::parse_multi_mode("") == cv84x6::MultiChipMode::None);
    ASSERT_TRUE(cv84x6::parse_multi_mode("pp") == cv84x6::MultiChipMode::Pp);
    ASSERT_TRUE(cv84x6::parse_multi_mode("TP") == cv84x6::MultiChipMode::Tp);
    ASSERT_TRUE(cv84x6::parse_multi_mode("auto") == cv84x6::MultiChipMode::Auto);
    bool bad_mode = false;
    try { (void)cv84x6::parse_multi_mode("invalid"); } catch (const std::invalid_argument&) { bad_mode = true; }
    ASSERT_TRUE(bad_mode);

    const auto devs = cv84x6::parse_multi_devices("0, 1, 2", 4);
    ASSERT_EQ(devs.size(), 3u);
    ASSERT_EQ(devs[0], 0);
    ASSERT_EQ(devs[1], 1);
    ASSERT_EQ(devs[2], 2);

    const auto sel = cv84x6::select_multi_device_indices(2, std::string("1,0"));
    ASSERT_EQ(sel.size(), 2u);
    ASSERT_EQ(sel[0], 1);
    ASSERT_EQ(sel[1], 0);

    // Weighted layer split for SoC + PCIe EP (32L -> 16/16, 64L -> 32/32, 40L -> 20/20)
    const std::vector<cv84x6::DeviceMode> soc_ep = {cv84x6::DeviceMode::Soc, cv84x6::DeviceMode::PcieEp};
    const auto s32 = cv84x6::compute_weighted_layer_split(32, soc_ep);
    ASSERT_EQ(s32[0], 16u);
    ASSERT_EQ(s32[1], 16u);
    const auto s64 = cv84x6::compute_weighted_layer_split(64, soc_ep);
    ASSERT_EQ(s64[0], 32u);
    ASSERT_EQ(s64[1], 32u);
    const auto s40 = cv84x6::compute_weighted_layer_split(40, soc_ep);
    ASSERT_EQ(s40[0], 20u);
    ASSERT_EQ(s40[1], 20u);

    // Homogeneous 2x PCIe EP splits evenly
    const std::vector<cv84x6::DeviceMode> ep_ep = {cv84x6::DeviceMode::PcieEp, cv84x6::DeviceMode::PcieEp};
    const auto e64 = cv84x6::compute_weighted_layer_split(64, ep_ep);
    ASSERT_EQ(e64[0], 32u);
    ASSERT_EQ(e64[1], 32u);

    // TransferPath selection rules (topology-agnostic)
    ASSERT_TRUE(cv84x6::select_transfer_path(0, true, 0, true, false) == cv84x6::TransferPath::SameDeviceD2d);
    ASSERT_TRUE(cv84x6::select_transfer_path(0, true, 1, false, false) == cv84x6::TransferPath::DirectMmapDma);
    ASSERT_TRUE(cv84x6::select_transfer_path(1, false, 0, true, false) == cv84x6::TransferPath::DirectMmapDma);
    ASSERT_TRUE(cv84x6::select_transfer_path(1, false, 2, false, false) == cv84x6::TransferPath::HostStaging);
    ASSERT_TRUE(cv84x6::select_transfer_path(0, true, 1, false, true) == cv84x6::TransferPath::HostStaging);
}

TEST_CASE(device_link_policy_refresh_during_transfer) {
    driver = {};
    driver.multi_ctx = true;
    driver.allow_flush_inv = true;
    driver.dev_count = 2;
    {
        cv84x6::BareRuntime rt0(0, "fw.so", {0, 4});
        cv84x6::BareRuntime rt1(1, "fw.so", {0, 4});
        auto src = rt0.alloc_ion(4096);
        auto dst = rt1.alloc_ion(4096);
        std::array<uint8_t, 256> input{}, output{};
        input.fill(0xa5);
        src.upload(input.data(), input.size());

        // The next PP submission can refresh the policy while the previous hop is copying.
        cv84x6::DeviceLink link(false);
        auto transfer = std::async(std::launch::async, [&] {
            for (unsigned i = 0; i < 64; ++i) {
                link.copy_d2d(dst, 0, src, 0, input.size());
            }
        });
        for (unsigned i = 0; i < 64; ++i) link.set_force_host_xfer((i & 1u) != 0);
        transfer.get();

        dst.download(output.data(), output.size());
        ASSERT_TRUE(input == output);
        ASSERT_TRUE(link.force_host_xfer());
        ASSERT_EQ(link.stats().direct_copies.load() + link.stats().host_copies.load(), 64u);
        ASSERT_EQ(link.stats().bytes_transferred.load(), 64u * input.size());
    }
    driver.verify();
}

TEST_CASE(multi_device_group_joins_partially_started_workers) {
    driver = {};
    driver.multi_ctx = true;
    driver.dev_count = 4;
    {
        cv84x6::BareRuntime rt0(0, "fw.so", {0, 4});
        cv84x6::BareRuntime rt1(1, "fw.so", {0, 4});
        cv84x6::BareRuntime rt2(2, "fw.so", {0, 4});
        cv84x6::BareRuntime rt3(3, "fw.so", {0, 4});
        ASSERT_TRUE(test_fw::sweep_allocation_failures([&] {
            cv84x6::MultiDeviceGroup group({&rt0, &rt1, &rt2, &rt3}, true);
        }));
    }
    driver.verify();
}

TEST_CASE(multi_device_group_isolates_concurrent_submissions) {
    driver = {};
    driver.multi_ctx = true;
    driver.dev_count = 2;
    {
        cv84x6::BareRuntime rt0(0, "fw.so", {0, 4});
        cv84x6::BareRuntime rt1(1, "fw.so", {0, 4});
        cv84x6::MultiDeviceGroup group({&rt0, &rt1}, true);
        std::promise<void> first_worker, second_ready;
        auto ready = first_worker.get_future();
        auto submitting = second_ready.get_future();
        auto second = std::async(std::launch::async, [&] {
            ready.wait();
            second_ready.set_value();
            try {
                group.parallel_run([](size_t rank) {
                    if (rank == 1) throw std::runtime_error("second request");
                });
            } catch (const std::runtime_error& e) {
                return std::string(e.what());
            }
            return std::string{};
        });
        group.parallel_run([&](size_t rank) {
            if (rank == 1) {
                first_worker.set_value();
            } else {
                // Keep rank 0 busy while the other caller tries to publish a new round.
                submitting.wait();
                ASSERT_TRUE(second.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout);
            }
        });
        ASSERT_EQ(second.get(), "second request");
        group.sync_all();
    }
    driver.verify();
}

TEST_CASE(allreduce_accepts_unaligned_byte_offsets_across_tiles) {
    driver = {};
    driver.multi_ctx = true;
    driver.allow_flush_inv = true;
    driver.dev_count = 2;
    {
        cv84x6::BareRuntime rt0(0, "fw.so", {0, 4});
        cv84x6::BareRuntime rt1(1, "fw.so", {0, 4});
        constexpr size_t count = cv84x6::DeviceLink::kAllReduceChunkElems + 1u;
        constexpr size_t bytes = count * sizeof(uint16_t);
        auto a = rt0.alloc_ion(bytes + 2);
        auto b = rt1.alloc_ion(bytes + 2);
        cv84x6::IonBuffer* bufs[] = {&a, &b};
        const size_t offsets[] = {1, 2};
        std::vector<uint16_t> values(count, 0x3f80); // BF16 1.0
        values.back() = 0x4000; // BF16 2.0 in the final, partial tile
        for (size_t r = 0; r < 2; ++r) bufs[r]->upload(values.data(), bytes, offsets[r]);

        cv84x6::DeviceLink link(false);
        bool rejected = false;
        try {
            link.allreduce_bf16_sum(bufs, offsets, 2, std::numeric_limits<size_t>::max() / 2 + 1);
        } catch (const std::overflow_error&) {
            rejected = true;
        }
        ASSERT_TRUE(rejected);
        ASSERT_TRUE(link.allreduce_bf16_sum(bufs, offsets, 2, count) == cv84x6::TransferPath::HostStaging);
        for (size_t r = 0; r < 2; ++r) {
            bufs[r]->download(values.data(), bytes, offsets[r]);
            ASSERT_EQ(values.front(), 0x4000);
            ASSERT_EQ(values[count - 2], 0x4000);
            ASSERT_EQ(values.back(), 0x4080);
        }
        ASSERT_EQ(link.stats().allreduces.load(), 1u);
    }
    driver.verify();
}

TEST_CASE(device_link_copy_and_allreduce_multi_topology) {
    auto f32_to_bf16 = [](float x) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    };
    auto bf16_to_f32 = [](uint16_t b) -> float {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float x = 0.0f;
        std::memcpy(&x, &u, sizeof(x));
        return x;
    };

    // 1. Heterogeneous SoC (dev 0) + PCIe EP (dev 1): DirectMmapDma + CV84X6_FORCE_HOST_XFER=1
    {
        driver = {};
        driver.multi_ctx = true;
        driver.allow_flush_inv = true;
        driver.dev_count = 2;
        driver.dev_soc_mode = {1, 0, 0, 0};

        cv84x6::BareRuntime rt0(0, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::BareRuntime rt1(1, "fw.so", cv84x6::CoreTopology{0, 4});
        auto b0 = rt0.alloc_ion(8192);
        auto b1 = rt1.alloc_ion(8192);
        ASSERT_TRUE(b0.map() != nullptr);
        ASSERT_TRUE(b1.map() == nullptr);

        std::vector<uint8_t> pattern(1024);
        for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        b0.upload(pattern.data(), pattern.size(), 256);

        cv84x6::DeviceLink link;
        ASSERT_TRUE(link.copy_d2d(b1, 512, b0, 256, pattern.size()) == cv84x6::TransferPath::DirectMmapDma);
        std::vector<uint8_t> rd(pattern.size(), 0);
        b1.download(rd.data(), rd.size(), 512);
        ASSERT_TRUE(rd == pattern);

        // Forced Host-staging path (simulates 2x PCIe EP)
        link.set_force_host_xfer(true);
        std::vector<uint8_t> p2(1024, 0x5Au);
        b1.upload(p2.data(), p2.size(), 1024);
        ASSERT_TRUE(link.copy_d2d(b0, 1024, b1, 1024, p2.size()) == cv84x6::TransferPath::HostStaging);
        b0.download(rd.data(), rd.size(), 1024);
        ASSERT_TRUE(rd == p2);

        // BF16 AllReduce Sum across N=2 (DirectMmapDma & forced HostStaging)
        constexpr size_t kN = 512;
        std::vector<uint16_t> v0(kN), v1(kN), out0(kN), out1(kN);
        for (size_t i = 0; i < kN; ++i) {
            v0[i] = f32_to_bf16(static_cast<float>(i) * 0.25f - 10.0f);
            v1[i] = f32_to_bf16(static_cast<float>(i) * -0.125f + 3.5f);
        }
        for (bool force_host : {false, true}) {
            link.set_force_host_xfer(force_host);
            b0.upload(v0.data(), kN * sizeof(uint16_t), 0);
            b1.upload(v1.data(), kN * sizeof(uint16_t), 0);
            cv84x6::IonBuffer* ptrs[2] = {&b0, &b1};
            size_t offs[2] = {0, 0};
            auto p = link.allreduce_bf16_sum(ptrs, offs, 2, kN);
            ASSERT_TRUE(p == (force_host ? cv84x6::TransferPath::HostStaging : cv84x6::TransferPath::DirectMmapDma));
            b0.download(out0.data(), kN * sizeof(uint16_t), 0);
            b1.download(out1.data(), kN * sizeof(uint16_t), 0);
            ASSERT_TRUE(out0 == out1);
            for (size_t i = 0; i < kN; ++i) {
                const float exp_f = bf16_to_f32(v0[i]) + bf16_to_f32(v1[i]);
                ASSERT_EQ(out0[i], f32_to_bf16(exp_f));
            }
        }

        // Fault injection during AllReduce DMA failure must throw cleanly without corrupting driver state
        driver.fail_dma_dev = 1;
        link.set_force_host_xfer(false);
        bool ar_threw = false;
        try {
            cv84x6::IonBuffer* ptrs[2] = {&b0, &b1};
            size_t offs[2] = {0, 0};
            (void)link.allreduce_bf16_sum(ptrs, offs, 2, kN);
        } catch (const std::runtime_error&) {
            ar_threw = true;
        }
        ASSERT_TRUE(ar_threw);
        driver.fail_dma_dev = -1;
    }
    driver.verify();

    // 2. Pure 4x PCIe EP HostStaging AllReduce + MultiDeviceGroup parallel_run & exception propagation
    {
        driver = {};
        driver.multi_ctx = true;
        driver.allow_flush_inv = true;
        driver.dev_count = 4;
        driver.dev_soc_mode = {0, 0, 0, 0};

        cv84x6::BareRuntime rt0(0, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::BareRuntime rt1(1, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::BareRuntime rt2(2, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::BareRuntime rt3(3, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::MultiDeviceGroup grp({&rt0, &rt1, &rt2, &rt3});
        ASSERT_EQ(grp.size(), 4u);

        constexpr size_t kN = 128;
        std::vector<cv84x6::IonBuffer> bufs;
        bufs.push_back(rt0.alloc_ion(4096));
        bufs.push_back(rt1.alloc_ion(4096));
        bufs.push_back(rt2.alloc_ion(4096));
        bufs.push_back(rt3.alloc_ion(4096));

        grp.parallel_run([&](size_t r) {
            std::vector<uint16_t> vals(kN, f32_to_bf16(static_cast<float>(r + 1u)));
            bufs[r].upload(vals.data(), vals.size() * sizeof(uint16_t), 0);
        });

        cv84x6::IonBuffer* ptrs[4] = {&bufs[0], &bufs[1], &bufs[2], &bufs[3]};
        size_t offs[4] = {0, 0, 0, 0};
        cv84x6::DeviceLink link;
        ASSERT_TRUE(link.allreduce_bf16_sum(ptrs, offs, 4, kN) == cv84x6::TransferPath::HostStaging);
        const uint16_t exp10 = f32_to_bf16(10.0f); // 1 + 2 + 3 + 4
        for (size_t r = 0; r < 4; ++r) {
            std::vector<uint16_t> rd(kN, 0);
            bufs[r].download(rd.data(), rd.size() * sizeof(uint16_t), 0);
            for (size_t i = 0; i < kN; ++i) ASSERT_EQ(rd[i], exp10);
        }

        // Fail starts in both DMA phases. Each partial launch must join before
        // unwinding, and the same link must be reusable on the next attempt.
        ASSERT_TRUE(test_fw::sweep_allocation_failures([&] {
            link.allreduce_bf16_sum(ptrs, offs, 4, kN);
        }));

        // Exception propagation from worker rank 2
        bool propagated = false;
        try {
            grp.parallel_run([&](size_t r) {
                if (r == 2u) throw std::runtime_error("injected rank2 fault");
            });
        } catch (const std::runtime_error& e) {
            propagated = std::string(e.what()).find("injected rank2 fault") != std::string::npos;
        }
        ASSERT_TRUE(propagated);
        grp.sync_all();
    }
    driver.verify();
}

namespace {

struct MockC2cPortInfoV2 {
    uint32_t chip_num;
    uint32_t pcie_link_num;
    uint16_t src_device_id[2];
    uint16_t dst_device_id[2];
    uint8_t src_pcie_id[2];
    uint8_t dst_pcie_id[2];
    int8_t send_port[2];
    int8_t recv_port[2];
};

struct MockC2cState {
    enum class Mode { Dual, QuadSwitch, QuadCascade, QuadBrokenMid };
    int setup_status = 0;
    int get_status = 0;
    bool bidir_valid = true;
    Mode mode = Mode::Dual;
    unsigned setup_calls = 0;
    unsigned get_calls = 0;
} g_mock_c2c;

} // namespace

extern "C" {
__attribute__((visibility("default"))) int tpuRtSetupTopology(void) {
    ++g_mock_c2c.setup_calls;
    return g_mock_c2c.setup_status;
}

__attribute__((visibility("default"))) int tpuRtGetTopologyV2(MockC2cPortInfoV2** topology) {
    ++g_mock_c2c.get_calls;
    if (g_mock_c2c.get_status != 0 || !topology) return g_mock_c2c.get_status ? g_mock_c2c.get_status : 1;
    const size_t n = static_cast<size_t>(driver.dev_count);
    auto* mat = reinterpret_cast<MockC2cPortInfoV2*>(topology);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            auto& cell = mat[i * n + j];
            std::memset(&cell, 0, sizeof(cell));
            if (i == j) {
                // Mirror real-silicon diagonal sentinel (0xFFFFFFFF)
                cell.chip_num = 0xFFFFFFFFu;
                cell.pcie_link_num = 0xFFFFFFFFu;
            } else {
                cell.chip_num = static_cast<uint32_t>(n);
                cell.pcie_link_num = 0u;
            }
            cell.send_port[0] = -1;
            cell.recv_port[0] = -1;
            cell.send_port[1] = -1;
            cell.recv_port[1] = -1;
        }
    }
    auto set_edge = [&](size_t s, size_t d, int8_t sp, int8_t rp) {
        auto& c = mat[s * n + d];
        c.chip_num = static_cast<uint32_t>(n);
        c.pcie_link_num = 1u;
        c.src_device_id[0] = static_cast<uint16_t>(s);
        c.dst_device_id[0] = static_cast<uint16_t>(d);
        c.send_port[0] = sp;
        c.recv_port[0] = rp;
    };
    if (g_mock_c2c.mode == MockC2cState::Mode::Dual && n >= 2u) {
        set_edge(0u, 1u, 1, 1);
        if (g_mock_c2c.bidir_valid) set_edge(1u, 0u, 0, 0);
    } else if (g_mock_c2c.mode == MockC2cState::Mode::QuadSwitch && n == 4u) {
        for (size_t i = 0; i < 4u; ++i) {
            for (size_t j = 0; j < 4u; ++j) {
                if (i == j) continue;
                set_edge(i, j, 0, 0);
            }
        }
    } else if ((g_mock_c2c.mode == MockC2cState::Mode::QuadCascade ||
                g_mock_c2c.mode == MockC2cState::Mode::QuadBrokenMid) && n == 4u) {
        set_edge(0u, 1u, 1, 1);
        set_edge(1u, 0u, 0, 0);
        if (g_mock_c2c.mode == MockC2cState::Mode::QuadCascade) {
            set_edge(1u, 2u, 1, 1);
            set_edge(2u, 1u, 0, 0);
        }
        set_edge(2u, 3u, 1, 1);
        set_edge(3u, 2u, 0, 0);
    }
    return 0;
}
} // extern "C"

TEST_CASE(c2c_topology_probe_and_fallback) {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "cv84x6_c2c_probe_test";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    {
        std::ofstream(tmp_dir / "chip0.ini") << "[system_if]\n";
        std::ofstream(tmp_dir / "chip1.ini") << "[system_if]\n";
    }
    struct EnvRestore {
        fs::path dir;
        ~EnvRestore() {
            ::unsetenv("TPU_C2C_INI_DIR");
            ::unsetenv("CV84X6_C2C_ALLREDUCE");
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } restore{tmp_dir};

    ::setenv("TPU_C2C_INI_DIR", tmp_dir.c_str(), 1);
    ::unsetenv("CV84X6_C2C_ALLREDUCE");

    // 1. Valid 2-chip 4-core bidirectional link -> ready!
    {
        driver = {};
        driver.multi_ctx = true;
        driver.dev_count = 2;
        driver.dev_soc_mode = {1, 0, 0, 0};
        g_mock_c2c = {};

        cv84x6::BareRuntime rt0(0, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::BareRuntime rt1(1, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::MultiDeviceGroup grp({&rt0, &rt1}, /*force_host_xfer=*/false);
        ASSERT_TRUE(grp.c2c_allreduce_ready());
        ASSERT_EQ(grp.c2c_status().port_0_to_1, 1);
        ASSERT_EQ(grp.c2c_status().port_1_to_0, 0);
        auto sc0 = grp.sccl_info(0);
        auto sc1 = grp.sccl_info(1);
        ASSERT_TRUE(sc0.enabled() && sc0.chip_num == 2u && sc0.rank == 0u && sc0.chip_map_start == 0u);
        ASSERT_TRUE(sc1.enabled() && sc1.chip_num == 2u && sc1.rank == 1u && sc1.chip_map_start == 0u);
        ASSERT_TRUE(g_mock_c2c.setup_calls >= 1u && g_mock_c2c.get_calls >= 1u);

        // force_host_xfer=true disables C2C cleanly
        grp.refresh_c2c_topology(true);
        ASSERT_TRUE(!grp.c2c_allreduce_ready());

        // CV84X6_C2C_ALLREDUCE=0 disables C2C cleanly
        ::setenv("CV84X6_C2C_ALLREDUCE", "0", 1);
        grp.refresh_c2c_topology(false);
        ASSERT_TRUE(!grp.c2c_allreduce_ready());
        ::unsetenv("CV84X6_C2C_ALLREDUCE");

        // Unidirectional broken link falls back safely
        g_mock_c2c.bidir_valid = false;
        grp.refresh_c2c_topology(false);
        ASSERT_TRUE(!grp.c2c_allreduce_ready());

        // tpuRtSetupTopology failure falls back safely
        g_mock_c2c.bidir_valid = true;
        g_mock_c2c.setup_status = 1;
        grp.refresh_c2c_topology(false);
        ASSERT_TRUE(!grp.c2c_allreduce_ready());
    }
    driver.verify();

    // 2. Partial 2-core slice -> C2C disabled cleanly
    {
        driver = {};
        driver.multi_ctx = true;
        driver.dev_count = 2;
        g_mock_c2c = {};
        cv84x6::BareRuntime rt0(0, "fw.so", cv84x6::CoreTopology{0, 2});
        cv84x6::BareRuntime rt1(1, "fw.so", cv84x6::CoreTopology{0, 2});
        cv84x6::MultiDeviceGroup grp({&rt0, &rt1}, false);
        ASSERT_TRUE(!grp.c2c_allreduce_ready());
    }
    driver.verify();
}

TEST_CASE(multi_heap_ion_overflow_and_mask) {
    // 1. parse_ion_heap_mask parsing & validation
    ASSERT_EQ(cv84x6::parse_ion_heap_mask("1"), 1u);
    ASSERT_EQ(cv84x6::parse_ion_heap_mask("2"), 2u);
    ASSERT_EQ(cv84x6::parse_ion_heap_mask(" 3 "), 3u);
    ASSERT_EQ(cv84x6::parse_ion_heap_mask("0x3"), 3u);
    ASSERT_EQ(cv84x6::parse_ion_heap_mask("0X02"), 2u);
    for (const char* bad : {"", "   ", "0", "0x0", "-1", "0x", "abc", "0x100000000"}) {
        bool threw = false;
        try { (void)cv84x6::parse_ion_heap_mask(bad); } catch (const std::invalid_argument&) { threw = true; }
        ASSERT_TRUE(threw);
    }

    // 2. Default multi-heap (heap 0 TPU preferred, transparent overflow to heap 1 VPP)
    driver = {};
    driver.dev_count = 1;
    driver.allow_dma = true;
    {
        cv84x6::BareRuntime rt(0, "fw.so", cv84x6::CoreTopology{0, 4});
        ASSERT_EQ(rt.total_ion_heaps(), 2u);
        ASSERT_EQ(rt.ion_heap_mask(), 3u);

        std::vector<cv84x6::IonHeapStat> heaps;
        ASSERT_TRUE(rt.query_ion_heaps(heaps));
        ASSERT_EQ(heaps.size(), 2u);
        ASSERT_EQ(heaps[0].heap_id, 0u);
        ASSERT_EQ(heaps[0].total_bytes, 24ULL << 30);
        ASSERT_EQ(heaps[1].heap_id, 1u);
        ASSERT_EQ(heaps[1].total_bytes, 4ULL << 30);

        size_t free_b = 0, total_b = 0;
        ASSERT_TRUE(rt.query_ion_memory(free_b, total_b));
        ASSERT_EQ(total_b, 28ULL << 30);

        auto b0 = rt.alloc_ion(4096);
        ASSERT_EQ(b0.heap_id(), 0);

        // Exhaust heap 0 -> must transparently overflow to heap 1 (VPP)
        driver.heap_oom[0] = true;
        auto b1 = rt.alloc_ion(4096);
        ASSERT_EQ(b1.heap_id(), 1);
        ASSERT_TRUE(driver.heap_alloc_counts[1] >= 1u);

        // Exhaust both heaps -> must throw cleanly
        driver.heap_oom[1] = true;
        bool oom_threw = false;
        try { (void)rt.alloc_ion(4096); } catch (const std::runtime_error&) { oom_threw = true; }
        ASSERT_TRUE(oom_threw);
    }
    driver.verify();

    // 3. Explicit CV84X6_ION_HEAP_MASK=2 routes allocations & queries exclusively to heap 1 (VPP)
    driver = {};
    driver.dev_count = 1;
    driver.allow_dma = true;
    ::setenv("CV84X6_ION_HEAP_MASK", "2", 1);
    {
        cv84x6::BareRuntime rt(0, "fw.so", cv84x6::CoreTopology{0, 4});
        ASSERT_EQ(rt.ion_heap_mask(), 2u);
        size_t free_b = 0, total_b = 0;
        ASSERT_TRUE(rt.query_ion_memory(free_b, total_b));
        ASSERT_EQ(total_b, 4ULL << 30);
        auto bv = rt.alloc_ion(4096);
        ASSERT_EQ(bv.heap_id(), 1);
        ASSERT_EQ(driver.heap_alloc_counts[0], 0u);
        ASSERT_TRUE(driver.heap_alloc_counts[1] >= 1u);
    }
    ::unsetenv("CV84X6_ION_HEAP_MASK");
    driver.verify();
}

TEST_CASE(c2c_topology_4chip_switch_cascade_and_faults) {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "cv84x6_c2c_probe_4chip_test";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    for (int d = 0; d < 4; ++d) {
        std::ofstream(tmp_dir / ("chip" + std::to_string(d) + ".ini")) << "[system_if]\n";
    }
    struct EnvRestore {
        fs::path dir;
        ~EnvRestore() {
            ::unsetenv("TPU_C2C_INI_DIR");
            ::unsetenv("CV84X6_C2C_ALLREDUCE");
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } restore{tmp_dir};

    ::setenv("TPU_C2C_INI_DIR", tmp_dir.c_str(), 1);
    ::unsetenv("CV84X6_C2C_ALLREDUCE");

    // 1. Quad PCIe Switch (4x4 all-to-all 1-hop) & Quad PCIe Cascade (0<->1<->2<->3) + broken mid link
    {
        driver = {};
        driver.multi_ctx = true;
        driver.dev_count = 4;
        driver.dev_soc_mode = {0, 0, 0, 0};
        driver.dev_bdf = {0x100, 0x200, 0x300, 0x400};
        g_mock_c2c = {};
        g_mock_c2c.mode = MockC2cState::Mode::QuadSwitch;

        cv84x6::BareRuntime rt0(0, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::BareRuntime rt1(1, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::BareRuntime rt2(2, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::BareRuntime rt3(3, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::MultiDeviceGroup grp({&rt0, &rt1, &rt2, &rt3}, /*force_host_xfer=*/false);

        ASSERT_TRUE(grp.c2c_allreduce_ready());
        ASSERT_TRUE(grp.c2c_status().topology_kind == cv84x6::C2cTopologyKind::QuadSwitch);
        ASSERT_EQ(grp.c2c_status().max_hops, 1u);
        ASSERT_EQ(grp.c2c_status().direct_link_count, 12u);
        for (size_t r = 0; r < 4u; ++r) {
            auto sc = grp.sccl_info(r);
            ASSERT_TRUE(sc.enabled());
            ASSERT_EQ(sc.chip_num, 4u);
            ASSERT_EQ(sc.rank, static_cast<uint32_t>(r));
            ASSERT_EQ(sc.sccl_algo, 0u);
        }

        // Switch topology to QuadCascade -> 3-hop chain, sccl_algo == 1
        g_mock_c2c.mode = MockC2cState::Mode::QuadCascade;
        grp.refresh_c2c_topology(false);
        ASSERT_TRUE(grp.c2c_allreduce_ready());
        ASSERT_TRUE(grp.c2c_status().topology_kind == cv84x6::C2cTopologyKind::QuadCascade);
        ASSERT_EQ(grp.c2c_status().max_hops, 3u);
        ASSERT_EQ(grp.c2c_status().hop_matrix[0][3], 3u);
        ASSERT_EQ(grp.c2c_status().hop_matrix[3][0], 3u);
        ASSERT_EQ(grp.c2c_status().direct_link_count, 6u);
        for (size_t r = 0; r < 4u; ++r) {
            auto sc = grp.sccl_info(r);
            ASSERT_TRUE(sc.enabled());
            ASSERT_EQ(sc.chip_num, 4u);
            ASSERT_EQ(sc.rank, static_cast<uint32_t>(r));
            ASSERT_EQ(sc.sccl_algo, 1u);
        }

        // Break middle link 1<->2 -> must gracefully fall back (available == false)
        g_mock_c2c.mode = MockC2cState::Mode::QuadBrokenMid;
        grp.refresh_c2c_topology(false);
        ASSERT_TRUE(!grp.c2c_allreduce_ready());
        ASSERT_TRUE(grp.c2c_status().topology_kind == cv84x6::C2cTopologyKind::None);

        // Missing chip3.ini -> must gracefully fall back
        g_mock_c2c.mode = MockC2cState::Mode::QuadSwitch;
        fs::remove(tmp_dir / "chip3.ini", ec);
        grp.refresh_c2c_topology(false);
        ASSERT_TRUE(!grp.c2c_allreduce_ready());

        // 4-chip Host-staging AllReduce DMA fault injection on rank 2 -> clean exception, zero leak
        std::vector<cv84x6::IonBuffer> bufs;
        bufs.push_back(rt0.alloc_ion(4096));
        bufs.push_back(rt1.alloc_ion(4096));
        bufs.push_back(rt2.alloc_ion(4096));
        bufs.push_back(rt3.alloc_ion(4096));
        cv84x6::IonBuffer* ptrs[4] = {&bufs[0], &bufs[1], &bufs[2], &bufs[3]};
        size_t offs[4] = {0, 0, 0, 0};
        cv84x6::DeviceLink link;
        driver.fail_dma_dev = 2;
        bool dma_threw = false;
        try {
            (void)link.allreduce_bf16_sum(ptrs, offs, 4u, 64u);
        } catch (const std::runtime_error&) {
            dma_threw = true;
        }
        driver.fail_dma_dev = -1;
        ASSERT_TRUE(dma_threw);
    }
    driver.verify();
}

TEST_CASE(pcie_ion_slab_avoids_fd_exhaustion_and_coalesces) {
    // Simulates dual-chip PCIe EP (supports_mmap=false) under strict kernel dma-buf fd cap
    // (max_live_allocs = 24), exercising 64-layer non-fused TP=2 C2C=0 plans across multiple
    // KV buckets (516 simultaneous small command allocations + bucket eviction & reuse).
    driver = {};
    driver.multi_ctx = true;
    driver.allow_dma = true;
    driver.allow_memset = true;
    driver.dev_count = 2;
    driver.dev_soc_mode = {0, 0, 0, 0};
    driver.max_live_allocs = 24u;
    {
        cv84x6::BareRuntime rt0(0, "fw.so", cv84x6::CoreTopology{0, 4});
        cv84x6::BareRuntime rt1(1, "fw.so", cv84x6::CoreTopology{0, 4});
        ASSERT_TRUE(!rt0.supports_mmap() && !rt1.supports_mmap());

        // Allocate 2 full 64-layer TP=2 plans simultaneously: 2 ranks * 2 plans * 129 cmds = 516 buffers!
        auto alloc_plan_cmds = [](cv84x6::BareRuntime& rt, uint8_t tag) {
            std::vector<cv84x6::IonBuffer> cmds;
            cmds.reserve(129);
            for (size_t i = 0; i < 64; ++i) {
                auto a = rt.alloc_ion(64u * 1024u);
                std::vector<uint8_t> pa(4096, static_cast<uint8_t>(tag ^ (i * 3u + 1u)));
                a.upload(pa.data(), pa.size(), 4096);
                cmds.push_back(std::move(a));

                auto f = rt.alloc_ion(32u * 1024u);
                std::vector<uint8_t> pf(4096, static_cast<uint8_t>(tag ^ (i * 5u + 2u)));
                f.upload(pf.data(), pf.size(), 0);
                cmds.push_back(std::move(f));
            }
            cmds.push_back(rt.alloc_ion(48u * 1024u));
            return cmds;
        };

        auto p0_r0 = alloc_plan_cmds(rt0, 0x10);
        auto p0_r1 = alloc_plan_cmds(rt1, 0x20);
        auto p1_r0 = alloc_plan_cmds(rt0, 0x30);
        auto p1_r1 = alloc_plan_cmds(rt1, 0x40);

        // Raw driver allocations must stay tiny despite 516 live IonBuffers
        ASSERT_TRUE(driver.multi_mem.size() <= 8u);

        // Verify slice isolation, bit-exact readback, and D2D copy across sub-allocated slices
        std::vector<uint8_t> rd(4096, 0);
        for (size_t i = 0; i < 64; ++i) {
            p0_r0[2 * i].download(rd.data(), rd.size(), 4096);
            ASSERT_EQ(rd[0], static_cast<uint8_t>(0x10 ^ (i * 3u + 1u)));
            ASSERT_EQ(rd[4095], static_cast<uint8_t>(0x10 ^ (i * 3u + 1u)));
            p1_r1[2 * i + 1].download(rd.data(), rd.size(), 0);
            ASSERT_EQ(rd[0], static_cast<uint8_t>(0x40 ^ (i * 5u + 2u)));
        }

        // Cross-slice D2D copy within the same slab chunk must honor both src & dst slab offsets
        p0_r0[1].copy_from(p0_r0[0], 4096, 4096, 4096);
        p0_r0[1].download(rd.data(), rd.size(), 4096);
        ASSERT_EQ(rd[0], static_cast<uint8_t>(0x10 ^ 1u));
        // Neighboring slice [0, 4096) in p0_r0[1] must remain untouched
        p0_r0[1].download(rd.data(), rd.size(), 0);
        ASSERT_EQ(rd[0], static_cast<uint8_t>(0x10 ^ 2u));

        // Zeroing one slice must NOT disturb its neighbor
        p0_r0[0].zero_range(4096, 4096);
        p0_r0[0].download(rd.data(), rd.size(), 4096);
        ASSERT_EQ(rd[0], 0u);
        p0_r0[1].download(rd.data(), rd.size(), 0);
        ASSERT_EQ(rd[0], static_cast<uint8_t>(0x10 ^ 2u));

        // Evict plan 0 (simulating KV bucket switch) and verify freed slices coalesce into a larger block
        const size_t allocs_before = driver.allocations;
        p0_r0.clear();
        p0_r1.clear();
        auto big_coalesced = rt0.alloc_ion(512u * 1024u);
        ASSERT_EQ(driver.allocations, allocs_before); // Reused coalesced space from existing slab!
        std::vector<uint8_t> pb(4096, 0xAB);
        big_coalesced.upload(pb.data(), pb.size(), 0);
        big_coalesced.download(rd.data(), rd.size(), 0);
        ASSERT_EQ(rd[0], 0xABu);
    }
    driver.verify();
}

TEST_CASE(pcie_ion_slab_tight_ddr_fallback_and_heap_mask) {
    driver = {};
    driver.multi_ctx = true;
    driver.allow_dma = true;
    driver.dev_count = 1;
    driver.dev_soc_mode = {0, 0, 0, 0};
    // Simulate < 32 MiB free DDR: 32 MiB slab chunk alloc fails, must fall back to exact 64 KiB direct alloc!
    driver.max_single_alloc_bytes = 256u * 1024u;
    {
        cv84x6::BareRuntime rt(0, "fw.so", cv84x6::CoreTopology{0, 4});
        auto b0 = rt.alloc_ion(64u * 1024u);
        ASSERT_TRUE(b0.valid() && b0.heap_id() == 0);
        std::array<uint8_t, 64> pat{};
        pat.fill(0x5C);
        b0.upload(pat.data(), pat.size(), 128);
        std::array<uint8_t, 64> out{};
        b0.download(out.data(), out.size(), 128);
        ASSERT_TRUE(pat == out);

        // Heap 0 OOM -> must overflow to heap 1 cleanly on PCIe EP too
        driver.heap_oom[0] = true;
        auto b1 = rt.alloc_ion(64u * 1024u);
        ASSERT_TRUE(b1.valid() && b1.heap_id() == 1);
    }
    driver.verify();
}

TEST_CASE(ion_zero_range_drains_inflight_before_device_memset) {
    driver = {};
    driver.multi_ctx = true;
    driver.allow_dma = true;
    driver.allow_memset = true;
    driver.allow_launch = true;
    driver.dev_count = 1;
    driver.dev_soc_mode = {0, 0, 0, 0};
    {
        cv84x6::BareRuntime rt(0, "fw.so", cv84x6::CoreTopology{0, 4});
        auto buf = rt.alloc_ion(8192);
        std::vector<uint8_t> dirty(8192, 0x7F);
        buf.upload(dirty.data(), dirty.size(), 0);

        cv84x6::MultiFullnetRequest req;
        req.num_cores = 4;
        for (uint32_t c = 0; c < 4; ++c) {
            req.bdc_cmd_addrs[c] = 0x10000ULL + c * 4096ULL;
            req.gdma_cmd_addrs[c] = 0x20000ULL + c * 4096ULL;
            req.cmd_groups[c].push_back({1, 1, 128, 128});
        }
        rt.launch_async(req);
        const unsigned syncs_before = driver.sync_calls;
        buf.zero_range(0, 4096);
        ASSERT_TRUE(driver.memset_calls >= 1u);
        ASSERT_TRUE(driver.sync_before_memset_count > syncs_before);

        std::vector<uint8_t> out(8192, 0);
        buf.download(out.data(), out.size(), 0);
        ASSERT_EQ(out[0], 0u);
        ASSERT_EQ(out[4095], 0u);
        ASSERT_EQ(out[4096], 0x7Fu);
    }
    driver.verify();
}

TEST_CASE(pcie_ion_slab_concurrent_alloc_release_tsan_safe) {
    driver = {};
    driver.multi_ctx = true;
    driver.allow_dma = true;
    driver.allow_memset = true;
    driver.dev_count = 1;
    driver.dev_soc_mode = {0, 0, 0, 0};
    driver.max_live_allocs = 16;
    {
        cv84x6::BareRuntime rt(0, "fw.so", cv84x6::CoreTopology{0, 4});
        std::atomic<bool> failed{false};
        std::vector<std::thread> threads;
        for (int tid = 0; tid < 4; ++tid) {
            threads.emplace_back([&, tid]() {
                try {
                    for (int iter = 0; iter < 32; ++iter) {
                        const size_t sz = static_cast<size_t>(64 + ((tid * 7 + iter * 13) % 4) * 64) * 1024u;
                        auto a = rt.alloc_ion(sz);
                        auto b = rt.alloc_ion(sz);
                        const uint8_t pat = static_cast<uint8_t>((tid * 31 + iter) | 1);
                        std::vector<uint8_t> src(sz, pat);
                        std::vector<uint8_t> dst(sz, 0);
                        a.upload(src.data(), sz, 0);
                        b.copy_from(a, 0, 0, sz);
                        b.download(dst.data(), sz, 0);
                        if (dst.front() != pat || dst.back() != pat) {
                            failed.store(true);
                            return;
                        }
                        a.zero_range(0, 4096);
                        a.download(dst.data(), 4096, 0);
                        if (dst[0] != 0u || dst[4095] != 0u) {
                            failed.store(true);
                            return;
                        }
                    }
                } catch (...) {
                    failed.store(true);
                }
            });
        }
        for (auto& t : threads) t.join();
        ASSERT_TRUE(!failed.load());
        ASSERT_EQ(driver.multi_mem.size(), 0u);
    }
    driver.verify();
}

TEST_CASE(async_sync_failure_blocks_zero_and_quarantines_ion_slice) {
    driver = {};
    driver.multi_ctx = true;
    driver.allow_dma = true;
    driver.allow_memset = true;
    driver.allow_launch = true;
    driver.dev_count = 1;
    driver.dev_soc_mode = {0, 0, 0, 0};
    {
        cv84x6::BareRuntime rt(0, "fw.so", cv84x6::CoreTopology{0, 4});
        auto buf = rt.alloc_ion(4096);
        std::vector<uint8_t> pat(4096, 0xA5);
        buf.upload(pat.data(), pat.size(), 0);
        const uint64_t addr0 = buf.device_addr();

        cv84x6::MultiFullnetRequest req;
        req.num_cores = 4;
        for (uint32_t c = 0; c < 4; ++c) {
            req.bdc_cmd_addrs[c] = 0x10000ULL + c * 4096ULL;
            req.gdma_cmd_addrs[c] = 0x20000ULL + c * 4096ULL;
            req.cmd_groups[c].push_back({1, 1, 128, 128});
        }

        // 1. Sync failure before zero_range must throw without zeroing or clearing inflight
        driver.fail = Fault::sync;
        rt.launch_async(req);
        bool threw = false;
        try {
            buf.zero_range(0, 4096);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ASSERT_TRUE(threw);
        ASSERT_EQ(driver.memset_calls, 0u);
        ASSERT_TRUE(rt.has_inflight());
        std::vector<uint8_t> readback(4096, 0);
        buf.download(readback.data(), readback.size(), 0);
        ASSERT_EQ(readback[0], 0xA5u);

        // 2. Destroying IonBuffer while sync fails must quarantine (no throw, no address reuse)
        buf = cv84x6::IonBuffer{};
        ASSERT_TRUE(rt.has_inflight());
        auto next_buf = rt.alloc_ion(4096);
        ASSERT_TRUE(next_buf.device_addr() != addr0);

        // 3. Subsequent successful sync drains inflight and reclaims quarantined slices
        driver.fail = Fault::none;
        const unsigned syncs_before = driver.sync_calls;
        rt.sync();
        ASSERT_TRUE(driver.sync_calls > syncs_before);
        ASSERT_TRUE(!rt.has_inflight());

        // 4. Success path does not issue redundant extra sync when idle
        const unsigned idle_syncs = driver.sync_calls;
        next_buf.zero_range(0, 4096);
        ASSERT_EQ(driver.sync_calls, idle_syncs);
    }
    driver.verify();
}

TEST_CASE(physical_device_id_mapping_with_gaps_and_order) {
    // 1. Pure selection helpers with physical device ID gaps
    auto make_dev = [](int id) {
        cv84x6::DeviceInfo d;
        d.dev_id = id;
        return d;
    };
    const std::vector<cv84x6::DeviceInfo> no_zero = {make_dev(1), make_dev(2), make_dev(3)};
    const std::vector<cv84x6::DeviceInfo> mid_gap = {make_dev(0), make_dev(2), make_dev(3)};

    // Default returns all detected indices in order (first entry has physical dev_id=1)
    auto def_nz = cv84x6::select_device_indices(no_zero, std::nullopt);
    ASSERT_EQ(def_nz.size(), 3u);
    ASSERT_EQ(no_zero[def_nz[0]].dev_id, 1);

    // Explicit existing physical ID works; missing physical ID throws std::invalid_argument
    auto pick_1 = cv84x6::select_device_indices(no_zero, 1);
    ASSERT_EQ(pick_1.size(), 1u);
    ASSERT_EQ(no_zero[pick_1[0]].dev_id, 1);
    auto pick_last = cv84x6::select_device_indices(mid_gap, 3);
    ASSERT_EQ(pick_last.size(), 1u);
    ASSERT_EQ(mid_gap[pick_last[0]].dev_id, 3);
    bool missing_threw = false;
    try {
        (void)cv84x6::select_device_indices(no_zero, 0);
    } catch (const std::invalid_argument&) {
        missing_threw = true;
    }
    ASSERT_TRUE(missing_threw);

    // Multi-device selection preserves explicit order (e.g. reverse PP) and rejects gaps
    auto rev = cv84x6::select_multi_device_indices(no_zero, std::string("3,2"));
    ASSERT_EQ(rev.size(), 2u);
    ASSERT_EQ(no_zero[rev[0]].dev_id, 3);
    ASSERT_EQ(no_zero[rev[1]].dev_id, 2);

    auto hole_tp = cv84x6::select_multi_device_indices(no_zero, std::string("1,2"));
    ASSERT_EQ(hole_tp.size(), 2u);
    ASSERT_EQ(no_zero[hole_tp[0]].dev_id, 1);
    ASSERT_EQ(no_zero[hole_tp[1]].dev_id, 2);

    bool mid_missing_threw = false;
    try {
        (void)cv84x6::select_multi_device_indices(mid_gap, std::string("0,1"));
    } catch (const std::invalid_argument&) {
        mid_missing_threw = true;
    }
    ASSERT_TRUE(mid_missing_threw);

    // 2. enumerate_devices() skips unavailable device 0 while keeping true physical dev_ids
    driver = {};
    driver.multi_ctx = true;
    driver.dev_count = 4;
    driver.dev_soc_mode = {0, 0, 0, 0};
    driver.fail_request_dev_mask = (1u << 0u);
    auto detected = cv84x6::enumerate_devices();
    ASSERT_EQ(detected.size(), 3u);
    ASSERT_EQ(detected[0].dev_id, 1);
    ASSERT_EQ(detected[1].dev_id, 2);
    ASSERT_EQ(detected[2].dev_id, 3);
    driver.verify();
}

TEST_CASE(multidevice_group_dual_sync_failure_drains_all_and_noexcept) {
    for (uint32_t mask : {1u, 2u, 3u}) {
        driver = {};
        driver.multi_ctx = true;
        driver.allow_dma = true;
        driver.allow_launch = true;
        driver.dev_count = 2;
        driver.dev_soc_mode = {0, 0, 0, 0};
        {
            cv84x6::BareRuntime rt0(0, "fw.so", cv84x6::CoreTopology{0, 4});
            cv84x6::BareRuntime rt1(1, "fw.so", cv84x6::CoreTopology{0, 4});
            cv84x6::MultiDeviceGroup group({&rt0, &rt1}, /*enable_c2c=*/false);
            cv84x6::MultiFullnetRequest req;
            req.num_cores = 4;
            for (uint32_t c = 0; c < 4; ++c) {
                req.bdc_cmd_addrs[c] = 0x10000ULL + c * 4096ULL;
                req.gdma_cmd_addrs[c] = 0x20000ULL + c * 4096ULL;
                req.cmd_groups[c].push_back({1, 1, 128, 128});
            }

            // 1. sync_all() drains both ranks, throws first error, and marks group faulted
            driver.fail_sync_dev_mask = mask;
            rt0.launch_async(req);
            rt1.launch_async(req);
            const unsigned syncs_before = driver.sync_calls;
            bool threw = false;
            try {
                group.sync_all();
            } catch (const std::runtime_error&) {
                threw = true;
            }
            ASSERT_TRUE(threw);
            ASSERT_TRUE(group.faulted());
            // Both ranks must have been polled even when rank 0 failed first
            ASSERT_TRUE(driver.sync_calls >= syncs_before + 2u);

            // 2. sync_all_noexcept() never throws even when both ranks still fail
            std::string err;
            const bool ok_fail = group.sync_all_noexcept(&err);
            ASSERT_TRUE(!ok_fail);
            ASSERT_TRUE(!err.empty());
            ASSERT_TRUE(group.faulted());

            // 3. Clearing fault injection allows sync_all_noexcept() to succeed
            driver.fail_sync_dev_mask = 0;
            err.clear();
            const bool ok_rec = group.sync_all_noexcept(&err);
            ASSERT_TRUE(ok_rec);
            ASSERT_TRUE(err.empty());
            ASSERT_TRUE(!rt0.has_inflight());
            ASSERT_TRUE(!rt1.has_inflight());
        }
        driver.verify();
    }
}

TEST_CASE(pcie_slab_host_oom_zero_leak_and_noexcept_release) {
    // 1. Inject std::bad_alloc at each heap allocation point during slab creation
    for (size_t fail_at = 1; fail_at <= 8; ++fail_at) {
        driver = {};
        driver.multi_ctx = true;
        driver.allow_dma = true;
        driver.dev_count = 1;
        driver.dev_soc_mode = {0, 0, 0, 0};
        {
            cv84x6::BareRuntime rt(0, "fw.so", cv84x6::CoreTopology{0, 4});
            bool caught_bad_alloc = false;
            try {
                test_fw::AllocationFault fault(fail_at);
                auto buf = rt.alloc_ion(4096);
                (void)buf;
            } catch (const std::bad_alloc&) {
                caught_bad_alloc = true;
            }
            // Regardless of whether allocation succeeded or threw bad_alloc, zero ION leaks
            (void)caught_bad_alloc;
        }
        driver.verify();
    }

    // 2. Inject std::bad_alloc during IonBuffer release/return to slab -> must never terminate
    {
        driver = {};
        driver.multi_ctx = true;
        driver.allow_dma = true;
        driver.dev_count = 1;
        driver.dev_soc_mode = {0, 0, 0, 0};
        {
            cv84x6::BareRuntime rt(0, "fw.so", cv84x6::CoreTopology{0, 4});
            auto a = rt.alloc_ion(4096);
            auto b = rt.alloc_ion(4096);
            auto c = rt.alloc_ion(4096);
            // Release middle slice under immediate OOM (creates split free interval without allocating)
            {
                test_fw::AllocationFault fault(1);
                b = cv84x6::IonBuffer{};
                a = cv84x6::IonBuffer{};
                c = cv84x6::IonBuffer{};
            }
        }
        driver.verify();
    }
}

TEST_CASE(quarantine_recovery_preserves_capacity_under_repeated_oom) {
    // Regression: reclaiming quarantined standalone buffers after a sync failure
    // must not drop pre-reserved quarantine vector capacity (e.g. via swap),
    // otherwise a second sync failure under host OOM calls std::terminate.
    enum class Mode { first, control, slab, mixed, retry };
    const Mode modes[] = {Mode::first, Mode::control, Mode::slab, Mode::mixed, Mode::retry};

    for (Mode mode : modes) {
        driver = {};
        driver.multi_ctx = true;
        driver.allow_dma = true;
        driver.allow_memset = true;
        driver.allow_launch = true;
        driver.dev_count = 1;
        driver.dev_soc_mode = {0, 0, 0, 0};
        {
            cv84x6::BareRuntime rt(0, "fw.so", cv84x6::CoreTopology{0, 4});
            cv84x6::MultiFullnetRequest req;
            req.num_cores = 4;
            for (uint32_t c = 0; c < 4; ++c) {
                req.bdc_cmd_addrs[c] = 0x10000ULL + c * 4096ULL;
                req.gdma_cmd_addrs[c] = 0x20000ULL + c * 4096ULL;
                req.cmd_groups[c].push_back({1, 1, 128, 128});
            }

            constexpr size_t kStandaloneBytes = 5u * 1024u * 1024u;
            constexpr size_t kSlabBytes = 4096u;
            auto a = rt.alloc_ion(mode == Mode::mixed ? kSlabBytes : kStandaloneBytes);
            auto b = rt.alloc_ion(mode == Mode::slab ? kSlabBytes : kStandaloneBytes);

            if (mode != Mode::first) {
                rt.launch_async(req);
                driver.fail = Fault::sync;
                a = cv84x6::IonBuffer{};
                ASSERT_TRUE(rt.has_inflight());
                driver.fail = Fault::none;
                rt.sync_if_inflight();
                ASSERT_TRUE(!rt.has_inflight());
            }

            rt.launch_async(req);
            driver.fail = Fault::sync;
            if (mode != Mode::control) {
                test_fw::AllocationFault fault(1);
                b = cv84x6::IonBuffer{};
            } else {
                b = cv84x6::IonBuffer{};
            }
            ASSERT_TRUE(rt.has_inflight());
            driver.fail = Fault::none;
            rt.sync_if_inflight();
            ASSERT_TRUE(!rt.has_inflight());
        }
        driver.verify();
    }
}

int main() { return test_fw::run_all("runtime fault injection"); }
