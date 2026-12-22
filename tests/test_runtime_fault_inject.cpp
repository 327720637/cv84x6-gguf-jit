// Link the real runtime against the CI ABI declarations and this executable's
// own fault points. No mock definitions are linked into the plugin.
#include "cv84x6/runtime.hpp"
#include "bmlib_runtime.h"
#include "test_framework.hpp"

#include <array>
#include <limits>
#include <utility>

struct bm_context {};

namespace {

enum class Fault { none, request, affinity, first_alloc, second_alloc, copy, sync, load, lookup, map };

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
    std::array<bool, 8> buffers{};
    std::array<unsigned char, 4096> page{};
    bool mapped = false;

    void check(bool ok) { if (!ok) ++errors; }
    void handle(bm_handle_t h) { check(h == &context && live); }
    void verify() const {
        ASSERT_EQ(errors, 0u);
        ASSERT_EQ(requests, frees);
        ASSERT_EQ(allocations, releases);
        ASSERT_TRUE(!live && !module && !mapped);
    }
} driver;

} // namespace

extern "C" {
bm_status_t bm_dev_request(bm_handle_t* h, int) {
    if (driver.fail == Fault::request) return BM_ERR_FAILURE;
    driver.check(!driver.live);
    driver.live = true;
    ++driver.requests;
    *h = &driver.context;
    return BM_SUCCESS;
}

void bm_dev_free(bm_handle_t h) {
    driver.handle(h);
    driver.check(!driver.module && driver.allocations == driver.releases);
    driver.live = false;
    ++driver.frees;
}

bm_status_t bm_set_core_affinity(bm_handle_t h, int, int) {
    driver.handle(h);
    return driver.fail == Fault::affinity ? BM_ERR_FAILURE : BM_SUCCESS;
}

bm_status_t bm_malloc_device_byte_u64(bm_handle_t h, bm_device_mem_u64_t* mem, unsigned long long) {
    driver.handle(h);
    ++driver.attempts;
    if ((driver.fail == Fault::first_alloc && driver.attempts == 1) ||
        (driver.fail == Fault::second_alloc && driver.attempts == 2)) return BM_ERR_FAILURE;
    const unsigned id = ++driver.allocations;
    driver.buffers.at(id) = true;
    mem->opaque[0] = id;
    return BM_SUCCESS;
}

void bm_free_device_u64(bm_handle_t h, bm_device_mem_u64_t mem) {
    driver.handle(h);
    auto& live = driver.buffers.at(mem.opaque[0]);
    driver.check(live && !driver.mapped);
    live = false;
    ++driver.releases;
}

bm_status_t bm_memcpy_d2d_byte_u64(bm_handle_t h, bm_device_mem_u64_t dst, unsigned long long,
                                  bm_device_mem_u64_t src, unsigned long long, unsigned long long) {
    driver.handle(h);
    driver.check(driver.buffers.at(dst.opaque[0]) && driver.buffers.at(src.opaque[0]));
    return driver.fail == Fault::copy ? BM_ERR_FAILURE : BM_SUCCESS;
}

bm_status_t bm_thread_sync_from_core(bm_handle_t h, int) {
    driver.handle(h);
    return driver.fail == Fault::sync ? BM_ERR_FAILURE : BM_SUCCESS;
}

tpu_kernel_module_t tpu_kernel_load_module_file_key(bm_handle_t h, const char*, const char*, size_t) {
    driver.handle(h);
    driver.check(!driver.module && driver.releases == 2);
    if (driver.fail == Fault::load) return nullptr;
    driver.module = true;
    return &driver.module;
}

tpu_kernel_function_t tpu_kernel_get_function(bm_handle_t h, tpu_kernel_module_t module, const char*) {
    driver.handle(h);
    driver.check(driver.module && module == &driver.module);
    return driver.fail == Fault::lookup ? -1 : 1;
}

bm_status_t tpu_kernel_free_module(bm_handle_t h, tpu_kernel_module_t module) {
    driver.handle(h);
    driver.check(driver.module && module == &driver.module && driver.allocations == driver.releases);
    driver.module = false;
    return BM_SUCCESS;
}

bm_status_t bm_mem_mmap_device_mem_u64(bm_handle_t h, bm_device_mem_u64_t*, unsigned long long* ptr) {
    driver.handle(h);
    driver.check(!driver.mapped);
    if (driver.fail == Fault::map) return BM_ERR_FAILURE;
    driver.mapped = true;
    *ptr = reinterpret_cast<uintptr_t>(driver.page.data());
    return BM_SUCCESS;
}

bm_status_t bm_mem_unmap_device_mem_u64(bm_handle_t h, void* ptr, unsigned long long) {
    driver.handle(h);
    driver.check(driver.mapped && ptr == driver.page.data());
    driver.mapped = false;
    return BM_SUCCESS;
}

unsigned long long bm_mem_get_device_addr_u64(bm_device_mem_u64_t m) { return m.opaque[0] * 4096; }

// Unused driver operations fail. The mapped transfer tests also rely on
// the flush and invalidate failures below to exercise stack unwinding.
bm_device_mem_t bm_mem_from_device(unsigned long long, unsigned int) { return {}; }
bm_status_t bm_memset_device(bm_handle_t, int, bm_device_mem_t) { return BM_ERR_FAILURE; }
bm_status_t bm_get_gmem_total_heap_num(bm_handle_t, unsigned*) { return BM_ERR_FAILURE; }
bm_status_t bm_get_gmem_heap_stat_byte_by_id(bm_handle_t, bm_heap_stat_byte_t*, unsigned) { return BM_ERR_FAILURE; }
bm_status_t bm_mem_flush_partial_device_mem_u64(bm_handle_t, bm_device_mem_u64_t*, unsigned long long,
                                               unsigned long long) { return BM_ERR_FAILURE; }
bm_status_t bm_mem_invalidate_partial_device_mem_u64(bm_handle_t, bm_device_mem_u64_t*, unsigned long long,
                                                    unsigned long long) { return BM_ERR_FAILURE; }
bm_status_t bm_memcpy_s2d_partial_offset_u64(bm_handle_t, bm_device_mem_u64_t, void*, unsigned long long,
                                             unsigned long long) { return BM_ERR_FAILURE; }
bm_status_t bm_memcpy_d2s_partial_offset_u64(bm_handle_t, void*, bm_device_mem_u64_t, unsigned long long,
                                             unsigned long long) { return BM_ERR_FAILURE; }
bm_status_t tpu_kernel_launch_from_multi_cores(bm_handle_t, tpu_kernel_function_t, void*, size_t,
                                              int, int) { return BM_ERR_FAILURE; }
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

int main() { return test_fw::run_all("runtime fault injection"); }
