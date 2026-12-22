// Link the real runtime against the CI ABI declarations and this executable's
// own fault points. No mock definitions are linked into the plugin.
#include "cv84x6/runtime.hpp"
#include "bmlib_runtime.h"
#include "test_framework.hpp"

#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

struct bm_context {};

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
    const int idx = (driver.last_dev_id >= 0 && driver.last_dev_id < 4) ? driver.last_dev_id : 0;
    info->pcie_soc_mode = driver.dev_soc_mode[static_cast<size_t>(idx)];
    info->chipid = 0x1694u;
    info->tpu_core_num = 4;
    info->domain_bdf = driver.dev_bdf[static_cast<size_t>(idx)];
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
    driver.sync_before_free_count = driver.sync_calls;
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
    ++driver.sync_calls;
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
    return driver.fail == Fault::lookup ? -1 : kFnMultiFullnet;
}

bm_status_t tpu_kernel_free_module(bm_handle_t h, tpu_kernel_module_t module) {
    driver.handle(h);
    driver.check(driver.module && module == &driver.module && driver.allocations == driver.releases);
    driver.module = false;
    return BM_SUCCESS;
}

bm_status_t bm_mem_mmap_device_mem_u64(bm_handle_t h, bm_device_mem_u64_t*, unsigned long long* ptr) {
    driver.handle(h);
    ++driver.mmap_calls;
    driver.check(!driver.mapped);
    if (driver.fail == Fault::map) return BM_ERR_FAILURE;
    driver.mapped = true;
    *ptr = reinterpret_cast<uintptr_t>(driver.page.data());
    return BM_SUCCESS;
}

bm_status_t bm_mem_unmap_device_mem_u64(bm_handle_t h, void* ptr, unsigned long long) {
    driver.handle(h);
    driver.check(driver.mapped && ptr == driver.page.data());
    driver.sync_before_unmap_count = driver.sync_calls;
    driver.mapped = false;
    return BM_SUCCESS;
}

unsigned long long bm_mem_get_device_addr_u64(bm_device_mem_u64_t m) { return m.opaque[0] * 4096; }

// Unused driver operations fail. The mapped transfer tests also rely on
// the flush and invalidate failures below to exercise stack unwinding.
bm_device_mem_t bm_mem_from_device(unsigned long long, unsigned int) { return {}; }
bm_status_t bm_memset_device(bm_handle_t, int, bm_device_mem_t) { return BM_ERR_FAILURE; }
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
bm_status_t bm_mem_flush_partial_device_mem_u64(bm_handle_t, bm_device_mem_u64_t*, unsigned long long,
                                               unsigned long long) { return BM_ERR_FAILURE; }
bm_status_t bm_mem_invalidate_partial_device_mem_u64(bm_handle_t, bm_device_mem_u64_t*, unsigned long long,
                                                    unsigned long long) { return BM_ERR_FAILURE; }
bm_status_t bm_memcpy_s2d_partial_offset_u64(bm_handle_t h, bm_device_mem_u64_t, void* src, unsigned long long size,
                                             unsigned long long offset) {
    driver.handle(h);
    if (!driver.allow_dma || !src || offset + size > driver.page.size()) return BM_ERR_FAILURE;
    ++driver.s2d_calls;
    std::memcpy(driver.page.data() + offset, src, static_cast<size_t>(size));
    return BM_SUCCESS;
}
bm_status_t bm_memcpy_d2s_partial_offset_u64(bm_handle_t h, void* dst, bm_device_mem_u64_t, unsigned long long size,
                                             unsigned long long offset) {
    driver.handle(h);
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

    ASSERT_EQ(devs[1].dev_id, 1);
    ASSERT_TRUE(devs[1].mode == cv84x6::DeviceMode::PcieEp);
    ASSERT_TRUE(devs[1].is_pcie_ep());
    ASSERT_TRUE(!devs[1].supports_mmap());
    ASSERT_EQ(devs[1].domain_bdf, 0x100);
    ASSERT_EQ(devs[1].heap0_avail_bytes, (24ULL << 30) - (1ULL << 20));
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
    ASSERT_EQ(total_b, 24ULL << 30);
    ASSERT_EQ(free_b, (24ULL << 30) - (1ULL << 20));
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

int main() { return test_fw::run_all("runtime fault injection"); }
