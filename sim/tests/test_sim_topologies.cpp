#include "bmlib_runtime.h"
#include "sim_memory.hpp"
#include "cv84x6/runtime.hpp"
#include "sim_topology.hpp"
#include "test_framework.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

extern "C" {
int tpuRtSetupTopology();
int tpuRtGetTopologyV2(cv84x6::sim::SimC2cPortInfoV2Abi** matrix_buf);
int cv84x6_sim_reset_from_env();
size_t cv84x6_sim_get_report_json(char*, size_t);
}

using namespace cv84x6::sim;

namespace {

void configure_topo_env(const char* topo, const char* tier = "32g", const char* poison = "0") {
    ::setenv("CV84X6_SIM_TOPO", topo, 1);
    ::setenv("CV84X6_SIM_MEM_TIER", tier, 1);
    ::setenv("CV84X6_SIM_POISON", poison, 1);
    ::setenv("CV84X6_SIM_CUDA", "0", 1);
    ::unsetenv("TPU_C2C_INI_DIR");
    ASSERT_EQ(cv84x6_sim_reset_from_env(), 0);
}

TEST_CASE(topo_single_soc_tiers_and_heaps) {
    for (const char* tier : {"16g", "32g", "64g"}) {
        configure_topo_env("single_soc", tier, "1");
        int count = 0;
        ASSERT_EQ(bm_dev_getcount(&count), BM_SUCCESS);
        ASSERT_EQ(count, 1);

        bm_handle_t h = nullptr;
        ASSERT_EQ(bm_dev_request(&h, 0), BM_SUCCESS);
        ASSERT_TRUE(h != nullptr);

        struct bm_misc_info misc{};
        ASSERT_EQ(bm_get_misc_info(h, &misc), BM_SUCCESS);
        ASSERT_EQ(misc.pcie_soc_mode, 1);
        ASSERT_EQ(misc.tpu_core_num, 4);

        unsigned int n_heaps = 0;
        ASSERT_EQ(bm_get_gmem_total_heap_num(h, &n_heaps), BM_SUCCESS);
        ASSERT_EQ(n_heaps, 2u);

        bm_heap_stat_byte_t st0{}, st1{};
        ASSERT_EQ(bm_get_gmem_heap_stat_byte_by_id(h, &st0, 0), BM_SUCCESS);
        ASSERT_EQ(bm_get_gmem_heap_stat_byte_by_id(h, &st1, 1), BM_SUCCESS);
        ASSERT_TRUE(st0.mem_total > 0 && st0.mem_avail == st0.mem_total);
        ASSERT_TRUE(st1.mem_total > 0 && st1.mem_avail == st1.mem_total);

        // Allocate on heap 0 and heap 1, verify 0x7FC0 NaN poison and mmap support
        bm_device_mem_u64_t m0{}, m1{};
        ASSERT_EQ(bm_malloc_device_byte_heap_mask_u64(h, &m0, 1, 8192), BM_SUCCESS);
        ASSERT_EQ(bm_malloc_device_byte_heap_mask_u64(h, &m1, 2, 8192), BM_SUCCESS);
        ASSERT_TRUE(bm_mem_get_device_addr_u64(m0) != bm_mem_get_device_addr_u64(m1));

        unsigned long long vaddr = 0;
        ASSERT_EQ(bm_mem_mmap_device_mem_u64(h, &m0, &vaddr), BM_SUCCESS);
        ASSERT_TRUE(vaddr != 0);
        const auto* u16p = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(vaddr));
        ASSERT_EQ(u16p[0], kSimPoisonBf16);
        ASSERT_EQ(u16p[1023], kSimPoisonBf16);
        ASSERT_EQ(bm_mem_unmap_device_mem_u64(h, reinterpret_cast<void*>(static_cast<uintptr_t>(vaddr)), 8192),
                  BM_SUCCESS);

        bm_free_device_u64(h, m0);
        bm_free_device_u64(h, m1);

        // Confirm zero ION leak
        ASSERT_EQ(bm_get_gmem_heap_stat_byte_by_id(h, &st0, 0), BM_SUCCESS);
        ASSERT_EQ(st0.mem_avail, st0.mem_total);
        bm_dev_free(h);
    }
}

TEST_CASE(topo_single_ep_no_mmap) {
    configure_topo_env("single_ep", "32g", "0");
    int count = 0;
    ASSERT_EQ(bm_dev_getcount(&count), BM_SUCCESS);
    ASSERT_EQ(count, 1);

    bm_handle_t h = nullptr;
    ASSERT_EQ(bm_dev_request(&h, 0), BM_SUCCESS);
    struct bm_misc_info misc{};
    ASSERT_EQ(bm_get_misc_info(h, &misc), BM_SUCCESS);
    ASSERT_EQ(misc.pcie_soc_mode, 0);
    ASSERT_TRUE(misc.domain_bdf != 0);

    bm_device_mem_u64_t mem{};
    ASSERT_EQ(bm_malloc_device_byte_u64(h, &mem, 4096), BM_SUCCESS);
    unsigned long long vaddr = 0;
    // PCIe EP strictly disallows mmap
    ASSERT_TRUE(bm_mem_mmap_device_mem_u64(h, &mem, &vaddr) != BM_SUCCESS);

    // Host <-> EP DMA s2d/d2s round-trip must succeed
    std::vector<uint32_t> tx(256, 0x12345678u);
    std::vector<uint32_t> rx(256, 0u);
    ASSERT_EQ(bm_memcpy_s2d_partial_offset_u64(h, mem, tx.data(), 1024, 0), BM_SUCCESS);
    ASSERT_EQ(bm_memcpy_d2s_partial_offset_u64(h, rx.data(), mem, 1024, 0), BM_SUCCESS);
    ASSERT_EQ(rx[0], 0x12345678u);
    ASSERT_EQ(rx[255], 0x12345678u);

    bm_free_device_u64(h, mem);
    bm_dev_free(h);
}

TEST_CASE(ion_ranges_stay_within_the_original_allocation) {
    configure_topo_env("dual_c2c");
    bm_handle_t h{}, peer{};
    ASSERT_EQ(bm_dev_request(&h, 0), BM_SUCCESS);
    ASSERT_EQ(bm_dev_request(&peer, 1), BM_SUCCESS);
    bm_device_mem_u64_t a{}, b{}, other{};
    ASSERT_EQ(bm_malloc_device_byte_u64(h, &a, 13), BM_SUCCESS);
    ASSERT_EQ(bm_malloc_device_byte_u64(h, &b, 4096), BM_SUCCESS);
    ASSERT_EQ(bm_malloc_device_byte_u64(peer, &other, 13), BM_SUCCESS);
    uint8_t v = 42;
    ASSERT_EQ(bm_memcpy_s2d_partial_offset_u64(h, a, &v, 1, 12), BM_SUCCESS);
    ASSERT_EQ(bm_memcpy_d2d_byte_u64(h, b, 0, a, 12, 1), BM_SUCCESS);
    ASSERT_EQ(bm_memcpy_s2d_partial_offset_u64(h, a, &v, 1, 4096), BM_ERR_FAILURE);
    auto bad_size = a;
    const uint64_t too_large = 8192;
    std::memcpy(reinterpret_cast<uint8_t*>(&bad_size) + sizeof(uint64_t), &too_large, sizeof(too_large));
    ASSERT_EQ(bm_memcpy_s2d_partial_offset_u64(h, bad_size, &v, 1, 4096), BM_ERR_FAILURE);
    ASSERT_EQ(bm_memcpy_d2s_partial_offset_u64(h, &v, a, 1, 13), BM_ERR_FAILURE);
    ASSERT_EQ(bm_memcpy_d2d_byte_u64(h, a, 4096, b, 0, 1), BM_ERR_FAILURE);
    ASSERT_EQ(bm_memcpy_d2d_byte_u64(h, b, 0, b, 0ULL - 4096, 1), BM_ERR_FAILURE);
    ASSERT_EQ(bm_mem_flush_partial_device_mem_u64(h, &a, 12, 2), BM_ERR_FAILURE);
    ASSERT_EQ(bm_mem_invalidate_partial_device_mem_u64(h, &a, 13, 1), BM_ERR_FAILURE);
    ASSERT_EQ(bm_memcpy_s2d_partial_offset_u64(peer, a, &v, 1, 0), BM_ERR_FAILURE);
    bm_free_device_u64(peer, a);
    ASSERT_EQ(bm_memcpy_d2s_partial_offset_u64(peer, &v, other, 1, 0), BM_SUCCESS);
    ASSERT_EQ(v, 0u);
    bm_free_device_u64(h, a);
    bm_device_mem_u64_t replacement{};
    ASSERT_EQ(bm_malloc_device_byte_u64(h, &replacement, 13), BM_SUCCESS);
    ASSERT_EQ(bm_mem_get_device_addr_u64(a), bm_mem_get_device_addr_u64(replacement));
    ASSERT_EQ(bm_memcpy_s2d_partial_offset_u64(h, a, &v, 1, 0), BM_ERR_FAILURE);
    bm_free_device_u64(h, a);
    ASSERT_EQ(bm_memcpy_s2d_partial_offset_u64(h, replacement, &v, 1, 0), BM_SUCCESS);
    ASSERT_EQ(bm_set_core_affinity(h, 2, 2), BM_SUCCESS);
    ASSERT_EQ(bm_set_core_affinity(h, std::numeric_limits<int>::max(), 2), BM_ERR_FAILURE);
    bm_free_device_u64(h, replacement);
    bm_free_device_u64(h, b);
    bm_free_device_u64(peer, other);
    bm_dev_free(h);
    bm_dev_free(peer);
}

TEST_CASE(ion_checked_alignment_history_and_mapping) {
    VirtualDeviceSpec spec;
    spec.heaps = {{0, 1ULL << 36, 8192}};
    VirtualIonPool pool(spec, true);
    uint64_t addr = 0;
    uint32_t heap = 0;
    ASSERT_TRUE(!pool.alloc(std::numeric_limits<uint64_t>::max(), 1, addr, heap));
    ASSERT_TRUE(pool.alloc(4097, 1, addr, heap));
    ASSERT_EQ(pool.total_used_bytes(), 8192u);
    uint64_t va = 0;
    ASSERT_TRUE(pool.mmap_addr(addr + 4, va));
    auto* ptr = reinterpret_cast<uint8_t*>(va);
    ASSERT_EQ(ptr[0], 0xc0u);
    ASSERT_TRUE(!pool.unmap_vaddr(ptr, 8192));
    ASSERT_TRUE(pool.unmap_vaddr(ptr, 4093));
    ASSERT_TRUE(!pool.unmap_vaddr(ptr, 4093));
    ASSERT_TRUE(pool.free(addr));
    ASSERT_EQ(pool.total_used_bytes(), 0u);
    for (auto bad : {VirtualHeapSpec{1, (1ULL << 36) + 4096, 8192},
                     VirtualHeapSpec{1, UINT64_MAX - 10, 4096},
                     VirtualHeapSpec{32, 0, 4096}}) {
        spec.heaps.resize(1);
        spec.heaps.push_back(bad);
        bool rejected = false;
        try { VirtualIonPool invalid(spec); }
        catch (const std::invalid_argument&) { rejected = true; }
        ASSERT_TRUE(rejected);
    }
}

TEST_CASE(ion_repeat_detection_beyond_inline_history) {
    VirtualIonPool pool(build_topology_config(SimTopoKind::SingleSoc).devices[0]);
    uint64_t addr = 0;
    uint32_t heap = 0;
    ASSERT_TRUE(pool.alloc(4096, 1, addr, heap));
    uint8_t v = 1;
    for (uint32_t i = 0; i < 24; ++i) {
        bool repeated = true;
        ASSERT_TRUE(pool.write(addr + i, &v, 1, &repeated) && !repeated);
        ASSERT_TRUE(pool.read(addr + i, &v, 1, &repeated) && !repeated);
    }
    for (uint32_t i = 0; i < 24; ++i) {
        bool repeated = false;
        ASSERT_TRUE(pool.flush_range(addr, i, 1, &repeated) && repeated);
        ASSERT_TRUE(pool.invalidate_range(addr, i, 1, &repeated) && repeated);
    }
}

TEST_CASE(topo_dual_c2c_and_dual_pcie) {
    // 1. dual_c2c: bidirectional C2C ports + auto-generated TPU_C2C_INI_DIR
    configure_topo_env("dual_c2c");
    int count = 0;
    ASSERT_EQ(bm_dev_getcount(&count), BM_SUCCESS);
    ASSERT_EQ(count, 2);
    const char* ini_dir = std::getenv("TPU_C2C_INI_DIR");
    ASSERT_TRUE(ini_dir != nullptr && ini_dir[0] != '\0');

    ASSERT_EQ(tpuRtSetupTopology(), 0);
    std::vector<SimC2cPortInfoV2Abi> mat(4);
    ASSERT_EQ(tpuRtGetTopologyV2(reinterpret_cast<SimC2cPortInfoV2Abi**>(mat.data())), 0);
    ASSERT_EQ(mat[0 * 2 + 1].pcie_link_num, 1u);
    ASSERT_TRUE(mat[0 * 2 + 1].send_port[0] >= 0);
    ASSERT_EQ(mat[1 * 2 + 0].pcie_link_num, 1u);
    ASSERT_TRUE(mat[1 * 2 + 0].send_port[0] >= 0);

    // 2. dual_pcie: no C2C link
    configure_topo_env("dual_pcie");
    ASSERT_EQ(bm_dev_getcount(&count), BM_SUCCESS);
    ASSERT_EQ(count, 2);
    ASSERT_EQ(tpuRtGetTopologyV2(reinterpret_cast<SimC2cPortInfoV2Abi**>(mat.data())), 0);
    ASSERT_EQ(mat[0 * 2 + 1].pcie_link_num, 0u);
    ASSERT_EQ(mat[0 * 2 + 1].send_port[0], -1);
}

TEST_CASE(topo_dual_pcie_sw_ep_matrix_ini_and_tiers) {
    // 1. Canonical name and all documented aliases resolve to dual_pcie_sw
    const auto k_canon = parse_topo_kind("dual_pcie_sw");
    ASSERT_EQ(std::string(topo_name(k_canon)), std::string("dual_pcie_sw"));
    ASSERT_TRUE(parse_topo_kind("2c_pcie_sw") == k_canon);
    ASSERT_TRUE(parse_topo_kind("dual_sw") == k_canon);
    ASSERT_TRUE(parse_topo_kind("pcie_sw_2") == k_canon);
    ASSERT_TRUE(parse_topo_kind("DUAL-PCIE-SW") == k_canon);

    // 2. All 3 DDR tiers (16G / 32G / 64G): 2 pure PCIe EPs, mmap disallowed, s2d/d2s + OOM clean
    uint64_t prev_h0_total = 0;
    for (const char* tier : {"16g", "32g", "64g"}) {
        configure_topo_env("dual_pcie_sw", tier, "1");
        int count = 0;
        ASSERT_EQ(bm_dev_getcount(&count), BM_SUCCESS);
        ASSERT_EQ(count, 2);

        const char* ini_dir = std::getenv("TPU_C2C_INI_DIR");
        ASSERT_TRUE(ini_dir != nullptr && ini_dir[0] != '\0');
        ASSERT_TRUE(std::ifstream(std::string(ini_dir) + "/chip0.ini").good());
        ASSERT_TRUE(std::ifstream(std::string(ini_dir) + "/chip1.ini").good());

        for (int d = 0; d < 2; ++d) {
            bm_handle_t h = nullptr;
            ASSERT_EQ(bm_dev_request(&h, d), BM_SUCCESS);
            struct bm_misc_info misc{};
            ASSERT_EQ(bm_get_misc_info(h, &misc), BM_SUCCESS);
            ASSERT_EQ(misc.pcie_soc_mode, 0);
            ASSERT_EQ(misc.a53_enable, 0);
            ASSERT_EQ(misc.tpu_core_num, 4);
            ASSERT_EQ(misc.domain_bdf, (d + 1) * 0x0100);

            unsigned int n_heaps = 0;
            ASSERT_EQ(bm_get_gmem_total_heap_num(h, &n_heaps), BM_SUCCESS);
            ASSERT_EQ(n_heaps, 2u);

            bm_heap_stat_byte_t st0{}, st1{};
            ASSERT_EQ(bm_get_gmem_heap_stat_byte_by_id(h, &st0, 0), BM_SUCCESS);
            ASSERT_EQ(bm_get_gmem_heap_stat_byte_by_id(h, &st1, 1), BM_SUCCESS);
            ASSERT_TRUE(st0.mem_total > 0 && st0.mem_avail == st0.mem_total);
            ASSERT_TRUE(st1.mem_total > 0 && st1.mem_avail == st1.mem_total);
            if (d == 0) {
                ASSERT_TRUE(st0.mem_total > prev_h0_total);
                prev_h0_total = st0.mem_total;
            }

            // PCIe EP strictly disallows mmap; s2d/d2s works cleanly
            bm_device_mem_u64_t mem{};
            ASSERT_EQ(bm_malloc_device_byte_u64(h, &mem, 4096), BM_SUCCESS);
            unsigned long long vaddr = 0;
            ASSERT_TRUE(bm_mem_mmap_device_mem_u64(h, &mem, &vaddr) != BM_SUCCESS);

            std::vector<uint32_t> tx(256, 0xA55A0000u + static_cast<uint32_t>(d));
            std::vector<uint32_t> rx(256, 0u);
            ASSERT_EQ(bm_memcpy_s2d_partial_offset_u64(h, mem, tx.data(), 1024, 0), BM_SUCCESS);
            ASSERT_EQ(bm_memcpy_d2s_partial_offset_u64(h, rx.data(), mem, 1024, 0), BM_SUCCESS);
            ASSERT_EQ(rx[0], tx[0]);
            ASSERT_EQ(rx[255], tx[255]);

            // OOM boundary exceeding total capacity fails cleanly without crash or leak
            bm_device_mem_u64_t oom{};
            ASSERT_EQ(bm_malloc_device_byte_u64(h, &oom, st0.mem_total + st1.mem_total + 4096ULL),
                      BM_ERR_FAILURE);

            bm_free_device_u64(h, mem);
            ASSERT_EQ(bm_get_gmem_heap_stat_byte_by_id(h, &st0, 0), BM_SUCCESS);
            ASSERT_EQ(st0.mem_avail, st0.mem_total);
            bm_dev_free(h);
        }
    }

    // 3. Field-by-field real-silicon 2-chip PCIe Switch C2cPortInfoV2 matrix verification
    configure_topo_env("dual_pcie_sw", "32g", "0");
    ASSERT_EQ(tpuRtSetupTopology(), 0);
    std::vector<SimC2cPortInfoV2Abi> mat(4);
    ASSERT_EQ(tpuRtGetTopologyV2(reinterpret_cast<SimC2cPortInfoV2Abi**>(mat.data())), 0);

    // Diagonal: no self-link
    for (size_t d = 0; d < 2u; ++d) {
        const auto& diag = mat[d * 2u + d];
        ASSERT_EQ(diag.chip_num, 2u);
        ASSERT_EQ(diag.pcie_link_num, 0u);
        ASSERT_EQ(diag.send_port[0], -1);
        ASSERT_EQ(diag.recv_port[0], -1);
    }
    // chip0 -> chip1: src_pcie_id=0, dst_pcie_id=0, send_port=0, recv_port=0
    const auto& e01 = mat[0 * 2 + 1];
    ASSERT_EQ(e01.chip_num, 2u);
    ASSERT_EQ(e01.pcie_link_num, 1u);
    ASSERT_EQ(e01.src_device_id[0], 0u);
    ASSERT_EQ(e01.dst_device_id[0], 1u);
    ASSERT_EQ(e01.src_pcie_id[0], 0u);
    ASSERT_EQ(e01.dst_pcie_id[0], 0u);
    ASSERT_EQ(e01.send_port[0], 0);
    ASSERT_EQ(e01.recv_port[0], 0);

    // chip1 -> chip0: src_pcie_id=0, dst_pcie_id=0, send_port=1, recv_port=1
    const auto& e10 = mat[1 * 2 + 0];
    ASSERT_EQ(e10.chip_num, 2u);
    ASSERT_EQ(e10.pcie_link_num, 1u);
    ASSERT_EQ(e10.src_device_id[0], 1u);
    ASSERT_EQ(e10.dst_device_id[0], 0u);
    ASSERT_EQ(e10.src_pcie_id[0], 0u);
    ASSERT_EQ(e10.dst_pcie_id[0], 0u);
    ASSERT_EQ(e10.send_port[0], 1);
    ASSERT_EQ(e10.recv_port[0], 1);

    // Cross-check with runtime C2C topology analyzer
    const auto st = cv84x6::analyze_c2c_topology_matrix(
        reinterpret_cast<const cv84x6::C2cPortInfoV2Abi*>(mat.data()), 2u, {0, 1});
    ASSERT_TRUE(st.available);
    ASSERT_EQ(st.max_hops, 1u);
    ASSERT_EQ(st.direct_link_count, 2u);
    ASSERT_EQ(st.port_0_to_1, 0);
    ASSERT_EQ(st.port_1_to_0, 1);

    // 4. Isolated VirtualC2cIniDir generation and cleanup
    VirtualC2cIniDir ini;
    const auto cfg = build_topology_config(k_canon);
    ASSERT_TRUE(cfg.any_c2c_enabled());
    ASSERT_EQ(cfg.route(0, 1).hop_count, 1u);
    ASSERT_EQ(cfg.route(1, 0).hop_count, 1u);
    ASSERT_TRUE(ini.setup(cfg, /*force_override=*/true));
    const std::string dir = ini.dir_path();
    ASSERT_TRUE(std::ifstream(dir + "/chip0.ini").good());
    ASSERT_TRUE(std::ifstream(dir + "/chip1.ini").good());
    ini.cleanup();
    ASSERT_TRUE(!std::ifstream(dir + "/chip0.ini").good());
    ASSERT_TRUE(!std::ifstream(dir + "/chip1.ini").good());
}

TEST_CASE(topo_invalid_column_cannot_alias_the_next_row) {
    const auto topo = build_topology_config(SimTopoKind::DualC2c);
    for (size_t id : {topo.num_devices(), SIZE_MAX}) {
        bool bad_route = false, bad_port = false;
        try { (void)topo.route(id, 0); } catch (const std::out_of_range&) { bad_route = true; }
        try { (void)topo.c2c_entry(0, id); } catch (const std::out_of_range&) { bad_port = true; }
        ASSERT_TRUE(bad_route && bad_port);
    }
}

TEST_CASE(topo_ini_isolation_and_cleanup) {
    configure_topo_env("single_soc");
    VirtualC2cIniDir a, b;
    const auto cfg = build_topology_config(SimTopoKind::DualC2c);
    ASSERT_TRUE(a.setup(cfg));
    const auto dir = a.dir_path();
    ASSERT_TRUE(std::ifstream(dir + "/chip1.ini").good());
    ASSERT_TRUE(b.setup(cfg, true));
    ASSERT_TRUE(b.dir_path() != dir);
    b.cleanup();
    ASSERT_EQ(std::string(std::getenv("TPU_C2C_INI_DIR")), dir);
    ::setenv("TPU_C2C_INI_DIR", "external-override", 1);
    a.cleanup();
    ASSERT_TRUE(!std::ifstream(dir + "/chip1.ini").good());
    const char* current = std::getenv("TPU_C2C_INI_DIR");
    ASSERT_TRUE(current && std::string(current) == "external-override");
    ::unsetenv("TPU_C2C_INI_DIR");
}

TEST_CASE(module_tokens_belong_to_one_handle_and_expire) {
    configure_topo_env("dual_c2c");
    bm_handle_t a{}, b{};
    ASSERT_EQ(bm_dev_request(&a, 0), BM_SUCCESS);
    ASSERT_EQ(bm_dev_request(&b, 1), BM_SUCCESS);
    const char* name = "sg_api_multi_fullnet";
    auto m = tpu_kernel_load_module_file_key(a, "fw", "key", 3);
    ASSERT_TRUE(m != nullptr);
    ASSERT_EQ(tpu_kernel_get_function(a, m, name), 1);
    ASSERT_EQ(tpu_kernel_get_function(b, m, name), -1);
    ASSERT_EQ(tpu_kernel_free_module(b, m), BM_ERR_FAILURE);
    ASSERT_EQ(tpu_kernel_free_module(a, m), BM_SUCCESS);
    auto replacement = tpu_kernel_load_module_file_key(a, "fw", "key", 3);
    ASSERT_TRUE(m != replacement);
    ASSERT_EQ(tpu_kernel_free_module(a, m), BM_ERR_FAILURE);
    ASSERT_EQ(tpu_kernel_get_function(a, m, name), -1);
    bm_dev_free(a);
    bm_handle_t fresh{};
    ASSERT_EQ(bm_dev_request(&fresh, 0), BM_SUCCESS);
    ASSERT_TRUE(fresh != a);
    ASSERT_EQ(tpu_kernel_get_function(fresh, replacement, name), -1);
    bm_dev_free(a);
    ASSERT_EQ(bm_thread_sync_from_core(fresh, 0), BM_SUCCESS);
    bm_dev_free(fresh);
    bm_dev_free(b);
}

TEST_CASE(async_errors_stay_on_the_submitting_handle) {
    configure_topo_env("single_soc");
    bm_handle_t first{}, second{};
    ASSERT_EQ(bm_dev_request(&first, 0), BM_SUCCESS);
    ASSERT_EQ(bm_dev_request(&second, 0), BM_SUCCESS);
    cv84x6::MultiFullnetRequest req;
    // The wire format is valid but the command addresses are unmapped.
    for (auto& groups : req.cmd_groups) groups.push_back({1, 1, 128, 128});
    auto buf = cv84x6::build_multi_fullnet_payload(req);
    ASSERT_EQ(tpu_kernel_launch_from_multi_cores(first, 1, buf.data(), buf.size(), 1, 4), BM_SUCCESS);
    ASSERT_EQ(bm_thread_sync_from_core(second, 0), BM_SUCCESS);
    ASSERT_EQ(bm_thread_sync_from_core(first, 0), BM_ERR_FAILURE);
    ASSERT_EQ(bm_thread_sync_from_core(first, 0), BM_SUCCESS);
    bm_dev_free(first);
    bm_dev_free(second);
}

TEST_CASE(reset_retires_handles_and_interrupts_missing_sccl_peer) {
    configure_topo_env("dual_c2c");
    bm_handle_t old{};
    ASSERT_EQ(bm_dev_request(&old, 0), BM_SUCCESS);
    cv84x6::MultiFullnetRequest req;
    req.sccl = {2, 0, 0, 0};
    req.cdma_cmd_addrs[0] = 4096;
    req.cdma_cmd_nums[0] = 1;
    for (auto& groups : req.cmd_groups) groups.push_back({1, 1, 128, 128});
    bm_device_mem_u64_t mem{};
    ASSERT_EQ(bm_malloc_device_byte_u64(old, &mem, 16), BM_SUCCESS);
    req.sccl.chip_map_start = 1;
    auto invalid = cv84x6::build_multi_fullnet_payload(req);
    ASSERT_EQ(tpu_kernel_launch_from_multi_cores(old, 1, invalid.data(), invalid.size(), 1, 4), BM_ERR_FAILURE);
    req.sccl.chip_map_start = 0;
    auto buf = cv84x6::build_multi_fullnet_payload(req);
    ASSERT_EQ(tpu_kernel_launch_from_multi_cores(old, 1, buf.data(), buf.size(), 1, 4), BM_SUCCESS);
    bm_free_device_u64(old, mem);
    unsigned char value = 42;
    ASSERT_EQ(bm_memcpy_s2d_partial_offset_u64(old, mem, &value, 1, 0), BM_ERR_FAILURE);
    bm_free_device_u64(old, mem);
    std::atomic<bool> started{false};
    bm_status_t result = BM_SUCCESS;
    std::thread waiter([&] {
        started = true;
        result = bm_thread_sync_from_core(old, 0);
    });
    while (!started.load()) std::this_thread::yield();
    const auto begin = std::chrono::steady_clock::now();
    const int rc = cv84x6_sim_reset_from_env();
    waiter.join();
    ASSERT_EQ(rc, 0);
    ASSERT_TRUE(std::chrono::steady_clock::now() - begin < std::chrono::seconds(5));
    ASSERT_EQ(result, BM_ERR_FAILURE);
    struct bm_misc_info misc{};
    ASSERT_EQ(bm_get_misc_info(old, &misc), BM_ERR_FAILURE);
    bm_dev_free(old);
    bm_handle_t fresh{};
    ASSERT_EQ(bm_dev_request(&fresh, 0), BM_SUCCESS);
    ASSERT_EQ(bm_thread_sync_from_core(fresh, 0), BM_SUCCESS);
    bm_dev_free(fresh);
}

TEST_CASE(concurrent_runtime_calls_during_reset) {
    configure_topo_env("single_soc");
    std::atomic<bool> go{false};
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    for (int i = 0; i < 4; ++i) {
        workers.emplace_back([&, i] {
            while (!go.load()) std::this_thread::yield();
            for (int j = 0; j < 100; ++j) {
                bm_handle_t h{};
                if (bm_dev_request(&h, 0) != BM_SUCCESS) { ++failures; continue; }
                bm_device_mem_u64_t mem{};
                // A reset may retire h between any two calls. A successful
                // round trip must never access another thread's allocation.
                uint32_t a = 1 + 100 * i + j, b = 0;
                if (bm_malloc_device_byte_u64(h, &mem, sizeof(a)) == BM_SUCCESS) {
                    if (bm_memcpy_s2d_partial_offset_u64(h, mem, &a, sizeof(a), 0) == BM_SUCCESS &&
                        bm_memcpy_d2s_partial_offset_u64(h, &b, mem, sizeof(b), 0) == BM_SUCCESS &&
                        b != a) ++failures;
                    bm_free_device_u64(h, mem);
                }
                if (j % 10 == 0 && !cv84x6_sim_get_report_json(nullptr, 0)) ++failures;
                bm_dev_free(h);
            }
        });
    }
    go = true;
    for (int i = 0; i < 10; ++i) {
        if (cv84x6_sim_reset_from_env() != 0) ++failures;
    }
    for (auto& worker : workers) worker.join();
    ASSERT_EQ(failures.load(), 0);
}

TEST_CASE(topo_quad_pcie_sw_and_cascade) {
    // 1. quad_pcie_sw: 4 EPs, 1-hop star switch matrix
    configure_topo_env("quad_pcie_sw");
    int count = 0;
    ASSERT_EQ(bm_dev_getcount(&count), BM_SUCCESS);
    ASSERT_EQ(count, 4);

    std::vector<SimC2cPortInfoV2Abi> mat(16);
    ASSERT_EQ(tpuRtSetupTopology(), 0);
    ASSERT_EQ(tpuRtGetTopologyV2(reinterpret_cast<SimC2cPortInfoV2Abi**>(mat.data())), 0);
    for (int i = 0; i < 4; ++i) {
        bm_handle_t h = nullptr;
        ASSERT_EQ(bm_dev_request(&h, i), BM_SUCCESS);
        struct bm_misc_info misc{};
        ASSERT_EQ(bm_get_misc_info(h, &misc), BM_SUCCESS);
        ASSERT_EQ(misc.pcie_soc_mode, 0);
        ASSERT_EQ(misc.domain_bdf, (i + 1) * 0x0100);
        bm_dev_free(h);

        for (int j = 0; j < 4; ++j) {
            const auto& e = mat[static_cast<size_t>(i * 4 + j)];
            ASSERT_EQ(e.chip_num, 4u);
            if (i == j) {
                ASSERT_EQ(e.pcie_link_num, 0u);
            } else {
                const bool is_cw = (((i + 1) & 3) == j);
                ASSERT_EQ(e.pcie_link_num, 1u);
                ASSERT_EQ(e.send_port[0], is_cw ? 1 : 0);
                ASSERT_EQ(e.recv_port[0], is_cw ? 1 : 0);
            }
        }
    }

    // 2. quad_pcie_cascade: 0 <-> 1 <-> 2 <-> 3 adjacency + multi-hop routing
    configure_topo_env("quad_pcie_cascade");
    ASSERT_EQ(bm_dev_getcount(&count), BM_SUCCESS);
    ASSERT_EQ(count, 4);
    ASSERT_EQ(tpuRtGetTopologyV2(reinterpret_cast<SimC2cPortInfoV2Abi**>(mat.data())), 0);

    const auto cfg = build_topology_config(SimTopoKind::QuadPcieCascade);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const auto& e = mat[static_cast<size_t>(i * 4 + j)];
            const auto& rt = cfg.route(static_cast<size_t>(i), static_cast<size_t>(j));
            const int dist = (i > j) ? (i - j) : (j - i);
            ASSERT_EQ(rt.hop_count, static_cast<uint32_t>(dist));
            if (dist == 1) {
                ASSERT_EQ(e.pcie_link_num, 1u);
                ASSERT_TRUE(e.send_port[0] >= 0);
            } else {
                ASSERT_EQ(e.pcie_link_num, 0u);
                ASSERT_EQ(e.send_port[0], -1);
            }
        }
    }
    ASSERT_EQ(cfg.route(0, 3).path_hops.size(), 3u);
    ASSERT_EQ(cfg.route(0, 3).path_hops[0], 0);
    ASSERT_EQ(cfg.route(0, 3).path_hops[1], 1);
    ASSERT_EQ(cfg.route(0, 3).path_hops[2], 2);
}

TEST_CASE(topo_custom_heap_limits_spill_and_oom) {
    struct EnvRestore {
        ~EnvRestore() {
            ::unsetenv("CV84X6_SIM_HEAP0_MIB");
            ::unsetenv("CV84X6_SIM_HEAP1_MIB");
            cv84x6_sim_reset_from_env();
        }
    } guard;

    // 1. Small heap 0 (1 MiB) + heap 1 (4 MiB): 512 KiB fits heap 0, 2 MiB spills to heap 1 (VPP).
    ::setenv("CV84X6_SIM_HEAP0_MIB", "1", 1);
    ::setenv("CV84X6_SIM_HEAP1_MIB", "4", 1);
    configure_topo_env("single_soc");

    bm_handle_t h = nullptr;
    ASSERT_EQ(bm_dev_request(&h, 0), BM_SUCCESS);
    unsigned int n_heaps = 0;
    ASSERT_EQ(bm_get_gmem_total_heap_num(h, &n_heaps), BM_SUCCESS);
    ASSERT_EQ(n_heaps, 2u);

    bm_heap_stat_byte_t st0{}, st1{};
    ASSERT_EQ(bm_get_gmem_heap_stat_byte_by_id(h, &st0, 0), BM_SUCCESS);
    ASSERT_EQ(bm_get_gmem_heap_stat_byte_by_id(h, &st1, 1), BM_SUCCESS);
    ASSERT_EQ(st0.mem_total, 1ULL << 20);
    ASSERT_EQ(st1.mem_total, 4ULL << 20);

    bm_device_mem_u64_t m0{}, m1{}, m_oom{};
    ASSERT_EQ(bm_malloc_device_byte_u64(h, &m0, 512ULL << 10), BM_SUCCESS);
    ASSERT_EQ(bm_malloc_device_byte_u64(h, &m1, 2ULL << 20), BM_SUCCESS);
    ASSERT_TRUE(bm_mem_get_device_addr_u64(m0) < 0x2000000000ULL);
    ASSERT_TRUE(bm_mem_get_device_addr_u64(m1) >= 0x2000000000ULL);
    // Exceeds remaining space on both heaps -> clean OOM failure without crash.
    ASSERT_EQ(bm_malloc_device_byte_u64(h, &m_oom, 3ULL << 20), BM_ERR_FAILURE);

    bm_free_device_u64(h, m1);
    bm_free_device_u64(h, m0);
    bm_dev_free(h);

    // 2. Heap 1 disabled (CV84X6_SIM_HEAP1_MIB=0): only 1 heap exposed and >1 MiB fails cleanly.
    ::setenv("CV84X6_SIM_HEAP0_MIB", "1", 1);
    ::setenv("CV84X6_SIM_HEAP1_MIB", "0", 1);
    configure_topo_env("single_soc");
    ASSERT_EQ(bm_dev_request(&h, 0), BM_SUCCESS);
    ASSERT_EQ(bm_get_gmem_total_heap_num(h, &n_heaps), BM_SUCCESS);
    ASSERT_EQ(n_heaps, 1u);
    ASSERT_EQ(bm_malloc_device_byte_u64(h, &m_oom, 2ULL << 20), BM_ERR_FAILURE);
    bm_dev_free(h);
}

} // namespace

int main() {
    return test_fw::run_all("test_sim_topologies");
}
