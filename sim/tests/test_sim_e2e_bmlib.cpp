#include "cv84x6/isa.hpp"
#include "cv84x6/jit_c2c.hpp"
#include "cv84x6/runtime.hpp"
#include "cv84x6/types.hpp"
#include "sim_timing.hpp"
#include "test_framework.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern "C" {
int cv84x6_sim_reset_from_env();
size_t cv84x6_sim_get_report_json(char* buf, size_t cap);
}

using namespace cv84x6;
using namespace cv84x6::sim;

static std::string g_report_cli;

namespace {

void reset_sim(const char* topo, const char* exec_mode, const char* poison = "1") {
    ::setenv("CV84X6_SIM_TOPO", topo, 1);
    ::setenv("CV84X6_SIM_EXEC_MODE", exec_mode, 1);
    ::setenv("CV84X6_SIM_CUDA", "auto", 0);
    ::setenv("CV84X6_SIM_CUDA_THRESHOLD", "0", 1);
    ::setenv("CV84X6_SIM_POISON", poison, 1);
    ::unsetenv("TPU_C2C_INI_DIR");
    ASSERT_EQ(cv84x6_sim_reset_from_env(), 0);
}

// Build a 4-core BF16 matrix multiply + DDR round-trip program (C[16, 32] = A[16, 32] * B[32, 32]^T)
MultiCoreCmdBuffer build_4core_mm2_cmd() {
    MultiCoreCmdBuffer cmd(kCoreNum, 0u);
    constexpr uint32_t M = 16;
    constexpr uint32_t K = 32;
    constexpr uint32_t N_per_core = 8; // 4 cores * 8 = 32 total N
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        auto& s = cmd.core(c);
        // Load A[16, 32] from Tag 4 into LMEM @ 0
        DmaTensorDesc load_a{};
        load_a.src_data_format = DmaFormat::Bf16;
        load_a.stride_enable = 1;
        load_a.src_nsize = 1; load_a.src_csize = M; load_a.src_hsize = 1; load_a.src_wsize = K;
        load_a.dst_nsize = 1; load_a.dst_csize = M; load_a.dst_hsize = 1; load_a.dst_wsize = K;
        load_a.src_nstride = M * K; load_a.src_cstride = K; load_a.src_hstride = K; load_a.src_wstride = 1;
        load_a.dst_nstride = 32; load_a.dst_cstride = 32; load_a.dst_hstride = 32; load_a.dst_wstride = 1;
        load_a.src_addr = make_tagged_addr(4u, 0ULL);
        load_a.dst_addr = make_lmem_dma_addr(0u);
        s.emit_dma_tensor(load_a);

        // Load B_slice[8, 32] from Tag 5 offset c*8*32*2 into LMEM @ 1024
        DmaTensorDesc load_b{};
        load_b.src_data_format = DmaFormat::Bf16;
        load_b.stride_enable = 1;
        load_b.src_nsize = 1; load_b.src_csize = N_per_core; load_b.src_hsize = 1; load_b.src_wsize = K;
        load_b.dst_nsize = 1; load_b.dst_csize = N_per_core; load_b.dst_hsize = 1; load_b.dst_wsize = K;
        load_b.src_nstride = N_per_core * K; load_b.src_cstride = K; load_b.src_hstride = K; load_b.src_wstride = 1;
        load_b.dst_nstride = 32; load_b.dst_cstride = 32; load_b.dst_hstride = 32; load_b.dst_wstride = 1;
        load_b.src_addr = make_tagged_addr(5u, static_cast<uint64_t>(c) * N_per_core * K * 2ULL);
        load_b.dst_addr = make_lmem_dma_addr(1024u);
        s.emit_dma_tensor(load_b);

        // sMM2 NT: C_slice[16, 8] = A[16, 32] * B_slice[8, 32]^T -> LMEM @ 2048
        Mm2Desc mm{};
        mm.tsk_eu_typ = Mm2EuType::NT;
        mm.opt_opd0_prec = TiuPrec::Bf16;
        mm.opt_opd1_prec = TiuPrec::Bf16;
        mm.opt_res0_prec = TiuPrec::Bf16;
        mm.opt_opd2_const = 1;
        mm.res0_c = M; mm.res0_w = N_per_core;
        mm.opd1_c = N_per_core; mm.opd1_w = K;
        mm.opd0_addr = 0u;
        mm.opd1_addr = 1024u;
        mm.res0_addr = 2048u;
        s.emit_mm2(mm);

        // Store C_slice[16, 8] to Tag 6 offset c * 8 * 2 with row stride 32
        DmaTensorDesc store_c{};
        store_c.src_data_format = DmaFormat::Bf16;
        store_c.stride_enable = 1;
        store_c.src_nsize = 1; store_c.src_csize = M; store_c.src_hsize = 1; store_c.src_wsize = N_per_core;
        store_c.dst_nsize = 1; store_c.dst_csize = M; store_c.dst_hsize = 1; store_c.dst_wsize = N_per_core;
        store_c.src_nstride = 16; store_c.src_cstride = 16; store_c.src_hstride = 16; store_c.src_wstride = 1;
        store_c.dst_nstride = M * 32; store_c.dst_cstride = 32; store_c.dst_hstride = 32; store_c.dst_wstride = 1;
        store_c.src_addr = make_lmem_dma_addr(2048u);
        store_c.dst_addr = make_tagged_addr(6u, static_cast<uint64_t>(c) * N_per_core * 2ULL);
        s.emit_dma_tensor(store_c);
    }
    cmd.emit_all_cores_barrier(0);
    cmd.finalize();
    return cmd;
}

TEST_CASE(e2e_single_soc_bare_runtime_full_cuda_and_report_cli) {
    reset_sim("single_soc", "full_cuda", "1");

    BareRuntime rt(0);
    ASSERT_EQ(rt.num_cores(), 4u);
    ASSERT_TRUE(rt.device_mode() == DeviceMode::Soc);

    constexpr uint32_t M = 16, K = 32, N = 32;
    std::vector<uint16_t> A(M * K), B(N * K), C_out(M * N, 0u);
    for (uint32_t i = 0; i < M * K; ++i) A[i] = f32_to_bf16(0.1f * static_cast<float>((i % 7) + 1));
    for (uint32_t i = 0; i < N * K; ++i) B[i] = f32_to_bf16(0.05f * static_cast<float>((i % 5) + 1));

    IonBuffer buf_a = rt.alloc_ion(A.size() * 2);
    IonBuffer buf_b = rt.alloc_ion(B.size() * 2);
    IonBuffer buf_c = rt.alloc_ion(C_out.size() * 2);
    buf_a.upload(A.data(), A.size() * 2);
    buf_b.upload(B.data(), B.size() * 2);

    const auto cmd = build_4core_mm2_cmd();
    auto up = rt.upload_cmd_buffer(cmd);

    MultiFullnetRequest req;
    up.fill_request(req);
    req.inputs.push_back({buf_a.device_addr(), make_tagged_addr(4u, 0), static_cast<uint32_t>(A.size() * 2)});
    req.inputs.push_back({buf_b.device_addr(), make_tagged_addr(5u, 0), static_cast<uint32_t>(B.size() * 2)});
    req.outputs.push_back({buf_c.device_addr(), make_tagged_addr(6u, 0), static_cast<uint32_t>(C_out.size() * 2)});

    rt.launch_sync(req);
    buf_c.download(C_out.data(), C_out.size() * 2);

    // Compare against CPU golden
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                acc += bf16_to_f32(A[i * K + k]) * bf16_to_f32(B[j * K + k]);
            }
            const float got = bf16_to_f32(C_out[i * N + j]);
            ASSERT_NEAR(got, acc, 0.05f);
        }
    }

    // Verify structured JSON report and CLI cv84x6-sim-report
    char jbuf[8192] = {};
    const size_t jlen = cv84x6_sim_get_report_json(jbuf, sizeof(jbuf));
    ASSERT_TRUE(jlen > 100u);
    SimTimingSummary sum;
    std::string perr;
    ASSERT_TRUE(SimTimingEngine::from_json(jbuf, sum, &perr));
    ASSERT_EQ(sum.total_launches, 1u);
    ASSERT_TRUE(sum.total_tiu_flops > 0u);

    if (!g_report_cli.empty()) {
        char path[] = "sim_report_XXXXXX";
        int fd = ::mkstemp(path);
        ASSERT_TRUE(fd >= 0);
        struct Unlink {
            const char* path;
            ~Unlink() { ::unlink(path); }
        } cleanup{path};
        const auto n = ::write(fd, jbuf, std::strlen(jbuf));
        ASSERT_EQ(::close(fd), 0);
        ASSERT_EQ(n, static_cast<ssize_t>(std::strlen(jbuf)));
        auto invoke = [&](std::string option, std::string value) {
            char json[] = "--json";
            char* argv[] = {g_report_cli.data(), json, path, option.data(), value.data(), nullptr};
            pid_t pid = -1;
            ASSERT_EQ(::posix_spawn(&pid, argv[0], nullptr, nullptr, argv, environ), 0);
            int wstatus = 0;
            pid_t rc;
            do { rc = ::waitpid(pid, &wstatus, 0); } while (rc < 0 && errno == EINTR);
            ASSERT_TRUE(rc == pid && WIFEXITED(wstatus));
            return WEXITSTATUS(wstatus);
        };
        ASSERT_EQ(invoke("--lang", "en"), 0);
        ASSERT_EQ(invoke("--prefill-tokens", "-1"), 2);
        ASSERT_EQ(invoke("--decode-tokens", "1x"), 2);
        if (::access("/dev/full", W_OK) == 0) ASSERT_EQ(invoke("--out-json", "/dev/full"), 1);
    }
}

TEST_CASE(e2e_dual_c2c_hardware_cdma_allreduce) {
    reset_sim("dual_c2c", "full_cuda", "1");

    BareRuntime rt0(0);
    BareRuntime rt1(1);
    MultiDeviceGroup grp({&rt0, &rt1}, /*force_host_xfer=*/false);
    ASSERT_TRUE(grp.c2c_allreduce_ready());

    constexpr uint32_t N = 2048; // BF16 elements
    std::vector<uint16_t> in0(N), in1(N), out0(N, 0), out1(N, 0);
    for (uint32_t i = 0; i < N; ++i) {
        in0[i] = f32_to_bf16(static_cast<float>(i % 17) * 0.25f);
        in1[i] = f32_to_bf16(static_cast<float>((i + 5) % 13) * 0.5f);
    }

    IonBuffer d0 = rt0.alloc_ion(N * 2);
    IonBuffer d1 = rt1.alloc_ion(N * 2);
    d0.upload(in0.data(), N * 2);
    d1.upload(in1.data(), N * 2);

    // Emit real CV84X6 hardware C2C BF16 AllReduce stream via src/jit_c2c.cpp
    MultiCoreCmdBuffer cmd0(kCoreNum, 0u), cmd1(kCoreNum, 0u);
    uint16_t msg0 = 0, msg1 = 0;
    uint32_t seq0 = 0, seq1 = 0;
    emit_c2c_allreduce_bf16_2chip(cmd0, 4u, 0ULL, 0ULL, N, msg0, seq0);
    emit_c2c_allreduce_bf16_2chip(cmd1, 4u, 0ULL, 0ULL, N, msg1, seq1);
    cmd0.finalize();
    cmd1.finalize();

    auto up0 = rt0.upload_cmd_buffer(cmd0);
    auto up1 = rt1.upload_cmd_buffer(cmd1);
    IonBuffer cdma0 = rt0.alloc_ion(cmd0.cdma().size());
    IonBuffer cdma1 = rt1.alloc_ion(cmd1.cdma().size());
    cdma0.upload(cmd0.cdma().data(), cmd0.cdma().size());
    cdma1.upload(cmd1.cdma().data(), cmd1.cdma().size());

    MultiFullnetRequest req0, req1;
    up0.fill_request(req0);
    up1.fill_request(req1);
    req0.inputs.push_back({d0.device_addr(), make_tagged_addr(4u, 0), N * 2});
    req1.inputs.push_back({d1.device_addr(), make_tagged_addr(4u, 0), N * 2});
    req0.sccl = ScclInitInfo{2u, 0u, 0u, 0u};
    req1.sccl = ScclInitInfo{2u, 1u, 0u, 0u};
    req0.cdma_cmd_addrs[0] = cdma0.device_addr();
    req0.cdma_cmd_nums[0] = cmd0.cdma().cmd_count();
    req1.cdma_cmd_addrs[0] = cdma1.device_addr();
    req1.cdma_cmd_nums[0] = cmd1.cdma().cmd_count();

    // A bad command on one rank must fail every waiter. The subsequent
    // valid round on the same handles must not inherit that error.
    auto bad = req0;
    bad.cdma_cmd_addrs[0] = 4096;
    rt0.launch_async(bad);
    rt1.launch_async(req1);
    for (auto* rt : {&rt0, &rt1}) {
        bool failed = false;
        try { rt->sync(); } catch (const std::runtime_error&) { failed = true; }
        ASSERT_TRUE(failed);
    }

    grp.parallel_run([&](size_t r) {
        if (r == 0) rt0.launch_sync(req0);
        else rt1.launch_sync(req1);
    });

    d0.download(out0.data(), N * 2);
    d1.download(out1.data(), N * 2);
    for (uint32_t i = 0; i < N; ++i) {
        const uint16_t exp = f32_to_bf16(bf16_to_f32(in0[i]) + bf16_to_f32(in1[i]));
        ASSERT_EQ(out0[i], exp);
        ASSERT_EQ(out1[i], exp);
    }
}

TEST_CASE(e2e_dual_pcie_sw_hardware_cdma_and_host_staging) {
    reset_sim("dual_pcie_sw", "full_cpu", "1");

    BareRuntime rt0(0);
    BareRuntime rt1(1);
    ASSERT_TRUE(rt0.device_mode() == DeviceMode::PcieEp);
    ASSERT_TRUE(rt1.device_mode() == DeviceMode::PcieEp);

    MultiDeviceGroup grp({&rt0, &rt1}, /*force_host_xfer=*/false);
    ASSERT_TRUE(grp.c2c_allreduce_ready());
    ASSERT_EQ(grp.c2c_status().port_0_to_1, 0);
    ASSERT_EQ(grp.c2c_status().port_1_to_0, 1);

    constexpr uint32_t N = 2048;
    std::vector<uint16_t> in0(N), in1(N), out0(N, 0), out1(N, 0);
    for (uint32_t i = 0; i < N; ++i) {
        in0[i] = f32_to_bf16(static_cast<float>(i % 11) * 0.25f);
        in1[i] = f32_to_bf16(static_cast<float>((i + 3) % 9) * 0.5f);
    }

    IonBuffer d0 = rt0.alloc_ion(N * 2);
    IonBuffer d1 = rt1.alloc_ion(N * 2);
    d0.upload(in0.data(), N * 2);
    d1.upload(in1.data(), N * 2);

    // 1. Hardware C2C AllReduce through 2-chip PCIe Switch
    MultiCoreCmdBuffer cmd0(kCoreNum, 0u), cmd1(kCoreNum, 0u);
    uint16_t msg0 = 0, msg1 = 0;
    uint32_t seq0 = 0, seq1 = 0;
    emit_c2c_allreduce_bf16_2chip(cmd0, 4u, 0ULL, 0ULL, N, msg0, seq0);
    emit_c2c_allreduce_bf16_2chip(cmd1, 4u, 0ULL, 0ULL, N, msg1, seq1);
    cmd0.finalize();
    cmd1.finalize();

    auto up0 = rt0.upload_cmd_buffer(cmd0);
    auto up1 = rt1.upload_cmd_buffer(cmd1);
    IonBuffer cdma0 = rt0.alloc_ion(cmd0.cdma().size());
    IonBuffer cdma1 = rt1.alloc_ion(cmd1.cdma().size());
    cdma0.upload(cmd0.cdma().data(), cmd0.cdma().size());
    cdma1.upload(cmd1.cdma().data(), cmd1.cdma().size());

    MultiFullnetRequest req0, req1;
    up0.fill_request(req0);
    up1.fill_request(req1);
    req0.inputs.push_back({d0.device_addr(), make_tagged_addr(4u, 0), N * 2});
    req1.inputs.push_back({d1.device_addr(), make_tagged_addr(4u, 0), N * 2});
    req0.sccl = ScclInitInfo{2u, 0u, 0u, 0u};
    req1.sccl = ScclInitInfo{2u, 1u, 0u, 0u};
    req0.cdma_cmd_addrs[0] = cdma0.device_addr();
    req0.cdma_cmd_nums[0] = cmd0.cdma().cmd_count();
    req1.cdma_cmd_addrs[0] = cdma1.device_addr();
    req1.cdma_cmd_nums[0] = cmd1.cdma().cmd_count();

    grp.parallel_run([&](size_t r) {
        if (r == 0) rt0.launch_sync(req0);
        else rt1.launch_sync(req1);
    });

    d0.download(out0.data(), N * 2);
    d1.download(out1.data(), N * 2);
    for (uint32_t i = 0; i < N; ++i) {
        const uint16_t exp = f32_to_bf16(bf16_to_f32(in0[i]) + bf16_to_f32(in1[i]));
        ASSERT_EQ(out0[i], exp);
        ASSERT_EQ(out1[i], exp);
    }

    // 2. HostStaging (C2C=0) AllReduce on 2x pure EP PCIe Switch (no mmap)
    d0.upload(in0.data(), N * 2);
    d1.upload(in1.data(), N * 2);
    IonBuffer* bufs[2] = {&d0, &d1};
    size_t offs[2] = {0, 0};
    const auto path = grp.link().allreduce_bf16_sum(bufs, offs, 2u, N);
    ASSERT_TRUE(path == TransferPath::HostStaging);
    d0.download(out0.data(), N * 2);
    for (uint32_t i = 0; i < N; ++i) {
        const uint16_t exp = f32_to_bf16(bf16_to_f32(in0[i]) + bf16_to_f32(in1[i]));
        ASSERT_EQ(out0[i], exp);
    }

    // 3. Report JSON preserves topology="dual_pcie_sw" and non-zero CDMA counter
    char jbuf[8192] = {};
    ASSERT_TRUE(cv84x6_sim_get_report_json(jbuf, sizeof(jbuf)) > 100u);
    SimTimingSummary sum{};
    std::string perr;
    ASSERT_TRUE(SimTimingEngine::from_json(jbuf, sum, &perr));
    ASSERT_TRUE(sum.topo == SimTopoKind::DualPcieSw);
    ASSERT_TRUE(sum.total_cdma_cmds > 0u);
}

TEST_CASE(e2e_quad_pcie_sw_and_cascade_device_link_and_timing_only) {
    for (const char* topo : {"quad_pcie_sw", "quad_pcie_cascade"}) {
        reset_sim(topo, "timing_only", "0");
        auto devs = enumerate_devices();
        ASSERT_EQ(devs.size(), 4u);

        BareRuntime rt0(0), rt1(1), rt2(2), rt3(3);
        MultiDeviceGroup grp({&rt0, &rt1, &rt2, &rt3}, /*force_host_xfer=*/true);

        constexpr size_t kElems = 4096;
        std::vector<uint16_t> init_v(kElems, f32_to_bf16(1.5f));
        IonBuffer b0 = rt0.alloc_ion(kElems * 2);
        IonBuffer b1 = rt1.alloc_ion(kElems * 2);
        IonBuffer b2 = rt2.alloc_ion(kElems * 2);
        IonBuffer b3 = rt3.alloc_ion(kElems * 2);
        b0.upload(init_v.data(), kElems * 2);
        b1.upload(init_v.data(), kElems * 2);
        b2.upload(init_v.data(), kElems * 2);
        b3.upload(init_v.data(), kElems * 2);

        IonBuffer* bufs[4] = {&b0, &b1, &b2, &b3};
        size_t offs[4] = {0, 0, 0, 0};
        const auto path = grp.link().allreduce_bf16_sum(bufs, offs, 4u, kElems);
        ASSERT_TRUE(path == TransferPath::HostStaging);

        std::vector<uint16_t> out(kElems, 0);
        b3.download(out.data(), kElems * 2);
        ASSERT_EQ(out[0], f32_to_bf16(6.0f));
        ASSERT_EQ(out[kElems - 1], f32_to_bf16(6.0f));

        // Verify timing_only launch completes cleanly
        const auto cmd = build_4core_mm2_cmd();
        auto up = rt0.upload_cmd_buffer(cmd);
        IonBuffer ba = rt0.alloc_ion(16 * 32 * 2);
        IonBuffer bb = rt0.alloc_ion(32 * 32 * 2);
        IonBuffer bc = rt0.alloc_ion(16 * 32 * 2);
        MultiFullnetRequest req;
        up.fill_request(req);
        req.inputs.push_back({ba.device_addr(), make_tagged_addr(4u, 0), 1024});
        req.inputs.push_back({bb.device_addr(), make_tagged_addr(5u, 0), 2048});
        req.outputs.push_back({bc.device_addr(), make_tagged_addr(6u, 0), 1024});
        rt0.launch_sync(req);
    }
}

TEST_CASE(e2e_quad_pcie_sw_ring_and_cascade_mitm_c2c_allreduce) {
    // End-to-end 4-chip hardware C2C BF16 AllReduce through BareRuntime + MultiDeviceGroup
    // + libcv84x6_sim_bmlib.so with LMEM/ION NaN poison enabled:
    //   1) quad_pcie_sw      -> 6-step Ring Reduce-Scatter + AllGather
    //   2) quad_pcie_cascade -> 3-stage Meet-in-the-Middle (strictly adjacent 0<->1<->2<->3, zero 3<->0 edge)
    // Also exercises back-to-back multi-epoch SCCL launches to guard against barrier re-entry races.
    struct CaseCfg {
        const char* topo;
        C2cTopologyKind expected_kind;
        uint32_t n_elems;
        bool pairs = false;
    };
    const CaseCfg cases[] = {
        {"quad_pcie_sw",      C2cTopologyKind::QuadSwitch,  4096u},
        {"quad_pcie_sw",      C2cTopologyKind::QuadSwitch,  128u, true},
        {"quad_pcie_cascade", C2cTopologyKind::QuadCascade, 4096u},
        {"quad_pcie_cascade", C2cTopologyKind::QuadCascade, 2u}, // n_elems < 4 edge fallback
    };

    for (const auto& tc : cases) {
        reset_sim(tc.topo, "full_cpu", "1");

        BareRuntime rt0(0), rt1(1), rt2(2), rt3(3);
        BareRuntime* rts[4] = {&rt0, &rt1, &rt2, &rt3};
        MultiDeviceGroup grp({&rt0, &rt1, &rt2, &rt3}, /*force_host_xfer=*/false);
        ASSERT_TRUE(grp.c2c_allreduce_ready());
        ASSERT_TRUE(grp.c2c_status().topology_kind == tc.expected_kind);

        const uint32_t N = tc.n_elems;
        std::array<std::vector<uint16_t>, 4> inputs;
        std::vector<IonBuffer> data_bufs;
        std::vector<UploadedCmdBuffer> ups;
        std::vector<IonBuffer> cdma_bufs;
        std::array<MultiFullnetRequest, 4> reqs;

        for (uint32_t r = 0; r < 4u; ++r) {
            inputs[r].resize(N);
            for (uint32_t i = 0; i < N; ++i) {
                inputs[r][i] = f32_to_bf16(0.25f * static_cast<float>(r + 1u) +
                                           0.125f * static_cast<float>(i % 7u));
            }
            data_bufs.push_back(rts[r]->alloc_ion(std::max<size_t>(N * 2u, 64u)));
            data_bufs[r].upload(inputs[r].data(), N * 2u);

            MultiCoreCmdBuffer cmd(kCoreNum, 0u);
            uint16_t msg = 0u;
            uint32_t seq = 0u;
            if (tc.pairs) emit_c2c_allreduce_bf16_2chip(cmd, 4u, 0ULL, 0ULL, N, msg, seq);
            else emit_c2c_allreduce_bf16_nchip(cmd, 4u, r, grp.c2c_status().topology_kind, 4u, 0ULL, 0ULL, N, msg, seq);
            cmd.finalize();

            ups.push_back(rts[r]->upload_cmd_buffer(cmd));
            cdma_bufs.push_back(rts[r]->alloc_ion(std::max<size_t>(cmd.cdma().size(), 128u)));
            cdma_bufs[r].upload(cmd.cdma().data(), cmd.cdma().size());

            ups[r].fill_request(reqs[r]);
            reqs[r].inputs.push_back({data_bufs[r].device_addr(), make_tagged_addr(4u, 0ULL),
                                      static_cast<uint32_t>(std::max<size_t>(N * 2u, 64u))});
            reqs[r].sccl = tc.pairs ? ScclInitInfo{2u, r % 2u, 0u, r & ~1u} : grp.sccl_info(r);
            reqs[r].cdma_cmd_addrs[0] = cdma_bufs[r].device_addr();
            reqs[r].cdma_cmd_nums[0] = cmd.cdma().cmd_count();
        }

        // Cross the old 16-result ring twice, including multiple outstanding
        // launches and alternating enqueue order. Repeated sums scale by 4.
        const unsigned rounds = tc.n_elems < 4 ? 35 : 2;
        for (unsigned i = 0; i < rounds; ++i) {
            for (uint32_t k = 0; k < 4u; ++k) {
                constexpr uint32_t interleaved[] = {0, 2, 1, 3};
                const auto r = tc.pairs ? interleaved[k] : (k + i) % 4;
                rts[r]->launch_async(reqs[r]);
            }
            if (i % 7 == 6 || i + 1 == rounds) grp.sync_all();
        }

        for (uint32_t r = 0; r < 4u; ++r) {
            std::vector<uint16_t> out(N, 0u);
            data_bufs[r].download(out.data(), N * 2u);
            for (uint32_t i = 0; i < N; ++i) {
                if (tc.pairs) {
                    const float pair = bf16_to_f32(inputs[r][i]) + bf16_to_f32(inputs[r ^ 1][i]);
                    ASSERT_EQ(out[i], f32_to_bf16(std::ldexp(pair, rounds - 1)));
                    continue;
                }
                const float exp_f = bf16_to_f32(inputs[0][i]) + bf16_to_f32(inputs[1][i]) +
                                    bf16_to_f32(inputs[2][i]) + bf16_to_f32(inputs[3][i]);
                ASSERT_EQ(out[i], f32_to_bf16(std::ldexp(exp_f, 2 * (rounds - 1))));
            }
        }
    }
}

TEST_CASE(sim_pcie_slab_logical_slice_oob_detected) {
    // PCIe slab sub-allocates small buffers out of a 32 MiB chunk; simulator must still
    // catch GDMA writes that spill past a logical IonBuffer slice into an adjacent slice.
    ::setenv("CV84X6_SIM_CUDA", "0", 1);
    reset_sim("single_ep", "full_cpu", "0");

    BareRuntime rt(0, "sim.so", CoreTopology{0, 1});
    auto a = rt.alloc_ion(4096);
    auto b = rt.alloc_ion(4096);
    ASSERT_TRUE(a.valid() && b.valid());
    // Both buffers are sub-allocated from the same PCIe 32 MiB slab
    ASSERT_EQ(b.device_addr() - a.device_addr(), 4096ULL);

    std::vector<uint8_t> guard_pat(4096, 0x5Au);
    b.upload(guard_pat.data(), guard_pat.size(), 0);

    // 1. In-bounds 4096-byte GDMA write to slice `a` succeeds cleanly
    {
        MultiCoreCmdBuffer cmd(1u, 0u);
        DmaTensorDesc dma{};
        dma.src_data_format = DmaFormat::Bf16;
        dma.stride_enable = 1;
        dma.src_nsize = 1; dma.src_csize = 16; dma.src_hsize = 1; dma.src_wsize = 128; // 4096 B
        dma.dst_nsize = 1; dma.dst_csize = 16; dma.dst_hsize = 1; dma.dst_wsize = 128;
        dma.src_nstride = 128; dma.src_cstride = 128; dma.src_hstride = 128; dma.src_wstride = 1;
        dma.dst_nstride = 2048; dma.dst_cstride = 128; dma.dst_hstride = 128; dma.dst_wstride = 1;
        dma.src_addr = make_lmem_dma_addr(0u);
        dma.dst_addr = make_tagged_addr(4u, 0ULL);
        cmd.core(0).emit_dma_tensor(dma);
        cmd.finalize();

        auto up = rt.upload_cmd_buffer(cmd);
        MultiFullnetRequest req;
        up.fill_request(req);
        req.inputs.push_back({a.device_addr(), make_tagged_addr(4u, 0ULL), 0u});
        rt.launch_async(req);
        rt.sync();
    }

    // 2. Out-of-bounds 8192-byte GDMA write targeting slice `a` (spilling into `b`) MUST fail
    {
        MultiCoreCmdBuffer cmd(1u, 0u);
        DmaTensorDesc dma{};
        dma.src_data_format = DmaFormat::Bf16;
        dma.stride_enable = 1;
        dma.src_nsize = 1; dma.src_csize = 16; dma.src_hsize = 2; dma.src_wsize = 128; // 8192 B > 4096 B
        dma.dst_nsize = 1; dma.dst_csize = 16; dma.dst_hsize = 2; dma.dst_wsize = 128;
        dma.src_nstride = 256; dma.src_cstride = 256; dma.src_hstride = 128; dma.src_wstride = 1;
        dma.dst_nstride = 4096; dma.dst_cstride = 256; dma.dst_hstride = 128; dma.dst_wstride = 1;
        dma.src_addr = make_lmem_dma_addr(0u);
        dma.dst_addr = make_tagged_addr(4u, 0ULL);
        cmd.core(0).emit_dma_tensor(dma);
        cmd.finalize();

        auto up = rt.upload_cmd_buffer(cmd);
        MultiFullnetRequest req;
        up.fill_request(req);
        req.inputs.push_back({a.device_addr(), make_tagged_addr(4u, 0ULL), 0u});
        bool oob_threw = false;
        try {
            rt.launch_async(req);
            rt.sync();
        } catch (const std::runtime_error&) {
            oob_threw = true;
        }
        ASSERT_TRUE(oob_threw);
    }

    // Adjacent slice `b` must remain completely untouched
    std::vector<uint8_t> b_after(4096, 0);
    b.download(b_after.data(), b_after.size(), 0);
    ASSERT_EQ(std::memcmp(b_after.data(), guard_pat.data(), guard_pat.size()), 0);
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && argv[1] && argv[1][0] != '\0') {
        g_report_cli = argv[1];
    }
    return test_fw::run_all("test_sim_e2e_bmlib");
}
