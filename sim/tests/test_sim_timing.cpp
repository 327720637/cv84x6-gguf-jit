#include "cv84x6/isa.hpp"
#include "cv84x6/jit_c2c.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/runtime.hpp"
#include "sim_isa_decode.hpp"
#include "sim_timing.hpp"
#include "test_framework.hpp"

#include <cmath>
#include <cstdio>
#include <limits>

using namespace cv84x6;
using namespace cv84x6::sim;

namespace {

// Build a synthetic 4-core stream with either overlapped (parallel_begin/end) or serialized TIU+GDMA
MultiCoreCmdBuffer build_overlap_test_cmd(bool overlap, uint32_t num_cores) {
    MultiCoreCmdBuffer cmd(num_cores, 0u);
    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& s = cmd.core(c);
        for (int iter = 0; iter < 8; ++iter) {
            if (overlap) s.parallel_begin();

            DmaTensorDesc dma{};
            dma.src_data_format = DmaFormat::Bf16;
            dma.src_nsize = 1; dma.src_csize = 16; dma.src_hsize = 1; dma.src_wsize = 256;
            dma.dst_nsize = 1; dma.dst_csize = 16; dma.dst_hsize = 1; dma.dst_wsize = 256;
            dma.src_addr = make_tagged_addr(kTagUserStart, static_cast<uint64_t>(iter) * 8192u);
            dma.dst_addr = make_lmem_dma_addr(0u);
            s.emit_dma_tensor(dma);

            Mm2Desc mm{};
            mm.tsk_eu_typ = Mm2EuType::NT;
            mm.opt_opd0_prec = TiuPrec::Bf16;
            mm.opt_opd1_prec = TiuPrec::Bf16;
            mm.opt_res0_prec = TiuPrec::Bf16;
            mm.res0_c = 16; mm.res0_w = 128;
            mm.opd1_c = 128; mm.opd1_w = 128;
            mm.opd0_addr = 0; mm.opd1_addr = 16384; mm.res0_addr = 32768;
            s.emit_mm2(mm);

            if (overlap) s.parallel_end();
        }
    }
    if (num_cores > 1u) {
        cmd.emit_all_cores_barrier(0);
    }
    cmd.finalize();
    return cmd;
}

TEST_CASE(timing_tiu_gdma_overlap_and_ddr_contention) {
    const auto prof = load_default_profile();
    const auto topo = build_topology_config(SimTopoKind::SingleSoc);
    SimTimingEngine eng(prof, topo);

    auto run_cmd = [&](const MultiCoreCmdBuffer& cmd) {
        std::array<std::vector<SimDecodedBdc>, kCoreNum> bdc;
        std::array<std::vector<SimDecodedGdma>, kCoreNum> gdma;
        for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
            ASSERT_TRUE(decode_sim_bdc_stream(cmd.core(c).bdc_data(), cmd.core(c).bdc_size(), bdc[c]));
            ASSERT_TRUE(decode_sim_gdma_stream(cmd.core(c).gdma_data(), cmd.core(c).gdma_size(), gdma[c]));
        }
        return eng.simulate_single_chip_launch(0, cmd.num_cores(), bdc, gdma, 1u);
    };

    const auto cmd_serial = build_overlap_test_cmd(false, 4u);
    const auto cmd_overlap = build_overlap_test_cmd(true, 4u);
    const auto s_serial = run_cmd(cmd_serial);
    const auto s_overlap = run_cmd(cmd_overlap);

    // Overlapped TIU + GDMA must complete strictly faster than serialized execution!
    ASSERT_TRUE(s_overlap.total_ms < s_serial.total_ms);
    ASSERT_TRUE(s_overlap.tiu_ms > 0.0);
    ASSERT_TRUE(s_overlap.gdma_ms > 0.0);
    ASSERT_EQ(s_overlap.ddr_bytes, s_serial.ddr_bytes);

    // 1-core vs 4-core DDR bandwidth contention: per-core DDR BW drops when 4 cores contend
    const auto cmd_1c = build_overlap_test_cmd(false, 1u);
    const auto s_1c = run_cmd(cmd_1c);
    ASSERT_TRUE(s_serial.gdma_ms > s_1c.gdma_ms);
}

TEST_CASE(timing_interconnect_all_multi_chip_topologies) {
    const auto prof = load_default_profile();
    const uint64_t bytes = 1024ULL * 1024ULL; // 1 MiB transfer

    // Dual C2C vs Dual PCIe Direct vs Dual PCIe HostStaging
    SimTimingEngine e_c2c(prof, build_topology_config(SimTopoKind::DualC2c));
    SimTimingEngine e_pcie(prof, build_topology_config(SimTopoKind::DualPcie));
    const double t_c2c = e_c2c.record_interconnect_transfer(0, 1, bytes, false, false, 1u);
    const double t_direct = e_pcie.record_interconnect_transfer(0, 1, bytes, true, false, 1u);
    const double t_host = e_pcie.record_interconnect_transfer(0, 1, bytes, false, false, 1u);
    ASSERT_TRUE(t_c2c < t_direct);
    ASSERT_TRUE(t_direct < t_host);

    // Quad PCIe Switch: 4 concurrent flows suffer RC/Switch shared bandwidth contention
    SimTimingEngine e_sw(prof, build_topology_config(SimTopoKind::QuadPcieSw));
    const double t_sw_1flow = e_sw.record_interconnect_transfer(0, 1, bytes, false, false, 1u);
    const double t_sw_4flow = e_sw.record_interconnect_transfer(0, 1, bytes, false, false, 4u);
    ASSERT_TRUE(t_sw_4flow > t_sw_1flow);

    // Quad PCIe Cascade: 3-hop (0 -> 3) latency exceeds 1-hop (0 -> 1) latency
    SimTimingEngine e_cas(prof, build_topology_config(SimTopoKind::QuadPcieCascade));
    const double t_hop1 = e_cas.record_interconnect_transfer(0, 1, bytes, false, false, 1u);
    const double t_hop3 = e_cas.record_interconnect_transfer(0, 3, bytes, false, false, 1u);
    ASSERT_TRUE(t_hop3 > t_hop1);
    // The caller can reuse one set of clocks with different device maps.
    // A single-chip default must never turn a multi-rank collective into a no-op.
    ASSERT_TRUE(e_c2c.record_interconnect_transfer(0, 1, bytes, false, true) > 0);
    const double sw_ar = e_sw.record_interconnect_transfer(0, 1, bytes, false, true);
    ASSERT_TRUE(sw_ar > 0 && e_cas.record_interconnect_transfer(0, 1, bytes, false, true) > sw_ar);
}

TEST_CASE(timing_json_roundtrip_and_bilingual_report) {
    const auto prof = load_default_profile();
    const auto topo = build_topology_config(SimTopoKind::DualC2c);
    SimTimingEngine eng(prof, topo);

    LaunchTimingSample pre{};
    pre.phase = SimPhaseKind::Prefill;
    pre.inferred_tokens = 512u;
    pre.tiu_ms = 24.0;
    pre.gdma_ms = 18.0;
    pre.interconnect_ms = 3.5;
    pre.fw_ms = 0.05;
    pre.host_ms = 0.02;
    pre.bubble_ms = 2.0;
    pre.total_ms = 30.0;
    pre.ddr_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    pre.tiu_flops = 400ULL * 1000ULL * 1000ULL * 1000ULL;
    eng.commit_sample(pre);

    LaunchTimingSample dec{};
    dec.phase = SimPhaseKind::Decode;
    dec.inferred_tokens = 1u;
    dec.tiu_ms = 1.2;
    dec.gdma_ms = 5.5;
    dec.interconnect_ms = 0.4;
    dec.fw_ms = 0.03;
    dec.host_ms = 0.01;
    dec.bubble_ms = 0.3;
    dec.total_ms = 6.2;
    dec.ddr_bytes = 500ULL * 1024ULL * 1024ULL;
    eng.commit_sample(dec);

    eng.set_runtime_meta(SimExecMode::TimingOnly, true, "TestGPU", "pinned_host_tile_streaming",
                         12, 1.5, 256ULL * 1024ULL * 1024ULL);

    const auto sum = eng.summarize();
    ASSERT_NEAR(sum.predicted_prefill_tps, 512.0 / 0.030, 1.0);
    ASSERT_NEAR(sum.predicted_decode_tps, 1.0 / 0.0062, 1.0);

    const std::string js = SimTimingEngine::to_json(sum);
    SimTimingSummary parsed;
    std::string err;
    ASSERT_TRUE(SimTimingEngine::from_json(js, parsed, &err));
    ASSERT_TRUE(parsed.topo == SimTopoKind::DualC2c);
    ASSERT_TRUE(parsed.exec_mode == SimExecMode::TimingOnly);
    ASSERT_EQ(parsed.prefill_tokens, 512u);
    ASSERT_EQ(parsed.decode_tokens, 1u);
    ASSERT_NEAR(parsed.predicted_prefill_tps, sum.predicted_prefill_tps, 1e-2);
    ASSERT_NEAR(parsed.predicted_decode_tps, sum.predicted_decode_tps, 1e-2);

    const std::string rep_zh = SimTimingEngine::format_report(parsed, "zh");
    const std::string rep_en = SimTimingEngine::format_report(parsed, "en");
    ASSERT_TRUE(rep_zh.find("dual_c2c") != std::string::npos);
    ASSERT_TRUE(rep_en.find("Pred Prefill") != std::string::npos);
}

TEST_CASE(timing_silicon_calibration_anchors_and_scaling) {
    // 1. Verify systolic-array sMM2 physical model reproduces all 4 silicon microbenchmark tiles (< 2%)
    const auto soc_prof = load_default_profile(SimTopoKind::SingleSoc, false);
    const auto& tiu = soc_prof.hw.tiu;
    auto rel_err = [](double got, double ref) { return std::abs(got - ref) / ref; };

    const double mac_m1  = (1.0 * 256.0 * 128.0) / tiu.estimate_mm2_cycles(1, 256, 128, false, false);
    const double mac_m16 = (16.0 * 256.0 * 64.0) / tiu.estimate_mm2_cycles(16, 256, 64, false, false);
    const double mac_m64 = (64.0 * 256.0 * 128.0) / tiu.estimate_mm2_cycles(64, 256, 128, false, false);
    const double mac_i8  = (32.0 * 256.0 * 128.0) / tiu.estimate_mm2_cycles(32, 256, 128, false, true);
    ASSERT_TRUE(rel_err(mac_m1,  tiu.mm2_bf16_m1_mac_per_cyc_core)  < 0.02);
    ASSERT_TRUE(rel_err(mac_m16, tiu.mm2_bf16_m16_mac_per_cyc_core) < 0.10); // short K=64 micro-tile (~8.7%)
    ASSERT_TRUE(rel_err(mac_m64, tiu.mm2_bf16_peak_mac_per_cyc_core) < 0.02);
    ASSERT_TRUE(rel_err(mac_i8,  tiu.mm2_int8_mac_per_cyc_core)     < 0.02);

    // 2. Verify JIT-compiled W4A16 M=512 2048x2048 composite kernel matches silicon anchor (< 5.0%)
    Dq2MatMulConfig mm_cfg{};
    mm_cfg.M = 512; mm_cfg.K = 2048; mm_cfg.N = 2048; mm_cfg.group_size = 128; mm_cfg.weight_bits = 4;
    const auto mm_cmd = jit_dq2_matmul_4core(mm_cfg);
    std::array<std::vector<SimDecodedBdc>, kCoreNum> bdc;
    std::array<std::vector<SimDecodedGdma>, kCoreNum> gdma;
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        ASSERT_TRUE(decode_sim_bdc_stream(mm_cmd.core(c).bdc_data(), mm_cmd.core(c).bdc_size(), bdc[c]));
        ASSERT_TRUE(decode_sim_gdma_stream(mm_cmd.core(c).gdma_data(), mm_cmd.core(c).gdma_size(), gdma[c]));
    }
    SimTimingEngine eng_soc(soc_prof, build_topology_config(SimTopoKind::SingleSoc));
    const auto s_soc = eng_soc.simulate_single_chip_launch(0, kCoreNum, bdc, gdma, 1u);
    const double sim_w4_us = (s_soc.total_ms - s_soc.fw_ms - s_soc.host_ms) * 1e3;
    ASSERT_TRUE(rel_err(sim_w4_us, tiu.comp_w4a16_m512_2048_us) < 0.05);

    // 3. Verify SoC vs PCIe EP sustained ratio matches silicon (EP slightly slower than SoC)
    const auto ep_prof = load_default_profile(SimTopoKind::SingleEp, false);
    SimTimingEngine eng_ep(ep_prof, build_topology_config(SimTopoKind::SingleEp));
    const auto s_ep = eng_ep.simulate_single_chip_launch(0, kCoreNum, bdc, gdma, 1u);
    ASSERT_TRUE(s_ep.total_ms > s_soc.total_ms);
    ASSERT_TRUE(s_soc.total_ms / s_ep.total_ms > 0.90);

    // 4. Verify 1c < 2c < 4c sustained aggregate DDR bandwidth monotonicity
    const double bw1 = soc_prof.ddr_aggregate_bw_gbps(1u, 0u, 524288u, false);
    const double bw2 = soc_prof.ddr_aggregate_bw_gbps(2u, 0u, 524288u, false);
    const double bw4 = soc_prof.ddr_aggregate_bw_gbps(4u, 0u, 524288u, false);
    ASSERT_TRUE(bw1 < bw2 && bw2 < bw4);
}

TEST_CASE(timing_tp_c2c0_sync_vs_async_and_host_staging) {
    const auto prof = load_default_profile(SimTopoKind::DualPcie, false);
    const auto topo = build_topology_config(SimTopoKind::DualPcie);

    auto make_pp_sample = [](int dev, double tot_ms) {
        LaunchTimingSample s{};
        s.dev_id = dev;
        s.phase = SimPhaseKind::Prefill;
        s.inferred_tokens = 256u;
        s.anchor_weight_tokens = (dev == 0) ? 256u : 0u;
        s.tiu_ms = tot_ms * 0.8;
        s.gdma_ms = tot_ms * 0.6;
        s.total_ms = tot_ms;
        s.ddr_bytes = 50ULL * 1024ULL * 1024ULL;
        s.tiu_flops = 20ULL * 1000ULL * 1000ULL * 1000ULL;
        return s;
    };

    // 1. Synchronous C2C=0 TP (MoE / Multidomain): both ranks synced before DirectMmapDma AR.
    //    Next launch MUST start strictly AFTER AR finishes (zero fake overlap).
    {
        SimTimingEngine eng(prof, topo);
        eng.notify_device_launch(0);
        eng.notify_device_launch(1);
        eng.commit_sample(make_pp_sample(0, 2.0));
        eng.commit_sample(make_pp_sample(1, 2.0));
        eng.notify_device_sync(0);
        eng.notify_device_sync(1);

        // DirectMmapDma 2 MiB AllReduce: D2S(1) -> INV(0) -> FLUSH(0) -> S2D(1)
        const uint64_t ar_b = 2ULL * 1024ULL * 1024ULL;
        eng.observe_host_transfer(1, SimHostXferKind::D2S, ar_b, true);
        eng.observe_host_transfer(0, SimHostXferKind::Invalidate, ar_b, true);
        eng.observe_host_transfer(0, SimHostXferKind::Flush, ar_b, true);
        eng.observe_host_transfer(1, SimHostXferKind::S2D, ar_b, true);

        eng.notify_device_launch(0);
        eng.notify_device_launch(1);
        eng.commit_sample(make_pp_sample(0, 2.0));
        eng.commit_sample(make_pp_sample(1, 2.0));
        eng.notify_device_sync(0);
        eng.notify_device_sync(1);

        const auto sum_sync = eng.summarize();
        // 2.0ms + ~2.41ms AR + 2.0ms = ~6.41ms (must exceed 5.5ms; no fake hiding!)
        ASSERT_TRUE(sum_sync.prefill_total_ms > 5.5);
        ASSERT_TRUE(sum_sync.interconnect_ms > 2.0);
    }

    // 2. True A/B async overlap (Dense/Hybrid TP C2C=0): launch B async while AR(A) runs.
    //    AR(A) must overlap B (wall time strictly faster than fully synchronous AR).
    {
        SimTimingEngine eng(prof, topo);
        // Chunk A
        eng.notify_device_launch(0);
        eng.notify_device_launch(1);
        eng.commit_sample(make_pp_sample(0, 3.0));
        eng.commit_sample(make_pp_sample(1, 3.0));
        eng.notify_device_sync(0);
        eng.notify_device_sync(1);

        // Launch Chunk B async (inflight=1) then run AR(A) concurrently!
        eng.notify_device_launch(0);
        eng.notify_device_launch(1);
        const uint64_t ar_b = 1024ULL * 1024ULL;
        eng.observe_host_transfer(1, SimHostXferKind::D2S, ar_b, true);
        eng.observe_host_transfer(0, SimHostXferKind::Invalidate, ar_b, true);
        eng.observe_host_transfer(0, SimHostXferKind::Flush, ar_b, true);
        eng.observe_host_transfer(1, SimHostXferKind::S2D, ar_b, true);

        eng.commit_sample(make_pp_sample(0, 3.0));
        eng.commit_sample(make_pp_sample(1, 3.0));
        eng.notify_device_sync(0);
        eng.notify_device_sync(1);

        const auto sum_async = eng.summarize();
        // Chunk A (3.0) + Chunk B (3.0 overlapped with ~1.5ms AR) = ~6.0ms (< 7.0ms serial!)
        ASSERT_TRUE(sum_async.prefill_total_ms < 6.5);
        ASSERT_TRUE(sum_async.interconnect_ms > 1.0);
    }

    // 3. Pure EP HostStaging AR with reversed S2D/FLUSH completion order & multi-tile continuation.
    {
        const auto ep_prof = load_default_profile(SimTopoKind::DualPcie, true);
        const auto ep_topo = build_topology_config(SimTopoKind::DualPcie);
        SimTimingEngine eng(ep_prof, ep_topo);
        eng.notify_device_launch(0);
        eng.notify_device_launch(1);
        eng.commit_sample(make_pp_sample(0, 2.0));
        eng.commit_sample(make_pp_sample(1, 2.0));
        eng.notify_device_sync(0);
        eng.notify_device_sync(1);

        // More than four downloads can be pending. Finish them in reverse
        // size order, with one rank getting ahead of the other.
        uint64_t pending = 0;
        for (unsigned i = 1; i <= 7; ++i) {
            const uint64_t bytes = i * 32768ULL;
            pending += bytes;
            eng.observe_host_transfer(1, SimHostXferKind::D2S, bytes, true);
            eng.observe_host_transfer(0, SimHostXferKind::D2S, bytes, true);
        }
        for (int rank : {0, 1}) {
            for (unsigned i = 7; i > 0; --i) {
                eng.observe_host_transfer(rank, SimHostXferKind::S2D, i * 32768ULL, true);
            }
            ASSERT_EQ(eng.summarize().total_interconnect_bytes, rank == 0 ? 0u : pending);
        }

        // 4 x 256 KiB tiles of a single 1 MiB HostStaging AR (zero launches between tiles)
        const uint64_t tile_b = 256ULL * 1024ULL;
        for (int t = 0; t < 4; ++t) {
            eng.observe_host_transfer(1, SimHostXferKind::D2S, tile_b, true);
            eng.observe_host_transfer(0, SimHostXferKind::D2S, tile_b, true);
            eng.observe_host_transfer(1, SimHostXferKind::S2D, tile_b, true);
            eng.observe_host_transfer(0, SimHostXferKind::S2D, tile_b, true);
        }
        eng.notify_device_launch(0);
        eng.notify_device_launch(1);
        eng.commit_sample(make_pp_sample(0, 2.0));
        eng.commit_sample(make_pp_sample(1, 2.0));

        const auto sum_hs = eng.summarize();
        // 1 MiB HostStaging AR is ~2.5ms (strictly slower than DirectMmapDma ~1.2ms)
        ASSERT_EQ(sum_hs.total_interconnect_bytes, pending + 4 * tile_b);
        ASSERT_TRUE(sum_hs.interconnect_ms > 2.0);
        ASSERT_TRUE(sum_hs.prefill_total_ms > 6.0);
    }
}

TEST_CASE(timing_host_allreduce_charges_the_whole_payload_once) {
    constexpr size_t tile = DeviceLink::kAllReduceChunkElems * sizeof(uint16_t);
    for (auto kind : {SimTopoKind::DualPcie, SimTopoKind::DualPcieSw,
                      SimTopoKind::QuadPcieSw, SimTopoKind::QuadPcieCascade}) {
        const auto topo = build_topology_config(kind, SimMemTier::Mem32G, true);
        const auto prof = load_default_profile(kind, true);
        SimTimingEngine eng(prof, topo);
        auto launch = [&]() {
            for (size_t d = 0; d < topo.num_devices(); ++d) {
                LaunchTimingSample sample{};
                sample.dev_id = static_cast<int>(d);
                sample.tiu_flops = 64;
                sample.total_ms = 1;
                eng.notify_device_launch(sample.dev_id);
                eng.commit_sample(sample);
                eng.notify_device_sync(sample.dev_id);
            }
        };
        auto transfer = [&](size_t bytes) {
            for (size_t d = 0; d < topo.num_devices(); ++d)
                eng.observe_host_transfer(static_cast<int>(d), SimHostXferKind::D2S, bytes, true);
            for (size_t d = topo.num_devices(); d-- > 0;)
                eng.observe_host_transfer(static_cast<int>(d), SimHostXferKind::S2D, bytes, true);
        };
        auto curve = [&](size_t bytes) {
            return prof.hw.interconnect.estimate_host_allreduce_us(bytes, false) * 1e-3;
        };
        launch();
        transfer(tile);
        const double sync = eng.summarize().interconnect_ms - curve(tile);
        ASSERT_TRUE(sync > 0);
        transfer(tile);
        transfer(tile / 2);
        const double span = curve(2 * tile + tile / 2) + sync;
        ASSERT_TRUE(std::abs(eng.summarize().interconnect_ms - span) < 1e-9);
        // A short final tile closes the span, as does the next launch.
        transfer(tile);
        launch();
        transfer(tile);
        ASSERT_TRUE(std::abs(eng.summarize().interconnect_ms - span - 2 * (curve(tile) + sync)) < 1e-9);
        eng.reset();
        launch();
        transfer(tile);
        ASSERT_TRUE(std::abs(eng.summarize().interconnect_ms - curve(tile) - sync) < 1e-9);
    }
}

TEST_CASE(timing_transfer_groups_and_decode_overrides) {
    const auto prof = load_default_profile(SimTopoKind::DualC2c);
    SimTimingEngine eng(prof, build_topology_config(SimTopoKind::DualC2c));
    LaunchTimingSample compute{};
    compute.tiu_flops = 32;
    compute.bdc_cmds = 1;
    compute.tiu_ms = compute.total_ms = 1;
    for (int dev : {0, 1}) {
        compute.dev_id = dev;
        eng.commit_sample(compute);
    }
    const auto automatic = eng.summarize();
    const auto explicit_count = eng.summarize(0, automatic.decode_tokens);
    ASSERT_TRUE(automatic.host_ms > 0);
    ASSERT_EQ(explicit_count.host_ms, automatic.host_ms);
    ASSERT_EQ(explicit_count.decode_total_ms, automatic.decode_total_ms);

    constexpr uint64_t tile = 2u << 20;
    eng.observe_host_transfer(1, SimHostXferKind::D2S, tile, true);
    eng.notify_device_launch(0);
    eng.notify_device_sync(0);
    eng.observe_host_transfer(0, SimHostXferKind::S2D, tile, true);
    ASSERT_EQ(eng.summarize().total_interconnect_bytes, 0u);
    // DirectMmapDma invalidates the whole span, then copies one tile at a time.
    eng.observe_host_transfer(0, SimHostXferKind::Invalidate, 2 * tile, true);
    for (uint32_t i = 1; i <= 2; ++i) {
        eng.observe_host_transfer(1, SimHostXferKind::D2S, tile, true);
        eng.observe_host_transfer(0, SimHostXferKind::Flush, tile, true);
        ASSERT_EQ(eng.summarize().total_interconnect_bytes, (i - 1) * tile);
        eng.observe_host_transfer(1, SimHostXferKind::S2D, tile, true);
        eng.observe_host_transfer(0, SimHostXferKind::S2D, tile, true);
        ASSERT_EQ(eng.summarize().total_interconnect_bytes, i * tile);
    }
    eng.reset();
    LaunchTimingSample clear{};
    clear.tiu_ms = clear.total_ms = 0.000004;
    eng.commit_sample(clear);
    eng.observe_host_transfer(0, SimHostXferKind::Invalidate, tile, true);
    eng.observe_host_transfer(1, SimHostXferKind::S2D, tile, false);
    ASSERT_EQ(eng.summarize().total_interconnect_bytes, 0u);
}

TEST_CASE(timing_tag12_shards_join_at_the_slowest_rank) {
    const auto prof = load_default_profile(SimTopoKind::DualC2c);
    SimTimingEngine eng(prof, build_topology_config(SimTopoKind::DualC2c));
    constexpr size_t shard = 256 * 1024;
    LaunchTimingSample s{};
    s.tiu_flops = s.bdc_cmds = 1;
    s.tiu_ms = s.total_ms = 1;
    s.writes_logits_tag = true;
    s.logits_write_bytes = shard;
    for (int dev : {1, 0}) {
        s.dev_id = dev;
        eng.commit_sample(s);
    }
    const auto before = eng.summarize();
    ASSERT_EQ(before.decode_tokens, 1u);
    eng.observe_host_transfer(1, SimHostXferKind::D2S, shard, true);
    ASSERT_EQ(eng.summarize().host_ms, before.host_ms);
    eng.observe_host_transfer(0, SimHostXferKind::Invalidate, shard, true);
    const auto& h = prof.hw;
    const auto single = InterconnectProfile::interp_curve_us(h.soc_host.mmap_d2s_us, 2 * shard);
    const auto dual = InterconnectProfile::interp_curve_us(h.ep_host.dma_d2s_us, shard);
    ASSERT_TRUE(std::abs(eng.summarize().host_ms - before.host_ms - (dual - single) * 1e-3) < 1e-9);
    eng.reset();
    s.logits_write_bytes *= 2;
    eng.commit_sample(s);
    ASSERT_EQ(eng.summarize().host_ms, before.host_ms);
}

TEST_CASE(timing_pp2_chunk_d2d_handoff_and_cross_pass_drain) {
    const auto prof = load_default_profile(SimTopoKind::DualC2c, false);
    const auto topo = build_topology_config(SimTopoKind::DualC2c);
    SimTimingEngine eng(prof, topo);

    auto make_pp = [](int dev, double tot_ms, uint32_t anch) {
        LaunchTimingSample s{};
        s.dev_id = dev;
        s.phase = SimPhaseKind::Prefill;
        s.inferred_tokens = 256u;
        s.anchor_weight_tokens = anch;
        s.tiu_ms = tot_ms * 0.7;
        s.gdma_ms = tot_ms * 0.7;
        s.total_ms = tot_ms;
        s.ddr_bytes = 20ULL * 1024ULL * 1024ULL;
        s.tiu_flops = 10ULL * 1000ULL * 1000ULL * 1000ULL;
        return s;
    };

    // Pass 1: Stage 0 runs 10 MoE launches (10 x 1.0 ms = 10.0 ms), then D2D copy + PP handoff to Stage 1.
    // Stage 1 MUST start after 10.0 ms (NOT after Launch #1 at 1.0 ms!).
    for (int i = 0; i < 10; ++i) {
        eng.commit_sample(make_pp(0, 1.0, (i == 0) ? 256u : 0u));
    }
    eng.observe_device_d2d(0, 512ULL * 1024ULL);
    eng.notify_device_sync(0);
    eng.observe_host_transfer(0, SimHostXferKind::Invalidate, 512ULL * 1024ULL, true);
    eng.observe_host_transfer(1, SimHostXferKind::S2D, 512ULL * 1024ULL, true);

    const uint64_t bytes = eng.summarize().total_interconnect_bytes;
    eng.observe_host_transfer(1, SimHostXferKind::S2D, 512ULL * 1024ULL, true);
    ASSERT_EQ(eng.summarize().total_interconnect_bytes, bytes);
    eng.commit_sample(make_pp(1, 10.0, 0u));
    // Tail lm_head on Stage 1 (writes Tag 12) triggers cross-pass PP drain boundary!
    LaunchTimingSample head{};
    head.dev_id = 1;
    head.phase = SimPhaseKind::Decode;
    head.writes_logits_tag = true;
    head.logits_write_bytes = 303872u;
    head.total_ms = 2.0;
    head.ddr_bytes = 100ULL * 1024ULL * 1024ULL;
    head.tiu_flops = 1ULL * 1000ULL * 1000ULL * 1000ULL;
    eng.observe_host_transfer(0, SimHostXferKind::Invalidate, 256ULL * 1024ULL, true);
    eng.commit_sample(head);
    eng.observe_host_transfer(1, SimHostXferKind::S2D, 256ULL * 1024ULL, true);
    ASSERT_EQ(eng.summarize().total_interconnect_bytes, bytes);

    // Pass 2 on Stage 0 MUST NOT overlap Pass 1's Stage 1 + lm_head (must start >= 22.0 ms).
    eng.commit_sample(make_pp(0, 10.0, 256u));

    const auto sum = eng.summarize();
    // Pass 1 (10 + d2d/xfer + 10 + 2 = ~22.4 ms) + Pass 2 Stage 0 (10 ms) = ~32.4 ms
    ASSERT_TRUE(sum.prefill_total_ms > 31.5);
    ASSERT_EQ(sum.prefill_tokens, 512u);
}

TEST_CASE(timing_isa_anchor_weight_tokens_and_logits_tag12) {
    const auto prof = load_default_profile(SimTopoKind::SingleSoc, false);
    const auto topo = build_topology_config(SimTopoKind::SingleSoc);
    SimTimingEngine eng(prof, topo);

    // Build a 1-core Prefill stream: GDMA load Tag 9 (kTagLayerWeights) -> sMM2 (M=256 x 2 tiles = 512)
    MultiCoreCmdBuffer pp_cmd(1u, 0u);
    {
        auto& s = pp_cmd.core(0);
        for (int tile = 0; tile < 2; ++tile) {
            DmaTensorDesc dma{};
            dma.src_data_format = DmaFormat::Bf16;
            dma.src_nsize = 1; dma.src_csize = 16; dma.src_hsize = 1; dma.src_wsize = 128;
            dma.dst_nsize = 1; dma.dst_csize = 16; dma.dst_hsize = 1; dma.dst_wsize = 128;
            dma.src_addr = make_tagged_addr(9u, 0ULL); // Tag 9 offset 0
            dma.dst_addr = make_lmem_dma_addr(16384u);
            s.emit_dma_tensor(dma);

            Mm2Desc mm{};
            mm.tsk_eu_typ = Mm2EuType::NT;
            mm.opt_opd0_prec = TiuPrec::Bf16;
            mm.opt_opd1_prec = TiuPrec::Bf16;
            mm.opt_res0_prec = TiuPrec::Bf16;
            mm.res0_c = 256; mm.res0_w = 128;
            mm.opd1_c = 128; mm.opd1_w = 128;
            mm.opd0_addr = 0; mm.opd1_addr = 16384u; mm.res0_addr = 32768u;
            s.emit_mm2(mm);
        }
    }
    pp_cmd.finalize();
    std::array<std::vector<SimDecodedBdc>, kCoreNum> pp_bdc;
    std::array<std::vector<SimDecodedGdma>, kCoreNum> pp_gdma;
    ASSERT_TRUE(decode_sim_bdc_stream(pp_cmd.core(0).bdc_data(), pp_cmd.core(0).bdc_size(), pp_bdc[0]));
    ASSERT_TRUE(decode_sim_gdma_stream(pp_cmd.core(0).gdma_data(), pp_cmd.core(0).gdma_size(), pp_gdma[0]));
    std::array<const std::vector<SimDecodedBdc>*, kCoreNum> bptrs = {&pp_bdc[0], &pp_bdc[1], &pp_bdc[2], &pp_bdc[3]};
    std::array<const std::vector<SimDecodedGdma>*, kCoreNum> gptrs = {&pp_gdma[0], &pp_gdma[1], &pp_gdma[2], &pp_gdma[3]};

    // Layer 0 (phys_base = 0x10000000): locks anchor and counts 2 x 256 = 512 tokens.
    auto l0 = eng.simulate_single_chip_launch_ptrs(0, 1u, bptrs, gptrs, 1u, 0ULL, 0x10000000ULL);
    ASSERT_EQ(l0.anchor_weight_tokens, 512u);
    eng.commit_sample(l0);

    // Layer 1 (phys_base = 0x10400000, same virtual Tag-9 offset 0!): MUST count 0 tokens (no layer multiplication!).
    auto l1 = eng.simulate_single_chip_launch_ptrs(0, 1u, bptrs, gptrs, 1u, 0ULL, 0x10400000ULL);
    ASSERT_EQ(l1.anchor_weight_tokens, 0u);
    eng.commit_sample(l1);

    // Decode lm_head writing 131072 bytes (65536-vocab BF16 logits) to Tag 12 (kTagLogitsOut)
    MultiCoreCmdBuffer head_cmd(1u, 0u);
    {
        auto& s = head_cmd.core(0);
        DmaTensorDesc out_dma{};
        out_dma.src_data_format = DmaFormat::Bf16;
        out_dma.src_nsize = 1; out_dma.src_csize = 16; out_dma.src_hsize = 16; out_dma.src_wsize = 256;
        out_dma.dst_nsize = 1; out_dma.dst_csize = 16; out_dma.dst_hsize = 16; out_dma.dst_wsize = 256;
        out_dma.src_addr = make_lmem_dma_addr(0u);
        out_dma.dst_addr = make_tagged_addr(12u, 0ULL); // kTagLogitsOut = 12 -> 131072 B
        s.emit_dma_tensor(out_dma);
    }
    head_cmd.finalize();
    std::array<std::vector<SimDecodedBdc>, kCoreNum> hd_bdc;
    std::array<std::vector<SimDecodedGdma>, kCoreNum> hd_gdma;
    ASSERT_TRUE(decode_sim_bdc_stream(head_cmd.core(0).bdc_data(), head_cmd.core(0).bdc_size(), hd_bdc[0]));
    ASSERT_TRUE(decode_sim_gdma_stream(head_cmd.core(0).gdma_data(), head_cmd.core(0).gdma_size(), hd_gdma[0]));
    std::array<const std::vector<SimDecodedBdc>*, kCoreNum> hbptrs = {&hd_bdc[0], &hd_bdc[1], &hd_bdc[2], &hd_bdc[3]};
    std::array<const std::vector<SimDecodedGdma>*, kCoreNum> hgptrs = {&hd_gdma[0], &hd_gdma[1], &hd_gdma[2], &hd_gdma[3]};

    auto hd = eng.simulate_single_chip_launch_ptrs(0, 1u, hbptrs, hgptrs, 1u, 0ULL, 0ULL);
    ASSERT_TRUE(hd.writes_logits_tag);
    ASSERT_EQ(hd.logits_write_bytes, 131072u);

    const auto sum = eng.summarize();
    ASSERT_EQ(sum.prefill_tokens, 512u);
}

TEST_CASE(timing_cdma_checks_peer_shape_and_operation_before_counting) {
    const auto prof = load_default_profile(SimTopoKind::DualC2c);
    SimTimingEngine eng(prof, build_topology_config(SimTopoKind::DualC2c));
    SimDecodedCdma send{}, recv{}, sys{};
    send.kind = SimCdmaKind::Send;
    recv.kind = SimCdmaKind::Recv;
    sys.kind = SimCdmaKind::Sys;
    send.send.n_elems = recv.recv.n_elems = 512;
    auto run = [&] {
        return eng.simulate_multi_chip_launch(2, 1, {{}, {}}, {{}, {}},
                                              {{send, recv, sys}, {send, recv, sys}});
    };
    ASSERT_TRUE(run().valid);
    recv.recv.n_elems /= 2;
    recv.recv.dst_data_format = DmaFormat::Fp32; // same byte length, wrong shape
    ASSERT_TRUE(!run().valid);
    recv.recv.n_elems *= 2;
    ASSERT_TRUE(!run().valid);
    recv.recv.dst_data_format = DmaFormat::Bf16;
    send.send.psum_op = 2;
    ASSERT_TRUE(!run().valid);
    send.send.psum_op = 0;
    recv.recv.reduce_op = CdmaReduceOp::Nop;
    ASSERT_TRUE(run().valid);
    sys.sys.sp_func = static_cast<CdmaSysSpFunc>(2);
    ASSERT_TRUE(!run().valid);
    sys.sys.sp_func = CdmaSysSpFunc::TxWaitMsg;
    ASSERT_TRUE(!run().valid);
}

TEST_CASE(timing_rejects_bad_graphs_and_resets_all_metadata) {
    const auto prof = load_default_profile(SimTopoKind::DualC2c);
    SimTimingEngine eng(prof, build_topology_config(SimTopoKind::DualC2c));
    ASSERT_TRUE(!eng.simulate_multi_chip_launch(2, 1, {}, {}, {}).valid);
    std::array<std::vector<SimDecodedBdc>, kCoreNum> bdc;
    std::array<std::vector<SimDecodedGdma>, kCoreNum> gdma;
    ASSERT_TRUE(!eng.simulate_single_chip_launch(2, 1, bdc, gdma).valid);
    ASSERT_TRUE(!eng.simulate_single_chip_launch(0, kCoreNum + 1, bdc, gdma).valid);
    SimDecodedGdma too_big{};
    too_big.kind = SimGdmaKind::Gather;
    too_big.gather.dst_csize = too_big.gather.dst_hsize = UINT32_MAX;
    too_big.gather.dst_wsize = UINT16_MAX;
    gdma[0].push_back(too_big);
    ASSERT_TRUE(!eng.simulate_single_chip_launch(0, 1, bdc, gdma).valid);
    ASSERT_TRUE(!eng.simulate_multi_chip_launch(2, 1, {bdc, bdc}, {gdma, gdma}, {{}, {}}).valid);
    gdma[0].clear();
    SimDecodedBdc zero{};
    zero.kind = SimBdcKind::Ar;
    zero.ar.res0_c = 0;
    bdc[0].push_back(zero);
    ASSERT_TRUE(!eng.simulate_single_chip_launch(0, 1, bdc, gdma).valid);
    bdc[0].clear();
    SimDecodedBdc wait{};
    wait.kind = SimBdcKind::Sys;
    wait.sys.tsk_eu_typ = SysEuType::WaitMsg;
    wait.sys.imm = 1u << 16;
    bdc[0].push_back(wait);
    ASSERT_TRUE(!eng.simulate_single_chip_launch(0, 1, bdc, gdma).valid);
    ASSERT_TRUE(!eng.simulate_multi_chip_launch(2, 1, {bdc, bdc}, {gdma, gdma}, {{}, {}}).valid);
    LaunchTimingSample s{};
    for (double bad : {-1.0, std::nan(""), std::numeric_limits<double>::infinity()}) {
        s.total_ms = bad;
        eng.commit_sample(s);
    }
    ASSERT_EQ(eng.summarize().total_launches, 0u);
    ASSERT_EQ(eng.record_interconnect_transfer(0, 2, 1024, false), 0.0);
    eng.record_interconnect_transfer(0, 1, UINT64_MAX, false);
    eng.record_interconnect_transfer(0, 1, 1, false);
    ASSERT_EQ(eng.summarize().total_interconnect_bytes, UINT64_MAX);
    eng.set_runtime_meta(SimExecMode::FullCpu, true, "GPU", "mode", 123, std::nan(""), 1024);
    ASSERT_EQ(eng.summarize().cuda_kernel_ms, 0.0);
    eng.reset();
    const auto cleared = eng.summarize();
    ASSERT_TRUE(!cleared.cuda_active && cleared.cuda_gpu_name.empty());
    ASSERT_EQ(cleared.cuda_kernels_launched, 0u);
    ASSERT_EQ(cleared.peak_ion_bytes, 0u);
    ASSERT_EQ(cleared.total_interconnect_bytes, 0u);
    const double cycles = prof.hw.tiu.estimate_mm2_cycles(UINT32_MAX, UINT32_MAX, UINT32_MAX, false, false);
    ASSERT_TRUE(std::isfinite(cycles) && cycles > 1e21);
}

TEST_CASE(timing_profile_rate_is_scoped_to_precision_and_tile) {
    auto p = load_default_profile(SimTopoKind::SingleSoc);
    const auto topo = build_topology_config(SimTopoKind::SingleSoc);
    auto mm = [&](TiuPrec prec, uint16_t m) {
        SimTimingEngine eng(p, topo);
        std::array<std::vector<SimDecodedBdc>, kCoreNum> bdc;
        std::array<std::vector<SimDecodedGdma>, kCoreNum> gdma;
        SimDecodedBdc op{};
        op.kind = SimBdcKind::Mm2;
        op.mm2.opt_opd0_prec = op.mm2.opt_opd1_prec = prec;
        op.mm2.res0_c = m;
        op.mm2.res0_w = op.mm2.opd1_c = 32;
        op.mm2.opd1_w = 64;
        bdc[0].push_back(op);
        return eng.simulate_single_chip_launch(0, 1, bdc, gdma).tiu_ms;
    };
    const double f32 = mm(TiuPrec::Fp32, 16);
    const double bf = mm(TiuPrec::Bf16, 16);
    const double wide = mm(TiuPrec::Bf16, 64);
    ASSERT_TRUE(f32 > 0 && bf > 0 && wide > 0);
    ASSERT_TRUE(apply_profile_overrides(R"({"bf16_m16_macs_per_cycle":1024})", p));
    ASSERT_TRUE(mm(TiuPrec::Bf16, 16) > bf);
    ASSERT_EQ(mm(TiuPrec::Bf16, 64), wide);
    ASSERT_EQ(mm(TiuPrec::Fp32, 16), f32);
    ASSERT_TRUE(apply_profile_overrides(R"({"fp32_macs_per_cycle":512})", p));
    ASSERT_TRUE(mm(TiuPrec::Fp32, 16) > f32);
}

TEST_CASE(timing_profile_and_report_strict_json) {
    auto p = load_default_profile(SimTopoKind::DualC2c);
    ASSERT_TRUE(apply_profile_overrides(R"({"fw_launch_us_4c": 5e1, "sccl_init_extra_us": 0, "ddr_bw_scale":0.8})", p));
    ASSERT_EQ(p.fw_launch_us(4, 1, true), 50.0);
    for (const char* bad : {"-1", "0", "00", "1.", "+1", "NaN", "1e999", "1e-300", "Inf", "2x",
                            "true", "[]", "{}", "\"1\"", "2,", "2,\"tiu_freq_ghz\": 3"}) {
        ASSERT_TRUE(!apply_profile_overrides(std::string(R"({"ddr_bw_scale":2, "tiu_freq_ghz":)") + bad + "}", p));
        ASSERT_EQ(p.ddr_bw_scale, 0.8);
    }
    ASSERT_TRUE(!apply_profile_overrides("{} trailing", p));
    ASSERT_TRUE(!apply_profile_overrides(std::string(detail::kMaxJsonBytes, ' ') + "{}", p));
    ASSERT_TRUE(!apply_profile_json_overrides("", p));
    SimTimingSummary s{};
    s.cuda_gpu_name = "test\n\"\\\t\x01";
    s.bubble_pct = 14.5;
    s.bubble_ms = 2.0;
    s.total_ms = 5.0;
    s.total_ddr_bytes = UINT64_MAX;
    SimTimingSummary out{};
    ASSERT_TRUE(SimTimingEngine::from_json(SimTimingEngine::to_json(s), out));
    ASSERT_EQ(out.cuda_gpu_name, s.cuda_gpu_name);
    ASSERT_EQ(out.bubble_pct, s.bubble_pct);
    ASSERT_EQ(out.bubble_ms, s.bubble_ms);
    ASSERT_EQ(out.total_ddr_bytes, UINT64_MAX);
    for (const char* bad : {"", "{}", R"({"topology":"single_soc")", R"({"topology":"single_soc","counters":3})",
                           R"({"topology":"single_soc","decode_tokens":-1})",
                           R"({"topology":"single_soc","total_launches":18446744073709551616})",
                           R"({"topology":"single_soc","cuda_active":trueX})",
                           R"({"topology":"single_soc","cuda_gpu_name":"\q"})"}) {
        ASSERT_TRUE(!SimTimingEngine::from_json(bad, out));
        ASSERT_EQ(out.total_ddr_bytes, UINT64_MAX);
    }
}

TEST_CASE(timing_4chip_butterfly_pingpong_and_cascade_pipeline) {
    auto sim_4chip_ar = [](SimTopoKind tk, C2cAllReduceAlgo algo, uint32_t n_elems) -> LaunchTimingSample {
        const auto prof = load_default_profile(tk, false);
        const auto topo = build_topology_config(tk);
        SimTimingEngine eng(prof, topo);
        std::vector<std::array<std::vector<SimDecodedBdc>, kCoreNum>> bdc(4);
        std::vector<std::array<std::vector<SimDecodedGdma>, kCoreNum>> gdma(4);
        std::vector<std::vector<SimDecodedCdma>> cdma(4);
        for (uint32_t r = 0; r < 4u; ++r) {
            MultiCoreCmdBuffer cmd(4, 0);
            uint16_t msg = 0x18u;
            uint32_t seq = 0u;
            emit_c2c_allreduce_4chip(cmd, r, algo, kTagUserStart, 4096ULL, 4096ULL, n_elems, msg, seq);
            cmd.finalize();
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(decode_sim_bdc_stream(cmd.core(c).bdc_data(), cmd.core(c).bdc_size(), bdc[r][c]));
                ASSERT_TRUE(decode_sim_gdma_stream(cmd.core(c).gdma_data(), cmd.core(c).gdma_size(), gdma[r][c]));
            }
            ASSERT_TRUE(decode_sim_cdma_stream(cmd.cdma().data(), cmd.cdma().size(),
                                               cmd.cdma().cmd_count(), cdma[r]));
        }
        return eng.simulate_multi_chip_launch(4u, kCoreNum, bdc, gdma, cdma);
    };

    struct EnvGuard {
        const char* k;
        explicit EnvGuard(const char* name) : k(name) { ::setenv(k, "1", 1); }
        ~EnvGuard() { ::unsetenv(k); }
    };

    // 1. Small packet (5 KiB Decode): Switch 2-step Butterfly MUST beat both 6-step Ring and Cascade!
    const auto sw_bf = sim_4chip_ar(SimTopoKind::QuadPcieSw, C2cAllReduceAlgo::Ring, 2560u);
    const auto cas_sm = sim_4chip_ar(SimTopoKind::QuadPcieCascade, C2cAllReduceAlgo::Cascade, 2560u);
    ASSERT_TRUE(sw_bf.valid && cas_sm.valid);
    ASSERT_TRUE(sw_bf.interconnect_ms > 0.0 && sw_bf.interconnect_ms < cas_sm.interconnect_ms);
    {
        EnvGuard g("CV84X6_NO_C2C_BUTTERFLY");
        const auto sw_ring_sm = sim_4chip_ar(SimTopoKind::QuadPcieSw, C2cAllReduceAlgo::Ring, 2560u);
        ASSERT_TRUE(sw_ring_sm.valid);
        ASSERT_TRUE(sw_bf.interconnect_ms < sw_ring_sm.interconnect_ms);
        ASSERT_TRUE(sw_bf.total_ms < sw_ring_sm.total_ms);
    }

    // 2. Large packet (1 MiB Prefill): Block-Pipelined Cascade beats unpipelined 3-stage Cascade!
    const auto cas_pipe = sim_4chip_ar(SimTopoKind::QuadPcieCascade, C2cAllReduceAlgo::Cascade, 524288u);
    ASSERT_TRUE(cas_pipe.valid);
    {
        EnvGuard g("CV84X6_NO_C2C_CASCADE_PIPE");
        const auto cas_nopipe = sim_4chip_ar(SimTopoKind::QuadPcieCascade, C2cAllReduceAlgo::Cascade, 524288u);
        ASSERT_TRUE(cas_nopipe.valid);
        ASSERT_TRUE(cas_pipe.total_ms < cas_nopipe.total_ms);
    }

    // 3. Large packet (2 MiB Prefill): Switch Ring L2 Ping-Pong beats unbuffered Ring!
    const auto sw_pp = sim_4chip_ar(SimTopoKind::QuadPcieSw, C2cAllReduceAlgo::Ring, 1048576u);
    ASSERT_TRUE(sw_pp.valid);
    {
        EnvGuard g("CV84X6_NO_C2C_PINGPONG");
        const auto sw_nopp = sim_4chip_ar(SimTopoKind::QuadPcieSw, C2cAllReduceAlgo::Ring, 1048576u);
        ASSERT_TRUE(sw_nopp.valid);
        ASSERT_TRUE(sw_pp.total_ms <= sw_nopp.total_ms);
    }

    // 4. hw_profile analytical estimate agrees: Switch Butterfly < Cascade for 4 KiB
    const auto p_sw = get_hw_profile(HwTopologyKind::QuadPcieSw);
    const auto p_cas = get_hw_profile(HwTopologyKind::QuadPcieCascade);
    ASSERT_TRUE(p_sw.interconnect.estimate_c2c_allreduce_us(4096u) <
                p_cas.interconnect.estimate_c2c_allreduce_us(4096u));
}

TEST_CASE(timing_replicated_multichip_tag12_and_uneven_sharded_readback) {
    // Helper: build a 1-core stream writing `bytes` of BF16 to Tag 12 (kTagLogitsOut)
    auto make_tag12_stream = [](uint32_t bytes,
                                std::array<std::vector<SimDecodedBdc>, kCoreNum>& bdc,
                                std::array<std::vector<SimDecodedGdma>, kCoreNum>& gdma) {
        MultiCoreCmdBuffer cmd(1u, 0u);
        auto& s = cmd.core(0);
        // Each BF16 element is 2 bytes; split bytes/2 into c=16, h=1, w=(bytes/2)/16
        ASSERT_EQ(bytes % 32u, 0u);
        const uint32_t w = (bytes / 2u) / 16u;
        DmaTensorDesc out_dma{};
        out_dma.src_data_format = DmaFormat::Bf16;
        out_dma.src_nsize = 1; out_dma.src_csize = 16; out_dma.src_hsize = 1; out_dma.src_wsize = w;
        out_dma.dst_nsize = 1; out_dma.dst_csize = 16; out_dma.dst_hsize = 1; out_dma.dst_wsize = w;
        out_dma.src_addr = make_lmem_dma_addr(0u);
        out_dma.dst_addr = make_tagged_addr(12u, 0ULL);
        s.emit_dma_tensor(out_dma);
        // Add 1 minimal BDC op so tiu_flops > 0
        ArDesc ar{};
        ar.tsk_eu_typ = ArEuType::Copy;
        ar.opt_opd0_prec = TiuPrec::Bf16;
        ar.opt_res0_prec = TiuPrec::Bf16;
        ar.res0_n = 1; ar.res0_c = 16; ar.res0_h = 1; ar.res0_w = 16;
        ar.opd0_addr = 0; ar.res0_addr = 4096;
        s.emit_ar(ar);
        cmd.finalize();
        ASSERT_TRUE(decode_sim_bdc_stream(cmd.core(0).bdc_data(), cmd.core(0).bdc_size(), bdc[0]));
        ASSERT_TRUE(decode_sim_gdma_stream(cmd.core(0).gdma_data(), cmd.core(0).gdma_size(), gdma[0]));
    };

    // 1. Replicated 4-chip LM head: every rank writes full vocab 248144*2 = 496288 B,
    //    but host ONLY reads Rank 0 (496288 B). Must NOT bill 4x read_us + 4x argmax_us!
    {
        const auto prof = load_default_profile(SimTopoKind::QuadPcieSw);
        SimTimingEngine eng(prof, build_topology_config(SimTopoKind::QuadPcieSw));
        constexpr uint32_t full_bytes = 248144u * 2u; // 496288 B
        std::vector<std::array<std::vector<SimDecodedBdc>, kCoreNum>> bdc(4);
        std::vector<std::array<std::vector<SimDecodedGdma>, kCoreNum>> gdma(4);
        std::vector<std::vector<SimDecodedCdma>> cdma(4);
        for (uint32_t r = 0; r < 4u; ++r) make_tag12_stream(full_bytes, bdc[r], gdma[r]);

        // Run 2 decode tokens: on each token only Rank 0 reads back full_bytes
        double launch_host_ms = 0.0;
        for (int tok = 0; tok < 2; ++tok) {
            for (int d = 0; d < 4; ++d) eng.notify_device_launch(d);
            auto smp = eng.simulate_multi_chip_launch(4u, 1u, bdc, gdma, cdma);
            ASSERT_TRUE(smp.valid && smp.writes_logits_tag);
            launch_host_ms += smp.host_ms;
            eng.commit_sample(smp);
            for (int d = 0; d < 4; ++d) eng.notify_device_sync(d);
            eng.observe_host_transfer(0, SimHostXferKind::D2S, full_bytes, true);
        }
        const auto sum = eng.summarize();
        ASSERT_EQ(sum.decode_tokens, 2u);
        const auto& host_l = prof.hw.host_for_chip(0);
        const double exp_read_us = InterconnectProfile::interp_curve_us(host_l.dma_d2s_us, full_bytes);
        const double exp_argmax_us = (static_cast<double>(full_bytes) / 2.0) * host_l.host_logits_argmax_ns_per_elem * 1e-3;
        const double exp_per_tok_ms = (prof.host_dispatch_us + 220.0 + exp_read_us + exp_argmax_us) * 1e-3;
        const double exp_host_ms = launch_host_ms + 2.0 * exp_per_tok_ms;
        ASSERT_TRUE(std::abs(sum.host_ms - exp_host_ms) < 1e-6);
    }

    // 2. Uneven 4-chip Sharded LM head (C2C=1): 62048*2 + 3 * 62032*2 = 496288 B.
    //    All 4 ranks read back their uneven shards in parallel -> read_us = max(rank0..3), vocab = 248144.
    {
        const auto prof = load_default_profile(SimTopoKind::QuadPcieSw);
        SimTimingEngine eng(prof, build_topology_config(SimTopoKind::QuadPcieSw));
        const uint32_t shard_b[4] = {62048u * 2u, 62032u * 2u, 62032u * 2u, 62032u * 2u};
        std::vector<std::array<std::vector<SimDecodedBdc>, kCoreNum>> bdc(4);
        std::vector<std::array<std::vector<SimDecodedGdma>, kCoreNum>> gdma(4);
        std::vector<std::vector<SimDecodedCdma>> cdma(4);
        for (uint32_t r = 0; r < 4u; ++r) make_tag12_stream(shard_b[r], bdc[r], gdma[r]);

        for (int d = 0; d < 4; ++d) eng.notify_device_launch(d);
        auto smp = eng.simulate_multi_chip_launch(4u, 1u, bdc, gdma, cdma);
        ASSERT_TRUE(smp.valid && smp.writes_logits_tag);
        ASSERT_EQ(smp.logits_write_bytes, 248144u * 2u);
        eng.commit_sample(smp);
        for (int d = 0; d < 4; ++d) eng.notify_device_sync(d);
        for (int d = 0; d < 4; ++d) {
            eng.observe_host_transfer(d, SimHostXferKind::D2S, shard_b[d], true);
        }
        const auto sum = eng.summarize();
        ASSERT_EQ(sum.decode_tokens, 1u);
        const auto& host_l = prof.hw.host_for_chip(0);
        const double exp_read_us = InterconnectProfile::interp_curve_us(host_l.dma_d2s_us, shard_b[0]);
        const double exp_argmax_us = 248144.0 * host_l.host_logits_argmax_ns_per_elem * 1e-3;
        const double exp_host_ms = smp.host_ms + (prof.host_dispatch_us + 220.0 + exp_read_us + exp_argmax_us) * 1e-3;
        ASSERT_TRUE(std::abs(sum.host_ms - exp_host_ms) < 1e-6);
    }

    // 3. Uneven 4-chip Sharded LM head (C2C=0): 4 separate single-chip commits with uneven bytes & slightly
    //    different ddr/flops -> must match as TP siblings, sum to 496288 B, and recognize uneven readback!
    {
        const auto prof = load_default_profile(SimTopoKind::QuadPcieSw);
        SimTimingEngine eng(prof, build_topology_config(SimTopoKind::QuadPcieSw));
        const uint32_t shard_b[4] = {62048u * 2u, 62032u * 2u, 62032u * 2u, 62032u * 2u};
        for (int d = 0; d < 4; ++d) eng.notify_device_launch(d);
        for (int d = 0; d < 4; ++d) {
            LaunchTimingSample s{};
            s.dev_id = d;
            s.tiu_flops = (d == 0) ? 254148608ULL : 254083072ULL; // ~0.025% uneven diff
            s.ddr_bytes = (d == 0) ? 116500000ULL : 116470000ULL;
            s.bdc_cmds = 10;
            s.gdma_cmds = 10;
            s.tiu_ms = 1.0;
            s.total_ms = 1.0;
            s.writes_logits_tag = true;
            s.logits_write_bytes = shard_b[d];
            eng.commit_sample(s);
        }
        for (int d = 0; d < 4; ++d) eng.notify_device_sync(d);
        for (int d = 0; d < 4; ++d) {
            eng.observe_host_transfer(d, SimHostXferKind::D2S, shard_b[d], true);
        }
        const auto sum = eng.summarize();
        ASSERT_EQ(sum.decode_tokens, 1u);
        const auto& host_l = prof.hw.host_for_chip(0);
        const double exp_read_us = InterconnectProfile::interp_curve_us(host_l.dma_d2s_us, shard_b[0]);
        const double exp_argmax_us = 248144.0 * host_l.host_logits_argmax_ns_per_elem * 1e-3;
        const double exp_host_ms = (prof.host_dispatch_us + 220.0 + exp_read_us + exp_argmax_us) * 1e-3;
        ASSERT_TRUE(std::abs(sum.host_ms - exp_host_ms) < 1e-6);
    }

    // 4. Replicated 2-chip DualC2C (SoC mmap Invalidate on Rank 0 only): must bill 1x vocab, not 2x!
    {
        const auto prof = load_default_profile(SimTopoKind::DualC2c);
        SimTimingEngine eng(prof, build_topology_config(SimTopoKind::DualC2c));
        constexpr uint32_t full_bytes = 248144u * 2u;
        std::vector<std::array<std::vector<SimDecodedBdc>, kCoreNum>> bdc(2);
        std::vector<std::array<std::vector<SimDecodedGdma>, kCoreNum>> gdma(2);
        std::vector<std::vector<SimDecodedCdma>> cdma(2);
        for (uint32_t r = 0; r < 2u; ++r) make_tag12_stream(full_bytes, bdc[r], gdma[r]);

        for (int d = 0; d < 2; ++d) eng.notify_device_launch(d);
        auto smp = eng.simulate_multi_chip_launch(2u, 1u, bdc, gdma, cdma);
        ASSERT_TRUE(smp.valid && smp.writes_logits_tag);
        eng.commit_sample(smp);
        for (int d = 0; d < 2; ++d) eng.notify_device_sync(d);
        eng.observe_host_transfer(0, SimHostXferKind::Invalidate, full_bytes, true);
        const auto sum = eng.summarize();
        ASSERT_EQ(sum.decode_tokens, 1u);
        const auto& host_l = prof.hw.host_for_chip(0);
        const double exp_read_us = InterconnectProfile::interp_curve_us(host_l.mmap_d2s_us, full_bytes);
        const double exp_argmax_us = 248144.0 * host_l.host_logits_argmax_ns_per_elem * 1e-3;
        const double exp_host_ms = smp.host_ms + (prof.host_dispatch_us + 220.0 + exp_read_us + exp_argmax_us) * 1e-3;
        ASSERT_TRUE(std::abs(sum.host_ms - exp_host_ms) < 1e-6);
    }
}

TEST_CASE(timing_int8_raw_chain_and_narrow_eu_scaling) {
    const auto prof = load_default_profile(SimTopoKind::SingleSoc);
    const auto topo = build_topology_config(SimTopoKind::SingleSoc);
    SimTimingEngine eng(prof, topo);

    auto run_ar_stream = [&](bool dependent_chain, ShortStride stride, uint16_t width) {
        std::array<std::vector<SimDecodedBdc>, kCoreNum> bdc;
        std::array<std::vector<SimDecodedGdma>, kCoreNum> gdma;
        for (int i = 0; i < 12; ++i) {
            SimDecodedBdc cmd{};
            cmd.kind = SimBdcKind::Ar;
            cmd.ar.tsk_eu_typ = (i % 2 == 0) ? ArEuType::And : ArEuType::Add;
            cmd.ar.opt_res0_prec = TiuPrec::Int8;
            cmd.ar.opt_opd0_prec = TiuPrec::Int8;
            cmd.ar.opt_opd1_prec = TiuPrec::Int8;
            cmd.ar.short_res0_str = stride;
            cmd.ar.short_opd0_str = stride;
            cmd.ar.short_opd1_str = stride;
            cmd.ar.res0_n = 1; cmd.ar.res0_c = 16; cmd.ar.res0_h = 1; cmd.ar.res0_w = width;
            const uint32_t addr = dependent_chain ? 0u : static_cast<uint32_t>(i * 4096u);
            cmd.ar.res0_addr = addr;
            cmd.ar.opd0_addr = addr;
            cmd.ar.opd1_addr = addr + 1024u;
            bdc[0].push_back(cmd);
        }
        return eng.simulate_single_chip_launch(0, 1u, bdc, gdma, 1u);
    };

    // 1. Deep dependent Int8 RAW chain (>= 4 ops on same LMEM dst) must incur pipeline stall
    //    compared to independent ops of identical shape/precision.
    const auto s_indep = run_ar_stream(false, ShortStride::AlignEu, 128u);
    const auto s_chain = run_ar_stream(true, ShortStride::AlignEu, 128u);
    ASSERT_TRUE(s_chain.valid && s_indep.valid);
    ASSERT_TRUE(s_chain.tiu_ms > s_indep.tiu_ms * 1.30);

    // 2. Narrow UserStride row (w=16) under-utilizes the 64-lane Int8 EU vs full-width (w=128),
    //    so per-element duration must be strictly higher.
    const auto s_narrow = run_ar_stream(false, ShortStride::UserStride, 16u);
    const auto s_wide = run_ar_stream(false, ShortStride::UserStride, 128u);
    ASSERT_TRUE(s_narrow.valid && s_wide.valid);
    ASSERT_TRUE((s_narrow.tiu_ms / 16.0) > (s_wide.tiu_ms / 128.0) * 1.5);

    // 3. GDMA_gather: broadcast contiguous burst vs large scattered gather (>= 256 KiB)
    //    and sub-256B random gather efficiency scaling.
    auto run_gather = [&](uint32_t dst_c, uint32_t dst_w, bool broadcast_contig) {
        std::array<std::vector<SimDecodedBdc>, kCoreNum> bdc;
        std::array<std::vector<SimDecodedGdma>, kCoreNum> gdma;
        SimDecodedGdma g{};
        g.kind = SimGdmaKind::Gather;
        g.gather.src_data_format = DmaFormat::Bf16;
        g.gather.dst_csize = dst_c;
        g.gather.dst_hsize = 1u;
        g.gather.dst_wsize = dst_w;
        g.gather.src_wsize = dst_w;
        g.gather.src_cstride = broadcast_contig ? dst_w : (dst_w * 4u);
        g.gather.index_csize = broadcast_contig ? 1u : dst_c;
        g.gather.index_hsize = 1u;
        g.gather.src_addr = make_tagged_addr(kTagUserStart, 0u);
        g.gather.dst_addr = make_lmem_dma_addr(0u);
        gdma[0].push_back(g);
        return eng.simulate_single_chip_launch(0, 1u, bdc, gdma, 1u);
    };

    // 128 rows x 2048 BF16 elements = 512 KiB total
    const auto g_contig = run_gather(128u, 2048u, true);
    const auto g_scatt = run_gather(128u, 2048u, false);
    ASSERT_TRUE(g_contig.valid && g_scatt.valid);
    ASSERT_TRUE(g_scatt.gdma_ms > g_contig.gdma_ms * 1.5);
    ASSERT_TRUE(prof.hw.soc_mem.gdma_gather_efficiency(64u) < prof.hw.soc_mem.gdma_gather_efficiency(256u));
}

TEST_CASE(timing_cortex_a55_prelaunch_staging_and_pass0_recovery) {
    const auto prof = load_default_profile(SimTopoKind::SingleSoc);
    const auto topo = build_topology_config(SimTopoKind::SingleSoc);

    auto make_prefill_sample = [](uint64_t dyn_jit_bytes) {
        LaunchTimingSample s{};
        s.valid = true;
        s.dev_id = 0;
        s.phase = SimPhaseKind::Prefill;
        s.tiu_flops = 8000000000ULL;
        s.ddr_bytes = 64ULL * 1024ULL * 1024ULL;
        s.bdc_cmds = 200;
        s.gdma_cmds = 200;
        s.tiu_ms = 5.0;
        s.gdma_ms = 4.0;
        s.total_ms = 5.5;
        s.dynamic_jit_bytes = dyn_jit_bytes;
        return s;
    };

    // 1. Pass-0 recovery: static weight upload (alloc_id=101, seen only before Launch #0) must NOT
    //    be billed, while runtime input staging (alloc_id=202, seen again before Launch #1) MUST be
    //    recovered into prefill_total_ms and host_ms.
    SimTimingEngine eng_with_staging(prof, topo);
    eng_with_staging.observe_host_transfer(0, SimHostXferKind::S2D, 16ULL << 20, false, 101u); // static weight
    eng_with_staging.observe_host_transfer(0, SimHostXferKind::S2D, 4ULL << 20, false, 202u);  // Pass-0 input
    eng_with_staging.notify_device_launch(0);
    eng_with_staging.commit_sample(make_prefill_sample(0u));
    eng_with_staging.notify_device_sync(0);
    eng_with_staging.observe_host_transfer(0, SimHostXferKind::S2D, 4ULL << 20, true, 202u);   // Pass-1 input
    eng_with_staging.notify_device_launch(0);
    eng_with_staging.commit_sample(make_prefill_sample(0u));
    eng_with_staging.notify_device_sync(0);

    SimTimingEngine eng_static_only(prof, topo);
    eng_static_only.observe_host_transfer(0, SimHostXferKind::S2D, 16ULL << 20, false, 101u);  // static weight only
    eng_static_only.notify_device_launch(0);
    eng_static_only.commit_sample(make_prefill_sample(0u));
    eng_static_only.notify_device_sync(0);
    eng_static_only.notify_device_launch(0);
    eng_static_only.commit_sample(make_prefill_sample(0u));
    eng_static_only.notify_device_sync(0);

    const auto sum_staged = eng_with_staging.summarize();
    const auto sum_static = eng_static_only.summarize();
    ASSERT_TRUE(sum_static.host_ms < 0.01); // static weight upload excluded
    // Pass-0 (4 MiB) + Pass-1 (4 MiB) staging + Cortex-A55 CPU prep must be billed twice
    const double min_expected_prep_ms = 2.0 * static_cast<double>(4ULL << 20) *
                                        prof.hw.soc_host.host_cpu_prep_ns_per_byte * 1e-6;
    ASSERT_TRUE(sum_staged.host_ms >= min_expected_prep_ms);
    ASSERT_TRUE(sum_staged.prefill_total_ms > sum_static.prefill_total_ms + min_expected_prep_ms);

    // 2. Dynamic JIT command emission tax must scale proportionally with dynamic_jit_bytes.
    SimTimingEngine eng_dyn(prof, topo);
    eng_dyn.notify_device_launch(0);
    eng_dyn.commit_sample(make_prefill_sample(8ULL << 20)); // 8 MiB dynamic command stream
    eng_dyn.notify_device_sync(0);
    const auto sum_dyn = eng_dyn.summarize();
    const double exp_jit_ms = static_cast<double>(8ULL << 20) *
                              prof.hw.soc_host.host_dynamic_jit_ns_per_byte * 1e-6;
    ASSERT_TRUE(sum_dyn.host_ms >= exp_jit_ms * 0.99);
}

TEST_CASE(timing_multichip_active_ddr_cores_and_cdma_overlap) {
    const auto prof = load_default_profile(SimTopoKind::DualC2c);
    const auto topo = build_topology_config(SimTopoKind::DualC2c);
    SimTimingEngine eng(prof, topo);

    auto make_mc_streams = [&](bool all_cores_ddr) {
        std::vector<std::array<std::vector<SimDecodedBdc>, kCoreNum>> bdc(2);
        std::vector<std::array<std::vector<SimDecodedGdma>, kCoreNum>> gdma(2);
        std::vector<std::vector<SimDecodedCdma>> cdma(2);
        for (uint32_t r = 0; r < 2u; ++r) {
            for (uint32_t c = 0; c < 4u; ++c) {
                SimDecodedBdc mm{};
                mm.kind = SimBdcKind::Mm2;
                mm.mm2.tsk_eu_typ = Mm2EuType::NT;
                mm.mm2.opt_opd0_prec = TiuPrec::Bf16;
                mm.mm2.opt_opd1_prec = TiuPrec::Bf16;
                mm.mm2.opt_res0_prec = TiuPrec::Bf16;
                mm.mm2.res0_c = 16; mm.mm2.res0_w = 128;
                mm.mm2.opd1_c = 128; mm.mm2.opd1_w = 128;
                mm.mm2.opd0_addr = 0; mm.mm2.opd1_addr = 16384; mm.mm2.res0_addr = 32768;
                for (int k = 0; k < 4; ++k) bdc[r][c].push_back(mm);

                if (all_cores_ddr || c == 0u) {
                    SimDecodedGdma g{};
                    g.kind = SimGdmaKind::Tensor;
                    g.tensor.src_data_format = DmaFormat::Bf16;
                    g.tensor.src_nsize = 1; g.tensor.src_csize = 16;
                    g.tensor.src_hsize = 1; g.tensor.src_wsize = 512;
                    g.tensor.dst_nsize = 1; g.tensor.dst_csize = 16;
                    g.tensor.dst_hsize = 1; g.tensor.dst_wsize = 512;
                    g.tensor.src_addr = make_tagged_addr(kTagUserStart, 0u);
                    g.tensor.dst_addr = make_lmem_dma_addr(0u);
                    for (int k = 0; k < 4; ++k) gdma[r][c].push_back(g);
                }
            }
            // Add paired CDMA Send+Recv AllReduce overlapped on Core 3
            SimDecodedCdma cs{}, cr{};
            cs.kind = SimCdmaKind::Send;
            cs.send.n_elems = 4096u;
            cr.kind = SimCdmaKind::Recv;
            cr.recv.n_elems = 4096u;
            cdma[r].push_back(cs);
            cdma[r].push_back(cr);
        }
        return std::make_tuple(std::move(bdc), std::move(gdma), std::move(cdma));
    };

    auto [bdc1, gdma1, cdma1] = make_mc_streams(false);
    auto [bdc4, gdma4, cdma4] = make_mc_streams(true);
    const auto s_1ddr = eng.simulate_multi_chip_launch(2u, 4u, bdc1, gdma1, cdma1, 0u);
    const auto s_4ddr = eng.simulate_multi_chip_launch(2u, 4u, bdc4, gdma4, cdma4, 2ULL << 20);
    ASSERT_TRUE(s_1ddr.valid && s_4ddr.valid);
    // 4 cores simultaneously touching DDR incurs higher aggregate DDR contention than 1 active core
    ASSERT_TRUE(s_4ddr.gdma_ms > s_1ddr.gdma_ms);
    // Multi-chip dynamic JIT bytes are carried on the sample and billed on commit/summarize
    ASSERT_EQ(s_1ddr.dynamic_jit_bytes, 0u);
    ASSERT_EQ(s_4ddr.dynamic_jit_bytes, 2ULL << 20);
    SimTimingEngine eng_a(prof, topo);
    SimTimingEngine eng_b(prof, topo);
    eng_a.commit_sample(s_1ddr);
    eng_b.commit_sample(s_4ddr);
    ASSERT_TRUE(eng_b.summarize().host_ms > eng_a.summarize().host_ms);
}

TEST_CASE(timing_unfused_audio_dispatch_and_tag12_vocab_filter) {
    const auto prof = load_default_profile(SimTopoKind::SingleSoc);
    const auto topo = build_topology_config(SimTopoKind::SingleSoc);

    // 1. Non-LLM unfused multi-launch audio graph (no Tag-12 logits, >8 prefill launches + decode
    //    launches + D2S->S2D CPU fallback round-trip) must bill Cortex-A55 dispatch & fallback.
    {
        SimTimingEngine eng(prof, topo);
        for (int i = 0; i < 20; ++i) {
            eng.notify_device_launch(0);
            LaunchTimingSample s{};
            s.valid = true; s.dev_id = 0;
            s.phase = SimPhaseKind::Prefill;
            s.tiu_flops = 20000000ULL; s.ddr_bytes = 256u << 10;
            s.bdc_cmds = 20; s.gdma_cmds = 20;
            s.tiu_ms = 0.4; s.gdma_ms = 0.3; s.total_ms = 0.5;
            eng.commit_sample(s);
            eng.notify_device_sync(0);
            if (i == 5) {
                eng.observe_host_transfer(0, SimHostXferKind::D2S, 64u << 10, true, 77u);
                eng.observe_host_transfer(0, SimHostXferKind::S2D, 64u << 10, true, 77u);
            }
        }
        for (int i = 0; i < 10; ++i) {
            eng.notify_device_launch(0);
            LaunchTimingSample s{};
            s.valid = true; s.dev_id = 0;
            s.phase = SimPhaseKind::Decode;
            s.tiu_flops = 10000000ULL; s.ddr_bytes = 128u << 10;
            s.bdc_cmds = 10; s.gdma_cmds = 10;
            s.tiu_ms = 0.2; s.gdma_ms = 0.2; s.total_ms = 0.3;
            eng.commit_sample(s);
            eng.notify_device_sync(0);
        }
        const auto sum = eng.summarize();
        ASSERT_EQ(sum.prefill_launches, 20u);
        ASSERT_EQ(sum.decode_launches, 10u);
        // Must bill unfused prefill (20 * 180 us = 3.6 ms) + decode (10 * 220 us = 2.2 ms)
        ASSERT_TRUE(sum.host_ms >= 5.8);
        ASSERT_TRUE(sum.prefill_total_ms >= 20.0 * 0.5 + 3.6);
        ASSERT_TRUE(sum.decode_total_ms >= 10.0 * 0.3 + 2.2);
    }

    // 2. Tag-12 intermediate router writes (200 KiB) mixed with real vocab logits write (2.4 MiB):
    //    only the real vocab write (>= max/4) must be counted as a decode token.
    {
        SimTimingEngine eng(prof, topo);
        for (int i = 0; i < 16; ++i) {
            eng.notify_device_launch(0);
            LaunchTimingSample s{};
            s.valid = true; s.dev_id = 0;
            s.phase = SimPhaseKind::Decode;
            s.tiu_flops = 50000000ULL; s.ddr_bytes = 2ULL << 20;
            s.bdc_cmds = 16; s.gdma_cmds = 16;
            s.tiu_ms = 0.5; s.gdma_ms = 0.5; s.total_ms = 0.6;
            s.writes_logits_tag = true;
            s.logits_write_bytes = 200u * 1024u; // small intermediate router write
            eng.commit_sample(s);
            eng.notify_device_sync(0);
        }
        eng.notify_device_launch(0);
        LaunchTimingSample s_head{};
        s_head.valid = true; s_head.dev_id = 0;
        s_head.phase = SimPhaseKind::Decode;
        s_head.tiu_flops = 50000000ULL; s_head.ddr_bytes = 4ULL << 20;
        s_head.bdc_cmds = 16; s_head.gdma_cmds = 16;
        s_head.tiu_ms = 0.5; s_head.gdma_ms = 0.5; s_head.total_ms = 0.6;
        s_head.writes_logits_tag = true;
        s_head.logits_write_bytes = 2400u * 1024u; // real vocabulary logits
        eng.commit_sample(s_head);
        eng.notify_device_sync(0);

        const auto sum = eng.summarize();
        ASSERT_EQ(sum.decode_tokens, 1u);
    }
}

TEST_CASE(timing_pcie_switch_c2c_9point_silicon_calibration) {
    // Measured PCIe Gen4 x4 Switch (MPS=512B, MRRS=512B) hardware C2C steady-state anchors (us)
    struct SwAnchor {
        size_t bytes;
        double sr_us;
        double ar_us;
    };
    const SwAnchor anchors[] = {
        {4ULL * 1024ULL,              2.55,    2.96},
        {10ULL * 1024ULL,             3.71,    4.12},
        {16ULL * 1024ULL,             4.81,    5.21},
        {64ULL * 1024ULL,            12.42,   13.34},
        {512ULL * 1024ULL,           87.68,   92.26},
        {1ULL * 1024ULL * 1024ULL,  167.98,  173.64},
        {2ULL * 1024ULL * 1024ULL,  329.81,  335.95},
        {8ULL * 1024ULL * 1024ULL, 1302.08, 1309.46},
        {16ULL * 1024ULL * 1024ULL,2598.43, 2605.44},
    };
    auto rel_err = [](double got, double ref) { return std::abs(got - ref) / ref; };

    const auto k_dual_sw = parse_topo_kind("dual_pcie_sw");
    const auto p_dual_sw = load_default_profile(k_dual_sw);
    const auto p_quad_sw = load_default_profile(SimTopoKind::QuadPcieSw);
    const auto p_dual_dir = load_default_profile(SimTopoKind::DualC2c);

    // 1. Verify analytical InterconnectProfile curves on both dual_pcie_sw and quad_pcie_sw (< 2.0%)
    for (const auto& a : anchors) {
        const double d_sr_fn = p_dual_sw.hw.interconnect.estimate_c2c_sendrecv_us(a.bytes, true);
        const double d_sr = p_dual_sw.hw.interconnect.estimate_c2c_p2p_us(a.bytes, 0u, 1u, 1u, true);
        const double d_ar = p_dual_sw.hw.interconnect.estimate_c2c_allreduce_us(a.bytes, true);
        const double q_sr_fn = p_quad_sw.hw.interconnect.estimate_c2c_sendrecv_us(a.bytes, true);
        const double q_sr = p_quad_sw.hw.interconnect.estimate_c2c_p2p_us(a.bytes, 0u, 1u, 1u, true);
        ASSERT_NEAR(d_sr_fn, d_sr, 1e-9);
        ASSERT_NEAR(q_sr_fn, q_sr, 1e-9);
        ASSERT_TRUE(rel_err(d_sr, a.sr_us) < 0.02);
        ASSERT_TRUE(rel_err(d_ar, a.ar_us) < 0.02);
        ASSERT_TRUE(rel_err(q_sr, a.sr_us) < 0.02);
    }

    // 1b. Verify record_interconnect_transfer on dual_pcie_sw uses calibrated Switch curves
    {
        SimTimingEngine e_dsw(p_dual_sw, build_topology_config(k_dual_sw));
        const double t_sr_1m = e_dsw.record_interconnect_transfer(0, 1, 1ULL << 20, false, false, 1u) * 1e3;
        const double t_ar_1m = e_dsw.record_interconnect_transfer(0, 1, 1ULL << 20, false, true, 1u) * 1e3;
        ASSERT_TRUE(rel_err(t_sr_1m, 167.98) < 0.02);
        ASSERT_TRUE(rel_err(t_ar_1m, 173.64) < 0.02);
    }

    // 2. Verify SimTimingEngine 2-rank CDMA path (dual_pcie_sw) matches all 9 anchors (< 2.0%)
    //    and has zero switch_hop_overhead_us double-counting
    SimTimingEngine eng_dual_sw(p_dual_sw, build_topology_config(k_dual_sw));
    SimTimingEngine eng_dual_dir(p_dual_dir, build_topology_config(SimTopoKind::DualC2c));
    auto sim_2rank_cdma_us = [](SimTimingEngine& eng, size_t bytes, bool is_reduce) {
        SimDecodedCdma send{}, recv{};
        send.kind = SimCdmaKind::Send;
        send.send.src_data_format = DmaFormat::Bf16;
        send.send.n_elems = static_cast<uint32_t>(bytes / 2u);
        recv.kind = SimCdmaKind::Recv;
        recv.recv.dst_data_format = DmaFormat::Bf16;
        recv.recv.n_elems = static_cast<uint32_t>(bytes / 2u);
        recv.recv.reduce_op = is_reduce ? CdmaReduceOp::Add : CdmaReduceOp::Nop;
        const auto smp = eng.simulate_multi_chip_launch(2u, 4u, {{}, {}}, {{}, {}},
                                                        {{send, recv}, {send, recv}});
        ASSERT_TRUE(smp.valid);
        return smp.interconnect_ms * 1e3;
    };

    for (const auto& a : anchors) {
        const double got_sr = sim_2rank_cdma_us(eng_dual_sw, a.bytes, false);
        const double got_ar = sim_2rank_cdma_us(eng_dual_sw, a.bytes, true);
        ASSERT_TRUE(rel_err(got_sr, a.sr_us) < 0.02);
        ASSERT_TRUE(rel_err(got_ar, a.ar_us) < 0.02);
    }

    // 3. Verify dual_pcie_sw vs dual_c2c physical deltas (+0.39~0.68 us small-pkt, ~96.7% 16 MiB BW)
    const double sr4_diff  = sim_2rank_cdma_us(eng_dual_sw, 4096u, false) -
                             sim_2rank_cdma_us(eng_dual_dir, 4096u, false);
    const double ar4_diff  = sim_2rank_cdma_us(eng_dual_sw, 4096u, true) -
                             sim_2rank_cdma_us(eng_dual_dir, 4096u, true);
    const double sr16_diff = sim_2rank_cdma_us(eng_dual_sw, 16384u, false) -
                             sim_2rank_cdma_us(eng_dual_dir, 16384u, false);
    const double ar16_diff = sim_2rank_cdma_us(eng_dual_sw, 16384u, true) -
                             sim_2rank_cdma_us(eng_dual_dir, 16384u, true);
    ASSERT_NEAR(sr4_diff, 0.39, 0.02);
    ASSERT_NEAR(ar4_diff, 0.59, 0.02);
    ASSERT_NEAR(sr16_diff, 0.61, 0.02);
    ASSERT_NEAR(ar16_diff, 0.68, 0.02);

    const double bw_sw_16m  = (16.0 * 1024.0 * 1024.0) / (sim_2rank_cdma_us(eng_dual_sw, 16u << 20, false) * 1e3);
    const double bw_dir_16m = (16.0 * 1024.0 * 1024.0) / (sim_2rank_cdma_us(eng_dual_dir, 16u << 20, false) * 1e3);
    const double bw_ratio = bw_sw_16m / bw_dir_16m;
    ASSERT_NEAR(bw_ratio, 0.967, 0.01);

    // 4. Synchronized SCCL Launch+Sync RTT calibrated to ~250 us on dual_pcie_sw vs ~213.6 us dual_c2c
    ASSERT_NEAR(p_dual_sw.fw_launch_us(4u, 0u, true), 250.0, 2.0);
    ASSERT_TRUE(p_dual_sw.fw_launch_us(4u, 0u, true) > p_dual_dir.fw_launch_us(4u, 1u, true));
}

TEST_CASE(timing_dual_pcie_sw_scaling_and_quad_sw_report) {
    const auto k_dual_sw = parse_topo_kind("dual_pcie_sw");
    const auto p_ep = load_default_profile(SimTopoKind::SingleEp);
    const auto p_dual_sw = load_default_profile(k_dual_sw);
    const auto p_quad_sw = load_default_profile(SimTopoKind::QuadPcieSw);

    // 1. Dual PCIe Switch Host-Staging vs C2C=1 vs ARM Dual PCIe Host-Staging physical ordering
    const double sw_c2c_10k = p_dual_sw.hw.interconnect.estimate_c2c_allreduce_us(10240u, true);
    const double sw_hs_10k  = p_dual_sw.hw.interconnect.estimate_host_allreduce_us(10240u, false);
    ASSERT_TRUE(sw_c2c_10k < sw_hs_10k * 0.05);

    const auto p_arm_pcie = load_default_profile(SimTopoKind::DualPcie, true);
    const double sw_hs_2p5m  = p_dual_sw.hw.interconnect.estimate_host_allreduce_us(2621440u, false);
    const double arm_hs_2p5m = p_arm_pcie.hw.interconnect.estimate_host_allreduce_us(2621440u, false);
    // x86 PCIe Switch host reduction is significantly faster than ARM Cortex-A55 on multi-MiB AR
    ASSERT_TRUE(sw_hs_2p5m < arm_hs_2p5m * 0.80);

    // 2. Synthetic decode scaling (d=0 & d=1024 KV footprint): dual_pcie_sw C2C=1 > C2C=0 > single_ep
    auto run_synth_decode = [](const SimHwProfile& prof, const SimTopologyConfig& topo,
                               bool use_c2c, uint32_t n_layers, uint32_t hidden_bytes,
                               double single_layer_ms, uint32_t kv_kb_per_layer) {
        SimTimingEngine eng(prof, topo);
        const uint32_t n_devs = static_cast<uint32_t>(topo.num_devices());
        const double layer_compute_ms = (single_layer_ms + static_cast<double>(kv_kb_per_layer) * 0.00025) /
                                        static_cast<double>(n_devs);
        if (n_devs == 1u) {
            eng.notify_device_launch(0);
            LaunchTimingSample s{};
            s.dev_id = 0; s.num_cores = 4u; s.chip_count = 1u;
            s.phase = SimPhaseKind::Decode;
            s.tiu_flops = 1000000000ULL; s.ddr_bytes = 256ULL << 20;
            s.bdc_cmds = 64; s.gdma_cmds = 64;
            s.tiu_ms = layer_compute_ms * n_layers * 0.55;
            s.gdma_ms = layer_compute_ms * n_layers * 0.95;
            s.fw_ms = prof.fw_launch_us(4u, 0u, false) * 1e-3;
            s.total_ms = layer_compute_ms * n_layers + s.fw_ms;
            s.writes_logits_tag = true; s.logits_write_bytes = 248144u * 2u;
            eng.commit_sample(s);
            eng.notify_device_sync(0);
        } else if (use_c2c) {
            for (uint32_t r = 0; r < n_devs; ++r) eng.notify_device_launch(static_cast<int>(r));
            LaunchTimingSample s{};
            s.dev_id = 0; s.num_cores = 4u; s.chip_count = n_devs; s.is_multi_chip = true;
            s.phase = SimPhaseKind::Decode;
            s.tiu_flops = 1000000000ULL; s.ddr_bytes = 256ULL << 20;
            s.bdc_cmds = 64; s.gdma_cmds = 64; s.cdma_cmds = n_layers * 4u;
            s.tiu_ms = layer_compute_ms * n_layers * 0.55;
            s.gdma_ms = layer_compute_ms * n_layers * 0.95;
            s.interconnect_ms = static_cast<double>(n_layers * 2u) *
                                prof.hw.interconnect.estimate_c2c_allreduce_us(hidden_bytes, true) * 1e-3;
            s.fw_ms = prof.fw_launch_us(4u, 0u, true) * 1e-3;
            s.total_ms = layer_compute_ms * n_layers + s.interconnect_ms + s.fw_ms;
            s.writes_logits_tag = true; s.logits_write_bytes = 248144u * 2u;
            eng.commit_sample(s);
            for (uint32_t r = 0; r < n_devs; ++r) eng.notify_device_sync(static_cast<int>(r));
        } else {
            // C2C=0 Host-staging: 2 launches + 2 HostStaging ARs per layer
            for (uint32_t l = 0; l < n_layers * 2u; ++l) {
                for (uint32_t r = 0; r < n_devs; ++r) eng.notify_device_launch(static_cast<int>(r));
                for (uint32_t r = 0; r < n_devs; ++r) {
                    LaunchTimingSample s{};
                    s.dev_id = static_cast<int>(r); s.num_cores = 4u; s.chip_count = 1u;
                    s.phase = SimPhaseKind::Decode;
                    s.tiu_flops = 30000000ULL; s.ddr_bytes = 8ULL << 20;
                    s.bdc_cmds = 16; s.gdma_cmds = 16;
                    s.tiu_ms = layer_compute_ms * 0.28;
                    s.gdma_ms = layer_compute_ms * 0.48;
                    s.fw_ms = prof.fw_launch_us(4u, r, false) * 1e-3;
                    s.total_ms = layer_compute_ms * 0.50 + s.fw_ms;
                    if (l + 1u == n_layers * 2u) {
                        s.writes_logits_tag = true;
                        s.logits_write_bytes = 248144u;
                    }
                    eng.commit_sample(s);
                }
                for (uint32_t r = 0; r < n_devs; ++r) eng.notify_device_sync(static_cast<int>(r));
                for (uint32_t r = 0; r < n_devs; ++r)
                    eng.observe_host_transfer(static_cast<int>(r), SimHostXferKind::D2S, hidden_bytes, true);
                for (uint32_t r = 0; r < n_devs; ++r)
                    eng.observe_host_transfer(static_cast<int>(r), SimHostXferKind::S2D, hidden_bytes, true);
            }
        }
        return eng.summarize();
    };

    // 2a. 64-layer 27B-scale workload (d=0 & d=1024): C2C=1 ~1.97x single_ep, C2C=0 ~1.1x single_ep
    for (uint32_t kv_kb : {0u, 1024u}) {
        const auto s_ep = run_synth_decode(p_ep, build_topology_config(SimTopoKind::SingleEp),
                                           false, 64u, 10240u, 2.64, kv_kb);
        const auto s_c2c1 = run_synth_decode(p_dual_sw, build_topology_config(k_dual_sw),
                                             true, 64u, 10240u, 2.64, kv_kb);
        const auto s_c2c0 = run_synth_decode(p_dual_sw, build_topology_config(k_dual_sw),
                                             false, 64u, 10240u, 2.64, kv_kb);
        const double speedup_c2c1 = s_c2c1.predicted_decode_tps / s_ep.predicted_decode_tps;
        const double speedup_c2c0 = s_c2c0.predicted_decode_tps / s_ep.predicted_decode_tps;
        ASSERT_TRUE(speedup_c2c1 > 1.90 && speedup_c2c1 < 2.02);
        ASSERT_TRUE(speedup_c2c0 > 1.05 && speedup_c2c0 < 1.25);
        ASSERT_TRUE(s_c2c1.predicted_decode_tps > s_c2c0.predicted_decode_tps * 1.60);
    }

    // 2b. 32-layer 9B-scale workload (8 KiB AR): C2C=1 beats C2C=0 by ~2.0x-2.3x
    {
        const auto s9_c2c1 = run_synth_decode(p_dual_sw, build_topology_config(k_dual_sw),
                                              true, 32u, 8192u, 1.72, 0u);
        const auto s9_c2c0 = run_synth_decode(p_dual_sw, build_topology_config(k_dual_sw),
                                              false, 32u, 8192u, 1.72, 0u);
        const double ratio_9b = s9_c2c1.predicted_decode_tps / s9_c2c0.predicted_decode_tps;
        ASSERT_TRUE(ratio_9b > 1.95 && ratio_9b < 2.35);
    }

    // 3. Quad PCIe Switch monotonicity across calibrated Switch curve + JSON & bilingual reports
    const size_t q_sizes[] = {4096u, 16384u, 65536u, 524288u, 2097152u, 8388608u};
    double prev_q_ar = 0.0;
    for (size_t b : q_sizes) {
        const double cur = p_quad_sw.hw.interconnect.estimate_c2c_allreduce_us(b, true);
        ASSERT_TRUE(cur > prev_q_ar);
        prev_q_ar = cur;
    }
    // 4-chip Switch Butterfly @ 16 KiB = exactly 2 x c2c_sw_ar_pp_us(16 KiB) = 10.42 us
    ASSERT_NEAR(p_quad_sw.hw.interconnect.estimate_c2c_allreduce_us(16384u, true), 2.0 * 5.21, 0.01);
    // 4-chip Switch Ring @ 2 MiB = 3 x (ar(512 KiB) + sr(512 KiB)) = 3 x (92.26 + 87.68) = 539.82 us
    ASSERT_NEAR(p_quad_sw.hw.interconnect.estimate_c2c_allreduce_us(2097152u, true),
                3.0 * (92.26 + 87.68), 0.05);

    // JSON round-trip & zh/en reports for dual_pcie_sw and quad_pcie_sw
    for (SimTopoKind tk : {k_dual_sw, SimTopoKind::QuadPcieSw}) {
        SimTimingSummary sum{};
        sum.topo = tk;
        sum.exec_mode = SimExecMode::TimingOnly;
        sum.total_launches = 4;
        sum.prefill_tokens = 512;
        sum.decode_tokens = 128;
        sum.predicted_prefill_tps = 706.43;
        sum.predicted_decode_tps = 11.58;
        const std::string js = SimTimingEngine::to_json(sum);
        SimTimingSummary parsed{};
        std::string err;
        ASSERT_TRUE(SimTimingEngine::from_json(js, parsed, &err));
        ASSERT_TRUE(parsed.topo == tk);
        const std::string zh = SimTimingEngine::format_report(parsed, "zh");
        const std::string en = SimTimingEngine::format_report(parsed, "en");
        ASSERT_TRUE(zh.find(topo_name(tk)) != std::string::npos);
        ASSERT_TRUE(en.find(topo_name(tk)) != std::string::npos);
    }
}

TEST_CASE(timing_pcie_switch_override_sensitivity_and_quad_small_nopp) {
    auto p = load_default_profile(SimTopoKind::DualPcieSw);
    const auto cfg = build_topology_config(SimTopoKind::DualPcieSw);
    auto cdma_us = [&](const SimHwProfile& prof, size_t bytes, bool reduce) {
        SimTimingEngine eng(prof, cfg);
        SimDecodedCdma send{}, recv{};
        send.kind = SimCdmaKind::Send;
        recv.kind = SimCdmaKind::Recv;
        send.send.src_data_format = recv.recv.dst_data_format = DmaFormat::Bf16;
        send.send.n_elems = recv.recv.n_elems = static_cast<uint32_t>(bytes / 2u);
        recv.recv.reduce_op = reduce ? CdmaReduceOp::Add : CdmaReduceOp::Nop;
        auto r = eng.simulate_multi_chip_launch(2u, 4u, {{}, {}}, {{}, {}}, {{send, recv}, {send, recv}});
        ASSERT_TRUE(r.valid);
        return 1000.0 * r.interconnect_ms;
    };

    const double base_sr = cdma_us(p, 1u << 20, false);
    const double base_ar = cdma_us(p, 1u << 20, true);

    // Bandwidth and C2C latency overrides must visibly scale 1 MiB Switch SR/AR latency
    auto p_bw = p;
    ASSERT_TRUE(apply_profile_overrides(
        R"({"pcie_sw_ep_bw_gbps":1.0,"pcie_sw_fabric_bw_gbps":2.0,"c2c_bw_gbps":1.0,"c2c_lat_us":9.0})", p_bw));
    const double bw_sr = cdma_us(p_bw, 1u << 20, false);
    const double bw_ar = cdma_us(p_bw, 1u << 20, true);
    ASSERT_TRUE(bw_sr > base_sr * 4.0);
    ASSERT_TRUE(bw_ar > base_ar * 4.0);

    // Explicit pcie_sw_hop_lat_us override (+1.0 us) must shift 1 MiB SR/AR by +1.0 us
    auto p_lat = p;
    ASSERT_TRUE(apply_profile_overrides(R"({"pcie_sw_hop_lat_us":1.55})", p_lat));
    ASSERT_NEAR(cdma_us(p_lat, 1u << 20, false) - base_sr, 1.0, 0.05);
    ASSERT_NEAR(cdma_us(p_lat, 1u << 20, true) - base_ar, 1.0, 0.05);

    // Quad Switch small-packet (<= 32 KiB) must respect pingpong=false (use nopp curve, not pp curve)
    const auto q = load_default_profile(SimTopoKind::QuadPcieSw);
    const auto& ic = q.hw.interconnect;
    for (size_t n : {size_t(16384), size_t(32768)}) {
        const double pp = ic.estimate_c2c_allreduce_us(n, true);
        const double nopp = ic.estimate_c2c_allreduce_us(n, false);
        const double exp_pp = 2.0 * InterconnectProfile::interp_curve_us(ic.c2c_sw_ar_pp_us, n);
        const double exp_nopp = 2.0 * InterconnectProfile::interp_curve_us(ic.c2c_sw_ar_nopp_us, n);
        ASSERT_NEAR(pp, exp_pp, 1e-4);
        ASSERT_NEAR(nopp, exp_nopp, 1e-4);
        ASSERT_TRUE(nopp > pp);
    }
    // Large packet (> 32 KiB) uses 3-step Ring formula with nopp > pp
    ASSERT_TRUE(ic.estimate_c2c_allreduce_us(32772u, false) > ic.estimate_c2c_allreduce_us(32772u, true));
}

} // namespace

int main() {
    return test_fw::run_all("test_sim_timing");
}
