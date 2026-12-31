#include "sim_timing.hpp"
#include "cv84x6/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>

namespace cv84x6::sim {

// Per-barrier host multi-device sync wakeup before a new AllReduce.
static constexpr double kHostMultiSyncUs = 48.0;

SimTimingEngine::SimTimingEngine(const SimHwProfile& profile, const SimTopologyConfig& topo)
    : profile_(profile), topo_(topo) {
    // Profiles may be reused across device maps. Keep measured rates and
    // overrides, but use the requested fabric for routing and collective size.
    const auto kind = to_hw_topology_kind(topo.kind);
    if (profile_.hw.kind != kind) {
        auto& hw = profile_.hw;
        detail::configure_topology(hw, kind);
        for (size_t d = 0; d < std::min(hw.chip_is_soc.size(), topo.num_devices()); ++d)
            hw.chip_is_soc[d] = topo.devices[d].is_soc;
    }
    const char* tr = std::getenv("CV84X6_SIM_TRACE_TIMING");
    trace_enabled_ = (tr && tr[0] != '\0' && std::strcmp(tr, "0") != 0);
    const char* fx = std::getenv("CV84X6_FORCE_HOST_XFER");
    force_host_xfer_env_ = (fx && fx[0] != '\0' && std::strcmp(fx, "0") != 0);
}

double SimTimingEngine::bdc_op_duration_ns(const SimDecodedBdc& cmd, uint64_t& out_flops) const noexcept {
    out_flops = 0;
    const double freq_ghz = std::max(0.1, profile_.tiu_freq_ghz);
    const double ns_per_cycle = 1.0 / freq_ghz;

    switch (cmd.kind) {
        case SimBdcKind::Sys:
            return 4.0 * ns_per_cycle;

        case SimBdcKind::Mm2: {
            const auto& d = cmd.mm2;
            const uint64_t M = d.res0_c;
            const uint64_t N = d.res0_w;
            const uint64_t K = (d.tsk_eu_typ == Mm2EuType::NN) ? d.opd1_c : d.opd1_w;
            if (!M || !N || !K) return -1.0;
            const uint64_t macs = M * N * K;
            out_flops = 2ULL * macs;

            const bool is_fp32 = (d.opt_opd0_prec == TiuPrec::Fp32 && d.opt_opd1_prec == TiuPrec::Fp32);
            const bool is_int8 = ((d.opt_opd0_prec == TiuPrec::Int8 || d.opt_opd0_prec == TiuPrec::Int4) &&
                                  (d.opt_opd1_prec == TiuPrec::Int8 || d.opt_opd1_prec == TiuPrec::Int4));
            double cycles = profile_.hw.tiu.estimate_mm2_cycles(
                static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                is_fp32, is_int8);
            // Override only the active precision and tile throughput.
            const auto& hw = profile_.hw.tiu;
            const auto m = static_cast<uint32_t>(M);
            const double calibrated = is_fp32 ? hw.mm2_fp32_mac_per_cyc_core :
                                      is_int8 ? hw.mm2_int8_mac_per_cyc_core : hw.effective_mm2_bf16_mac_per_cyc(m);
            const double configured = is_fp32 ? profile_.fp32_macs_per_cycle :
                                      is_int8 ? profile_.int8_macs_per_cycle : profile_.effective_mm2_bf16_mac_per_cyc(m);
            cycles *= calibrated / std::max(1.0, configured);
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::RqDq: {
            const auto& d = cmd.rq_dq;
            const uint64_t elems = static_cast<uint64_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            if (!elems || elems > kAddrMask40) return -1.0;
            out_flops = 2ULL * elems;
            const double c_eff = static_cast<double>(d.res0_c) /
                                 static_cast<double>(align_up(d.res0_c, kNpuNum));
            const double cycles = static_cast<double>(elems) /
                                  std::max(1.0, profile_.dq2_elems_per_cycle * std::max(0.12, c_eff));
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::Ar: {
            const auto& d = cmd.ar;
            const uint64_t elems = static_cast<uint64_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            if (!elems || elems > kAddrMask40) return -1.0;
            out_flops = elems;
            const double c_eff = static_cast<double>(d.res0_c) /
                                 static_cast<double>(align_up(d.res0_c, kNpuNum));
            if (d.tsk_eu_typ == ArEuType::Copy || d.tsk_eu_typ == ArEuType::Cast) {
                const uint64_t r_b = std::max<uint64_t>(1u, sim_tiu_prec_bits(d.opt_res0_prec) / 8u);
                const uint64_t s_b = std::max<uint64_t>(1u, sim_tiu_prec_bits(d.opt_opd0_prec) / 8u);
                const double bytes = static_cast<double>(elems * std::max(r_b, s_b));
                return profile_.tiu_cmd_startup_ns + bytes / std::max(1.0, profile_.lmem_bw_gbps * std::max(0.12, c_eff));
            }
            const bool is_mac = (d.tsk_eu_typ == ArEuType::Mac);
            const bool is_fp32_or_i32 =
                (d.opt_res0_prec == TiuPrec::Fp32 || d.opt_opd0_prec == TiuPrec::Fp32 ||
                 d.opt_res0_prec == TiuPrec::Int32);
            const bool is_int8 =
                (d.opt_res0_prec == TiuPrec::Int8 && d.opt_opd0_prec == TiuPrec::Int8);
            const bool is_imm = (d.opt_opd1_const != 0u || d.tsk_opd_num <= 1u);
            double rate = profile_.ar_elems_per_cycle;
            if (is_mac) {
                // 3-input FMA (sAR::Mac) measured at 60 elems/cyc/core on silicon
                rate = profile_.ar_fp32_elems_per_cycle;
            } else if (is_fp32_or_i32) {
                // 16 lanes x 16 FP32/INT32 EUs = 256 peak; 1-input+const avoids 2-tensor LMEM port conflict
                rate = is_imm ? 192.0 : 128.0;
            } else if (is_int8) {
                // INT8/UINT8 1-byte ALU ops pack 4x denser per 64B EU vector
                rate = is_imm ? 700.0 : 512.0;
            } else if (is_imm) {
                // 1-tensor+immediate BF16/INT16 vector op
                rate = profile_.ar_elems_per_cycle * 1.6;
            }
            // Narrow UserStride rows under-utilize the 64-byte EU vector width per inner h-row
            // (e.g. w=8 INT8 nibble unpack uses 8/64, w=16 BF16 broadcast-mul uses 32/64 of EU width).
            double w_eff = 1.0;
            if ((d.short_res0_str == ShortStride::UserStride || d.short_opd0_str == ShortStride::UserStride) &&
                d.res0_h > 1u) {
                const uint64_t elem_b = std::max<uint64_t>(1u, sim_tiu_prec_bits(d.opt_res0_prec) / 8u);
                const uint64_t row_b = static_cast<uint64_t>(d.res0_w) * elem_b;
                if (row_b < 64u) {
                    w_eff = std::max(0.125, static_cast<double>(row_b) / 64.0);
                }
            }
            const double cycles = static_cast<double>(elems) /
                                  std::max(1.0, rate * std::max(0.12, c_eff) * w_eff);
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::Sfu: {
            const auto& d = cmd.sfu;
            const uint64_t elems = static_cast<uint64_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            if (!elems || elems > kAddrMask40) return -1.0;
            out_flops = 8ULL * elems;
            const double c_eff = static_cast<double>(d.res0_c) /
                                 static_cast<double>(align_up(d.res0_c, kNpuNum));
            const double cycles = static_cast<double>(elems) /
                                  std::max(1.0, profile_.sfu_elems_per_cycle * std::max(0.12, c_eff));
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::Reduce: {
            const auto& d = cmd.reduce;
            const uint64_t elems = static_cast<uint64_t>(d.opd0_n) * d.opd0_c * d.opd0_h * d.opd0_w;
            if (!elems || elems > kAddrMask40) return -1.0;
            out_flops = elems;
            const double c_eff = static_cast<double>(d.opd0_c) /
                                 static_cast<double>(align_up(d.opd0_c, kNpuNum));
            const double cycles = static_cast<double>(elems) /
                                  std::max(1.0, profile_.reduce_elems_per_cycle * std::max(0.12, c_eff));
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::Cmp: {
            const auto& d = cmd.cmp;
            const uint64_t elems = static_cast<uint64_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            if (!elems || elems > kAddrMask40) return -1.0;
            out_flops = elems;
            const double c_eff = static_cast<double>(d.res0_c) /
                                 static_cast<double>(align_up(d.res0_c, kNpuNum));
            const double cycles = static_cast<double>(elems) /
                                  std::max(1.0, profile_.ar_elems_per_cycle * std::max(0.12, c_eff));
            return profile_.tiu_cmd_startup_ns + cycles * ns_per_cycle;
        }

        case SimBdcKind::CwBc: {
            const auto& d = cmd.cw_bc;
            const uint64_t elems = static_cast<uint64_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            if (!elems || elems > kAddrMask40) return -1.0;
            const uint64_t elem_b = std::max<uint64_t>(1u, sim_tiu_prec_bits(d.opt_res0_prec) / 8u);
            const double bytes = static_cast<double>(elems * elem_b);
            return profile_.tiu_cmd_startup_ns + bytes / std::max(1.0, profile_.cwbc_gbs_per_core);
        }

        default:
            return profile_.tiu_cmd_startup_ns;
    }
}

double SimTimingEngine::gdma_op_duration_ns(const SimDecodedGdma& cmd,
                                            uint32_t chip_rank,
                                            uint32_t concurrent_ddr_cores,
                                            uint64_t& out_ddr_bytes,
                                            uint64_t& out_l2_bytes,
                                            bool& out_uses_ddr) const noexcept {
    out_ddr_bytes = 0;
    out_l2_bytes = 0;
    out_uses_ddr = false;
    if (cmd.kind == SimGdmaKind::Sys) {
        return 4.0 / std::max(0.1, profile_.tiu_freq_ghz);
    }

    auto classify_space = [](uint64_t addr45) -> int {
        const uint8_t tag = extract_tag(addr45);
        if (tag == kTagLocalMem) return 0; // LMEM
        if (tag == kTagL2Sram || (tag == 0u && addr45 >= kL2SramBaseAddr &&
                                  addr45 < kL2SramBaseAddr + kL2SramSizeBytes)) {
            return 1; // L2 SRAM
        }
        return 2; // DDR / ION
    };

    uint64_t total_bytes = 0;
    // A Gather has two 32-bit extents. Validate the product before
    // multiplying it by the row width or rounding bits up to bytes.
    auto volume = [&](uint64_t rows, uint64_t width, uint64_t bits) {
        if (!rows || !width || rows > (kAddrMask40 * 8) / (width * bits)) return false;
        total_bytes = (rows * width * bits + 7) / 8;
        return true;
    };
    uint32_t row_bytes = 256u;
    uint32_t stride_mul = 1u;
    bool is_gather = false;
    bool scattered_large_gather = false;
    int src_sp = 0;
    int dst_sp = 0;

    if (cmd.kind == SimGdmaKind::Tensor || cmd.kind == SimGdmaKind::Matrix) {
        const bool is_mat = (cmd.kind == SimGdmaKind::Matrix);
        const DmaFormat fmt = is_mat ? cmd.matrix.src_data_format : cmd.tensor.src_data_format;
        const uint64_t elem_bits = sim_dma_format_bits(fmt);
        const uint64_t dn = is_mat ? cmd.matrix.dst_nsize : cmd.tensor.dst_nsize;
        const uint64_t dc = is_mat ? cmd.matrix.dst_csize : cmd.tensor.dst_csize;
        const uint64_t dh = is_mat ? cmd.matrix.dst_hsize : cmd.tensor.dst_hsize;
        const uint64_t dw = is_mat ? cmd.matrix.dst_wsize : cmd.tensor.dst_wsize;
        const uint64_t sn = is_mat ? cmd.matrix.src_nsize : cmd.tensor.src_nsize;
        const uint64_t sc = is_mat ? cmd.matrix.src_csize : cmd.tensor.src_csize;
        const uint64_t sh = is_mat ? cmd.matrix.src_hsize : cmd.tensor.src_hsize;
        const uint64_t sw = is_mat ? cmd.matrix.src_wsize : cmd.tensor.src_wsize;
        const uint8_t str_en = is_mat ? cmd.matrix.stride_enable : cmd.tensor.stride_enable;
        const uint32_t sws = is_mat ? cmd.matrix.src_wstride : cmd.tensor.src_wstride;
        const uint32_t shs = is_mat ? cmd.matrix.src_hstride : cmd.tensor.src_hstride;
        const uint32_t scs = is_mat ? cmd.matrix.src_cstride : cmd.tensor.src_cstride;
        const uint32_t dws = is_mat ? cmd.matrix.dst_wstride : cmd.tensor.dst_wstride;
        const uint32_t dhs = is_mat ? cmd.matrix.dst_hstride : cmd.tensor.dst_hstride;
        const uint32_t dcs = is_mat ? cmd.matrix.dst_cstride : cmd.tensor.dst_cstride;
        const uint8_t fill_en = is_mat ? cmd.matrix.fill_constant_en : cmd.tensor.fill_constant_en;
        const uint64_t s_addr = is_mat ? cmd.matrix.src_addr : cmd.tensor.src_addr;
        const uint64_t d_addr = is_mat ? cmd.matrix.dst_addr : cmd.tensor.dst_addr;

        if (!volume(dn * dc * dh, dw, elem_bits)) return -1.0;
        src_sp = fill_en ? 0 : classify_space(s_addr);
        dst_sp = classify_space(d_addr);

        // Determine true DDR-side contiguity (avoid false strided penalty on contiguous weight tiles)
        auto analyze_ddr_stride = [&](uint64_t n, uint64_t c, uint64_t h, uint64_t w,
                                      uint32_t ws, uint32_t hs, uint32_t cs) {
            if (!str_en) {
                row_bytes = static_cast<uint32_t>(std::min<uint64_t>(total_bytes, 65536ULL));
                stride_mul = 1u;
                return;
            }
            const uint64_t w_b = std::max<uint64_t>(1u, (w * elem_bits + 7ULL) / 8ULL);
            const bool w_contig = (ws <= 1u);
            const bool h_contig = w_contig && (h <= 1u || hs <= w);
            const bool c_contig = h_contig && (c <= 1u || cs <= h * w);
            if (c_contig && n <= 1u) {
                row_bytes = static_cast<uint32_t>(std::min<uint64_t>(total_bytes, 65536ULL));
                stride_mul = 1u;
            } else if (c_contig) {
                row_bytes = static_cast<uint32_t>(std::min<uint64_t>(c * h * w_b, 65536ULL));
                stride_mul = 1u;
            } else if (h_contig) {
                row_bytes = static_cast<uint32_t>(std::min<uint64_t>(h * w_b, 65536ULL));
                const uint64_t hw = std::max<uint64_t>(1u, h * w);
                stride_mul = (cs > hw) ? static_cast<uint32_t>(std::min<uint64_t>(4u, (cs + hw - 1u) / hw)) : 1u;
            } else if (w_contig) {
                row_bytes = static_cast<uint32_t>(std::min<uint64_t>(w_b, 65536ULL));
                const uint64_t ww = std::max<uint64_t>(1u, w);
                stride_mul = (hs > ww) ? static_cast<uint32_t>(std::min<uint64_t>(4u, (hs + ww - 1u) / ww)) : 1u;
            } else {
                row_bytes = static_cast<uint32_t>(std::max<uint64_t>(1u, elem_bits / 8u));
                stride_mul = 4u;
            }
        };

        if (src_sp == 2) {
            analyze_ddr_stride(sn, sc, sh, sw, sws, shs, scs);
        } else if (dst_sp == 2) {
            analyze_ddr_stride(dn, dc, dh, dw, dws, dhs, dcs);
        }
    } else if (cmd.kind == SimGdmaKind::General) {
        const auto& d = cmd.general;
        const uint64_t elem_bits = sim_dma_format_bits(d.src_data_format);
        if (!volume(uint64_t{d.src_nsize} * d.src_csize * d.src_hsize, d.src_wsize, elem_bits)) return -1.0;
        row_bytes = static_cast<uint32_t>(std::min<uint64_t>(total_bytes, 65536ULL));
        stride_mul = 1u;
        src_sp = classify_space(d.src_addr);
        dst_sp = classify_space(d.dst_addr);
    } else if (cmd.kind == SimGdmaKind::Gather) {
        const auto& d = cmd.gather;
        const uint64_t elem_bits = sim_dma_format_bits(d.src_data_format);
        if (!volume(uint64_t{d.dst_csize} * d.dst_hsize, d.dst_wsize, elem_bits)) return -1.0;
        const uint64_t single_row_b =
            std::max<uint64_t>(1u, (static_cast<uint64_t>(d.dst_wsize) * elem_bits + 7ULL) / 8ULL);
        // When a single broadcast index selects contiguous DRAM rows (src_cstride == src_wsize),
        // the DMA issues one contiguous DRAM burst across all dst_csize rows.
        const bool broadcast_contig =
            (d.index_csize <= 1u && d.index_hsize <= 1u && d.dst_hsize <= 1u &&
             d.src_cstride == d.src_wsize && d.src_wsize == d.dst_wsize);
        const uint64_t eff_row_b = broadcast_contig
                                       ? std::min<uint64_t>(total_bytes, 65536ULL)
                                       : single_row_b;
        row_bytes = static_cast<uint32_t>(std::min<uint64_t>(eff_row_b, 65536ULL));
        is_gather = true;
        // Large scattered multi-row gather (>= 256 KiB across multi-MiB DRAM tables) exceeds
        // the per-core LPDDR5X open-page row-buffer working set and incurs bank precharge misses.
        scattered_large_gather = !broadcast_contig && (total_bytes >= 262144ULL);
        src_sp = classify_space(d.src_addr);
        dst_sp = classify_space(d.dst_addr);
    }

    if (!total_bytes) return -1.0;
    const auto& mem = profile_.hw.mem_for_chip(chip_rank);
    const bool ddr_src = (src_sp == 2);
    const bool ddr_dst = (dst_sp == 2);
    const bool l2_touch = (src_sp == 1 || dst_sp == 1);

    if (ddr_src || ddr_dst) {
        out_uses_ddr = true;
        const uint64_t traffic_bytes = (ddr_src && ddr_dst) ? (2ULL * total_bytes) : total_bytes;
        out_ddr_bytes = traffic_bytes;
        if (l2_touch) out_l2_bytes = total_bytes;

        const uint32_t conc = std::max<uint32_t>(1u, concurrent_ddr_cores);

        // DDR <-> L2 SRAM uses measured silicon DMA_general DDR<->L2 curves
        if (l2_touch) {
            const double agg_l2_ddr = (ddr_src ? mem.ddr_to_l2_gbs : mem.l2_to_ddr_gbs) * profile_.ddr_bw_scale;
            const double per_core_bw = agg_l2_ddr / static_cast<double>(conc);
            return profile_.gdma_setup_ns + static_cast<double>(traffic_bytes) / std::max(1.0, per_core_bw);
        }

        // LPDDR5X <-> LMEM: use real silicon size-dependent 1c/2c/4c curves from hw_profile.hpp.
        // Pipelined streaming tiles >= 4 KiB keep LPDDR5X DRAM rows open across consecutive descriptors
        // across the 4 LPDDR5X channels (fixed 256 KiB streaming window, independent of core count).
        // Note: gather_eff_* and strided_4x_eff_* in hw_profile.hpp were calibrated relative to the
        // sustained 256 KiB+ contiguous burst curve, so do NOT double-penalize gather/strided tiles
        // by also dropping down to the small-packet curve.
        const size_t agg_bytes = static_cast<size_t>(traffic_bytes) * static_cast<size_t>(conc);
        const size_t eff_curve_bytes = (traffic_bytes >= 4096u)
                                           ? std::max<size_t>(agg_bytes, 262144u)
                                           : agg_bytes;
        const bool is_write = (ddr_dst && !ddr_src);
        const double agg_bw = profile_.ddr_aggregate_bw_gbps(conc, chip_rank, eff_curve_bytes, is_write);
        double eff = 1.0;
        if (is_gather) {
            eff = std::clamp(mem.gdma_gather_efficiency(row_bytes) * profile_.gdma_gather_scale, 0.08, 1.0);
            if (scattered_large_gather) {
                eff = std::max(0.08, eff * 0.48);
            }
        } else if (stride_mul > 1u) {
            eff = std::clamp(mem.gdma_strided_efficiency(row_bytes, stride_mul) * profile_.gdma_strided_scale, 0.15, 1.0);
        }
        const double per_core_bw = std::max(0.5, (agg_bw / static_cast<double>(conc)) * eff);
        // hw_profile ddr_curves already capture DRAM startup latency for >= 4 KiB;
        // add back-to-back descriptor prefetch issue overhead (~45 ns) for pipelined streams.
        const double issue_ns = (agg_bytes < 4096u) ? (profile_.gdma_setup_ns * 0.5)
                                                    : (profile_.gdma_setup_ns * 0.20);
        return issue_ns + static_cast<double>(traffic_bytes) / per_core_bw;
    }

    if (l2_touch) {
        out_l2_bytes = total_bytes;
        return profile_.l2_sram_lat_ns + static_cast<double>(total_bytes) / std::max(1.0, mem.l2_to_l2_gbs);
    }

    // LMEM-to-LMEM internal copy
    return profile_.gdma_setup_ns * 0.5 + static_cast<double>(total_bytes) / std::max(1.0, mem.lmem_copy_gbs_core);
}

double SimTimingEngine::cdma_transfer_ns(uint64_t bytes, bool is_reduce, bool is_switch, bool is_cascade,
                                         uint32_t hops) const noexcept {
    if (bytes == 0u) return 0.0;
    const auto& ic = profile_.hw.interconnect;
    const auto& curve = is_switch
                            ? (is_reduce ? ic.c2c_sw_ar_pp_us : ic.c2c_sw_sr_pp_us)
                            : (is_reduce ? ic.c2c_ar_pp_us : ic.c2c_sr_pp_us);
    double us = InterconnectProfile::interp_curve_us(curve, static_cast<size_t>(bytes));
    if (is_switch) {
        // Real-silicon PCIe Switch curves (c2c_sw_*) already include switch cut-through overhead.
        // Apply unity-at-default scaling for any explicit JSON profile override on EP/fabric/C2C
        // bandwidth or C2C/switch hop latency so default anchor accuracy is preserved identically.
        const double r_c2c = ic.c2c_sw_bidir_ar_peak_gbs / std::max(1e-6, profile_.c2c_bw_gbps);
        const double r_ep  = ic.c2c_sw_uni_peak_gbs / std::max(1e-6, profile_.pcie_sw_ep_bw_gbps);
        const double r_fab = ic.rc_shared_host_bw_gbs / std::max(1e-6, profile_.pcie_sw_fabric_bw_gbps);
        const double max_r = std::max({r_c2c, r_ep, r_fab});
        const double min_r = std::min({r_c2c, r_ep, r_fab});
        const double bw_scale = (max_r > 1.0) ? max_r : ((min_r < 1.0) ? min_r : 1.0);
        const double base_lat = std::min(us, ic.c2c_hop_fixed_lat_us + ic.switch_hop_overhead_us);
        const double payload_us = std::max(0.0, us - base_lat);
        const double lat_delta = (profile_.c2c_lat_us - ic.c2c_hop_fixed_lat_us) +
                                 (profile_.pcie_sw_hop_lat_us - ic.switch_hop_overhead_us);
        us = std::max(0.0, base_lat + lat_delta + payload_us * bw_scale);
    } else {
        const double r_c2c = ic.c2c_bidir_ar_peak_gbs / std::max(1e-6, profile_.c2c_bw_gbps);
        const double r_cas = is_cascade
                                 ? (ic.cascade_link_bw_gbs / std::max(1e-6, profile_.pcie_cascade_link_bw_gbps))
                                 : 1.0;
        const double max_r = std::max(r_c2c, r_cas);
        const double min_r = std::min(r_c2c, r_cas);
        const double bw_scale = (max_r > 1.0) ? max_r : ((min_r < 1.0) ? min_r : 1.0);
        const double base_lat = std::min(us, ic.c2c_hop_fixed_lat_us);
        const double payload_us = std::max(0.0, us - base_lat);
        const double lat_delta = profile_.c2c_lat_us - ic.c2c_hop_fixed_lat_us;
        us = std::max(0.0, base_lat + lat_delta + payload_us * bw_scale);
        if (is_cascade && hops > 1u) {
            us += static_cast<double>(hops - 1u) * profile_.pcie_cascade_hop_lat_us;
        }
    }
    return us * 1e3;
}

namespace {

constexpr uint8_t kSimTagLayerWeights = 9u;
constexpr uint8_t kSimTagLogitsOut = 12u;

struct Mm2WeightHit {
    uint32_t core = 0u;
    uint64_t src_addr = 0ULL;
    uint32_t m_rows = 0u;
};

struct CoreWeightTracker {
    static constexpr size_t kCap = 32u;
    std::array<uint32_t, kCap> keys{};
    std::array<uint64_t, kCap> vals{};
    uint32_t count = 0u;
    uint32_t rr = 0u;

    uint64_t find(uint32_t lmem_addr) const noexcept {
        for (uint32_t i = 0; i < count; ++i) {
            if (keys[i] == lmem_addr) return vals[i];
        }
        return 0ULL;
    }

    void set(uint32_t lmem_addr, uint64_t src_addr) noexcept {
        for (uint32_t i = 0; i < count; ++i) {
            if (keys[i] == lmem_addr) {
                vals[i] = src_addr;
                return;
            }
        }
        if (count < kCap) {
            keys[count] = lmem_addr;
            vals[count] = src_addr;
            ++count;
        } else {
            keys[rr] = lmem_addr;
            vals[rr] = src_addr;
            rr = (rr + 1u) % kCap;
        }
    }

    void erase(uint32_t lmem_addr) noexcept {
        for (uint32_t i = 0; i < count; ++i) {
            if (keys[i] == lmem_addr) {
                --count;
                keys[i] = keys[count];
                vals[i] = vals[count];
                return;
            }
        }
    }

    void observe_gdma(const SimDecodedGdma& g, bool track_weights, uint64_t tag9_phys_base,
                      bool& out_writes_logits, uint64_t& out_logits_bytes) noexcept {
        uint64_t s_addr = 0ULL;
        uint64_t d_addr = 0ULL;
        uint64_t total_b = 0ULL;
        if (g.kind == SimGdmaKind::Tensor) {
            s_addr = g.tensor.fill_constant_en ? 0ULL : g.tensor.src_addr;
            d_addr = g.tensor.dst_addr;
            const uint64_t bits = sim_dma_format_bits(g.tensor.src_data_format);
            total_b = (static_cast<uint64_t>(g.tensor.dst_nsize) * g.tensor.dst_csize *
                       g.tensor.dst_hsize * g.tensor.dst_wsize * bits + 7ULL) / 8ULL;
        } else if (g.kind == SimGdmaKind::Matrix) {
            s_addr = g.matrix.fill_constant_en ? 0ULL : g.matrix.src_addr;
            d_addr = g.matrix.dst_addr;
            const uint64_t bits = sim_dma_format_bits(g.matrix.src_data_format);
            total_b = (static_cast<uint64_t>(g.matrix.dst_nsize) * g.matrix.dst_csize *
                       g.matrix.dst_hsize * g.matrix.dst_wsize * bits + 7ULL) / 8ULL;
        } else if (g.kind == SimGdmaKind::General) {
            s_addr = g.general.src_addr;
            d_addr = g.general.dst_addr;
            const uint64_t bits = sim_dma_format_bits(g.general.src_data_format);
            total_b = (static_cast<uint64_t>(g.general.src_nsize) * g.general.src_csize *
                       g.general.src_hsize * g.general.src_wsize * bits + 7ULL) / 8ULL;
        } else {
            return;
        }
        if (extract_tag(d_addr) == kSimTagLogitsOut && total_b > 0ULL) {
            out_writes_logits = true;
            out_logits_bytes += total_b;
        }
        if (track_weights && extract_tag(d_addr) == kTagLocalMem) {
            const uint32_t d_off = static_cast<uint32_t>(extract_offset(d_addr));
            if (extract_tag(s_addr) == kSimTagLayerWeights && total_b >= 256ULL) {
                const uint64_t w_key = (tag9_phys_base != 0ULL)
                                           ? (tag9_phys_base + extract_offset(s_addr))
                                           : s_addr;
                set(d_off, w_key);
            } else {
                erase(d_off);
            }
        }
    }

    void observe_bdc(const SimDecodedBdc& b, uint32_t core_idx,
                     std::vector<Mm2WeightHit>& hits,
                     uint64_t anchor_check,
                     bool& out_touched_anchor) noexcept {
        if (b.kind == SimBdcKind::RqDq) {
            const uint64_t s = find(b.rq_dq.opd0_addr);
            if (s != 0ULL) set(b.rq_dq.res0_addr, s);
            else erase(b.rq_dq.res0_addr);
        } else if (b.kind == SimBdcKind::Ar) {
            uint64_t s = find(b.ar.opd0_addr);
            if (s == 0ULL && b.ar.opt_opd1_const == 0u && b.ar.tsk_opd_num >= 2u) {
                s = find(b.ar.opd1_addr);
            }
            if (s != 0ULL) set(b.ar.res0_addr, s);
            else erase(b.ar.res0_addr);
        } else if (b.kind == SimBdcKind::Mm2) {
            const uint32_t k_dim = (b.mm2.tsk_eu_typ == Mm2EuType::NN) ? b.mm2.opd1_c : b.mm2.opd1_w;
            const uint64_t s1 = find(b.mm2.opd1_addr);
            const uint64_t s0 = find(b.mm2.opd0_addr);
            if (anchor_check != 0ULL && (s1 == anchor_check || s0 == anchor_check)) {
                out_touched_anchor = true;
            }
            if (b.mm2.opt_res_add == 0u && b.mm2.res0_w >= 16u && k_dim >= 32u && s1 != 0ULL) {
                hits.push_back(Mm2WeightHit{core_idx, s1, b.mm2.res0_c});
            }
            erase(b.mm2.res0_addr);
        }
    }
};

uint32_t resolve_anchor_weight_tokens(const std::vector<Mm2WeightHit>& hits,
                                      std::atomic<uint64_t>& anchor_w_addr) noexcept {
    if (hits.empty()) return 0u;
    uint64_t anchor = anchor_w_addr.load(std::memory_order_relaxed);
    if (anchor == 0ULL) {
        uint64_t cand = hits.front().src_addr;
        for (const auto& h : hits) {
            if (h.core == 0u) {
                cand = h.src_addr;
                break;
            }
        }
        uint64_t expected = 0ULL;
        if (anchor_w_addr.compare_exchange_strong(expected, cand, std::memory_order_relaxed)) {
            anchor = cand;
        } else {
            anchor = expected;
        }
    }
    uint32_t sum_m = 0u;
    for (const auto& h : hits) {
        if (h.src_addr == anchor) sum_m += h.m_rows;
    }
    return sum_m;
}

void infer_phase_and_tokens(const std::array<const std::vector<SimDecodedBdc>*, kCoreNum>& bdc_streams,
                            uint32_t num_cores,
                            uint64_t total_tiu_flops,
                            uint64_t total_ddr_bytes,
                            SimPhaseKind& out_phase,
                            uint32_t& out_tokens,
                            uint32_t& out_max_m,
                            uint32_t& out_min_m) noexcept {
    // Classify Prefill vs Decode strictly by physical arithmetic intensity (FLOPs / DDR byte)
    // and projection MM2 M-dimension distribution (zero model-name hardcoding):
    //   - Decode (M=1..8): memory-bandwidth bound, AI < 16 FLOPs/Byte, non-transposed M <= 8
    //   - Prefill (M>=16): compute/reuse bound, projection M >= 16 (or high AI)
    uint32_t min_proj_m = UINT32_MAX;
    uint32_t max_proj_m = 0;
    uint32_t proj_mm2_count = 0;
    uint32_t large_m_count = 0;
    for (uint32_t c = 0; c < num_cores; ++c) {
        if (!bdc_streams[c]) continue;
        for (const auto& b : *bdc_streams[c]) {
            if (b.kind == SimBdcKind::Mm2) {
                const uint32_t k_dim = (b.mm2.tsk_eu_typ == Mm2EuType::NN) ? b.mm2.opd1_c : b.mm2.opd1_w;
                // Exclude decode-transposed MM2 (res0_w == 1 where res0_c is tn, not M)
                if (b.mm2.res0_w >= 16u && k_dim >= 32u) {
                    ++proj_mm2_count;
                    min_proj_m = std::min<uint32_t>(min_proj_m, b.mm2.res0_c);
                    max_proj_m = std::max<uint32_t>(max_proj_m, b.mm2.res0_c);
                    if (b.mm2.res0_c >= 16u) ++large_m_count;
                }
            }
        }
    }
    out_max_m = max_proj_m;
    out_min_m = (min_proj_m == UINT32_MAX) ? 0u : min_proj_m;

    const double ai = (total_ddr_bytes > 0)
                          ? (static_cast<double>(total_tiu_flops) / static_cast<double>(total_ddr_bytes))
                          : 0.0;
    // Projection MM2 with M <= 16 and low AI (< 14) is Decode (M=1..8, 4-stream HC, or k<=16 Latent MoE);
    // Prefill has M >= 32 (even sparse MoE with AI >= 8) or 16 <= M < 32 with AI >= 14.
    if ((proj_mm2_count > 0 && large_m_count > 0 &&
         ((max_proj_m >= 32u && ai >= 8.0) || (max_proj_m >= 16u && ai >= 14.0))) ||
        (proj_mm2_count == 0 && ai >= 14.0)) {
        out_phase = SimPhaseKind::Prefill;
        out_tokens = std::max<uint32_t>(1u, max_proj_m);
    } else {
        out_phase = SimPhaseKind::Decode;
        out_tokens = 1u;
    }
}

} // namespace

LaunchTimingSample SimTimingEngine::simulate_single_chip_launch(
    int dev_id,
    uint32_t num_cores,
    const std::array<std::vector<SimDecodedBdc>, kCoreNum>& bdc_streams,
    const std::array<std::vector<SimDecodedGdma>, kCoreNum>& gdma_streams,
    uint32_t group_repeat) {
    std::array<const std::vector<SimDecodedBdc>*, kCoreNum> bptrs{};
    std::array<const std::vector<SimDecodedGdma>*, kCoreNum> gptrs{};
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        bptrs[c] = &bdc_streams[c];
        gptrs[c] = &gdma_streams[c];
    }
    return simulate_single_chip_launch_ptrs(dev_id, num_cores, bptrs, gptrs, group_repeat);
}

LaunchTimingSample SimTimingEngine::simulate_single_chip_launch_ptrs(
    int dev_id,
    uint32_t num_cores,
    const std::array<const std::vector<SimDecodedBdc>*, kCoreNum>& bdc_streams,
    const std::array<const std::vector<SimDecodedGdma>*, kCoreNum>& gdma_streams,
    uint32_t group_repeat,
    uint64_t dynamic_jit_bytes,
    uint64_t tag9_phys_base) {
    LaunchTimingSample out;
    out.dev_id = dev_id;
    out.num_cores = num_cores;
    out.chip_count = 1u;
    out.is_multi_chip = false;
    out.dynamic_jit_bytes = dynamic_jit_bytes;
    if (!CoreTopology::is_supported_width(num_cores) || dev_id < 0 ||
        static_cast<size_t>(dev_id) >= topo_.num_devices()) {
        out.valid = false;
        return out;
    }
    const uint32_t nc = num_cores;
    const uint32_t reps = std::max<uint32_t>(1u, group_repeat);
    const uint32_t chip_rank = static_cast<uint32_t>(std::max(0, dev_id));
    const bool track_anchor_weights = (dev_id == 0);
    const uint64_t anchor_snapshot = prefill_anchor_w_addr_.load(std::memory_order_relaxed);
    std::array<CoreWeightTracker, kCoreNum> weight_trackers{};
    std::vector<Mm2WeightHit> mm2_weight_hits;
    bool touched_anchor_weight = false;
    bool writes_logits_tag = false;
    uint64_t logits_write_bytes = 0ULL;

    static const std::vector<SimDecodedBdc> kEmptyBdc;
    static const std::vector<SimDecodedGdma> kEmptyGdma;
    auto bdc_at = [&](uint32_t c) -> const std::vector<SimDecodedBdc>& {
        return bdc_streams[c] ? *bdc_streams[c] : kEmptyBdc;
    };
    auto gdma_at = [&](uint32_t c) -> const std::vector<SimDecodedGdma>& {
        return gdma_streams[c] ? *gdma_streams[c] : kEmptyGdma;
    };

    std::array<size_t, kCoreNum> bdc_pc{};
    std::array<size_t, kCoreNum> gdma_pc{};
    std::array<double, kCoreNum> t_bdc{};
    std::array<double, kCoreNum> t_gdma{};
    std::array<double, kCoreNum> active_bdc{};
    std::array<double, kCoreNum> active_gdma{};

    std::array<std::vector<double>, kCoreNum> bdc_done_ts;
    std::array<std::vector<double>, kCoreNum> gdma_done_ts;
    for (uint32_t c = 0; c < nc; ++c) {
        bdc_done_ts[c].resize(bdc_at(c).size() + 1u, 0.0);
        gdma_done_ts[c].resize(gdma_at(c).size() + 1u, 0.0);
    }

    std::array<uint32_t, 512> total_sends{};
    std::array<std::vector<double>, 512> barrier_max_ts;
    std::array<std::array<uint32_t, 512>, kCoreNum * 2u> wait_round{};

    uint64_t total_ddr_b = 0;
    uint64_t total_l2_b = 0;
    uint64_t total_flops = 0;
    uint64_t total_mm2_flops = 0;
    uint64_t total_bdc = 0;
    uint64_t total_gdma = 0;
    uint64_t total_sync = 0;

    // Determine active DDR core count (distinct from single-core utility ops)
    uint32_t active_ddr_cores = 0;
    for (uint32_t c = 0; c < nc; ++c) {
        if (gdma_at(c).size() > 2u) ++active_ddr_cores;
    }
    if (active_ddr_cores == 0u) {
        for (uint32_t c = 0; c < nc; ++c) {
            if (!gdma_at(c).empty()) ++active_ddr_cores;
        }
    }
    if (active_ddr_cores == 0u) active_ddr_cores = 1u;

    std::array<double, 8> bdc_kind_ns{};
    std::array<uint64_t, 8> bdc_kind_cnt{};
    std::array<double, 6> gdma_kind_ns{};
    std::array<uint64_t, 6> gdma_kind_cnt{};
    double mm2_weighted_m_num = 0.0;
    double mm2_weighted_m_den = 0.0;
    std::array<uint32_t, kCoreNum> last_ar_dst_addr{};
    std::array<bool, kCoreNum> has_last_ar_dst{};
    std::array<uint32_t, kCoreNum> int8_chain_depth{};

    while (true) {
        bool progressed = false;
        bool any_active = false;

        for (uint32_t c = 0; c < nc; ++c) {
            const auto& bvec = bdc_at(c);
            const auto& gvec = gdma_at(c);
            while (bdc_pc[c] < bvec.size()) {
                any_active = true;
                const auto& b = bvec[bdc_pc[c]];
                const uint32_t req_gdma =
                    (b.kind == SimBdcKind::Sys) ? b.dep_id : (b.dep_enable ? b.dep_id : 0u);
                if (gdma_pc[c] < req_gdma) break;

                double start = t_bdc[c];
                if (req_gdma > 0 && req_gdma <= gdma_done_ts[c].size() - 1u) {
                    start = std::max(start, gdma_done_ts[c][req_gdma]);
                }

                if (b.kind == SimBdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::WaitMsg) {
                    const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                    const uint32_t cnt = static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu);
                    const uint32_t eng = c * 2u;
                    const uint32_t rnd = wait_round[eng][mid];
                    if (total_sends[mid] < (rnd + 1u) * cnt) break;
                    double b_ts = (rnd < barrier_max_ts[mid].size()) ? barrier_max_ts[mid][rnd] : start;
                    t_bdc[c] = std::max(start, b_ts) + profile_.msg_sync_ns;
                    wait_round[eng][mid]++;
                } else if (b.kind == SimBdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::SendMsg) {
                    const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                    const uint32_t cnt = std::max<uint32_t>(1u, static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu));
                    const uint32_t rnd = total_sends[mid] / cnt;
                    if (barrier_max_ts[mid].size() <= rnd) barrier_max_ts[mid].resize(rnd + 1u, 0.0);
                    barrier_max_ts[mid][rnd] = std::max(barrier_max_ts[mid][rnd], start);
                    total_sends[mid]++;
                    total_sync++;
                    t_bdc[c] = start + 4.0;
                } else {
                    uint64_t flops = 0;
                    double dur = bdc_op_duration_ns(b, flops);
                    if (dur < 0.0 || !std::isfinite(dur)) {
                        out.valid = false;
                        return out;
                    }
                    // Back-to-back LMEM RAW hazard across deep dependent INT8 ALU chains
                    // (depth >= 3, e.g. multi-step software nibble/sub-byte dequantization;
                    // 2-op hardware bit-plane unpacks do not stall the TIU pipeline).
                    if (b.kind == SimBdcKind::Ar &&
                        b.ar.opt_res0_prec == TiuPrec::Int8 && b.ar.opt_opd0_prec == TiuPrec::Int8) {
                        if (has_last_ar_dst[c] &&
                            (b.ar.opd0_addr == last_ar_dst_addr[c] ||
                             (!b.ar.opt_opd1_const && b.ar.tsk_opd_num >= 2u &&
                              b.ar.opd1_addr == last_ar_dst_addr[c]))) {
                            int8_chain_depth[c]++;
                            if (int8_chain_depth[c] >= 4u) {
                                // Deep dependent INT8 ALU chain (depth >= 4, e.g. multi-step software
                                // nibble dequantization): LMEM 2R/1W port hazard + RAW forwarding stall.
                                dur = dur * 5.45 + 56.0 / std::max(0.1, profile_.tiu_freq_ghz);
                            }
                        } else {
                            int8_chain_depth[c] = 1u;
                        }
                        last_ar_dst_addr[c] = b.ar.res0_addr;
                        has_last_ar_dst[c] = true;
                    } else {
                        has_last_ar_dst[c] = false;
                        int8_chain_depth[c] = 0u;
                    }
                    t_bdc[c] = start + dur;
                    active_bdc[c] += dur;
                    total_flops += flops;
                    if (b.kind == SimBdcKind::Mm2) total_mm2_flops += flops;
                    const size_t ki = std::min<size_t>(7u, static_cast<size_t>(b.kind));
                    bdc_kind_ns[ki] += dur;
                    bdc_kind_cnt[ki]++;
                    if (b.kind == SimBdcKind::Mm2 && flops > 0) {
                        mm2_weighted_m_num += static_cast<double>(b.mm2.res0_c) * static_cast<double>(flops);
                        mm2_weighted_m_den += static_cast<double>(flops);
                    }
                    if (track_anchor_weights) {
                        weight_trackers[c].observe_bdc(b, c, mm2_weight_hits,
                                                       anchor_snapshot, touched_anchor_weight);
                    }
                }

                bdc_pc[c]++;
                bdc_done_ts[c][bdc_pc[c]] = t_bdc[c];
                total_bdc++;
                progressed = true;
            }

            while (gdma_pc[c] < gvec.size()) {
                any_active = true;
                const auto& g = gvec[gdma_pc[c]];
                const uint32_t req_bdc =
                    (g.kind == SimGdmaKind::Sys) ? g.dep_id : (g.dep_enable ? g.dep_id : 0u);
                if (bdc_pc[c] < req_bdc) break;

                double start = t_gdma[c];
                if (req_bdc > 0 && req_bdc <= bdc_done_ts[c].size() - 1u) {
                    start = std::max(start, bdc_done_ts[c][req_bdc]);
                }

                if (g.kind == SimGdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::WaitMsg) {
                    const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                    const uint32_t cnt = static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu);
                    const uint32_t eng = c * 2u + 1u;
                    const uint32_t rnd = wait_round[eng][mid];
                    if (total_sends[mid] < (rnd + 1u) * cnt) break;
                    double b_ts = (rnd < barrier_max_ts[mid].size()) ? barrier_max_ts[mid][rnd] : start;
                    t_gdma[c] = std::max(start, b_ts) + profile_.msg_sync_ns;
                    wait_round[eng][mid]++;
                } else if (g.kind == SimGdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::SendMsg) {
                    const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                    const uint32_t cnt = std::max<uint32_t>(
                        1u, static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu));
                    const uint32_t rnd = total_sends[mid] / cnt;
                    if (barrier_max_ts[mid].size() <= rnd) barrier_max_ts[mid].resize(rnd + 1u, 0.0);
                    barrier_max_ts[mid][rnd] = std::max(barrier_max_ts[mid][rnd], start);
                    total_sends[mid]++;
                    total_sync++;
                    t_gdma[c] = start + 4.0;
                } else {
                    uint64_t ddr_b = 0, l2_b = 0;
                    bool uses_ddr = false;
                    const double dur = gdma_op_duration_ns(g, chip_rank, active_ddr_cores, ddr_b, l2_b, uses_ddr);
                    if (dur < 0.0 || !std::isfinite(dur)) {
                        out.valid = false;
                        return out;
                    }
                    t_gdma[c] = start + dur;
                    active_gdma[c] += dur;
                    total_ddr_b += ddr_b;
                    total_l2_b += l2_b;
                    const size_t gi = std::min<size_t>(5u, static_cast<size_t>(g.kind));
                    gdma_kind_ns[gi] += dur;
                    gdma_kind_cnt[gi]++;
                    weight_trackers[c].observe_gdma(g, track_anchor_weights, tag9_phys_base,
                                                    writes_logits_tag, logits_write_bytes);
                }

                gdma_pc[c]++;
                gdma_done_ts[c][gdma_pc[c]] = t_gdma[c];
                total_gdma++;
                progressed = true;
            }
        }

        if (!any_active) break;
        if (!progressed) {
            out.valid = false;
            return out;
        }
    }

    double makespan_ns = 0.0;
    double sum_tiu_ns = 0.0;
    double sum_gdma_ns = 0.0;
    for (uint32_t c = 0; c < nc; ++c) {
        makespan_ns = std::max(makespan_ns, std::max(t_bdc[c], t_gdma[c]));
        sum_tiu_ns += active_bdc[c];
        sum_gdma_ns += active_gdma[c];
    }

    if (trace_enabled_ && (total_flops > 1000000ULL || total_ddr_b > 50000000ULL)) {
        const double inv = 1e-6 / std::max<double>(1.0, static_cast<double>(nc));
        std::fprintf(stderr,
                     "  [sim-ops] dev=%d nc=%u BDC(ms/c): mm2=%.3f(avgM=%.1f) ar=%.3f dq2=%.3f cwbc=%.3f sfu=%.3f red=%.3f cmp=%.3f | "
                     "GDMA(ms/c): ten=%.3f mat=%.3f gen=%.3f gath=%.3f | makespan=%.3f\n",
                     dev_id, nc,
                     bdc_kind_ns[1] * inv,
                     (mm2_weighted_m_den > 0.0) ? (mm2_weighted_m_num / mm2_weighted_m_den) : 0.0,
                     bdc_kind_ns[2] * inv, bdc_kind_ns[3] * inv, bdc_kind_ns[4] * inv,
                     bdc_kind_ns[5] * inv, bdc_kind_ns[6] * inv, bdc_kind_ns[7] * inv,
                     gdma_kind_ns[1] * inv, gdma_kind_ns[2] * inv, gdma_kind_ns[3] * inv,
                     gdma_kind_ns[5] * inv, makespan_ns * 1e-6);
    }

    const double avg_tiu_ns = (nc > 0) ? (sum_tiu_ns / nc) : 0.0;
    const double avg_gdma_ns = (nc > 0) ? (sum_gdma_ns / nc) : 0.0;
    const double busy_union_ns = std::min(makespan_ns, std::max(avg_tiu_ns, avg_gdma_ns));
    const double bubble_ns = std::max(0.0, makespan_ns - busy_union_ns);

    const double scale = static_cast<double>(reps);
    out.tiu_ms = (avg_tiu_ns * scale) * 1e-6;
    out.gdma_ms = (avg_gdma_ns * scale) * 1e-6;
    out.bubble_ms = (bubble_ns * scale) * 1e-6;
    // Full launch+sync RTT when host synchronized before this launch; pipelined back-to-back
    // launch_async enqueues into the MCU ring buffer while the previous launch executes (~0.5x RTT).
    bool synced = true;
    {
        std::lock_guard<std::mutex> lk(mu_);
        synced = dev_synced_since_launch_[std::min<uint32_t>(chip_rank, 3u)];
    }
    const double fw_us = profile_.fw_launch_us(nc, chip_rank, /*with_sccl=*/false);
    out.fw_ms = (synced ? fw_us : (fw_us * 0.50)) * 1e-3;

    infer_phase_and_tokens(bdc_streams, nc, total_flops, total_ddr_b,
                           out.phase, out.inferred_tokens, out.max_mm2_m, out.min_mm2_m);

    out.writes_logits_tag = writes_logits_tag;
    out.logits_write_bytes = logits_write_bytes * reps;
    if (track_anchor_weights && out.phase == SimPhaseKind::Prefill) {
        out.anchor_weight_tokens =
            resolve_anchor_weight_tokens(mm2_weight_hits, prefill_anchor_w_addr_) * reps;
    }
    out.touches_anchor_weight = touched_anchor_weight || (out.anchor_weight_tokens > 0u);

    // Per-launch host serialization/dispatch overhead; per-decode-token fixed graph+sampling
    // overhead (host_dispatch_us + logits readback/argmax) is accounted once per token in summarize().
    out.host_ms = (out.phase == SimPhaseKind::Decode && total_flops > 0)
                      ? (profile_.host_per_layer_us * 1e-3)
                      : (profile_.hw.soc_host.serialize_fullnet_us * 1e-3 +
                         profile_.host_prefill_per_tok_us * static_cast<double>(out.inferred_tokens) * 1e-3);
    out.total_ms = (makespan_ns * scale) * 1e-6 + out.fw_ms + out.host_ms;
    out.bdc_cmds = total_bdc * reps;
    out.gdma_cmds = total_gdma * reps;
    out.msg_sync_barriers = total_sync * reps;
    out.ddr_bytes = total_ddr_b * reps;
    out.l2_bytes = total_l2_b * reps;
    out.tiu_flops = total_flops * reps;
    out.mm2_flops = total_mm2_flops * reps;

    return out;
}

LaunchTimingSample SimTimingEngine::simulate_multi_chip_launch(
    uint32_t chip_num,
    uint32_t num_cores,
    const std::vector<std::array<std::vector<SimDecodedBdc>, kCoreNum>>& rank_bdc,
    const std::vector<std::array<std::vector<SimDecodedGdma>, kCoreNum>>& rank_gdma,
    const std::vector<std::vector<SimDecodedCdma>>& rank_cdma,
    uint64_t dynamic_jit_bytes,
    uint64_t r0_tag9_phys_base, uint32_t first_dev) {
    LaunchTimingSample out;
    out.dev_id = static_cast<int>(first_dev);
    out.num_cores = num_cores;
    out.is_multi_chip = true;
    out.dynamic_jit_bytes = dynamic_jit_bytes;
    if (!CoreTopology::is_supported_width(num_cores) || (chip_num != 2 && chip_num != 4) ||
        chip_num > topo_.num_devices() || first_dev > topo_.num_devices() - chip_num ||
        rank_bdc.size() != chip_num || rank_gdma.size() != chip_num || rank_cdma.size() != chip_num) {
        out.valid = false;
        return out;
    }
    const uint32_t nr = chip_num;
    out.chip_count = nr;
    const uint32_t nc = num_cores;
    const uint64_t anchor_snapshot = prefill_anchor_w_addr_.load(std::memory_order_relaxed);
    std::array<CoreWeightTracker, kCoreNum> r0_weight_trackers{};
    std::vector<Mm2WeightHit> r0_mm2_weight_hits;
    bool r0_touched_anchor = false;
    bool writes_logits_tag = false;
    uint64_t logits_write_bytes = 0ULL;
    std::array<uint64_t, 4> rank_logits_write_bytes{};

    struct RankClock {
        std::array<size_t, kCoreNum> bdc_pc{};
        std::array<size_t, kCoreNum> gdma_pc{};
        size_t cdma_pc = 0;
        std::array<double, kCoreNum> t_bdc{};
        std::array<double, kCoreNum> t_gdma{};
        double t_cdma = 0.0;
        std::array<double, kCoreNum> active_bdc{};
        std::array<double, kCoreNum> active_gdma{};
        double active_cdma = 0.0;
        std::array<std::vector<double>, kCoreNum> bdc_done_ts;
        std::array<std::vector<double>, kCoreNum> gdma_done_ts;
        std::array<uint32_t, 512> total_sends{};
        std::array<std::vector<double>, 512> barrier_max_ts;
        std::array<std::array<uint32_t, 512>, kCoreNum * 2u + 1u> wait_round{};
        std::array<uint32_t, kCoreNum> last_ar_dst_addr{};
        std::array<bool, kCoreNum> has_last_ar_dst{};
        std::array<uint32_t, kCoreNum> int8_chain_depth{};
        uint32_t active_ddr_cores = 1u;
    };

    std::vector<RankClock> ranks(nr);
    for (uint32_t r = 0; r < nr; ++r) {
        uint32_t adc = 0u;
        for (uint32_t c = 0; c < nc; ++c) {
            ranks[r].bdc_done_ts[c].resize(rank_bdc[r][c].size() + 1u, 0.0);
            ranks[r].gdma_done_ts[c].resize(rank_gdma[r][c].size() + 1u, 0.0);
            if (rank_gdma[r][c].size() > 2u) ++adc;
        }
        if (adc == 0u) {
            for (uint32_t c = 0; c < nc; ++c) {
                if (!rank_gdma[r][c].empty()) ++adc;
            }
        }
        ranks[r].active_ddr_cores = std::max<uint32_t>(1u, adc);
    }

    uint64_t total_ddr_b = 0;
    uint64_t total_l2_b = 0;
    uint64_t total_flops = 0;
    uint64_t total_mm2_flops = 0;
    uint64_t total_bdc = 0;
    uint64_t total_gdma = 0;
    uint64_t total_cdma = 0;
    uint64_t total_sync = 0;

    const bool is_switch_topo = (topo_.kind == SimTopoKind::DualPcieSw ||
                                 topo_.kind == SimTopoKind::QuadPcieSw);
    const bool is_cascade_topo = (topo_.kind == SimTopoKind::QuadPcieCascade);
    std::array<bool, 4> cascade_expect_inner = {false, false, false, false};
    std::array<bool, 4> cascade_just_did_inner = {false, false, false, false};
    uint32_t butterfly_step = 0u;

    auto at_send_recv = [&](uint32_t r) -> bool {
        return r < rank_cdma.size() &&
               ranks[r].cdma_pc + 1u < rank_cdma[r].size() &&
               rank_cdma[r][ranks[r].cdma_pc].kind == SimCdmaKind::Send &&
               rank_cdma[r][ranks[r].cdma_pc + 1u].kind == SimCdmaKind::Recv;
    };

    while (true) {
        bool progressed = false;
        bool any_active = false;

        for (uint32_t r = 0; r < nr; ++r) {
            auto& rk = ranks[r];
            for (uint32_t c = 0; c < nc; ++c) {
                while (rk.bdc_pc[c] < rank_bdc[r][c].size()) {
                    any_active = true;
                    const auto& b = rank_bdc[r][c][rk.bdc_pc[c]];
                    const uint32_t req_gdma =
                        (b.kind == SimBdcKind::Sys) ? b.dep_id : (b.dep_enable ? b.dep_id : 0u);
                    if (rk.gdma_pc[c] < req_gdma) break;
                    double start = rk.t_bdc[c];
                    if (req_gdma > 0 && req_gdma <= rk.gdma_done_ts[c].size() - 1u) {
                        start = std::max(start, rk.gdma_done_ts[c][req_gdma]);
                    }
                    if (b.kind == SimBdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::WaitMsg) {
                        const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                        const uint32_t cnt = static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu);
                        const uint32_t eng = c * 2u;
                        const uint32_t rnd = rk.wait_round[eng][mid];
                        if (rk.total_sends[mid] < (rnd + 1u) * cnt) break;
                        double b_ts = (rnd < rk.barrier_max_ts[mid].size()) ? rk.barrier_max_ts[mid][rnd] : start;
                        rk.t_bdc[c] = std::max(start, b_ts) + profile_.msg_sync_ns;
                        rk.wait_round[eng][mid]++;
                    } else if (b.kind == SimBdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::SendMsg) {
                        const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                        const uint32_t cnt = std::max<uint32_t>(1u, static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu));
                        const uint32_t rnd = rk.total_sends[mid] / cnt;
                        if (rk.barrier_max_ts[mid].size() <= rnd) rk.barrier_max_ts[mid].resize(rnd + 1u, 0.0);
                        rk.barrier_max_ts[mid][rnd] = std::max(rk.barrier_max_ts[mid][rnd], start);
                        rk.total_sends[mid]++;
                        total_sync++;
                        rk.t_bdc[c] = start + 4.0;
                    } else {
                        uint64_t flops = 0;
                        double dur = bdc_op_duration_ns(b, flops);
                        if (dur < 0.0 || !std::isfinite(dur)) {
                            out.valid = false;
                            return out;
                        }
                        if (b.kind == SimBdcKind::Ar &&
                            b.ar.opt_res0_prec == TiuPrec::Int8 && b.ar.opt_opd0_prec == TiuPrec::Int8) {
                            if (rk.has_last_ar_dst[c] &&
                                (b.ar.opd0_addr == rk.last_ar_dst_addr[c] ||
                                 (!b.ar.opt_opd1_const && b.ar.tsk_opd_num >= 2u &&
                                  b.ar.opd1_addr == rk.last_ar_dst_addr[c]))) {
                                rk.int8_chain_depth[c]++;
                                if (rk.int8_chain_depth[c] >= 4u) {
                                    dur = dur * 5.45 + 56.0 / std::max(0.1, profile_.tiu_freq_ghz);
                                }
                            } else {
                                rk.int8_chain_depth[c] = 1u;
                            }
                            rk.last_ar_dst_addr[c] = b.ar.res0_addr;
                            rk.has_last_ar_dst[c] = true;
                        } else {
                            rk.has_last_ar_dst[c] = false;
                            rk.int8_chain_depth[c] = 0u;
                        }
                        rk.t_bdc[c] = start + dur;
                        rk.active_bdc[c] += dur;
                        total_flops += flops;
                        if (b.kind == SimBdcKind::Mm2) total_mm2_flops += flops;
                        if (r == 0u) {
                            r0_weight_trackers[c].observe_bdc(b, c, r0_mm2_weight_hits,
                                                              anchor_snapshot, r0_touched_anchor);
                        }
                    }
                    rk.bdc_pc[c]++;
                    rk.bdc_done_ts[c][rk.bdc_pc[c]] = rk.t_bdc[c];
                    total_bdc++;
                    progressed = true;
                }

                while (rk.gdma_pc[c] < rank_gdma[r][c].size()) {
                    any_active = true;
                    const auto& g = rank_gdma[r][c][rk.gdma_pc[c]];
                    const uint32_t req_bdc =
                        (g.kind == SimGdmaKind::Sys) ? g.dep_id : (g.dep_enable ? g.dep_id : 0u);
                    if (rk.bdc_pc[c] < req_bdc) break;
                    double start = rk.t_gdma[c];
                    if (req_bdc > 0 && req_bdc <= rk.bdc_done_ts[c].size() - 1u) {
                        start = std::max(start, rk.bdc_done_ts[c][req_bdc]);
                    }
                    if (g.kind == SimGdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::WaitMsg) {
                        const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                        const uint32_t cnt = static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu);
                        const uint32_t eng = c * 2u + 1u;
                        const uint32_t rnd = rk.wait_round[eng][mid];
                        if (rk.total_sends[mid] < (rnd + 1u) * cnt) break;
                        double b_ts = (rnd < rk.barrier_max_ts[mid].size()) ? rk.barrier_max_ts[mid][rnd] : start;
                        rk.t_gdma[c] = std::max(start, b_ts) + profile_.msg_sync_ns;
                        rk.wait_round[eng][mid]++;
                    } else if (g.kind == SimGdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::SendMsg) {
                        const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                        const uint32_t cnt = std::max<uint32_t>(
                            1u, static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu));
                        const uint32_t rnd = rk.total_sends[mid] / cnt;
                        if (rk.barrier_max_ts[mid].size() <= rnd) rk.barrier_max_ts[mid].resize(rnd + 1u, 0.0);
                        rk.barrier_max_ts[mid][rnd] = std::max(rk.barrier_max_ts[mid][rnd], start);
                        rk.total_sends[mid]++;
                        total_sync++;
                        rk.t_gdma[c] = start + 4.0;
                    } else {
                        uint64_t ddr_b = 0, l2_b = 0;
                        bool uses_ddr = false;
                        const double dur = gdma_op_duration_ns(g, first_dev + r, rk.active_ddr_cores,
                                                               ddr_b, l2_b, uses_ddr);
                        if (dur < 0.0 || !std::isfinite(dur)) {
                            out.valid = false;
                            return out;
                        }
                        rk.t_gdma[c] = start + dur;
                        rk.active_gdma[c] += dur;
                        total_ddr_b += ddr_b;
                        total_l2_b += l2_b;
                        uint64_t r_logits_b = 0ULL;
                        if (r == 0u) {
                            r0_weight_trackers[c].observe_gdma(g, /*track_weights=*/true, r0_tag9_phys_base,
                                                               writes_logits_tag, r_logits_b);
                        } else {
                            CoreWeightTracker dummy;
                            dummy.observe_gdma(g, /*track_weights=*/false, 0ULL,
                                               writes_logits_tag, r_logits_b);
                        }
                        if (r_logits_b > 0ULL) {
                            if (r < rank_logits_write_bytes.size()) {
                                rank_logits_write_bytes[r] += r_logits_b;
                            }
                            logits_write_bytes += r_logits_b;
                        }
                    }
                    rk.gdma_pc[c]++;
                    rk.gdma_done_ts[c][rk.gdma_pc[c]] = rk.t_gdma[c];
                    total_gdma++;
                    progressed = true;
                }
            }

            if (r < rank_cdma.size()) {
                while (rk.cdma_pc < rank_cdma[r].size()) {
                    any_active = true;
                    const auto& cd = rank_cdma[r][rk.cdma_pc];
                    if (cd.kind != SimCdmaKind::Sys) break;
                    if (!sim_cdma_supported(cd.sys)) {
                        out.valid = false;
                        return out;
                    }
                    if (cd.sys.sp_func == CdmaSysSpFunc::TxWaitMsg) {
                        const uint16_t mid = cd.sys.msg_id;
                        const uint32_t cnt = cd.sys.msg_cnt;
                        const uint32_t eng = kCoreNum * 2u;
                        const uint32_t rnd = rk.wait_round[eng][mid];
                        if (rk.total_sends[mid] < (rnd + 1u) * cnt) break;
                        double b_ts = (rnd < rk.barrier_max_ts[mid].size()) ? rk.barrier_max_ts[mid][rnd] : rk.t_cdma;
                        rk.t_cdma = std::max(rk.t_cdma, b_ts) + profile_.msg_sync_ns;
                        rk.wait_round[eng][mid]++;
                    } else if (cd.sys.sp_func == CdmaSysSpFunc::TxSendMsg) {
                        const uint16_t mid = cd.sys.msg_id;
                        const uint32_t cnt = std::max<uint32_t>(1u, static_cast<uint32_t>(cd.sys.msg_cnt));
                        const uint32_t rnd = rk.total_sends[mid] / cnt;
                        if (rk.barrier_max_ts[mid].size() <= rnd) rk.barrier_max_ts[mid].resize(rnd + 1u, 0.0);
                        rk.barrier_max_ts[mid][rnd] = std::max(rk.barrier_max_ts[mid][rnd], rk.t_cdma);
                        rk.total_sends[mid]++;
                        total_sync++;
                        rk.t_cdma += 4.0;
                    }
                    rk.cdma_pc++;
                    total_cdma++;
                    progressed = true;
                }
            }
        }

        bool use_cascade_step = (nr == 4u && is_cascade_topo);
        if (!use_cascade_step && nr == 4u) {
            if (cascade_expect_inner[1] || cascade_expect_inner[2] ||
                cascade_just_did_inner[1] || cascade_just_did_inner[2]) {
                use_cascade_step = true;
            } else if (at_send_recv(0u) && at_send_recv(1u)) {
                const auto& s0 = rank_cdma[0][ranks[0].cdma_pc].send;
                const auto& r0 = rank_cdma[0][ranks[0].cdma_pc + 1u].recv;
                const auto& r1 = rank_cdma[1][ranks[1].cdma_pc + 1u].recv;
                if (s0.n_elems < 4u && r0.reduce_op == CdmaReduceOp::Nop && r1.reduce_op == CdmaReduceOp::Add) {
                    use_cascade_step = true;
                }
            }
        }

        if (use_cascade_step && nr == 4u) {
            auto time_bidir_pair = [&](uint32_t a, uint32_t b) {
                const auto& sa = rank_cdma[a][ranks[a].cdma_pc].send;
                const auto& ra = rank_cdma[a][ranks[a].cdma_pc + 1u].recv;
                const auto& sb = rank_cdma[b][ranks[b].cdma_pc].send;
                const auto& rb = rank_cdma[b][ranks[b].cdma_pc + 1u].recv;
                if (!sim_cdma_supported(sa, rb) || !sim_cdma_supported(sb, ra)) {
                    out.valid = false;
                    return;
                }
                const uint64_t ba = static_cast<uint64_t>(sa.n_elems) *
                                    std::max<uint64_t>(1u, sim_dma_format_bits(sa.src_data_format) / 8u);
                const uint64_t bb = static_cast<uint64_t>(sb.n_elems) *
                                    std::max<uint64_t>(1u, sim_dma_format_bits(sb.src_data_format) / 8u);
                const bool is_red = (ra.reduce_op != CdmaReduceOp::Nop || rb.reduce_op != CdmaReduceOp::Nop);
                const double xfer_ns = cdma_transfer_ns(std::max(ba, bb), is_red, is_switch_topo,
                                                        is_cascade_topo, /*hops=*/1u);
                const double start = std::max(ranks[a].t_cdma, ranks[b].t_cdma);
                ranks[a].t_cdma = start + xfer_ns;
                ranks[b].t_cdma = start + xfer_ns;
                ranks[a].active_cdma += xfer_ns;
                ranks[b].active_cdma += xfer_ns;
                ranks[a].cdma_pc += 2u;
                ranks[b].cdma_pc += 2u;
                total_cdma += 4u;
                progressed = true;
            };

            if (at_send_recv(0u) && at_send_recv(1u) && !cascade_expect_inner[1]) {
                const bool inner_add = (rank_cdma[1][ranks[1].cdma_pc + 1u].recv.reduce_op == CdmaReduceOp::Add);
                time_bidir_pair(0u, 1u);
                if (!out.valid) return out;
                if (inner_add) {
                    cascade_expect_inner[1] = true;
                    cascade_just_did_inner[1] = false;
                } else if (cascade_just_did_inner[1]) {
                    cascade_expect_inner[1] = false;
                    cascade_just_did_inner[1] = false;
                } else {
                    cascade_expect_inner[1] = true;
                }
            }
            if (at_send_recv(2u) && at_send_recv(3u) && !cascade_expect_inner[2]) {
                const bool inner_add = (rank_cdma[2][ranks[2].cdma_pc + 1u].recv.reduce_op == CdmaReduceOp::Add);
                time_bidir_pair(2u, 3u);
                if (!out.valid) return out;
                if (inner_add) {
                    cascade_expect_inner[2] = true;
                    cascade_just_did_inner[2] = false;
                } else if (cascade_just_did_inner[2]) {
                    cascade_expect_inner[2] = false;
                    cascade_just_did_inner[2] = false;
                } else {
                    cascade_expect_inner[2] = true;
                }
            }
            if (at_send_recv(1u) && at_send_recv(2u) &&
                cascade_expect_inner[1] && cascade_expect_inner[2]) {
                time_bidir_pair(1u, 2u);
                if (!out.valid) return out;
                cascade_expect_inner[1] = false;
                cascade_expect_inner[2] = false;
                cascade_just_did_inner[1] = true;
                cascade_just_did_inner[2] = true;
            }
        } else {
            // Synchronized cross-chip CDMA Send+Recv rendezvous across all ranks
            // (Dual C2C, 4-chip Switch Butterfly, or 4-chip Switch Ring)
            bool all_cdma_ready = (rank_cdma.size() >= nr);
            for (uint32_t r = 0; r < nr && all_cdma_ready; ++r) {
                if (!at_send_recv(r)) all_cdma_ready = false;
            }
            if (all_cdma_ready) {
                bool is_butterfly = (nr == 4u);
                if (is_butterfly) {
                    const auto& s0 = rank_cdma[0][ranks[0].cdma_pc].send;
                    for (uint32_t r = 1u; r < 4u; ++r) {
                        const auto& sr = rank_cdma[r][ranks[r].cdma_pc].send;
                        if (sr.src_addr != s0.src_addr || sr.n_elems != s0.n_elems) {
                            is_butterfly = false;
                            break;
                        }
                    }
                }
                if (is_butterfly) {
                    const uint32_t xor_mask = (butterfly_step & 1u) ? 2u : 1u;
                    const std::array<std::pair<uint32_t, uint32_t>, 2> pairs = {
                        std::make_pair(0u, xor_mask),
                        std::make_pair(3u ^ xor_mask, 3u),
                    };
                    for (const auto& pr : pairs) {
                        const uint32_t a = pr.first;
                        const uint32_t b = pr.second;
                        const auto& sa = rank_cdma[a][ranks[a].cdma_pc].send;
                        const auto& ra = rank_cdma[a][ranks[a].cdma_pc + 1u].recv;
                        const auto& sb = rank_cdma[b][ranks[b].cdma_pc].send;
                        const auto& rb = rank_cdma[b][ranks[b].cdma_pc + 1u].recv;
                        if (!sim_cdma_supported(sa, rb) || !sim_cdma_supported(sb, ra)) {
                            out.valid = false;
                            return out;
                        }
                        const uint64_t ba = static_cast<uint64_t>(sa.n_elems) *
                                            std::max<uint64_t>(1u, sim_dma_format_bits(sa.src_data_format) / 8u);
                        const uint64_t bb = static_cast<uint64_t>(sb.n_elems) *
                                            std::max<uint64_t>(1u, sim_dma_format_bits(sb.src_data_format) / 8u);
                        const bool is_red = (ra.reduce_op != CdmaReduceOp::Nop || rb.reduce_op != CdmaReduceOp::Nop);
                        const double xfer_ns = cdma_transfer_ns(std::max(ba, bb), is_red,
                                                                is_switch_topo, is_cascade_topo, 1u);
                        const double start = std::max(ranks[a].t_cdma, ranks[b].t_cdma);
                        ranks[a].t_cdma = start + xfer_ns;
                        ranks[b].t_cdma = start + xfer_ns;
                        ranks[a].active_cdma += xfer_ns;
                        ranks[b].active_cdma += xfer_ns;
                        ranks[a].cdma_pc += 2u;
                        ranks[b].cdma_pc += 2u;
                        total_cdma += 4u;
                    }
                    ++butterfly_step;
                    progressed = true;
                } else {
                    double rendezvous_start = 0.0;
                    uint64_t max_bytes = 0;
                    bool any_reduce = false;
                    for (uint32_t r = 0; r < nr; ++r) {
                        rendezvous_start = std::max(rendezvous_start, ranks[r].t_cdma);
                        const auto& s = rank_cdma[r][ranks[r].cdma_pc].send;
                        const auto& rc = rank_cdma[r][ranks[r].cdma_pc + 1u].recv;
                        const uint32_t dst = (r + 1u) % nr;
                        if (!sim_cdma_supported(s, rank_cdma[dst][ranks[dst].cdma_pc + 1u].recv)) {
                            out.valid = false;
                            return out;
                        }
                        const uint64_t elem_b = sim_dma_format_bits(s.src_data_format) / 8u;
                        max_bytes = std::max(max_bytes, static_cast<uint64_t>(s.n_elems) * elem_b);
                        if (rc.reduce_op != CdmaReduceOp::Nop) any_reduce = true;
                    }
                    const double xfer_ns = cdma_transfer_ns(max_bytes, any_reduce, is_switch_topo, is_cascade_topo, 1u);
                    for (uint32_t r = 0; r < nr; ++r) {
                        ranks[r].t_cdma = rendezvous_start + xfer_ns;
                        ranks[r].active_cdma += xfer_ns;
                        ranks[r].cdma_pc += 2u;
                        total_cdma += 2u;
                    }
                    progressed = true;
                }
            }
        }

        if (!any_active) break;
        if (!progressed) {
            out.valid = false;
            return out;
        }
    }

    double makespan_ns = 0.0;
    double sum_tiu_ns = 0.0;
    double sum_gdma_ns = 0.0;
    double max_cdma_ns = 0.0;
    for (uint32_t r = 0; r < nr; ++r) {
        max_cdma_ns = std::max(max_cdma_ns, ranks[r].active_cdma);
        makespan_ns = std::max(makespan_ns, ranks[r].t_cdma);
        for (uint32_t c = 0; c < nc; ++c) {
            makespan_ns = std::max(makespan_ns, std::max(ranks[r].t_bdc[c], ranks[r].t_gdma[c]));
            sum_tiu_ns += ranks[r].active_bdc[c];
            sum_gdma_ns += ranks[r].active_gdma[c];
        }
    }

    const double avg_tiu_ns = sum_tiu_ns / std::max<double>(1.0, static_cast<double>(nr * nc));
    const double avg_gdma_ns = sum_gdma_ns / std::max<double>(1.0, static_cast<double>(nr * nc));
    const double busy_union_ns = std::min(makespan_ns, std::max({avg_tiu_ns, avg_gdma_ns, max_cdma_ns}));
    const double bubble_ns = std::max(0.0, makespan_ns - busy_union_ns);

    out.tiu_ms = avg_tiu_ns * 1e-6;
    out.gdma_ms = avg_gdma_ns * 1e-6;
    out.interconnect_ms = max_cdma_ns * 1e-6;
    out.bubble_ms = bubble_ns * 1e-6;

    // Worst-case rank launch RTT (EP + SCCL rendezvous)
    double max_fw_us = 0.0;
    for (uint32_t r = 0; r < nr; ++r) {
        max_fw_us = std::max(max_fw_us, profile_.fw_launch_us(nc, first_dev + r, /*with_sccl=*/true));
    }
    out.fw_ms = max_fw_us * 1e-3;

    std::array<const std::vector<SimDecodedBdc>*, kCoreNum> r0_ptrs{};
    for (uint32_t c = 0; c < kCoreNum; ++c) r0_ptrs[c] = &rank_bdc[0][c];
    infer_phase_and_tokens(r0_ptrs, nc, total_flops / nr, total_ddr_b / nr,
                           out.phase, out.inferred_tokens, out.max_mm2_m, out.min_mm2_m);

    out.writes_logits_tag = writes_logits_tag;
    out.logits_write_bytes = logits_write_bytes;
    out.rank_logits_write_bytes = rank_logits_write_bytes;
    if (out.phase == SimPhaseKind::Prefill) {
        out.anchor_weight_tokens =
            resolve_anchor_weight_tokens(r0_mm2_weight_hits, prefill_anchor_w_addr_);
    }
    out.touches_anchor_weight = r0_touched_anchor || (out.anchor_weight_tokens > 0u);

    out.host_ms = (out.phase == SimPhaseKind::Decode && total_flops > 0)
                      ? (profile_.host_per_layer_us * 1e-3)
                      : (profile_.hw.soc_host.serialize_fullnet_us * 1e-3 +
                         profile_.host_prefill_per_tok_us * static_cast<double>(out.inferred_tokens) * 1e-3);
    out.total_ms = makespan_ns * 1e-6 + out.fw_ms + out.host_ms;
    out.bdc_cmds = total_bdc;
    out.gdma_cmds = total_gdma;
    out.cdma_cmds = total_cdma;
    out.msg_sync_barriers = total_sync;
    out.ddr_bytes = total_ddr_b;
    out.l2_bytes = total_l2_b;
    out.tiu_flops = total_flops;
    out.mm2_flops = total_mm2_flops;

    return out;
}

double SimTimingEngine::record_interconnect_transfer(int src_dev, int dst_dev, uint64_t bytes,
                                                     bool is_direct_mmap, bool is_allreduce,
                                                     uint32_t concurrent_flows) {
    if (!bytes || src_dev == dst_dev || src_dev < 0 || dst_dev < 0 ||
        static_cast<size_t>(src_dev) >= topo_.num_devices() ||
        static_cast<size_t>(dst_dev) >= topo_.num_devices()) return 0.0;
    const uint32_t flows = std::max<uint32_t>(1u, concurrent_flows);
    double dur_us = 0.0;

    std::lock_guard<std::mutex> lk(mu_);
    const auto& ic = profile_.hw.interconnect;

    if ((topo_.kind == SimTopoKind::DualC2c || topo_.kind == SimTopoKind::DualPcieSw) && !is_direct_mmap) {
        dur_us = is_allreduce
                     ? ic.estimate_c2c_allreduce_us(static_cast<size_t>(bytes), true)
                     : ic.estimate_c2c_p2p_us(static_cast<size_t>(bytes),
                                              static_cast<uint32_t>(std::max(0, src_dev)),
                                              static_cast<uint32_t>(std::max(0, dst_dev)),
                                              flows, true);
        if (topo_.kind == SimTopoKind::DualPcieSw) {
            const double r_c2c = ic.c2c_sw_bidir_ar_peak_gbs / std::max(1e-6, profile_.c2c_bw_gbps);
            const double r_ep  = ic.c2c_sw_uni_peak_gbs / std::max(1e-6, profile_.pcie_sw_ep_bw_gbps);
            const double r_fab = ic.rc_shared_host_bw_gbs / std::max(1e-6, profile_.pcie_sw_fabric_bw_gbps);
            const double max_r = std::max({r_c2c, r_ep, r_fab});
            const double min_r = std::min({r_c2c, r_ep, r_fab});
            const double bw_scale = (max_r > 1.0) ? max_r : ((min_r < 1.0) ? min_r : 1.0);
            const double base_lat = std::min(dur_us, ic.c2c_hop_fixed_lat_us + ic.switch_hop_overhead_us);
            const double lat_delta = (profile_.c2c_lat_us - ic.c2c_hop_fixed_lat_us) +
                                     (profile_.pcie_sw_hop_lat_us - ic.switch_hop_overhead_us);
            dur_us = std::max(0.0, base_lat + lat_delta + std::max(0.0, dur_us - base_lat) * bw_scale);
        } else {
            const double r_c2c = ic.c2c_bidir_ar_peak_gbs / std::max(1e-6, profile_.c2c_bw_gbps);
            const double base_lat = std::min(dur_us, ic.c2c_hop_fixed_lat_us);
            const double lat_delta = profile_.c2c_lat_us - ic.c2c_hop_fixed_lat_us;
            dur_us = std::max(0.0, base_lat + lat_delta + std::max(0.0, dur_us - base_lat) * r_c2c);
        }
        if (topo_.kind == SimTopoKind::DualPcieSw && dur_us >= 0.0 && std::isfinite(dur_us * 1e3)) {
            const double dur_ns = dur_us * 1e3;
            const int s_idx = std::clamp(src_dev, 0, 3);
            const int d_idx = std::clamp(dst_dev, 0, 3);
            const double start = std::max({ep_link_clock_ns_[s_idx], ep_link_clock_ns_[d_idx], switch_fabric_clock_ns_});
            const double finish = start + dur_ns;
            ep_link_clock_ns_[s_idx] = finish;
            ep_link_clock_ns_[d_idx] = finish;
            switch_fabric_clock_ns_ = start + dur_ns / static_cast<double>(flows);
        }
    } else if (topo_.kind == SimTopoKind::QuadPcieSw) {
        if (is_allreduce) {
            dur_us = ic.estimate_host_allreduce_us(static_cast<size_t>(bytes), false);
        } else {
            dur_us = ic.estimate_c2c_p2p_us(static_cast<size_t>(bytes),
                                            static_cast<uint32_t>(std::max(0, src_dev)),
                                            static_cast<uint32_t>(std::max(0, dst_dev)),
                                            flows, true);
            // PCIe host-mediated copy fallback is slower than raw C2C P2P
            if (!is_direct_mmap) {
                const double host_copy_us = InterconnectProfile::interp_curve_us(
                    ic.c2c_sw_host_staging_copy_us, static_cast<size_t>(bytes));
                const double eff_rc_bw = std::max(1.0, profile_.pcie_sw_fabric_bw_gbps * 0.85);
                const double rc_scale = (flows > 1u)
                                            ? std::max(1.0, (static_cast<double>(flows) * ic.switch_per_ep_host_dma_gbs) /
                                                                eff_rc_bw)
                                            : 1.0;
                dur_us = std::max(dur_us, host_copy_us * rc_scale);
            }
        }
        {
            const double r_c2c = ic.c2c_sw_bidir_ar_peak_gbs / std::max(1e-6, profile_.c2c_bw_gbps);
            const double r_ep  = ic.c2c_sw_uni_peak_gbs / std::max(1e-6, profile_.pcie_sw_ep_bw_gbps);
            const double r_fab = ic.rc_shared_host_bw_gbs / std::max(1e-6, profile_.pcie_sw_fabric_bw_gbps);
            const double max_r = std::max({r_c2c, r_ep, r_fab});
            const double min_r = std::min({r_c2c, r_ep, r_fab});
            const double bw_scale = (max_r > 1.0) ? max_r : ((min_r < 1.0) ? min_r : 1.0);
            const double base_lat = std::min(dur_us, ic.c2c_hop_fixed_lat_us + ic.switch_hop_overhead_us);
            const double lat_delta = (profile_.c2c_lat_us - ic.c2c_hop_fixed_lat_us) +
                                     (profile_.pcie_sw_hop_lat_us - ic.switch_hop_overhead_us);
            dur_us = std::max(0.0, base_lat + lat_delta + std::max(0.0, dur_us - base_lat) * bw_scale);
        }
        if (!(dur_us >= 0.0) || !std::isfinite(dur_us * 1e3)) return 0.0;
        const double dur_ns = dur_us * 1e3;
        const int s_idx = std::clamp(src_dev, 0, 3);
        const int d_idx = std::clamp(dst_dev, 0, 3);
        const double start = std::max({ep_link_clock_ns_[s_idx], ep_link_clock_ns_[d_idx], switch_fabric_clock_ns_});
        const double finish = start + dur_ns;
        ep_link_clock_ns_[s_idx] = finish;
        ep_link_clock_ns_[d_idx] = finish;
        switch_fabric_clock_ns_ = start + dur_ns / static_cast<double>(flows);
    } else if (topo_.kind == SimTopoKind::QuadPcieCascade) {
        const int lo = std::clamp(std::min(src_dev, dst_dev), 0, 3);
        const int hi = std::clamp(std::max(src_dev, dst_dev), 0, 3);
        const int hops = std::max(1, hi - lo);
        if (is_allreduce) {
            dur_us = ic.estimate_host_allreduce_us(static_cast<size_t>(bytes), false);
        } else {
            const double host_copy_us = InterconnectProfile::interp_curve_us(
                ic.host_staging_copy_us, static_cast<size_t>(bytes));
            const double hop_extra_us = static_cast<double>(hops - 1) * ic.cascade_per_hop_lat_us * 4.0;
            const double cong = (flows > 1u) ? (static_cast<double>(flows) / std::max(1e-6, ic.cascade_multi_flow_eff)) : 1.0;
            dur_us = (host_copy_us + hop_extra_us) * cong;
        }
        if (!(dur_us >= 0.0) || !std::isfinite(dur_us * 1e3)) return 0.0;
        const double dur_ns = dur_us * 1e3;
        double bottleneck_start = 0.0;
        for (int k = lo; k < hi && k < 3; ++k) {
            bottleneck_start = std::max(bottleneck_start, cascade_link_clock_ns_[k]);
        }
        const double finish = bottleneck_start + dur_ns;
        for (int k = lo; k < hi && k < 3; ++k) {
            cascade_link_clock_ns_[k] = finish;
        }
    } else if (is_direct_mmap) {
        dur_us = InterconnectProfile::interp_curve_us(
            is_allreduce ? ic.direct_mmap_ar_us : ic.direct_mmap_copy_us,
            static_cast<size_t>(bytes));
    } else {
        dur_us = InterconnectProfile::interp_curve_us(
            is_allreduce ? ic.host_staging_ar_us : ic.host_staging_copy_us,
            static_cast<size_t>(bytes));
    }

    if (!(dur_us >= 0.0) || !std::isfinite(dur_us)) return 0.0;
    const double dur_ms = dur_us * 1e-3;
    extra_interconnect_ms_ += dur_ms;
    extra_interconnect_bytes_ += std::min(bytes, UINT64_MAX - extra_interconnect_bytes_);
    return dur_ms;
}

void SimTimingEngine::observe_host_transfer(int dev_id, SimHostXferKind kind, uint64_t bytes,
                                            bool is_repeated_buf, uint64_t alloc_id) {
    if (dev_id < 0 || static_cast<size_t>(dev_id) >= topo_.num_devices()) return;
    if (!bytes || bytes > kAddrMask40) return;
    std::lock_guard<std::mutex> lk(mu_);

    const uint32_t d = static_cast<uint32_t>(std::clamp(dev_id, 0, 3));
    const auto& host_p = profile_.hw.host_for_chip(d);
    double xfer_us = 0.0;
    switch (kind) {
        case SimHostXferKind::S2D:
            xfer_us = InterconnectProfile::interp_curve_us(host_p.dma_s2d_us, static_cast<size_t>(bytes));
            break;
        case SimHostXferKind::D2S:
            xfer_us = InterconnectProfile::interp_curve_us(host_p.dma_d2s_us, static_cast<size_t>(bytes));
            break;
        case SimHostXferKind::Flush:
            xfer_us = host_p.supports_mmap
                          ? InterconnectProfile::interp_curve_us(host_p.mmap_s2d_us, static_cast<size_t>(bytes))
                          : 0.0;
            break;
        case SimHostXferKind::Invalidate:
            xfer_us = host_p.supports_mmap
                          ? InterconnectProfile::interp_curve_us(host_p.mmap_d2s_us, static_cast<size_t>(bytes))
                          : 0.0;
            break;
    }

    const double xfer_ms = xfer_us * 1e-3;
    if (!has_any_launch_) {
        // Record bounded tail of non-cmd-buf S2D/Flush transfers before Launch #0. Only entries
        // whose alloc_id is later written again during runtime inference (not one-time model
        // weight uploads) are recovered as Pass-0 pre-launch input staging in summarize().
        // Keep only the latest write per (dev_id, kind, alloc_id, bytes) so init/warmup clears
        // never double-count Pass-0 staging.
        if (alloc_id != 0u && xfer_ms > 0.0 &&
            (kind == SimHostXferKind::S2D || kind == SimHostXferKind::Flush)) {
            pre_first_launch_xfers_.erase(
                std::remove_if(pre_first_launch_xfers_.begin(), pre_first_launch_xfers_.end(),
                               [&](const PreFirstLaunchXfer& e) {
                                   return e.dev_id == dev_id && e.kind == kind &&
                                          e.alloc_id == alloc_id && e.bytes == bytes;
                               }),
                pre_first_launch_xfers_.end());
            if (pre_first_launch_xfers_.size() >= 32u) {
                pre_first_launch_xfers_.erase(pre_first_launch_xfers_.begin());
            }
            pre_first_launch_xfers_.push_back(PreFirstLaunchXfer{dev_id, kind, bytes, xfer_ms, alloc_id});
        }
        return;
    }
    if (trace_enabled_ && bytes >= 4096u) {
        const char* kn = (kind == SimHostXferKind::S2D) ? "S2D"
                         : (kind == SimHostXferKind::D2S) ? "D2S"
                         : (kind == SimHostXferKind::Flush) ? "FLUSH" : "INV";
        std::fprintf(stderr, "  [sim-xfer] dev=%d kind=%s bytes=%llu phase=%s infl=%u xfer_ms=%.3f\n",
                     dev_id, kn, static_cast<unsigned long long>(bytes),
                     last_phase_ == SimPhaseKind::Prefill ? "PP" : "TG",
                     dev_inflight_launches_[d], xfer_ms);
    }
    // A zero-FLOP cache clear can contain SYS commands. Local setup
    // reads that follow it (e.g. weight packing) are neither AR/PP
    // downloads nor steady-state Decode transfers.
    if (!samples_.empty() && samples_.back().dev_id == dev_id && !samples_.back().tiu_flops &&
        (kind == SimHostXferKind::D2S || kind == SimHostXferKind::Invalidate)) return;
    const uint32_t n_devs_u = static_cast<uint32_t>(std::min<size_t>(4u, topo_.num_devices()));
    const uint32_t all_mask = (n_devs_u >= 1u) ? ((1u << n_devs_u) - 1u) : 1u;

    if (kind == SimHostXferKind::S2D) {
        last_s2d_bytes_[d] = bytes;
    }
    // ReadyMultiIon reads Tag-12 shards in parallel across all ranks (even or 16-aligned uneven),
    // while Replicated multi-chip LM head only downloads Rank 0. Match each rank against its exact
    // observed ISA Tag-12 write byte count so both uneven sharded and Replicated heads are exact.
    if (n_devs_u > 1 && isa_logits_n_writers_ > 1u && !samples_.empty() &&
        samples_.back().writes_logits_tag && xfer_us > 0 && !dev_inflight_launches_[d] &&
        (kind == SimHostXferKind::D2S || kind == SimHostXferKind::Invalidate)) {
        uint64_t expected_d = last_isa_rank_logits_bytes_[d];
        if (expected_d == 0u && observed_isa_logits_bytes_ > 0u &&
            (observed_isa_logits_bytes_ % n_devs_u) == 0u) {
            expected_d = observed_isa_logits_bytes_ / n_devs_u;
        }
        if (expected_d > 0u && bytes == expected_d) {
            logits_read_mask_ |= 1u << d;
            logits_read_us_[d] = xfer_us;
            logits_read_bytes_[d] = bytes;
            if (logits_read_mask_ == all_mask) {
                uint64_t sum_bytes = 0u;
                double max_us = 0.0;
                for (uint32_t r = 0; r < n_devs_u; ++r) {
                    sum_bytes += logits_read_bytes_[r];
                    max_us = std::max(max_us, logits_read_us_[r]);
                }
                if (sum_bytes == observed_isa_logits_bytes_) {
                    observed_sharded_logits_bytes_ = sum_bytes;
                    observed_sharded_read_us_ = max_us;
                    observed_replicated_logits_bytes_ = 0u;
                    observed_replicated_read_us_ = 0.0;
                }
            }
            return;
        }
    }
    if (recent_xfers_.size() >= 16u) recent_xfers_.erase(recent_xfers_.begin());
    recent_xfers_.push_back(HostXferEvent{dev_id, kind, bytes, dev_clock_ms_[d]});

    // Track concurrent downloads across ranks for HostStaging AllReduce (pure EP or FORCE_HOST_XFER=1).
    // On SoC+EP with FORCE_HOST_XFER=1, rank 0 downloads via Invalidate+mmap while EP ranks use D2S.
    const bool is_host_ar_dl =
        (kind == SimHostXferKind::D2S) ||
        (kind == SimHostXferKind::Invalidate && force_host_xfer_env_);
    if (is_host_ar_dl && topo_.num_devices() > 1u &&
        (matched_tp_sibling_ever_ || force_host_xfer_env_) && !saw_pp_handoff_) {
        bool placed = false;
        for (auto& slot : pending_host_ar_) {
            if (slot.bytes == bytes && slot.s2d_mask == 0u && ((slot.d2s_mask & (1u << d)) == 0u)) {
                slot.d2s_mask |= (1u << d);
                placed = true;
                break;
            }
        }
        if (!placed) pending_host_ar_.push_back({bytes, 1u << d, 0u});
    }

    // Detect cross-device handoff (PP) or Host AllReduce (TP C2C=0) from exact DeviceLink protocol:
    //   1) DirectMmapDma AllReduce (!FORCE_HOST_XFER, N==2): D2S(p, B) ... FLUSH(m, B) -> S2D(p, B)
    //   2) HostStaging AllReduce (pure EP or FORCE_HOST_XFER=1): N x {D2S|INV}(r, B) -> N x {S2D|FLUSH}(r, B)
    //   3) DirectMmapDma PP Copy (SoC->EP): INV(src, B) -> S2D(dst, B)
    //   4) DirectMmapDma PP Copy (EP->SoC): D2S(src, B) -> FLUSH(dst, B)
    //   5) HostStaging PP Copy: D2S(src, B) -> S2D(dst, B)
    bool handled = false;
    bool is_logits_readback = false;

    auto apply_tp_allreduce = [&](double base_link_ms, uint32_t mask_ranks, bool is_cont, bool is_direct_mmap) {
        saw_tp_ar_ = true;
        saw_pp_handoff_ = false;
        bool async_overlap = false;
        if (is_cont) {
            async_overlap = last_ar_was_async_;
        } else {
            for (uint32_t r = 0; r < n_devs_u; ++r) {
                if ((mask_ranks & (1u << r)) && dev_inflight_launches_[r] > 0u) {
                    async_overlap = true;
                    break;
                }
            }
            last_ar_was_async_ = async_overlap;
            last_ar_launch_seq_ = dev_enqueued_seq_;
        }

        // Physical SoC LPDDR5X + CCI coherency + EP DDR contention when host PCIe/mmap AllReduce
        // runs simultaneously with active 4-core TPU launches (calibrated idle direct_mmap_ar_us
        // was measured with both NPUs idle).
        double link_ms = base_link_ms;
        if (async_overlap) {
            link_ms *= is_direct_mmap ? 1.20 : 1.06;
        }

        double producer_ready_ms = 0.0;
        if (is_cont && last_ar_producer_ms_ > 0.0) {
            producer_ready_ms = last_ar_producer_ms_;
        } else if (async_overlap) {
            // True A/B double-buffered async overlap: the host is reducing chunk A (already synced)
            // while chunk B is currently in-flight on the NPU.
            for (uint32_t r = 0; r < n_devs_u; ++r) {
                if (mask_ranks & (1u << r)) {
                    const double t_sync = (dev_synced_clock_ms_[r] > 0.0)
                                              ? dev_synced_clock_ms_[r]
                                              : dev_clock_ms_[r];
                    producer_ready_ms = std::max(producer_ready_ms, t_sync);
                }
            }
        } else {
            // Synchronous AllReduce (MoE, Multidomain, Decode, tail chunk): all ranks synced and idle.
            for (uint32_t r = 0; r < n_devs_u; ++r) {
                if (mask_ranks & (1u << r)) {
                    producer_ready_ms = std::max(producer_ready_ms, dev_clock_ms_[r]);
                }
            }
        }
        last_ar_producer_ms_ = producer_ready_ms;

        const double start = std::max(xfer_bus_clock_ms_, producer_ready_ms);
        const double done = start + link_ms;
        xfer_bus_clock_ms_ = done;

        if (async_overlap) {
            // Never delay the currently in-flight chunk B; gate the NEXT launch after sync(B).
            for (uint32_t r = 0; r < n_devs_u; ++r) {
                if (mask_ranks & (1u << r)) {
                    dev_post_inflight_ready_ms_[r] = std::max(dev_post_inflight_ready_ms_[r], done);
                }
            }
        } else {
            for (uint32_t r = 0; r < n_devs_u; ++r) {
                if (mask_ranks & (1u << r)) {
                    dev_input_ready_ms_[r] = std::max(dev_input_ready_ms_[r], done);
                }
            }
        }

        if (last_phase_ == SimPhaseKind::Prefill) {
            prefill_interconnect_ms_ += link_ms;
            pp_xfer_intervals_.emplace_back(start, done);
        } else {
            decode_interconnect_ms_ += link_ms;
            tg_xfer_intervals_.emplace_back(start, done);
        }
        extra_interconnect_ms_ += link_ms;
        extra_interconnect_bytes_ += std::min(bytes, UINT64_MAX - extra_interconnect_bytes_);
    };

    if (topo_.num_devices() > 1u && (kind == SimHostXferKind::S2D || kind == SimHostXferKind::Flush) &&
        recent_xfers_.size() >= 2u) {
        const auto& ic = profile_.hw.interconnect;

        // Case 2 FIRST when HostStaging is active (pure EP or FORCE_HOST_XFER=1):
        // handles arbitrary parallel thread completion order of {S2D, FLUSH} across all ranks!
        const bool is_host_ar_ul =
            (kind == SimHostXferKind::S2D) ||
            (kind == SimHostXferKind::Flush && force_host_xfer_env_);
        if (is_host_ar_ul && (matched_tp_sibling_ever_ || force_host_xfer_env_) && !saw_pp_handoff_) {
            for (auto it = pending_host_ar_.begin(); it != pending_host_ar_.end(); ++it) {
                auto& slot = *it;
                if (slot.bytes == bytes && (slot.d2s_mask & all_mask) == all_mask &&
                    ((slot.s2d_mask & (1u << d)) == 0u)) {
                    slot.s2d_mask |= (1u << d);
                    handled = true;
                    if ((slot.s2d_mask & all_mask) == all_mask) {
                        // DeviceLink tiles a *single* measured collective. Charge the
                        // marginal cost on its size curve, including the shorter tail.
                        // Two small independent ARs can share a launch sequence.
                        constexpr size_t tile = DeviceLink::kAllReduceChunkElems * sizeof(uint16_t);
                        const bool is_cont = host_ar_bytes_ && host_ar_bytes_ <= kAddrMask40 - bytes;
                        const uint64_t prefix = is_cont ? host_ar_bytes_ : 0;
                        const uint64_t span = prefix + bytes;
                        const double delta = ic.estimate_host_allreduce_us(span, false)
                                           - ic.estimate_host_allreduce_us(prefix, false);
                        host_ar_bytes_ = bytes == tile ? span : 0;
                        const double link_us = std::max(0.0, delta) + (is_cont ? 0.0 : kHostMultiSyncUs);
                        apply_tp_allreduce(link_us * 1e-3, all_mask, is_cont, /*is_direct_mmap=*/false);
                        pending_host_ar_.erase(it);
                        uint32_t consumed = 0;
                        for (auto& ev : recent_xfers_) {
                            const uint32_t bit = 1u << ev.dev_id;
                            if (ev.bytes == bytes && !(consumed & bit) &&
                                (ev.kind == SimHostXferKind::D2S || ev.kind == SimHostXferKind::Invalidate)) {
                                ev.bytes = 0;
                                consumed |= bit;
                            }
                        }
                    }
                    break;
                }
            }
        }

        // Case 1: DirectMmapDma AllReduce (!FORCE_HOST_XFER, N==2): D2S(dev, B) -> ... -> FLUSH(m!=dev, B) -> S2D(dev, B)
        if (!handled && !force_host_xfer_env_ && kind == SimHostXferKind::S2D) {
            int flush_idx = -1;
            int flush_src = -1;
            int d2s_idx = -1;
            for (int idx = static_cast<int>(recent_xfers_.size()) - 2; idx >= 0; --idx) {
                const auto& ev = recent_xfers_[static_cast<size_t>(idx)];
                if (ev.bytes != bytes) continue;
                if (ev.kind == SimHostXferKind::Flush && ev.dev_id != dev_id && flush_idx < 0) {
                    flush_idx = idx;
                    flush_src = ev.dev_id;
                } else if (ev.kind == SimHostXferKind::D2S && ev.dev_id == dev_id && d2s_idx < 0) {
                    if (flush_idx >= 0) d2s_idx = idx;
                }
            }

            if (flush_src >= 0 && d2s_idx >= 0 && d2s_idx < flush_idx && (flush_idx - d2s_idx) <= 2) {
                // DirectMmapDma AllReduce using measured silicon direct_mmap_ar_us curve directly,
                // plus per-barrier host multi-device sync wakeup overhead (~48 us for non-continuation tiles).
                const uint32_t src_d = static_cast<uint32_t>(std::clamp(flush_src, 0, 3));
                const bool is_cont = (saw_tp_ar_ && dev_enqueued_seq_ == last_ar_launch_seq_);
                const double sync_extra_us = is_cont ? 0.0 : kHostMultiSyncUs;
                double base_us = InterconnectProfile::interp_curve_us(
                    ic.direct_mmap_ar_us, static_cast<size_t>(bytes));
                if (is_cont) {
                    base_us = std::max(0.0, base_us - ic.direct_mmap_ar_us.front() * 0.65);
                }
                const double link_us = base_us + sync_extra_us;
                host_ar_bytes_ = 0;
                apply_tp_allreduce(link_us * 1e-3, (1u << src_d) | (1u << d), is_cont, /*is_direct_mmap=*/true);
                recent_xfers_[d2s_idx].bytes = recent_xfers_[flush_idx].bytes = 0;
                handled = true;
            }
        }

        // Cases 3 & 5: PP Copy (INV(src, B) -> S2D(dst, B) or D2S(src, B) -> S2D(dst, B))
        if (!handled && kind == SimHostXferKind::S2D) {
            for (int idx = static_cast<int>(recent_xfers_.size()) - 2; idx >= 0; --idx) {
                const auto& prev = recent_xfers_[static_cast<size_t>(idx)];
                if (prev.bytes == bytes && prev.dev_id != dev_id &&
                    (prev.kind == SimHostXferKind::D2S || prev.kind == SimHostXferKind::Invalidate)) {
                    const uint32_t src_d = static_cast<uint32_t>(std::clamp(prev.dev_id, 0, 3));
                    const bool is_direct = (prev.kind == SimHostXferKind::Invalidate) && !force_host_xfer_env_;
                    const double link_us = InterconnectProfile::interp_curve_us(
                        is_direct ? ic.direct_mmap_copy_us
                                  : (ic.is_switch_topology ? ic.c2c_sw_host_staging_copy_us
                                                           : ic.host_staging_copy_us),
                        static_cast<size_t>(bytes));
                    const double link_ms = link_us * 1e-3;
                    double producer_ready_ms = (dev_synced_clock_ms_[src_d] > 0.0)
                                                   ? dev_synced_clock_ms_[src_d]
                                                   : dev_clock_ms_[src_d];
                    // Only classify as PP handoff when src_d has actually executed a compute launch
                    // (excludes initial input broadcast before the first launch on TP ranks).
                    const bool src_ran_compute = (dev_launch_seq_[src_d] > 0 && dev_last_flops_[src_d] > 0);
                    if (!saw_tp_ar_ && src_ran_compute) {
                        saw_pp_handoff_ = true;
                        if (!dev_pp_handoff_fifo_[src_d].empty()) {
                            producer_ready_ms = dev_pp_handoff_fifo_[src_d].front();
                            dev_pp_handoff_fifo_[src_d].pop_front();
                        }
                    }
                    const double start = std::max(xfer_bus_clock_ms_, producer_ready_ms);
                    const double done = start + link_ms;
                    xfer_bus_clock_ms_ = done;
                    if (!saw_tp_ar_ && src_ran_compute) {
                        dev_input_ready_fifo_[d].push_back(done);
                    }
                    extra_interconnect_ms_ += link_ms;
                    extra_interconnect_bytes_ += std::min(bytes, UINT64_MAX - extra_interconnect_bytes_);
                    if (last_phase_ == SimPhaseKind::Prefill) {
                        prefill_interconnect_ms_ += link_ms;
                        pp_xfer_intervals_.emplace_back(start, done);
                    } else {
                        decode_interconnect_ms_ += link_ms;
                        tg_xfer_intervals_.emplace_back(start, done);
                    }
                    recent_xfers_[idx].bytes = 0; // each download can feed just one PP handoff
                    handled = true;
                    break;
                }
            }
        } else if (!handled && kind == SimHostXferKind::Flush && !saw_tp_ar_ &&
                   !matched_tp_sibling_ever_ && !force_host_xfer_env_) {
            // In tiled DirectMmapDma AR, one large invalidate precedes
            // D2S -> Flush -> S2D tiles. Do not consume the D2S as PP.
            // Case 4: DirectMmapDma PP Copy (EP->SoC): D2S(src!=dev, B) -> FLUSH(dst=dev, B)
            auto& prev = recent_xfers_[recent_xfers_.size() - 2u];
            if (prev.bytes == bytes && prev.dev_id != dev_id && prev.kind == SimHostXferKind::D2S) {
                const uint32_t src_d = static_cast<uint32_t>(std::clamp(prev.dev_id, 0, 3));
                const double link_us = InterconnectProfile::interp_curve_us(
                    ic.direct_mmap_copy_us, static_cast<size_t>(bytes));
                const double link_ms = link_us * 1e-3;
                saw_pp_handoff_ = true;
                prev.bytes = 0;
                double producer_ready_ms = (dev_synced_clock_ms_[src_d] > 0.0)
                                               ? dev_synced_clock_ms_[src_d]
                                               : dev_clock_ms_[src_d];
                if (!dev_pp_handoff_fifo_[src_d].empty()) {
                    producer_ready_ms = dev_pp_handoff_fifo_[src_d].front();
                    dev_pp_handoff_fifo_[src_d].pop_front();
                }
                const double start = std::max(xfer_bus_clock_ms_, producer_ready_ms);
                const double done = start + link_ms;
                xfer_bus_clock_ms_ = done;
                dev_input_ready_fifo_[d].push_back(done);
                extra_interconnect_ms_ += link_ms;
                extra_interconnect_bytes_ += std::min(bytes, UINT64_MAX - extra_interconnect_bytes_);
                if (last_phase_ == SimPhaseKind::Prefill) {
                    prefill_interconnect_ms_ += link_ms;
                    pp_xfer_intervals_.emplace_back(start, done);
                } else {
                    decode_interconnect_ms_ += link_ms;
                    tg_xfer_intervals_.emplace_back(start, done);
                }
                handled = true;
            }
        }
    }

    // Fallback logits readback detection (only during Decode phase when ISA Tag 12 was not observed;
    // exclude Prefill handoffs and multi-MiB activation transfers).
    if (!handled && last_phase_ == SimPhaseKind::Decode && dev_inflight_launches_[d] == 0u &&
        (kind == SimHostXferKind::D2S || (kind == SimHostXferKind::Invalidate && host_p.supports_mmap)) &&
        bytes >= 100000u && bytes <= 1536ULL * 1024ULL && bytes != last_s2d_bytes_[d]) {
        is_logits_readback = true;
        if (observed_isa_logits_bytes_ == 0u) {
            observed_logits_bytes_ = bytes;
            observed_logits_dev_ = dev_id;
        }
    }

    // Account for genuine synchronous non-AR, non-PP, non-logits runtime host<->device transfers
    // (e.g. Host PLE FLUSH, QSA index FLUSH, RoPE/Mask S2D/FLUSH, dynamic MoE cmd uploads).
    // Strictly requires `is_repeated_buf == true` so one-time StaticProgram::upload transfers never
    // pollute steady-state Prefill/Decode timings.
    // Account for genuine runtime host<->device transfers (Host PLE FLUSH, QSA index FLUSH,
    // RoPE/Mask S2D/FLUSH, dynamic MoE cmd uploads, and CPU-fallback D2S->S2D op hops).
    // Static weight/program uploads are S2D with is_repeated_buf == false; runtime D2S readbacks
    // (after first launch) and S2D uploads that immediately follow a runtime D2S (CPU fallback op)
    // are always runtime traffic even on the first pass.
    const bool is_runtime_d2s = (kind == SimHostXferKind::D2S);
    const bool is_cpu_fallback_return = (kind == SimHostXferKind::S2D && dev_saw_host_d2s_[d]);
    if (!handled && !is_logits_readback &&
        (is_repeated_buf || is_runtime_d2s || is_cpu_fallback_return) && xfer_ms > 0.0) {
        if (alloc_id != 0u && is_repeated_buf &&
            (kind == SimHostXferKind::S2D || kind == SimHostXferKind::Flush)) {
            const std::pair<uint64_t, uint64_t> key{alloc_id, bytes};
            if (std::find(seen_runtime_alloc_sizes_.begin(), seen_runtime_alloc_sizes_.end(), key) ==
                seen_runtime_alloc_sizes_.end()) {
                seen_runtime_alloc_sizes_.push_back(key);
            }
        }
        bool matches_other_d2s = false;
        if (topo_.num_devices() > 1u && kind == SimHostXferKind::Flush) {
            for (int idx = static_cast<int>(recent_xfers_.size()) - 2; idx >= 0; --idx) {
                const auto& ev = recent_xfers_[static_cast<size_t>(idx)];
                if (ev.bytes == bytes && ev.dev_id != dev_id && ev.kind == SimHostXferKind::D2S) {
                    matches_other_d2s = true;
                    break;
                }
            }
        }
        if (kind == SimHostXferKind::D2S) {
            dev_saw_host_d2s_[d] = true;
        } else if (kind == SimHostXferKind::S2D) {
            dev_saw_host_d2s_[d] = false;
        }
        if (dev_inflight_launches_[d] == 0u) {
            bool account_host_xfer = false;
            if (topo_.num_devices() <= 1u) {
                account_host_xfer = true;
            } else if ((kind == SimHostXferKind::S2D || kind == SimHostXferKind::Flush) && !matches_other_d2s) {
                account_host_xfer = true;
            }
            if (account_host_xfer) {
                // Buffer synchronous pre-launch Host<->Device staging so commit_sample() attributes
                // it to the consuming launch's true phase (Prefill vs Decode) rather than the
                // previous launch's phase (e.g. a trailing single-token lm_head before next Prefill).
                // Scale down cpu_prep on CPU-fallback return S2D (where D2S already accounted for the
                // round-trip) by tagging is_cpu_fallback_return via kind or scaling xfer_ms cleanly.
                pending_prelaunch_xfers_[d].push_back(PendingPrelaunchXfer{kind, bytes, xfer_ms, is_cpu_fallback_return});
            }
            if (kind == SimHostXferKind::D2S || kind == SimHostXferKind::Invalidate) {
                const double rb_done = std::max(dev_clock_ms_[d], dev_synced_clock_ms_[d]) + xfer_ms;
                dev_last_readback_ready_ms_[d] = std::max(dev_last_readback_ready_ms_[d], rb_done);
            }
        } else {
            // Track causal host staging & readback clocks on the single shared Cortex-A55 host CPU
            // while an async NPU launch is in flight.
            if (kind == SimHostXferKind::D2S || kind == SimHostXferKind::Invalidate) {
                const double rb_done = std::max(dev_clock_ms_[d], dev_synced_clock_ms_[d]) + xfer_ms;
                dev_last_readback_ready_ms_[d] = std::max(dev_last_readback_ready_ms_[d], rb_done);
            } else if ((kind == SimHostXferKind::S2D || kind == SimHostXferKind::Flush) && !matches_other_d2s) {
                const double cpu_prep_ms =
                    (last_phase_ == SimPhaseKind::Prefill && bytes >= 4096u)
                        ? (static_cast<double>(bytes) * profile_.hw.host_for_chip(d).host_cpu_prep_ns_per_byte * 1e-6)
                        : 0.0;
                const double base_ms = std::max({host_cpu_clock_ms_, dev_synced_clock_ms_[d],
                                                 dev_last_readback_ready_ms_[d]});
                host_cpu_clock_ms_ = base_ms + xfer_ms + cpu_prep_ms;
                dev_host_staged_ready_ms_[d] = std::max(dev_host_staged_ready_ms_[d], host_cpu_clock_ms_);
            }
        }
    }
}

void SimTimingEngine::observe_device_d2d(int dev_id, uint64_t bytes) {
    if (dev_id < 0 || static_cast<size_t>(dev_id) >= topo_.num_devices()) return;
    if (!bytes || bytes > kAddrMask40) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!has_any_launch_) return;

    const uint32_t d = static_cast<uint32_t>(std::clamp(dev_id, 0, 3));
    const auto& host_p = profile_.hw.host_for_chip(d);
    const auto& mem_p = profile_.hw.mem_for_chip(d);
    const double bw_1c = std::max(1.0, mem_p.effective_ddr_bw_gbs(static_cast<size_t>(bytes), 1u, false));
    const double d2d_us = host_p.launch_rtt_1c_us + (2.0 * static_cast<double>(bytes)) / (bw_1c * 1000.0);
    const double d2d_ms = d2d_us * 1e-3;
    double t0 = std::max(dev_clock_ms_[d], dev_input_ready_ms_[d]);
    if (!dev_input_ready_fifo_[d].empty()) {
        t0 = std::max(t0, dev_input_ready_fifo_[d].front());
    }
    if (topo_.num_devices() > 1u && saw_pp_handoff_ && !saw_tp_ar_ &&
        last_phase_ == SimPhaseKind::Decode && d > 0u) {
        t0 = std::max(t0, dev_clock_ms_[d - 1u]);
    }
    const double t1 = t0 + d2d_ms;
    dev_clock_ms_[d] = t1;
    if (last_phase_ == SimPhaseKind::Prefill) {
        pp_xfer_intervals_.emplace_back(t0, t1);
    } else {
        tg_xfer_intervals_.emplace_back(t0, t1);
    }
    if (topo_.num_devices() > 1u && bytes >= 1024u) {
        dev_pp_handoff_fifo_[d].push_back(t1);
    }
    if (trace_enabled_) {
        std::fprintf(stderr, "  [sim-d2d] dev=%d bytes=%llu d2d_ms=%.3f [%.3f..%.3f]\n",
                     dev_id, static_cast<unsigned long long>(bytes), d2d_ms, t0, t1);
    }
}

void SimTimingEngine::notify_device_launch(int dev_id) {
    if (dev_id < 0 || static_cast<size_t>(dev_id) >= topo_.num_devices()) return;
    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t d = static_cast<uint32_t>(std::clamp(dev_id, 0, 3));
    // Host-staged AR joins both transfer phases before the next launch.
    // Expire stale downloads in both matchers, including the PP fallback.
    // If the previous multi-rank Tag-12 launch only observed a Rank-0 readback before
    // the next launch began, latch it as a Replicated LM head (1x vocab read, not Nx).
    if (isa_logits_n_writers_ > 1u && logits_read_mask_ == 1u &&
        observed_sharded_logits_bytes_ == 0u && logits_read_bytes_[0] > 0u &&
        logits_read_bytes_[0] < observed_isa_logits_bytes_) {
        observed_replicated_logits_bytes_ = logits_read_bytes_[0];
        observed_replicated_read_us_ = logits_read_us_[0];
    }
    logits_read_mask_ = 0;
    logits_read_bytes_.fill(0);
    logits_read_us_.fill(0.0);
    host_ar_bytes_ = 0;
    pending_host_ar_.clear();
    if (!saw_pp_handoff_) recent_xfers_.clear();
    dev_inflight_launches_[d]++;
    dev_enqueued_seq_[d]++;
}

void SimTimingEngine::notify_device_sync(int dev_id) {
    if (dev_id < 0 || static_cast<size_t>(dev_id) >= topo_.num_devices()) return;
    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t d = static_cast<uint32_t>(std::clamp(dev_id, 0, 3));
    dev_synced_since_launch_[d] = true;
    dev_inflight_launches_[d] = 0u;
    dev_synced_clock_ms_[d] = dev_clock_ms_[d];
    if (dev_post_inflight_ready_ms_[d] > dev_input_ready_ms_[d]) {
        dev_input_ready_ms_[d] = dev_post_inflight_ready_ms_[d];
    }
    dev_post_inflight_ready_ms_[d] = 0.0;
}

void SimTimingEngine::commit_sample(const LaunchTimingSample& sample_in) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!sample_in.valid || sample_in.dev_id < 0 ||
        static_cast<size_t>(sample_in.dev_id) >= topo_.num_devices()) return;
    for (double t : {sample_in.tiu_ms, sample_in.gdma_ms, sample_in.interconnect_ms, sample_in.fw_ms,
                     sample_in.host_ms, sample_in.total_ms, sample_in.bubble_ms}) {
        if (!(t >= 0.0) || !std::isfinite(t * 1e6)) return;
    }
    const size_t first = static_cast<size_t>(sample_in.dev_id);
    const size_t limit = first + (sample_in.is_multi_chip ? sample_in.chip_count : 1u);
    if (limit <= first || limit > topo_.num_devices() || limit > dev_clock_ms_.size()) return;
    LaunchTimingSample sample = sample_in;
    has_any_launch_ = true;
    last_phase_ = sample.phase;

    const size_t n_devs = std::min<size_t>(4u, std::max<size_t>(1u, topo_.num_devices()));
    const bool prev_synced_dev = dev_synced_since_launch_[first];
    for (size_t r = first; r < limit; ++r) dev_synced_since_launch_[r] = false;

    const auto& host_dispatch = profile_.hw.host_for_chip(static_cast<uint32_t>(std::min<size_t>(first, 3u)));
    const double dyn_jit_ms =
        static_cast<double>(sample.dynamic_jit_bytes) *
        host_dispatch.host_dynamic_jit_ns_per_byte * 1e-6;

    // Flush any buffered synchronous pre-launch Host<->Device staging transfers onto the
    // consuming launch's true phase (Prefill vs Decode) right before it begins.
    for (size_t r = first; r < limit; ++r) {
        if (pending_prelaunch_xfers_[r].empty()) continue;
        double t_cur = std::max(dev_clock_ms_[r], dev_input_ready_ms_[r]);
        const auto& host_r = profile_.hw.host_for_chip(static_cast<uint32_t>(std::min<size_t>(r, 3u)));
        for (const auto& px : pending_prelaunch_xfers_[r]) {
            double cpu_prep_ms = 0.0;
            if (sample.phase == SimPhaseKind::Prefill &&
                (px.kind == SimHostXferKind::S2D || px.kind == SimHostXferKind::Flush) &&
                px.bytes >= 4096u) {
                const double rate = px.is_cpu_fallback_return
                                        ? (host_r.host_cpu_prep_ns_per_byte * 0.25)
                                        : host_r.host_cpu_prep_ns_per_byte;
                // Buffers > 24 MiB exceed the Cortex-A55 L2/TLB streaming footprint.
                const double stream_mult = (px.bytes > 24ULL * 1024ULL * 1024ULL) ? 1.50 : 1.0;
                cpu_prep_ms = static_cast<double>(px.bytes) * rate * stream_mult * 1e-6;
            }
            const double tot_host_ms = px.xfer_ms + cpu_prep_ms;
            const double t1 = t_cur + tot_host_ms;
            if (sample.phase == SimPhaseKind::Prefill) {
                prefill_host_xfer_ms_ += tot_host_ms;
                pp_xfer_intervals_.emplace_back(t_cur, t1);
            } else {
                decode_host_xfer_ms_ += tot_host_ms;
                tg_xfer_intervals_.emplace_back(t_cur, t1);
            }
            t_cur = t1;
        }
        dev_clock_ms_[r] = t_cur;
        host_cpu_clock_ms_ = std::max(host_cpu_clock_ms_, t_cur);
        pending_prelaunch_xfers_[r].clear();
    }

    if (sample.is_multi_chip) {
        double t_start = 0.0;
        double synced_base = 0.0;
        double staged_ready = 0.0;
        for (size_t r = first; r < limit; ++r) {
            t_start = std::max(t_start, std::max(dev_clock_ms_[r], dev_input_ready_ms_[r]));
            staged_ready = std::max(staged_ready, dev_host_staged_ready_ms_[r]);
            dev_host_staged_ready_ms_[r] = 0.0;
            synced_base = std::max(synced_base,
                                   std::max(dev_last_readback_ready_ms_[r],
                                            prev_synced_dev ? dev_clock_ms_[r]
                                                            : (dev_synced_clock_ms_[r] > 0.0 ? dev_synced_clock_ms_[r] : dev_clock_ms_[r])));
            dev_pp_handoff_fifo_[r].clear();
            dev_input_ready_fifo_[r].clear();
        }
        if (dyn_jit_ms > 0.0) {
            host_cpu_clock_ms_ = std::max(host_cpu_clock_ms_, synced_base) + dyn_jit_ms;
            staged_ready = std::max(staged_ready, host_cpu_clock_ms_);
        }
        if (staged_ready > t_start) {
            const double exposed = staged_ready - t_start;
            sample.host_ms += exposed;
            if (sample.phase == SimPhaseKind::Prefill) {
                pp_xfer_intervals_.emplace_back(t_start, staged_ready);
            } else {
                tg_xfer_intervals_.emplace_back(t_start, staged_ready);
            }
            t_start = staged_ready;
        }
        sample.start_ms = t_start;
        sample.end_ms = t_start + sample.total_ms;
        for (size_t r = first; r < limit; ++r) {
            dev_clock_ms_[r] = sample.end_ms;
            dev_input_ready_ms_[r] = sample.end_ms;
        }
        if (sample.writes_logits_tag && sample.logits_write_bytes > 0u) {
            last_isa_rank_logits_bytes_.fill(0);
            uint32_t writers = 0u;
            const size_t nr_mc = limit - first;
            for (size_t r = 0; r < nr_mc; ++r) {
                const uint64_t rb = (r < sample.rank_logits_write_bytes.size())
                                        ? sample.rank_logits_write_bytes[r]
                                        : 0ULL;
                if (rb > 0u) {
                    last_isa_rank_logits_bytes_[first + r] = rb;
                    ++writers;
                }
            }
            if (writers == 0u && nr_mc > 0u && (sample.logits_write_bytes % nr_mc) == 0u) {
                for (size_t r = 0; r < nr_mc; ++r) {
                    last_isa_rank_logits_bytes_[first + r] = sample.logits_write_bytes / nr_mc;
                }
                writers = static_cast<uint32_t>(nr_mc);
            }
            isa_logits_n_writers_ = std::max(writers, 1u);
            observed_isa_logits_bytes_ = std::max(observed_isa_logits_bytes_, sample.logits_write_bytes);
            observed_isa_logits_dev_ = sample.dev_id;
        }
    } else {
        const uint32_t d = static_cast<uint32_t>(std::clamp(sample.dev_id, 0, 3));
        // In PP mode (saw_pp_handoff_ && !saw_tp_ar_), autoregressive Decode is strictly causal across
        // stages (stage d waits for stage d-1; token t+1 on stage 0 waits for token t on final stage).
        if (n_devs > 1u && saw_pp_handoff_ && !saw_tp_ar_) {
            const bool is_full_decode_step =
                (sample.phase == SimPhaseKind::Decode && sample.ddr_bytes >= 10ULL * 1024ULL * 1024ULL);
            if (d == 0u && (is_full_decode_step || sample.tiu_flops == 0)) {
                double max_other = dev_clock_ms_[0];
                for (size_t r = 1; r < n_devs; ++r) {
                    max_other = std::max(max_other, dev_clock_ms_[r]);
                }
                dev_clock_ms_[0] = max_other;
                if (sample.tiu_flops == 0) {
                    for (size_t r = 0; r < n_devs; ++r) {
                        dev_pp_handoff_fifo_[r].clear();
                        dev_input_ready_fifo_[r].clear();
                    }
                }
            }
        }
        double ready_ms = dev_input_ready_ms_[d];
        if (sample.tiu_flops > 0 && !dev_input_ready_fifo_[d].empty()) {
            ready_ms = std::max(ready_ms, dev_input_ready_fifo_[d].front());
            dev_input_ready_fifo_[d].pop_front();
        }
        if (n_devs > 1u && saw_pp_handoff_ && !saw_tp_ar_ &&
            sample.phase == SimPhaseKind::Decode && sample.tiu_flops > 0 && d > 0u) {
            ready_ms = std::max(ready_ms, dev_clock_ms_[d - 1u]);
        }
        double t_start = std::max(dev_clock_ms_[d], ready_ms);
        double staged_ready = dev_host_staged_ready_ms_[d];
        dev_host_staged_ready_ms_[d] = 0.0;
        if (dyn_jit_ms > 0.0) {
            const double jit_ready_base =
                std::max(dev_last_readback_ready_ms_[d],
                         prev_synced_dev ? dev_clock_ms_[d]
                                         : (dev_synced_clock_ms_[d] > 0.0 ? dev_synced_clock_ms_[d] : dev_clock_ms_[d]));
            host_cpu_clock_ms_ = std::max(host_cpu_clock_ms_, jit_ready_base) + dyn_jit_ms;
            staged_ready = std::max(staged_ready, host_cpu_clock_ms_);
        }
        if (staged_ready > t_start) {
            const double exposed = staged_ready - t_start;
            sample.host_ms += exposed;
            if (sample.phase == SimPhaseKind::Prefill) {
                pp_xfer_intervals_.emplace_back(t_start, staged_ready);
            } else {
                tg_xfer_intervals_.emplace_back(t_start, staged_ready);
            }
            t_start = staged_ready;
        }
        // Race-free sibling sync for C2C=0 TP: when rank d launches the exact same synchronous TP
        // step (matching seq, ddr_bytes, tiu_flops) as a peer rank that just launched, share the
        // peer's exact t_start so interleaved background AR tiles never artificially serialize ranks.
        const uint64_t next_seq = dev_launch_seq_[d] + 1u;
        auto close_within_2pct = [](uint64_t a, uint64_t b) -> bool {
            if (a == b) return true;
            const uint64_t mx = std::max(a, b);
            const uint64_t diff = (a > b) ? (a - b) : (b - a);
            return mx > 0u && diff * 50ULL <= mx;
        };
        if (n_devs > 1u && !saw_pp_handoff_ && sample.tiu_flops > 0) {
            for (size_t r = 0; r < n_devs; ++r) {
                if (r == d) continue;
                const bool exact_match =
                    (dev_last_ddr_[r] == sample.ddr_bytes && dev_last_flops_[r] == sample.tiu_flops);
                const bool uneven_head_match =
                    sample.writes_logits_tag && dev_last_writes_logits_[r] &&
                    close_within_2pct(dev_last_ddr_[r], sample.ddr_bytes) &&
                    close_within_2pct(dev_last_flops_[r], sample.tiu_flops);
                if (dev_launch_seq_[r] == next_seq &&
                    (exact_match || uneven_head_match) &&
                    std::abs(dev_last_start_ms_[r] - t_start) <= 5.0) {
                    matched_tp_sibling_ever_ = true;
                    t_start = std::max(t_start, dev_last_start_ms_[r]);
                    break;
                }
            }
        }
        sample.start_ms = t_start;
        sample.end_ms = t_start + sample.total_ms;
        dev_clock_ms_[d] = sample.end_ms;
        dev_launch_seq_[d] = next_seq;
        dev_last_start_ms_[d] = t_start;
        dev_last_ddr_[d] = sample.ddr_bytes;
        dev_last_flops_[d] = sample.tiu_flops;
        dev_last_writes_logits_[d] = sample.writes_logits_tag;

        if (sample.writes_logits_tag && sample.logits_write_bytes > 0u) {
            // In TP lm_head, combine actual per-rank Tag-12 write bytes across sibling ranks
            // (supports both equal and 16-aligned uneven sharding, plus Replicated detection).
            if (n_devs > 1u && !saw_pp_handoff_) {
                last_isa_rank_logits_bytes_[d] = sample.logits_write_bytes;
                last_isa_rank_logits_seq_[d] = next_seq;
                uint32_t writers = 0u;
                uint64_t sum_b = 0u;
                for (size_t r = 0; r < n_devs; ++r) {
                    if (last_isa_rank_logits_seq_[r] == next_seq && last_isa_rank_logits_bytes_[r] > 0u) {
                        ++writers;
                        sum_b += last_isa_rank_logits_bytes_[r];
                    }
                }
                if (writers > 1u) {
                    isa_logits_n_writers_ = writers;
                    observed_isa_logits_bytes_ = std::max(observed_isa_logits_bytes_, sum_b);
                    observed_isa_logits_dev_ = 0;
                } else {
                    if (isa_logits_n_writers_ == 0u) isa_logits_n_writers_ = 1u;
                    observed_isa_logits_bytes_ = std::max(observed_isa_logits_bytes_, sample.logits_write_bytes);
                    if (isa_logits_n_writers_ <= 1u) observed_isa_logits_dev_ = sample.dev_id;
                }
            } else {
                last_isa_rank_logits_bytes_.fill(0);
                last_isa_rank_logits_seq_.fill(0);
                last_isa_rank_logits_bytes_[d] = sample.logits_write_bytes;
                last_isa_rank_logits_seq_[d] = next_seq;
                isa_logits_n_writers_ = 1u;
                observed_isa_logits_bytes_ = std::max(observed_isa_logits_bytes_, sample.logits_write_bytes);
                observed_isa_logits_dev_ = sample.dev_id;
            }
            // In PP mode, lm_head on the final stage marks a pipe.drain() + logits materialization
            // boundary (e.g. end of warmup pass / end of prefill pass) so Pass 2 never overlaps Pass 1.
            if (n_devs > 1u && saw_pp_handoff_ && !saw_tp_ar_) {
                recent_xfers_.clear();
                pending_host_ar_.clear();
                double drain_ms = 0.0;
                for (size_t r = 0; r < n_devs; ++r) drain_ms = std::max(drain_ms, dev_clock_ms_[r]);
                for (size_t r = 0; r < n_devs; ++r) {
                    dev_clock_ms_[r] = drain_ms;
                    dev_input_ready_ms_[r] = std::max(dev_input_ready_ms_[r], drain_ms);
                    dev_pp_handoff_fifo_[r].clear();
                    dev_input_ready_fifo_[r].clear();
                }
            }
        }

    }

    if (trace_enabled_) {
        std::fprintf(stderr,
                     "[sim-trace] #%zu dev=%d nc=%u mc=%d phase=%s tok=%u anch=%u lg=%d "
                     "m=[%u..%u] tiu=%.3f gdma=%.3f ic=%.3f fw=%.3f host=%.3f tot=%.3f "
                     "[%.3f..%.3f] ddr=%.2fMB gflop=%.2f dyn=%lluKB\n",
                     samples_.size(), sample.dev_id, sample.num_cores,
                     sample.is_multi_chip ? 1 : 0,
                     sample.phase == SimPhaseKind::Prefill ? "PP" : "TG",
                     sample.inferred_tokens, sample.anchor_weight_tokens,
                     sample.writes_logits_tag ? 1 : 0,
                     sample.min_mm2_m, sample.max_mm2_m,
                     sample.tiu_ms, sample.gdma_ms, sample.interconnect_ms,
                     sample.fw_ms, sample.host_ms, sample.total_ms,
                     sample.start_ms, sample.end_ms,
                     static_cast<double>(sample.ddr_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(sample.tiu_flops) * 1e-9,
                     static_cast<unsigned long long>(sample.dynamic_jit_bytes / 1024ULL));
    }

    samples_.push_back(sample);
}

void SimTimingEngine::set_runtime_meta(SimExecMode exec_mode, bool cuda_active,
                                       const std::string& gpu_name, const std::string& cuda_mem_mode,
                                       uint64_t cuda_kernels, double cuda_kernel_ms,
                                       uint64_t peak_ion_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    exec_mode_ = exec_mode;
    cuda_active_ = cuda_active;
    cuda_gpu_name_ = gpu_name;
    cuda_mem_mode_ = cuda_mem_mode;
    cuda_kernels_launched_ = cuda_kernels;
    cuda_kernel_ms_ = std::isfinite(cuda_kernel_ms) && cuda_kernel_ms >= 0 ? cuda_kernel_ms : 0;
    peak_ion_bytes_ = peak_ion_bytes;
}

void SimTimingEngine::reset() {
    std::lock_guard<std::mutex> lk(mu_);
    samples_.clear();
    exec_mode_ = SimExecMode::FullCuda;
    cuda_active_ = false;
    cuda_gpu_name_.clear();
    cuda_mem_mode_ = "cpu_fallback";
    cuda_kernels_launched_ = 0;
    cuda_kernel_ms_ = 0;
    peak_ion_bytes_ = 0;
    prefill_anchor_w_addr_.store(0ULL, std::memory_order_relaxed);
    extra_interconnect_ms_ = 0.0;
    extra_interconnect_bytes_ = 0;
    ep_link_clock_ns_.fill(0.0);
    cascade_link_clock_ns_.fill(0.0);
    switch_fabric_clock_ns_ = 0.0;
    dev_clock_ms_.fill(0.0);
    dev_synced_clock_ms_.fill(0.0);
    dev_input_ready_ms_.fill(0.0);
    dev_post_inflight_ready_ms_.fill(0.0);
    dev_inflight_launches_.fill(0u);
    dev_enqueued_seq_.fill(0);
    for (auto& q : dev_pp_handoff_fifo_) q.clear();
    for (auto& q : dev_input_ready_fifo_) q.clear();
    dev_launch_seq_.fill(0);
    dev_last_start_ms_.fill(0.0);
    dev_last_ddr_.fill(0);
    dev_last_flops_.fill(0);
    dev_last_writes_logits_.fill(false);
    dev_synced_since_launch_.fill(true);
    last_ar_launch_seq_.fill(0);
    host_ar_bytes_ = 0;
    last_ar_producer_ms_ = 0.0;
    last_ar_was_async_ = false;
    last_s2d_bytes_.fill(0);
    xfer_bus_clock_ms_ = 0.0;
    host_cpu_clock_ms_ = 0.0;
    dev_last_readback_ready_ms_.fill(0.0);
    dev_host_staged_ready_ms_.fill(0.0);
    dev_saw_host_d2s_.fill(false);
    has_any_launch_ = false;
    saw_pp_handoff_ = false;
    saw_tp_ar_ = false;
    matched_tp_sibling_ever_ = false;
    pending_host_ar_.clear();
    for (auto& q : pending_prelaunch_xfers_) q.clear();
    pre_first_launch_xfers_.clear();
    seen_runtime_alloc_sizes_.clear();
    last_phase_ = SimPhaseKind::Decode;
    recent_xfers_.clear();
    pp_xfer_intervals_.clear();
    tg_xfer_intervals_.clear();
    observed_logits_bytes_ = 0;
    observed_logits_dev_ = 0;
    logits_read_mask_ = 0;
    observed_sharded_logits_bytes_ = 0;
    observed_sharded_read_us_ = 0;
    observed_replicated_logits_bytes_ = 0;
    observed_replicated_read_us_ = 0.0;
    logits_read_us_.fill(0);
    logits_read_bytes_.fill(0);
    observed_isa_logits_bytes_ = 0;
    observed_isa_logits_dev_ = 0;
    isa_logits_n_writers_ = 0;
    last_isa_rank_logits_bytes_.fill(0);
    last_isa_rank_logits_seq_.fill(0);
    prefill_host_xfer_ms_ = 0.0;
    decode_host_xfer_ms_ = 0.0;
    prefill_interconnect_ms_ = 0.0;
    decode_interconnect_ms_ = 0.0;
}

SimTimingSummary SimTimingEngine::summarize(uint64_t override_prefill_tokens,
                                            uint64_t override_decode_tokens) const {
    std::lock_guard<std::mutex> lk(mu_);
    SimTimingSummary s;
    s.topo = topo_.kind;
    s.exec_mode = exec_mode_;
    s.cuda_active = cuda_active_;
    s.cuda_gpu_name = cuda_gpu_name_;
    s.cuda_mem_mode = cuda_mem_mode_;
    s.cuda_kernels_launched = cuda_kernels_launched_;
    s.cuda_kernel_ms = cuda_kernel_ms_;
    s.peak_ion_bytes = peak_ion_bytes_;

    // Identify median/max full-step decode DDR footprint and maximum Tag-12 logits write size
    // so zero-FLOP KV-clear launches, intermediate router/hidden Tag-12 writes, and trailing
    // Prefill lm_head launches are never miscounted as full Decode tokens.
    std::vector<uint64_t> nz_dec_ddr;
    bool any_writes_logits = false;
    uint64_t max_logits_write_bytes = 0;
    for (const auto& smp : samples_) {
        if (smp.writes_logits_tag) {
            any_writes_logits = true;
            max_logits_write_bytes = std::max(max_logits_write_bytes, smp.logits_write_bytes);
        }
        if (smp.phase == SimPhaseKind::Decode && smp.tiu_flops > 0 && smp.ddr_bytes > 0) {
            nz_dec_ddr.push_back(smp.ddr_bytes);
        }
    }
    auto is_vocab_logits = [max_logits_write_bytes](const LaunchTimingSample& smp) noexcept -> bool {
        if (!smp.writes_logits_tag) return false;
        if (max_logits_write_bytes == 0u) return true;
        return smp.logits_write_bytes >= max_logits_write_bytes / 4u;
    };
    uint64_t max_dec_ddr = 0;
    if (!nz_dec_ddr.empty()) {
        std::sort(nz_dec_ddr.begin(), nz_dec_ddr.end());
        max_dec_ddr = nz_dec_ddr.back();
    }

    // Compute interval-union wall times per phase so multi-device overlapped PP/TP launches
    // contribute their true overlapped makespan rather than summing all chips serially.
    std::vector<std::pair<double, double>> pp_intervals;
    std::vector<std::pair<double, double>> tg_intervals;
    std::vector<std::pair<double, double>> all_intervals;

    uint64_t prefill_mm2_flops = 0;
    uint64_t decode_mm2_flops = 0;
    uint64_t tail_head_mm2_flops = 0;
    uint64_t tail_head_steps = 0;
    uint64_t prefill_max_tokens_per_launch = 0;
    uint64_t anchor_prefill_tokens = 0;
    uint64_t isa_decode_logits_tokens = 0;
    std::vector<const LaunchTimingSample*> dev0_decode_samples;
    std::vector<const LaunchTimingSample*> all_decode_samples;
    bool prev_was_prefill = false;
    bool in_prefill_tail = false;
    double prev_prefill_end_ms = -1.0;
    double last_tail_logits_start_ms = -1.0;
    int last_tail_logits_dev = -1;

    for (size_t idx = 0; idx < samples_.size(); ++idx) {
        const auto& smp = samples_[idx];
        s.total_launches++;
        s.tiu_ms += smp.tiu_ms;
        s.gdma_ms += smp.gdma_ms;
        s.interconnect_ms += smp.interconnect_ms;
        s.fw_ms += smp.fw_ms;
        s.host_ms += smp.host_ms;
        s.bubble_ms += smp.bubble_ms;
        s.total_bdc_cmds += smp.bdc_cmds;
        s.total_gdma_cmds += smp.gdma_cmds;
        s.total_cdma_cmds += smp.cdma_cmds;
        s.total_ddr_bytes += smp.ddr_bytes;
        s.total_tiu_flops += smp.tiu_flops;

        const bool has_span = (smp.end_ms > smp.start_ms);
        if (has_span) {
            all_intervals.emplace_back(smp.start_ms, smp.end_ms);
        }

        // Skip zero-FLOP utility launches (e.g. KV-cache zeroing: both tiu_flops==0 and tiu_ms==0)
        // and reset the Prefill boundary so subsequent Decode launches are never swallowed as tail_head.
        if (smp.tiu_flops == 0 && smp.tiu_ms <= 0.0) {
            prev_was_prefill = false;
            in_prefill_tail = false;
            prev_prefill_end_ms = -1.0;
            last_tail_logits_start_ms = -1.0;
            last_tail_logits_dev = -1;
            continue;
        }

        // Trailing single-token output-head (and any pre-head post-layers such as shared-KV or
        // final projection layers) immediately following a Prefill pass belong to Prefill wall time.
        // Never swallow a full-model fused Decode launch (which touches Layer-0 anchor weights!).
        const bool smp_vocab_logits = is_vocab_logits(smp);
        const bool near_prev_pp = (prev_prefill_end_ms >= 0.0 && smp.start_ms <= prev_prefill_end_ms + 15.0);
        bool followed_by_boundary = false;
        bool followed_by_tail_logits = false;
        const bool maybe_partial_suffix = !smp_vocab_logits && in_prefill_tail && any_writes_logits;
        if (smp.phase == SimPhaseKind::Decode && (!smp.touches_anchor_weight || maybe_partial_suffix) &&
            (in_prefill_tail || prev_was_prefill || near_prev_pp)) {
            for (size_t j = idx + 1u; j < samples_.size() && j <= idx + 4u; ++j) {
                const auto& nxt = samples_[j];
                if (nxt.tiu_flops == 0 || nxt.phase == SimPhaseKind::Prefill) {
                    followed_by_boundary = true;
                    break;
                }
                if (is_vocab_logits(nxt) && !nxt.touches_anchor_weight) {
                    followed_by_tail_logits = true;
                    break;
                }
                if (has_span && nxt.start_ms > smp.end_ms + 2.0) break;
            }
        }
        const bool sibling_tail_logits =
            (smp.phase == SimPhaseKind::Decode && smp_vocab_logits && !smp.touches_anchor_weight &&
             last_tail_logits_start_ms >= 0.0 && smp.dev_id != last_tail_logits_dev &&
             std::abs(smp.start_ms - last_tail_logits_start_ms) <= 5.0);

        const bool is_partial_prefill_suffix =
            smp.phase == SimPhaseKind::Decode && !smp_vocab_logits &&
            in_prefill_tail && any_writes_logits && followed_by_tail_logits;

        const bool is_prefill_tail_head =
            sibling_tail_logits ||
            is_partial_prefill_suffix ||
            (smp.phase == SimPhaseKind::Decode && !smp.touches_anchor_weight &&
             in_prefill_tail && any_writes_logits &&
             (smp_vocab_logits || followed_by_tail_logits)) ||
            (smp.phase == SimPhaseKind::Decode && !smp.touches_anchor_weight &&
             !any_writes_logits && (prev_was_prefill || near_prev_pp) &&
             ((max_dec_ddr > 0 && smp.ddr_bytes < (max_dec_ddr * 48ULL) / 100ULL) ||
              (followed_by_boundary && smp.max_mm2_m == 0u)));

        if (smp.phase == SimPhaseKind::Prefill || is_prefill_tail_head) {
            s.prefill_launches++;
            if (smp.phase == SimPhaseKind::Prefill) {
                s.prefill_tokens += smp.inferred_tokens;
                if (smp.dev_id == 0 || smp.is_multi_chip) {
                    anchor_prefill_tokens += smp.anchor_weight_tokens;
                }
                prefill_mm2_flops += smp.mm2_flops;
                prefill_max_tokens_per_launch =
                    std::max<uint64_t>(prefill_max_tokens_per_launch, smp.inferred_tokens);
                if (has_span) prev_prefill_end_ms = std::max(prev_prefill_end_ms, smp.end_ms);
                prev_was_prefill = true;
                in_prefill_tail = !smp_vocab_logits;
                last_tail_logits_start_ms = -1.0;
                last_tail_logits_dev = -1;
            } else {
                tail_head_mm2_flops += smp.mm2_flops;
                if (prev_was_prefill) tail_head_steps++;
                prev_was_prefill = false;
                if (smp_vocab_logits) {
                    in_prefill_tail = false;
                    last_tail_logits_start_ms = smp.start_ms;
                    last_tail_logits_dev = smp.dev_id;
                }
            }
            if (has_span) {
                pp_intervals.emplace_back(smp.start_ms, smp.end_ms);
            } else {
                s.prefill_total_ms += smp.total_ms;
            }
        } else {
            s.decode_launches++;
            all_decode_samples.push_back(&smp);
            if (smp.dev_id == 0) dev0_decode_samples.push_back(&smp);
            if (smp_vocab_logits &&
                (smp.is_multi_chip || smp.dev_id == observed_isa_logits_dev_)) {
                isa_decode_logits_tokens++;
            }
            decode_mm2_flops += smp.mm2_flops;
            if (has_span) {
                tg_intervals.emplace_back(smp.start_ms, smp.end_ms);
            } else {
                s.decode_total_ms += smp.total_ms;
            }
            prev_was_prefill = false;
            in_prefill_tail = false;
            prev_prefill_end_ms = -1.0;
            last_tail_logits_start_ms = -1.0;
            last_tail_logits_dev = -1;
        }
    }

    auto union_duration = [](std::vector<std::pair<double, double>>& ivs) -> double {
        if (ivs.empty()) return 0.0;
        std::sort(ivs.begin(), ivs.end());
        double total = 0.0;
        double cur_l = ivs[0].first;
        double cur_r = ivs[0].second;
        for (size_t i = 1; i < ivs.size(); ++i) {
            if (ivs[i].first <= cur_r) {
                cur_r = std::max(cur_r, ivs[i].second);
            } else {
                total += (cur_r - cur_l);
                cur_l = ivs[i].first;
                cur_r = ivs[i].second;
            }
        }
        total += (cur_r - cur_l);
        return total;
    };

    // Include causal interconnect & host transfer intervals so non-overlapped PCIe AllReduce /
    // Host PLE / QSA / dynamic JIT gaps contribute their true wall-time latency while overlapped
    // PP handoffs and A/B async AR remain hidden.
    for (const auto& iv : pp_xfer_intervals_) {
        if (iv.second > iv.first) {
            pp_intervals.push_back(iv);
            all_intervals.push_back(iv);
        }
    }
    for (const auto& iv : tg_xfer_intervals_) {
        if (iv.second > iv.first) {
            tg_intervals.push_back(iv);
            all_intervals.push_back(iv);
        }
    }

    if (!pp_intervals.empty()) s.prefill_total_ms += union_duration(pp_intervals);
    if (!tg_intervals.empty()) s.decode_total_ms += union_duration(tg_intervals);
    s.total_ms = !all_intervals.empty()
                     ? union_duration(all_intervals)
                     : (s.prefill_total_ms + s.decode_total_ms);

    // Exact physical decode token count: prefer exact ISA Tag-12 (kTagLogitsOut) lm_head count
    // (100% invariant across fused/QSA-split/MoE/PP/C2C=0-TP transitions); fall back to signature
    // matching for synthetic unit tests that do not emit Tag 12.
    // Explicit token counts also drive per-token host time and prefill inference.
    s.decode_tokens = override_decode_tokens;
    if (override_decode_tokens == 0 && s.decode_launches > 0) {
        if (isa_decode_logits_tokens > 0) {
            s.decode_tokens = isa_decode_logits_tokens;
        } else {
            const auto& seq = !dev0_decode_samples.empty() ? dev0_decode_samples : all_decode_samples;
            if (seq.size() <= 1u) {
                s.decode_tokens = seq.size();
            } else {
                const auto* last = seq.back();
                auto same_sig = [](const LaunchTimingSample* a, const LaunchTimingSample* b) -> bool {
                    if (a->is_multi_chip != b->is_multi_chip) return false;
                    auto close_u64 = [](uint64_t x, uint64_t y) -> bool {
                        const uint64_t mx = std::max(x, y);
                        if (mx == 0) return true;
                        const uint64_t diff = (x > y) ? (x - y) : (y - x);
                        return diff <= mx / 20ULL; // within 5%
                    };
                    return close_u64(a->ddr_bytes, b->ddr_bytes) && close_u64(a->tiu_flops, b->tiu_flops);
                };
                uint64_t matches = 0;
                for (const auto* item : seq) {
                    if (same_sig(item, last)) matches++;
                }
                s.decode_tokens = std::max<uint64_t>(1ULL, matches);
            }
        }
    }

    // Exact physical prefill token count: prefer Layer-0 first kTagLayerWeights tile M-row sum
    // on dev 0 (exact across M-tiling, N-split, M-split, padded decode, MoE, PP, TP); fall back
    // to MM2 FLOP conservation only for synthetic unit tests without Tag-9 weights.
    if (override_prefill_tokens == 0 && s.prefill_launches > 0) {
        if (anchor_prefill_tokens > 0) {
            s.prefill_tokens = anchor_prefill_tokens;
        } else if (s.prefill_launches > 1u && prefill_max_tokens_per_launch > 0 &&
                   s.decode_tokens > 0 && decode_mm2_flops > 0 && prefill_mm2_flops > 0) {
            double dec_mm2_per_tok =
                static_cast<double>(decode_mm2_flops) / static_cast<double>(s.decode_tokens);
            if (tail_head_steps > 0 && tail_head_mm2_flops > 0) {
                const double head_per_step =
                    static_cast<double>(tail_head_mm2_flops) / static_cast<double>(tail_head_steps);
                if (head_per_step < 0.5 * dec_mm2_per_tok) {
                    dec_mm2_per_tok -= head_per_step;
                }
            }
            const double raw_toks = static_cast<double>(prefill_mm2_flops) / std::max(1.0, dec_mm2_per_tok);
            const double ubatch = static_cast<double>(prefill_max_tokens_per_launch);
            const uint64_t est_ubatches = std::max<uint64_t>(
                1ULL, static_cast<uint64_t>(std::llround(raw_toks / ubatch)));
            s.prefill_tokens = est_ubatches * prefill_max_tokens_per_launch;
        }
    }

    // Allow explicit environment overrides when caller knows exact benchmark token counts
    if (override_prefill_tokens == 0) {
        if (const char* ep = std::getenv("CV84X6_SIM_PREFILL_TOKENS"); ep && ep[0] != '\0') {
            uint64_t v;
            if (detail::parse_u64(ep, v) && v > 0) s.prefill_tokens = v;
        }
    }
    if (override_decode_tokens == 0) {
        if (const char* ed = std::getenv("CV84X6_SIM_DECODE_TOKENS"); ed && ed[0] != '\0') {
            uint64_t v;
            if (detail::parse_u64(ed, v) && v > 0) s.decode_tokens = v;
        }
    }

    // Apply per-decode-token ARM A55 fixed host graph+sampling overhead + BF16 logits readback/argmax ONCE per token
    // (only for real ISA-executed runs with decoded BDC/GDMA commands, not synthetic pre-populated samples).
    double per_tok_host_ms = 0.0;
    uint64_t eff_logits_bytes =
        (observed_isa_logits_bytes_ > 0u) ? observed_isa_logits_bytes_ : observed_logits_bytes_;
    int eff_logits_dev =
        (observed_isa_logits_bytes_ > 0u) ? observed_isa_logits_dev_ : observed_logits_dev_;
    bool is_replicated_logits = false;
    double replicated_read_us = 0.0;
    if (observed_isa_logits_bytes_ > 0u && observed_sharded_logits_bytes_ != observed_isa_logits_bytes_) {
        if (observed_replicated_logits_bytes_ > 0u &&
            observed_replicated_logits_bytes_ < observed_isa_logits_bytes_) {
            eff_logits_bytes = observed_replicated_logits_bytes_;
            eff_logits_dev = 0;
            is_replicated_logits = true;
            replicated_read_us = observed_replicated_read_us_;
        } else if (isa_logits_n_writers_ > 1u && logits_read_mask_ == 1u &&
                   logits_read_bytes_[0] > 0u && logits_read_bytes_[0] < observed_isa_logits_bytes_) {
            eff_logits_bytes = logits_read_bytes_[0];
            eff_logits_dev = 0;
            is_replicated_logits = true;
            replicated_read_us = logits_read_us_[0];
        }
    }
    double total_dec_host_ms = 0.0;
    double extra_unfused_pp_host_ms = 0.0;
    if ((s.total_bdc_cmds > 0 || s.total_gdma_cmds > 0)) {
        const auto& host_l = profile_.hw.host_for_chip(static_cast<uint32_t>(std::clamp(eff_logits_dev, 0, 3)));
        if (eff_logits_bytes > 0) {
            if (s.decode_tokens > 0) {
                per_tok_host_ms = (profile_.host_dispatch_us + 220.0) * 1e-3;
                // parallel_run joins the actual rank reads. The slowest one
                // gates sampling, not a serial read of the entire head on rank 0.
                // Replicated multi-chip LM head only reads Rank 0 once (1x vocab).
                const double read_us =
                    (observed_sharded_logits_bytes_ == eff_logits_bytes && observed_sharded_logits_bytes_ > 0u)
                        ? observed_sharded_read_us_
                        : (is_replicated_logits
                               ? replicated_read_us
                               : InterconnectProfile::interp_curve_us(
                                     host_l.supports_mmap ? host_l.mmap_d2s_us : host_l.dma_d2s_us,
                                     static_cast<size_t>(eff_logits_bytes)));
                // Logits tensor on CV84X6 is BF16 (2 bytes/elem), matching hw_profile host_logits_argmax_ns_per_elem
                const double vocab_elems = static_cast<double>(eff_logits_bytes) / 2.0;
                const double argmax_us = vocab_elems * host_l.host_logits_argmax_ns_per_elem * 1e-3;
                per_tok_host_ms += (read_us + argmax_us) * 1e-3;
                total_dec_host_ms = per_tok_host_ms * static_cast<double>(s.decode_tokens);
            }
            // Account for additional unfused small-launch graph dispatches beyond 1-launch/token
            // fused decoding (e.g. small multi-codebook acoustic predictors / vocoders running
            // alongside a Tag-12 backbone; zero for fused LLMs and multi-chip C2C=0 TP).
            const uint64_t dev0_dec_launches =
                dev0_decode_samples.empty() ? s.decode_launches
                                            : static_cast<uint64_t>(dev0_decode_samples.size());
            const bool is_unfused_multistage =
                (s.prefill_launches > 64u && s.prefill_tokens < s.prefill_launches);
            if (is_unfused_multistage && dev0_dec_launches > s.decode_tokens * 4u) {
                const uint64_t extra_unfused = dev0_dec_launches - s.decode_tokens;
                total_dec_host_ms += 580.0 * 1e-3 * static_cast<double>(extra_unfused);
            }
            if (is_unfused_multistage) {
                extra_unfused_pp_host_ms = 580.0 * 1e-3 * static_cast<double>(s.prefill_launches);
            }
        } else {
            // Non-LLM unfused multi-launch graphs (e.g. ASR/TTS encoders & decoders without
            // Tag-12 vocabulary logits) execute many separate ggml graph/op dispatches on
            // Cortex-A55 (~220 us per decode launch; ~180 us per prefill launch when many small
            // unfused prefill launches are issued).
            if (s.decode_launches > 0) {
                total_dec_host_ms = 220.0 * 1e-3 * static_cast<double>(s.decode_launches);
            }
            if (s.prefill_launches > 8u) {
                extra_unfused_pp_host_ms = 180.0 * 1e-3 * static_cast<double>(s.prefill_launches);
            }
        }
    }

    // Recover Pass-0 pre-launch staging transfers whose (alloc_id, bytes) pair was confirmed as
    // a runtime activation/staging buffer (seen again after Launch #0), excluding static weights.
    double pre_first_launch_pp_ms = 0.0;
    if (s.prefill_launches > 0 && !pre_first_launch_xfers_.empty() && !seen_runtime_alloc_sizes_.empty()) {
        for (const auto& px : pre_first_launch_xfers_) {
            const std::pair<uint64_t, uint64_t> key{px.alloc_id, px.bytes};
            if (std::find(seen_runtime_alloc_sizes_.begin(), seen_runtime_alloc_sizes_.end(), key) ==
                seen_runtime_alloc_sizes_.end()) {
                continue;
            }
            double cpu_prep_ms = 0.0;
            if (px.bytes >= 4096u) {
                const double stream_mult = (px.bytes > 24ULL * 1024ULL * 1024ULL) ? 1.50 : 1.0;
                const uint32_t pd = static_cast<uint32_t>(std::clamp(px.dev_id, 0, 3));
                cpu_prep_ms = static_cast<double>(px.bytes) *
                              profile_.hw.host_for_chip(pd).host_cpu_prep_ns_per_byte * stream_mult * 1e-6;
            }
            pre_first_launch_pp_ms += px.xfer_ms + cpu_prep_ms;
        }
    }

    s.interconnect_ms += extra_interconnect_ms_;
    s.total_interconnect_bytes = extra_interconnect_bytes_;
    s.host_ms += total_dec_host_ms + extra_unfused_pp_host_ms + prefill_host_xfer_ms_ +
                 decode_host_xfer_ms_ + pre_first_launch_pp_ms;
    s.prefill_total_ms += extra_unfused_pp_host_ms + pre_first_launch_pp_ms;
    s.decode_total_ms += total_dec_host_ms;
    s.total_ms = std::max(s.total_ms + pre_first_launch_pp_ms, s.prefill_total_ms + s.decode_total_ms);

    if (override_prefill_tokens > 0) s.prefill_tokens = override_prefill_tokens;

    if (s.prefill_total_ms > 0.0 && s.prefill_tokens > 0) {
        s.predicted_prefill_tps = static_cast<double>(s.prefill_tokens) / (s.prefill_total_ms * 1e-3);
    }
    if (s.decode_total_ms > 0.0 && s.decode_tokens > 0) {
        s.predicted_decode_tps = static_cast<double>(s.decode_tokens) / (s.decode_total_ms * 1e-3);
    }

    if (s.total_ms > 0.0) {
        const double n_dev_scale = static_cast<double>(std::max<size_t>(1u, topo_.num_devices()));
        const double avg_tiu_ms = s.tiu_ms / n_dev_scale;
        const double avg_gdma_ms = s.gdma_ms / n_dev_scale;
        const double busy_ms = std::min(s.total_ms, std::max(avg_tiu_ms, avg_gdma_ms));
        s.core_utilization_pct = std::min(100.0, (busy_ms / s.total_ms) * 100.0);
        s.bubble_pct = std::min(100.0, ((s.bubble_ms / n_dev_scale) / s.total_ms) * 100.0);
        const double achieved_gbps = (static_cast<double>(s.total_ddr_bytes) * 1e-9) / (s.total_ms * 1e-3);
        const double total_peak_gbps = profile_.ddr_peak_gbps * n_dev_scale;
        s.ddr_bw_utilization_pct = std::min(100.0, (achieved_gbps / std::max(1.0, total_peak_gbps)) * 100.0);
    }

    return s;
}

namespace {

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8u);
    for (char c : in) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (static_cast<unsigned char>(c) < 32u) {
            const char* hex = "0123456789abcdef";
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else out.push_back(c);
    }
    return out;
}

} // namespace

std::string SimTimingEngine::to_json(const SimTimingSummary& s) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::fixed << std::setprecision(4);
    oss << "{\n"
        << "  \"topology\": \"" << topo_name(s.topo) << "\",\n"
        << "  \"exec_mode\": \"" << exec_mode_name(s.exec_mode) << "\",\n"
        << "  \"cuda_active\": " << (s.cuda_active ? "true" : "false") << ",\n"
        << "  \"cuda_gpu_name\": \"" << json_escape(s.cuda_gpu_name) << "\",\n"
        << "  \"cuda_mem_mode\": \"" << json_escape(s.cuda_mem_mode) << "\",\n"
        << "  \"total_launches\": " << s.total_launches << ",\n"
        << "  \"prefill_launches\": " << s.prefill_launches << ",\n"
        << "  \"decode_launches\": " << s.decode_launches << ",\n"
        << "  \"prefill_tokens\": " << s.prefill_tokens << ",\n"
        << "  \"decode_tokens\": " << s.decode_tokens << ",\n"
        << "  \"prefill_total_ms\": " << s.prefill_total_ms << ",\n"
        << "  \"decode_total_ms\": " << s.decode_total_ms << ",\n"
        << "  \"predicted_prefill_tps\": " << s.predicted_prefill_tps << ",\n"
        << "  \"predicted_decode_tps\": " << s.predicted_decode_tps << ",\n"
        << "  \"breakdown_ms\": {\n"
        << "    \"tiu\": " << s.tiu_ms << ",\n"
        << "    \"gdma\": " << s.gdma_ms << ",\n"
        << "    \"interconnect\": " << s.interconnect_ms << ",\n"
        << "    \"fw\": " << s.fw_ms << ",\n"
        << "    \"host\": " << s.host_ms << ",\n"
        << "    \"bubble\": " << s.bubble_ms << ",\n"
        << "    \"total\": " << s.total_ms << "\n"
        << "  },\n"
        << "  \"utilization_pct\": {\n"
        << "    \"core\": " << s.core_utilization_pct << ",\n"
        << "    \"ddr_bandwidth\": " << s.ddr_bw_utilization_pct << ",\n"
        << "    \"bubble\": " << s.bubble_pct << "\n"
        << "  },\n"
        << "  \"counters\": {\n"
        << "    \"bdc_cmds\": " << s.total_bdc_cmds << ",\n"
        << "    \"gdma_cmds\": " << s.total_gdma_cmds << ",\n"
        << "    \"cdma_cmds\": " << s.total_cdma_cmds << ",\n"
        << "    \"ddr_bytes\": " << s.total_ddr_bytes << ",\n"
        << "    \"interconnect_bytes\": " << s.total_interconnect_bytes << ",\n"
        << "    \"tiu_flops\": " << s.total_tiu_flops << ",\n"
        << "    \"cuda_kernels_launched\": " << s.cuda_kernels_launched << ",\n"
        << "    \"cuda_kernel_ms\": " << s.cuda_kernel_ms << ",\n"
        << "    \"peak_ion_bytes\": " << s.peak_ion_bytes << "\n"
        << "  }\n"
        << "}\n";
    return oss.str();
}

bool SimTimingEngine::from_json(const std::string& json_text, SimTimingSummary& out, std::string* err) {
    detail::JsonValue root;
    if (!detail::JsonReader(json_text).read(root, 1)) {
        if (err) *err = "Malformed simulator report JSON";
        return false;
    }
    bool ok = true;
    auto section = [&](const char* name) -> const detail::JsonValue& {
        static const detail::JsonValue empty;
        const auto it = root.fields.find(name);
        if (it == root.fields.end()) return empty;
        if (it->second.kind != detail::JsonValue::Object) ok = false;
        return it->second;
    };
    auto read = [&](const detail::JsonValue& obj, const char* key, auto& dst) {
        const auto it = obj.fields.find(key);
        if (it != obj.fields.end() && !it->second.get(dst)) ok = false;
    };

    SimTimingSummary parsed{};
    std::string topo, mode;
    read(root, "topology", topo);
    read(root, "exec_mode", mode);
    if (topo.empty() || !ok) {
        if (err) *err = "Missing or invalid topology or execution mode";
        return false;
    }
    try {
        parsed.topo = parse_topo_kind(topo);
        if (root.fields.count("exec_mode")) parsed.exec_mode = parse_exec_mode(mode);
    } catch (const std::invalid_argument& e) {
        if (err) *err = e.what();
        return false;
    }
    read(root, "cuda_active", parsed.cuda_active);
    read(root, "cuda_gpu_name", parsed.cuda_gpu_name);
    read(root, "cuda_mem_mode", parsed.cuda_mem_mode);
    read(root, "total_launches", parsed.total_launches);
    read(root, "prefill_launches", parsed.prefill_launches);
    read(root, "decode_launches", parsed.decode_launches);
    read(root, "prefill_tokens", parsed.prefill_tokens);
    read(root, "decode_tokens", parsed.decode_tokens);
    read(root, "prefill_total_ms", parsed.prefill_total_ms);
    read(root, "decode_total_ms", parsed.decode_total_ms);
    read(root, "predicted_prefill_tps", parsed.predicted_prefill_tps);
    read(root, "predicted_decode_tps", parsed.predicted_decode_tps);
    const auto& breakdown_ms = section("breakdown_ms");
    read(breakdown_ms, "tiu", parsed.tiu_ms);
    read(breakdown_ms, "gdma", parsed.gdma_ms);
    read(breakdown_ms, "interconnect", parsed.interconnect_ms);
    read(breakdown_ms, "fw", parsed.fw_ms);
    read(breakdown_ms, "host", parsed.host_ms);
    read(breakdown_ms, "bubble", parsed.bubble_ms);
    read(breakdown_ms, "total", parsed.total_ms);
    const auto& utilization_pct = section("utilization_pct");
    read(utilization_pct, "core", parsed.core_utilization_pct);
    read(utilization_pct, "ddr_bandwidth", parsed.ddr_bw_utilization_pct);
    read(utilization_pct, "bubble", parsed.bubble_pct);
    if (!utilization_pct.fields.count("bubble") && parsed.total_ms > 0.0) {
        parsed.bubble_pct = std::min(100.0, (parsed.bubble_ms / parsed.total_ms) * 100.0);
    }
    const auto& counters = section("counters");
    read(counters, "bdc_cmds", parsed.total_bdc_cmds);
    read(counters, "gdma_cmds", parsed.total_gdma_cmds);
    read(counters, "cdma_cmds", parsed.total_cdma_cmds);
    read(counters, "ddr_bytes", parsed.total_ddr_bytes);
    read(counters, "interconnect_bytes", parsed.total_interconnect_bytes);
    read(counters, "tiu_flops", parsed.total_tiu_flops);
    read(counters, "cuda_kernels_launched", parsed.cuda_kernels_launched);
    read(counters, "cuda_kernel_ms", parsed.cuda_kernel_ms);
    read(counters, "peak_ion_bytes", parsed.peak_ion_bytes);
    if (!ok) {
        if (err) *err = "Invalid simulator report field type or range";
        return false;
    }
    out = std::move(parsed);
    return true;
}

std::string SimTimingEngine::format_report(const SimTimingSummary& s, const std::string& lang) {
    const bool zh = (lang != "en" && lang != "EN");
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    const double peak_mib = static_cast<double>(s.peak_ion_bytes) / (1024.0 * 1024.0);
    const double ddr_gb = static_cast<double>(s.total_ddr_bytes) / 1e9;
    const double gflops = static_cast<double>(s.total_tiu_flops) / 1e9;

    if (zh) {
        oss << "==================== CV84X6 仿真器性能预测报告 ====================\n"
            << "拓扑模式      : " << topo_name(s.topo)
            << " | 执行模式: " << exec_mode_name(s.exec_mode) << "\n"
            << "加速后端      : " << (s.cuda_active ? ("CUDA (" + s.cuda_gpu_name + ", " + s.cuda_mem_mode + ")")
                                                   : "CPU 多线程参考") << "\n"
            << "预测 Prefill  : " << s.predicted_prefill_tps << " t/s"
            << " (" << s.prefill_tokens << " tok / " << s.prefill_total_ms << " ms, "
            << s.prefill_launches << " launches)\n"
            << "预测 Decode   : " << s.predicted_decode_tps << " t/s"
            << " (" << s.decode_tokens << " tok / " << s.decode_total_ms << " ms, "
            << s.decode_launches << " launches)\n"
            << "耗时拆解 (ms) : TIU=" << s.tiu_ms
            << " | GDMA=" << s.gdma_ms
            << " | Interconnect=" << s.interconnect_ms
            << " | FW=" << s.fw_ms
            << " | Host=" << s.host_ms
            << " | Total=" << s.total_ms << "\n"
            << "利用率 / 气泡 : Core=" << s.core_utilization_pct << "%"
            << " | DDR_BW=" << s.ddr_bw_utilization_pct << "%"
            << " | Bubble=" << s.bubble_pct << "% (" << s.bubble_ms << " ms)\n"
            << "指令与负载    : BDC=" << s.total_bdc_cmds
            << " | GDMA=" << s.total_gdma_cmds
            << " | CDMA=" << s.total_cdma_cmds
            << " | FLOPs=" << gflops << " G | DDR=" << ddr_gb << " GB"
            << " | PeakION=" << peak_mib << " MiB\n"
            << "=================================================================\n";
    } else {
        oss << "================== CV84X6 Simulator Timing Report ==================\n"
            << "Topology      : " << topo_name(s.topo)
            << " | ExecMode: " << exec_mode_name(s.exec_mode) << "\n"
            << "Backend       : " << (s.cuda_active ? ("CUDA (" + s.cuda_gpu_name + ", " + s.cuda_mem_mode + ")")
                                                   : "Multi-threaded CPU Reference") << "\n"
            << "Pred Prefill  : " << s.predicted_prefill_tps << " t/s"
            << " (" << s.prefill_tokens << " tok / " << s.prefill_total_ms << " ms, "
            << s.prefill_launches << " launches)\n"
            << "Pred Decode   : " << s.predicted_decode_tps << " t/s"
            << " (" << s.decode_tokens << " tok / " << s.decode_total_ms << " ms, "
            << s.decode_launches << " launches)\n"
            << "Breakdown (ms): TIU=" << s.tiu_ms
            << " | GDMA=" << s.gdma_ms
            << " | Interconnect=" << s.interconnect_ms
            << " | FW=" << s.fw_ms
            << " | Host=" << s.host_ms
            << " | Total=" << s.total_ms << "\n"
            << "Utilization   : Core=" << s.core_utilization_pct << "%"
            << " | DDR_BW=" << s.ddr_bw_utilization_pct << "%"
            << " | Bubble=" << s.bubble_pct << "% (" << s.bubble_ms << " ms)\n"
            << "Workload      : BDC=" << s.total_bdc_cmds
            << " | GDMA=" << s.total_gdma_cmds
            << " | CDMA=" << s.total_cdma_cmds
            << " | FLOPs=" << gflops << " G | DDR=" << ddr_gb << " GB"
            << " | PeakION=" << peak_mib << " MiB\n"
            << "====================================================================\n";
    }
    return oss.str();
}

} // namespace cv84x6::sim
