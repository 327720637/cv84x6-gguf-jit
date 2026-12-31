#pragma once

#include "hw_profile.hpp"
#include "sim_json.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace cv84x6::sim {

enum class SimTopoKind : uint8_t {
    SingleSoc = 0,       // 1x SoC (TPU + VPP dual ION heaps, mmap enabled)
    SingleEp = 1,        // 1x PCIe EP (mmap disabled, Host<->EP DMA)
    DualC2c = 2,         // 2x chips with bidirectional hardware C2C CDMA link
    DualPcie = 3,        // 2x chips without C2C (PCIe HostStaging / DirectMmapDma)
    QuadPcieSw = 4,      // 4x PCIe Gen4 EP behind 1-hop star PCIe Switch
    QuadPcieCascade = 5, // 4x PCIe EP daisy-chain cascade (0 <-> 1 <-> 2 <-> 3)
    DualPcieSw = 6,      // 2x PCIe Gen4 x4 EP behind 1-hop PCIe Switch
};

inline HwTopologyKind to_hw_topology_kind(SimTopoKind k) noexcept {
    switch (k) {
        case SimTopoKind::SingleSoc:       return HwTopologyKind::SingleSoc;
        case SimTopoKind::SingleEp:        return HwTopologyKind::SingleEp;
        case SimTopoKind::DualC2c:         return HwTopologyKind::DualC2c;
        case SimTopoKind::DualPcie:        return HwTopologyKind::DualPcie;
        case SimTopoKind::DualPcieSw:      return HwTopologyKind::DualPcieSw;
        case SimTopoKind::QuadPcieSw:      return HwTopologyKind::QuadPcieSw;
        case SimTopoKind::QuadPcieCascade: return HwTopologyKind::QuadPcieCascade;
    }
    return HwTopologyKind::SingleSoc;
}

enum class SimExecMode : uint8_t {
    FullCuda = 0,   // Full functional ISA execution with CUDA acceleration + timing
    FullCpu = 1,    // Full functional ISA execution on multi-threaded CPU + timing
    TimingOnly = 2, // Decode + 9-engine discrete-event timing only (skip arithmetic values)
};

enum class SimCudaMode : uint8_t {
    Auto = 0,     // Use CUDA if driver + GPU available, else seamlessly fall back to CPU
    ForceOn = 1,  // Require CUDA; fail explicitly if unavailable (never silently degrade)
    ForceOff = 2, // Disable CUDA completely; run multi-threaded CPU path
};

enum class SimCudaMemMode : uint8_t {
    Auto = 0,      // VRAM resident when GPU free VRAM fits virtual ION, else Pinned Host + Tile streaming
    Resident = 1,  // Force VRAM resident mode
    Streaming = 2, // Force Pinned Host + Tile streaming mode
};

enum class SimMemTier : uint8_t {
    Mem16G = 0,
    Mem32G = 1,
    Mem64G = 2,
};

inline const char* topo_name(SimTopoKind k) noexcept {
    switch (k) {
        case SimTopoKind::SingleSoc:       return "single_soc";
        case SimTopoKind::SingleEp:        return "single_ep";
        case SimTopoKind::DualC2c:         return "dual_c2c";
        case SimTopoKind::DualPcie:        return "dual_pcie";
        case SimTopoKind::DualPcieSw:      return "dual_pcie_sw";
        case SimTopoKind::QuadPcieSw:      return "quad_pcie_sw";
        case SimTopoKind::QuadPcieCascade: return "quad_pcie_cascade";
    }
    return "single_soc";
}

inline const char* exec_mode_name(SimExecMode m) noexcept {
    switch (m) {
        case SimExecMode::FullCuda:   return "full_cuda";
        case SimExecMode::FullCpu:    return "full_cpu";
        case SimExecMode::TimingOnly: return "timing_only";
    }
    return "full_cuda";
}

inline const char* cuda_mode_name(SimCudaMode m) noexcept {
    switch (m) {
        case SimCudaMode::Auto:     return "auto";
        case SimCudaMode::ForceOn:  return "1";
        case SimCudaMode::ForceOff: return "0";
    }
    return "auto";
}

inline SimTopoKind parse_topo_kind(const std::string& raw) {
    std::string s;
    for (char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch >= 'A' && ch <= 'Z') s.push_back(static_cast<char>(ch - 'A' + 'a'));
        else if (ch == '-') s.push_back('_');
        else s.push_back(ch);
    }
    if (s.empty() || s == "single_soc" || s == "soc" || s == "1c_soc") return SimTopoKind::SingleSoc;
    if (s == "single_ep" || s == "ep" || s == "1c_ep") return SimTopoKind::SingleEp;
    if (s == "dual_c2c" || s == "2c_c2c" || s == "c2c") return SimTopoKind::DualC2c;
    if (s == "dual_pcie" || s == "2c_pcie") return SimTopoKind::DualPcie;
    if (s == "dual_pcie_sw" || s == "2c_pcie_sw" || s == "dual_sw" || s == "pcie_sw_2") {
        return SimTopoKind::DualPcieSw;
    }
    if (s == "quad_pcie_sw" || s == "4c_pcie_sw" || s == "quad_sw") return SimTopoKind::QuadPcieSw;
    if (s == "quad_pcie_cascade" || s == "4c_pcie_cascade" || s == "quad_cascade") {
        return SimTopoKind::QuadPcieCascade;
    }
    throw std::invalid_argument("Invalid CV84X6_SIM_TOPO: '" + raw + "'");
}

inline SimExecMode parse_exec_mode(const std::string& raw) {
    std::string s;
    for (char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch >= 'A' && ch <= 'Z') s.push_back(static_cast<char>(ch - 'A' + 'a'));
        else if (ch == '-') s.push_back('_');
        else s.push_back(ch);
    }
    if (s.empty() || s == "full_cuda" || s == "cuda") return SimExecMode::FullCuda;
    if (s == "full_cpu" || s == "cpu") return SimExecMode::FullCpu;
    if (s == "timing_only" || s == "timing") return SimExecMode::TimingOnly;
    throw std::invalid_argument("Invalid CV84X6_SIM_EXEC_MODE: '" + raw + "'");
}

inline SimCudaMode parse_cuda_mode(const std::string& raw) {
    std::string s;
    for (char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch >= 'A' && ch <= 'Z') s.push_back(static_cast<char>(ch - 'A' + 'a'));
        else s.push_back(ch);
    }
    if (s.empty() || s == "auto") return SimCudaMode::Auto;
    if (s == "1" || s == "on" || s == "true") return SimCudaMode::ForceOn;
    if (s == "0" || s == "off" || s == "false") return SimCudaMode::ForceOff;
    throw std::invalid_argument("Invalid CV84X6_SIM_CUDA: '" + raw + "' (expected auto|1|0)");
}

inline SimCudaMemMode parse_cuda_mem_mode(const std::string& raw) {
    std::string s;
    for (char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch >= 'A' && ch <= 'Z') s.push_back(static_cast<char>(ch - 'A' + 'a'));
        else s.push_back(ch);
    }
    if (s.empty() || s == "auto") return SimCudaMemMode::Auto;
    if (s == "resident" || s == "vram" || s == "vram_resident") return SimCudaMemMode::Resident;
    if (s == "streaming" || s == "pinned" || s == "tile" || s == "pinned_host_tile_streaming") return SimCudaMemMode::Streaming;
    throw std::invalid_argument("Invalid CV84X6_SIM_CUDA_MEM_MODE: '" + raw + "'");
}

inline SimMemTier parse_mem_tier(const std::string& raw) {
    std::string s;
    for (char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch >= 'A' && ch <= 'Z') s.push_back(static_cast<char>(ch - 'A' + 'a'));
        else s.push_back(ch);
    }
    if (s == "16g" || s == "16gb" || s == "16") return SimMemTier::Mem16G;
    if (s.empty() || s == "32g" || s == "32gb" || s == "32") return SimMemTier::Mem32G;
    if (s == "64g" || s == "64gb" || s == "64") return SimMemTier::Mem64G;
    throw std::invalid_argument("Invalid CV84X6_SIM_MEM_TIER: '" + raw + "' (expected 16g|32g|64g)");
}

// Microarchitecture physical hardware timing profile for CV84X6.
// Single physical source of truth backed directly by Stage 1A silicon-calibrated
// sim/hw_profile.hpp (zero model-name hardcoding). Diagnostic overrides may still
// be applied via CV84X6_SIM_PROFILE_JSON.
struct SimHwProfile {
    HwProfile hw = get_hw_profile(HwTopologyKind::SingleSoc);

    // --- Compute (TIU / BDC) — populated from hw.tiu ---
    double tiu_freq_ghz = 1.0;
    double bf16_macs_per_cycle = 2765.0;
    double bf16_m16_macs_per_cycle = 2285.0;
    double bf16_m1_macs_per_cycle = 206.0;
    double fp32_macs_per_cycle = 1060.0;
    double int8_macs_per_cycle = 5410.0;
    double dq2_elems_per_cycle = 365.0;
    double ar_elems_per_cycle = 176.0;
    double ar_fp32_elems_per_cycle = 60.0;
    double sfu_elems_per_cycle = 9.66;
    double reduce_elems_per_cycle = 195.0;
    double cwbc_gbs_per_core = 58.2;
    double tiu_cmd_startup_ns = 12.0;
    double mm2_pipe_drain_ns = 32.0;

    // --- On-Chip & LPDDR5X Memory Hierarchy — populated from hw.{soc,ep}_mem ---
    double ddr_peak_gbps = 125.20;
    double ddr_eff_1c = 0.431;
    double ddr_eff_2c = 0.807;
    double ddr_eff_4c = 1.000;
    double ddr_bw_scale = 0.955;      // Sustained mixed R/W + refresh LPDDR5X efficiency
    double gdma_setup_ns = 220.0;     // Per-descriptor GDMA startup overhead (ns, from hw.mem.gdma_small_pkt_startup_us)
    double gdma_strided_scale = 1.0;  // Multiplier on hw_profile strided curve
    double gdma_gather_scale = 1.0;   // Multiplier on hw_profile gather curve
    double l2_sram_bw_gbps = 280.6;
    double l2_sram_lat_ns = 24.0;
    double lmem_bw_gbps = 514.0;

    // --- Firmware, Synchronization & ARM Host CPU — populated from hw.{soc,ep}_host ---
    double msg_sync_ns = 28.7;
    double fw_launch_us_1c = 141.5;
    double fw_launch_us_2c = 145.1;
    double fw_launch_us_4c = 161.7;
    double sccl_init_extra_us = 25.6;
    double host_dispatch_us = 140.0;       // Non-overlapped ARM A55 decode graph prep + sampling
    double host_per_layer_us = 3.8;        // Non-overlapped ARM A55 host work per layer
    double host_logits_readback_us = 450.0;// ARM A55 logits readback / argmax baseline
    double host_prefill_per_tok_us = 0.0;  // Non-overlapped ARM A55 host prep per prefill token

    // --- Multi-Chip Interconnects — populated from hw.interconnect ---
    double c2c_bw_gbps = 6.64;
    double c2c_lat_us = 1.75;
    double c2c_pingpong_us = 0.0;
    double pcie_direct_bw_gbps = 2.50;
    double pcie_direct_lat_us = 30.84;
    double pcie_host_bw_gbps = 2.20;
    double pcie_host_lat_us = 31.94;
    double host_bf16_reduce_gbps = 2.95;
    double pcie_sw_ep_bw_gbps = 6.46;
    double pcie_sw_fabric_bw_gbps = 12.8;
    double pcie_sw_hop_lat_us = 0.55;
    double pcie_cascade_link_bw_gbps = 6.64;
    double pcie_cascade_hop_lat_us = 1.90;

    void sync_from_hw() noexcept {
        tiu_freq_ghz = hw.tiu.tpu_clk_ghz;
        bf16_macs_per_cycle = hw.tiu.mm2_bf16_peak_mac_per_cyc_core;
        bf16_m16_macs_per_cycle = hw.tiu.mm2_bf16_m16_mac_per_cyc_core;
        bf16_m1_macs_per_cycle = hw.tiu.mm2_bf16_m1_mac_per_cyc_core;
        fp32_macs_per_cycle = hw.tiu.mm2_fp32_mac_per_cyc_core;
        int8_macs_per_cycle = hw.tiu.mm2_int8_mac_per_cyc_core;
        dq2_elems_per_cycle = hw.tiu.dq2_w4_elems_per_cyc_core;
        ar_elems_per_cycle = hw.tiu.ar_bf16_elems_per_cyc_core;
        ar_fp32_elems_per_cycle = hw.tiu.ar_fp32_lin_elems_per_cyc_core;
        sfu_elems_per_cycle = hw.tiu.sfu_rsqrt_fp32_elems_per_cyc;
        reduce_elems_per_cycle = hw.tiu.reduce_fp32_elems_per_cyc_core;
        cwbc_gbs_per_core = hw.tiu.cwbc_transpose_gbs_per_core;
        tiu_cmd_startup_ns = hw.tiu.tiu_issue_overhead_ns;
        mm2_pipe_drain_ns = hw.tiu.mm2_pipe_drain_us * 1e3;

        const auto& mem0 = hw.mem_for_chip(0u);
        ddr_peak_gbps = mem0.ddr_peak_read_gbs;
        ddr_eff_1c = mem0.ddr_curves[0].read_gbs.back() / std::max(1.0, ddr_peak_gbps);
        ddr_eff_2c = mem0.ddr_curves[1].read_gbs.back() / std::max(1.0, ddr_peak_gbps);
        ddr_eff_4c = 1.0;
        ddr_bw_scale = mem0.ddr_mixed_sustained_eff;
        gdma_setup_ns = mem0.gdma_small_pkt_startup_us * 1e3;
        l2_sram_bw_gbps = mem0.l2_to_l2_gbs;
        lmem_bw_gbps = mem0.lmem_copy_gbs_core;

        const auto& host0 = hw.host_for_chip(0u);
        msg_sync_ns = host0.msgsync_all_cores_ns;
        fw_launch_us_1c = host0.launch_rtt_1c_us;
        fw_launch_us_2c = host0.launch_rtt_2c_us;
        fw_launch_us_4c = host0.launch_rtt_4c_us;
        sccl_init_extra_us = host0.sccl_init_extra_us;
        host_dispatch_us = host0.host_decode_step_fixed_us;
        host_per_layer_us = host0.host_graph_dispatch_us_per_layer;
        host_bf16_reduce_gbps = host0.host_bf16_add_rw_gbs;

        c2c_bw_gbps = hw.interconnect.is_switch_topology ? hw.interconnect.c2c_sw_bidir_ar_peak_gbs
                                                         : hw.interconnect.c2c_bidir_ar_peak_gbs;
        c2c_lat_us = hw.interconnect.c2c_hop_fixed_lat_us;
        pcie_sw_ep_bw_gbps = hw.interconnect.c2c_sw_uni_peak_gbs;
        pcie_sw_fabric_bw_gbps = hw.interconnect.rc_shared_host_bw_gbs;
        pcie_sw_hop_lat_us = hw.interconnect.switch_hop_overhead_us;
        pcie_cascade_link_bw_gbps = hw.interconnect.cascade_link_bw_gbs;
        pcie_cascade_hop_lat_us = hw.interconnect.cascade_per_hop_lat_us;
    }

    double effective_mm2_bf16_mac_per_cyc(uint32_t tile_m) const noexcept {
        if (tile_m <= 1u) return bf16_m1_macs_per_cycle;
        if (tile_m < 16u) {
            const double t = static_cast<double>(tile_m - 1u) / 15.0;
            return bf16_m1_macs_per_cycle + t * (bf16_m16_macs_per_cycle - bf16_m1_macs_per_cycle);
        }
        if (tile_m < 64u) {
            const double t = static_cast<double>(tile_m - 16u) / 48.0;
            return bf16_m16_macs_per_cycle + t * (bf16_macs_per_cycle - bf16_m16_macs_per_cycle);
        }
        return bf16_macs_per_cycle;
    }

    double ddr_aggregate_bw_gbps(uint32_t active_cores, uint32_t chip_rank = 0u,
                                 size_t agg_bytes = 524288u, bool is_write = false) const noexcept {
        const auto& mem = hw.mem_for_chip(chip_rank);
        const auto& mem0 = hw.mem_for_chip(0u);
        const double bw = mem.effective_ddr_bw_gbs(agg_bytes, active_cores, is_write);
        const double tier_eff = (active_cores <= 1u)
                                    ? mem.ddr_mixed_eff_1c
                                    : ((active_cores <= 2u) ? mem.ddr_mixed_eff_2c : mem.ddr_mixed_eff_4c);
        const double override_ratio = ddr_bw_scale / std::max(0.1, mem0.ddr_mixed_sustained_eff);
        return bw * tier_eff * override_ratio;
    }

    double fw_launch_us(uint32_t num_cores, uint32_t chip_rank = 0u, bool with_sccl = false) const noexcept {
        const auto& h = hw.host_for_chip(chip_rank);
        return h.launch_rtt_us(num_cores, with_sccl);
    }
};

// Validate the complete flat, numeric document before changing any field.
inline bool apply_profile_overrides(std::string_view text, SimHwProfile& prof) {
    detail::JsonValue root;
    if (!detail::JsonReader(text).read(root)) return false;
    for (const auto& [key, val] : root.fields) {
        double n;
        const bool duration = key.find("_us") != key.npos || key.find("_ns") != key.npos;
        // Keep headroom for products and reciprocals of rates, scales and byte counts.
        if (!val.get(n) || (n == 0 && !duration) || (n > 0 && n < 1e-64) || n > 1e64) return false;
    }
    auto parse_key = [&](const char* key, double& target) {
        const auto it = root.fields.find(key);
        if (it != root.fields.end()) target = it->second.number;
    };

    parse_key("tiu_freq_ghz", prof.tiu_freq_ghz);
    parse_key("bf16_macs_per_cycle", prof.bf16_macs_per_cycle);
    parse_key("bf16_m16_macs_per_cycle", prof.bf16_m16_macs_per_cycle);
    parse_key("bf16_m1_macs_per_cycle", prof.bf16_m1_macs_per_cycle);
    parse_key("fp32_macs_per_cycle", prof.fp32_macs_per_cycle);
    parse_key("int8_macs_per_cycle", prof.int8_macs_per_cycle);
    parse_key("dq2_elems_per_cycle", prof.dq2_elems_per_cycle);
    parse_key("ar_elems_per_cycle", prof.ar_elems_per_cycle);
    parse_key("ar_fp32_elems_per_cycle", prof.ar_fp32_elems_per_cycle);
    parse_key("sfu_elems_per_cycle", prof.sfu_elems_per_cycle);
    parse_key("reduce_elems_per_cycle", prof.reduce_elems_per_cycle);
    parse_key("cwbc_gbs_per_core", prof.cwbc_gbs_per_core);
    parse_key("tiu_cmd_startup_ns", prof.tiu_cmd_startup_ns);
    parse_key("mm2_pipe_drain_ns", prof.mm2_pipe_drain_ns);
    parse_key("ddr_peak_gbps", prof.ddr_peak_gbps);
    parse_key("ddr_bw_scale", prof.ddr_bw_scale);
    parse_key("gdma_setup_ns", prof.gdma_setup_ns);
    parse_key("gdma_strided_scale", prof.gdma_strided_scale);
    parse_key("gdma_gather_scale", prof.gdma_gather_scale);
    parse_key("l2_sram_bw_gbps", prof.l2_sram_bw_gbps);
    parse_key("l2_sram_lat_ns", prof.l2_sram_lat_ns);
    parse_key("lmem_bw_gbps", prof.lmem_bw_gbps);
    parse_key("msg_sync_ns", prof.msg_sync_ns);
    parse_key("fw_launch_us_1c", prof.fw_launch_us_1c);
    parse_key("fw_launch_us_2c", prof.fw_launch_us_2c);
    parse_key("fw_launch_us_4c", prof.fw_launch_us_4c);
    parse_key("sccl_init_extra_us", prof.sccl_init_extra_us);
    parse_key("host_dispatch_us", prof.host_dispatch_us);
    parse_key("host_per_layer_us", prof.host_per_layer_us);
    parse_key("host_logits_readback_us", prof.host_logits_readback_us);
    parse_key("host_prefill_per_tok_us", prof.host_prefill_per_tok_us);
    parse_key("c2c_bw_gbps", prof.c2c_bw_gbps);
    parse_key("c2c_lat_us", prof.c2c_lat_us);
    parse_key("c2c_pingpong_us", prof.c2c_pingpong_us);
    parse_key("pcie_direct_bw_gbps", prof.pcie_direct_bw_gbps);
    parse_key("pcie_direct_lat_us", prof.pcie_direct_lat_us);
    parse_key("pcie_host_bw_gbps", prof.pcie_host_bw_gbps);
    parse_key("pcie_host_lat_us", prof.pcie_host_lat_us);
    parse_key("host_bf16_reduce_gbps", prof.host_bf16_reduce_gbps);
    parse_key("pcie_sw_ep_bw_gbps", prof.pcie_sw_ep_bw_gbps);
    parse_key("pcie_sw_fabric_bw_gbps", prof.pcie_sw_fabric_bw_gbps);
    parse_key("pcie_sw_hop_lat_us", prof.pcie_sw_hop_lat_us);
    parse_key("pcie_cascade_link_bw_gbps", prof.pcie_cascade_link_bw_gbps);
    parse_key("pcie_cascade_hop_lat_us", prof.pcie_cascade_hop_lat_us);
    // Explicit overrides apply to both host types. Preserve their distinct
    // calibrated launch costs for every unspecified setting.
    for (auto* h : {&prof.hw.soc_host, &prof.hw.ep_host}) {
        parse_key("fw_launch_us_1c", h->launch_rtt_1c_us);
        parse_key("fw_launch_us_2c", h->launch_rtt_2c_us);
        parse_key("fw_launch_us_4c", h->launch_rtt_4c_us);
        parse_key("sccl_init_extra_us", h->sccl_init_extra_us);
    }
    return true;
}

inline bool apply_profile_json_overrides(const std::string& path, SimHwProfile& prof, std::string* err = nullptr) {
    std::string text;
    if (!detail::read_json_file(path, text) || !apply_profile_overrides(text, prof)) {
        if (err) *err = "Unreadable or invalid simulator profile: " + path;
        return false;
    }
    return true;
}

inline SimHwProfile load_default_profile(SimTopoKind kind = SimTopoKind::SingleSoc,
                                         bool dual_all_ep = false) {
    SimHwProfile prof;
    prof.hw = get_hw_profile(to_hw_topology_kind(kind));
    if (dual_all_ep && (kind == SimTopoKind::DualC2c || kind == SimTopoKind::DualPcie)) {
        prof.hw.chip_is_soc = {false, false, false, false};
    }
    if (kind == SimTopoKind::QuadPcieCascade) {
        // Virtual quad_pcie_cascade exposes 4 PCIe EP cards by default
        prof.hw.chip_is_soc = {false, false, false, false};
    }
    prof.sync_from_hw();
    const char* p = std::getenv("CV84X6_SIM_PROFILE_JSON");
    if (p && p[0] != '\0') {
        std::string err;
        if (!apply_profile_json_overrides(p, prof, &err)) {
            std::fprintf(stderr, "[sim] %s (keeping defaults)\n", err.c_str());
        }
    }
    return prof;
}

} // namespace cv84x6::sim
